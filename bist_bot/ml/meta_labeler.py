"""Triple-Barrier + 3-Model Ensemble ML Meta-Labeling Classifier for BIST Alpha Filtering (v6.0).

Inspired by Marcos López de Prado's Meta-Labeling framework:
  - Labels historical bars using a causal Triple-Barrier scheme:
      Upper barrier: +2.0 * ATR (TP1 hit first -> y = 1)
      Lower barrier: -1.5 * ATR (SL hit first  -> y = 0)
      Vertical barrier: 15 trading bars (positive close -> 1 else 0)
  - Trains a 3-model Purged Ensemble strictly on past completed barriers
    (HistGradientBoosting + RandomForest + StandardScaled LogisticRegression)
    with a purged embargo before out-of-sample evaluation.
  - Outputs calibrated win probability (0..100%), OOS accuracy/AUC, and
    cross-model agreement to filter out false breakouts and lift win rate.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bist_bot.indicators.technical import compute_indicators
from bist_bot.ml.cross_sectional_ranker import (
    DEFAULT_FACTOR_WEIGHTS,
    build_cross_sectional_leaderboard,
    compute_cross_sectional_zscores,
    compute_percentile_ranks,
    enrich_items_with_cross_sectional_alpha,
    winsorize_array,
)
from bist_bot.ml.drift_monitor import DriftAwareMetaState, get_active_drift_meta_state

_ML_CACHE: dict[str, tuple[float, "MetaLabelResult"]] = {}

FEATURE_COLS = [
    "RSI",
    "MACD_Hist",
    "ADX",
    "ATR_Pct",
    "RVOL",
    "MFI",
    "BB_Width",
    "ROC10",
    "RS_20",
    "ST_Dir",
    "Ichi_CloudPos",
    "Dist_EMA21",
    "Dist_EMA50",
    "Dist_EMA200",
    "BB_Squeeze_Flag",
    "OBV_Bull_Flag",
    "Bull_Div_Flag",
    "Sentiment_Score",
    "Social_Velocity",
    "Sentiment_Div_Flag",
    "Inst_Retail_Spread",
]


@dataclass
class MetaLabelResult:
    symbol: str
    win_probability_pct: float       # 0..100 calibrated Ensemble ML probability
    passed_filter: bool              # True if prob >= threshold (default 52%)
    verdict_tr: str                  # Turkish summary verdict
    oos_accuracy_pct: float
    oos_auc: float
    samples_trained: int
    top_features: list[dict[str, Any]]
    model_agreement_pct: float = 100.0
    ensemble_models: str = "ExtraTrees + LogReg + GNB"
    auc_reliable: bool = False
    cross_alpha_score: float | None = None
    alpha_decile: str | None = None
    cross_sectional_adjustment_pct: float = 0.0
    drift_status: str = "STABLE"
    drift_score: float = 0.0
    effective_threshold_pct: float = 52.0
    active_tp_atr_mult: float = 2.0
    active_sl_atr_mult: float = 1.5
    active_horizon: int = 15
    sentiment_adjustment_pct: float = 0.0
    sentiment_score: float | None = None
    social_velocity: float | None = None
    sentiment_divergence_type: str | None = None
    inst_retail_spread: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_meta_with_cross_sectional(
    base_prob_pct: float,
    cross_alpha_score: float | None,
    alpha_decile: str | None = None,
    oos_auc: float = 0.5,
) -> dict[str, Any]:
    """Calibrate time-series Meta-Labeling probability using cross-sectional factor rank."""
    base_p = float(np.clip(base_prob_pct, 5.0, 95.0))
    if cross_alpha_score is None:
        return {
            "calibrated_prob_pct": round(base_p, 1),
            "adjustment_pct": 0.0,
            "cross_alpha_score": None,
            "alpha_decile": alpha_decile,
        }
    cs_val = float(np.clip(cross_alpha_score, 0.0, 100.0))
    # Modest Bayesian-style log-odds/linear prior shift: +/-6.5% max, stronger when OOS AUC is weak
    scale = 0.12 if oos_auc >= 0.55 else 0.15
    shift = float(np.clip((cs_val - 50.0) * scale, -6.5, 6.5))
    if alpha_decile == "Q1" and shift > 0:
        shift = min(7.0, shift + 0.5)
    elif alpha_decile == "Q10" and shift < 0:
        shift = max(-7.0, shift - 0.5)
    calibrated = round(float(np.clip(base_p + shift, 5.0, 95.0)), 1)
    return {
        "calibrated_prob_pct": calibrated,
        "adjustment_pct": round(calibrated - base_p, 1),
        "cross_alpha_score": round(cs_val, 1),
        "alpha_decile": alpha_decile,
    }


def calibrate_meta_with_sentiment(
    base_prob_pct: float,
    sentiment_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply a bounded Bayesian-style prior shift using multi-channel sentiment & divergence."""
    base_p = float(np.clip(base_prob_pct, 5.0, 95.0))
    if not sentiment_data:
        return {
            "calibrated_prob_pct": round(base_p, 1),
            "adjustment_pct": 0.0,
            "sentiment_score": None,
            "social_velocity": None,
            "divergence_type": None,
            "inst_retail_spread": None,
        }
    s_score = float(np.clip(float(sentiment_data.get("sentiment_score") or 0.0), -100.0, 100.0))
    soc_vel = float(np.clip(float(sentiment_data.get("social_velocity") or 0.0), -100.0, 100.0))
    div_type = str(sentiment_data.get("divergence_type") or "NONE")
    div_str = float(np.clip(float(sentiment_data.get("divergence_strength") or 0.0), 0.0, 100.0))
    inst_s = float(sentiment_data.get("institutional_score") or 0.0)
    ret_s = float(
        sentiment_data.get("retail_score")
        if sentiment_data.get("retail_score") is not None
        else (sentiment_data.get("retail_fomo_score") or 0.0)
    )
    spread = float(
        sentiment_data.get("inst_retail_spread")
        if sentiment_data.get("inst_retail_spread") is not None
        else (inst_s - ret_s)
    )

    shift = (s_score * 0.03) + (soc_vel * 0.015) + (np.clip(spread, -80.0, 80.0) * 0.015)
    if div_type == "BULLISH_DIVERGENCE":
        shift += 2.0 + div_str * 0.03
    elif div_type == "BEARISH_EUPHORIA":
        shift -= 2.5 + div_str * 0.035
    shift = float(np.clip(shift, -6.0, 6.0))
    calibrated = round(float(np.clip(base_p + shift, 5.0, 95.0)), 1)
    return {
        "calibrated_prob_pct": calibrated,
        "adjustment_pct": round(calibrated - base_p, 1),
        "sentiment_score": round(s_score, 1),
        "social_velocity": round(soc_vel, 1),
        "divergence_type": div_type,
        "inst_retail_spread": round(spread, 1),
    }


def _build_feature_frame(
    ind: pd.DataFrame,
    sentiment_features: dict[str, float] | None = None,
) -> pd.DataFrame:
    f = pd.DataFrame(index=ind.index)
    close = ind["Close"].replace(0.0, np.nan)
    for c in ("RSI", "MACD_Hist", "ADX", "ATR_Pct", "RVOL", "MFI", "BB_Width", "ROC10", "RS_20", "ST_Dir", "Ichi_CloudPos"):
        f[c] = ind[c].astype(float) if c in ind else 0.0
    f["Dist_EMA21"] = (close - ind["EMA21"]) / close * 100.0
    f["Dist_EMA50"] = (close - ind["EMA50"]) / close * 100.0
    f["Dist_EMA200"] = (close - ind["EMA200"]) / close * 100.0
    f["BB_Squeeze_Flag"] = ind["BB_Squeeze"].astype(float) if "BB_Squeeze" in ind else 0.0
    if "OBV" in ind and "OBV_EMA20" in ind:
        f["OBV_Bull_Flag"] = (ind["OBV"] > ind["OBV_EMA20"]).astype(float)
    else:
        f["OBV_Bull_Flag"] = 0.0
    bull_r = ind["RSI_Bull_Div"].astype(float) if "RSI_Bull_Div" in ind else 0.0
    bull_m = ind["MACD_Bull_Div"].astype(float) if "MACD_Bull_Div" in ind else 0.0
    f["Bull_Div_Flag"] = np.clip(bull_r + bull_m, 0.0, 1.0)
    for sc_col in ("Sentiment_Score", "Social_Velocity", "Sentiment_Div_Flag", "Inst_Retail_Spread"):
        f[sc_col] = ind[sc_col].astype(float) if sc_col in ind else 0.0
    if sentiment_features and len(f) > 0:
        last_idx = f.index[-1]
        for sc_col in ("Sentiment_Score", "Social_Velocity", "Sentiment_Div_Flag", "Inst_Retail_Spread"):
            if sc_col in sentiment_features:
                f.at[last_idx, sc_col] = float(sentiment_features[sc_col])
    return f.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _triple_barrier_labels(
    df: pd.DataFrame,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.5,
    horizon: int = 15,
) -> pd.Series:
    """Compute Triple-Barrier labels strictly for historical rows up to len(df) - horizon - 1."""
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    atrs = df["ATR"].values
    n = len(df)
    labels = np.full(n, np.nan)

    for i in range(40, n - horizon):
        entry = closes[i]
        a = max(atrs[i], entry * 0.01)
        upper = entry + tp_atr_mult * a
        lower = entry - sl_atr_mult * a

        hit = np.nan
        for j in range(i + 1, i + horizon + 1):
            if lows[j] <= lower:
                hit = 0.0
                break
            if highs[j] >= upper:
                hit = 1.0
                break
        if np.isnan(hit):
            hit = 1.0 if closes[i + horizon] > entry else 0.0
        labels[i] = hit

    return pd.Series(labels, index=df.index)


def _make_ensemble(weights: dict[str, float] | None = None) -> list[tuple[float, Any]]:
    """Ultra-fast, low-RAM 3-model tabular ensemble (zero OpenMP thread explosion on Render Free Tier)."""
    w = weights or {}
    w_et = float(np.clip(w.get("extra_trees", 0.45), 0.05, 0.85))
    w_lr = float(np.clip(w.get("logreg", 0.35), 0.05, 0.85))
    w_nb = float(np.clip(w.get("gnb", 0.20), 0.05, 0.85))
    total_w = w_et + w_lr + w_nb
    w_et, w_lr, w_nb = w_et / total_w, w_lr / total_w, w_nb / total_w
    et = ExtraTreesClassifier(
        n_estimators=24,
        max_depth=4,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=1,
    )
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.45, max_iter=150, random_state=42),
    )
    nb = make_pipeline(
        StandardScaler(),
        GaussianNB(var_smoothing=1e-2),
    )
    return [(w_et, et), (w_lr, lr), (w_nb, nb)]


def _fit_predict_ensemble(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_eval: pd.DataFrame,
    ensemble_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    models = _make_ensemble(weights=ensemble_weights)
    blended = np.zeros(len(X_eval), dtype=float)
    per_model: list[np.ndarray] = []
    w_sum = 0.0
    for weight, mdl in models:
        try:
            mdl.fit(X_tr, y_tr)
            p = mdl.predict_proba(X_eval)[:, 1]
            blended += weight * p
            per_model.append(p)
            w_sum += weight
        except Exception:
            continue
    if w_sum <= 0:
        return np.full(len(X_eval), 0.5, dtype=float), []
    return blended / w_sum, per_model


def _apply_cross_sectional_calibration(
    res: MetaLabelResult,
    cross_alpha_score: float | None,
    alpha_decile: str | None,
    prob_threshold: float,
) -> MetaLabelResult:
    if cross_alpha_score is None:
        return res
    cal = calibrate_meta_with_cross_sectional(
        res.win_probability_pct,
        cross_alpha_score=cross_alpha_score,
        alpha_decile=alpha_decile,
        oos_auc=res.oos_auc,
    )
    new_prob = cal["calibrated_prob_pct"]
    passed = new_prob >= prob_threshold
    if new_prob >= 62.0 and res.auc_reliable:
        verdict = "Yüksek Topluluk ML Onayı (Güçlü)"
    elif new_prob >= prob_threshold:
        verdict = "Dengeli Topluluk ML Onayı"
    else:
        verdict = "Düşük ML Olasılığı (Sahte Kırılım Riski)"
    return MetaLabelResult(
        symbol=res.symbol,
        win_probability_pct=new_prob,
        passed_filter=passed,
        verdict_tr=verdict,
        oos_accuracy_pct=res.oos_accuracy_pct,
        oos_auc=res.oos_auc,
        samples_trained=res.samples_trained,
        top_features=res.top_features,
        model_agreement_pct=res.model_agreement_pct,
        ensemble_models=res.ensemble_models,
        auc_reliable=res.auc_reliable,
        cross_alpha_score=cal["cross_alpha_score"],
        alpha_decile=cal["alpha_decile"],
        cross_sectional_adjustment_pct=cal["adjustment_pct"],
        drift_status=res.drift_status,
        drift_score=res.drift_score,
        effective_threshold_pct=round(float(prob_threshold), 1),
        active_tp_atr_mult=res.active_tp_atr_mult,
        active_sl_atr_mult=res.active_sl_atr_mult,
        active_horizon=res.active_horizon,
        sentiment_adjustment_pct=res.sentiment_adjustment_pct,
        sentiment_score=res.sentiment_score,
        social_velocity=res.social_velocity,
        sentiment_divergence_type=res.sentiment_divergence_type,
        inst_retail_spread=res.inst_retail_spread,
    )


def _apply_sentiment_calibration(
    res: MetaLabelResult,
    sentiment_data: dict[str, Any] | None,
    prob_threshold: float,
) -> MetaLabelResult:
    if not sentiment_data:
        return res
    cal = calibrate_meta_with_sentiment(res.win_probability_pct, sentiment_data)
    new_prob = cal["calibrated_prob_pct"]
    passed = new_prob >= prob_threshold
    if new_prob >= 62.0 and res.auc_reliable:
        verdict = "Yüksek Topluluk ML Onayı (Güçlü)"
    elif new_prob >= prob_threshold:
        verdict = "Dengeli Topluluk ML Onayı"
    else:
        verdict = "Düşük ML Olasılığı (Sahte Kırılım Riski)"
    return MetaLabelResult(
        symbol=res.symbol,
        win_probability_pct=new_prob,
        passed_filter=passed,
        verdict_tr=verdict,
        oos_accuracy_pct=res.oos_accuracy_pct,
        oos_auc=res.oos_auc,
        samples_trained=res.samples_trained,
        top_features=res.top_features,
        model_agreement_pct=res.model_agreement_pct,
        ensemble_models=res.ensemble_models,
        auc_reliable=res.auc_reliable,
        cross_alpha_score=res.cross_alpha_score,
        alpha_decile=res.alpha_decile,
        cross_sectional_adjustment_pct=res.cross_sectional_adjustment_pct,
        drift_status=res.drift_status,
        drift_score=res.drift_score,
        effective_threshold_pct=round(float(prob_threshold), 1),
        active_tp_atr_mult=res.active_tp_atr_mult,
        active_sl_atr_mult=res.active_sl_atr_mult,
        active_horizon=res.active_horizon,
        sentiment_adjustment_pct=cal["adjustment_pct"],
        sentiment_score=cal["sentiment_score"],
        social_velocity=cal["social_velocity"],
        sentiment_divergence_type=cal["divergence_type"],
        inst_retail_spread=cal["inst_retail_spread"],
    )


def clear_ml_cache() -> None:
    """Invalidate cached Meta-Labeler predictions (e.g., after drift recalibration)."""
    _ML_CACHE.clear()


def evaluate_meta_probability(
    symbol: str,
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    horizon: int = 15,
    prob_threshold: float = 52.0,
    ind: pd.DataFrame | None = None,
    cross_alpha_score: float | None = None,
    alpha_decile: str | None = None,
    tp_atr_mult: float | None = None,
    sl_atr_mult: float | None = None,
    drift_state: DriftAwareMetaState | None = None,
    sentiment_data: dict[str, Any] | None = None,
) -> MetaLabelResult:
    """Train purged historical Triple-Barrier 3-Model Ensemble ML and score the latest bar (cached 30m)."""
    active_state = drift_state if drift_state is not None else get_active_drift_meta_state()
    eff_tp = round(float(tp_atr_mult if tp_atr_mult is not None else active_state.tp_atr_mult), 3)
    eff_sl = round(float(sl_atr_mult if sl_atr_mult is not None else active_state.sl_atr_mult), 3)
    eff_horizon = int(active_state.max_holding if horizon == 15 and active_state.max_holding else horizon)
    eff_threshold = round(max(float(prob_threshold), float(active_state.prob_threshold)), 1)
    eff_weights = active_state.ensemble_weights
    d_status = str(active_state.drift_status or "STABLE")
    d_score = round(float(active_state.composite_drift_score or 0.0), 1)

    if df is None or len(df) < 150:
        base_res = MetaLabelResult(
            symbol=symbol,
            win_probability_pct=50.0,
            passed_filter=True,
            verdict_tr="Yetersiz Geçmiş Veri (Nötr)",
            oos_accuracy_pct=50.0,
            oos_auc=0.5,
            samples_trained=0,
            top_features=[],
            model_agreement_pct=50.0,
            auc_reliable=False,
            drift_status=d_status,
            drift_score=d_score,
            effective_threshold_pct=eff_threshold,
            active_tp_atr_mult=eff_tp,
            active_sl_atr_mult=eff_sl,
            active_horizon=eff_horizon,
        )
        return _apply_cross_sectional_calibration(base_res, cross_alpha_score, alpha_decile, eff_threshold)

    last_dt = str(df.index[-1])[:10]
    w_sig = f"{eff_weights.get('extra_trees', 0.45):.2f}-{eff_weights.get('logreg', 0.35):.2f}-{eff_weights.get('gnb', 0.20):.2f}"
    cache_key = f"{symbol}:{len(df)}:{last_dt}:{eff_horizon}:{eff_tp}:{eff_sl}:{w_sig}"
    now = time.time()
    hit = _ML_CACHE.get(cache_key)
    if hit is not None and (now - hit[0]) < 1800.0:
        cached_res = hit[1]
        passed_now = cached_res.win_probability_pct >= eff_threshold
        if cached_res.win_probability_pct >= 62.0 and cached_res.auc_reliable:
            verdict_now = "Yüksek Topluluk ML Onayı (Güçlü)"
        elif passed_now:
            verdict_now = "Dengeli Topluluk ML Onayı"
        else:
            verdict_now = "Düşük ML Olasılığı (Sahte Kırılım Riski)"
        refreshed = MetaLabelResult(
            symbol=cached_res.symbol,
            win_probability_pct=cached_res.win_probability_pct,
            passed_filter=passed_now,
            verdict_tr=verdict_now,
            oos_accuracy_pct=cached_res.oos_accuracy_pct,
            oos_auc=cached_res.oos_auc,
            samples_trained=cached_res.samples_trained,
            top_features=cached_res.top_features,
            model_agreement_pct=cached_res.model_agreement_pct,
            ensemble_models=cached_res.ensemble_models,
            auc_reliable=cached_res.auc_reliable,
            drift_status=d_status,
            drift_score=d_score,
            effective_threshold_pct=eff_threshold,
            active_tp_atr_mult=eff_tp,
            active_sl_atr_mult=eff_sl,
            active_horizon=eff_horizon,
        )
        return _apply_cross_sectional_calibration(refreshed, cross_alpha_score, alpha_decile, eff_threshold)

    ind_df = ind if ind is not None else compute_indicators(df, benchmark_df=benchmark_df)
    sent_feats = None
    if sentiment_data:
        from bist_bot.sentiment import compute_sentiment_features_for_ml
        sent_feats = compute_sentiment_features_for_ml(sentiment_data)
    X_all = _build_feature_frame(ind_df, sentiment_features=sent_feats)
    y_all = _triple_barrier_labels(ind_df, tp_atr_mult=eff_tp, sl_atr_mult=eff_sl, horizon=eff_horizon)

    valid_mask = ~y_all.isna()
    X_valid = X_all[valid_mask]
    y_valid = y_all[valid_mask].astype(int)

    if len(X_valid) < 80 or y_valid.nunique() < 2:
        return MetaLabelResult(
            symbol=symbol,
            win_probability_pct=50.0,
            passed_filter=True,
            verdict_tr="Tek Sınıf / Yetersiz Örnek (Nötr)",
            oos_accuracy_pct=50.0,
            oos_auc=0.5,
            samples_trained=len(X_valid),
            top_features=[],
            model_agreement_pct=50.0,
            auc_reliable=False,
            drift_status=d_status,
            drift_score=d_score,
            effective_threshold_pct=eff_threshold,
            active_tp_atr_mult=eff_tp,
            active_sl_atr_mult=eff_sl,
            active_horizon=eff_horizon,
        )

    # Purged chronological split (72% train, embargo = horizon, ~28% OOS validation)
    split = int(len(X_valid) * 0.72)
    embargo = min(eff_horizon, max(5, len(X_valid) - split - 15))
    X_tr, y_tr = X_valid.iloc[:split], y_valid.iloc[:split]
    X_te, y_te = X_valid.iloc[split + embargo :], y_valid.iloc[split + embargo :]

    oos_acc = 50.0
    oos_auc = 0.5
    if len(X_te) >= 15 and y_tr.nunique() == 2 and y_te.nunique() == 2:
        probs_te, _ = _fit_predict_ensemble(X_tr, y_tr, X_te, ensemble_weights=eff_weights)
        preds_te = (probs_te >= 0.5).astype(int)
        oos_acc = round(float(accuracy_score(y_te, preds_te) * 100.0), 1)
        oos_auc = round(float(roc_auc_score(y_te, probs_te)), 3)

    # Final fit on all purged completed historical barriers (strictly excluding last `horizon` bars!)
    latest_arr, per_model = _fit_predict_ensemble(X_valid, y_valid, X_all.iloc[[-1]], ensemble_weights=eff_weights)
    latest_prob = float(latest_arr[0] * 100.0)

    # Shrink extreme probability slightly toward 50% if OOS AUC is weak (statistical humility)
    auc_reliable = oos_auc >= 0.52
    if not auc_reliable:
        latest_prob = 50.0 + (latest_prob - 50.0) * 0.65
    latest_prob = round(float(np.clip(latest_prob, 5.0, 95.0)), 1)

    if len(per_model) >= 2:
        spread = float(np.std([float(p[0] * 100.0) for p in per_model]))
        agreement = round(float(np.clip(100.0 - spread * 2.5, 40.0, 100.0)), 1)
    else:
        agreement = 75.0

    # Compute correlation-based feature salience for explainability
    corrs = X_valid.apply(
        lambda col: abs(float(np.corrcoef(col.values, y_valid.values)[0, 1])) if col.std() > 1e-9 else 0.0
    )
    top_feats = [
        {"feature": k, "importance": round(float(v), 3)}
        for k, v in corrs.sort_values(ascending=False).head(4).items()
    ]

    passed = latest_prob >= eff_threshold
    if latest_prob >= 62.0 and auc_reliable:
        verdict = "Yüksek Topluluk ML Onayı (Güçlü)"
    elif latest_prob >= eff_threshold:
        verdict = "Dengeli Topluluk ML Onayı"
    else:
        verdict = "Düşük ML Olasılığı (Sahte Kırılım Riski)"

    result = MetaLabelResult(
        symbol=symbol,
        win_probability_pct=latest_prob,
        passed_filter=passed,
        verdict_tr=verdict,
        oos_accuracy_pct=oos_acc,
        oos_auc=oos_auc,
        samples_trained=len(X_valid),
        top_features=top_feats,
        model_agreement_pct=agreement,
        ensemble_models="ExtraTrees + LogReg + GNB",
        auc_reliable=auc_reliable,
        drift_status=d_status,
        drift_score=d_score,
        effective_threshold_pct=eff_threshold,
        active_tp_atr_mult=eff_tp,
        active_sl_atr_mult=eff_sl,
        active_horizon=eff_horizon,
    )
    if len(_ML_CACHE) > 120:
        oldest = min(_ML_CACHE.items(), key=lambda kv: kv[1][0])[0]
        _ML_CACHE.pop(oldest, None)
    _ML_CACHE[cache_key] = (now, result)
    cal_res = _apply_cross_sectional_calibration(result, cross_alpha_score, alpha_decile, eff_threshold)
    return _apply_sentiment_calibration(cal_res, sentiment_data, eff_threshold)

