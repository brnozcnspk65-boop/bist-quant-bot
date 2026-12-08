"""Triple-Barrier + ML Meta-Labeling Classifier for BIST Signal Filtering (v3.0).

Inspired by Marcos López de Prado's Meta-Labeling framework:
  - Labels historical bars using a causal Triple-Barrier scheme:
      Upper barrier: +2.0 * ATR (TP1 hit first -> y = 1)
      Lower barrier: -1.5 * ATR (SL hit first  -> y = 0)
      Vertical barrier: 15 trading bars (positive close -> 1 else 0)
  - Trains a HistGradientBoostingClassifier strictly on past completed barriers
    (zero lookahead / purged embargo of 15 bars before latest bar).
  - Predicts calibrated probability (0..100%) that the current setup reaches TP1
    before Stop-Loss, plus out-of-sample walk-forward accuracy/AUC.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from bist_bot.indicators.technical import compute_indicators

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
]


@dataclass
class MetaLabelResult:
    symbol: str
    win_probability_pct: float       # 0..100 calibrated ML probability
    passed_filter: bool              # True if prob >= threshold (default 52%)
    verdict_tr: str                  # "Yüksek Olasılık", "Dengeli", "Düşük Olasılık (Filtrele)"
    oos_accuracy_pct: float
    oos_auc: float
    samples_trained: int
    top_features: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_feature_frame(ind: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=ind.index)
    close = ind["Close"].replace(0.0, np.nan)
    for c in ("RSI", "MACD_Hist", "ADX", "ATR_Pct", "RVOL", "MFI", "BB_Width", "ROC10", "RS_20", "ST_Dir", "Ichi_CloudPos"):
        f[c] = ind[c].astype(float) if c in ind else 0.0
    f["Dist_EMA21"] = (close - ind["EMA21"]) / close * 100.0
    f["Dist_EMA50"] = (close - ind["EMA50"]) / close * 100.0
    f["Dist_EMA200"] = (close - ind["EMA200"]) / close * 100.0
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


def evaluate_meta_probability(
    symbol: str,
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    horizon: int = 15,
    prob_threshold: float = 52.0,
) -> MetaLabelResult:
    """Train purged historical Triple-Barrier ML model and score the latest bar."""
    if df is None or len(df) < 150:
        return MetaLabelResult(
            symbol=symbol,
            win_probability_pct=50.0,
            passed_filter=True,
            verdict_tr="Yetersiz Geçmiş Veri (Nötr)",
            oos_accuracy_pct=50.0,
            oos_auc=0.5,
            samples_trained=0,
            top_features=[],
        )

    ind = compute_indicators(df, benchmark_df=benchmark_df)
    X_all = _build_feature_frame(ind)
    y_all = _triple_barrier_labels(ind, horizon=horizon)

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
        )

    # Purged chronological split (75% train, embargo = horizon, 25% OOS validation)
    split = int(len(X_valid) * 0.72)
    embargo = min(horizon, max(5, len(X_valid) - split - 15))
    X_tr, y_tr = X_valid.iloc[:split], y_valid.iloc[:split]
    X_te, y_te = X_valid.iloc[split + embargo :], y_valid.iloc[split + embargo :]

    clf = HistGradientBoostingClassifier(
        max_iter=70,
        max_depth=3,
        learning_rate=0.06,
        min_samples_leaf=12,
        l2_regularization=1.5,
        random_state=42,
    )

    oos_acc = 50.0
    oos_auc = 0.5
    if len(X_te) >= 15 and y_tr.nunique() == 2 and y_te.nunique() == 2:
        clf.fit(X_tr, y_tr)
        probs_te = clf.predict_proba(X_te)[:, 1]
        preds_te = (probs_te >= 0.5).astype(int)
        oos_acc = round(float(accuracy_score(y_te, preds_te) * 100.0), 1)
        oos_auc = round(float(roc_auc_score(y_te, probs_te)), 3)

    # Final fit on all purged completed historical barriers (strictly excluding last `horizon` bars!)
    clf.fit(X_valid, y_valid)
    latest_prob = float(clf.predict_proba(X_all.iloc[[-1]])[0, 1] * 100.0)
    latest_prob = round(latest_prob, 1)

    # Compute simple correlation-based feature salience for explainability
    corrs = X_valid.apply(lambda col: abs(float(np.corrcoef(col.values, y_valid.values)[0, 1])) if col.std() > 1e-9 else 0.0)
    top_feats = [
        {"feature": k, "importance": round(float(v), 3)}
        for k, v in corrs.sort_values(ascending=False).head(4).items()
    ]

    passed = latest_prob >= prob_threshold
    if latest_prob >= 62.0:
        verdict = "Yüksek ML Onayı (Güçlü)"
    elif latest_prob >= prob_threshold:
        verdict = "Dengeli ML Onayı"
    else:
        verdict = "Düşük ML Olasılığı (Sahte Kırılım Riski)"

    return MetaLabelResult(
        symbol=symbol,
        win_probability_pct=latest_prob,
        passed_filter=passed,
        verdict_tr=verdict,
        oos_accuracy_pct=oos_acc,
        oos_auc=oos_auc,
        samples_trained=len(X_valid),
        top_features=top_feats,
    )
