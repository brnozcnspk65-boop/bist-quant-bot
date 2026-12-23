"""Bayesian Hyperparameter Optimizer & Purged/Embargo Dynamic Walk-Forward Validator.

Features:
- Dual-backend Bayesian optimization:
  1. Optuna TPESampler + MedianPruner when ``optuna`` is installed.
  2. Deterministic NumPy TPE-surrogate (1D Gaussian KDE Parzen estimator) fallback.
- Purged & Embargo multi-layer dynamic Walk-Forward splits (rolling & anchored)
  preventing train/test leakage across overlapping swing trades.
- Overfitting guard metrics:
  - Walk-Forward Efficiency (WFE)
  - Deflated Sharpe Ratio (DSR, Bailey & Lopez de Prado 2014)
  - PBO-like rank consistency proxy & Spearman rank correlation
  - Parameter stability score across folds
  - Configurable hard overfitting gate before promoting evolved parameters
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from bist_bot.backtest.engine import run_backtest
from bist_bot.config import BotConfig, DEFAULT_CONFIG, StrategyWeights
from bist_bot.indicators.technical import compute_indicators

try:
    import optuna  # type: ignore[import-not-found]

    _OPTUNA_AVAILABLE = True
except Exception:
    optuna = None  # type: ignore[assignment]
    _OPTUNA_AVAILABLE = False

_EULER_GAMMA = 0.5772156649015329
_WEIGHT_KEYS = (
    "weight_trend",
    "weight_momentum",
    "weight_volume",
    "weight_structure",
    "weight_relative_strength",
)


def is_optuna_available() -> bool:
    """Return True when Optuna is importable in the current environment."""
    return bool(_OPTUNA_AVAILABLE)


@dataclass
class ParameterSpace:
    name: str
    low: float
    high: float
    step: float | None = None
    kind: str = "float"
    default: float | None = None

    def clamp_and_round(self, value: float) -> float:
        v = max(float(self.low), min(float(self.high), float(value)))
        if self.kind == "int":
            return float(int(round(v)))
        if self.step is not None and self.step > 0:
            steps = round((v - self.low) / self.step)
            v = self.low + steps * self.step
            v = max(float(self.low), min(float(self.high), v))
            return round(v, 6)
        return round(v, 6)

    def default_value(self) -> float:
        if self.default is not None:
            return self.clamp_and_round(self.default)
        return self.clamp_and_round((self.low + self.high) / 2.0)

    def normalize(self, value: float) -> float:
        span = max(float(self.high) - float(self.low), 1e-12)
        return max(0.0, min(1.0, (float(value) - float(self.low)) / span))

    def denormalize(self, u: float) -> float:
        return self.clamp_and_round(float(self.low) + max(0.0, min(1.0, float(u))) * (float(self.high) - float(self.low)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BayesianTrialRecord:
    trial_number: int
    params: dict[str, float]
    score: float
    sharpe: float = 0.0
    return_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    trades: int = 0
    state: str = "COMPLETE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BayesianOptimizationResult:
    backend_used: str
    best_params: dict[str, float]
    best_score: float
    best_trial_number: int
    n_trials_requested: int
    n_trials_completed: int
    n_trials_pruned: int
    convergence_history: list[float]
    trials: list[dict[str, Any]]
    trial_sharpes: list[float]
    dsr_report: dict[str, Any]
    seed: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OverfittingGateReport:
    passed: bool
    risk_level: str
    risk_label_tr: str
    checks: dict[str, bool]
    failed_checks: list[str]
    reasons_tr: list[str]
    wfe: float
    dsr: float
    pbo_proxy: float
    parameter_stability: float
    avg_oos_return_pct: float
    total_oos_trades: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DynamicWalkForwardFold:
    fold: int
    mode: str
    is_start: str
    is_end: str
    oos_start: str
    oos_end: str
    is_idx_start: int
    is_idx_end: int
    purge_bars: int
    oos_idx_start: int
    oos_idx_end: int
    embargo_bars: int
    embargo_idx_end: int
    best_params: dict[str, float]
    is_score: float
    is_return_pct: float
    is_sharpe: float
    oos_return_pct: float
    oos_bh_pct: float
    oos_sharpe: float
    oos_max_dd_pct: float
    oos_trades: int
    oos_win_rate_pct: float
    fold_wfe: float
    fold_dsr: float
    best_is_oos_rank_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DynamicWalkForwardResult:
    symbols: list[str]
    backend_used: str
    mode: str
    folds_count: int
    purge_bars: int
    embargo_bars: int
    n_trials_per_fold: int
    avg_is_return_pct: float
    avg_is_sharpe: float
    avg_oos_return_pct: float
    avg_oos_sharpe: float
    avg_oos_max_dd_pct: float
    compounded_oos_return_pct: float
    compounded_bh_return_pct: float
    alpha_vs_bh_pct: float
    total_oos_trades: int
    wfe_ratio: float
    deflated_sharpe: float
    dsr_report: dict[str, Any]
    pbo_proxy: float
    pbo_report: dict[str, Any]
    parameter_stability: float
    stability_report: dict[str, Any]
    recommended_params: dict[str, float]
    gate_report: dict[str, Any]
    folds: list[dict[str, Any]]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_default_parameter_space(include_weights: bool = True) -> list[ParameterSpace]:
    """Return bounded, BIST-safe strategy & risk hyperparameter space."""
    space = [
        ParameterSpace("buy_threshold", 30.0, 58.0, step=1.0, kind="float", default=42.0),
        ParameterSpace("sell_threshold", -45.0, -15.0, step=1.0, kind="float", default=-28.0),
        ParameterSpace("atr_stop_multiplier", 1.4, 3.0, step=0.1, kind="float", default=2.0),
        ParameterSpace("tp1_r_multiple", 1.4, 3.0, step=0.1, kind="float", default=2.0),
        ParameterSpace("tp2_r_multiple", 2.5, 5.0, step=0.25, kind="float", default=3.5),
        ParameterSpace("trailing_stop_pct", 2.5, 6.5, step=0.25, kind="float", default=4.0),
    ]
    if include_weights:
        space.extend(
            [
                ParameterSpace("weight_trend", 0.10, 0.50, step=0.05, kind="float", default=0.30),
                ParameterSpace("weight_momentum", 0.10, 0.45, step=0.05, kind="float", default=0.25),
                ParameterSpace("weight_volume", 0.05, 0.35, step=0.05, kind="float", default=0.20),
                ParameterSpace("weight_structure", 0.05, 0.30, step=0.05, kind="float", default=0.15),
                ParameterSpace("weight_relative_strength", 0.05, 0.25, step=0.05, kind="float", default=0.10),
            ]
        )
    return space


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation for inverse standard normal CDF."""
    pp = max(1e-12, min(1.0 - 1e-12, float(p)))
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow
    if pp < plow:
        q = math.sqrt(-2.0 * math.log(pp))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if pp <= phigh:
        q = pp - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - pp))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def compute_deflated_sharpe_ratio(
    returns: list[float] | np.ndarray | None = None,
    n_trials: int = 1,
    observed_sharpe: float | None = None,
    n_obs: int | None = None,
    skewness: float | None = None,
    kurtosis: float | None = None,
    sharpe_std: float | None = None,
    annualized: bool = True,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).

    Note: kurtosis is Pearson kurtosis (normal distribution == 3.0).
    """
    eff_trials = max(1, int(n_trials))
    ann_scale = math.sqrt(max(1.0, float(periods_per_year))) if annualized else 1.0

    arr = np.asarray(returns, dtype=float) if returns is not None else np.array([], dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size >= 3:
        eff_obs = int(arr.size) if n_obs is None else max(3, int(n_obs))
        mean_r = float(np.mean(arr))
        std_r = float(np.std(arr, ddof=1))
        sr_per = (mean_r / std_r) if std_r > 1e-12 else 0.0
        if observed_sharpe is not None:
            sr_per = float(observed_sharpe) / ann_scale
        if std_r > 1e-12:
            centered = (arr - mean_r) / std_r
            eff_skew = float(np.mean(centered**3)) if skewness is None else float(skewness)
            eff_kurt = float(np.mean(centered**4)) if kurtosis is None else float(kurtosis)
        else:
            eff_skew = 0.0 if skewness is None else float(skewness)
            eff_kurt = 3.0 if kurtosis is None else float(kurtosis)
    else:
        eff_obs = max(3, int(n_obs or 60))
        sr_per = (float(observed_sharpe or 0.0) / ann_scale)
        eff_skew = 0.0 if skewness is None else float(skewness)
        eff_kurt = 3.0 if kurtosis is None else float(kurtosis)

    if sharpe_std is not None and float(sharpe_std) > 1e-12:
        sr_std_per = float(sharpe_std) / ann_scale
    else:
        sr_std_per = 1.0 / math.sqrt(max(1.0, eff_obs - 1.0))

    if eff_trials > 1:
        p1 = min(1.0 - 1e-9, max(1e-9, 1.0 - 1.0 / eff_trials))
        p2 = min(1.0 - 1e-9, max(1e-9, 1.0 - 1.0 / (eff_trials * math.e)))
        sr0_per = sr_std_per * ((1.0 - _EULER_GAMMA) * _norm_ppf(p1) + _EULER_GAMMA * _norm_ppf(p2))
    else:
        sr0_per = 0.0

    denom_sq = (1.0 - eff_skew * sr_per + ((eff_kurt - 1.0) / 4.0) * (sr_per**2)) / max(1.0, eff_obs - 1.0)
    se_per = math.sqrt(max(1e-12, denom_sq))
    z_score = (sr_per - sr0_per) / se_per
    dsr = max(0.0, min(1.0, _norm_cdf(z_score)))

    return {
        "dsr": round(dsr, 4),
        "z_score": round(z_score, 4),
        "sr_hat": round(sr_per * ann_scale, 4),
        "expected_max_sr": round(sr0_per * ann_scale, 4),
        "sr_std_error": round(se_per * ann_scale, 4),
        "skewness": round(eff_skew, 4),
        "kurtosis": round(eff_kurt, 4),
        "n_obs": eff_obs,
        "n_trials": eff_trials,
    }


def compute_walk_forward_efficiency(is_values: list[float], oos_values: list[float]) -> float:
    """Compute Walk-Forward Efficiency (WFE = mean OOS / mean IS), clamped safely."""
    if not is_values or not oos_values:
        return 0.0
    avg_is = float(np.mean(is_values))
    avg_oos = float(np.mean(oos_values))
    if avg_is > 1e-6:
        eff = avg_oos / avg_is
    elif avg_oos > 0.0:
        eff = 1.0
    elif avg_oos == 0.0:
        eff = 0.0
    else:
        eff = -1.0
    return round(max(-2.0, min(3.0, eff)), 4)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    # Handle ties with mean rank
    unique_vals, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    for idx, cnt in enumerate(counts):
        if cnt > 1:
            mask = inverse == idx
            ranks[mask] = float(np.mean(ranks[mask]))
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def compute_rank_consistency_pbo(
    fold_is_scores: list[list[float]],
    fold_oos_scores: list[list[float]],
) -> dict[str, Any]:
    """Compute PBO-like rank consistency proxy and Spearman correlation across folds."""
    omegas: list[float] = []
    logits: list[float] = []
    spearmans: list[float] = []

    for is_row, oos_row in zip(fold_is_scores, fold_oos_scores):
        is_arr = np.asarray(is_row, dtype=float)
        oos_arr = np.asarray(oos_row, dtype=float)
        m = min(is_arr.size, oos_arr.size)
        if m < 2:
            continue
        is_arr = is_arr[:m]
        oos_arr = oos_arr[:m]
        best_is_idx = int(np.argmax(is_arr))
        oos_ranks = _average_ranks(oos_arr)
        omega = float(oos_ranks[best_is_idx]) / float(m + 1)
        omega_c = max(1e-4, min(1.0 - 1e-4, omega))
        omegas.append(omega)
        logits.append(math.log(omega_c / (1.0 - omega_c)))
        spearmans.append(_spearman_corr(is_arr, oos_arr))

    if not omegas:
        return {
            "pbo_proxy": 0.5,
            "mean_spearman": 0.0,
            "median_logit": 0.0,
            "mean_best_is_oos_rank_pct": 0.5,
            "folds_evaluated": 0,
        }

    pbo = float(np.mean([1.0 if o < 0.5 else 0.0 for o in omegas]))
    return {
        "pbo_proxy": round(pbo, 4),
        "mean_spearman": round(float(np.mean(spearmans)), 4),
        "median_logit": round(float(np.median(logits)), 4),
        "mean_best_is_oos_rank_pct": round(float(np.mean(omegas)), 4),
        "folds_evaluated": len(omegas),
    }


def compute_parameter_stability(
    fold_best_params: list[dict[str, float]],
    space: list[ParameterSpace],
) -> dict[str, Any]:
    """Measure parameter dispersion across Walk-Forward folds in [0, 1] (1 = perfectly stable)."""
    if not fold_best_params:
        return {"stability_score": 0.0, "per_param": {}, "normalized_stds": {}}
    if len(fold_best_params) == 1:
        return {
            "stability_score": 1.0,
            "per_param": {p.name: 1.0 for p in space},
            "normalized_stds": {p.name: 0.0 for p in space},
        }

    per_param: dict[str, float] = {}
    norm_stds: dict[str, float] = {}
    for p in space:
        vals = [float(fp[p.name]) for fp in fold_best_params if p.name in fp]
        if len(vals) < 2:
            per_param[p.name] = 1.0
            norm_stds[p.name] = 0.0
            continue
        norm_vals = [p.normalize(v) for v in vals]
        std_n = float(np.std(norm_vals))
        norm_stds[p.name] = round(std_n, 4)
        per_param[p.name] = round(max(0.0, min(1.0, 1.0 - 2.0 * std_n)), 4)

    overall = float(np.mean(list(per_param.values()))) if per_param else 1.0
    return {
        "stability_score": round(overall, 4),
        "per_param": per_param,
        "normalized_stds": norm_stds,
    }


def evaluate_overfitting_gate(
    wfe: float,
    dsr: float,
    pbo_proxy: float,
    parameter_stability: float,
    avg_oos_return_pct: float,
    total_oos_trades: int,
    min_wfe: float = 0.40,
    min_dsr: float = 0.50,
    max_pbo_proxy: float = 0.60,
    min_stability: float = 0.45,
    min_oos_return_pct: float = 0.0,
    min_oos_trades: int = 3,
) -> OverfittingGateReport:
    """Hard promotion gate preventing overfitted strategies from reaching production."""
    checks = {
        "wfe": float(wfe) >= float(min_wfe),
        "dsr": float(dsr) >= float(min_dsr),
        "pbo_proxy": float(pbo_proxy) <= float(max_pbo_proxy),
        "parameter_stability": float(parameter_stability) >= float(min_stability),
        "oos_return": float(avg_oos_return_pct) >= float(min_oos_return_pct),
        "oos_trades": int(total_oos_trades) >= int(min_oos_trades),
    }
    reasons: list[str] = []
    if not checks["wfe"]:
        reasons.append(f"WFE ({wfe:.2f}) minimum eşiğin ({min_wfe:.2f}) altında.")
    if not checks["dsr"]:
        reasons.append(f"Deflated Sharpe ({dsr:.2f}) minimum eşiğin ({min_dsr:.2f}) altında.")
    if not checks["pbo_proxy"]:
        reasons.append(f"PBO sıra tutarsızlığı ({pbo_proxy:.2f}) maksimum eşiği ({max_pbo_proxy:.2f}) aşıyor.")
    if not checks["parameter_stability"]:
        reasons.append(f"Parametre kararlılığı ({parameter_stability:.2f}) minimum eşiğin ({min_stability:.2f}) altında.")
    if not checks["oos_return"]:
        reasons.append(f"Ortalama OOS getirisi (%{avg_oos_return_pct:.2f}) hedefin (%{min_oos_return_pct:.2f}) altında.")
    if not checks["oos_trades"]:
        reasons.append(f"Toplam OOS işlem sayısı ({total_oos_trades}) yetersiz (min: {min_oos_trades}).")

    failed = [k for k, ok in checks.items() if not ok]
    passed = len(failed) == 0
    if passed:
        risk_level = "LOW"
        risk_label = "Düşük Aşırı Öğrenme Riski (Onay Kapısı Geçildi)"
    elif len(failed) <= 2:
        risk_level = "MEDIUM"
        risk_label = "Orta Aşırı Öğrenme Riski (Seçici Kontroller Başarısız)"
    else:
        risk_level = "HIGH"
        risk_label = "Yüksek Aşırı Öğrenme Riski (Terfi Engellendi)"

    return OverfittingGateReport(
        passed=passed,
        risk_level=risk_level,
        risk_label_tr=risk_label,
        checks=checks,
        failed_checks=failed,
        reasons_tr=reasons,
        wfe=round(float(wfe), 4),
        dsr=round(float(dsr), 4),
        pbo_proxy=round(float(pbo_proxy), 4),
        parameter_stability=round(float(parameter_stability), 4),
        avg_oos_return_pct=round(float(avg_oos_return_pct), 2),
        total_oos_trades=int(total_oos_trades),
    )


def create_purged_embargo_splits(
    n_bars: int,
    n_folds: int = 3,
    mode: str = "rolling",
    purge_bars: int = 5,
    embargo_bars: int = 5,
    is_ratio: float = 0.55,
    min_is_bars: int = 100,
    min_oos_bars: int = 40,
) -> list[dict[str, int]]:
    """Generate leak-free Purged/Embargo Walk-Forward index splits (rolling or anchored)."""
    mode_norm = str(mode or "rolling").strip().lower()
    if mode_norm not in ("rolling", "anchored"):
        raise ValueError(f"Geçersiz Walk-Forward modu: {mode}. 'rolling' veya 'anchored' olmalı.")
    n = int(n_bars)
    folds = max(1, int(n_folds))
    purge = max(0, int(purge_bars))
    embargo = max(0, int(embargo_bars))

    total_gap = purge + embargo
    usable = n - folds * purge
    if usable < min_is_bars + min_oos_bars:
        raise ValueError(
            f"Purged/Embargo Walk-Forward için yeterli bar yok (mevcut: {n}, purge: {purge}, embargo: {embargo})."
        )

    # Compute fold OOS step so all requested folds fit cleanly inside n bars
    desired_is = max(min_is_bars, int(usable * max(0.30, min(0.75, float(is_ratio)))))
    rem_for_oos = n - desired_is - folds * purge - max(0, folds - 1) * embargo
    if rem_for_oos < folds * min_oos_bars:
        max_is = n - folds * min_oos_bars - folds * purge - max(0, folds - 1) * embargo
        if max_is < min_is_bars:
            # Gracefully lower fold count only if strictly needed for tiny histories
            while folds > 1:
                folds -= 1
                max_is = n - folds * min_oos_bars - folds * purge - max(0, folds - 1) * embargo
                if max_is >= min_is_bars:
                    break
            if max_is < min_is_bars:
                raise ValueError(
                    f"Purged/Embargo Walk-Forward için bar sayısı yetersiz (mevcut: {n}, purge: {purge}, embargo: {embargo})."
                )
        desired_is = max_is
        rem_for_oos = n - desired_is - folds * purge - max(0, folds - 1) * embargo

    oos_len = max(min_oos_bars, rem_for_oos // folds)
    splits: list[dict[str, int]] = []

    for f in range(folds):
        if mode_norm == "anchored":
            is_idx_start = 0
            is_idx_end = desired_is + f * (oos_len + total_gap)
        else:
            is_idx_start = f * (oos_len + total_gap)
            is_idx_end = is_idx_start + desired_is

        oos_idx_start = is_idx_end + purge
        oos_idx_end = min(n, oos_idx_start + oos_len)
        if oos_idx_end - oos_idx_start < min_oos_bars:
            break
        embargo_idx_end = min(n, oos_idx_end + embargo)
        splits.append(
            {
                "fold": f + 1,
                "is_idx_start": int(is_idx_start),
                "is_idx_end": int(is_idx_end),
                "purge_bars": int(purge),
                "oos_idx_start": int(oos_idx_start),
                "oos_idx_end": int(oos_idx_end),
                "embargo_bars": int(embargo),
                "embargo_idx_end": int(embargo_idx_end),
            }
        )

    if not splits:
        raise ValueError("Geçerli Purged/Embargo Walk-Forward dilimi oluşturulamadı.")
    return splits


def _normalize_weights_from_params(params: dict[str, float]) -> dict[str, float] | None:
    if not any(k in params for k in _WEIGHT_KEYS):
        return None
    defaults = {
        "weight_trend": 0.30,
        "weight_momentum": 0.25,
        "weight_volume": 0.20,
        "weight_structure": 0.15,
        "weight_relative_strength": 0.10,
    }
    clamped = {k: max(0.05, min(0.50, float(params.get(k, defaults[k])))) for k in _WEIGHT_KEYS}
    total = sum(clamped.values()) or 1.0
    norm = {k: round(v / total, 4) for k, v in clamped.items()}
    diff = round(1.0 - sum(norm.values()), 4)
    norm["weight_trend"] = round(max(0.05, min(0.55, norm["weight_trend"] + diff)), 4)
    return norm


def _log_parzen_density(x_norm: float, samples: np.ndarray, bandwidth: float) -> float:
    """1D Gaussian KDE log-density with tiny uniform floor for numerical stability."""
    bw = max(0.04, float(bandwidth))
    diffs = (float(x_norm) - samples) / bw
    vals = np.exp(-0.5 * diffs * diffs) / (bw * math.sqrt(2.0 * math.pi))
    dens = float(np.mean(vals)) * 0.92 + 0.08
    return math.log(max(dens, 1e-12))


def _sample_numpy_tpe_candidate(
    rng: np.random.Generator,
    space: list[ParameterSpace],
    history: list[BayesianTrialRecord],
    gamma: float = 0.25,
    n_ei_candidates: int = 24,
) -> dict[str, float]:
    """Sample next hyperparameter candidate using deterministic 1D Gaussian-KDE TPE surrogate."""
    m = len(history)
    if m < 4:
        return {p.name: p.denormalize(float(rng.uniform(0.0, 1.0))) for p in space}

    sorted_hist = sorted(history, key=lambda t: t.score, reverse=True)
    n_good = max(2, min(m - 1, int(math.ceil(m * gamma))))
    good_trials = sorted_hist[:n_good]
    bad_trials = sorted_hist[n_good:]

    good_u = {p.name: np.array([p.normalize(t.params[p.name]) for t in good_trials], dtype=float) for p in space}
    bad_u = {p.name: np.array([p.normalize(t.params[p.name]) for t in bad_trials], dtype=float) for p in space}

    bw_good: dict[str, float] = {}
    bw_bad: dict[str, float] = {}
    for p in space:
        sg = float(np.std(good_u[p.name]))
        sb = float(np.std(bad_u[p.name]))
        bw_good[p.name] = max(0.06, min(0.35, 1.06 * max(sg, 0.08) * (len(good_trials) ** -0.2))) if sg >= 0 else 0.15
        bw_bad[p.name] = max(0.08, min(0.45, 1.06 * max(sb, 0.10) * (len(bad_trials) ** -0.2))) if sb >= 0 else 0.22

    best_cand: dict[str, float] | None = None
    best_log_ratio = -1e18
    for _ in range(n_ei_candidates):
        cand: dict[str, float] = {}
        log_ratio = 0.0
        for p in space:
            if float(rng.uniform()) < 0.12:
                u = float(rng.uniform(0.0, 1.0))
            else:
                center = float(good_u[p.name][int(rng.integers(0, len(good_trials)))])
                u = float(np.clip(rng.normal(center, bw_good[p.name]), 0.0, 1.0))
            log_ratio += _log_parzen_density(u, good_u[p.name], bw_good[p.name]) - _log_parzen_density(
                u, bad_u[p.name], bw_bad[p.name]
            )
            cand[p.name] = p.denormalize(u)
        if log_ratio > best_log_ratio:
            best_log_ratio = log_ratio
            best_cand = cand

    assert best_cand is not None
    return best_cand


def _coerce_objective_output(out: Any) -> dict[str, Any]:
    if isinstance(out, dict):
        return {
            "score": float(out.get("score", -999.0)),
            "sharpe": float(out.get("sharpe", 0.0)),
            "return_pct": float(out.get("return_pct", 0.0)),
            "max_drawdown_pct": float(out.get("max_drawdown_pct", 0.0)),
            "trades": int(out.get("trades", 0)),
            "pruned": bool(out.get("pruned", False)),
        }
    val = float(out)
    return {"score": val, "sharpe": 0.0, "return_pct": 0.0, "max_drawdown_pct": 0.0, "trades": 0, "pruned": False}


def _apply_params_to_cfg(base_cfg: BotConfig, params: dict[str, float]) -> BotConfig:
    cfg = deepcopy(base_cfg)
    if "atr_stop_multiplier" in params:
        cfg.risk.atr_stop_multiplier = max(0.5, float(params["atr_stop_multiplier"]))
    if "tp1_r_multiple" in params:
        cfg.risk.tp1_r_multiple = max(0.5, float(params["tp1_r_multiple"]))
    if "tp2_r_multiple" in params:
        cfg.risk.tp2_r_multiple = max(cfg.risk.tp1_r_multiple + 0.25, float(params["tp2_r_multiple"]))
    norm_w = _normalize_weights_from_params(params)
    if norm_w is not None:
        cfg.weights = StrategyWeights(
            trend=norm_w["weight_trend"],
            momentum=norm_w["weight_momentum"],
            volume=norm_w["weight_volume"],
            structure=norm_w["weight_structure"],
            relative_strength=norm_w["weight_relative_strength"],
        )
    return cfg


def _calc_warmup_pad(oos_len: int, oos_start: int) -> int:
    desired = min(65, max(25, oos_len // 4))
    return max(0, min(desired, oos_start))


def _equity_curve_to_returns(equity_curve: list[dict[str, Any]], start_date: str | None = None) -> np.ndarray:
    if not equity_curve:
        return np.array([], dtype=float)
    vals = [
        float(pt["equity"])
        for pt in equity_curve
        if start_date is None or str(pt.get("date", "")) >= start_date
    ]
    if len(vals) < 3:
        return np.array([], dtype=float)
    arr = np.asarray(vals, dtype=float)
    prev = arr[:-1]
    valid = prev > 0
    if not np.any(valid):
        return np.array([], dtype=float)
    return (arr[1:][valid] - prev[valid]) / prev[valid]


def _score_backtest_metrics(avg_ret: float, avg_sharpe: float, avg_dd: float, trades: int) -> float:
    score = avg_ret * 0.50 + avg_sharpe * 14.0 - abs(avg_dd) * 0.40
    if trades == 0:
        score -= 10.0
    return round(float(score), 4)


def _resolve_backend(backend: str) -> str:
    req = str(backend or "auto").strip().lower()
    if req == "optuna":
        return "optuna_tpe" if _OPTUNA_AVAILABLE else "numpy_tpe"
    if req == "numpy_tpe":
        return "numpy_tpe"
    return "optuna_tpe" if _OPTUNA_AVAILABLE else "numpy_tpe"


def optimize_strategy_bayesian(
    objective_fn: Callable[[dict[str, float]], float | dict[str, Any]],
    parameter_space: list[ParameterSpace] | None = None,
    n_trials: int = 20,
    backend: str = "auto",
    seed: int = 42,
    n_obs_for_dsr: int = 120,
    evaluate_default_first: bool = True,
) -> BayesianOptimizationResult:
    """Run Bayesian hyperparameter optimization using Optuna TPESampler or deterministic NumPy TPE fallback."""
    t0 = time.time()
    space = parameter_space or get_default_parameter_space(include_weights=True)
    trials_req = max(2, int(n_trials))
    used_backend = _resolve_backend(backend)
    rng = np.random.default_rng(int(seed))

    records: list[BayesianTrialRecord] = []
    convergence: list[float] = []
    best_score = -1e18
    best_params: dict[str, float] = {p.name: p.default_value() for p in space}
    best_trial_num = 0
    pruned_count = 0

    def _record_eval(trial_num: int, params: dict[str, float], res: dict[str, Any]) -> None:
        nonlocal best_score, best_params, best_trial_num, pruned_count
        sc = float(res["score"])
        if not math.isfinite(sc):
            sc = -999.0
        state = "PRUNED" if res.get("pruned") else "COMPLETE"
        if state == "PRUNED":
            pruned_count += 1
        rec = BayesianTrialRecord(
            trial_number=trial_num,
            params={k: float(v) for k, v in params.items()},
            score=round(sc, 6),
            sharpe=round(float(res.get("sharpe", 0.0)), 4),
            return_pct=round(float(res.get("return_pct", 0.0)), 4),
            max_drawdown_pct=round(float(res.get("max_drawdown_pct", 0.0)), 4),
            trades=int(res.get("trades", 0)),
            state=state,
        )
        records.append(rec)
        if state == "COMPLETE" and sc > best_score:
            best_score = sc
            best_params = dict(rec.params)
            best_trial_num = trial_num
        convergence.append(round(best_score if best_score > -1e17 else sc, 6))

    if used_backend == "optuna_tpe" and optuna is not None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=int(seed))
        pruner = optuna.pruners.MedianPruner(n_startup_trials=max(3, trials_req // 4), n_warmup_steps=1)
        study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

        if evaluate_default_first:
            study.enqueue_trial({p.name: p.default_value() for p in space})

        def _optuna_obj(trial: Any) -> float:
            params: dict[str, float] = {}
            for p in space:
                if p.kind == "int":
                    params[p.name] = float(trial.suggest_int(p.name, int(p.low), int(p.high)))
                elif p.step is not None and p.step > 0:
                    params[p.name] = float(trial.suggest_float(p.name, float(p.low), float(p.high), step=float(p.step)))
                else:
                    params[p.name] = float(trial.suggest_float(p.name, float(p.low), float(p.high)))
            raw = _coerce_objective_output(objective_fn(params))
            trial.report(float(raw["score"]), step=0)
            _record_eval(int(trial.number), params, raw)
            if raw.get("pruned"):
                raise optuna.exceptions.TrialPruned()
            return float(raw["score"])

        study.optimize(_optuna_obj, n_trials=trials_req, show_progress_bar=False)
    else:
        used_backend = "numpy_tpe"
        n_startup = max(3, min(8, trials_req // 3))
        for t_idx in range(trials_req):
            if t_idx == 0 and evaluate_default_first:
                cand = {p.name: p.default_value() for p in space}
            elif t_idx < n_startup:
                cand = {p.name: p.denormalize(float(rng.uniform(0.0, 1.0))) for p in space}
            else:
                cand = _sample_numpy_tpe_candidate(rng, space, records)
            raw = _coerce_objective_output(objective_fn(cand))
            _record_eval(t_idx, cand, raw)

    trial_sharpes = [r.sharpe for r in records if r.state == "COMPLETE"]
    sr_std = float(np.std(trial_sharpes)) if len(trial_sharpes) > 1 else 0.0
    best_sr = float(next((r.sharpe for r in records if r.trial_number == best_trial_num), 0.0))
    dsr_report = compute_deflated_sharpe_ratio(
        returns=None,
        n_trials=max(1, len(records)),
        observed_sharpe=best_sr,
        n_obs=max(10, int(n_obs_for_dsr)),
        sharpe_std=sr_std if sr_std > 1e-6 else None,
    )
    elapsed = round((time.time() - t0) * 1000.0, 2)
    return BayesianOptimizationResult(
        backend_used=used_backend,
        best_params=best_params,
        best_score=round(best_score if best_score > -1e17 else -999.0, 6),
        best_trial_number=best_trial_num,
        n_trials_requested=trials_req,
        n_trials_completed=len(records) - pruned_count,
        n_trials_pruned=pruned_count,
        convergence_history=convergence,
        trials=[r.to_dict() for r in records],
        trial_sharpes=trial_sharpes,
        dsr_report=dsr_report,
        seed=int(seed),
        elapsed_ms=elapsed,
    )


def _align_benchmark_up_to(benchmark_df: pd.DataFrame | None, end_ts: Any) -> pd.DataFrame | None:
    if benchmark_df is None or len(benchmark_df) == 0:
        return None
    try:
        sliced = benchmark_df.loc[:end_ts]
        return sliced if len(sliced) >= 20 else None
    except Exception:
        return benchmark_df


def _prepare_fold_eval_pack(
    ohlcv_map: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None,
    split: dict[str, int],
    use_regime_filter: bool,
) -> dict[str, Any]:
    is_start = split["is_idx_start"]
    is_end = split["is_idx_end"]
    oos_start = split["oos_idx_start"]
    oos_end = split["oos_idx_end"]
    oos_len = oos_end - oos_start

    is_items: dict[str, dict[str, Any]] = {}
    oos_items: dict[str, dict[str, Any]] = {}

    for sym, df in ohlcv_map.items():
        if df is None or len(df) < oos_end:
            continue
        is_df = df.iloc[is_start:is_end]
        if len(is_df) < 40:
            continue
        is_end_ts = is_df.index[-1]
        is_bench = _align_benchmark_up_to(benchmark_df, is_end_ts) if use_regime_filter else None
        is_ind = compute_indicators(is_df, benchmark_df=is_bench)
        is_bench_bull = None
        if is_bench is not None and len(is_bench) >= 60:
            bi = compute_indicators(is_bench)
            is_bench_bull = (bi["Close"] >= bi["EMA50"]) | (bi["EMA50"] >= bi["EMA200"])
        is_items[sym] = {
            "df": is_df,
            "ind": is_ind,
            "bench": is_bench,
            "bench_bull": is_bench_bull,
        }

        pad = _calc_warmup_pad(oos_len, oos_start)
        oos_df = df.iloc[oos_start - pad : oos_end]
        oos_eval_date = str(df.index[oos_start])[:10]
        oos_end_ts = df.index[oos_end - 1]
        oos_bench = _align_benchmark_up_to(benchmark_df, oos_end_ts) if use_regime_filter else None
        oos_ind = compute_indicators(oos_df, benchmark_df=oos_bench)
        oos_bench_bull = None
        if oos_bench is not None and len(oos_bench) >= 60:
            bi_o = compute_indicators(oos_bench)
            oos_bench_bull = (bi_o["Close"] >= bi_o["EMA50"]) | (bi_o["EMA50"] >= bi_o["EMA200"])
        oos_items[sym] = {
            "df": oos_df,
            "ind": oos_ind,
            "bench": oos_bench,
            "bench_bull": oos_bench_bull,
            "oos_eval_date": oos_eval_date,
        }

    return {"is_items": is_items, "oos_items": oos_items}


def _eval_params_on_items(
    items: dict[str, dict[str, Any]],
    params: dict[str, float],
    base_cfg: BotConfig,
    initial_capital: float,
    use_regime_filter: bool,
    use_market_impact: bool,
    algo_mode: str,
    is_oos: bool = False,
) -> dict[str, Any]:
    cfg = _apply_params_to_cfg(base_cfg, params)
    buy_thr = float(params.get("buy_threshold", 42.0))
    sell_thr = float(params.get("sell_threshold", -28.0))
    trail_mult = max(1.0, float(params.get("trailing_stop_pct", 4.0)) * 0.625)

    rets: list[float] = []
    bhs: list[float] = []
    sharpes: list[float] = []
    dds: list[float] = []
    wrs: list[float] = []
    trades_tot = 0
    daily_ret_buckets: list[np.ndarray] = []

    for sym, pack in items.items():
        try:
            bt = run_backtest(
                symbol=sym,
                df=pack["df"],
                benchmark_df=pack["bench"],
                timeframe="1d",
                initial_capital=initial_capital,
                buy_threshold=buy_thr,
                sell_threshold=sell_thr,
                use_regime_filter=use_regime_filter,
                config=cfg,
                precomputed_ind=pack["ind"],
                precomputed_bench_bull=pack["bench_bull"],
                use_market_impact=use_market_impact,
                algo_mode=algo_mode,
                trail_atr_multiplier=trail_mult,
            )
            rets.append(float(bt.total_return_pct))
            bhs.append(float(bt.buy_and_hold_pct))
            sharpes.append(float(bt.sharpe_ratio))
            dds.append(float(bt.max_drawdown_pct))
            wrs.append(float(bt.win_rate_pct))
            trades_tot += int(bt.total_trades)
            if is_oos:
                dr = _equity_curve_to_returns(bt.equity_curve, start_date=pack.get("oos_eval_date"))
                if dr.size >= 2:
                    daily_ret_buckets.append(dr)
        except Exception:
            continue

    if not rets:
        return {
            "score": -999.0,
            "return_pct": 0.0,
            "bh_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "trades": 0,
            "daily_returns": [],
        }

    avg_ret = float(np.mean(rets))
    avg_bh = float(np.mean(bhs))
    avg_sh = float(np.mean(sharpes))
    avg_dd = float(np.mean(dds))
    avg_wr = float(np.mean(wrs))
    daily_avg: list[float] = []
    if daily_ret_buckets:
        min_len = min(arr.size for arr in daily_ret_buckets)
        aligned = np.vstack([arr[-min_len:] for arr in daily_ret_buckets])
        daily_avg = [float(x) for x in np.mean(aligned, axis=0)]

    return {
        "score": _score_backtest_metrics(avg_ret, avg_sh, avg_dd, trades_tot),
        "return_pct": round(avg_ret, 2),
        "bh_pct": round(avg_bh, 2),
        "sharpe": round(avg_sh, 2),
        "max_drawdown_pct": round(avg_dd, 2),
        "win_rate_pct": round(avg_wr, 1),
        "trades": trades_tot,
        "daily_returns": daily_avg,
    }


def run_dynamic_walk_forward(
    df: pd.DataFrame | None = None,
    ohlcv_map: dict[str, pd.DataFrame] | None = None,
    benchmark_df: pd.DataFrame | None = None,
    symbol: str = "THYAO",
    n_folds: int = 3,
    mode: str = "rolling",
    purge_bars: int = 5,
    embargo_bars: int = 5,
    is_ratio: float = 0.55,
    n_trials: int = 10,
    backend: str = "auto",
    parameter_space: list[ParameterSpace] | None = None,
    include_weights: bool = True,
    initial_capital: float = 250_000.0,
    use_regime_filter: bool = True,
    use_market_impact: bool = False,
    algo_mode: str = "INSTANT",
    min_wfe: float = 0.40,
    min_dsr: float = 0.50,
    max_pbo_proxy: float = 0.60,
    min_stability: float = 0.45,
    min_oos_return_pct: float = 0.0,
    min_oos_trades: int = 3,
    seed: int = 42,
    config: BotConfig | None = None,
) -> DynamicWalkForwardResult:
    """Execute multi-layer Purged/Embargo Dynamic Walk-Forward with Bayesian optimization & overfitting gate."""
    t0 = time.time()
    base_cfg = config or DEFAULT_CONFIG
    space = parameter_space or get_default_parameter_space(include_weights=include_weights)

    data_map: dict[str, pd.DataFrame] = {}
    if isinstance(ohlcv_map, dict) and ohlcv_map:
        data_map = {k: v for k, v in ohlcv_map.items() if v is not None and len(v) > 0}
    elif df is not None and len(df) > 0:
        data_map = {symbol: df}
    if not data_map:
        raise ValueError("Dinamik Walk-Forward için geçerli fiyat verisi bulunamadı.")

    # Use shortest common history length to keep synchronized splits across symbols
    ref_sym = min(data_map.keys(), key=lambda s: len(data_map[s]))
    ref_df = data_map[ref_sym]
    splits = create_purged_embargo_splits(
        n_bars=len(ref_df),
        n_folds=n_folds,
        mode=mode,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
        is_ratio=is_ratio,
    )

    folds_out: list[DynamicWalkForwardFold] = []
    fold_best_params: list[dict[str, float]] = []
    fold_is_scores_all: list[list[float]] = []
    fold_oos_scores_all: list[list[float]] = []
    oos_daily_returns_all: list[float] = []
    is_returns: list[float] = []
    is_sharpes: list[float] = []
    oos_returns: list[float] = []
    oos_sharpes: list[float] = []
    oos_dds: list[float] = []
    comp_oos = 1.0
    comp_bh = 1.0
    total_oos_trades = 0
    total_trials_searched = 0
    used_backend = _resolve_backend(backend)

    for sp in splits:
        pack = _prepare_fold_eval_pack(data_map, benchmark_df, sp, use_regime_filter=use_regime_filter)
        if not pack["is_items"] or not pack["oos_items"]:
            continue

        def _is_obj(params: dict[str, float]) -> dict[str, Any]:
            return _eval_params_on_items(
                items=pack["is_items"],
                params=params,
                base_cfg=base_cfg,
                initial_capital=initial_capital,
                use_regime_filter=use_regime_filter,
                use_market_impact=use_market_impact,
                algo_mode=algo_mode,
                is_oos=False,
            )

        opt = optimize_strategy_bayesian(
            objective_fn=_is_obj,
            parameter_space=space,
            n_trials=n_trials,
            backend=backend,
            seed=int(seed) + sp["fold"] * 101,
            n_obs_for_dsr=max(20, sp["is_idx_end"] - sp["is_idx_start"]),
            evaluate_default_first=True,
        )
        used_backend = opt.backend_used
        total_trials_searched += max(1, len(opt.trials))

        best_is_rec = next((t for t in opt.trials if t["trial_number"] == opt.best_trial_number), opt.trials[0])
        oos_best = _eval_params_on_items(
            items=pack["oos_items"],
            params=opt.best_params,
            base_cfg=base_cfg,
            initial_capital=initial_capital,
            use_regime_filter=use_regime_filter,
            use_market_impact=use_market_impact,
            algo_mode=algo_mode,
            is_oos=True,
        )

        # Evaluate top candidate subset (up to 6 diverse IS trials) on OOS for PBO rank consistency
        sorted_trials = sorted(opt.trials, key=lambda t: float(t["score"]), reverse=True)
        pbo_subset = sorted_trials[: min(6, len(sorted_trials))]
        is_sub_scores: list[float] = []
        oos_sub_scores: list[float] = []
        for tr in pbo_subset:
            is_sub_scores.append(float(tr["score"]))
            if int(tr["trial_number"]) == int(opt.best_trial_number):
                oos_sub_scores.append(float(oos_best["score"]))
            else:
                ev = _eval_params_on_items(
                    items=pack["oos_items"],
                    params=tr["params"],
                    base_cfg=base_cfg,
                    initial_capital=initial_capital,
                    use_regime_filter=use_regime_filter,
                    use_market_impact=use_market_impact,
                    algo_mode=algo_mode,
                    is_oos=False,
                )
                oos_sub_scores.append(float(ev["score"]))
        fold_is_scores_all.append(is_sub_scores)
        fold_oos_scores_all.append(oos_sub_scores)

        # Compute best IS trial's percentile rank inside OOS subset
        if len(oos_sub_scores) >= 2:
            r_oos = _average_ranks(np.asarray(oos_sub_scores, dtype=float))
            best_pos = int(np.argmax(np.asarray(is_sub_scores, dtype=float)))
            best_rank_pct = float(r_oos[best_pos]) / float(len(oos_sub_scores) + 1)
        else:
            best_rank_pct = 0.5

        fold_wfe = compute_walk_forward_efficiency([float(best_is_rec["return_pct"])], [float(oos_best["return_pct"])])
        fold_dsr_rep = compute_deflated_sharpe_ratio(
            returns=oos_best["daily_returns"] if len(oos_best["daily_returns"]) >= 3 else None,
            n_trials=max(1, len(opt.trials)),
            observed_sharpe=float(oos_best["sharpe"]),
            n_obs=max(10, sp["oos_idx_end"] - sp["oos_idx_start"]),
        )

        is_start_dt = str(ref_df.index[sp["is_idx_start"]])[:10]
        is_end_dt = str(ref_df.index[sp["is_idx_end"] - 1])[:10]
        oos_start_dt = str(ref_df.index[sp["oos_idx_start"]])[:10]
        oos_end_dt = str(ref_df.index[sp["oos_idx_end"] - 1])[:10]

        fold_best_params.append(dict(opt.best_params))
        is_returns.append(float(best_is_rec["return_pct"]))
        is_sharpes.append(float(best_is_rec["sharpe"]))
        oos_returns.append(float(oos_best["return_pct"]))
        oos_sharpes.append(float(oos_best["sharpe"]))
        oos_dds.append(float(oos_best["max_drawdown_pct"]))
        oos_daily_returns_all.extend(oos_best["daily_returns"])
        total_oos_trades += int(oos_best["trades"])
        comp_oos *= 1.0 + float(oos_best["return_pct"]) / 100.0
        comp_bh *= 1.0 + float(oos_best["bh_pct"]) / 100.0

        folds_out.append(
            DynamicWalkForwardFold(
                fold=sp["fold"],
                mode=mode,
                is_start=is_start_dt,
                is_end=is_end_dt,
                oos_start=oos_start_dt,
                oos_end=oos_end_dt,
                is_idx_start=sp["is_idx_start"],
                is_idx_end=sp["is_idx_end"],
                purge_bars=sp["purge_bars"],
                oos_idx_start=sp["oos_idx_start"],
                oos_idx_end=sp["oos_idx_end"],
                embargo_bars=sp["embargo_bars"],
                embargo_idx_end=sp["embargo_idx_end"],
                best_params=dict(opt.best_params),
                is_score=round(float(opt.best_score), 4),
                is_return_pct=round(float(best_is_rec["return_pct"]), 2),
                is_sharpe=round(float(best_is_rec["sharpe"]), 2),
                oos_return_pct=round(float(oos_best["return_pct"]), 2),
                oos_bh_pct=round(float(oos_best["bh_pct"]), 2),
                oos_sharpe=round(float(oos_best["sharpe"]), 2),
                oos_max_dd_pct=round(float(oos_best["max_drawdown_pct"]), 2),
                oos_trades=int(oos_best["trades"]),
                oos_win_rate_pct=round(float(oos_best["win_rate_pct"]), 1),
                fold_wfe=fold_wfe,
                fold_dsr=float(fold_dsr_rep["dsr"]),
                best_is_oos_rank_pct=round(best_rank_pct, 4),
            )
        )

    if not folds_out:
        raise ValueError("Dinamik Walk-Forward katmanları değerlendirilemedi.")

    avg_is_ret = round(float(np.mean(is_returns)), 2)
    avg_is_sh = round(float(np.mean(is_sharpes)), 2)
    avg_oos_ret = round(float(np.mean(oos_returns)), 2)
    avg_oos_sh = round(float(np.mean(oos_sharpes)), 2)
    avg_oos_dd = round(float(np.mean(oos_dds)), 2)
    comp_oos_pct = round((comp_oos - 1.0) * 100.0, 2)
    comp_bh_pct = round((comp_bh - 1.0) * 100.0, 2)
    wfe = compute_walk_forward_efficiency(is_returns, oos_returns)
    pbo_rep = compute_rank_consistency_pbo(fold_is_scores_all, fold_oos_scores_all)
    stab_rep = compute_parameter_stability(fold_best_params, space)
    dsr_rep = compute_deflated_sharpe_ratio(
        returns=oos_daily_returns_all if len(oos_daily_returns_all) >= 5 else None,
        n_trials=max(1, total_trials_searched),
        observed_sharpe=avg_oos_sh,
        n_obs=max(15, len(oos_daily_returns_all)),
    )
    # Robust consensus parameters: median across fold winners clamped to parameter bounds
    rec_params: dict[str, float] = {}
    for p in space:
        vals = [float(fp[p.name]) for fp in fold_best_params if p.name in fp]
        rec_params[p.name] = p.clamp_and_round(float(np.median(vals))) if vals else p.default_value()
    norm_w = _normalize_weights_from_params(rec_params)
    if norm_w is not None:
        rec_params.update(norm_w)

    gate = evaluate_overfitting_gate(
        wfe=wfe,
        dsr=float(dsr_rep["dsr"]),
        pbo_proxy=float(pbo_rep["pbo_proxy"]),
        parameter_stability=float(stab_rep["stability_score"]),
        avg_oos_return_pct=avg_oos_ret,
        total_oos_trades=total_oos_trades,
        min_wfe=min_wfe,
        min_dsr=min_dsr,
        max_pbo_proxy=max_pbo_proxy,
        min_stability=min_stability,
        min_oos_return_pct=min_oos_return_pct,
        min_oos_trades=min_oos_trades,
    )
    elapsed = round((time.time() - t0) * 1000.0, 2)

    return DynamicWalkForwardResult(
        symbols=list(data_map.keys()),
        backend_used=used_backend,
        mode=str(mode).lower(),
        folds_count=len(folds_out),
        purge_bars=int(purge_bars),
        embargo_bars=int(embargo_bars),
        n_trials_per_fold=int(n_trials),
        avg_is_return_pct=avg_is_ret,
        avg_is_sharpe=avg_is_sh,
        avg_oos_return_pct=avg_oos_ret,
        avg_oos_sharpe=avg_oos_sh,
        avg_oos_max_dd_pct=avg_oos_dd,
        compounded_oos_return_pct=comp_oos_pct,
        compounded_bh_return_pct=comp_bh_pct,
        alpha_vs_bh_pct=round(comp_oos_pct - comp_bh_pct, 2),
        total_oos_trades=total_oos_trades,
        wfe_ratio=wfe,
        deflated_sharpe=float(dsr_rep["dsr"]),
        dsr_report=dsr_rep,
        pbo_proxy=float(pbo_rep["pbo_proxy"]),
        pbo_report=pbo_rep,
        parameter_stability=float(stab_rep["stability_score"]),
        stability_report=stab_rep,
        recommended_params=rec_params,
        gate_report=gate.to_dict(),
        folds=[f.to_dict() for f in folds_out],
        elapsed_ms=elapsed,
    )
