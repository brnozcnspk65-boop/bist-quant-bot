"""Concept Drift Monitoring & Walk-Forward Autonomous Meta-Labeler Tuner (EPIC-14).

Provides pure-numpy/math implementations (with optional scipy acceleration) for:
  - Two-sample Kolmogorov-Smirnov (KS) distribution shift test
  - Population Stability Index (PSI) with adaptive quantile binning & smoothing
  - Two-sided CUSUM / Page-Hinkley change-point detector for return / error drift
  - Composite ConceptDriftReport & DriftAwareMetaState persistence (JSON / UnifiedDB)
  - Chronological Walk-Forward Meta-Labeler hyperparameter & threshold recalibration
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    from scipy.stats import ks_2samp as _scipy_ks_2samp
except Exception:
    _scipy_ks_2samp = None

_STATE_LOCK = threading.RLock()


def _to_clean_array(values: Sequence[float] | np.ndarray | pd.Series | None) -> np.ndarray:
    if values is None:
        return np.array([], dtype=float)
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _kolmogorov_survival(lam: float) -> float:
    """Asymptotic Kolmogorov survival function P(D_n >= d) using alternating series."""
    if lam <= 0.0:
        return 1.0
    if lam > 6.0:
        return 0.0
    total = 0.0
    for k in range(1, 101):
        term = ((-1.0) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        total += term
        if abs(term) < 1e-12:
            break
    return max(0.0, min(1.0, 2.0 * total))


def ks_two_sample_test(
    reference: Sequence[float] | np.ndarray | pd.Series,
    current: Sequence[float] | np.ndarray | pd.Series,
    alpha: float = 0.05,
    use_scipy: bool = True,
) -> dict[str, Any]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    ref = _to_clean_array(reference)
    cur = _to_clean_array(current)
    n1, n2 = len(ref), len(cur)
    if n1 < 2 or n2 < 2:
        return {"ks_stat": 0.0, "p_value": 1.0, "significant": False, "n_ref": n1, "n_cur": n2}

    if use_scipy and _scipy_ks_2samp is not None:
        res = _scipy_ks_2samp(ref, cur)
        d_stat = float(res.statistic)
        p_val = float(res.pvalue)
    else:
        s_ref = np.sort(ref)
        s_cur = np.sort(cur)
        data_all = np.concatenate([s_ref, s_cur])
        cdf1 = np.searchsorted(s_ref, data_all, side="right") / float(n1)
        cdf2 = np.searchsorted(s_cur, data_all, side="right") / float(n2)
        d_stat = float(np.max(np.abs(cdf1 - cdf2)))
        en = math.sqrt((n1 * n2) / float(n1 + n2))
        lam = (en + 0.12 + 0.11 / en) * d_stat
        p_val = _kolmogorov_survival(lam)

    d_stat = max(0.0, min(1.0, d_stat))
    p_val = max(0.0, min(1.0, p_val))
    return {
        "ks_stat": round(d_stat, 4),
        "p_value": round(p_val, 6),
        "significant": bool(p_val < alpha),
        "n_ref": int(n1),
        "n_cur": int(n2),
    }


def compute_psi(
    reference: Sequence[float] | np.ndarray | pd.Series,
    current: Sequence[float] | np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-4,
    adaptive_bins: bool = True,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current samples.

    Uses quantile bin edges fitted on the reference distribution, symmetric Laplace
    smoothing, and optional adaptive bin reduction on small samples to avoid positive
    finite-sample bias on IID data.
    """
    ref = _to_clean_array(reference)
    cur = _to_clean_array(current)
    n_ref, n_cur = len(ref), len(cur)
    if n_ref < 5 or n_cur < 5:
        return 0.0

    eff_bins = max(2, int(bins))
    if adaptive_bins:
        eff_bins = min(eff_bins, max(4, min(n_ref, n_cur) // 25))

    quantiles = np.linspace(0.0, 1.0, eff_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Degenerate / near-constant feature
        ref_val = float(np.median(ref))
        ref_match = float(np.mean(np.isclose(ref, ref_val, atol=1e-9)))
        cur_match = float(np.mean(np.isclose(cur, ref_val, atol=1e-9)))
        r_probs = np.array([ref_match + eps, (1.0 - ref_match) + eps], dtype=float)
        c_probs = np.array([cur_match + eps, (1.0 - cur_match) + eps], dtype=float)
        r_probs /= r_probs.sum()
        c_probs /= c_probs.sum()
        psi_val = float(np.sum((c_probs - r_probs) * np.log(c_probs / r_probs)))
        return round(max(0.0, psi_val), 4)

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = (ref_counts.astype(float) / float(n_ref)) + eps
    cur_pct = (cur_counts.astype(float) / float(n_cur)) + eps
    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()

    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi_val), 4)


def detect_cusum_page_hinkley(
    series: Sequence[float] | np.ndarray | pd.Series,
    delta: float = 0.5,
    threshold: float = 5.5,
    baseline_mean: float | None = None,
    baseline_std: float | None = None,
    baseline_window: int | None = None,
    z_clip: float = 4.0,
) -> dict[str, Any]:
    """Two-sided standardized CUSUM & Page-Hinkley change-point detector.

    Operates on z-standardized observations (with outlier clipping at +/- z_clip)
    so default parameters (delta=0.5, threshold=5.5) keep false alarms rare on
    stationary noise while triggering within a few bars of a real regime shift.
    """
    arr = _to_clean_array(series)
    n = len(arr)
    if n < 10:
        return {
            "detected": False,
            "cusum_detected": False,
            "page_hinkley_detected": False,
            "direction": "NONE",
            "alarm_index": None,
            "cusum_max_stat": 0.0,
            "page_hinkley_max_stat": 0.0,
            "baseline_mean": 0.0,
            "baseline_std": 0.0,
            "n_samples": int(n),
        }

    explicit_baseline = baseline_mean is not None
    if baseline_window is None:
        b_win = min(max(20, n // 3), 60, n - 5)
    else:
        b_win = max(5, min(int(baseline_window), n - 1))
    base = arr[:b_win]

    mu0 = float(baseline_mean) if baseline_mean is not None else float(np.mean(base))
    if baseline_std is not None:
        sigma0 = max(float(baseline_std), 1e-6)
    else:
        sample_std = float(np.std(base, ddof=1)) if len(base) > 1 else 0.0
        mad_std = float(1.4826 * np.median(np.abs(base - np.median(base)))) if len(base) > 1 else 0.0
        sigma0 = max(sample_std, mad_std, 1e-6)

    z_scores = (arr - mu0) / sigma0
    if z_clip is not None and z_clip > 0:
        z_scores = np.clip(z_scores, -float(z_clip), float(z_clip))

    eval_start = 0 if explicit_baseline else b_win
    s_pos = 0.0
    s_neg = 0.0
    ph_cum_pos = 0.0
    ph_cum_neg = 0.0
    ph_min_pos = 0.0
    ph_min_neg = 0.0

    max_cusum = 0.0
    max_ph = 0.0
    cusum_alarm: int | None = None
    ph_alarm: int | None = None
    direction = "NONE"
    ph_thresh = float(threshold) * 1.15

    for idx in range(eval_start, n):
        z = float(z_scores[idx])
        # Two-sided tabular CUSUM
        s_pos = max(0.0, s_pos + z - delta)
        s_neg = max(0.0, s_neg - z - delta)
        cur_cusum = max(s_pos, s_neg)
        if cur_cusum > max_cusum:
            max_cusum = cur_cusum
        if cusum_alarm is None and cur_cusum >= threshold:
            cusum_alarm = int(idx)
            direction = "UP" if s_pos >= s_neg else "DOWN"

        # Two-sided Page-Hinkley
        ph_cum_pos += z - delta
        ph_cum_neg += -z - delta
        ph_min_pos = min(ph_min_pos, ph_cum_pos)
        ph_min_neg = min(ph_min_neg, ph_cum_neg)
        ph_pos = ph_cum_pos - ph_min_pos
        ph_neg = ph_cum_neg - ph_min_neg
        cur_ph = max(ph_pos, ph_neg)
        if cur_ph > max_ph:
            max_ph = cur_ph
        if ph_alarm is None and cur_ph >= ph_thresh:
            ph_alarm = int(idx)
            if direction == "NONE":
                direction = "UP" if ph_pos >= ph_neg else "DOWN"

    cusum_hit = cusum_alarm is not None
    ph_hit = ph_alarm is not None
    first_alarm = cusum_alarm if cusum_alarm is not None else ph_alarm
    return {
        "detected": bool(cusum_hit or ph_hit),
        "cusum_detected": bool(cusum_hit),
        "page_hinkley_detected": bool(ph_hit),
        "direction": direction,
        "alarm_index": first_alarm,
        "cusum_max_stat": round(float(max_cusum), 3),
        "page_hinkley_max_stat": round(float(max_ph), 3),
        "baseline_mean": round(float(mu0), 6),
        "baseline_std": round(float(sigma0), 6),
        "n_samples": int(n),
    }


@dataclass
class FeatureDriftStat:
    feature: str
    ks_stat: float
    ks_p_value: float
    psi: float
    ref_mean: float
    cur_mean: float
    ref_std: float
    cur_std: float
    mean_shift_z: float
    drifted: bool
    severity: str = "STABLE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConceptDriftReport:
    status: str  # STABLE | WATCH | DRIFT_DETECTED
    composite_drift_score: float  # 0..100
    feature_drift_score: float
    performance_drift_score: float
    ks_drifted_ratio: float
    mean_psi: float
    max_psi: float
    cusum_detected: bool
    page_hinkley_detected: bool
    cusum_direction: str
    cusum_alarm_index: int | None
    cusum_max_stat: float
    quality_drop_score: float
    n_ref: int
    n_cur: int
    feature_stats: list[FeatureDriftStat] = field(default_factory=list)
    prob_threshold_adjustment: float = 0.0
    recommendation_tr: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["feature_stats"] = [f.to_dict() for f in self.feature_stats]
        return d


def evaluate_concept_drift(
    ref_features: pd.DataFrame | dict[str, Sequence[float]] | None,
    cur_features: pd.DataFrame | dict[str, Sequence[float]] | None,
    ref_returns: Sequence[float] | np.ndarray | pd.Series | None = None,
    cur_returns: Sequence[float] | np.ndarray | pd.Series | None = None,
    perf_series: Sequence[float] | np.ndarray | pd.Series | None = None,
    alpha: float = 0.05,
    psi_bins: int = 10,
    cusum_delta: float = 0.5,
    cusum_threshold: float = 5.5,
) -> ConceptDriftReport:
    """Evaluate joint feature distribution drift and realized performance drift."""
    ts = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT")
    ref_df = pd.DataFrame(ref_features) if isinstance(ref_features, dict) else (ref_features if ref_features is not None else pd.DataFrame())
    cur_df = pd.DataFrame(cur_features) if isinstance(cur_features, dict) else (cur_features if cur_features is not None else pd.DataFrame())

    common_cols = [c for c in ref_df.columns if c in cur_df.columns]
    feature_stats: list[FeatureDriftStat] = []
    for col in common_cols:
        r_arr = _to_clean_array(ref_df[col].values)
        c_arr = _to_clean_array(cur_df[col].values)
        if len(r_arr) < 10 or len(c_arr) < 10:
            continue
        ks = ks_two_sample_test(r_arr, c_arr, alpha=alpha)
        psi = compute_psi(r_arr, c_arr, bins=psi_bins, adaptive_bins=True)
        r_mean = float(np.mean(r_arr))
        c_mean = float(np.mean(c_arr))
        r_std = float(np.std(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
        c_std = float(np.std(c_arr, ddof=1)) if len(c_arr) > 1 else 0.0
        shift_z = abs(c_mean - r_mean) / max(r_std, 1e-6)

        drifted = bool(
            psi >= 0.25
            or (ks["p_value"] < alpha and ks["ks_stat"] >= 0.18)
            or (psi >= 0.15 and ks["p_value"] < alpha)
        )
        if psi >= 0.25 or (ks["ks_stat"] >= 0.28 and ks["p_value"] < alpha):
            sev = "DRIFT_DETECTED"
        elif drifted or psi >= 0.14:
            sev = "WATCH"
        else:
            sev = "STABLE"

        feature_stats.append(
            FeatureDriftStat(
                feature=str(col),
                ks_stat=float(ks["ks_stat"]),
                ks_p_value=float(ks["p_value"]),
                psi=float(psi),
                ref_mean=round(r_mean, 4),
                cur_mean=round(c_mean, 4),
                ref_std=round(r_std, 4),
                cur_std=round(c_std, 4),
                mean_shift_z=round(float(shift_z), 3),
                drifted=drifted,
                severity=sev,
            )
        )

    feature_stats.sort(key=lambda s: (s.psi, s.ks_stat), reverse=True)
    if feature_stats:
        mean_psi = float(np.mean([s.psi for s in feature_stats]))
        max_psi = float(np.max([s.psi for s in feature_stats]))
        ks_drifted_ratio = float(np.mean([1.0 if s.drifted else 0.0 for s in feature_stats]))
        psi_norm = min(100.0, (max(0.0, mean_psi - 0.05) / 0.25) * 100.0)
        max_psi_norm = min(100.0, (max(0.0, max_psi - 0.10) / 0.35) * 100.0)
        ks_score = min(100.0, (max(0.0, ks_drifted_ratio - 0.08) / 0.52) * 100.0)
        feature_drift_score = round(0.45 * psi_norm + 0.30 * ks_score + 0.25 * max_psi_norm, 1)
    else:
        mean_psi = 0.0
        max_psi = 0.0
        ks_drifted_ratio = 0.0
        feature_drift_score = 0.0

    # Performance / residual drift analysis
    has_perf = False
    cusum_res = {
        "detected": False,
        "cusum_detected": False,
        "page_hinkley_detected": False,
        "direction": "NONE",
        "alarm_index": None,
        "cusum_max_stat": 0.0,
    }
    quality_drop_score = 0.0
    performance_drift_score = 0.0

    r_ret = _to_clean_array(ref_returns)
    c_ret = _to_clean_array(cur_returns)
    if perf_series is not None:
        p_arr = _to_clean_array(perf_series)
        if len(p_arr) >= 15:
            has_perf = True
            cusum_res = detect_cusum_page_hinkley(p_arr, delta=cusum_delta, threshold=cusum_threshold)
            c_comp = min(100.0, (max(0.0, float(cusum_res["cusum_max_stat"]) - 2.5) / 3.5) * 100.0)
            performance_drift_score = round(c_comp, 1)
    elif len(r_ret) >= 10 and len(c_ret) >= 10:
        has_perf = True
        base_mean = float(np.mean(r_ret))
        base_std = max(float(np.std(r_ret, ddof=1)) if len(r_ret) > 1 else 0.0, 1e-6)
        cusum_res = detect_cusum_page_hinkley(
            c_ret,
            delta=cusum_delta,
            threshold=cusum_threshold,
            baseline_mean=base_mean,
            baseline_std=base_std,
        )
        # One-sided t-stat for mean performance degradation (positive = worse)
        cur_std = float(np.std(c_ret, ddof=1)) if len(c_ret) > 1 else base_std
        se = math.sqrt((base_std ** 2) / len(r_ret) + (cur_std ** 2) / len(c_ret))
        t_drop = (base_mean - float(np.mean(c_ret))) / max(se, 1e-6)
        quality_drop_score = round(min(100.0, (max(0.0, t_drop - 1.2) / 2.5) * 100.0), 1)
        c_comp = min(100.0, (max(0.0, float(cusum_res["cusum_max_stat"]) - 2.5) / 3.5) * 100.0)
        performance_drift_score = round(0.55 * c_comp + 0.45 * quality_drop_score, 1)

    if feature_stats and has_perf:
        composite = round(0.55 * feature_drift_score + 0.45 * performance_drift_score, 1)
    elif feature_stats:
        composite = feature_drift_score
    else:
        composite = performance_drift_score

    if (
        composite >= 55.0
        or feature_drift_score >= 70.0
        or (bool(cusum_res["cusum_detected"]) and performance_drift_score >= 65.0)
    ):
        status = "DRIFT_DETECTED"
        adj = 6.0
        rec = (
            "Kavram kayması tespit edildi (DRIFT_DETECTED): ML karar eşiği muhafazakar "
            "seviyeye yükseltildi ve walk-forward yeniden kalibrasyon öneriliyor."
        )
    elif composite >= 28.0 or feature_drift_score >= 35.0 or bool(cusum_res["cusum_detected"]):
        status = "WATCH"
        adj = 3.0
        rec = (
            "Orta düzey dağılım/performans sapması izleniyor (WATCH): eşik +3 puan "
            "temkinli tutuldu, sonraki rejim güncellemesi takip edilmeli."
        )
    else:
        status = "STABLE"
        adj = 0.0
        rec = "Özellik dağılımları ve sinyal kalitesi kararlı (STABLE): aktif ML parametreleri korunuyor."

    return ConceptDriftReport(
        status=status,
        composite_drift_score=composite,
        feature_drift_score=feature_drift_score,
        performance_drift_score=performance_drift_score,
        ks_drifted_ratio=round(ks_drifted_ratio, 4),
        mean_psi=round(mean_psi, 4),
        max_psi=round(max_psi, 4),
        cusum_detected=bool(cusum_res["cusum_detected"]),
        page_hinkley_detected=bool(cusum_res["page_hinkley_detected"]),
        cusum_direction=str(cusum_res["direction"]),
        cusum_alarm_index=cusum_res["alarm_index"],
        cusum_max_stat=float(cusum_res["cusum_max_stat"]),
        quality_drop_score=round(quality_drop_score, 1),
        n_ref=int(len(ref_df)),
        n_cur=int(len(cur_df)),
        feature_stats=feature_stats,
        prob_threshold_adjustment=adj,
        recommendation_tr=rec,
        timestamp=ts,
    )


DEFAULT_ENSEMBLE_WEIGHTS: dict[str, float] = {
    "extra_trees": 0.45,
    "logreg": 0.35,
    "gnb": 0.20,
}


@dataclass
class DriftAwareMetaState:
    """Persisted state holding active drift status and walk-forward tuned ML parameters."""

    prob_threshold: float = 52.0
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.5
    max_holding: int = 15
    ensemble_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ENSEMBLE_WEIGHTS))
    drift_status: str = "STABLE"
    composite_drift_score: float = 0.0
    best_objective: float = 0.0
    baseline_objective: float = 0.0
    best_brier: float = 0.25
    best_f1: float = 0.0
    best_win_rate_pct: float = 50.0
    tuning_samples: int = 0
    folds_evaluated: int = 0
    updated_at: str = ""
    notes_tr: str = "Varsayılan meta-etiketleyici profili"
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DriftAwareMetaState":
        if not isinstance(data, dict):
            return cls()
        raw_w = data.get("ensemble_weights")
        weights = dict(DEFAULT_ENSEMBLE_WEIGHTS)
        if isinstance(raw_w, dict):
            for k in ("extra_trees", "logreg", "gnb"):
                if k in raw_w:
                    try:
                        weights[k] = float(raw_w[k])
                    except Exception:
                        pass
            s = sum(max(0.05, v) for v in weights.values()) or 1.0
            weights = {k: round(max(0.05, v) / s, 3) for k, v in weights.items()}
        return cls(
            prob_threshold=float(np.clip(float(data.get("prob_threshold", 52.0)), 45.0, 72.0)),
            tp_atr_mult=float(np.clip(float(data.get("tp_atr_mult", 2.0)), 1.2, 3.5)),
            sl_atr_mult=float(np.clip(float(data.get("sl_atr_mult", 1.5)), 0.8, 2.5)),
            max_holding=int(np.clip(int(data.get("max_holding", 15)), 5, 30)),
            ensemble_weights=weights,
            drift_status=str(data.get("drift_status", "STABLE")),
            composite_drift_score=float(data.get("composite_drift_score", 0.0)),
            best_objective=float(data.get("best_objective", 0.0)),
            baseline_objective=float(data.get("baseline_objective", 0.0)),
            best_brier=float(data.get("best_brier", 0.25)),
            best_f1=float(data.get("best_f1", 0.0)),
            best_win_rate_pct=float(data.get("best_win_rate_pct", 50.0)),
            tuning_samples=int(data.get("tuning_samples", 0)),
            folds_evaluated=int(data.get("folds_evaluated", 0)),
            updated_at=str(data.get("updated_at", "")),
            notes_tr=str(data.get("notes_tr", "")),
            history=list(data.get("history") or [])[-20:],
        )

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "DriftAwareMetaState | None":
        p = Path(path)
        if not p.exists():
            return None
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            return None

    @staticmethod
    def _ensure_table(db: Any) -> None:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS ml_drift_state (
                id INTEGER PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )

    def save_db(self, db: Any) -> None:
        if db is None:
            return
        try:
            self._ensure_table(db)
            payload = json.dumps(self.to_dict(), ensure_ascii=False)
            now = time.time()
            existing = db.fetchone("SELECT id FROM ml_drift_state WHERE id = 1")
            if existing:
                db.execute(
                    "UPDATE ml_drift_state SET payload_json = ?, updated_at = ? WHERE id = 1",
                    (payload, now),
                )
            else:
                db.execute(
                    "INSERT INTO ml_drift_state (id, payload_json, updated_at) VALUES (1, ?, ?)",
                    (payload, now),
                )
        except Exception:
            pass

    @classmethod
    def load_db(cls, db: Any) -> "DriftAwareMetaState | None":
        if db is None:
            return None
        try:
            cls._ensure_table(db)
            row = db.fetchone("SELECT payload_json FROM ml_drift_state WHERE id = 1")
            if not row or not row.get("payload_json"):
                return None
            return cls.from_dict(json.loads(str(row["payload_json"])))
        except Exception:
            return None


_ACTIVE_STATE = DriftAwareMetaState()


def get_active_drift_meta_state() -> DriftAwareMetaState:
    with _STATE_LOCK:
        return DriftAwareMetaState.from_dict(_ACTIVE_STATE.to_dict())


def set_active_drift_meta_state(state: DriftAwareMetaState) -> DriftAwareMetaState:
    global _ACTIVE_STATE
    with _STATE_LOCK:
        _ACTIVE_STATE = DriftAwareMetaState.from_dict(state.to_dict())
        return DriftAwareMetaState.from_dict(_ACTIVE_STATE.to_dict())


class WalkForwardMetaTuner:
    """Chronological walk-forward tuner for Triple-Barrier parameters & ML threshold."""

    DEFAULT_BARRIER_GRID: tuple[tuple[float, float, int], ...] = (
        (2.0, 1.5, 15),
        (1.8, 1.2, 10),
        (2.4, 1.6, 20),
        (1.6, 1.2, 12),
    )
    DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (
        48.0, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0, 65.0, 68.0,
    )

    def __init__(self, n_folds: int = 3) -> None:
        self.n_folds = max(2, int(n_folds))

    @staticmethod
    def compute_metrics(
        y_true: Sequence[int | float] | np.ndarray,
        y_prob: Sequence[float] | np.ndarray,
        threshold_pct: float = 52.0,
    ) -> dict[str, float]:
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_prob, dtype=float).ravel()
        if np.max(yp, initial=0.0) > 1.0:
            yp = yp / 100.0
        yp = np.clip(yp, 0.0, 1.0)
        n = len(yt)
        if n == 0 or len(yp) != n:
            return {"brier": 0.25, "f1": 0.0, "win_rate_pct": 50.0, "objective": 0.0, "predicted_pos": 0.0}

        thr = float(threshold_pct) / 100.0 if threshold_pct > 1.0 else float(threshold_pct)
        brier = float(np.mean((yp - yt) ** 2))
        preds = (yp >= thr).astype(float)
        tp = float(np.sum((preds == 1.0) & (yt == 1.0)))
        fp = float(np.sum((preds == 1.0) & (yt == 0.0)))
        fn = float(np.sum((preds == 0.0) & (yt == 1.0)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        pos_count = tp + fp
        # Shrink win-rate slightly toward 0.50 when very few positives are selected
        shrunk_wr = (tp + 2.0 * 0.5) / (pos_count + 2.0)
        brier_skill = max(0.0, 1.0 - min(1.0, brier * 4.0))
        objective = 0.40 * brier_skill + 0.35 * f1 + 0.25 * shrunk_wr
        return {
            "brier": round(brier, 4),
            "f1": round(f1, 4),
            "win_rate_pct": round((prec if pos_count > 0 else 0.5) * 100.0, 1),
            "objective": round(float(objective), 4),
            "predicted_pos": float(pos_count),
        }

    def tune_threshold(
        self,
        y_true: Sequence[int | float] | np.ndarray,
        y_prob: Sequence[float] | np.ndarray,
        baseline_threshold_pct: float = 52.0,
        candidates: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Select optimal decision threshold via chronological walk-forward folds."""
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_prob, dtype=float).ravel()
        if np.max(yp, initial=0.0) > 1.0:
            yp = yp / 100.0
        n = len(yt)
        if n < 24:
            m = self.compute_metrics(yt, yp, baseline_threshold_pct)
            return {
                "best_threshold_pct": float(baseline_threshold_pct),
                "best_objective": m["objective"],
                "baseline_objective": m["objective"],
                "improvement": 0.0,
                "best_brier": m["brier"],
                "best_f1": m["f1"],
                "best_win_rate_pct": m["win_rate_pct"],
                "folds_evaluated": 0,
            }

        grid = tuple(float(c) for c in (candidates or self.DEFAULT_THRESHOLD_GRID))
        fold_size = max(8, n // (self.n_folds + 1))
        val_slices: list[tuple[np.ndarray, np.ndarray]] = []
        for f_idx in range(1, self.n_folds + 1):
            start = f_idx * fold_size
            end = n if f_idx == self.n_folds else min(n, (f_idx + 1) * fold_size)
            if end - start >= 6:
                val_slices.append((yt[start:end], yp[start:end]))
        if not val_slices:
            val_slices = [(yt[n // 2 :], yp[n // 2 :])]

        best_thr = float(baseline_threshold_pct)
        best_score = -1.0
        base_scores: list[float] = []
        best_metrics: dict[str, float] = {}

        for thr in grid:
            f_objs: list[float] = []
            f_briers: list[float] = []
            f_f1s: list[float] = []
            f_wrs: list[float] = []
            for fy, fp in val_slices:
                m = self.compute_metrics(fy, fp, threshold_pct=thr)
                f_objs.append(m["objective"])
                f_briers.append(m["brier"])
                f_f1s.append(m["f1"])
                f_wrs.append(m["win_rate_pct"])
            mean_obj = float(np.mean(f_objs))
            if abs(thr - float(baseline_threshold_pct)) < 1e-6:
                base_scores = f_objs
            if mean_obj > best_score:
                best_score = mean_obj
                best_thr = thr
                best_metrics = {
                    "brier": round(float(np.mean(f_briers)), 4),
                    "f1": round(float(np.mean(f_f1s)), 4),
                    "win_rate_pct": round(float(np.mean(f_wrs)), 1),
                }

        if not base_scores:
            base_scores = [self.compute_metrics(fy, fp, threshold_pct=baseline_threshold_pct)["objective"] for fy, fp in val_slices]
        baseline_obj = float(np.mean(base_scores))
        return {
            "best_threshold_pct": round(best_thr, 1),
            "best_objective": round(best_score, 4),
            "baseline_objective": round(baseline_obj, 4),
            "improvement": round(best_score - baseline_obj, 4),
            "best_brier": best_metrics.get("brier", 0.25),
            "best_f1": best_metrics.get("f1", 0.0),
            "best_win_rate_pct": best_metrics.get("win_rate_pct", 50.0),
            "folds_evaluated": len(val_slices),
        }

    def recalibrate_from_ohlcv(
        self,
        df: pd.DataFrame,
        benchmark_df: pd.DataFrame | None = None,
        current_state: DriftAwareMetaState | None = None,
        drift_report: ConceptDriftReport | None = None,
        barrier_grid: Sequence[tuple[float, float, int]] | None = None,
        persist_json_path: str | Path | None = None,
        db: Any | None = None,
        force: bool = False,
    ) -> tuple[DriftAwareMetaState, dict[str, Any]]:
        """Walk-forward recalibration of triple-barrier & threshold parameters on OHLCV history."""
        from bist_bot.indicators.technical import compute_indicators
        from bist_bot.ml.meta_labeler import (
            _build_feature_frame,
            _fit_predict_ensemble,
            _triple_barrier_labels,
        )

        base_state = DriftAwareMetaState.from_dict((current_state or get_active_drift_meta_state()).to_dict())
        now_str = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT")
        if df is None or len(df) < 150:
            base_state.updated_at = now_str
            base_state.notes_tr = "Yetersiz OHLCV verisi; mevcut profil korundu."
            return base_state, {"updated": False, "reason": "INSUFFICIENT_DATA"}

        ind_df = compute_indicators(df, benchmark_df=benchmark_df)
        X_all = _build_feature_frame(ind_df)
        grid = tuple(barrier_grid or self.DEFAULT_BARRIER_GRID)

        candidates_out: list[dict[str, Any]] = []
        best_entry: dict[str, Any] | None = None

        for tp_m, sl_m, horizon in grid:
            y_all = _triple_barrier_labels(ind_df, tp_atr_mult=tp_m, sl_atr_mult=sl_m, horizon=horizon)
            valid = ~y_all.isna()
            Xv = X_all[valid]
            yv = y_all[valid].astype(int)
            if len(Xv) < 100 or yv.nunique() < 2:
                continue

            fold_size = max(25, len(Xv) // (self.n_folds + 1))
            oos_y: list[int] = []
            oos_p: list[float] = []
            folds_used = 0
            for f_idx in range(1, self.n_folds + 1):
                tr_end = f_idx * fold_size
                embargo = min(horizon, 8)
                te_start = tr_end + embargo
                te_end = len(Xv) if f_idx == self.n_folds else min(len(Xv), (f_idx + 1) * fold_size + embargo)
                if tr_end < 45 or te_end - te_start < 12:
                    continue
                X_tr, y_tr = Xv.iloc[:tr_end], yv.iloc[:tr_end]
                X_te, y_te = Xv.iloc[te_start:te_end], yv.iloc[te_start:te_end]
                if y_tr.nunique() < 2:
                    continue
                probs, _ = _fit_predict_ensemble(X_tr, y_tr, X_te, ensemble_weights=base_state.ensemble_weights)
                oos_y.extend(y_te.tolist())
                oos_p.extend([float(p) for p in probs])
                folds_used += 1

            if len(oos_y) < 20:
                continue

            tuned = self.tune_threshold(oos_y, oos_p, baseline_threshold_pct=base_state.prob_threshold)
            entry = {
                "tp_atr_mult": float(tp_m),
                "sl_atr_mult": float(sl_m),
                "max_holding": int(horizon),
                "prob_threshold": float(tuned["best_threshold_pct"]),
                "objective": float(tuned["best_objective"]),
                "baseline_objective": float(tuned["baseline_objective"]),
                "brier": float(tuned["best_brier"]),
                "f1": float(tuned["best_f1"]),
                "win_rate_pct": float(tuned["best_win_rate_pct"]),
                "folds_evaluated": int(folds_used),
                "samples": int(len(oos_y)),
            }
            candidates_out.append(entry)
            if best_entry is None or entry["objective"] > best_entry["objective"]:
                best_entry = entry

        if best_entry is None:
            base_state.updated_at = now_str
            base_state.notes_tr = "Walk-forward foldları için yeterli dengeli örnek bulunamadı."
            return base_state, {"updated": False, "reason": "NO_VALID_CANDIDATE"}

        improved = best_entry["objective"] > base_state.best_objective + 1e-4
        should_apply = bool(force or improved or (drift_report is not None and drift_report.status == "DRIFT_DETECTED"))

        if should_apply:
            base_state.tp_atr_mult = best_entry["tp_atr_mult"]
            base_state.sl_atr_mult = best_entry["sl_atr_mult"]
            base_state.max_holding = best_entry["max_holding"]
            base_state.prob_threshold = best_entry["prob_threshold"]
            base_state.best_objective = best_entry["objective"]
            base_state.baseline_objective = best_entry["baseline_objective"]
            base_state.best_brier = best_entry["brier"]
            base_state.best_f1 = best_entry["f1"]
            base_state.best_win_rate_pct = best_entry["win_rate_pct"]
            base_state.tuning_samples = best_entry["samples"]
            base_state.folds_evaluated = best_entry["folds_evaluated"]
            base_state.updated_at = now_str
            if drift_report is not None:
                base_state.drift_status = drift_report.status
                base_state.composite_drift_score = drift_report.composite_drift_score
            base_state.notes_tr = (
                f"Walk-forward kalibrasyon uygulandı: eşik %{base_state.prob_threshold:.1f}, "
                f"TP {base_state.tp_atr_mult:.1f}x / SL {base_state.sl_atr_mult:.1f}x ATR, "
                f"vade {base_state.max_holding} bar (Brier {base_state.best_brier:.3f}, F1 {base_state.best_f1:.3f})."
            )
            hist = list(base_state.history or [])
            hist.append({
                "ts": now_str,
                "drift_status": base_state.drift_status,
                "prob_threshold": base_state.prob_threshold,
                "tp_atr_mult": base_state.tp_atr_mult,
                "sl_atr_mult": base_state.sl_atr_mult,
                "max_holding": base_state.max_holding,
                "objective": base_state.best_objective,
                "brier": base_state.best_brier,
                "f1": base_state.best_f1,
            })
            base_state.history = hist[-20:]
            set_active_drift_meta_state(base_state)
            if persist_json_path is not None:
                base_state.save_json(persist_json_path)
            if db is not None:
                base_state.save_db(db)

        return base_state, {
            "updated": should_apply,
            "improved": improved,
            "best": best_entry,
            "candidates": candidates_out,
        }
