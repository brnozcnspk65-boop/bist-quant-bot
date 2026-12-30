"""Convex Portfolio Optimization & Risk Budgeting Engine (EPIC-23).

Implements:
  - Ledoit-Wolf analytical shrinkage covariance estimator
  - EWMA positive semi-definite (PSD) covariance estimator & blended Ledoit-Wolf + EWMA
  - Lopez de Prado Hierarchical Risk Parity (HRP)
  - Black-Litterman posterior return & optimal weight engine (AlphaEngine view integration)
  - Rockafellar-Uryasev Min-CVaR (exact HiGHS LP with deterministic NumPy fallback)
  - Equal Risk Contribution (ERC / Risk Parity) & Minimum Variance
  - Box, sector concentration, cash buffer, and one-way turnover constraints
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.cluster.hierarchy import leaves_list as _leaves_list, linkage as _linkage
    from scipy.optimize import linprog as _scipy_linprog, minimize as _scipy_minimize
    from scipy.spatial.distance import squareform as _squareform

    _HAS_SCIPY = True
except Exception:  # pragma: no cover - graceful pure-NumPy fallback
    _HAS_SCIPY = False

_METHOD_LABELS_TR: dict[str, str] = {
    "equal": "Eşit Ağırlık (1/N)",
    "hrp": "Hiyerarşik Risk Paritesi (HRP)",
    "black_litterman": "Black-Litterman Sonsal Optimizasyon",
    "min_cvar": "Minimum CVaR (Rockafellar-Uryasev)",
    "risk_parity": "Eşit Risk Katkısı (ERC / Risk Parity)",
    "min_variance": "Minimum Varyans (GMV)",
}


@dataclass
class CovarianceEstimate:
    symbols: list[str]
    matrix: np.ndarray
    method: str
    shrinkage_intensity: float
    ewma_span: int
    annualization_factor: int
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float
    is_psd: bool
    observations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbols": list(self.symbols),
            "matrix": [[round(float(v), 8) for v in row] for row in self.matrix.tolist()],
            "method": self.method,
            "shrinkage_intensity": round(float(self.shrinkage_intensity), 4),
            "ewma_span": int(self.ewma_span),
            "annualization_factor": int(self.annualization_factor),
            "min_eigenvalue": round(float(self.min_eigenvalue), 10),
            "max_eigenvalue": round(float(self.max_eigenvalue), 8),
            "condition_number": round(float(self.condition_number), 2),
            "is_psd": bool(self.is_psd),
            "observations": int(self.observations),
        }

    def diagnostics(self) -> dict[str, Any]:
        """Compact matrix conditioning and PSD health diagnostics without full matrix payload."""
        cond = float(self.condition_number)
        if not self.is_psd or self.min_eigenvalue < -1e-10:
            health = "NON_PSD"
            label_tr = "PSD Dışı (Düzeltme Gerekli)"
        elif cond <= 50.0:
            health = "WELL_CONDITIONED"
            label_tr = "İyi Koşullu Matris"
        elif cond <= 250.0:
            health = "MODERATE"
            label_tr = "Orta Koşullu Matris"
        else:
            health = "ILL_CONDITIONED"
            label_tr = "Yüksek Koşul Sayısı (Shrinkage Önerilir)"
        return {
            "method": self.method,
            "n_assets": len(self.symbols),
            "observations": int(self.observations),
            "shrinkage_intensity": round(float(self.shrinkage_intensity), 4),
            "ewma_span": int(self.ewma_span),
            "annualization_factor": int(self.annualization_factor),
            "min_eigenvalue": round(float(self.min_eigenvalue), 10),
            "max_eigenvalue": round(float(self.max_eigenvalue), 8),
            "condition_number": round(cond, 2),
            "is_psd": bool(self.is_psd),
            "health": health,
            "health_label_tr": label_tr,
        }


@dataclass
class OptimizationConstraints:
    min_weight: float = 0.0
    max_weight: float = 0.30
    max_sector_weight: float = 0.40
    turnover_limit: float | None = None
    sector_map: dict[str, str] = field(default_factory=dict)
    prev_weights: dict[str, float] | None = None
    long_only: bool = True
    target_cash_pct: float = 0.0


@dataclass
class AssetAllocation:
    symbol: str
    sector: str
    weight: float
    weight_pct: float
    risk_contribution: float
    risk_contribution_pct: float
    marginal_risk: float
    annual_vol_pct: float
    expected_return_pct: float | None = None
    posterior_return_pct: float | None = None
    prev_weight_pct: float | None = None
    turnover_delta_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PortfolioOptimizationResult:
    method: str
    method_label_tr: str
    symbols: list[str]
    weights: dict[str, float]
    weights_pct: dict[str, float]
    risk_contributions: dict[str, float]
    risk_contributions_pct: dict[str, float]
    sector_weights_pct: dict[str, float]
    allocations: list[dict[str, Any]]
    expected_return_annual_pct: float
    portfolio_vol_annual_pct: float
    sharpe_estimate: float
    cvar_95_daily_pct: float
    cvar_99_daily_pct: float
    var_95_daily_pct: float
    diversification_ratio: float
    effective_n_bets: float
    effective_n_risk: float
    turnover_one_way_pct: float
    constraints_satisfied: bool
    constraint_notes: list[str]
    solver_backend: str
    covariance_meta: dict[str, Any]
    posterior_returns_pct: dict[str, float] = field(default_factory=dict)
    black_litterman_views: list[dict[str, Any]] = field(default_factory=list)
    cash_weight_pct: float = 0.0
    summary_tr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def project_to_psd(mat: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Project any real square matrix onto the symmetric PSD cone."""
    arr = np.asarray(mat, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Kovaryans matrisi kare olmalıdır.")
    if arr.shape[0] == 0:
        return arr.copy()
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, float(min_eig))
    reconstructed = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (reconstructed + reconstructed.T)


def _normalize_returns_df(
    returns: pd.DataFrame | dict[str, pd.DataFrame] | dict[str, pd.Series],
) -> pd.DataFrame:
    if isinstance(returns, pd.DataFrame):
        df = returns.copy()
    elif isinstance(returns, dict):
        series_map: dict[str, pd.Series] = {}
        for sym, val in returns.items():
            if isinstance(val, pd.DataFrame):
                if "Close" in val.columns and len(val) >= 2:
                    series_map[str(sym)] = val["Close"].pct_change()
            elif isinstance(val, pd.Series):
                series_map[str(sym)] = val
        df = pd.DataFrame(series_map)
    else:
        raise TypeError("returns DataFrame veya dict olmalıdır.")

    if df.empty:
        return df
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all")
    df = df.fillna(0.0)
    return df.astype(float)


def ledoit_wolf_shrinkage(
    returns: np.ndarray,
    target: str = "constant_corr",
    annualization: int = 252,
    min_eig: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """Compute Ledoit-Wolf (2004) analytical shrinkage covariance matrix."""
    X = np.asarray(returns, dtype=float)
    if X.ndim != 2:
        raise ValueError("returns 2B matris olmalıdır.")
    T, N = X.shape
    if N == 0:
        return np.zeros((0, 0), dtype=float), 0.0
    if T < 2:
        cov = np.eye(N, dtype=float) * max(min_eig, 0.04)
        return cov, 1.0

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = X - X.mean(axis=0, keepdims=True)
    S = (X.T @ X) / float(T)
    S = 0.5 * (S + S.T)

    if N == 1:
        cov = project_to_psd(S * float(annualization), min_eig=min_eig)
        return cov, 0.0

    if target == "scaled_identity":
        mu = float(np.trace(S) / N)
        F = mu * np.eye(N, dtype=float)
        Y = X * X
        pi_mat = (Y.T @ Y) / float(T) - S * S
        pi_hat = float(np.sum(pi_mat))
        gamma_hat = float(np.sum((S - F) ** 2))
        delta = float(np.clip(pi_hat / (gamma_hat * float(T)), 0.0, 1.0)) if gamma_hat > 1e-18 else 1.0
    else:
        var = np.maximum(np.diag(S), 1e-16)
        std = np.sqrt(var)
        corr = S / np.outer(std, std)
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        r_bar = float((np.sum(corr) - N) / (N * (N - 1)))
        r_bar = float(np.clip(r_bar, -0.99, 0.99))
        F = r_bar * np.outer(std, std)
        np.fill_diagonal(F, np.diag(S))

        Y = X * X
        pi_mat = (Y.T @ Y) / float(T) - S * S
        pi_hat = float(np.sum(pi_mat))

        theta = ((X ** 3).T @ X) / float(T) - var[:, None] * S
        np.fill_diagonal(theta, 0.0)
        ratio = np.outer(1.0 / std, std)
        rho_hat = float(np.trace(pi_mat) + r_bar * np.sum(ratio * theta))
        gamma_hat = float(np.sum((S - F) ** 2))
        if gamma_hat <= 1e-18:
            delta = 1.0
        else:
            kappa = (pi_hat - rho_hat) / gamma_hat
            delta = float(np.clip(kappa / float(T), 0.0, 1.0))

    shrunk = delta * F + (1.0 - delta) * S
    cov_ann = project_to_psd(shrunk * float(annualization), min_eig=min_eig)
    return cov_ann, delta


def ewma_covariance(
    returns: np.ndarray,
    span: int = 60,
    annualization: int = 252,
    min_eig: float = 1e-8,
) -> np.ndarray:
    """Compute exponentially weighted PSD covariance matrix."""
    X = np.asarray(returns, dtype=float)
    if X.ndim != 2:
        raise ValueError("returns 2B matris olmalıdır.")
    T, N = X.shape
    if N == 0:
        return np.zeros((0, 0), dtype=float)
    if T < 2:
        return np.eye(N, dtype=float) * max(min_eig, 0.04)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    eff_span = max(2, int(span))
    alpha = 2.0 / (eff_span + 1.0)
    exponents = np.arange(T - 1, -1, -1, dtype=float)
    raw_w = (1.0 - alpha) ** exponents
    w_sum = float(np.sum(raw_w))
    w = raw_w / w_sum if w_sum > 0 else np.full(T, 1.0 / T)

    mean = w @ X
    Xc = X - mean[None, :]
    denom = max(1e-12, 1.0 - float(np.sum(w * w)))
    S = ((Xc * w[:, None]).T @ Xc) / denom
    return project_to_psd(S * float(annualization), min_eig=min_eig)


def estimate_psd_covariance(
    returns: pd.DataFrame | dict[str, pd.DataFrame] | dict[str, pd.Series],
    method: str = "ledoit_wolf_ewma",
    ewma_span: int = 60,
    ewma_blend: float = 0.5,
    shrinkage_override: float | None = None,
    annualization: int = 252,
    min_eig: float = 1e-8,
) -> CovarianceEstimate:
    """Estimate annualized PSD covariance via sample, EWMA, Ledoit-Wolf, or blended LW+EWMA."""
    df = _normalize_returns_df(returns)
    symbols = list(df.columns)
    X = df.to_numpy(dtype=float)
    T, N = X.shape
    norm_method = str(method or "ledoit_wolf_ewma").strip().lower()
    if norm_method not in ("ledoit_wolf_ewma", "ledoit_wolf", "ewma", "sample"):
        norm_method = "ledoit_wolf_ewma"

    shrink_val = 0.0
    if N == 0:
        cov = np.zeros((0, 0), dtype=float)
    elif norm_method == "sample":
        if T < 2:
            cov = np.eye(N, dtype=float) * max(min_eig, 0.04)
        else:
            cov = project_to_psd(np.cov(X, rowvar=False, ddof=1) * float(annualization), min_eig=min_eig)
    elif norm_method == "ewma":
        cov = ewma_covariance(X, span=ewma_span, annualization=annualization, min_eig=min_eig)
    elif norm_method == "ledoit_wolf":
        cov, shrink_val = ledoit_wolf_shrinkage(X, annualization=annualization, min_eig=min_eig)
        if shrinkage_override is not None and T >= 2 and N >= 2:
            delta = float(np.clip(shrinkage_override, 0.0, 1.0))
            Xc = X - X.mean(axis=0, keepdims=True)
            S = (Xc.T @ Xc) / float(T)
            target_m = (np.trace(S) / N) * np.eye(N)
            cov = project_to_psd((delta * target_m + (1.0 - delta) * S) * float(annualization), min_eig=min_eig)
            shrink_val = delta
    else:
        cov_lw, shrink_val = ledoit_wolf_shrinkage(X, annualization=annualization, min_eig=min_eig)
        cov_ew = ewma_covariance(X, span=ewma_span, annualization=annualization, min_eig=min_eig)
        blend = float(np.clip(ewma_blend, 0.0, 1.0))
        cov = project_to_psd(blend * cov_ew + (1.0 - blend) * cov_lw, min_eig=min_eig)

    if N > 0:
        eigs = np.linalg.eigvalsh(cov)
        min_e = float(np.min(eigs))
        max_e = float(np.max(eigs))
        cond = float(max_e / max(abs(min_e), 1e-12))
        is_psd = bool(min_e >= -1e-10)
    else:
        min_e = max_e = cond = 0.0
        is_psd = True

    return CovarianceEstimate(
        symbols=symbols,
        matrix=cov,
        method=norm_method,
        shrinkage_intensity=shrink_val,
        ewma_span=int(ewma_span),
        annualization_factor=int(annualization),
        min_eigenvalue=min_e,
        max_eigenvalue=max_e,
        condition_number=cond,
        is_psd=is_psd,
        observations=T,
    )


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return 0.5 * (corr + corr.T)


def _fallback_cluster_order(dist: np.ndarray) -> list[int]:
    """Deterministic greedy single-linkage clustering leaf order (pure NumPy)."""
    n = dist.shape[0]
    if n <= 2:
        return list(range(n))
    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_i, best_j = 0, 1
        best_d = float("inf")
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d_ij = min(float(dist[a, b]) for a in clusters[i] for b in clusters[j])
                if d_ij < best_d:
                    best_d = d_ij
                    best_i, best_j = i, j
        merged = clusters[best_i] + clusters[best_j]
        clusters.pop(best_j)
        clusters[best_i] = merged
    return clusters[0]


def _get_cluster_variance(cov: np.ndarray, indices: list[int]) -> float:
    sub = cov[np.ix_(indices, indices)]
    diag = np.maximum(np.diag(sub), 1e-16)
    ivp = 1.0 / diag
    ivp = ivp / np.sum(ivp)
    return float(max(1e-16, ivp @ sub @ ivp))


def solve_hrp(
    cov: np.ndarray,
    linkage_method: str = "single",
) -> np.ndarray:
    """Lopez de Prado Hierarchical Risk Parity (HRP) weights summing to 1."""
    n = cov.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)
    if n == 2:
        d = np.maximum(np.diag(cov), 1e-16)
        iv = 1.0 / d
        return iv / np.sum(iv)

    corr = _cov_to_corr(cov)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)

    if _HAS_SCIPY:
        try:
            condensed = _squareform(dist, checks=False)
            link = _linkage(condensed, method=linkage_method)
            sort_order = [int(i) for i in _leaves_list(link)]
        except Exception:
            sort_order = _fallback_cluster_order(dist)
    else:
        sort_order = _fallback_cluster_order(dist)

    weights = np.ones(n, dtype=float)
    clusters: list[list[int]] = [sort_order]
    while clusters:
        next_clusters: list[list[int]] = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            split = len(cl) // 2
            left = cl[:split]
            right = cl[split:]
            var_left = _get_cluster_variance(cov, left)
            var_right = _get_cluster_variance(cov, right)
            alpha = 1.0 - var_left / max(var_left + var_right, 1e-16)
            alpha = float(np.clip(alpha, 0.0, 1.0))
            weights[left] *= alpha
            weights[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    total = float(np.sum(weights))
    return weights / total if total > 0 else np.full(n, 1.0 / n)


def _project_box_simplex(
    w: np.ndarray,
    lower: float,
    upper: float,
    target_sum: float = 1.0,
) -> np.ndarray:
    """Exact Euclidean projection onto {w: sum(w) = target_sum, lower <= w <= upper}."""
    v = np.asarray(w, dtype=float).copy()
    n = len(v)
    if n == 0:
        return v
    lo = float(lower)
    hi = float(upper)
    if lo * n > target_sum:
        lo = target_sum / n
    if hi * n < target_sum:
        hi = target_sum / n
    low_lam = float(np.min(v - hi) - 1.0)
    high_lam = float(np.max(v - lo) + 1.0)
    for _ in range(80):
        mid = 0.5 * (low_lam + high_lam)
        p = np.clip(v - mid, lo, hi)
        if float(np.sum(p)) > target_sum:
            low_lam = mid
        else:
            high_lam = mid
    return np.clip(v - 0.5 * (low_lam + high_lam), lo, hi)


def enforce_constraints(
    weights: np.ndarray,
    symbols: list[str],
    constraints: OptimizationConstraints | None = None,
) -> tuple[np.ndarray, bool, list[str]]:
    """Project weight vector onto box, sector, cash budget, and turnover constraints."""
    n = len(symbols)
    if n == 0:
        return np.zeros(0, dtype=float), True, []

    c = constraints or OptimizationConstraints()
    notes: list[str] = []
    cash_frac = float(np.clip(c.target_cash_pct, 0.0, 0.95))
    target_sum = 1.0 - cash_frac

    min_w = max(0.0, float(c.min_weight)) if c.long_only else float(c.min_weight)
    max_w = max(min_w, float(c.max_weight))
    if max_w * n < target_sum - 1e-9:
        eff_max = target_sum / n
        notes.append(
            f"Üst ağırlık sınırı ({max_w*100:.1f}%) {n} hisse için fizibl değil; efektif sınır {eff_max*100:.1f}% olarak gevşetildi."
        )
        max_w = eff_max
    if min_w * n > target_sum + 1e-9:
        eff_min = target_sum / n
        notes.append(
            f"Alt ağırlık sınırı ({min_w*100:.1f}%) fizibl değil; efektif sınır {eff_min*100:.1f}% olarak ayarlandı."
        )
        min_w = eff_min

    sector_groups: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        sec = str(c.sector_map.get(sym) or "Diğer")
        sector_groups.setdefault(sec, []).append(idx)

    sec_cap = max(min_w, float(c.max_sector_weight))
    n_sectors = len(sector_groups)
    if n_sectors > 0 and sec_cap * n_sectors < target_sum - 1e-9:
        eff_sec = target_sum / n_sectors
        notes.append(
            f"Sektör üst sınırı ({sec_cap*100:.1f}%) {n_sectors} sektör için fizibl değil; efektif sınır {eff_sec*100:.1f}% olarak gevşetildi."
        )
        sec_cap = eff_sec

    w = np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.sum(np.abs(w))) <= 1e-12:
        w = np.full(n, target_sum / n, dtype=float)

    prev_arr: np.ndarray | None = None
    if c.turnover_limit is not None and c.prev_weights:
        raw_prev = np.array([max(0.0, float(c.prev_weights.get(s, 0.0))) for s in symbols], dtype=float)
        p_sum = float(np.sum(raw_prev))
        if p_sum > 1e-12:
            prev_arr = raw_prev * (target_sum / p_sum)
            prev_arr = _project_box_simplex(prev_arr, min_w, max_w, target_sum)

    for _ in range(40):
        w = _project_box_simplex(w, min_w, max_w, target_sum)
        for idxs in sector_groups.values():
            s_val = float(np.sum(w[idxs]))
            if s_val > sec_cap + 1e-9:
                excess = s_val - sec_cap
                w[idxs] = w[idxs] * (sec_cap / s_val)
                other = [k for k in range(n) if k not in idxs]
                if other:
                    free_cap = np.maximum(0.0, max_w - w[other])
                    free_sum = float(np.sum(free_cap))
                    if free_sum > 1e-12:
                        w[other] += excess * (free_cap / free_sum)
        if prev_arr is not None and c.turnover_limit is not None:
            to_val = 0.5 * float(np.sum(np.abs(w - prev_arr)))
            t_lim = float(c.turnover_limit)
            if to_val > t_lim + 1e-9:
                blend = t_lim / to_val
                w = prev_arr + blend * (w - prev_arr)

    w = _project_box_simplex(w, min_w, max_w, target_sum)
    if prev_arr is not None and c.turnover_limit is not None:
        to_val = 0.5 * float(np.sum(np.abs(w - prev_arr)))
        if to_val > float(c.turnover_limit) + 1e-6:
            blend = float(c.turnover_limit) / to_val
            w = prev_arr + blend * (w - prev_arr)

    satisfied = True
    if abs(float(np.sum(w)) - target_sum) > 1e-4:
        satisfied = False
    if np.any(w < min_w - 1e-4) or np.any(w > max_w + 1e-4):
        satisfied = False
    for sec, idxs in sector_groups.items():
        if float(np.sum(w[idxs])) > sec_cap + 1e-3:
            satisfied = False
            notes.append(f"Sektör sınırı uyarısı ({sec}): %{float(np.sum(w[idxs]))*100:.1f} > %{sec_cap*100:.1f}.")
    if prev_arr is not None and c.turnover_limit is not None:
        to_val = 0.5 * float(np.sum(np.abs(w - prev_arr)))
        if to_val > float(c.turnover_limit) + 1e-3:
            satisfied = False
            notes.append(f"Devir (turnover) sınırı aşıldı: %{to_val*100:.1f} > %{float(c.turnover_limit)*100:.1f}.")
    return w, satisfied, notes


def compute_risk_contributions(
    weights: np.ndarray,
    cov: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (portfolio_vol, marginal_risk, risk_contribution, risk_contribution_share)."""
    w = np.asarray(weights, dtype=float)
    n = len(w)
    if n == 0:
        empty = np.zeros(0, dtype=float)
        return 0.0, empty, empty, empty
    port_var = float(max(0.0, w @ cov @ w))
    port_vol = math.sqrt(port_var)
    if port_vol <= 1e-12:
        zeros = np.zeros(n, dtype=float)
        share = np.abs(w) / max(float(np.sum(np.abs(w))), 1e-12)
        return 0.0, zeros, zeros, share
    mrc = (cov @ w) / port_vol
    rc = w * mrc
    rc_total = float(np.sum(rc))
    rc_share = rc / rc_total if abs(rc_total) > 1e-12 else np.full(n, 1.0 / n)
    return port_vol, mrc, rc, rc_share


def solve_risk_parity(
    cov: np.ndarray,
    symbols: list[str],
    constraints: OptimizationConstraints | None = None,
    risk_budget: dict[str, float] | np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Solve Equal Risk Contribution (ERC) / Risk Budgeting via Spinu (2013) + SLSQP."""
    n = cov.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float), "equal_weight"
    c = constraints or OptimizationConstraints()
    target_sum = 1.0 - float(np.clip(c.target_cash_pct, 0.0, 0.95))
    if n == 1:
        return np.array([target_sum], dtype=float), "equal_weight"

    if risk_budget is None:
        b = np.full(n, 1.0 / n, dtype=float)
    elif isinstance(risk_budget, dict):
        raw = np.array([max(1e-6, float(risk_budget.get(s, 1.0))) for s in symbols], dtype=float)
        b = raw / np.sum(raw)
    else:
        raw = np.maximum(1e-6, np.asarray(risk_budget, dtype=float))
        b = raw / np.sum(raw)

    std = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    x0 = (1.0 / std)
    x0 = x0 / np.sum(x0)
    backend = "numpy_spinu"
    w_opt = x0 * target_sum

    if _HAS_SCIPY:
        try:
            def spinu_obj(x: np.ndarray) -> float:
                xc = np.maximum(x, 1e-12)
                return float(0.5 * (xc @ cov @ xc) - np.sum(b * np.log(xc)))

            def spinu_grad(x: np.ndarray) -> np.ndarray:
                xc = np.maximum(x, 1e-12)
                return (cov @ xc) - (b / xc)

            res = _scipy_minimize(
                spinu_obj,
                x0,
                jac=spinu_grad,
                method="L-BFGS-B",
                bounds=[(1e-8, None)] * n,
                options={"ftol": 1e-12, "maxiter": 400},
            )
            if res.success and np.all(np.isfinite(res.x)):
                xr = np.maximum(res.x, 1e-12)
                w_opt = (xr / float(np.sum(xr))) * target_sum
                backend = "scipy_spinu"
        except Exception:
            pass
    else:
        x = x0.copy()
        lr = 0.25 / max(float(np.max(np.diag(cov))), 1e-6)
        for _ in range(500):
            grad = (cov @ x) - (b / np.maximum(x, 1e-12))
            x = np.maximum(x - lr * grad, 1e-8)
            if np.linalg.norm(grad) < 1e-7:
                break
        w_opt = (x / float(np.sum(x))) * target_sum

    w_proj, sat, _ = enforce_constraints(w_opt, symbols, c)
    has_binding_constraints = (
        c.max_weight * n < target_sum + 1.5
        or c.min_weight > 0.0
        or bool(c.sector_map)
        or (c.turnover_limit is not None and bool(c.prev_weights))
    )
    if _HAS_SCIPY and has_binding_constraints and not sat:
        try:
            def erc_obj(w: np.ndarray) -> float:
                _, _, _, rc_share = compute_risk_contributions(w, cov)
                return float(np.sum((rc_share - b) ** 2) * 100.0)

            eff_max = max(target_sum / n, float(c.max_weight))
            eff_min = min(target_sum / n, max(0.0, float(c.min_weight)))
            cons: list[dict[str, Any]] = [
                {"type": "eq", "fun": lambda w: float(np.sum(w) - target_sum)}
            ]
            sec_groups: dict[str, list[int]] = {}
            for idx, sym in enumerate(symbols):
                sec_groups.setdefault(str(c.sector_map.get(sym) or "Diğer"), []).append(idx)
            if len(sec_groups) > 0 and float(c.max_sector_weight) * len(sec_groups) >= target_sum - 1e-9:
                for idxs in sec_groups.values():
                    cons.append({
                        "type": "ineq",
                        "fun": lambda w, ii=idxs, cap=float(c.max_sector_weight): cap - float(np.sum(w[ii])),
                    })
            res2 = _scipy_minimize(
                erc_obj,
                w_proj,
                method="SLSQP",
                bounds=[(eff_min, eff_max)] * n,
                constraints=cons,
                options={"ftol": 1e-10, "maxiter": 250},
            )
            if res2.success and np.all(np.isfinite(res2.x)):
                w_proj = res2.x
                backend = "scipy_slsqp"
        except Exception:
            pass

    return w_proj, backend


def solve_min_cvar(
    returns_matrix: np.ndarray,
    symbols: list[str],
    alpha: float = 0.95,
    constraints: OptimizationConstraints | None = None,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, str]:
    """Rockafellar-Uryasev convex Min-CVaR optimization (exact HiGHS LP + NumPy fallback)."""
    R = np.asarray(returns_matrix, dtype=float)
    T, N = R.shape
    if N == 0:
        return np.zeros(0, dtype=float), "equal_weight"
    c = constraints or OptimizationConstraints()
    target_sum = 1.0 - float(np.clip(c.target_cash_pct, 0.0, 0.95))
    if N == 1:
        return np.array([target_sum], dtype=float), "equal_weight"
    if T < 5:
        return np.full(N, target_sum / N, dtype=float), "equal_weight"

    conf = float(np.clip(alpha, 0.50, 0.995))
    eff_min = min(target_sum / N, max(0.0, float(c.min_weight)))
    eff_max = max(target_sum / N, float(c.max_weight))

    sec_groups: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        sec_groups.setdefault(str(c.sector_map.get(sym) or "Diğer"), []).append(idx)
    eff_sec_cap = float(c.max_sector_weight)
    if sec_groups and eff_sec_cap * len(sec_groups) < target_sum - 1e-9:
        eff_sec_cap = target_sum / len(sec_groups)

    prev_arr: np.ndarray | None = None
    use_turnover = False
    if c.turnover_limit is not None and c.prev_weights:
        raw_prev = np.array([max(0.0, float(c.prev_weights.get(s, 0.0))) for s in symbols], dtype=float)
        p_sum = float(np.sum(raw_prev))
        if p_sum > 1e-12:
            prev_arr = _project_box_simplex(raw_prev * (target_sum / p_sum), eff_min, eff_max, target_sum)
            use_turnover = True

    if _HAS_SCIPY:
        try:
            # Variables: [w (N), z (1), u (T), optional d (N) for L1 turnover]
            n_d = N if use_turnover else 0
            n_vars = N + 1 + T + n_d
            c_obj = np.zeros(n_vars, dtype=float)
            c_obj[N] = 1.0
            c_obj[N + 1 : N + 1 + T] = 1.0 / ((1.0 - conf) * float(T))

            rows_ub: list[np.ndarray] = []
            rhs_ub: list[float] = []

            # -R @ w - z - u <= 0
            A_cvar = np.zeros((T, n_vars), dtype=float)
            A_cvar[:, :N] = -R
            A_cvar[:, N] = -1.0
            A_cvar[:, N + 1 : N + 1 + T] = -np.eye(T, dtype=float)
            rows_ub.append(A_cvar)
            rhs_ub.append(np.zeros(T, dtype=float))

            # Sector caps: sum_{i in s} w_i <= eff_sec_cap
            for idxs in sec_groups.values():
                if len(idxs) < N:
                    row = np.zeros((1, n_vars), dtype=float)
                    row[0, idxs] = 1.0
                    rows_ub.append(row)
                    rhs_ub.append(np.array([eff_sec_cap], dtype=float))

            # Turnover linearization: w_i - d_i <= prev_i, -w_i - d_i <= -prev_i, 0.5*sum(d) <= limit
            if use_turnover and prev_arr is not None:
                d_off = N + 1 + T
                A_p = np.zeros((N, n_vars), dtype=float)
                A_p[:, :N] = np.eye(N)
                A_p[:, d_off:] = -np.eye(N)
                rows_ub.append(A_p)
                rhs_ub.append(prev_arr)

                A_m = np.zeros((N, n_vars), dtype=float)
                A_m[:, :N] = -np.eye(N)
                A_m[:, d_off:] = -np.eye(N)
                rows_ub.append(A_m)
                rhs_ub.append(-prev_arr)

                A_to = np.zeros((1, n_vars), dtype=float)
                A_to[0, d_off:] = 0.5
                rows_ub.append(A_to)
                rhs_ub.append(np.array([float(c.turnover_limit)], dtype=float))

            A_ub = np.vstack(rows_ub)
            b_ub = np.concatenate(rhs_ub)
            A_eq = np.zeros((1, n_vars), dtype=float)
            A_eq[0, :N] = 1.0
            b_eq = np.array([target_sum], dtype=float)
            bounds = ([(eff_min, eff_max)] * N) + [(None, None)] + ([(0.0, None)] * T) + ([(0.0, None)] * n_d)

            res = _scipy_linprog(
                c_obj,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
            )
            if res.success and np.all(np.isfinite(res.x[:N])):
                return res.x[:N].copy(), "scipy_highs_lp"
        except Exception:
            pass

    # Pure-NumPy smooth softplus-CVaR projected gradient fallback
    w = np.full(N, target_sum / N, dtype=float)
    z = float(np.quantile(-(R @ w), conf))
    beta = 60.0
    inv_tail = 1.0 / ((1.0 - conf) * float(T))
    for step in range(400):
        losses = -(R @ w)
        scaled = np.clip(beta * (losses - z), -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-scaled))
        grad_w = -(inv_tail * (sig @ R)) + 2.0 * l2_reg * w
        grad_z = 1.0 - inv_tail * float(np.sum(sig))
        lr = 0.08 / math.sqrt(1.0 + 0.03 * step)
        w, _, _ = enforce_constraints(w - lr * grad_w, symbols, c)
        z = z - lr * grad_z
    return w, "numpy_softplus_cvar"


def solve_min_variance(
    cov: np.ndarray,
    symbols: list[str],
    constraints: OptimizationConstraints | None = None,
) -> tuple[np.ndarray, str]:
    """Global Minimum Variance (GMV) quadratic program."""
    n = cov.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float), "equal_weight"
    c = constraints or OptimizationConstraints()
    target_sum = 1.0 - float(np.clip(c.target_cash_pct, 0.0, 0.95))
    if n == 1:
        return np.array([target_sum], dtype=float), "equal_weight"

    w0, _, _ = enforce_constraints(np.full(n, target_sum / n, dtype=float), symbols, c)
    eff_min = min(target_sum / n, max(0.0, float(c.min_weight)))
    eff_max = max(target_sum / n, float(c.max_weight))
    sec_groups: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        sec_groups.setdefault(str(c.sector_map.get(sym) or "Diğer"), []).append(idx)
    eff_sec = float(c.max_sector_weight)
    if sec_groups and eff_sec * len(sec_groups) < target_sum - 1e-9:
        eff_sec = target_sum / len(sec_groups)

    if _HAS_SCIPY:
        try:
            cons: list[dict[str, Any]] = [
                {"type": "eq", "fun": lambda w: float(np.sum(w) - target_sum)}
            ]
            for idxs in sec_groups.values():
                if len(idxs) < n:
                    cons.append({
                        "type": "ineq",
                        "fun": lambda w, ii=idxs, cap=eff_sec: cap - float(np.sum(w[ii])),
                    })
            res = _scipy_minimize(
                lambda w: float(w @ cov @ w),
                w0,
                jac=lambda w: 2.0 * (cov @ w),
                method="SLSQP",
                bounds=[(eff_min, eff_max)] * n,
                constraints=cons,
                options={"ftol": 1e-12, "maxiter": 400},
            )
            if res.success and np.all(np.isfinite(res.x)):
                return res.x.copy(), "scipy_slsqp"
        except Exception:
            pass

    w = w0.copy()
    L = max(float(np.max(np.linalg.eigvalsh(cov))), 1e-6)
    for _ in range(400):
        grad = 2.0 * (cov @ w)
        w, _, _ = enforce_constraints(w - (0.5 / L) * grad, symbols, c)
    return w, "numpy_pgd"


def build_views_from_alpha_picks(
    picks: list[dict[str, Any]],
    symbols: list[str] | None = None,
    max_annual_view_pct: float = 45.0,
    min_annual_view_pct: float = -25.0,
) -> list[dict[str, Any]]:
    """Convert AlphaEngine signal/confidence scores into Black-Litterman absolute views."""
    sym_set = set(symbols) if symbols else None
    views: list[dict[str, Any]] = []
    for p in (picks or []):
        if not isinstance(p, dict):
            continue
        sym = str(p.get("symbol") or "").strip()
        if not sym or (sym_set is not None and sym not in sym_set):
            continue
        alpha_sc = float(p.get("alpha_score") if p.get("alpha_score") is not None else 50.0)
        win_prob = float(p.get("win_probability_pct") if p.get("win_probability_pct") is not None else 55.0)
        ev_raw = p.get("expected_value_pct")
        if ev_raw is not None:
            # Conservative annualized mapping of per-trade EV%
            exp_ret_pct = float(ev_raw) * 4.5 + (alpha_sc - 50.0) * 0.25
        else:
            exp_ret_pct = ((alpha_sc - 50.0) / 50.0) * 28.0

        sig = str(p.get("signal") or "").upper()
        if sig in ("SELL", "STRONG_SELL"):
            exp_ret_pct = -abs(exp_ret_pct) if exp_ret_pct != 0 else -12.0
        exp_ret_pct = float(np.clip(exp_ret_pct, min_annual_view_pct, max_annual_view_pct))

        mtf_bonus = 0.08 if p.get("mtf_aligned") else 0.0
        conf = 0.20 + 0.55 * float(np.clip((win_prob - 35.0) / 50.0, 0.0, 1.0)) + 0.15 * float(np.clip(alpha_sc / 100.0, 0.0, 1.0)) + mtf_bonus
        conf = float(np.clip(conf, 0.15, 0.95))
        views.append({
            "symbol": sym,
            "expected_return_annual": round(exp_ret_pct / 100.0, 6),
            "expected_return_pct": round(exp_ret_pct, 2),
            "confidence": round(conf, 3),
            "source": str(p.get("setup_type") or "ALPHA_ENGINE"),
        })
    return views


def compute_black_litterman_posterior(
    cov_annual: np.ndarray,
    symbols: list[str],
    market_weights: dict[str, float] | np.ndarray | None = None,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    views: list[dict[str, Any]] | None = None,
    view_P: np.ndarray | None = None,
    view_Q: np.ndarray | None = None,
    view_omega: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute Black-Litterman posterior expected returns & covariance (Kalman-gain form)."""
    n = len(symbols)
    if n == 0:
        z = np.zeros(0, dtype=float)
        return z, z, np.zeros((0, 0), dtype=float), []

    if market_weights is None:
        w_mkt = np.full(n, 1.0 / n, dtype=float)
    elif isinstance(market_weights, dict):
        raw = np.array([max(0.0, float(market_weights.get(s, 0.0))) for s in symbols], dtype=float)
        w_mkt = raw / np.sum(raw) if float(np.sum(raw)) > 1e-12 else np.full(n, 1.0 / n, dtype=float)
    else:
        raw = np.maximum(0.0, np.asarray(market_weights, dtype=float))
        w_mkt = raw / np.sum(raw) if float(np.sum(raw)) > 1e-12 else np.full(n, 1.0 / n, dtype=float)

    delta = max(0.1, float(risk_aversion))
    t_val = float(np.clip(tau, 1e-4, 1.0))
    pi = delta * (cov_annual @ w_mkt)
    tau_cov = t_val * cov_annual

    sym_idx = {s: i for i, s in enumerate(symbols)}
    used_views: list[dict[str, Any]] = []
    P: np.ndarray | None = None
    Q: np.ndarray | None = None
    Omega: np.ndarray | None = None

    if view_P is not None and view_Q is not None:
        P = np.asarray(view_P, dtype=float)
        Q = np.asarray(view_Q, dtype=float).reshape(-1)
        if view_omega is not None:
            Omega = np.asarray(view_omega, dtype=float)
        else:
            diag_v = np.maximum(np.diag(P @ tau_cov @ P.T), 1e-8)
            Omega = np.diag(diag_v)
    elif views:
        p_rows: list[np.ndarray] = []
        q_vals: list[float] = []
        o_vals: list[float] = []
        for v in views:
            if not isinstance(v, dict):
                continue
            sym = str(v.get("symbol") or "").strip()
            if sym not in sym_idx:
                continue
            p_row = np.zeros(n, dtype=float)
            p_row[sym_idx[sym]] = 1.0
            if v.get("expected_return_annual") is not None:
                q_k = float(v["expected_return_annual"])
            elif v.get("expected_return_pct") is not None:
                q_k = float(v["expected_return_pct"]) / 100.0
            else:
                continue
            conf = float(np.clip(v.get("confidence", 0.5), 0.05, 0.99))
            base_var = float(max(1e-8, p_row @ tau_cov @ p_row))
            omega_k = base_var * ((1.0 - conf) / conf)
            p_rows.append(p_row)
            q_vals.append(q_k)
            o_vals.append(omega_k)
            used_views.append({
                "symbol": sym,
                "expected_return_pct": round(q_k * 100.0, 2),
                "confidence": round(conf, 3),
                "source": str(v.get("source") or "USER_VIEW"),
            })
        if p_rows:
            P = np.vstack(p_rows)
            Q = np.asarray(q_vals, dtype=float)
            Omega = np.diag(np.asarray(o_vals, dtype=float))

    if P is None or Q is None or Omega is None or len(Q) == 0:
        return pi, pi.copy(), project_to_psd(cov_annual + tau_cov), []

    M = P @ tau_cov @ P.T + Omega
    M = 0.5 * (M + M.T) + np.eye(M.shape[0]) * 1e-12
    innovation = Q - (P @ pi)
    kalman = np.linalg.solve(M, P @ tau_cov).T
    mu_bl = pi + kalman @ innovation
    cov_bl = project_to_psd(cov_annual + tau_cov - kalman @ (P @ tau_cov))
    return pi, mu_bl, cov_bl, used_views


def _solve_black_litterman_weights(
    mu_bl: np.ndarray,
    cov_bl: np.ndarray,
    symbols: list[str],
    risk_aversion: float,
    constraints: OptimizationConstraints | None = None,
) -> tuple[np.ndarray, str]:
    n = len(symbols)
    if n == 0:
        return np.zeros(0, dtype=float), "equal_weight"
    c = constraints or OptimizationConstraints()
    target_sum = 1.0 - float(np.clip(c.target_cash_pct, 0.0, 0.95))
    if n == 1:
        return np.array([target_sum], dtype=float), "black_litterman_closed_form"

    delta = max(0.1, float(risk_aversion))
    w0, _, _ = enforce_constraints(np.full(n, target_sum / n, dtype=float), symbols, c)
    eff_min = min(target_sum / n, max(0.0, float(c.min_weight)))
    eff_max = max(target_sum / n, float(c.max_weight))
    sec_groups: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        sec_groups.setdefault(str(c.sector_map.get(sym) or "Diğer"), []).append(idx)
    eff_sec = float(c.max_sector_weight)
    if sec_groups and eff_sec * len(sec_groups) < target_sum - 1e-9:
        eff_sec = target_sum / len(sec_groups)

    if _HAS_SCIPY:
        try:
            cons: list[dict[str, Any]] = [
                {"type": "eq", "fun": lambda w: float(np.sum(w) - target_sum)}
            ]
            for idxs in sec_groups.values():
                if len(idxs) < n:
                    cons.append({
                        "type": "ineq",
                        "fun": lambda w, ii=idxs, cap=eff_sec: cap - float(np.sum(w[ii])),
                    })
            res = _scipy_minimize(
                lambda w: float(0.5 * delta * (w @ cov_bl @ w) - (mu_bl @ w)),
                w0,
                jac=lambda w: delta * (cov_bl @ w) - mu_bl,
                method="SLSQP",
                bounds=[(eff_min, eff_max)] * n,
                constraints=cons,
                options={"ftol": 1e-12, "maxiter": 400},
            )
            if res.success and np.all(np.isfinite(res.x)):
                return res.x.copy(), "black_litterman_slsqp"
        except Exception:
            pass

    w = w0.copy()
    L = max(float(delta * np.max(np.linalg.eigvalsh(cov_bl))), 1e-6)
    for _ in range(400):
        grad = delta * (cov_bl @ w) - mu_bl
        w, _, _ = enforce_constraints(w - (0.5 / L) * grad, symbols, c)
    return w, "black_litterman_pgd"


def _empirical_var_cvar(port_rets: np.ndarray, alpha: float) -> tuple[float, float]:
    """Return positive loss percentages (VaR, CVaR) for a 1D return array."""
    if len(port_rets) == 0:
        return 0.0, 0.0
    losses = -np.asarray(port_rets, dtype=float)
    q = float(np.quantile(losses, float(np.clip(alpha, 0.5, 0.999))))
    tail = losses[losses >= q - 1e-12]
    cvar = float(np.mean(tail)) if len(tail) > 0 else q
    return max(0.0, q * 100.0), max(0.0, cvar * 100.0)


def optimize_portfolio(
    returns: pd.DataFrame | dict[str, pd.DataFrame] | dict[str, pd.Series],
    method: str = "hrp",
    constraints: OptimizationConstraints | None = None,
    cov_method: str = "ledoit_wolf_ewma",
    ewma_span: int = 60,
    ewma_blend: float = 0.5,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    risk_free_rate: float = 0.0,
    cvar_alpha: float = 0.95,
    views: list[dict[str, Any]] | None = None,
    alpha_picks: list[dict[str, Any]] | None = None,
    market_weights: dict[str, float] | np.ndarray | None = None,
    risk_budget: dict[str, float] | np.ndarray | None = None,
    annualization: int = 252,
    cov_override: CovarianceEstimate | None = None,
) -> PortfolioOptimizationResult:
    """Unified convex portfolio optimization & risk budgeting interface."""
    df = _normalize_returns_df(returns)
    symbols = list(df.columns)
    n = len(symbols)
    if n == 0:
        raise ValueError("Optimizasyon için en az 1 varlık gereklidir.")

    norm_method = str(method or "hrp").strip().lower()
    if norm_method not in _METHOD_LABELS_TR:
        raise ValueError(f"Desteklenmeyen optimizasyon yöntemi: {method}")

    c = constraints or OptimizationConstraints()
    cov_est = cov_override or estimate_psd_covariance(
        df,
        method=cov_method,
        ewma_span=ewma_span,
        ewma_blend=ewma_blend,
        annualization=annualization,
    )
    cov = cov_est.matrix
    R = df.to_numpy(dtype=float)
    sample_mu_ann = (R.mean(axis=0) * float(annualization)) if R.shape[0] > 0 else np.zeros(n, dtype=float)

    used_views: list[dict[str, Any]] = []
    posterior_mu = sample_mu_ann.copy()
    cash_frac = float(np.clip(c.target_cash_pct, 0.0, 0.95))
    target_sum = 1.0 - cash_frac

    if norm_method == "equal":
        w_raw = np.full(n, target_sum / n, dtype=float)
        backend = "equal_weight"
    elif norm_method == "hrp":
        w_raw = solve_hrp(cov) * target_sum
        backend = "hrp_recursive"
    elif norm_method == "risk_parity":
        w_raw, backend = solve_risk_parity(cov, symbols, constraints=c, risk_budget=risk_budget)
    elif norm_method == "min_cvar":
        w_raw, backend = solve_min_cvar(R, symbols, alpha=cvar_alpha, constraints=c)
    elif norm_method == "min_variance":
        w_raw, backend = solve_min_variance(cov, symbols, constraints=c)
    elif norm_method == "black_litterman":
        eff_views = list(views) if views else []
        if not eff_views and alpha_picks:
            eff_views = build_views_from_alpha_picks(alpha_picks, symbols=symbols)
        _, posterior_mu, cov_bl, used_views = compute_black_litterman_posterior(
            cov_annual=cov,
            symbols=symbols,
            market_weights=market_weights,
            risk_aversion=risk_aversion,
            tau=tau,
            views=eff_views,
        )
        w_raw, backend = _solve_black_litterman_weights(
            mu_bl=posterior_mu,
            cov_bl=cov_bl,
            symbols=symbols,
            risk_aversion=risk_aversion,
            constraints=c,
        )
    else:
        w_raw = np.full(n, target_sum / n, dtype=float)
        backend = "equal_weight"

    w_final, satisfied, notes = enforce_constraints(w_raw, symbols, c)
    port_vol, mrc, rc, rc_share = compute_risk_contributions(w_final, cov)
    asset_vols = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    weighted_asset_vol = float(np.sum(w_final * asset_vols))
    div_ratio = float(weighted_asset_vol / max(port_vol, 1e-12)) if port_vol > 1e-12 else 1.0

    w_norm = w_final / max(float(np.sum(w_final)), 1e-12)
    eff_n_bets = float(1.0 / max(float(np.sum(w_norm ** 2)), 1e-12))
    eff_n_risk = float(1.0 / max(float(np.sum(rc_share ** 2)), 1e-12))

    port_rets = R @ w_final if R.shape[0] > 0 else np.zeros(0, dtype=float)
    var_95, cvar_95 = _empirical_var_cvar(port_rets, 0.95)
    _, cvar_99 = _empirical_var_cvar(port_rets, 0.99)

    exp_mu_vec = posterior_mu if norm_method == "black_litterman" else sample_mu_ann
    exp_ret_ann = float(w_final @ exp_mu_vec)
    sharpe = float((exp_ret_ann - float(risk_free_rate)) / max(port_vol, 1e-12)) if port_vol > 1e-12 else 0.0

    prev_dict = c.prev_weights or {}
    turnover = 0.0
    if prev_dict:
        raw_prev = np.array([max(0.0, float(prev_dict.get(s, 0.0))) for s in symbols], dtype=float)
        p_sum = float(np.sum(raw_prev))
        if p_sum > 1e-12:
            prev_norm = raw_prev * (target_sum / p_sum)
            turnover = 0.5 * float(np.sum(np.abs(w_final - prev_norm))) * 100.0

    weights_dict = {s: round(float(w_final[i]), 6) for i, s in enumerate(symbols)}
    weights_pct_dict = {s: round(float(w_final[i] * 100.0), 2) for i, s in enumerate(symbols)}
    rc_dict = {s: round(float(rc[i]), 6) for i, s in enumerate(symbols)}
    rc_pct_dict = {s: round(float(rc_share[i] * 100.0), 2) for i, s in enumerate(symbols)}

    sector_weights: dict[str, float] = {}
    allocations: list[dict[str, Any]] = []
    for i, sym in enumerate(symbols):
        sec = str(c.sector_map.get(sym) or "Diğer")
        w_pct = float(w_final[i] * 100.0)
        sector_weights[sec] = sector_weights.get(sec, 0.0) + w_pct
        prev_pct = round(float(prev_dict[sym] * 100.0), 2) if sym in prev_dict else None
        delta_pct = round(w_pct - prev_pct, 2) if prev_pct is not None else None
        alloc = AssetAllocation(
            symbol=sym,
            sector=sec,
            weight=round(float(w_final[i]), 6),
            weight_pct=round(w_pct, 2),
            risk_contribution=round(float(rc[i]), 6),
            risk_contribution_pct=round(float(rc_share[i] * 100.0), 2),
            marginal_risk=round(float(mrc[i]), 6),
            annual_vol_pct=round(float(asset_vols[i] * 100.0), 2),
            expected_return_pct=round(float(sample_mu_ann[i] * 100.0), 2),
            posterior_return_pct=round(float(posterior_mu[i] * 100.0), 2) if norm_method == "black_litterman" else None,
            prev_weight_pct=prev_pct,
            turnover_delta_pct=delta_pct,
        )
        allocations.append(alloc.to_dict())

    allocations.sort(key=lambda a: a["weight_pct"], reverse=True)
    sector_weights_pct = {k: round(v, 2) for k, v in sorted(sector_weights.items(), key=lambda kv: kv[1], reverse=True)}
    post_dict = {s: round(float(posterior_mu[i] * 100.0), 2) for i, s in enumerate(symbols)} if norm_method == "black_litterman" else {}

    method_lbl = _METHOD_LABELS_TR[norm_method]
    summary_tr = (
        f"{method_lbl}: {n} varlık | Yıllık Vol %{port_vol*100:.1f} | "
        f"Günlük CVaR %95 %{cvar_95:.2f} | Çeşitlendirme Oranı {div_ratio:.2f}x | "
        f"Efektif N (Ağırlık/Risk): {eff_n_bets:.1f}/{eff_n_risk:.1f}."
    )
    return PortfolioOptimizationResult(
        method=norm_method,
        method_label_tr=method_lbl,
        symbols=symbols,
        weights=weights_dict,
        weights_pct=weights_pct_dict,
        risk_contributions=rc_dict,
        risk_contributions_pct=rc_pct_dict,
        sector_weights_pct=sector_weights_pct,
        allocations=allocations,
        expected_return_annual_pct=round(exp_ret_ann * 100.0, 2),
        portfolio_vol_annual_pct=round(port_vol * 100.0, 2),
        sharpe_estimate=round(sharpe, 2),
        cvar_95_daily_pct=round(cvar_95, 2),
        cvar_99_daily_pct=round(cvar_99, 2),
        var_95_daily_pct=round(var_95, 2),
        diversification_ratio=round(div_ratio, 3),
        effective_n_bets=round(eff_n_bets, 2),
        effective_n_risk=round(eff_n_risk, 2),
        turnover_one_way_pct=round(turnover, 2),
        constraints_satisfied=satisfied,
        constraint_notes=notes,
        solver_backend=backend,
        covariance_meta=cov_est.to_dict(),
        posterior_returns_pct=post_dict,
        black_litterman_views=used_views,
        cash_weight_pct=round(cash_frac * 100.0, 2),
        summary_tr=summary_tr,
    )


def compare_optimization_methods(
    returns: pd.DataFrame | dict[str, pd.DataFrame] | dict[str, pd.Series],
    methods: list[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run multiple optimization methods side-by-side on a shared PSD covariance estimate."""
    chosen = methods or ["equal", "hrp", "risk_parity", "min_cvar", "black_litterman"]
    df = _normalize_returns_df(returns)
    cov_est = estimate_psd_covariance(
        df,
        method=str(kwargs.get("cov_method", "ledoit_wolf_ewma")),
        ewma_span=int(kwargs.get("ewma_span", 60)),
        ewma_blend=float(kwargs.get("ewma_blend", 0.5)),
    )
    results: dict[str, dict[str, Any]] = {}
    for m in chosen:
        res = optimize_portfolio(df, method=m, cov_override=cov_est, **kwargs)
        results[m] = res.to_dict()

    min_cvar_method = min(results.items(), key=lambda kv: kv[1]["cvar_95_daily_pct"])[0]
    min_vol_method = min(results.items(), key=lambda kv: kv[1]["portfolio_vol_annual_pct"])[0]
    max_div_method = max(results.items(), key=lambda kv: kv[1]["diversification_ratio"])[0]
    return {
        "methods": results,
        "best_min_cvar": min_cvar_method,
        "best_min_vol": min_vol_method,
        "best_diversification": max_div_method,
        "covariance_meta": cov_est.to_dict(),
    }


def compute_portfolio_weights_from_picks(
    picks: list[dict[str, Any]],
    ohlcv_map: dict[str, pd.DataFrame] | None = None,
    returns: pd.DataFrame | None = None,
    method: str = "black_litterman",
    constraints: OptimizationConstraints | None = None,
    cov_method: str = "ledoit_wolf_ewma",
    risk_aversion: float = 2.5,
    cvar_alpha: float = 0.95,
) -> PortfolioOptimizationResult:
    """Optimize AlphaEngine picks using historical returns when available, else structured PSD fallback."""
    valid_picks = [p for p in (picks or []) if isinstance(p, dict) and p.get("symbol")]
    if not valid_picks:
        raise ValueError("Ağırlık optimizasyonu için en az 1 sinyal gereklidir.")

    symbols = [str(p["symbol"]) for p in valid_picks]
    ret_df: pd.DataFrame | None = None
    if returns is not None and not returns.empty:
        cols = [s for s in symbols if s in returns.columns]
        if len(cols) == len(symbols):
            ret_df = returns[cols].copy()
    elif ohlcv_map:
        sub: dict[str, pd.Series] = {}
        for s in symbols:
            odf = ohlcv_map.get(s)
            if odf is not None and "Close" in odf.columns and len(odf) >= 20:
                sub[s] = odf["Close"].pct_change()
        if len(sub) == len(symbols):
            ret_df = pd.DataFrame(sub).dropna(how="all").fillna(0.0)

    cov_override: CovarianceEstimate | None = None
    if ret_df is None or len(ret_df) < 15:
        # Deterministic sector-correlated PSD covariance fallback from ATR/vol estimates
        n = len(symbols)
        vols = []
        sectors = []
        for p in valid_picks:
            px = max(0.01, float(p.get("price") or 100.0))
            tp = p.get("trade_plan") or {}
            stop_px = float(tp.get("stop_loss") or (px * 0.95))
            stop_dist = max(0.015, min(0.12, abs(px - stop_px) / px))
            ann_v = max(0.18, min(0.85, stop_dist * 0.5 * math.sqrt(252.0)))
            vols.append(ann_v)
            sectors.append(str(p.get("sector") or "Diğer"))
        corr = np.full((n, n), 0.35, dtype=float)
        for i in range(n):
            for j in range(n):
                if i == j:
                    corr[i, j] = 1.0
                elif sectors[i] == sectors[j]:
                    corr[i, j] = 0.70
        v_arr = np.asarray(vols, dtype=float)
        cov_mat = project_to_psd(corr * np.outer(v_arr, v_arr))
        eigs = np.linalg.eigvalsh(cov_mat)
        cov_override = CovarianceEstimate(
            symbols=symbols,
            matrix=cov_mat,
            method="synthetic_sector_psd",
            shrinkage_intensity=0.0,
            ewma_span=60,
            annualization_factor=252,
            min_eigenvalue=float(np.min(eigs)),
            max_eigenvalue=float(np.max(eigs)),
            condition_number=float(np.max(eigs) / max(abs(float(np.min(eigs))), 1e-12)),
            is_psd=True,
            observations=0,
        )
        # Build deterministic scenario proxy rows so Min-CVaR and return metrics work cleanly
        rng = np.random.default_rng(42)
        daily_cov = cov_mat / 252.0
        syn_rets = rng.multivariate_normal(np.zeros(n), daily_cov, size=120)
        ret_df = pd.DataFrame(syn_rets, columns=symbols)

    return optimize_portfolio(
        ret_df,
        method=method,
        constraints=constraints,
        cov_method=cov_method,
        risk_aversion=risk_aversion,
        cvar_alpha=cvar_alpha,
        alpha_picks=valid_picks,
        cov_override=cov_override,
    )
