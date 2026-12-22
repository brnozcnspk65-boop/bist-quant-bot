"""Institutional Stress Testing, Historical Crisis Scenarios & VaR/ES (CVaR) Engine (EPIC-16)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bist_bot.universe import get_stock_info, normalize_symbol

_Z_95 = 1.6448536269514722
_Z_99 = 2.3263478740408408
_PHI_95 = math.exp(-0.5 * _Z_95 * _Z_95) / math.sqrt(2.0 * math.pi)
_PHI_99 = math.exp(-0.5 * _Z_99 * _Z_99) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class CrisisScenario:
    scenario_id: str
    name_tr: str
    description_tr: str
    severity: str
    duration_days: int
    equity_shock_pct: float
    fx_shock_pct: float
    rate_shock_bps: float
    correlation_shock: float
    liquidity_haircut_pct: float
    sector_multipliers: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VarEsMetrics:
    method: str
    horizon_days: int
    samples: int
    var_95_pct: float
    var_99_pct: float
    es_95_pct: float
    es_99_pct: float
    var_95_try: float = 0.0
    var_99_try: float = 0.0
    es_95_try: float = 0.0
    es_99_try: float = 0.0
    daily_vol_pct: float = 0.0
    annual_vol_pct: float = 0.0
    skewness: float = 0.0
    excess_kurtosis: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioStressResult:
    scenario_id: str
    name_tr: str
    description_tr: str
    severity: str
    duration_days: int
    equity_shock_pct: float
    fx_shock_pct: float
    rate_shock_bps: float
    liquidity_haircut_pct: float
    correlation_shock: float
    gross_pnl_try: float
    gross_loss_try: float
    gross_loss_pct: float
    viop_hedge_pnl_try: float
    net_pnl_try: float
    net_loss_try: float
    net_loss_pct: float
    hedge_effectiveness_pct: float
    position_impacts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StressMonteCarloResult:
    distribution: str
    simulations: int
    horizon_days: int
    df: float
    correlation_shock: float
    jump_prob: float
    portfolio_value: float
    var_95_pct: float
    var_99_pct: float
    es_95_pct: float
    es_99_pct: float
    var_95_try: float
    var_99_try: float
    es_95_try: float
    es_99_try: float
    median_return_pct: float
    worst_loss_pct: float
    prob_loss_10_pct: float
    prob_loss_20_pct: float
    loss_histogram: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StressTestReport:
    portfolio_value: float
    invested_value: float
    cash: float
    viop_short_contracts: int
    viop_price: float
    risk_rating: str
    summary_tr: str
    scenarios: list[dict[str, Any]]
    var_methods: dict[str, dict[str, Any]]
    monte_carlo: dict[str, Any]
    fat_tail_comparison: dict[str, Any]
    component_var: list[dict[str, Any]]
    empty_portfolio: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Sector sensitivity matrix (normalized lowercase ASCII keys)
_SECTOR_FX_SENSITIVITY: dict[str, float] = {
    "bankacilik": -0.35,
    "finans": -0.25,
    "gyo": -0.30,
    "enerji": -0.15,
    "perakende": -0.10,
    "gida": 0.05,
    "telekom": -0.10,
    "teknoloji": 0.25,
    "savunma": 0.55,
    "havacilik": 0.45,
    "otomotiv": 0.40,
    "demir": 0.45,
    "kimya": 0.20,
    "holding": 0.20,
    "saglik": 0.10,
    "madencilik": 0.50,
    "cam": 0.30,
}

_SECTOR_RATE_SENSITIVITY: dict[str, float] = {
    "bankacilik": 0.65,
    "gyo": 0.70,
    "teknoloji": 0.50,
    "otomotiv": 0.35,
    "holding": 0.30,
    "perakende": 0.15,
    "gida": 0.10,
    "savunma": 0.15,
    "havacilik": 0.25,
    "enerji": 0.30,
    "demir": 0.25,
    "telekom": 0.20,
    "saglik": 0.10,
}

_SECTOR_DEFAULT_BETA: dict[str, float] = {
    "bankacilik": 1.25,
    "havacilik": 1.15,
    "demir": 1.15,
    "otomotiv": 1.05,
    "holding": 1.05,
    "enerji": 1.00,
    "teknoloji": 1.10,
    "savunma": 0.90,
    "gyo": 1.15,
    "perakende": 0.78,
    "gida": 0.70,
    "telekom": 0.80,
    "saglik": 0.72,
}


HISTORICAL_SCENARIOS: dict[str, CrisisScenario] = {
    "gfc_2008": CrisisScenario(
        scenario_id="gfc_2008",
        name_tr="2008 Küresel Finans Krizi",
        description_tr="Lehman çöküşü benzeri sistemik likidite şoku, yabancı çıkışı ve derin değerleme daralması.",
        severity="EXTREME",
        duration_days=90,
        equity_shock_pct=-55.0,
        fx_shock_pct=35.0,
        rate_shock_bps=400.0,
        correlation_shock=0.55,
        liquidity_haircut_pct=3.0,
        sector_multipliers={
            "bankacilik": 1.25,
            "holding": 1.15,
            "demir": 1.20,
            "otomotiv": 1.18,
            "havacilik": 1.10,
            "gyo": 1.22,
            "enerji": 1.02,
            "teknoloji": 1.08,
            "savunma": 0.82,
            "perakende": 0.72,
            "gida": 0.62,
            "telekom": 0.68,
            "saglik": 0.60,
        },
    ),
    "covid_2020": CrisisScenario(
        scenario_id="covid_2020",
        name_tr="2020 COVID-19 Şoku",
        description_tr="Ani küresel kapanma, havacılık/turizm duruşu ve hızlı korelasyon sıçraması.",
        severity="HIGH",
        duration_days=25,
        equity_shock_pct=-32.0,
        fx_shock_pct=16.0,
        rate_shock_bps=-150.0,
        correlation_shock=0.60,
        liquidity_haircut_pct=2.2,
        sector_multipliers={
            "havacilik": 1.55,
            "bankacilik": 1.08,
            "enerji": 1.22,
            "otomotiv": 1.05,
            "gyo": 1.12,
            "demir": 0.98,
            "holding": 1.00,
            "savunma": 0.82,
            "teknoloji": 0.62,
            "perakende": 0.56,
            "gida": 0.48,
            "telekom": 0.60,
            "saglik": 0.42,
        },
    ),
    "fx_rate_shock": CrisisScenario(
        scenario_id="fx_rate_shock",
        name_tr="Kur & Faiz Şoku (2018-2021)",
        description_tr="USD/TRY sıçraması ve sert politika faizi artışı; ihracatçı hisseler doğal hedge sağlar.",
        severity="HIGH",
        duration_days=30,
        equity_shock_pct=-22.0,
        fx_shock_pct=45.0,
        rate_shock_bps=1200.0,
        correlation_shock=0.35,
        liquidity_haircut_pct=1.8,
        sector_multipliers={
            "bankacilik": 1.40,
            "gyo": 1.38,
            "enerji": 1.10,
            "perakende": 0.88,
            "gida": 0.78,
            "teknoloji": 0.85,
            "holding": 0.88,
            "havacilik": 0.72,
            "otomotiv": 0.68,
            "demir": 0.62,
            "savunma": 0.55,
            "madencilik": 0.52,
        },
    ),
    "liquidity_freeze": CrisisScenario(
        scenario_id="liquidity_freeze",
        name_tr="Likidite Kuruması (Kara Kuğu)",
        description_tr="Zincirleme devre kesici/taban serisi, genişleyen alış-satış makası ve korelasyonun +1'e çöküşü.",
        severity="EXTREME",
        duration_days=10,
        equity_shock_pct=-28.0,
        fx_shock_pct=25.0,
        rate_shock_bps=600.0,
        correlation_shock=0.75,
        liquidity_haircut_pct=5.0,
        sector_multipliers={
            "bankacilik": 1.15,
            "gyo": 1.30,
            "teknoloji": 1.25,
            "havacilik": 1.10,
            "holding": 1.05,
            "otomotiv": 1.00,
            "demir": 1.08,
            "enerji": 1.05,
            "perakende": 0.82,
            "gida": 0.78,
            "savunma": 0.88,
        },
    ),
    "stagflation": CrisisScenario(
        scenario_id="stagflation",
        name_tr="Küresel Stagflasyon",
        description_tr="Yüksek enflasyon + düşük büyüme + yüksek reel faiz ortamında değerleme baskısı.",
        severity="MODERATE",
        duration_days=60,
        equity_shock_pct=-18.0,
        fx_shock_pct=20.0,
        rate_shock_bps=500.0,
        correlation_shock=0.25,
        liquidity_haircut_pct=1.2,
        sector_multipliers={
            "teknoloji": 1.30,
            "bankacilik": 1.20,
            "gyo": 1.22,
            "otomotiv": 1.12,
            "havacilik": 1.05,
            "holding": 0.96,
            "perakende": 0.72,
            "gida": 0.58,
            "savunma": 0.80,
            "enerji": 0.50,
            "madencilik": 0.48,
        },
    ),
}


def list_stress_scenarios() -> list[dict[str, Any]]:
    """Return all configured institutional crisis scenarios."""
    return [s.to_dict() for s in HISTORICAL_SCENARIOS.values()]


def _norm_sector_key(sector: str | None) -> str:
    raw = str(sector or "").lower()
    tr_map = str.maketrans("çğıöşü", "cgiosu")
    s = raw.translate(tr_map)
    for key in (
        "bankacilik",
        "havacilik",
        "otomotiv",
        "savunma",
        "demir",
        "holding",
        "enerji",
        "perakende",
        "gida",
        "telekom",
        "teknoloji",
        "gyo",
        "kimya",
        "saglik",
        "madencilik",
        "cam",
        "finans",
    ):
        if key in s:
            return key
    if "bank" in s:
        return "bankacilik"
    if "ucak" in s or "ulastir" in s or "airline" in s:
        return "havacilik"
    if "celik" in s or "metal" in s:
        return "demir"
    if "gayrimenkul" in s or "reit" in s:
        return "gyo"
    if "petro" in s or "rafineri" in s:
        return "enerji"
    if "gida" in s or "icecek" in s:
        return "gida"
    if "bilisim" in s or "yazilim" in s or "tech" in s:
        return "teknoloji"
    return "diger"


def _cornish_fisher_loss_mult(z: float, skew: float, excess_kurt: float) -> float:
    """Return positive left-tail loss multiplier adjusted for skewness & excess kurtosis."""
    z_l = -abs(z)
    s = float(np.clip(skew, -3.5, 3.5))
    k = float(np.clip(excess_kurt, -1.0, 20.0))
    z_cf = (
        z_l
        + (z_l * z_l - 1.0) * s / 6.0
        + (z_l * z_l * z_l - 3.0 * z_l) * k / 24.0
        - (2.0 * z_l * z_l * z_l - 5.0 * z_l) * (s * s) / 36.0
    )
    return max(abs(z) * 0.5, -z_cf)


def _ensure_psd_corr(corr: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    sym_c = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(sym_c)
    eigvals = np.maximum(eigvals, min_eig)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(psd), 1e-12))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd


def compute_var_es(
    returns: pd.Series | np.ndarray | list[float],
    method: str = "historical",
    horizon_days: int = 1,
    portfolio_value: float = 0.0,
) -> VarEsMetrics:
    """Compute 95% and 99% Value at Risk (VaR) & Expected Shortfall (CVaR)."""
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    h = max(1, int(horizon_days))
    method_norm = str(method or "historical").strip().lower()

    if arr.size < 5:
        return VarEsMetrics(
            method=method_norm,
            horizon_days=h,
            samples=int(arr.size),
            var_95_pct=0.0,
            var_99_pct=0.0,
            es_95_pct=0.0,
            es_99_pct=0.0,
        )

    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))
    if sigma <= 1e-12:
        return VarEsMetrics(
            method=method_norm,
            horizon_days=h,
            samples=int(arr.size),
            var_95_pct=0.0,
            var_99_pct=0.0,
            es_95_pct=0.0,
            es_99_pct=0.0,
        )

    centered = (arr - mu) / sigma
    skew = float(np.mean(centered ** 3))
    excess_kurt = float(np.mean(centered ** 4) - 3.0)
    sqrt_h = math.sqrt(h)

    if method_norm == "parametric_normal":
        var_95 = max(0.0, (-mu * h) + _Z_95 * sigma * sqrt_h)
        var_99 = max(var_95, (-mu * h) + _Z_99 * sigma * sqrt_h)
        es_95 = max(var_95, (-mu * h) + (_PHI_95 / 0.05) * sigma * sqrt_h)
        es_99 = max(var_99, es_95, (-mu * h) + (_PHI_99 / 0.01) * sigma * sqrt_h)
    elif method_norm == "cornish_fisher":
        cf95 = _cornish_fisher_loss_mult(_Z_95, skew, excess_kurt)
        cf99 = max(cf95, _cornish_fisher_loss_mult(_Z_99, skew, excess_kurt))
        es_scale_95 = (_PHI_95 / 0.05) / _Z_95
        es_scale_99 = (_PHI_99 / 0.01) / _Z_99
        var_95 = max(0.0, (-mu * h) + cf95 * sigma * sqrt_h)
        var_99 = max(var_95, (-mu * h) + cf99 * sigma * sqrt_h)
        es_95 = max(var_95, (-mu * h) + cf95 * es_scale_95 * sigma * sqrt_h)
        es_99 = max(var_99, es_95, (-mu * h) + cf99 * es_scale_99 * sigma * sqrt_h)
    else:
        method_norm = "historical"
        losses = -arr
        v95_1d = max(0.0, float(np.percentile(losses, 95)))
        v99_1d = max(v95_1d, float(np.percentile(losses, 99)))
        tail_95 = losses[losses >= v95_1d]
        tail_99 = losses[losses >= v99_1d]
        e95_1d = max(v95_1d, float(np.mean(tail_95)) if tail_95.size else v95_1d)
        e99_1d = max(v99_1d, e95_1d, float(np.mean(tail_99)) if tail_99.size else v99_1d)
        var_95 = v95_1d * sqrt_h
        var_99 = v99_1d * sqrt_h
        es_95 = e95_1d * sqrt_h
        es_99 = e99_1d * sqrt_h

    # Strict monotonicity safety net (ES >= VaR, 99% >= 95%)
    var_99 = max(var_95, var_99)
    es_95 = max(var_95, es_95)
    es_99 = max(var_99, es_95, es_99)

    pv = max(0.0, float(portfolio_value))
    return VarEsMetrics(
        method=method_norm,
        horizon_days=h,
        samples=int(arr.size),
        var_95_pct=round(var_95 * 100.0, 3),
        var_99_pct=round(var_99 * 100.0, 3),
        es_95_pct=round(es_95 * 100.0, 3),
        es_99_pct=round(es_99 * 100.0, 3),
        var_95_try=round(var_95 * pv, 2),
        var_99_try=round(var_99 * pv, 2),
        es_95_try=round(es_95 * pv, 2),
        es_99_try=round(es_99 * pv, 2),
        daily_vol_pct=round(sigma * 100.0, 3),
        annual_vol_pct=round(sigma * math.sqrt(252.0) * 100.0, 2),
        skewness=round(skew, 3),
        excess_kurtosis=round(excess_kurt, 3),
    )


def run_stress_monte_carlo(
    weights: np.ndarray | list[float],
    mean_returns: np.ndarray | list[float],
    cov_matrix: np.ndarray,
    portfolio_value: float = 250_000.0,
    simulations: int = 2000,
    horizon_days: int = 10,
    distribution: str = "student_t",
    df: float = 5.0,
    correlation_shock: float = 0.0,
    jump_prob: float = 0.02,
    jump_mean: float = -0.045,
    jump_std: float = 0.03,
    seed: int = 42,
) -> StressMonteCarloResult:
    """Run correlated Student-t or Normal jump-diffusion Monte Carlo stress simulation."""
    w = np.asarray(weights, dtype=float).ravel()
    n_assets = w.size
    pv = max(0.0, float(portfolio_value))
    dist = "student_t" if str(distribution or "student_t").lower().startswith("student") else "normal"
    h = max(1, int(horizon_days))
    n_sim = max(100, int(simulations))
    df_val = max(2.5, float(df))
    c_shock = float(np.clip(correlation_shock, 0.0, 0.99))
    j_prob = float(np.clip(jump_prob, 0.0, 0.5))

    if n_assets == 0 or pv <= 0:
        return StressMonteCarloResult(
            distribution=dist,
            simulations=n_sim,
            horizon_days=h,
            df=df_val,
            correlation_shock=c_shock,
            jump_prob=j_prob,
            portfolio_value=pv,
            var_95_pct=0.0,
            var_99_pct=0.0,
            es_95_pct=0.0,
            es_99_pct=0.0,
            var_95_try=0.0,
            var_99_try=0.0,
            es_95_try=0.0,
            es_99_try=0.0,
            median_return_pct=0.0,
            worst_loss_pct=0.0,
            prob_loss_10_pct=0.0,
            prob_loss_20_pct=0.0,
            loss_histogram=[],
        )

    mu = np.asarray(mean_returns, dtype=float).ravel()
    cov = np.asarray(cov_matrix, dtype=float)
    cov = 0.5 * (cov + cov.T)
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    inv_vols = 1.0 / vols
    corr = cov * np.outer(inv_vols, inv_vols)
    corr = np.clip(corr, -0.99, 0.99)
    np.fill_diagonal(corr, 1.0)

    if c_shock > 0.0 and n_assets > 1:
        ones = np.ones_like(corr)
        corr = (1.0 - c_shock) * corr + c_shock * ones
        np.fill_diagonal(corr, 1.0)
    corr = _ensure_psd_corr(corr)
    cov_shocked = corr * np.outer(vols, vols)
    chol = np.linalg.cholesky(cov_shocked + np.eye(n_assets) * 1e-10)

    rng = np.random.default_rng(seed)
    z_gauss = rng.standard_normal(size=(n_sim, h, n_assets))
    if dist == "student_t":
        chi2 = rng.chisquare(df_val, size=(n_sim, h, 1))
        scale = math.sqrt((df_val - 2.0) / df_val)
        innov = (z_gauss / np.sqrt(chi2 / df_val)) * scale
    else:
        innov = z_gauss

    daily_asset_rets = mu.reshape(1, 1, n_assets) + np.einsum("shj,ij->shi", innov, chol)
    port_daily_rets = np.einsum("shj,j->sh", daily_asset_rets, w)

    if j_prob > 0.0:
        jump_mask = rng.random(size=(n_sim, h)) < j_prob
        jump_shock = rng.normal(loc=jump_mean, scale=max(0.001, jump_std), size=(n_sim, h))
        port_daily_rets = port_daily_rets + (jump_mask * jump_shock)

    port_daily_rets = np.clip(port_daily_rets, -0.55, 0.55)
    cum_ret = np.prod(1.0 + port_daily_rets, axis=1) - 1.0
    losses = -cum_ret

    var_95 = max(0.0, float(np.percentile(losses, 95)))
    var_99 = max(var_95, float(np.percentile(losses, 99)))
    t95 = losses[losses >= var_95]
    t99 = losses[losses >= var_99]
    es_95 = max(var_95, float(np.mean(t95)) if t95.size else var_95)
    es_99 = max(var_99, es_95, float(np.mean(t99)) if t99.size else var_99)

    counts, edges = np.histogram(cum_ret * 100.0, bins=16)
    histogram = [
        {
            "bin_from_pct": round(float(edges[i]), 2),
            "bin_to_pct": round(float(edges[i + 1]), 2),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    return StressMonteCarloResult(
        distribution=dist,
        simulations=n_sim,
        horizon_days=h,
        df=df_val,
        correlation_shock=round(c_shock, 3),
        jump_prob=round(j_prob, 4),
        portfolio_value=round(pv, 2),
        var_95_pct=round(var_95 * 100.0, 3),
        var_99_pct=round(var_99 * 100.0, 3),
        es_95_pct=round(es_95 * 100.0, 3),
        es_99_pct=round(es_99 * 100.0, 3),
        var_95_try=round(var_95 * pv, 2),
        var_99_try=round(var_99 * pv, 2),
        es_95_try=round(es_95 * pv, 2),
        es_99_try=round(es_99 * pv, 2),
        median_return_pct=round(float(np.median(cum_ret) * 100.0), 2),
        worst_loss_pct=round(max(0.0, float(np.max(losses) * 100.0)), 2),
        prob_loss_10_pct=round(float(np.mean(losses >= 0.10) * 100.0), 2),
        prob_loss_20_pct=round(float(np.mean(losses >= 0.20) * 100.0), 2),
        loss_histogram=histogram,
    )


def compute_component_var(
    symbols: list[str],
    weights: np.ndarray | list[float],
    cov_matrix: np.ndarray,
    portfolio_value: float,
    z_score: float = _Z_95,
) -> list[dict[str, Any]]:
    """Euler decomposition of portfolio VaR into individual position risk contributions."""
    w = np.asarray(weights, dtype=float).ravel()
    n = len(symbols)
    if n == 0 or w.size != n or portfolio_value <= 0:
        return []
    cov = np.asarray(cov_matrix, dtype=float)
    port_var = float(w.T @ cov @ w)
    port_std = math.sqrt(max(port_var, 0.0))
    if port_std <= 1e-12:
        return []

    marginal = (cov @ w) / port_std
    comp_std = w * marginal
    total_var_try = z_score * port_std * portfolio_value

    rows: list[dict[str, Any]] = []
    for i, sym in enumerate(symbols):
        c_try = z_score * float(comp_std[i]) * portfolio_value
        c_pct = (float(comp_std[i]) / port_std) * 100.0
        rows.append(
            {
                "symbol": sym,
                "weight_pct": round(float(w[i]) * 100.0, 2),
                "component_var_try": round(c_try, 2),
                "contribution_pct": round(c_pct, 2),
                "total_var_try": round(total_var_try, 2),
            }
        )
    rows.sort(key=lambda r: r["component_var_try"], reverse=True)
    return rows


def _estimate_position_beta(
    sym: str,
    sector_key: str,
    ohlcv_map: dict[str, pd.DataFrame] | None,
    benchmark_df: pd.DataFrame | None,
    explicit_beta: float | None = None,
) -> float:
    if explicit_beta is not None and math.isfinite(float(explicit_beta)):
        return float(np.clip(float(explicit_beta), 0.2, 2.5))
    if ohlcv_map and benchmark_df is not None and not benchmark_df.empty and sym in ohlcv_map:
        df = ohlcv_map[sym]
        if df is not None and len(df) >= 25:
            s_ret = df["Close"].pct_change().tail(120)
            b_ret = benchmark_df["Close"].pct_change().tail(120)
            common = s_ret.index.intersection(b_ret.index)
            if len(common) >= 20:
                b_var = float(b_ret.loc[common].var())
                if b_var > 1e-10:
                    beta = float(s_ret.loc[common].cov(b_ret.loc[common]) / b_var)
                    if math.isfinite(beta):
                        return float(np.clip(beta, 0.25, 2.25))
    return _SECTOR_DEFAULT_BETA.get(sector_key, 1.0)


def _build_return_moments(
    symbols: list[str],
    weights: np.ndarray,
    ohlcv_map: dict[str, pd.DataFrame] | None,
    betas: list[float],
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Build aligned daily return mean vector, covariance matrix & portfolio series."""
    n = len(symbols)
    ret_series_map: dict[str, pd.Series] = {}
    if ohlcv_map:
        for sym in symbols:
            df = ohlcv_map.get(sym)
            if df is not None and len(df) >= 20 and "Close" in df.columns:
                s = df["Close"].pct_change().dropna().tail(252)
                if len(s) >= 15:
                    ret_series_map[sym] = s

    if len(ret_series_map) >= 1:
        ret_df = pd.DataFrame(ret_series_map).dropna(how="all").fillna(0.0)
        cols = []
        for idx, sym in enumerate(symbols):
            if sym in ret_df.columns:
                cols.append(ret_df[sym].to_numpy(dtype=float))
            else:
                synth_vol = 0.022 * betas[idx]
                cols.append(np.linspace(-synth_vol, synth_vol, len(ret_df)) * 0.5)
        mat = np.column_stack(cols)
        mu = np.mean(mat, axis=0)
        if mat.shape[0] >= 5:
            cov = np.cov(mat, rowvar=False)
            cov = np.atleast_2d(cov)
        else:
            vols = np.array([0.022 * b for b in betas], dtype=float)
            cov = np.diag(vols ** 2)
        port_rets = pd.Series(mat @ weights)
        return mu, cov, port_rets

    # Fallback realistic BIST covariance when no OHLCV history is passed
    mu = np.full(n, 0.0005, dtype=float)
    vols = np.array([0.022 * b for b in betas], dtype=float)
    corr = np.full((n, n), 0.42, dtype=float)
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(vols, vols)
    port_var = float(weights.T @ cov @ weights)
    rng = np.random.default_rng(7)
    port_rets = pd.Series(rng.normal(0.0005, math.sqrt(max(port_var, 1e-6)), size=120))
    return mu, cov, port_rets


def run_portfolio_stress_test(
    positions: list[dict[str, Any]],
    ohlcv_map: dict[str, pd.DataFrame] | None = None,
    benchmark_df: pd.DataFrame | None = None,
    cash: float = 0.0,
    viop_short_contracts: int = 0,
    viop_price: float = 10_500.0,
    viop_contract_size: int = 10,
    scenario_ids: list[str] | None = None,
    distribution: str = "student_t",
    df: float = 5.0,
    correlation_shock: float = 0.35,
    jump_prob: float = 0.02,
    simulations: int = 1500,
    horizon_days: int = 10,
    seed: int = 42,
) -> StressTestReport:
    """Run full institutional stress test across historical crises, VaR/ES & Student-t MC."""
    clean_pos: list[dict[str, Any]] = []
    for p in positions or []:
        sym = normalize_symbol(str(p.get("symbol") or ""))
        mv = float(p.get("market_value") or 0.0)
        if mv <= 0:
            mv = float(p.get("shares") or 0) * float(p.get("last_price") or 0.0)
        if not sym or mv <= 0:
            continue
        info_sec = p.get("sector") or get_stock_info(sym).sector
        sec_key = _norm_sector_key(info_sec)
        beta = _estimate_position_beta(sym, sec_key, ohlcv_map, benchmark_df, p.get("beta"))
        fx_sens = float(
            p["fx_sensitivity"]
            if p.get("fx_sensitivity") is not None
            else _SECTOR_FX_SENSITIVITY.get(sec_key, 0.0)
        )
        rate_sens = float(_SECTOR_RATE_SENSITIVITY.get(sec_key, 0.25))
        clean_pos.append(
            {
                "symbol": sym,
                "sector": str(info_sec),
                "sector_key": sec_key,
                "market_value": mv,
                "beta": beta,
                "fx_sensitivity": fx_sens,
                "rate_sensitivity": rate_sens,
            }
        )

    cash_val = max(0.0, float(cash))
    invested_val = sum(p["market_value"] for p in clean_pos)
    total_equity = invested_val + cash_val
    contracts = max(0, int(viop_short_contracts))
    v_px = max(0.0, float(viop_price))

    selected_ids = scenario_ids or list(HISTORICAL_SCENARIOS.keys())
    selected_scenarios = [HISTORICAL_SCENARIOS[sid] for sid in selected_ids if sid in HISTORICAL_SCENARIOS]
    if not selected_scenarios:
        selected_scenarios = list(HISTORICAL_SCENARIOS.values())

    if not clean_pos or total_equity <= 0:
        empty_mc = run_stress_monte_carlo([], [], np.zeros((0, 0)), portfolio_value=0.0, simulations=simulations, horizon_days=horizon_days, distribution=distribution, df=df, correlation_shock=correlation_shock, jump_prob=jump_prob, seed=seed)
        return StressTestReport(
            portfolio_value=round(total_equity, 2),
            invested_value=0.0,
            cash=round(cash_val, 2),
            viop_short_contracts=contracts,
            viop_price=round(v_px, 2),
            risk_rating="LOW",
            summary_tr="Portföyde açık hisse pozisyonu bulunmadığından stres kaybı sıfırdır.",
            scenarios=[],
            var_methods={},
            monte_carlo=empty_mc.to_dict(),
            fat_tail_comparison={"var_99_diff_pct": 0.0, "es_99_diff_pct": 0.0},
            component_var=[],
            empty_portfolio=True,
        )

    symbols = [p["symbol"] for p in clean_pos]
    w_invested = np.array([p["market_value"] / invested_val for p in clean_pos], dtype=float)
    betas = [p["beta"] for p in clean_pos]
    mu, cov, port_rets = _build_return_moments(symbols, w_invested, ohlcv_map, betas)

    # Scale return series by equity weight when cash buffer exists
    eq_ratio = invested_val / total_equity
    port_rets_total = port_rets * eq_ratio
    var_hist = compute_var_es(port_rets_total, method="historical", horizon_days=horizon_days, portfolio_value=total_equity)
    var_norm = compute_var_es(port_rets_total, method="parametric_normal", horizon_days=horizon_days, portfolio_value=total_equity)
    var_cf = compute_var_es(port_rets_total, method="cornish_fisher", horizon_days=horizon_days, portfolio_value=total_equity)

    mc_t = run_stress_monte_carlo(
        weights=w_invested,
        mean_returns=mu,
        cov_matrix=cov,
        portfolio_value=invested_val,
        simulations=simulations,
        horizon_days=horizon_days,
        distribution="student_t",
        df=df,
        correlation_shock=correlation_shock,
        jump_prob=jump_prob,
        seed=seed,
    )
    mc_n = run_stress_monte_carlo(
        weights=w_invested,
        mean_returns=mu,
        cov_matrix=cov,
        portfolio_value=invested_val,
        simulations=simulations,
        horizon_days=horizon_days,
        distribution="normal",
        df=df,
        correlation_shock=correlation_shock,
        jump_prob=jump_prob,
        seed=seed,
    )
    mc_active = mc_t if str(distribution or "student_t").lower().startswith("student") else mc_n

    comp_var = compute_component_var(symbols, w_invested, cov, portfolio_value=invested_val, z_score=_Z_95)

    scenario_results: list[dict[str, Any]] = []
    for sc in selected_scenarios:
        gross_pnl = 0.0
        impacts: list[dict[str, Any]] = []
        for p in clean_pos:
            sec_mult = sc.sector_multipliers.get(p["sector_key"], 1.0)
            eq_eff = (sc.equity_shock_pct / 100.0) * (0.45 * p["beta"] + 0.55 * sec_mult)
            fx_eff = (sc.fx_shock_pct / 100.0) * p["fx_sensitivity"] * 0.25
            rate_eff = -(sc.rate_shock_bps / 10_000.0) * p["rate_sensitivity"]
            liq_eff = -(sc.liquidity_haircut_pct / 100.0)
            shock_pct = float(np.clip((eq_eff + fx_eff + rate_eff + liq_eff) * 100.0, -90.0, 25.0))
            pnl = p["market_value"] * shock_pct / 100.0
            gross_pnl += pnl
            impacts.append(
                {
                    "symbol": p["symbol"],
                    "sector": p["sector"],
                    "beta": round(p["beta"], 2),
                    "shock_pct": round(shock_pct, 2),
                    "pnl_try": round(pnl, 2),
                }
            )

        gross_loss = max(0.0, -gross_pnl)
        gross_loss_pct = (gross_loss / total_equity) * 100.0
        hedge_notional = contracts * v_px * viop_contract_size
        hedge_pnl = -hedge_notional * (sc.equity_shock_pct / 100.0) * 0.96 if (contracts > 0 and v_px > 0) else 0.0
        net_pnl = gross_pnl + hedge_pnl
        net_loss = max(0.0, -net_pnl)
        net_loss_pct = (net_loss / total_equity) * 100.0
        hedge_eff = min(100.0, max(0.0, (gross_loss - net_loss) / gross_loss * 100.0)) if gross_loss > 0 else 0.0

        scenario_results.append(
            ScenarioStressResult(
                scenario_id=sc.scenario_id,
                name_tr=sc.name_tr,
                description_tr=sc.description_tr,
                severity=sc.severity,
                duration_days=sc.duration_days,
                equity_shock_pct=sc.equity_shock_pct,
                fx_shock_pct=sc.fx_shock_pct,
                rate_shock_bps=sc.rate_shock_bps,
                liquidity_haircut_pct=sc.liquidity_haircut_pct,
                correlation_shock=sc.correlation_shock,
                gross_pnl_try=round(gross_pnl, 2),
                gross_loss_try=round(gross_loss, 2),
                gross_loss_pct=round(gross_loss_pct, 2),
                viop_hedge_pnl_try=round(hedge_pnl, 2),
                net_pnl_try=round(net_pnl, 2),
                net_loss_try=round(net_loss, 2),
                net_loss_pct=round(net_loss_pct, 2),
                hedge_effectiveness_pct=round(hedge_eff, 1),
                position_impacts=sorted(impacts, key=lambda x: x["pnl_try"]),
            ).to_dict()
        )

    worst_sc = max(scenario_results, key=lambda s: s["net_loss_pct"])
    worst_net_pct = float(worst_sc["net_loss_pct"])
    if worst_net_pct >= 35.0 or mc_active.es_99_pct >= 28.0:
        rating = "EXTREME"
    elif worst_net_pct >= 22.0 or mc_active.es_99_pct >= 18.0:
        rating = "HIGH"
    elif worst_net_pct >= 12.0 or mc_active.es_99_pct >= 10.0:
        rating = "MODERATE"
    else:
        rating = "LOW"

    fat_tail_cmp = {
        "student_t_var_99_pct": mc_t.var_99_pct,
        "normal_var_99_pct": mc_n.var_99_pct,
        "var_99_diff_pct": round(mc_t.var_99_pct - mc_n.var_99_pct, 3),
        "student_t_es_99_pct": mc_t.es_99_pct,
        "normal_es_99_pct": mc_n.es_99_pct,
        "es_99_diff_pct": round(mc_t.es_99_pct - mc_n.es_99_pct, 3),
    }

    summary_tr = (
        f"Risk Derecesi: {rating} · En ağır senaryo '{worst_sc['name_tr']}' net kaybı "
        f"-%{worst_net_pct:.1f} (₺{worst_sc['net_loss_try']:,.0f}) · "
        f"{horizon_days}G VaR95 -%{mc_active.var_95_pct:.1f} / ES99 -%{mc_active.es_99_pct:.1f}."
    )
    return StressTestReport(
        portfolio_value=round(total_equity, 2),
        invested_value=round(invested_val, 2),
        cash=round(cash_val, 2),
        viop_short_contracts=contracts,
        viop_price=round(v_px, 2),
        risk_rating=rating,
        summary_tr=summary_tr,
        scenarios=scenario_results,
        var_methods={
            "historical": var_hist.to_dict(),
            "parametric_normal": var_norm.to_dict(),
            "cornish_fisher": var_cf.to_dict(),
            "monte_carlo": {
                "var_95_pct": mc_active.var_95_pct,
                "var_99_pct": mc_active.var_99_pct,
                "es_95_pct": mc_active.es_95_pct,
                "es_99_pct": mc_active.es_99_pct,
            },
        },
        monte_carlo=mc_active.to_dict(),
        fat_tail_comparison=fat_tail_cmp,
        component_var=comp_var,
        empty_portfolio=False,
    )
