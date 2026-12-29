"""Unit & integration tests for EPIC-23 Convex Portfolio Optimization Engine."""

from __future__ import annotations

import json
import math
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from bist_bot.alpha_engine import AlphaEngine
from bist_bot.backtest.portfolio_engine import (
    compute_rebalance_weight_schedule,
    run_portfolio_backtest,
)
from bist_bot.config import DEFAULT_CONFIG, PortfolioOptimizationConfig
from bist_bot.risk import (
    OptimizationConstraints,
    build_views_from_alpha_picks,
    compare_optimization_methods,
    compute_black_litterman_posterior,
    compute_risk_contributions,
    estimate_psd_covariance,
    ewma_covariance,
    ledoit_wolf_shrinkage,
    optimize_portfolio,
    project_to_psd,
    solve_hrp,
)


def _make_synthetic_returns(n_days: int = 260, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    common = rng.normal(0.0005, 0.012, size=n_days)
    data = {
        "THYAO": 0.9 * common + rng.normal(0.0004, 0.014, size=n_days),
        "PGSUS": 0.9 * common + rng.normal(0.0002, 0.015, size=n_days),
        "AKBNK": 0.6 * common + rng.normal(0.0003, 0.018, size=n_days),
        "BIMAS": 0.25 * common + rng.normal(0.0005, 0.008, size=n_days),
        "ASELS": 0.45 * common + rng.normal(0.0006, 0.016, size=n_days),
    }
    return pd.DataFrame(data, index=dates)


def _make_ohlcv_from_returns(rets: pd.Series, base_price: float = 100.0) -> pd.DataFrame:
    close = base_price * (1.0 + rets).cumprod()
    open_p = close.shift(1).fillna(base_price)
    high = np.maximum(open_p, close) * 1.01
    low = np.minimum(open_p, close) * 0.99
    vol = pd.Series(np.full(len(rets), 2_000_000.0), index=rets.index)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=rets.index,
    )


def test_psd_guarantee_all_covariance_methods() -> None:
    rets = _make_synthetic_returns()
    # Add an exact duplicate column to force rank deficiency / singularity
    rets["DUP"] = rets["THYAO"]
    for method in ("sample", "ewma", "ledoit_wolf", "ledoit_wolf_ewma"):
        est = estimate_psd_covariance(rets, method=method, ewma_span=40)
        assert est.is_psd is True
        eigs = np.linalg.eigvalsh(est.matrix)
        assert float(np.min(eigs)) > 0.0
        assert np.allclose(est.matrix, est.matrix.T, atol=1e-10)
        assert est.min_eigenvalue > 0.0
        if method in ("ledoit_wolf", "ledoit_wolf_ewma"):
            assert 0.0 <= est.shrinkage_intensity <= 1.0


def test_project_to_psd_fixes_negative_eigenvalue() -> None:
    bad = np.array([[1.0, 1.5], [1.5, 1.0]])
    assert float(np.min(np.linalg.eigvalsh(bad))) < 0.0
    fixed = project_to_psd(bad, min_eig=1e-6)
    assert float(np.min(np.linalg.eigvalsh(fixed))) >= 1e-6 - 1e-10
    assert np.allclose(fixed, fixed.T)


def test_ledoit_wolf_and_ewma_direct_short_history() -> None:
    rng = np.random.default_rng(7)
    short_X = rng.normal(0.0, 0.02, size=(6, 10))  # T < N
    lw_cov, delta = ledoit_wolf_shrinkage(short_X)
    assert 0.0 <= delta <= 1.0
    assert float(np.min(np.linalg.eigvalsh(lw_cov))) > 0.0

    ew_cov = ewma_covariance(short_X, span=10)
    assert float(np.min(np.linalg.eigvalsh(ew_cov))) > 0.0


def test_hrp_weights_sum_and_diversification() -> None:
    rets = _make_synthetic_returns()
    res = optimize_portfolio(rets, method="hrp", constraints=OptimizationConstraints(max_weight=1.0, max_sector_weight=1.0))
    assert math.isclose(sum(res.weights.values()), 1.0, abs_tol=1e-4)
    assert all(w >= 0.0 for w in res.weights.values())
    # Low-volatility weakly correlated BIMAS should get strictly more weight than high-vol THYAO/PGSUS
    assert res.weights["BIMAS"] > res.weights["THYAO"]
    assert res.weights["BIMAS"] > res.weights["PGSUS"]
    assert res.diversification_ratio >= 1.0

    # Direct solve_hrp duplicate stability check
    cov = estimate_psd_covariance(rets).matrix
    raw_w = solve_hrp(cov)
    assert math.isclose(float(raw_w.sum()), 1.0, abs_tol=1e-6)


def test_black_litterman_views_and_confidence() -> None:
    rets = _make_synthetic_returns()
    syms = list(rets.columns)
    cov = estimate_psd_covariance(rets).matrix
    pi, mu_no_view, _, views_empty = compute_black_litterman_posterior(cov, syms, views=[])
    assert views_empty == []
    assert np.allclose(pi, mu_no_view, atol=1e-10)

    low_conf = [{"symbol": "ASELS", "expected_return_pct": 40.0, "confidence": 0.25}]
    high_conf = [{"symbol": "ASELS", "expected_return_pct": 40.0, "confidence": 0.90}]
    _, mu_low, _, _ = compute_black_litterman_posterior(cov, syms, views=low_conf)
    _, mu_high, _, _ = compute_black_litterman_posterior(cov, syms, views=high_conf)
    idx = syms.index("ASELS")
    assert mu_high[idx] > mu_low[idx] > pi[idx]

    res_bl = optimize_portfolio(
        rets,
        method="black_litterman",
        views=high_conf,
        constraints=OptimizationConstraints(max_weight=0.50, max_sector_weight=1.0),
    )
    assert math.isclose(sum(res_bl.weights.values()), 1.0, abs_tol=1e-4)
    assert "ASELS" in res_bl.posterior_returns_pct
    assert res_bl.weights["ASELS"] >= res_bl.weights["AKBNK"]


def test_min_cvar_reduces_tail_risk_vs_equal_weight() -> None:
    rng = np.random.default_rng(99)
    n = 300
    dates = pd.bdate_range("2024-01-01", periods=n)
    safe = rng.normal(0.0004, 0.005, size=n)
    risky = rng.normal(0.0002, 0.025, size=n)
    # Inject severe fat-tail crash days into risky assets
    crash_idx = [20, 75, 130, 190, 240]
    risky[crash_idx] = -0.14
    rets = pd.DataFrame(
        {
            "SAFE1": safe,
            "SAFE2": safe * 0.6 + rng.normal(0.0003, 0.005, size=n),
            "RISK1": risky,
            "RISK2": risky + rng.normal(0.0, 0.005, size=n),
        },
        index=dates,
    )
    c = OptimizationConstraints(max_weight=0.50, max_sector_weight=1.0)
    eq_res = optimize_portfolio(rets, method="equal", constraints=c)
    cvar_res = optimize_portfolio(rets, method="min_cvar", constraints=c, cvar_alpha=0.95)
    assert math.isclose(sum(cvar_res.weights.values()), 1.0, abs_tol=1e-4)
    assert cvar_res.cvar_95_daily_pct < eq_res.cvar_95_daily_pct
    assert (cvar_res.weights["SAFE1"] + cvar_res.weights["SAFE2"]) > (
        cvar_res.weights["RISK1"] + cvar_res.weights["RISK2"]
    )


def test_risk_parity_equalizes_risk_contributions() -> None:
    rets = _make_synthetic_returns()
    c = OptimizationConstraints(max_weight=1.0, max_sector_weight=1.0)
    res = optimize_portfolio(rets, method="risk_parity", constraints=c)
    assert math.isclose(sum(res.weights.values()), 1.0, abs_tol=1e-4)
    shares = list(res.risk_contributions_pct.values())
    assert max(shares) - min(shares) < 2.5
    assert res.weights["BIMAS"] > res.weights["AKBNK"]

    cov = estimate_psd_covariance(rets).matrix
    w_arr = np.array([res.weights[s] for s in res.symbols])
    _, _, _, rc_share = compute_risk_contributions(w_arr, cov)
    assert math.isclose(float(rc_share.sum()), 1.0, abs_tol=1e-6)


def test_constraints_sector_box_turnover_cash_and_json_serializable() -> None:
    rets = _make_synthetic_returns()
    sector_map = {
        "THYAO": "Ulaştırma",
        "PGSUS": "Ulaştırma",
        "AKBNK": "Banka",
        "BIMAS": "Perakende",
        "ASELS": "Savunma",
    }
    prev = {"THYAO": 0.40, "PGSUS": 0.20, "AKBNK": 0.20, "BIMAS": 0.10, "ASELS": 0.10}
    c = OptimizationConstraints(
        min_weight=0.05,
        max_weight=0.35,
        max_sector_weight=0.40,
        turnover_limit=0.25,
        sector_map=sector_map,
        prev_weights=prev,
        target_cash_pct=0.10,
    )
    res = optimize_portfolio(rets, method="hrp", constraints=c)
    assert math.isclose(sum(res.weights.values()), 0.90, abs_tol=1e-3)
    assert math.isclose(res.cash_weight_pct, 10.0, abs_tol=1e-2)
    assert all(0.05 - 1e-3 <= w <= 0.35 + 1e-3 for w in res.weights.values())
    assert res.weights["THYAO"] + res.weights["PGSUS"] <= 0.40 + 1e-3
    assert res.turnover_one_way_pct <= 25.0 + 0.5
    assert res.constraints_satisfied is True

    encoded = json.dumps(res.to_dict())
    assert "portfolio_vol_annual_pct" in encoded


def test_compare_methods_and_single_asset_and_config() -> None:
    assert isinstance(DEFAULT_CONFIG.optimization, PortfolioOptimizationConfig)
    assert DEFAULT_CONFIG.optimization.default_method in ("hrp", "black_litterman", "min_cvar", "risk_parity", "equal")

    rets = _make_synthetic_returns()
    comp = compare_optimization_methods(rets, methods=["equal", "hrp", "risk_parity", "min_cvar", "black_litterman"])
    assert set(comp["methods"].keys()) == {"equal", "hrp", "risk_parity", "min_cvar", "black_litterman"}
    assert comp["best_min_cvar"] in comp["methods"]
    assert comp["best_min_vol"] in comp["methods"]

    one = rets[["THYAO"]]
    res_one = optimize_portfolio(one, method="hrp")
    assert math.isclose(res_one.weights["THYAO"], 1.0, abs_tol=1e-5)


def test_portfolio_backtest_integration_dynamic_methods() -> None:
    rets = _make_synthetic_returns(n_days=220, seed=55)
    ohlcv_map = {sym: _make_ohlcv_from_returns(rets[sym], base_price=100.0 + i * 20) for i, sym in enumerate(rets.columns)}
    bench_ret = rets.mean(axis=1)
    bench_df = _make_ohlcv_from_returns(bench_ret, base_price=9000.0)

    sched = compute_rebalance_weight_schedule(rets, method="hrp", rebalance_freq_days=20, warmup=60)
    assert sched["method"] == "hrp"
    assert sched["rebalance_count"] >= 1
    assert math.isclose(sum(sched["latest_weights_pct"].values()), 100.0, abs_tol=0.5)

    bt_default = run_portfolio_backtest(ohlcv_map=ohlcv_map, benchmark_df=bench_df)
    assert bt_default.allocation_method == "equal"

    bt_hrp = run_portfolio_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=bench_df,
        allocation_method="hrp",
        rebalance_freq_days=20,
    )
    assert bt_hrp.allocation_method == "hrp"
    assert bt_hrp.portfolio_optimization["method"] == "hrp"
    assert bt_hrp.portfolio_optimization["rebalance_count"] >= 1


def test_alpha_engine_allocation_and_views_integration() -> None:
    rets = _make_synthetic_returns(n_days=120, seed=11)
    picks = [
        {
            "symbol": "THYAO",
            "sector": "Ulaştırma",
            "price": 300.0,
            "alpha_score": 84.0,
            "expected_value_pct": 4.2,
            "win_probability_pct": 68.0,
            "mtf_aligned": True,
            "setup_type": "VCP_SQUEEZE",
            "trade_plan": {"stop_loss": 282.0},
        },
        {
            "symbol": "BIMAS",
            "sector": "Perakende",
            "price": 500.0,
            "alpha_score": 72.0,
            "expected_value_pct": 2.8,
            "win_probability_pct": 61.0,
            "mtf_aligned": False,
            "setup_type": "TREND_PULLBACK",
            "trade_plan": {"stop_loss": 478.0},
        },
        {
            "symbol": "ASELS",
            "sector": "Savunma",
            "price": 80.0,
            "alpha_score": 91.0,
            "expected_value_pct": 5.5,
            "win_probability_pct": 74.0,
            "mtf_aligned": True,
            "setup_type": "SECTOR_LEADER",
            "trade_plan": {"stop_loss": 74.0},
        },
    ]
    views = build_views_from_alpha_picks(picks)
    assert len(views) == 3
    assert views[2]["expected_return_pct"] > views[1]["expected_return_pct"]

    engine = AlphaEngine(MagicMock(), MagicMock(), MagicMock(), MagicMock())
    alpha_data = {"picks": [dict(p) for p in picks]}
    out = engine.optimize_picks_allocation(
        alpha_data,
        returns=rets,
        method="black_litterman",
        equity_try=300_000.0,
        max_weight=0.55,
        max_sector_weight=0.60,
    )
    assert math.isclose(sum(out["weights"].values()), 1.0, abs_tol=1e-4)
    assert "recommended_allocation" in alpha_data
    total_pct = sum(p["recommended_weight_pct"] for p in alpha_data["picks"])
    assert math.isclose(total_pct, 100.0, abs_tol=0.5)
    assert all("risk_contribution_pct" in p and "recommended_allocation_try" in p for p in alpha_data["picks"])

    # Fallback without historical OHLCV / returns
    alpha_fallback = {"picks": [dict(p) for p in picks]}
    out_fb = engine.optimize_picks_allocation(alpha_fallback, method="hrp")
    assert math.isclose(sum(out_fb["weights"].values()), 1.0, abs_tol=1e-4)
