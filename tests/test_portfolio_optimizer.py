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


def test_config_and_schedule_matrix_diagnostics() -> None:
    cfg_opt = PortfolioOptimizationConfig(
        default_method="INVALID",
        cov_method="INVALID",
        ewma_span=45,
        ewma_blend=0.6,
        min_weight=0.02,
        max_weight=0.35,
        turnover_limit=0.30,
    )
    assert cfg_opt.normalized_method() == "hrp"
    assert cfg_opt.normalized_cov_method() == "ledoit_wolf_ewma"
    cfg_dict = cfg_opt.to_dict()
    assert cfg_dict["ewma_span"] == 45
    assert cfg_dict["default_method"] == "hrp"
    assert "min_cvar" in cfg_dict["supported_methods"]

    rets = _make_synthetic_returns(n_days=220, seed=77)
    eq_sched = compute_rebalance_weight_schedule(
        rets,
        method="equal",
        cov_method="ledoit_wolf_ewma",
        ewma_span=40,
        ewma_blend=0.4,
    )
    assert eq_sched["cov_method"] == "ledoit_wolf_ewma"
    assert eq_sched["ewma_span"] == 40
    assert eq_sched["matrix_diagnostics"]["is_psd"] is True
    assert eq_sched["matrix_diagnostics"]["condition_number"] >= 1.0

    for m in ("hrp", "black_litterman", "min_cvar", "risk_parity"):
        sched = compute_rebalance_weight_schedule(
            rets,
            method=m,
            rebalance_freq_days=20,
            cov_method="ledoit_wolf_ewma",
            ewma_span=40,
            ewma_blend=0.4,
            min_weight=0.05,
            max_weight=0.45,
            max_sector_weight=0.60,
            turnover_limit=0.30,
            target_cash_pct=0.05,
            bl_tau=0.04,
            risk_free_rate_pct=40.0,
            warmup=60,
        )
        assert sched["method"] == m
        assert sched["rebalance_count"] >= 1
        assert sched["target_cash_pct"] == 5.0
        diag = sched["matrix_diagnostics"]
        assert diag["is_psd"] is True
        assert diag["ewma_span"] == 40
        assert diag["condition_number"] >= 1.0
        assert math.isclose(sum(sched["latest_weights_pct"].values()), 95.0, abs_tol=1.0)
        assert "is_psd" in sched["rebalance_history"][-1]

    ohlcv_map = {sym: _make_ohlcv_from_returns(rets[sym], base_price=100.0 + i * 15) for i, sym in enumerate(rets.columns)}
    bench_df = _make_ohlcv_from_returns(rets.mean(axis=1), base_price=9500.0)
    bt_bl = run_portfolio_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=bench_df,
        allocation_method="black_litterman",
        cov_method="ledoit_wolf_ewma",
        rebalance_freq_days=25,
        turnover_limit=0.35,
    )
    assert bt_bl.allocation_method == "black_litterman"
    assert bt_bl.portfolio_optimization["matrix_diagnostics"]["is_psd"] is True
    assert bt_bl.portfolio_optimization["matrix_diagnostics"]["health"] in (
        "WELL_CONDITIONED",
        "MODERATE",
        "ILL_CONDITIONED",
    )
    assert bt_bl.portfolio_optimization["matrix_diagnostics"]["n_assets"] == len(rets.columns)


def test_equal_weight_schedule_true_risk_contributions() -> None:
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2024-01-02", periods=120)
    rets = pd.DataFrame(
        {
            "LOW_VOL": rng.normal(0.0003, 0.004, size=120),
            "HIGH_VOL": rng.normal(0.0003, 0.035, size=120),
        },
        index=dates,
    )
    sched = compute_rebalance_weight_schedule(
        rets,
        sector_map={"LOW_VOL": "Savunma", "HIGH_VOL": "Ulaştırma"},
        method="equal",
        cov_method="ledoit_wolf_ewma",
    )
    assert sched["method_label_tr"] == "Eşit Ağırlık (1/N)"
    assert math.isclose(sched["latest_weights_pct"]["LOW_VOL"], 50.0, abs_tol=0.1)
    assert math.isclose(sched["latest_weights_pct"]["HIGH_VOL"], 50.0, abs_tol=0.1)
    rc = sched["latest_risk_contributions_pct"]
    assert math.isclose(sum(rc.values()), 100.0, abs_tol=0.5)
    assert rc["HIGH_VOL"] > rc["LOW_VOL"] + 40.0
    assert math.isclose(sum(sched["latest_sector_weights_pct"].values()), 100.0, abs_tol=0.5)


def test_config_min_max_weight_consistency_clamp() -> None:
    cfg_bad = PortfolioOptimizationConfig(min_weight=0.40, max_weight=0.20)
    d = cfg_bad.to_dict()
    assert float(d["min_weight"]) <= float(d["max_weight"])
    assert math.isclose(float(d["max_weight"]), 0.20, abs_tol=1e-6)
    assert math.isclose(float(d["min_weight"]), 0.20, abs_tol=1e-6)


def test_web_ui_convex_optimizer_contract_and_dom_ids() -> None:
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    app_js = (root / "bist_bot" / "web" / "app.js").read_text(encoding="utf-8")
    for marker in (
        "ensureConvexOptimizerPanel",
        "renderConvexOptimization",
        "loadConvexOptimization",
        "initConvexOptimizer",
        "/api/portfolio/optimize",
        "black_litterman",
        "min_cvar",
        "risk_parity",
        "ledoit_wolf_ewma",
    ):
        assert marker in app_js
    id_refs = set(re.findall(r'\$\(["\"]#([a-zA-Z0-9_-]+)["\"]\)', app_js))
    assert "convex-optimizer-panel" not in id_refs
    assert "view-backtest" not in id_refs


def test_api_portfolio_optimize_and_backtest_routes_contract() -> None:
    from bist_bot.api.app import PortfolioBacktestRequest, PortfolioOptimizeRequest

    opt_fields = set(PortfolioOptimizeRequest.model_fields.keys())
    assert {
        "method",
        "cov_method",
        "ewma_span",
        "min_weight",
        "max_weight",
        "max_sector_weight",
        "turnover_limit",
        "cvar_alpha",
        "risk_aversion",
        "target_cash_pct",
        "views",
    }.issubset(opt_fields)
    bt_fields = set(PortfolioBacktestRequest.model_fields.keys())
    assert {
        "allocation_method",
        "rebalance_freq_days",
        "turnover_limit",
        "cvar_alpha",
        "risk_aversion",
        "cov_method",
    }.issubset(bt_fields)
    req = PortfolioOptimizeRequest(method="black_litterman", cov_method="ledoit_wolf_ewma", demo=True)
    assert req.method == "black_litterman"


def test_covariance_estimate_diagnostics_health_classification() -> None:
    from bist_bot.risk.optimizer import CovarianceEstimate

    rets = _make_synthetic_returns(n_days=180, seed=9)
    est = estimate_psd_covariance(rets, method="ledoit_wolf_ewma", ewma_span=40)
    diag = est.diagnostics()
    assert "matrix" not in diag
    assert diag["n_assets"] == len(rets.columns)
    assert diag["is_psd"] is True
    assert diag["health"] in ("WELL_CONDITIONED", "MODERATE", "ILL_CONDITIONED")
    assert diag["annualization_factor"] == 252
    assert isinstance(diag["health_label_tr"], str) and diag["health_label_tr"]

    bad = CovarianceEstimate(
        symbols=["A", "B"],
        matrix=np.eye(2),
        method="sample",
        shrinkage_intensity=0.0,
        ewma_span=20,
        annualization_factor=252,
        min_eigenvalue=-0.05,
        max_eigenvalue=1.0,
        condition_number=20.0,
        is_psd=False,
        observations=30,
    )
    bad_diag = bad.diagnostics()
    assert bad_diag["health"] == "NON_PSD"
    assert bad_diag["is_psd"] is False

    ill = CovarianceEstimate(
        symbols=["A", "B"],
        matrix=np.eye(2),
        method="sample",
        shrinkage_intensity=0.0,
        ewma_span=20,
        annualization_factor=252,
        min_eigenvalue=0.001,
        max_eigenvalue=1.0,
        condition_number=500.0,
        is_psd=True,
        observations=30,
    )
    assert ill.diagnostics()["health"] == "ILL_CONDITIONED"


def test_alpha_engine_bl_views_uncertainty_and_diagnostics() -> None:
    rets = _make_synthetic_returns(n_days=150, seed=21)
    picks = [
        {
            "symbol": "ASELS",
            "sector": "Savunma",
            "price": 80.0,
            "alpha_score": 90.0,
            "expected_value_pct": 5.2,
            "win_probability_pct": 74.0,
            "mtf_aligned": True,
            "setup_type": "SECTOR_LEADER",
            "trade_plan": {"stop_loss": 75.5},
            "sentiment_analysis": {"sentiment_score": 40.0, "divergence_type": "BULLISH_DIVERGENCE"},
        },
        {
            "symbol": "THYAO",
            "sector": "Ulaştırma",
            "price": 300.0,
            "alpha_score": 68.0,
            "expected_value_pct": 2.0,
            "win_probability_pct": 56.0,
            "mtf_aligned": False,
            "setup_type": "DIP_REVERSAL",
            "trade_plan": {"stop_loss": 270.0},
            "sentiment_analysis": {"sentiment_score": -20.0, "divergence_type": "BEARISH_EUPHORIA"},
        },
        {
            "symbol": "BIMAS",
            "sector": "Perakende",
            "price": 500.0,
            "alpha_score": 78.0,
            "expected_value_pct": 3.1,
            "win_probability_pct": 65.0,
            "mtf_aligned": True,
            "setup_type": "VCP_SQUEEZE",
            "trade_plan": {"stop_loss": 478.0},
        },
    ]
    engine = AlphaEngine(MagicMock(), MagicMock(), MagicMock(), MagicMock())
    views = engine.build_black_litterman_views(picks)
    assert len(views) == 3
    by_sym = {v["symbol"]: v for v in views}
    assert by_sym["ASELS"]["expected_return_pct"] > by_sym["BIMAS"]["expected_return_pct"] > by_sym["THYAO"]["expected_return_pct"]
    assert by_sym["ASELS"]["confidence"] > by_sym["THYAO"]["confidence"]
    assert by_sym["THYAO"]["omega_uncertainty"] > by_sym["ASELS"]["omega_uncertainty"]
    assert "öfori belirsizlik indirimi" in by_sym["THYAO"]["rationale_tr"]

    alpha_data = {"picks": [dict(p) for p in picks]}
    out = engine.optimize_picks_allocation(
        alpha_data,
        returns=rets,
        method="black_litterman",
        equity_try=400_000.0,
        max_weight=0.55,
        max_sector_weight=0.60,
    )
    assert out["matrix_diagnostics"]["is_psd"] is True
    assert out["matrix_diagnostics"]["health"] in ("WELL_CONDITIONED", "MODERATE", "ILL_CONDITIONED")
    assert len(out["alpha_council_views"]) == 3
    assert len(alpha_data["black_litterman_views"]) == 3
    assert alpha_data["recommended_allocation"]["matrix_diagnostics"]["n_assets"] == 3
    assert all("bl_view_return_pct" in p and "bl_view_confidence" in p and "bl_uncertainty" in p for p in alpha_data["picks"])
    assert math.isclose(sum(out["weights"].values()), 1.0, abs_tol=1e-4)


def test_paper_portfolio_risk_budget_allocation_and_apply(tmp_path) -> None:
    from bist_bot.paper.portfolio import PaperPortfolio

    pp = PaperPortfolio(db_path=tmp_path / "paper_rb.db")
    assert pp.compute_risk_budget_allocation(method="hrp")["status"] == "empty_portfolio"

    rets = _make_synthetic_returns(n_days=140, seed=42)
    ohlcv_map = {sym: _make_ohlcv_from_returns(rets[sym], base_price=100.0) for sym in rets.columns}

    pp.buy("THYAO", shares=120, price=100.0, stop_loss=92.0, tp1=116.0, tp2=130.0)
    pp.buy("BIMAS", shares=40, price=100.0, stop_loss=93.0, tp1=115.0, tp2=128.0)
    pp.buy("ASELS", shares=80, price=100.0, stop_loss=91.0, tp1=118.0, tp2=132.0)
    pp.buy("AKBNK", shares=100, price=100.0, stop_loss=90.0, tp1=118.0, tp2=135.0)

    assert pp.compute_risk_budget_allocation(ohlcv_map={}, method="hrp")["status"] == "insufficient_data"

    alpha_picks = [
        {"symbol": "ASELS", "alpha_score": 88.0, "expected_value_pct": 4.5, "win_probability_pct": 70.0},
        {"symbol": "BIMAS", "alpha_score": 74.0, "expected_value_pct": 3.0, "win_probability_pct": 63.0},
        {"symbol": "THYAO", "alpha_score": 55.0, "expected_value_pct": 1.0, "win_probability_pct": 52.0},
    ]
    plan = pp.compute_risk_budget_allocation(
        ohlcv_map=ohlcv_map,
        alpha_picks=alpha_picks,
        method="black_litterman",
        cov_method="ledoit_wolf_ewma",
        ewma_span=40,
        max_weight=0.45,
        max_sector_pct=60.0,
        turnover_limit=0.45,
        min_trade_try=250.0,
    )
    assert plan["status"] == "ok"
    assert plan["matrix_diagnostics"]["is_psd"] is True
    assert plan["matrix_diagnostics"]["health"] in ("WELL_CONDITIONED", "MODERATE", "ILL_CONDITIONED")
    assert plan["estimated_total_cost_try"] >= 0.0
    assert len(plan["orders"]) == 4
    assert json.dumps(plan)

    before_summary = pp.get_summary()
    dry_res = pp.apply_rebalance_plan(plan, dry_run=True)
    assert dry_res["dry_run"] is True
    assert dry_res["executed"] == []
    assert pp.get_summary()["cash"] == before_summary["cash"]

    if plan["active_order_count"] > 0:
        live_res = pp.apply_rebalance_plan(plan, dry_run=False)
        assert live_res["dry_run"] is False
        assert len(live_res["executed"]) >= 1


def test_paper_portfolio_convex_rebalance_plan(tmp_path) -> None:
    from bist_bot.paper.portfolio import PaperPortfolio

    pp = PaperPortfolio(db_path=tmp_path / "paper_opt.db")
    # Empty portfolio returns structured fallback cleanly
    empty_plan = pp.optimize_rebalance_plan(method="hrp")
    assert empty_plan["status"] == "empty_portfolio"
    assert empty_plan["orders"] == []

    rets = _make_synthetic_returns(n_days=140, seed=31)
    ohlcv_map = {sym: _make_ohlcv_from_returns(rets[sym], base_price=100.0) for sym in rets.columns}

    pp.buy("THYAO", shares=100, price=100.0, stop_loss=92.0, tp1=116.0, tp2=130.0)
    pp.buy("BIMAS", shares=80, price=100.0, stop_loss=93.0, tp1=115.0, tp2=128.0)
    pp.buy("ASELS", shares=120, price=100.0, stop_loss=91.0, tp1=118.0, tp2=132.0)
    pp.buy("AKBNK", shares=100, price=100.0, stop_loss=90.0, tp1=118.0, tp2=135.0)

    # Missing OHLCV data returns graceful diagnostic
    no_data = pp.optimize_rebalance_plan(method="hrp", ohlcv_map={})
    assert no_data["status"] == "insufficient_data"

    plan_bl = pp.optimize_rebalance_plan(
        ohlcv_map=ohlcv_map,
        method="black_litterman",
        signal_scores={"THYAO": 75.0, "BIMAS": 30.0, "ASELS": 85.0, "AKBNK": -10.0},
        cov_method="ledoit_wolf_ewma",
        ewma_span=40,
        max_weight=0.45,
        max_sector_pct=60.0,
        turnover_limit=0.40,
    )
    assert plan_bl["status"] == "ok"
    assert plan_bl["method"] == "black_litterman"
    assert plan_bl["matrix_diagnostics"]["is_psd"] is True
    assert len(plan_bl["orders"]) == 4
    assert all(o["action"] in ("BUY", "SELL", "HOLD") for o in plan_bl["orders"])
    assert json.dumps(plan_bl)

    # Backward compatible analyze_rebalance_needs + optional convex attachment
    base_need = pp.analyze_rebalance_needs(ohlcv_map=ohlcv_map)
    assert "convex_optimization" not in base_need
    opt_need = pp.analyze_rebalance_needs(
        ohlcv_map=ohlcv_map,
        allocation_method="min_cvar",
        cvar_alpha=0.95,
    )
    assert opt_need["convex_optimization"]["method"] == "min_cvar"
    assert opt_need["convex_optimization"]["matrix_diagnostics"]["is_psd"] is True


def test_alpha_telegram_format_includes_convex_weights() -> None:
    from bist_bot.alpha_engine import format_alpha_telegram_html

    sample_alpha = {
        "regime": {"label_tr": "Risk-On"},
        "ai_council_note": "Test notu",
        "recommended_allocation": {
            "method_label_tr": "Hiyerarşik Risk Paritesi (HRP)",
            "portfolio_vol_annual_pct": 18.4,
            "cvar_95_daily_pct": 2.15,
        },
        "picks": [
            {
                "symbol": "THYAO",
                "price": 300.0,
                "change_pct": 2.1,
                "alpha_score": 86.0,
                "setup_label_tr": "⚡ Sıkışma Kırılımı (VCP)",
                "win_probability_pct": 68.0,
                "expected_value_pct": 3.8,
                "rr_ratio": 2.4,
                "mtf_aligned": True,
                "recommended_weight_pct": 34.5,
                "risk_contribution_pct": 25.0,
                "recommended_allocation_try": 103500.0,
                "trade_plan": {"stop_loss": 282.0, "take_profit_1": 336.0, "tp1_gain_pct": 12.0, "take_profit_2": 360.0},
            }
        ],
    }
    html = format_alpha_telegram_html(sample_alpha)
    assert "Portföy Ağırlığı" in html
    assert "%34.5" in html
    assert "Risk Katkısı: %25.0" in html
    assert "Hiyerarşik Risk Paritesi (HRP)" in html


def test_portfolio_backtest_request_convex_schema() -> None:
    from bist_bot.api.app import PortfolioBacktestRequest

    req = PortfolioBacktestRequest(
        allocation_method="min_cvar",
        rebalance_freq_days=15,
        turnover_limit=0.30,
        cvar_alpha=0.97,
        risk_aversion=3.0,
        cov_method="ledoit_wolf_ewma",
    )
    assert req.allocation_method == "min_cvar"
    assert req.rebalance_freq_days == 15
    assert req.cvar_alpha == 0.97
    assert req.cov_method == "ledoit_wolf_ewma"
    with pytest.raises(Exception):
        PortfolioBacktestRequest(allocation_method="invalid_solver")
