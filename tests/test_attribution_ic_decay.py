"""Unit tests for Brinson-Fachler attribution and 5-Factor Rank IC Decay."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from bist_bot.analytics.attribution import (
    FIVE_FACTOR_NAMES,
    compute_brinson_fachler,
    compute_multi_period_brinson_fachler,
    compute_spearman_rank_ic,
    compute_time_series_factor_ic_decay,
    fit_ic_decay_half_life,
)
from bist_bot.api.app import create_app
from bist_bot.backtest.portfolio_engine import run_portfolio_backtest
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.ml.cross_sectional_ranker import compute_five_factor_exposures


def test_brinson_single_period_identity_and_effects() -> None:
    res = compute_brinson_fachler(
        portfolio_weights={"Bankacılık": 0.50, "Havacılık": 0.30, "Teknoloji": 0.20},
        portfolio_returns={"Bankacılık": 0.10, "Havacılık": 0.08, "Teknoloji": -0.02},
        benchmark_weights={"Bankacılık": 0.30, "Havacılık": 0.30, "Teknoloji": 0.40},
        benchmark_returns={"Bankacılık": 0.06, "Havacılık": 0.04, "Teknoloji": 0.01},
        benchmark_name="XU100",
    )
    total_sum = (
        res["allocation_effect_pct"]
        + res["selection_effect_pct"]
        + res["interaction_effect_pct"]
    )
    assert abs(total_sum - res["total_excess_return_pct"]) < 1e-5
    assert abs(res["reconciliation_error_pct"]) < 1e-7
    assert abs(res["allocation_effect_pct"]) > 0.1
    assert abs(res["selection_effect_pct"]) > 0.1
    assert abs(res["interaction_effect_pct"]) > 0.05


def test_brinson_multi_period_carino_identity() -> None:
    periods = [
        {
            "portfolio_weights": {"Bankacılık": 0.60, "Enerji": 0.40},
            "portfolio_returns": {"Bankacılık": 0.025, "Enerji": -0.010},
            "benchmark_weights": {"Bankacılık": 0.40, "Enerji": 0.60},
            "benchmark_returns": {"Bankacılık": 0.015, "Enerji": 0.005},
        },
        {
            "portfolio_weights": {"Bankacılık": 0.45, "Enerji": 0.35, "Nakit / PPF": 0.20},
            "portfolio_returns": {"Bankacılık": -0.012, "Enerji": 0.030, "Nakit / PPF": 0.0014},
            "benchmark_weights": {"Bankacılık": 0.40, "Enerji": 0.60},
            "benchmark_returns": {"Bankacılık": -0.015, "Enerji": 0.022},
        },
        {
            "portfolio_weights": {"Bankacılık": 0.50, "Enerji": 0.50},
            "portfolio_returns": {"Bankacılık": 0.018, "Enerji": 0.009},
            "benchmark_weights": {"Bankacılık": 0.45, "Enerji": 0.55},
            "benchmark_returns": {"Bankacılık": 0.010, "Enerji": 0.012},
        },
    ]
    res = compute_multi_period_brinson_fachler(periods, benchmark_name="XU030")
    total_sum = (
        res["allocation_effect_pct"]
        + res["selection_effect_pct"]
        + res["interaction_effect_pct"]
    )
    assert abs(total_sum - res["total_excess_return_pct"]) < 1e-5
    assert abs(res["reconciliation_error_pct"]) < 1e-7
    assert res["periods_count"] == 3


def test_spearman_rank_ic_and_half_life_recovery() -> None:
    assert abs((compute_spearman_rank_ic([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) or 0.0) - 1.0) < 1e-9
    assert abs((compute_spearman_rank_ic([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) or 0.0) + 1.0) < 1e-9
    assert compute_spearman_rank_ic([1, 2], [3, 4]) is None

    true_half_life = 15.0
    lam = math.log(2.0) / true_half_life
    horizons = [1, 5, 10, 20, 60]
    ics = [0.20 * math.exp(-lam * h) for h in horizons]
    fit = fit_ic_decay_half_life(horizons, ics)
    assert fit["half_life_days"] is not None
    assert abs(fit["half_life_days"] - true_half_life) < 0.1
    assert fit["r_squared"] > 0.999
    assert fit["dominant_sign"] == "positive"


def test_time_series_ic_no_lookahead_and_no_fabricated_horizons() -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-01", periods=50)
    ohlcv_map: dict[str, pd.DataFrame] = {}
    for i in range(10):
        drift = 0.0005 * (i - 4.5)
        rets = drift + rng.normal(0, 0.015, size=len(dates))
        close = 100.0 * np.cumprod(1.0 + rets)
        ohlcv_map[f"SYM{i}"] = pd.DataFrame(
            {
                "Open": close * 0.998,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": rng.uniform(5e5, 2e6, size=len(dates)),
            },
            index=dates,
        )

    res = compute_time_series_factor_ic_decay(
        ohlcv_map=ohlcv_map,
        horizons=(1, 5, 10, 20, 60),
        step=3,
        min_cross_section=5,
    )
    assert tuple(res["factors"].keys()) == FIVE_FACTOR_NAMES
    mom = res["factors"]["momentum"]["horizons"]
    assert mom["1"]["available"] is True
    assert mom["1"]["n_snapshots"] >= 5
    assert mom["60"]["available"] is False
    assert mom["60"]["ic_mean"] is None
    assert mom["60"]["ic_ir"] is None

    val = res["factors"]["value"]["horizons"]
    assert val["1"]["available"] is False
    assert res["factors"]["quality"]["horizons"]["1"]["available"] is False
    assert res["size_source"] == "adv_turnover_proxy"


def test_time_series_ic_ir_uses_time_series_snapshots_and_5_factors() -> None:
    dates = pd.bdate_range("2023-01-02", periods=160)
    rng = np.random.default_rng(7)
    ohlcv_map: dict[str, pd.DataFrame] = {}
    fundamentals_panel: dict[str, dict[str, dict[str, float]]] = {}
    for idx, dt in enumerate(dates):
        ds = str(dt)[:10]
        fundamentals_panel[ds] = {}
        for i in range(12):
            fundamentals_panel[ds][f"ST{i}"] = {
                "pe_ratio": 4.0 + i * 2.0,
                "pb_ratio": 0.8 + i * 0.3,
                "roe_pct": 45.0 - i * 3.0,
                "piotroski_score": float(max(1, 9 - (i // 2))),
                "fund_score": 90.0 - i * 5.0,
                "market_cap_try": float((i + 1) * 1e10),
            }

    for i in range(12):
        drift = 0.0022 - 0.0003 * i
        rets = drift + rng.normal(0, 0.01, size=len(dates))
        close = 50.0 * np.cumprod(1.0 + rets)
        ohlcv_map[f"ST{i}"] = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.005,
                "Low": close * 0.995,
                "Close": close,
                "Volume": rng.uniform(1e6, 3e6, size=len(dates)),
            },
            index=dates,
        )

    res = compute_time_series_factor_ic_decay(
        ohlcv_map=ohlcv_map,
        fundamentals_panel=fundamentals_panel,
        horizons=(1, 5, 10, 20, 60),
        step=5,
        min_cross_section=5,
    )
    assert res["fundamental_bias_warning"] == "point_in_time_panel"
    assert res["size_source"] == "market_cap"
    for f in FIVE_FACTOR_NAMES:
        h5 = res["factors"][f]["horizons"]["5"]
        assert h5["available"] is True
        assert h5["n_snapshots"] >= 10
        assert h5["ic_std"] is not None and h5["ic_std"] > 0.0
        expected_ir = h5["ic_mean"] / h5["ic_std"]
        assert abs(h5["ic_ir"] - expected_ir) < 0.01


def test_compute_five_factor_exposures_distinct() -> None:
    items = [
        {"symbol": "AAA", "perf_1m_pct": 12.0, "perf_3m_pct": 25.0, "pe_ratio": 5.0, "pb_ratio": 1.0, "roe_pct": 40.0, "piotroski_score": 8, "fund_score": 85, "market_cap_try": 5e10, "atr_pct": 2.1},
        {"symbol": "BBB", "perf_1m_pct": 2.0, "perf_3m_pct": 6.0, "pe_ratio": 12.0, "pb_ratio": 2.5, "roe_pct": 22.0, "piotroski_score": 6, "fund_score": 62, "market_cap_try": 2e10, "atr_pct": 3.0},
        {"symbol": "CCC", "perf_1m_pct": -5.0, "perf_3m_pct": -10.0, "pe_ratio": 28.0, "pb_ratio": 5.0, "roe_pct": 8.0, "piotroski_score": 3, "fund_score": 35, "market_cap_try": 5e9, "atr_pct": 4.8},
    ]
    exp = compute_five_factor_exposures(items)
    assert tuple(exp["factors"]) == FIVE_FACTOR_NAMES
    for f in FIVE_FACTOR_NAMES:
        assert exp["coverage"][f]["count"] == 3
    z_a = exp["exposures"][0]["zscores"]
    z_c = exp["exposures"][2]["zscores"]
    assert z_a["value"] > z_c["value"]
    assert z_a["quality"] > z_c["quality"]
    assert z_a["size"] > z_c["size"]
    assert z_a["volatility"] < z_c["volatility"]


def test_portfolio_engine_brinson_integration_demo() -> None:
    prov = DemoMarketDataProvider()
    syms = ["THYAO", "AKBNK", "GARAN", "TUPRS", "ASELS", "EREGL", "BIMAS", "KCHOL"]
    raw = prov.get_many_ohlcv(syms, timeframe="1d", period="1y")
    ohlcv_map = {k: v.df for k, v in raw.items() if not v.df.empty}
    bench = prov.get_benchmark(timeframe="1d", period="1y")
    bt = run_portfolio_backtest(ohlcv_map=ohlcv_map, benchmark_df=bench.df, universe_name="test8")
    b = bt.brinson_attribution
    assert b["periods_count"] > 10
    total_sum = b["allocation_effect_pct"] + b["selection_effect_pct"] + b["interaction_effect_pct"]
    assert abs(total_sum - b["total_excess_return_pct"]) < 1e-4
    assert abs(b["reconciliation_error_pct"]) < 1e-6
    assert abs(b["allocation_effect_pct"]) > 0.0


def test_api_brinson_and_factor_ic_decay_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    r_br = client.get("/api/analytics/brinson-attribution?universe=bist30&period=1y&demo=true")
    assert r_br.status_code == 200
    br_body = r_br.json()
    b = br_body["brinson"]
    assert abs(
        (b["allocation_effect_pct"] + b["selection_effect_pct"] + b["interaction_effect_pct"])
        - b["total_excess_return_pct"]
    ) < 1e-4

    r_ic = client.get("/api/ml/factor-ic-decay?universe=bist30&period=1y&step=10&demo=true")
    assert r_ic.status_code == 200
    ic_body = r_ic.json()
    assert ic_body["methodology"] == "time_series_spearman_rank_ic_no_lookahead"
    assert tuple(ic_body["factors"].keys()) == FIVE_FACTOR_NAMES
    assert ic_body["horizons"] == [1, 5, 10, 20, 60]
