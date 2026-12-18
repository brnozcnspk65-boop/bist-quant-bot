"""Unit and API integration tests for Almgren-Chriss market impact and VWAP/TWAP execution."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bist_bot.api.app import create_app
from bist_bot.backtest.engine import run_backtest
from bist_bot.backtest.market_impact import (
    build_bist_u_shape_profile,
    estimate_bist_spread_bps,
    get_bist_tick_size,
    round_to_bist_tick,
    simulate_order_execution,
)
from bist_bot.backtest.portfolio_engine import run_portfolio_backtest
from bist_bot.brokers import OrderRequest, PaperBrokerAdapter
from bist_bot.config import BotConfig
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.paper.portfolio import PaperPortfolio


def test_bist_intraday_u_shape_profile_and_tick_rounding():
    profile = build_bist_u_shape_profile(8)
    assert len(profile) == 8
    assert sum(profile) == pytest.approx(1.0, abs=1e-9)
    # Opening and closing buckets carry significantly more volume than midday
    assert profile[0] > profile[3]
    assert profile[-1] > profile[4]
    assert profile[0] == pytest.approx(profile[-1], abs=1e-9)

    assert get_bist_tick_size(12.5) == 0.01
    assert get_bist_tick_size(35.13) == 0.02
    assert get_bist_tick_size(75.0) == 0.05
    assert get_bist_tick_size(150.0) == 0.10
    assert get_bist_tick_size(310.0) == 0.25
    assert get_bist_tick_size(750.0) == 0.50
    assert get_bist_tick_size(1500.0) == 1.00
    assert get_bist_tick_size(3000.0) == 2.50

    assert round_to_bist_tick(35.13) == 35.14
    assert round_to_bist_tick(15.236) == 15.24
    assert round_to_bist_tick(75.025) == 75.05
    assert round_to_bist_tick(125.05) == 125.10
    assert round_to_bist_tick(310.125) == 310.25


def test_spread_model_and_almgren_chriss_monotonicity():
    liq_spread = estimate_bist_spread_bps(price=300.0, adv_shares=5_000_000, daily_volatility=0.02)
    illiq_spread = estimate_bist_spread_bps(price=15.0, adv_shares=100_000, daily_volatility=0.04)
    assert illiq_spread > liq_spread

    small = simulate_order_execution("THYAO", "BUY", 5_000, 300.0, adv_shares=2_000_000, daily_volatility=0.025, algo_mode="VWAP")
    large = simulate_order_execution("THYAO", "BUY", 200_000, 300.0, adv_shares=2_000_000, daily_volatility=0.025, algo_mode="VWAP")
    assert large.temporary_impact_bps > small.temporary_impact_bps
    assert large.permanent_impact_bps > small.permanent_impact_bps
    assert large.total_slippage_bps > small.total_slippage_bps
    assert large.avg_execution_price > small.avg_execution_price

    # Square-root scaling: 4x larger order -> ~2x impact
    x4 = simulate_order_execution("THYAO", "BUY", 20_000, 300.0, adv_shares=2_000_000, daily_volatility=0.025, algo_mode="VWAP")
    assert (x4.temporary_impact_bps / small.temporary_impact_bps) == pytest.approx(2.0, rel=0.02)


def test_vwap_beats_twap_and_instant_for_large_orders():
    inst = simulate_order_execution("ASELS", "BUY", 150_000, 80.0, adv_shares=1_500_000, daily_volatility=0.03, algo_mode="INSTANT")
    twap = simulate_order_execution("ASELS", "BUY", 150_000, 80.0, adv_shares=1_500_000, daily_volatility=0.03, algo_mode="TWAP", num_slices=8)
    vwap = simulate_order_execution("ASELS", "BUY", 150_000, 80.0, adv_shares=1_500_000, daily_volatility=0.03, algo_mode="VWAP", num_slices=8)

    assert vwap.temporary_impact_bps < twap.temporary_impact_bps < inst.temporary_impact_bps
    assert vwap.total_slippage_bps < twap.total_slippage_bps < inst.total_slippage_bps
    assert vwap.savings_vs_instant_try > twap.savings_vs_instant_try > 0
    assert sum(s["shares"] for s in vwap.slices) == 150_000
    assert sum(s["shares"] for s in twap.slices) == 150_000

    sell_vwap = simulate_order_execution("ASELS", "SELL", 150_000, 80.0, adv_shares=1_500_000, daily_volatility=0.03, algo_mode="VWAP", num_slices=8)
    assert sell_vwap.avg_execution_price < 80.0


def test_backtest_and_portfolio_engine_market_impact_integration():
    prov = DemoMarketDataProvider()
    bench = prov.get_benchmark(timeframe="1d").df
    df = prov.get_ohlcv("THYAO", timeframe="1d").df

    bt_base = run_backtest("THYAO", df, benchmark_df=bench, use_market_impact=False)
    bt_vwap = run_backtest("THYAO", df, benchmark_df=bench, use_market_impact=True, algo_mode="VWAP", num_slices=8)
    assert bt_base.algo_mode == "INSTANT"
    assert bt_vwap.algo_mode == "VWAP"
    assert bt_vwap.avg_slippage_bps >= 0.0
    assert bt_vwap.total_impact_cost_try >= 0.0

    raw = prov.get_many_ohlcv(["THYAO", "ASELS", "TUPRS", "GARAN"], timeframe="1d")
    df_map = {k: v.df for k, v in raw.items()}
    pbt = run_portfolio_backtest(
        df_map,
        bench,
        universe_name="impact4",
        initial_capital=250_000.0,
        max_positions=3,
        use_market_impact=True,
        algo_mode="TWAP",
        num_slices=6,
    )
    assert pbt.bars_tested > 0


def test_paper_broker_and_portfolio_vwap_execution(tmp_path: Path):
    pf = PaperPortfolio(db_path=tmp_path / "impact_pf.db")
    broker = PaperBrokerAdapter(portfolio=pf)

    buy_req = OrderRequest(
        symbol="THYAO",
        side="BUY",
        shares=100,
        price=300.0,
        stop_loss=280.0,
        tp1=330.0,
        tp2=360.0,
        execution_algo="VWAP",
        num_slices=8,
        adv_shares=50_000,
        daily_volatility=0.03,
    )
    receipt = broker.place_order(buy_req)
    assert receipt.accepted is True
    assert receipt.execution_algo == "VWAP"
    assert receipt.num_slices == 8
    assert receipt.slippage_bps > 0
    assert receipt.executed_price > 300.0

    sell_req = OrderRequest(
        symbol="THYAO",
        side="SELL",
        shares=100,
        price=310.0,
        execution_algo="TWAP",
        num_slices=6,
        adv_shares=50_000,
        daily_volatility=0.03,
    )
    sell_receipt = broker.place_order(sell_req)
    assert sell_receipt.accepted is True
    assert sell_receipt.execution_algo == "TWAP"
    assert sell_receipt.executed_price < 310.0


def test_api_execution_simulate_impact_endpoint(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "api_imp.db", cache_db_path=tmp_path / "api_imp_c.db")
    client = TestClient(create_app(config=cfg))

    resp = client.post(
        "/api/execution/simulate-impact",
        json={
            "symbol": "THYAO",
            "side": "BUY",
            "shares": 50000,
            "reference_price": 300.0,
            "adv_shares": 1000000,
            "daily_volatility": 0.03,
            "algo_mode": "VWAP",
            "num_slices": 8,
            "demo": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "THYAO"
    assert data["algo_mode"] == "VWAP"
    assert len(data["slices"]) == 8
    assert data["algo_comparison_bps"]["VWAP"] < data["algo_comparison_bps"]["INSTANT"]
