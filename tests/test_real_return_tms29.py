"""Unit & integration tests for EPIC-21 real return, BIST tax/BSMV cost engine & TMS 29 layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_bot.analytics.real_return import (
    BISTCostSchedule,
    compute_real_return_metrics,
    compute_tms29_multiplier,
    compute_tms29_normalization,
    compute_transaction_costs,
    compute_turnover_from_trades,
    enrich_screener_items_tms29,
    fisher_deflate_rate,
)
from bist_bot.backtest.engine import run_backtest
from bist_bot.backtest.portfolio_engine import run_portfolio_backtest
from bist_bot.data.fundamentals import FundamentalProfile, compute_tms29_profile, detect_inflation_value_trap


def _make_synthetic_ohlcv(n: int = 160, start_px: float = 100.0, drift: float = 0.002, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    rets = drift + rng.normal(0.0, 0.015, size=n)
    closes = start_px * np.cumprod(1.0 + rets)
    opens = closes * (1.0 + rng.normal(0.0, 0.004, size=n))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, 0.008, size=n)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, 0.008, size=n)))
    vols = rng.integers(500_000, 3_000_000, size=n).astype(float)
    return pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols}, index=idx)


def test_zero_trades_produce_zero_phantom_costs() -> None:
    eq = [{"date": "2024-01-02", "equity": 100_000.0}, {"date": "2025-01-02", "equity": 100_000.0}]
    rr = compute_real_return_metrics(equity_curve=eq, initial_capital=100_000.0, years=1.0, trades=[])
    assert rr.costs["turnover_try"] == 0.0
    assert rr.costs["brokerage_commission_try"] == 0.0
    assert rr.costs["exchange_fee_try"] == 0.0
    assert rr.costs["bsmv_try"] == 0.0
    assert rr.costs["dividend_withholding_try"] == 0.0
    assert rr.costs["total_tax_and_bsmv_try"] == 0.0
    assert rr.costs["total_cost_try"] == 0.0


def test_transaction_cost_breakdown_and_total_tax_and_bsmv() -> None:
    sched = BISTCostSchedule(
        brokerage_commission_rate=0.0004,
        exchange_fee_rate=0.000025,
        bsmv_rate_on_commission=0.05,
        dividend_withholding_rate=0.10,
    )
    costs = compute_transaction_costs(
        turnover_try=1_000_000.0,
        trade_count=4,
        initial_capital=250_000.0,
        dividend_gross_try=10_000.0,
        cost_schedule=sched,
    )
    assert costs.brokerage_commission_try == 400.0
    assert costs.exchange_fee_try == 25.0
    assert costs.bsmv_try == 20.0
    assert costs.dividend_withholding_try == 1000.0
    assert costs.total_tax_and_bsmv_try == round(25.0 + 20.0 + 1000.0, 2)
    assert costs.total_cost_try == round(400.0 + 1045.0, 2)


def test_turnover_from_trades_exact() -> None:
    trades = [
        {"shares": 100, "entry_price": 50.0, "exit_price": 60.0},
        {"shares": 150, "entry_price": 50.0, "exit_price": 70.0},
    ]
    assert compute_turnover_from_trades(trades) == (100 * 110.0) + (150 * 120.0)


def test_fisher_equation_positive_and_negative_cagr() -> None:
    assert fisher_deflate_rate(100.0, 45.0) == 37.93
    assert fisher_deflate_rate(45.0, 45.0) == 0.0
    neg = fisher_deflate_rate(-20.0, 45.0)
    assert neg == -44.83
    assert neg < -20.0
    assert fisher_deflate_rate(30.0, 45.0) == -10.34


def test_missing_fx_cpi_gold_never_fabricated() -> None:
    eq = [
        {"date": "2024-01-02", "equity": 100_000.0},
        {"date": "2024-07-02", "equity": 115_000.0},
        {"date": "2025-01-02", "equity": 130_000.0},
    ]
    rr = compute_real_return_metrics(equity_curve=eq, initial_capital=100_000.0, years=1.0, trades=[])
    assert rr.usd_available is False
    assert rr.usdtry_start is None
    assert rr.usdtry_end is None
    assert rr.usd_net_return_pct is None
    assert rr.cpi_available is False
    assert rr.annual_cpi_pct is None
    assert rr.tms29_multiplier is None
    assert rr.tms29_adjusted_cagr_pct is None
    assert rr.gold_available is False
    assert rr.gold_return_pct is None
    assert rr.gold_real_return_pct is None


def test_real_return_with_explicit_fx_cpi_gold() -> None:
    eq = [
        {"date": "2024-01-02", "equity": 100_000.0},
        {"date": "2024-07-02", "equity": 120_000.0},
        {"date": "2025-01-02", "equity": 145_000.0},
    ]
    rr = compute_real_return_metrics(
        equity_curve=eq,
        initial_capital=100_000.0,
        years=1.0,
        usdtry_series=[30.0, 33.0, 36.25],
        annual_cpi_pct=45.0,
        gold_return_pct=50.0,
        trades=[{"shares": 100, "entry_price": 100.0, "exit_price": 120.0}],
        commission_already_deducted=True,
    )
    assert rr.usd_available is True
    assert rr.usdtry_start == 30.0
    assert rr.usdtry_end == 36.25
    assert rr.usd_net_return_pct is not None and rr.usd_net_return_pct > 15.0
    assert rr.cpi_available is True
    assert rr.tms29_multiplier == 1.45
    assert rr.tms29_adjusted_cagr_pct == fisher_deflate_rate(rr.try_net_cagr_pct, 45.0)
    assert rr.gold_available is True
    assert rr.gold_return_pct == 50.0
    assert rr.gold_real_return_pct is not None and rr.gold_real_return_pct < 0.0


def test_tms29_normalization_consistency() -> None:
    missing = compute_tms29_normalization(symbol="THYAO", roe_pct=30.0, annual_inflation_pct=None)
    assert missing.data_status == "inflation_missing"
    assert missing.tms29_multiplier is None
    assert missing.real_roe_pct is None

    asset_heavy = compute_tms29_normalization(
        symbol="ASELS",
        pe_ratio=10.0,
        pb_ratio=2.0,
        roe_pct=30.0,
        revenue_growth_pct=35.0,
        earnings_growth_pct=20.0,
        annual_inflation_pct=45.0,
        period_years=2.0,
        monetary_assets_ratio=0.6,
        non_monetary_assets_ratio=0.4,
        monetary_liabilities_ratio=0.2,
    )
    assert asset_heavy.data_status == "computed"
    assert asset_heavy.tms29_multiplier == compute_tms29_multiplier(45.0, 2.0)
    assert asset_heavy.real_roe_pct == -10.34
    assert asset_heavy.real_revenue_growth_pct == -6.9
    assert asset_heavy.monetary_gain_loss_pct is not None and asset_heavy.monetary_gain_loss_pct < 0.0
    assert asset_heavy.inflation_illusion is True

    debt_funded = compute_tms29_normalization(
        symbol="BORC",
        roe_pct=50.0,
        annual_inflation_pct=45.0,
        period_years=1.0,
        monetary_assets_ratio=0.2,
        non_monetary_assets_ratio=0.8,
        monetary_liabilities_ratio=0.6,
    )
    assert debt_funded.monetary_gain_loss_pct is not None and debt_funded.monetary_gain_loss_pct > 0.0


def test_backtest_engine_real_return_integration() -> None:
    stock = _make_synthetic_ohlcv(180, start_px=50.0, drift=0.003, seed=7)
    bench = _make_synthetic_ohlcv(180, start_px=9000.0, drift=0.001, seed=11)

    bt_no_macro = run_backtest(symbol="THYAO", df=stock, benchmark_df=bench, initial_capital=200_000.0)
    assert bt_no_macro.usd_net_return_pct is None
    assert bt_no_macro.cpi_real_return_pct is None
    assert bt_no_macro.tms29_multiplier is None
    assert bt_no_macro.tms29_adjusted_cagr_pct is None
    assert bt_no_macro.gold_real_return_pct is None
    assert bt_no_macro.total_tax_and_bsmv_try == round(
        bt_no_macro.exchange_fee_try + bt_no_macro.bsmv_try + bt_no_macro.dividend_withholding_try, 2
    )

    fx_df = pd.DataFrame(
        {"Close": np.linspace(30.0, 36.0, len(stock))},
        index=stock.index,
    )
    bt_macro = run_backtest(
        symbol="THYAO",
        df=stock,
        benchmark_df=bench,
        initial_capital=200_000.0,
        usdtry_df=fx_df,
        annual_cpi_pct=40.0,
        dividend_yield_pct=2.0,
    )
    assert bt_macro.usd_net_return_pct is not None
    assert bt_macro.cpi_real_return_pct is not None
    assert bt_macro.tms29_adjusted_cagr_pct == fisher_deflate_rate(bt_macro.try_net_cagr_pct, 40.0)
    assert bt_macro.dividend_withholding_try > 0.0
    assert bt_macro.total_tax_and_bsmv_try == round(
        bt_macro.exchange_fee_try + bt_macro.bsmv_try + bt_macro.dividend_withholding_try, 2
    )


def test_portfolio_backtest_real_return_integration() -> None:
    bench = _make_synthetic_ohlcv(150, start_px=9500.0, drift=0.001, seed=19)
    ohlcv_map = {
        "THYAO": _make_synthetic_ohlcv(150, start_px=280.0, drift=0.0025, seed=21),
        "ASELS": _make_synthetic_ohlcv(150, start_px=65.0, drift=0.002, seed=22),
    }
    pf_no_macro = run_portfolio_backtest(ohlcv_map=ohlcv_map, benchmark_df=bench, initial_capital=250_000.0)
    assert pf_no_macro.usd_net_return_pct is None
    assert pf_no_macro.cpi_real_return_pct is None
    assert pf_no_macro.total_tax_and_bsmv_try == round(
        pf_no_macro.exchange_fee_try + pf_no_macro.bsmv_try + pf_no_macro.dividend_withholding_try, 2
    )

    fx_df = pd.DataFrame({"Close": np.linspace(31.0, 35.5, len(bench))}, index=bench.index)
    pf_macro = run_portfolio_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=bench,
        initial_capital=250_000.0,
        usdtry_df=fx_df,
        annual_cpi_pct=42.0,
    )
    assert pf_macro.usd_net_return_pct is not None
    assert pf_macro.tms29_adjusted_cagr_pct == fisher_deflate_rate(pf_macro.try_net_cagr_pct, 42.0)


def test_fundamentals_and_screener_tms29_helpers() -> None:
    prof = FundamentalProfile(
        symbol="EREGL",
        pe_ratio=9.0,
        pb_ratio=1.2,
        roe_pct=20.0,
        revenue_growth_pct=25.0,
        earnings_growth_pct=15.0,
        debt_to_equity=40.0,
    )
    tms_none = compute_tms29_profile(prof, annual_inflation_pct=None)
    assert tms_none["data_status"] == "inflation_missing"
    tms_inf = compute_tms29_profile(prof, annual_inflation_pct=45.0)
    assert tms_inf["data_status"] == "computed"
    assert tms_inf["inflation_illusion"] is True

    vt = detect_inflation_value_trap(prof, annual_inflation_pct=45.0)
    assert isinstance(vt, dict)

    items_no_fx = [{"symbol": "THYAO", "perf_1y_pct": 30.0}]
    enrich_screener_items_tms29(items_no_fx, usdtry_1y_change_pct=None, annual_cpi_pct=None)
    assert items_no_fx[0]["usd_real_return_1y_pct"] is None
    assert items_no_fx[0]["inflation_illusion_flag"] is False

    items_fx = [{"symbol": "THYAO", "perf_1y_pct": 30.0}]
    enrich_screener_items_tms29(items_fx, usdtry_1y_change_pct=45.0, annual_cpi_pct=None)
    assert items_fx[0]["usd_real_return_1y_pct"] == -10.34
    assert items_fx[0]["inflation_illusion_flag"] is True
