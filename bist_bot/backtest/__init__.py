"""Backtest engine exports (single-stock, multi-stock portfolio, and walk-forward)."""

from .engine import BacktestResult, BacktestTrade, run_backtest
from .market_impact import (
    ExecutionReport,
    ExecutionSlice,
    ImpactParams,
    build_bist_u_shape_profile,
    estimate_bist_spread_bps,
    estimate_execution_slippage_bps,
    get_bist_tick_size,
    round_to_bist_tick,
    simulate_order_execution,
)
from .portfolio_engine import (
    PortfolioBacktestResult,
    WalkForwardFold,
    WalkForwardResult,
    run_portfolio_backtest,
    run_walk_forward,
)

__all__ = [
    "BacktestResult",
    "BacktestTrade",
    "run_backtest",
    "ExecutionReport",
    "ExecutionSlice",
    "ImpactParams",
    "build_bist_u_shape_profile",
    "estimate_bist_spread_bps",
    "estimate_execution_slippage_bps",
    "get_bist_tick_size",
    "round_to_bist_tick",
    "simulate_order_execution",
    "PortfolioBacktestResult",
    "WalkForwardFold",
    "WalkForwardResult",
    "run_portfolio_backtest",
    "run_walk_forward",
]
