"""Backtest engine exports (single-stock, multi-stock portfolio, and walk-forward)."""

from .engine import BacktestResult, BacktestTrade, run_backtest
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
    "PortfolioBacktestResult",
    "WalkForwardFold",
    "WalkForwardResult",
    "run_portfolio_backtest",
    "run_walk_forward",
]
