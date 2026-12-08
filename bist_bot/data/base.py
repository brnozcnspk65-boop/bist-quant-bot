"""Abstract interface for BIST market data providers.

Implementing this interface allows plugging in Matriks, IdealData, Algolab,
TradingView, or local CSV feeds without touching strategy or risk code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass
class OHLCVResult:
    symbol: str
    timeframe: str
    df: pd.DataFrame          # Index: DatetimeIndex, Columns: Open, High, Low, Close, Volume
    source: str               # "yahoo", "yahoo_cache", "demo", etc.
    from_cache: bool = False


class MarketDataProvider(ABC):
    """Base contract for any OHLCV data source."""

    @abstractmethod
    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ) -> OHLCVResult:
        """Fetch OHLCV candles for a single BIST symbol."""

    def get_many_ohlcv(
        self,
        symbols: list[str],
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ) -> dict[str, OHLCVResult]:
        """Fetch OHLCV candles for multiple symbols. Subclasses may batch optimize."""
        results: dict[str, OHLCVResult] = {}
        for sym in symbols:
            try:
                res = self.get_ohlcv(
                    sym, timeframe=timeframe, period=period, force_refresh=force_refresh
                )
                if not res.df.empty:
                    results[res.symbol] = res
            except Exception:
                continue
        return results

    def get_benchmark(
        self,
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ) -> OHLCVResult:
        """Fetch BIST 100 (XU100.IS) index OHLCV."""
        return self.get_ohlcv(
            "XU100.IS",
            timeframe=timeframe,
            period=period,
            force_refresh=force_refresh,
        )
