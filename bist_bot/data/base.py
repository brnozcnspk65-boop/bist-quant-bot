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


@dataclass
class OrderBookSnapshot:
    """Level-N limit order book snapshot for a BIST equity."""

    symbol: str
    timestamp: str
    bids: list[tuple[float, float]]  # [(price, lot_size), ...] descending
    asks: list[tuple[float, float]]  # [(price, lot_size), ...] ascending
    source: str = "synthetic"
    levels: int = 10


@dataclass
class MicrostructureQuote:
    """Best bid/ask and liquidity snapshot derived from LOB or tick feed."""

    symbol: str
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    last_price: float
    spread_bps: float
    micro_price: float
    obi_l1: float
    timestamp: str = ""
    source: str = "synthetic"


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

    def get_order_book(
        self,
        symbol: str,
        levels: int = 10,
    ) -> OrderBookSnapshot | None:
        """Fetch L1-L10 order book snapshot if provider supports L2/LOB feeds."""
        return None

    def get_pit_ohlcv(
        self,
        symbol: str,
        as_of: str,
        timeframe: str = "1d",
        adjusted: bool = True,
    ) -> OHLCVResult:
        """EPIC-24: Fetch OHLCV as it was known at 'as_of' (bi-temporal, raw or PIT-adjusted)."""
        res = self.get_ohlcv(symbol, timeframe=timeframe)
        if res.df is not None and not res.df.empty and as_of:
            as_of_date = str(as_of)[:10]
            df = res.df.copy()
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.loc[df.index.strftime("%Y-%m-%d") <= as_of_date].copy()
            return OHLCVResult(
                symbol=res.symbol,
                timeframe=res.timeframe,
                df=df,
                source=f"{res.source}_pit" + ("_raw" if not adjusted else ""),
                from_cache=res.from_cache,
            )
        return res

    def get_pit_universe(
        self,
        as_of: str,
        index_name: str = "BIST100",
        include_delisted: bool = True,
    ) -> list[str]:
        """EPIC-24: Return index constituent symbols as of 'as_of'."""
        return []

    def get_corporate_actions(
        self,
        symbol: str,
        as_of: str | None = None,
    ) -> list[dict]:
        """EPIC-24: Return corporate actions (split, bonus, dividend, rights) up to 'as_of'."""
        return []
