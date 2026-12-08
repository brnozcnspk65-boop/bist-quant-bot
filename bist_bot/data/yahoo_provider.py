"""Yahoo Finance BIST data provider with SQLite TTL caching & 4H resampling."""

from __future__ import annotations

import io
import sqlite3
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.universe import normalize_symbol, to_yahoo_symbol
from .base import MarketDataProvider, OHLCVResult
from .demo_provider import DemoMarketDataProvider


def _default_period_for_timeframe(timeframe: str) -> str:
    if timeframe == "1d":
        return "2y"
    if timeframe == "4h":
        return "1mo"
    if timeframe == "1h":
        return "1mo"
    if timeframe == "1wk":
        return "5y"
    return "1y"


def _flatten_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output into clean [Open, High, Low, Close, Volume] DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]

    # Standardize capitalization
    col_map = {c.lower(): c for c in out.columns}
    needed = ["open", "high", "low", "close", "volume"]
    if not all(k in col_map for k in needed):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = out[[col_map[k] for k in needed]].copy()
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[out["Close"] > 0]

    # Normalize timezone to tz-naive Istanbul local wall time for clean serialization
    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out.index = out.index.tz_convert("Europe/Istanbul").tz_localize(None)

    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resample 60-minute BIST bars into session-aligned 4-hour swing candles.

    Yahoo BIST hourly bars run 09:30–17:30 TRT:
      - Bar 1: 09:30–13:29 (morning session)
      - Bar 2: 13:30–17:30 (afternoon session)
    """
    if df_1h.empty:
        return df_1h
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    resampled = (
        df_1h.resample("4h", origin="start_day", offset="90min")
        .agg(agg)
        .dropna(subset=["Open", "High", "Low", "Close"])
    )
    return resampled


class YahooFinanceProvider(MarketDataProvider):
    """Fetches BIST (.IS) data from Yahoo Finance with local SQLite caching."""

    def __init__(
        self,
        config: BotConfig | None = None,
        allow_demo_fallback: bool = True,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.allow_demo_fallback = allow_demo_fallback
        self._demo = DemoMarketDataProvider()
        self._cache_path: Path = self.config.cache_db_path
        self._init_cache()

    def _init_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv_cache (
                    cache_key TEXT PRIMARY KEY,
                    fetched_at REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _ttl_seconds(self, timeframe: str) -> int:
        if timeframe in ("1d", "1wk"):
            return self.config.cache_ttl_daily_min * 60
        return self.config.cache_ttl_intraday_min * 60

    def _read_cache(self, key: str, ttl_sec: int) -> pd.DataFrame | None:
        with sqlite3.connect(self._cache_path) as conn:
            row = conn.execute(
                "SELECT fetched_at, payload FROM ohlcv_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        fetched_at, payload = row
        if (time.time() - fetched_at) > ttl_sec:
            return None
        try:
            df = pd.read_json(io.StringIO(payload), orient="split")
            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"
            return df
        except Exception:
            return None

    def _write_cache(self, key: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        payload = df.to_json(orient="split", date_format="iso")
        with sqlite3.connect(self._cache_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ohlcv_cache (cache_key, fetched_at, payload)
                VALUES (?, ?, ?)
                """,
                (key, time.time(), payload),
            )
            conn.commit()

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ) -> OHLCVResult:
        clean = normalize_symbol(symbol)
        yahoo_sym = to_yahoo_symbol(symbol)
        eff_period = period or _default_period_for_timeframe(timeframe)
        cache_key = f"{clean}:{timeframe}:{eff_period}"

        if not force_refresh:
            cached = self._read_cache(cache_key, self._ttl_seconds(timeframe))
            if cached is not None and not cached.empty:
                return OHLCVResult(
                    symbol=clean,
                    timeframe=timeframe,
                    df=cached,
                    source="yahoo_cache",
                    from_cache=True,
                )

        try:
            yf_interval = "60m" if timeframe in ("4h", "1h") else timeframe
            raw = yf.download(
                yahoo_sym,
                period=eff_period,
                interval=yf_interval,
                progress=False,
                auto_adjust=True,
                threads=False,
                timeout=6,
            )
            df = _flatten_ohlcv(raw)
            if timeframe == "4h" and not df.empty:
                df = _resample_to_4h(df)
            if not df.empty:
                self._write_cache(cache_key, df)
                return OHLCVResult(
                    symbol=clean,
                    timeframe=timeframe,
                    df=df,
                    source="yahoo",
                    from_cache=False,
                )
        except Exception:
            pass

        # If live fetch failed, check stale cache before falling back to demo
        stale = self._read_cache(cache_key, ttl_sec=60 * 60 * 24 * 30)
        if stale is not None and not stale.empty:
            return OHLCVResult(
                symbol=clean,
                timeframe=timeframe,
                df=stale,
                source="yahoo_stale_cache",
                from_cache=True,
            )

        if self.allow_demo_fallback:
            return self._demo.get_ohlcv(clean, timeframe=timeframe, period=eff_period)

        return OHLCVResult(
            symbol=clean,
            timeframe=timeframe,
            df=pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
            source="empty",
            from_cache=False,
        )

    def get_many_ohlcv(
        self,
        symbols: list[str],
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ) -> dict[str, OHLCVResult]:
        """Batch-optimized fetcher using cache first, then a single yfinance batch call."""
        eff_period = period or _default_period_for_timeframe(timeframe)
        ttl = self._ttl_seconds(timeframe)
        results: dict[str, OHLCVResult] = {}
        to_fetch: list[tuple[str, str]] = []

        for sym in symbols:
            clean = normalize_symbol(sym)
            cache_key = f"{clean}:{timeframe}:{eff_period}"
            if not force_refresh:
                cached = self._read_cache(cache_key, ttl)
                if cached is not None and not cached.empty:
                    results[clean] = OHLCVResult(
                        symbol=clean,
                        timeframe=timeframe,
                        df=cached,
                        source="yahoo_cache",
                        from_cache=True,
                    )
                    continue
            to_fetch.append((clean, to_yahoo_symbol(sym)))

        if to_fetch:
            yf_interval = "60m" if timeframe in ("4h", "1h") else timeframe
            chunk_size = 10
            for start in range(0, len(to_fetch), chunk_size):
                chunk = to_fetch[start : start + chunk_size]
                tickers = [y for _, y in chunk]
                try:
                    raw = yf.download(
                        tickers=tickers,
                        period=eff_period,
                        interval=yf_interval,
                        group_by="ticker",
                        progress=False,
                        auto_adjust=True,
                        threads=4,
                        timeout=12,
                    )
                    for clean, ysym in chunk:
                        sub = pd.DataFrame()
                        if raw is not None and not raw.empty:
                            if len(tickers) == 1:
                                sub = _flatten_ohlcv(raw)
                            elif isinstance(raw.columns, pd.MultiIndex):
                                if ysym in raw.columns.get_level_values(0):
                                    sub = _flatten_ohlcv(raw[ysym])
                        if timeframe == "4h" and not sub.empty:
                            sub = _resample_to_4h(sub)
                        if not sub.empty:
                            self._write_cache(f"{clean}:{timeframe}:{eff_period}", sub)
                            results[clean] = OHLCVResult(
                                symbol=clean,
                                timeframe=timeframe,
                                df=sub,
                                source="yahoo",
                                from_cache=False,
                            )
                except Exception:
                    continue

        # Fallback per missing symbol
        for clean, _ in to_fetch:
            if clean not in results:
                res = self.get_ohlcv(clean, timeframe=timeframe, period=eff_period, force_refresh=False)
                if not res.df.empty:
                    results[clean] = res

        return results
