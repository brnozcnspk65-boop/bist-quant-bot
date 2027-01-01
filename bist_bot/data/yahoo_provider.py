"""Yahoo Finance BIST data provider with SQLite TTL caching & 4H resampling."""

from __future__ import annotations

import io
import sqlite3
import time
from pathlib import Path

from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import yfinance as yf

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.universe import normalize_symbol, to_yahoo_symbol
from .base import MarketDataProvider, OHLCVResult
from .demo_provider import DemoMarketDataProvider

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def _is_bist_session_open() -> bool:
    now_trt = datetime.now(ZoneInfo("Europe/Istanbul"))
    if now_trt.weekday() >= 5:
        return False
    mins = now_trt.hour * 60 + now_trt.minute
    return (9 * 60 + 50) <= mins <= (18 * 60 + 15)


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

    col_map = {c.lower(): c for c in out.columns}
    needed = ["open", "high", "low", "close", "volume"]
    if not all(k in col_map for k in needed):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = out[[col_map[k] for k in needed]].copy()
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[out["Close"] > 0]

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


def _fetch_yahoo_v8_http(
    yahoo_sym: str,
    timeframe: str,
    period: str,
    adjusted: bool = True,
) -> tuple[pd.DataFrame, bool]:
    """Fetch OHLCV directly from Yahoo v8 JSON chart API; returns (df, definitive_404)."""
    yf_interval = "60m" if timeframe in ("4h", "1h") else timeframe
    valid_ranges = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}
    eff_range = period if period in valid_ranges else "2y"
    saw_404 = False

    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            url = (
                f"https://{host}/v8/finance/chart/{yahoo_sym}"
                f"?range={eff_range}&interval={yf_interval}&includePrePost=false"
            )
            resp = httpx.get(url, headers=_HTTP_HEADERS, timeout=3.5)
            if resp.status_code in (404, 429):
                saw_404 = True
                break
            if resp.status_code != 200:
                continue
            payload = resp.json()
            result = (payload.get("chart") or {}).get("result") or []
            if not result:
                continue
            item = result[0]
            ts_list = item.get("timestamp") or []
            quotes = (item.get("indicators") or {}).get("quote") or []
            if not ts_list or not quotes:
                continue
            q = quotes[0]
            opens = q.get("open") or []
            highs = q.get("high") or []
            lows = q.get("low") or []
            closes = q.get("close") or []
            vols = q.get("volume") or []
            adj_list = ((item.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")

            rows: list[dict] = []
            for idx, ts in enumerate(ts_list):
                c = closes[idx] if idx < len(closes) else None
                if c is None or c <= 0:
                    continue
                c = float(c)
                o = float(opens[idx]) if idx < len(opens) and opens[idx] is not None else c
                h = float(highs[idx]) if idx < len(highs) and highs[idx] is not None else max(o, c)
                l = float(lows[idx]) if idx < len(lows) and lows[idx] is not None else min(o, c)
                v = int(vols[idx] or 0) if idx < len(vols) else 0

                if adjusted and adj_list and timeframe in ("1d", "1wk") and idx < len(adj_list) and adj_list[idx] is not None:
                    adj_c = float(adj_list[idx])
                    if adj_c > 0 and abs(adj_c - c) / c > 1e-6:
                        ratio = adj_c / c
                        o *= ratio
                        h *= ratio
                        l *= ratio
                        c = adj_c

                dt = pd.to_datetime(ts, unit="s", utc=True).tz_convert("Europe/Istanbul").tz_localize(None)
                if timeframe == "1d":
                    dt = dt.normalize() + pd.Timedelta(hours=9, minutes=30)
                rows.append({"Date": dt, "Open": o, "High": h, "Low": l, "Close": c, "Volume": v})

            if not rows:
                continue
            df = pd.DataFrame(rows).set_index("Date")
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if timeframe == "4h" and not df.empty:
                df = _resample_to_4h(df)
            if not df.empty:
                return df, False
        except Exception:
            continue
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]), saw_404


class YahooFinanceProvider(MarketDataProvider):
    """Fetches BIST (.IS) historical OHLCV with in-memory + SQLite TTL caching (live bar patched separately)."""

    def __init__(
        self,
        config: BotConfig | None = None,
        allow_demo_fallback: bool = True,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.allow_demo_fallback = allow_demo_fallback
        self._demo = DemoMarketDataProvider()
        self._cache_path: Path = self.config.cache_db_path
        self._mem_cache: dict[str, tuple[float, pd.DataFrame]] = {}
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
        # Today's live candle is always patched in <20ms by AllBistScreener, so historical
        # OHLCV does not need aggressive re-fetching from Yahoo every 2 minutes.
        if timeframe in ("1d", "1wk"):
            return max(self.config.cache_ttl_daily_min * 60, 4 * 3600)
        return max(self.config.cache_ttl_intraday_min * 60, 30 * 60)

    def _read_cache(self, key: str, ttl_sec: int) -> pd.DataFrame | None:
        now = time.time()
        mem = self._mem_cache.get(key)
        if mem is not None and (now - mem[0]) <= ttl_sec:
            return mem[1].copy()

        with sqlite3.connect(self._cache_path) as conn:
            row = conn.execute(
                "SELECT fetched_at, payload FROM ohlcv_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        fetched_at, payload = row
        if (now - fetched_at) > ttl_sec:
            return None
        try:
            df = pd.read_json(io.StringIO(payload), orient="split")
            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"
            if len(self._mem_cache) > 90:
                oldest = min(self._mem_cache.items(), key=lambda kv: kv[1][0])[0]
                self._mem_cache.pop(oldest, None)
            self._mem_cache[key] = (fetched_at, df)
            return df.copy()
        except Exception:
            return None

    def _write_cache(self, key: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        now = time.time()
        if len(self._mem_cache) > 90:
            oldest = min(self._mem_cache.items(), key=lambda kv: kv[1][0])[0]
            self._mem_cache.pop(oldest, None)
        self._mem_cache[key] = (now, df.copy())
        payload = df.to_json(orient="split", date_format="iso")
        with sqlite3.connect(self._cache_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ohlcv_cache (cache_key, fetched_at, payload)
                VALUES (?, ?, ?)
                """,
                (key, now, payload),
            )
            conn.commit()

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
        adjusted: bool = True,
    ) -> OHLCVResult:
        clean = normalize_symbol(symbol)
        yahoo_sym = to_yahoo_symbol(symbol)
        eff_period = period or _default_period_for_timeframe(timeframe)
        cache_key = f"{clean}:{timeframe}:{eff_period}" if adjusted else f"{clean}:{timeframe}:{eff_period}:raw"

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

        # Primary: Direct Yahoo Finance v8 HTTP JSON Chart API (fast 3.5s timeout)
        df, skip_yf = _fetch_yahoo_v8_http(yahoo_sym, timeframe=timeframe, period=eff_period, adjusted=adjusted)
        if not df.empty:
            self._write_cache(cache_key, df)
            return OHLCVResult(
                symbol=clean,
                timeframe=timeframe,
                df=df,
                source="yahoo",
                from_cache=False,
            )

        # Prefer stale cache immediately before touching slow yfinance retries!
        stale = self._read_cache(cache_key, ttl_sec=60 * 60 * 24 * 30)
        if stale is not None and not stale.empty:
            return OHLCVResult(
                symbol=clean,
                timeframe=timeframe,
                df=stale,
                source="yahoo_stale_cache",
                from_cache=True,
            )

        # Secondary fallback: yfinance library (skip on confirmed 404/429)
        if not skip_yf:
            try:
                yf_interval = "60m" if timeframe in ("4h", "1h") else timeframe
                raw = yf.download(
                    yahoo_sym,
                    period=eff_period,
                    interval=yf_interval,
                    progress=False,
                    auto_adjust=adjusted,
                    threads=False,
                    timeout=4,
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

        if self.allow_demo_fallback:
            return self._demo.get_ohlcv(clean, timeframe=timeframe, period=eff_period)

        return OHLCVResult(
            symbol=clean,
            timeframe=timeframe,
            df=pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
            source="empty",
            from_cache=False,
        )

    def get_pit_ohlcv(
        self,
        symbol: str,
        as_of: str,
        timeframe: str = "1d",
        adjusted: bool = True,
        period: str | None = None,
    ) -> OHLCVResult:
        """EPIC-24: Fetch bi-temporal OHLCV truncated at 'as_of' with optional PIT corporate action normalization."""
        from bist_bot.data.point_in_time import PITManager

        clean = normalize_symbol(symbol)
        eff_period = period or ("5y" if timeframe in ("1d", "1wk") else _default_period_for_timeframe(timeframe))
        res = self.get_ohlcv(clean, timeframe=timeframe, period=eff_period, adjusted=adjusted)
        if res.df is None or res.df.empty:
            return res
        pit = PITManager(str(self._cache_path))
        pit_df = pit.apply_pit_adjustments(res.df, clean, as_of=as_of, adjusted=adjusted)
        return OHLCVResult(
            symbol=clean,
            timeframe=timeframe,
            df=pit_df,
            source=f"{res.source}_pit" + ("_raw" if not adjusted else ""),
            from_cache=res.from_cache,
        )

    def get_pit_universe(
        self,
        as_of: str,
        index_name: str = "BIST100",
        include_delisted: bool = True,
    ) -> list[str]:
        from bist_bot.data.point_in_time import PITManager

        pit = PITManager(str(self._cache_path))
        return pit.get_universe_at(as_of=as_of, index_name=index_name, include_delisted=include_delisted)

    def get_corporate_actions(
        self,
        symbol: str,
        as_of: str | None = None,
    ) -> list[dict]:
        from bist_bot.data.point_in_time import PITManager

        pit = PITManager(str(self._cache_path))
        return pit.get_corporate_actions(symbol, as_of=as_of)

    def get_many_ohlcv(
        self,
        symbols: list[str],
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ) -> dict[str, OHLCVResult]:
        """Batch-optimized fetcher using cache first, then concurrent HTTP chart requests."""
        from concurrent.futures import ThreadPoolExecutor

        eff_period = period or _default_period_for_timeframe(timeframe)
        ttl = self._ttl_seconds(timeframe)
        results: dict[str, OHLCVResult] = {}
        to_fetch: list[str] = []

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
            to_fetch.append(clean)

        if to_fetch:
            with ThreadPoolExecutor(max_workers=min(8, len(to_fetch))) as pool:
                futs = {
                    clean: pool.submit(
                        self.get_ohlcv, clean, timeframe=timeframe, period=eff_period, force_refresh=True
                    )
                    for clean in to_fetch
                }
                for clean, fut in futs.items():
                    try:
                        res = fut.result()
                        if not res.df.empty:
                            results[clean] = res
                    except Exception:
                        continue

        return results
