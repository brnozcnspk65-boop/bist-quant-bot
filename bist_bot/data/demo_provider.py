"""Deterministic synthetic BIST OHLCV provider for offline testing & fallback."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bist_bot.universe import normalize_symbol
from .base import MarketDataProvider, OHLCVResult

_BASE_PRICES: dict[str, float] = {
    "XU100": 10665.0,
    "TRY=X": 51.04,
    "USDTRY=X": 51.04,
    "THYAO": 310.0,
    "ASELS": 74.0,
    "GARAN": 124.0,
    "AKBNK": 62.0,
    "ISCTR": 14.5,
    "YKBNK": 31.0,
    "KCHOL": 195.0,
    "SAHOL": 98.0,
    "TUPRS": 158.0,
    "BIMAS": 510.0,
    "EREGL": 24.5,
    "FROTO": 980.0,
    "TOASO": 225.0,
    "TCELL": 96.0,
    "TTKOM": 48.0,
    "SISE": 44.0,
    "PGSUS": 238.0,
    "MGROS": 485.0,
    "ASTOR": 105.0,
}


class DemoMarketDataProvider(MarketDataProvider):
    """Generates reproducible realistic BIST-like OHLCV data for offline mode & tests."""

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ) -> OHLCVResult:
        clean = normalize_symbol(symbol)
        seed = int(hashlib.sha256(f"{clean}:{timeframe}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)

        if timeframe in ("4h", "1h"):
            n_bars = 320 if timeframe == "4h" else 400
            freq = "4h" if timeframe == "4h" else "1h"
            vol_scale = 0.014 if timeframe == "4h" else 0.008
        elif timeframe == "1wk":
            n_bars = 160
            freq = "W-FRI"
            vol_scale = 0.045
        else:
            n_bars = 420
            freq = "B"
            vol_scale = 0.022

        end = pd.Timestamp(datetime.now(timezone.utc).date())
        dates = pd.date_range(end=end, periods=n_bars, freq=freq)

        base_price = _BASE_PRICES.get(clean, 50.0 + (seed % 250))

        # Regime-switching drift so demo scans show realistic variety of BUY / HOLD / SELL
        regime_phase = (seed % 5)
        t = np.linspace(0, 4 * np.pi, n_bars)
        if regime_phase == 0:
            drift = 0.0011 + 0.0012 * np.sin(t * 0.7)
        elif regime_phase == 1:
            drift = 0.0008 + 0.0018 * np.cos(t * 0.9)
        elif regime_phase == 2:
            drift = -0.0005 - 0.0014 * np.sin(t * 0.6)
        elif regime_phase == 3:
            drift = 0.0004 + 0.0010 * np.sin(t * 1.1)
        else:
            drift = 0.0009 * np.where(np.arange(n_bars) > n_bars * 0.75, 2.2, 0.3)

        returns = rng.normal(drift, vol_scale, size=n_bars)
        returns = np.clip(returns, -0.095, 0.095)  # BIST ±10% daily band

        close = base_price * np.exp(np.cumsum(returns))
        close = close * (base_price / close[-1])  # Anchor latest close near realistic level

        open_ = np.roll(close, 1) * (1.0 + rng.normal(0, vol_scale * 0.25, size=n_bars))
        open_[0] = close[0] * 0.995

        spread = np.abs(rng.normal(vol_scale * 0.65, vol_scale * 0.3, size=n_bars))
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread * 0.9)

        base_vol = 8_000_000 if clean != "XU100" else 2_500_000_000
        vol_mult = np.exp(rng.normal(0, 0.45, size=n_bars)) * (1.0 + 6.0 * np.abs(returns))
        volume = (base_vol * vol_mult).astype(np.int64)

        df = pd.DataFrame(
            {
                "Open": np.round(open_, 2),
                "High": np.round(high, 2),
                "Low": np.round(low, 2),
                "Close": np.round(close, 2),
                "Volume": volume,
            },
            index=dates,
        )
        df.index.name = "Date"
        return OHLCVResult(symbol=clean, timeframe=timeframe, df=df, source="demo", from_cache=False)
