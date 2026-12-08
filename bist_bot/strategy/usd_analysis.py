"""USD-Denominated BIST Analysis (TRY + USDTRY=X Dual-Axis Inflation Reality Check)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from bist_bot.data.base import MarketDataProvider
from bist_bot.indicators.technical import compute_indicators, detect_support_resistance


@dataclass
class USDAnalysis:
    usdtry_rate: float
    price_usd: float
    change_20d_try_pct: float
    change_20d_usd_pct: float
    change_60d_usd_pct: float
    change_1y_usd_pct: float
    ema21_usd: float
    ema50_usd: float
    ema200_usd: float
    usd_trend_state: str          # "USD_BULL", "USD_NEUTRAL", "USD_BEAR"
    usd_trend_label_tr: str
    nearest_support_usd: float | None
    nearest_resistance_usd: float | None
    inflation_illusion: bool      # True when TRY is positive over 60d but USD return is negative!
    summary_tr: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fetch_usdtry(provider: MarketDataProvider, period: str = "2y", force_refresh: bool = False) -> pd.DataFrame:
    """Fetch USD/TRY daily FX series via Yahoo's TRY=X (with USDTRY=X fallback)."""
    res = provider.get_ohlcv("TRY=X", timeframe="1d", period=period, force_refresh=force_refresh)
    if res.source != "demo" and not res.df.empty:
        return res.df
    res2 = provider.get_ohlcv("USDTRY=X", timeframe="1d", period="1y", force_refresh=force_refresh)
    return res2.df if not res2.df.empty else res.df


def compute_usd_analysis(stock_df: pd.DataFrame, usdtry_df: pd.DataFrame | None) -> USDAnalysis | None:
    """Convert BIST TRY candles into USD candles and evaluate real dollar-based trend & S/R."""
    if stock_df is None or len(stock_df) < 30 or usdtry_df is None or usdtry_df.empty:
        return None

    fx = usdtry_df["Close"].reindex(stock_df.index, method="ffill").bfill()
    if fx.isna().all() or (fx <= 0).any():
        return None

    usd_df = pd.DataFrame(
        {
            "Open": stock_df["Open"] / fx,
            "High": stock_df["High"] / fx,
            "Low": stock_df["Low"] / fx,
            "Close": stock_df["Close"] / fx,
            "Volume": stock_df["Volume"],
        },
        index=stock_df.index,
    ).dropna()

    if len(usd_df) < 25:
        return None

    ind_usd = compute_indicators(usd_df)
    sr_usd = detect_support_resistance(ind_usd)
    last = ind_usd.iloc[-1]

    px_usd = float(last["Close"])
    e21 = float(last["EMA21"])
    e50 = float(last["EMA50"])
    e200 = float(last["EMA200"])
    fx_last = float(fx.iloc[-1])

    def _ret(series: pd.Series, bars: int) -> float:
        if len(series) <= bars:
            return float((series.iloc[-1] / series.iloc[0] - 1.0) * 100.0)
        return float((series.iloc[-1] / series.iloc[-1 - bars] - 1.0) * 100.0)

    r20_try = _ret(stock_df["Close"], 20)
    r60_try = _ret(stock_df["Close"], 60)
    r20_usd = _ret(usd_df["Close"], 20)
    r60_usd = _ret(usd_df["Close"], 60)
    r1y_usd = _ret(usd_df["Close"], 250)

    if px_usd > e50 and px_usd > e200:
        state, lbl = "USD_BULL", "Dolar Bazlı Yükseliş Trendi"
    elif px_usd < e50 and px_usd < e200:
        state, lbl = "USD_BEAR", "Dolar Bazlı Düşüş / Zayıf"
    else:
        state, lbl = "USD_NEUTRAL", "Dolar Bazlı Yatay / Geçiş"

    illusion = (r60_try > 2.0) and (r60_usd < -1.0)
    if illusion:
        summary = (
            f"⚠️ Enflasyon illüzyonu: Son 60 günde TL bazında +%{r60_try:.1f} yükselmesine rağmen "
            f"USD bazında %{r60_usd:.1f} geriledi."
        )
    elif state == "USD_BULL":
        summary = f"Hisse hem TL hem USD bazında (1Y USD: {r1y_usd:+.1f}%) reel değer üretiyor."
    else:
        summary = f"USD bazlı fiyat ${px_usd:.2f} (Kur: ₺{fx_last:.2f}); 60g USD getiri: {r60_usd:+.1f}%."

    return USDAnalysis(
        usdtry_rate=round(fx_last, 2),
        price_usd=round(px_usd, 3),
        change_20d_try_pct=round(r20_try, 2),
        change_20d_usd_pct=round(r20_usd, 2),
        change_60d_usd_pct=round(r60_usd, 2),
        change_1y_usd_pct=round(r1y_usd, 2),
        ema21_usd=round(e21, 3),
        ema50_usd=round(e50, 3),
        ema200_usd=round(e200, 3),
        usd_trend_state=state,
        usd_trend_label_tr=lbl,
        nearest_support_usd=round(sr_usd.nearest_support, 3) if sr_usd.nearest_support else None,
        nearest_resistance_usd=round(sr_usd.nearest_resistance, 3) if sr_usd.nearest_resistance else None,
        inflation_illusion=illusion,
        summary_tr=summary,
    )
