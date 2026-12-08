"""BIST Market Breadth Analyzer (Advance/Decline, % Above EMAs, SuperTrend Breadth)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class MarketBreadth:
    universe_size: int
    advancing: int
    declining: int
    unchanged: int
    advancing_pct: float
    pct_above_ema21: float
    pct_above_ema50: float
    pct_above_ema200: float
    pct_supertrend_bull: float
    pct_above_cloud: float
    avg_rsi: float
    avg_score: float
    breadth_state: str          # "STRONG_EXPANSION", "NEUTRAL", "WEAK_NARROWING", "OVERSOLD_EXTREME"
    breadth_label_tr: str
    summary_tr: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_market_breadth(reports: list[Any]) -> MarketBreadth:
    """Compute cross-sectional BIST market breadth from a list of SignalReports."""
    n = len(reports)
    if n == 0:
        return MarketBreadth(
            universe_size=0,
            advancing=0,
            declining=0,
            unchanged=0,
            advancing_pct=0.0,
            pct_above_ema21=0.0,
            pct_above_ema50=0.0,
            pct_above_ema200=0.0,
            pct_supertrend_bull=0.0,
            pct_above_cloud=0.0,
            avg_rsi=50.0,
            avg_score=0.0,
            breadth_state="NEUTRAL",
            breadth_label_tr="Veri Yok",
            summary_tr="Piyasa genişliği hesaplamak için hisse verisi yok.",
        )

    adv = sum(1 for r in reports if r.change_pct > 0.05)
    dec = sum(1 for r in reports if r.change_pct < -0.05)
    unch = n - adv - dec

    above21 = sum(1 for r in reports if r.price > r.indicators.get("ema21", r.price))
    above50 = sum(1 for r in reports if r.price > r.indicators.get("ema50", r.price))
    above200 = sum(1 for r in reports if r.price > r.indicators.get("ema200", r.price))
    st_bull = sum(1 for r in reports if r.indicators.get("supertrend_bullish", False))
    above_cloud = sum(1 for r in reports if r.indicators.get("ichimoku_cloud_pos", 0) == 1)

    avg_rsi = float(np.mean([r.indicators.get("rsi", 50.0) for r in reports]))
    avg_score = float(np.mean([r.composite_score for r in reports]))

    pct21 = round(above21 / n * 100.0, 1)
    pct50 = round(above50 / n * 100.0, 1)
    pct200 = round(above200 / n * 100.0, 1)
    pct_st = round(st_bull / n * 100.0, 1)
    pct_cloud = round(above_cloud / n * 100.0, 1)
    adv_pct = round(adv / n * 100.0, 1)

    if pct50 >= 65.0 and avg_rsi >= 52.0:
        state = "STRONG_EXPANSION"
        label = "Genele Yayılan Yükseliş"
        summary = f"Hisselerin %{pct50:.0f}'i EMA50 üzerinde; yükseliş tabana yayılıyor."
    elif pct21 <= 18.0 and avg_rsi <= 38.0:
        state = "OVERSOLD_EXTREME"
        label = "Aşırı Satım / Dip Arayışı"
        summary = (
            f"Hisselerin yalnızca %{pct21:.0f}'i EMA21 üzerinde (Ort. RSI {avg_rsi:.1f}). "
            "Sert satış sonrası tepki/dip oluşumu yakından izlenmeli."
        )
    elif pct50 <= 35.0:
        state = "WEAK_NARROWING"
        label = "Zayıf Piyasa Genişliği"
        summary = f"Hisselerin sadece %{pct50:.0f}'i EMA50 üzerinde; seçici ve defansif kalınmalı."
    else:
        state = "NEUTRAL"
        label = "Dengeli / Seçici Piyasa"
        summary = f"EMA50 üzeri oran %{pct50:.0f}, SuperTrend pozitif %{pct_st:.0f}; hisse bazlı ayrışma öne çıkıyor."

    return MarketBreadth(
        universe_size=n,
        advancing=adv,
        declining=dec,
        unchanged=unch,
        advancing_pct=adv_pct,
        pct_above_ema21=pct21,
        pct_above_ema50=pct50,
        pct_above_ema200=pct200,
        pct_supertrend_bull=pct_st,
        pct_above_cloud=pct_cloud,
        avg_rsi=round(avg_rsi, 1),
        avg_score=round(avg_score, 1),
        breadth_state=state,
        breadth_label_tr=label,
        summary_tr=summary,
    )
