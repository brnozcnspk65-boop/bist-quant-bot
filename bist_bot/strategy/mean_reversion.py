"""Mean-Reversion (Oversold Bounce / Tepki Al) Sub-Strategy for BIST Bear & Sideways Regimes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bist_bot.indicators.technical import SupportResistance, rsi


@dataclass
class MeanReversionSignal:
    score: float                  # 0..100 oversold bounce strength
    triggered: bool               # True if actionable TEPKİ AL setup
    label_tr: str                 # "TEPKİ AL (Aşırı Satım)" or "Yok"
    rsi2: float
    rsi14: float
    dist_bb_lower_pct: float
    target_mean_price: float      # Mean-reversion target (EMA21 / BB_Mid)
    tight_stop_price: float       # Tighter swing stop (1.4x ATR)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_mean_reversion(
    ind: pd.DataFrame,
    idx: int = -1,
    sr: SupportResistance | None = None,
) -> MeanReversionSignal:
    """Detect high-probability oversold mean-reversion bounces strictly causally at bar `idx`."""
    row = ind.iloc[idx]
    prev = ind.iloc[idx - 1] if len(ind) > 1 and (idx != 0) else row

    close = float(row["Close"])
    open_p = float(row["Open"])
    rsi14 = float(row["RSI"])
    prev_rsi14 = float(prev["RSI"])
    atr_v = max(float(row["ATR"]), close * 0.01)
    bb_low = float(row["BB_Lower"])
    bb_mid = float(row["BB_Mid"])
    ema21 = float(row["EMA21"])
    rvol = float(row["RVOL"])

    if "RSI2" in row:
        rsi2_val = float(row["RSI2"])
    else:
        end_pos = idx + 1 if idx >= 0 else len(ind) + idx + 1
        rsi2_series = rsi(ind["Close"].iloc[:end_pos], period=2)
        rsi2_val = float(rsi2_series.iloc[-1]) if not rsi2_series.empty else 50.0

    rsi_bull_div = bool(row["RSI_Bull_Div"]) if "RSI_Bull_Div" in row else False
    macd_bull_div = bool(row["MACD_Bull_Div"]) if "MACD_Bull_Div" in row else False

    score = 0.0
    reasons: list[str] = []

    if rsi14 <= 30.0:
        score += 28.0
        reasons.append(f"RSI(14) aşırı satım bölgesinde ({rsi14:.1f})")
    elif rsi14 <= 35.0:
        score += 18.0

    if rsi2_val <= 12.0:
        score += 20.0
        reasons.append(f"Kısa vadeli RSI(2) aşırı sıkıştı ({rsi2_val:.1f})")
    elif rsi2_val <= 25.0:
        score += 10.0

    if rsi14 > prev_rsi14 + 0.8 and rsi14 <= 38.0:
        score += 12.0
        reasons.append("RSI yukarı yönlü tepki dönüşü başlattı")

    dist_bb_low = (close - bb_low) / max(close, 0.01) * 100.0
    if close <= bb_low * 1.015:
        score += 18.0
        reasons.append(f"Bollinger alt bandı test edildi (₺{bb_low:.2f})")

    if rsi_bull_div or macd_bull_div:
        score += 22.0
        reasons.append("Pozitif uyumsuzluk (Bullish Divergence) tepkiyi güçlendiriyor")

    if sr is not None and sr.dist_to_support_pct is not None and sr.dist_to_support_pct <= 2.5:
        score += 15.0
        reasons.append(f"Ana destek bölgesi üzerinde (₺{sr.nearest_support:.2f})")

    # Reversal green candle or selling climax volume
    if close > open_p and rvol >= 1.15 and rsi14 < 38.0:
        score += 12.0
        reasons.append(f"Hacimli yeşil tepki mumu (RVOL {rvol:.2f}x)")

    score = round(float(np.clip(score, 0.0, 100.0)), 1)
    triggered = score >= 58.0 and rsi14 <= 38.0
    target_px = round(max(close * 1.04, min(ema21, bb_mid)), 2)
    stop_px = round(max(close * 0.94, close - 1.4 * atr_v), 2)

    return MeanReversionSignal(
        score=score,
        triggered=triggered,
        label_tr="TEPKİ AL (Aşırı Satım)" if triggered else "Yok",
        rsi2=round(rsi2_val, 1),
        rsi14=round(rsi14, 1),
        dist_bb_lower_pct=round(dist_bb_low, 2),
        target_mean_price=target_px,
        tight_stop_price=stop_px,
        reasons=reasons[:4],
    )
