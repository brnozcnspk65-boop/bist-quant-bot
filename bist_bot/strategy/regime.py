"""XU100 (BIST 100) Market Regime Filter.

Protects swing positions by adapting signal thresholds and position sizing
according to the broader Borsa Istanbul trend.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from bist_bot.indicators.technical import compute_indicators


@dataclass
class MarketRegime:
    state: str                 # "BULL", "CAUTION", "BEAR"
    label_tr: str              # "Güçlü Boğa", "Yatay / Temkinli", "Ayı / Savunma"
    score: float               # -100 to +100
    xu100_close: float
    xu100_change_pct: float
    ema21: float
    ema50: float
    ema200: float
    rsi: float
    adx: float
    supertrend_bullish: bool
    risk_multiplier: float     # 1.0 (BULL), 0.65 (CAUTION), 0.35 (BEAR)
    min_buy_score: float       # Adaptive entry threshold
    summary_tr: str
    as_of: str
    realized_vol_20g: float = 0.0
    realized_vol_60g: float = 0.0
    vol_regime: str = "NORMAL_VOL"        # LOW_VOL, NORMAL_VOL, HIGH_VOL, CRISIS
    detailed_regime: str = "BULL_LOW_VOL" # BULL_LOW_VOL, BULL_HIGH_VOL, SIDEWAYS_CHOP, BEAR_VOLATILE, CRISIS_DEFENSIVE
    position_size_mult: float = 1.0
    stop_atr_mult: float = 2.0
    target_atr_mult: float = 2.0

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_market_regime(
    xu100_df: pd.DataFrame,
    breadth: Any | None = None,
) -> MarketRegime:
    """Evaluate BIST 100 trend regime from daily OHLCV DataFrame."""
    if xu100_df is None or len(xu100_df) < 30:
        return MarketRegime(
            state="CAUTION",
            label_tr="Yetersiz Veri / Temkinli",
            score=0.0,
            xu100_close=0.0,
            xu100_change_pct=0.0,
            ema21=0.0,
            ema50=0.0,
            ema200=0.0,
            rsi=50.0,
            adx=0.0,
            supertrend_bullish=False,
            risk_multiplier=0.65,
            min_buy_score=45.0,
            summary_tr="XU100 verisi yetersiz; temkinli pozisyon boyutu önerilir.",
            as_of="",
        )

    ind = compute_indicators(xu100_df)
    last = ind.iloc[-1]
    prev5 = ind.iloc[-6] if len(ind) >= 6 else ind.iloc[0]

    close = float(last["Close"])
    ema21 = float(last["EMA21"])
    ema50 = float(last["EMA50"])
    ema200 = float(last["EMA200"])
    rsi_val = float(last["RSI"])
    adx_val = float(last["ADX"])
    st_bull = bool(last["ST_Dir"] == 1)
    change_pct = float(last["Change_Pct"])

    score = 0.0
    if close > ema200:
        score += 30.0
    else:
        score -= 30.0

    if close > ema50:
        score += 25.0
    else:
        score -= 25.0

    if ema50 > ema200:
        score += 15.0
    else:
        score -= 15.0

    if close > ema21:
        score += 10.0
    else:
        score -= 10.0

    # EMA50 slope
    if ema50 > float(prev5["EMA50"]):
        score += 8.0
    else:
        score -= 8.0

    if st_bull:
        score += 12.0
    else:
        score -= 12.0

    if rsi_val >= 55:
        score += 10.0
    elif rsi_val <= 42:
        score -= 10.0

    score = max(-100.0, min(100.0, score))

    if score >= 35.0:
        state = "BULL"
        label_tr = "Güçlü Boğa (Risk-On)"
        risk_mult = 1.0
        min_buy_score = 35.0
        summary_tr = (
            "XU100 ana ortalamaların üzerinde pozitif trendde. "
            "Normal pozisyon boyutu (1.0x) ve standart giriş eşiği aktif."
        )
    elif score >= -20.0:
        state = "CAUTION"
        label_tr = "Yatay / Temkinli"
        risk_mult = 0.65
        min_buy_score = 45.0
        summary_tr = (
            "XU100 kararsız / yatay bölgede. Seçici giriş (skor ≥ 45) ve "
            "azaltılmış pozisyon boyutu (0.65x) uygulanır."
        )
    else:
        state = "BEAR"
        label_tr = "Ayı / Savunma (Risk-Off)"
        risk_mult = 0.35
        min_buy_score = 62.0
        summary_tr = (
            "XU100 düşüş trendinde! Yalnızca yüksek göreceli güce sahip çok güçlü "
            "kurulumlara (skor ≥ 62) savunma boyutuyla (0.35x) izin verilir."
        )

    # Realized Volatility Calculation (Annualized 20d & 60d Std Dev)
    vol20 = 0.0
    vol60 = 0.0
    if xu100_df is not None and len(xu100_df) >= 15:
        pct_c = xu100_df["Close"].pct_change().dropna()
        if len(pct_c) >= 10:
            vol20 = float(pct_c.tail(20).std() * np.sqrt(252) * 100.0) if len(pct_c) >= 15 else 20.0
            vol60 = float(pct_c.tail(60).std() * np.sqrt(252) * 100.0) if len(pct_c) >= 40 else vol20

    if vol20 < 18.0:
        vol_regime = "LOW_VOL"
    elif vol20 < 32.0:
        vol_regime = "NORMAL_VOL"
    elif vol20 < 50.0:
        vol_regime = "HIGH_VOL"
    else:
        vol_regime = "CRISIS"

    # Market Breadth Signal Integration (% Above EMA50)
    breadth_pct = 50.0
    if breadth is not None:
        if isinstance(breadth, (int, float)):
            breadth_pct = float(breadth)
        elif hasattr(breadth, "pct_above_ema50"):
            breadth_pct = float(getattr(breadth, "pct_above_ema50", 50.0))
        elif isinstance(breadth, dict):
            breadth_pct = float(breadth.get("pct_above_ema50", 50.0))

    # Multi-Market Regime Classification & Dynamic Risk Multipliers
    if state == "BULL":
        if vol_regime in ("HIGH_VOL", "CRISIS"):
            detailed_regime = "BULL_HIGH_VOL"
            pos_mult = 0.8
            stop_mult = 2.2
            target_mult = 2.0
        else:
            detailed_regime = "BULL_LOW_VOL"
            pos_mult = 1.0
            stop_mult = 2.0
            target_mult = 2.2 if breadth_pct >= 60.0 else 2.0
    elif state == "CAUTION":
        detailed_regime = "SIDEWAYS_CHOP"
        pos_mult = 0.65
        stop_mult = 1.8
        target_mult = 1.8
    else:  # BEAR
        if vol_regime in ("HIGH_VOL", "CRISIS") or vol20 >= 38.0:
            detailed_regime = "CRISIS_DEFENSIVE"
            pos_mult = 0.25
            stop_mult = 1.5
            target_mult = 1.5
        else:
            detailed_regime = "BEAR_VOLATILE"
            pos_mult = 0.35
            stop_mult = 2.0
            target_mult = 1.8

    as_of = str(ind.index[-1])[:10]
    return MarketRegime(
        state=state,
        label_tr=label_tr,
        score=round(score, 1),
        xu100_close=round(close, 2),
        xu100_change_pct=round(change_pct, 2),
        ema21=round(ema21, 2),
        ema50=round(ema50, 2),
        ema200=round(ema200, 2),
        rsi=round(rsi_val, 1),
        adx=round(adx_val, 1),
        supertrend_bullish=st_bull,
        risk_multiplier=pos_mult,
        min_buy_score=min_buy_score,
        summary_tr=summary_tr,
        as_of=as_of,
        realized_vol_20g=round(vol20, 1),
        realized_vol_60g=round(vol60, 1),
        vol_regime=vol_regime,
        detailed_regime=detailed_regime,
        position_size_mult=pos_mult,
        stop_atr_mult=stop_mult,
        target_atr_mult=target_mult,
    )
