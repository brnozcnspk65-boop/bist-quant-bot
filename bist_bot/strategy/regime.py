"""XU100 (BIST 100) Market Regime Filter.

Protects swing positions by adapting signal thresholds and position sizing
according to the broader Borsa Istanbul trend.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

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

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_market_regime(xu100_df: pd.DataFrame) -> MarketRegime:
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
        risk_multiplier=risk_mult,
        min_buy_score=min_buy_score,
        summary_tr=summary_tr,
        as_of=as_of,
    )
