"""Bulk All-BIST (649 instruments) Live Screener & Market-Wide Quantitative Scoring Engine."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.base import OrderBookSnapshot
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.data.yahoo_provider import YahooFinanceProvider, _is_bist_session_open
from bist_bot.strategy.regime import MarketRegime, evaluate_market_regime
from bist_bot.strategy.usd_analysis import compute_usd_analysis, fetch_usdtry
from bist_bot.universe import BIST_STOCKS, STOCK_MAP, StockInfo, _SECTOR_TR, _map_submarket

TRADINGVIEW_TURKEY_SCAN_URL = "https://scanner.tradingview.com/turkey/scan"
TRADINGVIEW_FOREX_SCAN_URL = "https://scanner.tradingview.com/forex/scan"
YAHOO_SPARK_HOSTS: tuple[str, ...] = (
    "query1.finance.yahoo.com",
    "query2.finance.yahoo.com",
)

_TV_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Content-Type": "application/json",
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
}

_YAHOO_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

BULK_COLUMNS: list[str] = [
    "name",
    "description",
    "type",
    "typespecs",
    "submarket",
    "sector",
    "open",
    "high",
    "low",
    "close",
    "change",
    "volume",
    "Value.Traded",
    "relative_volume_10d_calc",
    "market_cap_basic",
    "price_earnings_ttm",
    "price_book_fq",
    "return_on_equity",
    "RSI",
    "RSI7",
    "Stoch.RSI.K",
    "MACD.macd",
    "MACD.signal",
    "ADX",
    "ADX+DI",
    "ADX-DI",
    "ATR",
    "EMA20",
    "EMA50",
    "EMA200",
    "BB.lower",
    "BB.upper",
    "Ichimoku.Lead1",
    "Ichimoku.Lead2",
    "Recommend.All",
    "Perf.W",
    "Perf.1M",
    "Perf.3M",
    "Perf.Y",
    "price_52_week_high",
    "price_52_week_low",
    "dividends_yield_current",
    "earnings_release_next_date",
    "total_revenue_yoy_growth_ttm",
    "earnings_per_share_diluted_yoy_growth_ttm",
]

_CORE_BULK_COLUMNS: list[str] = BULK_COLUMNS[:41]

_SIGNAL_TR: dict[str, str] = {
    "STRONG_BUY": "GÜÇLÜ AL",
    "BUY": "AL",
    "HOLD": "İZLE / TUT",
    "SELL": "SAT",
    "STRONG_SELL": "GÜÇLÜ SAT",
}


def _fnum(v: Any, default: float | None = None) -> float | None:
    if v is None:
        return default
    try:
        x = float(v)
        if x != x:  # NaN
            return default
        return x
    except Exception:
        return default


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _ema_series(vals: list[float], period: int) -> list[float]:
    if not vals:
        return []
    k = 2.0 / (period + 1.0)
    out = [vals[0]]
    for x in vals[1:]:
        out.append(x * k + out[-1] * (1.0 - k))
    return out


def _wilder_rsi_series(vals: list[float], period: int = 14) -> list[float]:
    n = len(vals)
    if n < period + 1:
        return [50.0] * n
    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        diff = vals[i] - vals[i - 1]
        if diff > 0:
            gains[i] = diff
        else:
            losses[i] = -diff
    avg_g = sum(gains[1 : period + 1]) / period
    avg_l = sum(losses[1 : period + 1]) / period

    def _to_rsi(ag: float, al: float) -> float:
        if al <= 1e-12:
            return 100.0 if ag > 1e-12 else 50.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    out = [50.0] * period
    out.append(_to_rsi(avg_g, avg_l))
    for i in range(period + 1, n):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        out.append(_to_rsi(avg_g, avg_l))
    return out


def _compute_spark_indicators(
    closes: list[Any],
    live_px: Any = None,
    live_chg_pct: Any = None,
    chart_prev_close: Any = None,
) -> dict[str, Any] | None:
    """Compute real BIST technical indicators directly from Yahoo v8 spark daily closes."""
    cls: list[float] = []
    for x in closes:
        fx = _fnum(x)
        if fx is not None and fx > 0:
            cls.append(fx)
    lp = _fnum(live_px)
    if not cls:
        if lp is None or lp <= 0:
            return None
        cls = [lp]
    elif lp is not None and lp > 0 and abs(lp - cls[-1]) / max(cls[-1], 1e-6) > 1e-5:
        cls[-1] = lp

    close = cls[-1]
    prev = cls[-2] if len(cls) >= 2 else close
    chg = _fnum(live_chg_pct)
    if chg is None:
        chg = ((close / prev - 1.0) * 100.0) if prev > 0 else 0.0

    e12 = _ema_series(cls, 12)
    e20 = _ema_series(cls, 20)[-1]
    e26 = _ema_series(cls, 26)
    e50 = _ema_series(cls, 50)[-1]
    e200 = _ema_series(cls, 200)[-1]
    macd_line = [a - b for a, b in zip(e12, e26)]
    macd_sig = _ema_series(macd_line, 9)
    macd_val = macd_line[-1]
    macd_sig_val = macd_sig[-1]

    rsi14_s = _wilder_rsi_series(cls, 14)
    rsi14 = rsi14_s[-1]
    rsi7 = _wilder_rsi_series(cls, 7)[-1]

    if len(rsi14_s) >= 16:
        k_vals: list[float] = []
        for j in range(len(rsi14_s) - 3, len(rsi14_s)):
            win = rsi14_s[max(0, j - 13) : j + 1]
            lo, hi = min(win), max(win)
            k_vals.append(((rsi14_s[j] - lo) / (hi - lo) * 100.0) if (hi - lo) > 1e-9 else 50.0)
        stoch_k = sum(k_vals) / len(k_vals)
    else:
        stoch_k = 50.0

    bb_win = cls[-20:]
    sma20 = sum(bb_win) / len(bb_win)
    var20 = sum((x - sma20) ** 2 for x in bb_win) / len(bb_win)
    std20 = math.sqrt(var20)
    bb_low = max(0.01, sma20 - 2.0 * std20)
    bb_up = sma20 + 2.0 * std20

    w9 = cls[-9:]
    w26 = cls[-26:]
    w52 = cls[-52:]
    tenkan = (max(w9) + min(w9)) / 2.0
    kijun = (max(w26) + min(w26)) / 2.0
    lead1 = (tenkan + kijun) / 2.0
    lead2 = (max(w52) + min(w52)) / 2.0

    abs_diffs = [abs(cls[i] - cls[i - 1]) for i in range(1, len(cls))]
    atr_val = (_ema_series(abs_diffs, 14)[-1] * 1.28) if abs_diffs else close * 0.028

    if len(cls) >= 16:
        up_sum = sum(max(0.0, cls[i] - cls[i - 1]) for i in range(len(cls) - 14, len(cls)))
        dn_sum = sum(max(0.0, cls[i - 1] - cls[i]) for i in range(len(cls) - 14, len(cls)))
        tot = max(up_sum + dn_sum, 1e-9)
        plus_di = (up_sum / tot) * 50.0
        minus_di = (dn_sum / tot) * 50.0
        adx_val = abs(up_sum - dn_sum) / tot * 50.0
    else:
        adx_val, plus_di, minus_di = 18.0, 20.0, 20.0

    def _perf(bars_back: int) -> float:
        if len(cls) > bars_back and cls[-1 - bars_back] > 0:
            return (close / cls[-1 - bars_back] - 1.0) * 100.0
        return 0.0

    cpc = _fnum(chart_prev_close)
    base_1y = cpc if (cpc is not None and cpc > 0) else (cls[0] if len(cls) >= 180 else None)
    perf_1y = ((close / base_1y - 1.0) * 100.0) if (base_1y and base_1y > 0) else None

    votes = 0
    votes += 1 if close > e20 else -1
    votes += 1 if close > e50 else -1
    votes += 1 if close > e200 else -1
    votes += 1 if macd_val > macd_sig_val else -1
    votes += 1 if rsi14 > 55.0 else (-1 if rsi14 < 45.0 else 0)
    rec_all = (votes / 5.0) * 0.65

    return {
        "close": close,
        "change_pct": chg,
        "rsi": rsi14,
        "rsi7": rsi7,
        "stoch_rsi_k": stoch_k,
        "macd": macd_val,
        "macd_signal": macd_sig_val,
        "adx": adx_val,
        "plus_di": plus_di,
        "minus_di": minus_di,
        "atr": atr_val,
        "ema20": e20,
        "ema50": e50,
        "ema200": e200,
        "bb_lower": bb_low,
        "bb_upper": bb_up,
        "ichimoku_lead1": lead1,
        "ichimoku_lead2": lead2,
        "recommend_all": rec_all,
        "perf_1w_pct": _perf(5),
        "perf_1m_pct": _perf(21),
        "perf_3m_pct": _perf(63),
        "perf_1y_pct": perf_1y,
        "high_52w": max(cls),
        "low_52w": min(cls),
        "spark": [round(float(x), 2) for x in cls[-14:]],
    }


def _score_row(
    row: dict[str, Any],
    regime: MarketRegime,
    xu_1m_pct: float,
    usdtry_rate: float,
    usdtry_1y_change_pct: float,
    equity_try: float,
    risk_per_trade_pct: float,
) -> dict[str, Any]:
    sym = row["symbol"]
    close = max(0.01, float(row["close"]))
    open_px = float(row.get("open") or row.get("open_est") or close)
    change_pct = float(row.get("change_pct") or 0.0)
    submarket = row["submarket"]
    submarket_tr = row["submarket_tr"]
    sector = row["sector"]
    turnover_try = float(row.get("turnover_try") or 0.0)
    mcap_try = float(row.get("market_cap") or 0.0)
    rvol = float(row.get("rvol") or 1.0)
    rsi14 = float(row.get("rsi") if row.get("rsi") is not None else 50.0)
    rsi7 = float(row.get("rsi7") if row.get("rsi7") is not None else rsi14)
    stoch_k = float(row.get("stoch_rsi_k") if row.get("stoch_rsi_k") is not None else 50.0)
    macd = float(row.get("macd") or 0.0)
    macd_sig = float(row.get("macd_signal") or 0.0)
    adx = float(row.get("adx") or 18.0)
    plus_di = float(row.get("plus_di") or 20.0)
    minus_di = float(row.get("minus_di") or 20.0)
    atr_raw = row.get("atr")
    atr_val = float(atr_raw) if (atr_raw and atr_raw > 0) else close * 0.028
    ema20 = float(row.get("ema20") or close)
    ema50 = float(row.get("ema50") or close)
    ema200 = float(row.get("ema200") or close)
    bb_low = float(row.get("bb_lower") or (close * 0.94))
    bb_up = float(row.get("bb_upper") or (close * 1.06))
    lead1 = float(row.get("ichimoku_lead1") or ema50)
    lead2 = float(row.get("ichimoku_lead2") or ema50)
    rec_all = float(row.get("recommend_all") or 0.0)
    perf_w = _fnum(row.get("perf_1w_pct"), 0.0) or 0.0
    perf_1m = _fnum(row.get("perf_1m_pct"), 0.0) or 0.0
    perf_3m = _fnum(row.get("perf_3m_pct"), 0.0) or 0.0
    perf_1y = _fnum(row.get("perf_1y_pct"))
    high_52w = float(row.get("high_52w") or max(close * 1.05, ema200))
    low_52w = float(row.get("low_52w") or min(close * 0.85, ema200))

    cloud_top = max(lead1, lead2)
    cloud_bot = min(lead1, lead2)
    if close > cloud_top:
        ichi_pos = 1
    elif close < cloud_bot:
        ichi_pos = -1
    else:
        ichi_pos = 0

    reasons: list[str] = []
    warnings: list[str] = []

    # 1. Trend (30%)
    trend = 0.0
    trend += 22.0 if close > ema20 else -22.0
    trend += 26.0 if close > ema50 else -26.0
    trend += 22.0 if close > ema200 else -22.0
    trend += 15.0 if ema20 > ema50 else -15.0
    if adx >= 20.0:
        trend += 15.0 if plus_di > minus_di else -15.0
    if ichi_pos == 1:
        trend += 10.0
        reasons.append("Fiyat Ichimoku bulutunun ve ana EMA'ların üzerinde.")
    elif ichi_pos == -1:
        trend -= 10.0
    trend = _clamp(trend, -100.0, 100.0)

    # 2. Momentum (25%)
    mom = 0.0
    if 52.0 <= rsi14 <= 68.0:
        mom += 32.0
        reasons.append(f"RSI(14) {rsi14:.1f} ile sağlıklı yükseliş bölgesinde.")
    elif rsi14 > 75.0:
        mom -= 18.0
        warnings.append(f"RSI(14) {rsi14:.1f} aşırı alım bölgesinde.")
    elif 45.0 <= rsi14 < 52.0:
        mom += 8.0
    elif 32.0 <= rsi14 < 45.0:
        mom -= 24.0
    else:
        mom -= 12.0

    if macd > macd_sig:
        mom += 30.0
        if rsi14 >= 50:
            reasons.append("MACD sinyal çizgisinin üzerinde pozitif ivmede.")
    else:
        mom -= 30.0

    mom += 16.0 if stoch_k > 55 else (-16.0 if stoch_k < 30 else 0.0)
    mom += rec_all * 22.0
    mom = _clamp(mom, -100.0, 100.0)

    # 3. Volume (20%)
    has_vol_data = bool(row.get("has_volume_data", True))
    vol_score = 0.0
    if has_vol_data:
        if rvol >= 1.5 and change_pct > 0:
            vol_score += 60.0
            reasons.append(f"Güçlü hacim patlaması (RVOL {rvol:.2f}x) ile alıcı teyidi.")
        elif rvol >= 1.15 and change_pct > 0:
            vol_score += 30.0
        elif rvol >= 1.5 and change_pct < -1.0:
            vol_score -= 55.0
            warnings.append(f"Yüksek hacimli satış baskısı (RVOL {rvol:.2f}x).")
        elif rvol < 0.7:
            vol_score -= 15.0

        if turnover_try >= 50_000_000:
            vol_score += 20.0
        elif turnover_try < 3_000_000:
            vol_score -= 25.0
    else:
        # When bulk fallback lacks intraday volume (Yahoo Spark), keep volume pillar neutral/conservative
        if mcap_try >= 15_000_000_000 and change_pct > 0.5:
            vol_score += 12.0
        elif change_pct < -2.0:
            vol_score -= 12.0
    vol_score = _clamp(vol_score, -100.0, 100.0)

    # 4. Structure (15%)
    rng52 = max(high_52w - low_52w, 0.01)
    pos52 = (close - low_52w) / rng52
    bb_span = max(bb_up - bb_low, 0.01)
    bb_pos = (close - bb_low) / bb_span
    struct = (pos52 - 0.5) * 80.0 + (bb_pos - 0.5) * 40.0 + (15.0 if close >= open_px else -15.0)
    struct = _clamp(struct, -100.0, 100.0)

    # 5. Relative Strength vs XU100 (10%)
    rs_excess_1m = perf_1m - xu_1m_pct
    rs_excess_1d = change_pct - regime.xu100_change_pct
    rs_score = _clamp(rs_excess_1m * 3.0 + rs_excess_1d * 8.0, -100.0, 100.0)
    if rs_excess_1m >= 5.0:
        reasons.append(f"1 aylık rölatif güç XU100'ün {rs_excess_1m:+.1f}% üzerinde.")

    composite = 0.30 * trend + 0.25 * mom + 0.20 * vol_score + 0.15 * struct + 0.10 * rs_score

    # Safety Guard & Pazar Tier
    safety_risk = False
    safety_note_tr = "Temiz"
    if submarket == "WL":
        composite -= 15.0
        safety_risk = True
        safety_note_tr = "YİP (Yakın İzleme)"
        warnings.append("Yakın İzleme Pazarı (YİP) hissesi — yüksek brüt takas / likidite riski.")
    elif submarket == "PMTP":
        composite -= 10.0
        safety_risk = True
        safety_note_tr = "PÖİP Tek Fiyat"
        warnings.append("Piyasa Öncesi İşlem Platformu (PÖİP) — tek fiyat seans riski.")
    elif has_vol_data and turnover_try < 2_500_000 and submarket != "BYF":
        composite -= 8.0
        safety_risk = True
        safety_note_tr = "Düşük Likidite"
        warnings.append(f"Günlük işlem hacmi düşük (₺{turnover_try / 1e6:.2f}M).")
    elif abs(change_pct) >= 9.6:
        composite -= 8.0
        safety_risk = True
        safety_note_tr = "Tavan/Taban Volatilite"
        warnings.append("Günlük BIST ±%10 tavan/taban marjında ekstrem hareket.")

    composite = round(_clamp(composite, -100.0, 100.0), 1)

    min_buy = regime.min_buy_score
    strong_buy_thr = max(72.0, min_buy + 16.0)
    if (
        composite >= strong_buy_thr
        and submarket not in ("WL", "PMTP")
        and not safety_risk
        and trend >= 35.0
        and mom >= 15.0
        and close > ema20
        and close > ema50
        and rsi14 <= 75.0
    ):
        signal = "STRONG_BUY"
    elif (
        composite >= min_buy
        and submarket not in ("WL", "PMTP")
        and trend >= 5.0
        and rsi14 <= 78.0
        and not (safety_risk and abs(change_pct) >= 9.6)
    ):
        signal = "BUY"
    elif composite <= -60.0:
        signal = "STRONG_SELL"
    elif composite <= -30.0:
        signal = "SELL"
    else:
        signal = "HOLD"

    # Mean-Reversion (TEPKİ AL)
    mr_score = 0.0
    if rsi14 <= 30.0:
        mr_score += 35.0
    elif rsi14 <= 35.0:
        mr_score += 22.0
    if rsi7 <= 22.0:
        mr_score += 25.0
    elif rsi7 <= 30.0:
        mr_score += 15.0
    if stoch_k <= 18.0:
        mr_score += 15.0
    if close <= bb_low * 1.015:
        mr_score += 15.0
    if close >= open_px or change_pct > -0.4:
        mr_score += 10.0
    mr_score = round(_clamp(mr_score, 0.0, 100.0), 0)
    mr_liq_ok = (turnover_try >= 5_000_000) if has_vol_data else (mcap_try >= 1_500_000_000)
    mr_triggered = bool(mr_score >= 60.0 and submarket not in ("WL", "PMTP") and mr_liq_ok)
    mr_target = round(max(ema20, close * 1.055), 2)
    mr_label = "TEPKİ AL" if mr_triggered else ("Dip Takibi" if mr_score >= 40 else "Nötr")
    if mr_triggered:
        reasons.append(f"Aşırı satım tepki kurulumu (Tepki Skoru {int(mr_score)}/100, Hedef ₺{mr_target:.2f}).")

    # ATR Trade Plan
    stop_loss = round(max(0.01, close - 1.8 * atr_val), 2)
    rps = max(close * 0.015, close - stop_loss)
    tp1 = round(close + 2.0 * rps, 2)
    tp2 = round(close + 3.5 * rps, 2)
    stop_pct = round(((close - stop_loss) / close) * 100.0, 2)
    tp1_pct = round(((tp1 - close) / close) * 100.0, 2)
    tp2_pct = round(((tp2 - close) / close) * 100.0, 2)
    risk_budget = equity_try * (risk_per_trade_pct / 100.0) * regime.risk_multiplier
    max_pos_val = equity_try * 0.20
    suggested_shares = max(0, int(min(risk_budget / max(rps, 0.01), max_pos_val / close)))

    # USD Real Return & Inflation Illusion
    price_usd = round(close / max(usdtry_rate, 0.1), 3)
    if perf_1y is not None:
        perf_1y_usd_pct = round(
            (((1.0 + perf_1y / 100.0) / max(0.1, 1.0 + usdtry_1y_change_pct / 100.0)) - 1.0) * 100.0,
            1,
        )
        inflation_illusion = bool(perf_1y > 5.0 and perf_1y_usd_pct < -5.0)
    else:
        perf_1y_usd_pct = None
        inflation_illusion = False

    if inflation_illusion:
        warnings.append(f"Enflasyon İllüzyonu: TL +{perf_1y:.1f}% ancak USD bazında {perf_1y_usd_pct:+.1f}%.")

    # Fundamental Quality Grade + Dividend & Earnings Radar (v6.2)
    pe = _fnum(row.get("pe_ratio"))
    pb = _fnum(row.get("pb_ratio"))
    roe = _fnum(row.get("roe_pct"))
    div_yield = _fnum(row.get("dividend_yield_pct"))
    if div_yield is not None and (div_yield < 0 or div_yield > 80.0):
        div_yield = None
    rev_g = _fnum(row.get("revenue_growth_pct"))
    eps_g = _fnum(row.get("eps_growth_pct"))
    next_earn_ts = _fnum(row.get("next_earnings_ts"))
    next_earnings_date: str | None = None
    days_to_earnings: int | None = None
    if next_earn_ts and next_earn_ts > 1_600_000_000:
        try:
            dt_e = datetime.fromtimestamp(next_earn_ts, tz=ZoneInfo("Europe/Istanbul"))
            now_ist = datetime.now(ZoneInfo("Europe/Istanbul"))
            diff_d = (dt_e.date() - now_ist.date()).days
            if -5 <= diff_d <= 180:
                next_earnings_date = dt_e.strftime("%Y-%m-%d")
                days_to_earnings = diff_d
        except Exception:
            pass

    dividend_star = bool(div_yield is not None and div_yield >= 3.5 and submarket != "BYF")
    earnings_soon = bool(days_to_earnings is not None and 0 <= days_to_earnings <= 21)

    if submarket == "BYF":
        fund_score = None
        fund_grade = "—"
    else:
        fscore = 50.0
        if pe is not None:
            if 0 < pe <= 10.0:
                fscore += 20.0
            elif 10.0 < pe <= 18.0:
                fscore += 10.0
            elif pe > 35.0 or pe < 0:
                fscore -= 18.0
        if pb is not None:
            if 0 < pb <= 1.8:
                fscore += 12.0
            elif pb > 5.0:
                fscore -= 10.0
        if roe is not None:
            if roe >= 25.0:
                fscore += 16.0
            elif roe >= 15.0:
                fscore += 9.0
            elif roe < 0:
                fscore -= 18.0
        if div_yield is not None and div_yield >= 3.0:
            fscore += min(8.0, div_yield * 0.9)
        if rev_g is not None and rev_g >= 35.0:
            fscore += 6.0
        if eps_g is not None and eps_g >= 40.0:
            fscore += 6.0
        fund_score = round(_clamp(fscore, 0.0, 100.0), 0)
        fund_grade = "A" if fund_score >= 76 else ("B" if fund_score >= 60 else ("C" if fund_score >= 42 else "D"))

    if dividend_star and div_yield is not None:
        reasons.append(f"Güçlü temettü verimi (%{div_yield:.1f}).")
    if earnings_soon and days_to_earnings is not None:
        reasons.append(f"Yaklaşan bilanço takvimi ({days_to_earnings} gün kaldı: {next_earnings_date}).")

    return {
        "symbol": sym,
        "name": row["name"],
        "sector": sector,
        "submarket": submarket,
        "submarket_tr": submarket_tr,
        "instrument_type": row["instrument_type"],
        "is_bist30": row["is_bist30"],
        "is_bist100": row["is_bist100"],
        "rank": row["rank"],
        "price": round(close, 2),
        "price_usd": price_usd,
        "change_pct": round(change_pct, 2),
        "perf_1w_pct": round(perf_w, 2),
        "perf_1m_pct": round(perf_1m, 2),
        "perf_3m_pct": round(perf_3m, 2),
        "perf_1y_pct": round(perf_1y, 1) if perf_1y is not None else None,
        "perf_1y_usd_pct": perf_1y_usd_pct,
        "inflation_illusion": inflation_illusion,
        "spark": row.get("spark") if isinstance(row.get("spark"), list) else None,
        "signal": signal,
        "signal_tr": _SIGNAL_TR[signal],
        "composite_score": composite,
        "pillars": {
            "trend": round(trend, 1),
            "momentum": round(mom, 1),
            "volume": round(vol_score, 1),
            "structure": round(struct, 1),
            "relative_strength": round(rs_score, 1),
        },
        "rsi": round(rsi14, 1),
        "rsi7": round(rsi7, 1),
        "stoch_rsi_k": round(stoch_k, 1),
        "rvol": round(rvol, 2),
        "adx": round(adx, 1),
        "atr": round(atr_val, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
        "bb_lower": round(bb_low, 2),
        "bb_upper": round(bb_up, 2),
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "ichimoku_cloud_pos": ichi_pos,
        "above_ema50": bool(close > ema50),
        "above_ema200": bool(close > ema200),
        "turnover_try": round(turnover_try, 0),
        "market_cap": round(mcap_try, 0),
        "pe_ratio": round(pe, 2) if pe is not None else None,
        "pb_ratio": round(pb, 2) if pb is not None else None,
        "roe_pct": round(roe, 1) if roe is not None else None,
        "dividend_yield_pct": round(div_yield, 2) if div_yield is not None else None,
        "dividend_star": dividend_star,
        "next_earnings_date": next_earnings_date,
        "days_to_earnings": days_to_earnings,
        "earnings_soon": earnings_soon,
        "revenue_growth_pct": round(rev_g, 1) if rev_g is not None else None,
        "eps_growth_pct": round(eps_g, 1) if eps_g is not None else None,
        "fund_score": fund_score,
        "fund_grade": fund_grade,
        "safety_risk": safety_risk,
        "safety_note_tr": safety_note_tr,
        "mean_reversion": {
            "score": int(mr_score),
            "triggered": mr_triggered,
            "label_tr": mr_label,
            "target_mean_price": mr_target,
        },
        "trade_plan": {
            "entry_price": round(close, 2),
            "stop_loss": stop_loss,
            "take_profit_1": tp1,
            "take_profit_2": tp2,
            "stop_distance_pct": stop_pct,
            "tp1_gain_pct": tp1_pct,
            "tp2_gain_pct": tp2_pct,
            "suggested_shares": suggested_shares,
        },
        "reasons": reasons[:4],
        "warnings": warnings[:4],
    }


class AllBistScreener:
    """Bulk scanner that fetches and quantitatively scores all ~649 BIST instruments at once."""

    def __init__(self, config: BotConfig = DEFAULT_CONFIG, cache_ttl_seconds: int = 90) -> None:
        self.config = config
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._bulk_lock = threading.Lock()
        self._macro_lock = threading.Lock()
        self._snapshot_init_lock = threading.Lock()
        self._tv_backoff_until: float = 0.0
        self._last_live_rows: tuple[float, list[dict[str, Any]], str] | None = None
        self._snapshot_store_initialized = False

    def get_status(self) -> dict[str, Any]:
        """Return lightweight, non-blocking cache/snapshot readiness info for health checks."""
        cached_items = list(self._cache.values())
        cache_entries = len(cached_items)
        last_rows = self._last_live_rows
        has_live_rows = last_rows is not None and bool(last_rows[1])
        snapshot_age_sec: float | None = None
        if last_rows is not None:
            snapshot_age_sec = round(max(0.0, time.time() - float(last_rows[0])), 1)
        elif cached_items:
            newest_ts = max(float(v[0]) for v in cached_items)
            snapshot_age_sec = round(max(0.0, time.time() - newest_ts), 1)
        return {
            "cache_entries": cache_entries,
            "has_live_rows": has_live_rows,
            "has_cache_or_snapshot": bool(cache_entries > 0 or has_live_rows),
            "snapshot_age_seconds": snapshot_age_sec,
            "tv_backoff_active": time.time() < self._tv_backoff_until,
            "snapshot_store_initialized": self._snapshot_store_initialized,
        }

    def _ensure_snapshot_store(self) -> None:
        if self._snapshot_store_initialized:
            return
        with self._snapshot_init_lock:
            if self._snapshot_store_initialized:
                return
            self._init_snapshot_store()
            self._snapshot_store_initialized = True

    def _init_snapshot_store(self) -> None:
        conn: sqlite3.Connection | None = None
        try:
            self.config.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.config.cache_db_path, timeout=3.0)
            try:
                conn.execute("PRAGMA busy_timeout=3000")
                conn.execute("PRAGMA journal_mode=WAL")
            except Exception:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS screener_live_snapshot (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    saved_at REAL NOT NULL,
                    source TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _save_live_snapshot(self, rows: list[dict[str, Any]], source: str) -> None:
        if len(rows) < 50:
            return
        self._ensure_snapshot_store()
        now = time.time()
        self._last_live_rows = (now, rows, source)
        try:
            with sqlite3.connect(self.config.cache_db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO screener_live_snapshot (id, saved_at, source, payload)
                    VALUES (1, ?, ?, ?)
                    """,
                    (now, source, json.dumps(rows, ensure_ascii=False)),
                )
                conn.commit()
        except Exception:
            pass

    def _load_live_snapshot(self, max_age_sec: float = 86400.0) -> tuple[list[dict[str, Any]], str] | None:
        now = time.time()
        if self._last_live_rows is not None and (now - self._last_live_rows[0]) <= max_age_sec:
            return self._last_live_rows[1], "bist_live_cached"
        try:
            with sqlite3.connect(self.config.cache_db_path) as conn:
                row = conn.execute(
                    "SELECT saved_at, source, payload FROM screener_live_snapshot WHERE id = 1"
                ).fetchone()
            if not row:
                return None
            saved_at, orig_src, payload = row
            if (now - float(saved_at)) > max_age_sec:
                return None
            rows = json.loads(payload)
            if isinstance(rows, list) and len(rows) >= 50:
                self._last_live_rows = (float(saved_at), rows, str(orig_src))
                return rows, "bist_live_cached"
        except Exception:
            pass
        return None

    def _fetch_tv_rows_with_columns(self, columns: list[str]) -> list[dict[str, Any]]:
        r = httpx.post(
            TRADINGVIEW_TURKEY_SCAN_URL,
            headers=_TV_HEADERS,
            json={
                "filter": [{"left": "exchange", "operation": "equal", "right": "BIST"}],
                "options": {"lang": "tr"},
                "markets": ["turkey"],
                "symbols": {"query": {"types": []}, "tickers": []},
                "columns": columns,
                "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
                "range": [0, 1500],
            },
            timeout=10.0,
        )
        r.raise_for_status()
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for idx, item in enumerate(r.json().get("data", []), start=1):
            d = item.get("d", [])
            if len(d) < 10 or not d[0] or d[9] is None:
                continue
            sym = str(d[0]).strip().upper()
            if not sym or sym in seen:
                continue
            seen.add(sym)
            meta: StockInfo | None = STOCK_MAP.get(sym)
            raw_type = str(d[2] or (meta.instrument_type if meta else "stock"))
            raw_sub = str(d[4] or (meta.submarket if meta else "MAIN"))
            sub_code, sub_tr = _map_submarket(raw_sub, raw_type, sym)
            raw_sec = str(d[5] or "")
            sec_tr = meta.sector if meta else _SECTOR_TR.get(raw_sec, raw_sec or "Diğer")
            if sub_code == "BYF" and (not raw_sec or raw_sec == "Miscellaneous"):
                sec_tr = "BYF & Emtia"
            rows.append(
                {
                    "symbol": sym,
                    "name": meta.name if meta else str(d[1] or sym),
                    "sector": sec_tr,
                    "submarket": sub_code,
                    "submarket_tr": sub_tr,
                    "instrument_type": raw_type,
                    "is_bist30": meta.is_bist30 if meta else False,
                    "is_bist100": meta.is_bist100 if meta else (idx <= 100),
                    "rank": meta.rank if meta else idx,
                    "open": _fnum(d[6]),
                    "high": _fnum(d[7]),
                    "low": _fnum(d[8]),
                    "close": _fnum(d[9], 10.0),
                    "change_pct": _fnum(d[10], 0.0),
                    "volume": _fnum(d[11], 0.0),
                    "turnover_try": _fnum(d[12], 0.0),
                    "rvol": _fnum(d[13], 1.0),
                    "market_cap": _fnum(d[14], meta.market_cap if meta else 0.0),
                    "pe_ratio": _fnum(d[15]),
                    "pb_ratio": _fnum(d[16]),
                    "roe_pct": _fnum(d[17]),
                    "rsi": _fnum(d[18], 50.0),
                    "rsi7": _fnum(d[19], _fnum(d[18], 50.0)),
                    "stoch_rsi_k": _fnum(d[20], 50.0),
                    "macd": _fnum(d[21], 0.0),
                    "macd_signal": _fnum(d[22], 0.0),
                    "adx": _fnum(d[23], 18.0),
                    "plus_di": _fnum(d[24], 20.0),
                    "minus_di": _fnum(d[25], 20.0),
                    "atr": _fnum(d[26]),
                    "ema20": _fnum(d[27]),
                    "ema50": _fnum(d[28]),
                    "ema200": _fnum(d[29]),
                    "bb_lower": _fnum(d[30]),
                    "bb_upper": _fnum(d[31]),
                    "ichimoku_lead1": _fnum(d[32]),
                    "ichimoku_lead2": _fnum(d[33]),
                    "recommend_all": _fnum(d[34], 0.0),
                    "perf_1w_pct": _fnum(d[35], 0.0),
                    "perf_1m_pct": _fnum(d[36], 0.0),
                    "perf_3m_pct": _fnum(d[37], 0.0),
                    "perf_1y_pct": _fnum(d[38]),
                    "high_52w": _fnum(d[39]),
                    "low_52w": _fnum(d[40]),
                    "dividend_yield_pct": _fnum(d[41]) if len(d) > 41 else None,
                    "next_earnings_ts": _fnum(d[42]) if len(d) > 42 else None,
                    "revenue_growth_pct": _fnum(d[43]) if len(d) > 43 else None,
                    "eps_growth_pct": _fnum(d[44]) if len(d) > 44 else None,
                    "has_volume_data": True,
                }
            )
        return rows

    def _fetch_live_bulk_rows(self) -> list[dict[str, Any]]:
        try:
            return self._fetch_tv_rows_with_columns(BULK_COLUMNS)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                return self._fetch_tv_rows_with_columns(_CORE_BULK_COLUMNS)
            raise

    def _fetch_yahoo_spark_bulk_rows(self) -> list[dict[str, Any]]:
        """Fetch real 1y daily closes + live prices for all ~649 BIST symbols via Yahoo v8 spark (~1-2s)."""
        stocks = list(BIST_STOCKS)
        chunks = [stocks[i : i + 20] for i in range(0, len(stocks), 20)]

        def _fetch_chunk(idx_chunk: tuple[int, list[StockInfo]]) -> dict[str, Any]:
            idx, ch = idx_chunk
            sym_param = ",".join(f"{s.symbol}.IS" for s in ch)
            for offset in range(len(YAHOO_SPARK_HOSTS)):
                host = YAHOO_SPARK_HOSTS[(idx + offset) % len(YAHOO_SPARK_HOSTS)]
                url = f"https://{host}/v8/finance/spark?symbols={sym_param}&range=1y&interval=1d"
                try:
                    resp = httpx.get(url, headers=_YAHOO_HEADERS, timeout=6.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, dict):
                            return data
                except Exception:
                    continue
            return {}

        merged: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for part in pool.map(_fetch_chunk, enumerate(chunks)):
                merged.update(part)

        rows: list[dict[str, Any]] = []
        for s in stocks:
            item = merged.get(f"{s.symbol}.IS")
            if not isinstance(item, dict):
                continue
            ind = _compute_spark_indicators(
                closes=item.get("close") or [],
                live_px=item.get("fulldayPrice"),
                live_chg_pct=item.get("fulldayChangePercent"),
                chart_prev_close=item.get("chartPreviousClose"),
            )
            if not ind:
                continue
            close_px = ind["close"]
            chg_pct = ind["change_pct"]
            open_est = round(close_px / max(0.05, 1.0 + chg_pct / 100.0), 4)
            rows.append(
                {
                    "symbol": s.symbol,
                    "name": s.name,
                    "sector": s.sector,
                    "submarket": s.submarket,
                    "submarket_tr": s.submarket_tr,
                    "instrument_type": s.instrument_type,
                    "is_bist30": s.is_bist30,
                    "is_bist100": s.is_bist100,
                    "rank": s.rank,
                    "open": None,
                    "high": None,
                    "low": None,
                    "close": close_px,
                    "change_pct": chg_pct,
                    "volume": 0.0,
                    "turnover_try": 0.0,
                    "rvol": 1.0,
                    "market_cap": s.market_cap or 0.0,
                    "pe_ratio": None,
                    "pb_ratio": None,
                    "roe_pct": None,
                    "rsi": ind["rsi"],
                    "rsi7": ind["rsi7"],
                    "stoch_rsi_k": ind["stoch_rsi_k"],
                    "macd": ind["macd"],
                    "macd_signal": ind["macd_signal"],
                    "adx": ind["adx"],
                    "plus_di": ind["plus_di"],
                    "minus_di": ind["minus_di"],
                    "atr": ind["atr"],
                    "ema20": ind["ema20"],
                    "ema50": ind["ema50"],
                    "ema200": ind["ema200"],
                    "bb_lower": ind["bb_lower"],
                    "bb_upper": ind["bb_upper"],
                    "ichimoku_lead1": ind["ichimoku_lead1"],
                    "ichimoku_lead2": ind["ichimoku_lead2"],
                    "recommend_all": ind["recommend_all"],
                    "perf_1w_pct": ind["perf_1w_pct"],
                    "perf_1m_pct": ind["perf_1m_pct"],
                    "perf_3m_pct": ind["perf_3m_pct"],
                    "perf_1y_pct": ind["perf_1y_pct"],
                    "high_52w": ind["high_52w"],
                    "low_52w": ind["low_52w"],
                    "spark": ind.get("spark"),
                    "dividend_yield_pct": None,
                    "next_earnings_ts": None,
                    "revenue_growth_pct": None,
                    "eps_growth_pct": None,
                    "has_volume_data": False,
                    "open_est": open_est,
                }
            )
        return rows

    def _fetch_best_live_bulk_rows(self) -> tuple[list[dict[str, Any]], str]:
        """Multi-source real BIST bulk fetcher: TradingView -> Yahoo Spark -> SQLite live snapshot."""
        now = time.time()
        with self._bulk_lock:
            # 1. Primary: TradingView BIST bulk scanner (skip during 5m backoff after 403/429/error)
            if now >= self._tv_backoff_until:
                try:
                    tv_rows = self._fetch_live_bulk_rows()
                    if len(tv_rows) >= 50:
                        self._save_live_snapshot(tv_rows, "bist_live_bulk")
                        self._raw_bar_cache = (time.time(), {r["symbol"]: r for r in tv_rows})
                        return tv_rows, "bist_live_bulk"
                except Exception:
                    # Cloud IPs (e.g. Render) may get blocked/rate-limited by TradingView; back off 5m
                    self._tv_backoff_until = time.time() + 300.0

            # 2. Secondary: Yahoo Finance v8 Spark bulk (all ~649 real BIST prices in ~1.1s)
            try:
                yh_rows = self._fetch_yahoo_spark_bulk_rows()
                if len(yh_rows) >= 50:
                    self._save_live_snapshot(yh_rows, "bist_live_yahoo")
                    self._raw_bar_cache = (time.time(), {r["symbol"]: r for r in yh_rows})
                    return yh_rows, "bist_live_yahoo"
            except Exception:
                pass

            # 3. Tertiary: Last-known-good persisted real snapshot (never fake MD5 prices if real data existed!)
            snap = self._load_live_snapshot(max_age_sec=86400.0)
            if snap is not None:
                rows_cached, src_cached = snap
                self._raw_bar_cache = (time.time(), {r["symbol"]: r for r in rows_cached})
                return rows_cached, src_cached

            return [], "demo_bulk_fallback"

    def _build_demo_bulk_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        now_epoch = time.time()
        for s in BIST_STOCKS:
            h = int(hashlib.md5(s.symbol.encode("utf-8")).hexdigest()[:8], 16)
            u1 = (h % 1000) / 1000.0
            u2 = ((h // 1000) % 1000) / 1000.0
            close = round(12.0 + (u1 ** 1.4) * 420.0, 2)
            chg = round((u2 - 0.48) * 9.0, 2)
            rsi14 = round(22.0 + ((h >> 6) % 58), 1)
            macd = round((rsi14 - 49.0) * 0.14, 3)
            ema20 = round(close * (1.0 + (49.0 - rsi14) * 0.0028), 2)
            ema50 = round(close * (1.0 + (48.0 - rsi14) * 0.0045), 2)
            ema200 = round(close * (1.0 + (47.0 - rsi14) * 0.0065), 2)
            atr = round(close * (0.02 + u1 * 0.025), 2)
            demo_div = None if s.submarket == "BYF" else (round(1.5 + u2 * 8.5, 2) if (h % 3 == 0) else round(u2 * 2.2, 2))
            demo_earn_ts = None if s.submarket == "BYF" else (now_epoch + ((h % 45) + 2) * 86400.0)
            rows.append(
                {
                    "symbol": s.symbol,
                    "name": s.name,
                    "sector": s.sector,
                    "submarket": s.submarket,
                    "submarket_tr": s.submarket_tr,
                    "instrument_type": s.instrument_type,
                    "is_bist30": s.is_bist30,
                    "is_bist100": s.is_bist100,
                    "rank": s.rank,
                    "open": round(close / (1.0 + chg / 100.0), 2),
                    "high": round(close * 1.015, 2),
                    "low": round(close * 0.985, 2),
                    "close": close,
                    "change_pct": chg,
                    "volume": int(200_000 + u1 * 18_000_000),
                    "turnover_try": round((8_000_000 + u1 * 800_000_000) if s.submarket not in ("WL", "PMTP") else 1_200_000, 0),
                    "rvol": round(0.6 + u2 * 1.8, 2),
                    "market_cap": s.market_cap or round(500_000_000 + u1 * 50_000_000_000, 0),
                    "pe_ratio": None if s.submarket == "BYF" else round(4.5 + u1 * 26.0, 2),
                    "pb_ratio": None if s.submarket == "BYF" else round(0.6 + u2 * 4.2, 2),
                    "roe_pct": None if s.submarket == "BYF" else round(-4.0 + u1 * 38.0, 1),
                    "rsi": rsi14,
                    "rsi7": round(_clamp(rsi14 + (chg * 1.4), 10.0, 90.0), 1),
                    "stoch_rsi_k": round(_clamp(rsi14 * 1.15 - 8.0, 2.0, 98.0), 1),
                    "macd": macd,
                    "macd_signal": round(macd * 0.72, 3),
                    "adx": round(14.0 + u1 * 24.0, 1),
                    "plus_di": 26.0 if rsi14 >= 50 else 16.0,
                    "minus_di": 15.0 if rsi14 >= 50 else 27.0,
                    "atr": atr,
                    "ema20": ema20,
                    "ema50": ema50,
                    "ema200": ema200,
                    "bb_lower": round(ema20 * 0.93, 2),
                    "bb_upper": round(ema20 * 1.07, 2),
                    "ichimoku_lead1": ema50,
                    "ichimoku_lead2": ema200,
                    "recommend_all": round((rsi14 - 50.0) / 50.0, 2),
                    "perf_1w_pct": round(chg * 1.8, 2),
                    "perf_1m_pct": round((rsi14 - 47.0) * 0.65, 2),
                    "perf_3m_pct": round((rsi14 - 46.0) * 1.1, 2),
                    "perf_1y_pct": round(-18.0 + u1 * 95.0, 1),
                    "high_52w": round(close * (1.04 + u2 * 0.45), 2),
                    "low_52w": round(close * (0.55 + u1 * 0.3), 2),
                    "dividend_yield_pct": demo_div,
                    "next_earnings_ts": demo_earn_ts,
                    "revenue_growth_pct": None if s.submarket == "BYF" else round(-5.0 + u1 * 85.0, 1),
                    "eps_growth_pct": None if s.submarket == "BYF" else round(-15.0 + u2 * 140.0, 1),
                }
            )
        return rows

    def _fetch_live_macro_yahoo(self) -> dict[str, Any]:
        """Fast Yahoo v8 spark fallback for live XU100 and USD/TRY (~150ms)."""
        out: dict[str, Any] = {}
        for host in YAHOO_SPARK_HOSTS:
            try:
                url = f"https://{host}/v8/finance/spark?symbols=XU100.IS,TRY=X&range=5d&interval=1d"
                r = httpx.get(url, headers=_YAHOO_HEADERS, timeout=4.0)
                if r.status_code != 200:
                    continue
                payload = r.json()
                for ysym, key in (("XU100.IS", "xu100"), ("TRY=X", "usdtry")):
                    item = payload.get(ysym)
                    if not isinstance(item, dict):
                        continue
                    cls = [_fnum(c) for c in (item.get("close") or [])]
                    cls = [c for c in cls if c is not None and c > 0]
                    px = _fnum(item.get("fulldayPrice")) or (cls[-1] if cls else None)
                    if px is None or px <= 0:
                        continue
                    chg = _fnum(item.get("fulldayChangePercent"))
                    if chg is None and len(cls) >= 2 and cls[-2] > 0:
                        chg = (px / cls[-2] - 1.0) * 100.0
                    out[key] = {
                        "close": px,
                        "change_pct": chg or 0.0,
                        "open": None,
                        "high": None,
                        "low": None,
                        "volume": 0.0,
                    }
                if out:
                    return out
            except Exception:
                continue
        return out

    def _fetch_live_macro_raw(self) -> dict[str, Any]:
        """Fetch real-time BIST:XU100 and FX:USDTRY concurrently (TradingView + Yahoo fallback)."""
        out: dict[str, Any] = {"xu100": None, "usdtry": None}
        now = time.time()

        def _get_xu() -> dict[str, Any] | None:
            r = httpx.post(
                TRADINGVIEW_TURKEY_SCAN_URL,
                headers=_TV_HEADERS,
                json={
                    "symbols": {"tickers": ["BIST:XU100"], "query": {"types": []}},
                    "columns": ["name", "close", "change", "open", "high", "low", "volume"],
                },
                timeout=5.0,
            )
            r.raise_for_status()
            rows = r.json().get("data") or []
            if rows and len(rows[0].get("d", [])) >= 6 and rows[0]["d"][1] is not None:
                d = rows[0]["d"]
                return {
                    "close": _fnum(d[1]),
                    "change_pct": _fnum(d[2], 0.0),
                    "open": _fnum(d[3]),
                    "high": _fnum(d[4]),
                    "low": _fnum(d[5]),
                    "volume": _fnum(d[6], 0.0),
                }
            return None

        def _get_fx() -> dict[str, Any] | None:
            r = httpx.post(
                TRADINGVIEW_FOREX_SCAN_URL,
                headers=_TV_HEADERS,
                json={
                    "symbols": {"tickers": ["FX:USDTRY", "FX_IDC:USDTRY"], "query": {"types": []}},
                    "columns": ["name", "close", "change", "open", "high", "low"],
                },
                timeout=5.0,
            )
            r.raise_for_status()
            rows = r.json().get("data") or []
            for item in rows:
                d = item.get("d") or []
                if len(d) >= 2 and d[1] is not None:
                    return {
                        "close": _fnum(d[1]),
                        "change_pct": _fnum(d[2], 0.0),
                        "open": _fnum(d[3]),
                        "high": _fnum(d[4]),
                        "low": _fnum(d[5]),
                    }
            return None

        if now >= self._tv_backoff_until:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_xu = pool.submit(_get_xu)
                f_fx = pool.submit(_get_fx)
                try:
                    out["xu100"] = f_xu.result()
                except Exception:
                    out["xu100"] = None
                try:
                    out["usdtry"] = f_fx.result()
                except Exception:
                    out["usdtry"] = None

        if not out.get("xu100") or not out.get("usdtry"):
            yh_macro = self._fetch_live_macro_yahoo()
            if not out.get("xu100") and yh_macro.get("xu100"):
                out["xu100"] = yh_macro["xu100"]
            if not out.get("usdtry") and yh_macro.get("usdtry"):
                out["usdtry"] = yh_macro["usdtry"]
        return out

    def get_live_macro(self, force_refresh: bool = False) -> dict[str, Any]:
        """Return live XU100 & USDTRY quotes cached for 12s when open (60s closed)."""
        now = time.time()
        ttl = 12 if _is_bist_session_open() else 60
        cached = getattr(self, "_macro_cache", None)
        if not force_refresh and cached is not None and (now - cached[0] < ttl):
            return cached[1]
        if force_refresh and cached is not None and (now - cached[0] < 8) and cached[1].get("xu100"):
            return cached[1]
        with self._macro_lock:
            cached = getattr(self, "_macro_cache", None)
            now = time.time()
            if cached is not None and (now - cached[0] < (8 if force_refresh else ttl)) and cached[1].get("xu100"):
                return cached[1]
            data = self._fetch_live_macro_raw()
            if cached and (not data.get("xu100") or not data.get("usdtry")):
                if not data.get("xu100"):
                    data["xu100"] = cached[1].get("xu100")
                if not data.get("usdtry"):
                    data["usdtry"] = cached[1].get("usdtry")
            self._macro_cache = (time.time(), data)
            return data

    def patch_benchmark_with_live(
        self,
        df: Any,
        source: str,
        force_refresh: bool = False,
    ) -> tuple[Any, str]:
        """Patch today's live BIST:XU100 candle onto XU100 daily DataFrame."""
        if df is None or df.empty:
            return df, source
        macro = self.get_live_macro(force_refresh=force_refresh)
        xu = macro.get("xu100")
        if not xu or not xu.get("close"):
            return df, source

        import pandas as pd

        out = df.copy()
        close_px = float(xu["close"])
        open_px = float(xu.get("open") or close_px)
        high_px = float(xu.get("high") or max(open_px, close_px))
        low_px = float(xu.get("low") or min(open_px, close_px))
        vol = int(xu.get("volume") or out["Volume"].iloc[-1])

        if "demo" in source:
            last_c = float(out["Close"].iloc[-1]) or close_px
            ratio = close_px / max(1e-6, last_c)
            for col in ("Open", "High", "Low", "Close"):
                out[col] = out[col] * ratio

        today_date = datetime.now(ZoneInfo("Europe/Istanbul")).date()
        last_ts = pd.Timestamp(out.index[-1])
        if last_ts.date() == today_date:
            if xu.get("open") is not None:
                out.iloc[-1, out.columns.get_loc("Open")] = open_px
            out.iloc[-1, out.columns.get_loc("High")] = max(float(out.iloc[-1]["High"]), high_px)
            out.iloc[-1, out.columns.get_loc("Low")] = min(float(out.iloc[-1]["Low"]), low_px)
            out.iloc[-1, out.columns.get_loc("Close")] = close_px
            if xu.get("volume") and vol > 0:
                out.iloc[-1, out.columns.get_loc("Volume")] = vol
        elif last_ts.date() < today_date:
            new_ts = pd.Timestamp(today_date, tz=last_ts.tzinfo)
            new_row = pd.DataFrame(
                {"Open": [open_px], "High": [high_px], "Low": [low_px], "Close": [close_px], "Volume": [vol]},
                index=[new_ts],
            )
            out = pd.concat([out, new_row])

        new_src = source if "bist_live" in source else f"{source}+bist_live"
        return out, new_src

    def patch_usdtry_with_live(self, usd_df: Any, force_refresh: bool = False) -> Any:
        """Patch today's live FX:USDTRY rate onto historical USD/TRY DataFrame."""
        import pandas as pd

        macro = self.get_live_macro(force_refresh=force_refresh)
        fx = macro.get("usdtry")
        if not fx or not fx.get("close"):
            return usd_df

        close_px = float(fx["close"])
        open_px = float(fx.get("open") or close_px)
        high_px = float(fx.get("high") or max(open_px, close_px))
        low_px = float(fx.get("low") or min(open_px, close_px))
        today_date = datetime.now(ZoneInfo("Europe/Istanbul")).date()

        if usd_df is None or usd_df.empty:
            return pd.DataFrame(
                {"Open": [open_px], "High": [high_px], "Low": [low_px], "Close": [close_px], "Volume": [0]},
                index=[pd.Timestamp(today_date)],
            )

        out = usd_df.copy()
        last_ts = pd.Timestamp(out.index[-1])
        if last_ts.date() == today_date:
            if fx.get("open") is not None:
                out.iloc[-1, out.columns.get_loc("Open")] = open_px
            out.iloc[-1, out.columns.get_loc("High")] = max(float(out.iloc[-1]["High"]), high_px)
            out.iloc[-1, out.columns.get_loc("Low")] = min(float(out.iloc[-1]["Low"]), low_px)
            out.iloc[-1, out.columns.get_loc("Close")] = close_px
        elif last_ts.date() < today_date:
            new_ts = pd.Timestamp(today_date, tz=last_ts.tzinfo)
            new_row = pd.DataFrame(
                {"Open": [open_px], "High": [high_px], "Low": [low_px], "Close": [close_px], "Volume": [0]},
                index=[new_ts],
            )
            out = pd.concat([out, new_row])
        return out

    def screen_all(
        self,
        equity_try: float = 250_000.0,
        risk_per_trade_pct: float = 1.0,
        force_refresh: bool = False,
        demo: bool = False,
    ) -> dict[str, Any]:
        market_open = _is_bist_session_open()
        eff_ttl = min(self.cache_ttl_seconds, 15 if market_open else 120)
        cache_key = f"{'demo' if demo else 'live'}:{round(equity_try, 0)}:{risk_per_trade_pct}"
        now = time.time()
        if cache_key in self._cache:
            ts, payload = self._cache[cache_key]
            cached_is_demo_fallback = (not demo) and ("demo" in str(payload.get("source") or ""))
            # Never keep a demo fallback cached for long; always allow quick retry to real live data
            effective_age_limit = 8.0 if cached_is_demo_fallback else eff_ttl
            min_force_cooldown = 0.0 if cached_is_demo_fallback else (8.0 if market_open else 30.0)
            if (not force_refresh and (now - ts < effective_age_limit)) or (
                force_refresh and not demo and (now - ts < min_force_cooldown)
            ):
                return payload

        prov = DemoMarketDataProvider() if demo else YahooFinanceProvider(config=self.config, allow_demo_fallback=True)
        usd_df = None

        if demo:
            bench_res = prov.get_benchmark(timeframe="1d", period="1y", force_refresh=force_refresh)
            bench_df = bench_res.df
            raw_rows = self._build_demo_bulk_rows()
            source = "demo_bulk"
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                f_bench = pool.submit(prov.get_benchmark, timeframe="1d", period="1y", force_refresh=False)
                f_usd = pool.submit(fetch_usdtry, prov, period="1y", force_refresh=False)
                f_macro = pool.submit(self.get_live_macro, force_refresh=force_refresh)
                f_rows = pool.submit(self._fetch_best_live_bulk_rows)

                bench_res = f_bench.result()
                bench_df = bench_res.df
                try:
                    usd_df = f_usd.result()
                except Exception:
                    usd_df = None
                try:
                    f_macro.result()
                except Exception:
                    pass
                try:
                    raw_rows, source = f_rows.result()
                except Exception:
                    raw_rows, source = [], "demo_bulk_fallback"

            bench_df, _ = self.patch_benchmark_with_live(bench_df, bench_res.source, force_refresh=False)
            usd_df = self.patch_usdtry_with_live(usd_df, force_refresh=False)

            if len(raw_rows) < 50:
                source = "demo_bulk_fallback"
                raw_rows = self._build_demo_bulk_rows()

        regime = evaluate_market_regime(bench_df)
        xu_1m_pct = 0.0
        if len(bench_df) > 21:
            xu_1m_pct = float((bench_df["Close"].iloc[-1] / bench_df["Close"].iloc[-22] - 1.0) * 100.0)

        usdtry_rate = 51.07
        usdtry_1y_chg = 42.0
        xu_usd_dict = None
        if not demo and usd_df is not None and not usd_df.empty:
            try:
                usdtry_rate = float(usd_df["Close"].iloc[-1])
                if len(usd_df) > 1:
                    usdtry_1y_chg = float((usd_df["Close"].iloc[-1] / usd_df["Close"].iloc[0] - 1.0) * 100.0)
                xu_usd = compute_usd_analysis(bench_df, usd_df)
                if xu_usd:
                    xu_usd_dict = xu_usd.to_dict()
            except Exception:
                pass
        if xu_usd_dict is None:
            xu_usd_dict = {
                "price_try": round(regime.xu100_close, 2),
                "price_usd": round(regime.xu100_close / max(usdtry_rate, 0.1), 2),
                "usdtry_rate": round(usdtry_rate, 4),
                "change_60d_usd_pct": 0.0,
                "change_1y_usd_pct": 0.0,
                "inflation_illusion": False,
                "usd_trend_label_tr": "Dolar Bazlı Nötr",
            }

        scored_items = [
            _score_row(
                r,
                regime=regime,
                xu_1m_pct=xu_1m_pct,
                usdtry_rate=usdtry_rate,
                usdtry_1y_change_pct=usdtry_1y_chg,
                equity_try=equity_try,
                risk_per_trade_pct=risk_per_trade_pct,
            )
            for r in raw_rows
        ]
        from bist_bot.strategy.pair_alpha import enrich_items_with_pair_alpha
        from bist_bot.ml.cross_sectional_ranker import enrich_items_with_cross_sectional_alpha
        scored_items = enrich_items_with_pair_alpha(scored_items)
        scored_items = enrich_items_with_cross_sectional_alpha(scored_items)
        scored_items.sort(key=lambda x: (-x["composite_score"], x["rank"]))

        n = max(1, len(scored_items))
        advancing = sum(1 for x in scored_items if x["change_pct"] > 0.1)
        declining = sum(1 for x in scored_items if x["change_pct"] < -0.1)
        unchanged = len(scored_items) - advancing - declining
        above_ema50 = sum(1 for x in scored_items if x["above_ema50"])
        above_ema200 = sum(1 for x in scored_items if x["above_ema200"])
        avg_rsi = round(sum(x["rsi"] for x in scored_items) / n, 1)
        total_turnover = round(sum(x["turnover_try"] for x in scored_items), 0)

        by_submarket: dict[str, int] = {}
        for x in scored_items:
            by_submarket[x["submarket"]] = by_submarket.get(x["submarket"], 0) + 1

        counts = {
            "TOTAL": len(scored_items),
            "STRONG_BUY": sum(1 for x in scored_items if x["signal"] == "STRONG_BUY"),
            "BUY": sum(1 for x in scored_items if x["signal"] == "BUY"),
            "HOLD": sum(1 for x in scored_items if x["signal"] == "HOLD"),
            "SELL": sum(1 for x in scored_items if x["signal"] == "SELL"),
            "STRONG_SELL": sum(1 for x in scored_items if x["signal"] == "STRONG_SELL"),
            "MEAN_REVERSION": sum(1 for x in scored_items if x["mean_reversion"]["triggered"]),
            "INFLATION_ILLUSION": sum(1 for x in scored_items if x["inflation_illusion"]),
            "by_submarket": by_submarket,
            "by_tier": {
                "all": len(scored_items),
                "bist30": sum(1 for x in scored_items if x["is_bist30"]),
                "bist100": sum(1 for x in scored_items if x["is_bist100"]),
            },
        }

        sec_buckets: dict[str, list[dict[str, Any]]] = {}
        for x in scored_items:
            sec_buckets.setdefault(x["sector"], []).append(x)
        sectors_summary: list[dict[str, Any]] = []
        for sec, bucket in sec_buckets.items():
            cnt_b = len(bucket)
            leader = max(bucket, key=lambda item: item["change_pct"])
            avg_chg = round(sum(i["change_pct"] for i in bucket) / cnt_b, 2)
            avg_sc = round(sum(i["composite_score"] for i in bucket) / cnt_b, 1)
            avg_1w = round(sum(float(i.get("perf_1w_pct") or 0.0) for i in bucket) / cnt_b, 2)
            avg_1m = round(sum(float(i.get("perf_1m_pct") or 0.0) for i in bucket) / cnt_b, 2)
            avg_rvol = round(sum(float(i.get("rvol") or 1.0) for i in bucket) / cnt_b, 2)
            tot_turn = round(sum(float(i.get("turnover_try") or 0.0) for i in bucket), 0)
            adv_b = sum(1 for i in bucket if i["change_pct"] > 0.1)
            dec_b = sum(1 for i in bucket if i["change_pct"] < -0.1)
            adv_pct = (adv_b / cnt_b) * 100.0
            rs_1m = round(avg_1m - xu_1m_pct, 2)

            # Institutional Smart Money Flow & Rotation Score (0..100)
            w_comp = _clamp(50.0 + avg_1w * 4.5, 0.0, 100.0)
            rs_comp = _clamp(50.0 + rs_1m * 2.8, 0.0, 100.0)
            vol_comp = _clamp((avg_rvol - 0.5) * 62.0, 0.0, 100.0)
            mf_score = round(_clamp(0.35 * w_comp + 0.25 * rs_comp + 0.25 * vol_comp + 0.15 * adv_pct, 0.0, 100.0), 1)

            # Classic RRG-inspired 4-quadrant rotation classification
            if rs_1m >= 0.0 and avg_1w >= 0.3:
                rot_phase, rot_tr = "LEADING", "🚀 Lider (Para Girişi)"
            elif rs_1m < 0.0 and (avg_1w >= 0.5 or (avg_chg > 0.4 and avg_rvol >= 1.1)):
                rot_phase, rot_tr = "IMPROVING", "📈 Güçleniyor (Erken Rotasyon)"
            elif rs_1m >= 0.0 and avg_1w < 0.3:
                rot_phase, rot_tr = "WEAKENING", "⚠️ Zayıflıyor (Kâr Satışı)"
            else:
                rot_phase, rot_tr = "LAGGING", "🔻 Geride (Para Çıkışı)"

            sectors_summary.append(
                {
                    "sector": sec,
                    "count": cnt_b,
                    "avg_change_pct": avg_chg,
                    "avg_perf_1w_pct": avg_1w,
                    "avg_perf_1m_pct": avg_1m,
                    "avg_rvol": avg_rvol,
                    "rs_vs_xu100_1m": rs_1m,
                    "money_flow_score": mf_score,
                    "rotation_phase": rot_phase,
                    "rotation_phase_tr": rot_tr,
                    "avg_score": avg_sc,
                    "advancing": adv_b,
                    "declining": dec_b,
                    "mr_count": sum(1 for i in bucket if i["mean_reversion"]["triggered"]),
                    "top_symbol": leader["symbol"],
                    "top_change_pct": leader["change_pct"],
                    "total_turnover_try": tot_turn,
                    "total_mcap_try": round(sum(i["market_cap"] for i in bucket), 0),
                }
            )
        sectors_summary.sort(key=lambda s: (s["money_flow_score"], s["avg_change_pct"]), reverse=True)

        refresh_interval = 12 if market_open else 120
        payload = {
            "total_count": len(scored_items),
            "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S TRT"),
            "as_of_epoch": int(now),
            "market_open": market_open,
            "refresh_interval_sec": refresh_interval,
            "source": source,
            "usdtry_rate": round(usdtry_rate, 4),
            "usdtry_1y_change_pct": round(usdtry_1y_chg, 2),
            "regime": regime.to_dict(),
            "xu100_usd": xu_usd_dict,
            "full_breadth": {
                "total": len(scored_items),
                "advancing": advancing,
                "unchanged": unchanged,
                "declining": declining,
                "pct_advancing": round((advancing / n) * 100.0, 1),
                "pct_above_ema50": round((above_ema50 / n) * 100.0, 1),
                "pct_above_ema200": round((above_ema200 / n) * 100.0, 1),
                "avg_rsi": avg_rsi,
                "total_turnover_try": total_turnover,
            },
            "counts": counts,
            "sectors": sectors_summary,
            "items": scored_items,
        }
        self._cache[cache_key] = (now, payload)
        return payload

    def screen_ticks(
        self,
        equity_try: float = 250_000.0,
        risk_per_trade_pct: float = 1.0,
        force_refresh: bool = False,
        demo: bool = False,
    ) -> dict[str, Any]:
        """Lightweight real-time tick map (~8KB gzipped) for 12s background polling."""
        data = self.screen_all(
            equity_try=equity_try,
            risk_per_trade_pct=risk_per_trade_pct,
            force_refresh=force_refresh,
            demo=demo,
        )
        ticks = {
            x["symbol"]: [
                x["price"],
                x["price_usd"],
                x["change_pct"],
                x["composite_score"],
                x["signal"],
                x["signal_tr"],
                x["rsi"],
                1 if x["mean_reversion"]["triggered"] else 0,
            ]
            for x in data["items"]
        }
        return {
            "total_count": data["total_count"],
            "as_of": data["as_of"],
            "as_of_epoch": data["as_of_epoch"],
            "market_open": data["market_open"],
            "refresh_interval_sec": data["refresh_interval_sec"],
            "source": data["source"],
            "usdtry_rate": data["usdtry_rate"],
            "regime": data["regime"],
            "full_breadth": data["full_breadth"],
            "counts": data["counts"],
            "ticks": ticks,
        }

    def get_live_bar(self, symbol: str, force_refresh: bool = False) -> dict[str, Any] | None:
        """Return real-time BIST OHLCV bar for any symbol from multi-source bulk scanner (12s TTL when open)."""
        now = time.time()
        ttl = 12 if _is_bist_session_open() else 60
        raw_cache = getattr(self, "_raw_bar_cache", None)
        min_refresh_gap = 8.0 if _is_bist_session_open() else 30.0
        needs_fetch = (
            raw_cache is None
            or not raw_cache[1]
            or (now - raw_cache[0] > ttl)
            or (force_refresh and (now - raw_cache[0] >= min_refresh_gap))
        )
        if needs_fetch:
            try:
                rows, _ = self._fetch_best_live_bulk_rows()
                if rows:
                    bar_map = {r["symbol"]: r for r in rows}
                    self._raw_bar_cache = (time.time(), bar_map)
                else:
                    bar_map = raw_cache[1] if raw_cache else {}
            except Exception:
                bar_map = raw_cache[1] if raw_cache else {}
        else:
            bar_map = raw_cache[1]
        return bar_map.get(symbol.strip().upper())

    def get_live_quote_summary(
        self,
        symbol: str,
        equity_try: float = 250_000.0,
        risk_per_trade_pct: float = 1.0,
        force_refresh: bool = True,
    ) -> dict[str, Any] | None:
        """Fast real-time single-stock quote & trade plan update (~10ms cached / ~200ms live)."""
        clean = symbol.strip().upper()
        bar = self.get_live_bar(clean, force_refresh=force_refresh)
        if not bar or not bar.get("close"):
            return None
        macro = self.get_live_macro(force_refresh=force_refresh)
        fx_rate = float((macro.get("usdtry") or {}).get("close") or 51.07)
        xu = macro.get("xu100") or {}

        # Reuse latest regime from cache if present, else synthesize minimal regime
        cached_regime = None
        for _, (_, pl) in self._cache.items():
            if "regime" in pl:
                reg_d = pl["regime"]
                cached_regime = MarketRegime(**reg_d)
                break
        if cached_regime is None:
            cached_regime = evaluate_market_regime(None)
        if xu.get("close"):
            cached_regime.xu100_close = float(xu["close"])
            cached_regime.xu100_change_pct = float(xu.get("change_pct") or cached_regime.xu100_change_pct)

        scored = _score_row(
            bar,
            regime=cached_regime,
            xu_1m_pct=0.0,
            usdtry_rate=fx_rate,
            usdtry_1y_change_pct=42.0,
            equity_try=equity_try,
            risk_per_trade_pct=risk_per_trade_pct,
        )
        return {
            "symbol": clean,
            "price": scored["price"],
            "price_usd": scored["price_usd"],
            "open": round(float(bar.get("open") or bar.get("open_est") or bar["close"]), 2),
            "high": round(float(bar.get("high") or bar["close"]), 2),
            "low": round(float(bar.get("low") or bar["close"]), 2),
            "volume": int(bar.get("volume") or 0),
            "change_pct": scored["change_pct"],
            "signal": scored["signal"],
            "signal_tr": scored["signal_tr"],
            "composite_score": scored["composite_score"],
            "rsi": scored["rsi"],
            "trade_plan": scored["trade_plan"],
            "usdtry_rate": round(fx_rate, 4),
            "xu100_close": round(float(xu.get("close") or cached_regime.xu100_close), 2),
            "xu100_change_pct": round(float(xu.get("change_pct") or cached_regime.xu100_change_pct), 2),
            "market_open": _is_bist_session_open(),
            "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S TRT"),
            "as_of_epoch": int(time.time()),
            "source": "bist_live",
        }

    def patch_df_with_live_bar(
        self,
        symbol: str,
        df: Any,
        source: str,
        timeframe: str = "1d",
        force_refresh: bool = False,
    ) -> tuple[Any, str]:
        """Append or update today's live BIST OHLCV bar onto 1d, 4h, or 1wk DataFrames."""
        if timeframe not in ("1d", "4h", "1wk") or df is None or df.empty:
            return df, source

        live = self.get_live_bar(symbol, force_refresh=force_refresh)
        if not live or not live.get("close"):
            return df, source

        import pandas as pd

        out = df.copy()
        close_px = float(live["close"])
        has_live_open = live.get("open") is not None
        open_px = float(live.get("open") or live.get("open_est") or close_px)
        high_px = float(live.get("high") or max(open_px, close_px))
        low_px = float(live.get("low") or min(open_px, close_px))
        live_vol = int(live.get("volume") or 0)
        vol = live_vol if live_vol > 0 else int(out["Volume"].iloc[-1])

        was_demo = "demo" in source
        if was_demo:
            last_c = float(out["Close"].iloc[-1]) or close_px
            ratio = close_px / max(1e-6, last_c)
            for col in ("Open", "High", "Low", "Close"):
                out[col] = out[col] * ratio

        today_dt = datetime.now(ZoneInfo("Europe/Istanbul"))
        today_date = today_dt.date()
        last_ts = pd.Timestamp(out.index[-1])

        if timeframe == "1d":
            if last_ts.date() == today_date:
                if has_live_open:
                    out.iloc[-1, out.columns.get_loc("Open")] = open_px
                out.iloc[-1, out.columns.get_loc("High")] = max(float(out.iloc[-1]["High"]), high_px)
                out.iloc[-1, out.columns.get_loc("Low")] = min(float(out.iloc[-1]["Low"]), low_px)
                out.iloc[-1, out.columns.get_loc("Close")] = close_px
                if live_vol > 0:
                    out.iloc[-1, out.columns.get_loc("Volume")] = live_vol
            elif last_ts.date() < today_date:
                new_ts = pd.Timestamp(today_date, tz=last_ts.tzinfo)
                new_row = pd.DataFrame(
                    {"Open": [open_px], "High": [high_px], "Low": [low_px], "Close": [close_px], "Volume": [vol]},
                    index=[new_ts],
                )
                out = pd.concat([out, new_row])
        elif timeframe == "1wk":
            if last_ts.isocalendar()[:2] == today_date.isocalendar()[:2]:
                out.iloc[-1, out.columns.get_loc("High")] = max(float(out.iloc[-1]["High"]), high_px)
                out.iloc[-1, out.columns.get_loc("Low")] = min(float(out.iloc[-1]["Low"]), low_px)
                out.iloc[-1, out.columns.get_loc("Close")] = close_px
            elif last_ts.date() < today_date:
                new_ts = pd.Timestamp(today_date, tz=last_ts.tzinfo)
                new_row = pd.DataFrame(
                    {"Open": [open_px], "High": [high_px], "Low": [low_px], "Close": [close_px], "Volume": [vol]},
                    index=[new_ts],
                )
                out = pd.concat([out, new_row])
        elif timeframe == "4h":
            if last_ts.date() == today_date:
                out.iloc[-1, out.columns.get_loc("High")] = max(float(out.iloc[-1]["High"]), high_px)
                out.iloc[-1, out.columns.get_loc("Low")] = min(float(out.iloc[-1]["Low"]), low_px)
                out.iloc[-1, out.columns.get_loc("Close")] = close_px
            elif last_ts.date() < today_date:
                cur_hr = 9 if today_dt.hour < 14 else 13
                new_ts = pd.Timestamp(
                    year=today_date.year, month=today_date.month, day=today_date.day,
                    hour=cur_hr, minute=30, tz=last_ts.tzinfo,
                )
                new_row = pd.DataFrame(
                    {"Open": [open_px], "High": [high_px], "Low": [low_px], "Close": [close_px], "Volume": [vol]},
                    index=[new_ts],
                )
                out = pd.concat([out, new_row])

        if was_demo:
            new_source = "bist_live_snapshot"
        else:
            new_source = source if "bist_live" in source else f"{source}+bist_live"
        return out, new_source


class LivePatchedMarketProvider:
    """MarketDataProvider proxy that overlays real-time BIST, XU100, and USD/TRY ticks onto Yahoo OHLCV."""

    def __init__(self, base_provider: YahooFinanceProvider | Any, screener: AllBistScreener) -> None:
        self._base = base_provider
        self._screener = screener

    def get_order_book(self, symbol: str) -> OrderBookSnapshot | None:
        """Fetch live depth or synthesize from latest patched bar."""
        clean = symbol.strip().upper().replace(".IS", "")
        res = self.get_ohlcv(clean, timeframe="1d", force_refresh=False)
        if res.df.empty: return None
        from bist_bot.microstructure import synthesize_lob_from_ohlcv
        return synthesize_lob_from_ohlcv(clean, res.df)

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ):
        res = self._base.get_ohlcv(symbol, timeframe=timeframe, period=period, force_refresh=force_refresh)
        if not res.df.empty:
            clean = symbol.strip().upper().replace(".IS", "")
            if clean in ("XU100", "^XU100"):
                df, src = self._screener.patch_benchmark_with_live(res.df, res.source, force_refresh=force_refresh)
            elif clean in ("TRY=X", "USDTRY=X"):
                df = self._screener.patch_usdtry_with_live(res.df, force_refresh=force_refresh)
                src = res.source
            else:
                df, src = self._screener.patch_df_with_live_bar(
                    clean, res.df, res.source, timeframe=timeframe, force_refresh=force_refresh
                )
            res.df = df
            res.source = src
        return res

    def get_benchmark(self, timeframe: str = "1d", period: str = "1y", force_refresh: bool = False):
        res = self._base.get_benchmark(timeframe=timeframe, period=period, force_refresh=force_refresh)
        if timeframe == "1d" and not res.df.empty:
            df, src = self._screener.patch_benchmark_with_live(res.df, res.source, force_refresh=force_refresh)
            res.df = df
            res.source = src
        return res

    def get_many_ohlcv(
        self,
        symbols: list[str],
        timeframe: str = "1d",
        period: str | None = None,
        force_refresh: bool = False,
    ):
        res_map = self._base.get_many_ohlcv(symbols, timeframe=timeframe, period=period, force_refresh=force_refresh)
        if timeframe in ("1d", "4h", "1wk") and res_map and symbols:
            self._screener.get_live_bar(symbols[0], force_refresh=force_refresh)
            for sym, res in res_map.items():
                if not res.df.empty:
                    df, src = self._screener.patch_df_with_live_bar(
                        sym, res.df, res.source, timeframe=timeframe, force_refresh=False
                    )
                    res.df = df
                    res.source = src
        return res_map


