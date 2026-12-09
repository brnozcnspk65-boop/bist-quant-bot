"""Bulk All-BIST (649 instruments) Live Screener & Market-Wide Quantitative Scoring Engine."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.data.yahoo_provider import YahooFinanceProvider
from bist_bot.strategy.regime import MarketRegime, evaluate_market_regime
from bist_bot.strategy.usd_analysis import compute_usd_analysis, fetch_usdtry
from bist_bot.universe import BIST_STOCKS, STOCK_MAP, StockInfo, _SECTOR_TR, _map_submarket

TRADINGVIEW_TURKEY_SCAN_URL = "https://scanner.tradingview.com/turkey/scan"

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
]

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
    open_px = float(row.get("open") or close)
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
    vol_score = 0.0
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
    elif turnover_try < 2_500_000 and submarket != "BYF":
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
    if composite >= max(68.0, min_buy + 14.0) and submarket != "WL":
        signal = "STRONG_BUY"
    elif composite >= min_buy and submarket != "WL":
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
    mr_triggered = bool(mr_score >= 60.0 and submarket not in ("WL", "PMTP") and turnover_try >= 5_000_000)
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

    # Fundamental Quality Grade
    pe = _fnum(row.get("pe_ratio"))
    pb = _fnum(row.get("pb_ratio"))
    roe = _fnum(row.get("roe_pct"))
    if submarket == "BYF":
        fund_score = None
        fund_grade = "—"
    else:
        fscore = 50.0
        if pe is not None:
            if 0 < pe <= 10.0:
                fscore += 22.0
            elif 10.0 < pe <= 18.0:
                fscore += 12.0
            elif pe > 35.0 or pe < 0:
                fscore -= 18.0
        if pb is not None:
            if 0 < pb <= 1.8:
                fscore += 14.0
            elif pb > 5.0:
                fscore -= 10.0
        if roe is not None:
            if roe >= 25.0:
                fscore += 18.0
            elif roe >= 15.0:
                fscore += 10.0
            elif roe < 0:
                fscore -= 18.0
        fund_score = round(_clamp(fscore, 0.0, 100.0), 0)
        fund_grade = "A" if fund_score >= 76 else ("B" if fund_score >= 60 else ("C" if fund_score >= 42 else "D"))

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

    def _fetch_live_bulk_rows(self) -> list[dict[str, Any]]:
        r = httpx.post(
            TRADINGVIEW_TURKEY_SCAN_URL,
            json={
                "filter": [{"left": "exchange", "operation": "equal", "right": "BIST"}],
                "options": {"lang": "tr"},
                "markets": ["turkey"],
                "symbols": {"query": {"types": []}, "tickers": []},
                "columns": BULK_COLUMNS,
                "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
                "range": [0, 1500],
            },
            timeout=15.0,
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
                }
            )
        return rows

    def _build_demo_bulk_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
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
                }
            )
        return rows

    def screen_all(
        self,
        equity_try: float = 250_000.0,
        risk_per_trade_pct: float = 1.0,
        force_refresh: bool = False,
        demo: bool = False,
    ) -> dict[str, Any]:
        cache_key = f"{'demo' if demo else 'live'}:{round(equity_try, 0)}:{risk_per_trade_pct}"
        now = time.time()
        if not force_refresh and cache_key in self._cache:
            ts, payload = self._cache[cache_key]
            if now - ts < self.cache_ttl_seconds:
                return payload

        prov = DemoMarketDataProvider() if demo else YahooFinanceProvider(config=self.config, allow_demo_fallback=True)
        bench_df = prov.get_benchmark(timeframe="1d", period="1y", force_refresh=force_refresh).df
        regime = evaluate_market_regime(bench_df)
        xu_1m_pct = 0.0
        if len(bench_df) > 21:
            xu_1m_pct = float((bench_df["Close"].iloc[-1] / bench_df["Close"].iloc[-22] - 1.0) * 100.0)

        usdtry_rate = 51.04
        usdtry_1y_chg = 42.0
        xu_usd_dict = None
        if not demo:
            try:
                usd_df = fetch_usdtry(prov, period="1y", force_refresh=force_refresh)
                if not usd_df.empty:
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
                "price_usd": round(regime.xu100_close / usdtry_rate, 2),
                "usdtry_rate": round(usdtry_rate, 4),
                "change_60d_usd_pct": 0.0,
                "change_1y_usd_pct": 0.0,
                "inflation_illusion": False,
                "usd_trend_label_tr": "Dolar Bazlı Nötr",
            }

        source = "demo_bulk" if demo else "bist_live_bulk"
        if demo:
            raw_rows = self._build_demo_bulk_rows()
        else:
            try:
                raw_rows = self._fetch_live_bulk_rows()
                if len(raw_rows) < 50:
                    raise RuntimeError("Insufficient bulk rows")
            except Exception:
                source = "demo_bulk_fallback"
                raw_rows = self._build_demo_bulk_rows()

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

        # Sector aggregates across all ~649 instruments
        sec_buckets: dict[str, list[dict[str, Any]]] = {}
        for x in scored_items:
            sec_buckets.setdefault(x["sector"], []).append(x)
        sectors_summary: list[dict[str, Any]] = []
        for sec, bucket in sec_buckets.items():
            leader = max(bucket, key=lambda item: item["change_pct"])
            sectors_summary.append(
                {
                    "sector": sec,
                    "count": len(bucket),
                    "avg_change_pct": round(sum(i["change_pct"] for i in bucket) / len(bucket), 2),
                    "avg_score": round(sum(i["composite_score"] for i in bucket) / len(bucket), 1),
                    "advancing": sum(1 for i in bucket if i["change_pct"] > 0.1),
                    "declining": sum(1 for i in bucket if i["change_pct"] < -0.1),
                    "mr_count": sum(1 for i in bucket if i["mean_reversion"]["triggered"]),
                    "top_symbol": leader["symbol"],
                    "top_change_pct": leader["change_pct"],
                    "total_mcap_try": round(sum(i["market_cap"] for i in bucket), 0),
                }
            )
        sectors_summary.sort(key=lambda s: s["avg_change_pct"], reverse=True)

        payload = {
            "total_count": len(scored_items),
            "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT"),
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

    def get_live_bar(self, symbol: str, force_refresh: bool = False) -> dict[str, Any] | None:
        """Return real-time BIST OHLCV bar for any symbol from bulk live scanner (cached 60s)."""
        now = time.time()
        raw_cache = getattr(self, "_raw_bar_cache", None)
        if force_refresh or raw_cache is None or (now - raw_cache[0] > 60):
            try:
                rows = self._fetch_live_bulk_rows()
                bar_map = {r["symbol"]: r for r in rows}
                self._raw_bar_cache = (now, bar_map)
            except Exception:
                bar_map = raw_cache[1] if raw_cache else {}
        else:
            bar_map = raw_cache[1]
        return bar_map.get(symbol.strip().upper())

    def patch_df_with_live_bar(
        self,
        symbol: str,
        df: Any,
        source: str,
        timeframe: str = "1d",
        force_refresh: bool = False,
    ) -> tuple[Any, str]:
        """Append or update today's live BIST OHLCV bar onto a Yahoo Finance daily DataFrame."""
        if timeframe != "1d" or df is None or df.empty:
            return df, source

        live = self.get_live_bar(symbol, force_refresh=force_refresh)
        if not live or not live.get("close"):
            return df, source

        import pandas as pd

        out = df.copy()
        close_px = float(live["close"])
        open_px = float(live.get("open") or close_px)
        high_px = float(live.get("high") or max(open_px, close_px))
        low_px = float(live.get("low") or min(open_px, close_px))
        vol = int(live.get("volume") or out["Volume"].iloc[-1])

        today_date = datetime.now(ZoneInfo("Europe/Istanbul")).date()
        last_ts = pd.Timestamp(out.index[-1])
        if last_ts.date() == today_date:
            out.iloc[-1, out.columns.get_loc("Open")] = open_px
            out.iloc[-1, out.columns.get_loc("High")] = max(float(out.iloc[-1]["High"]), high_px)
            out.iloc[-1, out.columns.get_loc("Low")] = min(float(out.iloc[-1]["Low"]), low_px)
            out.iloc[-1, out.columns.get_loc("Close")] = close_px
            out.iloc[-1, out.columns.get_loc("Volume")] = vol
        elif last_ts.date() < today_date:
            new_ts = pd.Timestamp(today_date, tz=last_ts.tzinfo)
            new_row = pd.DataFrame(
                {"Open": [open_px], "High": [high_px], "Low": [low_px], "Close": [close_px], "Volume": [vol]},
                index=[new_ts],
            )
            out = pd.concat([out, new_row])

        new_source = source if "bist_live" in source else f"{source}+bist_live"
        return out, new_source

