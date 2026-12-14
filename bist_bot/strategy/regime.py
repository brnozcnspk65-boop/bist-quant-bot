"""XU100 (BIST 100) Market Regime Filter.

Protects swing positions by adapting signal thresholds and position sizing
according to the broader Borsa Istanbul trend.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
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


_MACRO_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("xu100", "BIST 100", "XU100", "XU100.IS", "pts"),
    ("usdtry", "USD/TRY", "USDTRY", "TRY=X", "₺"),
    ("sp500", "S&P 500", "SPX", "^GSPC", "pts"),
    ("vix", "VIX", "VIX", "^VIX", ""),
    ("dxy", "DXY", "DXY", "DX-Y.NYB", ""),
    ("gold", "Altın", "XAU", "GC=F", "$"),
    ("brent", "Brent", "BRENT", "BZ=F", "$"),
)

_DEMO_MACRO_DEFAULTS: dict[str, tuple[float, float]] = {
    "xu100": (10485.20, 0.84),
    "usdtry": (38.42, 0.12),
    "sp500": (5842.50, 0.46),
    "vix": (16.45, -2.15),
    "dxy": (103.80, -0.18),
    "gold": (2918.40, 0.62),
    "brent": (74.65, -0.35),
}

_GLOBAL_MACRO_CACHE: dict[str, Any] = {"ts": 0.0, "payload": None}
_GLOBAL_MACRO_LOCK = threading.Lock()


def _fetch_yahoo_macro_quote(yahoo_sym: str, timeout: float = 2.5) -> tuple[float, float] | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}?range=5d&interval=1d"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }
    try:
        with httpx.Client(timeout=timeout, headers=headers) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return None
            data = resp.json()
        result = ((data or {}).get("chart") or {}).get("result") or []
        if not result:
            return None
        meta = result[0].get("meta") or {}
        price = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        closes = (((result[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or [])
        clean_closes = [float(x) for x in closes if x is not None]
        if price is None and clean_closes:
            price = clean_closes[-1]
        if price is None or float(price) <= 0:
            return None
        px = float(price)
        if (prev_close is None or float(prev_close) <= 0) and len(clean_closes) >= 2:
            prev_close = clean_closes[-2]
        if prev_close and float(prev_close) > 0:
            chg = (px / float(prev_close) - 1.0) * 100.0
        else:
            chg = 0.0
        return round(px, 4 if px < 100 else 2), round(chg, 2)
    except Exception:
        return None


def evaluate_global_risk_appetite(
    by_id: dict[str, dict[str, Any]],
    xu100_regime: MarketRegime | None = None,
) -> dict[str, Any]:
    """Compute unified global + BIST risk appetite badge from macro indicators."""
    score = 0.0
    vix = by_id.get("vix") or {}
    spx = by_id.get("sp500") or {}
    dxy = by_id.get("dxy") or {}

    vix_px = float(vix.get("price") or 18.0)
    vix_chg = float(vix.get("change_pct") or 0.0)
    spx_chg = float(spx.get("change_pct") or 0.0)
    dxy_chg = float(dxy.get("change_pct") or 0.0)

    if vix_px < 16.5:
        score += 30.0
    elif vix_px < 22.0:
        score += 10.0
    elif vix_px >= 28.0:
        score -= 35.0
    else:
        score -= 15.0

    if vix_chg <= -2.0:
        score += 10.0
    elif vix_chg >= 5.0:
        score -= 15.0

    if spx_chg >= 0.4:
        score += 20.0
    elif spx_chg <= -0.6:
        score -= 20.0

    if dxy_chg <= -0.25:
        score += 10.0
    elif dxy_chg >= 0.45:
        score -= 10.0

    if xu100_regime is not None:
        if xu100_regime.state == "BULL":
            score += 25.0
        elif xu100_regime.state == "BEAR":
            score -= 25.0

    score = max(-100.0, min(100.0, score))
    if score >= 25.0:
        return {
            "state": "RISK_ON",
            "label_tr": "Risk İştahı Yüksek",
            "tone": "bull",
            "score": round(score, 1),
            "summary_tr": f"Küresel volatilite düşük (VIX {vix_px:.1f}) ve riskli varlıklara akış pozitif.",
        }
    if score <= -20.0:
        return {
            "state": "RISK_OFF",
            "label_tr": "Riskten Kaçış",
            "tone": "bear",
            "score": round(score, 1),
            "summary_tr": f"VIX ({vix_px:.1f}) veya küresel baskı yüksek; savunma ve seçici risk önerilir.",
        }
    return {
        "state": "NEUTRAL",
        "label_tr": "Dengeli / Seçici",
        "tone": "caution",
        "score": round(score, 1),
        "summary_tr": "Küresel makro göstergeler karışık; seçici lider hisseler öne çıkıyor.",
    }


def get_cached_global_macro(
    demo: bool = False,
    force_refresh: bool = False,
    xu100_regime: MarketRegime | None = None,
    usdtry_override: float | None = None,
    xu100_override: tuple[float, float] | None = None,
    cache_ttl_sec: float = 45.0,
) -> dict[str, Any]:
    """Return cached global macro strip payload with safe offline/demo fallback."""
    now = time.time()
    if not demo and not force_refresh:
        with _GLOBAL_MACRO_LOCK:
            cached = _GLOBAL_MACRO_CACHE.get("payload")
            if cached and (now - float(_GLOBAL_MACRO_CACHE.get("ts") or 0.0)) < cache_ttl_sec:
                payload = dict(cached)
                by_id = {k: dict(v) for k, v in (payload.get("by_id") or {}).items()}
                if xu100_override and xu100_override[0] > 0:
                    by_id["xu100"]["price"] = round(float(xu100_override[0]), 2)
                    by_id["xu100"]["change_pct"] = round(float(xu100_override[1]), 2)
                if usdtry_override and usdtry_override > 0:
                    by_id["usdtry"]["price"] = round(float(usdtry_override), 4)
                payload["by_id"] = by_id
                payload["items"] = [by_id[s[0]] for s in _MACRO_SPECS if s[0] in by_id]
                payload["risk_appetite"] = evaluate_global_risk_appetite(by_id, xu100_regime=xu100_regime)
                return payload

    quotes: dict[str, tuple[float, float]] = {}
    live_hits = 0
    if not demo:
        with ThreadPoolExecutor(max_workers=len(_MACRO_SPECS)) as pool:
            fut_map = {spec[0]: pool.submit(_fetch_yahoo_macro_quote, spec[3]) for spec in _MACRO_SPECS}
            for mid, fut in fut_map.items():
                try:
                    res = fut.result(timeout=3.0)
                    if res is not None:
                        quotes[mid] = res
                        live_hits += 1
                except Exception:
                    pass

    items: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for mid, label, sym, _, unit in _MACRO_SPECS:
        px, chg = quotes.get(mid, _DEMO_MACRO_DEFAULTS[mid])
        if mid == "xu100" and xu100_override and xu100_override[0] > 0:
            px, chg = float(xu100_override[0]), float(xu100_override[1])
        elif mid == "usdtry" and usdtry_override and usdtry_override > 0:
            px = float(usdtry_override)
        entry = {
            "id": mid,
            "label": label,
            "symbol": sym,
            "price": round(px, 4 if mid == "usdtry" else 2),
            "change_pct": round(chg, 2),
            "unit": unit,
            "is_fallback": mid not in quotes,
        }
        items.append(entry)
        by_id[mid] = entry

    source = "live" if (not demo and live_hits >= 3) else "demo_fallback"
    payload = {
        "items": items,
        "by_id": by_id,
        "risk_appetite": evaluate_global_risk_appetite(by_id, xu100_regime=xu100_regime),
        "source": source,
        "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S TRT"),
    }
    if not demo:
        with _GLOBAL_MACRO_LOCK:
            _GLOBAL_MACRO_CACHE["ts"] = now
            _GLOBAL_MACRO_CACHE["payload"] = payload
    return payload
