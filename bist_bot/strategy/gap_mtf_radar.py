"""Multi-Timeframe (1H / 4H / 1D) Trend Confluence & Opening Gap Radar Engine (v7.17)."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from bist_bot.indicators.technical import (
    compute_indicators,
    detect_opening_gap,
    detect_volume_breakout,
    ema,
)


def calculate_mtf_confluence(
    df_1d: pd.DataFrame,
    df_4h: pd.DataFrame | None = None,
    df_1h: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Synthesize 1D, 4H, and 1H technical indicators into a 0-100 Confluence Score."""
    tf_scores: dict[str, dict[str, Any]] = {}

    def _score_timeframe(df: pd.DataFrame, label: str) -> dict[str, Any]:
        if df is None or len(df) < 20:
            return {"score": 50.0, "trend": "NEUTRAL", "ema_aligned": False, "supertrend": 0, "adx": 15.0}

        c = df["Close"]
        last_c = float(c.iloc[-1])
        e20 = float(ema(c, 20).iloc[-1])
        e50 = float(ema(c, 50).iloc[-1]) if len(c) >= 50 else float(ema(c, 20).iloc[-1])

        ind = compute_indicators(df)
        st_dir = int(ind["ST_Dir"].iloc[-1]) if "ST_Dir" in ind else 1
        adx_val = float(ind["ADX"].iloc[-1]) if "ADX" in ind else 20.0
        plus_di = float(ind["PlusDI"].iloc[-1]) if "PlusDI" in ind else 20.0
        minus_di = float(ind["MinusDI"].iloc[-1]) if "MinusDI" in ind else 20.0

        pts = 50.0
        if last_c > e20 > e50:
            pts += 20.0
            trend = "BULLISH"
            ema_aligned = True
        elif last_c < e20 < e50:
            pts -= 20.0
            trend = "BEARISH"
            ema_aligned = False
        else:
            pts += 8.0 if last_c > e20 else -8.0
            trend = "NEUTRAL"
            ema_aligned = False

        if st_dir == 1:
            pts += 15.0
        else:
            pts -= 15.0

        if adx_val >= 22.0:
            pts += 15.0 if plus_di > minus_di else -15.0

        pts = float(np.clip(pts, 0.0, 100.0))
        return {
            "score": round(pts, 1),
            "trend": trend,
            "ema_aligned": ema_aligned,
            "supertrend": st_dir,
            "adx": round(adx_val, 1),
            "close": round(last_c, 2),
        }

    sc_1d = _score_timeframe(df_1d, "1d")
    tf_scores["1d"] = sc_1d

    w_1d = 0.50
    w_4h = 0.30
    w_1h = 0.20

    active_weights: list[tuple[float, float]] = [(w_1d, sc_1d["score"])]

    if df_4h is not None and len(df_4h) >= 20:
        sc_4h = _score_timeframe(df_4h, "4h")
        tf_scores["4h"] = sc_4h
        active_weights.append((w_4h, sc_4h["score"]))
    else:
        tf_scores["4h"] = None

    if df_1h is not None and len(df_1h) >= 20:
        sc_1h = _score_timeframe(df_1h, "1h")
        tf_scores["1h"] = sc_1h
        active_weights.append((w_1h, sc_1h["score"]))
    else:
        tf_scores["1h"] = None

    tot_w = sum(w for w, _ in active_weights)
    confluence_score = sum(w * s for w, s in active_weights) / tot_w if tot_w > 0 else 50.0
    confluence_score = round(float(np.clip(confluence_score, 0.0, 100.0)), 1)

    if confluence_score >= 75.0:
        alignment = "FULL_BULLISH"
        alignment_tr = "Tam Boğa Uyumu (1G+4S)"
    elif confluence_score >= 60.0:
        alignment = "BULLISH_CONFLUENCE"
        alignment_tr = "Pozitif Trend Uyumu"
    elif confluence_score <= 25.0:
        alignment = "FULL_BEARISH"
        alignment_tr = "Tam Ayı Baskısı"
    elif confluence_score <= 40.0:
        alignment = "BEARISH_CONFLUENCE"
        alignment_tr = "Negatif Trend Uyumu"
    else:
        alignment = "NEUTRAL_MIXED"
        alignment_tr = "Nötr / Karışık Görünüm"

    return {
        "confluence_score": confluence_score,
        "alignment": alignment,
        "alignment_tr": alignment_tr,
        "timeframes": tf_scores,
    }


def analyze_gap_and_breakout(df: pd.DataFrame) -> dict[str, Any]:
    """Run combined Opening Gap and Volume Breakout analysis on dataframe."""
    gap_info = detect_opening_gap(df)
    breakout_info = detect_volume_breakout(df)
    return {
        "gap": gap_info,
        "breakout": breakout_info,
    }


def scan_gap_mtf_radar(
    items: list[dict[str, Any]],
    min_gap_pct: float = 0.5,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Scan screener items or reports to identify the top Gap and Breakout opportunities."""
    radar_candidates: list[dict[str, Any]] = []

    for it in items:
        sym = it.get("symbol", "")
        name = it.get("name", sym)
        sector = it.get("sector", "")
        price = float(it.get("price") or it.get("close") or 0.0)
        chg = float(it.get("change_pct") or 0.0)
        rvol = float(it.get("rvol") or 1.0)
        open_px = float(it.get("open") or price)
        prev_close = round(price / (1.0 + chg / 100.0), 2) if chg != -100.0 else price

        if prev_close > 0 and open_px > 0:
            gap_pct = round(((open_px - prev_close) / prev_close) * 100.0, 2)
        else:
            gap_pct = 0.0

        high_52w = float(it.get("high_52w") or (price * 1.08))
        near_high = (price >= high_52w * 0.985)
        is_breakout = near_high or (chg > 2.0 and rvol >= 1.35)

        comp_score = float(it.get("composite_score") or 0.0)
        e20 = float(it.get("ema20") or price)
        e50 = float(it.get("ema50") or price)
        e200 = float(it.get("ema200") or price)

        conf_score = 50.0
        if price > e20 > e50:
            conf_score += 25.0
        if price > e200:
            conf_score += 15.0
        if rvol >= 1.25:
            conf_score += 10.0
        conf_score = min(100.0, max(0.0, conf_score))

        has_gap = abs(gap_pct) >= min_gap_pct
        if not (has_gap or is_breakout or comp_score >= 30.0):
            continue

        gap_dir = "UP" if gap_pct >= min_gap_pct else ("DOWN" if gap_pct <= -min_gap_pct else "NONE")
        gap_type = "BREAKOUT" if (gap_dir == "UP" and is_breakout) else ("CONTINUATION" if abs(gap_pct) >= 1.5 else ("COMMON" if has_gap else "NONE"))
        gap_type_tr = {
            "BREAKOUT": "Kırılım Boşluğu",
            "CONTINUATION": "Devam Boşluğu",
            "COMMON": "Olağan Boşluk",
            "NONE": "Boşluk Yok",
        }.get(gap_type, "Olağan Boşluk")

        radar_priority = (
            abs(gap_pct) * 15.0
            + (25.0 if is_breakout else 0.0)
            + rvol * 12.0
            + conf_score * 0.35
        )

        radar_candidates.append({
            "symbol": sym,
            "name": name,
            "sector": sector,
            "price": price,
            "change_pct": chg,
            "gap_pct": gap_pct,
            "gap_direction": gap_dir,
            "gap_type": gap_type,
            "gap_type_tr": gap_type_tr,
            "fill_risk": "LOW" if is_breakout else ("HIGH" if chg >= 7.0 else "MODERATE"),
            "is_breakout": is_breakout,
            "rvol": rvol,
            "mtf_confluence_score": round(conf_score, 1),
            "mtf_state": "BULLISH_CONFLUENCE" if conf_score >= 65.0 else ("BEARISH_CONFLUENCE" if conf_score <= 35.0 else "NEUTRAL"),
            "signal": it.get("signal", "HOLD"),
            "signal_tr": it.get("signal_tr", "İZLE / TUT"),
            "composite_score": comp_score,
            "radar_priority": round(radar_priority, 1),
        })

    radar_candidates.sort(key=lambda x: x["radar_priority"], reverse=True)
    return radar_candidates[:limit]
