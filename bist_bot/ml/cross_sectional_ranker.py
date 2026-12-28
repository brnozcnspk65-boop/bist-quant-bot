"""Cross-Sectional Alpha Factor Engine for all ~649 BIST instruments (v7.21).

Computes winsorized cross-sectional Z-scores and percentile rank-ensemble
scores across 5 institutional equity factors:
  1. Momentum (1W / 1M / 3M trend persistence)
  2. Relative Strength (sector-relative 1M outperformance + healthy RSI)
  3. Volume Flow (RVOL-weighted directional flow + smart-money accumulation)
  4. Low Volatility (inverse ATR / risk distance shield)
  5. Quality & Value (fundamental quality grade, ROE, Piotroski, earnings/book yield)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from bist_bot.analytics.attribution import (
    FIVE_FACTOR_NAMES,
    compute_time_series_factor_ic_decay,
)

DEFAULT_FACTOR_WEIGHTS: dict[str, float] = {
    "momentum": 0.28,
    "relative_strength": 0.22,
    "volume_flow": 0.18,
    "low_volatility": 0.12,
    "quality_value": 0.20,
}

FACTOR_LABELS_TR: dict[str, str] = {
    "momentum": "Momentum Lideri",
    "relative_strength": "Göreceli Güç Lideri",
    "volume_flow": "Hacim Akışı Güçlü",
    "low_volatility": "Düşük Oynaklık Kalkanı",
    "quality_value": "Kalite & Değer Lideri",
}


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        x = float(val)
        if not math.isfinite(x):
            return default
        return x
    except Exception:
        return default


def winsorize_array(
    values: Sequence[float] | np.ndarray,
    lower_q: float = 0.025,
    upper_q: float = 0.975,
) -> np.ndarray:
    """Clip cross-sectional outliers at empirical quantiles [lower_q, upper_q]."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 4:
        return arr.copy()
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.zeros_like(arr, dtype=float)
    valid = arr[finite_mask]
    lo = float(np.quantile(valid, max(0.0, min(0.49, lower_q))))
    hi = float(np.quantile(valid, min(1.0, max(0.51, upper_q))))
    out = np.where(finite_mask, arr, float(np.median(valid)))
    return np.clip(out, lo, hi)


def compute_cross_sectional_zscores(
    values: Sequence[float | None],
    lower_q: float = 0.025,
    upper_q: float = 0.975,
    clip_z: float = 3.0,
) -> np.ndarray:
    """Compute winsorized cross-sectional Z-scores bounded to [-clip_z, +clip_z]."""
    n = len(values)
    if n == 0:
        return np.array([], dtype=float)
    parsed = [_safe_float(v) for v in values]
    valid_vals = [v for v in parsed if v is not None]
    if not valid_vals:
        return np.zeros(n, dtype=float)
    med = float(np.median(valid_vals))
    filled = np.array([v if v is not None else med for v in parsed], dtype=float)
    wins = winsorize_array(filled, lower_q=lower_q, upper_q=upper_q)
    mean = float(np.mean(wins))
    std = float(np.std(wins))
    if std < 1e-9:
        return np.zeros(n, dtype=float)
    z = (wins - mean) / std
    return np.clip(z, -abs(clip_z), abs(clip_z))


def compute_percentile_ranks(values: Sequence[float | None]) -> np.ndarray:
    """Compute average-tie percentile ranks scaled to [0.0, 100.0]."""
    n = len(values)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([50.0], dtype=float)
    parsed = [_safe_float(v) for v in values]
    valid_vals = [v for v in parsed if v is not None]
    if not valid_vals:
        return np.full(n, 50.0, dtype=float)
    med = float(np.median(valid_vals))
    arr = np.array([v if v is not None else med for v in parsed], dtype=float)
    if float(np.max(arr) - np.min(arr)) < 1e-12:
        return np.full(n, 50.0, dtype=float)

    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_vals[j] - sorted_vals[i]) < 1e-12:
            j += 1
        avg_rank = 0.5 * (i + (j - 1))
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return (ranks / float(n - 1)) * 100.0


def _normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    w = dict(DEFAULT_FACTOR_WEIGHTS)
    if weights:
        for k, v in weights.items():
            if k in w and _safe_float(v, -1.0) >= 0.0:
                w[k] = float(v)
    w_sum = sum(w.values())
    if w_sum <= 1e-9:
        w = dict(DEFAULT_FACTOR_WEIGHTS)
        w_sum = sum(w.values())
    return {k: v / w_sum for k, v in w.items()}


def _extract_raw_factors(item: dict[str, Any]) -> dict[str, float]:
    p1w = _safe_float(item.get("perf_1w_pct"))
    p1m = _safe_float(item.get("perf_1m_pct"))
    p3m = _safe_float(item.get("perf_3m_pct"))
    comp = _safe_float(item.get("composite_score"), 0.0) or 0.0
    if p1m is not None or p3m is not None or p1w is not None:
        m_val = (
            0.50 * (p1m if p1m is not None else 0.0)
            + 0.30 * (p3m if p3m is not None else (p1m or 0.0))
            + 0.20 * (p1w if p1w is not None else 0.0)
        )
    else:
        m_val = comp * 0.25

    rs1m = _safe_float(item.get("rel_strength_1m"))
    if rs1m is None:
        rs1m = _safe_float(item.get("perf_1m_pct"), 0.0) or 0.0
    rsi = _safe_float(item.get("rsi"), 50.0) or 50.0
    rs_val = 0.60 * rs1m + 0.40 * (min(rsi, 75.0) - 50.0)

    rvol = max(0.0, _safe_float(item.get("rvol"), 1.0) or 1.0)
    chg = _safe_float(item.get("change_pct"), 0.0) or 0.0
    sm = _safe_float(item.get("smart_money_score"), 50.0) or 50.0
    turn = max(0.0, _safe_float(item.get("turnover_try"), 0.0) or 0.0)
    flow_dir = 1.0 if chg >= -0.3 else -0.4
    vol_flow_val = (
        min(rvol, 6.0) * 14.0 * flow_dir
        + (sm - 50.0) * 0.70
        + (math.log10(turn + 1.0) if turn > 0 else 0.0) * 1.2
    )

    atr_pct = _safe_float(item.get("atr_pct"))
    if atr_pct is None or atr_pct <= 0:
        tp = item.get("trade_plan") or {}
        atr_pct = _safe_float(tp.get("stop_distance_pct"))
    if atr_pct is None or atr_pct <= 0:
        w_abs = abs(p1w or 0.0)
        atr_pct = max(0.5, 0.55 * abs(chg) + 0.45 * (w_abs * 0.35))
    low_vol_val = -atr_pct

    fund_sc = _safe_float(item.get("fund_score"), 50.0) or 50.0
    pe = _safe_float(item.get("pe_ratio"))
    pb = _safe_float(item.get("pb_ratio"))
    roe = _safe_float(item.get("roe_pct"))
    piot = _safe_float(item.get("piotroski_score"))
    ey = (100.0 / pe) if (pe is not None and 0.5 <= pe <= 80.0) else 0.0
    by = (10.0 / pb) if (pb is not None and 0.1 <= pb <= 15.0) else 0.0
    roe_term = max(-30.0, min(60.0, roe)) * 0.40 if roe is not None else 0.0
    piot_term = (piot - 4.5) * 4.0 if piot is not None else 0.0
    qual_val = 0.55 * fund_sc + ey + by + roe_term + piot_term

    return {
        "momentum": m_val,
        "relative_strength": rs_val,
        "volume_flow": vol_flow_val,
        "low_volatility": low_vol_val,
        "quality_value": qual_val,
    }


def _factor_label_tr(score: float, zscores: dict[str, float]) -> str:
    dom_factor = max(zscores.items(), key=lambda kv: kv[1])[0] if zscores else "momentum"
    dom_tr = FACTOR_LABELS_TR.get(dom_factor, "Çoklu Faktör")
    if score >= 80.0:
        return f"👑 Çoklu Faktör Alpha ({dom_tr})"
    if score >= 60.0:
        return f"⚡ Pozitif Faktör Eğilimi ({dom_tr})"
    if score >= 40.0:
        return f"⚖️ Dengeli Faktör ({dom_tr})"
    return "⚠️ Zayıf Faktör Profili"


def enrich_items_with_cross_sectional_alpha(
    items: list[dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Enrich all universe rows with winsorized cross-sectional Z-scores and rank-ensemble scores."""
    n = len(items)
    if n == 0:
        return items

    norm_w = _normalize_weights(weights)
    factor_names = tuple(DEFAULT_FACTOR_WEIGHTS.keys())
    raw_by_factor: dict[str, list[float]] = {f: [] for f in factor_names}
    for it in items:
        raw = _extract_raw_factors(it)
        for f in factor_names:
            raw_by_factor[f].append(raw[f])

    z_by_factor = {f: compute_cross_sectional_zscores(raw_by_factor[f]) for f in factor_names}
    pct_by_factor = {f: compute_percentile_ranks(raw_by_factor[f]) for f in factor_names}

    z_composite = np.zeros(n, dtype=float)
    p_composite = np.zeros(n, dtype=float)
    for f in factor_names:
        wf = norm_w[f]
        z_composite += wf * z_by_factor[f]
        p_composite += wf * pct_by_factor[f]

    z_pct = compute_percentile_ranks(z_composite.tolist())

    scores: list[float] = []
    for i in range(n):
        if n == 1:
            sc = 50.0
        else:
            sc = round(float(np.clip(0.55 * z_pct[i] + 0.45 * p_composite[i], 0.0, 100.0)), 1)
        scores.append(sc)

    order = sorted(
        range(n),
        key=lambda idx: (-scores[idx], -float(z_composite[idx]), str(items[idx].get("symbol") or "")),
    )
    rank_map: dict[int, int] = {}
    decile_map: dict[int, str] = {}
    for pos, idx in enumerate(order):
        rank_map[idx] = pos + 1
        if n == 1:
            decile_map[idx] = "Q5"
        else:
            dec_num = min(9, int((pos * 10) // n)) + 1
            decile_map[idx] = f"Q{dec_num}"

    for i, it in enumerate(items):
        z_dict = {f: round(float(z_by_factor[f][i]), 3) for f in factor_names}
        pct_dict = {f: round(float(pct_by_factor[f][i]), 1) for f in factor_names}
        sc = scores[i]
        dec = decile_map[i]
        rk = rank_map[i]
        pct = 50.0 if n == 1 else round(float(z_pct[i]), 1)
        label_tr = _factor_label_tr(sc, z_dict)

        it["cross_alpha_score"] = sc
        it["cross_alpha_rank"] = rk
        it["cross_alpha_pct"] = pct
        it["alpha_decile"] = dec
        it["alpha_factor_label_tr"] = label_tr
        it["cross_alpha_zscores"] = z_dict
        it["cross_alpha_percentiles"] = pct_dict
        it["cross_alpha"] = {
            "score": sc,
            "rank": rk,
            "universe_size": n,
            "percentile": pct,
            "decile": dec,
            "label_tr": label_tr,
            "composite_zscore": round(float(z_composite[i]), 3),
            "zscores": z_dict,
            "percentiles": pct_dict,
        }
    return items


def build_cross_sectional_leaderboard(
    items: list[dict[str, Any]],
    limit: int = 30,
    factor: str = "ALL",
    decile: str = "ALL",
) -> dict[str, Any]:
    """Build cross-sectional alpha leaderboard, decile stats, and factor-specific leaders."""
    if not items:
        return {
            "factor_weights": dict(DEFAULT_FACTOR_WEIGHTS),
            "decile_summary": {},
            "factor_leaders": {f: [] for f in DEFAULT_FACTOR_WEIGHTS},
            "leaders": [],
        }

    if any("cross_alpha_score" not in it for it in items):
        enrich_items_with_cross_sectional_alpha(items)

    decile_summary: dict[str, int] = {f"Q{i}": 0 for i in range(1, 11)}
    for it in items:
        dec = str(it.get("alpha_decile") or "Q5")
        decile_summary[dec] = decile_summary.get(dec, 0) + 1

    factor_leaders: dict[str, list[dict[str, Any]]] = {}
    for f in DEFAULT_FACTOR_WEIGHTS:
        top_f = sorted(
            items,
            key=lambda x: (
                float((x.get("cross_alpha_zscores") or {}).get(f) or 0.0),
                float(x.get("cross_alpha_score") or 0.0),
            ),
            reverse=True,
        )[:3]
        factor_leaders[f] = [
            {
                "symbol": x.get("symbol"),
                "name": x.get("name"),
                "sector": x.get("sector"),
                "price": x.get("price"),
                "change_pct": x.get("change_pct"),
                "cross_alpha_score": x.get("cross_alpha_score"),
                "alpha_decile": x.get("alpha_decile"),
                "factor_zscore": (x.get("cross_alpha_zscores") or {}).get(f, 0.0),
                "factor_percentile": (x.get("cross_alpha_percentiles") or {}).get(f, 50.0),
            }
            for x in top_f
        ]

    filtered = list(items)
    dec_clean = decile.strip().upper()
    if dec_clean != "ALL":
        filtered = [x for x in filtered if str(x.get("alpha_decile") or "").upper() == dec_clean]

    fac_clean = factor.strip().lower()
    if fac_clean in DEFAULT_FACTOR_WEIGHTS:
        filtered.sort(
            key=lambda x: (
                float((x.get("cross_alpha_zscores") or {}).get(fac_clean) or 0.0),
                float(x.get("cross_alpha_score") or 0.0),
            ),
            reverse=True,
        )
    else:
        filtered.sort(
            key=lambda x: (
                float(x.get("cross_alpha_score") or 0.0),
                -int(x.get("cross_alpha_rank") or 9999),
            ),
            reverse=True,
        )

    five_factor_info = compute_five_factor_exposures(items)
    return {
        "factor_weights": dict(DEFAULT_FACTOR_WEIGHTS),
        "decile_summary": decile_summary,
        "factor_leaders": factor_leaders,
        "five_factor_coverage": five_factor_info["coverage"],
        "active_factor_exposures": five_factor_info.get("summary_means", {}),
        "leaders": filtered[: max(1, limit)],
    }


def compute_five_factor_exposures(
    items: list[dict[str, Any]],
    fundamentals_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute distinct cross-sectional Z-scores for Momentum, Value, Quality, Size, and Volatility."""
    n = len(items)
    if n == 0:
        return {
            "factors": list(FIVE_FACTOR_NAMES),
            "coverage": {f: {"count": 0, "coverage_pct": 0.0, "source": "none"} for f in FIVE_FACTOR_NAMES},
            "exposures": [],
        }

    raw_map: dict[str, list[float | None]] = {f: [] for f in FIVE_FACTOR_NAMES}
    size_sources: set[str] = set()
    f_map = fundamentals_map or {}

    for it in items:
        sym = str(it.get("symbol") or "").upper()
        fund = f_map.get(sym) or {}
        p1w = _safe_float(it.get("perf_1w_pct"))
        p1m = _safe_float(it.get("perf_1m_pct"))
        p3m = _safe_float(it.get("perf_3m_pct"))
        if p1m is not None or p3m is not None:
            m_parts: list[tuple[float, float]] = []
            if p1m is not None:
                m_parts.append((0.60, p1m))
            if p3m is not None:
                m_parts.append((0.40, p3m))
            w_sum = sum(w for w, _ in m_parts)
            raw_map["momentum"].append(sum(w * v for w, v in m_parts) / w_sum)
        elif p1w is not None:
            raw_map["momentum"].append(p1w)
        else:
            raw_map["momentum"].append(None)

        pe = _safe_float(it.get("pe_ratio") if it.get("pe_ratio") is not None else fund.get("pe_ratio"))
        pb = _safe_float(it.get("pb_ratio") if it.get("pb_ratio") is not None else fund.get("pb_ratio"))
        val_parts: list[float] = []
        if pe is not None and 0.5 <= pe <= 100.0:
            val_parts.append(100.0 / pe)
        if pb is not None and 0.05 <= pb <= 25.0:
            val_parts.append(10.0 / pb)
        raw_map["value"].append(float(np.mean(val_parts)) if val_parts else None)

        roe = _safe_float(it.get("roe_pct") if it.get("roe_pct") is not None else fund.get("roe_pct"))
        piot = _safe_float(it.get("piotroski_score") if it.get("piotroski_score") is not None else fund.get("piotroski_score"))
        fsc = _safe_float(it.get("fund_score") if it.get("fund_score") is not None else fund.get("fund_score"))
        q_parts: list[float] = []
        if fsc is not None:
            q_parts.append(fsc)
        if roe is not None:
            q_parts.append(50.0 + max(-40.0, min(60.0, roe)) * 0.8)
        if piot is not None:
            q_parts.append(max(0.0, min(100.0, (piot / 9.0) * 100.0)))
        raw_map["quality"].append(float(np.mean(q_parts)) if q_parts else None)

        mcap = _safe_float(it.get("market_cap_try") if it.get("market_cap_try") is not None else fund.get("market_cap_try"))
        if mcap is None:
            mcap = _safe_float(it.get("market_cap") if it.get("market_cap") is not None else fund.get("market_cap"))
        turn = _safe_float(it.get("turnover_try") if it.get("turnover_try") is not None else fund.get("turnover_try"))
        if mcap is not None and mcap > 0:
            raw_map["size"].append(math.log(mcap))
            size_sources.add("market_cap")
        elif turn is not None and turn > 0:
            raw_map["size"].append(math.log(turn))
            size_sources.add("adv_turnover_proxy")
        else:
            raw_map["size"].append(None)

        atr_pct = _safe_float(it.get("atr_pct"))
        if atr_pct is None or atr_pct <= 0:
            tp = it.get("trade_plan") or {}
            atr_pct = _safe_float(tp.get("stop_distance_pct"))
        raw_vol = _safe_float(it.get("volatility_pct"))
        if raw_vol is not None and raw_vol > 0:
            raw_map["volatility"].append(raw_vol)
        elif atr_pct is not None and atr_pct > 0:
            raw_map["volatility"].append(atr_pct)
        else:
            raw_map["volatility"].append(None)

    z_map: dict[str, list[float | None]] = {}
    coverage: dict[str, dict[str, Any]] = {}
    for f in FIVE_FACTOR_NAMES:
        vals = raw_map[f]
        valid_idx = [i for i, v in enumerate(vals) if v is not None]
        cnt = len(valid_idx)
        cov_pct = round((cnt / float(n)) * 100.0, 1)
        if f == "size":
            src = "+".join(sorted(size_sources)) if size_sources else "none"
        elif f in ("value", "quality"):
            src = "fundamentals" if cnt > 0 else "none"
        elif f == "volatility":
            src = "realized_or_atr_pct" if cnt > 0 else "none"
        else:
            src = "trailing_price_momentum" if cnt > 0 else "none"
        coverage[f] = {"count": cnt, "coverage_pct": cov_pct, "source": src}
        z_out: list[float | None] = [None] * n
        if cnt >= 2:
            z_valid = compute_cross_sectional_zscores([vals[i] for i in valid_idx])
            for pos, i in enumerate(valid_idx):
                z_out[i] = round(float(z_valid[pos]), 4)
        z_map[f] = z_out

    exposures: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        exposures.append(
            {
                "symbol": str(it.get("symbol") or "").upper(),
                "sector": it.get("sector") or "Diğer",
                "zscores": {f: z_map[f][i] for f in FIVE_FACTOR_NAMES},
            }
        )
    return {
        "factors": list(FIVE_FACTOR_NAMES),
        "coverage": coverage,
        "exposures": exposures,
    }


def evaluate_factor_ic_time_series(
    ohlcv_map: dict[str, pd.DataFrame],
    fundamentals_map: dict[str, dict[str, Any]] | None = None,
    fundamentals_panel: dict[str, dict[str, dict[str, Any]]] | None = None,
    horizons: Sequence[int] = (1, 5, 10, 20, 60),
    step: int = 5,
    min_cross_section: int = 5,
) -> dict[str, Any]:
    """Evaluate true predictive time-series Spearman Rank IC and IC decay across 5 factors."""
    return compute_time_series_factor_ic_decay(
        ohlcv_map=ohlcv_map,
        fundamentals_map=fundamentals_map,
        fundamentals_panel=fundamentals_panel,
        horizons=horizons,
        step=step,
        min_cross_section=min_cross_section,
    )
