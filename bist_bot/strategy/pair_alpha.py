"""Sector Relative Leadership and Pair Alpha Analysis Engine for BIST Quant."""

from __future__ import annotations

import statistics
from typing import Any


def calculate_sector_medians(items: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Group items by sector and calculate median values for PE, PB, and 1M performance."""
    by_sector: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        sec = item.get("sector") or "Diğer"
        by_sector.setdefault(sec, []).append(item)

    sector_medians: dict[str, dict[str, float]] = {}
    for sec, sec_items in by_sector.items():
        pe_vals = [
            float(x["pe_ratio"])
            for x in sec_items
            if x.get("pe_ratio") is not None and float(x["pe_ratio"]) > 0
        ]
        pb_vals = [
            float(x["pb_ratio"])
            for x in sec_items
            if x.get("pb_ratio") is not None and float(x["pb_ratio"]) > 0
        ]
        perf_1m_vals = [
            float(x["perf_1m_pct"])
            for x in sec_items
            if x.get("perf_1m_pct") is not None
        ]

        sector_medians[sec] = {
            "pe_median": statistics.median(pe_vals) if pe_vals else 10.0,
            "pb_median": statistics.median(pb_vals) if pb_vals else 1.5,
            "perf_1m_median": statistics.median(perf_1m_vals) if perf_1m_vals else 0.0,
        }

    return sector_medians


def enrich_items_with_pair_alpha(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enrich item dicts with relative sector differences and Pair Alpha lead/lag badges."""
    sector_medians = calculate_sector_medians(items)

    for item in items:
        sec = item.get("sector") or "Diğer"
        meds = sector_medians.get(sec, {"pe_median": 10.0, "pb_median": 1.5, "perf_1m_median": 0.0})

        pe = item.get("pe_ratio")
        pb = item.get("pb_ratio")
        perf_1m = item.get("perf_1m_pct") if item.get("perf_1m_pct") is not None else 0.0

        fk_rel = (float(pe) - meds["pe_median"]) if (pe is not None and pe > 0) else 0.0
        pddd_rel = (float(pb) - meds["pb_median"]) if (pb is not None and pb > 0) else 0.0
        rel_strength_1m = float(perf_1m) - meds["perf_1m_median"]

        alpha_score = 0.0
        if rel_strength_1m > 3.0:
            alpha_score += 35.0
        elif rel_strength_1m < -3.0:
            alpha_score -= 35.0

        if pe is not None and pe > 0:
            if fk_rel < -2.0:
                alpha_score += 25.0
            elif fk_rel > 5.0:
                alpha_score -= 20.0

        if pb is not None and pb > 0:
            if pddd_rel < -0.3:
                alpha_score += 20.0
            elif pddd_rel > 1.0:
                alpha_score -= 15.0

        if alpha_score >= 40.0:
            pair_signal = "SECTOR_LEAD"
            pair_badge = "Sektör Lideri (Pair Alpha)"
        elif alpha_score <= -35.0:
            pair_signal = "SECTOR_LAG"
            pair_badge = "Sektör Gerisinde"
        else:
            pair_signal = "NEUTRAL"
            pair_badge = "Nötr"

        item["fk_rel_median"] = round(fk_rel, 2)
        item["pddd_rel_median"] = round(pddd_rel, 2)
        item["rel_strength_1m"] = round(rel_strength_1m, 2)
        item["pair_alpha"] = {
            "score": round(alpha_score, 1),
            "signal": pair_signal,
            "badge_tr": pair_badge,
            "sec_pe_median": round(meds["pe_median"], 2),
            "sec_pb_median": round(meds["pb_median"], 2),
            "sec_perf_1m_median": round(meds["perf_1m_median"], 2),
        }

    return items
