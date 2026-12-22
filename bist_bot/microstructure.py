"""BIST Pay Piyasası market microstructure (LOB) analysis engine.

Provides L1/L5/L10 Order Book Imbalance (OBI), Cont-Kukanov-Stoikov Volume Order
Imbalance (VOI), Depth Pressure Index (DPI), Bid-Ask Spread Expansion Ratio,
Liquidity Shock detection, and OHLCV-based microstructure proxy synthesis when
real-time L2/L3 depth feeds (Matriks/IdealData) are unavailable.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from bist_bot.data.base import MicrostructureQuote, OrderBookSnapshot

_SEVERITY_RANK: dict[str, int] = {
    "NONE": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


def get_bist_tick_size(price: float) -> float:
    """Return Borsa Istanbul Pay Piyasası standard price tick size (TL)."""
    p = max(0.01, float(price))
    if p < 20.0:
        return 0.01
    if p < 50.0:
        return 0.02
    if p < 100.0:
        return 0.05
    if p < 250.0:
        return 0.10
    if p < 500.0:
        return 0.25
    if p < 1000.0:
        return 0.50
    if p < 2500.0:
        return 1.00
    return 2.50


def _round_to_tick(price: float, tick: float) -> float:
    return round(max(tick, round(price / tick) * tick), 4)


def _normalize_levels(raw: list[tuple[float, float]] | list[dict[str, Any]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for item in raw or []:
        if isinstance(item, dict):
            px = float(item.get("price", 0.0))
            sz = float(item.get("size", 0.0))
        else:
            px = float(item[0])
            sz = float(item[1])
        if px > 0.0 and sz >= 0.0:
            out.append((px, sz))
    return out


def calculate_obi(
    bids: list[tuple[float, float]] | list[dict[str, Any]],
    asks: list[tuple[float, float]] | list[dict[str, Any]],
    levels: int = 5,
    weighted: bool = False,
    decay: float = 0.35,
) -> float:
    """Calculate Order Book Imbalance (OBI) in [-1.0, +1.0].

    Positive values indicate bid-heavy (buy) depth; negative values indicate ask-heavy (sell) depth.
    """
    b = _normalize_levels(bids)[: max(1, int(levels))]
    a = _normalize_levels(asks)[: max(1, int(levels))]
    if not b and not a:
        return 0.0

    if weighted:
        bid_vol = sum(sz * math.exp(-decay * idx) for idx, (_, sz) in enumerate(b))
        ask_vol = sum(sz * math.exp(-decay * idx) for idx, (_, sz) in enumerate(a))
    else:
        bid_vol = sum(sz for _, sz in b)
        ask_vol = sum(sz for _, sz in a)

    denom = bid_vol + ask_vol
    if denom <= 0.0:
        return 0.0
    return round(float(np.clip((bid_vol - ask_vol) / denom, -1.0, 1.0)), 4)


def calculate_voi(
    prev_bid_px: float,
    prev_bid_sz: float,
    curr_bid_px: float,
    curr_bid_sz: float,
    prev_ask_px: float,
    prev_ask_sz: float,
    curr_ask_px: float,
    curr_ask_sz: float,
) -> float:
    """Compute Cont-Kukanov-Stoikov (2014) Volume Order Imbalance (VOI)."""
    if curr_bid_px < prev_bid_px:
        delta_bid = 0.0
    elif math.isclose(curr_bid_px, prev_bid_px, rel_tol=1e-9, abs_tol=1e-9):
        delta_bid = curr_bid_sz - prev_bid_sz
    else:
        delta_bid = curr_bid_sz

    if curr_ask_px < prev_ask_px:
        delta_ask = curr_ask_sz
    elif math.isclose(curr_ask_px, prev_ask_px, rel_tol=1e-9, abs_tol=1e-9):
        delta_ask = curr_ask_sz - prev_ask_sz
    else:
        delta_ask = 0.0

    return round(float(delta_bid - delta_ask), 2)


def calculate_micro_price(best_bid: float, bid_sz: float, best_ask: float, ask_sz: float) -> float:
    """Compute volume-weighted micro-price at top of book."""
    if best_bid <= 0.0 and best_ask <= 0.0:
        return 0.0
    if best_bid <= 0.0:
        return round(float(best_ask), 4)
    if best_ask <= 0.0:
        return round(float(best_bid), 4)
    denom = bid_sz + ask_sz
    if denom <= 0.0:
        return round((best_bid + best_ask) / 2.0, 4)
    return round(float((best_ask * bid_sz + best_bid * ask_sz) / denom), 4)


def calculate_spread_bps(best_bid: float, best_ask: float) -> float:
    """Compute quoted bid-ask spread in basis points (bps)."""
    if best_bid <= 0.0 or best_ask <= 0.0 or best_ask < best_bid:
        return 0.0
    mid = (best_bid + best_ask) / 2.0
    if mid <= 0.0:
        return 0.0
    return round(float((best_ask - best_bid) / mid * 10_000.0), 2)


def calculate_spread_expansion_ratio(curr_spread_bps: float, baseline_spread_bps: float) -> float:
    """Compute ratio of current spread to historical/baseline spread."""
    base = max(1.0, float(baseline_spread_bps))
    curr = max(0.0, float(curr_spread_bps))
    return round(float(curr / base), 3)


def calculate_depth_pressure_index(
    bids: list[tuple[float, float]] | list[dict[str, Any]],
    asks: list[tuple[float, float]] | list[dict[str, Any]],
    micro_price: float | None = None,
) -> float:
    """Compute Depth Pressure Index (DPI) on [0, 100] scale (50 = neutral)."""
    b = _normalize_levels(bids)
    a = _normalize_levels(asks)
    if not b and not a:
        return 50.0

    obi_w = calculate_obi(b, a, levels=10, weighted=True)
    obi_5 = calculate_obi(b, a, levels=5, weighted=False)

    micro_skew = 0.0
    if b and a:
        bb, bsz = b[0]
        ba, asz = a[0]
        if ba > bb:
            mp = micro_price if micro_price is not None else calculate_micro_price(bb, bsz, ba, asz)
            mid = (bb + ba) / 2.0
            half_spread = (ba - bb) / 2.0
            if half_spread > 0.0:
                micro_skew = float(np.clip((mp - mid) / half_spread, -1.0, 1.0))

    raw = 0.50 * obi_w + 0.30 * obi_5 + 0.20 * micro_skew
    return round(float(np.clip(50.0 + 50.0 * raw, 0.0, 100.0)), 1)


@dataclass
class LiquidityShock:
    detected: bool
    severity: str       # NONE, LOW, MEDIUM, HIGH, CRITICAL
    direction: str      # NEUTRAL, BUY_PRESSURE, SELL_PRESSURE, VACUUM
    score: float        # 0..100
    flags: list[str] = field(default_factory=list)
    summary_tr: str = "Normal likidite koşulları"
    liquidity_multiplier: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_liquidity_shock(
    obi_l5: float,
    voi_normalized: float,
    spread_bps: float,
    spread_expansion_ratio: float,
    total_depth_l5: float = 0.0,
    baseline_depth_l5: float | None = None,
) -> LiquidityShock:
    """Detect sudden liquidity withdrawal, spread blowouts and extreme order-flow imbalance."""
    flags: list[str] = []
    reasons_tr: list[str] = []
    points = 0.0

    is_vacuum = False
    if spread_expansion_ratio >= 3.0 or spread_bps >= 120.0:
        flags.append("SPREAD_BLOWOUT")
        reasons_tr.append(f"Spread sert genişledi ({spread_bps:.0f} bps, {spread_expansion_ratio:.2f}x)")
        points += 45.0
        is_vacuum = True
    elif spread_expansion_ratio >= 1.8 or spread_bps >= 60.0:
        flags.append("SPREAD_WIDENING")
        reasons_tr.append(f"Spread genişleme uyarısı ({spread_bps:.0f} bps, {spread_expansion_ratio:.2f}x)")
        points += 22.0

    if baseline_depth_l5 is not None and baseline_depth_l5 > 0.0:
        depth_ratio = total_depth_l5 / baseline_depth_l5
        if depth_ratio <= 0.35:
            flags.append("THIN_DEPTH_VACUUM")
            reasons_tr.append(f"Kademe derinliği eridi (%{depth_ratio * 100:.0f})")
            points += 35.0
            is_vacuum = True
        elif depth_ratio <= 0.60:
            flags.append("DEPTH_THINNING")
            reasons_tr.append(f"Kademe derinliği zayıfladı (%{depth_ratio * 100:.0f})")
            points += 15.0

    if obi_l5 >= 0.60:
        flags.append("EXTREME_BID_IMBALANCE")
        reasons_tr.append(f"Aşırı alış yığılması (OBI {obi_l5:+.2f})")
        points += 28.0
    elif obi_l5 <= -0.60:
        flags.append("EXTREME_ASK_IMBALANCE")
        reasons_tr.append(f"Aşırı satış yığılması (OBI {obi_l5:+.2f})")
        points += 28.0
    elif abs(obi_l5) >= 0.40:
        points += 12.0

    if abs(voi_normalized) >= 0.65:
        flags.append("VOI_SURGE")
        reasons_tr.append(f"Sert emir akışı sıçraması (VOI {voi_normalized:+.2f})")
        points += 22.0
    elif abs(voi_normalized) >= 0.40:
        points += 10.0

    score = round(float(np.clip(points, 0.0, 100.0)), 1)
    if score >= 75.0:
        severity = "CRITICAL"
    elif score >= 50.0:
        severity = "HIGH"
    elif score >= 28.0:
        severity = "MEDIUM"
    elif score >= 12.0:
        severity = "LOW"
    else:
        severity = "NONE"

    if is_vacuum:
        direction = "VACUUM"
    elif obi_l5 >= 0.25 or voi_normalized >= 0.30:
        direction = "BUY_PRESSURE"
    elif obi_l5 <= -0.25 or voi_normalized <= -0.30:
        direction = "SELL_PRESSURE"
    else:
        direction = "NEUTRAL"

    detected = severity in ("MEDIUM", "HIGH", "CRITICAL") or bool(flags)
    summary_tr = "; ".join(reasons_tr) if reasons_tr else "Normal likidite koşulları"
    m_map = {"NONE": 1.0, "LOW": 0.9, "MEDIUM": 0.75, "HIGH": 0.45, "CRITICAL": 0.15}
    l_mult = m_map.get(severity, 1.0)
    if direction == "VACUUM": l_mult *= 0.5
    return LiquidityShock(
        detected=detected,
        severity=severity,
        direction=direction,
        score=score,
        flags=flags,
        summary_tr=summary_tr,
        liquidity_multiplier=round(float(l_mult), 2),
    )


@dataclass
class MicrostructureAnalysis:
    symbol: str
    timestamp: str
    best_bid: float
    best_ask: float
    mid_price: float
    micro_price: float
    spread_bps: float
    spread_expansion_ratio: float
    obi_l1: float
    obi_l5: float
    obi_l10: float
    obi_weighted: float
    voi: float
    voi_normalized: float
    depth_pressure_index: float
    total_bid_depth_l5: float
    total_ask_depth_l5: float
    liquidity_shock: LiquidityShock
    score_adjustment: float
    signal_tr: str
    summary_tr: str
    quote: MicrostructureQuote

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["liquidity_shock"] = self.liquidity_shock.to_dict()
        d["quote"] = asdict(self.quote)
        return d


def synthesize_lob_from_ohlcv(
    symbol: str,
    df: pd.DataFrame,
    levels: int = 10,
) -> OrderBookSnapshot:
    """Synthesize a deterministic, tick-compliant L10 order book snapshot from OHLCV."""
    n_lvl = max(1, min(20, int(levels)))
    ts = datetime.now(ZoneInfo("Europe/Istanbul")).isoformat()
    if df is None or df.empty:
        return OrderBookSnapshot(symbol=symbol.upper(), timestamp=ts, bids=[], asks=[], source="empty", levels=n_lvl)

    row = df.iloc[-1]
    close = max(0.01, float(row["Close"]))
    high = max(close, float(row["High"]))
    low = min(close, float(row["Low"]))
    vol = max(1.0, float(row["Volume"])) if "Volume" in row and pd.notna(row["Volume"]) else 100_000.0
    vol_sma = float(df["Volume"].tail(20).mean()) if "Volume" in df.columns and len(df) >= 2 else vol
    rvol = float(np.clip(vol / max(vol_sma, 1.0), 0.3, 4.0))

    rng = max(high - low, 1e-6)
    clv = (close - low) / rng  # 0 (close at low) .. 1 (close at high)
    imbalance = float(np.clip((clv - 0.5) * 1.4, -0.75, 0.75))

    range_pct = (high - low) / close
    tick = get_bist_tick_size(close)
    spread_ticks = 1 if range_pct < 0.025 else (2 if range_pct < 0.055 else 3)

    best_bid = _round_to_tick(close - (tick * spread_ticks) / 2.0, tick)
    best_ask = _round_to_tick(best_bid + tick * spread_ticks, tick)
    if best_ask <= best_bid:
        best_ask = round(best_bid + tick, 4)

    seed_int = int(hashlib.md5(f"{symbol}:{len(df)}:{close:.2f}".encode()).hexdigest()[:8], 16)
    rng_gen = np.random.default_rng(seed_int)

    base_lot = max(100.0, (vol * 0.004) / max(1.0, math.sqrt(rvol)))
    bid_bias = 1.0 + max(-0.55, min(0.75, imbalance))
    ask_bias = 1.0 - max(-0.55, min(0.75, imbalance))

    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for i in range(n_lvl):
        depth_mult = 1.0 + 0.22 * i + float(rng_gen.uniform(-0.12, 0.18))
        b_px = _round_to_tick(best_bid - i * tick, tick)
        a_px = _round_to_tick(best_ask + i * tick, tick)
        b_sz = max(10.0, round(base_lot * bid_bias * depth_mult, 0))
        a_sz = max(10.0, round(base_lot * ask_bias * depth_mult, 0))
        bids.append((b_px, b_sz))
        asks.append((a_px, a_sz))

    # Ensure strictly monotonic ordering for both sides
    bids_sorted = sorted(bids, key=lambda x: x[0], reverse=True)
    asks_sorted = sorted(asks, key=lambda x: x[0])
    if bids_sorted and asks_sorted and asks_sorted[0][0] <= bids_sorted[0][0]:
        asks_sorted = [(round(bids_sorted[0][0] + tick * (i + 1), 4), sz) for i, (_, sz) in enumerate(asks_sorted)]

    return OrderBookSnapshot(
        symbol=symbol.upper(),
        timestamp=ts,
        bids=bids_sorted,
        asks=asks_sorted,
        source="synthetic_ohlcv",
        levels=n_lvl,
    )


def analyze_microstructure(
    symbol: str,
    snapshot: OrderBookSnapshot,
    prev_snapshot: OrderBookSnapshot | None = None,
    baseline_spread_bps: float | None = None,
    baseline_depth_l5: float | None = None,
) -> MicrostructureAnalysis:
    """Run full L1/L5/L10 microstructure analysis on an OrderBookSnapshot."""
    bids = _normalize_levels(snapshot.bids)
    asks = _normalize_levels(snapshot.asks)
    bb, bsz = bids[0] if bids else (0.0, 0.0)
    ba, asz = asks[0] if asks else (0.0, 0.0)
    mid = round((bb + ba) / 2.0, 4) if (bb > 0.0 and ba > 0.0) else max(bb, ba)
    micro_px = calculate_micro_price(bb, bsz, ba, asz)
    spread_bps = calculate_spread_bps(bb, ba)

    tick = get_bist_tick_size(mid if mid > 0.0 else 100.0)
    default_base_spread = max(5.0, (tick / max(mid, 1.0)) * 10_000.0)
    eff_base_spread = baseline_spread_bps if (baseline_spread_bps is not None and baseline_spread_bps > 0.0) else default_base_spread
    spread_exp = calculate_spread_expansion_ratio(spread_bps, eff_base_spread)

    obi_l1 = calculate_obi(bids, asks, levels=1)
    obi_l5 = calculate_obi(bids, asks, levels=5)
    obi_l10 = calculate_obi(bids, asks, levels=10)
    obi_w = calculate_obi(bids, asks, levels=10, weighted=True)

    voi = 0.0
    voi_norm = 0.0
    if prev_snapshot is not None and prev_snapshot.bids and prev_snapshot.asks and bids and asks:
        pbb, pbsz = _normalize_levels(prev_snapshot.bids)[0]
        pba, pasz = _normalize_levels(prev_snapshot.asks)[0]
        voi = calculate_voi(pbb, pbsz, bb, bsz, pba, pasz, ba, asz)
        scale = max(1.0, (bsz + asz + pbsz + pasz) / 2.0)
        voi_norm = round(float(np.clip(voi / scale, -1.0, 1.0)), 4)
    else:
        voi_norm = round(float(np.clip(obi_l1 * 0.65, -1.0, 1.0)), 4)

    dpi = calculate_depth_pressure_index(bids, asks, micro_price=micro_px)
    tot_bid_l5 = round(sum(sz for _, sz in bids[:5]), 2)
    tot_ask_l5 = round(sum(sz for _, sz in asks[:5]), 2)

    shock = detect_liquidity_shock(
        obi_l5=obi_l5,
        voi_normalized=voi_norm,
        spread_bps=spread_bps,
        spread_expansion_ratio=spread_exp,
        total_depth_l5=tot_bid_l5 + tot_ask_l5,
        baseline_depth_l5=baseline_depth_l5,
    )

    raw_adj = 4.0 * obi_w + 2.0 * voi_norm
    if shock.direction == "VACUUM":
        raw_adj *= 0.4
    score_adj = round(float(np.clip(raw_adj, -6.0, 6.0)), 2)

    if shock.direction == "VACUUM":
        signal_tr = "Likidite Boşluğu / Dikkat"
    elif dpi >= 68.0:
        signal_tr = "Güçlü Alış Baskısı"
    elif dpi >= 56.0:
        signal_tr = "Hafif Alış Eğilimi"
    elif dpi <= 32.0:
        signal_tr = "Güçlü Satış Baskısı"
    elif dpi <= 44.0:
        signal_tr = "Hafif Satış Eğilimi"
    else:
        signal_tr = "Dengeli Derinlik"

    summary_tr = (
        f"OBI L5 {obi_l5:+.2f} | DPI {dpi:.1f}/100 | VOI {voi_norm:+.2f} | "
        f"Spread {spread_bps:.1f} bps ({spread_exp:.2f}x) — {shock.summary_tr}"
    )
    quote = MicrostructureQuote(
        symbol=symbol.upper(),
        bid=bb,
        ask=ba,
        bid_size=bsz,
        ask_size=asz,
        last_price=mid,
        spread_bps=spread_bps,
        micro_price=micro_px,
        obi_l1=obi_l1,
        timestamp=snapshot.timestamp,
        source=snapshot.source,
    )
    return MicrostructureAnalysis(
        symbol=symbol.upper(),
        timestamp=snapshot.timestamp,
        best_bid=bb,
        best_ask=ba,
        mid_price=mid,
        micro_price=micro_px,
        spread_bps=spread_bps,
        spread_expansion_ratio=spread_exp,
        obi_l1=obi_l1,
        obi_l5=obi_l5,
        obi_l10=obi_l10,
        obi_weighted=obi_w,
        voi=voi,
        voi_normalized=voi_norm,
        depth_pressure_index=dpi,
        total_bid_depth_l5=tot_bid_l5,
        total_ask_depth_l5=tot_ask_l5,
        liquidity_shock=shock,
        score_adjustment=score_adj,
        signal_tr=signal_tr,
        summary_tr=summary_tr,
        quote=quote,
    )


def estimate_ohlcv_microstructure_proxy(df: pd.DataFrame) -> dict[str, Any]:
    """Estimate OBI/DPI/spread-shock proxy from OHLCV candles (zero lookahead)."""
    if df is None or len(df) < 5:
        return {
            "obi_proxy": 0.0,
            "voi_proxy": 0.0,
            "depth_pressure_index": 50.0,
            "spread_expansion_ratio": 1.0,
            "shock_severity": "NONE",
            "shock_detected": False,
            "score_adjustment": 0.0,
            "direction": "NEUTRAL",
        }

    window = df.tail(21)
    high = window["High"].astype(float)
    low = window["Low"].astype(float)
    close = window["Close"].astype(float)
    vol = window["Volume"].astype(float) if "Volume" in window.columns else pd.Series(np.ones(len(window)), index=window.index)

    rng = (high - low).replace(0.0, np.nan)
    clv = (((close - low) / rng) * 2.0 - 1.0).fillna(0.0).clip(-1.0, 1.0)
    rel_range = ((high - low) / close.replace(0.0, np.nan)).fillna(0.0)
    avg_rel_range = float(rel_range.iloc[:-1].mean()) if len(rel_range) > 1 else float(rel_range.iloc[-1])
    curr_rel_range = float(rel_range.iloc[-1])
    spread_exp = float(np.clip(curr_rel_range / max(avg_rel_range, 0.005), 0.25, 5.0))

    avg_vol = float(vol.iloc[:-1].mean()) if len(vol) > 1 else float(vol.iloc[-1])
    rvol = float(np.clip(float(vol.iloc[-1]) / max(avg_vol, 1.0), 0.2, 5.0))

    obi_proxy = float(np.clip(float(clv.iloc[-1]) * min(1.25, 0.65 + 0.35 * rvol), -1.0, 1.0))
    prev_clv = float(clv.iloc[-2]) if len(clv) >= 2 else 0.0
    voi_proxy = float(np.clip((float(clv.iloc[-1]) - prev_clv) * 0.5 * rvol, -1.0, 1.0))
    dpi = float(np.clip(50.0 + 40.0 * obi_proxy + 10.0 * voi_proxy, 0.0, 100.0))

    shock = detect_liquidity_shock(
        obi_l5=obi_proxy,
        voi_normalized=voi_proxy,
        spread_bps=curr_rel_range * 1000.0,
        spread_expansion_ratio=spread_exp,
    )
    score_adj = float(np.clip(3.2 * obi_proxy + 1.2 * voi_proxy, -4.0, 4.0))
    if shock.direction == "VACUUM":
        score_adj *= 0.4

    return {
        "obi_proxy": round(obi_proxy, 4),
        "voi_proxy": round(voi_proxy, 4),
        "depth_pressure_index": round(dpi, 1),
        "spread_expansion_ratio": round(spread_exp, 3),
        "rvol": round(rvol, 2),
        "shock_severity": shock.severity,
        "shock_detected": shock.detected,
        "direction": shock.direction,
        "score_adjustment": round(score_adj, 2),
    }


def scan_liquidity_shocks(
    items: list[dict[str, Any]],
    min_severity: str = "LOW",
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Identify screener equities exhibiting liquidity shocks or extreme order-flow imbalance."""
    min_rank = _SEVERITY_RANK.get(min_severity.upper(), 1)
    results: list[dict[str, Any]] = []

    for it in items or []:
        sym = str(it.get("symbol") or "").upper()
        if not sym:
            continue
        px = float(it.get("price") or 0.0)
        high = float(it.get("high") or px)
        low = float(it.get("low") or px)
        chg = float(it.get("change_pct") or 0.0)
        rvol = float(it.get("rvol") or 1.0)

        if px <= 0.0:
            continue
        rng = max(high - low, 0.0)
        if rng > 0.0:
            clv = ((px - low) / rng) * 2.0 - 1.0
            range_pct = rng / px
        else:
            clv = float(np.clip(chg / 4.0, -1.0, 1.0))
            range_pct = abs(chg) / 100.0

        obi_p = float(np.clip(clv * min(1.2, 0.60 + 0.30 * rvol), -1.0, 1.0))
        voi_p = float(np.clip((chg / 5.0) * min(1.5, rvol), -1.0, 1.0))
        spread_exp = float(np.clip((range_pct / 0.025) * (0.85 + 0.15 * min(rvol, 3.0)), 0.5, 5.0))
        spread_bps = round(range_pct * 1000.0, 1)

        shock = detect_liquidity_shock(
            obi_l5=obi_p,
            voi_normalized=voi_p,
            spread_bps=spread_bps,
            spread_expansion_ratio=spread_exp,
        )
        if _SEVERITY_RANK.get(shock.severity, 0) < min_rank:
            continue

        results.append(
            {
                "symbol": sym,
                "sector": str(it.get("sector") or ""),
                "price": round(px, 2),
                "change_pct": round(chg, 2),
                "rvol": round(rvol, 2),
                "obi_proxy": round(obi_p, 3),
                "voi_proxy": round(voi_p, 3),
                "spread_bps": spread_bps,
                "spread_expansion_ratio": round(spread_exp, 2),
                "shock_severity": shock.severity,
                "shock_score": shock.score,
                "direction": shock.direction,
                "flags": shock.flags,
                "label_tr": shock.summary_tr,
            }
        )

    results.sort(key=lambda x: (float(x["shock_score"]), abs(float(x["obi_proxy"]))), reverse=True)
    return results[: max(1, int(limit))]
