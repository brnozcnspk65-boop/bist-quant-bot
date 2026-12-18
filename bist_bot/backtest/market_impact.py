"""Almgren-Chriss Square-Root Market Impact & BIST Intraday VWAP/TWAP Execution Simulator.

Models:
- Borsa Istanbul (BIST) equity tick-size rules (ROUND_HALF_UP via Decimal for exact ticks)
- Liquidity- and volatility-adjusted bid-ask spread (bps)
- Almgren-Chriss temporary + permanent square-root market impact
- Symmetric U-shaped BIST intraday volume profile (10:00 - 18:00 continuous session)
- Order slicing comparison across INSTANT, TWAP, and VWAP execution algorithms
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any


@dataclass
class ImpactParams:
    """Calibrated Almgren-Chriss parameters for BIST equities."""

    eta_temporary: float = 0.31       # Temporary market impact coefficient
    gamma_permanent: float = 0.14     # Permanent market impact coefficient
    instant_volume_fraction: float = 0.125  # Effective liquidity fraction for immediate fill
    default_volatility: float = 0.025
    default_adv_shares: float = 1_500_000.0
    default_num_slices: int = 8


@dataclass
class ExecutionSlice:
    slice_index: int
    time_label: str
    shares: int
    share_fraction: float
    volume_fraction: float
    local_participation_pct: float
    slice_temp_impact_bps: float
    slice_price: float
    notional_try: float


@dataclass
class ExecutionReport:
    symbol: str
    side: str
    algo_mode: str
    total_shares: int
    reference_price: float
    avg_execution_price: float
    total_notional_try: float
    adv_shares: float
    daily_volatility: float
    participation_rate_pct: float
    tick_size: float
    spread_bps: float
    half_spread_bps: float
    temporary_impact_bps: float
    permanent_impact_bps: float
    total_slippage_bps: float
    total_impact_cost_try: float
    savings_vs_instant_bps: float
    savings_vs_instant_try: float
    num_slices: int
    slices: list[dict[str, Any]] = field(default_factory=list)
    half_spread_cost_try: float = 0.0
    temporary_impact_cost_try: float = 0.0
    permanent_impact_cost_try: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_bist_tick_size(price: float) -> float:
    """Return Borsa Istanbul equity price step (fiyat adımı) in TRY."""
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


def round_to_bist_tick(price: float) -> float:
    """Round price to nearest valid BIST tick using exact Decimal ROUND_HALF_UP."""
    if price <= 0:
        return 0.0
    tick = Decimal(str(get_bist_tick_size(price)))
    d_price = Decimal(str(price))
    units = (d_price / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float((units * tick).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def estimate_bist_spread_bps(
    price: float,
    adv_shares: float,
    daily_volatility: float = 0.025,
) -> float:
    """Estimate full bid-ask spread in bps from daily TRY turnover, volatility, and tick floor."""
    px = max(0.01, float(price))
    adv = max(1.0, float(adv_shares))
    vol = max(0.005, min(0.15, float(daily_volatility)))
    turnover_try = px * adv

    if turnover_try >= 500_000_000.0:
        base_bps = 4.5
    elif turnover_try >= 100_000_000.0:
        base_bps = 10.0
    elif turnover_try >= 25_000_000.0:
        base_bps = 20.0
    elif turnover_try >= 5_000_000.0:
        base_bps = 35.0
    else:
        base_bps = 55.0

    vol_mult = max(0.75, min(2.2, vol / 0.025))
    tick_floor_bps = (get_bist_tick_size(px) / px) * 10_000.0
    return round(max(tick_floor_bps, base_bps * vol_mult), 2)


def _session_time_labels(num_slices: int) -> list[str]:
    """Generate evenly spaced BIST continuous session time labels (10:00-18:00)."""
    n = max(1, int(num_slices))
    if n == 1:
        return ["10:00"]
    start_min = 10 * 60
    total_min = 8 * 60
    labels: list[str] = []
    for i in range(n):
        minute_offset = int(round((i / n) * total_min))
        hh = (start_min + minute_offset) // 60
        mm = (start_min + minute_offset) % 60
        labels.append(f"{hh:02d}:{mm:02d}")
    return labels


def build_bist_u_shape_profile(num_slices: int = 8) -> list[float]:
    """Build normalized BIST intraday U-shaped volume curve summing to 1.0."""
    n = max(1, int(num_slices))
    if n == 1:
        return [1.0]
    raw_weights: list[float] = []
    for i in range(n):
        # Normalized position across the trading day in [-1, 1]
        x = (2.0 * (i + 0.5) / n) - 1.0
        # Symmetric U-shape: opening & closing auctions carry ~2.6x midday volume
        w = 0.65 + 1.15 * (x * x) + 0.35 * (x ** 4)
        raw_weights.append(w)
    total = sum(raw_weights)
    return [w / total for w in raw_weights]


def _allocate_integer_shares(total_shares: int, weights: list[float]) -> list[int]:
    """Allocate integer shares across buckets so sum equals total_shares exactly."""
    if total_shares <= 0:
        return [0 for _ in weights]
    n = len(weights)
    if n == 1:
        return [total_shares]
    raw = [total_shares * w for w in weights]
    floored = [int(math.floor(x)) for x in raw]
    remainder = total_shares - sum(floored)
    if remainder > 0:
        order = sorted(range(n), key=lambda i: (raw[i] - floored[i], weights[i]), reverse=True)
        for idx in order[:remainder]:
            floored[idx] += 1
    return floored


def _compute_algo_metrics(
    shares: int,
    reference_price: float,
    side: str,
    adv_shares: float,
    daily_volatility: float,
    algo_mode: str,
    num_slices: int,
    params: ImpactParams,
) -> tuple[float, float, float, float, float, list[ExecutionSlice]]:
    p_total = shares / max(adv_shares, 1.0)
    spread_bps = estimate_bist_spread_bps(reference_price, adv_shares, daily_volatility)
    half_spread_bps = spread_bps / 2.0
    perm_bps = params.gamma_permanent * daily_volatility * math.sqrt(max(p_total, 0.0)) * 10_000.0

    if algo_mode == "INSTANT" or num_slices <= 1:
        vol_fracs = [params.instant_volume_fraction]
        share_weights = [1.0]
        labels = ["10:00"]
        alloc = [shares]
    elif algo_mode == "TWAP":
        vol_fracs = build_bist_u_shape_profile(num_slices)
        share_weights = [1.0 / num_slices] * num_slices
        labels = _session_time_labels(num_slices)
        alloc = _allocate_integer_shares(shares, share_weights)
    else:
        vol_fracs = build_bist_u_shape_profile(num_slices)
        share_weights = list(vol_fracs)
        labels = _session_time_labels(num_slices)
        alloc = _allocate_integer_shares(shares, share_weights)

    slices_out: list[ExecutionSlice] = []
    weighted_temp_bps = 0.0
    direction = 1.0 if side == "BUY" else -1.0

    for idx, (q_i, v_i, lbl) in enumerate(zip(alloc, vol_fracs, labels), start=1):
        share_frac = q_i / max(shares, 1)
        local_part = q_i / max(adv_shares * v_i, 1.0)
        slice_temp_bps = params.eta_temporary * daily_volatility * math.sqrt(max(local_part, 0.0)) * 10_000.0
        weighted_temp_bps += share_frac * slice_temp_bps
        slice_total_bps = half_spread_bps + slice_temp_bps + perm_bps
        raw_slice_px = reference_price * (1.0 + direction * (slice_total_bps / 10_000.0))
        slice_px = round_to_bist_tick(raw_slice_px)
        slices_out.append(
            ExecutionSlice(
                slice_index=idx,
                time_label=lbl,
                shares=q_i,
                share_fraction=round(share_frac, 4),
                volume_fraction=round(v_i, 4),
                local_participation_pct=round(local_part * 100.0, 4),
                slice_temp_impact_bps=round(slice_temp_bps, 2),
                slice_price=slice_px,
                notional_try=round(q_i * slice_px, 2),
            )
        )

    total_slip_bps = half_spread_bps + weighted_temp_bps + perm_bps
    return spread_bps, half_spread_bps, weighted_temp_bps, perm_bps, total_slip_bps, slices_out


def simulate_order_execution(
    symbol: str,
    side: str,
    shares: int,
    reference_price: float,
    adv_shares: float | None = None,
    daily_volatility: float | None = None,
    algo_mode: str = "VWAP",
    num_slices: int = 8,
    params: ImpactParams | None = None,
) -> ExecutionReport:
    """Simulate order execution under Almgren-Chriss impact and BIST U-shape slicing."""
    cfg = params or ImpactParams()
    clean_side = str(side or "BUY").strip().upper()
    if clean_side not in ("BUY", "SELL"):
        raise ValueError(f"Geçersiz emir yönü: {side}. BUY veya SELL olmalıdır.")
    qty = int(shares)
    if qty <= 0:
        raise ValueError("Emir adedi pozitif olmalıdır.")
    ref_px = float(reference_price)
    if ref_px <= 0:
        raise ValueError("Referans fiyat pozitif olmalıdır.")

    algo = str(algo_mode or "INSTANT").strip().upper()
    if algo not in ("INSTANT", "TWAP", "VWAP"):
        raise ValueError(f"Geçersiz icra algoritması: {algo_mode}. INSTANT, TWAP veya VWAP olmalıdır.")

    adv = max(1.0, float(adv_shares if adv_shares is not None and adv_shares > 0 else cfg.default_adv_shares))
    vol = max(0.005, min(0.20, float(daily_volatility if daily_volatility is not None and daily_volatility > 0 else cfg.default_volatility)))
    eff_slices = 1 if algo == "INSTANT" else max(2, min(48, int(num_slices or cfg.default_num_slices)))

    spread_bps, half_spread_bps, temp_bps, perm_bps, total_slip_bps, slices_out = _compute_algo_metrics(
        shares=qty,
        reference_price=ref_px,
        side=clean_side,
        adv_shares=adv,
        daily_volatility=vol,
        algo_mode=algo,
        num_slices=eff_slices,
        params=cfg,
    )

    _, _, _, _, instant_slip_bps, _ = _compute_algo_metrics(
        shares=qty,
        reference_price=ref_px,
        side=clean_side,
        adv_shares=adv,
        daily_volatility=vol,
        algo_mode="INSTANT",
        num_slices=1,
        params=cfg,
    )

    notional = qty * ref_px
    direction = 1.0 if clean_side == "BUY" else -1.0
    avg_exec_px = round_to_bist_tick(ref_px * (1.0 + direction * (total_slip_bps / 10_000.0)))
    impact_cost_try = notional * (total_slip_bps / 10_000.0)
    savings_bps = max(0.0, instant_slip_bps - total_slip_bps) if algo != "INSTANT" else 0.0
    savings_try = notional * (savings_bps / 10_000.0)

    return ExecutionReport(
        symbol=str(symbol).strip().upper(),
        side=clean_side,
        algo_mode=algo,
        total_shares=qty,
        reference_price=round(ref_px, 2),
        avg_execution_price=avg_exec_px,
        total_notional_try=round(notional, 2),
        adv_shares=round(adv, 0),
        daily_volatility=round(vol, 4),
        participation_rate_pct=round((qty / adv) * 100.0, 4),
        tick_size=get_bist_tick_size(ref_px),
        spread_bps=round(spread_bps, 2),
        half_spread_bps=round(half_spread_bps, 2),
        temporary_impact_bps=round(temp_bps, 2),
        permanent_impact_bps=round(perm_bps, 2),
        total_slippage_bps=round(total_slip_bps, 2),
        total_impact_cost_try=round(impact_cost_try, 2),
        savings_vs_instant_bps=round(savings_bps, 2),
        savings_vs_instant_try=round(savings_try, 2),
        num_slices=len(slices_out),
        slices=[asdict(s) for s in slices_out],
        half_spread_cost_try=round(notional * (half_spread_bps / 10_000.0), 2),
        temporary_impact_cost_try=round(notional * (temp_bps / 10_000.0), 2),
        permanent_impact_cost_try=round(notional * (perm_bps / 10_000.0), 2),
    )


def estimate_execution_slippage_bps(
    shares: int,
    reference_price: float,
    adv_shares: float | None = None,
    daily_volatility: float | None = None,
    algo_mode: str = "VWAP",
    num_slices: int = 8,
) -> float:
    """Convenience helper returning total estimated slippage in bps."""
    rep = simulate_order_execution(
        symbol="BIST",
        side="BUY",
        shares=shares,
        reference_price=reference_price,
        adv_shares=adv_shares,
        daily_volatility=daily_volatility,
        algo_mode=algo_mode,
        num_slices=num_slices,
    )
    return rep.total_slippage_bps


def get_intraday_liquidity_curve(num_slices: int = 8) -> list[dict[str, Any]]:
    """Return BIST continuous-session (10:00-18:00) U-shaped liquidity profile for UI charts."""
    n = max(1, min(48, int(num_slices or 8)))
    weights = build_bist_u_shape_profile(n)
    labels = _session_time_labels(n)
    avg_w = 1.0 / n
    cumulative = 0.0
    curve: list[dict[str, Any]] = []
    for idx, (lbl, w) in enumerate(zip(labels, weights), start=1):
        cumulative += w
        ratio = w / avg_w
        if ratio >= 1.25:
            intensity = "Yüksek Likidite"
        elif ratio <= 0.85:
            intensity = "Düşük (Öğle)"
        else:
            intensity = "Dengeli"
        curve.append(
            {
                "slice_index": idx,
                "time_label": lbl,
                "volume_fraction": round(w, 4),
                "volume_pct": round(w * 100.0, 2),
                "cumulative_pct": round(min(100.0, cumulative * 100.0), 2),
                "relative_intensity": round(ratio, 2),
                "intensity_label": intensity,
            }
        )
    return curve


def compare_execution_algorithms(
    symbol: str,
    side: str,
    shares: int,
    reference_price: float,
    adv_shares: float | None = None,
    daily_volatility: float | None = None,
    num_slices: int = 8,
    params: ImpactParams | None = None,
) -> dict[str, Any]:
    """Run INSTANT, TWAP, and VWAP simulations and return structured comparison and recommendation."""
    eff_slices = max(2, min(48, int(num_slices or 8)))
    reports: dict[str, ExecutionReport] = {
        mode: simulate_order_execution(
            symbol=symbol,
            side=side,
            shares=shares,
            reference_price=reference_price,
            adv_shares=adv_shares,
            daily_volatility=daily_volatility,
            algo_mode=mode,
            num_slices=1 if mode == "INSTANT" else eff_slices,
            params=params,
        )
        for mode in ("INSTANT", "TWAP", "VWAP")
    }
    comparison_bps = {m: r.total_slippage_bps for m, r in reports.items()}
    comparison_details = {
        m: {
            "algo_mode": m,
            "num_slices": r.num_slices,
            "avg_execution_price": r.avg_execution_price,
            "total_slippage_bps": r.total_slippage_bps,
            "half_spread_bps": r.half_spread_bps,
            "temporary_impact_bps": r.temporary_impact_bps,
            "permanent_impact_bps": r.permanent_impact_bps,
            "total_impact_cost_try": r.total_impact_cost_try,
            "savings_vs_instant_bps": r.savings_vs_instant_bps,
            "savings_vs_instant_try": r.savings_vs_instant_try,
        }
        for m, r in reports.items()
    }
    vwap_r = reports["VWAP"]
    twap_r = reports["TWAP"]
    if vwap_r.participation_rate_pct < 0.25 and vwap_r.savings_vs_instant_try < 50.0:
        rec_algo = "INSTANT"
        rec_tr = "Düşük katılım oranı nedeniyle anlık piyasa emri ek dilimleme riskine göre yeterlidir."
    elif vwap_r.total_slippage_bps <= twap_r.total_slippage_bps:
        rec_algo = "VWAP"
        rec_tr = (
            f"BIST U-şekilli likidite profiline uyum sağlayan VWAP ({eff_slices} dilim), "
            f"anlık piyasa emrine göre {vwap_r.savings_vs_instant_bps:.2f} bps "
            f"(₺{vwap_r.savings_vs_instant_try:,.0f}) maliyet tasarrufu sağlar."
        )
    else:
        rec_algo = "TWAP"
        rec_tr = (
            f"TWAP ({eff_slices} dilim), anlık emre göre {twap_r.savings_vs_instant_bps:.2f} bps "
            f"(₺{twap_r.savings_vs_instant_try:,.0f}) maliyet tasarrufu sağlar."
        )
    return {
        "reports": reports,
        "algo_comparison_bps": comparison_bps,
        "algo_comparison_details": comparison_details,
        "recommended_algo": rec_algo,
        "recommendation_tr": rec_tr,
        "max_savings_bps": round(max(vwap_r.savings_vs_instant_bps, twap_r.savings_vs_instant_bps), 2),
        "max_savings_try": round(max(vwap_r.savings_vs_instant_try, twap_r.savings_vs_instant_try), 2),
        "intraday_profile": get_intraday_liquidity_curve(eff_slices),
    }
