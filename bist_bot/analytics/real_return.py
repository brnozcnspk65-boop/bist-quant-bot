"""Dual-Currency (TRY/USD) Real Return, BIST Tax/Cost Engine & TMS 29 Normalization.

Strict quantitative guarantees:
- Never fabricates FX rates, CPI inflation, or gold returns when inputs are absent.
- Uses exact Fisher equation for ALL annualized/cumulative real return and TMS 29 calculations.
- Computes brokerage commission, exchange fee (borsa payı), BSMV on commission, and
  dividend withholding tax (stopaj) strictly from executed trade turnover.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


def fisher_deflate_rate(nominal_pct: float | None, inflation_pct: float | None) -> float | None:
    """Exact Fisher equation: ((1 + nominal) / (1 + inflation) - 1) * 100."""
    if nominal_pct is None or inflation_pct is None:
        return None
    if not (math.isfinite(nominal_pct) and math.isfinite(inflation_pct)):
        return None
    denom = 1.0 + inflation_pct / 100.0
    if denom <= 1e-9:
        return None
    return round((((1.0 + nominal_pct / 100.0) / denom) - 1.0) * 100.0, 2)


def compute_tms29_multiplier(annual_inflation_pct: float | None, years: float = 1.0) -> float | None:
    """Compound CPI/TMS 29 restatement multiplier over ``years``."""
    if annual_inflation_pct is None or not math.isfinite(annual_inflation_pct) or years <= 0:
        return None
    base = 1.0 + annual_inflation_pct / 100.0
    if base <= 1e-9:
        return None
    return round(base ** years, 6)


@dataclass
class BISTCostSchedule:
    """Turkish equity statutory & brokerage transaction cost parameters."""

    brokerage_commission_rate: float = 0.0004
    exchange_fee_rate: float = 0.000025
    bsmv_rate_on_commission: float = 0.05
    dividend_withholding_rate: float = 0.10
    stamp_tax_rate: float = 0.0
    include_bsmv_on_exchange_fee: bool = False

    @property
    def total_one_way_rate(self) -> float:
        comm_with_bsmv = self.brokerage_commission_rate * (1.0 + self.bsmv_rate_on_commission)
        ex_bsmv = self.bsmv_rate_on_commission if self.include_bsmv_on_exchange_fee else 0.0
        ex_total = self.exchange_fee_rate * (1.0 + ex_bsmv)
        return comm_with_bsmv + ex_total + self.stamp_tax_rate

    @property
    def round_trip_rate(self) -> float:
        return 2.0 * self.total_one_way_rate

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["total_one_way_bps"] = round(self.total_one_way_rate * 10_000.0, 3)
        out["round_trip_bps"] = round(self.round_trip_rate * 10_000.0, 3)
        return out


@dataclass
class TransactionCostBreakdown:
    turnover_try: float
    trade_count: int
    brokerage_commission_try: float
    exchange_fee_try: float
    bsmv_try: float
    dividend_gross_try: float
    dividend_withholding_try: float
    total_tax_and_bsmv_try: float
    total_cost_try: float
    cost_drag_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RealReturnMetrics:
    initial_capital_try: float
    final_equity_gross_try: float
    final_equity_net_try: float
    years: float
    try_gross_return_pct: float
    try_net_return_pct: float
    try_net_cagr_pct: float
    try_net_sharpe: float
    try_net_max_drawdown_pct: float
    costs: dict[str, Any]
    usd_available: bool = False
    usdtry_start: float | None = None
    usdtry_end: float | None = None
    usd_net_return_pct: float | None = None
    usd_net_cagr_pct: float | None = None
    usd_net_sharpe: float | None = None
    usd_net_max_drawdown_pct: float | None = None
    cpi_available: bool = False
    annual_cpi_pct: float | None = None
    cpi_multiplier: float | None = None
    cpi_real_return_pct: float | None = None
    cpi_real_cagr_pct: float | None = None
    cpi_real_sharpe: float | None = None
    cpi_real_max_drawdown_pct: float | None = None
    tms29_multiplier: float | None = None
    tms29_adjusted_cagr_pct: float | None = None
    gold_available: bool = False
    gold_return_pct: float | None = None
    gold_real_return_pct: float | None = None
    gold_real_cagr_pct: float | None = None
    deflated_series: list[dict[str, Any]] = field(default_factory=list)
    notes_tr: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TMS29NormalizationResult:
    symbol: str
    annual_inflation_pct: float | None
    period_years: float
    tms29_multiplier: float | None
    nominal_roe_pct: float | None
    real_roe_pct: float | None
    nominal_revenue_growth_pct: float | None
    real_revenue_growth_pct: float | None
    nominal_earnings_growth_pct: float | None
    real_earnings_growth_pct: float | None
    nominal_pe: float | None
    tms29_adjusted_pe: float | None
    nominal_pb: float | None
    tms29_adjusted_pb: float | None
    monetary_assets_ratio: float
    non_monetary_assets_ratio: float
    monetary_liabilities_ratio: float
    net_monetary_position_ratio: float
    estimated_balance_sheet_mix: bool
    monetary_gain_loss_pct: float | None
    inflation_illusion: bool
    illusion_reasons_tr: list[str] = field(default_factory=list)
    data_status: str = "inflation_missing"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_turnover_from_trades(trades: list[dict[str, Any]] | None) -> float:
    """Compute exact two-sided executed TRY notional strictly from trade records."""
    if not trades:
        return 0.0
    total = 0.0
    for t in trades:
        shares = float(t.get("shares") or 0.0)
        if shares <= 0:
            continue
        entry_px = float(t.get("entry_price") or 0.0)
        exit_px = float(t.get("exit_price") or 0.0)
        if entry_px > 0:
            total += shares * entry_px
        if exit_px > 0:
            total += shares * exit_px
    return round(total, 2)


def compute_transaction_costs(
    turnover_try: float,
    trade_count: int,
    initial_capital: float,
    dividend_gross_try: float = 0.0,
    cost_schedule: BISTCostSchedule | None = None,
) -> TransactionCostBreakdown:
    """Compute exact brokerage commission, exchange fee, BSMV, and dividend withholding tax."""
    sched = cost_schedule or BISTCostSchedule()
    eff_turnover = max(0.0, float(turnover_try)) if trade_count > 0 else 0.0
    eff_div = max(0.0, float(dividend_gross_try))

    brokerage = eff_turnover * max(0.0, sched.brokerage_commission_rate)
    exchange_fee = eff_turnover * max(0.0, sched.exchange_fee_rate)
    bsmv_base = brokerage + (exchange_fee if sched.include_bsmv_on_exchange_fee else 0.0)
    bsmv = bsmv_base * max(0.0, sched.bsmv_rate_on_commission)
    stamp_tax = eff_turnover * max(0.0, sched.stamp_tax_rate)
    dividend_wht = eff_div * max(0.0, sched.dividend_withholding_rate)

    total_tax_and_bsmv = exchange_fee + bsmv + stamp_tax + dividend_wht
    total_cost = brokerage + total_tax_and_bsmv
    drag_pct = (total_cost / initial_capital * 100.0) if initial_capital > 0 else 0.0

    return TransactionCostBreakdown(
        turnover_try=round(eff_turnover, 2),
        trade_count=max(0, int(trade_count)),
        brokerage_commission_try=round(brokerage, 2),
        exchange_fee_try=round(exchange_fee, 2),
        bsmv_try=round(bsmv, 2),
        dividend_gross_try=round(eff_div, 2),
        dividend_withholding_try=round(dividend_wht, 2),
        total_tax_and_bsmv_try=round(total_tax_and_bsmv, 2),
        total_cost_try=round(total_cost, 2),
        cost_drag_pct=round(drag_pct, 3),
    )


def _compute_curve_stats(
    values: list[float],
    years: float,
    bars_per_year: float = 252.0,
) -> tuple[float, float, float, float]:
    """Return (total_return_pct, cagr_pct, sharpe_ratio, max_drawdown_pct)."""
    if len(values) < 2 or values[0] <= 0:
        return 0.0, 0.0, 0.0, 0.0
    start_v = values[0]
    end_v = values[-1]
    total_ret = (end_v / start_v - 1.0) * 100.0
    eff_years = max(years, 1.0 / 12.0)
    cagr = ((end_v / start_v) ** (1.0 / eff_years) - 1.0) * 100.0 if end_v > 0 else -100.0

    peak = start_v
    max_dd = 0.0
    rets: list[float] = []
    for i in range(1, len(values)):
        prev_v = values[i - 1]
        cur_v = values[i]
        if cur_v > peak:
            peak = cur_v
        if peak > 0:
            dd = (cur_v - peak) / peak * 100.0
            if dd < max_dd:
                max_dd = dd
        if prev_v > 0:
            rets.append(cur_v / prev_v - 1.0)

    if len(rets) > 1:
        mean_r = sum(rets) / len(rets)
        var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        std_r = math.sqrt(var_r)
        sharpe = (mean_r / std_r * math.sqrt(bars_per_year)) if std_r > 1e-9 else 0.0
    else:
        sharpe = 0.0
    return round(total_ret, 2), round(cagr, 2), round(sharpe, 2), round(max_dd, 2)


def _normalize_numeric_series(series: Any, expected_len: int) -> list[float] | None:
    if series is None or expected_len <= 0:
        return None
    raw = series.tolist() if hasattr(series, "tolist") else list(series)
    if len(raw) != expected_len:
        return None
    out: list[float] = []
    for x in raw:
        try:
            v = float(x)
        except Exception:
            return None
        if not math.isfinite(v) or v <= 0:
            return None
        out.append(v)
    return out


def align_series_to_equity_curve(
    equity_curve: list[dict[str, Any]],
    price_df: Any,
    column: str = "Close",
) -> tuple[list[float] | None, float | None, float | None]:
    """Align a DataFrame/Series with date index to equity_curve dates using ffill/bfill."""
    if price_df is None or not equity_curve:
        return None, None, None
    try:
        if hasattr(price_df, "empty") and price_df.empty:
            return None, None, None
        if hasattr(price_df, "columns") and column in price_df.columns:
            ser = price_df[column]
        else:
            ser = price_df
        date_map: dict[str, float] = {}
        for idx, val in zip(ser.index, ser.values):
            try:
                fv = float(val)
            except Exception:
                continue
            if math.isfinite(fv) and fv > 0:
                date_map[str(idx)[:10]] = fv
        if not date_map:
            return None, None, None

        sorted_keys = sorted(date_map.keys())
        first_known = date_map[sorted_keys[0]]
        aligned: list[float] = []
        last_val = first_known
        key_i = 0
        for pt in equity_curve:
            d = str(pt.get("date", ""))[:10]
            while key_i < len(sorted_keys) and sorted_keys[key_i] <= d:
                last_val = date_map[sorted_keys[key_i]]
                key_i += 1
            aligned.append(last_val)
        return aligned, round(aligned[0], 4), round(aligned[-1], 4)
    except Exception:
        return None, None, None


def compute_real_return_metrics(
    equity_curve: list[dict[str, Any]] | list[float],
    initial_capital: float,
    years: float,
    bars_per_year: float = 252.0,
    trades: list[dict[str, Any]] | None = None,
    turnover_try: float | None = None,
    usdtry_series: Any = None,
    usdtry_start: float | None = None,
    usdtry_end: float | None = None,
    annual_cpi_pct: float | None = None,
    cpi_series: Any = None,
    gold_series: Any = None,
    gold_return_pct: float | None = None,
    dividend_yield_pct: float = 0.0,
    cost_schedule: BISTCostSchedule | None = None,
    commission_already_deducted: bool = False,
    final_equity_override: float | None = None,
) -> RealReturnMetrics:
    """Compute TRY net, USD, CPI/TMS 29, and gold-deflated return metrics without fake defaults."""
    init_cap = max(0.01, float(initial_capital))
    eff_years = max(float(years), 1.0 / 12.0)
    notes: list[str] = []

    dates: list[str] = []
    gross_curve: list[float] = []
    for i, item in enumerate(equity_curve or []):
        if isinstance(item, dict):
            dates.append(str(item.get("date", i))[:10])
            gross_curve.append(float(item.get("equity", init_cap)))
        else:
            dates.append(str(i))
            gross_curve.append(float(item))

    if not gross_curve:
        gross_curve = [init_cap]
        dates = ["0"]

    final_gross = float(final_equity_override) if final_equity_override is not None else gross_curve[-1]
    if gross_curve[-1] != final_gross:
        gross_curve = list(gross_curve)
        gross_curve[-1] = final_gross

    trade_list = trades if trades is not None else []
    trade_count = len(trade_list)
    if turnover_try is not None:
        eff_turnover = max(0.0, float(turnover_try)) if (trade_count > 0 or turnover_try > 0) else 0.0
        eff_trade_count = max(trade_count, 1) if eff_turnover > 0 else 0
    else:
        eff_turnover = compute_turnover_from_trades(trade_list)
        eff_trade_count = trade_count

    avg_eq = sum(gross_curve) / len(gross_curve)
    div_gross = avg_eq * max(0.0, dividend_yield_pct) / 100.0 * eff_years
    costs = compute_transaction_costs(
        turnover_try=eff_turnover,
        trade_count=eff_trade_count,
        initial_capital=init_cap,
        dividend_gross_try=div_gross,
        cost_schedule=cost_schedule,
    )

    extra_deduction = costs.total_tax_and_bsmv_try if commission_already_deducted else costs.total_cost_try
    net_curve: list[float] = []
    n_pts = len(gross_curve)
    if n_pts == 1:
        net_curve = [max(0.0, final_gross - extra_deduction)]
    else:
        for idx, gv in enumerate(gross_curve):
            frac = idx / (n_pts - 1)
            net_curve.append(max(0.0, gv - extra_deduction * frac))

    try_gross_ret = (final_gross / init_cap - 1.0) * 100.0
    try_net_ret, try_net_cagr, try_net_sharpe, try_net_dd = _compute_curve_stats(
        [init_cap] + net_curve[1:] if len(net_curve) > 1 else [init_cap, net_curve[0]],
        years=eff_years,
        bars_per_year=bars_per_year,
    )
    final_net = round(net_curve[-1], 2)
    try_net_ret = round((final_net / init_cap - 1.0) * 100.0, 2)
    try_net_cagr = round(((final_net / init_cap) ** (1.0 / eff_years) - 1.0) * 100.0, 2) if final_net > 0 else -100.0

    # 1. USD-denominated metrics (strictly only if real FX inputs are provided)
    usd_available = False
    fx_vals = _normalize_numeric_series(usdtry_series, n_pts)
    eff_fx_start: float | None = None
    eff_fx_end: float | None = None
    usd_ret: float | None = None
    usd_cagr: float | None = None
    usd_sharpe: float | None = None
    usd_dd: float | None = None
    usd_curve: list[float] | None = None

    if fx_vals is not None:
        usd_available = True
        eff_fx_start = round(fx_vals[0], 4)
        eff_fx_end = round(fx_vals[-1], 4)
        usd_curve = [v / fx for v, fx in zip(net_curve, fx_vals)]
        usd_init = init_cap / fx_vals[0]
        usd_ret, usd_cagr, usd_sharpe, usd_dd = _compute_curve_stats(
            [usd_init] + usd_curve[1:] if len(usd_curve) > 1 else [usd_init, usd_curve[0]],
            years=eff_years,
            bars_per_year=bars_per_year,
        )
    elif usdtry_start is not None and usdtry_end is not None and usdtry_start > 0 and usdtry_end > 0:
        usd_available = True
        eff_fx_start = round(float(usdtry_start), 4)
        eff_fx_end = round(float(usdtry_end), 4)
        usd_init = init_cap / eff_fx_start
        usd_end_val = final_net / eff_fx_end
        usd_ret = round((usd_end_val / usd_init - 1.0) * 100.0, 2)
        usd_cagr = round(((usd_end_val / usd_init) ** (1.0 / eff_years) - 1.0) * 100.0, 2) if usd_end_val > 0 else -100.0
        notes.append("USD bazlı Sharpe ve MaxDD yalnızca günlük kur serisi sağlandığında hesaplanır.")
    else:
        notes.append("USD/TRY verisi sağlanmadığı için dolar bazlı getiri hesaplanmadı.")

    # 2. CPI & TMS 29 metrics (exact Fisher equation, no hardcoded defaults)
    cpi_available = False
    cpi_vals = _normalize_numeric_series(cpi_series, n_pts)
    eff_annual_cpi: float | None = None
    cpi_mult: float | None = None
    cpi_real_ret: float | None = None
    cpi_real_cagr: float | None = None
    cpi_real_sharpe: float | None = None
    cpi_real_dd: float | None = None
    tms29_mult: float | None = None
    tms29_adj_cagr: float | None = None
    real_curve: list[float] | None = None

    if cpi_vals is not None:
        cpi_available = True
        cpi_mult = round(cpi_vals[-1] / cpi_vals[0], 6)
        eff_annual_cpi = round(((cpi_mult ** (1.0 / eff_years)) - 1.0) * 100.0, 2)
        real_curve = [v / (c / cpi_vals[0]) for v, c in zip(net_curve, cpi_vals)]
        cpi_real_ret, cpi_real_cagr, cpi_real_sharpe, cpi_real_dd = _compute_curve_stats(
            [init_cap] + real_curve[1:] if len(real_curve) > 1 else [init_cap, real_curve[0]],
            years=eff_years,
            bars_per_year=bars_per_year,
        )
        tms29_mult = cpi_mult
        tms29_adj_cagr = fisher_deflate_rate(try_net_cagr, eff_annual_cpi)
    elif annual_cpi_pct is not None and math.isfinite(annual_cpi_pct) and (1.0 + annual_cpi_pct / 100.0) > 1e-9:
        cpi_available = True
        eff_annual_cpi = round(float(annual_cpi_pct), 2)
        cpi_mult = compute_tms29_multiplier(eff_annual_cpi, eff_years)
        if cpi_mult and cpi_mult > 0:
            cpi_base = 1.0 + eff_annual_cpi / 100.0
            real_curve = [
                v / (cpi_base ** (eff_years * (idx / max(1, n_pts - 1))))
                for idx, v in enumerate(net_curve)
            ]
            _, _, cpi_real_sharpe, cpi_real_dd = _compute_curve_stats(
                [init_cap] + real_curve[1:] if len(real_curve) > 1 else [init_cap, real_curve[0]],
                years=eff_years,
                bars_per_year=bars_per_year,
            )
            cpi_real_ret = round((((final_net / init_cap) / cpi_mult) - 1.0) * 100.0, 2)
            cpi_real_cagr = fisher_deflate_rate(try_net_cagr, eff_annual_cpi)
            tms29_mult = cpi_mult
            tms29_adj_cagr = cpi_real_cagr
    else:
        notes.append("TÜFE verisi sağlanmadığı için reel getiri ve TMS 29 düzeltmesi hesaplanmadı.")

    # 3. Gold-deflated metrics (never synthesized from CPI)
    gold_available = False
    gold_vals = _normalize_numeric_series(gold_series, n_pts)
    eff_gold_ret: float | None = None
    gold_real_ret: float | None = None
    gold_real_cagr: float | None = None
    gold_curve: list[float] | None = None

    if gold_vals is not None:
        gold_available = True
        eff_gold_ret = round((gold_vals[-1] / gold_vals[0] - 1.0) * 100.0, 2)
        gold_curve = [v / (g / gold_vals[0]) for v, g in zip(net_curve, gold_vals)]
        gold_real_ret, gold_real_cagr, _, _ = _compute_curve_stats(
            [init_cap] + gold_curve[1:] if len(gold_curve) > 1 else [init_cap, gold_curve[0]],
            years=eff_years,
            bars_per_year=bars_per_year,
        )
    elif gold_return_pct is not None and math.isfinite(gold_return_pct) and (1.0 + gold_return_pct / 100.0) > 1e-9:
        gold_available = True
        eff_gold_ret = round(float(gold_return_pct), 2)
        gold_mult = 1.0 + eff_gold_ret / 100.0
        gold_real_ret = round((((final_net / init_cap) / gold_mult) - 1.0) * 100.0, 2)
        gold_annual = (gold_mult ** (1.0 / eff_years) - 1.0) * 100.0
        gold_real_cagr = fisher_deflate_rate(try_net_cagr, gold_annual)
    else:
        notes.append("Altın verisi sağlanmadığı için altın bazlı reel getiri hesaplanmadı.")

    # Compact deflated series (up to 120 evenly sampled points)
    deflated_out: list[dict[str, Any]] = []
    step = max(1, n_pts // 120)
    indices = list(range(0, n_pts, step))
    if indices[-1] != n_pts - 1:
        indices.append(n_pts - 1)
    for idx in indices:
        pt: dict[str, Any] = {
            "date": dates[idx],
            "try_net": round(net_curve[idx], 2),
        }
        if usd_curve is not None:
            pt["usd_net"] = round(usd_curve[idx], 2)
        if real_curve is not None:
            pt["cpi_real_try"] = round(real_curve[idx], 2)
        if gold_curve is not None:
            pt["gold_real_try"] = round(gold_curve[idx], 2)
        deflated_out.append(pt)

    return RealReturnMetrics(
        initial_capital_try=round(init_cap, 2),
        final_equity_gross_try=round(final_gross, 2),
        final_equity_net_try=final_net,
        years=round(eff_years, 3),
        try_gross_return_pct=round(try_gross_ret, 2),
        try_net_return_pct=try_net_ret,
        try_net_cagr_pct=try_net_cagr,
        try_net_sharpe=try_net_sharpe,
        try_net_max_drawdown_pct=try_net_dd,
        costs=costs.to_dict(),
        usd_available=usd_available,
        usdtry_start=eff_fx_start,
        usdtry_end=eff_fx_end,
        usd_net_return_pct=usd_ret,
        usd_net_cagr_pct=usd_cagr,
        usd_net_sharpe=usd_sharpe,
        usd_net_max_drawdown_pct=usd_dd,
        cpi_available=cpi_available,
        annual_cpi_pct=eff_annual_cpi,
        cpi_multiplier=cpi_mult,
        cpi_real_return_pct=cpi_real_ret,
        cpi_real_cagr_pct=cpi_real_cagr,
        cpi_real_sharpe=cpi_real_sharpe,
        cpi_real_max_drawdown_pct=cpi_real_dd,
        tms29_multiplier=tms29_mult,
        tms29_adjusted_cagr_pct=tms29_adj_cagr,
        gold_available=gold_available,
        gold_return_pct=eff_gold_ret,
        gold_real_return_pct=gold_real_ret,
        gold_real_cagr_pct=gold_real_cagr,
        deflated_series=deflated_out,
        notes_tr=notes,
    )


def compute_tms29_normalization(
    symbol: str = "",
    pe_ratio: float | None = None,
    pb_ratio: float | None = None,
    roe_pct: float | None = None,
    revenue_growth_pct: float | None = None,
    earnings_growth_pct: float | None = None,
    debt_to_equity: float | None = None,
    annual_inflation_pct: float | None = None,
    period_years: float = 1.0,
    monetary_assets_ratio: float | None = None,
    monetary_liabilities_ratio: float | None = None,
    non_monetary_assets_ratio: float | None = None,
    usd_60d_return_pct: float | None = None,
) -> TMS29NormalizationResult:
    """Normalize financial ratios & monetary position impact under TMS 29 (IAS 29)."""
    eff_years = max(1.0 / 12.0, float(period_years))
    estimated_mix = (
        monetary_assets_ratio is None
        or monetary_liabilities_ratio is None
        or non_monetary_assets_ratio is None
    )

    if non_monetary_assets_ratio is None:
        non_m_assets = 0.65
    else:
        non_m_assets = max(0.0, min(1.0, float(non_monetary_assets_ratio)))

    if monetary_assets_ratio is None:
        m_assets = round(1.0 - non_m_assets, 4)
    else:
        m_assets = max(0.0, min(1.0, float(monetary_assets_ratio)))

    if monetary_liabilities_ratio is None:
        if debt_to_equity is not None and debt_to_equity >= 0:
            dte_norm = debt_to_equity / 100.0 if debt_to_equity > 10.0 else debt_to_equity
            m_liab = round(max(0.05, min(0.85, dte_norm / (1.0 + dte_norm))), 4)
        else:
            m_liab = 0.35
    else:
        m_liab = max(0.0, min(1.0, float(monetary_liabilities_ratio)))

    net_mon_pos = round(m_assets - m_liab, 4)
    tms29_mult = compute_tms29_multiplier(annual_inflation_pct, eff_years)

    if tms29_mult is None or annual_inflation_pct is None:
        return TMS29NormalizationResult(
            symbol=symbol,
            annual_inflation_pct=None,
            period_years=round(eff_years, 3),
            tms29_multiplier=None,
            nominal_roe_pct=roe_pct,
            real_roe_pct=None,
            nominal_revenue_growth_pct=revenue_growth_pct,
            real_revenue_growth_pct=None,
            nominal_earnings_growth_pct=earnings_growth_pct,
            real_earnings_growth_pct=None,
            nominal_pe=pe_ratio,
            tms29_adjusted_pe=None,
            nominal_pb=pb_ratio,
            tms29_adjusted_pb=None,
            monetary_assets_ratio=round(m_assets, 4),
            non_monetary_assets_ratio=round(non_m_assets, 4),
            monetary_liabilities_ratio=round(m_liab, 4),
            net_monetary_position_ratio=net_mon_pos,
            estimated_balance_sheet_mix=estimated_mix,
            monetary_gain_loss_pct=None,
            inflation_illusion=False,
            illusion_reasons_tr=["TÜFE enflasyon oranı sağlanmadığı için TMS 29 düzeltmesi hesaplanmadı."],
            data_status="inflation_missing",
        )

    period_inf_pct = (tms29_mult - 1.0) * 100.0
    real_roe = fisher_deflate_rate(roe_pct, annual_inflation_pct)
    real_rev_g = fisher_deflate_rate(revenue_growth_pct, annual_inflation_pct)
    real_eps_g = fisher_deflate_rate(earnings_growth_pct, annual_inflation_pct)

    # Holding net monetary assets erodes purchasing power (-); net monetary liabilities generate gain (+).
    mon_gain_loss_pct = round(-net_mon_pos * period_inf_pct, 2)

    eq_restatement = 1.0 + non_m_assets * (tms29_mult - 1.0)
    adj_pb = round(pb_ratio / eq_restatement, 2) if (pb_ratio is not None and pb_ratio > 0 and eq_restatement > 0) else None

    earn_adj_factor = max(0.05, 1.0 + (mon_gain_loss_pct / 100.0))
    adj_pe = round(pe_ratio / earn_adj_factor, 2) if (pe_ratio is not None and pe_ratio > 0) else None

    reasons: list[str] = []
    if roe_pct is not None and roe_pct > 0 and real_roe is not None and real_roe < 0:
        reasons.append(f"Nominal ROE %{roe_pct:.1f} pozitif olsa da reel ROE (Fisher) %{real_roe:.1f}.")
    if revenue_growth_pct is not None and revenue_growth_pct > 0 and real_rev_g is not None and real_rev_g < 0:
        reasons.append(f"Nominal ciro büyümesi +%{revenue_growth_pct:.1f}, reelde %{real_rev_g:.1f} daralma.")
    if earnings_growth_pct is not None and earnings_growth_pct > 0 and real_eps_g is not None and real_eps_g < 0:
        reasons.append(f"Nominal kâr artışı +%{earnings_growth_pct:.1f}, reelde %{real_eps_g:.1f} erime.")
    if usd_60d_return_pct is not None and usd_60d_return_pct < -1.0 and (revenue_growth_pct or 0.0) > 0:
        reasons.append(f"60 günlük USD getirisi %{usd_60d_return_pct:.1f} ile kur bazında değer kaybı.")
    if mon_gain_loss_pct < -5.0:
        reasons.append(f"Net parasal varlık fazlası nedeniyle tahmini parasal kayıp %{mon_gain_loss_pct:.1f}.")

    return TMS29NormalizationResult(
        symbol=symbol,
        annual_inflation_pct=round(float(annual_inflation_pct), 2),
        period_years=round(eff_years, 3),
        tms29_multiplier=tms29_mult,
        nominal_roe_pct=roe_pct,
        real_roe_pct=real_roe,
        nominal_revenue_growth_pct=revenue_growth_pct,
        real_revenue_growth_pct=real_rev_g,
        nominal_earnings_growth_pct=earnings_growth_pct,
        real_earnings_growth_pct=real_eps_g,
        nominal_pe=pe_ratio,
        tms29_adjusted_pe=adj_pe,
        nominal_pb=pb_ratio,
        tms29_adjusted_pb=adj_pb,
        monetary_assets_ratio=round(m_assets, 4),
        non_monetary_assets_ratio=round(non_m_assets, 4),
        monetary_liabilities_ratio=round(m_liab, 4),
        net_monetary_position_ratio=net_mon_pos,
        estimated_balance_sheet_mix=estimated_mix,
        monetary_gain_loss_pct=mon_gain_loss_pct,
        inflation_illusion=len(reasons) > 0,
        illusion_reasons_tr=reasons,
        data_status="computed",
    )


def enrich_screener_items_tms29(
    items: list[dict[str, Any]],
    usdtry_1y_change_pct: float | None = None,
    annual_cpi_pct: float | None = None,
) -> list[dict[str, Any]]:
    """Attach honest Fisher-deflated USD/CPI real return & inflation illusion flags to screener rows."""
    for item in items:
        perf_1y = item.get("perf_1y_pct")
        try:
            p1y = float(perf_1y) if perf_1y is not None else None
        except Exception:
            p1y = None

        usd_real_1y = (
            fisher_deflate_rate(p1y, usdtry_1y_change_pct)
            if (p1y is not None and usdtry_1y_change_pct is not None)
            else None
        )
        cpi_real_1y = (
            fisher_deflate_rate(p1y, annual_cpi_pct)
            if (p1y is not None and annual_cpi_pct is not None)
            else None
        )
        illusion = False
        if p1y is not None and p1y > 0:
            if (usd_real_1y is not None and usd_real_1y < 0) or (cpi_real_1y is not None and cpi_real_1y < 0):
                illusion = True

        item["usd_real_return_1y_pct"] = usd_real_1y
        item["cpi_real_return_1y_pct"] = cpi_real_1y
        item["inflation_illusion_flag"] = illusion
    return items
