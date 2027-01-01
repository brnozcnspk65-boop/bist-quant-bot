"""Brinson-Fachler Performance Attribution & 5-Factor Rank IC Decay Engine.

Provides:
  1. Single-period and Carino (1999) multi-period linked Brinson-Fachler
     sector attribution (Allocation + Selection + Interaction == Excess Return).
  2. Exact daily portfolio reconstruction for backtest Brinson attribution
     using real capital/notional exposures, mark-to-market daily returns,
     Cash/PPF yield, and universe-weighted distinct benchmark sector returns.
  3. Zero-look-ahead time-series Spearman Rank IC across 5 distinct equity
     factors (momentum, value, quality, size, volatility) evaluated strictly
     against realized forward OHLCV returns for horizons T+1, T+5, T+10, T+20,
     T+60 with time-series IC IR, t-statistics, hit rate, and exponential
     IC Decay half-life estimation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

FIVE_FACTOR_NAMES: tuple[str, ...] = (
    "momentum",
    "value",
    "quality",
    "size",
    "volatility",
)


@dataclass
class BrinsonSectorRow:
    sector: str
    portfolio_weight_pct: float
    benchmark_weight_pct: float
    portfolio_return_pct: float
    benchmark_return_pct: float
    allocation_effect_pct: float
    selection_effect_pct: float
    interaction_effect_pct: float
    total_effect_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BrinsonAttributionResult:
    method: str
    benchmark_name: str
    periods_count: int
    portfolio_return_pct: float
    benchmark_return_pct: float
    total_excess_return_pct: float
    allocation_effect_pct: float
    selection_effect_pct: float
    interaction_effect_pct: float
    reconciliation_error_pct: float
    sectors: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_weight_dict(weights: dict[str, float]) -> dict[str, float]:
    cleaned = {str(k): max(0.0, float(v)) for k, v in weights.items() if math.isfinite(float(v))}
    total = sum(cleaned.values())
    if total <= 1e-12:
        return {}
    return {k: v / total for k, v in cleaned.items()}


def _carino_k(rp: float, rb: float) -> float:
    diff = rp - rb
    if abs(diff) < 1e-8:
        base = max(1e-9, 1.0 + 0.5 * (rp + rb))
        return 1.0 / base
    lp = math.log(max(1e-9, 1.0 + rp))
    lb = math.log(max(1e-9, 1.0 + rb))
    return (lp - lb) / diff


def compute_brinson_fachler(
    portfolio_weights: dict[str, float],
    portfolio_returns: dict[str, float],
    benchmark_weights: dict[str, float],
    benchmark_returns: dict[str, float],
    benchmark_name: str = "XU100",
    normalize_weights: bool = True,
) -> dict[str, Any]:
    """Compute exact single-period Brinson-Fachler attribution.

    Returns are decimals (e.g. 0.05 for +5%). Output fields are percentages.
    Guarantees Allocation + Selection + Interaction == Portfolio Return - Benchmark Return.
    """
    wp = _normalize_weight_dict(portfolio_weights) if normalize_weights else {
        str(k): float(v) for k, v in portfolio_weights.items()
    }
    wb = _normalize_weight_dict(benchmark_weights) if normalize_weights else {
        str(k): float(v) for k, v in benchmark_weights.items()
    }
    sectors = sorted(set(wp) | set(wb))
    if not sectors:
        return BrinsonAttributionResult(
            method="brinson_fachler_single_period",
            benchmark_name=benchmark_name,
            periods_count=0,
            portfolio_return_pct=0.0,
            benchmark_return_pct=0.0,
            total_excess_return_pct=0.0,
            allocation_effect_pct=0.0,
            selection_effect_pct=0.0,
            interaction_effect_pct=0.0,
            reconciliation_error_pct=0.0,
            sectors=[],
        ).to_dict()

    r_p_total = sum(wp.get(s, 0.0) * float(portfolio_returns.get(s, 0.0)) for s in sectors)
    r_b_total = sum(wb.get(s, 0.0) * float(benchmark_returns.get(s, 0.0)) for s in sectors)
    excess = r_p_total - r_b_total

    alloc_sum = 0.0
    sel_sum = 0.0
    inter_sum = 0.0
    rows: list[BrinsonSectorRow] = []

    for s in sectors:
        w_p = wp.get(s, 0.0)
        w_b = wb.get(s, 0.0)
        r_p = float(portfolio_returns.get(s, 0.0))
        r_b = float(benchmark_returns.get(s, 0.0))
        alloc = (w_p - w_b) * (r_b - r_b_total)
        sel = w_b * (r_p - r_b)
        inter = (w_p - w_b) * (r_p - r_b)
        tot = alloc + sel + inter
        alloc_sum += alloc
        sel_sum += sel
        inter_sum += inter
        rows.append(
            BrinsonSectorRow(
                sector=s,
                portfolio_weight_pct=round(w_p * 100.0, 4),
                benchmark_weight_pct=round(w_b * 100.0, 4),
                portfolio_return_pct=round(r_p * 100.0, 4),
                benchmark_return_pct=round(r_b * 100.0, 4),
                allocation_effect_pct=round(alloc * 100.0, 6),
                selection_effect_pct=round(sel * 100.0, 6),
                interaction_effect_pct=round(inter * 100.0, 6),
                total_effect_pct=round(tot * 100.0, 6),
            )
        )

    rows.sort(key=lambda r: abs(r.total_effect_pct), reverse=True)
    recon_err = (alloc_sum + sel_sum + inter_sum) - excess
    return BrinsonAttributionResult(
        method="brinson_fachler_single_period",
        benchmark_name=benchmark_name,
        periods_count=1,
        portfolio_return_pct=round(r_p_total * 100.0, 6),
        benchmark_return_pct=round(r_b_total * 100.0, 6),
        total_excess_return_pct=round(excess * 100.0, 6),
        allocation_effect_pct=round(alloc_sum * 100.0, 6),
        selection_effect_pct=round(sel_sum * 100.0, 6),
        interaction_effect_pct=round(inter_sum * 100.0, 6),
        reconciliation_error_pct=round(recon_err * 100.0, 10),
        sectors=[r.to_dict() for r in rows],
    ).to_dict()


def compute_multi_period_brinson_fachler(
    daily_periods: Sequence[dict[str, Any]],
    benchmark_name: str = "XU100",
) -> dict[str, Any]:
    """Compute Carino (1999) multi-period linked Brinson-Fachler attribution.

    Each element in `daily_periods` must provide decimal dicts:
      - portfolio_weights
      - portfolio_returns
      - benchmark_weights
      - benchmark_returns
    Guarantees linked sum(Allocation + Selection + Interaction) == R_p_cum - R_b_cum.
    """
    if not daily_periods:
        return BrinsonAttributionResult(
            method="brinson_fachler_carino_linked",
            benchmark_name=benchmark_name,
            periods_count=0,
            portfolio_return_pct=0.0,
            benchmark_return_pct=0.0,
            total_excess_return_pct=0.0,
            allocation_effect_pct=0.0,
            selection_effect_pct=0.0,
            interaction_effect_pct=0.0,
            reconciliation_error_pct=0.0,
            sectors=[],
        ).to_dict()

    all_sectors: set[str] = set()
    period_data: list[tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], float, float]] = []
    cum_p = 1.0
    cum_b = 1.0

    for p in daily_periods:
        wp = _normalize_weight_dict(p.get("portfolio_weights") or {})
        wb = _normalize_weight_dict(p.get("benchmark_weights") or {})
        rp_map = {str(k): float(v) for k, v in (p.get("portfolio_returns") or {}).items()}
        rb_map = {str(k): float(v) for k, v in (p.get("benchmark_returns") or {}).items()}
        secs = set(wp) | set(wb)
        if not secs:
            continue
        all_sectors.update(secs)
        r_p_t = sum(wp.get(s, 0.0) * rp_map.get(s, 0.0) for s in secs)
        r_b_t = sum(wb.get(s, 0.0) * rb_map.get(s, 0.0) for s in secs)
        r_p_t = max(-0.9999, r_p_t)
        r_b_t = max(-0.9999, r_b_t)
        cum_p *= 1.0 + r_p_t
        cum_b *= 1.0 + r_b_t
        period_data.append((wp, wb, rp_map, rb_map, r_p_t, r_b_t))

    if not period_data:
        return BrinsonAttributionResult(
            method="brinson_fachler_carino_linked",
            benchmark_name=benchmark_name,
            periods_count=0,
            portfolio_return_pct=0.0,
            benchmark_return_pct=0.0,
            total_excess_return_pct=0.0,
            allocation_effect_pct=0.0,
            selection_effect_pct=0.0,
            interaction_effect_pct=0.0,
            reconciliation_error_pct=0.0,
            sectors=[],
        ).to_dict()

    r_p_cum = cum_p - 1.0
    r_b_cum = cum_b - 1.0
    excess_cum = r_p_cum - r_b_cum
    k_total = _carino_k(r_p_cum, r_b_cum)
    n_per = float(len(period_data))

    sec_sorted = sorted(all_sectors)
    alloc_acc = {s: 0.0 for s in sec_sorted}
    sel_acc = {s: 0.0 for s in sec_sorted}
    inter_acc = {s: 0.0 for s in sec_sorted}
    wp_sum = {s: 0.0 for s in sec_sorted}
    wb_sum = {s: 0.0 for s in sec_sorted}
    rp_comp = {s: 1.0 for s in sec_sorted}
    rb_comp = {s: 1.0 for s in sec_sorted}

    for wp, wb, rp_map, rb_map, r_p_t, r_b_t in period_data:
        gamma_t = _carino_k(r_p_t, r_b_t) / k_total
        for s in sec_sorted:
            w_p = wp.get(s, 0.0)
            w_b = wb.get(s, 0.0)
            r_p = rp_map.get(s, 0.0)
            r_b = rb_map.get(s, 0.0)
            alloc_acc[s] += gamma_t * (w_p - w_b) * (r_b - r_b_t)
            sel_acc[s] += gamma_t * w_b * (r_p - r_b)
            inter_acc[s] += gamma_t * (w_p - w_b) * (r_p - r_b)
            wp_sum[s] += w_p
            wb_sum[s] += w_b
            if w_p > 1e-12:
                rp_comp[s] *= 1.0 + max(-0.9999, r_p)
            if w_b > 1e-12:
                rb_comp[s] *= 1.0 + max(-0.9999, r_b)

    alloc_total = sum(alloc_acc.values())
    sel_total = sum(sel_acc.values())
    inter_total = sum(inter_acc.values())
    recon_err = (alloc_total + sel_total + inter_total) - excess_cum

    rows: list[BrinsonSectorRow] = []
    for s in sec_sorted:
        tot_s = alloc_acc[s] + sel_acc[s] + inter_acc[s]
        rows.append(
            BrinsonSectorRow(
                sector=s,
                portfolio_weight_pct=round((wp_sum[s] / n_per) * 100.0, 4),
                benchmark_weight_pct=round((wb_sum[s] / n_per) * 100.0, 4),
                portfolio_return_pct=round((rp_comp[s] - 1.0) * 100.0, 4),
                benchmark_return_pct=round((rb_comp[s] - 1.0) * 100.0, 4),
                allocation_effect_pct=round(alloc_acc[s] * 100.0, 6),
                selection_effect_pct=round(sel_acc[s] * 100.0, 6),
                interaction_effect_pct=round(inter_acc[s] * 100.0, 6),
                total_effect_pct=round(tot_s * 100.0, 6),
            )
        )
    rows.sort(key=lambda r: abs(r.total_effect_pct), reverse=True)

    return BrinsonAttributionResult(
        method="brinson_fachler_carino_linked",
        benchmark_name=benchmark_name,
        periods_count=len(period_data),
        portfolio_return_pct=round(r_p_cum * 100.0, 6),
        benchmark_return_pct=round(r_b_cum * 100.0, 6),
        total_excess_return_pct=round(excess_cum * 100.0, 6),
        allocation_effect_pct=round(alloc_total * 100.0, 6),
        selection_effect_pct=round(sel_total * 100.0, 6),
        interaction_effect_pct=round(inter_total * 100.0, 6),
        reconciliation_error_pct=round(recon_err * 100.0, 10),
        sectors=[r.to_dict() for r in rows],
    ).to_dict()


def reconstruct_portfolio_daily_brinson(
    trades: Sequence[dict[str, Any]],
    ind_map: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    sim_dates: pd.DatetimeIndex,
    equity_values: np.ndarray,
    daily_cash_rate: float = 0.0,
    benchmark_name: str = "Universe Benchmark",
    xu100_return_pct: float | None = None,
) -> dict[str, Any]:
    """Reconstruct real daily notional sector exposures and benchmark sector returns.

    Uses lagged 20-day dollar turnover (Close * Volume, shifted 1 day) for
    benchmark sector weights so distinct sectors carry distinct weights and
    returns (no equal-weight flat xu_ret shortcut, zero look-ahead bias).
    """
    t_len = min(len(sim_dates), len(equity_values))
    if t_len < 2 or not ind_map:
        return compute_multi_period_brinson_fachler([], benchmark_name=benchmark_name)

    dates = sim_dates[:t_len]
    date_strs = [str(d)[:10] for d in dates]
    date_to_idx = {ds: idx for idx, ds in enumerate(date_strs)}

    close_dict: dict[str, pd.Series] = {}
    turn_dict: dict[str, pd.Series] = {}
    for sym, df in ind_map.items():
        if df is None or df.empty or "Close" not in df.columns:
            continue
        c = df["Close"].astype(float).copy()
        c.index = [str(x)[:10] for x in c.index]
        c = c[~c.index.duplicated(keep="last")].reindex(date_strs).ffill()
        close_dict[sym] = c
        if "Volume" in df.columns:
            v = df["Volume"].astype(float).copy()
            v.index = [str(x)[:10] for x in v.index]
            v = v[~v.index.duplicated(keep="last")].reindex(date_strs).fillna(0.0)
            adv_try = (c * v).rolling(20, min_periods=1).mean().shift(1)
            turn_dict[sym] = adv_try.fillna(0.0)
        else:
            turn_dict[sym] = pd.Series(0.0, index=date_strs, dtype=float)

    if not close_dict:
        return compute_multi_period_brinson_fachler([], benchmark_name=benchmark_name)

    close_df = pd.DataFrame(close_dict, index=date_strs)
    ret_df = close_df.pct_change().fillna(0.0)
    turn_df = pd.DataFrame(turn_dict, index=date_strs)
    symbols = list(close_df.columns)
    sym_sector = {s: str(sector_map.get(s) or "Diğer") for s in symbols}

    parsed_trades: list[tuple[int, int, str, str, int, float, float]] = []
    for tr in trades:
        sym = str(tr.get("symbol") or "")
        if sym not in close_df.columns:
            continue
        ed = str(tr.get("entry_date") or "")[:10]
        xd = str(tr.get("exit_date") or "")[:10]
        if ed not in date_to_idx:
            continue
        e_idx = date_to_idx[ed]
        x_idx = date_to_idx.get(xd, t_len - 1)
        if x_idx < e_idx:
            continue
        shares = int(tr.get("shares") or 0)
        e_px = float(tr.get("entry_price") or 0.0)
        x_px = float(tr.get("exit_price") or 0.0)
        if shares <= 0 or e_px <= 0.0:
            continue
        sec = str(tr.get("sector") or sym_sector.get(sym, "Diğer"))
        parsed_trades.append((e_idx, x_idx, sym, sec, shares, e_px, x_px))

    cash_label = "Nakit / PPF"
    daily_periods: list[dict[str, Any]] = []

    for t in range(1, t_len):
        prev_eq = max(1.0, float(equity_values[t - 1]))
        sec_start: dict[str, float] = {}
        sec_pnl: dict[str, float] = {}

        for e_idx, x_idx, sym, sec, shares, e_px, x_px in parsed_trades:
            if t < e_idx or t > x_idx:
                continue
            c_prev = float(close_df[sym].iloc[t - 1])
            c_curr = float(close_df[sym].iloc[t])
            if not math.isfinite(c_prev) or c_prev <= 0:
                c_prev = e_px
            if not math.isfinite(c_curr) or c_curr <= 0:
                c_curr = c_prev

            if e_idx == t and x_idx == t:
                s_val = shares * e_px
                e_val = shares * (x_px if x_px > 0 else c_curr)
            elif e_idx == t:
                s_val = shares * e_px
                e_val = shares * c_curr
            elif x_idx == t:
                s_val = shares * c_prev
                e_val = shares * (x_px if x_px > 0 else c_curr)
            else:
                s_val = shares * c_prev
                e_val = shares * c_curr

            if s_val <= 0:
                continue
            sec_start[sec] = sec_start.get(sec, 0.0) + s_val
            sec_pnl[sec] = sec_pnl.get(sec, 0.0) + (e_val - s_val)

        tot_invested = sum(sec_start.values())
        denom = max(prev_eq, tot_invested)
        wp: dict[str, float] = {}
        rp: dict[str, float] = {}
        for sec, s_val in sec_start.items():
            wp[sec] = s_val / denom
            rp[sec] = max(-0.95, sec_pnl[sec] / s_val)
        cash_w = max(0.0, 1.0 - sum(wp.values()))
        if cash_w > 1e-9:
            wp[cash_label] = cash_w
            rp[cash_label] = max(0.0, float(daily_cash_rate))

        turn_row = turn_df.iloc[t]
        tot_turn = float(turn_row.sum())
        wb_raw: dict[str, float] = {}
        rb_num: dict[str, float] = {}
        use_turn = tot_turn > 1e-6
        for sym in symbols:
            w_sym = float(turn_row[sym]) / tot_turn if use_turn else (1.0 / len(symbols))
            if w_sym <= 0:
                continue
            sec = sym_sector[sym]
            r_sym = float(ret_df[sym].iloc[t])
            if not math.isfinite(r_sym):
                r_sym = 0.0
            wb_raw[sec] = wb_raw.get(sec, 0.0) + w_sym
            rb_num[sec] = rb_num.get(sec, 0.0) + w_sym * r_sym

        rb: dict[str, float] = {}
        for sec, w_sec in wb_raw.items():
            rb[sec] = rb_num[sec] / w_sec if w_sec > 1e-12 else 0.0

        daily_periods.append(
            {
                "date": date_strs[t],
                "portfolio_weights": wp,
                "portfolio_returns": rp,
                "benchmark_weights": wb_raw,
                "benchmark_returns": rb,
            }
        )

    res = compute_multi_period_brinson_fachler(daily_periods, benchmark_name=benchmark_name)
    res["benchmark_weight_basis"] = "lagged_20d_turnover_proxy"
    if xu100_return_pct is not None:
        res["xu100_return_pct"] = round(float(xu100_return_pct), 4)
        res["benchmark_vs_xu100_diff_pct"] = round(
            float(res.get("benchmark_return_pct", 0.0)) - float(xu100_return_pct), 4
        )
    return res


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_vals[j] - sorted_vals[i]) < 1e-12:
            j += 1
        avg = 0.5 * (i + (j - 1)) + 1.0
        ranks[order[i:j]] = avg
        i = j
    return ranks


def compute_spearman_rank_ic(
    factor_values: Sequence[float | None],
    forward_returns: Sequence[float | None],
) -> float | None:
    """Compute cross-sectional Spearman rank correlation between factor and forward returns."""
    xs: list[float] = []
    ys: list[float] = []
    for fv, fr in zip(factor_values, forward_returns):
        if fv is None or fr is None:
            continue
        try:
            xf = float(fv)
            yf = float(fr)
        except (TypeError, ValueError):
            continue
        if math.isfinite(xf) and math.isfinite(yf):
            xs.append(xf)
            ys.append(yf)
    if len(xs) < 3:
        return None
    rx = _average_ranks(np.asarray(xs, dtype=float))
    ry = _average_ranks(np.asarray(ys, dtype=float))
    rx -= float(np.mean(rx))
    ry -= float(np.mean(ry))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return None
    corr = float(np.sum(rx * ry) / denom)
    return max(-1.0, min(1.0, corr))


def fit_ic_decay_half_life(
    horizons: Sequence[int],
    ic_values: Sequence[float | None],
) -> dict[str, Any]:
    """Fit exponential decay |IC(h)| = IC_0 * exp(-lambda * h) along the dominant IC sign.

    Returns half-life in trading days when IC decays (lambda > 0). Returns None
    when fewer than 2 same-sign positive points exist or IC does not decay.
    """
    pairs = [
        (float(h), float(ic))
        for h, ic in zip(horizons, ic_values)
        if h > 0 and ic is not None and math.isfinite(float(ic))
    ]
    if len(pairs) < 2:
        return {
            "half_life_days": None,
            "decay_lambda": None,
            "ic_0": None,
            "r_squared": None,
            "dominant_sign": None,
            "fitted_by_horizon": {},
        }

    sign = 1.0 if sum(v for _, v in pairs) >= 0.0 else -1.0
    pos_pairs = [(h, v * sign) for h, v in pairs if (v * sign) > 1e-4]
    if len(pos_pairs) < 2:
        return {
            "half_life_days": None,
            "decay_lambda": None,
            "ic_0": None,
            "r_squared": None,
            "dominant_sign": "positive" if sign > 0 else "negative",
            "fitted_by_horizon": {},
        }

    hs = np.array([h for h, _ in pos_pairs], dtype=float)
    lns = np.log(np.array([y for _, y in pos_pairs], dtype=float))
    h_mean = float(np.mean(hs))
    ln_mean = float(np.mean(lns))
    var_h = float(np.sum((hs - h_mean) ** 2))
    if var_h <= 1e-12:
        return {
            "half_life_days": None,
            "decay_lambda": None,
            "ic_0": None,
            "r_squared": None,
            "dominant_sign": "positive" if sign > 0 else "negative",
            "fitted_by_horizon": {},
        }

    slope = float(np.sum((hs - h_mean) * (lns - ln_mean)) / var_h)
    intercept = ln_mean - slope * h_mean
    pred = intercept + slope * hs
    ss_res = float(np.sum((lns - pred) ** 2))
    ss_tot = float(np.sum((lns - ln_mean) ** 2))
    r_sq = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    decay_lam = -slope
    ic_0 = sign * math.exp(max(-20.0, min(20.0, intercept)))
    half_life = (math.log(2.0) / decay_lam) if decay_lam > 1e-6 else None
    fitted = {
        str(int(h)): round(float(ic_0 * math.exp(-decay_lam * float(h))), 6)
        for h in horizons
        if h > 0
    }
    return {
        "half_life_days": round(half_life, 2) if half_life is not None else None,
        "decay_lambda": round(decay_lam, 6),
        "ic_0": round(ic_0, 6),
        "r_squared": round(max(0.0, min(1.0, r_sq)), 4),
        "dominant_sign": "positive" if sign > 0 else "negative",
        "fitted_by_horizon": fitted,
    }


def _extract_value_signal(fund: dict[str, Any] | None) -> float | None:
    if not fund:
        return None
    parts: list[float] = []
    pe = fund.get("pe_ratio")
    pb = fund.get("pb_ratio")
    try:
        pe_f = float(pe) if pe is not None else None
        if pe_f is not None and math.isfinite(pe_f) and 0.5 <= pe_f <= 100.0:
            parts.append(100.0 / pe_f)
    except (TypeError, ValueError):
        pass
    try:
        pb_f = float(pb) if pb is not None else None
        if pb_f is not None and math.isfinite(pb_f) and 0.05 <= pb_f <= 25.0:
            parts.append(10.0 / pb_f)
    except (TypeError, ValueError):
        pass
    return float(np.mean(parts)) if parts else None


def _extract_quality_signal(fund: dict[str, Any] | None) -> float | None:
    if not fund:
        return None
    parts: list[float] = []
    fsc = fund.get("fund_score")
    roe = fund.get("roe_pct")
    piot = fund.get("piotroski_score")
    try:
        if fsc is not None and math.isfinite(float(fsc)):
            parts.append(float(fsc))
    except (TypeError, ValueError):
        pass
    try:
        if roe is not None and math.isfinite(float(roe)):
            parts.append(50.0 + max(-40.0, min(60.0, float(roe))) * 0.8)
    except (TypeError, ValueError):
        pass
    try:
        if piot is not None and math.isfinite(float(piot)):
            parts.append(max(0.0, min(100.0, (float(piot) / 9.0) * 100.0)))
    except (TypeError, ValueError):
        pass
    return float(np.mean(parts)) if parts else None


def _extract_market_cap(fund: dict[str, Any] | None) -> float | None:
    if not fund:
        return None
    for key in ("market_cap_try", "market_cap"):
        val = fund.get(key)
        if val is None:
            continue
        try:
            vf = float(val)
            if math.isfinite(vf) and vf > 0:
                return vf
        except (TypeError, ValueError):
            continue
    return None


def compute_time_series_factor_ic_decay(
    ohlcv_map: dict[str, pd.DataFrame],
    fundamentals_map: dict[str, dict[str, Any]] | None = None,
    fundamentals_panel: dict[str, dict[str, dict[str, Any]]] | None = None,
    horizons: Sequence[int] = (1, 5, 10, 20, 60),
    step: int = 5,
    min_cross_section: int = 5,
    min_lookback: int = 20,
) -> dict[str, Any]:
    """Compute true predictive time-series Spearman Rank IC & decay half-life.

    Strictly zero look-ahead:
      - Factor scores at rebalance date t use only prices/volumes <= t.
      - Forward returns for horizon h use Close[t + h] / Close[t] - 1.0.
      - Horizons without sufficient future bars are reported as unavailable
        (never fabricated, interpolated, or backfilled from shorter horizons).
      - IC IR is computed across the time-series of cross-sectional IC snapshots
        for each horizon independently (mean / std_ddof1).
    """
    clean_horizons = sorted({int(h) for h in horizons if int(h) > 0})
    if not clean_horizons:
        clean_horizons = [1, 5, 10, 20, 60]
    step_i = max(1, int(step))
    min_cs = max(3, int(min_cross_section))
    lb = max(5, int(min_lookback))

    close_cols: dict[str, pd.Series] = {}
    vol_cols: dict[str, pd.Series] = {}
    for sym, df in ohlcv_map.items():
        if df is None or df.empty or "Close" not in df.columns:
            continue
        c = df["Close"].astype(float).copy()
        c.index = [str(x)[:10] for x in c.index]
        c = c[~c.index.duplicated(keep="last")]
        close_cols[str(sym).upper()] = c
        if "Volume" in df.columns:
            v = df["Volume"].astype(float).copy()
            v.index = [str(x)[:10] for x in v.index]
            v = v[~v.index.duplicated(keep="last")]
            vol_cols[str(sym).upper()] = v

    symbols = sorted(close_cols.keys())
    all_dates = sorted({dt for s in close_cols.values() for dt in s.index})
    if len(symbols) < min_cs or len(all_dates) <= lb + min(clean_horizons):
        empty_factors = {
            f: {
                "factor": f,
                "horizons": {
                    str(h): {
                        "available": False,
                        "horizon_days": h,
                        "n_snapshots": 0,
                        "ic_mean": None,
                        "ic_std": None,
                        "ic_ir": None,
                        "t_stat": None,
                        "hit_rate_pct": None,
                        "avg_cross_section_n": 0.0,
                    }
                    for h in clean_horizons
                },
                "half_life_days": None,
                "decay_lambda": None,
                "ic_0": None,
                "r_squared": None,
                "dominant_sign": None,
                "fitted_by_horizon": {},
            }
            for f in FIVE_FACTOR_NAMES
        }
        return {
            "methodology": "time_series_spearman_rank_ic_no_lookahead",
            "horizons": clean_horizons,
            "step_days": step_i,
            "total_symbols": len(symbols),
            "total_dates": len(all_dates),
            "fundamental_bias_warning": "none",
            "size_source": "none",
            "factors": empty_factors,
            "summary": {"best_factor_by_abs_ic_ir": None},
        }

    close_df = pd.DataFrame(close_cols).reindex(all_dates).sort_index()
    vol_df = pd.DataFrame(vol_cols).reindex(all_dates).sort_index() if vol_cols else pd.DataFrame(index=all_dates)
    ret_df = close_df.pct_change(fill_method=None)
    adv_try_df = (close_df * vol_df.reindex(columns=symbols)).rolling(lb, min_periods=max(3, lb // 4)).mean()

    ic_snapshots: dict[str, dict[int, list[float]]] = {
        f: {h: [] for h in clean_horizons} for f in FIVE_FACTOR_NAMES
    }
    cs_counts: dict[str, dict[int, list[int]]] = {
        f: {h: [] for h in clean_horizons} for f in FIVE_FACTOR_NAMES
    }
    used_mcap = False
    used_adv = False
    f_panel = fundamentals_panel or None
    f_map = fundamentals_map or None
    max_idx = len(all_dates) - 1

    for t in range(lb, max_idx, step_i):
        dt_str = all_dates[t]
        fund_t = f_panel.get(dt_str) if f_panel is not None else f_map

        c_now = close_df.iloc[t]
        c_lb = close_df.iloc[t - lb]
        c_60 = close_df.iloc[t - 60] if t >= 60 else None
        vol_slice = ret_df.iloc[max(1, t - lb + 1) : t + 1].std(ddof=1) * math.sqrt(252.0)
        adv_row = adv_try_df.iloc[t]

        factor_vals: dict[str, list[float | None]] = {f: [] for f in FIVE_FACTOR_NAMES}
        for sym in symbols:
            cn = float(c_now[sym]) if pd.notna(c_now[sym]) else float("nan")
            cl = float(c_lb[sym]) if pd.notna(c_lb[sym]) else float("nan")
            if math.isfinite(cn) and math.isfinite(cl) and cl > 0:
                m20 = cn / cl - 1.0
                if c_60 is not None and pd.notna(c_60[sym]) and float(c_60[sym]) > 0:
                    m60 = cn / float(c_60[sym]) - 1.0
                    factor_vals["momentum"].append(0.60 * m20 + 0.40 * m60)
                else:
                    factor_vals["momentum"].append(m20)
            else:
                factor_vals["momentum"].append(None)

            v_val = float(vol_slice[sym]) if sym in vol_slice.index and pd.notna(vol_slice[sym]) else float("nan")
            factor_vals["volatility"].append(v_val if math.isfinite(v_val) else None)

            fund_sym = fund_t.get(sym) if fund_t else None
            factor_vals["value"].append(_extract_value_signal(fund_sym))
            factor_vals["quality"].append(_extract_quality_signal(fund_sym))

            mcap = _extract_market_cap(fund_sym)
            if mcap is not None:
                factor_vals["size"].append(math.log(mcap))
                used_mcap = True
            else:
                adv_v = float(adv_row[sym]) if sym in adv_row.index and pd.notna(adv_row[sym]) else float("nan")
                if math.isfinite(adv_v) and adv_v > 0:
                    factor_vals["size"].append(math.log(adv_v))
                    used_adv = True
                else:
                    factor_vals["size"].append(None)

        for h in clean_horizons:
            if t + h >= len(all_dates):
                continue
            c_fut = close_df.iloc[t + h]
            fwd_rets: list[float | None] = []
            for sym in symbols:
                cn = float(c_now[sym]) if pd.notna(c_now[sym]) else float("nan")
                cf = float(c_fut[sym]) if pd.notna(c_fut[sym]) else float("nan")
                if math.isfinite(cn) and math.isfinite(cf) and cn > 0:
                    fwd_rets.append(cf / cn - 1.0)
                else:
                    fwd_rets.append(None)

            for f in FIVE_FACTOR_NAMES:
                fvs = factor_vals[f]
                n_valid = sum(
                    1 for fv, fr in zip(fvs, fwd_rets) if fv is not None and fr is not None
                )
                if n_valid < min_cs:
                    continue
                ic = compute_spearman_rank_ic(fvs, fwd_rets)
                if ic is not None:
                    ic_snapshots[f][h].append(ic)
                    cs_counts[f][h].append(n_valid)

    factors_out: dict[str, Any] = {}
    best_factor: str | None = None
    best_abs_ir = -1.0

    for f in FIVE_FACTOR_NAMES:
        h_out: dict[str, dict[str, Any]] = {}
        ic_means_seq: list[float | None] = []
        factor_best_ir = -1.0

        for h in clean_horizons:
            series = ic_snapshots[f][h]
            n_snap = len(series)
            if n_snap == 0:
                h_out[str(h)] = {
                    "available": False,
                    "horizon_days": h,
                    "n_snapshots": 0,
                    "ic_mean": None,
                    "ic_std": None,
                    "ic_ir": None,
                    "t_stat": None,
                    "hit_rate_pct": None,
                    "avg_cross_section_n": 0.0,
                }
                ic_means_seq.append(None)
                continue

            arr = np.asarray(series, dtype=float)
            ic_mean = float(np.mean(arr))
            ic_std = float(np.std(arr, ddof=1)) if n_snap >= 2 else 0.0
            ic_ir = (ic_mean / ic_std) if (n_snap >= 2 and ic_std > 1e-12) else 0.0
            t_stat = (ic_mean / (ic_std / math.sqrt(n_snap))) if (n_snap >= 2 and ic_std > 1e-12) else 0.0
            hit_rate = float(np.mean(arr > 0.0) * 100.0)
            avg_n = float(np.mean(cs_counts[f][h]))

            h_out[str(h)] = {
                "available": True,
                "horizon_days": h,
                "n_snapshots": n_snap,
                "ic_mean": round(ic_mean, 6),
                "ic_std": round(ic_std, 6),
                "ic_ir": round(ic_ir, 4),
                "t_stat": round(t_stat, 4),
                "hit_rate_pct": round(hit_rate, 2),
                "avg_cross_section_n": round(avg_n, 1),
            }
            ic_means_seq.append(ic_mean)
            factor_best_ir = max(factor_best_ir, abs(ic_ir))

        decay = fit_ic_decay_half_life(clean_horizons, ic_means_seq)
        if factor_best_ir > best_abs_ir and factor_best_ir >= 0:
            best_abs_ir = factor_best_ir
            best_factor = f

        factors_out[f] = {
            "factor": f,
            "horizons": h_out,
            **decay,
        }

    if f_panel is not None:
        fund_bias = "point_in_time_panel"
    elif f_map is not None:
        fund_bias = "static_fundamental_snapshot"
    else:
        fund_bias = "none"

    if used_mcap and used_adv:
        size_src = "market_cap+adv_turnover_proxy"
    elif used_mcap:
        size_src = "market_cap"
    elif used_adv:
        size_src = "adv_turnover_proxy"
    else:
        size_src = "none"

    return {
        "methodology": "time_series_spearman_rank_ic_no_lookahead",
        "horizons": clean_horizons,
        "step_days": step_i,
        "total_symbols": len(symbols),
        "total_dates": len(all_dates),
        "fundamental_bias_warning": fund_bias,
        "size_source": size_src,
        "factors": factors_out,
        "summary": {
            "best_factor_by_abs_ic_ir": best_factor,
            "best_abs_ic_ir": round(best_abs_ir, 4) if best_abs_ir >= 0 else None,
        },
    }


def compute_holding_network_attribution(
    positions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Decompose portfolio-level Holding NAV arbitrage, Lead-Lag spillover, and contagion risk drag.

    Each position dict accepts:
      - symbol: str
      - weight: float (decimal portfolio weight, e.g. 0.25)
      - nav_discount_pct: float | None (positive = discount to NAV)
      - lead_lag_alpha: float | None (percentage points predicted spillover)
      - contagion_risk: float | None (0..100 systemic contagion score)
    Only observed non-null metrics contribute (zero fabricated inputs).
    """
    rows: list[dict[str, Any]] = []
    tot_nav = 0.0
    tot_ll = 0.0
    tot_contagion_drag = 0.0
    total_weight = 0.0

    for pos in positions:
        sym = str(pos.get("symbol") or "").upper().strip()
        if not sym:
            continue
        try:
            w = float(pos.get("weight") or 0.0)
        except (TypeError, ValueError):
            w = 0.0
        if not math.isfinite(w) or w <= 0.0:
            continue
        total_weight += w

        nav_disc = pos.get("nav_discount_pct")
        nav_contrib = 0.0
        if nav_disc is not None:
            try:
                nd = float(nav_disc)
                if math.isfinite(nd):
                    nav_contrib = w * (nd * 0.15)
            except (TypeError, ValueError):
                nav_contrib = 0.0

        ll_raw = pos.get("lead_lag_alpha")
        ll_contrib = 0.0
        if ll_raw is not None:
            try:
                ll = float(ll_raw)
                if math.isfinite(ll):
                    ll_contrib = w * ll
            except (TypeError, ValueError):
                ll_contrib = 0.0

        cont_raw = pos.get("contagion_risk")
        cont_drag = 0.0
        if cont_raw is not None:
            try:
                cr = max(0.0, min(100.0, float(cont_raw)))
                if cr >= 60.0:
                    cont_drag = -w * ((cr - 50.0) * 0.05)
            except (TypeError, ValueError):
                cont_drag = 0.0

        net_c = nav_contrib + ll_contrib + cont_drag
        tot_nav += nav_contrib
        tot_ll += ll_contrib
        tot_contagion_drag += cont_drag
        rows.append(
            {
                "symbol": sym,
                "weight_pct": round(w * 100.0, 2),
                "nav_arbitrage_contrib_pct": round(nav_contrib, 4),
                "lead_lag_contrib_pct": round(ll_contrib, 4),
                "contagion_risk_drag_pct": round(cont_drag, 4),
                "net_network_contrib_pct": round(net_c, 4),
            }
        )

    net_total = tot_nav + tot_ll + tot_contagion_drag
    rows.sort(key=lambda r: abs(r["net_network_contrib_pct"]), reverse=True)
    return {
        "methodology": "holding_nav_lead_lag_contagion_attribution",
        "positions_count": len(rows),
        "total_weight_pct": round(total_weight * 100.0, 2),
        "nav_arbitrage_effect_pct": round(tot_nav, 4),
        "lead_lag_effect_pct": round(tot_ll, 4),
        "contagion_risk_drag_pct": round(tot_contagion_drag, 4),
        "net_network_alpha_pct": round(net_total, 4),
        "reconciliation_error_pct": round((tot_nav + tot_ll + tot_contagion_drag) - net_total, 10),
        "positions": rows,
    }
