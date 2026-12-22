"""Portfolio Correlation Guard (60-day rolling) & 1,000-Run Monte Carlo Stress Testing (v3.0)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CorrelationGuardResult:
    candidate: str
    passed: bool
    max_corr: float
    most_correlated_with: str | None
    threshold: float
    correlations: dict[str, float]
    note_tr: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MonteCarloResult:
    simulations: int
    trades_sampled: int
    initial_capital: float
    median_final_equity: float
    p5_worst_equity: float          # 95% VaR worst-case equity
    p95_best_equity: float
    median_return_pct: float
    p5_worst_return_pct: float
    median_max_dd_pct: float
    p95_worst_max_dd_pct: float     # 95th percentile worst drawdown
    prob_profit_pct: float
    prob_ruin_25dd_pct: float       # Probability of experiencing >= 25% drawdown
    equity_bands: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RebalanceAction:
    symbol: str
    sector: str
    current_shares: int
    current_price: float
    current_value: float
    current_weight_pct: float
    target_weight_pct: float
    target_value: float
    reduce_shares: int
    freed_cash_try: float
    reason_tr: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["shares_to_sell"] = self.reduce_shares
        d["target_weight"] = self.target_weight_pct
        d["rebalance_reason"] = self.reason_tr
        return d


@dataclass
class RebalancePlan:
    rebalance_needed: bool
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    total_freed_cash_try: float
    overconcentrated_sectors: list[dict[str, Any]]
    high_correlation_pairs: list[dict[str, Any]]
    actions: list[RebalanceAction]
    summary_tr: str
    cash_pct: float = 0.0
    projected_cash_pct: float = 0.0
    low_cash_buffer: bool = False
    viop_hedge: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rebalance_needed": self.rebalance_needed,
            "risk_level": self.risk_level,
            "total_freed_cash_try": round(float(self.total_freed_cash_try), 2),
            "overconcentrated_sectors": self.overconcentrated_sectors,
            "high_correlation_pairs": self.high_correlation_pairs,
            "actions": [a.to_dict() if hasattr(a, "to_dict") else a for a in self.actions],
            "summary_tr": self.summary_tr,
            "cash_pct": round(float(self.cash_pct), 1),
            "projected_cash_pct": round(float(self.projected_cash_pct), 1),
            "low_cash_buffer": bool(self.low_cash_buffer),
            "viop_hedge": self.viop_hedge,
        }


def compute_correlation_matrix(
    ohlcv_map: dict[str, pd.DataFrame],
    window: int = 60,
) -> dict[str, dict[str, float]]:
    """Compute pairwise 60-day daily return correlation matrix across BIST symbols."""
    rets = {}
    for sym, df in ohlcv_map.items():
        if df is not None and len(df) >= 20:
            rets[sym] = df["Close"].pct_change().tail(window)
    if len(rets) < 2:
        return {}
    mat = pd.DataFrame(rets).corr().fillna(0.0)
    return {
        row_sym: {col_sym: round(float(val), 3) for col_sym, val in row.items()}
        for row_sym, row in mat.to_dict().items()
    }


def check_correlation_guard(
    candidate: str,
    open_symbols: list[str],
    ohlcv_map: dict[str, pd.DataFrame],
    threshold: float = 0.78,
    window: int = 60,
) -> CorrelationGuardResult:
    """Block or warn if candidate stock correlates >= threshold with an existing open position."""
    if not open_symbols or candidate not in ohlcv_map:
        return CorrelationGuardResult(
            candidate=candidate,
            passed=True,
            max_corr=0.0,
            most_correlated_with=None,
            threshold=threshold,
            correlations={},
            note_tr="Açık pozisyonlarla yüksek korelasyon tespit edilmedi.",
        )

    sub_map = {s: ohlcv_map[s] for s in set([candidate, *open_symbols]) if s in ohlcv_map}
    mat = compute_correlation_matrix(sub_map, window=window)
    cand_corrs = {
        s: mat.get(candidate, {}).get(s, 0.0)
        for s in open_symbols
        if s != candidate and s in mat.get(candidate, {})
    }

    if not cand_corrs:
        return CorrelationGuardResult(
            candidate=candidate,
            passed=True,
            max_corr=0.0,
            most_correlated_with=None,
            threshold=threshold,
            correlations={},
            note_tr="Korelasyon kontrolü temiz.",
        )

    worst_sym, max_c = max(cand_corrs.items(), key=lambda kv: kv[1])
    passed = max_c < threshold
    note = (
        f"Korelasyon temiz (en yüksek: {worst_sym} ile {max_c:.2f} < {threshold:.2f})."
        if passed
        else f"⚠️ Yüksek korelasyon kilidi: {candidate} ile açık pozisyon {worst_sym} arasında {max_c:.2f} korelasyon (limit {threshold:.2f})!"
    )
    return CorrelationGuardResult(
        candidate=candidate,
        passed=passed,
        max_corr=round(max_c, 3),
        most_correlated_with=worst_sym,
        threshold=threshold,
        correlations=cand_corrs,
        note_tr=note,
    )


def run_monte_carlo(
    trades: list[dict[str, Any]],
    initial_capital: float = 250_000.0,
    simulations: int = 1000,
    seed: int = 42,
) -> MonteCarloResult:
    """Run bootstrap Monte Carlo trade-sequence stress testing on realized backtest trades."""
    if not trades:
        return MonteCarloResult(
            simulations=simulations,
            trades_sampled=0,
            initial_capital=initial_capital,
            median_final_equity=initial_capital,
            p5_worst_equity=initial_capital,
            p95_best_equity=initial_capital,
            median_return_pct=0.0,
            p5_worst_return_pct=0.0,
            median_max_dd_pct=0.0,
            p95_worst_max_dd_pct=0.0,
            prob_profit_pct=0.0,
            prob_ruin_25dd_pct=0.0,
            equity_bands=[],
        )

    # Use fractional equity impact per trade (pnl_try / initial_capital clipped safely)
    pnl_pcts = np.array(
        [np.clip(float(t.get("pnl_try", 0.0)) / max(initial_capital, 1.0), -0.35, 0.80) for t in trades],
        dtype=float,
    )
    n_trades = len(pnl_pcts)
    rng = np.random.default_rng(seed)

    # Vectorized bootstrap resampling with replacement across `simulations` paths
    sampled_idx = rng.integers(0, n_trades, size=(simulations, n_trades))
    sampled_rets = pnl_pcts[sampled_idx]

    # Compounding equity trajectories
    growth = np.cumprod(1.0 + sampled_rets, axis=1)
    paths = initial_capital * np.hstack([np.ones((simulations, 1)), growth])

    final_eqs = paths[:, -1]
    peaks = np.maximum.accumulate(paths, axis=1)
    dds = (paths - peaks) / np.where(peaks > 0, peaks, 1.0) * 100.0
    max_dds = dds.min(axis=1)

    med_eq = float(np.percentile(final_eqs, 50))
    p5_eq = float(np.percentile(final_eqs, 5))
    p95_eq = float(np.percentile(final_eqs, 95))
    med_dd = float(np.percentile(max_dds, 50))
    p95_worst_dd = float(np.percentile(max_dds, 5))  # 5th percentile of negative drawdown = 95% worst DD
    prob_prof = float(np.mean(final_eqs > initial_capital) * 100.0)
    prob_ruin = float(np.mean(max_dds <= -25.0) * 100.0)

    # Compact fan-chart bands (up to 30 steps)
    step = max(1, (n_trades + 1) // 25)
    band_indices = list(range(0, n_trades + 1, step))
    if band_indices[-1] != n_trades:
        band_indices.append(n_trades)

    bands = [
        {
            "trade_num": int(idx),
            "p5": round(float(np.percentile(paths[:, idx], 5)), 0),
            "p50": round(float(np.percentile(paths[:, idx], 50)), 0),
            "p95": round(float(np.percentile(paths[:, idx], 95)), 0),
        }
        for idx in band_indices
    ]

    return MonteCarloResult(
        simulations=simulations,
        trades_sampled=n_trades,
        initial_capital=round(initial_capital, 2),
        median_final_equity=round(med_eq, 2),
        p5_worst_equity=round(p5_eq, 2),
        p95_best_equity=round(p95_eq, 2),
        median_return_pct=round((med_eq / initial_capital - 1.0) * 100.0, 2),
        p5_worst_return_pct=round((p5_eq / initial_capital - 1.0) * 100.0, 2),
        median_max_dd_pct=round(med_dd, 2),
        p95_worst_max_dd_pct=round(p95_worst_dd, 2),
        prob_profit_pct=round(prob_prof, 1),
        prob_ruin_25dd_pct=round(prob_ruin, 1),
        equity_bands=bands,
    )


def compute_tail_risk_summary(
    returns: pd.Series | np.ndarray | list[float],
    portfolio_value: float = 250_000.0,
    horizon_days: int = 1,
) -> dict[str, Any]:
    """Compute VaR/ES (CVaR) summary across Historical, Normal & Cornish-Fisher methods."""
    from bist_bot.risk.stress_test import compute_var_es

    hist = compute_var_es(returns, method="historical", horizon_days=horizon_days, portfolio_value=portfolio_value)
    norm = compute_var_es(returns, method="parametric_normal", horizon_days=horizon_days, portfolio_value=portfolio_value)
    cf = compute_var_es(returns, method="cornish_fisher", horizon_days=horizon_days, portfolio_value=portfolio_value)
    return {
        "horizon_days": int(horizon_days),
        "var_95_pct": hist.var_95_pct,
        "var_99_pct": hist.var_99_pct,
        "es_95_pct": hist.es_95_pct,
        "es_99_pct": hist.es_99_pct,
        "var_95_try": hist.var_95_try,
        "var_99_try": hist.var_99_try,
        "es_95_try": hist.es_95_try,
        "es_99_try": hist.es_99_try,
        "skewness": hist.skewness,
        "excess_kurtosis": hist.excess_kurtosis,
        "daily_vol_pct": hist.daily_vol_pct,
        "annual_vol_pct": hist.annual_vol_pct,
        "methods": {
            "historical": hist.to_dict(),
            "parametric_normal": norm.to_dict(),
            "cornish_fisher": cf.to_dict(),
        },
    }


def generate_portfolio_rebalance_plan(
    positions: list[dict[str, Any]],
    total_equity: float,
    cash: float,
    ohlcv_map: dict[str, pd.DataFrame] | None = None,
    max_sector_pct: float = 30.0,
    correlation_threshold: float = 0.75,
    min_cash_pct: float = 10.0,
) -> RebalancePlan:
    """Generate concrete lot-level rebalancing actions for sector concentration, correlated pairs & cash buffer."""
    valid_positions = [
        p for p in (positions or [])
        if int(p.get("shares") or 0) > 0 and float(p.get("last_price") or 0.0) > 0
    ]
    if not valid_positions or total_equity <= 0:
        cash_pct_empty = 100.0 if cash > 0 else 0.0
        return RebalancePlan(
            rebalance_needed=False,
            risk_level="LOW",
            total_freed_cash_try=0.0,
            overconcentrated_sectors=[],
            high_correlation_pairs=[],
            actions=[],
            summary_tr="Portföyde açık pozisyon bulunmuyor; dengeleme gerekmez.",
            cash_pct=cash_pct_empty,
            projected_cash_pct=cash_pct_empty,
            low_cash_buffer=False,
        )

    cash_val = max(0.0, float(cash))
    cash_pct = round((cash_val / total_equity) * 100.0, 1)
    low_cash_buffer = cash_pct < min_cash_pct

    sector_positions: dict[str, list[dict[str, Any]]] = {}
    sector_values: dict[str, float] = {}

    for p in valid_positions:
        sec = str(p.get("sector") or "Diğer")
        val = float(p.get("shares", 0)) * float(p.get("last_price", 0.0))
        sector_positions.setdefault(sec, []).append(p)
        sector_values[sec] = sector_values.get(sec, 0.0) + val

    overconcentrated: list[dict[str, Any]] = []
    actions_map: dict[str, RebalanceAction] = {}

    for sec, s_val in sorted(sector_values.items(), key=lambda kv: kv[1], reverse=True):
        weight_pct = (s_val / total_equity) * 100.0
        if weight_pct > max_sector_pct:
            excess_try = s_val - (total_equity * (max_sector_pct / 100.0))
            overconcentrated.append({
                "sector": sec,
                "current_weight_pct": round(weight_pct, 1),
                "target_weight_pct": round(max_sector_pct, 1),
                "excess_value_try": round(excess_try, 2),
            })
            sec_pos_sorted = sorted(
                sector_positions[sec],
                key=lambda x: float(x.get("shares", 0)) * float(x.get("last_price", 0.0)),
                reverse=True,
            )
            remaining_excess = excess_try
            for pos in sec_pos_sorted:
                if remaining_excess <= 0:
                    break
                sym = pos["symbol"]
                cur_px = max(0.01, float(pos.get("last_price") or 1.0))
                cur_shares = int(pos.get("shares") or 0)
                cur_val = cur_shares * cur_px
                pos_weight = (cur_val / total_equity) * 100.0

                ratio = cur_val / max(s_val, 1.0)
                trim_target_try = min(remaining_excess, excess_try * ratio)
                if trim_target_try < cur_px * 0.5 and remaining_excess >= cur_px * 0.5:
                    trim_target_try = cur_px
                raw_lots = trim_target_try / cur_px
                trim_shares = int(math.ceil(raw_lots)) if trim_target_try >= cur_px * 0.5 else int(round(raw_lots))
                trim_shares = min(cur_shares, max(0, trim_shares))
                if trim_shares <= 0:
                    continue
                freed = trim_shares * cur_px
                remaining_excess = max(0.0, remaining_excess - freed)
                target_val = max(0.0, cur_val - freed)
                target_w = round((target_val / total_equity) * 100.0, 1)

                actions_map[sym] = RebalanceAction(
                    symbol=sym,
                    sector=sec,
                    current_shares=cur_shares,
                    current_price=round(cur_px, 2),
                    current_value=round(cur_val, 2),
                    current_weight_pct=round(pos_weight, 1),
                    target_weight_pct=target_w,
                    target_value=round(target_val, 2),
                    reduce_shares=trim_shares,
                    freed_cash_try=round(freed, 2),
                    reason_tr=f"Sektör ağırlığı %{weight_pct:.1f} > limit %{max_sector_pct:.0f}. {sec} riskini düşürmek için {trim_shares} lot satış önerilir.",
                )

    high_corr_pairs: list[dict[str, Any]] = []
    if ohlcv_map and len(valid_positions) >= 2:
        mat = compute_correlation_matrix(ohlcv_map, window=60)
        seen_pairs: set[tuple[str, str]] = set()
        pos_symbols = [p["symbol"] for p in valid_positions]
        for i, s1 in enumerate(pos_symbols):
            for s2 in pos_symbols[i + 1:]:
                corr = mat.get(s1, {}).get(s2, 0.0)
                pair_key = tuple(sorted([s1, s2]))
                if corr >= correlation_threshold and pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    high_corr_pairs.append({
                        "symbol_a": s1,
                        "symbol_b": s2,
                        "correlation": round(corr, 2),
                        "threshold": correlation_threshold,
                    })
        high_corr_pairs.sort(key=lambda pair: pair["correlation"], reverse=True)

        for pair in high_corr_pairs:
            s1 = pair["symbol_a"]
            s2 = pair["symbol_b"]
            corr = pair["correlation"]
            if s1 not in actions_map and s2 not in actions_map:
                pos1 = next((p for p in valid_positions if p["symbol"] == s1), None)
                pos2 = next((p for p in valid_positions if p["symbol"] == s2), None)
                if pos1 and pos2:
                    val1 = float(pos1.get("shares", 0)) * float(pos1.get("last_price", 0.0))
                    val2 = float(pos2.get("shares", 0)) * float(pos2.get("last_price", 0.0))
                    target_pos = pos1 if val1 >= val2 else pos2
                    other_sym = s2 if target_pos == pos1 else s1
                    sym = target_pos["symbol"]
                    cur_px = max(0.01, float(target_pos.get("last_price") or 1.0))
                    cur_shares = int(target_pos.get("shares") or 0)
                    cur_val = cur_shares * cur_px
                    pos_weight = (cur_val / total_equity) * 100.0

                    trim_ratio = 0.40 if corr >= 0.90 else (0.33 if corr >= 0.80 else 0.25)
                    trim_shares = max(1, min(cur_shares, int(round(cur_shares * trim_ratio))))
                    freed = trim_shares * cur_px
                    target_val = max(0.0, cur_val - freed)
                    target_w = round((target_val / total_equity) * 100.0, 1)

                    actions_map[sym] = RebalanceAction(
                        symbol=sym,
                        sector=str(target_pos.get("sector") or "Diğer"),
                        current_shares=cur_shares,
                        current_price=round(cur_px, 2),
                        current_value=round(cur_val, 2),
                        current_weight_pct=round(pos_weight, 1),
                        target_weight_pct=target_w,
                        target_value=round(target_val, 2),
                        reduce_shares=trim_shares,
                        freed_cash_try=round(freed, 2),
                        reason_tr=f"{sym} ile {other_sym} arasında {corr:.2f} yüksek korelasyon var. İkili yoğunlaşmayı dağıtmak için {trim_shares} lot azaltım önerilir.",
                    )

    projected_cash = cash_val + sum(a.freed_cash_try for a in actions_map.values())
    projected_cash_pct = round((projected_cash / total_equity) * 100.0, 1)
    if low_cash_buffer and projected_cash_pct < min_cash_pct:
        cash_needed = (total_equity * (min_cash_pct / 100.0)) - projected_cash
        candidates = sorted(
            valid_positions,
            key=lambda p: (
                0 if p["symbol"] not in actions_map else 1,
                -(float(p.get("shares", 0)) * float(p.get("last_price", 0.0))),
            ),
        )
        for pos in candidates:
            if cash_needed <= 0:
                break
            sym = pos["symbol"]
            cur_px = max(0.01, float(pos.get("last_price") or 1.0))
            cur_shares = int(pos.get("shares") or 0)
            cur_val = cur_shares * cur_px
            existing_act = actions_map.get(sym)
            already_trim = existing_act.reduce_shares if existing_act else 0
            avail_shares = cur_shares - already_trim
            if avail_shares <= 0:
                continue
            extra_lots = min(avail_shares, max(1, int(math.ceil(cash_needed / cur_px))))
            new_trim = already_trim + extra_lots
            freed_total = round(new_trim * cur_px, 2)
            target_val = max(0.0, cur_val - freed_total)
            target_w = round((target_val / total_equity) * 100.0, 1)
            pos_weight = (cur_val / total_equity) * 100.0
            if existing_act:
                existing_act.reduce_shares = new_trim
                existing_act.freed_cash_try = freed_total
                existing_act.target_value = round(target_val, 2)
                existing_act.target_weight_pct = target_w
                existing_act.reason_tr += f" Nakit tamponu (%{cash_pct:.1f} < %{min_cash_pct:.0f}) için +{extra_lots} lot eklendi."
            else:
                actions_map[sym] = RebalanceAction(
                    symbol=sym,
                    sector=str(pos.get("sector") or "Diğer"),
                    current_shares=cur_shares,
                    current_price=round(cur_px, 2),
                    current_value=round(cur_val, 2),
                    current_weight_pct=round(pos_weight, 1),
                    target_weight_pct=target_w,
                    target_value=round(target_val, 2),
                    reduce_shares=new_trim,
                    freed_cash_try=freed_total,
                    reason_tr=f"Nakit tamponu %{cash_pct:.1f} < hedef %{min_cash_pct:.0f}. Likiditeyi güçlendirmek için {new_trim} lot azaltım önerilir.",
                )
            cash_needed -= extra_lots * cur_px

    actions = sorted(actions_map.values(), key=lambda a: a.freed_cash_try, reverse=True)
    total_freed = sum(a.freed_cash_try for a in actions)
    projected_cash_pct = round(((cash_val + total_freed) / total_equity) * 100.0, 1)
    rebalance_needed = len(actions) > 0

    max_sec_w = max((s["current_weight_pct"] for s in overconcentrated), default=0.0)
    if max_sec_w >= 45.0 or (len(high_corr_pairs) >= 2 and (max_sec_w >= 35.0 or low_cash_buffer)):
        risk_level = "CRITICAL"
    elif max_sec_w >= 38.0 or (max_sec_w > max_sector_pct and len(high_corr_pairs) >= 1) or (len(high_corr_pairs) >= 1 and low_cash_buffer):
        risk_level = "HIGH"
    elif max_sec_w > max_sector_pct or len(high_corr_pairs) >= 1 or low_cash_buffer:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    if rebalance_needed:
        secs_str = ", ".join(f"{o['sector']} (%{o['current_weight_pct']:.0f})" for o in overconcentrated)
        summary_tr = (
            f"Dengeleme Gerekli ({risk_level}): "
            + (f"Aşırı yoğun sektörler: {secs_str}. " if overconcentrated else "")
            + (f"{len(high_corr_pairs)} yüksek korelasyonlu hisse çifti tespit edildi. " if high_corr_pairs else "")
            + (f"Düşük nakit tamponu (%{cash_pct:.1f}). " if low_cash_buffer else "")
            + f"Toplam {len(actions)} pozisyonda lot azaltımı ile ₺{total_freed:,.2f} nakit serbest bırakılabilir."
        )
    else:
        summary_tr = "Portföy sektör, korelasyon ve nakit dağılımı dengeli. Acil dengeleme veya lot azaltımı gerekmiyor."

    return RebalancePlan(
        rebalance_needed=rebalance_needed,
        risk_level=risk_level,
        total_freed_cash_try=round(total_freed, 2),
        overconcentrated_sectors=overconcentrated,
        high_correlation_pairs=high_corr_pairs,
        actions=actions,
        summary_tr=summary_tr,
        cash_pct=cash_pct,
        projected_cash_pct=projected_cash_pct,
        low_cash_buffer=low_cash_buffer,
    )
