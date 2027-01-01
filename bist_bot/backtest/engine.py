"""Bar-by-bar realistic BIST Swing Backtest Engine (zero lookahead bias).

Simulates:
- Entry on next-bar Open after BUY / STRONG_BUY signal (with slippage & commission)
- Dynamic ATR Stop-Loss checked against bar Low
- Partial Take-Profit (50% exit at TP1 = 2R) + move Stop to Breakeven
- Full Take-Profit at TP2 = 3.5R or SuperTrend trailing stop / SELL reversal
- Full statistical metrics + Buy & Hold benchmark comparison
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bist_bot.analytics.real_return import (
    BISTCostSchedule,
    align_series_to_equity_curve,
    compute_real_return_metrics,
)
from bist_bot.backtest.market_impact import simulate_order_execution
from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.indicators.technical import compute_indicators
from bist_bot.risk.manager import build_trade_plan
from bist_bot.strategy.scoring import score_bar


@dataclass
class BacktestTrade:
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int
    pnl_try: float
    pnl_pct: float
    r_multiple: float
    exit_reason: str
    holding_bars: int
    entry_score: float
    slippage_bps: float = 0.0
    algo_mode: str = "INSTANT"


@dataclass
class BacktestResult:
    symbol: str
    timeframe: str
    start_date: str
    end_date: str
    bars_tested: int
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    buy_and_hold_pct: float
    alpha_vs_bh_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    avg_win_pct: float
    avg_loss_pct: float
    expectancy_try: float
    avg_holding_bars: float
    equity_curve: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    algo_mode: str = "INSTANT"
    avg_slippage_bps: float = 0.0
    total_impact_cost_try: float = 0.0
    try_net_return_pct: float | None = None
    try_net_cagr_pct: float | None = None
    try_net_sharpe: float | None = None
    try_net_max_drawdown_pct: float | None = None
    brokerage_commission_try: float = 0.0
    exchange_fee_try: float = 0.0
    bsmv_try: float = 0.0
    dividend_withholding_try: float = 0.0
    total_tax_and_bsmv_try: float = 0.0
    total_transaction_cost_try: float = 0.0
    total_turnover_try: float = 0.0
    usd_net_return_pct: float | None = None
    usd_net_cagr_pct: float | None = None
    usd_net_sharpe: float | None = None
    usd_net_max_drawdown_pct: float | None = None
    cpi_real_return_pct: float | None = None
    cpi_real_cagr_pct: float | None = None
    tms29_multiplier: float | None = None
    tms29_adjusted_cagr_pct: float | None = None
    gold_real_return_pct: float | None = None
    real_return_metrics: dict[str, Any] = field(default_factory=dict)
    pit_enabled: bool = False
    pit_as_of_date: str | None = None
    pit_diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_backtest(
    symbol: str,
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    timeframe: str = "1d",
    initial_capital: float = 250_000.0,
    buy_threshold: float = 35.0,
    sell_threshold: float = -30.0,
    use_regime_filter: bool = True,
    config: BotConfig | None = None,
    precomputed_ind: pd.DataFrame | None = None,
    precomputed_bench_bull: pd.Series | None = None,
    use_market_impact: bool = False,
    algo_mode: str = "INSTANT",
    num_slices: int = 8,
    atr_stop_multiplier: float | None = None,
    tp1_r_multiple: float | None = None,
    tp2_r_multiple: float | None = None,
    trail_atr_multiplier: float = 2.5,
    usdtry_df: pd.DataFrame | None = None,
    annual_cpi_pct: float | None = None,
    gold_df: pd.DataFrame | None = None,
    gold_return_pct: float | None = None,
    dividend_yield_pct: float = 0.0,
    cost_schedule: BISTCostSchedule | None = None,
    as_of_date: str | None = None,
    use_pit: bool | None = None,
) -> BacktestResult:
    """Execute an event-driven bar-by-bar backtest on a single BIST stock."""
    cfg = config or DEFAULT_CONFIG
    if atr_stop_multiplier is not None or tp1_r_multiple is not None or tp2_r_multiple is not None:
        from copy import deepcopy

        cfg = deepcopy(cfg)
        if atr_stop_multiplier is not None:
            cfg.risk.atr_stop_multiplier = max(0.5, float(atr_stop_multiplier))
        if tp1_r_multiple is not None:
            cfg.risk.tp1_r_multiple = max(0.5, float(tp1_r_multiple))
        if tp2_r_multiple is not None:
            cfg.risk.tp2_r_multiple = max(cfg.risk.tp1_r_multiple + 0.25, float(tp2_r_multiple))
    eff_trail_mult = max(1.0, float(trail_atr_multiplier))

    # EPIC-24: Point-in-Time Adjustment & As-Of Look-Ahead Isolation
    eff_use_pit = bool(use_pit) if use_pit is not None else bool(config and getattr(config, "use_pit", False))
    eff_as_of = str(as_of_date)[:10] if as_of_date else (str(df.index[-1])[:10] if len(df) > 0 else "")
    pit_diag: dict[str, Any] = {
        "pit_enabled": eff_use_pit,
        "as_of_date": eff_as_of,
        "actions_applied": 0,
        "actions": [],
        "bars_truncated": 0,
        "lookahead_isolated": False,
    }
    if eff_use_pit and len(df) > 0:
        from bist_bot.data.point_in_time import PITManager

        pit = PITManager(str(cfg.cache_db_path))
        orig_bars = len(df)
        df, actions_meta = pit.apply_pit_adjustments_with_meta(df, symbol, as_of=eff_as_of)
        if benchmark_df is not None and len(benchmark_df) > 0 and eff_as_of:
            b_dates = pd.to_datetime(benchmark_df.index).strftime("%Y-%m-%d")
            benchmark_df = benchmark_df.loc[b_dates <= eff_as_of].copy()
        pit_diag = {
            "pit_enabled": True,
            "as_of_date": eff_as_of,
            "actions_applied": len(actions_meta),
            "actions": actions_meta,
            "bars_truncated": max(0, orig_bars - len(df)),
            "lookahead_isolated": True,
        }
        if precomputed_ind is not None and (len(actions_meta) > 0 or pit_diag["bars_truncated"] > 0):
            precomputed_ind = None

    ind = precomputed_ind if precomputed_ind is not None else compute_indicators(df, benchmark_df=benchmark_df)

    # Pre-compute benchmark EMA50/EMA200 for zero-lookahead daily regime gating
    bench_bull_series: pd.Series | None = None
    if use_regime_filter:
        if precomputed_bench_bull is not None:
            bench_bull_series = precomputed_bench_bull.reindex(ind.index, method="ffill").fillna(True)
        elif benchmark_df is not None and len(benchmark_df) >= 60:
            b_ind = compute_indicators(benchmark_df)
            b_ok = (b_ind["Close"] >= b_ind["EMA50"]) | (b_ind["EMA50"] >= b_ind["EMA200"])
            bench_bull_series = b_ok.reindex(ind.index, method="ffill").fillna(True)

    warmup = min(65, max(25, len(ind) // 5))
    if len(ind) <= warmup + 5:
        raise ValueError(f"{symbol} için backtest adına yeterli tarihsel bar yok ({len(ind)} bar).")

    cash = float(initial_capital)
    comm = cfg.risk.commission_rate
    slip = cfg.risk.slippage_rate
    algo_norm = str(algo_mode or "INSTANT").strip().upper()
    if algo_norm not in ("INSTANT", "TWAP", "VWAP"):
        algo_norm = "INSTANT"

    if "Volume" in ind.columns:
        adv_series = ind["Volume"].rolling(20, min_periods=1).mean().shift(1).bfill().fillna(1_000_000.0)
    else:
        adv_series = pd.Series(1_000_000.0, index=ind.index)
    vol_series = (ind["ATR"] / ind["Close"].replace(0.0, np.nan)).fillna(0.025).clip(lower=0.005, upper=0.12)
    slip_samples_bps: list[float] = []
    total_impact_cost_try = 0.0

    def _exec_fill(ref_price: float, side: str, shares_qty: int, bar_idx: int) -> tuple[float, float, float]:
        if not use_market_impact or shares_qty <= 0 or ref_price <= 0:
            px = ref_price * (1.0 + slip) if side == "BUY" else ref_price * (1.0 - slip)
            bps = slip * 10_000.0
            cost_try = shares_qty * ref_price * slip
            return px, bps, cost_try
        rep = simulate_order_execution(
            symbol=symbol,
            side=side,
            shares=shares_qty,
            reference_price=ref_price,
            adv_shares=max(1.0, float(adv_series.iloc[bar_idx])),
            daily_volatility=float(vol_series.iloc[bar_idx]),
            algo_mode=algo_norm,
            num_slices=num_slices,
        )
        return rep.avg_execution_price, rep.total_slippage_bps, rep.total_impact_cost_try

    # Open position state
    pos_shares = 0
    pos_entry_price = 0.0
    pos_entry_idx = 0
    pos_entry_date = ""
    pos_entry_score = 0.0
    pos_entry_slip_bps = 0.0
    pos_stop = 0.0
    pos_initial_risk = 0.0
    pos_tp1 = 0.0
    pos_tp2 = 0.0
    pos_tp1_hit = False

    pending_entry_score: float | None = None
    pending_exit_reason: str | None = None

    trades: list[BacktestTrade] = []
    equity_curve: list[dict[str, Any]] = []

    bh_start_price = float(ind["Close"].iloc[warmup])
    n = len(ind)

    for i in range(warmup, n):
        row = ind.iloc[i]
        date_str = str(ind.index[i])[:10]
        open_p = float(row["Open"])
        high_p = float(row["High"])
        low_p = float(row["Low"])
        close_p = float(row["Close"])
        atr_p = float(row["ATR"])
        st_line = float(row["SuperTrend"])
        st_dir = int(row["ST_Dir"])

        # 1. Execute pending next-bar Open actions from previous bar's signal
        if pending_exit_reason and pos_shares > 0:
            exec_price, exit_bps, exit_imp_cost = _exec_fill(open_p, "SELL", pos_shares, i)
            slip_samples_bps.append(exit_bps)
            total_impact_cost_try += exit_imp_cost
            gross = pos_shares * exec_price
            fee = gross * comm
            cash += gross - fee
            pnl_try = (exec_price - pos_entry_price) * pos_shares - fee - (pos_entry_price * pos_shares * comm)
            pnl_pct = (exec_price / pos_entry_price - 1.0) * 100.0
            r_mult = (exec_price - pos_entry_price) / max(pos_initial_risk, 0.01)
            trades.append(
                BacktestTrade(
                    entry_date=pos_entry_date,
                    exit_date=date_str,
                    entry_price=round(pos_entry_price, 2),
                    exit_price=round(exec_price, 2),
                    shares=pos_shares,
                    pnl_try=round(pnl_try, 2),
                    pnl_pct=round(pnl_pct, 2),
                    r_multiple=round(r_mult, 2),
                    exit_reason=pending_exit_reason,
                    holding_bars=i - pos_entry_idx,
                    entry_score=round(pos_entry_score, 1),
                    slippage_bps=round(pos_entry_slip_bps + exit_bps, 2),
                    algo_mode=algo_norm,
                )
            )
            pos_shares = 0
            pending_exit_reason = None

        if pending_entry_score is not None and pos_shares == 0:
            est_px = open_p * (1.0 + slip)
            plan = build_trade_plan(
                entry_price=est_px,
                atr_value=atr_p,
                equity_try=cash,
                regime_multiplier=1.0,
                config=cfg.risk,
            )
            # For single-stock backtest comparability vs Buy & Hold, deploy up to 90% of cash
            # while honoring ATR stop-loss distance (max ~5% equity risk per swing)
            max_afford = int((cash * 0.90) // (est_px * (1.0 + comm)))
            risk_budget_shares = int((cash * 0.05) // max(plan.risk_per_share, 0.01))
            shares = min(max_afford, max(plan.suggested_shares, risk_budget_shares))
            if shares > 0:
                exec_price, entry_bps, entry_imp_cost = _exec_fill(open_p, "BUY", shares, i)
                cost = shares * exec_price
                fee = cost * comm
                if cash < cost + fee and use_market_impact:
                    shares = int((cash * 0.98) // (exec_price * (1.0 + comm)))
                    cost = shares * exec_price
                    fee = cost * comm
                if shares > 0 and cash >= cost + fee:
                    slip_samples_bps.append(entry_bps)
                    total_impact_cost_try += entry_imp_cost
                    cash -= cost + fee
                    pos_shares = shares
                    pos_entry_price = exec_price
                    pos_entry_idx = i
                    pos_entry_date = date_str
                    pos_entry_score = pending_entry_score
                    pos_entry_slip_bps = entry_bps
                    pos_stop = plan.stop_loss
                    pos_initial_risk = max(exec_price - plan.stop_loss, 0.01)
                    pos_tp1 = plan.take_profit_1
                    pos_tp2 = plan.take_profit_2
                    pos_tp1_hit = False
            pending_entry_score = None

        # 2. Intrabar Risk Management (Stop-Loss, TP1 Partial, Trend Runner Trail)
        if pos_shares > 0:
            # Conservative order: check Stop-Loss first if bar breaches stop
            if low_p <= pos_stop:
                exec_price = min(open_p, pos_stop) * (1.0 - slip)
                gross = pos_shares * exec_price
                fee = gross * comm
                cash += gross - fee
                pnl_try = (exec_price - pos_entry_price) * pos_shares - fee - (pos_entry_price * pos_shares * comm)
                pnl_pct = (exec_price / pos_entry_price - 1.0) * 100.0
                r_mult = (exec_price - pos_entry_price) / max(pos_initial_risk, 0.01)
                reason = "TRAILING_STOP" if pos_tp1_hit else "STOP_LOSS"
                trades.append(
                    BacktestTrade(
                        entry_date=pos_entry_date,
                        exit_date=date_str,
                        entry_price=round(pos_entry_price, 2),
                        exit_price=round(exec_price, 2),
                        shares=pos_shares,
                        pnl_try=round(pnl_try, 2),
                        pnl_pct=round(pnl_pct, 2),
                        r_multiple=round(r_mult, 2),
                        exit_reason=reason,
                        holding_bars=i - pos_entry_idx,
                        entry_score=round(pos_entry_score, 1),
                    )
                )
                pos_shares = 0
            else:
                # Partial profit taking at TP1 (40% position) to lock in 2R gains
                if not pos_tp1_hit and high_p >= pos_tp1 and pos_shares >= 3:
                    partial = max(1, int(pos_shares * 0.40))
                    exec_price = pos_tp1 * (1.0 - slip)
                    gross = partial * exec_price
                    fee = gross * comm
                    cash += gross - fee
                    pnl_try = (exec_price - pos_entry_price) * partial - fee - (pos_entry_price * partial * comm)
                    pnl_pct = (exec_price / pos_entry_price - 1.0) * 100.0
                    r_mult = (exec_price - pos_entry_price) / max(pos_initial_risk, 0.01)
                    trades.append(
                        BacktestTrade(
                            entry_date=pos_entry_date,
                            exit_date=date_str,
                            entry_price=round(pos_entry_price, 2),
                            exit_price=round(exec_price, 2),
                            shares=partial,
                            pnl_try=round(pnl_try, 2),
                            pnl_pct=round(pnl_pct, 2),
                            r_multiple=round(r_mult, 2),
                            exit_reason="TP1_PARTIAL",
                            holding_bars=i - pos_entry_idx,
                            entry_score=round(pos_entry_score, 1),
                        )
                    )
                    pos_shares -= partial
                    pos_tp1_hit = True
                    # Move stop to breakeven (+0.2% buffer)
                    pos_stop = max(pos_stop, round(pos_entry_price * 1.002, 2))

                # Let remaining 60% runner ride secular BIST trends via SuperTrend & ATR trail
                if pos_shares > 0 and pos_tp1_hit:
                    atr_trail = close_p - eff_trail_mult * atr_p
                    st_trail = st_line if st_dir == 1 else atr_trail
                    pos_stop = max(pos_stop, round(min(atr_trail, st_trail) if high_p < pos_tp2 else max(atr_trail, st_trail), 2))

        # 3. End-of-Bar Signal Evaluation (for next-bar execution)
        if i < n - 1:
            comp, pillars, _, _ = score_bar(ind, idx=i, sr=None, weights=cfg.weights)
            regime_ok = True
            if bench_bull_series is not None:
                regime_ok = bool(bench_bull_series.iloc[i])
            eff_buy_thr = buy_threshold if regime_ok else max(buy_threshold + 18.0, 56.0)

            if pos_shares == 0 and comp >= eff_buy_thr and pillars.trend >= 10.0:
                pending_entry_score = comp
            elif pos_shares > 0 and st_dir == -1 and (comp <= sell_threshold or pillars.trend < -20.0):
                pending_exit_reason = "SIGNAL_SELL"

        # 4. Mark-to-market equity
        equity = cash + pos_shares * close_p
        bh_equity = initial_capital * (close_p / bh_start_price)
        equity_curve.append(
            {
                "date": date_str,
                "equity": round(equity, 2),
                "buy_hold": round(bh_equity, 2),
                "close": round(close_p, 2),
                "in_position": pos_shares > 0,
            }
        )

    # Close any open position at final close for reporting
    final_close = float(ind["Close"].iloc[-1])
    final_date = str(ind.index[-1])[:10]
    if pos_shares > 0:
        gross = pos_shares * final_close
        fee = gross * comm
        cash += gross - fee
        pnl_try = (final_close - pos_entry_price) * pos_shares - fee - (pos_entry_price * pos_shares * comm)
        pnl_pct = (final_close / pos_entry_price - 1.0) * 100.0
        r_mult = (final_close - pos_entry_price) / max(pos_initial_risk, 0.01)
        trades.append(
            BacktestTrade(
                entry_date=pos_entry_date,
                exit_date=final_date,
                entry_price=round(pos_entry_price, 2),
                exit_price=round(final_close, 2),
                shares=pos_shares,
                pnl_try=round(pnl_try, 2),
                pnl_pct=round(pnl_pct, 2),
                r_multiple=round(r_mult, 2),
                exit_reason="END_OF_TEST",
                holding_bars=(n - 1) - pos_entry_idx,
                entry_score=round(pos_entry_score, 1),
            )
        )
        pos_shares = 0

    final_equity = round(cash, 2)
    eq_series = pd.Series([p["equity"] for p in equity_curve], dtype=float)
    returns = eq_series.pct_change().dropna()

    total_ret_pct = (final_equity / initial_capital - 1.0) * 100.0
    bh_ret_pct = (final_close / bh_start_price - 1.0) * 100.0
    alpha_pct = total_ret_pct - bh_ret_pct

    # Annualization factor
    bars_per_year = 252.0 if timeframe == "1d" else (504.0 if timeframe == "4h" else 52.0)
    years = max(len(eq_series) / bars_per_year, 1.0 / 12.0)
    cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if final_equity > 0 else -100.0

    # Max Drawdown
    running_max = eq_series.cummax()
    dd = (eq_series - running_max) / running_max.replace(0.0, np.nan) * 100.0
    max_dd = float(dd.min()) if not dd.empty else 0.0

    # Sharpe & Sortino (risk-free adjusted simply at 0 for pure strategy efficiency comparison)
    std_ret = float(returns.std()) if len(returns) > 1 else 0.0
    sharpe = (float(returns.mean()) / std_ret * np.sqrt(bars_per_year)) if std_ret > 1e-9 else 0.0
    downside = returns[returns < 0]
    down_std = float(downside.std()) if len(downside) > 1 else 0.0
    sortino = (float(returns.mean()) / down_std * np.sqrt(bars_per_year)) if down_std > 1e-9 else 0.0
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 0.1 else 0.0

    # Trade stats
    total_trades = len(trades)
    wins = [t for t in trades if t.pnl_try > 0]
    losses = [t for t in trades if t.pnl_try <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(t.pnl_try for t in wins)
    gross_loss = abs(sum(t.pnl_try for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    avg_win = float(np.mean([t.pnl_pct for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t.pnl_pct for t in losses])) if losses else 0.0
    expectancy = (sum(t.pnl_try for t in trades) / total_trades) if total_trades > 0 else 0.0
    avg_hold = float(np.mean([t.holding_bars for t in trades])) if trades else 0.0
    trade_dicts = [asdict(t) for t in trades]
    eff_cost_schedule = cost_schedule or BISTCostSchedule(brokerage_commission_rate=comm)
    fx_aligned, fx_s, fx_e = align_series_to_equity_curve(equity_curve, usdtry_df)
    gold_aligned, _, _ = align_series_to_equity_curve(equity_curve, gold_df)
    rr = compute_real_return_metrics(
        equity_curve=equity_curve,
        initial_capital=initial_capital,
        years=years,
        bars_per_year=bars_per_year,
        trades=trade_dicts,
        usdtry_series=fx_aligned,
        usdtry_start=fx_s,
        usdtry_end=fx_e,
        annual_cpi_pct=annual_cpi_pct,
        gold_series=gold_aligned,
        gold_return_pct=gold_return_pct,
        dividend_yield_pct=dividend_yield_pct,
        cost_schedule=eff_cost_schedule,
        commission_already_deducted=True,
        final_equity_override=final_equity,
    )
    rr_costs = rr.costs

    return BacktestResult(
        symbol=symbol,
        timeframe=timeframe,
        start_date=str(ind.index[warmup])[:10],
        end_date=final_date,
        bars_tested=n - warmup,
        initial_capital=round(initial_capital, 2),
        final_equity=final_equity,
        total_return_pct=round(total_ret_pct, 2),
        cagr_pct=round(cagr, 2),
        buy_and_hold_pct=round(bh_ret_pct, 2),
        alpha_vs_bh_pct=round(alpha_pct, 2),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_ratio=round(sharpe, 2),
        sortino_ratio=round(sortino, 2),
        calmar_ratio=round(calmar, 2),
        total_trades=total_trades,
        win_rate_pct=round(win_rate, 1),
        profit_factor=round(min(profit_factor, 99.0), 2),
        avg_win_pct=round(avg_win, 2),
        avg_loss_pct=round(avg_loss, 2),
        expectancy_try=round(expectancy, 2),
        avg_holding_bars=round(avg_hold, 1),
        equity_curve=equity_curve,
        trades=[asdict(t) for t in trades],
        algo_mode=algo_norm,
        avg_slippage_bps=round(float(np.mean(slip_samples_bps)) if slip_samples_bps else slip * 10_000.0, 2),
        total_impact_cost_try=round(total_impact_cost_try, 2),
        try_net_return_pct=rr.try_net_return_pct,
        try_net_cagr_pct=rr.try_net_cagr_pct,
        try_net_sharpe=rr.try_net_sharpe,
        try_net_max_drawdown_pct=rr.try_net_max_drawdown_pct,
        brokerage_commission_try=float(rr_costs.get("brokerage_commission_try", 0.0)),
        exchange_fee_try=float(rr_costs.get("exchange_fee_try", 0.0)),
        bsmv_try=float(rr_costs.get("bsmv_try", 0.0)),
        dividend_withholding_try=float(rr_costs.get("dividend_withholding_try", 0.0)),
        total_tax_and_bsmv_try=float(rr_costs.get("total_tax_and_bsmv_try", 0.0)),
        total_transaction_cost_try=float(rr_costs.get("total_cost_try", 0.0)),
        total_turnover_try=float(rr_costs.get("turnover_try", 0.0)),
        usd_net_return_pct=rr.usd_net_return_pct,
        usd_net_cagr_pct=rr.usd_net_cagr_pct,
        usd_net_sharpe=rr.usd_net_sharpe,
        usd_net_max_drawdown_pct=rr.usd_net_max_drawdown_pct,
        cpi_real_return_pct=rr.cpi_real_return_pct,
        cpi_real_cagr_pct=rr.cpi_real_cagr_pct,
        tms29_multiplier=rr.tms29_multiplier,
        tms29_adjusted_cagr_pct=rr.tms29_adjusted_cagr_pct,
        gold_real_return_pct=rr.gold_real_return_pct,
        real_return_metrics=rr.to_dict(),
        pit_enabled=eff_use_pit,
        pit_as_of_date=eff_as_of or None,
        pit_diagnostics=pit_diag,
    )


def compare_pit_vs_non_pit(
    symbol: str,
    df: pd.DataFrame,
    as_of_date: str,
    benchmark_df: pd.DataFrame | None = None,
    config: BotConfig | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """EPIC-24: Quantify look-ahead & corporate-action adjustment bias between naive and PIT backtest."""
    pit_res = run_backtest(
        symbol=symbol,
        df=df,
        benchmark_df=benchmark_df,
        config=config,
        as_of_date=as_of_date,
        use_pit=True,
        **kwargs,
    )
    naive_res = run_backtest(
        symbol=symbol,
        df=df,
        benchmark_df=benchmark_df,
        config=config,
        as_of_date=None,
        use_pit=False,
        **kwargs,
    )
    return {
        "symbol": symbol,
        "as_of_date": str(as_of_date)[:10],
        "pit_total_return_pct": pit_res.total_return_pct,
        "naive_total_return_pct": naive_res.total_return_pct,
        "lookahead_bias_delta_pct": round(naive_res.total_return_pct - pit_res.total_return_pct, 2),
        "pit_sharpe": pit_res.sharpe_ratio,
        "naive_sharpe": naive_res.sharpe_ratio,
        "pit_bars": pit_res.bars_tested,
        "naive_bars": naive_res.bars_tested,
        "pit_diagnostics": pit_res.pit_diagnostics,
    }
