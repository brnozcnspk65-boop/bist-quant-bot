"""Multi-Stock BIST Portfolio Backtest Engine (Dual-Strategy + Cash PPF + Correlation Guard + Monte Carlo) & Walk-Forward (v3.0)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bist_bot.backtest.engine import run_backtest
from bist_bot.backtest.market_impact import simulate_order_execution
from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.indicators.technical import compute_indicators
from bist_bot.risk.manager import build_trade_plan
from bist_bot.risk.optimizer import (
    OptimizationConstraints,
    compute_risk_contributions,
    estimate_psd_covariance,
    optimize_portfolio,
)
from bist_bot.risk.portfolio_risk import compute_tail_risk_summary, run_monte_carlo
from bist_bot.settings_store import RuntimeSettings
from bist_bot.strategy.mean_reversion import score_mean_reversion
from bist_bot.analytics.attribution import reconstruct_portfolio_daily_brinson
from bist_bot.analytics.real_return import (
    BISTCostSchedule,
    align_series_to_equity_curve,
    compute_real_return_metrics,
)
from bist_bot.strategy.scoring import score_bar
from bist_bot.universe import get_stock_info


@dataclass
class PortfolioBacktestResult:
    universe_name: str
    symbols_tested: int
    start_date: str
    end_date: str
    bars_tested: int
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    xu100_return_pct: float
    alpha_vs_xu100_pct: float
    ppf_interest_earned_try: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    total_trades: int
    trend_trades: int
    mean_reversion_trades: int
    win_rate_pct: float
    profit_factor: float
    avg_positions_held: float
    top_contributors: list[dict[str, Any]]
    monte_carlo: dict[str, Any] = field(default_factory=dict)
    equity_curve: list[dict[str, Any]] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    algo_mode: str = "INSTANT"
    avg_slippage_bps: float = 0.0
    total_impact_cost_try: float = 0.0
    var_95: float = 0.0
    var_99: float = 0.0
    es_95: float = 0.0
    es_99: float = 0.0
    stress_summary: dict[str, Any] = field(default_factory=dict)
    brinson_attribution: dict[str, Any] = field(default_factory=dict)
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
    allocation_method: str = "equal"
    rebalance_freq_days: int = 20
    avg_turnover_pct: float = 0.0
    portfolio_optimization: dict[str, Any] = field(default_factory=dict)
    pit_enabled: bool = False
    pit_as_of_date: str | None = None
    pit_diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WalkForwardFold:
    fold: int
    is_start: str
    is_end: str
    oos_start: str
    oos_end: str
    best_buy_threshold: float
    is_return_pct: float
    oos_return_pct: float
    oos_bh_pct: float
    oos_max_dd_pct: float
    oos_sharpe: float
    oos_trades: int
    oos_win_rate_pct: float


@dataclass
class WalkForwardResult:
    symbol: str
    folds_count: int
    avg_is_return_pct: float
    avg_oos_return_pct: float
    compounded_oos_return_pct: float
    compounded_bh_return_pct: float
    oos_efficiency_ratio: float
    overfitting_risk_tr: str
    folds: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_cov_diagnostics(cov_meta: dict[str, Any] | None) -> dict[str, Any]:
    if not cov_meta:
        return {}
    cond = float(cov_meta.get("condition_number") or 0.0)
    is_psd = bool(cov_meta.get("is_psd", True))
    min_eig = float(cov_meta.get("min_eigenvalue") or 0.0)
    health = cov_meta.get("health")
    label_tr = cov_meta.get("health_label_tr")
    if not health:
        if not is_psd or min_eig < -1e-10:
            health = "NON_PSD"
            label_tr = "PSD Dışı (Düzeltme Gerekli)"
        elif cond <= 50.0:
            health = "WELL_CONDITIONED"
            label_tr = "İyi Koşullu Matris"
        elif cond <= 250.0:
            health = "MODERATE"
            label_tr = "Orta Koşullu Matris"
        else:
            health = "ILL_CONDITIONED"
            label_tr = "Yüksek Koşul Sayısı (Shrinkage Önerilir)"
    syms = cov_meta.get("symbols")
    n_assets = cov_meta.get("n_assets") if cov_meta.get("n_assets") is not None else (len(syms) if isinstance(syms, list) else None)
    return {
        "method": cov_meta.get("method"),
        "n_assets": n_assets,
        "shrinkage_intensity": cov_meta.get("shrinkage_intensity"),
        "ewma_span": cov_meta.get("ewma_span"),
        "annualization_factor": cov_meta.get("annualization_factor", 252),
        "min_eigenvalue": cov_meta.get("min_eigenvalue"),
        "max_eigenvalue": cov_meta.get("max_eigenvalue"),
        "condition_number": cov_meta.get("condition_number"),
        "is_psd": is_psd,
        "observations": cov_meta.get("observations"),
        "health": health,
        "health_label_tr": label_tr,
    }


def compute_rebalance_weight_schedule(
    rets_df: pd.DataFrame,
    sector_map: dict[str, str] | None = None,
    method: str = "hrp",
    rebalance_freq_days: int = 20,
    lookback_days: int = 90,
    max_weight: float = 0.30,
    max_sector_weight: float = 0.40,
    turnover_limit: float | None = None,
    cov_method: str = "ledoit_wolf_ewma",
    ewma_span: int = 60,
    cvar_alpha: float = 0.95,
    risk_aversion: float = 2.5,
    warmup: int = 60,
    ewma_blend: float = 0.5,
    min_weight: float = 0.0,
    target_cash_pct: float = 0.0,
    bl_tau: float = 0.05,
    risk_free_rate_pct: float = 0.0,
) -> dict[str, Any]:
    """Compute rolling dynamic rebalance weights (equal, hrp, black_litterman, min_cvar, risk_parity)."""
    valid_methods = {"equal", "hrp", "black_litterman", "min_cvar", "risk_parity", "min_variance"}
    valid_cov_methods = {"ledoit_wolf_ewma", "ledoit_wolf", "ewma", "sample"}
    norm_method = str(method or "equal").strip().lower()
    if norm_method not in valid_methods:
        norm_method = "equal"
    norm_cov_method = str(cov_method or "ledoit_wolf_ewma").strip().lower()
    if norm_cov_method not in valid_cov_methods:
        norm_cov_method = "ledoit_wolf_ewma"
    eff_ewma_span = max(2, int(ewma_span))
    eff_ewma_blend = float(np.clip(ewma_blend, 0.0, 1.0))
    eff_cash_pct = float(np.clip(target_cash_pct, 0.0, 0.95))
    if rets_df is None or rets_df.empty or len(rets_df.columns) == 0:
        return {
            "method": norm_method,
            "cov_method": norm_cov_method,
            "ewma_span": eff_ewma_span,
            "ewma_blend": eff_ewma_blend,
            "rebalance_count": 0,
            "avg_turnover_pct": 0.0,
            "latest_weights_pct": {},
            "latest_risk_contributions_pct": {},
            "matrix_diagnostics": {},
            "rebalance_history": [],
            "overlay_total_return_pct": 0.0,
            "overlay_annual_vol_pct": 0.0,
            "overlay_sharpe": 0.0,
            "overlay_max_drawdown_pct": 0.0,
            "overlay_cvar_95_pct": 0.0,
        }

    clean_rets = rets_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    syms = list(clean_rets.columns)
    n_assets = len(syms)
    n_rows = len(clean_rets)
    freq = max(5, int(rebalance_freq_days))
    eff_warmup = max(20, min(int(warmup), max(20, n_rows // 3)))
    eq_w = {s: 1.0 / n_assets for s in syms}
    if norm_method == "equal":
        eq_arr = np.full(n_assets, 1.0 / n_assets, dtype=float)
        port_r = (clean_rets.iloc[eff_warmup:].to_numpy(dtype=float) @ eq_arr) if n_rows > eff_warmup else np.zeros(0)
        eq_curve = np.cumprod(1.0 + port_r) if len(port_r) else np.array([1.0])
        peaks = np.maximum.accumulate(eq_curve)
        mdd = float(np.min((eq_curve - peaks) / np.where(peaks > 0, peaks, 1.0)) * 100.0) if len(eq_curve) else 0.0
        ann_vol = float(np.std(port_r, ddof=1) * np.sqrt(252.0) * 100.0) if len(port_r) > 1 else 0.0
        ann_ret = float(np.mean(port_r) * 252.0) if len(port_r) else 0.0
        sharpe = float(ann_ret / (ann_vol / 100.0)) if ann_vol > 1e-8 else 0.0
        losses = -port_r
        cvar_95 = 0.0
        if len(losses) >= 5:
            q = float(np.quantile(losses, 0.95))
            tail = losses[losses >= q]
            cvar_95 = float(np.mean(tail) * 100.0) if len(tail) else q * 100.0
        cov_diag: dict[str, Any] = {}
        eq_rc_pct = {s: round(100.0 / n_assets, 2) for s in syms}
        eq_sec_pct: dict[str, float] = {}
        sec_lookup = sector_map or {}
        for s in syms:
            sec = str(sec_lookup.get(s) or "Diğer")
            eq_sec_pct[sec] = round(eq_sec_pct.get(sec, 0.0) + (100.0 / n_assets), 2)
        try:
            cov_est = estimate_psd_covariance(
                clean_rets,
                method=norm_cov_method,
                ewma_span=eff_ewma_span,
                ewma_blend=eff_ewma_blend,
            )
            cov_diag = cov_est.diagnostics()
            _, _, _, rc_share = compute_risk_contributions(eq_arr, cov_est.matrix)
            if len(rc_share) == n_assets and np.all(np.isfinite(rc_share)):
                eq_rc_pct = {syms[i]: round(float(rc_share[i]) * 100.0, 2) for i in range(n_assets)}
        except Exception:
            cov_diag = {}
        return {
            "method": "equal",
            "method_label_tr": "Eşit Ağırlık (1/N)",
            "cov_method": norm_cov_method,
            "ewma_span": eff_ewma_span,
            "ewma_blend": eff_ewma_blend,
            "rebalance_count": 0,
            "avg_turnover_pct": 0.0,
            "latest_weights_pct": {s: round(100.0 / n_assets, 2) for s in syms},
            "latest_risk_contributions_pct": eq_rc_pct,
            "latest_sector_weights_pct": eq_sec_pct,
            "matrix_diagnostics": cov_diag,
            "rebalance_history": [],
            "overlay_total_return_pct": round(float((eq_curve[-1] - 1.0) * 100.0), 2),
            "overlay_annual_vol_pct": round(ann_vol, 2),
            "overlay_sharpe": round(sharpe, 2),
            "overlay_max_drawdown_pct": round(mdd, 2),
            "overlay_cvar_95_pct": round(cvar_95, 2),
        }

    sec_map = sector_map or {}
    cur_w = eq_w.copy()
    turnovers: list[float] = []
    history: list[dict[str, Any]] = []
    latest_res = None
    oos_rets: list[float] = []

    start_idx = min(eff_warmup, max(0, n_rows - 1))
    for idx in range(start_idx, n_rows):
        if (idx - start_idx) % freq == 0:
            win_start = max(0, idx - max(30, int(lookback_days)))
            win_df = clean_rets.iloc[win_start:idx] if idx - win_start >= 20 else clean_rets.iloc[: max(idx, 2)]
            eff_min_w = min(
                float(np.clip(min_weight, 0.0, max(0.0, float(max_weight)))),
                (1.0 - eff_cash_pct) / max(1, n_assets),
            )
            constraints = OptimizationConstraints(
                min_weight=eff_min_w,
                max_weight=float(max_weight),
                max_sector_weight=float(max_sector_weight),
                turnover_limit=turnover_limit if history else None,
                sector_map=sec_map,
                prev_weights=cur_w if history else None,
                target_cash_pct=eff_cash_pct,
            )
            views = None
            if norm_method == "black_litterman" and len(win_df) >= 20:
                mom_mean = win_df.tail(min(60, len(win_df))).mean() * 252.0
                views = [
                    {
                        "symbol": s,
                        "expected_return_annual": float(np.clip(mom_mean.get(s, 0.0), -0.35, 0.45)),
                        "confidence": 0.55,
                    }
                    for s in syms
                ]
            try:
                res = optimize_portfolio(
                    win_df,
                    method=norm_method,
                    constraints=constraints,
                    cov_method=norm_cov_method,
                    ewma_span=eff_ewma_span,
                    ewma_blend=eff_ewma_blend,
                    risk_aversion=risk_aversion,
                    tau=float(bl_tau),
                    risk_free_rate=float(risk_free_rate_pct) / 100.0,
                    cvar_alpha=cvar_alpha,
                    views=views,
                )
                latest_res = res
                if history:
                    turnovers.append(res.turnover_one_way_pct)
                cur_w = dict(res.weights)
                diag = _extract_cov_diagnostics(res.covariance_meta)
                history.append({
                    "date": str(clean_rets.index[idx])[:10],
                    "weights_pct": res.weights_pct,
                    "turnover_one_way_pct": res.turnover_one_way_pct,
                    "portfolio_vol_annual_pct": res.portfolio_vol_annual_pct,
                    "cvar_95_daily_pct": res.cvar_95_daily_pct,
                    "condition_number": diag.get("condition_number"),
                    "shrinkage_intensity": diag.get("shrinkage_intensity"),
                    "is_psd": diag.get("is_psd"),
                })
            except Exception:
                pass
        day_ret = float(sum(cur_w.get(s, 0.0) * float(clean_rets.iloc[idx][s]) for s in syms))
        oos_rets.append(day_ret)

    r_arr = np.asarray(oos_rets, dtype=float)
    eq_curve = np.cumprod(1.0 + r_arr) if len(r_arr) else np.array([1.0])
    peaks = np.maximum.accumulate(eq_curve)
    mdd = float(np.min((eq_curve - peaks) / np.where(peaks > 0, peaks, 1.0)) * 100.0) if len(eq_curve) else 0.0
    ann_vol = float(np.std(r_arr, ddof=1) * np.sqrt(252.0) * 100.0) if len(r_arr) > 1 else 0.0
    ann_ret = float(np.mean(r_arr) * 252.0) if len(r_arr) else 0.0
    sharpe = float(ann_ret / (ann_vol / 100.0)) if ann_vol > 1e-8 else 0.0
    losses = -r_arr
    cvar_95 = 0.0
    if len(losses) >= 5:
        q = float(np.quantile(losses, 0.95))
        tail = losses[losses >= q]
        cvar_95 = float(np.mean(tail) * 100.0) if len(tail) else q * 100.0

    return {
        "method": norm_method,
        "method_label_tr": latest_res.method_label_tr if latest_res else norm_method,
        "cov_method": norm_cov_method,
        "ewma_span": eff_ewma_span,
        "ewma_blend": eff_ewma_blend,
        "target_cash_pct": round(eff_cash_pct * 100.0, 2),
        "rebalance_count": len(history),
        "avg_turnover_pct": round(float(np.mean(turnovers)), 2) if turnovers else 0.0,
        "latest_weights_pct": latest_res.weights_pct if latest_res else {s: round(v * 100.0, 2) for s, v in cur_w.items()},
        "latest_risk_contributions_pct": latest_res.risk_contributions_pct if latest_res else {},
        "latest_sector_weights_pct": latest_res.sector_weights_pct if latest_res else {},
        "matrix_diagnostics": _extract_cov_diagnostics(latest_res.covariance_meta) if latest_res else {},
        "diversification_ratio": latest_res.diversification_ratio if latest_res else 1.0,
        "effective_n_bets": latest_res.effective_n_bets if latest_res else float(n_assets),
        "effective_n_risk": latest_res.effective_n_risk if latest_res else float(n_assets),
        "rebalance_history": history[-24:],
        "overlay_total_return_pct": round(float((eq_curve[-1] - 1.0) * 100.0), 2),
        "overlay_annual_vol_pct": round(ann_vol, 2),
        "overlay_sharpe": round(sharpe, 2),
        "overlay_max_drawdown_pct": round(mdd, 2),
        "overlay_cvar_95_pct": round(cvar_95, 2),
    }


def run_portfolio_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    universe_name: str = "bist30",
    initial_capital: float = 250_000.0,
    max_positions: int = 6,
    max_sector_pct: float = 30.0,
    buy_threshold: float = 42.0,
    annual_ppf_rate_pct: float = 42.0,      # Idle TRY cash earns realistic Turkish PPF yield
    enable_mean_reversion: bool = True,     # Dual-strategy: oversold bounces in Bear/Sideways regimes
    max_correlation: float = 0.78,          # 60-day correlation guard across open positions
    config: BotConfig | None = None,
    settings: RuntimeSettings | None = None,
    use_market_impact: bool = False,
    algo_mode: str = "INSTANT",
    num_slices: int = 8,
    atr_stop_multiplier: float | None = None,
    tp1_r_multiple: float | None = None,
    tp2_r_multiple: float | None = None,
    strategy_weights_override: dict[str, float] | None = None,
    usdtry_df: pd.DataFrame | None = None,
    annual_cpi_pct: float | None = None,
    gold_df: pd.DataFrame | None = None,
    gold_return_pct: float | None = None,
    dividend_yield_pct: float = 0.0,
    cost_schedule: BISTCostSchedule | None = None,
    allocation_method: str = "equal",
    rebalance_freq_days: int = 20,
    turnover_limit: float | None = None,
    cvar_alpha: float = 0.95,
    risk_aversion: float = 2.5,
    cov_method: str = "ledoit_wolf_ewma",
    as_of_date: str | None = None,
    use_pit: bool | None = None,
) -> PortfolioBacktestResult:
    """Run synchronized dual-strategy BIST portfolio simulation with Cash PPF yield & correlation guard."""
    eff_use_pit = bool(use_pit) if use_pit is not None else bool(config and getattr(config, "use_pit", False))
    eff_as_of = str(as_of_date)[:10] if as_of_date else (str(benchmark_df.index[-1])[:10] if len(benchmark_df) > 0 else "")
    pit_diag: dict[str, Any] = {
        "pit_enabled": eff_use_pit,
        "as_of_date": eff_as_of,
        "universe_filtered_out": [],
        "delisted_included": [],
        "actions_applied": 0,
        "survivorship_free": False,
    }
    res = _run_portfolio_backtest_impl(
        ohlcv_map=ohlcv_map,
        benchmark_df=benchmark_df,
        universe_name=universe_name,
        initial_capital=initial_capital,
        max_positions=max_positions,
        max_sector_pct=max_sector_pct,
        buy_threshold=buy_threshold,
        annual_ppf_rate_pct=annual_ppf_rate_pct,
        enable_mean_reversion=enable_mean_reversion,
        max_correlation=max_correlation,
        config=config,
        settings=settings,
        use_market_impact=use_market_impact,
        algo_mode=algo_mode,
        num_slices=num_slices,
        atr_stop_multiplier=atr_stop_multiplier,
        tp1_r_multiple=tp1_r_multiple,
        tp2_r_multiple=tp2_r_multiple,
        strategy_weights_override=strategy_weights_override,
        usdtry_df=usdtry_df,
        annual_cpi_pct=annual_cpi_pct,
        gold_df=gold_df,
        gold_return_pct=gold_return_pct,
        dividend_yield_pct=dividend_yield_pct,
        cost_schedule=cost_schedule,
        allocation_method=allocation_method,
        rebalance_freq_days=rebalance_freq_days,
        turnover_limit=turnover_limit,
        cvar_alpha=cvar_alpha,
        risk_aversion=risk_aversion,
        cov_method=cov_method,
        as_of_date=as_of_date,
        use_pit=use_pit,
        _pit_diag_out=pit_diag,
    )
    res.pit_enabled = eff_use_pit
    res.pit_as_of_date = eff_as_of or None
    res.pit_diagnostics = pit_diag
    return res


def diagnose_portfolio_pit_bias(
    ohlcv_map: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    as_of_date: str,
    universe_name: str = "bist30",
    config: BotConfig | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """EPIC-24: Measure survivorship & look-ahead bias between naive and PIT portfolio backtests."""
    pit_res = run_portfolio_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=benchmark_df,
        universe_name=universe_name,
        config=config,
        as_of_date=as_of_date,
        use_pit=True,
        **kwargs,
    )
    naive_res = run_portfolio_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=benchmark_df,
        universe_name=universe_name,
        config=config,
        as_of_date=None,
        use_pit=False,
        **kwargs,
    )
    return {
        "universe_name": universe_name,
        "as_of_date": str(as_of_date)[:10],
        "pit_total_return_pct": pit_res.total_return_pct,
        "naive_total_return_pct": naive_res.total_return_pct,
        "survivorship_lookahead_bias_pct": round(naive_res.total_return_pct - pit_res.total_return_pct, 2),
        "pit_symbols_tested": pit_res.symbols_tested,
        "naive_symbols_tested": naive_res.symbols_tested,
        "pit_sharpe": pit_res.sharpe_ratio,
        "naive_sharpe": naive_res.sharpe_ratio,
        "pit_diagnostics": pit_res.pit_diagnostics,
    }


def _run_portfolio_backtest_impl(
    ohlcv_map: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    universe_name: str = "bist30",
    initial_capital: float = 250_000.0,
    max_positions: int = 6,
    max_sector_pct: float = 30.0,
    buy_threshold: float = 42.0,
    annual_ppf_rate_pct: float = 42.0,
    enable_mean_reversion: bool = True,
    max_correlation: float = 0.78,
    config: BotConfig | None = None,
    settings: RuntimeSettings | None = None,
    use_market_impact: bool = False,
    algo_mode: str = "INSTANT",
    num_slices: int = 8,
    atr_stop_multiplier: float | None = None,
    tp1_r_multiple: float | None = None,
    tp2_r_multiple: float | None = None,
    strategy_weights_override: dict[str, float] | None = None,
    usdtry_df: pd.DataFrame | None = None,
    annual_cpi_pct: float | None = None,
    gold_df: pd.DataFrame | None = None,
    gold_return_pct: float | None = None,
    dividend_yield_pct: float = 0.0,
    cost_schedule: BISTCostSchedule | None = None,
    allocation_method: str = "equal",
    rebalance_freq_days: int = 20,
    turnover_limit: float | None = None,
    cvar_alpha: float = 0.95,
    risk_aversion: float = 2.5,
    cov_method: str = "ledoit_wolf_ewma",
    as_of_date: str | None = None,
    use_pit: bool | None = None,
    _pit_diag_out: dict[str, Any] | None = None,
) -> PortfolioBacktestResult:
    from copy import deepcopy

    from bist_bot.config import StrategyWeights

    cfg = config or DEFAULT_CONFIG
    rt = settings or RuntimeSettings()
    risk_cfg = deepcopy(rt.to_risk_config(cfg.risk) if settings else cfg.risk)
    weights = deepcopy(rt.to_strategy_weights() if settings else cfg.weights)

    # EPIC-24: Survivorship-bias-free Universe Filtering & As-Of Isolation
    eff_use_pit = bool(use_pit) if use_pit is not None else bool(config and getattr(config, "use_pit", False))
    if eff_use_pit:
        from bist_bot.data.point_in_time import PITManager

        pit = PITManager(str(cfg.cache_db_path))
        eff_as_of = str(as_of_date)[:10] if as_of_date else (str(benchmark_df.index[-1])[:10] if len(benchmark_df) > 0 else "")
        start_as_of = str(benchmark_df.index[0])[:10] if len(benchmark_df) > 0 else eff_as_of
        if eff_as_of and len(benchmark_df) > 0:
            b_dates = pd.to_datetime(benchmark_df.index).strftime("%Y-%m-%d")
            benchmark_df = benchmark_df.loc[b_dates <= eff_as_of].copy()

        valid_at_end = set(pit.get_universe_at(as_of=eff_as_of, index_name=universe_name, include_delisted=True)) if eff_as_of else set()
        valid_at_start = set(pit.get_universe_at(as_of=start_as_of, index_name=universe_name, include_delisted=True)) if start_as_of else set()
        delisted_syms = set(pit.get_delisted_symbols_at(as_of=eff_as_of, index_name=universe_name)) if eff_as_of else set()
        valid_union = valid_at_end | (valid_at_start & delisted_syms)

        filtered_out: list[str] = []
        if valid_union:
            filtered_out = sorted([s for s in ohlcv_map.keys() if s not in valid_union])
            ohlcv_map = {s: v for s, v in ohlcv_map.items() if s in valid_union}

        actions_total = 0
        adjusted_map: dict[str, pd.DataFrame] = {}
        for s, sym_df in ohlcv_map.items():
            adj_df, act_meta = pit.apply_pit_adjustments_with_meta(sym_df, s, as_of=eff_as_of)
            actions_total += len(act_meta)
            if not adj_df.empty:
                adjusted_map[s] = adj_df
        ohlcv_map = adjusted_map

        if isinstance(_pit_diag_out, dict):
            _pit_diag_out.update({
                "pit_enabled": True,
                "as_of_date": eff_as_of,
                "universe_filtered_out": filtered_out,
                "delisted_included": sorted([s for s in ohlcv_map.keys() if s in delisted_syms]),
                "actions_applied": actions_total,
                "survivorship_free": bool(valid_union) or bool(eff_as_of),
            })

    if atr_stop_multiplier is not None:
        risk_cfg.atr_stop_multiplier = max(0.5, float(atr_stop_multiplier))
    if tp1_r_multiple is not None:
        risk_cfg.tp1_r_multiple = max(0.5, float(tp1_r_multiple))
    if tp2_r_multiple is not None:
        risk_cfg.tp2_r_multiple = max(risk_cfg.tp1_r_multiple + 0.25, float(tp2_r_multiple))
    if isinstance(strategy_weights_override, dict) and strategy_weights_override:
        raw_w = {
            "trend": float(strategy_weights_override.get("weight_trend", strategy_weights_override.get("trend", weights.trend))),
            "momentum": float(strategy_weights_override.get("weight_momentum", strategy_weights_override.get("momentum", weights.momentum))),
            "volume": float(strategy_weights_override.get("weight_volume", strategy_weights_override.get("volume", weights.volume))),
            "structure": float(strategy_weights_override.get("weight_structure", strategy_weights_override.get("structure", weights.structure))),
            "relative_strength": float(strategy_weights_override.get("weight_relative_strength", strategy_weights_override.get("relative_strength", weights.relative_strength))),
        }
        clamped = {k: max(0.05, min(0.55, v)) for k, v in raw_w.items()}
        total_w = sum(clamped.values()) or 1.0
        weights = StrategyWeights(**{k: v / total_w for k, v in clamped.items()})

    if benchmark_df is None or len(benchmark_df) < 30:
        raise ValueError("Portföy backtesti için yeterli XU100 benchmark verisi yok.")

    b_ind = compute_indicators(benchmark_df)
    dates = b_ind.index

    ind_map: dict[str, pd.DataFrame] = {}
    sector_map: dict[str, str] = {}
    rets_dict: dict[str, pd.Series] = {}
    for sym, df in ohlcv_map.items():
        if df is None or len(df) < 30:
            continue
        ind_map[sym] = compute_indicators(df, benchmark_df=benchmark_df)
        sector_map[sym] = get_stock_info(sym).sector
        rets_dict[sym] = df["Close"].pct_change()

    if not ind_map:
        raise ValueError("Portföy backtesti için geçerli hisse verisi bulunamadı.")

    rets_df = pd.DataFrame(rets_dict).reindex(dates)
    warmup = min(70, len(dates) // 4)
    alloc_norm = str(allocation_method or "equal").strip().lower()
    if alloc_norm not in ("equal", "hrp", "black_litterman", "min_cvar", "risk_parity", "min_variance"):
        alloc_norm = "equal"
    opt_cfg = (config or DEFAULT_CONFIG).optimization
    opt_sched = compute_rebalance_weight_schedule(
        rets_df=rets_df,
        sector_map=sector_map,
        method=alloc_norm,
        rebalance_freq_days=rebalance_freq_days,
        lookback_days=opt_cfg.lookback_days,
        min_weight=opt_cfg.min_weight,
        max_weight=min(1.0, max(0.05, float(risk_cfg.max_position_pct) / 100.0 * 2.0)),
        max_sector_weight=min(1.0, max(0.10, float(max_sector_pct) / 100.0)),
        turnover_limit=turnover_limit,
        cov_method=cov_method,
        ewma_span=opt_cfg.ewma_span,
        ewma_blend=opt_cfg.ewma_blend,
        cvar_alpha=cvar_alpha,
        risk_aversion=risk_aversion,
        bl_tau=opt_cfg.bl_tau,
        risk_free_rate_pct=opt_cfg.risk_free_rate_pct,
        target_cash_pct=opt_cfg.target_cash_pct,
        warmup=warmup,
    )
    cash = float(initial_capital)
    comm = risk_cfg.commission_rate
    slip = risk_cfg.slippage_rate
    algo_norm = str(algo_mode or "INSTANT").strip().upper()
    if algo_norm not in ("INSTANT", "TWAP", "VWAP"):
        algo_norm = "INSTANT"
    adv_map: dict[str, pd.Series] = {}
    for sym, idf in ind_map.items():
        if "Volume" in idf.columns:
            adv_map[sym] = idf["Volume"].rolling(20, min_periods=1).mean().shift(1).bfill().fillna(1_000_000.0)
        else:
            adv_map[sym] = pd.Series(1_000_000.0, index=idf.index)

    impact_slip_bps_list: list[float] = []
    impact_cost_total_try = 0.0

    def _calc_exec_px(sym: str, row: pd.Series, side: str, shares_qty: int, s_idx: int) -> tuple[float, float]:
        nonlocal impact_cost_total_try
        ref_px = float(row["Open"])
        if not use_market_impact or shares_qty <= 0 or ref_px <= 0:
            px = ref_px * (1.0 + slip) if side == "BUY" else ref_px * (1.0 - slip)
            return px, slip * 10_000.0
        atr_val = float(row["ATR"]) if "ATR" in row.index else ref_px * 0.025
        vol_est = max(0.005, min(0.12, atr_val / max(ref_px, 0.01)))
        adv_val = max(1.0, float(adv_map[sym].iloc[s_idx]))
        rep = simulate_order_execution(
            symbol=sym,
            side=side,
            shares=shares_qty,
            reference_price=ref_px,
            adv_shares=adv_val,
            daily_volatility=vol_est,
            algo_mode=algo_norm,
            num_slices=num_slices,
        )
        impact_slip_bps_list.append(rep.total_slippage_bps)
        impact_cost_total_try += rep.total_impact_cost_try
        return rep.avg_execution_price, rep.total_slippage_bps

    daily_ppf = (1.0 + max(0.0, annual_ppf_rate_pct) / 100.0) ** (1.0 / 252.0) - 1.0
    ppf_earned = 0.0

    positions: dict[str, dict[str, Any]] = {}
    pending_buys: list[tuple[str, float, str]] = []  # (sym, score, strat_type: "TREND" | "MEAN_REV")
    pending_sells: dict[str, str] = {}
    trades: list[dict[str, Any]] = []
    symbol_pnl: dict[str, float] = {}
    equity_curve: list[dict[str, Any]] = []
    pos_counts: list[int] = []
    trend_trade_cnt = 0
    mr_trade_cnt = 0

    xu_start = float(b_ind["Close"].iloc[warmup])
    n = len(dates)

    pos_idx_map: dict[str, dict[pd.Timestamp, int]] = {
        sym: {ts: idx for idx, ts in enumerate(idf.index)}
        for sym, idf in ind_map.items()
    }

    for i in range(warmup, n):
        dt = dates[i]
        dt_str = str(dt)[:10]
        b_row = b_ind.iloc[i]
        b_close = float(b_row["Close"])

        # Daily Turkish Money Market Fund (PPF) yield accrued on idle TRY cash
        if daily_ppf > 0 and cash > 0:
            interest = cash * daily_ppf
            cash += interest
            ppf_earned += interest

        b_above200 = b_close > float(b_row["EMA200"])
        b_above50 = b_close > float(b_row["EMA50"])
        if b_above50 and b_above200:
            regime_state = "BULL"
            regime_mult = 1.0
            eff_buy_thr = buy_threshold
        elif b_above50 or b_above200:
            regime_state = "CAUTION"
            regime_mult = 0.65
            eff_buy_thr = max(buy_threshold + 8.0, 48.0)
        else:
            regime_state = "BEAR"
            regime_mult = 0.35
            eff_buy_thr = max(buy_threshold + 20.0, 62.0)

        # 1. Execute pending sells at Open
        for sym, reason in list(pending_sells.items()):
            if sym in positions and dt in pos_idx_map[sym]:
                s_idx = pos_idx_map[sym][dt]
                row = ind_map[sym].iloc[s_idx]
                pos = positions.pop(sym)
                exec_px, _ = _calc_exec_px(sym, row, "SELL", pos["shares"], s_idx)
                gross = pos["shares"] * exec_px
                fee = gross * comm
                cash += gross - fee
                pnl_try = (exec_px - pos["entry_price"]) * pos["shares"] - fee - (
                    pos["entry_price"] * pos["shares"] * comm
                )
                pnl_pct = (exec_px / pos["entry_price"] - 1.0) * 100.0
                symbol_pnl[sym] = symbol_pnl.get(sym, 0.0) + pnl_try
                if pos["strat"] == "MEAN_REV":
                    mr_trade_cnt += 1
                else:
                    trend_trade_cnt += 1
                trades.append(
                    {
                        "symbol": sym,
                        "sector": pos["sector"],
                        "strategy": pos["strat"],
                        "entry_date": pos["entry_date"],
                        "exit_date": dt_str,
                        "entry_price": round(pos["entry_price"], 2),
                        "exit_price": round(exec_px, 2),
                        "shares": pos["shares"],
                        "pnl_try": round(pnl_try, 2),
                        "pnl_pct": round(pnl_pct, 2),
                        "exit_reason": reason,
                    }
                )
        pending_sells.clear()

        # 2. Execute pending buys with Sector Cap + 60-day Correlation Guard
        total_eq_now = cash + sum(
            p["shares"] * float(ind_map[s].iloc[pos_idx_map[s][dt]]["Open"])
            if dt in pos_idx_map[s]
            else p["shares"] * p["last_price"]
            for s, p in positions.items()
        )

        # Compute recent 60-bar correlation slice only if we have pending buys and open positions
        corr_slice = rets_df.iloc[max(0, i - 60) : i] if (pending_buys and positions) else None

        for sym, entry_score, strat_type in pending_buys:
            if len(positions) >= max_positions:
                break
            if sym in positions or dt not in pos_idx_map[sym]:
                continue

            # 60-day correlation guard
            if corr_slice is not None and sym in corr_slice.columns:
                cand_r = corr_slice[sym]
                blocked_corr = False
                for open_s in positions:
                    if open_s in corr_slice.columns:
                        c_val = cand_r.corr(corr_slice[open_s])
                        if pd.notna(c_val) and float(c_val) >= max_correlation:
                            blocked_corr = True
                            break
                if blocked_corr:
                    continue

            s_idx = pos_idx_map[sym][dt]
            row = ind_map[sym].iloc[s_idx]
            est_px = float(row["Open"]) * (1.0 + slip)
            atr_v = float(row["ATR"])
            plan = build_trade_plan(
                entry_price=est_px,
                atr_value=atr_v,
                equity_try=total_eq_now,
                regime_multiplier=0.55 if strat_type == "MEAN_REV" else regime_mult,
                config=risk_cfg,
            )

            slot_cap = total_eq_now * (min(risk_cfg.max_position_pct, 100.0 / max(max_positions, 1) + 4.0) / 100.0)
            sec = sector_map[sym]
            sec_used = sum(p["shares"] * p["last_price"] for p in positions.values() if p["sector"] == sec)
            sec_room = max(0.0, total_eq_now * (max_sector_pct / 100.0) - sec_used)
            size_mult = 0.50 if strat_type == "MEAN_REV" else regime_mult
            alloc_budget = min(cash * 0.98, slot_cap, sec_room, max(plan.position_value_try, slot_cap * 0.65 * size_mult))
            shares = int(alloc_budget // (est_px * (1.0 + comm)))
            if shares <= 0:
                continue
            exec_px, _ = _calc_exec_px(sym, row, "BUY", shares, s_idx)
            cost = shares * exec_px
            if cash < cost + cost * comm and use_market_impact:
                shares = int((cash * 0.98) // (exec_px * (1.0 + comm)))
                if shares <= 0:
                    continue
                cost = shares * exec_px
            fee = cost * comm
            if cash >= cost + fee:
                cash -= cost + fee
                stop_px = round(max(exec_px * 0.945, exec_px - 1.4 * atr_v), 2) if strat_type == "MEAN_REV" else plan.stop_loss
                tp1_px = round(max(exec_px * 1.05, float(row["EMA21"])), 2) if strat_type == "MEAN_REV" else plan.take_profit_1
                positions[sym] = {
                    "symbol": sym,
                    "sector": sec,
                    "strat": strat_type,
                    "shares": shares,
                    "entry_price": exec_px,
                    "last_price": exec_px,
                    "entry_date": dt_str,
                    "entry_idx": i,
                    "stop": stop_px,
                    "tp1": tp1_px,
                    "tp2": plan.take_profit_2,
                    "tp1_hit": False,
                    "entry_score": entry_score,
                }
        pending_buys.clear()

        # 3. Intrabar Stop-Loss, Mean-Reversion Target, TP1 Partial & Trailing Stop
        for sym in list(positions.keys()):
            if dt not in pos_idx_map[sym]:
                continue
            row = ind_map[sym].iloc[pos_idx_map[sym][dt]]
            pos = positions[sym]
            low_p, high_p, open_p, close_p = float(row["Low"]), float(row["High"]), float(row["Open"]), float(row["Close"])
            atr_p, st_line, st_dir = float(row["ATR"]), float(row["SuperTrend"]), int(row["ST_Dir"])
            pos["last_price"] = close_p

            if low_p <= pos["stop"]:
                exec_px = min(open_p, pos["stop"]) * (1.0 - slip)
                gross = pos["shares"] * exec_px
                fee = gross * comm
                cash += gross - fee
                pnl_try = (exec_px - pos["entry_price"]) * pos["shares"] - fee - (pos["entry_price"] * pos["shares"] * comm)
                pnl_pct = (exec_px / pos["entry_price"] - 1.0) * 100.0
                symbol_pnl[sym] = symbol_pnl.get(sym, 0.0) + pnl_try
                if pos["strat"] == "MEAN_REV":
                    mr_trade_cnt += 1
                else:
                    trend_trade_cnt += 1
                trades.append(
                    {
                        "symbol": sym, "sector": pos["sector"], "strategy": pos["strat"],
                        "entry_date": pos["entry_date"], "exit_date": dt_str,
                        "entry_price": round(pos["entry_price"], 2), "exit_price": round(exec_px, 2),
                        "shares": pos["shares"], "pnl_try": round(pnl_try, 2), "pnl_pct": round(pnl_pct, 2),
                        "exit_reason": "TRAILING_STOP" if pos["tp1_hit"] else "STOP_LOSS",
                    }
                )
                del positions[sym]
                continue

            # Mean-Reversion quick full take-profit at EMA21 / target or 8-bar time stop
            if pos["strat"] == "MEAN_REV":
                if high_p >= pos["tp1"] or (i - pos["entry_idx"]) >= 8:
                    exec_px = (pos["tp1"] if high_p >= pos["tp1"] else close_p) * (1.0 - slip)
                    gross = pos["shares"] * exec_px
                    fee = gross * comm
                    cash += gross - fee
                    pnl_try = (exec_px - pos["entry_price"]) * pos["shares"] - fee - (pos["entry_price"] * pos["shares"] * comm)
                    pnl_pct = (exec_px / pos["entry_price"] - 1.0) * 100.0
                    symbol_pnl[sym] = symbol_pnl.get(sym, 0.0) + pnl_try
                    mr_trade_cnt += 1
                    trades.append(
                        {
                            "symbol": sym, "sector": pos["sector"], "strategy": "MEAN_REV",
                            "entry_date": pos["entry_date"], "exit_date": dt_str,
                            "entry_price": round(pos["entry_price"], 2), "exit_price": round(exec_px, 2),
                            "shares": pos["shares"], "pnl_try": round(pnl_try, 2), "pnl_pct": round(pnl_pct, 2),
                            "exit_reason": "MR_TARGET" if high_p >= pos["tp1"] else "MR_TIME_EXIT",
                        }
                    )
                    del positions[sym]
                continue

            # Trend trade: partial exit at TP1 + runner SuperTrend/ATR trail
            if not pos["tp1_hit"] and high_p >= pos["tp1"] and pos["shares"] >= 3:
                partial = max(1, int(pos["shares"] * 0.40))
                exec_px = pos["tp1"] * (1.0 - slip)
                gross = partial * exec_px
                fee = gross * comm
                cash += gross - fee
                pnl_try = (exec_px - pos["entry_price"]) * partial - fee - (pos["entry_price"] * partial * comm)
                pnl_pct = (exec_px / pos["entry_price"] - 1.0) * 100.0
                symbol_pnl[sym] = symbol_pnl.get(sym, 0.0) + pnl_try
                trend_trade_cnt += 1
                trades.append(
                    {
                        "symbol": sym, "sector": pos["sector"], "strategy": "TREND",
                        "entry_date": pos["entry_date"], "exit_date": dt_str,
                        "entry_price": round(pos["entry_price"], 2), "exit_price": round(exec_px, 2),
                        "shares": partial, "pnl_try": round(pnl_try, 2), "pnl_pct": round(pnl_pct, 2),
                        "exit_reason": "TP1_PARTIAL",
                    }
                )
                pos["shares"] -= partial
                pos["tp1_hit"] = True
                pos["stop"] = max(pos["stop"], round(pos["entry_price"] * 1.002, 2))

            if pos["tp1_hit"]:
                atr_trail = close_p - 2.5 * atr_p
                st_trail = st_line if st_dir == 1 else atr_trail
                pos["stop"] = max(pos["stop"], round(min(atr_trail, st_trail), 2))

        # 4. End-of-Bar Dual-Strategy Candidate Scan
        if i < n - 1:
            candidates: list[tuple[str, float, str]] = []
            for sym, idf in ind_map.items():
                s_idx = pos_idx_map[sym].get(dt)
                if s_idx is None or s_idx < 40:
                    continue
                comp, pillars, _, _ = score_bar(
                    idf, idx=s_idx, sr=None, weights=weights,
                    enable_ichimoku=rt.enable_ichimoku_bonus, enable_divergence=rt.enable_divergence_bonus,
                )
                row_s = idf.iloc[s_idx]
                st_dir = int(row_s["ST_Dir"])
                if sym in positions:
                    if positions[sym]["strat"] == "TREND" and st_dir == -1 and (comp <= -30.0 or pillars.trend < -20.0):
                        pending_sells[sym] = "SIGNAL_SELL"
                else:
                    rs20_v = float(row_s["RS_20"])
                    above_ema50 = float(row_s["Close"]) > float(row_s["EMA50"])
                    if comp >= eff_buy_thr and pillars.trend >= 15.0 and above_ema50 and rs20_v > 0.0:
                        candidates.append((sym, comp + min(25.0, rs20_v * 1.2), "TREND"))
                    elif enable_mean_reversion and regime_state in ("BEAR", "CAUTION"):
                        mr = score_mean_reversion(idf, idx=s_idx)
                        if mr.triggered and mr.score >= 65.0:
                            candidates.append((sym, mr.score, "MEAN_REV"))
            candidates.sort(key=lambda kv: kv[1], reverse=True)
            pending_buys = candidates[:max_positions]

        # 5. Mark-to-market Portfolio Equity vs XU100
        mv = sum(p["shares"] * p["last_price"] for p in positions.values())
        eq = cash + mv
        xu_eq = initial_capital * (b_close / xu_start)
        pos_counts.append(len(positions))
        equity_curve.append({"date": dt_str, "equity": round(eq, 2), "xu100": round(xu_eq, 2), "positions": len(positions)})

    # Close remaining open positions at final close
    final_dt_str = str(dates[-1])[:10]
    for sym, pos in list(positions.items()):
        px = pos["last_price"]
        gross = pos["shares"] * px
        fee = gross * comm
        cash += gross - fee
        pnl_try = (px - pos["entry_price"]) * pos["shares"] - fee - (pos["entry_price"] * pos["shares"] * comm)
        pnl_pct = (px / pos["entry_price"] - 1.0) * 100.0
        symbol_pnl[sym] = symbol_pnl.get(sym, 0.0) + pnl_try
        trades.append(
            {
                "symbol": sym, "sector": pos["sector"], "strategy": pos["strat"],
                "entry_date": pos["entry_date"], "exit_date": final_dt_str,
                "entry_price": round(pos["entry_price"], 2), "exit_price": round(px, 2),
                "shares": pos["shares"], "pnl_try": round(pnl_try, 2), "pnl_pct": round(pnl_pct, 2),
                "exit_reason": "END_OF_TEST",
            }
        )

    final_equity = round(cash, 2)
    eq_series = pd.Series([p["equity"] for p in equity_curve], dtype=float)
    rets = eq_series.pct_change().dropna()

    total_ret = (final_equity / initial_capital - 1.0) * 100.0
    xu_ret = (float(b_ind["Close"].iloc[-1]) / xu_start - 1.0) * 100.0
    years = max(len(eq_series) / 252.0, 1.0 / 12.0)
    cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if final_equity > 0 else -100.0

    run_max = eq_series.cummax()
    dd = (eq_series - run_max) / run_max.replace(0.0, np.nan) * 100.0
    max_dd = float(dd.min()) if not dd.empty else 0.0

    std_r = float(rets.std()) if len(rets) > 1 else 0.0
    sharpe = (float(rets.mean()) / std_r * np.sqrt(252.0)) if std_r > 1e-9 else 0.0
    down = rets[rets < 0]
    down_std = float(down.std()) if len(down) > 1 else 0.0
    sortino = (float(rets.mean()) / down_std * np.sqrt(252.0)) if down_std > 1e-9 else 0.0
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 0.1 else 0.0

    total_tr = len(trades)
    wins = [t for t in trades if t["pnl_try"] > 0]
    losses = [t for t in trades if t["pnl_try"] <= 0]
    win_rate = (len(wins) / total_tr * 100.0) if total_tr > 0 else 0.0
    gp = sum(t["pnl_try"] for t in wins)
    gl = abs(sum(t["pnl_try"] for t in losses))
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)

    top_contrib = [
        {"symbol": s, "pnl_try": round(v, 2)}
        for s, v in sorted(symbol_pnl.items(), key=lambda kv: kv[1], reverse=True)[:8]
    ]
    mc = run_monte_carlo(trades, initial_capital=initial_capital, simulations=1000)
    stress_summary = compute_tail_risk_summary(rets, portfolio_value=final_equity, horizon_days=1)
    sim_dates = dates[warmup : warmup + len(eq_series)]
    brinson_attr = reconstruct_portfolio_daily_brinson(
        trades=trades,
        ind_map=ind_map,
        sector_map=sector_map,
        sim_dates=sim_dates,
        equity_values=eq_series.to_numpy(dtype=float),
        daily_cash_rate=daily_ppf,
        benchmark_name=f"{universe_name.upper()} Sektör Kıstası",
        xu100_return_pct=xu_ret,
    )
    brinson_attr["reported_backtest_return_pct"] = round(total_ret, 4)
    brinson_attr["tracking_reconciliation_diff_pct"] = round(
        total_ret - float(brinson_attr.get("portfolio_return_pct", total_ret)), 4
    )
    pf_years = max(len(eq_series) / 252.0, 1.0 / 12.0)
    eff_cost_schedule = cost_schedule or BISTCostSchedule(brokerage_commission_rate=comm)
    fx_aligned, fx_s, fx_e = align_series_to_equity_curve(equity_curve, usdtry_df)
    gold_aligned, _, _ = align_series_to_equity_curve(equity_curve, gold_df)
    rr = compute_real_return_metrics(
        equity_curve=equity_curve,
        initial_capital=initial_capital,
        years=pf_years,
        bars_per_year=252.0,
        trades=trades,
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

    return PortfolioBacktestResult(
        universe_name=universe_name,
        symbols_tested=len(ind_map),
        start_date=str(dates[warmup])[:10],
        end_date=final_dt_str,
        bars_tested=n - warmup,
        initial_capital=round(initial_capital, 2),
        final_equity=final_equity,
        total_return_pct=round(total_ret, 2),
        cagr_pct=round(cagr, 2),
        xu100_return_pct=round(xu_ret, 2),
        alpha_vs_xu100_pct=round(total_ret - xu_ret, 2),
        ppf_interest_earned_try=round(ppf_earned, 2),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_ratio=round(sharpe, 2),
        sortino_ratio=round(sortino, 2),
        calmar_ratio=round(calmar, 2),
        total_trades=total_tr,
        trend_trades=trend_trade_cnt,
        mean_reversion_trades=mr_trade_cnt,
        win_rate_pct=round(win_rate, 1),
        profit_factor=round(min(pf, 99.0), 2),
        avg_positions_held=round(float(np.mean(pos_counts)) if pos_counts else 0.0, 2),
        top_contributors=top_contrib,
        monte_carlo=mc.to_dict(),
        equity_curve=equity_curve,
        trades=trades[-80:],
        algo_mode=algo_norm,
        avg_slippage_bps=round(float(np.mean(impact_slip_bps_list)) if impact_slip_bps_list else (slip * 10_000.0), 2),
        total_impact_cost_try=round(impact_cost_total_try, 2),
        var_95=float(stress_summary.get("var_95_pct", 0.0)),
        var_99=float(stress_summary.get("var_99_pct", 0.0)),
        es_95=float(stress_summary.get("es_95_pct", 0.0)),
        es_99=float(stress_summary.get("es_99_pct", 0.0)),
        stress_summary=stress_summary,
        brinson_attribution=brinson_attr,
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
        allocation_method=alloc_norm,
        rebalance_freq_days=max(5, int(rebalance_freq_days)),
        avg_turnover_pct=float(opt_sched.get("avg_turnover_pct", 0.0)),
        portfolio_optimization=opt_sched,
    )


def run_walk_forward(
    symbol: str,
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    n_folds: int = 3,
    candidate_thresholds: list[float] | None = None,
    initial_capital: float = 250_000.0,
    config: BotConfig | None = None,
) -> WalkForwardResult:
    """Rolling In-Sample / Out-of-Sample Walk-Forward validation."""
    thresholds = candidate_thresholds or [25.0, 35.0, 45.0, 55.0]
    n = len(df)
    if n < 240:
        raise ValueError(f"{symbol} için Walk-Forward doğrulaması adına en az 240 bar gereklidir (mevcut: {n}).")

    fold_span = n // (n_folds + 1)
    is_len = max(140, int(fold_span * 1.4))
    oos_len = max(65, fold_span)

    folds: list[WalkForwardFold] = []
    comp_oos = 1.0
    comp_bh = 1.0

    for f in range(n_folds):
        is_start_i = f * oos_len
        is_end_i = is_start_i + is_len
        oos_end_i = min(n, is_end_i + oos_len)
        if oos_end_i - is_end_i < 55:
            break

        is_df = df.iloc[is_start_i:is_end_i]
        oos_warmup = min(70, is_end_i)
        oos_df = df.iloc[is_end_i - oos_warmup : oos_end_i]

        best_thr = thresholds[0]
        best_score = -1e9
        best_is_ret = 0.0

        for thr in thresholds:
            try:
                bt_is = run_backtest(
                    symbol=symbol, df=is_df, benchmark_df=benchmark_df,
                    initial_capital=initial_capital, buy_threshold=thr, config=config,
                )
                obj = bt_is.sharpe_ratio * 15.0 + bt_is.total_return_pct * 0.5 + bt_is.max_drawdown_pct * 0.3
                if obj > best_score:
                    best_score = obj
                    best_thr = thr
                    best_is_ret = bt_is.total_return_pct
            except Exception:
                continue

        bt_oos = run_backtest(
            symbol=symbol, df=oos_df, benchmark_df=benchmark_df,
            initial_capital=initial_capital, buy_threshold=best_thr, config=config,
        )

        comp_oos *= 1.0 + bt_oos.total_return_pct / 100.0
        comp_bh *= 1.0 + bt_oos.buy_and_hold_pct / 100.0

        folds.append(
            WalkForwardFold(
                fold=f + 1, is_start=str(is_df.index[0])[:10], is_end=str(is_df.index[-1])[:10],
                oos_start=bt_oos.start_date, oos_end=bt_oos.end_date, best_buy_threshold=best_thr,
                is_return_pct=round(best_is_ret, 2), oos_return_pct=bt_oos.total_return_pct,
                oos_bh_pct=bt_oos.buy_and_hold_pct, oos_max_dd_pct=bt_oos.max_drawdown_pct,
                oos_sharpe=bt_oos.sharpe_ratio, oos_trades=bt_oos.total_trades, oos_win_rate_pct=bt_oos.win_rate_pct,
            )
        )

    if not folds:
        raise ValueError("Walk-Forward dilimleri oluşturulamadı.")

    avg_is = float(np.mean([x.is_return_pct for x in folds]))
    avg_oos = float(np.mean([x.oos_return_pct for x in folds]))
    eff = (avg_oos / avg_is) if avg_is > 1.0 else (1.0 if avg_oos >= 0 else 0.0)
    eff = round(max(-2.0, min(3.0, eff)), 2)

    if eff >= 0.6 and avg_oos > 0:
        risk_lbl = "Düşük Aşırı Uyum Riski (Güçlü OOS Genelleme)"
    elif avg_oos >= 0:
        risk_lbl = "Orta Aşırı Uyum Riski (Dengeli OOS)"
    else:
        risk_lbl = "Yüksek Aşırı Uyum / Rejim Hassasiyeti (Parametre Gözden Geçirilmeli)"

    return WalkForwardResult(
        symbol=symbol, folds_count=len(folds),
        avg_is_return_pct=round(avg_is, 2), avg_oos_return_pct=round(avg_oos, 2),
        compounded_oos_return_pct=round((comp_oos - 1.0) * 100.0, 2),
        compounded_bh_return_pct=round((comp_bh - 1.0) * 100.0, 2),
        oos_efficiency_ratio=eff, overfitting_risk_tr=risk_lbl, folds=[asdict(x) for x in folds],
    )
