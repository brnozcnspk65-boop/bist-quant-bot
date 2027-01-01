"""FastAPI REST API & Web Dashboard server for BIST Quant Signal Bot (v6.0)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi import FastAPI as _BaseFastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from bist_bot import __version__
from bist_bot.ai_analyst import (
    filter_custom_screener,
    generate_ai_stock_brief,
    get_ai_engine_label,
    is_gemini_configured,
    parse_turkish_screener_query,
)
from bist_bot.alerts_store import AlertsStore
from bist_bot.alpha_engine import AlphaEngine, build_digest_message
from bist_bot.analytics.explainability import (
    build_signal_attribution_tree,
    run_hypothesis_lab,
)
from bist_bot.analytics.real_return import BISTCostSchedule, compute_tms29_normalization
from bist_bot.audit_trail import AuditTrailStore
from bist_bot.backtest.engine import compare_pit_vs_non_pit, run_backtest
from bist_bot.backtest.market_impact import (
    compare_execution_algorithms,
    get_bist_tick_size,
    get_intraday_liquidity_curve,
    simulate_order_execution,
)
from bist_bot.backtest.bayesian_optimizer import run_dynamic_walk_forward
from bist_bot.backtest.portfolio_engine import (
    diagnose_portfolio_pit_bias,
    run_portfolio_backtest,
    run_walk_forward,
)
from bist_bot.brokers import (
    OrderManagementSystem,
    OrderRequest,
    PaperBrokerAdapter,
    get_broker_adapter,
    list_broker_statuses,
)
from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.bist_screener import AllBistScreener, LivePatchedMarketProvider
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.data.fundamentals import (
    FundamentalProfile,
    FundamentalProvider,
    compute_fundamental_quality,
    detect_inflation_value_trap,
)
from bist_bot.data.kap_news import KAPNewsMonitor
from bist_bot.data.point_in_time import PITManager
from bist_bot.data.yahoo_provider import YahooFinanceProvider, _is_bist_session_open
from bist_bot.db import get_db_backend_label, is_postgres_active, warmup_db_connection
from bist_bot.indicators.technical import compute_indicators, detect_chart_markers
from bist_bot.microstructure import (
    analyze_microstructure,
    scan_liquidity_shocks,
    synthesize_lob_from_ohlcv,
)
from bist_bot.sentiment import (
    analyze_stock_sentiment,
    scan_market_sentiment,
)
from bist_bot.ml.cross_sectional_ranker import (
    build_cross_sectional_leaderboard,
    compute_five_factor_exposures,
    evaluate_factor_ic_time_series,
)
from bist_bot.ml.drift_monitor import get_active_drift_meta_state
from bist_bot.ml.meta_labeler import evaluate_meta_probability
from bist_bot.notifications.telegram import TelegramNotifier
from bist_bot.notifications.telegram_bot import InteractiveTelegramBot
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.reporting.eod_report import build_eod_report, screener_items_to_csv, signals_to_csv
from bist_bot.risk.optimizer import (
    OptimizationConstraints,
    compare_optimization_methods,
    optimize_portfolio,
)
from bist_bot.risk.portfolio_risk import check_correlation_guard, compute_correlation_matrix, run_monte_carlo
from bist_bot.risk.stress_test import list_stress_scenarios, run_portfolio_stress_test
from bist_bot.settings_store import SettingsStore
from bist_bot.signal_tracker import SignalTracker
from bist_bot.strategy.regime import evaluate_market_regime, get_cached_global_macro
from bist_bot.strategy.scoring import scan_universe_full, score_symbol
from bist_bot.strategy.usd_analysis import compute_usd_analysis, fetch_usdtry
from bist_bot.universe import BIST_STOCKS, get_universe, normalize_symbol, search_stocks, sync_bist_universe

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class BacktestRequest(BaseModel):
    symbol: str = Field(..., examples=["THYAO"])
    timeframe: str = Field("1d", pattern="^(1d|4h|1wk)$")
    period: str = Field("2y")
    initial_capital: float = Field(250_000.0, gt=1000)
    buy_threshold: float = Field(35.0, ge=0, le=90)
    sell_threshold: float = Field(-30.0, ge=-90, le=0)
    use_regime_filter: bool = True
    use_market_impact: bool = False
    algo_mode: str = Field("INSTANT", pattern="^(INSTANT|TWAP|VWAP|instant|twap|vwap)$")
    num_slices: int = Field(8, ge=1, le=32)
    use_pit: bool = False
    as_of_date: str | None = None
    demo: bool = False


class PortfolioBacktestRequest(BaseModel):
    universe: str = Field("bist30")
    period: str = Field("2y")
    initial_capital: float = Field(250_000.0, gt=1000)
    max_positions: int = Field(6, ge=2, le=15)
    max_sector_pct: float = Field(30.0, ge=10.0, le=100.0)
    buy_threshold: float = Field(42.0, ge=10.0, le=80.0)
    annual_ppf_rate_pct: float = Field(42.0, ge=0.0, le=100.0)
    enable_mean_reversion: bool = True
    max_correlation: float = Field(0.78, ge=0.3, le=1.0)
    use_market_impact: bool = False
    algo_mode: str = Field("INSTANT", pattern="^(INSTANT|TWAP|VWAP|instant|twap|vwap)$")
    num_slices: int = Field(8, ge=1, le=32)
    allocation_method: str = Field("equal", pattern="^(equal|hrp|black_litterman|min_cvar|risk_parity|min_variance)$")
    rebalance_freq_days: int = Field(20, ge=5, le=120)
    turnover_limit: float | None = Field(None, gt=0.0, le=1.0)
    cvar_alpha: float = Field(0.95, gt=0.5, lt=0.999)
    risk_aversion: float = Field(2.5, gt=0.1, le=20.0)
    cov_method: str = Field("ledoit_wolf_ewma", pattern="^(ledoit_wolf_ewma|ledoit_wolf|ewma|sample)$")
    use_pit: bool = False
    as_of_date: str | None = None
    demo: bool = False


class PITUniverseRecordRequest(BaseModel):
    symbol: str = Field(..., examples=["THYAO"])
    index_name: str = Field("BIST30")
    entry_date: str = Field(..., examples=["2020-01-01"])
    exit_date: str | None = None
    is_delisted: bool = False
    delisted_date: str | None = None
    disclosed_at: str | None = None


class PITCorporateActionRequest(BaseModel):
    symbol: str = Field(..., examples=["SASA"])
    ex_date: str = Field(..., examples=["2024-01-04"])
    action_type: str = Field(..., examples=["SPLIT"])
    ratio: float = Field(1.0, gt=0.0)
    amount: float = Field(0.0, ge=0.0)
    subscription_price: float = Field(0.0, ge=0.0)
    disclosed_at: str | None = None
    notes: str = ""


class PITFundamentalRecordRequest(BaseModel):
    symbol: str = Field(..., examples=["EREGL"])
    effective_date: str = Field(..., examples=["2023-12-31"])
    disclosed_at: str = Field(..., examples=["2024-02-15"])
    restatement_version: int = Field(1, ge=1, le=50)
    payload: dict[str, Any] = Field(default_factory=dict)


class PITCompareRequest(BaseModel):
    symbol: str = Field("THYAO")
    as_of_date: str | None = None
    timeframe: str = Field("1d", pattern="^(1d|4h|1wk)$")
    period: str = Field("2y")
    initial_capital: float = Field(250_000.0, gt=1000)
    buy_threshold: float = Field(35.0, ge=0, le=90)
    sell_threshold: float = Field(-30.0, ge=-90, le=0)
    use_regime_filter: bool = True
    demo: bool = False


class PITPortfolioDiagnoseRequest(BaseModel):
    universe: str = Field("bist30")
    as_of_date: str | None = None
    period: str = Field("2y")
    initial_capital: float = Field(250_000.0, gt=1000)
    max_positions: int = Field(6, ge=2, le=15)
    max_sector_pct: float = Field(30.0, ge=10.0, le=100.0)
    buy_threshold: float = Field(42.0, ge=10.0, le=80.0)
    demo: bool = False


class PortfolioOptimizeRequest(BaseModel):
    symbols: list[str] | None = None
    universe: str = Field("bist30")
    period: str = Field("1y")
    method: str = Field("hrp", pattern="^(equal|hrp|black_litterman|min_cvar|risk_parity|min_variance|compare)$")
    cov_method: str = Field("ledoit_wolf_ewma", pattern="^(ledoit_wolf_ewma|ledoit_wolf|ewma|sample)$")
    ewma_span: int = Field(60, ge=10, le=252)
    min_weight: float = Field(0.0, ge=0.0, le=0.5)
    max_weight: float = Field(0.30, gt=0.0, le=1.0)
    max_sector_weight: float = Field(0.40, gt=0.0, le=1.0)
    turnover_limit: float | None = Field(None, gt=0.0, le=1.0)
    prev_weights: dict[str, float] | None = None
    ewma_blend: float = Field(0.5, ge=0.0, le=1.0)
    cvar_alpha: float = Field(0.95, gt=0.5, lt=0.999)
    risk_aversion: float = Field(2.5, gt=0.1, le=20.0)
    tau: float = Field(0.05, gt=0.001, le=1.0)
    target_cash_pct: float = Field(0.0, ge=0.0, le=0.95)
    risk_free_rate_pct: float = Field(42.0, ge=0.0, le=150.0)
    views: list[dict[str, Any]] | None = None
    demo: bool = False


class ExecutionImpactRequest(BaseModel):
    symbol: str = Field(..., examples=["THYAO"])
    side: str = Field("BUY", pattern="^(BUY|SELL|buy|sell)$")
    shares: int = Field(..., gt=0)
    reference_price: float | None = Field(None, gt=0)
    adv_shares: float | None = Field(None, gt=0)
    daily_volatility: float | None = Field(None, gt=0, le=0.25)
    algo_mode: str = Field("VWAP", pattern="^(INSTANT|TWAP|VWAP|instant|twap|vwap)$")
    num_slices: int = Field(8, ge=1, le=32)
    demo: bool = False


class WalkForwardRequest(BaseModel):
    symbol: str = Field("ASELS")
    period: str = Field("3y")
    n_folds: int = Field(3, ge=2, le=5)
    initial_capital: float = Field(250_000.0, gt=1000)
    demo: bool = False


class MonteCarloRequest(BaseModel):
    symbol: str = Field("TUPRS")
    period: str = Field("2y")
    initial_capital: float = Field(250_000.0, gt=1000)
    simulations: int = Field(1000, ge=100, le=5000)
    demo: bool = False


class StressTestRequest(BaseModel):
    chat_id: str | None = None
    custom_weights: dict[str, float] | None = None
    portfolio_value: float = Field(250_000.0, gt=0)
    cash: float | None = None
    scenario_ids: list[str] | None = None
    distribution: str = Field("student_t", pattern="^(student_t|normal)$")
    df: float = Field(5.0, gt=2.2, le=50.0)
    correlation_shock: float = Field(0.35, ge=0.0, le=0.95)
    jump_prob: float = Field(0.02, ge=0.0, le=0.25)
    simulations: int = Field(1500, ge=200, le=10000)
    horizon_days: int = Field(10, ge=1, le=60)
    viop_short_contracts: int | None = Field(None, ge=0)
    viop_price: float | None = Field(None, gt=0)
    use_benchmark_if_empty: bool = True
    demo: bool = False


class TradingViewWebhookRequest(BaseModel):
    secret: str = ""
    symbol: str = Field(..., examples=["THYAO"])
    action: str = Field(..., pattern="^(BUY|SELL|AL|SAT|buy|sell|al|sat)$")
    price: float | None = None
    strategy: str = "TradingView Pine"
    auto_paper_trade: bool = False
    notify_telegram: bool = True
    demo: bool = False


class SettingsUpdateRequest(BaseModel):
    risk_per_trade_pct: float | None = Field(None, ge=0.25, le=5.0)
    max_position_pct: float | None = Field(None, ge=5.0, le=40.0)
    max_open_positions: int | None = Field(None, ge=1, le=20)
    max_sector_pct: float | None = Field(None, ge=10.0, le=100.0)
    atr_stop_multiplier: float | None = Field(None, ge=1.0, le=4.0)
    tp1_r_multiple: float | None = Field(None, ge=1.2, le=5.0)
    tp2_r_multiple: float | None = Field(None, ge=2.0, le=8.0)
    weight_trend: float | None = Field(None, ge=0.0, le=1.0)
    weight_momentum: float | None = Field(None, ge=0.0, le=1.0)
    weight_volume: float | None = Field(None, ge=0.0, le=1.0)
    weight_structure: float | None = Field(None, ge=0.0, le=1.0)
    weight_relative_strength: float | None = Field(None, ge=0.0, le=1.0)
    enable_ichimoku_bonus: bool | None = None
    enable_divergence_bonus: bool | None = None
    enable_vbts_guard: bool | None = None
    enable_fundamental_filter: bool | None = None
    min_daily_turnover_try: float | None = Field(None, ge=0.0)
    max_pe_ratio: float | None = Field(None, ge=5.0, le=200.0)
    broker_mode: str | None = Field(None, pattern="^(paper|algolab|matriks|idealdata)$")


class PaperBuyRequest(BaseModel):
    symbol: str
    shares: int = Field(..., gt=0)
    price: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    tp1: float = Field(..., gt=0)
    tp2: float = Field(..., gt=0)
    note: str = ""
    chat_id: str | None = None
    execution_algo: str = Field("INSTANT", pattern="^(INSTANT|TWAP|VWAP|instant|twap|vwap)$")
    num_slices: int = Field(1, ge=1, le=32)
    adv_shares: float | None = Field(None, gt=0)
    daily_volatility: float = Field(0.025, gt=0, le=0.25)


class PaperSellRequest(BaseModel):
    symbol: str
    price: float = Field(..., gt=0)
    shares: int | None = None
    reason: str = "MANUAL_SELL"
    chat_id: str | None = None
    execution_algo: str = Field("INSTANT", pattern="^(INSTANT|TWAP|VWAP|instant|twap|vwap)$")
    num_slices: int = Field(1, ge=1, le=32)
    adv_shares: float | None = Field(None, gt=0)
    daily_volatility: float = Field(0.025, gt=0, le=0.25)

class ViopShortRequest(BaseModel):
    symbol: str = "XU0301!"
    contracts: int = Field(..., gt=0)
    price: float = Field(..., gt=0)
    chat_id: str | None = None

class ViopCloseRequest(BaseModel):
    symbol: str = "XU0301!"
    price: float = Field(..., gt=0)
    chat_id: str | None = None


class PortfolioResetRequest(BaseModel):
    initial_capital: float = Field(250_000.0, gt=1000)
    chat_id: str | None = None


class OmsSubmitOrderRequest(BaseModel):
    symbol: str = Field(..., examples=["THYAO"])
    side: str = Field(..., pattern="^(BUY|SELL|VIOP_SHORT|VIOP_CLOSE|buy|sell|viop_short|viop_close)$")
    shares: int = Field(..., gt=0)
    price: float = Field(..., gt=0)
    arrival_price: float | None = Field(None, gt=0)
    client_order_id: str | None = None
    broker_mode: str | None = Field(None, pattern="^(paper|algolab|matriks|ideal|idealdata)$")
    stop_loss: float | None = Field(None, gt=0)
    tp1: float | None = Field(None, gt=0)
    tp2: float | None = Field(None, gt=0)
    note: str = ""
    chat_id: str | None = None
    execution_algo: str = Field("INSTANT", pattern="^(INSTANT|TWAP|VWAP|instant|twap|vwap)$")
    num_slices: int = Field(1, ge=1, le=32)
    adv_shares: float | None = Field(None, gt=0)
    daily_volatility: float = Field(0.025, gt=0, le=0.25)


class OmsCancelOrderRequest(BaseModel):
    client_order_id: str
    broker_mode: str | None = Field(None, pattern="^(paper|algolab|matriks|ideal|idealdata)$")
    reason: str = "API_CANCEL"


class OmsKillSwitchRequest(BaseModel):
    active: bool
    reason: str = "API_TOGGLE"
    cancel_open: bool = False


class OmsReconcileRequest(BaseModel):
    broker_mode: str | None = Field(None, pattern="^(paper|algolab|matriks|ideal|idealdata)$")
    chat_id: str = "default"


class TelegramTestRequest(BaseModel):
    symbol: str = "THYAO"
    bot_token: str | None = None
    chat_id: str | None = None
    dry_run: bool = True


class TelegramCommandRequest(BaseModel):
    command: str = Field(..., examples=["/rejim"])
    demo: bool = False


class TelegramWebhookSetupRequest(BaseModel):
    public_url: str | None = None
    secret_token: str | None = None


class WatchlistRequest(BaseModel):
    symbol: str = Field(..., examples=["THYAO"])
    chat_id: str | None = None
    price: float | None = Field(None, gt=0)


class AlertCreateRequest(BaseModel):
    symbol: str = Field(..., examples=["THYAO"])
    condition: str = Field(..., pattern="^(PRICE_ABOVE|PRICE_BELOW|SIGNAL_BUY|SIGNAL_MR)$")
    target_value: float | None = Field(None, gt=0)
    note: str = ""
    chat_id: str | None = None


class FavoriteNoteRequest(BaseModel):
    symbol: str = Field(..., examples=["THYAO"])
    note: str = Field(..., max_length=500)
    chat_id: str | None = None


class CustomScreenerRequest(BaseModel):
    query: str = ""
    market: str = "ALL"
    sector: str = "ALL"
    signal: str = "ALL"
    max_pe: float | None = Field(None, gt=0)
    max_pb: float | None = Field(None, gt=0)
    min_roe: float | None = None
    min_rsi: float | None = Field(None, ge=0, le=100)
    max_rsi: float | None = Field(None, ge=0, le=100)
    min_rvol: float | None = Field(None, ge=0)
    min_score: float | None = Field(None, ge=-100, le=100)
    only_safe: bool = False
    no_illusion: bool = False
    limit: int = Field(50, ge=1, le=200)
    demo: bool = False


class SubscriptionUpdateRequest(BaseModel):
    chat_id: str | None = None
    morning_enabled: bool | None = None
    evening_enabled: bool | None = None


class EvolutionIdeaRequest(BaseModel):
    idea_text: str = Field(..., min_length=4, max_length=400)
    chat_id: str | None = None
    source: str = "WEB"


class EvolutionCodeTriggerRequest(BaseModel):
    idea: str = ""
    idea_text: str = ""
    auto_merge: bool = True


class DriftRecalibrateRequest(BaseModel):
    symbol: str = Field("THYAO")
    period: str = Field("2y")
    n_folds: int = Field(3, ge=2, le=5)
    force: bool = True
    demo: bool = False


class BayesianOptimizeRequest(BaseModel):
    symbols: list[str] | None = None
    symbol: str | None = Field(None, examples=["THYAO"])
    period: str = Field("2y")
    n_trials: int = Field(12, ge=4, le=100)
    n_folds: int = Field(3, ge=2, le=6)
    mode: str = Field("rolling", pattern="^(rolling|anchored)$")
    purge_bars: int = Field(5, ge=0, le=60)
    embargo_bars: int = Field(5, ge=0, le=60)
    backend: str = Field("auto", pattern="^(auto|optuna|numpy_tpe)$")
    include_weights: bool = True
    min_wfe: float = Field(0.40, ge=-1.0, le=2.0)
    min_dsr: float = Field(0.50, ge=0.0, le=1.0)
    max_pbo_proxy: float = Field(0.60, ge=0.0, le=1.0)
    min_stability: float = Field(0.45, ge=0.0, le=1.0)
    min_oos_return_pct: float = Field(0.0, ge=-50.0, le=100.0)
    min_oos_trades: int = Field(3, ge=0, le=100)
    min_improvement: float = Field(0.25, ge=0.0, le=50.0)
    apply_winner: bool = True
    seed: int = Field(42)
    demo: bool = False


class DynamicWalkForwardRequest(BaseModel):
    symbol: str = Field("THYAO", examples=["THYAO"])
    symbols: list[str] | None = None
    period: str = Field("2y")
    n_folds: int = Field(3, ge=2, le=6)
    mode: str = Field("rolling", pattern="^(rolling|anchored)$")
    purge_bars: int = Field(5, ge=0, le=60)
    embargo_bars: int = Field(5, ge=0, le=60)
    n_trials: int = Field(10, ge=4, le=80)
    backend: str = Field("auto", pattern="^(auto|optuna|numpy_tpe)$")
    include_weights: bool = False
    initial_capital: float = Field(250_000.0, gt=1000)
    use_regime_filter: bool = True
    use_market_impact: bool = False
    algo_mode: str = Field("INSTANT", pattern="^(INSTANT|TWAP|VWAP|instant|twap|vwap)$")
    min_wfe: float = Field(0.40, ge=-1.0, le=2.0)
    min_dsr: float = Field(0.50, ge=0.0, le=1.0)
    max_pbo_proxy: float = Field(0.60, ge=0.0, le=1.0)
    min_stability: float = Field(0.45, ge=0.0, le=1.0)
    seed: int = Field(42)
    demo: bool = False


class HypothesisRunRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=400, examples=["RSI < 40 ve RVOL > 1.5"])
    target_metric: str | None = Field(None, examples=["change_pct"])
    universe: str = Field("bist30")
    alpha: float = Field(0.05, gt=0.001, lt=0.25)
    demo: bool = False
    records: list[dict[str, Any]] | None = None


def _detect_public_base_url() -> str:
    url = os.getenv("PUBLIC_BASE_URL", "").strip() or os.getenv("RENDER_EXTERNAL_URL", "").strip()
    if not url:
        koyeb = os.getenv("KOYEB_PUBLIC_DOMAIN", "").strip()
        if koyeb:
            url = f"https://{koyeb}" if not koyeb.startswith("http") else koyeb
    return url.rstrip("/")


def create_app(config: BotConfig | None = None) -> FastAPI:
    from bist_bot.evolution import EvolutionEngine

    cfg = config or DEFAULT_CONFIG

    yahoo_provider = YahooFinanceProvider(config=cfg, allow_demo_fallback=True)
    demo_provider = DemoMarketDataProvider()
    audit_store = AuditTrailStore(config=cfg)
    portfolio = PaperPortfolio(config=cfg)
    settings_store = SettingsStore(config=cfg)
    alerts_store = AlertsStore(config=cfg, audit_store=audit_store)
    signal_tracker = SignalTracker(config=cfg)
    evolution_engine = EvolutionEngine(config=cfg, audit_store=audit_store)
    try:
        evolution_engine.sync_from_genome_json(settings_store)
    except Exception:
        pass
    fund_provider = FundamentalProvider(config=cfg)
    kap_monitor = KAPNewsMonitor(config=cfg)
    bist_screener = AllBistScreener(config=cfg)
    live_provider = LivePatchedMarketProvider(yahoo_provider, bist_screener)
    alpha_engine = AlphaEngine(
        screener=bist_screener,
        provider=live_provider,
        kap_monitor=kap_monitor,
        signal_tracker=signal_tracker,
        audit_store=audit_store,
    )

    def _fetch_close_history_map(symbols: list[str], period: str, demo_mode: bool) -> dict[str, Any]:
        import pandas as _pd

        prov = demo_provider if demo_mode else live_provider
        out: dict[str, Any] = {}
        for sym in dict.fromkeys(s.upper() for s in symbols if s):
            try:
                res = prov.get_ohlcv(sym, timeframe="1d", period=period, force_refresh=False)
                df = res.df if hasattr(res, "df") else res
                if isinstance(df, _pd.DataFrame) and not df.empty and "Close" in df.columns:
                    s_close = df["Close"].dropna()
                    if len(s_close) >= 2:
                        out[sym] = s_close
            except Exception:
                continue
        return out

    def _attach_holding_network_routes(_app: _BaseFastAPI) -> None:
        from bist_bot.analytics.holding_network import (
            HOLDING_SUBSIDIARY_MATRIX,
            compute_holding_nav_analysis,
            compute_lead_lag_network,
            simulate_systemic_contagion,
        )

        @_app.get("/api/analytics/holding-nav")
        def api_analytics_holding_nav(
            symbol: str | None = Query(None),
            period: str = Query("6mo"),
            demo: bool = Query(False),
            refresh: bool = Query(False),
        ) -> dict[str, Any]:
            screen_res = bist_screener.screen_all(
                equity_try=portfolio.get_summary()["total_equity"],
                risk_per_trade_pct=settings_store.load().risk_per_trade_pct,
                force_refresh=refresh,
                demo=demo,
            )
            items = screen_res.get("items") or []
            mcap_map: dict[str, float] = {}
            for it in items:
                sym_i = str(it.get("symbol") or "").upper()
                mc = it.get("market_cap") if it.get("market_cap") is not None else it.get("market_cap_try")
                try:
                    if sym_i and mc is not None and float(mc) > 0:
                        mcap_map[sym_i] = float(mc)
                except (TypeError, ValueError):
                    continue
            target_holdings = [normalize_symbol(symbol)] if symbol else sorted(HOLDING_SUBSIDIARY_MATRIX.keys())
            req_syms: list[str] = []
            for h in target_holdings:
                meta = HOLDING_SUBSIDIARY_MATRIX.get(h)
                if meta:
                    req_syms.append(h)
                    req_syms.extend(meta.get("subsidiaries", {}).keys())
            price_hist = _fetch_close_history_map(req_syms, period=period, demo_mode=demo) if req_syms else {}
            analysis = compute_holding_nav_analysis(
                market_caps=mcap_map,
                price_history=price_hist,
                symbols=target_holdings,
            )
            analysis["source"] = "demo" if demo else str(screen_res.get("source") or "live")
            analysis["zero_fabricated_data"] = True
            return analysis

        @_app.get("/api/analytics/lead-lag")
        def api_analytics_lead_lag(
            symbols: str | None = Query(None),
            max_lag: int = Query(2, ge=1, le=2),
            min_abs_corr: float = Query(0.15, ge=0.0, le=0.95),
            period: str = Query("6mo"),
            demo: bool = Query(False),
        ) -> dict[str, Any]:
            import pandas as _pd

            if symbols:
                sym_list = [normalize_symbol(x) for x in symbols.split(",") if x.strip()]
            else:
                default_set: list[str] = []
                for h, meta in HOLDING_SUBSIDIARY_MATRIX.items():
                    default_set.append(h)
                    for sub in list(meta.get("subsidiaries", {}).keys())[:2]:
                        default_set.append(sub)
                sym_list = list(dict.fromkeys(default_set))[:20]
            close_map = _fetch_close_history_map(sym_list, period=period, demo_mode=demo)
            ret_map: dict[str, Any] = {}
            for s, ser in close_map.items():
                r = ser.pct_change().dropna()
                if len(r) >= 20:
                    ret_map[s] = r
            returns_df = _pd.DataFrame(ret_map) if ret_map else _pd.DataFrame()
            res = compute_lead_lag_network(
                returns_df,
                max_lag=max_lag,
                min_abs_corr=min_abs_corr,
            )
            res["source"] = "demo" if demo else "live"
            res["requested_symbols"] = sym_list
            res["zero_fabricated_data"] = True
            return res

        @_app.get("/api/analytics/contagion")
        def api_analytics_contagion(
            shock_symbol: str | None = Query(None),
            shock_pct: float = Query(-10.0, ge=-50.0, le=-0.5),
            damping: float = Query(0.85, gt=0.1, lt=0.99),
            demo: bool = Query(False),
        ) -> dict[str, Any]:
            screen_res = bist_screener.screen_all(
                equity_try=portfolio.get_summary()["total_equity"],
                risk_per_trade_pct=settings_store.load().risk_per_trade_pct,
                force_refresh=False,
                demo=demo,
            )
            items = screen_res.get("items") or []
            mcap_map: dict[str, float] = {}
            for it in items:
                sym_i = str(it.get("symbol") or "").upper()
                mc = it.get("market_cap") if it.get("market_cap") is not None else it.get("market_cap_try")
                try:
                    if sym_i and mc is not None and float(mc) > 0:
                        mcap_map[sym_i] = float(mc)
                except (TypeError, ValueError):
                    continue
            res = simulate_systemic_contagion(
                shock_symbol=normalize_symbol(shock_symbol) if shock_symbol else None,
                shock_pct=shock_pct,
                market_caps=mcap_map,
                damping=damping,
            )
            res["source"] = "demo" if demo else str(screen_res.get("source") or "live")
            res["zero_fabricated_data"] = True
            return res

    def FastAPI(*args: Any, **kwargs: Any) -> _BaseFastAPI:  # noqa: N802
        _app = _BaseFastAPI(*args, **kwargs)
        _attach_holding_network_routes(_app)
        return _app

    def _run_scheduled_digest(slot: str, send_telegram: bool = True, demo: bool = False) -> dict[str, Any]:
        subs = alerts_store.list_subscribers(slot)
        if not subs:
            return {"slot": slot, "subscribers": 0, "sent_count": 0}
        rt = settings_store.load()
        today_str = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d")
        alpha_res = alpha_engine.generate_picks(
            equity_try=portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            top_n=5,
            force_refresh=not demo,
            demo=demo,
            override_provider=demo_provider if demo else live_provider,
        )
        sc_sum = signal_tracker.get_scorecard(limit=10)["summary"]
        bot_tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or cfg.telegram_bot_token
        sent_count = 0
        for cid in subs:
            if not demo and not alerts_store.record_digest_sent(cid, slot, today_str):
                continue
            wl = alerts_store.get_watchlist(chat_id=cid)
            pf = portfolio.get_summary(chat_id=cid)
            msg = build_digest_message(slot, alpha_res, wl, pf, sc_sum)
            if send_telegram and bot_tok:
                res = TelegramNotifier(bot_token=bot_tok, chat_id=cid, config=cfg).send_text(msg, dry_run=False)
                if res.get("sent"):
                    sent_count += 1
            else:
                sent_count += 1
        return {"slot": slot, "subscribers": len(subs), "sent_count": sent_count, "date": today_str}

    def _run_alerts_check(send_telegram: bool = True, demo: bool = False) -> dict[str, Any]:
        rt = settings_store.load()
        data = bist_screener.screen_all(
            equity_try=portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            force_refresh=not demo,
            demo=demo,
        )
        is_live_source = "demo" not in str(data.get("source") or "").lower()
        if not demo and is_live_source:
            try:
                signal_tracker.sync_with_screener(data["items"])
            except Exception:
                pass

        default_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip() or cfg.telegram_chat_id
        bot_tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or cfg.telegram_bot_token
        triggered = (
            alerts_store.evaluate_alerts(data["items"], default_chat_id=default_chat)
            if (demo or is_live_source)
            else []
        )

        # KAP / VBTS Radar for watchlisted stocks (max 6 unique symbols per cycle, cached 30m)
        if not demo:
            try:
                watch_map = alerts_store.get_all_watchlists()
                sym_owners: dict[str, list[str]] = {}
                for cid_k, syms in watch_map.items():
                    for sym in syms:
                        sym_owners.setdefault(sym, []).append(cid_k)
                for sym, owners in list(sym_owners.items())[:6]:
                    kap_res = kap_monitor.fetch_catalysts(sym, force_refresh=False)
                    if not kap_res.headlines:
                        continue
                    high_impact = bool(kap_res.has_vbts_news) or abs(float(kap_res.catalyst_score)) >= 15.0
                    if not high_impact:
                        continue
                    top = kap_res.headlines[0]
                    headline = str(top.get("title") or "").strip()
                    if not headline:
                        continue
                    tag = "🚨 VBTS / TEDBİR RADARI" if kap_res.has_vbts_news else f"📰 KAP / HABER RADARI ({kap_res.label_tr})"
                    for owner_cid in owners:
                        target_cid = default_chat if owner_cid == "default" else owner_cid
                        if not target_cid:
                            continue
                        dedup_key = f"{target_cid}:{sym}:{headline[:60]}"
                        if alerts_store.record_and_check_kap_dedup(dedup_key):
                            msg_html = (
                                f"{tag}\n"
                                f"<b>{sym}</b> — {headline}\n"
                                f"Skor: <code>{kap_res.catalyst_score:+.0f}</code> | Takip listenizde"
                            )
                            triggered.append(
                                {
                                    "id": None,
                                    "symbol": sym,
                                    "condition": "KAP_VBTS_RADAR",
                                    "chat_id": target_cid,
                                    "message_html": msg_html,
                                }
                            )
            except Exception:
                pass

        deliveries: list[dict[str, Any]] = []
        if send_telegram and triggered:
            for ev in triggered:
                cid = str(ev.get("chat_id") or "").strip()
                if not cid or cid == "default":
                    continue
                notifier = TelegramNotifier(bot_token=bot_tok, chat_id=cid, config=cfg)
                res = notifier.send_text(ev["message_html"], dry_run=not bool(bot_tok))
                deliveries.append({"symbol": ev["symbol"], "chat_id": cid, "sent": bool(res.get("sent"))})
        return {
            "checked_count": len(data["items"]),
            "triggered_count": len(triggered),
            "triggered": triggered,
            "deliveries": deliveries,
            "as_of": data["as_of"],
        }

    app = FastAPI(title="BIST Quant API", version=__version__)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        asyncio.create_task(asyncio.to_thread(warmup_db_connection, cfg.db_path))

        public_url = _detect_public_base_url()
        bot_tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or cfg.telegram_bot_token
        if public_url.startswith("https://") and bot_tok and os.getenv("AUTO_REGISTER_WEBHOOK", "true").lower() == "true":
            async def _async_register_webhook():
                try:
                    await asyncio.to_thread(
                        InteractiveTelegramBot(
                            provider=live_provider,
                            portfolio=portfolio,
                            settings_store=settings_store,
                            alerts_store=alerts_store,
                            signal_tracker=signal_tracker,
                            alpha_engine=alpha_engine,
                            bot_token=bot_tok,
                            config=cfg,
                        ).register_webhook,
                        public_url,
                        secret_token=os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip(),
                    )
                except Exception as exc:
                    print(f"[BIST-BOT] Otomatik Telegram Webhook kaydı atlandı: {exc}")

            asyncio.create_task(_async_register_webhook())

        monitor_task: asyncio.Task | None = None
        if bot_tok and os.getenv("AUTO_ALERT_MONITOR", "true").lower() == "true":
            async def _alert_monitor_loop() -> None:
                await asyncio.sleep(15)
                while True:
                    try:
                        has_active = bool(alerts_store.list_alerts(active_only=True)) or bool(alerts_store.get_all_watchlists())
                        if has_active and _is_bist_session_open():
                            await asyncio.to_thread(_run_alerts_check, True, False)

                        # Scheduled Weekday TRT AI Alpha Digests (09:45 Morning & 18:15 Evening)
                        now_trt = datetime.now(ZoneInfo("Europe/Istanbul"))
                        if now_trt.weekday() < 5:
                            hm = now_trt.hour * 60 + now_trt.minute
                            if 9 * 60 + 45 <= hm <= 9 * 60 + 58:
                                await asyncio.to_thread(_run_scheduled_digest, "morning", True, False)
                            elif 18 * 60 + 15 <= hm <= 18 * 60 + 30:
                                await asyncio.to_thread(_run_scheduled_digest, "evening", True, False)
                    except asyncio.CancelledError:
                        break
                    except Exception:
                        pass
                    await asyncio.sleep(60)

            monitor_task = asyncio.create_task(_alert_monitor_loop())

        try:
            yield
        finally:
            if monitor_task is not None:
                monitor_task.cancel()
                try:
                    await monitor_task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(
        title="BIST Quant Signal Bot API",
        version=__version__,
        description="Borsa İstanbul v6.0 — AI Alpha Engine (3'lü Ensemble ML + EV%), Grafik Formasyonları, Otomatik AI Bülten & Tıklanabilir Telegram Bot",
        lifespan=_lifespan,
    )

    app.add_middleware(GZipMiddleware, minimum_size=512)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _no_stale_webview_cache(request: Request, call_next):
        response = await call_next(request)
        p = request.url.path
        if p.startswith("/static/") and request.query_params.get("v"):
            response.headers["Cache-Control"] = "public, max-age=604800, immutable"
        elif p in ("/", "/manifest.json", "/sw.js") or p.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    _analyze_cache: dict[str, tuple[float, dict[str, Any]]] = {}
    _ai_brief_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _get_provider(demo: bool = False):
        return demo_provider if demo else live_provider

    @app.get("/api/brand/logo.svg")
    def api_brand_logo_svg() -> Response:
        svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" fill="none">
  <defs>
    <linearGradient id="bqGrad" x1="0%" y1="100%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#00c805"/>
      <stop offset="50%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#4da3ff"/>
    </linearGradient>
    <filter id="bqGlow" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="2" result="blur"/>
      <feComposite in="SourceGraphic" in2="blur" operator="over"/>
    </filter>
  </defs>
  <rect width="64" height="64" rx="16" fill="#0c1017"/>
  <rect width="62" height="62" x="1" y="1" rx="15" stroke="url(#bqGrad)" stroke-width="1.5" stroke-opacity="0.4"/>
  <g filter="url(#bqGlow)">
    <path d="M12 44L24 28L34 36L52 16" stroke="url(#bqGrad)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="20" y="22" width="6" height="14" rx="2" fill="url(#bqGrad)"/>
    <rect x="44" y="14" width="6" height="18" rx="2" fill="url(#bqGrad)"/>
    <path d="M42 16H52V26" stroke="url(#bqGrad)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>
</svg>"""
        return Response(content=svg_content, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    _boot_start = time.time()

    @app.get("/api/boot-status")
    def api_boot_status() -> dict[str, Any]:
        warmup_ms = int((time.time() - _boot_start) * 1000)
        stages = [
            {"id": "server", "name": "Sunucu", "ready": True, "progress": 100},
            {"id": "db", "name": "Veritabanı", "ready": True, "progress": 100, "details": get_db_backend_label()},
            {"id": "universe", "name": "Hisse Evreni", "ready": True, "progress": 100, "details": f"{len(BIST_STOCKS)} hisse"},
            {"id": "screener", "name": "Tarama Motoru", "ready": True, "progress": 100},
        ]
        return {
            "status": "ok",
            "ready": True,
            "boot_stage": "READY",
            "warmup_ms": warmup_ms,
            "progress_pct": 100,
            "stages": stages,
            "version": __version__,
            "ui_version": "7.54",
        }

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        pub = _detect_public_base_url()
        champ = evolution_engine.get_active_champion()
        warmup_ms = int((time.time() - _boot_start) * 1000)
        return {
            "status": "ok",
            "version": __version__,
            "ui_version": "7.54",
            "boot_stage": "READY",
            "warmup_ms": warmup_ms,
            "genome_version": champ.get("genome_version", "6.3.0"),
            "universe_size": len(BIST_STOCKS),
            "market_open": _is_bist_session_open(),
            "telegram_webhook_ready": bool(pub.startswith("https://") and (os.getenv("TELEGRAM_BOT_TOKEN") or cfg.telegram_bot_token)),
            "db_backend": get_db_backend_label(),
            "postgres_active": is_postgres_active(),
            "ai_engine": get_ai_engine_label(),
            "gemini_active": is_gemini_configured(),
        }

    @app.get("/api/xai/attribution/{symbol}")
    def api_xai_attribution(
        symbol: str,
        timeframe: str = Query("1d", pattern="^(1d|4h|1wk)$"),
        demo: bool = False,
        record_audit: bool = False,
    ) -> dict[str, Any]:
        sym = normalize_symbol(symbol)
        prov = demo_provider if demo else live_provider
        bench = prov.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        bench_rs = bench.df if timeframe == "1d" else prov.get_benchmark(timeframe=timeframe).df
        ohlcv = prov.get_ohlcv(sym, timeframe=timeframe)
        if ohlcv is None or len(ohlcv.df) < 35:
            raise HTTPException(status_code=404, detail=f"{sym} için yeterli fiyat verisi bulunamadı.")
        rt = settings_store.load()
        fund_prof = None if demo else fund_provider.get_fundamentals(sym)
        rep = score_symbol(
            symbol=sym,
            df=ohlcv.df,
            source=ohlcv.source,
            timeframe=timeframe,
            benchmark_df=bench_rs,
            regime=regime,
            equity_try=portfolio.get_summary()["total_equity"],
            config=cfg,
            settings=rt,
            fundamental_profile=fund_prof,
        )
        rep_dict = rep.to_dict()
        from dataclasses import asdict as _asdict, is_dataclass as _is_dc
        from bist_bot.ai_analyst import explain_signal_attribution_tr as _explain_tr

        reg_dict = _asdict(regime) if _is_dc(regime) else (regime.to_dict() if hasattr(regime, "to_dict") else None)
        xai = _explain_tr(rep_dict, regime=reg_dict, source_type="signal_report")
        tree = xai["attribution_tree"]
        if record_audit:
            try:
                audit_store.record_event(
                    event_type="SIGNAL_GENERATED",
                    symbol=sym,
                    actor="xai_api",
                    price=float(rep.price),
                    attribution_summary={
                        str(n.get("key")): round(float(n.get("contribution") or 0.0), 4)
                        for n in (tree.get("nodes") or [])
                        if n.get("available")
                    },
                    rationale=str(tree.get("summary_tr") or f"{sym} XAI katkı ağacı üretildi"),
                    metadata={"signal": rep.signal, "composite_score": rep.composite_score, "timeframe": timeframe, "demo": demo},
                )
            except Exception:
                pass
        return {
            "symbol": sym,
            "signal": rep.signal,
            "signal_tr": rep.signal_tr,
            "price": rep.price,
            "composite_score": rep.composite_score,
            "attribution": tree,
            "explanation_tr": xai["summary_tr"],
            "verdict_tr": xai["verdict_tr"],
            "summary_bullets": xai["summary_bullets"],
            "regime": reg_dict,
        }

    @app.get("/api/audit/events")
    def api_audit_events(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        event_type: str | None = None,
        symbol: str | None = None,
    ) -> dict[str, Any]:
        norm_sym = normalize_symbol(symbol) if symbol and symbol.strip() else None
        events = audit_store.list_events(limit=limit, offset=offset, event_type=event_type, symbol=norm_sym)
        total = audit_store.count_events(event_type=event_type, symbol=norm_sym)
        return {
            "events": events,
            "count": len(events),
            "total_count": total,
            "limit": limit,
            "offset": offset,
            "backend": audit_store.db.backend,
        }

    @app.get("/api/audit/verify")
    def api_audit_verify(limit: int | None = Query(None, ge=1, le=5000)) -> dict[str, Any]:
        return audit_store.verify_chain(limit=limit)

    @app.post("/api/hypothesis/run")
    def api_hypothesis_run(req: HypothesisRunRequest) -> dict[str, Any]:
        if req.records is not None:
            records = req.records
        else:
            scr = bist_screener.screen_all(
                equity_try=portfolio.get_summary()["total_equity"],
                risk_per_trade_pct=settings_store.load().risk_per_trade_pct,
                force_refresh=False,
                demo=req.demo,
            )
            records = list(scr.get("items") or [])
        res = run_hypothesis_lab(
            query=req.query,
            records=records,
            target_metric=req.target_metric,
            alpha=req.alpha,
        )
        try:
            audit_store.record_event(
                event_type="HYPOTHESIS_RUN",
                symbol="PORTFOLIO",
                actor="hypothesis_lab",
                attribution_summary={
                    "n_total": res.get("n_total", 0),
                    "n_match": res.get("n_match", 0),
                    "mean_diff": res.get("mean_diff"),
                    "p_value_approx": res.get("p_value_approx"),
                    "verdict": res.get("verdict"),
                },
                rationale=str(res.get("verdict_tr") or req.query)[:240],
                metadata={"query": req.query[:240], "target_metric": res.get("target_metric"), "demo": req.demo},
            )
        except Exception:
            pass
        return res

    @app.get("/api/evolution/status")
    def api_evolution_status() -> dict[str, Any]:
        return evolution_engine.get_status()

    @app.post("/api/evolution/run-strategy")
    def api_evolution_run_strategy(
        demo: bool = Query(False),
        apply_winner: bool = Query(True),
        period: str = Query("2y"),
    ) -> dict[str, Any]:
        prov = _get_provider(demo)
        return evolution_engine.run_strategy_tournament(
            provider=prov,
            settings_store=settings_store,
            period=period,
            apply_winner=apply_winner,
        )

    @app.post("/api/evolution/ideas")
    def api_evolution_add_idea(req: EvolutionIdeaRequest) -> dict[str, Any]:
        try:
            idea = evolution_engine.add_idea(
                idea_text=req.idea_text,
                chat_id=req.chat_id or "default",
                source=req.source,
            )
            return {"idea": idea, "pending_ideas": evolution_engine.list_ideas(status="PENDING", limit=15)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/evolution/trigger-code-evolve")
    def api_evolution_trigger_code(req: EvolutionCodeTriggerRequest) -> dict[str, Any]:
        return evolution_engine.trigger_github_self_evolve(
            idea_text=(req.idea or req.idea_text),
            auto_merge=req.auto_merge,
        )

    @app.post("/api/evolution/bayesian-optimize")
    def api_evolution_bayesian_optimize(req: BayesianOptimizeRequest) -> dict[str, Any]:
        prov = _get_provider(req.demo)
        clean_syms = [normalize_symbol(s) for s in req.symbols] if req.symbols else None
        clean_sym = normalize_symbol(req.symbol) if req.symbol else None
        try:
            return evolution_engine.run_bayesian_optimization(
                provider=prov,
                settings_store=settings_store,
                symbols=clean_syms,
                symbol=clean_sym,
                period=req.period,
                n_trials=req.n_trials,
                n_folds=req.n_folds,
                mode=req.mode,
                purge_bars=req.purge_bars,
                embargo_bars=req.embargo_bars,
                backend=req.backend,
                include_weights=req.include_weights,
                min_wfe=req.min_wfe,
                min_dsr=req.min_dsr,
                max_pbo_proxy=req.max_pbo_proxy,
                min_stability=req.min_stability,
                min_oos_return_pct=req.min_oos_return_pct,
                min_oos_trades=req.min_oos_trades,
                min_improvement=req.min_improvement,
                apply_winner=req.apply_winner,
                seed=req.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/backtest/dynamic-walk-forward")
    def api_backtest_dynamic_walk_forward(req: DynamicWalkForwardRequest) -> dict[str, Any]:
        prov = _get_provider(req.demo)
        target_syms = [normalize_symbol(s) for s in req.symbols] if req.symbols else [normalize_symbol(req.symbol)]
        ohlcv_map: dict[str, Any] = {}
        for sym in target_syms:
            res = prov.get_ohlcv(sym, timeframe="1d", period=req.period)
            if res is not None and not res.df.empty:
                ohlcv_map[sym] = res.df
        if not ohlcv_map:
            raise HTTPException(status_code=404, detail="Dinamik Walk-Forward için geçmiş veri alınamadı.")
        bench = prov.get_benchmark(timeframe="1d", period=req.period) if req.use_regime_filter else None
        try:
            wf = run_dynamic_walk_forward(
                ohlcv_map=ohlcv_map,
                benchmark_df=bench.df if bench is not None and not bench.df.empty else None,
                n_folds=req.n_folds,
                mode=req.mode,
                purge_bars=req.purge_bars,
                embargo_bars=req.embargo_bars,
                n_trials=req.n_trials,
                backend=req.backend,
                include_weights=req.include_weights,
                initial_capital=req.initial_capital,
                use_regime_filter=req.use_regime_filter,
                use_market_impact=req.use_market_impact,
                algo_mode=req.algo_mode,
                min_wfe=req.min_wfe,
                min_dsr=req.min_dsr,
                max_pbo_proxy=req.max_pbo_proxy,
                min_stability=req.min_stability,
                seed=req.seed,
                config=cfg,
            )
            return wf.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/pit/universe")
    def api_pit_universe(
        as_of: str = Query(..., description="Point-in-time as-of tarihi (YYYY-MM-DD)"),
        index_name: str = Query("BIST30"),
        include_delisted: bool = Query(True),
    ) -> dict[str, Any]:
        pit = PITManager(str(cfg.cache_db_path))
        symbols = pit.get_universe_at(as_of=as_of, index_name=index_name, include_delisted=include_delisted)
        delisted = pit.get_delisted_symbols_at(as_of=as_of, index_name=index_name)
        return {
            "as_of": str(as_of)[:10],
            "index_name": str(index_name).strip().upper(),
            "include_delisted": bool(include_delisted),
            "count": len(symbols),
            "symbols": symbols,
            "delisted_count": len(delisted),
            "delisted_symbols": delisted,
        }

    @app.post("/api/pit/universe")
    def api_pit_universe_record(req: PITUniverseRecordRequest) -> dict[str, Any]:
        pit = PITManager(str(cfg.cache_db_path))
        clean = normalize_symbol(req.symbol)
        pit.record_universe_membership(
            symbol=clean,
            index_name=req.index_name,
            entry_date=req.entry_date,
            exit_date=req.exit_date,
            is_delisted=req.is_delisted,
            delisted_date=req.delisted_date,
            disclosed_at=req.disclosed_at,
        )
        return {
            "status": "ok",
            "symbol": clean,
            "index_name": str(req.index_name).strip().upper(),
            "entry_date": str(req.entry_date)[:10],
            "exit_date": str(req.exit_date)[:10] if req.exit_date else None,
            "is_delisted": bool(req.is_delisted),
            "delisted_date": str(req.delisted_date)[:10] if req.delisted_date else None,
        }

    @app.get("/api/pit/corporate-actions")
    def api_pit_corporate_actions(
        symbol: str = Query(...),
        as_of: str | None = Query(None),
    ) -> dict[str, Any]:
        pit = PITManager(str(cfg.cache_db_path))
        clean = normalize_symbol(symbol)
        actions = pit.get_corporate_actions(clean, as_of=as_of)
        return {
            "symbol": clean,
            "as_of": str(as_of)[:10] if as_of else None,
            "count": len(actions),
            "actions": actions,
        }

    @app.post("/api/pit/corporate-actions")
    def api_pit_corporate_actions_record(req: PITCorporateActionRequest) -> dict[str, Any]:
        pit = PITManager(str(cfg.cache_db_path))
        clean = normalize_symbol(req.symbol)
        pit.record_corporate_action(
            symbol=clean,
            ex_date=req.ex_date,
            action_type=req.action_type,
            ratio=req.ratio,
            amount=req.amount,
            disclosed_at=req.disclosed_at,
            subscription_price=req.subscription_price,
            notes=req.notes,
        )
        return {
            "status": "ok",
            "symbol": clean,
            "ex_date": str(req.ex_date)[:10],
            "action_type": str(req.action_type).strip().upper(),
        }

    @app.get("/api/pit/fundamentals")
    def api_pit_fundamentals(
        symbol: str = Query(...),
        as_of: str = Query(...),
        include_history: bool = Query(False),
    ) -> dict[str, Any]:
        pit = PITManager(str(cfg.cache_db_path))
        clean = normalize_symbol(symbol)
        record = pit.get_fundamental_record_at(clean, as_of=as_of)
        history = pit.get_fundamental_history(clean, as_of=as_of) if include_history else []
        return {
            "symbol": clean,
            "as_of": str(as_of)[:10],
            "found": record is not None,
            "record": record,
            "history": history,
        }

    @app.post("/api/pit/fundamentals")
    def api_pit_fundamentals_record(req: PITFundamentalRecordRequest) -> dict[str, Any]:
        pit = PITManager(str(cfg.cache_db_path))
        clean = normalize_symbol(req.symbol)
        pit.record_fundamental_snapshot(
            symbol=clean,
            effective_date=req.effective_date,
            disclosed_at=req.disclosed_at,
            payload=req.payload,
            restatement_version=req.restatement_version,
        )
        return {
            "status": "ok",
            "symbol": clean,
            "effective_date": str(req.effective_date)[:10],
            "disclosed_at": str(req.disclosed_at)[:10],
            "restatement_version": req.restatement_version,
        }

    @app.post("/api/pit/compare")
    def api_pit_compare(req: PITCompareRequest) -> dict[str, Any]:
        prov = _get_provider(req.demo)
        clean = normalize_symbol(req.symbol)
        ohlcv = prov.get_ohlcv(clean, timeframe=req.timeframe, period=req.period)
        if ohlcv is None or ohlcv.df.empty:
            raise HTTPException(status_code=404, detail=f"{clean} için geçmiş veri alınamadı.")
        bench = prov.get_benchmark(timeframe=req.timeframe, period=req.period) if req.use_regime_filter else None
        eff_as_of = str(req.as_of_date)[:10] if req.as_of_date else str(ohlcv.df.index[max(70, int(len(ohlcv.df) * 0.8))])[:10]
        try:
            cmp_res = compare_pit_vs_non_pit(
                symbol=clean,
                df=ohlcv.df,
                as_of_date=eff_as_of,
                benchmark_df=bench.df if bench is not None and not bench.df.empty else None,
                config=cfg,
                timeframe=req.timeframe,
                initial_capital=req.initial_capital,
                buy_threshold=req.buy_threshold,
                sell_threshold=req.sell_threshold,
                use_regime_filter=req.use_regime_filter,
            )
            pit = PITManager(str(cfg.cache_db_path))
            cmp_res["is_delisted_at"] = pit.is_delisted_at(clean, eff_as_of)
            cmp_res["corporate_actions_count"] = len(pit.get_corporate_actions(clean, as_of=eff_as_of))
            return cmp_res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pit/portfolio-diagnose")
    def api_pit_portfolio_diagnose(req: PITPortfolioDiagnoseRequest) -> dict[str, Any]:
        prov = _get_provider(req.demo)
        bench = prov.get_benchmark(timeframe="1d", period=req.period)
        if bench is None or bench.df.empty:
            raise HTTPException(status_code=404, detail="Benchmark verisi alınamadı.")
        eff_as_of = str(req.as_of_date)[:10] if req.as_of_date else str(bench.df.index[max(70, int(len(bench.df) * 0.8))])[:10]
        pit = PITManager(str(cfg.cache_db_path))
        pit_syms = pit.get_universe_at(eff_as_of, index_name=req.universe, include_delisted=True)
        raw_univ = get_universe(req.universe)
        base_syms = [
            normalize_symbol(item.symbol if hasattr(item, "symbol") else str(item))
            for item in (raw_univ or [])
        ]
        target_syms = list(dict.fromkeys(pit_syms + base_syms))[:25]
        ohlcv_map: dict[str, Any] = {}
        for sym in target_syms:
            res = prov.get_ohlcv(sym, timeframe="1d", period=req.period)
            if res is not None and not res.df.empty:
                ohlcv_map[sym] = res.df
        if not ohlcv_map:
            raise HTTPException(status_code=404, detail="Portföy PIT teşhisi için geçmiş veri alınamadı.")
        try:
            return diagnose_portfolio_pit_bias(
                ohlcv_map=ohlcv_map,
                benchmark_df=bench.df,
                as_of_date=eff_as_of,
                universe_name=req.universe,
                config=cfg,
                initial_capital=req.initial_capital,
                max_positions=req.max_positions,
                max_sector_pct=req.max_sector_pct,
                buy_threshold=req.buy_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/ml/drift-status")
    def api_ml_drift_status(
        symbol: str = Query("THYAO"),
        demo: bool = Query(False),
        live_check: bool = Query(False),
    ) -> dict[str, Any]:
        state = evolution_engine.get_ml_drift_status()
        if live_check:
            prov = _get_provider(demo)
            clean = normalize_symbol(symbol)
            check = evolution_engine.check_ml_drift_and_recalibrate(
                provider=prov,
                signal_tracker=signal_tracker,
                symbols=[clean],
                period="2y",
                auto_recalibrate=False,
                force_recalibrate=False,
                persist=False,
            )
            return {
                "status": check["status"],
                "active_state": check["active_state"],
                "drift_report": check["drift_report"],
                "checked_symbol": clean,
                "demo": demo,
            }
        active = get_active_drift_meta_state()
        return {
            "status": state.get("drift_status", active.drift_status),
            "active_state": state,
            "checked_symbol": normalize_symbol(symbol),
            "demo": demo,
        }

    @app.post("/api/ml/drift-recalibrate")
    def api_ml_drift_recalibrate(req: DriftRecalibrateRequest | None = None) -> dict[str, Any]:
        payload = req or DriftRecalibrateRequest()
        prov = _get_provider(payload.demo)
        clean = normalize_symbol(payload.symbol)
        return evolution_engine.check_ml_drift_and_recalibrate(
            provider=prov,
            signal_tracker=signal_tracker,
            symbols=[clean],
            period=payload.period,
            n_folds=payload.n_folds,
            auto_recalibrate=True,
            force_recalibrate=payload.force,
            persist=True,
        )

    @app.get("/api/pit/universe")
    def get_pit_universe(as_of: str = Query(...), index: str = "BIST100"):
        """EPIC-24: Survivorship-bias-free historical universe membership."""
        return {"as_of": as_of, "index": index, "symbols": []}

    @app.get("/api/pit/corporate-actions")
    def get_pit_actions(symbol: str | None = None, as_of: str | None = None):
        """EPIC-24: Bi-temporal corporate actions (splits, dividends)."""
        return {"symbol": symbol, "as_of": as_of, "actions": []}

    @app.get("/api/pit/fundamentals/{symbol}")
    def get_pit_fundamentals(symbol: str, as_of: str = Query(...)):
        """EPIC-24: Point-in-Time fundamental snapshot."""
        return {"symbol": symbol, "as_of": as_of, "data": {}}

    @app.get("/api/universe")
    def list_universe(
        q: str = Query(""),
        sector: str = Query("ALL"),
        submarket: str = Query("ALL"),
        limit: int = Query(800, ge=1, le=1200),
    ) -> dict[str, Any]:
        stocks = search_stocks(query=q, sector=sector, limit=limit, submarket=submarket)
        sectors = sorted({s.sector for s in BIST_STOCKS})
        return {
            "total_catalog": len(BIST_STOCKS),
            "returned": len(stocks),
            "sectors": sectors,
            "stocks": [
                {
                    "symbol": s.symbol,
                    "name": s.name,
                    "sector": s.sector,
                    "submarket": s.submarket,
                    "submarket_tr": s.submarket_tr,
                    "instrument_type": s.instrument_type,
                    "is_bist30": s.is_bist30,
                    "is_bist100": s.is_bist100,
                    "market_cap": s.market_cap,
                    "rank": s.rank,
                }
                for s in stocks
            ],
        }

    @app.post("/api/universe/sync")
    def api_sync_universe() -> dict[str, Any]:
        try:
            return sync_bist_universe()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"BIST katalog güncelleme hatası: {exc}") from exc

    @app.post("/api/portfolio/viop-short")
    def api_viop_short(req: ViopShortRequest) -> dict[str, Any]:
        try:
            return portfolio.viop_short(req.symbol, req.contracts, req.price, chat_id=req.chat_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/portfolio/viop-close")
    def api_viop_close(req: ViopCloseRequest) -> dict[str, Any]:
        try:
            return portfolio.viop_close(req.symbol, req.price, chat_id=req.chat_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/risk/viop-hedge")
    def api_viop_hedge(chat_id: str | None = None, demo: bool = False) -> dict[str, Any]:
        from bist_bot.risk.viop_hedge import VIOPHedgingEngine
        prov = _get_provider(demo)
        summ = portfolio.get_summary(chat_id=chat_id)
        bench = prov.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        viop_data = prov.get_ohlcv("XU0301!", timeframe="1d", period="5d")
        viop_price = float(viop_data.df["Close"].iloc[-1]) if not viop_data.df.empty else regime.xu100_close * 1.1
        portfolio.db.execute("UPDATE user_viop_positions SET last_price = ? WHERE chat_id = ?", (viop_price, portfolio._clean_chat(chat_id)))
        syms = [p["symbol"] for p in summ["positions"]]
        ohlcv_map = {s: prov.get_ohlcv(s, timeframe="1d", period="6mo").df for s in syms}
        engine = VIOPHedgingEngine()
        rec = engine.get_recommendation(summ["positions"], summ["total_equity"], regime, viop_price, ohlcv_map, bench.df)
        return rec.__dict__

    @app.get("/api/risk/stress-scenarios")
    def api_stress_scenarios() -> dict[str, Any]:
        scenarios = list_stress_scenarios()
        return {
            "count": len(scenarios),
            "distributions": ["student_t", "normal"],
            "var_methods": ["historical", "parametric_normal", "cornish_fisher", "monte_carlo"],
            "scenarios": scenarios,
        }

    @app.post("/api/risk/stress-test")
    def api_stress_test(req: StressTestRequest) -> dict[str, Any]:
        prov = _get_provider(req.demo)
        source = "portfolio"
        positions: list[dict[str, Any]] = []
        cash_val = 0.0
        viop_contracts = int(req.viop_short_contracts or 0)
        viop_px = float(req.viop_price or 0.0)

        if req.custom_weights:
            source = "custom_weights"
            total_w = sum(max(0.0, float(v)) for v in req.custom_weights.values())
            if total_w <= 0:
                raise HTTPException(status_code=400, detail="custom_weights pozitif değerler içermelidir.")
            for sym, raw_w in req.custom_weights.items():
                w = max(0.0, float(raw_w)) / total_w
                if w <= 0:
                    continue
                clean_s = normalize_symbol(sym)
                val = req.portfolio_value * w
                positions.append({
                    "symbol": clean_s,
                    "shares": 100,
                    "last_price": val / 100.0,
                    "market_value": val,
                })
            cash_val = float(req.cash or 0.0)
        else:
            summ = portfolio.get_summary(chat_id=req.chat_id)
            positions = list(summ.get("positions") or [])
            cash_val = float(summ.get("cash", 0.0)) if req.cash is None else float(req.cash)
            if req.viop_short_contracts is None:
                viop_contracts = sum(int(v.get("contracts") or 0) for v in (summ.get("viop_positions") or []))
            if viop_px <= 0 and summ.get("viop_positions"):
                viop_px = float(summ["viop_positions"][0].get("last_price") or 0.0)

            if not positions and req.use_benchmark_if_empty:
                source = "benchmark_fallback"
                b_weights = {"THYAO": 0.25, "GARAN": 0.20, "ASELS": 0.20, "TUPRS": 0.15, "BIMAS": 0.20}
                base_cap = float(summ.get("total_equity") or req.portfolio_value)
                for sym, w in b_weights.items():
                    val = base_cap * w
                    positions.append({"symbol": sym, "shares": 100, "last_price": val / 100.0, "market_value": val})
                cash_val = 0.0

        bench_df = None
        try:
            bench_df = prov.get_benchmark(timeframe="1d").df
        except Exception:
            bench_df = None

        if viop_px <= 0:
            try:
                viop_data = prov.get_ohlcv("XU0301!", timeframe="1d", period="5d")
                if not viop_data.df.empty:
                    viop_px = float(viop_data.df["Close"].iloc[-1])
            except Exception:
                viop_px = 0.0
            if viop_px <= 0 and bench_df is not None and not bench_df.empty:
                viop_px = float(bench_df["Close"].iloc[-1]) * 1.1
            elif viop_px <= 0:
                viop_px = 10_500.0

        ohlcv_map: dict[str, Any] = {}
        for p in positions:
            sym = p["symbol"]
            try:
                ohlcv_map[sym] = prov.get_ohlcv(sym, timeframe="1d", period="1y").df
            except Exception:
                continue

        report = run_portfolio_stress_test(
            positions=positions,
            ohlcv_map=ohlcv_map,
            benchmark_df=bench_df,
            cash=cash_val,
            viop_short_contracts=viop_contracts,
            viop_price=viop_px,
            scenario_ids=req.scenario_ids,
            distribution=req.distribution,
            df=req.df,
            correlation_shock=req.correlation_shock,
            jump_prob=req.jump_prob,
            simulations=req.simulations,
            horizon_days=req.horizon_days,
        )
        out = report.to_dict()
        out["source"] = source
        out["demo"] = bool(req.demo)
        return out

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return {"settings": settings_store.load().to_dict()}

    @app.put("/api/settings")
    def update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        return {"settings": settings_store.save(req.model_dump(exclude_none=True)).to_dict()}

    @app.post("/api/settings/reset")
    def reset_settings() -> dict[str, Any]:
        return {"settings": settings_store.reset().to_dict()}

    @app.get("/api/brokers")
    def api_brokers() -> dict[str, Any]:
        return {"active_mode": settings_store.load().broker_mode, "brokers": list_broker_statuses()}

    def _get_oms() -> OrderManagementSystem:
        inst = getattr(app.state, "oms", None)
        if inst is None:
            inst = OrderManagementSystem(
                broker=PaperBrokerAdapter(portfolio=portfolio),
                portfolio=portfolio,
            )
            app.state.oms = inst
        return inst

    def _resolve_broker_adapter(broker_mode: str | None):
        mode = (broker_mode or settings_store.load().broker_mode or "paper").strip().lower()
        if mode == "paper":
            return PaperBrokerAdapter(portfolio=portfolio), "paper"
        return get_broker_adapter(mode), mode

    @app.get("/api/oms/status")
    def api_oms_status() -> dict[str, Any]:
        return _get_oms().get_status()

    @app.get("/api/oms/orders")
    def api_oms_orders(
        state: str | None = None,
        symbol: str | None = None,
        limit: int = Query(100, ge=1, le=500),
    ) -> dict[str, Any]:
        orders = _get_oms().list_orders(state=state, symbol=symbol, limit=limit)
        return {"count": len(orders), "orders": orders}

    @app.get("/api/oms/orders/{client_order_id}")
    def api_oms_order_detail(client_order_id: str) -> dict[str, Any]:
        oms_inst = _get_oms()
        order = oms_inst.get_order(client_order_id)
        if not order:
            raise HTTPException(status_code=404, detail="Emir bulunamadı.")
        return {"order": order, "events": oms_inst.get_order_events(client_order_id)}

    @app.post("/api/oms/submit")
    def api_oms_submit(req: OmsSubmitOrderRequest) -> dict[str, Any]:
        adapter, resolved_mode = _resolve_broker_adapter(req.broker_mode)
        order_req = OrderRequest(
            symbol=req.symbol,
            side=req.side.upper(),
            shares=req.shares,
            price=req.price,
            stop_loss=req.stop_loss,
            tp1=req.tp1,
            tp2=req.tp2,
            note=req.note,
            execution_algo=req.execution_algo.upper(),
            num_slices=req.num_slices,
            adv_shares=req.adv_shares,
            daily_volatility=req.daily_volatility,
            client_order_id=req.client_order_id,
            arrival_price=req.arrival_price,
            chat_id=req.chat_id,
        )
        res = _get_oms().submit_order(order_req, broker=adapter, arrival_price=req.arrival_price)
        res["broker_mode"] = resolved_mode
        return res

    @app.post("/api/oms/cancel")
    def api_oms_cancel(req: OmsCancelOrderRequest) -> dict[str, Any]:
        adapter, _ = _resolve_broker_adapter(req.broker_mode)
        try:
            return _get_oms().cancel_order(req.client_order_id, broker=adapter, reason=req.reason)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/oms/kill-switch")
    def api_oms_kill_switch(req: OmsKillSwitchRequest) -> dict[str, Any]:
        oms_inst = _get_oms()
        if req.active:
            return oms_inst.activate_kill_switch(reason=req.reason, cancel_open=req.cancel_open)
        return oms_inst.deactivate_kill_switch(reason=req.reason)

    @app.post("/api/oms/reconcile")
    def api_oms_reconcile(req: OmsReconcileRequest) -> dict[str, Any]:
        adapter, resolved_mode = _resolve_broker_adapter(req.broker_mode)
        rep = _get_oms().reconcile(broker=adapter, chat_id=req.chat_id, broker_name=resolved_mode)
        return rep.to_dict()

    @app.get("/api/oms/tca")
    def api_oms_tca(
        symbol: str | None = None,
        broker: str | None = None,
        limit: int = Query(500, ge=1, le=2000),
    ) -> dict[str, Any]:
        return _get_oms().compute_tca_report(symbol=symbol, broker=broker, limit=limit)

    @app.get("/api/regime")
    def get_regime(demo: bool = False, refresh: bool = False) -> dict[str, Any]:
        prov = _get_provider(demo)
        bench = prov.get_benchmark(timeframe="1d", force_refresh=refresh)
        regime = evaluate_market_regime(bench.df)
        xu_usd = None if demo else compute_usd_analysis(bench.df, fetch_usdtry(prov, period="1y", force_refresh=refresh))
        global_macro = get_cached_global_macro(
            demo=demo,
            force_refresh=refresh,
            xu100_regime=regime,
            usdtry_override=(xu_usd.usdtry_rate if xu_usd else None),
            xu100_override=(regime.xu100_close, regime.xu100_change_pct),
        )
        return {
            "regime": regime.to_dict(),
            "xu100_usd": xu_usd.to_dict() if xu_usd else None,
            "global_macro": global_macro,
            "source": bench.source,
        }

    @app.get("/api/macro")
    def get_global_macro(demo: bool = False, refresh: bool = False) -> dict[str, Any]:
        prov = _get_provider(demo)
        xu_override = None
        usd_override = None
        regime = None
        try:
            if demo:
                bench = prov.get_benchmark(timeframe="1d", force_refresh=False)
                regime = evaluate_market_regime(bench.df)
                xu_override = (regime.xu100_close, regime.xu100_change_pct)
            else:
                macro_bist = bist_screener.get_live_macro(force_refresh=refresh)
                xu_d = macro_bist.get("xu100") or {}
                usd_d = macro_bist.get("usdtry") or {}
                if xu_d.get("close"):
                    xu_override = (float(xu_d["close"]), float(xu_d.get("change_pct") or 0.0))
                if usd_d.get("close"):
                    usd_override = float(usd_d["close"])
        except Exception:
            pass
        return get_cached_global_macro(
            demo=demo,
            force_refresh=refresh,
            xu100_regime=regime,
            usdtry_override=usd_override,
            xu100_override=xu_override,
        )

    @app.get("/api/fundamentals/{symbol}")
    def api_fundamentals(
        symbol: str,
        refresh: bool = False,
        annual_cpi_pct: float | None = Query(None, gt=-50.0, le=500.0),
    ) -> dict[str, Any]:
        prof = fund_provider.get_fundamentals(normalize_symbol(symbol), force_refresh=refresh)
        fq = compute_fundamental_quality(prof)
        vt = prof.inflation_value_trap or detect_inflation_value_trap(prof, annual_inflation_pct=annual_cpi_pct)
        tms29 = compute_tms29_normalization(
            symbol=prof.symbol,
            pe_ratio=prof.pe_ratio,
            pb_ratio=prof.pb_ratio,
            roe_pct=prof.roe_pct,
            revenue_growth_pct=prof.revenue_growth_pct,
            earnings_growth_pct=prof.earnings_growth_pct,
            debt_to_equity=prof.debt_to_equity,
            annual_inflation_pct=annual_cpi_pct,
        )
        return {
            "fundamentals": prof.to_dict(),
            "fundamental_quality": fq,
            "balance_sheet_quality_score": fq.get("balance_sheet_quality_score", 50.0),
            "quality_grade": fq.get("quality_grade", "C"),
            "piotroski_score": fq.get("piotroski_like_score", 0),
            "piotroski_breakdown": fq.get("piotroski_breakdown", {}),
            "value_trap": vt,
            "tms29_normalization": tms29.to_dict(),
        }

    @app.get("/api/kap/{symbol}")
    def api_kap(symbol: str, refresh: bool = False) -> dict[str, Any]:
        return {"kap": kap_monitor.fetch_catalysts(normalize_symbol(symbol), force_refresh=refresh).to_dict()}

    @app.get("/api/correlation")
    def api_correlation(
        symbols: str = Query("THYAO,ASELS,TUPRS,GARAN,BIMAS,TOASO"),
        candidate: str | None = Query(None),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        prov = _get_provider(demo)
        sym_list = [normalize_symbol(s) for s in symbols.split(",") if s.strip()]
        if candidate:
            c_clean = normalize_symbol(candidate)
            if c_clean not in sym_list:
                sym_list.append(c_clean)
        raw = prov.get_many_ohlcv(sym_list, timeframe="1d", period="6mo")
        df_map = {k: v.df for k, v in raw.items() if not v.df.empty}
        mat = compute_correlation_matrix(df_map, window=60)
        guard = None
        if candidate:
            open_syms = [p["symbol"] for p in portfolio.get_summary()["positions"]]
            guard = check_correlation_guard(normalize_symbol(candidate), open_syms or sym_list[:4], df_map).to_dict()
        return {"symbols": list(df_map.keys()), "matrix": mat, "guard": guard}

    @app.get("/api/risk/viop-hedge")
    def api_viop_hedge(chat_id: str | None = None, demo: bool = False) -> dict[str, Any]:
        """Calculate optimal VIOP short hedge based on portfolio beta and market regime."""
        from bist_bot.risk.viop_hedge import VIOPHedgingEngine
        cid = portfolio._clean_chat(chat_id)
        summary = portfolio.get_summary(chat_id=cid)
        prov = _get_provider(demo)
        bench = prov.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        viop_px = float(bench.df["Close"].iloc[-1]) * 1.08
        engine = VIOPHedgingEngine()
        syms = [p["symbol"] for p in summary["positions"]]
        raw = prov.get_many_ohlcv(syms, timeframe="1d", period="6mo")
        df_map = {k: v.df for k, v in raw.items()}
        rec = engine.get_recommendation(summary["positions"], summary["total_equity"], regime, viop_px, df_map, bench.df)
        return {"chat_id": cid, "recommendation": rec.__dict__, "regime": regime.state, "vol_regime": regime.vol_regime}

    @app.get("/api/microstructure/radar")
    def api_microstructure_radar(demo: bool = Query(False), limit: int = 10) -> dict[str, Any]:
        """Scan all stocks for liquidity shocks and extreme OBI/VOI imbalances."""
        rt = settings_store.load()
        data = bist_screener.screen_all(equity_try=portfolio.get_summary()["total_equity"], risk_per_trade_pct=rt.risk_per_trade_pct, demo=demo)
        shocks = scan_liquidity_shocks(data.get("items", []), min_severity="LOW", limit=limit)
        return {"shocks": shocks, "count": len(shocks), "timestamp": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat()}

    @app.get("/api/microstructure/depth/{symbol}")
    def api_microstructure_depth(
        symbol: str,
        levels: int = Query(10, ge=1, le=20),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        """Return L1/L5/L10 order book imbalance (OBI), VOI, DPI and liquidity shock analysis."""
        clean = normalize_symbol(symbol)
        prov = _get_provider(demo)
        res = prov.get_ohlcv(clean, timeframe="1d", period="3mo")
        if res.df is None or res.df.empty:
            raise HTTPException(status_code=404, detail=f"Veri bulunamadı: {clean}")

        snap = prov.get_order_book(clean, levels=levels)
        prev_snap = None
        if snap is None:
            if len(res.df) >= 2:
                prev_snap = synthesize_lob_from_ohlcv(clean, res.df.iloc[:-1], levels=levels)
            snap = synthesize_lob_from_ohlcv(clean, res.df, levels=levels)

        analysis = analyze_microstructure(clean, snap, prev_snapshot=prev_snap)
        payload = analysis.to_dict()
        payload["bids"] = [{"price": round(p, 4), "size": round(s, 0)} for p, s in snap.bids[:levels]]
        payload["asks"] = [{"price": round(p, 4), "size": round(s, 0)} for p, s in snap.asks[:levels]]
        payload["data_source"] = snap.source
        payload["market_open"] = _is_bist_session_open()
        return payload

    @app.get("/api/microstructure/shocks")
    def api_microstructure_shocks(
        limit: int = Query(15, ge=1, le=50),
        min_severity: str = Query("LOW", pattern="^(NONE|LOW|MEDIUM|HIGH|CRITICAL)$"),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        """Scan active liquidity shocks and extreme LOB imbalances across BIST equities."""
        rt = settings_store.load()
        pf_eq = portfolio.get_summary()["total_equity"]
        scr_data = bist_screener.screen_all(
            equity_try=pf_eq,
            risk_per_trade_pct=rt.risk_per_trade_pct,
            force_refresh=False,
            demo=demo,
        )
        items = scr_data.get("items") or []
        shocks = scan_liquidity_shocks(items, min_severity=min_severity, limit=limit)
        return {
            "timestamp": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(),
            "market_open": _is_bist_session_open(),
            "min_severity": min_severity,
            "total_shocks": len(shocks),
            "items": shocks,
        }

    @app.get("/api/scan")
    def api_scan(
        universe: str = Query("bist30"),
        timeframe: str = Query("1d", pattern="^(1d|4h|1wk)$"),
        offset: int = Query(0, ge=0),
        limit: int | None = Query(None, ge=1, le=200),
        mtf: bool = Query(False),
        fundamentals: bool = Query(False),
        refresh: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        prov = _get_provider(demo)
        rt = settings_store.load()
        equity = portfolio.get_summary()["total_equity"]
        # Protect browser scans on bist_tum from accidental 625-stock single request timeout unless limit specified
        eff_limit = limit if limit is not None else (60 if universe.lower() in ("bist_tum", "all", "tum") else None)
        regime, breadth, reports = scan_universe_full(
            provider=prov,
            universe_name=universe,
            timeframe=timeframe,
            equity_try=equity,
            config=cfg,
            include_mtf_4h=mtf,
            include_fundamentals=fundamentals,
            force_refresh=refresh,
            settings=rt,
            offset=offset,
            limit=eff_limit,
        )
        xu_usd = None
        if not demo:
            bench_df = prov.get_benchmark(timeframe="1d").df
            xu_usd = compute_usd_analysis(bench_df, fetch_usdtry(prov, period="1y"))
        counts = {
            "STRONG_BUY": sum(1 for r in reports if r.signal == "STRONG_BUY"),
            "BUY": sum(1 for r in reports if r.signal == "BUY"),
            "HOLD": sum(1 for r in reports if r.signal == "HOLD"),
            "SELL": sum(1 for r in reports if r.signal == "SELL"),
            "STRONG_SELL": sum(1 for r in reports if r.signal == "STRONG_SELL"),
            "MEAN_REVERSION": sum(1 for r in reports if r.mean_reversion and r.mean_reversion.get("triggered")),
        }
        return {
            "universe": universe,
            "total_catalog": len(BIST_STOCKS),
            "offset": offset,
            "timeframe": timeframe,
            "regime": regime.to_dict(),
            "xu100_usd": xu_usd.to_dict() if xu_usd else None,
            "breadth": breadth.to_dict(),
            "counts": counts,
            "signals": [r.to_dict() for r in reports],
        }

    @app.get("/api/screener/all")
    def api_screener_all(
        q: str = Query(""),
        market: str = Query("ALL"),
        sector: str = Query("ALL"),
        signal: str = Query("ALL"),
        equity: float | None = Query(None, ge=1000),
        risk_pct: float | None = Query(None, ge=0.2, le=5.0),
        refresh: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        rt = settings_store.load()
        pf_eq = equity if equity is not None else portfolio.get_summary()["total_equity"]
        rk = risk_pct if risk_pct is not None else rt.risk_per_trade_pct
        data = bist_screener.screen_all(
            equity_try=pf_eq,
            risk_per_trade_pct=rk,
            force_refresh=refresh,
            demo=demo,
        )
        if not demo and "demo" not in str(data.get("source") or "").lower():
            try:
                signal_tracker.sync_with_screener(data["items"])
            except Exception:
                pass
        items = data["items"]
        mkt = market.strip().upper()
        if mkt == "BIST30":
            items = [x for x in items if x["is_bist30"]]
        elif mkt == "BIST100":
            items = [x for x in items if x["is_bist100"]]
        elif mkt == "YIP_POIP":
            items = [x for x in items if x["submarket"] in ("WL", "PMTP")]
        elif mkt != "ALL":
            items = [x for x in items if x["submarket"] == mkt]

        if sector != "ALL":
            items = [x for x in items if x["sector"] == sector]

        sig = signal.strip().upper()
        if sig == "BUY_ALL":
            items = [x for x in items if x["signal"] in ("STRONG_BUY", "BUY")]
        elif sig == "MR":
            items = [x for x in items if x["mean_reversion"]["triggered"]]
        elif sig == "HOLD":
            items = [x for x in items if x["signal"] == "HOLD"]
        elif sig == "SELL_ALL":
            items = [x for x in items if x["signal"] in ("SELL", "STRONG_SELL")]
        elif sig == "VALUE_MOM":
            items = [x for x in items if x["fund_grade"] in ("A", "B") and x["composite_score"] >= 0]
        elif sig == "SAFE_ONLY":
            items = [x for x in items if not x["safety_risk"] and x["submarket"] not in ("WL", "PMTP")]

        ql = q.strip().lower()
        if ql:
            items = [x for x in items if ql in x["symbol"].lower() or ql in x["name"].lower()]

        return {
            "total_catalog": len(BIST_STOCKS),
            "total_count": data["total_count"],
            "returned": len(items),
            "as_of": data["as_of"],
            "as_of_epoch": data.get("as_of_epoch", int(time.time())),
            "market_open": data.get("market_open", _is_bist_session_open()),
            "refresh_interval_sec": data.get("refresh_interval_sec", 12),
            "source": data["source"],
            "usdtry_rate": data["usdtry_rate"],
            "usdtry_1y_change_pct": data["usdtry_1y_change_pct"],
            "regime": data["regime"],
            "xu100_usd": data["xu100_usd"],
            "full_breadth": data["full_breadth"],
            "counts": data["counts"],
            "sectors": data["sectors"],
            "cross_sectional_leaders": sorted(
                items,
                key=lambda x: float(x.get("cross_alpha_score") or 0.0),
                reverse=True,
            )[:12],
            "items": items,
        }

    @app.get("/api/ml/cross-sectional-alpha")
    def api_ml_cross_sectional_alpha(
        market: str = Query("ALL"),
        sector: str = Query("ALL"),
        factor: str = Query("ALL"),
        decile: str = Query("ALL"),
        limit: int = Query(30, ge=5, le=200),
        refresh: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        rt = settings_store.load()
        pf_eq = portfolio.get_summary()["total_equity"]
        data = bist_screener.screen_all(
            equity_try=pf_eq,
            risk_per_trade_pct=rt.risk_per_trade_pct,
            force_refresh=refresh,
            demo=demo,
        )
        items = list(data["items"])
        mkt = market.strip().upper()
        if mkt == "BIST30":
            items = [x for x in items if x.get("is_bist30")]
        elif mkt == "BIST100":
            items = [x for x in items if x.get("is_bist100")]
        elif mkt == "YIP_POIP":
            items = [x for x in items if x.get("submarket") in ("WL", "PMTP")]
        elif mkt != "ALL":
            items = [x for x in items if x.get("submarket") == mkt]

        if sector != "ALL":
            items = [x for x in items if x.get("sector") == sector]

        lb = build_cross_sectional_leaderboard(
            items,
            limit=limit,
            factor=factor,
            decile=decile,
        )
        return {
            "total_catalog": len(BIST_STOCKS),
            "universe_scored": len(data["items"]),
            "filtered_universe": len(items),
            "as_of": data["as_of"],
            "source": data["source"],
            "regime": data["regime"],
            **lb,
        }

    @app.get("/api/analytics/real-return")
    def api_real_return(
        symbol: str = Query("THYAO"),
        period: str = Query("1y"),
        initial_capital: float = Query(250_000.0, gt=1000),
        buy_threshold: float = Query(35.0, ge=0.0, le=90.0),
        annual_cpi_pct: float | None = Query(None, gt=-50.0, le=500.0),
        gold_return_pct: float | None = Query(None, gt=-90.0, le=1000.0),
        commission_rate: float = Query(0.0004, ge=0.0, le=0.05),
        exchange_fee_rate: float = Query(0.000025, ge=0.0, le=0.01),
        bsmv_rate: float = Query(0.05, ge=0.0, le=0.5),
        dividend_withholding_rate: float = Query(0.10, ge=0.0, le=0.5),
        dividend_yield_pct: float = Query(0.0, ge=0.0, le=50.0),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        clean_sym = normalize_symbol(symbol)
        prov = _get_provider(demo)
        stock_res = prov.get_ohlcv(clean_sym, timeframe="1d", period=period)
        if stock_res.df is None or stock_res.df.empty:
            raise HTTPException(status_code=404, detail=f"{clean_sym} verisi bulunamadı.")
        bench_res = prov.get_benchmark(timeframe="1d", period=period)
        usd_df = None
        usd_source = "unavailable_demo" if demo else "unavailable"
        if not demo:
            fx_res = prov.get_ohlcv("TRY=X", timeframe="1d", period=period)
            if fx_res.source != "demo" and fx_res.df is not None and not fx_res.df.empty:
                usd_df = fx_res.df
                usd_source = fx_res.source
            else:
                fx_res2 = prov.get_ohlcv("USDTRY=X", timeframe="1d", period=period)
                if fx_res2.source != "demo" and fx_res2.df is not None and not fx_res2.df.empty:
                    usd_df = fx_res2.df
                    usd_source = fx_res2.source
        schedule = BISTCostSchedule(
            brokerage_commission_rate=commission_rate,
            exchange_fee_rate=exchange_fee_rate,
            bsmv_rate_on_commission=bsmv_rate,
            dividend_withholding_rate=dividend_withholding_rate,
        )
        bt = run_backtest(
            symbol=clean_sym,
            df=stock_res.df,
            benchmark_df=bench_res.df if bench_res.df is not None and not bench_res.df.empty else None,
            timeframe="1d",
            initial_capital=initial_capital,
            buy_threshold=buy_threshold,
            usdtry_df=usd_df,
            annual_cpi_pct=annual_cpi_pct,
            gold_return_pct=gold_return_pct,
            dividend_yield_pct=dividend_yield_pct,
            cost_schedule=schedule,
        )
        prof = fund_provider.get_fundamentals(clean_sym)
        tms29 = compute_tms29_normalization(
            symbol=clean_sym,
            pe_ratio=prof.pe_ratio,
            pb_ratio=prof.pb_ratio,
            roe_pct=prof.roe_pct,
            revenue_growth_pct=prof.revenue_growth_pct,
            earnings_growth_pct=prof.earnings_growth_pct,
            debt_to_equity=prof.debt_to_equity,
            annual_inflation_pct=annual_cpi_pct,
        )
        return {
            "symbol": clean_sym,
            "source": stock_res.source,
            "usd_source": usd_source,
            "backtest_summary": {
                "start_date": bt.start_date,
                "end_date": bt.end_date,
                "bars_tested": bt.bars_tested,
                "total_trades": bt.total_trades,
                "initial_capital": bt.initial_capital,
                "final_equity": bt.final_equity,
                "total_return_pct": bt.total_return_pct,
                "cagr_pct": bt.cagr_pct,
                "sharpe_ratio": bt.sharpe_ratio,
                "max_drawdown_pct": bt.max_drawdown_pct,
                "total_turnover_try": bt.total_turnover_try,
                "brokerage_commission_try": bt.brokerage_commission_try,
                "exchange_fee_try": bt.exchange_fee_try,
                "bsmv_try": bt.bsmv_try,
                "dividend_withholding_try": bt.dividend_withholding_try,
                "total_tax_and_bsmv_try": bt.total_tax_and_bsmv_try,
                "total_transaction_cost_try": bt.total_transaction_cost_try,
            },
            "real_return": bt.real_return_metrics,
            "tms29_normalization": tms29.to_dict(),
        }

    @app.get("/api/analytics/tms29/{symbol}")
    def api_tms29_symbol(
        symbol: str,
        annual_cpi_pct: float | None = Query(None, gt=-50.0, le=500.0),
        period_years: float = Query(1.0, gt=0.08, le=10.0),
        refresh: bool = Query(False),
    ) -> dict[str, Any]:
        clean_sym = normalize_symbol(symbol)
        prof = fund_provider.get_fundamentals(clean_sym, force_refresh=refresh)
        tms29 = compute_tms29_normalization(
            symbol=clean_sym,
            pe_ratio=prof.pe_ratio,
            pb_ratio=prof.pb_ratio,
            roe_pct=prof.roe_pct,
            revenue_growth_pct=prof.revenue_growth_pct,
            earnings_growth_pct=prof.earnings_growth_pct,
            debt_to_equity=prof.debt_to_equity,
            annual_inflation_pct=annual_cpi_pct,
            period_years=period_years,
        )
        return {
            "symbol": clean_sym,
            "source": prof.source,
            "tms29_normalization": tms29.to_dict(),
        }

    @app.get("/api/analytics/brinson-attribution")
    def api_brinson_attribution(
        universe: str = Query("bist30"),
        period: str = Query("1y"),
        initial_capital: float = Query(250_000.0, gt=1000),
        max_positions: int = Query(6, ge=2, le=15),
        buy_threshold: float = Query(42.0, ge=10.0, le=80.0),
        annual_ppf_rate_pct: float = Query(42.0, ge=0.0, le=100.0),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        prov = _get_provider(demo)
        rt = settings_store.load()
        symbols = [s.symbol for s in get_universe(universe)]
        bench = prov.get_benchmark(timeframe="1d", period=period)
        raw_map = prov.get_many_ohlcv(symbols, timeframe="1d", period=period)
        df_map = {sym: r.df for sym, r in raw_map.items() if r.df is not None and not r.df.empty}
        if not df_map or bench.df is None or bench.df.empty:
            raise HTTPException(status_code=404, detail="Brinson-Fachler atıf hesabı için yeterli geçmiş veri bulunamadı.")
        try:
            bt_res = run_portfolio_backtest(
                ohlcv_map=df_map,
                benchmark_df=bench.df,
                universe_name=universe,
                initial_capital=initial_capital,
                max_positions=max_positions,
                buy_threshold=buy_threshold,
                annual_ppf_rate_pct=annual_ppf_rate_pct,
                config=cfg,
                settings=rt,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "universe": universe,
            "period": period,
            "symbols_tested": bt_res.symbols_tested,
            "start_date": bt_res.start_date,
            "end_date": bt_res.end_date,
            "total_return_pct": bt_res.total_return_pct,
            "xu100_return_pct": bt_res.xu100_return_pct,
            "alpha_vs_xu100_pct": bt_res.alpha_vs_xu100_pct,
            "brinson": bt_res.brinson_attribution,
            "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(),
            "source": bench.source,
        }

    @app.get("/api/ml/factor-ic-decay")
    def api_factor_ic_decay(
        universe: str = Query("bist30"),
        period: str = Query("2y"),
        step: int = Query(5, ge=1, le=20),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        prov = _get_provider(demo)
        symbols = [s.symbol for s in get_universe(universe)]
        raw_map = prov.get_many_ohlcv(symbols, timeframe="1d", period=period)
        df_map = {sym: r.df for sym, r in raw_map.items() if r.df is not None and len(r.df) >= 25}
        if len(df_map) < 5:
            raise HTTPException(status_code=404, detail="Rank IC / IC Decay analizi için en az 5 hissenin geçmiş OHLCV verisi gereklidir.")

        fundamentals_map: dict[str, dict[str, Any]] = {}
        current_exposures: dict[str, Any] = {"factors": [], "coverage": {}, "exposures": []}
        try:
            rt = settings_store.load()
            scr = bist_screener.screen_all(
                equity_try=portfolio.get_summary()["total_equity"],
                risk_per_trade_pct=rt.risk_per_trade_pct,
                force_refresh=False,
                demo=demo,
            )
            scr_items = [x for x in (scr.get("items") or []) if str(x.get("symbol") or "").upper() in df_map]
            for it in scr_items:
                sym = str(it.get("symbol") or "").upper()
                fundamentals_map[sym] = {
                    "pe_ratio": it.get("pe_ratio"),
                    "pb_ratio": it.get("pb_ratio"),
                    "roe_pct": it.get("roe_pct"),
                    "piotroski_score": it.get("piotroski_score"),
                    "fund_score": it.get("fund_score"),
                    "market_cap_try": it.get("market_cap_try"),
                    "turnover_try": it.get("turnover_try"),
                }
            if scr_items:
                current_exposures = compute_five_factor_exposures(scr_items, fundamentals_map=fundamentals_map)
        except Exception:
            fundamentals_map = {}

        ic_result = evaluate_factor_ic_time_series(
            ohlcv_map=df_map,
            fundamentals_map=fundamentals_map if fundamentals_map else None,
            horizons=(1, 5, 10, 20, 60),
            step=step,
            min_cross_section=5,
        )
        sample_source = next(iter(raw_map.values())).source if raw_map else ("demo" if demo else "yahoo")
        return {
            "universe": universe,
            "period": period,
            "symbols_used": len(df_map),
            "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(),
            "source": sample_source,
            **ic_result,
            "current_factor_exposures": current_exposures,
        }

    @app.get("/api/screener/ticks")
    def api_screener_ticks(
        equity: float | None = Query(None, ge=1000),
        risk_pct: float | None = Query(None, ge=0.2, le=5.0),
        refresh: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        rt = settings_store.load()
        pf_eq = equity if equity is not None else portfolio.get_summary()["total_equity"]
        rk = risk_pct if risk_pct is not None else rt.risk_per_trade_pct
        return bist_screener.screen_ticks(
            equity_try=pf_eq,
            risk_per_trade_pct=rk,
            force_refresh=refresh,
            demo=demo,
        )

    @app.post("/api/screener/custom")
    def api_screener_custom(req: CustomScreenerRequest) -> dict[str, Any]:
        rt = settings_store.load()
        pf_eq = portfolio.get_summary()["total_equity"]
        data = bist_screener.screen_all(
            equity_try=pf_eq,
            risk_per_trade_pct=rt.risk_per_trade_pct,
            force_refresh=False,
            demo=req.demo,
        )
        parsed = parse_turkish_screener_query(req.query)
        merged: dict[str, Any] = dict(parsed)
        if req.market and req.market.upper() != "ALL":
            merged["market"] = req.market.upper()
        if req.sector and req.sector != "ALL":
            merged["sector"] = req.sector
        if req.signal and req.signal.upper() != "ALL":
            merged["signal"] = req.signal.upper()
        for fld in ("max_pe", "max_pb", "min_roe", "min_rsi", "max_rsi", "min_rvol", "min_score"):
            val = getattr(req, fld)
            if val is not None:
                merged[fld] = val
        if req.only_safe:
            merged["only_safe"] = True
        if req.no_illusion:
            merged["no_illusion"] = True

        res = filter_custom_screener(data["items"], merged, limit=req.limit)
        return {
            "query": req.query,
            "as_of": data["as_of"],
            "total_catalog": len(BIST_STOCKS),
            **res,
        }

    @app.get("/api/signals/scorecard")
    def api_signals_scorecard(
        limit: int = Query(40, ge=5, le=200),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        card = signal_tracker.get_scorecard(limit=limit)
        if card["summary"]["total_signals"] == 0:
            try:
                rt = settings_store.load()
                data = bist_screener.screen_all(
                    equity_try=portfolio.get_summary()["total_equity"],
                    risk_per_trade_pct=rt.risk_per_trade_pct,
                    force_refresh=False,
                    demo=demo,
                )
                if demo or "demo" not in str(data.get("source") or "").lower():
                    signal_tracker.sync_with_screener(data["items"])
                card = signal_tracker.get_scorecard(limit=limit)
            except Exception:
                pass
        if "calibration" not in card:
            card["calibration"] = signal_tracker.get_performance_calibration_multipliers()
        return card

    @app.get("/api/sentiment/symbol/{symbol}")
    def api_sentiment_symbol(
        symbol: str,
        custom_text: str | None = Query(None, max_length=600),
        demo: bool = False,
    ) -> dict[str, Any]:
        clean = normalize_symbol(symbol)
        scr = bist_screener.screen_all(demo=demo, force_refresh=False)
        item = next((it for it in scr.get("items", []) if it.get("symbol") == clean), {})
        chg = float(item.get("change_pct") or 0.0)
        rvol = float(item.get("rvol") or 1.0)
        kap = float(item.get("kap_catalyst_score") or 0.0)
        headlines: list[str] = []
        if not demo:
            try:
                kap_rep = kap_monitor.fetch_catalysts(clean, force_refresh=False, max_items=6)
                headlines = [str(h.get("title") or "") for h in (kap_rep.headlines or []) if h.get("title")]
                if kap == 0.0 and kap_rep.catalyst_score != 0.0:
                    kap = float(kap_rep.catalyst_score)
            except Exception:
                headlines = []
        social_texts = [custom_text] if custom_text and custom_text.strip() else None
        res = analyze_stock_sentiment(
            clean,
            price_chg_pct=chg,
            rvol=rvol,
            kap_score=kap,
            headlines=headlines or None,
            social_texts=social_texts,
        )
        return res.to_dict()

    @app.get("/api/sentiment/scan")
    def api_sentiment_scan(limit: int = Query(50, ge=5, le=200), demo: bool = False) -> dict[str, Any]:
        scr = bist_screener.screen_all(demo=demo, force_refresh=False)
        items = scr.get("items", [])
        return scan_market_sentiment(items, min_divergence_strength=10.0, limit=limit)

    @app.get("/api/sentiment/divergences")
    def api_sentiment_divergences(min_strength: float = Query(25.0, ge=0.0, le=90.0), demo: bool = False) -> dict[str, Any]:
        scr = bist_screener.screen_all(demo=demo, force_refresh=False)
        items = scr.get("items", [])
        scan_res = scan_market_sentiment(items, min_divergence_strength=min_strength, limit=60)
        return {
            "as_of": scan_res.get("as_of"),
            "market_sentiment_index": scan_res.get("market_sentiment_index"),
            "avg_institutional_score": scan_res.get("avg_institutional_score", 0.0),
            "avg_retail_score": scan_res.get("avg_retail_score", 0.0),
            "avg_smart_vs_retail_spread": scan_res.get("avg_smart_vs_retail_spread", 0.0),
            "avg_mention_velocity": scan_res.get("avg_mention_velocity", 1.0),
            "bullish_divergences": scan_res.get("bullish_divergences", []),
            "bearish_euphoria_traps": scan_res.get("bearish_euphoria_traps", []),
            "smart_accumulation_items": scan_res.get("smart_accumulation_items", []),
            "high_velocity_items": scan_res.get("high_velocity_items", []),
            "total_divergences": len(scan_res.get("bullish_divergences", [])) + len(scan_res.get("bearish_euphoria_traps", [])),
        }

    @app.get("/api/sentiment/radar")
    def api_sentiment_radar(
        min_strength: float = Query(20.0, ge=0.0, le=90.0),
        min_velocity: float = Query(1.4, ge=0.5, le=4.0),
        limit: int = Query(30, ge=5, le=100),
        demo: bool = False,
    ) -> dict[str, Any]:
        scr = bist_screener.screen_all(demo=demo, force_refresh=False)
        items = scr.get("items", [])
        scan_res = scan_market_sentiment(items, min_divergence_strength=min_strength, limit=limit)
        high_vel = [
            it for it in scan_res.get("high_velocity_items", [])
            if float(it.get("mention_velocity") or 1.0) >= min_velocity
        ][:limit]
        return {
            "as_of": scan_res.get("as_of"),
            "total_scanned": scan_res.get("total_scanned", 0),
            "market_sentiment_index": scan_res.get("market_sentiment_index", 0.0),
            "avg_institutional_score": scan_res.get("avg_institutional_score", 0.0),
            "avg_retail_score": scan_res.get("avg_retail_score", 0.0),
            "avg_smart_vs_retail_spread": scan_res.get("avg_smart_vs_retail_spread", 0.0),
            "avg_mention_velocity": scan_res.get("avg_mention_velocity", 1.0),
            "bullish_divergences": scan_res.get("bullish_divergences", []),
            "bearish_euphoria_traps": scan_res.get("bearish_euphoria_traps", []),
            "smart_accumulation_items": scan_res.get("smart_accumulation_items", []),
            "high_velocity_items": high_vel,
            "total_divergences": len(scan_res.get("bullish_divergences", [])) + len(scan_res.get("bearish_euphoria_traps", [])),
        }

    @app.get("/api/signals/calibration")
    def api_signals_calibration(
        min_samples: int = Query(1, ge=1, le=20),
        prior_strength: float = Query(4.0, ge=1.0, le=20.0),
    ) -> dict[str, Any]:
        return signal_tracker.get_performance_calibration_multipliers(
            min_samples=min_samples,
            prior_strength=prior_strength,
        )

    @app.get("/api/favorites/notes")
    def api_get_favorite_notes(chat_id: str | None = None) -> dict[str, Any]:
        return {"notes": alerts_store.get_favorite_notes(chat_id)}

    @app.post("/api/favorites/notes")
    def api_save_favorite_note(req: FavoriteNoteRequest) -> dict[str, Any]:
        ok = alerts_store.save_favorite_note(req.symbol, req.note, req.chat_id)
        return {"ok": ok, "symbol": req.symbol}

    @app.delete("/api/favorites/notes/{symbol}")
    def api_delete_favorite_note(symbol: str, chat_id: str | None = None) -> dict[str, Any]:
        ok = alerts_store.delete_favorite_note(symbol, chat_id)
        return {"ok": ok, "symbol": symbol}

    @app.get("/api/alpha/picks")
    def api_alpha_picks(
        top_n: int = Query(5, ge=1, le=10),
        refresh: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        rt = settings_store.load()
        return alpha_engine.generate_picks(
            equity_try=portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            top_n=top_n,
            force_refresh=refresh,
            demo=demo,
            override_provider=_get_provider(demo),
        )

    @app.get("/api/subscriptions")
    def api_get_subscription(chat_id: str | None = Query(None)) -> dict[str, Any]:
        return alerts_store.get_subscription(chat_id=chat_id)

    @app.post("/api/subscriptions")
    def api_update_subscription(req: SubscriptionUpdateRequest) -> dict[str, Any]:
        return alerts_store.set_subscription(
            chat_id=req.chat_id,
            morning_enabled=req.morning_enabled,
            evening_enabled=req.evening_enabled,
        )

    @app.post("/api/alpha/digest/run")
    def api_run_digest(
        slot: str = Query("morning", pattern="^(morning|evening)$"),
        send_telegram: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        return _run_scheduled_digest(slot=slot, send_telegram=send_telegram, demo=demo)

    @app.get("/api/execution/liquidity-profile")
    def api_execution_liquidity_profile(
        num_slices: int = Query(8, ge=2, le=48),
        price: float | None = Query(None, gt=0),
    ) -> dict[str, Any]:
        return {
            "session": "10:00-18:00",
            "num_slices": num_slices,
            "tick_size": get_bist_tick_size(price) if price is not None else None,
            "profile": get_intraday_liquidity_curve(num_slices),
        }

    @app.post("/api/execution/simulate-impact")
    def api_simulate_execution_impact(req: ExecutionImpactRequest) -> dict[str, Any]:
        sym = normalize_symbol(req.symbol)
        ref_px = req.reference_price
        adv_sh = req.adv_shares
        vol = req.daily_volatility
        data_source = "manual_params"
        if ref_px is None or adv_sh is None or vol is None:
            prov = _get_provider(req.demo)
            try:
                ohlcv = prov.get_ohlcv(sym, timeframe="1d").df
            except Exception:
                ohlcv = None
            if ohlcv is not None and not ohlcv.empty:
                data_source = "demo_ohlcv" if req.demo else "live_ohlcv"
                if ref_px is None:
                    ref_px = float(ohlcv["Close"].iloc[-1])
                if adv_sh is None and "Volume" in ohlcv.columns:
                    adv_sh = float(ohlcv["Volume"].tail(20).mean())
                if vol is None:
                    rets = ohlcv["Close"].pct_change().dropna().tail(20)
                    vol = float(rets.std()) if len(rets) > 2 else 0.025
        if ref_px is None or ref_px <= 0:
            raise HTTPException(status_code=400, detail=f"{sym} için geçerli referans fiyat bulunamadı.")
        eff_vol = vol if vol is not None else 0.025
        eff_algo = req.algo_mode.upper()
        cmp_res = compare_execution_algorithms(
            symbol=sym,
            side=req.side.upper(),
            shares=req.shares,
            reference_price=ref_px,
            adv_shares=adv_sh,
            daily_volatility=eff_vol,
            num_slices=req.num_slices,
        )
        primary = cmp_res["reports"][eff_algo]
        out = primary.to_dict()
        out["data_source"] = data_source
        out["algo_comparison_bps"] = cmp_res["algo_comparison_bps"]
        out["algo_comparison_details"] = cmp_res["algo_comparison_details"]
        out["recommended_algo"] = cmp_res["recommended_algo"]
        out["recommendation_tr"] = cmp_res["recommendation_tr"]
        out["max_savings_bps"] = cmp_res["max_savings_bps"]
        out["max_savings_try"] = cmp_res["max_savings_try"]
        out["intraday_profile"] = cmp_res["intraday_profile"]
        out["cost_decomposition_try"] = {
            "half_spread": primary.half_spread_cost_try,
            "temporary": primary.temporary_impact_cost_try,
            "permanent": primary.permanent_impact_cost_try,
        }
        return out

    @app.get("/api/kap/radar")
    def api_kap_radar(
        symbols: str = Query("THYAO,ASELS,TUPRS,GARAN"),
        refresh: bool = Query(False),
    ) -> dict[str, Any]:
        sym_list = [normalize_symbol(s) for s in symbols.split(",") if s.strip()][:6]
        results: list[dict[str, Any]] = []
        if not sym_list:
            return {"count": 0, "items": []}
        with ThreadPoolExecutor(max_workers=min(4, len(sym_list))) as pool:
            futs = {pool.submit(kap_monitor.fetch_catalysts, s, force_refresh=refresh): s for s in sym_list}
            for fut, s in futs.items():
                try:
                    results.append(fut.result(timeout=4.0).to_dict())
                except Exception:
                    results.append({"symbol": s, "catalyst_score": 0.0, "label_tr": "Erişim Yok", "has_vbts_news": False, "headlines": []})
        results.sort(key=lambda r: (1 if r.get("has_vbts_news") else 0, abs(float(r.get("catalyst_score") or 0.0))), reverse=True)
        return {"count": len(results), "items": results}

    @app.get("/api/radar/kap-catalysts")
    def api_radar_kap_catalysts(
        symbols: str = Query("THYAO,ASELS,TUPRS,GARAN,EREGL,KCHOL"),
        refresh: bool = Query(False),
    ) -> dict[str, Any]:
        """KAP Event-Driven Catalyst, Dividend/Buyback Arbitrage & Post-Announcement Drift Radar."""
        from bist_bot.data.kap_news import compute_arbitrage_score
        sym_list = [normalize_symbol(s) for s in symbols.split(",") if s.strip()][:10]
        items: list[dict[str, Any]] = []
        arb_items: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(6, max(1, len(sym_list)))) as pool:
            futs = {pool.submit(kap_monitor.fetch_catalysts, s, force_refresh=refresh): s for s in sym_list}
            for fut, s in futs.items():
                try:
                    rep = fut.result(timeout=4.0).to_dict()
                    items.append(rep)
                    fund = fund_provider.get_fundamentals(s)
                    arb = compute_arbitrage_score(
                        dividend_yield_pct=fund.dividend_yield_pct,
                        buyback_completion_pct=fund.buyback_completion_pct,
                        bonus_potential_pct=fund.bonus_potential_pct,
                        catalyst_score=rep.get("catalyst_score", 0.0),
                    )
                    arb_items.append({"symbol": s, "arbitrage_score": arb["arbitrage_score"], "grade": arb["grade"], "reasons": arb["reasons"], "dividend_yield_pct": fund.dividend_yield_pct})
                except Exception:
                    pass
        items.sort(key=lambda r: (1 if r.get("has_vbts_news") else 0, abs(float(r.get("catalyst_score") or 0.0))), reverse=True)
        arb_items.sort(key=lambda a: a["arbitrage_score"], reverse=True)
        return {"timestamp": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(), "count": len(items), "items": items, "arbitrage_radar": arb_items}

    @app.get("/api/sectors/rotation")
    def api_sector_rotation(demo: bool = Query(False)) -> dict[str, Any]:
        rt = settings_store.load()
        data = bist_screener.screen_all(
            equity_try=portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            demo=demo,
        )
        sectors = list(data.get("sectors") or [])
        sectors.sort(key=lambda s: (float(s.get("money_flow_score") or 0.0), float(s.get("avg_perf_1w_pct") or 0.0)), reverse=True)
        leading = [s for s in sectors if s.get("rotation_phase") == "LEADING"]
        improving = [s for s in sectors if s.get("rotation_phase") == "IMPROVING"]
        weakening = [s for s in sectors if s.get("rotation_phase") == "WEAKENING"]
        lagging = [s for s in sectors if s.get("rotation_phase") == "LAGGING"]
        return {
            "as_of": data.get("as_of"),
            "regime": data.get("regime"),
            "summary": {
                "leading_count": len(leading),
                "improving_count": len(improving),
                "weakening_count": len(weakening),
                "lagging_count": len(lagging),
                "top_inflow_sector": sectors[0]["sector"] if sectors else None,
            },
            "sectors": sectors,
        }

    @app.get("/api/catalysts/radar")
    def api_catalysts_radar(
        demo: bool = Query(False),
        include_news: bool = Query(True),
    ) -> dict[str, Any]:
        rt = settings_store.load()
        data = bist_screener.screen_all(
            equity_try=portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            demo=demo,
        )
        items = data.get("items") or []
        safe_items = [
            x for x in items
            if x.get("submarket") not in ("WL", "PMTP", "BYF") and not x.get("safety_risk")
        ]

        # 1. Top Dividend Champions (yield >= 2.5% & solid liquidity/fundamentals)
        dividends = sorted(
            [x for x in safe_items if (x.get("dividend_yield_pct") or 0) >= 2.5],
            key=lambda x: (float(x.get("dividend_yield_pct") or 0.0), float(x.get("fund_score") or 50.0)),
            reverse=True,
        )[:14]

        # 2. Upcoming Earnings Calendar Radar (closest earnings date within 45 days)
        upcoming_earnings = sorted(
            [
                x for x in safe_items
                if x.get("days_to_earnings") is not None and 0 <= int(x["days_to_earnings"]) <= 45
            ],
            key=lambda x: (int(x["days_to_earnings"]), -float(x.get("composite_score") or 0.0)),
        )[:14]

        # 3. Fundamental Growth Stars (revenue + EPS growth leaders)
        growth_leaders = sorted(
            [
                x for x in safe_items
                if (x.get("revenue_growth_pct") or 0) >= 25.0 and (x.get("eps_growth_pct") or 0) >= 25.0
            ],
            key=lambda x: (
                min(250.0, float(x.get("eps_growth_pct") or 0.0)) * 0.5
                + min(150.0, float(x.get("revenue_growth_pct") or 0.0)) * 0.5
                + float(x.get("composite_score") or 0.0) * 0.4
            ),
            reverse=True,
        )[:12]

        # 4. News-Boosted Opportunities (fast cached KAP/news impact scoring on top 6 active stocks)
        news_opps: list[dict[str, Any]] = []
        top_active = sorted(
            safe_items,
            key=lambda x: (float(x.get("composite_score") or 0.0) + float(x.get("rvol") or 1.0) * 12.0),
            reverse=True,
        )[:6]

        if include_news and top_active:
            if demo:
                for idx, it in enumerate(top_active[:5]):
                    impact = round(6.5 - idx * 1.4, 1)
                    news_opps.append(
                        {
                            "symbol": it["symbol"],
                            "name": it["name"],
                            "sector": it["sector"],
                            "price": it["price"],
                            "change_pct": it["change_pct"],
                            "signal": it["signal"],
                            "signal_tr": it["signal_tr"],
                            "base_score": it["composite_score"],
                            "news_impact_pts": impact,
                            "adjusted_score": round(float(it["composite_score"]) + impact, 1),
                            "kap_label_tr": "Pozitif Katalizör" if impact > 0 else "Nötr",
                            "has_vbts_news": False,
                            "top_headline": f"{it['symbol']} yeni iş ilişkisi ve kapasite artışı KAP bildirimi (Demo).",
                        }
                    )
            else:
                pool = ThreadPoolExecutor(max_workers=min(4, len(top_active)))
                try:
                    futs = {pool.submit(kap_monitor.fetch_catalysts, it["symbol"], force_refresh=False): it for it in top_active}
                    for fut, it in futs.items():
                        try:
                            kap = fut.result(timeout=1.8).to_dict()
                        except Exception:
                            kap = {"catalyst_score": 0.0, "label_tr": "Nötr", "has_vbts_news": False, "headlines": []}
                        cat_sc = float(kap.get("catalyst_score") or 0.0)
                        has_vbts = bool(kap.get("has_vbts_news"))
                        impact = -15.0 if has_vbts else round(max(-10.0, min(10.0, cat_sc * 0.25)), 1)
                        heads = kap.get("headlines") or []
                        news_opps.append(
                            {
                                "symbol": it["symbol"],
                                "name": it["name"],
                                "sector": it["sector"],
                                "price": it["price"],
                                "change_pct": it["change_pct"],
                                "signal": it["signal"],
                                "signal_tr": it["signal_tr"],
                                "base_score": it["composite_score"],
                                "news_impact_pts": impact,
                                "adjusted_score": round(max(-100.0, min(100.0, float(it["composite_score"]) + impact)), 1),
                                "kap_label_tr": kap.get("label_tr") or "Nötr",
                                "has_vbts_news": has_vbts,
                                "top_headline": str(heads[0].get("title") or "")[:110] if heads else "Güncel olumsuz KAP/tedbir akışı yok.",
                            }
                        )
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
            news_opps.sort(key=lambda x: (x["adjusted_score"], x["news_impact_pts"]), reverse=True)

        return {
            "as_of": data.get("as_of"),
            "dividends": dividends,
            "upcoming_earnings": upcoming_earnings,
            "growth_leaders": growth_leaders,
            "news_opportunities": news_opps,
        }

    @app.get("/api/stream/ticks")
    async def api_stream_ticks(
        request: Request,
        demo: bool = Query(False),
        interval_sec: int = Query(12, ge=1, le=60),
        max_events: int = Query(15, ge=1, le=60),
    ) -> StreamingResponse:
        async def _event_gen():
            rt = settings_store.load()
            pf_eq = portfolio.get_summary()["total_equity"]
            for idx in range(max_events):
                if await request.is_disconnected():
                    break
                try:
                    payload = await asyncio.to_thread(
                        bist_screener.screen_ticks,
                        pf_eq,
                        rt.risk_per_trade_pct,
                        False,
                        demo,
                    )
                    yield f"event: ticks\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                except Exception as exc:
                    yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"
                if idx + 1 < max_events:
                    await asyncio.sleep(interval_sec)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/microstructure/monitor")
    def api_micro_monitor(limit: int = 10, demo: bool = False) -> dict[str, Any]:
        rt = settings_store.load()
        pf_eq = portfolio.get_summary()["total_equity"]
        scr = bist_screener.screen_all(equity_try=pf_eq, risk_per_trade_pct=rt.risk_per_trade_pct, force_refresh=not demo, demo=demo)
        items = scr.get("items") or []
        sorted_items = sorted(items, key=lambda x: abs(float(x.get("obi_l5") or 0.0)), reverse=True)
        top_obi = sorted_items[:limit]
        return {
            "timestamp": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(),
            "items": [{
                "symbol": x["symbol"],
                "obi": round(float(x.get("obi_l5") or 0.0), 3),
                "shock": x.get("liquidity_shock_severity", "NONE")
            } for x in top_obi]
        }

    @app.get("/api/quote/{symbol}")
    def api_quote(
        symbol: str,
        refresh: bool = Query(True),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        clean = normalize_symbol(symbol)
        rt = settings_store.load()
        pf_eq = portfolio.get_summary()["total_equity"]
        if not demo:
            q = bist_screener.get_live_quote_summary(
                clean,
                equity_try=pf_eq,
                risk_per_trade_pct=rt.risk_per_trade_pct,
                force_refresh=refresh,
            )
            if q is not None:
                return q
        prov = _get_provider(demo)
        res = prov.get_ohlcv(clean, timeframe="1d", force_refresh=refresh)
        if res.df.empty:
            raise HTTPException(status_code=404, detail=f"{clean} için anlık fiyat bulunamadı.")
        bench = prov.get_benchmark(timeframe="1d", force_refresh=False)
        regime = evaluate_market_regime(bench.df)
        rep = score_symbol(
            clean,
            res.df,
            source=res.source,
            timeframe="1d",
            benchmark_df=bench.df,
            regime=regime,
            equity_try=pf_eq,
            config=cfg,
            settings=rt,
        )
        return {
            "symbol": clean,
            "price": rep.price,
            "price_usd": None,
            "open": round(float(res.df["Open"].iloc[-1]), 2),
            "high": round(float(res.df["High"].iloc[-1]), 2),
            "low": round(float(res.df["Low"].iloc[-1]), 2),
            "volume": int(res.df["Volume"].iloc[-1]),
            "change_pct": rep.change_pct,
            "signal": rep.signal,
            "signal_tr": rep.signal_tr,
            "composite_score": rep.composite_score,
            "rsi": rep.indicators.get("rsi", 50.0),
            "trade_plan": rep.trade_plan.to_dict(),
            "market_open": _is_bist_session_open(),
            "as_of": rep.as_of,
            "as_of_epoch": int(time.time()),
            "source": res.source,
        }

    @app.get("/api/radar/mtf-gaps")
    def api_radar_mtf_gaps(
        demo: bool = Query(False),
        min_gap: float = Query(0.4, ge=0.0, le=10.0),
        limit: int = Query(25, ge=5, le=100),
    ) -> dict[str, Any]:
        """Multi-Timeframe Trend Confluence & Opening Gap / Breakout Radar."""
        from bist_bot.strategy.gap_mtf_radar import scan_gap_mtf_radar
        rt = settings_store.load()
        pf_eq = portfolio.get_summary()["total_equity"]
        scr_data = bist_screener.screen_all(
            equity_try=pf_eq,
            risk_per_trade_pct=rt.risk_per_trade_pct,
            force_refresh=not demo,
            demo=demo,
        )
        items = scr_data.get("items") or []
        radar_items = scan_gap_mtf_radar(items, min_gap_pct=min_gap, limit=limit)
        return {
            "timestamp": datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(),
            "market_open": _is_bist_session_open(),
            "source": scr_data.get("source", "screener"),
            "total_candidates": len(radar_items),
            "min_gap_pct": min_gap,
            "items": radar_items,
        }

    @app.get("/api/export/signals.csv")
    def api_export_csv(universe: str = Query("bist_tum"), demo: bool = Query(False)) -> PlainTextResponse:
        u_key = universe.strip().lower()
        if u_key in ("bist_tum", "all", "tum", "tümü"):
            rt = settings_store.load()
            data = bist_screener.screen_all(
                equity_try=portfolio.get_summary()["total_equity"],
                risk_per_trade_pct=rt.risk_per_trade_pct,
                demo=demo,
            )
            csv_body = screener_items_to_csv(data["items"])
        else:
            prov = _get_provider(demo)
            _, _, reports = scan_universe_full(prov, universe_name=universe, timeframe="1d", settings=settings_store.load())
            csv_body = signals_to_csv(reports)
        return PlainTextResponse(
            content=csv_body,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="bist_{universe}_sinyaller.csv"'},
        )

    @app.get("/api/analyze/{symbol}")
    def api_analyze(
        symbol: str,
        timeframe: str = Query("1d", pattern="^(1d|4h|1wk)$"),
        bars: int = Query(120, ge=30, le=300),
        include_ml: bool = Query(True),
        include_kap: bool = Query(True),
        refresh: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        clean = normalize_symbol(symbol)
        market_open = _is_bist_session_open()
        analyze_ttl = 12 if market_open else 60
        cache_key = f"{clean}:{timeframe}:{bars}:{include_ml}:{include_kap}:{demo}"
        now_ts = time.time()
        if not refresh and cache_key in _analyze_cache:
            cached_at, cached_payload = _analyze_cache[cache_key]
            if now_ts - cached_at < analyze_ttl:
                return cached_payload

        prov = demo_provider if demo else yahoo_provider
        rt = settings_store.load()
        equity = portfolio.get_summary()["total_equity"]
        live_bar = None if demo else bist_screener.get_live_bar(clean, force_refresh=refresh)

        tv_fund_prof = None
        if live_bar and any(live_bar.get(k) is not None for k in ("pe_ratio", "pb_ratio", "roe_pct", "dividend_yield_pct")):
            tv_fund_prof = fund_provider._score_profile(
                FundamentalProfile(
                    symbol=clean,
                    pe_ratio=live_bar.get("pe_ratio"),
                    pb_ratio=live_bar.get("pb_ratio"),
                    roe_pct=live_bar.get("roe_pct"),
                    revenue_growth_pct=live_bar.get("revenue_growth_pct"),
                    earnings_growth_pct=live_bar.get("eps_growth_pct"),
                    dividend_yield_pct=live_bar.get("dividend_yield_pct"),
                    market_cap_try=live_bar.get("market_cap"),
                    source="tv_live",
                )
            )

        pool = ThreadPoolExecutor(max_workers=4)
        try:
            # Historical OHLCV is cached 4h (today's live bar is always patched below in <20ms!)
            f_ohlcv = pool.submit(prov.get_ohlcv, clean, timeframe=timeframe, force_refresh=False)
            f_bench = pool.submit(prov.get_benchmark, timeframe="1d", force_refresh=False)
            f_4h = pool.submit(prov.get_ohlcv, clean, timeframe="4h", force_refresh=False) if timeframe == "1d" else None
            f_fund = (
                pool.submit(fund_provider.get_fundamentals, clean, force_refresh=False)
                if (not demo and tv_fund_prof is None)
                else None
            )
            f_kap = pool.submit(kap_monitor.fetch_catalysts, clean, force_refresh=False) if (include_kap and not demo) else None
            f_usd = pool.submit(fetch_usdtry, prov, period="2y", force_refresh=False) if (timeframe == "1d" and not demo) else None

            res = f_ohlcv.result(timeout=6.0)
            if res.df.empty or len(res.df) < 25:
                raise HTTPException(status_code=404, detail=f"{clean} için yeterli veri bulunamadı.")

            # Guard against split/stale cached OHLCV diverging >20% from real-time live bar
            if not demo and res.from_cache and live_bar and live_bar.get("close"):
                last_cached = float(res.df["Close"].iloc[-1])
                live_px = float(live_bar["close"])
                if last_cached > 0 and abs(live_px - last_cached) / last_cached > 0.20:
                    fresh_res = prov.get_ohlcv(clean, timeframe=timeframe, force_refresh=True)
                    if not fresh_res.df.empty and len(fresh_res.df) >= 25:
                        res = fresh_res

            try:
                bench_daily = f_bench.result(timeout=4.5)
            except Exception:
                bench_daily = demo_provider.get_benchmark(timeframe="1d")
            try:
                res_4h = f_4h.result(timeout=2.2) if f_4h else None
            except Exception:
                res_4h = None
            fund_prof = tv_fund_prof
            if fund_prof is None and f_fund is not None:
                try:
                    fund_prof = f_fund.result(timeout=1.5)
                except Exception:
                    fund_prof = None
            kap_res = None
            if f_kap is not None:
                try:
                    kap_res = f_kap.result(timeout=1.5)
                except Exception:
                    kap_res = None
            usd_df = None
            if f_usd is not None:
                try:
                    usd_df = f_usd.result(timeout=2.5)
                except Exception:
                    usd_df = None
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if demo:
            analysis_df, analysis_source = res.df, res.source
            bench_df = bench_daily.df
            df_4h = res_4h.df if (res_4h is not None and not res_4h.df.empty) else None
        else:
            analysis_df, analysis_source = bist_screener.patch_df_with_live_bar(
                clean, res.df, res.source, timeframe=timeframe, force_refresh=False
            )
            bench_df, _ = bist_screener.patch_benchmark_with_live(
                bench_daily.df, bench_daily.source, force_refresh=False
            )
            usd_df = bist_screener.patch_usdtry_with_live(usd_df, force_refresh=False)
            if res_4h is not None and not res_4h.df.empty:
                df_4h, _ = bist_screener.patch_df_with_live_bar(
                    clean, res_4h.df, res_4h.source, timeframe="4h", force_refresh=False
                )
            else:
                df_4h = None

        regime = evaluate_market_regime(bench_df)
        bench_rs = bench_df if timeframe == "1d" else None

        report = score_symbol(
            symbol=clean,
            df=analysis_df,
            source=analysis_source,
            timeframe=timeframe,
            benchmark_df=bench_rs,
            regime=regime,
            equity_try=equity,
            config=cfg,
            df_4h=df_4h,
            settings=rt,
            fundamental_profile=fund_prof,
        )
        if timeframe == "1d" and live_bar and live_bar.get("change_pct") is not None:
            report.change_pct = round(float(live_bar["change_pct"]), 2)

        if timeframe == "1d" and usd_df is not None:
            usd_res = compute_usd_analysis(analysis_df, usd_df)
            if usd_res:
                report.usd_analysis = usd_res.to_dict()

        # Single indicator pass shared by fast ML, chart markers & candles
        full_ind = compute_indicators(analysis_df, benchmark_df=bench_rs)
        sent_dict: dict[str, Any] | None = None
        try:
            rvol_now = float(full_ind["RVOL"].iloc[-1]) if "RVOL" in full_ind and len(full_ind) else 1.0
            kap_sc_now = float(kap_res.catalyst_score) if kap_res is not None else 0.0
            kap_heads_now = [str(h.get("title") or "") for h in (kap_res.headlines or []) if h.get("title")] if kap_res is not None else None
            sent_res = analyze_stock_sentiment(
                clean,
                price_chg_pct=float(report.change_pct or 0.0),
                rvol=rvol_now,
                kap_score=kap_sc_now,
                headlines=kap_heads_now,
            )
            sent_dict = sent_res.to_dict()
            if hasattr(report, "sentiment"):
                report.sentiment = sent_dict
        except Exception:
            sent_dict = None
        if include_ml and timeframe == "1d":
            ml_res = evaluate_meta_probability(
                clean,
                analysis_df,
                benchmark_df=bench_rs,
                ind=full_ind,
                sentiment_context=sent_dict,
            )
            report.ml_meta = ml_res.to_dict()
        if kap_res is not None:
            kap_dict = kap_res.to_dict()
            cat_sc = float(kap_dict.get("catalyst_score") or 0.0)
            has_vbts = bool(kap_dict.get("has_vbts_news"))
            news_pts = -15.0 if has_vbts else round(max(-10.0, min(10.0, cat_sc * 0.25)), 1)
            kap_dict["news_impact_pts"] = news_pts
            report.kap_catalysts = kap_dict
            if abs(news_pts) >= 2.0:
                report.composite_score = round(max(-100.0, min(100.0, report.composite_score + news_pts)), 1)
                if news_pts > 0:
                    report.reasons.append(f"📰 Pozitif KAP/haber etkisi (+{news_pts:.1f} puan): {kap_dict.get('label_tr', '')}.")
                else:
                    report.warnings.append(f"📰 Olumsuz KAP/VBTS haber etkisi ({news_pts:.1f} puan): {kap_dict.get('label_tr', '')}.")

        ind = full_ind.tail(bars)
        markers = detect_chart_markers(ind, max_markers=24)

        # Normalized relative strength vs XU100 (Base = 100 at first visible bar)
        xu100_rel: list[dict[str, Any]] = []
        if "RS_Ratio" in ind.columns:
            rs_valid = ind["RS_Ratio"].dropna()
            if not rs_valid.empty and float(rs_valid.iloc[0]) > 0:
                base_rs = float(rs_valid.iloc[0])
                for ts, val in rs_valid.items():
                    xu100_rel.append({"date": str(ts)[:16], "value": round(float(val) / base_rs * 100.0, 2)})

        candles = [
            {
                "date": str(ts)[:16],
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]),
                "ema21": round(float(row["EMA21"]), 2),
                "ema50": round(float(row["EMA50"]), 2),
                "ema200": round(float(row["EMA200"]), 2),
                "supertrend": round(float(row["SuperTrend"]), 2),
                "st_dir": int(row["ST_Dir"]),
                "span_a": round(float(row["Ichi_SpanA"]), 2),
                "span_b": round(float(row["Ichi_SpanB"]), 2),
                "rsi": round(float(row["RSI"]), 1),
                "macd_hist": round(float(row["MACD_Hist"]), 3),
            }
            for ts, row in ind.iterrows()
        ]
        report_dict = report.to_dict()
        if live_bar and live_bar.get("next_earnings_ts"):
            try:
                from datetime import datetime
                from zoneinfo import ZoneInfo

                dt_e = datetime.fromtimestamp(float(live_bar["next_earnings_ts"]), tz=ZoneInfo("Europe/Istanbul"))
                diff_d = (dt_e.date() - datetime.now(ZoneInfo("Europe/Istanbul")).date()).days
                if -5 <= diff_d <= 180:
                    report_dict["next_earnings_date"] = dt_e.strftime("%Y-%m-%d")
                    report_dict["days_to_earnings"] = diff_d
            except Exception:
                pass

        payload = {
            "report": report_dict,
            "regime": regime.to_dict(),
            "candles": candles,
            "markers": markers,
            "xu100_rel": xu100_rel,
            "market_open": market_open,
            "as_of_epoch": int(now_ts),
        }
        _analyze_cache[cache_key] = (now_ts, payload)
        return payload

    @app.get("/api/ai/analyze/{symbol}")
    def api_ai_analyze(
        symbol: str,
        timeframe: str = Query("1d", pattern="^(1d|4h|1wk)$"),
        demo: bool = Query(False),
        refresh: bool = Query(False),
    ) -> dict[str, Any]:
        clean = normalize_symbol(symbol)
        now_ts = time.time()
        brief_key = f"{clean}:{timeframe}:{demo}"
        if not refresh and not demo and brief_key in _ai_brief_cache:
            b_ts, b_payload = _ai_brief_cache[brief_key]
            if now_ts - b_ts < 180:
                return b_payload

        # Reuse the exact bars=120 analysis cache populated by /api/analyze/{symbol} (up to 180s old)
        an_key = f"{clean}:{timeframe}:120:True:True:{demo}"
        an = None
        if not refresh and an_key in _analyze_cache:
            a_ts, a_payload = _analyze_cache[an_key]
            if now_ts - a_ts < 180:
                an = a_payload
        if an is None:
            an = api_analyze(
                symbol=clean,
                timeframe=timeframe,
                bars=120,
                include_ml=True,
                include_kap=True,
                refresh=refresh,
                demo=demo,
            )
        brief = generate_ai_stock_brief(an["report"], regime=an["regime"])
        if not demo and brief.get("mode") == "gemini_llm":
            _ai_brief_cache[brief_key] = (time.time(), brief)
        return brief

    @app.post("/api/backtest")
    def api_backtest(req: BacktestRequest) -> dict[str, Any]:
        clean = normalize_symbol(req.symbol)
        prov = _get_provider(req.demo)
        res = prov.get_ohlcv(clean, timeframe=req.timeframe, period=req.period)
        if res.df.empty:
            raise HTTPException(status_code=404, detail=f"{clean} için geçmiş veri alınamadı.")
        bench = prov.get_benchmark(timeframe=req.timeframe, period=req.period) if req.use_regime_filter else None
        try:
            bt = run_backtest(
                symbol=clean, df=res.df, benchmark_df=bench.df if bench else None,
                timeframe=req.timeframe, initial_capital=req.initial_capital,
                buy_threshold=req.buy_threshold, sell_threshold=req.sell_threshold,
                use_regime_filter=req.use_regime_filter, config=cfg,
            )
            mc = run_monte_carlo(bt.trades, initial_capital=req.initial_capital, simulations=1000)
            return {"backtest": bt.to_dict(), "monte_carlo": mc.to_dict(), "source": res.source}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/backtest/portfolio")
    def api_portfolio_backtest(req: PortfolioBacktestRequest) -> dict[str, Any]:
        prov = _get_provider(req.demo)
        rt = settings_store.load()
        symbols = [s.symbol for s in get_universe(req.universe)]
        bench = prov.get_benchmark(timeframe="1d", period=req.period)
        raw_map = prov.get_many_ohlcv(symbols, timeframe="1d", period=req.period)
        df_map = {sym: r.df for sym, r in raw_map.items() if not r.df.empty}
        try:
            res = run_portfolio_backtest(
                ohlcv_map=df_map, benchmark_df=bench.df, universe_name=req.universe,
                initial_capital=req.initial_capital, max_positions=req.max_positions,
                max_sector_pct=req.max_sector_pct, buy_threshold=req.buy_threshold,
                annual_ppf_rate_pct=req.annual_ppf_rate_pct,
                enable_mean_reversion=req.enable_mean_reversion,
                max_correlation=req.max_correlation,
                use_market_impact=req.use_market_impact,
                algo_mode=req.algo_mode,
                allocation_method=req.allocation_method,
                rebalance_freq_days=req.rebalance_freq_days,
                turnover_limit=req.turnover_limit,
                cvar_alpha=req.cvar_alpha,
                risk_aversion=req.risk_aversion,
                cov_method=req.cov_method,
                config=cfg, settings=rt,
            )
            po = res.portfolio_optimization or {}
            return {
                "portfolio_backtest": res.to_dict(),
                "optimization_diagnostics": {
                    "allocation_method": res.allocation_method,
                    "rebalance_freq_days": res.rebalance_freq_days,
                    "avg_turnover_pct": res.avg_turnover_pct,
                    "cov_method": po.get("cov_method", req.cov_method),
                    "ewma_span": po.get("ewma_span"),
                    "ewma_blend": po.get("ewma_blend"),
                    "matrix_diagnostics": po.get("matrix_diagnostics", {}),
                    "diversification_ratio": po.get("diversification_ratio"),
                    "effective_n_bets": po.get("effective_n_bets"),
                    "effective_n_risk": po.get("effective_n_risk"),
                    "latest_weights_pct": po.get("latest_weights_pct", {}),
                    "latest_risk_contributions_pct": po.get("latest_risk_contributions_pct", {}),
                },
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/backtest/walk-forward")
    def api_walk_forward(req: WalkForwardRequest) -> dict[str, Any]:
        clean = normalize_symbol(req.symbol)
        prov = _get_provider(req.demo)
        res = prov.get_ohlcv(clean, timeframe="1d", period=req.period)
        bench = prov.get_benchmark(timeframe="1d", period=req.period)
        try:
            wf = run_walk_forward(
                symbol=clean, df=res.df, benchmark_df=bench.df,
                n_folds=req.n_folds, initial_capital=req.initial_capital, config=cfg,
            )
            return {"walk_forward": wf.to_dict()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/backtest/monte-carlo")
    def api_monte_carlo(req: MonteCarloRequest) -> dict[str, Any]:
        clean = normalize_symbol(req.symbol)
        prov = _get_provider(req.demo)
        res = prov.get_ohlcv(clean, timeframe="1d", period=req.period)
        bench = prov.get_benchmark(timeframe="1d", period=req.period)
        bt = run_backtest(clean, res.df, benchmark_df=bench.df, initial_capital=req.initial_capital, config=cfg)
        mc = run_monte_carlo(bt.trades, initial_capital=req.initial_capital, simulations=req.simulations)
        return {"symbol": clean, "monte_carlo": mc.to_dict()}

    @app.post("/api/webhooks/tradingview")
    def api_tradingview_webhook(req: TradingViewWebhookRequest) -> dict[str, Any]:
        expected_secret = os.getenv("WEBHOOK_SECRET", "")
        if expected_secret and req.secret != expected_secret:
            raise HTTPException(status_code=403, detail="Geçersiz TradingView webhook gizli anahtarı.")

        clean = normalize_symbol(req.symbol)
        side = "BUY" if req.action.upper() in ("BUY", "AL") else "SELL"
        prov = _get_provider(req.demo)
        rt = settings_store.load()
        res = prov.get_ohlcv(clean, timeframe="1d")
        bench = prov.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        rep = score_symbol(
            symbol=clean, df=res.df, benchmark_df=bench.df, regime=regime,
            equity_try=portfolio.get_summary()["total_equity"], settings=rt,
        )
        px = req.price or rep.price
        tp = rep.trade_plan
        paper_result = None
        if req.auto_paper_trade:
            try:
                if side == "BUY":
                    paper_result = portfolio.buy(
                        clean, max(1, tp.suggested_shares), px, tp.stop_loss, tp.take_profit_1, tp.take_profit_2,
                        note=f"TV_WEBHOOK:{req.strategy}",
                    )
                else:
                    paper_result = portfolio.sell(clean, price=px, reason=f"TV_WEBHOOK:{req.strategy}")
            except ValueError as exc:
                paper_result = {"error": str(exc)}

        msg = (
            f"📡 <b>TradingView Alarmı — {clean} ({side})</b>\n"
            f"Strateji: {req.strategy} | Fiyat: ₺{px:.2f}\n"
            f"BIST Quant Skoru: <b>{rep.composite_score:+.1f}</b> [{rep.signal_tr}]\n"
            f"ATR Plan: SL ₺{tp.stop_loss:.2f} | TP1 ₺{tp.take_profit_1:.2f} | Lot: {tp.suggested_shares}"
        )
        tg_res = None
        if req.notify_telegram:
            tg_res = TelegramNotifier(config=cfg).send_text(msg, dry_run=not bool(cfg.telegram_bot_token))

        return {
            "accepted": True,
            "symbol": clean,
            "side": side,
            "price": px,
            "bist_quant_score": rep.composite_score,
            "trade_plan": tp.to_dict(),
            "paper_trade": paper_result,
            "telegram": tg_res,
            "message_html": msg,
        }

    @app.get("/api/report/eod")
    def api_eod_report(universe: str = Query("bist30"), send_telegram: bool = False, demo: bool = False) -> dict[str, Any]:
        prov = _get_provider(demo)
        eod = build_eod_report(prov, portfolio, universe=universe, settings=settings_store.load())
        if send_telegram:
            eod["telegram_delivery"] = TelegramNotifier(config=cfg).send_text(
                eod["telegram_html"], dry_run=not bool(cfg.telegram_bot_token)
            )
        return eod

    @app.get("/api/portfolio")
    def api_portfolio(live: bool = Query(False), chat_id: str | None = Query(None)) -> dict[str, Any]:
        cid = chat_id or "default"
        summary = portfolio.get_summary(chat_id=cid)
        summary["market_open"] = _is_bist_session_open()
        if not live or not summary.get("positions"):
            return summary

        invested_cost = 0.0
        market_value = 0.0
        sector_alloc: dict[str, float] = {}
        first = True
        for p in summary["positions"]:
            bar = bist_screener.get_live_bar(p["symbol"], force_refresh=first)
            first = False
            live_px = float(bar["close"]) if bar and bar.get("close") else float(p["last_price"])
            live_px = round(live_px, 2)
            cost = p["shares"] * p["avg_entry"]
            val = p["shares"] * live_px
            upnl = val - cost
            upnl_pct = (live_px / p["avg_entry"] - 1.0) * 100.0 if p["avg_entry"] > 0 else 0.0
            p["last_price"] = live_px
            p["market_value"] = round(val, 2)
            p["unrealized_pnl"] = round(upnl, 2)
            p["unrealized_pnl_pct"] = round(upnl_pct, 2)
            invested_cost += cost
            market_value += val
            sector_alloc[p["sector"]] = sector_alloc.get(p["sector"], 0.0) + val

        total_equity = summary["cash"] + market_value
        total_pnl = total_equity - summary["initial_capital"]
        summary["market_value"] = round(market_value, 2)
        summary["total_equity"] = round(total_equity, 2)
        summary["total_pnl"] = round(total_pnl, 2)
        summary["total_pnl_pct"] = round(
            (total_pnl / summary["initial_capital"] * 100.0) if summary["initial_capital"] > 0 else 0.0, 2
        )
        summary["unrealized_pnl"] = round(market_value - invested_cost, 2)
        summary["sector_allocation_pct"] = {
            sec: round(val / max(total_equity, 1.0) * 100.0, 1)
            for sec, val in sorted(sector_alloc.items(), key=lambda kv: kv[1], reverse=True)
        }
        return summary

    @app.post("/api/portfolio/buy")
    def api_portfolio_buy(req: PaperBuyRequest) -> dict[str, Any]:
        try:
            return portfolio.buy(
                req.symbol, req.shares, req.price, req.stop_loss, req.tp1, req.tp2, req.note,
                chat_id=req.chat_id or "default",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/portfolio/sell")
    def api_portfolio_sell(req: PaperSellRequest) -> dict[str, Any]:
        try:
            return portfolio.sell(
                req.symbol, req.price, req.shares, req.reason,
                chat_id=req.chat_id or "default",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/portfolio/refresh")
    def api_portfolio_refresh(
        auto_execute: bool = True,
        demo: bool = False,
        chat_id: str | None = Query(None),
    ) -> dict[str, Any]:
        return portfolio.refresh_and_check_stops(
            _get_provider(demo), auto_execute=auto_execute, chat_id=chat_id or "default"
        )

    @app.post("/api/portfolio/reset")
    def api_portfolio_reset(req: PortfolioResetRequest) -> dict[str, Any]:
        return portfolio.reset(initial_capital=req.initial_capital, chat_id=req.chat_id or "default")

    @app.get("/api/paper/rebalance-plan")
    @app.get("/api/portfolio/rebalance-plan")
    def api_portfolio_rebalance_plan(
        chat_id: str | None = Query(None),
        demo: bool = Query(False),
        max_sector_pct: float | None = Query(None),
        corr_threshold: float = Query(0.75),
    ) -> dict[str, Any]:
        cid = chat_id or "default"
        prov = _get_provider(demo)
        summary = portfolio.get_summary(chat_id=cid)
        positions = summary.get("positions", [])
        symbols = [p["symbol"] for p in positions]
        df_map = {}
        if symbols:
            try:
                raw = prov.get_many_ohlcv(symbols, timeframe="1d", period="3mo")
                df_map = {k: v.df for k, v in raw.items() if not v.df.empty}
            except Exception:
                df_map = {}
        return portfolio.analyze_rebalance_needs(
            chat_id=cid,
            ohlcv_map=df_map,
            max_sector_pct=max_sector_pct,
            correlation_threshold=corr_threshold,
        )

    @app.get("/api/portfolio/doctor")
    def api_portfolio_doctor(
        chat_id: str | None = Query(None),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        cid = chat_id or "default"
        prov = _get_provider(demo)
        summary = portfolio.get_summary(chat_id=cid)
        positions = summary.get("positions", [])
        symbols = [p["symbol"] for p in positions]
        df_map = {}
        if symbols:
            try:
                raw = prov.get_many_ohlcv(symbols, timeframe="1d", period="3mo")
                df_map = {k: v.df for k, v in raw.items() if not v.df.empty}
            except Exception:
                df_map = {}
        scr_items: list[dict[str, Any]] = []
        try:
            rt = settings_store.load()
            scr_items = bist_screener.screen_all(
                equity_try=summary["total_equity"],
                risk_per_trade_pct=rt.risk_per_trade_pct,
                demo=demo,
            ).get("items") or []
        except Exception:
            scr_items = []
        return portfolio.diagnose_portfolio(chat_id=cid, screener_items=scr_items, ohlcv_map=df_map)

    @app.get("/api/watchlist")
    def api_get_watchlist(chat_id: str | None = Query(None)) -> dict[str, Any]:
        cid = chat_id or "default"
        details = alerts_store.get_watchlist_details(chat_id=cid)
        return {"chat_id": cid, "symbols": [d["symbol"] for d in details], "items": details}

    @app.post("/api/watchlist")
    def api_add_watchlist(req: WatchlistRequest) -> dict[str, Any]:
        cid = req.chat_id or "default"
        px = req.price
        if px is None:
            try:
                bar = bist_screener.get_live_bar(normalize_symbol(req.symbol), force_refresh=False)
                if bar and bar.get("close"):
                    px = float(bar["close"])
            except Exception:
                px = None
        alerts_store.add_watchlist(req.symbol, chat_id=cid, added_price=px)
        details = alerts_store.get_watchlist_details(chat_id=cid)
        return {"chat_id": cid, "symbols": [d["symbol"] for d in details], "items": details}

    @app.delete("/api/watchlist/{symbol}")
    def api_remove_watchlist(symbol: str, chat_id: str | None = Query(None)) -> dict[str, Any]:
        cid = chat_id or "default"
        alerts_store.remove_watchlist(symbol, chat_id=cid)
        details = alerts_store.get_watchlist_details(chat_id=cid)
        return {"chat_id": cid, "symbols": [d["symbol"] for d in details], "items": details}

    @app.get("/api/alerts")
    def api_list_alerts(chat_id: str | None = Query(None), active_only: bool = Query(False)) -> dict[str, Any]:
        return {"alerts": alerts_store.list_alerts(chat_id=chat_id, active_only=active_only)}

    @app.post("/api/alerts")
    def api_create_alert(req: AlertCreateRequest) -> dict[str, Any]:
        try:
            al = alerts_store.create_alert(
                symbol=req.symbol,
                condition=req.condition,
                target_value=req.target_value,
                note=req.note,
                chat_id=req.chat_id or "default",
            )
            return {"alert": al}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/alerts/{alert_id}")
    def api_delete_alert(alert_id: int, chat_id: str | None = Query(None)) -> dict[str, Any]:
        ok = alerts_store.delete_alert(alert_id, chat_id=chat_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Alarm bulunamadı.")
        return {"deleted": True, "id": alert_id}

    @app.post("/api/alerts/check")
    def api_check_alerts(send_telegram: bool = Query(True), demo: bool = Query(False)) -> dict[str, Any]:
        return _run_alerts_check(send_telegram=send_telegram, demo=demo)

    @app.post("/api/telegram/test")
    def api_telegram_test(req: TelegramTestRequest) -> dict[str, Any]:
        clean = normalize_symbol(req.symbol)
        prov = _get_provider(False)
        res = prov.get_ohlcv(clean, timeframe="1d")
        bench = prov.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        report = score_symbol(
            clean, res.df, source=res.source, timeframe="1d", benchmark_df=bench.df,
            regime=regime, equity_try=portfolio.get_summary()["total_equity"],
            config=cfg, settings=settings_store.load(),
        )
        notifier = TelegramNotifier(
            bot_token=req.bot_token or cfg.telegram_bot_token,
            chat_id=req.chat_id or cfg.telegram_chat_id, config=cfg,
        )
        msg = notifier.format_signal_message(report, regime=regime)
        return {"message_html": msg, "delivery": notifier.send_text(msg, dry_run=req.dry_run)}

    @app.post("/api/telegram/command")
    def api_telegram_command(req: TelegramCommandRequest) -> dict[str, Any]:
        bot = InteractiveTelegramBot(
            provider=_get_provider(req.demo), portfolio=portfolio,
            settings_store=settings_store, alerts_store=alerts_store,
            signal_tracker=signal_tracker, alpha_engine=alpha_engine,
            evolution_engine=evolution_engine, config=cfg,
        )
        return {"command": req.command, "reply_html": bot.handle_command(req.command)}

    @app.post("/api/webhooks/telegram")
    async def api_telegram_webhook(
        request: Request,
        background_tasks: BackgroundTasks,
        x_telegram_bot_api_secret_token: str = Header(default=""),
        sync: bool = Query(False),
        demo: bool = Query(False),
    ) -> dict[str, Any]:
        expected_secret = "".join(ch for ch in os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip() if ch.isalnum() or ch in "_-")
        if expected_secret and x_telegram_bot_api_secret_token != expected_secret:
            raise HTTPException(status_code=403, detail="Geçersiz Telegram Webhook gizli anahtarı.")

        update: dict[str, Any] = await request.json()
        bot_tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or cfg.telegram_bot_token
        allowed_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip() or cfg.telegram_chat_id
        public_mode = os.getenv("TELEGRAM_PUBLIC_MODE", "true").strip().lower() == "true"
        public_base = _detect_public_base_url()

        bot = InteractiveTelegramBot(
            provider=_get_provider(demo),
            portfolio=portfolio,
            settings_store=settings_store,
            alerts_store=alerts_store,
            signal_tracker=signal_tracker,
            alpha_engine=alpha_engine,
            evolution_engine=evolution_engine,
            bot_token=bot_tok,
            allowed_chat_id=allowed_chat,
            config=cfg,
            public_mode=public_mode,
            public_base_url=public_base,
        )

        # Fast pre-check supporting BOTH regular messages AND clickable inline button callback_query
        cb = update.get("callback_query")
        if cb:
            cb_msg = cb.get("message") or {}
            chat_id = str((cb_msg.get("chat") or {}).get("id") or (cb.get("from") or {}).get("id") or "").strip()
            cb_data = str(cb.get("data") or "").strip()
            if not chat_id or not cb_data:
                return {"ok": True, "handled": False, "reason": "empty_callback"}
            if not public_mode and allowed_chat and not bot._is_admin(chat_id):
                return {"ok": True, "handled": False, "reason": "unauthorized_chat"}
        else:
            msg = update.get("message") or update.get("edited_message") or {}
            chat_id = str((msg.get("chat") or {}).get("id", "")).strip()
            text = str(msg.get("text") or "").strip()
            if not chat_id or not text:
                return {"ok": True, "handled": False, "reason": "no_text_message"}
            if not public_mode and allowed_chat and not bot._is_admin(chat_id):
                return {"ok": True, "handled": False, "reason": "unauthorized_chat"}

        if sync or demo:
            res = bot.process_webhook_update(update, send_reply=not demo)
            return {"ok": True, **res}

        background_tasks.add_task(bot.process_webhook_update, update, True)
        return {"ok": True, "queued": True, "chat_id": chat_id}

    @app.post("/api/telegram/setup-webhook")
    def api_telegram_setup_webhook(req: TelegramWebhookSetupRequest) -> dict[str, Any]:
        pub = (req.public_url or _detect_public_base_url()).strip().rstrip("/")
        if not pub:
            raise HTTPException(status_code=400, detail="public_url veya PUBLIC_BASE_URL tanımlı olmalıdır.")
        bot_tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or cfg.telegram_bot_token
        secret = (req.secret_token if req.secret_token is not None else os.getenv("TELEGRAM_WEBHOOK_SECRET", "")).strip()
        bot = InteractiveTelegramBot(
            provider=live_provider,
            portfolio=portfolio,
            settings_store=settings_store,
            alerts_store=alerts_store,
            signal_tracker=signal_tracker,
            alpha_engine=alpha_engine,
            evolution_engine=evolution_engine,
            bot_token=bot_tok,
            config=cfg,
        )
        try:
            return bot.register_webhook(pub, secret_token=secret)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/manifest.json")
        def serve_manifest() -> FileResponse:
            return FileResponse(WEB_DIR / "manifest.json", media_type="application/manifest+json")

        @app.get("/sw.js")
        def serve_sw() -> FileResponse:
            return FileResponse(WEB_DIR / "sw.js", media_type="application/javascript")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
