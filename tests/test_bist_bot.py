"""Comprehensive v3.0 unit and integration tests covering all BIST Quant engines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bist_bot.api.app import create_app
from bist_bot.backtest.engine import run_backtest
from bist_bot.backtest.portfolio_engine import run_portfolio_backtest, run_walk_forward
from bist_bot.brokers import (
    AlgolabBrokerAdapter,
    IdealDataBridgeAdapter,
    MatriksBridgeAdapter,
    OrderRequest,
    get_broker_adapter,
    list_broker_statuses,
)
from bist_bot.config import BotConfig
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.data.fundamentals import FundamentalProfile, FundamentalProvider, evaluate_bist_safety_guard
from bist_bot.data.kap_news import score_headline_text
from bist_bot.indicators.technical import compute_indicators, detect_support_resistance
from bist_bot.ml.meta_labeler import evaluate_meta_probability
from bist_bot.notifications.telegram_bot import InteractiveTelegramBot
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.reporting.eod_report import build_eod_report, signals_to_csv
from bist_bot.risk.portfolio_risk import (
    RebalanceAction,
    RebalancePlan,
    check_correlation_guard,
    compute_correlation_matrix,
    generate_portfolio_rebalance_plan,
    run_monte_carlo,
)
from bist_bot.settings_store import SettingsStore
from bist_bot.strategy.mean_reversion import score_mean_reversion
from bist_bot.strategy.regime import evaluate_market_regime
from bist_bot.strategy.scoring import scan_universe_full
from bist_bot.strategy.usd_analysis import compute_usd_analysis
from bist_bot.universe import BIST_STOCKS, get_universe, search_stocks


def _make_trend_df(direction: float = 0.004, bars: int = 260, start_price: float = 100.0) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=bars, freq="B")
    rng = np.random.default_rng(42)
    rets = direction + rng.normal(0.0, 0.006, size=bars)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = start_price
    high = np.maximum(open_, close) * 1.008
    low = np.minimum(open_, close) * 0.992
    vol = np.full(bars, 10_000_000, dtype=np.int64)
    vol[-1] = 22_000_000
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_sector_pair_alpha_engine():
    from bist_bot.strategy.pair_alpha import calculate_sector_medians, enrich_items_with_pair_alpha
    items = [
        {"symbol": "THYAO", "sector": "Havacılık", "pe_ratio": 5.0, "pb_ratio": 1.1, "perf_1m_pct": 10.0},
        {"symbol": "PGSUS", "sector": "Havacılık", "pe_ratio": 12.0, "pb_ratio": 2.5, "perf_1m_pct": -2.0},
        {"symbol": "GARAN", "sector": "Bankacılık", "pe_ratio": 4.0, "pb_ratio": 0.9, "perf_1m_pct": 5.0},
    ]
    medians = calculate_sector_medians(items)
    assert medians["Havacılık"]["pe_median"] == 8.5
    assert medians["Havacılık"]["perf_1m_median"] == 4.0

    enriched = enrich_items_with_pair_alpha(items)
    thyao = next(x for x in enriched if x["symbol"] == "THYAO")
    assert thyao["pair_alpha"]["signal"] == "SECTOR_LEAD"
    assert thyao["rel_strength_1m"] == 6.0


def test_scoring_mtf_confluence_integration():
    from bist_bot.strategy.scoring import score_symbol
    from bist_bot.data.demo_provider import DemoMarketDataProvider
    prov = DemoMarketDataProvider()
    df_1d = prov.get_ohlcv("THYAO", timeframe="1d").df
    df_4h = prov.get_ohlcv("THYAO", timeframe="4h").df
    rep = score_symbol("THYAO", df_1d, df_4h=df_4h)
    assert rep.mtf_confirmation is not None
    assert "confluence" in rep.mtf_confirmation


def test_gap_and_volume_breakout_and_mtf_radar():
    from bist_bot.indicators.technical import detect_opening_gap, detect_volume_breakout
    from bist_bot.strategy.gap_mtf_radar import calculate_mtf_confluence, scan_gap_mtf_radar

    df_gap = _make_trend_df(direction=0.0, bars=30, start_price=100.0)
    df_gap.iloc[-1, df_gap.columns.get_loc("Open")] = 105.0
    df_gap.iloc[-1, df_gap.columns.get_loc("Low")] = 104.0
    df_gap.iloc[-1, df_gap.columns.get_loc("Close")] = 106.0
    df_gap.iloc[-1, df_gap.columns.get_loc("Volume")] = 25_000_000
    gap = detect_opening_gap(df_gap, min_gap_pct=0.5)
    assert gap["has_gap"] is True
    assert gap["gap_direction"] == "UP"
    assert gap["gap_pct"] > 4.0
    assert gap["gap_filled"] is False
    assert gap["volume_support"] is True

    df_bo = _make_trend_df(direction=0.0, bars=30, start_price=100.0)
    high_max = float(df_bo["High"].iloc[-21:-1].max())
    df_bo.iloc[-1, df_bo.columns.get_loc("Close")] = high_max * 1.03
    df_bo.iloc[-1, df_bo.columns.get_loc("Volume")] = 30_000_000
    bo = detect_volume_breakout(df_bo, lookback=20)
    assert bo["is_breakout"] is True
    assert bo["direction"] == "BULLISH"
    assert bo["confirmed"] is True

    df_1d = _make_trend_df(direction=0.005, bars=60, start_price=100.0)
    df_4h = _make_trend_df(direction=0.004, bars=60, start_price=100.0)
    mtf = calculate_mtf_confluence(df_1d, df_4h)
    assert mtf["confluence_score"] >= 60.0
    assert "alignment" in mtf
    assert "timeframes" in mtf

    sample_items = [
        {"symbol": "THYAO", "name": "THY", "sector": "Havacılık", "price": 310.0, "open": 316.0, "change_pct": 2.5, "rvol": 1.6, "composite_score": 45.0},
        {"symbol": "GARAN", "name": "Garanti", "sector": "Bankacılık", "price": 110.0, "open": 110.2, "change_pct": 0.5, "rvol": 0.9, "composite_score": 15.0},
    ]
    radar = scan_gap_mtf_radar(sample_items, min_gap_pct=0.5)
    assert len(radar) >= 1
    assert radar[0]["symbol"] == "THYAO"
    assert radar[0]["gap_direction"] == "UP"


def test_api_radar_mtf_gaps_endpoint(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "radar.db", cache_db_path=tmp_path / "radar_cache.db")
    client = TestClient(create_app(config=cfg))
    resp = client.get("/api/radar/mtf-gaps?demo=true&min_gap=0.3&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "total_candidates" in data
    assert "market_open" in data


def test_smart_money_accumulation_detector():
    from bist_bot.indicators.technical import compute_indicators, detect_smart_money_accumulation
    df = _make_trend_df(direction=0.005, bars=100, start_price=50.0)
    ind = compute_indicators(df)
    assert "SmartMoney_Score" in ind.columns
    sm = detect_smart_money_accumulation(df)
    assert "score" in sm and "is_accumulating" in sm and "signal" in sm
    assert isinstance(sm["reasons"], list)


def test_complete_bist_universe_catalog():
    assert len(BIST_STOCKS) >= 500
    assert len(get_universe("bist30")) == 30
    assert len(get_universe("bist100")) == 100
    assert len(get_universe("bist_tum")) >= 500
    matches = search_stocks("THY")
    assert any(s.symbol == "THYAO" for s in matches)


def test_usd_analysis_and_inflation_illusion():
    # Stock up ~15% in TRY over 60d while USDTRY climbs ~35% -> inflation illusion!
    stock = _make_trend_df(direction=0.0025, bars=120, start_price=100.0)
    usdtry = _make_trend_df(direction=0.0055, bars=120, start_price=35.0)
    usd = compute_usd_analysis(stock, usdtry)
    assert usd is not None
    assert usd.price_usd > 0
    assert usd.inflation_illusion is True


def test_mean_reversion_and_ml_meta_labeling():
    # Sharp selloff triggers oversold mean-reversion
    down_df = _make_trend_df(direction=-0.015, bars=100, start_price=100.0)
    ind = compute_indicators(down_df)
    mr = score_mean_reversion(ind, idx=-1)
    assert mr.score >= 30.0
    assert mr.target_mean_price > float(down_df["Close"].iloc[-1])

    # ML Triple-Barrier Meta-Labeler
    prov = DemoMarketDataProvider()
    df = prov.get_ohlcv("THYAO", timeframe="1d").df
    bench = prov.get_benchmark(timeframe="1d").df
    ml = evaluate_meta_probability("THYAO", df, benchmark_df=bench)
    assert 0.0 <= ml.win_probability_pct <= 100.0
    assert ml.samples_trained > 100
    assert len(ml.top_features) == 4


def test_correlation_guard_and_monte_carlo():
    base = _make_trend_df(direction=0.002, bars=120, start_price=100.0)
    clone = base.copy()
    clone["Close"] = base["Close"] * 1.5
    mat = compute_correlation_matrix({"A": base, "B": clone}, window=60)
    assert mat["A"]["B"] > 0.95

    guard = check_correlation_guard("B", ["A"], {"A": base, "B": clone}, threshold=0.78)
    assert guard.passed is False
    assert guard.most_correlated_with == "A"

    fake_trades = [{"pnl_try": 15000.0}, {"pnl_try": -6000.0}, {"pnl_try": 18000.0}, {"pnl_try": -5000.0}, {"pnl_try": 12000.0}] * 4
    mc = run_monte_carlo(fake_trades, initial_capital=250_000.0, simulations=500)
    assert mc.simulations == 500
    assert mc.prob_profit_pct > 70.0
    assert mc.p95_worst_max_dd_pct <= 0.0

    from bist_bot.risk.viop_hedge import VIOPHedgingEngine
    from bist_bot.strategy.regime import MarketRegime
    engine = VIOPHedgingEngine()
    pos = [{"symbol": "THYAO", "shares": 100, "last_price": 300.0}]
    df = _make_trend_df(direction=0.002, bars=100)
    reg = MarketRegime(state="BEAR", label_tr="Ayı", score=-50, xu100_close=10000, xu100_change_pct=-2, ema21=10500, ema50=11000, ema200=11500, rsi=30, adx=35, supertrend_bullish=False, risk_multiplier=0.35, min_buy_score=60, summary_tr="", as_of="", vol_regime="HIGH_VOL")
    rec = engine.get_recommendation(pos, 250000, reg, 11000, {"THYAO": df}, df)
    assert rec.required_contracts > 0
    assert rec.hedge_ratio >= 0.8


def test_portfolio_rebalancer_sector_and_correlation_plan(tmp_path: Path):
    base_df = _make_trend_df(direction=0.002, bars=80, start_price=100.0)
    clone_df = base_df.copy()
    clone_df["Close"] = base_df["Close"] * 1.05

    positions = [
        {"symbol": "AKBNK", "sector": "Finans & Bankacılık", "shares": 500, "last_price": 60.0, "market_value": 30000.0},
        {"symbol": "GARAN", "sector": "Finans & Bankacılık", "shares": 300, "last_price": 100.0, "market_value": 30000.0},
        {"symbol": "THYAO", "sector": "Havacılık", "shares": 50, "last_price": 300.0, "market_value": 15000.0},
    ]
    ohlcv_map = {"AKBNK": base_df, "GARAN": clone_df, "THYAO": base_df}

    plan = generate_portfolio_rebalance_plan(
        positions=positions,
        total_equity=100_000.0,
        cash=25_000.0,
        ohlcv_map=ohlcv_map,
        max_sector_pct=30.0,
        correlation_threshold=0.75,
    )
    assert plan.rebalance_needed is True
    assert plan.risk_level in ("HIGH", "CRITICAL")
    assert plan.total_freed_cash_try > 0
    assert len(plan.overconcentrated_sectors) == 1
    assert plan.overconcentrated_sectors[0]["sector"] == "Finans & Bankacılık"
    assert len(plan.high_correlation_pairs) >= 1
    assert any(a.reduce_shares > 0 and a.freed_cash_try > 0 for a in plan.actions)
    dict_plan = plan.to_dict()
    assert "shares_to_sell" in dict_plan["actions"][0]
    assert "target_weight" in dict_plan["actions"][0]
    assert "rebalance_reason" in dict_plan["actions"][0]

    pf = PaperPortfolio(db_path=tmp_path / "reb.db")
    pf.buy("GARAN", shares=100, price=100.0, stop_loss=90.0, tp1=115.0, tp2=130.0, chat_id="reb_u")
    ana = pf.analyze_rebalance_needs(chat_id="reb_u", ohlcv_map=ohlcv_map, max_sector_pct=1.0)
    assert "rebalance_needed" in ana
    assert "actions" in ana

    cfg = BotConfig(db_path=tmp_path / "api_reb.db", cache_db_path=tmp_path / "cache_reb.db")
    client = TestClient(create_app(config=cfg))
    client.post(
        "/api/portfolio/buy",
        json={"symbol": "GARAN", "shares": 100, "price": 100.0, "stop_loss": 90.0, "tp1": 115.0, "tp2": 130.0, "chat_id": "api_user"},
    )
    resp = client.get("/api/paper/rebalance-plan?chat_id=api_user&demo=true&max_sector_pct=1.0")
    assert resp.status_code == 200
    res_j = resp.json()
    assert "rebalance_needed" in res_j
    assert "total_freed_cash_try" in res_j

    doc_resp = client.get("/api/portfolio/doctor?chat_id=api_user&demo=true")
    assert doc_resp.status_code == 200
    assert "rebalance_plan" in doc_resp.json()


def test_dual_strategy_ppf_portfolio_backtest_and_walk_forward():
    prov = DemoMarketDataProvider()
    bench = prov.get_benchmark(timeframe="1d").df
    raw = prov.get_many_ohlcv(["THYAO", "ASELS", "TUPRS", "GARAN", "BIMAS", "KCHOL"], timeframe="1d")
    df_map = {k: v.df for k, v in raw.items()}

    pbt = run_portfolio_backtest(
        df_map, bench, universe_name="quick6", initial_capital=250_000.0,
        max_positions=4, annual_ppf_rate_pct=42.0, enable_mean_reversion=True,
    )
    assert pbt.ppf_interest_earned_try > 0
    assert "prob_profit_pct" in pbt.monte_carlo

    wf = run_walk_forward("THYAO", df_map["THYAO"], benchmark_df=bench, n_folds=3)
    assert wf.folds_count >= 2


def test_kap_scoring_eod_report_and_csv(tmp_path: Path):
    pts_pos, sent_pos, _, vbts_pos = score_headline_text("ASELS yeni iş ilişkisi ve 150 milyon dolarlık sözleşme imzaladı")
    assert sent_pos == "POSITIVE" and pts_pos > 15 and vbts_pos is False

    pts_neg, sent_neg, _, vbts_neg = score_headline_text("XYZ hissesine VBTS kapsamında brüt takas tedbiri getirildi")
    assert sent_neg == "NEGATIVE" and vbts_neg is True

    prov = DemoMarketDataProvider()
    pf = PaperPortfolio(db_path=tmp_path / "eod.db")
    eod = build_eod_report(prov, pf, universe="quick")
    assert "Gün Sonu Raporu" in eod["telegram_html"]

    _, _, reps = scan_universe_full(prov, universe_name="quick")
    csv_text = signals_to_csv(reps)
    assert "Sembol;Şirket;Sektör" in csv_text


def test_piotroski_balance_sheet_quality_and_value_trap(tmp_path: Path):
    from bist_bot.data.fundamentals import FundamentalProfile, FundamentalProvider, compute_piotroski_balance_sheet_score, detect_inflation_value_trap
    prov = FundamentalProvider(config=BotConfig(db_path=tmp_path / "p_db.db", cache_db_path=tmp_path / "p_cache.db"))
    prof = FundamentalProfile(symbol="THYAO", pe_ratio=6.5, pb_ratio=1.1, roe_pct=28.0, roa_pct=12.0, operating_margin_pct=18.5, revenue_growth_pct=35.0, earnings_growth_pct=42.0, debt_to_equity=45.0, dividend_yield_pct=3.2)
    res = compute_piotroski_balance_sheet_score(prof)
    assert res["balance_sheet_quality_score"] >= 75.0
    assert res["quality_grade"] in ("A", "B")
    assert res["piotroski_like_score"] >= 7
    assert "positive_roa_roe" in res["piotroski_breakdown"]
    vt = detect_inflation_value_trap(prof, usd_analysis={"inflation_illusion": False})
    assert vt["is_trap"] is False
    client = TestClient(create_app(config=BotConfig(db_path=tmp_path / "api_p.db", cache_db_path=tmp_path / "cache_p.db")))
    resp = client.get("/api/fundamentals/THYAO").json()
    assert "piotroski_score" in resp and "piotroski_breakdown" in resp


def test_epic8_fundamental_quality_and_inflation_value_trap(tmp_path: Path):
    from bist_bot.ai_analyst import _build_quant_narrative, generate_ai_stock_brief
    from bist_bot.data.fundamentals import compute_fundamental_quality, detect_inflation_value_trap
    from bist_bot.strategy.scoring import score_symbol

    prov = FundamentalProvider(config=BotConfig(db_path=tmp_path / "fq.db", cache_db_path=tmp_path / "fqc.db"))

    # 1. High-quality company
    high_q = prov._score_profile(
        FundamentalProfile(
            symbol="KCHOL",
            pe_ratio=7.5,
            pb_ratio=1.1,
            roe_pct=34.0,
            revenue_growth_pct=48.0,
            earnings_growth_pct=55.0,
            debt_to_equity=38.0,
            dividend_yield_pct=4.8,
            source="test",
        )
    )
    assert high_q.piotroski_like_score >= 8
    assert high_q.balance_sheet_quality_score >= 80.0
    assert high_q.quality_grade == "A"
    assert set(high_q.pillar_scores.keys()) == {"profitability", "leverage_liquidity", "dividend_yield", "valuation"}
    assert high_q.inflation_value_trap["is_trap"] is False
    assert high_q.inflation_value_trap["severity"] == "NONE"

    # 2. Leveraged weak balance sheet
    weak_q = prov._score_profile(
        FundamentalProfile(
            symbol="WEAK",
            pe_ratio=-8.0,
            pb_ratio=5.8,
            roe_pct=-12.0,
            revenue_growth_pct=-15.0,
            earnings_growth_pct=-40.0,
            debt_to_equity=310.0,
            dividend_yield_pct=0.0,
            source="test",
        )
    )
    assert weak_q.piotroski_like_score <= 1
    assert weak_q.balance_sheet_quality_score < 35.0
    assert weak_q.quality_grade == "F"

    # 3. Missing data tolerance
    missing_q = compute_fundamental_quality(FundamentalProfile(symbol="EMPTY", source="unavailable"))
    assert 0.0 <= missing_q["balance_sheet_quality_score"] <= 100.0
    assert missing_q["quality_grade"] in ("A", "B", "C", "D", "F")
    missing_trap = detect_inflation_value_trap(FundamentalProfile(symbol="EMPTY", source="unavailable"))
    assert missing_trap["is_trap"] is False

    # 4. Inflation-adjusted value trap
    trap_prof = prov._score_profile(
        FundamentalProfile(
            symbol="TRAP",
            pe_ratio=5.2,
            pb_ratio=0.75,
            roe_pct=6.0,
            revenue_growth_pct=4.0,
            earnings_growth_pct=-18.0,
            debt_to_equity=210.0,
            dividend_yield_pct=0.0,
            source="test",
        )
    )
    trap_res = detect_inflation_value_trap(
        trap_prof,
        usd_analysis={"inflation_illusion": True, "change_60d_usd_pct": -9.5},
    )
    assert trap_res["is_trap"] is True
    assert trap_res["severity"] == "HIGH"
    assert len(trap_res["reasons"]) >= 2

    # 5. Scoring + AI Analyst + API integration
    df = _make_trend_df(direction=0.003, bars=120, start_price=100.0)
    rep = score_symbol(
        "TRAP",
        df,
        fundamental_profile=trap_prof,
        usd_analysis={"inflation_illusion": True, "change_60d_usd_pct": -9.5},
    )
    assert rep.fundamental_quality is not None
    assert rep.value_trap is not None and rep.value_trap["is_trap"] is True
    assert any("değer tuzağı" in w.lower() for w in rep.warnings)

    narrative = _build_quant_narrative(rep.to_dict())
    joined = " ".join(narrative["summary_bullets"])
    assert "Bilanço Kalite Skoru" in joined
    assert "Değer Tuzağı" in joined

    brief = generate_ai_stock_brief(rep.to_dict())
    assert "summary_bullets" in brief

    cfg = BotConfig(db_path=tmp_path / "api_e8.db", cache_db_path=tmp_path / "cache_e8.db")
    client = TestClient(create_app(config=cfg))
    f_resp = client.get("/api/fundamentals/THYAO").json()
    assert "fundamental_quality" in f_resp and "value_trap" in f_resp
    a_resp = client.get("/api/analyze/THYAO?demo=true&include_kap=false").json()
    assert "fundamental_quality" in a_resp["report"]
    assert "value_trap" in a_resp["report"]


def test_vbts_fundamentals_settings_brokers_and_telegram(tmp_path: Path):
    df = _make_trend_df(direction=0.0, bars=60, start_price=20.0)
    df.iloc[-3, df.columns.get_loc("Close")] = df.iloc[-4]["Close"] * 1.098
    df.iloc[-2, df.columns.get_loc("Close")] = df.iloc[-3]["Close"] * 1.098
    guard = evaluate_bist_safety_guard(df)
    assert guard.vbts_risk is True

    fp = FundamentalProvider()._score_profile(FundamentalProfile("T", pe_ratio=8.0, pb_ratio=1.2, roe_pct=30.0, source="t"))
    assert fp.grade == "A"

    store = SettingsStore(db_path=tmp_path / "s.db")
    assert store.save({"risk_per_trade_pct": 2.0}).risk_per_trade_pct == 2.0

    req = OrderRequest(symbol="THYAO", side="BUY", shares=50, price=310.0)
    assert AlgolabBrokerAdapter(live_enabled=False).place_order(req).broker == "algolab_dry_run"
    assert MatriksBridgeAdapter(tmp_path / "m").place_order(req).accepted is True
    assert IdealDataBridgeAdapter(tmp_path / "i").place_order(req).accepted is True
    assert len(list_broker_statuses()) == 4 and get_broker_adapter("paper") is not None

    bot = InteractiveTelegramBot(DemoMarketDataProvider(), PaperPortfolio(tmp_path / "p.db"), store)
    assert "XU100" in bot.handle_command("/rejim")


def test_fastapi_v3_endpoints_demo_mode(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "api_v3.db", cache_db_path=tmp_path / "cache_v3.db")
    client = TestClient(create_app(config=cfg))

    h = client.get("/api/health").json()
    assert h["version"] == "3.5.0" and h["universe_size"] >= 640

    u = client.get("/api/universe?q=THY").json()
    assert u["total_catalog"] >= 640 and any(s["symbol"] == "THYAO" for s in u["stocks"])

    an = client.get("/api/analyze/THYAO?demo=true&include_kap=false").json()
    assert "ml_meta" in an["report"] and "mean_reversion" in an["report"]

    mc = client.post("/api/backtest/monte-carlo", json={"symbol": "THYAO", "simulations": 200, "demo": True})
    assert mc.status_code == 200 and mc.json()["monte_carlo"]["simulations"] == 200

    cor = client.get("/api/correlation?symbols=THYAO,ASELS,TUPRS&candidate=GARAN&demo=true")
    assert cor.status_code == 200 and "matrix" in cor.json()

    wh = client.post("/api/webhooks/tradingview", json={"symbol": "THYAO", "action": "BUY", "strategy": "PineTest", "auto_paper_trade": True, "notify_telegram": False, "demo": True})
    assert wh.status_code == 200 and wh.json()["accepted"] is True

    eod = client.get("/api/report/eod?universe=quick&demo=true")
    assert eod.status_code == 200 and "telegram_html" in eod.json()

    csv_resp = client.get("/api/export/signals.csv?universe=quick&demo=true")
    assert csv_resp.status_code == 200 and "Sembol;Şirket" in csv_resp.text


def test_brand_logo_svg_endpoint_and_html(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "brand.db", cache_db_path=tmp_path / "brand_cache.db")
    client = TestClient(create_app(config=cfg))

    res = client.get("/api/brand/logo.svg")
    assert res.status_code == 200
    assert "image/svg+xml" in res.headers.get("content-type", "")
    assert "<svg" in res.text and "bqGrad" in res.text

    index_path = Path(__file__).resolve().parent.parent / "bist_bot" / "web" / "index.html"
    if index_path.exists():
        html_content = index_path.read_text(encoding="utf-8")
        assert "bq-logo-svg" in html_content


def test_global_macro_api_and_regime_enrichment(tmp_path: Path):
    from bist_bot.strategy.regime import evaluate_global_risk_appetite

    cfg = BotConfig(db_path=tmp_path / "macro.db", cache_db_path=tmp_path / "macro_cache.db")
    client = TestClient(create_app(config=cfg))

    macro_resp = client.get("/api/macro?demo=true")
    assert macro_resp.status_code == 200
    macro = macro_resp.json()
    assert len(macro["items"]) == 7
    ids = {x["id"] for x in macro["items"]}
    assert ids == {"xu100", "usdtry", "sp500", "vix", "dxy", "gold", "brent"}
    assert macro["risk_appetite"]["state"] in {"RISK_ON", "NEUTRAL", "RISK_OFF"}
    assert macro["risk_appetite"]["label_tr"]

    reg_resp = client.get("/api/regime?demo=true")
    assert reg_resp.status_code == 200
    reg = reg_resp.json()
    assert "regime" in reg and "global_macro" in reg
    assert len(reg["global_macro"]["items"]) == 7

    risk_on = evaluate_global_risk_appetite(
        {"vix": {"price": 14.0, "change_pct": -3.0}, "sp500": {"change_pct": 0.9}, "dxy": {"change_pct": -0.4}}
    )
    assert risk_on["state"] == "RISK_ON" and risk_on["tone"] == "bull"

    risk_off = evaluate_global_risk_appetite(
        {"vix": {"price": 31.0, "change_pct": 8.0}, "sp500": {"change_pct": -1.2}, "dxy": {"change_pct": 0.7}}
    )
    assert risk_off["state"] == "RISK_OFF" and risk_off["tone"] == "bear"


def test_cross_sectional_ranker_winsorization_and_ensemble():
    from bist_bot.ml.cross_sectional_ranker import (
        DEFAULT_FACTOR_WEIGHTS,
        build_cross_sectional_leaderboard,
        compute_cross_sectional_zscores,
        compute_percentile_ranks,
        enrich_items_with_cross_sectional_alpha,
        winsorize_array,
    )

    raw_outliers = np.array([-500.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1000.0])
    wins = winsorize_array(raw_outliers, lower_q=0.10, upper_q=0.90)
    assert wins.max() < 100.0 and wins.min() > -100.0

    z_arr = compute_cross_sectional_zscores(raw_outliers, lower_q=0.10, upper_q=0.90)
    assert float(np.max(np.abs(z_arr))) <= 3.0

    pct_arr = compute_percentile_ranks([10.0, 20.0, 20.0, 30.0])
    assert pct_arr[0] == 0.0 and pct_arr[-1] == 100.0
    assert pct_arr[1] == pct_arr[2]

    items = []
    for idx in range(10):
        items.append({
            "symbol": f"STK{idx}",
            "sector": "Sanayi" if idx % 2 == 0 else "Bankacılık",
            "price": 50.0 + idx,
            "change_pct": -2.0 + idx * 0.6,
            "perf_1w_pct": -3.0 + idx * 1.1,
            "perf_1m_pct": -6.0 + idx * 2.5,
            "perf_3m_pct": -10.0 + idx * 4.0,
            "rel_strength_1m": -4.0 + idx * 2.0,
            "rsi": 35.0 + idx * 3.5,
            "rvol": 0.7 + idx * 0.25,
            "smart_money_score": 35.0 + idx * 5.0,
            "turnover_try": 5_000_000.0 * (idx + 1),
            "trade_plan": {"stop_distance_pct": 6.5 - idx * 0.45},
            "fund_score": 30.0 + idx * 6.5,
            "pe_ratio": 22.0 - idx * 1.6,
            "pb_ratio": 3.2 - idx * 0.22,
            "roe_pct": 5.0 + idx * 3.5,
            "composite_score": -20.0 + idx * 8.0,
        })

    enriched = enrich_items_with_cross_sectional_alpha(items)
    assert len(enriched) == 10
    top_item = next(x for x in enriched if x["symbol"] == "STK9")
    bot_item = next(x for x in enriched if x["symbol"] == "STK0")
    assert top_item["cross_alpha_rank"] == 1
    assert top_item["alpha_decile"] == "Q1"
    assert top_item["cross_alpha_score"] > 80.0
    assert bot_item["cross_alpha_rank"] == 10
    assert bot_item["alpha_decile"] == "Q10"
    assert set(top_item["cross_alpha_zscores"].keys()) == set(DEFAULT_FACTOR_WEIGHTS.keys())
    assert set(top_item["cross_alpha_percentiles"].keys()) == set(DEFAULT_FACTOR_WEIGHTS.keys())
    assert top_item["alpha_factor_label_tr"]

    lb = build_cross_sectional_leaderboard(enriched, limit=5, factor="momentum", decile="ALL")
    assert len(lb["leaders"]) == 5
    assert set(lb["factor_leaders"].keys()) == set(DEFAULT_FACTOR_WEIGHTS.keys())
    assert abs(sum(lb["factor_weights"].values()) - 1.0) < 1e-6

    assert enrich_items_with_cross_sectional_alpha([]) == []
    single = enrich_items_with_cross_sectional_alpha([{"symbol": "SOLO", "rsi": 55.0}])
    assert single[0]["cross_alpha_score"] == 50.0 and single[0]["alpha_decile"] == "Q5"


def test_meta_labeler_and_alpha_engine_cross_sectional_integration():
    from bist_bot.alpha_engine import _classify_stage1_candidate
    from bist_bot.ml.meta_labeler import calibrate_meta_with_cross_sectional

    cal_hi = calibrate_meta_with_cross_sectional(55.0, cross_alpha_score=92.0, alpha_decile="Q1", oos_auc=0.58)
    cal_lo = calibrate_meta_with_cross_sectional(55.0, cross_alpha_score=8.0, alpha_decile="Q10", oos_auc=0.58)
    assert cal_hi["calibrated_prob_pct"] > 55.0
    assert cal_lo["calibrated_prob_pct"] < 55.0
    assert 5.0 <= cal_lo["calibrated_prob_pct"] <= cal_hi["calibrated_prob_pct"] <= 95.0

    prov = DemoMarketDataProvider()
    df = prov.get_ohlcv("THYAO", timeframe="1d").df
    bench = prov.get_benchmark(timeframe="1d").df
    ml_hi = evaluate_meta_probability("THYAO", df, benchmark_df=bench, cross_alpha_score=95.0, alpha_decile="Q1")
    ml_lo = evaluate_meta_probability("THYAO", df, benchmark_df=bench, cross_alpha_score=5.0, alpha_decile="Q10")
    assert ml_hi.win_probability_pct > ml_lo.win_probability_pct
    assert ml_hi.cross_alpha_score == 95.0 and ml_hi.alpha_decile == "Q1"

    base_cand = {
        "symbol": "THYAO",
        "submarket": "STARS",
        "sector": "Havacılık",
        "turnover_try": 50_000_000.0,
        "composite_score": 40.0,
        "rsi": 58.0,
        "rvol": 1.6,
        "change_pct": 2.1,
        "perf_1m_pct": 8.0,
        "fund_grade": "A",
        "is_bist100": True,
        "safety_risk": False,
        "inflation_illusion": False,
    }
    c_hi = {**base_cand, "cross_alpha_score": 92.0, "alpha_decile": "Q1"}
    c_lo = {**base_cand, "cross_alpha_score": 15.0, "alpha_decile": "Q9"}
    s1_hi, _, notes_hi = _classify_stage1_candidate(c_hi, {"Havacılık"}, {})
    s1_lo, _, _ = _classify_stage1_candidate(c_lo, {"Havacılık"}, {})
    assert s1_hi > s1_lo
    assert any("Kesitsel Alpha" in n for n in notes_hi)


def test_api_cross_sectional_alpha_and_screener_enrichment(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "cs.db", cache_db_path=tmp_path / "cs_cache.db")
    client = TestClient(create_app(config=cfg))

    scr = client.get("/api/screener/all?demo=true")
    assert scr.status_code == 200
    scr_j = scr.json()
    assert "cross_sectional_leaders" in scr_j and len(scr_j["cross_sectional_leaders"]) > 0
    first_item = scr_j["items"][0]
    assert "cross_alpha_score" in first_item
    assert "alpha_decile" in first_item
    assert "cross_alpha_rank" in first_item
    assert "alpha_factor_label_tr" in first_item

    cs_resp = client.get("/api/ml/cross-sectional-alpha?demo=true&limit=15")
    assert cs_resp.status_code == 200
    cs_j = cs_resp.json()
    leaders = cs_j["leaders"]
    assert len(leaders) == 15
    scores = [x["cross_alpha_score"] for x in leaders]
    assert scores == sorted(scores, reverse=True)
    assert set(cs_j["factor_leaders"].keys()) == {
        "momentum", "relative_strength", "volume_flow", "low_volatility", "quality_value"
    }
    assert "Q1" in cs_j["decile_summary"]

    q1_resp = client.get("/api/ml/cross-sectional-alpha?demo=true&factor=momentum&decile=Q1&limit=10")
    assert q1_resp.status_code == 200
    q1_j = q1_resp.json()
    assert len(q1_j["leaders"]) > 0
    assert all(x["alpha_decile"] == "Q1" for x in q1_j["leaders"])


def test_epic10_dom_ids_and_preset_controls():
    import re

    web_dir = Path(__file__).resolve().parent.parent / "bist_bot" / "web"
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    js = (web_dir / "app.js").read_text(encoding="utf-8")

    found_ids = re.findall(r'id="([^"]+)"', html)
    assert len(found_ids) == len(set(found_ids)), "Duplicate DOM IDs found in index.html"

    required_ids = [
        "bootOverlay", "hdr-ver", "hdr-count", "view-market", "m-xu", "m-xu-chg",
        "m-regime", "m-fx", "m-gauge", "q-search", "filter-drawer", "f-market",
        "macro-strip", "macro-risk-badge", "macro-xu100", "macro-usdtry",
        "macro-sp500", "macro-vix", "macro-dxy", "macro-gold", "macro-brent",
        "terminal-preset-bar", "preset-btn-all", "preset-btn-smart",
        "preset-btn-leaders", "preset-btn-dividend", "view-mode-switch",
    ]
    for rid in required_ids:
        assert rid in found_ids, f"Missing DOM ID: {rid}"

    for fn_name in (
        "renderGlobalMacroStrip",
        "applyInstitutionalPresetItems",
        "setInstitutionalPreset",
        "setTerminalViewMode",
    ):
        assert fn_name in js


def test_all_bist_649_screener_and_submarkets(tmp_path: Path):
    assert len(BIST_STOCKS) >= 640
    syms = {s.symbol for s in BIST_STOCKS}
    for req_sym in ("ISGSY", "ALTIN", "ZGOLD", "KONTR", "THYAO"):
        assert req_sym in syms

    for seg in ("yildiz", "ana", "alt", "yip", "byf"):
        assert len(get_universe(seg)) > 0

    cfg = BotConfig(db_path=tmp_path / "scr.db", cache_db_path=tmp_path / "scr_cache.db")
    client = TestClient(create_app(config=cfg))

    scr = client.get("/api/screener/all?demo=true").json()
    assert scr["total_catalog"] >= 640
    assert scr["total_count"] >= 640
    assert len(scr["items"]) >= 640
    assert "full_breadth" in scr and scr["full_breadth"]["total"] >= 640
    assert len(scr["sectors"]) >= 10
    assert scr["counts"]["TOTAL"] >= 640

    stars_scr = client.get("/api/screener/all?market=STARS&demo=true").json()
    assert len(stars_scr["items"]) > 50
    assert all(x["submarket"] == "STARS" for x in stars_scr["items"])

    csv_all = client.get("/api/export/signals.csv?universe=bist_tum&demo=true")
    assert csv_all.status_code == 200
    lines = [ln for ln in csv_all.text.splitlines() if ln.strip()]
    assert len(lines) >= 640


def test_telegram_webhook_and_notify_scan_cli(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "topsecret123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "2017203106")
    monkeypatch.setenv("TELEGRAM_PUBLIC_MODE", "false")
    cfg = BotConfig(
        db_path=tmp_path / "wh.db",
        cache_db_path=tmp_path / "wh_cache.db",
        telegram_chat_id="2017203106",
    )
    client = TestClient(create_app(config=cfg))

    sample_update = {
        "update_id": 1001,
        "message": {"chat": {"id": 2017203106}, "text": "/tum"},
    }

    # Wrong secret header -> 403
    bad = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json=sample_update,
        headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
    )
    assert bad.status_code == 403

    # Private mode: unauthorized chat_id -> rejected safely
    unauth = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json={"update_id": 1002, "message": {"chat": {"id": 999999}, "text": "/tum"}},
        headers={"X-Telegram-Bot-Api-Secret-Token": "topsecret123"},
    )
    assert unauth.status_code == 200
    assert unauth.json()["handled"] is False
    assert unauth.json()["reason"] == "unauthorized_chat"

    # Authorized chat_id + valid secret -> executes /tum across 649 instruments
    ok = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json=sample_update,
        headers={"X-Telegram-Bot-Api-Secret-Token": "topsecret123"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["handled"] is True
    assert "TÜM BIST CANLI TARAMA" in body["reply_html"]

    # Public mode: friends can use /tum, but /al is locked to admin only!
    monkeypatch.setenv("TELEGRAM_PUBLIC_MODE", "true")
    pub_ok = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json={"update_id": 1003, "message": {"chat": {"id": 999999}, "text": "/tum"}},
        headers={"X-Telegram-Bot-Api-Secret-Token": "topsecret123"},
    )
    assert pub_ok.status_code == 200
    assert pub_ok.json()["handled"] is True
    assert "TÜM BIST CANLI TARAMA" in pub_ok.json()["reply_html"]

    pub_buy_blocked = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json={"update_id": 1004, "message": {"chat": {"id": 999999}, "text": "/al THYAO 10"}},
        headers={"X-Telegram-Bot-Api-Secret-Token": "topsecret123"},
    )
    assert pub_buy_blocked.status_code == 200
    assert "yalnızca bot yöneticisine açıktır" in pub_buy_blocked.json()["reply_html"]

    # CLI notify-scan dry-run test
    from bist_bot.cli import main as cli_main
    assert cli_main(["notify-scan", "--mode", "intraday", "--demo", "--dry-run"]) == 0
    assert cli_main(["notify-scan", "--mode", "eod", "--demo", "--dry-run"]) == 0


def test_live_ticks_quote_and_mtf_patching(tmp_path: Path, monkeypatch):
    from bist_bot.data.bist_screener import AllBistScreener

    cfg = BotConfig(db_path=tmp_path / "live.db", cache_db_path=tmp_path / "live_cache.db")
    client = TestClient(create_app(config=cfg))

    ticks = client.get("/api/screener/ticks?demo=true").json()
    assert ticks["total_count"] >= 640
    assert "THYAO" in ticks["ticks"] and len(ticks["ticks"]["THYAO"]) == 8
    assert "market_open" in ticks

    q = client.get("/api/quote/THYAO?demo=true").json()
    assert q["symbol"] == "THYAO" and q["price"] > 0 and "trade_plan" in q

    # Unit check live bar patching across 1d, 4h, 1wk and macro patching
    scr = AllBistScreener(config=cfg)
    monkeypatch.setattr(
        scr,
        "get_live_bar",
        lambda sym, force_refresh=False: {
            "symbol": sym, "open": 310.0, "high": 315.0, "low": 308.0, "close": 314.5, "volume": 5_000_000
        },
    )
    monkeypatch.setattr(
        scr,
        "get_live_macro",
        lambda force_refresh=False: {
            "xu100": {"open": 10650.0, "high": 10720.0, "low": 10640.0, "close": 10710.0, "volume": 900_000_000},
            "usdtry": {"open": 51.0, "high": 51.1, "low": 50.95, "close": 51.08},
        },
    )
    df = _make_trend_df(direction=0.002, bars=60, start_price=250.0)
    for tf in ("1d", "4h", "1wk"):
        patched, src = scr.patch_df_with_live_bar("THYAO", df, "yahoo", timeframe=tf)
        assert float(patched["Close"].iloc[-1]) == pytest.approx(314.5)
        assert "bist_live" in src

    bench_patched, b_src = scr.patch_benchmark_with_live(df, "yahoo")
    assert float(bench_patched["Close"].iloc[-1]) == pytest.approx(10710.0)
    assert "bist_live" in b_src
    usd_patched = scr.patch_usdtry_with_live(df)
    assert float(usd_patched["Close"].iloc[-1]) == pytest.approx(51.08)


def test_watchlist_alerts_and_telegram_alarm_commands(tmp_path: Path):
    from bist_bot.alerts_store import AlertsStore

    cfg = BotConfig(db_path=tmp_path / "al.db", cache_db_path=tmp_path / "al_cache.db")
    client = TestClient(create_app(config=cfg))

    # Watchlist REST CRUD + added_price tracking (v6.1)
    r1 = client.post("/api/watchlist", json={"symbol": "THYAO", "chat_id": "u1", "price": 312.5}).json()
    assert "THYAO" in r1["symbols"]
    assert any(it["symbol"] == "THYAO" and it["added_price"] == pytest.approx(312.5) for it in r1["items"])
    r2 = client.get("/api/watchlist?chat_id=u1").json()
    assert r2["symbols"] == ["THYAO"]
    assert r2["items"][0]["added_price"] == pytest.approx(312.5)
    r3 = client.delete("/api/watchlist/THYAO?chat_id=u1").json()
    assert r3["symbols"] == []

    # Alerts REST CRUD + Trigger evaluation
    al_res = client.post(
        "/api/alerts",
        json={"symbol": "THYAO", "condition": "PRICE_ABOVE", "target_value": 1.0, "note": "test", "chat_id": "u1"},
    )
    assert al_res.status_code == 200
    al_id = al_res.json()["alert"]["id"]

    listed = client.get("/api/alerts?chat_id=u1&active_only=true").json()
    assert any(a["id"] == al_id for a in listed["alerts"])

    chk = client.post("/api/alerts/check?send_telegram=false&demo=true").json()
    assert chk["triggered_count"] >= 1
    assert any(ev["symbol"] == "THYAO" and ev["alert_id"] == al_id for ev in chk["triggered"])

    # Alert is now inactive after triggering
    active_after = client.get("/api/alerts?chat_id=u1&active_only=true").json()
    assert all(a["id"] != al_id for a in active_after["alerts"])

    # Delete alert
    d = client.delete(f"/api/alerts/{al_id}?chat_id=u1")
    assert d.status_code == 200 and d.json()["deleted"] is True

    # Favorite Notes REST CRUD
    n_res = client.post("/api/favorites/notes", json={"symbol": "THYAO", "note": "API Note", "chat_id": "u1"}).json()
    assert n_res["ok"] is True
    n_list = client.get("/api/favorites/notes?chat_id=u1").json()
    assert n_list["notes"]["THYAO"] == "API Note"
    client.delete("/api/favorites/notes/THYAO?chat_id=u1")
    n_list2 = client.get("/api/favorites/notes?chat_id=u1").json()
    assert "THYAO" not in n_list2["notes"]

    # Watchlist BUY flip detection
    store = AlertsStore(db_path=tmp_path / "flip.db")
    store.add_watchlist("ASELS", chat_id="12345", added_price=70.0)
    ev0 = store.evaluate_alerts(
        [{"symbol": "ASELS", "price": 70.0, "change_pct": 0.5, "signal": "HOLD", "signal_tr": "İZLE / TUT", "composite_score": 10.0}],
        default_chat_id="12345",
    )
    assert ev0 == []
    ev1 = store.evaluate_alerts(
        [{"symbol": "ASELS", "price": 74.0, "change_pct": 5.7, "signal": "BUY", "signal_tr": "AL", "composite_score": 52.0, "trade_plan": {"stop_loss": 68.0, "take_profit_1": 84.0}}],
        default_chat_id="12345",
    )
    assert len(ev1) == 1 and ev1[0]["type"] == "WATCHLIST_FLIP" and ev1[0]["symbol"] == "ASELS"

    # Telegram bot /favori, /alarm, /alarmlar, /alarmsil commands
    bot = InteractiveTelegramBot(
        DemoMarketDataProvider(), PaperPortfolio(tmp_path / "tp.db"), SettingsStore(tmp_path / "ts.db"),
        alerts_store=AlertsStore(tmp_path / "tb.db"),
    )
    fav_add_txt = bot.handle_command("/favori THYAO", sender_chat_id="777")
    assert "Takip listene eklendi" in fav_add_txt
    fav_list_txt = bot.handle_command("/favori", sender_chat_id="777")
    assert "THYAO" in fav_list_txt and "Kayıt" in fav_list_txt and "₺" in fav_list_txt
    assert "Kuruldu" in bot.handle_command("/alarm THYAO 325", sender_chat_id="777")
    assert "Kuruldu" in bot.handle_command("/alarm ASELS al", sender_chat_id="777")
    lst_txt = bot.handle_command("/alarmlar", sender_chat_id="777")
    assert "THYAO" in lst_txt and "ASELS" in lst_txt
    assert "silindi" in bot.handle_command("/alarmsil 1", sender_chat_id="777")


def test_v5_per_user_portfolio_isolation(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "pf_multi.db", cache_db_path=tmp_path / "pf_cache.db")
    client = TestClient(create_app(config=cfg))

    # User 1 buys THYAO; User 2 buys ASELS -> completely isolated balances & positions
    b1 = client.post(
        "/api/portfolio/buy",
        json={"symbol": "THYAO", "shares": 100, "price": 300.0, "stop_loss": 280.0, "tp1": 330.0, "tp2": 360.0, "chat_id": "user_1"},
    )
    assert b1.status_code == 200
    assert len(b1.json()["positions"]) == 1 and b1.json()["positions"][0]["symbol"] == "THYAO"

    p2_init = client.get("/api/portfolio?chat_id=user_2").json()
    assert p2_init["positions"] == []
    assert p2_init["cash"] == pytest.approx(250_000.0)

    b2 = client.post(
        "/api/portfolio/buy",
        json={"symbol": "ASELS", "shares": 200, "price": 80.0, "stop_loss": 74.0, "tp1": 90.0, "tp2": 100.0, "chat_id": "user_2"},
    )
    assert b2.status_code == 200
    p1_after = client.get("/api/portfolio?chat_id=user_1").json()
    p2_after = client.get("/api/portfolio?chat_id=user_2").json()
    assert [p["symbol"] for p in p1_after["positions"]] == ["THYAO"]
    assert [p["symbol"] for p in p2_after["positions"]] == ["ASELS"]

    # Resetting user_1 does not affect user_2
    client.post("/api/portfolio/reset", json={"initial_capital": 100_000.0, "chat_id": "user_1"})
    assert client.get("/api/portfolio?chat_id=user_1").json()["positions"] == []
    assert [p["symbol"] for p in client.get("/api/portfolio?chat_id=user_2").json()["positions"]] == ["ASELS"]


def test_v5_signal_tracker_and_scorecard(tmp_path: Path):
    from bist_bot.signal_tracker import SignalTracker

    tracker = SignalTracker(db_path=tmp_path / "sig.db")
    day0_items = [
        {
            "symbol": "THYAO",
            "signal": "STRONG_BUY",
            "signal_tr": "GÜÇLÜ AL",
            "composite_score": 68.0,
            "price": 100.0,
            "safety_risk": False,
            "trade_plan": {"stop_loss": 95.0, "take_profit_1": 108.0, "take_profit_2": 115.0},
        },
        {
            "symbol": "GARAN",
            "signal": "BUY",
            "signal_tr": "AL",
            "composite_score": 52.0,
            "price": 100.0,
            "safety_risk": False,
            "trade_plan": {"stop_loss": 94.0, "take_profit_1": 110.0, "take_profit_2": 120.0},
        },
    ]
    r0 = tracker.sync_with_screener(day0_items)
    assert r0["recorded"] == 2

    # Price update: THYAO hits TP2 (116), GARAN hits STOP (93)
    day1_items = [
        {"symbol": "THYAO", "signal": "HOLD", "composite_score": 30.0, "price": 116.0},
        {"symbol": "GARAN", "signal": "SELL", "composite_score": -20.0, "price": 93.0},
    ]
    tracker.sync_with_screener(day1_items)
    sc = tracker.get_scorecard(limit=20)
    assert sc["summary"]["total_signals"] == 2
    assert sc["summary"]["tp2_hit_count"] == 1
    assert sc["summary"]["stop_hit_count"] == 1
    assert sc["summary"]["win_rate_pct"] == pytest.approx(50.0)
    assert sc["summary"]["best_symbol"] == "THYAO"


def test_v5_ai_analyst_nlp_screener_sse_pwa_and_telegram(tmp_path: Path):
    from bist_bot.ai_analyst import parse_turkish_screener_query
    from bist_bot.alerts_store import AlertsStore
    from bist_bot.signal_tracker import SignalTracker

    # NLP query parsing
    parsed = parse_turkish_screener_query("BIST 100 F/K 10 altı PD/DD 2 altı ROE %20 üstü RSI 45 altı hacimli güvenli")
    assert parsed["market"] == "BIST100"
    assert parsed["max_pe"] == pytest.approx(10.0)
    assert parsed["max_pb"] == pytest.approx(2.0)
    assert parsed["min_roe"] == pytest.approx(20.0)
    assert parsed["max_rsi"] == pytest.approx(45.0)
    assert parsed["min_rvol"] >= 1.5
    assert parsed["only_safe"] is True

    cfg = BotConfig(db_path=tmp_path / "v5_api.db", cache_db_path=tmp_path / "v5_cache.db")
    client = TestClient(create_app(config=cfg))

    # Health reports v7.9 UI + DB + AI engine + boot telemetry
    h = client.get("/api/health").json()
    assert h["version"] == "3.5.0"
    assert h["ui_version"] == "7.40"
    assert "db_backend" in h and "ai_engine" in h

    # Boot status telemetry endpoint
    bs = client.get("/api/boot-status").json()
    assert bs["status"] == "ok"
    assert bs["ready"] is True
    assert bs["ui_version"] == "7.40"
    assert len(bs["stages"]) >= 4

    # AI Stock Analyst endpoint (Quant AI deterministic fallback when GEMINI_API_KEY not set)
    ai = client.get("/api/ai/analyze/THYAO?demo=true")
    assert ai.status_code == 200
    ai_j = ai.json()
    assert ai_j["symbol"] == "THYAO"
    assert len(ai_j["summary_bullets"]) >= 3
    assert ai_j["verdict_tr"]

    # Custom + NLP Screener endpoint
    cs = client.post("/api/screener/custom", json={"query": "BIST 30 güvenli", "limit": 20, "demo": True})
    assert cs.status_code == 200
    cs_j = cs.json()
    assert cs_j["applied_criteria"]["market"] == "BIST30"
    assert cs_j["applied_criteria"]["only_safe"] is True
    assert all(it["is_bist30"] for it in cs_j["items"])

    # Scorecard API auto-hydrates and returns summary
    sc = client.get("/api/signals/scorecard?demo=true")
    assert sc.status_code == 200 and "summary" in sc.json()

    # SSE real-time tick stream (single event for fast deterministic test)
    with client.stream("GET", "/api/stream/ticks?demo=true&max_events=1&interval_sec=1") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        body_text = "".join(resp.iter_text())
        assert "event: ticks" in body_text and "THYAO" in body_text

    # PWA manifest & service worker routes
    man = client.get("/manifest.json")
    assert man.status_code == 200 and "BIST Quant" in man.text
    sw = client.get("/sw.js")
    assert sw.status_code == 200 and "self.addEventListener" in sw.text

    # Telegram v5.0 commands: /ai, /sor, /karne, and natural non-slash ticker/query
    bot = InteractiveTelegramBot(
        DemoMarketDataProvider(),
        PaperPortfolio(tmp_path / "tp5.db"),
        SettingsStore(tmp_path / "ts5.db"),
        alerts_store=AlertsStore(tmp_path / "ta5.db"),
        signal_tracker=SignalTracker(tmp_path / "tg5.db"),
    )
    assert "THYAO" in bot.handle_command("/ai THYAO", sender_chat_id="888")
    assert "THYAO" in bot.handle_command("THYAO", sender_chat_id="888")
    assert "Akıllı Tarama" in bot.handle_command("/sor BIST 30", sender_chat_id="888")
    assert "Akıllı Tarama" in bot.handle_command("BIST 30 hisseleri", sender_chat_id="888")
    assert "Sinyal Performans Karnesi" in bot.handle_command("/karne", sender_chat_id="888")


def test_v6_alpha_engine_chart_markers_digest_and_inline_callbacks(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "v6.db", cache_db_path=tmp_path / "v6_cache.db")
    client = TestClient(create_app(config=cfg))

    # 1. Analyze returns Ensemble ML metadata + automatic chart pattern markers + vs-XU100 relative series
    an = client.get("/api/analyze/THYAO?demo=true&include_kap=false").json()
    assert an["report"]["ml_meta"]["ensemble_models"] == "ExtraTrees + LogReg + GNB"
    assert 0.0 <= an["report"]["ml_meta"]["model_agreement_pct"] <= 100.0
    assert isinstance(an["markers"], list)
    assert isinstance(an["xu100_rel"], list) and len(an["xu100_rel"]) > 10

    # 2. 2-Stage AI Alpha Picks (Ensemble ML + EV% + Sector Diversity)
    alpha = client.get("/api/alpha/picks?top_n=5&demo=true")
    assert alpha.status_code == 200
    aj = alpha.json()
    assert aj["scanned_count"] >= 640
    assert len(aj["picks"]) >= 1
    first_pick = aj["picks"][0]
    assert "alpha_score" in first_pick and "expected_value_pct" in first_pick and "win_probability_pct" in first_pick
    assert first_pick["rr_ratio"] > 0 and "setup_type" in first_pick

    # 3. Morning & Evening AI Digest Subscriptions + Run
    s0 = client.get("/api/subscriptions?chat_id=555").json()
    assert s0["morning_enabled"] is False and s0["evening_enabled"] is False
    s1 = client.post("/api/subscriptions", json={"chat_id": "555", "morning_enabled": True, "evening_enabled": True}).json()
    assert s1["morning_enabled"] is True and s1["evening_enabled"] is True
    dig = client.post("/api/alpha/digest/run?slot=morning&send_telegram=false&demo=true").json()
    assert dig["subscribers"] >= 1 and dig["sent_count"] >= 1

    # 4. Clickable Telegram Inline Keyboards on /start AND callback_query routing via webhook
    start_res = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json={"update_id": 2001, "message": {"chat": {"id": 555}, "text": "/start"}},
    )
    assert start_res.status_code == 200
    sj = start_res.json()
    assert sj["handled"] is True
    kb = sj["reply_markup"]["inline_keyboard"]
    all_cbs = [btn.get("callback_data") for row in kb for btn in row]
    assert "alpha" in all_cbs and "tum" in all_cbs and "abone" in all_cbs

    # Clicking "💎 AI Altın Fırsatlar" inline button
    cb_alpha = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json={
            "update_id": 2002,
            "callback_query": {
                "id": "cb1",
                "from": {"id": 555},
                "message": {"message_id": 10, "chat": {"id": 555}},
                "data": "alpha",
            },
        },
    ).json()
    assert cb_alpha["handled"] is True and cb_alpha["type"] == "callback_query"
    assert "AI ALTIN FIRSATLAR" in cb_alpha["reply_html"]
    assert "inline_keyboard" in cb_alpha["reply_markup"]

    # Clicking "🤖 THYAO AI" inline button returns stock action buttons
    cb_ai = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json={
            "update_id": 2003,
            "callback_query": {
                "id": "cb2",
                "from": {"id": 555},
                "message": {"message_id": 11, "chat": {"id": 555}},
                "data": "ai:THYAO",
            },
        },
    ).json()
    assert cb_ai["handled"] is True and "THYAO" in cb_ai["reply_html"]
    ai_cbs = [btn.get("callback_data") for row in cb_ai["reply_markup"]["inline_keyboard"] for btn in row]
    assert "fav:THYAO" in ai_cbs and "albuy:THYAO" in ai_cbs and "al5:THYAO" in ai_cbs

    # Clicking "☀️ Sabah Bülteni" toggle button flips morning subscription cleanly
    cb_sub = client.post(
        "/api/webhooks/telegram?demo=true&sync=true",
        json={
            "update_id": 2004,
            "callback_query": {
                "id": "cb3",
                "from": {"id": 555},
                "message": {"message_id": 12, "chat": {"id": 555}},
                "data": "sub:morning",
            },
        },
    ).json()
    assert cb_sub["handled"] is True
    assert client.get("/api/subscriptions?chat_id=555").json()["morning_enabled"] is False


def test_v62_adaptive_learning_rotation_trailing_doctor_and_catalysts(tmp_path: Path):
    from bist_bot.ai_analyst import parse_turkish_screener_query
    from bist_bot.alerts_store import AlertsStore
    from bist_bot.data.base import OHLCVResult
    from bist_bot.signal_tracker import SignalTracker

    cfg = BotConfig(db_path=tmp_path / "v62.db", cache_db_path=tmp_path / "v62_cache.db")
    client = TestClient(create_app(config=cfg))

    # 1. Self-learning setup & sector performance feedback
    tracker = SignalTracker(db_path=tmp_path / "learn.db")
    wins_batch = [
        {"symbol": f"WIN{i}", "sector": "Havacılık", "price": 100.0, "setup_type": "VCP_SQUEEZE", "alpha_score": 80.0, "trade_plan": {"stop_loss": 95.0, "take_profit_1": 107.0, "take_profit_2": 115.0}}
        for i in range(4)
    ]
    tracker.record_alpha_picks(wins_batch, regime_state="BULL")
    tracker.sync_with_screener([{"symbol": f"WIN{i}", "sector": "Havacılık", "price": 116.0, "signal": "HOLD"} for i in range(4)])
    setup_perf = tracker.get_setup_performance()
    sec_perf = tracker.get_sector_performance()
    assert setup_perf["VCP_SQUEEZE"]["weight_multiplier"] > 1.0
    assert sec_perf["Havacılık"]["weight_multiplier"] > 1.0
    sc_out = tracker.get_scorecard()
    assert "sector_stats" in sc_out and "learning_summary_tr" in sc_out

    # 2. Sector Rotation & Smart Money Flow Radar
    rot = client.get("/api/sectors/rotation?demo=true")
    assert rot.status_code == 200
    rj = rot.json()
    assert len(rj["sectors"]) >= 10
    s0 = rj["sectors"][0]
    assert "money_flow_score" in s0 and "rotation_phase" in s0 and "avg_perf_1w_pct" in s0 and "rs_vs_xu100_1m" in s0

    # 3. Trailing Stop ratchet + AI Portfolio Doctor
    pf = PaperPortfolio(db_path=tmp_path / "trail.db")
    pf.buy("THYAO", shares=100, price=100.0, stop_loss=94.0, tp1=115.0, tp2=125.0, chat_id="doc1")

    class _RallyProv:
        def get_many_ohlcv(self, symbols, timeframe="1d"):
            df = _make_trend_df(direction=0.0, bars=5, start_price=108.0)
            df.iloc[-1, df.columns.get_loc("Close")] = 108.0  # +8% rally (< TP1 115) -> should ratchet 4% trailing stop to ~103.68!
            return {s: OHLCVResult(symbol=s, timeframe="1d", df=df, source="test") for s in symbols}

    ref = pf.refresh_and_check_stops(_RallyProv(), auto_execute=True, chat_id="doc1")
    pos_after = ref["summary"]["positions"][0]
    assert pos_after["stop_loss"] > 100.0  # Trailing stop moved above entry!
    assert any("İzleyen Stop" in ev for ev in ref["events"])

    # Portfolio Doctor endpoint
    client.post(
        "/api/portfolio/buy",
        json={"symbol": "THYAO", "shares": 200, "price": 300.0, "stop_loss": 285.0, "tp1": 330.0, "tp2": 360.0, "chat_id": "doc_u"},
    )
    doc = client.get("/api/portfolio/doctor?chat_id=doc_u&demo=true")
    assert doc.status_code == 200
    dj = doc.json()
    assert 0 <= dj["health_score"] <= 100 and dj["grade"] in ("A", "B", "C", "D")
    assert dj["open_count"] == 1 and dj["verdict_tr"]

    # 6. Dividend, Earnings & News-Boosted Opportunities Radar + NLP parsing
    parsed_div = parse_turkish_screener_query("temettü %4 üstü güvenli")
    assert parsed_div["min_dividend"] == pytest.approx(4.0)
    assert parsed_div["only_safe"] is True
    parsed_earn = parse_turkish_screener_query("yaklaşan bilanço büyüyen")
    assert parsed_earn["earnings_soon"] is True and parsed_earn["min_rev_growth"] >= 30.0

    cat = client.get("/api/catalysts/radar?demo=true")
    assert cat.status_code == 200
    cj = cat.json()
    assert len(cj["dividends"]) >= 1
    assert len(cj["upcoming_earnings"]) >= 1
    assert len(cj["news_opportunities"]) >= 1
    assert "news_impact_pts" in cj["news_opportunities"][0]

    # Telegram v6.2 commands & callbacks (/rotasyon, /doktor, /temettu, /bilanco)
    bot = InteractiveTelegramBot(
        DemoMarketDataProvider(),
        PaperPortfolio(tmp_path / "tp62.db"),
        SettingsStore(tmp_path / "ts62.db"),
        alerts_store=AlertsStore(tmp_path / "ta62.db"),
        signal_tracker=SignalTracker(tmp_path / "tg62.db"),
    )
    assert "SEKTÖR ROTASYONU" in bot.handle_command("/rotasyon", sender_chat_id="999")
    assert "PORTFÖY DOKTORU" in bot.handle_command("/doktor", sender_chat_id="999")
    assert "TEMETTÜ" in bot.handle_command("/temettu", sender_chat_id="999")
    assert "BİLANÇO" in bot.handle_command("/bilanco", sender_chat_id="999")


def test_v63_evolution_tournament_ideas_bump_and_telegram_pr_approval(tmp_path: Path):
    import sys

    from bist_bot import cli
    from bist_bot.alerts_store import AlertsStore
    from bist_bot.evolution import EvolutionEngine
    from bist_bot.signal_tracker import SignalTracker

    cfg = BotConfig(db_path=tmp_path / "v63.db", cache_db_path=tmp_path / "v63_cache.db")
    client = TestClient(create_app(config=cfg))

    # 1. Health exposes ui_version 7.9 and active genome_version
    h = client.get("/api/health").json()
    assert h["ui_version"] == "7.40"
    assert h["genome_version"].startswith("6.3.")

    # 2. Level 1 — Strategy Genome Tournament API (Champion vs Challengers)
    tour = client.post("/api/evolution/run-strategy?period=1y&apply_winner=true&demo=true")
    assert tour.status_code == 200
    tj = tour.json()
    assert tj["genome_version"].startswith("6.3.")
    assert len(tj["candidates"]) >= 2
    assert "active_champion" in tj and tj["summary_tr"]

    # 3. Level 2 — Improvement Backlog API
    add = client.post(
        "/api/evolution/ideas",
        json={"idea_text": "Temettü radarına CSV dışa aktar butonu ekle", "chat_id": "u1", "source": "WEB"},
    )
    assert add.status_code == 200
    assert add.json()["idea"]["status"] == "PENDING"

    st = client.get("/api/evolution/status").json()
    assert len(st["pending_ideas"]) >= 1
    assert "active_champion" in st and "github_bridge" in st

    # 4. CLI evolve-strategy --demo --dry-run
    rc = cli.main(["evolve-strategy", "--demo", "--dry-run", "--period", "1y"])
    assert rc == 0

    # 5. Telegram /evrim, /fikir, and inline callbacks (evrim, evolve_now, merge_pr, close_pr)
    evo = EvolutionEngine(db_path=tmp_path / "evo63.db", genome_json_path=tmp_path / "genome.json")
    bot = InteractiveTelegramBot(
        DemoMarketDataProvider(),
        PaperPortfolio(tmp_path / "tp63.db"),
        SettingsStore(tmp_path / "ts63.db"),
        alerts_store=AlertsStore(tmp_path / "ta63.db"),
        signal_tracker=SignalTracker(tmp_path / "tg63.db"),
        evolution_engine=evo,
        allowed_chat_id="777",
        public_mode=True,
    )
    ev_txt, ev_mk = bot.handle_command_rich("/evrim", sender_chat_id="777")
    assert "OTONOM EVRİM" in ev_txt
    ev_cbs = [btn.get("callback_data") for row in ev_mk["inline_keyboard"] for btn in row]
    assert "evolve_now" in ev_cbs and "evolve_code" in ev_cbs

    fik_txt = bot.handle_command("/fikir Portföy grafiği ekle", sender_chat_id="777")
    assert "Otonom Kuyruğa Eklendi" in fik_txt

    cb_run, _, _, _ = bot.handle_callback_query("evolve_now", sender_chat_id="777")
    assert "Strateji Evrimi Tamamlandı" in cb_run

    # Non-admin cannot approve PR merge or trigger code evolution
    deny_txt, _, _, _ = bot.handle_callback_query("merge_pr:42:v6.4", sender_chat_id="12345")
    assert "yalnızca bot yöneticisine" in deny_txt
    # Admin call handles missing GitHub PAT gracefully without crashing
    adm_txt, _, _, _ = bot.handle_callback_query("merge_pr:42:v6.4", sender_chat_id="777")
    assert "Otonom Sürüm Onayı" in adm_txt
    cls_txt, _, _, _ = bot.handle_callback_query("close_pr:42", sender_chat_id="777")
    assert "Reddedildi" in cls_txt

    # 6. Atomic version bumper & AI coder strict path whitelist/blocklist
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.bump_version import compute_next_minor, to_cache_code
    from scripts.self_evolve_agent import DAILY_AUTONOMOUS_GOALS, _is_safe_path, _pick_daily_goal

    assert compute_next_minor("6.3") == "6.4"
    assert to_cache_code("6.4") == "640"
    assert _is_safe_path("bist_bot/alpha_engine.py") is True
    assert _is_safe_path("tests/test_bist_bot.py") is True
    assert _is_safe_path(".env") is False
    assert _is_safe_path(".github/workflows/self_evolve.yml") is False
    assert _is_safe_path("scripts/bump_version.py") is False
    assert _is_safe_path("../outside.py") is False
    assert len(DAILY_AUTONOMOUS_GOALS) == 7
    goal, _ = _pick_daily_goal("", {"pending_ideas": [{"idea_text": "Zaten yapılan fikir"}]}, "🤖 v6.4: Zaten yapılan fikir")
    assert goal and "Zaten yapılan fikir" not in goal


def test_live_fallback_price_consistency_and_strong_buy_gates(tmp_path: Path, monkeypatch):
    from bist_bot.data.bist_screener import AllBistScreener, _compute_spark_indicators, _score_row
    from bist_bot.strategy.regime import MarketRegime
    from bist_bot.strategy.scoring import classify_signal

    # 1. Yahoo Spark indicator engine produces accurate real prices & indicators
    closes = [10.0 + i * 0.02 for i in range(220)]
    closes[-2] = 12.16
    closes[-1] = 13.37
    ind = _compute_spark_indicators(closes, live_px=13.37, live_chg_pct=9.95, chart_prev_close=5.335)
    assert ind is not None
    assert ind["close"] == pytest.approx(13.37)
    assert ind["change_pct"] == pytest.approx(9.95)
    assert ind["ema20"] > ind["ema50"] > ind["ema200"]
    assert 0.0 <= ind["rsi"] <= 100.0

    # 2. Multi-source live fallback: TradingView 403 -> Yahoo Spark -> SQLite cached snapshot
    cfg = BotConfig(db_path=tmp_path / "fb.db", cache_db_path=tmp_path / "fb_cache.db")
    scr = AllBistScreener(config=cfg)

    def _tv_fail():
        raise RuntimeError("HTTP 403 Blocked")

    fake_yh_rows = [
        {
            "symbol": "KTLEV" if i == 0 else f"TST{i:03d}",
            "name": "Katilimevim" if i == 0 else f"Test {i}",
            "sector": "Finans",
            "submarket": "MAIN",
            "submarket_tr": "Ana Pazar",
            "instrument_type": "stock",
            "is_bist30": False,
            "is_bist100": i == 0,
            "rank": i + 1,
            "open": None,
            "open_est": 12.16,
            "high": None,
            "low": None,
            "close": 13.37 if i == 0 else 50.0 + i,
            "change_pct": 9.95 if i == 0 else 0.5,
            "volume": 0.0,
            "turnover_try": 0.0,
            "rvol": 1.0,
            "market_cap": 20_000_000_000.0,
            "rsi": 62.0,
            "rsi7": 65.0,
            "stoch_rsi_k": 60.0,
            "macd": 0.5,
            "macd_signal": 0.3,
            "adx": 24.0,
            "plus_di": 28.0,
            "minus_di": 14.0,
            "atr": 0.6,
            "ema20": 11.5,
            "ema50": 11.0,
            "ema200": 10.5,
            "bb_lower": 10.0,
            "bb_upper": 14.0,
            "ichimoku_lead1": 11.2,
            "ichimoku_lead2": 10.8,
            "recommend_all": 0.5,
            "perf_1w_pct": 8.0,
            "perf_1m_pct": 12.0,
            "perf_3m_pct": 20.0,
            "perf_1y_pct": 100.0,
            "high_52w": 15.0,
            "low_52w": 5.0,
            "has_volume_data": False,
        }
        for i in range(60)
    ]

    monkeypatch.setattr(scr, "_fetch_live_bulk_rows", _tv_fail)
    monkeypatch.setattr(scr, "_fetch_yahoo_spark_bulk_rows", lambda: fake_yh_rows)

    rows, src = scr._fetch_best_live_bulk_rows()
    assert src == "bist_live_yahoo"
    assert len(rows) == 60
    ktlev_bar = scr.get_live_bar("KTLEV", force_refresh=False)
    assert ktlev_bar is not None and ktlev_bar["close"] == pytest.approx(13.37)

    # Even if Yahoo Spark later fails transiently, SQLite persisted live snapshot is reused instead of fake demo!
    scr2 = AllBistScreener(config=cfg)
    monkeypatch.setattr(scr2, "_fetch_live_bulk_rows", _tv_fail)
    monkeypatch.setattr(scr2, "_fetch_yahoo_spark_bulk_rows", lambda: [])
    rows2, src2 = scr2._fetch_best_live_bulk_rows()
    assert src2 == "bist_live_cached"
    assert rows2[0]["symbol"] == "KTLEV" and rows2[0]["close"] == pytest.approx(13.37)

    # 3. Spark live bar patching preserves existing today's Open & Volume when Spark omits them
    today_df = _make_trend_df(direction=0.002, bars=40, start_price=12.0)
    from datetime import datetime
    from zoneinfo import ZoneInfo
    today_ts = pd.Timestamp(datetime.now(ZoneInfo("Europe/Istanbul")).date())
    today_df.index = pd.date_range(end=today_ts, periods=len(today_df), freq="B")
    today_df.iloc[-1, today_df.columns.get_loc("Open")] = 12.51
    today_df.iloc[-1, today_df.columns.get_loc("Volume")] = 700_000_000
    patched_df, patched_src = scr.patch_df_with_live_bar("KTLEV", today_df, "yahoo", timeframe="1d")
    assert float(patched_df["Close"].iloc[-1]) == pytest.approx(13.37)
    assert float(patched_df["Open"].iloc[-1]) == pytest.approx(12.51)
    assert int(patched_df["Volume"].iloc[-1]) == 700_000_000
    assert "bist_live" in patched_src

    # 4. Strict STRONG_BUY gates block tavan spikes, overbought RSI, and PMTP/WL
    bull_regime = MarketRegime(
        state="BULL", label_tr="Boğa", score=60.0, xu100_close=11000.0, xu100_change_pct=0.5,
        ema21=10800.0, ema50=10500.0, ema200=10000.0, rsi=60.0, adx=25.0,
        supertrend_bullish=True, risk_multiplier=1.0, min_buy_score=35.0, summary_tr="", as_of="2026-12-09",
    )
    tavan_scored = _score_row(fake_yh_rows[0], bull_regime, 0.0, 51.0, 40.0, 250_000.0, 1.0)
    assert tavan_scored["safety_risk"] is True
    assert tavan_scored["signal"] != "STRONG_BUY"

    overbought_row = dict(fake_yh_rows[1], rsi=81.0, change_pct=3.0)
    ob_scored = _score_row(overbought_row, bull_regime, 0.0, 51.0, 40.0, 250_000.0, 1.0)
    assert ob_scored["signal"] != "STRONG_BUY"

    sig_ob, _ = classify_signal(82.0, 50.0, 2.5, regime=bull_regime, rsi_val=81.0, change_pct=2.0)
    assert sig_ob != "STRONG_BUY"
    sig_tavan, _ = classify_signal(82.0, 50.0, 2.5, regime=bull_regime, rsi_val=65.0, change_pct=9.9)
    assert sig_tavan != "STRONG_BUY"
    sig_clean, _ = classify_signal(78.0, 50.0, 2.5, regime=bull_regime, rsi_val=62.0, change_pct=2.5)
    assert sig_clean == "STRONG_BUY"


def test_v70_autonomous_architect_walkforward_and_self_audit(tmp_path: Path):
    import json
    import sys

    from bist_bot.api.app import create_app
    from bist_bot.config import BotConfig, PROJECT_ROOT
    from bist_bot.data.demo_provider import DemoMarketDataProvider
    from bist_bot.evolution import DEFAULT_BENCHMARK_SYMBOLS, DEFAULT_WEIGHTS, EvolutionEngine, _normalize_weights
    from bist_bot.settings_store import SettingsStore

    # 1. SettingsStore UnifiedDB persistence (load / save / reset)
    s_store = SettingsStore(db_path=tmp_path / "settings_v70.db")
    init_rt = s_store.load()
    assert init_rt.weight_trend == pytest.approx(0.30)
    saved_rt = s_store.save({"atr_stop_multiplier": 2.3, "weight_trend": 0.36, "weight_momentum": 0.22})
    assert saved_rt.atr_stop_multiplier == pytest.approx(2.3)
    assert saved_rt.weight_trend == pytest.approx(0.36)
    reloaded_rt = SettingsStore(db_path=tmp_path / "settings_v70.db").load()
    assert reloaded_rt.atr_stop_multiplier == pytest.approx(2.3)
    assert reloaded_rt.weight_trend == pytest.approx(0.36)
    reset_rt = s_store.reset()
    assert reset_rt.atr_stop_multiplier == pytest.approx(2.0)

    # 2. EvolutionEngine v7.0: 18 leaders, Walk-Forward IS/OOS, 5-pillar weights, default path & startup sync
    assert len(DEFAULT_BENCHMARK_SYMBOLS) == 18
    norm_w = _normalize_weights({"weight_trend": 0.9, "weight_momentum": 0.01})
    assert sum(norm_w.values()) == pytest.approx(1.0, abs=0.01)

    assert EvolutionEngine._resolve_genome_json_path(None, PROJECT_ROOT / "bist_bot.db", None) == PROJECT_ROOT / "data" / "strategy_genome.json"
    assert EvolutionEngine._resolve_genome_json_path(tmp_path / "x.db", tmp_path / "x.db", None) == tmp_path / "strategy_genome.json"

    genome_file = tmp_path / "strategy_genome.json"
    evo = EvolutionEngine(db_path=tmp_path / "evo_v70.db", genome_json_path=genome_file)
    tour = evo.run_strategy_tournament(
        provider=DemoMarketDataProvider(),
        settings_store=s_store,
        symbols=["THYAO", "ASELS", "TUPRS", "GARAN"],
        period="1y",
        apply_winner=True,
    )
    assert tour["walk_forward"] is True
    assert len(tour["candidates"]) == 6
    for cand in tour["candidates"]:
        assert "is_fitness" in cand and "oos_fitness" in cand and "weights" in cand
        assert sum(cand["weights"].values()) == pytest.approx(1.0, abs=0.01)

    # Startup auto-sync from committed strategy_genome.json
    sync_cfg = BotConfig(db_path=tmp_path / "sync_v70.db", cache_db_path=tmp_path / "sync_cache.db")
    committed_genome = {
        "genome_version": "6.3.9",
        "atr_stop_multiplier": 2.4,
        "buy_threshold": 45.0,
        "trailing_stop_pct": 4.5,
        "weights": {
            "weight_trend": 0.35,
            "weight_momentum": 0.25,
            "weight_volume": 0.15,
            "weight_structure": 0.15,
            "weight_relative_strength": 0.10,
        },
        "fitness_score": 48.2,
        "oos_fitness": 44.5,
        "return_pct": 22.4,
        "sharpe_ratio": 1.45,
        "max_drawdown_pct": -7.2,
        "notes": "Test Walk-Forward Champion",
    }
    (tmp_path / "strategy_genome.json").write_text(json.dumps(committed_genome), encoding="utf-8")
    app = create_app(config=sync_cfg)
    client = TestClient(app)
    health_j = client.get("/api/health").json()
    expected_ver = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert health_j["ui_version"] == expected_ver
    assert health_j["genome_version"] == "6.3.9"
    synced_settings = SettingsStore(config=sync_cfg).load()
    assert synced_settings.atr_stop_multiplier == pytest.approx(2.4)
    assert synced_settings.weight_trend == pytest.approx(0.35)

    # 3. Autonomous Chief Architect v7.0 agent guards, repo map, new-file creation & cleanup, live self-audit & Gate 5
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.self_evolve_agent import (
        _apply_patch,
        _build_repo_map,
        _cleanup_workspace,
        _extract_file_context,
        _is_safe_path,
        _is_safe_write_path,
        _load_roadmap,
        _pick_daily_goal,
        _record_roadmap_release,
        check_backtest_regression,
        run_live_self_audit,
    )

    repo_map = _build_repo_map()
    assert "bist_bot/api/app.py" in repo_map and "bist_bot/evolution.py" in repo_map
    assert "routes(" in repo_map

    # Expanded safe write guardrails: allow new files under bist_bot/ & tests/, block dangerous paths/extensions
    assert _is_safe_write_path("bist_bot/strategy/new_v70_helper.py", allow_create=True) is True
    assert _is_safe_write_path("tests/test_new_feature.py", allow_create=True) is True
    assert _is_safe_path("EVOLUTION_ROADMAP.json", allow_create=False) is True
    assert _is_safe_write_path("bist_bot/evil.sh", allow_create=True) is False
    assert _is_safe_write_path(".github/workflows/evil.yml", allow_create=True) is False
    assert _is_safe_write_path("scripts/evil.py", allow_create=True) is False
    assert _is_safe_write_path("bist_bot/my_secret_token.py", allow_create=True) is False

    # Targeted file context reader handles both full small files & large file windows
    small_ctx = _extract_file_context("bist_bot/settings_store.py")
    assert "FULL FILE" in small_ctx and "class SettingsStore" in small_ctx
    large_ctx = _extract_file_context("bist_bot/api/app.py", search_terms=["api_evolution_run_strategy"], max_chars=22000)
    assert "api_evolution_run_strategy" in large_ctx

    # New file creation & clean rollback via _apply_patch + _cleanup_workspace
    created: list[str] = []
    temp_new_rel = "bist_bot/_tmp_v70_test_probe.py"
    touched = _apply_patch(
        {"new_files": [{"file": temp_new_rel, "content": "PROBE_OK = True\n"}], "changes": []},
        created_tracker=created,
    )
    assert temp_new_rel in touched and created == [temp_new_rel]
    assert (PROJECT_ROOT / temp_new_rel).exists()
    # Refuses overwriting existing file via new_files
    with pytest.raises(RuntimeError):
        _apply_patch({"new_files": [{"file": temp_new_rel, "content": "OVERWRITE\n"}]})
    _cleanup_workspace(created, revert_git=False)
    assert not (PROJECT_ROOT / temp_new_rel).exists()

    # Live Production Self-Audit detects demo fallback, KTLEV price mismatch (>10%), and STRONG_BUY surge
    class _FakeResp:
        def __init__(self, status_code: int, data: dict):
            self.status_code = status_code
            self._data = data

        def json(self):
            return self._data

    def _bad_http_get(url: str, timeout: float = 15.0):
        if "/api/health" in url:
            return _FakeResp(200, {"status": "ok", "ui_version": "7.0", "db_backend": "sqlite"})
        if "/api/screener/all" in url:
            return _FakeResp(
                200,
                {
                    "source": "demo_bulk_fallback",
                    "total_count": 649,
                    "regime": {"regime": "BEAR"},
                    "counts": {"STRONG_BUY": 45, "BUY": 80},
                    "items": [{"symbol": "KTLEV", "price": 88.4}],
                },
            )
        if "/api/analyze/KTLEV" in url:
            return _FakeResp(200, {"report": {"price": 13.37}})
        return _FakeResp(404, {})

    bad_audit = run_live_self_audit("https://example.test", http_get=_bad_http_get)
    assert bad_audit["checked"] is True and bad_audit["healthy"] is False
    codes = {a["code"] for a in bad_audit["anomalies"]}
    assert {"demo_fallback_active", "price_mismatch", "strong_buy_inflation"} <= codes
    # Anomaly takes P0 priority over pending /fikir and roadmap epics!
    p0_goal, p0_files = _pick_daily_goal("", {"self_audit": bad_audit, "pending_ideas": [{"idea_text": "Normal fikir"}]}, "")
    assert "ACİL CANLI ÜRETİM ANOMALİSİ" in p0_goal
    assert p0_files and "bist_bot/data/bist_screener.py" in p0_files

    def _good_http_get(url: str, timeout: float = 15.0):
        if "/api/health" in url:
            return _FakeResp(200, {"status": "ok", "ui_version": "7.0", "db_backend": "postgres"})
        if "/api/screener/all" in url:
            return _FakeResp(
                200,
                {
                    "source": "bist_live_yahoo",
                    "total_count": 649,
                    "regime": {"regime": "BEAR"},
                    "counts": {"STRONG_BUY": 0, "BUY": 2},
                    "items": [{"symbol": "KTLEV", "price": 13.37}],
                },
            )
        if "/api/analyze/KTLEV" in url:
            return _FakeResp(200, {"report": {"price": 13.37}})
        return _FakeResp(404, {})

    good_audit = run_live_self_audit("https://example.test", http_get=_good_http_get)
    assert good_audit["checked"] is True and good_audit["healthy"] is True and good_audit["anomalies"] == []

    # Gate 5: Backtest Regression Guard
    ok_bt, msg_bt = check_backtest_regression(
        {"avg_fitness": 20.0, "avg_max_dd_pct": -8.0},
        {"avg_fitness": 21.5, "avg_max_dd_pct": -7.5},
    )
    assert ok_bt is True and "BT Guard OK" in msg_bt
    bad_bt_fit, _ = check_backtest_regression(
        {"avg_fitness": 20.0, "avg_max_dd_pct": -8.0},
        {"avg_fitness": 15.0, "avg_max_dd_pct": -8.0},
    )
    assert bad_bt_fit is False
    bad_bt_dd, _ = check_backtest_regression(
        {"avg_fitness": 20.0, "avg_max_dd_pct": -8.0},
        {"avg_fitness": 20.0, "avg_max_dd_pct": -12.0},
    )
    assert bad_bt_dd is False

    # Persistent Roadmap Memory (real repo file + temp release recording)
    real_rm = _load_roadmap()
    assert real_rm["architecture_version"] == "7.0" and len(real_rm["strategic_epics"]) >= 5
    tmp_rm_path = tmp_path / "EVOLUTION_ROADMAP.json"
    tmp_rm_path.write_text(json.dumps(real_rm), encoding="utf-8")
    _record_roadmap_release(
        version="7.1",
        tier="MAJOR",
        goal="Smart Money Detector",
        files=["bist_bot/indicators/technical.py"],
        outcome="MERGED",
        epic_id="EPIC-1",
        epic_completed=True,
        path=tmp_rm_path,
    )
    updated_rm = _load_roadmap(tmp_rm_path)
    ep1 = next(e for e in updated_rm["strategic_epics"] if e["id"] == "EPIC-1")
    assert ep1["status"] == "COMPLETED" and ep1["last_version"] == "7.1"
    assert updated_rm["history"][-1]["version"] == "7.1"


def test_v72_web_research_grounding_and_infinite_roadmap_replenishment(tmp_path: Path):
    import json
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from scripts.self_evolve_agent import (
        MAX_CONTEXT_FILES,
        MAX_PATCH_OPS,
        _load_roadmap,
        _replenish_roadmap_if_needed,
        _run_web_research,
    )

    # 1. Expanded capacity for Gemini 4 Hydrogen 1M-context multi-file architecture
    assert MAX_CONTEXT_FILES >= 8
    assert MAX_PATCH_OPS >= 24

    # 2. Expanded 10-epic institutional roadmap with auto_replenish enabled
    rm = _load_roadmap()
    assert rm.get("auto_replenish") is True
    assert len(rm["strategic_epics"]) >= 10
    ids = {e["id"] for e in rm["strategic_epics"]}
    assert {"EPIC-6", "EPIC-7", "EPIC-8", "EPIC-9", "EPIC-10"} <= ids

    # 3. Stage 0 Live Google Search Grounding (mocked HTTP) filters thought parts & extracts web sources
    class _MockWebResp:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": "Use VIX > 25 risk-off scaling and 20-day realized volatility for BIST regime."},
                            ]
                        },
                        "groundingMetadata": {
                            "groundingChunks": [
                                {"web": {"title": "BIST Quant Regime Guide", "uri": "https://example.org/bist-regime"}},
                                {"web": {"title": "Volatility Targeting Paper", "uri": "https://example.org/vol-target"}},
                            ]
                        },
                    }
                ]
            }

    captured_payload: dict = {}

    def _fake_post(url: str, json: dict, timeout: float = 90.0):
        captured_payload["url"] = url
        captured_payload["body"] = json
        return _MockWebResp()

    wr = _run_web_research("Küresel VIX ve makro rejim motoru", {"scorecard_summary": {"total_signals": 12}}, http_post=_fake_post)
    assert "VIX > 25" in wr["brief"] and "internal thought" not in wr["brief"]
    assert len(wr["sources"]) == 2
    assert captured_payload["body"]["tools"] == [{"google_search": {}}]
    assert captured_payload["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MEDIUM"

    # 4. Infinite Roadmap Auto-Replenisher triggers when pending count <= 1 and appends safe epics
    low_rm_path = tmp_path / "EVOLUTION_ROADMAP.json"
    low_rm = {
        "schema_version": 1,
        "architecture_version": "7.0",
        "auto_replenish": True,
        "strategic_epics": [
            {"id": "EPIC-10", "title": "Tamamlanan", "description": "Done", "target_files": ["bist_bot/alpha_engine.py"], "status": "COMPLETED", "priority": 10},
        ],
        "history": [],
    }
    low_rm_path.write_text(json.dumps(low_rm), encoding="utf-8")

    def _fake_llm(prompt: str):
        return {
            "new_epics": [
                {
                    "title": "Makro Korelasyon & Döviz Riski Kalkanı",
                    "description": "USD/TRY ve VIX şoklarına karşı portföy risk çarpanını otomatik düşüren katman ekle.",
                    "target_files": ["bist_bot/strategy/regime.py", ".env"],
                }
            ]
        }

    added = _replenish_roadmap_if_needed("repo map", low_rm, {}, "", path=low_rm_path, call_llm=_fake_llm)
    assert len(added) == 1
    assert added[0]["id"] == "EPIC-11"
    assert ".env" not in added[0]["target_files"]
    reloaded = _load_roadmap(low_rm_path)
    assert any(e["id"] == "EPIC-11" and e["status"] == "PENDING" for e in reloaded["strategic_epics"])


def test_ai_analyst_completeness_guard_and_token_budget(monkeypatch):
    from bist_bot import ai_analyst

    ai_analyst._DEAD_GEMINI_MODELS.clear()
    ai_analyst._SEARCH_UNSUPPORTED_MODELS.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    monkeypatch.setenv("GEMINI_ENABLE_WEB_SEARCH", "false")

    calls: list[tuple[str, dict]] = []

    class _Resp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_post(url: str, json: dict, timeout: float = 10.0):
        calls.append((url, json))
        if "gemini-4-hydrogen" in url:
            return _Resp(404, {"error": "not found"})
        if "gemini-3.6-flash" in url:
            # Simulate truncated response -> must be rejected!
            return _Resp(200, {"candidates": [{"content": {"parts": [{"text": "🔍 **Temel Görünüm:** F/K ("}]}}]})
        # Next fallback returns complete Turkish brief with markdown stars
        return _Resp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        "- **Teknik:** THYAO güçlü yükseliş trendinde ve hacim desteği korunuyor.\n"
                                        "- **Temel:** F/K 5.2 ve PD/DD 0.9 ile tarihsel ortalamasının altında.\n"
                                        "ÖZET: Teknik ve temel yapı birlikte pozitif görünüm sunuyor."
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(ai_analyst.httpx, "post", _fake_post)
    sample_report = {"symbol": "THYAO", "name": "Türk Hava Yolları", "price": 310.0, "change_pct": 1.5, "composite_score": 55.0, "signal": "BUY", "signal_tr": "AL"}
    res = ai_analyst.generate_ai_stock_brief(sample_report)

    assert res["mode"] == "gemini_llm"
    assert res["model"] == "gemini-3.5-flash"
    assert "gemini-4-hydrogen" in ai_analyst._DEAD_GEMINI_MODELS
    assert len(res["summary_bullets"]) == 2
    assert all("**" not in b for b in res["summary_bullets"])
    # Verify non-G4 fallback requests use >= 2048 maxOutputTokens so thinking models never truncate
    non_g4_calls = [body for url, body in calls if "gemini-4" not in url]
    assert non_g4_calls and all(b["generationConfig"]["maxOutputTokens"] >= 2048 for b in non_g4_calls)


def test_volatility_adaptive_regime_and_risk_engine():
    from bist_bot.risk.manager import build_trade_plan
    from bist_bot.strategy.breadth import MarketBreadth
    from bist_bot.strategy.regime import evaluate_market_regime

    # 1. Low Volatility Bull Market Test
    low_vol_df = _make_trend_df(direction=0.002, bars=120, start_price=100.0)
    breadth_strong = MarketBreadth(
        universe_size=30, advancing=20, declining=8, unchanged=2,
        advancing_pct=66.7, pct_above_ema21=70.0, pct_above_ema50=75.0,
        pct_above_ema200=80.0, pct_supertrend_bull=70.0, pct_above_cloud=65.0,
        avg_rsi=58.0, avg_score=35.0, breadth_state="STRONG_EXPANSION",
        breadth_label_tr="Güçlü", summary_tr="",
    )
    regime_low = evaluate_market_regime(low_vol_df, breadth=breadth_strong)
    assert regime_low.vol_regime in ("LOW_VOL", "NORMAL_VOL")
    assert regime_low.detailed_regime.startswith("BULL")
    assert regime_low.position_size_mult >= 0.8
    assert regime_low.stop_atr_mult > 0
    assert regime_low.target_atr_mult > 0

    # 2. High Volatility / Crisis Market Test
    high_vol_df = _make_trend_df(direction=-0.01, bars=120, start_price=100.0)
    regime_high = evaluate_market_regime(high_vol_df, breadth=30.0)
    assert regime_high.realized_vol_20g >= 0.0
    assert regime_high.detailed_regime in ("BEAR_VOLATILE", "CRISIS_DEFENSIVE", "SIDEWAYS_CHOP", "BULL_HIGH_VOL")

    # 3. Dynamic Trade Plan Sizing & Volatility Targeting Test
    tp = build_trade_plan(entry_price=100.0, atr_value=2.0, equity_try=250000.0, regime=regime_low)
    assert tp.entry_price == 100.0
    assert tp.stop_loss < 100.0
    assert tp.take_profit_1 > 100.0
    assert tp.suggested_shares > 0

    # High ATR triggers volatility targeting scaling
    tp_high_vol = build_trade_plan(entry_price=100.0, atr_value=8.0, equity_try=250000.0, regime=regime_high)
    assert tp_high_vol.suggested_shares < tp.suggested_shares


def test_startup_latency_and_lazy_universe(tmp_path: Path):
    import time
    from bist_bot.universe import get_bist_stocks, get_stock_info
    from bist_bot.api.app import create_app
    from bist_bot.config import BotConfig

    t0 = time.perf_counter()
    stocks = get_bist_stocks()
    dt = time.perf_counter() - t0
    assert len(stocks) >= 600
    assert dt < 0.50

    info = get_stock_info("THYAO")
    assert info.symbol == "THYAO" and info.is_bist30 is True

    cfg = BotConfig(db_path=tmp_path / "lat.db", cache_db_path=tmp_path / "lat_cache.db")
    t_app = time.perf_counter()
    app = create_app(config=cfg)
    app_dt = time.perf_counter() - t_app
    assert app is not None
    assert app_dt < 1.50


def test_self_evolve_json_repair_idea_tracking_and_pr_retry(monkeypatch):
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from scripts import self_evolve_agent as sea

    # 1. Resilient JSON parser handles raw control chars (unescaped newline/tab) + trailing commas
    messy_json = '```json\n{"title": "Test", "summary_tr": "Line1\nLine2\tOK", "changes": [],}\n```'
    parsed = sea._parse_json_response(messy_json)
    assert parsed["title"] == "Test"
    assert "Line1" in parsed["summary_tr"] and "Line2" in parsed["summary_tr"]

    # 2. Pending user idea selection tracks selected_idea_id in telemetry
    telem = {
        "pending_ideas": [
            {"id": 3, "idea_text": "favorilere not eklenebilmeli", "status": "PENDING"},
        ]
    }
    goal, _ = sea._pick_daily_goal("", telem, recent_commits="v7.6 fast boot")
    assert goal == "favorilere not eklenebilmeli"
    assert telem.get("selected_idea_id") == 3

    # 3. _create_github_pr retries transient HTTP 500 and succeeds
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setattr(sea.time, "sleep", lambda _s: None)
    attempts = {"n": 0}

    class _MockResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)
            self.request = None

        def json(self):
            return self._payload

        def raise_for_status(self):
            raise RuntimeError(f"HTTP {self.status_code}")

    def _fake_post(url: str, json: dict, headers: dict, timeout: float = 20.0):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _MockResp(500, {"message": "Internal Server Error"})
        return _MockResp(201, {"number": 5, "html_url": "https://github.com/owner/repo/pull/5"})

    monkeypatch.setattr(sea.httpx, "post", _fake_post)
    pr = sea._create_github_pr("auto/v7.7-test", "v7.7", "body")
    assert pr["number"] == 5 and attempts["n"] == 2


def test_self_evolve_db_isolation_fuzzy_patch_and_quota_helpers(monkeypatch):
    import bist_bot.db as db_mod
    import scripts.self_evolve_agent as sea

    # 1. Isolated test env always strips production DATABASE_URL and disables env Postgres
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@host/db")
    iso_env = sea._isolated_test_env()
    assert "DATABASE_URL" not in iso_env
    assert iso_env.get("BIST_BOT_DISABLE_ENV_POSTGRES") == "1"
    monkeypatch.setenv("BIST_BOT_DISABLE_ENV_POSTGRES", "1")
    assert db_mod.get_database_url() == ""

    # 2. Whitespace-tolerant unique block matcher handles trailing/indentation drift cleanly
    src = "function foo() {\n  const x = 1;  \n  return x;\n}\n"
    target = "    const x = 1;\n    return x;"
    out = sea._replace_unique_whitespace_tolerant(src, target, "  const x = 2;\n  return x;")
    assert out is not None and "const x = 2;" in out

    # Non-unique matches must still be rejected
    dup_src = "const a = 1;\nconst a = 1;\n"
    assert sea._replace_unique_whitespace_tolerant(dup_src, "const a = 1;", "const a = 2;") is None

    # 3. Gemini 429 retryDelay & daily-quota classifiers
    assert sea._extract_retry_delay_seconds('{"retryDelay": "23s"}') == 23.0
    assert sea._extract_retry_delay_seconds("Please retry in 14.5s.") == 14.5
    assert sea._is_daily_quota_exhausted("Quota exceeded for GenerateRequestsPerDay, limit: 0") is True
    assert sea._is_daily_quota_exhausted("Quota exceeded for RequestsPerMinute, retry in 12s") is False


def test_render_suspended_503_guard_and_versioned_static_cache(tmp_path: Path):
    import scripts.self_evolve_agent as sea

    class _SuspendedResp:
        status_code = 503
        headers = {"x-render-routing": "suspend-by-user"}
        text = "<title>Service Suspended</title><body>This service has been suspended by its owner.</body>"

    audit = sea.run_live_self_audit(
        base_url="https://example.onrender.com",
        http_get=lambda _u, timeout=15.0: _SuspendedResp(),
    )
    assert audit["suspended"] is True
    assert audit["healthy"] is True
    assert audit["anomalies"] == []
    assert audit["priority_goal"] == ""

    app = create_app(config=BotConfig(db_path=tmp_path / "cache_test.db", cache_db_path=tmp_path / "cache_test_c.db"))
    client = TestClient(app)
    r_ver = client.get("/static/styles.css?v=739")
    assert r_ver.status_code == 200
    assert "immutable" in r_ver.headers.get("cache-control", "")
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "no-store" in r_root.headers.get("cache-control", "")








