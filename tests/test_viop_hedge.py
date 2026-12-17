import pytest
import pandas as pd
import numpy as np
from bist_bot.risk.viop_hedge import VIOPHedgingEngine
from bist_bot.strategy.regime import MarketRegime
from bist_bot.paper.portfolio import PaperPortfolio

def test_viop_hedge_calculation():
    engine = VIOPHedgingEngine(contract_size=10)
    positions = [{"symbol": "THYAO", "shares": 100, "last_price": 300.0}]
    regime = MarketRegime(
        state="BEAR", label_tr="Ayı", score=-50, xu100_close=10000, 
        xu100_change_pct=-2, ema21=10500, ema50=11000, ema200=11500, 
        rsi=30, adx=35, supertrend_bullish=False, risk_multiplier=0.35, 
        min_buy_score=60, summary_tr="", as_of="", vol_regime="HIGH_VOL"
    )
    dates = pd.date_range("2024-01-01", periods=100)
    df = pd.DataFrame({"Close": np.linspace(100, 110, 100)}, index=dates)
    bench = pd.DataFrame({"Close": np.linspace(100, 110, 100)}, index=dates)
    rec = engine.get_recommendation(positions, 250000, regime, 11000, {"THYAO": df}, bench)
    assert rec.portfolio_beta >= 0
    assert rec.required_contracts > 0
    assert rec.hedge_ratio > 0
    assert "XU0301!" in rec.summary_tr
    assert "THYAO" in rec.item_betas

def test_paper_viop_execution(tmp_path):
    pf = PaperPortfolio(db_path=tmp_path / "viop.db")
    pf.viop_short("XU0301!", contracts=5, price=10000.0, chat_id="test_v")
    summ = pf.get_summary(chat_id="test_v")
    assert len(summ["viop_positions"]) == 1
    assert summ["viop_margin"] > 0
    pf.db.execute("UPDATE user_viop_positions SET last_price = 9500.0 WHERE chat_id = 'test_v'")
    summ2 = pf.get_summary(chat_id="test_v")
    assert summ2["viop_pnl"] > 0
    pf.viop_close("XU0301!", price=9500.0, chat_id="test_v")
    summ3 = pf.get_summary(chat_id="test_v")
    assert len(summ3["viop_positions"]) == 0
    assert summ3["total_equity"] > summ3["initial_capital"]
