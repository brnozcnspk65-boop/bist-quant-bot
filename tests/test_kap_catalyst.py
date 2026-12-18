"""Unit tests for KAP Catalyst Scanner, Dividend/Buyback Arbitrage & Post-Announcement Drift (v7.28)."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bist_bot.ai_analyst import generate_ai_stock_brief
from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.fundamentals import FundamentalProfile, FundamentalProvider
from bist_bot.data.kap_news import (
    classify_kap_event,
    compute_arbitrage_score,
    compute_post_announcement_drift,
)


def test_classify_kap_events():
    ev_div = classify_kap_event("THYAO 2025 yılı net kar payı nakit temettü dağıtım kararı")
    assert ev_div["event_type"] == "CASH_DIVIDEND"
    assert ev_div["impact_score"] > 0

    ev_bb = classify_kap_event("ASELS yönetim kurulu pay geri alım programı başlattı")
    assert ev_bb["event_type"] == "SHARE_BUYBACK"
    assert ev_bb["impact_score"] > 0

    ev_bon = classify_kap_event("TUPRS iç kaynaklardan %300 bedelsiz sermaye artırımı duyurdu")
    assert ev_bon["event_type"] == "BONUS_ISSUE"

    ev_con = classify_kap_event("GARAN yeni iş ilişkisi ve 50 milyon dolarlık sözleşme imzaladı")
    assert ev_con["event_type"] == "NEW_CONTRACT"

    ev_cap = classify_kap_event("XYZ %100 bedelli sermaye artırımı kararı aldı")
    assert ev_cap["event_type"] == "CAPITAL_INCREASE"
    assert ev_cap["impact_score"] < 0


def test_post_announcement_drift_analysis():
    dates = pd.date_range("2025-01-01", periods=30, freq="B")
    close_prices = [100.0 + i * 1.5 for i in range(30)]
    df = pd.DataFrame({"Close": close_prices}, index=dates)

    drift = compute_post_announcement_drift(df, event_idx=-10, pre_window=5, post_window=10)
    assert drift["drift_momentum"] in ("BULLISH_DRIFT", "BEARISH_DRIFT", "NEUTRAL")
    assert drift["pre_drift_pct"] > 0
    assert drift["post_drift_pct"] > 0


def test_arbitrage_score_calculation():
    arb = compute_arbitrage_score(
        dividend_yield_pct=6.5,
        buyback_completion_pct=45.0,
        bonus_potential_pct=250.0,
        catalyst_score=25.0,
    )
    assert arb["arbitrage_score"] >= 75.0
    assert arb["grade"] == "A"
    assert len(arb["reasons"]) >= 2


def test_fundamental_corporate_event_profile(tmp_path):
    prov = FundamentalProvider(config=BotConfig(db_path=tmp_path / "f.db", cache_db_path=tmp_path / "fc.db"))
    prof = FundamentalProfile(
        symbol="THYAO",
        dividend_yield_pct=4.5,
        buyback_completion_pct=60.0,
        bonus_potential_pct=150.0,
    )
    prof = prov._score_profile(prof)
    assert "corporate_event_profile" in prof.to_dict()
    assert prof.corporate_event_profile["event_score"] > 0


def test_ai_brief_with_kap_context():
    rpt = {
        "symbol": "THYAO",
        "name": "Türk Hava Yolları",
        "price": 312.5,
        "change_pct": 2.4,
        "signal": "BUY",
        "signal_tr": "AL",
        "composite_score": 78.5,
        "fundamentals": {
            "dividend_yield_pct": 4.2,
            "buyback_completion_pct": 50.0,
            "upcoming_ex_dividend_date": "2025-04-15",
        },
        "kap_catalysts": {
            "label_tr": "Pozitif KAP Haber Akışı",
            "headlines": [{"title": "THYAO yeni uçak siparişi ve kapasite artışı bildirdi"}],
        },
    }
    brief = generate_ai_stock_brief(rpt)
    assert brief["symbol"] == "THYAO"
    assert any("KAP" in b for b in brief["summary_bullets"])


def test_kap_radar_api_endpoints(tmp_path):
    cfg = BotConfig(db_path=tmp_path / "api_kap.db", cache_db_path=tmp_path / "cache_kap.db")
    client = TestClient(create_app(config=cfg))

    resp = client.get("/api/radar/kap-catalysts?symbols=THYAO,ASELS")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "arbitrage_radar" in data
