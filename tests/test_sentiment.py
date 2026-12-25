"""Unit tests for bist_bot.sentiment (EPIC-18 Sentiment & Divergence Analyzer)."""

import pytest
from bist_bot.sentiment import (
    analyze_text_sentiment,
    compute_sentiment_divergence,
    analyze_stock_sentiment,
    scan_market_sentiment,
)


def test_nlp_text_lexicon():
    fomo_txt = "Hisse tavan olacak, roket taktı uzaya uçacak tahtacı sürüyor!"
    res = analyze_text_sentiment(fomo_txt)
    assert res["fomo"] > 40.0
    assert any("tavan" in m for m in res["matches"])
    assert res["panic"] == 0.0

    panic_txt = "Bittik taban oldu kan gölü rezillik operasyon çektiler manipülasyon!"
    res_p = analyze_text_sentiment(panic_txt)
    assert res_p["panic"] > 40.0
    assert res_p["fomo"] == 0.0

    inst_txt = "Yeni iş ilişkisi ve dev ihale kazanıldı, rekor kâr açıklandı."
    res_i = analyze_text_sentiment(inst_txt)
    assert res_i["inst_bull"] > 40.0


def test_bullish_sentiment_divergence():
    # Price is down -2%, but composite sentiment is +45 and institutional score is +30
    div_type, label, strength = compute_sentiment_divergence(
        price_chg_pct=-2.0,
        composite_sentiment=45.0,
        retail_fomo=10.0,
        institutional_score=30.0,
        rvol=1.5,
    )
    assert div_type == "BULLISH_DIVERGENCE"
    assert "Boğa" in label
    assert strength >= 40.0


def test_bearish_euphoria_trap():
    # Price spiked +7%, retail FOMO is 80%, but institutional backing is 0
    div_type, label, strength = compute_sentiment_divergence(
        price_chg_pct=7.0,
        composite_sentiment=20.0,
        retail_fomo=80.0,
        institutional_score=0.0,
        rvol=1.8,
    )
    assert div_type == "BEARISH_EUPHORIA"
    assert "Öfori" in label
    assert strength >= 50.0


def test_analyze_stock_sentiment_output():
    stock_res = analyze_stock_sentiment(
        symbol="THYAO",
        price_chg_pct=-1.2,
        rvol=1.4,
        kap_score=25.0,
        headlines=["THYAO yeni uçak siparişi ve dev sözleşme imzaladı"],
    )
    assert stock_res.symbol == "THYAO"
    assert -100.0 <= stock_res.sentiment_score <= 100.0
    assert 0.0 <= stock_res.buzz_volume <= 100.0
    assert stock_res.sentiment_multiplier >= 1.0


def test_scan_market_sentiment():
    mock_items = [
        {"symbol": "ASELS", "change_pct": -1.5, "rvol": 1.3, "kap_catalyst_score": 30.0, "price": 75.0},
        {"symbol": "EREGL", "change_pct": 8.5, "rvol": 2.2, "kap_catalyst_score": -10.0, "price": 45.0},
        {"symbol": "KCHOL", "change_pct": 1.0, "rvol": 1.0, "kap_catalyst_score": 5.0, "price": 180.0},
    ]
    scan = scan_market_sentiment(mock_items, min_divergence_strength=10.0)
    assert "market_sentiment_index" in scan
    assert "bullish_divergences" in scan
    assert "bearish_euphoria_traps" in scan
    assert "avg_institutional_score" in scan
    assert "avg_retail_score" in scan
    assert "avg_smart_vs_retail_spread" in scan
    assert "avg_mention_velocity" in scan
    assert "high_velocity_items" in scan
    assert "smart_accumulation_items" in scan
    assert scan["total_scanned"] == 3


def test_multichannel_spread_and_mention_velocity():
    from bist_bot.sentiment import compute_mention_velocity

    vel, lbl = compute_mention_velocity(mention_count=12, prev_mention_count=4, rvol=1.5)
    assert vel == 3.0
    assert lbl == "Patlama"

    res = analyze_stock_sentiment(
        symbol="ASELS",
        price_chg_pct=-1.5,
        rvol=1.6,
        kap_score=40.0,
        headlines=["Dev ihale kazandı, rekor kâr ve pay geri alım programı açıklandı"],
        social_texts=["Taban oldu battık kol kes kan gölü"],
        mention_count=10,
        prev_mention_count=4,
    )
    assert res.institutional_score > 30.0
    assert res.retail_score < -30.0
    assert res.smart_vs_retail_spread > 60.0
    assert res.mention_velocity == 2.5
    assert res.social_momentum_label_tr == "Patlama"
    assert res.divergence_type == "BULLISH_DIVERGENCE"
    assert res.channel_consensus == "SMART_DIVERGENT"
    assert res.channel_breakdown["institutional"]["source_count"] == 1
    assert res.channel_breakdown["retail_social"]["source_count"] == 1


def test_ai_analyst_sentiment_context(monkeypatch):
    from bist_bot.ai_analyst import _build_quant_narrative, generate_ai_stock_brief

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    report = {
        "symbol": "THYAO",
        "name": "Türk Hava Yolları",
        "price": 310.0,
        "change_pct": -1.2,
        "signal": "HOLD",
        "signal_tr": "BEKLE",
        "composite_score": 18.0,
        "pillars": {"trend": -10.0, "momentum": 5.0, "volume": 12.0},
        "indicators": {"rsi": 44.0, "rvol": 1.4},
    }
    sent_ctx = analyze_stock_sentiment(
        symbol="THYAO",
        price_chg_pct=-1.2,
        rvol=1.4,
        kap_score=45.0,
        headlines=["THYAO yeni iş ilişkisi ve rekor kâr açıkladı"],
        social_texts=["Taban oldu battık"],
    ).to_dict()

    nar = _build_quant_narrative(report, sentiment_context=sent_ctx)
    joined = " ".join(nar["summary_bullets"])
    assert "Kurumsal" in joined
    assert "Perakende" in joined
    assert "Boğa Duyarlılık Sapması" in joined

    brief = generate_ai_stock_brief(report, sentiment_context=sent_ctx)
    assert brief["mode"] == "quant_ai"
    assert "Spread" in " ".join(brief["summary_bullets"])


def test_meta_labeler_sentiment_calibration():
    import pandas as pd
    from bist_bot.ml.meta_labeler import calibrate_meta_with_sentiment, evaluate_meta_probability

    bull_cal = calibrate_meta_with_sentiment(
        52.0,
        sentiment_context={
            "divergence_type": "BULLISH_DIVERGENCE",
            "divergence_strength": 70.0,
            "sentiment_score": 40.0,
            "smart_vs_retail_spread": 45.0,
            "mention_velocity": 1.8,
        },
    )
    assert bull_cal["calibrated_prob_pct"] > 52.0
    assert bull_cal["adjustment_pct"] > 0.0

    euph_cal = calibrate_meta_with_sentiment(
        60.0,
        sentiment_context={
            "divergence_type": "BEARISH_EUPHORIA",
            "divergence_strength": 75.0,
            "sentiment_score": 20.0,
            "smart_vs_retail_spread": -60.0,
            "mention_velocity": 2.5,
        },
    )
    assert euph_cal["calibrated_prob_pct"] < 60.0
    assert euph_cal["adjustment_pct"] < 0.0

    neutral_cal = calibrate_meta_with_sentiment(55.0, sentiment_context=None)
    assert neutral_cal["calibrated_prob_pct"] == 55.0
    assert neutral_cal["adjustment_pct"] == 0.0

    # Short df exercises evaluate_meta_probability sentiment calibration path cleanly
    tiny_df = pd.DataFrame({"Close": [10.0, 10.2, 10.1]})
    res = evaluate_meta_probability(
        "THYAO",
        tiny_df,
        sentiment_context={
            "divergence_type": "BEARISH_EUPHORIA",
            "divergence_strength": 65.0,
            "sentiment_score": 15.0,
            "smart_vs_retail_spread": -50.0,
            "mention_velocity": 2.1,
        },
    )
    assert res.sentiment_divergence_type == "BEARISH_EUPHORIA"
    assert res.sentiment_adjustment_pct < 0.0
    assert "Öfori" in res.verdict_tr


def test_alpha_engine_sentiment_stage1():
    from bist_bot.alpha_engine import _classify_stage1_candidate

    bull_item = {
        "symbol": "ASELS",
        "submarket": "STARS",
        "turnover_try": 50_000_000,
        "composite_score": 30.0,
        "rsi": 48.0,
        "rvol": 1.4,
        "change_pct": -1.0,
        "perf_1m_pct": 8.0,
        "sector": "Savunma",
        "fund_grade": "A",
        "kap_catalyst_score": 55.0,
        "headlines": ["Dev ihale kazandı ve rekor kâr açıkladı"],
        "social_texts": ["Taban oldu battık"],
    }
    s_bull, _, notes_bull = _classify_stage1_candidate(bull_item, {"Savunma"}, {})
    assert s_bull > 0
    assert any("Boğa Duyarlılık Sapması" in n for n in notes_bull)

    euph_item = {
        "symbol": "EREGL",
        "submarket": "STARS",
        "turnover_try": 50_000_000,
        "composite_score": 30.0,
        "rsi": 60.0,
        "rvol": 1.4,
        "change_pct": 5.5,
        "perf_1m_pct": 8.0,
        "sector": "Savunma",
        "fund_grade": "A",
        "kap_catalyst_score": -20.0,
        "headlines": ["Kâr beklentisi zayıf"],
        "social_texts": ["Tavan uçacak roket uzaya patlayacak"],
    }
    s_euph, _, notes_euph = _classify_stage1_candidate(euph_item, {"Savunma"}, {})
    assert any("Öfori Tuzağı" in n for n in notes_euph)
    assert s_bull > s_euph


def test_sentiment_api_endpoints():
    from fastapi.testclient import TestClient
    from bist_bot.api import app as api_mod

    app_obj = getattr(api_mod, "app", None) or api_mod.create_app()
    client = TestClient(app_obj)

    r_sym = client.get("/api/sentiment/symbol/THYAO?demo=true&custom_text=tavan%20roket")
    assert r_sym.status_code == 200
    d_sym = r_sym.json()
    assert d_sym["symbol"] == "THYAO"
    assert "smart_vs_retail_spread" in d_sym
    assert "mention_velocity" in d_sym
    assert "channel_breakdown" in d_sym

    r_scan = client.get("/api/sentiment/scan?demo=true&limit=10")
    assert r_scan.status_code == 200
    assert "avg_smart_vs_retail_spread" in r_scan.json()

    r_div = client.get("/api/sentiment/divergences?demo=true&min_strength=10")
    assert r_div.status_code == 200
    d_div = r_div.json()
    assert "bullish_divergences" in d_div
    assert "avg_mention_velocity" in d_div

    r_radar = client.get("/api/sentiment/radar?demo=true&min_strength=10&min_velocity=1.0&limit=10")
    assert r_radar.status_code == 200
    d_radar = r_radar.json()
    assert "smart_accumulation_items" in d_radar
    assert "high_velocity_items" in d_radar
    assert "total_divergences" in d_radar
