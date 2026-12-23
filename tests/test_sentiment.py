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
    assert scan["total_scanned"] == 3
    assert "avg_social_velocity" in scan
    assert "avg_inst_retail_spread" in scan
    assert "channel_averages" in scan
    assert "sentiment_regime_tr" in scan


def test_analyst_channel_velocity_and_ml_features():
    from bist_bot.sentiment import compute_sentiment_features_for_ml, compute_social_velocity

    anlst_res = analyze_text_sentiment("Model portföy eklendi, hedef fiyat yükselt ve güçlü al önerisi")
    assert anlst_res["analyst_bull"] > 40.0
    assert any("+ANLST:" in m for m in anlst_res["matches"])

    vel = compute_social_velocity(buzz_volume=75.0, rvol=1.8, prev_buzz_volume=45.0, direction_hint=10.0)
    assert vel > 40.0

    res = analyze_stock_sentiment(
        symbol="GARAN",
        price_chg_pct=-1.5,
        rvol=1.6,
        kap_score=35.0,
        headlines=["Rekor kâr ve yeni iş ilişkisi açıklandı"],
        analyst_score=60.0,
        prev_buzz_volume=35.0,
    )
    assert set(res.channel_breakdown.keys()) == {"kap", "social", "analyst"}
    assert res.analyst_score > 30.0
    assert res.inst_retail_spread > 20.0
    assert res.social_velocity > 0.0

    feats = compute_sentiment_features_for_ml(res)
    assert set(feats.keys()) == {"Sentiment_Score", "Social_Velocity", "Sentiment_Div_Flag", "Inst_Retail_Spread"}
    assert -1.0 <= feats["Sentiment_Score"] <= 1.0
    assert -1.0 <= feats["Social_Velocity"] <= 1.0
    assert -1.0 <= feats["Inst_Retail_Spread"] <= 1.0


def test_meta_labeler_sentiment_features_and_calibration():
    import numpy as np
    import pandas as pd
    from bist_bot.indicators.technical import compute_indicators
    from bist_bot.ml.meta_labeler import (
        FEATURE_COLS,
        _build_feature_frame,
        calibrate_meta_with_sentiment,
        clear_ml_cache,
        evaluate_meta_probability,
    )

    for col in ("Sentiment_Score", "Social_Velocity", "Sentiment_Div_Flag", "Inst_Retail_Spread"):
        assert col in FEATURE_COLS

    bull_cal = calibrate_meta_with_sentiment(
        52.0,
        {
            "sentiment_score": 45.0,
            "social_velocity": 40.0,
            "divergence_type": "BULLISH_DIVERGENCE",
            "divergence_strength": 65.0,
            "inst_retail_spread": 50.0,
        },
    )
    bear_cal = calibrate_meta_with_sentiment(
        52.0,
        {
            "sentiment_score": -10.0,
            "social_velocity": 20.0,
            "divergence_type": "BEARISH_EUPHORIA",
            "divergence_strength": 70.0,
            "inst_retail_spread": -60.0,
        },
    )
    assert bull_cal["calibrated_prob_pct"] > 52.0
    assert bear_cal["calibrated_prob_pct"] < 52.0
    assert 5.0 <= bull_cal["calibrated_prob_pct"] <= 95.0

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=190)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=len(dates))))
    df = pd.DataFrame(
        {
            "Open": close * (1.0 + rng.normal(0.0, 0.004, size=len(dates))),
            "High": close * (1.0 + np.abs(rng.normal(0.01, 0.006, size=len(dates)))),
            "Low": close * (1.0 - np.abs(rng.normal(0.01, 0.006, size=len(dates)))),
            "Close": close,
            "Volume": rng.integers(500_000, 3_000_000, size=len(dates)),
        },
        index=dates,
    )
    ind = compute_indicators(df)
    frame = _build_feature_frame(
        ind,
        sentiment_features={
            "Sentiment_Score": 0.42,
            "Social_Velocity": 0.35,
            "Sentiment_Div_Flag": 1.0,
            "Inst_Retail_Spread": 0.48,
        },
    )
    assert frame["Sentiment_Score"].iloc[-1] == pytest.approx(0.42)
    assert frame["Sentiment_Div_Flag"].iloc[-1] == pytest.approx(1.0)
    assert not frame[["Sentiment_Score", "Social_Velocity", "Sentiment_Div_Flag", "Inst_Retail_Spread"]].isna().any().any()

    clear_ml_cache()
    res_base = evaluate_meta_probability("THYAO", df, ind=ind)
    clear_ml_cache()
    res_bull = evaluate_meta_probability(
        "THYAO",
        df,
        ind=ind,
        sentiment_data={
            "sentiment_score": 48.0,
            "social_velocity": 38.0,
            "divergence_type": "BULLISH_DIVERGENCE",
            "divergence_strength": 62.0,
            "inst_retail_spread": 45.0,
        },
    )
    assert res_bull.sentiment_adjustment_pct > 0.0
    assert res_bull.win_probability_pct >= res_base.win_probability_pct
    assert res_bull.sentiment_divergence_type == "BULLISH_DIVERGENCE"


def test_ai_analyst_narrative_sentiment_divergence():
    from bist_bot.ai_analyst import _build_quant_narrative

    report_bull = {
        "symbol": "ASELS",
        "name": "Aselsan",
        "price": 78.5,
        "change_pct": -1.1,
        "signal": "BUY",
        "signal_tr": "AL",
        "composite_score": 42.0,
        "pillars": {"trend": 32.0, "momentum": 18.0, "volume": 15.0},
        "indicators": {"rsi": 54.0, "rvol": 1.4},
        "sentiment": {
            "sentiment_score": 38.0,
            "sentiment_label": "BOĞA",
            "buzz_volume": 68.0,
            "social_velocity": 32.0,
            "institutional_score": 44.0,
            "retail_score": -6.0,
            "retail_fomo_score": 10.0,
            "inst_retail_spread": 50.0,
            "divergence_type": "BULLISH_DIVERGENCE",
            "divergence_label_tr": "Boğa Duyarlılık Sapması",
            "sentiment_regime_tr": "Kurumsal Birikim / Sapma",
        },
    }
    brief = _build_quant_narrative(report_bull)
    assert "sentiment_summary" in brief
    assert brief["sentiment_summary"]["divergence_type"] == "BULLISH_DIVERGENCE"
    assert any("Kurumsal vs Perakende Sapma" in b and "İvme" in b for b in brief["summary_bullets"])

    report_trap = dict(report_bull)
    report_trap["sentiment"] = {
        "sentiment_score": 15.0,
        "sentiment_label": "BOĞA",
        "buzz_volume": 82.0,
        "social_velocity": 45.0,
        "institutional_score": -5.0,
        "retail_score": 72.0,
        "retail_fomo_score": 84.0,
        "inst_retail_spread": -77.0,
        "divergence_type": "BEARISH_EUPHORIA",
        "divergence_label_tr": "Öfori Tuzağı (Ayı Sapması)",
    }
    brief_trap = _build_quant_narrative(report_trap)
    assert any("Öfori Tuzağı" in b and "dağıtım riski" in b for b in brief_trap["summary_bullets"])


def test_alpha_stage1_sentiment_integration():
    from bist_bot.alpha_engine import _classify_stage1_candidate

    base_bull = {
        "symbol": "THYAO",
        "sector": "Ulaştırma",
        "submarket": "STARS",
        "turnover_try": 50_000_000.0,
        "composite_score": 32.0,
        "rsi": 55.0,
        "rvol": 1.4,
        "change_pct": -1.0,
        "perf_1m_pct": 6.0,
        "fund_grade": "A",
        "kap_catalyst_score": 40.0,
        "headlines": ["Yeni iş ilişkisi ve rekor kâr açıklandı"],
        "analyst_score": 55.0,
    }
    base_trap = {
        "symbol": "DEMO1",
        "sector": "Ulaştırma",
        "submarket": "STARS",
        "turnover_try": 50_000_000.0,
        "composite_score": 32.0,
        "rsi": 55.0,
        "rvol": 1.4,
        "change_pct": 5.2,
        "perf_1m_pct": 6.0,
        "fund_grade": "A",
        "kap_catalyst_score": -10.0,
        "social_texts": ["Tavan olacak roket taktı uzaya uçacak!"],
    }
    s_bull, _, notes_bull = _classify_stage1_candidate(base_bull, {"Ulaştırma"}, {})
    s_trap, _, notes_trap = _classify_stage1_candidate(base_trap, {"Ulaştırma"}, {})
    assert base_bull["sentiment_analysis"]["divergence_type"] == "BULLISH_DIVERGENCE"
    assert base_trap["sentiment_analysis"]["divergence_type"] == "BEARISH_EUPHORIA"
    assert "sentiment_score" in base_bull and "social_velocity" in base_bull
    assert s_bull > s_trap
    assert any("Boğa Duyarlılık Sapması" in n for n in notes_bull)
    assert any("Öfori Tuzağı" in n for n in notes_trap)


def test_api_sentiment_overview_and_channels():
    from fastapi.testclient import TestClient
    from bist_bot.api.app import create_app

    client = TestClient(create_app())
    ov = client.get("/api/sentiment/overview?demo=true&limit=10")
    assert ov.status_code == 200
    ov_data = ov.json()
    assert "market_sentiment_index" in ov_data
    assert "avg_social_velocity" in ov_data
    assert "avg_inst_retail_spread" in ov_data
    assert "channel_averages" in ov_data

    ch = client.get("/api/sentiment/channels/THYAO?demo=true&kap_score=25&analyst_score=40")
    assert ch.status_code == 200
    ch_data = ch.json()
    assert ch_data["symbol"] == "THYAO"
    assert set(ch_data["channel_breakdown"].keys()) == {"kap", "social", "analyst"}
    assert set(ch_data["ml_features"].keys()) == {
        "Sentiment_Score",
        "Social_Velocity",
        "Sentiment_Div_Flag",
        "Inst_Retail_Spread",
    }
