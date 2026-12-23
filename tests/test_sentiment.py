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
    assert "market_sentiment_label" in scan
    assert "market_regime" in scan
    assert "sentiment_momentum_avg" in scan
    assert "bullish_divergences" in scan
    assert "bearish_euphoria_traps" in scan
    assert scan["total_scanned"] == 3


def test_english_and_turkish_lexicon_and_ml_features():
    from bist_bot.sentiment import compute_sentiment_ml_features, compute_sentiment_momentum

    en_bull = analyze_text_sentiment("Strong earnings beat, contract win and institutional buying guidance raise!")
    assert en_bull["inst_bull"] > 40.0
    assert en_bull["lang_hits_en"] >= 3
    assert en_bull["inst_polarity"] > 40.0

    en_fomo = analyze_text_sentiment("Huge short squeeze, bullish breakout, to the moon!")
    assert en_fomo["fomo"] > 40.0
    assert en_fomo["retail_polarity"] > 40.0

    # Ensure word-boundary prevents false positive on short English tokens
    clean_word = analyze_text_sentiment("The methodology includes dumpingsters and crashes")
    assert clean_word["panic"] == 0.0
    assert clean_word["fomo"] == 0.0

    mom = compute_sentiment_momentum(composite_sentiment=42.0, buzz_zscore=1.2, price_chg_pct=2.0, rvol=1.8)
    assert 40.0 <= mom <= 100.0

    res = analyze_stock_sentiment(
        symbol="GARAN",
        price_chg_pct=-1.8,
        rvol=1.6,
        kap_score=45.0,
        headlines=["Banka rekor kâr açıkladı, yabancı girişi ve pay geri alım programı başlatıldı."],
    )
    assert res.sentiment_regime in ("SMART_MONEY_ACCUMULATION", "RISK_ON")
    assert -100.0 <= res.sentiment_momentum <= 100.0
    feats = compute_sentiment_ml_features(res)
    for k in ("sent_polarity", "sent_momentum", "sent_div_flag", "sent_euphoria_risk", "sent_retail_inst_gap"):
        assert k in feats
        assert -1.0 <= feats[k] <= 1.0


def test_meta_labeler_sentiment_calibration_and_features():
    import numpy as np
    import pandas as pd
    from bist_bot.indicators.technical import compute_indicators
    from bist_bot.ml.meta_labeler import (
        FEATURE_COLS,
        _build_feature_frame,
        calibrate_meta_with_sentiment,
        evaluate_meta_probability,
    )

    for col in ("Sent_Polarity_Proxy", "Sent_Momentum_Proxy", "Sent_Div_Signal"):
        assert col in FEATURE_COLS

    # Neutral passthrough
    p_none = calibrate_meta_with_sentiment(55.0, sentiment_data=None)
    assert p_none["calibrated_prob_pct"] == 55.0
    assert p_none["adjustment_pct"] == 0.0

    # Bullish divergence boost vs euphoria trap penalty
    bull_cal = calibrate_meta_with_sentiment(
        52.0,
        sentiment_data={
            "sentiment_score": 48.0,
            "sentiment_momentum": 52.0,
            "divergence_type": "BULLISH_DIVERGENCE",
            "divergence_strength": 70.0,
            "retail_fomo_score": 15.0,
            "institutional_score": 45.0,
        },
    )
    assert bull_cal["calibrated_prob_pct"] > 52.0

    trap_cal = calibrate_meta_with_sentiment(
        56.0,
        sentiment_data={
            "sentiment_score": 12.0,
            "sentiment_momentum": 20.0,
            "divergence_type": "BEARISH_EUPHORIA",
            "divergence_strength": 80.0,
            "retail_fomo_score": 88.0,
            "institutional_score": -5.0,
        },
    )
    assert trap_cal["calibrated_prob_pct"] < 56.0

    # End-to-end synthetic OHLCV frame check
    rng = np.random.default_rng(42)
    n = 210
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.018, size=n))
    df = pd.DataFrame(
        {
            "Open": close * (1.0 + rng.normal(0.0, 0.004, size=n)),
            "High": close * (1.0 + np.abs(rng.normal(0.01, 0.005, size=n))),
            "Low": close * (1.0 - np.abs(rng.normal(0.01, 0.005, size=n))),
            "Close": close,
            "Volume": rng.integers(500_000, 3_000_000, size=n).astype(float),
        },
        index=dates,
    )
    ind = compute_indicators(df)
    feats = _build_feature_frame(ind)
    assert {"Sent_Polarity_Proxy", "Sent_Momentum_Proxy", "Sent_Div_Signal"}.issubset(feats.columns)
    assert not feats.isna().any().any()

    ml_res = evaluate_meta_probability(
        "TESTB",
        df,
        ind=ind,
        sentiment_data={
            "sentiment_score": 40.0,
            "sentiment_momentum": 45.0,
            "divergence_type": "BULLISH_DIVERGENCE",
            "divergence_strength": 65.0,
            "retail_fomo_score": 10.0,
            "institutional_score": 38.0,
        },
    )
    assert ml_res.sentiment_divergence_type == "BULLISH_DIVERGENCE"
    assert ml_res.sentiment_adjustment_pct > 0.0


def test_ai_analyst_and_alpha_engine_sentiment_integration(monkeypatch):
    from bist_bot.ai_analyst import generate_ai_stock_brief
    from bist_bot.alpha_engine import _classify_stage1_candidate

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    report = {
        "symbol": "THYAO",
        "name": "Türk Hava Yolları",
        "price": 310.0,
        "change_pct": -1.4,
        "signal": "BUY",
        "signal_tr": "AL",
        "composite_score": 42.0,
        "pillars": {"trend": 32.0, "momentum": 18.0, "volume": 25.0},
        "indicators": {"rsi": 48.0, "rvol": 1.6},
        "kap_catalysts": {
            "catalyst_score": 55.0,
            "headlines": [{"title": "Rekor kâr ve yeni iş ilişkisi açıklaması"}],
        },
    }
    brief = generate_ai_stock_brief(report)
    assert "sentiment_summary" in brief
    assert brief["sentiment_summary"]["sentiment_score"] > 0.0
    assert any("Duyarlılık" in b for b in brief["summary_bullets"])

    item = {
        "symbol": "ASELS",
        "submarket": "STARS",
        "is_bist100": True,
        "turnover_try": 50_000_000.0,
        "composite_score": 35.0,
        "rsi": 54.0,
        "rvol": 1.5,
        "change_pct": -0.8,
        "perf_1m_pct": 8.0,
        "sector": "Savunma",
        "fund_grade": "A",
        "kap_catalyst_score": 50.0,
        "headlines": ["İhale kazanıldı ve sözleşme imzalandı, yabancı girişi arttı."],
    }
    s1_score, stype, notes = _classify_stage1_candidate(item, leading_sectors={"Savunma"}, setup_multipliers={})
    assert s1_score > 0.0
    assert stype != "SKIP"
    assert "sentiment_analysis" in item
    assert "sentiment_score" in item
    assert "sentiment_divergence_type" in item
    assert any("Duyarlılık" in n for n in notes)
