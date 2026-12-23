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
