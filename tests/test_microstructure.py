"""Unit and API integration tests for the BIST Quant microstructure (LOB) engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.base import MicrostructureQuote, OrderBookSnapshot
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.indicators.technical import compute_microstructure_proxy
from bist_bot.microstructure import (
    analyze_microstructure,
    calculate_depth_pressure_index,
    calculate_micro_price,
    calculate_obi,
    calculate_spread_bps,
    calculate_spread_expansion_ratio,
    calculate_voi,
    detect_liquidity_shock,
    estimate_ohlcv_microstructure_proxy,
    get_bist_tick_size,
    scan_liquidity_shocks,
    synthesize_lob_from_ohlcv,
)
from bist_bot.strategy.scoring import score_symbol


def _make_sample_df(bars: int = 120, direction: float = 0.003) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=bars, freq="B")
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(direction + rng.normal(0.0, 0.008, size=bars)))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    high = np.maximum(open_, close) * 1.012
    low = np.minimum(open_, close) * 0.988
    vol = np.full(bars, 8_000_000.0)
    vol[-1] = 20_000_000.0
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_data_layer_order_book_contracts():
    snap = OrderBookSnapshot(
        symbol="THYAO",
        timestamp="2025-06-01T10:00:00+03:00",
        bids=[(300.0, 1000.0)],
        asks=[(300.25, 800.0)],
    )
    q = MicrostructureQuote(
        symbol="THYAO",
        bid=300.0,
        ask=300.25,
        bid_size=1000.0,
        ask_size=800.0,
        last_price=300.125,
        spread_bps=8.33,
        micro_price=300.14,
        obi_l1=0.11,
    )
    assert snap.symbol == "THYAO"
    assert q.spread_bps > 0
    assert DemoMarketDataProvider().get_order_book("THYAO") is None


def test_obi_voi_dpi_and_spread_metrics():
    bids = [(100.0, 2000.0), (99.9, 1500.0), (99.8, 1200.0), (99.7, 900.0), (99.6, 800.0)]
    asks = [(100.1, 600.0), (100.2, 500.0), (100.3, 400.0), (100.4, 300.0), (100.5, 200.0)]

    assert calculate_obi(bids, asks, levels=1) > 0.5
    assert calculate_obi(bids, asks, levels=5) > 0.5
    assert calculate_obi(bids, asks, levels=5, weighted=True) > 0.5
    assert calculate_obi(asks, bids, levels=5) < -0.5
    assert calculate_obi([], [], levels=5) == 0.0

    # Cont-Kukanov-Stoikov VOI: bid moved up & ask stayed equal with less size => strong buy VOI
    voi_up = calculate_voi(100.0, 1000.0, 100.1, 1500.0, 100.2, 1000.0, 100.2, 600.0)
    assert voi_up == 1900.0

    # Micro-price skews toward ask when bid size > ask size
    mp = calculate_micro_price(100.0, 2000.0, 100.1, 500.0)
    assert 100.05 < mp < 100.1

    dpi_bull = calculate_depth_pressure_index(bids, asks)
    dpi_bear = calculate_depth_pressure_index(asks, bids)
    assert dpi_bull > 70.0
    assert dpi_bear < 30.0
    assert 0.0 <= dpi_bull <= 100.0

    spread_bps = calculate_spread_bps(100.0, 100.2)
    assert spread_bps > 15.0
    assert calculate_spread_expansion_ratio(spread_bps, 10.0) > 1.5
    assert get_bist_tick_size(15.0) == 0.01
    assert get_bist_tick_size(310.0) == 0.25


def test_liquidity_shock_detection():
    calm = detect_liquidity_shock(obi_l5=0.05, voi_normalized=0.02, spread_bps=8.0, spread_expansion_ratio=1.0)
    assert calm.severity == "NONE"
    assert calm.detected is False

    shock = detect_liquidity_shock(
        obi_l5=-0.78,
        voi_normalized=-0.80,
        spread_bps=145.0,
        spread_expansion_ratio=3.6,
        total_depth_l5=1000.0,
        baseline_depth_l5=5000.0,
    )
    assert shock.detected is True
    assert shock.severity in ("HIGH", "CRITICAL")
    assert shock.direction == "VACUUM"
    assert shock.liquidity_multiplier <= 0.5
    assert "SPREAD_BLOWOUT" in shock.flags
    assert "EXTREME_ASK_IMBALANCE" in shock.flags


def test_synthesize_and_analyze_microstructure():
    df = _make_sample_df(bars=60)
    prev_snap = synthesize_lob_from_ohlcv("THYAO", df.iloc[:-1], levels=10)
    curr_snap = synthesize_lob_from_ohlcv("THYAO", df, levels=10)

    assert len(curr_snap.bids) == 10
    assert len(curr_snap.asks) == 10
    assert curr_snap.asks[0][0] > curr_snap.bids[0][0]

    res = analyze_microstructure("THYAO", curr_snap, prev_snapshot=prev_snap)
    d = res.to_dict()
    assert d["symbol"] == "THYAO"
    assert -1.0 <= d["obi_l1"] <= 1.0
    assert -1.0 <= d["obi_l5"] <= 1.0
    assert -1.0 <= d["obi_l10"] <= 1.0
    assert 0.0 <= d["depth_pressure_index"] <= 100.0
    assert -6.0 <= d["score_adjustment"] <= 6.0
    assert "liquidity_shock" in d and "quote" in d


def test_technical_proxy_and_scoring_integration():
    df = _make_sample_df(bars=120, direction=0.004)
    p1 = estimate_ohlcv_microstructure_proxy(df)
    p2 = compute_microstructure_proxy(df)
    assert p1 == p2
    assert -4.0 <= p1["score_adjustment"] <= 4.0

    rep = score_symbol("THYAO", df)
    assert -100.0 <= rep.composite_score <= 100.0


def test_scan_liquidity_shocks_and_api_endpoints(tmp_path: Path):
    sample_items = [
        {"symbol": "THYAO", "sector": "Havacılık", "price": 318.0, "high": 320.0, "low": 300.0, "change_pct": 5.8, "rvol": 2.6},
        {"symbol": "AKBNK", "sector": "Bankacılık", "price": 62.0, "high": 62.4, "low": 61.6, "change_pct": 0.2, "rvol": 0.9},
    ]
    shocks = scan_liquidity_shocks(sample_items, min_severity="LOW", limit=10)
    assert len(shocks) >= 1
    assert shocks[0]["symbol"] == "THYAO"

    cfg = BotConfig(db_path=tmp_path / "ms.db", cache_db_path=tmp_path / "ms_cache.db")
    client = TestClient(create_app(config=cfg))

    r_depth = client.get("/api/microstructure/depth/THYAO?levels=10&demo=true")
    assert r_depth.status_code == 200
    dj = r_depth.json()
    assert dj["symbol"] == "THYAO"
    assert len(dj["bids"]) == 10
    assert len(dj["asks"]) == 10
    assert "obi_l1" in dj and "obi_l5" in dj and "obi_l10" in dj
    assert "liquidity_shock" in dj

    r_shocks = client.get("/api/microstructure/shocks?demo=true&limit=10")
    assert r_shocks.status_code == 200
    sj = r_shocks.json()
    assert "items" in sj and "total_shocks" in sj


def test_app_js_no_missing_microstructure_card_selector():
    js_path = Path(__file__).resolve().parent.parent / "bist_bot" / "web" / "app.js"
    content = js_path.read_text(encoding="utf-8")
    assert "initMicrostructureRadar" in content
    assert '$("#microstructure-card")' not in content
    assert 'getElementById("microstructure-card")' not in content
