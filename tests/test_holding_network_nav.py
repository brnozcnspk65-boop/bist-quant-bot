"""Unit & integration tests for EPIC-25 Holding NAV, Lead-Lag & Systemic Contagion engine."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bist_bot.alpha_engine import _classify_stage1_candidate
from bist_bot.analytics.attribution import compute_holding_network_attribution
from bist_bot.analytics.holding_network import (
    HOLDING_SUBSIDIARY_MATRIX,
    compute_holding_nav_analysis,
    compute_lead_lag_network,
    enrich_screener_items_with_holding_network,
    simulate_systemic_contagion,
)
from bist_bot.api.app import create_app
from bist_bot.config import DEFAULT_CONFIG
from bist_bot.data.fundamentals import FundamentalProfile, FundamentalProvider


def test_holding_nav_exact_math_discount_and_net_cash() -> None:
    # Build market caps strictly for ALARK (ALGYO: 0.5120, ALCAR: 0.4270)
    mcaps = {
        "ALARK": 100.0,
        "ALGYO": 200.0,  # 0.512 * 200 = 102.4
        "ALCAR": 100.0,  # 0.427 * 100 = 42.7
    }
    net_cash = {"ALARK": 54.9}  # total NAV = 102.4 + 42.7 + 54.9 = 200.0
    res = compute_holding_nav_analysis(market_caps=mcaps, net_cash_map=net_cash, symbols=["ALARK"])
    assert len(res["holdings"]) == 1
    h = res["holdings"][0]
    assert h["symbol"] == "ALARK"
    assert h["listed_nav_try"] == pytest.approx(145.1, abs=0.01)
    assert h["nav_try"] == pytest.approx(200.0, abs=0.01)
    assert h["nav_discount_pct"] == pytest.approx(50.0, abs=0.01)
    assert h["nav_multiple"] == pytest.approx(0.5, abs=0.001)
    assert h["implied_upside_pct"] == pytest.approx(100.0, abs=0.01)
    assert h["coverage_pct"] == pytest.approx(100.0, abs=0.1)
    assert h["signal"] == "STRONG_DISCOUNT_ARB"
    assert h["net_cash_provided"] is True

    # Premium case: holding market cap above NAV
    res_prem = compute_holding_nav_analysis(
        market_caps={"ALARK": 240.0, "ALGYO": 200.0, "ALCAR": 100.0},
        net_cash_map={"ALARK": 54.9},
        symbols=["ALARK"],
    )
    hp = res_prem["holdings"][0]
    assert hp["nav_discount_pct"] == pytest.approx(-20.0, abs=0.01)
    assert hp["signal"] == "PREMIUM_EXPENSIVE"


def test_holding_nav_zero_fabricated_data_when_missing() -> None:
    res = compute_holding_nav_analysis(market_caps={}, symbols=["KCHOL", "SAHOL"])
    assert res["summary"]["valued_holdings"] == 0
    assert res["summary"]["avg_discount_pct"] is None
    for h in res["holdings"]:
        assert h["data_status"] == "insufficient_data"
        assert h["nav_discount_pct"] is None
        assert h["nav_discount_zscore"] is None
        assert h["nav_try"] is None
        assert h["signal"] == "INSUFFICIENT_DATA"


def test_holding_nav_zscore_from_aligned_history() -> None:
    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    # Steady baseline where ALARK = 100, ALGYO = 200, ALCAR = 100; last bar widens discount sharply
    algyo_px = pd.Series(np.full(60, 20.0) + np.linspace(0.0, 0.5, 60), index=idx)
    alcar_px = pd.Series(np.full(60, 10.0), index=idx)
    alark_px = pd.Series(np.full(60, 10.0), index=idx)
    alark_px.iloc[-1] = 6.5  # sudden holding drop -> unusually wide discount

    res = compute_holding_nav_analysis(
        market_caps={"ALARK": 65.0, "ALGYO": 205.0, "ALCAR": 100.0},
        price_history={"ALARK": alark_px, "ALGYO": algyo_px, "ALCAR": alcar_px},
        symbols=["ALARK"],
    )
    h = res["holdings"][0]
    assert h["history_obs"] == 60
    assert h["nav_discount_zscore"] is not None
    assert h["nav_discount_zscore"] > 2.0


def test_lead_lag_detects_lag1_and_lag2_directionality() -> None:
    rng = np.random.default_rng(42)
    n = 120
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    a = rng.normal(0.0, 0.02, size=n)
    a[-1] = 0.05  # strong positive latest return on leader
    b = np.zeros(n)
    c = np.zeros(n)
    for t in range(1, n):
        b[t] = 0.85 * a[t - 1] + rng.normal(0.0, 0.004)
    for t in range(2, n):
        c[t] = 0.75 * a[t - 2] + rng.normal(0.0, 0.004)

    df = pd.DataFrame({"KCHOL": a, "TUPRS": b, "FROTO": c}, index=idx)
    res = compute_lead_lag_network(df, max_lag=2, min_obs=30, min_abs_corr=0.30)
    assert res["data_status"] == "ok"
    edge_map = {(e["leader"], e["laggard"]): e for e in res["edges"]}
    assert ("KCHOL", "TUPRS") in edge_map
    assert edge_map[("KCHOL", "TUPRS")]["lag"] == 1
    assert edge_map[("KCHOL", "TUPRS")]["correlation"] > 0.80
    assert edge_map[("KCHOL", "TUPRS")]["asymmetry"] > 0.40
    assert ("KCHOL", "FROTO") in edge_map
    assert edge_map[("KCHOL", "FROTO")]["lag"] == 2
    assert res["symbol_scores"]["TUPRS"]["lead_lag_alpha"] is not None
    assert res["symbol_scores"]["TUPRS"]["lead_lag_alpha"] > 1.0


def test_lead_lag_insufficient_data_is_empty() -> None:
    df = pd.DataFrame({"A": [0.01, -0.02, 0.01], "B": [0.02, 0.01, -0.01]})
    res = compute_lead_lag_network(df, max_lag=2, min_obs=20)
    assert res["data_status"] == "insufficient_data"
    assert res["edges"] == []


def test_contagion_pagerank_and_debtrank_bounds() -> None:
    res = simulate_systemic_contagion(shock_symbol="TUPRS", shock_pct=-15.0)
    nodes = res["nodes"]
    assert len(nodes) > 10
    pr_sum = sum(n["pagerank"] for n in nodes)
    assert pr_sum == pytest.approx(1.0, abs=1e-5)
    assert 0.0 <= res["systemic_risk_index"] <= 100.0

    sim = res["shock_simulation"]
    assert sim["origin_symbol"] == "TUPRS"
    assert sim["shock_pct"] == pytest.approx(-15.0)
    assert 0.0 <= sim["debtrank_score_pct"] <= 100.0
    impacted_syms = {x["symbol"] for x in sim["impacted_nodes"]}
    assert "KCHOL" in impacted_syms  # TUPRS shock must propagate to parent KCHOL


def test_enrich_screener_and_alpha_scoring_integration() -> None:
    items = [
        {
            "symbol": "ALARK",
            "sector": "Holding",
            "submarket": "STARS",
            "turnover_try": 50_000_000.0,
            "market_cap": 100.0,
            "composite_score": 40.0,
            "rsi": 55.0,
            "rvol": 1.5,
            "change_pct": 1.5,
            "perf_1m_pct": 6.0,
            "fund_grade": "A",
            "is_bist100": True,
        },
        {"symbol": "ALGYO", "market_cap": 200.0},
        {"symbol": "ALCAR", "market_cap": 100.0},
    ]
    enrich_screener_items_with_holding_network(items)
    assert items[0]["is_holding"] is True
    assert items[0]["nav_discount_pct"] is not None
    assert items[0]["nav_discount_pct"] > 25.0
    assert items[0]["contagion_risk"] is not None

    base_it = dict(items[0])
    base_it["nav_discount_pct"] = None
    base_it["contagion_risk"] = None
    s_base, _, _ = _classify_stage1_candidate(base_it, set(), {})
    s_disc, _, notes_disc = _classify_stage1_candidate(items[0], set(), {})
    assert s_disc != s_base
    assert any("NAV İskonto" in n for n in notes_disc)

    high_risk_it = dict(base_it)
    high_risk_it["contagion_risk"] = 85.0
    s_risk, _, notes_risk = _classify_stage1_candidate(high_risk_it, set(), {})
    assert s_risk < s_base
    assert any("Bulaşma" in n for n in notes_risk)


def test_fundamentals_populates_holding_nav_profile(tmp_path: Path) -> None:
    cfg = replace(DEFAULT_CONFIG, cache_db_path=tmp_path / "fund_test.db")
    fp = FundamentalProvider(config=cfg)
    p_hold = FundamentalProfile(symbol="KCHOL", market_cap_try=300_000_000_000.0, pe_ratio=8.0, pb_ratio=1.1)
    fp._score_profile(p_hold)
    assert p_hold.holding_nav_profile.get("is_holding") is True
    assert p_hold.holding_nav_profile.get("listed_subsidiary_count") == len(HOLDING_SUBSIDIARY_MATRIX["KCHOL"]["subsidiaries"])

    p_non = FundamentalProfile(symbol="THYAO", pe_ratio=6.0, pb_ratio=1.2)
    fp._score_profile(p_non)
    assert p_non.holding_nav_profile == {}


def test_holding_network_attribution_reconciles() -> None:
    res = compute_holding_network_attribution(
        [
            {"symbol": "KCHOL", "weight": 0.4, "nav_discount_pct": 30.0, "lead_lag_alpha": 0.5, "contagion_risk": 70.0},
            {"symbol": "SAHOL", "weight": 0.6, "nav_discount_pct": 20.0, "lead_lag_alpha": -0.2, "contagion_risk": 40.0},
        ]
    )
    assert res["positions_count"] == 2
    assert res["reconciliation_error_pct"] == pytest.approx(0.0, abs=1e-9)
    assert res["nav_arbitrage_effect_pct"] > 0.0
    assert res["contagion_risk_drag_pct"] < 0.0


def test_api_holding_network_endpoints_demo(tmp_path: Path) -> None:
    cfg = replace(DEFAULT_CONFIG, cache_db_path=tmp_path / "api_hn_test.db")
    app = create_app(config=cfg)
    client = TestClient(app)

    r_nav = client.get("/api/analytics/holding-nav?demo=true")
    assert r_nav.status_code == 200
    d_nav = r_nav.json()
    assert d_nav["zero_fabricated_data"] is True
    assert isinstance(d_nav["holdings"], list)
    assert len(d_nav["holdings"]) >= len(HOLDING_SUBSIDIARY_MATRIX)

    r_ll = client.get("/api/analytics/lead-lag?demo=true&max_lag=2")
    assert r_ll.status_code == 200
    d_ll = r_ll.json()
    assert d_ll["zero_fabricated_data"] is True
    assert "edges" in d_ll and "symbol_scores" in d_ll

    r_ct = client.get("/api/analytics/contagion?demo=true&shock_symbol=KCHOL&shock_pct=-12")
    assert r_ct.status_code == 200
    d_ct = r_ct.json()
    assert d_ct["zero_fabricated_data"] is True
    assert d_ct["shock_simulation"]["origin_symbol"] == "KCHOL"
    assert 0.0 <= d_ct["systemic_risk_index"] <= 100.0
