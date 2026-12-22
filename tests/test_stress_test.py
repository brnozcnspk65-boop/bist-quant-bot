"""Unit & API tests for Institutional Stress Testing & VaR/ES Engine (EPIC-16)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bist_bot.api.app import create_app
from bist_bot.risk.stress_test import (
    HISTORICAL_SCENARIOS,
    compute_component_var,
    compute_var_es,
    list_stress_scenarios,
    run_portfolio_stress_test,
    run_stress_monte_carlo,
)


def _make_sample_returns(seed: int = 123, n: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0006, 0.02, size=n)
    # Inject fat-tail crash days
    base[[15, 80, 175, 240]] = [-0.085, -0.092, -0.078, -0.10]
    return base


@pytest.mark.parametrize("method", ["historical", "parametric_normal", "cornish_fisher"])
def test_var_es_monotonicity(method: str) -> None:
    rets = _make_sample_returns()
    res = compute_var_es(rets, method=method, horizon_days=1, portfolio_value=250_000.0)
    assert res.var_95_pct > 0
    assert res.var_99_pct >= res.var_95_pct
    assert res.es_95_pct >= res.var_95_pct
    assert res.es_99_pct >= res.var_99_pct
    assert res.es_99_pct >= res.es_95_pct
    assert res.es_99_try >= res.var_99_try >= res.var_95_try > 0


def test_student_t_fat_tail_exceeds_normal() -> None:
    mu = np.array([0.0004, 0.0004, 0.0004])
    vols = np.array([0.022, 0.024, 0.020])
    corr = np.array([
        [1.0, 0.4, 0.35],
        [0.4, 1.0, 0.30],
        [0.35, 0.30, 1.0],
    ])
    cov = corr * np.outer(vols, vols)
    w = np.array([0.4, 0.35, 0.25])

    mc_t = run_stress_monte_carlo(
        w, mu, cov, portfolio_value=500_000.0, simulations=6000,
        horizon_days=5, distribution="student_t", df=3.5, jump_prob=0.0, seed=99,
    )
    mc_n = run_stress_monte_carlo(
        w, mu, cov, portfolio_value=500_000.0, simulations=6000,
        horizon_days=5, distribution="normal", jump_prob=0.0, seed=99,
    )
    assert mc_t.es_99_pct > mc_n.es_99_pct
    assert mc_t.es_95_pct >= mc_t.var_95_pct
    assert mc_t.es_99_pct >= mc_t.var_99_pct


def test_correlation_shock_increases_portfolio_risk() -> None:
    mu = np.zeros(4)
    vols = np.full(4, 0.025)
    corr_low = np.full((4, 4), 0.05)
    np.fill_diagonal(corr_low, 1.0)
    cov = corr_low * np.outer(vols, vols)
    w = np.full(4, 0.25)

    mc_calm = run_stress_monte_carlo(
        w, mu, cov, portfolio_value=400_000.0, simulations=4000,
        horizon_days=10, distribution="normal", correlation_shock=0.0, jump_prob=0.0, seed=7,
    )
    mc_crisis = run_stress_monte_carlo(
        w, mu, cov, portfolio_value=400_000.0, simulations=4000,
        horizon_days=10, distribution="normal", correlation_shock=0.80, jump_prob=0.0, seed=7,
    )
    assert mc_crisis.var_95_pct > mc_calm.var_95_pct
    assert mc_crisis.es_99_pct > mc_calm.es_99_pct


def test_historical_scenarios_and_viop_hedge_protection() -> None:
    assert len(list_stress_scenarios()) >= 5
    for key in ("gfc_2008", "covid_2020", "fx_rate_shock", "liquidity_freeze", "stagflation"):
        assert key in HISTORICAL_SCENARIOS

    positions = [
        {"symbol": "GARAN", "sector": "Bankacılık", "market_value": 150_000.0},
        {"symbol": "THYAO", "sector": "Havacılık", "market_value": 150_000.0},
        {"symbol": "BIMAS", "sector": "Perakende", "market_value": 100_000.0},
    ]
    unhedged = run_portfolio_stress_test(
        positions=positions, viop_short_contracts=0, viop_price=10_000.0, simulations=500
    )
    hedged = run_portfolio_stress_test(
        positions=positions, viop_short_contracts=3, viop_price=10_000.0, simulations=500
    )
    for u_sc, h_sc in zip(unhedged.scenarios, hedged.scenarios):
        assert h_sc["viop_hedge_pnl_try"] > 0
        assert h_sc["net_loss_try"] < u_sc["net_loss_try"]
        assert h_sc["hedge_effectiveness_pct"] > 0


def test_component_var_sums_to_100_pct() -> None:
    syms = ["THYAO", "GARAN", "ASELS"]
    w = np.array([0.4, 0.35, 0.25])
    cov = np.array([
        [0.0005, 0.0002, 0.00015],
        [0.0002, 0.0006, 0.00012],
        [0.00015, 0.00012, 0.0004],
    ])
    comps = compute_component_var(syms, w, cov, portfolio_value=300_000.0)
    total_pct = sum(c["contribution_pct"] for c in comps)
    assert abs(total_pct - 100.0) < 0.05
    assert comps[0]["component_var_try"] >= comps[-1]["component_var_try"]


def test_stress_test_api_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    r_sc = client.get("/api/risk/stress-scenarios")
    assert r_sc.status_code == 200
    sc_data = r_sc.json()
    assert sc_data["count"] >= 5
    assert "student_t" in sc_data["distributions"]

    r_st = client.post(
        "/api/risk/stress-test",
        json={
            "custom_weights": {"THYAO": 0.4, "GARAN": 0.3, "BIMAS": 0.3},
            "portfolio_value": 500_000.0,
            "distribution": "student_t",
            "correlation_shock": 0.45,
            "simulations": 400,
            "horizon_days": 10,
            "viop_short_contracts": 2,
            "viop_price": 10_500.0,
            "demo": True,
        },
    )
    assert r_st.status_code == 200
    data = r_st.json()
    assert data["source"] == "custom_weights"
    assert len(data["scenarios"]) == 5
    mc = data["monte_carlo"]
    assert mc["es_99_pct"] >= mc["var_99_pct"] >= mc["var_95_pct"]
    assert len(data["component_var"]) == 3
