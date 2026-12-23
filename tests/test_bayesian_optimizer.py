"""Unit & integration tests for Bayesian optimizer, Purged/Embargo Dynamic WF, Evolution gate & API."""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np

from bist_bot.api.app import create_app
from bist_bot.backtest import (
    ParameterSpace,
    compute_deflated_sharpe_ratio,
    compute_parameter_stability,
    compute_rank_consistency_pbo,
    compute_walk_forward_efficiency,
    create_purged_embargo_splits,
    evaluate_overfitting_gate,
    get_default_parameter_space,
    is_optuna_available,
    optimize_strategy_bayesian,
    run_backtest,
    run_dynamic_walk_forward,
    run_portfolio_backtest,
)
from bist_bot.config import BotConfig
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.evolution import EvolutionEngine


def test_parameter_space_defaults_and_bounds() -> None:
    space = get_default_parameter_space(include_weights=True)
    names = {p.name for p in space}
    assert "buy_threshold" in names
    assert "atr_stop_multiplier" in names
    assert "weight_trend" in names
    for p in space:
        dv = p.default_value()
        assert p.low <= dv <= p.high
        assert abs(p.denormalize(p.normalize(dv)) - dv) <= (p.step or 1e-4)


def test_purged_embargo_splits_rolling_and_anchored() -> None:
    rolling = create_purged_embargo_splits(n_bars=500, n_folds=3, mode="rolling", purge_bars=7, embargo_bars=5)
    assert len(rolling) == 3
    for sp in rolling:
        assert sp["oos_idx_start"] - sp["is_idx_end"] == 7
        assert sp["embargo_idx_end"] - sp["oos_idx_end"] <= 5
    assert rolling[1]["is_idx_start"] > rolling[0]["is_idx_start"]
    assert rolling[1]["oos_idx_start"] >= rolling[0]["embargo_idx_end"]

    anchored = create_purged_embargo_splits(n_bars=500, n_folds=3, mode="anchored", purge_bars=6, embargo_bars=4)
    assert len(anchored) == 3
    for sp in anchored:
        assert sp["is_idx_start"] == 0
        assert sp["oos_idx_start"] - sp["is_idx_end"] == 6
    assert anchored[1]["is_idx_end"] > anchored[0]["is_idx_end"]


def test_deflated_sharpe_penalizes_multiple_testing() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0025, 0.012, size=180)
    dsr_single = compute_deflated_sharpe_ratio(rets, n_trials=1)
    dsr_many = compute_deflated_sharpe_ratio(rets, n_trials=200)
    assert 0.0 <= dsr_many["dsr"] <= dsr_single["dsr"] <= 1.0
    assert dsr_many["expected_max_sr"] > dsr_single["expected_max_sr"]

    neg = rng.normal(-0.003, 0.015, size=120)
    dsr_neg = compute_deflated_sharpe_ratio(neg, n_trials=10)
    assert dsr_neg["dsr"] < 0.5


def test_wfe_pbo_and_parameter_stability() -> None:
    assert compute_walk_forward_efficiency([10.0, 20.0], [8.0, 12.0]) > 0.6
    assert compute_walk_forward_efficiency([-5.0, -2.0], [3.0, 1.0]) == 1.0
    assert compute_walk_forward_efficiency([-5.0, -2.0], [-1.0, -3.0]) == -1.0

    pbo_good = compute_rank_consistency_pbo(
        [[10, 8, 5, 2], [9, 7, 4, 1]],
        [[11, 7, 4, 1], [10, 6, 3, 2]],
    )
    assert pbo_good["pbo_proxy"] == 0.0
    assert pbo_good["mean_spearman"] > 0.8

    pbo_bad = compute_rank_consistency_pbo(
        [[10, 8, 5, 2], [9, 7, 4, 1]],
        [[1, 4, 7, 11], [2, 5, 8, 12]],
    )
    assert pbo_bad["pbo_proxy"] == 1.0
    assert pbo_bad["mean_spearman"] < -0.8

    sp = [ParameterSpace("x", 0.0, 10.0, default=5.0), ParameterSpace("y", 0.0, 1.0, default=0.5)]
    stab_hi = compute_parameter_stability([{"x": 5.0, "y": 0.5}, {"x": 5.1, "y": 0.52}], sp)
    stab_lo = compute_parameter_stability([{"x": 0.0, "y": 0.0}, {"x": 10.0, "y": 1.0}], sp)
    assert stab_hi["stability_score"] > 0.95
    assert stab_lo["stability_score"] < 0.1


def test_overfitting_gate_pass_and_fail() -> None:
    ok = evaluate_overfitting_gate(
        wfe=0.75, dsr=0.82, pbo_proxy=0.25, parameter_stability=0.80, avg_oos_return_pct=6.5, total_oos_trades=12
    )
    assert ok.passed is True
    assert ok.risk_level == "LOW"
    assert ok.failed_checks == []

    bad = evaluate_overfitting_gate(
        wfe=0.10, dsr=0.20, pbo_proxy=0.85, parameter_stability=0.20, avg_oos_return_pct=-4.0, total_oos_trades=1
    )
    assert bad.passed is False
    assert bad.risk_level == "HIGH"
    assert len(bad.failed_checks) == 6


def test_numpy_tpe_fallback_convergence_and_determinism() -> None:
    space = [
        ParameterSpace("a", -5.0, 5.0, step=0.1, default=4.5),
        ParameterSpace("b", -5.0, 5.0, step=0.1, default=-4.5),
    ]

    def obj(p: dict[str, float]) -> dict[str, float]:
        val = -((p["a"] - 1.2) ** 2 + (p["b"] + 0.8) ** 2)
        return {"score": val, "sharpe": max(-2.0, 2.0 + val * 0.1), "return_pct": val}

    r1 = optimize_strategy_bayesian(obj, parameter_space=space, n_trials=28, backend="numpy_tpe", seed=123)
    r2 = optimize_strategy_bayesian(obj, parameter_space=space, n_trials=28, backend="numpy_tpe", seed=123)
    assert r1.backend_used == "numpy_tpe"
    assert r1.best_score > r1.trials[0]["score"]
    assert r1.best_params == r2.best_params
    assert r1.best_score == r2.best_score
    assert r1.best_score > -3.0
    assert len(r1.convergence_history) == 28
    assert "dsr" in r1.dsr_report


def test_auto_backend_resolves_optuna_or_fallback() -> None:
    space = [ParameterSpace("x", 0.0, 10.0, step=0.5, default=0.0)]
    res = optimize_strategy_bayesian(
        lambda p: -((p["x"] - 6.0) ** 2),
        parameter_space=space,
        n_trials=16,
        backend="auto",
        seed=42,
    )
    expected_backend = "optuna_tpe" if is_optuna_available() else "numpy_tpe"
    assert res.backend_used == expected_backend
    assert res.best_score > -4.0


def test_engine_and_portfolio_parameter_overrides() -> None:
    prov = DemoMarketDataProvider()
    bench = prov.get_benchmark(timeframe="1d", period="2y").df
    thyao = prov.get_ohlcv("THYAO", timeframe="1d", period="2y").df
    asels = prov.get_ohlcv("ASELS", timeframe="1d", period="2y").df

    bt = run_backtest(
        symbol="THYAO",
        df=thyao,
        benchmark_df=bench,
        atr_stop_multiplier=2.2,
        tp1_r_multiple=1.8,
        tp2_r_multiple=3.2,
        trail_atr_multiplier=2.1,
    )
    assert bt.bars_tested > 100

    pbt = run_portfolio_backtest(
        ohlcv_map={"THYAO": thyao, "ASELS": asels},
        benchmark_df=bench,
        max_positions=2,
        atr_stop_multiplier=2.3,
        tp1_r_multiple=1.9,
        tp2_r_multiple=3.4,
        strategy_weights_override={"weight_trend": 0.40, "weight_momentum": 0.25},
    )
    assert pbt.bars_tested > 100


def test_dynamic_walk_forward_rolling_and_anchored() -> None:
    prov = DemoMarketDataProvider()
    bench = prov.get_benchmark(timeframe="1d", period="2y").df
    df = prov.get_ohlcv("THYAO", timeframe="1d", period="2y").df

    for mode in ("rolling", "anchored"):
        wf = run_dynamic_walk_forward(
            df=df,
            benchmark_df=bench,
            symbol="THYAO",
            n_folds=2,
            mode=mode,
            purge_bars=5,
            embargo_bars=5,
            n_trials=6,
            backend="numpy_tpe",
            include_weights=False,
            seed=42,
        )
        assert wf.mode == mode
        assert wf.folds_count == 2
        assert wf.purge_bars == 5
        assert wf.embargo_bars == 5
        assert "passed" in wf.gate_report
        assert "dsr" in wf.dsr_report
        assert "pbo_proxy" in wf.pbo_report
        assert "stability_score" in wf.stability_report
        for f in wf.folds:
            assert f["oos_idx_start"] - f["is_idx_end"] == 5


def test_evolution_bayesian_gate_and_promotion(tmp_path) -> None:
    cfg = BotConfig(db_path=tmp_path / "evo.db", cache_db_path=tmp_path / "cache.db")
    evo = EvolutionEngine(db_path=cfg.db_path, config=cfg)
    prov = DemoMarketDataProvider()
    df = prov.get_ohlcv("THYAO", timeframe="1d", period="2y").df
    before = evo.get_active_champion()

    rejected = evo.run_bayesian_optimization(
        df_map={"THYAO": df},
        n_trials=5,
        n_folds=2,
        purge_bars=5,
        embargo_bars=5,
        backend="numpy_tpe",
        include_weights=False,
        min_wfe=1.9,
        min_dsr=0.99,
        min_oos_return_pct=99.0,
        apply_winner=True,
    )
    assert rejected["promoted"] is False
    assert rejected["status"] == "REJECTED"
    assert evo.get_active_champion()["genome_version"] == before["genome_version"]

    promoted = evo.run_bayesian_optimization(
        df_map={"THYAO": df},
        n_trials=5,
        n_folds=2,
        purge_bars=5,
        embargo_bars=5,
        backend="numpy_tpe",
        include_weights=True,
        min_wfe=-2.0,
        min_dsr=0.0,
        max_pbo_proxy=1.0,
        min_stability=0.0,
        min_oos_return_pct=-100.0,
        min_oos_trades=0,
        min_improvement=-999.0,
        apply_winner=True,
    )
    assert promoted["promoted"] is True
    assert promoted["status"] == "PROMOTED"
    assert evo.genome_json_path.exists()
    assert evo.get_active_champion()["genome_version"] != before["genome_version"]


def test_api_bayesian_optimize_and_dynamic_walk_forward(tmp_path) -> None:
    cfg = BotConfig(db_path=tmp_path / "api.db", cache_db_path=tmp_path / "cache.db")
    client = TestClient(create_app(config=cfg))

    wf_resp = client.post(
        "/api/backtest/dynamic-walk-forward",
        json={
            "symbol": "THYAO",
            "period": "2y",
            "n_folds": 2,
            "mode": "rolling",
            "purge_bars": 5,
            "embargo_bars": 5,
            "n_trials": 5,
            "backend": "numpy_tpe",
            "include_weights": False,
            "demo": True,
        },
    )
    assert wf_resp.status_code == 200, wf_resp.text
    wf_data = wf_resp.json()
    assert wf_data["folds_count"] == 2
    assert "wfe_ratio" in wf_data
    assert "deflated_sharpe" in wf_data
    assert "gate_report" in wf_data

    opt_resp = client.post(
        "/api/evolution/bayesian-optimize",
        json={
            "symbol": "THYAO",
            "period": "2y",
            "n_trials": 5,
            "n_folds": 2,
            "mode": "anchored",
            "purge_bars": 5,
            "embargo_bars": 5,
            "backend": "numpy_tpe",
            "include_weights": False,
            "apply_winner": False,
            "demo": True,
        },
    )
    assert opt_resp.status_code == 200, opt_resp.text
    opt_data = opt_resp.json()
    assert opt_data["status"] == "DRY_RUN"
    assert "walk_forward" in opt_data
    assert "candidate_params" in opt_data
    assert "gate_passed" in opt_data
