"""Comprehensive unit & integration tests for Concept Drift Monitor (EPIC-14)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from bist_bot.alpha_engine import AlphaEngine
from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.data.kap_news import KAPNewsMonitor
from bist_bot.db import UnifiedDB
from bist_bot.evolution import EvolutionEngine
from bist_bot.ml.drift_monitor import (
    DriftAwareMetaState,
    WalkForwardMetaTuner,
    compute_psi,
    detect_cusum_page_hinkley,
    evaluate_concept_drift,
    get_active_drift_meta_state,
    ks_two_sample_test,
    set_active_drift_meta_state,
)
from bist_bot.ml.meta_labeler import clear_ml_cache, evaluate_meta_probability
from bist_bot.signal_tracker import SignalTracker


def _make_synthetic_ohlcv(n: int = 260, seed: int = 7, shift_tail: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    rets = rng.normal(0.001, 0.018, n)
    if shift_tail:
        cut = int(n * 0.65)
        rets[cut:] = rng.normal(-0.018, 0.048, n - cut)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1.0 + np.abs(rng.normal(0.008, 0.004, n)))
    low = close * (1.0 - np.abs(rng.normal(0.008, 0.004, n)))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    vol = rng.integers(500_000, 3_000_000, n).astype(float)
    if shift_tail:
        cut = int(n * 0.65)
        vol[cut:] = vol[cut:] * 4.5
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


def test_ks_two_sample_identical_vs_shifted() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, 300)
    same = rng.normal(0.0, 1.0, 300)
    shifted = rng.normal(1.2, 1.0, 300)

    r_same = ks_two_sample_test(ref, same, use_scipy=False)
    r_shift = ks_two_sample_test(ref, shifted, use_scipy=False)
    r_scipy = ks_two_sample_test(ref, shifted, use_scipy=True)

    assert r_same["ks_stat"] < 0.15
    assert r_same["p_value"] > 0.05
    assert not r_same["significant"]

    assert r_shift["ks_stat"] > 0.35
    assert r_shift["p_value"] < 0.001
    assert r_shift["significant"]
    assert abs(r_shift["ks_stat"] - r_scipy["ks_stat"]) < 1e-3


def test_psi_stable_vs_shifted() -> None:
    rng = np.random.default_rng(123)
    ref = rng.normal(50.0, 10.0, 400)
    same = rng.normal(50.0, 10.0, 400)
    shifted = rng.normal(72.0, 12.0, 400)

    assert compute_psi(ref, ref) == 0.0
    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) > 0.25
    # Constant column edge case
    assert compute_psi(np.ones(50), np.ones(50)) == 0.0
    assert compute_psi(np.ones(50), np.full(50, 5.0)) > 0.25


def test_cusum_page_hinkley_stationary_no_false_alarm() -> None:
    rng = np.random.default_rng(99)
    stationary = rng.normal(0.0, 0.02, 100)
    res = detect_cusum_page_hinkley(stationary)
    assert not res["cusum_detected"]
    assert not res["page_hinkley_detected"]
    assert not res["detected"]


def test_cusum_page_hinkley_detects_shift() -> None:
    rng = np.random.default_rng(42)
    pre = rng.normal(0.0, 0.02, 45)
    post = rng.normal(-0.04, 0.02, 45)
    series = np.concatenate([pre, post])
    res = detect_cusum_page_hinkley(series)
    assert res["cusum_detected"]
    assert res["detected"]
    assert res["direction"] == "DOWN"
    assert res["alarm_index"] is not None
    assert res["alarm_index"] >= 45
    assert res["alarm_index"] <= 60


def test_evaluate_concept_drift_stable_vs_shifted() -> None:
    rng = np.random.default_rng(2025)
    cols = ["RSI", "MACD_Hist", "ADX", "ATR_Pct", "RVOL", "ROC10"]
    ref_feat = pd.DataFrame({c: rng.normal(0.0, 1.0, 220) for c in cols})
    same_feat = pd.DataFrame({c: rng.normal(0.0, 1.0, 160) for c in cols})
    shift_feat = pd.DataFrame({c: rng.normal(1.8, 1.2, 160) for c in cols})

    ref_rets = rng.normal(0.005, 0.015, 120)
    same_rets = rng.normal(0.004, 0.015, 80)
    bad_rets = rng.normal(-0.025, 0.02, 80)

    rep_stable = evaluate_concept_drift(ref_feat, same_feat, ref_returns=ref_rets, cur_returns=same_rets)
    assert rep_stable.status == "STABLE"
    assert rep_stable.composite_drift_score < 28.0
    assert rep_stable.prob_threshold_adjustment == 0.0

    rep_shift = evaluate_concept_drift(ref_feat, shift_feat, ref_returns=ref_rets, cur_returns=bad_rets)
    assert rep_shift.status == "DRIFT_DETECTED"
    assert rep_shift.composite_drift_score >= 55.0
    assert rep_shift.cusum_detected
    assert rep_shift.prob_threshold_adjustment == 6.0
    serialized = json.dumps(rep_shift.to_dict(), ensure_ascii=False)
    assert "DRIFT_DETECTED" in serialized


def test_walk_forward_tuner_and_persistence(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    n = 160
    probs = rng.uniform(0.35, 0.85, n)
    # Regime where high-confidence signals (>= 0.62) strongly outperform
    y_true = (probs >= 0.62).astype(int)
    noise_idx = rng.choice(n, size=14, replace=False)
    y_true[noise_idx] = 1 - y_true[noise_idx]

    tuner = WalkForwardMetaTuner(n_folds=3)
    tuned = tuner.tune_threshold(y_true, probs, baseline_threshold_pct=52.0)
    assert tuned["folds_evaluated"] == 3
    assert tuned["best_threshold_pct"] >= 58.0
    assert tuned["best_objective"] >= tuned["baseline_objective"]

    json_path = tmp_path / "drift_state.json"
    db = UnifiedDB(tmp_path / "drift_test.db", use_env_postgres=False)
    state = DriftAwareMetaState(
        prob_threshold=tuned["best_threshold_pct"],
        tp_atr_mult=2.2,
        sl_atr_mult=1.3,
        max_holding=12,
        drift_status="DRIFT_DETECTED",
        composite_drift_score=72.5,
        best_objective=tuned["best_objective"],
    )
    state.save_json(json_path)
    state.save_db(db)

    loaded_json = DriftAwareMetaState.load_json(json_path)
    loaded_db = DriftAwareMetaState.load_db(db)
    assert loaded_json is not None and loaded_db is not None
    assert loaded_json.prob_threshold == state.prob_threshold
    assert loaded_db.tp_atr_mult == 2.2
    assert loaded_db.drift_status == "DRIFT_DETECTED"


def test_walk_forward_recalibrate_from_ohlcv(tmp_path: Path) -> None:
    prev = get_active_drift_meta_state()
    try:
        df = _make_synthetic_ohlcv(n=260, seed=11, shift_tail=True)
        tuner = WalkForwardMetaTuner(n_folds=2)
        out_json = tmp_path / "ml_drift_state.json"
        state, info = tuner.recalibrate_from_ohlcv(
            df,
            persist_json_path=out_json,
            force=True,
        )
        assert info["updated"] is True
        assert out_json.exists()
        assert 45.0 <= state.prob_threshold <= 72.0
        assert 1.2 <= state.tp_atr_mult <= 3.5
        assert 0.8 <= state.sl_atr_mult <= 2.5
        assert 5 <= state.max_holding <= 30
    finally:
        set_active_drift_meta_state(prev)


def test_meta_labeler_uses_drift_state() -> None:
    prev = get_active_drift_meta_state()
    try:
        clear_ml_cache()
        df = _make_synthetic_ohlcv(n=240, seed=5)
        custom_state = DriftAwareMetaState(
            prob_threshold=62.0,
            tp_atr_mult=2.4,
            sl_atr_mult=1.2,
            max_holding=12,
            drift_status="DRIFT_DETECTED",
            composite_drift_score=78.4,
        )
        res = evaluate_meta_probability("THYAO", df, drift_state=custom_state)
        assert res.drift_status == "DRIFT_DETECTED"
        assert res.drift_score == 78.4
        assert res.effective_threshold_pct == 62.0
        assert res.active_tp_atr_mult == 2.4
        assert res.active_sl_atr_mult == 1.2
        assert res.active_horizon == 12
    finally:
        set_active_drift_meta_state(prev)
        clear_ml_cache()


def test_evolution_engine_drift_check_and_recalibrate(tmp_path: Path) -> None:
    prev = get_active_drift_meta_state()
    try:
        db_path = tmp_path / "evo.db"
        evo = EvolutionEngine(db_path=db_path)
        shifted_df = _make_synthetic_ohlcv(n=260, seed=21, shift_tail=True)
        out = evo.check_ml_drift_and_recalibrate(
            df_map={"THYAO": shifted_df},
            n_folds=2,
            auto_recalibrate=True,
            force_recalibrate=False,
            persist=True,
        )
        assert out["status"] in ("WATCH", "DRIFT_DETECTED", "STABLE")
        assert "drift_report" in out
        assert "active_state" in out
        status_loaded = evo.get_ml_drift_status()
        assert status_loaded["drift_status"] == out["status"]
    finally:
        set_active_drift_meta_state(prev)


def test_alpha_engine_drift_threshold_tightening(tmp_path: Path) -> None:
    prev = get_active_drift_meta_state()
    try:
        cfg = BotConfig(db_path=tmp_path / "alpha.db", cache_db_path=tmp_path / "cache.db")
        screener = AllBistScreener(config=cfg)
        provider = DemoMarketDataProvider()
        kap = KAPNewsMonitor(config=cfg)
        tracker = SignalTracker(db_path=cfg.db_path, config=cfg)
        engine = AlphaEngine(screener=screener, provider=provider, kap_monitor=kap, signal_tracker=tracker)

        set_active_drift_meta_state(
            DriftAwareMetaState(
                prob_threshold=56.0,
                drift_status="DRIFT_DETECTED",
                composite_drift_score=80.0,
            )
        )
        res = engine.generate_picks(demo=True, top_n=3, force_refresh=True, override_provider=provider)
        assert "ml_drift" in res
        assert res["ml_drift"]["status"] == "DRIFT_DETECTED"
        assert res["ml_drift"]["drift_guard_active"] is True
        assert res["ml_drift"]["effective_ml_threshold_pct"] >= 62.0
    finally:
        set_active_drift_meta_state(prev)


def test_api_ml_drift_endpoints(tmp_path: Path) -> None:
    prev = get_active_drift_meta_state()
    try:
        cfg = BotConfig(db_path=tmp_path / "api.db", cache_db_path=tmp_path / "api_cache.db")
        app = create_app(config=cfg)
        client = TestClient(app)

        r_status = client.get("/api/ml/drift-status?demo=true")
        assert r_status.status_code == 200
        data_status = r_status.json()
        assert "status" in data_status
        assert "active_state" in data_status

        r_recal = client.post(
            "/api/ml/drift-recalibrate",
            json={"symbol": "THYAO", "period": "2y", "n_folds": 2, "force": True, "demo": True},
        )
        assert r_recal.status_code == 200
        data_recal = r_recal.json()
        assert "drift_report" in data_recal
        assert "active_state" in data_recal
        assert data_recal["recalibrated"] is True
    finally:
        set_active_drift_meta_state(prev)
