"""Unit & integration tests for EPIC-22: XAI Attribution Tree, SHA-256 Audit Trail & Safe Hypothesis Lab."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from bist_bot.ai_analyst import answer_hypothesis_tr, explain_signal_attribution_tr
from bist_bot.alerts_store import AlertsStore
from bist_bot.analytics import build_signal_attribution_tree, parse_hypothesis_query, run_hypothesis_lab
from bist_bot.api.app import create_app
from bist_bot.audit_trail import AuditTrailStore, GENESIS_HASH
from bist_bot.config import DEFAULT_CONFIG
from bist_bot.evolution import EvolutionEngine


def _sample_signal_report(**overrides) -> dict:
    base = {
        "symbol": "THYAO",
        "name": "Türk Hava Yolları",
        "sector": "Havacılık",
        "price": 310.5,
        "change_pct": 2.4,
        "signal": "BUY",
        "signal_tr": "AL",
        "composite_score": 44.25,
        "regime_state": "BULL",
        "pillars": {
            "trend": 60.0,
            "momentum": 45.0,
            "volume": 35.0,
            "structure": 20.0,
            "relative_strength": 30.0,
            "microstructure": 10.0,
        },
        "indicators": {"rsi": 58.2, "adx": 26.0, "rvol": 1.6},
    }
    base.update(overrides)
    return base


def _sample_records() -> list[dict]:
    return [
        {"symbol": "AAA", "sector": "Bankacılık", "rsi": 32.0, "rvol": 1.9, "pe_ratio": 5.2, "roe_pct": 28.0, "change_pct": 3.8, "perf_1m_pct": 9.2},
        {"symbol": "BBB", "sector": "Bankacılık", "rsi": 35.0, "rvol": 1.8, "pe_ratio": 6.0, "roe_pct": 24.0, "change_pct": 4.1, "perf_1m_pct": 8.5},
        {"symbol": "CCC", "sector": "Teknoloji", "rsi": 38.0, "rvol": 2.1, "pe_ratio": 8.4, "roe_pct": 22.0, "change_pct": 3.5, "perf_1m_pct": 7.9},
        {"symbol": "DDD", "sector": "Havacılık", "rsi": 36.0, "rvol": 1.7, "pe_ratio": 7.5, "roe_pct": 26.0, "change_pct": 4.4, "perf_1m_pct": 10.1},
        {"symbol": "EEE", "sector": "Bankacılık", "rsi": 65.0, "rvol": 0.8, "pe_ratio": 14.0, "roe_pct": 11.0, "change_pct": -1.2, "perf_1m_pct": -2.3},
        {"symbol": "FFF", "sector": "Otomotiv", "rsi": 71.0, "rvol": 0.9, "pe_ratio": 16.5, "roe_pct": 10.0, "change_pct": -0.8, "perf_1m_pct": -1.9},
        {"symbol": "GGG", "sector": "Teknoloji", "rsi": 68.0, "rvol": 1.0, "pe_ratio": 21.0, "roe_pct": 9.0, "change_pct": -1.5, "perf_1m_pct": -3.0},
        {"symbol": "HHH", "sector": "Holding", "rsi": 62.0, "rvol": 0.7, "pe_ratio": 13.0, "roe_pct": 12.0, "change_pct": -0.5, "perf_1m_pct": -1.4},
    ]


def test_signal_report_attribution_exact_additivity_and_no_fake_missing() -> None:
    rep = _sample_signal_report()
    tree = build_signal_attribution_tree(rep, source_type="signal_report")
    assert tree["symbol"] == "THYAO"
    assert tree["is_exact"] is True
    assert abs(tree["reconciliation_error"]) < 1e-4
    assert round(sum(n["contribution"] for n in tree["nodes"]), 4) == round(rep["composite_score"], 4)

    by_key = {n["key"]: n for n in tree["nodes"]}
    # Technical pillar children sum strictly to technical node
    tech_node = by_key["technical"]
    assert tech_node["available"] is True
    assert round(sum(c["contribution"] for c in tech_node["children"]), 4) == round(tech_node["contribution"], 4)
    # Missing optional components must NOT produce fake contributions
    for missing_key in ("cross_sectional", "sentiment", "kap_catalyst", "calibration"):
        assert by_key[missing_key]["available"] is False
        assert by_key[missing_key]["contribution"] == 0.0
        assert missing_key in tree["missing_components"]


def test_clipped_signal_report_reconciles_with_residual() -> None:
    rep = _sample_signal_report(composite_score=100.0)
    tree = build_signal_attribution_tree(rep, source_type="signal_report")
    assert tree["is_exact"] is True
    assert round(sum(n["contribution"] for n in tree["nodes"]), 4) == 100.0
    assert any(n["key"] == "residual" for n in tree["nodes"])


def test_alpha_pick_attribution_exact_additivity() -> None:
    pick = {
        "symbol": "ASELS",
        "alpha_score": 78.4,
        "composite_score": 64.0,
        "cross_alpha_score": 82.0,
        "regime_state": "BULL",
        "obi_l5": 0.72,
        "liquidity_shock_severity": "NONE",
        "sentiment_analysis": {
            "sentiment_score": 42.0,
            "divergence_type": "BULLISH_DIVERGENCE",
            "divergence_strength": 50.0,
            "smart_vs_retail_spread": 35.0,
            "mention_velocity": 2.3,
            "institutional_score": 25.0,
        },
        "kap_catalyst_score": 22.0,
        "kap_arbitrage_score": 72.0,
        "setup_mult": 1.05,
        "sector_mult": 1.02,
    }
    tree = build_signal_attribution_tree(pick, source_type="alpha_pick")
    assert tree["is_exact"] is True
    assert tree["missing_components"] == []
    assert round(sum(n["contribution"] for n in tree["nodes"]), 4) == 78.4

    minimal_pick = {"symbol": "SISE", "alpha_score": 55.0}
    min_tree = build_signal_attribution_tree(minimal_pick, source_type="alpha_pick")
    assert min_tree["is_exact"] is True
    by_key = {n["key"]: n for n in min_tree["nodes"]}
    assert by_key["sentiment"]["available"] is False and by_key["sentiment"]["contribution"] == 0.0
    assert by_key["kap_catalyst"]["available"] is False and by_key["kap_catalyst"]["contribution"] == 0.0


def test_audit_trail_chain_integrity_and_tamper_detection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BIST_BOT_DISABLE_ENV_POSTGRES", "1")
    store = AuditTrailStore(db_path=tmp_path / "audit.db")
    empty_check = store.verify_chain()
    assert empty_check["valid"] is True
    assert empty_check["checked_count"] == 0

    e1 = store.record_event("SIGNAL_GENERATED", symbol="THYAO", actor="alpha_engine", price=310.5, weights={"trend": 0.3}, attribution_summary={"technical": 30.0}, rationale="Güçlü trend")
    e2 = store.record_event("ALERT_CREATED", symbol="ASELS", actor="user_1", price=85.0, rationale="Fiyat alarmı")
    e3 = store.record_event("MODEL_PROMOTED", symbol="PORTFOLIO", actor="evolution_engine", weights={"weight_trend": 0.32}, rationale="Genom terfisi")

    assert e1["prev_hash"] == GENESIS_HASH
    assert e2["prev_hash"] == e1["event_hash"]
    assert e3["prev_hash"] == e2["event_hash"]
    assert store.verify_chain()["valid"] is True
    assert store.count_events(event_type="SIGNAL_GENERATED") == 1
    assert store.get_event(e2["event_id"])["symbol"] == "ASELS"

    # Tamper rationale in DB and confirm detection
    store.db.execute("UPDATE audit_events SET rationale = ? WHERE seq = 2", ("TAHRIF EDILMIS",))
    broken = store.verify_chain()
    assert broken["valid"] is False
    assert broken["broken_at_seq"] == 2
    assert any(err["reason"] == "event_hash_mismatch" for err in broken["errors"])

    # Delete a middle row and confirm sequence gap & prev_hash break detection
    store2 = AuditTrailStore(db_path=tmp_path / "audit_del.db")
    store2.record_event("SIGNAL_GENERATED", symbol="THYAO", price=100.0)
    store2.record_event("REBALANCE", symbol="PORTFOLIO", price=0.0)
    store2.record_event("MODEL_PROMOTED", symbol="PORTFOLIO", price=0.0)
    store2.db.execute("DELETE FROM audit_events WHERE seq = 2")
    broken2 = store2.verify_chain()
    assert broken2["valid"] is False
    assert broken2["broken_at_seq"] == 3


def test_hypothesis_lab_safe_parsing_and_rejection() -> None:
    for bad_q in (
        "__import__('os').system('ls')",
        "eval('1+1')",
        "exec('x=1')",
        "RSI < 40; DROP TABLE audit_events",
        "open('/etc/passwd')",
        "lambda x: x > 0",
    ):
        res = run_hypothesis_lab(bad_q, _sample_records())
        assert res["safe"] is False
        assert res["verdict"] == "REJECTED"

    parsed = parse_hypothesis_query("F/K 10 altı ve ROE %20 üstü ve RSI 30 ile 50 arasında")
    assert parsed["safe"] is True
    fields = {c["field"] for c in parsed["conditions"]}
    assert {"pe_ratio", "roe_pct", "rsi"}.issubset(fields)

    lab = run_hypothesis_lab("RSI < 40 ve RVOL > 1.5", _sample_records(), target_metric="perf_1m_pct")
    assert lab["safe"] is True
    assert lab["n_match"] == 4
    assert lab["n_control"] == 4
    assert lab["mean_diff"] > 0
    assert lab["verdict"] == "SUPPORTED"

    low_sample = run_hypothesis_lab("RSI < 10", _sample_records(), target_metric="perf_1m_pct")
    assert low_sample["verdict"] == "INSUFFICIENT_DATA"


def test_alerts_evolution_and_ai_analyst_integrations(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BIST_BOT_DISABLE_ENV_POSTGRES", "1")
    db_path = tmp_path / "shared.db"
    audit = AuditTrailStore(db_path=db_path)
    alerts = AlertsStore(db_path=db_path, audit_store=audit)
    alerts.create_alert("THYAO", "PRICE_ABOVE", target_value=325.0, note="Kırılım alarmı", chat_id="u1")

    evo = EvolutionEngine(db_path=db_path, audit_store=audit)
    evo.record_genome_promotion_audit(evo.get_active_champion(), reason="Test terfisi")

    ev_types = {e["event_type"] for e in audit.list_events(limit=20)}
    assert "ALERT_CREATED" in ev_types
    assert "MODEL_PROMOTED" in ev_types
    assert audit.verify_chain()["valid"] is True

    xai = explain_signal_attribution_tr(_sample_signal_report())
    assert xai["attribution_tree"]["is_exact"] is True
    assert "THYAO" in xai["summary_tr"]

    hyp = answer_hypothesis_tr("RSI < 40 ve RVOL > 1.5", _sample_records(), target_metric="change_pct")
    assert hyp["safe"] is True
    assert hyp["verdict"] == "SUPPORTED"


def test_api_endpoints_xai_audit_and_hypothesis(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BIST_BOT_DISABLE_ENV_POSTGRES", "1")
    cfg = replace(DEFAULT_CONFIG, db_path=tmp_path / "api.db")
    app = create_app(config=cfg)
    client = TestClient(app)

    r_xai = client.get("/api/xai/attribution/THYAO?demo=true&record_audit=true")
    assert r_xai.status_code == 200
    d_xai = r_xai.json()
    assert d_xai["symbol"] == "THYAO"
    assert d_xai["attribution"]["is_exact"] is True

    r_hyp = client.post(
        "/api/hypothesis/run",
        json={"query": "RSI < 40 ve RVOL > 1.5", "target_metric": "perf_1m_pct", "records": _sample_records(), "demo": True},
    )
    assert r_hyp.status_code == 200
    assert r_hyp.json()["verdict"] == "SUPPORTED"

    r_bad = client.post(
        "/api/hypothesis/run",
        json={"query": "eval('1+1')", "records": _sample_records(), "demo": True},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["verdict"] == "REJECTED"

    r_events = client.get("/api/audit/events?limit=20")
    assert r_events.status_code == 200
    ev_types = {e["event_type"] for e in r_events.json()["events"]}
    assert "SIGNAL_GENERATED" in ev_types
    assert "HYPOTHESIS_RUN" in ev_types

    r_verify = client.get("/api/audit/verify")
    assert r_verify.status_code == 200
    assert r_verify.json()["valid"] is True
    assert r_verify.json()["checked_count"] >= 2
