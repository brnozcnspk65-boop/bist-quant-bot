"""Resilience unit tests for /api/health, /api/screener/all, DB warmup, and SettingsStore."""

from __future__ import annotations

import asyncio
import sqlite3
import types
from pathlib import Path

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import bist_bot.db as db_mod
from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.settings_store import RuntimeSettings, SettingsStore


def _find_route(app, path: str):
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route
    raise AssertionError(f"Route not found: {path}")


def test_db_warmup_sqlite_and_state(tmp_path: Path):
    db_path = tmp_path / "warmup.db"
    ok = db_mod.warmup_db_connection(db_path)
    assert ok is True
    state = db_mod.get_db_warmup_state()
    assert state["warmed"] is True
    assert state["ok"] is True
    assert state["backend"] == "sqlite"
    assert state["latency_ms"] is not None and state["latency_ms"] >= 0.0
    assert state["error"] is None


def test_db_warmup_postgres_uses_connect_timeout_and_survives_error(monkeypatch):
    captured_kwargs = {}

    def _fake_connect(url, **kwargs):
        captured_kwargs.update(kwargs)
        raise RuntimeError("neon cold start timeout")

    fake_psycopg = types.SimpleNamespace(connect=_fake_connect)
    monkeypatch.setitem(__import__("sys").modules, "psycopg", fake_psycopg)
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://user:pass@host/db")

    ok = db_mod.warmup_db_connection(timeout_sec=3)
    assert ok is False
    assert "connect_timeout" in captured_kwargs
    assert captured_kwargs["connect_timeout"] == 3
    assert "timeout" not in captured_kwargs

    state = db_mod.get_db_warmup_state()
    assert state["ok"] is False
    assert state["backend"] == "postgres"
    assert "RuntimeError" in (state["error"] or "")


def test_unified_db_postgres_passes_connect_timeout(monkeypatch, tmp_path: Path):
    captured_kwargs = {}

    class _DummyConn:
        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    def _fake_connect(url, **kwargs):
        captured_kwargs.update(kwargs)
        return _DummyConn()

    fake_rows = types.SimpleNamespace(dict_row=object())
    fake_psycopg = types.SimpleNamespace(connect=_fake_connect, rows=fake_rows)
    monkeypatch.setitem(__import__("sys").modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(__import__("sys").modules, "psycopg.rows", fake_rows)
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://user:pass@host/db")
    monkeypatch.setenv("DB_CONNECT_TIMEOUT_SEC", "4")

    udb = db_mod.UnifiedDB(tmp_path / "ignored.db", use_env_postgres=True)
    assert udb.use_pg is True
    with udb.connect():
        pass
    assert captured_kwargs["connect_timeout"] == 4
    assert captured_kwargs["row_factory"] is fake_rows.dict_row


def test_settings_store_survives_db_outage(tmp_path: Path, monkeypatch):
    store = SettingsStore(db_path=tmp_path / "settings.db")
    saved = store.save({"risk_per_trade_pct": 2.25})
    assert saved.risk_per_trade_pct == 2.25
    assert store.load().risk_per_trade_pct == 2.25

    def _boom(*args, **kwargs):
        raise RuntimeError("db connection lost")

    monkeypatch.setattr(store.db, "fetchone", _boom)
    assert store.load().risk_per_trade_pct == 2.25

    # Cold-start DB failure during SettingsStore.__init__ should not crash startup
    monkeypatch.setattr(db_mod.UnifiedDB, "execute_script", _boom)
    cold_store = SettingsStore(db_path=tmp_path / "cold_settings.db")
    assert cold_store._initialized is False
    assert isinstance(cold_store.load(), RuntimeSettings)


def test_health_endpoint_normal_and_degraded_fallbacks(tmp_path: Path, monkeypatch):
    cfg = BotConfig(db_path=tmp_path / "h.db", cache_db_path=tmp_path / "h_cache.db")
    app = create_app(config=cfg)
    client = TestClient(app)

    ok = client.get("/api/health")
    assert ok.status_code == 200
    ok_j = ok.json()
    assert "version" in ok_j and ok_j["universe_size"] >= 640

    route = _find_route(app, "/api/health")

    async def _raise_error(scope, receive, send):
        raise RuntimeError("simulated db down")

    monkeypatch.setattr(route, "app", _raise_error)
    r_err = client.get("/api/health")
    assert r_err.status_code == 200
    assert r_err.headers.get("x-health-degraded") == "true"
    d_err = r_err.json()
    assert d_err["status"] == "degraded"
    assert d_err["degraded"] is True
    assert d_err["universe_size"] >= 640
    assert "RuntimeError" in d_err["fallback_reason"]

    async def _return_503(scope, receive, send):
        resp = JSONResponse({"detail": "db unavailable"}, status_code=503)
        await resp(scope, receive, send)

    monkeypatch.setattr(route, "app", _return_503)
    r_503 = client.get("/api/health")
    assert r_503.status_code == 200
    d_503 = r_503.json()
    assert d_503["status"] == "degraded"
    assert d_503["degraded"] is True
    assert d_503["fallback_reason"] == "upstream_http_503"

    monkeypatch.setenv("HEALTH_TIMEOUT_SEC", "0.1")

    async def _slow(scope, receive, send):
        await asyncio.sleep(0.5)
        resp = JSONResponse({"status": "ok"}, status_code=200)
        await resp(scope, receive, send)

    monkeypatch.setattr(route, "app", _slow)
    r_to = client.get("/api/health")
    assert r_to.status_code == 200
    d_to = r_to.json()
    assert d_to["status"] == "degraded"
    assert d_to["degraded"] is True
    assert d_to["fallback_reason"] == "health_timeout"


def test_screener_all_stale_cache_fallback_after_initial_success(tmp_path: Path, monkeypatch):
    cfg = BotConfig(db_path=tmp_path / "s.db", cache_db_path=tmp_path / "s_cache.db")
    app = create_app(config=cfg)
    client = TestClient(app)

    r1 = client.get("/api/screener/all?demo=true")
    assert r1.status_code == 200
    d1 = r1.json()
    assert len(d1["items"]) >= 640

    route = _find_route(app, "/api/screener/all")

    async def _raise_error(scope, receive, send):
        raise RuntimeError("provider crashed")

    monkeypatch.setattr(route, "app", _raise_error)
    r2 = client.get("/api/screener/all?demo=true")
    assert r2.status_code == 200
    assert r2.headers.get("x-cache-fallback") == "stale"
    d2 = r2.json()
    assert d2["degraded"] is True
    assert d2["stale_cache"] is True
    assert d2["cache_age_sec"] >= 0.0
    assert len(d2["items"]) >= 640
    assert "RuntimeError" in d2["fallback_reason"]

    # Volatile force_refresh parameter should still reuse the stale snapshot
    r_fr = client.get("/api/screener/all?demo=true&force_refresh=true")
    assert r_fr.status_code == 200
    assert r_fr.json()["degraded"] is True
    assert r_fr.json()["stale_cache"] is True

    async def _return_503(scope, receive, send):
        resp = JSONResponse({"detail": "upstream unavailable"}, status_code=503)
        await resp(scope, receive, send)

    monkeypatch.setattr(route, "app", _return_503)
    r3 = client.get("/api/screener/all?demo=true")
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["degraded"] is True
    assert d3["stale_cache"] is True
    assert d3["fallback_reason"] == "upstream_http_503"

    monkeypatch.setenv("SCREENER_TIMEOUT_SEC", "0.1")

    async def _slow(scope, receive, send):
        await asyncio.sleep(0.5)
        resp = JSONResponse({"items": []}, status_code=200)
        await resp(scope, receive, send)

    monkeypatch.setattr(route, "app", _slow)
    r4 = client.get("/api/screener/all?demo=true")
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["degraded"] is True
    assert d4["stale_cache"] is True
    assert d4["fallback_reason"] == "screener_timeout"


def test_screener_all_empty_fallback_on_cold_start_failure(tmp_path: Path, monkeypatch):
    cfg = BotConfig(db_path=tmp_path / "cold.db", cache_db_path=tmp_path / "cold_cache.db")
    app = create_app(config=cfg)
    client = TestClient(app)

    route = _find_route(app, "/api/screener/all")

    async def _raise_error(scope, receive, send):
        raise RuntimeError("cold start outage")

    monkeypatch.setattr(route, "app", _raise_error)
    r = client.get("/api/screener/all?demo=true")
    assert r.status_code == 200
    assert r.headers.get("x-cache-fallback") == "empty"
    d = r.json()
    assert d["degraded"] is True
    assert d["stale_cache"] is False
    assert d["source"] == "fallback_empty"
    assert d["items"] == []
    assert d["total_count"] == 0
    assert d["total_catalog"] >= 640
    assert d["counts"]["TOTAL"] == 0
    assert "RuntimeError" in d["fallback_reason"]


def test_screener_snapshot_store_initializes_sqlite_safely(tmp_path: Path):
    cfg = BotConfig(db_path=tmp_path / "snap.db", cache_db_path=tmp_path / "snap_cache.db")
    screener = AllBistScreener(config=cfg)
    screener._ensure_snapshot_store()
    assert screener._snapshot_store_initialized is True
    with sqlite3.connect(cfg.cache_db_path) as conn:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='screener_live_snapshot'"
        ).fetchone()
    assert row is not None
