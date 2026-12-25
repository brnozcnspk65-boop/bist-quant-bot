"""Regression tests for /api/health, /api/screener/all 503 resilience, DB warmup, and screener status."""

from __future__ import annotations

import sqlite3
import sys
import threading
import types
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import bist_bot.db as db_mod
from bist_bot import __version__
from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.db import UnifiedDB, check_db_health, warmup_db_connection


def _replace_get_route(app, path: str, endpoint) -> None:
    app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != path]
    app.add_api_route(path, endpoint, methods=["GET"])


def test_warmup_db_connection_sqlite_success_and_error(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "warm.db"
    assert warmup_db_connection(db_path) is True
    assert db_mod._LAST_WARMUP_STATUS["ok"] is True
    assert db_mod._LAST_WARMUP_STATUS["status"] == "ok"

    def _boom(*args, **kwargs):
        raise sqlite3.OperationalError("locked")

    monkeypatch.setattr(db_mod.sqlite3, "connect", _boom)
    assert warmup_db_connection(db_path) is False
    assert db_mod._LAST_WARMUP_STATUS["ok"] is False
    assert db_mod._LAST_WARMUP_STATUS["status"] == "degraded"


def test_warmup_db_connection_postgres_uses_connect_timeout(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeConn:
        def execute(self, sql: str) -> None:
            captured["sql"] = sql

        def close(self) -> None:
            captured["closed"] = True

    def _fake_connect(url: str, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        assert "timeout" not in kwargs
        assert kwargs.get("connect_timeout") == 3
        return _FakeConn()

    fake_psycopg = types.ModuleType("psycopg")
    fake_psycopg.connect = _fake_connect
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://user:pass@localhost/bist")

    assert warmup_db_connection() is True
    assert captured["sql"] == "SELECT 1"
    assert captured["closed"] is True

    def _fail_connect(url: str, **kwargs):
        raise RuntimeError("pg unreachable")

    fake_psycopg.connect = _fail_connect
    assert warmup_db_connection() is False


def test_check_db_health_sqlite_and_failure(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "health.db"
    res = check_db_health(db_path, timeout=1.5)
    assert res["ok"] is True
    assert res["status"] == "ok"
    assert res["backend"] == "sqlite"
    assert res["latency_ms"] >= 0.0

    def _boom(*args, **kwargs):
        raise sqlite3.OperationalError("disk io error")

    monkeypatch.setattr(db_mod.sqlite3, "connect", _boom)
    bad = check_db_health(db_path, timeout=1.0)
    assert bad["ok"] is False
    assert bad["status"] == "degraded"
    assert "disk io error" in str(bad["error"])


def test_unified_db_sqlite_timeout_and_pg_connect_timeout(tmp_path: Path, monkeypatch) -> None:
    db = UnifiedDB(tmp_path / "udb.db", use_env_postgres=False)
    db.execute_script(["CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, name TEXT)"])
    db.execute("INSERT INTO t (name) VALUES (?)", ("THYAO",))
    row = db.fetchone("SELECT name FROM t WHERE id = ?", (1,))
    assert row is not None and row["name"] == "THYAO"

    captured: dict[str, object] = {}

    class _FakePGConn:
        def commit(self) -> None:
            pass

        def rollback(self) -> None:
            pass

        def close(self) -> None:
            pass

    fake_psycopg = types.ModuleType("psycopg")
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()

    def _fake_connect(url: str, **kwargs):
        captured.update(kwargs)
        return _FakePGConn()

    fake_psycopg.connect = _fake_connect
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)
    monkeypatch.setenv("DB_CONNECT_TIMEOUT", "4")

    pg_db = UnifiedDB(tmp_path / "pg.db", use_env_postgres=False)
    pg_db.use_pg = True
    pg_db.pg_url = "postgresql://user:pass@localhost/bist"
    with pg_db.connect():
        pass
    assert captured.get("connect_timeout") == 4


def test_screener_status_and_snapshot_store_threadsafe(tmp_path: Path) -> None:
    cfg = BotConfig(db_path=tmp_path / "s.db", cache_db_path=tmp_path / "sc.db")
    scr = AllBistScreener(config=cfg)
    cold = scr.get_status()
    assert cold["cache_entries"] == 0
    assert cold["has_cache_or_snapshot"] is False
    assert cold["snapshot_store_initialized"] is False

    errors: list[Exception] = []

    def _worker() -> None:
        try:
            scr._ensure_snapshot_store()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert scr.get_status()["snapshot_store_initialized"] is True

    scr._cache["demo"] = (1.0, {"items": []})
    warm = scr.get_status()
    assert warm["cache_entries"] == 1
    assert warm["has_cache_or_snapshot"] is True


def test_api_health_cold_start_and_503_degraded_fallback(tmp_path: Path) -> None:
    cfg = BotConfig(db_path=tmp_path / "api_h.db", cache_db_path=tmp_path / "api_hc.db")
    app = create_app(config=cfg)
    client = TestClient(app)
    normal = client.get("/api/health")
    assert normal.status_code == 200
    normal_data = normal.json()
    assert normal_data["version"] == __version__
    assert normal_data["universe_size"] >= 640

    app_503 = create_app(config=cfg)
    _replace_get_route(
        app_503,
        "/api/health",
        lambda: JSONResponse(status_code=503, content={"detail": "warming up"}),
    )
    r503 = TestClient(app_503).get("/api/health")
    assert r503.status_code == 200
    assert r503.headers.get("X-Bist-Health-Fallback") == "true"
    d503 = r503.json()
    assert d503["status"] == "degraded"
    assert d503["ok"] is True
    assert d503["healthy"] is True
    assert d503["degraded"] is True
    assert d503["version"] == __version__
    assert d503["universe_size"] >= 640
    assert d503["original_status_code"] == 503
    assert d503["detail"] == "warming up"

    app_exc = create_app(config=cfg)

    def _boom_health():
        raise RuntimeError("db connection reset")

    _replace_get_route(app_exc, "/api/health", _boom_health)
    rexc = TestClient(app_exc).get("/api/health")
    assert rexc.status_code == 200
    dexc = rexc.json()
    assert dexc["status"] == "degraded"
    assert dexc["degraded"] is True
    assert dexc["fallback_reason"] == "exception:RuntimeError"
    assert "db connection reset" in dexc["error"]


def test_api_screener_all_503_and_exception_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        AllBistScreener,
        "screen_all",
        lambda self, **kwargs: {
            "items": [{"symbol": f"BIST{i}", "price": 100.0 + i} for i in range(8)],
            "as_of": "2026-01-01T10:00:00+03:00",
            "source": "demo",
            "summary": {"count": 8},
            "regime": {"state": "NEUTRAL"},
        },
    )
    cfg = BotConfig(db_path=tmp_path / "api_s.db", cache_db_path=tmp_path / "api_sc.db")

    app_503 = create_app(config=cfg)

    def _raise_503():
        raise HTTPException(status_code=503, detail="screener busy")

    _replace_get_route(app_503, "/api/screener/all", _raise_503)
    r503 = TestClient(app_503).get("/api/screener/all")
    assert r503.status_code == 200
    assert r503.headers.get("X-Bist-Fallback") == "true"
    data = r503.json()
    assert data["is_demo_fallback"] is True
    assert data["fallback"] is True
    assert data["degraded"] is True
    assert data["fallback_reason"] == "http_503"
    assert len(data["items"]) == 8

    app_exc = create_app(config=cfg)

    def _raise_exc():
        raise RuntimeError("upstream timeout")

    _replace_get_route(app_exc, "/api/screener/all", _raise_exc)
    rexc = TestClient(app_exc).get("/api/screener/all")
    assert rexc.status_code == 200
    data_exc = rexc.json()
    assert data_exc["is_demo_fallback"] is True
    assert data_exc["fallback"] is True
    assert data_exc["degraded"] is True
    assert data_exc["fallback_reason"] == "exception:RuntimeError"
    assert len(data_exc["items"]) == 8

    def _double_fault(self, **kwargs):
        raise RuntimeError("demo also broken")

    monkeypatch.setattr(AllBistScreener, "screen_all", _double_fault)
    r_double = TestClient(app_503).get("/api/screener/all")
    assert r_double.status_code == 200
    d_double = r_double.json()
    assert d_double["is_demo_fallback"] is True
    assert d_double["degraded"] is True
    assert d_double["items"] == []
    assert d_double["source"] == "fallback_unavailable"
    assert "demo also broken" in d_double["fallback_error"]


def test_api_screener_all_fallback_respects_limit_param(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        AllBistScreener,
        "screen_all",
        lambda self, **kwargs: {
            "items": [{"symbol": f"SYM{i}", "price": 50.0 + i} for i in range(12)],
            "as_of": "2026-01-01T10:00:00+03:00",
            "source": "demo",
            "summary": {},
            "regime": {},
        },
    )
    cfg = BotConfig(db_path=tmp_path / "api_l.db", cache_db_path=tmp_path / "api_lc.db")
    app = create_app(config=cfg)
    _replace_get_route(
        app,
        "/api/screener/all",
        lambda: JSONResponse(status_code=503, content={"detail": "cold start"}),
    )
    resp = TestClient(app).get("/api/screener/all?limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_demo_fallback"] is True
    assert data["total"] == 12
    assert data["filtered"] == 5
    assert len(data["items"]) == 5
