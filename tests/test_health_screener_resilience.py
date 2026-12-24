"""Regression tests for /api/health, /api/boot-status, /api/screener/all 503 resilience."""

from __future__ import annotations

import sqlite3
import sys
import time
import types
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from bist_bot.api.app import _ResilienceGuardMiddleware, create_app
from bist_bot.config import BotConfig
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.data.yahoo_provider import YahooFinanceProvider
from bist_bot.db import check_db_health, warmup_db_connection


def _make_temp_cfg(tmp_path: Path) -> BotConfig:
    return BotConfig(
        db_path=tmp_path / "test_bot.db",
        cache_db_path=tmp_path / "test_cache.db",
    )


def _make_guarded_app(screener=None) -> FastAPI:
    app = FastAPI()
    app.add_middleware(_ResilienceGuardMiddleware, screener=screener)
    return app


def test_health_endpoint_normal_returns_200(tmp_path: Path) -> None:
    app = create_app(config=_make_temp_cfg(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    assert isinstance(resp.json(), dict)


def test_boot_status_endpoint_does_not_return_503(tmp_path: Path) -> None:
    app = create_app(config=_make_temp_cfg(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/api/boot-status")
    assert resp.status_code != 503


def test_middleware_converts_health_503_to_200_degraded() -> None:
    app = _make_guarded_app()

    @app.get("/api/health")
    async def _health():
        return JSONResponse(
            status_code=503,
            content={"status": "starting", "checks": {"db": "down"}},
        )

    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["ok"] is True
    assert data["liveness"] == "ok"
    assert data["readiness"] == "degraded"
    assert data["degraded"] is True
    assert data["original_status_code"] == 503
    assert data["checks"] == {"db": "down"}
    assert resp.headers.get("x-bist-resilience-fallback") == "1"


def test_middleware_converts_health_http_exception_503_to_200() -> None:
    app = _make_guarded_app()

    @app.get("/api/health")
    async def _health():
        raise HTTPException(status_code=503, detail="DB unreachable")

    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["ok"] is True
    assert data["detail"] == "DB unreachable"


def test_middleware_converts_health_unhandled_exception_to_200() -> None:
    app = _make_guarded_app()

    @app.get("/api/health")
    async def _health():
        raise RuntimeError("db crashed")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["ok"] is True
    assert data["liveness"] == "ok"
    assert data["readiness"] == "degraded"
    assert "RuntimeError" in data["fallback_reason"]


def test_middleware_screener_503_empty_cache_falls_back_to_catalog() -> None:
    empty_screener = types.SimpleNamespace(_cache={}, _last_live_rows=None)
    app = _make_guarded_app(screener=empty_screener)

    @app.get("/api/screener/all")
    async def _screener():
        return JSONResponse(status_code=503, content={"error": "cold cache"})

    with TestClient(app) as client:
        resp = client.get("/api/screener/all")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["ok"] is True
    assert data["degraded"] is True
    assert data["is_fallback"] is True
    assert data["source"] == "catalog_fallback"
    assert len(data["items"]) >= 30
    assert data["total"] == len(data["items"])
    assert data["summary"]["total"] == len(data["items"])


def test_middleware_screener_exception_uses_stale_cache() -> None:
    cached_item = {
        "symbol": "THYAO",
        "name": "Türk Hava Yolları",
        "price": 320.5,
        "change_pct": 1.8,
        "signal": "BUY",
    }
    warm_screener = types.SimpleNamespace(
        _cache={"all": (time.time() - 600, {"items": [cached_item]})},
        _last_live_rows=None,
    )
    app = _make_guarded_app(screener=warm_screener)

    @app.get("/api/screener/all")
    async def _screener():
        raise RuntimeError("upstream timeout")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/api/screener/all")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["source"] == "stale_cache_fallback"
    assert data["is_stale"] is True
    assert data["items"][0]["symbol"] == "THYAO"
    assert data["items"][0]["price"] == 320.5
    assert data["summary"]["buy"] == 1


def test_middleware_screener_uses_last_live_rows_when_cache_empty() -> None:
    live_row = {"symbol": "ASELS", "name": "Aselsan", "close": 92.4, "change_pct": -0.5, "signal": "HOLD"}
    screener = types.SimpleNamespace(
        _cache={},
        _last_live_rows=(time.time() - 120, [live_row], "yahoo_spark"),
    )
    app = _make_guarded_app(screener=screener)

    @app.get("/api/screener/all")
    async def _screener():
        return JSONResponse(status_code=503, content={})

    with TestClient(app) as client:
        resp = client.get("/api/screener/all")
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "yahoo_spark_stale_fallback"
    assert data["items"][0]["symbol"] == "ASELS"
    assert data["items"][0]["price"] == 92.4


def test_middleware_head_health_503_returns_200_empty_body() -> None:
    app = _make_guarded_app()

    @app.head("/api/health")
    async def _health_head():
        return JSONResponse(status_code=503, content={"status": "down"})

    with TestClient(app) as client:
        resp = client.head("/api/health")
    assert resp.status_code == 200
    assert resp.content == b""


def test_middleware_passthrough_normal_200_and_unguarded_503() -> None:
    app = _make_guarded_app()

    @app.get("/api/health")
    async def _health():
        return {"status": "ok", "custom": 123}

    @app.get("/api/other")
    async def _other():
        return JSONResponse(status_code=503, content={"status": "down"})

    with TestClient(app) as client:
        ok_resp = client.get("/api/health")
        other_resp = client.get("/api/other")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"status": "ok", "custom": 123}
    assert "x-bist-resilience-fallback" not in ok_resp.headers
    assert other_resp.status_code == 503


def test_db_warmup_uses_connect_timeout_and_never_raises(monkeypatch) -> None:
    captured: dict = {}

    class _DummyConn:
        def execute(self, sql: str) -> None:
            captured["sql"] = sql

        def close(self) -> None:
            captured["closed"] = True

    def _fake_connect(url: str, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _DummyConn()

    fake_psycopg = types.SimpleNamespace(connect=_fake_connect)
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setattr("bist_bot.db.is_postgres_active", lambda: True)
    monkeypatch.setattr("bist_bot.db.get_database_url", lambda: "postgresql://example/db")

    assert warmup_db_connection() is True
    assert captured["kwargs"] == {"connect_timeout": 3}
    assert captured["sql"] == "SELECT 1"
    assert captured["closed"] is True

    def _boom(url: str, **kwargs):
        raise ConnectionError("pg unreachable")

    fake_psycopg.connect = _boom
    assert warmup_db_connection() is False
    health = check_db_health()
    assert health["ok"] is False
    assert health["status"] == "degraded"
    assert health["backend"] == "postgres"
    assert "ConnectionError" in str(health["error"])


def test_db_health_sqlite_ok_and_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("bist_bot.db.is_postgres_active", lambda: False)
    ok_health = check_db_health(tmp_path / "ok.db")
    assert ok_health["ok"] is True
    assert ok_health["status"] == "ok"
    assert ok_health["backend"] == "sqlite"

    def _locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("bist_bot.db.sqlite3.connect", _locked)
    bad_health = check_db_health(tmp_path / "bad.db")
    assert bad_health["ok"] is False
    assert bad_health["status"] == "degraded"
    assert "OperationalError" in str(bad_health["error"])


def test_yahoo_provider_survives_sqlite_errors(tmp_path: Path, monkeypatch) -> None:
    def _locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("bist_bot.data.yahoo_provider.sqlite3.connect", _locked)
    provider = YahooFinanceProvider(config=_make_temp_cfg(tmp_path))
    assert provider._read_cache("THYAO:1d:2y", 3600) is None
    import pandas as pd

    df = pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [100]})
    provider._write_cache("THYAO:1d:2y", df)
    cached = provider._read_cache("THYAO:1d:2y", 3600)
    assert cached is not None and len(cached) == 1


def test_screener_snapshot_store_retries_after_init_error(tmp_path: Path, monkeypatch) -> None:
    def _locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("bist_bot.data.bist_screener.sqlite3.connect", _locked)
    screener = AllBistScreener(config=_make_temp_cfg(tmp_path))
    screener._ensure_snapshot_store()
    assert screener._snapshot_store_initialized is False
