"""Regression tests for DB warmup, cold-start resilience, and /api/health availability."""

from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from bist_bot import db as db_mod
from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.data.yahoo_provider import YahooFinanceProvider
from bist_bot.settings_store import RuntimeSettings, SettingsStore


def test_warmup_db_connection_uses_connect_timeout_for_psycopg3(monkeypatch) -> None:
    captured: dict[str, object] = {"executed": [], "closed": False}

    class _FakeConn:
        def execute(self, sql: str) -> None:
            captured["executed"].append(sql)

        def close(self) -> None:
            captured["closed"] = True

    def _fake_connect(dsn: str, connect_timeout: int = 0):
        captured["dsn"] = dsn
        captured["connect_timeout"] = connect_timeout
        return _FakeConn()

    fake_psycopg = types.SimpleNamespace(connect=_fake_connect)
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://u:p@localhost:5432/bist")

    assert db_mod.warmup_db_connection() is True
    assert captured["connect_timeout"] == 3
    assert captured["executed"] == ["SELECT 1"]
    assert captured["closed"] is True


def test_warmup_db_connection_returns_false_when_postgres_unreachable(monkeypatch) -> None:
    def _failing_connect(dsn: str, connect_timeout: int = 0):
        raise RuntimeError("connection refused")

    fake_psycopg = types.SimpleNamespace(connect=_failing_connect)
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://u:p@localhost:5432/bist")

    assert db_mod.warmup_db_connection() is False


def test_warmup_db_connection_sqlite_and_unified_db_pg_timeout(tmp_path: Path, monkeypatch) -> None:
    sqlite_path = tmp_path / "warmup.db"
    assert db_mod.warmup_db_connection(sqlite_path) is True

    captured: dict[str, object] = {}

    class _FakeConn:
        def commit(self) -> None:
            captured["committed"] = True

        def rollback(self) -> None:
            captured["rolled_back"] = True

        def close(self) -> None:
            captured["closed"] = True

    def _fake_connect(dsn: str, row_factory=None, connect_timeout: int = 0):
        captured["dsn"] = dsn
        captured["connect_timeout"] = connect_timeout
        captured["row_factory"] = row_factory
        return _FakeConn()

    fake_psycopg = types.SimpleNamespace(connect=_fake_connect)
    fake_rows = types.SimpleNamespace(dict_row=object())
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)
    monkeypatch.setenv("DB_CONNECT_TIMEOUT_SEC", "4")

    udb = db_mod.UnifiedDB(tmp_path / "unused.db", use_env_postgres=False)
    udb.use_pg = True
    udb.pg_url = "postgresql://u:p@localhost:5432/bist"

    with udb.connect():
        pass

    assert captured["connect_timeout"] == 4
    assert captured["committed"] is True
    assert captured["closed"] is True


def test_settings_store_survives_cold_start_db_outage_and_recovers(tmp_path: Path, monkeypatch) -> None:
    original_exec_script = db_mod.UnifiedDB.execute_script

    def _fail_exec_script(self, statements):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db_mod.UnifiedDB, "execute_script", _fail_exec_script)
    store = SettingsStore(db_path=tmp_path / "settings.db")
    assert store._db_ready is False

    loaded = store.load()
    assert loaded == RuntimeSettings()

    monkeypatch.setattr(db_mod.UnifiedDB, "execute_script", original_exec_script)
    saved = store.save({"risk_per_trade_pct": 2.25})
    assert saved.risk_per_trade_pct == 2.25
    assert store._db_ready is True
    assert store.load().risk_per_trade_pct == 2.25


def test_yahoo_provider_survives_cache_sqlite_failure(tmp_path: Path, monkeypatch) -> None:
    def _fail_connect(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sqlite3, "connect", _fail_connect)
    cfg = BotConfig(db_path=tmp_path / "bot.db", cache_db_path=tmp_path / "cache.db")
    provider = YahooFinanceProvider(config=cfg, allow_demo_fallback=True)

    assert provider._cache_initialized is False
    assert provider._read_cache("THYAO:1d:2y", 3600) is None

    df = pd.DataFrame(
        {"Open": [100.0], "High": [102.0], "Low": [99.0], "Close": [101.0], "Volume": [1000]},
        index=pd.to_datetime(["2025-01-02"]),
    )
    provider._write_cache("THYAO:1d:2y", df)
    cached = provider._read_cache("THYAO:1d:2y", 3600)
    assert cached is not None
    assert len(cached) == 1
    assert float(cached["Close"].iloc[0]) == 101.0


def test_screener_snapshot_store_survives_locked_db(tmp_path: Path, monkeypatch) -> None:
    def _fail_connect(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sqlite3, "connect", _fail_connect)
    cfg = BotConfig(db_path=tmp_path / "bot.db", cache_db_path=tmp_path / "cache.db")
    screener = AllBistScreener(config=cfg)
    rows = [{"symbol": f"SYM{i}", "close": 10.0 + i} for i in range(60)]

    screener._save_live_snapshot(rows, "test_source")
    assert screener._last_live_rows is not None
    assert len(screener._last_live_rows[1]) == 60
    assert screener._last_live_rows[2] == "test_source"


def test_api_health_returns_200_under_cold_start_and_db_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(db_mod, "warmup_db_connection", lambda sqlite_path=None: False)

    def _fail_settings_init(self) -> None:
        raise sqlite3.OperationalError("db unavailable")

    monkeypatch.setattr(SettingsStore, "_init_db", _fail_settings_init)
    cfg = BotConfig(db_path=tmp_path / "bot.db", cache_db_path=tmp_path / "cache.db")
    app = create_app(cfg)

    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        payload = resp.json()
        assert isinstance(payload, dict)
