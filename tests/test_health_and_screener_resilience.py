"""Resilience tests guarding /api/health, /api/screener/all, DB warmup/timeouts, and live fallback."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import bist_bot.db as db_mod
from bist_bot.alerts_store import AlertsStore
from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.bist_screener import AllBistScreener, LivePatchedMarketProvider
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.settings_store import RuntimeSettings, SettingsStore


class _FakePgConn:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def execute(self, sql: str, params=None):
        self.queries.append(sql)
        return self

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


def _install_fake_psycopg(monkeypatch: pytest.MonkeyPatch, connect_fn) -> None:
    fake_psycopg = types.ModuleType("psycopg")
    fake_psycopg.connect = connect_fn
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)


def test_warmup_db_connection_postgres_uses_connect_timeout_and_select_1(monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}
    fake_conn = _FakePgConn()

    def _fake_connect(url: str, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return fake_conn

    _install_fake_psycopg(monkeypatch, _fake_connect)
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://u:p@localhost/testdb")

    assert db_mod.warmup_db_connection() is True
    assert "timeout" not in captured["kwargs"]
    assert captured["kwargs"].get("connect_timeout") == 3
    assert "SELECT 1" in fake_conn.queries
    assert fake_conn.closed is True


def test_warmup_db_connection_postgres_failure_returns_false(monkeypatch: pytest.MonkeyPatch):
    def _failing_connect(url: str, **kwargs):
        raise TimeoutError("connect timed out")

    _install_fake_psycopg(monkeypatch, _failing_connect)
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://u:p@localhost/testdb")

    assert db_mod.warmup_db_connection() is False


def test_warmup_db_connection_sqlite_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: False)
    db_file = tmp_path / "warm.db"
    assert db_mod.warmup_db_connection(db_file) is True
    assert db_file.exists()


def test_unified_db_postgres_passes_connect_timeout_and_ping(monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}
    fake_conn = _FakePgConn()

    def _fake_connect(url: str, **kwargs):
        captured["kwargs"] = kwargs
        return fake_conn

    _install_fake_psycopg(monkeypatch, _fake_connect)
    monkeypatch.delenv("BIST_BOT_DISABLE_ENV_POSTGRES", raising=False)
    monkeypatch.setenv("DB_CONNECT_TIMEOUT", "7")
    monkeypatch.setattr(db_mod, "is_postgres_active", lambda: True)
    monkeypatch.setattr(db_mod, "get_database_url", lambda: "postgresql://u:p@localhost/testdb")

    db = db_mod.UnifiedDB(Path("/tmp/unused.db"), use_env_postgres=True)
    assert db.use_pg is True
    assert db.ping() is True
    assert captured["kwargs"].get("connect_timeout") == 7
    assert fake_conn.closed is True

    def _boom(url: str, **kwargs):
        raise RuntimeError("pg unavailable")

    _install_fake_psycopg(monkeypatch, _boom)
    assert db.ping() is False


def test_unified_db_sqlite_ping(tmp_path: Path):
    db = db_mod.UnifiedDB(tmp_path / "local.db", use_env_postgres=False)
    assert db.use_pg is False
    assert db.ping() is True


def test_settings_store_cold_start_timeout_degrades_and_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig_init = SettingsStore._init_db
    fail = {"active": True}

    def _flaky_init(self):
        if fail["active"]:
            raise TimeoutError("DB cold start")
        return orig_init(self)

    monkeypatch.setattr(SettingsStore, "_init_db", _flaky_init)
    store = SettingsStore(db_path=tmp_path / "settings.db")
    assert store._schema_ready is False
    assert store.load() == RuntimeSettings()

    fail["active"] = False
    saved = store.save({"risk_per_trade_pct": 2.25})
    assert store._schema_ready is True
    assert saved.risk_per_trade_pct == 2.25
    assert store.load().risk_per_trade_pct == 2.25


def test_alerts_store_cold_start_timeout_degrades_and_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig_init = AlertsStore._init_db
    fail = {"active": True}

    def _flaky_init(self):
        if fail["active"]:
            raise TimeoutError("DB cold start")
        return orig_init(self)

    monkeypatch.setattr(AlertsStore, "_init_db", _flaky_init)
    store = AlertsStore(db_path=tmp_path / "alerts.db")
    assert store._schema_ready is False
    assert store.get_watchlist("u1") == []
    assert store.get_watchlist_details("u1") == []
    assert store.get_all_watchlists() == {}
    assert store.list_alerts("u1") == []
    assert store.list_subscribers("morning") == []
    assert store.get_favorite_notes("u1") == {}

    fail["active"] = False
    wl = store.add_watchlist("THYAO", chat_id="u1", added_price=300.0)
    assert store._schema_ready is True
    assert "THYAO" in wl


def test_alerts_store_postgres_alter_uses_if_not_exists(monkeypatch: pytest.MonkeyPatch):
    executed: list[str] = []

    class _StubDB:
        use_pg = True

        def execute_script(self, stmts):
            executed.extend(stmts)

        def execute(self, sql, params=()):
            executed.append(sql)
            return 0

    store = object.__new__(AlertsStore)
    store.db = _StubDB()
    store._schema_ready = False
    store._init_db()

    assert store._schema_ready is True
    assert any("ADD COLUMN IF NOT EXISTS added_price REAL" in s for s in executed)


def test_screener_snapshot_store_retries_after_transient_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = BotConfig(db_path=tmp_path / "main.db", cache_db_path=tmp_path / "cache.db")
    screener = AllBistScreener(config=cfg)
    calls = {"n": 0}
    orig_init = screener._init_snapshot_store

    def _flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            return False
        return orig_init()

    monkeypatch.setattr(screener, "_init_snapshot_store", _flaky)
    screener._ensure_snapshot_store()
    assert screener._snapshot_store_initialized is False
    screener._ensure_snapshot_store()
    assert screener._snapshot_store_initialized is True
    assert calls["n"] == 2


def test_live_patched_market_provider_survives_screener_errors():
    class _BrokenScreener:
        def patch_df_with_live_bar(self, *args, **kwargs):
            raise RuntimeError("live feed down")

        def patch_benchmark_with_live(self, *args, **kwargs):
            raise RuntimeError("benchmark feed down")

        def patch_usdtry_with_live(self, *args, **kwargs):
            raise RuntimeError("fx feed down")

        def get_live_bar(self, *args, **kwargs):
            raise RuntimeError("spark down")

    base = DemoMarketDataProvider()
    prov = LivePatchedMarketProvider(base, _BrokenScreener())

    r_stock = prov.get_ohlcv("THYAO", timeframe="1d")
    assert not r_stock.df.empty

    r_bench = prov.get_benchmark(timeframe="1d")
    assert not r_bench.df.empty

    r_many = prov.get_many_ohlcv(["THYAO", "GARAN"], timeframe="1d")
    assert set(r_many.keys()) == {"THYAO", "GARAN"}
    assert all(not v.df.empty for v in r_many.values())


def test_api_health_and_screener_not_503_on_cold_start_and_db_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _fail_settings(self):
        raise TimeoutError("settings DB timeout")

    def _fail_alerts(self):
        raise TimeoutError("alerts DB timeout")

    monkeypatch.setattr(SettingsStore, "_init_db", _fail_settings)
    monkeypatch.setattr(AlertsStore, "_init_db", _fail_alerts)

    cfg = BotConfig(db_path=tmp_path / "api.db", cache_db_path=tmp_path / "api_cache.db")
    client = TestClient(create_app(config=cfg))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.status_code != 503
    h_json = health.json()
    assert isinstance(h_json.get("version"), str)
    assert h_json.get("universe_size", 0) >= 500

    screener_resp = client.get("/api/screener/all?demo=true")
    assert screener_resp.status_code == 200
    assert screener_resp.status_code != 503
    s_json = screener_resp.json()
    assert isinstance(s_json.get("items"), list)
    assert len(s_json["items"]) > 0
