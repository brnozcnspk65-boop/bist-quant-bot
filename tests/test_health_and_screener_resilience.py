from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.db import UnifiedDB


def test_health_endpoint_resilience(tmp_path):
    cfg = BotConfig(db_path=tmp_path / "res_health.db", cache_db_path=tmp_path / "res_cache.db")
    client = TestClient(create_app(config=cfg))
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "version" in data


def test_screener_all_endpoint_resilience(tmp_path):
    cfg = BotConfig(db_path=tmp_path / "res_scr.db", cache_db_path=tmp_path / "res_cache.db")
    client = TestClient(create_app(config=cfg))
    resp = client.get("/api/screener/all?demo=true")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data


def test_db_pg_fallback_on_failure(tmp_path):
    db_path = tmp_path / "test_fallback.db"
    db = UnifiedDB(sqlite_path=db_path, use_env_postgres=False)
    with db.connect() as conn:
        rows = conn.execute("SELECT 1 as val").fetchall()
        assert len(rows) == 1
