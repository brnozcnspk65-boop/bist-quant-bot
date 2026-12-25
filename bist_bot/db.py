"""Unified SQLite / PostgreSQL (Neon, Supabase) Database Helper (v5.0).

Uses PostgreSQL automatically when DATABASE_URL is configured and `psycopg` is installed,
otherwise seamlessly uses local SQLite with identical dict-row query ergonomics.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def get_database_url() -> str:
    if os.getenv("BIST_BOT_DISABLE_ENV_POSTGRES", "").strip() == "1":
        return ""
    url = os.getenv("DATABASE_URL", "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


_PG_ACTIVE_CACHE: bool | None = None


def is_postgres_active() -> bool:
    global _PG_ACTIVE_CACHE
    if _PG_ACTIVE_CACHE is not None:
        return _PG_ACTIVE_CACHE
    url = get_database_url()
    if not url.startswith("postgresql://"):
        _PG_ACTIVE_CACHE = False
        return False
    try:
        import psycopg  # noqa: F401
        _PG_ACTIVE_CACHE = True
        return True
    except Exception:
        _PG_ACTIVE_CACHE = False
        return False


def get_db_backend_label() -> str:
    return "PostgreSQL (Kalıcı Bulut)" if is_postgres_active() else "SQLite (Yerel)"


_LAST_WARMUP_STATUS: dict[str, Any] = {
    "ok": None,
    "status": "uninitialized",
    "checked_at": None,
    "error": None,
}


def _get_pg_connect_timeout(default: int = 5) -> int:
    try:
        return max(2, min(30, int(os.getenv("DB_CONNECT_TIMEOUT", str(default)))))
    except Exception:
        return default


def warmup_db_connection(sqlite_path: Path | None = None) -> bool:
    """Perform fast background database ping and connection pool warmup."""
    checked_at = time.time()
    try:
        if is_postgres_active():
            import psycopg

            conn = psycopg.connect(get_database_url(), connect_timeout=3)
            try:
                conn.execute("SELECT 1")
            finally:
                conn.close()
            _LAST_WARMUP_STATUS.update({"ok": True, "status": "ok", "checked_at": checked_at, "error": None})
            return True
        elif sqlite_path:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(sqlite_path, timeout=3.0)
            try:
                conn.execute("PRAGMA busy_timeout=3000")
                conn.execute("SELECT 1")
            finally:
                conn.close()
            _LAST_WARMUP_STATUS.update({"ok": True, "status": "ok", "checked_at": checked_at, "error": None})
            return True
        _LAST_WARMUP_STATUS.update({"ok": True, "status": "idle", "checked_at": checked_at, "error": None})
        return True
    except Exception as exc:
        _LAST_WARMUP_STATUS.update({"ok": False, "status": "degraded", "checked_at": checked_at, "error": str(exc)[:200]})
        return False


def check_db_health(sqlite_path: Path | None = None, timeout: float = 2.0) -> dict[str, Any]:
    """Fast, fail-safe database readiness check that never raises."""
    t0 = time.perf_counter()
    pg = is_postgres_active()
    backend = "postgres" if pg else "sqlite"
    label = get_db_backend_label()
    try:
        if pg:
            import psycopg

            pg_timeout = max(1, int(round(timeout)))
            conn = psycopg.connect(get_database_url(), connect_timeout=pg_timeout)
            try:
                conn.execute("SELECT 1")
            finally:
                conn.close()
        elif sqlite_path is not None:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(sqlite_path, timeout=max(0.5, float(timeout)))
            try:
                conn.execute(f"PRAGMA busy_timeout={int(max(500, timeout * 1000))}")
                conn.execute("SELECT 1")
            finally:
                conn.close()
        return {
            "ok": True,
            "status": "ok",
            "backend": backend,
            "backend_label": label,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": None,
            "last_warmup": dict(_LAST_WARMUP_STATUS),
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "degraded",
            "backend": backend,
            "backend_label": label,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": str(exc)[:200],
            "last_warmup": dict(_LAST_WARMUP_STATUS),
        }


def _translate_sql_to_pg(sql: str) -> str:
    """Translate simple SQLite DDL/DML syntax to PostgreSQL syntax."""
    out = sql.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
    out = re.sub(r"INSERT\s+OR\s+REPLACE\s+INTO", "INSERT INTO", out, flags=re.IGNORECASE)
    # Replace ? placeholders with %s
    out = out.replace("?", "%s")
    return out


class UnifiedDB:
    """Thin DB wrapper supporting both SQLite and PostgreSQL for persistent user data."""

    def __init__(self, sqlite_path: Path, use_env_postgres: bool = True) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.pg_url = get_database_url() if use_env_postgres else ""
        self.use_pg = bool(self.pg_url.startswith("postgresql://") and is_postgres_active())
        if not self.use_pg:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def backend(self) -> str:
        return "postgres" if self.use_pg else "sqlite"

    @contextmanager
    def connect(self) -> Iterator[Any]:
        if self.use_pg:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.pg_url, row_factory=dict_row, connect_timeout=_get_pg_connect_timeout())
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(self.sqlite_path, timeout=5.0)
            try:
                conn.execute("PRAGMA busy_timeout=5000")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            except Exception:
                pass
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def execute_script(self, statements: list[str]) -> None:
        with self.connect() as conn:
            for stmt in statements:
                sql = _translate_sql_to_pg(stmt) if self.use_pg else stmt
                conn.execute(sql)

    def fetchall(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> list[dict[str, Any]]:
        q = _translate_sql_to_pg(sql) if self.use_pg else sql
        with self.connect() as conn:
            rows = conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    def fetchone(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> dict[str, Any] | None:
        q = _translate_sql_to_pg(sql) if self.use_pg else sql
        with self.connect() as conn:
            row = conn.execute(q, params).fetchone()
        return dict(row) if row is not None else None

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> int:
        q = _translate_sql_to_pg(sql) if self.use_pg else sql
        with self.connect() as conn:
            cur = conn.execute(q, params)
            return int(cur.rowcount or 0)

    def insert_returning_id(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> int:
        if self.use_pg:
            q = _translate_sql_to_pg(sql).rstrip().rstrip(";") + " RETURNING id"
            with self.connect() as conn:
                row = conn.execute(q, params).fetchone()
            return int(row["id"]) if row else 0
        with self.connect() as conn:
            cur = conn.execute(sql, params)
            return int(cur.lastrowid or 0)
