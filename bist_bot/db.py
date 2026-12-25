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


def _get_pg_connect_timeout(default: int = 5) -> int:
    raw = os.getenv("DB_CONNECT_TIMEOUT_SEC", "").strip()
    if not raw:
        return default
    try:
        return max(1, int(float(raw)))
    except Exception:
        return default


def _connect_pg(url: str, *, connect_timeout: int = 5, row_factory: Any = None) -> Any:
    import psycopg

    kwargs: dict[str, Any] = {"connect_timeout": max(1, int(connect_timeout))}
    if row_factory is not None:
        kwargs["row_factory"] = row_factory
    return psycopg.connect(url, **kwargs)


_DB_WARMUP_STATE: dict[str, Any] = {
    "warmed": False,
    "ok": None,
    "backend": "unknown",
    "latency_ms": None,
    "error": None,
    "checked_at": None,
}


def get_db_warmup_state() -> dict[str, Any]:
    """Return a copy of the latest background DB warmup status."""
    return dict(_DB_WARMUP_STATE)


def get_db_backend_label() -> str:
    return "PostgreSQL (Kalıcı Bulut)" if is_postgres_active() else "SQLite (Yerel)"


def warmup_db_connection(sqlite_path: Path | None = None, timeout_sec: int = 3) -> bool:
    """Perform fast background database ping and connection pool warmup."""
    t0 = time.monotonic()
    pg_active = is_postgres_active()
    backend = "postgres" if pg_active else "sqlite"
    try:
        if pg_active:
            conn = _connect_pg(get_database_url(), connect_timeout=max(1, int(timeout_sec)))
            try:
                conn.execute("SELECT 1")
            finally:
                conn.close()
            _DB_WARMUP_STATE.update(
                {
                    "warmed": True,
                    "ok": True,
                    "backend": backend,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "error": None,
                    "checked_at": time.time(),
                }
            )
            return True
        if sqlite_path is not None:
            p = Path(sqlite_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(p, timeout=max(1.0, float(timeout_sec))) as conn:
                conn.execute("PRAGMA busy_timeout=3000")
                conn.execute("SELECT 1")
            _DB_WARMUP_STATE.update(
                {
                    "warmed": True,
                    "ok": True,
                    "backend": backend,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "error": None,
                    "checked_at": time.time(),
                }
            )
            return True
    except Exception as exc:
        _DB_WARMUP_STATE.update(
            {
                "warmed": True,
                "ok": False,
                "backend": backend,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "error": f"{type(exc).__name__}: {exc}",
                "checked_at": time.time(),
            }
        )
        return False
    _DB_WARMUP_STATE.update(
        {
            "warmed": True,
            "ok": False,
            "backend": backend,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": "sqlite_path_missing",
            "checked_at": time.time(),
        }
    )
    return False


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
        self._wal_initialized = False
        if not self.use_pg:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def backend(self) -> str:
        return "postgres" if self.use_pg else "sqlite"

    @contextmanager
    def connect(self) -> Iterator[Any]:
        if self.use_pg:
            from psycopg.rows import dict_row

            conn = _connect_pg(
                self.pg_url,
                connect_timeout=_get_pg_connect_timeout(5),
                row_factory=dict_row,
            )
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(self.sqlite_path, timeout=15.0)
            try:
                conn.execute("PRAGMA busy_timeout=15000")
                if not self._wal_initialized:
                    conn.execute("PRAGMA journal_mode=WAL")
                    self._wal_initialized = True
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
