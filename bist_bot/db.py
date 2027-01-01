"""Unified SQLite / PostgreSQL (Neon, Supabase) Database Helper (v5.0).

Uses PostgreSQL automatically when DATABASE_URL is configured and `psycopg` is installed,
otherwise seamlessly uses local SQLite with identical dict-row query ergonomics.
"""

from __future__ import annotations

import os
import re
import sqlite3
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


def _get_pg_connect_timeout() -> int:
    raw = os.getenv("DB_CONNECT_TIMEOUT", "5").strip()
    try:
        val = int(raw)
    except Exception:
        val = 5
    return max(1, min(30, val))


def _get_sqlite_timeout() -> float:
    raw = os.getenv("SQLITE_CONNECT_TIMEOUT", "5").strip()
    try:
        val = float(raw)
    except Exception:
        val = 5.0
    return max(1.0, min(30.0, val))


def get_db_backend_label() -> str:
    return "PostgreSQL (Kalıcı Bulut)" if is_postgres_active() else "SQLite (Yerel)"


def warmup_db_connection(sqlite_path: Path | None = None) -> bool:
    """Perform fast background database ping and connection pool warmup."""
    try:
        if is_postgres_active():
            import psycopg
            pg_timeout = min(3, _get_pg_connect_timeout())
            conn = psycopg.connect(get_database_url(), connect_timeout=pg_timeout)
            try:
                conn.execute("SELECT 1")
            finally:
                conn.close()
            return True
        elif sqlite_path:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(sqlite_path, timeout=_get_sqlite_timeout()) as conn:
                conn.execute("SELECT 1")
            return True
    except Exception:
        pass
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

            conn = psycopg.connect(
                self.pg_url,
                row_factory=dict_row,
                connect_timeout=_get_pg_connect_timeout(),
            )
            try:
                yield conn
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(self.sqlite_path, timeout=_get_sqlite_timeout())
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
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    def ping(self) -> bool:
        """Return True when the backing database responds to a lightweight query."""
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:
            return False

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

    def init_pit_schema(self) -> None:
        """Create bi-temporal Point-in-Time tables for EPIC-24 (SQLite & PostgreSQL compatible)."""
        stmts = [
            "CREATE TABLE IF NOT EXISTS pit_universe_history (symbol TEXT, index_name TEXT, entry_date TEXT, exit_date TEXT, disclosed_at TEXT, PRIMARY KEY(symbol, index_name, entry_date))",
            "CREATE TABLE IF NOT EXISTS pit_universe_membership (symbol TEXT, index_name TEXT, entry_date TEXT, exit_date TEXT, is_delisted INTEGER DEFAULT 0, delisted_date TEXT, disclosed_at TEXT, ingested_at TEXT, PRIMARY KEY(symbol, index_name, entry_date))",
            "CREATE TABLE IF NOT EXISTS corporate_actions (symbol TEXT, ex_date TEXT, action_type TEXT, ratio REAL, amount REAL, disclosed_at TEXT, PRIMARY KEY(symbol, ex_date, action_type))",
            "CREATE TABLE IF NOT EXISTS pit_corporate_actions (symbol TEXT, ex_date TEXT, action_type TEXT, ratio REAL DEFAULT 1.0, amount REAL DEFAULT 0.0, subscription_price REAL DEFAULT 0.0, disclosed_at TEXT, ingested_at TEXT, notes TEXT, PRIMARY KEY(symbol, ex_date, action_type))",
            "CREATE TABLE IF NOT EXISTS pit_fundamentals (symbol TEXT, effective_date TEXT, disclosed_at TEXT, payload TEXT, PRIMARY KEY(symbol, effective_date, disclosed_at))",
            "CREATE TABLE IF NOT EXISTS pit_fundamental_revisions (symbol TEXT, effective_date TEXT, disclosed_at TEXT, ingested_at TEXT, restatement_version INTEGER DEFAULT 1, payload TEXT, PRIMARY KEY(symbol, effective_date, disclosed_at, restatement_version))",
            "CREATE INDEX IF NOT EXISTS idx_pit_univ_mem_lookup ON pit_universe_membership (index_name, entry_date, exit_date)",
            "CREATE INDEX IF NOT EXISTS idx_pit_ca_lookup ON pit_corporate_actions (symbol, ex_date, disclosed_at)",
            "CREATE INDEX IF NOT EXISTS idx_pit_fund_rev_lookup ON pit_fundamental_revisions (symbol, effective_date, disclosed_at)",
        ]
        self.execute_script(stmts)
