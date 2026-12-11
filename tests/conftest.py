"""Pytest session isolation: never allow automated tests to touch live PostgreSQL (Neon)."""

from __future__ import annotations

import os

# Clear production PostgreSQL env vars BEFORE any bist_bot module is imported by test files.
os.environ.pop("DATABASE_URL", None)
os.environ.pop("POSTGRES_URL", None)
os.environ["BIST_BOT_DISABLE_ENV_POSTGRES"] = "1"


def pytest_configure(config):  # noqa: ARG001
    os.environ.pop("DATABASE_URL", None)
    os.environ.pop("POSTGRES_URL", None)
    os.environ["BIST_BOT_DISABLE_ENV_POSTGRES"] = "1"
    try:
        import bist_bot.db as db_mod

        db_mod._PG_ACTIVE_CACHE = False
    except Exception:
        pass
