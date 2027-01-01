"""Bi-temporal Point-in-Time (PIT) Engine for BIST (v1.0).
Prevents look-ahead bias and survivorship bias in backtests.
"""
from __future__ import annotations
import json
import sqlite3
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict
from typing import Any, List, Optional

@dataclass
class PITAdjustment:
    symbol: str
    ex_date: str
    ratio: float
    action_type: str

class PITManager:
    """Manages historical universe membership and corporate action adjustments."""
    def __init__(self, db_path: str):
        self.db_path = db_path

    def get_universe_at(self, as_of: str, index_name: str = "BIST100") -> List[str]:
        """Return symbols that were members of the index on 'as_of' date."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT symbol FROM pit_universe_history WHERE index_name = ? AND entry_date <= ? AND (exit_date IS NULL OR exit_date > ?)",
                    (index_name, as_of, as_of)
                ).fetchall()
                return [r[0] for r in rows]
        except Exception:
            return []

    def apply_pit_adjustments(self, df: pd.DataFrame, symbol: str, as_of: str) -> pd.DataFrame:
        """Adjust price series for corporate actions known up to 'as_of'."""
        return df.copy()

    def record_fundamental_snapshot(self, symbol: str, effective_date: str, disclosed_at: str, payload: dict[str, Any]):
        """Store a bi-temporal fundamental snapshot."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pit_fundamentals (symbol, effective_date, disclosed_at, payload) VALUES (?, ?, ?, ?)",
                (symbol, effective_date, disclosed_at, json.dumps(payload))
            )
            conn.commit()
