import pytest
import pandas as pd
import sqlite3
from bist_bot.data.point_in_time import PITManager

def test_pit_universe_filtering(tmp_path):
    db_path = tmp_path / "test_pit.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE pit_universe_history (symbol TEXT, index_name TEXT, entry_date TEXT, exit_date TEXT, disclosed_at TEXT)")
        conn.execute("INSERT INTO pit_universe_history VALUES ('THYAO', 'BIST30', '2020-01-01', NULL, '2020-01-01')")
        conn.execute("INSERT INTO pit_universe_history VALUES ('FROTO', 'BIST30', '2020-01-01', '2021-01-01', '2020-01-01')")
    
    pit = PITManager(str(db_path))
    u_2020 = pit.get_universe_at("2020-06-01", "BIST30")
    assert "THYAO" in u_2020
    assert "FROTO" in u_2020
    
    u_2022 = pit.get_universe_at("2022-01-01", "BIST30")
    assert "THYAO" in u_2022
    assert "FROTO" not in u_2022

def test_pit_fundamental_storage(tmp_path):
    db_path = tmp_path / "test_pit_f.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE pit_fundamentals (symbol TEXT, effective_date TEXT, disclosed_at TEXT, payload TEXT)")
    
    pit = PITManager(str(db_path))
    pit.record_fundamental_snapshot("THYAO", "2023-01-01", "2023-01-05", {"pe": 5.0})
    
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT payload FROM pit_fundamentals WHERE symbol='THYAO'").fetchone()
        assert "pe" in row[0]
