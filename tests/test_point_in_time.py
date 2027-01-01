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


def _make_synthetic_ohlcv(start: str = "2023-01-02", periods: int = 160, base: float = 100.0) -> pd.DataFrame:
    import numpy as np

    idx = pd.bdate_range(start=start, periods=periods)
    t = np.arange(periods, dtype=float)
    close = base * (1.0 + 0.0015 * t + 0.03 * np.sin(t / 5.0))
    open_p = close * 0.995
    high_p = close * 1.015
    low_p = close * 0.985
    vol = np.full(periods, 2_000_000.0)
    return pd.DataFrame(
        {"Open": open_p, "High": high_p, "Low": low_p, "Close": close, "Volume": vol},
        index=idx,
    )


def test_pit_delisting_and_lookahead_universe(tmp_path):
    pit = PITManager(str(tmp_path / "pit_univ.db"))
    pit.record_universe_membership(
        "KOZAA", "BIST30", "2020-01-01", exit_date="2022-06-01", is_delisted=True, delisted_date="2022-06-01", disclosed_at="2020-01-01"
    )
    pit.record_universe_membership("ASTOR", "BIST30", "2023-02-01", disclosed_at="2023-02-01")

    u_2021 = pit.get_universe_at("2021-06-01", "BIST30", include_delisted=True)
    assert "KOZAA" in u_2021
    assert "ASTOR" not in u_2021

    assert pit.is_delisted_at("KOZAA", "2022-06-01") is True
    assert pit.is_delisted_at("KOZAA", "2021-06-01") is False
    assert "KOZAA" in pit.get_delisted_symbols_at("2022-06-01", "BIST30")


def test_pit_fundamental_restatement_and_zero_lookahead(tmp_path):
    pit = PITManager(str(tmp_path / "pit_restatement.db"))
    pit.record_fundamental_snapshot("EREGL", "2023-12-31", "2024-02-15", {"pe_ratio": 8.5, "roe_pct": 18.0}, restatement_version=1)
    pit.record_fundamental_snapshot("EREGL", "2023-12-31", "2024-04-10", {"pe_ratio": 9.8, "roe_pct": 15.2}, restatement_version=2)
    pit.record_fundamental_snapshot("EREGL", "2024-03-31", "2024-05-05", {"pe_ratio": 7.1, "roe_pct": 21.0}, restatement_version=1)

    assert pit.get_fundamentals_at("EREGL", as_of="2024-02-01") is None

    rec_mar = pit.get_fundamental_record_at("EREGL", as_of="2024-03-01")
    assert rec_mar is not None
    assert rec_mar["restatement_version"] == 1
    assert rec_mar["payload"]["pe_ratio"] == 8.5

    rec_apr = pit.get_fundamental_record_at("EREGL", as_of="2024-04-15")
    assert rec_apr is not None
    assert rec_apr["restatement_version"] == 2
    assert rec_apr["payload"]["pe_ratio"] == 9.8

    hist_apr = pit.get_fundamental_history("EREGL", as_of="2024-04-15")
    assert len(hist_apr) == 2


def test_pit_corporate_actions_split_bonus_dividend_rights(tmp_path):
    pit = PITManager(str(tmp_path / "pit_ca.db"))
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 50.0, 51.0],
            "High": [102.0, 102.0, 52.0, 53.0],
            "Low": [98.0, 98.0, 49.0, 50.0],
            "Close": [100.0, 100.0, 50.0, 52.0],
            "Volume": [1000.0, 1000.0, 2000.0, 2100.0],
        },
        index=dates,
    )
    pit.record_corporate_action("SASA", "2024-01-04", "BEDELSIZ", ratio=2.0, disclosed_at="2024-01-03")
    pit.record_corporate_action("SASA", "2024-01-05", "DIVIDEND", amount=5.0, disclosed_at="2024-01-05")

    adj_04, meta_04 = pit.apply_pit_adjustments_with_meta(df, "SASA", as_of="2024-01-04", adjusted=True)
    assert len(adj_04) == 3
    assert len(meta_04) == 1
    assert adj_04.loc[dates[0], "Close"] == pytest.approx(50.0, rel=1e-4)
    assert adj_04.loc[dates[0], "Volume"] == pytest.approx(2000.0, rel=1e-4)
    assert adj_04.loc[dates[2], "Close"] == pytest.approx(50.0, rel=1e-4)

    raw_04 = pit.apply_pit_adjustments(df, "SASA", as_of="2024-01-04", adjusted=False)
    assert raw_04.loc[dates[0], "Close"] == pytest.approx(100.0, rel=1e-4)

    adj_05, meta_05 = pit.apply_pit_adjustments_with_meta(df, "SASA", as_of="2024-01-05", adjusted=True)
    assert len(meta_05) == 2
    assert adj_05.loc[dates[2], "Close"] == pytest.approx(45.0, rel=1e-4)

    pit_rights = PITManager(str(tmp_path / "pit_rights.db"))
    pit_rights.record_corporate_action("TEST", "2024-01-04", "BEDELLI", ratio=2.0, subscription_price=10.0, disclosed_at="2024-01-03")
    adj_r, _ = pit_rights.apply_pit_adjustments_with_meta(df, "TEST", as_of="2024-01-04", adjusted=True)
    # TERP = (100 + 1*10) / 2 = 55 -> factor = 0.55
    assert adj_r.loc[dates[0], "Close"] == pytest.approx(55.0, rel=1e-4)


def test_yahoo_and_fundamental_provider_pit(tmp_path, monkeypatch):
    from bist_bot.config import BotConfig
    from bist_bot.data.base import OHLCVResult
    from bist_bot.data.fundamentals import FundamentalProvider
    from bist_bot.data.yahoo_provider import YahooFinanceProvider

    cfg = BotConfig()
    cfg.cache_db_path = tmp_path / "cache.db"
    yp = YahooFinanceProvider(config=cfg, allow_demo_fallback=False)
    pit = PITManager(str(cfg.cache_db_path))
    pit.record_corporate_action("AKBNK", "2023-04-03", "SPLIT", ratio=2.0, disclosed_at="2023-03-30")
    pit.record_universe_membership("AKBNK", "BIST30", "2020-01-01", disclosed_at="2020-01-01")

    synth = _make_synthetic_ohlcv("2023-01-02", periods=100, base=40.0)
    monkeypatch.setattr(
        yp,
        "get_ohlcv",
        lambda sym, timeframe="1d", period=None, force_refresh=False, adjusted=True: OHLCVResult(
            symbol="AKBNK", timeframe=timeframe, df=synth, source="mock"
        ),
    )
    pit_res = yp.get_pit_ohlcv("AKBNK", as_of="2023-04-10", adjusted=True)
    assert not pit_res.df.empty
    assert str(pit_res.df.index.max())[:10] <= "2023-04-10"
    assert "pit" in pit_res.source
    assert "AKBNK" in yp.get_pit_universe("2023-04-10", "BIST30")
    assert len(yp.get_corporate_actions("AKBNK", as_of="2023-04-10")) == 1

    fp = FundamentalProvider(config=cfg)
    fp.record_pit_fundamental("AKBNK", "2023-12-31", "2024-02-10", {"pe_ratio": 6.0, "roe_pct": 32.0}, restatement_version=1)
    fp.record_pit_fundamental("AKBNK", "2023-12-31", "2024-03-20", {"pe_ratio": 7.5, "roe_pct": 28.0}, restatement_version=2)
    p_feb = fp.get_pit_fundamental("AKBNK", as_of="2024-02-15")
    assert p_feb is not None and p_feb.pe_ratio == 6.0
    p_apr = fp.get_pit_fundamental("AKBNK", as_of="2024-04-01")
    assert p_apr is not None and p_apr.pe_ratio == 7.5


def test_backtest_and_portfolio_pit_isolation(tmp_path):
    from bist_bot.backtest.engine import compare_pit_vs_non_pit, run_backtest
    from bist_bot.backtest.portfolio_engine import diagnose_portfolio_pit_bias, run_portfolio_backtest
    from bist_bot.config import BotConfig

    cfg = BotConfig()
    cfg.cache_db_path = tmp_path / "bt_pit.db"
    pit = PITManager(str(cfg.cache_db_path))

    bench = _make_synthetic_ohlcv("2023-01-02", periods=170, base=5000.0)
    df_a = _make_synthetic_ohlcv("2023-01-02", periods=170, base=100.0)
    df_delisted = _make_synthetic_ohlcv("2023-01-02", periods=140, base=50.0)
    df_future = _make_synthetic_ohlcv("2023-01-02", periods=170, base=200.0)

    as_of = str(bench.index[120])[:10]
    pit.record_universe_membership("THYAO", "BIST30", "2020-01-01", disclosed_at="2020-01-01")
    pit.record_universe_membership("KOZAA", "BIST30", "2020-01-01", exit_date=as_of, is_delisted=True, delisted_date=as_of, disclosed_at="2020-01-01")
    pit.record_universe_membership("FUTURE", "BIST30", "2025-01-01", disclosed_at="2025-01-01")

    bt_res = run_backtest("THYAO", df_a, benchmark_df=bench, config=cfg, as_of_date=as_of, use_pit=True)
    assert bt_res.pit_enabled is True
    assert bt_res.end_date <= as_of
    assert bt_res.pit_diagnostics["lookahead_isolated"] is True

    cmp_res = compare_pit_vs_non_pit("THYAO", df_a, as_of_date=as_of, benchmark_df=bench, config=cfg)
    assert cmp_res["pit_bars"] < cmp_res["naive_bars"]

    ohlcv_map = {"THYAO": df_a, "KOZAA": df_delisted, "FUTURE": df_future}
    p_res = run_portfolio_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=bench,
        universe_name="BIST30",
        config=cfg,
        as_of_date=as_of,
        use_pit=True,
    )
    assert p_res.pit_enabled is True
    assert "FUTURE" in p_res.pit_diagnostics["universe_filtered_out"]
    assert "KOZAA" in p_res.pit_diagnostics["delisted_included"]
    assert p_res.end_date <= as_of

    bias_diag = diagnose_portfolio_pit_bias(ohlcv_map, bench, as_of_date=as_of, universe_name="BIST30", config=cfg)
    assert bias_diag["pit_symbols_tested"] == 2
    assert bias_diag["naive_symbols_tested"] == 3


def test_unified_db_pit_schema_and_pg_translation(tmp_path):
    from bist_bot.db import UnifiedDB, _translate_sql_to_pg

    db = UnifiedDB(tmp_path / "unified.db", use_env_postgres=False)
    db.init_pit_schema()
    tables = {
        r["name"]
        for r in db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"pit_universe_membership", "pit_corporate_actions", "pit_fundamental_revisions"}.issubset(tables)
    pg_sql = _translate_sql_to_pg("SELECT * FROM pit_universe_membership WHERE symbol = ?")
    assert "%s" in pg_sql


def test_pit_delisted_forced_exit_pnl_and_survivorship_bias(tmp_path):
    import numpy as np
    from bist_bot.backtest.engine import run_backtest
    from bist_bot.backtest.portfolio_engine import diagnose_portfolio_pit_bias
    from bist_bot.config import BotConfig

    cfg = BotConfig()
    cfg.cache_db_path = tmp_path / "pit_delist_pnl.db"
    pit = PITManager(str(cfg.cache_db_path))

    bench = _make_synthetic_ohlcv("2023-01-02", periods=160, base=5000.0)
    df_healthy = _make_synthetic_ohlcv("2023-01-02", periods=160, base=100.0)

    idx = pd.bdate_range(start="2023-01-02", periods=130)
    prices = np.concatenate([
        np.linspace(50.0, 75.0, 95),
        np.linspace(74.0, 32.0, 35),
    ])
    df_delisted = pd.DataFrame(
        {
            "Open": prices * 1.005,
            "High": prices * 1.02,
            "Low": prices * 0.98,
            "Close": prices,
            "Volume": np.full(130, 1_500_000.0),
        },
        index=idx,
    )

    delist_date = str(idx[110])[:10]
    as_of = str(bench.index[120])[:10]
    pit.record_universe_membership("THYAO", "BIST30", "2020-01-01", disclosed_at="2020-01-01")
    pit.record_universe_membership(
        "KRSAN",
        "BIST30",
        "2020-01-01",
        exit_date=delist_date,
        is_delisted=True,
        delisted_date=delist_date,
        disclosed_at="2020-01-01",
    )

    delist_bt = run_backtest(
        "KRSAN",
        df_delisted,
        benchmark_df=bench,
        config=cfg,
        as_of_date=delist_date,
        use_pit=True,
    )
    assert delist_bt.end_date <= delist_date
    assert delist_bt.pit_enabled is True
    assert delist_bt.total_trades >= 1
    assert delist_bt.trades[-1]["exit_date"] <= delist_date

    diag = diagnose_portfolio_pit_bias(
        {"THYAO": df_healthy, "KRSAN": df_delisted},
        bench,
        as_of_date=as_of,
        universe_name="BIST30",
        config=cfg,
    )
    assert "KRSAN" in diag["pit_diagnostics"]["delisted_included"]
    assert "survivorship_lookahead_bias_pct" in diag


def test_pit_api_endpoints_and_ui_contract(tmp_path):
    import inspect
    from pathlib import Path
    from fastapi.testclient import TestClient
    from bist_bot.api import app as api_module
    from bist_bot.config import BotConfig

    cfg = BotConfig()
    cfg.cache_db_path = tmp_path / "pit_api.db"
    if hasattr(api_module, "create_app"):
        sig = inspect.signature(api_module.create_app)
        fast_app = api_module.create_app(config=cfg) if "config" in sig.parameters else api_module.create_app()
    else:
        fast_app = api_module.app

    client = TestClient(fast_app)

    r_u1 = client.post("/api/pit/universe", json={
        "symbol": "THYAO",
        "index_name": "BIST30",
        "entry_date": "2020-01-01",
        "disclosed_at": "2020-01-01",
    })
    assert r_u1.status_code == 200
    assert r_u1.json()["symbol"] == "THYAO"

    r_u2 = client.post("/api/pit/universe", json={
        "symbol": "KOZAA",
        "index_name": "BIST30",
        "entry_date": "2020-01-01",
        "exit_date": "2024-06-01",
        "is_delisted": True,
        "delisted_date": "2024-06-01",
        "disclosed_at": "2020-01-01",
    })
    assert r_u2.status_code == 200

    r_u_get = client.get("/api/pit/universe", params={"as_of": "2024-05-15", "index_name": "BIST30"})
    assert r_u_get.status_code == 200
    assert "THYAO" in r_u_get.json()["symbols"]
    assert "KOZAA" in r_u_get.json()["symbols"]

    r_u_after = client.get("/api/pit/universe", params={"as_of": "2024-07-01", "index_name": "BIST30"})
    assert r_u_after.status_code == 200
    assert "KOZAA" in r_u_after.json()["delisted_symbols"]

    r_ca = client.post("/api/pit/corporate-actions", json={
        "symbol": "SASA",
        "ex_date": "2024-01-04",
        "action_type": "SPLIT",
        "ratio": 2.0,
        "disclosed_at": "2024-01-03",
    })
    assert r_ca.status_code == 200
    r_ca_get = client.get("/api/pit/corporate-actions", params={"symbol": "SASA", "as_of": "2024-01-10"})
    assert r_ca_get.status_code == 200
    assert r_ca_get.json()["count"] == 1

    r_f1 = client.post("/api/pit/fundamentals", json={
        "symbol": "EREGL",
        "effective_date": "2023-12-31",
        "disclosed_at": "2024-02-15",
        "restatement_version": 1,
        "payload": {"pe_ratio": 8.5},
    })
    assert r_f1.status_code == 200
    r_f2 = client.post("/api/pit/fundamentals", json={
        "symbol": "EREGL",
        "effective_date": "2023-12-31",
        "disclosed_at": "2024-04-10",
        "restatement_version": 2,
        "payload": {"pe_ratio": 9.9},
    })
    assert r_f2.status_code == 200

    r_f_get = client.get("/api/pit/fundamentals", params={
        "symbol": "EREGL",
        "as_of": "2024-04-15",
        "include_history": True,
    })
    assert r_f_get.status_code == 200
    f_body = r_f_get.json()
    assert f_body["found"] is True
    assert f_body["record"]["restatement_version"] == 2
    assert f_body["record"]["payload"]["pe_ratio"] == 9.9
    assert len(f_body["history"]) == 2

    r_cmp = client.post("/api/pit/compare", json={"symbol": "THYAO", "demo": True})
    assert r_cmp.status_code == 200
    assert "lookahead_bias_delta_pct" in r_cmp.json()

    r_port = client.post("/api/pit/portfolio-diagnose", json={"universe": "bist30", "demo": True})
    assert r_port.status_code == 200
    assert "survivorship_lookahead_bias_pct" in r_port.json()

    web_dir = Path(__file__).resolve().parent.parent / "bist_bot" / "web"
    html_txt = (web_dir / "index.html").read_text(encoding="utf-8")
    js_txt = (web_dir / "app.js").read_text(encoding="utf-8")
    for marker in ("pit-diag-card", "pit-as-of-date", "btn-run-pit-diag", "pit-diag-chart"):
        assert marker in html_txt
    for js_marker in ("/api/pit/compare", "/api/pit/portfolio-diagnose", "runPitDiagnosis"):
        assert js_marker in js_txt
