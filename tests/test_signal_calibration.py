"""Unit & integration tests for EPIC-5 dynamic TP1/Stop performance calibration."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bist_bot.alpha_engine import (
    AlphaEngine,
    _classify_stage1_candidate,
    build_digest_message,
    format_alpha_telegram_html,
)
from bist_bot.api.app import create_app
from bist_bot.config import BotConfig
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.notifications.telegram_bot import InteractiveTelegramBot
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.settings_store import SettingsStore
from bist_bot.signal_tracker import SignalTracker


def _seed_closed_trade(
    tracker: SignalTracker,
    symbol: str,
    setup_type: str,
    sector: str,
    status: str,
    return_pct: float,
    created_date: str = "2025-05-01",
) -> None:
    tracker.db.execute(
        """
        INSERT INTO signal_journal
        (symbol, signal, signal_tr, score, entry_price, stop_loss, tp1, tp2,
         created_date, created_at, last_price, peak_price, current_return_pct, max_return_pct,
         status, setup_type, regime_state, sector)
        VALUES (?, ?, ?, ?, 100.0, 95.0, 107.0, 114.0, ?, 1000.0, ?, ?, ?, ?, ?, ?, 'BULL', ?)
        """,
        (
            symbol,
            f"ALPHA_{setup_type}",
            setup_type,
            70.0,
            created_date,
            100.0 * (1.0 + return_pct / 100.0),
            max(100.0, 100.0 * (1.0 + return_pct / 100.0)),
            return_pct,
            max(0.0, return_pct),
            status,
            setup_type,
            sector,
        ),
    )


def test_bayesian_calibration_multipliers_bounds_and_categories(tmp_path: Path) -> None:
    tracker = SignalTracker(db_path=tmp_path / "cal.db")
    empty = tracker.get_performance_calibration_multipliers()
    assert empty["summary"]["calibration_active"] is False
    assert empty["category_multipliers"]["BREAKOUT"] == pytest.approx(1.0)

    for i in range(6):
        _seed_closed_trade(tracker, f"WIN{i}", "VCP_SQUEEZE", "Havacılık", "TP1_HIT", 8.0, f"2025-05-0{i + 1}")
    for i in range(6):
        _seed_closed_trade(tracker, f"LOS{i}", "DIP_REVERSAL", "Tekstil", "STOP_HIT", -5.5, f"2025-05-1{i}")
    # Open trades must not distort closed TP1/Stop calibration
    _seed_closed_trade(tracker, "OPN1", "VCP_SQUEEZE", "Havacılık", "OPEN", -20.0, "2025-05-20")

    cal = tracker.get_performance_calibration_multipliers()
    assert cal["summary"]["calibration_active"] is True
    assert cal["summary"]["closed_signals"] == 12
    assert cal["summary"]["tp_hit_count"] == 6
    assert cal["summary"]["stop_hit_count"] == 6
    assert cal["summary"]["best_setup"] == "VCP_SQUEEZE"
    assert cal["summary"]["worst_setup"] == "DIP_REVERSAL"
    assert cal["summary"]["best_sector"] == "Havacılık"
    assert cal["summary"]["worst_sector"] == "Tekstil"

    bo_mult = cal["category_multipliers"]["BREAKOUT"]
    mr_mult = cal["category_multipliers"]["MEAN_REVERSION"]
    assert 1.10 <= bo_mult <= 1.30
    assert 0.70 <= mr_mult <= 0.90
    assert 1.10 <= cal["sector_multipliers"]["Havacılık"] <= 1.30
    assert 0.70 <= cal["sector_multipliers"]["Tekstil"] <= 0.90

    resolved_win = tracker.resolve_calibration_factor("VCP_SQUEEZE", "Havacılık", calibration=cal)
    assert 1.15 <= resolved_win["combined_multiplier"] <= 1.30
    assert "bonus" in resolved_win["reason_tr"]

    resolved_loss = tracker.resolve_calibration_factor("DIP_REVERSAL", "Tekstil", calibration=cal)
    assert 0.70 <= resolved_loss["combined_multiplier"] <= 0.85
    assert "penaltı" in resolved_loss["reason_tr"]

    sc = tracker.get_scorecard(limit=20)
    assert "calibration" in sc
    assert sc["calibration"]["summary"]["closed_signals"] == 12
    assert sc["summary"]["closed_count"] == 12
    assert sc["summary"]["closed_win_rate_pct"] == pytest.approx(50.0)
    assert sc["summary"]["expectancy_pct"] == pytest.approx(1.25)
    assert sc["summary"]["profit_factor"] == pytest.approx(1.45)
    assert sc["summary"]["calibration_active"] is True
    assert sc["calibration"]["setup_details"]["VCP_SQUEEZE"]["expectancy_pct"] == pytest.approx(8.0)
    assert sc["calibration"]["setup_details"]["DIP_REVERSAL"]["expectancy_pct"] == pytest.approx(-5.5)


def test_alpha_engine_stage1_applies_calibration_bonus_and_penalty() -> None:
    base_item = {
        "symbol": "THYAO",
        "sector": "Havacılık",
        "submarket": "STARS",
        "safety_risk": False,
        "turnover_try": 50_000_000.0,
        "composite_score": 40.0,
        "rsi": 58.0,
        "rvol": 1.6,
        "change_pct": 2.1,
        "perf_1m_pct": 8.0,
        "fund_grade": "A",
        "is_bist100": True,
    }
    s_neutral, st_neutral, notes_neutral = _classify_stage1_candidate(
        base_item, {"Havacılık"}, {}, sector_multipliers={}
    )
    s_bonus, st_bonus, notes_bonus = _classify_stage1_candidate(
        base_item,
        {"Havacılık"},
        {st_neutral: 1.15},
        sector_multipliers={"Havacılık": 1.05},
    )
    s_pen, _, notes_pen = _classify_stage1_candidate(
        base_item,
        {"Havacılık"},
        {st_neutral: 0.78},
        sector_multipliers={"Havacılık": 0.90},
        calibration_details={
            "setup_details": {
                st_neutral: {"closed_count": 5, "closed_win_rate_pct": 20.0, "expectancy_pct": -3.2}
            }
        },
    )
    assert st_bonus == st_neutral
    assert s_bonus > s_neutral
    assert s_pen < s_neutral
    assert any("kalibrasyon bonusu" in n for n in notes_bonus)
    assert any("kalibrasyon penaltısı" in n and "WR %20" in n and "Exp -3.2%" in n for n in notes_pen)
    assert not any("kalibrasyon" in n for n in notes_neutral)


def test_telegram_alpha_digest_and_karne_matrix(tmp_path: Path) -> None:
    tracker = SignalTracker(db_path=tmp_path / "tg_cal.db")
    for i in range(4):
        _seed_closed_trade(tracker, f"A{i}", "VCP_SQUEEZE", "Havacılık", "TP1_HIT", 9.0, f"2025-06-0{i + 1}")
    for i in range(4):
        _seed_closed_trade(tracker, f"B{i}", "DIP_REVERSAL", "Demir-Çelik", "STOP_HIT", -5.0, f"2025-06-1{i}")
    cal = tracker.get_performance_calibration_multipliers()

    alpha_data = {
        "regime": {"label_tr": "Boğa", "xu100_close": 10250.0},
        "ai_council_note": "Test note",
        "calibration": cal,
        "picks": [
            {
                "symbol": "THYAO",
                "sector": "Havacılık",
                "setup_type": "VCP_SQUEEZE",
                "setup_label_tr": "⚡ Sıkışma Kırılımı (VCP)",
                "price": 310.0,
                "change_pct": 2.4,
                "alpha_score": 84.0,
                "win_probability_pct": 68.0,
                "expected_value_pct": 3.15,
                "rr_ratio": 2.4,
                "mtf_aligned": True,
                "mtf_confluence": 85.0,
                "trade_plan": {"stop_loss": 295.0, "take_profit_1": 335.0, "tp1_gain_pct": 8.1, "take_profit_2": 355.0},
            }
        ],
    }
    html = format_alpha_telegram_html(alpha_data)
    assert "Setup Güveni" in html
    assert "Sektör İtibarı" in html
    assert "THYAO" in html

    digest = build_digest_message(
        slot="morning",
        alpha_data=alpha_data,
        watchlist_syms=["THYAO"],
        portfolio_summary={"total_equity": 260000, "total_pnl_pct": 4.0},
        scorecard_summary={"total_signals": 8, "win_rate_pct": 50.0, "avg_return_pct": 2.0},
    )
    assert "Setup Güveni" in digest
    assert "Sektör İtibarı" in digest
    assert "Dinamik Kalibrasyon" in digest

    bot = InteractiveTelegramBot(
        DemoMarketDataProvider(),
        PaperPortfolio(tmp_path / "pf.db"),
        SettingsStore(tmp_path / "st.db"),
        signal_tracker=tracker,
    )
    karne_txt = bot.handle_command("/karne", sender_chat_id="123")
    assert "Sinyal Performans Karnesi" in karne_txt
    assert "Kalibrasyon Rozeti" in karne_txt
    assert "Beklenti" in karne_txt
    assert "Kâr Faktörü" in karne_txt
    assert "Kurulum Başarı Matrisi" in karne_txt
    assert "Sektör İtibar Matrisi" in karne_txt
    assert "Havacılık" in karne_txt


def test_alpha_engine_generate_picks_includes_calibration(tmp_path: Path) -> None:
    from bist_bot.data.bist_screener import AllBistScreener
    from bist_bot.data.kap_news import KAPNewsMonitor

    cfg = BotConfig(db_path=tmp_path / "ae_cal.db", cache_db_path=tmp_path / "ae_cal_cache.db")
    tracker = SignalTracker(db_path=cfg.db_path, config=cfg)
    for i in range(4):
        _seed_closed_trade(tracker, f"CALW{i}", "VCP_SQUEEZE", "Havacılık", "TP1_HIT", 8.5, f"2025-07-0{i + 1}")
    for i in range(4):
        _seed_closed_trade(tracker, f"CALL{i}", "DIP_REVERSAL", "Tekstil", "STOP_HIT", -5.0, f"2025-07-1{i}")

    engine = AlphaEngine(
        screener=AllBistScreener(config=cfg),
        provider=DemoMarketDataProvider(),
        kap_monitor=KAPNewsMonitor(config=cfg),
        signal_tracker=tracker,
    )
    res = engine.generate_picks(top_n=3, force_refresh=True, demo=True, override_provider=DemoMarketDataProvider())
    assert "calibration" in res
    assert res["calibration"]["summary"]["calibration_active"] is True
    assert res["calibration"]["summary"]["closed_signals"] == 8
    assert "Karne kalibrasyonu aktif" in res["ai_council_note"]
    for p in res["picks"]:
        assert "calibration" in p
        assert 0.70 <= float(p["calibration"]["combined_multiplier"]) <= 1.30


def test_api_calibration_and_scorecard_endpoints(tmp_path: Path) -> None:
    cfg = BotConfig(db_path=tmp_path / "api_cal.db", cache_db_path=tmp_path / "api_cal_cache.db")
    client = TestClient(create_app(config=cfg))

    r_cal = client.get("/api/signals/calibration")
    assert r_cal.status_code == 200
    cal_j = r_cal.json()
    assert "setup_multipliers" in cal_j
    assert "category_multipliers" in cal_j
    assert "sector_multipliers" in cal_j
    assert cal_j["summary"]["bounds"] == [0.7, 1.3]

    r_sc = client.get("/api/signals/scorecard?demo=true")
    assert r_sc.status_code == 200
    sc_j = r_sc.json()
    assert "summary" in sc_j
    assert "expectancy_pct" in sc_j["summary"]
    assert "profit_factor" in sc_j["summary"]
    assert "closed_win_rate_pct" in sc_j["summary"]
    assert "calibration" in sc_j
