"""Transparent Live Signal Performance Scorecard & Signal Journal (v5.0).

Automatically records actionable BUY / STRONG_BUY / MEAN_REVERSION signals once per symbol
per trading day and tracks real forward outcomes (TP1 Hit, TP2 Hit, Stop Hit, Live Return %).
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.db import UnifiedDB


class SignalTracker:
    """Tracks historical and live forward performance of BIST Quant signals."""

    def __init__(self, db_path: Path | None = None, config: BotConfig | None = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        use_pg = db_path is None
        self.db = UnifiedDB(self.db_path, use_env_postgres=use_pg)
        self._init_db()

    def _init_db(self) -> None:
        self.db.execute_script(
            [
                """
                CREATE TABLE IF NOT EXISTS signal_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    signal_tr TEXT NOT NULL,
                    score REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    tp1 REAL NOT NULL,
                    tp2 REAL NOT NULL,
                    created_date TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_price REAL NOT NULL,
                    peak_price REAL NOT NULL,
                    current_return_pct REAL NOT NULL DEFAULT 0,
                    max_return_pct REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    closed_at REAL,
                    UNIQUE (symbol, created_date, signal)
                )
                """
            ]
        )

    def sync_with_screener(self, screener_items: list[dict[str, Any]], max_new_per_day: int = 12) -> dict[str, int]:
        """Record today's top fresh BUY/MR signals and evaluate all open journal entries."""
        if not screener_items:
            return {"recorded": 0, "updated": 0}

        now = time.time()
        today_str = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d")
        item_map = {str(it.get("symbol") or "").upper(): it for it in screener_items if it.get("symbol")}

        # 1. Record top fresh actionable signals (deduped per symbol+day+signal)
        candidates: list[tuple[dict[str, Any], str, str]] = []
        for it in screener_items:
            sig = str(it.get("signal") or "HOLD").upper()
            if sig in ("STRONG_BUY", "BUY") and not it.get("safety_risk"):
                candidates.append((it, sig, str(it.get("signal_tr") or sig)))
            elif (it.get("mean_reversion") or {}).get("triggered") and not it.get("safety_risk"):
                candidates.append((it, "MEAN_REVERSION", "⚡ TEPKİ AL"))

        candidates.sort(key=lambda t: float(t[0].get("composite_score") or 0.0), reverse=True)
        recorded = 0
        for it, sig, sig_tr in candidates[:max_new_per_day]:
            sym = str(it["symbol"]).upper()
            px = float(it.get("price") or 0.0)
            if px <= 0:
                continue
            tp = it.get("trade_plan") or {}
            sl = float(tp.get("stop_loss") or round(px * 0.95, 2))
            tp1 = float(tp.get("take_profit_1") or round(px * 1.06, 2))
            tp2 = float(tp.get("take_profit_2") or round(px * 1.12, 2))
            if sig == "MEAN_REVERSION":
                mr_t = (it.get("mean_reversion") or {}).get("target_mean_price")
                if mr_t and float(mr_t) > px:
                    tp1 = round(float(mr_t), 2)
                    tp2 = round(px + (tp1 - px) * 1.6, 2)

            exists = self.db.fetchone(
                "SELECT id FROM signal_journal WHERE symbol = ? AND created_date = ? AND signal = ?",
                (sym, today_str, sig),
            )
            if exists:
                continue

            self.db.execute(
                """
                INSERT INTO signal_journal
                (symbol, signal, signal_tr, score, entry_price, stop_loss, tp1, tp2,
                 created_date, created_at, last_price, peak_price, current_return_pct, max_return_pct, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 'OPEN')
                """,
                (sym, sig, sig_tr, float(it.get("composite_score") or 0.0), px, sl, tp1, tp2, today_str, now, px, px),
            )
            recorded += 1

        # 2. Evaluate all OPEN & TP1_HIT entries against latest prices
        open_rows = self.db.fetchall("SELECT * FROM signal_journal WHERE status IN ('OPEN', 'TP1_HIT')")
        updated = 0
        for r in open_rows:
            sym = str(r["symbol"]).upper()
            it = item_map.get(sym)
            if not it:
                continue
            cur_px = float(it.get("price") or 0.0)
            entry = float(r["entry_price"] or 0.0)
            if cur_px <= 0 or entry <= 0:
                continue

            peak = max(float(r["peak_price"] or cur_px), cur_px)
            cur_ret = round(((cur_px / entry) - 1.0) * 100.0, 2)
            max_ret = round(((peak / entry) - 1.0) * 100.0, 2)
            status = str(r["status"])
            closed_at = r.get("closed_at")

            if cur_px >= float(r["tp2"]):
                status = "TP2_HIT"
                closed_at = now
            elif cur_px >= float(r["tp1"]):
                status = "TP1_HIT"
            elif status == "OPEN" and cur_px <= float(r["stop_loss"]):
                status = "STOP_HIT"
                closed_at = now

            self.db.execute(
                """
                UPDATE signal_journal
                SET last_price = ?, peak_price = ?, current_return_pct = ?, max_return_pct = ?, status = ?, closed_at = ?
                WHERE id = ?
                """,
                (cur_px, peak, cur_ret, max_ret, status, closed_at, r["id"]),
            )
            updated += 1

        return {"recorded": recorded, "updated": updated}

    def get_scorecard(self, limit: int = 40) -> dict[str, Any]:
        """Return live transparent signal scorecard metrics and recent tracked signals."""
        rows = self.db.fetchall(
            "SELECT * FROM signal_journal ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )
        all_rows = self.db.fetchall("SELECT status, current_return_pct, max_return_pct, symbol, signal_tr FROM signal_journal")
        total = len(all_rows)
        tp2 = sum(1 for r in all_rows if r["status"] == "TP2_HIT")
        tp1 = sum(1 for r in all_rows if r["status"] == "TP1_HIT")
        stops = sum(1 for r in all_rows if r["status"] == "STOP_HIT")
        opens = sum(1 for r in all_rows if r["status"] == "OPEN")

        wins = sum(1 for r in all_rows if r["status"] in ("TP1_HIT", "TP2_HIT") or float(r["current_return_pct"]) > 0)
        win_rate = round((wins / total) * 100.0, 1) if total > 0 else 0.0
        avg_ret = round(sum(float(r["current_return_pct"]) for r in all_rows) / total, 2) if total > 0 else 0.0
        avg_max = round(sum(float(r["max_return_pct"]) for r in all_rows) / total, 2) if total > 0 else 0.0
        best = max(all_rows, key=lambda r: float(r["max_return_pct"])) if all_rows else None

        status_labels = {
            "OPEN": "Açık Takip",
            "TP1_HIT": "🎯 TP1 Ulaştı",
            "TP2_HIT": "🏆 TP2 Tamam",
            "STOP_HIT": "🛑 Stop Oldu",
        }
        items_out = [{**r, "status_tr": status_labels.get(r["status"], r["status"])} for r in rows]

        return {
            "summary": {
                "total_signals": total,
                "open_count": opens,
                "tp1_hit_count": tp1,
                "tp2_hit_count": tp2,
                "stop_hit_count": stops,
                "win_rate_pct": win_rate,
                "avg_return_pct": avg_ret,
                "avg_max_return_pct": avg_max,
                "best_symbol": best["symbol"] if best else None,
                "best_return_pct": round(float(best["max_return_pct"]), 2) if best else None,
            },
            "items": items_out,
        }
