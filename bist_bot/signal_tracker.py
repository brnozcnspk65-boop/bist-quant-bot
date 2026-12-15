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
                    setup_type TEXT NOT NULL DEFAULT 'GENERAL',
                    regime_state TEXT NOT NULL DEFAULT 'CAUTION',
                    sector TEXT NOT NULL DEFAULT '',
                    UNIQUE (symbol, created_date, signal)
                )
                """
            ]
        )
        # Safe forward migration for existing DBs
        for alter_sql in (
            "ALTER TABLE signal_journal ADD COLUMN setup_type TEXT NOT NULL DEFAULT 'GENERAL'",
            "ALTER TABLE signal_journal ADD COLUMN regime_state TEXT NOT NULL DEFAULT 'CAUTION'",
            "ALTER TABLE signal_journal ADD COLUMN sector TEXT NOT NULL DEFAULT ''",
        ):
            try:
                self.db.execute(alter_sql)
            except Exception:
                pass

    def record_alpha_picks(self, picks: list[dict[str, Any]], regime_state: str = "CAUTION") -> int:
        """Record AI Alpha Engine top picks with exact setup_type & sector for self-learning."""
        if not picks:
            return 0
        now = time.time()
        today_str = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d")
        recorded = 0
        for p in picks:
            sym = str(p.get("symbol") or "").upper()
            px = float(p.get("price") or 0.0)
            if not sym or px <= 0:
                continue
            setup = str(p.get("setup_type") or "ALPHA_PICK").upper()
            sector = str(p.get("sector") or "").strip()
            sig_key = f"ALPHA_{setup}"
            exists = self.db.fetchone(
                "SELECT id FROM signal_journal WHERE symbol = ? AND created_date = ? AND signal = ?",
                (sym, today_str, sig_key),
            )
            if exists:
                continue
            tp = p.get("trade_plan") or {}
            sl = float(tp.get("stop_loss") or round(px * 0.95, 2))
            tp1 = float(tp.get("take_profit_1") or round(px * 1.07, 2))
            tp2 = float(tp.get("take_profit_2") or round(px * 1.14, 2))
            self.db.execute(
                """
                INSERT INTO signal_journal
                (symbol, signal, signal_tr, score, entry_price, stop_loss, tp1, tp2,
                 created_date, created_at, last_price, peak_price, current_return_pct, max_return_pct,
                 status, setup_type, regime_state, sector)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 'OPEN', ?, ?, ?)
                """,
                (
                    sym,
                    sig_key,
                    f"💎 {p.get('setup_label_tr') or 'AI Alpha'}",
                    float(p.get("alpha_score") or p.get("composite_score") or 0.0),
                    px,
                    sl,
                    tp1,
                    tp2,
                    today_str,
                    now,
                    px,
                    px,
                    setup,
                    str(regime_state or "CAUTION").upper(),
                    sector,
                ),
            )
            recorded += 1
        return recorded

    def get_setup_performance(self) -> dict[str, dict[str, Any]]:
        """Compute live empirical win-rate & adaptive weight multiplier per setup_type (30d+ history)."""
        rows = self.db.fetchall(
            "SELECT setup_type, status, current_return_pct, max_return_pct FROM signal_journal"
        )
        labels_tr = {
            "VCP_SQUEEZE": "⚡ Sıkışma Kırılımı (VCP)",
            "TREND_PULLBACK": "🎯 Trend Pullback",
            "SECTOR_LEADER": "👑 Sektör Lideri + Değer",
            "DIP_REVERSAL": "🔄 Onaylı Dip Dönüşü",
            "MOMENTUM": "🟢 Trend / Momentum AL",
            "GENERAL": "📊 Genel Sinyal",
        }
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            st = str(r.get("setup_type") or "GENERAL").upper()
            buckets.setdefault(st, []).append(r)

        stats: dict[str, dict[str, Any]] = {}
        for st, items in buckets.items():
            n = len(items)
            tp_hits = sum(1 for x in items if x["status"] in ("TP1_HIT", "TP2_HIT"))
            stops = sum(1 for x in items if x["status"] == "STOP_HIT")
            wins = sum(
                1
                for x in items
                if x["status"] in ("TP1_HIT", "TP2_HIT") or float(x["current_return_pct"]) > 0.2
            )
            wr = round((wins / n) * 100.0, 1) if n > 0 else 50.0
            avg_ret = round(sum(float(x["current_return_pct"]) for x in items) / n, 2) if n > 0 else 0.0
            # Bayesian shrinkage toward 1.0x: gentle adaptation from n>=3, full strength at n>=10
            mult = 1.0
            if n >= 3:
                conf = min(1.0, n / 10.0)
                edge = (wr - 50.0) / 100.0 + max(-0.15, min(0.15, avg_ret / 40.0))
                mult = round(max(0.82, min(1.25, 1.0 + edge * 0.55 * conf)), 3)
            stats[st] = {
                "setup_type": st,
                "label_tr": labels_tr.get(st, st),
                "count": n,
                "tp_hits": tp_hits,
                "stops": stops,
                "win_rate_pct": wr,
                "avg_return_pct": avg_ret,
                "weight_multiplier": mult,
            }
        return stats

    def get_calibrated_multipliers(self) -> dict[str, dict[str, float]]:
        """Compute empirical calibration multipliers (0.7x - 1.3x) for setups and sectors based on real scorecard outcomes."""
        setup_stats = self.get_setup_performance()
        sector_stats = self.get_sector_performance()
        setup_mults = {st: max(0.70, min(1.30, float(data.get("weight_multiplier", 1.0)))) for st, data in setup_stats.items()}
        sector_mults = {sec: max(0.70, min(1.30, float(data.get("weight_multiplier", 1.0)))) for sec, data in sector_stats.items()}
        return {"setups": setup_mults, "sectors": sector_mults}

    def get_sector_performance(self) -> dict[str, dict[str, Any]]:
        """Compute live empirical win-rate & adaptive weight multiplier per BIST sector."""
        rows = self.db.fetchall(
            "SELECT sector, status, current_return_pct, max_return_pct FROM signal_journal WHERE sector != ''"
        )
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            sec = str(r.get("sector") or "").strip()
            if sec:
                buckets.setdefault(sec, []).append(r)

        stats: dict[str, dict[str, Any]] = {}
        for sec, items in buckets.items():
            n = len(items)
            wins = sum(
                1
                for x in items
                if x["status"] in ("TP1_HIT", "TP2_HIT") or float(x["current_return_pct"]) > 0.2
            )
            wr = round((wins / n) * 100.0, 1) if n > 0 else 50.0
            avg_ret = round(sum(float(x["current_return_pct"]) for x in items) / n, 2) if n > 0 else 0.0
            mult = 1.0
            if n >= 3:
                conf = min(1.0, n / 8.0)
                edge = (wr - 50.0) / 100.0 + max(-0.12, min(0.12, avg_ret / 45.0))
                mult = round(max(0.85, min(1.20, 1.0 + edge * 0.45 * conf)), 3)
            stats[sec] = {
                "sector": sec,
                "count": n,
                "win_rate_pct": wr,
                "avg_return_pct": avg_ret,
                "weight_multiplier": mult,
            }
        return stats

    def sync_with_screener(self, screener_items: list[dict[str, Any]], max_new_per_day: int = 12) -> dict[str, int]:
        """Record today's top fresh BUY/MR signals and evaluate all open journal entries."""
        if not screener_items:
            return {"recorded": 0, "updated": 0}

        now = time.time()
        today_str = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d")
        item_map = {str(it.get("symbol") or "").upper(): it for it in screener_items if it.get("symbol")}

        # 1. Record top fresh actionable signals (deduped per symbol+day+signal)
        candidates: list[tuple[dict[str, Any], str, str, str]] = []
        for it in screener_items:
            sig = str(it.get("signal") or "HOLD").upper()
            if sig in ("STRONG_BUY", "BUY") and not it.get("safety_risk"):
                candidates.append((it, sig, str(it.get("signal_tr") or sig), "MOMENTUM"))
            elif (it.get("mean_reversion") or {}).get("triggered") and not it.get("safety_risk"):
                candidates.append((it, "MEAN_REVERSION", "⚡ TEPKİ AL", "DIP_REVERSAL"))

        candidates.sort(key=lambda t: float(t[0].get("composite_score") or 0.0), reverse=True)
        recorded = 0
        for it, sig, sig_tr, setup_t in candidates[:max_new_per_day]:
            sym = str(it["symbol"]).upper()
            px = float(it.get("price") or 0.0)
            if px <= 0:
                continue
            sector = str(it.get("sector") or "").strip()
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
                 created_date, created_at, last_price, peak_price, current_return_pct, max_return_pct,
                 status, setup_type, sector)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 'OPEN', ?, ?)
                """,
                (sym, sig, sig_tr, float(it.get("composite_score") or 0.0), px, sl, tp1, tp2, today_str, now, px, px, setup_t, sector),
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
            sec_val = str(r.get("sector") or it.get("sector") or "").strip()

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
                SET last_price = ?, peak_price = ?, current_return_pct = ?, max_return_pct = ?, status = ?, closed_at = ?, sector = ?
                WHERE id = ?
                """,
                (cur_px, peak, cur_ret, max_ret, status, closed_at, sec_val, r["id"]),
            )
            updated += 1

        return {"recorded": recorded, "updated": updated}

    def get_scorecard(self, limit: int = 40) -> dict[str, Any]:
        """Return live transparent signal scorecard metrics, adaptive self-learning weights, and recent signals."""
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
        setup_stats = self.get_setup_performance()
        sector_stats = self.get_sector_performance()

        active_adapted = [s for s in setup_stats.values() if s["count"] >= 3]
        if active_adapted:
            top_st = max(active_adapted, key=lambda x: x["weight_multiplier"])
            learn_summary = (
                f"🧠 Adaptif Motor aktif: En verimli strateji {top_st['label_tr']} "
                f"(%{top_st['win_rate_pct']:.0f} başarı, {top_st['weight_multiplier']:.2f}x ağırlık)."
            )
        else:
            learn_summary = (
                "🧠 Adaptif Öğrenme hazır: Her strateji 3+ gerçek sinyale ulaştığında kazanan kurulumların ve sektörlerin ağırlığı otomatik artar."
            )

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
            "setup_stats": setup_stats,
            "sector_stats": sector_stats,
            "learning_summary_tr": learn_summary,
            "items": items_out,
        }

