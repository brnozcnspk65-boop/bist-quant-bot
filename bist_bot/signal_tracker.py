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

    SETUP_TO_CATEGORY: dict[str, str] = {
        "VCP_SQUEEZE": "BREAKOUT",
        "GAP_BREAKOUT": "BREAKOUT",
        "BREAKOUT": "BREAKOUT",
        "SECTOR_LEADER": "TREND",
        "MOMENTUM": "TREND",
        "TREND": "TREND",
        "TREND_PULLBACK": "PULLBACK",
        "PULLBACK": "PULLBACK",
        "DIP_REVERSAL": "MEAN_REVERSION",
        "MEAN_REVERSION": "MEAN_REVERSION",
        "SMART_MONEY": "SMART_MONEY",
    }
    CATEGORY_LABELS_TR: dict[str, str] = {
        "BREAKOUT": "⚡ Kırılım (Breakout)",
        "TREND": "🟢 Trend / Lider",
        "PULLBACK": "🎯 Geri Çekilme (Pullback)",
        "MEAN_REVERSION": "🔄 Dip Dönüşü (Mean Rev.)",
        "SMART_MONEY": "🏦 Akıllı Para (Smart Money)",
    }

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

    @staticmethod
    def _confidence_tier(multiplier: float) -> tuple[str, str]:
        if multiplier >= 1.12:
            return "HIGH", "🟢 Güçlü"
        if multiplier >= 1.03:
            return "POSITIVE", "✅ Pozitif"
        if multiplier <= 0.88:
            return "LOW", "🔴 Zayıf"
        if multiplier <= 0.97:
            return "CAUTION", "⚠️ Temkinli"
        return "NEUTRAL", "⚪ Nötr"

    def _compute_bayesian_bucket(
        self,
        items: list[dict[str, Any]],
        label_tr: str,
        key_name: str,
        key_value: str,
        min_samples: int = 1,
        prior_strength: float = 4.0,
        prior_win_rate: float = 0.50,
    ) -> dict[str, Any]:
        total_count = len(items)
        tp_hits = sum(1 for x in items if x["status"] in ("TP1_HIT", "TP2_HIT"))
        stops = sum(1 for x in items if x["status"] == "STOP_HIT")
        open_count = sum(1 for x in items if x["status"] == "OPEN")
        closed_items = [x for x in items if x["status"] in ("TP1_HIT", "TP2_HIT", "STOP_HIT")]
        closed_count = len(closed_items)
        if closed_count > 0:
            closed_wr = round((tp_hits / closed_count) * 100.0, 1)
            avg_closed_ret = round(sum(float(x["current_return_pct"]) for x in closed_items) / closed_count, 2)
            posterior_wr = (tp_hits + prior_strength * prior_win_rate) / (closed_count + prior_strength)
            win_rets = [float(x["current_return_pct"]) for x in closed_items if x["status"] in ("TP1_HIT", "TP2_HIT")]
            loss_rets = [abs(float(x["current_return_pct"])) for x in closed_items if x["status"] == "STOP_HIT"]
            avg_win = (sum(win_rets) / len(win_rets)) if win_rets else 0.0
            avg_loss = (sum(loss_rets) / len(loss_rets)) if loss_rets else 0.0
            p_win = tp_hits / closed_count
            expectancy_pct = round(p_win * avg_win - (1.0 - p_win) * avg_loss, 2)
            total_win_ret = sum(win_rets)
            total_loss_ret = sum(loss_rets)
            profit_factor = round(total_win_ret / total_loss_ret, 2) if total_loss_ret > 0 else (9.99 if total_win_ret > 0 else 0.0)
        else:
            closed_wr = round(prior_win_rate * 100.0, 1)
            avg_closed_ret = 0.0
            posterior_wr = prior_win_rate
            expectancy_pct = 0.0
            profit_factor = 0.0
        if closed_count < min_samples:
            mult = 1.0
        else:
            ret_edge = max(-0.10, min(0.10, avg_closed_ret / 35.0))
            raw_mult = 1.0 + (posterior_wr - prior_win_rate) * 0.85 + ret_edge
            mult = round(max(0.70, min(1.30, raw_mult)), 3)
        tier_code, tier_tr = self._confidence_tier(mult)
        return {
            key_name: key_value,
            "label_tr": label_tr,
            "total_count": total_count,
            "open_count": open_count,
            "closed_count": closed_count,
            "tp_hits": tp_hits,
            "stops": stops,
            "closed_win_rate_pct": closed_wr,
            "posterior_win_rate_pct": round(posterior_wr * 100.0, 1),
            "avg_closed_return_pct": avg_closed_ret,
            "expectancy_pct": expectancy_pct,
            "profit_factor": profit_factor,
            "multiplier": mult,
            "tier": tier_code,
            "tier_tr": tier_tr,
        }

    def get_performance_calibration_multipliers(
        self,
        min_samples: int = 1,
        prior_strength: float = 4.0,
        prior_win_rate: float = 0.50,
    ) -> dict[str, Any]:
        """Derive Bayesian-shrunk 0.70x-1.30x confidence multipliers from real TP1/Stop outcomes."""
        rows = self.db.fetchall(
            "SELECT setup_type, sector, status, current_return_pct, max_return_pct FROM signal_journal"
        )
        raw_labels = {
            "VCP_SQUEEZE": "⚡ Sıkışma Kırılımı (VCP)",
            "GAP_BREAKOUT": "🚀 Gap & Momentum Kırılımı",
            "TREND_PULLBACK": "🎯 Trend Pullback",
            "SECTOR_LEADER": "👑 Sektör Lideri + Değer",
            "DIP_REVERSAL": "🔄 Onaylı Dip Dönüşü",
            "MOMENTUM": "🟢 Trend / Momentum AL",
            "GENERAL": "📊 Genel Sinyal",
            **self.CATEGORY_LABELS_TR,
        }
        setup_buckets: dict[str, list[dict[str, Any]]] = {}
        cat_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in self.CATEGORY_LABELS_TR}
        sector_buckets: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            st = str(r.get("setup_type") or "GENERAL").upper()
            setup_buckets.setdefault(st, []).append(r)
            cat = self.SETUP_TO_CATEGORY.get(st)
            if cat:
                cat_buckets.setdefault(cat, []).append(r)
            sec = str(r.get("sector") or "").strip()
            if sec:
                sector_buckets.setdefault(sec, []).append(r)

        setup_details: dict[str, dict[str, Any]] = {}
        setup_multipliers: dict[str, float] = {}
        for st, items in setup_buckets.items():
            det = self._compute_bayesian_bucket(
                items,
                label_tr=raw_labels.get(st, st),
                key_name="setup_type",
                key_value=st,
                min_samples=min_samples,
                prior_strength=prior_strength,
                prior_win_rate=prior_win_rate,
            )
            setup_details[st] = det
            setup_multipliers[st] = det["multiplier"]

        category_details: dict[str, dict[str, Any]] = {}
        category_multipliers: dict[str, float] = {}
        for cat, items in cat_buckets.items():
            det = self._compute_bayesian_bucket(
                items,
                label_tr=self.CATEGORY_LABELS_TR.get(cat, cat),
                key_name="category",
                key_value=cat,
                min_samples=min_samples,
                prior_strength=prior_strength,
                prior_win_rate=prior_win_rate,
            )
            category_details[cat] = det
            category_multipliers[cat] = det["multiplier"]

        sector_details: dict[str, dict[str, Any]] = {}
        sector_multipliers: dict[str, float] = {}
        for sec, items in sector_buckets.items():
            det = self._compute_bayesian_bucket(
                items,
                label_tr=sec,
                key_name="sector",
                key_value=sec,
                min_samples=min_samples,
                prior_strength=prior_strength,
                prior_win_rate=prior_win_rate,
            )
            sector_details[sec] = det
            sector_multipliers[sec] = det["multiplier"]

        total_signals = len(rows)
        total_tp = sum(1 for r in rows if r["status"] in ("TP1_HIT", "TP2_HIT"))
        total_stop = sum(1 for r in rows if r["status"] == "STOP_HIT")
        total_closed = total_tp + total_stop
        closed_wr = round((total_tp / total_closed) * 100.0, 1) if total_closed > 0 else round(prior_win_rate * 100.0, 1)

        active_setups = [d for d in setup_details.values() if d["closed_count"] >= min_samples]
        active_sectors = [d for d in sector_details.values() if d["closed_count"] >= min_samples]
        best_setup = max(active_setups, key=lambda x: x["multiplier"]) if active_setups else None
        worst_setup = min(active_setups, key=lambda x: x["multiplier"]) if active_setups else None
        best_sector = max(active_sectors, key=lambda x: x["multiplier"]) if active_sectors else None
        worst_sector = min(active_sectors, key=lambda x: x["multiplier"]) if active_sectors else None

        return {
            "setup_multipliers": setup_multipliers,
            "category_multipliers": category_multipliers,
            "sector_multipliers": sector_multipliers,
            "setup_details": setup_details,
            "category_details": category_details,
            "sector_details": sector_details,
            "setup_category_map": dict(self.SETUP_TO_CATEGORY),
            "summary": {
                "total_signals": total_signals,
                "closed_signals": total_closed,
                "tp_hit_count": total_tp,
                "stop_hit_count": total_stop,
                "closed_win_rate_pct": closed_wr,
                "calibration_active": total_closed >= min_samples,
                "bounds": [0.70, 1.30],
                "prior_strength": prior_strength,
                "best_setup": best_setup["setup_type"] if best_setup else None,
                "worst_setup": worst_setup["setup_type"] if worst_setup else None,
                "best_sector": best_sector["sector"] if best_sector else None,
                "worst_sector": worst_sector["sector"] if worst_sector else None,
            },
        }

    def resolve_calibration_factor(
        self,
        setup_type: str,
        sector: str = "",
        calibration: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve combined setup + sector multiplier (0.70x-1.30x) and Turkish rationale."""
        cal = calibration or self.get_performance_calibration_multipliers()
        st = str(setup_type or "GENERAL").upper()
        sec = str(sector or "").strip()
        cat = self.SETUP_TO_CATEGORY.get(st, "TREND")

        s_det = (cal.get("setup_details") or {}).get(st)
        if s_det and s_det.get("closed_count", 0) > 0:
            setup_mult = float(s_det["multiplier"])
            s_tp = int(s_det["tp_hits"])
            s_stop = int(s_det["stops"])
        else:
            c_det = (cal.get("category_details") or {}).get(cat)
            setup_mult = float(c_det["multiplier"]) if c_det else 1.0
            s_tp = int(c_det["tp_hits"]) if c_det else 0
            s_stop = int(c_det["stops"]) if c_det else 0

        sec_det = (cal.get("sector_details") or {}).get(sec)
        sec_mult = float(sec_det["multiplier"]) if (sec_det and sec_det.get("closed_count", 0) > 0) else 1.0
        sec_tp = int(sec_det["tp_hits"]) if sec_det else 0
        sec_stop = int(sec_det["stops"]) if sec_det else 0

        combined_mult = round(max(0.70, min(1.30, setup_mult * sec_mult)), 3)
        score_delta_pct = round((combined_mult - 1.0) * 100.0, 1)
        if score_delta_pct >= 3.0:
            reason_tr = (
                f"Karne Kalibrasyonu +%{score_delta_pct:.0f} bonus "
                f"(Setup {setup_mult:.2f}x [{s_tp} TP/{s_stop} Stop], "
                f"Sektör {sec_mult:.2f}x [{sec_tp} TP/{sec_stop} Stop])"
            )
        elif score_delta_pct <= -3.0:
            reason_tr = (
                f"Karne Kalibrasyonu %{score_delta_pct:.0f} penaltı "
                f"(Setup {setup_mult:.2f}x [{s_tp} TP/{s_stop} Stop], "
                f"Sektör {sec_mult:.2f}x [{sec_tp} TP/{sec_stop} Stop])"
            )
        else:
            reason_tr = f"Karne Kalibrasyonu nötr (Setup {setup_mult:.2f}x, Sektör {sec_mult:.2f}x)"

        return {
            "setup_type": st,
            "category": cat,
            "sector": sec,
            "setup_multiplier": setup_mult,
            "sector_multiplier": sec_mult,
            "combined_multiplier": combined_mult,
            "score_delta_pct": score_delta_pct,
            "reason_tr": reason_tr,
        }

    def format_calibration_matrix_html(self, max_sectors: int = 6) -> str:
        """Format setup and sector TP1/Stop calibration matrix as Telegram HTML."""
        cal = self.get_performance_calibration_multipliers()
        cat_details = list((cal.get("category_details") or {}).values())
        sec_details = sorted(
            [d for d in (cal.get("sector_details") or {}).values() if d["total_count"] > 0],
            key=lambda x: (x["closed_count"], x["multiplier"]),
            reverse=True,
        )[:max_sectors]
        lines = ["🎯 <b>Kurulum Başarı Matrisi (TP1 / Stop Kalibrasyonu)</b>"]
        for d in cat_details:
            lines.append(
                f"• {d['label_tr']}: {d['tier_tr']} <b>{d['multiplier']:.2f}x</b> "
                f"({d['tp_hits']} TP / {d['stops']} Stop · %{d['closed_win_rate_pct']:.0f})"
            )
        if sec_details:
            lines.append("")
            lines.append("🏭 <b>Sektör İtibar Matrisi</b>")
            for d in sec_details:
                lines.append(
                    f"• <b>{d['sector']}</b>: {d['tier_tr']} <b>{d['multiplier']:.2f}x</b> "
                    f"({d['tp_hits']} TP / {d['stops']} Stop · %{d['closed_win_rate_pct']:.0f})"
                )
        cal_sum = cal.get("summary") or {}
        if not cal_sum.get("calibration_active"):
            lines.append("<i>Henüz kapanan TP1/Stop kaydı yok; tüm katsayılar nötr (1.00x).</i>")
        return "\n".join(lines)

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

        closed_rows = [r for r in all_rows if r["status"] in ("TP1_HIT", "TP2_HIT", "STOP_HIT")]
        closed_count = len(closed_rows)
        closed_wins = [float(r["current_return_pct"]) for r in closed_rows if r["status"] in ("TP1_HIT", "TP2_HIT")]
        closed_losses = [abs(float(r["current_return_pct"])) for r in closed_rows if r["status"] == "STOP_HIT"]
        closed_wr = round((len(closed_wins) / closed_count) * 100.0, 1) if closed_count > 0 else 0.0
        if closed_count > 0:
            p_win = len(closed_wins) / closed_count
            avg_w = (sum(closed_wins) / len(closed_wins)) if closed_wins else 0.0
            avg_l = (sum(closed_losses) / len(closed_losses)) if closed_losses else 0.0
            expectancy_pct = round(p_win * avg_w - (1.0 - p_win) * avg_l, 2)
            sum_w = sum(closed_wins)
            sum_l = sum(closed_losses)
            profit_factor = round(sum_w / sum_l, 2) if sum_l > 0 else (9.99 if sum_w > 0 else 0.0)
        else:
            expectancy_pct = 0.0
            profit_factor = 0.0

        status_labels = {
            "OPEN": "Açık Takip",
            "TP1_HIT": "🎯 TP1 Ulaştı",
            "TP2_HIT": "🏆 TP2 Tamam",
            "STOP_HIT": "🛑 Stop Oldu",
        }
        items_out = [{**r, "status_tr": status_labels.get(r["status"], r["status"])} for r in rows]
        setup_stats = self.get_setup_performance()
        sector_stats = self.get_sector_performance()
        calibration = self.get_performance_calibration_multipliers()
        cal_active = bool((calibration.get("summary") or {}).get("calibration_active"))

        active_adapted = [s for s in setup_stats.values() if s["count"] >= 3]
        if active_adapted:
            top_st = max(active_adapted, key=lambda x: x["weight_multiplier"])
            learn_summary = (
                f"🧠 Adaptif Motor aktif: En verimli strateji {top_st['label_tr']} "
                f"(%{top_st['win_rate_pct']:.0f} başarı, {top_st['weight_multiplier']:.2f}x ağırlık)."
            )
            if cal_active:
                learn_summary += f" Kapalı WR %{closed_wr:.1f}, Beklenti {expectancy_pct:+.2f}%, PF {profit_factor:.2f}x."
        else:
            learn_summary = (
                "🧠 Adaptif Öğrenme hazır: Her strateji 3+ gerçek sinyale ulaştığında kazanan kurulumların ve sektörlerin ağırlığı otomatik artar."
            )

        return {
            "summary": {
                "total_signals": total,
                "open_count": opens,
                "closed_count": closed_count,
                "tp1_hit_count": tp1,
                "tp2_hit_count": tp2,
                "stop_hit_count": stops,
                "win_rate_pct": win_rate,
                "closed_win_rate_pct": closed_wr,
                "expectancy_pct": expectancy_pct,
                "profit_factor": profit_factor,
                "calibration_active": cal_active,
                "avg_return_pct": avg_ret,
                "avg_max_return_pct": avg_max,
                "best_symbol": best["symbol"] if best else None,
                "best_return_pct": round(float(best["max_return_pct"]), 2) if best else None,
            },
            "setup_stats": setup_stats,
            "sector_stats": sector_stats,
            "calibration": calibration,
            "learning_summary_tr": learn_summary,
            "items": items_out,
        }

