"""Persistent Watchlist, Price/Signal Alert Engine, Signal Flip & KAP/VBTS Radar Store (v5.0).

Uses PostgreSQL automatically when DATABASE_URL is configured (Neon/Supabase),
and falls back transparently to SQLite for local/offline runs.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.db import UnifiedDB
from bist_bot.universe import normalize_symbol

VALID_CONDITIONS = {"PRICE_ABOVE", "PRICE_BELOW", "SIGNAL_BUY", "SIGNAL_MR"}

_CONDITION_LABELS: dict[str, str] = {
    "PRICE_ABOVE": "Fiyat ≥ Hedef",
    "PRICE_BELOW": "Fiyat ≤ Hedef",
    "SIGNAL_BUY": "AL / GÜÇLÜ AL Sinyali",
    "SIGNAL_MR": "⚡ Tepki AL Fırsatı",
}


class AlertsStore:
    """Manages per-user watchlists, price/signal alerts, signal flips, and KAP/VBTS radar."""

    def __init__(
        self,
        db_path: Path | None = None,
        config: BotConfig | None = None,
        audit_store: Any | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        self._explicit_db_path = Path(db_path) if db_path else None
        use_pg = db_path is None  # Respect explicit tmp sqlite paths in unit tests
        self.db = UnifiedDB(self.db_path, use_env_postgres=use_pg)
        self.audit_store = audit_store
        self._schema_ready = False
        self._ensure_schema()

    def get_audit_store(self) -> Any | None:
        if self.audit_store is not None:
            return self.audit_store
        try:
            from bist_bot.audit_trail import AuditTrailStore

            self.audit_store = AuditTrailStore(db_path=self._explicit_db_path, config=self.config)
            return self.audit_store
        except Exception:
            return None

    def _ensure_schema(self) -> bool:
        if self._schema_ready:
            return True
        try:
            self._init_db()
            self._schema_ready = True
            return True
        except Exception:
            return False

    def _init_db(self) -> None:
        self.db.execute_script(
            [
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    chat_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    added_at REAL NOT NULL,
                    added_price REAL,
                    PRIMARY KEY (chat_id, symbol)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS price_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    target_value REAL,
                    note TEXT DEFAULT '',
                    active INTEGER NOT NULL DEFAULT 1,
                    triggered_at REAL,
                    triggered_price REAL,
                    created_at REAL NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS signal_snapshots (
                    symbol TEXT PRIMARY KEY,
                    last_signal TEXT NOT NULL,
                    last_score REAL NOT NULL,
                    last_price REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS kap_alert_log (
                    dedup_key TEXT PRIMARY KEY,
                    sent_at REAL NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS digest_subscriptions (
                    chat_id TEXT PRIMARY KEY,
                    morning_enabled INTEGER NOT NULL DEFAULT 0,
                    evening_enabled INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS digest_delivery_log (
                    dedup_key TEXT PRIMARY KEY,
                    sent_at REAL NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS favorite_notes (
                    chat_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    note TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (chat_id, symbol)
                )
                """,
            ]
        )
        try:
            if self.db.use_pg:
                self.db.execute("ALTER TABLE watchlist ADD COLUMN IF NOT EXISTS added_price REAL")
            else:
                self.db.execute("ALTER TABLE watchlist ADD COLUMN added_price REAL")
        except Exception:
            pass
        self._schema_ready = True

    @staticmethod
    def _clean_chat(chat_id: str | None) -> str:
        c = str(chat_id or "").strip()
        return c if c else "default"

    # ---------------- Watchlist ----------------

    def get_watchlist(self, chat_id: str | None = None) -> list[str]:
        if not self._ensure_schema():
            return []
        cid = self._clean_chat(chat_id)
        try:
            rows = self.db.fetchall(
                "SELECT symbol FROM watchlist WHERE chat_id = ? ORDER BY added_at DESC",
                (cid,),
            )
        except Exception:
            return []
        return [str(r["symbol"]) for r in rows]

    def get_watchlist_details(self, chat_id: str | None = None) -> list[dict[str, Any]]:
        """Return favorited symbols along with the TL price and timestamp when favorited."""
        if not self._ensure_schema():
            return []
        cid = self._clean_chat(chat_id)
        try:
            rows = self.db.fetchall(
                "SELECT symbol, added_at, added_price FROM watchlist WHERE chat_id = ? ORDER BY added_at DESC",
                (cid,),
            )
        except Exception:
            return []
        out: list[dict[str, Any]] = []
        for r in rows:
            ap = r.get("added_price")
            dt_str = (
                datetime.fromtimestamp(float(r["added_at"]), ZoneInfo("Europe/Istanbul")).strftime("%d.%m %H:%M")
                if r.get("added_at")
                else ""
            )
            out.append(
                {
                    "symbol": str(r["symbol"]),
                    "added_price": round(float(ap), 2) if ap is not None and float(ap) > 0 else None,
                    "added_at": float(r["added_at"]) if r.get("added_at") else None,
                    "added_at_str": dt_str,
                }
            )
        return out

    def add_watchlist(
        self,
        symbol: str,
        chat_id: str | None = None,
        added_price: float | None = None,
    ) -> list[str]:
        self._ensure_schema()
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        now = time.time()
        px = round(float(added_price), 2) if added_price is not None and float(added_price) > 0 else None
        if self.db.use_pg:
            self.db.execute(
                """
                INSERT INTO watchlist (chat_id, symbol, added_at, added_price) VALUES (?, ?, ?, ?)
                ON CONFLICT (chat_id, symbol) DO UPDATE SET
                    added_at = EXCLUDED.added_at,
                    added_price = COALESCE(watchlist.added_price, EXCLUDED.added_price)
                """,
                (cid, sym, now, px),
            )
        else:
            existing = self.db.fetchone(
                "SELECT added_price FROM watchlist WHERE chat_id = ? AND symbol = ?",
                (cid, sym),
            )
            keep_px = existing["added_price"] if (existing and existing.get("added_price") is not None) else px
            self.db.execute(
                "INSERT OR REPLACE INTO watchlist (chat_id, symbol, added_at, added_price) VALUES (?, ?, ?, ?)",
                (cid, sym, now, keep_px),
            )
        return self.get_watchlist(cid)

    def remove_watchlist(self, symbol: str, chat_id: str | None = None) -> list[str]:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        self.db.execute("DELETE FROM watchlist WHERE chat_id = ? AND symbol = ?", (cid, sym))
        return self.get_watchlist(cid)

    def toggle_watchlist(
        self,
        symbol: str,
        chat_id: str | None = None,
        added_price: float | None = None,
    ) -> tuple[bool, list[str]]:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        cur = self.get_watchlist(cid)
        if sym in cur:
            return False, self.remove_watchlist(sym, cid)
        return True, self.add_watchlist(sym, cid, added_price=added_price)

    def get_all_watchlists(self) -> dict[str, list[str]]:
        if not self._ensure_schema():
            return {}
        try:
            rows = self.db.fetchall("SELECT chat_id, symbol FROM watchlist")
        except Exception:
            return {}
        out: dict[str, list[str]] = {}
        for r in rows:
            out.setdefault(str(r["chat_id"]), []).append(str(r["symbol"]))
        return out

    # ---------------- Alerts CRUD ----------------

    @staticmethod
    def _row_to_dict(row: dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        d["active"] = bool(d["active"])
        d["condition_tr"] = _CONDITION_LABELS.get(d["condition"], d["condition"])
        if d.get("created_at"):
            d["created_at_str"] = datetime.fromtimestamp(
                float(d["created_at"]), tz=ZoneInfo("Europe/Istanbul")
            ).strftime("%d.%m %H:%M")
        if d.get("triggered_at"):
            d["triggered_at_str"] = datetime.fromtimestamp(
                float(d["triggered_at"]), tz=ZoneInfo("Europe/Istanbul")
            ).strftime("%d.%m %H:%M")
        return d

    def list_alerts(self, chat_id: str | None = None, active_only: bool = False) -> list[dict[str, Any]]:
        if not self._ensure_schema():
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if chat_id is not None and str(chat_id).strip():
            clauses.append("chat_id = ?")
            params.append(self._clean_chat(chat_id))
        if active_only:
            clauses.append("active = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        try:
            rows = self.db.fetchall(
                f"SELECT * FROM price_alerts {where} ORDER BY active DESC, id DESC LIMIT 100",
                params,
            )
        except Exception:
            return []
        return [self._row_to_dict(r) for r in rows]

    def create_alert(
        self,
        symbol: str,
        condition: str,
        target_value: float | None = None,
        note: str = "",
        chat_id: str | None = None,
    ) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        cond = condition.strip().upper()
        if cond not in VALID_CONDITIONS:
            raise ValueError(f"Geçersiz alarm koşulu: {cond}")
        if cond in ("PRICE_ABOVE", "PRICE_BELOW"):
            if target_value is None or float(target_value) <= 0:
                raise ValueError("Fiyat alarmı için pozitif bir hedef fiyat girilmelidir.")
            target_val = round(float(target_value), 2)
        else:
            target_val = None

        now = time.time()
        aid = self.db.insert_returning_id(
            """
            INSERT INTO price_alerts (chat_id, symbol, condition, target_value, note, active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (cid, sym, cond, target_val, (note or "").strip()[:160], now),
        )
        row = self.db.fetchone("SELECT * FROM price_alerts WHERE id = ?", (aid,))
        result = self._row_to_dict(row or {"id": aid, "chat_id": cid, "symbol": sym, "condition": cond, "target_value": target_val, "note": note, "active": 1, "created_at": now})
        audit = self.get_audit_store()
        if audit is not None:
            try:
                audit.record_event(
                    event_type="ALERT_CREATED",
                    symbol=sym,
                    actor=cid,
                    price=target_val,
                    attribution_summary={"condition": cond, "target_value": target_val},
                    rationale=(note or "").strip()[:160] or f"{sym} için {result.get('condition_tr', cond)} alarmı oluşturuldu",
                    metadata={"alert_id": int(aid), "condition": cond},
                )
            except Exception:
                pass
        return result

    def delete_alert(self, alert_id: int, chat_id: str | None = None) -> bool:
        if chat_id is not None and str(chat_id).strip():
            cnt = self.db.execute(
                "DELETE FROM price_alerts WHERE id = ? AND chat_id = ?",
                (int(alert_id), self._clean_chat(chat_id)),
            )
        else:
            cnt = self.db.execute("DELETE FROM price_alerts WHERE id = ?", (int(alert_id),))
        return cnt > 0

    # ---------------- Signal Flip & Alert Evaluation ----------------

    def update_signal_snapshots(self, screener_items: list[dict[str, Any]]) -> list[str]:
        """Persist latest screener signals and return symbols that newly flipped to BUY/STRONG_BUY."""
        if not screener_items:
            return []
        now = time.time()
        prev_rows = self.db.fetchall("SELECT symbol, last_signal FROM signal_snapshots")
        prev_map = {str(r["symbol"]): str(r["last_signal"]) for r in prev_rows}
        newly_flipped: list[str] = []

        with self.db.connect() as conn:
            for it in screener_items:
                sym = str(it.get("symbol") or "").upper()
                if not sym:
                    continue
                sig = str(it.get("signal") or "HOLD").upper()
                score = float(it.get("composite_score") or 0.0)
                px = float(it.get("price") or 0.0)
                prev_sig = prev_map.get(sym)
                if prev_sig is not None and prev_sig not in ("BUY", "STRONG_BUY") and sig in ("BUY", "STRONG_BUY"):
                    newly_flipped.append(sym)
                if self.db.use_pg:
                    conn.execute(
                        """
                        INSERT INTO signal_snapshots (symbol, last_signal, last_score, last_price, updated_at)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (symbol) DO UPDATE SET
                            last_signal = EXCLUDED.last_signal,
                            last_score = EXCLUDED.last_score,
                            last_price = EXCLUDED.last_price,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (sym, sig, score, px, now),
                    )
                else:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO signal_snapshots (symbol, last_signal, last_score, last_price, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (sym, sig, score, px, now),
                    )
        return newly_flipped

    def evaluate_alerts(
        self,
        screener_items: list[dict[str, Any]],
        default_chat_id: str = "",
    ) -> list[dict[str, Any]]:
        """Check all active alerts + watchlist new BUY flips against live screener items."""
        item_map = {str(it.get("symbol") or "").upper(): it for it in screener_items if it.get("symbol")}
        if not item_map:
            return []

        newly_flipped = set(self.update_signal_snapshots(screener_items))
        now = time.time()
        triggered_events: list[dict[str, Any]] = []

        active_rows = self.db.fetchall("SELECT * FROM price_alerts WHERE active = 1")
        for r in active_rows:
            sym = str(r["symbol"]).upper()
            it = item_map.get(sym)
            if not it:
                continue
            px = float(it.get("price") or 0.0)
            chg = float(it.get("change_pct") or 0.0)
            sig = str(it.get("signal") or "HOLD").upper()
            sig_tr = str(it.get("signal_tr") or sig)
            score = float(it.get("composite_score") or 0.0)
            mr_trig = bool((it.get("mean_reversion") or {}).get("triggered"))
            cond = str(r["condition"]).upper()
            target = r["target_value"]

            hit = False
            reason_tr = ""
            if cond == "PRICE_ABOVE" and target is not None and px >= float(target):
                hit = True
                reason_tr = f"Fiyat hedefi aştı: <b>₺{px:.2f}</b> ≥ ₺{float(target):.2f}"
            elif cond == "PRICE_BELOW" and target is not None and px <= float(target):
                hit = True
                reason_tr = f"Fiyat destek/hedef altına indi: <b>₺{px:.2f}</b> ≤ ₺{float(target):.2f}"
            elif cond == "SIGNAL_BUY" and sig in ("BUY", "STRONG_BUY"):
                hit = True
                reason_tr = f"Yeni alım sinyali: <b>{sig_tr}</b> (Skor: {score:+.1f})"
            elif cond == "SIGNAL_MR" and mr_trig:
                mr_t = (it.get("mean_reversion") or {}).get("target_mean_price")
                hit = True
                reason_tr = f"⚡ Aşırı satım tepki kurulumu tetiklendi (Hedef: ₺{mr_t})"

            if hit:
                self.db.execute(
                    "UPDATE price_alerts SET active = 0, triggered_at = ?, triggered_price = ? WHERE id = ?",
                    (now, px, r["id"]),
                )
                target_chat = str(r["chat_id"])
                if target_chat == "default" and default_chat_id:
                    target_chat = default_chat_id
                note_line = f"\n📝 Not: {r['note']}" if r["note"] else ""
                tp = it.get("trade_plan") or {}
                plan_line = (
                    f"\n🛡️ Stop: ₺{tp['stop_loss']:.2f} | H1: ₺{tp['take_profit_1']:.2f} | H2: ₺{tp['take_profit_2']:.2f}"
                    if tp.get("stop_loss") and tp.get("take_profit_1")
                    else ""
                )
                msg_html = (
                    f"🔔 <b>BIST Quant Alarm Tetiklendi — {sym}</b>\n"
                    f"{reason_tr}\n"
                    f"Anlık Fiyat: <b>₺{px:.2f}</b> ({chg:+.2f}%) | Skor: {score:+.1f} [{sig_tr}]"
                    f"{plan_line}{note_line}"
                )
                triggered_events.append(
                    {
                        "alert_id": r["id"],
                        "type": "ALERT",
                        "chat_id": target_chat,
                        "symbol": sym,
                        "condition": cond,
                        "price": px,
                        "signal": sig,
                        "message_html": msg_html,
                    }
                )

        if newly_flipped:
            for cid, syms in self.get_all_watchlists().items():
                target_chat = default_chat_id if cid == "default" else cid
                if not target_chat:
                    continue
                for sym in syms:
                    if sym not in newly_flipped:
                        continue
                    it = item_map.get(sym)
                    if not it:
                        continue
                    tp = it.get("trade_plan") or {}
                    msg_html = (
                        f"⭐ <b>Takip Listesi Sinyal Değişimi — {sym}</b>\n"
                        f"Durum: <b>{it['signal_tr']}</b> (Skor: {it['composite_score']:+.1f})\n"
                        f"Fiyat: <b>₺{it['price']:.2f}</b> ({it['change_pct']:+.2f}%)\n"
                        f"🛡️ Stop: ₺{tp.get('stop_loss', 0):.2f} | H1: ₺{tp.get('take_profit_1', 0):.2f}"
                    )
                    triggered_events.append(
                        {
                            "alert_id": None,
                            "type": "WATCHLIST_FLIP",
                            "chat_id": target_chat,
                            "symbol": sym,
                            "condition": "WATCHLIST_BUY_FLIP",
                            "price": it["price"],
                            "signal": it["signal"],
                            "message_html": msg_html,
                        }
                    )

        return triggered_events

    def record_and_check_kap_dedup(self, dedup_key: str) -> bool:
        """Return True if this KAP/VBTS alert has not been sent before, and mark it sent."""
        existing = self.db.fetchone("SELECT dedup_key FROM kap_alert_log WHERE dedup_key = ?", (dedup_key,))
        if existing:
            return False
        now = time.time()
        if self.db.use_pg:
            self.db.execute(
                "INSERT INTO kap_alert_log (dedup_key, sent_at) VALUES (?, ?) ON CONFLICT (dedup_key) DO NOTHING",
                (dedup_key, now),
            )
        else:
            self.db.execute(
                "INSERT OR IGNORE INTO kap_alert_log (dedup_key, sent_at) VALUES (?, ?)",
                (dedup_key, now),
            )
        return True

    # ---------------- Morning & Evening AI Digest Subscriptions (v6.0) ----------------

    def get_subscription(self, chat_id: str | None = None) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        row = self.db.fetchone(
            "SELECT chat_id, morning_enabled, evening_enabled, updated_at FROM digest_subscriptions WHERE chat_id = ?",
            (cid,),
        )
        if not row:
            return {"chat_id": cid, "morning_enabled": False, "evening_enabled": False}
        return {
            "chat_id": cid,
            "morning_enabled": bool(row["morning_enabled"]),
            "evening_enabled": bool(row["evening_enabled"]),
        }

    def set_subscription(
        self,
        chat_id: str | None = None,
        morning_enabled: bool | None = None,
        evening_enabled: bool | None = None,
    ) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        cur = self.get_subscription(cid)
        m_val = cur["morning_enabled"] if morning_enabled is None else bool(morning_enabled)
        e_val = cur["evening_enabled"] if evening_enabled is None else bool(evening_enabled)
        now = time.time()
        if self.db.use_pg:
            self.db.execute(
                """
                INSERT INTO digest_subscriptions (chat_id, morning_enabled, evening_enabled, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (chat_id) DO UPDATE SET
                    morning_enabled = EXCLUDED.morning_enabled,
                    evening_enabled = EXCLUDED.evening_enabled,
                    updated_at = EXCLUDED.updated_at
                """,
                (cid, int(m_val), int(e_val), now),
            )
        else:
            self.db.execute(
                """
                INSERT OR REPLACE INTO digest_subscriptions (chat_id, morning_enabled, evening_enabled, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (cid, int(m_val), int(e_val), now),
            )
        return {"chat_id": cid, "morning_enabled": m_val, "evening_enabled": e_val}

    def toggle_subscription(self, slot: str, chat_id: str | None = None) -> dict[str, Any]:
        cur = self.get_subscription(chat_id)
        if slot == "morning":
            return self.set_subscription(chat_id, morning_enabled=not cur["morning_enabled"])
        return self.set_subscription(chat_id, evening_enabled=not cur["evening_enabled"])

    def list_subscribers(self, slot: str) -> list[str]:
        if not self._ensure_schema():
            return []
        col = "morning_enabled" if slot == "morning" else "evening_enabled"
        try:
            rows = self.db.fetchall(f"SELECT chat_id FROM digest_subscriptions WHERE {col} = 1")
        except Exception:
            return []
        return [str(r["chat_id"]) for r in rows if str(r["chat_id"]) != "default"]

    def record_digest_sent(self, chat_id: str, slot: str, date_str: str) -> bool:
        """Return True if not yet sent for (chat_id, slot, date_str) and mark it delivered."""
        key = f"{chat_id}:{slot}:{date_str}"
        existing = self.db.fetchone("SELECT dedup_key FROM digest_delivery_log WHERE dedup_key = ?", (key,))
        if existing:
            return False
        now = time.time()
        if self.db.use_pg:
            self.db.execute(
                "INSERT INTO digest_delivery_log (dedup_key, sent_at) VALUES (?, ?) ON CONFLICT (dedup_key) DO NOTHING",
                (key, now),
            )
        else:
            self.db.execute(
                "INSERT OR IGNORE INTO digest_delivery_log (dedup_key, sent_at) VALUES (?, ?)",
                (key, now),
            )
        return True

    def get_favorite_notes(self, chat_id: str | None = None) -> dict[str, str]:
        if not self._ensure_schema():
            return {}
        cid = self._clean_chat(chat_id)
        try:
            rows = self.db.fetchall("SELECT symbol, note FROM favorite_notes WHERE chat_id = ?", (cid,))
        except Exception:
            return {}
        return {str(r["symbol"]): str(r["note"]) for r in rows}

    def save_favorite_note(self, symbol: str, note: str, chat_id: str | None = None) -> bool:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        now = time.time()
        if not note.strip():
            return self.delete_favorite_note(sym, cid)
        if self.db.use_pg:
            self.db.execute(
                "INSERT INTO favorite_notes (chat_id, symbol, note, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (chat_id, symbol) DO UPDATE SET note = EXCLUDED.note, updated_at = EXCLUDED.updated_at",
                (cid, sym, note, now),
            )
        else:
            self.db.execute(
                "INSERT OR REPLACE INTO favorite_notes (chat_id, symbol, note, updated_at) VALUES (?, ?, ?, ?)",
                (cid, sym, note, now),
            )
        return True

    def delete_favorite_note(self, symbol: str, chat_id: str | None = None) -> bool:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        cnt = self.db.execute("DELETE FROM favorite_notes WHERE chat_id = ? AND symbol = ?", (cid, sym))
        return cnt > 0

