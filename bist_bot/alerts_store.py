"""SQLite-backed Watchlist, Price/Signal Alert Engine & Signal Flip Tracker (v4.0)."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.universe import normalize_symbol

VALID_CONDITIONS = {"PRICE_ABOVE", "PRICE_BELOW", "SIGNAL_BUY", "SIGNAL_MR"}

_CONDITION_LABELS: dict[str, str] = {
    "PRICE_ABOVE": "Fiyat ≥ Hedef",
    "PRICE_BELOW": "Fiyat ≤ Hedef",
    "SIGNAL_BUY": "AL / GÜÇLÜ AL Sinyali",
    "SIGNAL_MR": "⚡ Tepki AL Fırsatı",
}


class AlertsStore:
    """Manages per-user watchlists, price/signal alerts, and signal flip detection."""

    def __init__(self, db_path: Path | None = None, config: BotConfig | None = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    chat_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    added_at REAL NOT NULL,
                    PRIMARY KEY (chat_id, symbol)
                );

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
                );

                CREATE TABLE IF NOT EXISTS signal_snapshots (
                    symbol TEXT PRIMARY KEY,
                    last_signal TEXT NOT NULL,
                    last_score REAL NOT NULL,
                    last_price REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.commit()

    @staticmethod
    def _clean_chat(chat_id: str | None) -> str:
        c = str(chat_id or "").strip()
        return c if c else "default"

    # ---------------- Watchlist ----------------

    def get_watchlist(self, chat_id: str | None = None) -> list[str]:
        cid = self._clean_chat(chat_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT symbol FROM watchlist WHERE chat_id = ? ORDER BY added_at DESC",
                (cid,),
            ).fetchall()
        return [str(r["symbol"]) for r in rows]

    def add_watchlist(self, symbol: str, chat_id: str | None = None) -> list[str]:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO watchlist (chat_id, symbol, added_at) VALUES (?, ?, ?)",
                (cid, sym, time.time()),
            )
            conn.commit()
        return self.get_watchlist(cid)

    def remove_watchlist(self, symbol: str, chat_id: str | None = None) -> list[str]:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM watchlist WHERE chat_id = ? AND symbol = ?",
                (cid, sym),
            )
            conn.commit()
        return self.get_watchlist(cid)

    def toggle_watchlist(self, symbol: str, chat_id: str | None = None) -> tuple[bool, list[str]]:
        cid = self._clean_chat(chat_id)
        sym = normalize_symbol(symbol)
        cur = self.get_watchlist(cid)
        if sym in cur:
            return False, self.remove_watchlist(sym, cid)
        return True, self.add_watchlist(sym, cid)

    def get_all_watchlists(self) -> dict[str, list[str]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT chat_id, symbol FROM watchlist").fetchall()
        out: dict[str, list[str]] = {}
        for r in rows:
            out.setdefault(str(r["chat_id"]), []).append(str(r["symbol"]))
        return out

    # ---------------- Alerts CRUD ----------------

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["active"] = bool(d["active"])
        d["condition_tr"] = _CONDITION_LABELS.get(d["condition"], d["condition"])
        if d.get("created_at"):
            d["created_at_str"] = datetime.fromtimestamp(
                d["created_at"], tz=ZoneInfo("Europe/Istanbul")
            ).strftime("%d.%m %H:%M")
        if d.get("triggered_at"):
            d["triggered_at_str"] = datetime.fromtimestamp(
                d["triggered_at"], tz=ZoneInfo("Europe/Istanbul")
            ).strftime("%d.%m %H:%M")
        return d

    def list_alerts(self, chat_id: str | None = None, active_only: bool = False) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if chat_id is not None and str(chat_id).strip():
            clauses.append("chat_id = ?")
            params.append(self._clean_chat(chat_id))
        if active_only:
            clauses.append("active = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM price_alerts {where} ORDER BY active DESC, id DESC LIMIT 100",
                params,
            ).fetchall()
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
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO price_alerts (chat_id, symbol, condition, target_value, note, active, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (cid, sym, cond, target_val, (note or "").strip()[:160], now),
            )
            aid = cur.lastrowid
            row = conn.execute("SELECT * FROM price_alerts WHERE id = ?", (aid,)).fetchone()
            conn.commit()
        return self._row_to_dict(row)

    def delete_alert(self, alert_id: int, chat_id: str | None = None) -> bool:
        with self._connect() as conn:
            if chat_id is not None and str(chat_id).strip():
                cur = conn.execute(
                    "DELETE FROM price_alerts WHERE id = ? AND chat_id = ?",
                    (int(alert_id), self._clean_chat(chat_id)),
                )
            else:
                cur = conn.execute("DELETE FROM price_alerts WHERE id = ?", (int(alert_id),))
            conn.commit()
            return cur.rowcount > 0

    # ---------------- Signal Flip & Alert Evaluation ----------------

    def update_signal_snapshots(self, screener_items: list[dict[str, Any]]) -> list[str]:
        """Persist latest screener signals and return symbols that newly flipped to BUY/STRONG_BUY."""
        if not screener_items:
            return []
        now = time.time()
        newly_flipped: list[str] = []
        with self._connect() as conn:
            prev_rows = conn.execute("SELECT symbol, last_signal FROM signal_snapshots").fetchall()
            prev_map = {str(r["symbol"]): str(r["last_signal"]) for r in prev_rows}

            batch = []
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
                batch.append((sym, sig, score, px, now))

            conn.executemany(
                """
                INSERT OR REPLACE INTO signal_snapshots (symbol, last_signal, last_score, last_price, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                batch,
            )
            conn.commit()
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

        with self._connect() as conn:
            active_rows = conn.execute("SELECT * FROM price_alerts WHERE active = 1").fetchall()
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
                    conn.execute(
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
            conn.commit()

        # Watchlist automatic signal flip alerts (fires only on fresh flip into BUY / STRONG_BUY)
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
