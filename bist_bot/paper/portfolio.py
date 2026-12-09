"""Persistent Multi-User BIST Paper Trading Portfolio (SQLite / PostgreSQL) with risk guardrails & auto SL/TP tracking (v5.0)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.base import MarketDataProvider
from bist_bot.db import UnifiedDB
from bist_bot.universe import get_stock_info, normalize_symbol


class PaperPortfolio:
    """Manages per-user virtual TRY cash, open BIST positions, sector exposure, and trade history."""

    def __init__(
        self,
        db_path: Path | None = None,
        config: BotConfig | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        use_pg = db_path is None
        self.db = UnifiedDB(self.db_path, use_env_postgres=use_pg)
        self._init_db()

    @staticmethod
    def _clean_chat(chat_id: str | None) -> str:
        c = str(chat_id or "").strip()
        return c if c else "default"

    def _init_db(self) -> None:
        self.db.execute_script(
            [
                """
                CREATE TABLE IF NOT EXISTS user_accounts (
                    chat_id TEXT PRIMARY KEY,
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS user_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    avg_entry REAL NOT NULL,
                    last_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    tp1 REAL NOT NULL,
                    tp2 REAL NOT NULL,
                    tp1_hit INTEGER NOT NULL DEFAULT 0,
                    opened_at TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    UNIQUE (chat_id, symbol)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS user_trade_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    price REAL NOT NULL,
                    commission REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0,
                    realized_pnl_pct REAL NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL,
                    executed_at TEXT NOT NULL
                )
                """,
            ]
        )
        self._ensure_account("default")

    def _ensure_account(self, chat_id: str) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        acc = self.db.fetchone("SELECT * FROM user_accounts WHERE chat_id = ?", (cid,))
        if acc is None:
            now = datetime.now(timezone.utc).isoformat()
            cap = self.config.risk.initial_capital_try
            if self.db.use_pg:
                self.db.execute(
                    """
                    INSERT INTO user_accounts (chat_id, initial_capital, cash, updated_at)
                    VALUES (?, ?, ?, ?) ON CONFLICT (chat_id) DO NOTHING
                    """,
                    (cid, cap, cap, now),
                )
            else:
                self.db.execute(
                    """
                    INSERT OR IGNORE INTO user_accounts (chat_id, initial_capital, cash, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cid, cap, cap, now),
                )
            acc = self.db.fetchone("SELECT * FROM user_accounts WHERE chat_id = ?", (cid,))
        return acc or {
            "chat_id": cid,
            "initial_capital": self.config.risk.initial_capital_try,
            "cash": self.config.risk.initial_capital_try,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def reset(self, initial_capital: float | None = None, chat_id: str | None = None) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        self._ensure_account(cid)
        cap = float(initial_capital or self.config.risk.initial_capital_try)
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute("DELETE FROM user_positions WHERE chat_id = ?", (cid,))
        self.db.execute("DELETE FROM user_trade_history WHERE chat_id = ?", (cid,))
        self.db.execute(
            "UPDATE user_accounts SET initial_capital = ?, cash = ?, updated_at = ? WHERE chat_id = ?",
            (cap, cap, now, cid),
        )
        return self.get_summary(chat_id=cid)

    def get_summary(self, chat_id: str | None = None) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        acc = self._ensure_account(cid)
        pos_rows = self.db.fetchall(
            "SELECT * FROM user_positions WHERE chat_id = ? ORDER BY symbol",
            (cid,),
        )
        hist_rows = self.db.fetchall(
            "SELECT * FROM user_trade_history WHERE chat_id = ? ORDER BY id DESC LIMIT 50",
            (cid,),
        )

        invested_cost = 0.0
        market_value = 0.0
        sector_alloc: dict[str, float] = {}
        positions_out: list[dict[str, Any]] = []

        for p in pos_rows:
            cost = p["shares"] * p["avg_entry"]
            val = p["shares"] * p["last_price"]
            upnl = val - cost
            upnl_pct = (p["last_price"] / p["avg_entry"] - 1.0) * 100.0 if p["avg_entry"] > 0 else 0.0
            invested_cost += cost
            market_value += val
            sector_alloc[p["sector"]] = sector_alloc.get(p["sector"], 0.0) + val
            positions_out.append(
                {
                    **p,
                    "cost_basis": round(cost, 2),
                    "market_value": round(val, 2),
                    "unrealized_pnl": round(upnl, 2),
                    "unrealized_pnl_pct": round(upnl_pct, 2),
                }
            )

        total_equity = acc["cash"] + market_value
        total_pnl = total_equity - acc["initial_capital"]
        total_pnl_pct = (total_pnl / acc["initial_capital"] * 100.0) if acc["initial_capital"] > 0 else 0.0
        realized_pnl = sum(h["realized_pnl"] for h in hist_rows if h["side"] == "SELL")

        sector_pct = {
            sec: round(val / max(total_equity, 1.0) * 100.0, 1)
            for sec, val in sorted(sector_alloc.items(), key=lambda kv: kv[1], reverse=True)
        }

        return {
            "chat_id": cid,
            "initial_capital": round(acc["initial_capital"], 2),
            "cash": round(acc["cash"], 2),
            "market_value": round(market_value, 2),
            "total_equity": round(total_equity, 2),
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "unrealized_pnl": round(market_value - invested_cost, 2),
            "realized_pnl": round(realized_pnl, 2),
            "open_position_count": len(positions_out),
            "max_open_positions": self.config.risk.max_open_positions,
            "sector_allocation_pct": sector_pct,
            "positions": positions_out,
            "history": hist_rows,
            "updated_at": acc["updated_at"],
        }

    def buy(
        self,
        symbol: str,
        shares: int,
        price: float,
        stop_loss: float,
        tp1: float,
        tp2: float,
        note: str = "",
        chat_id: str | None = None,
    ) -> dict[str, Any]:
        """Open or add to a paper BIST position with risk & sector guardrails."""
        cid = self._clean_chat(chat_id)
        clean = normalize_symbol(symbol)
        info = get_stock_info(clean)
        if shares <= 0 or price <= 0:
            raise ValueError("Adet ve fiyat pozitif olmalıdır.")

        summary = self.get_summary(chat_id=cid)
        total_equity = summary["total_equity"]
        existing = next((p for p in summary["positions"] if p["symbol"] == clean), None)

        if existing is None and summary["open_position_count"] >= self.config.risk.max_open_positions:
            raise ValueError(
                f"Maksimum açık pozisyon sınırına ulaşıldı ({self.config.risk.max_open_positions})."
            )

        exec_price = round(price * (1.0 + self.config.risk.slippage_rate), 2)
        gross = shares * exec_price
        commission = round(gross * self.config.risk.commission_rate, 2)
        total_cost = gross + commission

        if total_cost > summary["cash"]:
            raise ValueError(
                f"Yetersiz nakit. Gerekli: ₺{total_cost:,.2f}, Mevcut nakit: ₺{summary['cash']:,.2f}"
            )

        current_sector_pct = summary["sector_allocation_pct"].get(info.sector, 0.0)
        added_pct = (gross / max(total_equity, 1.0)) * 100.0
        if current_sector_pct + added_pct > self.config.risk.max_sector_pct + 0.5:
            raise ValueError(
                f"Sektör yoğunlaşma limiti ({info.sector}: %{current_sector_pct + added_pct:.1f} > "
                f"%{self.config.risk.max_sector_pct:.0f})."
            )

        now = datetime.now(timezone.utc).isoformat()
        new_cash = summary["cash"] - total_cost
        self.db.execute(
            "UPDATE user_accounts SET cash = ?, updated_at = ? WHERE chat_id = ?",
            (new_cash, now, cid),
        )
        if existing:
            new_shares = existing["shares"] + shares
            new_avg = (existing["shares"] * existing["avg_entry"] + gross) / new_shares
            self.db.execute(
                """
                UPDATE user_positions
                SET shares = ?, avg_entry = ?, last_price = ?, stop_loss = ?, tp1 = ?, tp2 = ?, note = ?
                WHERE chat_id = ? AND symbol = ?
                """,
                (new_shares, round(new_avg, 2), exec_price, stop_loss, tp1, tp2, note, cid, clean),
            )
        else:
            self.db.execute(
                """
                INSERT INTO user_positions
                (chat_id, symbol, name, sector, shares, avg_entry, last_price, stop_loss, tp1, tp2, tp1_hit, opened_at, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (cid, clean, info.name, info.sector, shares, exec_price, exec_price, stop_loss, tp1, tp2, now, note),
            )

        self.db.execute(
            """
            INSERT INTO user_trade_history
            (chat_id, symbol, side, shares, price, commission, realized_pnl, realized_pnl_pct, reason, executed_at)
            VALUES (?, ?, 'BUY', ?, ?, ?, 0, 0, ?, ?)
            """,
            (cid, clean, shares, exec_price, commission, note or "MANUAL_BUY", now),
        )
        return self.get_summary(chat_id=cid)

    def sell(
        self,
        symbol: str,
        price: float,
        shares: int | None = None,
        reason: str = "MANUAL_SELL",
        chat_id: str | None = None,
    ) -> dict[str, Any]:
        """Close full or partial paper BIST position."""
        cid = self._clean_chat(chat_id)
        clean = normalize_symbol(symbol)
        pos = self.db.fetchone(
            "SELECT * FROM user_positions WHERE chat_id = ? AND symbol = ?",
            (cid, clean),
        )
        if not pos:
            raise ValueError(f"{clean} için açık pozisyon bulunamadı.")

        sell_shares = pos["shares"] if shares is None else min(shares, pos["shares"])
        if sell_shares <= 0:
            raise ValueError("Satış adedi pozitif olmalıdır.")

        exec_price = round(price * (1.0 - self.config.risk.slippage_rate), 2)
        gross = sell_shares * exec_price
        commission = round(gross * self.config.risk.commission_rate, 2)
        proceeds = gross - commission

        realized_pnl = (exec_price - pos["avg_entry"]) * sell_shares - commission
        realized_pct = (exec_price / pos["avg_entry"] - 1.0) * 100.0 if pos["avg_entry"] > 0 else 0.0

        acc = self._ensure_account(cid)
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute(
            "UPDATE user_accounts SET cash = ?, updated_at = ? WHERE chat_id = ?",
            (acc["cash"] + proceeds, now, cid),
        )

        remaining = pos["shares"] - sell_shares
        if remaining == 0:
            self.db.execute("DELETE FROM user_positions WHERE chat_id = ? AND symbol = ?", (cid, clean))
        else:
            new_stop = (
                max(pos["stop_loss"], round(pos["avg_entry"] * 1.002, 2))
                if reason == "AUTO_TP1"
                else pos["stop_loss"]
            )
            tp1_flag = 1 if reason == "AUTO_TP1" else pos["tp1_hit"]
            self.db.execute(
                "UPDATE user_positions SET shares = ?, last_price = ?, stop_loss = ?, tp1_hit = ? WHERE chat_id = ? AND symbol = ?",
                (remaining, exec_price, new_stop, tp1_flag, cid, clean),
            )

        self.db.execute(
            """
            INSERT INTO user_trade_history
            (chat_id, symbol, side, shares, price, commission, realized_pnl, realized_pnl_pct, reason, executed_at)
            VALUES (?, ?, 'SELL', ?, ?, ?, ?, ?, ?, ?)
            """,
            (cid, clean, sell_shares, exec_price, commission, round(realized_pnl, 2), round(realized_pct, 2), reason, now),
        )
        return self.get_summary(chat_id=cid)

    def refresh_and_check_stops(
        self,
        provider: MarketDataProvider,
        auto_execute: bool = True,
        chat_id: str | None = None,
    ) -> dict[str, Any]:
        """Fetch latest prices for all open positions and optionally trigger SL/TP1/TP2."""
        cid = self._clean_chat(chat_id)
        summary = self.get_summary(chat_id=cid)
        positions = summary["positions"]
        if not positions:
            return {"summary": summary, "events": []}

        symbols = [p["symbol"] for p in positions]
        data = provider.get_many_ohlcv(symbols, timeframe="1d")
        events: list[str] = []
        now = datetime.now(timezone.utc).isoformat()

        for p in positions:
            sym = p["symbol"]
            res = data.get(sym)
            if res is None or res.df.empty:
                continue
            latest_price = round(float(res.df["Close"].iloc[-1]), 2)
            self.db.execute(
                "UPDATE user_positions SET last_price = ? WHERE chat_id = ? AND symbol = ?",
                (latest_price, cid, sym),
            )
            self.db.execute("UPDATE user_accounts SET updated_at = ? WHERE chat_id = ?", (now, cid))

            if auto_execute:
                if latest_price <= p["stop_loss"]:
                    self.sell(sym, price=latest_price, reason="AUTO_STOP_LOSS", chat_id=cid)
                    events.append(f"🛑 {sym} Stop-Loss tetiklendi (₺{latest_price:.2f} ≤ ₺{p['stop_loss']:.2f})")
                elif latest_price >= p["tp2"]:
                    self.sell(sym, price=latest_price, reason="AUTO_TP2", chat_id=cid)
                    events.append(f"🎯 {sym} TP2 hedefi tamamlandı (₺{latest_price:.2f} ≥ ₺{p['tp2']:.2f})")
                elif not p["tp1_hit"] and latest_price >= p["tp1"] and p["shares"] >= 2:
                    half = p["shares"] // 2
                    self.sell(sym, price=latest_price, shares=half, reason="AUTO_TP1", chat_id=cid)
                    events.append(
                        f"✅ {sym} TP1 kısmi kâr al ({half} lot @ ₺{latest_price:.2f}); stop başabaşa çekildi."
                    )

        return {"summary": self.get_summary(chat_id=cid), "events": events}
