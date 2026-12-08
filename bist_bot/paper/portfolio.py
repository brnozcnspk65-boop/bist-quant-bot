"""SQLite-backed BIST Paper Trading Portfolio with risk guardrails & auto SL/TP tracking."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.base import MarketDataProvider
from bist_bot.universe import get_stock_info, normalize_symbol


class PaperPortfolio:
    """Manages virtual TRY cash, open BIST positions, sector exposure, and trade history."""

    def __init__(
        self,
        db_path: Path | None = None,
        config: BotConfig | None = None,
    ) -> None:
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
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT UNIQUE NOT NULL,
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
                    note TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS trade_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    price REAL NOT NULL,
                    commission REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0,
                    realized_pnl_pct REAL NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL,
                    executed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alert_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    score REAL NOT NULL,
                    sent_at REAL NOT NULL
                );
                """
            )
            row = conn.execute("SELECT id FROM account WHERE id = 1").fetchone()
            if not row:
                now = datetime.now(timezone.utc).isoformat()
                cap = self.config.risk.initial_capital_try
                conn.execute(
                    "INSERT INTO account (id, initial_capital, cash, updated_at) VALUES (1, ?, ?, ?)",
                    (cap, cap, now),
                )
            conn.commit()

    def reset(self, initial_capital: float | None = None) -> dict[str, Any]:
        cap = float(initial_capital or self.config.risk.initial_capital_try)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM trade_history")
            conn.execute(
                "UPDATE account SET initial_capital = ?, cash = ?, updated_at = ? WHERE id = 1",
                (cap, cap, now),
            )
            conn.commit()
        return self.get_summary()

    def get_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            acc = dict(conn.execute("SELECT * FROM account WHERE id = 1").fetchone())
            pos_rows = [dict(r) for r in conn.execute("SELECT * FROM positions ORDER BY symbol").fetchall()]
            hist_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM trade_history ORDER BY id DESC LIMIT 50"
                ).fetchall()
            ]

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
    ) -> dict[str, Any]:
        """Open or add to a paper BIST position with risk & sector guardrails."""
        clean = normalize_symbol(symbol)
        info = get_stock_info(clean)
        if shares <= 0 or price <= 0:
            raise ValueError("Adet ve fiyat pozitif olmalıdır.")

        summary = self.get_summary()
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

        # Sector exposure cap guardrail
        current_sector_pct = summary["sector_allocation_pct"].get(info.sector, 0.0)
        added_pct = (gross / max(total_equity, 1.0)) * 100.0
        if current_sector_pct + added_pct > self.config.risk.max_sector_pct + 0.5:
            raise ValueError(
                f"Sektör yoğunlaşma limiti ({info.sector}: %{current_sector_pct + added_pct:.1f} > "
                f"%{self.config.risk.max_sector_pct:.0f})."
            )

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            new_cash = summary["cash"] - total_cost
            conn.execute(
                "UPDATE account SET cash = ?, updated_at = ? WHERE id = 1",
                (new_cash, now),
            )
            if existing:
                new_shares = existing["shares"] + shares
                new_avg = (existing["shares"] * existing["avg_entry"] + gross) / new_shares
                conn.execute(
                    """
                    UPDATE positions
                    SET shares = ?, avg_entry = ?, last_price = ?, stop_loss = ?, tp1 = ?, tp2 = ?, note = ?
                    WHERE symbol = ?
                    """,
                    (new_shares, round(new_avg, 2), exec_price, stop_loss, tp1, tp2, note, clean),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO positions
                    (symbol, name, sector, shares, avg_entry, last_price, stop_loss, tp1, tp2, tp1_hit, opened_at, note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (clean, info.name, info.sector, shares, exec_price, exec_price, stop_loss, tp1, tp2, now, note),
                )

            conn.execute(
                """
                INSERT INTO trade_history
                (symbol, side, shares, price, commission, realized_pnl, realized_pnl_pct, reason, executed_at)
                VALUES (?, 'BUY', ?, ?, ?, 0, 0, ?, ?)
                """,
                (clean, shares, exec_price, commission, note or "MANUAL_BUY", now),
            )
            conn.commit()

        return self.get_summary()

    def sell(
        self,
        symbol: str,
        price: float,
        shares: int | None = None,
        reason: str = "MANUAL_SELL",
    ) -> dict[str, Any]:
        """Close full or partial paper BIST position."""
        clean = normalize_symbol(symbol)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM positions WHERE symbol = ?", (clean,)).fetchone()
            if not row:
                raise ValueError(f"{clean} için açık pozisyon bulunamadı.")
            pos = dict(row)
            sell_shares = pos["shares"] if shares is None else min(shares, pos["shares"])
            if sell_shares <= 0:
                raise ValueError("Satış adedi pozitif olmalıdır.")

            exec_price = round(price * (1.0 - self.config.risk.slippage_rate), 2)
            gross = sell_shares * exec_price
            commission = round(gross * self.config.risk.commission_rate, 2)
            proceeds = gross - commission

            realized_pnl = (exec_price - pos["avg_entry"]) * sell_shares - commission
            realized_pct = (exec_price / pos["avg_entry"] - 1.0) * 100.0 if pos["avg_entry"] > 0 else 0.0

            acc = dict(conn.execute("SELECT * FROM account WHERE id = 1").fetchone())
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "UPDATE account SET cash = ?, updated_at = ? WHERE id = 1",
                (acc["cash"] + proceeds, now),
            )

            remaining = pos["shares"] - sell_shares
            if remaining == 0:
                conn.execute("DELETE FROM positions WHERE symbol = ?", (clean,))
            else:
                new_stop = max(pos["stop_loss"], round(pos["avg_entry"] * 1.002, 2)) if reason == "AUTO_TP1" else pos["stop_loss"]
                tp1_flag = 1 if reason == "AUTO_TP1" else pos["tp1_hit"]
                conn.execute(
                    "UPDATE positions SET shares = ?, last_price = ?, stop_loss = ?, tp1_hit = ? WHERE symbol = ?",
                    (remaining, exec_price, new_stop, tp1_flag, clean),
                )

            conn.execute(
                """
                INSERT INTO trade_history
                (symbol, side, shares, price, commission, realized_pnl, realized_pnl_pct, reason, executed_at)
                VALUES (?, 'SELL', ?, ?, ?, ?, ?, ?, ?)
                """,
                (clean, sell_shares, exec_price, commission, round(realized_pnl, 2), round(realized_pct, 2), reason, now),
            )
            conn.commit()

        return self.get_summary()

    def refresh_and_check_stops(
        self,
        provider: MarketDataProvider,
        auto_execute: bool = True,
    ) -> dict[str, Any]:
        """Fetch latest prices for all open positions and optionally trigger SL/TP1/TP2."""
        summary = self.get_summary()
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
            with self._connect() as conn:
                conn.execute(
                    "UPDATE positions SET last_price = ? WHERE symbol = ?",
                    (latest_price, sym),
                )
                conn.execute("UPDATE account SET updated_at = ? WHERE id = 1", (now,))
                conn.commit()

            if auto_execute:
                if latest_price <= p["stop_loss"]:
                    self.sell(sym, price=latest_price, reason="AUTO_STOP_LOSS")
                    events.append(f"🛑 {sym} Stop-Loss tetiklendi (₺{latest_price:.2f} ≤ ₺{p['stop_loss']:.2f})")
                elif latest_price >= p["tp2"]:
                    self.sell(sym, price=latest_price, reason="AUTO_TP2")
                    events.append(f"🎯 {sym} TP2 hedefi tamamlandı (₺{latest_price:.2f} ≥ ₺{p['tp2']:.2f})")
                elif not p["tp1_hit"] and latest_price >= p["tp1"] and p["shares"] >= 2:
                    half = p["shares"] // 2
                    self.sell(sym, price=latest_price, shares=half, reason="AUTO_TP1")
                    events.append(
                        f"✅ {sym} TP1 kısmi kâr al ({half} lot @ ₺{latest_price:.2f}); stop başabaşa çekildi."
                    )

        return {"summary": self.get_summary(), "events": events}
