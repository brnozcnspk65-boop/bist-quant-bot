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
                    peak_price REAL NOT NULL DEFAULT 0,
                    trailing_stop_pct REAL NOT NULL DEFAULT 4.0,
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
                """
                CREATE TABLE IF NOT EXISTS user_viop_positions (
                    chat_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    contracts INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    last_price REAL NOT NULL,
                    margin_try REAL NOT NULL,
                    opened_at TEXT NOT NULL,
                    PRIMARY KEY (chat_id, symbol)
                )
                """,
            ]
        )
        for alter_sql in (
            "ALTER TABLE user_positions ADD COLUMN peak_price REAL NOT NULL DEFAULT 0",
            "ALTER TABLE user_positions ADD COLUMN trailing_stop_pct REAL NOT NULL DEFAULT 4.0",
        ):
            try:
                self.db.execute(alter_sql)
            except Exception:
                pass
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

        viop_rows = self.db.fetchall("SELECT * FROM user_viop_positions WHERE chat_id = ?", (cid,))
        viop_pnl = sum((v["entry_price"] - v["last_price"]) * v["contracts"] * 10 for v in viop_rows)
        viop_margin = sum(v["margin_try"] for v in viop_rows)

        total_equity = acc["cash"] + market_value + viop_pnl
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
            "unrealized_pnl": round(market_value - invested_cost + viop_pnl, 2),
            "realized_pnl": round(realized_pnl, 2),
            "viop_pnl": round(viop_pnl, 2),
            "viop_margin": round(viop_margin, 2),
            "viop_positions": viop_rows,
            "open_position_count": len(positions_out),
            "max_open_positions": self.config.risk.max_open_positions,
            "sector_allocation_pct": sector_pct,
            "positions": positions_out,
            "history": hist_rows,
            "updated_at": acc["updated_at"],
        }

    def get_broker_snapshot(self, chat_id: str | None = None) -> dict[str, Any]:
        """Return normalized cash and positions snapshot for OMS broker reconciliation."""
        summary = self.get_summary(chat_id=chat_id)
        return {
            "chat_id": summary["chat_id"],
            "cash": float(summary["cash"]),
            "total_equity": float(summary["total_equity"]),
            "positions": [
                {
                    "symbol": str(p["symbol"]),
                    "shares": int(p["shares"]),
                    "avg_price": float(p["avg_entry"]),
                    "market_price": float(p["last_price"]),
                }
                for p in summary.get("positions", [])
            ],
            "updated_at": summary["updated_at"],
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
        execution_algo: str = "INSTANT",
        num_slices: int = 1,
        adv_shares: float | None = None,
        daily_volatility: float = 0.025,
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

        algo_norm = str(execution_algo or "INSTANT").strip().upper()
        if algo_norm in ("TWAP", "VWAP") or adv_shares is not None:
            from bist_bot.backtest.market_impact import simulate_order_execution

            eff_slices = (
                8
                if algo_norm in ("TWAP", "VWAP") and int(num_slices or 0) <= 1
                else max(1, int(num_slices or 8))
            )
            rep = simulate_order_execution(
                symbol=clean,
                side="BUY",
                shares=shares,
                reference_price=price,
                adv_shares=adv_shares,
                daily_volatility=daily_volatility,
                algo_mode=algo_norm if algo_norm in ("INSTANT", "TWAP", "VWAP") else "INSTANT",
                num_slices=eff_slices,
            )
            exec_price = rep.avg_execution_price
        else:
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
            new_peak = max(float(existing.get("peak_price") or exec_price), exec_price)
            self.db.execute(
                """
                UPDATE user_positions
                SET shares = ?, avg_entry = ?, last_price = ?, peak_price = ?, stop_loss = ?, tp1 = ?, tp2 = ?, note = ?
                WHERE chat_id = ? AND symbol = ?
                """,
                (new_shares, round(new_avg, 2), exec_price, new_peak, stop_loss, tp1, tp2, note, cid, clean),
            )
        else:
            self.db.execute(
                """
                INSERT INTO user_positions
                (chat_id, symbol, name, sector, shares, avg_entry, last_price, stop_loss, tp1, tp2, tp1_hit, peak_price, trailing_stop_pct, opened_at, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 4.0, ?, ?)
                """,
                (cid, clean, info.name, info.sector, shares, exec_price, exec_price, stop_loss, tp1, tp2, exec_price, now, note),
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
        execution_algo: str = "INSTANT",
        num_slices: int = 1,
        adv_shares: float | None = None,
        daily_volatility: float = 0.025,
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

        algo_norm = str(execution_algo or "INSTANT").strip().upper()
        if algo_norm in ("TWAP", "VWAP") or adv_shares is not None:
            from bist_bot.backtest.market_impact import simulate_order_execution

            eff_slices = (
                8
                if algo_norm in ("TWAP", "VWAP") and int(num_slices or 0) <= 1
                else max(1, int(num_slices or 8))
            )
            rep = simulate_order_execution(
                symbol=clean,
                side="SELL",
                shares=sell_shares,
                reference_price=price,
                adv_shares=adv_shares,
                daily_volatility=daily_volatility,
                algo_mode=algo_norm if algo_norm in ("INSTANT", "TWAP", "VWAP") else "INSTANT",
                num_slices=eff_slices,
            )
            exec_price = rep.avg_execution_price
        else:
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
        """Fetch latest prices, ratchet trailing stops upward on winners, and trigger SL/TP1/TP2."""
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
            prev_peak = float(p.get("peak_price") or p.get("avg_entry") or latest_price)
            new_peak = round(max(prev_peak, latest_price), 2)
            trail_pct = float(p.get("trailing_stop_pct") or 4.0)
            cur_stop = float(p["stop_loss"])
            avg_entry = float(p["avg_entry"])
            gain_pct = ((latest_price / avg_entry) - 1.0) * 100.0 if avg_entry > 0 else 0.0

            # Ratchet Trailing Stop upward when TP1 hit or gain >= +3% (never lowers stop!)
            if trail_pct > 0 and (p.get("tp1_hit") or gain_pct >= 3.0):
                candidate_stop = round(new_peak * (1.0 - trail_pct / 100.0), 2)
                if candidate_stop > cur_stop + 0.05 and candidate_stop < latest_price:
                    events.append(
                        f"🛡️ {sym} İzleyen Stop yukarı çekildi: ₺{cur_stop:.2f} → ₺{candidate_stop:.2f} (Zirve ₺{new_peak:.2f})"
                    )
                    cur_stop = candidate_stop

            self.db.execute(
                "UPDATE user_positions SET last_price = ?, peak_price = ?, stop_loss = ? WHERE chat_id = ? AND symbol = ?",
                (latest_price, new_peak, cur_stop, cid, sym),
            )
            self.db.execute("UPDATE user_accounts SET updated_at = ? WHERE chat_id = ?", (now, cid))

            if auto_execute:
                if latest_price <= cur_stop:
                    reason = "AUTO_TRAILING_STOP" if (p.get("tp1_hit") or cur_stop >= avg_entry) else "AUTO_STOP_LOSS"
                    self.sell(sym, price=latest_price, reason=reason, chat_id=cid)
                    lbl = "İzleyen Stop (Kâr Koruması)" if reason == "AUTO_TRAILING_STOP" else "Stop-Loss"
                    events.append(f"🛑 {sym} {lbl} tetiklendi (₺{latest_price:.2f} ≤ ₺{cur_stop:.2f})")
                elif latest_price >= p["tp2"]:
                    self.sell(sym, price=latest_price, reason="AUTO_TP2", chat_id=cid)
                    events.append(f"🎯 {sym} TP2 hedefi tamamlandı (₺{latest_price:.2f} ≥ ₺{p['tp2']:.2f})")
                elif not p["tp1_hit"] and latest_price >= p["tp1"] and p["shares"] >= 2:
                    half = p["shares"] // 2
                    self.sell(sym, price=latest_price, shares=half, reason="AUTO_TP1", chat_id=cid)
                    events.append(
                        f"✅ {sym} TP1 kısmi kâr al ({half} lot @ ₺{latest_price:.2f}); kalan stop başabaşa çekildi (sıfır risk)."
                    )

        return {"summary": self.get_summary(chat_id=cid), "events": events}

    def diagnose_portfolio(
        self,
        chat_id: str | None = None,
        screener_items: list[dict[str, Any]] | None = None,
        ohlcv_map: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """AI Portfolio Doctor (v6.2): evaluates sector concentration, cash buffer, stop protection & signal drift."""
        cid = self._clean_chat(chat_id)
        summary = self.get_summary(chat_id=cid)
        positions = summary["positions"]
        equity = max(1.0, float(summary["total_equity"]))
        cash = float(summary["cash"])
        cash_pct = round((cash / equity) * 100.0, 1)
        invested_pct = round(100.0 - cash_pct, 1)
        sec_alloc: dict[str, float] = summary.get("sector_allocation_pct") or {}

        item_map = {str(x.get("symbol") or "").upper(): x for x in (screener_items or []) if x.get("symbol")}

        score = 82.0
        risks: list[str] = []
        strengths: list[str] = []
        recommendations: list[str] = []

        if not positions:
            return {
                "chat_id": cid,
                "health_score": 100,
                "grade": "A",
                "grade_label_tr": "Tam Nakit / Beklemede",
                "cash_pct": 100.0,
                "invested_pct": 0.0,
                "top_sector": None,
                "top_sector_pct": 0.0,
                "open_count": 0,
                "tp1_secured_count": 0,
                "trailing_protected_count": 0,
                "risks": [],
                "strengths": ["Portföy %100 nakitte — piyasa fırsatlarını beklemek için tam esnekliğe sahipsin."],
                "recommendations": [
                    "💎 AI Altın Fırsatlar veya 🟢 AL sinyali veren 2–3 farklı sektör hissesiyle kademeli başlangıç yapabilirsin."
                ],
                "verdict_tr": "Sanal portföyünde açık pozisyon yok. İlk alımında sistem otomatik %4 İzleyen Stop ve TP1 %50 Kâr Al korumasını devreye alacaktır.",
            }

        top_sector = next(iter(sec_alloc.keys()), None)
        top_sector_pct = float(sec_alloc.get(top_sector, 0.0)) if top_sector else 0.0

        # 1. Sector concentration analysis
        if top_sector and top_sector_pct >= 45.0:
            score -= 22.0
            risks.append(f"⚠️ {top_sector} ağırlığı %{top_sector_pct:.1f} ile çok yüksek (tek sektör şoku riski).")
            recommendations.append(f"{top_sector} pozisyonlarında kısmi kâr alıp farklı lider sektörlere dağıtmayı değerlendir.")
        elif top_sector and top_sector_pct >= 32.0:
            score -= 10.0
            risks.append(f"⚡ {top_sector} sektörü portföyün %{top_sector_pct:.1f}'ini oluşturuyor.")
        else:
            strengths.append("Sektör dağılımı dengeli; tek sektör yoğunlaşması sınır içinde.")

        # 2. Cash buffer check
        if cash_pct < 12.0:
            score -= 12.0
            risks.append(f"⚠️ Nakit tamponu düşük (%{cash_pct:.1f}); ani düşüşlerde ortalama/fırsat alanı dar.")
            recommendations.append("En az %15–20 nakit (veya PPF) tamponu tutmak dalgalı BIST seanslarında avantaj sağlar.")
        elif 15.0 <= cash_pct <= 55.0:
            strengths.append(f"Sağlıklı nakit tamponu (%{cash_pct:.1f}) mevcut.")

        # 3. Position-level stop, trailing & signal health
        tp1_secured = 0
        trailing_protected = 0
        near_stop_syms: list[str] = []
        sell_signal_syms: list[str] = []

        for p in positions:
            sym = p["symbol"]
            px = float(p["last_price"])
            avg = float(p["avg_entry"])
            sl = float(p["stop_loss"])
            if p.get("tp1_hit"):
                tp1_secured += 1
            if sl >= avg:
                trailing_protected += 1
            if px > 0 and sl > 0 and ((px - sl) / px) * 100.0 <= 2.2:
                near_stop_syms.append(sym)
            scr = item_map.get(sym)
            if scr and str(scr.get("signal") or "").upper() in ("SELL", "STRONG_SELL"):
                sell_signal_syms.append(sym)

        if tp1_secured > 0:
            score += min(8.0, tp1_secured * 4.0)
            strengths.append(f"✅ {tp1_secured} pozisyonda TP1 kısmi kâr alındı ve stop başabaşa çekildi (sıfır risk).")
        if trailing_protected > 0:
            strengths.append(f"🛡️ {trailing_protected} pozisyonda İzleyen Stop kârı kilitliyor.")
        if near_stop_syms:
            score -= min(15.0, len(near_stop_syms) * 6.0)
            risks.append(f"🛑 Stop seviyesine çok yakın (≤%2.2) pozisyonlar: {', '.join(near_stop_syms)}.")
        if sell_signal_syms:
            score -= min(18.0, len(sell_signal_syms) * 8.0)
            risks.append(f"📉 Teknik olarak SAT sinyaline dönen hisseler: {', '.join(sell_signal_syms)}.")
            recommendations.append(f"{', '.join(sell_signal_syms)} için stop disiplinini sıkılaştır veya kâr/zarar realize etmeyi değerlendir.")

        if len(positions) == 1 and invested_pct > 30.0:
            score -= 8.0
            recommendations.append("Tek hisseye bağlı riski azaltmak için farklı sektörlerden 2–4 pozisyona bölmek daha sağlıklıdır.")
        elif len(positions) >= 3:
            strengths.append(f"{len(positions)} hisseyle çeşitlendirme aktif.")

        rebalance_plan = None
        try:
            rebalance_plan = self.analyze_rebalance_needs(chat_id=cid, ohlcv_map=ohlcv_map)
            if rebalance_plan.get("rebalance_needed"):
                acts = rebalance_plan.get("actions", [])
                recommendations.append(
                    f"⚖️ Portföy Dengeleme: {len(acts)} pozisyonda lot azaltarak ₺{rebalance_plan.get('total_freed_cash_try', 0):,.0f} nakit serbest bırakabilirsin."
                )
                for act in acts[:3]:
                    sym = act.get("symbol")
                    lots = act.get("reduce_shares") or act.get("shares_to_sell", 0)
                    reason = act.get("reason_tr") or act.get("rebalance_reason", "")
                    recommendations.append(f"• {sym}: {lots} lot sat (Hedef: %{act.get('target_weight_pct', 0):.1f}) - {reason}")
        except Exception:
            pass

        if not recommendations:
            recommendations.append("Portföy dengesi ve stop disiplini iyi görünüyor; Fiyatları Güncelle ile İzleyen Stop'u düzenli çalıştır.")

        final_score = int(round(max(15.0, min(100.0, score))))
        if final_score >= 80:
            grade, glbl = "A", "Çok Sağlıklı"
        elif final_score >= 65:
            grade, glbl = "B", "Dengeli"
        elif final_score >= 48:
            grade, glbl = "C", "Dikkat Gerekli"
        else:
            grade, glbl = "D", "Yüksek Risk"

        verdict = (
            f"Portföy Sağlık Skoru {final_score}/100 ({glbl}). "
            f"Toplam %{invested_pct:.0f} hissede, %{cash_pct:.0f} nakitte; "
            f"{len(risks)} risk uyarısı ve {len(strengths)} güçlü yön tespit edildi."
        )

        return {
            "chat_id": cid,
            "health_score": final_score,
            "grade": grade,
            "grade_label_tr": glbl,
            "cash_pct": cash_pct,
            "invested_pct": invested_pct,
            "top_sector": top_sector,
            "top_sector_pct": top_sector_pct,
            "open_count": len(positions),
            "tp1_secured_count": tp1_secured,
            "trailing_protected_count": trailing_protected,
            "rebalance_plan": rebalance_plan,
            "risks": risks[:5],
            "strengths": strengths[:4],
            "recommendations": recommendations[:4],
            "verdict_tr": verdict,
        }

    def viop_short(
        self,
        symbol: str,
        contracts: int,
        price: float,
        chat_id: str | None = None,
    ) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        if contracts <= 0 or price <= 0:
            raise ValueError("Kontrat adedi ve fiyat pozitif olmalıdır.")
        margin = contracts * price * 10 * 0.15
        summary = self.get_summary(chat_id=cid)
        if summary["cash"] < margin:
            raise ValueError(f"Yetersiz teminat. Gerekli: ₺{margin:,.2f}, Mevcut: ₺{summary['cash']:,.2f}")
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute("UPDATE user_accounts SET cash = cash - ?, updated_at = ? WHERE chat_id = ?", (margin, now, cid))
        self.db.execute(
            """
            INSERT INTO user_viop_positions (chat_id, symbol, contracts, entry_price, last_price, margin_try, opened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(chat_id, symbol) DO UPDATE SET
            contracts = contracts + excluded.contracts,
            entry_price = (entry_price * contracts + excluded.entry_price * excluded.contracts) / (contracts + excluded.contracts),
            margin_try = margin_try + excluded.margin_try
            """,
            (cid, symbol, contracts, price, price, margin, now),
        )
        return self.get_summary(chat_id=cid)

    def viop_close(
        self,
        symbol: str,
        price: float,
        chat_id: str | None = None,
    ) -> dict[str, Any]:
        cid = self._clean_chat(chat_id)
        pos = self.db.fetchone("SELECT * FROM user_viop_positions WHERE chat_id = ? AND symbol = ?", (cid, symbol))
        if not pos:
            raise ValueError(f"Açık VIOP pozisyonu bulunamadı: {symbol}")
        pnl = (pos["entry_price"] - price) * pos["contracts"] * 10
        refund = pos["margin_try"] + pnl
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute("UPDATE user_accounts SET cash = cash + ?, updated_at = ? WHERE chat_id = ?", (refund, now, cid))
        self.db.execute("DELETE FROM user_viop_positions WHERE chat_id = ? AND symbol = ?", (cid, symbol))
        return self.get_summary(chat_id=cid)

    def compute_risk_budget_allocation(
        self,
        chat_id: str | None = None,
        ohlcv_map: dict[str, Any] | None = None,
        returns_df: Any | None = None,
        alpha_picks: list[dict[str, Any]] | None = None,
        method: str | None = None,
        cov_method: str | None = None,
        ewma_span: int | None = None,
        ewma_blend: float | None = None,
        min_weight: float | None = None,
        max_weight: float | None = None,
        max_sector_pct: float | None = None,
        turnover_limit: float | None = None,
        target_cash_pct: float | None = None,
        risk_aversion: float | None = None,
        cvar_alpha: float | None = None,
        min_trade_try: float = 500.0,
    ) -> dict[str, Any]:
        """Compute cost-aware convex risk-budgeted target allocation and rebalance orders for open positions."""
        import numpy as np
        import pandas as pd
        from bist_bot.risk.optimizer import (
            OptimizationConstraints,
            build_views_from_alpha_picks,
            estimate_psd_covariance,
            optimize_portfolio,
        )

        cid = self._clean_chat(chat_id)
        summary = self.get_summary(chat_id=cid)
        positions = summary.get("positions", [])
        total_equity = float(summary.get("total_equity", 0.0))
        opt_cfg = self.config.optimization
        eff_method = str(method or opt_cfg.normalized_method()).strip().lower()
        eff_cov_method = str(cov_method or opt_cfg.normalized_cov_method()).strip().lower()
        eff_ewma_span = max(2, int(ewma_span if ewma_span is not None else opt_cfg.ewma_span))
        eff_ewma_blend = float(np.clip(ewma_blend if ewma_blend is not None else opt_cfg.ewma_blend, 0.0, 1.0))
        eff_cvar_alpha = float(np.clip(cvar_alpha if cvar_alpha is not None else opt_cfg.cvar_alpha, 0.5, 0.999))
        eff_ra = max(0.1, float(risk_aversion if risk_aversion is not None else opt_cfg.bl_risk_aversion))
        eff_cash = float(np.clip(target_cash_pct if target_cash_pct is not None else opt_cfg.target_cash_pct, 0.0, 0.95))
        eff_max_w = float(np.clip(max_weight if max_weight is not None else opt_cfg.max_weight, 0.05, 1.0))
        eff_min_w = float(np.clip(min_weight if min_weight is not None else opt_cfg.min_weight, 0.0, eff_max_w))
        eff_sec_w = (
            float(np.clip(float(max_sector_pct) / 100.0, 0.10, 1.0))
            if max_sector_pct is not None
            else float(np.clip(opt_cfg.max_sector_weight, 0.10, 1.0))
        )
        eff_turnover_raw = float(turnover_limit) if turnover_limit is not None else float(opt_cfg.turnover_limit)
        eff_turnover = eff_turnover_raw if 0.0 < eff_turnover_raw <= 1.0 else None

        if not positions or total_equity <= 0.0:
            return {
                "status": "empty_portfolio",
                "method": eff_method,
                "cov_method": eff_cov_method,
                "total_equity": round(total_equity, 2),
                "matrix_diagnostics": {},
                "orders": [],
                "summary_tr": "Risk bütçeli dengeleme için açık pozisyon bulunmuyor.",
            }

        pos_by_sym = {str(p["symbol"]): p for p in positions}
        syms = list(pos_by_sym.keys())
        rets_clean = pd.DataFrame()
        if isinstance(returns_df, pd.DataFrame) and not returns_df.empty:
            avail = [s for s in syms if s in returns_df.columns]
            if avail:
                rets_clean = returns_df[avail].replace([np.inf, -np.inf], np.nan).dropna(how="all").fillna(0.0)
        elif isinstance(ohlcv_map, dict) and ohlcv_map:
            s_map: dict[str, pd.Series] = {}
            for s in syms:
                df_s = ohlcv_map.get(s)
                if isinstance(df_s, pd.DataFrame) and "Close" in df_s.columns and len(df_s) >= 2:
                    s_map[s] = df_s["Close"].pct_change()
            if s_map:
                rets_clean = pd.DataFrame(s_map).replace([np.inf, -np.inf], np.nan).dropna(how="all").fillna(0.0)

        if rets_clean.empty or len(rets_clean) < 15 or len(rets_clean.columns) == 0:
            return {
                "status": "insufficient_data",
                "method": eff_method,
                "cov_method": eff_cov_method,
                "total_equity": round(total_equity, 2),
                "matrix_diagnostics": {},
                "orders": [],
                "summary_tr": "Kovaryans ve risk bütçesi hesabı için yeterli geçmiş getiri verisi bulunamadı.",
            }

        used_syms = list(rets_clean.columns)
        prev_weights = {
            s: float(pos_by_sym[s]["market_value"]) / total_equity
            for s in used_syms
        }
        sector_map = {s: str(pos_by_sym[s].get("sector") or "Diğer") for s in used_syms}
        cov_est = estimate_psd_covariance(
            rets_clean,
            method=eff_cov_method,
            ewma_span=eff_ewma_span,
            ewma_blend=eff_ewma_blend,
        )
        matrix_diag = cov_est.diagnostics()

        views = None
        if eff_method == "black_litterman" and alpha_picks:
            raw_views = build_views_from_alpha_picks(alpha_picks)
            views = [v for v in raw_views if v.get("symbol") in used_syms]

        constraints = OptimizationConstraints(
            min_weight=min(eff_min_w, (1.0 - eff_cash) / max(1, len(used_syms))),
            max_weight=eff_max_w,
            max_sector_weight=eff_sec_w,
            turnover_limit=eff_turnover,
            sector_map=sector_map,
            prev_weights=prev_weights,
            target_cash_pct=eff_cash,
        )
        opt_res = optimize_portfolio(
            rets_clean,
            method=eff_method,
            constraints=constraints,
            cov_method=eff_cov_method,
            ewma_span=eff_ewma_span,
            ewma_blend=eff_ewma_blend,
            risk_aversion=eff_ra,
            tau=float(opt_cfg.bl_tau),
            risk_free_rate=float(opt_cfg.risk_free_rate_pct) / 100.0,
            cvar_alpha=eff_cvar_alpha,
            views=views,
        )

        comm_rate = float(self.config.risk.commission_rate)
        slip_rate = float(self.config.risk.slippage_rate)
        orders: list[dict[str, Any]] = []
        est_comm_total = 0.0
        est_slip_total = 0.0
        for sym in used_syms:
            pos = pos_by_sym[sym]
            px = float(pos.get("last_price") or pos.get("avg_entry") or 0.0)
            cur_shares = int(pos.get("shares") or 0)
            cur_val = float(pos.get("market_value") or (cur_shares * px))
            target_w = float(opt_res.weights.get(sym, 0.0))
            target_val = total_equity * target_w
            delta_val = target_val - cur_val
            if px <= 0.0 or abs(delta_val) < max(0.0, float(min_trade_try)):
                action = "HOLD"
                delta_shares = 0
                notional = 0.0
            elif delta_val > 0.0:
                delta_shares = int(delta_val // px)
                action = "BUY" if delta_shares > 0 else "HOLD"
                notional = delta_shares * px
            else:
                delta_shares = -min(cur_shares, int(abs(delta_val) // px))
                action = "SELL" if delta_shares < 0 else "HOLD"
                notional = abs(delta_shares) * px
            comm_try = notional * comm_rate
            slip_try = notional * slip_rate
            est_comm_total += comm_try
            est_slip_total += slip_try
            orders.append({
                "symbol": sym,
                "sector": sector_map[sym],
                "action": action,
                "current_shares": cur_shares,
                "delta_shares": delta_shares,
                "target_shares": max(0, cur_shares + delta_shares),
                "reference_price": round(px, 2),
                "current_weight_pct": round(prev_weights[sym] * 100.0, 2),
                "target_weight_pct": round(target_w * 100.0, 2),
                "risk_contribution_pct": round(float(opt_res.risk_contributions_pct.get(sym, 0.0)), 2),
                "notional_try": round(notional, 2),
                "estimated_cost_try": round(comm_try + slip_try, 2),
                "stop_loss": round(float(pos.get("stop_loss") or (px * 0.92)), 2),
                "tp1": round(float(pos.get("tp1") or (px * 1.15)), 2),
                "tp2": round(float(pos.get("tp2") or (px * 1.25)), 2),
            })

        active_count = sum(1 for o in orders if o["action"] != "HOLD")
        est_total_cost = est_comm_total + est_slip_total
        return {
            "status": "ok",
            "chat_id": cid,
            "method": opt_res.method,
            "method_label_tr": opt_res.method_label_tr,
            "cov_method": eff_cov_method,
            "total_equity": round(total_equity, 2),
            "cash_available": round(float(summary.get("cash", 0.0)), 2),
            "target_cash_pct": round(float(opt_res.cash_weight_pct), 2),
            "current_weights_pct": {s: round(v * 100.0, 2) for s, v in prev_weights.items()},
            "target_weights_pct": opt_res.weights_pct,
            "risk_contributions_pct": opt_res.risk_contributions_pct,
            "sector_weights_pct": opt_res.sector_weights_pct,
            "portfolio_vol_annual_pct": opt_res.portfolio_vol_annual_pct,
            "cvar_95_daily_pct": opt_res.cvar_95_daily_pct,
            "diversification_ratio": opt_res.diversification_ratio,
            "effective_n_bets": opt_res.effective_n_bets,
            "effective_n_risk": opt_res.effective_n_risk,
            "turnover_one_way_pct": opt_res.turnover_one_way_pct,
            "constraints_satisfied": opt_res.constraints_satisfied,
            "constraint_notes": opt_res.constraint_notes,
            "estimated_commission_try": round(est_comm_total, 2),
            "estimated_slippage_try": round(est_slip_total, 2),
            "estimated_total_cost_try": round(est_total_cost, 2),
            "matrix_diagnostics": matrix_diag,
            "active_order_count": active_count,
            "orders": orders,
            "summary_tr": (
                f"{opt_res.method_label_tr} ile {active_count} aktif dengeleme emri üretildi; "
                f"tek yön devir %{opt_res.turnover_one_way_pct:.1f}, tahmini maliyet ₺{est_total_cost:,.2f}, "
                f"matris durumu: {matrix_diag.get('health_label_tr', 'N/A')}."
            ),
        }

    def apply_rebalance_plan(
        self,
        plan: dict[str, Any],
        chat_id: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Execute sells-before-buys from a risk-budgeted rebalance plan (dry-run by default)."""
        cid = self._clean_chat(chat_id or plan.get("chat_id"))
        orders = [o for o in (plan.get("orders") or []) if isinstance(o, dict) and o.get("action") in ("BUY", "SELL")]
        if dry_run or not orders:
            return {
                "dry_run": bool(dry_run),
                "executed": [],
                "skipped": orders if dry_run else [],
                "errors": [],
                "portfolio": self.get_summary(chat_id=cid),
            }

        sells = [o for o in orders if o["action"] == "SELL"]
        buys = [o for o in orders if o["action"] == "BUY"]
        executed: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for order in sells:
            sym = str(order["symbol"])
            qty = abs(int(order.get("delta_shares") or 0))
            px = float(order.get("reference_price") or 0.0)
            if qty <= 0 or px <= 0.0:
                continue
            try:
                self.sell(symbol=sym, price=px, shares=qty, reason="CONVEX_REBALANCE", chat_id=cid)
                executed.append({"symbol": sym, "side": "SELL", "shares": qty, "price": px})
            except Exception as exc:
                errors.append({"symbol": sym, "side": "SELL", "error": str(exc)})

        for order in buys:
            sym = str(order["symbol"])
            qty = abs(int(order.get("delta_shares") or 0))
            px = float(order.get("reference_price") or 0.0)
            if qty <= 0 or px <= 0.0:
                continue
            sl = float(order.get("stop_loss") or round(px * 0.92, 2))
            tp1 = float(order.get("tp1") or round(px * 1.15, 2))
            tp2 = float(order.get("tp2") or round(px * 1.25, 2))
            try:
                self.buy(symbol=sym, shares=qty, price=px, stop_loss=sl, tp1=tp1, tp2=tp2, note="CONVEX_REBALANCE", chat_id=cid)
                executed.append({"symbol": sym, "side": "BUY", "shares": qty, "price": px})
            except Exception as exc:
                errors.append({"symbol": sym, "side": "BUY", "error": str(exc)})

        return {
            "dry_run": False,
            "executed": executed,
            "skipped": [],
            "errors": errors,
            "portfolio": self.get_summary(chat_id=cid),
        }

    def optimize_rebalance_plan(
        self,
        chat_id: str | None = None,
        ohlcv_map: dict[str, Any] | None = None,
        returns_df: Any | None = None,
        signal_scores: dict[str, float] | None = None,
        alpha_picks: list[dict[str, Any]] | None = None,
        views: list[dict[str, Any]] | None = None,
        method: str | None = None,
        cov_method: str | None = None,
        ewma_span: int | None = None,
        ewma_blend: float | None = None,
        cvar_alpha: float | None = None,
        risk_aversion: float | None = None,
        bl_tau: float | None = None,
        min_weight: float | None = None,
        max_weight: float | None = None,
        max_sector_pct: float | None = None,
        turnover_limit: float | None = None,
        target_cash_pct: float | None = None,
        risk_free_rate_pct: float | None = None,
    ) -> dict[str, Any]:
        """Generate convex-optimization-backed target weights & lot-level rebalance orders for open positions."""
        import pandas as pd
        from bist_bot.risk.optimizer import (
            OptimizationConstraints,
            build_views_from_alpha_picks,
            optimize_portfolio,
        )

        cid = self._clean_chat(chat_id)
        summary = self.get_summary(chat_id=cid)
        positions = summary.get("positions", [])
        opt_cfg = self.config.optimization
        eff_method = str(method or opt_cfg.normalized_method()).strip().lower()
        eff_cov_method = str(cov_method or opt_cfg.normalized_cov_method()).strip().lower()
        eff_ewma_span = max(2, int(ewma_span if ewma_span is not None else opt_cfg.ewma_span))
        eff_ewma_blend = float(ewma_blend if ewma_blend is not None else opt_cfg.ewma_blend)
        eff_cvar_alpha = float(cvar_alpha if cvar_alpha is not None else opt_cfg.cvar_alpha)
        eff_ra = float(risk_aversion if risk_aversion is not None else opt_cfg.bl_risk_aversion)
        eff_tau = float(bl_tau if bl_tau is not None else opt_cfg.bl_tau)
        eff_rf = float(risk_free_rate_pct if risk_free_rate_pct is not None else opt_cfg.risk_free_rate_pct) / 100.0
        eff_cash = max(0.0, min(0.95, float(target_cash_pct if target_cash_pct is not None else opt_cfg.target_cash_pct)))
        eff_max_w = max(0.05, min(1.0, float(max_weight if max_weight is not None else opt_cfg.max_weight)))
        eff_min_w = max(0.0, min(eff_max_w, float(min_weight if min_weight is not None else opt_cfg.min_weight)))
        eff_sec_w = (
            max(0.10, min(1.0, float(max_sector_pct) / 100.0))
            if max_sector_pct is not None
            else max(0.10, min(1.0, float(opt_cfg.max_sector_weight)))
        )
        eff_turnover = float(turnover_limit) if turnover_limit is not None else float(opt_cfg.turnover_limit)
        if eff_turnover <= 0 or eff_turnover > 1.0:
            eff_turnover = None

        total_equity = float(summary.get("total_equity", 0.0))
        if not positions or total_equity <= 0:
            return {
                "chat_id": cid,
                "status": "empty_portfolio",
                "method": eff_method,
                "cov_method": eff_cov_method,
                "total_equity": round(total_equity, 2),
                "orders": [],
                "weights_pct": {},
                "risk_contributions_pct": {},
                "matrix_diagnostics": {},
                "summary_tr": "Açık pozisyon bulunmadığı için optimizasyon dengelemesi üretilemedi.",
            }

        pos_by_sym = {str(p["symbol"]): p for p in positions}
        syms = list(pos_by_sym.keys())
        sector_map = {s: str(pos_by_sym[s].get("sector") or "Diğer") for s in syms}
        prev_weights = {
            s: max(0.0, float(pos_by_sym[s].get("market_value", 0.0)) / total_equity)
            for s in syms
        }

        rets_input: pd.DataFrame | None = None
        if isinstance(returns_df, pd.DataFrame) and not returns_df.empty:
            cols = [s for s in syms if s in returns_df.columns]
            if cols:
                rets_input = returns_df[cols].copy()
        elif ohlcv_map:
            series_map: dict[str, pd.Series] = {}
            for s in syms:
                df = ohlcv_map.get(s)
                if isinstance(df, pd.DataFrame) and "Close" in df.columns and len(df) >= 3:
                    series_map[s] = df["Close"].pct_change()
            if series_map:
                rets_input = pd.DataFrame(series_map).dropna(how="all")

        if rets_input is None or rets_input.empty or len(rets_input.columns) == 0:
            return {
                "chat_id": cid,
                "status": "insufficient_data",
                "method": eff_method,
                "cov_method": eff_cov_method,
                "total_equity": round(total_equity, 2),
                "orders": [],
                "weights_pct": {},
                "risk_contributions_pct": {},
                "matrix_diagnostics": {},
                "summary_tr": "Optimizasyon için yeterli geçmiş getiri verisi bulunamadı.",
            }

        opt_syms = list(rets_input.columns)
        eff_min_w_adj = min(eff_min_w, (1.0 - eff_cash) / max(1, len(opt_syms)))
        eff_max_w_adj = max(eff_max_w, (1.0 - eff_cash) / max(1, len(opt_syms)))
        eff_sec_w_adj = max(eff_sec_w, eff_max_w_adj)

        eff_views: list[dict[str, Any]] | None = list(views) if views else None
        if eff_method == "black_litterman" and not eff_views:
            if alpha_picks:
                eff_views = build_views_from_alpha_picks(alpha_picks, symbols=opt_syms)
            elif signal_scores:
                auto_views: list[dict[str, Any]] = []
                for s in opt_syms:
                    if s in signal_scores:
                        sc = float(signal_scores[s])
                        exp_ret = float(max(-0.25, min(0.35, (sc / 100.0) * 0.30 + 0.05)))
                        conf = float(max(0.30, min(0.85, 0.40 + abs(sc) / 200.0)))
                        auto_views.append(
                            {
                                "symbol": s,
                                "expected_return_annual": exp_ret,
                                "confidence": conf,
                            }
                        )
                eff_views = auto_views or None

        constraints = OptimizationConstraints(
            min_weight=eff_min_w_adj,
            max_weight=eff_max_w_adj,
            max_sector_weight=eff_sec_w_adj,
            turnover_limit=eff_turnover,
            sector_map={s: sector_map[s] for s in opt_syms},
            prev_weights={s: prev_weights.get(s, 0.0) for s in opt_syms},
            target_cash_pct=eff_cash,
        )

        res = optimize_portfolio(
            returns=rets_input,
            method=eff_method,
            constraints=constraints,
            cov_method=eff_cov_method,
            ewma_span=eff_ewma_span,
            ewma_blend=eff_ewma_blend,
            risk_aversion=eff_ra,
            tau=eff_tau,
            risk_free_rate=eff_rf,
            cvar_alpha=eff_cvar_alpha,
            views=eff_views,
            alpha_picks=alpha_picks if eff_method == "black_litterman" and not eff_views else None,
        )

        comm_rate = float(self.config.risk.commission_rate)
        orders: list[dict[str, Any]] = []
        for s in opt_syms:
            p = pos_by_sym[s]
            px = float(p.get("last_price") or 0.0)
            cur_shares = int(p.get("shares") or 0)
            target_w = float(res.weights.get(s, 0.0))
            target_val = total_equity * target_w
            target_shares = int(target_val // px) if px > 0 else cur_shares
            delta_shares = target_shares - cur_shares
            if delta_shares > 0:
                action = "BUY"
            elif delta_shares < 0:
                action = "SELL"
            else:
                action = "HOLD"
            est_comm = round(abs(delta_shares) * px * comm_rate, 2) if px > 0 else 0.0
            cur_w_pct = round(prev_weights.get(s, 0.0) * 100.0, 2)
            tgt_w_pct = round(target_w * 100.0, 2)
            orders.append(
                {
                    "symbol": s,
                    "sector": sector_map[s],
                    "last_price": round(px, 2),
                    "current_shares": cur_shares,
                    "target_shares": target_shares,
                    "delta_shares": delta_shares,
                    "action": action,
                    "current_weight_pct": cur_w_pct,
                    "target_weight_pct": tgt_w_pct,
                    "weight_delta_pct": round(tgt_w_pct - cur_w_pct, 2),
                    "target_value_try": round(target_val, 2),
                    "estimated_commission_try": est_comm,
                    "risk_contribution_pct": float(res.risk_contributions_pct.get(s, 0.0)),
                }
            )

        cm = res.covariance_meta or {}
        mat_diag = {
            "method": cm.get("method"),
            "shrinkage_intensity": cm.get("shrinkage_intensity"),
            "ewma_span": cm.get("ewma_span"),
            "min_eigenvalue": cm.get("min_eigenvalue"),
            "max_eigenvalue": cm.get("max_eigenvalue"),
            "condition_number": cm.get("condition_number"),
            "is_psd": cm.get("is_psd"),
            "observations": cm.get("observations"),
        }
        return {
            "chat_id": cid,
            "status": "ok",
            "method": res.method,
            "method_label_tr": res.method_label_tr,
            "cov_method": eff_cov_method,
            "total_equity": round(total_equity, 2),
            "target_cash_pct": res.cash_weight_pct,
            "weights_pct": res.weights_pct,
            "risk_contributions_pct": res.risk_contributions_pct,
            "sector_weights_pct": res.sector_weights_pct,
            "portfolio_vol_annual_pct": res.portfolio_vol_annual_pct,
            "cvar_95_daily_pct": res.cvar_95_daily_pct,
            "diversification_ratio": res.diversification_ratio,
            "turnover_one_way_pct": res.turnover_one_way_pct,
            "constraints_satisfied": res.constraints_satisfied,
            "constraint_notes": res.constraint_notes,
            "matrix_diagnostics": mat_diag,
            "orders": orders,
            "summary_tr": res.summary_tr or f"{res.method_label_tr} ile {len(orders)} pozisyon için dengeleme planı hazırlandı.",
        }

    def analyze_rebalance_needs(
        self,
        chat_id: str | None = None,
        ohlcv_map: dict[str, Any] | None = None,
        max_sector_pct: float | None = None,
        correlation_threshold: float = 0.75,
        allocation_method: str | None = None,
        signal_scores: dict[str, float] | None = None,
        alpha_picks: list[dict[str, Any]] | None = None,
        views: list[dict[str, Any]] | None = None,
        cov_method: str | None = None,
        ewma_span: int | None = None,
        cvar_alpha: float | None = None,
        turnover_limit: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate sector concentration and pairwise correlations, producing lot-level rebalance plan."""
        from bist_bot.risk.portfolio_risk import generate_portfolio_rebalance_plan

        cid = self._clean_chat(chat_id)
        summary = self.get_summary(chat_id=cid)
        sec_limit = max_sector_pct if max_sector_pct is not None else float(self.config.risk.max_sector_pct)
        plan = generate_portfolio_rebalance_plan(
            positions=summary.get("positions", []),
            total_equity=float(summary.get("total_equity", 0.0)),
            cash=float(summary.get("cash", 0.0)),
            ohlcv_map=ohlcv_map,
            max_sector_pct=sec_limit,
            correlation_threshold=correlation_threshold,
        )
        out = {
            "chat_id": cid,
            "max_sector_limit_pct": sec_limit,
            "correlation_threshold": correlation_threshold,
            **plan.to_dict(),
        }
        if allocation_method is not None:
            out["convex_optimization"] = self.optimize_rebalance_plan(
                chat_id=cid,
                ohlcv_map=ohlcv_map,
                signal_scores=signal_scores,
                alpha_picks=alpha_picks,
                views=views,
                method=allocation_method,
                cov_method=cov_method,
                ewma_span=ewma_span,
                cvar_alpha=cvar_alpha,
                max_sector_pct=sec_limit,
                turnover_limit=turnover_limit,
            )
        return out

