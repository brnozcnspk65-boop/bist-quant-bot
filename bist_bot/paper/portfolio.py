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

    def analyze_rebalance_needs(
        self,
        chat_id: str | None = None,
        ohlcv_map: dict[str, Any] | None = None,
        max_sector_pct: float | None = None,
        correlation_threshold: float = 0.75,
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
        return {
            "chat_id": cid,
            "max_sector_limit_pct": sec_limit,
            "correlation_threshold": correlation_threshold,
            **plan.to_dict(),
        }

