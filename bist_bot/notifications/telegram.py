"""Telegram Bot API alert dispatcher with SQLite deduplication & Turkish formatting."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.strategy.regime import MarketRegime
from bist_bot.strategy.scoring import SignalReport


class TelegramNotifier:
    """Formats and delivers BIST trading signals to Telegram with cooldown deduplication."""

    def __init__(
        self,
        bot_token: str | None = None,
        chat_id: str | None = None,
        db_path: Path | None = None,
        config: BotConfig | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.bot_token = bot_token if bot_token is not None else self.config.telegram_bot_token
        self.chat_id = chat_id if chat_id is not None else self.config.telegram_chat_id
        self.db_path = Path(db_path) if db_path else self.config.db_path
        self._init_table()

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def _init_table(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    score REAL NOT NULL,
                    sent_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _is_in_cooldown(self, symbol: str, signal: str) -> bool:
        cutoff = time.time() - self.config.alert_cooldown_hours * 3600
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT sent_at FROM alert_log
                WHERE symbol = ? AND signal = ? AND sent_at >= ?
                ORDER BY sent_at DESC LIMIT 1
                """,
                (symbol, signal, cutoff),
            ).fetchone()
        return row is not None

    def _record_alert(self, symbol: str, signal: str, score: float) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO alert_log (symbol, signal, score, sent_at) VALUES (?, ?, ?, ?)",
                (symbol, signal, score, time.time()),
            )
            conn.commit()

    @staticmethod
    def format_signal_message(report: SignalReport, regime: MarketRegime | None = None) -> str:
        badge = {
            "STRONG_BUY": "🟢 GÜÇLÜ AL",
            "BUY": "🟩 AL",
            "HOLD": "🟡 İZLE / TUT",
            "SELL": "🟧 SAT",
            "STRONG_SELL": "🔴 GÜÇLÜ SAT",
        }.get(report.signal, report.signal_tr)

        tp = report.trade_plan
        lines = [
            f"<b>{badge} — {report.symbol} ({report.name})</b>",
            f"Sektör: {report.sector} | Periyot: <code>{report.timeframe.upper()}</code>",
            f"Fiyat: <b>₺{report.price:.2f}</b> ({report.change_pct:+.2f}%) | Skor: <b>{report.composite_score:+.1f}/100</b>",
            "",
            "📊 <b>Pillar Dağılımı:</b>",
            (
                f"• Trend: {report.pillars.trend:+.0f} | Mom: {report.pillars.momentum:+.0f} | "
                f"Hacim: {report.pillars.volume:+.0f} | Yapı: {report.pillars.structure:+.0f} | "
                f"RS: {report.pillars.relative_strength:+.0f}"
            ),
            "",
            "🛡️ <b>ATR Risk Planı:</b>",
            f"• Giriş: ₺{tp.entry_price:.2f}",
            f"• Stop-Loss: <b>₺{tp.stop_loss:.2f}</b> (-%{tp.stop_distance_pct:.1f})",
            f"• Hedef 1 (2R): <b>₺{tp.take_profit_1:.2f}</b> (+%{tp.tp1_gain_pct:.1f})",
            f"• Hedef 2 (3.5R): <b>₺{tp.take_profit_2:.2f}</b> (+%{tp.tp2_gain_pct:.1f})",
            f"• Önerilen Lot: <b>{tp.suggested_shares:,} adet</b> (₺{tp.position_value_try:,.0f} | Risk: ₺{tp.max_risk_try:,.0f})",
        ]

        if report.reasons:
            lines.append("")
            lines.append("✅ <b>Öne Çıkan Gerekçeler:</b>")
            for r in report.reasons[:3]:
                lines.append(f"• {r}")

        if report.warnings:
            lines.append("")
            lines.append("⚠️ <b>Uyarılar:</b>")
            for w in report.warnings[:2]:
                lines.append(f"• {w}")

        if regime:
            lines.append("")
            lines.append(
                f"🏛️ <b>XU100 Rejimi:</b> {regime.label_tr} (₺{regime.xu100_close:,.2f}, Risk Çarpanı {regime.risk_multiplier}x)"
            )

        lines.append("<i>⚠️ Yatırım tavsiyesi değildir. Sistematik teknik sinyal bildirimidir.</i>")
        return "\n".join(lines)

    def send_text(self, html_text: str, dry_run: bool = False) -> dict[str, Any]:
        """Send an HTML message via Telegram Bot API, or preview in dry-run mode."""
        if dry_run or not self.is_configured:
            return {
                "sent": False,
                "dry_run": True,
                "reason": "TELEGRAM_BOT_TOKEN veya TELEGRAM_CHAT_ID tanımlı değil (önizleme modu)."
                if not self.is_configured
                else "Dry-run aktif.",
                "preview": html_text,
            }

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": html_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            resp = httpx.post(url, json=payload, timeout=10.0)
            data = resp.json()
            ok = resp.status_code == 200 and data.get("ok", False)
            return {"sent": ok, "dry_run": False, "status_code": resp.status_code, "response": data}
        except Exception as exc:
            return {"sent": False, "dry_run": False, "error": str(exc)}

    def dispatch_signals(
        self,
        reports: list[SignalReport],
        regime: MarketRegime | None = None,
        actionable_only: bool = True,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Dispatch alerts for actionable signals while respecting deduplication cooldown."""
        target_signals = {"STRONG_BUY", "BUY", "STRONG_SELL", "SELL"} if actionable_only else None
        results: list[dict[str, Any]] = []

        for rep in reports:
            if target_signals is not None and rep.signal not in target_signals:
                continue
            if not dry_run and self._is_in_cooldown(rep.symbol, rep.signal):
                results.append({"symbol": rep.symbol, "signal": rep.signal, "skipped": "cooldown"})
                continue

            msg = self.format_signal_message(rep, regime=regime)
            res = self.send_text(msg, dry_run=dry_run)
            if res.get("sent"):
                self._record_alert(rep.symbol, rep.signal, rep.composite_score)
            results.append({"symbol": rep.symbol, "signal": rep.signal, **res})

        return results
