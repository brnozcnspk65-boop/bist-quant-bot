"""Two-Way Interactive Telegram Command Bot for BIST Quant (v2.0).

Supports remote Turkish commands via Telegram long-polling (`getUpdates`):
  /yardim, /rejim, /tara [bist30|bist100], /analiz THYAO [1d|4h],
  /backtest ASELS, /portfoy, /al THYAO [lot], /sat THYAO [lot], /guncelle
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from bist_bot.backtest.engine import run_backtest
from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.base import MarketDataProvider
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.data.fundamentals import FundamentalProvider
from bist_bot.notifications.telegram import TelegramNotifier
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.settings_store import SettingsStore
from bist_bot.strategy.regime import evaluate_market_regime
from bist_bot.strategy.scoring import scan_universe_full, score_symbol
from bist_bot.universe import normalize_symbol


class InteractiveTelegramBot:
    """Handles two-way Telegram bot commands with public/private access control."""

    ADMIN_ONLY_COMMANDS = {"/al", "/sat", "/guncelle"}

    def __init__(
        self,
        provider: MarketDataProvider,
        portfolio: PaperPortfolio | None = None,
        settings_store: SettingsStore | None = None,
        bot_token: str | None = None,
        allowed_chat_id: str | None = None,
        config: BotConfig | None = None,
        public_mode: bool = False,
        public_base_url: str = "",
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.provider = provider
        self.portfolio = portfolio or PaperPortfolio(config=self.config)
        self.settings_store = settings_store or SettingsStore(config=self.config)
        self.bot_token = bot_token if bot_token is not None else self.config.telegram_bot_token
        self.allowed_chat_id = (
            str(allowed_chat_id).strip()
            if allowed_chat_id is not None
            else str(self.config.telegram_chat_id).strip()
        )
        self.public_mode = public_mode
        self.public_base_url = (public_base_url or "").strip().rstrip("/")
        self.fund_provider = FundamentalProvider(config=self.config)
        self.screener = AllBistScreener(config=self.config)

    def _is_admin(self, sender_chat_id: str | None) -> bool:
        if not self.allowed_chat_id or not sender_chat_id:
            return True
        allowed_set = {x.strip() for x in self.allowed_chat_id.split(",") if x.strip()}
        return str(sender_chat_id).strip() in allowed_set

    def handle_command(self, text: str, sender_chat_id: str | None = None) -> str:
        """Parse and execute a Turkish slash command, returning an HTML reply string."""
        raw = (text or "").strip()
        if not raw:
            return self._help_text()

        parts = raw.split()
        cmd = parts[0].lower().split("@")[0]
        args = parts[1:]

        if self.public_mode and cmd in self.ADMIN_ONLY_COMMANDS and not self._is_admin(sender_chat_id):
            return (
                "🔒 Bu komut (<code>/al</code>, <code>/sat</code>, <code>/guncelle</code>) "
                "yalnızca bot yöneticisine açıktır.\n\n"
                "Kullanabileceğiniz komutlar: <code>/tum</code>, <code>/rejim</code>, "
                "<code>/tara bist30</code>, <code>/analiz THYAO</code>, <code>/backtest TUPRS</code>."
            )

        try:
            if cmd in ("/start", "/yardim", "/help"):
                return self._help_text()
            if cmd == "/rejim":
                return self._cmd_regime()
            if cmd == "/tum":
                return self._cmd_screener_all()
            if cmd == "/tara":
                univ = args[0] if args else "bist30"
                return self._cmd_scan(univ)
            if cmd == "/analiz":
                if not args:
                    return "⚠️ Kullanım: <code>/analiz THYAO</code> veya <code>/analiz THYAO 4h</code>"
                tf = args[1].lower() if len(args) > 1 and args[1].lower() in ("1d", "4h", "1wk") else "1d"
                return self._cmd_analyze(args[0], tf)
            if cmd == "/backtest":
                if not args:
                    return "⚠️ Kullanım: <code>/backtest ASELS</code>"
                return self._cmd_backtest(args[0])
            if cmd == "/portfoy":
                return self._cmd_portfolio()
            if cmd == "/al":
                if not args:
                    return "⚠️ Kullanım: <code>/al THYAO</code> (önerilen lot) veya <code>/al THYAO 50</code>"
                lot = int(args[1]) if len(args) > 1 and args[1].isdigit() else None
                return self._cmd_buy(args[0], lot)
            if cmd == "/sat":
                if not args:
                    return "⚠️ Kullanım: <code>/sat THYAO</code> (tümü) veya <code>/sat THYAO 25</code>"
                lot = int(args[1]) if len(args) > 1 and args[1].isdigit() else None
                return self._cmd_sell(args[0], lot)
            if cmd == "/guncelle":
                return self._cmd_refresh_portfolio()
            return f"❓ Bilinmeyen komut: <code>{cmd}</code>\n\n" + self._help_text()
        except Exception as exc:
            return f"❌ İşlem hatası: <code>{exc}</code>"

    def _help_text(self) -> str:
        return "\n".join(
            [
                "🤖 <b>BIST Quant v3.5 Komut Merkezi (649 BIST)</b>",
                "",
                "• <code>/tum</code> — Tüm 649 BIST canlı tarama özeti (AL &amp; ⚡ Tepki AL)",
                "• <code>/rejim</code> — XU100 piyasa rejimi ve piyasa genişliği",
                "• <code>/tara [bist30|bist100]</code> — Çoklu strateji teknik tarama",
                "• <code>/analiz THYAO [1d|4h]</code> — Teknik, Ichimoku, Temel &amp; ATR risk planı",
                "• <code>/backtest ASELS</code> — 2 yıllık gerçekçi backtest özeti",
                "• <code>/portfoy</code> — Sanal portföy varlık &amp; açık pozisyonlar",
                "",
                "<i>⚠️ Yatırım tavsiyesi değildir; teknik analiz ve istatistik amaçlıdır.</i>",
            ]
        )

    def _cmd_screener_all(self) -> str:
        rt = self.settings_store.load()
        eq = self.portfolio.get_summary()["total_equity"]
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        data = self.screener.screen_all(
            equity_try=eq,
            risk_per_trade_pct=rt.risk_per_trade_pct,
            demo=is_demo,
        )
        fb = data["full_breadth"]
        c = data["counts"]
        reg = data["regime"]
        buys = [x for x in data["items"] if x["signal"] in ("STRONG_BUY", "BUY")][:6]
        mrs = sorted(
            [x for x in data["items"] if x["mean_reversion"]["triggered"]],
            key=lambda x: x["mean_reversion"]["score"],
            reverse=True,
        )[:6]
        lines = [
            f"🌐 <b>TÜM BIST CANLI TARAMA ({data['total_count']} Enstrüman)</b>",
            f"🏛️ XU100: <b>{reg['xu100_close']:,.2f}</b> ({reg['xu100_change_pct']:+.2f}%) · Kur: ₺{data['usdtry_rate']:.2f}",
            f"📊 Genişlik: <b>+{fb['advancing']}</b> Yükselen / <b>-{fb['declining']}</b> Düşen | EMA50+: %{fb['pct_above_ema50']} | Ort. RSI: {fb['avg_rsi']}",
            f"📌 Sinyaller: AL <b>{c['STRONG_BUY'] + c['BUY']}</b> · ⚡ Tepki <b>{c['MEAN_REVERSION']}</b> · İzle {c['HOLD']} · SAT {c['SELL'] + c['STRONG_SELL']}",
            "",
        ]
        if buys:
            lines.append("🟢 <b>Öne Çıkan AL Sinyalleri:</b>")
            for x in buys:
                lines.append(
                    f"• <b>{x['symbol']}</b> [{x['signal_tr']}] Skor {x['composite_score']:+.1f} | ₺{x['price']:.2f} ({x['change_pct']:+.1f}%) · {x['submarket_tr']}"
                )
        if mrs:
            lines.append("")
            lines.append("⚡ <b>En Güçlü Tepki AL (Aşırı Satım):</b>")
            for x in mrs:
                mr = x["mean_reversion"]
                lines.append(
                    f"• <b>{x['symbol']}</b> Tepki {mr['score']} | RSI {x['rsi']} | ₺{x['price']:.2f} → Hedef ₺{mr['target_mean_price']:.2f}"
                )
        lines.append("")
        lines.append("<i>Detay için: /analiz SEMBOL</i>")
        return "\n".join(lines)

    def _cmd_regime(self) -> str:
        rt = self.settings_store.load()
        regime, breadth, _ = scan_universe_full(
            self.provider, universe_name="bist30", timeframe="1d", settings=rt
        )
        return "\n".join(
            [
                f"🏛️ <b>XU100 Piyasa Rejimi: {regime.label_tr}</b>",
                f"• XU100: <b>{regime.xu100_close:,.2f}</b> ({regime.xu100_change_pct:+.2f}%) | Skor: {regime.score:+.0f}",
                f"• Risk Çarpanı: <b>{regime.risk_multiplier}x</b> | Min. AL Eşiği: ≥ {regime.min_buy_score:.0f}",
                f"• EMA50: {regime.ema50:,.0f} | EMA200: {regime.ema200:,.0f} | RSI: {regime.rsi}",
                "",
                f"📈 <b>BIST 30 Piyasa Genişliği: {breadth.breadth_label_tr}</b>",
                f"• Yükselen / Düşen: {breadth.advancing} / {breadth.declining} (%{breadth.advancing_pct:.0f})",
                f"• EMA21 Üzeri: %{breadth.pct_above_ema21:.0f} | EMA50 Üzeri: %{breadth.pct_above_ema50:.0f}",
                f"• SuperTrend Pozitif: %{breadth.pct_supertrend_bull:.0f} | Ort. RSI: {breadth.avg_rsi:.1f}",
            ]
        )

    def _cmd_scan(self, universe: str) -> str:
        rt = self.settings_store.load()
        eq = self.portfolio.get_summary()["total_equity"]
        regime, breadth, reports = scan_universe_full(
            self.provider, universe_name=universe, timeframe="1d", equity_try=eq, settings=rt
        )
        top_lines = [
            f"🔎 <b>{universe.upper()} Tarama Özeti</b> ({len(reports)} hisse)",
            f"🏛️ Rejim: <b>{regime.label_tr}</b> | Genişlik: {breadth.breadth_label_tr}",
            "",
            "<b>En Yüksek Skorlu 5 Hisse:</b>",
        ]
        for r in reports[:5]:
            top_lines.append(
                f"• <b>{r.symbol}</b> [{r.signal_tr}] Skor <b>{r.composite_score:+.1f}</b> | "
                f"₺{r.price:.2f} ({r.change_pct:+.2f}%) | SL ₺{r.trade_plan.stop_loss:.2f}"
            )
        top_lines.append("")
        top_lines.append("<b>En Zayıf 3 Hisse:</b>")
        for r in reports[-3:]:
            top_lines.append(
                f"• <b>{r.symbol}</b> [{r.signal_tr}] Skor <b>{r.composite_score:+.1f}</b> | ₺{r.price:.2f}"
            )
        return "\n".join(top_lines)

    def _cmd_analyze(self, symbol: str, timeframe: str = "1d") -> str:
        clean = normalize_symbol(symbol)
        rt = self.settings_store.load()
        res = self.provider.get_ohlcv(clean, timeframe=timeframe)
        if res.df.empty:
            return f"❌ {clean} için veri bulunamadı."
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        df_an, src_an = (
            (res.df, res.source)
            if is_demo
            else self.screener.patch_df_with_live_bar(clean, res.df, res.source, timeframe=timeframe)
        )
        bench = self.provider.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        fund = self.fund_provider.get_fundamentals(clean)
        rep = score_symbol(
            symbol=clean,
            df=df_an,
            source=src_an,
            timeframe=timeframe,
            benchmark_df=bench.df if timeframe == "1d" else None,
            regime=regime,
            equity_try=self.portfolio.get_summary()["total_equity"],
            settings=rt,
            fundamental_profile=fund,
        )
        msg = TelegramNotifier.format_signal_message(rep, regime=regime)
        if fund.source != "unavailable":
            pe_txt = f"{fund.pe_ratio:.1f}" if fund.pe_ratio is not None else "—"
            pb_txt = f"{fund.pb_ratio:.2f}" if fund.pb_ratio is not None else "—"
            msg += f"\n\n📑 <b>Temel Profil:</b> Not {fund.grade} ({fund.quality_score:.0f}/100) | F/K: {pe_txt} | PD/DD: {pb_txt}"
        return msg

    def _cmd_backtest(self, symbol: str) -> str:
        clean = normalize_symbol(symbol)
        res = self.provider.get_ohlcv(clean, timeframe="1d", period="2y")
        bench = self.provider.get_benchmark(timeframe="1d", period="2y")
        bt = run_backtest(clean, res.df, benchmark_df=bench.df, initial_capital=250_000.0)
        return "\n".join(
            [
                f"🧪 <b>{bt.symbol} 2 Yıllık Backtest</b> ({bt.start_date} → {bt.end_date})",
                f"• Strateji Getirisi: <b>{bt.total_return_pct:+.2f}%</b> (₺{bt.final_equity:,.0f})",
                f"• Al &amp; Tut (B&amp;H): {bt.buy_and_hold_pct:+.2f}% | Max DD: {bt.max_drawdown_pct:.2f}%",
                f"• Sharpe: <b>{bt.sharpe_ratio:.2f}</b> | Profit Factor: <b>{bt.profit_factor:.2f}</b>",
                f"• İşlem: {bt.total_trades} | Kazanma Oranı: <b>%{bt.win_rate_pct:.1f}</b>",
            ]
        )

    def _cmd_portfolio(self) -> str:
        s = self.portfolio.get_summary()
        lines = [
            f"💼 <b>Sanal Portföy Özeti</b>",
            f"• Toplam Varlık: <b>₺{s['total_equity']:,.2f}</b> ({s['total_pnl_pct']:+.2f}%)",
            f"• Nakit: ₺{s['cash']:,.2f} | Hisse Değeri: ₺{s['market_value']:,.2f}",
            f"• Açık Pozisyon: {s['open_position_count']}/{s['max_open_positions']}",
        ]
        if s["positions"]:
            lines.append("")
            for p in s["positions"]:
                lines.append(
                    f"• <b>{p['symbol']}</b> {p['shares']} lot @ ₺{p['avg_entry']:.2f} → ₺{p['last_price']:.2f} "
                    f"({p['unrealized_pnl_pct']:+.2f}%) | SL ₺{p['stop_loss']:.2f}"
                )
        return "\n".join(lines)

    def _cmd_buy(self, symbol: str, lot: int | None) -> str:
        clean = normalize_symbol(symbol)
        rt = self.settings_store.load()
        res = self.provider.get_ohlcv(clean, timeframe="1d")
        bench = self.provider.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        rep = score_symbol(
            symbol=clean,
            df=res.df,
            benchmark_df=bench.df,
            regime=regime,
            equity_try=self.portfolio.get_summary()["total_equity"],
            settings=rt,
        )
        tp = rep.trade_plan
        shares = lot if lot is not None else max(1, tp.suggested_shares)
        self.portfolio.buy(
            symbol=clean,
            shares=shares,
            price=rep.price,
            stop_loss=tp.stop_loss,
            tp1=tp.take_profit_1,
            tp2=tp.take_profit_2,
            note="TELEGRAM_CMD_BUY",
        )
        return (
            f"✅ <b>{clean} Alım Gerçekleşti (Sanal Portföy)</b>\n"
            f"• Adet: {shares:,} lot @ ₺{rep.price:.2f}\n"
            f"• Stop-Loss: ₺{tp.stop_loss:.2f} | TP1: ₺{tp.take_profit_1:.2f} | TP2: ₺{tp.take_profit_2:.2f}"
        )

    def _cmd_sell(self, symbol: str, lot: int | None) -> str:
        clean = normalize_symbol(symbol)
        res = self.provider.get_ohlcv(clean, timeframe="1d")
        px = round(float(res.df["Close"].iloc[-1]), 2)
        self.portfolio.sell(clean, price=px, shares=lot, reason="TELEGRAM_CMD_SELL")
        return f"🔴 <b>{clean} Satış Tamamlandı</b> ({lot or 'Tümü'} lot @ ₺{px:.2f})"

    def _cmd_refresh_portfolio(self) -> str:
        out = self.portfolio.refresh_and_check_stops(self.provider, auto_execute=True)
        evs = "\n".join(out["events"]) if out["events"] else "Tetiklenen SL/TP yok."
        return f"🔄 Portföy güncellendi (Varlık: ₺{out['summary']['total_equity']:,.2f})\n{evs}"

    def process_webhook_update(
        self,
        update: dict[str, Any],
        send_reply: bool = True,
    ) -> dict[str, Any]:
        """Handle a single incoming Telegram Webhook JSON update securely."""
        msg = update.get("message") or update.get("edited_message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", "")).strip()
        text = str(msg.get("text") or "").strip()
        if not chat_id or not text:
            return {"handled": False, "reason": "no_text_message"}

        if not self.public_mode and self.allowed_chat_id and not self._is_admin(chat_id):
            return {"handled": False, "reason": "unauthorized_chat", "chat_id": chat_id}

        cmd_head = text.split()[0].lower().split("@")[0]
        reply = self.handle_command(text, sender_chat_id=chat_id)
        sent = False
        error: str | None = None
        if send_reply and self.bot_token:
            api_base = f"https://api.telegram.org/bot{self.bot_token}"
            is_private = not chat_id.startswith("-")
            body: dict[str, Any] = {
                "chat_id": chat_id,
                "text": reply,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            if self.public_base_url.startswith("https://") and cmd_head in ("/start", "/yardim", "/help"):
                btn = (
                    {"text": "📊 649 BIST Terminalini Aç", "web_app": {"url": self.public_base_url}}
                    if is_private
                    else {"text": "📊 649 BIST Terminalini Aç", "url": self.public_base_url}
                )
                body["reply_markup"] = {"inline_keyboard": [[btn]]}
                if is_private and chat_id.isdigit():
                    try:
                        httpx.post(
                            f"{api_base}/setChatMenuButton",
                            json={
                                "chat_id": int(chat_id),
                                "menu_button": {
                                    "type": "web_app",
                                    "text": "Terminal",
                                    "web_app": {"url": self.public_base_url},
                                },
                            },
                            timeout=8.0,
                        )
                    except Exception:
                        pass
            try:
                resp = httpx.post(f"{api_base}/sendMessage", json=body, timeout=15.0)
                sent = bool(resp.status_code == 200 and resp.json().get("ok"))
                if not sent:
                    error = resp.text[:200]
            except Exception as exc:
                error = str(exc)

        return {
            "handled": True,
            "chat_id": chat_id,
            "command": text,
            "reply_html": reply,
            "sent": sent,
            "error": error,
        }

    def register_webhook(
        self,
        public_base_url: str,
        secret_token: str = "",
    ) -> dict[str, Any]:
        """Register FastAPI /api/webhooks/telegram URL and Turkish slash menu with Telegram Bot API."""
        if not self.bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN tanımlı değil.")
        base_url = public_base_url.strip().rstrip("/")
        if not base_url.startswith("https://"):
            raise ValueError("Telegram Webhook URL'si 'https://' ile başlamalıdır.")

        webhook_url = f"{base_url}/api/webhooks/telegram"
        api_base = f"https://api.telegram.org/bot{self.bot_token}"
        payload: dict[str, Any] = {"url": webhook_url, "drop_pending_updates": False}
        clean_secret = "".join(ch for ch in (secret_token or "") if ch.isalnum() or ch in "_-")[:256]
        if clean_secret:
            payload["secret_token"] = clean_secret

        r = httpx.post(f"{api_base}/setWebhook", json=payload, timeout=15.0)
        wh_json = r.json()

        cmds = [
            {"command": "tum", "description": "Tüm 649 BIST canlı tarama özeti (AL & Tepki AL)"},
            {"command": "rejim", "description": "XU100 piyasa rejimi ve piyasa genişliği"},
            {"command": "tara", "description": "BIST 30 / BIST 100 teknik tarama"},
            {"command": "analiz", "description": "Tek hisse analiz (ör: /analiz THYAO)"},
            {"command": "backtest", "description": "2 yıllık backtest özeti (ör: /backtest TUPRS)"},
            {"command": "portfoy", "description": "Sanal portföy varlık ve açık pozisyonlar"},
            {"command": "al", "description": "Sanal portföye alım (ör: /al THYAO 50)"},
            {"command": "sat", "description": "Sanal portföyden satış (ör: /sat THYAO)"},
            {"command": "guncelle", "description": "Fiyatları yenile ve SL/TP kontrol et"},
            {"command": "yardim", "description": "Tüm komutların listesi"},
        ]
        httpx.post(f"{api_base}/setMyCommands", json={"commands": cmds}, timeout=10.0)
        if self.allowed_chat_id and self.allowed_chat_id.lstrip("-").isdigit():
            try:
                httpx.post(
                    f"{api_base}/setChatMenuButton",
                    json={
                        "chat_id": int(self.allowed_chat_id),
                        "menu_button": {
                            "type": "web_app",
                            "text": "Terminal",
                            "web_app": {"url": base_url},
                        },
                    },
                    timeout=10.0,
                )
            except Exception:
                pass
        return {"ok": bool(wh_json.get("ok")), "webhook_url": webhook_url, "telegram_response": wh_json}

    def run_polling(self, poll_timeout: int = 25) -> None:
        """Start long-polling Telegram Bot API loop."""
        if not self.bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN tanımlı değil (.env dosyasına ekleyin).")
        base = f"https://api.telegram.org/bot{self.bot_token}"
        offset = 0
        print("[BIST-BOT] İnteraktif Telegram Komut Botu dinlemeye başladı...")
        while True:
            try:
                resp = httpx.get(
                    f"{base}/getUpdates",
                    params={"offset": offset, "timeout": poll_timeout},
                    timeout=poll_timeout + 10,
                )
                data: dict[str, Any] = resp.json()
                for upd in data.get("result", []):
                    offset = upd["update_id"] + 1
                    self.process_webhook_update(upd, send_reply=True)
            except KeyboardInterrupt:
                print("\n[BIST-BOT] Telegram bot durduruldu.")
                break
            except Exception as exc:
                print(f"[BIST-BOT] Polling uyarısı: {exc}")
                time.sleep(3)
