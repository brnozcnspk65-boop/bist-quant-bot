"""Two-Way Interactive Telegram Command Bot for BIST Quant (v2.0).

Supports remote Turkish commands via Telegram long-polling (`getUpdates`):
  /yardim, /rejim, /tara [bist30|bist100], /analiz THYAO [1d|4h],
  /backtest ASELS, /portfoy, /al THYAO [lot], /sat THYAO [lot], /guncelle
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from bist_bot.ai_analyst import (
    filter_custom_screener,
    generate_ai_stock_brief,
    parse_turkish_screener_query,
)
from bist_bot.alerts_store import AlertsStore
from bist_bot.alpha_engine import AlphaEngine, build_digest_message, format_alpha_telegram_html
from bist_bot.backtest.engine import run_backtest
from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.base import MarketDataProvider
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.data.fundamentals import FundamentalProvider
from bist_bot.data.kap_news import KAPNewsMonitor
from bist_bot.notifications.telegram import TelegramNotifier
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.evolution import EvolutionEngine
from bist_bot.settings_store import SettingsStore
from bist_bot.signal_tracker import SignalTracker
from bist_bot.strategy.regime import evaluate_market_regime
from bist_bot.strategy.scoring import scan_universe_full, score_symbol
from bist_bot.universe import STOCK_MAP, normalize_symbol


class InteractiveTelegramBot:
    """Handles two-way Telegram bot commands, clickable inline menus & callback queries (v6.3)."""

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
        alerts_store: AlertsStore | None = None,
        signal_tracker: SignalTracker | None = None,
        alpha_engine: AlphaEngine | None = None,
        evolution_engine: EvolutionEngine | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.provider = provider
        self.portfolio = portfolio or PaperPortfolio(config=self.config)
        self.settings_store = settings_store or SettingsStore(config=self.config)
        self.alerts_store = alerts_store or AlertsStore(config=self.config)
        self.signal_tracker = signal_tracker or SignalTracker(config=self.config)
        self.evolution_engine = evolution_engine or EvolutionEngine(config=self.config)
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
        self.kap_monitor = KAPNewsMonitor(config=self.config)
        self.alpha_engine = alpha_engine or AlphaEngine(
            screener=self.screener,
            provider=self.provider,
            kap_monitor=self.kap_monitor,
            signal_tracker=self.signal_tracker,
        )

    def _is_admin(self, sender_chat_id: str | None) -> bool:
        if not self.allowed_chat_id or not sender_chat_id:
            return True
        allowed_set = {x.strip() for x in self.allowed_chat_id.split(",") if x.strip()}
        return str(sender_chat_id).strip() in allowed_set

    # ---------------- Clickable Inline Keyboard Builders (v6.3) ----------------

    def _main_menu_markup(self, is_private: bool = True) -> dict[str, Any]:
        rows: list[list[dict[str, Any]]] = [
            [
                {"text": "💎 AI Altın Fırsatlar", "callback_data": "alpha"},
                {"text": "🚀 Gap & MTF Radarı", "callback_data": "radar"},
            ],
            [
                {"text": "📊 649 BIST Tarama", "callback_data": "tum"},
            ],
            [
                {"text": "🔄 Sektör Rotasyonu", "callback_data": "rotasyon"},
                {"text": "💰 Temettü & Bilanço", "callback_data": "temettu"},
            ],
            [
                {"text": "🧭 Piyasa Rejimi", "callback_data": "rejim"},
                {"text": "🏆 Karne & Öğrenme", "callback_data": "karne"},
            ],
            [
                {"text": "⭐ Favorilerim", "callback_data": "favori"},
                {"text": "🔔 Alarmlarım", "callback_data": "alarmlar"},
            ],
            [
                {"text": "💼 Portföyüm", "callback_data": "portfoy"},
                {"text": "🩺 Portföy Doktoru", "callback_data": "doktor"},
            ],
            [
                {"text": "🗞️ Sabah/Akşam Bülten", "callback_data": "abone"},
                {"text": "🧬 Otonom Evrim", "callback_data": "evrim"},
            ],
        ]
        if self.public_base_url.startswith("https://"):
            app_url = f"{self.public_base_url}/?v=7360"
            btn = (
                {"text": "📈 BIST Quant v7.36 Uygulamasını Aç", "web_app": {"url": app_url}}
                if is_private
                else {"text": "📈 BIST Quant v7.36 Uygulamasını Aç", "url": app_url}
            )
            rows.append([btn])
        return {"inline_keyboard": rows}

    def _evolution_markup(self) -> dict[str, Any]:
        return {
            "inline_keyboard": [
                [
                    {"text": "🧬 Stratejiyi Şimdi Evrimleştir", "callback_data": "evolve_now"},
                    {"text": "🤖 AI Sürüm Başlat", "callback_data": "evolve_code"},
                ],
                [
                    {"text": "🏆 Sinyal Karnesi", "callback_data": "karne"},
                    {"text": "🏠 Ana Menü", "callback_data": "menu"},
                ],
            ]
        }

    def _back_menu_markup(self) -> dict[str, Any]:
        return {
            "inline_keyboard": [
                [
                    {"text": "💎 Altın Fırsatlar", "callback_data": "alpha"},
                    {"text": "📊 649 Tarama", "callback_data": "tum"},
                    {"text": "🏠 Ana Menü", "callback_data": "menu"},
                ]
            ]
        }

    def _stock_actions_markup(self, symbol: str, chat_id: str) -> dict[str, Any]:
        sym = normalize_symbol(symbol)
        is_fav = sym in self.alerts_store.get_watchlist(chat_id=chat_id)
        fav_lbl = "★ Favoride (Çıkar)" if is_fav else "☆ Favoriye Ekle"
        return {
            "inline_keyboard": [
                [
                    {"text": f"🤖 {sym} AI Yorum", "callback_data": f"ai:{sym}"},
                    {"text": f"🔍 {sym} Detay", "callback_data": f"analiz:{sym}"},
                    {"text": "📊 2Y Test", "callback_data": f"bt:{sym}"},
                ],
                [
                    {"text": fav_lbl, "callback_data": f"fav:{sym}"},
                    {"text": "🔔 AL Alarmı", "callback_data": f"albuy:{sym}"},
                    {"text": "🔔 +%5 Hedef", "callback_data": f"al5:{sym}"},
                ],
                [
                    {"text": "💎 Altın Fırsatlar", "callback_data": "alpha"},
                    {"text": "🏠 Ana Menü", "callback_data": "menu"},
                ],
            ]
        }

    def _alpha_picks_markup(self, picks: list[dict[str, Any]]) -> dict[str, Any]:
        rows: list[list[dict[str, Any]]] = []
        for p in picks[:5]:
            sym = str(p["symbol"]).upper()
            rows.append(
                [
                    {"text": f"🤖 {sym} AI", "callback_data": f"ai:{sym}"},
                    {"text": f"🔍 {sym} Analiz", "callback_data": f"analiz:{sym}"},
                    {"text": f"⭐ {sym}", "callback_data": f"fav:{sym}"},
                ]
            )
        rows.append(
            [
                {"text": "🔄 Yenile", "callback_data": "alpha_refresh"},
                {"text": "🗞️ Bülten Aç", "callback_data": "abone"},
                {"text": "🏠 Ana Menü", "callback_data": "menu"},
            ]
        )
        return {"inline_keyboard": rows}

    def _subscription_markup(self, sub: dict[str, Any]) -> dict[str, Any]:
        m_txt = "✅ AÇIK" if sub.get("morning_enabled") else "⚪ KAPALI"
        e_txt = "✅ AÇIK" if sub.get("evening_enabled") else "⚪ KAPALI"
        return {
            "inline_keyboard": [
                [{"text": f"☀️ 09:45 Sabah AI Bülteni: {m_txt}", "callback_data": "sub:morning"}],
                [{"text": f"🌆 18:15 Kapanış Özeti: {e_txt}", "callback_data": "sub:evening"}],
                [{"text": "🛡️ VIOP Hedge Önerisi", "callback_data": "viop_hedge"}],
                [
                    {"text": "⚡ Bülteni Şimdi Önizle", "callback_data": "sub:preview"},
                    {"text": "🏠 Ana Menü", "callback_data": "menu"},
                ],
            ]
        }

    # ---------------- Rich Command & Callback Routers ----------------

    def _scorecard_with_calibration(self) -> str:
        base_html = self._cmd_scorecard()
        badge_line = ""
        try:
            sc = self.signal_tracker.get_scorecard(limit=10)
            sm = sc.get("summary") or {}
            cal_sm = (sc.get("calibration") or {}).get("summary") or {}
            active_lbl = "🟢 Aktif" if cal_sm.get("calibration_active") else "⚪ Isınma"
            closed_cnt = int(sm.get("closed_count", cal_sm.get("closed_signals", 0)) or 0)
            closed_wr = float(sm.get("closed_win_rate_pct", 0.0) or 0.0)
            exp_pct = float(sm.get("expectancy_pct", 0.0) or 0.0)
            pf_val = float(sm.get("profit_factor", 0.0) or 0.0)
            badge_line = (
                f"\n🎯 <b>Kalibrasyon Rozeti:</b> {active_lbl} ({closed_cnt} kapalı) · "
                f"Kapalı WR %{closed_wr:.1f} · Beklenti {exp_pct:+.2f}% · Kâr Faktörü {pf_val:.2f}x"
            )
        except Exception:
            badge_line = ""
        try:
            matrix_html = self.signal_tracker.format_calibration_matrix_html()
            if matrix_html:
                return f"{base_html}{badge_line}\n\n{matrix_html}"
        except Exception:
            pass
        return f"{base_html}{badge_line}"

    def handle_command(self, text: str, sender_chat_id: str | None = None) -> str:
        """Backward-compatible text-only command handler."""
        reply, _ = self.handle_command_rich(text, sender_chat_id=sender_chat_id)
        return reply

    def handle_command_rich(
        self,
        text: str,
        sender_chat_id: str | None = None,
        is_private: bool = True,
    ) -> tuple[str, dict[str, Any] | None]:
        """Parse and execute a Turkish slash command or natural-language query, returning (html, inline_markup)."""
        raw = (text or "").strip()
        user_chat = str(sender_chat_id or self.allowed_chat_id or "default").strip() or "default"
        if not raw:
            return self._help_text(), self._main_menu_markup(is_private=is_private)

        parts = raw.split()
        cmd = parts[0].lower().split("@")[0]
        args = parts[1:]

        if self.public_mode and cmd in self.ADMIN_ONLY_COMMANDS and not self._is_admin(sender_chat_id):
            return (
                (
                    "🔒 Bu komut (<code>/al</code>, <code>/sat</code>, <code>/guncelle</code>) "
                    "yalnızca bot yöneticisine açıktır.\n\n"
                    "👇 Aşağıdaki butonlardan tüm analiz, AI fırsatlar, favori ve alarm özelliklerini kullanabilirsin:"
                ),
                self._main_menu_markup(is_private=is_private),
            )

        try:
            # Support natural-language Turkish questions or direct stock ticker without a slash!
            if not raw.startswith("/"):
                clean_one = normalize_symbol(parts[0])
                if len(parts) == 1 and clean_one in STOCK_MAP:
                    return self._cmd_ai_brief(clean_one), self._stock_actions_markup(clean_one, user_chat)
                return self._cmd_natural_query(raw), self._back_menu_markup()

            if cmd in ("/start", "/yardim", "/help", "/menu"):
                return self._help_text(), self._main_menu_markup(is_private=is_private)
            if cmd in ("/firsatlar", "/alpha", "/altin"):
                return self._cmd_alpha_picks(force_refresh=False)
            if cmd in ("/radar", "/gap", "/gapradar"):
                return self._cmd_gap_radar()
            if cmd == "/karne":
                return self._scorecard_with_calibration(), self._back_menu_markup()
            if cmd == "/abone":
                return self._cmd_subscription_panel(user_chat)
            if cmd == "/rejim":
                return self._cmd_regime(), self._back_menu_markup()
            if cmd == "/macro" or cmd == "/makro":
                return self._cmd_regime(), self._back_menu_markup()
            if cmd == "/tum":
                return self._cmd_screener_all(), self._back_menu_markup()
            if cmd == "/tara":
                univ = args[0] if args else "bist30"
                return self._cmd_scan(univ), self._back_menu_markup()
            if cmd == "/analiz":
                if not args:
                    return "⚠️ Kullanım: <code>/analiz THYAO</code> veya direkt hisse kodunu yazın.", self._main_menu_markup(is_private=is_private)
                tf = args[1].lower() if len(args) > 1 and args[1].lower() in ("1d", "4h", "1wk") else "1d"
                clean = normalize_symbol(args[0])
                return self._cmd_analyze(clean, tf), self._stock_actions_markup(clean, user_chat)
            if cmd == "/ai":
                if not args:
                    return "⚠️ Kullanım: <code>/ai THYAO</code>", self._main_menu_markup(is_private=is_private)
                clean = normalize_symbol(args[0])
                return self._cmd_ai_brief(clean), self._stock_actions_markup(clean, user_chat)
            if cmd == "/sor":
                if not args:
                    return "⚠️ Örnek: <code>/sor BIST 100 F/K 12 altı RSI 45 altı yükselen</code>", self._back_menu_markup()
                return self._cmd_natural_query(" ".join(args)), self._back_menu_markup()
            if cmd == "/karne":
                return self._cmd_scorecard(), self._back_menu_markup()
            if cmd in ("/rotasyon", "/sektor"):
                return self._cmd_sector_rotation(), self._back_menu_markup()
            if cmd in ("/doktor", "/portfoy_analiz"):
                return self._cmd_portfolio_doctor(chat_id=user_chat), self._back_menu_markup()
            if cmd in ("/temettu", "/temettü"):
                return self._cmd_dividends_earnings(mode="dividends"), self._back_menu_markup()
            if cmd in ("/bilanco", "/bilanço"):
                return self._cmd_dividends_earnings(mode="earnings"), self._back_menu_markup()
            if cmd == "/evrim":
                return self._cmd_evolution_status(), self._evolution_markup()
            if cmd == "/fikir":
                if not args:
                    return (
                        "💡 <b>Otonom Geliştirme Fikri Kaydet</b>\n"
                        "Kullanım: <code>/fikir Favorilere not ekleme özelliği ekle</code>\n"
                        "<i>Kaydedilen fikirler haftalık otonom AI sürüm hattında değerlendirilir.</i>"
                    ), self._evolution_markup()
                idea_txt = " ".join(args)
                item = self.evolution_engine.add_idea(idea_txt, chat_id=user_chat, source="TELEGRAM")
                return (
                    f"💡 <b>Fikir #{item.get('id', '')} Otonom Kuyruğa Eklendi!</b>\n"
                    f"• <i>\"{idea_txt}\"</i>\n\n"
                    "👇 Hemen AI geliştiriciyi başlatmak için aşağıdaki <b>🤖 AI Sürüm Başlat</b> butonuna dokunabilirsin."
                ), self._evolution_markup()
            if cmd == "/backtest":
                if not args:
                    return "⚠️ Kullanım: <code>/backtest ASELS</code>", self._back_menu_markup()
                clean = normalize_symbol(args[0])
                return self._cmd_backtest(clean), self._stock_actions_markup(clean, user_chat)
            if cmd == "/portfoy":
                return self._cmd_portfolio(chat_id=user_chat), self._back_menu_markup()
            if cmd == "/favori":
                txt = self._cmd_watchlist(args, user_chat)
                mk = self._stock_actions_markup(args[0], user_chat) if args else self._back_menu_markup()
                return txt, mk
            if cmd == "/alarm":
                txt = self._cmd_create_alert(args, user_chat)
                mk = self._stock_actions_markup(args[0], user_chat) if args else self._back_menu_markup()
                return txt, mk
            if cmd == "/alarmlar":
                return self._cmd_list_alerts(user_chat), self._back_menu_markup()
            if cmd == "/alarmsil":
                if not args or not args[0].isdigit():
                    return "⚠️ Kullanım: <code>/alarmsil 3</code> (ID için /alarmlar yazın)", self._back_menu_markup()
                ok = self.alerts_store.delete_alert(int(args[0]), chat_id=user_chat)
                return (f"🗑️ Alarm #{args[0]} silindi." if ok else f"❌ #{args[0]} numaralı alarm bulunamadı."), self._back_menu_markup()
            if cmd == "/al":
                if not args:
                    return "⚠️ Kullanım: <code>/al THYAO</code> veya <code>/al THYAO 50</code>", self._back_menu_markup()
                lot = int(args[1]) if len(args) > 1 and args[1].isdigit() else None
                return self._cmd_buy(args[0], lot, chat_id=user_chat), self._back_menu_markup()
            if cmd == "/sat":
                if not args:
                    return "⚠️ Kullanım: <code>/sat THYAO</code> veya <code>/sat THYAO 25</code>", self._back_menu_markup()
                lot = int(args[1]) if len(args) > 1 and args[1].isdigit() else None
                return self._cmd_sell(args[0], lot, chat_id=user_chat), self._back_menu_markup()
            if cmd == "/guncelle":
                return self._cmd_refresh_portfolio(chat_id=user_chat), self._back_menu_markup()
            return f"❓ Bilinmeyen komut: <code>{cmd}</code>\n\n" + self._help_text(), self._main_menu_markup(is_private=is_private)
        except Exception as exc:
            return f"❌ İşlem hatası: <code>{exc}</code>", self._back_menu_markup()

    def handle_callback_query(
        self,
        callback_data: str,
        sender_chat_id: str | None = None,
        is_private: bool = True,
    ) -> tuple[str, dict[str, Any] | None, str, bool]:
        """Route clickable inline button presses. Returns (html, reply_markup, toast_text, edit_in_place)."""
        data = (callback_data or "").strip()
        user_chat = str(sender_chat_id or self.allowed_chat_id or "default").strip() or "default"

        if data == "menu":
            return self._help_text(), self._main_menu_markup(is_private=is_private), "🏠 Ana Menü", True
        if data in ("alpha", "alpha_refresh"):
            txt, mk = self._cmd_alpha_picks(force_refresh=(data == "alpha_refresh"))
            return txt, mk, "💎 AI Altın Fırsatlar hazır", False
        if data == "tum":
            return self._cmd_screener_all(), self._back_menu_markup(), "📊 649 BIST taranıyor", False
        if data == "rotasyon":
            return self._cmd_sector_rotation(), self._back_menu_markup(), "🔄 Sektör Rotasyonu", False
        if data == "temettu":
            return self._cmd_dividends_earnings(mode="both"), self._back_menu_markup(), "💰 Temettü & Bilanço", False
        if data == "doktor":
            return self._cmd_portfolio_doctor(chat_id=user_chat), self._back_menu_markup(), "🩺 Portföy Doktoru", False
        if data == "evrim":
            return self._cmd_evolution_status(), self._evolution_markup(), "🧬 Otonom Evrim", False
        if data == "evolve_now":
            res = self.evolution_engine.run_strategy_tournament(
                provider=self.provider,
                settings_store=self.settings_store,
                period="1y",
                apply_winner=self._is_admin(sender_chat_id),
            )
            return f"🧬 <b>Strateji Evrimi Tamamlandı</b>\n\n{res['summary_tr']}", self._evolution_markup(), "🧬 Evrim tamamlandı", False
        if data == "evolve_code":
            if self.public_mode and not self._is_admin(sender_chat_id):
                return "🔒 AI kod geliştirme hattını yalnızca bot yöneticisi başlatabilir.", self._back_menu_markup(), "🔒 Yalnızca yönetici", False
            pending = self.evolution_engine.list_ideas(status="PENDING", limit=1)
            idea_txt = str(pending[0]["idea_text"]) if pending else ""
            res = self.evolution_engine.trigger_github_self_evolve(idea_text=idea_txt, auto_merge=True)
            return f"👑 <b>Tam Otonom AI Geliştirici</b>\n{res['message_tr']}", self._evolution_markup(), "👑 Otonom sürüm başlatıldı", False
        if data == "rejim":
            return self._cmd_regime(), self._back_menu_markup(), "🧭 Piyasa Rejimi", False
        if data == "karne":
            return self._scorecard_with_calibration(), self._back_menu_markup(), "🏆 Sinyal Karnesi", False
        if data == "favori":
            return self._cmd_watchlist([], user_chat), self._back_menu_markup(), "⭐ Favori Listen", False
        if data == "alarmlar":
            return self._cmd_list_alerts(user_chat), self._back_menu_markup(), "🔔 Alarmların", False
        if data == "portfoy":
            return self._cmd_portfolio(chat_id=user_chat), self._back_menu_markup(), "💼 Sanal Portföyün", False
        if data == "abone":
            txt, mk = self._cmd_subscription_panel(user_chat)
            return txt, mk, "🗞️ Bülten Ayarları", False
        if data in ("sub:morning", "sub:evening"):
            slot = "morning" if data.endswith("morning") else "evening"
            sub = self.alerts_store.toggle_subscription(slot, chat_id=user_chat)
            txt, mk = self._cmd_subscription_panel(user_chat, sub_override=sub)
            state_lbl = "AÇILDI ✅" if sub[f"{slot}_enabled"] else "KAPATILDI ⚪"
            return txt, mk, f"Bülten {state_lbl}", True
        if data == "sub:preview":
            is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
            rt = self.settings_store.load()
            pf = self.portfolio.get_summary(chat_id=user_chat)
            alpha_res = self.alpha_engine.generate_picks(
                equity_try=pf["total_equity"],
                risk_per_trade_pct=rt.risk_per_trade_pct,
                demo=is_demo,
                override_provider=self.provider,
            )
            if "calibration" not in alpha_res:
                try:
                    alpha_res = {**alpha_res, "calibration": self.signal_tracker.get_performance_calibration_multipliers()}
                except Exception:
                    pass
            msg = build_digest_message(
                slot="morning",
                alpha_data=alpha_res,
                watchlist_syms=self.alerts_store.get_watchlist(chat_id=user_chat),
                portfolio_summary=pf,
                scorecard_summary=self.signal_tracker.get_scorecard(limit=10)["summary"],
            )
            return msg, self._alpha_picks_markup(alpha_res.get("picks") or []), "☀️ Bülten önizlemesi hazır", False

        if ":" in data:
            action, arg = data.split(":", 1)
            if action == "merge_pr":
                if self.public_mode and not self._is_admin(sender_chat_id):
                    return "🔒 Sürüm onaylama yalnızca bot yöneticisine açıktır.", self._back_menu_markup(), "🔒 Yalnızca yönetici", False
                pr_parts = arg.split(":", 1)
                pr_num = int(pr_parts[0]) if pr_parts[0].isdigit() else 0
                ver_tag = pr_parts[1] if len(pr_parts) > 1 else ""
                res = self.evolution_engine.merge_pr_and_release(pr_num, version_tag=ver_tag)
                return f"🚀 <b>Otonom Sürüm Onayı</b>\n{res['message_tr']}", self._back_menu_markup(), "✅ Sürüm onaylandı", False
            if action == "close_pr":
                if self.public_mode and not self._is_admin(sender_chat_id):
                    return "🔒 PR kapatma yalnızca bot yöneticisine açıktır.", self._back_menu_markup(), "🔒 Yalnızca yönetici", False
                pr_num = int(arg) if arg.isdigit() else 0
                res = self.evolution_engine.close_pr(pr_num)
                return f"🗑️ <b>Sürüm Adayı Reddedildi</b>\n{res['message_tr']}", self._back_menu_markup(), "❌ Reddedildi", False
            sym = normalize_symbol(arg)
            if action == "ai":
                return self._cmd_ai_brief(sym), self._stock_actions_markup(sym, user_chat), f"🤖 {sym} AI Özeti", False
            if action == "analiz":
                return self._cmd_analyze(sym, "1d"), self._stock_actions_markup(sym, user_chat), f"🔍 {sym} Analiz", False
            if action == "bt":
                return self._cmd_backtest(sym), self._stock_actions_markup(sym, user_chat), f"📊 {sym} 2Y Backtest", False
            if action == "fav":
                txt = self._cmd_watchlist([sym], user_chat)
                return txt, self._stock_actions_markup(sym, user_chat), f"⭐ {sym} güncellendi", False
            if action == "albuy":
                txt = self._cmd_create_alert([sym, "al"], user_chat)
                return txt, self._stock_actions_markup(sym, user_chat), f"🔔 {sym} AL alarmı kuruldu", False
            if action == "al5":
                res = self.provider.get_ohlcv(sym, timeframe="1d")
                px = float(res.df["Close"].iloc[-1]) if not res.df.empty else 100.0
                tgt = round(px * 1.05, 2)
                txt = self._cmd_create_alert([sym, str(tgt), "+%5 Hızlı Hedef"], user_chat)
                return txt, self._stock_actions_markup(sym, user_chat), f"🔔 {sym} ₺{tgt} alarmı kuruldu", False
            if data == "radar":
                txt, markup = self._cmd_gap_radar()
                return txt, markup, "🚀 Gap & MTF Radarı", False

        return self._help_text(), self._main_menu_markup(is_private=is_private), "🏠 Ana Menü", False

    def _cmd_gap_radar(self) -> tuple[str, dict[str, Any]]:
        from bist_bot.strategy.gap_mtf_radar import scan_gap_mtf_radar
        rt = self.settings_store.load()
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        scr_data = self.screener.screen_all(
            equity_try=self.portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            demo=is_demo,
        )
        items = scr_data.get("items") or []
        candidates = scan_gap_mtf_radar(items, min_gap_pct=0.4, limit=10)
        if not candidates:
            return "🚀 <b>Gap &amp; MTF Radarı</b>\n\nAktif gap veya kırılım kriterine uyan aday bulunamadı.", self._back_menu_markup()
        lines = ["🚀 <b>BIST Quant — Canlı Gap &amp; MTF Trend Radarı</b>", ""]
        for c in candidates[:7]:
            sym = c["symbol"]
            px = c["price"]
            chg = c["change_pct"]
            gap = c["gap_pct"]
            rvol = c["rvol"]
            conf = c["mtf_confluence_score"]
            state_tr = "🟢 Boğa Uyumu" if conf >= 65 else ("🔴 Ayı Baskısı" if conf <= 35 else "🟡 Nötr")
            lines.append(
                f"• <b>{sym}</b>: ₺{px:.2f} (%{chg:+.2f}) | Gap: <b>%{gap:+.2f}</b> | RVOL: <b>{rvol:.1f}x</b>\n"
                f"  <i>{c['gap_type_tr']} · MTF Skor: {conf:.0f}/100 ({state_tr})</i>"
            )
        lines.append("")
        lines.append("💡 <i>Kırılım boşlukları ve MTF boğa uyumu momentumu teyit eder.</i>")
        return "\n".join(lines), self._back_menu_markup()

    def _cmd_alpha_picks(self, force_refresh: bool = False) -> tuple[str, dict[str, Any]]:
        rt = self.settings_store.load()
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        alpha_res = self.alpha_engine.generate_picks(
            equity_try=self.portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            top_n=5,
            force_refresh=force_refresh,
            demo=is_demo,
            override_provider=self.provider,
        )
        return format_alpha_telegram_html(alpha_res), self._alpha_picks_markup(alpha_res.get("picks") or [])

    def _cmd_subscription_panel(
        self,
        chat_id: str,
        sub_override: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        sub = sub_override or self.alerts_store.get_subscription(chat_id=chat_id)
        m_st = "✅ AÇIK" if sub.get("morning_enabled") else "⚪ KAPALI"
        e_st = "✅ AÇIK" if sub.get("evening_enabled") else "⚪ KAPALI"
        txt = "\n".join(
            [
                "🗞️ <b>Otomatik AI Alpha Bülten Aboneliği</b>",
                "",
                f"• ☀️ <b>09:45 Sabah Açılış Bülteni:</b> {m_st}",
                "  <i>(Günün 5 AI Altın Fırsatı, ML olasılık &amp; EV%, XU100 rejimi, favorilerin)</i>",
                f"• 🌆 <b>18:15 Gün Sonu Kapanış Özeti:</b> {e_st}",
                "  <i>(Kapanış bilançosu, portföy P&amp;L, Sinyal Karnesi güncellemesi)</i>",
                "",
                "👇 Aşağıdaki butonlara dokunarak anında açıp kapatabilirsin:",
            ]
        )
        return txt, self._subscription_markup(sub)

    def _help_text(self) -> str:
        return "\n".join(
            [
                "🤖 <b>BIST Quant v7.36 — AI Alpha &amp; Otonom Evrim Merkezi</b>",
                "",
                "👇 <b>Aşağıdaki butonlardan tek dokunuşla seçim yapabilirsin!</b>",
                "",
                "• <b>💎 AI Altın Fırsatlar</b> — 3'lü ML + Adaptif Öğrenme + EV% onaylı en iyi 5 kurulum",
                "• <b>🔄 Sektör Rotasyonu</b> — Akıllı para akışı &amp; lider sektör radarı (<code>/rotasyon</code>)",
                "• <b>💰 Temettü &amp; Bilanço</b> — Temettü şampiyonları &amp; yaklaşan bilançolar (<code>/temettu</code>, <code>/bilanco</code>)",
                "• <b>🩺 Portföy Doktoru</b> — İzleyen stop, yoğunlaşma ve risk röntgeni (<code>/doktor</code>)",
                "• <b>🧬 Otonom Evrim</b> — Strateji genomu turnuvası, fikir kuyruğu &amp; AI sürüm hattı (<code>/evrim</code>, <code>/fikir</code>)",
                "",
                "<i>💡 İpucu: Mesaj olarak direkt hisse kodu (ör. <code>THYAO</code>) veya Türkçe soru (ör. <code>temettü %4 üstü güvenli</code>) yazabilirsin.</i>",
            ]
        )

    def _cmd_evolution_status(self) -> str:
        st = self.evolution_engine.get_status()
        ch = st.get("active_champion") or {}
        gh = st.get("github_bridge") or {}
        ideas = st.get("pending_ideas") or []
        gh_txt = (
            f"✅ Bağlı (<code>{gh.get('repo')}</code>)"
            if gh.get("configured")
            else "⚙️ Pasif (Render'da <code>GITHUB_PAT</code> &amp; <code>GITHUB_REPO</code> eklenince aktif)"
        )
        lines = [
            f"🧬 <b>BIST QUANT OTONOM EVRİM MERKEZİ</b>",
            f"• <b>Aktif Strateji Genomu:</b> <code>v{ch.get('genome_version', '6.3.0')}</code>",
            f"• <b>Parametreler:</b> ATR Stop <code>{float(ch.get('atr_stop_multiplier', 2.0)):.2f}x</code> | "
            f"AL Eşiği <code>{float(ch.get('buy_threshold', 42.0)):.0f}p</code> | "
            f"İzleyen Stop <code>%{float(ch.get('trailing_stop_pct', 4.0)):.1f}</code>",
            f"• <b>Turnuva Skoru:</b> Fitness <b>{float(ch.get('fitness_score', 0.0)):.1f}</b> | "
            f"Getiri <b>{float(ch.get('return_pct', 0.0)):+.1f}%</b> | "
            f"Sharpe <b>{float(ch.get('sharpe_ratio', 0.0)):.2f}</b>",
            f"• <b>Seviye 2 GitHub AI Hattı:</b> {gh_txt}",
            "• <b>Mod:</b> 👑 <b>Tam Otonom Patron</b> (Her Gün 01:00 Strateji + 02:30 AI Kod &amp; Onaysız Yayın)",
        ]
        if ideas:
            lines.append(f"\n💡 <b>Bekleyen Geliştirme Fikirleri ({len(ideas)}):</b>")
            for item in ideas[:5]:
                lines.append(f"• #{item.get('id', '')} — {item.get('idea_text', '')}")
        else:
            lines.append("\n💡 <b>Fikir Kuyruğu Boş</b> — Yeni özellik önermek için: <code>/fikir Fikrinizi yazın</code>")
        lines.append("\n<i>👇 Strateji turnuvasını hemen çalıştırabilir veya AI kod geliştiriciyi başlatabilirsin:</i>")
        return "\n".join(lines)

    def _cmd_sector_rotation(self) -> str:
        rt = self.settings_store.load()
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        data = self.screener.screen_all(
            equity_try=self.portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            demo=is_demo,
        )
        secs = sorted(
            data.get("sectors") or [],
            key=lambda s: float(s.get("money_flow_score") or 0.0),
            reverse=True,
        )
        lines = [
            "🔄 <b>BIST SEKTÖR ROTASYONU &amp; AKILLI PARA AKIŞI</b>",
            "<i>1H momentum, XU100 rölatif güç ve hacim (RVOL) birleşimi:</i>",
            "",
            "🚀 <b>Para Girişi Liderleri:</b>",
        ]
        for s in secs[:6]:
            lines.append(
                f"• <b>{s['sector']}</b> — Akış <b>{s.get('money_flow_score', 50):.0f}/100</b> | {s.get('rotation_phase_tr', '')}\n"
                f"   1H: {s.get('avg_perf_1w_pct', 0):+.1f}% | RS(1A): {s.get('rs_vs_xu100_1m', 0):+.1f}% | RVOL {s.get('avg_rvol', 1):.2f}x | Lider: <b>{s.get('top_symbol', '')}</b>"
            )
        if len(secs) > 8:
            lines.append("")
            lines.append("🔻 <b>Para Çıkışı / Geride Kalanlar:</b>")
            for s in secs[-3:]:
                lines.append(
                    f"• <b>{s['sector']}</b> — Akış {s.get('money_flow_score', 50):.0f}/100 | 1H: {s.get('avg_perf_1w_pct', 0):+.1f}%"
                )
        return "\n".join(lines)

    def _cmd_portfolio_doctor(self, chat_id: str) -> str:
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        scr_items: list[dict[str, Any]] = []
        try:
            rt = self.settings_store.load()
            scr_items = self.screener.screen_all(
                equity_try=self.portfolio.get_summary(chat_id=chat_id)["total_equity"],
                risk_per_trade_pct=rt.risk_per_trade_pct,
                demo=is_demo,
            ).get("items") or []
        except Exception:
            scr_items = []
        d = self.portfolio.diagnose_portfolio(chat_id=chat_id, screener_items=scr_items)
        lines = [
            f"🩺 <b>AI PORTFÖY DOKTORU — Not {d['grade']} ({d['health_score']}/100)</b>",
            f"<i>{d['verdict_tr']}</i>",
            "",
            f"• 💵 Nakit / Hisse: <b>%{d['cash_pct']:.0f}</b> / <b>%{d['invested_pct']:.0f}</b> | Açık: {d['open_count']} hisse",
            f"• 🛡️ Korumalı Stop: <b>{d['trailing_protected_count']}</b> | ✅ TP1 Kâr Kilitli: <b>{d['tp1_secured_count']}</b>",
        ]
        if d.get("risks"):
            lines.append("\n<b>⚠️ Tespit Edilen Riskler:</b>")
            for r in d["risks"]:
                lines.append(f"• {r}")
        if d.get("strengths"):
            lines.append("\n<b>✅ Güçlü Yönler:</b>")
            for st in d["strengths"]:
                lines.append(f"• {st}")
        if d.get("recommendations"):
            lines.append("\n<b>💡 Önerilen Aksiyonlar:</b>")
            for rec in d["recommendations"]:
                lines.append(f"• {rec}")
        return "\n".join(lines)

    def _cmd_dividends_earnings(self, mode: str = "both") -> str:
        rt = self.settings_store.load()
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        data = self.screener.screen_all(
            equity_try=self.portfolio.get_summary()["total_equity"],
            risk_per_trade_pct=rt.risk_per_trade_pct,
            demo=is_demo,
        )
        safe = [x for x in data.get("items") or [] if x.get("submarket") not in ("WL", "PMTP", "BYF") and not x.get("safety_risk")]
        lines: list[str] = ["💰 <b>BIST TEMETTÜ &amp; BİLANÇO RADARI</b>", ""]
        if mode in ("dividends", "both"):
            divs = sorted(
                [x for x in safe if (x.get("dividend_yield_pct") or 0) >= 2.5],
                key=lambda x: float(x.get("dividend_yield_pct") or 0.0),
                reverse=True,
            )[:6]
            lines.append("🏦 <b>En Yüksek Temettü Verimi:</b>")
            if divs:
                for x in divs:
                    lines.append(
                        f"• <b>{x['symbol']}</b> — Verim <b>%{x['dividend_yield_pct']:.1f}</b> | ₺{x['price']:.2f} ({x['change_pct']:+.1f}%) | [{x['signal_tr']}]"
                    )
            else:
                lines.append("• Güncel temettü verisi bulunamadı.")
            lines.append("")
        if mode in ("earnings", "both"):
            earns = sorted(
                [x for x in safe if x.get("days_to_earnings") is not None and 0 <= int(x["days_to_earnings"]) <= 45],
                key=lambda x: int(x["days_to_earnings"]),
            )[:6]
            lines.append("📅 <b>Yaklaşan Bilanço Takvimi:</b>")
            if earns:
                for x in earns:
                    eps_s = f" | HBK {x['eps_growth_pct']:+.0f}%" if x.get("eps_growth_pct") is not None else ""
                    lines.append(
                        f"• <b>{x['symbol']}</b> — <b>{x['days_to_earnings']} gün</b> ({x['next_earnings_date']}) | ₺{x['price']:.2f}{eps_s}"
                    )
            else:
                lines.append("• Önümüzdeki 45 günde kayıtlı bilanço tarihi bulunamadı.")
        lines.append("\n<i>Detay ve KAP haber etkisi için hisse kodunu yaz (ör. THYAO).</i>")
        return "\n".join(lines)

    def _cmd_ai_brief(self, symbol: str) -> str:
        clean = normalize_symbol(symbol)
        rt = self.settings_store.load()
        res = self.provider.get_ohlcv(clean, timeframe="1d")
        if res.df.empty:
            return f"❌ {clean} için veri bulunamadı."
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        df_an, src_an = (
            (res.df, res.source)
            if is_demo
            else self.screener.patch_df_with_live_bar(clean, res.df, res.source, timeframe="1d")
        )
        bench = self.provider.get_benchmark(timeframe="1d")
        regime = evaluate_market_regime(bench.df)
        fund = self.fund_provider.get_fundamentals(clean)
        rep = score_symbol(
            symbol=clean,
            df=df_an,
            source=src_an,
            timeframe="1d",
            benchmark_df=bench.df,
            regime=regime,
            equity_try=self.portfolio.get_summary()["total_equity"],
            settings=rt,
            fundamental_profile=fund,
        )
        brief = generate_ai_stock_brief(rep.to_dict(), regime=regime.to_dict())
        lines = [
            f"🤖 <b>{brief['symbol']} — {brief['mode_label_tr']}</b> [{brief['signal_tr']}]",
            "",
            *brief["summary_bullets"],
            "",
            f"💡 <b>Sonuç:</b> {brief['verdict_tr']}",
            f"<i>{brief['risk_note_tr']}</i>",
        ]
        return "\n".join(lines)

    def _cmd_natural_query(self, query: str) -> str:
        rt = self.settings_store.load()
        eq = self.portfolio.get_summary()["total_equity"]
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        data = self.screener.screen_all(
            equity_try=eq,
            risk_per_trade_pct=rt.risk_per_trade_pct,
            demo=is_demo,
        )
        criteria = parse_turkish_screener_query(query)
        res = filter_custom_screener(data["items"], criteria, limit=8)
        items = res["items"]
        if not items:
            return (
                f"🔍 <b>\"{query}\"</b> için eşleşen hisse bulunamadı.\n"
                "Daha esnek kriterle deneyin, örn: <code>/sor BIST 100 F/K 15 altı yükselen</code>"
            )
        lines = [
            f"🎯 <b>Akıllı Tarama: \"{query}\"</b>",
            f"Toplam <b>{res['total_matched']}</b> eşleşme (İlk {len(items)}):",
            "",
        ]
        for x in items:
            pe_s = f" | F/K {x['pe_ratio']:.1f}" if x.get("pe_ratio") else ""
            lines.append(
                f"• <b>{x['symbol']}</b> [{x['signal_tr']}] ₺{x['price']:.2f} ({x['change_pct']:+.1f}%) "
                f"| Skor {x['composite_score']:+.0f} | RSI {x['rsi']:.0f}{pe_s}"
            )
        lines.append("\n<i>AI yorumu için: /ai SEMBOL</i>")
        return "\n".join(lines)

    def _cmd_scorecard(self) -> str:
        sc = self.signal_tracker.get_scorecard(limit=8)
        if sc["summary"]["total_signals"] == 0:
            try:
                rt = self.settings_store.load()
                is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
                data = self.screener.screen_all(
                    equity_try=self.portfolio.get_summary()["total_equity"],
                    risk_per_trade_pct=rt.risk_per_trade_pct,
                    demo=is_demo,
                )
                self.signal_tracker.sync_with_screener(data["items"])
                sc = self.signal_tracker.get_scorecard(limit=8)
            except Exception:
                pass
        s = sc["summary"]
        if s["total_signals"] == 0:
            return "🏆 <b>Sinyal Karnesi</b>\nHenüz kaydedilmiş canlı sinyal yok; tarama çalıştıkça otomatik dolacak."
        lines = [
            "🏆 <b>BIST Quant Canlı Sinyal Performans Karnesi</b>",
            f"• Toplam Takip: <b>{s['total_signals']}</b> (Açık: {s['open_count']} | TP1: {s['tp1_hit_count']} | TP2: {s['tp2_hit_count']} | Stop: {s['stop_hit_count']})",
            f"• Başarı Oranı: <b>%{s['win_rate_pct']:.1f}</b> | Ort. Getiri: <b>{s['avg_return_pct']:+.2f}%</b>",
        ]
        if s.get("best_symbol"):
            lines.append(f"• En İyi Sinyal: <b>{s['best_symbol']}</b> ({s['best_return_pct']:+.2f}% zirve)")
        if sc.get("learning_summary_tr"):
            lines.append(f"• {sc['learning_summary_tr']}")
        lines.append("")
        for it in sc["items"][:6]:
            lines.append(
                f"• <b>{it['symbol']}</b> [{it['status_tr']}] Giriş ₺{it['entry_price']:.2f} → ₺{it['last_price']:.2f} ({it['current_return_pct']:+.2f}%)"
            )
        return "\n".join(lines)

    def _cmd_watchlist(self, args: list[str], chat_id: str) -> str:
        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        if args:
            sym = normalize_symbol(args[0])
            live_px: float | None = None
            try:
                if not is_demo:
                    bar = self.screener.get_live_bar(sym, force_refresh=False)
                    if bar and bar.get("close"):
                        live_px = float(bar["close"])
                if live_px is None:
                    res = self.provider.get_ohlcv(sym, timeframe="1d")
                    if not res.df.empty:
                        live_px = float(res.df["Close"].iloc[-1])
            except Exception:
                live_px = None
            added, syms = self.alerts_store.toggle_watchlist(sym, chat_id=chat_id, added_price=live_px)
            if added:
                px_txt = f" (Kayıt: <b>₺{live_px:.2f}</b>)" if live_px else ""
                return f"⭐ Takip listene eklendi: <b>{sym}</b>{px_txt}\nGüncel liste ({len(syms)}): {', '.join(syms)}"
            return f"✖️ Takip listenden çıkarıldı: <b>{sym}</b>\nGüncel liste ({len(syms)}): {', '.join(syms) or 'Boş'}"

        details = self.alerts_store.get_watchlist_details(chat_id=chat_id)
        if not details:
            return "⭐ Takip listen henüz boş.\nEklemek için: <code>/favori THYAO</code>"
        lines = [f"⭐ <b>Takip Listen ({len(details)} Hisse):</b>", ""]
        for d in details[:15]:
            sym = d["symbol"]
            ap = d.get("added_price")
            cur_px: float | None = None
            try:
                if not is_demo:
                    bar = self.screener.get_live_bar(sym, force_refresh=False)
                    if bar and bar.get("close"):
                        cur_px = float(bar["close"])
            except Exception:
                cur_px = None
            if ap and cur_px:
                diff = ((cur_px / ap) - 1.0) * 100.0
                lines.append(f"• <b>{sym}</b> — Kayıt: ₺{ap:.2f} → Şimdi: <b>₺{cur_px:.2f}</b> (<b>{diff:+.2f}%</b>)")
            elif ap:
                lines.append(f"• <b>{sym}</b> — Kayıt Fiyatı: <b>₺{ap:.2f}</b>")
            else:
                lines.append(f"• <b>{sym}</b>")
        lines.append("\n<i>Listendeki bir hisse AL sinyaline geçince veya KAP/VBTS haberi gelince otomatik bildirim alırsın.</i>")
        return "\n".join(lines)

    def _cmd_create_alert(self, args: list[str], chat_id: str) -> str:
        if len(args) < 2:
            return (
                "⚠️ Kullanım:\n"
                "• <code>/alarm THYAO 325</code> (Fiyat alarmı)\n"
                "• <code>/alarm THYAO al</code> (AL sinyali gelince)\n"
                "• <code>/alarm THYAO tepki</code> (⚡ Tepki AL gelince)"
            )
        sym = normalize_symbol(args[0])
        spec = args[1].strip().lower().replace(",", ".")
        note = " ".join(args[2:]) if len(args) > 2 else ""

        if spec in ("al", "buy", "sinyal"):
            al = self.alerts_store.create_alert(sym, "SIGNAL_BUY", None, note=note, chat_id=chat_id)
            return f"🔔 <b>Alarm #{al['id']} Kuruldu</b> — <b>{sym}</b>\nKoşul: AL / GÜÇLÜ AL sinyali gelince bildirim."
        if spec in ("tepki", "mr", "dip"):
            al = self.alerts_store.create_alert(sym, "SIGNAL_MR", None, note=note, chat_id=chat_id)
            return f"🔔 <b>Alarm #{al['id']} Kuruldu</b> — <b>{sym}</b>\nKoşul: ⚡ Aşırı satım Tepki AL tetiklenince."

        try:
            target = float(spec)
        except ValueError:
            return "⚠️ Geçersiz hedef değer. Örnek: <code>/alarm THYAO 325</code> veya <code>/alarm THYAO al</code>"

        is_demo = self.provider.__class__.__name__ == "DemoMarketDataProvider"
        cur_px = None
        if not is_demo:
            bar = self.screener.get_live_bar(sym, force_refresh=False)
            if bar and bar.get("close"):
                cur_px = float(bar["close"])
        if cur_px is None:
            res = self.provider.get_ohlcv(sym, timeframe="1d")
            if not res.df.empty:
                cur_px = float(res.df["Close"].iloc[-1])

        cond = "PRICE_ABOVE" if (cur_px is None or target >= cur_px) else "PRICE_BELOW"
        al = self.alerts_store.create_alert(sym, cond, target, note=note, chat_id=chat_id)
        dir_txt = f"₺{target:.2f} üzerine çıkınca" if cond == "PRICE_ABOVE" else f"₺{target:.2f} altına inince"
        cur_txt = f" (Şu an: ₺{cur_px:.2f})" if cur_px else ""
        return f"🔔 <b>Alarm #{al['id']} Kuruldu</b> — <b>{sym}</b>{cur_txt}\nKoşul: Fiyat <b>{dir_txt}</b> Telegram'dan bildirim."

    def _cmd_list_alerts(self, chat_id: str) -> str:
        alerts = self.alerts_store.list_alerts(chat_id=chat_id, active_only=False)
        if not alerts:
            return "🔔 Kayıtlı alarmın yok.\nKurmak için: <code>/alarm THYAO 325</code> veya <code>/alarm THYAO al</code>"
        lines = ["🔔 <b>Alarmların:</b>"]
        for a in alerts[:12]:
            st = "🟢 Aktif" if a["active"] else "✅ Tetiklendi"
            tgt = f" ₺{a['target_value']:.2f}" if a.get("target_value") else ""
            lines.append(f"• <b>#{a['id']} {a['symbol']}</b> — {a['condition_tr']}{tgt} [{st}]")
        lines.append("\n<i>Silmek için: /alarmsil ID</i>")
        return "\n".join(lines)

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

    def _cmd_portfolio(self, chat_id: str | None = None) -> str:
        s = self.portfolio.get_summary(chat_id=chat_id)
        lines = [
            "💼 <b>Kişisel Sanal Portföy Özeti</b>",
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

    def _cmd_buy(self, symbol: str, lot: int | None, chat_id: str | None = None) -> str:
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
            equity_try=self.portfolio.get_summary(chat_id=chat_id)["total_equity"],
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
            chat_id=chat_id,
        )
        return (
            f"✅ <b>{clean} Alım Gerçekleşti (Sanal Portföy)</b>\n"
            f"• Adet: {shares:,} lot @ ₺{rep.price:.2f}\n"
            f"• Stop-Loss: ₺{tp.stop_loss:.2f} | TP1: ₺{tp.take_profit_1:.2f} | TP2: ₺{tp.take_profit_2:.2f}"
        )

    def _cmd_sell(self, symbol: str, lot: int | None, chat_id: str | None = None) -> str:
        clean = normalize_symbol(symbol)
        res = self.provider.get_ohlcv(clean, timeframe="1d")
        px = round(float(res.df["Close"].iloc[-1]), 2)
        self.portfolio.sell(clean, price=px, shares=lot, reason="TELEGRAM_CMD_SELL", chat_id=chat_id)
        return f"🔴 <b>{clean} Satış Tamamlandı</b> ({lot or 'Tümü'} lot @ ₺{px:.2f})"

    def _cmd_refresh_portfolio(self, chat_id: str | None = None) -> str:
        out = self.portfolio.refresh_and_check_stops(self.provider, auto_execute=True, chat_id=chat_id)
        evs = "\n".join(out["events"]) if out["events"] else "Tetiklenen SL/TP yok."
        return f"🔄 Portföy güncellendi (Varlık: ₺{out['summary']['total_equity']:,.2f})\n{evs}"

    def process_webhook_update(
        self,
        update: dict[str, Any],
        send_reply: bool = True,
    ) -> dict[str, Any]:
        """Handle an incoming Telegram Webhook JSON update (message OR clickable inline button callback_query)."""
        api_base = f"https://api.telegram.org/bot{self.bot_token}" if self.bot_token else ""

        # 1. Handle inline button press (callback_query)
        cb = update.get("callback_query")
        if cb:
            cb_id = str(cb.get("id") or "")
            cb_data = str(cb.get("data") or "").strip()
            cb_msg = cb.get("message") or {}
            chat_id = str((cb_msg.get("chat") or {}).get("id") or (cb.get("from") or {}).get("id") or "").strip()
            msg_id = cb_msg.get("message_id")
            if not chat_id or not cb_data:
                return {"handled": False, "reason": "empty_callback"}
            if not self.public_mode and self.allowed_chat_id and not self._is_admin(chat_id):
                return {"handled": False, "reason": "unauthorized_chat", "chat_id": chat_id}

            is_private = not chat_id.startswith("-")
            # Immediately acknowledge button press so Telegram stops the spinner
            if send_reply and api_base and cb_id:
                try:
                    httpx.post(
                        f"{api_base}/answerCallbackQuery",
                        json={"callback_query_id": cb_id, "text": "⏳ İşleniyor…"},
                        timeout=6.0,
                    )
                except Exception:
                    pass

            reply, reply_markup, toast_txt, edit_in_place = self.handle_callback_query(
                cb_data, sender_chat_id=chat_id, is_private=is_private
            )
            sent = False
            error: str | None = None
            if send_reply and api_base:
                body: dict[str, Any] = {
                    "chat_id": chat_id,
                    "text": reply,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                }
                if reply_markup:
                    body["reply_markup"] = reply_markup
                try:
                    if edit_in_place and msg_id:
                        edit_body = {**body, "message_id": msg_id}
                        resp = httpx.post(f"{api_base}/editMessageText", json=edit_body, timeout=15.0)
                        sent = bool(resp.status_code == 200 and resp.json().get("ok"))
                        if not sent:
                            resp = httpx.post(f"{api_base}/sendMessage", json=body, timeout=15.0)
                            sent = bool(resp.status_code == 200 and resp.json().get("ok"))
                    else:
                        resp = httpx.post(f"{api_base}/sendMessage", json=body, timeout=15.0)
                        sent = bool(resp.status_code == 200 and resp.json().get("ok"))
                    if not sent:
                        error = resp.text[:200]
                except Exception as exc:
                    error = str(exc)

            return {
                "handled": True,
                "type": "callback_query",
                "chat_id": chat_id,
                "callback_data": cb_data,
                "toast": toast_txt,
                "reply_html": reply,
                "reply_markup": reply_markup,
                "sent": sent,
                "error": error,
            }

        # 2. Handle regular text message / slash command
        msg = update.get("message") or update.get("edited_message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", "")).strip()
        text = str(msg.get("text") or "").strip()
        if not chat_id or not text:
            return {"handled": False, "reason": "no_text_message"}

        if not self.public_mode and self.allowed_chat_id and not self._is_admin(chat_id):
            return {"handled": False, "reason": "unauthorized_chat", "chat_id": chat_id}

        is_private = not chat_id.startswith("-")
        cmd_head = text.split()[0].lower().split("@")[0]
        reply, reply_markup = self.handle_command_rich(text, sender_chat_id=chat_id, is_private=is_private)
        sent = False
        error: str | None = None
        if send_reply and api_base:
            body = {
                "chat_id": chat_id,
                "text": reply,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            if reply_markup:
                body["reply_markup"] = reply_markup
            if self.public_base_url.startswith("https://") and cmd_head in ("/start", "/yardim", "/help", "/menu"):
                app_url = f"{self.public_base_url}/?v=7360"
                if is_private and chat_id.isdigit():
                    try:
                        httpx.post(
                            f"{api_base}/setChatMenuButton",
                            json={
                                "chat_id": int(chat_id),
                                "menu_button": {
                                    "type": "web_app",
                                    "text": "📈 BIST Quant v7.36",
                                    "web_app": {"url": app_url},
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
            "type": "message",
            "chat_id": chat_id,
            "command": text,
            "reply_html": reply,
            "reply_markup": reply_markup,
            "sent": sent,
            "error": error,
        }

    def register_webhook(
        self,
        public_base_url: str,
        secret_token: str = "",
    ) -> dict[str, Any]:
        """Register FastAPI /api/webhooks/telegram URL (with callback_query enabled) and latest menu."""
        if not self.bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN tanımlı değil.")
        base_url = public_base_url.strip().rstrip("/")
        if not base_url.startswith("https://"):
            raise ValueError("Telegram Webhook URL'si 'https://' ile başlamalıdır.")

        webhook_url = f"{base_url}/api/webhooks/telegram"
        api_base = f"https://api.telegram.org/bot{self.bot_token}"
        payload: dict[str, Any] = {
            "url": webhook_url,
            "drop_pending_updates": False,
            "allowed_updates": ["message", "edited_message", "callback_query"],
        }
        clean_secret = "".join(ch for ch in (secret_token or "") if ch.isalnum() or ch in "_-")[:256]
        if clean_secret:
            payload["secret_token"] = clean_secret

        r = httpx.post(f"{api_base}/setWebhook", json=payload, timeout=15.0)
        wh_json = r.json()

        cmds = [
            {"command": "start", "description": "Tıklanabilir Ana Menü & Butonlar"},
            {"command": "firsatlar", "description": "💎 AI Altın Fırsatlar (ML + EV% En İyi 5)"},
            {"command": "rotasyon", "description": "🔄 Sektör Rotasyonu & Akıllı Para Akışı"},
            {"command": "temettu", "description": "💰 Temettü Şampiyonları Radarı"},
            {"command": "bilanco", "description": "📅 Yaklaşan Bilanço Takvimi"},
            {"command": "doktor", "description": "🩺 AI Portföy Doktoru & İzleyen Stop"},
            {"command": "evrim", "description": "🧬 Otonom Evrim & Strateji Genomu"},
            {"command": "fikir", "description": "💡 Otonom AI Geliştirme Fikri Ekle"},
            {"command": "tum", "description": "649 BIST canlı tarama özeti"},
            {"command": "karne", "description": "🏆 Sinyal Karnesi & Adaptif Öğrenme"},
            {"command": "favori", "description": "⭐ Favorilerim (Kayıt Fiyatı & Kâr/Zarar)"},
            {"command": "alarm", "description": "🔔 Fiyat / AL alarmı kur"},
        ]
        httpx.post(f"{api_base}/setMyCommands", json={"commands": cmds}, timeout=10.0)
        app_url = f"{base_url}/?v=7360"
        try:
            httpx.post(
                f"{api_base}/setChatMenuButton",
                json={"menu_button": {"type": "web_app", "text": "📈 BIST Quant v7.36", "web_app": {"url": app_url}}},
                timeout=10.0,
            )
        except Exception:
            pass
        if self.allowed_chat_id and self.allowed_chat_id.lstrip("-").isdigit():
            try:
                httpx.post(
                    f"{api_base}/setChatMenuButton",
                    json={
                        "chat_id": int(self.allowed_chat_id),
                        "menu_button": {
                            "type": "web_app",
                            "text": "📈 BIST Quant v7.36",
                            "web_app": {"url": app_url},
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
