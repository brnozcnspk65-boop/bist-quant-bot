"""BIST market-hours aware scheduler for automated signal scanning and Telegram alerts."""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.base import MarketDataProvider
from bist_bot.notifications.telegram import TelegramNotifier
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.strategy.scoring import scan_universe


def is_bist_market_open(now: datetime | None = None, config: BotConfig | None = None) -> bool:
    """Return True during BIST trading weekdays 09:50–18:15 Europe/Istanbul."""
    cfg = config or DEFAULT_CONFIG
    tz = ZoneInfo(cfg.timezone)
    dt = now.astimezone(tz) if now else datetime.now(tz)
    if dt.weekday() >= 5:  # Saturday / Sunday
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 50) <= mins <= (18 * 60 + 15)


def run_watch_cycle(
    provider: MarketDataProvider,
    portfolio: PaperPortfolio,
    notifier: TelegramNotifier,
    universe: str = "bist30",
    timeframe: str = "1d",
    include_mtf_4h: bool = True,
    dry_run: bool = False,
) -> dict:
    """Run a single scan + paper stop-check + Telegram alert dispatch cycle."""
    summary = portfolio.get_summary()
    regime, reports = scan_universe(
        provider=provider,
        universe_name=universe,
        timeframe=timeframe,
        equity_try=summary["total_equity"],
        include_mtf_4h=include_mtf_4h,
        force_refresh=True,
    )
    stop_check = portfolio.refresh_and_check_stops(provider, auto_execute=True)
    alerts = notifier.dispatch_signals(reports, regime=regime, actionable_only=True, dry_run=dry_run)

    # Also notify on auto-triggered stop/TP events
    for ev in stop_check["events"]:
        notifier.send_text(f"📌 <b>Sanal Portföy Bildirimi</b>\n{ev}", dry_run=dry_run)

    return {
        "regime": regime.to_dict(),
        "scanned_count": len(reports),
        "actionable_count": sum(1 for r in reports if r.signal in ("STRONG_BUY", "BUY", "SELL", "STRONG_SELL")),
        "stop_events": stop_check["events"],
        "alerts": alerts,
    }


def start_watch_loop(
    provider: MarketDataProvider,
    portfolio: PaperPortfolio,
    notifier: TelegramNotifier,
    universe: str = "bist30",
    timeframe: str = "1d",
    interval_minutes: int = 60,
    only_market_hours: bool = True,
    dry_run: bool = False,
) -> None:
    """Continuously run scan cycles every `interval_minutes`."""
    print(
        f"[BIST-BOT] İzleme modu başlatıldı | Evren: {universe.upper()} | "
        f"Periyot: {timeframe} | Aralık: {interval_minutes} dk | "
        f"Telegram: {'AKTİF' if notifier.is_configured and not dry_run else 'ÖNİZLEME'}"
    )
    eod_sent_date: str = ""
    while True:
        tz = ZoneInfo("Europe/Istanbul")
        now_trt = datetime.now(tz)
        if not only_market_hours or is_bist_market_open(now_trt):
            ts = now_trt.strftime("%Y-%m-%d %H:%M TRT")
            print(f"\n[{ts}] Tarama döngüsü çalışıyor...")
            res = run_watch_cycle(
                provider=provider,
                portfolio=portfolio,
                notifier=notifier,
                universe=universe,
                timeframe=timeframe,
                dry_run=dry_run,
            )
            print(
                f"  XU100 Rejimi: {res['regime']['label_tr']} | "
                f"Taranan: {res['scanned_count']} | "
                f"Aktif Sinyal: {res['actionable_count']} | "
                f"Portföy Olayı: {len(res['stop_events'])}"
            )
        elif now_trt.weekday() < 5 and now_trt.hour == 18 and now_trt.minute >= 15:
            today = now_trt.strftime("%Y-%m-%d")
            if eod_sent_date != today:
                from bist_bot.reporting.eod_report import build_eod_report

                eod = build_eod_report(provider, portfolio, universe=universe)
                notifier.send_text(eod["telegram_html"], dry_run=dry_run)
                eod_sent_date = today
                print(f"[{today} 18:15 TRT] Gün Sonu BIST Raporu gönderildi.")
        else:
            print("[BIST-BOT] Borsa İstanbul seans dışı; bir sonraki kontrol bekleniyor...")
        time.sleep(max(60, interval_minutes * 60))
