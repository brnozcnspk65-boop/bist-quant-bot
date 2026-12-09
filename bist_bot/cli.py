"""Command-Line Interface for BIST Quant Signal Bot (v3.0)."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from bist_bot.backtest.engine import run_backtest
from bist_bot.backtest.portfolio_engine import run_portfolio_backtest, run_walk_forward
from bist_bot.brokers import list_broker_statuses
from bist_bot.config import DEFAULT_CONFIG
from bist_bot.data.bist_screener import AllBistScreener, LivePatchedMarketProvider
from bist_bot.data.demo_provider import DemoMarketDataProvider
from bist_bot.data.fundamentals import FundamentalProvider
from bist_bot.data.kap_news import KAPNewsMonitor
from bist_bot.data.yahoo_provider import YahooFinanceProvider
from bist_bot.ml.meta_labeler import evaluate_meta_probability
from bist_bot.notifications.telegram import TelegramNotifier
from bist_bot.notifications.telegram_bot import InteractiveTelegramBot
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.reporting.eod_report import build_eod_report
from bist_bot.risk.portfolio_risk import run_monte_carlo
from bist_bot.scheduler import start_watch_loop
from bist_bot.settings_store import SettingsStore
from bist_bot.strategy.regime import evaluate_market_regime
from bist_bot.strategy.scoring import scan_universe_full, score_symbol
from bist_bot.strategy.usd_analysis import compute_usd_analysis, fetch_usdtry
from bist_bot.universe import BIST_STOCKS, get_universe, normalize_symbol, sync_bist_universe


def _provider(demo: bool):
    return (
        DemoMarketDataProvider()
        if demo
        else LivePatchedMarketProvider(YahooFinanceProvider(allow_demo_fallback=True), AllBistScreener())
    )


def cmd_scan(args: argparse.Namespace) -> None:
    prov = _provider(args.demo)
    portfolio = PaperPortfolio()
    rt = SettingsStore().load()
    regime, breadth, reports = scan_universe_full(
        provider=prov,
        universe_name=args.universe,
        timeframe=args.timeframe,
        equity_try=portfolio.get_summary()["total_equity"],
        include_mtf_4h=args.mtf,
        include_fundamentals=args.fundamentals,
        force_refresh=args.refresh,
        settings=rt,
        offset=args.offset,
        limit=args.limit,
    )
    print(f"\n=== XU100 REJİMİ: {regime.label_tr} | XU100: {regime.xu100_close:,.2f} ({regime.xu100_change_pct:+.2f}%) | Katalog: {len(BIST_STOCKS)} BIST Enstrümanı ===")
    print(f"=== GENİŞLİK: {breadth.breadth_label_tr} | Yükselen: %{breadth.advancing_pct:.0f} | EMA50+: %{breadth.pct_above_ema50:.0f} | Ort. RSI: {breadth.avg_rsi:.1f} ===")
    print(f"{'SEMBOL':<8} {'SİNYAL':<12} {'SKOR':>6} {'FİYAT':>9} {'GÜN%':>7} {'TEPKİ':>6} {'STOP':>9} {'TP1':>9} {'VBTS':<5} {'SEKTÖR'}")
    print("-" * 100)
    for r in reports[: args.top]:
        tp = r.trade_plan
        mr = r.mean_reversion.get("score", 0) if r.mean_reversion else 0
        vbts = "RİSK" if (r.safety_guard and r.safety_guard.get("vbts_risk")) else "OK"
        print(
            f"{r.symbol:<8} {r.signal_tr:<12} {r.composite_score:>+6.1f} "
            f"{r.price:>9.2f} {r.change_pct:>+6.2f}% {mr:>5.0f} "
            f"{tp.stop_loss:>9.2f} {tp.take_profit_1:>9.2f} {vbts:<5} {r.sector}"
        )


def cmd_screener(args: argparse.Namespace) -> None:
    pf = PaperPortfolio().get_summary()
    rt = SettingsStore().load()
    data = AllBistScreener().screen_all(
        equity_try=pf["total_equity"],
        risk_per_trade_pct=rt.risk_per_trade_pct,
        force_refresh=args.refresh,
        demo=args.demo,
    )
    items = data["items"]
    mkt = args.market.upper()
    if mkt == "BIST30":
        items = [x for x in items if x["is_bist30"]]
    elif mkt == "BIST100":
        items = [x for x in items if x["is_bist100"]]
    elif mkt == "YIP_POIP":
        items = [x for x in items if x["submarket"] in ("WL", "PMTP")]
    elif mkt != "ALL":
        items = [x for x in items if x["submarket"] == mkt]

    if args.sector != "ALL":
        items = [x for x in items if x["sector"] == args.sector]

    sig = args.signal.upper()
    if sig == "BUY_ALL":
        items = [x for x in items if x["signal"] in ("STRONG_BUY", "BUY")]
    elif sig == "MR":
        items = [x for x in items if x["mean_reversion"]["triggered"]]
    elif sig == "HOLD":
        items = [x for x in items if x["signal"] == "HOLD"]
    elif sig == "SELL_ALL":
        items = [x for x in items if x["signal"] in ("SELL", "STRONG_SELL")]

    b = data["full_breadth"]
    reg = data["regime"]
    print(f"\n🌐 TÜM BIST CANLI TARAMA ({data['total_count']} Enstrüman | Kaynak: {data['source']})")
    print(f"   XU100: {reg['xu100_close']:,.2f} TL ({reg['xu100_change_pct']:+.2f}%) · Kur: ₺{data['usdtry_rate']:.2f} · Rejim: {reg['label_tr']}")
    print(f"   Tam Piyasa Genişliği: {b['advancing']} Yükselen (%{b['pct_advancing']}) / {b['declining']} Düşen | EMA50+: %{b['pct_above_ema50']} | Ort. RSI: {b['avg_rsi']} | Hacim: ₺{b['total_turnover_try']/1e9:.1f} Mlr")
    print(f"\n{'SEMBOL':<8} {'PAZAR':<14} {'SİNYAL':<11} {'SKOR':>6} {'FİYAT':>9} {'GÜN%':>7} {'RSI':>5} {'TEPKİ':>6} {'NOT':<3} {'SEKTÖR'}")
    print("-" * 102)
    for x in items[: args.top]:
        mr_str = f"⚡{x['mean_reversion']['score']}" if x["mean_reversion"]["triggered"] else f"{x['mean_reversion']['score']}"
        print(
            f"{x['symbol']:<8} {x['submarket_tr']:<14} {x['signal_tr']:<11} {x['composite_score']:>+6.1f} "
            f"{x['price']:>9.2f} {x['change_pct']:>+6.2f}% {x['rsi']:>5.1f} {mr_str:>6} {x['fund_grade']:<3} {x['sector']}"
        )


def cmd_analyze(args: argparse.Namespace) -> None:
    clean = normalize_symbol(args.symbol)
    prov = _provider(args.demo)
    rt = SettingsStore().load()
    res = prov.get_ohlcv(clean, timeframe=args.timeframe, force_refresh=args.refresh)
    bench = prov.get_benchmark(timeframe="1d", force_refresh=args.refresh)
    regime = evaluate_market_regime(bench.df)
    fund = None if args.demo else FundamentalProvider().get_fundamentals(clean, force_refresh=args.refresh)
    rep = score_symbol(clean, res.df, source=res.source, timeframe=args.timeframe, benchmark_df=bench.df, regime=regime, settings=rt, fundamental_profile=fund)
    usd = None if args.demo else compute_usd_analysis(res.df, fetch_usdtry(prov, period="2y"))
    ml = evaluate_meta_probability(clean, res.df, benchmark_df=bench.df)
    kap = None if args.demo else KAPNewsMonitor().fetch_catalysts(clean)

    tp = rep.trade_plan
    print(f"\n📊 {rep.symbol} — {rep.name} ({rep.sector}) [v3.0]")
    print(f"   TL Fiyat     : ₺{rep.price:.2f} ({rep.change_pct:+.2f}%) | Sinyal: {rep.signal_tr} | Skor: {rep.composite_score:+.1f}/100")
    if usd:
        print(f"   USD Analiz   : ${usd.price_usd:.3f} (Kur ₺{usd.usdtry_rate:.2f}) | {usd.usd_trend_label_tr} | 1Y USD: {usd.change_1y_usd_pct:+.1f}%")
    print(f"   ML Meta-Olas : %{ml.win_probability_pct:.1f} ({ml.verdict_tr} | OOS Acc %{ml.oos_accuracy_pct}, AUC {ml.oos_auc})")
    if rep.mean_reversion:
        mr = rep.mean_reversion
        print(f"   Tepki (MR)   : Skor {mr['score']:.0f}/100 ({mr['label_tr']}) | RSI2: {mr['rsi2']} | Hedef ₺{mr['target_mean_price']:.2f}")
    if kap:
        print(f"   KAP/Haber    : {kap.label_tr} (Skor {kap.catalyst_score:+.0f}, {len(kap.headlines)} başlık)")
    print(f"   ATR Plan     : Stop ₺{tp.stop_loss:.2f} (-%{tp.stop_distance_pct:.1f}) | TP1 ₺{tp.take_profit_1:.2f} | Lot: {tp.suggested_shares:,}")


def cmd_backtest(args: argparse.Namespace) -> None:
    clean = normalize_symbol(args.symbol)
    prov = _provider(args.demo)
    res = prov.get_ohlcv(clean, timeframe=args.timeframe, period=args.period)
    bench = prov.get_benchmark(timeframe=args.timeframe, period=args.period)
    bt = run_backtest(clean, res.df, benchmark_df=bench.df, timeframe=args.timeframe, initial_capital=args.capital, buy_threshold=args.buy_score, use_regime_filter=not args.no_regime)
    mc = run_monte_carlo(bt.trades, initial_capital=args.capital, simulations=1000)
    print(f"\n🧪 BACKTEST + MONTE CARLO — {bt.symbol} ({bt.start_date} → {bt.end_date})")
    print(f"   Strateji : {bt.total_return_pct:+.2f}% (₺{bt.final_equity:,.0f}) | B&H: {bt.buy_and_hold_pct:+.2f}% | MaxDD: {bt.max_drawdown_pct:.2f}% | Sharpe: {bt.sharpe_ratio:.2f}")
    print(f"   Monte Carlo (1000 sim): Medyan ₺{mc.median_final_equity:,.0f} ({mc.median_return_pct:+.1f}%) | %95 En Kötü DD: {mc.p95_worst_max_dd_pct:.1f}% | Kâr Olasılığı: %{mc.prob_profit_pct:.1f}")


def cmd_portfolio_backtest(args: argparse.Namespace) -> None:
    prov = _provider(args.demo)
    symbols = [s.symbol for s in get_universe(args.universe)]
    bench = prov.get_benchmark(timeframe="1d", period=args.period)
    raw = prov.get_many_ohlcv(symbols, timeframe="1d", period=args.period)
    df_map = {k: v.df for k, v in raw.items() if not v.df.empty}
    res = run_portfolio_backtest(
        df_map, bench.df, universe_name=args.universe, initial_capital=args.capital,
        max_positions=args.max_pos, buy_threshold=args.buy_score,
        annual_ppf_rate_pct=args.ppf, enable_mean_reversion=not args.no_mr,
        settings=SettingsStore().load(),
    )
    mc = res.monte_carlo
    print(f"\n🏦 ÇİFT STRATEJİ + PPF PORTFÖY BACKTESTİ — {res.universe_name.upper()} ({res.symbols_tested} hisse)")
    print(f"   Portföy Getirisi : {res.total_return_pct:+.2f}% (₺{res.final_equity:,.0f} | CAGR: {res.cagr_pct:+.2f}%)")
    print(f"   XU100 Benchmark  : {res.xu100_return_pct:+.2f}% | Alfa vs XU100: {res.alpha_vs_xu100_pct:+.2f}%")
    print(f"   Nakit PPF Geliri : ₺{res.ppf_interest_earned_try:,.0f} (Yıllık %{args.ppf:.0f})")
    print(f"   Max DD / Sharpe  : {res.max_drawdown_pct:.2f}% / {res.sharpe_ratio:.2f} | Kazanma: %{res.win_rate_pct:.1f} | PF: {res.profit_factor:.2f}")
    print(f"   İşlemler         : {res.total_trades} (Trend: {res.trend_trades} | Tepki MR: {res.mean_reversion_trades})")
    if mc:
        print(f"   Monte Carlo 1000 : Kâr Olasılığı %{mc['prob_profit_pct']} | %95 En Kötü DD: {mc['p95_worst_max_dd_pct']:.1f}%")


def cmd_walk_forward(args: argparse.Namespace) -> None:
    clean = normalize_symbol(args.symbol)
    prov = _provider(args.demo)
    res = prov.get_ohlcv(clean, timeframe="1d", period=args.period)
    bench = prov.get_benchmark(timeframe="1d", period=args.period)
    wf = run_walk_forward(clean, res.df, benchmark_df=bench.df, n_folds=args.folds)
    print(f"\n📐 WALK-FORWARD — {wf.symbol}: Ort IS {wf.avg_is_return_pct:+.1f}% → OOS {wf.avg_oos_return_pct:+.1f}% | Bileşik OOS {wf.compounded_oos_return_pct:+.1f}% | Verimlilik {wf.oos_efficiency_ratio}")


def cmd_eod(args: argparse.Namespace) -> None:
    prov = _provider(args.demo)
    eod = build_eod_report(prov, PaperPortfolio(), universe=args.universe, settings=SettingsStore().load())
    print(eod["telegram_html"])
    if args.notify:
        TelegramNotifier().send_text(eod["telegram_html"], dry_run=args.dry_run)


def cmd_sync_universe(_args: argparse.Namespace) -> None:
    res = sync_bist_universe()
    print(f"✅ BIST Kataloğu senkronize edildi: {res['total_stocks']} hisse ({res['path']})")


def cmd_paper(args: argparse.Namespace) -> None:
    pf = PaperPortfolio()
    if args.action == "status":
        s = pf.get_summary()
        print(f"💼 Varlık: ₺{s['total_equity']:,.2f} ({s['total_pnl_pct']:+.2f}%) | Nakit: ₺{s['cash']:,.2f} | Pozisyon: {s['open_position_count']}")
    elif args.action == "update":
        out = pf.refresh_and_check_stops(_provider(args.demo), auto_execute=True)
        print(f"Güncellendi: ₺{out['summary']['total_equity']:,.2f}")
    elif args.action == "reset":
        pf.reset(args.capital)
        print("Sanal portföy sıfırlandı.")


def cmd_telegram_bot(args: argparse.Namespace) -> None:
    bot = InteractiveTelegramBot(provider=_provider(args.demo))
    if args.command:
        print(bot.handle_command(args.command))
    else:
        bot.run_polling()


def cmd_brokers(_args: argparse.Namespace) -> None:
    for b in list_broker_statuses():
        print(f"• {b['title']} [{b['name']}] — {'HAZIR' if b['configured'] else 'YAPILANDIRMA'}")


def cmd_watch(args: argparse.Namespace) -> None:
    start_watch_loop(_provider(args.demo), PaperPortfolio(), TelegramNotifier(), args.universe, args.timeframe, args.interval, not args.always, args.dry_run)


def cmd_serve(args: argparse.Namespace) -> None:
    uvicorn.run("bist_bot.api.app:app", host=args.host, port=args.port, reload=args.reload)


def cmd_notify_scan(args: argparse.Namespace) -> None:
    """One-shot 649-instrument BIST intraday radar or 18:15 EOD report for GitHub Actions / cron."""
    import os
    from datetime import datetime
    from zoneinfo import ZoneInfo

    rt = SettingsStore().load()
    pf = PaperPortfolio()
    eq = pf.get_summary()["total_equity"]
    now_trt = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT")

    data = AllBistScreener().screen_all(
        equity_try=eq,
        risk_per_trade_pct=rt.risk_per_trade_pct,
        force_refresh=True,
        demo=args.demo,
    )
    if not args.demo and "demo" not in str(data.get("source") or "").lower():
        try:
            from bist_bot.signal_tracker import SignalTracker

            SignalTracker().sync_with_screener(data["items"])
        except Exception:
            pass
    reg = data["regime"]
    fb = data["full_breadth"]
    c = data["counts"]
    buys = [x for x in data["items"] if x["signal"] in ("STRONG_BUY", "BUY")][:6]
    mrs = sorted(
        [x for x in data["items"] if x["mean_reversion"]["triggered"]],
        key=lambda x: x["mean_reversion"]["score"],
        reverse=True,
    )[:6]
    top_secs = data["sectors"][:3]

    if args.mode == "eod":
        header = f"🌆 <b>BIST Quant Gün Sonu Raporu ({now_trt})</b>"
    else:
        header = f"📡 <b>BIST Quant Seans İçi 649 Hisse Radarı ({now_trt})</b>"

    lines = [
        header,
        "",
        f"🏛️ <b>XU100 (TL):</b> {reg['xu100_close']:,.2f} ({reg['xu100_change_pct']:+.2f}%) — {reg['label_tr']}",
        f"💵 <b>XU100 (USD):</b> ${data['xu100_usd']['price_usd']:,.2f} (Kur: ₺{data['usdtry_rate']:.2f})",
        f"📊 <b>Tam Piyasa ({data['total_count']}):</b> +{fb['advancing']} Yükselen / -{fb['declining']} Düşen | EMA50+: %{fb['pct_above_ema50']} | Ort. RSI: {fb['avg_rsi']}",
        f"📌 <b>Sinyaller:</b> AL <b>{c['STRONG_BUY'] + c['BUY']}</b> · ⚡ Tepki <b>{c['MEAN_REVERSION']}</b> · İzle {c['HOLD']} · SAT {c['SELL'] + c['STRONG_SELL']}",
    ]

    if top_secs:
        sec_line = " | ".join(f"{s['sector']} ({s['avg_change_pct']:+.1f}%)" for s in top_secs)
        lines.append(f"🔥 <b>Lider Sektörler:</b> {sec_line}")

    if buys:
        lines.append("")
        lines.append("🟢 <b>Aktif AL / GÜÇLÜ AL Sinyalleri:</b>")
        for x in buys:
            tp = x["trade_plan"]
            lines.append(
                f"• <b>{x['symbol']}</b> [{x['signal_tr']}] Skor {x['composite_score']:+.1f} | ₺{x['price']:.2f} ({x['change_pct']:+.1f}%) | SL ₺{tp['stop_loss']:.2f} / TP1 ₺{tp['take_profit_1']:.2f}"
            )
    else:
        lines.append("")
        lines.append("👀 <b>En Yüksek Skorlu 5 Hisse (İzleme):</b>")
        for x in data["items"][:5]:
            lines.append(f"• <b>{x['symbol']}</b> Skor {x['composite_score']:+.1f} | ₺{x['price']:.2f} ({x['change_pct']:+.1f}%) · {x['submarket_tr']}")

    if mrs:
        lines.append("")
        lines.append("⚡ <b>Öne Çıkan Tepki AL (Aşırı Satım):</b>")
        for x in mrs:
            mr = x["mean_reversion"]
            lines.append(
                f"• <b>{x['symbol']}</b> Tepki {mr['score']} | RSI {x['rsi']} | ₺{x['price']:.2f} → Hedef ₺{mr['target_mean_price']:.2f}"
            )

    lines.append("")
    lines.append("<i>Detaylı analiz: /analiz SEMBOL | ⚠️ Yatırım tavsiyesi değildir.</i>")
    msg_html = "\n".join(lines)

    tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or DEFAULT_CONFIG.telegram_bot_token
    cid = os.getenv("TELEGRAM_CHAT_ID", "").strip() or DEFAULT_CONFIG.telegram_chat_id
    notifier = TelegramNotifier(bot_token=tok, chat_id=cid)
    res = notifier.send_text(msg_html, dry_run=args.dry_run)
    print(msg_html)
    print(f"\n[BIST-BOT] Telegram delivery: {res}")


def cmd_setup_webhook(args: argparse.Namespace) -> None:
    import os

    tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or DEFAULT_CONFIG.telegram_bot_token
    secret = (args.secret or os.getenv("TELEGRAM_WEBHOOK_SECRET", "")).strip()
    bot = InteractiveTelegramBot(provider=_provider(False), bot_token=tok)
    res = bot.register_webhook(args.public_url, secret_token=secret)
    print(f"✅ Telegram Webhook kaydedildi: {res}")


def cmd_evolve_strategy(args: argparse.Namespace) -> None:
    """Run Level-1 Champion vs. Challenger strategy genome tournament."""
    import os
    from bist_bot.evolution import EvolutionEngine

    prov = _provider(args.demo)
    store = SettingsStore()
    engine = EvolutionEngine()
    res = engine.run_strategy_tournament(
        provider=prov,
        settings_store=store,
        period=args.period,
        apply_winner=not args.dry_run,
    )
    champ = res["active_champion"]
    w = champ.get("weights") or {}
    w_str = (
        f"T:{w.get('weight_trend', 0.30):.2f} M:{w.get('weight_momentum', 0.25):.2f} "
        f"H:{w.get('weight_volume', 0.20):.2f} Y:{w.get('weight_structure', 0.15):.2f} "
        f"RS:{w.get('weight_relative_strength', 0.10):.2f}"
    )
    lines = [
        "🧬 <b>BIST QUANT — WALK-FORWARD STRATEJİ EVRİM RAPORU</b>",
        "",
        res["summary_tr"],
        "",
        f"• Aktif Genom: <b>v{champ['genome_version']}</b> ({len(res.get('symbols_tested') or [])} lider hisse · {args.period})",
        f"• ATR Stop: <b>{champ['atr_stop_multiplier']}x</b> | AL Eşiği: <b>{champ['buy_threshold']:.0f}</b> | İzleyen Stop: <b>%{champ['trailing_stop_pct']:.1f}</b>",
        f"• 5-Sütun Ağırlıkları: <code>{w_str}</code>",
        f"• Fitness: <b>{champ['fitness_score']:.1f}</b> (OOS: <b>{float(champ.get('oos_fitness') or 0.0):.1f}</b>) | Ort. Getiri: <b>{champ['return_pct']:+.1f}%</b> | Sharpe: <b>{champ['sharpe_ratio']:.2f}</b>",
    ]
    msg_html = "\n".join(lines)
    print(msg_html)
    if args.notify:
        tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or DEFAULT_CONFIG.telegram_bot_token
        cid = os.getenv("TELEGRAM_CHAT_ID", "").strip() or DEFAULT_CONFIG.telegram_chat_id
        TelegramNotifier(bot_token=tok, chat_id=cid).send_text(msg_html, dry_run=args.dry_run)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bist-bot", description="Borsa İstanbul v3.5 Quant Sinyal, ML, Portföy Backtest & 7/24 Bot Sistemi")
    sub = p.add_subparsers(dest="command", required=True)

    sp_scan = sub.add_parser("scan", help="BIST 30 / BIST 100 / TÜM BIST (649 enstrüman) taraması")
    sp_scan.add_argument("--universe", default="bist30")
    sp_scan.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1wk"])
    sp_scan.add_argument("--offset", type=int, default=0)
    sp_scan.add_argument("--limit", type=int, default=None)
    sp_scan.add_argument("--top", type=int, default=20)
    sp_scan.add_argument("--mtf", action="store_true")
    sp_scan.add_argument("--fundamentals", action="store_true")
    sp_scan.add_argument("--refresh", action="store_true")
    sp_scan.add_argument("--demo", action="store_true")
    sp_scan.set_defaults(func=cmd_scan)

    sp_scr = sub.add_parser("screener", help="Tüm 649 Borsa İstanbul enstrümanını tek seferde canlı tarama")
    sp_scr.add_argument("--market", default="ALL", help="ALL, bist30, bist100, STARS, MAIN, SUBMARKET, YIP_POIP, BYF")
    sp_scr.add_argument("--sector", default="ALL")
    sp_scr.add_argument("--signal", default="ALL", help="ALL, BUY_ALL, MR, HOLD, SELL_ALL")
    sp_scr.add_argument("--top", type=int, default=30)
    sp_scr.add_argument("--refresh", action="store_true")
    sp_scr.add_argument("--demo", action="store_true")
    sp_scr.set_defaults(func=cmd_screener)

    sp_an = sub.add_parser("analyze", help="Tek hisse tam v3.5 analiz (TL+USD, ML Meta, Tepki MR, KAP, Temel)")
    sp_an.add_argument("symbol")
    sp_an.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1wk"])
    sp_an.add_argument("--refresh", action="store_true")
    sp_an.add_argument("--demo", action="store_true")
    sp_an.set_defaults(func=cmd_analyze)

    sp_bt = sub.add_parser("backtest", help="Tek hisse backtest + 1000 simülasyon Monte Carlo")
    sp_bt.add_argument("symbol")
    sp_bt.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1wk"])
    sp_bt.add_argument("--period", default="2y")
    sp_bt.add_argument("--capital", type=float, default=DEFAULT_CONFIG.risk.initial_capital_try)
    sp_bt.add_argument("--buy-score", type=float, default=35.0)
    sp_bt.add_argument("--no-regime", action="store_true")
    sp_bt.add_argument("--demo", action="store_true")
    sp_bt.set_defaults(func=cmd_backtest)

    sp_pbt = sub.add_parser("portfolio-backtest", help="Çift strateji + PPF faizli çoklu hisse portföy backtesti")
    sp_pbt.add_argument("--universe", default="bist30")
    sp_pbt.add_argument("--period", default="2y")
    sp_pbt.add_argument("--capital", type=float, default=DEFAULT_CONFIG.risk.initial_capital_try)
    sp_pbt.add_argument("--max-pos", type=int, default=6)
    sp_pbt.add_argument("--buy-score", type=float, default=42.0)
    sp_pbt.add_argument("--ppf", type=float, default=42.0, help="Boş nakit yıllık PPF faizi (%)")
    sp_pbt.add_argument("--no-mr", action="store_true", help="Aşırı satım tepki alt stratejisini kapat")
    sp_pbt.add_argument("--demo", action="store_true")
    sp_pbt.set_defaults(func=cmd_portfolio_backtest)

    sp_wf = sub.add_parser("walk-forward", help="Walk-Forward IS/OOS doğrulama")
    sp_wf.add_argument("symbol")
    sp_wf.add_argument("--period", default="3y")
    sp_wf.add_argument("--folds", type=int, default=3)
    sp_wf.add_argument("--demo", action="store_true")
    sp_wf.set_defaults(func=cmd_walk_forward)

    sp_eod = sub.add_parser("eod-report", help="18:15 TRT Gün Sonu BIST Raporu oluştur")
    sp_eod.add_argument("--universe", default="bist30")
    sp_eod.add_argument("--notify", action="store_true")
    sp_eod.add_argument("--dry-run", action="store_true")
    sp_eod.add_argument("--demo", action="store_true")
    sp_eod.set_defaults(func=cmd_eod)

    sp_ns = sub.add_parser("notify-scan", help="Tek seferlik 649 BIST seans radarı veya gün sonu raporu gönder (GitHub Actions / Cron)")
    sp_ns.add_argument("--mode", default="intraday", choices=["intraday", "eod"])
    sp_ns.add_argument("--dry-run", action="store_true")
    sp_ns.add_argument("--demo", action="store_true")
    sp_ns.set_defaults(func=cmd_notify_scan)

    sp_ev = sub.add_parser("evolve-strategy", help="Seviye 1: Walk-Forward 5-Sütun Şampiyon vs Aday strateji evrim turnuvası")
    sp_ev.add_argument("--period", default="2y")
    sp_ev.add_argument("--notify", action="store_true")
    sp_ev.add_argument("--dry-run", action="store_true")
    sp_ev.add_argument("--demo", action="store_true")
    sp_ev.set_defaults(func=cmd_evolve_strategy)

    sp_wh = sub.add_parser("setup-webhook", help="Telegram 7/24 Webhook URL kaydını yap (Render/Koyeb)")
    sp_wh.add_argument("public_url", help="HTTPS sunucu adresi, ör: https://bist-quant.onrender.com")
    sp_wh.add_argument("--secret", default="")
    sp_wh.set_defaults(func=cmd_setup_webhook)

    sp_sync = sub.add_parser("sync-universe", help="Borsa İstanbul'daki tüm hisseleri canlı senkronize et")
    sp_sync.set_defaults(func=cmd_sync_universe)

    sp_paper = sub.add_parser("paper", help="Sanal portföy yönetimi")
    sp_paper.add_argument("action", choices=["status", "update", "reset"])
    sp_paper.add_argument("--capital", type=float, default=DEFAULT_CONFIG.risk.initial_capital_try)
    sp_paper.add_argument("--demo", action="store_true")
    sp_paper.set_defaults(func=cmd_paper)

    sp_tg = sub.add_parser("telegram-bot", help="Çift yönlü Telegram komut botu")
    sp_tg.add_argument("--command", default="")
    sp_tg.add_argument("--demo", action="store_true")
    sp_tg.set_defaults(func=cmd_telegram_bot)

    sp_br = sub.add_parser("brokers", help="Aracı kurum adaptörleri")
    sp_br.set_defaults(func=cmd_brokers)

    sp_watch = sub.add_parser("watch", help="Otomatik seans tarama döngüsü")
    sp_watch.add_argument("--universe", default="bist30")
    sp_watch.add_argument("--timeframe", default="1d", choices=["1d", "4h"])
    sp_watch.add_argument("--interval", type=int, default=60)
    sp_watch.add_argument("--always", action="store_true")
    sp_watch.add_argument("--dry-run", action="store_true")
    sp_watch.add_argument("--demo", action="store_true")
    sp_watch.set_defaults(func=cmd_watch)

    sp_srv = sub.add_parser("serve", help="Web paneli ve REST API sunucusu")
    sp_srv.add_argument("--host", default="0.0.0.0")
    sp_srv.add_argument("--port", type=int, default=8000)
    sp_srv.add_argument("--reload", action="store_true")
    sp_srv.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
