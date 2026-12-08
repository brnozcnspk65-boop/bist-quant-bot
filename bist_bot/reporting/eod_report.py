"""Automated 18:15 TRT BIST End-of-Day Report Generator & CSV/Excel Exporter (v3.0)."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from bist_bot.data.base import MarketDataProvider
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.settings_store import RuntimeSettings
from bist_bot.strategy.scoring import SignalReport, scan_universe_full
from bist_bot.strategy.usd_analysis import compute_usd_analysis, fetch_usdtry


def signals_to_csv(reports: list[SignalReport]) -> str:
    """Export SignalReports into UTF-8-BOM Excel-friendly CSV."""
    buf = io.StringIO()
    buf.write("\ufeff")  # UTF-8 BOM so Turkish chars open cleanly in Microsoft Excel
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(
        [
            "Sembol",
            "Şirket",
            "Sektör",
            "Sinyal",
            "Kompozit Skor",
            "Fiyat (TL)",
            "Günlük %",
            "RSI",
            "RVOL",
            "20g RS vs XU100",
            "Ichimoku",
            "Tepki Skoru",
            "VBTS Risk",
            "Stop-Loss",
            "Hedef 1 (2R)",
            "Hedef 2 (3.5R)",
            "Önerilen Lot",
        ]
    )
    for r in reports:
        tp = r.trade_plan
        ichi = {1: "Bulut Üstü", 0: "Bulut İçi", -1: "Bulut Altı"}.get(
            r.indicators.get("ichimoku_cloud_pos", 0), "—"
        )
        mr_score = r.mean_reversion.get("score", 0) if r.mean_reversion else 0
        vbts = "EVET" if (r.safety_guard and r.safety_guard.get("vbts_risk")) else "HAYIR"
        writer.writerow(
            [
                r.symbol,
                r.name,
                r.sector,
                r.signal_tr,
                r.composite_score,
                r.price,
                r.change_pct,
                r.indicators.get("rsi", ""),
                r.indicators.get("rvol", ""),
                r.indicators.get("rs_20", ""),
                ichi,
                mr_score,
                vbts,
                tp.stop_loss,
                tp.take_profit_1,
                tp.take_profit_2,
                tp.suggested_shares,
            ]
        )
    return buf.getvalue()


def screener_items_to_csv(items: list[dict[str, Any]]) -> str:
    """Export AllBistScreener rows (649+ instruments) into UTF-8-BOM Excel CSV."""
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(
        [
            "Sıra",
            "Sembol",
            "Şirket",
            "Pazar",
            "Sektör",
            "Sinyal",
            "Skor",
            "Fiyat (TL)",
            "Fiyat (USD)",
            "Günlük %",
            "1A %",
            "1Y TL %",
            "1Y USD %",
            "Enflasyon İllüzyonu",
            "RSI(14)",
            "RVOL",
            "Tepki Skoru",
            "Tepki Tetik",
            "F/K",
            "PD/DD",
            "ROE %",
            "Temel Not",
            "Pazar/Güvenlik",
            "Stop-Loss",
            "Hedef 1 (2R)",
            "Hedef 2 (3.5R)",
            "Önerilen Lot",
        ]
    )
    for idx, x in enumerate(items, start=1):
        mr = x.get("mean_reversion") or {}
        tp = x.get("trade_plan") or {}
        writer.writerow(
            [
                idx,
                x.get("symbol", ""),
                x.get("name", ""),
                x.get("submarket_tr", ""),
                x.get("sector", ""),
                x.get("signal_tr", ""),
                x.get("composite_score", ""),
                x.get("price", ""),
                x.get("price_usd", ""),
                x.get("change_pct", ""),
                x.get("perf_1m_pct", ""),
                x.get("perf_1y_pct", ""),
                x.get("perf_1y_usd_pct", ""),
                "EVET" if x.get("inflation_illusion") else "HAYIR",
                x.get("rsi", ""),
                x.get("rvol", ""),
                mr.get("score", 0),
                "EVET" if mr.get("triggered") else "HAYIR",
                x.get("pe_ratio", ""),
                x.get("pb_ratio", ""),
                x.get("roe_pct", ""),
                x.get("fund_grade", "—"),
                x.get("safety_note_tr", "Temiz"),
                tp.get("stop_loss", ""),
                tp.get("take_profit_1", ""),
                tp.get("take_profit_2", ""),
                tp.get("suggested_shares", ""),
            ]
        )
    return buf.getvalue()


def build_eod_report(
    provider: MarketDataProvider,
    portfolio: PaperPortfolio,
    universe: str = "bist30",
    settings: RuntimeSettings | None = None,
) -> dict[str, Any]:
    """Generate structured + Telegram-ready BIST End-of-Day summary report."""
    pf_summary = portfolio.get_summary()
    regime, breadth, reports = scan_universe_full(
        provider=provider,
        universe_name=universe,
        timeframe="1d",
        equity_try=pf_summary["total_equity"],
        settings=settings,
    )

    bench_df = provider.get_benchmark(timeframe="1d").df
    usdtry_df = fetch_usdtry(provider, period="1y")
    xu100_usd = compute_usd_analysis(bench_df, usdtry_df)

    top_buys = [r for r in reports if r.signal in ("STRONG_BUY", "BUY")][:5]
    watchlist = reports[:5]
    oversold_bounces = sorted(
        [r for r in reports if r.mean_reversion and r.mean_reversion.get("triggered")],
        key=lambda x: x.mean_reversion.get("score", 0),
        reverse=True,
    )[:5]

    now_trt = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT")
    lines = [
        f"🌆 <b>BIST Quant Gün Sonu Raporu</b> ({now_trt})",
        "",
        f"🏛️ <b>XU100 (TL):</b> {regime.xu100_close:,.2f} ({regime.xu100_change_pct:+.2f}%) — {regime.label_tr}",
    ]
    if xu100_usd:
        lines.append(
            f"💵 <b>XU100 (USD):</b> ${xu100_usd.price_usd:,.2f} (Kur: ₺{xu100_usd.usdtry_rate:.2f}) — {xu100_usd.usd_trend_label_tr}"
        )
    lines.extend(
        [
            f"📈 <b>Piyasa Genişliği:</b> {breadth.breadth_label_tr} | Yükselen: %{breadth.advancing_pct:.0f} | EMA50+: %{breadth.pct_above_ema50:.0f} | Ort. RSI: {breadth.avg_rsi:.1f}",
            "",
            f"💼 <b>Sanal Portföy:</b> ₺{pf_summary['total_equity']:,.2f} ({pf_summary['total_pnl_pct']:+.2f}%) | Açık Pozisyon: {pf_summary['open_position_count']}/{pf_summary['max_open_positions']}",
            "",
        ]
    )

    if top_buys:
        lines.append("🟢 <b>Aktif AL Sinyalleri:</b>")
        for r in top_buys:
            lines.append(
                f"• <b>{r.symbol}</b> [{r.signal_tr}] Skor {r.composite_score:+.1f} | ₺{r.price:.2f} | SL ₺{r.trade_plan.stop_loss:.2f}"
            )
    else:
        lines.append("👀 <b>Ertesi Gün İzleme Listesi (En Güçlü 5):</b>")
        for r in watchlist:
            lines.append(
                f"• <b>{r.symbol}</b> Skor {r.composite_score:+.1f} | ₺{r.price:.2f} (20g RS: {r.indicators['rs_20']:+.1f}%)"
            )

    if oversold_bounces:
        lines.append("")
        lines.append("⚡ <b>Aşırı Satım Tepki Adayları (Mean-Reversion):</b>")
        for r in oversold_bounces:
            mr = r.mean_reversion or {}
            lines.append(
                f"• <b>{r.symbol}</b> Tepki Skoru {mr.get('score', 0):.0f} | RSI {r.indicators['rsi']:.1f} | Hedef ₺{mr.get('target_mean_price', 0):.2f}"
            )

    lines.append("")
    lines.append("<i>⚠️ Yatırım tavsiyesi değildir.</i>")

    return {
        "generated_at": now_trt,
        "regime": regime.to_dict(),
        "xu100_usd": xu100_usd.to_dict() if xu100_usd else None,
        "breadth": breadth.to_dict(),
        "portfolio": pf_summary,
        "top_watchlist": [r.to_dict() for r in watchlist],
        "oversold_bounces": [r.to_dict() for r in oversold_bounces],
        "telegram_html": "\n".join(lines),
    }
