"""KAP & Turkish Financial News Catalyst Scanner for BIST Stocks (v3.0)."""

from __future__ import annotations

import json
import sqlite3
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.universe import get_stock_info, normalize_symbol

_POSITIVE_CATALYSTS = [
    ("yeni iş ilişkisi", 20),
    ("sözleşme", 16),
    ("ihale", 16),
    ("bedelsiz", 18),
    ("temettü", 15),
    ("kar payı", 15),
    ("geri alım", 18),
    ("yatırım teşvik", 16),
    ("kapasite artışı", 14),
    ("net kar", 10),
    ("net kâr", 10),
    ("rekor", 12),
    ("hedef fiyat", 8),
    ("al tavsiyesi", 12),
    ("anlaşma", 12),
]

_NEGATIVE_CATALYSTS = [
    ("vbts", -30),
    ("brüt takas", -30),
    ("kredili işlem yasağı", -25),
    ("tedbir", -18),
    ("bedelli", -18),
    ("sermaye azaltım", -20),
    ("zarar", -16),
    ("dava", -12),
    ("ceza", -16),
    ("üretim durdur", -25),
    ("iflas", -40),
    ("konkordato", -40),
    ("satış baskısı", -10),
]


@dataclass
class NewsHeadline:
    title: str
    published: str
    link: str
    sentiment: str      # "POSITIVE", "NEUTRAL", "NEGATIVE"
    matched_tags: list[str] = field(default_factory=list)


EVENT_TYPES = {
    "CASH_DIVIDEND": "Nakit Temettü",
    "SHARE_BUYBACK": "Pay Geri Alımı",
    "BONUS_ISSUE": "Bedelsiz Sermaye Artırımı",
    "NEW_CONTRACT": "Yeni İş İlişkisi / Sözleşme",
    "EARNINGS_SURPRISE": "Finansal Sonuç / Kâr Sürprizi",
    "CAPITAL_INCREASE": "Bedelli Sermaye Artırımı",
}


def classify_kap_event(title: str, text: str = "") -> dict[str, Any]:
    low = (title + " " + text).lower()
    event_type = "OTHER"
    label_tr = "Genel KAP Bildirimi"
    impact_score = 0.0
    if any(k in low for k in ("nakit temettü", "kar payı", "kâr payı", "temettü ödenmesi", "temettü dağıtım")):
        event_type, label_tr, impact_score = "CASH_DIVIDEND", "Nakit Temettü Bildirimi", 25.0
    elif any(k in low for k in ("pay geri alım", "geri alınan paylar", "hisse geri alım", "geri alım programı")):
        event_type, label_tr, impact_score = "SHARE_BUYBACK", "Pay Geri Alımı Bildirimi", 30.0
    elif any(k in low for k in ("bedelsiz", "iç kaynaklardan sermaye", "sermaye artırımı bedelsiz")):
        event_type, label_tr, impact_score = "BONUS_ISSUE", "Bedelsiz Sermaye Artırımı", 28.0
    elif any(k in low for k in ("yeni iş ilişkisi", "sözleşme imzal", "ihale kazan", "sipariş al")):
        event_type, label_tr, impact_score = "NEW_CONTRACT", "Yeni İş İlişkisi / Sözleşme", 22.0
    elif any(k in low for k in ("net kar", "net kâr", "çeyrek kar", "finansal sonuç", "rekor kar")):
        event_type, label_tr, impact_score = "EARNINGS_SURPRISE", "Finansal Sonuç / Kâr", 18.0
    elif any(k in low for k in ("bedelli sermaye", "sermaye artırımı bedelli")):
        event_type, label_tr, impact_score = "CAPITAL_INCREASE", "Bedelli Sermaye Artırımı", -15.0
    return {"event_type": event_type, "label_tr": label_tr, "impact_score": impact_score, "title": title}


def compute_post_announcement_drift(df: Any, benchmark_df: Any = None, event_idx: int = -5, pre_window: int = 5, post_window: int = 10) -> dict[str, Any]:
    if df is None or getattr(df, "empty", True) or len(df) < (abs(event_idx) + pre_window):
        return {"drift_score": 0.0, "drift_momentum": "NEUTRAL", "car_pct": 0.0, "pre_drift_pct": 0.0, "post_drift_pct": 0.0, "abnormal_return_pct": 0.0}
    idx = max(pre_window, min(len(df) - 1, len(df) + event_idx if event_idx < 0 else event_idx))
    px_pre = float(df["Close"].iloc[max(0, idx - pre_window)])
    px_evt = float(df["Close"].iloc[idx])
    px_lat = float(df["Close"].iloc[-1])
    pre_d = ((px_evt - px_pre) / px_pre * 100.0) if px_pre > 0 else 0.0
    post_d = ((px_lat - px_evt) / px_evt * 100.0) if px_evt > 0 else 0.0
    bm_d = 0.0
    if benchmark_df is not None and len(benchmark_df) >= len(df):
        try:
            b_evt = float(benchmark_df["Close"].iloc[idx])
            b_lat = float(benchmark_df["Close"].iloc[-1])
            if b_evt > 0: bm_d = ((b_lat - b_evt) / b_evt * 100.0)
        except Exception:
            pass
    abnormal = post_d - bm_d
    car = pre_d + abnormal
    drift_sc = float(max(-100.0, min(100.0, abnormal * 8.0 + post_d * 4.0)))
    mom = "BULLISH_DRIFT" if drift_sc >= 15.0 else ("BEARISH_DRIFT" if drift_sc <= -15.0 else "NEUTRAL")
    return {"drift_score": round(drift_sc, 1), "drift_momentum": mom, "car_pct": round(car, 2), "pre_drift_pct": round(pre_d, 2), "post_drift_pct": round(post_d, 2), "abnormal_return_pct": round(abnormal, 2)}


def compute_arbitrage_score(dividend_yield_pct: float | None = None, buyback_completion_pct: float | None = None, bonus_potential_pct: float | None = None, catalyst_score: float = 0.0) -> dict[str, Any]:
    sc = 50.0
    reasons: list[str] = []
    div = dividend_yield_pct or 0.0
    if div >= 5.0:
        sc += 20.0; reasons.append(f"Yüksek temettü verimi (%{div:.1f}) arbitraj fırsatı")
    elif div >= 2.5:
        sc += 10.0; reasons.append(f"Makul temettü verimi (%{div:.1f})")
    bb = buyback_completion_pct or 0.0
    if 10.0 <= bb <= 90.0:
        sc += 18.0; reasons.append(f"Aktif pay geri alım programı (%{bb:.0f} tamamlandı)")
    elif bb > 0:
        sc += 8.0; reasons.append(f"Geri alım programı mevcut (%{bb:.0f})")
    bon = bonus_potential_pct or 0.0
    if bon >= 200.0:
        sc += 12.0; reasons.append(f"Yüksek bedelsiz sermaye potansiyeli (%{bon:.0f})")
    elif bon >= 100.0:
        sc += 6.0
    if catalyst_score >= 15.0:
        sc += min(15.0, catalyst_score * 0.25); reasons.append(f"Pozitif KAP haber akışı (Skor +{catalyst_score:.0f})")
    elif catalyst_score <= -15.0:
        sc += max(-20.0, catalyst_score * 0.25); reasons.append(f"Negatif KAP/VBTS riski (Skor {catalyst_score:.0f})")
    sc = float(max(0.0, min(100.0, sc)))
    return {"arbitrage_score": round(sc, 1), "grade": "A" if sc >= 75.0 else ("B" if sc >= 55.0 else "C"), "reasons": reasons}


@dataclass
class KAPCatalystReport:
    symbol: str
    catalyst_score: float            # -100 to +100
    label_tr: str                    # "Pozitif Katalizör", "Nötr Akış", "Negatif / Tedbir Riski"
    has_vbts_news: bool
    headlines: list[dict[str, Any]] = field(default_factory=list)
    source: str = "rss_cache"
    events: list[dict[str, Any]] = field(default_factory=list)
    arbitrage_score: float = 50.0
    drift_momentum: str = "NEUTRAL"
    drift_analysis: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_headline_text(title: str) -> tuple[float, str, list[str], bool]:
    low = title.lower()
    pts = 0.0
    tags: list[str] = []
    vbts_hit = False
    for kw, w in _POSITIVE_CATALYSTS:
        if kw in low:
            pts += w
            tags.append(f"+{kw}")
    for kw, w in _NEGATIVE_CATALYSTS:
        if kw in low:
            pts += w
            tags.append(f"-{kw}")
            if kw in ("vbts", "brüt takas", "kredili işlem yasağı"):
                vbts_hit = True
    sent = "POSITIVE" if pts > 5 else ("NEGATIVE" if pts < -5 else "NEUTRAL")
    return pts, sent, tags[:4], vbts_hit


class KAPNewsMonitor:
    """SQLite-cached KAP & Turkish market news catalyst monitor."""

    def __init__(self, config: BotConfig | None = None, ttl_minutes: int = 30) -> None:
        self.config = config or DEFAULT_CONFIG
        self.ttl_sec = ttl_minutes * 60
        self.cache_path: Path = self.config.cache_db_path
        self._init_cache()

    def _init_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kap_news_cache (
                    symbol TEXT PRIMARY KEY,
                    fetched_at REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def fetch_catalysts(self, symbol: str, force_refresh: bool = False, max_items: int = 6) -> KAPCatalystReport:
        clean = normalize_symbol(symbol)
        if not force_refresh:
            with sqlite3.connect(self.cache_path) as conn:
                row = conn.execute(
                    "SELECT fetched_at, payload FROM kap_news_cache WHERE symbol = ?",
                    (clean,),
                ).fetchone()
            if row and (time.time() - row[0]) < self.ttl_sec:
                try:
                    return KAPCatalystReport(**json.loads(row[1]))
                except Exception:
                    pass

        info = get_stock_info(clean)
        query = quote_plus(f"{clean} KAP OR hisse OR Borsa İstanbul")
        url = f"https://news.google.com/rss/search?q={query}&hl=tr&gl=TR&ceid=TR:tr"

        headlines: list[dict[str, Any]] = []
        total_score = 0.0
        has_vbts = False
        source = "google_news_tr_rss"

        try:
            resp = httpx.get(url, timeout=8.0, follow_redirects=True)
            if resp.status_code == 200 and resp.text.strip():
                root = ET.fromstring(resp.text)
                items = root.findall(".//item")[:max_items]
                for item in items:
                    title = (item.findtext("title") or "").strip()
                    pub = (item.findtext("pubDate") or "")[:22]
                    link = (item.findtext("link") or "").strip()
                    pts, sent, tags, vbts = score_headline_text(title)
                    total_score += pts
                    has_vbts = has_vbts or vbts
                    headlines.append(
                        asdict(NewsHeadline(title=title, published=pub, link=link, sentiment=sent, matched_tags=tags))
                    )
        except Exception:
            source = "offline_fallback"

        total_score = max(-100.0, min(100.0, round(total_score, 1)))
        if has_vbts or total_score <= -18.0:
            lbl = "Negatif / Tedbir Riski"
        elif total_score >= 15.0:
            lbl = "Pozitif KAP / Haber Katalizörü"
        else:
            lbl = "Nötr Haber Akışı"

        events = [classify_kap_event(h.get("title", "")) for h in headlines]
        arb = compute_arbitrage_score(catalyst_score=total_score)
        report = KAPCatalystReport(
            symbol=clean,
            catalyst_score=total_score,
            label_tr=lbl,
            has_vbts_news=has_vbts,
            headlines=headlines,
            source=source,
            events=events,
            arbitrage_score=arb["arbitrage_score"],
            drift_momentum="NEUTRAL",
            drift_analysis={},
        )
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO kap_news_cache (symbol, fetched_at, payload) VALUES (?, ?, ?)",
                (clean, time.time(), json.dumps(report.to_dict(), ensure_ascii=False)),
            )
            conn.commit()
        return report
