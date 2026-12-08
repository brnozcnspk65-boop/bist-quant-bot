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


@dataclass
class KAPCatalystReport:
    symbol: str
    catalyst_score: float            # -100 to +100
    label_tr: str                    # "Pozitif Katalizör", "Nötr Akış", "Negatif / Tedbir Riski"
    has_vbts_news: bool
    headlines: list[dict[str, Any]] = field(default_factory=list)
    source: str = "rss_cache"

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

        report = KAPCatalystReport(
            symbol=clean,
            catalyst_score=total_score,
            label_tr=lbl,
            has_vbts_news=has_vbts,
            headlines=headlines,
            source=source,
        )
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO kap_news_cache (symbol, fetched_at, payload) VALUES (?, ?, ?)",
                (clean, time.time(), json.dumps(report.to_dict(), ensure_ascii=False)),
            )
            conn.commit()
        return report
