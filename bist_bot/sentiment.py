"""Multi-Channel Financial Sentiment & Social Buzz Momentum Analyzer (v1.0).

Features:
  - Turkish finance & stock jargon lexicon (retail FOMO, institutional corporate language, panic/despair).
  - Social buzz momentum & corporate news weighting (-100 to +100 composite index).
  - Price-Sentiment Divergence Algorithm:
      * Bullish Sentiment Divergence: Price falling/flat while institutional & catalyst sentiment climbs.
      * Bearish Euphoria Trap: Price peaking/overextended while retail FOMO is high and corporate backing stalls.
  - Alpha Engine & Screener sentiment multiplier (0.85x to 1.15x).
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

# Turkish financial lexicon weighted tables
_RETAIL_FOMO_TERMS: list[tuple[str, float]] = [
    ("tavan", 18.0),
    ("ucacak", 22.0),
    ("uçacak", 22.0),
    ("patlayacak", 20.0),
    ("roket", 24.0),
    ("uzaya", 22.0),
    ("sov yapacak", 18.0),
    ("şov yapacak", 18.0),
    ("topluyorlar", 16.0),
    ("tahtaci suruyor", 20.0),
    ("tahtacı sürüyor", 20.0),
    ("ralli basladi", 22.0),
    ("ralli başladı", 22.0),
    ("firsat kacmaz", 20.0),
    ("fırsat kaçmaz", 20.0),
    ("milyoner", 16.0),
    ("kacirmayin", 18.0),
    ("kaçırmayın", 18.0),
]

_RETAIL_PANIC_TERMS: list[tuple[str, float]] = [
    ("taban", -22.0),
    ("cakildi", -20.0),
    ("çakıldı", -20.0),
    ("battik", -25.0),
    ("battık", -25.0),
    ("kol kes", -18.0),
    ("kan golu", -22.0),
    ("kan gölü", -22.0),
    ("rezillik", -16.0),
    ("hirsizlar", -24.0),
    ("hırsızlar", -24.0),
    ("operasyon cektiler", -24.0),
    ("operasyon çektiler", -24.0),
    ("manipulasyon", -20.0),
    ("manipülasyon", -20.0),
    ("enkaz", -20.0),
    ("stop olduk", -14.0),
    ("panik satis", -18.0),
    ("panik satış", -18.0),
]

_INSTITUTIONAL_BULL_TERMS: list[tuple[str, float]] = [
    ("ihale kazan", 26.0),
    ("yeni is iliskisi", 24.0),
    ("yeni iş ilişkisi", 24.0),
    ("rekor kar", 24.0),
    ("rekor kâr", 24.0),
    ("kapasite artisi", 20.0),
    ("kapasite artışı", 20.0),
    ("temettu verimi", 18.0),
    ("temettü verimi", 18.0),
    ("pay geri alim", 24.0),
    ("pay geri alım", 24.0),
    ("yabanci girisi", 22.0),
    ("yabancı girişi", 22.0),
    ("hedef fiyat artir", 20.0),
    ("hedef fiyat artır", 20.0),
    ("guclu nakit akisi", 18.0),
    ("güçlü nakit akışı", 18.0),
    ("yatirim tesvik", 18.0),
    ("yatırım teşvik", 18.0),
]

_INSTITUTIONAL_BEAR_TERMS: list[tuple[str, float]] = [
    ("vbts", -28.0),
    ("brut takas", -28.0),
    ("brüt takas", -28.0),
    ("kredili islem yasagi", -26.0),
    ("kredili işlem yasağı", -26.0),
    ("uretim durdurma", -28.0),
    ("üretim durdurma", -28.0),
    ("konkordato", -35.0),
    ("iflas", -40.0),
    ("zarar acikladi", -22.0),
    ("zarar açıkladı", -22.0),
    ("ceza kesildi", -20.0),
    ("vergi incelemesi", -18.0),
    ("hedef fiyat indir", -18.0),
]


@dataclass
class SentimentResult:
    symbol: str
    sentiment_score: float             # -100.0 to +100.0 composite
    sentiment_label: str               # "AŞIRI BOĞA", "BOĞA", "NÖTR", "AYI", "AŞIRI PANİK"
    buzz_volume: float                 # 0 to 100
    buzz_zscore: float                 # standardized buzz
    retail_fomo_score: float           # 0 to 100
    institutional_score: float         # -100 to +100
    divergence_type: str               # "BULLISH_DIVERGENCE", "BEARISH_EUPHORIA", "ALIGNED_BULL", "ALIGNED_BEAR", "NONE"
    divergence_label_tr: str
    divergence_strength: float         # 0 to 100
    sentiment_multiplier: float        # 0.85 to 1.15 multiplier for alpha engine
    top_keywords: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    as_of: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_text_sentiment(text: str) -> dict[str, Any]:
    """Analyze raw Turkish financial text for retail FOMO, panic, and institutional sentiment."""
    if not text:
        return {"fomo": 0.0, "panic": 0.0, "inst_bull": 0.0, "inst_bear": 0.0, "matches": []}

    clean = text.lower().replace("\n", " ")
    matches: list[str] = []
    fomo_score = 0.0
    panic_score = 0.0
    inst_bull = 0.0
    inst_bear = 0.0

    for term, weight in _RETAIL_FOMO_TERMS:
        if term in clean:
            fomo_score += weight
            matches.append(f"+FOMO:{term}")

    for term, weight in _RETAIL_PANIC_TERMS:
        if term in clean:
            panic_score += abs(weight)
            matches.append(f"-PANIC:{term}")

    for term, weight in _INSTITUTIONAL_BULL_TERMS:
        if term in clean:
            inst_bull += weight
            matches.append(f"+INST:{term}")

    for term, weight in _INSTITUTIONAL_BEAR_TERMS:
        if term in clean:
            inst_bear += abs(weight)
            matches.append(f"-INST:{term}")

    return {
        "fomo": min(100.0, fomo_score),
        "panic": min(100.0, panic_score),
        "inst_bull": min(100.0, inst_bull),
        "inst_bear": min(100.0, inst_bear),
        "matches": matches[:8],
    }


def compute_sentiment_divergence(
    price_chg_pct: float,
    composite_sentiment: float,
    retail_fomo: float,
    institutional_score: float,
    rvol: float = 1.0,
) -> tuple[str, str, float]:
    """Detect divergences between price movement and multi-channel sentiment.

    Types:
      - BULLISH_DIVERGENCE: Price is down or consolidating (-6% to +0.8%), but institutional &
        composite sentiment is strong (> +20.0). Smart money accumulating in silence.
      - BEARISH_EUPHORIA: Price is up (+4.5% or higher), retail FOMO is excessive (> 60.0),
        while institutional score is weak or negative (distribution into retail frenzy).
      - ALIGNED_BULL / ALIGNED_BEAR / NONE.
    """
    div_type = "NONE"
    div_label = "Duyarlılık Uyumlu"
    div_strength = 0.0

    # Bullish Divergence check
    if price_chg_pct <= 0.8 and composite_sentiment >= 22.0 and institutional_score >= 12.0:
        div_type = "BULLISH_DIVERGENCE"
        div_label = "Boğa Duyarlılık Sapması"
        # Strength based on gap between sentiment and suppressed price
        gap = composite_sentiment - (price_chg_pct * 4.0)
        div_strength = round(min(100.0, max(20.0, gap * 1.1 + (rvol - 1.0) * 15.0)), 1)

    # Bearish Euphoria Trap check
    elif price_chg_pct >= 4.0 and retail_fomo >= 55.0 and institutional_score <= 10.0:
        div_type = "BEARISH_EUPHORIA"
        div_label = "Öfori Tuzağı (Ayı Sapması)"
        gap = retail_fomo - institutional_score
        div_strength = round(min(100.0, max(25.0, gap * 0.95 + price_chg_pct * 3.0)), 1)

    elif composite_sentiment >= 30.0 and price_chg_pct > 1.0:
        div_type = "ALIGNED_BULL"
        div_label = "Pozitif Duyarlılık Teyidi"
        div_strength = round(min(100.0, composite_sentiment), 1)

    elif composite_sentiment <= -25.0 and price_chg_pct < -1.0:
        div_type = "ALIGNED_BEAR"
        div_label = "Negatif Baskı Teyidi"
        div_strength = round(min(100.0, abs(composite_sentiment)), 1)

    return div_type, div_label, div_strength


def analyze_stock_sentiment(
    symbol: str,
    price_chg_pct: float = 0.0,
    rvol: float = 1.0,
    kap_score: float = 0.0,
    headlines: list[str] | None = None,
    custom_texts: list[str] | None = None,
) -> SentimentResult:
    """Produce multi-channel financial sentiment analysis and divergence diagnostics for a BIST stock."""
    sym = str(symbol).upper().replace(".IS", "")
    corpus = " ".join((headlines or []) + (custom_texts or []))
    nlp = analyze_text_sentiment(corpus)

    # Institutional score blends text signals and confirmed KAP catalyst score
    inst_net = (nlp["inst_bull"] - nlp["inst_bear"]) * 0.55 + kap_score * 0.45
    inst_score = float(max(-100.0, min(100.0, round(inst_net, 1))))

    # Retail score (FOMO vs Panic)
    retail_net = nlp["fomo"] - nlp["panic"]
    retail_fomo = float(nlp["fomo"])

    # Buzz volume synthesis based on mentions + relative volume proxy
    n_matches = len(nlp["matches"])
    base_buzz = 35.0 + min(35.0, n_matches * 9.0) + min(30.0, max(0.0, (rvol - 1.0) * 25.0))
    buzz_vol = float(max(10.0, min(100.0, round(base_buzz, 1))))
    buzz_z = float(round((buzz_vol - 50.0) / 18.0, 2))

    # Multi-channel weighted composite sentiment: Institutional (50%), Retail (30%), Buzz Direction (20%)
    buzz_direction = 1.0 if (inst_score + retail_net) >= 0 else -1.0
    comp = (inst_score * 0.50) + (retail_net * 0.30) + (buzz_z * 10.0 * buzz_direction * 0.20)
    composite_sentiment = float(max(-100.0, min(100.0, round(comp, 1))))

    # Categorize label
    if composite_sentiment >= 45.0:
        label = "AŞIRI BOĞA"
    elif composite_sentiment >= 15.0:
        label = "BOĞA"
    elif composite_sentiment <= -45.0:
        label = "AŞIRI PANİK"
    elif composite_sentiment <= -15.0:
        label = "AYI"
    else:
        label = "NÖTR"

    # Divergence detection
    div_type, div_label, div_str = compute_sentiment_divergence(
        price_chg_pct=price_chg_pct,
        composite_sentiment=composite_sentiment,
        retail_fomo=retail_fomo,
        institutional_score=inst_score,
        rvol=rvol,
    )

    # Sentiment multiplier for Alpha Engine
    if div_type == "BULLISH_DIVERGENCE":
        multiplier = round(1.0 + min(0.15, div_str * 0.0015), 3)
    elif div_type == "BEARISH_EUPHORIA":
        multiplier = round(1.0 - min(0.15, div_str * 0.0015), 3)
    elif composite_sentiment >= 25.0:
        multiplier = 1.05
    elif composite_sentiment <= -25.0:
        multiplier = 0.92
    else:
        multiplier = 1.00

    signals: list[str] = []
    if div_type == "BULLISH_DIVERGENCE":
        signals.append(f"Boğa Duyarlılık Sapması: Fiyat yatay/düşükken kurumsal ilgi ve duyarlılık yükseliyor (Güç {div_str:.0f})")
    elif div_type == "BEARISH_EUPHORIA":
        signals.append(f"Aşırı Öfori Tuzağı: Fiyat zirvedeyken perakende FOMO aşırı yüksek (%{retail_fomo:.0f}), kurumsal destek zayıf")
    elif composite_sentiment >= 30.0:
        signals.append(f"Güçlü pozitif duyarlılık akışı (Skor +{composite_sentiment:.0f})")
    elif composite_sentiment <= -30.0:
        signals.append(f"Negatif algı ve satış baskısı (Skor {composite_sentiment:.0f})")

    now_trt = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT")
    return SentimentResult(
        symbol=sym,
        sentiment_score=composite_sentiment,
        sentiment_label=label,
        buzz_volume=buzz_vol,
        buzz_zscore=buzz_z,
        retail_fomo_score=retail_fomo,
        institutional_score=inst_score,
        divergence_type=div_type,
        divergence_label_tr=div_label,
        divergence_strength=div_str,
        sentiment_multiplier=multiplier,
        top_keywords=nlp["matches"],
        signals=signals,
        as_of=now_trt,
    )


def scan_market_sentiment(
    items: list[dict[str, Any]],
    min_divergence_strength: float = 20.0,
    limit: int = 50,
) -> dict[str, Any]:
    """Scan screener list and aggregate market sentiment & sentiment divergences."""
    results: list[dict[str, Any]] = []
    bull_divs: list[dict[str, Any]] = []
    bear_traps: list[dict[str, Any]] = []
    total_sentiment = 0.0

    for it in items:
        sym = str(it.get("symbol") or "")
        chg = float(it.get("change_pct") or 0.0)
        rvol = float(it.get("rvol") or 1.0)
        kap = float(it.get("kap_catalyst_score") or 0.0)
        res = analyze_stock_sentiment(sym, price_chg_pct=chg, rvol=rvol, kap_score=kap)
        d = res.to_dict()
        d["price"] = float(it.get("price") or 0.0)
        d["price_chg_pct"] = chg
        total_sentiment += res.sentiment_score
        results.append(d)

        if res.divergence_type == "BULLISH_DIVERGENCE" and res.divergence_strength >= min_divergence_strength:
            bull_divs.append(d)
        elif res.divergence_type == "BEARISH_EUPHORIA" and res.divergence_strength >= min_divergence_strength:
            bear_traps.append(d)

    n = max(1, len(results))
    mkt_sentiment_avg = round(total_sentiment / n, 1)
    bull_divs.sort(key=lambda x: x.get("divergence_strength", 0.0), reverse=True)
    bear_traps.sort(key=lambda x: x.get("divergence_strength", 0.0), reverse=True)
    results.sort(key=lambda x: abs(x.get("sentiment_score", 0.0)), reverse=True)

    now_trt = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT")
    return {
        "as_of": now_trt,
        "total_scanned": len(results),
        "market_sentiment_index": mkt_sentiment_avg,
        "bullish_divergences": bull_divs[:limit],
        "bearish_euphoria_traps": bear_traps[:limit],
        "top_sentiment_items": results[:limit],
    }
