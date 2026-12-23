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
    ("to the moon", 22.0),
    ("short squeeze", 20.0),
    ("breakout", 16.0),
    ("bullish", 15.0),
    ("moonshot", 20.0),
    ("fomo", 18.0),
    ("yolo", 18.0),
    ("all in", 16.0),
]

_RETAIL_PANIC_TERMS: list[tuple[str, float]] = [
    ("taban", -22.0),
    ("cakildi", -20.0),
    ("çakıldı", -20.0),
    ("battik", -25.0),
    ("battık", -25.0),
    ("bittik", -24.0),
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
    ("panic sell", -20.0),
    ("bearish", -16.0),
    ("crash", -22.0),
    ("dump", -18.0),
    ("bagholder", -18.0),
    ("capitulation", -22.0),
    ("rug pull", -24.0),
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
    ("sozlesme imzala", 22.0),
    ("sözleşme imzala", 22.0),
    ("earnings beat", 24.0),
    ("record profit", 24.0),
    ("guidance raise", 22.0),
    ("buyback", 24.0),
    ("dividend hike", 20.0),
    ("institutional buying", 22.0),
    ("contract win", 24.0),
    ("upgrade", 18.0),
    ("strong cash flow", 18.0),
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
    ("downgrade", -20.0),
    ("guidance cut", -22.0),
    ("miss estimates", -20.0),
    ("bankruptcy", -40.0),
    ("delisting", -35.0),
    ("trading halt", -28.0),
    ("margin call", -24.0),
    ("regulatory fine", -20.0),
    ("debt restructuring", -24.0),
]

_EN_TERM_SET: set[str] = {
    "to the moon", "short squeeze", "breakout", "bullish", "moonshot", "fomo", "yolo", "all in",
    "panic sell", "bearish", "crash", "dump", "bagholder", "capitulation", "rug pull",
    "earnings beat", "record profit", "guidance raise", "buyback", "dividend hike",
    "institutional buying", "contract win", "upgrade", "strong cash flow",
    "downgrade", "guidance cut", "miss estimates", "bankruptcy", "delisting",
    "trading halt", "margin call", "regulatory fine", "debt restructuring",
}


def _term_in_text(term: str, clean: str) -> bool:
    if term in _EN_TERM_SET or (term.isascii() and " " not in term and len(term) <= 6):
        return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", clean) is not None
    return term in clean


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
    retail_panic_score: float = 0.0
    retail_polarity: float = 0.0       # -100.0 to +100.0 (FOMO - Panic)
    sentiment_momentum: float = 0.0    # -100.0 to +100.0 buzz-weighted velocity
    divergence_action_tr: str = "Nötr"
    sentiment_regime: str = "NEUTRAL"  # "SMART_MONEY_ACCUMULATION", "EUPHORIA_TRAP", "RISK_ON", "CAPITULATION", "NEUTRAL"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_sentiment_momentum(
    composite_sentiment: float,
    buzz_zscore: float,
    price_chg_pct: float = 0.0,
    rvol: float = 1.0,
) -> float:
    """Compute bounded social & news sentiment momentum velocity (-100 to +100)."""
    buzz_amp = 0.75 + max(0.0, min(1.5, buzz_zscore + 0.6)) * 0.45
    vol_amp = 0.80 + max(0.0, min(1.2, (rvol - 0.8) * 0.6))
    raw = composite_sentiment * buzz_amp * vol_amp + (price_chg_pct * 1.4)
    return float(max(-100.0, min(100.0, round(raw, 1))))


def compute_sentiment_ml_features(
    sentiment_data: dict[str, Any] | SentimentResult | None,
) -> dict[str, float]:
    """Convert sentiment diagnostics into normalized bounded features for ML meta-labeling."""
    if sentiment_data is None:
        return {
            "sent_polarity": 0.0,
            "sent_momentum": 0.0,
            "sent_div_flag": 0.0,
            "sent_euphoria_risk": 0.0,
            "sent_retail_inst_gap": 0.0,
        }
    d = sentiment_data.to_dict() if isinstance(sentiment_data, SentimentResult) else dict(sentiment_data)
    score = float(d.get("sentiment_score") or 0.0)
    mom = float(d.get("sentiment_momentum") or score * 0.8)
    fomo = float(d.get("retail_fomo_score") or 0.0)
    inst = float(d.get("institutional_score") or 0.0)
    div_t = str(d.get("divergence_type") or "NONE")
    div_str = float(d.get("divergence_strength") or 0.0) / 100.0

    div_flag = 0.0
    euphoria_risk = 0.0
    if div_t == "BULLISH_DIVERGENCE":
        div_flag = round(max(0.25, div_str), 3)
    elif div_t == "BEARISH_EUPHORIA":
        div_flag = round(-max(0.25, div_str), 3)
        euphoria_risk = round(min(1.0, max(0.3, div_str)), 3)
    elif div_t == "ALIGNED_BULL":
        div_flag = round(min(0.6, div_str * 0.5), 3)
    elif div_t == "ALIGNED_BEAR":
        div_flag = round(-min(0.6, div_str * 0.5), 3)
    if fomo >= 65.0 and inst <= 5.0:
        euphoria_risk = round(max(euphoria_risk, min(1.0, (fomo - inst) / 100.0)), 3)

    return {
        "sent_polarity": round(max(-1.0, min(1.0, score / 100.0)), 3),
        "sent_momentum": round(max(-1.0, min(1.0, mom / 100.0)), 3),
        "sent_div_flag": div_flag,
        "sent_euphoria_risk": euphoria_risk,
        "sent_retail_inst_gap": round(max(-1.0, min(1.0, (fomo - max(0.0, inst)) / 100.0)), 3),
    }


def analyze_text_sentiment(text: str) -> dict[str, Any]:
    """Analyze raw Turkish/English financial text for retail FOMO, panic, and institutional sentiment."""
    if not text:
        return {
            "fomo": 0.0,
            "panic": 0.0,
            "inst_bull": 0.0,
            "inst_bear": 0.0,
            "retail_polarity": 0.0,
            "inst_polarity": 0.0,
            "lang_hits_tr": 0,
            "lang_hits_en": 0,
            "matches": [],
        }

    clean = text.lower().replace("\n", " ")
    matches: list[str] = []
    fomo_score = 0.0
    panic_score = 0.0
    inst_bull = 0.0
    inst_bear = 0.0
    lang_hits_tr = 0
    lang_hits_en = 0

    for term, weight in _RETAIL_FOMO_TERMS:
        if _term_in_text(term, clean):
            fomo_score += weight
            matches.append(f"+FOMO:{term}")
            if term in _EN_TERM_SET:
                lang_hits_en += 1
            else:
                lang_hits_tr += 1

    for term, weight in _RETAIL_PANIC_TERMS:
        if _term_in_text(term, clean):
            panic_score += abs(weight)
            matches.append(f"-PANIC:{term}")
            if term in _EN_TERM_SET:
                lang_hits_en += 1
            else:
                lang_hits_tr += 1

    for term, weight in _INSTITUTIONAL_BULL_TERMS:
        if _term_in_text(term, clean):
            inst_bull += weight
            matches.append(f"+INST:{term}")
            if term in _EN_TERM_SET:
                lang_hits_en += 1
            else:
                lang_hits_tr += 1

    for term, weight in _INSTITUTIONAL_BEAR_TERMS:
        if _term_in_text(term, clean):
            inst_bear += abs(weight)
            matches.append(f"-INST:{term}")
            if term in _EN_TERM_SET:
                lang_hits_en += 1
            else:
                lang_hits_tr += 1

    fomo_c = min(100.0, fomo_score)
    panic_c = min(100.0, panic_score)
    ib_c = min(100.0, inst_bull)
    ibr_c = min(100.0, inst_bear)
    return {
        "fomo": fomo_c,
        "panic": panic_c,
        "inst_bull": ib_c,
        "inst_bear": ibr_c,
        "retail_polarity": round(max(-100.0, min(100.0, fomo_c - panic_c)), 1),
        "inst_polarity": round(max(-100.0, min(100.0, ib_c - ibr_c)), 1),
        "lang_hits_tr": lang_hits_tr,
        "lang_hits_en": lang_hits_en,
        "matches": matches[:10],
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
    retail_panic = float(nlp["panic"])
    retail_net = float(nlp["fomo"]) - retail_panic
    retail_fomo = float(nlp["fomo"])
    retail_polarity = round(max(-100.0, min(100.0, retail_net)), 1)

    # Buzz volume synthesis based on mentions + relative volume proxy
    n_matches = len(nlp["matches"])
    base_buzz = 35.0 + min(35.0, n_matches * 9.0) + min(30.0, max(0.0, (rvol - 1.0) * 25.0))
    buzz_vol = float(max(10.0, min(100.0, round(base_buzz, 1))))
    buzz_z = float(round((buzz_vol - 50.0) / 18.0, 2))

    # Multi-channel weighted composite sentiment: Institutional (50%), Retail (30%), Buzz Direction (20%)
    buzz_direction = 1.0 if (inst_score + retail_net) >= 0 else -1.0
    comp = (inst_score * 0.50) + (retail_net * 0.30) + (buzz_z * 10.0 * buzz_direction * 0.20)
    composite_sentiment = float(max(-100.0, min(100.0, round(comp, 1))))
    sent_momentum = compute_sentiment_momentum(
        composite_sentiment=composite_sentiment,
        buzz_zscore=buzz_z,
        price_chg_pct=price_chg_pct,
        rvol=rvol,
    )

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

    if div_type == "BULLISH_DIVERGENCE":
        sent_regime = "SMART_MONEY_ACCUMULATION"
        div_action = "Kademeli Birikim İzlemesi"
    elif div_type == "BEARISH_EUPHORIA":
        sent_regime = "EUPHORIA_TRAP"
        div_action = "Kâr Realizasyonu / FOMO Uyarısı"
    elif composite_sentiment <= -35.0 or retail_panic >= 55.0:
        sent_regime = "CAPITULATION"
        div_action = "Panik Baskısı — Dönüş Teyidi Bekle"
    elif composite_sentiment >= 25.0 and inst_score >= 15.0:
        sent_regime = "RISK_ON"
        div_action = "Kurumsal Destekli Momentum"
    else:
        sent_regime = "NEUTRAL"
        div_action = "Nötr"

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
        signals.append(f"Güçlü pozitif duyarlılık akışı (Skor +{composite_sentiment:.0f}, Momentum {sent_momentum:+.0f})")
    elif composite_sentiment <= -30.0:
        signals.append(f"Negatif algı ve satış baskısı (Skor {composite_sentiment:.0f}, Momentum {sent_momentum:+.0f})")
    if abs(retail_polarity - inst_score) >= 35.0 and div_type == "NONE":
        signals.append(f"Perakende/Kurumsal ayrışma yüksek (Perakende {retail_polarity:+.0f} vs Kurumsal {inst_score:+.0f})")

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
        retail_panic_score=retail_panic,
        retail_polarity=retail_polarity,
        sentiment_momentum=sent_momentum,
        divergence_action_tr=div_action,
        sentiment_regime=sent_regime,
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
    total_fomo = 0.0
    total_inst = 0.0
    total_momentum = 0.0

    for it in items:
        sym = str(it.get("symbol") or "")
        chg = float(it.get("change_pct") or 0.0)
        rvol = float(it.get("rvol") or 1.0)
        kap = float(it.get("kap_catalyst_score") or 0.0)
        raw_heads = it.get("headlines") or it.get("kap_headlines")
        heads = [str(h.get("title") if isinstance(h, dict) else h) for h in raw_heads] if isinstance(raw_heads, list) else None
        res = analyze_stock_sentiment(sym, price_chg_pct=chg, rvol=rvol, kap_score=kap, headlines=heads)
        d = res.to_dict()
        d["price"] = float(it.get("price") or 0.0)
        d["price_chg_pct"] = chg
        total_sentiment += res.sentiment_score
        total_fomo += res.retail_fomo_score
        total_inst += res.institutional_score
        total_momentum += res.sentiment_momentum
        results.append(d)

        if res.divergence_type == "BULLISH_DIVERGENCE" and res.divergence_strength >= min_divergence_strength:
            bull_divs.append(d)
        elif res.divergence_type == "BEARISH_EUPHORIA" and res.divergence_strength >= min_divergence_strength:
            bear_traps.append(d)

    n = max(1, len(results))
    mkt_sentiment_avg = round(total_sentiment / n, 1)
    avg_fomo = round(total_fomo / n, 1)
    avg_inst = round(total_inst / n, 1)
    avg_momentum = round(total_momentum / n, 1)
    if mkt_sentiment_avg >= 25.0:
        mkt_label = "BOĞA"
        mkt_regime = "RISK_ON"
    elif mkt_sentiment_avg <= -25.0:
        mkt_label = "AYI / PANİK"
        mkt_regime = "CAPITULATION"
    elif len(bear_traps) > len(bull_divs) and len(bear_traps) >= 3:
        mkt_label = "ÖFORİ RİSKİ"
        mkt_regime = "EUPHORIA_TRAP"
    elif len(bull_divs) > len(bear_traps) and len(bull_divs) >= 2:
        mkt_label = "BİRİKİM"
        mkt_regime = "SMART_MONEY_ACCUMULATION"
    else:
        mkt_label = "DENGELİ / NÖTR"
        mkt_regime = "NEUTRAL"

    bull_divs.sort(key=lambda x: x.get("divergence_strength", 0.0), reverse=True)
    bear_traps.sort(key=lambda x: x.get("divergence_strength", 0.0), reverse=True)
    results.sort(key=lambda x: abs(x.get("sentiment_score", 0.0)), reverse=True)

    now_trt = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT")
    return {
        "as_of": now_trt,
        "total_scanned": len(results),
        "market_sentiment_index": mkt_sentiment_avg,
        "market_sentiment_label": mkt_label,
        "market_regime": mkt_regime,
        "avg_retail_fomo": avg_fomo,
        "avg_institutional_score": avg_inst,
        "sentiment_momentum_avg": avg_momentum,
        "bullish_divergence_count": len(bull_divs),
        "bearish_euphoria_count": len(bear_traps),
        "bullish_divergences": bull_divs[:limit],
        "bearish_euphoria_traps": bear_traps[:limit],
        "top_sentiment_items": results[:limit],
    }
