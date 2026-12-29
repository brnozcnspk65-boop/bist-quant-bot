"""Deterministic XAI Signal Attribution Tree & Safe Turkish Natural-Language Hypothesis Lab (EPIC-22).

Guarantees:
  1. Exact Additivity: Attribution node contributions strictly sum to the target score
     (composite_score or alpha_score) within floating-point rounding precision.
  2. Honesty on Missing Data: Absent optional components (microstructure, sentiment, KAP,
     cross-sectional alpha, calibration) are explicitly marked available=False with 0.0
     contribution — never fabricated.
  3. Zero Code Execution Risk: Turkish natural-language hypothesis parsing uses a strict
     regex/token AST whitelist with zero eval/exec/compile/dynamic attribute access.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

ATTRIBUTION_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("technical", "Teknik İndikatör"),
    ("cross_sectional", "Kesitsel Faktör"),
    ("regime", "Piyasa Rejimi"),
    ("microstructure", "Mikro-Yapı / LOB"),
    ("sentiment", "Duyarlılık & Sapma"),
    ("kap_catalyst", "KAP Katalizörü"),
    ("calibration", "Karne Kalibrasyonu"),
)

_DEFAULT_PILLAR_WEIGHTS: dict[str, float] = {
    "trend": 0.30,
    "momentum": 0.25,
    "volume": 0.20,
    "structure": 0.15,
    "relative_strength": 0.10,
}
_MICROSTRUCTURE_WEIGHT = 0.15

_PILLAR_LABELS_TR: dict[str, str] = {
    "trend": "Trend",
    "momentum": "Momentum",
    "volume": "Hacim & Akış",
    "structure": "Piyasa Yapısı & D/D",
    "relative_strength": "Göreceli Güç (RS)",
    "microstructure": "Mikro-Yapı (LOB)",
}

_REGIME_SCORE_MAP: dict[str, float] = {
    "BULL": 5.0,
    "RISK_ON": 5.0,
    "CAUTION": 0.0,
    "NEUTRAL": 0.0,
    "SIDEWAYS": 0.0,
    "BEAR": -6.0,
    "RISK_OFF": -8.0,
    "HIGH_VOL": -4.0,
}


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return dict(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return {}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except Exception:
        return None
    if not math.isfinite(f):
        return None
    return f


def _build_node(
    key: str,
    label_tr: str,
    contribution: float,
    available: bool = True,
    raw_value: float | None = None,
    weight: float | None = None,
    detail_tr: str = "",
    children: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "label_tr": label_tr,
        "contribution": round(float(contribution), 4),
        "available": bool(available),
        "raw_value": round(float(raw_value), 4) if raw_value is not None else None,
        "weight": round(float(weight), 4) if weight is not None else None,
        "detail_tr": detail_tr,
        "children": children or [],
    }


def _summarize_attribution(symbol: str, target_score: float, nodes: list[dict[str, Any]], missing: list[str]) -> str:
    active = [n for n in nodes if n.get("available") and n.get("key") != "residual" and abs(float(n.get("contribution") or 0.0)) >= 0.01]
    pos = sorted([n for n in active if float(n["contribution"]) > 0], key=lambda x: float(x["contribution"]), reverse=True)
    neg = sorted([n for n in active if float(n["contribution"]) < 0], key=lambda x: float(x["contribution"]))
    parts: list[str] = [f"{symbol} toplam skor {target_score:+.2f}"]
    if pos:
        top_p = ", ".join(f"{n['label_tr']} ({n['contribution']:+.2f})" for n in pos[:2])
        parts.append(f"pozitif sürücüler: {top_p}")
    if neg:
        top_n = ", ".join(f"{n['label_tr']} ({n['contribution']:+.2f})" for n in neg[:2])
        parts.append(f"baskı unsurları: {top_n}")
    if missing:
        parts.append(f"eksik veri: {len(missing)} bileşen (sahte katkı eklenmedi)")
    return " | ".join(parts) + "."


def build_signal_attribution_tree(
    payload: dict[str, Any] | Any,
    regime: dict[str, Any] | Any | None = None,
    source_type: str | None = None,
) -> dict[str, Any]:
    """Decompose a SignalReport or AlphaEngine pick into an exact additive XAI attribution tree."""
    data = _to_plain_dict(payload)
    reg_dict = _to_plain_dict(regime) if regime is not None else {}
    symbol = str(data.get("symbol") or "UNKNOWN").upper()

    inferred_type = source_type
    if not inferred_type:
        if "pillars" in data and isinstance(data.get("pillars"), dict):
            inferred_type = "signal_report"
        else:
            inferred_type = "alpha_pick"

    if inferred_type == "signal_report":
        target_score = _safe_float(data.get("composite_score"))
        if target_score is None:
            target_score = _safe_float(data.get("alpha_score")) or 0.0
    else:
        target_score = _safe_float(data.get("alpha_score"))
        if target_score is None:
            target_score = _safe_float(data.get("composite_score")) or 0.0
    target_score = round(float(target_score), 4)

    nodes: list[dict[str, Any]] = []
    missing_components: list[str] = []

    if inferred_type == "signal_report":
        pillars_raw = data.get("pillars")
        pillars = _to_plain_dict(pillars_raw) if pillars_raw is not None else {}
        custom_w = data.get("weights") if isinstance(data.get("weights"), dict) else {}

        tech_children: list[dict[str, Any]] = []
        tech_sum = 0.0
        has_tech = False
        for pk, default_w in _DEFAULT_PILLAR_WEIGHTS.items():
            raw_v = _safe_float(pillars.get(pk))
            w_val = _safe_float(custom_w.get(pk))
            if w_val is None:
                w_val = _safe_float(custom_w.get(f"weight_{pk}"))
            eff_w = default_w if w_val is None else w_val
            if raw_v is not None:
                has_tech = True
                c_val = round(raw_v * eff_w, 4)
                tech_sum += c_val
                tech_children.append(
                    _build_node(
                        key=pk,
                        label_tr=_PILLAR_LABELS_TR.get(pk, pk),
                        contribution=c_val,
                        available=True,
                        raw_value=raw_v,
                        weight=eff_w,
                        detail_tr=f"{raw_v:+.1f} × {eff_w:.2f}",
                    )
                )
        if has_tech:
            nodes.append(
                _build_node(
                    key="technical",
                    label_tr="Teknik İndikatör",
                    contribution=round(tech_sum, 4),
                    available=True,
                    raw_value=round(tech_sum, 4),
                    weight=round(sum(_safe_float(c.get("weight")) or 0.0 for c in tech_children), 4),
                    detail_tr="5 temel teknik sütun ağırlıklı toplamı",
                    children=tech_children,
                )
            )
        else:
            missing_components.append("technical")
            nodes.append(_build_node("technical", "Teknik İndikatör", 0.0, available=False, detail_tr="Teknik sütun verisi yok"))

        # Cross-sectional factor (optional in SignalReport)
        ca_val = _safe_float(data.get("cross_alpha_score"))
        if ca_val is not None:
            ca_contrib = round((ca_val - 50.0) * 0.20, 4)
            nodes.append(_build_node("cross_sectional", "Kesitsel Faktör", ca_contrib, available=True, raw_value=ca_val, weight=0.20, detail_tr=f"Kesitsel Alfa {ca_val:.1f}/100"))
        else:
            missing_components.append("cross_sectional")
            nodes.append(_build_node("cross_sectional", "Kesitsel Faktör", 0.0, available=False, detail_tr="Kesitsel faktör verisi sağlanmadı"))

        # Regime context (only attributes when explicit regime_adjustment exists, else informational 0.0)
        reg_adj = _safe_float(data.get("regime_adjustment"))
        reg_state = str(data.get("regime_state") or reg_dict.get("state") or "").upper()
        if reg_adj is not None:
            nodes.append(_build_node("regime", "Piyasa Rejimi", round(reg_adj, 4), available=True, raw_value=reg_adj, detail_tr=f"Rejim: {reg_state or 'N/A'}"))
        elif reg_state:
            nodes.append(_build_node("regime", "Piyasa Rejimi", 0.0, available=True, raw_value=0.0, detail_tr=f"Rejim ({reg_state}) bağlam etiketi olarak kaydedildi"))
        else:
            missing_components.append("regime")
            nodes.append(_build_node("regime", "Piyasa Rejimi", 0.0, available=False, detail_tr="Rejim verisi yok"))

        # Microstructure pillar
        ms_pillar = _safe_float(pillars.get("microstructure"))
        ms_obj = data.get("microstructure") if isinstance(data.get("microstructure"), dict) else None
        ms_w = _safe_float(custom_w.get("microstructure")) or _MICROSTRUCTURE_WEIGHT
        if ms_pillar is not None:
            ms_contrib = round(ms_pillar * ms_w, 4)
            nodes.append(_build_node("microstructure", "Mikro-Yapı / LOB", ms_contrib, available=True, raw_value=ms_pillar, weight=ms_w, detail_tr=f"LOB/Likidite sütunu {ms_pillar:+.1f} × {ms_w:.2f}"))
        elif ms_obj is not None and _safe_float(ms_obj.get("score_adjustment")) is not None:
            ms_raw = float(ms_obj["score_adjustment"])
            ms_contrib = round(ms_raw * 15.0 * ms_w, 4)
            nodes.append(_build_node("microstructure", "Mikro-Yapı / LOB", ms_contrib, available=True, raw_value=ms_raw, weight=ms_w, detail_tr="Mikro-yapı proxy katkısı"))
        else:
            missing_components.append("microstructure")
            nodes.append(_build_node("microstructure", "Mikro-Yapı / LOB", 0.0, available=False, detail_tr="Mikro-yapı verisi yok"))

        # Sentiment (optional)
        sent = data.get("sentiment") or data.get("sentiment_analysis")
        if isinstance(sent, dict) and _safe_float(sent.get("sentiment_score")) is not None:
            s_contrib = _safe_float(data.get("sentiment_adjustment")) or 0.0
            s_sc = float(sent["sentiment_score"])
            nodes.append(_build_node("sentiment", "Duyarlılık & Sapma", round(s_contrib, 4), available=True, raw_value=s_sc, detail_tr=f"Skor {s_sc:+.0f}, Sapma {sent.get('divergence_type', 'NONE')}"))
        else:
            missing_components.append("sentiment")
            nodes.append(_build_node("sentiment", "Duyarlılık & Sapma", 0.0, available=False, detail_tr="Duyarlılık verisi yok"))

        # KAP catalyst (optional)
        kap = data.get("kap_catalysts")
        kap_sc = _safe_float(data.get("kap_catalyst_score"))
        if kap_sc is not None or (isinstance(kap, dict) and (kap.get("catalyst_score") is not None or kap.get("headlines") is not None)):
            eff_kap = kap_sc if kap_sc is not None else (_safe_float((kap or {}).get("catalyst_score")) or 0.0)
            k_contrib = _safe_float(data.get("kap_adjustment")) or 0.0
            nodes.append(_build_node("kap_catalyst", "KAP Katalizörü", round(k_contrib, 4), available=True, raw_value=eff_kap, detail_tr=f"KAP skoru {eff_kap:+.1f}"))
        else:
            missing_components.append("kap_catalyst")
            nodes.append(_build_node("kap_catalyst", "KAP Katalizörü", 0.0, available=False, detail_tr="KAP katalizör verisi yok"))

        # Calibration (optional)
        cal_adj = _safe_float(data.get("calibration_adjustment"))
        cal_mult = _safe_float(data.get("learn_mult"))
        if cal_adj is not None:
            nodes.append(_build_node("calibration", "Karne Kalibrasyonu", round(cal_adj, 4), available=True, raw_value=cal_mult, detail_tr="Dinamik Bayesçi karne ayarı"))
        else:
            missing_components.append("calibration")
            nodes.append(_build_node("calibration", "Karne Kalibrasyonu", 0.0, available=False, detail_tr="Kalibrasyon çarpanı yok"))
    else:
        # AlphaEngine pick deterministic decomposition across all 7 categories
        comp_sc = _safe_float(data.get("composite_score"))
        s1_sc = _safe_float(data.get("stage1_score"))
        if comp_sc is not None:
            tech_c = round(comp_sc * 0.45, 4)
            nodes.append(_build_node("technical", "Teknik İndikatör", tech_c, available=True, raw_value=comp_sc, weight=0.45, detail_tr=f"Bileşik teknik skor {comp_sc:+.1f} × 0.45"))
        elif s1_sc is not None:
            tech_c = round(s1_sc * 0.50, 4)
            nodes.append(_build_node("technical", "Teknik İndikatör", tech_c, available=True, raw_value=s1_sc, weight=0.50, detail_tr=f"Aşama-1 temel skor {s1_sc:+.1f} × 0.50"))
        else:
            missing_components.append("technical")
            nodes.append(_build_node("technical", "Teknik İndikatör", 0.0, available=False, detail_tr="Teknik skor verisi yok"))

        ca_sc = _safe_float(data.get("cross_alpha_score"))
        if ca_sc is not None:
            ca_c = round(ca_sc * 0.20, 4)
            nodes.append(_build_node("cross_sectional", "Kesitsel Faktör", ca_c, available=True, raw_value=ca_sc, weight=0.20, detail_tr=f"Kesitsel Alfa {ca_sc:.1f} × 0.20"))
        else:
            missing_components.append("cross_sectional")
            nodes.append(_build_node("cross_sectional", "Kesitsel Faktör", 0.0, available=False, detail_tr="Kesitsel alfa skoru yok"))

        reg_state = str(data.get("regime_state") or reg_dict.get("state") or "").upper()
        if reg_state:
            reg_c = round(_REGIME_SCORE_MAP.get(reg_state, 0.0), 4)
            nodes.append(_build_node("regime", "Piyasa Rejimi", reg_c, available=True, raw_value=reg_c, detail_tr=f"Piyasa rejimi: {reg_state}"))
        else:
            missing_components.append("regime")
            nodes.append(_build_node("regime", "Piyasa Rejimi", 0.0, available=False, detail_tr="Rejim verisi yok"))

        obi = _safe_float(data.get("obi_l5"))
        shock = str(data.get("liquidity_shock_severity") or "")
        if obi is not None or shock:
            ms_c = 0.0
            if obi is not None:
                if obi >= 0.65:
                    ms_c += 4.0
                elif obi <= -0.65:
                    ms_c -= 6.0
            if shock.upper() in ("HIGH", "CRITICAL"):
                ms_c -= 15.0
            nodes.append(_build_node("microstructure", "Mikro-Yapı / LOB", round(ms_c, 4), available=True, raw_value=obi, detail_tr=f"OBI {obi:+.2f}, Şok: {shock or 'NONE'}" if obi is not None else f"Likidite şoku: {shock}"))
        else:
            missing_components.append("microstructure")
            nodes.append(_build_node("microstructure", "Mikro-Yapı / LOB", 0.0, available=False, detail_tr="Mikro-yapı verisi yok"))

        sent = data.get("sentiment_analysis") or data.get("sentiment")
        if isinstance(sent, dict) and (_safe_float(sent.get("sentiment_score")) is not None or sent.get("divergence_type")):
            div_type = str(sent.get("divergence_type") or "NONE")
            div_str = _safe_float(sent.get("divergence_strength")) or 0.0
            s_sc = _safe_float(sent.get("sentiment_score")) or 0.0
            spread = _safe_float(sent.get("smart_vs_retail_spread")) or 0.0
            vel = _safe_float(sent.get("mention_velocity")) or 1.0
            inst_sc = _safe_float(sent.get("institutional_score")) or 0.0
            sent_c = 0.0
            if div_type == "BULLISH_DIVERGENCE":
                sent_c += 4.5 + min(3.0, div_str * 0.03)
            elif div_type == "BEARISH_EUPHORIA":
                sent_c -= 6.5 + min(3.0, div_str * 0.03)
            elif spread >= 30.0:
                sent_c += 2.0
            elif s_sc >= 35.0:
                sent_c += 2.0
            if vel >= 2.0 and inst_sc >= 10.0:
                sent_c += 1.5
            nodes.append(_build_node("sentiment", "Duyarlılık & Sapma", round(sent_c, 4), available=True, raw_value=s_sc, detail_tr=f"Skor {s_sc:+.0f}, Sapma {div_type}, Spread {spread:+.0f}"))
        else:
            missing_components.append("sentiment")
            nodes.append(_build_node("sentiment", "Duyarlılık & Sapma", 0.0, available=False, detail_tr="Duyarlılık analizi yok"))

        kap_sc = _safe_float(data.get("kap_catalyst_score"))
        arb_sc = _safe_float(data.get("kap_arbitrage_score"))
        drift_mom = str(data.get("kap_drift_momentum") or "")
        if kap_sc is not None or arb_sc is not None or drift_mom:
            eff_kap = kap_sc or 0.0
            eff_arb = arb_sc if arb_sc is not None else 50.0
            kap_c = 4.5 if (eff_kap >= 18.0 or eff_arb >= 68.0 or drift_mom == "BULLISH_DRIFT") else (round(max(-4.5, min(4.5, eff_kap * 0.15)), 4) if kap_sc is not None else 0.0)
            nodes.append(_build_node("kap_catalyst", "KAP Katalizörü", round(kap_c, 4), available=True, raw_value=eff_kap, detail_tr=f"KAP {eff_kap:+.1f}, Arbitraj {eff_arb:.0f}"))
        else:
            missing_components.append("kap_catalyst")
            nodes.append(_build_node("kap_catalyst", "KAP Katalizörü", 0.0, available=False, detail_tr="KAP katalizör verisi yok"))

        s_mult = _safe_float(data.get("setup_mult"))
        sec_mult = _safe_float(data.get("sector_mult"))
        l_mult = _safe_float(data.get("learn_mult"))
        if s_mult is not None or sec_mult is not None or l_mult is not None:
            eff_m = l_mult if l_mult is not None else max(0.70, min(1.30, (s_mult or 1.0) * (sec_mult or 1.0)))
            base_ref = sum(float(n["contribution"]) for n in nodes if n.get("available"))
            cal_c = round(base_ref * (eff_m - 1.0), 4)
            nodes.append(_build_node("calibration", "Karne Kalibrasyonu", cal_c, available=True, raw_value=eff_m, weight=round(eff_m, 4), detail_tr=f"Çarpan {eff_m:.3f}x (Setup {(s_mult or 1.0):.2f}x · Sektör {(sec_mult or 1.0):.2f}x)"))
        else:
            missing_components.append("calibration")
            nodes.append(_build_node("calibration", "Karne Kalibrasyonu", 0.0, available=False, detail_tr="Kalibrasyon verisi yok"))

    raw_sum = round(sum(float(n["contribution"]) for n in nodes), 4)
    residual = round(target_score - raw_sum, 4)
    if abs(residual) >= 0.0001:
        nodes.append(
            _build_node(
                key="residual",
                label_tr="Model Birleştirme / Kalıntı",
                contribution=residual,
                available=True,
                raw_value=residual,
                detail_tr="Klip / yuvarlama / Aşama-2 ML-EV birleştirme farkı",
            )
        )

    total_attributed = round(sum(float(n["contribution"]) for n in nodes), 4)
    reconciliation_error = round(target_score - total_attributed, 6)
    categories = {n["key"]: n["contribution"] for n in nodes}

    return {
        "symbol": symbol,
        "source_type": inferred_type,
        "target_score": target_score,
        "total_attributed": total_attributed,
        "reconciliation_error": reconciliation_error,
        "is_exact": abs(reconciliation_error) < 1e-4,
        "categories": categories,
        "nodes": nodes,
        "missing_components": missing_components,
        "summary_tr": _summarize_attribution(symbol, target_score, nodes, missing_components),
        "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT"),
    }


# ---------------- Safe Turkish Natural-Language Hypothesis Lab ----------------

_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"__", "Çift alt çizgi (__dunder__) ifadeleri yasaktır."),
    (r"\b(eval|exec|compile|import|open|getattr|setattr|delattr|globals|locals|vars|dir|input|breakpoint|system|popen|subprocess|lambda)\b", "Yasaklı kod/çalıştırma anahtar kelimesi tespit edildi."),
    (r"\b(drop|delete|truncate|alter|insert|update)\s+(table|from|into)", "Yasaklı SQL ifadesi tespit edildi."),
    (r";", "Noktalı virgül ile çoklu komut zincirleme yasaktır."),
    (r"\b(os|sys|shutil|pathlib|pickle|socket)\.", "Sistem modülü erişimi yasaktır."),
)

_FIELD_ALIASES: list[tuple[str, str]] = [
    ("cross_alpha_score", "cross_alpha_score"),
    ("kesitsel alfa", "cross_alpha_score"),
    ("kesitsel", "cross_alpha_score"),
    ("cross_alpha", "cross_alpha_score"),
    ("smart_vs_retail_spread", "smart_vs_retail_spread"),
    ("spread", "smart_vs_retail_spread"),
    ("sentiment_score", "sentiment_score"),
    ("duyarlilik", "sentiment_score"),
    ("duyarlılık", "sentiment_score"),
    ("sentiment", "sentiment_score"),
    ("kap_catalyst_score", "kap_catalyst_score"),
    ("kap skoru", "kap_catalyst_score"),
    ("kap", "kap_catalyst_score"),
    ("composite_score", "composite_score"),
    ("bileşik skor", "composite_score"),
    ("bilesik skor", "composite_score"),
    ("alpha_score", "alpha_score"),
    ("alfa skoru", "alpha_score"),
    ("skor", "composite_score"),
    ("score", "composite_score"),
    ("dividend_yield_pct", "dividend_yield_pct"),
    ("temettü", "dividend_yield_pct"),
    ("temettu", "dividend_yield_pct"),
    ("dividend", "dividend_yield_pct"),
    ("win_probability_pct", "win_probability_pct"),
    ("ml olasılık", "win_probability_pct"),
    ("ml olasilik", "win_probability_pct"),
    ("expected_value_pct", "expected_value_pct"),
    ("forward_return_pct", "forward_return_pct"),
    ("ileri getiri", "forward_return_pct"),
    ("perf_3m_pct", "perf_3m_pct"),
    ("3 aylık", "perf_3m_pct"),
    ("3ay", "perf_3m_pct"),
    ("perf_1m_pct", "perf_1m_pct"),
    ("1 aylık", "perf_1m_pct"),
    ("1ay", "perf_1m_pct"),
    ("change_pct", "change_pct"),
    ("değişim", "change_pct"),
    ("degisim", "change_pct"),
    ("getiri", "change_pct"),
    ("pe_ratio", "pe_ratio"),
    ("f/k", "pe_ratio"),
    ("fk", "pe_ratio"),
    ("pb_ratio", "pb_ratio"),
    ("pd/dd", "pb_ratio"),
    ("pddd", "pb_ratio"),
    ("roe_pct", "roe_pct"),
    ("roe", "roe_pct"),
    ("obi_l5", "obi_l5"),
    ("obi", "obi_l5"),
    ("rvol", "rvol"),
    ("hacim oranı", "rvol"),
    ("hacim", "rvol"),
    ("rsi", "rsi"),
    ("adx", "adx"),
    ("ev", "expected_value_pct"),
]

_SECTOR_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Bankacılık": ("banka", "bankacılık", "bankacilik"),
    "Havacılık": ("havacılık", "havacilik", "havayolu"),
    "Teknoloji": ("teknoloji", "yazılım", "yazilim", "bilişim"),
    "Savunma": ("savunma",),
    "Otomotiv": ("otomotiv", "oto"),
    "Holding": ("holding",),
    "Perakende": ("perakende", "market", "gıda", "gida"),
    "Demir": ("demir", "çelik", "celik", "metal"),
    "Enerji": ("enerji", "petrol", "rafineri"),
    "Kimya": ("kimya", "petrokimya"),
    "İletişim": ("iletişim", "iletisim", "telekom"),
    "GYO": ("gyo", "gayrimenkul"),
    "Çimento": ("çimento", "cimento", "inşaat"),
}

_OP_MAP: dict[str, str] = {
    ">=": ">=",
    "<=": "<=",
    ">": ">",
    "<": "<",
    "==": "==",
    "=": "==",
    "!=": "!=",
}


def _normalize_num(raw: str) -> float:
    return float(str(raw).strip().replace(",", "."))


def _build_field_regex(alias: str) -> str:
    esc = re.escape(alias)
    prefix = r"(?<![a-zA-Z0-9_çğıöşüÇĞİÖŞÜ])"
    suffix = r"(?![a-zA-Z0-9_çğıöşüÇĞİÖŞÜ])"
    return f"{prefix}{esc}{suffix}"


def parse_hypothesis_query(query: str) -> dict[str, Any]:
    """Parse a Turkish natural-language quant hypothesis safely with zero eval/exec."""
    raw_q = str(query or "").strip()
    if not raw_q:
        return {
            "safe": False,
            "query": raw_q,
            "conditions": [],
            "target_metric": "change_pct",
            "sector_filter": None,
            "rejected_reason": "Boş hipotez sorgusu.",
            "explanation_tr": "Lütfen test edilecek bir koşul girin (ör. 'RSI < 40 ve RVOL > 1.5').",
            "parser": "deterministic_ast_v1",
        }
    if len(raw_q) > 400:
        return {
            "safe": False,
            "query": raw_q[:400],
            "conditions": [],
            "target_metric": "change_pct",
            "sector_filter": None,
            "rejected_reason": "Hipotez sorgusu çok uzun (maksimum 400 karakter).",
            "explanation_tr": "Güvenlik sınırı nedeniyle 400 karakter üzeri sorgular reddedilir.",
            "parser": "deterministic_ast_v1",
        }

    low = raw_q.lower()
    for pat, reason in _FORBIDDEN_PATTERNS:
        if re.search(pat, low):
            return {
                "safe": False,
                "query": raw_q,
                "conditions": [],
                "target_metric": "change_pct",
                "sector_filter": None,
                "rejected_reason": reason,
                "explanation_tr": f"Güvenlik reddi: {reason}",
                "parser": "deterministic_ast_v1",
            }

    sector_filter: str | None = None
    for sec_name, kws in _SECTOR_KEYWORDS.items():
        if any(kw in low for kw in kws):
            sector_filter = sec_name
            break

    conditions: list[dict[str, Any]] = []
    seen_conds: set[tuple[str, str, float]] = set()

    def _add_cond(field: str, op: str, val: float) -> None:
        key = (field, op, round(val, 6))
        if key not in seen_conds:
            seen_conds.add(key)
            conditions.append({"field": field, "op": op, "value": round(val, 6)})

    # Keep track of matched character spans so shorter aliases do not duplicate longer ones
    matched_spans: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(not (span[1] <= s or span[0] >= e) for s, e in matched_spans)

    num_pat = r"(-?\d+(?:[.,]\d+)?)"

    for alias, field in _FIELD_ALIASES:
        f_rx = _build_field_regex(alias)
        # 1. Range: 'RSI 30 ile 50 arasında' or 'RSI 30-50 arasında'
        rx_range = re.compile(rf"{f_rx}\s*%?\s*{num_pat}\s*(?:ile|-)\s*%?\s*{num_pat}\s*aras[ıi]nda")
        for m in rx_range.finditer(low):
            if _overlaps(m.span()):
                continue
            lo_v, hi_v = _normalize_num(m.group(1)), _normalize_num(m.group(2))
            if lo_v > hi_v:
                lo_v, hi_v = hi_v, lo_v
            _add_cond(field, ">=", lo_v)
            _add_cond(field, "<=", hi_v)
            matched_spans.append(m.span())

        # 2. Symbolic comparison: 'RSI < 40', 'RVOL >= 1.5'
        rx_sym = re.compile(rf"{f_rx}\s*(>=|<=|!=|==|>|<|=)\s*%?\s*{num_pat}")
        for m in rx_sym.finditer(low):
            if _overlaps(m.span()):
                continue
            op = _OP_MAP[m.group(1)]
            _add_cond(field, op, _normalize_num(m.group(2)))
            matched_spans.append(m.span())

        # 3. Turkish suffix comparison: 'F/K 10 altı', 'ROE %20 üstü', 'RVOL 1.5 üzeri'
        rx_tr_max = re.compile(rf"{f_rx}\s*%?\s*{num_pat}\s*(?:ve\s*)?(?:alt[ıi]nda|alt[ıi]|k[üu][çc][üu]k|en\s*fazla)")
        for m in rx_tr_max.finditer(low):
            if _overlaps(m.span()):
                continue
            _add_cond(field, "<=", _normalize_num(m.group(1)))
            matched_spans.append(m.span())

        rx_tr_min = re.compile(rf"{f_rx}\s*%?\s*{num_pat}\s*(?:ve\s*)?(?:[üu]st[üu]nde|[üu]st[üu]|[üu]zerinde|[üu]zeri|b[üu]y[üu]k)")
        for m in rx_tr_min.finditer(low):
            if _overlaps(m.span()):
                continue
            _add_cond(field, ">=", _normalize_num(m.group(1)))
            matched_spans.append(m.span())

        # 4. Turkish prefix comparison: 'en az 20', 'en fazla 10'
        rx_tr_pre_min = re.compile(rf"{f_rx}\s*en\s*az\s*%?\s*{num_pat}")
        for m in rx_tr_pre_min.finditer(low):
            if _overlaps(m.span()):
                continue
            _add_cond(field, ">=", _normalize_num(m.group(1)))
            matched_spans.append(m.span())

        rx_tr_pre_max = re.compile(rf"{f_rx}\s*en\s*fazla\s*%?\s*{num_pat}")
        for m in rx_tr_pre_max.finditer(low):
            if _overlaps(m.span()):
                continue
            _add_cond(field, "<=", _normalize_num(m.group(1)))
            matched_spans.append(m.span())

    target_metric = "change_pct"
    if "ileri getiri" in low or "forward" in low:
        target_metric = "forward_return_pct"
    elif "3 aylık" in low or "3ay" in low:
        target_metric = "perf_3m_pct"
    elif "1 aylık" in low or "1ay" in low:
        target_metric = "perf_1m_pct"
    elif "beklenen değer" in low or "beklenen deger" in low:
        target_metric = "expected_value_pct"

    parts: list[str] = []
    if sector_filter:
        parts.append(f"Sektör={sector_filter}")
    for c in conditions:
        parts.append(f"{c['field']} {c['op']} {c['value']}")
    explanation = " VE ".join(parts) if parts else "Ayrıştırılabilir sayısal koşul veya sektör filtresi bulunamadı."

    return {
        "safe": True,
        "query": raw_q,
        "conditions": conditions,
        "target_metric": target_metric,
        "sector_filter": sector_filter,
        "rejected_reason": None,
        "explanation_tr": explanation,
        "parser": "deterministic_ast_v1",
    }


def _eval_condition(value: float, op: str, threshold: float) -> bool:
    if op == ">":
        return value > threshold
    if op == ">=":
        return value >= threshold
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    if op == "==":
        return abs(value - threshold) <= 1e-9
    if op == "!=":
        return abs(value - threshold) > 1e-9
    return False


def _get_record_metric(rec: dict[str, Any], field: str) -> float | None:
    if field in rec:
        val = _safe_float(rec.get(field))
        if val is not None:
            return val
    for nested_key in ("indicators", "fundamentals", "sentiment_analysis", "sentiment"):
        sub = rec.get(nested_key)
        if isinstance(sub, dict) and field in sub:
            val = _safe_float(sub.get(field))
            if val is not None:
                return val
    if field == "composite_score":
        return _safe_float(rec.get("alpha_score"))
    if field == "alpha_score":
        return _safe_float(rec.get("composite_score"))
    return None


def _approx_two_sided_p_value(t_stat: float, df: float) -> float:
    abs_t = abs(t_stat)
    if not math.isfinite(abs_t):
        return 0.0
    if df <= 0:
        return 1.0
    try:
        from scipy.stats import t as _student_t  # type: ignore

        return float(max(0.0, min(1.0, 2.0 * _student_t.sf(abs_t, df))))
    except Exception:
        pass
    # Pure-Python normal approximation with small-sample degrees-of-freedom adjustment
    if df >= 2.0:
        z = abs_t * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + (abs_t * abs_t) / (2.0 * df))
    else:
        z = abs_t
    return float(max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0)))))


def _resolve_target_metric(records: list[dict[str, Any]], requested: str | None) -> str:
    if requested:
        return str(requested).strip()
    for cand in ("forward_return_pct", "perf_1m_pct", "change_pct", "expected_value_pct", "composite_score"):
        available = sum(1 for r in records if _get_record_metric(r, cand) is not None)
        if available >= 3:
            return cand
    return "change_pct"


def run_hypothesis_lab(
    query: str,
    records: list[dict[str, Any]],
    target_metric: str | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Parse and statistically evaluate a Turkish natural-language hypothesis across records."""
    parsed = parse_hypothesis_query(query)
    if not parsed["safe"]:
        return {
            "safe": False,
            "parsed": parsed,
            "target_metric": target_metric or parsed["target_metric"],
            "verdict": "REJECTED",
            "verdict_tr": f"Güvenlik reddi: {parsed['rejected_reason']}",
            "n_total": len(records or []),
            "n_match": 0,
            "n_control": 0,
            "match_rate_pct": 0.0,
            "mean_match": None,
            "mean_control": None,
            "median_match": None,
            "median_control": None,
            "mean_diff": None,
            "welch_t": None,
            "p_value_approx": None,
            "cohens_d": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "win_rate_match_pct": None,
            "win_rate_control_pct": None,
            "sample_matches": [],
        }

    conditions = parsed["conditions"]
    sector_filter = parsed["sector_filter"]
    if not conditions and not sector_filter:
        return {
            "safe": True,
            "parsed": parsed,
            "target_metric": target_metric or parsed["target_metric"],
            "verdict": "INVALID_QUERY",
            "verdict_tr": "Hipotezde ayrıştırılabilir koşul bulunamadı. Örnek: 'RSI < 40 ve RVOL > 1.5'.",
            "n_total": len(records or []),
            "n_match": 0,
            "n_control": 0,
            "match_rate_pct": 0.0,
            "mean_match": None,
            "mean_control": None,
            "median_match": None,
            "median_control": None,
            "mean_diff": None,
            "welch_t": None,
            "p_value_approx": None,
            "cohens_d": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "win_rate_match_pct": None,
            "win_rate_control_pct": None,
            "sample_matches": [],
        }

    eff_target = _resolve_target_metric(records, target_metric or (parsed["target_metric"] if parsed["target_metric"] != "change_pct" else None))

    match_vals: list[float] = []
    ctrl_vals: list[float] = []
    sample_matches: list[dict[str, Any]] = []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        t_val = _get_record_metric(rec, eff_target)
        if t_val is None:
            continue
        matched = True
        if sector_filter:
            rec_sec = str(rec.get("sector") or "").lower()
            if sector_filter.lower() not in rec_sec and not any(kw in rec_sec for kw in _SECTOR_KEYWORDS.get(sector_filter, ())):
                matched = False
        if matched:
            for cond in conditions:
                f_val = _get_record_metric(rec, cond["field"])
                if f_val is None or not _eval_condition(f_val, cond["op"], float(cond["value"])):
                    matched = False
                    break
        if matched:
            match_vals.append(t_val)
            if len(sample_matches) < 10:
                sample_matches.append(
                    {
                        "symbol": str(rec.get("symbol") or ""),
                        "sector": str(rec.get("sector") or ""),
                        eff_target: round(t_val, 4),
                    }
                )
        else:
            ctrl_vals.append(t_val)

    n_match = len(match_vals)
    n_ctrl = len(ctrl_vals)
    n_total = n_match + n_ctrl
    match_rate = round((n_match / n_total) * 100.0, 2) if n_total > 0 else 0.0

    if n_match < 2 or n_ctrl < 2:
        return {
            "safe": True,
            "parsed": parsed,
            "target_metric": eff_target,
            "verdict": "INSUFFICIENT_DATA",
            "verdict_tr": f"Yetersiz örneklem (eşleşen={n_match}, kontrol={n_ctrl}); istatistiksel test için her grupta en az 2 kayıt gerekir.",
            "n_total": n_total,
            "n_match": n_match,
            "n_control": n_ctrl,
            "match_rate_pct": match_rate,
            "mean_match": round(statistics.fmean(match_vals), 4) if n_match else None,
            "mean_control": round(statistics.fmean(ctrl_vals), 4) if n_ctrl else None,
            "median_match": round(statistics.median(match_vals), 4) if n_match else None,
            "median_control": round(statistics.median(ctrl_vals), 4) if n_ctrl else None,
            "mean_diff": None,
            "welch_t": None,
            "p_value_approx": None,
            "cohens_d": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "win_rate_match_pct": round(100.0 * sum(1 for v in match_vals if v > 0) / n_match, 2) if n_match else None,
            "win_rate_control_pct": round(100.0 * sum(1 for v in ctrl_vals if v > 0) / n_ctrl, 2) if n_ctrl else None,
            "sample_matches": sample_matches,
        }

    mean_m = statistics.fmean(match_vals)
    mean_c = statistics.fmean(ctrl_vals)
    med_m = statistics.median(match_vals)
    med_c = statistics.median(ctrl_vals)
    var_m = statistics.variance(match_vals)
    var_c = statistics.variance(ctrl_vals)
    diff = mean_m - mean_c
    se = math.sqrt((var_m / n_match) + (var_c / n_ctrl))

    if se > 1e-12:
        t_stat = diff / se
        num_df = ((var_m / n_match) + (var_c / n_ctrl)) ** 2
        den_df = ((var_m / n_match) ** 2) / (n_match - 1) + ((var_c / n_ctrl) ** 2) / (n_ctrl - 1)
        df = num_df / den_df if den_df > 1e-12 else float(n_match + n_ctrl - 2)
        p_val = _approx_two_sided_p_value(t_stat, df)
        ci_low = diff - 1.96 * se
        ci_high = diff + 1.96 * se
    else:
        t_stat = 0.0 if abs(diff) <= 1e-12 else (99.0 if diff > 0 else -99.0)
        p_val = 1.0 if abs(diff) <= 1e-12 else 0.0
        ci_low = diff
        ci_high = diff

    pooled_var = (((n_match - 1) * var_m) + ((n_ctrl - 1) * var_c)) / max(1, (n_match + n_ctrl - 2))
    pooled_sd = math.sqrt(max(0.0, pooled_var))
    cohens_d = (diff / pooled_sd) if pooled_sd > 1e-12 else 0.0

    wr_m = 100.0 * sum(1 for v in match_vals if v > 0) / n_match
    wr_c = 100.0 * sum(1 for v in ctrl_vals if v > 0) / n_ctrl

    if p_val <= alpha and diff > 0:
        verdict = "SUPPORTED"
        verdict_tr = f"Hipotez istatistiksel olarak destekleniyor (fark {diff:+.2f}, p={p_val:.4f}, d={cohens_d:+.2f})."
    elif p_val <= alpha and diff < 0:
        verdict = "REFUTED"
        verdict_tr = f"Hipotez ters yönde anlamlı çıktı (fark {diff:+.2f}, p={p_val:.4f}, d={cohens_d:+.2f})."
    else:
        verdict = "INCONCLUSIVE"
        verdict_tr = f"Fark istatistiksel olarak anlamlı değil (fark {diff:+.2f}, p={p_val:.4f} > {alpha})."

    return {
        "safe": True,
        "parsed": parsed,
        "target_metric": eff_target,
        "verdict": verdict,
        "verdict_tr": verdict_tr,
        "n_total": n_total,
        "n_match": n_match,
        "n_control": n_ctrl,
        "match_rate_pct": match_rate,
        "mean_match": round(mean_m, 4),
        "mean_control": round(mean_c, 4),
        "median_match": round(med_m, 4),
        "median_control": round(med_c, 4),
        "mean_diff": round(diff, 4),
        "welch_t": round(t_stat, 4),
        "p_value_approx": round(p_val, 6),
        "cohens_d": round(cohens_d, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "win_rate_match_pct": round(wr_m, 2),
        "win_rate_control_pct": round(wr_c, 2),
        "sample_matches": sample_matches,
    }
