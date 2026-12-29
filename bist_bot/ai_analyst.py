"""AI BIST Stock Analyst (Gemini LLM + Deterministic Quant Brief) & Natural-Language Custom Screener (v5.0)."""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from bist_bot.analytics.explainability import build_signal_attribution_tree, run_hypothesis_lab


def is_gemini_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def get_ai_engine_label() -> str:
    if not is_gemini_configured():
        return "Quant AI Analist Motoru"
    m = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    return "Gemini 4 Hydrogen (High) + Quant Engine" if m == "gemini-4-hydrogen" else f"Gemini ({m}) + Quant Engine"


def generate_ai_portfolio_doctor_brief(doctor_res: dict[str, Any]) -> dict[str, Any]:
    """Enrich Portföy Doktoru outputs with lot-level actions and sector rebalance notes."""
    rebalance = doctor_res.get("rebalance_plan") or {}
    actions = rebalance.get("actions") or []
    rebalance_notes = []
    for act in actions:
        rebalance_notes.append(
            f"• {act.get('symbol')}: {act.get('reduce_shares') or act.get('shares_to_sell', 0)} lot azaltım "
            f"(Mevcut: %{act.get('current_weight_pct', 0):.1f} -> Hedef: %{act.get('target_weight_pct', 0):.1f}). "
            f"Nakit: +₺{act.get('freed_cash_try', 0):,.2f}. Neden: {act.get('reason_tr') or act.get('rebalance_reason', '')}"
        )
    return {
        "chat_id": doctor_res.get("chat_id"),
        "health_score": doctor_res.get("health_score"),
        "grade": doctor_res.get("grade"),
        "rebalance_needed": bool(rebalance.get("rebalance_needed")),
        "rebalance_action_notes": rebalance_notes,
        "overconcentrated_sectors": rebalance.get("overconcentrated_sectors", []),
        "high_correlation_pairs": rebalance.get("high_correlation_pairs", []),
    }


def _build_quant_narrative(
    report: dict[str, Any],
    regime: dict[str, Any] | None = None,
    sentiment_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic institutional-grade Turkish analyst brief from full technical/fundamental/ML/KAP data."""
    sym = str(report.get("symbol") or "")
    name = str(report.get("name") or sym)
    px = float(report.get("price") or 0.0)
    chg = float(report.get("change_pct") or 0.0)
    sig = str(report.get("signal") or "HOLD").upper()
    sig_tr = str(report.get("signal_tr") or sig)
    score = float(report.get("composite_score") or 0.0)
    pillars = report.get("pillars") or {}
    ind = report.get("indicators") or {}
    tp = report.get("trade_plan") or {}
    fund = report.get("fundamentals") or {}
    usd = report.get("usd_analysis") or {}
    ml = report.get("ml_meta") or {}
    kap = report.get("kap_catalysts") or {}
    safe = report.get("safety_guard") or {}
    mtf = report.get("mtf_confirmation") or {}
    mr = report.get("mean_reversion") or {}

    bullets: list[str] = []

    # 1. Technical & Trend synthesis
    t_val = float(pillars.get("trend") or 0.0)
    m_val = float(pillars.get("momentum") or 0.0)
    v_val = float(pillars.get("volume") or 0.0)
    rsi = ind.get("rsi")
    adx = ind.get("adx")
    rvol = ind.get("rvol")
    trend_desc = "güçlü yükseliş" if t_val >= 30 else ("zayıf/düşüş" if t_val <= -20 else "yatay/geçiş")
    mtf_txt = ""
    if mtf and mtf.get("timeframe"):
        mtf_txt = f" 4 saatlik zaman dilimi ise {'uyumlu' if mtf.get('aligned') else 'henüz tam teyit vermiyor'}."
    bullets.append(
        f"📈 Teknik Yapı: {sym} şu an ₺{px:.2f} ({chg:+.2f}%) fiyatla {trend_desc} yapısında "
        f"(Trend {t_val:+.0f}, Momentum {m_val:+.0f}, Hacim {v_val:+.0f}"
        f"{f', RSI {rsi:.1f}' if rsi is not None else ''}"
        f"{f', RVOL {rvol:.1f}x' if rvol is not None else ''}).{mtf_txt}"
    )

    sm_sc = float(ind.get("smart_money_score") or report.get("smart_money_score") or 50.0)
    if sm_sc >= 65.0:
        bullets.append(f"🐋 Akıllı Para: Hacim profili ve OBV/MFI göstergeleri kurumsal birikim işaret ediyor (Birikim Skoru {sm_sc:.0f}/100).")

    pa = report.get("pair_alpha") or {}
    rel_1m = report.get("rel_strength_1m") or pa.get("sec_perf_1m_median")
    if pa and pa.get("badge_tr") and pa.get("badge_tr") != "Nötr":
        bullets.append(f"⚡ Sektör Göreceli Durum: {pa.get('badge_tr')} (Pair Alpha skoru {pa.get('score', 0):+.1f}).")
    elif rel_1m is not None and abs(float(rel_1m)) > 2.0:
        bullets.append(f"⚡ Sektör Göreceli Performans: Sektör ortalamasına göre 1 aylık rölatif getiri %{float(rel_1m):+.1f}.")

    # 2. Market Sentiment & Social Buzz Confluence
    sent = sentiment_context if sentiment_context is not None else (report.get("sentiment") or report.get("sentiment_analysis") or {})
    if sent:
        div_type = str(sent.get("divergence_type") or "NONE")
        sent_sc = float(sent.get("sentiment_score") or 0.0)
        buzz_v = float(sent.get("buzz_volume") or 50.0)
        inst_sc = float(sent.get("institutional_score") if sent.get("institutional_score") is not None else (sent.get("corporate_score") or 0.0))
        ret_sc = float(sent.get("retail_score") if sent.get("retail_score") is not None else (sent.get("retail_fomo_score") or 0.0))
        ret_fomo = float(sent.get("retail_fomo_score") or 0.0)
        spread = float(sent.get("smart_vs_retail_spread") if sent.get("smart_vs_retail_spread") is not None else (inst_sc - ret_sc))
        vel = float(sent.get("mention_velocity") or 1.0)
        vel_lbl = str(sent.get("social_momentum_label_tr") or "Normal")
        ch_txt = f"Kurumsal {inst_sc:+.0f} vs Perakende {ret_sc:+.0f} (Spread {spread:+.0f}, Hız {vel:.1f}x {vel_lbl})"
        if div_type == "BULLISH_DIVERGENCE":
            bullets.append(
                f"🧠 Piyasa Duyarlılığı & Sapma: {sent.get('divergence_label_tr') or 'Boğa Duyarlılık Sapması'} — "
                f"Skor {sent_sc:+.0f}, Vızıltı {buzz_v:.0f}/100 | {ch_txt}."
            )
        elif div_type == "BEARISH_EUPHORIA":
            bullets.append(
                f"🧠 Piyasa Duyarlılığı & Öfori Uyarısı: {sent.get('divergence_label_tr') or 'Öfori Tuzağı (Ayı Sapması)'} — "
                f"Skor {sent_sc:+.0f}, FOMO {ret_fomo:.0f}/100, Vızıltı {buzz_v:.0f}/100 | {ch_txt}."
            )
        elif abs(sent_sc) >= 25.0 or abs(spread) >= 30.0 or vel >= 1.8:
            bullets.append(
                f"🧠 Sosyal & Kurumsal Algı: {sent.get('sentiment_label', 'Nötr')} (Skor {sent_sc:+.0f}, FOMO {ret_fomo:.0f}/100) | {ch_txt}."
            ) 

    # 2. Valuation & Fundamentals
    pe = fund.get("pe_ratio")
    pb = fund.get("pb_ratio")
    roe = fund.get("roe_pct")
    grade = fund.get("grade")
    fq = report.get("fundamental_quality") or {}
    bs_score = fq.get("balance_sheet_quality_score", fund.get("balance_sheet_quality_score"))
    q_grade = fq.get("quality_grade", fund.get("quality_grade"))
    pio = fq.get("piotroski_like_score", fund.get("piotroski_like_score"))
    vt = report.get("value_trap") or fund.get("inflation_value_trap") or {}

    if pe is not None or pb is not None or roe is not None or bs_score is not None:
        parts = []
        if pe is not None:
            parts.append(f"F/K {pe:.1f}")
        if pb is not None:
            parts.append(f"PD/DD {pb:.2f}")
        if roe is not None:
            parts.append(f"ROE %{roe:.1f}")
        q_txt = ""
        if bs_score is not None:
            q_txt = f" | Bilanço Kalite Skoru {float(bs_score):.0f}/100 (Not {q_grade or grade or 'C'}, Piotroski {pio or 0}/9)"
        parts_str = ", ".join(parts) if parts else "Kısıtlı çarpan verisi"
        bullets.append(f"🏦 Temel Değerleme (Not {q_grade or grade or 'B'}): {parts_str}{q_txt}.")
    else:
        bullets.append("🏦 Temel Değerleme: Bu enstrüman için güncel bilanço çarpanı sınırlı; ağırlıklı olarak teknik ve hacim sinyalleri baz alınıyor.")

    if vt.get("is_trap"):
        vt_reasons = "; ".join((vt.get("reasons") or [])[:2])
        bullets.append(
            f"⚠️ Enflasyon-Düzeltilmiş Değer Tuzağı Uyarısı ({vt.get('severity', 'MEDIUM')}): {vt_reasons or 'Ucuz çarpanlara karşın reel büyüme ve kârlılık zayıf.'}"
        )

    # 3. USD Reality & ML Probability
    usd_parts = []
    if usd and usd.get("price_usd"):
        if usd.get("inflation_illusion"):
            usd_parts.append(
                f"⚠️ Dolar bazında (${usd['price_usd']:.2f}) enflasyon illüzyonu mevcut (60G USD: {usd.get('change_60d_usd_pct', 0):+.1f}%)"
            )
        else:
            usd_parts.append(f"USD fiyat ${usd['price_usd']:.2f} ({usd.get('usd_trend_label_tr', 'Nötr')})")
    if ml and ml.get("win_probability_pct") is not None:
        usd_parts.append(f"ML yükseliş olasılığı %{float(ml['win_probability_pct']):.0f}")
    if usd_parts:
        bullets.append(f"💵 Dolar & Yapay Zekâ: {' | '.join(usd_parts)}.")

    # 4. KAP & Corporate Catalyst
    kap_heads = kap.get("headlines") or []
    div_y = fund.get("dividend_yield_pct")
    bb_pct = fund.get("buyback_completion_pct")
    ex_date = fund.get("upcoming_ex_dividend_date")
    cat_notes = []
    if div_y and div_y >= 2.5:
        cat_notes.append(f"Temettü Verimi %{div_y:.1f}" + (f" (Tarih: {ex_date})" if ex_date else ""))
    if bb_pct and bb_pct > 0:
        cat_notes.append(f"Pay Geri Alımı %{bb_pct:.0f} tamamlandı")
    vbts = bool(safe.get("vbts_risk") or kap.get("has_vbts_news"))
    if vbts:
        bullets.append("🚨 Risk & Tedbir: Yüksek oynaklık veya VBTS/brüt takas tedbir riski tespit edildi; agresif pozisyon boyutu önerilmez.")
    elif cat_notes or kap_heads:
        top_title = str(kap_heads[0].get("title") or "")[:85] if kap_heads else "KAP Bildirimi"
        extra = f" | {', '.join(cat_notes)}" if cat_notes else ""
        bullets.append(f"📰 KAP & Katalizör ({kap.get('label_tr', 'Nötr Stream')}): \"{top_title}\"{extra}.")
    else:
        bullets.append("🛡️ Güvenlik Kalkanı: Likidite ve volatilite normal sınırlar içinde; olağandışı tedbir sinyali görünmüyor.")

    # 5. Actionable Plan & Regime Context
    reg_lbl = (regime or {}).get("label_tr") or "Temkinli"
    sl = tp.get("stop_loss")
    tp1 = tp.get("take_profit_1")
    tp2 = tp.get("take_profit_2")
    if sl and tp1:
        plan_txt = f"Stop ₺{sl:.2f} (-%{tp.get('stop_distance_pct', 0):.1f}), H1 ₺{tp1:.2f} (+%{tp.get('tp1_gain_pct', 0):.1f}), H2 ₺{tp2:.2f}"
    else:
        plan_txt = "ATR bazlı stop-loss disiplini önerilir"
    mr_note = " (⚡ Ek olarak aşırı satım tepki kurulumu aktif!)" if mr.get("triggered") else ""
    bullets.append(f"🎯 Strateji & Rejim ({reg_lbl}): {plan_txt}.{mr_note}")

    if sig in ("STRONG_BUY", "BUY"):
        verdict = f"{name} ({sym}) teknik olarak {sig_tr} bölgesinde (Skor {score:+.1f}). Stop seviyesine sadık kalınarak kademeli strateji uygulanabilir."
    elif sig in ("SELL", "STRONG_SELL"):
        verdict = f"{name} ({sym}) satış baskısı altında ({sig_tr}, Skor {score:+.1f}). Yeni alım için destek üzerinde dönüş teyidi beklenmeli."
    else:
        verdict = f"{name} ({sym}) şu an {sig_tr} (Skor {score:+.1f}) bölgesinde. Kırılım veya destek tepkisi görülmeden acele edilmemeli."

    attribution_tree = build_signal_attribution_tree(report, regime=regime)
    if attribution_tree.get("summary_tr"):
        bullets.append(f"🧩 XAI Katkı Ağacı: {attribution_tree['summary_tr']}")

    risk_note = "⚠️ Bu analiz istatistiksel teknik/temel göstergelere dayanır, yatırım tavsiyesi değildir."
    return {
        "symbol": sym,
        "mode": "quant_ai",
        "mode_label_tr": "Quant AI Analist",
        "verdict_tr": verdict,
        "summary_bullets": bullets,
        "attribution_tree": attribution_tree,
        "risk_note_tr": risk_note,
        "score": score,
        "signal_tr": sig_tr,
        "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT"),
    }


def explain_signal_attribution_tr(
    report_or_pick: dict[str, Any],
    regime: dict[str, Any] | None = None,
    source_type: str | None = None,
) -> dict[str, Any]:
    """Return deterministic Turkish XAI explanation and exact additive attribution tree."""
    tree = build_signal_attribution_tree(report_or_pick, regime=regime, source_type=source_type)
    narrative = _build_quant_narrative(report_or_pick, regime=regime)
    return {
        "symbol": tree.get("symbol", ""),
        "source_type": tree.get("source_type", ""),
        "attribution_tree": tree,
        "summary_tr": tree.get("summary_tr", ""),
        "verdict_tr": narrative.get("verdict_tr", ""),
        "summary_bullets": narrative.get("summary_bullets", []),
        "mode": "xai_deterministic",
        "mode_label_tr": "Deterministik XAI Açıklayıcı",
    }


def answer_hypothesis_tr(
    query: str,
    records: list[dict[str, Any]],
    target_metric: str | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Safely evaluate a Turkish natural-language quant hypothesis without eval/exec."""
    res = run_hypothesis_lab(query=query, records=records, target_metric=target_metric, alpha=alpha)
    return {
        **res,
        "mode": "hypothesis_lab_deterministic",
        "mode_label_tr": "Güvenli Hipotez Laboratuvarı",
    }


_DEAD_GEMINI_MODELS: set[str] = set()
_SEARCH_UNSUPPORTED_MODELS: set[str] = set()


def _clean_ai_line(raw: str) -> str:
    txt = str(raw or "").strip().lstrip("*-• ").strip()
    txt = txt.replace("**", "").replace("__", "").strip()
    return txt


def _is_complete_brief(bullets: list[str]) -> bool:
    if len(bullets) < 2:
        return False
    valid = [b for b in bullets if len(b) >= 24 and not b.endswith(("(", ":", ",", "-", "/"))]
    return len(valid) >= 2


def generate_ai_stock_brief(
    report: dict[str, Any],
    regime: dict[str, Any] | None = None,
    sentiment_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a concise Turkish AI analyst report (Gemini LLM if key configured, else Quant AI)."""
    import time as _time

    eff_sent = sentiment_context if sentiment_context is not None else (report.get("sentiment") or report.get("sentiment_analysis") or None)
    fallback = _build_quant_narrative(report, regime=regime, sentiment_context=eff_sent)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return fallback

    pref_model = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    # Interactive stock briefs default to MEDIUM thinking on Gemini 4 for snappy 4-10s latency
    thinking_level = os.getenv("GEMINI_BRIEF_THINKING_LEVEL", "MEDIUM").strip().upper() or "MEDIUM"
    if thinking_level not in ("LOW", "MEDIUM", "HIGH", "XHIGH"):
        thinking_level = "MEDIUM"
    raw_models = list(
        dict.fromkeys([pref_model, "gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"])
    )
    models_to_try = [m for m in raw_models if m not in _DEAD_GEMINI_MODELS] or raw_models
    sent_prompt_ctx = ""
    if eff_sent:
        sent_prompt_ctx = (
            f"Duyarlılık Bağlamı: Skor {float(eff_sent.get('sentiment_score') or 0.0):+.0f}, "
            f"Kurumsal {float(eff_sent.get('institutional_score') or 0.0):+.0f}, "
            f"Perakende {float(eff_sent.get('retail_score') or 0.0):+.0f}, "
            f"Spread {float(eff_sent.get('smart_vs_retail_spread') or 0.0):+.0f}, "
            f"Sapma {eff_sent.get('divergence_type', 'NONE')} ({eff_sent.get('divergence_label_tr', '')}), "
            f"Sosyal Hız {float(eff_sent.get('mention_velocity') or 1.0):.1f}x.\n"
        )
    prompt = (
        "Sen deneyimli bir Borsa İstanbul (BIST) kantitatif hisse analistisin. "
        "Aşağıdaki gerçek verilere dayanarak yatırımcının 15 saniyede anlayacağı sade, objektif ve net Türkçe bir özet yaz.\n"
        f"{sent_prompt_ctx}"
        "Format: Düz metin kullan (markdown yıldız ** kullanma). Tam olarak 4 kısa, eksiksiz cümle halinde madde yaz "
        "(Teknik, Temel, Dolar/ML ve Risk/Plan başlıklarıyla) ve son satırda 'ÖZET:' ile başlayan 1 cümlelik genel değerlendirme ekle.\n\n"
        f"Hisse: {report.get('symbol')} ({report.get('name')}) | Sektör: {report.get('sector')}\n"
        f"Fiyat: ₺{report.get('price')} ({report.get('change_pct')}%) | Sinyal: {report.get('signal_tr')} | Skor: {report.get('composite_score')}/100\n"
        f"Pillarlar: {report.get('pillars')}\n"
        f"İndikatörler: RSI={((report.get('indicators') or {}).get('rsi'))}, ADX={((report.get('indicators') or {}).get('adx'))}, RVOL={((report.get('indicators') or {}).get('rvol'))}\n"
        f"Temel: {report.get('fundamentals')}\n"
        f"Bilanço Kalite Skoru: {report.get('fundamental_quality')}\n"
        f"Değer Tuzağı Uyarısı: {report.get('value_trap')}\n"
        f"USD Analiz: {report.get('usd_analysis')}\n"
        f"ML Meta: {report.get('ml_meta')}\n"
        f"Plan: {report.get('trade_plan')}\n"
        f"KAP: {(report.get('kap_catalysts') or {}).get('label_tr')} | Başlıklar: {[h.get('title') for h in ((report.get('kap_catalysts') or {}).get('headlines') or [])[:2]]}\n"
        f"Piyasa Rejimi: {(regime or {}).get('label_tr')} (XU100: {(regime or {}).get('xu100_close')})"
    )

    deadline = _time.monotonic() + float(os.getenv("GEMINI_BRIEF_BUDGET_SEC", "18.0"))
    use_search_global = os.getenv("GEMINI_ENABLE_WEB_SEARCH", "true").strip().lower() != "false"

    try:
        for model in models_to_try:
            rem = deadline - _time.monotonic()
            if rem < 2.5:
                break
            is_g4 = model.lower().startswith("gemini-4")
            gen_cfg: dict[str, Any] = (
                {"maxOutputTokens": 4096, "thinkingConfig": {"thinkingLevel": thinking_level}}
                if is_g4
                else {"temperature": 0.35, "maxOutputTokens": 2048}
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            try_search = use_search_global and (model not in _SEARCH_UNSUPPORTED_MODELS)
            body: dict[str, Any] = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            if try_search:
                body["tools"] = [{"google_search": {}}]

            try:
                per_call_timeout = min(rem, 14.0 if is_g4 else 11.0)
                resp = httpx.post(url, json=body, timeout=per_call_timeout)
            except httpx.TimeoutException:
                continue

            if resp.status_code == 404:
                _DEAD_GEMINI_MODELS.add(model)
                continue

            web_grounded = try_search
            # If search grounding failed (e.g. 400/403/429), retry same model cleanly without tools
            if try_search and resp.status_code in (400, 403, 429):
                if resp.status_code == 400:
                    _SEARCH_UNSUPPORTED_MODELS.add(model)
                rem = deadline - _time.monotonic()
                if rem < 2.5:
                    break
                body.pop("tools", None)
                try:
                    resp = httpx.post(url, json=body, timeout=min(rem, 11.0))
                except httpx.TimeoutException:
                    continue
                web_grounded = False

            if resp.status_code != 200:
                continue

            rj = resp.json()
            cands = rj.get("candidates") or []
            cand0 = cands[0] if cands else {}
            parts = ((cand0.get("content") or {}).get("parts") or []) if cand0 else []
            text_parts = [str(p.get("text") or "") for p in parts if not p.get("thought") and p.get("text")]
            text = "".join(text_parts).strip() if text_parts else (str(parts[-1].get("text") or "").strip() if parts else "")
            web_sources: list[dict[str, str]] = []
            gm = cand0.get("groundingMetadata") or {}
            for ch in (gm.get("groundingChunks") or [])[:4]:
                w = ch.get("web") or {}
                if w.get("uri"):
                    web_sources.append({"title": str(w.get("title") or "Kaynak")[:80], "url": str(w.get("uri"))})
            if not text:
                continue

            lines = [_clean_ai_line(ln) for ln in text.splitlines() if ln.strip()]
            verdict = fallback["verdict_tr"]
            bullets: list[str] = []
            for ln in lines:
                if ln.upper().startswith("ÖZET:") or ln.upper().startswith("OZET:"):
                    v_txt = ln.split(":", 1)[1].strip()
                    if len(v_txt) >= 16:
                        verdict = v_txt
                elif ln:
                    bullets.append(ln)
            if _is_complete_brief(bullets):
                return {
                    **fallback,
                    "mode": "gemini_llm",
                    "model": used_model if (used_model := model) else model,
                    "web_grounded": web_grounded and bool(web_sources),
                    "web_sources": web_sources,
                    "mode_label_tr": f"Gemini AI ({model}{' · Canlı Web' if web_sources else ''})",
                    "verdict_tr": verdict,
                    "summary_bullets": bullets[:5],
                }
    except Exception:
        pass
    return fallback


# ---------------- Natural-Language Turkish & Custom Multi-Criteria BIST Screener ----------------

_SECTOR_HINTS: dict[str, list[str]] = {
    "Bankacılık": ["banka", "bankacılık", "bankalar"],
    "Enerji": ["enerji", "elektrik", "yenilenebilir"],
    "Havacılık": ["havacılık", "havayolu", "uçak"],
    "Teknoloji": ["teknoloji", "yazılım", "bilişim"],
    "Savunma": ["savunma", "aselsan"],
    "Otomotiv": ["otomotiv", "araba", "oto"],
    "Holding": ["holding", "holdingler"],
    "Perakende": ["perakende", "market", "gıda"],
    "Demir": ["demir", "çelik", "metal", "madencilik"],
    "GYO": ["gyo", "gayrimenkul"],
    "İletişim": ["iletişim", "telekom"],
    "Kimya": ["kimya", "petrokimya", "gübre"],
    "Çimento": ["çimento", "inşaat"],
    "BYF": ["byf", "altın", "fon", "etf"],
}


def _extract_bound(q: str, metric_patterns: list[str]) -> tuple[float | None, float | None]:
    """Extract (min_val, max_val) for patterns like 'f/k 10 altı' or 'rsi > 50' or 'roe %20 üstü'."""
    min_v: float | None = None
    max_v: float | None = None
    for pat in metric_patterns:
        # e.g. "rsi 35 altı", "f/k < 10", "pd/dd 1.5 altında", "roe %20 üstü"
        m_max = re.search(rf"{pat}\s*(?:<=|<|en\s*fazla|alt[ıi]nda|alt[ıi]|k[üu][çc][üu]k)?\s*%?\s*(\d+(?:[.,]\d+)?)\s*(?:alt[ıi]|alt[ıi]nda|ve\s*alt[ıi])", q)
        if not m_max:
            m_max = re.search(rf"{pat}\s*(?:<=|<|en\s*fazla)\s*%?\s*(\d+(?:[.,]\d+)?)", q)
        if m_max:
            max_v = float(m_max.group(1).replace(",", "."))

        m_min = re.search(rf"{pat}\s*(?:>=|>|en\s*az|[üu]st[üu]nde|[üu]st[üu]|b[üu]y[üu]k)?\s*%?\s*(\d+(?:[.,]\d+)?)\s*(?:[üu]st[üu]|[üu]st[üu]nde|[üu]zeri|[üu]zerinde|ve\s*[üu]st[üu]|x)", q)
        if not m_min:
            m_min = re.search(rf"{pat}\s*(?:>=|>|en\s*az)\s*%?\s*(\d+(?:[.,]\d+)?)", q)
        if m_min:
            min_v = float(m_min.group(1).replace(",", "."))
    return min_v, max_v


def parse_turkish_screener_query(query: str) -> dict[str, Any]:
    """Parse free-form Turkish investor query into structured BIST screener criteria."""
    q = (query or "").strip().lower()
    criteria: dict[str, Any] = {}
    if not q:
        return criteria

    # Universe / Market tier
    if "bist 30" in q or "bist30" in q or "xu030" in q:
        criteria["market"] = "BIST30"
    elif "bist 100" in q or "bist100" in q or "xu100" in q:
        criteria["market"] = "BIST100"
    elif "yıldız" in q or "yildiz" in q:
        criteria["market"] = "STARS"
    elif "ana pazar" in q:
        criteria["market"] = "MAIN"
    elif "alt pazar" in q:
        criteria["market"] = "SUBMARKET"
    elif "byf" in q or "altın" in q or "altin" in q or "fon" in q:
        criteria["market"] = "BYF"

    # Numeric indicator bounds
    min_pe, max_pe = _extract_bound(q, [r"f\s*/\s*k", r"\bfk\b", r"\bpe\b"])
    if max_pe is not None:
        criteria["max_pe"] = max_pe
    if min_pe is not None:
        criteria["min_pe"] = min_pe

    min_pb, max_pb = _extract_bound(q, [r"pd\s*/\s*dd", r"\bpddd\b", r"\bpb\b"])
    if max_pb is not None:
        criteria["max_pb"] = max_pb
    if min_pb is not None:
        criteria["min_pb"] = min_pb

    min_roe, max_roe = _extract_bound(q, [r"\broe\b", r"[öo]zsermaye"])
    if min_roe is not None:
        criteria["min_roe"] = min_roe
    if max_roe is not None:
        criteria["max_roe"] = max_roe

    min_rsi, max_rsi = _extract_bound(q, [r"\brsi\b"])
    if min_rsi is not None:
        criteria["min_rsi"] = min_rsi
    if max_rsi is not None:
        criteria["max_rsi"] = max_rsi

    min_rvol, _ = _extract_bound(q, [r"\brvol\b", r"hacim"])
    if min_rvol is not None:
        criteria["min_rvol"] = min_rvol

    min_sc, max_sc = _extract_bound(q, [r"skor", r"puan"])
    if min_sc is not None:
        criteria["min_score"] = min_sc
    if max_sc is not None:
        criteria["max_score"] = max_sc

    # Semantic investor keywords
    if "ucuz" in q or "kelepır" in q or "kelepír" in q or "kelepir" in q:
        criteria.setdefault("max_pe", 12.0)
        criteria.setdefault("max_pb", 2.2)
    if "kârlı" in q or "karlı" in q or "karli" in q or "güçlü temel" in q:
        criteria.setdefault("min_roe", 18.0)
    if "aşırı satım" in q or "asiri satim" in q or "dip" in q or "tepki" in q:
        criteria["only_mr"] = True
        criteria.setdefault("max_rsi", 38.0)
    if "hacim patlama" in q or "hacimli" in q or "yüksek hacim" in q:
        criteria.setdefault("min_rvol", 1.5)
    if re.search(r"\b(güçlü\s*al|guclu\s*al|al\s*sinyal|alım|alim)\b", q):
        criteria["signal"] = "BUY_ALL"
    elif "sat" in q and "aşırı sat" not in q and "asiri sat" not in q:
        criteria["signal"] = "SELL_ALL"
    if "yükselen" in q or "yukselen" in q or "artı" in q or "pozitif" in q:
        criteria["min_change_pct"] = 0.2
    elif "düşen" in q or "dusen" in q or "eksi" in q:
        criteria["max_change_pct"] = -0.2
    if "güvenli" in q or "guvenli" in q or "temiz" in q or "düşük risk" in q:
        criteria["only_safe"] = True
    if "enflasyon" in q or "dolar bazlı" in q or "reel" in q:
        criteria["no_illusion"] = True

    min_div, _ = _extract_bound(q, [r"temett[üu]", r"verim"])
    if min_div is not None:
        criteria["min_dividend"] = min_div
    elif "temettü" in q or "temettu" in q:
        criteria.setdefault("min_dividend", 3.0)

    if "bilanço" in q or "bilanco" in q:
        criteria["earnings_soon"] = True
    if "büyüyen" in q or "buyuyen" in q or "ciro" in q:
        criteria.setdefault("min_rev_growth", 30.0)

    # Sector matching
    for sec_key, hints in _SECTOR_HINTS.items():
        if any(h in q for h in hints):
            criteria["sector_hint"] = sec_key
            break

    return criteria


def filter_custom_screener(
    items: list[dict[str, Any]],
    criteria: dict[str, Any],
    limit: int = 40,
) -> dict[str, Any]:
    """Filter live 649 BIST items against structured + NLP-parsed criteria."""
    out: list[dict[str, Any]] = []
    mkt = str(criteria.get("market") or "ALL").upper()
    sig_f = str(criteria.get("signal") or "ALL").upper()
    sec_exact = str(criteria.get("sector") or "ALL")
    sec_hint = str(criteria.get("sector_hint") or "").lower()

    for it in items:
        if mkt == "BIST30" and not it.get("is_bist30"):
            continue
        elif mkt == "BIST100" and not it.get("is_bist100"):
            continue
        elif mkt not in ("ALL", "BIST30", "BIST100") and it.get("submarket") != mkt:
            continue

        if sec_exact != "ALL" and it.get("sector") != sec_exact:
            continue
        if sec_hint and sec_hint not in str(it.get("sector") or "").lower():
            continue

        if sig_f == "BUY_ALL" and it.get("signal") not in ("STRONG_BUY", "BUY"):
            continue
        elif sig_f == "SELL_ALL" and it.get("signal") not in ("SELL", "STRONG_SELL"):
            continue
        elif sig_f == "MR" and not (it.get("mean_reversion") or {}).get("triggered"):
            continue

        if criteria.get("only_mr") and not (it.get("mean_reversion") or {}).get("triggered"):
            if float(it.get("rsi") or 50.0) > float(criteria.get("max_rsi") or 38.0):
                continue
        if criteria.get("only_safe") and (it.get("safety_risk") or it.get("submarket") in ("WL", "PMTP")):
            continue
        if criteria.get("no_illusion") and it.get("inflation_illusion"):
            continue

        pe = it.get("pe_ratio")
        if criteria.get("max_pe") is not None:
            if pe is None or pe <= 0 or pe > float(criteria["max_pe"]):
                continue
        if criteria.get("min_pe") is not None:
            if pe is None or pe < float(criteria["min_pe"]):
                continue

        pb = it.get("pb_ratio")
        if criteria.get("max_pb") is not None:
            if pb is None or pb <= 0 or pb > float(criteria["max_pb"]):
                continue
        if criteria.get("min_pb") is not None:
            if pb is None or pb < float(criteria["min_pb"]):
                continue

        roe = it.get("roe_pct")
        if criteria.get("min_roe") is not None:
            if roe is None or roe < float(criteria["min_roe"]):
                continue
        if criteria.get("max_roe") is not None:
            if roe is None or roe > float(criteria["max_roe"]):
                continue

        div_y = it.get("dividend_yield_pct")
        if criteria.get("min_dividend") is not None:
            if div_y is None or float(div_y) < float(criteria["min_dividend"]):
                continue
        if criteria.get("earnings_soon") and not it.get("earnings_soon"):
            continue
        rev_g = it.get("revenue_growth_pct")
        if criteria.get("min_rev_growth") is not None:
            if rev_g is None or float(rev_g) < float(criteria["min_rev_growth"]):
                continue

        rsi = float(it.get("rsi") if it.get("rsi") is not None else 50.0)
        if criteria.get("max_rsi") is not None and rsi > float(criteria["max_rsi"]):
            continue
        if criteria.get("min_rsi") is not None and rsi < float(criteria["min_rsi"]):
            continue

        rvol = float(it.get("rvol") or 0.0)
        if criteria.get("min_rvol") is not None and rvol < float(criteria["min_rvol"]):
            continue

        sc = float(it.get("composite_score") or 0.0)
        if criteria.get("min_score") is not None and sc < float(criteria["min_score"]):
            continue
        if criteria.get("max_score") is not None and sc > float(criteria["max_score"]):
            continue

        chg = float(it.get("change_pct") or 0.0)
        if criteria.get("min_change_pct") is not None and chg < float(criteria["min_change_pct"]):
            continue
        if criteria.get("max_change_pct") is not None and chg > float(criteria["max_change_pct"]):
            continue

        out.append(it)

    if criteria.get("min_dividend") is not None:
        out.sort(key=lambda x: (float(x.get("dividend_yield_pct") or 0.0), float(x.get("composite_score") or 0.0)), reverse=True)
    else:
        out.sort(key=lambda x: (float(x.get("composite_score") or 0.0), float(x.get("rvol") or 0.0)), reverse=True)
    return {
        "applied_criteria": criteria,
        "total_matched": len(out),
        "items": out[:limit],
    }
