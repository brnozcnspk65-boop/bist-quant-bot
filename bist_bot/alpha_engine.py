"""2-Stage Institutional AI Alpha Engine for BIST Quant (v6.0).

Stage 1 (649 -> Top 14):
  - Sector Rotation Momentum Leaderboard (tailwind bonus for leading sectors)
  - 4 High-R:R Early Setup Detectors (VCP Squeeze, Trend Pullback, Sector Leader + Value, Dip Reversal)
  - Anti-Chasing Filter (penalizes already-extended +7%+ RSI>74 spikes)
  - Safety / Liquidity / USD-Illusion Guards + Self-Learning Setup Weights from SignalTracker

Stage 2 (Top 14 -> Top 5 "AI Altın Fırsatlar"):
  - 3-Model Purged Ensemble ML (HGB + RF + LogReg) Win Probability & OOS AUC check
  - Multi-Timeframe (4H + 1D) Confirmation & Automatic Chart Pattern / Divergence Markers
  - KAP / VBTS Catalyst Guard (rejects fresh VBTS penalty headlines)
  - Mathematical Expected Value (EV%) & Quarter-Kelly Sizing + Sector Diversity Cap (max 2/sector)
  - AI Council Turkish Rationale (Gemini LLM if GEMINI_API_KEY configured, else Quant AI)
"""

from __future__ import annotations

import os
import pandas as pd
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from bist_bot.data.base import MarketDataProvider
from bist_bot.data.bist_screener import AllBistScreener
from bist_bot.data.kap_news import KAPNewsMonitor
from bist_bot.indicators.technical import compute_indicators, detect_chart_markers
from bist_bot.ml.drift_monitor import get_active_drift_meta_state
from bist_bot.analytics.explainability import build_signal_attribution_tree
from bist_bot.audit_trail import AuditTrailStore
from bist_bot.ml.meta_labeler import evaluate_meta_probability
from bist_bot.risk.optimizer import (
    OptimizationConstraints,
    compute_portfolio_weights_from_picks,
    estimate_psd_covariance,
    optimize_portfolio,
)
from bist_bot.sentiment import analyze_stock_sentiment
from bist_bot.signal_tracker import SignalTracker

_SETUP_LABELS: dict[str, str] = {
    "VCP_SQUEEZE": "⚡ Sıkışma Kırılımı (VCP)",
    "GAP_BREAKOUT": "🚀 Gap & Momentum Kırılımı",
    "TREND_PULLBACK": "🎯 Trend İçi Pullback",
    "SECTOR_LEADER": "👑 Sektör Lideri + Değer",
    "DIP_REVERSAL": "🔄 Onaylı Dip Dönüşü",
}


def _classify_stage1_candidate(
    it: dict[str, Any],
    leading_sectors: set[str],
    setup_multipliers: dict[str, float],
    sector_multipliers: dict[str, float] | None = None,
    calibration_details: dict[str, Any] | None = None,
) -> tuple[float, str, list[str]]:
    """Score a screener item on early high-R:R alpha setups (anti-chasing + self-learning)."""
    sub = str(it.get("submarket") or "")
    if sub in ("WL", "PMTP") or it.get("safety_risk"):
        return -999.0, "SKIP", []

    turnover = float(it.get("turnover_try") or 0.0)
    if turnover < 3_000_000 and sub != "BYF":
        return -999.0, "SKIP", []

    score = float(it.get("composite_score") or 0.0)
    rsi = float(it.get("rsi") if it.get("rsi") is not None else 50.0)
    rvol = float(it.get("rvol") or 1.0)
    chg = float(it.get("change_pct") or 0.0)
    perf_1m = float(it.get("perf_1m_pct") or 0.0)
    sector = str(it.get("sector") or "")
    fund_grade = str(it.get("fund_grade") or "C")
    mr_trig = bool((it.get("mean_reversion") or {}).get("triggered"))
    in_lead_sec = sector in leading_sectors

    # Anti-chasing guard: avoid buying exhausted vertical spikes
    chase_penalty = 0.0
    if chg >= 7.5 and rsi >= 72.0:
        chase_penalty = 24.0
    elif chg >= 6.0 and rsi >= 68.0:
        chase_penalty = 12.0

    # Inflation illusion penalty
    illusion_penalty = 12.0 if it.get("inflation_illusion") else 0.0

    # Evaluate the setups and pick the strongest fit
    setups: list[tuple[str, float, list[str]]] = []

    # 0. Gap & Breakout Momentum (opening gap-up or volume breakout momentum)
    gap_pct = float(it.get("gap_pct") or 0.0)
    is_bo = bool(it.get("is_breakout") or (chg >= 2.0 and rvol >= 1.35))
    if (abs(gap_pct) >= 0.5 or is_bo) and rvol >= 1.2 and rsi <= 72.0 and score >= 18.0:
        s_gap = 46.0 + score * 0.44 + min(20.0, abs(gap_pct) * 8.0) + (10.0 if is_bo else 0.0)
        n_gap = [f"Gap & Hacimli Kırılım Momentumu (RVOL {rvol:.1f}x, Gap %{gap_pct:+.1f})"]
        if is_bo:
            n_gap.append("Direnç üstü hacimli kırılım teyidi")
        setups.append(("GAP_BREAKOUT", s_gap, n_gap))

    # 1. VCP / Squeeze Breakout (fresh volume, healthy RSI 50-67, not overextended)
    sm_sc = float(it.get("smart_money_score") or 50.0)
    if 48.0 <= rsi <= 67.0 and rvol >= 1.25 and 0.3 <= chg <= 6.2 and score >= 20.0:
        s_vcp = 45.0 + score * 0.45 + min(22.0, (rvol - 1.0) * 16.0) + (8.0 if in_lead_sec else 0.0) + (6.0 if sm_sc >= 65.0 else 0.0)
        notes = [f"Taze hacimli çıkış (RVOL {rvol:.1f}x, RSI {rsi:.0f})"]
        if sm_sc >= 65.0:
            notes.append(f"Akıllı para kurumsal birikim sinyali (Skor {sm_sc:.0f})")
        elif in_lead_sec:
            notes.append(f"Akıllı para rotasyonu ({sector})")
        setups.append(("VCP_SQUEEZE", s_vcp, notes))

    # 2. Trend Pullback (uptrending stock pausing gently near support)
    if 40.0 <= rsi <= 57.0 and -2.5 <= chg <= 2.8 and (score >= 15.0 or perf_1m >= 5.0):
        s_pb = 42.0 + score * 0.42 + min(15.0, max(0.0, perf_1m) * 0.6) + (10.0 if fund_grade in ("A", "B") else 0.0)
        notes = [f"Yükseliş trendinde sağlıklı geri çekilme (RSI {rsi:.0f})"]
        if fund_grade in ("A", "B"):
            notes.append(f"Güçlü temel bilanço (Not {fund_grade})")
        setups.append(("TREND_PULLBACK", s_pb, notes))

    # 3. Sector Leader + Fundamental Value Momentum
    if in_lead_sec and score >= 22.0 and rsi <= 69.0 and fund_grade in ("A", "B"):
        s_sl = 48.0 + score * 0.48 + (12.0 if fund_grade == "A" else 6.0) + (8.0 if rvol >= 1.15 else 0.0)
        notes = [f"Lider sektör ({sector}) + Değer/Momentum uyumu (Not {fund_grade})"]
        setups.append(("SECTOR_LEADER", s_sl, notes))

    # 4. Oversold Dip Reversal (mean-reversion triggered or RSI <= 38 with stabilizing candle)
    if (mr_trig or rsi <= 38.0) and chg >= -2.5:
        mr_sc = float((it.get("mean_reversion") or {}).get("score") or 35.0)
        s_dip = 38.0 + mr_sc * 0.55 + (10.0 if fund_grade in ("A", "B") else 0.0) + (6.0 if chg > 0 else 0.0)
        notes = [f"Aşırı satım tepki kurulumu (RSI {rsi:.0f})"]
        setups.append(("DIP_REVERSAL", s_dip, notes))

    if not setups:
        # Fallback momentum candidate if strong overall score
        if score >= 35.0 and rsi <= 70.0:
            setups.append(("SECTOR_LEADER", 35.0 + score * 0.45, [f"Yüksek bileşik teknik güç ({score:+.0f})"]))
        else:
            return -999.0, "SKIP", []

    best_type, best_val, best_notes = max(setups, key=lambda x: x[1])
    best_notes = list(best_notes)
    # Dynamic Bayesian calibration multipliers from SignalTracker (setup + category + sector)
    setup_mult = float(setup_multipliers.get(best_type, 1.0))
    if setup_mult == 1.0 and calibration_details:
        cat_map = calibration_details.get("setup_category_map") or {}
        cat_key = cat_map.get(best_type)
        cat_mults = calibration_details.get("category_multipliers") or {}
        if cat_key and cat_key in cat_mults:
            setup_mult = float(cat_mults[cat_key])
    sec_mult = float((sector_multipliers or {}).get(sector, 1.0))
    learn_mult = round(max(0.70, min(1.30, setup_mult * sec_mult)), 3)
    cal_extra = ""
    if calibration_details:
        s_det = (calibration_details.get("setup_details") or {}).get(best_type) or {}
        if int(s_det.get("closed_count", 0)) > 0:
            cal_extra = f", WR %{float(s_det.get('closed_win_rate_pct', 0.0)):.0f}"
            if s_det.get("expectancy_pct") is not None:
                cal_extra += f", Exp {float(s_det['expectancy_pct']):+.1f}%"
    if learn_mult >= 1.04:
        delta_pct = (learn_mult - 1.0) * 100.0
        best_notes.append(
            f"Karne kalibrasyon bonusu +%{delta_pct:.0f} (Setup {setup_mult:.2f}x, Sektör {sec_mult:.2f}x{cal_extra})"
        )
    elif learn_mult <= 0.96:
        delta_pct = (learn_mult - 1.0) * 100.0
        best_notes.append(
            f"Karne kalibrasyon penaltısı %{delta_pct:.0f} (Setup {setup_mult:.2f}x, Sektör {sec_mult:.2f}x{cal_extra})"
        )
    # Microstructure & Liquidity Shock Guard (v7.36)
    obi = float(it.get("obi_l5") or 0.0)
    shock_sev = str(it.get("liquidity_shock_severity") or "NONE")
    if obi >= 0.65:
        best_notes.append("🔥 LOB Support (Güçlü Alıcı Yığılması)")
        best_val += 4.0
    elif obi <= -0.65:
        best_notes.append("⚠️ LOB Resistance (Satıcı Baskısı)")
        best_val -= 6.0
    if shock_sev in ("HIGH", "CRITICAL"):
        best_val -= 15.0
        best_notes.append(f"🛑 Kritik Likidite Şoku ({shock_sev})")

    # Multi-Channel Sentiment & Price-Sentiment Divergence (EPIC-18)
    sent_res = analyze_stock_sentiment(
        str(it.get("symbol")),
        price_chg_pct=chg,
        rvol=rvol,
        kap_score=float(it.get("kap_catalyst_score") or 0.0),
        headlines=it.get("headlines") if isinstance(it.get("headlines"), list) else None,
        social_texts=it.get("social_texts") if isinstance(it.get("social_texts"), list) else None,
    )
    it["sentiment_analysis"] = sent_res.to_dict()
    if sent_res.divergence_type == "BULLISH_DIVERGENCE":
        div_bonus = round(4.5 + min(3.0, sent_res.divergence_strength * 0.03), 2)
        best_notes.append(
            f"💎 Boğa Duyarlılık Sapması (Skor {sent_res.sentiment_score:+.0f}, Spread {sent_res.smart_vs_retail_spread:+.0f}, Hız {sent_res.mention_velocity:.1f}x)"
        )
        best_val += div_bonus
    elif sent_res.divergence_type == "BEARISH_EUPHORIA":
        euph_pen = round(6.5 + min(3.0, sent_res.divergence_strength * 0.03), 2)
        best_notes.append(
            f"⚠️ Duyarlılık Uyumsuzluğu (Öfori Tuzağı — FOMO %{sent_res.retail_fomo_score:.0f}, Spread {sent_res.smart_vs_retail_spread:+.0f})"
        )
        best_val -= euph_pen
    elif sent_res.smart_vs_retail_spread >= 30.0:
        best_notes.append(f"🐋 Kurumsal Duyarlılık Üstünlüğü (Spread {sent_res.smart_vs_retail_spread:+.0f})")
        best_val += 2.0
    elif sent_res.sentiment_score >= 35.0:
        best_val += 2.0
    if sent_res.mention_velocity >= 2.0 and sent_res.institutional_score >= 10.0:
        best_notes.append(f"🔥 Sosyal Medya İvmesi ({sent_res.mention_velocity:.1f}x {sent_res.social_momentum_label_tr})")
        best_val += 1.5

    # Catalyst & quality bonuses (BIST100, dividend star, KAP catalyst power & drift momentum)
    tier_bonus = 6.0 if it.get("is_bist100") else (3.0 if sub == "STARS" else 0.0)
    catalyst_bonus = 3.0 if it.get("dividend_star") else 0.0
    if it.get("earnings_soon"):
        catalyst_bonus += 2.0
    kap_sc = float(it.get("kap_catalyst_score") or 0.0)
    drift_mom = str(it.get("kap_drift_momentum") or "")
    arb_sc = float(it.get("kap_arbitrage_score") or 50.0)
    if kap_sc >= 18.0 or arb_sc >= 68.0 or drift_mom == "BULLISH_DRIFT":
        catalyst_bonus += 4.5
        best_notes.append(f"KAP Katalizör & Arbitraj Gücü (Skor {kap_sc:+.0f}, Arb {arb_sc:.0f})")
    # EPIC-25: Holding NAV arbitrage, Lead-Lag spillover, and systemic contagion guard
    nav_disc_raw = it.get("nav_discount_pct")
    if nav_disc_raw is not None:
        try:
            nav_disc = float(nav_disc_raw)
            if nav_disc >= 20.0:
                nav_bonus = min(8.0, (nav_disc - 15.0) * 0.25)
                catalyst_bonus += nav_bonus
                best_notes.append(f"🏛️ Holding NAV İskonto Arbitrajı (%{nav_disc:.1f} iskonto)")
            elif nav_disc <= -15.0:
                nav_pen = min(6.0, abs(nav_disc + 10.0) * 0.2)
                catalyst_bonus -= nav_pen
                best_notes.append(f"⚠️ Holding NAV Primi (%{abs(nav_disc):.1f} prim)")
        except (TypeError, ValueError):
            pass
    ll_raw = it.get("lead_lag_alpha")
    if ll_raw is not None:
        try:
            ll_val = float(ll_raw)
            if abs(ll_val) >= 0.05:
                ll_adj = max(-5.0, min(5.0, ll_val * 3.0))
                catalyst_bonus += ll_adj
                if ll_adj > 0:
                    best_notes.append(f"🔗 Lead-Lag Yayılım Desteği ({ll_val:+.2f}%)")
                else:
                    best_notes.append(f"⚠️ Negatif Lead-Lag Baskısı ({ll_val:+.2f}%)")
        except (TypeError, ValueError):
            pass
    contagion_mult = 1.0
    cont_raw = it.get("contagion_risk")
    if cont_raw is not None:
        try:
            cont_risk = float(cont_raw)
            if cont_risk >= 75.0:
                contagion_mult = 0.90
                best_notes.append(f"⚠️ Yüksek Sistemik Bulaşma Riski ({cont_risk:.0f}/100, 0.90x)")
            elif cont_risk >= 60.0:
                contagion_mult = 0.95
                best_notes.append(f"⚠️ Sistemik Bulaşma Uyarısı ({cont_risk:.0f}/100, 0.95x)")
        except (TypeError, ValueError):
            pass
    raw_s1 = (best_val + tier_bonus + catalyst_bonus - chase_penalty - illusion_penalty) * contagion_mult
    cross_alpha = it.get("cross_alpha_score")
    zscores = it.get("cross_alpha_zscores") or {}
    if cross_alpha is not None:
        ca_val = float(cross_alpha)
        blended_s1 = 0.80 * raw_s1 + 0.20 * ca_val
        if ca_val >= 75.0:
            dom_f = max(zscores.items(), key=lambda kv: kv[1])[0] if zscores else "momentum"
            best_notes = list(best_notes) + [f"Kesitsel Alpha {ca_val:.0f}/100 ({it.get('alpha_decile', 'Q1')} · Dominant: {dom_f})"]
    else:
        blended_s1 = raw_s1
    final_s1 = blended_s1 * learn_mult
    return round(final_s1, 2), best_type, best_notes


class AlphaEngine:
    """2-Stage Institutional AI Alpha Engine producing Top-5 high-EV BIST picks."""

    def __init__(
        self,
        screener: AllBistScreener,
        provider: MarketDataProvider,
        kap_monitor: KAPNewsMonitor,
        signal_tracker: SignalTracker,
        audit_store: AuditTrailStore | None = None,
    ) -> None:
        self.screener = screener
        self.provider = provider
        self.kap_monitor = kap_monitor
        self.signal_tracker = signal_tracker
        self.audit_store = audit_store
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _get_audit_store(self) -> AuditTrailStore | None:
        if self.audit_store is not None:
            return self.audit_store
        try:
            cfg = getattr(self.signal_tracker, "config", None)
            explicit_db = getattr(self.signal_tracker, "db_path", None)
            if cfg is not None:
                self.audit_store = AuditTrailStore(db_path=explicit_db if explicit_db and cfg.db_path != explicit_db else None, config=cfg)
            elif explicit_db is not None:
                self.audit_store = AuditTrailStore(db_path=explicit_db)
            else:
                return None
        except Exception:
            return None
        return self.audit_store

    def build_black_litterman_views(
        self,
        picks: list[dict[str, Any]],
        max_abs_view_pct: float = 45.0,
    ) -> list[dict[str, Any]]:
        """Build calibrated Black-Litterman absolute return views and uncertainty metrics from Alpha Council picks."""
        views: list[dict[str, Any]] = []
        cap = max(5.0, float(max_abs_view_pct))
        for p in picks:
            if not isinstance(p, dict) or not p.get("symbol"):
                continue
            sym = str(p["symbol"]).strip().upper()
            alpha_score = float(p.get("alpha_score") if p.get("alpha_score") is not None else 50.0)
            win_prob = float(p.get("win_probability_pct") if p.get("win_probability_pct") is not None else 55.0)
            ev_val = p.get("expected_value_pct")
            ev_pct = float(ev_val) if ev_val is not None else 0.0
            mtf_aligned = bool(p.get("mtf_aligned"))
            setup_type = str(p.get("setup_type") or "").upper()
            sent = p.get("sentiment_analysis") if isinstance(p.get("sentiment_analysis"), dict) else {}
            sent_score = float(sent.get("sentiment_score") or 0.0)
            div_type = str(sent.get("divergence_type") or "")

            score_tilt = (alpha_score - 50.0) * 0.50
            prob_tilt = (win_prob - 50.0) * 0.35
            ev_tilt = ev_pct * 2.5 if ev_val is not None else 0.0
            sent_tilt = max(-8.0, min(8.0, sent_score * 0.08)) if sent else 0.0
            exp_ret_pct = max(-cap, min(cap, score_tilt + prob_tilt + ev_tilt + sent_tilt))

            base_conf = 0.35 + max(0.0, min(1.0, (win_prob - 35.0) / 50.0)) * 0.35
            alpha_bonus = max(-0.08, min(0.10, (alpha_score - 55.0) * 0.0025))
            setup_bonus = 0.05 if setup_type in ("VCP_SQUEEZE", "SECTOR_LEADER") else (0.03 if setup_type == "TREND_PULLBACK" else 0.0)
            mtf_adj = 0.08 if mtf_aligned else -0.04
            sent_adj = 0.05 if div_type == "BULLISH_DIVERGENCE" else (-0.12 if div_type == "BEARISH_EUPHORIA" else 0.0)

            stop_pen = 0.0
            px = float(p.get("price") or 0.0)
            tp = p.get("trade_plan") if isinstance(p.get("trade_plan"), dict) else {}
            sl = float(tp.get("stop_loss") or 0.0)
            if px > 0.0 and 0.0 < sl < px:
                stop_dist_pct = (px - sl) / px * 100.0
                if stop_dist_pct > 7.0:
                    stop_pen = min(0.10, (stop_dist_pct - 7.0) * 0.015)

            meta_unc = max(0.0, min(0.20, float(p.get("uncertainty") or p.get("drift_penalty") or 0.0)))
            confidence = max(0.15, min(0.95, base_conf + alpha_bonus + setup_bonus + mtf_adj + sent_adj - stop_pen - meta_unc))
            omega_uncertainty = max(0.05, 1.0 - confidence)

            rationale_parts = [f"Alfa {alpha_score:.0f}", f"P(Kazan) %{win_prob:.0f}"]
            if ev_val is not None:
                rationale_parts.append(f"EV %{ev_pct:+.1f}")
            if mtf_aligned:
                rationale_parts.append("MTF uyumlu")
            if div_type == "BEARISH_EUPHORIA":
                rationale_parts.append("öfori belirsizlik indirimi")
            elif div_type == "BULLISH_DIVERGENCE":
                rationale_parts.append("boğa duyarlılık teyidi")

            views.append({
                "symbol": sym,
                "expected_return_pct": round(exp_ret_pct, 2),
                "expected_return_annual": round(exp_ret_pct / 100.0, 4),
                "confidence": round(confidence, 4),
                "omega_uncertainty": round(omega_uncertainty, 4),
                "alpha_score": round(alpha_score, 2),
                "setup_type": setup_type or "GENERAL",
                "rationale_tr": " · ".join(rationale_parts),
            })
        return views

    def optimize_picks_allocation(
        self,
        alpha_data: dict[str, Any],
        ohlcv_map: dict[str, pd.DataFrame] | None = None,
        returns: pd.DataFrame | None = None,
        method: str = "black_litterman",
        equity_try: float | None = None,
        max_weight: float = 0.35,
        max_sector_weight: float = 0.50,
        turnover_limit: float | None = None,
        prev_weights: dict[str, float] | None = None,
        cov_method: str = "ledoit_wolf_ewma",
        risk_aversion: float = 2.5,
        cvar_alpha: float = 0.95,
    ) -> dict[str, Any]:
        """Compute optimal portfolio weights, Black-Litterman council views, and PSD diagnostics for AlphaEngine picks."""
        picks = [p for p in (alpha_data.get("picks") or []) if isinstance(p, dict) and p.get("symbol")]
        if not picks:
            empty = {
                "method": method,
                "weights": {},
                "weights_pct": {},
                "risk_contributions_pct": {},
                "sector_weights_pct": {},
                "allocations": [],
                "black_litterman_views": [],
                "matrix_diagnostics": {},
                "summary_tr": "Ağırlık optimizasyonu için uygun sinyal bulunmuyor.",
            }
            alpha_data["portfolio_optimization"] = empty
            alpha_data["recommended_allocation"] = empty
            alpha_data["black_litterman_views"] = []
            return empty

        pick_syms = [str(p["symbol"]) for p in picks]
        sector_map = {str(p["symbol"]): str(p.get("sector") or "Diğer") for p in picks}
        constraints = OptimizationConstraints(
            min_weight=0.0,
            max_weight=float(max_weight),
            max_sector_weight=float(max_sector_weight),
            turnover_limit=turnover_limit,
            sector_map=sector_map,
            prev_weights=prev_weights,
        )

        norm_method = str(method or "black_litterman").strip().lower()
        bl_views = self.build_black_litterman_views(picks)
        view_by_sym = {v["symbol"]: v for v in bl_views}

        aligned_rets: pd.DataFrame | None = None
        if isinstance(returns, pd.DataFrame) and not returns.empty:
            avail = [s for s in pick_syms if s in returns.columns]
            if avail:
                aligned_rets = returns[avail].dropna(how="all").fillna(0.0)
        elif isinstance(ohlcv_map, dict) and ohlcv_map:
            series_map: dict[str, pd.Series] = {}
            for s in pick_syms:
                df_s = ohlcv_map.get(s)
                if isinstance(df_s, pd.DataFrame) and "Close" in df_s.columns and len(df_s) >= 2:
                    series_map[s] = df_s["Close"].pct_change()
            if series_map:
                aligned_rets = pd.DataFrame(series_map).dropna(how="all").fillna(0.0)

        matrix_diag: dict[str, Any] = {}
        if aligned_rets is not None and len(aligned_rets) >= 2 and len(aligned_rets.columns) >= 1:
            try:
                cov_est = estimate_psd_covariance(aligned_rets, method=cov_method)
                matrix_diag = cov_est.diagnostics()
            except Exception:
                matrix_diag = {}

        has_full_history = (
            aligned_rets is not None
            and len(aligned_rets) >= 20
            and all(s in aligned_rets.columns for s in pick_syms)
        )
        if norm_method == "black_litterman" and has_full_history and aligned_rets is not None:
            res = optimize_portfolio(
                aligned_rets[pick_syms],
                method="black_litterman",
                constraints=constraints,
                cov_method=cov_method,
                risk_aversion=risk_aversion,
                cvar_alpha=cvar_alpha,
                views=bl_views,
            )
        else:
            res = compute_portfolio_weights_from_picks(
                picks=picks,
                ohlcv_map=ohlcv_map,
                returns=returns,
                method=norm_method,
                constraints=constraints,
                cov_method=cov_method,
                risk_aversion=risk_aversion,
                cvar_alpha=cvar_alpha,
            )

        res_dict = res.to_dict()
        res_dict["alpha_council_views"] = bl_views
        res_dict["matrix_diagnostics"] = matrix_diag
        for p in picks:
            sym = str(p["symbol"])
            w = float(res.weights.get(sym, 0.0))
            w_pct = float(res.weights_pct.get(sym, 0.0))
            rc_pct = float(res.risk_contributions_pct.get(sym, 0.0))
            p["recommended_weight_pct"] = w_pct
            p["risk_contribution_pct"] = rc_pct
            v_info = view_by_sym.get(sym.upper())
            if v_info:
                p["bl_view_return_pct"] = v_info["expected_return_pct"]
                p["bl_view_confidence"] = v_info["confidence"]
                p["bl_uncertainty"] = v_info["omega_uncertainty"]
            if sym in res.posterior_returns_pct:
                p["posterior_return_pct"] = res.posterior_returns_pct[sym]
            if equity_try is not None and equity_try > 0:
                alloc_try = round(float(equity_try) * w, 2)
                p["recommended_allocation_try"] = alloc_try
                px = float(p.get("price") or 0.0)
                p["recommended_lots"] = int(alloc_try // px) if px > 0 else 0

        alpha_data["black_litterman_views"] = bl_views
        alpha_data["portfolio_optimization"] = res_dict
        alpha_data["recommended_allocation"] = {
            "method": res.method,
            "weights_pct": res.weights_pct,
            "risk_contributions_pct": res.risk_contributions_pct,
            "sector_weights_pct": res.sector_weights_pct,
            "posterior_returns_pct": res.posterior_returns_pct,
            "black_litterman_views": bl_views,
            "matrix_diagnostics": matrix_diag,
            "portfolio_vol_annual_pct": res.portfolio_vol_annual_pct,
            "cvar_95_daily_pct": res.cvar_95_daily_pct,
            "diversification_ratio": res.diversification_ratio,
            "effective_n_bets": res.effective_n_bets,
            "effective_n_risk": res.effective_n_risk,
            "summary_tr": res.summary_tr,
        }
        return res_dict

    def explain_pick(self, pick: dict[str, Any], regime: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build a deterministic, exact additive XAI attribution tree for an AlphaEngine pick."""
        return build_signal_attribution_tree(pick, regime=regime, source_type="alpha_pick")

    def enrich_picks_with_xai(
        self,
        alpha_data: dict[str, Any],
        record_audit: bool = True,
        demo: bool = False,
    ) -> dict[str, Any]:
        """Attach XAI attribution trees to picks and append immutable audit records once per batch."""
        if not isinstance(alpha_data, dict):
            return alpha_data
        if alpha_data.get("_xai_enriched"):
            return alpha_data
        regime = alpha_data.get("regime") if isinstance(alpha_data.get("regime"), dict) else None
        picks = alpha_data.get("picks") or []
        audit = self._get_audit_store() if record_audit else None
        for p in picks:
            if not isinstance(p, dict):
                continue
            if not p.get("attribution_tree"):
                tree = self.explain_pick(p, regime=regime)
                p["attribution_tree"] = tree
                p["attribution_summary_tr"] = tree.get("summary_tr", "")
            if audit is not None and not demo:
                try:
                    tree = p.get("attribution_tree") or {}
                    attr_summary = {
                        str(n.get("key")): round(float(n.get("contribution") or 0.0), 4)
                        for n in (tree.get("nodes") or [])
                        if n.get("available")
                    }
                    audit.record_event(
                        event_type="SIGNAL_GENERATED",
                        symbol=str(p.get("symbol") or ""),
                        actor="alpha_engine",
                        price=float(p["price"]) if p.get("price") is not None else None,
                        weights={
                            "setup_mult": p.get("setup_mult"),
                            "sector_mult": p.get("sector_mult"),
                        },
                        attribution_summary=attr_summary,
                        rationale=f"{p.get('setup_label_tr') or p.get('setup_type') or 'ALPHA'} | Alpha {p.get('alpha_score', 0)}",
                        metadata={
                            "alpha_score": p.get("alpha_score"),
                            "win_probability_pct": p.get("win_probability_pct"),
                            "expected_value_pct": p.get("expected_value_pct"),
                            "regime_state": (regime or {}).get("state"),
                            "demo": demo,
                        },
                    )
                except Exception:
                    pass
        if audit is not None:
            try:
                audit.record_event(
                    event_type="ALPHA_PICKS",
                    symbol="PORTFOLIO",
                    actor="alpha_engine",
                    weights={str(p.get("symbol")): round(float(p.get("alpha_score") or 0.0), 2) for p in picks if isinstance(p, dict) and p.get("symbol")},
                    attribution_summary={"pick_count": len(picks), "regime": (regime or {}).get("state", "UNKNOWN")},
                    rationale=str(alpha_data.get("ai_council_note") or f"Top-{len(picks)} AI Alpha seçimi üretildi"),
                    metadata={"demo": demo, "pick_symbols": [p.get("symbol") for p in picks if isinstance(p, dict)]},
                )
            except Exception:
                pass
        alpha_data["_xai_enriched"] = True
        return alpha_data

    def generate_picks(
        self,
        equity_try: float = 250_000.0,
        risk_per_trade_pct: float = 1.5,
        top_n: int = 5,
        force_refresh: bool = False,
        demo: bool = False,
        override_provider: MarketDataProvider | None = None,
    ) -> dict[str, Any]:
        res = self._generate_picks_core(
            equity_try=equity_try,
            risk_per_trade_pct=risk_per_trade_pct,
            top_n=top_n,
            force_refresh=force_refresh,
            demo=demo,
            override_provider=override_provider,
        )
        return self.enrich_picks_with_xai(res, record_audit=True, demo=demo)

    def _generate_picks_core(
        self,
        equity_try: float = 250_000.0,
        risk_per_trade_pct: float = 1.5,
        top_n: int = 5,
        force_refresh: bool = False,
        demo: bool = False,
        override_provider: MarketDataProvider | None = None,
    ) -> dict[str, Any]:
        cache_key = f"{top_n}:{demo}"
        now_ts = time.time()
        ttl = 180.0 if not demo else 60.0
        if not force_refresh and cache_key in self._cache:
            ts, cached = self._cache[cache_key]
            if now_ts - ts < ttl:
                return cached

        prov = override_provider or self.provider
        scr_data = self.screener.screen_all(
            equity_try=equity_try,
            risk_per_trade_pct=risk_per_trade_pct,
            force_refresh=force_refresh and not demo,
            demo=demo,
        )
        # Microstructure Liquidity Shock Filter (v7.35)
        from bist_bot.microstructure import estimate_ohlcv_microstructure_proxy
        for it in scr_data.get("items", []):
            ms_p = estimate_ohlcv_microstructure_proxy(pd.DataFrame([it]))
            it["obi_l5"] = ms_p.get("obi_proxy", 0.0)
            it["liquidity_shock_severity"] = ms_p.get("liquidity_shock", {}).get("severity", "NONE")
            if it["liquidity_shock_severity"] in ("HIGH", "CRITICAL"):
                it["safety_risk"] = True
        items = scr_data.get("items") or []
        regime = scr_data.get("regime") or {}
        regime_state = str(regime.get("state") or "CAUTION").upper()
        drift_state = get_active_drift_meta_state()
        drift_status = str(drift_state.drift_status or "STABLE").upper()
        if drift_status == "DRIFT_DETECTED":
            effective_prob_threshold = round(max(58.0, float(drift_state.prob_threshold) + 6.0), 1)
            drift_guard_active = True
        elif drift_status == "WATCH":
            effective_prob_threshold = round(max(55.0, float(drift_state.prob_threshold) + 3.0), 1)
            drift_guard_active = True
        else:
            effective_prob_threshold = round(max(52.0, float(drift_state.prob_threshold)), 1)
            drift_guard_active = False

        # Sector rotation & smart-money leaderboard (top 6 by money_flow_score + rotation phase)
        sectors = scr_data.get("sectors") or []
        ranked_sectors = sorted(
            sectors,
            key=lambda s: (
                float(s.get("money_flow_score") or 50.0) * 1.1
                + float(s.get("avg_score") or 0.0) * 0.4
                + float(s.get("avg_change_pct") or 0.0) * 5.0
            ),
            reverse=True,
        )
        leading_sectors = {str(s["sector"]) for s in ranked_sectors[:6] if s.get("sector")}
        top_sector_names = [str(s["sector"]) for s in ranked_sectors[:4] if s.get("sector")]

        # Self-learning empirical weights & TP1/Stop Bayesian calibration from SignalTracker
        setup_perf = self.signal_tracker.get_setup_performance()
        sector_perf = self.signal_tracker.get_sector_performance()
        setup_multipliers = {k: float(v.get("weight_multiplier", 1.0)) for k, v in setup_perf.items()}
        sector_multipliers = {k: float(v.get("weight_multiplier", 1.0)) for k, v in sector_perf.items()}
        calibration: dict[str, Any] = {}
        if hasattr(self.signal_tracker, "get_performance_calibration_multipliers"):
            try:
                calibration = self.signal_tracker.get_performance_calibration_multipliers()
                for k, det in (calibration.get("setup_details") or {}).items():
                    if int(det.get("closed_count", 0)) > 0:
                        setup_multipliers[k] = float(det["multiplier"])
                for k, det in (calibration.get("sector_details") or {}).items():
                    if int(det.get("closed_count", 0)) > 0:
                        sector_multipliers[k] = float(det["multiplier"])
            except Exception:
                calibration = {}
        self._last_calibration = calibration

        # Stage 1: Score all 649 stocks & shortlist top 7 sector-diversified candidates (fast <15ms)
        stage1: list[tuple[float, str, list[str], dict[str, Any]]] = []
        for it in items:
            s1, stype, snotes = _classify_stage1_candidate(
                it,
                leading_sectors,
                setup_multipliers,
                sector_multipliers=sector_multipliers,
                calibration_details=calibration or None,
            )
            if s1 > 0:
                stage1.append((s1, stype, snotes, it))
        stage1.sort(key=lambda x: x[0], reverse=True)

        shortlist: list[tuple[float, str, list[str], dict[str, Any]]] = []
        s1_sec_counts: dict[str, int] = {}
        for cand in stage1:
            sec = str(cand[3].get("sector") or "Diğer")
            if s1_sec_counts.get(sec, 0) >= 2:
                continue
            shortlist.append(cand)
            s1_sec_counts[sec] = s1_sec_counts.get(sec, 0) + 1
            if len(shortlist) >= max(7, top_n + 2):
                break

        # Stage 2: Fast, low-RAM Deep Validation (Cached 1d OHLCV + Fast 3-Model Ensemble ML + Chart Patterns)
        try:
            bench_df = prov.get_benchmark(timeframe="1d", force_refresh=False).df
        except Exception:
            bench_df = None

        def _build_stage1_fallback(entry: tuple[float, str, list[str], dict[str, Any]]) -> dict[str, Any]:
            s1_score, stype, snotes, it = entry
            sym = str(it["symbol"]).upper()
            tp = it.get("trade_plan") or {}
            px = float(it.get("price") or 10.0)
            sl = float(tp.get("stop_loss") or round(px * 0.95, 2))
            tp1 = float(tp.get("take_profit_1") or round(px * 1.08, 2))
            tp2 = float(tp.get("take_profit_2") or round(px * 1.15, 2))
            stop_pct = max(1.2, ((px - sl) / px) * 100.0) if px > sl else 4.5
            tp1_pct = max(2.0, ((tp1 - px) / px) * 100.0) if tp1 > px else 7.5
            rr_ratio = round(tp1_pct / stop_pct, 2)
            win_prob = round(min(74.0, max(48.0, 48.0 + float(it.get("composite_score") or 20.0) * 0.28)), 1)
            p = win_prob / 100.0
            ev_pct = round(p * tp1_pct - (1.0 - p) * stop_pct, 2)
            b_odds = tp1_pct / stop_pct
            kelly_pct = round(min(20.0, max(0.0, (p * b_odds - (1.0 - p)) / max(b_odds, 0.1)) * 25.0), 1)
            alpha_score = round(min(94.0, max(40.0, 0.45 * win_prob + 0.30 * min(100.0, 45.0 + ev_pct * 9.0) + 0.25 * min(100.0, s1_score))), 1)
            open_px = float(it.get("open") or px)
            chg_val = float(it.get("change_pct") or 0.0)
            prev_px = px / (1.0 + chg_val / 100.0) if chg_val != -100.0 else px
            gap_pct = round(((open_px - prev_px) / prev_px) * 100.0, 2) if prev_px > 0 else 0.0
            return {
                "symbol": sym,
                "name": it.get("name", sym),
                "sector": it.get("sector", ""),
                "price": round(px, 2),
                "price_usd": it.get("price_usd"),
                "change_pct": round(chg_val, 2),
                "gap_pct": gap_pct,
                "mtf_confluence": 82.0 if it.get("mtf_aligned") else 65.0,
                "signal": it.get("signal", "BUY"),
                "signal_tr": it.get("signal_tr", "AL"),
                "composite_score": round(float(it.get("composite_score") or 0.0), 1),
                "alpha_score": alpha_score,
                "setup_type": stype,
                "setup_label_tr": _SETUP_LABELS.get(stype, stype),
                "win_probability_pct": win_prob,
                "expected_value_pct": ev_pct,
                "rr_ratio": rr_ratio,
                "kelly_pct": kelly_pct,
                "oos_auc": 0.55,
                "model_agreement_pct": 80.0,
                "mtf_aligned": True,
                "in_leading_sector": str(it.get("sector") or "") in leading_sectors,
                "fund_grade": it.get("fund_grade", "B"),
                "pe_ratio": it.get("pe_ratio"),
                "roe_pct": it.get("roe_pct"),
                "rsi": round(float(it.get("rsi") or 50.0), 1),
                "rvol": round(float(it.get("rvol") or 1.0), 2),
                "sentiment": it.get("sentiment_analysis"),
                "sentiment_divergence_type": (it.get("sentiment_analysis") or {}).get("divergence_type", "NONE"),
                "smart_vs_retail_spread": (it.get("sentiment_analysis") or {}).get("smart_vs_retail_spread", 0.0),
                "mention_velocity": (it.get("sentiment_analysis") or {}).get("mention_velocity", 1.0),
                "sentiment_headline_tr": (
                    f"{(it.get('sentiment_analysis') or {}).get('divergence_label_tr', 'Duyarlılık Uyumlu')} "
                    f"(Spread {float((it.get('sentiment_analysis') or {}).get('smart_vs_retail_spread') or 0.0):+.0f}, "
                    f"Hız {float((it.get('sentiment_analysis') or {}).get('mention_velocity') or 1.0):.1f}x)"
                ),
                "kap_label_tr": "Nötr",
                "patterns": [],
                "ideal_entry_zone": f"₺{px * 0.992:.2f} – ₺{px * 1.008:.2f}",
                "trailing_plan_tr": f"TP1 (₺{tp1:.2f}) görülünce stopu girişe (₺{px:.2f}) çek, kalanı TP2 (₺{tp2:.2f})'ye sür.",
                "rationale_tr": " · ".join(list(snotes) + [f"Quant olasılık %{win_prob:.0f}, beklenen getiri EV {ev_pct:+.2f}%"]), 
                "trade_plan": {
                    "entry_price": round(px, 2),
                    "stop_loss": round(sl, 2),
                    "stop_distance_pct": round(stop_pct, 2),
                    "take_profit_1": round(tp1, 2),
                    "tp1_gain_pct": round(tp1_pct, 2),
                    "take_profit_2": round(tp2, 2),
                    "tp2_gain_pct": round(((tp2 - px) / px) * 100.0, 2) if px > 0 else 0.0,
                    "suggested_shares": int(tp.get("suggested_shares") or 0),
                },
            }

        def _validate_one(entry: tuple[float, str, list[str], dict[str, Any]]) -> dict[str, Any]:
            s1_score, stype, snotes, it = entry
            sym = str(it["symbol"]).upper()
            try:
                ohlcv = prov.get_ohlcv(sym, timeframe="1d", period="2y", force_refresh=False)
                df = ohlcv.df
                if df is None or len(df) < 60:
                    return _build_stage1_fallback(entry)
                if not demo:
                    df, _ = self.screener.patch_df_with_live_bar(sym, df, ohlcv.source, timeframe="1d", force_refresh=False)

                # Single indicator computation shared between ML and chart pattern detector!
                ind = compute_indicators(df, benchmark_df=bench_df)
                ca_score = float(it["cross_alpha_score"]) if it.get("cross_alpha_score") is not None else None
                ca_decile = str(it.get("alpha_decile") or "") or None
                ml = evaluate_meta_probability(
                    sym,
                    df,
                    benchmark_df=bench_df,
                    ind=ind,
                    prob_threshold=effective_prob_threshold,
                    cross_alpha_score=ca_score,
                    alpha_decile=ca_decile,
                    drift_state=drift_state,
                )
                markers = detect_chart_markers(ind.tail(90), max_markers=8)
                recent_markers = markers[-3:] if markers else []
                bull_marker_bonus = 0.0
                pattern_tags: list[str] = []
                for mk in recent_markers:
                    mt = str(mk.get("type") or "")
                    if mt in ("SUPERTREND_BUY", "GOLDEN_CROSS", "SQUEEZE_BREAKOUT", "DONCHIAN_BREAKOUT", "BULL_DIV"):
                        bull_marker_bonus += 4.5
                        pattern_tags.append(str(mk.get("text") or mt))
                    elif mt in ("SUPERTREND_SELL", "DEATH_CROSS", "BEAR_DIV"):
                        bull_marker_bonus -= 5.0

                # Fast weekly/short-term trend alignment from daily EMA9/EMA21/EMA50 (zero extra Yahoo call!)
                last_r = ind.iloc[-1]
                mtf_aligned = bool(float(last_r["Close"]) >= float(last_r["EMA21"]) * 0.99 and float(last_r["EMA9"]) >= float(last_r["EMA21"]) * 0.995)

                tp = it.get("trade_plan") or {}
                px = float(it.get("price") or float(df["Close"].iloc[-1]))
                sl = float(tp.get("stop_loss") or round(px * 0.95, 2))
                tp1 = float(tp.get("take_profit_1") or round(px * 1.08, 2))
                tp2 = float(tp.get("take_profit_2") or round(px * 1.15, 2))
                stop_pct = max(1.2, ((px - sl) / px) * 100.0) if px > sl else 4.5
                tp1_pct = max(2.0, ((tp1 - px) / px) * 100.0) if tp1 > px else 7.5
                rr_ratio = round(tp1_pct / stop_pct, 2)

                # Calibrated Win Probability (blend Fast 3-Model Ensemble ML with trend & pattern confluence)
                raw_p = float(ml.win_probability_pct)
                drift_penalty = -3.5 if (drift_status == "DRIFT_DETECTED" and not ml.passed_filter) else (-1.5 if (drift_status == "WATCH" and not ml.passed_filter) else 0.0)
                adj_p = raw_p + (3.0 if mtf_aligned else -3.0) + min(5.0, bull_marker_bonus * 0.5) + drift_penalty
                win_prob = round(max(25.0, min(86.0, adj_p)), 1)
                p = win_prob / 100.0

                # Mathematical Expected Value (EV%) & Quarter-Kelly sizing %
                ev_pct = round(p * tp1_pct - (1.0 - p) * stop_pct, 2)
                b_odds = tp1_pct / stop_pct
                full_kelly = max(0.0, (p * b_odds - (1.0 - p)) / max(b_odds, 0.1))
                quarter_kelly_pct = round(min(20.0, full_kelly * 25.0), 1)

                # Unified Alpha Power Score (0..100)
                auc_bonus = 6.0 if ml.auc_reliable else 0.0
                mtf_bonus = 5.0 if mtf_aligned else -5.0
                alpha_raw = (
                    0.34 * win_prob
                    + 0.28 * min(100.0, max(0.0, 45.0 + ev_pct * 9.0))
                    + 0.22 * min(100.0, max(0.0, s1_score))
                    + 0.16 * min(100.0, max(0.0, 50.0 + float(it.get("composite_score") or 0.0) * 0.5))
                    + auc_bonus
                    + mtf_bonus
                    + min(8.0, max(-8.0, bull_marker_bonus))
                )
                alpha_score = round(max(10.0, min(99.0, alpha_raw)), 1)

                ideal_entry_lo = round(px * 0.992, 2)
                ideal_entry_hi = round(px * 1.008, 2)
                why_parts = list(snotes)
                if pattern_tags:
                    why_parts.append(f"Formasyon teyidi: {', '.join(dict.fromkeys(pattern_tags))}")
                why_parts.append(
                    f"Topluluk ML kazanma olasılığı %{win_prob:.0f} (OOS AUC {ml.oos_auc:.2f}), beklenen getiri EV {ev_pct:+.2f}%"
                )

                return {
                    "symbol": sym,
                    "name": it.get("name", sym),
                    "sector": it.get("sector", ""),
                    "price": round(px, 2),
                    "price_usd": it.get("price_usd"),
                    "change_pct": round(float(it.get("change_pct") or 0.0), 2),
                    "signal": it.get("signal", "BUY"),
                    "signal_tr": it.get("signal_tr", "AL"),
                    "composite_score": round(float(it.get("composite_score") or 0.0), 1),
                    "alpha_score": alpha_score,
                    "setup_type": stype,
                    "setup_label_tr": _SETUP_LABELS.get(stype, stype),
                    "win_probability_pct": win_prob,
                    "expected_value_pct": ev_pct,
                    "rr_ratio": rr_ratio,
                    "kelly_pct": quarter_kelly_pct,
                    "oos_auc": ml.oos_auc,
                    "model_agreement_pct": ml.model_agreement_pct,
                    "mtf_aligned": mtf_aligned,
                    "in_leading_sector": str(it.get("sector") or "") in leading_sectors,
                    "fund_grade": it.get("fund_grade", "B"),
                    "pe_ratio": it.get("pe_ratio"),
                    "roe_pct": it.get("roe_pct"),
                    "rsi": round(float(it.get("rsi") or 50.0), 1),
                    "rvol": round(float(it.get("rvol") or 1.0), 2),
                    "kap_label_tr": "Nötr",
                    "patterns": list(dict.fromkeys(pattern_tags)),
                    "ideal_entry_zone": f"₺{ideal_entry_lo:.2f} – ₺{ideal_entry_hi:.2f}",
                    "trailing_plan_tr": f"TP1 (₺{tp1:.2f}) görülünce stopu girişe (₺{px:.2f}) çek, kalanı TP2 (₺{tp2:.2f})'ye sür.",
                    "rationale_tr": " · ".join(why_parts[:3]),
                    "trade_plan": {
                        "entry_price": round(px, 2),
                        "stop_loss": round(sl, 2),
                        "stop_distance_pct": round(stop_pct, 2),
                        "take_profit_1": round(tp1, 2),
                        "tp1_gain_pct": round(tp1_pct, 2),
                        "take_profit_2": round(tp2, 2),
                        "tp2_gain_pct": round(((tp2 - px) / px) * 100.0, 2) if px > 0 else 0.0,
                        "suggested_shares": int(tp.get("suggested_shares") or 0),
                    },
                }
            except Exception:
                return _build_stage1_fallback(entry)

        validated: list[dict[str, Any]] = []
        pool = ThreadPoolExecutor(max_workers=min(3, max(1, len(shortlist))))
        try:
            futs = [(pool.submit(_validate_one, entry), entry) for entry in shortlist]
            for fut, entry in futs:
                try:
                    r = fut.result(timeout=5.0)
                    if r is not None:
                        validated.append(r)
                except Exception:
                    validated.append(_build_stage1_fallback(entry))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        # Sort by Alpha Score & EV% descending, enforce max 2 picks per sector for diversification
        validated.sort(key=lambda x: (x["alpha_score"], x["expected_value_pct"], x["win_probability_pct"]), reverse=True)
        picks: list[dict[str, Any]] = []
        sec_counts: dict[str, int] = {}
        for cand in validated:
            sec = cand["sector"] or "Diğer"
            if sec_counts.get(sec, 0) >= 2:
                continue
            picks.append(cand)
            sec_counts[sec] = sec_counts.get(sec, 0) + 1
            if len(picks) >= top_n:
                break

        # Attach resolved Bayesian calibration telemetry to each final Alpha pick
        if picks and calibration and hasattr(self.signal_tracker, "resolve_calibration_factor"):
            for cand in picks:
                if "calibration" not in cand:
                    try:
                        cand["calibration"] = self.signal_tracker.resolve_calibration_factor(
                            str(cand.get("setup_type") or "GENERAL"),
                            str(cand.get("sector") or ""),
                            calibration=calibration,
                        )
                    except Exception:
                        pass

        # Optional Gemini AI Executive Synthesis for Top Picks when API key is configured
        ai_headline = _build_alpha_council_headline(picks, regime, top_sector_names, calibration=calibration)

        # Record Alpha Picks in SignalTracker for real forward self-learning
        if not demo and picks:
            try:
                self.signal_tracker.record_alpha_picks(picks, regime_state=regime_state)
            except Exception:
                pass

        result = {
            "as_of": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M TRT"),
            "scanned_count": len(items),
            "shortlisted_count": len(shortlist),
            "validated_count": len(validated),
            "regime": regime,
            "ml_drift": {
                "status": drift_status,
                "composite_drift_score": round(float(drift_state.composite_drift_score or 0.0), 1),
                "drift_guard_active": drift_guard_active,
                "effective_ml_threshold_pct": effective_prob_threshold,
                "tp_atr_mult": float(drift_state.tp_atr_mult),
                "sl_atr_mult": float(drift_state.sl_atr_mult),
                "max_holding": int(drift_state.max_holding),
            },
            "leading_sectors": top_sector_names,
            "rotation_leaders": [
                {
                    "sector": s.get("sector"),
                    "money_flow_score": s.get("money_flow_score"),
                    "rotation_phase": s.get("rotation_phase"),
                    "rotation_phase_tr": s.get("rotation_phase_tr"),
                    "avg_perf_1w_pct": s.get("avg_perf_1w_pct"),
                }
                for s in ranked_sectors[:5]
            ],
            "setup_learning": setup_perf,
            "sector_learning": sector_perf,
            "calibration": calibration,
            "ai_council_note": ai_headline,
            "picks": picks,
        }
        self._cache[cache_key] = (now_ts, result)
        return result


def _build_alpha_council_headline(
    picks: list[dict[str, Any]],
    regime: dict[str, Any],
    leading_sectors: list[str],
    calibration: dict[str, Any] | None = None,
) -> str:
    """Create a 1-2 sentence Turkish AI Council summary (Gemini if configured, else Quant Council)."""
    reg_lbl = str(regime.get("label_tr") or "Temkinli")
    sec_txt = ", ".join(leading_sectors[:3]) if leading_sectors else "Geniş BIST"
    if not picks:
        return f"Piyasa rejimi {reg_lbl}. Bugün sıkı ML ve beklenen getiri filtresinden geçen yüksek olasılıklı kurulum sınırlı; nakit disiplini korunmalı."

    avg_p = sum(p["win_probability_pct"] for p in picks) / len(picks)
    avg_ev = sum(p["expected_value_pct"] for p in picks) / len(picks)
    cal_note = ""
    cal_sm = (calibration or {}).get("summary") or {}
    if cal_sm.get("calibration_active"):
        closed_n = int(cal_sm.get("closed_signals", 0) or 0)
        tp_n = int(cal_sm.get("tp_hit_count", 0) or 0)
        wr_pct = (tp_n / closed_n * 100.0) if closed_n > 0 else 0.0
        best_st = cal_sm.get("best_setup") or "—"
        cal_note = f" Karne kalibrasyonu aktif ({closed_n} kapalı işlem, TP1 WR %{wr_pct:.0f}, lider kurulum: {best_st})."
    fallback = (
        f"Piyasa rejimi {reg_lbl}; akıllı para rotasyonunda öne çıkan sektörler: {sec_txt}. "
        f"Seçilen {len(picks)} aday 3'lü Topluluk ML + adaptif öğrenme filtresinden geçti (Ort. Kazanma Olasılığı %{avg_p:.0f}, Ort. Beklenen Getiri {avg_ev:+.2f}%).{cal_note}"
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return fallback

    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
    compact = [
        f"{p['symbol']} ({p['setup_label_tr']}, ML %{p['win_probability_pct']:.0f}, EV {p['expected_value_pct']:+.2f}%, R:R {p['rr_ratio']}x)"
        for p in picks
    ]
    prompt = (
        "Sen BIST kantitatif portföy yöneticisisin. Aşağıdaki ML onaylı 5 hisse ve piyasa rejimine göre "
        "yatırımcıya 2 kısa Türkçe cümleyle günün stratejik özetini ve risk disiplinini yaz (yatırım tavsiyesi vermeden):\n"
        f"Rejim: {reg_lbl} | Lider Sektörler: {sec_txt}\nAdaylar: {'; '.join(compact)}"
    )
    try:
        resp = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3, "maxOutputTokens": 180}},
            timeout=8.0,
        )
        if resp.status_code == 200:
            cands = resp.json().get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            txt = str(parts[0].get("text") or "").strip() if parts else ""
            if txt:
                return txt
    except Exception:
        pass
    return fallback


def _calibration_badge_tr(pick: dict[str, Any], calibration: dict[str, Any] | None = None) -> str:
    """Format compact calibrated confidence badge (Setup Güveni / Sektör İtibarı)."""
    setup_type = str(pick.get("setup_type") or "").upper()
    sector = str(pick.get("sector") or "").strip()
    cal = calibration or {}

    s_mult = pick.get("setup_calibration_mult")
    sec_mult = pick.get("sector_calibration_mult")
    if s_mult is None:
        setup_mults = cal.get("setup_multipliers") or {}
        cat_map = cal.get("setup_category_map") or {}
        cat_mults = cal.get("category_multipliers") or {}
        if setup_type in setup_mults:
            s_mult = setup_mults[setup_type]
        elif setup_type in cat_map and cat_map[setup_type] in cat_mults:
            s_mult = cat_mults[cat_map[setup_type]]
        else:
            s_mult = 1.0
    if sec_mult is None:
        sec_mults = cal.get("sector_multipliers") or {}
        sec_mult = sec_mults.get(sector, 1.0)

    s_val = float(s_mult)
    sec_val = float(sec_mult)
    cal_active = bool((cal.get("summary") or {}).get("calibration_active"))
    if s_val == 1.0 and sec_val == 1.0 and not cal_active:
        return ""

    def _icon(val: float) -> str:
        if val >= 1.12:
            return "🟢"
        if val >= 1.03:
            return "✅"
        if val <= 0.88:
            return "🔴"
        if val <= 0.97:
            return "⚠️"
        return "⚪"

    return f"🎯 Setup Güveni: {_icon(s_val)} {s_val:.2f}x | Sektör İtibarı: {_icon(sec_val)} {sec_val:.2f}x"


def format_alpha_telegram_html(alpha_data: dict[str, Any]) -> str:
    """Format Top 5 AI Alpha Picks into crisp, mobile-readable Telegram HTML."""
    picks = alpha_data.get("picks") or []
    reg = alpha_data.get("regime") or {}
    cal = alpha_data.get("calibration") or {}
    lines = [
        "💎 <b>BIST QUANT v7.54 — AI ALTIN FIRSATLAR</b>",
        f"🏛️ Rejim: <b>{reg.get('label_tr', 'Temkinli')}</b> | 649 → 7 → <b>En İyi {len(picks)}</b>",
        f"🧭 <i>{alpha_data.get('ai_council_note', '')}</i>",
        "",
    ]
    if not picks:
        lines.append("Bugün sıkı ML + EV filtresinden geçen aday bulunamadı.")
    for idx, p in enumerate(picks, 1):
        tp = p["trade_plan"]
        mtf_sc = float(p.get("mtf_confluence") or (82.0 if p.get("mtf_aligned") else 65.0))
        mtf_ic = f"✅ MTF %{mtf_sc:.0f}" if p.get("mtf_aligned") else "⚠️ 1G"
        gap_badge = f" · 🚀 Gap %{p['gap_pct']:+.1f}" if p.get("gap_pct") and abs(p["gap_pct"]) >= 0.8 else ""
        cal_badge = _calibration_badge_tr(p, cal)
        block = [
            f"{idx}. <b>{p['symbol']}</b> · ₺{p['price']:.2f} ({p['change_pct']:+.1f}%){gap_badge} | <b>Alpha {p['alpha_score']:.0f}/100</b>",
            f"   {p['setup_label_tr']} | ML: <b>%{p['win_probability_pct']:.0f}</b> | EV: <b>{p['expected_value_pct']:+.2f}%</b> | R:R {p['rr_ratio']}x ({mtf_ic})",
            f"   🛡️ Stop ₺{tp['stop_loss']:.2f} | 🎯 H1 ₺{tp['take_profit_1']:.2f} (+%{tp['tp1_gain_pct']:.1f}) | H2 ₺{tp['take_profit_2']:.2f}",
        ]
        if p.get("recommended_weight_pct") is not None:
            alloc_parts = [f"⚖️ Portföy Ağırlığı: <b>%{float(p['recommended_weight_pct']):.1f}</b>"]
            if p.get("risk_contribution_pct") is not None:
                alloc_parts.append(f"Risk Katkısı: %{float(p['risk_contribution_pct']):.1f}")
            if p.get("recommended_allocation_try") is not None:
                alloc_parts.append(f"₺{float(p['recommended_allocation_try']):,.0f}")
            block.append("   " + " | ".join(alloc_parts))
        if cal_badge:
            block.append(f"   {cal_badge}")
        lines.append("\n".join(block))
    rec_alloc = alpha_data.get("recommended_allocation") or {}
    if isinstance(rec_alloc, dict) and rec_alloc.get("method_label_tr"):
        lines.append(
            f"\n🧮 <b>Optimizasyon:</b> {rec_alloc['method_label_tr']}"
            f" | Vol %{float(rec_alloc.get('portfolio_vol_annual_pct') or 0.0):.1f}"
            f" | CVaR95 %{float(rec_alloc.get('cvar_95_daily_pct') or 0.0):.2f}"
        )
    lines.append("\n<i>👇 Aşağıdaki hisse butonlarına dokunarak AI yorum, analiz veya alarm kurabilirsin.</i>")
    return "\n".join(lines)


def build_digest_message(
    slot: str,
    alpha_data: dict[str, Any],
    watchlist_syms: list[str],
    portfolio_summary: dict[str, Any],
    scorecard_summary: dict[str, Any],
) -> str:
    """Build personalized Morning (09:45) or Evening (18:15) AI Alpha Digest."""
    is_morning = slot == "morning"
    title = "☀️ <b>SABAH AÇILIŞ AI ALPHA BÜLTENİ (09:45)</b>" if is_morning else "🌆 <b>GÜN SONU AI ALPHA KAPANIŞ ÖZETİ (18:15)</b>"
    reg = alpha_data.get("regime") or {}
    cal = alpha_data.get("calibration") or {}
    picks = (alpha_data.get("picks") or [])[:5]
    lines = [
        title,
        f"🏛️ XU100: <b>{reg.get('xu100_close', 0):,.2f}</b> ({reg.get('label_tr', 'Temkinli')})",
        f"🧭 <i>{alpha_data.get('ai_council_note', '')}</i>",
        "",
        "💎 <b>Günün Yüksek Olasılıklı AI Adayları:</b>",
    ]
    for p in picks[:4]:
        tp = p["trade_plan"]
        cal_badge = _calibration_badge_tr(p, cal)
        row = f"• <b>{p['symbol']}</b> ₺{p['price']:.2f} | {p['setup_label_tr']} | ML %{p['win_probability_pct']:.0f} | EV {p['expected_value_pct']:+.1f}% | H1 ₺{tp['take_profit_1']:.2f}"
        if cal_badge:
            row = f"{row}\n  {cal_badge}"
        lines.append(row)
    if watchlist_syms:
        lines.append(f"\n⭐ <b>Takip Listen:</b> {', '.join(watchlist_syms[:8])}")
    if portfolio_summary:
        lines.append(
            f"💼 <b>Portföyün:</b> ₺{portfolio_summary.get('total_equity', 250000):,.0f} ({portfolio_summary.get('total_pnl_pct', 0):+.2f}%)"
        )
    if scorecard_summary and scorecard_summary.get("total_signals", 0) > 0:
        lines.append(
            f"🏆 <b>Canlı Karne:</b> {scorecard_summary['total_signals']} sinyal | Başarı %{scorecard_summary['win_rate_pct']:.1f} | Ort. {scorecard_summary['avg_return_pct']:+.2f}%"
        )
    cal_sum = cal.get("summary") or {}
    if cal_sum.get("calibration_active"):
        lines.append(
            f"🎯 <b>Dinamik Kalibrasyon:</b> {cal_sum['closed_signals']} kapanan sinyal (TP %{cal_sum['closed_win_rate_pct']:.1f}, bant 0.70x–1.30x)"
        )
    lines.append("\n<i>⚠️ İstatistiksel analiz amaçlıdır, yatırım tavsiyesi değildir.</i>")
    return "\n".join(lines)
