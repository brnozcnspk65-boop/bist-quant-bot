"""BIST Fundamental Ratios (F/K, PD/DD, ROE, Growth) & VBTS/Volatility Safety Guard."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.universe import normalize_symbol, to_yahoo_symbol


@dataclass
class FundamentalProfile:
    symbol: str
    pe_ratio: float | None = None            # F/K
    pb_ratio: float | None = None            # PD/DD
    roe_pct: float | None = None             # Özsermaye Kârlılığı %
    roa_pct: float | None = None             # Aktif Kârlılığı %
    asset_turnover: float | None = None       # Varlık Devir Hızı
    operating_margin_pct: float | None = None # Faaliyet Marjı %
    gross_margin_pct: float | None = None     # Brüt Kâr Marjı %
    revenue_growth_pct: float | None = None  # Satış Büyümesi %
    earnings_growth_pct: float | None = None # Net Kâr Büyümesi %
    debt_to_equity: float | None = None      # Borç / Özsermaye
    current_ratio: float | None = None       # Cari Oran
    dividend_yield_pct: float | None = None  # Temettü Verimi %
    market_cap_try: float | None = None      # Piyasa Değeri (₺)
    quality_score: float = 50.0              # 0..100
    grade: str = "B"                         # A, B, C
    grade_label_tr: str = "Dengeli"
    highlights: list[str] = field(default_factory=list)
    source: str = "unavailable"
    piotroski_like_score: int = 0            # 0..9
    balance_sheet_quality_score: float = 50.0  # 0..100
    quality_grade: str = "C"                 # A..F
    pillar_scores: dict[str, float] = field(default_factory=dict)
    piotroski_breakdown: dict[str, bool] = field(default_factory=dict)
    inflation_value_trap: dict[str, Any] = field(default_factory=dict)
    buyback_completion_pct: float | None = None  # Geri Alım Tamamlama Oranı %
    bonus_potential_pct: float | None = None     # Bedelsiz Sermaye Potansiyeli %
    upcoming_ex_dividend_date: str | None = None # Yaklaşan Temettü Tarihi
    corporate_event_profile: dict[str, Any] = field(default_factory=dict)
    tms29_profile: dict[str, Any] = field(default_factory=dict)
    holding_nav_profile: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        val = float(v)
        return val if np.isfinite(val) else None
    except Exception:
        return None


def compute_piotroski_balance_sheet_score(profile: FundamentalProfile) -> dict[str, Any]:
    """Compute 9-point Piotroski F-Score components and 0-100 Balance Sheet Quality Score."""
    pe = _safe_float(profile.pe_ratio)
    pb = _safe_float(profile.pb_ratio)
    roe = _safe_float(profile.roe_pct)
    roa = _safe_float(profile.roa_pct)
    at = _safe_float(profile.asset_turnover)
    op_m = _safe_float(profile.operating_margin_pct)
    gr_m = _safe_float(profile.gross_margin_pct)
    rg = _safe_float(profile.revenue_growth_pct)
    eg = _safe_float(profile.earnings_growth_pct)
    dte = _safe_float(profile.debt_to_equity)
    cr = _safe_float(profile.current_ratio)
    div = _safe_float(profile.dividend_yield_pct)

    breakdown: dict[str, bool] = {
        "positive_roa_roe": (roa is not None and roa > 0) or (roe is not None and roe > 0),
        "strong_profitability": (roe is not None and roe >= 15.0) or (roa is not None and roa >= 8.0),
        "margin_expansion": (op_m is not None and op_m >= 10.0) or (gr_m is not None and gr_m >= 20.0) or (eg is not None and eg > 0),
        "earnings_quality": (eg is not None and rg is not None and eg >= rg) or (eg is not None and eg >= 20.0),
        "leverage_control": dte is not None and ((0 <= dte <= 1.2) or (10.0 < dte <= 120.0)),
        "liquidity_safety": (cr is not None and cr >= 1.2) or (dte is not None and dte <= 80.0),
        "asset_efficiency": (at is not None and at >= 0.5) or (rg is not None and rg >= 15.0),
        "dividend_return": div is not None and div >= 1.5,
        "valuation_attractiveness": (pe is not None and 0 < pe <= 16.0) or (pb is not None and 0 < pb <= 2.2),
    }

    piotroski = sum(1 for v in breakdown.values() if v)

    prof_parts: list[float] = []
    if roe is not None:
        if roe >= 35.0: prof_parts.append(95.0)
        elif roe >= 25.0: prof_parts.append(85.0)
        elif roe >= 15.0: prof_parts.append(70.0)
        elif roe >= 5.0: prof_parts.append(50.0)
        elif roe >= 0.0: prof_parts.append(32.0)
        else: prof_parts.append(12.0)
    if eg is not None:
        if eg >= 50.0: prof_parts.append(95.0)
        elif eg >= 25.0: prof_parts.append(80.0)
        elif eg >= 10.0: prof_parts.append(65.0)
        elif eg >= 0.0: prof_parts.append(48.0)
        else: prof_parts.append(18.0)
    if rg is not None:
        if rg >= 50.0: prof_parts.append(92.0)
        elif rg >= 25.0: prof_parts.append(78.0)
        elif rg >= 10.0: prof_parts.append(60.0)
        elif rg >= 0.0: prof_parts.append(45.0)
        else: prof_parts.append(20.0)
    profitability = round(float(np.mean(prof_parts)) if prof_parts else 50.0, 1)

    if dte is None: leverage_liquidity = 55.0
    elif dte < 0: leverage_liquidity = 10.0
    elif dte <= 10.0:
        if dte <= 0.5: leverage_liquidity = 95.0
        elif dte <= 1.0: leverage_liquidity = 84.0
        elif dte <= 1.8: leverage_liquidity = 65.0
        elif dte <= 2.5: leverage_liquidity = 45.0
        else: leverage_liquidity = 20.0
    else:
        if dte <= 50.0: leverage_liquidity = 92.0
        elif dte <= 100.0: leverage_liquidity = 78.0
        elif dte <= 160.0: leverage_liquidity = 58.0
        elif dte <= 240.0: leverage_liquidity = 34.0
        else: leverage_liquidity = 15.0

    if div is None: dividend_yield = 45.0
    elif div >= 6.0: dividend_yield = 95.0
    elif div >= 4.0: dividend_yield = 85.0
    elif div >= 2.5: dividend_yield = 72.0
    elif div >= 1.0: dividend_yield = 58.0
    elif div > 0.0: dividend_yield = 48.0
    else: dividend_yield = 32.0

    val_parts: list[float] = []
    if pe is not None:
        if 0 < pe <= 8.0: val_parts.append(92.0)
        elif 8.0 < pe <= 14.0: val_parts.append(80.0)
        elif 14.0 < pe <= 22.0: val_parts.append(62.0)
        elif 22.0 < pe <= 35.0: val_parts.append(42.0)
        else: val_parts.append(16.0)
    if pb is not None:
        if 0 < pb <= 1.2: val_parts.append(90.0)
        elif 1.2 < pb <= 2.2: val_parts.append(76.0)
        elif 2.2 < pb <= 3.8: val_parts.append(56.0)
        elif 3.8 < pb <= 6.0: val_parts.append(36.0)
        else: val_parts.append(15.0)
    valuation = round(float(np.mean(val_parts)) if val_parts else 50.0, 1)

    pillar_weighted = (
        0.35 * profitability
        + 0.25 * leverage_liquidity
        + 0.15 * dividend_yield
        + 0.25 * valuation
    )
    available_metrics = sum(1 for x in (pe, pb, roe, rg, eg, dte, div) if x is not None)
    if available_metrics >= 3:
        bs_score = 0.80 * pillar_weighted + 0.20 * ((piotroski / 9.0) * 100.0)
    else:
        bs_score = pillar_weighted
    bs_score = round(float(np.clip(bs_score, 0.0, 100.0)), 1)

    if bs_score >= 80.0: q_grade = "A"
    elif bs_score >= 65.0: q_grade = "B"
    elif bs_score >= 50.0: q_grade = "C"
    elif bs_score >= 35.0: q_grade = "D"
    else: q_grade = "F"

    return {
        "piotroski_like_score": int(piotroski),
        "balance_sheet_quality_score": bs_score,
        "quality_grade": q_grade,
        "pillar_scores": {
            "profitability": round(profitability, 1),
            "leverage_liquidity": round(leverage_liquidity, 1),
            "dividend_yield": round(dividend_yield, 1),
            "valuation": round(valuation, 1),
        },
        "piotroski_breakdown": breakdown,
    }


def compute_fundamental_quality(profile: FundamentalProfile) -> dict[str, Any]:
    """Compute missing-data tolerant 4-pillar Balance Sheet Quality Score (0-100), A-F grade, and Piotroski-like 0-9 score."""
    return compute_piotroski_balance_sheet_score(profile)

    # 1. Profitability pillar (0..100)
    prof_parts: list[float] = []
    if roe is not None:
        if roe >= 35.0:
            prof_parts.append(95.0)
        elif roe >= 25.0:
            prof_parts.append(85.0)
        elif roe >= 15.0:
            prof_parts.append(70.0)
        elif roe >= 5.0:
            prof_parts.append(50.0)
        elif roe >= 0.0:
            prof_parts.append(32.0)
        else:
            prof_parts.append(12.0)
    if eg is not None:
        if eg >= 50.0:
            prof_parts.append(95.0)
        elif eg >= 25.0:
            prof_parts.append(80.0)
        elif eg >= 10.0:
            prof_parts.append(65.0)
        elif eg >= 0.0:
            prof_parts.append(48.0)
        else:
            prof_parts.append(18.0)
    if rg is not None:
        if rg >= 50.0:
            prof_parts.append(92.0)
        elif rg >= 25.0:
            prof_parts.append(78.0)
        elif rg >= 10.0:
            prof_parts.append(60.0)
        elif rg >= 0.0:
            prof_parts.append(45.0)
        else:
            prof_parts.append(20.0)
    profitability = round(float(np.mean(prof_parts)) if prof_parts else 50.0, 1)

    # 2. Leverage & Liquidity pillar (0..100)
    if dte is None:
        leverage_liquidity = 55.0
    elif dte < 0:
        leverage_liquidity = 10.0
    elif dte <= 10.0:
        if dte <= 0.5:
            leverage_liquidity = 95.0
        elif dte <= 1.0:
            leverage_liquidity = 84.0
        elif dte <= 1.8:
            leverage_liquidity = 65.0
        elif dte <= 2.5:
            leverage_liquidity = 45.0
        else:
            leverage_liquidity = 20.0
    else:
        if dte <= 50.0:
            leverage_liquidity = 92.0
        elif dte <= 100.0:
            leverage_liquidity = 78.0
        elif dte <= 160.0:
            leverage_liquidity = 58.0
        elif dte <= 240.0:
            leverage_liquidity = 34.0
        else:
            leverage_liquidity = 15.0

    # 3. Dividend Yield pillar (0..100)
    if div is None:
        dividend_yield = 45.0
    elif div >= 6.0:
        dividend_yield = 95.0
    elif div >= 4.0:
        dividend_yield = 85.0
    elif div >= 2.5:
        dividend_yield = 72.0
    elif div >= 1.0:
        dividend_yield = 58.0
    elif div > 0.0:
        dividend_yield = 48.0
    else:
        dividend_yield = 32.0

    # 4. Valuation pillar (0..100)
    val_parts: list[float] = []
    if pe is not None:
        if 0 < pe <= 8.0:
            val_parts.append(92.0)
        elif 8.0 < pe <= 14.0:
            val_parts.append(80.0)
        elif 14.0 < pe <= 22.0:
            val_parts.append(62.0)
        elif 22.0 < pe <= 35.0:
            val_parts.append(42.0)
        else:
            val_parts.append(16.0)
    if pb is not None:
        if 0 < pb <= 1.2:
            val_parts.append(90.0)
        elif 1.2 < pb <= 2.2:
            val_parts.append(76.0)
        elif 2.2 < pb <= 3.8:
            val_parts.append(56.0)
        elif 3.8 < pb <= 6.0:
            val_parts.append(36.0)
        else:
            val_parts.append(15.0)
    valuation = round(float(np.mean(val_parts)) if val_parts else 50.0, 1)

    # Piotroski-like 0..9 criteria
    piotroski = 0
    if roe is not None and roe > 0:
        piotroski += 1
    if roe is not None and roe >= 15.0:
        piotroski += 1
    if roe is not None and roe >= 25.0:
        piotroski += 1
    if eg is not None and eg > 0:
        piotroski += 1
    if rg is not None and rg > 0:
        piotroski += 1
    if (eg is not None and rg is not None and eg >= rg) or (rg is not None and rg >= 25.0):
        piotroski += 1
    if dte is not None and ((0 <= dte <= 1.2) or (10.0 < dte <= 100.0)):
        piotroski += 1
    if div is not None and div >= 1.0:
        piotroski += 1
    if (pe is not None and 0 < pe <= 18.0) or (pb is not None and 0 < pb <= 2.5):
        piotroski += 1

    pillar_weighted = (
        0.35 * profitability
        + 0.25 * leverage_liquidity
        + 0.15 * dividend_yield
        + 0.25 * valuation
    )
    available_metrics = sum(1 for x in (pe, pb, roe, rg, eg, dte, div) if x is not None)
    if available_metrics >= 3:
        bs_score = 0.80 * pillar_weighted + 0.20 * ((piotroski / 9.0) * 100.0)
    else:
        bs_score = pillar_weighted
    bs_score = round(float(np.clip(bs_score, 0.0, 100.0)), 1)

    if bs_score >= 80.0:
        q_grade = "A"
    elif bs_score >= 65.0:
        q_grade = "B"
    elif bs_score >= 50.0:
        q_grade = "C"
    elif bs_score >= 35.0:
        q_grade = "D"
    else:
        q_grade = "F"

    return {
        "piotroski_like_score": int(piotroski),
        "balance_sheet_quality_score": bs_score,
        "quality_grade": q_grade,
        "pillar_scores": {
            "profitability": round(profitability, 1),
            "leverage_liquidity": round(leverage_liquidity, 1),
            "dividend_yield": round(dividend_yield, 1),
            "valuation": round(valuation, 1),
        },
    }


def compute_tms29_profile(
    profile: FundamentalProfile,
    annual_inflation_pct: float | None = None,
    period_years: float = 1.0,
    usd_analysis: dict[str, Any] | Any = None,
    monetary_assets_ratio: float | None = None,
    monetary_liabilities_ratio: float | None = None,
    non_monetary_assets_ratio: float | None = None,
) -> dict[str, Any]:
    """Compute TMS 29 inflation-adjusted balance sheet & valuation profile for a stock."""
    from bist_bot.analytics.real_return import compute_tms29_normalization

    usd_60d: float | None = None
    if usd_analysis is not None:
        if isinstance(usd_analysis, dict):
            usd_60d = _safe_float(usd_analysis.get("change_60d_usd_pct"))
        else:
            usd_60d = _safe_float(getattr(usd_analysis, "change_60d_usd_pct", None))

    res = compute_tms29_normalization(
        symbol=profile.symbol,
        pe_ratio=_safe_float(profile.pe_ratio),
        pb_ratio=_safe_float(profile.pb_ratio),
        roe_pct=_safe_float(profile.roe_pct),
        revenue_growth_pct=_safe_float(profile.revenue_growth_pct),
        earnings_growth_pct=_safe_float(profile.earnings_growth_pct),
        debt_to_equity=_safe_float(profile.debt_to_equity),
        annual_inflation_pct=annual_inflation_pct,
        period_years=period_years,
        monetary_assets_ratio=monetary_assets_ratio,
        monetary_liabilities_ratio=monetary_liabilities_ratio,
        non_monetary_assets_ratio=non_monetary_assets_ratio,
        usd_60d_return_pct=usd_60d,
    )
    return res.to_dict()


def detect_inflation_value_trap(
    profile: FundamentalProfile,
    usd_analysis: dict[str, Any] | Any = None,
    annual_inflation_pct: float | None = None,
) -> dict[str, Any]:
    """Detect inflation-adjusted value traps where optically cheap ratios mask real operational/USD erosion."""
    from bist_bot.analytics.real_return import fisher_deflate_rate

    pe = _safe_float(profile.pe_ratio)
    pb = _safe_float(profile.pb_ratio)
    roe = _safe_float(profile.roe_pct)
    rg = _safe_float(profile.revenue_growth_pct)
    eg = _safe_float(profile.earnings_growth_pct)
    dte = _safe_float(profile.debt_to_equity)
    real_roe = fisher_deflate_rate(roe, annual_inflation_pct) if (roe is not None and annual_inflation_pct is not None) else None
    real_rg = fisher_deflate_rate(rg, annual_inflation_pct) if (rg is not None and annual_inflation_pct is not None) else None

    inf_illusion = False
    usd_60d: float | None = None
    if usd_analysis is not None:
        if isinstance(usd_analysis, dict):
            inf_illusion = bool(usd_analysis.get("inflation_illusion"))
            usd_60d = _safe_float(usd_analysis.get("change_60d_usd_pct"))
        else:
            inf_illusion = bool(getattr(usd_analysis, "inflation_illusion", False))
            usd_60d = _safe_float(getattr(usd_analysis, "change_60d_usd_pct", None))

    optically_cheap = (pe is not None and 0 < pe <= 12.0) or (pb is not None and 0 < pb <= 1.8)
    reasons: list[str] = []
    trap_points = 0

    if optically_cheap:
        if rg is not None and rg < 0.0:
            trap_points += 2
            reasons.append(f"Ucuz çarpanlara karşın nominal ciro daralması (%{rg:.1f})")
        elif rg is not None and rg < 22.0:
            trap_points += 1
            reasons.append(f"Ciro büyümesi (+%{rg:.1f}) yüksek enflasyon ortamının gerisinde")

        if roe is not None and roe < 5.0:
            trap_points += 2
            reasons.append(f"Özsermaye kârlılığı çok zayıf (ROE %{roe:.1f}) — reel sermaye erimesi")
        elif roe is not None and roe < 18.0:
            trap_points += 1
            reasons.append(f"ROE (%{roe:.1f}) enflasyon ve risksiz getirinin altında")

        if eg is not None and eg < 0.0:
            trap_points += 1
            reasons.append(f"Net kâr daralması (%{eg:.1f}) — düşük F/K yanıltıcı olabilir")

        op_m = _safe_float(profile.operating_margin_pct)
        if op_m is not None and op_m < 5.0:
            trap_points += 1
            reasons.append(f"Faaliyet marjı zayıf/daralıyor (%{op_m:.1f})")

        if inf_illusion or (usd_60d is not None and usd_60d < -3.0):
            trap_points += 2
            reasons.append("Dolar bazında reel değer kaybı (enflasyon illüzyonu)")

        if dte is not None and (dte < 0 or (2.2 < dte <= 10.0) or dte > 180.0):
            trap_points += 1
            reasons.append("Yüksek borçluluk oranı ucuz değerlemeyi riskli kılıyor")

    if optically_cheap and trap_points >= 2:
        is_trap = True
        severity = "HIGH" if trap_points >= 4 else "MEDIUM"
        summary_tr = f"Enflasyon-düzeltilmiş değer tuzağı ({severity}): " + "; ".join(reasons[:2])
    elif optically_cheap and trap_points == 1:
        is_trap = False
        severity = "LOW"
        summary_tr = f"Sınırlı değer tuzağı riski: {reasons[0]}"
    else:
        is_trap = False
        severity = "NONE"
        summary_tr = "Belirgin enflasyon-düzeltilmiş değer tuzağı tespit edilmedi"

    return {
        "is_trap": is_trap,
        "severity": severity,
        "reasons": reasons,
        "summary_tr": summary_tr,
    }


@dataclass
class BISTSafetyGuard:
    passed: bool
    vbts_risk: bool
    low_liquidity: bool
    limit_hits_10d: int           # Number of ±9.5% tavan/taban days in last 10 sessions
    annualized_vol_pct: float
    avg_daily_turnover_try: float
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_bist_safety_guard(
    df: pd.DataFrame,
    min_daily_turnover_try: float = 20_000_000.0,
) -> BISTSafetyGuard:
    """Detect BIST-specific VBTS/brüt takas risk patterns, extreme volatility, and low liquidity."""
    if df is None or len(df) < 12:
        return BISTSafetyGuard(
            passed=True,
            vbts_risk=False,
            low_liquidity=False,
            limit_hits_10d=0,
            annualized_vol_pct=0.0,
            avg_daily_turnover_try=0.0,
            flags=[],
        )

    recent = df.tail(20)
    rets = recent["Close"].pct_change().dropna()
    rets_10 = rets.tail(10)

    # Count ±9.2% near-limit sessions in last 10 days (strong proxy for BIST VBTS tedbir risk)
    limit_hits = int((rets_10.abs() >= 0.092).sum())
    ann_vol = float(rets.std() * np.sqrt(252.0) * 100.0) if len(rets) > 2 else 0.0
    avg_turnover = float((recent["Close"] * recent["Volume"]).mean())

    flags: list[str] = []
    vbts_risk = False
    low_liq = False

    if limit_hits >= 2:
        vbts_risk = True
        flags.append(
            f"Son 10 günde {limit_hits} kez tavan/taban bandına (±%10) yaklaştı — VBTS / brüt takas riski"
        )
    if ann_vol >= 85.0:
        vbts_risk = True
        flags.append(f"Aşırı yıllık oynaklık (%{ann_vol:.0f}) — manipülatif/spekülatif hareket uyarısı")

    if avg_turnover > 0 and avg_turnover < min_daily_turnover_try:
        low_liq = True
        flags.append(
            f"Düşük günlük işlem hacmi (₺{avg_turnover/1e6:.1f}M < ₺{min_daily_turnover_try/1e6:.0f}M)"
        )

    return BISTSafetyGuard(
        passed=not (vbts_risk or low_liq),
        vbts_risk=vbts_risk,
        low_liquidity=low_liq,
        limit_hits_10d=limit_hits,
        annualized_vol_pct=round(ann_vol, 1),
        avg_daily_turnover_try=round(avg_turnover, 0),
        flags=flags,
    )


class FundamentalProvider:
    """SQLite-cached Yahoo Finance fundamental ratio fetcher for BIST equities."""

    def __init__(self, config: BotConfig | None = None, ttl_hours: int = 24) -> None:
        self.config = config or DEFAULT_CONFIG
        self.ttl_sec = ttl_hours * 3600
        self.cache_path: Path = self.config.cache_db_path
        self._init_cache()

    def _init_cache(self) -> None:
        from bist_bot.data.point_in_time import PITManager

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fundamentals_cache (
                    symbol TEXT PRIMARY KEY,
                    fetched_at REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()
        self._pit = PITManager(self.cache_path)

    def record_pit_fundamental(
        self,
        symbol: str,
        effective_date: str,
        disclosed_at: str,
        profile_or_payload: FundamentalProfile | dict[str, Any],
        ingested_at: str | None = None,
        restatement_version: int | None = None,
    ) -> int:
        """Persist a bi-temporal fundamental snapshot for zero-lookahead backtesting."""
        payload = profile_or_payload.to_dict() if isinstance(profile_or_payload, FundamentalProfile) else dict(profile_or_payload)
        return self._pit.record_fundamental_snapshot(
            symbol=symbol,
            effective_date=effective_date,
            disclosed_at=disclosed_at,
            payload=payload,
            ingested_at=ingested_at,
            restatement_version=restatement_version,
        )

    def get_pit_fundamental(
        self,
        symbol: str,
        as_of: str,
        effective_date: str | None = None,
    ) -> FundamentalProfile | None:
        """Fetch the latest fundamental profile disclosed on or before 'as_of'."""
        clean = normalize_symbol(symbol)
        rec = self._pit.get_fundamental_record_at(clean, as_of=as_of, effective_date=effective_date)
        if not rec:
            return None
        raw = dict(rec["payload"])
        valid_keys = set(FundamentalProfile.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        filtered["symbol"] = clean
        filtered["source"] = f"pit_v{rec.get('restatement_version', 1)}"
        profile = FundamentalProfile(**filtered)
        return self._score_profile(profile)

    def _score_profile(self, p: FundamentalProfile) -> FundamentalProfile:
        score = 50.0
        notes: list[str] = []

        if p.pe_ratio is not None:
            if 0 < p.pe_ratio <= 12:
                score += 18.0
                notes.append(f"Makul/ucuz F/K ({p.pe_ratio:.1f})")
            elif 12 < p.pe_ratio <= 25:
                score += 8.0
            elif p.pe_ratio > 45 or p.pe_ratio < 0:
                score -= 18.0
                notes.append(f"Yüksek veya negatif F/K ({p.pe_ratio:.1f})")

        if p.pb_ratio is not None:
            if 0 < p.pb_ratio <= 2.2:
                score += 12.0
                notes.append(f"Uygun PD/DD ({p.pb_ratio:.2f})")
            elif p.pb_ratio > 6.5:
                score -= 10.0

        if p.roe_pct is not None:
            if p.roe_pct >= 25.0:
                score += 15.0
                notes.append(f"Güçlü özsermaye kârlılığı (ROE %{p.roe_pct:.1f})")
            elif p.roe_pct < 5.0:
                score -= 12.0

        if p.revenue_growth_pct is not None:
            if p.revenue_growth_pct >= 30.0:
                score += 10.0
                notes.append(f"Güçlü ciro büyümesi (+%{p.revenue_growth_pct:.0f})")
            elif p.revenue_growth_pct < 0:
                score -= 8.0

        if p.dividend_yield_pct is not None and p.dividend_yield_pct >= 3.0:
            score += 5.0
            notes.append(f"Temettü verimi %{p.dividend_yield_pct:.1f}")

        score = max(0.0, min(100.0, score))
        p.quality_score = round(score, 1)
        if score >= 68.0:
            p.grade, p.grade_label_tr = "A", "Güçlü Temel"
        elif score >= 45.0:
            p.grade, p.grade_label_tr = "B", "Dengeli Temel"
        else:
            p.grade, p.grade_label_tr = "C", "Zayıf / Pahalı Temel"

        qual = compute_fundamental_quality(p)
        p.piotroski_like_score = qual["piotroski_like_score"]
        p.balance_sheet_quality_score = qual["balance_sheet_quality_score"]
        p.quality_grade = qual["quality_grade"]
        p.pillar_scores = qual["pillar_scores"]
        p.tms29_profile = compute_tms29_profile(p, annual_inflation_pct=None)
        p.inflation_value_trap = detect_inflation_value_trap(p)
        if p.inflation_value_trap.get("is_trap"):
            notes.append(f"⚠️ Değer tuzağı riski ({p.inflation_value_trap.get('severity', 'MEDIUM')})")

        p.corporate_event_profile = {
            "dividend_yield_pct": p.dividend_yield_pct,
            "buyback_completion_pct": p.buyback_completion_pct,
            "bonus_potential_pct": p.bonus_potential_pct,
            "upcoming_ex_dividend_date": p.upcoming_ex_dividend_date,
            "event_score": round(
                (p.dividend_yield_pct or 0.0) * 5.0
                + (min(100.0, p.buyback_completion_pct or 0.0)) * 0.3
                + (min(500.0, p.bonus_potential_pct or 0.0)) * 0.05,
                1,
            ),
        }
        try:
            from bist_bot.analytics.holding_network import get_holding_ownership_summary

            nav_summary = get_holding_ownership_summary(p.symbol)
            if nav_summary:
                p.holding_nav_profile = {
                    **nav_summary,
                    "holding_market_cap_try": p.market_cap_try,
                }
        except Exception:
            p.holding_nav_profile = {}
        p.highlights = notes[:4]
        return p

    def get_pit_fundamentals(self, symbol: str, as_of: str) -> FundamentalProfile | None:
        """EPIC-24: Fetch fundamental snapshot as it was known on 'as_of' date."""
        clean = normalize_symbol(symbol)
        with sqlite3.connect(self.cache_path) as conn:
            row = conn.execute(
                "SELECT payload FROM pit_fundamentals WHERE symbol = ? AND effective_date <= ? ORDER BY effective_date DESC, disclosed_at DESC LIMIT 1",
                (clean, as_of),
            ).fetchone()
        if row:
            try:
                return FundamentalProfile(**json.loads(row[0]))
            except Exception:
                return None
        return None

    def get_fundamentals(self, symbol: str, force_refresh: bool = False) -> FundamentalProfile:
        clean = normalize_symbol(symbol)
        if not force_refresh:
            with sqlite3.connect(self.cache_path) as conn:
                row = conn.execute(
                    "SELECT fetched_at, payload FROM fundamentals_cache WHERE symbol = ?",
                    (clean,),
                ).fetchone()
            if row and (time.time() - row[0]) < self.ttl_sec:
                try:
                    cached = FundamentalProfile(**json.loads(row[1]))
                    if not cached.pillar_scores or not cached.inflation_value_trap:
                        self._score_profile(cached)
                    return cached
                except Exception:
                    pass

        profile = FundamentalProfile(symbol=clean, source="unavailable")
        try:
            info = yf.Ticker(to_yahoo_symbol(clean)).info or {}
            if info:
                def _num(key: str, scale: float = 1.0) -> float | None:
                    v = info.get(key)
                    if v is None or isinstance(v, bool):
                        return None
                    try:
                        val = float(v) * scale
                        return round(val, 2) if np.isfinite(val) else None
                    except Exception:
                        return None

                profile = FundamentalProfile(
                    symbol=clean,
                    pe_ratio=_num("trailingPE") or _num("forwardPE"),
                    pb_ratio=_num("priceToBook"),
                    roe_pct=_num("returnOnEquity", 100.0),
                    revenue_growth_pct=_num("revenueGrowth", 100.0),
                    earnings_growth_pct=_num("earningsGrowth", 100.0),
                    debt_to_equity=_num("debtToEquity"),
                    dividend_yield_pct=_num("dividendYield", 100.0)
                    if (info.get("dividendYield") or 0) < 1
                    else _num("dividendYield"),
                    market_cap_try=_num("marketCap"),
                    source="yahoo_info",
                )
                profile = self._score_profile(profile)
                with sqlite3.connect(self.cache_path) as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO fundamentals_cache (symbol, fetched_at, payload) VALUES (?, ?, ?)",
                        (clean, time.time(), json.dumps(profile.to_dict())),
                    )
                    conn.commit()
        except Exception:
            pass

        return profile
