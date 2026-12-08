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
    revenue_growth_pct: float | None = None  # Satış Büyümesi %
    earnings_growth_pct: float | None = None # Net Kâr Büyümesi %
    debt_to_equity: float | None = None      # Borç / Özsermaye
    dividend_yield_pct: float | None = None  # Temettü Verimi %
    market_cap_try: float | None = None      # Piyasa Değeri (₺)
    quality_score: float = 50.0              # 0..100
    grade: str = "B"                         # A, B, C
    grade_label_tr: str = "Dengeli"
    highlights: list[str] = field(default_factory=list)
    source: str = "unavailable"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        p.highlights = notes[:4]
        return p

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
                    return FundamentalProfile(**json.loads(row[1]))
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
