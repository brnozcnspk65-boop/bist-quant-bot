"""BIST VIOP Dynamic Hedging Engine (v7.22)."""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any
import pandas as pd
from bist_bot.strategy.regime import MarketRegime

@dataclass
class HedgeRecommendation:
    portfolio_beta: float
    hedge_ratio: float
    required_contracts: int
    viop_price: float
    notional_value_try: float
    margin_required_try: float
    regime_multiplier: float
    summary_tr: str
    item_betas: dict[str, float]

class VIOPHedgingEngine:
    def __init__(self, contract_size: int = 10):
        self.contract_size = contract_size

    def calculate_portfolio_beta(self, positions: list[dict], ohlcv_map: dict[str, pd.DataFrame], benchmark_df: pd.DataFrame) -> tuple[float, dict[str, float]]:
        if not positions or benchmark_df is None or benchmark_df.empty:
            return 1.0, {}
        total_val = sum(float(p.get("shares", 0)) * float(p.get("last_price", 0.0)) for p in positions)
        if total_val <= 0:
            return 1.0, {}
        weighted_beta, item_betas = 0.0, {}
        bench_rets = benchmark_df["Close"].pct_change().tail(60)
        for p in positions:
            sym = p["symbol"]
            beta = 1.0
            if sym in ohlcv_map and not ohlcv_map[sym].empty:
                s_rets = ohlcv_map[sym]["Close"].pct_change().tail(60)
                common = bench_rets.index.intersection(s_rets.index)
                if len(common) > 20:
                    cov = s_rets.loc[common].cov(bench_rets.loc[common])
                    var = bench_rets.loc[common].var()
                    beta = cov / var if var > 0 else 1.0
            weight = (float(p.get("shares", 0)) * float(p.get("last_price", 0.0))) / total_val
            weighted_beta += weight * beta
            item_betas[sym] = round(float(beta), 2)
        return max(0.0, round(float(weighted_beta), 3)), item_betas

    def get_recommendation(self, positions: list[dict], total_equity: float, regime: MarketRegime, viop_price: float, ohlcv_map: dict[str, pd.DataFrame], benchmark_df: pd.DataFrame) -> HedgeRecommendation:
        p_beta, item_betas = self.calculate_portfolio_beta(positions, ohlcv_map, benchmark_df)
        port_val = sum(float(p.get("shares", 0)) * float(p.get("last_price", 0.0)) for p in positions)
        if port_val < 25000:
            return HedgeRecommendation(portfolio_beta=p_beta, hedge_ratio=0.0, required_contracts=0, viop_price=viop_price, notional_value_try=0.0, margin_required_try=0.0, regime_multiplier=1.0, summary_tr=f"Portföy büyüklüğü korunma için yetersiz (₺{port_val:,.0f} < ₺25.000).", item_betas=item_betas)
        if regime.state == "BULL":
            base_ratio = 0.10 if regime.vol_regime != "LOW_VOL" else 0.0
        elif regime.state == "CAUTION":
            base_ratio = 0.45
        else:
            base_ratio = 0.85
        corr_mult = 1.35 if p_beta < 0.6 and regime.vol_regime in ("HIGH_VOL", "CRISIS") else 1.0
        vol_mult = 1.3 if regime.vol_regime == "CRISIS" else (1.15 if regime.vol_regime == "HIGH_VOL" else 1.0)
        hedge_ratio = min(1.0, base_ratio * vol_mult * corr_mult)
        raw_n = (p_beta * port_val * hedge_ratio) / (max(1.0, viop_price) * self.contract_size)
        contracts = int(math.ceil(raw_n))
        notional = contracts * viop_price * self.contract_size
        margin = notional * 0.15
        summary = f"Piyasa rejimi {regime.label_tr} (%{regime.score}) ve portföy betası {p_beta:.2f} olduğu için %{hedge_ratio*100:.0f} oranında ({contracts} kontrat) XU0301! kısa pozisyon ile korunma önerilir."
        return HedgeRecommendation(portfolio_beta=p_beta, hedge_ratio=round(hedge_ratio, 2), required_contracts=contracts, viop_price=viop_price, notional_value_try=round(notional, 2), margin_required_try=round(margin, 2), regime_multiplier=vol_mult, summary_tr=summary, item_betas=item_betas)
