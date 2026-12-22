"""Risk management, ATR Stop-Loss/Take-Profit, and BIST position sizing."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from bist_bot.config import RiskConfig


@dataclass
class TradePlan:
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    trailing_atr_distance: float
    risk_per_share: float
    stop_distance_pct: float
    tp1_gain_pct: float
    tp2_gain_pct: float
    risk_reward_tp1: float
    risk_reward_tp2: float
    suggested_shares: int
    position_value_try: float
    position_pct_of_equity: float
    max_risk_try: float
    estimated_commission_try: float
    sizing_note_tr: str
    micro_multiplier: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


from typing import Any


def build_trade_plan(
    entry_price: float,
    atr_value: float,
    nearest_support: float | None = None,
    nearest_resistance: float | None = None,
    equity_try: float = 250_000.0,
    regime_multiplier: float = 1.0,
    config: RiskConfig | None = None,
    regime: Any | None = None,
    micro_multiplier: float = 1.0,
) -> TradePlan:
    """Compute ATR + structure-aware Stop-Loss, TP1/TP2, and fixed-fractional BIST lot size."""
    cfg = config or RiskConfig()
    entry = max(float(entry_price), 0.01)
    atr_v = max(float(atr_value), entry * 0.01)

    # Dynamic regime parameters
    atr_stop_m = cfg.atr_stop_multiplier
    tp1_r_m = cfg.tp1_r_multiple
    eff_regime_mult = regime_multiplier

    if regime is not None:
        if hasattr(regime, "stop_atr_mult"):
            atr_stop_m = float(getattr(regime, "stop_atr_mult"))
        elif isinstance(regime, dict) and "stop_atr_mult" in regime:
            atr_stop_m = float(regime["stop_atr_mult"])

        if hasattr(regime, "target_atr_mult"):
            tp1_r_m = float(getattr(regime, "target_atr_mult"))
        elif isinstance(regime, dict) and "target_atr_mult" in regime:
            tp1_r_m = float(regime["target_atr_mult"])

        if hasattr(regime, "position_size_mult"):
            eff_regime_mult = float(getattr(regime, "position_size_mult"))
        elif isinstance(regime, dict) and "position_size_mult" in regime:
            eff_regime_mult = float(regime["position_size_mult"])

    # Dynamic ATR-based stop loss
    atr_stop = entry - atr_stop_m * atr_v

    # Blend with nearest swing support if close enough to provide structural protection
    stop = atr_stop
    if nearest_support is not None and nearest_support < entry:
        struct_stop = nearest_support - 0.35 * atr_v
        dist_struct_pct = (entry - struct_stop) / entry * 100.0
        if cfg.min_stop_pct <= dist_struct_pct <= cfg.max_stop_pct:
            # Prefer tighter of structural stop and ATR stop if structural is meaningful
            stop = max(atr_stop, struct_stop)

    # Enforce BIST swing safety bounds (min 2.5%, max 9.0% to stay inside ±10% daily limit)
    min_stop_price = entry * (1.0 - cfg.max_stop_pct / 100.0)
    max_stop_price = entry * (1.0 - cfg.min_stop_pct / 100.0)
    stop = max(min_stop_price, min(max_stop_price, stop))
    stop = round(stop, 2)

    risk_per_share = max(entry - stop, 0.01)
    stop_pct = (risk_per_share / entry) * 100.0

    tp1 = round(entry + tp1_r_m * risk_per_share, 2)
    tp2 = round(entry + cfg.tp2_r_multiple * risk_per_share, 2)

    # If heavy resistance sits slightly below TP1, note it without breaking R/R floor
    tp1_gain_pct = (tp1 - entry) / entry * 100.0
    tp2_gain_pct = (tp2 - entry) / entry * 100.0

    rr1 = (tp1 - entry) / risk_per_share
    rr2 = (tp2 - entry) / risk_per_share

    # Dynamic Volatility Targeting scaling factor
    vol_target_scale = min(1.0, 0.035 / (atr_v / entry)) if entry > 0 else 1.0
    eff_risk_pct = cfg.risk_per_trade_pct * eff_regime_mult * vol_target_scale * micro_multiplier
    risk_budget_try = equity_try * (eff_risk_pct / 100.0)
    shares_by_risk = int(risk_budget_try // risk_per_share)

    # Cap by max single-position allocation
    max_pos_try = equity_try * (cfg.max_position_pct / 100.0) * max(regime_multiplier, 0.5)
    shares_by_alloc = int(max_pos_try // entry)

    suggested_shares = max(0, min(shares_by_risk, shares_by_alloc))
    pos_value = round(suggested_shares * entry, 2)
    pos_pct = (pos_value / max(equity_try, 1.0)) * 100.0
    actual_risk_try = round(suggested_shares * risk_per_share, 2)
    est_comm = round(pos_value * cfg.commission_rate * 2.0, 2)  # Round-trip est.

    note = (
        f"Sermayenin %{eff_risk_pct:.2f} riski (₺{actual_risk_try:,.0f}) ve "
        f"%{cfg.max_position_pct:.0f} maksimum hisse tavanı ile {suggested_shares:,} adet (lot)."
    )
    if nearest_resistance is not None and nearest_resistance < tp1:
        note += f" Dikkat: ₺{nearest_resistance:.2f} direnci TP1 öncesinde yer alıyor."
    if micro_multiplier < 0.95:
        note += f" [Likidite Koruması: %{micro_multiplier*100:.0f} boyutlandırma]"

    return TradePlan(
        entry_price=round(entry, 2),
        stop_loss=stop,
        take_profit_1=tp1,
        take_profit_2=tp2,
        trailing_atr_distance=round(2.0 * atr_v, 2),
        risk_per_share=round(risk_per_share, 2),
        stop_distance_pct=round(stop_pct, 2),
        tp1_gain_pct=round(tp1_gain_pct, 2),
        tp2_gain_pct=round(tp2_gain_pct, 2),
        risk_reward_tp1=round(rr1, 2),
        risk_reward_tp2=round(rr2, 2),
        suggested_shares=suggested_shares,
        position_value_try=pos_value,
        position_pct_of_equity=round(pos_pct, 2),
        max_risk_try=actual_risk_try,
        estimated_commission_try=est_comm,
        sizing_note_tr=note,
        micro_multiplier=round(micro_multiplier, 2),
    )
