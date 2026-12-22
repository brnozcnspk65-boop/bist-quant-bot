"""Multi-strategy 5-pillar BIST scoring engine (v2.0) with Ichimoku, Divergence, VBTS Guard & Fundamentals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bist_bot.config import BotConfig, DEFAULT_CONFIG, StrategyWeights
from bist_bot.data.base import MarketDataProvider
from bist_bot.data.fundamentals import (
    BISTSafetyGuard,
    FundamentalProfile,
    FundamentalProvider,
    compute_fundamental_quality,
    detect_inflation_value_trap,
    evaluate_bist_safety_guard,
)
from bist_bot.indicators.technical import (
    SupportResistance,
    compute_indicators,
    detect_opening_gap,
    detect_support_resistance,
    detect_volume_breakout,
)
from bist_bot.microstructure import estimate_ohlcv_microstructure_proxy
from bist_bot.strategy.gap_mtf_radar import calculate_mtf_confluence
from bist_bot.risk.manager import TradePlan, build_trade_plan
from bist_bot.settings_store import RuntimeSettings
from bist_bot.strategy.breadth import MarketBreadth, compute_market_breadth
from bist_bot.strategy.mean_reversion import score_mean_reversion
from bist_bot.strategy.regime import MarketRegime, evaluate_market_regime
from bist_bot.universe import StockInfo, get_stock_info, get_universe


@dataclass
class PillarBreakdown:
    trend: float             # -100..+100
    momentum: float          # -100..+100
    volume: float            # -100..+100
    structure: float         # -100..+100
    relative_strength: float # -100..+100
    microstructure: float    # -100..+100


@dataclass
class SignalReport:
    symbol: str
    name: str
    sector: str
    timeframe: str
    as_of: str
    source: str
    price: float
    change_pct: float
    signal: str                  # STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL
    signal_tr: str               # GÜÇLÜ AL, AL, İZLE / TUT, SAT, GÜÇLÜ SAT
    composite_score: float       # -100 to +100
    confidence: float            # 0 to 100
    pillars: PillarBreakdown
    indicators: dict[str, Any]
    support_resistance: dict[str, Any]
    trade_plan: TradePlan
    mtf_confirmation: dict[str, Any] | None = None
    safety_guard: dict[str, Any] | None = None
    fundamentals: dict[str, Any] | None = None
    fundamental_quality: dict[str, Any] | None = None
    value_trap: dict[str, Any] | None = None
    mean_reversion: dict[str, Any] | None = None
    pair_alpha: dict[str, Any] | None = None
    usd_analysis: dict[str, Any] | None = None
    ml_meta: dict[str, Any] | None = None
    kap_catalysts: dict[str, Any] | None = None
    gap_analysis: dict[str, Any] | None = None
    volume_breakout: dict[str, Any] | None = None
    microstructure: dict[str, Any] | None = None
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    regime_state: str = "BULL"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_bar(
    ind: pd.DataFrame,
    idx: int = -1,
    sr: SupportResistance | None = None,
    weights: StrategyWeights | None = None,
    enable_ichimoku: bool = True,
    enable_divergence: bool = True,
) -> tuple[float, PillarBreakdown, list[str], list[str]]:
    """Compute 5-pillar score strictly using data up to bar `idx` (zero lookahead)."""
    w = weights or StrategyWeights()
    row = ind.iloc[idx]
    prev = ind.iloc[idx - 1] if abs(idx) < len(ind) and (idx > 0 or len(ind) > 1) else row

    close = float(row["Close"])
    ema9 = float(row["EMA9"])
    ema21 = float(row["EMA21"])
    ema50 = float(row["EMA50"])
    ema200 = float(row["EMA200"])
    st_dir = int(row["ST_Dir"])
    prev_st_dir = int(prev["ST_Dir"])
    adx_val = float(row["ADX"])
    plus_di = float(row["PlusDI"])
    minus_di = float(row["MinusDI"])
    ichi_pos = int(row["Ichi_CloudPos"]) if "Ichi_CloudPos" in row else 0
    ichi_tk_bull = (
        float(row["Ichi_Tenkan"]) > float(row["Ichi_Kijun"])
        if "Ichi_Tenkan" in row and "Ichi_Kijun" in row
        else False
    )

    rsi_val = float(row["RSI"])
    prev_rsi = float(prev["RSI"])
    macd_v = float(row["MACD"])
    macd_sig = float(row["MACD_Signal"])
    macd_hist = float(row["MACD_Hist"])
    prev_hist = float(prev["MACD_Hist"])
    stoch_k = float(row["StochRSI_K"])
    stoch_d = float(row["StochRSI_D"])

    rsi_bull_div = bool(row["RSI_Bull_Div"]) if "RSI_Bull_Div" in row else False
    rsi_bear_div = bool(row["RSI_Bear_Div"]) if "RSI_Bear_Div" in row else False
    macd_bull_div = bool(row["MACD_Bull_Div"]) if "MACD_Bull_Div" in row else False
    macd_bear_div = bool(row["MACD_Bear_Div"]) if "MACD_Bear_Div" in row else False

    rvol = float(row["RVOL"])
    obv_v = float(row["OBV"])
    obv_ema = float(row["OBV_EMA20"])
    mfi_v = float(row["MFI"])
    chg_pct = float(row["Change_Pct"])
    vwap20 = float(row["VWAP20"])

    bb_squeeze = bool(row["BB_Squeeze"])
    prev_squeeze = bool(prev["BB_Squeeze"])
    dc_high20 = float(row["DC_High20"]) if not pd.isna(row["DC_High20"]) else np.nan
    dc_low20 = float(row["DC_Low20"]) if not pd.isna(row["DC_Low20"]) else np.nan

    rs20 = float(row["RS_20"])
    rs60 = float(row["RS_60"])

    reasons: list[str] = []
    warnings: list[str] = []

    # 1. TREND PILLAR (-100 to +100)
    trend_s = 0.0
    if close > ema21 > ema50:
        trend_s += 28.0
        reasons.append("EMA21 > EMA50 yükseliş trend hizalanması aktif")
    elif close < ema21 < ema50:
        trend_s -= 28.0
        warnings.append("Fiyat EMA21 ve EMA50 altında düşüş yapısında")
    elif close > ema21:
        trend_s += 12.0
    else:
        trend_s -= 12.0

    trend_s += 18.0 if close > ema200 else -18.0
    trend_s += 8.0 if ema9 > ema21 else -8.0

    if st_dir == 1:
        trend_s += 20.0
        if prev_st_dir == -1:
            trend_s += 14.0
            reasons.append("SuperTrend yeni AL (yükseliş) kırılımı verdi")
    else:
        trend_s -= 20.0
        if prev_st_dir == 1:
            trend_s -= 14.0
            warnings.append("SuperTrend yeni SAT (düşüş) yönüne döndü")

    if adx_val >= 20.0:
        delta = min(16.0, (adx_val - 15.0) * 0.75)
        if plus_di > minus_di:
            trend_s += delta
            if adx_val >= 25.0:
                reasons.append(f"Güçlü trend teyidi (ADX {adx_val:.1f}, +DI > -DI)")
        else:
            trend_s -= delta

    if enable_ichimoku:
        if ichi_pos == 1:
            trend_s += 12.0
            if ichi_tk_bull:
                trend_s += 5.0
                reasons.append("Ichimoku bulutu üzerinde pozitif Tenkan > Kijun yapısı")
        elif ichi_pos == -1:
            trend_s -= 12.0

    trend_s = float(np.clip(trend_s, -100.0, 100.0))

    # 2. MOMENTUM PILLAR (-100 to +100)
    mom_s = 0.0
    if 50.0 <= rsi_val <= 68.0:
        mom_s += 28.0
        reasons.append(f"Sağlıklı pozitif momentum (RSI {rsi_val:.1f})")
    elif 32.0 <= rsi_val < 50.0 and rsi_val > prev_rsi + 1.5:
        mom_s += 16.0
        reasons.append(f"RSI dip dönüşü gösteriyor ({prev_rsi:.1f} → {rsi_val:.1f})")
    elif rsi_val < 30.0:
        mom_s += 8.0 if rsi_val > prev_rsi else -20.0
        warnings.append(f"RSI aşırı satım bölgesinde ({rsi_val:.1f})")
    elif 68.0 < rsi_val <= 78.0:
        mom_s += 12.0
    elif rsi_val > 78.0:
        mom_s -= 18.0
        warnings.append(f"RSI aşırı alım bölgesinde ({rsi_val:.1f}) — düzeltme riski")
    else:
        mom_s -= 20.0

    if macd_v > macd_sig:
        mom_s += 22.0
        if macd_hist > prev_hist:
            mom_s += 14.0
            if prev_hist <= 0 < macd_hist:
                reasons.append("MACD yukarı yönlü kesişim ve pozitif histogram")
    else:
        mom_s -= 22.0
        if macd_hist < prev_hist:
            mom_s -= 14.0

    if stoch_k > stoch_d and stoch_k < 80:
        mom_s += 14.0
    elif stoch_k < stoch_d and stoch_k > 20:
        mom_s -= 14.0

    if enable_divergence:
        if rsi_bull_div or macd_bull_div:
            mom_s += 18.0
            div_src = "RSI & MACD" if (rsi_bull_div and macd_bull_div) else ("RSI" if rsi_bull_div else "MACD")
            reasons.append(f"Pozitif uyumsuzluk (Bullish Divergence) tespit edildi ({div_src})")
        if rsi_bear_div or macd_bear_div:
            mom_s -= 18.0
            div_src = "RSI & MACD" if (rsi_bear_div and macd_bear_div) else ("RSI" if rsi_bear_div else "MACD")
            warnings.append(f"Negatif uyumsuzluk (Bearish Divergence) uyarısı ({div_src})")

    mom_s = float(np.clip(mom_s, -100.0, 100.0))

    # 3. VOLUME & INSTITUTIONAL FLOW PILLAR (-100 to +100)
    vol_s = 0.0
    if rvol >= 1.5 and chg_pct > 0.3:
        vol_s += 42.0
        reasons.append(f"Güçlü hacimli yükseliş (RVOL {rvol:.2f}x, +%{chg_pct:.2f})")
    elif rvol >= 1.2 and chg_pct > 0:
        vol_s += 22.0
    elif rvol >= 1.5 and chg_pct < -0.5:
        vol_s -= 42.0
        warnings.append(f"Yüksek hacimli satış baskısı (RVOL {rvol:.2f}x, %{chg_pct:.2f})")
    elif rvol < 0.7:
        vol_s -= 10.0

    vol_s += 25.0 if obv_v > obv_ema else -25.0

    if 55.0 <= mfi_v <= 80.0:
        vol_s += 20.0
    elif mfi_v > 82.0:
        vol_s -= 8.0
    elif mfi_v < 40.0:
        vol_s -= 20.0

    vol_s += 15.0 if close > vwap20 else -15.0
    vol_s = float(np.clip(vol_s, -100.0, 100.0))

    # 4. MARKET STRUCTURE & S/R PILLAR (-100 to +100)
    struct_s = 0.0
    if not np.isnan(dc_high20) and close > dc_high20:
        struct_s += 45.0 if rvol >= 1.1 else 25.0
        reasons.append(f"20 barlık Donchian direnç kırılımı (₺{dc_high20:.2f} üzeri)")
    elif not np.isnan(dc_low20) and close < dc_low20:
        struct_s -= 45.0
        warnings.append(f"20 barlık destek kırılımı (₺{dc_low20:.2f} altı)")

    if prev_squeeze and not bb_squeeze:
        if close > float(row["BB_Mid"]):
            struct_s += 30.0
            reasons.append("Bollinger-Keltner sıkışması yukarı yönlü patladı")
        else:
            struct_s -= 30.0
            warnings.append("Bollinger-Keltner sıkışması aşağı kırıldı")

    if sr is not None:
        if sr.dist_to_support_pct is not None and sr.dist_to_support_pct <= 3.5 and chg_pct >= -0.5:
            struct_s += 25.0
            reasons.append(
                f"Güçlü destek bölgesine yakın (₺{sr.nearest_support:.2f}, %{sr.dist_to_support_pct:.1f} mesafe)"
            )
        if sr.dist_to_resistance_pct is not None and sr.dist_to_resistance_pct <= 2.0:
            struct_s -= 22.0
            warnings.append(
                f"Yakın direnç hemen üstte (₺{sr.nearest_resistance:.2f}, %{sr.dist_to_resistance_pct:.1f})"
            )

    if chg_pct >= 8.5:
        warnings.append("Hisse günlük tavan bandına (+%10) çok yakın — kovalama riski")
        struct_s -= 15.0
    elif chg_pct <= -8.5:
        warnings.append("Hisse günlük taban bandına (-%10) yakın — yüksek oynaklık")

    struct_s = float(np.clip(struct_s, -100.0, 100.0))

    # 5. RELATIVE STRENGTH vs XU100 PILLAR (-100 to +100)
    rs_s = float(np.clip(rs20 * 5.0, -55.0, 55.0)) + float(np.clip(rs60 * 2.5, -45.0, 45.0))
    if rs20 >= 4.0:
        reasons.append(f"XU100 endeksine göre güçlü pozitif ayrışma (20g RS +%{rs20:.1f})")
    elif rs20 <= -5.0:
        warnings.append(f"XU100 endeksine göre negatif ayrışma (20g RS %{rs20:.1f})")
    rs_s = float(np.clip(rs_s, -100.0, 100.0))

    # 6. MICROSTRUCTURE PILLAR (v7.35)
    ms_proxy = estimate_ohlcv_microstructure_proxy(ind.iloc[max(0, idx-30):idx+1] if idx == -1 else ind.iloc[:idx+1])
    ms_s = float(np.clip(ms_proxy.get("score_adjustment", 0.0) * 15.0, -100.0, 100.0))
    if ms_proxy.get("liquidity_shock", {}).get("detected"):
        warnings.append(f"Likidite Şoku Uyarısı: {ms_proxy['liquidity_shock'].get('summary_tr')}")

    composite = (
        trend_s * w.trend
        + mom_s * w.momentum
        + vol_s * w.volume
        + struct_s * w.structure
        + rs_s * w.relative_strength
        + ms_s * 0.15
    )
    composite = round(float(np.clip(composite, -100.0, 100.0)), 1)

    pillars = PillarBreakdown(
        trend=round(trend_s, 1),
        momentum=round(mom_s, 1),
        volume=round(vol_s, 1),
        structure=round(struct_s, 1),
        relative_strength=round(rs_s, 1),
        microstructure=round(ms_s, 1),
    )
    return composite, pillars, reasons, warnings


def classify_signal(
    composite_score: float,
    trend_score: float,
    rr_tp1: float,
    regime: MarketRegime | None = None,
    block_buy: bool = False,
    rsi_val: float | None = None,
    change_pct: float | None = None,
) -> tuple[str, str]:
    """Map composite score + regime & safety gates into discrete BIST trading signal."""
    min_buy = regime.min_buy_score if regime else 35.0
    strong_buy_thr = max(70.0, min_buy + 16.0)
    overbought_sb = rsi_val is not None and rsi_val > 76.0
    overbought_b = rsi_val is not None and rsi_val > 80.0
    tavan_spike = change_pct is not None and abs(change_pct) >= 9.6

    if not block_buy:
        if (
            composite_score >= strong_buy_thr
            and trend_score >= 30.0
            and rr_tp1 >= 1.8
            and not overbought_sb
            and not tavan_spike
        ):
            return "STRONG_BUY", "GÜÇLÜ AL"
        if (
            composite_score >= min_buy
            and trend_score >= 0.0
            and rr_tp1 >= 1.5
            and not overbought_b
        ):
            return "BUY", "AL"
    if composite_score <= -60.0:
        return "STRONG_SELL", "GÜÇLÜ SAT"
    if composite_score <= -32.0:
        return "SELL", "SAT"
    return "HOLD", "İZLE / TUT"


def score_symbol(
    symbol: str,
    df: pd.DataFrame,
    source: str = "yahoo",
    timeframe: str = "1d",
    benchmark_df: pd.DataFrame | None = None,
    regime: MarketRegime | None = None,
    equity_try: float | None = None,
    config: BotConfig | None = None,
    df_4h: pd.DataFrame | None = None,
    settings: RuntimeSettings | None = None,
    fundamental_profile: FundamentalProfile | None = None,
    usd_analysis: dict[str, Any] | Any | None = None,
) -> SignalReport:
    """Produce a complete v2.0 SignalReport for a BIST equity."""
    cfg = config or DEFAULT_CONFIG
    rt = settings or RuntimeSettings()
    weights = rt.to_strategy_weights() if settings else cfg.weights
    risk_cfg = rt.to_risk_config(cfg.risk) if settings else cfg.risk

    info: StockInfo = get_stock_info(symbol)
    ind = compute_indicators(df, benchmark_df=benchmark_df)
    sr = detect_support_resistance(ind)
    composite, pillars, reasons, warnings = score_bar(
        ind,
        idx=-1,
        sr=sr,
        weights=weights,
        enable_ichimoku=rt.enable_ichimoku_bonus,
        enable_divergence=rt.enable_divergence_bonus,
    )

    # BIST VBTS / volatility & liquidity safety guard
    guard: BISTSafetyGuard = evaluate_bist_safety_guard(
        df, min_daily_turnover_try=rt.min_daily_turnover_try
    )
    block_buy = False
    if rt.enable_vbts_guard and not guard.passed:
        warnings.extend(guard.flags)
        if guard.vbts_risk:
            block_buy = True

    # Optional fundamental quality & inflation-adjusted value trap check
    eff_fund = fundamental_profile or FundamentalProfile(symbol=info.symbol, source="unavailable")
    fund_quality_info = compute_fundamental_quality(eff_fund)
    value_trap_info = detect_inflation_value_trap(eff_fund, usd_analysis=usd_analysis)

    if fundamental_profile is not None and fundamental_profile.source != "unavailable":
        bs_sc = float(fund_quality_info["balance_sheet_quality_score"])
        q_grade = str(fund_quality_info["quality_grade"])
        pio = int(fund_quality_info["piotroski_like_score"])

        if bs_sc >= 75.0:
            composite = round(min(100.0, composite + (4.0 if bs_sc >= 82.0 else 2.0)), 1)
            reasons.append(
                f"Yüksek Bilanço Kalite Skoru ({bs_sc:.0f}/100, Not {q_grade}, Piotroski {pio}/9)"
            )
        elif fundamental_profile.grade == "A":
            reasons.append(
                f"Güçlü temel görünüm (Not {fundamental_profile.grade}, Skor {fundamental_profile.quality_score:.0f}/100)"
            )
        elif bs_sc < 38.0:
            composite = round(max(-100.0, composite - 4.0), 1)
            warnings.append(
                f"Zayıf bilanço kalitesi ({bs_sc:.0f}/100, Not {q_grade}, Piotroski {pio}/9)"
            )

        if value_trap_info.get("is_trap"):
            sev = str(value_trap_info.get("severity") or "MEDIUM")
            trap_rsns = "; ".join((value_trap_info.get("reasons") or [])[:2])
            composite = round(max(-100.0, composite - (5.0 if sev == "HIGH" else 2.5)), 1)
            warnings.insert(0, f"⚠️ Enflasyon-düzeltilmiş değer tuzağı ({sev}): {trap_rsns}")

        if rt.enable_fundamental_filter:
            if (
                fundamental_profile.pe_ratio is not None
                and (fundamental_profile.pe_ratio > rt.max_pe_ratio or fundamental_profile.pe_ratio < 0)
            ):
                block_buy = True
                warnings.append(
                    f"Temel filtre: F/K ({fundamental_profile.pe_ratio:.1f}) limit dışında (maks {rt.max_pe_ratio:.0f})"
                )

    mtf_confirmation_df = df_4h
    # Optional 4-Hour multi-timeframe confirmation
    mtf_info: dict[str, Any] | None = None
    if mtf_confirmation_df is not None and len(mtf_confirmation_df) >= 25:
        ind_4h = compute_indicators(mtf_confirmation_df)
        score_4h, pillars_4h, _, _ = score_bar(ind_4h, idx=-1, sr=None, weights=weights)
        aligned = (composite >= 20 and score_4h >= 15) or (composite <= -20 and score_4h <= -15)
        mtf_conf = calculate_mtf_confluence(df, df_4h=mtf_confirmation_df)
        if composite >= 25 and score_4h >= 20:
            composite = round(min(100.0, composite + 6.0), 1)
            reasons.append(f"4 Saatlik zaman dilimi yükselişi teyit ediyor (4H skor: {score_4h:+.1f})")
        elif composite >= 25 and score_4h <= -20:
            composite = round(composite - 8.0, 1)
            warnings.append(f"4 Saatlik grafik kısa vadeli zayıflık gösteriyor (4H skor: {score_4h:+.1f})")
        if mtf_conf.get("confluence_score", 50.0) >= 75.0:
            reasons.append(f"MTF Confluence: {mtf_conf.get('alignment_tr')} (Skor: {mtf_conf['confluence_score']})")
        mtf_info = {
            "timeframe": "4h",
            "score": score_4h,
            "trend": pillars_4h.trend,
            "momentum": pillars_4h.momentum,
            "rsi": round(float(ind_4h["RSI"].iloc[-1]), 1),
            "supertrend_bullish": bool(ind_4h["ST_Dir"].iloc[-1] == 1),
            "aligned": aligned,
            "confluence": mtf_conf,
        }

    # Opening Gap & Volume Breakout Evaluation
    gap_res = detect_opening_gap(df)
    breakout_res = detect_volume_breakout(df)
    if gap_res.get("has_gap") and gap_res.get("gap_type") == "BREAKOUT":
        composite = round(min(100.0, composite + 4.0), 1)
        reasons.append(f"Açılış Kırılım Boşluğu (+%{gap_res['gap_pct']:.1f}, {gap_res['gap_type_tr']})")
    elif gap_res.get("has_gap") and gap_res.get("gap_type") == "EXHAUSTION":
        warnings.append(f"Tükeniş Boşluğu Riski (%{gap_res['gap_pct']:.1f}, Boşluk Kapanma Riski)")

    if breakout_res.get("is_breakout") and breakout_res.get("confirmed"):
        if breakout_res["direction"] == "BULLISH":
            composite = round(min(100.0, composite + 5.0), 1)
            reasons.append(f"Hacimli Konsolidasyon Kırılımı (₺{breakout_res['breakout_level']:.2f}, RVOL {breakout_res['rvol']:.1f}x)")
        elif breakout_res["direction"] == "BEARISH":
            composite = round(max(-100.0, composite - 5.0), 1)
            warnings.append(f"Hacimli Destek Kırılımı (₺{breakout_res['breakout_level']:.2f}, RVOL {breakout_res['rvol']:.1f}x)")

    # Mean-Reversion (Oversold Bounce) sub-strategy evaluation
    mr_sig = score_mean_reversion(ind, idx=-1, sr=sr)
    if mr_sig.triggered:
        reasons.append(
            f"⚡ Aşırı Satım Tepki Kurulumu (Tepki Skoru {mr_sig.score:.0f}/100, Hedef ₺{mr_sig.target_mean_price:.2f})"
        )

    # Microstructure (LOB/OBI/VOI proxy) bounded adjustment
    micro_proxy = estimate_ohlcv_microstructure_proxy(df)
    micro_adj = float(np.clip(float(micro_proxy.get("score_adjustment") or 0.0), -4.0, 4.0))
    if abs(micro_adj) >= 1.5:
        composite = round(float(np.clip(composite + micro_adj, -100.0, 100.0)), 1)
        if micro_adj >= 1.5:
            reasons.append(
                f"📊 Mikro-yapı alış baskısı (OBI {float(micro_proxy.get('obi_proxy', 0.0)):+.2f}, DPI {float(micro_proxy.get('depth_pressure_index', 50.0)):.0f}/100)"
            )
        else:
            warnings.append(
                f"📊 Mikro-yapı satış baskısı (OBI {float(micro_proxy.get('obi_proxy', 0.0)):+.2f}, DPI {float(micro_proxy.get('depth_pressure_index', 50.0)):.0f}/100)"
            )
    if str(micro_proxy.get("shock_severity") or "NONE") in ("HIGH", "CRITICAL"):
        warnings.append(f"⚠️ Mikro-yapı likidite şoku tespit edildi ({micro_proxy.get('shock_severity')})")

    last = ind.iloc[-1]
    price = float(last["Close"])
    atr_val = float(last["ATR"])
    regime_mult = regime.risk_multiplier if regime else 1.0

    trade_plan = build_trade_plan(
        entry_price=price,
        atr_value=atr_val,
        nearest_support=sr.nearest_support,
        nearest_resistance=sr.nearest_resistance,
        equity_try=equity_try or risk_cfg.initial_capital_try,
        regime_multiplier=regime_mult,
        config=risk_cfg,
        regime=regime,
        micro_multiplier=float(micro_proxy.get("liquidity_shock", {}).get("liquidity_multiplier", 1.0)),
    )

    sig, sig_tr = classify_signal(
        composite_score=composite,
        trend_score=pillars.trend,
        rr_tp1=trade_plan.risk_reward_tp1,
        regime=regime,
        block_buy=block_buy,
        rsi_val=float(last["RSI"]),
        change_pct=float(last["Change_Pct"]),
    )

    if regime and regime.state == "BEAR" and composite >= 35.0 and sig == "HOLD" and not block_buy:
        warnings.append(
            f"XU100 Ayı rejimi nedeniyle giriş filtrelendi (gerekli skor ≥ {regime.min_buy_score:.0f})"
        )

    confidence = round(min(100.0, max(10.0, abs(composite) * 0.85 + 15.0)), 1)

    indicator_snapshot = {
        "ema9": round(float(last["EMA9"]), 2),
        "ema21": round(float(last["EMA21"]), 2),
        "ema50": round(float(last["EMA50"]), 2),
        "ema200": round(float(last["EMA200"]), 2),
        "rsi": round(float(last["RSI"]), 1),
        "macd": round(float(last["MACD"]), 3),
        "macd_signal": round(float(last["MACD_Signal"]), 3),
        "macd_hist": round(float(last["MACD_Hist"]), 3),
        "adx": round(float(last["ADX"]), 1),
        "supertrend": round(float(last["SuperTrend"]), 2),
        "supertrend_bullish": bool(last["ST_Dir"] == 1),
        "ichimoku_cloud_pos": int(last["Ichi_CloudPos"]),
        "ichimoku_tenkan": round(float(last["Ichi_Tenkan"]), 2),
        "ichimoku_kijun": round(float(last["Ichi_Kijun"]), 2),
        "rsi_bull_div": bool(last["RSI_Bull_Div"]),
        "rsi_bear_div": bool(last["RSI_Bear_Div"]),
        "macd_bull_div": bool(last["MACD_Bull_Div"]),
        "macd_bear_div": bool(last["MACD_Bear_Div"]),
        "atr": round(atr_val, 2),
        "atr_pct": round(float(last["ATR_Pct"]), 2),
        "rvol": round(float(last["RVOL"]), 2),
        "mfi": round(float(last["MFI"]), 1),
        "bb_width": round(float(last["BB_Width"]), 2),
        "bb_squeeze": bool(last["BB_Squeeze"]),
        "rs_20": round(float(last["RS_20"]), 2),
        "rs_60": round(float(last["RS_60"]), 2),
        "volume": int(last["Volume"]),
    }

    return SignalReport(
        symbol=info.symbol,
        name=info.name,
        sector=info.sector,
        timeframe=timeframe,
        as_of=str(ind.index[-1])[:16],
        source=source,
        price=round(price, 2),
        change_pct=round(float(last["Change_Pct"]), 2),
        signal=sig,
        signal_tr=sig_tr,
        composite_score=composite,
        confidence=confidence,
        pillars=pillars,
        indicators=indicator_snapshot,
        support_resistance=asdict(sr),
        trade_plan=trade_plan,
        mtf_confirmation=mtf_info,
        safety_guard=guard.to_dict(),
        fundamentals=fundamental_profile.to_dict() if fundamental_profile else None,
        fundamental_quality=fund_quality_info,
        value_trap=value_trap_info,
        mean_reversion=mr_sig.to_dict(),
        gap_analysis=gap_res,
        volume_breakout=breakout_res,
        reasons=reasons[:6],
        warnings=warnings[:5],
        regime_state=regime.state if regime else "UNKNOWN",
    )


def scan_universe_full(
    provider: MarketDataProvider,
    universe_name: str = "bist30",
    timeframe: str = "1d",
    equity_try: float | None = None,
    config: BotConfig | None = None,
    include_mtf_4h: bool = False,
    include_fundamentals: bool = False,
    force_refresh: bool = False,
    settings: RuntimeSettings | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> tuple[MarketRegime, MarketBreadth, list[SignalReport]]:
    """Scan any BIST universe (bist30, bist100, bist_tum all 625) with optional pagination."""
    cfg = config or DEFAULT_CONFIG
    stocks = get_universe(universe_name, offset=offset, limit=limit)
    symbols = [s.symbol for s in stocks]

    bench_daily = provider.get_benchmark(timeframe="1d", force_refresh=force_refresh)
    regime = evaluate_market_regime(bench_daily.df)

    bench_for_rs = (
        bench_daily.df
        if timeframe == "1d"
        else provider.get_benchmark(timeframe=timeframe, force_refresh=force_refresh).df
    )

    ohlcv_map = provider.get_many_ohlcv(
        symbols, timeframe=timeframe, force_refresh=force_refresh
    )

    ohlcv_4h_map: dict[str, Any] = {}
    if include_mtf_4h and timeframe == "1d":
        ohlcv_4h_map = provider.get_many_ohlcv(
            symbols, timeframe="4h", force_refresh=force_refresh
        )

    fund_provider = FundamentalProvider(config=cfg) if include_fundamentals else None

    reports: list[SignalReport] = []
    for sym in symbols:
        res = ohlcv_map.get(sym)
        if res is None or len(res.df) < 35:
            continue
        df_4h = ohlcv_4h_map[sym].df if sym in ohlcv_4h_map else None
        fund_prof = fund_provider.get_fundamentals(sym) if fund_provider else None
        try:
            rep = score_symbol(
                symbol=sym,
                df=res.df,
                source=res.source,
                timeframe=timeframe,
                benchmark_df=bench_for_rs,
                regime=regime,
                equity_try=equity_try,
                config=cfg,
                df_4h=df_4h,
                settings=settings,
                fundamental_profile=fund_prof,
            )
            reports.append(rep)
        except Exception:
            continue

    reports.sort(key=lambda r: r.composite_score, reverse=True)
    breadth = compute_market_breadth(reports)
    regime = evaluate_market_regime(bench_daily.df, breadth=breadth)
    return regime, breadth, reports


def scan_universe(
    provider: MarketDataProvider,
    universe_name: str = "bist30",
    timeframe: str = "1d",
    equity_try: float | None = None,
    config: BotConfig | None = None,
    include_mtf_4h: bool = False,
    force_refresh: bool = False,
    settings: RuntimeSettings | None = None,
) -> tuple[MarketRegime, list[SignalReport]]:
    """Backward-compatible wrapper returning (MarketRegime, list[SignalReport])."""
    regime, _, reports = scan_universe_full(
        provider=provider,
        universe_name=universe_name,
        timeframe=timeframe,
        equity_try=equity_try,
        config=config,
        include_mtf_4h=include_mtf_4h,
        force_refresh=force_refresh,
        settings=settings,
    )
    return regime, reports
