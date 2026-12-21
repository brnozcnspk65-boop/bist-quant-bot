"""Pure pandas/numpy technical indicator, Ichimoku, divergence & market structure engine (v2.0)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=min(span, 2)).mean()


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=min(window, 2)).mean()


def rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's moving average (RMA)."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    return result.fillna(50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return rma(tr, period).bfill()


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def stoch_rsi(
    close: pd.Series, rsi_period: int = 14, stoch_period: int = 14, k_smooth: int = 3, d_smooth: int = 3
) -> tuple[pd.Series, pd.Series]:
    r = rsi(close, rsi_period)
    low_r = r.rolling(stoch_period, min_periods=2).min()
    high_r = r.rolling(stoch_period, min_periods=2).max()
    denom = (high_r - low_r).replace(0.0, np.nan)
    raw = ((r - low_r) / denom * 100.0).fillna(50.0)
    k = raw.rolling(k_smooth, min_periods=1).mean()
    d = k.rolling(d_smooth, min_periods=1).mean()
    return k, d


def bollinger_bands(
    close: pd.Series, period: int = 20, std_mult: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    mid = sma(close, period)
    std = close.rolling(period, min_periods=2).std().fillna(0.0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    bandwidth = ((upper - lower) / mid.replace(0.0, np.nan) * 100.0).fillna(0.0)
    return upper, mid, lower, bandwidth


def adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    high = df["High"]
    low = df["Low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_val = atr(df, period).replace(0.0, np.nan)
    plus_di = 100.0 * rma(pd.Series(plus_dm, index=df.index), period) / atr_val
    minus_di = 100.0 * rma(pd.Series(minus_dm, index=df.index), period) / atr_val

    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    adx_val = rma(dx, period).fillna(0.0)
    return adx_val, plus_di.fillna(0.0), minus_di.fillna(0.0)


def supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> tuple[pd.Series, pd.Series]:
    """Compute SuperTrend line and direction (+1 bullish, -1 bearish)."""
    hl2 = (df["High"] + df["Low"]) / 2.0
    atr_val = atr(df, period).values
    close = df["Close"].values

    basic_upper = hl2.values + multiplier * atr_val
    basic_lower = hl2.values - multiplier * atr_val

    n = len(df)
    final_upper = np.copy(basic_upper)
    final_lower = np.copy(basic_lower)
    st = np.zeros(n, dtype=float)
    direction = np.ones(n, dtype=int)

    for i in range(1, n):
        if basic_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if basic_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lower[i]:
                direction[i] = -1
                st[i] = final_upper[i]
            else:
                direction[i] = 1
                st[i] = final_lower[i]
        else:
            if close[i] > final_upper[i]:
                direction[i] = 1
                st[i] = final_lower[i]
            else:
                direction[i] = -1
                st[i] = final_upper[i]

    if n > 0:
        st[0] = final_lower[0]

    return (
        pd.Series(st, index=df.index),
        pd.Series(direction, index=df.index),
    )


def ichimoku(
    df: pd.DataFrame, tenkan: int = 9, kijun: int = 26, senkou_b: int = 52
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Causal Ichimoku Kinko Hyo (Zero lookahead: Span A/B shifted +26 from past bars)."""
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tenkan_line = (high.rolling(tenkan, min_periods=2).max() + low.rolling(tenkan, min_periods=2).min()) / 2.0
    kijun_line = (high.rolling(kijun, min_periods=2).max() + low.rolling(kijun, min_periods=2).min()) / 2.0
    span_a = ((tenkan_line + kijun_line) / 2.0).shift(kijun).bfill()
    span_b = (
        (high.rolling(senkou_b, min_periods=2).max() + low.rolling(senkou_b, min_periods=2).min()) / 2.0
    ).shift(kijun).bfill()

    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
    # +1 above cloud, 0 inside cloud, -1 below cloud
    cloud_pos = pd.Series(
        np.where(close > cloud_top, 1, np.where(close < cloud_bot, -1, 0)),
        index=df.index,
    )
    return tenkan_line.bfill(), kijun_line.bfill(), span_a, span_b, cloud_pos


def detect_divergences(
    close: pd.Series,
    osc: pd.Series,
    lookback: int = 18,
    min_sep: int = 5,
) -> tuple[pd.Series, pd.Series]:
    """Causal (zero-lookahead) bullish & bearish divergence detector.

    Compares the most recent local extreme (within last 3 bars) against an earlier
    local extreme in [i - lookback, i - min_sep].
    """
    n = len(close)
    c = close.values
    o = osc.values
    bull = np.zeros(n, dtype=bool)
    bear = np.zeros(n, dtype=bool)

    for i in range(lookback + 2, n):
        # Recent window [i-2..i] vs earlier window [i-lookback..i-min_sep]
        prev_slice_start = i - lookback
        prev_slice_end = i - min_sep
        if prev_slice_end <= prev_slice_start:
            continue

        # Bullish divergence: lower low in price, higher low in oscillator
        prev_low_idx = prev_slice_start + int(np.argmin(c[prev_slice_start:prev_slice_end]))
        rec_low_val = c[i]
        if (
            rec_low_val < c[prev_low_idx] * 0.992
            and o[i] > o[prev_low_idx] + 2.5
            and o[i] < 48.0
        ):
            bull[i] = True

        # Bearish divergence: higher high in price, lower high in oscillator
        prev_high_idx = prev_slice_start + int(np.argmax(c[prev_slice_start:prev_slice_end]))
        rec_high_val = c[i]
        if (
            rec_high_val > c[prev_high_idx] * 1.008
            and o[i] < o[prev_high_idx] - 2.5
            and o[i] > 55.0
        ):
            bear[i] = True

    return pd.Series(bull, index=close.index), pd.Series(bear, index=close.index)


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff().fillna(0.0))
    return (direction * df["Volume"]).cumsum()


def mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    raw_mf = tp * df["Volume"]
    diff_tp = tp.diff()
    pos_mf = np.where(diff_tp > 0, raw_mf, 0.0)
    neg_mf = np.where(diff_tp < 0, raw_mf, 0.0)
    pos_sum = pd.Series(pos_mf, index=df.index).rolling(period, min_periods=2).sum()
    neg_sum = pd.Series(neg_mf, index=df.index).rolling(period, min_periods=2).sum()
    ratio = pos_sum / neg_sum.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + ratio))
    return result.fillna(50.0)


def detect_smart_money_accumulation(df: pd.DataFrame) -> dict[str, object]:
    """Detect Smart Money / Institutional Accumulation using OBV, MFI, RVOL and tight range breakouts."""
    if df is None or len(df) < 20:
        return {"score": 50.0, "signal": "NEUTRAL", "is_accumulating": False, "reasons": []}

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    obv_val = obv(df)
    obv_ema = ema(obv_val, 20)
    obv_bullish = bool(obv_val.iloc[-1] > obv_ema.iloc[-1])

    mfi_val = mfi(df, 14)
    last_mfi = float(mfi_val.iloc[-1])

    vol_sma20 = sma(volume.astype(float), 20).replace(0.0, np.nan)
    rvol_val = (volume / vol_sma20).fillna(1.0)
    last_rvol = float(rvol_val.iloc[-1])

    tr = atr(df, 14)
    tr_pct = tr / close.replace(0.0, np.nan) * 100.0
    recent_tr = tr_pct.tail(20)
    tr_min, tr_max = float(recent_tr.min()), float(recent_tr.max())
    tight_range = bool(float(tr_pct.iloc[-1]) <= tr_min + (tr_max - tr_min) * 0.35) if tr_max > tr_min else False

    tp = (high + low + close) / 3.0
    tp_vol = (tp * volume).rolling(20, min_periods=1).sum()
    vol_sum = volume.rolling(20, min_periods=1).sum().replace(0.0, np.nan)
    vwap20 = (tp_vol / vol_sum).fillna(close)
    above_vwap = bool(close.iloc[-1] > vwap20.iloc[-1])

    score = 50.0
    reasons: list[str] = []

    if obv_bullish:
        score += 15.0
        reasons.append("OBV 20 günlük ortalamanın üzerinde (Akıllı Para Girişi)")
    if 55.0 <= last_mfi <= 80.0:
        score += 15.0
        reasons.append(f"MFI para akışı pozitif ({last_mfi:.1f})")
    elif last_mfi > 80.0:
        score += 5.0
    if last_rvol >= 1.25:
        score += 10.0
        reasons.append(f"Yüksek göreceli hacim (RVOL {last_rvol:.1f}x)")
    if tight_range:
        score += 5.0
        reasons.append("Dar aralık sıkışması (Kurumsal Birikim Evresi)")
    if above_vwap:
        score += 5.0

    score = float(np.clip(score, 0.0, 100.0))
    is_accumulating = score >= 65.0
    sig = "ACCUMULATION" if is_accumulating else ("DISTRIBUTION" if score <= 35.0 else "NEUTRAL")

    return {
        "score": round(score, 1),
        "signal": sig,
        "is_accumulating": is_accumulating,
        "reasons": reasons,
    }


@dataclass
class SupportResistance:
    nearest_support: float | None
    nearest_resistance: float | None
    supports: list[float]
    resistances: list[float]
    dist_to_support_pct: float | None
    dist_to_resistance_pct: float | None


def detect_support_resistance(
    df: pd.DataFrame, lookback: int = 120, pivot_window: int = 5, cluster_pct: float = 0.015
) -> SupportResistance:
    """Identify swing-pivot support and resistance zones via fractal clustering."""
    if len(df) < pivot_window * 2 + 2:
        return SupportResistance(None, None, [], [], None, None)

    window_df = df.tail(lookback)
    highs = window_df["High"].values
    lows = window_df["Low"].values
    current_price = float(window_df["Close"].iloc[-1])

    raw_highs: list[float] = []
    raw_lows: list[float] = []
    n = len(window_df)

    for i in range(pivot_window, n - pivot_window):
        h_slice = highs[i - pivot_window : i + pivot_window + 1]
        l_slice = lows[i - pivot_window : i + pivot_window + 1]
        if highs[i] == np.max(h_slice):
            raw_highs.append(float(highs[i]))
        if lows[i] == np.min(l_slice):
            raw_lows.append(float(lows[i]))

    def _cluster(levels: list[float]) -> list[float]:
        if not levels:
            return []
        levels_sorted = sorted(levels)
        clusters: list[list[float]] = [[levels_sorted[0]]]
        for lvl in levels_sorted[1:]:
            if abs(lvl - clusters[-1][-1]) / max(clusters[-1][-1], 1e-6) <= cluster_pct:
                clusters[-1].append(lvl)
            else:
                clusters.append([lvl])
        return [round(float(np.mean(c)), 2) for c in clusters]

    all_pivots = _cluster(raw_highs + raw_lows)
    supports = sorted([lvl for lvl in all_pivots if lvl < current_price * 0.997], reverse=True)[:3]
    resistances = sorted([lvl for lvl in all_pivots if lvl > current_price * 1.003])[:3]

    if not supports:
        fallback_sup = round(float(window_df["Low"].tail(30).min()), 2)
        if fallback_sup < current_price:
            supports = [fallback_sup]
    if not resistances:
        fallback_res = round(float(window_df["High"].tail(30).max()), 2)
        if fallback_res > current_price:
            resistances = [fallback_res]

    nearest_sup = supports[0] if supports else None
    nearest_res = resistances[0] if resistances else None
    dist_sup = (
        round((current_price - nearest_sup) / current_price * 100.0, 2)
        if nearest_sup is not None
        else None
    )
    dist_res = (
        round((nearest_res - current_price) / current_price * 100.0, 2)
        if nearest_res is not None
        else None
    )

    return SupportResistance(
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
        supports=supports,
        resistances=resistances,
        dist_to_support_pct=dist_sup,
        dist_to_resistance_pct=dist_res,
    )


def compute_indicators(
    df: pd.DataFrame, benchmark_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Attach trend, Ichimoku, momentum, divergence, volume, volatility, and RS indicators."""
    out = df.copy()
    close = out["Close"]

    # Trend
    out["EMA9"] = ema(close, 9)
    out["EMA21"] = ema(close, 21)
    out["EMA50"] = ema(close, 50)
    out["EMA200"] = ema(close, 200)
    out["SMA20"] = sma(close, 20)
    out["SuperTrend"], out["ST_Dir"] = supertrend(out, period=10, multiplier=3.0)
    out["ADX"], out["PlusDI"], out["MinusDI"] = adx(out, period=14)
    (
        out["Ichi_Tenkan"],
        out["Ichi_Kijun"],
        out["Ichi_SpanA"],
        out["Ichi_SpanB"],
        out["Ichi_CloudPos"],
    ) = ichimoku(out)

    # Momentum & Divergences
    out["RSI"] = rsi(close, 14)
    out["RSI2"] = rsi(close, 2)
    out["MACD"], out["MACD_Signal"], out["MACD_Hist"] = macd(close, 12, 26, 9)
    out["StochRSI_K"], out["StochRSI_D"] = stoch_rsi(close, 14, 14, 3, 3)
    out["ROC10"] = close.pct_change(10).fillna(0.0) * 100.0
    out["RSI_Bull_Div"], out["RSI_Bear_Div"] = detect_divergences(close, out["RSI"])
    out["MACD_Bull_Div"], out["MACD_Bear_Div"] = detect_divergences(close, out["MACD_Hist"] * 10.0)

    # Volatility & Risk
    out["ATR"] = atr(out, 14)
    out["ATR_Pct"] = (out["ATR"] / close.replace(0.0, np.nan) * 100.0).fillna(0.0)
    out["BB_Upper"], out["BB_Mid"], out["BB_Lower"], out["BB_Width"] = bollinger_bands(close, 20, 2.0)

    kc_upper = out["EMA21"] + 1.5 * out["ATR"]
    kc_lower = out["EMA21"] - 1.5 * out["ATR"]
    out["BB_Squeeze"] = (out["BB_Upper"] < kc_upper) & (out["BB_Lower"] > kc_lower)

    # Volume & Money Flow
    vol_sma20 = sma(out["Volume"].astype(float), 20).replace(0.0, np.nan)
    out["RVOL"] = (out["Volume"] / vol_sma20).fillna(1.0)
    out["OBV"] = obv(out)
    out["OBV_EMA20"] = ema(out["OBV"], 20)
    out["MFI"] = mfi(out, 14)

    # Smart Money Accumulation Score
    obv_bull = out["OBV"] > out["OBV_EMA20"]
    mfi_bull = (out["MFI"] >= 55.0) & (out["MFI"] <= 80.0)
    rvol_bull = out["RVOL"] >= 1.25
    out["SmartMoney_Score"] = (
        50.0
        + np.where(obv_bull, 15.0, 0.0)
        + np.where(mfi_bull, 15.0, 0.0)
        + np.where(rvol_bull, 10.0, 0.0)
        + np.where(out["BB_Squeeze"], 10.0, 0.0)
    ).clip(0.0, 100.0)

    tp = (out["High"] + out["Low"] + out["Close"]) / 3.0
    tp_vol = (tp * out["Volume"]).rolling(20, min_periods=1).sum()
    vol_sum = out["Volume"].rolling(20, min_periods=1).sum().replace(0.0, np.nan)
    out["VWAP20"] = (tp_vol / vol_sum).fillna(close)

    # Donchian channels (20-bar breakout)
    out["DC_High20"] = out["High"].rolling(20, min_periods=2).max().shift(1)
    out["DC_Low20"] = out["Low"].rolling(20, min_periods=2).min().shift(1)

    # Daily/Bar Return % and TRY Turnover
    out["Change_Pct"] = close.pct_change().fillna(0.0) * 100.0
    out["Turnover_TRY"] = close * out["Volume"]

    # Relative Strength vs XU100 benchmark
    if benchmark_df is not None and not benchmark_df.empty:
        bench_close = benchmark_df["Close"].reindex(out.index, method="ffill")
        rs_ratio = close / bench_close.replace(0.0, np.nan)
        out["RS_Ratio"] = rs_ratio
        out["RS_20"] = rs_ratio.pct_change(20).fillna(0.0) * 100.0
        out["RS_60"] = rs_ratio.pct_change(60).fillna(0.0) * 100.0
    else:
        out["RS_Ratio"] = np.nan
        out["RS_20"] = 0.0
        out["RS_60"] = 0.0

    return out


def detect_chart_markers(ind: pd.DataFrame, max_markers: int = 24) -> list[dict[str, object]]:
    """Detect automatic TradingView chart markers: SuperTrend flips, Golden/Death Cross, Divergences & Squeeze Breakouts."""
    if ind is None or len(ind) < 5:
        return []

    markers: list[dict[str, object]] = []
    last_div_bull_i = -10
    last_div_bear_i = -10
    last_sq_i = -10
    last_dc_i = -10

    idx_list = list(ind.index)
    for i in range(1, len(ind)):
        row = ind.iloc[i]
        prev = ind.iloc[i - 1]
        dt = str(idx_list[i])[:16]
        close = float(row["Close"])
        rvol = float(row.get("RVOL", 1.0))

        # 1. SuperTrend Flips
        st_cur = int(row.get("ST_Dir", 0))
        st_prev = int(prev.get("ST_Dir", 0))
        if st_cur == 1 and st_prev == -1:
            markers.append(
                {
                    "date": dt,
                    "type": "SUPERTREND_BUY",
                    "position": "belowBar",
                    "shape": "arrowUp",
                    "color": "#10b981",
                    "text": "AL",
                    "label_tr": "🟢 SuperTrend AL Kırılımı",
                    "price": round(close, 2),
                }
            )
        elif st_cur == -1 and st_prev == 1:
            markers.append(
                {
                    "date": dt,
                    "type": "SUPERTREND_SELL",
                    "position": "aboveBar",
                    "shape": "arrowDown",
                    "color": "#f43f5e",
                    "text": "SAT",
                    "label_tr": "🔴 SuperTrend SAT Dönüşü",
                    "price": round(close, 2),
                }
            )

        # 2. Golden Cross / Death Cross (EMA50 x EMA200)
        e50_c, e200_c = float(row.get("EMA50", 0.0)), float(row.get("EMA200", 0.0))
        e50_p, e200_p = float(prev.get("EMA50", 0.0)), float(prev.get("EMA200", 0.0))
        if e50_p <= e200_p and e50_c > e200_c:
            markers.append(
                {
                    "date": dt,
                    "type": "GOLDEN_CROSS",
                    "position": "belowBar",
                    "shape": "circle",
                    "color": "#f59e0b",
                    "text": "GOLDEN",
                    "label_tr": "⭐ Golden Cross (EMA50 > EMA200)",
                    "price": round(close, 2),
                }
            )
        elif e50_p >= e200_p and e50_c < e200_c:
            markers.append(
                {
                    "date": dt,
                    "type": "DEATH_CROSS",
                    "position": "aboveBar",
                    "shape": "circle",
                    "color": "#ef4444",
                    "text": "DEATH",
                    "label_tr": "⚠️ Death Cross (EMA50 < EMA200)",
                    "price": round(close, 2),
                }
            )

        # 3. Bollinger Squeeze Upward Breakout
        sq_prev = bool(prev.get("BB_Squeeze", False))
        sq_cur = bool(row.get("BB_Squeeze", False))
        if sq_prev and not sq_cur and close > float(row.get("EMA21", close)) and rvol >= 1.25 and (i - last_sq_i) >= 6:
            last_sq_i = i
            markers.append(
                {
                    "date": dt,
                    "type": "SQUEEZE_BREAKOUT",
                    "position": "belowBar",
                    "shape": "arrowUp",
                    "color": "#38bdf8",
                    "text": "SIKIŞMA",
                    "label_tr": f"⚡ Sıkışma Yukarı Kırılımı (RVOL {rvol:.1f}x)",
                    "price": round(close, 2),
                }
            )

        # 4. 20-Bar Donchian High Breakout with Volume
        dc_hi = row.get("DC_High20")
        if dc_hi is not None and not pd.isna(dc_hi) and close > float(dc_hi) and rvol >= 1.45 and (i - last_dc_i) >= 10:
            last_dc_i = i
            markers.append(
                {
                    "date": dt,
                    "type": "DONCHIAN_BREAKOUT",
                    "position": "belowBar",
                    "shape": "arrowUp",
                    "color": "#22c55e",
                    "text": "KIRILIM",
                    "label_tr": f"🚀 20G Direnç Kırılımı (RVOL {rvol:.1f}x)",
                    "price": round(close, 2),
                }
            )

        # 5. RSI / MACD Bullish & Bearish Divergences (debounced by 6 bars)
        bull_div = bool(row.get("RSI_Bull_Div", False) or row.get("MACD_Bull_Div", False))
        bear_div = bool(row.get("RSI_Bear_Div", False) or row.get("MACD_Bear_Div", False))
        if bull_div and (i - last_div_bull_i) >= 6:
            last_div_bull_i = i
            markers.append(
                {
                    "date": dt,
                    "type": "BULL_DIV",
                    "position": "belowBar",
                    "shape": "circle",
                    "color": "#a78bfa",
                    "text": "BOĞA DİV",
                    "label_tr": "🟣 Pozitif Uyumsuzluk (Boğa Diverjans)",
                    "price": round(close, 2),
                }
            )
        if bear_div and (i - last_div_bear_i) >= 6:
            last_div_bear_i = i
            markers.append(
                {
                    "date": dt,
                    "type": "BEAR_DIV",
                    "position": "aboveBar",
                    "shape": "circle",
                    "color": "#fb923c",
                    "text": "AYI DİV",
                    "label_tr": "🟠 Negatif Uyumsuzluk (Ayı Diverjans)",
                    "price": round(close, 2),
                }
            )

    return markers[-max_markers:]


def detect_opening_gap(df: pd.DataFrame, min_gap_pct: float = 0.5) -> dict[str, Any]:
    """Detect opening price gap, direction, type (breakout, continuation, exhaustion, common) and fill risk."""
    if df is None or len(df) < 5:
        return {
            "has_gap": False,
            "gap_pct": 0.0,
            "gap_direction": "NONE",
            "gap_type": "NONE",
            "gap_type_tr": "Boşluk Yok",
            "gap_filled": True,
            "fill_risk": "LOW",
            "volume_support": False,
            "rvol": 1.0,
            "prev_close": 0.0,
            "curr_open": 0.0,
        }

    prev_close = float(df["Close"].iloc[-2])
    curr_open = float(df["Open"].iloc[-1])
    curr_high = float(df["High"].iloc[-1])
    curr_low = float(df["Low"].iloc[-1])

    if prev_close <= 0:
        gap_pct = 0.0
    else:
        gap_pct = ((curr_open - prev_close) / prev_close) * 100.0

    has_gap = abs(gap_pct) >= min_gap_pct
    gap_direction = "UP" if gap_pct >= min_gap_pct else ("DOWN" if gap_pct <= -min_gap_pct else "NONE")

    if gap_direction == "UP":
        gap_filled = bool(curr_low <= prev_close)
    elif gap_direction == "DOWN":
        gap_filled = bool(curr_high >= prev_close)
    else:
        gap_filled = True

    vol = df["Volume"].astype(float)
    vol_sma20 = float(vol.tail(20).mean()) if len(vol) >= 5 else 1.0
    curr_vol = float(vol.iloc[-1])
    rvol = (curr_vol / vol_sma20) if vol_sma20 > 0 else 1.0
    volume_support = rvol >= 1.25

    gap_type = "COMMON"
    gap_type_tr = "Olağan Boşluk"
    fill_risk = "MODERATE"

    if has_gap:
        past_highs = df["High"].iloc[-21:-1] if len(df) >= 22 else df["High"].iloc[:-1]
        past_lows = df["Low"].iloc[-21:-1] if len(df) >= 22 else df["Low"].iloc[:-1]
        max_past_high = float(past_highs.max()) if len(past_highs) > 0 else curr_open
        min_past_low = float(past_lows.min()) if len(past_lows) > 0 else curr_open
        rsi_val = float(rsi(df["Close"]).iloc[-1]) if len(df) >= 15 else 50.0

        if gap_direction == "UP" and curr_open > max_past_high and volume_support:
            gap_type = "BREAKOUT"
            gap_type_tr = "Kırılım Boşluğu (Breakout)"
            fill_risk = "LOW"
        elif gap_direction == "DOWN" and curr_open < min_past_low and volume_support:
            gap_type = "BREAKOUT"
            gap_type_tr = "Aşağı Kırılım Boşluğu"
            fill_risk = "LOW"
        elif (gap_direction == "UP" and rsi_val >= 75.0) or (gap_direction == "DOWN" and rsi_val <= 25.0):
            gap_type = "EXHAUSTION"
            gap_type_tr = "Tükeniş Boşluğu (Exhaustion)"
            fill_risk = "HIGH"
        elif abs(gap_pct) >= 1.5 and volume_support:
            gap_type = "CONTINUATION"
            gap_type_tr = "Kaçış / Devam Boşluğu (Continuation)"
            fill_risk = "MODERATE"

    return {
        "has_gap": has_gap,
        "gap_pct": round(gap_pct, 2),
        "gap_direction": gap_direction,
        "gap_type": gap_type,
        "gap_type_tr": gap_type_tr,
        "gap_filled": gap_filled,
        "fill_risk": fill_risk,
        "volume_support": volume_support,
        "rvol": round(rvol, 2),
        "prev_close": round(prev_close, 2),
        "curr_open": round(curr_open, 2),
    }


def detect_volume_breakout(df: pd.DataFrame, lookback: int = 20) -> dict[str, Any]:
    """Detect volume-backed consolidation resistance or support breakouts."""
    if df is None or len(df) < lookback + 2:
        return {
            "is_breakout": False,
            "direction": "NONE",
            "breakout_level": 0.0,
            "rvol": 1.0,
            "consolidation_range_pct": 0.0,
            "confirmed": False,
            "label_tr": "Kırılım Yok",
        }

    past_df = df.iloc[-lookback - 1 : -1]
    curr_bar = df.iloc[-1]

    high_res = float(past_df["High"].max())
    low_sup = float(past_df["Low"].min())
    close = float(curr_bar["Close"])
    vol = df["Volume"].astype(float)
    vol_sma = float(vol.iloc[-lookback - 1 : -1].mean()) if len(vol) >= lookback else 1.0
    curr_vol = float(curr_bar["Volume"])
    rvol = (curr_vol / vol_sma) if vol_sma > 0 else 1.0

    mid = (high_res + low_sup) / 2.0
    consol_range_pct = ((high_res - low_sup) / mid * 100.0) if mid > 0 else 0.0

    is_breakout = False
    direction = "NONE"
    breakout_level = 0.0
    confirmed = False
    label_tr = "Kırılım Yok"

    if close > high_res:
        is_breakout = True
        direction = "BULLISH"
        breakout_level = high_res
        confirmed = rvol >= 1.25
        label_tr = f"Direnç Kırılımı (₺{high_res:.2f}, RVOL {rvol:.1f}x)" if confirmed else f"Hacimsiz Direnç Testi (₺{high_res:.2f})"
    elif close < low_sup:
        is_breakout = True
        direction = "BEARISH"
        breakout_level = low_sup
        confirmed = rvol >= 1.25
        label_tr = f"Destek Kırılımı (₺{low_sup:.2f}, RVOL {rvol:.1f}x)" if confirmed else f"Hacimsiz Destek Testi (₺{low_sup:.2f})"

    return {
        "is_breakout": is_breakout,
        "direction": direction,
        "breakout_level": round(breakout_level, 2),
        "rvol": round(rvol, 2),
        "consolidation_range_pct": round(consol_range_pct, 1),
        "confirmed": confirmed,
        "label_tr": label_tr,
    }


def compute_microstructure_proxy(df: pd.DataFrame) -> dict[str, Any]:
    """Compute OHLCV-based order-flow imbalance and spread-shock proxy (zero lookahead)."""
    from bist_bot.microstructure import estimate_ohlcv_microstructure_proxy

    return estimate_ohlcv_microstructure_proxy(df)

