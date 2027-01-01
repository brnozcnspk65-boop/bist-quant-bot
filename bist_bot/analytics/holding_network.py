"""BIST Holding-Subsidiary NAV Discount Arbitrage, Lead-Lag Propagation & Systemic Contagion Engine.

Strict zero-fabricated-data policy:
  - Ownership percentages reflect documented KAP reference direct stakes.
  - NAV discounts, z-scores, and Lead-Lag correlations are computed strictly
    from caller-supplied live market caps and realized price/return series.
  - Missing inputs always yield None / insufficient_data (never guessed values).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

HOLDING_SUBSIDIARY_MATRIX: dict[str, dict[str, Any]] = {
    "KCHOL": {
        "name_tr": "Koç Holding",
        "sector": "Holding",
        "subsidiaries": {
            "TUPRS": {"stake_pct": 0.3914, "sector": "Enerji", "relationship": "direct"},
            "FROTO": {"stake_pct": 0.3865, "sector": "Otomotiv", "relationship": "direct"},
            "ARCLK": {"stake_pct": 0.4051, "sector": "Dayanıklı Tüketim", "relationship": "direct"},
            "YKBNK": {"stake_pct": 0.4095, "sector": "Bankacılık", "relationship": "direct"},
            "TOASO": {"stake_pct": 0.3759, "sector": "Otomotiv", "relationship": "direct"},
            "AYGAZ": {"stake_pct": 0.4068, "sector": "Enerji", "relationship": "direct"},
            "OTKAR": {"stake_pct": 0.4468, "sector": "Savunma/Otomotiv", "relationship": "direct"},
            "TTRAK": {"stake_pct": 0.3750, "sector": "Otomotiv", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "Doğrudan halka açık ana iştirak payları (KAP referans matrisi)",
    },
    "SAHOL": {
        "name_tr": "Sabancı Holding",
        "sector": "Holding",
        "subsidiaries": {
            "AKBNK": {"stake_pct": 0.4075, "sector": "Bankacılık", "relationship": "direct"},
            "ENJSA": {"stake_pct": 0.4000, "sector": "Enerji", "relationship": "direct"},
            "KORDS": {"stake_pct": 0.7111, "sector": "Sanayi", "relationship": "direct"},
            "BRISA": {"stake_pct": 0.4363, "sector": "Otomotiv/Lastik", "relationship": "direct"},
            "CIMSA": {"stake_pct": 0.5454, "sector": "Çimento", "relationship": "direct"},
            "AKCNS": {"stake_pct": 0.3972, "sector": "Çimento", "relationship": "direct"},
            "AGESA": {"stake_pct": 0.4000, "sector": "Sigorta", "relationship": "direct"},
            "AKGRT": {"stake_pct": 0.3600, "sector": "Sigorta", "relationship": "direct"},
            "TKNSA": {"stake_pct": 0.5000, "sector": "Perakende", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "Doğrudan halka açık ana iştirak payları (KAP referans matrisi)",
    },
    "DOHOL": {
        "name_tr": "Doğan Holding",
        "sector": "Holding",
        "subsidiaries": {
            "GWIND": {"stake_pct": 0.7000, "sector": "Enerji", "relationship": "direct"},
            "KAREL": {"stake_pct": 0.3960, "sector": "Teknoloji", "relationship": "direct"},
            "DITAS": {"stake_pct": 0.6820, "sector": "Otomotiv Yan Sanayi", "relationship": "direct"},
            "CELHA": {"stake_pct": 0.7000, "sector": "Metal", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "Halka açık iştirakler; halka kapalı enerji/finans varlıkları hariçtir.",
    },
    "ISCTR": {
        "name_tr": "Türkiye İş Bankası",
        "sector": "Bankacılık/Holding",
        "subsidiaries": {
            "SISE": {"stake_pct": 0.5106, "sector": "Cam/Sanayi", "relationship": "direct"},
            "ANSGR": {"stake_pct": 0.6256, "sector": "Sigorta", "relationship": "direct"},
            "TSKB": {"stake_pct": 0.5137, "sector": "Bankacılık", "relationship": "direct"},
            "ISGYO": {"stake_pct": 0.5206, "sector": "GYO", "relationship": "direct"},
            "ISMEN": {"stake_pct": 0.7069, "sector": "Aracı Kurum", "relationship": "direct"},
            "ANHYT": {"stake_pct": 0.6213, "sector": "Emeklilik", "relationship": "direct"},
            "ISFIN": {"stake_pct": 0.5812, "sector": "Finansal Kiralama", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "İş Bankası halka açık iştirak portföyü (banka ana faaliyet değeri hariçtir).",
    },
    "AGHOL": {
        "name_tr": "AG Anadolu Grubu Holding",
        "sector": "Holding",
        "subsidiaries": {
            "AEFES": {"stake_pct": 0.4305, "sector": "İçecek", "relationship": "direct"},
            "MGROS": {"stake_pct": 0.4918, "sector": "Perakende", "relationship": "direct"},
            "ASUZU": {"stake_pct": 0.5540, "sector": "Otomotiv", "relationship": "direct"},
            "ADEL": {"stake_pct": 0.5689, "sector": "Kırtasiye", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "Doğrudan paylar; CCOLA çift sayımı önlemek için AEFES üzerinden izlenir.",
    },
    "TKFEN": {
        "name_tr": "Tekfen Holding",
        "sector": "Holding",
        "subsidiaries": {},
        "nav_coverage_note_tr": "Ağırlıklı halka kapalı iştirakler (Toros Tarım, Tekfen İnşaat) — halka açık NAV kısmi.",
    },
    "ALARK": {
        "name_tr": "Alarko Holding",
        "sector": "Holding",
        "subsidiaries": {
            "ALGYO": {"stake_pct": 0.5120, "sector": "GYO", "relationship": "direct"},
            "ALCAR": {"stake_pct": 0.4270, "sector": "İklimlendirme", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "Halka açık iştirakler; halka kapalı enerji üretim varlıkları hariçtir.",
    },
    "GSDHO": {
        "name_tr": "GSD Holding",
        "sector": "Holding",
        "subsidiaries": {
            "GSDDE": {"stake_pct": 0.6929, "sector": "Denizcilik", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "Halka açık denizcilik iştiraki; finansal iştirakler ayrıca izlenmelidir.",
    },
    "VERUS": {
        "name_tr": "Verusa Holding",
        "sector": "Holding",
        "subsidiaries": {
            "VERTU": {"stake_pct": 0.6400, "sector": "Girişim Sermayesi", "relationship": "direct"},
            "ACSEL": {"stake_pct": 0.4700, "sector": "Kimya", "relationship": "direct"},
            "PAMEL": {"stake_pct": 0.6500, "sector": "Enerji", "relationship": "direct"},
        },
        "nav_coverage_note_tr": "Halka açık doğrudan iştirak payları (KAP referans matrisi).",
    },
}


def _pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
        return x if math.isfinite(x) and x > 0.0 else None
    except (TypeError, ValueError):
        return None


def _fin_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def get_holding_ownership_summary(symbol: str) -> dict[str, Any] | None:
    """Return static KAP ownership structure metadata for a known BIST holding."""
    sym = str(symbol or "").upper().strip().replace(".IS", "")
    meta = HOLDING_SUBSIDIARY_MATRIX.get(sym)
    if not meta:
        return None
    subs = meta.get("subsidiaries") or {}
    return {
        "symbol": sym,
        "name_tr": meta.get("name_tr", sym),
        "is_holding": True,
        "listed_subsidiary_count": len(subs),
        "subsidiaries": [
            {
                "symbol": s_sym,
                "stake_pct": round(float(info["stake_pct"]) * 100.0, 2),
                "sector": info.get("sector", "Diğer"),
            }
            for s_sym, info in subs.items()
        ],
        "nav_coverage_note_tr": meta.get("nav_coverage_note_tr", ""),
    }


def _compute_historical_nav_zscore(
    holding_sym: str,
    holding_mcap: float,
    subsidiary_stakes: dict[str, float],
    sub_mcaps: dict[str, float],
    net_cash_try: float,
    price_history: Mapping[str, pd.Series] | None,
    min_obs: int = 20,
) -> dict[str, Any]:
    """Compute real-history NAV discount z-score using constant-share implied historical market caps."""
    empty = {
        "nav_discount_zscore": None,
        "hist_mean_discount_pct": None,
        "hist_std_discount_pct": None,
        "history_obs": 0,
    }
    if not price_history or holding_sym not in price_history or not sub_mcaps:
        return empty

    h_ser = price_history.get(holding_sym)
    if not isinstance(h_ser, pd.Series) or len(h_ser) < min_obs:
        return empty

    cols: dict[str, pd.Series] = {holding_sym: pd.to_numeric(h_ser, errors="coerce")}
    for s_sym in sub_mcaps:
        s_ser = price_history.get(s_sym)
        if isinstance(s_ser, pd.Series) and len(s_ser) >= min_obs:
            cols[s_sym] = pd.to_numeric(s_ser, errors="coerce")

    usable_subs = [s for s in sub_mcaps if s in cols]
    if not usable_subs:
        return empty

    aligned = pd.DataFrame(cols).dropna()
    if len(aligned) < min_obs:
        return {**empty, "history_obs": int(len(aligned))}

    h_last = float(aligned[holding_sym].iloc[-1])
    if not math.isfinite(h_last) or h_last <= 0.0:
        return empty
    h_shares = holding_mcap / h_last
    h_mc_hist = aligned[holding_sym].to_numpy(dtype=float) * h_shares

    nav_hist = np.full(len(aligned), float(net_cash_try), dtype=float)
    for s_sym in usable_subs:
        s_last = float(aligned[s_sym].iloc[-1])
        if not math.isfinite(s_last) or s_last <= 0.0:
            continue
        s_shares = sub_mcaps[s_sym] / s_last
        nav_hist += subsidiary_stakes[s_sym] * s_shares * aligned[s_sym].to_numpy(dtype=float)

    valid = (nav_hist > 0.0) & (h_mc_hist > 0.0)
    if int(np.sum(valid)) < min_obs:
        return {**empty, "history_obs": int(np.sum(valid))}

    disc_hist = ((nav_hist[valid] - h_mc_hist[valid]) / nav_hist[valid]) * 100.0
    mean_d = float(np.mean(disc_hist))
    std_d = float(np.std(disc_hist, ddof=1))
    curr_d = float(disc_hist[-1])
    z = (curr_d - mean_d) / std_d if std_d > 1e-6 else None
    return {
        "nav_discount_zscore": round(z, 3) if z is not None and math.isfinite(z) else None,
        "hist_mean_discount_pct": round(mean_d, 2),
        "hist_std_discount_pct": round(std_d, 2),
        "history_obs": int(np.sum(valid)),
    }


def compute_holding_nav_analysis(
    market_caps: Mapping[str, float],
    net_cash_map: Mapping[str, float] | None = None,
    price_history: Mapping[str, pd.Series] | None = None,
    symbols: Sequence[str] | None = None,
    min_history_obs: int = 20,
) -> dict[str, Any]:
    """Compute live NAV, discount/premium %, coverage, and historical z-score for BIST holdings."""
    mcap_clean = {str(k).upper().replace(".IS", ""): v for k, v in market_caps.items()}
    nc_clean = {str(k).upper().replace(".IS", ""): v for k, v in (net_cash_map or {}).items()}
    ph_clean = (
        {str(k).upper().replace(".IS", ""): v for k, v in price_history.items()}
        if price_history
        else None
    )

    target_syms = (
        [str(s).upper().replace(".IS", "") for s in symbols]
        if symbols
        else sorted(HOLDING_SUBSIDIARY_MATRIX.keys())
    )

    results: list[dict[str, Any]] = []
    valid_discounts: list[float] = []

    for h_sym in target_syms:
        meta = HOLDING_SUBSIDIARY_MATRIX.get(h_sym)
        if not meta:
            continue
        subs_meta: dict[str, dict[str, Any]] = meta.get("subsidiaries") or {}
        h_mcap = _pos_float(mcap_clean.get(h_sym))
        nc_raw = _fin_float(nc_clean.get(h_sym))
        net_cash_provided = nc_raw is not None
        net_cash_try = float(nc_raw) if nc_raw is not None else 0.0

        total_stake_w = sum(float(info["stake_pct"]) for info in subs_meta.values())
        covered_stake_w = 0.0
        listed_nav_try = 0.0
        sub_mcaps: dict[str, float] = {}
        sub_stakes: dict[str, float] = {}
        sub_rows: list[dict[str, Any]] = []

        for s_sym, info in subs_meta.items():
            stake = float(info["stake_pct"])
            sub_stakes[s_sym] = stake
            s_mcap = _pos_float(mcap_clean.get(s_sym))
            if s_mcap is not None:
                contrib = stake * s_mcap
                listed_nav_try += contrib
                covered_stake_w += stake
                sub_mcaps[s_sym] = s_mcap
                sub_rows.append(
                    {
                        "symbol": s_sym,
                        "stake_pct": round(stake * 100.0, 2),
                        "market_cap_try": round(s_mcap, 2),
                        "nav_contribution_try": round(contrib, 2),
                        "sector": info.get("sector", "Diğer"),
                    }
                )
            else:
                sub_rows.append(
                    {
                        "symbol": s_sym,
                        "stake_pct": round(stake * 100.0, 2),
                        "market_cap_try": None,
                        "nav_contribution_try": None,
                        "sector": info.get("sector", "Diğer"),
                    }
                )

        coverage_pct = (covered_stake_w / total_stake_w * 100.0) if total_stake_w > 0 else 0.0
        nav_try = listed_nav_try + net_cash_try

        if h_mcap is not None and sub_mcaps and nav_try > 0.0:
            discount_pct = ((nav_try - h_mcap) / nav_try) * 100.0
            nav_multiple = h_mcap / nav_try
            implied_upside_pct = ((nav_try / h_mcap) - 1.0) * 100.0
            hist = _compute_historical_nav_zscore(
                holding_sym=h_sym,
                holding_mcap=h_mcap,
                subsidiary_stakes=sub_stakes,
                sub_mcaps=sub_mcaps,
                net_cash_try=net_cash_try,
                price_history=ph_clean,
                min_obs=min_history_obs,
            )
            z_val = hist["nav_discount_zscore"]
            if discount_pct >= 30.0 and (z_val is None or z_val >= 1.0):
                signal, signal_tr = "STRONG_DISCOUNT_ARB", "Güçlü NAV İskontosu"
            elif discount_pct >= 20.0 or (z_val is not None and z_val >= 1.5):
                signal, signal_tr = "DISCOUNT_OPPORTUNITY", "İskonto Fırsatı"
            elif discount_pct <= -10.0 or (z_val is not None and z_val <= -1.5):
                signal, signal_tr = "PREMIUM_EXPENSIVE", "NAV Üstü Primli"
            else:
                signal, signal_tr = "FAIR_VALUE", "Adil Değer Aralığı"

            for sr in sub_rows:
                if sr["nav_contribution_try"] is not None and nav_try > 0:
                    sr["nav_weight_pct"] = round(sr["nav_contribution_try"] / nav_try * 100.0, 2)
                else:
                    sr["nav_weight_pct"] = None

            valid_discounts.append(discount_pct)
            data_status = "complete" if coverage_pct >= 99.9 else "partial"
            results.append(
                {
                    "symbol": h_sym,
                    "name_tr": meta.get("name_tr", h_sym),
                    "data_status": data_status,
                    "holding_market_cap_try": round(h_mcap, 2),
                    "listed_nav_try": round(listed_nav_try, 2),
                    "net_cash_try": round(net_cash_try, 2),
                    "net_cash_provided": net_cash_provided,
                    "nav_try": round(nav_try, 2),
                    "nav_discount_pct": round(discount_pct, 2),
                    "nav_multiple": round(nav_multiple, 3),
                    "implied_upside_pct": round(implied_upside_pct, 2),
                    "coverage_pct": round(coverage_pct, 1),
                    "signal": signal,
                    "signal_tr": signal_tr,
                    "nav_coverage_note_tr": meta.get("nav_coverage_note_tr", ""),
                    "subsidiaries": sub_rows,
                    **hist,
                }
            )
        else:
            results.append(
                {
                    "symbol": h_sym,
                    "name_tr": meta.get("name_tr", h_sym),
                    "data_status": "insufficient_data",
                    "holding_market_cap_try": round(h_mcap, 2) if h_mcap is not None else None,
                    "listed_nav_try": round(listed_nav_try, 2) if listed_nav_try > 0 else None,
                    "net_cash_try": round(net_cash_try, 2) if net_cash_provided else None,
                    "net_cash_provided": net_cash_provided,
                    "nav_try": None,
                    "nav_discount_pct": None,
                    "nav_multiple": None,
                    "implied_upside_pct": None,
                    "coverage_pct": round(coverage_pct, 1),
                    "nav_discount_zscore": None,
                    "hist_mean_discount_pct": None,
                    "hist_std_discount_pct": None,
                    "history_obs": 0,
                    "signal": "INSUFFICIENT_DATA",
                    "signal_tr": "Yetersiz Veri",
                    "nav_coverage_note_tr": meta.get("nav_coverage_note_tr", ""),
                    "subsidiaries": sub_rows,
                }
            )

    results.sort(
        key=lambda r: (r["nav_discount_pct"] is None, -(r["nav_discount_pct"] or 0.0))
    )
    return {
        "methodology": "live_listed_subsidiary_nav_plus_net_cash",
        "holdings": results,
        "summary": {
            "total_holdings": len(results),
            "valued_holdings": len(valid_discounts),
            "avg_discount_pct": round(float(np.mean(valid_discounts)), 2) if valid_discounts else None,
            "max_discount_pct": round(float(np.max(valid_discounts)), 2) if valid_discounts else None,
            "discount_opportunities": sum(
                1 for r in results if r["signal"] in ("STRONG_DISCOUNT_ARB", "DISCOUNT_OPPORTUNITY")
            ),
        },
    }


def compute_lead_lag_network(
    returns: pd.DataFrame | Mapping[str, pd.Series],
    max_lag: int = 2,
    min_obs: int = 20,
    min_abs_corr: float = 0.15,
) -> dict[str, Any]:
    """Compute lag-1 / lag-2 directional Lead-Lag propagation metrics strictly from realized returns."""
    if isinstance(returns, pd.DataFrame):
        df = returns.copy()
    elif returns:
        df = pd.DataFrame(dict(returns))
    else:
        df = pd.DataFrame()

    if df.empty or len(df.columns) < 2:
        return {
            "methodology": "lagged_cross_correlation_granger_asymmetry",
            "data_status": "insufficient_data",
            "max_lag": int(max_lag),
            "edges": [],
            "leaders": [],
            "laggards": [],
            "symbol_scores": {},
            "summary": {"edge_count": 0, "symbols_count": int(len(df.columns)), "observations": int(len(df))},
        }

    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    symbols = [str(c).upper().replace(".IS", "") for c in df.columns]
    df.columns = symbols
    lags = [k for k in (1, 2) if k <= max(1, min(2, int(max_lag)))]

    edges: list[dict[str, Any]] = []
    outgoing_power: dict[str, float] = {s: 0.0 for s in symbols}
    incoming_power: dict[str, float] = {s: 0.0 for s in symbols}
    pred_num: dict[str, float] = {s: 0.0 for s in symbols}
    pred_den: dict[str, float] = {s: 0.0 for s in symbols}
    valid_pair_count = 0

    for i_idx, src in enumerate(symbols):
        r_src_all = df[src]
        for j_idx, dst in enumerate(symbols):
            if i_idx == j_idx:
                continue
            r_dst_all = df[dst]
            best_edge: dict[str, Any] | None = None
            best_score = -1.0

            for lag in lags:
                pair_fwd = pd.concat([r_src_all.shift(lag), r_dst_all], axis=1).dropna()
                pair_rev = pd.concat([r_dst_all.shift(lag), r_src_all], axis=1).dropna()
                n = len(pair_fwd)
                if n < min_obs:
                    continue
                valid_pair_count += 1
                x = pair_fwd.iloc[:, 0].to_numpy(dtype=float)
                y = pair_fwd.iloc[:, 1].to_numpy(dtype=float)
                sx = float(np.std(x, ddof=1))
                sy = float(np.std(y, ddof=1))
                if sx <= 1e-12 or sy <= 1e-12:
                    continue
                corr = float(np.corrcoef(x, y)[0, 1])
                if not math.isfinite(corr):
                    continue

                rev_corr = 0.0
                if len(pair_rev) >= min_obs:
                    rx = pair_rev.iloc[:, 0].to_numpy(dtype=float)
                    ry = pair_rev.iloc[:, 1].to_numpy(dtype=float)
                    if float(np.std(rx, ddof=1)) > 1e-12 and float(np.std(ry, ddof=1)) > 1e-12:
                        rc = float(np.corrcoef(rx, ry)[0, 1])
                        if math.isfinite(rc):
                            rev_corr = rc

                abs_c = abs(corr)
                if abs_c < min_abs_corr:
                    continue

                asymmetry = abs_c - abs(rev_corr)
                t_stat = corr * math.sqrt((n - 2) / max(1.0 - corr * corr, 1e-9))
                beta = float(np.cov(x, y, ddof=1)[0, 1]) / max(sx * sx, 1e-12)

                # Signal uses only already-realized return at tail of series (no look-ahead)
                src_non_na = r_src_all.dropna()
                if len(src_non_na) >= lag:
                    latest_src_ret = float(src_non_na.iloc[-lag])
                else:
                    latest_src_ret = 0.0
                implied_spillover_pct = beta * latest_src_ret * 100.0

                if abs_c > best_score:
                    best_score = abs_c
                    best_edge = {
                        "leader": src,
                        "laggard": dst,
                        "lag": int(lag),
                        "correlation": round(corr, 4),
                        "reverse_correlation": round(rev_corr, 4),
                        "asymmetry": round(asymmetry, 4),
                        "beta": round(beta, 4),
                        "t_stat": round(t_stat, 3),
                        "observations": int(n),
                        "implied_next_pct": round(implied_spillover_pct, 3),
                    }

            if best_edge is not None:
                edges.append(best_edge)
                w = abs(best_edge["correlation"])
                outgoing_power[src] += w
                incoming_power[dst] += w
                pred_num[dst] += w * best_edge["implied_next_pct"]
                pred_den[dst] += w

    edges.sort(key=lambda e: (abs(e["correlation"]), e["asymmetry"]), reverse=True)
    symbol_scores: dict[str, dict[str, Any]] = {}
    for s in symbols:
        ll_alpha = (pred_num[s] / pred_den[s]) if pred_den[s] > 1e-9 else None
        symbol_scores[s] = {
            "symbol": s,
            "lead_power": round(outgoing_power[s], 4),
            "lag_sensitivity": round(incoming_power[s], 4),
            "net_lead_score": round(outgoing_power[s] - incoming_power[s], 4),
            "lead_lag_alpha": round(max(-10.0, min(10.0, ll_alpha)), 3) if ll_alpha is not None else None,
        }

    leaders = sorted(
        [v for v in symbol_scores.values() if v["lead_power"] > 0],
        key=lambda v: v["lead_power"],
        reverse=True,
    )[:10]
    laggards = sorted(
        [v for v in symbol_scores.values() if v["lag_sensitivity"] > 0],
        key=lambda v: v["lag_sensitivity"],
        reverse=True,
    )[:10]

    status = "ok" if valid_pair_count > 0 else "insufficient_data"
    return {
        "methodology": "lagged_cross_correlation_granger_asymmetry",
        "data_status": status,
        "max_lag": int(max_lag),
        "min_abs_corr": float(min_abs_corr),
        "edges": edges[:60],
        "leaders": leaders,
        "laggards": laggards,
        "symbol_scores": symbol_scores,
        "summary": {
            "edge_count": len(edges),
            "symbols_count": len(symbols),
            "observations": int(len(df)),
        },
    }


def _build_ownership_graph(
    extra_returns: pd.DataFrame | None = None,
    corr_threshold: float = 0.45,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Build directed weighted contagion adjacency map: adj[src][dst] = exposure weight."""
    node_set: set[str] = set()
    adj: dict[str, dict[str, float]] = {}

    def _add_edge(src: str, dst: str, w: float) -> None:
        if src == dst or w <= 0.0:
            return
        node_set.add(src)
        node_set.add(dst)
        d = adj.setdefault(src, {})
        d[dst] = min(0.95, max(d.get(dst, 0.0), w))

    for h_sym, meta in HOLDING_SUBSIDIARY_MATRIX.items():
        node_set.add(h_sym)
        for s_sym, info in (meta.get("subsidiaries") or {}).items():
            stake = float(info["stake_pct"])
            # Subsidiary distress hits holding NAV proportionally to stake
            _add_edge(s_sym, h_sym, min(0.85, stake))
            # Holding stress spills over to subsidiary via funding/control/sentiment (attenuated)
            _add_edge(h_sym, s_sym, min(0.55, stake * 0.45))

    if isinstance(extra_returns, pd.DataFrame) and len(extra_returns) >= 20 and len(extra_returns.columns) >= 2:
        cols = [str(c).upper().replace(".IS", "") for c in extra_returns.columns]
        ret_num = extra_returns.copy()
        ret_num.columns = cols
        ret_num = ret_num.apply(pd.to_numeric, errors="coerce")
        corr_mat = ret_num.corr()
        for a in cols:
            for b in cols:
                if a == b:
                    continue
                c_val = corr_mat.loc[a, b] if (a in corr_mat.index and b in corr_mat.columns) else float("nan")
                if math.isfinite(float(c_val)) and float(c_val) >= corr_threshold:
                    _add_edge(a, b, min(0.40, float(c_val) * 0.45))

    nodes = sorted(node_set)
    for n in nodes:
        adj.setdefault(n, {})
    return nodes, adj


def _compute_pagerank(
    nodes: list[str],
    adj: dict[str, dict[str, float]],
    damping: float = 0.85,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> dict[str, float]:
    """Power-iteration weighted PageRank centrality (sums to 1.0)."""
    n = len(nodes)
    if n == 0:
        return {}
    idx = {s: i for i, s in enumerate(nodes)}
    out_sum = np.zeros(n, dtype=float)
    for src, nbrs in adj.items():
        out_sum[idx[src]] = sum(nbrs.values())

    pr = np.full(n, 1.0 / n, dtype=float)
    base = (1.0 - damping) / n
    for _ in range(max_iter):
        new_pr = np.full(n, base, dtype=float)
        dangling = float(np.sum(pr[out_sum <= 1e-12]))
        new_pr += damping * dangling / n
        for src, nbrs in adj.items():
            si = idx[src]
            denom = out_sum[si]
            if denom <= 1e-12:
                continue
            share = damping * pr[si] / denom
            for dst, w in nbrs.items():
                new_pr[idx[dst]] += share * w
        diff = float(np.sum(np.abs(new_pr - pr)))
        pr = new_pr
        if diff < tol:
            break
    tot = float(np.sum(pr))
    if tot > 0:
        pr /= tot
    return {nodes[i]: float(pr[i]) for i in range(n)}


def _run_debtrank_shock(
    nodes: list[str],
    adj: dict[str, dict[str, float]],
    origin: str,
    shock_frac: float,
    node_weights: dict[str, float],
    max_rounds: int = 12,
) -> dict[str, Any]:
    """DebtRank-style iterative distress propagation (each node transmits stress once)."""
    h = {n: 0.0 for n in nodes}
    state = {n: "UNDISTRESSED" for n in nodes}
    if origin not in h:
        return {
            "origin_symbol": origin,
            "shock_pct": round(-abs(shock_frac) * 100.0, 2),
            "debtrank_score_pct": 0.0,
            "rounds": 0,
            "impacted_nodes": [],
        }

    s0 = max(0.0, min(1.0, abs(shock_frac)))
    h[origin] = s0
    state[origin] = "DISTRESSED"

    rounds = 0
    for _ in range(max_rounds):
        active = [n for n in nodes if state[n] == "DISTRESSED"]
        if not active:
            break
        rounds += 1
        delta: dict[str, float] = {n: 0.0 for n in nodes}
        for src in active:
            for dst, w in adj.get(src, {}).items():
                if state[dst] != "INACTIVE":
                    delta[dst] += w * h[src]
        for src in active:
            state[src] = "INACTIVE"
        for dst in nodes:
            if delta[dst] > 1e-6 and state[dst] != "INACTIVE":
                prev_h = h[dst]
                h[dst] = min(1.0, prev_h + delta[dst])
                if h[dst] > prev_h + 1e-6 and state[dst] == "UNDISTRESSED":
                    state[dst] = "DISTRESSED"

    dr_sum = 0.0
    impacted: list[dict[str, Any]] = []
    for n in nodes:
        if n == origin:
            continue
        if h[n] > 1e-5:
            dr_sum += node_weights.get(n, 0.0) * h[n]
            impacted.append(
                {
                    "symbol": n,
                    "distress": round(h[n], 4),
                    "loss_pct": round(-h[n] * 100.0, 2),
                }
            )
    impacted.sort(key=lambda r: r["distress"], reverse=True)
    return {
        "origin_symbol": origin,
        "shock_pct": round(-s0 * 100.0, 2),
        "debtrank_score_pct": round(min(100.0, dr_sum * 100.0), 2),
        "rounds": rounds,
        "impacted_count": len(impacted),
        "impacted_nodes": impacted,
    }


def simulate_systemic_contagion(
    shock_symbol: str | None = None,
    shock_pct: float = -10.0,
    market_caps: Mapping[str, float] | None = None,
    returns: pd.DataFrame | None = None,
    damping: float = 0.85,
) -> dict[str, Any]:
    """Run PageRank network centrality and DebtRank systemic contagion simulation."""
    nodes, adj = _build_ownership_graph(extra_returns=returns)
    pagerank = _compute_pagerank(nodes, adj, damping=damping)

    mcap_clean = (
        {str(k).upper().replace(".IS", ""): _pos_float(v) for k, v in market_caps.items()}
        if market_caps
        else {}
    )
    raw_w = {n: (mcap_clean.get(n) or 0.0) for n in nodes}
    tot_mcap = sum(raw_w.values())
    if tot_mcap > 0:
        node_weights = {n: (raw_w[n] / tot_mcap if raw_w[n] > 0 else 0.0) for n in nodes}
        w_tot = sum(node_weights.values())
        if w_tot > 0:
            node_weights = {n: v / w_tot for n, v in node_weights.items()}
        weight_source = "market_cap"
    else:
        node_weights = {n: 1.0 / max(1, len(nodes)) for n in nodes}
        weight_source = "uniform"

    shock_frac = max(0.005, min(0.50, abs(float(shock_pct)) / 100.0))
    max_pr = max(pagerank.values()) if pagerank else 1.0

    node_dr: dict[str, float] = {}
    for n in nodes:
        sim_n = _run_debtrank_shock(nodes, adj, origin=n, shock_frac=0.10, node_weights=node_weights)
        node_dr[n] = sim_n["debtrank_score_pct"]
    max_dr = max(node_dr.values()) if node_dr else 1.0

    node_rows: list[dict[str, Any]] = []
    for n in nodes:
        pr_norm = (pagerank[n] / max_pr * 100.0) if max_pr > 0 else 0.0
        dr_norm = (node_dr[n] / max_dr * 100.0) if max_dr > 0 else 0.0
        in_deg = sum(1 for src in nodes if n in adj.get(src, {}))
        out_deg = len(adj.get(n, {}))
        contagion_risk = max(0.0, min(100.0, 0.55 * pr_norm + 0.45 * dr_norm))
        node_rows.append(
            {
                "symbol": n,
                "is_holding": n in HOLDING_SUBSIDIARY_MATRIX,
                "pagerank": round(pagerank[n], 6),
                "pagerank_score": round(pr_norm, 2),
                "debtrank_10pct_shock": round(node_dr[n], 2),
                "contagion_risk": round(contagion_risk, 1),
                "in_degree": in_deg,
                "out_degree": out_deg,
            }
        )
    node_rows.sort(key=lambda r: r["contagion_risk"], reverse=True)

    origin = (
        str(shock_symbol).upper().replace(".IS", "")
        if shock_symbol
        else (node_rows[0]["symbol"] if node_rows else "KCHOL")
    )
    shock_sim = _run_debtrank_shock(
        nodes,
        adj,
        origin=origin,
        shock_frac=shock_frac,
        node_weights=node_weights,
    )

    edges_out: list[dict[str, Any]] = []
    for src, nbrs in adj.items():
        for dst, w in nbrs.items():
            edges_out.append({"source": src, "target": dst, "weight": round(w, 4)})
    edges_out.sort(key=lambda e: e["weight"], reverse=True)

    top5_risk = [r["contagion_risk"] for r in node_rows[:5]]
    sys_idx = float(np.mean(top5_risk)) if top5_risk else 0.0
    return {
        "methodology": "pagerank_debtrank_holding_contagion",
        "weight_source": weight_source,
        "systemic_risk_index": round(sys_idx, 2),
        "nodes": node_rows,
        "top_systemic_nodes": node_rows[:10],
        "edges": edges_out[:120],
        "shock_simulation": shock_sim,
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges_out),
            "holding_count": sum(1 for r in node_rows if r["is_holding"]),
        },
    }


def enrich_screener_items_with_holding_network(
    items: list[dict[str, Any]],
    returns: pd.DataFrame | None = None,
    price_history: Mapping[str, pd.Series] | None = None,
    net_cash_map: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Enrich screener item dicts in-place with nav_discount_pct, lead_lag_alpha, and contagion_risk."""
    mcap_map: dict[str, float] = {}
    for it in items:
        sym = str(it.get("symbol") or "").upper().replace(".IS", "")
        mc = it.get("market_cap") if it.get("market_cap") is not None else it.get("market_cap_try")
        mc_val = _pos_float(mc)
        if sym and mc_val is not None:
            mcap_map[sym] = mc_val

    nav_res = compute_holding_nav_analysis(
        market_caps=mcap_map,
        net_cash_map=net_cash_map,
        price_history=price_history,
    )
    nav_by_sym = {h["symbol"]: h for h in nav_res.get("holdings") or []}

    ll_res = compute_lead_lag_network(returns) if returns is not None else {"symbol_scores": {}}
    ll_by_sym = ll_res.get("symbol_scores") or {}

    cont_res = simulate_systemic_contagion(market_caps=mcap_map, returns=returns)
    cont_by_sym = {n["symbol"]: n for n in cont_res.get("nodes") or []}

    for it in items:
        sym = str(it.get("symbol") or "").upper().replace(".IS", "")
        h_info = nav_by_sym.get(sym)
        it["is_holding"] = sym in HOLDING_SUBSIDIARY_MATRIX
        it["nav_discount_pct"] = h_info["nav_discount_pct"] if h_info else None
        it["nav_discount_zscore"] = h_info["nav_discount_zscore"] if h_info else None
        ll_info = ll_by_sym.get(sym)
        it["lead_lag_alpha"] = ll_info["lead_lag_alpha"] if ll_info else None
        c_info = cont_by_sym.get(sym)
        it["contagion_risk"] = c_info["contagion_risk"] if c_info else None

    return {
        "nav_summary": nav_res.get("summary"),
        "lead_lag_summary": ll_res.get("summary"),
        "contagion_summary": cont_res.get("summary"),
    }
