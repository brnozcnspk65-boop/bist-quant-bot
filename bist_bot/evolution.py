"""Dual-Layer Autonomous Evolution Engine for BIST Quant (v7.0).

Level 1 — Walk-Forward Self-Evolving 5-Pillar Strategy Genome (Zero Code Risk):
  - Runs Champion vs. Challenger Walk-Forward (65% In-Sample / 35% Out-of-Sample)
    backtest tournaments across 18 liquid multi-sector BIST leaders.
  - Evolves ATR stop, buy threshold, trailing stop AND all 5 scoring pillar weights
    (trend, momentum, volume, structure, relative_strength) within hard safety bounds.
  - Promotes a Challenger ONLY if composite fitness (70% OOS + 30% IS) beats Champion
    by min_improvement AND OOS fitness does not degrade AND drawdown stays bounded.
  - Persists winning genome to UnifiedDB, SettingsStore, and data/strategy_genome.json,
    and automatically syncs from data/strategy_genome.json on app startup.

Level 2 — Improvement Backlog & GitHub Self-Evolution / PR Approval Bridge:
  - Stores user ideas (/fikir) and telemetry observations in UnifiedDB.
  - Triggers GitHub Actions self_evolve.yml remotely via workflow_dispatch.
  - Handles one-tap Telegram Admin PR merge + GitHub Release tag creation or PR rejection.
"""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from bist_bot.backtest.engine import run_backtest
from bist_bot.config import BotConfig, DEFAULT_CONFIG, PROJECT_ROOT, StrategyWeights
from bist_bot.data.base import MarketDataProvider
from bist_bot.db import UnifiedDB
from bist_bot.indicators.technical import compute_indicators
from bist_bot.settings_store import SettingsStore


DEFAULT_BENCHMARK_SYMBOLS = [
    "THYAO", "ASELS", "TUPRS", "GARAN", "BIMAS", "KCHOL",
    "AKBNK", "ISCTR", "YKBNK", "SAHOL", "EREGL", "FROTO",
    "TOASO", "TCELL", "TTKOM", "SISE", "PGSUS", "MGROS",
]

DEFAULT_WEIGHTS: dict[str, float] = {
    "weight_trend": 0.30,
    "weight_momentum": 0.25,
    "weight_volume": 0.20,
    "weight_structure": 0.15,
    "weight_relative_strength": 0.10,
}

WEIGHT_KEYS = tuple(DEFAULT_WEIGHTS.keys())


def _bump_patch_version(ver: str) -> str:
    parts = [p for p in str(ver or "6.3.0").strip().lstrip("v").split(".") if p.isdigit()]
    while len(parts) < 3:
        parts.append("0")
    return f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"


def _parse_ver_tuple(ver: str) -> tuple[int, int, int]:
    parts = [int(p) for p in str(ver or "0.0.0").strip().lstrip("v").split(".") if p.isdigit()]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _normalize_weights(raw: dict[str, Any] | None) -> dict[str, float]:
    """Clamp 5-pillar weights inside safe guardrails and normalize sum to 1.0."""
    src = raw if isinstance(raw, dict) else {}
    clamped: dict[str, float] = {}
    for k, default_v in DEFAULT_WEIGHTS.items():
        try:
            v = float(src.get(k, default_v))
        except Exception:
            v = default_v
        clamped[k] = _clamp(v, 0.05, 0.50)
    total = sum(clamped.values()) or 1.0
    norm = {k: round(v / total, 3) for k, v in clamped.items()}
    diff = round(1.0 - sum(norm.values()), 3)
    norm["weight_trend"] = round(_clamp(norm["weight_trend"] + diff, 0.05, 0.55), 3)
    return norm


def _mutate_weights(base: dict[str, float], deltas: dict[str, float]) -> dict[str, float]:
    merged = {k: float(base.get(k, DEFAULT_WEIGHTS[k])) + float(deltas.get(k, 0.0)) for k in WEIGHT_KEYS}
    return _normalize_weights(merged)


def _compute_fitness(avg_ret: float, avg_sharpe: float, avg_dd: float) -> float:
    """Risk-adjusted composite fitness score rewarding return & Sharpe while penalizing deep drawdowns."""
    return round(avg_ret * 0.55 + avg_sharpe * 14.0 - abs(avg_dd) * 0.45, 2)


class EvolutionEngine:
    """Manages Strategy Genome tournaments (Level 1) and Autonomous Code Backlog / GitHub Bridge (Level 2)."""

    @staticmethod
    def _resolve_genome_json_path(
        db_path_arg: Path | None,
        resolved_db_path: Path,
        genome_json_path: Path | None,
    ) -> Path:
        if genome_json_path is not None:
            return Path(genome_json_path)
        if db_path_arg is None and resolved_db_path.resolve().parent == PROJECT_ROOT.resolve():
            return PROJECT_ROOT / "data" / "strategy_genome.json"
        return resolved_db_path.parent / "strategy_genome.json"

    def __init__(
        self,
        db_path: Path | None = None,
        config: BotConfig | None = None,
        genome_json_path: Path | None = None,
        audit_store: Any | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        self._explicit_db_path = Path(db_path) if db_path else None
        use_pg = db_path is None
        self.db = UnifiedDB(self.db_path, use_env_postgres=use_pg)
        self.audit_store = audit_store
        self.genome_json_path = self._resolve_genome_json_path(db_path, self.db_path, genome_json_path)
        self._init_db()

    def _get_audit_store(self) -> Any | None:
        if self.audit_store is not None:
            return self.audit_store
        try:
            from bist_bot.audit_trail import AuditTrailStore

            self.audit_store = AuditTrailStore(db_path=self._explicit_db_path, config=self.config)
            return self.audit_store
        except Exception:
            return None

    def record_genome_promotion_audit(
        self,
        genome: dict[str, Any],
        reason: str = "",
        actor: str = "evolution_engine",
    ) -> dict[str, Any] | None:
        """Record a model/genome version promotion into the immutable SHA-256 audit chain."""
        audit = self._get_audit_store()
        if audit is None:
            return None
        weights = genome.get("weights") if isinstance(genome.get("weights"), dict) else {}
        ver = str(genome.get("genome_version") or "")
        try:
            return audit.record_event(
                event_type="MODEL_PROMOTED",
                symbol="PORTFOLIO",
                actor=actor,
                weights=weights,
                attribution_summary={
                    "fitness_score": float(genome.get("fitness_score") or 0.0),
                    "oos_fitness": float(genome.get("oos_fitness") or 0.0),
                    "return_pct": float(genome.get("return_pct") or 0.0),
                    "sharpe_ratio": float(genome.get("sharpe_ratio") or 0.0),
                    "max_drawdown_pct": float(genome.get("max_drawdown_pct") or 0.0),
                },
                rationale=reason or f"Strateji genomu {ver} şampiyon olarak terfi ettirildi",
                metadata={
                    "genome_version": ver,
                    "atr_stop_multiplier": genome.get("atr_stop_multiplier"),
                    "buy_threshold": genome.get("buy_threshold"),
                    "trailing_stop_pct": genome.get("trailing_stop_pct"),
                },
            )
        except Exception:
            return None

    def _init_db(self) -> None:
        self.db.execute_script(
            [
                """
                CREATE TABLE IF NOT EXISTS strategy_genomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    genome_version TEXT NOT NULL,
                    atr_stop_multiplier REAL NOT NULL,
                    buy_threshold REAL NOT NULL,
                    trailing_stop_pct REAL NOT NULL,
                    weights_json TEXT DEFAULT '',
                    fitness_score REAL NOT NULL DEFAULT 0,
                    oos_fitness REAL NOT NULL DEFAULT 0,
                    return_pct REAL NOT NULL DEFAULT 0,
                    sharpe_ratio REAL NOT NULL DEFAULT 0,
                    max_drawdown_pct REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'CHAMPION',
                    notes TEXT DEFAULT '',
                    created_at REAL NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS evolution_ideas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL DEFAULT 'default',
                    idea_text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'TELEGRAM',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    pr_number INTEGER,
                    target_version TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """,
            ]
        )
        # Forward-compatible column migrations for existing SQLite / PostgreSQL instances
        for alter_sql in (
            "ALTER TABLE strategy_genomes ADD COLUMN weights_json TEXT DEFAULT ''",
            "ALTER TABLE strategy_genomes ADD COLUMN oos_fitness REAL NOT NULL DEFAULT 0",
        ):
            try:
                self.db.execute(alter_sql)
            except Exception:
                pass

        # Ensure initial baseline champion exists
        existing = self.db.fetchone("SELECT id FROM strategy_genomes WHERE status = 'CHAMPION' ORDER BY id DESC LIMIT 1")
        if existing is None:
            now = time.time()
            self.db.execute(
                """
                INSERT INTO strategy_genomes
                (genome_version, atr_stop_multiplier, buy_threshold, trailing_stop_pct, weights_json,
                 fitness_score, oos_fitness, return_pct, sharpe_ratio, max_drawdown_pct, status, notes, created_at)
                VALUES ('6.3.0', 2.0, 42.0, 4.0, ?, 0.0, 0.0, 0.0, 0.0, 0.0, 'CHAMPION', 'Başlangıç 5-sütun şampiyon genomu', ?)
                """,
                (json.dumps(DEFAULT_WEIGHTS), now),
            )

    # ---------------- Level 1: Walk-Forward Strategy Genome Evolution ----------------

    def _hydrate_genome_row(self, row: dict[str, Any]) -> dict[str, Any]:
        raw_w = row.get("weights_json") or ""
        parsed_w: dict[str, Any] = {}
        if isinstance(raw_w, str) and raw_w.strip():
            try:
                parsed_w = json.loads(raw_w)
            except Exception:
                parsed_w = {}
        elif isinstance(raw_w, dict):
            parsed_w = raw_w
        weights = _normalize_weights(parsed_w)
        dt_str = datetime.fromtimestamp(float(row["created_at"]), tz=ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M")
        return {
            **row,
            "weights": weights,
            "oos_fitness": float(row.get("oos_fitness") or 0.0),
            "created_at_str": dt_str,
        }

    def get_active_champion(self) -> dict[str, Any]:
        row = self.db.fetchone("SELECT * FROM strategy_genomes WHERE status = 'CHAMPION' ORDER BY id DESC LIMIT 1")
        if not row:
            return {
                "genome_version": "6.3.0",
                "atr_stop_multiplier": 2.0,
                "buy_threshold": 42.0,
                "trailing_stop_pct": 4.0,
                "weights": dict(DEFAULT_WEIGHTS),
                "weights_json": json.dumps(DEFAULT_WEIGHTS),
                "fitness_score": 0.0,
                "oos_fitness": 0.0,
                "return_pct": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "status": "CHAMPION",
                "notes": "Varsayılan genom",
            }
        return self._hydrate_genome_row(row)

    def list_genome_history(self, limit: int = 12) -> list[dict[str, Any]]:
        rows = self.db.fetchall("SELECT * FROM strategy_genomes ORDER BY id DESC LIMIT ?", (int(limit),))
        return [self._hydrate_genome_row(r) for r in rows]

    def sync_from_genome_json(self, settings_store: SettingsStore | None = None) -> bool:
        """Auto-load committed data/strategy_genome.json on startup when newer/better than active DB champion."""
        if not self.genome_json_path.exists():
            return False
        try:
            payload = json.loads(self.genome_json_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(payload, dict) or not payload.get("genome_version"):
            return False

        json_ver = str(payload.get("genome_version")).strip().lstrip("v")
        cur = self.get_active_champion()
        cur_ver = str(cur.get("genome_version") or "6.3.0").strip().lstrip("v")

        json_fit = float(payload.get("fitness_score") or 0.0)
        cur_fit = float(cur.get("fitness_score") or 0.0)
        is_newer = _parse_ver_tuple(json_ver) > _parse_ver_tuple(cur_ver)
        is_fresh_seed = (cur_ver == json_ver and cur_fit == 0.0 and json_fit != 0.0)
        if not (is_newer or is_fresh_seed):
            return False

        atr_mult = _clamp(float(payload.get("atr_stop_multiplier", 2.0)), 1.4, 3.0)
        buy_thr = _clamp(float(payload.get("buy_threshold", 42.0)), 30.0, 58.0)
        trail_pct = _clamp(float(payload.get("trailing_stop_pct", 4.0)), 2.5, 6.5)

        raw_w = payload.get("weights")
        if not isinstance(raw_w, dict):
            try:
                raw_w = json.loads(str(payload.get("weights_json") or "{}"))
            except Exception:
                raw_w = {}
        weights = _normalize_weights(raw_w)

        self.db.execute("UPDATE strategy_genomes SET status = 'ARCHIVED' WHERE status = 'CHAMPION'")
        self.db.execute(
            """
            INSERT INTO strategy_genomes
            (genome_version, atr_stop_multiplier, buy_threshold, trailing_stop_pct, weights_json,
             fitness_score, oos_fitness, return_pct, sharpe_ratio, max_drawdown_pct, status, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CHAMPION', ?, ?)
            """,
            (
                json_ver,
                atr_mult,
                buy_thr,
                trail_pct,
                json.dumps(weights),
                json_fit,
                float(payload.get("oos_fitness") or json_fit),
                float(payload.get("return_pct") or 0.0),
                float(payload.get("sharpe_ratio") or 0.0),
                float(payload.get("max_drawdown_pct") or 0.0),
                str(payload.get("notes") or f"Startup sync: data/strategy_genome.json (v{json_ver})"),
                float(payload.get("created_at") or time.time()),
            ),
        )
        if settings_store is not None:
            settings_store.save({"atr_stop_multiplier": atr_mult, **weights})
        return True

    def _prepare_walk_forward_windows(
        self,
        df_map: dict[str, Any],
        bench_df: Any,
    ) -> tuple[dict[str, dict[str, Any]], Any, Any]:
        """Precompute IS (65%) and OOS (35%) indicator slices once per tournament for fast, zero-lookahead scoring."""
        bench_bull: Any = None
        if bench_df is not None and len(bench_df) >= 60:
            try:
                b_ind = compute_indicators(bench_df)
                bench_bull = (b_ind["Close"] >= b_ind["EMA50"]) | (b_ind["EMA50"] >= b_ind["EMA200"])
            except Exception:
                bench_bull = None

        windows: dict[str, dict[str, Any]] = {}
        for sym, df in df_map.items():
            if df is None or len(df) < 80:
                continue
            try:
                if len(df) >= 160:
                    split = int(len(df) * 0.65)
                    oos_len = len(df) - split
                    oos_warmup = min(65, max(25, oos_len // 4))
                    is_df = df.iloc[:split]
                    oos_df = df.iloc[max(0, split - oos_warmup):]
                    is_bench = bench_df.loc[bench_df.index <= is_df.index[-1]] if (bench_df is not None and len(bench_df) >= 60) else None
                    oos_bench = bench_df.loc[bench_df.index >= oos_df.index[0]] if (bench_df is not None and len(bench_df) >= 60) else None
                    windows[sym] = {
                        "walk_forward": True,
                        "is_df": is_df,
                        "oos_df": oos_df,
                        "is_ind": compute_indicators(is_df, benchmark_df=is_bench),
                        "oos_ind": compute_indicators(oos_df, benchmark_df=oos_bench),
                    }
                else:
                    windows[sym] = {
                        "walk_forward": False,
                        "full_df": df,
                        "full_ind": compute_indicators(df, benchmark_df=bench_df),
                    }
            except Exception:
                continue
        return windows, bench_df, bench_bull

    def _evaluate_candidate(
        self,
        df_map: dict[str, Any],
        bench_df: Any,
        atr_mult: float,
        buy_thresh: float,
        weights: dict[str, float] | None = None,
        prepared_windows: dict[str, dict[str, Any]] | None = None,
        bench_bull: Any = None,
    ) -> dict[str, float]:
        is_rets: list[float] = []
        is_sharpes: list[float] = []
        is_dds: list[float] = []
        oos_rets: list[float] = []
        oos_sharpes: list[float] = []
        oos_dds: list[float] = []
        trades_tot = 0

        w = _normalize_weights(weights)
        test_cfg = deepcopy(self.config)
        test_cfg.risk.atr_stop_multiplier = float(atr_mult)
        test_cfg.weights = StrategyWeights(
            trend=w["weight_trend"],
            momentum=w["weight_momentum"],
            volume=w["weight_volume"],
            structure=w["weight_structure"],
            relative_strength=w["weight_relative_strength"],
        )

        if prepared_windows is None:
            prepared_windows, _, bench_bull = self._prepare_walk_forward_windows(df_map, bench_df)

        for sym, pack in prepared_windows.items():
            try:
                if pack.get("walk_forward"):
                    bt_is = run_backtest(
                        symbol=sym,
                        df=pack["is_df"],
                        benchmark_df=bench_df,
                        timeframe="1d",
                        initial_capital=250_000.0,
                        buy_threshold=float(buy_thresh),
                        sell_threshold=-25.0,
                        use_regime_filter=True,
                        config=test_cfg,
                        precomputed_ind=pack["is_ind"],
                        precomputed_bench_bull=bench_bull,
                    )
                    bt_oos = run_backtest(
                        symbol=sym,
                        df=pack["oos_df"],
                        benchmark_df=bench_df,
                        timeframe="1d",
                        initial_capital=250_000.0,
                        buy_threshold=float(buy_thresh),
                        sell_threshold=-25.0,
                        use_regime_filter=True,
                        config=test_cfg,
                        precomputed_ind=pack["oos_ind"],
                        precomputed_bench_bull=bench_bull,
                    )
                    is_rets.append(float(bt_is.total_return_pct))
                    is_sharpes.append(float(bt_is.sharpe_ratio))
                    is_dds.append(float(bt_is.max_drawdown_pct))
                    oos_rets.append(float(bt_oos.total_return_pct))
                    oos_sharpes.append(float(bt_oos.sharpe_ratio))
                    oos_dds.append(float(bt_oos.max_drawdown_pct))
                    trades_tot += int(bt_is.total_trades) + int(bt_oos.total_trades)
                else:
                    bt = run_backtest(
                        symbol=sym,
                        df=pack["full_df"],
                        benchmark_df=bench_df,
                        timeframe="1d",
                        initial_capital=250_000.0,
                        buy_threshold=float(buy_thresh),
                        sell_threshold=-25.0,
                        use_regime_filter=True,
                        config=test_cfg,
                        precomputed_ind=pack["full_ind"],
                        precomputed_bench_bull=bench_bull,
                    )
                    is_rets.append(float(bt.total_return_pct))
                    is_sharpes.append(float(bt.sharpe_ratio))
                    is_dds.append(float(bt.max_drawdown_pct))
                    oos_rets.append(float(bt.total_return_pct))
                    oos_sharpes.append(float(bt.sharpe_ratio))
                    oos_dds.append(float(bt.max_drawdown_pct))
                    trades_tot += int(bt.total_trades)
            except Exception:
                continue

        if not oos_rets:
            return {
                "avg_return_pct": 0.0,
                "avg_sharpe": 0.0,
                "avg_max_dd_pct": 0.0,
                "is_fitness": -999.0,
                "oos_fitness": -999.0,
                "fitness": -999.0,
                "trades": 0,
            }

        is_ret = round(sum(is_rets) / len(is_rets), 2)
        is_sh = round(sum(is_sharpes) / len(is_sharpes), 2)
        is_dd = round(sum(is_dds) / len(is_dds), 2)
        oos_ret = round(sum(oos_rets) / len(oos_rets), 2)
        oos_sh = round(sum(oos_sharpes) / len(oos_sharpes), 2)
        oos_dd = round(sum(oos_dds) / len(oos_dds), 2)

        is_fit = _compute_fitness(is_ret, is_sh, is_dd)
        oos_fit = _compute_fitness(oos_ret, oos_sh, oos_dd)
        # Walk-Forward primary metric: 70% Out-of-Sample + 30% In-Sample to prevent overfitting
        composite_fit = round(0.70 * oos_fit + 0.30 * is_fit, 2)
        avg_ret = round(0.70 * oos_ret + 0.30 * is_ret, 2)
        avg_sh = round(0.70 * oos_sh + 0.30 * is_sh, 2)
        avg_dd = round(min(oos_dd, is_dd * 0.30 + oos_dd * 0.70), 2)

        return {
            "avg_return_pct": avg_ret,
            "avg_sharpe": avg_sh,
            "avg_max_dd_pct": avg_dd,
            "is_fitness": is_fit,
            "oos_fitness": oos_fit,
            "fitness": composite_fit,
            "trades": trades_tot,
        }

    def run_bayesian_optimization(
        self,
        df_map: dict[str, Any] | None = None,
        provider: MarketDataProvider | None = None,
        settings_store: SettingsStore | None = None,
        symbols: list[str] | None = None,
        symbol: str | None = None,
        period: str = "2y",
        n_trials: int = 12,
        n_folds: int = 3,
        mode: str = "rolling",
        purge_bars: int = 5,
        embargo_bars: int = 5,
        backend: str = "auto",
        include_weights: bool = True,
        min_wfe: float = 0.40,
        min_dsr: float = 0.50,
        max_pbo_proxy: float = 0.60,
        min_stability: float = 0.45,
        min_oos_return_pct: float = 0.0,
        min_oos_trades: int = 3,
        min_improvement: float = 0.25,
        apply_winner: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run Bayesian optimization with Purged/Embargo dynamic Walk-Forward overfitting gate."""
        from bist_bot.backtest.bayesian_optimizer import run_dynamic_walk_forward

        bench_df = None
        local_map: dict[str, Any] = {}
        if isinstance(df_map, dict) and df_map:
            local_map = {k: v for k, v in df_map.items() if v is not None and len(v) > 0}
        elif provider is not None:
            target_syms = [symbol] if symbol else (list(symbols) if symbols else DEFAULT_BENCHMARK_SYMBOLS[:4])
            try:
                b_res = provider.get_benchmark(timeframe="1d", period=period)
                bench_df = b_res.df if b_res is not None and not b_res.df.empty else None
            except Exception:
                bench_df = None
            for sym in target_syms:
                try:
                    s_res = provider.get_ohlcv(sym, timeframe="1d", period=period)
                    if s_res is not None and not s_res.df.empty:
                        local_map[sym] = s_res.df
                except Exception:
                    continue
        if not local_map:
            raise ValueError("Bayesyen optimizasyon için geçerli OHLCV verisi bulunamadı.")

        wf = run_dynamic_walk_forward(
            ohlcv_map=local_map,
            benchmark_df=bench_df,
            n_folds=n_folds,
            mode=mode,
            purge_bars=purge_bars,
            embargo_bars=embargo_bars,
            n_trials=n_trials,
            backend=backend,
            include_weights=include_weights,
            min_wfe=min_wfe,
            min_dsr=min_dsr,
            max_pbo_proxy=max_pbo_proxy,
            min_stability=min_stability,
            min_oos_return_pct=min_oos_return_pct,
            min_oos_trades=min_oos_trades,
            seed=seed,
            config=self.config,
        )

        champ = self.get_active_champion()
        champ_fit = float(champ.get("fitness_score") or 0.0)
        rec = dict(wf.recommended_params)
        cand_atr = round(_clamp(float(rec.get("atr_stop_multiplier", champ.get("atr_stop_multiplier", 2.0))), 1.4, 3.0), 2)
        cand_buy = round(_clamp(float(rec.get("buy_threshold", champ.get("buy_threshold", 42.0))), 30.0, 58.0), 1)
        cand_trail = round(_clamp(float(rec.get("trailing_stop_pct", champ.get("trailing_stop_pct", 4.0))), 2.5, 6.5), 2)
        cand_weights = _normalize_weights(
            {k: rec.get(k, champ.get("weights", {}).get(k, DEFAULT_WEIGHTS[k])) for k in WEIGHT_KEYS}
            if include_weights
            else champ.get("weights", DEFAULT_WEIGHTS)
        )

        oos_fit = _compute_fitness(wf.avg_oos_return_pct, wf.avg_oos_sharpe, wf.avg_oos_max_dd_pct)
        is_fit = _compute_fitness(wf.avg_is_return_pct, wf.avg_is_sharpe, wf.avg_oos_max_dd_pct)
        comp_fit = round(0.70 * oos_fit + 0.30 * is_fit, 2)
        gate_passed = bool(wf.gate_report.get("passed", False))
        is_fresh = champ_fit == 0.0
        beats_champ = is_fresh or (comp_fit >= champ_fit + float(min_improvement))

        reasons = list(wf.gate_report.get("reasons_tr", []))
        if not beats_champ:
            reasons.append(
                f"Aday skor ({comp_fit:.2f}) aktif şampiyon eşiğini ({champ_fit + float(min_improvement):.2f}) geçemedi."
            )

        promoted = False
        new_champion: dict[str, Any] | None = None
        if apply_winner and gate_passed and beats_champ:
            new_ver = _bump_patch_version(str(champ.get("genome_version") or "6.3.0"))
            now = time.time()
            note = (
                f"Bayesyen/{wf.backend_used} WF onaylı ({wf.mode}, purge={wf.purge_bars}, "
                f"embargo={wf.embargo_bars}, WFE={wf.wfe_ratio:.2f}, DSR={wf.deflated_sharpe:.2f}, "
                f"PBO={wf.pbo_proxy:.2f}, stab={wf.parameter_stability:.2f})"
            )
            self.db.execute("UPDATE strategy_genomes SET status = 'ARCHIVED' WHERE status = 'CHAMPION'")
            self.db.execute(
                """
                INSERT INTO strategy_genomes
                (genome_version, atr_stop_multiplier, buy_threshold, trailing_stop_pct, weights_json,
                 fitness_score, oos_fitness, return_pct, sharpe_ratio, max_drawdown_pct, status, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CHAMPION', ?, ?)
                """,
                (
                    new_ver,
                    cand_atr,
                    cand_buy,
                    cand_trail,
                    json.dumps(cand_weights),
                    comp_fit,
                    oos_fit,
                    float(wf.avg_oos_return_pct),
                    float(wf.avg_oos_sharpe),
                    float(wf.avg_oos_max_dd_pct),
                    note,
                    now,
                ),
            )
            payload = {
                "genome_version": new_ver,
                "atr_stop_multiplier": cand_atr,
                "buy_threshold": cand_buy,
                "trailing_stop_pct": cand_trail,
                "weights": cand_weights,
                "weights_json": json.dumps(cand_weights),
                "fitness_score": comp_fit,
                "oos_fitness": oos_fit,
                "return_pct": float(wf.avg_oos_return_pct),
                "sharpe_ratio": float(wf.avg_oos_sharpe),
                "max_drawdown_pct": float(wf.avg_oos_max_dd_pct),
                "notes": note,
            }
            try:
                self.genome_json_path.parent.mkdir(parents=True, exist_ok=True)
                self.genome_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
            if settings_store is not None:
                try:
                    if hasattr(settings_store, "update"):
                        settings_store.update({"atr_stop_multiplier": cand_atr, **cand_weights})
                except Exception:
                    pass
            new_champion = self.get_active_champion()
            promoted = True
            reasons.append(f"Yeni şampiyon genom {new_ver} aktif edildi.")

        status = "PROMOTED" if promoted else ("REJECTED" if apply_winner else "DRY_RUN")
        return {
            "status": status,
            "promoted": promoted,
            "gate_passed": gate_passed,
            "beats_champion": beats_champ,
            "promotion_reasons": reasons,
            "backend_used": wf.backend_used,
            "previous_champion": champ,
            "new_champion": new_champion,
            "candidate_params": {
                "atr_stop_multiplier": cand_atr,
                "buy_threshold": cand_buy,
                "trailing_stop_pct": cand_trail,
                "weights": cand_weights,
            },
            "candidate_metrics": {
                "composite_fitness": comp_fit,
                "is_fitness": is_fit,
                "oos_fitness": oos_fit,
                "wfe_ratio": wf.wfe_ratio,
                "deflated_sharpe": wf.deflated_sharpe,
                "pbo_proxy": wf.pbo_proxy,
                "parameter_stability": wf.parameter_stability,
                "avg_oos_return_pct": wf.avg_oos_return_pct,
                "avg_oos_sharpe": wf.avg_oos_sharpe,
                "avg_oos_max_dd_pct": wf.avg_oos_max_dd_pct,
                "total_oos_trades": wf.total_oos_trades,
            },
            "walk_forward": wf.to_dict(),
            "symbols_used": list(local_map.keys()),
            "mode": wf.mode,
            "purge_bars": wf.purge_bars,
            "embargo_bars": wf.embargo_bars,
            "n_trials": int(n_trials),
            "n_folds": wf.folds_count,
        }

    def _drift_state_json_path(self) -> Path:
        return self.genome_json_path.parent / "ml_drift_state.json"

    def get_ml_drift_status(self) -> dict[str, Any]:
        """Return active DriftAwareMetaState hydrated from DB/JSON if available."""
        from bist_bot.ml.drift_monitor import DriftAwareMetaState, get_active_drift_meta_state, set_active_drift_meta_state

        json_path = self._drift_state_json_path()
        state = DriftAwareMetaState.load_db(self.db) or DriftAwareMetaState.load_json(json_path)
        if state is None:
            state = get_active_drift_meta_state()
        else:
            set_active_drift_meta_state(state)
        return state.to_dict()

    def check_ml_drift_and_recalibrate(
        self,
        df_map: dict[str, Any] | None = None,
        provider: MarketDataProvider | None = None,
        signal_tracker: Any | None = None,
        symbols: list[str] | None = None,
        period: str = "2y",
        n_folds: int = 3,
        auto_recalibrate: bool = True,
        force_recalibrate: bool = False,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Audit ML feature & realized-return concept drift and trigger walk-forward recalibration."""
        import pandas as pd

        from bist_bot.ml.drift_monitor import (
            DriftAwareMetaState,
            WalkForwardMetaTuner,
            evaluate_concept_drift,
            get_active_drift_meta_state,
            set_active_drift_meta_state,
        )
        from bist_bot.ml.meta_labeler import FEATURE_COLS, _build_feature_frame, clear_ml_cache

        json_path = self._drift_state_json_path()
        current_state = DriftAwareMetaState.load_db(self.db) or DriftAwareMetaState.load_json(json_path) or get_active_drift_meta_state()

        working_map: dict[str, Any] = {}
        if df_map:
            working_map = {k: v for k, v in df_map.items() if v is not None and len(v) >= 80}
        elif provider is not None:
            syms = symbols or DEFAULT_BENCHMARK_SYMBOLS[:4]
            try:
                raw_map = provider.get_many_ohlcv(syms, timeframe="1d", period=period)
                working_map = {k: v.df for k, v in raw_map.items() if v is not None and v.df is not None and len(v.df) >= 80}
            except Exception:
                working_map = {}

        ref_frames: list[Any] = []
        cur_frames: list[Any] = []
        best_df = None
        best_len = 0
        for _sym, df in working_map.items():
            if len(df) > best_len:
                best_len = len(df)
                best_df = df
            try:
                ind = compute_indicators(df)
                feat = _build_feature_frame(ind)
                cols = [c for c in FEATURE_COLS if c in feat.columns]
                if len(feat) >= 80 and cols:
                    split = int(len(feat) * 0.65)
                    ref_frames.append(feat[cols].iloc[:split])
                    cur_frames.append(feat[cols].iloc[split:])
            except Exception:
                continue

        ref_df = pd.concat(ref_frames, ignore_index=True) if ref_frames else pd.DataFrame()
        cur_df = pd.concat(cur_frames, ignore_index=True) if cur_frames else pd.DataFrame()

        ref_returns: list[float] = []
        cur_returns: list[float] = []
        if signal_tracker is not None and hasattr(signal_tracker, "db"):
            try:
                rows = signal_tracker.db.fetchall(
                    "SELECT current_return_pct FROM signal_journal ORDER BY created_at ASC"
                )
                rets = [float(r["current_return_pct"]) for r in rows if r.get("current_return_pct") is not None]
                if len(rets) >= 30:
                    s_idx = int(len(rets) * 0.65)
                    ref_returns = rets[:s_idx]
                    cur_returns = rets[s_idx:]
            except Exception:
                ref_returns, cur_returns = [], []

        if not cur_returns and best_df is not None and len(best_df) >= 80:
            r_pct = best_df["Close"].pct_change().dropna() * 100.0
            s_idx = int(len(r_pct) * 0.65)
            ref_returns = r_pct.iloc[:s_idx].tolist()
            cur_returns = r_pct.iloc[s_idx:].tolist()

        report = evaluate_concept_drift(
            ref_features=ref_df,
            cur_features=cur_df,
            ref_returns=ref_returns if len(ref_returns) >= 15 else None,
            cur_returns=cur_returns if len(cur_returns) >= 15 else None,
        )

        recalibrated = False
        triggered_reason = "NO_DRIFT"
        tuner_details: dict[str, Any] = {}
        should_tune = bool(force_recalibrate or (auto_recalibrate and report.status == "DRIFT_DETECTED"))

        if should_tune and best_df is not None and len(best_df) >= 150:
            triggered_reason = "FORCED" if force_recalibrate else f"CONCEPT_DRIFT:{report.status}"
            tuner = WalkForwardMetaTuner(n_folds=n_folds)
            updated_state, tuner_details = tuner.recalibrate_from_ohlcv(
                best_df,
                current_state=current_state,
                drift_report=report,
                persist_json_path=(json_path if persist else None),
                db=(self.db if persist else None),
                force=force_recalibrate,
            )
            set_active_drift_meta_state(updated_state)
            clear_ml_cache()
            current_state = updated_state
            recalibrated = bool(tuner_details.get("updated", True))
        else:
            current_state.drift_status = report.status
            current_state.composite_drift_score = report.composite_drift_score
            current_state.notes_tr = report.recommendation_tr
            set_active_drift_meta_state(current_state)
            if persist:
                current_state.save_db(self.db)
                current_state.save_json(json_path)

        return {
            "status": report.status,
            "drift_report": report.to_dict(),
            "recalibrated": recalibrated,
            "triggered_reason": triggered_reason,
            "tuning": tuner_details,
            "active_state": current_state.to_dict(),
        }

    def run_strategy_tournament(
        self,
        provider: MarketDataProvider,
        settings_store: SettingsStore | None = None,
        symbols: list[str] | None = None,
        period: str = "2y",
        apply_winner: bool = True,
        min_improvement: float = 1.5,
    ) -> dict[str, Any]:
        """Run Level-1 Champion vs. Challenger Walk-Forward 5-pillar tournament across liquid BIST leaders."""
        champ = self.get_active_champion()
        syms = symbols or DEFAULT_BENCHMARK_SYMBOLS
        bench_df = provider.get_benchmark(timeframe="1d", period=period).df
        raw_map = provider.get_many_ohlcv(syms, timeframe="1d", period=period)
        df_map = {k: v.df for k, v in raw_map.items() if v is not None and not v.df.empty}

        prepared_windows, _, bench_bull = self._prepare_walk_forward_windows(df_map, bench_df)

        c_atr = float(champ["atr_stop_multiplier"])
        c_buy = float(champ["buy_threshold"])
        c_trail = float(champ["trailing_stop_pct"])
        c_weights = _normalize_weights(champ.get("weights"))

        # Deterministic, bounded Challenger mutations exploring risk + threshold + 5-pillar weights
        candidates: list[tuple[str, float, float, float, dict[str, float]]] = [
            ("CHAMPION", c_atr, c_buy, c_trail, c_weights),
            (
                "TIGHT_STOP",
                _clamp(round(c_atr - 0.3, 2), 1.4, 3.0),
                c_buy,
                _clamp(round(c_trail - 0.5, 1), 2.5, 6.5),
                _mutate_weights(c_weights, {"weight_structure": 0.04, "weight_trend": -0.02, "weight_momentum": -0.02}),
            ),
            (
                "WIDE_TREND",
                _clamp(round(c_atr + 0.3, 2), 1.4, 3.0),
                _clamp(c_buy - 4.0, 30.0, 58.0),
                _clamp(round(c_trail + 0.5, 1), 2.5, 6.5),
                _mutate_weights(c_weights, {"weight_trend": 0.06, "weight_relative_strength": 0.03, "weight_momentum": -0.05, "weight_structure": -0.04}),
            ),
            (
                "SELECTIVE_ALPHA",
                c_atr,
                _clamp(c_buy + 5.0, 30.0, 58.0),
                c_trail,
                _mutate_weights(c_weights, {"weight_trend": 0.04, "weight_volume": 0.04, "weight_momentum": -0.04, "weight_structure": -0.04}),
            ),
            (
                "MOMENTUM_FLOW",
                _clamp(round(c_atr - 0.2, 2), 1.4, 3.0),
                _clamp(c_buy - 3.0, 30.0, 58.0),
                _clamp(round(c_trail - 0.5, 1), 2.5, 6.5),
                _mutate_weights(c_weights, {"weight_momentum": 0.06, "weight_volume": 0.04, "weight_trend": -0.05, "weight_structure": -0.05}),
            ),
            (
                "DEFENSIVE_STRUCT",
                _clamp(round(c_atr + 0.2, 2), 1.4, 3.0),
                _clamp(c_buy + 3.0, 30.0, 58.0),
                _clamp(round(c_trail + 0.4, 1), 2.5, 6.5),
                _mutate_weights(c_weights, {"weight_structure": 0.06, "weight_relative_strength": 0.04, "weight_momentum": -0.06, "weight_volume": -0.04}),
            ),
        ]

        # Deduplicate parameter + weight tuples
        seen_params: set[tuple[Any, ...]] = set()
        results: list[dict[str, Any]] = []
        for label, atr_m, buy_t, tr_p, w_dict in candidates:
            key = (atr_m, buy_t, tr_p, tuple(w_dict[k] for k in WEIGHT_KEYS))
            if key in seen_params and label != "CHAMPION":
                continue
            seen_params.add(key)
            metrics = self._evaluate_candidate(
                df_map,
                bench_df,
                atr_m,
                buy_t,
                weights=w_dict,
                prepared_windows=prepared_windows,
                bench_bull=bench_bull,
            )
            results.append(
                {
                    "label": label,
                    "atr_stop_multiplier": atr_m,
                    "buy_threshold": buy_t,
                    "trailing_stop_pct": tr_p,
                    "weights": w_dict,
                    **metrics,
                }
            )

        champ_res = next(r for r in results if r["label"] == "CHAMPION")
        challengers = [r for r in results if r["label"] != "CHAMPION"]
        best_chal = max(challengers, key=lambda r: r["fitness"]) if challengers else champ_res

        # Strict Walk-Forward Promotion Gate: higher composite fitness, non-degrading OOS fitness, better return, bounded DD
        promoted = bool(
            challengers
            and best_chal["fitness"] >= champ_res["fitness"] + float(min_improvement)
            and best_chal["oos_fitness"] >= champ_res["oos_fitness"]
            and best_chal["avg_return_pct"] > champ_res["avg_return_pct"]
            and best_chal["avg_max_dd_pct"] >= champ_res["avg_max_dd_pct"] - 2.5
        )

        now = time.time()
        new_version = champ["genome_version"]

        if promoted and apply_winner:
            new_version = _bump_patch_version(champ["genome_version"])
            self.db.execute("UPDATE strategy_genomes SET status = 'ARCHIVED' WHERE status = 'CHAMPION'")
            win_w = _normalize_weights(best_chal.get("weights"))
            note = (
                f"🧬 {best_chal['label']} Walk-Forward kazandı: Fitness {champ_res['fitness']:.1f} → {best_chal['fitness']:.1f} "
                f"(OOS {champ_res['oos_fitness']:.1f} → {best_chal['oos_fitness']:.1f}, "
                f"Getiri {champ_res['avg_return_pct']:+.1f}% → {best_chal['avg_return_pct']:+.1f}%, Sharpe {best_chal['avg_sharpe']:.2f})"
            )
            self.db.execute(
                """
                INSERT INTO strategy_genomes
                (genome_version, atr_stop_multiplier, buy_threshold, trailing_stop_pct, weights_json,
                 fitness_score, oos_fitness, return_pct, sharpe_ratio, max_drawdown_pct, status, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CHAMPION', ?, ?)
                """,
                (
                    new_version,
                    best_chal["atr_stop_multiplier"],
                    best_chal["buy_threshold"],
                    best_chal["trailing_stop_pct"],
                    json.dumps(win_w),
                    best_chal["fitness"],
                    best_chal["oos_fitness"],
                    best_chal["avg_return_pct"],
                    best_chal["avg_sharpe"],
                    best_chal["avg_max_dd_pct"],
                    note,
                    now,
                ),
            )
            if settings_store is not None:
                settings_store.save({"atr_stop_multiplier": best_chal["atr_stop_multiplier"], **win_w})
            self._export_genome_json(self.get_active_champion())
        else:
            # Refresh Champion metrics in place
            self.db.execute(
                """
                UPDATE strategy_genomes
                SET fitness_score = ?, oos_fitness = ?, return_pct = ?, sharpe_ratio = ?, max_drawdown_pct = ?
                WHERE id = ?
                """,
                (
                    champ_res["fitness"],
                    champ_res["oos_fitness"],
                    champ_res["avg_return_pct"],
                    champ_res["avg_sharpe"],
                    champ_res["avg_max_dd_pct"],
                    champ["id"],
                ),
            )

        summary_tr = (
            f"🚀 Yeni Walk-Forward Strateji Nesli Terfi Etti: v{new_version} ({best_chal['label']})! "
            f"Fitness {champ_res['fitness']:.1f} → {best_chal['fitness']:.1f} "
            f"(OOS {champ_res['oos_fitness']:.1f} → {best_chal['oos_fitness']:.1f}), "
            f"Ort. Getiri {champ_res['avg_return_pct']:+.1f}% → {best_chal['avg_return_pct']:+.1f}%."
            if promoted
            else f"🛡️ Mevcut Şampiyon (v{new_version}) korundu — hiçbir aday Walk-Forward +{min_improvement:.1f} fitness & OOS kapısını geçemedi "
            f"(Şampiyon Fitness {champ_res['fitness']:.1f} / OOS {champ_res['oos_fitness']:.1f}, En İyi Aday {best_chal['fitness']:.1f})."
        )

        return {
            "promoted": promoted,
            "genome_version": new_version,
            "walk_forward": True,
            "symbols_tested": list(df_map.keys()),
            "champion_metrics": champ_res,
            "best_challenger": best_chal,
            "candidates": results,
            "active_champion": self.get_active_champion(),
            "summary_tr": summary_tr,
        }

    def _export_genome_json(self, champ: dict[str, Any]) -> None:
        try:
            self.genome_json_path.parent.mkdir(parents=True, exist_ok=True)
            self.genome_json_path.write_text(json.dumps(champ, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ---------------- Level 2: Ideas Backlog & GitHub Self-Evolve Bridge ----------------

    def add_idea(self, idea_text: str, chat_id: str = "default", source: str = "TELEGRAM") -> dict[str, Any]:
        clean = str(idea_text or "").strip()
        if len(clean) < 4:
            raise ValueError("Geliştirme fikri en az 4 karakter olmalıdır.")
        now = time.time()
        self.db.execute(
            """
            INSERT INTO evolution_ideas (chat_id, idea_text, source, status, created_at, updated_at)
            VALUES (?, ?, ?, 'PENDING', ?, ?)
            """,
            (str(chat_id or "default"), clean[:400], str(source or "TELEGRAM").upper(), now, now),
        )
        row = self.db.fetchone("SELECT * FROM evolution_ideas ORDER BY id DESC LIMIT 1")
        return row or {"idea_text": clean, "status": "PENDING"}

    def list_ideas(self, status: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        if status:
            rows = self.db.fetchall(
                "SELECT * FROM evolution_ideas WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status.upper(), int(limit)),
            )
        else:
            rows = self.db.fetchall("SELECT * FROM evolution_ideas ORDER BY id DESC LIMIT ?", (int(limit),))
        out = []
        for r in rows:
            dt_str = datetime.fromtimestamp(float(r["created_at"]), tz=ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M")
            out.append({**r, "created_at_str": dt_str})
        return out

    def update_idea_status(
        self,
        idea_id: int,
        status: str,
        pr_number: int | None = None,
        target_version: str = "",
    ) -> bool:
        now = time.time()
        self.db.execute(
            "UPDATE evolution_ideas SET status = ?, pr_number = COALESCE(?, pr_number), target_version = COALESCE(NULLIF(?, ''), target_version), updated_at = ? WHERE id = ?",
            (status.upper(), pr_number, target_version, now, int(idea_id)),
        )
        return True

    def get_github_config(self) -> dict[str, Any]:
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        return {
            "configured": bool(token and repo and "/" in repo),
            "repo": repo,
            "has_token": bool(token),
        }

    def trigger_github_self_evolve(self, idea_text: str = "", auto_merge: bool = True) -> dict[str, Any]:
        """Trigger .github/workflows/self_evolve.yml remotely via GitHub Actions workflow_dispatch API."""
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        if not token or not repo or "/" not in repo:
            return {
                "triggered": False,
                "reason": "missing_github_config",
                "message_tr": (
                    "Otomatik kod geliştirme hattını tek tıkla tetiklemek için Render ortam değişkenlerine "
                    "GITHUB_PAT (repo + workflow izinli) ve GITHUB_REPO (ör. kullanici/bist_signal_bot) eklemen yeterlidir."
                ),
            }
        url = f"https://api.github.com/repos/{repo}/actions/workflows/self_evolve.yml/dispatches"
        payload = {
            "ref": os.getenv("GITHUB_DEFAULT_BRANCH", "main"),
            "inputs": {
                "idea": str(idea_text or "").strip()[:300],
                "auto_merge": "true" if auto_merge else "false",
            },
        }
        r = httpx.post(
            url,
            json=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=15.0,
        )
        if r.status_code in (200, 201, 204):
            mode_note = (
                "5 kalite kapısını (Backtest Regresyon Koruması dahil) ve bağımsız AI Reviewer denetimini geçerse onay beklemeden otomatik yayınlayıp Telegram'dan raporlayacak."
                if auto_merge
                else "Kod yazıp tüm kalite kapılarını geçtikten sonra PR açıp Telegram'a Onay/Reddet butonu gönderecek."
            )
            return {
                "triggered": True,
                "repo": repo,
                "auto_merge": auto_merge,
                "message_tr": f"👑 v7.0 Tam Otonom 3 Aşamalı AI Mimar başlatıldı! {mode_note}",
            }
        return {
            "triggered": False,
            "status_code": r.status_code,
            "message_tr": f"GitHub Actions tetiklenemedi (HTTP {r.status_code}): {r.text[:160]}",
        }

    def merge_pr_and_release(self, pr_number: int, version_tag: str = "") -> dict[str, Any]:
        """Admin-approved one-tap PR merge + GitHub Release tag creation (triggers Render auto-deploy)."""
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        if not token or not repo or "/" not in repo:
            return {
                "merged": False,
                "message_tr": "GITHUB_PAT veya GITHUB_REPO tanımlı değil; PR'ı GitHub üzerinden tek tıkla merge edebilirsin.",
            }
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        merge_url = f"https://api.github.com/repos/{repo}/pulls/{int(pr_number)}/merge"
        r = httpx.put(
            merge_url,
            json={"merge_method": "squash", "commit_title": f"🚀 Auto-Release {version_tag or f'PR #{pr_number}'}"},
            headers=headers,
            timeout=20.0,
        )
        if r.status_code not in (200, 201):
            return {
                "merged": False,
                "status_code": r.status_code,
                "message_tr": f"❌ PR #{pr_number} merge edilemedi (HTTP {r.status_code}): {r.text[:160]}",
            }

        release_ok = False
        clean_tag = str(version_tag or "").strip()
        if clean_tag:
            tag = clean_tag if clean_tag.startswith("v") else f"v{clean_tag}"
            try:
                rel = httpx.post(
                    f"https://api.github.com/repos/{repo}/releases",
                    json={
                        "tag_name": tag,
                        "name": f"BIST Quant {tag} (Otonom Sürüm)",
                        "body": f"Telegram yönetici onayıyla PR #{pr_number} üzerinden otomatik yayınlandı.",
                        "draft": False,
                        "prerelease": False,
                    },
                    headers=headers,
                    timeout=15.0,
                )
                release_ok = rel.status_code in (200, 201)
            except Exception:
                release_ok = False

        # Mark related ideas as MERGED
        try:
            self.db.execute(
                "UPDATE evolution_ideas SET status = 'MERGED', updated_at = ? WHERE pr_number = ?",
                (time.time(), int(pr_number)),
            )
        except Exception:
            pass

        audit = self._get_audit_store()
        if audit is not None:
            try:
                audit.record_event(
                    event_type="MODEL_PROMOTED",
                    symbol="PORTFOLIO",
                    actor="evolution_engine",
                    weights=self.get_active_champion().get("weights") or {},
                    attribution_summary={"pr_number": int(pr_number), "release_created": release_ok},
                    rationale=f"Otonom sürüm PR #{pr_number} birleştirildi ({clean_tag or 'tag yok'})",
                    metadata={"pr_number": int(pr_number), "version_tag": clean_tag, "release_created": release_ok},
                )
            except Exception:
                pass

        return {
            "merged": True,
            "pr_number": int(pr_number),
            "release_created": release_ok,
            "version_tag": clean_tag,
            "message_tr": (
                f"✅ PR #{pr_number} başarıyla main dalına birleştirildi"
                f"{f' ve {clean_tag} sürümü etiketlendi' if release_ok else ''}! "
                "Render otomatik olarak yeni sürümü canlıya alıyor (~2 dk içinde aktif olacak)."
            ),
        }

    def close_pr(self, pr_number: int) -> dict[str, Any]:
        """Admin rejection: cleanly closes the proposed auto-evolution PR without touching main."""
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        if not token or not repo or "/" not in repo:
            return {"closed": False, "message_tr": "GITHUB_PAT veya GITHUB_REPO tanımlı değil."}
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        r = httpx.patch(
            f"https://api.github.com/repos/{repo}/pulls/{int(pr_number)}",
            json={"state": "closed"},
            headers=headers,
            timeout=15.0,
        )
        ok = r.status_code in (200, 201)
        if ok:
            try:
                self.db.execute(
                    "UPDATE evolution_ideas SET status = 'REJECTED', updated_at = ? WHERE pr_number = ?",
                    (time.time(), int(pr_number)),
                )
            except Exception:
                pass
        return {
            "closed": ok,
            "pr_number": int(pr_number),
            "message_tr": f"🗑️ PR #{pr_number} reddedildi ve kapatıldı. Canlı sürüm korundu." if ok else f"PR kapatılamadı (HTTP {r.status_code}).",
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "active_champion": self.get_active_champion(),
            "genome_history": self.list_genome_history(limit=8),
            "pending_ideas": self.list_ideas(status="PENDING", limit=15),
            "all_ideas": self.list_ideas(limit=15),
            "github_bridge": self.get_github_config(),
        }
