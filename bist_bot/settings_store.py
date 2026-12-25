"""Unified SQLite / PostgreSQL persisted runtime settings store for strategy weights, risk limits, and BIST guards."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bist_bot.config import BotConfig, DEFAULT_CONFIG, RiskConfig, StrategyWeights
from bist_bot.db import UnifiedDB


@dataclass
class RuntimeSettings:
    # Risk parameters
    risk_per_trade_pct: float = 1.5
    max_position_pct: float = 15.0
    max_open_positions: int = 8
    max_sector_pct: float = 30.0
    atr_stop_multiplier: float = 2.0
    tp1_r_multiple: float = 2.0
    tp2_r_multiple: float = 3.5
    min_stop_pct: float = 2.5
    max_stop_pct: float = 9.0
    commission_rate: float = 0.001
    slippage_rate: float = 0.0005

    # Strategy pillar weights (auto-normalized to sum=1.0 during scoring)
    weight_trend: float = 0.30
    weight_momentum: float = 0.25
    weight_volume: float = 0.20
    weight_structure: float = 0.15
    weight_relative_strength: float = 0.10

    # v2.0 advanced guards
    enable_ichimoku_bonus: bool = True
    enable_divergence_bonus: bool = True
    enable_vbts_guard: bool = True
    enable_fundamental_filter: bool = False
    min_daily_turnover_try: float = 20_000_000.0
    max_pe_ratio: float = 45.0
    broker_mode: str = "paper"

    def to_risk_config(self, base: RiskConfig | None = None) -> RiskConfig:
        b = base or RiskConfig()
        return RiskConfig(
            initial_capital_try=b.initial_capital_try,
            risk_per_trade_pct=self.risk_per_trade_pct,
            max_position_pct=self.max_position_pct,
            max_open_positions=self.max_open_positions,
            max_sector_pct=self.max_sector_pct,
            atr_stop_multiplier=self.atr_stop_multiplier,
            tp1_r_multiple=self.tp1_r_multiple,
            tp2_r_multiple=self.tp2_r_multiple,
            min_stop_pct=self.min_stop_pct,
            max_stop_pct=self.max_stop_pct,
            commission_rate=self.commission_rate,
            slippage_rate=self.slippage_rate,
        )

    def to_strategy_weights(self) -> StrategyWeights:
        total = (
            self.weight_trend
            + self.weight_momentum
            + self.weight_volume
            + self.weight_structure
            + self.weight_relative_strength
        )
        if total <= 0:
            return StrategyWeights()
        return StrategyWeights(
            trend=self.weight_trend / total,
            momentum=self.weight_momentum / total,
            volume=self.weight_volume / total,
            structure=self.weight_structure / total,
            relative_strength=self.weight_relative_strength / total,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SettingsStore:
    """Persists and loads RuntimeSettings in UnifiedDB (PostgreSQL or SQLite) as one source of truth."""

    def __init__(self, db_path: Path | None = None, config: BotConfig | None = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        use_pg = db_path is None
        self.db = UnifiedDB(self.db_path, use_env_postgres=use_pg)
        self._initialized = False
        self._last_settings: RuntimeSettings | None = None
        self._init_db()

    def _init_db(self) -> None:
        try:
            self.db.execute_script(
                [
                    """
                    CREATE TABLE IF NOT EXISTS runtime_settings (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        payload TEXT NOT NULL
                    )
                    """
                ]
            )
            self._initialized = True
        except Exception:
            self._initialized = False

    def load(self) -> RuntimeSettings:
        try:
            if not self._initialized:
                self._init_db()
            row = self.db.fetchone("SELECT payload FROM runtime_settings WHERE id = 1")
            if not row:
                default = RuntimeSettings()
                self._last_settings = default
                return default
            raw = json.loads(row["payload"])
            valid_fields = set(RuntimeSettings.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            settings = RuntimeSettings(**filtered)
            self._last_settings = settings
            return settings
        except Exception:
            return self._last_settings if self._last_settings is not None else RuntimeSettings()

    def save(self, updates: dict[str, Any]) -> RuntimeSettings:
        if not self._initialized:
            self._init_db()
        current = self.load().to_dict()
        valid_fields = set(RuntimeSettings.__dataclass_fields__.keys())
        for k, v in updates.items():
            if k in valid_fields and v is not None:
                current[k] = v
        settings = RuntimeSettings(**current)
        payload = json.dumps(settings.to_dict())
        exists = self.db.fetchone("SELECT id FROM runtime_settings WHERE id = 1")
        if exists:
            self.db.execute("UPDATE runtime_settings SET payload = ? WHERE id = 1", (payload,))
        else:
            self.db.execute("INSERT INTO runtime_settings (id, payload) VALUES (1, ?)", (payload,))
        self._last_settings = settings
        return settings

    def reset(self) -> RuntimeSettings:
        if not self._initialized:
            self._init_db()
        default = RuntimeSettings()
        self.db.execute("DELETE FROM runtime_settings WHERE id = 1")
        self._last_settings = default
        return default
