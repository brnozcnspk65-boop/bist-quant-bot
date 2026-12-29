"""Configuration settings and BIST market constants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader without extra dependencies."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


PROJECT_ROOT = Path(__file__).resolve().parent.parent
_load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class RiskConfig:
    initial_capital_try: float = float(os.getenv("INITIAL_CAPITAL_TRY", "250000"))
    risk_per_trade_pct: float = float(os.getenv("RISK_PER_TRADE_PCT", "1.5"))
    max_position_pct: float = float(os.getenv("MAX_POSITION_PCT", "15.0"))
    max_open_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "8"))
    max_sector_pct: float = float(os.getenv("MAX_SECTOR_PCT", "30.0"))
    atr_stop_multiplier: float = 2.0
    tp1_r_multiple: float = 2.0
    tp2_r_multiple: float = 3.5
    min_stop_pct: float = 2.5
    max_stop_pct: float = 9.0  # Respect BIST ±10% daily circuit limit
    commission_rate: float = float(os.getenv("COMMISSION_RATE", "0.001"))
    slippage_rate: float = float(os.getenv("SLIPPAGE_RATE", "0.0005"))


@dataclass
class StrategyWeights:
    trend: float = 0.30
    momentum: float = 0.25
    volume: float = 0.20
    structure: float = 0.15
    relative_strength: float = 0.10


@dataclass
class PortfolioOptimizationConfig:
    default_method: str = os.getenv("OPT_DEFAULT_METHOD", "hrp")
    cov_method: str = os.getenv("OPT_COV_METHOD", "ledoit_wolf_ewma")
    ewma_span: int = int(os.getenv("OPT_EWMA_SPAN", "60"))
    ewma_blend: float = float(os.getenv("OPT_EWMA_BLEND", "0.5"))
    min_weight: float = float(os.getenv("OPT_MIN_WEIGHT", "0.0"))
    max_weight: float = float(os.getenv("OPT_MAX_WEIGHT", "0.25"))
    max_sector_weight: float = float(os.getenv("OPT_MAX_SECTOR_WEIGHT", "0.35"))
    turnover_limit: float = float(os.getenv("OPT_TURNOVER_LIMIT", "0.35"))
    cvar_alpha: float = float(os.getenv("OPT_CVAR_ALPHA", "0.95"))
    bl_risk_aversion: float = float(os.getenv("OPT_BL_RISK_AVERSION", "2.5"))
    bl_tau: float = float(os.getenv("OPT_BL_TAU", "0.05"))
    rebalance_freq_days: int = int(os.getenv("OPT_REBALANCE_FREQ_DAYS", "20"))
    min_history_days: int = int(os.getenv("OPT_MIN_HISTORY_DAYS", "30"))
    risk_free_rate_pct: float = float(os.getenv("OPT_RISK_FREE_RATE_PCT", "42.0"))


@dataclass
class BotConfig:
    data_provider: str = os.getenv("DATA_PROVIDER", "yahoo")
    benchmark_symbol: str = "XU100.IS"
    currency: str = "TRY"
    timezone: str = "Europe/Istanbul"
    bist_open_hour: int = 10
    bist_close_hour: int = 18
    daily_limit_pct: float = 10.0  # BIST tavan/taban bandı %10

    cache_ttl_daily_min: int = int(os.getenv("CACHE_TTL_DAILY_MIN", "60"))
    cache_ttl_intraday_min: int = int(os.getenv("CACHE_TTL_INTRADAY_MIN", "15"))

    db_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("DB_PATH", "bist_bot.db")
    )
    cache_db_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data_cache.db"
    )

    telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")
    alert_cooldown_hours: int = 12

    risk: RiskConfig = field(default_factory=RiskConfig)
    weights: StrategyWeights = field(default_factory=StrategyWeights)
    optimization: PortfolioOptimizationConfig = field(
        default_factory=PortfolioOptimizationConfig
    )


DEFAULT_CONFIG = BotConfig()
