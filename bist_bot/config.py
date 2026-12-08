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


DEFAULT_CONFIG = BotConfig()
