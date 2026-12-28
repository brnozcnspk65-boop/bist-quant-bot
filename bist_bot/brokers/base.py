"""Pluggable BIST Broker Execution Interface (Paper / Algolab / Matriks / IdealData).

Separates signal & risk logic from order routing. Default implementation routes
to the local SQLite PaperPortfolio.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from bist_bot.paper.portfolio import PaperPortfolio


class OrderState(str, Enum):
    """Institutional OMS order lifecycle states."""

    NEW = "NEW"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


@dataclass
class BrokerPosition:
    """Normalized equity position snapshot reported by a broker adapter."""

    symbol: str
    shares: int
    avg_price: float = 0.0
    market_price: float = 0.0
    broker: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReconciliationReport:
    """Position and cash reconciliation report between local OMS/portfolio and broker."""

    broker: str
    checked_at: str
    in_sync: bool
    local_cash: float
    broker_cash: float
    cash_diff: float
    matched_symbols: list[str] = field(default_factory=list)
    position_diffs: list[dict[str, Any]] = field(default_factory=list)
    missing_at_broker: list[str] = field(default_factory=list)
    missing_locally: list[str] = field(default_factory=list)
    summary_tr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OrderRequest:
    symbol: str
    side: str               # "BUY", "SELL", "VIOP_SHORT", "VIOP_CLOSE"
    shares: int
    price: float
    stop_loss: float | None = None
    tp1: float | None = None
    tp2: float | None = None
    note: str = ""
    is_viop: bool = False
    execution_algo: str = "INSTANT"
    num_slices: int = 1
    adv_shares: float | None = None
    daily_volatility: float = 0.025
    client_order_id: str | None = None
    arrival_price: float | None = None
    chat_id: str | None = None


@dataclass
class OrderReceipt:
    accepted: bool
    broker: str
    symbol: str
    side: str
    shares: int
    executed_price: float
    message: str
    execution_algo: str = "INSTANT"
    num_slices: int = 1
    slippage_bps: float = 0.0
    client_order_id: str = ""
    broker_order_id: str = ""
    state: OrderState | None = None
    filled_shares: int | None = None
    arrival_price: float | None = None

    def __post_init__(self) -> None:
        if self.state is None:
            self.state = OrderState.FILLED if self.accepted else OrderState.REJECTED
        elif isinstance(self.state, str):
            self.state = OrderState(self.state.upper())
        if self.filled_shares is None:
            if self.state == OrderState.FILLED and self.accepted:
                self.filled_shares = int(self.shares)
            else:
                self.filled_shares = 0


class BrokerAdapter(ABC):
    """Implement this contract to integrate a real BIST brokerage API."""

    @abstractmethod
    def place_order(self, order: OrderRequest) -> OrderReceipt:
        """Submit a BIST equity order."""

    @abstractmethod
    def get_account_equity(self) -> float:
        """Return total account equity in TRY."""

    def cancel_order(
        self,
        broker_order_id: str,
        client_order_id: str = "",
        symbol: str = "",
    ) -> OrderReceipt:
        """Cancel an open order at the broker (override in live adapters)."""
        return OrderReceipt(
            accepted=False,
            broker=self.__class__.__name__.lower(),
            symbol=symbol,
            side="",
            shares=0,
            executed_price=0.0,
            message="Bu broker adaptörü emir iptalini desteklemiyor.",
            client_order_id=client_order_id,
            broker_order_id=broker_order_id,
            state=OrderState.REJECTED,
            filled_shares=0,
        )

    def get_order_status(
        self,
        broker_order_id: str,
        client_order_id: str = "",
        symbol: str = "",
    ) -> dict[str, Any]:
        """Query broker-side status for a previously submitted order."""
        return {
            "broker": self.__class__.__name__.lower(),
            "broker_order_id": broker_order_id,
            "client_order_id": client_order_id,
            "symbol": symbol,
            "state": OrderState.NEW.value,
            "supported": False,
        }

    def get_positions(self) -> list[BrokerPosition]:
        """Return live broker positions for reconciliation."""
        return []

    def get_cash_balance(self) -> float:
        """Return available TRY cash balance at the broker."""
        return 0.0


class PaperBrokerAdapter(BrokerAdapter):
    """Routes orders to the local SQLite PaperPortfolio."""

    def __init__(self, portfolio: PaperPortfolio | None = None) -> None:
        self.portfolio = portfolio or PaperPortfolio()

    def get_account_equity(self) -> float:
        return float(self.portfolio.get_summary()["total_equity"])

    def get_cash_balance(self) -> float:
        return float(self.portfolio.get_summary()["cash"])

    def get_positions(self) -> list[BrokerPosition]:
        summary = self.portfolio.get_summary()
        return [
            BrokerPosition(
                symbol=str(p["symbol"]),
                shares=int(p["shares"]),
                avg_price=float(p["avg_entry"]),
                market_price=float(p["last_price"]),
                broker="paper_sqlite",
            )
            for p in summary.get("positions", [])
        ]

    def cancel_order(
        self,
        broker_order_id: str,
        client_order_id: str = "",
        symbol: str = "",
    ) -> OrderReceipt:
        return OrderReceipt(
            accepted=True,
            broker="paper_sqlite",
            symbol=symbol,
            side="",
            shares=0,
            executed_price=0.0,
            message="Sanal portföy açık emri iptal edildi.",
            client_order_id=client_order_id,
            broker_order_id=broker_order_id,
            state=OrderState.CANCELED,
            filled_shares=0,
        )

    def get_order_status(
        self,
        broker_order_id: str,
        client_order_id: str = "",
        symbol: str = "",
    ) -> dict[str, Any]:
        return {
            "broker": "paper_sqlite",
            "broker_order_id": broker_order_id,
            "client_order_id": client_order_id,
            "symbol": symbol,
            "state": OrderState.FILLED.value,
            "supported": True,
        }

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        from bist_bot.backtest.market_impact import simulate_order_execution

        algo = str(order.execution_algo or "INSTANT").strip().upper()
        if algo not in ("INSTANT", "TWAP", "VWAP"):
            algo = "INSTANT"
        slices = max(1, int(order.num_slices or (8 if algo in ("TWAP", "VWAP") else 1)))
        executed_price = order.price
        slippage_bps = 0.0

        try:
            side_u = order.side.upper()
            if side_u in ("BUY", "SELL") and (algo in ("TWAP", "VWAP") or order.adv_shares is not None):
                rep = simulate_order_execution(
                    symbol=order.symbol,
                    side=side_u,
                    shares=order.shares,
                    reference_price=order.price,
                    adv_shares=order.adv_shares,
                    daily_volatility=order.daily_volatility,
                    algo_mode=algo,
                    num_slices=slices,
                )
                executed_price = rep.avg_execution_price
                slippage_bps = rep.total_slippage_bps
                slices = rep.num_slices

            if side_u == "BUY":
                self.portfolio.buy(
                    symbol=order.symbol,
                    shares=order.shares,
                    price=order.price,
                    stop_loss=order.stop_loss or round(order.price * 0.94, 2),
                    tp1=order.tp1 or round(order.price * 1.10, 2),
                    tp2=order.tp2 or round(order.price * 1.18, 2),
                    note=order.note,
                    chat_id=order.chat_id,
                    execution_algo=algo,
                    num_slices=slices,
                    adv_shares=order.adv_shares,
                    daily_volatility=order.daily_volatility,
                )
            elif side_u == "SELL":
                self.portfolio.sell(
                    symbol=order.symbol,
                    price=order.price,
                    shares=order.shares,
                    reason=order.note or "BROKER_SELL",
                    chat_id=order.chat_id,
                    execution_algo=algo,
                    num_slices=slices,
                    adv_shares=order.adv_shares,
                    daily_volatility=order.daily_volatility,
                )
            elif side_u == "VIOP_SHORT":
                self.portfolio.viop_short(
                    symbol=order.symbol,
                    contracts=order.shares,
                    price=order.price,
                    chat_id=order.chat_id or order.note,
                )
            elif side_u == "VIOP_CLOSE":
                self.portfolio.viop_close(
                    symbol=order.symbol,
                    price=order.price,
                    chat_id=order.chat_id or order.note,
                )
            else:
                raise ValueError(f"Desteklenmeyen emir yönü: {order.side}")

            coid = str(order.client_order_id or "")
            arr_px = float(order.arrival_price if order.arrival_price is not None else order.price)
            return OrderReceipt(
                accepted=True,
                broker="paper_sqlite",
                symbol=order.symbol,
                side=side_u,
                shares=order.shares,
                executed_price=executed_price,
                message=f"Sanal portföy emri başarıyla işlendi ({algo}, {slices} dilim, {slippage_bps:.1f} bps).",
                execution_algo=algo,
                num_slices=slices,
                slippage_bps=round(slippage_bps, 2),
                client_order_id=coid,
                broker_order_id=f"PAPER-{coid}" if coid else "PAPER-ORD",
                state=OrderState.FILLED,
                filled_shares=int(order.shares),
                arrival_price=arr_px,
            )
        except Exception as exc:
            coid = str(order.client_order_id or "")
            arr_px = float(order.arrival_price if order.arrival_price is not None else order.price)
            return OrderReceipt(
                accepted=False,
                broker="paper_sqlite",
                symbol=order.symbol,
                side=order.side.upper(),
                shares=order.shares,
                executed_price=order.price,
                message=str(exc),
                execution_algo=algo,
                num_slices=slices,
                slippage_bps=round(slippage_bps, 2),
                client_order_id=coid,
                broker_order_id="",
                state=OrderState.REJECTED,
                filled_shares=0,
                arrival_price=arr_px,
            )
