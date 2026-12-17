"""Pluggable BIST Broker Execution Interface (Paper / Algolab / Matriks / IdealData).

Separates signal & risk logic from order routing. Default implementation routes
to the local SQLite PaperPortfolio.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from bist_bot.paper.portfolio import PaperPortfolio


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


@dataclass
class OrderReceipt:
    accepted: bool
    broker: str
    symbol: str
    side: str
    shares: int
    executed_price: float
    message: str


class BrokerAdapter(ABC):
    """Implement this contract to integrate a real BIST brokerage API."""

    @abstractmethod
    def place_order(self, order: OrderRequest) -> OrderReceipt:
        """Submit a BIST equity order."""

    @abstractmethod
    def get_account_equity(self) -> float:
        """Return total account equity in TRY."""


class PaperBrokerAdapter(BrokerAdapter):
    """Routes orders to the local SQLite PaperPortfolio."""

    def __init__(self, portfolio: PaperPortfolio | None = None) -> None:
        self.portfolio = portfolio or PaperPortfolio()

    def get_account_equity(self) -> float:
        return float(self.portfolio.get_summary()["total_equity"])

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        try:
            if order.side.upper() == "BUY":
                self.portfolio.buy(
                    symbol=order.symbol,
                    shares=order.shares,
                    price=order.price,
                    stop_loss=order.stop_loss or round(order.price * 0.94, 2),
                    tp1=order.tp1 or round(order.price * 1.10, 2),
                    tp2=order.tp2 or round(order.price * 1.18, 2),
                    note=order.note,
                )
            elif order.side.upper() == "SELL":
                self.portfolio.sell(
                    symbol=order.symbol,
                    price=order.price,
                    shares=order.shares,
                    reason=order.note or "BROKER_SELL",
                )
            elif order.side.upper() == "VIOP_SHORT":
                self.portfolio.viop_short(
                    symbol=order.symbol,
                    contracts=order.shares,
                    price=order.price,
                    chat_id=order.note,
                )
            elif order.side.upper() == "VIOP_CLOSE":
                self.portfolio.viop_close(
                    symbol=order.symbol,
                    price=order.price,
                    chat_id=order.note,
                )
            else:
                raise ValueError(f"Desteklenmeyen emir yönü: {order.side}")

            return OrderReceipt(
                accepted=True,
                broker="paper_sqlite",
                symbol=order.symbol,
                side=order.side.upper(),
                shares=order.shares,
                executed_price=order.price,
                message="Sanal portföy emri başarıyla işlendi.",
            )
        except Exception as exc:
            return OrderReceipt(
                accepted=False,
                broker="paper_sqlite",
                symbol=order.symbol,
                side=order.side.upper(),
                shares=order.shares,
                executed_price=order.price,
                message=str(exc),
            )
