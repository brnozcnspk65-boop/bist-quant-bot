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
    execution_algo: str = "INSTANT"
    num_slices: int = 1
    adv_shares: float | None = None
    daily_volatility: float = 0.025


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
                    chat_id=order.note,
                )
            elif side_u == "VIOP_CLOSE":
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
                side=side_u,
                shares=order.shares,
                executed_price=executed_price,
                message=f"Sanal portföy emri başarıyla işlendi ({algo}, {slices} dilim, {slippage_bps:.1f} bps).",
                execution_algo=algo,
                num_slices=slices,
                slippage_bps=round(slippage_bps, 2),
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
                execution_algo=algo,
                num_slices=slices,
                slippage_bps=round(slippage_bps, 2),
            )
