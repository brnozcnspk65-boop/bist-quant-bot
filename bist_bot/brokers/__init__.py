"""Broker execution adapters & factory (Paper, AlgoLab, MatriksIQ, IdealData)."""

from __future__ import annotations

from typing import Any

from .algolab import AlgolabBrokerAdapter
from .base import (
    BrokerAdapter,
    BrokerPosition,
    OrderReceipt,
    OrderRequest,
    OrderState,
    PaperBrokerAdapter,
    ReconciliationReport,
)
from .matriks import IdealDataBridgeAdapter, MatriksBridgeAdapter
from .oms import (
    CircuitBreaker,
    OrderManagementSystem,
    RetryPolicy,
    generate_client_order_id,
    is_valid_transition,
)


def get_broker_adapter(mode: str = "paper") -> BrokerAdapter:
    key = (mode or "paper").strip().lower()
    if key == "algolab":
        return AlgolabBrokerAdapter()
    if key == "matriks":
        return MatriksBridgeAdapter()
    if key in ("ideal", "idealdata"):
        return IdealDataBridgeAdapter()
    return PaperBrokerAdapter()


def list_broker_statuses() -> list[dict[str, Any]]:
    return [
        {
            "name": "paper",
            "title": "SQLite Sanal Portföy (Paper Trading)",
            "configured": True,
            "live_enabled": True,
            "required_env": [],
            "notes": "Varsayılan aktif mod. Gerçek para riski olmadan BIST komisyon ve sektör limitleriyle çalışır.",
        },
        AlgolabBrokerAdapter().status_info(),
        MatriksBridgeAdapter().status_info(),
        IdealDataBridgeAdapter().status_info(),
    ]


__all__ = [
    "BrokerAdapter",
    "BrokerPosition",
    "OrderState",
    "OrderRequest",
    "OrderReceipt",
    "ReconciliationReport",
    "PaperBrokerAdapter",
    "AlgolabBrokerAdapter",
    "MatriksBridgeAdapter",
    "IdealDataBridgeAdapter",
    "CircuitBreaker",
    "RetryPolicy",
    "OrderManagementSystem",
    "generate_client_order_id",
    "is_valid_transition",
    "get_broker_adapter",
    "list_broker_statuses",
]
