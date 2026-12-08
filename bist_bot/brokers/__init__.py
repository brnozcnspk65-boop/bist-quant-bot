"""Broker execution adapters & factory (Paper, AlgoLab, MatriksIQ, IdealData)."""

from __future__ import annotations

from typing import Any

from .algolab import AlgolabBrokerAdapter
from .base import BrokerAdapter, OrderReceipt, OrderRequest, PaperBrokerAdapter
from .matriks import IdealDataBridgeAdapter, MatriksBridgeAdapter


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
    "OrderRequest",
    "OrderReceipt",
    "PaperBrokerAdapter",
    "AlgolabBrokerAdapter",
    "MatriksBridgeAdapter",
    "IdealDataBridgeAdapter",
    "get_broker_adapter",
    "list_broker_statuses",
]
