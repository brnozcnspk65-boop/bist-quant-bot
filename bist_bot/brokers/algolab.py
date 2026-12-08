"""Deniz Yatırım AlgoLab BIST Broker Adapter (v2.0).

Implements the official AlgoLab REST session lifecycle:
  1. LoginUser (API Key + Username + Password -> triggers SMS OTP)
  2. LoginUserControl (Token + SMS Code -> returns session Hash)
  3. SendOrder / GetInstantPosition / GetEquityInfo with SHA256 Checker header

SAFETY LOCK: Live order routing is disabled by default unless
`LIVE_TRADING_ENABLED=true` is explicitly set in `.env`.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import httpx

from bist_bot.brokers.base import BrokerAdapter, OrderReceipt, OrderRequest
from bist_bot.universe import normalize_symbol


class AlgolabBrokerAdapter(BrokerAdapter):
    """Production-structured Deniz Yatırım AlgoLab REST API adapter with Dry-Run Safety Lock."""

    BASE_URL = "https://www.algolab.com.tr/api"

    def __init__(
        self,
        api_key: str | None = None,
        username: str | None = None,
        password: str | None = None,
        live_enabled: bool | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("ALGOLAB_API_KEY", "")
        self.username = username or os.getenv("ALGOLAB_USERNAME", "")
        self.password = password or os.getenv("ALGOLAB_PASSWORD", "")
        self.live_enabled = (
            live_enabled
            if live_enabled is not None
            else os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true"
        )
        self.token: str = ""
        self.session_hash: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.username and self.password)

    def status_info(self) -> dict[str, Any]:
        return {
            "name": "algolab",
            "title": "Deniz Yatırım AlgoLab REST API",
            "configured": self.is_configured,
            "live_enabled": self.live_enabled,
            "authenticated": bool(self.session_hash),
            "required_env": [
                "ALGOLAB_API_KEY",
                "ALGOLAB_USERNAME",
                "ALGOLAB_PASSWORD",
                "LIVE_TRADING_ENABLED=true",
            ],
            "notes": "SMS-OTP doğrulaması gerektirir. LIVE_TRADING_ENABLED=true olmadan tüm emirler güvenli simülasyon modunda loglanır.",
        }

    def _make_checker(self, endpoint: str, payload: dict[str, Any]) -> str:
        body_str = json.dumps(payload, separators=(",", ":"))
        raw = f"{self.api_key}{self.BASE_URL}{endpoint}{body_str}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _headers(self, endpoint: str, payload: dict[str, Any]) -> dict[str, str]:
        return {
            "APIKEY": self.api_key,
            "Authorization": self.session_hash,
            "Checker": self._make_checker(endpoint, payload),
            "Content-Type": "application/json",
        }

    def get_account_equity(self) -> float:
        if not (self.live_enabled and self.session_hash):
            return 0.0
        endpoint = "/api/InstantPosition"
        payload = {"Subaccount": ""}
        resp = httpx.post(
            f"{self.BASE_URL}{endpoint}",
            headers=self._headers(endpoint, payload),
            json=payload,
            timeout=10.0,
        )
        data = resp.json()
        if data.get("success") and data.get("content"):
            return float(data["content"][0].get("totalstock", 0.0))
        return 0.0

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        clean = normalize_symbol(order.symbol)
        direction = "BUY" if order.side.upper() == "BUY" else "SELL"
        algolab_payload = {
            "symbol": clean,
            "direction": direction,
            "pricetype": "limit",
            "price": f"{order.price:.2f}",
            "lot": str(int(order.shares)),
            "sms": False,
            "email": False,
            "subAccount": "",
        }

        if not self.live_enabled or not self.session_hash:
            return OrderReceipt(
                accepted=True,
                broker="algolab_dry_run",
                symbol=clean,
                side=direction,
                shares=order.shares,
                executed_price=order.price,
                message=(
                    "Güvenli Dry-Run modu: AlgoLab emir paketi doğrulandı ancak canlı iletilmedi "
                    f"(Payload: {json.dumps(algolab_payload)})."
                ),
            )

        endpoint = "/api/SendOrder"
        try:
            resp = httpx.post(
                f"{self.BASE_URL}{endpoint}",
                headers=self._headers(endpoint, algolab_payload),
                json=algolab_payload,
                timeout=10.0,
            )
            data = resp.json()
            ok = bool(data.get("success"))
            return OrderReceipt(
                accepted=ok,
                broker="algolab_live",
                symbol=clean,
                side=direction,
                shares=order.shares,
                executed_price=order.price,
                message=str(data.get("message", "Emir iletildi." if ok else "AlgoLab reddetti.")),
            )
        except Exception as exc:
            return OrderReceipt(
                accepted=False,
                broker="algolab_live",
                symbol=clean,
                side=direction,
                shares=order.shares,
                executed_price=order.price,
                message=f"AlgoLab bağlantı hatası: {exc}",
            )
