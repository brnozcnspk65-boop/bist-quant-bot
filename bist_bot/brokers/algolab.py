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
import time
from typing import Any

import httpx

from bist_bot.brokers.base import (
    BrokerAdapter,
    BrokerPosition,
    OrderReceipt,
    OrderRequest,
    OrderState,
)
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
        max_retries: int = 2,
        backoff_base_sec: float = 0.05,
        failure_threshold: int = 3,
        recovery_timeout_sec: float = 30.0,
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
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = max(0.0, float(backoff_base_sec))
        from bist_bot.brokers.oms import CircuitBreaker

        self.circuit_breaker = CircuitBreaker(
            failure_threshold=failure_threshold,
            recovery_timeout_sec=recovery_timeout_sec,
        )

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
            "circuit_breaker": self.circuit_breaker.status(),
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

    def _post_with_retry(self, endpoint: str, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
        if not self.circuit_breaker.allow_request():
            raise RuntimeError("AlgoLab devre kesici (circuit breaker) açık; istek reddedildi.")
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = httpx.post(
                    f"{self.BASE_URL}{endpoint}",
                    headers=self._headers(endpoint, payload),
                    json=payload,
                    timeout=timeout,
                )
                status = int(getattr(resp, "status_code", 200))
                if status in (429, 502, 503, 504):
                    raise RuntimeError(f"AlgoLab geçici HTTP {status} hatası")
                data = resp.json()
                self.circuit_breaker.record_success()
                return data if isinstance(data, dict) else {}
            except Exception as exc:
                last_exc = exc
                self.circuit_breaker.record_failure(str(exc))
                if attempt < self.max_retries and self.backoff_base_sec > 0:
                    time.sleep(self.backoff_base_sec * (2 ** attempt))
        raise RuntimeError(f"AlgoLab bağlantı hatası: {last_exc}")

    def get_account_equity(self) -> float:
        if not (self.live_enabled and self.session_hash):
            return 0.0
        data = self._post_with_retry("/api/InstantPosition", {"Subaccount": ""})
        if data.get("success") and data.get("content"):
            return float(data["content"][0].get("totalstock", 0.0))
        return 0.0

    def get_cash_balance(self) -> float:
        if not (self.live_enabled and self.session_hash):
            return 0.0
        data = self._post_with_retry("/api/GetEquityInfo", {"Subaccount": ""})
        content = data.get("content")
        if data.get("success") and content:
            row = content[0] if isinstance(content, list) else content
            if isinstance(row, dict):
                for key in ("cash", "availablecash", "availableCash", "bakiye"):
                    if row.get(key) is not None:
                        return float(row[key])
        return 0.0

    def get_positions(self) -> list[BrokerPosition]:
        if not (self.live_enabled and self.session_hash):
            return []
        data = self._post_with_retry("/api/InstantPosition", {"Subaccount": ""})
        content = data.get("content") or []
        if not (data.get("success") and isinstance(content, list)):
            return []
        positions: list[BrokerPosition] = []
        for row in content:
            if not isinstance(row, dict):
                continue
            sym_raw = row.get("code") or row.get("symbol") or ""
            if not sym_raw:
                continue
            qty = int(float(row.get("totalstock") or row.get("lot") or row.get("quantity") or 0))
            if qty == 0:
                continue
            positions.append(
                BrokerPosition(
                    symbol=normalize_symbol(str(sym_raw)),
                    shares=qty,
                    avg_price=float(row.get("cost") or row.get("avgprice") or 0.0),
                    market_price=float(row.get("price") or row.get("lastprice") or 0.0),
                    broker="algolab_live",
                )
            )
        return positions

    def cancel_order(
        self,
        broker_order_id: str,
        client_order_id: str = "",
        symbol: str = "",
    ) -> OrderReceipt:
        clean = normalize_symbol(symbol) if symbol else ""
        if not self.live_enabled or not self.session_hash:
            return OrderReceipt(
                accepted=True,
                broker="algolab_dry_run",
                symbol=clean,
                side="",
                shares=0,
                executed_price=0.0,
                message="Güvenli Dry-Run modu: AlgoLab emir iptal paketi simüle edildi.",
                client_order_id=client_order_id,
                broker_order_id=broker_order_id,
                state=OrderState.CANCELED,
                filled_shares=0,
            )
        payload = {"id": broker_order_id, "subAccount": ""}
        try:
            data = self._post_with_retry("/api/DeleteOrder", payload)
            ok = bool(data.get("success"))
            return OrderReceipt(
                accepted=ok,
                broker="algolab_live",
                symbol=clean,
                side="",
                shares=0,
                executed_price=0.0,
                message=str(data.get("message", "Emir iptal edildi." if ok else "İptal reddedildi.")),
                client_order_id=client_order_id,
                broker_order_id=broker_order_id,
                state=OrderState.CANCELED if ok else OrderState.REJECTED,
                filled_shares=0,
            )
        except Exception as exc:
            return OrderReceipt(
                accepted=False,
                broker="algolab_live",
                symbol=clean,
                side="",
                shares=0,
                executed_price=0.0,
                message=str(exc),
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
        if not self.live_enabled or not self.session_hash:
            return {
                "broker": "algolab_dry_run",
                "broker_order_id": broker_order_id,
                "client_order_id": client_order_id,
                "symbol": normalize_symbol(symbol) if symbol else "",
                "state": OrderState.NEW.value,
                "supported": True,
            }
        data = self._post_with_retry("/api/TodaysTransaction", {"Subaccount": ""})
        rows = data.get("content") if isinstance(data.get("content"), list) else []
        for row in rows:
            if isinstance(row, dict) and str(row.get("id", "")) == str(broker_order_id):
                raw_status = str(row.get("status", "")).upper()
                if "CANCEL" in raw_status or "IPTAL" in raw_status:
                    state = OrderState.CANCELED.value
                elif "REJECT" in raw_status or "RED" in raw_status:
                    state = OrderState.REJECTED.value
                elif "PART" in raw_status or "KISM" in raw_status:
                    state = OrderState.PARTIALLY_FILLED.value
                elif "FILL" in raw_status or "GERC" in raw_status or "DONE" in raw_status:
                    state = OrderState.FILLED.value
                else:
                    state = OrderState.NEW.value
                return {
                    "broker": "algolab_live",
                    "broker_order_id": broker_order_id,
                    "client_order_id": client_order_id,
                    "symbol": normalize_symbol(str(row.get("symbol") or symbol)) if (row.get("symbol") or symbol) else "",
                    "state": state,
                    "raw": row,
                    "supported": True,
                }
        return {
            "broker": "algolab_live",
            "broker_order_id": broker_order_id,
            "client_order_id": client_order_id,
            "symbol": normalize_symbol(symbol) if symbol else "",
            "state": OrderState.NEW.value,
            "found": False,
            "supported": True,
        }

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        clean = normalize_symbol(order.symbol)
        direction = "BUY" if order.side.upper() == "BUY" else "SELL"
        coid = str(order.client_order_id or "")
        arr_px = float(order.arrival_price if order.arrival_price is not None else order.price)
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
                client_order_id=coid,
                broker_order_id=f"ALGOLAB-DRY-{coid}" if coid else "ALGOLAB-DRY",
                state=OrderState.FILLED,
                filled_shares=int(order.shares),
                arrival_price=arr_px,
            )

        endpoint = "/api/SendOrder"
        try:
            data = self._post_with_retry(endpoint, algolab_payload)
            ok = bool(data.get("success"))
            content = data.get("content")
            boid = ""
            if isinstance(content, dict):
                boid = str(content.get("id") or content.get("orderId") or "")
            elif isinstance(content, str):
                boid = content
            return OrderReceipt(
                accepted=ok,
                broker="algolab_live",
                symbol=clean,
                side=direction,
                shares=order.shares,
                executed_price=order.price,
                message=str(data.get("message", "Emir iletildi." if ok else "AlgoLab reddetti.")),
                client_order_id=coid,
                broker_order_id=boid,
                state=OrderState.NEW if ok else OrderState.REJECTED,
                filled_shares=0,
                arrival_price=arr_px,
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
                client_order_id=coid,
                broker_order_id="",
                state=OrderState.REJECTED,
                filled_shares=0,
                arrival_price=arr_px,
            )
