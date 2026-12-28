"""Institutional Order Management System (OMS/EMS) & TCA Analytics.

Provides:
- Idempotent order lifecycle with `client_order_id` deduplication
- Strict OrderState transition validation (NEW -> PARTIALLY_FILLED -> FILLED / CANCELED / REJECTED)
- Exponential backoff retry policy for transient broker/network failures
- Thread-safe CircuitBreaker (CLOSED / OPEN / HALF_OPEN)
- Persistent global kill-switch blocking new order submissions
- Position & cash reconciliation across Paper, AlgoLab, MatriksIQ, and IdealData adapters
- Transaction Cost Analysis (TCA): implementation shortfall, slippage, fill-rate analytics
- Unified SQLite / PostgreSQL persistence via UnifiedDB
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from bist_bot.brokers.base import (
    BrokerAdapter,
    BrokerPosition,
    OrderReceipt,
    OrderRequest,
    OrderState,
    PaperBrokerAdapter,
    ReconciliationReport,
)
from bist_bot.config import DEFAULT_CONFIG
from bist_bot.db import UnifiedDB
from bist_bot.paper.portfolio import PaperPortfolio
from bist_bot.universe import normalize_symbol

VALID_STATE_TRANSITIONS: dict[OrderState, set[OrderState]] = {
    OrderState.NEW: {
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.CANCELED,
        OrderState.REJECTED,
    },
    OrderState.PARTIALLY_FILLED: {
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.CANCELED,
    },
    OrderState.FILLED: set(),
    OrderState.CANCELED: set(),
    OrderState.REJECTED: set(),
}

TERMINAL_STATES: set[OrderState] = {
    OrderState.FILLED,
    OrderState.CANCELED,
    OrderState.REJECTED,
}

_RETRYABLE_TOKENS = (
    "timeout",
    "timed out",
    "bağlantı",
    "connection",
    "network",
    "temporar",
    "unavailable",
    "http 429",
    "http 502",
    "http 503",
    "http 504",
    "502",
    "503",
    "504",
    "429",
)


def is_valid_transition(from_state: OrderState | str, to_state: OrderState | str) -> bool:
    """Return True when transitioning between two OrderState values is allowed."""
    src = from_state if isinstance(from_state, OrderState) else OrderState(str(from_state).upper())
    dst = to_state if isinstance(to_state, OrderState) else OrderState(str(to_state).upper())
    return dst in VALID_STATE_TRANSITIONS.get(src, set())


def generate_client_order_id(symbol: str, side: str, prefix: str = "OMS") -> str:
    """Generate a unique, sortable client_order_id token."""
    sym = normalize_symbol(symbol) if symbol else "BIST"
    sd = str(side or "ORD").strip().upper()[:4]
    ts = int(time.time() * 1000)
    short = uuid.uuid4().hex[:8].upper()
    return f"{prefix}-{sym}-{sd}-{ts}-{short}"


def _is_retryable_message(message: str) -> bool:
    msg = str(message or "").lower()
    return any(tok in msg for tok in _RETRYABLE_TOKENS)


def _compute_shortfall(side: str, arrival_price: float, avg_fill_price: float, filled_shares: int) -> tuple[float, float]:
    """Return (implementation_shortfall_bps, implementation_shortfall_try)."""
    if filled_shares <= 0 or arrival_price <= 0 or avg_fill_price <= 0:
        return 0.0, 0.0
    side_u = str(side or "BUY").upper()
    sign = 1.0 if side_u in ("BUY", "VIOP_CLOSE") else -1.0
    diff = (avg_fill_price - arrival_price) * sign
    is_bps = (diff / arrival_price) * 10_000.0
    is_try = diff * filled_shares
    return round(is_bps, 2), round(is_try, 2)


@dataclass
class RetryPolicy:
    """Exponential backoff retry configuration for broker execution."""

    max_retries: int = 3
    base_delay_sec: float = 0.05
    max_delay_sec: float = 2.0
    backoff_multiplier: float = 2.0

    def delay_for_attempt(self, attempt_index: int) -> float:
        """Return backoff delay (seconds) after zero-indexed failed attempt."""
        raw = self.base_delay_sec * (self.backoff_multiplier ** max(0, int(attempt_index)))
        return min(float(self.max_delay_sec), max(0.0, float(raw)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CircuitBreaker:
    """Thread-safe CLOSED / OPEN / HALF_OPEN circuit breaker for broker routing."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout_sec: float = 30.0,
        half_open_max_calls: int = 1,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout_sec = max(0.0, float(recovery_timeout_sec))
        self.half_open_max_calls = max(1, int(half_open_max_calls))
        self._time_fn = time_fn or time.monotonic
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._failure_count = 0
        self._opened_at: float | None = None
        self._half_open_calls = 0
        self._last_error = ""

    @property
    def state(self) -> str:
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    def _maybe_transition_to_half_open(self) -> None:
        if self._state == "OPEN" and self._opened_at is not None:
            if (self._time_fn() - self._opened_at) >= self.recovery_timeout_sec:
                self._state = "HALF_OPEN"
                self._half_open_calls = 0

    def allow_request(self) -> bool:
        with self._lock:
            self._maybe_transition_to_half_open()
            if self._state == "CLOSED":
                return True
            if self._state == "HALF_OPEN":
                if self._half_open_calls < self.half_open_max_calls:
                    self._half_open_calls += 1
                    return True
                return False
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._state = "CLOSED"
            self._opened_at = None
            self._half_open_calls = 0
            self._last_error = ""

    def record_failure(self, error: str = "") -> None:
        with self._lock:
            self._failure_count += 1
            self._last_error = str(error or "")
            if self._state == "HALF_OPEN" or self._failure_count >= self.failure_threshold:
                self._state = "OPEN"
                self._opened_at = self._time_fn()
                self._half_open_calls = 0

    def trip(self, reason: str = "MANUAL_TRIP") -> None:
        with self._lock:
            self._state = "OPEN"
            self._opened_at = self._time_fn()
            self._half_open_calls = 0
            self._last_error = reason

    def reset(self) -> None:
        self.record_success()

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._maybe_transition_to_half_open()
            retry_after = 0.0
            if self._state == "OPEN" and self._opened_at is not None:
                retry_after = max(0.0, self.recovery_timeout_sec - (self._time_fn() - self._opened_at))
            return {
                "state": self._state,
                "failure_count": self._failure_count,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout_sec": self.recovery_timeout_sec,
                "retry_after_sec": round(retry_after, 2),
                "last_error": self._last_error,
            }


class OrderManagementSystem:
    """Persistent OMS/EMS engine orchestrating order routing, safety guards, reconciliation, and TCA."""

    def __init__(
        self,
        broker: BrokerAdapter | None = None,
        portfolio: PaperPortfolio | None = None,
        db_path: Path | str | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        cash_tolerance_try: float = 1.0,
    ) -> None:
        self.portfolio = portfolio
        self.broker: BrokerAdapter = broker or PaperBrokerAdapter(portfolio=portfolio)
        self.retry_policy = retry_policy or RetryPolicy()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self._sleep_fn = sleep_fn or time.sleep
        self.cash_tolerance_try = max(0.0, float(cash_tolerance_try))
        self._lock = threading.Lock()

        if db_path is not None:
            self.db = UnifiedDB(Path(db_path), use_env_postgres=False)
        elif portfolio is not None:
            self.db = portfolio.db
        else:
            self.db = UnifiedDB(DEFAULT_CONFIG.db_path, use_env_postgres=True)

        self._init_db()

    def _init_db(self) -> None:
        self.db.execute_script(
            [
                """
                CREATE TABLE IF NOT EXISTS oms_orders (
                    client_order_id TEXT PRIMARY KEY,
                    broker_order_id TEXT DEFAULT '',
                    broker TEXT NOT NULL,
                    chat_id TEXT NOT NULL DEFAULT 'default',
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    filled_shares INTEGER NOT NULL DEFAULT 0,
                    limit_price REAL NOT NULL,
                    arrival_price REAL NOT NULL,
                    avg_fill_price REAL NOT NULL DEFAULT 0,
                    state TEXT NOT NULL,
                    execution_algo TEXT NOT NULL DEFAULT 'INSTANT',
                    num_slices INTEGER NOT NULL DEFAULT 1,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    slippage_bps REAL NOT NULL DEFAULT 0,
                    implementation_shortfall_bps REAL NOT NULL DEFAULT 0,
                    implementation_shortfall_try REAL NOT NULL DEFAULT 0,
                    message TEXT DEFAULT '',
                    note TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS oms_order_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_order_id TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    detail TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS oms_control_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS oms_reconciliations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    broker TEXT NOT NULL,
                    in_sync INTEGER NOT NULL,
                    local_cash REAL NOT NULL,
                    broker_cash REAL NOT NULL,
                    cash_diff REAL NOT NULL,
                    summary_json TEXT NOT NULL,
                    checked_at TEXT NOT NULL
                )
                """,
            ]
        )

    def _set_control(self, key: str, value: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if self.db.use_pg:
            self.db.execute(
                """
                INSERT INTO oms_control_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at
                """,
                (key, value, now),
            )
        else:
            self.db.execute(
                "INSERT OR REPLACE INTO oms_control_state (key, value, updated_at) VALUES (?, ?, ?)",
                (key, value, now),
            )

    def _get_control(self, key: str, default: str = "") -> tuple[str, str]:
        row = self.db.fetchone("SELECT value, updated_at FROM oms_control_state WHERE key = ?", (key,))
        if row is None:
            return default, ""
        return str(row.get("value", default)), str(row.get("updated_at", ""))

    def _record_event(
        self,
        client_order_id: str,
        from_state: str | None,
        to_state: str,
        detail: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute(
            """
            INSERT INTO oms_order_events (client_order_id, from_state, to_state, detail, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (client_order_id, from_state, to_state, str(detail or ""), now),
        )

    def _insert_new_order(
        self,
        client_order_id: str,
        broker_name: str,
        chat_id: str,
        symbol: str,
        side: str,
        shares: int,
        limit_price: float,
        arrival_price: float,
        execution_algo: str,
        num_slices: int,
        note: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute(
            """
            INSERT INTO oms_orders (
                client_order_id, broker_order_id, broker, chat_id, symbol, side,
                shares, filled_shares, limit_price, arrival_price, avg_fill_price,
                state, execution_algo, num_slices, attempts, slippage_bps,
                implementation_shortfall_bps, implementation_shortfall_try,
                message, note, created_at, updated_at
            ) VALUES (?, '', ?, ?, ?, ?, ?, 0, ?, ?, 0, ?, ?, ?, 0, 0, 0, 0, '', ?, ?, ?)
            """,
            (
                client_order_id,
                broker_name,
                chat_id,
                symbol,
                side,
                int(shares),
                round(float(limit_price), 4),
                round(float(arrival_price), 4),
                OrderState.NEW.value,
                execution_algo,
                int(num_slices),
                note,
                now,
                now,
            ),
        )
        self._record_event(client_order_id, None, OrderState.NEW.value, f"Emir oluşturuldu ({broker_name})")

    def is_kill_switch_active(self) -> bool:
        val, _ = self._get_control("kill_switch_active", "0")
        return val == "1"

    def get_kill_switch_info(self) -> dict[str, Any]:
        val, updated_at = self._get_control("kill_switch_active", "0")
        reason, _ = self._get_control("kill_switch_reason", "")
        return {
            "active": val == "1",
            "reason": reason,
            "updated_at": updated_at,
        }

    def activate_kill_switch(self, reason: str = "MANUAL", cancel_open: bool = False) -> dict[str, Any]:
        self._set_control("kill_switch_active", "1")
        self._set_control("kill_switch_reason", str(reason or "MANUAL"))
        canceled_ids: list[str] = []
        if cancel_open:
            open_orders = self.list_orders(state=OrderState.NEW.value, limit=500)
            open_orders.extend(self.list_orders(state=OrderState.PARTIALLY_FILLED.value, limit=500))
            for ord_row in open_orders:
                coid = ord_row["client_order_id"]
                res = self.cancel_order(coid, reason=f"KILL_SWITCH: {reason}")
                if res.get("canceled"):
                    canceled_ids.append(coid)
        info = self.get_kill_switch_info()
        info["canceled_open_orders"] = canceled_ids
        return info

    def deactivate_kill_switch(self, reason: str = "MANUAL_RESET") -> dict[str, Any]:
        self._set_control("kill_switch_active", "0")
        self._set_control("kill_switch_reason", str(reason or "MANUAL_RESET"))
        return self.get_kill_switch_info()

    def get_order(self, client_order_id: str) -> dict[str, Any] | None:
        return self.db.fetchone(
            "SELECT * FROM oms_orders WHERE client_order_id = ?",
            (str(client_order_id),),
        )

    def get_order_events(self, client_order_id: str) -> list[dict[str, Any]]:
        return self.db.fetchall(
            "SELECT * FROM oms_order_events WHERE client_order_id = ? ORDER BY id ASC",
            (str(client_order_id),),
        )

    def list_orders(
        self,
        state: str | None = None,
        symbol: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if state:
            clauses.append("state = ?")
            params.append(str(state).strip().upper())
        if symbol:
            clauses.append("symbol = ?")
            params.append(normalize_symbol(symbol))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(2000, int(limit))))
        return self.db.fetchall(
            f"SELECT * FROM oms_orders {where_sql} ORDER BY created_at DESC LIMIT ?",
            tuple(params),
        )

    def transition_order_state(
        self,
        client_order_id: str,
        new_state: OrderState | str,
        filled_shares: int | None = None,
        avg_fill_price: float | None = None,
        broker_order_id: str | None = None,
        broker: str | None = None,
        slippage_bps: float | None = None,
        attempts: int | None = None,
        message: str | None = None,
        detail: str = "",
    ) -> dict[str, Any]:
        row = self.get_order(client_order_id)
        if row is None:
            raise KeyError(f"OMS emri bulunamadı: {client_order_id}")
        cur_state = OrderState(str(row["state"]).upper())
        dst_state = new_state if isinstance(new_state, OrderState) else OrderState(str(new_state).upper())
        if not is_valid_transition(cur_state, dst_state):
            raise ValueError(f"Geçersiz emir durum geçişi: {cur_state.value} -> {dst_state.value}")

        eff_filled = int(row["filled_shares"] if filled_shares is None else filled_shares)
        eff_fill_px = float(row["avg_fill_price"] if avg_fill_price is None else avg_fill_price)
        eff_boid = str(row["broker_order_id"] if broker_order_id is None else broker_order_id)
        eff_broker = str(row["broker"] if broker is None else broker)
        eff_attempts = int(row["attempts"] if attempts is None else attempts)
        eff_msg = str(row["message"] if message is None else message)

        is_bps, is_try = _compute_shortfall(
            side=str(row["side"]),
            arrival_price=float(row["arrival_price"]),
            avg_fill_price=eff_fill_px,
            filled_shares=eff_filled,
        )
        eff_slip = (
            round(float(slippage_bps), 2)
            if slippage_bps is not None and float(slippage_bps) != 0.0
            else is_bps
        )
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute(
            """
            UPDATE oms_orders
            SET state = ?, filled_shares = ?, avg_fill_price = ?, broker_order_id = ?,
                broker = ?, slippage_bps = ?, implementation_shortfall_bps = ?,
                implementation_shortfall_try = ?, attempts = ?, message = ?, updated_at = ?
            WHERE client_order_id = ?
            """,
            (
                dst_state.value,
                eff_filled,
                round(eff_fill_px, 4),
                eff_boid,
                eff_broker,
                eff_slip,
                is_bps,
                is_try,
                eff_attempts,
                eff_msg,
                now,
                client_order_id,
            ),
        )
        self._record_event(client_order_id, cur_state.value, dst_state.value, detail or eff_msg)
        updated = self.get_order(client_order_id)
        return updated or row

    def submit_order(
        self,
        order: OrderRequest,
        broker: BrokerAdapter | None = None,
        arrival_price: float | None = None,
    ) -> dict[str, Any]:
        """Submit an order with idempotency, kill-switch, circuit breaker, retry, and TCA tracking."""
        adapter = broker or self.broker
        clean_sym = normalize_symbol(order.symbol)
        side_u = str(order.side or "BUY").strip().upper()
        algo = str(order.execution_algo or "INSTANT").strip().upper()
        slices = max(1, int(order.num_slices or 1))
        chat_id = str(order.chat_id or "default").strip() or "default"
        coid = str(order.client_order_id or "").strip() or generate_client_order_id(clean_sym, side_u)
        arr_px = float(
            arrival_price
            if arrival_price is not None
            else (order.arrival_price if order.arrival_price is not None else order.price)
        )
        broker_label = adapter.__class__.__name__.lower()

        with self._lock:
            existing = self.get_order(coid)
            if existing is not None:
                return {
                    "accepted": existing["state"] not in (OrderState.REJECTED.value, OrderState.CANCELED.value),
                    "duplicate": True,
                    "idempotent_hit": True,
                    "attempts": int(existing.get("attempts", 0)),
                    "message": f"Idempotent tekilleştirme: {coid} zaten kayıtlı ({existing['state']}).",
                    "order": existing,
                    "circuit_breaker": self.circuit_breaker.status(),
                }

            self._insert_new_order(
                client_order_id=coid,
                broker_name=broker_label,
                chat_id=chat_id,
                symbol=clean_sym,
                side=side_u,
                shares=order.shares,
                limit_price=order.price,
                arrival_price=arr_px,
                execution_algo=algo,
                num_slices=slices,
                note=order.note,
            )

            if self.is_kill_switch_active():
                reason = self.get_kill_switch_info().get("reason", "")
                msg = f"Global kill-switch aktif: yeni emir iletimi engellendi ({reason})."
                rej = self.transition_order_state(
                    coid,
                    OrderState.REJECTED,
                    attempts=0,
                    message=msg,
                    detail="KILL_SWITCH_BLOCK",
                )
                return {
                    "accepted": False,
                    "duplicate": False,
                    "idempotent_hit": False,
                    "blocked_by": "kill_switch",
                    "attempts": 0,
                    "message": msg,
                    "order": rej,
                    "circuit_breaker": self.circuit_breaker.status(),
                }

            if not self.circuit_breaker.allow_request():
                msg = "Devre kesici (circuit breaker) açık: broker yönlendirmesi geçici olarak durduruldu."
                rej = self.transition_order_state(
                    coid,
                    OrderState.REJECTED,
                    attempts=0,
                    message=msg,
                    detail="CIRCUIT_BREAKER_OPEN",
                )
                return {
                    "accepted": False,
                    "duplicate": False,
                    "idempotent_hit": False,
                    "blocked_by": "circuit_breaker",
                    "attempts": 0,
                    "message": msg,
                    "order": rej,
                    "circuit_breaker": self.circuit_breaker.status(),
                }

        routed_req = OrderRequest(
            symbol=clean_sym,
            side=side_u,
            shares=int(order.shares),
            price=float(order.price),
            stop_loss=order.stop_loss,
            tp1=order.tp1,
            tp2=order.tp2,
            note=order.note,
            is_viop=order.is_viop,
            execution_algo=algo,
            num_slices=slices,
            adv_shares=order.adv_shares,
            daily_volatility=order.daily_volatility,
            client_order_id=coid,
            arrival_price=arr_px,
            chat_id=chat_id,
        )

        receipt: OrderReceipt | None = None
        last_error = ""
        attempts = 0
        max_attempts = 1 + max(0, int(self.retry_policy.max_retries))

        for idx in range(max_attempts):
            attempts = idx + 1
            try:
                receipt = adapter.place_order(routed_req)
            except Exception as exc:
                last_error = str(exc)
                receipt = None
                self.circuit_breaker.record_failure(last_error)
                if idx < max_attempts - 1:
                    delay = self.retry_policy.delay_for_attempt(idx)
                    if delay > 0:
                        self._sleep_fn(delay)
                    continue
                break

            if receipt.accepted:
                self.circuit_breaker.record_success()
                break

            if _is_retryable_message(receipt.message):
                last_error = receipt.message
                self.circuit_breaker.record_failure(last_error)
                if idx < max_attempts - 1:
                    delay = self.retry_policy.delay_for_attempt(idx)
                    if delay > 0:
                        self._sleep_fn(delay)
                    continue
                break

            self.circuit_breaker.record_success()
            break

        if receipt is None:
            msg = f"Broker bağlantı hatası ({attempts} deneme sonrası başarısız): {last_error}"
            final_row = self.transition_order_state(
                coid,
                OrderState.REJECTED,
                attempts=attempts,
                message=msg,
                detail="RETRY_EXHAUSTED",
            )
            return {
                "accepted": False,
                "duplicate": False,
                "idempotent_hit": False,
                "attempts": attempts,
                "message": msg,
                "order": final_row,
                "circuit_breaker": self.circuit_breaker.status(),
            }

        if not receipt.accepted:
            final_row = self.transition_order_state(
                coid,
                OrderState.REJECTED,
                broker=receipt.broker or broker_label,
                broker_order_id=receipt.broker_order_id,
                attempts=attempts,
                slippage_bps=receipt.slippage_bps,
                message=receipt.message,
                detail="BROKER_REJECTED",
            )
            return {
                "accepted": False,
                "duplicate": False,
                "idempotent_hit": False,
                "attempts": attempts,
                "message": receipt.message,
                "order": final_row,
                "circuit_breaker": self.circuit_breaker.status(),
            }

        target_state = receipt.state if isinstance(receipt.state, OrderState) else OrderState.FILLED
        filled_qty = int(receipt.filled_shares if receipt.filled_shares is not None else 0)
        if target_state == OrderState.NEW:
            now = datetime.now(timezone.utc).isoformat()
            self.db.execute(
                """
                UPDATE oms_orders
                SET broker = ?, broker_order_id = ?, attempts = ?, message = ?, updated_at = ?
                WHERE client_order_id = ?
                """,
                (receipt.broker or broker_label, receipt.broker_order_id, attempts, receipt.message, now, coid),
            )
            self._record_event(coid, OrderState.NEW.value, OrderState.NEW.value, f"Broker kabul etti: {receipt.broker_order_id}")
            final_row = self.get_order(coid) or {}
        else:
            final_row = self.transition_order_state(
                coid,
                target_state,
                filled_shares=filled_qty,
                avg_fill_price=float(receipt.executed_price),
                broker=receipt.broker or broker_label,
                broker_order_id=receipt.broker_order_id,
                slippage_bps=receipt.slippage_bps,
                attempts=attempts,
                message=receipt.message,
                detail="BROKER_EXECUTION",
            )

        return {
            "accepted": True,
            "duplicate": False,
            "idempotent_hit": False,
            "attempts": attempts,
            "message": receipt.message,
            "order": final_row,
            "circuit_breaker": self.circuit_breaker.status(),
        }

    def cancel_order(
        self,
        client_order_id: str,
        broker: BrokerAdapter | None = None,
        reason: str = "USER_CANCEL",
    ) -> dict[str, Any]:
        row = self.get_order(client_order_id)
        if row is None:
            raise KeyError(f"OMS emri bulunamadı: {client_order_id}")
        cur_state = OrderState(str(row["state"]).upper())
        if cur_state in TERMINAL_STATES:
            return {
                "canceled": False,
                "message": f"Terminal durumdaki emir iptal edilemez ({cur_state.value}).",
                "order": row,
            }
        adapter = broker or self.broker
        receipt = adapter.cancel_order(
            broker_order_id=str(row.get("broker_order_id", "")),
            client_order_id=client_order_id,
            symbol=str(row.get("symbol", "")),
        )
        if not receipt.accepted:
            return {
                "canceled": False,
                "message": receipt.message,
                "order": row,
            }
        updated = self.transition_order_state(
            client_order_id,
            OrderState.CANCELED,
            message=f"{reason}: {receipt.message}",
            detail=reason,
        )
        return {
            "canceled": True,
            "message": updated["message"],
            "order": updated,
        }

    def reconcile(
        self,
        broker: BrokerAdapter | None = None,
        chat_id: str = "default",
        broker_name: str | None = None,
    ) -> ReconciliationReport:
        """Compare local portfolio positions and cash against broker live state."""
        adapter = broker or self.broker
        bname = str(broker_name or adapter.__class__.__name__.lower())
        now = datetime.now(timezone.utc).isoformat()

        local_cash = 0.0
        local_pos_map: dict[str, dict[str, Any]] = {}
        if self.portfolio is not None:
            snap = self.portfolio.get_broker_snapshot(chat_id=chat_id)
            local_cash = float(snap["cash"])
            for p in snap["positions"]:
                local_pos_map[normalize_symbol(p["symbol"])] = p

        broker_cash = float(adapter.get_cash_balance())
        broker_positions: list[BrokerPosition] = adapter.get_positions() or []
        broker_pos_map: dict[str, BrokerPosition] = {
            normalize_symbol(p.symbol): p for p in broker_positions
        }

        all_syms = sorted(set(local_pos_map.keys()) | set(broker_pos_map.keys()))
        matched: list[str] = []
        missing_at_broker: list[str] = []
        missing_locally: list[str] = []
        position_diffs: list[dict[str, Any]] = []

        for sym in all_syms:
            lp = local_pos_map.get(sym)
            bp = broker_pos_map.get(sym)
            if lp and not bp:
                missing_at_broker.append(sym)
                position_diffs.append(
                    {
                        "symbol": sym,
                        "local_shares": int(lp["shares"]),
                        "broker_shares": 0,
                        "share_diff": -int(lp["shares"]),
                        "issue": "missing_at_broker",
                    }
                )
            elif bp and not lp:
                missing_locally.append(sym)
                position_diffs.append(
                    {
                        "symbol": sym,
                        "local_shares": 0,
                        "broker_shares": int(bp.shares),
                        "share_diff": int(bp.shares),
                        "issue": "missing_locally",
                    }
                )
            elif lp and bp:
                diff_qty = int(bp.shares) - int(lp["shares"])
                if diff_qty == 0:
                    matched.append(sym)
                else:
                    position_diffs.append(
                        {
                            "symbol": sym,
                            "local_shares": int(lp["shares"]),
                            "broker_shares": int(bp.shares),
                            "share_diff": diff_qty,
                            "local_avg_price": round(float(lp["avg_price"]), 4),
                            "broker_avg_price": round(float(bp.avg_price), 4),
                            "issue": "quantity_mismatch",
                        }
                    )

        cash_diff = round(broker_cash - local_cash, 2)
        in_sync = (
            not missing_at_broker
            and not missing_locally
            and not position_diffs
            and abs(cash_diff) <= self.cash_tolerance_try
        )
        if in_sync:
            summary_tr = f"{bname} mutabakatı tam uyumlu ({len(matched)} pozisyon, nakit farkı: ₺{cash_diff:,.2f})."
        else:
            summary_tr = (
                f"{bname} mutabakat farkı tespit edildi: {len(position_diffs)} pozisyon farkı, "
                f"nakit farkı: ₺{cash_diff:,.2f}."
            )

        report = ReconciliationReport(
            broker=bname,
            checked_at=now,
            in_sync=in_sync,
            local_cash=round(local_cash, 2),
            broker_cash=round(broker_cash, 2),
            cash_diff=cash_diff,
            matched_symbols=matched,
            position_diffs=position_diffs,
            missing_at_broker=missing_at_broker,
            missing_locally=missing_locally,
            summary_tr=summary_tr,
        )
        self.db.execute(
            """
            INSERT INTO oms_reconciliations
            (broker, in_sync, local_cash, broker_cash, cash_diff, summary_json, checked_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bname,
                1 if in_sync else 0,
                round(local_cash, 2),
                round(broker_cash, 2),
                cash_diff,
                json.dumps(report.to_dict(), ensure_ascii=False),
                now,
            ),
        )
        return report

    def list_reconciliations(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.fetchall(
            "SELECT * FROM oms_reconciliations ORDER BY id DESC LIMIT ?",
            (max(1, min(200, int(limit))),),
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                out.append(json.loads(r["summary_json"]))
            except Exception:
                out.append(dict(r))
        return out

    def compute_tca_report(
        self,
        symbol: str | None = None,
        broker: str | None = None,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Compute institutional Transaction Cost Analysis (TCA) metrics from OMS orders."""
        clauses: list[str] = []
        params: list[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(normalize_symbol(symbol))
        if broker:
            clauses.append("broker = ?")
            params.append(str(broker).strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(5000, int(limit))))
        orders = self.db.fetchall(
            f"SELECT * FROM oms_orders {where_sql} ORDER BY created_at DESC LIMIT ?",
            tuple(params),
        )

        total_orders = len(orders)
        counts = {s.value: 0 for s in OrderState}
        total_req_shares = 0
        total_filled_shares = 0
        executed_orders: list[dict[str, Any]] = []

        for o in orders:
            st = str(o.get("state", "NEW")).upper()
            counts[st] = counts.get(st, 0) + 1
            total_req_shares += int(o.get("shares", 0))
            f_qty = int(o.get("filled_shares", 0))
            total_filled_shares += f_qty
            if f_qty > 0 and float(o.get("avg_fill_price", 0.0)) > 0:
                executed_orders.append(o)

        filled_like = counts[OrderState.FILLED.value] + counts[OrderState.PARTIALLY_FILLED.value]
        fill_rate_pct = (filled_like / total_orders * 100.0) if total_orders > 0 else 0.0
        share_fill_rate_pct = (total_filled_shares / total_req_shares * 100.0) if total_req_shares > 0 else 0.0
        reject_rate_pct = (counts[OrderState.REJECTED.value] / total_orders * 100.0) if total_orders > 0 else 0.0
        cancel_rate_pct = (counts[OrderState.CANCELED.value] / total_orders * 100.0) if total_orders > 0 else 0.0

        total_notional = 0.0
        weighted_is_num = 0.0
        sum_is_bps = 0.0
        sum_slip_bps = 0.0
        sum_is_try = 0.0

        by_algo_acc: dict[str, dict[str, float]] = {}
        by_broker_acc: dict[str, dict[str, float]] = {}
        by_symbol_acc: dict[str, dict[str, float]] = {}

        for o in executed_orders:
            notional = float(o["avg_fill_price"]) * int(o["filled_shares"])
            is_bps = float(o.get("implementation_shortfall_bps", 0.0))
            slip_bps = float(o.get("slippage_bps", 0.0))
            is_try = float(o.get("implementation_shortfall_try", 0.0))
            total_notional += notional
            weighted_is_num += notional * is_bps
            sum_is_bps += is_bps
            sum_slip_bps += slip_bps
            sum_is_try += is_try

            for bucket_map, key in (
                (by_algo_acc, str(o.get("execution_algo", "INSTANT"))),
                (by_broker_acc, str(o.get("broker", "unknown"))),
                (by_symbol_acc, str(o.get("symbol", "UNKNOWN"))),
            ):
                entry = bucket_map.setdefault(
                    key,
                    {"orders": 0.0, "filled_shares": 0.0, "notional_try": 0.0, "is_bps_sum": 0.0, "is_try_sum": 0.0},
                )
                entry["orders"] += 1.0
                entry["filled_shares"] += float(o["filled_shares"])
                entry["notional_try"] += notional
                entry["is_bps_sum"] += is_bps
                entry["is_try_sum"] += is_try

        def _finalize(acc: dict[str, dict[str, float]]) -> dict[str, dict[str, Any]]:
            result: dict[str, dict[str, Any]] = {}
            for k, v in sorted(acc.items()):
                n = max(1.0, v["orders"])
                result[k] = {
                    "orders": int(v["orders"]),
                    "filled_shares": int(v["filled_shares"]),
                    "notional_try": round(v["notional_try"], 2),
                    "avg_is_bps": round(v["is_bps_sum"] / n, 2),
                    "total_is_try": round(v["is_try_sum"], 2),
                }
            return result

        n_exec = len(executed_orders)
        return {
            "total_orders": total_orders,
            "orders_analyzed": n_exec,
            "filled_orders": counts[OrderState.FILLED.value],
            "partially_filled_orders": counts[OrderState.PARTIALLY_FILLED.value],
            "open_orders": counts[OrderState.NEW.value],
            "canceled_orders": counts[OrderState.CANCELED.value],
            "rejected_orders": counts[OrderState.REJECTED.value],
            "fill_rate_pct": round(fill_rate_pct, 2),
            "share_fill_rate_pct": round(share_fill_rate_pct, 2),
            "reject_rate_pct": round(reject_rate_pct, 2),
            "cancel_rate_pct": round(cancel_rate_pct, 2),
            "total_notional_try": round(total_notional, 2),
            "avg_slippage_bps": round(sum_slip_bps / n_exec, 2) if n_exec > 0 else 0.0,
            "avg_implementation_shortfall_bps": round(sum_is_bps / n_exec, 2) if n_exec > 0 else 0.0,
            "notional_weighted_is_bps": round(weighted_is_num / total_notional, 2) if total_notional > 0 else 0.0,
            "total_implementation_shortfall_try": round(sum_is_try, 2),
            "by_algo": _finalize(by_algo_acc),
            "by_broker": _finalize(by_broker_acc),
            "by_symbol": _finalize(by_symbol_acc),
            "recent_executions": [
                {
                    "client_order_id": o["client_order_id"],
                    "symbol": o["symbol"],
                    "side": o["side"],
                    "broker": o["broker"],
                    "execution_algo": o["execution_algo"],
                    "filled_shares": o["filled_shares"],
                    "arrival_price": o["arrival_price"],
                    "avg_fill_price": o["avg_fill_price"],
                    "implementation_shortfall_bps": o["implementation_shortfall_bps"],
                    "implementation_shortfall_try": o["implementation_shortfall_try"],
                    "slippage_bps": o["slippage_bps"],
                }
                for o in executed_orders[:10]
            ],
        }

    def get_status(self) -> dict[str, Any]:
        rows = self.db.fetchall("SELECT state, COUNT(*) AS cnt FROM oms_orders GROUP BY state")
        counts = {s.value: 0 for s in OrderState}
        for r in rows:
            counts[str(r["state"]).upper()] = int(r["cnt"])
        recons = self.list_reconciliations(limit=1)
        return {
            "kill_switch": self.get_kill_switch_info(),
            "circuit_breaker": self.circuit_breaker.status(),
            "retry_policy": self.retry_policy.to_dict(),
            "order_counts_by_state": counts,
            "total_orders": sum(counts.values()),
            "last_reconciliation": recons[0] if recons else None,
            "db_backend": self.db.backend,
        }
