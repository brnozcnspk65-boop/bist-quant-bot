"""Comprehensive tests for EPIC-19 institutional OMS/EMS, circuit breaker, reconciliation, and TCA."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from bist_bot.api.app import create_app
from bist_bot.brokers import (
    AlgolabBrokerAdapter,
    BrokerAdapter,
    BrokerPosition,
    CircuitBreaker,
    IdealDataBridgeAdapter,
    MatriksBridgeAdapter,
    OrderManagementSystem,
    OrderReceipt,
    OrderRequest,
    OrderState,
    PaperBrokerAdapter,
    RetryPolicy,
    is_valid_transition,
)
from bist_bot.config import BotConfig
from bist_bot.paper.portfolio import PaperPortfolio


class _StubBroker(BrokerAdapter):
    def __init__(self, handler=None, positions=None, cash=0.0):
        self.handler = handler
        self.calls = 0
        self._positions = positions or []
        self._cash = cash
        self.canceled: list[str] = []

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        self.calls += 1
        if self.handler:
            return self.handler(order, self.calls)
        return OrderReceipt(
            accepted=True,
            broker="stub_broker",
            symbol=order.symbol,
            side=order.side,
            shares=order.shares,
            executed_price=order.price,
            message="ok",
            client_order_id=order.client_order_id or "",
            broker_order_id=f"STB-{self.calls}",
            state=OrderState.FILLED,
            filled_shares=order.shares,
            arrival_price=order.arrival_price,
        )

    def cancel_order(self, broker_order_id: str, client_order_id: str = "", symbol: str = "") -> OrderReceipt:
        self.canceled.append(client_order_id or broker_order_id)
        return OrderReceipt(
            accepted=True,
            broker="stub_broker",
            symbol=symbol,
            side="",
            shares=0,
            executed_price=0.0,
            message="canceled",
            client_order_id=client_order_id,
            broker_order_id=broker_order_id,
            state=OrderState.CANCELED,
            filled_shares=0,
        )

    def get_account_equity(self) -> float:
        return self._cash + sum(p.shares * p.market_price for p in self._positions)

    def get_cash_balance(self) -> float:
        return self._cash

    def get_positions(self) -> list[BrokerPosition]:
        return list(self._positions)


def test_order_state_transitions_enforced(tmp_path: Path) -> None:
    assert is_valid_transition(OrderState.NEW, OrderState.PARTIALLY_FILLED)
    assert is_valid_transition(OrderState.PARTIALLY_FILLED, OrderState.FILLED)
    assert is_valid_transition(OrderState.NEW, OrderState.CANCELED)
    assert is_valid_transition(OrderState.NEW, OrderState.REJECTED)
    assert not is_valid_transition(OrderState.FILLED, OrderState.CANCELED)
    assert not is_valid_transition(OrderState.REJECTED, OrderState.NEW)

    def _new_handler(order: OrderRequest, _n: int) -> OrderReceipt:
        return OrderReceipt(
            accepted=True,
            broker="async_stub",
            symbol=order.symbol,
            side=order.side,
            shares=order.shares,
            executed_price=order.price,
            message="queued",
            client_order_id=order.client_order_id or "",
            broker_order_id="ASYNC-1",
            state=OrderState.NEW,
            filled_shares=0,
        )

    oms = OrderManagementSystem(broker=_StubBroker(_new_handler), db_path=tmp_path / "oms.db")
    res = oms.submit_order(OrderRequest(symbol="THYAO", side="BUY", shares=100, price=300.0, client_order_id="CID-LC-1"))
    assert res["accepted"] is True
    assert res["order"]["state"] == "NEW"

    oms.transition_order_state("CID-LC-1", OrderState.PARTIALLY_FILLED, filled_shares=40, avg_fill_price=300.3)
    oms.transition_order_state("CID-LC-1", OrderState.FILLED, filled_shares=100, avg_fill_price=300.6)

    with pytest.raises(ValueError):
        oms.transition_order_state("CID-LC-1", OrderState.CANCELED)

    events = oms.get_order_events("CID-LC-1")
    assert [e["to_state"] for e in events] == ["NEW", "NEW", "PARTIALLY_FILLED", "FILLED"]


def test_idempotent_submission_deduplicates(tmp_path: Path) -> None:
    broker = _StubBroker()
    oms = OrderManagementSystem(broker=broker, db_path=tmp_path / "oms.db")
    req = OrderRequest(symbol="ASELS", side="BUY", shares=50, price=100.0, client_order_id="IDEMP-001")

    first = oms.submit_order(req)
    second = oms.submit_order(req)

    assert first["accepted"] is True
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert second["idempotent_hit"] is True
    assert broker.calls == 1
    assert second["order"]["client_order_id"] == "IDEMP-001"


def test_exponential_backoff_retry_recovers(tmp_path: Path) -> None:
    sleeps: list[float] = []

    def _flaky(order: OrderRequest, call_no: int) -> OrderReceipt:
        if call_no < 3:
            raise ConnectionError("temporary timeout")
        return OrderReceipt(
            accepted=True,
            broker="flaky",
            symbol=order.symbol,
            side=order.side,
            shares=order.shares,
            executed_price=order.price,
            message="recovered",
            client_order_id=order.client_order_id or "",
            broker_order_id="FLK-3",
            state=OrderState.FILLED,
            filled_shares=order.shares,
        )

    oms = OrderManagementSystem(
        broker=_StubBroker(_flaky),
        db_path=tmp_path / "oms.db",
        retry_policy=RetryPolicy(max_retries=3, base_delay_sec=0.1, max_delay_sec=1.0, backoff_multiplier=2.0),
        sleep_fn=sleeps.append,
    )
    res = oms.submit_order(OrderRequest(symbol="TUPRS", side="BUY", shares=20, price=150.0, client_order_id="RETRY-1"))
    assert res["accepted"] is True
    assert res["attempts"] == 3
    assert sleeps == [pytest.approx(0.1), pytest.approx(0.2)]
    assert oms.circuit_breaker.state == "CLOSED"


def test_circuit_breaker_open_half_open_close(tmp_path: Path) -> None:
    now = [100.0]
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_sec=10.0, time_fn=lambda: now[0])

    def _always_fail(order: OrderRequest, _n: int) -> OrderReceipt:
        raise TimeoutError("broker unreachable")

    broker = _StubBroker(_always_fail)
    oms = OrderManagementSystem(
        broker=broker,
        db_path=tmp_path / "oms.db",
        retry_policy=RetryPolicy(max_retries=0),
        circuit_breaker=cb,
    )

    r1 = oms.submit_order(OrderRequest(symbol="GARAN", side="BUY", shares=10, price=100.0, client_order_id="CB-1"))
    r2 = oms.submit_order(OrderRequest(symbol="GARAN", side="BUY", shares=10, price=100.0, client_order_id="CB-2"))
    r3 = oms.submit_order(OrderRequest(symbol="GARAN", side="BUY", shares=10, price=100.0, client_order_id="CB-3"))

    assert not r1["accepted"] and not r2["accepted"]
    assert r3["blocked_by"] == "circuit_breaker"
    assert broker.calls == 2
    assert cb.state == "OPEN"

    now[0] += 11.0
    assert cb.state == "HALF_OPEN"
    ok_broker = _StubBroker()
    r4 = oms.submit_order(OrderRequest(symbol="GARAN", side="BUY", shares=10, price=100.0, client_order_id="CB-4"), broker=ok_broker)
    assert r4["accepted"] is True
    assert cb.state == "CLOSED"


def test_kill_switch_blocks_and_cancels_open(tmp_path: Path) -> None:
    def _queued(order: OrderRequest, n: int) -> OrderReceipt:
        return OrderReceipt(
            accepted=True,
            broker="q",
            symbol=order.symbol,
            side=order.side,
            shares=order.shares,
            executed_price=order.price,
            message="queued",
            client_order_id=order.client_order_id or "",
            broker_order_id=f"Q-{n}",
            state=OrderState.NEW,
            filled_shares=0,
        )

    broker = _StubBroker(_queued)
    oms = OrderManagementSystem(broker=broker, db_path=tmp_path / "oms.db")
    oms.submit_order(OrderRequest(symbol="EREGL", side="BUY", shares=100, price=50.0, client_order_id="KS-OPEN-1"))

    info = oms.activate_kill_switch(reason="VOLATILITY_SPIKE", cancel_open=True)
    assert info["active"] is True
    assert "KS-OPEN-1" in info["canceled_open_orders"]
    assert oms.get_order("KS-OPEN-1")["state"] == "CANCELED"

    blocked = oms.submit_order(OrderRequest(symbol="EREGL", side="BUY", shares=10, price=50.0, client_order_id="KS-BLK-1"))
    assert blocked["accepted"] is False
    assert blocked["blocked_by"] == "kill_switch"

    oms.deactivate_kill_switch()
    resumed = oms.submit_order(OrderRequest(symbol="EREGL", side="BUY", shares=10, price=50.0, client_order_id="KS-OK-1"))
    assert resumed["accepted"] is True


def test_reconciliation_paper_matriks_ideal_and_algolab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pf = PaperPortfolio(db_path=tmp_path / "pf.db")
    pf.buy(symbol="THYAO", shares=100, price=300.0, stop_loss=280.0, tp1=330.0, tp2=350.0)
    snap = pf.get_broker_snapshot()
    assert snap["positions"][0]["symbol"] == "THYAO"

    paper_adapter = PaperBrokerAdapter(portfolio=pf)
    oms = OrderManagementSystem(broker=paper_adapter, portfolio=pf)
    rep_ok = oms.reconcile(broker=paper_adapter, broker_name="paper")
    assert rep_ok.in_sync is True
    assert rep_ok.matched_symbols == ["THYAO"]

    # Matriks outbox discrepancy test
    matriks_dir = tmp_path / "matriks"
    matriks_dir.mkdir()
    (matriks_dir / "account_state.json").write_text(json.dumps({"cash_try": snap["cash"] - 500.0, "equity_try": 250000.0}), encoding="utf-8")
    (matriks_dir / "positions.json").write_text(
        json.dumps([{"symbol": "THYAO", "shares": 80, "avg_price": 300.0}, {"symbol": "ASELS", "shares": 50, "avg_price": 90.0}]),
        encoding="utf-8",
    )
    matriks = MatriksBridgeAdapter(bridge_dir=matriks_dir)
    rep_matriks = oms.reconcile(broker=matriks, broker_name="matriks")
    assert rep_matriks.in_sync is False
    assert rep_matriks.missing_locally == ["ASELS"]
    assert rep_matriks.cash_diff == pytest.approx(-500.0)

    # IdealData atomic write + cancel + positions
    ideal_dir = tmp_path / "ideal"
    ideal_dir.mkdir()
    (ideal_dir / "positions.txt").write_text("IMKBH'THYAO;100;300.0;305.0\n", encoding="utf-8")
    (ideal_dir / "account_state.json").write_text(json.dumps({"cash_try": snap["cash"]}), encoding="utf-8")
    ideal = IdealDataBridgeAdapter(bridge_dir=ideal_dir)
    rep_ideal = oms.reconcile(broker=ideal, broker_name="idealdata")
    assert rep_ideal.in_sync is True
    rcpt_i = ideal.place_order(OrderRequest(symbol="THYAO", side="BUY", shares=10, price=300.0, client_order_id="ID-1"))
    assert rcpt_i.state == OrderState.NEW
    assert ideal.cancel_order("ID-1", "ID-1", "THYAO").state == OrderState.CANCELED

    # AlgoLab live mock positions/cash/cancel
    class _Resp:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code

        def json(self):
            return self._payload

    def _mock_post(url, headers=None, json=None, timeout=10.0):
        if url.endswith("InstantPosition"):
            return _Resp({"success": True, "content": [{"code": "THYAO", "totalstock": 100, "cost": 300.0, "price": 305.0}]})
        if url.endswith("GetEquityInfo"):
            return _Resp({"success": True, "content": [{"cash": snap["cash"]}]})
        if url.endswith("DeleteOrder"):
            return _Resp({"success": True, "message": "Silindi"})
        return _Resp({"success": True, "content": {"id": "ALG-99"}})

    monkeypatch.setattr(httpx, "post", _mock_post)
    algo = AlgolabBrokerAdapter(api_key="k", username="u", password="p", live_enabled=True, backoff_base_sec=0.0)
    algo.session_hash = "hash123"
    rep_algo = oms.reconcile(broker=algo, broker_name="algolab")
    assert rep_algo.in_sync is True
    assert algo.cancel_order("ALG-99", "CID-99", "THYAO").state == OrderState.CANCELED


def test_tca_implementation_shortfall_and_breakdowns(tmp_path: Path) -> None:
    def _fill_at_slip(order: OrderRequest, n: int) -> OrderReceipt:
        exec_px = order.price * (1.002 if order.side == "BUY" else 0.999)
        return OrderReceipt(
            accepted=True,
            broker="exec_sim",
            symbol=order.symbol,
            side=order.side,
            shares=order.shares,
            executed_price=round(exec_px, 4),
            message="filled",
            execution_algo=order.execution_algo,
            client_order_id=order.client_order_id or "",
            broker_order_id=f"EX-{n}",
            state=OrderState.FILLED,
            filled_shares=order.shares,
            arrival_price=order.arrival_price,
        )

    oms = OrderManagementSystem(broker=_StubBroker(_fill_at_slip), db_path=tmp_path / "tca.db")
    oms.submit_order(OrderRequest(symbol="THYAO", side="BUY", shares=100, price=100.0, arrival_price=100.0, execution_algo="VWAP", client_order_id="T-1"))
    oms.submit_order(OrderRequest(symbol="ASELS", side="SELL", shares=200, price=50.0, arrival_price=50.0, execution_algo="TWAP", client_order_id="T-2"))

    tca = oms.compute_tca_report()
    assert tca["total_orders"] == 2
    assert tca["orders_analyzed"] == 2
    assert tca["fill_rate_pct"] == 100.0
    assert tca["share_fill_rate_pct"] == 100.0
    assert tca["avg_implementation_shortfall_bps"] == pytest.approx(15.0, abs=0.1)
    assert tca["total_implementation_shortfall_try"] == pytest.approx(30.0, abs=0.5)
    assert "VWAP" in tca["by_algo"] and "TWAP" in tca["by_algo"]
    assert "THYAO" in tca["by_symbol"] and "ASELS" in tca["by_symbol"]

    # Verify persistence across fresh instance
    oms_reloaded = OrderManagementSystem(db_path=tmp_path / "tca.db")
    assert oms_reloaded.get_order("T-1")["state"] == "FILLED"


def test_api_oms_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIST_BOT_DISABLE_ENV_POSTGRES", "1")
    app = create_app(config=BotConfig(db_path=tmp_path / "api_oms.db"))
    client = TestClient(app)

    st = client.get("/api/oms/status")
    assert st.status_code == 200
    assert st.json()["kill_switch"]["active"] is False

    sub = client.post(
        "/api/oms/submit",
        json={
            "symbol": "THYAO",
            "side": "BUY",
            "shares": 100,
            "price": 250.0,
            "arrival_price": 250.0,
            "client_order_id": "API-ORD-1",
            "broker_mode": "paper",
        },
    )
    assert sub.status_code == 200
    assert sub.json()["accepted"] is True

    dup = client.post(
        "/api/oms/submit",
        json={
            "symbol": "THYAO",
            "side": "BUY",
            "shares": 100,
            "price": 250.0,
            "client_order_id": "API-ORD-1",
            "broker_mode": "paper",
        },
    )
    assert dup.status_code == 200
    assert dup.json()["duplicate"] is True

    detail = client.get("/api/oms/orders/API-ORD-1")
    assert detail.status_code == 200
    assert detail.json()["order"]["state"] == "FILLED"

    recon = client.post("/api/oms/reconcile", json={"broker_mode": "paper"})
    assert recon.status_code == 200
    assert recon.json()["in_sync"] is True

    tca = client.get("/api/oms/tca")
    assert tca.status_code == 200
    assert tca.json()["total_orders"] == 1

    ks_on = client.post("/api/oms/kill-switch", json={"active": True, "reason": "TEST"})
    assert ks_on.status_code == 200 and ks_on.json()["active"] is True

    blk = client.post(
        "/api/oms/submit",
        json={"symbol": "ASELS", "side": "BUY", "shares": 10, "price": 80.0, "client_order_id": "API-ORD-BLK"},
    )
    assert blk.status_code == 200 and blk.json()["blocked_by"] == "kill_switch"

    ks_off = client.post("/api/oms/kill-switch", json={"active": False})
    assert ks_off.status_code == 200 and ks_off.json()["active"] is False
