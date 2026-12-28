"""MatriksIQ & IdealData Local Bridge Adapters for BIST Real-Time Terminals (v2.0).

Both MatriksIQ (C# Algo) and iDeal (C# Sistem) run natively on Windows desktops.
These adapters bridge Python BIST Quant signals and orders atomically via:
  - MatriksIQ: Local JSON/HTTP bridge or watched signal queue folder (`MATRIKS_BRIDGE_DIR`)
  - iDeal: Atomic CSV/TXT order queue file watched by an iDeal C# script (`IDEAL_BRIDGE_DIR`)
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bist_bot.brokers.base import (
    BrokerAdapter,
    BrokerPosition,
    OrderReceipt,
    OrderRequest,
    OrderState,
)
from bist_bot.universe import normalize_symbol


def _safe_file_token(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(raw or ""))[:48]


class MatriksBridgeAdapter(BrokerAdapter):
    """Writes atomic JSON signal/order files for a MatriksIQ C# strategy listener."""

    def __init__(self, bridge_dir: Path | str | None = None) -> None:
        raw_dir = bridge_dir or os.getenv("MATRIKS_BRIDGE_DIR", "")
        self.bridge_dir = Path(raw_dir) if raw_dir else Path("bridge_outbox/matriks")
        self.configured = bool(raw_dir)

    def status_info(self) -> dict[str, Any]:
        return {
            "name": "matriks",
            "title": "MatriksIQ C# Köprü Adaptörü",
            "configured": self.configured,
            "bridge_dir": str(self.bridge_dir),
            "required_env": ["MATRIKS_BRIDGE_DIR"],
            "notes": (
                "Emir ve ATR Stop/TP paketlerini atomik JSON olarak MATRIKS_BRIDGE_DIR klasörüne yazar. "
                "MatriksIQ C# stratejisi bu klasörü FileSystemWatcher ile dinleyerek emri iletir."
            ),
        }

    def _read_account_state(self) -> dict[str, Any]:
        eq_file = self.bridge_dir / "account_state.json"
        if eq_file.exists():
            try:
                data = json.loads(eq_file.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}

    def get_account_equity(self) -> float:
        return float(self._read_account_state().get("equity_try", 0.0))

    def get_cash_balance(self) -> float:
        state = self._read_account_state()
        for key in ("cash_try", "cash", "available_cash"):
            if state.get(key) is not None:
                return float(state[key])
        return 0.0

    def get_positions(self) -> list[BrokerPosition]:
        pos_file = self.bridge_dir / "positions.json"
        rows: Any = []
        if pos_file.exists():
            try:
                rows = json.loads(pos_file.read_text(encoding="utf-8"))
            except Exception:
                rows = []
        else:
            rows = self._read_account_state().get("positions", [])
        if not isinstance(rows, list):
            return []
        out: list[BrokerPosition] = []
        for r in rows:
            if not isinstance(r, dict) or not r.get("symbol"):
                continue
            qty = int(float(r.get("shares") or r.get("quantity") or 0))
            if qty == 0:
                continue
            out.append(
                BrokerPosition(
                    symbol=normalize_symbol(str(r["symbol"])),
                    shares=qty,
                    avg_price=float(r.get("avg_price") or r.get("avg_entry") or 0.0),
                    market_price=float(r.get("market_price") or r.get("last_price") or 0.0),
                    broker="matriks_bridge",
                )
            )
        return out

    def cancel_order(
        self,
        broker_order_id: str,
        client_order_id: str = "",
        symbol: str = "",
    ) -> OrderReceipt:
        clean = normalize_symbol(symbol) if symbol else "UNKNOWN"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": "CANCEL",
            "broker_order_id": broker_order_id,
            "client_order_id": client_order_id,
            "symbol": clean,
        }
        tmp = self.bridge_dir / f".cancel_{ts}_{clean}.tmp"
        final = self.bridge_dir / f"cancel_{ts}_{clean}.json"
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(final)
        return OrderReceipt(
            accepted=True,
            broker="matriks_bridge",
            symbol=clean,
            side="",
            shares=0,
            executed_price=0.0,
            message=f"MatriksIQ iptal komutu oluşturuldu: {final.name}",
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
        status_file = self.bridge_dir / "order_status.json"
        if status_file.exists():
            try:
                data = json.loads(status_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    entry = data.get(client_order_id) or data.get(broker_order_id)
                    if isinstance(entry, dict):
                        return {
                            "broker": "matriks_bridge",
                            "broker_order_id": broker_order_id,
                            "client_order_id": client_order_id,
                            "symbol": normalize_symbol(symbol) if symbol else "",
                            "state": str(entry.get("state", OrderState.NEW.value)).upper(),
                            "filled_shares": int(entry.get("filled_shares", 0)),
                            "supported": True,
                        }
            except Exception:
                pass
        return {
            "broker": "matriks_bridge",
            "broker_order_id": broker_order_id,
            "client_order_id": client_order_id,
            "symbol": normalize_symbol(symbol) if symbol else "",
            "state": OrderState.NEW.value,
            "supported": True,
        }

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        clean = normalize_symbol(order.symbol)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        coid = str(order.client_order_id or "")
        arr_px = float(order.arrival_price if order.arrival_price is not None else order.price)
        suffix = f"_{_safe_file_token(coid)}" if coid else ""
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "client_order_id": coid,
            "symbol": clean,
            "side": order.side.upper(),
            "quantity": int(order.shares),
            "limit_price": round(order.price, 2),
            "arrival_price": round(arr_px, 2),
            "stop_loss": order.stop_loss,
            "tp1": order.tp1,
            "tp2": order.tp2,
            "note": order.note,
        }
        tmp = self.bridge_dir / f".order_{ts}_{clean}{suffix}.tmp"
        final = self.bridge_dir / f"order_{ts}_{clean}{suffix}.json"
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(final)
        return OrderReceipt(
            accepted=True,
            broker="matriks_bridge",
            symbol=clean,
            side=order.side.upper(),
            shares=order.shares,
            executed_price=order.price,
            message=f"MatriksIQ köprü emri oluşturuldu: {final.name}",
            client_order_id=coid,
            broker_order_id=final.stem,
            state=OrderState.NEW,
            filled_shares=0,
            arrival_price=arr_px,
        )


class IdealDataBridgeAdapter(BrokerAdapter):
    """Writes semicolon-delimited atomic command files for iDeal (IdealData) C# robots."""

    def __init__(self, bridge_dir: Path | str | None = None) -> None:
        raw_dir = bridge_dir or os.getenv("IDEAL_BRIDGE_DIR", "")
        self.bridge_dir = Path(raw_dir) if raw_dir else Path("bridge_outbox/idealdata")
        self.configured = bool(raw_dir)

    def status_info(self) -> dict[str, Any]:
        return {
            "name": "idealdata",
            "title": "iDeal (IdealData) Dosya Köprüsü",
            "configured": self.configured,
            "bridge_dir": str(self.bridge_dir),
            "required_env": ["IDEAL_BRIDGE_DIR"],
            "notes": (
                "IMKBH'<SEMBOL>;AL/SAT;LOT;FIYAT;STOP;TP1 formatında atomik komut dosyası yazar. "
                "iDeal robotu Sistem.DosyaOku ile okuyup RobotHisseAktif gönderir."
            ),
        }

    def _read_account_state(self) -> dict[str, Any]:
        eq_file = self.bridge_dir / "account_state.json"
        if eq_file.exists():
            try:
                data = json.loads(eq_file.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}

    def get_account_equity(self) -> float:
        return float(self._read_account_state().get("equity_try", 0.0))

    def get_cash_balance(self) -> float:
        state = self._read_account_state()
        for key in ("cash_try", "cash", "available_cash"):
            if state.get(key) is not None:
                return float(state[key])
        return 0.0

    def get_positions(self) -> list[BrokerPosition]:
        pos_json = self.bridge_dir / "positions.json"
        rows: list[dict[str, Any]] = []
        if pos_json.exists():
            try:
                loaded = json.loads(pos_json.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    rows = [r for r in loaded if isinstance(r, dict)]
            except Exception:
                rows = []
        else:
            pos_txt = self.bridge_dir / "positions.txt"
            if pos_txt.exists():
                for raw_line in pos_txt.read_text(encoding="utf-8").splitlines():
                    parts = [p.strip() for p in raw_line.split(";") if p.strip()]
                    if len(parts) >= 2:
                        sym = parts[0].replace("IMKBH'", "")
                        rows.append(
                            {
                                "symbol": sym,
                                "shares": int(float(parts[1])),
                                "avg_price": float(parts[2]) if len(parts) > 2 else 0.0,
                                "market_price": float(parts[3]) if len(parts) > 3 else 0.0,
                            }
                        )
        out: list[BrokerPosition] = []
        for r in rows:
            if not r.get("symbol"):
                continue
            qty = int(float(r.get("shares") or r.get("quantity") or 0))
            if qty == 0:
                continue
            out.append(
                BrokerPosition(
                    symbol=normalize_symbol(str(r["symbol"])),
                    shares=qty,
                    avg_price=float(r.get("avg_price") or r.get("avg_entry") or 0.0),
                    market_price=float(r.get("market_price") or r.get("last_price") or 0.0),
                    broker="idealdata_bridge",
                )
            )
        return out

    def cancel_order(
        self,
        broker_order_id: str,
        client_order_id: str = "",
        symbol: str = "",
    ) -> OrderReceipt:
        clean = normalize_symbol(symbol) if symbol else "UNKNOWN"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        line = f"IMKBH'{clean};IPTAL;0;0.00;{broker_order_id};{client_order_id}\n"
        tmp = self.bridge_dir / f".ideal_cancel_{ts}_{clean}.tmp"
        final = self.bridge_dir / f"ideal_cancel_{ts}_{clean}.txt"
        tmp.write_text(line, encoding="utf-8")
        tmp.replace(final)
        return OrderReceipt(
            accepted=True,
            broker="idealdata_bridge",
            symbol=clean,
            side="",
            shares=0,
            executed_price=0.0,
            message=f"iDeal iptal komutu yazıldı: {final.name}",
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
            "broker": "idealdata_bridge",
            "broker_order_id": broker_order_id,
            "client_order_id": client_order_id,
            "symbol": normalize_symbol(symbol) if symbol else "",
            "state": OrderState.NEW.value,
            "supported": True,
        }

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        clean = normalize_symbol(order.symbol)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        coid = str(order.client_order_id or "")
        arr_px = float(order.arrival_price if order.arrival_price is not None else order.price)
        suffix = f"_{_safe_file_token(coid)}" if coid else ""
        yon = "AL" if order.side.upper() == "BUY" else "SAT"
        line = (
            f"IMKBH'{clean};{yon};{int(order.shares)};{order.price:.2f};"
            f"{order.stop_loss or 0:.2f};{order.tp1 or 0:.2f}"
            f"{'|' + coid if coid else ''}\n"
        )
        tmp = self.bridge_dir / f".ideal_{ts}_{clean}{suffix}.tmp"
        final = self.bridge_dir / f"ideal_{ts}_{clean}{suffix}.txt"
        tmp.write_text(line, encoding="utf-8")
        tmp.replace(final)
        return OrderReceipt(
            accepted=True,
            broker="idealdata_bridge",
            symbol=clean,
            side=order.side.upper(),
            shares=order.shares,
            executed_price=order.price,
            message=f"iDeal köprü komutu yazıldı: {final.name}",
            client_order_id=coid,
            broker_order_id=final.stem,
            state=OrderState.NEW,
            filled_shares=0,
            arrival_price=arr_px,
        )
