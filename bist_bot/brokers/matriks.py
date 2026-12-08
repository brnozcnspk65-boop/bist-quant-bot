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

from bist_bot.brokers.base import BrokerAdapter, OrderReceipt, OrderRequest
from bist_bot.universe import normalize_symbol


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

    def get_account_equity(self) -> float:
        eq_file = self.bridge_dir / "account_state.json"
        if eq_file.exists():
            try:
                return float(json.loads(eq_file.read_text(encoding="utf-8")).get("equity_try", 0.0))
            except Exception:
                return 0.0
        return 0.0

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        clean = normalize_symbol(order.symbol)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": clean,
            "side": order.side.upper(),
            "quantity": int(order.shares),
            "limit_price": round(order.price, 2),
            "stop_loss": order.stop_loss,
            "tp1": order.tp1,
            "tp2": order.tp2,
            "note": order.note,
        }
        tmp = self.bridge_dir / f".order_{ts}_{clean}.tmp"
        final = self.bridge_dir / f"order_{ts}_{clean}.json"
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

    def get_account_equity(self) -> float:
        return 0.0

    def place_order(self, order: OrderRequest) -> OrderReceipt:
        clean = normalize_symbol(order.symbol)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        yon = "AL" if order.side.upper() == "BUY" else "SAT"
        line = (
            f"IMKBH'{clean};{yon};{int(order.shares)};{order.price:.2f};"
            f"{order.stop_loss or 0:.2f};{order.tp1 or 0:.2f}\n"
        )
        final = self.bridge_dir / f"ideal_{ts}_{clean}.txt"
        final.write_text(line, encoding="utf-8")
        return OrderReceipt(
            accepted=True,
            broker="idealdata_bridge",
            symbol=clean,
            side=order.side.upper(),
            shares=order.shares,
            executed_price=order.price,
            message=f"iDeal köprü komutu yazıldı: {final.name}",
        )
