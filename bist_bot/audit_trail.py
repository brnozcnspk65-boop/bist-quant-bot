"""Immutable SHA-256 Hash-Chained Audit Trail Store (EPIC-22).

Append-only decision ledger persisted via UnifiedDB (SQLite/PostgreSQL compatible,
cold-start safe). Every event links `prev_hash -> event_hash` using canonical JSON
serialization so any row tampering, deletion, or reordering is detected by `verify_chain()`.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.db import UnifiedDB

GENESIS_HASH = "0" * 64


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _fmt_price(price: float | None) -> str:
    if price is None:
        return ""
    return f"{float(price):.6f}"


def _fmt_ts(ts: float) -> str:
    return f"{float(ts):.4f}"


def compute_event_hash(
    *,
    seq: int,
    event_id: str,
    event_type: str,
    symbol: str,
    actor: str,
    price: float | None,
    weights_json: str,
    attribution_json: str,
    rationale: str,
    metadata_json: str,
    created_at: float,
    prev_hash: str,
) -> str:
    """Compute deterministic SHA-256 hash over canonical event fields and prev_hash."""
    preimage = _canonical_json(
        {
            "seq": int(seq),
            "event_id": str(event_id),
            "event_type": str(event_type),
            "symbol": str(symbol),
            "actor": str(actor),
            "price": _fmt_price(price),
            "weights_json": str(weights_json),
            "attribution_json": str(attribution_json),
            "rationale": str(rationale),
            "metadata_json": str(metadata_json),
            "created_at": _fmt_ts(created_at),
            "prev_hash": str(prev_hash),
        }
    )
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


class AuditTrailStore:
    """Append-only SHA-256 hash-chained decision audit store backed by UnifiedDB."""

    def __init__(self, db_path: Path | None = None, config: BotConfig | None = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        use_pg = db_path is None
        self.db = UnifiedDB(self.db_path, use_env_postgres=use_pg)
        self._lock = threading.RLock()
        self._schema_ready = False
        self._ensure_schema()

    def _ensure_schema(self) -> bool:
        if self._schema_ready:
            return True
        try:
            self.db.execute_script(
                [
                    """
                    CREATE TABLE IF NOT EXISTS audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        seq INTEGER NOT NULL,
                        event_id TEXT NOT NULL UNIQUE,
                        event_type TEXT NOT NULL,
                        symbol TEXT DEFAULT '',
                        actor TEXT NOT NULL DEFAULT 'system',
                        price REAL,
                        weights_json TEXT DEFAULT '{}',
                        attribution_json TEXT DEFAULT '{}',
                        rationale TEXT DEFAULT '',
                        metadata_json TEXT DEFAULT '{}',
                        created_at REAL NOT NULL,
                        prev_hash TEXT NOT NULL,
                        event_hash TEXT NOT NULL
                    )
                    """
                ]
            )
            try:
                self.db.execute("CREATE INDEX IF NOT EXISTS idx_audit_events_seq ON audit_events(seq)")
                self.db.execute("CREATE INDEX IF NOT EXISTS idx_audit_events_type ON audit_events(event_type)")
                self.db.execute("CREATE INDEX IF NOT EXISTS idx_audit_events_symbol ON audit_events(symbol)")
            except Exception:
                pass
            self._schema_ready = True
            return True
        except Exception:
            return False

    def record_event(
        self,
        event_type: str,
        symbol: str = "",
        actor: str = "system",
        price: float | None = None,
        weights: dict[str, Any] | None = None,
        attribution_summary: dict[str, Any] | None = None,
        rationale: str = "",
        metadata: dict[str, Any] | None = None,
        created_at: float | None = None,
    ) -> dict[str, Any]:
        """Append a new immutable, SHA-256 hash-chained decision event."""
        ev_type = str(event_type or "SYSTEM").strip().upper()
        sym = str(symbol or "").strip().upper()
        act = str(actor or "system").strip()
        px = round(float(price), 6) if price is not None else None
        weights_json = _canonical_json(weights if isinstance(weights, dict) else {})
        attr_json = _canonical_json(attribution_summary if isinstance(attribution_summary, dict) else {})
        meta_json = _canonical_json(metadata if isinstance(metadata, dict) else {})
        rat = str(rationale or "").strip()[:500]
        ts = round(float(created_at if created_at is not None else time.time()), 4)
        event_id = uuid.uuid4().hex

        with self._lock:
            if not self._ensure_schema():
                return {
                    "persisted": False,
                    "event_id": event_id,
                    "event_type": ev_type,
                    "symbol": sym,
                    "actor": act,
                    "price": px,
                    "rationale": rat,
                    "created_at": ts,
                    "prev_hash": GENESIS_HASH,
                    "event_hash": "",
                }
            head = self.db.fetchone("SELECT seq, event_hash FROM audit_events ORDER BY seq DESC, id DESC LIMIT 1")
            seq = int(head["seq"]) + 1 if head else 1
            prev_hash = str(head["event_hash"]) if head else GENESIS_HASH
            ev_hash = compute_event_hash(
                seq=seq,
                event_id=event_id,
                event_type=ev_type,
                symbol=sym,
                actor=act,
                price=px,
                weights_json=weights_json,
                attribution_json=attr_json,
                rationale=rat,
                metadata_json=meta_json,
                created_at=ts,
                prev_hash=prev_hash,
            )
            self.db.execute(
                """
                INSERT INTO audit_events
                (seq, event_id, event_type, symbol, actor, price, weights_json, attribution_json,
                 rationale, metadata_json, created_at, prev_hash, event_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq,
                    event_id,
                    ev_type,
                    sym,
                    act,
                    px,
                    weights_json,
                    attr_json,
                    rat,
                    meta_json,
                    ts,
                    prev_hash,
                    ev_hash,
                ),
            )
            return {
                "persisted": True,
                "seq": seq,
                "event_id": event_id,
                "event_type": ev_type,
                "symbol": sym,
                "actor": act,
                "price": px,
                "weights": json.loads(weights_json),
                "attribution_summary": json.loads(attr_json),
                "rationale": rat,
                "metadata": json.loads(meta_json),
                "created_at": ts,
                "created_at_str": datetime.fromtimestamp(ts, ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S TRT"),
                "prev_hash": prev_hash,
                "event_hash": ev_hash,
            }

    @staticmethod
    def _hydrate_row(row: dict[str, Any]) -> dict[str, Any]:
        def _load(raw: Any) -> dict[str, Any]:
            if isinstance(raw, dict):
                return raw
            try:
                parsed = json.loads(str(raw or "{}"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        ts = float(row.get("created_at") or 0.0)
        return {
            "id": row.get("id"),
            "seq": int(row.get("seq") or 0),
            "event_id": str(row.get("event_id") or ""),
            "event_type": str(row.get("event_type") or ""),
            "symbol": str(row.get("symbol") or ""),
            "actor": str(row.get("actor") or ""),
            "price": float(row["price"]) if row.get("price") is not None else None,
            "weights": _load(row.get("weights_json")),
            "attribution_summary": _load(row.get("attribution_json")),
            "rationale": str(row.get("rationale") or ""),
            "metadata": _load(row.get("metadata_json")),
            "created_at": ts,
            "created_at_str": datetime.fromtimestamp(ts, ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S TRT") if ts else "",
            "prev_hash": str(row.get("prev_hash") or ""),
            "event_hash": str(row.get("event_hash") or ""),
        }

    def list_events(
        self,
        limit: int = 100,
        event_type: str | None = None,
        symbol: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if not self._ensure_schema():
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if event_type and str(event_type).strip():
            clauses.append("event_type = ?")
            params.append(str(event_type).strip().upper())
        if symbol and str(symbol).strip():
            clauses.append("symbol = ?")
            params.append(str(symbol).strip().upper())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        eff_limit = max(1, min(1000, int(limit)))
        eff_offset = max(0, int(offset))
        try:
            rows = self.db.fetchall(
                f"SELECT * FROM audit_events {where} ORDER BY seq DESC, id DESC LIMIT ? OFFSET ?",
                (*params, eff_limit, eff_offset),
            )
        except Exception:
            return []
        return [self._hydrate_row(r) for r in rows]

    def count_events(self, event_type: str | None = None, symbol: str | None = None) -> int:
        if not self._ensure_schema():
            return 0
        clauses: list[str] = []
        params: list[Any] = []
        if event_type and str(event_type).strip():
            clauses.append("event_type = ?")
            params.append(str(event_type).strip().upper())
        if symbol and str(symbol).strip():
            clauses.append("symbol = ?")
            params.append(str(symbol).strip().upper())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        try:
            row = self.db.fetchone(f"SELECT COUNT(*) AS cnt FROM audit_events {where}", params)
            return int((row or {}).get("cnt") or 0)
        except Exception:
            return 0

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        if not self._ensure_schema():
            return None
        try:
            row = self.db.fetchone("SELECT * FROM audit_events WHERE event_id = ?", (str(event_id).strip(),))
        except Exception:
            return None
        return self._hydrate_row(row) if row else None

    def verify_chain(self, limit: int | None = None) -> dict[str, Any]:
        """Verify full SHA-256 prev_hash -> event_hash integrity and detect any tampering."""
        now_str = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M:%S TRT")
        if not self._ensure_schema():
            return {
                "valid": False,
                "checked_count": 0,
                "total_count": 0,
                "genesis_hash": GENESIS_HASH,
                "head_hash": GENESIS_HASH,
                "broken_at_seq": None,
                "broken_event_id": None,
                "errors": [{"reason": "schema_unavailable"}],
                "verified_at": now_str,
            }
        total = self.count_events()
        sql = "SELECT * FROM audit_events ORDER BY seq ASC, id ASC"
        params: tuple[Any, ...] = ()
        if limit is not None and int(limit) > 0:
            sql += " LIMIT ?"
            params = (int(limit),)
        try:
            rows = self.db.fetchall(sql, params)
        except Exception as exc:
            return {
                "valid": False,
                "checked_count": 0,
                "total_count": total,
                "genesis_hash": GENESIS_HASH,
                "head_hash": GENESIS_HASH,
                "broken_at_seq": None,
                "broken_event_id": None,
                "errors": [{"reason": f"query_error: {exc}"}],
                "verified_at": now_str,
            }

        errors: list[dict[str, Any]] = []
        expected_prev = GENESIS_HASH
        expected_seq = 1
        head_hash = GENESIS_HASH

        for row in rows:
            r_seq = int(row.get("seq") or 0)
            r_id = str(row.get("event_id") or "")
            r_prev = str(row.get("prev_hash") or "")
            r_hash = str(row.get("event_hash") or "")
            if r_seq != expected_seq:
                errors.append(
                    {
                        "seq": r_seq,
                        "event_id": r_id,
                        "reason": "sequence_gap_or_reorder",
                        "expected_seq": expected_seq,
                    }
                )
            if r_prev != expected_prev:
                errors.append(
                    {
                        "seq": r_seq,
                        "event_id": r_id,
                        "reason": "prev_hash_mismatch",
                        "expected_prev_hash": expected_prev,
                        "actual_prev_hash": r_prev,
                    }
                )
            recomputed = compute_event_hash(
                seq=r_seq,
                event_id=r_id,
                event_type=str(row.get("event_type") or ""),
                symbol=str(row.get("symbol") or ""),
                actor=str(row.get("actor") or ""),
                price=float(row["price"]) if row.get("price") is not None else None,
                weights_json=str(row.get("weights_json") or "{}"),
                attribution_json=str(row.get("attribution_json") or "{}"),
                rationale=str(row.get("rationale") or ""),
                metadata_json=str(row.get("metadata_json") or "{}"),
                created_at=float(row.get("created_at") or 0.0),
                prev_hash=r_prev,
            )
            if recomputed != r_hash:
                errors.append(
                    {
                        "seq": r_seq,
                        "event_id": r_id,
                        "reason": "event_hash_mismatch",
                        "expected_hash": recomputed,
                        "actual_hash": r_hash,
                    }
                )
            expected_prev = r_hash
            head_hash = r_hash
            expected_seq = r_seq + 1

        first_err = errors[0] if errors else None
        return {
            "valid": len(errors) == 0,
            "checked_count": len(rows),
            "total_count": total,
            "genesis_hash": GENESIS_HASH,
            "head_hash": head_hash,
            "broken_at_seq": first_err.get("seq") if first_err else None,
            "broken_event_id": first_err.get("event_id") if first_err else None,
            "errors": errors,
            "verified_at": now_str,
        }
