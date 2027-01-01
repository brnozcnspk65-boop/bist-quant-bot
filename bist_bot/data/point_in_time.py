"""Bi-temporal Point-in-Time (PIT) Engine for BIST (v2.0).

Prevents look-ahead bias and survivorship bias in backtests with:
- Bi-temporal universe membership (listing, delisting, index rotation)
- Bi-temporal fundamentals with effective_date, disclosed_at, ingested_at & restatement versioning
- Corporate actions normalization (SPLIT, BONUS, DIVIDEND, RIGHTS)
- SQLite & PostgreSQL compatibility via UnifiedDB
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd

from bist_bot.db import UnifiedDB
from bist_bot.universe import normalize_symbol


_ACTION_ALIASES: dict[str, str] = {
    "SPLIT": "SPLIT",
    "BOLUNME": "SPLIT",
    "REVERSE_SPLIT": "SPLIT",
    "BONUS": "BONUS",
    "BEDELSIZ": "BONUS",
    "DIVIDEND": "DIVIDEND",
    "TEMETTU": "DIVIDEND",
    "CASH_DIVIDEND": "DIVIDEND",
    "RIGHTS": "RIGHTS",
    "BEDELLI": "RIGHTS",
    "RIGHTS_ISSUE": "RIGHTS",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_date(value: str | None) -> str:
    if not value:
        return ""
    return str(value).strip()[:10]


def _norm_action_type(action_type: str) -> str:
    key = str(action_type or "SPLIT").strip().upper().replace(" ", "_")
    return _ACTION_ALIASES.get(key, key)


@dataclass
class PITAdjustment:
    symbol: str
    ex_date: str
    ratio: float
    action_type: str
    amount: float = 0.0
    subscription_price: float = 0.0
    disclosed_at: str = ""
    ingested_at: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PITManager:
    """Manages bi-temporal universe membership, fundamentals, and corporate action adjustments."""

    def __init__(self, db_path: str | Path | UnifiedDB, use_env_postgres: bool = False) -> None:
        if isinstance(db_path, UnifiedDB):
            self.db = db_path
            self.db_path = str(db_path.sqlite_path)
        else:
            self.db_path = str(db_path)
            self.db = UnifiedDB(Path(self.db_path), use_env_postgres=use_env_postgres)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.db.init_pit_schema()

    def record_universe_membership(
        self,
        symbol: str,
        index_name: str,
        entry_date: str,
        exit_date: str | None = None,
        is_delisted: bool = False,
        delisted_date: str | None = None,
        disclosed_at: str | None = None,
        ingested_at: str | None = None,
    ) -> None:
        """Store a bi-temporal index membership record including delisted status."""
        clean = normalize_symbol(symbol)
        idx = str(index_name or "BIST100").strip().upper()
        e_date = _norm_date(entry_date)
        x_date = _norm_date(exit_date) if exit_date else None
        d_date = _norm_date(delisted_date) if delisted_date else (x_date if is_delisted else None)
        disc = str(disclosed_at).strip() if disclosed_at else e_date
        ing = str(ingested_at).strip() if ingested_at else _utc_now_iso()
        del_flag = 1 if is_delisted else 0

        self.db.execute(
            "DELETE FROM pit_universe_membership WHERE UPPER(symbol) = ? AND UPPER(index_name) = ? AND entry_date = ?",
            (clean, idx, e_date),
        )
        self.db.execute(
            "INSERT INTO pit_universe_membership (symbol, index_name, entry_date, exit_date, is_delisted, delisted_date, disclosed_at, ingested_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (clean, idx, e_date, x_date, del_flag, d_date, disc, ing),
        )
        self.db.execute(
            "DELETE FROM pit_universe_history WHERE UPPER(symbol) = ? AND UPPER(index_name) = ? AND entry_date = ?",
            (clean, idx, e_date),
        )
        self.db.execute(
            "INSERT INTO pit_universe_history (symbol, index_name, entry_date, exit_date, disclosed_at) VALUES (?, ?, ?, ?, ?)",
            (clean, idx, e_date, x_date, disc),
        )

    def get_universe_at(
        self,
        as_of: str,
        index_name: str = "BIST100",
        include_delisted: bool = True,
    ) -> List[str]:
        """Return symbols that were members of the index on 'as_of' date (no look-ahead)."""
        as_of_date = _norm_date(as_of)
        idx = str(index_name or "BIST100").strip().upper()
        seen: dict[str, dict[str, Any]] = {}

        try:
            rows_mem = self.db.fetchall(
                "SELECT symbol, is_delisted, delisted_date FROM pit_universe_membership "
                "WHERE UPPER(index_name) = ? AND entry_date <= ? "
                "AND (exit_date IS NULL OR exit_date = '' OR exit_date > ?) "
                "AND (disclosed_at IS NULL OR disclosed_at = '' OR substr(disclosed_at, 1, 10) <= ?)",
                (idx, as_of_date, as_of_date, as_of_date),
            )
            for r in rows_mem:
                sym = normalize_symbol(str(r["symbol"]))
                seen[sym] = {
                    "is_delisted": bool(r.get("is_delisted")),
                    "delisted_date": _norm_date(r.get("delisted_date")),
                }
        except Exception:
            pass

        try:
            rows_hist = self.db.fetchall(
                "SELECT symbol FROM pit_universe_history "
                "WHERE UPPER(index_name) = ? AND entry_date <= ? "
                "AND (exit_date IS NULL OR exit_date = '' OR exit_date > ?) "
                "AND (disclosed_at IS NULL OR disclosed_at = '' OR substr(disclosed_at, 1, 10) <= ?)",
                (idx, as_of_date, as_of_date, as_of_date),
            )
            for r in rows_hist:
                sym = normalize_symbol(str(r["symbol"]))
                if sym not in seen:
                    seen[sym] = {"is_delisted": False, "delisted_date": ""}
        except Exception:
            pass

        out: list[str] = []
        for sym, meta in seen.items():
            if not include_delisted and meta["is_delisted"]:
                d_date = meta["delisted_date"]
                if not d_date or d_date <= as_of_date:
                    continue
            out.append(sym)
        return sorted(out)

    def get_delisted_symbols_at(self, as_of: str, index_name: str | None = None) -> List[str]:
        """Return symbols marked delisted as of 'as_of'."""
        as_of_date = _norm_date(as_of)
        try:
            if index_name:
                idx = str(index_name).strip().upper()
                rows = self.db.fetchall(
                    "SELECT DISTINCT symbol FROM pit_universe_membership "
                    "WHERE UPPER(index_name) = ? AND is_delisted = 1 "
                    "AND (delisted_date IS NULL OR delisted_date = '' OR delisted_date <= ?) "
                    "AND (disclosed_at IS NULL OR disclosed_at = '' OR substr(disclosed_at, 1, 10) <= ?)",
                    (idx, as_of_date, as_of_date),
                )
            else:
                rows = self.db.fetchall(
                    "SELECT DISTINCT symbol FROM pit_universe_membership "
                    "WHERE is_delisted = 1 "
                    "AND (delisted_date IS NULL OR delisted_date = '' OR delisted_date <= ?) "
                    "AND (disclosed_at IS NULL OR disclosed_at = '' OR substr(disclosed_at, 1, 10) <= ?)",
                    (as_of_date, as_of_date),
                )
            return sorted({normalize_symbol(str(r["symbol"])) for r in rows})
        except Exception:
            return []

    def is_delisted_at(self, symbol: str, as_of: str) -> bool:
        clean = normalize_symbol(symbol)
        return clean in set(self.get_delisted_symbols_at(as_of))

    def record_corporate_action(
        self,
        symbol: str,
        ex_date: str,
        action_type: str,
        ratio: float = 1.0,
        amount: float = 0.0,
        disclosed_at: str | None = None,
        subscription_price: float = 0.0,
        ingested_at: str | None = None,
        notes: str = "",
    ) -> None:
        """Record a corporate action (SPLIT, BONUS, DIVIDEND, RIGHTS) bi-temporally."""
        clean = normalize_symbol(symbol)
        ex_d = _norm_date(ex_date)
        act = _norm_action_type(action_type)
        disc = str(disclosed_at).strip() if disclosed_at else ex_d
        ing = str(ingested_at).strip() if ingested_at else _utc_now_iso()
        r_val = float(ratio) if ratio is not None else 1.0
        a_val = float(amount) if amount is not None else 0.0
        s_val = float(subscription_price) if subscription_price is not None else 0.0

        self.db.execute(
            "DELETE FROM pit_corporate_actions WHERE UPPER(symbol) = ? AND ex_date = ? AND action_type = ?",
            (clean, ex_d, act),
        )
        self.db.execute(
            "INSERT INTO pit_corporate_actions (symbol, ex_date, action_type, ratio, amount, subscription_price, disclosed_at, ingested_at, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (clean, ex_d, act, r_val, a_val, s_val, disc, ing, str(notes or "")),
        )
        self.db.execute(
            "DELETE FROM corporate_actions WHERE UPPER(symbol) = ? AND ex_date = ? AND action_type = ?",
            (clean, ex_d, act),
        )
        self.db.execute(
            "INSERT INTO corporate_actions (symbol, ex_date, action_type, ratio, amount, disclosed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (clean, ex_d, act, r_val, a_val, disc),
        )

    def get_corporate_actions(self, symbol: str, as_of: str | None = None) -> list[dict[str, Any]]:
        """Fetch corporate actions for a symbol visible at 'as_of'."""
        clean = normalize_symbol(symbol)
        as_of_date = _norm_date(as_of) if as_of else ""
        merged: dict[tuple[str, str], dict[str, Any]] = {}

        try:
            if as_of_date:
                rows = self.db.fetchall(
                    "SELECT symbol, ex_date, action_type, ratio, amount, subscription_price, disclosed_at, ingested_at, notes "
                    "FROM pit_corporate_actions WHERE UPPER(symbol) = ? AND ex_date <= ? "
                    "AND (disclosed_at IS NULL OR disclosed_at = '' OR substr(disclosed_at, 1, 10) <= ?) "
                    "ORDER BY ex_date ASC",
                    (clean, as_of_date, as_of_date),
                )
            else:
                rows = self.db.fetchall(
                    "SELECT symbol, ex_date, action_type, ratio, amount, subscription_price, disclosed_at, ingested_at, notes "
                    "FROM pit_corporate_actions WHERE UPPER(symbol) = ? ORDER BY ex_date ASC",
                    (clean,),
                )
            for r in rows:
                k = (str(r["ex_date"]), _norm_action_type(str(r["action_type"])))
                merged[k] = dict(r)
        except Exception:
            pass

        try:
            if as_of_date:
                rows_leg = self.db.fetchall(
                    "SELECT symbol, ex_date, action_type, ratio, amount, disclosed_at "
                    "FROM corporate_actions WHERE UPPER(symbol) = ? AND ex_date <= ? "
                    "AND (disclosed_at IS NULL OR disclosed_at = '' OR substr(disclosed_at, 1, 10) <= ?) "
                    "ORDER BY ex_date ASC",
                    (clean, as_of_date, as_of_date),
                )
            else:
                rows_leg = self.db.fetchall(
                    "SELECT symbol, ex_date, action_type, ratio, amount, disclosed_at "
                    "FROM corporate_actions WHERE UPPER(symbol) = ? ORDER BY ex_date ASC",
                    (clean,),
                )
            for r in rows_leg:
                k = (str(r["ex_date"]), _norm_action_type(str(r["action_type"])))
                if k not in merged:
                    item = dict(r)
                    item.setdefault("subscription_price", 0.0)
                    item.setdefault("ingested_at", "")
                    item.setdefault("notes", "")
                    merged[k] = item
        except Exception:
            pass

        return sorted(merged.values(), key=lambda x: (str(x.get("ex_date", "")), str(x.get("action_type", "")))) 

    def apply_pit_adjustments_with_meta(
        self,
        df: pd.DataFrame,
        symbol: str,
        as_of: str,
        adjusted: bool = True,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        """Truncate series to 'as_of' and optionally apply corporate action factors known at 'as_of'."""
        if df is None or df.empty:
            return (df.copy() if df is not None else pd.DataFrame()), []

        out = df.copy()
        as_of_date = _norm_date(as_of)
        if as_of_date:
            if isinstance(out.index, pd.DatetimeIndex):
                idx_dates = out.index.strftime("%Y-%m-%d")
                out = out.loc[idx_dates <= as_of_date].copy()
            else:
                idx_dates = pd.Index([str(x)[:10] for x in out.index])
                out = out.loc[idx_dates <= as_of_date].copy()

        if not adjusted or out.empty:
            return out, []

        actions = self.get_corporate_actions(symbol, as_of=as_of_date)
        if not actions:
            return out, []

        if isinstance(out.index, pd.DatetimeIndex):
            bar_dates = pd.Series(out.index.strftime("%Y-%m-%d"), index=out.index)
        else:
            bar_dates = pd.Series([str(x)[:10] for x in out.index], index=out.index)

        price_cols = [c for c in ("Open", "High", "Low", "Close") if c in out.columns]
        has_vol = "Volume" in out.columns
        for c in price_cols:
            out[c] = out[c].astype(float)
        if has_vol:
            out["Volume"] = out["Volume"].astype(float)

        applied_meta: list[dict[str, Any]] = []
        for act in sorted(actions, key=lambda a: str(a.get("ex_date", "")), reverse=True):
            ex_d = _norm_date(str(act.get("ex_date", "")))
            if not ex_d:
                continue
            mask = bar_dates < ex_d
            if not bool(mask.any()):
                continue

            act_type = _norm_action_type(str(act.get("action_type", "SPLIT")))
            ratio = float(act.get("ratio") or 1.0)
            amount = float(act.get("amount") or 0.0)
            sub_price = float(act.get("subscription_price") or 0.0)

            price_factor = 1.0
            vol_factor = 1.0

            if act_type in ("SPLIT", "BONUS"):
                if ratio > 0 and abs(ratio - 1.0) > 1e-9:
                    price_factor = 1.0 / ratio
                    vol_factor = ratio
            elif act_type == "DIVIDEND":
                if amount > 0 and "Close" in out.columns:
                    pre_closes = out.loc[mask, "Close"]
                    pre_close = float(pre_closes.iloc[-1]) if not pre_closes.empty else 0.0
                    if pre_close > amount and pre_close > 0:
                        price_factor = max(0.01, (pre_close - amount) / pre_close)
                elif 0.0 < ratio < 1.0:
                    price_factor = ratio
            elif act_type == "RIGHTS":
                if ratio > 1.0 and "Close" in out.columns:
                    pre_closes = out.loc[mask, "Close"]
                    pre_close = float(pre_closes.iloc[-1]) if not pre_closes.empty else 0.0
                    if pre_close > 0:
                        r_new = ratio - 1.0
                        terp = (pre_close + r_new * max(0.0, sub_price)) / (1.0 + r_new)
                        price_factor = max(0.01, terp / pre_close)
                        vol_factor = 1.0 / price_factor
                elif ratio > 0 and abs(ratio - 1.0) > 1e-9:
                    price_factor = 1.0 / ratio
                    vol_factor = ratio

            if abs(price_factor - 1.0) > 1e-9 or abs(vol_factor - 1.0) > 1e-9:
                for c in price_cols:
                    out.loc[mask, c] = out.loc[mask, c] * price_factor
                if has_vol and abs(vol_factor - 1.0) > 1e-9:
                    out.loc[mask, "Volume"] = out.loc[mask, "Volume"] * vol_factor
                applied_meta.append({
                    "ex_date": ex_d,
                    "action_type": act_type,
                    "ratio": round(ratio, 6),
                    "amount": round(amount, 6),
                    "price_factor": round(price_factor, 6),
                    "vol_factor": round(vol_factor, 6),
                    "disclosed_at": str(act.get("disclosed_at") or ex_d),
                })

        return out, applied_meta

    def apply_pit_adjustments(
        self,
        df: pd.DataFrame,
        symbol: str,
        as_of: str,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        """Adjust price series for corporate actions known up to 'as_of'."""
        adjusted_df, _ = self.apply_pit_adjustments_with_meta(df, symbol, as_of=as_of, adjusted=adjusted)
        return adjusted_df

    def record_fundamental_snapshot(
        self,
        symbol: str,
        effective_date: str,
        disclosed_at: str,
        payload: dict[str, Any],
        ingested_at: str | None = None,
        restatement_version: int | None = None,
    ) -> int:
        """Store a bi-temporal fundamental snapshot with restatement versioning."""
        clean = normalize_symbol(symbol)
        eff_d = _norm_date(effective_date)
        disc = str(disclosed_at).strip()
        ing = str(ingested_at).strip() if ingested_at else _utc_now_iso()
        payload_json = json.dumps(payload, ensure_ascii=False)

        if restatement_version is None:
            row = self.db.fetchone(
                "SELECT COALESCE(MAX(restatement_version), 0) AS max_v FROM pit_fundamental_revisions WHERE UPPER(symbol) = ? AND effective_date = ?",
                (clean, eff_d),
            )
            ver = int((row or {}).get("max_v") or 0) + 1
        else:
            ver = max(1, int(restatement_version))

        self.db.execute(
            "DELETE FROM pit_fundamental_revisions WHERE UPPER(symbol) = ? AND effective_date = ? AND disclosed_at = ? AND restatement_version = ?",
            (clean, eff_d, disc, ver),
        )
        self.db.execute(
            "INSERT INTO pit_fundamental_revisions (symbol, effective_date, disclosed_at, ingested_at, restatement_version, payload) VALUES (?, ?, ?, ?, ?, ?)",
            (clean, eff_d, disc, ing, ver, payload_json),
        )

        try:
            self.db.execute(
                "DELETE FROM pit_fundamentals WHERE UPPER(symbol) = ? AND effective_date = ? AND disclosed_at = ?",
                (clean, eff_d, disc),
            )
            self.db.execute(
                "INSERT INTO pit_fundamentals (symbol, effective_date, disclosed_at, payload) VALUES (?, ?, ?, ?)",
                (clean, eff_d, disc, payload_json),
            )
        except Exception:
            pass
        return ver

    def get_fundamental_record_at(
        self,
        symbol: str,
        as_of: str,
        effective_date: str | None = None,
    ) -> dict[str, Any] | None:
        """Return latest valid fundamental revision known at 'as_of' (disclosed_at <= as_of)."""
        clean = normalize_symbol(symbol)
        as_of_date = _norm_date(as_of)
        eff_cap = _norm_date(effective_date) if effective_date else as_of_date

        try:
            row = self.db.fetchone(
                "SELECT symbol, effective_date, disclosed_at, ingested_at, restatement_version, payload "
                "FROM pit_fundamental_revisions "
                "WHERE UPPER(symbol) = ? AND effective_date <= ? AND substr(disclosed_at, 1, 10) <= ? "
                "ORDER BY effective_date DESC, substr(disclosed_at, 1, 10) DESC, disclosed_at DESC, restatement_version DESC LIMIT 1",
                (clean, eff_cap, as_of_date),
            )
            if row:
                return {
                    "symbol": clean,
                    "effective_date": row["effective_date"],
                    "disclosed_at": row["disclosed_at"],
                    "ingested_at": row.get("ingested_at") or "",
                    "restatement_version": int(row.get("restatement_version") or 1),
                    "payload": json.loads(row["payload"]) if isinstance(row["payload"], str) else dict(row["payload"]),
                }
        except Exception:
            pass

        try:
            row_leg = self.db.fetchone(
                "SELECT symbol, effective_date, disclosed_at, payload "
                "FROM pit_fundamentals "
                "WHERE UPPER(symbol) = ? AND effective_date <= ? AND substr(disclosed_at, 1, 10) <= ? "
                "ORDER BY effective_date DESC, substr(disclosed_at, 1, 10) DESC, disclosed_at DESC LIMIT 1",
                (clean, eff_cap, as_of_date),
            )
            if row_leg:
                return {
                    "symbol": clean,
                    "effective_date": row_leg["effective_date"],
                    "disclosed_at": row_leg["disclosed_at"],
                    "ingested_at": "",
                    "restatement_version": 1,
                    "payload": json.loads(row_leg["payload"]) if isinstance(row_leg["payload"], str) else dict(row_leg["payload"]),
                }
        except Exception:
            pass
        return None

    def get_fundamentals_at(
        self,
        symbol: str,
        as_of: str,
        effective_date: str | None = None,
    ) -> dict[str, Any] | None:
        """Return fundamental payload dict known at 'as_of' (zero look-ahead)."""
        rec = self.get_fundamental_record_at(symbol, as_of=as_of, effective_date=effective_date)
        return rec["payload"] if rec else None

    def get_fundamental_history(self, symbol: str, as_of: str | None = None) -> list[dict[str, Any]]:
        """Return all disclosed fundamental versions for a symbol up to 'as_of'."""
        clean = normalize_symbol(symbol)
        as_of_date = _norm_date(as_of) if as_of else ""
        try:
            if as_of_date:
                rows = self.db.fetchall(
                    "SELECT symbol, effective_date, disclosed_at, ingested_at, restatement_version, payload "
                    "FROM pit_fundamental_revisions WHERE UPPER(symbol) = ? AND substr(disclosed_at, 1, 10) <= ? "
                    "ORDER BY effective_date ASC, disclosed_at ASC, restatement_version ASC",
                    (clean, as_of_date),
                )
            else:
                rows = self.db.fetchall(
                    "SELECT symbol, effective_date, disclosed_at, ingested_at, restatement_version, payload "
                    "FROM pit_fundamental_revisions WHERE UPPER(symbol) = ? "
                    "ORDER BY effective_date ASC, disclosed_at ASC, restatement_version ASC",
                    (clean,),
                )
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append({
                    "symbol": clean,
                    "effective_date": r["effective_date"],
                    "disclosed_at": r["disclosed_at"],
                    "ingested_at": r.get("ingested_at") or "",
                    "restatement_version": int(r.get("restatement_version") or 1),
                    "payload": json.loads(r["payload"]) if isinstance(r["payload"], str) else dict(r["payload"]),
                })
            return out
        except Exception:
            return []
