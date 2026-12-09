"""Dual-Layer Autonomous Evolution Engine for BIST Quant (v6.3).

Level 1 — Self-Evolving Strategy Genome (Zero Code Risk):
  - Runs Champion vs. Challenger backtest tournaments across liquid BIST leaders.
  - Promotes a Challenger ONLY if it beats the current Champion on risk-adjusted fitness
    (Return + Sharpe - Drawdown penalty) without excessive drawdown.
  - Auto-increments genome_version (e.g. 6.3.0 -> 6.3.1), updates SettingsStore within
    hard safety guardrails, and writes strategy_genome.json.

Level 2 — Improvement Backlog & GitHub Self-Evolution / PR Approval Bridge:
  - Stores user ideas (/fikir) and telemetry observations in UnifiedDB.
  - Triggers GitHub Actions self_evolve.yml remotely via workflow_dispatch.
  - Handles one-tap Telegram Admin PR merge + GitHub Release tag creation or PR rejection.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from bist_bot.backtest.engine import run_backtest
from bist_bot.config import BotConfig, DEFAULT_CONFIG
from bist_bot.data.base import MarketDataProvider
from bist_bot.db import UnifiedDB
from bist_bot.settings_store import SettingsStore


DEFAULT_BENCHMARK_SYMBOLS = ["THYAO", "ASELS", "TUPRS", "GARAN", "BIMAS", "KCHOL"]


def _bump_patch_version(ver: str) -> str:
    parts = [p for p in str(ver or "6.3.0").strip().lstrip("v").split(".") if p.isdigit()]
    while len(parts) < 3:
        parts.append("0")
    return f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _compute_fitness(avg_ret: float, avg_sharpe: float, avg_dd: float) -> float:
    """Risk-adjusted composite fitness score rewarding return & Sharpe while penalizing deep drawdowns."""
    return round(avg_ret * 0.55 + avg_sharpe * 14.0 - abs(avg_dd) * 0.45, 2)


class EvolutionEngine:
    """Manages Strategy Genome tournaments (Level 1) and Autonomous Code Backlog / GitHub Bridge (Level 2)."""

    def __init__(
        self,
        db_path: Path | None = None,
        config: BotConfig | None = None,
        genome_json_path: Path | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.db_path = Path(db_path) if db_path else self.config.db_path
        use_pg = db_path is None
        self.db = UnifiedDB(self.db_path, use_env_postgres=use_pg)
        self.genome_json_path = Path(genome_json_path) if genome_json_path else (self.db_path.parent / "strategy_genome.json")
        self._init_db()

    def _init_db(self) -> None:
        self.db.execute_script(
            [
                """
                CREATE TABLE IF NOT EXISTS strategy_genomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    genome_version TEXT NOT NULL,
                    atr_stop_multiplier REAL NOT NULL,
                    buy_threshold REAL NOT NULL,
                    trailing_stop_pct REAL NOT NULL,
                    fitness_score REAL NOT NULL DEFAULT 0,
                    return_pct REAL NOT NULL DEFAULT 0,
                    sharpe_ratio REAL NOT NULL DEFAULT 0,
                    max_drawdown_pct REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'CHAMPION',
                    notes TEXT DEFAULT '',
                    created_at REAL NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS evolution_ideas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL DEFAULT 'default',
                    idea_text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'TELEGRAM',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    pr_number INTEGER,
                    target_version TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """,
            ]
        )
        # Ensure initial baseline champion exists
        existing = self.db.fetchone("SELECT id FROM strategy_genomes WHERE status = 'CHAMPION' ORDER BY id DESC LIMIT 1")
        if existing is None:
            now = time.time()
            self.db.execute(
                """
                INSERT INTO strategy_genomes
                (genome_version, atr_stop_multiplier, buy_threshold, trailing_stop_pct,
                 fitness_score, return_pct, sharpe_ratio, max_drawdown_pct, status, notes, created_at)
                VALUES ('6.3.0', 2.0, 42.0, 4.0, 0.0, 0.0, 0.0, 0.0, 'CHAMPION', 'Başlangıç v6.3 şampiyon genomu', ?)
                """,
                (now,),
            )

    # ---------------- Level 1: Strategy Genome Evolution ----------------

    def get_active_champion(self) -> dict[str, Any]:
        row = self.db.fetchone("SELECT * FROM strategy_genomes WHERE status = 'CHAMPION' ORDER BY id DESC LIMIT 1")
        if not row:
            return {
                "genome_version": "6.3.0",
                "atr_stop_multiplier": 2.0,
                "buy_threshold": 42.0,
                "trailing_stop_pct": 4.0,
                "fitness_score": 0.0,
                "return_pct": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "status": "CHAMPION",
                "notes": "Varsayılan genom",
            }
        dt_str = datetime.fromtimestamp(float(row["created_at"]), tz=ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M")
        return {**row, "created_at_str": dt_str}

    def list_genome_history(self, limit: int = 12) -> list[dict[str, Any]]:
        rows = self.db.fetchall("SELECT * FROM strategy_genomes ORDER BY id DESC LIMIT ?", (int(limit),))
        out = []
        for r in rows:
            dt_str = datetime.fromtimestamp(float(r["created_at"]), tz=ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M")
            out.append({**r, "created_at_str": dt_str})
        return out

    def _evaluate_candidate(
        self,
        df_map: dict[str, Any],
        bench_df: Any,
        atr_mult: float,
        buy_thresh: float,
    ) -> dict[str, float]:
        rets: list[float] = []
        sharpes: list[float] = []
        dds: list[float] = []
        trades_tot = 0

        # Clone config with challenger ATR multiplier
        from copy import deepcopy

        test_cfg = deepcopy(self.config)
        test_cfg.risk.atr_stop_multiplier = float(atr_mult)

        for sym, df in df_map.items():
            if df is None or len(df) < 80:
                continue
            try:
                bt = run_backtest(
                    symbol=sym,
                    df=df,
                    benchmark_df=bench_df,
                    timeframe="1d",
                    initial_capital=250_000.0,
                    buy_threshold=float(buy_thresh),
                    sell_threshold=-25.0,
                    use_regime_filter=True,
                    config=test_cfg,
                )
                rets.append(float(bt.total_return_pct))
                sharpes.append(float(bt.sharpe_ratio))
                dds.append(float(bt.max_drawdown_pct))
                trades_tot += int(bt.total_trades)
            except Exception:
                continue

        if not rets:
            return {"avg_return_pct": 0.0, "avg_sharpe": 0.0, "avg_max_dd_pct": 0.0, "fitness": -999.0, "trades": 0}

        avg_ret = round(sum(rets) / len(rets), 2)
        avg_sh = round(sum(sharpes) / len(sharpes), 2)
        avg_dd = round(sum(dds) / len(dds), 2)
        fit = _compute_fitness(avg_ret, avg_sh, avg_dd)
        return {
            "avg_return_pct": avg_ret,
            "avg_sharpe": avg_sh,
            "avg_max_dd_pct": avg_dd,
            "fitness": fit,
            "trades": trades_tot,
        }

    def run_strategy_tournament(
        self,
        provider: MarketDataProvider,
        settings_store: SettingsStore | None = None,
        symbols: list[str] | None = None,
        period: str = "1y",
        apply_winner: bool = True,
        min_improvement: float = 1.5,
    ) -> dict[str, Any]:
        """Run Level-1 Champion vs. Challenger walk-forward/backtest tournament across liquid BIST leaders."""
        champ = self.get_active_champion()
        syms = symbols or DEFAULT_BENCHMARK_SYMBOLS
        bench_df = provider.get_benchmark(timeframe="1d", period=period).df
        raw_map = provider.get_many_ohlcv(syms, timeframe="1d", period=period)
        df_map = {k: v.df for k, v in raw_map.items() if v is not None and not v.df.empty}

        c_atr = float(champ["atr_stop_multiplier"])
        c_buy = float(champ["buy_threshold"])
        c_trail = float(champ["trailing_stop_pct"])

        # Deterministic, bounded Challenger mutations around current Champion
        candidates = [
            ("CHAMPION", c_atr, c_buy, c_trail),
            ("TIGHT_STOP", _clamp(round(c_atr - 0.3, 2), 1.4, 3.0), c_buy, _clamp(round(c_trail - 0.5, 1), 2.5, 6.5)),
            ("WIDE_TREND", _clamp(round(c_atr + 0.3, 2), 1.4, 3.0), _clamp(c_buy - 4.0, 30.0, 58.0), _clamp(round(c_trail + 0.5, 1), 2.5, 6.5)),
            ("SELECTIVE_ALPHA", c_atr, _clamp(c_buy + 5.0, 30.0, 58.0), c_trail),
            ("FAST_CAPTURE", _clamp(round(c_atr - 0.2, 2), 1.4, 3.0), _clamp(c_buy - 3.0, 30.0, 58.0), _clamp(round(c_trail - 0.5, 1), 2.5, 6.5)),
        ]

        # Deduplicate parameter tuples
        seen_params: set[tuple[float, float, float]] = set()
        results: list[dict[str, Any]] = []
        for label, atr_m, buy_t, tr_p in candidates:
            key = (atr_m, buy_t, tr_p)
            if key in seen_params and label != "CHAMPION":
                continue
            seen_params.add(key)
            metrics = self._evaluate_candidate(df_map, bench_df, atr_m, buy_t)
            results.append(
                {
                    "label": label,
                    "atr_stop_multiplier": atr_m,
                    "buy_threshold": buy_t,
                    "trailing_stop_pct": tr_p,
                    **metrics,
                }
            )

        champ_res = next(r for r in results if r["label"] == "CHAMPION")
        challengers = [r for r in results if r["label"] != "CHAMPION"]
        best_chal = max(challengers, key=lambda r: r["fitness"]) if challengers else champ_res

        # Strict Promotion Gate: higher fitness by min_improvement, better return, no reckless drawdown spike
        promoted = bool(
            challengers
            and best_chal["fitness"] >= champ_res["fitness"] + float(min_improvement)
            and best_chal["avg_return_pct"] > champ_res["avg_return_pct"]
            and best_chal["avg_max_dd_pct"] >= champ_res["avg_max_dd_pct"] - 3.0
        )

        now = time.time()
        new_version = champ["genome_version"]

        if promoted and apply_winner:
            new_version = _bump_patch_version(champ["genome_version"])
            self.db.execute("UPDATE strategy_genomes SET status = 'ARCHIVED' WHERE status = 'CHAMPION'")
            note = (
                f"🧬 {best_chal['label']} kazandı: Fitness {champ_res['fitness']:.1f} → {best_chal['fitness']:.1f} "
                f"(Getiri {champ_res['avg_return_pct']:+.1f}% → {best_chal['avg_return_pct']:+.1f}%, Sharpe {best_chal['avg_sharpe']:.2f})"
            )
            self.db.execute(
                """
                INSERT INTO strategy_genomes
                (genome_version, atr_stop_multiplier, buy_threshold, trailing_stop_pct,
                 fitness_score, return_pct, sharpe_ratio, max_drawdown_pct, status, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'CHAMPION', ?, ?)
                """,
                (
                    new_version,
                    best_chal["atr_stop_multiplier"],
                    best_chal["buy_threshold"],
                    best_chal["trailing_stop_pct"],
                    best_chal["fitness"],
                    best_chal["avg_return_pct"],
                    best_chal["avg_sharpe"],
                    best_chal["avg_max_dd_pct"],
                    note,
                    now,
                ),
            )
            if settings_store is not None:
                settings_store.save({"atr_stop_multiplier": best_chal["atr_stop_multiplier"]})
            self._export_genome_json(self.get_active_champion())
        else:
            # Refresh Champion metrics in place and log best challenger as evaluated
            self.db.execute(
                """
                UPDATE strategy_genomes
                SET fitness_score = ?, return_pct = ?, sharpe_ratio = ?, max_drawdown_pct = ?
                WHERE id = ?
                """,
                (
                    champ_res["fitness"],
                    champ_res["avg_return_pct"],
                    champ_res["avg_sharpe"],
                    champ_res["avg_max_dd_pct"],
                    champ["id"],
                ),
            )

        summary_tr = (
            f"🚀 Yeni Strateji Nesli Terfi Etti: v{new_version} ({best_chal['label']})! "
            f"Fitness {champ_res['fitness']:.1f} → {best_chal['fitness']:.1f}, "
            f"Ort. Getiri {champ_res['avg_return_pct']:+.1f}% → {best_chal['avg_return_pct']:+.1f}%."
            if promoted
            else f"🛡️ Mevcut Şampiyon (v{new_version}) korundu — hiçbir aday +{min_improvement:.1f} fitness eşiğiyle geçemedi "
            f"(Şampiyon Fitness {champ_res['fitness']:.1f}, En İyi Aday {best_chal['fitness']:.1f})."
        )

        return {
            "promoted": promoted,
            "genome_version": new_version,
            "symbols_tested": list(df_map.keys()),
            "champion_metrics": champ_res,
            "best_challenger": best_chal,
            "candidates": results,
            "active_champion": self.get_active_champion(),
            "summary_tr": summary_tr,
        }

    def _export_genome_json(self, champ: dict[str, Any]) -> None:
        try:
            self.genome_json_path.parent.mkdir(parents=True, exist_ok=True)
            self.genome_json_path.write_text(json.dumps(champ, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ---------------- Level 2: Ideas Backlog & GitHub Self-Evolve Bridge ----------------

    def add_idea(self, idea_text: str, chat_id: str = "default", source: str = "TELEGRAM") -> dict[str, Any]:
        clean = str(idea_text or "").strip()
        if len(clean) < 4:
            raise ValueError("Geliştirme fikri en az 4 karakter olmalıdır.")
        now = time.time()
        self.db.execute(
            """
            INSERT INTO evolution_ideas (chat_id, idea_text, source, status, created_at, updated_at)
            VALUES (?, ?, ?, 'PENDING', ?, ?)
            """,
            (str(chat_id or "default"), clean[:400], str(source or "TELEGRAM").upper(), now, now),
        )
        row = self.db.fetchone("SELECT * FROM evolution_ideas ORDER BY id DESC LIMIT 1")
        return row or {"idea_text": clean, "status": "PENDING"}

    def list_ideas(self, status: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        if status:
            rows = self.db.fetchall(
                "SELECT * FROM evolution_ideas WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status.upper(), int(limit)),
            )
        else:
            rows = self.db.fetchall("SELECT * FROM evolution_ideas ORDER BY id DESC LIMIT ?", (int(limit),))
        out = []
        for r in rows:
            dt_str = datetime.fromtimestamp(float(r["created_at"]), tz=ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M")
            out.append({**r, "created_at_str": dt_str})
        return out

    def update_idea_status(
        self,
        idea_id: int,
        status: str,
        pr_number: int | None = None,
        target_version: str = "",
    ) -> bool:
        now = time.time()
        self.db.execute(
            "UPDATE evolution_ideas SET status = ?, pr_number = COALESCE(?, pr_number), target_version = COALESCE(NULLIF(?, ''), target_version), updated_at = ? WHERE id = ?",
            (status.upper(), pr_number, target_version, now, int(idea_id)),
        )
        return True

    def get_github_config(self) -> dict[str, Any]:
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        return {
            "configured": bool(token and repo and "/" in repo),
            "repo": repo,
            "has_token": bool(token),
        }

    def trigger_github_self_evolve(self, idea_text: str = "", auto_merge: bool = True) -> dict[str, Any]:
        """Trigger .github/workflows/self_evolve.yml remotely via GitHub Actions workflow_dispatch API."""
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        if not token or not repo or "/" not in repo:
            return {
                "triggered": False,
                "reason": "missing_github_config",
                "message_tr": (
                    "Otomatik kod geliştirme hattını tek tıkla tetiklemek için Render ortam değişkenlerine "
                    "GITHUB_PAT (repo + workflow izinli) ve GITHUB_REPO (ör. kullanici/bist_signal_bot) eklemen yeterlidir."
                ),
            }
        url = f"https://api.github.com/repos/{repo}/actions/workflows/self_evolve.yml/dispatches"
        payload = {
            "ref": os.getenv("GITHUB_DEFAULT_BRANCH", "main"),
            "inputs": {
                "idea": str(idea_text or "").strip()[:300],
                "auto_merge": "true" if auto_merge else "false",
            },
        }
        r = httpx.post(
            url,
            json=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=15.0,
        )
        if r.status_code in (200, 201, 204):
            mode_note = (
                "4 kalite kapısını geçerse onay beklemeden otomatik yayınlayıp Telegram'dan raporlayacak."
                if auto_merge
                else "Kod yazıp tüm testleri geçtikten sonra PR açıp Telegram'a Onay/Reddet butonu gönderecek."
            )
            return {
                "triggered": True,
                "repo": repo,
                "auto_merge": auto_merge,
                "message_tr": f"👑 Tam Otonom AI Geliştirici başlatıldı! {mode_note}",
            }
        return {
            "triggered": False,
            "status_code": r.status_code,
            "message_tr": f"GitHub Actions tetiklenemedi (HTTP {r.status_code}): {r.text[:160]}",
        }

    def merge_pr_and_release(self, pr_number: int, version_tag: str = "") -> dict[str, Any]:
        """Admin-approved one-tap PR merge + GitHub Release tag creation (triggers Render auto-deploy)."""
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        if not token or not repo or "/" not in repo:
            return {
                "merged": False,
                "message_tr": "GITHUB_PAT veya GITHUB_REPO tanımlı değil; PR'ı GitHub üzerinden tek tıkla merge edebilirsin.",
            }
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        merge_url = f"https://api.github.com/repos/{repo}/pulls/{int(pr_number)}/merge"
        r = httpx.put(
            merge_url,
            json={"merge_method": "squash", "commit_title": f"🚀 Auto-Release {version_tag or f'PR #{pr_number}'}"},
            headers=headers,
            timeout=20.0,
        )
        if r.status_code not in (200, 201):
            return {
                "merged": False,
                "status_code": r.status_code,
                "message_tr": f"❌ PR #{pr_number} merge edilemedi (HTTP {r.status_code}): {r.text[:160]}",
            }

        release_ok = False
        clean_tag = str(version_tag or "").strip()
        if clean_tag:
            tag = clean_tag if clean_tag.startswith("v") else f"v{clean_tag}"
            try:
                rel = httpx.post(
                    f"https://api.github.com/repos/{repo}/releases",
                    json={
                        "tag_name": tag,
                        "name": f"BIST Quant {tag} (Otonom Sürüm)",
                        "body": f"Telegram yönetici onayıyla PR #{pr_number} üzerinden otomatik yayınlandı.",
                        "draft": False,
                        "prerelease": False,
                    },
                    headers=headers,
                    timeout=15.0,
                )
                release_ok = rel.status_code in (200, 201)
            except Exception:
                release_ok = False

        # Mark related ideas as MERGED
        try:
            self.db.execute(
                "UPDATE evolution_ideas SET status = 'MERGED', updated_at = ? WHERE pr_number = ?",
                (time.time(), int(pr_number)),
            )
        except Exception:
            pass

        return {
            "merged": True,
            "pr_number": int(pr_number),
            "release_created": release_ok,
            "version_tag": clean_tag,
            "message_tr": (
                f"✅ PR #{pr_number} başarıyla main dalına birleştirildi"
                f"{f' ve {clean_tag} sürümü etiketlendi' if release_ok else ''}! "
                "Render otomatik olarak yeni sürümü canlıya alıyor (~2 dk içinde aktif olacak)."
            ),
        }

    def close_pr(self, pr_number: int) -> dict[str, Any]:
        """Admin rejection: cleanly closes the proposed auto-evolution PR without touching main."""
        token = os.getenv("GITHUB_PAT", "").strip() or os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPO", "").strip()
        if not token or not repo or "/" not in repo:
            return {"closed": False, "message_tr": "GITHUB_PAT veya GITHUB_REPO tanımlı değil."}
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        r = httpx.patch(
            f"https://api.github.com/repos/{repo}/pulls/{int(pr_number)}",
            json={"state": "closed"},
            headers=headers,
            timeout=15.0,
        )
        ok = r.status_code in (200, 201)
        if ok:
            try:
                self.db.execute(
                    "UPDATE evolution_ideas SET status = 'REJECTED', updated_at = ? WHERE pr_number = ?",
                    (time.time(), int(pr_number)),
                )
            except Exception:
                pass
        return {
            "closed": ok,
            "pr_number": int(pr_number),
            "message_tr": f"🗑️ PR #{pr_number} reddedildi ve kapatıldı. Canlı sürüm korundu." if ok else f"PR kapatılamadı (HTTP {r.status_code}).",
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "active_champion": self.get_active_champion(),
            "genome_history": self.list_genome_history(limit=8),
            "pending_ideas": self.list_ideas(status="PENDING", limit=15),
            "all_ideas": self.list_ideas(limit=15),
            "github_bridge": self.get_github_config(),
        }
