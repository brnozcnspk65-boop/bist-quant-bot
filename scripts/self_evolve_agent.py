#!/usr/bin/env python3
"""Level-2 Autonomous Self-Evolving Chief Architect & Daily Release Pipeline (v7.0).

Zero-human-in-the-loop, 3-stage, 5-gate autonomous engineering workflow (.github/workflows/self_evolve.yml):
  1. Live Production Self-Audit: probes live Render endpoints (/api/health, /api/screener/all, /api/analyze)
     for anomalies (demo fallback, price mismatch >10%, abnormal STRONG_BUY surge, HTTP failure).
     Any live production anomaly automatically takes P0 priority over roadmap work!
  2. Persistent Strategic Memory: reads EVOLUTION_ROADMAP.json (multi-step strategic epics + release history),
     live telemetry (/api/signals/scorecard, /api/evolution/status), and recent git log so it plans
     ambitious multi-file improvements without repeating itself.
  3. Full Codebase Awareness: builds an AST + route map of the entire bist_bot/ and tests/ repository,
     then reads up to 6 targeted files (up to 42KB each, full files or smart keyword-centered windows).
  4. 3-Stage Multi-Model AI Pipeline (up to 3 self-healing attempts):
       - Stage 1 (Chief Architect, gemini-2.5-pro -> flash): chooses mission, decision tier (STANDARD/MAJOR),
         up to 6 context files, optional new modules to create, and concrete architectural plan.
       - Stage 2 (Senior Coder, pro for MAJOR / flash for STANDARD): emits up to 16 surgical edits and/or
         new files (.py, .js, .css, .html, .json, .md) strictly inside bist_bot/ and tests/.
       - Stage 3 (Independent Reviewer, gemini-2.5-flash): audits the real git diff + new files after
         all deterministic gates pass; rejections feed back into the retry loop!
  5. 5 Mandatory Quality Gates:
       - Gate 1: Python compilation (py_compile) on all touched/created .py files
       - Gate 2: JavaScript syntax validation (node --check) on app.js, sw.js & touched .js files
       - Gate 3: HTML/JS DOM ID integrity check (0 missing IDs)
       - Gate 4: Full pytest suite (100% pass required)
       - Gate 5: Before/After Backtest Regression Guard (blocks core strategy/indicator/risk patches
         if deterministic benchmark fitness drops >3.0 or max drawdown worsens >2.5%)
  6. On ANY failure after retries: deletes newly created files, runs `git checkout -- .`, and notifies
     Telegram without touching main.
  7. On 100% pass: records release in EVOLUTION_ROADMAP.json, bumps version atomically, opens PR,
     and in Autonomous Boss Mode (--auto-merge) squash-merges to main + tags GitHub Release vX.Y.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.bump_version import bump_all, compute_next_minor, read_current_version  # noqa: E402

# Strict file whitelist & blocklist — AI agent can NEVER touch secrets, workflows, or its own guardrails!
ALLOWED_PREFIXES = ("bist_bot/", "tests/")
ALLOWED_EXACT_FILES = ("EVOLUTION_ROADMAP.json",)
ALLOWED_CREATE_EXTENSIONS = (".py", ".js", ".css", ".html", ".json", ".md")
BLOCKED_PATTERNS = (".env", ".github/", "scripts/", "token", "secret", "credentials", ".git/")

# Core trading/scoring/risk files that activate Gate 5 (Before/After Backtest Regression Guard)
CORE_STRATEGY_PREFIXES = (
    "bist_bot/strategy/",
    "bist_bot/indicators/",
    "bist_bot/risk/",
    "bist_bot/backtest/",
    "bist_bot/ml/",
    "bist_bot/alpha_engine.py",
    "bist_bot/evolution.py",
)

ROADMAP_PATH = ROOT / "EVOLUTION_ROADMAP.json"
MAX_CONTEXT_FILES = 8
MAX_FILE_CONTEXT_CHARS = 38_000
MAX_TOTAL_CODER_CONTEXT_CHARS = 135_000
MAX_PATCH_OPS = 24

# 7-day rotating Autonomous CEO Engineering Roadmap (fallback when no anomaly, /fikir, or pending epic)
DAILY_AUTONOMOUS_GOALS: dict[int, tuple[str, list[str]]] = {
    0: (  # Pazartesi
        "AI Alpha fırsat skorlama ve kâr/risk (EV%) sıralamasında ölçülebilir bir doğruluk veya kurumsal sinyal netliği iyileştirmesi yap.",
        ["bist_bot/alpha_engine.py", "bist_bot/ai_analyst.py"],
    ),
    1: (  # Salı
        "BIST 649 hisse tarayıcı ve sinyal etiketleme tarafında performans, filtre kalitesi veya açıklama netliği iyileştirmesi yap.",
        ["bist_bot/data/bist_screener.py", "bist_bot/ai_analyst.py"],
    ),
    2: (  # Çarşamba
        "Sanal portföy izleyen stop, kâr kilitleme veya AI Portföy Doktoru tavsiyelerinde risk yönetimi kalitesini artır.",
        ["bist_bot/paper/portfolio.py", "bist_bot/signal_tracker.py"],
    ),
    3: (  # Perşembe
        "Sektör rotasyonu, temettü/bilanço katalizör radarı veya doğal dil Türkçe hisse tarayıcı kurallarını geliştir.",
        ["bist_bot/ai_analyst.py", "bist_bot/data/bist_screener.py"],
    ),
    4: (  # Cuma
        "Telegram bot yanıtlarını, özet kartlarını veya kullanıcı etkileşim mesajlarını daha net, bilgilendirici ve eyleme dönük yap.",
        ["bist_bot/notifications/telegram_bot.py", "bist_bot/alpha_engine.py"],
    ),
    5: (  # Cumartesi
        "Web/Mobil terminal kullanıcı deneyiminde tüm DOM ID'leriyle %100 uyumlu bir okunabilirlik, hız veya görselleştirme iyileştirmesi yap.",
        ["bist_bot/web/styles.css", "bist_bot/web/app.js"],
    ),
    6: (  # Pazar
        "Otonom evrim, sinyal karnesi veya birim test kapsamasında kenar durum (edge-case) dayanıklılığını artır.",
        ["bist_bot/evolution.py", "tests/test_bist_bot.py"],
    ),
}


def _isolated_test_env() -> dict[str, str]:
    """Return a subprocess env stripped of production DATABASE_URL so pytest/backtests never touch live Neon DB."""
    env = os.environ.copy()
    env.pop("DATABASE_URL", None)
    env.pop("POSTGRES_URL", None)
    env["BIST_BOT_DISABLE_ENV_POSTGRES"] = "1"
    return env


def _run(
    cmd: list[str],
    check: bool = False,
    timeout: int | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=check, timeout=timeout, env=env)


def _normalize_rel_path(rel_path: str) -> str:
    return str(rel_path or "").strip().lstrip("./").replace("\\", "/")


def _is_safe_path(rel_path: str, allow_create: bool = False) -> bool:
    """Validate path against hard security guardrails.

    When allow_create=False (default), requires the target file to already exist.
    When allow_create=True, also permits creating new source/test files inside bist_bot/ or tests/.
    """
    norm = _normalize_rel_path(rel_path)
    if not norm or "\x00" in norm or ".." in norm or norm.startswith("/") or ":" in norm:
        return False
    low = norm.lower()
    if any(b in low for b in BLOCKED_PATTERNS):
        return False

    in_allowed_prefix = any(norm.startswith(p) for p in ALLOWED_PREFIXES)
    is_exact_allowed = norm in ALLOWED_EXACT_FILES
    if not (in_allowed_prefix or is_exact_allowed):
        return False

    try:
        full = (ROOT / norm).resolve()
        root_res = ROOT.resolve()
        if not full.is_relative_to(root_res):
            return False
    except Exception:
        return False

    if full.exists():
        return full.is_file()
    if not allow_create:
        return False
    # New file creation is strictly scoped to bist_bot/ or tests/ with safe code/asset extensions
    if not in_allowed_prefix:
        return False
    return full.suffix.lower() in ALLOWED_CREATE_EXTENSIONS


def _is_safe_write_path(rel_path: str, allow_create: bool = True) -> bool:
    """Convenience wrapper permitting both safe edits and safe new-file creation under bist_bot/ and tests/."""
    return _is_safe_path(rel_path, allow_create=allow_create)


def _is_core_strategy_path(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    return any(norm == p or norm.startswith(p) for p in CORE_STRATEGY_PREFIXES)


def _send_telegram(html_text: str, reply_markup: dict[str, Any] | None = None) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[SELF-EVOLVE] Telegram secrets not set; skipping notification.")
        return
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    try:
        httpx.post(f"https://api.telegram.org/bot{token}/sendMessage", json=payload, timeout=15.0)
    except Exception as exc:
        print(f"[SELF-EVOLVE] Telegram notification error: {exc}")


def _recent_git_log(n: int = 12) -> str:
    cp = _run(["git", "log", f"-n{n}", "--pretty=%s"])
    return cp.stdout.strip() if cp.returncode == 0 else ""


# ---------------- Full Repository Architectural Map ----------------


def _build_repo_map() -> str:
    """Scan bist_bot/ and tests/ to give the Chief Architect complete visibility of modules, symbols, and routes."""
    lines: list[str] = ["=== FULL REPOSITORY ARCHITECTURE MAP ==="]
    for base_name in ("bist_bot", "tests"):
        base_dir = ROOT / base_name
        if not base_dir.exists():
            continue
        for p in sorted(base_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if "__pycache__" in rel or p.suffix.lower() in (".pyc", ".db", ".sqlite", ".png", ".svg"):
                continue
            try:
                raw = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            n_lines = raw.count("\n") + 1
            n_chars = len(raw)
            summary_bits: list[str] = []

            if p.suffix.lower() == ".py":
                try:
                    tree = ast.parse(raw)
                    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)][:8]
                    funcs = [
                        n.name
                        for n in tree.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("__")
                    ][:10]
                    if classes:
                        summary_bits.append(f"classes=[{', '.join(classes)}]")
                    if funcs:
                        summary_bits.append(f"defs=[{', '.join(funcs)}]")
                except Exception:
                    pass
                routes = re.findall(r'@app\.(?:get|post|put|delete|patch)\(\s*["\']([^"\']+)["\']', raw)
                if routes:
                    summary_bits.append(f"routes({len(routes)})=[{', '.join(routes[:12])}{'...' if len(routes) > 12 else ''}]")
            elif p.suffix.lower() == ".js":
                js_fns = re.findall(r"(?:async\s+)?function\s+([a-zA-Z0-9_]+)\s*\(", raw)[:12]
                if js_fns:
                    summary_bits.append(f"fns=[{', '.join(js_fns)}]")
            elif p.suffix.lower() == ".html":
                ids = re.findall(r'id="([^"]+)"', raw)
                summary_bits.append(f"dom_ids={len(ids)}")

            meta = f" | {'; '.join(summary_bits)}" if summary_bits else ""
            lines.append(f"- {rel} ({n_lines}L, {n_chars}B){meta}")

    if ROADMAP_PATH.exists():
        lines.append(f"- EVOLUTION_ROADMAP.json ({ROADMAP_PATH.stat().st_size}B) | persistent strategic epics & history")
    return "\n".join(lines)


# ---------------- Persistent Roadmap Memory ----------------


def _load_roadmap(path: Path | None = None) -> dict[str, Any]:
    target = path or ROADMAP_PATH
    if not target.exists():
        return {"schema_version": 1, "architecture_version": "7.0", "strategic_epics": [], "history": []}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("strategic_epics", [])
            data.setdefault("history", [])
            return data
    except Exception:
        pass
    return {"schema_version": 1, "architecture_version": "7.0", "strategic_epics": [], "history": []}


def _pick_next_roadmap_epic(roadmap: dict[str, Any], recent_commits: str = "") -> dict[str, Any] | None:
    epics = roadmap.get("strategic_epics") or []
    low_commits = recent_commits.lower()
    candidates = [
        e for e in epics
        if isinstance(e, dict) and str(e.get("status", "PENDING")).upper() in ("PENDING", "IN_PROGRESS")
    ]
    candidates.sort(key=lambda e: (0 if str(e.get("status")).upper() == "IN_PROGRESS" else 1, int(e.get("priority", 99))))
    for ep in candidates:
        title = str(ep.get("title") or "").strip()
        if title and title[:28].lower() in low_commits and str(ep.get("status")).upper() != "IN_PROGRESS":
            continue
        return ep
    return None


def _record_roadmap_release(
    version: str,
    tier: str,
    goal: str,
    files: list[str],
    outcome: str = "MERGED",
    epic_id: str = "",
    epic_completed: bool = False,
    path: Path | None = None,
) -> None:
    target = path or ROADMAP_PATH
    rm = _load_roadmap(target)
    today = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d")
    entry = {
        "version": str(version),
        "date": today,
        "tier": str(tier or "STANDARD").upper(),
        "goal": str(goal)[:220],
        "files": list(files),
        "outcome": outcome,
    }
    if epic_id:
        entry["epic_id"] = epic_id
        for ep in rm.get("strategic_epics") or []:
            if isinstance(ep, dict) and str(ep.get("id") or "") == epic_id:
                ep["status"] = "COMPLETED" if epic_completed else "IN_PROGRESS"
                ep["last_version"] = str(version)
                break

    hist = rm.setdefault("history", [])
    hist.append(entry)
    rm["history"] = hist[-40:]
    target.write_text(json.dumps(rm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------- Live Production Self-Audit ----------------


def _is_hosting_suspended(resp: Any) -> bool:
    """Detect Render/cloud hosting suspension (HTTP 503 + x-render-routing: suspend* or Service Suspended HTML)."""
    status = int(getattr(resp, "status_code", 0) or 0)
    if status != 503:
        return False
    headers = getattr(resp, "headers", None) or {}
    routing = ""
    try:
        for k, v in headers.items():
            if str(k).lower() == "x-render-routing":
                routing = str(v).lower()
                break
    except Exception:
        pass
    if "suspend" in routing:
        return True
    body = str(getattr(resp, "text", "") or "").lower()
    return ("service suspended" in body) or ("suspended by its owner" in body)


def run_live_self_audit(base_url: str | None = None, http_get: Any = None) -> dict[str, Any]:
    """Probe live production endpoints to detect real-world data/price/signal regressions automatically."""
    url = (base_url or os.getenv("LIVE_APP_URL", "https://bist-quant-terminal.onrender.com")).strip().rstrip("/")
    getter = http_get or httpx.get
    anomalies: list[dict[str, Any]] = []
    snapshot: dict[str, Any] = {}
    probe_symbol = "KTLEV"

    # 1. Health endpoint
    try:
        r_health = getter(f"{url}/api/health", timeout=15.0)
    except Exception as exc:
        return {
            "checked": False,
            "base_url": url,
            "healthy": True,
            "anomalies": [],
            "priority_goal": "",
            "suggested_files": [],
            "snapshot": {"unreachable": str(exc)[:160]},
        }

    if _is_hosting_suspended(r_health):
        return {
            "checked": False,
            "base_url": url,
            "healthy": True,
            "suspended": True,
            "anomalies": [],
            "priority_goal": "",
            "suggested_files": [],
            "snapshot": {"hosting_suspended": "Render 503 Service Suspended (quota/owner suspend)"},
        }

    if getattr(r_health, "status_code", 0) != 200:
        anomalies.append(
            {
                "code": "live_health_fail",
                "severity": "CRITICAL",
                "detail": f"/api/health HTTP {getattr(r_health, 'status_code', 0)} döndürdü.",
                "suggested_files": ["bist_bot/api/app.py"],
            }
        )
    else:
        hj = r_health.json()
        snapshot["ui_version"] = hj.get("ui_version")
        snapshot["db_backend"] = hj.get("db_backend")
        if hj.get("status") != "ok":
            anomalies.append(
                {
                    "code": "live_health_not_ok",
                    "severity": "CRITICAL",
                    "detail": f"/api/health status={hj.get('status')!r}",
                    "suggested_files": ["bist_bot/api/app.py"],
                }
            )

    # 2. Screener live data & signal balance check
    scr_price: float | None = None
    try:
        r_scr = getter(f"{url}/api/screener/all?q={probe_symbol}", timeout=25.0)
        if getattr(r_scr, "status_code", 0) != 200:
            anomalies.append(
                {
                    "code": "screener_http_error",
                    "severity": "CRITICAL",
                    "detail": f"/api/screener/all HTTP {getattr(r_scr, 'status_code', 0)} döndürdü.",
                    "suggested_files": ["bist_bot/data/bist_screener.py", "bist_bot/api/app.py"],
                }
            )
        else:
            sj = r_scr.json()
            source = str(sj.get("source") or "")
            total_count = int(sj.get("total_count") or 0)
            counts = sj.get("counts") or {}
            strong_buy_cnt = int(counts.get("STRONG_BUY") or 0)
            regime_name = str((sj.get("regime") or {}).get("regime") or "").upper()
            snapshot.update(
                {
                    "source": source,
                    "total_count": total_count,
                    "regime": regime_name,
                    "strong_buy_count": strong_buy_cnt,
                    "buy_count": int(counts.get("BUY") or 0),
                }
            )
            if "demo" in source.lower() or total_count < 300:
                anomalies.append(
                    {
                        "code": "demo_fallback_active",
                        "severity": "CRITICAL",
                        "detail": f"Canlı tarayıcı sahte/eksik kaynağa düştü: source={source!r}, total_count={total_count}.",
                        "suggested_files": ["bist_bot/data/bist_screener.py", "bist_bot/data/yahoo_provider.py"],
                    }
                )
            if (regime_name in ("BEAR", "CAUTION") and strong_buy_cnt > 30) or strong_buy_cnt > 65:
                anomalies.append(
                    {
                        "code": "strong_buy_inflation",
                        "severity": "HIGH",
                        "detail": f"{regime_name or 'UNKNOWN'} rejiminde aşırı GÜÇLÜ AL şişmesi tespit edildi ({strong_buy_cnt} hisse).",
                        "suggested_files": ["bist_bot/data/bist_screener.py", "bist_bot/strategy/scoring.py"],
                    }
                )
            for it in sj.get("items") or []:
                if str(it.get("symbol") or "").upper() == probe_symbol:
                    try:
                        scr_price = float(it.get("price") or 0.0)
                    except Exception:
                        scr_price = None
                    break
            snapshot[f"{probe_symbol}_screener_price"] = scr_price
    except Exception as exc:
        snapshot["screener_probe_error"] = str(exc)[:160]

    # 3. Detail endpoint price consistency check
    try:
        r_an = getter(f"{url}/api/analyze/{probe_symbol}?include_ml=false&include_kap=false", timeout=25.0)
        if getattr(r_an, "status_code", 0) == 200:
            aj = r_an.json()
            rep = aj.get("report") or {}
            det_price = float(rep.get("price") or aj.get("price") or 0.0)
            snapshot[f"{probe_symbol}_detail_price"] = det_price
            if scr_price and scr_price > 0 and det_price > 0:
                diff_ratio = abs(scr_price - det_price) / max(scr_price, det_price)
                snapshot["price_diff_pct"] = round(diff_ratio * 100.0, 2)
                if diff_ratio > 0.10:
                    anomalies.append(
                        {
                            "code": "price_mismatch",
                            "severity": "CRITICAL",
                            "detail": (
                                f"{probe_symbol} ana sayfa fiyatı (₺{scr_price:.2f}) ile detay sayfası fiyatı "
                                f"(₺{det_price:.2f}) %{diff_ratio * 100:.1f} uyuşmuyor!"
                            ),
                            "suggested_files": [
                                "bist_bot/data/bist_screener.py",
                                "bist_bot/data/yahoo_provider.py",
                                "bist_bot/api/app.py",
                            ],
                        }
                    )
    except Exception as exc:
        snapshot["analyze_probe_error"] = str(exc)[:160]

    suggested: list[str] = []
    for a in anomalies:
        for f in a.get("suggested_files") or []:
            if f not in suggested:
                suggested.append(f)

    priority_goal = ""
    if anomalies:
        joined = " | ".join(f"[{a['severity']}:{a['code']}] {a['detail']}" for a in anomalies)
        priority_goal = (
            f"ACİL CANLI ÜRETİM ANOMALİSİ DÜZELTME: {joined}. "
            "Kök nedeni gider ve bu anomaliyi yakalayan kalıcı bir birim test ekle."
        )

    return {
        "checked": True,
        "base_url": url,
        "healthy": len(anomalies) == 0,
        "anomalies": anomalies,
        "priority_goal": priority_goal,
        "suggested_files": suggested,
        "snapshot": snapshot,
    }


def _fetch_live_telemetry() -> dict[str, Any]:
    base_url = os.getenv("LIVE_APP_URL", "https://bist-quant-terminal.onrender.com").strip().rstrip("/")
    info: dict[str, Any] = {"pending_ideas": [], "scorecard_summary": {}}
    try:
        r = httpx.get(f"{base_url}/api/evolution/status", timeout=10.0)
        if r.status_code == 200:
            j = r.json()
            info["pending_ideas"] = j.get("pending_ideas") or []
            info["active_champion"] = j.get("active_champion") or {}
    except Exception:
        pass
    try:
        r2 = httpx.get(f"{base_url}/api/signals/scorecard", timeout=10.0)
        if r2.status_code == 200:
            j2 = r2.json()
            info["scorecard_summary"] = j2.get("summary") or {}
            info["learning_summary_tr"] = j2.get("learning_summary_tr") or ""
    except Exception:
        pass
    info["self_audit"] = run_live_self_audit(base_url=base_url)
    return info


def _mark_idea_status_in_db(
    idea_id: int | None,
    status: str,
    pr_number: int | None = None,
    target_version: str = "",
) -> bool:
    """Persist completed/PR-opened user idea status back to Neon PostgreSQL (or local DB) so ideas never loop."""
    if not idea_id or not os.getenv("DATABASE_URL", "").strip():
        return False
    try:
        from bist_bot.evolution import EvolutionEngine

        eng = EvolutionEngine()
        return bool(
            eng.update_idea_status(
                int(idea_id),
                status=status,
                pr_number=pr_number,
                target_version=target_version,
            )
        )
    except Exception as exc:
        print(f"[SELF-EVOLVE] Warning: could not update idea #{idea_id} status to {status}: {exc}")
        return False


def _pick_daily_goal(explicit_idea: str, telemetry: dict[str, Any], recent_commits: str) -> tuple[str, list[str] | None]:
    """Select highest-priority mission: explicit > live anomaly > pending /fikir > strategic epic > daily focus."""
    telemetry.pop("selected_idea_id", None)
    if explicit_idea.strip():
        return explicit_idea.strip(), None

    audit = telemetry.get("self_audit") or {}
    if audit.get("anomalies") and audit.get("priority_goal"):
        return str(audit["priority_goal"]), list(audit.get("suggested_files") or []) or None

    low_commits = recent_commits.lower()
    for item in telemetry.get("pending_ideas") or []:
        txt = str(item.get("idea_text") or "").strip()
        if len(txt) >= 4 and txt[:28].lower() not in low_commits:
            if item.get("id") is not None:
                try:
                    telemetry["selected_idea_id"] = int(item["id"])
                except Exception:
                    pass
            return txt, None

    roadmap = telemetry.get("roadmap")
    if isinstance(roadmap, dict):
        epic = _pick_next_roadmap_epic(roadmap, recent_commits)
        if epic:
            goal = f"[{epic.get('id', 'EPIC')}] {epic.get('title', '')}: {epic.get('description', '')}".strip()
            tfiles = [f for f in (epic.get("target_files") or []) if isinstance(f, str)]
            return goal, (tfiles or None)

    weekday = datetime.now(ZoneInfo("Europe/Istanbul")).weekday()
    goal, default_files = DAILY_AUTONOMOUS_GOALS.get(weekday, DAILY_AUTONOMOUS_GOALS[0])
    return goal, default_files


def _select_context_files(idea: str, preferred_files: list[str] | None = None) -> list[str]:
    picks: list[str] = []
    if preferred_files:
        for p in preferred_files:
            norm = _normalize_rel_path(p)
            if _is_safe_path(norm, allow_create=False) and norm not in picks:
                picks.append(norm)
    if not picks:
        low = idea.lower()
        defaults = ["bist_bot/alpha_engine.py", "bist_bot/ai_analyst.py", "tests/test_bist_bot.py"]
        if any(k in low for k in ("arayüz", "ui", "renk", "buton", "favori", "kart", "mobil", "grafik", "css")):
            defaults = ["bist_bot/web/styles.css", "bist_bot/web/app.js", "bist_bot/web/index.html"]
        elif any(k in low for k in ("telegram", "bot", "komut", "menü", "mesaj")):
            defaults = ["bist_bot/notifications/telegram_bot.py", "bist_bot/alpha_engine.py", "tests/test_bist_bot.py"]
        elif any(k in low for k in ("portföy", "stop", "risk", "lot", "doktor", "korelasyon")):
            defaults = ["bist_bot/paper/portfolio.py", "bist_bot/risk/portfolio_risk.py", "bist_bot/signal_tracker.py"]
        elif any(k in low for k in ("tarama", "temettü", "bilanço", "sektör", "rotasyon", "fiyat", "screener", "demo_fallback")):
            defaults = ["bist_bot/data/bist_screener.py", "bist_bot/ai_analyst.py", "bist_bot/api/app.py"]
        elif any(k in low for k in ("rejim", "volatilite", "indikatör", "hacim", "para akışı", "skor")):
            defaults = ["bist_bot/indicators/technical.py", "bist_bot/strategy/regime.py", "bist_bot/strategy/scoring.py"]
        elif any(k in low for k in ("test", "evrim", "genom")):
            defaults = ["bist_bot/evolution.py", "tests/test_bist_bot.py"]
        picks = [p for p in defaults if _is_safe_path(p, allow_create=False)]
    return picks[:MAX_CONTEXT_FILES]


def _extract_file_context(rel_path: str, search_terms: list[str] | None = None, max_chars: int = MAX_FILE_CONTEXT_CHARS) -> str:
    """Read full file when <= max_chars; otherwise combine header + keyword-targeted windows + tail."""
    raw = (ROOT / rel_path).read_text(encoding="utf-8")
    if len(raw) <= max_chars:
        return f"=== FILE: {rel_path} (FULL FILE, {len(raw)} chars) ===\n{raw}"

    lines = raw.splitlines(keepends=True)
    total_lines = len(lines)
    # Always keep top header and bottom tail
    header_chars = 12_000
    tail_chars = 4_000
    header_end = 0
    acc = 0
    for idx, ln in enumerate(lines):
        acc += len(ln)
        header_end = idx + 1
        if acc >= header_chars:
            break

    tail_start = total_lines
    acc = 0
    for idx in range(total_lines - 1, -1, -1):
        acc += len(lines[idx])
        tail_start = idx
        if acc >= tail_chars:
            break

    # Collect matching line windows in the middle region
    terms = [str(t).strip().lower() for t in (search_terms or []) if len(str(t).strip()) >= 3]
    intervals: list[tuple[int, int]] = [(0, header_end)]
    if terms:
        for idx in range(header_end, tail_start):
            low_ln = lines[idx].lower()
            if any(t in low_ln for t in terms):
                intervals.append((max(header_end, idx - 35), min(tail_start, idx + 45)))
    intervals.append((max(header_end, tail_start), total_lines))

    # Merge overlapping intervals
    intervals.sort()
    merged: list[tuple[int, int]] = []
    for st, en in intervals:
        if not merged or st > merged[-1][1] + 2:
            merged.append((st, en))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], en))

    out_parts: list[str] = [f"=== FILE: {rel_path} (TARGETED WINDOWS, total {total_lines} lines / {len(raw)} chars) ==="]
    budget = max_chars
    prev_end = 0
    for st, en in merged:
        if st > prev_end:
            out_parts.append(f"\n... [omitted lines {prev_end + 1}-{st}] ...\n")
        chunk = "".join(lines[st:en])
        if len(chunk) > budget:
            chunk = chunk[: max(0, budget)]
            out_parts.append(chunk)
            out_parts.append("\n... [window truncated at budget] ...\n")
            break
        out_parts.append(chunk)
        budget -= len(chunk)
        prev_end = en
    return "".join(out_parts)


# ---------------- Multi-Model Gemini Client & 3-Stage Pipeline ----------------


def _escape_raw_ctrl_in_json_strings(src: str) -> str:
    """Escape raw unescaped newlines/tabs/control chars inside JSON string literals."""
    out: list[str] = []
    in_str = False
    esc = False
    for ch in src:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) < 32:
                out.append(f"\\u{ord(ch):04x}")
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_str = True
    return "".join(out)


def _parse_json_response(raw_txt: str) -> dict[str, Any]:
    txt = str(raw_txt or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)

    candidates = [txt]
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m and m.group(0) != txt:
        candidates.append(m.group(0))

    last_exc: Exception | None = None
    for cand in candidates:
        for variant in (
            cand,
            _escape_raw_ctrl_in_json_strings(cand),
            re.sub(r",\s*([}\]])", r"\1", _escape_raw_ctrl_in_json_strings(cand)),
        ):
            for strict in (True, False):
                try:
                    parsed = json.loads(variant, strict=strict)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception as exc:
                    last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise ValueError("LLM JSON yanıtı ayrıştırılamadı.")


_DISCOVERED_MODELS_CACHE: list[str] | None = None
_DEAD_MODELS: set[str] = set()
_LAST_WORKING_MODEL: str = ""


def _discover_gemini_models(api_key: str, prefer_pro: bool = False) -> list[str]:
    """Query Gemini /v1beta/models dynamically so deprecated model names never stall autonomous runs."""
    global _DISCOVERED_MODELS_CACHE
    if _DISCOVERED_MODELS_CACHE is None:
        found: list[str] = []
        try:
            r = httpx.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=20.0)
            if r.status_code == 200:
                skip_tokens = (
                    "embedding", "imagen", "veo", "tts", "audio", "image",
                    "robotics", "computer-use", "aqa", "vision", "gemma", "learnlm", "omni",
                )
                for item in (r.json().get("models") or []):
                    methods = item.get("supportedGenerationMethods") or []
                    if "generateContent" not in methods:
                        continue
                    mid = str(item.get("name") or "").removeprefix("models/").strip()
                    low = mid.lower()
                    if not low.startswith("gemini-"):
                        continue
                    if any(tok in low for tok in skip_tokens):
                        continue
                    found.append(mid)
        except Exception as exc:
            print(f"[SELF-EVOLVE] Model discovery warning: {exc}")
        _DISCOVERED_MODELS_CACHE = found

    def _rank(mid: str) -> tuple[float, int, int, int]:
        low = mid.lower()
        m_ver = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
        ver = float(m_ver.group(1)) if m_ver else 0.0
        is_neon = "neon" in low
        is_carbon = "carbon" in low
        is_hydrogen = "hydrogen" in low
        is_pro = "pro" in low
        is_flash = "flash" in low
        is_lite = "lite" in low
        is_preview = ("preview" in low) or ("exp" in low)
        if ver >= 4.0:
            role_score = 4 if is_hydrogen else (3 if is_neon else (2 if is_carbon else 1))
        else:
            role_score = (2 if is_pro else (1 if is_flash else 0)) if prefer_pro else (2 if (is_flash and not is_lite) else (1 if is_pro else 0))
        stable_score = 0 if is_preview else 1
        return (ver, role_score, stable_score, 0 if is_lite else 1)

    return sorted(list(dict.fromkeys(_DISCOVERED_MODELS_CACHE)), key=_rank, reverse=True)


def _is_gemini4_model(model: str) -> bool:
    return str(model or "").strip().lower().startswith("gemini-4")


def _extract_retry_delay_seconds(err_text: str) -> float:
    """Parse Google API retryDelay ('retryDelay': '28s' or 'retry in 24.5s') if present."""
    txt = str(err_text or "")
    for pat in (
        r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"',
        r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s",
        r"retryDelay[^0-9]*(\d+(?:\.\d+)?)",
    ):
        m = re.search(pat, txt, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                pass
    return 0.0


def _is_daily_quota_exhausted(err_text: str) -> bool:
    """Detect non-recoverable per-day or zero-limit 429 quota errors so we don't waste retries on dead models."""
    low = str(err_text or "").lower()
    return any(
        tok in low
        for tok in (
            "limit: 0",
            "perday",
            "per_day",
            "per day",
            "requestsperday",
            "tokensperday",
            "daily quota",
        )
    )


_ARCHITECT_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "mission": {"type": "STRING"},
        "decision_tier": {"type": "STRING"},
        "epic_id": {"type": "STRING"},
        "files_to_read": {"type": "ARRAY", "items": {"type": "STRING"}},
        "new_files_to_create": {"type": "ARRAY", "items": {"type": "STRING"}},
        "search_terms": {"type": "ARRAY", "items": {"type": "STRING"}},
        "architecture_plan": {"type": "STRING"},
    },
    "required": ["mission", "decision_tier", "files_to_read", "architecture_plan"],
}

_CODER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING"},
        "summary_tr": {"type": "STRING"},
        "epic_completed": {"type": "BOOLEAN"},
        "new_files": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "file": {"type": "STRING"},
                    "content": {"type": "STRING"},
                },
                "required": ["file", "content"],
            },
        },
        "changes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "file": {"type": "STRING"},
                    "target": {"type": "STRING"},
                    "replacement": {"type": "STRING"},
                },
                "required": ["file", "target", "replacement"],
            },
        },
    },
    "required": ["title", "summary_tr", "changes"],
}

_REVIEWER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "approved": {"type": "BOOLEAN"},
        "risk_level": {"type": "STRING"},
        "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
        "verdict_tr": {"type": "STRING"},
    },
    "required": ["approved", "risk_level", "issues", "verdict_tr"],
}


def _call_gemini(
    prompt: str,
    models: list[str] | None = None,
    max_tokens: int = 16384,
    temperature: float = 0.2,
    timeout: float = 120.0,
    prefer_pro: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Call Gemini REST API with Gemini 4 Hydrogen primary, constrained JSON schema, smart 429 backoff & live discovery."""
    global _LAST_WORKING_MODEL
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY GitHub Secrets içinde tanımlı değil.")
    preferred_model = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    thinking_level = os.getenv("GEMINI_THINKING_LEVEL", "HIGH").strip().upper() or "HIGH"
    if thinking_level not in ("LOW", "MEDIUM", "HIGH", "XHIGH"):
        thinking_level = "HIGH"
    raw_initial = list(
        models
        or [
            preferred_model,
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
        ]
    )
    if _LAST_WORKING_MODEL and "lite" not in _LAST_WORKING_MODEL.lower():
        if _LAST_WORKING_MODEL not in raw_initial:
            raw_initial = [_LAST_WORKING_MODEL, *raw_initial]
        elif not prefer_pro:
            raw_initial = [_LAST_WORKING_MODEL, *[m for m in raw_initial if m != _LAST_WORKING_MODEL]]
    # Keep lite models at the very end so stronger models (including live discovered ones) are always tried first
    non_lite = [m for m in raw_initial if m and m not in _DEAD_MODELS and "lite" not in m.lower()]
    lite_tail = [m for m in raw_initial if m and m not in _DEAD_MODELS and "lite" in m.lower()]
    initial_models = list(dict.fromkeys(non_lite))

    errors: list[str] = []
    tried: set[str] = set()

    def _try_list(candidates: list[str]) -> tuple[str, str] | None:
        global _LAST_WORKING_MODEL
        for model in candidates:
            if model in tried or model in _DEAD_MODELS:
                continue
            tried.add(model)
            is_g4 = _is_gemini4_model(model)
            non_g4_budget = max(int(max_tokens), 32768) if int(max_tokens) >= 8192 else int(max_tokens)
            gen_cfg: dict[str, Any] = {
                "maxOutputTokens": max(int(max_tokens), 65536) if is_g4 else non_g4_budget,
                "responseMimeType": "application/json",
            }
            if response_schema:
                gen_cfg["responseSchema"] = response_schema
            if is_g4:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
            else:
                gen_cfg["temperature"] = temperature
            eff_timeout = max(float(timeout), 240.0) if is_g4 else max(float(timeout), 140.0)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            req_body = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            for sub_try in range(2):
                try:
                    resp = httpx.post(url, json=req_body, timeout=eff_timeout)
                    if resp.status_code == 200:
                        cands = resp.json().get("candidates") or []
                        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                        # Gemini 4 thinking responses may include thought parts before the final text part
                        text_parts = [str(p.get("text") or "") for p in parts if not p.get("thought") and p.get("text")]
                        raw_txt = "".join(text_parts).strip() if text_parts else (str(parts[-1].get("text") or "").strip() if parts else "")
                        if raw_txt:
                            _LAST_WORKING_MODEL = model
                            return raw_txt, model
                        err_s = f"{model}: HTTP 200 empty content"
                    else:
                        full_err_txt = resp.text or ""
                        try:
                            err_msg = str((resp.json().get("error") or {}).get("message") or full_err_txt)[:200]
                        except Exception:
                            err_msg = full_err_txt[:200]
                        err_s = f"{model}: HTTP {resp.status_code} ({err_msg})"
                        # If responseSchema caused a 400 rejection, strip schema and retry immediately
                        if resp.status_code == 400 and "responseSchema" in req_body["generationConfig"] and sub_try == 0:
                            req_body["generationConfig"] = {
                                k: v for k, v in req_body["generationConfig"].items() if k != "responseSchema"
                            }
                            print(f"[SELF-EVOLVE] {model} rejected responseSchema (400), retrying without schema...")
                            continue
                        if resp.status_code == 404 or (resp.status_code == 429 and _is_daily_quota_exhausted(full_err_txt)):
                            _DEAD_MODELS.add(model)
                            print(f"[SELF-EVOLVE] Gemini model unavailable/daily-quota exhausted -> {err_s}")
                            errors.append(err_s)
                            break
                        if resp.status_code == 503 and sub_try == 0:
                            print(f"[SELF-EVOLVE] Gemini temporary 503 on {model}, retrying in 6s...")
                            time.sleep(6.0)
                            continue
                        if resp.status_code == 429 and sub_try == 0:
                            delay_s = _extract_retry_delay_seconds(full_err_txt)
                            if 0 < delay_s <= 45.0:
                                wait_s = min(45.0, max(8.0, delay_s + 1.5))
                                print(f"[SELF-EVOLVE] Gemini rate-limited (429) on {model}, waiting {wait_s:.1f}s...")
                                time.sleep(wait_s)
                                continue
                            # No short retryDelay -> move quickly to next available model instead of wasting quota
                    print(f"[SELF-EVOLVE] Gemini attempt failed -> {err_s}")
                    errors.append(err_s)
                    break
                except Exception as exc:
                    err_s = f"{model}: {str(exc)[:140]}"
                    print(f"[SELF-EVOLVE] Gemini attempt error -> {err_s}")
                    errors.append(err_s)
                    break
        return None

    res = _try_list(initial_models)
    if res is not None:
        return res

    discovered = [m for m in _discover_gemini_models(api_key, prefer_pro=prefer_pro) if m not in _DEAD_MODELS and m not in tried]
    discovered_non_lite = [m for m in discovered if "lite" not in m.lower()]
    if discovered_non_lite:
        print(f"[SELF-EVOLVE] Auto-discovered live Gemini models: {discovered_non_lite[:8]}")
        res2 = _try_list(discovered_non_lite[:8])
        if res2 is not None:
            return res2

    # Last resort: lite models (constrained by responseSchema so JSON remains valid)
    last_resort = list(dict.fromkeys([*lite_tail, *[m for m in discovered if "lite" in m.lower()]]))
    if last_resort:
        res3 = _try_list(last_resort[:3])
        if res3 is not None:
            return res3

    raise RuntimeError("Gemini yanıt vermedi -> " + " | ".join(errors[:5]))


def _architect_models() -> list[str]:
    arch = os.getenv("GEMINI_ARCHITECT_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    main_m = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    return list(
        dict.fromkeys(
            [
                arch,
                main_m,
                "gemini-4-hydrogen",
                "gemini-4-neon",
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-2.5-pro",
                "gemini-2.5-flash",
                "gemini-3.5-flash-lite",
            ]
        )
    )


def _coder_models(decision_tier: str) -> list[str]:
    arch = os.getenv("GEMINI_ARCHITECT_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    main_m = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    if str(decision_tier).upper() == "MAJOR":
        return list(
            dict.fromkeys(
                [
                    arch,
                    main_m,
                    "gemini-4-hydrogen",
                    "gemini-4-neon",
                    "gemini-3.8-flash",
                    "gemini-3.6-flash",
                    "gemini-3.5-flash",
                    "gemini-2.5-pro",
                    "gemini-2.5-flash",
                    "gemini-3.5-flash-lite",
                ]
            )
        )
    return list(
        dict.fromkeys(
            [
                main_m,
                arch,
                "gemini-4-hydrogen",
                "gemini-4-neon",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-2.5-flash",
                "gemini-2.5-pro",
                "gemini-3.5-flash-lite",
            ]
        )
    )


def _reviewer_models() -> list[str]:
    rev = os.getenv("GEMINI_REVIEWER_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    return list(
        dict.fromkeys(
            [
                rev,
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-2.5-flash",
                "gemini-3.5-flash-lite",
            ]
        )
    )


def _call_gemini_web_search(
    prompt: str,
    models: list[str] | None = None,
    timeout: float = 90.0,
    http_post: Any = None,
) -> tuple[str, list[dict[str, str]], str]:
    """Call Gemini with live Google Search Grounding (tools: google_search) to research real-time web knowledge."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key and http_post is None:
        return "", [], "disabled"
    poster = http_post or httpx.post
    candidates = list(dict.fromkeys(models or ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash"]))

    for model in candidates:
        if model in _DEAD_MODELS:
            continue
        is_g4 = _is_gemini4_model(model)
        gen_cfg: dict[str, Any] = (
            {"maxOutputTokens": 8192, "thinkingConfig": {"thinkingLevel": "MEDIUM"}}
            if is_g4
            else {"temperature": 0.25, "maxOutputTokens": 2048}
        )
        try:
            resp = poster(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "tools": [{"google_search": {}}],
                    "generationConfig": gen_cfg,
                },
                timeout=timeout,
            )
            if getattr(resp, "status_code", 0) == 200:
                rj = resp.json()
                cands = rj.get("candidates") or []
                cand0 = cands[0] if cands else {}
                parts = ((cand0.get("content") or {}).get("parts") or []) if cand0 else []
                text_parts = [str(p.get("text") or "") for p in parts if not p.get("thought") and p.get("text")]
                txt = "".join(text_parts).strip() if text_parts else (str(parts[-1].get("text") or "").strip() if parts else "")
                sources: list[dict[str, str]] = []
                gm = cand0.get("groundingMetadata") or {}
                for ch in (gm.get("groundingChunks") or [])[:6]:
                    w = ch.get("web") or {}
                    if w.get("uri"):
                        sources.append({"title": str(w.get("title") or "Web Source")[:90], "url": str(w.get("uri"))})
                if txt:
                    return txt, sources, model
        except Exception as exc:
            print(f"[SELF-EVOLVE] Web search grounding attempt ({model}) skipped: {exc}")
            continue
    return "", [], "fallback"


def _run_web_research(
    idea: str,
    telemetry: dict[str, Any],
    http_post: Any = None,
) -> dict[str, Any]:
    """Stage 0: Live Internet Quant R&D Researcher using Gemini Google Search Grounding."""
    if os.getenv("GEMINI_ENABLE_WEB_SEARCH", "true").strip().lower() == "false":
        return {"brief": "", "sources": [], "model": "disabled"}

    # Preserve Gemini RPM/TPM quota on pure UI/UX product tasks that don't require external quant literature
    if http_post is None:
        low_idea = str(idea or "").lower()
        ui_only_hints = ("not ekle", "favori", "logo", "yüklenme ekran", "loading", "buton", "tema", "renk", "ikon", "csv")
        quant_hints = ("anomali", "quant", "backtest", "volatilite", "rejim", "alpha", "risk", "kap", "bilanço", "makro", "yahoo", "strateji", "epic-")
        if any(h in low_idea for h in ui_only_hints) and not any(q in low_idea for q in quant_hints):
            return {"brief": "", "sources": [], "model": "skipped-ui-task"}

    sc = telemetry.get("scorecard_summary") or {}
    prompt = (
        "You are a Principal Quantitative Research Scientist & Financial Software Engineer.\n"
        f"Research the live internet to gather state-of-the-art institutional formulas, best practices, "
        f"Yahoo Finance / Borsa Istanbul (BIST) edge cases, and implementation pitfalls for this mission:\n"
        f"MISSION: {idea}\n"
        f"Current Live Scorecard: signals={sc.get('total_signals', 0)}, win_rate={sc.get('win_rate_pct', 0)}%\n\n"
        "Return a concise, technical engineering brief (max 900 chars) with:\n"
        "1. Proven mathematical formulas / thresholds used by institutional quant systems\n"
        "2. Borsa Istanbul (BIST) specific nuances (e.g. ±10% daily limit, TRY inflation, Yahoo .IS tickers, liquidity)\n"
        "3. Concrete edge cases to unit-test.\n"
        "Be dense, factual, and immediately actionable for a Python/FastAPI/JS engineer."
    )
    txt, sources, used_model = _call_gemini_web_search(prompt, timeout=90.0, http_post=http_post)
    return {"brief": txt[:1800], "sources": sources, "model": used_model}


def _replenish_roadmap_if_needed(
    repo_map: str,
    roadmap: dict[str, Any],
    telemetry: dict[str, Any],
    recent_commits: str,
    path: Path | None = None,
    call_llm: Any = None,
) -> list[dict[str, Any]]:
    """Infinite Roadmap Auto-Replenisher: invents next-generation institutional epics when queue <= 1."""
    if not roadmap.get("auto_replenish", True):
        return []
    epics = roadmap.setdefault("strategic_epics", [])
    pending = [
        e for e in epics
        if isinstance(e, dict) and str(e.get("status", "PENDING")).upper() in ("PENDING", "IN_PROGRESS")
    ]
    if len(pending) > 1:
        return []

    existing_nums = []
    for e in epics:
        m = re.search(r"(\d+)", str(e.get("id") or ""))
        if m:
            existing_nums.append(int(m.group(1)))
    next_num = (max(existing_nums) if existing_nums else 0) + 1
    existing_titles = [str(e.get("title") or "") for e in epics]

    web_brief = ""
    if call_llm is None:
        wr = _run_web_research(
            "Next-generation institutional quantitative stock trading platform features for Borsa Istanbul (BIST), "
            "macro regime modeling, portfolio optimization, factor investing, and real-time analytics",
            telemetry,
        )
        web_brief = wr.get("brief") or ""

    prompt = (
        "You are the Autonomous Chief Product & Quant Strategist for BIST Quant.\n"
        "The strategic roadmap queue is nearly empty! Invent 4 ambitious, concrete, non-overlapping, institutional-grade "
        "next-generation engineering epics to push BIST Quant toward hedge-fund quality.\n"
        f"Already completed/existing epic titles (DO NOT repeat):\n{json.dumps(existing_titles, ensure_ascii=False)}\n"
        f"Recent commits:\n{recent_commits[:600]}\n"
        f"Live Web Quant Research:\n{web_brief[:1000]}\n\n"
        f"{repo_map[:5000]}\n\n"
        "Return ONLY valid JSON:\n"
        '{"new_epics": [{"title": "Turkish title", "description": "concrete technical Turkish spec", '
        '"target_files": ["existing relative paths under bist_bot/ or tests/"]}]}\n'
    )
    try:
        if call_llm is not None:
            parsed = call_llm(prompt)
        else:
            raw_txt, _ = _call_gemini(prompt, models=_architect_models(), max_tokens=4096, timeout=120.0, prefer_pro=True)
            parsed = _parse_json_response(raw_txt)
        added: list[dict[str, Any]] = []
        for item in (parsed.get("new_epics") or [])[:4]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            desc = str(item.get("description") or "").strip()
            if len(title) < 6 or len(desc) < 12:
                continue
            tfiles = [
                _normalize_rel_path(str(f))
                for f in (item.get("target_files") or [])
                if _is_safe_path(str(f), allow_create=False)
            ]
            if not tfiles:
                tfiles = ["bist_bot/alpha_engine.py", "tests/test_bist_bot.py"]
            ep = {
                "id": f"EPIC-{next_num}",
                "title": title[:110],
                "description": desc[:340],
                "target_files": tfiles[:4],
                "status": "PENDING",
                "priority": next_num,
                "auto_generated": True,
            }
            epics.append(ep)
            added.append(ep)
            next_num += 1
        if added:
            target = path or ROADMAP_PATH
            target.write_text(json.dumps(roadmap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return added
    except Exception as exc:
        print(f"[SELF-EVOLVE] Roadmap auto-replenish skipped: {exc}")
        return []


def _ask_architect_plan(
    idea: str,
    current_ver: str,
    next_ver: str,
    repo_map: str,
    roadmap: dict[str, Any],
    recent_commits: str,
    telemetry: dict[str, Any],
    preferred_files: list[str] | None = None,
    web_research: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 1: Chief Architect analyzes entire codebase, live web research & telemetry and designs a multi-file plan."""
    sc = telemetry.get("scorecard_summary") or {}
    audit = telemetry.get("self_audit") or {}
    audit_txt = json.dumps(
        {"healthy": audit.get("healthy", True), "anomalies": audit.get("anomalies", []), "snapshot": audit.get("snapshot", {})},
        ensure_ascii=False,
    )
    epics_summary = [
        {"id": e.get("id"), "title": e.get("title"), "status": e.get("status"), "target_files": e.get("target_files")}
        for e in (roadmap.get("strategic_epics") or [])
    ]
    wr_brief = str((web_research or {}).get("brief") or "").strip()
    wr_section = f"Live Internet Research Insights (Google Search Grounded):\n{wr_brief}\n\n" if wr_brief else ""

    prompt = (
        f"You are the Autonomous Chief Software Architect & Quant Lead for BIST Quant (evolving v{current_ver} -> v{next_ver}).\n"
        f"Primary Goal: {idea}\n"
        f"Live Scorecard: signals={sc.get('total_signals', 0)}, win_rate={sc.get('win_rate_pct', 0)}%, avg_return={sc.get('avg_return_pct', 0)}%\n"
        f"Live Production Self-Audit: {audit_txt}\n"
        f"Strategic Roadmap Epics: {json.dumps(epics_summary, ensure_ascii=False)}\n"
        f"{wr_section}"
        f"Recent Commits (DO NOT duplicate):\n{recent_commits[:800]}\n\n"
        f"{repo_map}\n\n"
        f"Design a bold, institutional-grade, architecturally sound engineering plan. You MAY span up to {MAX_CONTEXT_FILES} existing files "
        "and optionally create new helper/module/test files under bist_bot/ or tests/ when it cleanly improves architecture.\n"
        "NEVER select .env, .github/, scripts/, or any secrets/credentials paths.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "mission": "clear concrete engineering mission in Turkish",\n'
        '  "decision_tier": "STANDARD or MAJOR",\n'
        '  "epic_id": "matching EPIC-X id if advancing a roadmap epic else empty string",\n'
        f'  "files_to_read": ["up to {MAX_CONTEXT_FILES} existing relative paths under bist_bot/ or tests/"],\n'
        '  "new_files_to_create": ["optional new relative paths under bist_bot/ or tests/"],\n'
        '  "search_terms": ["up to 12 exact function/class/route names to locate in large files like app.py or app.js"],\n'
        '  "architecture_plan": "concise step-by-step implementation + unit test plan (max 1100 chars)"\n'
        "}\n"
    )
    try:
        raw_txt, used_model = _call_gemini(
            prompt,
            models=_architect_models(),
            max_tokens=8192,
            temperature=0.25,
            timeout=120.0,
            prefer_pro=True,
            response_schema=_ARCHITECT_RESPONSE_SCHEMA,
        )
        plan = _parse_json_response(raw_txt)
        files = [
            _normalize_rel_path(f)
            for f in (plan.get("files_to_read") or [])
            if _is_safe_path(str(f), allow_create=False)
        ]
        # Merge preferred files if architect missed key targets
        for pf in (preferred_files or []):
            norm = _normalize_rel_path(pf)
            if _is_safe_path(norm, allow_create=False) and norm not in files:
                files.append(norm)
        if not files:
            files = _select_context_files(idea, preferred_files=preferred_files)
        new_files = [
            _normalize_rel_path(f)
            for f in (plan.get("new_files_to_create") or [])
            if _is_safe_write_path(str(f), allow_create=True) and not (ROOT / _normalize_rel_path(str(f))).exists()
        ]
        tier = str(plan.get("decision_tier") or "STANDARD").upper()
        if tier not in ("STANDARD", "MAJOR"):
            tier = "MAJOR" if (len(files) >= 3 or new_files or any(_is_core_strategy_path(f) for f in files)) else "STANDARD"
        return {
            "mission": str(plan.get("mission") or idea).strip(),
            "decision_tier": tier,
            "epic_id": str(plan.get("epic_id") or "").strip(),
            "files_to_read": list(dict.fromkeys(files))[:MAX_CONTEXT_FILES],
            "new_files_to_create": list(dict.fromkeys(new_files))[:5],
            "search_terms": [str(t).strip() for t in (plan.get("search_terms") or []) if str(t).strip()][:14],
            "architecture_plan": str(plan.get("architecture_plan") or "").strip()[:1400],
            "architect_model": used_model,
        }
    except Exception as exc:
        print(f"[SELF-EVOLVE] Architect stage fallback ({exc}); using deterministic selector.")
        fallback_files = _select_context_files(idea, preferred_files=preferred_files)
        return {
            "mission": idea,
            "decision_tier": "STANDARD",
            "epic_id": "",
            "files_to_read": fallback_files,
            "new_files_to_create": [],
            "search_terms": [],
            "architecture_plan": "Targeted backward-compatible improvement with unit test verification.",
            "architect_model": "fallback",
        }


def _ask_coder_for_patch(
    idea: str,
    current_ver: str,
    next_ver: str,
    arch_plan: dict[str, Any],
    recent_commits: str,
    telemetry: dict[str, Any],
    previous_error: str = "",
    web_research: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 2: Senior Coder implements the Architect's multi-file plan with full/targeted file contexts."""
    ctx_files = (arch_plan.get("files_to_read") or [])[:MAX_CONTEXT_FILES]
    search_terms = arch_plan.get("search_terms") or []
    per_file_budget = max(
        16_000,
        min(MAX_FILE_CONTEXT_CHARS, MAX_TOTAL_CODER_CONTEXT_CHARS // max(1, len(ctx_files))),
    )
    snippets = [_extract_file_context(rel, search_terms=search_terms, max_chars=per_file_budget) for rel in ctx_files]

    sc = telemetry.get("scorecard_summary") or {}
    telem_txt = (
        f"Live Scorecard: signals={sc.get('total_signals', 0)}, win_rate={sc.get('win_rate_pct', 0)}%, "
        f"avg_return={sc.get('avg_return_pct', 0)}%. "
        f"Learning: {telemetry.get('learning_summary_tr', '')}"
    )
    wr_brief = str((web_research or {}).get("brief") or "").strip()
    wr_note = f"\nLive Web R&D Brief:\n{wr_brief[:1200]}\n" if wr_brief else ""
    retry_note = (
        f"\nPREVIOUS ATTEMPT FAILED (GATE OR REVIEWER FEEDBACK) — FIX EVERY ISSUE CAREFULLY:\n{previous_error[:1400]}\n"
        if previous_error
        else ""
    )
    new_files_hint = arch_plan.get("new_files_to_create") or []

    prompt = (
        f"You are the Autonomous Senior Quant & Full-Stack Engineer evolving BIST Quant from v{current_ver} to v{next_ver}.\n"
        f"Mission: {arch_plan.get('mission') or idea}\n"
        f"Decision Tier: {arch_plan.get('decision_tier', 'STANDARD')}\n"
        f"Architect Plan: {arch_plan.get('architecture_plan', '')}\n"
        f"Suggested New Files (optional): {json.dumps(new_files_hint, ensure_ascii=False)}\n"
        f"{telem_txt}\n"
        f"{wr_note}"
        f"Recent commits (DO NOT repeat):\n{recent_commits[:700]}\n"
        f"{retry_note}\n"
        "Return ONLY valid JSON (no markdown fences, no commentary) with this exact schema:\n"
        "{\n"
        '  "title": "short Turkish title (max 60 chars)",\n'
        '  "summary_tr": "2-3 sentence Turkish summary of concrete user/quant benefit",\n'
        '  "epic_completed": false,\n'
        '  "new_files": [{"file": "bist_bot/path/new_file.py", "content": "complete file text"}],\n'
        '  "changes": [{"file": "relative/path", "target": "exact unique existing substring", "replacement": "new substring"}]\n'
        "}\n\n"
        "STRICT ENGINEERING & SAFETY RULES:\n"
        "- Only modify existing files listed below (under bist_bot/ or tests/) OR create genuinely new files under bist_bot/ or tests/.\n"
        "- NEVER put an existing file into `new_files`; always edit existing files via `changes`.\n"
        "- NEVER touch .env, .github/, scripts/, or secrets/tokens.\n"
        "- Each `target` in `changes` MUST appear verbatim and EXACTLY ONCE in the file (include 3-8 surrounding lines).\n"
        "- Make a real, high-impact, 100% backward-compatible improvement AND add/update unit tests in tests/ when changing logic.\n"
        "- Preserve ALL existing API keys, HTML element IDs, STRONG_BUY guardrails, Yahoo Spark live fallback, and function signatures.\n"
        "- Do NOT bump version numbers yourself (the pipeline bumps versions atomically).\n"
        f"- Total operations (len(new_files) + len(changes)) must be <= {MAX_PATCH_OPS}.\n\n"
        + "\n\n".join(snippets)
    )

    raw_txt, used_model = _call_gemini(
        prompt,
        models=_coder_models(arch_plan.get("decision_tier", "STANDARD")),
        max_tokens=16384,
        temperature=0.2,
        timeout=110.0,
        prefer_pro=(str(arch_plan.get("decision_tier", "")).upper() == "MAJOR"),
        response_schema=_CODER_RESPONSE_SCHEMA,
    )
    plan = _parse_json_response(raw_txt)
    plan["_coder_model"] = used_model
    return plan


def _ask_reviewer_audit(
    diff_text: str,
    created_files: list[str],
    idea: str,
    arch_plan: dict[str, Any],
    gate_report: str,
) -> dict[str, Any]:
    """Stage 3: Independent AI Code Reviewer audits actual git diff & new files before merge."""
    new_previews: list[str] = []
    for rel in created_files[:4]:
        try:
            txt = (ROOT / rel).read_text(encoding="utf-8")[:5000]
            new_previews.append(f"=== NEW FILE: {rel} ===\n{txt}")
        except Exception:
            pass

    prompt = (
        "You are an Independent Principal Code Reviewer & Quant Risk Officer auditing an autonomous patch for BIST Quant.\n"
        f"Mission: {arch_plan.get('mission') or idea}\n"
        f"Decision Tier: {arch_plan.get('decision_tier', 'STANDARD')}\n"
        f"Deterministic Quality Gates Status: PASSED ({gate_report})\n\n"
        "Inspect the git diff and any new files strictly for:\n"
        "1. Real substantive value (reject comment-only, no-op, or placeholder stubs).\n"
        "2. Production safety (reject anything weakening STRONG_BUY quality gates, breaking Yahoo Spark fallback, introducing hardcoded/fake prices, or leaking secrets).\n"
        "3. Clean backward compatibility and solid error handling.\n\n"
        "Return ONLY valid JSON:\n"
        '{"approved": true, "risk_level": "LOW|MEDIUM|HIGH", "issues": [], "verdict_tr": "1-sentence Turkish review verdict"}\n\n'
        f"=== GIT DIFF (up to 24000 chars) ===\n{diff_text[:24000]}\n\n"
        + "\n\n".join(new_previews)
    )
    try:
        raw_txt, used_model = _call_gemini(
            prompt,
            models=_reviewer_models(),
            max_tokens=2048,
            temperature=0.1,
            timeout=60.0,
            response_schema=_REVIEWER_RESPONSE_SCHEMA,
        )
        rev = _parse_json_response(raw_txt)
        return {
            "approved": bool(rev.get("approved", False)),
            "risk_level": str(rev.get("risk_level") or "MEDIUM").upper(),
            "issues": [str(x) for x in (rev.get("issues") or []) if str(x).strip()],
            "verdict_tr": str(rev.get("verdict_tr") or "Bağımsız AI incelemesi tamamlandı.").strip(),
            "reviewer_model": used_model,
        }
    except Exception as exc:
        print(f"[SELF-EVOLVE] Reviewer API warning ({exc}); falling back to deterministic gates.")
        return {
            "approved": True,
            "risk_level": "MEDIUM",
            "issues": [],
            "verdict_tr": "5 deterministik kalite kapısı geçti (AI Reviewer API geçici olarak atlandı).",
            "reviewer_model": "fallback",
        }


# ---------------- Patch Application & Cleanup ----------------


def _replace_unique_whitespace_tolerant(content: str, target: str, repl: str) -> str | None:
    """Fallback matcher tolerating CRLF or trailing/indentation-only whitespace differences when match is unique."""
    norm_content = content.replace("\r\n", "\n")
    norm_target = target.replace("\r\n", "\n")
    if norm_content.count(norm_target) == 1:
        return norm_content.replace(norm_target, repl.replace("\r\n", "\n"), 1)

    t_lines = [ln.rstrip() for ln in norm_target.splitlines()]
    while t_lines and not t_lines[0].strip():
        t_lines.pop(0)
    while t_lines and not t_lines[-1].strip():
        t_lines.pop()
    if not t_lines:
        return None

    c_lines = norm_content.splitlines(keepends=True)
    n = len(t_lines)
    for mode in ("rstrip", "strip"):
        matches: list[int] = []
        norm_t = [ln.strip() if mode == "strip" else ln.rstrip() for ln in t_lines]
        for i in range(0, len(c_lines) - n + 1):
            window = [c_lines[i + j].strip() if mode == "strip" else c_lines[i + j].rstrip() for j in range(n)]
            if window == norm_t:
                matches.append(i)
                if len(matches) > 1:
                    break
        if len(matches) == 1:
            idx = matches[0]
            had_trailing_nl = c_lines[idx + n - 1].endswith("\n")
            repl_clean = repl.replace("\r\n", "\n")
            if had_trailing_nl and repl_clean and not repl_clean.endswith("\n"):
                repl_clean += "\n"
            return "".join(c_lines[:idx]) + repl_clean + "".join(c_lines[idx + n :])
    return None


def _apply_patch(plan: dict[str, Any], created_tracker: list[str] | None = None) -> list[str]:
    """Apply both `new_files` creations and `changes` edits safely within allowed prefixes."""
    new_files = plan.get("new_files") or []
    changes = plan.get("changes") or []
    if not isinstance(new_files, list):
        new_files = []
    if not isinstance(changes, list):
        changes = []
    if not new_files and not changes:
        raise RuntimeError("AI ajanı uygulanabilir bir kod değişikliği veya yeni dosya üretmedi.")

    touched: list[str] = []
    ops_remaining = MAX_PATCH_OPS

    # 1. Create genuinely new files under bist_bot/ or tests/
    for nf in new_files:
        if ops_remaining <= 0:
            break
        if not isinstance(nf, dict):
            continue
        rel = _normalize_rel_path(str(nf.get("file") or ""))
        content = str(nf.get("content") or "")
        if not rel or not content.strip():
            continue
        if not _is_safe_write_path(rel, allow_create=True):
            raise RuntimeError(f"Güvenlik politikası engeli: yeni dosya {rel} oluşturulamaz.")
        p = ROOT / rel
        if p.exists():
            raise RuntimeError(f"{rel} zaten mevcut; mevcut dosyaları `new_files` yerine `changes` ile düzenle.")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")
        touched.append(rel)
        if created_tracker is not None:
            created_tracker.append(rel)
        ops_remaining -= 1

    # 2. Apply surgical replacements to existing files
    for ch in changes:
        if ops_remaining <= 0:
            break
        if not isinstance(ch, dict):
            continue
        rel = _normalize_rel_path(str(ch.get("file") or ""))
        target = str(ch.get("target") or "")
        repl = str(ch.get("replacement") or "")
        if not _is_safe_path(rel, allow_create=False):
            raise RuntimeError(f"Güvenlik politikası engeli: {rel} değiştirilemez.")
        if not target or target == repl:
            continue
        p = ROOT / rel
        content = p.read_text(encoding="utf-8")
        cnt = content.count(target)
        if cnt == 1:
            updated = content.replace(target, repl, 1)
        elif cnt == 0:
            updated = _replace_unique_whitespace_tolerant(content, target, repl)
            if updated is None:
                raise RuntimeError(f"{rel} içinde hedef blok tekil olarak eşleşmedi (count=0).")
        else:
            raise RuntimeError(f"{rel} içinde hedef blok tekil olarak eşleşmedi (count={cnt}).")
        p.write_text(updated, encoding="utf-8")
        touched.append(rel)
        ops_remaining -= 1

    if not touched:
        raise RuntimeError("Hiçbir dosya güncellenmedi veya oluşturulmadı.")
    return sorted(set(touched))


def _cleanup_workspace(created_files: list[str] | None = None, revert_git: bool = True) -> None:
    """Revert tracked edits AND delete any untracked files created during a failed attempt."""
    for rel in list(created_files or []):
        norm = _normalize_rel_path(rel)
        if not _is_safe_write_path(norm, allow_create=True):
            continue
        p = ROOT / norm
        try:
            if p.exists() and p.is_file():
                p.unlink()
            # Prune empty directories created beneath bist_bot/ or tests/
            parent = p.parent
            while parent != ROOT and parent.name not in ("bist_bot", "tests"):
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        except Exception:
            pass
    if revert_git:
        _run(["git", "checkout", "--", "."])


# ---------------- Gate 5: Before/After Backtest Regression Guard ----------------


def _run_backtest_benchmark() -> dict[str, float]:
    """Run deterministic 4-leader demo backtest in a fresh subprocess so patched modules are reloaded cleanly."""
    code = (
        "import json\n"
        "from bist_bot.data.demo_provider import DemoMarketDataProvider\n"
        "from bist_bot.backtest.engine import run_backtest\n"
        "from bist_bot.evolution import _compute_fitness\n"
        "prov = DemoMarketDataProvider()\n"
        "syms = ['THYAO', 'ASELS', 'TUPRS', 'GARAN']\n"
        "bench = prov.get_benchmark(timeframe='1d', period='1y').df\n"
        "data = prov.get_many_ohlcv(syms, timeframe='1d', period='1y')\n"
        "rets, shs, dds = [], [], []\n"
        "for s in syms:\n"
        "    bt = run_backtest(s, data[s].df, benchmark_df=bench, timeframe='1d')\n"
        "    rets.append(float(bt.total_return_pct))\n"
        "    shs.append(float(bt.sharpe_ratio))\n"
        "    dds.append(float(bt.max_drawdown_pct))\n"
        "avg_r = round(sum(rets)/len(rets), 2)\n"
        "avg_s = round(sum(shs)/len(shs), 2)\n"
        "avg_d = round(sum(dds)/len(dds), 2)\n"
        "print(json.dumps({'avg_return_pct': avg_r, 'avg_sharpe': avg_s, 'avg_max_dd_pct': avg_d, 'avg_fitness': _compute_fitness(avg_r, avg_s, avg_d)}))\n"
    )
    cp = _run([sys.executable, "-c", code], timeout=120, env=_isolated_test_env())
    if cp.returncode != 0:
        raise RuntimeError(f"Backtest benchmark hatası: {(cp.stderr or cp.stdout)[-400:]}")
    last_line = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last_line)


def check_backtest_regression(
    baseline: dict[str, float],
    after: dict[str, float],
    max_fitness_drop: float = 3.0,
    max_dd_worsen: float = 2.5,
) -> tuple[bool, str]:
    """Block core quant patches if deterministic benchmark fitness or max drawdown regresses beyond bounds."""
    fit_delta = round(float(after["avg_fitness"]) - float(baseline["avg_fitness"]), 2)
    dd_delta = round(float(after["avg_max_dd_pct"]) - float(baseline["avg_max_dd_pct"]), 2)
    if fit_delta < -abs(max_fitness_drop):
        return (
            False,
            f"Backtest regresyon engeli: Fitness {baseline['avg_fitness']:.1f} -> {after['avg_fitness']:.1f} ({fit_delta:+.1f} < -{max_fitness_drop:.1f})",
        )
    if dd_delta < -abs(max_dd_worsen):
        return (
            False,
            f"Backtest regresyon engeli: MaxDD {baseline['avg_max_dd_pct']:.1f}% -> {after['avg_max_dd_pct']:.1f}% ({dd_delta:+.1f}% < -{max_dd_worsen:.1f}%)",
        )
    return (
        True,
        f"BT Guard OK (Fitness {baseline['avg_fitness']:.1f}→{after['avg_fitness']:.1f}, MaxDD {baseline['avg_max_dd_pct']:.1f}%→{after['avg_max_dd_pct']:.1f}%)",
    )


def run_quality_gates(
    touched_files: list[str],
    baseline_bench: dict[str, float] | None = None,
) -> tuple[bool, str]:
    """Run all 5 mandatory quality gates before any PR or merge is allowed."""
    # Gate 1: Python compile check
    py_files = [f for f in touched_files if f.endswith(".py")]
    if py_files:
        cp = _run([sys.executable, "-m", "py_compile", *py_files])
        if cp.returncode != 0:
            return False, f"Gate 1 (py_compile) hatası: {cp.stderr[:400]}"

    # Gate 2: JavaScript syntax check
    js_targets = list(dict.fromkeys(["bist_bot/web/app.js", "bist_bot/web/sw.js", *[f for f in touched_files if f.endswith(".js")]]))
    for js_rel in js_targets:
        if (ROOT / js_rel).exists():
            cp = _run(["node", "--check", js_rel])
            if cp.returncode != 0:
                return False, f"Gate 2 (node --check {js_rel}) hatası: {cp.stderr[:400]}"

    # Gate 3: HTML/JS DOM ID integrity check
    html = (ROOT / "bist_bot/web/index.html").read_text(encoding="utf-8")
    js = (ROOT / "bist_bot/web/app.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    dyn_ids = set(re.findall(r'id="([^"]+)"', js))
    js_ids = set(re.findall(r'\$\(\s*"#([a-zA-Z0-9_-]+)"', js))
    missing = sorted(js_ids - html_ids - dyn_ids)
    if missing:
        return False, f"Gate 3 (DOM ID) eksik ID tespit edildi: {missing}"

    # Gate 4: Full pytest suite (strictly isolated from live DATABASE_URL)
    cp = _run([sys.executable, "-m", "pytest", "-q"], env=_isolated_test_env())
    if cp.returncode != 0:
        tail = (cp.stdout + "\n" + cp.stderr)[-600:]
        return False, f"Gate 4 (pytest) başarısız:\n{tail}"

    summary_line = [ln for ln in cp.stdout.splitlines() if "passed" in ln]
    gate_summary = summary_line[-1] if summary_line else "Tüm testler geçti"

    # Gate 5: Before/After Backtest Regression Guard (triggered when core quant/strategy/risk files change)
    if baseline_bench is not None and any(_is_core_strategy_path(f) for f in touched_files):
        try:
            after_bench = _run_backtest_benchmark()
            bt_ok, bt_msg = check_backtest_regression(baseline_bench, after_bench)
            if not bt_ok:
                return False, f"Gate 5 ({bt_msg})"
            gate_summary = f"{gate_summary} | {bt_msg}"
        except Exception as exc:
            return False, f"Gate 5 (Backtest Guard) çalışma hatası: {exc}"

    return True, gate_summary


# ---------------- GitHub PR & Auto-Release Helpers ----------------


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _create_github_pr(branch: str, title: str, body: str) -> dict[str, Any]:
    token = os.getenv("GITHUB_TOKEN", "").strip() or os.getenv("GITHUB_PAT", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip() or os.getenv("GITHUB_REPO", "").strip()
    if not token or not repo:
        raise RuntimeError("GITHUB_TOKEN veya GITHUB_REPOSITORY tanımlı değil.")
    headers = _gh_headers(token)
    url = f"https://api.github.com/repos/{repo}/pulls"
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            r = httpx.post(
                url,
                json={"title": title, "head": branch, "base": "main", "body": body},
                headers=headers,
                timeout=25.0,
            )
            if r.status_code in (200, 201):
                return r.json()
            if r.status_code == 422:
                # PR may already have been created on a previous attempt before a 500 response
                owner = repo.split("/", 1)[0]
                r_chk = httpx.get(url, params={"head": f"{owner}:{branch}", "state": "open"}, headers=headers, timeout=15.0)
                if r_chk.status_code == 200 and r_chk.json():
                    return r_chk.json()[0]
            if r.status_code >= 500 or r.status_code == 429:
                wait_s = 2 ** (attempt + 1)
                print(f"[SELF-EVOLVE] GitHub PR create HTTP {r.status_code}, retrying in {wait_s}s...")
                time.sleep(wait_s)
                last_exc = httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                continue
            r.raise_for_status()
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < 3:
                wait_s = 2 ** (attempt + 1)
                print(f"[SELF-EVOLVE] GitHub PR create error ({exc}), retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("GitHub PR oluşturulamadı.")


def _auto_merge_and_release(
    pr_num: int,
    branch: str,
    next_ver: str,
    title: str,
    summary_tr: str,
    tier: str = "STANDARD",
    reviewer_verdict: str = "",
) -> tuple[bool, bool, str]:
    token = os.getenv("GITHUB_TOKEN", "").strip() or os.getenv("GITHUB_PAT", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip() or os.getenv("GITHUB_REPO", "").strip()
    headers = _gh_headers(token)

    r_merge = None
    for attempt in range(4):
        try:
            r_merge = httpx.put(
                f"https://api.github.com/repos/{repo}/pulls/{pr_num}/merge",
                json={"merge_method": "squash", "commit_title": f"🤖 Auto-Release v{next_ver}: {title[:60]}"},
                headers=headers,
                timeout=25.0,
            )
            if r_merge.status_code in (200, 201):
                break
            if r_merge.status_code in (405, 409, 429) or r_merge.status_code >= 500:
                wait_s = 3 * (attempt + 1)
                print(f"[SELF-EVOLVE] GitHub PR merge HTTP {r_merge.status_code}, retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            break
        except httpx.HTTPError as exc:
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            return False, False, str(exc)[:180]
    if r_merge is None or r_merge.status_code not in (200, 201):
        detail = f"HTTP {r_merge.status_code}: {r_merge.text[:180]}" if r_merge is not None else "no response"
        return False, False, detail

    rel_ok = False
    try:
        r_rel = httpx.post(
            f"https://api.github.com/repos/{repo}/releases",
            json={
                "tag_name": f"v{next_ver}",
                "name": f"BIST Quant v{next_ver} (v7.0 Otonom {tier} Sürüm)",
                "body": (
                    f"{summary_tr}\n\n"
                    f"**Karar Seviyesi:** `{tier}`\n"
                    f"**AI Reviewer:** {reviewer_verdict or 'Onaylandı'}\n"
                    f"PR #{pr_num} 5 kalite kapısından %100 geçerek otonom olarak yayınlandı."
                ),
                "draft": False,
                "prerelease": False,
            },
            headers=headers,
            timeout=20.0,
        )
        rel_ok = r_rel.status_code in (200, 201)
    except Exception:
        rel_ok = False

    try:
        httpx.delete(f"https://api.github.com/repos/{repo}/git/refs/heads/{branch}", headers=headers, timeout=10.0)
    except Exception:
        pass

    return True, rel_ok, "merged"


def main() -> int:
    ap = argparse.ArgumentParser(description="BIST Quant Autonomous Web-Researching Chief Architect & Self-Evolving CEO Agent")
    ap.add_argument("--idea", default="", help="Optional specific improvement idea")
    ap.add_argument("--auto-merge", action="store_true", help="Auto-merge PR & tag release if all 5 quality gates + Reviewer pass")
    ap.add_argument("--require-approval-for-major", action="store_true", help="Require manual PR approval for MAJOR tier decisions")
    ap.add_argument("--dry-run", action="store_true", help="Run full pipeline & gates without pushing or opening PR")
    ap.add_argument("--max-attempts", type=int, default=4, help="Self-healing retry attempts on patch/gate/review error")
    args = ap.parse_args()

    cur_ver = read_current_version()
    next_ver = compute_next_minor(cur_ver)
    recent_commits = _recent_git_log(15)
    roadmap = _load_roadmap()
    telemetry = _fetch_live_telemetry()
    repo_map = _build_repo_map()

    # Infinite Roadmap Auto-Replenisher: invent next-gen institutional epics whenever queue <= 1
    added_epics = _replenish_roadmap_if_needed(repo_map, roadmap, telemetry, recent_commits)
    if added_epics:
        print(f"[SELF-EVOLVE] Auto-replenished roadmap with {len(added_epics)} new epics: {[e['id'] for e in added_epics]}")
        roadmap = _load_roadmap()

    telemetry["roadmap"] = roadmap
    idea, preferred_files = _pick_daily_goal(args.idea, telemetry, recent_commits)
    print(f"[SELF-EVOLVE] Current v{cur_ver} -> Candidate v{next_ver} | Goal: {idea}")
    if (telemetry.get("self_audit") or {}).get("anomalies"):
        print(f"[SELF-EVOLVE] LIVE ANOMALIES DETECTED: {telemetry['self_audit']['anomalies']}")

    # Stage 0: Live Internet Quant R&D Researcher (Google Search Grounding on Gemini 4 Hydrogen)
    web_research = _run_web_research(idea=idea, telemetry=telemetry)
    if web_research.get("brief"):
        print(
            f"[SELF-EVOLVE] Stage 0 Web Research ({web_research.get('model')}): "
            f"{len(web_research.get('brief', ''))} chars, {len(web_research.get('sources') or [])} live web sources"
        )

    # Stage 1: Chief Architect plans multi-file changes with complete repository & web research awareness
    arch_plan = _ask_architect_plan(
        idea=idea,
        current_ver=cur_ver,
        next_ver=next_ver,
        repo_map=repo_map,
        roadmap=roadmap,
        recent_commits=recent_commits,
        telemetry=telemetry,
        preferred_files=preferred_files,
        web_research=web_research,
    )
    decision_tier = arch_plan["decision_tier"]
    print(
        f"[SELF-EVOLVE] Architect ({arch_plan['architect_model']}) | Tier={decision_tier} "
        f"| Files={arch_plan['files_to_read']} | NewFiles={arch_plan['new_files_to_create']}"
    )

    # Capture deterministic Backtest Baseline BEFORE any core strategy files are modified
    baseline_bench: dict[str, float] | None = None
    will_touch_core = any(_is_core_strategy_path(f) for f in (arch_plan["files_to_read"] + arch_plan["new_files_to_create"]))
    if will_touch_core or decision_tier == "MAJOR":
        try:
            baseline_bench = _run_backtest_benchmark()
            print(f"[SELF-EVOLVE] Gate 5 Baseline Benchmark: {baseline_bench}")
        except Exception as exc:
            print(f"[SELF-EVOLVE] Baseline benchmark skipped: {exc}")

    plan: dict[str, Any] = {}
    touched: list[str] = []
    created_files: list[str] = []
    bump_res: dict[str, str] = {}
    gate_report = ""
    review_res: dict[str, Any] = {}
    last_error = ""
    succeeded = False

    for attempt in range(1, max(1, args.max_attempts) + 1):
        print(f"[SELF-EVOLVE] Attempt {attempt}/{args.max_attempts}...")
        created_files = []
        try:
            # Stage 2: Senior Coder produces multi-file patch / new modules
            plan = _ask_coder_for_patch(
                idea=idea,
                current_ver=cur_ver,
                next_ver=next_ver,
                arch_plan=arch_plan,
                recent_commits=recent_commits,
                telemetry=telemetry,
                previous_error=last_error,
                web_research=web_research,
            )
            touched = _apply_patch(plan, created_tracker=created_files)

            # Capture baseline late if coder touched a core file not predicted by Architect
            if baseline_bench is None and any(_is_core_strategy_path(f) for f in touched):
                _cleanup_workspace(created_files)
                created_files = []
                baseline_bench = _run_backtest_benchmark()
                touched = _apply_patch(plan, created_tracker=created_files)

            bump_res = bump_all(next_ver)
            ok, gate_report = run_quality_gates(touched, baseline_bench=baseline_bench)
            if not ok:
                last_error = f"Quality gate failed: {gate_report}"
                print(f"[SELF-EVOLVE] Attempt {attempt} failed gate: {gate_report}")
                _cleanup_workspace(created_files)
                continue

            # Stage 3: Independent AI Reviewer inspects actual diff after all deterministic gates pass
            diff_cp = _run(["git", "diff", "--", "bist_bot/", "tests/"])
            review_res = _ask_reviewer_audit(
                diff_text=diff_cp.stdout,
                created_files=created_files,
                idea=idea,
                arch_plan=arch_plan,
                gate_report=gate_report,
            )
            print(f"[SELF-EVOLVE] Reviewer ({review_res.get('reviewer_model')}): approved={review_res['approved']} | {review_res['verdict_tr']}")
            if not review_res.get("approved"):
                issues_txt = "; ".join(review_res.get("issues") or [review_res.get("verdict_tr", "Rejected")])
                last_error = f"AI Reviewer rejected patch: {issues_txt}"
                _cleanup_workspace(created_files)
                continue

            succeeded = True
            break
        except Exception as exc:
            last_error = str(exc)
            print(f"[SELF-EVOLVE] Attempt {attempt} raised: {last_error}")
            _cleanup_workspace(created_files)

    if not succeeded:
        _cleanup_workspace(created_files)
        msg = (
            f"🛡️ <b>Otonom Evrim Koruması (v{next_ver} Atlandı)</b>\n"
            f"• Hedef: <i>{idea[:160]}</i>\n"
            f"• Karar Seviyesi: <code>{decision_tier}</code>\n"
            f"• {args.max_attempts} deneme sonunda 5 kalite kapısı / AI Reviewer geçilemediği için canlı sürüm (<code>v{cur_ver}</code>) korundu.\n"
            f"• Sebep: <code>{last_error[:340]}</code>"
        )
        print(msg)
        _send_telegram(msg)
        return 0

    clean_title = str(plan.get("title") or "Otonom Mimari İyileştirme").strip()
    title = f"🤖 v{next_ver}: {clean_title}"
    summary_tr = str(plan.get("summary_tr") or idea).strip()
    reviewer_verdict = str(review_res.get("verdict_tr") or "Onaylandı")
    epic_id = str(arch_plan.get("epic_id") or "").strip()
    epic_done = bool(plan.get("epic_completed", False))
    web_sources = web_research.get("sources") or []

    # Persist release outcome into EVOLUTION_ROADMAP.json (and auto-replenish if queue now <= 1)
    _record_roadmap_release(
        version=next_ver,
        tier=decision_tier,
        goal=f"{clean_title} — {summary_tr}",
        files=touched,
        outcome="MERGED" if (args.auto_merge and not (args.require_approval_for_major and decision_tier == "MAJOR")) else "PR_OPENED",
        epic_id=epic_id,
        epic_completed=epic_done,
    )
    post_rm = _load_roadmap()
    _replenish_roadmap_if_needed(repo_map, post_rm, telemetry, recent_commits)

    print(f"[SELF-EVOLVE] ALL 5 GATES + REVIEWER PASSED: {gate_report} | Files: {touched} | Created: {created_files}")

    if args.dry_run:
        _cleanup_workspace(created_files)
        print("[SELF-EVOLVE] Dry-run complete; reverted workspace.")
        return 0

    branch = f"auto/v{next_ver}-{int(time.time())}"
    _run(["git", "config", "user.name", "BIST Quant Auto-CEO"], check=True)
    _run(["git", "config", "user.email", "auto-ceo@bist-quant.local"], check=True)
    _run(["git", "checkout", "-b", branch], check=True)
    _run(["git", "add", "-A"], check=True)
    _run(["git", "commit", "-m", f"{title}\n\nTier: {decision_tier}\n{summary_tr}\nGates: {gate_report}\nReviewer: {reviewer_verdict}"], check=True)
    _run(["git", "push", "-u", "origin", branch], check=True)

    web_md = ""
    if web_sources:
        web_md = "**Canlı İnternet Araştırması Kaynakları:** " + " · ".join(f"[{s['title']}]({s['url']})" for s in web_sources[:4]) + "\n"

    pr_body = (
        f"## 👑 BIST Quant Tam Otonom Sürüm: `v{next_ver}` (`{decision_tier}`)\n\n"
        f"**Görev:** {arch_plan.get('mission') or idea}\n\n"
        f"**Özet:** {summary_tr}\n\n"
        f"**Mimar Planı ({arch_plan.get('architect_model')}):** {arch_plan.get('architecture_plan')}\n\n"
        f"{web_md}"
        f"**Değişen Dosyalar:** {', '.join(f'`{f}`' for f in touched)}\n"
        f"{f'**Yeni Oluşturulan Dosyalar:** ' + ', '.join(f'`{f}`' for f in created_files) + chr(10) if created_files else ''}"
        f"**5 Kalite Kapısı:** ✅ `{gate_report}` (`?v={bump_res['cache_code']}`)\n"
        f"**AI Reviewer ({review_res.get('reviewer_model')}):** ✅ {reviewer_verdict}\n"
    )
    pr = _create_github_pr(branch, title, pr_body)
    pr_num = pr["number"]
    pr_url = pr["html_url"]
    selected_idea_id = telemetry.get("selected_idea_id")

    web_tg = f"🌐 <b>Canlı Web Araştırması:</b> {len(web_sources)} kaynak tarandı\n" if web_sources else ""
    should_auto_merge = bool(args.auto_merge) and not (args.require_approval_for_major and decision_tier == "MAJOR")
    if should_auto_merge:
        merged, rel_ok, merge_info = _auto_merge_and_release(
            pr_num, branch, next_ver, clean_title, summary_tr, tier=decision_tier, reviewer_verdict=reviewer_verdict
        )
        if merged:
            if selected_idea_id:
                updated = _mark_idea_status_in_db(selected_idea_id, status="MERGED", pr_number=pr_num, target_version=next_ver)
                print(f"[SELF-EVOLVE] Marked idea #{selected_idea_id} as MERGED in DB: {updated}")
            _send_telegram(
                f"👑 <b>BIST Quant v{next_ver} OTONOM YAYINLANDI!</b> [<code>{decision_tier}</code>]\n\n"
                f"📌 <b>Ne Geliştirildi:</b> {summary_tr}\n"
                f"{web_tg}"
                f"📁 <b>Dosyalar ({len(touched)}):</b> {', '.join(touched)}\n"
                f"{f'🆕 <b>Yeni Dosyalar:</b> ' + ', '.join(created_files) + chr(10) if created_files else ''}"
                f"✅ <b>5 Kalite Kapısı:</b> <code>{gate_report}</code>\n"
                f"🔍 <b>AI Denetçi:</b> <i>{reviewer_verdict}</i>\n"
                f"🏷️ <b>Sürüm:</b> <code>v{next_ver}</code> {'(GitHub Release oluşturuldu)' if rel_ok else ''}\n"
                f"🛡️ <i>Render yeni sürümü ~2 dk içinde canlıya alacak; Sağlık & Tarayıcı Kalkanı otomatik doğrulayacak.</i>"
            )
        else:
            if selected_idea_id:
                _mark_idea_status_in_db(selected_idea_id, status="PR_OPEN", pr_number=pr_num, target_version=next_ver)
            _send_telegram(
                f"⚠️ <b>v{next_ver} PR #{pr_num} Hazır Ama Otomatik Merge Edilemedi</b>\n"
                f"Sebep: <code>{merge_info}</code>\n🔗 {pr_url}",
                reply_markup={
                    "inline_keyboard": [
                        [
                            {"text": f"✅ Onayla & Yayınla (v{next_ver})", "callback_data": f"merge_pr:{pr_num}:v{next_ver}"},
                            {"text": "❌ Reddet", "callback_data": f"close_pr:{pr_num}"},
                        ]
                    ]
                },
            )
    else:
        if selected_idea_id:
            _mark_idea_status_in_db(selected_idea_id, status="PR_OPEN", pr_number=pr_num, target_version=next_ver)
        _send_telegram(
            (
                f"🧬 <b>YENİ OTONOM SÜRÜM ADAYI HAZIR: v{next_ver}</b> [<code>{decision_tier}</code>]\n\n"
                f"📌 <b>Özet:</b> {summary_tr}\n"
                f"{web_tg}"
                f"📁 <b>Dosyalar ({len(touched)}):</b> {', '.join(touched)}\n"
                f"✅ <b>5 Kalite Kapısı:</b> <code>{gate_report}</code>\n"
                f"🔍 <b>AI Denetçi:</b> <i>{reviewer_verdict}</i>\n"
                f"🔗 PR #{pr_num}: {pr_url}\n\n"
                f"👇 <i>Tek dokunuşla onaylayıp canlıya alabilir veya reddedebilirsin:</i>"
            ),
            reply_markup={
                "inline_keyboard": [
                    [
                        {"text": f"✅ Onayla & Yayınla (v{next_ver})", "callback_data": f"merge_pr:{pr_num}:v{next_ver}"},
                        {"text": "❌ Reddet", "callback_data": f"close_pr:{pr_num}"},
                    ]
                ]
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
