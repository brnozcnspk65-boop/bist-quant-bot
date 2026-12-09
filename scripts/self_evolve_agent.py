#!/usr/bin/env python3
"""Level-2 Autonomous Self-Evolving AI Coder & Release Pipeline (v6.3).

Safety-first workflow executed inside GitHub Actions (.github/workflows/self_evolve.yml):
  1. Gathers user feature idea (--idea or live /api/evolution/status backlog) or self-audit goal.
  2. Asks Gemini LLM for a minimal, strictly scoped JSON patch (whitelisted to bist_bot/ & tests/).
  3. Applies patch and atomically bumps version (v6.X -> v6.X+1) via scripts/bump_version.py.
  4. Runs 4 Mandatory Quality Gates:
       - Python syntax compilation (py_compile)
       - JavaScript syntax validation (node --check)
       - HTML/JS DOM ID integrity check (0 missing IDs)
       - Full pytest suite (100% pass required)
  5. On ANY failure: reverts cleanly (`git checkout -- .`) and notifies Telegram without touching main.
  6. On 100% pass: creates branch `auto/vX.Y`, opens GitHub PR, and sends Telegram Admin
     an approval card with clickable [✅ Onayla & Yayınla] and [❌ Reddet] buttons
     (or auto-merges directly when --auto-merge is enabled).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.bump_version import bump_all, compute_next_minor, read_current_version  # noqa: E402

# Strict file whitelist & blocklist — AI agent can NEVER touch secrets, workflows, or itself!
ALLOWED_PREFIXES = ("bist_bot/", "tests/")
BLOCKED_PATTERNS = (".env", ".github/", "scripts/self_evolve_agent.py", "token", "secret", "credentials")


def _run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=check)


def _is_safe_path(rel_path: str) -> bool:
    norm = rel_path.strip().lstrip("./").replace("\\", "/")
    if ".." in norm or norm.startswith("/"):
        return False
    if not any(norm.startswith(p) for p in ALLOWED_PREFIXES):
        return False
    low = norm.lower()
    if any(b in low for b in BLOCKED_PATTERNS):
        return False
    return (ROOT / norm).exists()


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


def _fetch_pending_idea(explicit_idea: str) -> str:
    if explicit_idea.strip():
        return explicit_idea.strip()
    base_url = os.getenv("LIVE_APP_URL", "https://bist-quant-terminal.onrender.com").strip().rstrip("/")
    try:
        r = httpx.get(f"{base_url}/api/evolution/status", timeout=10.0)
        if r.status_code == 200:
            ideas = r.json().get("pending_ideas") or []
            if ideas:
                return str(ideas[0].get("idea_text") or "").strip()
    except Exception:
        pass
    return (
        "Kod tabanındaki bir strateji/analiz veya kullanıcı deneyimi detayını küçük, güvenli ve ölçülebilir şekilde "
        "iyileştir; gereksiz karmaşıklık ekleme ve tüm mevcut testlerle %100 uyumlu ol."
    )


def _select_context_files(idea: str) -> list[str]:
    low = idea.lower()
    picks = ["bist_bot/alpha_engine.py", "bist_bot/ai_analyst.py"]
    if any(k in low for k in ("arayüz", "ui", "renk", "buton", "favori", "kart", "mobil", "grafik")):
        picks = ["bist_bot/web/index.html", "bist_bot/web/app.js", "bist_bot/web/styles.css"]
    elif any(k in low for k in ("telegram", "bot", "komut", "menü", "mesaj")):
        picks = ["bist_bot/notifications/telegram_bot.py"]
    elif any(k in low for k in ("portföy", "stop", "risk", "lot")):
        picks = ["bist_bot/paper/portfolio.py", "bist_bot/api/app.py"]
    elif any(k in low for k in ("tarama", "temettü", "bilanço", "sektör", "rotasyon")):
        picks = ["bist_bot/data/bist_screener.py", "bist_bot/ai_analyst.py"]
    return [p for p in picks if (ROOT / p).exists()][:2]


def _ask_gemini_for_patch(idea: str, current_ver: str, next_ver: str) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY GitHub Secrets içinde tanımlı değil.")
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"

    ctx_files = _select_context_files(idea)
    snippets: list[str] = []
    for rel in ctx_files:
        raw = (ROOT / rel).read_text(encoding="utf-8")
        # Keep prompt concise and within safe token budget
        snippets.append(f"=== FILE: {rel} (first 12000 chars) ===\n{raw[:12000]}")

    prompt = (
        f"You are an expert Python/FastAPI/JS engineer evolving BIST Quant from v{current_ver} to v{next_ver}.\n"
        f"Goal: {idea}\n\n"
        "Return ONLY valid JSON (no markdown fences) with this exact schema:\n"
        '{"title": "short Turkish PR title", "summary_tr": "2-sentence Turkish summary of what improved", '
        '"changes": [{"file": "relative/path", "target": "exact unique existing substring", "replacement": "new substring"}]}\n\n'
        "STRICT RULES:\n"
        "- Only modify files under bist_bot/ or tests/.\n"
        "- Each `target` MUST appear verbatim and uniquely in the file.\n"
        "- Make small, surgical, 100% backward-compatible improvements that will pass pytest and node --check.\n"
        "- Do NOT bump version numbers yourself (the pipeline bumps versions automatically).\n\n"
        + "\n\n".join(snippets)
    )

    resp = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2400},
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    cands = resp.json().get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    raw_txt = str(parts[0].get("text") or "").strip() if parts else ""
    raw_txt = re.sub(r"^```(?:json)?\s*", "", raw_txt)
    raw_txt = re.sub(r"\s*```$", "", raw_txt)
    return json.loads(raw_txt)


def _apply_patch(plan: dict[str, Any]) -> list[str]:
    changes = plan.get("changes") or []
    if not isinstance(changes, list) or not changes:
        raise RuntimeError("AI ajanı uygulanabilir bir kod değişikliği üretmedi.")
    touched: list[str] = []
    for ch in changes[:6]:
        rel = str(ch.get("file") or "").strip()
        target = str(ch.get("target") or "")
        repl = str(ch.get("replacement") or "")
        if not _is_safe_path(rel):
            raise RuntimeError(f"Güvenlik politikası engeli: {rel} değiştirilemez.")
        if not target or target == repl:
            continue
        p = ROOT / rel
        content = p.read_text(encoding="utf-8")
        if content.count(target) != 1:
            raise RuntimeError(f"{rel} içinde hedef blok tekil olarak eşleşmedi (count={content.count(target)}).")
        p.write_text(content.replace(target, repl, 1), encoding="utf-8")
        touched.append(rel)
    if not touched:
        raise RuntimeError("Hiçbir dosya güncellenmedi.")
    return sorted(set(touched))


def run_quality_gates(touched_files: list[str]) -> tuple[bool, str]:
    """Run all 4 mandatory quality gates before any PR or merge is allowed."""
    # Gate 1: Python compile check
    py_files = [f for f in touched_files if f.endswith(".py")]
    if py_files:
        cp = _run([sys.executable, "-m", "py_compile", *py_files])
        if cp.returncode != 0:
            return False, f"py_compile hatası: {cp.stderr[:400]}"

    # Gate 2: JavaScript syntax check
    for js_rel in ("bist_bot/web/app.js", "bist_bot/web/sw.js"):
        if (ROOT / js_rel).exists():
            cp = _run(["node", "--check", js_rel])
            if cp.returncode != 0:
                return False, f"node --check hatası ({js_rel}): {cp.stderr[:400]}"

    # Gate 3: HTML/JS DOM ID integrity check
    html = (ROOT / "bist_bot/web/index.html").read_text(encoding="utf-8")
    js = (ROOT / "bist_bot/web/app.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'\$\(\s*"#([a-zA-Z0-9_-]+)"', js))
    missing = sorted(js_ids - html_ids - {"btn-retry-mkt", "btn-empty-clear"})
    if missing:
        return False, f"Eksik DOM ID tespit edildi: {missing}"

    # Gate 4: Full pytest suite
    cp = _run([sys.executable, "-m", "pytest", "-q"])
    if cp.returncode != 0:
        tail = (cp.stdout + "\n" + cp.stderr)[-500:]
        return False, f"pytest başarısız:\n{tail}"

    summary_line = [ln for ln in cp.stdout.splitlines() if "passed" in ln]
    return True, summary_line[-1] if summary_line else "Tüm testler geçti"


def _create_github_pr(branch: str, title: str, body: str) -> dict[str, Any]:
    token = os.getenv("GITHUB_TOKEN", "").strip() or os.getenv("GITHUB_PAT", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip() or os.getenv("GITHUB_REPO", "").strip()
    if not token or not repo:
        raise RuntimeError("GITHUB_TOKEN veya GITHUB_REPOSITORY tanımlı değil.")
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    r = httpx.post(
        f"https://api.github.com/repos/{repo}/pulls",
        json={"title": title, "head": branch, "base": "main", "body": body},
        headers=headers,
        timeout=20.0,
    )
    r.raise_for_status()
    return r.json()


def main() -> int:
    ap = argparse.ArgumentParser(description="BIST Quant Autonomous Self-Evolving Agent")
    ap.add_argument("--idea", default="", help="Optional specific improvement idea")
    ap.add_argument("--auto-merge", action="store_true", help="Auto-merge PR if all quality gates pass")
    ap.add_argument("--dry-run", action="store_true", help="Run gates only without pushing or opening PR")
    args = ap.parse_args()

    cur_ver = read_current_version()
    next_ver = compute_next_minor(cur_ver)
    idea = _fetch_pending_idea(args.idea)
    print(f"[SELF-EVOLVE] Current v{cur_ver} -> Candidate v{next_ver} | Idea: {idea}")

    try:
        plan = _ask_gemini_for_patch(idea, cur_ver, next_ver)
        touched = _apply_patch(plan)
        bump_res = bump_all(next_ver)
        ok, gate_report = run_quality_gates(touched)
    except Exception as exc:
        _run(["git", "checkout", "--", "."])
        msg = f"⚠️ <b>Otonom Sürüm Denemesi (v{next_ver}) İptal Edildi</b>\nSebep: <code>{str(exc)[:300]}</code>\nCanlı sürüm (v{cur_ver}) korundu."
        print(msg)
        _send_telegram(msg)
        return 0

    if not ok:
        _run(["git", "checkout", "--", "."])
        msg = (
            f"🛡️ <b>Güvenlik Kapısı Koruması (v{next_ver} Engellendi)</b>\n"
            f"AI önerisi kalite testini geçemediği için otomatik geri alındı:\n<code>{gate_report[:380]}</code>"
        )
        print(msg)
        _send_telegram(msg)
        return 0

    title = f"🤖 v{next_ver}: {plan.get('title', 'Otonom İyileştirme')}"
    summary_tr = str(plan.get("summary_tr") or idea)
    print(f"[SELF-EVOLVE] ALL 4 GATES PASSED: {gate_report} | Files: {touched}")

    if args.dry_run:
        _run(["git", "checkout", "--", "."])
        print("[SELF-EVOLVE] Dry-run complete; reverted workspace.")
        return 0

    branch = f"auto/v{next_ver}-{int(time.time())}"
    _run(["git", "config", "user.name", "BIST Quant Auto-Evolver"], check=True)
    _run(["git", "config", "user.email", "auto-evolver@bist-quant.local"], check=True)
    _run(["git", "checkout", "-b", branch], check=True)
    _run(["git", "add", "-A"], check=True)
    _run(["git", "commit", "-m", f"{title}\n\n{summary_tr}\nGates: {gate_report}"], check=True)
    _run(["git", "push", "-u", "origin", branch], check=True)

    pr_body = (
        f"## 🤖 BIST Quant Otonom Sürüm Adayı: `v{next_ver}`\n\n"
        f"**Hedef:** {idea}\n\n"
        f"**Özet:** {summary_tr}\n\n"
        f"**Değişen Dosyalar:** {', '.join(f'`{f}`' for f in touched)}\n"
        f"**Kalite Kapısı:** ✅ `{gate_report}` (`?v={bump_res['cache_code']}`)\n"
    )
    pr = _create_github_pr(branch, title, pr_body)
    pr_num = pr["number"]
    pr_url = pr["html_url"]

    if args.auto_merge:
        token = os.getenv("GITHUB_TOKEN", "").strip() or os.getenv("GITHUB_PAT", "").strip()
        repo = os.getenv("GITHUB_REPOSITORY", "").strip() or os.getenv("GITHUB_REPO", "").strip()
        httpx.put(
            f"https://api.github.com/repos/{repo}/pulls/{pr_num}/merge",
            json={"merge_method": "squash", "commit_title": title},
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            timeout=20.0,
        )
        _send_telegram(
            f"🚀 <b>BIST Quant v{next_ver} Otonom Yayınlandı!</b>\n"
            f"• {summary_tr}\n"
            f"• Test Kapısı: <code>{gate_report}</code>\n"
            f"• PR #{pr_num} otomatik birleştirildi; Render yeni sürümü canlıya alıyor."
        )
    else:
        _send_telegram(
            (
                f"🧬 <b>YENİ OTONOM SÜRÜM ADAYI HAZIR: v{next_ver}</b>\n\n"
                f"📌 <b>Özet:</b> {summary_tr}\n"
                f"📁 <b>Dosyalar:</b> {', '.join(touched)}\n"
                f"✅ <b>Kalite Kapısı:</b> <code>{gate_report}</code>\n"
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
