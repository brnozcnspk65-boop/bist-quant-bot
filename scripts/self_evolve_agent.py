#!/usr/bin/env python3
"""Level-2 Autonomous Self-Evolving AI CEO & Daily Release Pipeline (v6.4).

Zero-human-in-the-loop, safety-gated autonomous workflow (.github/workflows/self_evolve.yml):
  1. Reads live telemetry (/api/scorecard, /api/evolution/status) and recent git history so it never repeats itself.
  2. Picks either the next unprocessed user /fikir OR today's rotating Autonomous Daily Focus (7-day engineering roadmap).
  3. Asks Gemini (with automatic model fallback + 2-attempt self-healing retry if a patch or test fails)
     for a minimal, strictly scoped JSON patch whitelisted ONLY to bist_bot/ and tests/.
  4. Applies patch and atomically bumps version (v6.X -> v6.X+1) via scripts/bump_version.py.
  5. Runs 4 Mandatory Quality Gates:
       - Python syntax compilation (py_compile)
       - JavaScript syntax validation (node --check)
       - HTML/JS DOM ID integrity check (0 missing IDs)
       - Full pytest suite (100% pass required)
  6. On ANY failure after retries: reverts cleanly (`git checkout -- .`) and notifies Telegram without touching main.
  7. On 100% pass:
       - In Autonomous Boss Mode (--auto-merge, default in daily cron): opens PR, squash-merges to main,
         tags GitHub Release (vX.Y), deletes feature branch, and notifies Telegram!
       - In manual approval mode (--no-auto-merge): opens PR with clickable Telegram Admin [✅ Onayla] / [❌ Reddet] buttons.
"""

from __future__ import annotations

import argparse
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
BLOCKED_PATTERNS = (".env", ".github/", "scripts/", "token", "secret", "credentials")

# 7-day rotating Autonomous CEO Engineering Roadmap (used whenever user /fikir queue is empty)
DAILY_AUTONOMOUS_GOALS: dict[int, tuple[str, list[str]]] = {
    0: (  # Pazartesi
        "AI Alpha fırsat skorlama ve kâr/risk (EV%) sıralamasında küçük, ölçülebilir bir doğruluk veya netlik iyileştirmesi yap.",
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
        "Web/Mobil terminal kullanıcı deneyiminde küçük, risksiz ve tüm DOM ID'leriyle %100 uyumlu bir okunabilirlik veya hız iyileştirmesi yap.",
        ["bist_bot/web/styles.css", "bist_bot/web/app.js"],
    ),
    6: (  # Pazar
        "Otonom evrim, sinyal karnesi veya birim test kapsamasında kenar durum (edge-case) dayanıklılığını artır.",
        ["bist_bot/evolution.py", "tests/test_bist_bot.py"],
    ),
}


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


def _recent_git_log(n: int = 10) -> str:
    cp = _run(["git", "log", f"-n{n}", "--pretty=%s"])
    return cp.stdout.strip() if cp.returncode == 0 else ""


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
    return info


def _pick_daily_goal(explicit_idea: str, telemetry: dict[str, Any], recent_commits: str) -> tuple[str, list[str] | None]:
    if explicit_idea.strip():
        return explicit_idea.strip(), None

    low_commits = recent_commits.lower()
    for item in telemetry.get("pending_ideas") or []:
        txt = str(item.get("idea_text") or "").strip()
        if len(txt) >= 4 and txt[:28].lower() not in low_commits:
            return txt, None

    weekday = datetime.now(ZoneInfo("Europe/Istanbul")).weekday()
    goal, default_files = DAILY_AUTONOMOUS_GOALS.get(weekday, DAILY_AUTONOMOUS_GOALS[0])
    return goal, default_files


def _select_context_files(idea: str, preferred_files: list[str] | None = None) -> list[str]:
    if preferred_files:
        valid = [p for p in preferred_files if (ROOT / p).exists()]
        if valid:
            return valid[:2]
    low = idea.lower()
    picks = ["bist_bot/alpha_engine.py", "bist_bot/ai_analyst.py"]
    if any(k in low for k in ("arayüz", "ui", "renk", "buton", "favori", "kart", "mobil", "grafik", "css")):
        picks = ["bist_bot/web/styles.css", "bist_bot/web/app.js"]
    elif any(k in low for k in ("telegram", "bot", "komut", "menü", "mesaj")):
        picks = ["bist_bot/notifications/telegram_bot.py", "bist_bot/alpha_engine.py"]
    elif any(k in low for k in ("portföy", "stop", "risk", "lot", "doktor")):
        picks = ["bist_bot/paper/portfolio.py", "bist_bot/signal_tracker.py"]
    elif any(k in low for k in ("tarama", "temettü", "bilanço", "sektör", "rotasyon")):
        picks = ["bist_bot/data/bist_screener.py", "bist_bot/ai_analyst.py"]
    elif any(k in low for k in ("test", "evrim", "genom")):
        picks = ["bist_bot/evolution.py", "tests/test_bist_bot.py"]
    return [p for p in picks if (ROOT / p).exists()][:2]


def _call_gemini(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY GitHub Secrets içinde tanımlı değil.")
    preferred = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    models_to_try = list(dict.fromkeys([preferred, "gemini-2.5-flash", "gemini-2.0-flash"]))
    last_err: Exception | None = None
    for model in models_to_try:
        try:
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.25,
                        "maxOutputTokens": 6500,
                        "responseMimeType": "application/json",
                    },
                },
                timeout=50.0,
            )
            if resp.status_code == 200:
                cands = resp.json().get("candidates") or []
                parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                raw_txt = str(parts[0].get("text") or "").strip() if parts else ""
                if raw_txt:
                    return raw_txt
            last_err = RuntimeError(f"Gemini {model} HTTP {resp.status_code}: {resp.text[:180]}")
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Gemini yanıt vermedi: {last_err}")


def _ask_gemini_for_patch(
    idea: str,
    current_ver: str,
    next_ver: str,
    ctx_files: list[str],
    recent_commits: str,
    telemetry: dict[str, Any],
    previous_error: str = "",
) -> dict[str, Any]:
    snippets: list[str] = []
    for rel in ctx_files:
        raw = (ROOT / rel).read_text(encoding="utf-8")
        snippets.append(f"=== FILE: {rel} (first 14000 chars) ===\n{raw[:14000]}")

    sc = telemetry.get("scorecard_summary") or {}
    telem_txt = (
        f"Live Scorecard: signals={sc.get('total_signals', 0)}, win_rate={sc.get('win_rate_pct', 0)}%, "
        f"avg_return={sc.get('avg_return_pct', 0)}%. "
        f"Learning: {telemetry.get('learning_summary_tr', '')}"
    )
    retry_note = (
        f"\nPREVIOUS ATTEMPT FAILED WITH THIS ERROR — FIX IT CAREFULLY:\n{previous_error[:600]}\n"
        if previous_error
        else ""
    )

    prompt = (
        f"You are the Autonomous Chief Engineer evolving BIST Quant from v{current_ver} to v{next_ver}.\n"
        f"Today's Mission: {idea}\n"
        f"{telem_txt}\n"
        f"Recent commits (DO NOT repeat these exact changes):\n{recent_commits[:700]}\n"
        f"{retry_note}\n"
        "Return ONLY valid JSON (no markdown fences, no commentary) with this exact schema:\n"
        '{"title": "short Turkish title (max 55 chars)", "summary_tr": "2-sentence Turkish summary of the concrete user benefit", '
        '"changes": [{"file": "relative/path", "target": "exact unique existing substring", "replacement": "new substring"}]}\n\n'
        "STRICT SAFETY RULES:\n"
        "- Only modify files from the provided snippets under bist_bot/ or tests/.\n"
        "- Each `target` MUST appear verbatim and EXACTLY ONCE in the file (copy 3-8 surrounding lines to ensure uniqueness).\n"
        "- Make a real, meaningful, surgical, 100% backward-compatible improvement (not a comment-only change).\n"
        "- Preserve all existing API keys, HTML element IDs, and function signatures so pytest & DOM audits pass 100%.\n"
        "- Do NOT bump version numbers yourself (the pipeline bumps versions atomically).\n\n"
        + "\n\n".join(snippets)
    )

    raw_txt = _call_gemini(prompt)
    raw_txt = re.sub(r"^```(?:json)?\s*", "", raw_txt)
    raw_txt = re.sub(r"\s*```$", "", raw_txt)
    # Extract first JSON object defensively if model added leading/trailing prose
    m = re.search(r"\{.*\}", raw_txt, flags=re.DOTALL)
    if m:
        raw_txt = m.group(0)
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
    dyn_ids = set(re.findall(r'id="([^"]+)"', js))
    js_ids = set(re.findall(r'\$\(\s*"#([a-zA-Z0-9_-]+)"', js))
    missing = sorted(js_ids - html_ids - dyn_ids)
    if missing:
        return False, f"Eksik DOM ID tespit edildi: {missing}"

    # Gate 4: Full pytest suite
    cp = _run([sys.executable, "-m", "pytest", "-q"])
    if cp.returncode != 0:
        tail = (cp.stdout + "\n" + cp.stderr)[-500:]
        return False, f"pytest başarısız:\n{tail}"

    summary_line = [ln for ln in cp.stdout.splitlines() if "passed" in ln]
    return True, summary_line[-1] if summary_line else "Tüm testler geçti"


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
    r = httpx.post(
        f"https://api.github.com/repos/{repo}/pulls",
        json={"title": title, "head": branch, "base": "main", "body": body},
        headers=_gh_headers(token),
        timeout=20.0,
    )
    r.raise_for_status()
    return r.json()


def _auto_merge_and_release(pr_num: int, branch: str, next_ver: str, title: str, summary_tr: str) -> tuple[bool, bool, str]:
    token = os.getenv("GITHUB_TOKEN", "").strip() or os.getenv("GITHUB_PAT", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip() or os.getenv("GITHUB_REPO", "").strip()
    headers = _gh_headers(token)

    r_merge = httpx.put(
        f"https://api.github.com/repos/{repo}/pulls/{pr_num}/merge",
        json={"merge_method": "squash", "commit_title": f"🤖 Auto-Release v{next_ver}: {title[:60]}"},
        headers=headers,
        timeout=25.0,
    )
    if r_merge.status_code not in (200, 201):
        return False, False, f"HTTP {r_merge.status_code}: {r_merge.text[:180]}"

    # Create GitHub Release tag vX.Y
    rel_ok = False
    try:
        r_rel = httpx.post(
            f"https://api.github.com/repos/{repo}/releases",
            json={
                "tag_name": f"v{next_ver}",
                "name": f"BIST Quant v{next_ver} (Tam Otonom Sürüm)",
                "body": f"{summary_tr}\n\nPR #{pr_num} 4 kalite kapısından %100 geçerek otonom olarak yayınlandı.",
                "draft": False,
                "prerelease": False,
            },
            headers=headers,
            timeout=20.0,
        )
        rel_ok = r_rel.status_code in (200, 201)
    except Exception:
        rel_ok = False

    # Clean up temporary auto branch
    try:
        httpx.delete(f"https://api.github.com/repos/{repo}/git/refs/heads/{branch}", headers=headers, timeout=10.0)
    except Exception:
        pass

    return True, rel_ok, "merged"


def main() -> int:
    ap = argparse.ArgumentParser(description="BIST Quant Autonomous Self-Evolving CEO Agent")
    ap.add_argument("--idea", default="", help="Optional specific improvement idea")
    ap.add_argument("--auto-merge", action="store_true", help="Auto-merge PR & tag release if all 4 quality gates pass")
    ap.add_argument("--dry-run", action="store_true", help="Run gates only without pushing or opening PR")
    ap.add_argument("--max-attempts", type=int, default=2, help="Self-healing retry attempts on patch/test error")
    args = ap.parse_args()

    cur_ver = read_current_version()
    next_ver = compute_next_minor(cur_ver)
    recent_commits = _recent_git_log(12)
    telemetry = _fetch_live_telemetry()
    idea, preferred_files = _pick_daily_goal(args.idea, telemetry, recent_commits)
    ctx_files = _select_context_files(idea, preferred_files=preferred_files)
    print(f"[SELF-EVOLVE] Current v{cur_ver} -> Candidate v{next_ver} | Files: {ctx_files} | Goal: {idea}")

    plan: dict[str, Any] = {}
    touched: list[str] = []
    bump_res: dict[str, str] = {}
    gate_report = ""
    last_error = ""
    succeeded = False

    for attempt in range(1, max(1, args.max_attempts) + 1):
        print(f"[SELF-EVOLVE] Attempt {attempt}/{args.max_attempts}...")
        try:
            plan = _ask_gemini_for_patch(
                idea=idea,
                current_ver=cur_ver,
                next_ver=next_ver,
                ctx_files=ctx_files,
                recent_commits=recent_commits,
                telemetry=telemetry,
                previous_error=last_error,
            )
            touched = _apply_patch(plan)
            bump_res = bump_all(next_ver)
            ok, gate_report = run_quality_gates(touched)
            if ok:
                succeeded = True
                break
            last_error = f"Quality gate failed: {gate_report}"
            print(f"[SELF-EVOLVE] Attempt {attempt} failed gate: {gate_report}")
        except Exception as exc:
            last_error = str(exc)
            print(f"[SELF-EVOLVE] Attempt {attempt} raised: {last_error}")
        # Always reset cleanly before next attempt
        _run(["git", "checkout", "--", "."])

    if not succeeded:
        _run(["git", "checkout", "--", "."])
        msg = (
            f"🛡️ <b>Günlük Otonom Evrim Koruması (v{next_ver} Atlandı)</b>\n"
            f"• Hedef: <i>{idea[:140]}</i>\n"
            f"• {args.max_attempts} deneme sonunda kalite kapısı geçilemediği için canlı sürüm (<code>v{cur_ver}</code>) korundu.\n"
            f"• Sebep: <code>{last_error[:320]}</code>"
        )
        print(msg)
        _send_telegram(msg)
        return 0

    clean_title = str(plan.get("title") or "Otonom İyileştirme").strip()
    title = f"🤖 v{next_ver}: {clean_title}"
    summary_tr = str(plan.get("summary_tr") or idea).strip()
    print(f"[SELF-EVOLVE] ALL 4 GATES PASSED: {gate_report} | Files: {touched}")

    if args.dry_run:
        _run(["git", "checkout", "--", "."])
        print("[SELF-EVOLVE] Dry-run complete; reverted workspace.")
        return 0

    branch = f"auto/v{next_ver}-{int(time.time())}"
    _run(["git", "config", "user.name", "BIST Quant Auto-CEO"], check=True)
    _run(["git", "config", "user.email", "auto-ceo@bist-quant.local"], check=True)
    _run(["git", "checkout", "-b", branch], check=True)
    _run(["git", "add", "-A"], check=True)
    _run(["git", "commit", "-m", f"{title}\n\n{summary_tr}\nGates: {gate_report}"], check=True)
    _run(["git", "push", "-u", "origin", branch], check=True)

    pr_body = (
        f"## 👑 BIST Quant Tam Otonom Sürüm: `v{next_ver}`\n\n"
        f"**Görev:** {idea}\n\n"
        f"**Özet:** {summary_tr}\n\n"
        f"**Değişen Dosyalar:** {', '.join(f'`{f}`' for f in touched)}\n"
        f"**Kalite Kapısı:** ✅ `{gate_report}` (`?v={bump_res['cache_code']}`)\n"
    )
    pr = _create_github_pr(branch, title, pr_body)
    pr_num = pr["number"]
    pr_url = pr["html_url"]

    if args.auto_merge:
        merged, rel_ok, merge_info = _auto_merge_and_release(pr_num, branch, next_ver, clean_title, summary_tr)
        if merged:
            _send_telegram(
                f"👑 <b>BIST Quant v{next_ver} OTONOM YAYINLANDI!</b>\n\n"
                f"📌 <b>Ne Geliştirildi:</b> {summary_tr}\n"
                f"📁 <b>Dosyalar:</b> {', '.join(touched)}\n"
                f"✅ <b>4 Kalite Kapısı:</b> <code>{gate_report}</code>\n"
                f"🏷️ <b>Sürüm:</b> <code>v{next_ver}</code> {'(GitHub Release oluşturuldu)' if rel_ok else ''}\n"
                f"🛡️ <i>Render yeni sürümü ~2 dk içinde canlıya alacak; Sağlık Kalkanı otomatik doğrulayacak.</i>"
            )
        else:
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
