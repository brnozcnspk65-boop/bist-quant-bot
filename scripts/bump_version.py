#!/usr/bin/env python3
"""Atomic Version Bumper for BIST Quant (v6.3+).

Updates VERSION, FastAPI ui_version, HTML/CSS/JS cache-busters (?v=XYZ),
header badges, Telegram bot menu URLs, Alpha header, and pytest assertions cleanly.

Usage:
    python scripts/bump_version.py --next-minor
    python scripts/bump_version.py --set 6.4
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_current_version() -> str:
    vf = ROOT / "VERSION"
    if vf.exists():
        txt = vf.read_text(encoding="utf-8").strip().lstrip("v")
        if re.match(r"^\d+\.\d+$", txt):
            return txt
    app_py = (ROOT / "bist_bot/api/app.py").read_text(encoding="utf-8")
    m = re.search(r'"ui_version"\s*:\s*"(\d+\.\d+)"', app_py)
    return m.group(1) if m else "6.3"


def compute_next_minor(ver: str) -> str:
    maj, mn = ver.split(".")
    return f"{int(maj)}.{int(mn) + 1}"


def to_cache_code(ver: str) -> str:
    maj, mn = ver.split(".")
    return f"{int(maj)}{int(mn)}0"


def bump_all(new_ver: str) -> dict[str, str]:
    if not re.match(r"^\d+\.\d+$", new_ver):
        raise ValueError(f"Geçersiz sürüm formatı (ör. 6.4 olmalı): {new_ver}")

    old_ver = read_current_version()
    code = to_cache_code(new_ver)
    cache_slug = new_ver.replace(".", "")

    # 1. VERSION
    (ROOT / "VERSION").write_text(f"{new_ver}\n", encoding="utf-8")

    # 2. bist_bot/api/app.py
    p_app = ROOT / "bist_bot/api/app.py"
    txt = p_app.read_text(encoding="utf-8")
    txt = re.sub(r'("ui_version"\s*:\s*")\d+\.\d+(")', rf"\g<1>{new_ver}\2", txt)
    p_app.write_text(txt, encoding="utf-8")

    # 3. bist_bot/web/index.html
    p_html = ROOT / "bist_bot/web/index.html"
    txt = p_html.read_text(encoding="utf-8")
    txt = re.sub(r"(styles\.css\?v=)\d+", rf"\g<1>{code}", txt)
    txt = re.sub(r"(app\.js\?v=)\d+", rf"\g<1>{code}", txt)
    txt = re.sub(r'(<span class="brand-ver mono" id="hdr-ver">)v\d+\.\d+(</span>)', rf"\g<1>v{new_ver}\2", txt)
    txt = re.sub(r"(Mobil Uygulama \(v)\d+\.\d+(\))", rf"\g<1>{new_ver}\2", txt)
    p_html.write_text(txt, encoding="utf-8")

    # 4. bist_bot/web/app.js
    p_js = ROOT / "bist_bot/web/app.js"
    txt = p_js.read_text(encoding="utf-8")
    txt = re.sub(r'(const CACHE_KEY = "bistq_mkt_v)\d+(")', rf"\g<1>{cache_slug}\2", txt)
    txt = re.sub(r'(if \(hdrVer\) hdrVer\.textContent = ")v\d+\.\d+(")', rf"\g<1>v{new_ver}\2", txt)
    p_js.write_text(txt, encoding="utf-8")

    # 5. bist_bot/notifications/telegram_bot.py
    p_tg = ROOT / "bist_bot/notifications/telegram_bot.py"
    txt = p_tg.read_text(encoding="utf-8")
    txt = re.sub(r"(/\?v=)\d+", rf"\g<1>{code}", txt)
    txt = re.sub(r"(BIST Quant v)\d+\.\d+", rf"\g<1>{new_ver}", txt)
    p_tg.write_text(txt, encoding="utf-8")

    # 6. bist_bot/alpha_engine.py
    p_al = ROOT / "bist_bot/alpha_engine.py"
    txt = p_al.read_text(encoding="utf-8")
    txt = re.sub(r"(BIST QUANT v)\d+\.\d+", rf"\g<1>{new_ver}", txt)
    p_al.write_text(txt, encoding="utf-8")

    # 7. tests/test_bist_bot.py
    p_tst = ROOT / "tests/test_bist_bot.py"
    txt = p_tst.read_text(encoding="utf-8")
    txt = re.sub(r'(assert \w+\["ui_version"\] == ")\d+\.\d+(")', rf"\g<1>{new_ver}\2", txt)
    p_tst.write_text(txt, encoding="utf-8")

    return {"old_version": old_ver, "new_version": new_ver, "cache_code": code}


def main() -> int:
    ap = argparse.ArgumentParser(description="BIST Quant atomic version bumper")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--next-minor", action="store_true", help="Bump minor version (e.g. 6.3 -> 6.4)")
    g.add_argument("--set", dest="set_ver", help="Set explicit version (e.g. 6.4)")
    args = ap.parse_args()

    target = compute_next_minor(read_current_version()) if args.next_minor else args.set_ver.strip().lstrip("v")
    res = bump_all(target)
    print(f"VERSION_BUMPED: v{res['old_version']} -> v{res['new_version']} (?v={res['cache_code']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
