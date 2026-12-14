#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Premarket WeChat Brief renderer & compliance code gate (Bloomberg / The Information pure-white spec)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

FORBIDDEN_LEAK_PATTERNS = [
    (r"\bS4\.[0-9]\b", "internal_strategy_code_S4"),
    (r"\bL[45]\.[0-9]\b", "internal_strategy_code_L5"),
    (r"18890995|real_account|tomorrow_sell_plan|daily_order_signal", "internal_account_or_qmt_file"),
    (r"\b(?:astock1|astock2|astock3|bigQMT|QMT)\b", "internal_seat_or_qmt_name"),
    (r"淘股吧|知识星球|游资小圈子|圈子吹|吵得很厉害|个人复盘笔记", "internal_source_or_retail_slang"),
    (r"目标价|强烈推荐|买入评级|满仓拿着|成本价", "forbidden_recommendation_or_holding"),
]

FORBIDDEN_STYLE_PATTERNS = [
    (r"\.hl\b|background(?:-color)?\s*:\s*(?:#ffff[0-9a-e]{2}|#fff[0-9a-e][0-9a-f]{2}|#fef[0-9a-e][0-9a-f]{2})\b", "yellow_highlighter_forbidden"),
    (r"\.tag\b|border-radius\s*:\s*(?:[4-9]|[1-9]\d)px", "ai_card_or_pill_tag_forbidden"),
    (r"box-shadow\s*:", "card_shadow_forbidden"),
    (r"background(?:-color)?\s*:\s*#f[0-9a-e][0-9a-f]{4}\b", "non_white_card_bg_forbidden"),
]


def render_html_to_png(html_path: Path, png_path: Path) -> dict:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 540, "height": 900}, device_scale_factor=2)
        page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        page.screenshot(path=str(png_path), full_page=True)
        browser.close()
    with Image.open(png_path) as im:
        w, h = im.size
    return {"rendered": str(png_path), "width": w, "height": h}


def verify_brief(html_path: Path, png_path: Path | None = None) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    if not html_path.exists():
        return {"ok": False, "errors": [f"html_missing:{html_path}"], "warnings": []}

    raw = html_path.read_text(encoding="utf-8")
    body_m = re.search(r"<body[^>]*>(.*)</body>", raw, re.DOTALL | re.IGNORECASE)
    body_html = body_m.group(1) if body_m else raw
    visible_text = re.sub(r"<[^>]+>", " ", body_html)

    # 1. Leak & compliance check on visible text
    for pat, label in FORBIDDEN_LEAK_PATTERNS:
        m = re.search(pat, visible_text, re.IGNORECASE)
        if m:
            errors.append(f"leak:{label}:{m.group(0)}")

    # 2. Pure-white Bloomberg style check
    for pat, label in FORBIDDEN_STYLE_PATTERNS:
        if re.search(pat, raw, re.IGNORECASE):
            errors.append(f"style:{label}")
    if "#ffffff" not in raw.lower() and "background: white" not in raw.lower():
        errors.append("style:missing_pure_white_background")
    if "width: 540px" not in raw.replace("  ", " "):
        warnings.append("style:expected_540px_mobile_canvas")
    if "tabular-nums" not in raw:
        warnings.append("style:missing_tabular_nums")
    if "ft-table" not in raw and "<table" not in raw:
        warnings.append("structure:missing_anchor_table")

    # 3. Embedded high-DPI charts check
    imgs = re.findall(r'<img[^>]+src="([^"]+)"', body_html, re.IGNORECASE)
    chart_info = []
    if len(imgs) < 1:
        warnings.append("charts:no_embedded_chart_images")
    for src in imgs:
        if src.startswith("http"):
            continue
        cp = (html_path.parent / src).resolve()
        if not cp.exists():
            errors.append(f"chart_missing:{src}")
            continue
        with Image.open(cp) as cim:
            cw, ch = cim.size
        chart_info.append({"src": src, "w": cw, "h": ch})
        if cw < 1200:
            errors.append(f"chart_low_dpi:{src}({cw}px<1200px)")

    # 4. Final PNG check
    target_png = png_path or html_path.with_suffix(".png")
    png_info = {}
    if not target_png.exists():
        errors.append(f"png_missing:{target_png}")
    else:
        with Image.open(target_png) as pim:
            pw, ph = pim.size
        png_info = {"path": str(target_png), "w": pw, "h": ph, "kb": round(target_png.stat().st_size / 1024, 1)}
        if pw != 1080:
            errors.append(f"png_width_mismatch:{pw}!=1080")
        if ph < 1200:
            warnings.append(f"png_short_height:{ph}px")

    return {
        "ok": len(errors) == 0,
        "html": str(html_path),
        "png": png_info,
        "charts": chart_info,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Render and verify Premarket WeChat Brief HTML/PNG.")
    ap.add_argument("html_path", type=Path, help="Path to brief HTML file")
    ap.add_argument("--png", type=Path, default=None, help="Optional PNG path (default: html_path with .png)")
    ap.add_argument("--render", action="store_true", help="Render HTML to 1080px PNG via headless Playwright before verifying")
    args = ap.parse_args()

    png_target = args.png or args.html_path.with_suffix(".png")
    render_res = render_html_to_png(args.html_path, png_target) if args.render else None
    res = verify_brief(args.html_path, png_target)
    if render_res:
        res["render"] = render_res
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
