#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
ths_recent_browse.py
按给定股票代码顺序（默认倒序点击），在 macOS 同花顺桌面端通过键盘精灵依次打开，
使全部标的按与研究表完全一致的从上到下顺序出现在同花顺「最近浏览」前列，
并读取本地 plist 校验 100% 入列（漏项自动补点一次）。
"""
import argparse
import os
import plistlib
import re
import subprocess
import sys
import time

THS_PLIST = os.path.expanduser(
    "~/Library/Containers/cn.com.10jqka.macstockPro/Data/Library/Preferences/"
    "cn.com.10jqka.macstockPro.plist"
)
CODE_RE = re.compile(r"^\d{5,6}$")


def parse_codes(raw: str) -> list[str]:
    seen, out = set(), []
    for tok in re.split(r"[\s,，;；|]+", raw.strip()):
        c = tok.strip()[:6]
        if CODE_RE.match(c) and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def click_codes_in_ths(codes_in_click_order: list[str], wait_search: float = 0.6, wait_open: float = 0.55) -> None:
    lines = [
        'tell application "同花顺" to reopen',
        'tell application "同花顺" to activate',
        "delay 0.8",
        'tell application "System Events"',
        '  tell process "同花顺"',
    ]
    for code in codes_in_click_order:
        lines += [
            "    key code 53",
            "    delay 0.15",
            f'    keystroke "{code}"',
            f"    delay {wait_search}",
            "    key code 36",
            f"    delay {wait_open}",
        ]
    lines += ["  end tell", "end tell"]
    subprocess.run(["osascript", "-e", "\n".join(lines)], check=True)


def read_recent_browse(limit: int = 50) -> list[str]:
    subprocess.run(["defaults", "read", THS_PLIST, "searchHistoryArrayKey"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    data = plistlib.load(open(THS_PLIST, "rb"))
    return list(data.get("searchHistoryArrayKey", []))[:limit]


def main() -> int:
    ap = argparse.ArgumentParser(description="将标的按表序点入同花顺最近浏览并核验")
    ap.add_argument("--codes", required=True, help="逗号或空格分隔的 6 位 A 股代码（按期望展示顺序，从上到下）")
    ap.add_argument("--no-reverse", action="store_true", help="不倒序，直接按传入顺序点击")
    ap.add_argument("--dry-run", action="store_true", help="仅校验参数与点击顺序，不操作同花顺")
    args = ap.parse_args()

    codes = parse_codes(args.codes)
    if not codes:
        print("ERROR: 未解析到合法 6 位股票代码", file=sys.stderr)
        return 1

    click_order = codes if args.no_reverse else list(reversed(codes))
    if args.dry_run:
        print(f"DRY_RUN count={len(codes)} top_expected={codes[:5]} click_first={click_order[:3]}")
        return 0

    click_codes_in_ths(click_order)
    time.sleep(0.8)
    recent = read_recent_browse(max(len(codes) + 5, 25))
    found = {x.split("|")[0] for x in recent[: len(codes) + 3]} | {x.split("|")[-1] for x in recent[: len(codes) + 3] if x.split("|")[-1]}
    missing = [c for c in codes if c not in found]

    if missing:
        retry_order = missing if args.no_reverse else list(reversed(missing))
        click_codes_in_ths(retry_order, wait_search=0.8, wait_open=0.7)
        time.sleep(0.8)
        recent = read_recent_browse(max(len(codes) + 5, 25))
        found = {x.split("|")[0] for x in recent[: len(codes) + 5]} | {x.split("|")[-1] for x in recent[: len(codes) + 5] if x.split("|")[-1]}
        missing = [c for c in codes if c not in found]

    print(f"VERIFIED: {len(codes) - len(missing)}/{len(codes)} | MISSING: {missing}")
    for i, item in enumerate(recent[: len(codes)], 1):
        print(f"  {i:2d}. {item}")
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
