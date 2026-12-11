#!/opt/homebrew/bin/python3.13
"""One-time headed Playwright login helper for dedicated headless profile (ONLY run on explicit Buwen request)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from crawler_guard_lib import browser_profile_lock

PROFILE_DIR = Path.home() / ".claude/browser-profiles/astock_headless_profile"
PW_STABILITY_ARGS = ["--disable-dev-shm-usage", "--no-first-run", "--no-default-browser-check"]


def main() -> int:
    print(f"Launching one-time login window using persistent profile: {PROFILE_DIR}", flush=True)
    with browser_profile_lock(PROFILE_DIR) as pdir:
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(pdir),
                headless=False,
                viewport={"width": 1220, "height": 820},
                args=PW_STABILITY_ARGS,
            )
            try:
                p1 = ctx.pages[0] if ctx.pages else ctx.new_page()
                p1.goto("https://wx.zsxq.com/", wait_until="domcontentloaded", timeout=30000)
                p2 = ctx.new_page()
                p2.goto("https://www.tgb.cn/user/login", wait_until="domcontentloaded", timeout=30000)
                p1.bring_to_front()
                print("READY: Tab 1 = ZSXQ, Tab 2 = Taoguba. Close browser window after logging into both.", flush=True)
                t0 = time.time()
                while time.time() - t0 < 600:
                    try:
                        if len(ctx.pages) == 0:
                            break
                    except Exception:
                        break
                    time.sleep(1.0)
            finally:
                try:
                    ctx.close()
                except Exception:
                    pass
    print("LOGIN_WINDOW_CLOSED: persistent profile saved.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
