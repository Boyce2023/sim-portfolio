#!/opt/homebrew/bin/python3.13
"""Dedicated headless Playwright crawler: pure incognito for Taoguba (zero login/cookies/CDP) + persistent profile for ZSXQ only."""
from __future__ import annotations

import datetime as dt
import random
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

from crawler_guard_lib import (
    CHROME_UA,
    PaginationGuard,
    SoftFuseTracker,
    _load_locked,
    _state_lock,
    browser_profile_lock,
    classify_tgb_block,
    extract_domain,
    get_policy,
    guard_check,
    record_requests,
    record_success,
    trip_circuit,
)
from tgb_headless_helper import JS_EXTRACT_BLOG_POSTS, JS_EXTRACT_POST_AND_AUTHOR_REPLIES

PROFILE_DIR = Path.home() / ".claude/browser-profiles/astock_headless_profile"
MEDIA_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".woff", ".ttf", "images.zsxq.com")
TGB_SKIP_EXTS = (".mp4", ".woff", ".woff2", ".ttf", ".gif", "doubleclick", "hm.baidu.com")
PW_STABILITY_ARGS = ["--disable-dev-shm-usage", "--no-first-run", "--no-default-browser-check"]


def profile_ready() -> bool:
    return (PROFILE_DIR / "Default/Cookies").exists() or (PROFILE_DIR / "Cookies").exists()


def _trip_tgb(errs: list[str], url: str, html: str = "", has_el: bool = False) -> bool:
    cls, det = classify_tgb_block(url, html, has_el)
    if not cls:
        return False
    trip_circuit("www.tgb.cn", cls, det)
    errs.append(f"{cls}:{det}")
    return True


def tgb_fetch_headless(roster: list[dict], min_date: str, cached: dict[str, dict], fetch_comments: bool = True) -> tuple[list[dict], list[str]]:
    """Pure anonymous ephemeral incognito headless Chromium for Taoguba (ZERO login, ZERO PROFILE_DIR, ZERO Chrome CDP)."""
    allowed, reason, budget = guard_check("www.tgb.cn", planned_reqs=min(len(roster) + 12, 38))
    if not allowed:
        return [], [reason]
    errs, reqs_used, halted, budget_hit, clean_ok = [], 0, False, False, False
    uniq: dict[str, dict] = {}
    attempted_pids: set[str] = set()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, channel="chromium",
            args=PW_STABILITY_ARGS + ["--no-proxy-server"],
        )
        ctx = browser.new_context(
            user_agent=CHROME_UA, viewport={"width": 1280, "height": 900},
        )
        try:
            page = ctx.new_page()
            page.route("**/*", lambda rt: rt.abort() if any(e in rt.request.url.lower() for e in TGB_SKIP_EXTS) else rt.continue_())
            prio = lambda r: (0 if r["tier"] in ("core_attack", "core4_strict") else (1 if r["tier"] == "defense_regime" else (2 if str(r["uid"]) in ("13498098", "7105646") else 3)))
            ordered = sorted(roster, key=prio)
            for idx, r in enumerate(ordered):
                if halted or reqs_used >= budget:
                    if reqs_used >= budget and not halted:
                        budget_hit = True
                        errs.append(f"BUDGET_CAP_REACHED:{reqs_used}/{budget}")
                    break
                if idx > 0:
                    time.sleep(random.uniform(2.4, 4.2))
                uid = str(r["uid"])
                resp = page.goto(f"https://www.tgb.cn/blog/{uid}", wait_until="domcontentloaded", timeout=22000)
                reqs_used += 1
                if resp and resp.status in (401, 403, 429):
                    ec = "AUTH_EXPIRED" if resp.status == 401 else "RATE_LIMIT_BLOCK"
                    trip_circuit("www.tgb.cn", ec, f"HTTP_{resp.status}:/blog/{uid}")
                    errs.append(f"{ec}:HTTP_{resp.status}"); halted = True; break
                b = page.evaluate(JS_EXTRACT_BLOG_POSTS, [uid, r["kol"], r["tier"], min_date])
                if _trip_tgb(errs, page.url, b.get("html_head", ""), bool(b.get("total_links"))):
                    halted = True; break
                for x in b.get("posts") or []:
                    uniq[x["pid"]] = x
            todo = [] if halted else [
                x for pid, x in uniq.items()
                if pid not in cached or (len(cached[pid].get("btxt", "")) <= 260 and not cached[pid].get("short_ok")) or "image_urls" not in cached[pid]
            ]
            for x in todo[:16]:
                if halted or reqs_used >= budget:
                    if reqs_used >= budget and not halted:
                        budget_hit = True
                        errs.append(f"BUDGET_CAP_REACHED:{reqs_used}/{budget}")
                    break
                time.sleep(random.uniform(2.6, 4.4))
                resp = page.goto(f"https://www.tgb.cn/a/{x['pid']}", wait_until="domcontentloaded", timeout=22000)
                reqs_used += 1
                attempted_pids.add(x["pid"])
                if resp and resp.status in (401, 403, 429):
                    ec = "AUTH_EXPIRED" if resp.status == 401 else "RATE_LIMIT_BLOCK"
                    trip_circuit("www.tgb.cn", ec, f"HTTP_{resp.status}:/a/{x['pid']}")
                    errs.append(f"{ec}:HTTP_{resp.status}"); halted = True; break
                g = page.evaluate(JS_EXTRACT_POST_AND_AUTHOR_REPLIES, str(x["uid"]))
                if _trip_tgb(errs, page.url, g.get("html_head", ""), bool(g.get("has_el"))):
                    halted = True; break
                if g.get("btxt"):
                    old_map = {str(c["rid"]): c for c in cached.get(x["pid"], {}).get("author_comments", []) if c.get("rid")}
                    if fetch_comments:
                        for c in g.get("author_comments") or []:
                            rid = str(c.get("rid") or "")
                            if rid and rid not in old_map:
                                old_map[rid] = c
                    merged_cm = sorted(old_map.values(), key=lambda c: c.get("pub_dt", ""))
                    cached[x["pid"]] = {
                        **x,
                        "pub_dt": g.get("pub_dt") or f"{x['pub_date']} 18:00",
                        "btxt": g["btxt"],
                        "image_urls": g.get("image_urls", []),
                        "author_comments": merged_cm,
                        "short_ok": bool(g.get("has_el") and len(g["btxt"]) <= 260),
                    }
            eval_pids = [pid for pid in uniq if pid in cached or pid in attempted_pids]
            trunc = sum(1 for pid in eval_pids if len(cached.get(pid, {}).get("btxt", "")) <= 260 and not cached.get(pid, {}).get("short_ok"))
            if not halted and len(eval_pids) >= 3 and trunc / len(eval_pids) > 0.45:
                trip_circuit("www.tgb.cn", "AUTH_EXPIRED", f"trunc={trunc}/{len(eval_pids)}<=260c")
                errs.append(f"AUTH_EXPIRED:trunc={trunc}/{len(eval_pids)}<=260c")
            elif not halted:
                clean_ok = True
            return [{**cached[pid], "tier": uniq[pid]["tier"], "kol": uniq[pid]["kol"]} for pid in uniq if pid in cached], errs
        finally:
            try:
                ctx.close()
            finally:
                try:
                    browser.close()
                finally:
                    if reqs_used > 0:
                        record_requests("www.tgb.cn", reqs_used)
                    if clean_ok:
                        record_success("www.tgb.cn")

def _remaining_daily_quota(domain: str) -> int:
    dom = extract_domain(domain)
    cfg = get_policy(dom)
    today = dt.date.today().isoformat()
    with _state_lock():
        st = _load_locked()
        if st.get("_corrupt"):
            return 0
        d = (st.get("domains") or {}).get(dom) or {}
        used = int(d.get("daily_count", 0)) if d.get("daily_date") == today else 0
        return max(0, int(cfg["daily"]) - used)


def zsxq_fetch_headless(group_url: str, cutoff_str: str, existing_today: set[str], stop_on_seen: bool, parse_topic_fn, max_steps: int = 120, reserve_daily: int = 0) -> tuple[list[dict], bool, int, str]:
    allowed, reason, budget = guard_check("wx.zsxq.com", planned_reqs=min(max_steps, 120))
    if not allowed:
        return [], False, 0, reason
    effective_budget = budget
    if reserve_daily > 0:
        per_run_cap = int(get_policy("wx.zsxq.com")["per_run"])
        if reason == "HALF_OPEN_PROBE":
            rem_daily = _remaining_daily_quota("wx.zsxq.com")
            if rem_daily <= reserve_daily:
                return [], False, 0, f"GUARD_RESERVE_YIELD(rem={rem_daily}<={reserve_daily})"
            effective_budget = min(budget, max(1, rem_daily - reserve_daily))
        elif budget <= reserve_daily:
            return [], False, 0, f"GUARD_RESERVE_YIELD(rem={budget}<={reserve_daily})"
        elif budget < per_run_cap:
            effective_budget = max(1, budget - reserve_daily)
        else:
            rem_daily = _remaining_daily_quota("wx.zsxq.com")
            if reserve_daily >= per_run_cap and rem_daily <= reserve_daily:
                return [], False, 0, f"GUARD_RESERVE_YIELD(rem={rem_daily}<={reserve_daily})"
            if rem_daily > reserve_daily:
                effective_budget = min(budget, rem_daily - reserve_daily)
    queue: list[dict] = []
    http_block: list[tuple[int, str]] = []
    api_reqs, clean_ok = 0, False
    fuse = SoftFuseTracker(max_consecutive=2, max_total=5)
    pguard = PaginationGuard(max_pages=min(max_steps, effective_budget), max_zero_new_pages=6)
    with browser_profile_lock(PROFILE_DIR) as pdir:
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(pdir), headless=True, channel="chromium",
                user_agent=CHROME_UA, viewport={"width": 1280, "height": 900},
                args=PW_STABILITY_ARGS,
            )
            try:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.route("**/*", lambda route: route.abort() if any(e in route.request.url.lower() for e in MEDIA_EXTS) else route.continue_())
                def on_resp(resp):
                    nonlocal api_reqs
                    if "api.zsxq.com" in resp.url and "/topics" in resp.url:
                        api_reqs += 1
                        if resp.status in (401, 403, 429):
                            http_block.append((resp.status, resp.url))
                            return
                        if resp.status == 200:
                            try:
                                queue.append(resp.json())
                            except Exception:
                                http_block.append((200, "invalid_json_soft_block"))
                page.on("response", on_resp)
                resp0 = page.goto(group_url, wait_until="domcontentloaded", timeout=30000)
                if resp0 and resp0.status in (401, 403, 429):
                    ec = "AUTH_EXPIRED" if resp0.status == 401 else "RATE_LIMIT_BLOCK"
                    trip_circuit("wx.zsxq.com", ec, f"HTTP_{resp0.status}")
                    return [], False, 0, f"{ec}:HTTP_{resp0.status}"
                time.sleep(3.5)
                if "/login" in page.url:
                    trip_circuit("wx.zsxq.com", "AUTH_EXPIRED", page.url)
                    return [], False, 0, "SKIP_NEED_LOGIN"
                all_rows, seen_th, no_new, reached = [], set(), 0, False
                for _ in range(min(max_steps, effective_budget)):
                    if http_block:
                        st_code, u_blk = http_block[0]
                        ec = "AUTH_EXPIRED" if st_code == 401 else "RATE_LIMIT_BLOCK"
                        trip_circuit("wx.zsxq.com", ec, f"api_http_{st_code}:{u_blk[:80]}")
                        return all_rows, False, fuse.total, f"{ec}:HTTP_{st_code}"
                    got, batch_new, batch_times, batch_ids = 0, 0, [], []
                    while queue:
                        payload = queue.pop(0)
                        if not isinstance(payload, dict):
                            continue
                        if not payload.get("succeeded"):
                            if payload.get("code") == 1059:
                                if fuse.hit("zsxq_1059"):
                                    break
                                time.sleep(random.uniform(2.5, 4.2))
                            continue
                        fuse.ok()
                        for tp in (payload.get("resp_data") or {}).get("topics") or []:
                            rec = parse_topic_fn(tp)
                            if not rec:
                                continue
                            batch_ids.append(rec["topic_hash"])
                            if rec["topic_hash"] in seen_th:
                                continue
                            seen_th.add(rec["topic_hash"]); all_rows.append(rec); got += 1
                            if not tp.get("sticky"):
                                batch_times.append(rec["parsed_time"])
                                if rec["topic_hash"] not in existing_today:
                                    batch_new += 1
                    if fuse.tripped:
                        trip_circuit("wx.zsxq.com", "RATE_LIMIT_BLOCK", f"zsxq_1059_consec={fuse.consecutive}_tot={fuse.total}", manual_unlock=False, cooldown_hours=2)
                        return all_rows, False, fuse.total, f"RATE_LIMIT_1059(c={fuse.consecutive},t={fuse.total})"
                    if batch_ids:
                        pg_ok, _, _ = pguard.record_page(batch_ids)
                        if not pg_ok:
                            reached = True
                            break
                    if len(batch_times) >= 5 and max(batch_times) < cutoff_str:
                        reached = True
                        break
                    if stop_on_seen and len(batch_times) >= 1 and batch_new == 0:
                        reached = True
                        break
                    no_new = 0 if got > 0 else (no_new + 1)
                    if no_new >= 6 or api_reqs >= effective_budget:
                        break
                    page.evaluate("window.scrollBy(0, Math.floor(window.innerHeight * 1.4))")
                    time.sleep(random.uniform(0.85, 1.45))
                if api_reqs == 0 and len(all_rows) == 0:
                    return all_rows, False, fuse.total, "EMPTY_SPA_NO_XHR"
                clean_ok = True
                return all_rows, reached, fuse.total, "OK_HEADLESS"
            finally:
                try:
                    ctx.close()
                finally:
                    if api_reqs > 0:
                        record_requests("wx.zsxq.com", api_reqs)
                    if clean_ok:
                        record_success("wx.zsxq.com")
