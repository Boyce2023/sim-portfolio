#!/opt/homebrew/bin/python3.13
"""Dedicated headless Playwright persistent-profile crawler with 3-state circuit breaker, exclusive profile lock, and dual soft-fuse."""
from __future__ import annotations

import random
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

from crawler_guard_lib import (
    CHROME_UA,
    PaginationGuard,
    SoftFuseTracker,
    browser_profile_lock,
    classify_tgb_block,
    guard_check,
    record_requests,
    record_success,
    trip_circuit,
)
from tgb_headless_helper import JS_FETCH_AUTHOR_REPLIES, JS_FETCH_REPLY_DETAILS, JS_FETCH_TOPICS

PROFILE_DIR = Path.home() / ".claude/browser-profiles/astock_headless_profile"
MEDIA_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".woff", ".ttf", "images.zsxq.com")
TGB_SKIP_EXTS = (".mp4", ".woff", ".woff2", ".ttf", ".gif", "doubleclick", "hm.baidu.com")
PW_STABILITY_ARGS = ["--disable-dev-shm-usage", "--no-first-run", "--no-default-browser-check"]

JS_EXTRACT_POST = """() => {
  const el = document.querySelector('#first') || document.querySelector('.p_coten');
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  const imgs = []; const seen = new Set();
  if (el) {
    for (const im of el.querySelectorAll('img')) {
      const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('data-src') || im.getAttribute('src') || '').trim();
      if (goodImg(u) && !seen.has(u)) { seen.add(u); imgs.push(u); }
    }
  }
  const h = document.documentElement.innerHTML || '';
  const m = h.match(/202[0-9]-[0-9]{2}-[0-9]{2}\\s+[0-9]{2}:[0-9]{2}/);
  return {has_el: !!el, pub_dt: m ? m[0] : '', btxt: el ? el.innerText.replace(/\\s+/g, ' ').trim() : '', image_urls: imgs, html_head: h.slice(0, 2500)};
}"""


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
    allowed, reason, budget = guard_check("www.tgb.cn", planned_reqs=len(roster))
    if not allowed:
        return [], [reason]
    errs, reqs_used, halted, budget_hit, clean_ok = [], 0, False, False, False
    with browser_profile_lock(PROFILE_DIR) as pdir:
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(pdir), headless=True, channel="chromium",
                user_agent=CHROME_UA, args=PW_STABILITY_ARGS,
            )
            try:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.route("**/*", lambda rt: rt.abort() if any(e in rt.request.url.lower() for e in TGB_SKIP_EXTS) else rt.continue_())
                resp0 = page.goto("https://www.tgb.cn/blog/7826561", wait_until="domcontentloaded", timeout=25000)
                reqs_used += 1
                if (resp0 and resp0.status in (401, 403, 429)) or _trip_tgb(errs, page.url, page.content()[:2500], False):
                    if not errs:
                        ec = "AUTH_EXPIRED" if resp0 and resp0.status == 401 else "RATE_LIMIT_BLOCK"
                        trip_circuit("www.tgb.cn", ec, f"HTTP_{resp0.status}")
                        errs.append(f"{ec}:HTTP_{resp0.status}")
                    return [], errs
                prio = lambda r: (0 if r["tier"] in ("core_attack", "core4_strict") else (1 if r["tier"] == "defense_regime" else (2 if str(r["uid"]) in ("13498098", "7105646") else 3)))
                items = [[r["uid"], r["kol"], r["tier"]] for r in sorted(roster, key=prio)]
                max_topics = max(1, min(len(items), budget - reqs_used))
                res_t = page.evaluate(JS_FETCH_TOPICS, [items[:max_topics], min_date])
                posts = res_t.get("posts", []) if isinstance(res_t, dict) else res_t
                blk_t = res_t.get("blocked", "") if isinstance(res_t, dict) else ""
                reqs_used += min(max_topics, int(res_t.get("reqs", max_topics)) if isinstance(res_t, dict) else max_topics)
                uniq = {x["pid"]: x for x in posts}
                halted = bool(blk_t and _trip_tgb(errs, blk_t, blk_t, False))
                todo = [] if halted else [x for pid, x in uniq.items() if pid not in cached or (len(cached[pid].get("btxt", "")) <= 260 and not cached[pid].get("short_ok")) or "image_urls" not in cached[pid]]
                attempted_pids: set[str] = set()
                for x in todo:
                    if halted or reqs_used >= budget:
                        if reqs_used >= budget and not halted:
                            budget_hit = True
                            errs.append(f"BUDGET_CAP_REACHED:{reqs_used}/{budget}")
                        break
                    time.sleep(random.uniform(2.4, 4.2))
                    resp = page.goto(f"https://www.tgb.cn/a/{x['pid']}", wait_until="domcontentloaded", timeout=22000)
                    reqs_used += 1
                    attempted_pids.add(x["pid"])
                    if resp and resp.status in (401, 403, 429):
                        ec = "AUTH_EXPIRED" if resp.status == 401 else "RATE_LIMIT_BLOCK"
                        trip_circuit("www.tgb.cn", ec, f"HTTP_{resp.status}:/a/{x['pid']}")
                        errs.append(f"{ec}:HTTP_{resp.status}"); halted = True; break
                    g = page.evaluate(JS_EXTRACT_POST)
                    if _trip_tgb(errs, page.url, g.get("html_head", ""), bool(g.get("has_el"))):
                        halted = True; break
                    if g.get("btxt"):
                        old_cm = cached.get(x["pid"], {}).get("author_comments", [])
                        cached[x["pid"]] = {**x, "pub_dt": g.get("pub_dt") or f"{x['pub_date']} 18:00", "btxt": g["btxt"], "image_urls": g.get("image_urls", []), "author_comments": old_cm, "short_ok": bool(g.get("has_el") and len(g["btxt"]) <= 260)}
                if fetch_comments and not halted and not budget_hit and uniq and reqs_used < budget:
                    c_uids = sorted({str(x["uid"]) for x in uniq.values() if x["tier"] in ("core_attack", "defense_regime", "core4_strict") or str(x["uid"]) in ("13498098", "7105646")})
                    c_uids = c_uids[:max(0, budget - reqs_used)]
                    raw_rep = page.evaluate(JS_FETCH_AUTHOR_REPLIES, [c_uids, min_date, list(uniq.keys())]) if c_uids else []
                    reqs_used += len(c_uids)
                    blk_r = next((r["__CAPTCHA__"] for r in raw_rep if "__CAPTCHA__" in r), "")
                    if blk_r:
                        halted = _trip_tgb(errs, blk_r, blk_r, False) or True
                    new_pairs, by_pid = [], {pid: {str(c["rid"]): c for c in cached[pid].get("author_comments", []) if c.get("rid")} for pid in uniq if pid in cached}
                    for r in raw_rep:
                        if "__CAPTCHA__" in r: continue
                        pid, rid = r["pid"], str(r["rid"])
                        if pid not in by_pid or rid in by_pid[pid]: continue
                        by_pid[pid][rid] = {"rid": rid, "pub_dt": r["pub_dt"], "text": r["text"], "image_urls": r.get("image_urls", [])}
                        if r.get("need_full"): new_pairs.append([pid, rid])
                    cap_det = min(15, max(0, budget - reqs_used))
                    if new_pairs and not halted and cap_det > 0:
                        det = page.evaluate(JS_FETCH_REPLY_DETAILS, new_pairs[:cap_det])
                        reqs_used += min(len(new_pairs), cap_det)
                        for pid, rid in new_pairs[:cap_det]:
                            d = det.get(rid, {})
                            if d.get("text"): by_pid[pid][rid]["text"] = d["text"]
                            if d.get("image_urls"): by_pid[pid][rid]["image_urls"] = sorted(set(by_pid[pid][rid]["image_urls"] + d["image_urls"]))
                        if "__CAPTCHA__" in det:
                            halted = _trip_tgb(errs, det["__CAPTCHA__"], det["__CAPTCHA__"], False) or True
                    for pid, rmap in by_pid.items():
                        if pid in cached: cached[pid]["author_comments"] = sorted(rmap.values(), key=lambda c: c.get("pub_dt", ""))
                # Evaluate truncation ONLY on posts actually fetched/cached (never false-trigger on budget-skipped posts)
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
                    if reqs_used > 0:
                        record_requests("www.tgb.cn", reqs_used)
                    if clean_ok:
                        record_success("www.tgb.cn")


def zsxq_fetch_headless(group_url: str, cutoff_str: str, existing_today: set[str], stop_on_seen: bool, parse_topic_fn, max_steps: int = 120) -> tuple[list[dict], bool, int, str]:
    allowed, reason, budget = guard_check("wx.zsxq.com", planned_reqs=min(max_steps, 120))
    if not allowed:
        return [], False, 0, reason
    queue: list[dict] = []
    http_block: list[tuple[int, str]] = []
    steps_done, clean_ok = 0, False
    fuse = SoftFuseTracker(max_consecutive=2, max_total=5)
    pguard = PaginationGuard(max_pages=min(max_steps, budget), max_zero_new_pages=6)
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
                    if "api.zsxq.com" in resp.url and "/topics" in resp.url:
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
                steps_done += 1
                if resp0 and resp0.status in (401, 403, 429):
                    ec = "AUTH_EXPIRED" if resp0.status == 401 else "RATE_LIMIT_BLOCK"
                    trip_circuit("wx.zsxq.com", ec, f"HTTP_{resp0.status}")
                    return [], False, 0, f"{ec}:HTTP_{resp0.status}"
                time.sleep(3.5)
                if "/login" in page.url:
                    trip_circuit("wx.zsxq.com", "AUTH_EXPIRED", page.url)
                    return [], False, 0, "SKIP_NEED_LOGIN"
                all_rows, seen_th, no_new, reached = [], set(), 0, False
                for _ in range(min(max_steps, budget)):
                    if http_block:
                        st_code, u_blk = http_block[0]
                        ec = "AUTH_EXPIRED" if st_code == 401 else "RATE_LIMIT_BLOCK"
                        trip_circuit("wx.zsxq.com", ec, f"api_http_{st_code}:{u_blk[:80]}")
                        return all_rows, False, fuse.total, f"{ec}:HTTP_{st_code}"
                    steps_done += 1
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
                    if stop_on_seen and len(batch_times) >= 5 and batch_new == 0:
                        reached = True
                        break
                    no_new = 0 if got > 0 else (no_new + 1)
                    if no_new >= 6:
                        break
                    page.evaluate("window.scrollBy(0, Math.floor(window.innerHeight * 1.4))")
                    time.sleep(random.uniform(0.85, 1.45))
                clean_ok = True
                return all_rows, reached, fuse.total, "OK_HEADLESS"
            finally:
                try:
                    ctx.close()
                finally:
                    if steps_done > 0:
                        record_requests("wx.zsxq.com", steps_done)
                    if clean_ok:
                        record_success("wx.zsxq.com")
