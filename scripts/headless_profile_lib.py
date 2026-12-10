#!/opt/homebrew/bin/python3.13
"""Dedicated headless Playwright persistent-profile crawler (zero daily Chrome, zero Allow popup)."""
import fcntl, json, random, time
from pathlib import Path
from playwright.sync_api import sync_playwright

PROFILE_DIR = Path.home() / ".claude/browser-profiles/astock_headless_profile"
LOCK_FILE = Path("/tmp/astock_headless_profile.lock")
MEDIA_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".woff", ".ttf", "images.zsxq.com")
CHROME_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"


def profile_ready() -> bool:
    return (PROFILE_DIR / "Default/Cookies").exists() or (PROFILE_DIR / "Cookies").exists()


from tgb_headless_helper import JS_FETCH_AUTHOR_REPLIES, JS_FETCH_BODIES, JS_FETCH_REPLY_DETAILS, JS_FETCH_TOPICS


def tgb_fetch_headless(roster: list[dict], min_date: str, cached: dict[str, dict], fetch_comments: bool = True) -> tuple[list[dict], list[str]]:
    errs = []
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(PROFILE_DIR), headless=True, channel="chromium",
                user_agent=CHROME_UA, args=["--disable-blink-features=AutomationControlled"],
            )
            try:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto("https://www.tgb.cn/blog/7826561", wait_until="domcontentloaded", timeout=25000)
                items = [[r["uid"], r["kol"], r["tier"]] for r in roster]
                posts = page.evaluate(JS_FETCH_TOPICS, [items, min_date])
                uniq = {x["pid"]: x for x in posts}
                todo = [x for pid, x in uniq.items() if pid not in cached or len(cached[pid].get("btxt", "")) <= 260 or "image_urls" not in cached[pid]]
                captcha_hit = False
                if todo:
                    got = page.evaluate(JS_FETCH_BODIES, [x["pid"] for x in todo])
                    if "__CAPTCHA__" in got:
                        captcha_hit = True; errs.append(f"CAPTCHA_BLOCKED:{got['__CAPTCHA__']}")
                    else:
                        for x in todo:
                            g = got.get(x["pid"], {})
                            if g.get("btxt"):
                                old_cm = cached.get(x["pid"], {}).get("author_comments", [])
                                cached[x["pid"]] = {**x, "pub_dt": g.get("pub_dt") or f"{x['pub_date']} 18:00", "btxt": g["btxt"], "image_urls": g.get("image_urls", []), "author_comments": old_cm}
                if fetch_comments and not captcha_hit and uniq:
                    c_uids = sorted({str(x["uid"]) for x in uniq.values() if x["tier"] in ("core_attack", "defense_regime", "core4_strict") or str(x["uid"]) in ("13498098", "7105646")})
                    raw_rep = page.evaluate(JS_FETCH_AUTHOR_REPLIES, [c_uids, min_date, list(uniq.keys())]) if c_uids else []
                    if any("__CAPTCHA__" in r for r in raw_rep):
                        captcha_hit = True; errs.append("CAPTCHA_BLOCKED:moreReplyMod")
                    else:
                        new_pairs = []
                        by_pid: dict[str, dict[str, dict]] = {}
                        for pid in uniq:
                            if pid in cached:
                                by_pid[pid] = {str(c["rid"]): c for c in cached[pid].get("author_comments", []) if c.get("rid")}
                        for r in raw_rep:
                            pid, rid = r["pid"], str(r["rid"])
                            if pid not in by_pid or rid in by_pid[pid]:
                                continue
                            by_pid[pid][rid] = {"rid": rid, "pub_dt": r["pub_dt"], "text": r["text"], "image_urls": r.get("image_urls", [])}
                            if r.get("need_full"):
                                new_pairs.append([pid, rid])
                        if new_pairs:
                            det = page.evaluate(JS_FETCH_REPLY_DETAILS, new_pairs[:40])
                            if "__CAPTCHA__" in det:
                                captcha_hit = True; errs.append(f"CAPTCHA_BLOCKED:{det['__CAPTCHA__']}")
                            else:
                                for pid, rid in new_pairs[:40]:
                                    d = det.get(rid, {})
                                    if d.get("text"):
                                        by_pid[pid][rid]["text"] = d["text"]
                                    if d.get("image_urls"):
                                        by_pid[pid][rid]["image_urls"] = sorted(set(by_pid[pid][rid]["image_urls"] + d["image_urls"]))
                        for pid, rmap in by_pid.items():
                            if pid in cached:
                                cached[pid]["author_comments"] = sorted(rmap.values(), key=lambda c: c.get("pub_dt", ""))
                trunc = sum(1 for x in uniq.values() if len(cached.get(x["pid"], {}).get("btxt", "")) <= 260)
                if not captcha_hit and uniq and trunc / len(uniq) > 0.45:
                    errs.append(f"LOGIN_TRUNCATION_ALERT:{trunc}/{len(uniq)}<=260c")
                return [{**cached[pid], "tier": uniq[pid]["tier"], "kol": uniq[pid]["kol"]} for pid in uniq if pid in cached], errs
            finally:
                ctx.close()


def zsxq_fetch_headless(group_url: str, cutoff_str: str, existing_today: set[str], stop_on_seen: bool, parse_topic_fn, max_steps: int = 120) -> tuple[list[dict], bool, int, str]:
    queue: list[dict] = []
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(PROFILE_DIR), headless=True, channel="chromium",
                user_agent=CHROME_UA, viewport={"width": 1280, "height": 900},
                args=["--disable-blink-features=AutomationControlled"],
            )
            try:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.route("**/*", lambda route: route.abort() if any(e in route.request.url.lower() for e in MEDIA_EXTS) else route.continue_())
                def on_resp(resp):
                    if "api.zsxq.com" in resp.url and "/topics" in resp.url and resp.status == 200:
                        try:
                            queue.append(resp.json())
                        except Exception:
                            pass
                page.on("response", on_resp)
                page.goto(group_url, wait_until="domcontentloaded", timeout=30000)
                time.sleep(3.5)
                if "/login" in page.url:
                    return [], False, 0, "SKIP_NEED_LOGIN"
                all_rows, seen_th, no_new, reached, c1059 = [], set(), 0, False, 0
                for _ in range(max_steps):
                    got, batch_new, batch_times = 0, 0, []
                    while queue:
                        payload = queue.pop(0)
                        if not isinstance(payload, dict): continue
                        if not payload.get("succeeded"):
                            if payload.get("code") == 1059:
                                c1059 += 1; time.sleep(2.5)
                            continue
                        for tp in (payload.get("resp_data") or {}).get("topics") or []:
                            rec = parse_topic_fn(tp)
                            if not rec or rec["topic_hash"] in seen_th: continue
                            seen_th.add(rec["topic_hash"]); all_rows.append(rec); got += 1
                            if not tp.get("sticky"):
                                batch_times.append(rec["parsed_time"])
                                if rec["topic_hash"] not in existing_today: batch_new += 1
                    if (len(batch_times) >= 5 and max(batch_times) < cutoff_str) or c1059 >= 6:
                        reached = c1059 < 6; break
                    if stop_on_seen and len(batch_times) >= 5 and batch_new == 0:
                        reached = True; break
                    no_new = 0 if got > 0 else (no_new + 1)
                    if no_new >= 6: break
                    page.evaluate("window.scrollBy(0, Math.floor(window.innerHeight * 1.4))")
                    time.sleep(random.uniform(0.45, 0.85))
                return all_rows, reached, c1059, "OK_HEADLESS"
            finally:
                ctx.close()
