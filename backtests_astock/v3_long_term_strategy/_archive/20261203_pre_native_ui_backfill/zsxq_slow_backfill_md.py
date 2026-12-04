#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Segmented memory-resetting lightweight ZSXQ plain-text Markdown backfill (ZERO downloads, <200MB RAM)."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
import uuid
from zoneinfo import ZoneInfo

from zsxq_md_exporter import CACHE_DIR, DAILY_MD_DIR, upsert_posts_to_daily_md

TZ_CST = ZoneInfo("Asia/Shanghai")
GROUP_ID = "28888112822211"
GROUP_URL = f"https://wx.zsxq.com/group/{GROUP_ID}"
CDP_PROXY_BASE = "http://127.0.0.1:3456"
STATE_PATH = CACHE_DIR / "zsxq_backfill_state.json"
LOCK_PATH = CACHE_DIR / "zsxq_backfill.lock"

# 社区验证保号参数：单线程、count=20、7.0~14.0s 真人慢速随机间隔、四级梯度退避、熔断后强制冷却锁
DEFAULT_MAX_PAGES = 350
DEFAULT_MIN_SLEEP = 7.0
DEFAULT_MAX_SLEEP = 14.0
DEFAULT_COOLDOWN_HOURS = 4.0
DEFAULT_MAX_TOTAL_1059 = 3
BACKOFF_TIERS_1059 = (
    (25.0, 40.0),   # 第 1 次 1059
    (55.0, 80.0),   # 第 2 次 1059（非连续）
    (90.0, 120.0),  # 第 3 次 1059（仅在放宽上限时触发）
    (120.0, 160.0), # 第 4 次 1059
)

BLOCK_MEDIA_URLS = [
    "*images.zsxq.com*", "*.jpg*", "*.jpeg*", "*.png*",
    "*.webp*", "*.gif*", "*.mp4*", "*.woff*", "*.ttf*",
]


def _http_json(path: str, body: bytes | None = None, headers: dict | None = None, timeout: float = 15.0) -> dict | list:
    req = urllib.request.Request(
        f"{CDP_PROXY_BASE}{path}",
        data=body,
        headers=headers or {},
        method=("POST" if body is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _open_light_tab() -> str | None:
    opened = _http_json("/new?" + urllib.parse.urlencode({"url": GROUP_URL}), timeout=12.0)
    tid = opened.get("targetId") or opened.get("id") if isinstance(opened, dict) else None
    if not tid:
        return None
    # Immediately block all media/images so tab stays <150MB RAM and ~0% CPU
    for method, params in [("Network.enable", {}), ("Network.setBlockedURLs", {"urls": BLOCK_MEDIA_URLS})]:
        try:
            _http_json(
                f"/cdp?target={tid}",
                body=json.dumps({"method": method, "params": params}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                timeout=8.0,
            )
        except Exception:
            pass
    time.sleep(3.5)
    return tid


def _close_tab(tid: str | None) -> None:
    if not tid:
        return
    try:
        _http_json(f"/close?target={tid}", timeout=5.0)
    except Exception:
        pass


def _load_state(target_start_date: str) -> dict:
    st = {}
    if STATE_PATH.exists():
        try:
            st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            st = {}
    st["target_start_date"] = target_start_date
    st.setdefault("cursor_end_time", None)
    st.setdefault("oldest_fetched_time", None)
    st.setdefault("total_pages_fetched", 0)
    st.setdefault("total_topics_fetched", 0)
    return st


def _save_state(st: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_topic(tp: dict) -> dict | None:
    ct = str(tp.get("create_time") or "").strip()
    if len(ct) < 16:
        return None
    talk = tp.get("talk") or tp.get("question") or tp.get("solution") or {}
    text = str(talk.get("text") or tp.get("title") or "").strip()
    owner = talk.get("owner") or tp.get("owner") or {}
    author = str(owner.get("name") or "").strip() or "未知"
    # Strictly metadata file names ONLY — ZERO downloads
    files = talk.get("files") or []
    file_names = [str(f.get("name") or "") for f in files if isinstance(f, dict) and f.get("name")]
    parsed_time = ct.replace("T", " ")[:16]
    th = hashlib.sha256(f"{parsed_time}|{text[:160]}".encode("utf-8")).hexdigest()[:16]
    return {
        "topic_hash": th,
        "parsed_time": parsed_time,
        "create_time": ct,
        "author": author,
        "text": text,
        "file_names": file_names,
    }


def _seed_cursor_from_disk(st: dict) -> str | None:
    cur = st.get("cursor_end_time")
    if cur:
        return cur
    old = str(st.get("oldest_fetched_time") or "").strip()
    if len(old) >= 16 and old[:4].isdigit():
        return old[:10] + "T" + old[11:16] + ":00.000+0800"
    mds = sorted(DAILY_MD_DIR.glob("20*.md")) if DAILY_MD_DIR.exists() else []
    if mds:
        return f"{mds[0].stem}T23:59:59.000+0800"
    return None


def run_segmented_backfill(
    target_start_date: str = "2026-06-03",
    max_pages: int = DEFAULT_MAX_PAGES,
    segment_pages: int = 250,
    flush_every: int = 20,
    min_sleep: float = DEFAULT_MIN_SLEEP,
    max_sleep: float = DEFAULT_MAX_SLEEP,
    cooldown_hours: float = DEFAULT_COOLDOWN_HOURS,
    max_total_1059: int = DEFAULT_MAX_TOTAL_1059,
    ignore_cooldown: bool = False,
) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lock_fp = open(LOCK_PATH, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fp.close()
        res = {"status": "SKIP_ALREADY_RUNNING", "stop_reason": "SKIP_ALREADY_RUNNING"}
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return res

    t_start = time.monotonic()
    st = _load_state(target_start_date)

    # 强制长冷却锁：熔断冷却期内直接跳过，零请求防硬撞
    now_epoch = int(time.time())
    cd_until = int(st.get("cooldown_until_epoch") or 0)
    if (not ignore_cooldown) and cd_until > now_epoch:
        rem_min = round((cd_until - now_epoch) / 60.0, 1)
        cd_cst = datetime.fromtimestamp(cd_until, tz=TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST")
        res = {
            "status": "SKIP_IN_COOLDOWN",
            "stop_reason": "SKIP_IN_COOLDOWN",
            "cooldown_until_cst": cd_cst,
            "remaining_min": rem_min,
            "oldest_fetched_time": st.get("oldest_fetched_time"),
            "cursor_end_time": st.get("cursor_end_time"),
        }
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()
        return res

    # First close any legacy heavy reader tab left open from DOM scrolling
    old_tid = st.get("reader_target_id")
    if old_tid:
        _close_tab(old_tid)
        st["reader_target_id"] = None
        _save_state(st)
        print(f"[CLEANUP] Closed legacy heavy tab {old_tid}", flush=True)

    cursor = _seed_cursor_from_disk(st)
    if cursor and cursor[:10] < target_start_date:
        st["done"] = True
        _save_state(st)
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()
        return {"status": "DONE_TARGET_REACHED", "cursor": cursor}

    st["done"] = False
    pages_done = 0
    topics_total = 0
    stop_reason = "PAGE_BUDGET_REACHED"
    buffer: list[dict] = []
    days_touched: set[str] = set()
    next_rest_at = random.randint(20, 35)

    print(
        f"[START] segmented backfill cursor={cursor} target={target_start_date} "
        f"max_p={max_pages} sleep={min_sleep}~{max_sleep}s seg={segment_pages}p",
        flush=True,
    )

    tid: str | None = None
    seg_count = 0
    streak_1059 = 0
    total_1059 = 0
    try:
        while pages_done < max_pages:
            if tid is None:
                tid = _open_light_tab()
                if not tid:
                    stop_reason = "FUSE_CDP_OPEN_FAIL"
                    break
                seg_count = 0
                st["reader_target_id"] = tid

            qs = "scope=all&count=20" + (f"&end_time={urllib.parse.quote(cursor, safe='')}" if cursor else "")
            api_url = f"https://api.zsxq.com/v2/groups/{GROUP_ID}/topics?{qs}"
            req_headers = {
                "Accept": "application/json, text/plain, */*",
                "x-request-id": str(uuid.uuid4()),
                "x-timestamp": str(int(time.time())),
                "x-version": "2.0.0",
            }
            js = f"""(async () => {{
              try {{
                const r = await fetch({json.dumps(api_url)}, {{
                  method: 'GET',
                  credentials: 'include',
                  headers: {json.dumps(req_headers)}
                }});
                const txt = await r.text();
                return JSON.stringify({{ status: r.status, body: txt }});
              }} catch (e) {{
                return JSON.stringify({{ status: -1, err: String(e) }});
              }}
            }})()"""

            try:
                ev = _http_json(f"/eval?target={tid}", body=js.encode("utf-8"), timeout=15.0)
                rv = ev.get("value") if isinstance(ev, dict) else ""
                if not isinstance(rv, str) or not rv.startswith("{"):
                    stop_reason = "FUSE_BAD_EVAL"
                    break
                resp = json.loads(rv)
            except Exception as exc:
                stop_reason = f"FUSE_EVAL_EXC_{type(exc).__name__}"
                break

            if resp.get("status") != 200:
                stop_reason = f"FUSE_HTTP_{resp.get('status')}"
                break
            payload = json.loads(resp.get("body") or "{}")
            if not payload.get("succeeded"):
                code = payload.get("code")
                if code == 1059:
                    streak_1059 += 1
                    total_1059 += 1
                    if streak_1059 >= 2:
                        stop_reason = f"FUSE_API_CODE_1059_STREAK_{streak_1059}"
                        break
                    if total_1059 >= max_total_1059:
                        stop_reason = f"FUSE_API_CODE_1059_TOTAL_{total_1059}"
                        break
                    tier_lo, tier_hi = BACKOFF_TIERS_1059[min(total_1059 - 1, len(BACKOFF_TIERS_1059) - 1)]
                    bk = random.uniform(tier_lo, tier_hi)
                    print(
                        f"[BACKOFF_1059] streak={streak_1059}/2 total={total_1059}/{max_total_1059} "
                        f"refresh_tab=True sleeping {bk:.1f}s at pages={pages_done}",
                        flush=True,
                    )
                    # 关闭旧后台页，退避后重开刷新浏览器会话态
                    _close_tab(tid)
                    tid = None
                    st["reader_target_id"] = None
                    time.sleep(bk)
                    continue
                stop_reason = f"FUSE_API_CODE_{code}"
                break
            streak_1059 = 0

            topics = (payload.get("resp_data") or {}).get("topics") or []
            if not topics:
                stop_reason = "NO_MORE_TOPICS_END_OF_GROUP"
                st["done"] = True
                break

            batch_cts: list[str] = []
            for tp in topics:
                rec = _parse_topic(tp)
                if rec:
                    buffer.append(rec)
                    batch_cts.append(rec["create_time"])

            pages_done += 1
            seg_count += 1
            if batch_cts:
                oldest = min(batch_cts)
                if oldest == cursor:
                    stop_reason = "FUSE_CURSOR_STUCK"
                    break
                cursor = oldest
                st["cursor_end_time"] = cursor
                st["oldest_fetched_time"] = cursor.replace("T", " ")[:16]

            # Flush to daily .md every flush_every pages or on completion
            hit_target = bool(cursor and cursor[:10] < target_start_date)
            if len(buffer) >= flush_every * 20 or hit_target or pages_done >= max_pages:
                run_ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST")
                n_buf = len(buffer)
                md_sum = upsert_posts_to_daily_md(buffer, run_ts=run_ts)
                days_touched.update(md_sum.keys())
                topics_total += n_buf
                buffer.clear()
                st["last_run_epoch"] = int(time.time())
                st["last_run_cst"] = run_ts
                st["total_pages_fetched"] = int(st.get("total_pages_fetched") or 0) + flush_every
                st["total_topics_fetched"] = int(st.get("total_topics_fetched") or 0) + n_buf
                st["last_status"] = f"RUNNING_{st.get('oldest_fetched_time')}"
                _save_state(st)
                el = (time.monotonic() - t_start) / 60.0
                print(f"[FLUSH] pages={pages_done} topics={topics_total} oldest={st['oldest_fetched_time']} days_new={len(days_touched)} elapsed={el:.1f}m", flush=True)

            if hit_target:
                stop_reason = "TARGET_START_DATE_REACHED"
                st["done"] = True
                break

            # Segment memory reset: close tab every segment_pages and reopen fresh
            if seg_count >= segment_pages:
                _close_tab(tid)
                tid = None
                st["reader_target_id"] = None
                _save_state(st)
                print(f"[MEM_RESET] Closed tab at pages={pages_done} oldest={st.get('oldest_fetched_time')}, resting 12s", flush=True)
                time.sleep(12.0)
                continue

            if pages_done >= next_rest_at:
                rs = random.uniform(25.0, 50.0)
                print(f"[REST] pages={pages_done} resting {rs:.1f}s", flush=True)
                time.sleep(rs)
                next_rest_at = pages_done + random.randint(20, 35)
            else:
                time.sleep(random.uniform(min_sleep, max_sleep))
    finally:
        if buffer:
            run_ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST")
            n_buf = len(buffer)
            md_sum = upsert_posts_to_daily_md(buffer, run_ts=run_ts)
            days_touched.update(md_sum.keys())
            topics_total += n_buf
        _close_tab(tid)
        st["reader_target_id"] = None
        end_epoch = int(time.time())
        st["last_run_epoch"] = end_epoch
        st["last_run_cst"] = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST")
        st["last_status"] = stop_reason
        if stop_reason.startswith("FUSE_") and cooldown_hours > 0:
            cd_ep = end_epoch + int(cooldown_hours * 3600)
            st["last_fuse_epoch"] = end_epoch
            st["cooldown_until_epoch"] = cd_ep
            st["cooldown_until_cst"] = datetime.fromtimestamp(cd_ep, tz=TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST")
        elif stop_reason in ("PAGE_BUDGET_REACHED", "TARGET_START_DATE_REACHED", "NO_MORE_TOPICS_END_OF_GROUP"):
            st.pop("cooldown_until_epoch", None)
            st.pop("cooldown_until_cst", None)
        _save_state(st)
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()

    res = {
        "status": "OK" if st.get("done") else stop_reason,
        "stop_reason": stop_reason,
        "pages_done": pages_done,
        "topics_saved": topics_total,
        "oldest_fetched_time": st.get("oldest_fetched_time"),
        "cursor_end_time": st.get("cursor_end_time"),
        "cooldown_until_cst": st.get("cooldown_until_cst"),
        "done": st.get("done"),
        "days_touched_count": len(days_touched),
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-start-date", type=str, default="2026-06-03")
    ap.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    ap.add_argument("--segment-pages", type=int, default=250)
    ap.add_argument("--flush-every", type=int, default=20)
    ap.add_argument("--min-sleep", type=float, default=DEFAULT_MIN_SLEEP)
    ap.add_argument("--max-sleep", type=float, default=DEFAULT_MAX_SLEEP)
    ap.add_argument("--cooldown-hours", type=float, default=DEFAULT_COOLDOWN_HOURS)
    ap.add_argument("--max-1059", type=int, default=DEFAULT_MAX_TOTAL_1059)
    ap.add_argument("--ignore-cooldown", action="store_true")
    args = ap.parse_args()
    run_segmented_backfill(
        target_start_date=args.target_start_date,
        max_pages=args.max_pages,
        segment_pages=args.segment_pages,
        flush_every=args.flush_every,
        min_sleep=args.min_sleep,
        max_sleep=args.max_sleep,
        cooldown_hours=args.cooldown_hours,
        max_total_1059=args.max_1059,
        ignore_cooldown=args.ignore_cooldown,
    )
