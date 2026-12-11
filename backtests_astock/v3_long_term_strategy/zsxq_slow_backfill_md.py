#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Native UI timeline-click + human-scroll + passive XHR observer ZSXQ plain-text backfill."""
from __future__ import annotations

import argparse
import calendar
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import time
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from crawler_guard_lib import guard_check, trip_circuit
from zsxq_md_exporter import CACHE_DIR, DAILY_MD_DIR, upsert_posts_to_daily_md

TZ_CST = ZoneInfo("Asia/Shanghai")
GROUP_ID = "28888112822211"
GROUP_URL = f"https://wx.zsxq.com/group/{GROUP_ID}"
CDP_PROXY_BASE = "http://127.0.0.1:3456"
STATE_PATH = CACHE_DIR / "zsxq_backfill_state.json"
LOCK_PATH = CACHE_DIR / "zsxq_backfill.lock"

# 保号参数：原生界面时间轴点击 + 真人慢速分段滚动 + 只读被动 XHR 旁听 + 熔断强制冷却锁
DEFAULT_MAX_PAGES = 350
DEFAULT_MIN_SLEEP = 6.5
DEFAULT_MAX_SLEEP = 13.5
DEFAULT_COOLDOWN_HOURS = 4.0
DEFAULT_MAX_TOTAL_1059 = 3
BACKOFF_TIERS_1059 = (
    (30.0, 50.0),   # 第 1 次非连续 1059
    (65.0, 95.0),   # 第 2 次非连续 1059
    (95.0, 130.0),  # 仅在放宽上限时触发
)

BLOCK_MEDIA_URLS = [
    "*images.zsxq.com*", "*.jpg*", "*.jpeg*", "*.png*",
    "*.webp*", "*.gif*", "*.mp4*", "*.woff*", "*.ttf*",
]

HOOK_INSTALL_JS = """(() => {
  if (window.__zsxqHookInstalled) return 'ALREADY_INSTALLED';
  window.__zsxqHookInstalled = true;
  window.__zsxqQueue = [];
  window.__zsxqHookStats = { xhr: 0, fetch: 0, errors: 0 };

  const pushItem = (url, status, body) => {
    try {
      window.__zsxqQueue.push({
        url: String(url || ''),
        status: Number(status || 0),
        body: String(body || ''),
        ts: Date.now()
      });
    } catch (e) {
      window.__zsxqHookStats.errors += 1;
    }
  };

  const origOpen = XMLHttpRequest.prototype.open;
  const origSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function(method, url) {
    this.__zsxqUrl = url ? String(url) : '';
    return origOpen.apply(this, arguments);
  };
  XMLHttpRequest.prototype.send = function() {
    const u = this.__zsxqUrl || '';
    if (u.includes('/topics')) {
      this.addEventListener('load', function() {
        try {
          let body = '';
          if (this.responseType === '' || this.responseType === 'text') {
            body = this.responseText || '';
          } else if (this.responseType === 'json' && this.response != null) {
            body = JSON.stringify(this.response);
          }
          window.__zsxqHookStats.xhr += 1;
          pushItem(this.responseURL || u, this.status, body);
        } catch (e) {
          window.__zsxqHookStats.errors += 1;
        }
      });
      this.addEventListener('error', function() {
        window.__zsxqHookStats.errors += 1;
        pushItem(this.responseURL || u, -1, '');
      });
    }
    return origSend.apply(this, arguments);
  };

  const origFetch = window.fetch;
  if (typeof origFetch === 'function') {
    window.fetch = function(input, init) {
      const u = typeof input === 'string' ? input : (input && input.url ? input.url : '');
      const p = origFetch.apply(this, arguments);
      if (String(u).includes('/topics')) {
        p.then((res) => {
          try {
            const c = res.clone();
            c.text().then((txt) => {
              window.__zsxqHookStats.fetch += 1;
              pushItem(res.url || u, res.status, txt);
            }).catch(() => { window.__zsxqHookStats.errors += 1; });
          } catch (e) {
            window.__zsxqHookStats.errors += 1;
          }
        }).catch(() => {
          window.__zsxqHookStats.errors += 1;
        });
      }
      return p;
    };
  }
  return 'INSTALLED';
})()"""


def _http_json(path: str, body: bytes | None = None, headers: dict | None = None, timeout: float = 15.0) -> dict | list:
    req = urllib.request.Request(
        f"{CDP_PROXY_BASE}{path}",
        data=body,
        headers=headers or {},
        method=("POST" if body is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _cdp_cmd(tid: str, method: str, params: dict | None = None, timeout: float = 10.0) -> dict:
    return _http_json(
        f"/cdp?target={tid}",
        body=json.dumps({"method": method, "params": params or {}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )


def _eval_js(tid: str, js: str, timeout: float = 15.0):
    ev = _http_json(f"/eval?target={tid}", body=js.encode("utf-8"), timeout=timeout)
    if isinstance(ev, dict) and "value" in ev:
        return ev["value"]
    return ev


def _open_light_tab() -> str | None:
    _ok_g, _rsn_g, _ = guard_check("wx.zsxq.com", planned_reqs=10)
    if not _ok_g:
        return None
    opened = _http_json("/new?" + urllib.parse.urlencode({"url": "about:blank"}), timeout=12.0)
    tid = opened.get("targetId") or opened.get("id") if isinstance(opened, dict) else None
    if not tid:
        return None
    for method, params in [
        ("Network.enable", {}),
        ("Network.setBlockedURLs", {"urls": BLOCK_MEDIA_URLS}),
        ("Page.enable", {}),
        ("Page.addScriptToEvaluateOnNewDocument", {"source": HOOK_INSTALL_JS}),
    ]:
        try:
            _cdp_cmd(tid, method, params, timeout=8.0)
        except Exception:
            pass
    try:
        _http_json(
            "/navigate?" + urllib.parse.urlencode({"target": tid, "url": GROUP_URL}),
            timeout=25.0,
        )
    except Exception:
        _close_tab(tid)
        return None
    time.sleep(4.0)
    try:
        _eval_js(tid, HOOK_INSTALL_JS, timeout=8.0)
    except Exception:
        pass
    return tid


def _close_tab(tid: str | None) -> None:
    if not tid:
        return
    try:
        _http_json(f"/close?target={tid}", timeout=5.0)
    except Exception:
        pass


def _init_completed_months(st: dict) -> list[str]:
    existing = st.get("completed_months")
    if isinstance(existing, list) and existing:
        cleaned = list(dict.fromkeys(str(x) for x in existing if x))
        st["completed_months"] = cleaned
        return cleaned
    today_ym = datetime.now(TZ_CST).strftime("%Y-%m")
    by_month: dict[str, list[str]] = {}
    if DAILY_MD_DIR.exists():
        for p in sorted(DAILY_MD_DIR.glob("20*.md")):
            day = p.stem
            if len(day) == 10 and day[4] == "-" and day[7] == "-":
                by_month.setdefault(day[:7], []).append(day)
    completed: list[str] = []
    for ym in sorted(by_month.keys(), reverse=True):
        days = sorted(by_month[ym])
        y, m = int(ym[:4]), int(ym[5:7])
        last_day = calendar.monthrange(y, m)[1]
        if ym == today_ym:
            completed.append(ym)
        elif days[0] == f"{ym}-01" and days[-1] == f"{ym}-{last_day:02d}":
            completed.append(ym)
    st["completed_months"] = completed
    return completed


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
    _init_completed_months(st)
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
    imgs_raw = talk.get("images") or []
    images: list[dict] = []
    for im in imgs_raw:
        if not isinstance(im, dict):
            continue
        orig = im.get("original") or {}
        large = im.get("large") or {}
        thumb = im.get("thumbnail") or {}
        u = str(orig.get("url") or large.get("url") or thumb.get("url") or "").strip()
        if u:
            images.append({
                "image_id": im.get("image_id"),
                "url": u,
                "w": orig.get("width") or large.get("width"),
                "h": orig.get("height") or large.get("height"),
            })
    parsed_time = ct.replace("T", " ")[:16]
    th = hashlib.sha256(f"{parsed_time}|{text[:160]}".encode("utf-8")).hexdigest()[:16]
    return {
        "topic_hash": th,
        "topic_id": tp.get("topic_id"),
        "parsed_time": parsed_time,
        "create_time": ct,
        "author": author,
        "text": text,
        "file_names": file_names,
        "images": images,
    }


def _drain_queue(tid: str) -> list[dict]:
    js = "JSON.stringify((window.__zsxqQueue || []).splice(0))"
    raw = _eval_js(tid, js, timeout=15.0)
    if not isinstance(raw, str) or not raw.startswith("["):
        return []
    return json.loads(raw)


def _get_timeline_years(tid: str) -> list[str]:
    js = """(() => {
      const years = [];
      for (const yDiv of document.querySelectorAll('.year')) {
        const txt = (yDiv.innerText || yDiv.textContent || '').trim();
        if (/^20\\d{2}$/.test(txt)) years.push(txt);
      }
      return JSON.stringify(years);
    })()"""
    raw = _eval_js(tid, js, timeout=10.0)
    if not isinstance(raw, str) or not raw.startswith("["):
        return []
    return json.loads(raw)


def _get_year_months(tid: str, year: str, click_year_if_empty: bool = True) -> list[dict]:
    js = f"""(() => {{
      for (const yDiv of document.querySelectorAll('.year')) {{
        const txt = (yDiv.innerText || yDiv.textContent || '').trim();
        if (txt === {json.dumps(year)}) {{
          const yLi = yDiv.parentElement;
          const lis = yLi ? Array.from(yLi.querySelectorAll('.months li')) : [];
          return JSON.stringify(lis.map((li) => ({{
            text: (li.innerText || li.textContent || '').trim(),
            visible: li.offsetParent !== null
          }})));
        }}
      }}
      return '[]';
    }})()"""
    raw = _eval_js(tid, js, timeout=10.0)
    months = json.loads(raw) if isinstance(raw, str) and raw.startswith("[") else []
    if (not months or not any(m.get("visible") for m in months)) and click_year_if_empty:
        click_y = f"""(() => {{
          for (const yDiv of document.querySelectorAll('.year')) {{
            if ((yDiv.innerText || yDiv.textContent || '').trim() === {json.dumps(year)}) {{
              yDiv.click();
              return true;
            }}
          }}
          return false;
        }})()"""
        _eval_js(tid, click_y, timeout=10.0)
        time.sleep(0.45)
        raw = _eval_js(tid, js, timeout=10.0)
        months = json.loads(raw) if isinstance(raw, str) and raw.startswith("[") else []
    return months


def _click_timeline_month(tid: str, year: str, month_num: int) -> dict:
    """Click .year then 400ms later click target .months li (sync JS + Python sleep, immune to bg tab timer throttling)."""
    month_label = f"{month_num}月"
    js_year = f"""(() => {{
      for (const yDiv of document.querySelectorAll('.year')) {{
        if ((yDiv.innerText || yDiv.textContent || '').trim() === {json.dumps(year)}) {{
          yDiv.click();
          return 'YEAR_CLICKED';
        }}
      }}
      return 'YEAR_NOT_FOUND';
    }})()"""
    y_res = _eval_js(tid, js_year, timeout=15.0)
    if y_res == "YEAR_NOT_FOUND":
        return {"action": "YEAR_NOT_FOUND", "year": year, "month_label": month_label}
    time.sleep(0.45)
    js_month = f"""(() => {{
      for (const yDiv of document.querySelectorAll('.year')) {{
        if ((yDiv.innerText || yDiv.textContent || '').trim() === {json.dumps(year)}) {{
          const yLi = yDiv.parentElement;
          const lis = yLi ? Array.from(yLi.querySelectorAll('.months li')) : [];
          for (const li of lis) {{
            const t = (li.innerText || li.textContent || '').trim();
            if (t === {json.dumps(month_label)} || t.startsWith({json.dumps(month_label)})) {{
              li.click();
              return 'CLICKED_YEAR_THEN_MONTH';
            }}
          }}
        }}
      }}
      return 'MONTH_NOT_FOUND';
    }})()"""
    res = _eval_js(tid, js_month, timeout=15.0)
    return {"action": res, "year": year, "month_label": month_label}


def _select_next_month(tid: str, target_start_date: str, completed_months: list[str]) -> tuple[str | None, int | None, str | None]:
    years = _get_timeline_years(tid)
    if not years:
        return None, None, None
    target_ym = target_start_date[:7]
    today_ym = datetime.now(TZ_CST).strftime("%Y-%m")
    completed_set = set(completed_months)

    for year in years:
        if f"{year}-12" < target_ym:
            continue
        months = _get_year_months(tid, year, click_year_if_empty=True)
        parsed_ms: list[int] = []
        for m_info in months:
            m_match = re.search(r"(\d{1,2})\s*月", str(m_info.get("text") or ""))
            if m_match:
                parsed_ms.append(int(m_match.group(1)))
        for m_num in sorted(set(parsed_ms), reverse=True):
            ym = f"{year}-{m_num:02d}"
            if ym > today_ym:
                continue
            if ym < target_ym:
                continue
            if ym in completed_set:
                continue
            return year, m_num, ym
    return None, None, None


def _human_scroll_step(tid: str, nudge_bottom: bool = False, fast_mode: bool = False, turbo_mode: bool = False) -> dict:
    """Scroll driven by Python + sync JS (avoids bg tab timer throttling); turbo_mode uses 1 atomic eval."""
    if turbo_mode:
        turbo_js = """(() => {
          const se = document.scrollingElement || document.documentElement || document.body;
          const prevH = se ? se.scrollHeight : document.body.scrollHeight;
          const topics = document.querySelectorAll('.topic-container');
          if (topics.length > 0) {
            topics[topics.length - 1].scrollIntoView({ behavior: 'auto', block: 'end' });
          }
          const h = se ? se.scrollHeight : document.body.scrollHeight;
          window.scrollTo(0, h);
          window.dispatchEvent(new Event('scroll'));
          return JSON.stringify({
            prevH: prevH,
            newH: se ? se.scrollHeight : document.body.scrollHeight,
            scrollY: Math.round(window.scrollY || 0),
            topicDomCount: topics.length
          });
        })()"""
        raw_t = _eval_js(tid, turbo_js, timeout=20.0)
        t_obj = json.loads(raw_t) if isinstance(raw_t, str) and raw_t.startswith("{") else {"prevH": 0, "newH": 0, "scrollY": 0, "topicDomCount": 0}
        return {
            "prevH": int(t_obj.get("prevH") or 0),
            "newH": int(t_obj.get("newH") or 0),
            "scrollY": int(t_obj.get("scrollY") or 0),
            "topicDomCount": int(t_obj.get("topicDomCount") or 0),
        }

    metrics_js = """(() => {
      const se = document.scrollingElement || document.documentElement || document.body;
      return JSON.stringify({
        prevH: se ? se.scrollHeight : document.body.scrollHeight,
        startY: Math.round(window.scrollY || 0),
        innerH: window.innerHeight || 800
      });
    })()"""
    raw_m = _eval_js(tid, metrics_js, timeout=20.0)
    m = json.loads(raw_m) if isinstance(raw_m, str) and raw_m.startswith("{") else {"prevH": 0, "startY": 0, "innerH": 800}
    prev_h = int(m.get("prevH") or 0)
    start_y = int(m.get("startY") or 0)
    inner_h = int(m.get("innerH") or 800)
    target_y = max(start_y, prev_h - inner_h + 120)
    dist = max(400, target_y - start_y)

    back_prob = 0.08 if fast_mode else 0.25
    if (not nudge_bottom) and start_y > 200 and random.random() < back_prob:
        _eval_js(tid, "window.scrollBy(0, -120); window.dispatchEvent(new Event('scroll')); true;", timeout=20.0)
        time.sleep(random.uniform(0.08, 0.16) if fast_mode else random.uniform(0.25, 0.42))

    steps_n = 2 if (nudge_bottom or fast_mode) else random.randint(3, 5)
    weights = [random.uniform(0.7, 1.3) for _ in range(steps_n)]
    total_w = sum(weights)
    cur_y = start_y
    for w in weights:
        cur_y = min(prev_h, cur_y + int(round(dist * (w / total_w))))
        _eval_js(tid, f"window.scrollTo(0, {cur_y}); window.dispatchEvent(new Event('scroll')); true;", timeout=20.0)
        time.sleep(random.uniform(0.08, 0.16) if fast_mode else random.uniform(0.24, 0.48))

    final_js = """(() => {
      const se = document.scrollingElement || document.documentElement || document.body;
      const topics = document.querySelectorAll('.topic-container');
      if (topics.length > 0) {
        topics[topics.length - 1].scrollIntoView({ behavior: 'auto', block: 'end' });
        window.dispatchEvent(new Event('scroll'));
      }
      const h = se ? se.scrollHeight : document.body.scrollHeight;
      window.scrollTo(0, h);
      window.dispatchEvent(new Event('scroll'));
      return JSON.stringify({
        newH: se ? se.scrollHeight : document.body.scrollHeight,
        scrollY: Math.round(window.scrollY || 0),
        topicDomCount: topics.length
      });
    })()"""
    raw_f = _eval_js(tid, final_js, timeout=20.0)
    f = json.loads(raw_f) if isinstance(raw_f, str) and raw_f.startswith("{") else {"newH": prev_h, "scrollY": cur_y, "topicDomCount": 0}
    return {"prevH": prev_h, "newH": int(f.get("newH") or 0), "scrollY": int(f.get("scrollY") or 0), "topicDomCount": int(f.get("topicDomCount") or 0)}


def _url_matches_month(url: str, target_ym: str | None) -> bool:
    if not target_ym:
        return True
    decoded = urllib.parse.unquote(url)
    return f"begin_time={target_ym}-01" in decoded


def _inspect_queue_items(
    items: list[dict],
    seen_urls: set[str],
    max_total_1059: int,
    streak_1059: int,
    total_1059: int,
    target_ym: str | None = None,
) -> dict:
    """Inspect passive XHR/fetch items for fuses, 1059, or valid topic batches for target_ym."""
    topics_out: list[dict] = []
    pages_added = 0
    matched_month_responses = 0
    empty_topics_seen = False
    stop_reason: str | None = None
    backoff_sleep: float | None = None

    for it in items:
        url = str(it.get("url") or "")
        status = int(it.get("status") or 0)
        body = str(it.get("body") or "")

        if status != 200:
            stop_reason = f"FUSE_HTTP_{status}"
            break

        try:
            payload = json.loads(body) if body else {}
        except Exception:
            stop_reason = "FUSE_BAD_JSON_BODY"
            break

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
                lo, hi = BACKOFF_TIERS_1059[min(total_1059 - 1, len(BACKOFF_TIERS_1059) - 1)]
                backoff_sleep = random.uniform(lo, hi)
                continue
            stop_reason = f"FUSE_API_CODE_{code}"
            break

        streak_1059 = 0
        if f"/groups/{GROUP_ID}/topics" not in url or "/sticky" in url:
            continue
        if not _url_matches_month(url, target_ym):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        matched_month_responses += 1

        topics = (payload.get("resp_data") or {}).get("topics") or []
        if not topics:
            empty_topics_seen = True
            continue

        pages_added += 1
        topics_out.extend(topics)

    return {
        "topics": topics_out,
        "pages_added": pages_added,
        "matched_month_responses": matched_month_responses,
        "empty_topics_seen": empty_topics_seen,
        "stop_reason": stop_reason,
        "backoff_sleep": backoff_sleep,
        "streak_1059": streak_1059,
        "total_1059": total_1059,
    }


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
            "completed_months": st.get("completed_months"),
        }
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()
        return res

    old_tid = st.get("reader_target_id")
    if old_tid:
        _close_tab(old_tid)
        st["reader_target_id"] = None
        _save_state(st)
        print(f"[CLEANUP] Closed leftover tab {old_tid}", flush=True)

    st["done"] = False
    pages_done = 0
    pages_flushed = 0
    topics_total = 0
    stop_reason = "PAGE_BUDGET_REACHED"
    buffer: list[dict] = []
    days_touched: set[str] = set()
    next_rest_at = random.randint(120, 160) if min_sleep <= 0.4 else (random.randint(45, 65) if min_sleep <= 1.5 else random.randint(15, 25))
    streak_1059 = 0
    total_1059 = 0
    tid: str | None = None
    media_dir = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cold_data/zsxq_media")
    img_manifest_path = media_dir / "image_manifest.jsonl"
    seen_img_hashes: set[str] = set()
    if img_manifest_path.exists():
        try:
            for _ln in img_manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if _ln.strip():
                    _obj = json.loads(_ln)
                    if _obj.get("topic_hash"):
                        seen_img_hashes.add(str(_obj["topic_hash"]))
        except Exception:
            pass

    def _flush_buffer(force: bool = False) -> None:
        nonlocal pages_flushed, topics_total
        if not buffer:
            return
        if not force and pages_done - pages_flushed < flush_every:
            return
        run_ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST")
        n_buf = len(buffer)
        md_sum = upsert_posts_to_daily_md(buffer, run_ts=run_ts)
        # Persist image URLs into cold_data manifest (ZERO extra web requests, for offline local OCR)
        img_rows = []
        for rec in buffer:
            imgs = rec.get("images") or []
            th = str(rec.get("topic_hash") or "")
            if imgs and th and th not in seen_img_hashes:
                seen_img_hashes.add(th)
                img_rows.append(json.dumps({
                    "topic_hash": th,
                    "topic_id": rec.get("topic_id"),
                    "date": str(rec.get("parsed_time") or "")[:10],
                    "parsed_time": rec.get("parsed_time"),
                    "author": rec.get("author"),
                    "text_len": len(str(rec.get("text") or "")),
                    "text_head": str(rec.get("text") or "")[:120],
                    "images": imgs,
                }, ensure_ascii=False))
        if img_rows:
            media_dir.mkdir(parents=True, exist_ok=True)
            with open(img_manifest_path, "a", encoding="utf-8") as mf:
                mf.write("\n".join(img_rows) + "\n")
        days_touched.update(md_sum.keys())
        topics_total += n_buf
        delta_p = max(0, pages_done - pages_flushed)
        pages_flushed = pages_done
        buffer.clear()
        st["last_run_epoch"] = int(time.time())
        st["last_run_cst"] = run_ts
        st["total_pages_fetched"] = int(st.get("total_pages_fetched") or 0) + delta_p
        st["total_topics_fetched"] = int(st.get("total_topics_fetched") or 0) + n_buf
        st["last_status"] = f"RUNNING_{st.get('oldest_fetched_time')}"
        _save_state(st)
        el = (time.monotonic() - t_start) / 60.0
        print(
            f"[FLUSH] pages={pages_done} topics={topics_total} oldest={st.get('oldest_fetched_time')} "
            f"days_touched={len(days_touched)} elapsed={el:.1f}m",
            flush=True,
        )

    print(
        f"[START] native UI backfill target={target_start_date} max_p={max_pages} "
        f"sleep={min_sleep}~{max_sleep}s completed_months={st.get('completed_months')}",
        flush=True,
    )

    try:
        while pages_done < max_pages:
            tid = _open_light_tab()
            if not tid:
                stop_reason = "FUSE_CDP_OPEN_FAIL"
                break
            st["reader_target_id"] = tid
            seen_urls: set[str] = set()

            # Check initial homepage queue for HTTP/1059 fuse before selecting month
            init_items = _drain_queue(tid)
            if init_items:
                init_res = _inspect_queue_items(init_items, seen_urls, max_total_1059, streak_1059, total_1059, target_ym="__INIT__")
                streak_1059 = init_res["streak_1059"]
                total_1059 = init_res["total_1059"]
                if init_res["stop_reason"]:
                    stop_reason = init_res["stop_reason"]
                    break
                if init_res["backoff_sleep"]:
                    bk = init_res["backoff_sleep"]
                    print(f"[BACKOFF_1059_INIT] total={total_1059}/{max_total_1059} sleeping {bk:.1f}s", flush=True)
                    time.sleep(bk)

            year, m_num, ym = _select_next_month(tid, target_start_date, st["completed_months"])
            if not ym or not year or m_num is None:
                stop_reason = "TARGET_START_DATE_REACHED"
                st["done"] = True
                break

            _drain_queue(tid)
            seen_urls.clear()
            click_info = _click_timeline_month(tid, year, m_num)
            print(f"[MONTH_START] ym={ym} click={click_info.get('action')} pages_done={pages_done}", flush=True)
            if click_info.get("action") in ("YEAR_NOT_FOUND", "MONTH_NOT_FOUND"):
                stop_reason = f"FUSE_TIMELINE_{click_info.get('action')}"
                break

            # Wait up to 8s for target month's native XHR (begin_time=YYYY-MM-01)
            month_init_items: list[dict] = []
            got_target_xhr = False
            for _ in range(16):
                time.sleep(0.5)
                batch = _drain_queue(tid)
                if batch:
                    month_init_items.extend(batch)
                    if any(_url_matches_month(str(it.get("url") or ""), ym) for it in batch):
                        got_target_xhr = True
                        break

            if not month_init_items or not got_target_xhr:
                if month_init_items:
                    check_res = _inspect_queue_items(month_init_items, seen_urls, max_total_1059, streak_1059, total_1059, target_ym=ym)
                    streak_1059 = check_res["streak_1059"]
                    total_1059 = check_res["total_1059"]
                    if check_res["stop_reason"]:
                        stop_reason = check_res["stop_reason"]
                        break
                print(f"[MONTH_EMPTY_NO_TARGET_XHR] ym={ym} marking completed", flush=True)
                if ym not in st["completed_months"]:
                    st["completed_months"].append(ym)
                _save_state(st)
                _close_tab(tid)
                tid = None
                st["reader_target_id"] = None
                time.sleep(random.uniform(15.0, 25.0))
                continue

            month_done = False
            hit_target = False
            pending_items = month_init_items
            no_new_attempts = 0
            last_scroll_h = 0

            while pages_done < max_pages:
                if pending_items:
                    res = _inspect_queue_items(
                        pending_items,
                        seen_urls,
                        max_total_1059,
                        streak_1059,
                        total_1059,
                        target_ym=ym,
                    )
                    streak_1059 = res["streak_1059"]
                    total_1059 = res["total_1059"]
                    pending_items = []

                    if res["stop_reason"]:
                        stop_reason = res["stop_reason"]
                        break
                    if res["backoff_sleep"]:
                        bk = res["backoff_sleep"]
                        print(
                            f"[BACKOFF_1059] streak={streak_1059}/2 total={total_1059}/{max_total_1059} "
                            f"sleeping {bk:.1f}s at ym={ym} pages={pages_done}",
                            flush=True,
                        )
                        time.sleep(bk)

                    if res["topics"]:
                        no_new_attempts = 0
                        batch_cts: list[str] = []
                        for tp in res["topics"]:
                            rec = _parse_topic(tp)
                            if rec:
                                buffer.append(rec)
                                batch_cts.append(rec["create_time"])
                        pages_done += res["pages_added"]
                        if batch_cts:
                            oldest = min(batch_cts)
                            st["cursor_end_time"] = oldest
                            st["oldest_fetched_time"] = oldest.replace("T", " ")[:16]
                            if oldest[:10] < target_start_date:
                                hit_target = True
                        _flush_buffer(force=(hit_target or pages_done >= max_pages))
                        print(
                            f"[PAGE] ym={ym} pages={pages_done}/{max_pages} +{res['pages_added']}p "
                            f"topics={len(res['topics'])} oldest={st.get('oldest_fetched_time')} total_1059={total_1059}",
                            flush=True,
                        )

                    if res["empty_topics_seen"]:
                        month_done = True
                        print(f"[MONTH_END_EMPTY_TOPICS] ym={ym} completed at pages={pages_done}", flush=True)
                        break

                    if hit_target:
                        stop_reason = "TARGET_START_DATE_REACHED"
                        st["done"] = True
                        break

                    if pages_done >= max_pages:
                        stop_reason = "PAGE_BUDGET_REACHED"
                        break

                # Adaptive pacing before next scroll
                turbo_mode = False  # P0 crawler policy: disable turbo scroll
                fast_mode = (min_sleep <= 1.5)
                if no_new_attempts == 0:
                    if pages_done >= next_rest_at:
                        if turbo_mode:
                            rs = random.uniform(4.0, 6.0)
                            next_rest_at = pages_done + random.randint(120, 160)
                        elif fast_mode:
                            rs = random.uniform(8.0, 14.0)
                            next_rest_at = pages_done + random.randint(45, 65)
                        else:
                            rs = random.uniform(25.0, 48.0)
                            next_rest_at = pages_done + random.randint(15, 25)
                        print(f"[REST] pages={pages_done} resting {rs:.1f}s", flush=True)
                        time.sleep(rs)
                    else:
                        time.sleep(random.uniform(min_sleep, max_sleep))
                else:
                    time.sleep(random.uniform(0.8, 1.4) if turbo_mode else (random.uniform(1.5, 2.5) if fast_mode else random.uniform(3.0, 5.0)))

                scroll_info = _human_scroll_step(tid, nudge_bottom=(no_new_attempts > 0), fast_mode=fast_mode, turbo_mode=turbo_mode)
                # Poll queue rapidly instead of fixed blind wait
                pending_items = []
                t_poll = time.monotonic()
                poll_step = 0.12 if turbo_mode else 0.25
                while (time.monotonic() - t_poll) < 2.4:
                    time.sleep(poll_step)
                    pending_items = _drain_queue(tid)
                    if pending_items:
                        break
                new_h = int(scroll_info.get("newH") or 0)

                has_target_xhr = any(_url_matches_month(str(it.get("url") or ""), ym) for it in pending_items)
                if has_target_xhr or new_h > last_scroll_h:
                    if new_h > last_scroll_h:
                        last_scroll_h = new_h
                    if has_target_xhr:
                        no_new_attempts = 0
                    else:
                        no_new_attempts += 1
                elif pending_items:
                    # Still process non-target items for fuse checks, but count as no_new_attempts for scroll
                    no_new_attempts += 1
                else:
                    no_new_attempts += 1

                if (not pending_items) and no_new_attempts >= 8:
                    month_done = True
                    print(
                        f"[MONTH_END_SCROLL_BOTTOM] ym={ym} attempts={no_new_attempts} "
                        f"scrollH={new_h} completed at pages={pages_done}",
                        flush=True,
                    )
                    break

            if stop_reason.startswith("FUSE_") or stop_reason == "TARGET_START_DATE_REACHED":
                break

            if month_done:
                if ym not in st["completed_months"]:
                    st["completed_months"].append(ym)
                _flush_buffer(force=True)
                _save_state(st)
                _close_tab(tid)
                tid = None
                st["reader_target_id"] = None
                if pages_done < max_pages:
                    rest_m = random.uniform(15.0, 25.0)
                    print(f"[MONTH_TRANSITION] Closed tab after {ym}, resting {rest_m:.1f}s before next month", flush=True)
                    time.sleep(rest_m)
                else:
                    stop_reason = "PAGE_BUDGET_REACHED"
                    break
            elif pages_done >= max_pages:
                stop_reason = "PAGE_BUDGET_REACHED"
                break
    except Exception as exc:
        stop_reason = f"FUSE_CDP_{type(exc).__name__}"
        print(f"[ERROR] {stop_reason}: {exc}", flush=True)
    finally:
        _flush_buffer(force=True)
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
        "total_1059": total_1059,
        "completed_months": st.get("completed_months"),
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
