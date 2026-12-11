#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Polite headless history fetcher for Hangcheng Xiaoqige + remaining 23 roster KOLs (2w + 900ms, fail-open)."""
from __future__ import annotations

import argparse, fcntl, json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from headless_profile_lib import CHROME_UA, PROFILE_DIR, PW_STABILITY_ARGS, profile_ready
from crawler_guard_lib import atomic_write_json, browser_profile_lock, record_requests, trip_circuit

SIM = Path(__file__).resolve().parent.parent
ROSTER_FP = SIM / "data/tgb_kol_roster.json"
LIVE_CACHE = SIM / "data/tgb_kol_live_fulltext_cache.json"
OUT_JSON = SIM / "data/tgb_kol_rest24_history_fulltext.json"
CORE6_UIDS = {"7826561", "15597659", "7105646", "11520081", "13126346", "1752875"}

JS_LIST_PAGES = """async ([items, minDate, maxPages]) => {
  const out = []; const sleep = ms => new Promise(r => setTimeout(r, ms));
  for (const [uid, kol, tier] of items) {
    for (let pg = 1; pg <= maxPages; pg++) {
      try {
        const resp = await fetch('https://www.tgb.cn/user/blog/moreTopic?userID=' + uid + '&pageNo=' + pg, {credentials:'include'});
        if (resp.status === 401 || resp.status === 403 || resp.status === 429 || (resp.url && (resp.url.includes('generalUserCertPage') || resp.url.includes('userAccessBlockError')))) { out.push({__CAPTCHA__: resp.url || ('HTTP_' + resp.status)}); return out; }
        const h = await resp.text();
        const doc = new DOMParser().parseFromString(h, 'text/html');
        let got = 0; let oldest = '9999-99-99';
        for (const a of doc.querySelectorAll('a[href*="/a/"]')) {
          const m = (a.getAttribute('href')||'').match(/\\/a\\/([A-Za-z0-9]+)/);
          const tr = a.closest('tr');
          if (!m || !tr) continue;
          const tds = Array.from(tr.querySelectorAll('td')).map(t=>t.innerText.trim());
          const d = tds.slice().reverse().find(x=>/^202[0-9]-[0-9]{2}-[0-9]{2}/.test(x)) || '';
          if (d) { oldest = d.slice(0,10) < oldest ? d.slice(0,10) : oldest; if (d.slice(0,10) >= minDate) { out.push({uid, kol, tier, pid: m[1], title: a.innerText.trim(), pub_date: d.slice(0,10)}); got++; } }
        }
        if (got === 0 || oldest < minDate) break;
      } catch (e) { break; }
      await sleep(1800);
    }
  }
  return out;
}"""

JS_FETCH_CHUNK = """async (pids) => {
  const res = {}; let idx = 0; let blocked = false;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  async function w() {
    while (idx < pids.length && !blocked) {
      const pid = pids[idx++];
      try {
        const resp = await fetch('https://www.tgb.cn/a/' + pid, {credentials:'include'});
        const h = await resp.text();
        const doc = new DOMParser().parseFromString(h, 'text/html');
        const el = doc.querySelector('#first') || doc.querySelector('.p_coten');
        if (resp.status === 401 || resp.status === 403 || resp.status === 429 || (resp.url && (resp.url.includes('generalUserCertPage') || resp.url.includes('userAccessBlockError'))) || (!el && (h.includes('AliyunCaptcha') || h.includes('userAccessBlockError')))) {
          blocked = true; res.__CAPTCHA__ = resp.url || 'AliyunCaptcha'; break;
        }
        const m = h.match(/202[0-9]-[0-9]{2}-[0-9]{2}\\s+[0-9]{2}:[0-9]{2}/);
        const imgs = []; const seen = new Set();
        if (el) {
          for (const im of el.querySelectorAll('img')) {
            const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('data-src') || im.getAttribute('src') || '').trim();
            if (goodImg(u) && !seen.has(u)) { seen.add(u); imgs.push(u); }
          }
        }
        res[pid] = {pub_dt: m ? m[0] : '', btxt: el ? el.innerText.replace(/\\s+/g,' ').trim() : '', image_urls: imgs};
      } catch (e) {}
      await sleep(2400);
    }
  }
  await w();
  return res;
}"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-06-01")
    ap.add_argument("--max-pages", type=int, default=2)
    ap.add_argument("--max-bodies", type=int, default=25)
    args = ap.parse_args()
    from crawler_guard_lib import guard_check
    ok_g, rsn_g, _ = guard_check("www.tgb.cn", planned_reqs=30)
    if not ok_g:
        print(f"GUARD_SKIP:{rsn_g}", flush=True); return 4
    if not profile_ready():
        print("HEADLESS_PROFILE_NOT_READY", flush=True); return 2
    roster = json.loads(ROSTER_FP.read_text(encoding="utf-8"))
    # Prioritize 杭城小七哥 (15145153), then anti5, then watch
    targets = [r for r in roster if str(r["uid"]) not in CORE6_UIDS]
    targets.sort(key=lambda r: (0 if str(r["uid"]) == "15145153" else (1 if r["tier"] == "anti5" else 2), r["kol"]))
    cached = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    live_c = json.loads(LIVE_CACHE.read_text(encoding="utf-8")) if LIVE_CACHE.exists() else {}
    with browser_profile_lock(PROFILE_DIR) as _pdir:
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(user_data_dir=str(PROFILE_DIR), headless=True, channel="chromium", user_agent=CHROME_UA, args=PW_STABILITY_ARGS)
            try:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto("https://www.tgb.cn/blog/7826561", wait_until="domcontentloaded", timeout=25000)
                raw = page.evaluate(JS_LIST_PAGES, [[[str(r["uid"]), r["kol"], r["tier"]] for r in targets], args.since, args.max_pages])
                if any("__CAPTCHA__" in x for x in raw):
                    print("CAPTCHA_ON_LIST", flush=True); return 3
                uniq = {x["pid"]: x for x in raw}
                for pid, x in uniq.items():
                    if pid not in cached and pid in live_c and len(live_c[pid].get("btxt", "")) > 260:
                        cached[pid] = {**x, "pub_dt": live_c[pid].get("pub_dt", f"{x['pub_date']} 18:00"), "btxt": live_c[pid]["btxt"]}
                todo = sorted([x for pid, x in uniq.items() if pid not in cached or len(cached[pid].get("btxt", "")) <= 260], key=lambda x: (0 if x["uid"] == "15145153" else 1, -int(x["pub_date"].replace("-", ""))))[:args.max_bodies]
                print(f"[REST24] targets={len(targets)} listed={len(uniq)} todo={len(todo)} already={len(cached)}", flush=True)
                for i in range(0, len(todo), 20):
                    ch = todo[i:i + 20]
                    got = page.evaluate(JS_FETCH_CHUNK, [x["pid"] for x in ch])
                    if "__CAPTCHA__" in got:
                        atomic_write_json(OUT_JSON, cached, indent=None)
                        print(f"CAPTCHA_ABORT at {i}/{len(todo)} saved={len(cached)}", flush=True); return 3
                    for x in ch:
                        g = got.get(x["pid"], {})
                        if g.get("btxt"):
                            cached[x["pid"]] = {**x, "pub_dt": g.get("pub_dt") or f"{x['pub_date']} 18:00", "btxt": g["btxt"], "image_urls": g.get("image_urls") or []}
                    atomic_write_json(OUT_JSON, cached, indent=None)
                    print(f"  saved {min(i+20, len(todo))}/{len(todo)} total_cached={len(cached)}", flush=True)
            finally:
                ctx.close()
    print(f"[REST24 DONE] total_cached={len(cached)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
