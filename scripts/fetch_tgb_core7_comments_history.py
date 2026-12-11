#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Polite FREE historical author-comment crawler (moreReplyMod + /a/{pid}/{rid}) for Core7 KOLs."""
from __future__ import annotations

import argparse, fcntl, json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from headless_profile_lib import CHROME_UA, PROFILE_DIR, PW_STABILITY_ARGS, profile_ready
from crawler_guard_lib import atomic_write_json, browser_profile_lock, record_requests, trip_circuit
from tgb_headless_helper import JS_FETCH_REPLY_DETAILS

SIM = Path(__file__).resolve().parent.parent
OUT_JSON = SIM / "data/tgb_kol_core7_comments_history.json"
CORE7 = {"7826561": "玫瑰抓龙头", "15597659": "翔宇研股", "7105646": "朱雀路作手", "11520081": "风一样的胖刺猬", "13126346": "作手阿意", "1752875": "偶特慢慢", "15145153": "杭城小七哥"}

JS_LIST_REPLIES_PAGES = """async ([uids, minDate, maxPages]) => {
  const out = []; const sleep = ms => new Promise(r => setTimeout(r, ms));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  for (const uid of uids) {
    for (let pg = 1; pg <= maxPages; pg++) {
      try {
        const resp = await fetch('https://www.tgb.cn/user/blog/moreReplyMod?userID=' + uid + '&pageNo=' + pg, {credentials:'include'});
        if (resp.status === 401 || resp.status === 403 || resp.status === 429 || (resp.url && (resp.url.includes('generalUserCertPage') || resp.url.includes('userAccessBlockError')))) { out.push({__CAPTCHA__: resp.url || ('HTTP_' + resp.status)}); return out; }
        const h = await resp.text();
        if (h.includes('AliyunCaptcha') || h.includes('userAccessBlockError')) { out.push({__CAPTCHA__: 'BLOCKED'}); return out; }
        const doc = new DOMParser().parseFromString(h, 'text/html');
        const boxes = doc.querySelectorAll('.blogReply-left');
        if (!boxes.length) break;
        let oldest = '9999-99-99';
        for (const box of boxes) {
          const dt = (box.querySelector('.blogReply-date')?.innerText || '').trim();
          if (dt) oldest = dt.slice(0,10) < oldest ? dt.slice(0,10) : oldest;
          if (!dt || dt.slice(0,10) < minDate) continue;
          const fa = box.querySelector('.blogReply-from a[href*="/a/"]');
          const sa = box.querySelector('.blogReply-subinfo');
          const pm = (fa?.getAttribute('href') || '').match(/\\/a\\/([A-Za-z0-9]+)/);
          const rm = (sa?.getAttribute('href') || '').match(/\\/a\\/[A-Za-z0-9]+\\/([0-9]+)/);
          if (!pm || !rm) continue;
          const txt = (sa?.innerText || '').replace(/\\s+/g, ' ').trim();
          const imgs = Array.from(box.querySelectorAll('.blogReply-top img')).map(i => (i.getAttribute('original')||i.getAttribute('data-original')||i.getAttribute('src')||'').trim()).filter(goodImg);
          const needFull = txt.includes('(100)') || txt.length >= 75 || txt.includes('[图片]') || imgs.length > 0;
          out.push({uid, pid: pm[1], rid: rm[1], pub_dt: dt, text: txt, image_urls: imgs, need_full: needFull});
        }
        if (oldest < minDate) break;
      } catch (e) { break; }
      await sleep(1800);
    }
  }
  return out;
}"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-09-01")
    ap.add_argument("--max-pages", type=int, default=25)
    ap.add_argument("--max-details", type=int, default=25)
    args = ap.parse_args()
    from crawler_guard_lib import guard_check
    ok_g, rsn_g, _ = guard_check("www.tgb.cn", planned_reqs=30)
    if not ok_g:
        print(f"GUARD_SKIP:{rsn_g}", flush=True); return 4
    if not profile_ready():
        print("HEADLESS_PROFILE_NOT_READY", flush=True); return 2
    saved: dict[str, dict[str, dict]] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    with browser_profile_lock(PROFILE_DIR) as _pdir:
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(user_data_dir=str(PROFILE_DIR), headless=True, channel="chromium", user_agent=CHROME_UA, args=PW_STABILITY_ARGS)
            try:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto("https://www.tgb.cn/blog/7826561", wait_until="domcontentloaded", timeout=25000)
                raw = page.evaluate(JS_LIST_REPLIES_PAGES, [list(CORE7.keys()), args.since, args.max_pages])
                if any("__CAPTCHA__" in x for x in raw):
                    print("CAPTCHA_ON_REPLY_LIST", flush=True); return 3
                need_pairs = []
                for x in raw:
                    pid, rid = x["pid"], x["rid"]
                    pm = saved.setdefault(pid, {})
                    old = pm.get(rid)
                    if not old:
                        pm[rid] = {"uid": x["uid"], "kol": CORE7[x["uid"]], "rid": rid, "pub_dt": x["pub_dt"], "text": x["text"], "image_urls": x["image_urls"], "ocr_text": "", "expanded": not x["need_full"]}
                    if x["need_full"] and not pm[rid].get("expanded"):
                        need_pairs.append([pid, rid])
                atomic_write_json(OUT_JSON, saved, indent=None)
                todo = need_pairs[:args.max_details]
                print(f"[CORE7_CMTS] raw={len(raw)} posts={len(saved)} need_expand={len(need_pairs)} todo={len(todo)}", flush=True)
                for i in range(0, len(todo), 20):
                    ch = todo[i:i + 20]
                    got = page.evaluate(JS_FETCH_REPLY_DETAILS, ch)
                    if "__CAPTCHA__" in got:
                        atomic_write_json(OUT_JSON, saved, indent=None)
                        print(f"CAPTCHA_ABORT at {i}/{len(todo)}", flush=True); return 3
                    for pid, rid in ch:
                        d = got.get(rid, {})
                        if d.get("text"): saved[pid][rid]["text"] = d["text"]
                        if d.get("image_urls"): saved[pid][rid]["image_urls"] = list(dict.fromkeys((saved[pid][rid].get("image_urls") or []) + d["image_urls"]))
                        saved[pid][rid]["expanded"] = True
                    atomic_write_json(OUT_JSON, saved, indent=None)
                    print(f"  expanded {min(i+20, len(todo))}/{len(todo)}", flush=True)
            finally:
                ctx.close()
    tot = sum(len(v) for v in saved.values())
    print(f"[CORE7_CMTS DONE] posts={len(saved)} comments={tot}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
