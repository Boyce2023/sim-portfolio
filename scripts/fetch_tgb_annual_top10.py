#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Polite P0-compliant fetcher for Taoguba 26年官方年赛 (spmatchSeq=881) Top 10 free historical trade logs."""
from __future__ import annotations

import json, random, sys, time, urllib.parse, urllib.request
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from crawler_guard_lib import atomic_write_json, classify_tgb_block, guard_check, record_requests, record_success, trip_circuit

OUT_JSON = SCRIPTS_DIR.parent / "data/tgb_annual_match_2026_top10_trades.json"
MATCH_SEQ = 881

# Official 26年官方年赛 Top 10 by total return (plus #21 干到A9 千万组第1作对照)
TOP10 = [
    {"rank": 1, "uid": "2453001", "name": "ra1en", "ytd_pct": 766.56, "asset_wan": 33.03},
    {"rank": 2, "uid": "784245", "name": "跑夫", "ytd_pct": 730.79, "asset_wan": 452.36},
    {"rank": 3, "uid": "6372345", "name": "来无影", "ytd_pct": 467.19, "asset_wan": 113.40},
    {"rank": 4, "uid": "5409479", "name": "鑫仔两万五起家", "ytd_pct": 410.12, "asset_wan": 94.74},
    {"rank": 5, "uid": "11068908", "name": "不吃土豆0", "ytd_pct": 392.70, "asset_wan": 9.80},
    {"rank": 6, "uid": "4936192", "name": "粗布麻衣", "ytd_pct": 350.65, "asset_wan": 113.74},
    {"rank": 7, "uid": "5290575", "name": "韧性", "ytd_pct": 337.53, "asset_wan": 120.20},
    {"rank": 8, "uid": "6596833", "name": "我是会发光的男人", "ytd_pct": 334.96, "asset_wan": 254.80},
    {"rank": 9, "uid": "7981177", "name": "无铭猫咪", "ytd_pct": 312.55, "asset_wan": 83.00},
    {"rank": 10, "uid": "5946749", "name": "梦想在上chao", "ytd_pct": 285.61, "asset_wan": 257.60},
]


def cdp(path: str, body: str | None = None, timeout: int = 18) -> str:
    req = urllib.request.Request(f"http://127.0.0.1:3456{path}", data=(body.encode("utf-8") if isinstance(body, str) else body))
    if body is not None:
        req.add_header("Content-Type", "text/plain; charset=utf-8")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore")


def main() -> int:
    ok_g, rsn_g, budget = guard_check("www.tgb.cn", planned_reqs=45)
    if not ok_g:
        print(f"GUARD_SKIP:{rsn_g}", flush=True)
        return 4
    max_reqs = min(budget, 46)
    saved = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {"match_seq": MATCH_SEQ, "users": {}}
    tid = json.loads(cdp("/new?url=" + urllib.parse.quote("https://www.tgb.cn/spmatch/matchAll?tid=2nPcAoCrpCL", safe=""), timeout=15))["targetId"]
    reqs_used, halted = 1, False
    try:
        time.sleep(3.5)
        for u in TOP10:
            if halted or reqs_used >= max_reqs:
                break
            uid = u["uid"]
            rec = saved["users"].setdefault(uid, {**u, "pages_fetched": [], "records": []})
            seen_keys = {(str(x.get("dateNum") or x.get("date") or ""), str(x.get("fullCode") or x.get("stockName") or ""), str(x.get("action") or x.get("type") or "")) for x in rec.get("records") or []}
            # Polite cap: up to 4 pages/user in Wave 1 (keeps total <=41 reqs, well under 55/run & 90/day)
            max_pg = 4
            for pg in range(1, max_pg + 1):
                if pg in rec["pages_fetched"]:
                    continue
                if reqs_used >= max_reqs:
                    break
                time.sleep(random.uniform(2.2, 3.4))
                api_u = f"https://www.tgb.cn/spmatch/gains/listChiCangMatch?spmatchSeq={MATCH_SEQ}&lookeuserID={uid}&type=ALL&date=&pageNo={pg}"
                js = f"""(async () => {{
                  const r = await fetch({json.dumps(api_u)}, {{credentials:'include', headers:{{'X-Requested-With':'XMLHttpRequest'}}}});
                  const t = await r.text();
                  return JSON.stringify({{status: r.status, url: r.url, text: t}});
                }})()"""
                res = json.loads(json.loads(cdp(f"/eval?target={tid}", js, timeout=20))["value"])
                reqs_used += 1
                ec, det = classify_tgb_block(res.get("url", ""), res.get("text", "")[:2500], False)
                if res.get("status") in (401, 403, 429) or ec:
                    trip_circuit("www.tgb.cn", ec or "RATE_LIMIT_BLOCK", det or f"HTTP_{res.get('status')}")
                    print(f"HALT_BLOCK uid={uid} pg={pg} cls={ec or res.get('status')}", flush=True)
                    halted = True
                    break
                try:
                    js_data = json.loads(res["text"])
                except Exception:
                    print(f"NON_JSON uid={uid} pg={pg} head={res['text'][:160]}", flush=True)
                    break
                dto = js_data.get("dto") or {}
                lst = dto.get("list") if isinstance(dto, dict) else (dto if isinstance(dto, list) else [])
                if not lst:
                    rec["pages_fetched"].append(pg)
                    break
                rec["raw_sample_keys"] = sorted(lst[0].keys()) if isinstance(lst[0], dict) else []
                for it in lst:
                    k = (str(it.get("dateNum") or it.get("date") or ""), str(it.get("fullCode") or it.get("stockName") or ""), str(it.get("action") or it.get("type") or ""))
                    if k not in seen_keys:
                        seen_keys.add(k)
                        rec["records"].append(it)
                rec["pages_fetched"].append(pg)
                total_pg = int(dto.get("pageNum") or dto.get("totalPage") or 99) if isinstance(dto, dict) else 99
                if pg >= total_pg:
                    break
            atomic_write_json(OUT_JSON, saved, indent=None)
            print(f"[TOP10] #{u['rank']} {u['name']}({uid}) pages={rec['pages_fetched']} recs={len(rec['records'])} reqs={reqs_used}/{max_reqs}", flush=True)
        return 3 if halted else 0
    finally:
        try:
            cdp(f"/close?target={tid}", timeout=5)
        except Exception:
            pass
        record_requests("www.tgb.cn", reqs_used)
        if not halted:
            record_success("www.tgb.cn")


if __name__ == "__main__":
    raise SystemExit(main())
