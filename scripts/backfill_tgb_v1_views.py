#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Batch historical backfill of Taoguba V1 structured views (Core4, newest-first, resumable)."""
from __future__ import annotations

import argparse, datetime as dt, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tgb_alias_llm_resolver as rsv  # noqa: E402

SIM = Path(__file__).resolve().parent.parent
LIVE_CACHE = SIM / "data/tgb_kol_live_fulltext_cache.json"
HIST_JSON = SIM / "backtests_astock/taoguba_kol_backtest_20261209/tgb_core6_longterm_fulltext.json"
REST24_JSON = SIM / "data/tgb_kol_rest24_history_fulltext.json"
CORE7_CMTS_JSON = SIM / "data/tgb_kol_core7_comments_history.json"
ROSTER_JSON = SIM / "data/tgb_kol_roster.json"
CORE6_UIDS = {"7826561": "玫瑰抓龙头", "15597659": "翔宇研股", "7105646": "朱雀路作手", "11520081": "风一样的胖刺猬", "13126346": "作手阿意", "1752875": "偶特慢慢"}
CORE7_UIDS = {**CORE6_UIDS, "15145153": "杭城小七哥"}


def load_posts(scope: str, since: str, until: str | None = None) -> list[dict]:
    roster_map = {}
    if ROSTER_JSON.exists():
        for r in json.loads(ROSTER_JSON.read_text(encoding="utf-8")):
            roster_map[str(r["uid"])] = (r["kol"], r["tier"])
    allow_uids = CORE6_UIDS if scope == "core6" else (CORE7_UIDS if scope == "core7" else ({"7826561", "15597659", "7105646", "11520081"} if scope == "core4" else None))
    by_pid: dict[str, dict] = {}
    if scope != "rest24" and HIST_JSON.exists():
        for x in json.loads(HIST_JSON.read_text(encoding="utf-8")):
            uid = str(x.get("uid", ""))
            if (allow_uids is None or uid in allow_uids) and x.get("pid") and len(str(x.get("btxt", ""))) >= 120:
                pdt = str(x.get("pub_dt") or x.get("pub_date") or "")
                kol, tier = roster_map.get(uid, (CORE7_UIDS.get(uid, str(x.get("kol", uid))), "core4_strict"))
                by_pid[str(x["pid"])] = {
                    "pid": str(x["pid"]), "uid": uid, "kol": kol, "tier": tier,
                    "pub_dt": pdt if len(pdt) >= 16 else f"{pdt[:10]} 18:00",
                    "title": str(x.get("title", "")), "btxt": str(x.get("btxt", "")),
                    "ocr_text": str(x.get("ocr_text", "")), "author_comments": x.get("author_comments") or [],
                }
    if REST24_JSON.exists() and scope in ("rest24", "core7", "all"):
        for pid, x in json.loads(REST24_JSON.read_text(encoding="utf-8")).items():
            uid = str(x.get("uid", ""))
            if (allow_uids is None or uid in allow_uids) and len(str(x.get("btxt", ""))) >= 120:
                pdt = str(x.get("pub_dt") or x.get("pub_date") or "")
                kol, tier = roster_map.get(uid, (str(x.get("kol", uid)), str(x.get("tier", "watch"))))
                by_pid[str(pid)] = {
                    "pid": str(pid), "uid": uid, "kol": kol, "tier": tier,
                    "pub_dt": pdt if len(pdt) >= 16 else f"{pdt[:10]} 18:00",
                    "title": str(x.get("title", "")), "btxt": str(x.get("btxt", "")),
                    "ocr_text": str(x.get("ocr_text", "")), "author_comments": x.get("author_comments") or [],
                }
    if scope != "rest24" and LIVE_CACHE.exists():
        for pid, x in json.loads(LIVE_CACHE.read_text(encoding="utf-8")).items():
            uid = str(x.get("uid", ""))
            if (allow_uids is None or uid in allow_uids) and len(str(x.get("btxt", ""))) >= 120:
                pdt = str(x.get("pub_dt") or x.get("pub_date") or "")
                kol, tier = roster_map.get(uid, (CORE7_UIDS.get(uid, str(x.get("kol", uid))), str(x.get("tier", "watch"))))
                by_pid[str(pid)] = {
                    "pid": str(pid), "uid": uid, "kol": kol, "tier": tier,
                    "pub_dt": pdt if len(pdt) >= 16 else f"{pdt[:10]} 18:00",
                    "title": str(x.get("title", "")), "btxt": str(x.get("btxt", "")),
                    "ocr_text": str(x.get("ocr_text", "")), "author_comments": x.get("author_comments") or [],
                }
    if CORE7_CMTS_JSON.exists():
        cmts_map = json.loads(CORE7_CMTS_JSON.read_text(encoding="utf-8"))
        for pid, p in by_pid.items():
            extra = cmts_map.get(pid)
            if not extra:
                continue
            by_rid = {str(c.get("rid", "")): c for c in (p.get("author_comments") or []) if c.get("rid")}
            for rid, c in (extra.items() if isinstance(extra, dict) else []):
                if str(c.get("uid", "")) == str(p.get("uid", "")) and str(rid) not in by_rid:
                    by_rid[str(rid)] = {"rid": str(rid), "pub_dt": c.get("pub_dt", ""), "text": c.get("text", ""), "image_urls": c.get("image_urls") or [], "ocr_text": c.get("ocr_text", "")}
            p["author_comments"] = sorted(by_rid.values(), key=lambda x: str(x.get("pub_dt", "")))
    posts = [p for p in by_pid.values() if p["pub_dt"][:10] >= since and (not until or p["pub_dt"][:10] <= until)]
    posts.sort(key=lambda p: p["pub_dt"], reverse=True)
    return posts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["core4", "core6", "core7", "rest24", "all"], default="all")
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--until", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--flush-cached-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    posts = load_posts(args.scope, args.since, args.until)
    if args.limit > 0:
        posts = posts[:args.limit]
    now_s = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if args.flush_cached_only:
        cm = rsv._load_llm_cache()
        ready = []
        for p in posts:
            frags = rsv.build_atomic_fragments(p, now_s)
            if not frags:
                continue
            sha = rsv.hashlib.sha1("|".join(f"{f['fragment_id']}:{f['content_sha1']}" for f in frags).encode()).hexdigest()[:16]
            if f"{p['pid']}|{sha}|{rsv.PROMPT_VER}" in cm:
                ready.append(p)
        stats = rsv.upsert_v1_tables(ready, now_str=now_s, force=False)
        print(f"[FLUSH_CACHED] scope={args.scope} ready={len(ready)}/{len(posts)} stats={stats}", flush=True)
        return 0
    print(f"[BACKFILL_V1] scope={args.scope} start posts={len(posts)} since={args.since} workers={args.workers}", flush=True)
    # Pre-warm PIT calendar and theme table in main thread to avoid multi-thread init race
    rsv._get_cal(); rsv._name_to_c6_map()
    done, errs = 0, 0
    with ThreadPoolExecutor(max_workers=max(1, min(10, args.workers))) as ex:
        futs = [ex.submit(rsv.extract_structured_views_llm, p, now_s) for p in posts]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                errs += 1
                print(f"  [ERR] {type(exc).__name__}: {exc}", flush=True)
            done += 1
            if done % 25 == 0 or done == len(posts):
                print(f"  progress {done}/{len(posts)} errs={errs} ({time.time()-t0:.1f}s)", flush=True)
    stats = rsv.upsert_v1_tables(posts, now_str=now_s, force=False)
    print(f"[BACKFILL_V1 DONE] scope={args.scope} posts={len(posts)} stats={stats} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
