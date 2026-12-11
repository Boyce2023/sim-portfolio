#!/opt/homebrew/bin/python3.13
"""Daily incremental Taoguba KOL live crawler (pure ephemeral incognito headless Chromium; zero login, zero Chrome CDP)."""
import argparse, datetime as dt, json, sys
from pathlib import Path
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.path.insert(0, str(Path(__file__).parent))
from tgb_kol_parser_lib import build_matcher, next_buy_date, parse_post_signals
from crawler_guard_lib import atomic_write_json, atomic_write_parquet, guard_check
from headless_profile_lib import tgb_fetch_headless
from tgb_media_ocr import run_tgb_media_ocr
from tgb_alias_llm_resolver import resolve_post_llm, upsert_v1_tables

DATA_DIR = Path("sim-portfolio/data")
ROSTER_FP = DATA_DIR / "tgb_kol_roster.json"
CACHE_FP = DATA_DIR / "tgb_kol_live_fulltext_cache.json"
POSTS_PQ = DATA_DIR / "tgb_kol_live_posts_fulltext.parquet"
SIG_PQ = DATA_DIR / "tgb_kol_live_signals.parquet"
TODAY_JSON = DATA_DIR / "tgb_kol_today_latest.json"
COLS = ["buy_d", "pub_dt", "kol", "uid", "pid", "title", "c6", "stock_name", "tier", "post_type", "is_tomorrow_plan", "match_source", "intent", "raw_snippet", "fetched_at"]
POST_COLS = ["buy_d", "pub_dt", "kol", "uid", "pid", "tier", "title", "body_len", "full_text", "image_urls_json", "ocr_text", "author_comments_json", "comment_ocr_text", "fetched_at"]



CORE_TIERS = ("core_attack", "core4_strict")
DEFENSE_TIERS = ("defense_regime",)
NOISE_TIERS = ("noise_anti", "anti5", "watch_noise")
PREMARKET_EXTRA_UIDS = ("13498098", "7105646")  # 九凤盘龙、朱雀路作手


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["postclose", "premarket", "backfill"], default="postclose")
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--all-30", action="store_true", help="Include low-signal watch/noise accounts (default: 14 core accounts only)")
    args = ap.parse_args()
    now = dt.datetime.now()
    as_of = now.strftime("%Y-%m-%d %H:%M:%S")
    min_date = (now.date() - dt.timedelta(days=args.days)).isoformat()
    ok_g, rsn_g, _ = guard_check("www.tgb.cn", planned_reqs=15)
    if not ok_g:
        try:
            old_j = json.loads(TODAY_JSON.read_text(encoding="utf-8")) if TODAY_JSON.exists() else {}
        except Exception:
            old_j = {}
        old_j.update({"as_of_cst": as_of, "mode": args.mode, "errors": [rsn_g], "skipped_by_guard": True})
        atomic_write_json(TODAY_JSON, old_j, indent=2)
        print(f"GUARD_SKIP mode={args.mode} errs={[rsn_g]}", flush=True)
        return 4
    roster = json.loads(ROSTER_FP.read_text(encoding="utf-8"))
    if args.mode == "premarket" or not args.all_30:  # Default to 14 core accounts to stay far below TGB WAF threshold
        roster = [r for r in roster if r["tier"] in CORE_TIERS + DEFENSE_TIERS or r["uid"] in PREMARKET_EXTRA_UIDS]
    cached = json.loads(CACHE_FP.read_text(encoding="utf-8")) if CACHE_FP.exists() else {}
    # Seed cache from historical untruncated core6 cache if present
    hist_fp = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209/tgb_core6_longterm_fulltext.json")
    if not cached and hist_fp.exists():
        for x in json.loads(hist_fp.read_text(encoding="utf-8")):
            if x.get("pid") and len(x.get("btxt", "")) > 260:
                cached[x["pid"]] = x
    fetched, errs = tgb_fetch_headless(roster, min_date, cached)
    if errs and any(e.startswith(("CIRCUIT_OPEN", "CIRCUIT_HALF_OPEN", "DAILY_BUDGET_EXCEEDED", "HUMAN_ONLY")) for e in errs) and not fetched:
        try:
            old_j = json.loads(TODAY_JSON.read_text(encoding="utf-8")) if TODAY_JSON.exists() else {}
        except Exception:
            old_j = {}
        old_j.update({"as_of_cst": as_of, "mode": args.mode, "errors": errs, "skipped_by_guard": True})
        atomic_write_json(TODAY_JSON, old_j, indent=2)
        print(f"GUARD_SKIP mode={args.mode} errs={errs}", flush=True)
        return 4
    hit_block = any(e.startswith(("RATE_LIMIT_BLOCK", "INTERACTIVE_CAPTCHA", "AUTH_EXPIRED")) for e in errs)
    # Download + Apple Vision OCR ONLY if www.tgb.cn was not blocked during this run
    media_items = []
    if not hit_block:
        for p in fetched:
            if args.mode == "premarket" and p["tier"] not in CORE_TIERS + DEFENSE_TIERS and str(p["uid"]) not in PREMARKET_EXTRA_UIDS:
                continue
            for idx, u in enumerate(p.get("image_urls") or []):
                media_items.append({"pid": p["pid"], "src_type": "post", "rid": "", "kol": p["kol"], "uid": str(p["uid"]), "pub_dt": p["pub_dt"], "img_idx": idx, "url": u})
            for cm in (p.get("author_comments") or []):
                for idx, u in enumerate(cm.get("image_urls") or []):
                    media_items.append({"pid": p["pid"], "src_type": "comment", "rid": str(cm.get("rid", "")), "kol": p["kol"], "uid": str(p["uid"]), "pub_dt": cm.get("pub_dt") or p["pub_dt"], "img_idx": idx, "url": u})
    ocr_map = run_tgb_media_ocr(media_items) if media_items else {}
    for p in fetched:
        p_ocr = [ocr_map.get(u, "").strip() for u in (p.get("image_urls") or []) if ocr_map.get(u, "").strip()]
        p["ocr_text"] = "\n".join(p_ocr)
        cm_ocrs = []
        for cm in (p.get("author_comments") or []):
            co = "\n".join(ocr_map.get(u, "").strip() for u in (cm.get("image_urls") or []) if ocr_map.get(u, "").strip())
            cm["ocr_text"] = co
            if co:
                cm_ocrs.append(co)
        p["comment_ocr_text"] = "\n".join(cm_ocrs)
        if p["pid"] in cached:
            cached[p["pid"]]["ocr_text"] = p["ocr_text"]
            cached[p["pid"]]["comment_ocr_text"] = p["comment_ocr_text"]
            cached[p["pid"]]["author_comments"] = p.get("author_comments") or []
    atomic_write_json(CACHE_FP, cached, indent=None)
    # Upsert FULL untruncated post texts + OCR + author comments into columnar parquet archive
    post_rows = [{
        "buy_d": next_buy_date(p["pub_dt"]), "pub_dt": p["pub_dt"], "kol": p["kol"], "uid": str(p["uid"]),
        "pid": str(p["pid"]), "tier": p["tier"], "title": p["title"][:100], "body_len": len(p.get("btxt", "")),
        "full_text": p.get("btxt", ""), "image_urls_json": json.dumps(p.get("image_urls") or [], ensure_ascii=False),
        "ocr_text": p.get("ocr_text", ""), "author_comments_json": json.dumps(p.get("author_comments") or [], ensure_ascii=False),
        "comment_ocr_text": p.get("comment_ocr_text", ""), "fetched_at": as_of,
    } for p in fetched if p.get("btxt")]
    pdf_new = pd.DataFrame(post_rows, columns=POST_COLS)
    if POSTS_PQ.exists():
        pold = pd.read_parquet(POSTS_PQ)
        for c in POST_COLS:
            if c not in pold.columns:
                pold[c] = ""
        pold = pold[POST_COLS]
        pold = pold[~pold["pid"].isin(set(pdf_new["pid"]))] if len(pdf_new) else pold
        pfull = pd.concat([pold, pdf_new], ignore_index=True)
    else:
        pfull = pdf_new
    pfull = pfull.drop_duplicates(subset=["pid"], keep="last").sort_values(["buy_d", "pub_dt", "kol"])
    atomic_write_parquet(pfull, POSTS_PQ)

    v1_posts = fetched if args.mode != "premarket" else [p for p in fetched if p["tier"] in CORE_TIERS + DEFENSE_TIERS or str(p["uid"]) in PREMARKET_EXTRA_UIDS]
    if v1_posts:
        upsert_v1_tables(v1_posts, now_str=as_of)
    pat, nmap, c2n = build_matcher()
    new_rows = []
    for p in fetched:
        regex_rows = parse_post_signals(p, pat, nmap, c2n)
        llm_res = resolve_post_llm(p, c2n) if p["tier"] in CORE_TIERS + DEFENSE_TIERS else []
        sold_llm = {x["c6"] for x in llm_res if x.get("intent") == "sold_review"}
        by_c6: dict[str, dict] = {}
        for row in regex_rows:
            if row["c6"] in sold_llm:
                continue
            src = "comment" if "【楼主跟帖" in row.get("raw_snippet", "") else ("ocr" if "【主帖附图OCR】" in row.get("raw_snippet", "") else "exact")
            row.update({"match_source": src, "intent": "tomorrow_plan" if row.get("is_tomorrow_plan") else "holding", "fetched_at": as_of})
            by_c6[row["c6"]] = row
        for lr in llm_res:
            c6, intent = lr["c6"], lr["intent"]
            if intent == "sold_review" or c6 == "unmatched":
                continue
            if c6 in by_c6:
                by_c6[c6]["intent"] = intent
            else:
                by_c6[c6] = {
                    "buy_d": next_buy_date(p["pub_dt"]), "pub_dt": p["pub_dt"], "kol": p["kol"], "uid": str(p["uid"]),
                    "pid": str(p["pid"]), "title": p["title"][:80], "c6": c6, "stock_name": c2n.get(c6, lr.get("stock_name", c6)),
                    "tier": p["tier"], "post_type": "tomorrow_plan" if intent == "tomorrow_plan" else "daily_recap",
                    "is_tomorrow_plan": (intent == "tomorrow_plan"), "match_source": lr.get("match_source", "alias_llm"),
                    "intent": intent, "raw_snippet": f"[{lr.get('alias_phrase','')}] {lr.get('match_reason','')}"[:380], "fetched_at": as_of,
                }
        new_rows.extend(by_c6.values())
    ndf = pd.DataFrame(new_rows, columns=COLS)
    if SIG_PQ.exists():
        old = pd.read_parquet(SIG_PQ)
        for c, dv in (("match_source", "exact"), ("intent", "tomorrow_plan")):
            if c not in old.columns:
                old[c] = dv
        old = old[COLS]
        old = old[~old["pid"].isin(set(ndf["pid"]))] if len(ndf) else old
        full_df = pd.concat([old, ndf], ignore_index=True)
    else:
        full_df = ndf
    full_df = full_df.drop_duplicates(subset=["pid", "c6"], keep="last").sort_values(["buy_d", "pub_dt", "kol"])
    atomic_write_parquet(full_df, SIG_PQ)
    # Determine target_buy_d: premarket -> today; postclose -> next trading weekday
    td = now.date()
    if args.mode == "postclose" and now.hour >= 15:
        td += dt.timedelta(days=1)
    while td.weekday() >= 5:
        td += dt.timedelta(days=1)
    target_d = td.isoformat()
    sub = full_df[full_df["buy_d"] == target_d]
    c4 = sub[sub["tier"].isin(CORE_TIERS)]
    def_sub = sub[sub["tier"].isin(DEFENSE_TIERS)]
    res_list = []
    for c6, g in c4.groupby("c6"):
        kols = sorted(g["kol"].unique().tolist())
        if len(kols) >= 2:
            res_list.append({"c6": c6, "stock_name": g["stock_name"].iloc[0], "n_kol": len(kols), "kols": kols})
    post_stat, c4_full = {}, {}
    for p in fetched:
        if p["tier"] in CORE_TIERS:
            cur = post_stat.get(p["kol"])
            if not cur or p["pub_dt"] > cur["pub_dt"]:
                post_stat[p["kol"]] = {"pub_dt": p["pub_dt"], "title": p["title"][:45], "body_len": len(p.get("btxt", "")), "n_imgs": len(p.get("image_urls") or []), "n_author_comments": len(p.get("author_comments") or [])}
                c4_full[p["kol"]] = {"pid": p["pid"], "pub_dt": p["pub_dt"], "title": p["title"], "body_len": len(p.get("btxt", "")), "full_text": p.get("btxt", ""), "image_urls": p.get("image_urls") or [], "ocr_text": p.get("ocr_text", ""), "author_comments": p.get("author_comments") or [], "comment_ocr_text": p.get("comment_ocr_text", "")}
    c4_recs = c4[COLS[:-1]].to_dict("records")
    def_recs = def_sub[COLS[:-1]].to_dict("records")
    noise_recs = sub[sub["tier"].isin(NOISE_TIERS)][COLS[:-1]].to_dict("records")
    summary = {
        "as_of_cst": as_of, "mode": args.mode, "target_buy_d": target_d, "cdp_ok": False, "crawler_mode": "incognito_headless",
        "n_roster": len(roster), "n_posts_fetched": len(fetched), "n_fulltext_archived": len(pfull),
        "n_signals_total": len(full_df), "errors": errs, "core4_post_status": post_stat,
        "core_attack_resonance": res_list, "core_attack_signals": c4_recs,
        "defense_regime_signals": def_recs, "noise_anti_signals": noise_recs,
        "core4_strict_resonance": res_list, "core4_strict_signals": c4_recs,
        "watch_signals": sub[sub["tier"] == "watch"][COLS[:-1]].to_dict("records"),
        "anti5_signals": noise_recs,
        "core4_full_posts": c4_full,
    }
    atomic_write_json(TODAY_JSON, summary, indent=2)
    print(f"OK mode={args.mode} target_buy_d={target_d} posts={len(fetched)} new_sig={len(ndf)} total_sig={len(full_df)} c4_today={len(c4)} c4_res={len(res_list)} errs={errs}", flush=True)
    if any(e.startswith(("CAPTCHA_BLOCKED", "INTERACTIVE_CAPTCHA", "RATE_LIMIT_BLOCK", "AUTH_EXPIRED")) for e in errs):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
