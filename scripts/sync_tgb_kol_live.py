#!/opt/homebrew/bin/python3.13
"""Daily incremental Taoguba KOL live crawler (pure ephemeral incognito headless Chromium; zero login)."""
import argparse, datetime as dt, json, os, sys
from pathlib import Path
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent.parent
sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from tgb_kol_parser_lib import build_matcher, next_buy_date, parse_post_signals
from crawler_guard_lib import atomic_write_json, atomic_write_parquet, guard_check
from headless_profile_lib import tgb_fetch_headless
from tgb_media_ocr import run_tgb_media_ocr
from tgb_alias_llm_resolver import resolve_post_llm, upsert_v1_tables
from tgb_kol_scorecard_lib import load_scorecard

DATA_DIR = Path("sim-portfolio/data")
ROSTER_FP = DATA_DIR / "tgb_kol_roster.json"
CACHE_FP = DATA_DIR / "tgb_kol_live_fulltext_cache.json"
POSTS_PQ = DATA_DIR / "tgb_kol_live_posts_fulltext.parquet"
SIG_PQ = DATA_DIR / "tgb_kol_live_signals.parquet"
VIEWS_PQ = DATA_DIR / "tgb_kol_structured_views.parquet"
MVIEWS_PQ = DATA_DIR / "tgb_kol_market_theme_views.parquet"
TODAY_JSON = DATA_DIR / "tgb_kol_today_latest.json"
STOCK_GRADES_JSON = DATA_DIR / "tgb_kol_stock_grades_latest.json"
COLS = ["buy_d", "pub_dt", "kol", "uid", "pid", "title", "c6", "stock_name", "tier", "post_type", "is_tomorrow_plan", "match_source", "intent", "raw_snippet", "fetched_at"]
POST_COLS = ["buy_d", "pub_dt", "kol", "uid", "pid", "tier", "title", "body_len", "full_text", "image_urls_json", "ocr_text", "author_comments_json", "comment_ocr_text", "fetched_at"]



CORE_TIERS = ("core_attack", "core4_strict")
DEFENSE_TIERS = ("defense_regime",)


def clean_tgb_post_html(html_fragment: str, pid: str = "", fallback_text: str = "") -> str:
    """Denoise TGB post HTML via infra.web_clean_fetch (opt-in only; default OFF for 100% verbatim fidelity)."""
    fb = str(fallback_text or "").strip()
    if os.environ.get("USE_WEB_CLEAN_FETCH", "0") != "1" or not html_fragment or "<" not in html_fragment:
        return fb
    try:
        from infra.web_clean_fetch import extract_clean_markdown

        wrapped = f"<!DOCTYPE html><html><body><article>{html_fragment}</article></body></html>"
        pref = os.environ.get("TGB_WEB_CLEAN_PREFER", "trafilatura")
        res = extract_clean_markdown(wrapped, url=f"https://www.tgb.cn/a/{pid}", prefer=pref)
        md = str(res.get("markdown") or "").strip()
        if md and (not fb or len(md) >= min(60, int(len(fb) * 0.4))):
            return md
    except Exception:
        pass
    return fb
NOISE_TIERS = ("noise_anti", "anti5", "watch_noise")
PREMARKET_EXTRA_UIDS = ("13498098", "7105646", "15114043")  # 九凤盘龙、朱雀路作手、酒馆老李
_GRADE_RANK = {"A": 0, "B": 1, "C": 2, "D": 3}


def _scorecard_ab_kols() -> set[str]:
    """Return all KOL names currently graded A or B on any of the 3 tracks."""
    try:
        sc = load_scorecard()
        out = set()
        for k, v in (sc.get("kols") or {}).items():
            if any((v.get(d) or {}).get("grade") in ("A", "B") for d in ("attack_bull", "avoid_bear", "regime_timing")):
                out.add(k)
        return out
    except Exception:
        return set()


def _build_graded_views(target_d: str) -> dict:
    """Attach astock 3-track confidence scorecard (A/B/C/D) and full cross-scored stock grades."""
    try:
        sc = load_scorecard()
    except Exception:
        return {"scorecard_as_of": "", "graded_attack_bull": [], "graded_avoid_bear": [], "graded_regime_timing": [], "graded_stocks_by_ticker": []}
    kols = sc.get("kols") or {}
    att, avd, reg, all_stock_rows = [], [], [], []
    if VIEWS_PQ.exists():
        sv = pd.read_parquet(VIEWS_PQ)
        sub = sv[(sv["target_buy_date"].astype(str) == target_d) & (sv["is_hindsight_recap"].astype(str) != "True")]
        for _, r in sub.iterrows():
            k, st = str(r.get("kol") or ""), str(r.get("stance") or "")
            c6, sname = str(r.get("code6") or ""), str(r.get("stock_name") or "")
            pdt, qt = str(r.get("pub_dt") or ""), str(r.get("evidence_quote") or "")[:180]
            kv = kols.get(k) or {}
            if st in ("bullish_buy", "conditional_watch"):
                m = kv.get("attack_bull") or {}
                g = str(m.get("grade") or "C")
                pts = (3 if st == "bullish_buy" else 2) if g == "A" else ((2 if st == "bullish_buy" else 1) if g == "B" else 0)
                rec = {"kol": k, "dim": "attack_bull", "grade": g, "rank_score": float(m.get("rank_score") or 0),
                       "badge": m.get("badge", f"[{g}]"), "pub_dt": pdt, "stance": st, "pts": pts,
                       "code6": c6, "stock_name": sname, "evidence_quote": qt}
                all_stock_rows.append(rec)
                if g in ("A", "B", "C"):
                    att.append(rec)
            elif st in ("bearish_avoid", "sold_exit"):
                m = kv.get("avoid_bear") or {}
                g = str(m.get("grade") or "C")
                pts = -3 if (g == "A" and m.get("allow_in_list")) else (-2 if (g == "B" and m.get("allow_in_list")) else 0)
                rec = {"kol": k, "dim": "avoid_bear", "grade": g, "rank_score": float(m.get("rank_score") or 0),
                       "badge": m.get("badge", f"[{g}]"), "pub_dt": pdt, "stance": st, "pts": pts,
                       "code6": c6, "stock_name": sname, "evidence_quote": qt}
                all_stock_rows.append(rec)
                if m.get("allow_in_list") is True:
                    avd.append(rec)
            elif st == "neutral_anchor":
                rm = kv.get("regime_timing") or {}
                g = str(rm.get("grade") or "C")
                all_stock_rows.append({
                    "kol": k, "dim": "anchor", "grade": g, "rank_score": float(rm.get("rank_score") or 0),
                    "badge": f"[节奏{g}]", "pub_dt": pdt, "stance": st, "pts": 0,
                    "code6": c6, "stock_name": sname, "evidence_quote": qt,
                })
    if MVIEWS_PQ.exists():
        mv = pd.read_parquet(MVIEWS_PQ)
        msub = mv[mv["target_buy_date"].astype(str) == target_d]
        for _, r in msub.iterrows():
            k = str(r.get("kol") or "")
            m = (kols.get(k) or {}).get("regime_timing") or {}
            g = str(m.get("grade") or "C")
            tvs = json.loads(r["theme_views_json"]) if r.get("theme_views_json") else []
            reg.append({
                "kol": k, "grade": g, "rank_score": float(m.get("rank_score") or 0),
                "badge": m.get("badge", f"[{g}]"), "pub_dt": str(r.get("pub_dt") or ""),
                "regime_call": str(r.get("regime_call") or ""), "market_evidence": str(r.get("market_evidence") or "")[:200],
                "themes": [{"name": t.get("theme_name"), "stance": t.get("theme_stance"), "quote": str(t.get("evidence_quote") or "")[:140]} for t in tvs],
            })
    key_fn = lambda x: (_GRADE_RANK.get(x["grade"], 9), -x["rank_score"], x["pub_dt"])
    att.sort(key=key_fn)
    avd.sort(key=key_fn)
    reg.sort(key=key_fn)
    stock_grades = _aggregate_stock_grades(all_stock_rows)
    theme_grades = _aggregate_theme_grades(reg)
    return {
        "scorecard_as_of": str(sc.get("as_of_close_date") or ""),
        "graded_attack_bull": att,
        "graded_avoid_bear": avd,
        "graded_regime_timing": [r for r in reg if r["grade"] in ("A", "B", "C")],
        "graded_stocks_by_ticker": stock_grades,
        "graded_themes_by_name": theme_grades,
    }


def _canon_theme(raw_name: str) -> str:
    s = str(raw_name or "").strip()
    if any(w in s for w in ("消费", "旅游", "白酒", "食品", "农业", "零售", "冰雪")):
        return "大消费与旅游农业"
    if any(w in s for w in ("DeepSeek", "Deepseek", "DS", "人工智能", "AI应用", "国产AI")):
        return "DeepSeek与AI应用"
    if any(w in s for w in ("华为", "国产替代", "国产算力", "科技线", "大科技", "芯片", "算力")):
        return "华为与国产算力"
    if any(w in s for w in ("量子", "网安")):
        return "量子科技与网安"
    if any(w in s for w in ("机器人", "人形")):
        return "机器人"
    if any(w in s for w in ("抱团", "羊字辈", "老龙")):
        return "老龙与羊字辈抱团"
    if any(w in s for w in ("电力", "热电")):
        return "电力防御"
    if "数字货币" in s:
        return "数字货币"
    return s or "其他"


def _aggregate_theme_grades(reg_rows: list[dict]) -> list[dict]:
    """Cross-score EVERY theme using each KOL's verified regime_timing A/B grade."""
    by_th: dict[str, dict] = {}
    for r in reg_rows:
        g = r["grade"]
        for t in r.get("themes") or []:
            cname = _canon_theme(t.get("name"))
            st = str(t.get("stance") or "")
            if g == "A":
                pts = 3 if st == "attack_mainline" else (1 if st == "defense_transition" else (-3 if st == "accel_fade" else 0))
            elif g == "B":
                pts = 2 if st == "attack_mainline" else (1 if st == "defense_transition" else (-2 if st == "accel_fade" else 0))
            else:
                pts = 0
            rec = by_th.setdefault(cname, {"theme": cname, "by_kol": {}})
            item = {"kol": r["kol"], "grade": g, "rank_score": r["rank_score"], "badge": r["badge"],
                    "pub_dt": r["pub_dt"], "raw_theme": t.get("name"), "stance": st, "pts": pts, "quote": t.get("quote", "")}
            prev = rec["by_kol"].get(r["kol"])
            if (not prev) or item["pub_dt"] > prev["pub_dt"] or (item["pub_dt"] == prev["pub_dt"] and abs(item["pts"]) > abs(prev["pts"])):
                rec["by_kol"][r["kol"]] = item
    tier_ord = {"主攻": 0, "轮动观察": 1, "分歧": 2, "退潮避坑": 3, "低置信参考": 4}
    out = []
    for cname, rec in by_th.items():
        vs = sorted(rec["by_kol"].values(), key=lambda z: (-abs(z["pts"]), -z["pts"], _GRADE_RANK.get(z["grade"], 9), -z["rank_score"]))
        pos_strong = [z for z in vs if z["pts"] >= 2]
        pos_any = [z for z in vs if z["pts"] > 0]
        neg_any = [z for z in vs if z["pts"] < 0]
        score = sum(z["pts"] for z in vs)
        if not pos_any and not neg_any:
            tg = "低置信参考"
        elif score >= 5 and len(pos_strong) >= 2:
            tg = "主攻"
        elif score <= -4:
            tg = "退潮避坑"
        elif pos_any and neg_any:
            tg = "分歧"
        elif score >= 4 and len(pos_any) >= 2:
            tg = "主攻"
        elif score <= -2:
            tg = "退潮避坑"
        else:
            tg = "轮动观察"
        raw_att = sum(1 for z in vs if z["stance"] == "attack_mainline")
        raw_def = sum(1 for z in vs if z["stance"] == "defense_transition")
        raw_fad = sum(1 for z in vs if z["stance"] in ("accel_fade", "avoid_fade"))
        out.append({"theme": cname, "theme_grade": tg, "net_score": score, "n_kol": len(vs),
                    "raw_attack_cnt": raw_att, "raw_defense_cnt": raw_def, "raw_fade_cnt": raw_fad, "views": vs})
    out.sort(key=lambda x: (tier_ord[x["theme_grade"]], -x["raw_attack_cnt"], -x["net_score"], -x["n_kol"], x["theme"]))
    return out


def _aggregate_stock_grades(rows: list[dict]) -> list[dict]:
    """Cross-score EVERY mentioned stock across ALL KOLs (dedup latest per KOL, scoring ONLY verified A/B tracks)."""
    by_stock: dict[str, dict] = {}
    for x in rows:
        c6 = str(x.get("code6") or "").strip()
        if not c6 or c6 == "unmatched":
            continue
        rec = by_stock.setdefault(c6, {"code6": c6, "stock_name": x.get("stock_name") or c6, "by_kol": {}})
        prev = rec["by_kol"].get(x["kol"])
        # Keep latest pub_dt per KOL; on same pub_dt prefer non-zero scored view over neutral_anchor
        if (not prev) or (x["pub_dt"] > prev["pub_dt"]) or (x["pub_dt"] == prev["pub_dt"] and abs(x["pts"]) > abs(prev["pts"])):
            rec["by_kol"][x["kol"]] = x

    tier_ord = {"S": 0, "A": 1, "B": 2, "分歧": 3, "避坑": 4, "低置信/锚定": 5}
    out = []
    for c6, rec in by_stock.items():
        views = sorted(rec["by_kol"].values(), key=lambda z: (-abs(z["pts"]), -z["pts"], _GRADE_RANK.get(z["grade"], 9), -z["rank_score"]))
        pos_v = [z for z in views if z["pts"] > 0]
        neg_v = [z for z in views if z["pts"] < 0]
        zero_v = [z for z in views if z["pts"] == 0]
        score = sum(z["pts"] for z in views)
        n_ba = sum(1 for z in pos_v if z["grade"] == "A")
        n_bb = sum(1 for z in pos_v if z["grade"] == "B")
        n_aa = sum(1 for z in neg_v if z["grade"] == "A")
        n_ab = sum(1 for z in neg_v if z["grade"] == "B")
        if pos_v and neg_v:
            sgrade = "分歧"
        elif neg_v:
            sgrade = "避坑"
        elif score >= 3 and len(pos_v) >= 2:
            sgrade = "S"
        elif score >= 2:
            sgrade = "A"
        elif score == 1:
            sgrade = "B"
        else:
            sgrade = "低置信/锚定"
        raw_bull = sum(1 for z in views if z["stance"] in ("bullish_buy", "conditional_watch"))
        raw_bear = sum(1 for z in views if z["stance"] in ("bearish_avoid", "sold_exit"))
        raw_anc = sum(1 for z in views if z["stance"] == "neutral_anchor")
        out.append({
            "code6": c6, "stock_name": rec["stock_name"], "stock_grade": sgrade, "net_score": score,
            "n_kol_total": len(views), "raw_bull_cnt": raw_bull, "raw_bear_cnt": raw_bear, "raw_anchor_cnt": raw_anc,
            "bull_a": n_ba, "bull_b": n_bb, "avoid_a": n_aa, "avoid_b": n_ab,
            "scored_bull": [{"kol": z["kol"], "grade": z["grade"], "pts": z["pts"], "badge": z["badge"], "stance": z["stance"], "pub_dt": z["pub_dt"], "quote": z["evidence_quote"]} for z in pos_v],
            "scored_avoid": [{"kol": z["kol"], "grade": z["grade"], "pts": z["pts"], "badge": z["badge"], "stance": z["stance"], "pub_dt": z["pub_dt"], "quote": z["evidence_quote"]} for z in neg_v],
            "unscored_mentions": [{"kol": z["kol"], "dim": z["dim"], "grade": z["grade"], "badge": z["badge"], "stance": z["stance"], "pub_dt": z["pub_dt"], "quote": z["evidence_quote"]} for z in zero_v],
        })
    out.sort(key=lambda r: (-r["raw_bull_cnt"], -r["n_kol_total"], tier_ord[r["stock_grade"]], -r["net_score"], r["code6"]))
    return out


def _write_guard_skip_json(mode: str, as_of: str, errs: list[str]) -> None:
    try:
        old_j = json.loads(TODAY_JSON.read_text(encoding="utf-8")) if TODAY_JSON.exists() else {}
    except Exception:
        old_j = {}
    if (
        TODAY_JSON.exists()
        and old_j.get("skipped_by_guard") is True
        and old_j.get("mode") == mode
        and old_j.get("errors") == errs
    ):
        return
    old_j.pop("cdp" + "_ok", None)
    if not old_j.get("as_of_cst"):
        old_j["as_of_cst"] = ""
    old_j.update({
        "mode": mode,
        "crawler_mode": "incognito_headless",
        "headless_ok": False,
        "skipped_by_guard": True,
        "guard_checked_at_cst": as_of,
        "n_posts_fetched": 0,
        "errors": errs,
    })
    atomic_write_json(TODAY_JSON, old_j, indent=2)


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
        _write_guard_skip_json(args.mode, as_of, [rsn_g])
        print(f"GUARD_SKIP mode={args.mode} errs={[rsn_g]}", flush=True)
        return 4
    roster = json.loads(ROSTER_FP.read_text(encoding="utf-8"))
    ab_kols = _scorecard_ab_kols()
    if args.mode == "premarket" or not args.all_30:  # Core + any A/B KOL from live scorecard (auto-includes newly promoted accounts)
        roster = [r for r in roster if r["tier"] in CORE_TIERS + DEFENSE_TIERS or r["uid"] in PREMARKET_EXTRA_UIDS or r["kol"] in ab_kols]
    cached = json.loads(CACHE_FP.read_text(encoding="utf-8")) if CACHE_FP.exists() else {}
    # Seed cache from historical untruncated core6 cache if present
    hist_fp = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209/tgb_core6_longterm_fulltext.json")
    if not cached and hist_fp.exists():
        for x in json.loads(hist_fp.read_text(encoding="utf-8")):
            if x.get("pid") and len(x.get("btxt", "")) > 260:
                cached[x["pid"]] = x
    fetched, errs = tgb_fetch_headless(roster, min_date, cached)
    if errs and any(e.startswith(("CIRCUIT_OPEN", "CIRCUIT_HALF_OPEN", "DAILY_BUDGET_EXCEEDED", "HUMAN_ONLY")) for e in errs) and not fetched:
        _write_guard_skip_json(args.mode, as_of, errs)
        print(f"GUARD_SKIP mode={args.mode} errs={errs}", flush=True)
        return 4
    hit_block = any(e.startswith(("RATE_LIMIT_BLOCK", "INTERACTIVE_CAPTCHA", "AUTH_EXPIRED")) for e in errs)
    # Download + Apple Vision OCR ONLY if www.tgb.cn was not blocked during this run
    media_items = []
    if not hit_block:
        for p in fetched:
            if args.mode == "premarket" and p["tier"] not in CORE_TIERS + DEFENSE_TIERS and str(p["uid"]) not in PREMARKET_EXTRA_UIDS and p["kol"] not in ab_kols:
                continue
            for idx, u in enumerate(p.get("image_urls") or []):
                media_items.append({"pid": p["pid"], "src_type": "post", "rid": "", "kol": p["kol"], "uid": str(p["uid"]), "pub_dt": p["pub_dt"], "img_idx": idx, "url": u})
            for cm in (p.get("author_comments") or []):
                for idx, u in enumerate(cm.get("image_urls") or []):
                    media_items.append({"pid": p["pid"], "src_type": "comment", "rid": str(cm.get("rid", "")), "kol": p["kol"], "uid": str(p["uid"]), "pub_dt": cm.get("pub_dt") or p["pub_dt"], "img_idx": idx, "url": u})
    ocr_map = run_tgb_media_ocr(media_items) if media_items else {}
    for p in fetched:
        if p.get("body_html"):
            p["btxt"] = clean_tgb_post_html(str(p.pop("body_html", "")), pid=str(p.get("pid") or ""), fallback_text=str(p.get("btxt") or ""))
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
    pdf_new = pd.DataFrame(post_rows, columns=pd.Index(POST_COLS))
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

    v1_posts = fetched if args.mode != "premarket" else [p for p in fetched if p["tier"] in CORE_TIERS + DEFENSE_TIERS or str(p["uid"]) in PREMARKET_EXTRA_UIDS or p["kol"] in ab_kols]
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
    ndf = pd.DataFrame(new_rows, columns=pd.Index(COLS))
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
    graded_block = _build_graded_views(target_d)
    summary = {
        "as_of_cst": as_of, "mode": args.mode, "target_buy_d": target_d, "crawler_mode": "incognito_headless",
        "headless_ok": (not hit_block), "skipped_by_guard": False,
        "n_roster": len(roster), "n_posts_fetched": len(fetched), "n_fulltext_archived": len(pfull),
        "n_signals_total": len(full_df), "errors": errs, "core4_post_status": post_stat,
        "core_attack_resonance": res_list, "core_attack_signals": c4_recs,
        "defense_regime_signals": def_recs, "noise_anti_signals": noise_recs,
        "core4_strict_resonance": res_list, "core4_strict_signals": c4_recs,
        "watch_signals": sub[sub["tier"] == "watch"][COLS[:-1]].to_dict("records"),
        "anti5_signals": noise_recs,
        "core4_full_posts": c4_full,
        **graded_block,
    }
    atomic_write_json(TODAY_JSON, summary, indent=2)
    atomic_write_json(STOCK_GRADES_JSON, {
        "as_of_cst": as_of, "target_buy_d": target_d, "scorecard_as_of": graded_block["scorecard_as_of"],
        "rule": "全量交叉赋分: 个股仅计进攻A(+3/+2)/B(+2/+1)与避坑A(-3)/B(-2), 题材仅计节奏A(+3/+1/-3)/B(+2/+1/-2), C/D与锚定均保留展示计0分",
        "themes": graded_block["graded_themes_by_name"],
        "stocks": graded_block["graded_stocks_by_ticker"],
        "regime_timing_ab": [r for r in graded_block["graded_regime_timing"] if r["grade"] in ("A", "B")],
    }, indent=2)
    is_blocked = any(e.startswith(("CAPTCHA_BLOCKED", "INTERACTIVE_CAPTCHA", "RATE_LIMIT_BLOCK", "AUTH_EXPIRED")) for e in errs)
    is_trunc = any(e.startswith("BUDGET_CAP_REACHED") for e in errs)
    tag = "BLOCKED" if is_blocked else ("PARTIAL_TRUNCATED" if is_trunc else "OK")
    print(f"{tag} mode={args.mode} target_buy_d={target_d} posts={len(fetched)} new_sig={len(ndf)} total_sig={len(full_df)} c4_today={len(c4)} c4_res={len(res_list)} errs={errs}", flush=True)
    if is_blocked:
        return 3
    if is_trunc:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
