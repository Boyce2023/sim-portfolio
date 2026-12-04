#!/usr/bin/env python3
"""Build exact zero-duplicate PIT backtest parquet from zsxq_daily_posts/*.jsonl + ocr_raw + ai_refined."""
import bisect, csv, json, re, time
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DAILY_POSTS = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/zsxq_daily_posts"
MEDIA_DIR = SIM / "data/cold_data/zsxq_media"
OCR_DIR, AI_DIR, REP_DIR = MEDIA_DIR / "ocr_raw", MEDIA_DIR / "ai_refined", MEDIA_DIR / "reports_md"
OUT_PQ = MEDIA_DIR / "zsxq_pit_backtest.parquet"

CAT_RULES = [
    ("避雷风险", r"避雷|减持|解禁|问询函|警示函|立案|ST|退市|暴雷|下修|违约"),
    ("涨价缺货", r"涨价|缺货|供不应求|产能紧缺|交期拉长|提价|满产|紧张"),
    ("订单催化", r"中标|订单|签约|定点|公告|大单|放量|获批|量产|突破"),
    ("研报纪要", r"纪要|电话会|研报|交流|点评|深度|调研|强call|首席|团队】|【.*?(证券|研究|通信|电子|机械|计算机|医药|电新|有色|化工|汽车|军工|海外)"),
    ("政策宏观", r"政策|央行|财政|发改委|工信部|美联储|关税|NSA|国务院|补贴|电价"),
    ("盘面复盘", r"涨停|连板|龙虎榜|复盘|竞价|炸板|成交额|北向|ETF|异动"),
]


def load_calendar() -> list[str]:
    t = pq.read_table(SIM / "data/cn_hk_price_db/a_daily.parquet", columns=["date"])
    return sorted({str(d)[:10] for d in t.column("date").to_pylist() if d})


def load_name_map() -> tuple[dict[str, str], set[str]]:
    mp: dict[str, str] = {}
    with (SIM / "data/csrc_industry_pit_clean.csv").open(encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            code = str(row.get("sec_code") or "").strip().zfill(6)
            nm = re.sub(r"^(?:\*?ST|PT|N|C|XD|XR|DR)", "", str(row.get("code_name") or "").strip())
            if 3 <= len(nm) <= 5 and code.isdigit():
                mp[nm] = code
    return mp, set(mp.keys())


def extract_tickers(text: str, name_map: dict[str, str], name_set: set[str]) -> dict[str, str]:
    s = text[:5000]
    n = len(s)
    found: dict[str, str] = {}
    for L in (4, 3):
        for i in range(0, max(0, n - L + 1)):
            sub = s[i:i + L]
            if sub in name_set:
                found[name_map[sub]] = sub
    for c6 in re.findall(r"(?<!\d)((?:000|001|002|003|300|301|600|601|603|605|688|689)\d{3})(?!\d)", s):
        found.setdefault(c6, c6)
    return found


def map_pit_date(parsed_time: str, cal: list[str]) -> tuple[str, str]:
    d, hm = parsed_time[:10], (parsed_time[11:16] if len(parsed_time) >= 16 else "23:59")
    i = bisect.bisect_left(cal, d)
    is_td = (i < len(cal) and cal[i] == d)
    if is_td and hm < "09:25":
        return "PRE_OPEN", cal[i]
    if is_td and hm < "15:00":
        return "INTRADAY", cal[i + 1] if i + 1 < len(cal) else d
    nxt_i = (i + 1) if is_td else i
    return ("POST_CLOSE" if is_td else "NON_TRADE_DAY"), (cal[nxt_i] if nxt_i < len(cal) else d)


def is_messy_ocr(txt: str) -> bool:
    if len(txt) < 60:
        return False
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    n = len(lines)
    if n < 8:
        return False
    avg_len = sum(len(l) for l in lines) / n
    short6 = sum(1 for l in lines if len(l) <= 6) / n
    one_ch = sum(1 for l in lines if len(l) <= 2) / n
    num_only = sum(1 for l in lines if re.fullmatch(r"[\d\.\-\+%亿万元倍,，/]+", l)) / n
    return (num_only >= 0.20 and n >= 12) or (short6 >= 0.60 and avg_len <= 8.5 and n >= 15) or (one_ch >= 0.30 and n >= 12)


def build() -> None:
    t0 = time.monotonic()
    cal = load_calendar()
    name_map, name_set = load_name_map()
    ocr_by_h: dict[str, list[dict]] = {}
    for fp in sorted(OCR_DIR.glob("*.jsonl")):
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip(): continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            if o.get("status") == "OK":
                ocr_by_h.setdefault(str(o["topic_hash"]), []).append(o)
    for lst in ocr_by_h.values():
        lst.sort(key=lambda x: int(x.get("img_idx") or 0))
    ai_by_h: dict[str, dict] = {}
    if AI_DIR.exists():
        for fp in sorted(AI_DIR.glob("*.jsonl")):
            for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip(): continue
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                if o.get("topic_hash"): ai_by_h[str(o["topic_hash"])] = o

    rows, seen_h, rep_exported, matched_ocr = [], set(), 0, 0
    for jp in sorted(DAILY_POSTS.glob("20*.jsonl")):
        for ln in jp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip(): continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            th = str(rec.get("topic_hash") or "").strip()
            pt = str(rec.get("parsed_time") or "").strip()
            if not th or len(pt) < 16 or th in seen_h: continue
            seen_h.add(th)
            author = str(rec.get("author") or "未知").strip()
            body = str(rec.get("text") or "").strip()
            fnames = rec.get("file_names") or []
            ocrs = ocr_by_h.pop(th, [])
            if ocrs: matched_ocr += 1
            ocr_txt = "\n\n".join(x.get("ocr_text") or "" for x in ocrs if x.get("ocr_text")).strip()
            ai = ai_by_h.get(th) or {}
            clean_txt = str(ai.get("clean_text") or "").strip()
            full = f"{body}\n{clean_txt or ocr_txt}".strip()
            cat = ai.get("category") or next((c for c, rx in CAT_RULES if re.search(rx, full)), "一般快讯")
            sent = ai.get("sentiment") or ("risk_alert" if cat == "避雷风险" else ("bullish" if re.search(r"涨价|缺货|大单|放量|强call|增持|买入|突破|超预期", full) else "neutral"))
            found = extract_tickers(f"{body}\n{ocr_txt}\n{clean_txt}", name_map, name_set)
            sb, eff_d = map_pit_date(pt, cal)
            needs_ai = is_messy_ocr(ocr_txt)
            is_rep = (len(body) >= 600 and cat in ("研报纪要", "涨价缺货", "订单催化", "政策宏观"))
            if is_rep:
                rdir = REP_DIR / pt[:7]
                rdir.mkdir(parents=True, exist_ok=True)
                slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", (body.splitlines()[0] if body else "report"))[:24]
                rf = rdir / f"{pt[:10]}_{slug}_{th[:8]}.md"
                if not rf.exists():
                    rf.write_text(f"# {pt} | {author} | {cat}\n\n> PIT有效开盘交易日: {eff_d} ({sb}) | 关联代码: {','.join(sorted(found)) or '无'}\n\n{body}\n", encoding="utf-8")
                    rep_exported += 1
            rows.append({
                "topic_hash": th, "date": pt[:10], "parsed_time": pt, "session_bucket": sb,
                "next_open_trade_date": eff_d, "author": author, "has_image": bool(ocrs),
                "img_count": len(ocrs), "file_names": ",".join(fnames), "orig_len": len(body),
                "ocr_chars": len(ocr_txt), "category": cat, "sentiment": sent,
                "tickers": ",".join(sorted(found)), "ticker_names": ",".join(found[k] for k in sorted(found)),
                "needs_ai_refine": needs_ai, "ai_refined": bool(ai), "is_text_report": is_rep,
                "orig_text": body[:4000], "ocr_text": ocr_txt[:6000], "clean_text": clean_txt[:6000],
            })
    unmatched_ocr = len(ocr_by_h)
    for th, ocrs in ocr_by_h.items():
        pt = str(ocrs[0].get("parsed_time") or "")
        if len(pt) < 16 or th in seen_h: continue
        seen_h.add(th)
        ocr_txt = "\n\n".join(x.get("ocr_text") or "" for x in ocrs if x.get("ocr_text")).strip()
        head = str(ocrs[0].get("text_head") or "")
        ai = ai_by_h.get(th) or {}
        clean_txt = str(ai.get("clean_text") or "").strip()
        full = f"{head}\n{clean_txt or ocr_txt}".strip()
        cat = ai.get("category") or next((c for c, rx in CAT_RULES if re.search(rx, full)), "一般快讯")
        sent = ai.get("sentiment") or ("risk_alert" if cat == "避雷风险" else ("bullish" if re.search(r"涨价|缺货|大单|放量|强call|增持|买入|突破|超预期", full) else "neutral"))
        found = extract_tickers(f"{head}\n{ocr_txt}\n{clean_txt}", name_map, name_set)
        sb, eff_d = map_pit_date(pt, cal)
        rows.append({
            "topic_hash": th, "date": pt[:10], "parsed_time": pt, "session_bucket": sb,
            "next_open_trade_date": eff_d, "author": str(ocrs[0].get("author") or ""), "has_image": True,
            "img_count": len(ocrs), "file_names": "", "orig_len": len(head),
            "ocr_chars": len(ocr_txt), "category": cat, "sentiment": sent,
            "tickers": ",".join(sorted(found)), "ticker_names": ",".join(found[k] for k in sorted(found)),
            "needs_ai_refine": is_messy_ocr(ocr_txt), "ai_refined": bool(ai), "is_text_report": False,
            "orig_text": head[:1000], "ocr_text": ocr_txt[:6000], "clean_text": clean_txt[:6000],
        })
    tbl = pa.Table.from_pylist(rows)
    pq.write_table(tbl, OUT_PQ, compression="zstd")
    n_img = sum(1 for r in rows if r["has_image"])
    n_ai = sum(1 for r in rows if r["ai_refined"])
    n_need = sum(1 for r in rows if r["needs_ai_refine"])
    n_tk = sum(1 for r in rows if r["tickers"])
    print(f"[PIT_BUILD_OK] rows={len(rows)} img_posts={n_img} matched_ocr={matched_ocr} unmatched_ocr={unmatched_ocr} ai_refined={n_ai}/{n_need} with_tickers={n_tk} new_reports_md={rep_exported} size={OUT_PQ.stat().st_size/1024/1024:.2f}MB elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    build()
