#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_youzi_catalyst_memory_pit.py — 全市场个股 5 年严格 PIT 游资涨停题材记忆库引擎。

上游（全部只读）：
  1. sim-portfolio/data/zt_micro_tape_5y_pit.db (?mode=ro)
  2. sim-portfolio/data/ths_limit_up_daily/*.json (增量兜底补齐)
产出（全部原子写入 sim-portfolio/data/mainline_master/）：
  1. stock_youzi_catalyst_memory_5y_pit.parquet  (每条涨停事件 + 截至当日严格 <=trade_date 的 2 年滚动画像)
  2. stock_youzi_catalyst_memory_latest.parquet  (全市场 5 年曾涨停个股截至最新交易日的记忆快照)
  3. stock_youzi_catalyst_memory_latest.json     (含按股票与按题材标签倒排索引，供 astock1/2 秒查)
"""
from __future__ import annotations
import argparse, collections, datetime, glob, json, os, re, sqlite3, sys, tempfile
from pathlib import Path
import pandas as pd

SIM_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = SIM_DIR / "data"
OUT_DIR = DATA_DIR / "mainline_master"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
THS_DIR = DATA_DIR / "ths_limit_up_daily"

OUT_5Y_PQ = OUT_DIR / "stock_youzi_catalyst_memory_5y_pit.parquet"
OUT_LATEST_PQ = OUT_DIR / "stock_youzi_catalyst_memory_latest.parquet"
OUT_LATEST_JSON = OUT_DIR / "stock_youzi_catalyst_memory_latest.json"

_NOISE_PAT = re.compile(r"[，。；：！？]|202\d年|\d+月\d+日|公告称|显示|预计")

def _parse_board_cnt(tag: str) -> int:
    s = str(tag or "").strip()
    if not s or "首板" in s:
        return 1
    for pat, idx in ((r"(\d+)\s*天\s*(\d+)\s*板", 2), (r"(\d+)\s*连板", 1), (r"(\d+)\s*板", 1)):
        m = re.search(pat, s)
        if m:
            return max(1, int(m.group(idx)))
    return 1

def parse_catalyst_tags(plate_name: str, reason_desc: str) -> list[str]:
    raw = str(reason_desc or "").strip()
    first_line = re.split(r"[\r\n]+", raw, maxsplit=1)[0].strip()
    if "；" in first_line:
        hdr = first_line.split("；", 1)[0].strip()
    elif ";" in first_line:
        hdr = first_line.split(";", 1)[0].strip()
    elif "。" in first_line and len(first_line.split("。", 1)[0]) <= 60:
        hdr = first_line.split("。", 1)[0].strip()
    elif "：" in first_line and len(first_line.split("：", 1)[0]) <= 40:
        hdr = first_line.split("：", 1)[0].strip()
    else:
        hdr = first_line
    hdr = re.sub(r"^\d+[\.、\)]\s*", "", hdr).strip()
    tags: list[str] = []
    if not (len(hdr) > 60 and "+" not in hdr):
        for p in re.split(r"[+＋、/]", hdr):
            p = re.sub(r"^[【\[]|[】\]]$", "", p.strip()).strip()
            if not p or _NOISE_PAT.search(p):
                continue
            m = re.match(r"^([^()（）]+)[(（]([^()（）]+)[)）]$", p)
            parts = (m.group(1).strip(), m.group(2).strip()) if m else (p,)
            for t in parts:
                if 1 <= len(t) <= 22 and not _NOISE_PAT.search(t) and t not in tags:
                    tags.append(t)
    if not tags:
        pl = str(plate_name or "").strip().split(",")[0].strip()
        if pl and pl != "其他":
            tags = [pl]
        else:
            tags = ["未分类催化"]
    return tags

def clean_primary_plate(plate_name: str, tags: list[str]) -> str:
    pl = str(plate_name or "").strip().split(",")[0].strip()
    if pl and pl != "其他":
        return pl
    return tags[0] if tags else "未分类催化"

def clean_snippet(reason_desc: str, max_len: int = 220) -> str:
    s = re.sub(r"\s+", " ", str(reason_desc or "")).strip()
    return s[:max_len]

def load_zt_events() -> list[dict]:
    con = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, "
        "continuous_plate_tag, board_count, open_board_count, plate_name, reason_desc "
        "FROM zt_micro_tape ORDER BY trade_date ASC, sec_code ASC"
    ).fetchall()
    con.close()
    events: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for r in rows:
        dt, c6 = str(r[0])[:10], str(r[1]).zfill(6)[:6]
        if (dt, c6) in seen:
            continue
        seen.add((dt, c6))
        events.append({
            "trade_date": dt, "code6": c6, "sec_name": str(r[2] or ""),
            "first_seal_time": str(r[3] or ""), "seal_amount": float(r[4] or 0.0),
            "continuous_plate_tag": str(r[5] or ""), "board_count": int(r[6] or 1),
            "open_board_count": -1 if r[7] is None else int(r[7]),
            "plate_name": str(r[8] or ""), "reason_desc": str(r[9] or ""),
            "source_origin": "zt_micro_tape",
        })
    if THS_DIR.is_dir():
        for fp in sorted(glob.glob(str(THS_DIR / "*.json"))):
            try:
                payload = json.load(open(fp, "r", encoding="utf-8"))
            except Exception:
                continue
            dt = str(payload.get("date", ""))[:10]
            if len(dt) != 10:
                continue
            for s in payload.get("stocks", []):
                c6 = str(s.get("code", "")).zfill(6)[:6]
                if not c6.isdigit() or (dt, c6) in seen:
                    continue
                seen.add((dt, c6))
                rt = str(s.get("reason_type", "")).strip()
                hd = str(s.get("high_days", "")).strip()
                fts = int(s.get("first_limit_up_time") or 0)
                fstr = datetime.datetime.fromtimestamp(fts).strftime("%H:%M:%S") if fts > 10**9 else ""
                oc = s.get("open_num")
                events.append({
                    "trade_date": dt, "code6": c6, "sec_name": str(s.get("name", "")),
                    "first_seal_time": fstr, "seal_amount": float(s.get("order_amount") or 0.0),
                    "continuous_plate_tag": hd, "board_count": _parse_board_cnt(hd),
                    "open_board_count": -1 if oc is None else int(oc),
                    "plate_name": rt.split("+")[0] if rt else "其他", "reason_desc": rt[:300],
                    "source_origin": "ths_limit_up_daily",
                })
    events.sort(key=lambda x: (x["trade_date"], x["code6"]))
    return events

def _calc_hhi(counter: dict[str, int]) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    return round(sum((v / tot) ** 2 for v in counter.values()), 4)

def _top_catalysts(win_events: list[dict], limit: int = 8) -> list[dict]:
    stats: dict[str, list] = {}
    for ev in win_events:
        for t in ev["_tags"]:
            st = stats.get(t)
            if st is None:
                stats[t] = [1, ev["board_count"], ev["trade_date"]]
            else:
                st[0] += 1
                if ev["board_count"] > st[1]:
                    st[1] = ev["board_count"]
                if ev["trade_date"] > st[2]:
                    st[2] = ev["trade_date"]
    ranked = sorted(stats.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[1][2]), reverse=False)
    ranked.sort(key=lambda kv: (kv[1][0], kv[1][1], kv[1][2]), reverse=True)
    return [{"tag": k, "zt_cnt": v[0], "max_board": v[1], "last_zt_date": v[2]} for k, v in ranked[:limit]]

def _summarize_window(win_events: list[dict]) -> dict:
    if not win_events:
        return {
            "zt_cnt": 0, "max_board": 0, "distinct_plate_cnt": 0,
            "distinct_primary_theme_cnt": 0, "distinct_catalyst_cnt": 0,
            "theme_concentration_hhi": 0.0, "catalyst_tag_hhi": 0.0,
            "is_multi_theme_switcher": False, "top_catalysts": [], "all_tags": [],
        }
    plate_cnt = collections.Counter()
    prim_cnt = collections.Counter()
    tag_cnt = collections.Counter()
    max_b = 0
    for ev in win_events:
        if ev["board_count"] > max_b:
            max_b = ev["board_count"]
        plate_cnt[ev["_primary_plate"]] += 1
        prim_cnt[ev["_primary_theme"]] += 1
        for t in ev["_tags"]:
            tag_cnt[t] += 1
    hhi = _calc_hhi(prim_cnt)
    zt_n = len(win_events)
    dist_prim = len(prim_cnt)
    is_sw = bool(zt_n >= 3 and dist_prim >= 3 and hhi <= 0.55)
    return {
        "zt_cnt": zt_n, "max_board": max_b, "distinct_plate_cnt": len(plate_cnt),
        "distinct_primary_theme_cnt": dist_prim, "distinct_catalyst_cnt": len(tag_cnt),
        "theme_concentration_hhi": hhi, "catalyst_tag_hhi": _calc_hhi(tag_cnt),
        "is_multi_theme_switcher": is_sw, "top_catalysts": _top_catalysts(win_events, 8),
        "all_tags": [k for k, _ in tag_cnt.most_common()],
    }

def _classify_archetype(zt_2y: int, dist_prim_2y: int, hhi_2y: float, is_sw: bool) -> str:
    if zt_2y == 0:
        return "DORMANT_OVER_2Y"
    if zt_2y <= 2:
        return "LOW_FREQ_ZT"
    if is_sw:
        return "MULTI_THEME_YOUZI_SHELL"
    if hhi_2y >= 0.65 or dist_prim_2y <= 1:
        return "PURE_SINGLE_THEME"
    return "DUAL_THEME_HYBRID"

def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".pq.tmp")
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def _atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def build_all() -> dict:
    events = load_zt_events()
    if not events:
        raise RuntimeError("No ZT events loaded from zt_micro_tape_5y_pit.db")
    as_of_date = events[-1]["trade_date"]
    as_of_dt = datetime.date.fromisoformat(as_of_date)

    by_code: dict[str, list[dict]] = collections.defaultdict(list)
    for ev in events:
        tags = parse_catalyst_tags(ev["plate_name"], ev["reason_desc"])
        ev["_tags"] = tags
        ev["_primary_plate"] = clean_primary_plate(ev["plate_name"], tags)
        ev["_primary_theme"] = tags[0]
        ev["_dt"] = datetime.date.fromisoformat(ev["trade_date"])
        by_code[ev["code6"]].append(ev)

    rows_5y: list[dict] = []
    rows_latest: list[dict] = []
    stocks_json: dict[str, dict] = {}
    cat_index: dict[str, list[dict]] = collections.defaultdict(list)

    for code6, evs in sorted(by_code.items()):
        is_20cm = code6.startswith(("300", "301", "688", "689"))
        win: collections.deque[dict] = collections.deque()
        prev_dt_str, prev_dt_obj = "", None
        for ev in evs:
            cur_dt = ev["_dt"]
            win.append(ev)
            while win and (cur_dt - win[0]["_dt"]).days > 730:
                win.popleft()
            sm = _summarize_window(list(win))
            d_prev = -1 if prev_dt_obj is None else (cur_dt - prev_dt_obj).days
            rows_5y.append({
                "trade_date": ev["trade_date"], "code6": code6, "sec_name": ev["sec_name"],
                "is_20cm": is_20cm, "plate_name": ev["plate_name"], "primary_plate": ev["_primary_plate"],
                "primary_theme": ev["_primary_theme"], "board_count": ev["board_count"],
                "continuous_plate_tag": ev["continuous_plate_tag"], "first_seal_time": ev["first_seal_time"],
                "seal_amount": ev["seal_amount"], "open_board_count": ev["open_board_count"],
                "catalyst_tags": "+".join(ev["_tags"]), "catalyst_tag_cnt": len(ev["_tags"]),
                "reason_snippet": clean_snippet(ev["reason_desc"]), "source_origin": ev["source_origin"],
                "zt_cnt_2y": sm["zt_cnt"], "max_board_2y": sm["max_board"],
                "distinct_plate_cnt_2y": sm["distinct_plate_cnt"],
                "distinct_primary_theme_cnt_2y": sm["distinct_primary_theme_cnt"],
                "distinct_catalyst_cnt_2y": sm["distinct_catalyst_cnt"],
                "theme_concentration_hhi": sm["theme_concentration_hhi"],
                "catalyst_tag_hhi_2y": sm["catalyst_tag_hhi"],
                "is_multi_theme_switcher": sm["is_multi_theme_switcher"],
                "prev_zt_date": prev_dt_str, "days_since_prev_zt": d_prev,
                "top_catalysts_json": json.dumps(sm["top_catalysts"], ensure_ascii=False),
            })
            prev_dt_str, prev_dt_obj = ev["trade_date"], cur_dt

        # Latest stock snapshot anchored strictly to global as_of_date
        ev_2y = [e for e in evs if (as_of_dt - e["_dt"]).days <= 730]
        ev_1y = [e for e in ev_2y if (as_of_dt - e["_dt"]).days <= 365]
        ev_90 = [e for e in ev_1y if (as_of_dt - e["_dt"]).days <= 90]
        sm2 = _summarize_window(ev_2y)
        sm5 = _summarize_window(evs)
        last_ev = evs[-1]
        d_last = (as_of_dt - last_ev["_dt"]).days
        arch = _classify_archetype(sm2["zt_cnt"], sm2["distinct_primary_theme_cnt"], sm2["theme_concentration_hhi"], sm2["is_multi_theme_switcher"])
        rec = {
            "as_of_date": as_of_date, "code6": code6, "sec_name": last_ev["sec_name"], "is_20cm": is_20cm,
            "zt_cnt_5y": len(evs), "zt_cnt_2y": sm2["zt_cnt"], "zt_cnt_1y": len(ev_1y), "zt_cnt_90d": len(ev_90),
            "max_board_5y": sm5["max_board"], "max_board_2y": sm2["max_board"],
            "distinct_plate_cnt_2y": sm2["distinct_plate_cnt"],
            "distinct_primary_theme_cnt_2y": sm2["distinct_primary_theme_cnt"],
            "distinct_catalyst_cnt_2y": sm2["distinct_catalyst_cnt"],
            "theme_concentration_hhi": sm2["theme_concentration_hhi"],
            "catalyst_tag_hhi_2y": sm2["catalyst_tag_hhi"],
            "is_multi_theme_switcher": sm2["is_multi_theme_switcher"], "memory_archetype": arch,
            "last_zt_date": last_ev["trade_date"], "days_since_last_zt": d_last,
            "latest_plate_name": last_ev["plate_name"], "latest_catalyst_tags": "+".join(last_ev["_tags"]),
            "latest_reason_snippet": clean_snippet(last_ev["reason_desc"]),
            "all_catalyst_tags_2y": "|".join(sm2["all_tags"]),
            "top_catalysts_json": json.dumps(sm2["top_catalysts"], ensure_ascii=False),
            "top_catalysts_5y_json": json.dumps(sm5["top_catalysts"], ensure_ascii=False),
        }
        rows_latest.append(rec)
        stocks_json[code6] = {
            "name": rec["sec_name"], "is_20cm": is_20cm, "zt_2y": rec["zt_cnt_2y"], "zt_5y": rec["zt_cnt_5y"],
            "max_b_2y": rec["max_board_2y"], "hhi": rec["theme_concentration_hhi"],
            "switcher": rec["is_multi_theme_switcher"], "archetype": arch,
            "last_zt": rec["last_zt_date"], "days_since": d_last,
            "latest_tags": rec["latest_catalyst_tags"], "top_2y": sm2["top_catalysts"][:5],
        }
        for item in sm2["top_catalysts"]:
            cat_index[item["tag"]].append({
                "code6": code6, "name": rec["sec_name"], "is_20cm": is_20cm,
                "tag_zt_2y": item["zt_cnt"], "tag_max_b": item["max_board"],
                "tag_last_dt": item["last_zt_date"], "hhi": rec["theme_concentration_hhi"],
                "switcher": rec["is_multi_theme_switcher"],
            })

    df_5y = pd.DataFrame(rows_5y).sort_values(["trade_date", "code6"], kind="mergesort").reset_index(drop=True)
    df_latest = pd.DataFrame(rows_latest).sort_values(["zt_cnt_2y", "zt_cnt_5y", "code6"], ascending=[False, False, True], kind="mergesort").reset_index(drop=True)

    sorted_cat_index = {}
    for tag, lst in cat_index.items():
        lst.sort(key=lambda x: (x["tag_zt_2y"], x["tag_max_b"], x["tag_last_dt"]), reverse=True)
        sorted_cat_index[tag] = lst[:40]

    arch_counts = df_latest["memory_archetype"].value_counts().to_dict()
    summary = {
        "schema_version": "youzi_catalyst_memory_v1_pit",
        "as_of_date": as_of_date,
        "built_at_cst": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "events_5y": int(len(df_5y)),
        "dates_5y": int(df_5y["trade_date"].nunique()),
        "codes_5y": int(len(df_latest)),
        "codes_active_2y": int((df_latest["zt_cnt_2y"] > 0).sum()),
        "multi_theme_switchers_2y": int(df_latest["is_multi_theme_switcher"].sum()),
        "distinct_tags_2y_index": int(len(sorted_cat_index)),
        "archetype_counts": {k: int(v) for k, v in arch_counts.items()},
    }
    _atomic_write_parquet(df_5y, OUT_5Y_PQ)
    _atomic_write_parquet(df_latest, OUT_LATEST_PQ)
    _atomic_write_json({"summary": summary, "stocks": stocks_json, "catalyst_index": sorted_cat_index}, OUT_LATEST_JSON)
    return summary

def verify_pit() -> None:
    df5 = pd.read_parquet(OUT_5Y_PQ)
    dfl = pd.read_parquet(OUT_LATEST_PQ)
    assert len(df5) > 100000, f"Unexpectedly small 5y table: {len(df5)}"
    assert df5.duplicated(["trade_date", "code6"]).sum() == 0, "Duplicate (trade_date, code6) found"
    assert dfl.duplicated(["code6"]).sum() == 0, "Duplicate code6 in latest"
    assert df5["catalyst_tags"].isna().sum() == 0 and (df5["catalyst_tags"] == "").sum() == 0, "Empty catalyst_tags"
    # Strict PIT leakage test: in top_catalysts_json, every last_zt_date MUST be <= trade_date
    bad_pit = 0
    for td, js in zip(df5["trade_date"].iloc[::50], df5["top_catalysts_json"].iloc[::50]):
        for it in json.loads(js):
            if it["last_zt_date"] > td:
                bad_pit += 1
    assert bad_pit == 0, f"PIT leakage detected: {bad_pit}"
    # Verify 002623 pre-Nov 10 had ZERO Hitcard/实控人变更/控制权变更 memory
    sub_2623 = df5[(df5["code6"] == "002623") & (df5["trade_date"] < "2026-11-10")]
    assert not sub_2623["top_catalysts_json"].str.contains("实控人变更|控制权变更").any(), "PIT leak on 002623!"
    print(f"[VERIFY_PIT PASS] rows_5y={len(df5):,} codes={len(dfl):,} max_dt={df5['trade_date'].max()} pit_leak=0")

def query_tag(kw: str, limit: int = 20) -> None:
    dfl = pd.read_parquet(OUT_LATEST_PQ)
    sub = dfl[dfl["all_catalyst_tags_2y"].str.contains(kw, case=False, na=False)].copy()
    kw_low = kw.lower()
    rows = []
    for _, r in sub.iterrows():
        t_cnt, t_maxb, t_last, matched = 0, 0, "", []
        for it in json.loads(r["top_catalysts_json"]):
            if kw_low in it["tag"].lower():
                t_cnt += int(it["zt_cnt"])
                t_maxb = max(t_maxb, int(it["max_board"]))
                t_last = max(t_last, str(it["last_zt_date"]))
                matched.append(f"{it['tag']}({it['zt_cnt']})")
        rows.append((t_cnt, t_maxb, t_last, int(r["zt_cnt_2y"]), r, "+".join(matched) or r["latest_catalyst_tags"]))
    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    as_of = dfl["as_of_date"].iloc[0] if len(dfl) else ""
    print(f"=== Catalyst Memory Query: '{kw}' (total_matched={len(rows)}, top={min(limit, len(rows))}, as_of={as_of}) ===")
    for t_cnt, t_maxb, t_last, _, r, mtags in rows[:limit]:
        print(f"  {r['code6']} {r['sec_name']:6s} | tag_zt={t_cnt:2d} tag_maxB={t_maxb} tag_last={t_last or r['last_zt_date']} | 20cm={int(r['is_20cm'])} zt2y={r['zt_cnt_2y']:2d} hhi={r['theme_concentration_hhi']:.2f} sw={int(r['is_multi_theme_switcher'])} | {mtags}")

def query_code(code6: str) -> None:
    c6 = str(code6).zfill(6)[:6]
    dfl = pd.read_parquet(OUT_LATEST_PQ)
    df5 = pd.read_parquet(OUT_5Y_PQ)
    r = dfl[dfl["code6"] == c6]
    if r.empty:
        print(f"{c6}: no ZT memory in 5y")
        return
    row = r.iloc[0]
    print(f"=== {c6} {row['sec_name']} (as_of={row['as_of_date']}) ===")
    print(f"  zt_5y={row['zt_cnt_5y']} zt_2y={row['zt_cnt_2y']} zt_1y={row['zt_cnt_1y']} maxB_2y={row['max_board_2y']} hhi={row['theme_concentration_hhi']:.3f} switcher={row['is_multi_theme_switcher']} archetype={row['memory_archetype']} days_since={row['days_since_last_zt']}")
    print(f"  top_2y={row['top_catalysts_json']}")
    hist = df5[df5["code6"] == c6].tail(8)
    for _, h in hist.iterrows():
        print(f"    {h['trade_date']} {h['continuous_plate_tag']:5s} [{h['catalyst_tags']}] {h['reason_snippet'][:80]}")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="Build 5y PIT + latest snapshot")
    ap.add_argument("--verify-pit", action="store_true", help="Run PIT integrity verification")
    ap.add_argument("--query-tag", type=str, default="", help="Query stocks by catalyst keyword (2y)")
    ap.add_argument("--query-code", type=str, default="", help="Inspect single stock catalyst memory")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    if args.query_tag:
        query_tag(args.query_tag, args.limit)
        return 0
    if args.query_code:
        query_code(args.query_code)
        return 0
    if args.build or not args.verify_pit:
        summary = build_all()
        print("[YOUZI_MEMORY_BUILT]", json.dumps(summary, ensure_ascii=False))
    if args.verify_pit or args.build:
        verify_pit()
    return 0

if __name__ == "__main__":
    sys.exit(main())
