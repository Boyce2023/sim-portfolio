#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Standardized A-share sector review pipeline (Buwen v4 permanent CLI, 2026-12-22).
Subcommands:
  run         : 5-source zero-miss harvest + LOO 215-pool market-neutral excess-beta screen + 3-tier split + full pack JSON.
  gate        : Pre-delivery hard verification gate (HTML cleanliness, no-loss-filter, excess-beta, HK/overseas, THS<=35).
  sync-feishu : Unified Dual-Guard Feishu header (with bg5 youzi highlight) + 5-col/4-col rich table append.
"""
from __future__ import annotations
import argparse, json, re, sqlite3, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(REPO / "sim-portfolio/scripts"))
import feishu_l3_dual_track_sync as fds

L3_PATH = REPO / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
MM_PATH = REPO / "sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet"
YM_PATH = REPO / "sim-portfolio/data/mainline_master/stock_youzi_catalyst_memory_latest.parquet"
DRV_PATH = REPO / "sim-portfolio/data/mainline_master/stock_microcap_vs_sector_driver_latest.parquet"
PARK_PATH = REPO / "sim-portfolio/data/mainline_master/l3_review_parking_lot.json"
DAILY_PATH = REPO / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
FUND_PATH = REPO / "sim-portfolio/data/a_fundamentals_pit_2015_2026.parquet"
TS_PATH = REPO / "sim-portfolio/data/a_three_statements_pit_2015_2026.parquet"
CB_PATH = REPO / "sim-portfolio/data/a_concept_business_pit.parquet"

CONSUMER_WAVES = [("2026-06-25", "2026-08-10"), ("2026-08-24", "2026-09-08"), ("2026-10-27", "LATEST")]
BANNED_PROSE = ["落盘","冒烟","排雷","体检","病历本","墓碑","核按钮","接飞刀","底座","底盘","承重墙","全链路","闭环","抓手","赋能","本席","全席","活口","暗病","挤牙膏","端上桌","雷区","压舱石","硬骨头","—","——","！"]
FORBIDDEN_LOSS_PAT = re.compile(r"(?<!零)(因连亏剔除|因亏损剔除|亏损屏蔽|连亏屏蔽|微亏剔除|负毛利剔除|因业绩差剔除)")


def _load_l3():
    raw = json.loads(L3_PATH.read_text(encoding="utf-8"))
    l3_map, code_to_l3 = {}, {}
    for l1, segs in raw["l1_segments"].items():
        for s in segs:
            k = f"{l1}/{s['seg']}"
            l3_map[k] = list(s["codes"])
            for c in s["codes"]:
                code_to_l3.setdefault(c, []).append(k)
    return raw, l3_map, code_to_l3


def _feishu_seg_info(doc_id: str, seg: str):
    if not doc_id:
        return [], ""
    blks = fds.fetch_all_blocks(doc_id)
    by = {b["block_id"]: b for b in blks}
    tgt = next((b for b in blks if b.get("block_type") == 12 and fds.get_txt(b).strip().startswith(seg)), None)
    if not tgt:
        return [], ""
    tbl_names, blues = [], [fds.get_txt(tgt)]
    def walk(cid):
        cb = by.get(cid)
        if not cb: return
        bt = cb.get("block_type")
        if bt == 31:
            cn = cb["table"]["property"]["column_size"]
            cells = cb["table"]["cells"]
            for i in range(cn, len(cells), cn):
                tx = "".join(fds.get_txt(by.get(x, {})) for x in by[cells[i]].get("children", [])).strip()
                if tx:
                    nm = re.sub(r"^\d+\.\s*", "", tx.splitlines()[0])
                    tbl_names.append(re.sub(r"(300|301|688|北)$", "", nm).strip())
        else:
            els = fds.get_els(cb)
            if any((e.get("text_run") or {}).get("text_element_style", {}).get("text_color") in (4, 5) for e in els):
                blues.append(fds.get_txt(cb))
        for ch in cb.get("children", []): walk(ch)
    for ch in tgt.get("children", []): walk(ch)
    return tbl_names, "\n".join(blues)


def _harvest_candidates(seg: str, sw_kws: list[str], zt_kws: list[str], doc_id: str, min_zt: int, mode: str):
    _, l3_map, code_to_l3 = _load_l3()
    target_key = next((k for k in l3_map if k.endswith(f"/{seg}") or k == seg), None)
    mm = pd.read_parquet(MM_PATH)
    mm["code6"] = mm["code6"].astype(str).str.zfill(6)
    mm_idx = mm.set_index("code6")
    ym = pd.read_parquet(YM_PATH)
    ym["code6"] = ym["code6"].astype(str).str.zfill(6)
    ym_idx = ym.set_index("code6")
    name_to_code = {re.sub(r"\s+", "", str(n)): c for c, n in zip(mm["code6"], mm["name"])}

    sources = {}
    def add(c, tag):
        c = str(c).zfill(6)
        if not re.match(r"^(00|30|60|68)\d{4}$", c): return
        if c in mm_idx.index and bool(mm_idx.loc[c, "is_st"]): return
        nm = str(mm_idx.loc[c, "name"]) if c in mm_idx.index else ""
        if "ST" in nm.upper() or "退" in nm: return
        sources.setdefault(c, set()).add(tag)

    # Source 1: Existing L3 pool
    for c in (l3_map.get(target_key, []) if target_key else []):
        add(c, "1_L3")
    # Source 2: Live Feishu table
    feishu_names, blue_blob = _feishu_seg_info(doc_id, seg)
    for fn in feishu_names:
        c = name_to_code.get(re.sub(r"\s+", "", fn))
        if c: add(c, "2_FEISHU")
    # Source 3: Parking lot hits
    if PARK_PATH.exists():
        for it in json.loads(PARK_PATH.read_text(encoding="utf-8")).get("items", []):
            if it.get("suggested_target_seg") == seg or it.get("source_seg") == seg:
                add(it.get("code", ""), "3_PARK")
    # Source 4: Shenwan 2021 L2/L3 full non-ST sweep (ZERO MISS!)
    if sw_kws:
        pat = "|".join(re.escape(k) for k in sw_kws if k)
        sw_mask = mm["sw2_2021"].fillna("").str.contains(pat) | mm["sw3_2021"].fillna("").str.contains(pat)
        for c in mm.loc[sw_mask, "code6"]:
            add(c, "4_SW")
    # Source 5: 2y ZT youzi catalyst memory sweep (ZERO MISS!)
    if zt_kws:
        zpat = "|".join(re.escape(k) for k in zt_kws if k)
        z_mask = (ym["zt_cnt_2y"].fillna(0) >= min_zt) & (
            ym["all_catalyst_tags_2y"].fillna("").str.contains(zpat)
            | ym["latest_plate_name"].fillna("").str.contains(zpat)
            | ym["latest_reason_snippet"].fillna("").str.contains(zpat)
        )
        for c in ym.loc[z_mask, "code6"]:
            add(c, "5_ZT")

    # Catch-up mode: strictly filter out any stock already mentioned in live Feishu blue notes
    if mode == "catchup" and blue_blob:
        filtered = {}
        for c, st in sources.items():
            nm = re.sub(r"\s+", "", str(mm_idx.loc[c, "name"])) if c in mm_idx.index else ""
            if nm and nm not in blue_blob:
                filtered[c] = st
        sources = filtered
    return target_key, l3_map, code_to_l3, mm_idx, ym_idx, sources, blue_blob


def cmd_run(args):
    sw_kws = [x.strip() for x in (args.sw or "").split(",") if x.strip()]
    zt_kws = [x.strip() for x in (args.zt_kw or "").split(",") if x.strip()]
    target_key, l3_map, code_to_l3, mm_idx, ym_idx, sources, _ = _harvest_candidates(
        args.seg, sw_kws, zt_kws, args.doc, args.min_zt, args.mode
    )
    codes = sorted(sources.keys())
    if not codes:
        print("NO_CANDIDATES_FOUND"); return 1

    # Load daily prices & compute market-neutral excess returns (STRICTLY remove market beta!)
    ad = pd.read_parquet(DAILY_PATH, columns=["ticker", "date", "high", "low", "close", "adj_close", "amount"])
    ad["c6"] = ad["ticker"].astype(str).str.extract(r"(\d{6})")[0]
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    dts = sorted(ad["ds"].unique())[-265:]
    ad = ad[ad["ds"].isin(dts)].copy()
    max_dt = dts[-1]
    px = ad.pivot_table(index="ds", columns="c6", values="adj_close").sort_index()
    ret = px.pct_change(fill_method=None).iloc[1:]
    ex = ret.sub(ret.mean(axis=1), axis=0)
    ex250, ex60 = ex.tail(250), ex.tail(60)

    # All 215 L3 excess benchmarks
    valid_pools = {k: [x for x in v if x in ex.columns] for k, v in l3_map.items()}
    valid_pools = {k: v for k, v in valid_pools.items() if len(v) >= 3}
    base250 = pd.DataFrame({k: ex250[v].mean(axis=1) for k, v in valid_pools.items()})
    base60 = pd.DataFrame({k: ex60[v].mean(axis=1) for k, v in valid_pools.items()})

    # Pure target benchmark (use existing L3 or SW-matched codes that have positive median corr)
    seed = [c for c in (l3_map.get(target_key, []) if target_key else codes) if c in ex.columns]
    if len(seed) < 3:
        seed = [c for c in codes if c in ex.columns]
    seed_ew60, seed_ew250 = ex60[seed].mean(axis=1), ex250[seed].mean(axis=1)
    # Remove obviously negative-corr outliers from pure benchmark before LOO scoring
    pure_seed = [c for c in seed if (ex60[c].corr(seed_ew60) > 0.15 and ex250[c].corr(seed_ew250) > 0.10)]
    if len(pure_seed) < 3:
        pure_seed = seed

    # Live Tencent quotes + financials + product mix + microcap driver
    quotes = {}
    for i in range(0, len(codes), 80):
        quotes.update(fds.fetch_tx_quotes(codes[i:i + 80]))
    drv = pd.read_parquet(DRV_PATH).set_index("code6") if DRV_PATH.exists() else pd.DataFrame()
    fund = pd.read_parquet(FUND_PATH, columns=["SECURITY_CODE", "REPORTDATE", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "XSMLL"])
    fund["c6"] = fund["SECURITY_CODE"].astype(str).str.zfill(6)
    fund = fund[fund["c6"].isin(codes)].copy()
    fund["rd"] = pd.to_datetime(fund["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fund = fund.sort_values(["c6", "rd"]).drop_duplicates(["c6", "rd"], keep="last")
    ts = pd.read_parquet(TS_PATH, columns=["code", "report_date", "DEDUCT_PARENT_NETPROFIT", "TOTAL_ASSETS", "TOTAL_LIABILITIES"])
    ts["c6"] = ts["code"].astype(str).str.zfill(6)
    ts = ts[ts["c6"].isin(codes)].copy()
    ts["rd"] = pd.to_datetime(ts["report_date"]).dt.strftime("%Y-%m-%d")
    ts = ts.sort_values(["c6", "rd"]).drop_duplicates(["c6", "rd"], keep="last")
    cb = pd.read_parquet(CB_PATH, columns=["code", "report_date", "item_name", "revenue_pct", "mainop_type"])
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[(cb["c6"].isin(codes)) & (cb["mainop_type"].astype(str) == "2")].copy()
    biz_map = {}
    for c, g in cb.groupby("c6"):
        g2 = g[g["report_date"] == g["report_date"].max()].sort_values("revenue_pct", ascending=False).head(3)
        biz_map[c] = "、".join(f"{r.item_name}{r.revenue_pct*100 if r.revenue_pct<=1.01 else r.revenue_pct:.1f}%" for _, r in g2.iterrows() if pd.notna(r.revenue_pct) and r.revenue_pct > 0.01)

    # ATR60 & 20d avg amt
    sub_d = ad[ad["c6"].isin(codes)].sort_values(["c6", "ds"]).copy()
    sub_d["pc"] = sub_d.groupby("c6")["close"].shift(1)
    sub_d["atr"] = np.maximum(sub_d["high"] - sub_d["low"], np.maximum((sub_d["high"] - sub_d["pc"]).abs(), (sub_d["low"] - sub_d["pc"]).abs())) / sub_d["pc"] * 100
    waves = [(a, max_dt if b == "LATEST" else b) for a, b in CONSUMER_WAVES]
    def wret(c, d0, d1):
        if c not in px.columns: return None
        s = px[c].dropna(); s0, s1 = s[s.index <= d0], s[s.index <= d1]
        return round((float(s1.iloc[-1]) / float(s0.iloc[-1]) - 1) * 100, 1) if len(s0) and len(s1) and s0.iloc[-1] > 0 else None

    tier_a, tier_b = [], []
    for c in codes:
        if c not in ex.columns: continue
        peers = [x for x in pure_seed if x != c]
        ex_t60 = round(float(ex60[c].corr(ex60[peers].mean(axis=1))), 3) if peers else 0.0
        ex_t250 = round(float(ex250[c].corr(ex250[peers].mean(axis=1))), 3) if peers else 0.0
        s250, s60 = base250.corrwith(ex250[c]).dropna(), base60.corrwith(ex60[c]).dropna()
        for k, v in valid_pools.items():
            if c in v and len(v) >= 4:
                p2 = [x for x in v if x != c]
                s250[k], s60[k] = ex250[p2].mean(axis=1).corr(ex250[c]), ex60[p2].mean(axis=1).corr(ex60[c])
        r250, r60 = s250.sort_values(ascending=False), s60.sort_values(ascending=False)
        top250 = (r250.index[0].split("/")[-1], round(float(r250.iloc[0]), 3))
        top60 = (r60.index[0].split("/")[-1], round(float(r60.iloc[0]), 3))
        nm = str(quotes.get(c, {}).get("name") or (mm_idx.loc[c, "name"] if c in mm_idx.index else c)).replace(" ", "")
        mcap = round(float(quotes.get(c, {}).get("mcap") or 0), 1)
        sd = sub_d[sub_d["c6"] == c]
        amt20 = round(float(sd["amount"].tail(20).mean()) / 1e8, 2) if len(sd) >= 5 else None
        atr60 = round(float(sd["atr"].tail(60).mean()), 1) if len(sd) >= 20 else None
        ym_r = ym_idx.loc[c] if c in ym_idx.index else None
        zt2y = int(ym_r["zt_cnt_2y"]) if ym_r is not None and pd.notna(ym_r["zt_cnt_2y"]) else 0
        mb2y = int(ym_r["max_board_2y"]) if ym_r is not None and pd.notna(ym_r["max_board_2y"]) else 0
        rsn = str(ym_r["latest_reason_snippet"])[:70] if ym_r is not None and pd.notna(ym_r["latest_reason_snippet"]) else ""
        ws = [wret(c, a, b) for a, b in waves]
        wavg = round(float(np.mean([x for x in ws if x is not None])), 1) if any(x is not None for x in ws) else None
        def gfin(rd):
            fr, tr = fund[(fund["c6"] == c) & (fund["rd"] == rd)], ts[(ts["c6"] == c) & (ts["rd"] == rd)]
            rev = round(float(fr.iloc[-1]["TOTAL_OPERATE_INCOME"]) / 1e8, 2) if len(fr) and pd.notna(fr.iloc[-1]["TOTAL_OPERATE_INCOME"]) else None
            np_ = round(float(fr.iloc[-1]["PARENT_NETPROFIT"]) / 1e8, 2) if len(fr) and pd.notna(fr.iloc[-1]["PARENT_NETPROFIT"]) else None
            gm = round(float(fr.iloc[-1]["XSMLL"]), 1) if len(fr) and pd.notna(fr.iloc[-1]["XSMLL"]) else None
            ded = round(float(tr.iloc[-1]["DEDUCT_PARENT_NETPROFIT"]) / 1e8, 2) if len(tr) and pd.notna(tr.iloc[-1]["DEDUCT_PARENT_NETPROFIT"]) else None
            debt = round(float(tr.iloc[-1]["TOTAL_LIABILITIES"]) / float(tr.iloc[-1]["TOTAL_ASSETS"]) * 100, 1) if len(tr) and pd.notna(tr.iloc[-1]["TOTAL_ASSETS"]) and float(tr.iloc[-1]["TOTAL_ASSETS"]) > 0 and pd.notna(tr.iloc[-1]["TOTAL_LIABILITIES"]) else None
            return {"rev": rev, "np": np_, "ded": ded, "gm": gm, "debt": debt}
        f25, f26 = gfin("2025-12-31"), gfin("2026-09-30")
        r25q3 = fund[(fund["c6"] == c) & (fund["rd"] == "2025-09-30")]
        f26["yoy"] = round((f26["rev"] / (float(r25q3.iloc[-1]["TOTAL_OPERATE_INCOME"]) / 1e8) - 1) * 100, 1) if f26["rev"] and len(r25q3) and pd.notna(r25q3.iloc[-1]["TOTAL_OPERATE_INCOME"]) and float(r25q3.iloc[-1]["TOTAL_OPERATE_INCOME"]) > 0 else None
        rec = {
            "code": c, "name": nm, "mcap": mcap, "amt20": amt20, "atr60": atr60,
            "sources": sorted(sources[c]), "cur_l3": code_to_l3.get(c, ["池外"]),
            "sw": f"{mm_idx.loc[c,'sw2_2021']}/{mm_idx.loc[c,'sw3_2021']}" if c in mm_idx.index else "",
            "ex_tgt": [ex_t60, ex_t250], "top60": top60, "top250": top250,
            "waves": ws, "wave_avg": wavg, "zt_2y": zt2y, "max_bd_2y": mb2y, "last_rsn": rsn,
            "biz": biz_map.get(c, ""), "f25": f25, "f26": f26,
        }
        # Strict market-neutral tiering (ZERO loss-based exclusion!)
        hijacked = (top60[0] != args.seg and top60[1] - ex_t60 >= 0.15 and ex_t60 < 0.25) or (ex_t60 < 0.0)
        core_pass = (not hijacked) and (ex_t60 >= 0.25 or ex_t250 >= 0.22)
        if core_pass:
            rec["tier"] = "A_CORE"
            tier_a.append(rec)
        else:
            rec["tier"] = "B_CROSS_OR_LOW_EXCORR"
            tier_b.append(rec)

    tier_a.sort(key=lambda x: -(x["wave_avg"] if x["wave_avg"] is not None else -999))
    tier_b.sort(key=lambda x: (-x["zt_2y"], x["ex_tgt"][0]))
    bench_w = [round(float(np.mean([r["waves"][i] for r in tier_a if r["waves"][i] is not None])), 1) if tier_a else None for i in range(3)]
    out = {
        "as_of": max_dt, "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seg": args.seg, "target_key": target_key, "mode": args.mode,
        "waves_cal": waves, "tier_a_bench_waves": bench_w,
        "counts": {"harvested": len(codes), "tier_a": len(tier_a), "tier_b": len(tier_b)},
        "tier_a": tier_a, "tier_b": tier_b,
    }
    out_path = Path(args.out or f"/tmp/sector_pack_{args.seg}.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== SECTOR STANDARD PIPELINE v4 | {args.seg} | as_of={max_dt} ===")
    print(f"Harvested={len(codes)} | Tier-A Core={len(tier_a)} | Tier-B Pruned={len(tier_b)} | Bench3W={bench_w} | Saved={out_path}")
    print("\n--- TIER A (PURE CORE, sorted by 3W avg, MAX 35 FOR THS) ---")
    for i, r in enumerate(tier_a, 1):
        print(f"  {i:2d}. {r['code']} {r['name']:5s} {r['mcap']:4.0f}亿 | 3W={r['waves']}({r['wave_avg']}) | ex={r['ex_tgt']} | zt={r['zt_2y']:2d}/{r['max_bd_2y']} | src={','.join(r['sources'])} | cur={r['cur_l3'][0].split('/')[-1]}")
    print("\n--- TIER B (CROSS-SECTOR / LOW EXCESS CORR, NOT FOR THS) ---")
    for r in tier_b[:25]:
        print(f"  [B] {r['code']} {r['name']:5s} {r['mcap']:4.0f}亿 | ex={r['ex_tgt']} | top60={r['top60']} top250={r['top250']} | zt={r['zt_2y']:2d}/{r['max_bd_2y']} | src={','.join(r['sources'])}")
    return 0


def cmd_gate(args):
    errs = []
    pack_p = Path(args.pack)
    if not pack_p.exists():
        errs.append(f"MISSING_PACK: {pack_p}")
    else:
        pk = json.loads(pack_p.read_text(encoding="utf-8"))
        if pk.get("counts", {}).get("harvested", 0) == 0:
            errs.append("EMPTY_HARVEST")
        if not pk.get("tier_a_bench_waves"):
            errs.append("MISSING_BENCH_WAVES")
    html_p = Path(args.html)
    if not html_p.exists():
        errs.append(f"MISSING_HTML: {html_p}")
    else:
        ht = html_p.read_text(encoding="utf-8")
        hits = [w for w in BANNED_PROSE if w in ht]
        if hits:
            errs.append(f"BANNED_WORDS_IN_HTML: {hits}")
        if FORBIDDEN_LOSS_PAT.search(ht):
            errs.append("FORBIDDEN_LOSS_FILTER_TEXT_IN_HTML")
        if "去大盘超额相关" not in ht and "excess" not in ht.lower():
            errs.append("MISSING_MARKET_NEUTRAL_EXCESS_CORR_IN_HTML")
        # Mandatory Antigravity transparent 7-col Tailwind template lock (2026-12-23 fix)
        for req_tok in ("tailwindcss.min.js", "bg-transparent", "var(--foreground)", "sticky-col", "tab-btn"):
            if req_tok not in ht:
                errs.append(f"MISSING_STANDARD_HTML_TEMPLATE_TOKEN:{req_tok}")
        for bad_bg in ("#0d1117", "#161b22", "background:#000", "background:#111", "background: #000", "background: #111"):
            if bad_bg in ht.lower():
                errs.append(f"FORBIDDEN_HARDCODED_DARK_BG:{bad_bg}")
        th_cnt = len(re.findall(r"<th\b", ht, re.I))
        if th_cnt != 7:
            errs.append(f"HTML_THEAD_COL_COUNT_NOT_7:got={th_cnt}")
        if "25 全年" not in ht and "25全年" not in ht:
            errs.append("MISSING_FY25_COL_IN_HTML")
        if "<!-- SECTOR_HTML_TEMPLATE_V4 -->" not in ht:
            errs.append("NOT_RENDERED_BY_TEMPLATE_V4")
    if args.ths_count <= 0 or args.ths_count > 35:
        errs.append(f"THS_COUNT_OUT_OF_RANGE: {args.ths_count} (must be 1..35)")
    if not args.hk_checked or not args.hk_checked.strip():
        errs.append("MISSING_HK_OVERSEAS_CHECK")
    if errs:
        print("DELIVER_GATE FAIL:", json.dumps(errs, ensure_ascii=False))
        return 1
    print(f"DELIVER_GATE PASS: pack={pack_p.name} html={html_p.name} ths={args.ths_count}/<=35 hk='{args.hk_checked}'")
    return 0


def cmd_sync_feishu(args):
    """Unified Dual-Guard Feishu sync from JSON spec: headers (with bg5) + 4/5-col rich table append."""
    sys.path.insert(0, str(REPO / "research/themes/master_reorg_20261222"))
    import sync_batch1_feishu_tables as sb
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    for item in spec.get("headers", []):
        doc_id, bid = item["doc_id"], item["bid"]
        blks_b = fds.fetch_all_blocks(doc_id)
        by_b = {b["block_id"]: b for b in blks_b}
        locks = [c for c in by_b[doc_id]["children"] if c != bid and by_b[c]["block_type"] == 12]
        before = fds.snapshot_dual_guard(blks_b, scoped_parent_ids=[bid], lock_header_ids=locks)
        els = []
        for seg_run in item["runs"]:
            st = {}
            if seg_run.get("bold"): st["bold"] = True
            if seg_run.get("bg") is not None: st["background_color"] = seg_run["bg"]
            els.append({"text_run": {"content": seg_run["text"], "text_element_style": st}})
        res = fds.fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}", {"update_text_elements": {"elements": els}}, method="PATCH")
        assert res.get("code") == 0, res
        fds.fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}", {"update_text_style": {"style": {"folded": True}, "fields": [3]}}, method="PATCH")
        time.sleep(0.3)
        after = fds.snapshot_dual_guard(fds.fetch_all_blocks(doc_id), scoped_parent_ids=[bid], lock_header_ids=locks)
        fds.assert_dual_guard(before, after)
        print(f"SYNC_HDR OK {bid} | blue={len(after['blue_ids'])} | cmts={len(after.get('cmts',[]))}")
    for tbl in spec.get("tables", []):
        rows_p = [sb.r5(r["name"], r["sub"], r["c1"], r["c2"], r["c3"], r["c4"]) for r in tbl.get("rows_5col", [])]
        sb.patch_table(tbl["doc_id"], tbl["bid"], tbl.get("remove_names", []), tbl.get("insert_before_kw"), rows_p)
    return 0


HTML_TEMPLATE_V4 = """<!DOCTYPE html>
<!-- SECTOR_HTML_TEMPLATE_V4 -->
<html>
<head>
<title>__TITLE__</title>
<meta charset="utf-8" />
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
<style>
  .tbl-wrap::-webkit-scrollbar { height: 8px; }
  .tbl-wrap::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
  .sticky-col { position: sticky; left: 0; background: var(--background); z-index: 10; border-right: 1px solid var(--border); }
  thead .sticky-col { z-index: 20; background: var(--card); }
  .hi-y { color: #d97706; font-weight: 600; } .hi-b { color: #2563eb; font-weight: 500; }
  @media (prefers-color-scheme: dark) { .hi-y { color: #fcd34d; } .hi-b { color: #60a5fa; } }
  .tab-btn { padding: 4px 12px; border: 1px solid var(--border); border-radius: 4px; cursor: pointer; font-size: 13px; }
  .tab-btn.active { background: #d97706; color: #fff; border-color: #d97706; font-weight: 600; }
</style>
</head>
<body class="bg-transparent text-[var(--foreground)] antialiased p-0 m-0 text-[14px] leading-relaxed">
<div class="py-1 space-y-2 min-w-0">
  <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">
    <div class="flex flex-wrap items-center gap-3">
      <span class="font-semibold">__HEADING__</span>
      <span class="hi-y">__LEGEND_Y__</span><span class="hi-b">__LEGEND_B__</span>
    </div>
    <div class="flex items-center gap-1.5" id="tabs"></div>
  </div>
  <div class="text-[12px] text-[var(--muted-foreground)]">__SUBTITLE__</div>
  <div class="tbl-wrap w-full overflow-x-auto border border-[var(--card-border)] rounded">
    <table class="min-w-[1820px] w-full border-collapse text-left">
      <thead class="bg-[var(--card)] text-[var(--muted-foreground)] border-b border-[var(--card-border)]">
        <tr><th class="sticky-col px-3 py-2.5 w-[165px] font-semibold">代码与实时总市值</th><th class="px-3 py-2.5 w-[175px] font-semibold">定位与资金性格</th><th class="px-3 py-2.5 w-[245px] font-semibold">真实主营与业务结构</th><th class="px-3 py-2.5 w-[255px] font-semibold">近 6 月日线、日成交与摸板反杀</th><th class="px-3 py-2.5 w-[310px] font-semibold">板块三波、去大盘超额相关与留存率</th><th class="px-3 py-2.5 w-[255px] font-semibold">26Q3 财报、营收增速与毛利</th><th class="px-3 py-2.5 w-[225px] font-semibold">25 全年体量与来源</th></tr>
      </thead>
      <tbody id="tbody" class="divide-y divide-[var(--card-border)]"></tbody>
    </table>
  </div>
</div>
<script>
const GROUPS = __GROUPS_JSON__;
const TABS = __TABS_JSON__;
const mkH = (t, c) => `<tr><td colspan="7" class="px-3 py-2 font-semibold ${c}">${t}</td></tr>`;
const mkR = r => `<tr class="hover:bg-[var(--card)] align-top">${r.map((c,i)=>`<td class="${i===0?'sticky-col font-medium':''} px-3 py-2.5 leading-relaxed">${c}</td>`).join("")}</tr>`;
document.getElementById("tabs").innerHTML = TABS.map((t,i)=>`<button id="btn-${t.id}" class="tab-btn ${i===0?'active':''}" onclick="render('${t.id}')">${t.label}</button>`).join("");
function render(mode) {
  TABS.forEach(t => document.getElementById('btn-'+t.id).classList.toggle('active', t.id===mode));
  const tb = TABS.find(t => t.id === mode) || TABS[0];
  document.getElementById("tbody").innerHTML = tb.groups.map(gid => {
    const g = GROUPS[gid]; return g ? mkH(g.banner, g.color) + g.rows.map(mkR).join("") : "";
  }).join("");
}
render(TABS[0].id);
</script>
</body>
</html>"""


def cmd_render_html(args):
    """Render standardized 7-column Antigravity transparent Tailwind HTML from JSON spec."""
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    for gid, g in spec["groups"].items():
        for row in g["rows"]:
            assert len(row) == 7, f"Group {gid} row has {len(row)} cols (must be 7)"
    out_html = (HTML_TEMPLATE_V4
        .replace("__TITLE__", spec["title"])
        .replace("__HEADING__", spec["heading"])
        .replace("__LEGEND_Y__", spec.get("legend_y", "黄字：核心白马或高成交妖股"))
        .replace("__LEGEND_B__", spec.get("legend_b", "蓝字：已踢跨界脱钩"))
        .replace("__SUBTITLE__", spec["subtitle"])
        .replace("__GROUPS_JSON__", json.dumps(spec["groups"], ensure_ascii=False))
        .replace("__TABS_JSON__", json.dumps(spec["tabs"], ensure_ascii=False)))
    Path(args.out).write_text(out_html, encoding="utf-8")
    print(f"RENDER_HTML OK: {args.out} ({len(out_html)} bytes, groups={len(spec['groups'])}, tabs={len(spec['tabs'])})")
    return 0



def cmd_upgrade_table(args):
    """Upgrade a sector Feishu bullet table in-place to the standardized 5-col rich table from a render-html JSON spec (Dual-Guard protected)."""
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    doc, bid = args.doc, args.bid
    include_groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    strip_html = lambda s: re.sub(r"<[^>]+>", "", s).strip()
    R = fds.R
    hdr = [
        [[R("标的与市值", bold=True)]], [[R("归类与联动", bold=True)]],
        [[R("主业与核心壁垒", bold=True)]], [[R("行情波段与活跃度", bold=True)]],
        [[R("财报体量与来源", bold=True)]],
    ]
    rows = [hdr]
    idx = 0
    for gid in include_groups:
        g = spec["groups"].get(gid)
        if not g: continue
        for r in g["rows"]:
            idx += 1
            parts = r[0].split("<br>")
            nm = strip_html(parts[0])
            sub = strip_html(parts[1]) if len(parts) > 1 else ""
            m_atr = re.search(r"日波幅\s*([0-9.]+%)", r[4] + " " + r[3])
            if m_atr and "波幅" not in sub:
                sub = f"{sub} · 波幅{m_atr.group(1)}"
            c1 = strip_html(r[1])
            c2 = strip_html(r[2])
            c3 = f"{strip_html(r[4])}；{strip_html(r[3])}"
            c4 = f"{strip_html(r[5])}；{strip_html(r[6])}"
            rows.append([
                [[R(f"{idx}. {nm}"), R("\n", color=7), R(sub, color=7)]],
                [[R(c1)]], [[R(c2)]], [[R(c3)]], [[R(c4)]],
            ])
    blks_b = fds.fetch_all_blocks(doc)
    by_b = {b["block_id"]: b for b in blks_b}
    locks = [c for c in by_b[doc]["children"] if c != bid and by_b[c]["block_type"] == 12]
    before = fds.snapshot_dual_guard(blks_b, scoped_parent_ids=[bid], lock_header_ids=locks)
    kids = by_b[bid].get("children", [])
    ti = next((i for i, ch in enumerate(kids) if by_b[ch]["block_type"] == 31), None)
    assert ti is not None, f"No table under {bid}"
    old_rn = by_b[kids[ti]]["table"]["property"]["row_size"]
    old_cn = by_b[kids[ti]]["table"]["property"]["column_size"]
    desc, cnt, ncids = [], [0], []
    def nid():
        cnt[0] += 1; return f"utb_{cnt[0]}"
    t_id = nid()
    col_w = [160, 180, 420, 420, 420]
    desc.append({"block_id": t_id, "block_type": 31, "table": {"property": {"row_size": len(rows), "column_size": 5, "header_row": True, "column_width": col_w}}, "children": ncids})
    by_n = {t_id: desc[0]}
    for row in rows:
        for paras in row:
            cid = nid(); ncids.append(cid); pids = []
            for p_els in paras:
                pid = nid(); pids.append(pid)
                by_n[pid] = {"block_id": pid, "block_type": 2, "text": {"elements": p_els, "style": {}}}
            by_n[cid] = {"block_id": cid, "block_type": 32, "table_cell": {}, "children": pids}
    ordered = [by_n[t_id]]
    for cid in ncids:
        ordered.append(by_n[cid])
        for pid in by_n[cid]["children"]: ordered.append(by_n[pid])
    res = fds.fw.api(f"/docx/v1/documents/{doc}/blocks/{bid}/descendant", {"children_id": [t_id], "index": ti + 1, "descendants": ordered})
    assert res.get("code") == 0, res
    res_d = fds.fw.api(f"/docx/v1/documents/{doc}/blocks/{bid}/children/batch_delete", {"start_index": ti, "end_index": ti + 1}, method="DELETE")
    assert res_d.get("code") == 0, res_d
    fds.fw.api(f"/docx/v1/documents/{doc}/blocks/{bid}", {"update_text_style": {"style": {"folded": True}, "fields": [3]}}, method="PATCH")
    time.sleep(0.35)
    blks_a = fds.fetch_all_blocks(doc)
    after = fds.snapshot_dual_guard(blks_a, scoped_parent_ids=[bid], lock_header_ids=locks)
    fds.assert_dual_guard(before, after)
    print(f"UPGRADE_TABLE_5COL OK {bid} | {old_rn}x{old_cn} -> {len(rows)}x5 | blue={len(after['blue_ids'])} | locked_ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Standardized A-share Sector Review Pipeline (v4)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("run")
    p1.add_argument("--seg", required=True)
    p1.add_argument("--sw", default="", help="Comma-separated Shenwan L2/L3 keywords")
    p1.add_argument("--zt-kw", default="", help="Comma-separated 2y ZT catalyst keywords")
    p1.add_argument("--doc", default="", help="Feishu doc_id for live table + blue-note dedup")
    p1.add_argument("--min-zt", type=int, default=6)
    p1.add_argument("--mode", choices=["full", "catchup"], default="full")
    p1.add_argument("--out", default="")
    p1.set_defaults(fn=cmd_run)
    p2 = sub.add_parser("gate")
    p2.add_argument("--pack", required=True)
    p2.add_argument("--html", required=True)
    p2.add_argument("--ths-count", type=int, required=True)
    p2.add_argument("--hk-checked", required=True)
    p2.set_defaults(fn=cmd_gate)
    p3 = sub.add_parser("sync-feishu")
    p3.add_argument("--spec", required=True)
    p3.set_defaults(fn=cmd_sync_feishu)
    p4 = sub.add_parser("render-html")
    p4.add_argument("--spec", required=True)
    p4.add_argument("--out", required=True)
    p4.set_defaults(fn=cmd_render_html)
    p5 = sub.add_parser("upgrade-table")
    p5.add_argument("--doc", required=True)
    p5.add_argument("--bid", required=True)
    p5.add_argument("--spec", required=True)
    p5.add_argument("--groups", default="c1,c2,hk")
    p5.set_defaults(fn=cmd_upgrade_table)
    args = ap.parse_args()
    raise SystemExit(args.fn(args))


if __name__ == "__main__":
    main()
