#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unified local-parquet v4 A-share sector research engine (2026-12-23).
Subcommands: init-manifest | pack | hk-bench | verify-pack | quota-check
Strict rules: NEVER filter out loss-making non-ST A-shares; NEVER use yfinance for A-shares.
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys, urllib.request
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
LIB_DIR = REPO / "research/themes/sector_v4_library_20261223"
CACHE_DIR = LIB_DIR / "_cache"
sys.path.insert(0, str(REPO / "sim-portfolio/scripts"))
import feishu_l3_dual_track_sync as fds

L3_PATH = REPO / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
MM_PATH = REPO / "sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet"
YM_PATH = REPO / "sim-portfolio/data/mainline_master/stock_youzi_catalyst_memory_latest.parquet"
PARK_PATH = REPO / "sim-portfolio/data/mainline_master/l3_review_parking_lot.json"
DAILY_PATH = REPO / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
FUND_PATH = REPO / "sim-portfolio/data/a_fundamentals_pit_2015_2026.parquet"
TS_PATH = REPO / "sim-portfolio/data/a_three_statements_pit_2015_2026.parquet"
CB_PATH = REPO / "sim-portfolio/data/a_concept_business_pit.parquet"
FEISHU_STATE = REPO / "sim-portfolio/data/feishu_sector_playbook_state.json"
REORG_SPEC = REPO / "research/themes/master_reorg_20261222/l3_master_reorg_spec_20261222.json"

BANNED_PROSE = [
    "落盘","冒烟","排雷","体检","病历本","墓碑","核按钮","接飞刀","底座","底盘",
    "承重墙","全链路","闭环","抓手","赋能","本席","全席","活口","暗病","挤牙膏",
    "端上桌","雷区","压舱石","硬骨头","—","——","！"
]
FORBIDDEN_LOSS_PAT = re.compile(r"(?<!零)(因连亏剔除|因亏损剔除|亏损屏蔽|连亏屏蔽|微亏剔除|负毛利剔除|因业绩差剔除)")
CODE_PAT = re.compile(r"^(00|30|60|68|43|83|87|92)\d{4}$")

ORDERED_CORE_L1S = [
    ("科技", "国产算力与华为昇腾", False),
    ("科技", "半导体设备材料与先进封装", False),
    ("科技", "存储芯片与国产IC", False),
    ("科技", "DeepSeek与AI大模型应用", False),
    ("科技", "消费电子果链与AI端侧", False),
    ("科技", "量子计算与网络安全", False),
    ("科技", "海外AI算力与光模块", False),
    ("航天军工", "商业航天与卫星互联网", False),
    ("航天军工", "低空经济与eVTOL", False),
    ("航天军工", "军工装备", False),
    ("消费剩余", "家电家居与轻工纺服出海", False),
    ("消费剩余", "文旅免税航空酒店与商贸零售", True),
    ("黄金铜铝钒钛", "黄金与白银贵金属", True),
    ("黄金铜铝钒钛", "铜铝工业金属", True),
    ("黄金铜铝钒钛", "稀土永磁与战略小金属", False),
]
CONSUMER_KEEP = {"民用电工与智能照明", "免税与口岸零售", "景区演艺与冰雪旅游", "民航机场出行", "会展经济与体育赛事"}
RARE_KEEP = {"钒钛与锆系化工材料"}
ORDERED_EXT_L1S = [
    ("高端制造延展", "工业母机工控与工程机械", False),
    ("高端制造延展", "汽车整车与智能驾驶", False),
    ("有色化工延展", "化工涨价与特种新材料", False),
    ("有色化工延展", "煤炭油气与能源开采", True),
]
L1_TO_DOC_KEY = {
    "国产算力与华为昇腾": "科技与AI半导体", "半导体设备材料与先进封装": "科技与AI半导体",
    "存储芯片与国产IC": "科技与AI半导体", "DeepSeek与AI大模型应用": "科技与AI半导体",
    "消费电子果链与AI端侧": "科技与AI半导体", "量子计算与网络安全": "科技与AI半导体",
    "海外AI算力与光模块": "科技与AI半导体", "商业航天与卫星互联网": "机器人与高端制造",
    "低空经济与eVTOL": "机器人与高端制造", "军工装备": "机器人与高端制造",
    "工业母机工控与工程机械": "机器人与高端制造", "汽车整车与智能驾驶": "机器人与高端制造",
    "家电家居与轻工纺服出海": "大消费与出行出海", "文旅免税航空酒店与商贸零售": "大消费与出行出海",
    "黄金与白银贵金属": "有色能源与化工", "铜铝工业金属": "有色能源与化工",
    "稀土永磁与战略小金属": "有色能源与化工", "化工涨价与特种新材料": "有色能源与化工",
    "煤炭油气与能源开采": "有色能源与化工",
}


def cmd_quota_check(_args):
    p = subprocess.run([str(Path.home() / ".gemini/bin/agy"), "usage"], capture_output=True, text=True, timeout=25)
    txt = (p.stdout or "") + "\n" + (p.stderr or "")
    wk = re.search(r"Gemini Models\s+Weekly Limit Remaining\s+(\d+)%", txt)
    fh = re.search(r"Gemini Models\s+Five Hour Limit Remaining\s+(\d+)%", txt)
    wk_pct = int(wk.group(1)) if wk else None
    fh_pct = int(fh.group(1)) if fh else None
    now = datetime.now()
    out = {
        "checked_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "cst_hour": now.hour, "cst_minute": now.minute,
        "weekly_remaining_pct": wk_pct, "five_hour_remaining_pct": fh_pct,
        "allow_continue_core": (wk_pct is not None and wk_pct >= 30),
        "allow_continue_ext": (wk_pct is not None and wk_pct >= 30 and now.hour < 21),
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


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


def cmd_init_manifest(_args):
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_l3, l3_map, _ = _load_l3()
    fstate = json.loads(FEISHU_STATE.read_text(encoding="utf-8")).get("children", {})
    items, ext_items = [], []
    idx = 0
    for block, l1, needs_wash in ORDERED_CORE_L1S:
        for s in raw_l3["l1_segments"].get(l1, []):
            seg = s["seg"]
            if l1 in ("家电家居与轻工纺服出海", "文旅免税航空酒店与商贸零售") and seg not in CONSUMER_KEEP:
                continue
            if l1 == "稀土永磁与战略小金属" and seg not in RARE_KEEP:
                continue
            idx += 1
            dk = L1_TO_DOC_KEY.get(l1, "")
            doc_id = fstate.get(dk, {}).get("obj_token", "")
            items.append({
                "idx": idx, "slug": f"{idx:02d}_{re.sub(r'[^0-9A-Za-z\u4e00-\u9fff]+', '_', seg).strip('_')}",
                "block": block, "l1": l1, "seg": seg, "doc_id": doc_id,
                "needs_wash": needs_wash, "seed_count": len(s["codes"]),
            })
    eidx = 100
    for block, l1, needs_wash in ORDERED_EXT_L1S:
        for s in raw_l3["l1_segments"].get(l1, []):
            eidx += 1
            dk = L1_TO_DOC_KEY.get(l1, "")
            ext_items.append({
                "idx": eidx, "slug": f"{eidx:03d}_{re.sub(r'[^0-9A-Za-z\u4e00-\u9fff]+', '_', s['seg']).strip('_')}",
                "block": block, "l1": l1, "seg": s["seg"], "doc_id": fstate.get(dk, {}).get("obj_token", ""),
                "needs_wash": needs_wash, "seed_count": len(s["codes"]),
            })
    manifest = {"created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "core_count": len(items), "ext_count": len(ext_items), "core": items, "ext": ext_items}
    (LIB_DIR / "MANIFEST_76.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build fast 270d price/excess-return/L3-benchmark cache ONCE (cuts pack runtime from 12s to ~1.5s!)
    ad = pd.read_parquet(DAILY_PATH, columns=["ticker", "date", "high", "low", "close", "adj_close", "amount"])
    ad["c6"] = ad["ticker"].astype(str).str.extract(r"(\d{6})")[0]
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    dts = sorted(ad["ds"].unique())[-270:]
    ad = ad[ad["ds"].isin(dts)].copy()
    ad.to_parquet(CACHE_DIR / "a_daily_270d.parquet", index=False)
    px = ad.pivot_table(index="ds", columns="c6", values="adj_close").sort_index()
    ret = px.pct_change(fill_method=None).iloc[1:]
    ex = ret.sub(ret.mean(axis=1), axis=0)
    ex.to_parquet(CACHE_DIR / "ex_270d.parquet")
    px.to_parquet(CACHE_DIR / "px_270d.parquet")
    valid_pools = {k: [x for x in v if x in ex.columns] for k, v in l3_map.items()}
    valid_pools = {k: v for k, v in valid_pools.items() if len(v) >= 3}
    pd.DataFrame({k: ex.tail(250)[v].mean(axis=1) for k, v in valid_pools.items()}).to_parquet(CACHE_DIR / "base250.parquet")
    pd.DataFrame({k: ex.tail(60)[v].mean(axis=1) for k, v in valid_pools.items()}).to_parquet(CACHE_DIR / "base60.parquet")
    print(f"INIT_MANIFEST OK: core={len(items)} ext={len(ext_items)} max_dt={dts[-1]} pools={len(valid_pools)}")
    return 0


def detect_3_waves(nav: pd.Series, min_len: int = 8) -> list[tuple[str, str]]:
    """Find top 3 non-overlapping 2026 rally waves (trough -> peak) on subsector EW index."""
    s = nav[nav.index >= "2026-01-01"].dropna()
    if len(s) < 30:
        return [("2026-01-05", "2026-03-31"), ("2026-04-01", "2026-08-31"), ("2026-09-01", str(nav.index[-1]))]
    vals, dts = s.values, list(s.index)
    n = len(vals)
    used = np.zeros(n, dtype=bool)
    picked = []
    for _ in range(3):
        best = (-1.0, -1, -1)
        for i in range(n - min_len):
            if used[i]: continue
            for j in range(i + min_len, n):
                if used[j]: break
                r = vals[j] / vals[i] - 1.0
                if r > best[0]:
                    best = (r, i, j)
        if best[1] < 0 or best[0] <= 0.02:
            break
        _, i, j = best
        picked.append((dts[i], dts[j]))
        used[max(0, i - 2):min(n, j + 3)] = True
    picked.sort(key=lambda x: x[0])
    while len(picked) < 3:
        picked.append((dts[0], dts[-1]))
    return picked[:3]


def _harvest_6(seg: str, sw_kws: list[str], zt_kws: list[str], biz_kws: list[str], extra_codes: list[str], min_zt: int):
    _, l3_map, code_to_l3 = _load_l3()
    target_key = next((k for k in l3_map if k.endswith(f"/{seg}") or k == seg), None)
    mm = pd.read_parquet(MM_PATH)
    mm["code6"] = mm["code6"].astype(str).str.zfill(6)
    mm_idx = mm.set_index("code6")
    ym = pd.read_parquet(YM_PATH)
    ym["code6"] = ym["code6"].astype(str).str.zfill(6)
    ym_idx = ym.set_index("code6")
    cb = pd.read_parquet(CB_PATH, columns=["record_type", "report_date", "code", "item_name", "revenue_pct", "mainop_type"])
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    sources = {}

    def add(c, tag):
        c = str(c).zfill(6)
        if not CODE_PAT.match(c): return
        if c in mm_idx.index:
            if bool(mm_idx.loc[c, "is_st"]): return
            nm = str(mm_idx.loc[c, "name"])
            if "ST" in nm.upper() or "退" in nm: return
            ld = mm_idx.loc[c, "listed_days"]
            if pd.notna(ld) and float(ld) < 60: return
        sources.setdefault(c, set()).add(tag)

    for c in (l3_map.get(target_key, []) if target_key else []):
        add(c, "1_L3")
    for c in extra_codes:
        add(c, "0_EXTRA")
    if PARK_PATH.exists():
        for it in json.loads(PARK_PATH.read_text(encoding="utf-8")).get("items", []):
            if it.get("suggested_target_seg") == seg or it.get("source_seg") == seg:
                add(it.get("code", ""), "3_PARK")
    if sw_kws:
        pat = "|".join(re.escape(k) for k in sw_kws if k)
        m = mm["sw2_2021"].fillna("").str.contains(pat) | mm["sw3_2021"].fillna("").str.contains(pat)
        for c in mm.loc[m, "code6"]: add(c, "4_SW")
    if zt_kws:
        zpat = "|".join(re.escape(k) for k in zt_kws if k)
        m = (ym["zt_cnt_2y"].fillna(0) >= min_zt) & (
            ym["all_catalyst_tags_2y"].fillna("").str.contains(zpat)
            | ym["latest_plate_name"].fillna("").str.contains(zpat)
            | ym["latest_reason_snippet"].fillna("").str.contains(zpat)
        )
        for c in ym.loc[m, "code6"]: add(c, "5_ZT")
    if biz_kws:
        bpat = "|".join(re.escape(k) for k in biz_kws if k)
        cb_p = cb[(cb["mainop_type"].astype(str) == "2") & (cb["report_date"].astype(str) >= "2025-06-30")]
        m_cb = cb_p["item_name"].fillna("").str.contains(bpat) & (cb_p["revenue_pct"].fillna(0) >= 0.05)
        for c in cb_p.loc[m_cb, "c6"].unique(): add(c, "6_BIZ")
        m_ep = mm["exact_part_work"].fillna("").str.contains(bpat) | mm["mainline_biz_clue"].fillna("").str.contains(bpat)
        for c in mm.loc[m_ep, "code6"]: add(c, "6_CLUE")
    return target_key, l3_map, code_to_l3, mm_idx, ym_idx, cb, sources


def _board_limit(c: str) -> float:
    if c.startswith(("30", "68")): return 0.195
    if c.startswith(("43", "83", "87", "92")): return 0.295
    return 0.096


def cmd_pack(args):
    sw_kws = [x.strip() for x in (args.sw or "").split(",") if x.strip()]
    zt_kws = [x.strip() for x in (args.zt_kw or "").split(",") if x.strip()]
    biz_kws = [x.strip() for x in (args.biz_kw or "").split(",") if x.strip()]
    extra = [x.strip() for x in (args.extra or "").split(",") if x.strip()]
    target_key, l3_map, code_to_l3, mm_idx, ym_idx, cb, sources = _harvest_6(
        args.seg, sw_kws, zt_kws, biz_kws, extra, args.min_zt
    )
    codes = sorted(sources.keys())
    if not codes:
        print("NO_CANDIDATES"); return 1
    ad = pd.read_parquet(CACHE_DIR / "a_daily_270d.parquet")
    px = pd.read_parquet(CACHE_DIR / "px_270d.parquet")
    ex = pd.read_parquet(CACHE_DIR / "ex_270d.parquet")
    base250 = pd.read_parquet(CACHE_DIR / "base250.parquet")
    base60 = pd.read_parquet(CACHE_DIR / "base60.parquet")
    ex250, ex60 = ex.tail(250), ex.tail(60)
    dts = list(px.index)
    max_dt = dts[-1]
    dt_ytd = next((d for d in reversed(dts) if d < "2026-01-01"), dts[0])
    dt_6m = dts[-126] if len(dts) >= 126 else dts[0]

    seed = [c for c in (l3_map.get(target_key, []) if target_key else codes) if c in ex.columns]
    if len(seed) < 3: seed = [c for c in codes if c in ex.columns]
    seed_ew60, seed_ew250 = ex60[seed].mean(axis=1), ex250[seed].mean(axis=1)
    pure_seed = [c for c in seed if (ex60[c].corr(seed_ew60) > 0.15 and ex250[c].corr(seed_ew250) > 0.10)]
    if len(pure_seed) < 3: pure_seed = seed

    if args.waves:
        waves = [tuple(p.split(":")) for p in args.waves.split(",") if ":" in p]
        waves = [(a, max_dt if b == "LATEST" else b) for a, b in waves]
    else:
        ew_ret = px[pure_seed].pct_change(fill_method=None).mean(axis=1).fillna(0.0)
        waves = detect_3_waves((1.0 + ew_ret).cumprod())

    quotes = {}
    for i in range(0, len(codes), 80):
        try: quotes.update(fds.fetch_tx_quotes(codes[i:i + 80]))
        except Exception: pass
    fund = pd.read_parquet(FUND_PATH, columns=["SECURITY_CODE", "REPORTDATE", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "XSMLL", "YSTZ", "SJLTZ"])
    fund["c6"] = fund["SECURITY_CODE"].astype(str).str.zfill(6)
    fund = fund[fund["c6"].isin(codes)].copy()
    fund["rd"] = pd.to_datetime(fund["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fund = fund.sort_values(["c6", "rd"]).drop_duplicates(["c6", "rd"], keep="last")
    ts = pd.read_parquet(TS_PATH, columns=["code", "report_date", "DEDUCT_PARENT_NETPROFIT", "TOTAL_ASSETS", "TOTAL_LIABILITIES"])
    ts["c6"] = ts["code"].astype(str).str.zfill(6)
    ts = ts[ts["c6"].isin(codes)].copy()
    ts["rd"] = pd.to_datetime(ts["report_date"]).dt.strftime("%Y-%m-%d")
    ts = ts.sort_values(["c6", "rd"]).drop_duplicates(["c6", "rd"], keep="last")
    cb_sub = cb[(cb["c6"].isin(codes)) & (cb["mainop_type"].astype(str) == "2")].copy()
    biz_map = {}
    for c, g in cb_sub.groupby("c6"):
        rd_max = g["report_date"].max()
        g2 = g[g["report_date"] == rd_max].sort_values("revenue_pct", ascending=False).head(4)
        biz_map[c] = (str(rd_max)[:10], "、".join(f"{r.item_name}{r.revenue_pct*100 if r.revenue_pct<=1.01 else r.revenue_pct:.1f}%" for _, r in g2.iterrows() if pd.notna(r.revenue_pct) and r.revenue_pct > 0.01))
    sub_d = ad[ad["c6"].isin(codes)].sort_values(["c6", "ds"]).copy()
    sub_d["pc"] = sub_d.groupby("c6")["close"].shift(1)
    sub_d["atr"] = np.maximum(sub_d["high"] - sub_d["low"], np.maximum((sub_d["high"] - sub_d["pc"]).abs(), (sub_d["low"] - sub_d["pc"]).abs())) / sub_d["pc"] * 100
    return _finalize_pack(args, target_key, l3_map, code_to_l3, mm_idx, ym_idx, sources, codes, px, ex60, ex250, base60, base250, pure_seed, waves, max_dt, dt_ytd, dt_6m, quotes, fund, ts, biz_map, sub_d)


def _finalize_pack(args, target_key, l3_map, code_to_l3, mm_idx, ym_idx, sources, codes, px, ex60, ex250, base60, base250, pure_seed, waves, max_dt, dt_ytd, dt_6m, quotes, fund, ts, biz_map, sub_d):
    valid_pools = {k: [x for x in v if x in ex250.columns] for k, v in l3_map.items()}
    valid_pools = {k: v for k, v in valid_pools.items() if len(v) >= 3}

    def wret(c, d0, d1):
        if c not in px.columns: return None
        s = px[c].dropna(); s0, s1 = s[s.index <= d0], s[s.index <= d1]
        return round((float(s1.iloc[-1]) / float(s0.iloc[-1]) - 1) * 100, 1) if len(s0) and len(s1) and s0.iloc[-1] > 0 else None

    def gfin(c, rd):
        fr, tr = fund[(fund["c6"] == c) & (fund["rd"] == rd)], ts[(ts["c6"] == c) & (ts["rd"] == rd)]
        rev = round(float(fr.iloc[-1]["TOTAL_OPERATE_INCOME"]) / 1e8, 2) if len(fr) and pd.notna(fr.iloc[-1]["TOTAL_OPERATE_INCOME"]) else None
        np_ = round(float(fr.iloc[-1]["PARENT_NETPROFIT"]) / 1e8, 2) if len(fr) and pd.notna(fr.iloc[-1]["PARENT_NETPROFIT"]) else None
        gm = round(float(fr.iloc[-1]["XSMLL"]), 1) if len(fr) and pd.notna(fr.iloc[-1]["XSMLL"]) else None
        ryoy = round(float(fr.iloc[-1]["YSTZ"]), 1) if len(fr) and pd.notna(fr.iloc[-1]["YSTZ"]) else None
        nyoy = round(float(fr.iloc[-1]["SJLTZ"]), 1) if len(fr) and pd.notna(fr.iloc[-1]["SJLTZ"]) else None
        ded = round(float(tr.iloc[-1]["DEDUCT_PARENT_NETPROFIT"]) / 1e8, 2) if len(tr) and pd.notna(tr.iloc[-1]["DEDUCT_PARENT_NETPROFIT"]) else None
        debt = round(float(tr.iloc[-1]["TOTAL_LIABILITIES"]) / float(tr.iloc[-1]["TOTAL_ASSETS"]) * 100, 1) if len(tr) and pd.notna(tr.iloc[-1]["TOTAL_ASSETS"]) and float(tr.iloc[-1]["TOTAL_ASSETS"]) > 0 and pd.notna(tr.iloc[-1]["TOTAL_LIABILITIES"]) else None
        return {"rev": rev, "yoy": ryoy, "np": np_, "np_yoy": nyoy, "ded": ded, "gm": gm, "debt": debt}

    tier_a, tier_b = [], []
    for c in codes:
        if c not in ex60.columns:
            continue
        peers = [x for x in pure_seed if x != c]
        ex_t60 = round(float(ex60[c].corr(ex60[peers].mean(axis=1))), 3) if peers else 0.0
        ex_t250 = round(float(ex250[c].corr(ex250[peers].mean(axis=1))), 3) if peers else 0.0
        s250, s60 = base250.corrwith(ex250[c]).dropna(), base60.corrwith(ex60[c]).dropna()
        for k, v in valid_pools.items():
            if c in v and len(v) >= 4:
                p2 = [x for x in v if x != c]
                s250[k], s60[k] = ex250[p2].mean(axis=1).corr(ex250[c]), ex60[p2].mean(axis=1).corr(ex60[c])
        r250, r60 = s250.sort_values(ascending=False), s60.sort_values(ascending=False)
        top60_3 = [[k.split("/")[-1], round(float(v), 3)] for k, v in r60.head(3).items()]
        top250_3 = [[k.split("/")[-1], round(float(v), 3)] for k, v in r250.head(3).items()]
        nm = str(quotes.get(c, {}).get("name") or (mm_idx.loc[c, "name"] if c in mm_idx.index else c)).replace(" ", "")
        mcap = round(float(quotes.get(c, {}).get("mcap") or 0), 1)
        sd = sub_d[sub_d["c6"] == c]
        amt20 = round(float(sd["amount"].tail(20).mean()) / 1e8, 2) if len(sd) >= 5 else None
        atr60 = round(float(sd["atr"].tail(60).mean()), 1) if len(sd) >= 20 else None
        sd6 = sd[sd["ds"] >= dt_6m]
        lim = _board_limit(c)
        seal6 = int(((sd6["close"] / sd6["pc"] - 1) >= lim).sum()) if len(sd6) else 0
        touch6 = int((((sd6["high"] / sd6["pc"] - 1) >= lim) & ((sd6["close"] / sd6["pc"] - 1) < lim)).sum()) if len(sd6) else 0
        kill6 = int(((sd6["close"] / sd6["pc"] - 1) <= -0.05).sum()) if len(sd6) else 0
        s6px = px[c].loc[dt_6m:].dropna()
        ret6_stay = round(float((s6px.iloc[-1] - s6px.min()) / (s6px.max() - s6px.min()) * 100), 0) if len(s6px) >= 10 and s6px.max() > s6px.min() else None
        ym_r = ym_idx.loc[c] if c in ym_idx.index else None
        ws = [wret(c, a, b) for a, b in waves]
        wavg = round(float(np.mean([x for x in ws if x is not None])), 1) if any(x is not None for x in ws) else None
        f25, f26 = gfin(c, "2025-12-31"), gfin(c, "2026-09-30")
        biz_dt, biz_str = biz_map.get(c, ("", ""))
        rec = {
            "code": c, "name": nm, "mcap": mcap, "amt20": amt20, "atr60": atr60,
            "ytd": wret(c, dt_ytd, max_dt), "ret6m": wret(c, dt_6m, max_dt), "stay6m": ret6_stay,
            "s_t_k_6m": [seal6, touch6, kill6],
            "sources": sorted(sources[c]), "cur_l3": code_to_l3.get(c, ["池外"]),
            "sw": f"{mm_idx.loc[c,'sw2_2021']}/{mm_idx.loc[c,'sw3_2021']}" if c in mm_idx.index else "",
            "part_work": str(mm_idx.loc[c, "exact_part_work"])[:90] if c in mm_idx.index and pd.notna(mm_idx.loc[c, "exact_part_work"]) else "",
            "ex_tgt": [ex_t60, ex_t250], "top60_3": top60_3, "top250_3": top250_3,
            "waves": ws, "wave_avg": wavg,
            "zt_2y": int(ym_r["zt_cnt_2y"]) if ym_r is not None and pd.notna(ym_r["zt_cnt_2y"]) else 0,
            "max_bd_2y": int(ym_r["max_board_2y"]) if ym_r is not None and pd.notna(ym_r["max_board_2y"]) else 0,
            "last_rsn": str(ym_r["latest_reason_snippet"])[:75] if ym_r is not None and pd.notna(ym_r["latest_reason_snippet"]) else "",
            "biz_dt": biz_dt, "biz": biz_str, "f25": f25, "f26": f26,
            "is_loss_26q3": bool(f26["np"] is not None and f26["np"] < 0),
        }
        hijacked = (top60_3 and top60_3[0][0] != args.seg and top60_3[0][1] - ex_t60 >= 0.15 and ex_t60 < 0.25) or (ex_t60 < 0.0)
        if (not hijacked) and (ex_t60 >= 0.22 or ex_t250 >= 0.20 or "1_L3" in sources[c]):
            rec["tier"] = "A_CORE"; tier_a.append(rec)
        else:
            rec["tier"] = "B_REVIEW"; tier_b.append(rec)
    tier_a.sort(key=lambda x: -(x["wave_avg"] if x["wave_avg"] is not None else -999))
    tier_b.sort(key=lambda x: (-x["zt_2y"], -(x["ex_tgt"][0] or -9)))
    bench_w = [round(float(np.mean([r["waves"][i] for r in tier_a if r["waves"][i] is not None])), 1) if tier_a else None for i in range(3)]
    out_dir = Path(args.out_dir) if args.out_dir else (LIB_DIR / re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", args.seg))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "as_of": max_dt, "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seg": args.seg, "target_key": target_key, "waves_cal": waves, "tier_a_bench_waves": bench_w,
        "counts": {"harvested": len(codes), "tier_a": len(tier_a), "tier_b": len(tier_b)},
        "tier_a": tier_a, "tier_b": tier_b,
    }
    (out_dir / "pack.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PACK OK | {args.seg} | as_of={max_dt} | waves={waves} | bench={bench_w} | A={len(tier_a)} B={len(tier_b)} | dir={out_dir}")
    all_recs = tier_a + tier_b
    in_seed = [r for r in all_recs if any(s in r["sources"] for s in ("1_L3", "0_EXTRA", "3_PARK"))]
    new_hits = [r for r in tier_a if r not in in_seed and (
        (r["top60_3"] and r["top60_3"][0][0] == args.seg)
        or (r["top250_3"] and r["top250_3"][0][0] == args.seg)
        or any(s in r["sources"] for s in ("6_BIZ", "6_CLUE", "5_ZT"))
    )]
    new_hits.sort(key=lambda x: (-(x["ex_tgt"][0] or -9), -(x["wave_avg"] or -999)))
    print(f"--- SEED/L3/PARK ({len(in_seed)}) ---")
    for i, r in enumerate(in_seed, 1):
        lf = " [LOSS]" if r["is_loss_26q3"] else ""
        print(f"  S{i:02d} {r['code']} {r['name']} {r['mcap']:.0f}亿 amt={r['amt20']}亿 3W={r['waves']}({r['wave_avg']}) ex={r['ex_tgt']} top60={r['top60_3'][:2]} zt={r['zt_2y']}/{r['max_bd_2y']} biz={r['biz'][:45]}{lf}")
    print(f"--- TOP NEW CANDIDATES ({len(new_hits)}, show <=25) ---")
    for i, r in enumerate(new_hits[:25], 1):
        lf = " [LOSS]" if r["is_loss_26q3"] else ""
        print(f"  N{i:02d} {r['code']} {r['name']} {r['mcap']:.0f}亿 amt={r['amt20']}亿 3W={r['waves']}({r['wave_avg']}) ex={r['ex_tgt']} top60={r['top60_3'][:2]} src={','.join(r['sources'])} biz={r['biz'][:40]}{lf}")
    return 0


def cmd_hk_bench(args):
    import yfinance as yf
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    for t in tickers:
        if re.search(r"\.(SS|SZ|BJ)$", t, re.I) or re.match(r"^\d{6}$", t):
            print(f"ERROR_D12_FORBIDDEN_ASHARE_YFINANCE: {t}"); return 2
    waves = [tuple(p.split(":")) for p in args.waves.split(",") if ":" in p]
    rows = []
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            h = tk.history(start="2025-12-20", auto_adjust=True)
            if h.empty:
                rows.append({"ticker": t, "error": "empty"}); continue
            s = h["Close"].dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).strftime("%Y-%m-%d")
            def wret(d0, d1):
                s0, s1 = s[s.index <= d0], s[s.index <= d1]
                return round((float(s1.iloc[-1]) / float(s0.iloc[-1]) - 1) * 100, 1) if len(s0) and len(s1) and s0.iloc[-1] > 0 else None
            info = {}
            try: info = tk.fast_info
            except Exception: pass
            mc = getattr(info, "market_cap", None) if not isinstance(info, dict) else info.get("marketCap")
            cur = getattr(info, "currency", None) if not isinstance(info, dict) else info.get("currency")
            ws = [wret(a, s.index[-1] if b == "LATEST" else b) for a, b in waves]
            wavg = round(float(np.mean([x for x in ws if x is not None])), 1) if any(x is not None for x in ws) else None
            rows.append({
                "ticker": t, "currency": cur,
                "mcap_bn": round(float(mc) / 1e9, 2) if mc else None,
                "ytd": wret("2025-12-31", s.index[-1]), "waves": ws, "wave_avg": wavg, "last_dt": s.index[-1],
            })
        except Exception as e:
            rows.append({"ticker": t, "error": str(e)[:80]})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def cmd_verify_pack(args):
    d = Path(args.dir)
    errs = []
    req = ["pack.json", "render_spec.json", "v4.html", "brief.md", "ths_codes.txt", "decisions.json"]
    for fn in req:
        if not (d / fn).exists() or (d / fn).stat().st_size < 10:
            errs.append(f"MISSING_OR_EMPTY:{fn}")
    if errs:
        print("VERIFY_PACK FAIL:", json.dumps(errs, ensure_ascii=False)); return 1
    codes = [c.strip() for c in (d / "ths_codes.txt").read_text(encoding="utf-8").replace("\n", ",").split(",") if c.strip()]
    if not (1 <= len(codes) <= 35):
        errs.append(f"THS_COUNT_INVALID:{len(codes)}")
    bad_codes = [c for c in codes if not CODE_PAT.match(c)]
    if bad_codes:
        errs.append(f"BAD_THS_CODES:{bad_codes[:5]}")
    dec = json.loads((d / "decisions.json").read_text(encoding="utf-8"))
    hk_list = dec.get("hk_overseas") or []
    if len(hk_list) < 1:
        errs.append("EMPTY_HK_OVERSEAS")
    brief = (d / "brief.md").read_text(encoding="utf-8")
    if "蓝字" not in brief:
        errs.append("MISSING_BLUE_DRAFT_IN_BRIEF")
    for w in BANNED_PROSE:
        if w in brief:
            errs.append(f"BANNED_IN_BRIEF:{w}")
    if FORBIDDEN_LOSS_PAT.search(brief):
        errs.append("FORBIDDEN_LOSS_FILTER_IN_BRIEF")
    if re.search(r"(?<![A-Za-z0-9])-(?![A-Za-z0-9])", brief):
        errs.append("HYPHEN_IN_BRIEF")
    hk_str = ",".join(str(x.get("ticker", x)) if isinstance(x, dict) else str(x) for x in hk_list[:5])
    gp = subprocess.run([
        "/opt/homebrew/bin/python3.13", str(REPO / "sim-portfolio/scripts/sector_standard_pipeline.py"),
        "gate", "--pack", str(d / "pack.json"), "--html", str(d / "v4.html"),
        "--ths-count", str(len(codes)), "--hk-checked", hk_str or "checked"
    ], capture_output=True, text=True)
    if gp.returncode != 0:
        errs.append(f"PIPELINE_GATE_FAIL:{gp.stdout.strip()} {gp.stderr.strip()}")
    if errs:
        print("VERIFY_PACK FAIL:", json.dumps(errs, ensure_ascii=False)); return 1
    print(f"VERIFY_PACK PASS: {d.name} | ths={len(codes)} | hk={len(hk_list)} | gate=PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Local-parquet v4 A-share sector engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("quota-check").set_defaults(fn=cmd_quota_check)
    sub.add_parser("init-manifest").set_defaults(fn=cmd_init_manifest)
    p1 = sub.add_parser("pack")
    p1.add_argument("--seg", required=True)
    p1.add_argument("--sw", default="")
    p1.add_argument("--zt-kw", default="")
    p1.add_argument("--biz-kw", default="")
    p1.add_argument("--extra", default="")
    p1.add_argument("--waves", default="", help="Optional YYYY-MM-DD:YYYY-MM-DD,...")
    p1.add_argument("--min-zt", type=int, default=6)
    p1.add_argument("--out-dir", default="")
    p1.set_defaults(fn=cmd_pack)
    p2 = sub.add_parser("hk-bench")
    p2.add_argument("--tickers", required=True)
    p2.add_argument("--waves", required=True)
    p2.set_defaults(fn=cmd_hk_bench)
    p3 = sub.add_parser("verify-pack")
    p3.add_argument("--dir", required=True)
    p3.set_defaults(fn=cmd_verify_pack)
    args = ap.parse_args()
    raise SystemExit(args.fn(args))


if __name__ == "__main__":
    main()
