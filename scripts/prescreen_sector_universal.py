#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Universal LOO 221-sector pre-screen + zero-skip unassigned L3 dispatcher."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import pandas as pd

REPO = pathlib.Path("/Users/huaichuaibeimeng/claude-projects")
L3_PATH = REPO / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
MM_PATH = REPO / "sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet"
DRV_PATH = REPO / "sim-portfolio/data/mainline_master/stock_microcap_vs_sector_driver_latest.parquet"
DAILY_PATH = REPO / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
CB_PATH = REPO / "sim-portfolio/data/a_concept_business_pit.parquet"


def load_l3_map() -> dict[str, list[str]]:
    raw = json.loads(L3_PATH.read_text(encoding="utf-8"))
    return {f"{l1}/{s['seg']}": list(s["codes"]) for l1, segs in raw["l1_segments"].items() for s in segs}


def run_prescreen(target_seg: str, codes: list[str]) -> int:
    l3_map = load_l3_map()
    target_key = next((k for k in l3_map if k.endswith(f"/{target_seg}") or k == target_seg), None)
    mm = pd.read_parquet(MM_PATH).set_index("code6")
    drv = pd.read_parquet(DRV_PATH).set_index("code6")
    cb = pd.read_parquet(CB_PATH, columns=["record_type", "code", "report_date", "mainop_type", "item_name", "revenue_pct"])
    mo = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & cb["revenue_pct"].notna()].copy()
    mo["c6"] = mo["code"].astype(str).str.slice(0, 6)

    ad = pd.read_parquet(DAILY_PATH, columns=["ticker", "date", "adj_close"])
    ad["c6"] = ad["ticker"].str.slice(0, 6)
    dts = sorted(ad["date"].unique())[-260:]
    px = ad[ad["date"].isin(dts)].pivot(index="date", columns="c6", values="adj_close").sort_index()
    ex = px.pct_change(fill_method=None).iloc[1:]
    ex = ex.sub(ex.mean(axis=1), axis=0)
    ex250, ex60 = ex.tail(250), ex.tail(60)

    valid_pools = {k: [x for x in v if x in ex.columns] for k, v in l3_map.items()}
    valid_pools = {k: v for k, v in valid_pools.items() if len(v) >= 3}
    base250 = pd.DataFrame({k: ex250[v].mean(axis=1) for k, v in valid_pools.items()})
    base60 = pd.DataFrame({k: ex60[v].mean(axis=1) for k, v in valid_pools.items()})

    mismatches, must_dispatch = [], []
    print(f"=== UNIVERSAL LOO 221-SECTOR PRESCREEN | target={target_key or target_seg} | n={len(codes)} ===")
    for c in sorted(set(codes)):
        if c not in ex.columns:
            continue
        nm = str(mm.loc[c, "name"]) if c in mm.index else c
        is_st = bool(mm.loc[c, "is_st"]) if c in mm.index else False
        cur_l3 = [k.split("/")[-1] for k, v in l3_map.items() if c in v]
        mic = float(drv.loc[c, "micro_corr_250d"]) if c in drv.index else 0.0
        # Exact leave-one-out for any pool containing c
        s250 = base250.corrwith(ex250[c]).dropna()
        s60 = base60.corrwith(ex60[c]).dropna()
        for k, v in valid_pools.items():
            if c in v and len(v) >= 4:
                peers = [x for x in v if x != c]
                s250[k] = ex250[peers].mean(axis=1).corr(ex250[c])
                s60[k] = ex60[peers].mean(axis=1).corr(ex60[c])
        r250 = s250.sort_values(ascending=False)
        r60 = s60.sort_values(ascending=False)
        t250_k, t250_v = r250.index[0], float(r250.iloc[0])
        t60_k, t60_v = r60.index[0], float(r60.iloc[0])
        tgt250 = float(s250.get(target_key, float("nan"))) if target_key else float("nan")
        tgt60 = float(s60.get(target_key, float("nan"))) if target_key else float("nan")
        rk250 = int((r250 > tgt250).sum()) + 1 if pd.notna(tgt250) else 999
        rk60 = int((r60 > tgt60).sum()) + 1 if pd.notna(tgt60) else 999
        flag = "OK_TARGET"
        if is_st:
            flag = "ST_SKIP"
        elif t250_v < 0.30 and t60_v < 0.35 and mic >= 0.45:
            flag = "PURE_MICROCAP"
        elif target_key and (t250_k != target_key and t250_v - (tgt250 if pd.notna(tgt250) else -1) >= 0.08) and (t60_k != target_key and t60_v - (tgt60 if pd.notna(tgt60) else -1) >= 0.08):
            flag = "MISMATCH_OTHER_SECTOR"
            mismatches.append((c, nm, tgt250, tgt60, t250_k.split("/")[-1], t250_v, t60_k.split("/")[-1], t60_v))
        print(f"{c} {nm:6s} [{flag:21s}] tgt={tgt250:+.2f}(#{rk250})/{tgt60:+.2f}(#{rk60}) | top250={t250_k.split('/')[-1]}({t250_v:+.2f}) | top60={t60_k.split('/')[-1]}({t60_v:+.2f}) | mic={mic:+.2f} | curL3={cur_l3}")
        if not cur_l3 and flag in ("MISMATCH_OTHER_SECTOR", "OK_TARGET") and not is_st:
            g = mo[mo["c6"] == c]
            biz = ""
            if not g.empty:
                g2 = g[g["report_date"] == g["report_date"].max()].sort_values("revenue_pct", ascending=False).head(3)
                biz = ", ".join(f"{r.item_name} {r.revenue_pct*100:.0f}%" for r in g2.itertuples())
            must_dispatch.append((c, nm, t250_k, t250_v, t60_k, t60_v, biz))

    print(f"\n=== SUMMARY: MISMATCHES={len(mismatches)} | MUST_DISPATCH_EMPTY_L3={len(must_dispatch)} ===")
    for x in must_dispatch:
        print(f"  DISPATCH {x[0]} {x[1]} -> 250d:{x[2]}({x[3]:+.2f}) | 60d:{x[4]}({x[5]:+.2f}) | biz={x[6]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="Target L3 segment name")
    ap.add_argument("--codes", required=True, help="Comma-separated 6-digit codes")
    args = ap.parse_args()
    return run_prescreen(args.seg, [c.strip()[:6] for c in args.codes.split(",") if c.strip()])


if __name__ == "__main__":
    sys.exit(main())
