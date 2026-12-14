#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""diag_coverage.py — Check exact alignment & coverage of 1to2->2to3, 2to3->3to4, 3to4->4to5."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
sys.path.insert(0, str(W2A))

import _w2a_common as wc
import step1_lo_factor_ablation as s1
from _s7b_common import AUDIT_DIR, KPL_OLD, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare
import _s42_pool_lib as spl
import step4_merged_portfolio_comparison as s4

s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
ra_full = pickle.load(open(REBUILD_PKL, "rb"))
p_trib = pickle.load(open(TRIB_PKL, "rb"))
audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
df_d18 = load_daily_ashare("2021-01-01", "2026-12-11")

d12 = pickle.load(open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "rb"))
d23 = pickle.load(open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "rb"))
d34 = pickle.load(open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
d45 = pickle.load(open(wc.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))

hf12, tf12 = d12["df_h"], d12["df_tf"]
ev12 = s1.eval_1to2_variant(
    d12, s42, p_trib, tf30_12, tf80_12,
    hf12["score_active"].to_numpy(float), hf12["sp_v"].to_numpy(float), (hf12["score_active"] - hf12["f_v18_t3"]).to_numpy(float),
    tf12["sc_kpl"].to_numpy(float), tf12["sp_kpl"].to_numpy(float), (tf12["sc_kpl"] - tf12["f_v18_t3"]).to_numpy(float),
)
ev23 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, d23["df_h"]["base_sc"].to_numpy(float), d23["df_tf"]["base_sc"].to_numpy(float), 15)
ev34 = s1.eval_3to4_variant(d34, s42, d34["df_all"]["base_sc"].to_numpy(float), 90.0, True)
ev45 = s1.eval_4to5_variant(d45, s42, d45["df_all"]["base_sc"].to_numpy(float), 114.0)

for nm, ev in [("1to2", ev12), ("2to3", ev23), ("3to4", ev34), ("4to5", ev45)]:
    p = ev["_picked"]
    print(f"{nm}: picked={len(p)}, top1={len(ev['_top1'])}, 5Y_nav80={ev['P6_5Y']['nav80']}, 21_24={ev['P1_21_24']['nav80']}, 25={ev['P2_2025']['nav80']}, 26={ev['P5_26_ALL']['nav80']}")

# Build daily lookup & next-trading-day map from SFC
sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                      columns=["date", "code6", "name", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak"])
sfc["date"] = sfc["date"].astype(str).str[:10]
sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
cal_sfc = sorted(sfc["date"].unique())
next_td = {cal_sfc[i]: cal_sfc[i + 1] for i in range(len(cal_sfc) - 1)}
zt_lu = {(r.date, r.code6): (bool(r.is_zt), bool(r.is_yizi), int(r.streak), float(r.open_ret or 0.0), float(r.ret or 0.0))
         for r in sfc.itertuples(index=False)}

# Check raw next-day pools
raw23 = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/clean_2to3_5y.parquet")
raw23["buy_date"] = raw23["buy_date"].astype(str).str[:10]
raw23["code"] = raw23["code"].astype(str).str.zfill(6)
raw23_keys = set(zip(raw23["buy_date"], raw23["code"]))

cand34 = pd.read_parquet(SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet")
cand34["buy_date"] = cand34["buy_date"].astype(str).str[:10]
cand34["code"] = cand34["code"].astype(str).str.zfill(6)
cand34_keys = set(zip(cand34["buy_date"], cand34["code"]))

df45 = p_trib["df45_full"]
df45_keys = set(zip(df45["buy_date"].astype(str).str[:10], df45["c6"].astype(str).str.zfill(6)))

# Check TF caches
sig_tf = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
tf_bdt_set = {d["buy_date"] for d in sig_tf}
tmp_tf = AUDIT_DIR / "_tmp_caches"
tf23_keys, tf34_keys, tf45_keys = set(), set(), set()
for d in sig_tf:
    sdt, bdt = d["sig_date"], d["buy_date"]
    for fn, ks in [("2to3_premarket_cache.json", tf23_keys), ("3to4_premarket_cache.json", tf34_keys), ("4to5_premarket_cache.json", tf45_keys)]:
        fp = tmp_tf / f"day_{sdt}" / fn
        if fp.exists():
            obj = json.loads(fp.read_text(encoding="utf-8"))
            for c in (obj.get("candidates") or []):
                ks.add((bdt, str(c.get("code", c.get("c6", ""))).zfill(6)))

def chk_next(name, picked_df, raw_keys, tf_keys):
    sealed = 0
    in_raw = 0
    in_tf = 0
    miss = []
    for r in picked_df.itertuples(index=False):
        zinfo = zt_lu.get((r.dt, r.c6))
        if zinfo and zinfo[0]:
            sealed += 1
            nd = next_td.get(r.dt, "")
            if (nd, r.c6) in raw_keys:
                in_raw += 1
            elif (nd, r.c6) in tf_keys:
                in_tf += 1
            else:
                miss.append((r.dt, nd, r.c6, r.name))
    print(f"[{name}] picked={len(picked_df)}, sealed_T0={sealed}, in_raw={in_raw}, in_tf={in_tf}, miss={len(miss)}")
    for m in miss[:10]:
        print("   MISS:", m, "next_sfc:", zt_lu.get((m[1], m[2])))

chk_next("1to2->2to3 (picked)", ev12["_picked"], raw23_keys, tf23_keys)
chk_next("2to3->3to4 (picked)", ev23["_picked"], cand34_keys, tf34_keys)
chk_next("3to4->4to5 (picked)", ev34["_picked"], df45_keys, tf45_keys)
