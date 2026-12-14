#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""check_all_passed_pools.py — Check full passed pools (pre-slot) and next-day data availability."""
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
from _s7b_common import AUDIT_DIR, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare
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
df_d18 = load_daily_ashare("2021-01-01", "2026-12-03")

d12 = pickle.load(open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "rb"))
d23 = pickle.load(open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "rb"))
d34 = pickle.load(open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))

# Get full passed pools (pre-single-slot) by inspecting _top1 vs _picked vs raw passed
# Wait: eval_*_variant runs _pick_and_daily(sub, ...), where sub is the full passed pool!
# Let's check len(sub) by wrapping _pick_and_daily temporarily or checking directly.
orig_pad = wc._pick_and_daily
subs = {}
def hook_pad(sub, strat, cal, untr_df=None):
    subs[strat] = sub.copy()
    return orig_pad(sub, strat, cal, untr_df)
wc._pick_and_daily = hook_pad

hf12, tf12 = d12["df_h"], d12["df_tf"]
ev12 = s1.eval_1to2_variant(
    d12, s42, p_trib, tf30_12, tf80_12,
    hf12["score_active"].to_numpy(float), hf12["sp_v"].to_numpy(float), (hf12["score_active"] - hf12["f_v18_t3"]).to_numpy(float),
    tf12["sc_kpl"].to_numpy(float), tf12["sp_kpl"].to_numpy(float), (tf12["sc_kpl"] - tf12["f_v18_t3"]).to_numpy(float),
)
ev23 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, d23["df_h"]["base_sc"].to_numpy(float), d23["df_tf"]["base_sc"].to_numpy(float), 15)
ev34 = s1.eval_3to4_variant(d34, s42, d34["df_all"]["base_sc"].to_numpy(float), 90.0, True)

sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "is_zt", "is_yizi", "open_ret", "ret", "close", "pre_close"])
sfc["date"] = sfc["date"].astype(str).str[:10]
sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
cal_sfc = sorted(sfc["date"].unique())
next_td = {cal_sfc[i]: cal_sfc[i + 1] for i in range(len(cal_sfc) - 1)}
zt_set = set(zip(sfc.loc[sfc["is_zt"], "date"], sfc.loc[sfc["is_zt"], "code6"]))

raw23 = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/clean_2to3_5y.parquet", columns=["buy_date", "code"])
raw23_keys = set(zip(raw23["buy_date"].astype(str).str[:10], raw23["code"].astype(str).str.zfill(6)))
cand34 = pd.read_parquet(SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet", columns=["buy_date", "code"])
cand34_keys = set(zip(cand34["buy_date"].astype(str).str[:10], cand34["code"].astype(str).str.zfill(6)))
df45m = pd.read_parquet(SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet", columns=["buy_date", "code"])
df45m_keys = set(zip(df45m["buy_date"].astype(str).str[:10], df45m["code"].astype(str).str.zfill(6)))

sig_tf = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
tmp_tf = AUDIT_DIR / "_tmp_caches"
tf_keys = {"2to3": set(), "3to4": set(), "4to5": set()}
for d in sig_tf:
    sdt, bdt = d["sig_date"], d["buy_date"]
    for st in tf_keys:
        fp = tmp_tf / f"day_{sdt}" / f"{st}_premarket_cache.json"
        if fp.exists():
            for c in (json.loads(fp.read_text(encoding="utf-8")).get("candidates") or []):
                tf_keys[st].add((bdt, str(c.get("code", c.get("c6", ""))).zfill(6)))

# Also check 5m coverage on T+1
m5 = pd.read_parquet(SIM / "data/all_strategies_5m_complete_pit.parquet", columns=["date", "c6"]).drop_duplicates()
m5_keys = set(zip(m5["date"].astype(str).str[:10], m5["c6"].astype(str).str.zfill(6)))

for st, nxt_raw, nxt_tf in [("1to2", raw23_keys, tf_keys["2to3"]), ("2to3", cand34_keys, tf_keys["3to4"]), ("3to4", df45m_keys, tf_keys["4to5"])]:
    sub = subs[st]
    sealed = sub[[(r.dt, r.c6) in zt_set for r in sub.itertuples(index=False)]].copy()
    sealed["nd"] = sealed["dt"].map(next_td)
    in_r = sum(1 for r in sealed.itertuples(index=False) if (r.nd, r.c6) in nxt_raw)
    in_t = sum(1 for r in sealed.itertuples(index=False) if (r.nd, r.c6) in nxt_tf)
    in_5m = sum(1 for r in sealed.itertuples(index=False) if (r.nd, r.c6) in m5_keys)
    print(f"{st}: full_passed={len(sub)}, sealed_T0={len(sealed)}, next_in_raw={in_r}, next_in_tf={in_t}, total_covered={in_r+in_t}/{len(sealed)}, next_in_5m={in_5m}/{len(sealed)}")
