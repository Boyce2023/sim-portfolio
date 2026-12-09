#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part1_20cm_wipeout_audit.py — Strict DEV->OOS audit of 3/4B wipeout (TypeA/TypeB/All) on S4.2 3x 20cm legs."""
from __future__ import annotations
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
S42_20_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204"
AUDIT_CAP_DIR = SIM / "backtests_astock/rd_20cm_l2_l4_independent_cap_audit_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
SS_DIR = SIM / "backtests_astock/rd_s42_seesaw_lead_forward_audit_20261208"
for p in (str(S42_20_DIR), str(AUDIT_CAP_DIR), str(U31_DIR), str(YF_DIR), str(SS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _audit_lib as alib
import _u31_data_lib as pdl
import _u31_sim_lib as sl
import _seesaw_lead_pit as slp
import step1_run_20cm_audit as s1

t0 = time.time()
panel = pd.read_parquet(SIM / "backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208/daily_seesaw_panel.parquet")
panel.index = panel.index.astype(str).str[:10]
is_wipe = (panel["cand34_cnt"] >= 3) & (panel["promo34_cnt"] == 0)
is_ta = is_wipe & (panel["c3_ret"] > 0)
is_tb = is_wipe & (panel["c3_ret"] <= 0)
for w in (1, 3, 5):
    panel[f"wipe_{w}d"] = is_wipe.rolling(w, min_periods=1).max().astype(int)
    panel[f"ta_{w}d"] = is_ta.rolling(w, min_periods=1).max().astype(int)
    panel[f"tb_{w}d"] = is_tb.rolling(w, min_periods=1).max().astype(int)
# Map buy_date (dt) -> strictly T-1 (prev trading day) wipeout flags
dts_p = list(panel.index)
prev_wmap = {}
cols_w = ["wipe_1d","wipe_3d","wipe_5d","ta_1d","ta_3d","ta_5d","tb_1d","tb_3d","tb_5d"]
for i in range(1, len(dts_p)):
    prev_wmap[dts_p[i]] = {c: int(panel.iloc[i - 1][c]) for c in cols_w}

d, _, adjc, all_dts, _ = alib.load_and_verify_pit_data()
cache = pickle.load(open(S42_20_DIR / "_cache/leg_audit_cache.pkl", "rb"))
pit_fac = slp.build_or_load_pit_factors(force=False)
cal_dev = [x for x in all_dts if pdl.DEV_LO <= x <= pdl.DEV_HI]
cal_oos = [x for x in all_dts if pdl.OOS_LO <= x <= pdl.OOS_HI]

def eval_df(feat_df: pd.DataFrame, leg: str, delta: np.ndarray) -> tuple[dict, dict]:
    s = feat_df["score_uni"].to_numpy(float) + delta
    f = feat_df[s >= 70.0].copy()
    f["_sc"] = s[s >= 70.0]
    cands = pd.DataFrame({
        "dt": f["dt"], "exit_dt": f["ed_use"], "hhmm": 925, "c6": f["c6"],
        "name": f["name"], "ret_gross": (1.0 + f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": f["_sc"], "tie_bps": f["tie_bps"], "buy_ao": f["adj_open"], "leg": leg,
    }).sort_values(["dt","c6","score","tie_bps"], ascending=[True,True,False,False], kind="mergesort").drop_duplicates(["dt","c6"], keep="first")
    dv = s1.eval_20cm_epoch(cands, d, adjc, cal_dev, pdl.DEV_LO, pdl.DEV_HI)
    oo = s1.eval_20cm_epoch(cands, d, adjc, cal_oos, pdl.OOS_LO, pdl.OOS_HI)
    return s1._strip_picked(dv), s1._strip_picked(oo)

out = {}
for leg in ("L4_V11_DeepOpen", "L2_Inst", "L1_LowOpen"):
    raw_df = cache["leg_feat_dfs"][leg].copy()
    fac_df = slp.attach_factors(raw_df, pit_fac, dt_col="dt", c6_col="c6")
    fdf = pd.concat([raw_df.reset_index(drop=True), fac_df.reset_index(drop=True)], axis=1)
    if leg == "L2_Inst":
        fdf["score_uni"] = fdf["score_uni"] + np.where(fdf["prev_quad1"] == 1, 6.0, 0.0) + np.where(fdf["t1_sec_leaders"] == 0, -6.0, 0.0)
    for col in cols_w:
        fdf[col] = fdf["dt"].map(lambda x: prev_wmap.get(str(x)[:10], {}).get(col, 0))
    bdv, boo = eval_df(fdf, leg, np.zeros(len(fdf)))
    print(f"\n=== [{leg}] BASE | DEV(25): N={bdv['n']} 80b={bdv['nav_80bps']:.3f}x WR={bdv['wr_pct']:.1f}% MDD={bdv['mdd_80bps_pct']:.1f}% | OOS(26): N={boo['n']} 80b={boo['nav_80bps']:.3f}x WR={boo['wr_pct']:.1f}% MDD={boo['mdd_80bps_pct']:.1f}% ===")
    rows = []
    for col in ("ta_1d","ta_3d","ta_5d","tb_3d","tb_5d","wipe_3d","wipe_5d"):
        for delta in (4.0, 6.0, 8.0, -4.0):
            dv, oo = eval_df(fdf, leg, np.where(fdf[col] == 1, delta, 0.0))
            if dv["n"] == bdv["n"] and oo["n"] == boo["n"] and abs(dv["nav_80bps"]-bdv["nav_80bps"])<1e-4 and abs(oo["nav_80bps"]-boo["nav_80bps"])<1e-4:
                continue
            rows.append((f"{col}{delta:+.0f}", dv, oo))
    rows.sort(key=lambda x: x[1]["nav_80bps"], reverse=True)
    for lbl, dv, oo in rows[:6]:
        print(f"  {lbl:12s} | DEV: N={dv['n']:2d} 80b={dv['nav_80bps']:.3f}x WR={dv['wr_pct']:4.1f}% MDD={dv['mdd_80bps_pct']:4.1f}% | OOS: N={oo['n']:2d} 80b={oo['nav_80bps']:.3f}x WR={oo['wr_pct']:4.1f}% MDD={oo['mdd_80bps_pct']:4.1f}%")
    out[leg] = {"base_dev": bdv, "base_oos": boo, "top": rows[:6]}

(OUT_DIR / "part1_20cm_wipeout.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nDone in {time.time()-t0:.1f}s")
