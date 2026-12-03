#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_r1b_is_val_plateau.py — Fast IS+VAL (<=2025-06-30) plateau, neighborhood, amt<1.5 audit & mid-washout check."""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import numpy as np, pandas as pd

SIM = Path("sim-portfolio")
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
R2_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2"
sys.path.extend([str(OLD500), str(R1_DIR), str(R2_DIR)])

from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers
from _scorecard_human import compute_sc_human, compute_sc_deep_quant
from _exits_and_cooldown_r2 import R2_EXIT_SPECS, eval_d15_r2, simulate_mtm_daily_cd, simulate_r2_exits

R2_EXIT_SPECS["TP15_F8_D7"] = dict(tp=0.15, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None)
R2_EXIT_SPECS["TP18_F8_D7"] = dict(tp=0.18, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=11, zt_mode="ride_pass", arm_h=None, trail_dd=None)
R2_EXIT_SPECS["TP16_F7_D7"] = dict(tp=0.16, hard_stop=0.07, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None)
R2_EXIT_SPECS["TP16_F10_D7"] = dict(tp=0.16, hard_stop=0.10, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None)
R2_EXIT_SPECS["TP16_F8_D8"] = dict(tp=0.16, hard_stop=0.08, use_3dlow=False, stall_day=8, max_hold=11, zt_mode="ride_pass", arm_h=None, trail_dd=None)
R2_EXIT_SPECS["TP16_F8_NO_STALL"] = dict(tp=0.16, hard_stop=0.08, use_3dlow=False, stall_day=0, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None)

hub = load_price_hub(end_cutoff="2025-06-30")
d = hub["d"]
sh = build_sell_helpers(d, strict_dt_close=True)
df_a = pd.read_parquet(R2_DIR / "_cache/liq08_is_val.parquet")
dd_cols = [c for c in df_a.columns if "dd" in c.lower()]
print("Liq08 dd cols:", dd_cols)
if dd_cols:
    c0 = [c for c in dd_cols if "pk" in c] or dd_cols
    print(f"Liq08 {c0[0]} min/p5/p50/max:", round(df_a[c0[0]].min(), 3), round(df_a[c0[0]].quantile(0.05), 3), round(df_a[c0[0]].median(), 3), round(df_a[c0[0]].max(), 3))

df_w = pd.read_parquet(R1_DIR / "_cache/wide_pool_enriched_20250630.parquet")
print("Wide pool dd_t min/p5/p50/max:", round(df_w["dd_t"].min(), 3), round(df_w["dd_t"].quantile(0.05), 3), round(df_w["dd_t"].median(), 3), round(df_w["dd_t"].max(), 3))

g16_a = (df_a["d8_mkt_ew_ret_5d"] > -0.03) & (df_a["d8_mkt_zhaban_rate_t"] < 0.36)
sub_a = df_a[g16_a & (df_a["sc_human"] >= 79.0)].copy().reset_index(drop=True)
rules = ["TP16_F7_D7", "TP16_F8_D7", "TP16_F9_D7", "TP16_F10_D7", "TP15_F8_D7", "TP18_F8_D7", "TP16_F8_D8", "TP16_F8_NO_STALL", "TP16_D7_3DLOW"]
sub_a = simulate_r2_exits(sh, sub_a, rules)
p_a = {"IS": ("2020-08-24", "2023-12-31", None), "VAL": ("2024-01-01", "2025-06-30", "short"), "TOT": ("2020-08-24", "2025-06-30", "short")}

print("\n=== THRESHOLD PLATEAU (TP16_F8_D7, cd=20) ===")
for ac_nm, ac_m in [("amt>=1.5", sub_a["amt_t_yi"] >= 1.5), ("amt>=1.2", sub_a["amt_t_yi"] >= 1.2), ("amt>=1.0", sub_a["amt_t_yi"] >= 1.0), ("amt>=0.8", sub_a["amt_t_yi"] >= 0.8), ("amt[0.8,3.5]", (sub_a["amt_t_yi"] >= 0.8) & (sub_a["amt_t_yi"] <= 3.5))]:
    print(f" [{ac_nm}]")
    for thr in (79, 80, 81, 82, 83, 84, 85):
        ev = eval_d15_r2(sub_a[ac_m & (sub_a["sc_human"] >= thr)], "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
        is1, v1, t1 = ev["IS"]["costs"]["30bps"]["s1"], ev["VAL"]["costs"]["30bps"]["s1"], ev["TOT"]["costs"]["30bps"]["s1"]
        print(f"  >={thr} | IS:n={is1['n']:2d},wr={is1['wr_pct']:4.1f}%,m={is1['mean_pct']:+5.2f}%,{is1['mult']:5.2f}x | VAL:n={v1['n']:2d},wr={v1['wr_pct']:4.1f}%,m={v1['mean_pct']:+5.2f}%,{v1['mult']:4.2f}x | TOT:{t1['mult']:5.2f}x(ex3={t1['ex3_mult']:4.2f}x,mdd={t1['mdd_pct']:4.1f}%)")

print("\n=== EXIT NEIGHBORHOOD (amt>=0.8 & amt>=1.5, sc>=82, cd=20) ===")
for ac_nm, ac_m in [("amt>=1.5", sub_a["amt_t_yi"] >= 1.5), ("amt>=0.8", sub_a["amt_t_yi"] >= 0.8)]:
    print(f" [{ac_nm}]")
    for r in rules:
        ev = eval_d15_r2(sub_a[ac_m & (sub_a["sc_human"] >= 82)], f"{r}_ret", f"{r}_ex", f"{r}_rsn", "sc_human", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
        is1, v1, t1 = ev["IS"]["costs"]["30bps"]["s1"], ev["VAL"]["costs"]["30bps"]["s1"], ev["TOT"]["costs"]["30bps"]["s1"]
        print(f"  {r:16s} | IS:n={is1['n']:2d},wr={is1['wr_pct']:4.1f}%,m={is1['mean_pct']:+5.2f}%,{is1['mult']:5.2f}x | VAL:n={v1['n']:2d},wr={v1['wr_pct']:4.1f}%,m={v1['mean_pct']:+5.2f}%,{v1['mult']:4.2f}x | TOT:{t1['mult']:5.2f}x(ex3={t1['ex3_mult']:4.2f}x,mdd={t1['mdd_pct']:4.1f}%)")

print("\n=== DIFF TRADES IN amt [0.8, 1.5) (sc>=82, TP16_F8_D7, cd=20) ===")
_, leg08 = simulate_mtm_daily_cd(sub_a[(sub_a["amt_t_yi"] >= 0.8) & (sub_a["sc_human"] >= 82)], d, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", rt_bps=30.0, cooldown_days=20)
small_tr = leg08[leg08["amt_t_yi"] < 1.5]
for r in small_tr.itertuples():
    print(f"  {r.entry_date}..{r.exit_date} {r.code} {r.pit_name:6s} sc={r.score:5.1f} amt={r.amt_t_yi:4.2f} turn={r.real_turn:4.1f}% net={r.net_ret_pct:+6.2f}% {r.exit_rsn}")
print("  Exit reason summary (amt>=0.8, n=%d): %s" % (len(leg08), leg08["exit_rsn"].value_counts().to_dict()))

# Test Mid-Washout Hybrid inside wide_pool_enriched
w = df_w.copy()
if "d2_dd_pk_t" not in w.columns and "dd_t" in w.columns: w["d2_dd_pk_t"] = w["dd_t"]
if "d2_vol_ratio_pk" not in w.columns and "vpk" in w.columns: w["d2_vol_ratio_pk"] = w["vpk"]
if "d8_mkt_ew_ret_5d" not in w.columns and "mew5" in w.columns: w["d8_mkt_ew_ret_5d"] = w["mew5"]
if "d8_mkt_zhaban_rate_t" not in w.columns and "zb" in w.columns: w["d8_mkt_zhaban_rate_t"] = w["zb"]
w["sc_human_w"], _ = compute_sc_human(w)
w["sc_deep_quant"], _ = compute_sc_deep_quant(w)

# Check if Track A (amt>=0.8, sc_human>=82) + Track B-Fixed (WITH_G16, sc_deep_quant>=76) under VAL-only regime vs all-period TP16_F8_D7
a_sel = sub_a[(sub_a["amt_t_yi"] >= 0.8) & (sub_a["sc_human"] >= 82)].copy()
a_sel["rk_hyb"] = 100.0 + a_sel["sc_human"]
sub_b = w[((w["mew5"] > -0.03) & (w["zb"] < 0.36)) & (w["sc_deep_quant"] >= 76.0)].copy().reset_index(drop=True)
sub_b = simulate_r2_exits(sh, sub_b, ["TP16_F8_D7"])
sub_b["rk_hyb"] = sub_b["sc_deep_quant"]
cols = ["date", "code", "buy_ti_hub", "j_hub", "amt_t_yi", "rk_hyb", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn"]
hyb_24 = pd.concat([a_sel[cols], sub_b[sub_b["date"] >= "2024-01-01"][cols]], ignore_index=True).sort_values(["buy_ti_hub", "rk_hyb"], ascending=[True, False]).drop_duplicates(["date", "code"])
ev_h24 = eval_d15_r2(hyb_24, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "rk_hyb", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
print("\n=== TRACK A-R2 (All-Modern) + TRACK B-FIXED (2024+ Quant Regime Only) ===", {k: v["costs"]["30bps"]["s1"] for k, v in ev_h24.items()})

# Check Mid-Washout dd cutoffs on wide_pool with sc_human_w >= 82
print("\n=== MID-WASHOUT WIDENING ON WIDE POOL (amt>=0.8, sc_human>=82, TP16_F8_D7, cd=20) ===")
for dd_lo in (-0.16, -0.20, -0.24, -0.28):
    sub_w = w[((w["mew5"] > -0.03) & (w["zb"] < 0.36)) & (w["amt_t_yi"] >= 0.8) & (w["dd_t"] >= dd_lo) & (w["dd_t"] <= -0.04) & (w["sc_human_w"] >= 82.0)].copy().reset_index(drop=True)
    sub_w = simulate_r2_exits(sh, sub_w, ["TP16_F8_D7"])
    ev = eval_d15_r2(sub_w, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human_w", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
    is1, v1, t1 = ev["IS"]["costs"]["30bps"]["s1"], ev["VAL"]["costs"]["30bps"]["s1"], ev["TOT"]["costs"]["30bps"]["s1"]
    print(f"  Wide dd>={dd_lo:.2f} (cand={len(sub_w):3d}) | IS:n={is1['n']:2d},wr={is1['wr_pct']:4.1f}%,{is1['mult']:4.2f}x | VAL:n={v1['n']:2d},wr={v1['wr_pct']:4.1f}%,m={v1['mean_pct']:+5.2f}%,{v1['mult']:4.2f}x | TOT:{t1['mult']:4.2f}x(ex3={t1['ex3_mult']:4.2f}x,mdd={t1['mdd_pct']:4.1f}%)")
