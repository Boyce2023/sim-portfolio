#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_r1c_is_val_deep_audit.py — Check EW/S2/S1 across amt cutoffs, threshold plateau & Mid-Washout fusion strictly <= 2025-06-30."""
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
from _scorecard_human import compute_sc_human
from _exits_and_cooldown_r2 import eval_d15_r2, simulate_r2_exits

hub = load_price_hub(end_cutoff="2025-06-30")
d = hub["d"]
sh = build_sell_helpers(d, strict_dt_close=True)
df_a = pd.read_parquet(R2_DIR / "_cache/liq08_is_val.parquet")
g16_a = (df_a["d8_mkt_ew_ret_5d"] > -0.03) & (df_a["d8_mkt_zhaban_rate_t"] < 0.36)

sub_a = df_a[g16_a & (df_a["sc_human"] >= 79.0)].copy().reset_index(drop=True)
sub_a = simulate_r2_exits(sh, sub_a, ["TP16_D7_3DLOW", "TP16_F8_D7", "TP16_F9_D7", "TP20_F8_D7"])
p_a = {"IS": ("2020-08-24", "2023-12-31", None), "VAL": ("2024-01-01", "2025-06-30", "short"), "TOT": ("2020-08-24", "2025-06-30", "short")}

print("=== 1. EW / S1 / S2 AUDIT FOR amt CUTOFFS (sc>=82, TP16_F8_D7, cd=20) ===")
for nm, m in [("amt>=1.5", sub_a["amt_t_yi"] >= 1.5), ("amt>=1.2", sub_a["amt_t_yi"] >= 1.2), ("amt>=1.0", sub_a["amt_t_yi"] >= 1.0), ("amt>=0.8", sub_a["amt_t_yi"] >= 0.8), ("amt[0.8,3.5]", (sub_a["amt_t_yi"] >= 0.8) & (sub_a["amt_t_yi"] <= 3.5))]:
    ev = eval_d15_r2(sub_a[m & (sub_a["sc_human"] >= 82)], "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
    for k in ("IS", "VAL", "TOT"):
        c = ev[k]["costs"]["30bps"]
        s1, s2 = c["s1"], c["s2"]
        print(f"  {nm:12s} {k:3s} | EW:d={c['ew_days']:2d},m={c['ew_mean_pct']:+5.2f}%,wr={c['ew_wr_pct']:4.1f}%,{c['ew_mult']:4.2f}x | S1:n={s1['n']:2d},wr={s1['wr_pct']:4.1f}%,m={s1['mean_pct']:+5.2f}%,{s1['mult']:4.2f}x(ex3={s1['ex3_mult']:4.2f}x,mdd={s1['mdd_pct']:4.1f}%) | S2:n={s2['n']:2d},wr={s2['wr_pct']:4.1f}%,m={s2['mean_pct']:+5.2f}%,{s2['mult']:4.2f}x")

print("\n=== 2. THRESHOLD PLATEAU S1/S2/EW AT amt>=1.5 vs amt>=0.8 (TP16_F8_D7, cd=20) ===")
for nm, m in [("amt>=1.5", sub_a["amt_t_yi"] >= 1.5), ("amt>=0.8", sub_a["amt_t_yi"] >= 0.8)]:
    print(f"  [{nm}]")
    for thr in (80, 81, 82, 83, 84, 85):
        ev = eval_d15_r2(sub_a[m & (sub_a["sc_human"] >= thr)], "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
        ti, tv, tt = ev["IS"]["costs"]["30bps"], ev["VAL"]["costs"]["30bps"], ev["TOT"]["costs"]["30bps"]
        print(f"    >={thr} | IS S1:{ti['s1']['mult']:4.2f}x(wr={ti['s1']['wr_pct']:4.1f}%) S2:{ti['s2']['mult']:4.2f}x EW:{ti['ew_mult']:4.2f}x(m={ti['ew_mean_pct']:+5.2f}%) | VAL S1:{tv['s1']['mult']:4.2f}x(wr={tv['s1']['wr_pct']:4.1f}%) S2:{tv['s2']['mult']:4.2f}x EW:{tv['ew_mult']:4.2f}x(m={tv['ew_mean_pct']:+5.2f}%) | TOT S1:{tt['s1']['mult']:4.2f}x S2:{tt['s2']['mult']:4.2f}x")

print("\n=== 3. PULL_DD & MID-WASHOUT REWARD AUDIT INSIDE Liq08 (ALL <= 2025-06-30) ===")
sub_all = df_a[g16_a & (df_a["amt_t_yi"] >= 0.8) & (df_a["sc_human"] >= 76.0)].copy().reset_index(drop=True)
sub_all = simulate_r2_exits(sh, sub_all, ["TP16_F8_D7"])
for lo, hi in [(-0.08, 0.0), (-0.14, -0.08), (-0.20, -0.14), (-0.28, -0.20), (-0.55, -0.28)]:
    m = (sub_all["pull_dd_pct"] >= lo) & (sub_all["pull_dd_pct"] < hi) & (sub_all["sc_human"] >= 80)
    mi = m & (sub_all["date"] <= "2023-12-31")
    mv = m & (sub_all["date"] >= "2024-01-01") & ~((sub_all["date"] >= "2024-09-24") & (sub_all["date"] <= "2024-10-15"))
    print(f"  dd [{lo*100:.0f}%,{hi*100:.0f}%) | IS cand={mi.sum():3d}, m={sub_all.loc[mi,'TP16_F8_D7_ret'].mean()*100:+5.2f}%, wr={(sub_all.loc[mi,'TP16_F8_D7_ret']>0.003).mean()*100:4.1f}% | VAL cand={mv.sum():3d}, m={sub_all.loc[mv,'TP16_F8_D7_ret'].mean()*100:+5.2f}%, wr={(sub_all.loc[mv,'TP16_F8_D7_ret']>0.003).mean()*100:4.1f}%")

# Test adding gentle Mid-Washout Human-Consensus term (dd in [-26%, -13%] & dma20 <= 0 & rturn < 9.5% & vpk < 0.36 -> +3) vs Track A-R2
mw_bonus = np.where((sub_all["pull_dd_pct"] <= -0.13) & (sub_all["pull_dd_pct"] >= -0.26) & (sub_all["d2_dist_ma20"] <= 0.01) & (sub_all["cs_real_turn"] < 9.5) & (sub_all["d2_vol_ratio_pk"] < 0.38), 4.0, 0.0)
sub_all["sc_human_mw"] = np.clip(sub_all["sc_human"] + mw_bonus, 0.0, 100.0)
for thr in (82, 83, 84):
    ev = eval_d15_r2(sub_all[(sub_all["amt_t_yi"] >= 1.5) & (sub_all["sc_human_mw"] >= thr)], "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human_mw", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
    ti, tv, tt = ev["IS"]["costs"]["30bps"], ev["VAL"]["costs"]["30bps"], ev["TOT"]["costs"]["30bps"]
    print(f"  MidWash(amt>=1.5) >={thr} | IS S1:n={ti['s1']['n']:2d},{ti['s1']['mult']:4.2f}x(wr={ti['s1']['wr_pct']:4.1f}%) S2:{ti['s2']['mult']:4.2f}x | VAL S1:n={tv['s1']['n']:2d},{tv['s1']['mult']:4.2f}x(wr={tv['s1']['wr_pct']:4.1f}%) S2:{tv['s2']['mult']:4.2f}x | TOT S1:{tt['s1']['mult']:4.2f}x(ex3={tt['s1']['ex3_mult']:4.2f}x)")
    ev08 = eval_d15_r2(sub_all[(sub_all["amt_t_yi"] >= 0.8) & (sub_all["sc_human_mw"] >= thr)], "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human_mw", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
    ti, tv, tt = ev08["IS"]["costs"]["30bps"], ev08["VAL"]["costs"]["30bps"], ev08["TOT"]["costs"]["30bps"]
    print(f"  MidWash(amt>=0.8) >={thr} | IS S1:n={ti['s1']['n']:2d},{ti['s1']['mult']:4.2f}x(wr={ti['s1']['wr_pct']:4.1f}%) S2:{ti['s2']['mult']:4.2f}x | VAL S1:n={tv['s1']['n']:2d},{tv['s1']['mult']:4.2f}x(wr={tv['s1']['wr_pct']:4.1f}%) S2:{tv['s2']['mult']:4.2f}x | TOT S1:{tt['s1']['mult']:4.2f}x(ex3={tt['s1']['ex3_mult']:4.2f}x)")
