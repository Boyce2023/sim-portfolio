#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2d_is_frontier_polish.py
Strictly IS-only (cutoff_date='2023-12-31') test of:
  1. Combining M1=BAL_100_R10 plateau (S1/S2) x M2A=c125/c135 (Fix15/Fix20/SHD) x M3(c>=0.8)
  2. Plateau verification IN IS around BAL_100_R10 (no razor-edge overfitting!)
  3. High-WR Shield design (pushing IS WR as high as structurally possible with strong Sharpe & ex2)
  4. IS-only Dual-Rail blends (Shield x Burst)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_frontier_env import FRONTIER_DIR, S2FrontierEnv, cost_pair, rss_mb
from s2_frontier_engine import build_dual_rail_blend, simulate_s2_frontier, summarize_is_only
from step2c_is_diagnosis_and_frontier import base_cfg, eval_cfg


def main() -> None:
    t0 = time.time()
    env = S2FrontierEnv(cutoff_date="2023-12-31", load_w1a=True, load_pm=True, load_pillars=True)
    bc, sc = cost_pair(30)

    # First inspect trades of A_S1_c35_BAL_100_R10 and B_SHD_2a_c125_pe80_M2_FIX20
    c_bal = base_cfg("INSPECT_BAL100")
    c_bal["m1"]["score_min"] = 0.35
    c_bal["exits"]["MODE_1_UNIPOLAR"] = {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.18, "max_hold": 100, "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0}
    sim_bal = simulate_s2_frontier(env, c_bal, bc, sc)
    print("=== A_S1_c35_BAL_100_R10 TRADE REASONS & TOP TRADES ===", flush=True)
    print(sim_bal["trades"][["entry_date","exit_date","ticker","sw2","mode","reason","ret","hold_days"]].to_string(index=False), flush=True)

    # 1. Plateau check around BAL_100_R10 (M1 only + M3=0.80 vs M3=-0.05) + M2A Fixed/Ratchet combos
    print("\n=== STEP 2D-1: M1 PLATEAU x M2A HIGH-BAR x M3 QUALITY (ALL IS 2016-2023) ===", flush=True)
    m1_ex_variants = {
        "B90_T16_R10": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.16, "max_hold": 90, "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0},
        "B100_T18_R10": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.18, "max_hold": 100, "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0},
        "B110_T18_R10": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.18, "max_hold": 110, "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0},
        "B105_T20_R12": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.20, "max_hold": 105, "cat_sl": 0.99, "sniper_min_ret": 0.20, "ratch_trig": 0.12, "ratch_floor": 0.050, "req_ma_promo": False, "ma_conf": 0},
        "SHD_R7_F35":   {"type": "AsymTail", "chk_day": 15, "promo_ret": 0.01, "floor_ret": 0.03, "trail": 0.14, "max_hold": 65, "cat_sl": 0.99, "sniper_min_ret": 0.14, "ratch_trig": 0.07, "ratch_floor": 0.035, "req_ma_promo": False, "ma_conf": 0},
        "SHD_R8_F40":   {"type": "AsymTail", "chk_day": 18, "promo_ret": 0.01, "floor_ret": 0.03, "trail": 0.15, "max_hold": 75, "cat_sl": 0.99, "sniper_min_ret": 0.15, "ratch_trig": 0.08, "ratch_floor": 0.040, "req_ma_promo": False, "ma_conf": 0},
    }
    m2a_variants = {
        "M2A_OFF":  (False, 9.9, 80.0, {"max_s":0,"w_slot":0.0}, {"type":"Fixed","H":15}),
        "M2_F15_c125": (True, 1.25, 80.0, {"max_s":2,"w_slot":0.50,"cad":5,"max_per_day":1,"max_per_sw2":1}, {"type":"Fixed","H":15,"sniper_min_ret":0.12}),
        "M2_F20_c125": (True, 1.25, 80.0, {"max_s":2,"w_slot":0.50,"cad":5,"max_per_day":1,"max_per_sw2":1}, {"type":"Fixed","H":20,"sniper_min_ret":0.14}),
        "M2_F15_c135": (True, 1.35, 85.0, {"max_s":2,"w_slot":0.50,"cad":5,"max_per_day":1,"max_per_sw2":1}, {"type":"Fixed","H":15,"sniper_min_ret":0.12}),
        "M2_F20_c135": (True, 1.35, 85.0, {"max_s":2,"w_slot":0.50,"cad":5,"max_per_day":1,"max_per_sw2":1}, {"type":"Fixed","H":20,"sniper_min_ret":0.14}),
        "M2_F10_c125": (True, 1.25, 80.0, {"max_s":2,"w_slot":0.50,"cad":5,"max_per_day":1,"max_per_sw2":1}, {"type":"Fixed","H":10,"sniper_min_ret":0.10}),
        "M2_F20_S3":   (True, 1.20, 80.0, {"max_s":3,"w_slot":0.333,"cad":4,"max_per_day":1,"max_per_sw2":1}, {"type":"Fixed","H":20,"sniper_min_ret":0.14}),
    }

    rows = []
    sims = {}
    for m1_s_n in (1, 2, 3):
        for sc1 in (0.60, 0.95):
            for ex1_k, ex1_v in m1_ex_variants.items():
                for m2_k, (m2_en, sc2a, pe2a, sl2a, ex2_v) in m2a_variants.items():
                    for m3_en, m3_sc in [(True, 0.70), (False, 9.9)]:
                        if m1_s_n == 3 and ex1_k not in ("SHD_R7_F35", "SHD_R8_F40", "B100_T18_R10"):
                            continue
                        if sc1 == 0.95 and m1_s_n == 1 and ex1_k in ("B90_T16_R10", "B110_T18_R10"):
                            continue
                        cid = f"P_S{m1_s_n}_c{int(sc1*100)}_{ex1_k}__{m2_k}__m3{int(m3_sc*10) if m3_en else 'X'}"
                        c = base_cfg(cid, enable_m2a=m2_en, enable_m3=m3_en)
                        c["m1"]["score_min"] = sc1
                        c["m2a"]["score_min"] = sc2a
                        c["m2a"]["pe_max"] = pe2a
                        c["m3"]["score_min"] = m3_sc
                        c["slots"]["MODE_1_UNIPOLAR"] = {"max_s":m1_s_n,"w_slot":round(1.0/m1_s_n,3),"cad":5,"max_per_day":1,"max_per_sw2":1}
                        c["slots"]["MODE_2A_BULL"] = sl2a
                        c["exits"]["MODE_1_UNIPOLAR"] = ex1_v
                        c["exits"]["MODE_2A_BULL"] = ex2_v
                        r, sim = eval_cfg(env, c, bc, sc)
                        rows.append(r)
                        sims[cid] = (c, sim)

    df = pd.DataFrame(rows)
    df.to_csv(FRONTIER_DIR / "_is_polish_2016_2023.csv", index=False)
    print(f"[2D] Evaluated {len(df)} configs in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    print("\n=== TOP 15 BY RETURN (ex2 > 30%, n >= 40) ===", flush=True)
    top_r = df[(df["n"] >= 40) & (df["ex2"] > 30.0)].sort_values(["ret", "sh"], ascending=False)
    print(top_r.head(15).to_string(index=False), flush=True)

    print("\n=== TOP 15 HIGH-WR SHIELD (ret > 150%, ex2 > 40%, n >= 60) ===", flush=True)
    top_w = df[(df["n"] >= 60) & (df["ret"] > 150.0) & (df["ex2"] > 40.0)].sort_values(["wr", "sh", "ex2"], ascending=False)
    print(top_w.head(15).to_string(index=False), flush=True)

    print("\n=== TOP 15 PARETO BALANCED (pos_yr >= 6, ex2 > 60%, WR >= 58%) ===", flush=True)
    top_p = df[(df["pos_yr"] >= 6) & (df["ex2"] > 60.0) & (df["wr"] >= 58.0)].copy()
    if len(top_p):
        top_p["ps"] = top_p["wr"] * 2.0 + top_p["sh"] * 50.0 + np.log1p(top_p["ret"]) * 25.0 + np.log1p(top_p["ex2"]) * 25.0 + top_p["pos_yr"] * 8.0
        print(top_p.sort_values("ps", ascending=False).head(15).drop(columns=["ps"]).to_string(index=False), flush=True)

    # Dual-Rail Blends strictly inside IS
    sh_cids = top_w["config_id"].head(4).tolist()
    bu_cids = top_r["config_id"].head(4).tolist()
    bl_rows = []
    for c_sh in sh_cids:
        for c_bu in bu_cids:
            if c_sh == c_bu:
                continue
            for w_sh in (0.30, 0.40, 0.50):
                bid = f"BL_{int(w_sh*100)}_{int((1-w_sh)*100)}__{c_sh}__x__{c_bu}"
                bl = build_dual_rail_blend(sims[c_sh][1], sims[c_bu][1], w_sh, bid)
                st = summarize_is_only(env, bl, bc, sc)
                im, yrs = st["IS_16_23"], st["years"]
                bl_rows.append({
                    "blend_id": bid, "n": im["n"], "wr": im["wr"], "ret": im["ret"], "ex2": im["ex2"],
                    "sh": im["sharpe"], "mdd": im["mdd"],
                    "max_yr": max(v["ret"] for v in yrs.values()),
                    "pos_yr": sum(1 for v in yrs.values() if v["excess"] > 0),
                    "y17_ex": yrs["2017"]["excess"], "y19_ex": yrs["2019"]["excess"],
                    "y20_r": yrs["2020"]["ret"], "y22_r": yrs["2022"]["ret"], "y23_r": yrs["2023"]["ret"],
                })
    if bl_rows:
        df_bl = pd.DataFrame(bl_rows).sort_values(["sh", "ret"], ascending=False)
        df_bl.to_csv(FRONTIER_DIR / "_is_blends_2016_2023.csv", index=False)
        print("\n=== TOP 15 IS DUAL-RAIL BLENDS ===", flush=True)
        print(df_bl.head(15).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
