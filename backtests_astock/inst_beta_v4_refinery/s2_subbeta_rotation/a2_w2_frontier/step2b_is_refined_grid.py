#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_is_refined_grid.py
Refined IS-only (cutoff_date='2023-12-31', zero 2024-2026 data loaded!) frontier search:
  - Uses Top-K SW2 sector lock + 50-600亿 midcap growth alignment (eliminating value/bank hijack)
  - Calibrated Ratchet Profit Locks (floor +4%..+5.5% so overnight gaps preserve wins!)
  - Real score_min thresholds across [0.40, 0.90, 1.15, 1.35, 1.50]
  - Dual-Rail Shield x Burst blends strictly selected in IS (2016-2023)!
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
from s2_frontier_engine import build_dual_rail_blend, simulate_s2_frontier, summarize_is_only, summarize_window


def make_exits() -> dict[str, dict]:
    return {
        # High-WR Shield exits: Ratchet locks at +8%/+10% -> floor +4.0%/+4.5% (always closes net positive!)
        "SHD_R8_F4": {
            "type": "AsymTail", "chk_day": 15, "promo_ret": 0.03, "floor_ret": 0.03,
            "trail": 0.14, "max_hold": 60, "cat_sl": 0.99, "sniper_min_ret": 0.12,
            "ratch_trig": 0.08, "ratch_floor": 0.04, "req_ma_promo": False, "ma_conf": 2,
        },
        "SHD_R10_F45_D20": {
            "type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.025,
            "trail": 0.15, "max_hold": 65, "cat_sl": 0.99, "sniper_min_ret": 0.14,
            "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 2,
        },
        "SHD_R10_F4_D25": {
            "type": "AsymTail", "chk_day": 25, "promo_ret": 0.02, "floor_ret": 0.025,
            "trail": 0.16, "max_hold": 75, "cat_sl": 0.99, "sniper_min_ret": 0.15,
            "ratch_trig": 0.10, "ratch_floor": 0.04, "req_ma_promo": False, "ma_conf": 0,
        },
        # Balanced Growth AsymTail + W6_Sniper
        "BAL_D20_P3_T18": {
            "type": "AsymTail", "chk_day": 20, "promo_ret": 0.03, "floor_ret": 0.03,
            "trail": 0.18, "max_hold": 75, "cat_sl": 0.99, "sniper_min_ret": 0.16,
            "ratch_trig": 0.12, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 2,
        },
        # Burst Wide Runner: capture +100%..+200% monsters
        "BST_D20_WIDE": {
            "type": "AsymTail", "chk_day": 20, "promo_ret": 0.03, "floor_ret": 0.03,
            "trail": 0.22, "max_hold": 85, "cat_sl": 0.99, "sniper_min_ret": 0.22,
            "ratch_trig": 9.99, "ratch_floor": 0.03, "req_ma_promo": False, "ma_conf": 0,
        },
        "BST_D25_WIDE": {
            "type": "AsymTail", "chk_day": 25, "promo_ret": 0.03, "floor_ret": 0.03,
            "trail": 0.24, "max_hold": 95, "cat_sl": 0.99, "sniper_min_ret": 0.25,
            "ratch_trig": 9.99, "ratch_floor": 0.03, "req_ma_promo": False, "ma_conf": 0,
        },
        # Fast Chop / TMT Rebound Ratchet
        "FAST_R6_F3": {
            "type": "AsymTail", "chk_day": 10, "promo_ret": 0.02, "floor_ret": 0.02,
            "trail": 0.10, "max_hold": 25, "cat_sl": 0.99, "sniper_min_ret": 0.10,
            "ratch_trig": 0.06, "ratch_floor": 0.03, "req_ma_promo": False, "ma_conf": 0,
        },
        "FIXED_20": {"type": "Fixed", "H": 20, "sniper_min_ret": 0.14},
    }


def main() -> None:
    t0 = time.time()
    env = S2FrontierEnv(cutoff_date="2023-12-31", load_w1a=True, load_pm=True, load_pillars=True)
    bc, sc = cost_pair(30)
    ex_p = make_exits()

    configs: list[dict] = []

    # 1. Refined Single-Leg Grid (Top-K SW2 x Midcap Growth x Real Score Gates x Calibrated Exits)
    for m1_k, m1_sl in [
        ("S1", {"max_s": 1, "w_slot": 1.00, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}),
        ("S2", {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}),
    ]:
        for topk in (6, 10, 15):
            for sc1 in (0.60, 1.05, 1.25):
                for ex1 in ("SHD_R10_F45_D20", "SHD_R10_F4_D25", "BAL_D20_P3_T18", "BST_D20_WIDE", "BST_D25_WIDE"):
                    for m2a_tag, m2a_en, sc2a, sl2a, ex2a in [
                        ("M2A_OFF", False, 9.9, {"max_s": 0, "w_slot": 0.0}, "FIXED_20"),
                        ("M2A_2S_c115", True, 1.15, {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}, "SHD_R10_F45_D20"),
                        ("M2A_2S_c130", True, 1.30, {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}, "SHD_R10_F4_D25"),
                        ("M2A_2S_BAL", True, 1.10, {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}, "BAL_D20_P3_T18"),
                    ]:
                        cid = f"R_{m1_k}_k{topk}_c{int(sc1*100)}_{ex1}__{m2a_tag}"
                        configs.append({
                            "config_id": cid,
                            "gap_lo": -0.035, "gap_hi": 0.048,
                            "use_w6": True, "use_ind_exit": True,
                            "enable_m2a": m2a_en, "enable_m2b": False, "enable_m3": True,
                            "enable_mtmt": False, "mtmt_in_bear": False, "bear_cut_weak": False,
                            "m1": {"pe_max": 140.0, "r20_max": 0.20, "r5_max": 0.06, "pma_min": 0.40, "score_min": sc1, "top_k_sw2": topk, "w_sec": 0.85, "w_mid": 0.35, "w_val": 0.20, "w_cap": 0.15},
                            "m2a": {"pe_max": 120.0, "r20_max": 0.18, "r5_max": 0.05, "score_min": sc2a, "top_k_sw2": max(topk, 10), "w_sec": 0.75, "w_mid": 0.30},
                            "m3": {"score_min": -0.05},
                            "slots": {
                                "MODE_1_UNIPOLAR": m1_sl,
                                "MODE_2A_BULL": sl2a,
                                "MODE_3_PHARMA": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                                "MODE_3_CONS": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                                "MODE_3_DIV": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                            },
                            "exits": {
                                "MODE_1_UNIPOLAR": ex_p[ex1],
                                "MODE_2A_BULL": ex_p[ex2a],
                                "MODE_3_PHARMA": {"type": "Fixed", "H": 5},
                                "MODE_3_CONS": {"type": "Fixed", "H": 5},
                                "MODE_3_DIV": {"type": "Fixed", "H": 5},
                            },
                        })

    # 2. High-WR Shield Focus + TMT Rebound + Chop Sniper (testing higher score gates & TMT rebound!)
    for m1_k, m1_sl in [("S1", {"max_s": 1, "w_slot": 1.00, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}), ("S2", {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1})]:
        for sc1 in (1.15, 1.30, 1.45):
            for m2a_en, sc2a in [(False, 9.9), (True, 1.25), (True, 1.40)]:
                for mtmt_en, mtmt_bear, sc_tmt in [(False, False, 9.9), (True, False, 0.70), (True, True, 0.90)]:
                    for m3_en in (True, False):
                        cid = f"SH_{m1_k}_c{int(sc1*100)}_m2a{int(sc2a*100) if m2a_en else 0}_tmt{'B' if mtmt_bear else ('C' if mtmt_en else '0')}_m3{int(m3_en)}"
                        configs.append({
                            "config_id": cid,
                            "gap_lo": -0.030, "gap_hi": 0.042,
                            "use_w6": True, "use_ind_exit": True,
                            "enable_m2a": m2a_en, "enable_m2b": False, "enable_m3": m3_en,
                            "enable_mtmt": mtmt_en, "mtmt_in_bear": mtmt_bear, "mtmt_stab_r5": -0.02, "bear_cut_weak": False,
                            "m1": {"pe_max": 140.0, "r20_max": 0.18, "r5_max": 0.055, "pma_min": 0.42, "score_min": sc1, "top_k_sw2": 8, "w_sec": 0.85, "w_mid": 0.35, "w_val": 0.20, "w_cap": 0.15},
                            "m2a": {"pe_max": 120.0, "r20_max": 0.16, "r5_max": 0.05, "score_min": sc2a, "top_k_sw2": 10, "w_sec": 0.75, "w_mid": 0.30},
                            "m3": {"score_min": 0.20},
                            "mtmt": {"score_min": sc_tmt, "req_ab10": False},
                            "slots": {
                                "MODE_1_UNIPOLAR": m1_sl,
                                "MODE_2A_BULL": {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
                                "MODE_TMT_OVERSOLD": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
                                "MODE_3_PHARMA": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                                "MODE_3_CONS": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                                "MODE_3_DIV": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                            },
                            "exits": {
                                "MODE_1_UNIPOLAR": ex_p["SHD_R8_F4"],
                                "MODE_2A_BULL": ex_p["SHD_R8_F4"],
                                "MODE_TMT_OVERSOLD": ex_p["FAST_R6_F3"],
                                "MODE_3_PHARMA": {"type": "Fixed", "H": 5},
                                "MODE_3_CONS": {"type": "Fixed", "H": 5},
                                "MODE_3_DIV": {"type": "Fixed", "H": 5},
                            },
                        })

    print(f"[IS Refined Grid] Running {len(configs)} configs strictly inside IS (2016-2023)...", flush=True)
    rows = []
    sims = {}
    for cfg in configs:
        sim = simulate_s2_frontier(env, cfg, buy_cost=bc, sell_cost=sc)
        st = summarize_is_only(env, sim, bc, sc)
        is_m = st["IS_16_23"]
        yrs = st["years"]
        max_yr_ret = max((v.get("ret") or -999.0) for v in yrs.values())
        pos_ex_yrs = sum(1 for v in yrs.values() if (v.get("excess") or -999.0) > 0)
        rows.append({
            "config_id": cfg["config_id"],
            "n": is_m.get("n", 0),
            "IS1623_ret": is_m.get("ret", 0.0),
            "IS1623_ex": is_m.get("excess", 0.0),
            "IS1623_wr": is_m.get("wr") or 0.0,
            "IS1623_mean": is_m.get("mean") or 0.0,
            "IS1623_pl": is_m.get("pl") or 0.0,
            "IS1623_mdd": is_m.get("mdd", 0.0),
            "IS1623_sharpe": is_m.get("sharpe", 0.0),
            "IS1623_ex2": is_m.get("ex2", 0.0),
            "IS2123_ret": st["IS_21_23"].get("ret", 0.0),
            "IS2123_wr": st["IS_21_23"].get("wr") or 0.0,
            "IS_max_yr_ret": max_yr_ret,
            "IS_pos_ex_yrs": pos_ex_yrs,
            "yr2017_ex": yrs["2017"].get("excess", 0.0),
            "yr2019_ex": yrs["2019"].get("excess", 0.0),
            "yr2020_ret": yrs["2020"].get("ret", 0.0),
            "yr2023_ret": yrs["2023"].get("ret", 0.0),
        })
        sims[cfg["config_id"]] = (cfg, sim)

    df = pd.DataFrame(rows)
    df.to_csv(FRONTIER_DIR / "_is_refined_grid_2016_2023.csv", index=False)
    print(f"[IS Refined Grid DONE] {len(df)} configs in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    valid = df[(df["n"] >= 30) & (df["IS1623_ex2"] > 10.0) & (df["IS1623_ret"] > 80.0)].copy()
    print(f"  Valid IS configs (n>=30, ex2>10%, ret>80%): {len(valid)}", flush=True)

    print("\n=== IS (2016-2023) TOP 15 HIGH-WR SHIELD ===", flush=True)
    sh = valid.sort_values(["IS1623_wr", "IS1623_sharpe", "IS1623_ret"], ascending=[False, False, False]).head(15)
    print(sh[["config_id","n","IS1623_wr","IS1623_ret","IS1623_ex2","IS1623_sharpe","IS1623_mdd","IS_pos_ex_yrs","yr2017_ex","yr2019_ex","yr2020_ret","yr2023_ret"]].to_string(index=False), flush=True)

    print("\n=== IS (2016-2023) TOP 15 HIGH-BURST / MAX-YEAR ===", flush=True)
    bu = valid.sort_values(["IS_max_yr_ret", "IS1623_ret", "IS1623_ex2"], ascending=[False, False, False]).head(15)
    print(bu[["config_id","n","IS1623_wr","IS1623_ret","IS1623_ex2","IS1623_sharpe","IS1623_mdd","IS_max_yr_ret","yr2017_ex","yr2019_ex","yr2020_ret","yr2023_ret"]].to_string(index=False), flush=True)

    print("\n=== IS (2016-2023) TOP 15 BALANCED PARETO (WR >= 60% & High Ret/Sharpe) ===", flush=True)
    par = valid[valid["IS1623_wr"] >= 58.0].copy()
    par["sc"] = par["IS1623_wr"] * 2.5 + par["IS1623_sharpe"] * 45.0 + np.log1p(par["IS1623_ret"]) * 25.0 + np.log1p(par["IS1623_ex2"]) * 20.0 + par["IS_pos_ex_yrs"] * 5.0
    print(par.sort_values("sc", ascending=False).head(15)[["config_id","n","IS1623_wr","IS1623_ret","IS1623_ex2","IS1623_sharpe","IS1623_mdd","IS_max_yr_ret","yr2017_ex","yr2019_ex","yr2020_ret","yr2023_ret"]].to_string(index=False), flush=True)

    # Also test IS-only Dual-Rail Blends of Top Shield x Top Burst!
    sh_cids = sh["config_id"].head(4).tolist()
    bu_cids = bu["config_id"].head(4).tolist()
    bl_rows = []
    for c_sh in sh_cids:
        for c_bu in bu_cids:
            if c_sh == c_bu:
                continue
            for w_sh in (0.30, 0.40, 0.50):
                bid = f"BL_{int(w_sh*100)}_{int((1-w_sh)*100)}__{c_sh[:22]}_x_{c_bu[:22]}"
                bl = build_dual_rail_blend(sims[c_sh][1], sims[c_bu][1], w_sh, bid)
                st = summarize_is_only(env, bl, bc, sc)
                im = st["IS_16_23"]
                yrs = st["years"]
                bl_rows.append({
                    "blend_id": bid, "c_sh": c_sh, "c_bu": c_bu, "w_sh": w_sh,
                    "n": im.get("n", 0), "IS1623_wr": im.get("wr") or 0, "IS1623_ret": im.get("ret", 0),
                    "IS1623_ex2": im.get("ex2", 0), "IS1623_sharpe": im.get("sharpe", 0), "IS1623_mdd": im.get("mdd", 0),
                    "IS_max_yr": max((v.get("ret") or -999) for v in yrs.values()),
                    "yr2017_ex": yrs["2017"].get("excess", 0), "yr2019_ex": yrs["2019"].get("excess", 0),
                    "yr2020_ret": yrs["2020"].get("ret", 0), "yr2023_ret": yrs["2023"].get("ret", 0),
                })
    if bl_rows:
        df_bl = pd.DataFrame(bl_rows).sort_values(["IS1623_wr", "IS1623_ret"], ascending=False)
        print("\n=== IS (2016-2023) TOP 10 DUAL-RAIL BLENDS ===", flush=True)
        print(df_bl.head(10).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
