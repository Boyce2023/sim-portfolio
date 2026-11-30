#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2c_is_diagnosis_and_frontier.py
Strictly IS-only (cutoff_date='2023-12-31', ZERO 2024-2026 loaded!) systematic axis scan:
  Axis A: Pure M1 (+M3) Concentration x Score_Min x MaxHold/Ratchet/Promo Exit
  Axis B: Broad-Bull M2A trigger & score gate (fixing 2017/2019/2020 without 2022 bear traps)
  Axis C: M3 Defense + Chop M2B + TMT Oversold Rebound additive/WR impact
  Axis D: Combined Shield / Balanced / Burst + Dual-Rail Pareto frontier strictly in IS!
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


def eval_cfg(env: S2FrontierEnv, cfg: dict, bc: float, sc: float) -> tuple[dict, dict]:
    sim = simulate_s2_frontier(env, cfg, buy_cost=bc, sell_cost=sc)
    st = summarize_is_only(env, sim, bc, sc)
    im, yrs = st["IS_16_23"], st["years"]
    row = {
        "config_id": cfg["config_id"],
        "n": im.get("n", 0),
        "wr": im.get("wr") or 0.0,
        "ret": im.get("ret", 0.0),
        "ex": im.get("excess", 0.0),
        "ex2": im.get("ex2", 0.0),
        "pl": im.get("pl") or 0.0,
        "mdd": im.get("mdd", 0.0),
        "sh": im.get("sharpe", 0.0),
        "max_yr": max((v.get("ret") or -999.0) for v in yrs.values()),
        "pos_yr": sum(1 for v in yrs.values() if (v.get("excess") or -999.0) > 0),
        "y17_ex": yrs["2017"].get("excess", 0.0),
        "y19_ex": yrs["2019"].get("excess", 0.0),
        "y20_r": yrs["2020"].get("ret", 0.0),
        "y21_r": yrs["2021"].get("ret", 0.0),
        "y22_r": yrs["2022"].get("ret", 0.0),
        "y23_r": yrs["2023"].get("ret", 0.0),
    }
    return row, sim


def base_cfg(cid: str, **kw) -> dict:
    d = {
        "config_id": cid, "gap_lo": -0.035, "gap_hi": 0.050,
        "use_w6": True, "use_ind_exit": True,
        "enable_m2a": False, "enable_m2b": False, "enable_m3": True,
        "enable_mtmt": False, "mtmt_in_bear": False, "bear_cut_weak": False,
        "m1": {"pe_max": 90.0, "r20_max": 0.18, "r5_max": 0.06, "pma_min": 0.40, "score_min": 0.35, "w_sec": 0.45},
        "m2a": {"pe_max": 80.0, "r20_max": 0.16, "r5_max": 0.05, "score_min": 0.50},
        "m2b": {"pe_max": 70.0, "r20_max": 0.10, "r5_max": 0.04, "score_min": 0.60},
        "m3": {"score_min": -0.05},
        "mtmt": {"score_min": 0.55, "req_ab10": False},
        "slots": {
            "MODE_1_UNIPOLAR": {"max_s": 1, "w_slot": 1.0, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
            "MODE_2A_BULL": {"max_s": 2, "w_slot": 0.5, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
            "MODE_2B_CHOP": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
            "MODE_TMT_OVERSOLD": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
            "MODE_3_PHARMA": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
            "MODE_3_CONS": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
            "MODE_3_DIV": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
        },
        "exits": {
            "MODE_1_UNIPOLAR": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.05, "floor_ret": 0.03, "trail": 0.22, "max_hold": 85, "cat_sl": 0.99, "sniper_min_ret": 0.20, "ratch_trig": 9.99, "ratch_floor": 0.02, "req_ma_promo": False, "ma_conf": 0},
            "MODE_2A_BULL": {"type": "AsymTail", "chk_day": 15, "promo_ret": 0.02, "floor_ret": 0.025, "trail": 0.14, "max_hold": 55, "cat_sl": 0.99, "sniper_min_ret": 0.12, "ratch_trig": 0.08, "ratch_floor": 0.04, "req_ma_promo": False, "ma_conf": 2},
            "MODE_2B_CHOP": {"type": "AsymTail", "chk_day": 10, "promo_ret": 0.02, "floor_ret": 0.02, "trail": 0.10, "max_hold": 25, "cat_sl": 0.99, "sniper_min_ret": 0.10, "ratch_trig": 0.06, "ratch_floor": 0.03, "req_ma_promo": False, "ma_conf": 0},
            "MODE_TMT_OVERSOLD": {"type": "AsymTail", "chk_day": 10, "promo_ret": 0.02, "floor_ret": 0.02, "trail": 0.12, "max_hold": 30, "cat_sl": 0.99, "sniper_min_ret": 0.12, "ratch_trig": 0.07, "ratch_floor": 0.035, "req_ma_promo": False, "ma_conf": 0},
            "MODE_3_PHARMA": {"type": "Fixed", "H": 5},
            "MODE_3_CONS": {"type": "Fixed", "H": 5},
            "MODE_3_DIV": {"type": "Fixed", "H": 5},
        },
    }
    d.update(kw)
    return d


def main() -> None:
    t0 = time.time()
    env = S2FrontierEnv(cutoff_date="2023-12-31", load_w1a=True, load_pm=True, load_pillars=True)
    bc, sc = cost_pair(30)

    # Check score distribution in STATE_1 & STATE_2_BULL quickly!
    # Run Axis A: Pure M1 (+M3)
    print("\n=== AXIS A: PURE M1 (+M3) VARIATIONS (IS 2016-2023) ===", flush=True)
    m1_exits = {
        "WIDE_85": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.05, "floor_ret": 0.03, "trail": 0.22, "max_hold": 85, "cat_sl": 0.99, "sniper_min_ret": 0.20, "ratch_trig": 9.99, "ratch_floor": 0.02, "req_ma_promo": False, "ma_conf": 0},
        "WIDE_120": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.03, "floor_ret": 0.03, "trail": 0.22, "max_hold": 120, "cat_sl": 0.99, "sniper_min_ret": 0.22, "ratch_trig": 9.99, "ratch_floor": 0.02, "req_ma_promo": False, "ma_conf": 0},
        "WIDE_120_R10": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.03, "floor_ret": 0.03, "trail": 0.22, "max_hold": 120, "cat_sl": 0.99, "sniper_min_ret": 0.22, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0},
        "SHD_R8_F4": {"type": "AsymTail", "chk_day": 18, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.15, "max_hold": 70, "cat_sl": 0.99, "sniper_min_ret": 0.14, "ratch_trig": 0.08, "ratch_floor": 0.04, "req_ma_promo": False, "ma_conf": 1},
        "BAL_100_R10": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.18, "max_hold": 100, "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0},
    }
    ax_a = []
    for sl_lbl, sl in [("S1", {"max_s":1,"w_slot":1.0,"cad":5,"max_per_day":1,"max_per_sw2":1}), ("S2", {"max_s":2,"w_slot":0.5,"cad":5,"max_per_day":1,"max_per_sw2":1})]:
        for sc1 in (0.35, 1.05, 1.25, 1.40):
            for ex_lbl, ex_d in m1_exits.items():
                c = base_cfg(f"A_{sl_lbl}_c{int(sc1*100)}_{ex_lbl}")
                c["m1"]["score_min"] = sc1
                c["slots"]["MODE_1_UNIPOLAR"] = sl
                c["exits"]["MODE_1_UNIPOLAR"] = ex_d
                r, _ = eval_cfg(env, c, bc, sc)
                ax_a.append(r)
    df_a = pd.DataFrame(ax_a).sort_values(["ret", "wr"], ascending=False)
    print(df_a.head(15).to_string(index=False), flush=True)

    # Axis B: Broad-Bull M2A variations on top of S1_c35_WIDE_120 AND S2_c105_SHD_R8_F4
    print("\n=== AXIS B: BROAD-BULL M2A VARIATIONS ===", flush=True)
    m2a_exits = {
        "M2_SHD_R8F4": {"type": "AsymTail", "chk_day": 15, "promo_ret": 0.01, "floor_ret": 0.02, "trail": 0.14, "max_hold": 55, "cat_sl": 0.99, "sniper_min_ret": 0.12, "ratch_trig": 0.08, "ratch_floor": 0.04, "req_ma_promo": False, "ma_conf": 2},
        "M2_D20_P0": {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.00, "floor_ret": 0.02, "trail": 0.16, "max_hold": 65, "cat_sl": 0.99, "sniper_min_ret": 0.14, "ratch_trig": 0.08, "ratch_floor": 0.04, "req_ma_promo": False, "ma_conf": 2},
        "M2_FIX15": {"type": "Fixed", "H": 15, "sniper_min_ret": 0.12},
        "M2_FIX20": {"type": "Fixed", "H": 20, "sniper_min_ret": 0.14},
    }
    ax_b = []
    for base_lbl, m1_sl_n, sc1, m1_ex_n in [("BST", 1, 0.35, "WIDE_120"), ("SHD", 2, 1.05, "SHD_R8_F4")]:
        for sc2a in (0.50, 1.05, 1.25, 1.40):
            for ex2_n, ex2_d in m2a_exits.items():
                for pe2a in (80.0, 110.0):
                    c = base_cfg(f"B_{base_lbl}_2a_c{int(sc2a*100)}_pe{int(pe2a)}_{ex2_n}", enable_m2a=True)
                    c["m1"]["score_min"] = sc1
                    c["m2a"]["score_min"] = sc2a
                    c["m2a"]["pe_max"] = pe2a
                    c["slots"]["MODE_1_UNIPOLAR"] = {"max_s":m1_sl_n,"w_slot":1.0/m1_sl_n,"cad":5,"max_per_day":1,"max_per_sw2":1}
                    c["exits"]["MODE_1_UNIPOLAR"] = m1_exits[m1_ex_n]
                    c["exits"]["MODE_2A_BULL"] = ex2_d
                    r, _ = eval_cfg(env, c, bc, sc)
                    ax_b.append(r)
    df_b = pd.DataFrame(ax_b).sort_values(["ret", "wr"], ascending=False)
    print(df_b.head(18).to_string(index=False), flush=True)
    print("\n=== AXIS B: TOP BY WR (ret > 150%) ===", flush=True)
    print(df_b[df_b["ret"] > 150].sort_values(["wr", "ex2"], ascending=False).head(12).to_string(index=False), flush=True)

    # Axis C: M3 & TMT_OVERSOLD & M2B_CHOP additive tests on top of best B
    print("\n=== AXIS C: M3 / TMT_OVERSOLD / M2B_CHOP / BEAR_CUT TESTS ===", flush=True)
    ax_c = []
    for m3_en, m3_sc in [(False, 9.9), (True, -0.05), (True, 0.40), (True, 0.80)]:
        for m2b_en, m2b_sc in [(False, 9.9), (True, 1.25), (True, 1.50)]:
            for tmt_mode, tmt_bear, tmt_sc in [("OFF", False, 9.9), ("CHOP_075", False, 0.75), ("ALL_105", True, 1.05)]:
                c = base_cfg(f"C_m3{int(m3_sc*100) if m3_en else 'X'}_2b{int(m2b_sc*100) if m2b_en else 'X'}_{tmt_mode}",
                             enable_m2a=True, enable_m2b=m2b_en, enable_m3=m3_en, enable_mtmt=(tmt_mode != "OFF"), mtmt_in_bear=tmt_bear, mtmt_stab_r5=-0.02)
                c["m1"]["score_min"] = 0.35
                c["m2a"]["score_min"] = 1.05
                c["m2b"]["score_min"] = m2b_sc
                c["m3"]["score_min"] = m3_sc
                c["mtmt"]["score_min"] = tmt_sc
                c["slots"]["MODE_1_UNIPOLAR"] = {"max_s": 2, "w_slot": 0.5, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}
                c["exits"]["MODE_1_UNIPOLAR"] = m1_exits["BAL_100_R10"]
                c["exits"]["MODE_2A_BULL"] = m2a_exits["M2_D20_P0"]
                r, _ = eval_cfg(env, c, bc, sc)
                ax_c.append(r)
    df_c = pd.DataFrame(ax_c).sort_values(["wr", "ret"], ascending=False)
    print(df_c.head(18).to_string(index=False), flush=True)
    print(f"\n[DONE step2c] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
