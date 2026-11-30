#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_blind_eval_plateau_loo.py
Locks IS-selected candidates from IS (2016-2023) FIRST, then loads full 2016-2026 PIT env ONCE:
  1. Evaluates all 15 frozen Pareto candidates across 30 / 50 / 80 bps, IS1623, OOS2426, IS1624, OOS2526, Full10Y, & annual 2016-2026.
  2. Runs +/-18% parameter perturbation plateau check around IS-selected Shield & Burst anchors (plat = True/False).
  3. Runs full Leave-One-Out (LOO) component ablation across W2A 8 pillars, W1A, W0-3, PM, W6, IndRep, & State rules.
Outputs:
  - _is_locked_candidates.json
  - s2_a2_w2_pareto_grid.csv
  - s2_a2_w2_ablation_loo.csv
  - _blind_eval_summary.json
ZERO yfinance, ZERO akshare, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import copy
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_frontier_env import FRONTIER_DIR, S2FrontierEnv, cost_pair, rss_mb
from s2_frontier_engine import build_dual_rail_blend, simulate_s2_frontier, summarize_full_blind
from step2c_is_diagnosis_and_frontier import base_cfg


def build_is_locked_candidates() -> tuple[list[dict], list[tuple[str, str, str, float]]]:
    """Exactly 11 single-leg + 4 Dual-Rail candidates frozen strictly from IS (2016-2023)."""
    ex_b100 = {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.18, "max_hold": 100, "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0}
    ex_b110 = {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.18, "max_hold": 110, "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0}
    ex_b105 = {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.20, "max_hold": 105, "cat_sl": 0.99, "sniper_min_ret": 0.20, "ratch_trig": 0.12, "ratch_floor": 0.050, "req_ma_promo": False, "ma_conf": 0}
    ex_b90  = {"type": "AsymTail", "chk_day": 20, "promo_ret": 0.02, "floor_ret": 0.03, "trail": 0.16, "max_hold": 90,  "cat_sl": 0.99, "sniper_min_ret": 0.18, "ratch_trig": 0.10, "ratch_floor": 0.045, "req_ma_promo": False, "ma_conf": 0}
    ex_shd  = {"type": "AsymTail", "chk_day": 18, "promo_ret": 0.01, "floor_ret": 0.03, "trail": 0.15, "max_hold": 75,  "cat_sl": 0.99, "sniper_min_ret": 0.15, "ratch_trig": 0.08, "ratch_floor": 0.040, "req_ma_promo": False, "ma_conf": 0}

    m2_f15 = {"type": "Fixed", "H": 15, "sniper_min_ret": 0.12}
    m2_f20 = {"type": "Fixed", "H": 20, "sniper_min_ret": 0.14}

    specs = [
        ("S2_SHD_A_R8F40_F15",     "Shield",   2, 0.95, ex_shd,  2, 1.25, m2_f15, False, 9.9,  False),
        ("S2_SHD_B_R8F40_F20",     "Shield",   2, 0.95, ex_shd,  2, 1.25, m2_f20, False, 9.9,  False),
        ("S2_SHD_C_R8F40_F15_M3",  "Shield",   2, 0.95, ex_shd,  2, 1.25, m2_f15, True,  0.50, False),
        ("S2_SHD_D_R8F40_F15_TMT", "Shield",   2, 0.95, ex_shd,  2, 1.25, m2_f15, False, 9.9,  True),
        ("S2_BAL_A_B100_F15",      "Balanced", 2, 0.95, ex_b100, 2, 1.25, m2_f15, False, 9.9,  False),
        ("S2_BAL_B_B100_F20S3",    "Balanced", 2, 0.95, ex_b100, 3, 1.20, m2_f20, False, 9.9,  False),
        ("S2_BST_A_B100_F15",      "Burst",    1, 0.60, ex_b100, 2, 1.25, m2_f15, False, 9.9,  False),
        ("S2_BST_B_B110_F15",      "Burst",    1, 0.60, ex_b110, 2, 1.25, m2_f15, False, 9.9,  False),
        ("S2_BST_C_B105_T20",      "Burst",    1, 0.60, ex_b105, 2, 1.25, m2_f15, False, 9.9,  False),
        ("S2_BST_D_B90_T16_M3",    "Burst",    1, 0.60, ex_b90,  2, 1.25, m2_f15, True,  0.70, False),
        ("S2_BST_E_B110_M3",       "Burst",    1, 0.60, ex_b110, 2, 1.25, m2_f15, True,  0.70, False),
    ]
    cfgs = []
    for cid, tier, s1, sc1, ex1, s2, sc2, ex2, m3_en, m3_sc, tmt_en in specs:
        c = base_cfg(cid, enable_m2a=True, enable_m3=m3_en, enable_mtmt=tmt_en, mtmt_in_bear=True, mtmt_stab_r5=-0.02)
        c["tier"] = tier
        c["m1"]["score_min"] = sc1
        c["m2a"]["score_min"] = sc2
        c["m3"]["score_min"] = m3_sc
        c["mtmt"]["score_min"] = 0.85
        c["slots"]["MODE_1_UNIPOLAR"] = {"max_s": s1, "w_slot": round(1.0 / s1, 3), "cad": 5, "max_per_day": 1, "max_per_sw2": 1}
        c["slots"]["MODE_2A_BULL"] = {"max_s": s2, "w_slot": round(1.0 / s2, 3), "cad": 5, "max_per_day": 1, "max_per_sw2": 1}
        c["exits"]["MODE_1_UNIPOLAR"] = copy.deepcopy(ex1)
        c["exits"]["MODE_2A_BULL"] = copy.deepcopy(ex2)
        c["exits"]["MODE_TMT_OVERSOLD"] = {"type": "Fixed", "H": 8, "sniper_min_ret": 0.10}
        cfgs.append(c)

    blends = [
        ("S2_DR40_SHDA_x_BSTA", "S2_SHD_A_R8F40_F15", "S2_BST_A_B100_F15", 0.40),
        ("S2_DR50_SHDA_x_BSTB", "S2_SHD_A_R8F40_F15", "S2_BST_B_B110_F15", 0.50),
        ("S2_DR40_SHDA_x_BSTB", "S2_SHD_A_R8F40_F15", "S2_BST_B_B110_F15", 0.40),
        ("S2_DR50_SHDB_x_BSTB", "S2_SHD_B_R8F40_F20", "S2_BST_B_B110_F15", 0.50),
    ]
    return cfgs, blends


def flatten_summary(cid: str, tier: str, st30: dict, st50: dict, st80: dict) -> dict:
    is8 = st30["IS_16_23"]; oos3 = st30["OOS_24_26"]; is9 = st30["IS_16_24"]; oos2 = st30["OOS_25_26"]
    f30 = st30["Full_10Y"]; f50 = st50["Full_10Y"]; f80 = st80["Full_10Y"]
    yrs = st30["years"]
    max_yr_r = max((v.get("ret") or -999.0) for v in yrs.values())
    max_yr_name = max(yrs.keys(), key=lambda y: (yrs[y].get("ret") or -999.0))
    ret80 = f80["ret"]
    retent80 = round(ret80 / f30["ret"] * 100.0, 1) if abs(f30["ret"]) > 1e-6 else 0.0
    row = {
        "config_id": cid, "tier": tier,
        "n_10y": f30["n"], "wr_10y": f30["wr"], "ret_10y": f30["ret"], "ex_10y": f30["excess"],
        "ex1_10y": f30["ex1"], "ex2_10y": f30["ex2"], "ex3_10y": f30["ex3"],
        "pl_10y": f30["pl"], "mdd_10y": f30["mdd"], "sh_10y": f30["sharpe"],
        "is1623_ret": is8["ret"], "is1623_wr": is8["wr"], "is1623_ex": is8["excess"], "is1623_ex2": is8["ex2"],
        "oos2426_n": oos3["n"], "oos2426_ret": oos3["ret"], "oos2426_wr": oos3["wr"], "oos2426_ex": oos3["excess"], "oos2426_ex2": oos3["ex2"], "oos2426_mdd": oos3["mdd"],
        "is1624_ret": is9["ret"], "oos2526_ret": oos2["ret"], "oos2526_wr": oos2["wr"], "oos2526_ex": oos2["excess"],
        "ret_50bps": f50["ret"], "ret_80bps": ret80, "ex_80bps": f80["excess"], "retent_80bps_pct": retent80,
        "max_yr": f"{max_yr_name}:{max_yr_r:.1f}%", "max_yr_ret": round(max_yr_r, 1),
        "pos_ex_yrs_11": sum(1 for v in yrs.values() if (v.get("excess") or -999.0) > 0),
    }
    for yr in range(2016, 2027):
        row[f"y{yr}_ret"] = yrs[str(yr)].get("ret", 0.0)
        row[f"y{yr}_ex"] = yrs[str(yr)].get("excess", 0.0)
    return row


def run_plateau_check(env: S2FrontierEnv, anchor_cfg: dict, bc30: float, sc30: float) -> dict:
    """+/-18% perturbation on core threshold & exit parameters."""
    pts = []
    perturb_specs = [
        ("m1_sc_minus18", ("m1", "score_min"), 0.82),
        ("m1_sc_plus18",  ("m1", "score_min"), 1.18),
        ("m2a_sc_minus18", ("m2a", "score_min"), 0.82),
        ("m2a_sc_plus18",  ("m2a", "score_min"), 1.18),
        ("m1_trail_minus18", ("exits", "MODE_1_UNIPOLAR", "trail"), 0.82),
        ("m1_trail_plus18",  ("exits", "MODE_1_UNIPOLAR", "trail"), 1.18),
        ("m1_hold_minus18", ("exits", "MODE_1_UNIPOLAR", "max_hold"), 0.82),
        ("m1_hold_plus18",  ("exits", "MODE_1_UNIPOLAR", "max_hold"), 1.18),
        ("m1_ratch_minus18", ("exits", "MODE_1_UNIPOLAR", "ratch_trig"), 0.82),
        ("m1_ratch_plus18",  ("exits", "MODE_1_UNIPOLAR", "ratch_trig"), 1.18),
        ("m2a_H_minus18", ("exits", "MODE_2A_BULL", "H"), 0.82),
        ("m2a_H_plus18",  ("exits", "MODE_2A_BULL", "H"), 1.18),
    ]
    for pname, path, mult in perturb_specs:
        c = copy.deepcopy(anchor_cfg)
        c["config_id"] = f"{anchor_cfg['config_id']}__{pname}"
        cur = c
        for k in path[:-1]:
            cur = cur[k]
        old_v = cur[path[-1]]
        new_v = max(2, int(round(old_v * mult))) if isinstance(old_v, int) else round(float(old_v) * mult, 4)
        cur[path[-1]] = new_v
        sim = simulate_s2_frontier(env, c, bc30, sc30)
        st = summarize_full_blind(env, sim, bc30, sc30)
        f = st["Full_10Y"]; o = st["OOS_24_26"]; i = st["IS_16_23"]
        ok = (f["ret"] > 250.0) and (f["wr"] >= 55.0) and (f["ex2"] > 60.0) and (o["excess"] > 0.0)
        pts.append({
            "perturbation": pname, "new_val": new_v,
            "is_ret": i["ret"], "is_wr": i["wr"],
            "oos2426_ret": o["ret"], "oos2426_ex": o["excess"],
            "ret_10y": f["ret"], "wr_10y": f["wr"], "ex2_10y": f["ex2"], "sh_10y": f["sharpe"], "pass": ok,
        })
    pass_cnt = sum(1 for p in pts if p["pass"])
    return {"anchor": anchor_cfg["config_id"], "pass_cnt": pass_cnt, "total": len(pts), "plat": bool(pass_cnt >= 9), "points": pts}


def main() -> None:
    t0 = time.time()
    cfgs, blends = build_is_locked_candidates()
    with open(FRONTIER_DIR / "_is_locked_candidates.json", "w") as f:
        json.dump({"locked_rule": "Strictly selected from IS (2016-2023) before loading 2024-2026", "single_configs": cfgs, "blends": blends}, f, ensure_ascii=False, indent=2)

    env = S2FrontierEnv(cutoff_date=None, load_w1a=True, load_pm=True, load_pillars=True)
    bc30, sc30 = cost_pair(30)
    bc50, sc50 = cost_pair(50)
    bc80, sc80 = cost_pair(80)

    pareto_rows = []
    sims_30 = {}
    full_summaries = {}

    for c in cfgs:
        cid = c["config_id"]
        sim30 = simulate_s2_frontier(env, c, bc30, sc30)
        sim50 = simulate_s2_frontier(env, c, bc50, sc50)
        sim80 = simulate_s2_frontier(env, c, bc80, sc80)
        st30 = summarize_full_blind(env, sim30, bc30, sc30)
        st50 = summarize_full_blind(env, sim50, bc50, sc50)
        st80 = summarize_full_blind(env, sim80, bc80, sc80)
        pareto_rows.append(flatten_summary(cid, c["tier"], st30, st50, st80))
        sims_30[cid] = (sim30, sim50, sim80)
        full_summaries[cid] = st30
        del sim50, sim80

    for bid, c_sh, c_bu, w_sh in blends:
        bl30 = build_dual_rail_blend(sims_30[c_sh][0], sims_30[c_bu][0], w_sh, bid)
        bl50 = build_dual_rail_blend(sims_30[c_sh][1], sims_30[c_bu][1], w_sh, bid)
        bl80 = build_dual_rail_blend(sims_30[c_sh][2], sims_30[c_bu][2], w_sh, bid)
        st30 = summarize_full_blind(env, bl30, bc30, sc30)
        st50 = summarize_full_blind(env, bl50, bc50, sc50)
        st80 = summarize_full_blind(env, bl80, bc80, sc80)
        pareto_rows.append(flatten_summary(bid, "DualRail", st30, st50, st80))
        full_summaries[bid] = st30

    del sims_30
    gc.collect()

    df_p = pd.DataFrame(pareto_rows)
    df_p.to_csv(FRONTIER_DIR / "s2_a2_w2_pareto_grid.csv", index=False)
    print("\n=== BLIND FULL 2016-2026 PARETO GRID (ALL 15 IS-LOCKED CONFIGS @ 30/80 bps) ===", flush=True)
    cols = ["config_id","tier","n_10y","wr_10y","ret_10y","ex2_10y","sh_10y","mdd_10y","is1623_ret","oos2426_ret","oos2426_wr","oos2426_ex","oos2526_ret","oos2526_ex","ret_80bps","retent_80bps_pct","max_yr","pos_ex_yrs_11"]
    print(df_p[cols].to_string(index=False), flush=True)

    # Plateau check on our two IS anchors: S2_SHD_A_R8F40_F15 & S2_BST_B_B110_F15 (plus S2_BST_A_B100_F15)
    cfg_map = {c["config_id"]: c for c in cfgs}
    plat_results = {}
    for anc_id in ("S2_SHD_A_R8F40_F15", "S2_BST_B_B110_F15", "S2_BST_A_B100_F15"):
        pr = run_plateau_check(env, cfg_map[anc_id], bc30, sc30)
        plat_results[anc_id] = pr
        print(f"\n=== PLATEAU CHECK ({anc_id}): pass={pr['pass_cnt']}/{pr['total']} plat={pr['plat']} ===", flush=True)
        print(pd.DataFrame(pr["points"]).to_string(index=False), flush=True)

    # Leave-One-Out (LOO) Ablation on S2_SHD_A_R8F40_F15, S2_BST_B_B110_F15, and S2_DR40_SHDA_x_BSTB
    shd_cfg = cfg_map["S2_SHD_A_R8F40_F15"]
    bst_cfg = cfg_map["S2_BST_B_B110_F15"]
    loo_specs = [
        ("FULL_BASELINE", {}),
        ("Minus_W2A_PMFund", {"use_pm_fund": False}),
        ("Minus_W2A_FwdOrder", {"use_fwd_order": False}),
        ("Minus_W2A_ValScis", {"use_val_scis": False}),
        ("Minus_W2A_CapLdr", {"use_cap_ldr": False}),
        ("Minus_W2A_NFAnti", {"use_nf_anti": False}),
        ("Minus_W2A_DefTech", {"use_def_tech": False}),
        ("Minus_W2A_SWBr", {"use_sw_br": False}),
        ("Minus_W2A_D7Cat", {"use_d7": False}),
        ("Minus_W1A_Desoe", {"use_w1a_desoe": False}),
        ("Minus_W03_3Layer", {"use_w03": False}),
        ("Minus_PM_NewFace", {"use_pm_new": False}),
        ("Minus_IndRep_VetoExit", {"use_ind_veto": False, "use_ind_exit": False}),
        ("Minus_W6_Sniper", {"use_w6": False}),
        ("Minus_M2A_Bull", {"enable_m2a": False}),
        ("Plus_M3_Defense", {"enable_m3": True}),
        ("Plus_TMT_Oversold", {"enable_mtmt": True}),
        ("Plus_M2B_Chop", {"enable_m2b": True}),
    ]
    loo_rows = []
    base_sh_ret, base_bs_ret, base_dr_ret = None, None, None
    for lname, ab in loo_specs:
        s_sh = simulate_s2_frontier(env, shd_cfg, bc30, sc30, abl=ab)
        s_bs = simulate_s2_frontier(env, bst_cfg, bc30, sc30, abl=ab)
        s_dr = build_dual_rail_blend(s_sh, s_bs, 0.40, f"DR40_{lname}")
        st_sh = summarize_full_blind(env, s_sh, bc30, sc30)
        st_bs = summarize_full_blind(env, s_bs, bc30, sc30)
        st_dr = summarize_full_blind(env, s_dr, bc30, sc30)
        if lname == "FULL_BASELINE":
            base_sh_ret = st_sh["Full_10Y"]["ret"]
            base_bs_ret = st_bs["Full_10Y"]["ret"]
            base_dr_ret = st_dr["Full_10Y"]["ret"]
        for leg, st, b_ret in [("SHD_A", st_sh, base_sh_ret), ("BST_B", st_bs, base_bs_ret), ("DR40", st_dr, base_dr_ret)]:
            f, o, i = st["Full_10Y"], st["OOS_24_26"], st["IS_16_23"]
            loo_rows.append({
                "ablation": lname, "leg": leg,
                "n_10y": f["n"], "wr_10y": f["wr"], "ret_10y": f["ret"], "delta_ret_10y": round(f["ret"] - b_ret, 1),
                "ex2_10y": f["ex2"], "sh_10y": f["sharpe"], "mdd_10y": f["mdd"],
                "is1623_ret": i["ret"], "oos2426_ret": o["ret"], "oos2426_ex": o["excess"], "oos2426_wr": o["wr"],
            })
        del s_sh, s_bs, s_dr

    df_loo = pd.DataFrame(loo_rows)
    df_loo.to_csv(FRONTIER_DIR / "s2_a2_w2_ablation_loo.csv", index=False)
    print("\n=== LOO ABLATION ON DR40_SHDA_x_BSTB (Full 10Y & Blind OOS 24-26) ===", flush=True)
    print(df_loo[df_loo["leg"] == "DR40"].to_string(index=False), flush=True)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
        "pareto_rows": pareto_rows,
        "full_annual_by_id": {k: v["years"] for k, v in full_summaries.items()},
        "plateau": plat_results,
    }
    with open(FRONTIER_DIR / "_blind_eval_summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[Step 3 DONE] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
