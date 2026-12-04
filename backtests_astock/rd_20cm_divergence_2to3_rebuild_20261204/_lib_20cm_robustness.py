#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_20cm_robustness.py — LOO ablation, neighbor perturbation, threshold cliff & IS CSCV PBO."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import _lib_20cm_metrics as met


def run_loo_ablation_archA(clean: pd.DataFrame, p: dict[str, Any], raw_12: pd.DataFrame, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    """Leave-One-Out ablation across IS_21_24 & VAULT_25_26 for BOTH ArchA_Rule4 and ArchA_SC4."""
    f, op, is_12 = p["f"], p["op"], p["is_12"]
    base_op = is_12 & (op >= -0.070) & (op < -0.030)
    out = {"ArchA_Rule4": [], "ArchA_SC4": []}

    # 1. ArchA_Rule4 LOO
    for drop_k in ["NONE", "mkt20_lt16", "no_yz20_0925", "seal_lt10", "zt60d_ge2", "open_lo_m8", "open_hi_m2"]:
        lo = -0.080 if drop_k == "open_lo_m8" else -0.070
        hi = -0.020 if drop_k == "open_hi_m2" else -0.030
        m = is_12 & (op >= lo) & (op < hi)
        if drop_k != "mkt20_lt16":
            m &= (f["mkt20_lt16"] == 1)
        if drop_k != "no_yz20_0925":
            m &= (f["no_yz20_0925"] == 1)
        if drop_k != "seal_lt10":
            m &= (f["seal_lt10"] == 1)
        if drop_k != "zt60d_ge2":
            m &= (f["zt60d_ge2"] == 1)
        sub = clean[m].copy()
        sub["_prio"] = p["amt_prio"][m]
        sl = met.select_single_slot(sub, "_prio")
        r = met.eval_dual_epochs(sub, sl, raw_12, cal, c300)
        out["ArchA_Rule4"].append({
            "variant": f"drop_{drop_k}" if drop_k != "NONE" else "FULL",
            "n_slot": int(len(sl)),
            "is_mean": r["slot"]["IS_21_24"]["mean_pct"],
            "is_ex3": r["slot"]["IS_21_24"]["ex3_mean_pct"],
            "is_nav": r["slot"]["IS_21_24"]["nav"],
            "is_mdd": r["slot"]["IS_21_24"]["mdd_pct"],
            "vault_mean": r["slot"]["VAULT_25_26"]["mean_pct"],
            "vault_ex3": r["slot"]["VAULT_25_26"]["ex3_mean_pct"],
            "vault_nav": r["slot"]["VAULT_25_26"]["nav"],
            "full_mean": r["slot"]["FULL"]["mean_pct"],
            "full_nav": r["slot"]["FULL"]["nav"],
        })

    # 2. ArchA_SC4 >= 3 LOO (drop each primitive from scorecard -> >= 2 of remaining 3, or drop mkt20)
    prims = ["no_yz20_0925", "seal_lt10", "zt60d_ge2", "prev_shake_low"]
    for drop_k in ["NONE", "mkt20_lt16"] + prims:
        kept = [k for k in prims if k != drop_k]
        sc = np.zeros(len(clean), dtype=float)
        for k in kept:
            sc += f[k].to_numpy(float)
        thr = 3.0 if drop_k in ("NONE", "mkt20_lt16") else 2.0
        m = base_op & (sc >= thr)
        if drop_k != "mkt20_lt16":
            m &= (f["mkt20_lt16"] == 1)
        sub = clean[m].copy()
        sub["_prio"] = sc[m]
        sl = met.select_single_slot(sub, "_prio")
        r = met.eval_dual_epochs(sub, sl, raw_12, cal, c300)
        out["ArchA_SC4"].append({
            "variant": f"drop_{drop_k}" if drop_k != "NONE" else "FULL",
            "n_slot": int(len(sl)),
            "is_mean": r["slot"]["IS_21_24"]["mean_pct"],
            "is_ex3": r["slot"]["IS_21_24"]["ex3_mean_pct"],
            "is_nav": r["slot"]["IS_21_24"]["nav"],
            "vault_mean": r["slot"]["VAULT_25_26"]["mean_pct"],
            "vault_ex3": r["slot"]["VAULT_25_26"]["ex3_mean_pct"],
            "vault_nav": r["slot"]["VAULT_25_26"]["nav"],
            "full_mean": r["slot"]["FULL"]["mean_pct"],
            "full_nav": r["slot"]["FULL"]["nav"],
        })
    return out


def run_perturbation_and_cliff(clean: pd.DataFrame, clean_is: pd.DataFrame, cal_is: list[str], cal: list[str], raw_12: pd.DataFrame, c300: np.ndarray) -> dict[str, Any]:
    """Neighbor threshold perturbation sweep (>=70%), threshold cliff (<=2.5pp), and IS-only CSCV PBO."""
    op = clean["open_ret"].to_numpy(float)
    is_12 = (clean["prev_streak"] == 1).to_numpy()
    mkt20 = clean["prev_mkt20_zt"].to_numpy(float)
    seal = clean["prev_seal_ratio"].fillna(0.0).to_numpy(float)
    zt60 = clean["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    noyz = (clean["mkt20_yz0925"] == 0).to_numpy()
    shk = (clean["prev_low_ret"].fillna(0.0) <= 0.0).to_numpy()
    amt = clean["prev_amt_yi"].fillna(0.0).to_numpy(float)

    # 1. ArchA_Rule4 neighborhood grid (open_lo, open_hi, mkt20_lt, seal_lt, zt60_ge)
    pert_a1 = []
    grid_a1 = [
        ("lo=-8%", -0.080, -0.030, 16, 0.10, 2),
        ("lo=-7.5%", -0.075, -0.030, 16, 0.10, 2),
        ("PROD[-7,-3)", -0.070, -0.030, 16, 0.10, 2),
        ("lo=-6.5%", -0.065, -0.030, 16, 0.10, 2),
        ("lo=-6%", -0.060, -0.030, 16, 0.10, 2),
        ("hi=-4%", -0.070, -0.040, 16, 0.10, 2),
        ("hi=-3.5%", -0.070, -0.035, 16, 0.10, 2),
        ("hi=-2.5%", -0.070, -0.025, 16, 0.10, 2),
        ("hi=-2%", -0.070, -0.020, 16, 0.10, 2),
        ("mkt20<14", -0.070, -0.030, 14, 0.10, 2),
        ("mkt20<18", -0.070, -0.030, 18, 0.10, 2),
        ("seal<0.08", -0.070, -0.030, 16, 0.08, 2),
        ("seal<0.12", -0.070, -0.030, 16, 0.12, 2),
        ("seal<0.15", -0.070, -0.030, 16, 0.15, 2),
        ("zt60>=1", -0.070, -0.030, 16, 0.10, 1),
    ]
    for lbl, lo, hi, mcap, scap, zcap in grid_a1:
        m = is_12 & (op >= lo) & (op < hi) & (mkt20 < mcap) & noyz & (seal < scap) & (zt60 >= zcap)
        sub = clean[m].copy()
        sub["_prio"] = amt[m]
        sl = met.select_single_slot(sub, "_prio")
        r = met.eval_dual_epochs(sub, sl, raw_12, cal, c300)
        r80 = met.eval_dual_epochs(sub, sl, raw_12, cal, c300, ret_col="simp_ret_080", mtm_col="simp_mtm_080")
        va = r["slot"]["VAULT_25_26"]
        fu = r["slot"]["FULL"]
        va80 = r80["slot"]["VAULT_25_26"]
        ok = (va["mean_pct"] or -99) > 1.0 and (va["sel_alpha_simp_pp"] or -99) > 0.0 and (va80["mean_pct"] or -99) > 0.5 and (fu["ex3_mean_pct"] or -99) > 1.0
        pert_a1.append({
            "label": lbl, "n": len(sl),
            "is_mean": r["slot"]["IS_21_24"]["mean_pct"],
            "vault_mean": va["mean_pct"], "vault_80b": va80["mean_pct"],
            "vault_sel_pp": va["sel_alpha_simp_pp"], "full_ex3": fu["ex3_mean_pct"],
            "pass": bool(ok),
        })

    # Cliff check for ArchA_Rule4: check parameter neighborhood jumps around PROD (-7%, -3%, 16, 10%)
    prod_full = next(x["is_mean"] for x in pert_a1 if x["label"] == "PROD[-7,-3)")
    lo_diffs = [abs(x["is_mean"] - prod_full) for x in pert_a1 if x["label"] in ("lo=-8%", "lo=-7.5%", "lo=-6.5%", "lo=-6%")]
    hi_diffs = [abs(x["is_mean"] - prod_full) for x in pert_a1 if x["label"] in ("hi=-4%", "hi=-3.5%", "hi=-2.5%", "hi=-2%")]
    mk_diffs = [abs(x["is_mean"] - prod_full) for x in pert_a1 if x["label"] in ("mkt20<14", "mkt20<18")]
    sl_diffs = [abs(x["is_mean"] - prod_full) for x in pert_a1 if x["label"] in ("seal<0.08", "seal<0.12", "seal<0.15")]

    # IS-only CSCV PBO across ArchA_Rule4 local neighborhood on clean_is!
    op_is = clean_is["open_ret"].to_numpy(float)
    is12_i = (clean_is["prev_streak"] == 1).to_numpy()
    mk_i = clean_is["prev_mkt20_zt"].to_numpy(float)
    ny_i = (clean_is["mkt20_yz0925"] == 0).to_numpy()
    sl_i = clean_is["prev_seal_ratio"].fillna(0.0).to_numpy(float)
    zt_i = clean_is["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    shk_i = (clean_is["prev_low_ret"].fillna(0.0) <= 0.0).to_numpy()

    cscv_a1_masks = [
        ("bare_[-10,-3]", is12_i & (op_is >= -0.10) & (op_is < -0.03)),
        ("bare_[-7,-3)", is12_i & (op_is >= -0.07) & (op_is < -0.03)),
        ("r4_[-8,-3)", is12_i & (op_is >= -0.08) & (op_is < -0.03) & (mk_i < 16) & ny_i & (sl_i < 0.10) & (zt_i >= 2)),
        ("r4_[-7,-3)_PROD", is12_i & (op_is >= -0.07) & (op_is < -0.03) & (mk_i < 16) & ny_i & (sl_i < 0.10) & (zt_i >= 2)),
        ("r4_[-6,-3)", is12_i & (op_is >= -0.06) & (op_is < -0.03) & (mk_i < 16) & ny_i & (sl_i < 0.10) & (zt_i >= 2)),
        ("r4_[-7,-2)", is12_i & (op_is >= -0.07) & (op_is < -0.02) & (mk_i < 16) & ny_i & (sl_i < 0.10) & (zt_i >= 2)),
        ("r4_no_seal", is12_i & (op_is >= -0.07) & (op_is < -0.03) & (mk_i < 16) & ny_i & (zt_i >= 2)),
        ("r4_no_yz", is12_i & (op_is >= -0.07) & (op_is < -0.03) & (mk_i < 16) & (sl_i < 0.10) & (zt_i >= 2)),
        ("r4_zt60>=1", is12_i & (op_is >= -0.07) & (op_is < -0.03) & (mk_i < 16) & ny_i & (sl_i < 0.10)),
    ]
    pbo_a1 = met.compute_cscv_pbo_is(clean_is, cal_is, cscv_a1_masks, ret_col="simp_ret_030", exit_col="simp_exit_date", n_groups=8)

    # 2. ArchA_SC4 >= 3 cutoff cliff & CSCV PBO
    sc_a4_all = noyz.astype(float) + (seal < 0.10).astype(float) + (zt60 >= 2).astype(float) + shk.astype(float)
    base_a3 = clean[is_12 & (op >= -0.070) & (op < -0.030) & (mkt20 < 16)].copy()
    base_a3["_sca4"] = sc_a4_all[is_12 & (op >= -0.070) & (op < -0.030) & (mkt20 < 16)]
    cliff_a3 = met.eval_threshold_cliff(base_a3, "_sca4", [0.0, 1.0, 2.0, 3.0, 4.0], 3.0)

    sc_a4_i = ny_i.astype(float) + (sl_i < 0.10).astype(float) + (zt_i >= 2).astype(float) + shk_i.astype(float)
    cscv_a3_masks = [
        (f"sc>={int(k)}", is12_i & (op_is >= -0.07) & (op_is < -0.03) & (mk_i < 16) & (sc_a4_i >= k))
        for k in [0.0, 1.0, 2.0, 3.0, 4.0]
    ]
    pbo_a3 = met.compute_cscv_pbo_is(clean_is, cal_is, cscv_a3_masks, ret_col="simp_ret_030", exit_col="simp_exit_date", n_groups=8)

    pert_a3 = []
    for lbl, lo, hi, mcap, scap, kcut in [
        ("lo=-8%", -0.08, -0.03, 16, 0.10, 3), ("PROD[-7,-3)", -0.07, -0.03, 16, 0.10, 3),
        ("lo=-6%", -0.06, -0.03, 16, 0.10, 3), ("hi=-2%", -0.07, -0.02, 16, 0.10, 3),
        ("mkt20<14", -0.07, -0.03, 14, 0.10, 3), ("mkt20<18", -0.07, -0.03, 18, 0.10, 3),
        ("seal<0.12", -0.07, -0.03, 16, 0.12, 3), ("sc>=2", -0.07, -0.03, 16, 0.10, 2),
        ("sc>=4", -0.07, -0.03, 16, 0.10, 4),
    ]:
        sc_p = noyz.astype(float) + (seal < scap).astype(float) + (zt60 >= 2).astype(float) + shk.astype(float)
        m = is_12 & (op >= lo) & (op < hi) & (mkt20 < mcap) & (sc_p >= kcut)
        sub = clean[m].copy(); sub["_prio"] = sc_p[m]
        sl = met.select_single_slot(sub, "_prio")
        r = met.eval_dual_epochs(sub, sl, raw_12, cal, c300)
        r80 = met.eval_dual_epochs(sub, sl, raw_12, cal, c300, ret_col="simp_ret_080", mtm_col="simp_mtm_080")
        va = r["slot"]["VAULT_25_26"]; fu = r["slot"]["FULL"]; va80 = r80["slot"]["VAULT_25_26"]
        ok = (va["mean_pct"] or -99) > 1.0 and (va["sel_alpha_simp_pp"] or -99) > 0.0 and (va80["mean_pct"] or -99) > 0.5 and (fu["ex3_mean_pct"] or -99) > 1.0
        pert_a3.append({"label": lbl, "n": len(sl), "is_mean": r["slot"]["IS_21_24"]["mean_pct"], "vault_mean": va["mean_pct"], "vault_80b": va80["mean_pct"], "vault_sel_pp": va["sel_alpha_simp_pp"], "pass": bool(ok)})

    return {
        "ArchA_Rule4": {
            "perturbation": pert_a1,
            "perturbation_pass_rate": round(float(np.mean([x["pass"] for x in pert_a1])), 4),
            "max_param_neighbor_jump_pp": round(max(lo_diffs + hi_diffs + mk_diffs + sl_diffs), 2),
            "pbo_is": pbo_a1,
        },
        "ArchA_SC4": {
            "perturbation": pert_a3,
            "perturbation_pass_rate": round(float(np.mean([x["pass"] for x in pert_a3])), 4),
            "cliff": cliff_a3,
            "pbo_is": pbo_a3,
        },
    }
