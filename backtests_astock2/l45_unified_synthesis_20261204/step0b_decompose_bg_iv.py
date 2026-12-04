#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0b_decompose_bg_iv.py — Decompose Branch_Greeks & CloseTie on IS+VAL (<= 2025-06-30) only."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L45 = Path(__file__).resolve().parent
sys.path.insert(0, str(L45))

from l45_common import (  # noqa: E402
    EX_C6, IS_HI, IS_LO, VAL_HI, VAL_LO, build_l45_bundle, slice_d15_metrics,
)
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l43_sim_engine import build_l41_queue, eval_paired_diff_l43, run_l43_sim  # noqa: E402


def eval_custom_tier(
    name: str, b: dict[str, Any], sc: np.ndarray, tier: np.ndarray, tk: int,
    qd_e0: dict[int, list[dict[str, Any]]], e0_exit: dict[str, Any],
    rmaps: dict[str, Any], ct_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    sp = {"label": name, "cfg": ct_cfg or {"ct_mode": "none"}, "exit": e0_exit}
    qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VAL_HI)
    riv = run_l43_sim(b["px"], qd, b["ma5"], b["ctx43"], b["max_sc"], IS_LO, VAL_HI, 30.0, 95.0, e0_exit, True, -2.0, 4.5)
    mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
    ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
    pi = build_paired_inputs_l45(b, b["sc0"], qd_e0, sc, qd, 95.0, -2.0, 4.5)
    pdt = eval_paired_diff_l43(
        b["px"], b["ma5"], b["ctx43"], pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"],
        pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], b["max_sc"], b["max_sc"], e0_exit, e0_exit,
    )
    t1 = pdt["iv"]
    t1_v = pdt["val_ex924"]
    print(
        f"  {name:34s} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x "
        f"(ex3={ma['ex3_mult']:5.2f}x MDD={ma['mdd_pct']:5.1f}% Cal={ma['calmar']:4.2f}) | "
        f"T1_IV={t1['d_mean_pp']:+5.3f}(ex1={t1['d_ex1_pp']:+5.3f},chg={t1['n_chg']:3d}) T1_VAL={t1_v['d_mean_pp']:+5.3f}"
    )
    return riv["trades"]


def main() -> None:
    b = build_l45_bundle(VAL_HI, "iv")
    rmaps = build_row_maps(b, b["sc0"] >= 95.0)
    e0_exit = {"exit_mode": "e0", **EX_C6}
    qd_e0 = build_l41_queue(b["df"], b["px"], b["sc0"], 95.0, b["hd0"], b["br0"], b["feat"]["tie_ortho"], b["rc0"], tier_arr=b["tr0"], end_cutoff=VAL_HI, top_k=8)

    br = b["br0"]
    is_pol = br == "POL"
    is_nonpol = ~is_pol
    rf, ctx43, feat, rcnt = b["rf"], b["ctx43"], b["feat"], b["rc0"]
    mkt_str = ((ctx43["t4"] >= 60.0) & (ctx43["t2"] >= 55.0)).any(axis=1)[rf["sig_ti"]]
    ok_pol = (rf["row_sw2_t4"] >= 35.0) | (feat["sw_r20"] >= 0.50) | (rcnt >= 1)
    sc_m1 = np.where(is_pol & mkt_str & (~ok_pol), -1e9, b["sc0"]).astype(np.float64)
    a1c = ((b["def_rk"] >= 0.80) & is_nonpol) | is_pol

    gr = b["greeks"]
    amp20, vol20, beta, alpha, gamma, vega = gr["amp20"], gr["vol20"], gr["beta"], gr["alpha"], gr["gamma"], gr["vega"]

    bad_rot = (br == "ROT") & ((amp20 < 0.030) | (beta < 0.70))
    bad_pol_vb = (br == "POL") & ((vega < 1.05) | (beta < 0.70))
    bad_pol_v = (br == "POL") & (vega < 1.05)
    bad_pol_b = (br == "POL") & (beta < 0.80)
    bad_sg_gb = (br == "SG") & ((gamma <= 0.0) | (beta < 0.70))
    bad_sg_g = (br == "SG") & (gamma <= 0.0)
    bad_sg_b = (br == "SG") & (beta < 0.80)
    bad_pb_av = (br == "PB") & ((alpha <= 0.0) | (vol20 < 0.025))
    bad_pb_a = (br == "PB") & (alpha <= 0.0)

    print("=== [1. LEAVE-ONE-IN ON TOP OF C2 (a1c_then_X: Tier = 2*a1c + (~bad_X))] ===")
    eval_custom_tier("C2_Base", b, sc_m1, a1c.astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    tr_rot = eval_custom_tier("C2+ROT_AvoidDead", b, sc_m1, (2 * a1c + (~bad_rot)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+POL_VegaBeta", b, sc_m1, (2 * a1c + (~bad_pol_vb)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+POL_VegaOnly", b, sc_m1, (2 * a1c + (~bad_pol_v)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+POL_BetaOnly", b, sc_m1, (2 * a1c + (~bad_pol_b)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+SG_GammaBeta", b, sc_m1, (2 * a1c + (~bad_sg_gb)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+SG_GammaOnly", b, sc_m1, (2 * a1c + (~bad_sg_g)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+SG_BetaOnly", b, sc_m1, (2 * a1c + (~bad_sg_b)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+PB_AlphaVol", b, sc_m1, (2 * a1c + (~bad_pb_av)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
    eval_custom_tier("C2+PB_AlphaOnly", b, sc_m1, (2 * a1c + (~bad_pb_a)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)

    print("\n=== [2. INCREMENTAL BUILD FROM ROT_AvoidDead ON TOP OF C2 & A1c] ===")
    for base_nm, sc_b in [("A1c", b["sc0"]), ("C2", sc_m1)]:
        print(f"--- Base={base_nm} ---")
        eval_custom_tier(f"{base_nm}+ROT", b, sc_b, (2 * a1c + (~bad_rot)).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        eval_custom_tier(f"{base_nm}+ROT+POL_VegaBeta", b, sc_b, (2 * a1c + (~(bad_rot | bad_pol_vb))).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        eval_custom_tier(f"{base_nm}+ROT+POL_BetaOnly", b, sc_b, (2 * a1c + (~(bad_rot | bad_pol_b))).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        eval_custom_tier(f"{base_nm}+ROT+SG_GammaBeta", b, sc_b, (2 * a1c + (~(bad_rot | bad_sg_gb))).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        eval_custom_tier(f"{base_nm}+ROT+PB_AlphaVol", b, sc_b, (2 * a1c + (~(bad_rot | bad_pb_av))).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        eval_custom_tier(f"{base_nm}+ROT+SG+PB", b, sc_b, (2 * a1c + (~(bad_rot | bad_sg_gb | bad_pb_av))).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        eval_custom_tier(f"{base_nm}+ROT+POL+SG", b, sc_b, (2 * a1c + (~(bad_rot | bad_pol_vb | bad_sg_gb))).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        tr_all = eval_custom_tier(f"{base_nm}+ALL4(a1c_then_bg)", b, sc_b, (2 * a1c + (~(bad_rot | bad_pol_vb | bad_sg_gb | bad_pb_av))).astype(np.int32), 999, qd_e0, e0_exit, rmaps)
        if base_nm == "C2":
            ma = {(r.entry_date, r.code): (r.name, r.strat, r.ret_pct) for r in tr_rot.itertuples()}
            mb = {(r.entry_date, r.code): (r.name, r.strat, r.ret_pct) for r in tr_all.itertuples()}
            print("  [Diff C2+ROT -> C2+ALL4(a1c_then_bg)]")
            for k in sorted(set(ma) ^ set(mb)):
                side = "-ROT_only" if k in ma else "+ALL4"
                v = ma[k] if k in ma else mb[k]
                print(f"    {side:10s} {k[0]} {k[1]} {v[0]:6s} ({v[1]:3s}) ret={v[2]:+6.2f}%")


if __name__ == "__main__":
    main()
