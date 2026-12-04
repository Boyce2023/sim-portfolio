#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0c_iv_sensitivity_and_mc.py — Strictly IS+VAL threshold sensitivity, CloseTie audit & MC30."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L45 = Path(__file__).resolve().parent
sys.path.insert(0, str(L45))

from l45_common import (  # noqa: E402
    B1_SPEC, EX_C6, IS_HI, IS_LO, VAL_HI, VAL_LO, build_l45_bundle, slice_d15_metrics,
)
from l45_schemes import apply_l45_scheme  # noqa: E402
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l43_sim_engine import build_l41_queue, eval_paired_diff_l43, run_l43_sim  # noqa: E402
from l43_common import score_l41_scheme  # noqa: E402


def eval_cfg(
    name: str, b: dict[str, Any], rmaps: dict[str, Any], cfg: dict[str, Any],
    qd_e0: dict[int, list[dict[str, Any]]], e0_exit: dict[str, Any],
) -> dict[str, Any]:
    sp = {"label": name, "cfg": cfg, "exit": e0_exit}
    sc, tier, tk = apply_l45_scheme(b, sp)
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
    print(
        f"  {name:32s} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x "
        f"(MDD={ma['mdd_pct']:5.1f}% Cal={ma['calmar']:4.2f}) | T1={t1['d_mean_pp']:+5.3f}(ex1={t1['d_ex1_pp']:+5.3f},chg={t1['n_chg']:3d},wr={t1['chg_wr_pct']:4.1f}%)"
    )
    return {"name": name, "sp": sp, "iv": ma["mult"], "is": mi["mult"], "val": mv["mult"], "cal": ma["calmar"], "t1": t1}


def main() -> None:
    b = build_l45_bundle(VAL_HI, "iv")
    rmaps = build_row_maps(b, b["sc0"] >= 95.0)
    e0_exit = {"exit_mode": "e0", **EX_C6}
    qd_e0 = build_l41_queue(b["df"], b["px"], b["sc0"], 95.0, b["hd0"], b["br0"], b["feat"]["tie_ortho"], b["rc0"], tier_arr=b["tr0"], end_cutoff=VAL_HI, top_k=8)

    print("=== [1. IS+VAL THRESHOLD SENSITIVITY (ROT_AvoidDead & POL_Vega & SoftBeta & CloseTie)] ===")
    for amp_th, beta_th in [(0.025, 0.60), (0.025, 0.70), (0.030, 0.70), (0.035, 0.70), (0.030, 0.80)]:
        eval_cfg(f"C2+a1c_rot(a<{amp_th*100:.1f}%,b<{beta_th:.1f})", b, rmaps, {
            "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot",
            "rot_amp_min": amp_th, "rot_beta_min": beta_th,
        }, qd_e0, e0_exit)
    for amp_th, beta_th in [(0.025, 0.70), (0.030, 0.70), (0.035, 0.70)]:
        eval_cfg(f"C2+rot_a1c(a<{amp_th*100:.1f}%,b<{beta_th:.1f})", b, rmaps, {
            "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "rot_then_a1c",
            "rot_amp_min": amp_th, "rot_beta_min": beta_th,
        }, qd_e0, e0_exit)
    for pv in (1.00, 1.05, 1.10):
        eval_cfg(f"C2+a1c_bg(pol_vega>={pv:.2f})", b, rmaps, {
            "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg",
            "pol_vega_min": pv,
        }, qd_e0, e0_exit)
    for sb in (0.70, 0.80, 0.90):
        eval_cfg(f"C2+a1c_beta(beta>={sb:.2f})", b, rmaps, {
            "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_beta",
            "soft_beta_min": sb,
        }, qd_e0, e0_exit)
    for cg in (2.0, 3.0, 4.0):
        eval_cfg(f"C2+a1c_rot+CloseTie(gap<={cg:.1f})", b, rmaps, {
            "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot",
            "ct_mode": "d1d2", "ct_gap": cg, "ct_same_tier": True,
        }, qd_e0, e0_exit)

    print("\n=== [2. IS+VAL 30x MC (+-10% PARAMS + 10% RANDOM SIGNAL DAY DROP)] ===")
    cands = [
        ("E0", {"top_k": 8}),
        ("A1c", {"a_mode": "a1c_nonpol", "tier_mode": "a1c_only"}),
        ("C2", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only"}),
        ("S_A1c_Rot", {"a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot"}),
        ("S_C2_RotA1c", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "rot_then_a1c"}),
        ("S_C2_A1cRot", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot"}),
        ("S_C2_SoftBeta", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_beta"}),
        ("S_C2_CloseTie", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "d1d2", "ct_same_tier": True}),
        ("S_C2_A1cRot_CT", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot", "ct_mode": "d1d2", "ct_same_tier": True}),
        ("S_A1c_BG", {"a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg"}),
        ("S_C2_A1cBG", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg"}),
        ("S_C2_BGA1c", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "bg_then_a1c"}),
        ("S_C2_A1cBG_CT", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg", "ct_mode": "d1d2", "ct_same_tier": True}),
    ]
    nom_res = {nm: eval_cfg(nm, b, rmaps, cfg, qd_e0, e0_exit) for nm, cfg in cands}

    rng = np.random.default_rng(20261204)
    mc_iv: dict[str, list[float]] = {nm: [] for nm, _ in cands}
    mc_val: dict[str, list[float]] = {nm: [] for nm, _ in cands}
    all_dates = np.unique(b["feat"]["ds"])
    for _ in range(30):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
        dt, g_sc = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.9, 1.1))
        scm_b, hdm, brm, rcm, trm = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, mc)
        thm = float(B1_SPEC["thr"]) + dt
        keep_d = set(rng.choice(all_dates, size=int(len(all_dates) * 0.90), replace=False).tolist())
        drop_mask = np.array([d in keep_d for d in b["feat"]["ds"]], dtype=bool)
        scm_d = np.where(drop_mask, scm_b, -1e9)
        ex_m = {**e0_exit, "harv_pk": 0.20 * float(rng.uniform(0.9, 1.1)), "harv_dd": 0.09 * float(rng.uniform(0.9, 1.1))}
        # Perturb L4.5 component thresholds jointly +-10%
        p_amp = 0.030 * float(rng.uniform(0.9, 1.1))
        p_rbeta = 0.70 * float(rng.uniform(0.9, 1.1))
        p_sbeta = 0.80 * float(rng.uniform(0.9, 1.1))
        p_pvega = 1.05 * float(rng.uniform(0.9, 1.1))
        p_a1rk = 0.80 * float(rng.uniform(0.9, 1.1))
        p_m1t4 = 35.0 * float(rng.uniform(0.9, 1.1))
        p_ctgap = 3.0 * float(rng.uniform(0.9, 1.1))
        for nm, cfg in cands:
            c_m = dict(cfg)
            c_m.update({"rot_amp_min": p_amp, "rot_beta_min": p_rbeta, "soft_beta_min": p_sbeta,
                        "pol_vega_min": p_pvega, "a1_top_rk": p_a1rk, "m1_t4": p_m1t4, "ct_gap": p_ctgap})
            sp_m = {"label": nm, "cfg": c_m, "exit": ex_m}
            sc_m, tr_m, tk_m = apply_l45_scheme(b, sp_m, scm_d, brm, rcm, trm)
            qm = build_l45_queue(b, sc_m, tr_m, tk_m, sp_m, rmaps, VAL_HI, thr=thm, hd_arr=hdm, br_arr=brm, rc_arr=rcm)
            rm = run_l43_sim(b["px"], qm, b["ma5"], b["ctx43"], b["max_sc"], IS_LO, VAL_HI, 30.0, thm, ex_m, True, -2.0, 4.5 * g_sc)
            mc_iv[nm].append(slice_d15_metrics(rm, IS_LO, VAL_HI, True)["mult"])
            mc_val[nm].append(slice_d15_metrics(rm, VAL_LO, VAL_HI, True)["mult"])

    print("\n  --- IS+VAL MC30 Summary ---")
    for nm, _ in cands:
        a = np.array(mc_iv[nm])
        v = np.array(mc_val[nm])
        nom = nom_res[nm]["iv"]
        med = float(np.median(a))
        print(f"  {nm:16s} | nom_IV={nom:5.2f}x -> MC30_IV med={med:5.2f}x (p25={np.quantile(a,0.25):5.2f}x, ret={med/nom*100:5.1f}%) | MC30_VAL med={np.median(v):4.2f}x")


if __name__ == "__main__":
    main()
