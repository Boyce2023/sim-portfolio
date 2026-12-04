#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_ablation_and_sensitivity_l45.py — Truncation parity, +-25% sensitivity & LOO ablation."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L45 = Path(__file__).resolve().parent
sys.path.insert(0, str(L45))

from l45_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, EX_C6, IS_HI, IS_LO, L45_CACHE, VAL_HI, VAL_LO,
    VLT_HI, VLT_LO, build_l45_bundle, rss_mb, slice_d15_metrics,
)
from l45_schemes import apply_l45_scheme  # noqa: E402
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l45_audit_utils import perturb_l45_spec, verify_l45_trunc_parity  # noqa: E402
from l43_common import score_l41_scheme  # noqa: E402
from l43_sim_engine import eval_paired_diff_l43, run_l43_sim  # noqa: E402


def _eval_custom(
    tag: str, b: dict[str, Any], rmaps: dict[str, Any], sc: np.ndarray, tier: np.ndarray,
    tk: int, sp: dict[str, Any], sc_c2: np.ndarray, qd_c2: dict[int, list[dict[str, Any]]],
    e0_exit: dict[str, Any],
) -> dict[str, Any]:
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI)
    r = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, e0_exit, True, -2.0, 4.5)
    assert r["n_code6_ties"] == 0, f"{tag} code6 ties"
    mf = slice_d15_metrics(r, IS_LO, VLT_HI, True)
    mi = slice_d15_metrics(r, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(r, VAL_LO, VAL_HI, True)
    mvl = slice_d15_metrics(r, VLT_LO, VLT_HI, True)
    pi = build_paired_inputs_l45(b, sc_c2, qd_c2, sc, qd, 95.0, -2.0, 4.5)
    pdt = eval_paired_diff_l43(
        px, ma5, ctx43, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"],
        pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc, max_sc, e0_exit, e0_exit, include_vault=True,
    )
    return {
        "tag": tag, "full": mf["mult"], "ex3": mf["ex3_mult"], "mdd": mf["mdd_pct"], "cal": mf["calmar"],
        "is": mi["mult"], "val": mv["mult"], "vlt": mvl["mult"], "vlt_ex3": mvl["ex3_mult"],
        "t1_iv_vs_c2": pdt["iv"]["d_mean_pp"], "t1_vlt_vs_c2": pdt["vault"]["d_mean_pp"],
        "t1_vlt_ex1_vs_c2": pdt["vault"]["d_ex1_pp"],
    }


def _loo_tier_and_sc(
    b: dict[str, Any], use_m1: bool, use_a1c: bool, use_rot: bool,
    use_pol_vg: bool, use_sg_gb: bool, use_pb_av: bool, a1_first: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    br = b["br0"]
    is_pol = br == "POL"
    is_nonpol = ~is_pol
    rf, ctx43, feat, rcnt = b["rf"], b["ctx43"], b["feat"], b["rc0"]
    if use_m1:
        mkt_str = ((ctx43["t4"] >= 60.0) & (ctx43["t2"] >= 55.0)).any(axis=1)[rf["sig_ti"]]
        ok_pol = (rf["row_sw2_t4"] >= 35.0) | (feat["sw_r20"] >= 0.50) | (rcnt >= 1)
        sc = np.where(is_pol & mkt_str & (~ok_pol), -1e9, b["sc0"]).astype(np.float64)
    else:
        sc = b["sc0"].astype(np.float64, copy=True)

    a1c = (((b["def_rk"] >= 0.80) & is_nonpol) | is_pol) if use_a1c else np.zeros(len(sc), dtype=bool)
    gr = b["greeks"]
    bad = np.zeros(len(sc), dtype=bool)
    if use_rot:
        bad |= (br == "ROT") & ((gr["amp20"] < 0.030) | (gr["beta"] < 0.70))
    if use_pol_vg:
        bad |= (br == "POL") & ((gr["vega"] < 1.05) | (gr["beta"] < 0.70))
    if use_sg_gb:
        bad |= (br == "SG") & ((gr["gamma"] <= 0.0) | (gr["beta"] < 0.70))
    if use_pb_av:
        bad |= (br == "PB") & ((gr["alpha"] <= 0.0) | (gr["vol20"] < 0.025))
    good_g = ~bad
    if a1_first:
        tier = (2 * a1c.astype(np.int32) + good_g.astype(np.int32))
    else:
        tier = (2 * good_g.astype(np.int32) + a1c.astype(np.int32))
    return sc, tier


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L45_CACHE / "l45_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    full_trades = {eid: pd.read_csv(L45_CACHE / f"trades_{eid}.csv", dtype={"code": str}) for eid in specs}

    print("=== [1. 2024/12/31 Physical Truncation Parity Across All 10 Schemes] ===")
    trunc_parity = verify_l45_trunc_parity(specs, full_trades)
    all_ex = all(v["exact_match"] for v in trunc_parity.values())
    max_df = max(v["max_ret_diff"] for v in trunc_parity.values())
    print(f"  all_exact={all_ex} | max_ret_diff={max_df}")
    for eid, tv in trunc_parity.items():
        print(f"    {eid:15s}: n_tr={tv['n_trunc']:2d} n_full={tv['n_full']:2d} match={tv['exact_match']} diff={tv['max_ret_diff']}")
    assert all_ex and max_df == 0.0, f"Trunc parity fail: {trunc_parity}"
    gc.collect()

    b = build_l45_bundle(VLT_HI, "full")
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    e0_exit = {"exit_mode": "e0", **EX_C6}
    sc_c2, tr_c2, tk_c2 = apply_l45_scheme(b, specs["C2"])
    qd_c2 = build_l45_queue(b, sc_c2, tr_c2, tk_c2, specs["C2"], rmaps, VLT_HI)

    rows_ab: list[dict[str, Any]] = []
    print("\n=== [2. Core Threshold +-25% Sensitivity] ===")
    sens_defs = [
        ("SENS_RotAmp_2.25%", "S3_C2_Rot", {"rot_amp_min": 0.0225}),
        ("SENS_RotAmp_2.50%", "S3_C2_Rot", {"rot_amp_min": 0.0250}),
        ("SENS_RotAmp_3.00%_NOM", "S3_C2_Rot", {"rot_amp_min": 0.0300}),
        ("SENS_RotAmp_3.50%", "S3_C2_Rot", {"rot_amp_min": 0.0350}),
        ("SENS_RotAmp_3.75%", "S3_C2_Rot", {"rot_amp_min": 0.0375}),
        ("SENS_RotBeta_0.525", "S3_C2_Rot", {"rot_beta_min": 0.525}),
        ("SENS_RotBeta_0.70_NOM", "S3_C2_Rot", {"rot_beta_min": 0.70}),
        ("SENS_RotBeta_0.875", "S3_C2_Rot", {"rot_beta_min": 0.875}),
        ("SENS_A1cRk_0.75", "S3_C2_Rot", {"a1_top_rk": 0.75}),
        ("SENS_A1cRk_0.80_NOM", "S3_C2_Rot", {"a1_top_rk": 0.80}),
        ("SENS_A1cRk_0.85", "S3_C2_Rot", {"a1_top_rk": 0.85}),
        ("SENS_SoftBeta_0.60", "S2_C2_SoftBeta", {"soft_beta_min": 0.60}),
        ("SENS_SoftBeta_0.80_NOM", "S2_C2_SoftBeta", {"soft_beta_min": 0.80}),
        ("SENS_SoftBeta_1.00", "S2_C2_SoftBeta", {"soft_beta_min": 1.00}),
        ("SENS_CloseTieGap_2.0", "S5_C2_CloseTie", {"ct_gap": 2.0}),
        ("SENS_CloseTieGap_3.0_NOM", "S5_C2_CloseTie", {"ct_gap": 3.0}),
        ("SENS_CloseTieGap_4.0", "S5_C2_CloseTie", {"ct_gap": 4.0}),
        ("SENS_PolVega_0.95", "S6_C2_BG", {"pol_vega_min": 0.95}),
        ("SENS_PolVega_1.05_NOM", "S6_C2_BG", {"pol_vega_min": 1.05}),
        ("SENS_PolVega_1.15", "S6_C2_BG", {"pol_vega_min": 1.15}),
    ]
    for nm, base_id, ov in sens_defs:
        sp = {"label": nm, "cfg": {**specs[base_id]["cfg"], **ov}, "exit": e0_exit}
        sc, tier, tk = apply_l45_scheme(b, sp)
        r = _eval_custom(nm, b, rmaps, sc, tier, tk, sp, sc_c2, qd_c2, e0_exit)
        r["group"] = "SENS_25PCT"
        rows_ab.append(r)
        print(f"  {nm:26s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['cal']:4.2f} | T1_VLT={r['t1_vlt_vs_c2']:+5.2f}pp")

    print("\n=== [3. Leave-One-Out Ablation on S7_Full_All & S3_C2_Rot] ===")
    loo_defs = [
        # (name, m1, a1c, rot, pol_vg, sg_gb, pb_av, ct_mode)
        ("LOO_S7_Full_INTACT", True, True, True, True, True, True, "d1d2"),
        ("LOO_S7_drop_CloseTie(=S6)", True, True, True, True, True, True, "none"),
        ("LOO_S7_drop_POL_VegaBeta", True, True, True, False, True, True, "d1d2"),
        ("LOO_S7_drop_SG_GammaBeta", True, True, True, True, False, True, "d1d2"),
        ("LOO_S7_drop_PB_AlphaVol", True, True, True, True, True, False, "d1d2"),
        ("LOO_S7_drop_ROT_AvoidDead", True, True, False, True, True, True, "d1d2"),
        ("LOO_S7_drop_A1c", True, False, True, True, True, True, "d1d2"),
        ("LOO_S7_drop_M1", False, True, True, True, True, True, "d1d2"),
        ("LOO_S6_drop_POL_VegaBeta", True, True, True, False, True, True, "none"),
        ("LOO_S6_drop_M1", False, True, True, True, True, True, "none"),
        ("LOO_S3_C2_Rot_INTACT", True, True, True, False, False, False, "none"),
        ("LOO_S3_drop_M1(=S1)", False, True, True, False, False, False, "none"),
        ("LOO_S3_drop_A1c(M1+Rot)", True, False, True, False, False, False, "none"),
        ("LOO_S3_drop_ROT(=C2)", True, True, False, False, False, False, "none"),
        ("LOO_S3_plus_CloseTie", True, True, True, False, False, False, "d1d2"),
        ("LOO_S3_plus_SG_GammaBeta", True, True, True, False, True, False, "none"),
    ]
    for nm, u_m1, u_a1, u_rt, u_pv, u_sg, u_pb, ct in loo_defs:
        sc, tier = _loo_tier_and_sc(b, u_m1, u_a1, u_rt, u_pv, u_sg, u_pb, True)
        sp_c = {"label": nm, "cfg": {"ct_mode": ct, "ct_gap": 3.0, "ct_d1": 35.0, "ct_d2": 48.0, "ct_same_tier": True, "ct_skip_pol": True}, "exit": e0_exit}
        r = _eval_custom(nm, b, rmaps, sc, tier, 999, sp_c, sc_c2, qd_c2, e0_exit)
        r["group"] = "LOO_ABLATION"
        rows_ab.append(r)
        print(f"  {nm:28s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['cal']:4.2f} | T1_IV={r['t1_iv_vs_c2']:+5.3f}pp T1_VLT={r['t1_vlt_vs_c2']:+5.2f}pp(ex1={r['t1_vlt_ex1_vs_c2']:+5.2f}pp)")

    # MC50 on key LOO variants (S3_plus_SG, S6_drop_POL, LOO_S3_drop_A1c) to compare directly with S3_C2_Rot & C2
    print("\n=== [4. MC50 on Key LOO Variants] ===")
    rng = np.random.default_rng(20261204)
    all_dates = np.unique(b["feat"]["ds"])
    mc_loo_defs = [
        ("S3_C2_Rot", True, True, True, False, False, False),
        ("S3_drop_M1(S1)", False, True, True, False, False, False),
        ("S3_drop_A1c", True, False, True, False, False, False),
        ("S3_plus_SG", True, True, True, False, True, False),
        ("S6_drop_POL", True, True, True, False, True, True),
    ]
    mc_res: dict[str, dict[str, list[float]]] = {x[0]: {"full": [], "vlt": [], "mdd": []} for x in mc_loo_defs}
    for _ in range(50):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
        dt, g_sc = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.9, 1.1))
        scm_b, hdm, brm, rcm, trm = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, mc)
        thm = float(B1_SPEC["thr"]) + dt
        keep_d = set(rng.choice(all_dates, size=int(len(all_dates) * 0.90), replace=False).tolist())
        scm_d = np.where(np.array([d in keep_d for d in b["feat"]["ds"]], dtype=bool), scm_b, -1e9)
        ex_m = {**e0_exit, "harv_pk": 0.20 * float(rng.uniform(0.9, 1.1)), "harv_dd": 0.09 * float(rng.uniform(0.9, 1.1))}
        p_amp, p_rb = 0.030 * float(rng.uniform(0.9, 1.1)), 0.70 * float(rng.uniform(0.9, 1.1))
        p_a1 = 0.80 * float(rng.uniform(0.9, 1.1))
        p_m1 = 35.0 * float(rng.uniform(0.9, 1.1))
        for nm, u_m1, u_a1, u_rt, u_pv, u_sg, u_pb in mc_loo_defs:
            is_pol = brm == "POL"
            sc = np.where(is_pol & (((b["ctx43"]["t4"] >= 60.0) & (b["ctx43"]["t2"] >= 55.0)).any(axis=1)[b["rf"]["sig_ti"]]) & (~((b["rf"]["row_sw2_t4"] >= p_m1) | (b["feat"]["sw_r20"] >= 0.50) | (rcm >= 1))), -1e9, scm_d) if u_m1 else scm_d.astype(np.float64)
            a1c = (((b["def_rk"] >= p_a1) & (~is_pol)) | is_pol) if u_a1 else np.zeros(len(sc), dtype=bool)
            gr = b["greeks"]
            bad = np.zeros(len(sc), dtype=bool)
            if u_rt: bad |= (brm == "ROT") & ((gr["amp20"] < p_amp) | (gr["beta"] < p_rb))
            if u_sg: bad |= (brm == "SG") & ((gr["gamma"] <= 0.0) | (gr["beta"] < p_rb))
            if u_pb: bad |= (brm == "PB") & ((gr["alpha"] <= 0.0) | (gr["vol20"] < 0.025))
            tier = (2 * a1c.astype(np.int32) + (~bad).astype(np.int32))
            qm = build_l45_queue(b, sc, tier, 999, {"cfg": {"ct_mode": "none"}}, rmaps, VLT_HI, thr=thm, hd_arr=hdm, br_arr=brm, rc_arr=rcm)
            rm = run_l43_sim(b["px"], qm, b["ma5"], b["ctx43"], b["max_sc"], IS_LO, VLT_HI, 30.0, thm, ex_m, True, -2.0, 4.5 * g_sc)
            mc_res[nm]["full"].append(slice_d15_metrics(rm, IS_LO, VLT_HI, True)["mult"])
            mc_res[nm]["vlt"].append(slice_d15_metrics(rm, VLT_LO, VLT_HI, True)["mult"])
            mc_res[nm]["mdd"].append(slice_d15_metrics(rm, IS_LO, VLT_HI, True)["mdd_pct"])

    mc_loo_summary = {}
    for nm, *_ in mc_loo_defs:
        af, av, am = np.array(mc_res[nm]["full"]), np.array(mc_res[nm]["vlt"]), np.array(mc_res[nm]["mdd"])
        mc_loo_summary[nm] = {"full_med": round(float(np.median(af)), 2), "vlt_med": round(float(np.median(av)), 2), "worst_mdd": round(float(np.min(am)), 2)}
        print(f"  MC50 {nm:16s}: full_med={mc_loo_summary[nm]['full_med']:6.2f}x | vlt_med={mc_loo_summary[nm]['vlt_med']:4.2f}x | worst_mdd={mc_loo_summary[nm]['worst_mdd']:5.1f}%")

    pd.DataFrame(rows_ab).to_csv(L45 / "ablation_sensitivity.csv", index=False)
    (L45_CACHE / "l45_ablation_results.json").write_text(json.dumps({
        "trunc_parity": trunc_parity, "rows": rows_ab, "mc_loo": mc_loo_summary, "runtime_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2B DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
