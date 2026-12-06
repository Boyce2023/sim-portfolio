#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_ablation_and_trunc.py — 2024-12-31 physical truncation parity, full LOO MC100 ablation & +-25% smoothness."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FINAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FINAL_DIR))

from l46_final_common import (  # noqa: E402
    B1_SPEC, E0_EXIT, FINAL_CACHE, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_final_context, build_l45_queue, build_paired_inputs_l45,
    eval_paired_diff_l43, rss_mb, score_l41_scheme, slice_d15_metrics,
)
from l44_common import compute_best_comp_rk  # noqa: E402
from l46_final_schemes import (  # noqa: E402
    FROZEN_FINAL_SPECS, apply_final_scheme, perturb_final_spec,
    run_final_sim, sample_mc_world,
)


def verify_trunc_parity(specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL frozen schemes."""
    ctx_tr = build_final_context("2024-12-31", "trunc")
    b_tr, rmaps_tr = ctx_tr["b"], ctx_tr["rmaps"]
    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_final_scheme(ctx_tr, sp)
        qd = build_l45_queue(b_tr, sc, tier, tk, sp, rmaps_tr, "2024-12-31", hd_arr=hd, br_arr=br)
        rt = run_final_sim(ctx_tr, qd, sp, IS_LO, "2024-12-31", 30.0, 95.0, True, -2.0, 4.5)
        tr_t = rt["trades"]
        tr_t = tr_t[tr_t["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_t.empty else tr_t
        tr_f = full_trades[eid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f
        same_n = len(tr_t) == len(tr_f)
        max_d, same_tk, same_dt = 0.0, False, False
        if same_n and len(tr_t) > 0:
            same_tk = bool((tr_t["code"].to_numpy() == tr_f["code"].to_numpy()).all())
            same_dt = bool((tr_t["entry_date"].to_numpy() == tr_f["entry_date"].to_numpy()).all())
            max_d = float(np.max(np.abs(tr_t["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        out[eid] = {
            "n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)),
            "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6),
            "max_ret_diff": round(max_d, 8),
        }
    return out


def build_comprehensive_loo_specs(specs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build full LOO ablation ladder covering Core6(T6), Lean4(T4), and Lean4_Spread(T10)."""
    sp6 = specs["T6_Core6_W10"]
    c6 = dict(sp6["cfg"])
    sp10 = specs["T10_Lean4_Spread"]
    c10 = dict(sp10["cfg"])

    def _m6(label: str, uw1: bool = True, **ov: Any) -> dict[str, Any]:
        return {"label": label, "use_w1c3": uw1, "modules": [], "cfg": {**c6, **ov}, "exit": E0_EXIT}

    def _m10(label: str, **ov: Any) -> dict[str, Any]:
        return {"label": label, "use_w1c3": False, "modules": [], "cfg": {**c10, **ov}, "exit": E0_EXIT}

    return {
        "T6_INTACT": sp6,
        "T6_drop_W1_All": _m6("T6 minus W1_C3", uw1=False, b2_mode="none", b3_m1_exempt=False, b5_mode="none"),
        "T6_drop_W1_B2": _m6("T6 minus W1_B2", b2_mode="none"),
        "T6_drop_W1_B3": _m6("T6 minus W1_B3", b3_m1_exempt=False),
        "T6_drop_W1_B5": _m6("T6 minus W1_B5", b5_mode="none"),
        "T6_drop_W2C": _m6("T6 minus W2C", w2c_w_lag=0.0),
        "T6_drop_W4A_All": _m6("T6 minus W4A_Core", w4_fine_mode="none", w4_w_fine=0.0, w4_swd_pen=0.0, w4_pwr_pen=0.0, w4_cyz_pen=0.0),
        "T6_drop_W4A_Spread": _m6("T6 minus W4A_Spread", w4_fine_mode="none", w4_w_fine=0.0),
        "T6_drop_W4A_SWD": _m6("T6 minus W4A_SWD", w4_swd_pen=0.0),
        "T6_drop_W4A_Pwr": _m6("T6 minus W4A_Pwr", w4_pwr_pen=0.0),
        "T6_drop_W4A_CYZ": _m6("T6 minus W4A_CYZ", w4_cyz_pen=0.0),
        "T6_drop_W4B1_All_eq_T5": specs["T5_Core5_NoW4B1"],
        "T6_drop_W4B1_Crowd": _m6("T6 minus W4B1_Crowd", w4b_w_cr=0.0),
        "T6_drop_W4B1_ActPM": _m6("T6 minus W4B1_ActPM", w4b_w_act=0.0),
        "T6_drop_W5B": _m6("T6 minus W5B", w5b_mode="none"),
        "T6_drop_W5C": _m6("T6 minus W5C", w5c_mode="none"),
        "T4_Lean4_W2_W4A_W5BC": specs["T4_Lean_W2_W4A_W5BC"],
        "T10_Lean4_Spread_INTACT": sp10,
        "T10_drop_W2C": _m10("T10 minus W2C", w2c_w_lag=0.0),
        "T10_drop_W4A_Spread": _m10("T10 minus W4A_Spread", w4_fine_mode="none", w4_w_fine=0.0),
        "T10_drop_W5B": _m10("T10 minus W5B", w5b_mode="none"),
        "T10_drop_W5C": _m10("T10 minus W5C", w5c_mode="none"),
    }


def eval_nominal_row(
    group: str, tag: str, ctx: dict[str, Any], sp: dict[str, Any],
    sc_base: np.ndarray, qd_base: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    b, rmaps = ctx["b"], ctx["rmaps"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    sc, tier, tk, br, hd = apply_final_scheme(ctx, sp)
    qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
    r30 = run_final_sim(ctx, qd, sp, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5)
    r120 = run_final_sim(ctx, qd, sp, IS_LO, VLT_HI, 120.0, 95.0, True, -2.0, 4.5)
    assert r30["n_code6_ties"] == 0, f"{tag} code6 ties"
    mf, mi = slice_d15_metrics(r30, IS_LO, VLT_HI, True), slice_d15_metrics(r30, IS_LO, IS_HI, False)
    mv, mvl = slice_d15_metrics(r30, VAL_LO, VAL_HI, True), slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
    m120_f = slice_d15_metrics(r120, IS_LO, VLT_HI, True)
    pi = build_paired_inputs_l45(b, sc_base, qd_base, sc, qd, 95.0, -2.0, 4.5)
    pdt = eval_paired_diff_l43(
        px, ma5, ctx43, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"],
        pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc, max_sc, E0_EXIT, sp["exit"], include_vault=True,
    )
    return {
        "group": group, "tag": tag, "label": sp.get("label", tag),
        "full_30_mult": mf["mult"], "full_ex3": mf["ex3_mult"], "full_120_mult": m120_f["mult"],
        "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"],
        "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
        "vlt_30_mult": mvl["mult"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
        "t1_is_pp": pdt["is"]["d_mean_pp"], "t1_val_pp": pdt["val_ex924"]["d_mean_pp"],
        "t1_vlt_pp": pdt["vault"]["d_mean_pp"], "t1_vlt_wr": pdt["vault"]["chg_wr_pct"],
    }


def main() -> None:
    t0 = time.time()
    frozen = json.loads((FINAL_CACHE / "final_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    full_trades = {eid: pd.read_csv(FINAL_CACHE / f"trades_{eid}.csv", dtype={"code": str}) for eid in specs}

    print(f"=== [1. 2024-12-31 Physical Truncation Parity Across All {len(specs)} Frozen Schemes] ===")
    tp = verify_trunc_parity(specs, full_trades)
    all_ex = all(v["exact_match"] for v in tp.values())
    max_df = max(v["max_ret_diff"] for v in tp.values())
    print(f"  all_exact={all_ex} | max_ret_diff={max_df}")
    for eid, tv in tp.items():
        print(f"    {eid:22s}: n_tr={tv['n_trunc']:2d} n_full={tv['n_full']:2d} match={tv['exact_match']} diff={tv['max_ret_diff']}")
    assert all_ex and max_df == 0.0, f"Trunc parity failed: {tp}"
    gc.collect()

    ctx = build_final_context(VLT_HI, "full")
    b, rmaps = ctx["b"], ctx["rmaps"]
    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base, br_base, hd_base = apply_final_scheme(ctx, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI, hd_arr=hd_base, br_arr=br_base)

    loo_specs = build_comprehensive_loo_specs(specs)
    rows_ab: list[dict[str, Any]] = []
    print(f"\n=== [2. Leave-One-Out Ablation with Paired CRN MC100 ({len(loo_specs)} variants)] ===")
    for nm, sp in loo_specs.items():
        rows_ab.append(eval_nominal_row("LOO_ABLATION", nm, ctx, sp, sc_base, qd_base))

    mc_raw_step2 = json.loads((FINAL_CACHE / "mc100_raw.json").read_text())
    base_af = np.array(mc_raw_step2["BASE_L45"]["full"])
    base_av = np.array(mc_raw_step2["BASE_L45"]["vlt"])
    orig_def_rk = b["def_rk"]

    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {e: {"full": [], "vlt": [], "mdd": []} for e in loo_specs}
    all_dates = np.unique(b["feat"]["ds"])
    t_mc0 = time.time()
    try:
        for it in range(100):
            world = sample_mc_world(rng, all_dates)
            scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
            thm = float(B1_SPEC["thr"]) + world["dt"]
            kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
            scm_bd = np.where(kd_mask, scm_b, -1e9)
            mults = world["param_mults"]
            b["def_rk"] = compute_best_comp_rk(b["ctx44"], b["rf"], 0.40 * mults["w_op"], 0.30 * mults["w_zt"], 0.30 * mults["w_t4"])
            for nm, sp in loo_specs.items():
                sp_m, ex_m = perturb_final_spec(sp, world)
                sp_m["cfg"]["w_op"] = 0.40; sp_m["cfg"]["w_zt"] = 0.30; sp_m["cfg"]["w_t4"] = 0.30
                scm, tier_m, tk_m, brm_m, hdm_m = apply_final_scheme(ctx, sp_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
                qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
                rm = run_final_sim(ctx, qm, sp_m, IS_LO, VLT_HI, 30.0, thm, True, -2.0, 4.5 * world["g_sc"])
                mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
                mc_store[nm]["full"].append(mf_m["mult"])
                mc_store[nm]["vlt"].append(mv_m["mult"])
                mc_store[nm]["mdd"].append(mf_m["mdd_pct"])
            if it == 0:
                d_chk = abs(mc_store["T6_INTACT"]["full"][0] - mc_raw_step2["T6_Core6_W10"]["full"][0])
                assert d_chk < 1e-6, f"b_rk cache parity check failed: diff={d_chk}"
            if (it + 1) % 25 == 0:
                print(f"  LOO MC100 progress: {it+1}/100 ({time.time()-t_mc0:.1f}s)")
    finally:
        b["def_rk"] = orig_def_rk

    for r in rows_ab:
        nm = r["tag"]
        af, av, am = np.array(mc_store[nm]["full"]), np.array(mc_store[nm]["vlt"]), np.array(mc_store[nm]["mdd"])
        f_med, v_med = float(np.median(af)), float(np.median(av))
        r["mc100_full_med"] = round(f_med, 2)
        r["mc100_ret_pct"] = round(f_med / max(r["full_30_mult"], 1e-6) * 100.0, 1)
        r["mc100_vlt_med"] = round(v_med, 2)
        r["mc100_worst_mdd"] = round(float(np.min(am)), 2)
        r["mc100_beat_l45_pct"] = round(float((af > base_af).mean() * 100.0), 1)
        r["mc100_vlt_beat_l45_pct"] = round(float((av > base_av).mean() * 100.0), 1)
        print(
            f"  {nm:26s} | FULL={r['full_30_mult']:6.2f}x IS={r['is_30_mult']:5.2f}x VAL={r['val_30_mult']:4.2f}x VLT={r['vlt_30_mult']:4.2f}x Cal={r['full_calmar']:4.2f}"
            f" | MC100={r['mc100_full_med']:6.2f}x({r['mc100_ret_pct']:4.1f}%) VLT={r['mc100_vlt_med']:4.2f}x W_MDD={r['mc100_worst_mdd']:6.2f}% BeatL45={r['mc100_beat_l45_pct']:5.1f}%"
        )

    print("\n=== [3. +-25% Parameter Smoothness on T10_Lean4_Spread & T5_Core5_NoW4B1] ===")
    sens_defs = [
        ("T10_W2C_Lag_3.75", "T10_Lean4_Spread", "w2c_w_lag", 3.75),
        ("T10_W2C_Lag_5.00_NOM", "T10_Lean4_Spread", "w2c_w_lag", 5.0),
        ("T10_W2C_Lag_6.25", "T10_Lean4_Spread", "w2c_w_lag", 6.25),
        ("T10_W4A_Fine_7.5", "T10_Lean4_Spread", "w4_w_fine", 7.5),
        ("T10_W4A_Fine_10.0_NOM", "T10_Lean4_Spread", "w4_w_fine", 10.0),
        ("T10_W4A_Fine_12.5", "T10_Lean4_Spread", "w4_w_fine", 12.5),
        ("T10_W5B_Abps_9.0", "T10_Lean4_Spread", "w5b_abps_th", 9.0),
        ("T10_W5B_Abps_12.0_NOM", "T10_Lean4_Spread", "w5b_abps_th", 12.0),
        ("T10_W5B_Abps_15.0", "T10_Lean4_Spread", "w5b_abps_th", 15.0),
        ("T10_W5C_Sw_0.09", "T10_Lean4_Spread", "w5c_sw_th", 0.09),
        ("T10_W5C_Sw_0.12_NOM", "T10_Lean4_Spread", "w5c_sw_th", 0.12),
        ("T10_W5C_Sw_0.15", "T10_Lean4_Spread", "w5c_sw_th", 0.15),
        ("T5_W4A_Fine_7.5", "T5_Core5_NoW4B1", "w4_w_fine", 7.5),
        ("T5_W4A_Fine_10.0_NOM", "T5_Core5_NoW4B1", "w4_w_fine", 10.0),
        ("T5_W4A_Fine_12.5", "T5_Core5_NoW4B1", "w4_w_fine", 12.5),
        ("T5_W4A_SWD_6.0", "T5_Core5_NoW4B1", "w4_swd_pen", 6.0),
        ("T5_W4A_SWD_8.0_NOM", "T5_Core5_NoW4B1", "w4_swd_pen", 8.0),
        ("T5_W4A_SWD_10.0", "T5_Core5_NoW4B1", "w4_swd_pen", 10.0),
        ("T5_W4A_Pwr_6.0", "T5_Core5_NoW4B1", "w4_pwr_pen", 6.0),
        ("T5_W4A_Pwr_8.0_NOM", "T5_Core5_NoW4B1", "w4_pwr_pen", 8.0),
        ("T5_W4A_Pwr_10.0", "T5_Core5_NoW4B1", "w4_pwr_pen", 10.0),
    ]
    for sname, base_eid, pkey, pval in sens_defs:
        bsp = specs[base_eid]
        sp_s = {**bsp, "label": sname, "cfg": {**bsp["cfg"], pkey: pval}}
        rs = eval_nominal_row("SENS_25PCT", sname, ctx, sp_s, sc_base, qd_base)
        rows_ab.append(rs)
        print(f"  {sname:24s} | FULL={rs['full_30_mult']:6.2f}x IS={rs['is_30_mult']:5.2f}x VAL={rs['val_30_mult']:4.2f}x VLT={rs['vlt_30_mult']:4.2f}x Cal={rs['full_calmar']:4.2f}")

    pd.DataFrame(rows_ab).to_csv(FINAL_DIR / "ablation.csv", index=False)
    (FINAL_CACHE / "ablation_and_trunc.json").write_text(json.dumps({
        "trunc_parity": tp, "rows": rows_ab, "loo_mc100": mc_store,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }, indent=2, ensure_ascii=False))
    print(f"\n[STEP 3 ABLATION + TRUNC DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
