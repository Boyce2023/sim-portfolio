#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_s1_is_calibration.py
Strictly IS-only (2021-01-04 .. 2024-12-31) calibration of S1 Dual-Track (SW2 + KPL PIT Theme)
T1A and T1B candidates, using NF_TRUNC + BD_TRUNC (zero 2025-2026 access).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S1_LIB_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (
    str(DIR), str(S1_LIB_DIR),
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_theme_panel as ptp  # noqa: E402
import step2_s1_theme_anatomy as s2a  # noqa: E402
import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def compute_s1_theme_variants(df_s1: pd.DataFrame, panels: dict, use_ir: bool = False) -> pd.DataFrame:
    parts = []
    for ds, g in df_s1.groupby("date", sort=False):
        parts.append(s2a.score_s1_tracks_for_day(g, panels[str(ds)], use_ir=use_ir, inst_mode="aw"))
    enr = pd.concat(parts).sort_index()
    out = pd.concat([df_s1, enr], axis=1)

    base_sc = out["sc_C_sector_leader"].to_numpy(np.int64)
    sw2_gate = (out["C_sec_rank"].to_numpy() <= 2) & (out["C_sec_score"].to_numpy() >= 14)
    thm_rk = out["thm_best_rk"].to_numpy()
    thm_sc = out["thm_best_sc"].to_numpy()
    dual_rk = out["dual_sec_rk"].to_numpy()
    dual_sc = out["dual_sec_sc"].to_numpy()

    # Base score without original C_sec_gate and C_intra_lead
    r1 = out["r1"].fillna(0.0).to_numpy(np.float64)
    r5_ex_sw2 = out["r5_ex_sw2"].fillna(0.0).to_numpy(np.float64)
    intra_sw2 = out["intra_r20_rk"].fillna(0.5).to_numpy(np.float64)
    intra_thm = out["thm_best_intra_r20"].fillna(0.5).to_numpy(np.float64)
    amtr20 = out["amtr20"].fillna(1.0).to_numpy(np.float64)
    dsh120 = out["dsh120"].fillna(60.0).to_numpy(np.float64)

    c_intra_orig = out["C_intra_lead_pts"].to_numpy(np.int64)
    c_gate_orig = np.where(sw2_gate, 10, -40)
    sc_base_nogate = base_sc - c_gate_orig - c_intra_orig

    # Intra leadership using best track (sw2 or theme)
    best_intra = np.where(sw2_gate, intra_sw2, np.maximum(intra_sw2, intra_thm))
    r5_ex_thm = out["r5"].fillna(0.0).to_numpy(np.float64) - out["thm_best_r5"].fillna(0.0).to_numpy(np.float64)
    best_r5ex = np.where(sw2_gate, r5_ex_sw2, np.maximum(r5_ex_sw2, r5_ex_thm))
    c_intra_dual = (
        np.where(best_intra >= 0.65, 6, np.where(best_r5ex > 0.0, 3, 0))
        + np.where((r1 >= 0.065) & (amtr20 >= 1.20), 8, np.where(r1 < 0.055, -6, 2))
        + np.where((dsh120 >= 75) & (r1 < 0.065), -8, 0)
    )

    # T1A variants:
    # 1) T1A_UnionTop1: SW2_top2 OR (THM_rk<=1 & THM_sc>=14)
    g_u1 = sw2_gate | ((thm_rk <= 1) & (thm_sc >= 14))
    out["sc_T1A_union1"] = sc_base_nogate + np.where(g_u1, 10, -40) + c_intra_dual

    # 2) T1A_UnionTop2: SW2_top2 OR (THM_rk<=2 & THM_sc>=14)
    g_u2 = sw2_gate | ((thm_rk <= 2) & (thm_sc >= 14))
    out["sc_T1A_union2"] = sc_base_nogate + np.where(g_u2, 10, -40) + c_intra_dual

    # 3) T1A_DualMerged3: unified dual_sec_rk<=3 & dual_sec_sc>=14
    g_m3 = (dual_rk <= 3) & (dual_sc >= 14)
    out["sc_T1A_merged3"] = sc_base_nogate + np.where(g_m3, 10, -40) + c_intra_dual

    # 4) T1A_DualMerged2: unified dual_sec_rk<=2 & dual_sec_sc>=14
    g_m2 = (dual_rk <= 2) & (dual_sc >= 14)
    out["sc_T1A_merged2"] = sc_base_nogate + np.where(g_m2, 10, -40) + c_intra_dual

    # T1B variants: KPL daily mainline pulse bonus / weak-theme guard
    kpl1_stk = out["stk_kpl_1d"].to_numpy(np.int64)
    kpl5_stk = out["stk_kpl_5d"].to_numpy(np.int64)
    thm_k1 = out["thm_best_kpl1"].to_numpy(np.int64)
    thm_k5 = out["thm_best_kpl5"].to_numpy(np.int64)
    kpl_res_pts = np.where(kpl1_stk > 0, 6, np.where((thm_k5 >= 3) | (kpl5_stk > 0), 3, 0))
    # Also test soft non-KPL penalty when neither stock nor theme had KPL activity
    kpl_soft_pts = np.where((kpl1_stk > 0) | (thm_k1 >= 2), 6, np.where((thm_k5 >= 3) | (kpl5_stk > 0), 3, -4))

    out["sc_T1B_u1_kplpos"] = out["sc_T1A_union1"] + kpl_res_pts
    out["sc_T1B_u2_kplpos"] = out["sc_T1A_union2"] + kpl_res_pts
    out["sc_T1B_u1_kplsoft"] = out["sc_T1A_union1"] + kpl_soft_pts
    out["sc_T1B_u2_kplsoft"] = out["sc_T1A_union2"] + kpl_soft_pts
    # Also T1B on SW2-only C_sec_lead + KPL pulse (pure T1B ablation)
    out["sc_T1B_sw2_kplsoft"] = base_sc + kpl_soft_pts
    return out


def main() -> None:
    t0 = time.time()
    df_full = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_is = df_full[df_full["date"] <= "2024-12-31"].copy().reset_index(drop=True)
    df_is = lib.compute_candidate_scores(df_is)
    is_dates = set(df_is["date"].astype(str).unique())

    panels_kpl = ptp.compute_pit_theme_day_panels(lib.NF_TRUNC, "2024-12-31", is_dates, include_ir=False)
    df_is = compute_s1_theme_variants(df_is, panels_kpl, use_ir=False)

    ctx_t = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str="2024-12-31")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, df_is, cutoff_str="2024-12-31")
    env = ctx_t["env"]

    cands = [
        ("BASE_C125", "sc_C_sector_leader", [125]),
        ("T1A_union1", "sc_T1A_union1", [120, 125, 130]),
        ("T1A_union2", "sc_T1A_union2", [120, 125, 130]),
        ("T1A_merged2", "sc_T1A_merged2", [120, 125]),
        ("T1A_merged3", "sc_T1A_merged3", [120, 125]),
        ("T1B_u1_kplpos", "sc_T1B_u1_kplpos", [125, 128, 130]),
        ("T1B_u2_kplpos", "sc_T1B_u2_kplpos", [125, 128, 130]),
        ("T1B_u1_kplsoft", "sc_T1B_u1_kplsoft", [120, 125, 128]),
        ("T1B_u2_kplsoft", "sc_T1B_u2_kplsoft", [120, 125, 128]),
        ("T1B_sw2_kplsoft", "sc_T1B_sw2_kplsoft", [120, 125]),
    ]

    print(f"=== IS (2021-2024) S1 Theme Calibration (30 bps, Mode_B) | T={env.T} ===")
    for nm, col, thrs in cands:
        for thr in thrs:
            ovr = dict(ctx_t["sigs"])
            ovr["S1"] = lib.build_s1_sigs_from_df(ctx_t, df_is, col, thr, top_k=5)
            sp_s1 = {"S1": ("S1", thr, 40)}
            sp_v = dict(vs.V32_SPEC); sp_v["S1"] = ("S1", thr, 40)
            rs1, _ = vs.sim_v32(ctx_t, strat_spec=sp_s1, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr)
            rv, _ = vs.sim_v32(ctx_t, strat_spec=sp_v, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            es1 = lib.eval_windows(env, rs1, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            ev = lib.eval_windows(env, rv, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            print(f"  {nm:16s} thr={thr:3d} | S1: n={es1['n_trades']:2d} wr={es1['win_rate_pct']:5.1f}% mult={es1['mult']:6.3f}x ex3={es1['ex_top3_mult']:5.3f}x mdd={es1['mdd_pct']:6.2f}% | V33: n={ev['n_trades']:2d}(S1={ev['n_S1']}) mult={ev['mult']:6.3f}x ex3={ev['ex_top3_mult']:5.3f}x mdd={ev['mdd_pct']:6.2f}% cal={ev['calmar']:.2f}")

    # Also print IS trades of top candidates vs BASE_C125
    for nm, col, thr in [("BASE_C125", "sc_C_sector_leader", 125), ("T1A_union1", "sc_T1A_union1", 125), ("T1B_u1_kplsoft", "sc_T1B_u1_kplsoft", 125)]:
        ovr = dict(ctx_t["sigs"]); ovr["S1"] = lib.build_s1_sigs_from_df(ctx_t, df_is, col, thr, 5)
        rs1, _ = vs.sim_v32(ctx_t, strat_spec={"S1": ("S1", thr, 40)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr)
        print(f"\n--- IS Trades: {nm} (thr={thr}) ---")
        for tr in rs1["trades"].itertuples(index=False):
            print(f"  sig={tr.signal_date} ex={tr.exit_date} {tr.ticker} {tr.name:6s} {tr.sw2:8s} sc={tr.score} ret={tr.ret_pct:+6.2f}%")

    print(f"\nElapsed: {round(time.time()-t0, 1)}s")


if __name__ == "__main__":
    main()
