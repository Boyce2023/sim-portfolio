#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_refine_iv.py — Diagnose Top1-Daily Paired_Diff & no-squat Buwen/Trend exits strictly on IS+VAL."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L42 = Path(__file__).resolve().parent
sys.path.insert(0, str(L42))

from l42_common import (  # noqa: E402
    B1_SPEC, EX_C6, IS_HI, IS_LO, VAL_HI, VAL_LO, build_exit_ctx,
    load_l41_fwd, load_l41_pool, load_px_hub, prepare_l41_extras,
    prepare_w10_features, score_l41_scheme, slice_d15_metrics,
)
from l42_sim_engine import (  # noqa: E402
    build_l41_queue, eval_l42_paired_diff, eval_single_signal_l42, prepare_ext_siphon, prepare_px_tech, run_l42_sim,
)


def eval_custom_rule(
    px: dict[str, Any], tech: dict[str, np.ndarray], ctx: dict[str, Any], siph: dict[str, np.ndarray],
    qd: dict[int, list[dict[str, Any]]], ds_t1: np.ndarray, ent_t1: np.ndarray, jj_t1: np.ndarray, hd_t1: np.ndarray,
    ds_all: np.ndarray, ent_all: np.ndarray, jj_all: np.ndarray, hd_all: np.ndarray,
    name: str, cfg: dict[str, Any], cfg_e0: dict[str, Any],
) -> None:
    pass


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI
    fwd = load_l41_fwd("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, B1_SPEC)
    qd = build_l41_queue(df, px, sc, B1_SPEC["thr"], hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VAL_HI)
    tech = prepare_px_tech(px)
    ctx = build_exit_ctx(px, VAL_HI)
    siph = prepare_ext_siphon(ctx, df, sc)

    # Extract Top1 daily signal per day in IS+VAL (independent of slot clock, free of multi-signal cluster bias)
    gap = fwd["gap_pct"].to_numpy(float)
    sig_m = (sc >= B1_SPEC["thr"]) & (gap >= B1_SPEC["min_gap"]) & (gap <= B1_SPEC["max_gap"])
    df_sig = pd.DataFrame({
        "ds": feat["ds"][sig_m], "tier": tier[sig_m], "sc": sc[sig_m], "tie": feat["tie_ortho"][sig_m],
        "ent": df["sig_ti"].to_numpy(np.int32)[sig_m] + 1, "jj": df["j"].to_numpy(np.int32)[sig_m], "hd": hd[sig_m],
    })
    df_t1 = df_sig.sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first().reset_index()
    print(f"[IS+VAL Signals] All={len(df_sig)}, Daily_Top1={len(df_t1)}")

    # Compare E0 vs several candidate configs on BOTH Daily_Top1 Paired_Diff AND All Paired_Diff AND Single_Slot!
    cfg_e0 = {"mode": "e0", **EX_C6}
    from step1_calibrate_iv import __name__ as _unused
    # First check Daily_Top1 PD for the v1 candidates
    v1_list = [
        ("E0_Baseline", cfg_e0),
        ("E1_MA10_1d_pk8", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 1, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("E1_MA10_2d_pk8", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 2, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("E2_Div_MA10_pk8", {"mode": "e2_div", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "early_days": 5, "early_max_ret": -0.05, "sharp_r1": -0.05, "vol_mult": 1.0, "confirm_days": 2, "max_hold": 60}),
        ("E3_Tier_2d_MA5", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 2, "max_hold": 60}),
        ("E4_Sec_MA10_MA5_2d", {"mode": "e4_sector", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "confirm_days": 2, "max_hold": 60}),
        ("EC_Crash85_a1", {"mode": "buwen_crash", "crash_r1": -0.085, "crash_r2": -0.12, "crash_min_age": 1, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EM_SW80g50_a4", {"mode": "buwen_mainline", "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("ED_Dual_80_85_10d", {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "crash_min_age": 4, "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 10, "launch_thr": 0.08, "flat_cr": 0.04, "max_hold": 60}),
    ]
    print("\n=== Daily_Top1 Paired_Diff (N=485 unique days in IS+VAL) ===")
    for nm, cfg in v1_list:
        pdt = eval_l42_paired_diff(px, tech, ctx, siph, df_t1["ds"].to_numpy(), df_t1["ent"].to_numpy(np.int32), df_t1["jj"].to_numpy(np.int32), df_t1["hd"].to_numpy(np.int16), cfg_e0, cfg)
        pi, pv, piv = pdt["is"], pdt["val_ex924"], pdt["iv"]
        print(f"  {nm:20s}: T1_IS={pi['d_mean_pp']:+5.2f}p T1_VL={pv['d_mean_pp']:+5.2f}p T1_IV={piv['d_mean_pp']:+5.2f}p (wr={piv['chg_wr_pct']:4.1f}% chg={piv['n_chg']:3d} hold={piv['hold_old']:4.1f}->{piv['hold_new']:4.1f} p90={piv['p90_old_pct']:4.1f}->{piv['p90_new_pct']:4.1f}%)")


if __name__ == "__main__":
    main()
