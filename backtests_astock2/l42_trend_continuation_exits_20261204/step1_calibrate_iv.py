#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_calibrate_iv.py — Strictly IS + VAL_EX924 (<= 2025-06-30, ZERO VAULT) calibration of all L4.2 exit engines."""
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
    build_l41_queue, eval_l42_paired_diff, prepare_ext_siphon, prepare_px_tech, run_l42_sim,
)


def main() -> None:
    t0 = time.time()
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI, "VAULT leak forbidden"
    fwd = load_l41_fwd("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, B1_SPEC)
    qd = build_l41_queue(df, px, sc, B1_SPEC["thr"], hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VAL_HI)

    tech = prepare_px_tech(px)
    ctx = build_exit_ctx(px, VAL_HI)
    siph = prepare_ext_siphon(ctx, df, sc)

    gap = fwd["gap_pct"].to_numpy(float)
    sig_m = (sc >= B1_SPEC["thr"]) & (gap >= B1_SPEC["min_gap"]) & (gap <= B1_SPEC["max_gap"])
    ds_s = feat["ds"][sig_m]
    ent_s = df["sig_ti"].to_numpy(np.int32)[sig_m] + 1
    jj_s = df["j"].to_numpy(np.int32)[sig_m]
    h_s = hd[sig_m]
    print(f"[IV Pool] B1 clean signals in IS+VAL: {int(sig_m.sum())} | prep {time.time()-t0:.1f}s")

    cfg_e0 = {"mode": "e0", **EX_C6}
    cands: list[tuple[str, dict[str, Any]]] = [
        ("E0_Baseline", cfg_e0),
        # E1: Pure Trend Ride
        ("E1_MA10_1d_pk8", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 1, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("E1_MA10_2d_pk8", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 2, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("E1_MA10_2d_pk5", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 2, "obs_days": 10, "launch_thr": 0.05, "flat_cr": 0.03, "max_hold": 60}),
        ("E1_MA20_1d_pk8", {"mode": "e1_ma", "ma_key": "ma20", "confirm_days": 1, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        # E2: Divergence Continuation
        ("E2_Div_MA10_pk8", {"mode": "e2_div", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "early_days": 5, "early_max_ret": -0.05, "sharp_r1": -0.05, "vol_mult": 1.0, "confirm_days": 2, "max_hold": 60}),
        ("E2_Div_MA10_10d", {"mode": "e2_div", "obs_days": 10, "launch_thr": 0.05, "flat_cr": 0.03, "early_days": 5, "early_max_ret": -0.06, "sharp_r1": -0.055, "vol_mult": 1.2, "confirm_days": 2, "max_hold": 60}),
        # E3: Profit Tiered MA
        ("E3_Tier_MA10_MA5", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "tier2_pk": 0.25, "tier2_dd": 0.04, "confirm_days": 1, "max_hold": 60}),
        ("E3_Tier_2d_MA5", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 2, "max_hold": 60}),
        # E4: Sector Breath Trend
        ("E4_Sec_MA10_MA5_1d", {"mode": "e4_sector", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "confirm_days": 1, "max_hold": 60}),
        ("E4_Sec_MA10_MA5_2d", {"mode": "e4_sector", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "confirm_days": 2, "max_hold": 60}),
        # Buwen 2: Sudden Crash (Zero MA)
        ("EC_Crash_r1_75_a1", {"mode": "buwen_crash", "crash_r1": -0.075, "crash_r2": -0.11, "crash_min_age": 1, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EC_Crash_r1_85_a1", {"mode": "buwen_crash", "crash_r1": -0.085, "crash_r2": -0.12, "crash_min_age": 1, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EC_Crash_r1_75_a4", {"mode": "buwen_crash", "crash_r1": -0.075, "crash_r2": -0.11, "crash_min_age": 4, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EC_Crash_r1_80_cliff", {"mode": "buwen_crash", "crash_r1": -0.080, "crash_r2": -0.115, "cliff_dd": 0.12, "crash_min_age": 4, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EC_PureCrash_NoBase", {"mode": "buwen_crash", "crash_r1": -0.075, "crash_r2": -0.11, "crash_min_age": 1, "use_base_flat": False, "max_hold": 45}),
        # Buwen 1: New Mainline Siphon (Zero MA)
        ("EM_SW_75g45_a4", {"mode": "buwen_mainline", "ext_t4_thr": 75.0, "t4_gap": 45.0, "own_fade_t4": 30.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EM_SW_80g50_a4", {"mode": "buwen_mainline", "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EM_SWSB_75_82_a4", {"mode": "buwen_mainline", "ext_t4_thr": 75.0, "t4_gap": 45.0, "ext_sb_thr": 82.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("EM_B1_106_a4", {"mode": "buwen_mainline", "ext_t4_thr": 75.0, "t4_gap": 45.0, "ext_b1_thr": 106.0, "own_fade_t4": 30.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        # Buwen Dual Break Flagship (Zero MA)
        ("ED_Dual_75_80_a4", {"mode": "buwen_dual", "crash_r1": -0.080, "crash_r2": -0.115, "crash_min_age": 4, "ext_t4_thr": 75.0, "t4_gap": 45.0, "own_fade_t4": 30.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("ED_Dual_75_80_cliff", {"mode": "buwen_dual", "crash_r1": -0.080, "crash_r2": -0.115, "cliff_dd": 0.12, "crash_min_age": 4, "ext_t4_thr": 75.0, "t4_gap": 45.0, "own_fade_t4": 30.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("ED_Dual_80_85_10d", {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "crash_min_age": 4, "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 10, "launch_thr": 0.08, "flat_cr": 0.04, "max_hold": 60}),
        ("ED_Dual_PureNoBase", {"mode": "buwen_dual", "crash_r1": -0.075, "crash_r2": -0.11, "crash_min_age": 1, "ext_t4_thr": 75.0, "t4_gap": 45.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "use_base_flat": False, "max_hold": 45}),
    ]

    print("\n=== [IS + VAL_EX924 Showdown: Paired_Diff vs Single_Slot] ===")
    hdr = f"{'Name':21s} | {'PD_IS':>7s} {'PD_VAL':>7s} {'PD_IV':>7s} {'ChgWR':>6s} {'Hold':>9s} {'p90':>11s} | {'Slot_IS':>8s} {'Slot_VL':>7s} {'Slot_IV':>8s} {'Ex3':>6s} {'MDD':>6s} {'Cal':>5s} {'N':>3s}"
    print(hdr)
    print("-" * len(hdr))
    for nm, cfg in cands:
        pd_r = eval_l42_paired_diff(px, tech, ctx, siph, ds_s, ent_s, jj_s, h_s, cfg_e0, cfg, include_vault=False)
        riv = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VAL_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        pi, pv, piv = pd_r["is"], pd_r["val_ex924"], pd_r["iv"]
        print(
            f"{nm:21s} | {pi['d_mean_pp']:+6.2f}p {pv['d_mean_pp']:+6.2f}p {piv['d_mean_pp']:+6.2f}p {piv['chg_wr_pct']:5.1f}% {piv['hold_old']:4.1f}->{piv['hold_new']:4.1f} {piv['p90_old_pct']:4.1f}->{piv['p90_new_pct']:4.1f}% | "
            f"{mi['mult']:7.2f}x {mv['mult']:6.2f}x {ma['mult']:7.2f}x {ma['ex3_mult']:5.2f}x {ma['mdd_pct']:5.1f}% {ma['calmar']:5.2f} {ma['n']:3d}"
        )


if __name__ == "__main__":
    main()
