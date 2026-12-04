#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1d_exhaustive_iv_check.py — Test smart Buwen DualBreak, tail-ride, early weak cut, and E5 switch on IS+VAL."""
from __future__ import annotations

import sys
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

    gap = fwd["gap_pct"].to_numpy(float)
    sig_m = (sc >= B1_SPEC["thr"]) & (gap >= B1_SPEC["min_gap"]) & (gap <= B1_SPEC["max_gap"])
    df_sig = pd.DataFrame({
        "ds": feat["ds"][sig_m], "tier": tier[sig_m], "sc": sc[sig_m], "tie": feat["tie_ortho"][sig_m],
        "ent": df["sig_ti"].to_numpy(np.int32)[sig_m] + 1, "jj": df["j"].to_numpy(np.int32)[sig_m], "hd": hd[sig_m],
    })
    df_t1 = df_sig.sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first().reset_index()

    ds_a, ent_a, jj_a, hd_a = df_sig["ds"].to_numpy(), df_sig["ent"].to_numpy(np.int32), df_sig["jj"].to_numpy(np.int32), df_sig["hd"].to_numpy(np.int16)
    ds_1, ent_1, jj_1, hd_1 = df_t1["ds"].to_numpy(), df_t1["ent"].to_numpy(np.int32), df_t1["jj"].to_numpy(np.int32), df_t1["hd"].to_numpy(np.int16)
    anchors_iv = ["2021-01-04", "2021-07-01", "2022-01-04", "2022-07-01", "2023-01-03", "2023-07-03", "2024-01-02", "2024-07-01"]

    cfg_e0 = {"mode": "e0", **EX_C6}
    tests: list[tuple[str, dict[str, Any]]] = [
        ("E0_Baseline", cfg_e0),
        # Test E0 + Stagnant Switch (E5 on E0!)
        ("E0_Plus_Switch105", {"mode": "e0", **EX_C6}),  # note: e0 bypasses switch; we test switch on non-e0
        ("E1_MA10_2d_pk8", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 2, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60}),
        ("E1_MA10_2d_sw105", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 2, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "stagnant_switch_sc": 105.0, "max_hold": 60}),
        # Higher launch threshold >= +20% (only cancel clock for mega winners!) + MA5 harvest
        ("E3_Tier_cr20_MA5", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.20, "launch_by_pk": False, "flat_cr": 0.20, "tier2_pk": 0.20, "tier2_dd": 0.05, "confirm_days": 1, "max_hold": 45}),
        ("E3_Tier_cr25_MA5", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.25, "launch_by_pk": False, "flat_cr": 0.25, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 1, "max_hold": 45}),
        # Earlier weak release (obs_days = 7 or 8) + Tiered MA
        ("E3_obs8_cr15_MA5", {"mode": "e3_tiered", "obs_days": 8, "launch_thr": 0.15, "launch_by_pk": False, "flat_cr": 0.15, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 1, "max_hold": 45}),
        # Buwen DualBreak with strict external siphon (ext_t4>=85, own<=20, r1<0, age>=6) + Crash (-8.5%/-12%) + high launch cr>=15%
        ("ED_Strict_cr15", {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "cliff_dd": 0.10, "crash_min_age": 4, "ext_t4_thr": 85.0, "t4_gap": 55.0, "own_fade_t4": 20.0, "ml_min_age": 6, "own_protect_r1": 0.0, "obs_days": 0, "launch_thr": 0.15, "launch_by_pk": False, "flat_cr": 0.15, "max_hold": 45}),
        ("ED_Strict_cr20", {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "cliff_dd": 0.10, "crash_min_age": 4, "ext_t4_thr": 85.0, "t4_gap": 55.0, "own_fade_t4": 20.0, "ml_min_age": 6, "own_protect_r1": 0.0, "obs_days": 0, "launch_thr": 0.20, "launch_by_pk": False, "flat_cr": 0.20, "max_hold": 45}),
        ("ED_Strict_sw105", {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "cliff_dd": 0.10, "crash_min_age": 4, "ext_t4_thr": 85.0, "t4_gap": 55.0, "own_fade_t4": 20.0, "ml_min_age": 6, "own_protect_r1": 0.0, "obs_days": 0, "launch_thr": 0.15, "launch_by_pk": False, "flat_cr": 0.15, "stagnant_switch_sc": 105.0, "max_hold": 45}),
        # E5 on E3_Tier_2d_MA5
        ("E3_Tier_2d_sw105", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 2, "stagnant_switch_sc": 105.0, "max_hold": 60}),
    ]

    for nm, cfg in tests:
        if nm == "E0_Plus_Switch105":
            continue
        pda = eval_l42_paired_diff(px, tech, ctx, siph, ds_a, ent_a, jj_a, hd_a, cfg_e0, cfg)
        pdt = eval_l42_paired_diff(px, tech, ctx, siph, ds_1, ent_1, jj_1, hd_1, cfg_e0, cfg)
        riv = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VAL_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        ancs = [slice_d15_metrics(run_l42_sim(px, qd, tech, ctx, siph, sd, VAL_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"]), sd, VAL_HI, True)["mult"] for sd in anchors_iv]
        print(
            f"{nm:19s} | ALL_PD=({pda['is']['d_mean_pp']:+5.2f}/{pda['val_ex924']['d_mean_pp']:+5.2f}/IV={pda['iv']['d_mean_pp']:+5.2f}p) | "
            f"T1_PD=({pdt['is']['d_mean_pp']:+5.2f}/{pdt['val_ex924']['d_mean_pp']:+5.2f}/IV={pdt['iv']['d_mean_pp']:+5.2f}p wr={pdt['iv']['chg_wr_pct']:4.1f}%) | "
            f"Slot={ma['mult']:5.2f}x (ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,n={ma['n']:2d}) | 8anc={np.median(ancs):5.2f}x"
        )


if __name__ == "__main__":
    main()
