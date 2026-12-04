#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1c_deep_probe_iv.py — Conditional post-exit alpha anatomy + refined Buwen & Trend exits on IS+VAL."""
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
    build_l41_queue, eval_l42_paired_diff, eval_single_signal_l42, prepare_ext_siphon, prepare_px_tech, run_l42_sim,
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

    # 1. Conditional post-E0 continuation on Daily_Top1 (381 signals)
    cfg_e0 = {"mode": "e0", **EX_C6}
    r0, h0, rsn0 = eval_single_signal_l42(px, tech, ctx, siph, df_t1["ent"].to_numpy(np.int32), df_t1["jj"].to_numpy(np.int32), df_t1["hd"].to_numpy(np.int16), cfg_e0)
    ac, ao, ht = px["ac_ff"], px["ao"], px["ht"]
    T = int(px["T"])
    rows_cond = []
    for i, row in df_t1.iterrows():
        if not np.isfinite(r0[i]):
            continue
        et, m, hd_i = int(row.ent), int(row.jj), int(h0[i])
        ex_t = min(T - 1, et + hd_i)
        if ex_t + 5 >= T:
            continue
        ex_px = float(ao[ex_t, m]) if (ht[ex_t, m] and ao[ex_t, m] > 0) else float(ac[ex_t, m])
        p_d5 = float(ao[min(T - 1, ex_t + 5), m]) / ex_px - 1.0
        p_d10 = float(ao[min(T - 1, ex_t + 10), m]) / ex_px - 1.0
        sig_day = ex_t - 1
        above_ma10 = float(ac[sig_day, m]) >= float(tech["ma10"][sig_day, m])
        above_ma5 = float(ac[sig_day, m]) >= float(tech["ma5"][sig_day, m])
        own_t4 = float(ctx["sw2_t4"][sig_day, max(0, int(ctx["stock_sw2"][sig_day, m]))])
        rows_cond.append({
            "ret_e0": float(r0[i]) * 100.0, "post5": p_d5 * 100.0, "post10": p_d10 * 100.0,
            "above_ma10": above_ma10, "above_ma5": above_ma5, "own_t4": own_t4,
        })
    cdf = pd.DataFrame(rows_cond)
    print("=== [1. Conditional Post-E0 Return on Daily_Top1 (IS+VAL)] ===")
    for lbl, msk in [
        ("ALL", np.ones(len(cdf), bool)),
        ("ret_e0 < 0%", cdf["ret_e0"] < 0),
        ("0% <= ret_e0 < 10%", (cdf["ret_e0"] >= 0) & (cdf["ret_e0"] < 10)),
        ("10% <= ret_e0 < 20%", (cdf["ret_e0"] >= 10) & (cdf["ret_e0"] < 20)),
        ("ret_e0 >= 20%", cdf["ret_e0"] >= 20),
        ("ret >= 10% & >MA5", (cdf["ret_e0"] >= 10) & cdf["above_ma5"]),
        ("ret >= 10% & >MA10", (cdf["ret_e0"] >= 10) & cdf["above_ma10"]),
        ("ret >= 15% & >MA5", (cdf["ret_e0"] >= 15) & cdf["above_ma5"]),
        ("ret >= 15% & own_t4>=25", (cdf["ret_e0"] >= 15) & (cdf["own_t4"] >= 25)),
    ]:
        s = cdf[msk]
        if len(s):
            print(f"  {lbl:25s} (n={len(s):3d}): E0_mean={s['ret_e0'].mean():+6.2f}% | post5={s['post5'].mean():+5.2f}% (wr={(s['post5']>0).mean()*100:4.1f}%) | post10={s['post10'].mean():+5.2f}% (wr={(s['post10']>0).mean()*100:4.1f}%)")

    # 2. Test refined rules using higher launch/continuation criteria (cr >= +12/+15% AND no-squat!)
    # We'll test directly via quick custom simulator extension or check existing configs + new ideas!
    print("\n=== [2. Testing Higher Launch Gate (cr >= +12% / +15%) & Pure MA/Crash/Mainline Variants on IS+VAL] ===")
    anchors_iv = ["2021-01-04", "2021-07-01", "2022-01-04", "2022-07-01", "2023-01-03", "2023-07-03", "2024-01-02", "2024-07-01"]
    t1_ds = df_t1["ds"].to_numpy(); t1_ent = df_t1["ent"].to_numpy(np.int32)
    t1_jj = df_t1["jj"].to_numpy(np.int32); t1_hd = df_t1["hd"].to_numpy(np.int16)

    tests = [
        ("E0_Baseline", cfg_e0),
        ("E1_MA10_1d_cr12", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 1, "obs_days": 0, "launch_thr": 0.12, "launch_by_pk": False, "flat_cr": 0.12, "max_hold": 45}),
        ("E1_MA10_2d_cr12", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 2, "obs_days": 0, "launch_thr": 0.12, "launch_by_pk": False, "flat_cr": 0.12, "max_hold": 45}),
        ("E1_MA10_1d_cr15", {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 1, "obs_days": 0, "launch_thr": 0.15, "launch_by_pk": False, "flat_cr": 0.15, "max_hold": 45}),
        ("E3_Tier_cr12_MA5", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.12, "launch_by_pk": False, "flat_cr": 0.12, "tier2_pk": 0.25, "tier2_dd": 0.04, "confirm_days": 1, "max_hold": 45}),
        ("E3_Tier_cr15_MA5", {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.15, "launch_by_pk": False, "flat_cr": 0.15, "tier2_pk": 0.25, "tier2_dd": 0.04, "confirm_days": 1, "max_hold": 45}),
        ("E4_Sec_cr12_MA5", {"mode": "e4_sector", "obs_days": 0, "launch_thr": 0.12, "launch_by_pk": False, "flat_cr": 0.12, "confirm_days": 1, "max_hold": 45}),
        ("EC_Crash85_cr12", {"mode": "buwen_crash", "crash_r1": -0.085, "crash_r2": -0.12, "cliff_dd": 0.10, "crash_min_age": 4, "obs_days": 0, "launch_thr": 0.12, "launch_by_pk": False, "flat_cr": 0.12, "max_hold": 45}),
        ("EM_SW80_cr12", {"mode": "buwen_mainline", "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 6, "own_protect_r1": 0.02, "obs_days": 0, "launch_thr": 0.12, "launch_by_pk": False, "flat_cr": 0.12, "max_hold": 45}),
        ("ED_Dual_cr12", {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "cliff_dd": 0.10, "crash_min_age": 4, "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 6, "own_protect_r1": 0.02, "obs_days": 0, "launch_thr": 0.12, "launch_by_pk": False, "flat_cr": 0.12, "max_hold": 45}),
    ]
    for nm, cfg in tests:
        pdt = eval_l42_paired_diff(px, tech, ctx, siph, t1_ds, t1_ent, t1_jj, t1_hd, cfg_e0, cfg)
        riv = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VAL_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        ancs = [slice_d15_metrics(run_l42_sim(px, qd, tech, ctx, siph, sd, VAL_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"]), sd, VAL_HI, True)["mult"] for sd in anchors_iv]
        pi, pv, piv = pdt["is"], pdt["val_ex924"], pdt["iv"]
        print(f"  {nm:18s} | T1=({pi['d_mean_pp']:+5.2f}/{pv['d_mean_pp']:+5.2f}/IV={piv['d_mean_pp']:+5.2f}p wr={piv['chg_wr_pct']:4.1f}% chg={piv['n_chg']:3d}) | Slot_IV={ma['mult']:6.2f}x (ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,n={ma['n']:2d}) | 8anc_med={np.median(ancs):5.2f}x (min={min(ancs):.2f})")


if __name__ == "__main__":
    main()
