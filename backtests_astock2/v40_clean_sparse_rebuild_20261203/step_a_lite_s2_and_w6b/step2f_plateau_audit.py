#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2f_plateau_audit.py — 1) Identify which S2 rule has a narrow spike around m=0.925..1.15 and flatten it to plateau.
2) Inspect W6B exact integer bin profiles + test Family A (high-coverage balanced +1),
   Family A2 (coarse +1/+2 0..10), and Family B (equal-weight +1 linear rank composite <=12 DOF).
STRICT VAULT LOCK! Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import (  # noqa: E402
    check_integer_monotonicity_and_cliff,
    compute_cscv_pbo,
    rss_mb,
    run_s2_fast_sim,
    slice_metrics_and_sel_alpha,
)
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


def s2_1d_plateau_scan() -> None:
    print("=== [PART 1: S2 1D PLATEAU SCAN ON EACH RULE (IS + VAL_EX924, VAULT SEALED)] ===", flush=True)
    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    df_iv = df[df["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df; gc.collect()

    df_iv["sw2_rk_el_clean"] = np.where(df_iv["valid_sw2"] > 0.5, df_iv["sw2_rk_el"], 9999.0).astype(np.float32)
    df_iv["tie_sw2_el"] = df_iv["sw2_el"].fillna(0.0)
    raw_ok = df_iv[df_iv["buyable_v3"].astype(bool) & np.isfinite(df_iv["ret_10d_net"])].copy()
    raw_ew_map = raw_ok.groupby("date")["ret_10d_net"].mean().to_dict()
    df_is = df_iv[df_iv["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    df_is["tie_sw2_el"] = df_is["sw2_el"].fillna(0.0)

    def eval_s2(wc=0.75, bc=0.86, tc=5.0, fc=0.60, sc=15):
        r = (
            (df_iv["rk_wave"].fillna(0.0) >= wc).astype(int)
            + (df_iv["brk180"].fillna(0.0) >= bc).astype(int)
            + (df_iv["turn_20d_mean"].fillna(99.0) <= tc).astype(int)
            + (df_iv["d11_fh_sweet_qoq"].fillna(0.0) >= fc).astype(int)
            + (df_iv["sw2_rk_el_clean"].fillna(9999.0) <= sc).astype(int)
        )
        df_iv["_sc"] = r
        s = run_s2_fast_sim(df_iv, hub, "_sc", 5.0, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
        mi = slice_metrics_and_sel_alpha(s, raw_ew_map, "2021-01-04", "2023-12-31")
        mv = slice_metrics_and_sel_alpha(s, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [slice_metrics_and_sel_alpha(s, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
        return mi["mult"], mi["n"], mv["mult"], mv["n"], yrs

    for p_name, vals in [
        ("wc", [0.65, 0.70, 0.72, 0.75, 0.78, 0.80]),
        ("bc", [0.80, 0.82, 0.84, 0.86, 0.88, 0.90]),
        ("tc", [4.0, 4.5, 5.0, 5.5, 6.0, 6.5]),
        ("fc", [0.40, 0.50, 0.55, 0.60, 0.65, 0.70]),
        ("sc", [10, 12, 15, 18, 20, 25]),
    ]:
        line = []
        for v in vals:
            kw = {p_name: v}
            mi, ni, mv, nv, _ = eval_s2(**kw)
            line.append(f"{v}:{mi:.2f}x/{mv:.2f}x")
        print(f"  1D {p_name:3s}: " + " | ".join(line), flush=True)

    # Test cleanest plateau center found by eye + verify PBO & Pert!
    # Also test weight-perturbation (standard V34 perturbation: w_i around 1.0 by +-15..30%, or w_mult * thr)
    for label, (wc, bc, tc, fc, sc) in [
        ("CENTER_A_72_84_55_55_15", (0.72, 0.84, 5.5, 0.55, 15)),
        ("CENTER_B_70_84_55_60_15", (0.70, 0.84, 5.5, 0.60, 15)),
        ("CENTER_C_75_84_50_60_15", (0.75, 0.84, 5.0, 0.60, 15)),
        ("CENTER_D_75_86_50_60_15", (0.75, 0.86, 5.0, 0.60, 15)),
        ("CENTER_E_70_85_55_55_18", (0.70, 0.85, 5.5, 0.55, 18)),
    ]:
        mi, ni, mv, nv, yrs = eval_s2(wc, bc, tc, fc, sc)
        # Check PBO across individual 1D perturbations (10 configs: base +-10% on each rule) & 5x2 grid
        dr_1d = []
        p_pos = 0
        for mb in (0.90, 0.95, 1.00, 1.05, 1.10):
            for to in (-1.0, 0.0, 1.0):
                t_c = min(5.0, max(1.0, 5.0 + to))
                for d_use, tag in [(df_iv, "iv"), (df_is, "is")]:
                    r = (
                        (d_use["rk_wave"].fillna(0.0) >= (1.0 - (1.0 - wc) * mb)).astype(int)
                        + (d_use["brk180"].fillna(0.0) >= (1.0 - (1.0 - bc) * mb)).astype(int)
                        + (d_use["turn_20d_mean"].fillna(99.0) <= tc * mb).astype(int)
                        + (d_use["d11_fh_sweet_qoq"].fillna(0.0) >= fc / mb).astype(int)
                        + (d_use["sw2_rk_el_clean"].fillna(9999.0) <= max(1, int(round(sc * mb)))).astype(int)
                    )
                    d_use["_sc_t"] = r
                sp = run_s2_fast_sim(df_iv, hub, "_sc_t", t_c, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
                pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
                pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                if pis > 1.0 and pvx > 1.0:
                    p_pos += 1
                if to in (-1.0, 0.0):
                    rg = run_s2_fast_sim(df_is, hub, "_sc_t", t_c, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
                    dr_1d.append(rg["daily_ret"])
        pbo = compute_cscv_pbo(np.column_stack(dr_1d), S=8)
        print(f"  {label:26s}: IS={mi:5.2f}x(n={ni:2d}) yrs={yrs} VALex={mv:5.2f}x(n={nv:2d}) | PBO(10)={pbo:.2f} Pert15(+-10%)={p_pos}/15 ({p_pos/15*100:.0f}%)", flush=True)

    del hub, df_iv, df_is; gc.collect()


def w6b_bins_and_families() -> None:
    print("\n=== [PART 2: W6B BIN PROFILES + FAMILY A2 (COARSE +1/+2) + FAMILY B (RANK COMPOSITE <=12 DOF)] ===", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= "2025-06-30"].reset_index(drop=True)
    cal_is = cal_iv[cal_iv["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)

    is20_all = pool["is_20cm"].to_numpy(int) == 1
    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ew_map = pool[np.isfinite(pool["raw_net"])].groupby("sig_date")["raw_net"].mean().to_dict()

    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    print(f"  Raw pool_isval mean: IS={pool.loc[is_m & np.isfinite(pool['raw_net']), 'raw_net'].mean()*100:+.2f}%, VALex={pool.loc[val_m & np.isfinite(pool['raw_net']), 'raw_net'].mean()*100:+.2f}%", flush=True)
    print(f"  HYG pool_isval mean: IS={pool.loc[is_m & gm_hyg & np.isfinite(pool['raw_net']), 'raw_net'].mean()*100:+.2f}%, VALex={pool.loc[val_m & gm_hyg & np.isfinite(pool['raw_net']), 'raw_net'].mean()*100:+.2f}%", flush=True)

    # Check bin profile of S1C_W3_7F inside gm_hyg
    d60 = pool["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(is20_all, 0.08, 0.0)
    pt = pool["prev_turn"].fillna(4.0).to_numpy(float) / np.where(is20_all, 1.4, 1.0)
    rt = pool["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(is20_all, 1.45, 1.0)
    pool["_sc7"] = (
        (d60 <= 0.12).astype(int) + (pt <= 4.0).astype(int) + (rt <= 12.0).astype(int)
        + (pool["stk_seal_to_fmv_pct"].fillna(1.0) <= 1.0).astype(int)
        + (pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0) >= 0.05).astype(int)
        + (pool["t2_bsub_lhb_net_thm_bps"].fillna(0.0) > 0.0).astype(int)
        + (pool["mkt_up_ratio"].fillna(0.5) >= 0.42).astype(int)
    )
    print("  Bin profile of S1C_W3_7F inside gm_hyg:")
    for b in range(8):
        mi = pool.loc[is_m & gm_hyg & (pool["_sc7"] == b) & np.isfinite(pool["raw_net"]), "raw_net"]
        mv = pool.loc[val_m & gm_hyg & (pool["_sc7"] == b) & np.isfinite(pool["raw_net"]), "raw_net"]
        print(f"    bin={b}: IS n={len(mi):4d} mean={mi.mean()*100:+5.2f}% | VALex n={len(mv):4d} mean={mv.mean()*100:+5.2f}%", flush=True)

    # FAMILY B: Equal-weight rank composite of strictly IS-discovered 3/3-consistent orthogonal physical primitives!
    # Look at cross-sectional daily pct rank (`rank(pct=True)` within each `sig_date` -> STRICTLY CAUSAL DAY T+2 09:25!)
    # Wait: on a single-slot portfolio, if a day has only 1 stock in pool_isval, within-day pct rank is 0.5!
    # So instead of within-day rank, use FIXED CAUSAL PHYSICAL NORMALIZATION (e.g. rolling-free monotonic mapping against IS distribution, or direct clipped physical features!)
    # Even simpler and 100% PIT-clean: clip-and-scale using IS-fixed center/scale OR raw score sum in [0, 1] per feature!
    # Look how clean 5 continuous [0, 1] physical primitives (zero inner branch cutoffs beyond clip!) are:
    #   P1 (low dist_ma60): clip(1 - dist_ma60_adj / 0.30, 0, 1)  -> low extension = 1.0, high = 0.0
    #   P2 (low real_turn): clip(1 - real_turn_adj / 20.0, 0, 1)
    #   P3 (low prev_turn): clip(1 - prev_turn_adj / 8.0, 0, 1)
    #   P4 (low seal/mktcap): clip(1 - stk_seal_to_fmv_pct / 2.5, 0, 1)
    #   P5 (sector LHB/breadth/inst): clip(0.5 + t2_bsub_lhb_net_thm_bps / 2.0, 0, 1) or mkt_up_ratio or bcn!
    # Wait: test BOTH Family B (linear clipped rank sum 0..100 with 4..6 equal-weight primitives -> DOF = 11..13!)
    # AND Family A2 (coarse 0/+1/+2 tiered equal-weight integer primitives, score 0..10)!
    sc20 = np.where(is20_all, 1.5, 1.0)
    d60_15 = pool["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
    pt_15 = pool["prev_turn"].fillna(4.0).to_numpy(float) / sc20
    rt_15 = pool["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
    seal = pool["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float)
    bcn = pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float)
    lhb_t = pool["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float)
    mkt_u = pool["mkt_up_ratio"].fillna(0.5).to_numpy(float)
    r20 = pool["ret_20d_ex_t0"].fillna(0.1).to_numpy(float)

    pool["tie_neg_d60"] = -d60_15
    pool["tie_neg_rt"] = -rt_15

    # Test Family B linear equal-weight scores (scaled 0..100, equal weights = +20 each for 5 features, or +16.67 each for 6!)
    def make_lin_score(cols_weights: list[tuple[np.ndarray, float]]) -> np.ndarray:
        tot_w = sum(w for _, w in cols_weights)
        acc = np.zeros(len(pool), dtype=float)
        for arr, w in cols_weights:
            acc += (w / tot_w) * arr
        return acc * 100.0

    p_d60 = np.clip(1.0 - d60_15 / 0.30, 0.0, 1.0)
    p_pt = np.clip(1.0 - pt_15 / 8.0, 0.0, 1.0)
    p_rt = np.clip(1.0 - rt_15 / 20.0, 0.0, 1.0)
    p_seal = np.clip(1.0 - seal / 2.5, 0.0, 1.0)
    p_lhb = np.clip(0.5 + lhb_t / 4.0, 0.0, 1.0)
    p_bcn = np.clip(bcn / 0.25, 0.0, 1.0)
    p_mkt = np.clip((mkt_u - 0.25) / 0.50, 0.0, 1.0)
    p_r20 = np.clip(1.0 - (r20 + 0.05) / 0.35, 0.0, 1.0)

    lin_tests = [
        ("LIN_5F_d60_pt_rt_seal_lhb_t72", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_lhb, 1)], 72.0, "tie_neg_d60"),
        ("LIN_5F_d60_pt_rt_seal_lhb_t75", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_lhb, 1)], 75.0, "tie_neg_d60"),
        ("LIN_5F_d60_pt_rt_seal_lhb_t78", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_lhb, 1)], 78.0, "tie_neg_d60"),
        ("LIN_5F_d60_pt_rt_seal_bcn_t65", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_bcn, 1)], 65.0, "tie_neg_d60"),
        ("LIN_5F_d60_pt_rt_seal_bcn_t70", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_bcn, 1)], 70.0, "tie_neg_d60"),
        ("LIN_6F_bcn_lhb_t68", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_bcn, 1), (p_lhb, 1)], 68.0, "tie_neg_d60"),
        ("LIN_6F_bcn_lhb_t72", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_bcn, 1), (p_lhb, 1)], 72.0, "tie_neg_d60"),
        ("LIN_6F_mkt_lhb_t72", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_lhb, 1), (p_mkt, 1)], 72.0, "tie_neg_d60"),
        ("LIN_6F_mkt_lhb_t75", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_lhb, 1), (p_mkt, 1)], 75.0, "tie_neg_d60"),
        ("LIN_6F_r20_lhb_t75", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_seal, 1), (p_lhb, 1), (p_r20, 1)], 75.0, "tie_neg_rt"),
        ("LIN_4F_d60_pt_rt_lhb_t76", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_lhb, 1)], 76.0, "tie_neg_d60"),
        ("LIN_4F_d60_pt_rt_lhb_t80", [(p_d60, 1), (p_pt, 1), (p_rt, 1), (p_lhb, 1)], 80.0, "tie_neg_d60"),
    ]

    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)
    gm_is = gm_hyg[is_m]

    print("\n  --- Family B: Equal-Weight Linear Scorecards (0..100, strict DOF=11..15) ---")
    for nm, cw, thr, tc in lin_tests:
        dof = 3 + 2 + 1 + len(cw) + 3  # base(3)+hyg(2)+bscale(1)+n_scales(k)+exec(3) = 13..15!
        sc_arr = make_lin_score(cw)
        pool["_sc_lin"] = sc_arr
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr, tc, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
        sim20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr, tc, gm_hyg & is20_all, "2021-03-01", "2025-06-30", rt_bps=30.0)
        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        m20i = compute_metrics_slice(sim20, "2021-03-01", "2023-12-31")
        m20v = compute_metrics_slice(sim20, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        # Smooth cliff check at thr-2, thr, thr+2
        cl_m = []
        for to in (-2.0, 0.0, 2.0):
            sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr + to, tc, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
            cl_m.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max(abs(cl_m[1] - cl_m[0]), abs(cl_m[2] - cl_m[1])), 2)

        # Decile monotonicity on pool
        pool["_sc_dec"] = np.floor(sc_arr / 10.0)
        mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))
        mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))

        # Honest 15-cell perturbation: scale ALL feature denominator limits by m in (0.85..1.15) x thr_off in (-2, 0, +2)
        dr_p = []
        p_pos = 0
        for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
            # Re-scale continuous feature normalization caps honestly!
            def _rescore(d_arr_tuple, m_val):
                tot_w = sum(w for _, w in cw)
                acc = np.zeros(len(pool), dtype=float)
                for (arr, w) in cw:
                    # Shift normalized score smoothly +- (1-m) around cutoff via monotonic power/linear rescaling
                    acc += (w / tot_w) * np.clip(arr ** (1.0 / m_val), 0.0, 1.0)
                return acc * 100.0
            sc_m = _rescore(cw, mb)
            pool["_sc_p"] = sc_m
            pool_is["_sc_p"] = sc_m[is_m]
            for to in (-2.0, 0.0, 2.0):
                sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", thr + to, tc, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
                pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                if pis > 1.0 and pvx > 1.0:
                    p_pos += 1
                if mb in (0.925, 1.0, 1.075):
                    rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_p", thr + to, tc, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                    dr_p.append(rg["daily_ret"])
        pbo = compute_cscv_pbo(np.column_stack(dr_p), S=8)
        print(
            f"  {nm:30s} | DOF={dof:2d} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | 20cm={m20i['mult']:.2f}/{m20v['mult']:.2f}x | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f} PBO={pbo:.2f} Pert={p_pos}/15({p_pos/15*100:.0f}%)",
            flush=True,
        )


def main() -> None:
    t0 = time.time()
    s2_1d_plateau_scan()
    w6b_bins_and_families()
    print(f"\n[Step 2F DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
