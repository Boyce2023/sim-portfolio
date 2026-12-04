#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2e_w6b_citadel_rebuild.py — Test Citadel sparse equal-weight +1 W6B models
with non-degenerate IS top-IC continuous tiebreakers & balanced rule pass rates (strict DOF <= 15).
Also verify S2_5F_w75_b86_t50_fh60_sw15 proper distance-to-1 perturbation.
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


def test_w6b_smooth() -> list[dict[str, Any]]:
    print("=== [PART 1: W6B CITADEL SMOOTH +1 MODELS ON IS + VAL_EX924 (VAULT SEALED)] ===", flush=True)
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

    # Non-degenerate continuous tiebreakers (zero extra DOF, each IS t-stat >= 7.5!):
    sc20_15 = np.where(is20_all, 1.5, 1.0)
    pool["tie_neg_d60_b15"] = -(pool["dist_ma60"].fillna(0.15) / sc20_15)
    pool["tie_neg_rt_b15"] = -(pool["real_turn_pct"].fillna(10.0) / sc20_15)
    pool["tie_neg_pt_b15"] = -(pool["prev_turn"].fillna(4.0) / sc20_15)
    pool["tie_neg_r20"] = -pool["ret_20d_ex_t0"].fillna(0.10)
    pool["tie_neg_pos120"] = -pool["pos_120d_box"].fillna(0.50)
    pool["tie_inst_rel"] = pool["t2_thm_inst_rel_mkt_bps_bsub"].fillna(0.0)
    pool["tie_bcn_d60"] = np.where(pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0) > 0, pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0), -0.01) - 0.001 * (pool["dist_ma60"].fillna(0.15) / sc20_15)

    print("  Tiebreaker zero-fraction in pool_isval:", {c: round(float((pool[c] == 0.0).mean()), 3) for c in ["t2_bcn_rel_net_mkt_bps_max", "t2_bsub_lhb_net_thm_bps", "t2_thm_inst_rel_mkt_bps_bsub", "dist_ma60", "real_turn_pct", "prev_turn"]})

    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)

    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    gm_t1 = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5)

    def build_rw(d: pd.DataFrame, m: float = 1.0, bscale: float = 1.5) -> dict[str, np.ndarray]:
        i20 = d["is_20cm"].to_numpy(int) == 1
        sc20 = np.where(i20, bscale, 1.0)
        d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
        pt = d["prev_turn"].fillna(4.0).to_numpy(float) / sc20
        rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
        return {
            "W_d60": (d60 <= 0.12 * m).astype(int),
            "W_d60_15": (d60 <= 0.15 * m).astype(int),
            "W_pt": (pt <= 4.0 * m).astype(int),
            "W_pt5": (pt <= 5.0 * m).astype(int),
            "W_rt": (rt <= 12.0 * m).astype(int),
            "W_rt14": (rt <= 14.0 * m).astype(int),
            "W_pos120": (d["pos_120d_box"].fillna(0.5).to_numpy(float) <= 0.65 * m).astype(int),
            "W_r20": (d["ret_20d_ex_t0"].fillna(0.1).to_numpy(float) <= 0.12 * m).astype(int),
            "W_no_ma": (d["ma_bull_align"].fillna(0.0).to_numpy(float) < 0.5).astype(int),
            "W_shrink": (d["shrink_before_zt"].fillna(1.0).to_numpy(float) <= 1.2 * m).astype(int),
            "W_lasa": (d["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0 * m).astype(int),
            "W_seal": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.0 * m).astype(int),
            "W_seal15": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.5 * m).astype(int),
            "W_bcn": (d["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float) >= 0.05 / max(m, 0.5)).astype(int),
            "W_lhb_thm": (d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
            "W_inst_rel": (d["t2_thm_inst_rel_mkt_bps_bsub"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
            "W_mkt_up": (d["mkt_up_ratio"].fillna(0.5).to_numpy(float) >= 0.42 / max(m, 0.5)).astype(int),
            "W_sp1": (d["t2_bsub_sp1"].fillna(0.3).to_numpy(float) >= 0.35 / max(m, 0.5)).astype(int),
        }

    # Wait: test BOTH (a) using strong continuous IS tiebreakers (-d60, -rt, -pt, -pos120) WITH W_bcn/W_lhb_thm
    # AND (b) pure balanced 6-7 rules!
    # Also note: on B15, keep DOF <= 15!
    # Base(3) + HYG(2) + B15(1) + 6 rules + Exit(3) = 15 DOF
    # Base(3) + T1(1) + B15(1) + 7 rules + Exit(3) = 15 DOF
    cands = [
        ("W_H6_ge5_tieRt", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_neg_rt_b15"),
        ("W_H6_ge5_tieD60", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_neg_d60_b15"),
        ("W_H6_ge5_tiePt", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_neg_pt_b15"),
        ("W_H6_ge5_tieBcnD60", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn_d60"),
        ("W_H6_ge5_m_tieRt", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_rt_b15"),
        ("W_H6_ge5_m_tieD60", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_d60_b15"),
        ("W_H6_ge5_m_tiePt", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_pt_b15"),
        ("W_H6_ge4_m_tieD60", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_lhb_thm", "W_mkt_up"], 4.0, "tie_neg_d60_b15"),
        ("W_H6_ge5_pure_tieD60", "HYG", 1.5, ["W_d60_15", "W_pt5", "W_rt14", "W_seal15", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_d60_b15"),
        ("W_H6_ge5_pure_tieRt", "HYG", 1.5, ["W_d60_15", "W_pt5", "W_rt14", "W_seal15", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_rt_b15"),
        ("W_H6_ge5_p120_tieD60", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_pos120", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_d60_b15"),
        ("W_H6_ge5_p120_tieRt", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_pos120", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_rt_b15"),
        ("W_H6_ge5_p120s_tieD60", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_pos120", "W_mkt_up"], 5.0, "tie_neg_d60_b15"),
        ("W_H6_ge5_p120b_tieD60", "HYG", 1.5, ["W_d60", "W_pt", "W_rt", "W_pos120", "W_bcn", "W_lhb_thm"], 5.0, "tie_neg_d60_b15"),
        ("W_T7_ge5_tieD60", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_neg_d60_b15"),
        ("W_T7_ge6_tieD60", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_neg_d60_b15"),
        ("W_T7_ge5_bcn_tieD60", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_neg_d60_b15"),
        ("W_T7_ge6_bcn_tieD60", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 6.0, "tie_neg_d60_b15"),
        ("W_T7_ge5_p120_tieRt", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_pos120", "W_lhb_thm"], 5.0, "tie_neg_rt_b15"),
        ("W_T7_ge6_p120_tieRt", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_pos120", "W_lhb_thm"], 6.0, "tie_neg_rt_b15"),
        ("W_T7_ge5_p120_tieD60", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_pos120", "W_lhb_thm"], 5.0, "tie_neg_d60_b15"),
        ("W_T7_ge6_p120_tieD60", "T1", 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_pos120", "W_lhb_thm"], 6.0, "tie_neg_d60_b15"),
    ]

    rows = []
    for nm, gmode, bs, fks, thr, tc in cands:
        g_dof = 2 if gmode == "HYG" else 1
        tot_dof = 3 + g_dof + 1 + len(fks) + 3
        gm = gm_hyg if gmode == "HYG" else gm_t1
        gm_is = gm[is_m]

        rw = build_rw(pool, 1.0, bs)
        pool["_sc"] = sum(rw[k] for k in fks)
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tc, gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
        sim20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tc, gm & is20_all, "2021-03-01", "2025-06-30", rt_bps=30.0)

        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        m20_is = compute_metrics_slice(sim20, "2021-03-01", "2023-12-31")
        m20_val = compute_metrics_slice(sim20, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        cl_means = []
        for to in (-1.0, 0.0, 1.0):
            if 1.0 <= thr + to <= float(len(fks)):
                sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr + to, tc, gm, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
                cl_means.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max([abs(b - a) for a, b in zip(cl_means[:-1], cl_means[1:])] or [0.0]), 2)
        mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)

        dr_b5, dr_g = [], []
        for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
            rb = build_rw(pool_is, mb, bs)
            pool_is["_sc_b"] = sum(rb[k] for k in fks)
            rg0 = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr, tc, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
            dr_b5.append(rg0["daily_ret"])
            if mb in (0.925, 1.00, 1.075):
                for to in (-1.0, 0.0, 1.0):
                    if 1.0 <= thr + to <= float(len(fks)):
                        rgt = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr + to, tc, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                        dr_g.append(rgt["daily_ret"])
        pbo_b5 = compute_cscv_pbo(np.column_stack(dr_b5), S=8)
        pbo_g = compute_cscv_pbo(np.column_stack(dr_g), S=8)

        p_pos_t, p_pos_b = 0, 0
        for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
            rp = build_rw(pool, mb, bs)
            pool["_sc_p"] = sum(rp[k] for k in fks)
            for to in (-1.0, 0.0, 1.0):
                t_c = min(float(len(fks)), max(1.0, thr + to))
                sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", t_c, tc, gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
                pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                if pis > 1.0 and pvx > 1.0:
                    p_pos_t += 1
                    if to == 0.0:
                        p_pos_b += 1

        rec = {
            "name": nm, "dof": tot_dof, "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs,
            "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
            "m20_is": m20_is["mult"], "m20_val": m20_val["mult"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "slot_clf": slot_clf, "pool_clf": mono_val["bin_cliff_at_prod_pp"],
            "pbo_b5": pbo_b5, "pbo_g": pbo_g,
            "pert15": round(p_pos_t / 15.0, 4), "pert5": round(p_pos_b / 5.0, 4),
        }
        rows.append(rec)
        print(
            f"  {nm:23s} | DOF={tot_dof:2d} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | 20cm={m20_is['mult']:.2f}/{m20_val['mult']:.2f}x | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} "
            f"PBO={pbo_b5:.2f}/{pbo_g:.2f} Pert15={rec['pert15']*100:.0f}%(b5={rec['pert5']*100:.0f}%)",
            flush=True,
        )
    return rows


def verify_s2_smooth_pert() -> dict[str, Any]:
    print("\n=== [PART 2: S2 PROPER BOUNDED-GAP PERTURBATION CHECK] ===", flush=True)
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
    c300_is = hub["c300_c"][int(np.searchsorted(hub["dates"], "2021-01-04", side="left")) : int(np.searchsorted(hub["dates"], "2023-12-31", side="right"))]
    c300_is_mult = float(c300_is[-1] / c300_is[0])

    # Proper symmetric perturbation of tail gap `(1 - cut)` for [0,1]-bounded features (`rk_wave`, `brk180`):
    # When m=1.15 (+15% looser tail gap): rk_wave >= 1 - 0.25*1.15 = 0.7125; brk180 >= 1 - 0.14*1.15 = 0.839!
    # When m=0.85 (-15% tighter tail gap): rk_wave >= 1 - 0.25*0.85 = 0.7875; brk180 >= 1 - 0.14*0.85 = 0.881!
    def mk_sym(d: pd.DataFrame, m: float = 1.0) -> dict[str, pd.Series]:
        return {
            "R_wave": (d["rk_wave"].fillna(0.0) >= (1.0 - (1.0 - 0.75) * m)).astype(int),
            "R_brk": (d["brk180"].fillna(0.0) >= (1.0 - (1.0 - 0.86) * m)).astype(int),
            "R_turn": (d["turn_20d_mean"].fillna(99.0) <= 5.0 * m).astype(int),
            "R_fh": (d["d11_fh_sweet_qoq"].fillna(0.0) >= 0.60 / m).astype(int),
            "R_sw2": (d["sw2_rk_el_clean"].fillna(9999.0) <= max(1, int(round(15 * m)))).astype(int),
        }

    fks = ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"]
    rb0 = mk_sym(df_iv, 1.0)
    df_iv["_sc"] = sum(rb0[k] for k in fks)
    base_sim = run_s2_fast_sim(df_iv, hub, "_sc", 5.0, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
    base_iv = slice_metrics_and_sel_alpha(base_sim, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]

    dr_b5, dr_g = [], []
    p_pos, p_strict = 0, 0
    for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
        rp = mk_sym(df_iv, mb)
        df_iv["_sc_p"] = sum(rp[k] for k in fks)
        rp_is = mk_sym(df_is, mb)
        df_is["_sc_p"] = sum(rp_is[k] for k in fks)
        for to in (-1.0, 0.0, 1.0):
            t_c = min(5.0, max(1.0, 5.0 + to))
            sp = run_s2_fast_sim(df_iv, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
            pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
            pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
            piv = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
            ok_p = (pis > 1.0 and pvx > 1.0)
            ok_s = (ok_p and pis > c300_is_mult and piv >= 0.5 * base_iv)
            p_pos += int(ok_p)
            p_strict += int(ok_s)
            if to == 0.0:
                rg0 = run_s2_fast_sim(df_is, hub, "_sc_p", 5.0, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
                dr_b5.append(rg0["daily_ret"])
            if mb in (0.925, 1.00, 1.075) and to in (-1.0, 0.0):
                rg = run_s2_fast_sim(df_is, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
                dr_g.append(rg["daily_ret"])
            print(f"    m={mb:.3f} thr={t_c:.0f} (off={to:+.0f}): IS={pis:5.2f}x VALex={pvx:5.2f}x IVex={piv:5.2f}x | pos={ok_p} strict={ok_s}", flush=True)
    pbo5 = compute_cscv_pbo(np.column_stack(dr_b5), S=8)
    pbog = compute_cscv_pbo(np.column_stack(dr_g), S=8)
    print(f"  S2 SymPert: pos={p_pos}/15 ({p_pos/15*100:.1f}%), strict={p_strict}/15 ({p_strict/15*100:.1f}%) | PBO(b5/g6)={pbo5:.4f}/{pbog:.4f}", flush=True)
    del hub, df_iv, df_is; gc.collect()
    return {"s2_pos": p_pos / 15.0, "s2_strict": p_strict / 15.0, "pbo5": pbo5, "pbog": pbog}


def main() -> None:
    t0 = time.time()
    w = test_w6b_smooth()
    s = verify_s2_smooth_pert()
    (CACHE_DIR / "step2e_results.json").write_text(json.dumps({"w6b": w, "s2": s, "rss_mb": rss_mb(), "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"\n[Step 2E DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
