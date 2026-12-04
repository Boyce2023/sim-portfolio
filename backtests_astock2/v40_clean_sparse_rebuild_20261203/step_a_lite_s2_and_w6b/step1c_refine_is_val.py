#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1c_refine_is_val.py — Refine pure equal-weight +1 rulesets & intra-tier tie-breakers
strictly on IS (2021-2023) & VAL_EX924 (2024-2025H1). VAULT REMAINS SEALED!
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


def refine_s2() -> None:
    print("\n================ [REFINE S2 ON IS + VAL_EX924 (VAULT SEALED)] ================", flush=True)
    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    df_iv = df[df["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df; gc.collect()

    raw_ok = df_iv[df_iv["buyable_v3"].astype(bool) & np.isfinite(df_iv["ret_10d_net"])].copy()
    raw_ew_map = raw_ok.groupby("date")["ret_10d_net"].mean().to_dict()

    def build_r(d: pd.DataFrame, m: float = 1.0) -> dict[str, pd.Series]:
        return {
            "S_turn20": (d["turn_20d_mean"].fillna(99.0) <= 4.0 * m).astype(int),
            "S_turn20_3": (d["turn_20d_mean"].fillna(99.0) <= 3.0 * m).astype(int),
            "S_cap": (d["rfmv_mkt_pct"].fillna(0.0) >= min(0.85, 0.55 * m)).astype(int),
            "S_sw2_top12": ((d["valid_sw2"] > 0.5) & (d["sw2_rk_el"] <= int(round(12 * m)))).astype(int),
            "S_sw2_top8": ((d["valid_sw2"] > 0.5) & (d["sw2_rk_el"] <= int(round(8 * m)))).astype(int),
            "S_sw2_vol": ((d["valid_sw2"] > 0.5) & (d["sw2_sh_ratio"].fillna(1.0) >= 1.10)).astype(int),
            "S_zt60_0": (d["zt_cnt_60d"].fillna(9.0) == 0).astype(int),
            "S_dd20": (d["dd_from_20d_high"].fillna(-1.0) >= -0.06 / max(m, 0.5)).astype(int),
            "S_fh_qoq_neg": (d["d11_fund_cnt_qoq"].fillna(0.0) <= 0.0).astype(int),
            "S_fh_sweet": (d["d11_fh_sweet_qoq"].fillna(0.0) >= 0.5 * m).astype(int),
            "S_pm_hold": (d["d11_pm_hold"].fillna(0.0) >= 1.0).astype(int),
            "S_no_lhasa": (d["lhb_lasa_fill"].fillna(0.0) < 0.12).astype(int),
            "S_brk180": (d["brk180"].fillna(0.0) >= min(0.95, 0.85 * m)).astype(int),
            "S_mr_rel5": (d["mr_theme_rel_5d"].fillna(0.0) >= 0.01 * m).astype(int),
            "S_dead_sw2": (d["dead_sw2"].fillna(0.0) > 0.5).astype(int),
        }

    r_b = build_r(df_iv, 1.0)
    # Candidate tiebreakers (zero-extra-DOF: from features inside the model, or 1-DOF continuous)
    df_iv["tie_sw2el"] = df_iv["sw2_el"].fillna(0.0)
    df_iv["tie_dd20"] = df_iv["dd_from_20d_high"].fillna(-1.0)
    df_iv["tie_cap"] = df_iv["rfmv_mkt_pct"].fillna(0.0)
    df_iv["tie_pm_sw2"] = df_iv["d11_pm_hold"].fillna(0.0) * 0.2 + df_iv["sw2_el"].fillna(0.0)
    df_iv["tie_fh_neg"] = -df_iv["d11_fund_cnt_qoq"].fillna(0.0)
    df_iv["tie_brk_sw2"] = df_iv["brk180"].fillna(0.0) + df_iv["sw2_el"].fillna(0.0)
    df_iv["tie_lhb_inst"] = df_iv["lhb_inst_to_amt"].fillna(0.0) + df_iv["sw2_el"].fillna(0.0) * 0.1

    # Notice: can we simplify S2 universe/macro gates?
    # Keep standard elig_s2 + g1c + rebound_ok (8 DOFs in part2 strict count, OR 3 DOFs functional).
    # Wait: if we have 5 or 6 +1 rules (1 cutoff each) + 2 exec (thr + hold=10), strict count = 8 + 5..6 + 2 = 15..16 (if 5 rules = 15!).
    # Wait: what if we drop zt60 or combine/pick the BEST 5 rules (or 6 rules with 1 hard gate simplified)?
    cands = [
        ("A1_5F_ge5_tieSw2", ["S_turn20", "S_cap", "S_sw2_top12", "S_dd20", "S_fh_qoq_neg"], 5.0, "tie_sw2el"),
        ("A2_5F_ge5_tieCap", ["S_turn20", "S_cap", "S_sw2_top12", "S_dd20", "S_fh_qoq_neg"], 5.0, "tie_cap"),
        ("A3_5F_ge5_tiePM", ["S_turn20", "S_cap", "S_sw2_top12", "S_zt60_0", "S_pm_hold"], 5.0, "tie_sw2el"),
        ("A4_5F_ge5_tieBrk", ["S_turn20", "S_cap", "S_sw2_top12", "S_brk180", "S_fh_qoq_neg"], 5.0, "tie_sw2el"),
        ("A5_5F_ge5_volSw2", ["S_turn20", "S_cap", "S_sw2_top8", "S_sw2_vol", "S_fh_qoq_neg"], 5.0, "tie_sw2el"),
        ("B1_6F_ge6_tieSw2", ["S_turn20", "S_cap", "S_sw2_top12", "S_zt60_0", "S_dd20", "S_fh_qoq_neg"], 6.0, "tie_sw2el"),
        ("B2_6F_ge6_tiePM", ["S_turn20", "S_cap", "S_sw2_top12", "S_zt60_0", "S_dd20", "S_fh_qoq_neg"], 6.0, "tie_pm_sw2"),
        ("B3_6F_ge6_vol", ["S_turn20", "S_cap", "S_sw2_top12", "S_sw2_vol", "S_dd20", "S_fh_qoq_neg"], 6.0, "tie_sw2el"),
        ("B4_6F_ge6_brk", ["S_turn20_3", "S_cap", "S_sw2_top12", "S_brk180", "S_sw2_vol", "S_fh_qoq_neg"], 6.0, "tie_sw2el"),
        ("B5_6F_ge5_brk", ["S_turn20_3", "S_cap", "S_sw2_top12", "S_brk180", "S_sw2_vol", "S_fh_qoq_neg"], 5.0, "tie_sw2el"),
        ("C1_5F_ge4_strict", ["S_turn20_3", "S_sw2_top8", "S_sw2_vol", "S_pm_hold", "S_fh_qoq_neg"], 4.0, "tie_sw2el"),
        ("C2_5F_ge5_strict", ["S_turn20_3", "S_cap", "S_sw2_top8", "S_sw2_vol", "S_fh_qoq_neg"], 5.0, "tie_sw2el"),
        ("C3_5F_ge4_c3", ["S_turn20_3", "S_cap", "S_sw2_top8", "S_sw2_vol", "S_fh_qoq_neg"], 4.0, "tie_sw2el"),
        ("D1_5F_ge5_brkSw2", ["S_turn20", "S_sw2_top12", "S_brk180", "S_sw2_vol", "S_fh_sweet"], 5.0, "tie_pm_sw2"),
        ("D2_5F_ge5_noLhasa", ["S_turn20", "S_sw2_top12", "S_dd20", "S_fh_qoq_neg", "S_no_lhasa"], 5.0, "tie_sw2el"),
    ]

    for nm, fkeys, thr, tcol in cands:
        df_iv["_sc"] = sum(r_b[k] for k in fkeys)
        sim = run_s2_fast_sim(df_iv, hub, "_sc", thr, tcol, "2021-01-04", "2025-06-30", 10, 30.0)
        m_is = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
        m_val = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [slice_metrics_and_sel_alpha(sim, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        # Check threshold cliff & monotonicity
        cl_means = []
        for to in (-1.0, 0.0, 1.0):
            if thr + to <= len(fkeys):
                sr = run_s2_fast_sim(df_iv, hub, "_sc", thr + to, tcol, "2021-01-04", "2025-06-30", 10, 30.0, exclude_924=True)
                cl_means.append(slice_metrics_and_sel_alpha(sr, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max([abs(b - a) for a, b in zip(cl_means[:-1], cl_means[1:])] or [0.0]), 2)

        m_is_p = (df_iv["date"] <= "2023-12-31") & df_iv["buyable_v3"]
        m_val_p = (df_iv["date"] >= "2024-01-01") & (~((df_iv["date"] >= "2024-09-24") & (df_iv["date"] <= "2024-10-10"))) & df_iv["buyable_v3"]
        mono_is = check_integer_monotonicity_and_cliff(df_iv[m_is_p], "_sc", "ret_10d_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(df_iv[m_val_p], "_sc", "ret_10d_net", thr)

        # IS CSCV PBO over genuine 9-cell grid (boundary x thr)
        df_is_sub = df_iv[df_iv["date"] <= "2023-12-31"].copy()
        dr_cols = []
        for mb in (0.85, 1.0, 1.15):
            rb = build_r(df_is_sub, mb)
            df_is_sub["_sc_b"] = sum(rb[k] for k in fkeys)
            for to in (-1.0, 0.0, 1.0):
                if thr + to <= len(fkeys):
                    rg = run_s2_fast_sim(df_is_sub, hub, "_sc_b", thr + to, tcol, "2021-01-04", "2023-12-31", 10, 30.0)
                    dr_cols.append(rg["daily_ret"])
        pbo = compute_cscv_pbo(np.column_stack(dr_cols), S=8)
        print(
            f"  {nm:18s} | n={m_is['n']:2d}+{m_val['n']:2d} | IS={m_is['mult']:5.2f}x(sel={m_is['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={m_val['mult']:5.2f}x(sel={m_val['sel_alpha_pp']:+5.2f}) | Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} "
            f"Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} PBO={pbo:.2f}",
            flush=True,
        )
    del hub, df_iv; gc.collect()


def refine_w6b() -> None:
    print("\n================ [REFINE W6B ON IS + VAL_EX924 (VAULT SEALED)] ================", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= "2025-06-30"].reset_index(drop=True)
    cal_is = cal_iv[cal_iv["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)

    is20 = pool["is_20cm"].to_numpy(int) == 1
    lm = np.where(is20, 0.20, 0.10)
    d60 = pool["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(is20, 0.08, 0.0)
    pt = pool["prev_turn"].fillna(4.0).to_numpy(float) / np.where(is20, 1.4, 1.0)
    rt = pool["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(is20, 1.45, 1.0)
    cl1 = pool["t1_cl_ret"].fillna(0.0).to_numpy(float) / lm
    op2 = pool["t2_op_ret"].fillna(0.0).to_numpy(float) / lm

    # Zero-extra-DOF tiebreakers aligned with W6B physics (NOT extreme negative dist60!)
    pool["tie_bcn"] = pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0)
    pool["tie_lhb_thm"] = pool["t2_bsub_lhb_net_thm_bps"].fillna(0.0)
    pool["tie_low_pt"] = -pt
    pool["tie_low_rt"] = -rt

    def build_rw(d: pd.DataFrame, m: float = 1.0) -> dict[str, np.ndarray]:
        i20 = d["is_20cm"].to_numpy(int) == 1
        l_m = np.where(i20, 0.20, 0.10)
        d_60 = d["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(i20, 0.08, 0.0)
        p_t = d["prev_turn"].fillna(4.0).to_numpy(float) / np.where(i20, 1.4, 1.0)
        r_t = d["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(i20, 1.45, 1.0)
        c_1 = d["t1_cl_ret"].fillna(0.0).to_numpy(float) / l_m
        o_2 = d["t2_op_ret"].fillna(0.0).to_numpy(float) / l_m
        return {
            "W_d60": (d_60 <= 0.12 * m).astype(int),
            "W_d60_tight": (d_60 <= 0.08 * m).astype(int),
            "W_pt": (p_t <= 4.0 * m).astype(int),
            "W_rt": (r_t <= 12.0 * m).astype(int),
            "W_no_ma_align": (d["ma_bull_align"].fillna(0.0).to_numpy(float) < 0.5).astype(int),
            "W_no_t1zt": (d["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5).astype(int),
            "W_cl1": (c_1 <= 0.45 * m).astype(int),
            "W_op2": (o_2 <= 0.25 * m).astype(int),
            "W_seal": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.0 * m).astype(int),
            "W_lasa": (d["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 8.0 * m).astype(int),
            "W_bcn": (d["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float) >= 0.05 / max(m, 0.5)).astype(int),
            "W_lhb_thm": (d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
            "W_sp1": (d["t2_bsub_sp1"].fillna(0.3).to_numpy(float) >= 0.35 / max(m, 0.5)).astype(int),
            "W_extzt": (d["t2_dual_ext_zt_sh"].fillna(0.0).to_numpy(float) >= 0.03 / max(m, 0.5)).astype(int),
            "W_mkt_up": (d["mkt_up_ratio"].fillna(0.5).to_numpy(float) >= 0.42 / max(m, 0.5)).astype(int),
            "W_fh": (d["fund_hold_pct_float"].fillna(0.0).to_numpy(float) >= 1.0 / max(m, 0.5)).astype(int),
        }

    rw = build_rw(pool, 1.0)
    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ew_map = pool[np.isfinite(pool["raw_net"])].groupby("sig_date")["raw_net"].mean().to_dict()

    # Clean 1-2 hygiene hard gates: no_t1_zt (don't chase 2nd board) & no_lasa_trap (lhb_lasa_5d_max <= 10)
    # That frees up all 6-7 scoring slots for orthogonal alpha drivers!
    gm_all = np.ones(len(pool), dtype=bool)
    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    gm_20_hyg = gm_hyg & is20

    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)

    cands = [
        # (name, feat_keys, thr, tie_col, use_hyg_gate)
        ("W1_6F_ge6_bcn", ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 6.0, "tie_bcn", True),
        ("W2_6F_ge5_bcn", ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn", True),
        ("W3_7F_ge6_bcn", ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_bcn", True),
        ("W4_7F_ge7_bcn", ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 7.0, "tie_bcn", True),
        ("W5_6F_ge5_rt", ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_low_rt", True),
        ("W6_6F_ge6_rt", ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 6.0, "tie_low_rt", True),
        ("W7_7F_ge6_op", ["W_d60", "W_pt", "W_op2", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_bcn", True),
        ("W8_7F_ge6_nohyg", ["W_d60", "W_pt", "W_no_t1zt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 6.0, "tie_bcn", False),
        ("W9_7F_ge7_nohyg", ["W_d60", "W_pt", "W_no_t1zt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 7.0, "tie_bcn", False),
        ("W10_7F_ge6_ext", ["W_d60", "W_pt", "W_rt", "W_seal", "W_extzt", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_lhb_thm", True),
        ("W11_6F_ge5_fh", ["W_d60", "W_pt", "W_rt", "W_fh", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn", True),
        ("W12_6F_ge6_fh", ["W_d60", "W_pt", "W_rt", "W_fh", "W_bcn", "W_lhb_thm"], 6.0, "tie_bcn", True),
    ]

    for nm, fkeys, thr, tcol, use_hyg in cands:
        gm = gm_hyg if use_hyg else gm_all
        gm20 = gm_20_hyg if use_hyg else is20
        gm_is = gm_hyg[is_m] if use_hyg else np.ones(len(pool_is), dtype=bool)
        pool["_sc"] = sum(rw[k] for k in fkeys)
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
        sim20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tcol, gm20, "2021-03-01", "2025-06-30", rt_bps=30.0)
        m_is = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        m_val = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        m20_is = compute_metrics_slice(sim20, "2021-03-01", "2023-12-31")
        m20_val = compute_metrics_slice(sim20, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        cl_means = []
        for to in (-1.0, 0.0, 1.0):
            if thr + to <= len(fkeys):
                sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr + to, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
                cl_means.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max([abs(b - a) for a, b in zip(cl_means[:-1], cl_means[1:])] or [0.0]), 2)

        mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)

        dr_cols = []
        for mb in (0.85, 1.0, 1.15):
            rb = build_rw(pool_is, mb)
            pool_is["_sc_b"] = sum(rb[k] for k in fkeys)
            for to in (-1.0, 0.0, 1.0):
                if thr + to <= len(fkeys):
                    rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr + to, tcol, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                    dr_cols.append(rg["daily_ret"])
        pbo = compute_cscv_pbo(np.column_stack(dr_cols), S=8)
        print(
            f"  {nm:16s} | n={m_is['n']:2d}+{m_val['n']:2d} | IS={m_is['mult']:5.2f}x(sel={m_is['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={m_val['mult']:5.2f}x(sel={m_val['sel_alpha_pp']:+5.2f}) | 20cm={m20_is['mult']:.2f}/{m20_val['mult']:.2f}x | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} PBO={pbo:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    refine_s2()
    refine_w6b()
    print(f"\n[Done] Peak RSS={rss_mb()} MB", flush=True)
