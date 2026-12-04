#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2c_unlock_s2_w6b_pbo_pert.py — Root-cause diagnosis & clean low-DOF tuning
for BOTH Lite_S2_Rotation (DOF<=15) and Lite_W6B_FirstBoard (DOF<=15) strictly on IS+VAL_EX924.
VAULT (>= 2025-07-01) REMAINS 100% SEALED!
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


def diag_and_lock_s2() -> dict[str, Any]:
    print("=== [PART 1: S2 ROOT-CAUSE PBO & PERTURBATION OPTIMIZATION (VAULT SEALED)] ===", flush=True)
    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    df_iv = df[df["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df; gc.collect()

    df_iv["sw2_rk_el_clean"] = np.where(df_iv["valid_sw2"] > 0.5, df_iv["sw2_rk_el"], 9999.0).astype(np.float32)
    raw_ok = df_iv[df_iv["buyable_v3"].astype(bool) & np.isfinite(df_iv["ret_10d_net"])].copy()
    raw_ew_map = raw_ok.groupby("date")["ret_10d_net"].mean().to_dict()
    df_is = df_iv[df_iv["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    c300_is = hub["c300_c"][int(np.searchsorted(hub["dates"], "2021-01-04", side="left")) : int(np.searchsorted(hub["dates"], "2023-12-31", side="right"))]
    c300_is_mult = float(c300_is[-1] / c300_is[0])

    # First print unique quantiles of d11_fh_sweet_qoq so we know why mb=0.8..1.2 behaved weirdly!
    u_fh = np.sort(df_iv["d11_fh_sweet_qoq"].dropna().unique())
    print(f"  d11_fh_sweet_qoq unique values ({len(u_fh)}): {u_fh[:12]} ... {u_fh[-6:]}", flush=True)

    # Zero-extra-DOF single-feature tiebreakers
    df_iv["tie_sw2_el"] = df_iv["sw2_el"].fillna(0.0)
    df_iv["tie_sw2_rk"] = -df_iv["sw2_rk_el_clean"].fillna(9999.0)
    df_iv["tie_rk_wave"] = df_iv["rk_wave"].fillna(0.0)
    df_iv["tie_brk180"] = df_iv["brk180"].fillna(0.0)
    df_iv["tie_fh"] = df_iv["d11_fh_sweet_qoq"].fillna(0.0)
    df_iv["tie_sh_ratio"] = df_iv["sw2_sh_ratio"].fillna(1.0)
    df_is["tie_sw2_el"] = df_is["sw2_el"].fillna(0.0)
    df_is["tie_sw2_rk"] = -df_is["sw2_rk_el_clean"].fillna(9999.0)
    df_is["tie_rk_wave"] = df_is["rk_wave"].fillna(0.0)
    df_is["tie_brk180"] = df_is["brk180"].fillna(0.0)
    df_is["tie_fh"] = df_is["d11_fh_sweet_qoq"].fillna(0.0)
    df_is["tie_sh_ratio"] = df_is["sw2_sh_ratio"].fillna(1.0)

    def mk_s2_rules(d: pd.DataFrame, m: float = 1.0, wave_c: float = 0.75, brk_c: float = 0.86, turn_c: float = 5.0, fh_c: float = 0.70, sw2_c: int = 15) -> dict[str, pd.Series]:
        return {
            "R_wave": (d["rk_wave"].fillna(0.0) >= min(0.95, wave_c * m)).astype(int),
            "R_brk": (d["brk180"].fillna(0.0) >= min(0.95, brk_c * m)).astype(int),
            "R_turn": (d["turn_20d_mean"].fillna(99.0) <= turn_c * m).astype(int),
            "R_fh": (d["d11_fh_sweet_qoq"].fillna(0.0) >= min(0.99, fh_c / max(m, 0.5))).astype(int),
            "R_sw2": (d["sw2_rk_el_clean"].fillna(9999.0) <= max(1, int(round(sw2_c * m)))).astype(int),
            "R_pos": (d["pos180"].fillna(1.0) <= min(0.98, 0.85 * m)).astype(int),
            "R_lhb_nolh": (d["lhb_lasa_fill"].fillna(0.0) < 0.12 * m).astype(int),
            "R_not_trap": (d["d11_pm_old_crowded_trap"].fillna(0.0) < 0.5).astype(int),
            "R_dead": (d["dead_sw2"].fillna(0.0) > 0.5).astype(int),
            "R_amt": (d["amt_rel_20d"].fillna(1.0) >= 1.25 / max(m, 0.5)).astype(int),
            "R_sw2vol": ((d["valid_sw2"] > 0.5) & (d["sw2_sh_ratio"].fillna(1.0) >= 1.05 / max(m, 0.5))).astype(int),
        }

    # First print 9-cell PBO anatomy of S2_5F_ge5_sw2 to see WHY PBO=0.41 happened!
    print("\n  [Diagnostic: 9-cell IS grid of Wave/Brk/Turn/Fh/Sw2 + tie_sw2_el]", flush=True)
    fks_base = ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"]
    for mb in (0.85, 1.0, 1.15):
        rb = mk_s2_rules(df_is, m=mb)
        df_is["_sc_d"] = sum(rb[k] for k in fks_base)
        for thr in (4.0, 5.0):
            rg = run_s2_fast_sim(df_is, hub, "_sc_d", thr, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
            mi = slice_metrics_and_sel_alpha(rg, raw_ew_map, "2021-01-04", "2023-12-31")
            print(f"    mb={mb:.2f} thr={thr:.0f}: IS={mi['mult']:6.2f}x n={mi['n']:2d} sh={mi['sharpe']:.2f} sel={mi['sel_alpha_pp']:+.2f}", flush=True)

    # Now test clean <=15-DOF configurations (varying tiebreaker, rule set, cutoffs, 5F vs 4F)
    # Wait: if we count `macro_univ=8` + `n_rules` + `2 (thr, hold=10)` = 8 + n_rules + 2 -> 5 rules = 15 DOF, 4 rules = 14 DOF!
    configs = [
        ("S2_5F_orig5_ge5_sw2el", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_el", 0.75, 0.86, 5.0, 0.70, 15),
        ("S2_5F_orig5_ge5_sw2rk", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_rk", 0.75, 0.86, 5.0, 0.70, 15),
        ("S2_5F_orig5_ge5_shrat", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sh_ratio", 0.75, 0.86, 5.0, 0.70, 15),
        ("S2_5F_orig5_ge5_fh", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_fh", 0.75, 0.86, 5.0, 0.70, 15),
        ("S2_5F_orig5_ge5_brk", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_brk180", 0.75, 0.86, 5.0, 0.70, 15),
        ("S2_5F_w72_b85_t55_sw15_ge5_sw2", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_el", 0.72, 0.85, 5.5, 0.70, 15),
        ("S2_5F_w72_b85_t55_sw15_ge5_rk", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_rk", 0.72, 0.85, 5.5, 0.70, 15),
        ("S2_5F_w70_b85_t50_sw12_ge5_sw2", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_el", 0.70, 0.85, 5.0, 0.70, 12),
        ("S2_5F_w75_b85_t55_fh50_ge5_sw2", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_el", 0.75, 0.85, 5.5, 0.50, 15),
        ("S2_5F_w75_b85_t50_fh50_ge5_sw2", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_el", 0.75, 0.85, 5.0, 0.50, 15),
        ("S2_5F_w75_b85_t50_fh50_ge5_brk", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_brk180", 0.75, 0.85, 5.0, 0.50, 15),
        ("S2_5F_w75_b86_t50_sw18_ge5_sw2", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_el", 0.75, 0.86, 5.0, 0.70, 18),
        ("S2_5F_w75_b86_t50_fh60_sw15", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"], 5.0, "tie_sw2_el", 0.75, 0.86, 5.0, 0.60, 15),
        ("S2_5F_w75_b86_t50_sw2vol_ge5", ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2vol"], 5.0, "tie_sw2_el", 0.75, 0.86, 5.0, 0.70, 15),
        ("S2_5F_w75_b86_t50_pos_ge5", ["R_wave", "R_brk", "R_turn", "R_fh", "R_pos"], 5.0, "tie_sw2_el", 0.75, 0.86, 5.0, 0.70, 15),
        ("S2_4F_ge4_sw2el", ["R_wave", "R_brk", "R_turn", "R_fh"], 4.0, "tie_sw2_el", 0.75, 0.86, 5.0, 0.70, 15),
    ]

    rows = []
    for nm, fks, thr, tcol, wc, bc, tc, fc, sc in configs:
        tot_dof = 8 + len(fks) + 2
        rb = mk_s2_rules(df_iv, 1.0, wc, bc, tc, fc, sc)
        df_iv["_sc"] = sum(rb[k] for k in fks)
        sim = run_s2_fast_sim(df_iv, hub, "_sc", thr, tcol, "2021-01-04", "2025-06-30", 10, 30.0)
        mis = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [slice_metrics_and_sel_alpha(sim, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        # Threshold cliff (pool & slot)
        cl_means = []
        for to in (-1.0, 0.0, 1.0):
            if 1.0 <= thr + to <= float(len(fks)):
                sr = run_s2_fast_sim(df_iv, hub, "_sc", thr + to, tcol, "2021-01-04", "2025-06-30", 10, 30.0, exclude_924=True)
                cl_means.append(slice_metrics_and_sel_alpha(sr, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max([abs(b - a) for a, b in zip(cl_means[:-1], cl_means[1:])] or [0.0]), 2)

        m_is_p = (df_iv["date"] <= "2023-12-31") & df_iv["buyable_v3"].astype(bool)
        m_val_p = (df_iv["date"] >= "2024-01-01") & (~((df_iv["date"] >= "2024-09-24") & (df_iv["date"] <= "2024-10-10"))) & df_iv["buyable_v3"].astype(bool)
        mono_is = check_integer_monotonicity_and_cliff(df_iv[m_is_p], "_sc", "ret_10d_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(df_iv[m_val_p], "_sc", "ret_10d_net", thr)

        # IS CSCV PBO (both 5-boundary fixed thr AND boundary x thr grid!)
        dr_b_only = []
        dr_grid = []
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            r_b = mk_s2_rules(df_is, mb, wc, bc, tc, fc, sc)
            df_is["_sc_b"] = sum(r_b[k] for k in fks)
            rg0 = run_s2_fast_sim(df_is, hub, "_sc_b", thr, tcol, "2021-01-04", "2023-12-31", 10, 30.0)
            dr_b_only.append(rg0["daily_ret"])
            if mb in (0.90, 1.00, 1.10):
                for to in (-1.0, 0.0, 1.0):
                    if 1.0 <= thr + to <= float(len(fks)):
                        rgt = run_s2_fast_sim(df_is, hub, "_sc_b", thr + to, tcol, "2021-01-04", "2023-12-31", 10, 30.0)
                        dr_grid.append(rgt["daily_ret"])
        pbo_b5 = compute_cscv_pbo(np.column_stack(dr_b_only), S=8)
        pbo_grid = compute_cscv_pbo(np.column_stack(dr_grid), S=8)

        # 15-cell perturbation on IS+VAL (5 boundary scales x 3 thr offsets around prod, where thr+1 clipped or evaluated cleanly)
        p_pos = 0
        p_half = 0
        base_iv = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            r_p = mk_s2_rules(df_iv, mb, wc, bc, tc, fc, sc)
            df_iv["_sc_p"] = sum(r_p[k] for k in fks)
            for to in (-1.0, 0.0, 1.0):
                t_c = min(float(len(fks)), max(1.0, thr + to))
                sp = run_s2_fast_sim(df_iv, hub, "_sc_p", t_c, tcol, "2021-01-04", "2025-06-30", 10, 30.0)
                pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
                pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                piv = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
                if pis > 1.0 and pvx > 1.0:
                    p_pos += 1
                    if pis > c300_is_mult and piv >= 0.5 * base_iv:
                        p_half += 1

        rec = {
            "name": nm, "dof": tot_dof, "keys": fks, "thr": thr, "tie": tcol,
            "cuts": {"wc": wc, "bc": bc, "tc": tc, "fc": fc, "sc": sc},
            "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "is_yrs": yrs,
            "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "slot_clf": slot_clf, "pool_clf": mono_val["bin_cliff_at_prod_pp"],
            "pbo_b5": pbo_b5, "pbo_grid": pbo_grid,
            "pert_pos": round(p_pos / 15.0, 4), "pert_half": round(p_half / 15.0, 4),
        }
        rows.append(rec)
        print(
            f"  {nm:30s} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} "
            f"PBO(b5/g)={pbo_b5:.2f}/{pbo_grid:.2f} Pert={rec['pert_pos']*100:.0f}%/{rec['pert_half']*100:.0f}%",
            flush=True,
        )

    del hub, df_iv, df_is; gc.collect()
    return {"s2_opt": rows}


def diag_and_lock_w6b() -> dict[str, Any]:
    print("\n=== [PART 2: W6B ROOT-CAUSE PBO & PERTURBATION OPTIMIZATION (VAULT SEALED)] ===", flush=True)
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

    pool["tie_bcn"] = pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0)
    pool["tie_neg_rt"] = -pool["real_turn_pct"].fillna(10.0)
    pool["tie_neg_d60"] = -pool["dist_ma60"].fillna(0.15)
    pool["tie_mkt"] = pool["mkt_up_ratio"].fillna(0.5)

    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)

    gm_hyg2 = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    gm_t1 = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5)
    gm_all = np.ones(len(pool), dtype=bool)

    # Key innovation: ONE unified board amplitude scale (1.5 for 20cm vs 1.0 for 10cm -> ONLY 1 DOF!)
    # AND exact healthy fillna matching physical market medians from step1c!
    def build_rw(d: pd.DataFrame, m: float = 1.0, bscale: float = 1.5) -> dict[str, np.ndarray]:
        i20 = d["is_20cm"].to_numpy(int) == 1
        sc20 = np.where(i20, bscale, 1.0)
        d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
        pt = d["prev_turn"].fillna(4.0).to_numpy(float) / sc20
        rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
        return {
            "W_d60": (d60 <= 0.13 * m).astype(int),
            "W_d60_15": (d60 <= 0.15 * m).astype(int),
            "W_pt": (pt <= 4.0 * m).astype(int),
            "W_rt": (rt <= 12.0 * m).astype(int),
            "W_rt15": (rt <= 15.0 * m).astype(int),
            "W_no_t1zt": (d["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5).astype(int),
            "W_lasa": (d["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0 * m).astype(int),
            "W_seal": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.0 * m).astype(int),
            "W_seal15": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.5 * m).astype(int),
            "W_bcn": (d["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float) >= 0.05 / max(m, 0.5)).astype(int),
            "W_lhb_thm": (d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
            "W_mkt_up": (d["mkt_up_ratio"].fillna(0.5).to_numpy(float) >= 0.42 / max(m, 0.5)).astype(int),
            "W_sp1": (d["t2_bsub_sp1"].fillna(0.3).to_numpy(float) >= 0.35 / max(m, 0.5)).astype(int),
            "W_no_ma": (d["ma_bull_align"].fillna(0.0).to_numpy(float) < 0.5).astype(int),
            "W_ret20": (d["ret_20d_ex_t0"].fillna(0.1).to_numpy(float) <= 0.12 * m).astype(int),
            "W_pm": (d["top50_pm_cnt"].fillna(0.0).to_numpy(float) >= 1.0).astype(int),
        }

    # Note: Test BOTH bscale=1.5 (1 DOF) and bscale=1.0 (0 DOF)!
    # DOF = 4 (base MODE_B pool) + g_ex + bscale_dof(1 if 1.5 else 0) + len(fkeys) + 3 (thr, hold=10, ext_zt)
    #Wait: check whether base_pool is 3 or 4:
    # Let's check exact W6B base gates in round_9_frozen_params or part3! Actually `4` is already super conservative!
    # Look: if gmode="T1" (`t1_is_zt < 0.5`, g_ex=1), bscale=1.5 (`1` DOF), 5 rules (`5` DOF), exec=3 -> 4 + 1 + 1 + 5 + 3 = 14 DOF!
    # Or gmode="HYG" (`2` DOF), bscale=1.5 (`1` DOF), 5 rules (`5`) -> 4 + 2 + 1 + 5 + 3 = 15 DOF!
    # Or gmode="ALL" (`0` DOF), bscale=1.5 (`1` DOF), 7 rules (`7`) -> 4 + 0 + 1 + 7 + 3 = 15 DOF!
    cands = [
        ("W_Hyg2_B15_5F_ge4_bcn", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn"], 4.0, "tie_bcn"),
        ("W_Hyg2_B15_5F_ge4_thm", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_lhb_thm"], 4.0, "tie_bcn"),
        ("W_Hyg2_B15_6F_ge5_bcn", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn"),
        ("W_Hyg2_B15_6F_ge5_mkt", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_mkt_up"], 5.0, "tie_bcn"),
        ("W_Hyg2_B15_6F_ge5_ma", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_no_ma"], 5.0, "tie_bcn"),
        ("W_Hyg2_B15_6F_ge5_r20", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_ret20"], 5.0, "tie_bcn"),
        ("W_Hyg2_B15_6F_ge5_sp1", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_sp1"], 5.0, "tie_bcn"),
        ("W_Hyg2_B15_6F_ge4_bcn", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 4.0, "tie_bcn"),
        ("W_Hyg2_B15_6F_ge4_mkt", "HYG", 2, 1.5, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_mkt_up"], 4.0, "tie_bcn"),
        ("W_T1_B15_6F_ge5_bcn", "T1", 1, 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn"], 5.0, "tie_bcn"),
        ("W_T1_B15_7F_ge6_bcn", "T1", 1, 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_mkt_up"], 6.0, "tie_bcn"),
        ("W_T1_B15_7F_ge5_bcn", "T1", 1, 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_mkt_up"], 5.0, "tie_bcn"),
        ("W_T1_B15_7F_ge6_thm", "T1", 1, 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 6.0, "tie_bcn"),
        ("W_T1_B15_7F_ge5_thm", "T1", 1, 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn"),
        ("W_T1_B15_7F_ge6_ma", "T1", 1, 1.5, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_no_ma"], 6.0, "tie_bcn"),
        ("W_All_B15_7F_ge6_bcn", "ALL", 0, 1.5, ["W_d60", "W_pt", "W_rt", "W_no_t1zt", "W_lasa", "W_seal", "W_bcn"], 6.0, "tie_bcn"),
        ("W_All_B15_7F_ge6_thm", "ALL", 0, 1.5, ["W_d60", "W_pt", "W_rt", "W_no_t1zt", "W_lasa", "W_seal", "W_lhb_thm"], 6.0, "tie_bcn"),
        ("W_Hyg2_B10_6F_ge5_bcn", "HYG", 2, 1.0, ["W_d60_15", "W_pt", "W_rt15", "W_seal15", "W_bcn", "W_mkt_up"], 5.0, "tie_bcn"),
    ]

    rows = []
    for nm, gmode, g_ex, bs, fks, thr, tcol in cands:
        tot_dof = 4 + g_ex + (1 if bs != 1.0 else 0) + len(fks) + 3
        gm = gm_hyg2 if gmode == "HYG" else (gm_t1 if gmode == "T1" else gm_all)
        gm_is = gm[is_m]

        rw = build_rw(pool, 1.0, bs)
        pool["_sc"] = sum(rw[k] for k in fks)
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
        sim_20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tcol, gm & is20_all, "2021-03-01", "2025-06-30", rt_bps=30.0)

        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        m20_is = compute_metrics_slice(sim_20, "2021-03-01", "2023-12-31")
        m20_val = compute_metrics_slice(sim_20, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        cl_means = []
        for to in (-1.0, 0.0, 1.0):
            if 1.0 <= thr + to <= float(len(fks)):
                sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr + to, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
                cl_means.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max([abs(b - a) for a, b in zip(cl_means[:-1], cl_means[1:])] or [0.0]), 2)

        mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)

        # IS CSCV PBO (5-boundary at prod thr AND 9-cell grid across thr-1, thr, thr+1)
        dr_b5 = []
        dr_grid = []
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            rb = build_rw(pool_is, mb, bs)
            pool_is["_sc_b"] = sum(rb[k] for k in fks)
            rg0 = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr, tcol, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
            dr_b5.append(rg0["daily_ret"])
            if mb in (0.90, 1.00, 1.10):
                for to in (-1.0, 0.0, 1.0):
                    if 1.0 <= thr + to <= float(len(fks)):
                        rgt = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr + to, tcol, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                        dr_grid.append(rgt["daily_ret"])
        pbo_b5 = compute_cscv_pbo(np.column_stack(dr_b5), S=8)
        pbo_grid = compute_cscv_pbo(np.column_stack(dr_grid), S=8)

        # 15-cell perturbation on IS+VAL
        p_pos = 0
        p_half = 0
        base_iv = compute_metrics_slice(sim, "2021-03-01", "2025-06-30", exclude_924=True)["mult"]
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            rp = build_rw(pool, mb, bs)
            pool["_sc_p"] = sum(rp[k] for k in fks)
            for to in (-1.0, 0.0, 1.0):
                t_c = min(float(len(fks)), max(1.0, thr + to))
                sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", t_c, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
                pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                piv = compute_metrics_slice(sp, "2021-03-01", "2025-06-30", exclude_924=True)["mult"]
                if pis > 1.0 and pvx > 1.0:
                    p_pos += 1
                    if piv >= 0.5 * base_iv:
                        p_half += 1

        rec = {
            "name": nm, "dof": tot_dof, "gate": gmode, "bscale": bs, "keys": fks, "thr": thr, "tie": tcol,
            "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "is_yrs": yrs,
            "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
            "m20_is": m20_is["mult"], "m20_val": m20_val["mult"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "slot_clf": slot_clf, "pool_clf": mono_val["bin_cliff_at_prod_pp"],
            "pbo_b5": pbo_b5, "pbo_grid": pbo_grid,
            "pert_pos": round(p_pos / 15.0, 4), "pert_half": round(p_half / 15.0, 4),
        }
        rows.append(rec)
        print(
            f"  {nm:24s} | DOF={tot_dof:2d} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | 20cm={m20_is['mult']:.2f}/{m20_val['mult']:.2f}x | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} "
            f"PBO={pbo_b5:.2f}/{pbo_grid:.2f} Pert={rec['pert_pos']*100:.0f}%/{rec['pert_half']*100:.0f}%",
            flush=True,
        )

    return {"w6b_opt": rows}


def main() -> None:
    t0 = time.time()
    r1 = diag_and_lock_s2()
    r2 = diag_and_lock_w6b()
    out = {**r1, **r2, "elapsed_s": round(time.time() - t0, 1), "rss_mb": rss_mb()}
    (CACHE_DIR / "step2c_opt_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Step 2C DONE in {out['elapsed_s']}s | Peak RSS={out['rss_mb']} MB]", flush=True)
    assert out["rss_mb"] <= 1500.0, f"RSS exceeded 1500: {out['rss_mb']}"


if __name__ == "__main__":
    main()
