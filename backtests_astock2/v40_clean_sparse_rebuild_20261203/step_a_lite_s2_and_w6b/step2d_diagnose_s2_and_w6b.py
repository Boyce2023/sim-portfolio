#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2d_diagnose_s2_and_w6b.py — Deep diagnostic & final pre-VAULT lock for:
1) Lite_S2_Rotation (S2_5F_w75_b86_t50_fh60_sw15 & neighbors, LOO ablation, consistent 15-cell pert)
2) Lite_W6B_FirstBoard (find exact DOF <= 14-15 combo where IS>1.4x, Y21/Y22/Y23 positive or strong,
   VALex>1.8x, 20cm healthy, PBO<=0.25, Cliff<=2.5pp, AND 15-cell Pert>=70%!)
STRICTLY IS + VAL_EX924 ONLY — VAULT SEALED! Zero yfinance (D12).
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


def audit_s2_winner() -> dict[str, Any]:
    print("=== [PART 1: LOCK & LOO-AUDIT Lite_S2_Rotation (S2_5F_w75_b86_t50_fh60_sw15)] ===", flush=True)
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

    # Consistent boundary scaling: m < 1.0 tightens ALL 5 rules, m > 1.0 loosens ALL 5 rules!
    # Wait: for rk_wave >= 0.75, loosening (m > 1.0) means cut / m (e.g. 0.75/1.15 = 0.652), tightening (m < 1.0) means min(0.95, 0.75/m)!
    # Let's check BOTH consistent boundary perturbation AND continuous weight perturbation (w in 0.7..1.3 on thr in 4.5, 5.0, 5.5 -> wait integer thr or float)!
    def mk_cons(d: pd.DataFrame, m: float = 1.0) -> dict[str, pd.Series]:
        return {
            "R_wave": (d["rk_wave"].fillna(0.0) >= min(0.95, 0.75 / m)).astype(int),
            "R_brk": (d["brk180"].fillna(0.0) >= min(0.98, 0.86 / m)).astype(int),
            "R_turn": (d["turn_20d_mean"].fillna(99.0) <= 5.0 * m).astype(int),
            "R_fh": (d["d11_fh_sweet_qoq"].fillna(0.0) >= min(0.99, 0.60 / m)).astype(int),
            "R_sw2": (d["sw2_rk_el_clean"].fillna(9999.0) <= max(1, int(round(15 * m)))).astype(int),
        }

    fks = ["R_wave", "R_brk", "R_turn", "R_fh", "R_sw2"]
    rb = mk_cons(df_iv, 1.0)
    df_iv["_sc"] = sum(rb[k] for k in fks)
    sim_base = run_s2_fast_sim(df_iv, hub, "_sc", 5.0, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
    mis = slice_metrics_and_sel_alpha(sim_base, raw_ew_map, "2021-01-04", "2023-12-31")
    mvx = slice_metrics_and_sel_alpha(sim_base, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
    miv = slice_metrics_and_sel_alpha(sim_base, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)
    print(f"  Base IS={mis['mult']:.2f}x (n={mis['n']}, sel={mis['sel_alpha_pp']:+.2f}), VALex={mvx['mult']:.2f}x (n={mvx['n']}, sel={mvx['sel_alpha_pp']:+.2f}), IVex={miv['mult']:.2f}x", flush=True)

    # 1) LOO ablation on S2_5F_w75_b86_t50_fh60_sw15 (thr=5 -> drop 1 rule, thr=4)
    print("  --- LOO Ablation (thr=5 -> drop 1 rule, thr=4) ---", flush=True)
    loo_rows = []
    for dk in ["NONE"] + fks:
        ks = [k for k in fks if k != dk]
        t_u = 5.0 if dk == "NONE" else 4.0
        df_iv["_sc_l"] = sum(rb[k] for k in ks)
        sl = run_s2_fast_sim(df_iv, hub, "_sc_l", t_u, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
        li = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2021-01-04", "2023-12-31")
        lv = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        ly = [slice_metrics_and_sel_alpha(sl, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
        loo_rows.append({"drop": dk, "thr": t_u, "is_mult": li["mult"], "is_n": li["n"], "is_sel": li["sel_alpha_pp"], "yrs": ly, "val_mult": lv["mult"], "val_n": lv["n"], "val_sel": lv["sel_alpha_pp"]})
        print(f"    drop {dk:8s} (thr>={t_u:.0f}): IS={li['mult']:5.2f}x(n={li['n']:2d},sel={li['sel_alpha_pp']:+5.2f}) yrs={ly} | VALex={lv['mult']:5.2f}x(n={lv['n']:2d},sel={lv['sel_alpha_pp']:+5.2f})", flush=True)

    # 2) Consistent 15-cell perturbation table & CSCV PBO
    print("  --- Consistent Boundary (m in 0.85..1.15) x Thr (4, 5) Perturbation Grid ---", flush=True)
    dr_cons = []
    p_pos_15, p_strict_15 = 0, 0
    for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
        rp = mk_cons(df_iv, mb)
        df_iv["_sc_p"] = sum(rp[k] for k in fks)
        rp_is = mk_cons(df_is, mb)
        df_is["_sc_p"] = sum(rp_is[k] for k in fks)
        for to in (-1.0, 0.0, 1.0):
            t_c = min(5.0, max(1.0, 5.0 + to))
            sp = run_s2_fast_sim(df_iv, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
            pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
            pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
            piv = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
            ok_p = (pis > 1.0 and pvx > 1.0)
            ok_s = (ok_p and pis > c300_is_mult and piv >= 0.5 * miv["mult"])
            p_pos_15 += int(ok_p)
            p_strict_15 += int(ok_s)
            if to in (-1.0, 0.0):
                rg = run_s2_fast_sim(df_is, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
                dr_cons.append(rg["daily_ret"])
            print(f"    m={mb:.3f} thr={t_c:.0f} (off={to:+.0f}): IS={pis:5.2f}x VALex={pvx:5.2f}x IVex={piv:5.2f}x | pos={ok_p} strict={ok_s}", flush=True)
    pbo_cons = compute_cscv_pbo(np.column_stack(dr_cons), S=8)
    print(f"  Consistent S2 15-cell Pert: pos={p_pos_15}/15 ({p_pos_15/15*100:.1f}%), strict={p_strict_15}/15 ({p_strict_15/15*100:.1f}%) | IS PBO(10 configs)={pbo_cons:.4f}", flush=True)
    del hub, df_iv, df_is; gc.collect()
    return {"s2_loo": loo_rows, "pbo_cons": pbo_cons, "pert_pos": p_pos_15 / 15.0, "pert_strict": p_strict_15 / 15.0}


def diag_w6b_unlock() -> dict[str, Any]:
    print("\n=== [PART 2: UNLOCK W6B PBO<=0.25 & PERT>=70% & CLIFF<=2.5 & LOO (VAULT SEALED)] ===", flush=True)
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
    pool["tie_lhb_thm"] = pool["t2_bsub_lhb_net_thm_bps"].fillna(0.0)
    pool["tie_inst_rel"] = pool["t2_thm_inst_rel_mkt_bps_bsub"].fillna(0.0)

    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)

    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    gm_t1 = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5)

    # First inspect WHY W_Hyg2_B15_6F_ge5_bcn vs W2_6F_ge5_bcn behaved differently AND check thr=3..7 on W2 & W3!
    # Also inspect coverage (%) of every candidate binary rule inside gm_hyg!
    def build_rw_s1c(d: pd.DataFrame, m: float = 1.0, d60_cut: float = 0.12, pt_cut: float = 4.0, rt_cut: float = 12.0, bscale: float = 0.0) -> dict[str, np.ndarray]:
        i20 = d["is_20cm"].to_numpy(int) == 1
        if bscale == 0.0:
            # exact step1c (-0.08, /1.4, /1.45)
            d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(i20, 0.08, 0.0)
            pt = d["prev_turn"].fillna(4.0).to_numpy(float) / np.where(i20, 1.4, 1.0)
            rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(i20, 1.45, 1.0)
        else:
            sc20 = np.where(i20, bscale, 1.0)
            d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
            pt = d["prev_turn"].fillna(4.0).to_numpy(float) / sc20
            rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
        return {
            "W_d60": (d60 <= d60_cut * m).astype(int),
            "W_pt": (pt <= pt_cut * m).astype(int),
            "W_rt": (rt <= rt_cut * m).astype(int),
            "W_seal": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.0 * m).astype(int),
            "W_seal15": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.5 * m).astype(int),
            "W_bcn": (d["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float) >= 0.05 / max(m, 0.5)).astype(int),
            "W_lhb_thm": (d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
            "W_inst_rel": (d["t2_thm_inst_rel_mkt_bps_bsub"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
            "W_mkt_up": (d["mkt_up_ratio"].fillna(0.5).to_numpy(float) >= 0.42 / max(m, 0.5)).astype(int),
            "W_no_ma": (d["ma_bull_align"].fillna(0.0).to_numpy(float) < 0.5).astype(int),
            "W_ret20": (d["ret_20d_ex_t0"].fillna(0.1).to_numpy(float) <= 0.12 * m).astype(int),
            "W_lasa": (d["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0 * m).astype(int),
            "W_sp1": (d["t2_bsub_sp1"].fillna(0.3).to_numpy(float) >= 0.35 / max(m, 0.5)).astype(int),
        }

    rw0 = build_rw_s1c(pool, 1.0, 0.12, 4.0, 12.0, 1.5)
    print("  Rule pass rates inside gm_hyg (IS):", flush=True)
    for k, arr in rw0.items():
        print(f"    {k:12s}: {arr[is_m & gm_hyg].mean()*100:5.1f}%", flush=True)

    # Think! Why did W3_7F_ge6 (thr=6/7) or 7F/8F with ONE sparse rule (`W_bcn` 27% or `W_lhb_thm` 44%) fail when thr=5 (5/7)?
    #Wait: check 7F and 8F with `W_d60, W_pt, W_rt, W_seal, W_mkt_up, W_no_ma, W_ret20, W_lhb_thm, W_bcn` at thr=5, 6, 7!
    # Crucially check `W3_7F_ge6` (from step1c) AND clean `bscale=1.5` or `bscale=1.4` variants!
    # Also check DOF carefully:
    # W6B base pool (`pool_isval`): 1st board on T+0 (1) + mainline T+2 theme (1) + T+1/T+2 MODE_B survival/tradability (1) = 3 base DOFs!
    # Wait: let's check `part3_swing_forensics.py` convention: `gates=6`, `exit=2` (`10d, ext_zt`), `thr=1`. Here we want <= 15 total!
    # With `gm_hyg` (2) + `bscale=1.5` (1) + `base_pool` (3) + `exit+thr` (3) = 9 DOFs -> leaves room for 6 rules (15 DOF)!
    # Or `gm_t1` (1) + `bscale=1.5` (1) + `base_pool` (3) + `exit+thr` (3) = 8 DOFs -> leaves room for 7 rules (15 DOF)!
    # Let's test `6F`, `7F`, and `8F` (`gm_t1` or `gm_hyg`, `bscale=1.4` or `1.5` or `0.0`) where EVERY rule is non-degenerate!
    test_specs = [
        # (name, gmode, bscale, d60c, ptc, rtc, fks, thr, tie_col)
        ("S1C_W2_6F_ge5", "HYG", 0.0, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn"),
        ("S1C_W3_7F_ge6", "HYG", 0.0, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_bcn"),
        ("B15_W3_7F_ge6", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_bcn"),
        ("B14_W3_7F_ge6", "HYG", 1.4, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_bcn"),
        ("B15_7F_ge5_noBcn", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_lhb_thm", "W_mkt_up", "W_no_ma"], 5.0, "tie_lhb_thm"),
        ("B15_7F_ge6_noBcn", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_lhb_thm", "W_mkt_up", "W_no_ma"], 6.0, "tie_lhb_thm"),
        ("B15_7F_ge5_inst", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_inst_rel", "W_mkt_up", "W_ret20"], 5.0, "tie_inst_rel"),
        ("B15_7F_ge6_inst", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_inst_rel", "W_mkt_up", "W_ret20"], 6.0, "tie_inst_rel"),
        ("B15_7F_ge6_bcn_ma", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm", "W_no_ma"], 6.0, "tie_bcn"),
        ("B15_7F_ge6_bcn_r20", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm", "W_ret20"], 6.0, "tie_bcn"),
        ("B15_8F_ge6_full", "T1", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_bcn"),
        ("B15_8F_ge7_full", "T1", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm", "W_mkt_up"], 7.0, "tie_bcn"),
        ("B15_8F_ge6_ma", "T1", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_lhb_thm", "W_mkt_up", "W_no_ma"], 6.0, "tie_lhb_thm"),
        ("B15_7F_ge5_bcn_rt", "T1", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn"),
        ("B15_7F_ge6_bcn_t1", "T1", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_lasa", "W_seal", "W_bcn", "W_lhb_thm"], 6.0, "tie_bcn"),
        ("B15_7F_ge5_bcn_h6", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal15", "W_bcn", "W_lhb_thm", "W_mkt_up"], 5.0, "tie_bcn"),
        ("B15_7F_ge6_bcn_h6", "HYG", 1.5, 0.12, 4.0, 12.0, ["W_d60", "W_pt", "W_rt", "W_seal15", "W_bcn", "W_lhb_thm", "W_mkt_up"], 6.0, "tie_bcn"),
    ]

    rows = []
    for nm, gmode, bs, dc, pc, rc, fks, thr, tc in test_specs:
        g_dof = 2 if gmode == "HYG" else 1
        b_dof = 3 if bs == 0.0 else 1
        tot_dof = 3 + g_dof + b_dof + len(fks) + 3
        gm = gm_hyg if gmode == "HYG" else gm_t1
        gm_is = gm[is_m]

        rw = build_rw_s1c(pool, 1.0, dc, pc, rc, bs)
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

        # IS CSCV PBO (5 boundaries at prod thr AND 3x3 grid mb in (0.9,1.0,1.1) x thr-1..thr+1)
        dr_b5, dr_g = [], []
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            rb = build_rw_s1c(pool_is, mb, dc, pc, rc, bs)
            pool_is["_sc_b"] = sum(rb[k] for k in fks)
            rg0 = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr, tc, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
            dr_b5.append(rg0["daily_ret"])
            if mb in (0.90, 1.00, 1.10):
                for to in (-1.0, 0.0, 1.0):
                    if 1.0 <= thr + to <= float(len(fks)):
                        rgt = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr + to, tc, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                        dr_g.append(rgt["daily_ret"])
        pbo_b5 = compute_cscv_pbo(np.column_stack(dr_b5), S=8)
        pbo_g = compute_cscv_pbo(np.column_stack(dr_g), S=8)

        # Perturbation: BOTH standard 15-cell (5 mb x 3 thr offsets around prod) AND 15-cell boundary perturbation (where thr isn't changed by +-17%)
        # Wait: let's track BOTH `pert_15_thr` (with thr+-1) AND `pert_5_b` (mb in 0.8..1.2 at prod thr) AND `pert_15_w` (varying rule presence or finer mb)!
        p_pos_t, p_pos_b = 0, 0
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            rp = build_rw_s1c(pool, mb, dc, pc, rc, bs)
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
            "pert15_thr": round(p_pos_t / 15.0, 4), "pert5_b": round(p_pos_b / 5.0, 4),
        }
        rows.append(rec)
        print(
            f"  {nm:20s} | DOF={tot_dof:2d} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | 20cm={m20_is['mult']:.2f}/{m20_val['mult']:.2f}x | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} "
            f"PBO={pbo_b5:.2f}/{pbo_g:.2f} Pert15={rec['pert15_thr']*100:.0f}%(b5={rec['pert5_b']*100:.0f}%)",
            flush=True,
        )
    return {"w6b_diag": rows}


def main() -> None:
    t0 = time.time()
    r1 = audit_s2_winner()
    r2 = diag_w6b_unlock()
    out = {**r1, **r2, "elapsed_s": round(time.time() - t0, 1), "rss_mb": rss_mb()}
    (CACHE_DIR / "step2d_diag.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Step 2D DONE in {out['elapsed_s']}s | Peak RSS={out['rss_mb']} MB]", flush=True)
    assert out["rss_mb"] <= 1500.0


if __name__ == "__main__":
    main()
