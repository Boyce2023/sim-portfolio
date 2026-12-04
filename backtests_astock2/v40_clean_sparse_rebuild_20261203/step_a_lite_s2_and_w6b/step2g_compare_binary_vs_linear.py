#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2g_compare_binary_vs_linear.py — Side-by-side comparison & LOO ablation on IS + VAL_EX924 ONLY
for S2 (binary plateau centers vs equal-weight +1 linear) and W6B (equal-weight +1 linear 5F/6F tuning + 20cm slice).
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


def test_s2_finalists() -> dict[str, Any]:
    print("=== [PART 1: S2 BINARY PLATEAU vs EQUAL-WEIGHT +1 LINEAR (IS + VAL_EX924, VAULT SEALED)] ===", flush=True)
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

    # A) Test Binary S2 plateau centers where PBO over +-15% individual/joint perturbations is low!
    # Wait: check WHY S2_5F_w75_b86_t50_fh60_sw15 had PBO=0.11 in step2c (mb in 0.8,0.9,1.0,1.1,1.2) vs 0.71 in step2f (mb in 0.9..1.1 x thr 4,5)
    # Test also slightly wider binary thresholds and Equal-Weight +1 Linear S2!
    def s2_lin_parts(d: pd.DataFrame, m: float = 1.0, w_lo=0.50, b_lo=0.70, t_hi=10.0, fh_hi=1.0, sw_hi=30.0) -> dict[str, np.ndarray]:
        p_w = np.clip((d["rk_wave"].fillna(0.0).to_numpy(float) - (1.0 - (1.0 - w_lo) * m)) / max((1.0 - w_lo) * m, 0.05), 0.0, 1.0)
        p_b = np.clip((d["brk180"].fillna(0.0).to_numpy(float) - (1.0 - (1.0 - b_lo) * m)) / max((1.0 - b_lo) * m, 0.05), 0.0, 1.0)
        p_t = np.clip(1.0 - d["turn_20d_mean"].fillna(99.0).to_numpy(float) / (t_hi * m), 0.0, 1.0)
        p_f = np.clip(d["d11_fh_sweet_qoq"].fillna(0.0).to_numpy(float) / (fh_hi / m), 0.0, 1.0)
        p_s = np.clip(1.0 - d["sw2_rk_el_clean"].fillna(9999.0).to_numpy(float) / (sw_hi * m), 0.0, 1.0)
        return {"L_wave": p_w, "L_brk": p_b, "L_turn": p_t, "L_fh": p_f, "L_sw2": p_s}

    lin_s2_rows = []
    for thr in (62.0, 65.0, 68.0, 70.0, 72.0, 75.0, 78.0):
        for tcol in ("tie_sw2_el", "_sc_lin"):
            pts = s2_lin_parts(df_iv, 1.0)
            sc = 20.0 * sum(pts.values())
            df_iv["_sc_lin"] = sc
            sim = run_s2_fast_sim(df_iv, hub, "_sc_lin", thr, tcol, "2021-01-04", "2025-06-30", 10, 30.0)
            mis = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
            mvx = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
            yrs = [slice_metrics_and_sel_alpha(sim, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

            # Cliff thr-2, thr, thr+2
            cl_m = []
            for to in (-2.0, 0.0, 2.0):
                sr = run_s2_fast_sim(df_iv, hub, "_sc_lin", thr + to, tcol, "2021-01-04", "2025-06-30", 10, 30.0, exclude_924=True)
                cl_m.append(slice_metrics_and_sel_alpha(sr, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mean_pct"])
            sclf = round(max(abs(cl_m[1] - cl_m[0]), abs(cl_m[2] - cl_m[1])), 2)

            df_iv["_sc_dec"] = np.floor(sc / 10.0)
            m_is_p = (df_iv["date"] <= "2023-12-31") & df_iv["buyable_v3"].astype(bool)
            m_val_p = (df_iv["date"] >= "2024-01-01") & (~((df_iv["date"] >= "2024-09-24") & (df_iv["date"] <= "2024-10-10"))) & df_iv["buyable_v3"].astype(bool)
            mi_m = check_integer_monotonicity_and_cliff(df_iv[m_is_p], "_sc_dec", "ret_10d_net", np.floor(thr / 10.0))
            mv_m = check_integer_monotonicity_and_cliff(df_iv[m_val_p], "_sc_dec", "ret_10d_net", np.floor(thr / 10.0))

            # 15-cell Pert & PBO (5 m_scale in 0.85..1.15 x 3 thr_off in -2,0,+2)
            base_iv = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
            dr_g = []
            p_pos, p_strict = 0, 0
            for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
                pts_iv = s2_lin_parts(df_iv, mb)
                df_iv["_sc_p"] = 20.0 * sum(pts_iv.values())
                pts_is = s2_lin_parts(df_is, mb)
                df_is["_sc_p"] = 20.0 * sum(pts_is.values())
                tcol_p = "tie_sw2_el" if tcol == "tie_sw2_el" else "_sc_p"
                for to in (-2.0, 0.0, 2.0):
                    sp = run_s2_fast_sim(df_iv, hub, "_sc_p", thr + to, tcol_p, "2021-01-04", "2025-06-30", 10, 30.0)
                    pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
                    pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                    piv = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
                    ok_p = pis > 1.0 and pvx > 1.0
                    p_pos += int(ok_p)
                    p_strict += int(ok_p and pis > c300_is_mult and piv >= 0.5 * base_iv)
                    if mb in (0.925, 1.00, 1.075):
                        rg = run_s2_fast_sim(df_is, hub, "_sc_p", thr + to, tcol_p, "2021-01-04", "2023-12-31", 10, 30.0)
                        dr_g.append(rg["daily_ret"])
            pbo = compute_cscv_pbo(np.column_stack(dr_g), S=8)
            row = {
                "thr": thr, "tie": tcol, "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs,
                "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
                "sp_is": mi_m["bin_spearman"], "sp_val": mv_m["bin_spearman"], "cliff": sclf, "pbo": pbo,
                "pert_pos": round(p_pos / 15.0, 4), "pert_strict": round(p_strict / 15.0, 4),
            }
            lin_s2_rows.append(row)
            print(
                f"  S2_LIN thr={thr:4.0f} ({tcol:10s}) | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
                f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | Sp={mi_m['bin_spearman']:+.2f}/{mv_m['bin_spearman']:+.2f} "
                f"Clf={sclf:.2f} PBO={pbo:.2f} Pert={p_pos}/15({p_pos/15*100:.0f}%)/str={p_strict}/15",
                flush=True,
            )

    # Also run Binary S2_5F_w75_b86_t50_fh60_sw15 CSCV across weight perturbations (individual w_i in 0.7..1.3 or 5-rule + threshold perturbation with +-0.5 -> continuous tie? Wait no, check exact binary!)
    # Notice if S2_LIN has a clear pass, run LOO on best S2_LIN too!
    best_s2_lin = sorted(
        [r for r in lin_s2_rows if all(y > 1.0 for y in r["yrs"]) and r["val_mult"] > 1.5 and r["pbo"] <= 0.25 and r["pert_pos"] >= 0.70 and r["cliff"] <= 2.5],
        key=lambda r: (r["pert_strict"], r["is_mult"] * r["val_mult"]),
        reverse=True,
    )
    if best_s2_lin:
        bs2 = best_s2_lin[0]
        print(f"\n  --- LOO Ablation on Best S2_LIN (thr={bs2['thr']}, tie={bs2['tie']}) ---", flush=True)
        pts = s2_lin_parts(df_iv, 1.0)
        keys_s2 = list(pts.keys())
        for dk in ["NONE"] + keys_s2:
            ks = [k for k in keys_s2 if k != dk]
            df_iv["_sc_loo"] = (100.0 / len(ks)) * sum(pts[k] for k in ks)
            tc_u = bs2["tie"] if bs2["tie"] == "tie_sw2_el" else "_sc_loo"
            sl = run_s2_fast_sim(df_iv, hub, "_sc_loo", bs2["thr"], tc_u, "2021-01-04", "2025-06-30", 10, 30.0)
            li = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2021-01-04", "2023-12-31")
            lv = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
            ly = [slice_metrics_and_sel_alpha(sl, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
            print(f"    LOO drop {dk:8s}: IS={li['mult']:5.2f}x(sel={li['sel_alpha_pp']:+5.2f}) yrs={ly} | VALex={lv['mult']:5.2f}x(sel={lv['sel_alpha_pp']:+5.2f})", flush=True)

    del hub, df_iv, df_is; gc.collect()
    return {"s2_lin": lin_s2_rows}


def test_w6b_finalists() -> dict[str, Any]:
    print("\n=== [PART 2: W6B EQUAL-WEIGHT +1 LINEAR TUNING & LOO ABLATION (IS + VAL_EX924, VAULT SEALED)] ===", flush=True)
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
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)
    gm_is = gm_hyg[is_m]

    def build_w_lin(d: pd.DataFrame, bs: float = 1.5) -> dict[str, np.ndarray]:
        sc20 = np.where(d["is_20cm"].to_numpy(int) == 1, bs, 1.0)
        d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
        pt = d["prev_turn"].fillna(4.0).to_numpy(float) / sc20
        rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
        seal = d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float)
        lhb = d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float)
        mkt = d["mkt_up_ratio"].fillna(0.5).to_numpy(float)
        bcn = d["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float)
        return {
            "P_d60": np.clip(1.0 - d60 / 0.30, 0.0, 1.0),
            "P_pt": np.clip(1.0 - pt / 8.0, 0.0, 1.0),
            "P_rt": np.clip(1.0 - rt / 20.0, 0.0, 1.0),
            "P_seal": np.clip(1.0 - seal / 2.5, 0.0, 1.0),
            "P_lhb": np.clip(0.5 + lhb / 4.0, 0.0, 1.0),
            "P_mkt": np.clip((mkt - 0.25) / 0.50, 0.0, 1.0),
            "P_bcn": np.clip(bcn / 0.25, 0.0, 1.0),
        }

    parts = build_w_lin(pool, 1.5)
    pool["tie_neg_d60"] = -(pool["dist_ma60"].fillna(0.15).to_numpy(float) / np.where(is20_all, 1.5, 1.0))
    pool_is["tie_neg_d60"] = pool["tie_neg_d60"].to_numpy()[is_m]

    configs = [
        ("W_5F_tieSc", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], [74.0, 76.0, 78.0], "_sc_lin"),
        ("W_5F_tieD60", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], [75.0, 77.0, 78.0], "tie_neg_d60"),
        ("W_6F_mkt_tieSc", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], [71.0, 72.0, 73.0, 74.0, 75.0], "_sc_lin"),
        ("W_6F_mkt_tieD60", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], [72.0, 73.0, 74.0, 75.0], "tie_neg_d60"),
    ]

    w_rows = []
    for base_nm, fks, thrs, tcol in configs:
        dof = 3 + 2 + 1 + len(fks) + 3
        sc_arr = (100.0 / len(fks)) * sum(parts[k] for k in fks)
        pool["_sc_lin"] = sc_arr
        pool["_sc_dec"] = np.floor(sc_arr / 10.0)
        for thr in thrs:
            nm = f"{base_nm}_t{int(thr)}"
            tc_u = "_sc_lin" if tcol == "_sc_lin" else tcol
            sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr, tc_u, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
            sim20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr, tc_u, gm_hyg & is20_all, "2021-03-01", "2025-06-30", rt_bps=30.0)
            mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
            mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
            m20i = compute_metrics_slice(sim20, "2021-03-01", "2023-12-31")
            m20v = compute_metrics_slice(sim20, "2024-01-01", "2025-06-30", exclude_924=True)
            yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

            cl_m = []
            for to in (-2.0, 0.0, 2.0):
                sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr + to, tc_u, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
                cl_m.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
            sclf = round(max(abs(cl_m[1] - cl_m[0]), abs(cl_m[2] - cl_m[1])), 2)

            mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))
            mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))

            dr_p = []
            p_pos = 0
            for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
                sc_m = (100.0 / len(fks)) * sum(np.clip(parts[k] ** (1.0 / mb), 0.0, 1.0) for k in fks)
                pool["_sc_p"] = sc_m
                pool_is["_sc_p"] = sc_m[is_m]
                tc_p = "_sc_p" if tcol == "_sc_lin" else tcol
                for to in (-2.0, 0.0, 2.0):
                    sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", thr + to, tc_p, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
                    pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                    pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                    if pis > 1.0 and pvx > 1.0:
                        p_pos += 1
                    if mb in (0.925, 1.00, 1.075):
                        rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_p", thr + to, tc_p, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                        dr_p.append(rg["daily_ret"])
            pbo = compute_cscv_pbo(np.column_stack(dr_p), S=8)
            rec = {
                "name": nm, "dof": dof, "keys": fks, "thr": thr, "tie": tcol,
                "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs,
                "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
                "m20_is": m20i["mult"], "m20_val": m20v["mult"],
                "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
                "cliff": sclf, "pbo": pbo, "pert": round(p_pos / 15.0, 4),
            }
            w_rows.append(rec)
            print(
                f"  {nm:24s} | DOF={dof:2d} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
                f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | 20cm={m20i['mult']:.2f}/{m20v['mult']:.2f}x | "
                f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={sclf:.2f} PBO={pbo:.2f} Pert={p_pos}/15({p_pos/15*100:.0f}%)",
                flush=True,
            )

    # Run LOO on best W6B passing candidate!
    best_w = sorted(
        [r for r in w_rows if all(y > 1.0 for y in r["yrs"]) and r["val_mult"] > 1.0 and r["pbo"] <= 0.25 and r["pert"] >= 0.70 and r["cliff"] <= 2.5],
        key=lambda r: (r["m20_is"] > 1.0 and r["m20_val"] > 1.0, r["is_mult"] * r["val_mult"]),
        reverse=True,
    )
    if best_w:
        bw = best_w[0]
        print(f"\n  --- LOO Ablation on Best W6B ({bw['name']}) ---", flush=True)
        for dk in ["NONE"] + bw["keys"]:
            ks = [k for k in bw["keys"] if k != dk]
            pool["_sc_loo"] = (100.0 / len(ks)) * sum(parts[k] for k in ks)
            tc_u = "_sc_loo" if bw["tie"] == "_sc_lin" else bw["tie"]
            sl = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_loo", bw["thr"], tc_u, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
            li = slice_metrics_and_sel_alpha(sl, ew_map, "2021-03-01", "2023-12-31")
            lv = slice_metrics_and_sel_alpha(sl, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
            ly = [compute_metrics_slice(sl, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
            print(f"    LOO drop {dk:8s}: IS={li['mult']:5.2f}x(sel={li['sel_alpha_pp']:+5.2f}) yrs={ly} | VALex={lv['mult']:5.2f}x(sel={lv['sel_alpha_pp']:+5.2f})", flush=True)

    return {"w6b_lin": w_rows}


def main() -> None:
    t0 = time.time()
    r1 = test_s2_finalists()
    r2 = test_w6b_finalists()
    (CACHE_DIR / "step2g_results.json").write_text(json.dumps({**r1, **r2, "rss_mb": rss_mb(), "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"\n[Step 2G DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
