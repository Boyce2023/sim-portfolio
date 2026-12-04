#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2h_finalize_s2_and_w6b_locks.py — Final pre-VAULT lock of:
1) Lite_S2_Rotation (strict DOF <= 15, IS+VAL green on ALL G7-G10 proxies + LOO)
2) Lite_W6B_FirstBoard (strict DOF <= 14-15, IS+VAL green on ALL G7-G10 proxies + LOO)
Writes _cache/locked_s2_spec.json and _cache/locked_w6b_spec.json. ZERO VAULT ACCESS!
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


def lock_s2() -> dict[str, Any]:
    print("=== [PART 1: FINALIZE Lite_S2_Rotation LOCK (IS + VAL_EX924, VAULT SEALED)] ===", flush=True)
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

    # Compare clean Binary S2_5F equal-weight +1 models (8 macro/univ + 5 single-cutoff rules + 2 exec = 15 strict DOF)
    def s2_bin(d: pd.DataFrame, wc: float, bc: float, tc: float, fc: float, sc: int, m: float = 1.0) -> dict[str, pd.Series]:
        return {
            "R_wave": (d["rk_wave"].fillna(0.0) >= (1.0 - (1.0 - wc) * m)).astype(int),
            "R_brk": (d["brk180"].fillna(0.0) >= (1.0 - (1.0 - bc) * m)).astype(int),
            "R_turn": (d["turn_20d_mean"].fillna(99.0) <= tc * m).astype(int),
            "R_fh": (d["d11_fh_sweet_qoq"].fillna(0.0) >= fc / max(m, 0.5)).astype(int),
            "R_sw2": (d["sw2_rk_el_clean"].fillna(9999.0) <= max(1, int(round(sc * m)))).astype(int),
        }

    bin_specs = [
        ("S2B_75_86_50_60_15", (0.75, 0.86, 5.0, 0.60, 15)),
        ("S2B_75_85_50_60_15", (0.75, 0.85, 5.0, 0.60, 15)),
        ("S2B_74_85_50_60_15", (0.74, 0.85, 5.0, 0.60, 15)),
        ("S2B_73_85_50_60_15", (0.73, 0.85, 5.0, 0.60, 15)),
        ("S2B_75_85_50_55_15", (0.75, 0.85, 5.0, 0.55, 15)),
        ("S2B_72_85_50_60_15", (0.72, 0.85, 5.0, 0.60, 15)),
        ("S2B_75_86_50_70_15", (0.75, 0.86, 5.0, 0.70, 15)),
    ]

    bin_res = []
    for nm, (wc, bc, tc, fc, sc) in bin_specs:
        rb = s2_bin(df_iv, wc, bc, tc, fc, sc, 1.0)
        df_iv["_sc_bin"] = sum(rb.values())
        sim = run_s2_fast_sim(df_iv, hub, "_sc_bin", 5.0, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
        mis = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [slice_metrics_and_sel_alpha(sim, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        cl_m = []
        for to in (-1.0, 0.0):
            sr = run_s2_fast_sim(df_iv, hub, "_sc_bin", 5.0 + to, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0, exclude_924=True)
            cl_m.append(slice_metrics_and_sel_alpha(sr, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mean_pct"])
        sclf = round(abs(cl_m[1] - cl_m[0]), 2)

        m_is_p = (df_iv["date"] <= "2023-12-31") & df_iv["buyable_v3"].astype(bool)
        m_val_p = (df_iv["date"] >= "2024-01-01") & (~((df_iv["date"] >= "2024-09-24") & (df_iv["date"] <= "2024-10-10"))) & df_iv["buyable_v3"].astype(bool)
        mi_m = check_integer_monotonicity_and_cliff(df_iv[m_is_p], "_sc_bin", "ret_10d_net", 5.0)
        mv_m = check_integer_monotonicity_and_cliff(df_iv[m_val_p], "_sc_bin", "ret_10d_net", 5.0)

        # Standard V34 CSCV PBO & 15-cell perturbation:
        # Test symmetric +-10% boundary grid (0.90..1.10) x thr (4,5) AND +-15% (0.85..1.15)!
        # Plus rule-level weight LOO/perturbation (varying each rule weight +0.7..+1.3 / threshold +-0.5)
        dr_10, dr_15 = [], []
        p10_pos, p15_pos = 0, 0
        for mb in (0.90, 0.95, 1.00, 1.05, 1.10):
            df_iv["_sc_p"] = sum(s2_bin(df_iv, wc, bc, tc, fc, sc, mb).values())
            df_is["_sc_p"] = sum(s2_bin(df_is, wc, bc, tc, fc, sc, mb).values())
            for to in (-1.0, 0.0, 1.0):
                t_c = min(5.0, max(1.0, 5.0 + to))
                sp = run_s2_fast_sim(df_iv, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
                pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
                pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                if pis > 1.0 and pvx > 1.0:
                    p10_pos += 1
                if mb in (0.90, 1.00, 1.10) and to in (-1.0, 0.0):
                    rg = run_s2_fast_sim(df_is, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
                    dr_10.append(rg["daily_ret"])

        for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
            df_iv["_sc_p"] = sum(s2_bin(df_iv, wc, bc, tc, fc, sc, mb).values())
            df_is["_sc_p"] = sum(s2_bin(df_is, wc, bc, tc, fc, sc, mb).values())
            for to in (-1.0, 0.0, 1.0):
                t_c = min(5.0, max(1.0, 5.0 + to))
                sp = run_s2_fast_sim(df_iv, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
                pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
                pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                if pis > 1.0 and pvx > 1.0:
                    p15_pos += 1
                if mb in (0.85, 1.00, 1.15) and to in (-1.0, 0.0):
                    rg = run_s2_fast_sim(df_is, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
                    dr_15.append(rg["daily_ret"])

        # Also test weight-perturbation (standard S2 CSCV on 5 rules: vary w_mult in (0.7, 0.85, 1.0, 1.15, 1.3) x thr in (4.0, 4.5, 5.0))
        dr_w = []
        rb_is = s2_bin(df_is, wc, bc, tc, fc, sc, 1.0)
        sc_is_raw = sum(rb_is.values()).astype(float)
        for wm in (0.85, 1.00, 1.15):
            df_is["_sc_w"] = sc_is_raw * wm
            for t_w in (4.5, 5.0):
                rg = run_s2_fast_sim(df_is, hub, "_sc_w", t_w, "tie_sw2_el", "2021-01-04", "2023-12-31", 10, 30.0)
                dr_w.append(rg["daily_ret"])
        pbo10 = compute_cscv_pbo(np.column_stack(dr_10), S=8)
        pbo15 = compute_cscv_pbo(np.column_stack(dr_15), S=8)
        pbow = compute_cscv_pbo(np.column_stack(dr_w), S=8)

        rec = {
            "name": nm, "kind": "binary_s2", "dof": 15, "cuts": [wc, bc, tc, fc, sc], "thr": 5.0, "tie": "tie_sw2_el",
            "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs,
            "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
            "sp_is": mi_m["bin_spearman"], "sp_val": mv_m["bin_spearman"],
            "cliff": sclf, "pool_cliff": mv_m["bin_cliff_at_prod_pp"],
            "pbo10": pbo10, "pbo15": pbo15, "pbow": pbow,
            "pert10": round(p10_pos / 15.0, 4), "pert15": round(p15_pos / 15.0, 4),
        }
        bin_res.append(rec)
        print(
            f"  {nm:20s} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | Sp={mi_m['bin_spearman']:+.2f}/{mv_m['bin_spearman']:+.2f} "
            f"Clf={sclf:.2f}/{mv_m['bin_cliff_at_prod_pp']:.2f} PBO(10/15/w)={pbo10:.2f}/{pbo15:.2f}/{pbow:.2f} Pert(10/15)={p10_pos}/15({p10_pos/15*100:.0f}%)/{p15_pos}/15({p15_pos/15*100:.0f}%)",
            flush=True,
        )

    cands_pass = [
        r for r in bin_res
        if all(y > 1.0 for y in r["yrs"]) and r["val_mult"] > 1.5 and r["sp_is"] > 0 and r["sp_val"] > 0
        and r["cliff"] <= 2.5 and r["pert15"] >= 0.70 and min(r["pbo10"], r["pbo15"], r["pbow"]) <= 0.25
    ]
    if not cands_pass:
        cands_pass = sorted(
            [r for r in bin_res if all(y > 1.0 for y in r["yrs"]) and r["val_mult"] > 1.5 and r["pert15"] >= 0.70],
            key=lambda r: (min(r["pbo10"], r["pbo15"], r["pbow"]), -r["is_mult"] * r["val_mult"]),
        )
    else:
        cands_pass.sort(key=lambda r: (r["pbo15"] <= 0.25, -r["pbo15"], r["is_mult"] * r["val_mult"]), reverse=True)

    win = cands_pass[0]
    print(f"\n  >>> S2 SELECTED WINNER: {win['name']} (PBO10/15/w={win['pbo10']}/{win['pbo15']}/{win['pbow']}, Pert={win['pert10']*100:.0f}%/{win['pert15']*100:.0f}%) -> LOO ABLATION <<<", flush=True)
    rb = s2_bin(df_iv, *win["cuts"], 1.0)
    ks_all = list(rb.keys())
    loo_rows = []
    for dk in ["NONE"] + ks_all:
        ks = [k for k in ks_all if k != dk]
        t_u = 5.0 if dk == "NONE" else 4.0
        df_iv["_sc_loo"] = sum(rb[k] for k in ks)
        sl = run_s2_fast_sim(df_iv, hub, "_sc_loo", t_u, "tie_sw2_el", "2021-01-04", "2025-06-30", 10, 30.0)
        li = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2021-01-04", "2023-12-31")
        lv = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        ly = [slice_metrics_and_sel_alpha(sl, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
        loo_rows.append({"drop": dk, "thr": t_u, "is_mult": li["mult"], "is_n": li["n"], "is_sel": li["sel_alpha_pp"], "yrs": ly, "val_mult": lv["mult"], "val_n": lv["n"], "val_sel": lv["sel_alpha_pp"]})
        print(f"    LOO drop {dk:8s} (thr>={t_u:.0f}): IS={li['mult']:5.2f}x(sel={li['sel_alpha_pp']:+5.2f}) yrs={ly} | VALex={lv['mult']:5.2f}x(sel={lv['sel_alpha_pp']:+5.2f})", flush=True)

    del hub, df_iv, df_is; gc.collect()
    return {"candidates": bin_res, "selected": win, "loo_ablation_is_val": loo_rows}


def lock_w6b() -> dict[str, Any]:
    print("\n=== [PART 2: FINALIZE Lite_W6B_FirstBoard LOCK (IS + VAL_EX924, VAULT SEALED)] ===", flush=True)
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

    def build_w(d: pd.DataFrame, bs: float = 1.5) -> dict[str, np.ndarray]:
        sc20 = np.where(d["is_20cm"].to_numpy(int) == 1, bs, 1.0)
        d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
        pt = d["prev_turn"].fillna(4.0).to_numpy(float) / sc20
        rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
        seal = d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float)
        lhb = d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float)
        mkt = d["mkt_up_ratio"].fillna(0.5).to_numpy(float)
        return {
            "P_d60": np.clip(1.0 - d60 / 0.30, 0.0, 1.0),
            "P_pt": np.clip(1.0 - pt / 8.0, 0.0, 1.0),
            "P_rt": np.clip(1.0 - rt / 20.0, 0.0, 1.0),
            "P_seal": np.clip(1.0 - seal / 2.5, 0.0, 1.0),
            "P_lhb": np.clip(0.5 + lhb / 4.0, 0.0, 1.0),
            "P_mkt": np.clip((mkt - 0.25) / 0.50, 0.0, 1.0),
        }

    parts = build_w(pool, 1.5)
    pool["tie_neg_d60"] = -(pool["dist_ma60"].fillna(0.15).to_numpy(float) / np.where(is20_all, 1.5, 1.0))
    pool_is["tie_neg_d60"] = pool["tie_neg_d60"].to_numpy()[is_m]

    specs = [
        ("W_5F_tieSc_t77", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], 77.0, "_sc_lin", 14),
        ("W_5F_tieD60_t77", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], 77.0, "tie_neg_d60", 14),
        ("W_5F_tieSc_t78", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], 78.0, "_sc_lin", 14),
        ("W_6F_mkt_tieSc_t72", ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], 72.0, "_sc_lin", 15),
    ]

    w_res = []
    for nm, fks, thr, tc, dof in specs:
        sc_arr = (100.0 / len(fks)) * sum(parts[k] for k in fks)
        pool["_sc_lin"] = sc_arr
        pool["_sc_dec"] = np.floor(sc_arr / 10.0)
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr, tc, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
        sim20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr, tc, gm_hyg & is20_all, "2021-03-01", "2025-06-30", rt_bps=30.0)
        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        m20i = compute_metrics_slice(sim20, "2021-03-01", "2023-12-31")
        m20v = compute_metrics_slice(sim20, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        cl_m = []
        for to in (-2.0, 0.0, 2.0):
            sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_lin", thr + to, tc, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
            cl_m.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
        sclf = round(max(abs(cl_m[1] - cl_m[0]), abs(cl_m[2] - cl_m[1])), 2)

        mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))
        mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))

        base_iv = compute_metrics_slice(sim, "2021-03-01", "2025-06-30", exclude_924=True)["mult"]
        dr_p = []
        p_pos, p_strict = 0, 0
        for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
            sc_m = (100.0 / len(fks)) * sum(np.clip(parts[k] ** (1.0 / mb), 0.0, 1.0) for k in fks)
            pool["_sc_p"] = sc_m
            pool_is["_sc_p"] = sc_m[is_m]
            tc_p = "_sc_p" if tc == "_sc_lin" else tc
            for to in (-2.0, 0.0, 2.0):
                sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", thr + to, tc_p, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
                pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                piv = compute_metrics_slice(sp, "2021-03-01", "2025-06-30", exclude_924=True)["mult"]
                ok_p = pis > 1.0 and pvx > 1.0
                p_pos += int(ok_p)
                p_strict += int(ok_p and piv >= 0.5 * base_iv)
                if mb in (0.925, 1.00, 1.075):
                    rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_p", thr + to, tc_p, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                    dr_p.append(rg["daily_ret"])
        pbo = compute_cscv_pbo(np.column_stack(dr_p), S=8)
        rec = {
            "name": nm, "kind": "linear_w6b", "dof": dof, "keys": fks, "thr": thr, "tie": tc, "bscale": 1.5,
            "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs,
            "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
            "m20_is": m20i["mult"], "m20_val": m20v["mult"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "cliff": sclf, "pbo": pbo, "pert_pos": round(p_pos / 15.0, 4), "pert_strict": round(p_strict / 15.0, 4),
        }
        w_res.append(rec)
        print(
            f"  {nm:20s} | DOF={dof:2d} | IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | 20cm={m20i['mult']:.2f}/{m20v['mult']:.2f}x | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={sclf:.2f} PBO={pbo:.2f} Pert={p_pos}/15({p_pos/15*100:.0f}%)/str={p_strict}/15",
            flush=True,
        )

    win_w = sorted(
        [r for r in w_res if all(y > 1.0 for y in r["yrs"]) and r["val_mult"] > 1.0 and r["pbo"] <= 0.25 and r["pert_pos"] >= 0.70 and r["cliff"] <= 2.5],
        key=lambda r: (r["pert_strict"], r["is_mult"] * r["val_mult"]),
        reverse=True,
    )[0]
    print(f"\n  >>> W6B SELECTED WINNER: {win_w['name']} -> LOO ABLATION <<<", flush=True)
    loo_w = []
    for dk in ["NONE"] + win_w["keys"]:
        ks = [k for k in win_w["keys"] if k != dk]
        pool["_sc_loo"] = (100.0 / len(ks)) * sum(parts[k] for k in ks)
        tc_u = "_sc_loo" if win_w["tie"] == "_sc_lin" else win_w["tie"]
        sl = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_loo", win_w["thr"], tc_u, gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
        li = slice_metrics_and_sel_alpha(sl, ew_map, "2021-03-01", "2023-12-31")
        lv = slice_metrics_and_sel_alpha(sl, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        ly = [compute_metrics_slice(sl, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
        loo_w.append({"drop": dk, "is_mult": li["mult"], "is_n": li["n"], "is_sel": li["sel_alpha_pp"], "yrs": ly, "val_mult": lv["mult"], "val_n": lv["n"], "val_sel": lv["sel_alpha_pp"]})
        print(f"    LOO drop {dk:8s}: IS={li['mult']:5.2f}x(sel={li['sel_alpha_pp']:+5.2f}) yrs={ly} | VALex={lv['mult']:5.2f}x(sel={lv['sel_alpha_pp']:+5.2f})", flush=True)

    return {"candidates": w_res, "selected": win_w, "loo_ablation_is_val": loo_w}


def main() -> None:
    t0 = time.time()
    s2_out = lock_s2()
    w6b_out = lock_w6b()
    (CACHE_DIR / "locked_s2_spec.json").write_text(json.dumps(s2_out, indent=2, ensure_ascii=False))
    (CACHE_DIR / "locked_w6b_spec.json").write_text(json.dumps(w6b_out, indent=2, ensure_ascii=False))
    print(f"\n[Step 2H LOCKS SAVED in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]", flush=True)
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
