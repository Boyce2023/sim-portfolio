#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage23_is_explore.py — STRICTLY IS (2021-2023) Stage 2 Matrix PK & Stage 3 Factor Scan.
ZERO OOS / PRE peeking: slices data strictly to 2021-01-01..2023-12-31 for all return evaluations!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, load_hub
from _wave2_exits import WAVE2_EXITS, build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def run_is_matrix_pk(df_is: pd.DataFrame, d: dict[str, Any], sh: dict[str, Any]) -> pd.DataFrame:
    dates, csi = d["dates"], d["csi300_c"]

    # Define monster tiers to test in IS
    tiers = [
        ("ALL_MONSTER_UNION", pd.Series(True, index=df_is.index)),
        ("M_HIGH_BOARD", df_is["m_high_board"] == 1),
        ("M_TREND_MONSTER", df_is["m_trend_monster"] == 1),
        ("M_TREND_70", (df_is["m_trend_monster"] == 1) & (df_is["wave_gain"] >= 0.70)),
        ("M_BIG_CAPACITY", df_is["m_big_capacity"] == 1),
        ("M_LEADER_PLATE", df_is["m_leader_plate"] == 1),
        ("M_MULTI_TIER>=2", df_is["m_tier_cnt"] >= 2),
    ]

    # Define buy points to test (with strictly matched veto & buy_ti & baseline friction)
    buypoints = [
        ("B1_MA_HOLD_EOD", (df_is["b1_eod"] == 1) & (df_is["veto_eod"] == 0), "eod", 30),
        ("B1_MA5_EOD", (df_is["b1_eod"] == 1) & (df_is["b1_ma5"] == 1) & (df_is["veto_eod"] == 0), "eod", 30),
        ("B1_MA10_EOD", (df_is["b1_eod"] == 1) & (df_is["b1_ma10"] == 1) & (df_is["veto_eod"] == 0), "eod", 30),
        ("B1_MA_HOLD_T1O", (df_is["b1_t1"] == 1) & (df_is["veto_t1"] == 0) & (df_is["gap_t1"].between(-0.05, 0.02)), "t1o", 80),
        ("B2_RECLAIM_MA5_EOD", (df_is["b2_eod"] == 1) & (df_is["veto_eod"] == 0), "eod", 30),
        ("B3_ZT_T1O_DIV", (df_is["b3_zt_t1"] == 1) & (df_is["veto_t1"] == 0) & (df_is["gap_t1"].between(-0.05, 0.03)), "t1o", 80),
        ("B3_ZT_T1O_ALL", (df_is["b3_zt_t1"] == 1) & (df_is["veto_t1"] == 0) & (df_is["gap_t1"].between(-0.06, 0.06)), "t1o", 80),
        ("B4_PRESS_ABN_EOD", (df_is["b4_eod"] == 1) & (df_is["veto_eod"] == 0), "eod", 30),
        ("B5_BIGCAP_DIP_EOD", (df_is["b5_eod"] == 1) & (df_is["veto_eod"] == 0), "eod", 30),
        ("B5_BIGCAP_DIP_T1O", (df_is["b5_t1"] == 1) & (df_is["veto_t1"] == 0), "t1o", 80),
    ]

    rows = []
    for tname, tmask in tiers:
        for bname, bmask, pfx, base_bps in buypoints:
            if tname != "ALL_MONSTER_UNION" and bname.startswith("B5_") and tname not in ("M_BIG_CAPACITY", "M_MULTI_TIER>=2"):
                continue
            sub = df_is[tmask & bmask].copy()
            if len(sub) < 15:
                continue
            sub["buy_ti"] = sub["ti"] if pfx == "eod" else sub["t1"]
            sub["rank_tmp"] = sub["wave_gain"] * 10.0 + sub["amt_t_yi"] * 0.01
            med_amt = float(sub["amt_t_yi"].median())
            for exm in WAVE2_EXITS:
                ret_c = f"{pfx}_{exm}_ret"
                ex_c = f"{pfx}_{exm}_ex"
                res = eval_d15_v2(sub, ret_c, ex_c, "rank_tmp", dates, csi, sh, costs_bps=(base_bps, 50, 100), periods=IS_PERIOD)
                w = res["IS_21_23"]
                if w.get("days", 0) == 0:
                    continue
                cb = w["costs"][f"{base_bps}bps"]
                c100 = w["costs"]["100bps"]
                rows.append({
                    "tier": tname, "buypoint": bname, "exit": exm, "pfx": pfx, "base_bps": base_bps,
                    "n_cand": len(sub), "med_amt_yi": round(med_amt, 2),
                    "ew_days": cb["ew_days"], "ew_mean": cb["ew_mean_pct"], "ew_wr": cb["ew_wr_pct"],
                    "ew_plr": cb["ew_plr"], "ew_mult": cb["ew_mult"], "ew_ex3": cb["ew_ex3_mult"],
                    "s1_n": cb["s1"]["n"], "s1_mean": cb["s1"]["mean_pct"], "s1_wr": cb["s1"]["wr_pct"],
                    "s1_plr": cb["s1"]["plr"], "s1_mult": cb["s1"]["mult"], "s1_ex3": cb["s1"]["ex3_mult"],
                    "s1_mdd": cb["s1"]["mdd_pct"], "s1_hold": cb["s1"]["avg_hold"],
                    "s2_n": cb["s2"]["n"], "s2_mult": cb["s2"]["mult"], "s2_ex3": cb["s2"]["ex3_mult"],
                    "s1_100_mult": c100["s1"]["mult"], "ew_100_mult": c100["ew_mult"],
                })
    res_df = pd.DataFrame(rows)
    return res_df


def run_is_factor_scan(df_is: pd.DataFrame) -> dict[str, Any]:
    """Scan structural, LHB/youzi, sector/heat, press-abn & anti-overheat factors strictly in IS (2021-2023)."""
    df_is = df_is.copy()
    df_is["hr10_released"] = df_is["hr10_t"] - df_is["min_hr10_wave"]
    df_is["lhb_has_famous"] = (df_is["lhb_fam_cnt_eod"] > 0).astype(float)
    df_is["lhb_has_cap_in"] = (df_is["lhb_cap_pre_eod"] > 0).astype(float)
    df_is["lhb_has_org_in"] = (df_is["lhb_org_pre_eod"] > 0).astype(float)
    df_is["lhb_t_has_cap"] = (df_is["lhb_cap_incl_t"] > 0).astype(float)
    df_is["lhb_t_has_org"] = (df_is["lhb_org_incl_t"] > 0).astype(float)
    df_is["sw2_hot_top5"] = (np.minimum(np.minimum(df_is["sw2_rk_r5"], df_is["sw2_rk_r10"]), df_is["sw2_rk_zt5"]) <= 5).astype(float)
    df_is["kpl_hot_top5"] = (df_is["kpl_top_rk_t"] <= 5).astype(float)
    df_is["pull_zero_dt"] = (df_is["pull_dt_cnt"] == 0).astype(float)
    df_is["no_top_vol_yin"] = (df_is["top_vol_yin"] == 0).astype(float)

    num_factors = [
        # LHB & Youzi (pre-EOD strictly <= T-1)
        "lhb_cap_pre_eod", "lhb_org_pre_eod", "lhb_all_pre_eod", "lhb_fam_cnt_eod",
        "lhb_lhasa_max_eod", "lhb_hhi_max_eod", "lhb_days_eod", "lhb_reflow_eod",
        "lhb_has_famous", "lhb_has_cap_in", "lhb_has_org_in",
        # Sector & Flash Heat
        "sw2_r5_t", "sw2_ex5_t", "sw2_ex3_t", "sw2_pull_ex", "sw2_zt_3d", "sw2_zt_5d",
        "sw2_rk_r5", "sw2_rk_zt5", "sw2_hot_top5", "kpl_cnt_t", "kpl_top_rk_t",
        "fh_heat_z60", "fh_mainline_z", "fh_ir_z60", "fh_inst_lead", "fh_lead_minus_ret", "fh_top3_streak20",
        # Wave & Chip & Press-Abn Structure
        "w_days", "wave_gain", "max_streak_pk", "zt_cnt_20_pk", "is_top_space", "is_abs_top_space",
        "wave_peak_amt_yi", "wave_avg_amt5_yi", "wave_min_amt_rank", "amt_t_yi", "amt_rank_t", "float_mv_yi", "turn_pct_t",
        "pull_dd_pct", "retrace_fib", "rebound_vs_pk", "pull_dt_cnt", "pull_zero_dt",
        "vol_ratio_pk", "pull_min_vol_ratio", "amp_ratio", "amp_t", "ma_bull_align", "ma10_slope_5d",
        "dist_ma5_t", "dist_ma10_t", "dist_ma20_t", "ret1_t", "clv_t", "lsh_t", "ush_t",
        "hr10_t", "hr30_t", "min_hr10_wave", "hr10_released", "pk_min_seal_min", "pk_tot_open_cnt",
        # Anti-overheat & Market Regime
        "top_vol_yin", "no_top_vol_yin", "pos20_t", "pos60_t",
        "mkt_zt_tot_t", "mkt_dt_tot_t", "mkt_max_str_t", "mkt_ew_ret_t", "csi300_r5_t",
    ]

    targets = [
        ("B1_EOD_MA10TRAIL", (df_is["b1_eod"] == 1) & (df_is["veto_eod"] == 0), "eod_X_MA10_TRAIL_ret"),
        ("B2_EOD_MA10TRAIL", (df_is["b2_eod"] == 1) & (df_is["veto_eod"] == 0), "eod_X_MA10_TRAIL_ret"),
        ("B2_EOD_ASYM", (df_is["b2_eod"] == 1) & (df_is["veto_eod"] == 0), "eod_X_ASYM_WAVE2_ret"),
        ("B4_EOD_MA10TRAIL", (df_is["b4_eod"] == 1) & (df_is["veto_eod"] == 0), "eod_X_MA10_TRAIL_ret"),
        ("B5_EOD_MA10TRAIL", (df_is["b5_eod"] == 1) & (df_is["veto_eod"] == 0), "eod_X_MA10_TRAIL_ret"),
        ("B3_T1O_ASYM", (df_is["b3_zt_t1"] == 1) & (df_is["veto_t1"] == 0) & (df_is["gap_t1"].between(-0.05, 0.04)), "t1o_X_ASYM_WAVE2_ret"),
    ]

    scan_res: dict[str, list[dict[str, Any]]] = {}
    for label, mask, ret_col in targets:
        sub = df_is[mask].dropna(subset=[ret_col]).copy()
        if len(sub) < 40:
            continue
        extra_cols = ["lhb_cap_incl_t", "lhb_org_incl_t", "lhb_t_lhasa", "lhb_t_hhi", "lhb_t_tot_net", "lhb_t_has_cap", "lhb_t_has_org", "gap_t1"] if "T1O" in label else []
        y = sub[ret_col].to_numpy(float)
        res_list = []
        for col in num_factors + extra_cols:
            if col not in sub.columns:
                continue
            x = sub[col].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 30 or np.std(x[ok]) < 1e-12:
                continue
            rho, pval = spearmanr(x[ok], y[ok])
            if np.isnan(rho):
                continue
            # Top tercile vs bottom tercile (or binary split)
            xv, yv = x[ok], y[ok]
            uniq = np.unique(xv)
            if len(uniq) <= 2:
                hi_m = xv == uniq[-1]
                lo_m = xv == uniq[0]
            else:
                q33, q67 = np.nanpercentile(xv, [33.3, 66.7])
                hi_m = xv >= q67
                lo_m = xv <= q33
                if hi_m.sum() < 10 or lo_m.sum() < 10:
                    med = np.median(xv)
                    hi_m = xv > med
                    lo_m = xv <= med
            hi_mean = float(yv[hi_m].mean() * 100) if hi_m.any() else 0.0
            lo_mean = float(yv[lo_m].mean() * 100) if lo_m.any() else 0.0
            res_list.append({
                "factor": col, "n": int(ok.sum()), "ic": round(float(rho), 4), "p": round(float(pval), 4),
                "hi_mean_pct": round(hi_mean, 2), "lo_mean_pct": round(lo_mean, 2),
                "spread_pct": round(hi_mean - lo_mean, 2),
                "hi_wr_pct": round(float((yv[hi_m] > 0).mean() * 100), 1) if hi_m.any() else 0.0,
                "lo_wr_pct": round(float((yv[lo_m] > 0).mean() * 100), 1) if lo_m.any() else 0.0,
            })
        res_list.sort(key=lambda r: abs(r["ic"]), reverse=True)
        scan_res[label] = res_list[:25]
    return scan_res


if __name__ == "__main__":
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    df = pd.read_parquet(CACHE_DIR / "v2_candidates_10y.parquet")
    # STRICT IS SLICE: 2021-01-01 .. 2023-12-31
    df_is = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    print(f"=== STRICT IS (2021-2023) EXPLORATION: n_rows={len(df_is)} ===")

    pk_df = run_is_matrix_pk(df_is, d, sh)
    pk_df.to_csv(CACHE_DIR / "is_matrix_pk.csv", index=False)
    print("\n--- Top 30 Tier x BuyPoint x Exit in IS (2021-2023) sorted by s1_mult (with n_cand >= 25) ---")
    top_pk = pk_df[pk_df["n_cand"] >= 25].sort_values(["s1_mult", "ew_mean"], ascending=[False, False]).head(30)
    print(top_pk[["tier", "buypoint", "exit", "base_bps", "n_cand", "med_amt_yi", "ew_mean", "ew_wr", "ew_mult", "s1_n", "s1_mean", "s1_wr", "s1_plr", "s1_mult", "s1_ex3", "s1_mdd", "s1_hold", "s1_100_mult"]].to_string(index=False))

    print("\n--- Best Exit Comparison for each BuyPoint (on ALL_MONSTER_UNION or M_BIG_CAPACITY) ---")
    for bp in pk_df["buypoint"].unique():
        sub_bp = pk_df[(pk_df["buypoint"] == bp) & (pk_df["tier"].isin(["ALL_MONSTER_UNION", "M_BIG_CAPACITY"]))]
        if bp.startswith("B5_"):
            sub_bp = sub_bp[sub_bp["tier"] == "M_BIG_CAPACITY"]
        else:
            sub_bp = sub_bp[sub_bp["tier"] == "ALL_MONSTER_UNION"]
        print(f"\n  [{bp}]")
        print(sub_bp[["exit", "n_cand", "med_amt_yi", "ew_mean", "ew_wr", "s1_n", "s1_mult", "s1_ex3", "s1_mdd", "s1_hold", "s1_100_mult"]].to_string(index=False))

    print("\n=== Stage 3 Factor Scan in IS (2021-2023) ===")
    scan = run_is_factor_scan(df_is)
    for lbl, lst in scan.items():
        print(f"\n--- Top 18 Factors for {lbl} ---")
        print(pd.DataFrame(lst[:18]).to_string(index=False))
