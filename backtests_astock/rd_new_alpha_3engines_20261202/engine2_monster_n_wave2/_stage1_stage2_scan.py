#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage1_stage2_scan.py — Stage 1 Prototype PK (10cm 2A/2B vs 20cm 2C) across 7 exit trees,
plus Stage 2 STRICTLY IS-ONLY (2021-2023) 35+ PIT factor atlas scan.
Zero lookahead: PRE (2016-2020) and OOS_ex924 (2024-2026) are NEVER touched for factor selection!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _pit_loader import CACHE_DIR, load_10y_pit_matrix
from _exits import EXIT_NAMES, PERIODS_10Y, eval_d15_series

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"
STAGE1_JSON = CACHE_DIR / "stage1_pk.json"
STAGE2_JSON = CACHE_DIR / "stage2_is_factors.json"


def _eval_variant(df_sub: pd.DataFrame, prefix: str, exit_mode: str, dates: np.ndarray, csi: np.ndarray, topk: int = 999, bps: int = 50) -> dict[str, Any]:
    rcol = f"{prefix}_{exit_mode}_ret"
    ecol = f"{prefix}_{exit_mode}_ex"
    res = eval_d15_series(df_sub, rcol, ecol, "prior_streak", dates, csi, topk=topk, costs_bps=(30, 50, 100, 120))
    row = {"n_cand": int(len(df_sub)), "exit": exit_mode, "topk": topk}
    for wn in ("FULL_10Y", "PRE_16_20", "IS_21_23", "OOS_ALL", "OOS_ex924", "REC_25_26"):
        w = res.get(wn, {})
        c50 = w.get("costs", {}).get(f"{bps}bps", {})
        c100 = w.get("costs", {}).get("100bps", {})
        row[wn] = {
            "days": w.get("days", 0),
            "n_s1": w.get("n_s1", 0),
            "ew_mean": c50.get("ew_mean_pct"),
            "ew_wr": c50.get("ew_wr_pct"),
            "ew_mult": c50.get("ew_mult"),
            "ew_ex3": c50.get("ew_ex3_mult"),
            "s1_mean": c50.get("s1_mean_pct"),
            "s1_wr": c50.get("s1_wr_pct"),
            "s1_mult": c50.get("s1_mult"),
            "s1_100_mult": c100.get("s1_mult"),
            "ew_100_mean": c100.get("ew_mean_pct"),
            "ew_100_mult": c100.get("ew_mult"),
        }
    return row


def run_stage1_pk(df: pd.DataFrame, d: dict[str, Any]) -> dict[str, Any]:
    dates, csi = d["dates"], d["csi300_c"]
    base = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1)].copy()

    variants = [
        # 2A: 10cm N-shaped rebound
        ("2A_All_Open", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.08, 0.095))], "open"),
        ("2A_S2_W1_Open", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["washout_days"] == 1) & (base["gap_t1"].between(-0.08, 0.095))], "open"),
        ("2A_S2_W23_Open", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["washout_days"] >= 2) & (base["gap_t1"].between(-0.08, 0.095))], "open"),
        ("2A_S3_W13_Open", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["prior_streak"] >= 3) & (base["gap_t1"].between(-0.08, 0.095))], "open"),
        ("2A_Yin_VolUp_Open", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["washout_all_yin"] == 1) & (base["vol_rebound_ratio"] >= 1.0) & (base["gap_t1"].between(-0.08, 0.095))], "open"),
        ("2A_LowOpen", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.07, 0.0))], "open"),
        ("2A_FlatHighOpen", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(0.0, 0.06))], "open"),
        ("2A_Break5", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.05, 0.09)) & (base["t1_hit_break5"] == 1)], "b5"),
        ("2A_Daban", base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["t1_hit_daban"] == 1)], "dab"),
        # 2B: 10cm 2-5d LV pullback restart
        ("2B_LowOpen", base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0))], "open"),
        ("2B_DeepLowOpen", base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, -0.015))], "open"),
        ("2B_HighOpen", base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(0.005, 0.05))], "open"),
        ("2B_FlatHigh", base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(0.0, 0.05))], "open"),
        ("2B_LowOpen_HR15", base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0)) & (base["hr10_pit_t"] >= 0.15)], "open"),
        ("2B_HighOpen_HR15", base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(0.005, 0.05)) & (base["hr10_pit_t"] >= 0.15)], "open"),
        ("2B_Break3", base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.05)) & (base["t1_hit_break3"] == 1)], "b3"),
        # 2C: 20cm ZT rebound & LV restart
        ("2C_ZT_All_Open", base[(base["proto"] == "P2C_20cm_ZT_Rebound") & (base["gap_t1"].between(-0.10, 0.12))], "open"),
        ("2C_ZT_W24_Open", base[(base["proto"] == "P2C_20cm_ZT_Rebound") & (base["washout_days"] >= 2) & (base["gap_t1"].between(-0.10, 0.12))], "open"),
        ("2C_ZT_LowOpen", base[(base["proto"] == "P2C_20cm_ZT_Rebound") & (base["gap_t1"].between(-0.10, 0.0))], "open"),
        ("2C_ZT_HighOpen", base[(base["proto"] == "P2C_20cm_ZT_Rebound") & (base["gap_t1"].between(0.0, 0.10))], "open"),
        ("2C_ZT_Break8", base[(base["proto"] == "P2C_20cm_ZT_Rebound") & (base["gap_t1"].between(-0.08, 0.12)) & (base["t1_hit_break8"] == 1)], "b8"),
        ("2C_LV_LowOpen", base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.08, 0.0))], "open"),
        ("2C_LV_DeepLow", base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.08, -0.02))], "open"),
        ("2C_LV_HighOpen", base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(0.005, 0.06))], "open"),
        ("2C_LV_S2_All", base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["prior_streak"] >= 2) & (base["gap_t1"].between(-0.08, 0.08))], "open"),
        ("2C_LV_Break5", base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.06)) & (base["t1_hit_break5"] == 1)], "b5"),
    ]

    out = {}
    for vname, sub, pref in variants:
        ex_res = {}
        for em in EXIT_NAMES:
            ex_res[em] = _eval_variant(sub, pref, em, dates, csi, topk=999, bps=50)
        out[vname] = ex_res

    STAGE1_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_i in range(m - 1, -1, -1):
        idx = order[rank_i]
        val = min(prev, pvals[idx] * m / (rank_i + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_stage2_is_scan(df: pd.DataFrame) -> dict[str, Any]:
    """Scan 35+ PIT factors STRICTLY inside IS (2021-2023) on each core pool."""
    factors = [
        ("prior_streak", "cont"), ("prior_turn_boards", "cont"), ("prior_ow_boards", "cont"),
        ("streak_gain_pct", "cont"), ("washout_days", "cont"), ("washout_all_yin", "bin"),
        ("washout_had_dt", "bin"), ("washout_max_dd", "cont"), ("washout_close_dd", "cont"),
        ("washout_vol_min_ratio", "cont"), ("vol_vs_peak_streak", "cont"), ("vol_vs_peak_brk", "cont"),
        ("vol_rebound_ratio", "cont"), ("rebound_vs_peak", "cont"),
        ("dist_ma5_t", "cont"), ("dist_ma10_t", "cont"), ("dist_ma20_t", "cont"), ("dist_mid_axis_t", "cont"),
        ("dist_ma5_t1o", "cont"), ("dist_ma10_t1o", "cont"),
        ("pos20_t", "cont"), ("pos60_t", "cont"), ("r20_pre_start", "cont"),
        ("ret1_t", "cont"), ("body_ret_t", "cont"), ("clv_t", "cont"),
        ("upper_shadow_t", "cont"), ("lower_shadow_t", "cont"), ("gap_t1", "cont"),
        ("hr10_pit_t", "cont"), ("hr_min_pit_t", "cont"), ("hr10_pit_t1o", "cont"),
        ("real_free_mcap_yi", "cont"), ("log_real_fmv", "cont"), ("lock_top10_pct", "cont"),
        ("turn_t", "cont"), ("amt_t_yi", "cont"), ("close_raw_t", "cont"),
        ("kpl_peak_in", "bin"), ("kpl_peak_rk", "cont"), ("kpl_peak_active_T", "cont"),
        ("kpl_t_in", "bin"), ("sw2_t_zt_cnt", "cont"), ("sw2_t_ret1", "cont"),
        ("mkt_zt10_t", "cont"), ("mkt_zt20_t", "cont"), ("mkt_dt_tot_t", "cont"),
        ("mkt_max_streak_t", "cont"), ("mkt_ew_ret_t", "cont"), ("mkt_zhaban_rate_t", "cont"),
        ("csi300_r5_t", "cont"), ("is_monday_t1", "bin"), ("t1_mkt_gap_med", "cont"),
        ("t_first_seal_mins", "cont"), ("t_open_board_cnt", "cont"), ("t_seal_amt_ratio", "cont"),
        ("peak_first_seal_mins", "cont"), ("peak_open_board_cnt", "cont"),
        ("lhb_t_has", "bin"), ("lhb_t_lh_cnt", "cont"), ("lhb_t_lh_buy_pct", "cont"),
        ("lhb_t_inst_net_wan", "cont"), ("lhb_t_youzi_net_wan", "cont"), ("lhb_t_daysurf_buy_wan", "cont"),
        ("lhb_t_quant_net_wan", "cont"), ("lhb_t_tot_net_wan", "cont"),
        ("lhb_peak_lh_cnt", "cont"), ("lhb_peak_inst_net_wan", "cont"), ("lhb_peak_youzi_net_wan", "cont"),
        ("xq_2d_cnt_t", "cont"), ("xq_heat_ratio_t", "cont"), ("gb_heat_ratio_t", "cont"),
    ]

    is_df = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1) & (df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()

    pools = [
        ("P2A_Open_E3", is_df[(is_df["proto"] == "P2A_10cm_N_Rebound") & (is_df["gap_t1"].between(-0.08, 0.095))], "open_E3_B1_zt_ride_ret"),
        ("P2A_Open_E5", is_df[(is_df["proto"] == "P2A_10cm_N_Rebound") & (is_df["gap_t1"].between(-0.08, 0.095))], "open_E5_4Branch_DynTP_ret"),
        ("P2B_Low_E5", is_df[(is_df["proto"] == "P2B_10cm_LV_Restart") & (is_df["gap_t1"].between(-0.05, 0.0))], "open_E5_4Branch_DynTP_ret"),
        ("P2B_High_E3", is_df[(is_df["proto"] == "P2B_10cm_LV_Restart") & (is_df["gap_t1"].between(0.005, 0.05))], "open_E3_B1_zt_ride_ret"),
        ("P2B_All_E5", is_df[(is_df["proto"] == "P2B_10cm_LV_Restart") & (is_df["gap_t1"].between(-0.06, 0.06))], "open_E5_4Branch_DynTP_ret"),
        ("P2C_ZT_Open_E5", is_df[(is_df["proto"] == "P2C_20cm_ZT_Rebound") & (is_df["gap_t1"].between(-0.10, 0.12))], "open_E5_4Branch_DynTP_ret"),
        ("P2C_LV_Low_E5", is_df[(is_df["proto"] == "P2C_20cm_LV_Restart") & (is_df["gap_t1"].between(-0.08, 0.0))], "open_E5_4Branch_DynTP_ret"),
        ("P2C_LV_All_E5", is_df[(is_df["proto"] == "P2C_20cm_LV_Restart") & (is_df["gap_t1"].between(-0.08, 0.08))], "open_E5_4Branch_DynTP_ret"),
    ]

    scan_out = {}
    for pname, sub, ycol in pools:
        y_all = sub[ycol].to_numpy(float)
        rows = []
        pvals = []
        for fn, ftype in factors:
            x = sub[fn].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y_all)
            n = int(ok.sum())
            if n < 30 or np.nanstd(x[ok]) < 1e-12:
                continue
            xo, yo = x[ok], y_all[ok]
            ic, p = stats.spearmanr(xo, yo)
            if ftype == "bin" or len(np.unique(xo)) <= 3:
                uvals = sorted(np.unique(xo))
                hi_m = xo == uvals[-1]
                lo_m = xo == uvals[0]
                spread = float(yo[hi_m].mean() - yo[lo_m].mean())
                hi_mean = float(yo[hi_m].mean())
                lo_mean = float(yo[lo_m].mean())
                hi_wr = float((yo[hi_m] > 0.005).mean())
                lo_wr = float((yo[lo_m] > 0.005).mean())
                hi_n, lo_n = int(hi_m.sum()), int(lo_m.sum())
            else:
                q20, q80 = np.percentile(xo, 20), np.percentile(xo, 80)
                if q80 <= q20:
                    q20, q80 = np.median(xo), np.median(xo)
                    hi_m = xo > q80
                    lo_m = xo <= q20
                else:
                    hi_m = xo >= q80
                    lo_m = xo <= q20
                spread = float(yo[hi_m].mean() - yo[lo_m].mean()) if (hi_m.any() and lo_m.any()) else 0.0
                hi_mean = float(yo[hi_m].mean()) if hi_m.any() else np.nan
                lo_mean = float(yo[lo_m].mean()) if lo_m.any() else np.nan
                hi_wr = float((yo[hi_m] > 0.005).mean()) if hi_m.any() else np.nan
                lo_wr = float((yo[lo_m] > 0.005).mean()) if lo_m.any() else np.nan
                hi_n, lo_n = int(hi_m.sum()), int(lo_m.sum())
            pvals.append(float(p) if np.isfinite(p) else 1.0)
            rows.append({
                "factor": fn, "n": n, "ic": round(float(ic), 4), "p": round(float(p), 5),
                "spread_pct": round(spread * 100, 2),
                "hi_mean_pct": round(hi_mean * 100, 2), "lo_mean_pct": round(lo_mean * 100, 2),
                "hi_wr_pct": round(hi_wr * 100, 1), "lo_wr_pct": round(lo_wr * 100, 1),
                "hi_n": hi_n, "lo_n": lo_n,
            })
        qs = _bh_fdr(pvals)
        for r_obj, qv in zip(rows, qs):
            r_obj["q_fdr"] = round(qv, 4)
        rows.sort(key=lambda r: abs(r["ic"]), reverse=True)
        scan_out[pname] = {"n_total": int(len(sub)), "top_factors": rows[:25]}

    STAGE2_JSON.write_text(json.dumps(scan_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return scan_out


if __name__ == "__main__":
    d = load_10y_pit_matrix(use_cache=True)
    df = pd.read_parquet(POOL_PARQ)
    s1 = run_stage1_pk(df, d)
    print("=== STAGE 1 PK SUMMARY (50bps, E2/E3/E4/E5/E6 best per variant) ===")
    for vname, ex_map in s1.items():
        # pick best exit by FULL_10Y ew_mean or show E2 & E5 & E3
        best_em = max(EXIT_NAMES, key=lambda e: ex_map[e]["FULL_10Y"].get("ew_mean") or -999)
        w10 = ex_map[best_em]["FULL_10Y"]
        pre = ex_map[best_em]["PRE_16_20"]
        isw = ex_map[best_em]["IS_21_23"]
        oos = ex_map[best_em]["OOS_ex924"]
        rec = ex_map[best_em]["REC_25_26"]
        print(
            f"{vname:18s} | n={w10.get('days',0):4d}/{ex_map[best_em]['n_cand']:4d} | {best_em:15s} | "
            f"10Y:{w10.get('ew_mean')}%({w10.get('ew_mult')}x,wr{w10.get('ew_wr')}%) | "
            f"PRE:{pre.get('ew_mean')}%({pre.get('ew_mult')}x) | "
            f"IS:{isw.get('ew_mean')}%({isw.get('ew_mult')}x) | "
            f"OOSex924:{oos.get('ew_mean')}%({oos.get('ew_mult')}x) | "
            f"REC:{rec.get('ew_mean')}% | 100bps10Y:{w10.get('ew_100_mult')}x"
        )
    s2 = run_stage2_is_scan(df)
    print("\n=== STAGE 2 TOP IS FACTORS (p<0.05) ===")
    for pname, blk in s2.items():
        sig = [f"{r['factor']}(IC={r['ic']:+.3f},sp={r['spread_pct']:+.2f}%,q={r['q_fdr']:.3f})" for r in blk["top_factors"][:8] if r["p"] < 0.05]
        print(f"{pname:16s} (n={blk['n_total']:4d}): " + ", ".join(sig))
