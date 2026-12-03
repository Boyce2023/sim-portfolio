#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_is_scorecard_design.py — STRICTLY IS-ONLY (2021-01-01 .. 2023-12-31).
Checks factor correlations & tests clean <=6 integer scorecards inside IS ONLY.
Zero peeking at PRE (2016-2020) or OOS (2024-2026)!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _pit_loader import CACHE_DIR, load_10y_pit_matrix
from _exits import EXIT_NAMES, eval_d15_series

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"


def score_2a(df: pd.DataFrame) -> pd.Series:
    """SC_2A (<=6 integer factors, designed from IS P2A_Open)."""
    s = np.zeros(len(df), dtype=np.int32)
    s += np.where(df["pos60_t"] <= 0.75, 2, np.where(df["pos60_t"] <= 0.85, 1, 0))
    s += np.where(df["hr10_pit_t"] >= 0.40, 1, 0)
    s += np.where(df["washout_had_dt"] == 1, 2, 0)
    s += np.where(df["rebound_vs_peak"] <= 0.02, 1, 0)
    s += np.where(df["gap_t1"].between(-0.02, 0.045), 1, np.where(df["gap_t1"] > 0.05, -2, 0))
    s += np.where(df["mkt_max_streak_t"] <= 5, 1, 0)
    s -= np.where(df["xq_2d_cnt_t"].fillna(0) >= 2, 2, 0)
    return pd.Series(s, index=df.index)


def score_2b(df: pd.DataFrame) -> pd.Series:
    """SC_2B (<=6 integer factors, designed from IS P2B_LowOpen)."""
    s = np.zeros(len(df), dtype=np.int32)
    s += np.where(df["dist_ma5_t1o"] >= -0.015, 2, np.where(df["dist_ma5_t"] >= -0.01, 1, 0))
    s += np.where(df["rebound_vs_peak"] >= -0.10, 2, np.where(df["rebound_vs_peak"] >= -0.14, 1, -1))
    s += np.where(df["washout_had_dt"] == 0, 1, -1)
    s += np.where(df["prior_streak"] == 3, 1, 0)
    s += np.where(df["amt_t_yi"] <= 6.0, 1, 0)
    s -= np.where(df["lhb_t_daysurf_buy_wan"].fillna(0) > 0, 3, 0)
    return pd.Series(s, index=df.index)


def score_2c_lv(df: pd.DataFrame) -> pd.Series:
    """SC_2C_LV (<=6 integer factors, designed from IS P2C_LV_Low)."""
    s = np.zeros(len(df), dtype=np.int32)
    s += np.where(df["turn_t"] <= 8.0, 1, np.where(df["turn_t"] > 15.0, -1, 0))
    s += np.where(df["pos60_t"] <= 0.70, 1, np.where(df["pos60_t"] > 0.85, -1, 0))
    s += np.where(df["body_ret_t"] <= -0.015, 2, np.where(df["clv_t"] <= 0.35, 1, 0))
    s += np.where(df["washout_vol_min_ratio"] <= 0.35, 1, 0)
    s += np.where(df["is_monday_t1"] == 1, 1, 0)
    s += np.where(df["t1_mkt_gap_med"] <= -0.002, 1, 0)
    return pd.Series(s, index=df.index)


def score_2c_zt(df: pd.DataFrame) -> pd.Series:
    """SC_2C_ZT (<=5 integer factors, designed from IS P2C_ZT)."""
    s = np.zeros(len(df), dtype=np.int32)
    s += np.where(df["gap_t1"].between(-0.08, 0.0), 2, 0)
    s += np.where(df["lower_shadow_t"] <= 0.15, 1, 0)
    s += np.where(df["hr10_pit_t1o"] >= 0.40, 1, 0)
    s += np.where(df["dist_ma20_t"] <= 0.25, 1, 0)
    return pd.Series(s, index=df.index)


def check_is_thresholds(d: dict, sub: pd.DataFrame, sc: pd.Series, name: str, ex_col: str, ret_col: str, thrs: list[int]) -> None:
    sub = sub.copy()
    sub["sc"] = sc
    dates, csi = d["dates"], d["csi300_c"]
    is_only = {"IS_21_23": ("2021-01-01", "2023-12-31", False)}
    print(f"\n=== {name} ({ret_col}) STRICTLY IS (2021-2023) ===")
    for thr in thrs:
        s_thr = sub[sub["sc"] >= thr]
        if len(s_thr) < 10:
            continue
        for topk in (1, 3):
            res = eval_d15_series(s_thr, ret_col, ex_col, "sc", dates, csi, topk=topk, costs_bps=(50, 100, 120), periods=is_only)
            w = res.get("IS_21_23", {})
            c50 = w.get("costs", {}).get("50bps", {})
            c100 = w.get("costs", {}).get("100bps", {})
            c120 = w.get("costs", {}).get("120bps", {})
            print(
                f"  thr>={thr:2d} top{topk} | cand={len(s_thr):3d} days={w.get('days',0):3d} s1_n={w.get('n_s1',0):3d} | "
                f"50bps: ew={c50.get('ew_mean_pct')}%({c50.get('ew_mult')}x,wr{c50.get('ew_wr_pct')}%) "
                f"s1={c50.get('s1_mean_pct')}%({c50.get('s1_mult')}x,wr{c50.get('s1_wr_pct')}%,ex3={c50.get('s1_ex3_mult')}x) | "
                f"100bps: s1={c100.get('s1_mult')}x ew={c100.get('ew_mult')}x | 120bps: s1={c120.get('s1_mult')}x"
            )


def main() -> None:
    d = load_10y_pit_matrix(use_cache=True)
    df = pd.read_parquet(POOL_PARQ)
    is_df = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1) & (df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    del df

    p2a = is_df[(is_df["proto"] == "P2A_10cm_N_Rebound") & (is_df["gap_t1"].between(-0.07, 0.06))].copy()
    print("P2A IS corr:", p2a[["pos60_t", "hr10_pit_t", "washout_had_dt", "rebound_vs_peak", "gap_t1", "mkt_max_streak_t"]].corr().round(2).to_dict())
    check_is_thresholds(d, p2a, score_2a(p2a), "SC_2A_E5", "open_E5_4Branch_DynTP_ex", "open_E5_4Branch_DynTP_ret", [2, 3, 4, 5])
    check_is_thresholds(d, p2a, score_2a(p2a), "SC_2A_E6", "open_E6_TP7_ZTR_ex", "open_E6_TP7_ZTR_ret", [2, 3, 4, 5])

    p2b = is_df[(is_df["proto"] == "P2B_10cm_LV_Restart") & (is_df["gap_t1"].between(-0.05, 0.0))].copy()
    print("\nP2B IS corr:", p2b[["dist_ma5_t1o", "rebound_vs_peak", "washout_had_dt", "prior_streak", "amt_t_yi"]].corr().round(2).to_dict())
    for exm in ("E2_T2_Close", "E3_B1_zt_ride", "E5_4Branch_DynTP", "E6_TP7_ZTR", "E7_T3_Close"):
        check_is_thresholds(d, p2b, score_2b(p2b), f"SC_2B_{exm}", f"open_{exm}_ex", f"open_{exm}_ret", [2, 3, 4, 5, 6])

    p2c_lv = is_df[(is_df["proto"] == "P2C_20cm_LV_Restart") & (is_df["gap_t1"].between(-0.08, 0.0))].copy()
    check_is_thresholds(d, p2c_lv, score_2c_lv(p2c_lv), "SC_2C_LV_E5", "open_E5_4Branch_DynTP_ex", "open_E5_4Branch_DynTP_ret", [2, 3, 4, 5])

    p2c_zt = is_df[(is_df["proto"] == "P2C_20cm_ZT_Rebound") & (is_df["gap_t1"].between(-0.10, 0.08))].copy()
    check_is_thresholds(d, p2c_zt, score_2c_zt(p2c_zt), "SC_2C_ZT_E5", "open_E5_4Branch_DynTP_ex", "open_E5_4Branch_DynTP_ret", [2, 3, 4])


if __name__ == "__main__":
    main()
