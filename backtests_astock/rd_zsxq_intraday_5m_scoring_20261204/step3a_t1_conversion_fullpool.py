#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3a_t1_conversion_fullpool.py — Full-pool test: Day-T intraday ZSXQ high-score -> T+1 1to2 / 20cm boost."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR, assert_no_forbidden, calc_daily_ew, calc_slot_nav  # noqa: E402


def compute_t1_returns(truth: pd.DataFrame) -> pd.DataFrame:
    """Compute exact T+1 open->T+2 close (with dt deferral) and T+1 1to2 / 20cm pools."""
    t = truth.sort_values(["c6", "dt"], kind="mergesort").copy()
    assert_no_forbidden(t, "daily_truth")
    dts = sorted(t["dt"].unique().tolist())
    nxt = {dts[i]: dts[i + 1] for i in range(len(dts) - 1)}
    g = t.groupby("c6", sort=False)

    # For stock on day T (first-board ZT), T+1 is buy day (buy at T+1 open), exit at T+2 close (defer if dt_exact)
    ac = t["adj_c"].to_numpy(np.float64)
    ao = t["adj_open"].to_numpy(np.float64)
    dt_arr = t["dt"].to_numpy()
    c6_arr = t["c6"].to_numpy()
    is_dt = t["is_dt_exact"].fillna(False).to_numpy(bool)
    is_yizi_op = t["is_yizi_open"].fillna(False).to_numpy(bool)
    is_zt = t["is_zt"].fillna(False).to_numpy(bool)

    t["next_buy_dt"] = g["dt"].shift(-1)
    t["buy_ao_t1"] = g["adj_open"].shift(-1)
    t["buy_yizi_t1"] = g["is_yizi_open"].shift(-1)
    t["buy_open_ret_t1"] = g["open_ret"].shift(-1)

    # Index lookup for fast exit deferral from T+2 onwards
    by_c: dict[str, tuple[list[str], dict[str, int], np.ndarray, np.ndarray]] = {}
    for c6, grp in t.groupby("c6", sort=False):
        ds = grp["dt"].tolist()
        by_c[c6] = (ds, {d: i for i, d in enumerate(ds)}, grp["adj_c"].to_numpy(np.float64), grp["is_dt_exact"].fillna(False).to_numpy(bool))

    t1_ret_2d = np.full(len(t), np.nan, dtype=np.float64)
    t1_exit_dt = [""] * len(t)
    for i in range(len(t)):
        if not is_zt[i]:
            continue
        bd = t["next_buy_dt"].iloc[i]
        b_ao = t["buy_ao_t1"].iloc[i]
        if pd.isna(bd) or bd != nxt.get(dt_arr[i], "") or not np.isfinite(b_ao) or b_ao <= 0:
            continue
        if bool(t["buy_yizi_t1"].iloc[i]):
            continue
        ds, d2i, acs, dts_f = by_c[c6_arr[i]]
        bi = d2i.get(bd)
        if bi is None or bi + 1 >= len(ds):
            continue
        ei = bi + 1
        while ei + 1 < len(ds) and dts_f[ei]:
            ei += 1
        t1_ret_2d[i] = acs[ei] / b_ao - 1.0
        t1_exit_dt[i] = ds[ei]
    t["t1_board_ret"] = t1_ret_2d
    t["t1_exit_dt"] = t1_exit_dt
    return t


def main() -> None:
    cand = pd.read_parquet(CACHE_DIR / "intraday_candidates_pit.parquet")
    truth = pd.read_parquet(CACHE_DIR / "daily_truth_2025_2026.parquet")
    t_df = compute_t1_returns(truth)

    # Aggregate Day-T intraday ZSXQ best continuous pre5m_score & count per (dt, c6)
    day_z = cand.groupby(["dt", "c6"], as_index=False).agg(
        z_intra_best=("pre5m_score", "max"),
        z_intra_info=("score_info_35", "max"),
        z_intra_cnt=("topic_hash", "nunique"),
        z_has_shortage=("has_shortage_kw", "max"),
        z_has_tier1=("has_tier1", "max"),
        parsed_time=("parsed_time", "min"),
    )

    # First-board stocks on day T (prev_streak == 0 or streak == 1; use T-1 non-ZT + T is_zt)
    t_df["prev_is_zt"] = t_df.groupby("c6")["is_zt"].shift(1).fillna(False)
    fb = t_df[t_df["is_zt"] & (~t_df["prev_is_zt"]) & np.isfinite(t_df["t1_board_ret"])].copy()
    fb = fb.merge(day_z, on=["dt", "c6"], how="left")
    # Also attach prev_stk_amt_mkt_bps from cand or rank tiebreak
    fb["has_z_intra"] = fb["z_intra_best"].notna()
    fb["z_intra_best"] = fb["z_intra_best"].fillna(0.0)

    results = {}
    for board_name, is20_flag in [("10cm_1to2", False), ("20cm_div", True)]:
        sub = fb[fb["is_20cm"] == is20_flag].copy()
        # Tradable open range on T+1: 1to2 (+1%..+6%), 20cm (-7%..+12%)
        if not is20_flag:
            sub = sub[sub["buy_open_ret_t1"].between(0.01, 0.06)].copy()
        else:
            sub = sub[sub["buy_open_ret_t1"].between(-0.07, 0.12)].copy()

        # Score threshold at top 30% of intraday ZSXQ scores
        thr_hi = float(sub.loc[sub["has_z_intra"], "z_intra_best"].quantile(0.65)) if sub["has_z_intra"].sum() > 20 else 35.0
        groups = {
            "base_all": sub,
            "no_z_intra": sub[~sub["has_z_intra"]],
            "any_z_intra": sub[sub["has_z_intra"]],
            "high_z_intra": sub[sub["z_intra_best"] >= thr_hi],
        }
        res_b = {"thr_hi": round(thr_hi, 2)}
        for ep, d0, d1 in [("DEV_2025", "2025-02-18", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]:
            res_b[ep] = {}
            for gname, gdf in groups.items():
                ge = gdf[(gdf["dt"] >= d0) & (gdf["dt"] <= d1)].copy()
                ge["score"] = ge["z_intra_best"]
                ge["exit_dt"] = ge["t1_exit_dt"]
                ge["prev_stk_amt_mkt_bps"] = ge["open"]
                ew30 = calc_daily_ew(ge, "t1_board_ret", 30.0)
                ew80 = calc_daily_ew(ge, "t1_board_ret", 80.0)
                sl30 = calc_slot_nav(ge, "t1_board_ret", 30.0)
                sl80 = calc_slot_nav(ge, "t1_board_ret", 80.0)
                res_b[ep][gname] = {
                    "ew30": ew30, "ew80": ew80,
                    "slot30": {k: v for k, v in sl30.items() if k not in ("picked_dates", "picked_rets")},
                    "slot80": {k: v for k, v in sl80.items() if k not in ("picked_dates", "picked_rets")},
                }
        results[board_name] = res_b

    (CACHE_DIR / "t1_conversion_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for b, d in results.items():
        print(f"=== {b} (thr_hi={d['thr_hi']}) ===")
        for ep in ("DEV_2025", "OOS_2026"):
            print(f"  [{ep}]")
            for g in ("base_all", "no_z_intra", "any_z_intra", "high_z_intra"):
                x = d[ep][g]
                print(f"    {g:14s}: n={x['ew30']['n']:4d}, ew30={x['ew30']['mean_pct']:+.2f}%, ew80={x['ew80']['mean_pct']:+.2f}%, slot30={x['slot30']['mean_pct']:+.2f}% (nav={x['slot30']['nav']:.2f})")


if __name__ == "__main__":
    main()
