#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_diagnose_deep.py — Diagnostic inspection of yearly stability, top-3 trade dependence,
one-word streak contamination, and market-regime impact across 2A, 2B, 2C.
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
from _is_scorecard_design import score_2a, score_2b, score_2c_lv

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"


def yearly_diag(sub: pd.DataFrame, ret_col: str, ex_col: str, rank_col: str, dates: np.ndarray, title: str, bps: int = 50) -> None:
    print(f"\n=== {title} ({ret_col}, {bps}bps) ===")
    fee = bps / 10000.0
    sub = sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0].sort_values(["ti", rank_col, "code"], ascending=[True, False, False])
    # Top 1 per day EW
    top1 = sub.drop_duplicates("ti", keep="first").copy()
    top1["net"] = (1.0 + top1[ret_col]) * (1.0 - fee) - 1.0
    top1["yr"] = top1["date"].str[:4]
    # Sequential S1
    s1_rows = []
    free = -1
    for r in top1.itertuples(index=False):
        if r.t1 >= free:
            s1_rows.append(r)
            free = int(getattr(r, ex_col)) + 1
    s1_df = pd.DataFrame(s1_rows)
    for yr in [str(y) for y in range(2016, 2027)]:
        g_ew = top1[top1["yr"] == yr]
        g_s1 = s1_df[s1_df["yr"] == yr] if not s1_df.empty else pd.DataFrame()
        ew_m = float(np.prod(1.0 + g_ew["net"])) if len(g_ew) else 1.0
        s1_m = float(np.prod(1.0 + g_s1["net"])) if len(g_s1) else 1.0
        ew_wr = float((g_ew["net"] > 0).mean() * 100) if len(g_ew) else 0.0
        s1_wr = float((g_s1["net"] > 0).mean() * 100) if len(g_s1) else 0.0
        print(
            f"  {yr}: EW n={len(g_ew):2d} mult={ew_m:6.3f}x wr={ew_wr:4.1f}% mean={g_ew['net'].mean()*100 if len(g_ew) else 0:+5.2f}% | "
            f"S1 n={len(g_s1):2d} mult={s1_m:6.3f}x wr={s1_wr:4.1f}% mean={g_s1['net'].mean()*100 if len(g_s1) else 0:+5.2f}%"
        )
    # Top 5 trades in OOS_ex924
    oos = top1[(top1["date"] >= "2024-01-01") & ~((top1["date"] >= "2024-09-24") & (top1["date"] <= "2024-11-15"))]
    if len(oos) > 0:
        t5 = oos.nlargest(5, "net")[["date", "code", "net", "prior_streak", "prior_turn_boards", "washout_days"]]
        print("  OOS_ex924 top5:", t5.to_dict("records"))


def main() -> None:
    d = load_10y_pit_matrix(use_cache=True)
    df = pd.read_parquet(POOL_PARQ)
    base = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1)].copy()

    # Check effect of basic physical hygiene (prior_turn_boards >= 1, amt_t_yi >= 1.0, mkt_dt_tot_t < 20) inside IS first!
    p2a = base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.07, 0.06))].copy()
    p2a["sc"] = score_2a(p2a)
    yearly_diag(p2a[p2a["sc"] >= 5], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", d["dates"], "SC_2A thr>=5 (tie=code)", 50)

    p2b = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0))].copy()
    p2b["sc"] = score_2b(p2b)
    yearly_diag(p2b[p2b["sc"] >= 4], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", d["dates"], "SC_2B thr>=4 E5", 50)
    yearly_diag(p2b[p2b["sc"] >= 5], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", d["dates"], "SC_2B thr>=5 E5", 50)
    yearly_diag(p2b[p2b["sc"] >= 5], "open_E7_T3_Close_ret", "open_E7_T3_Close_ex", "sc", d["dates"], "SC_2B thr>=5 E7", 50)

    # Check if SC_2B with prior_turn_boards >= 2 & amt >= 1.0yi & mkt_dt_tot < 20 improves stability
    p2b_clean = p2b[(p2b["prior_turn_boards"] >= 2) & (p2b["amt_t_yi"] >= 1.0) & (p2b["mkt_dt_tot_t"] < 25)]
    yearly_diag(p2b_clean[p2b_clean["sc"] >= 4], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", d["dates"], "SC_2B_Clean(turn>=2,amt>=1,dt<25) thr>=4 E5", 50)
    yearly_diag(p2b_clean[p2b_clean["sc"] >= 5], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", d["dates"], "SC_2B_Clean(turn>=2,amt>=1,dt<25) thr>=5 E5", 50)

    p2c = base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.08, 0.0))].copy()
    p2c["sc"] = score_2c_lv(p2c)
    yearly_diag(p2c[p2c["sc"] >= 5], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", d["dates"], "SC_2C_LV thr>=5 E5", 50)


if __name__ == "__main__":
    main()
