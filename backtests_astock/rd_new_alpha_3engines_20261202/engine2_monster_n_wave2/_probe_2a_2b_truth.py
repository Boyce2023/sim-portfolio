#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_probe_2a_2b_truth.py — Deep truth audit on SC_2A (EW vs S1 across exits),
SC_2B 2024 loss anatomy + FlatHigh IS scan, and SC_2C_LV across exits.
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
from _exits import EXIT_NAMES, PERIODS_10Y, eval_d15_series
from _is_scorecard_design import score_2a, score_2b, score_2c_lv

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"


def main() -> None:
    d = load_10y_pit_matrix(use_cache=True)
    df = pd.read_parquet(POOL_PARQ)
    base = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1)].copy()
    dates, csi = d["dates"], d["csi300_c"]

    # 1. SC_2A thr>=5 across ALL 7 exits (Top1 & Top3)
    p2a = base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.07, 0.06))].copy()
    p2a["sc"] = score_2a(p2a)
    print("=== 1. SC_2A thr>=5 ACROSS ALL 7 EXITS (100bps & 120bps + ex3) ===")
    for topk in (1, 3):
        for em in EXIT_NAMES:
            r = eval_d15_series(p2a[p2a["sc"] >= 5], f"open_{em}_ret", f"open_{em}_ex", "sc", dates, csi, topk=topk, costs_bps=(50, 100, 120))
            parts = []
            for wn in ("FULL_10Y", "PRE_16_20", "IS_21_23", "OOS_ex924", "REC_25_26"):
                c100 = r[wn]["costs"]["100bps"]
                c120 = r[wn]["costs"]["120bps"]
                parts.append(f"{wn[:3]}:ew{c100['ew_mult']}x(ex3:{c100['ew_ex3_mult']}x)/s1:{c100['s1_mult']}x[120:{c120['s1_mult']}x]")
            print(f"  top{topk} {em:17s} | " + " | ".join(parts))

    # 2. SC_2C_LV thr>=5 across ALL 7 exits
    p2c = base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.08, 0.0))].copy()
    p2c["sc"] = score_2c_lv(p2c)
    print("\n=== 2. SC_2C_LV thr>=5 ACROSS ALL 7 EXITS (100bps & 120bps + ex3) ===")
    for em in EXIT_NAMES:
        r = eval_d15_series(p2c[p2c["sc"] >= 5], f"open_{em}_ret", f"open_{em}_ex", "sc", dates, csi, topk=1, costs_bps=(50, 100, 120))
        parts = []
        for wn in ("FULL_10Y", "IS_21_23", "OOS_ex924", "REC_25_26"):
            c50 = r[wn]["costs"]["50bps"]
            c100 = r[wn]["costs"]["100bps"]
            parts.append(f"{wn[:3]}:50={c50['s1_mult']}x/100={c100['s1_mult']}x(ex3:{c100['s1_ex3_mult']}x)")
        print(f"  top1 {em:17s} | " + " | ".join(parts))

    # 3. Inspect 2024 loss anatomy in SC_2B thr>=4
    p2b = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0))].copy()
    p2b["sc"] = score_2b(p2b)
    p2b_24 = p2b[(p2b["sc"] >= 4) & (p2b["date"].between("2024-01-01", "2024-12-31"))].sort_values(["ti", "sc"], ascending=[True, False]).drop_duplicates("ti")
    p2b_24["month"] = p2b_24["date"].str[:7]
    p2b_24["net50"] = (1.0 + p2b_24["open_E5_4Branch_DynTP_ret"]) * 0.995 - 1.0
    print("\n=== 3. SC_2B thr>=4 2024 MONTHLY BREAKDOWN (EW Top1, 50bps) ===")
    for m, grp in p2b_24.groupby("month"):
        print(f"  {m}: n={len(grp):2d}, mean={grp['net50'].mean()*100:+6.2f}%, mult={np.prod(1+grp['net50']):.3f}x, wr={(grp['net50']>0).mean()*100:4.1f}%")

    # 4. Check P2B_FlatHigh [0%, +5%] strictly in IS to see if any factor helps
    p2b_fh_is = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(0.0, 0.05)) & (base["date"].between("2021-01-01", "2023-12-31"))].copy()
    p2b_fh_is["sc"] = score_2b(p2b_fh_is)
    r_fh = eval_d15_series(p2b_fh_is[p2b_fh_is["sc"] >= 4], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", dates, csi, topk=1, costs_bps=(50, 100), periods={"IS_21_23": PERIODS_10Y["IS_21_23"]})
    print("\n=== 4. P2B_FlatHigh [0%,+5%] SC_2B thr>=4 in IS ===")
    print(" ", r_fh["IS_21_23"]["costs"])


if __name__ == "__main__":
    main()
