#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_probe_last_chance.py — Quick sanity check on remaining sub-hypotheses:
1. 2B washout window length (2..3d vs 4..5d) & hr10_pit headroom cuts
2. 2B HighOpen / Break3 with SC_2B or vol shrinkage
3. 2A with washout_days==1 vs 2..3 on SC_2A thr>=5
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
from _exits import eval_d15_series
from _is_scorecard_design import score_2a, score_2b

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"


def show(d, sub, rcol, ecol, sc_col, label):
    r = eval_d15_series(sub, rcol, ecol, sc_col, d["dates"], d["csi300_c"], topk=1, costs_bps=(50, 100, 120))
    parts = []
    for wn in ("FULL_10Y", "PRE_16_20", "IS_21_23", "OOS_ex924", "REC_25_26"):
        w = r[wn]
        c50 = w["costs"].get("50bps", {})
        c100 = w["costs"].get("100bps", {})
        c120 = w["costs"].get("120bps", {})
        parts.append(f"{wn[:3]}:n={w.get('n_s1',0)}|50={c50.get('s1_mult')}x(ex3:{c50.get('s1_ex3_mult')}x)|100={c100.get('s1_mult')}x|120={c120.get('s1_mult')}x")
    print(f"{label:28s} | " + " || ".join(parts))


def main():
    d = load_10y_pit_matrix(use_cache=True)
    df = pd.read_parquet(POOL_PARQ)
    base = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1)].copy()

    p2b = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0))].copy()
    p2b["sc"] = score_2b(p2b)
    show(d, p2b[(p2b["sc"] >= 4) & (p2b["washout_days"] <= 3)], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", "2B_t4_W23_E5")
    show(d, p2b[(p2b["sc"] >= 4) & (p2b["washout_days"] >= 4)], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", "2B_t4_W45_E5")
    show(d, p2b[(p2b["sc"] >= 4) & (p2b["hr10_pit_t"] >= 0.30)], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", "2B_t4_HR30_E5")
    show(d, p2b[(p2b["sc"] >= 4) & (p2b["hr10_pit_t"] < 0.25)], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", "2B_t4_HR_lt25_E5")

    p2b_hi = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(0.005, 0.05)) & (base["vol_vs_peak_brk"] <= 0.35)].copy()
    p2b_hi["sc"] = score_2b(p2b_hi)
    show(d, p2b_hi, "open_E3_B1_zt_ride_ret", "open_E3_B1_zt_ride_ex", "sc", "2B_HighOpen_Vol35_E3")
    show(d, p2b_hi[p2b_hi["sc"] >= 3], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", "2B_HighOpen_Vol35_t3_E5")

    p2a = base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.07, 0.06))].copy()
    p2a["sc"] = score_2a(p2a)
    show(d, p2a[(p2a["sc"] >= 5) & (p2a["washout_days"] == 1)], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", "2A_t5_W1_E5")
    show(d, p2a[(p2a["sc"] >= 5) & (p2a["washout_days"] >= 2)], "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", "2A_t5_W23_E5")
    show(d, p2a[(p2a["sc"] >= 5) & (p2a["washout_all_yin"] == 1)], "open_E6_TP7_ZTR_ret", "open_E6_TP7_ZTR_ex", "sc", "2A_t5_AllYin_E6")


if __name__ == "__main__":
    main()
