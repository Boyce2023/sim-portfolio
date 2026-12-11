#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_final_checks.py — Breadth/Amt plateau on Core30 L4a & complete Track 3 node/exit summary."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _tr_common as tc  # noqa: E402
import _tr_eval as te  # noqa: E402


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(tc.OUT_DIR / "base_cache.pkl", "rb"))
    cand_all, stk, cal_win, hs300_map = pkg["cand"], pkg["stk"], pkg["cal_win"], pkg["hs300_map"]
    h2 = cand_all[cand_all["date"] >= "2026-07-01"].copy().reset_index(drop=True)
    f4_5m = pickle.load(open(tc.OUT_DIR / "track4_5m_fills_h2.pkl", "rb"))

    # 1. Track 4 L4a breadth & amt plateau in Q_D0_AllQueue
    meta_map = h2.set_index(["c6", "date"])[["t1_adv_pct", "t1_amt_yi"]].to_dict("index")
    l4a = f4_5m[f4_5m["Q_D0_AllQueue"] & (f4_5m["node_rule"] == "L4a_Touch_PIT_MA5") & (f4_5m["exit_rule"] == "X9_Asym_T1Cut_T3")].copy()
    l4a["t1_adv_pct"] = [meta_map.get((c, d), {}).get("t1_adv_pct", 50.0) for c, d in zip(l4a["c6"], l4a["buy_date"])]
    l4a["t1_amt_yi"] = [meta_map.get((c, d), {}).get("t1_amt_yi", 0.0) for c, d in zip(l4a["c6"], l4a["buy_date"])]

    plat_b = []
    for adv_cut in (25.0, 30.0, 35.0, 37.0, 40.0, 45.0, 101.0):
        for amt_cut in (20.0, 25.0, 30.0, 40.0):
            sl = l4a[(l4a["t1_adv_pct"] < adv_cut) & (l4a["t1_amt_yi"] >= amt_cut)]
            by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
            for wn, lo, hi in [("W_07", "2026-07-01", "2026-12-10"), ("W_10", "2026-10-01", "2026-12-10"), ("W_11", "2026-11-01", "2026-12-10")]:
                csp = [d for d in cal_win if lo <= d <= hi]
                hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp]))
                met = te.eval_window(sl, by_dt, [], csp, hsx, stk, lo, hi, compute_strips=True)
                plat_b.append({"adv_lt": adv_cut, "amt_ge": amt_cut, "win": wn, "n": met["n"], "s1_n": met["s1_n"], "wr%": met["wr%"], "avg80%": met["avg80%"], "s1_80x": met["s1_80x"], "s1_st1": met["s1_st1"], "s1_st3": met["s1_st3"]})

    pb_df = pd.DataFrame(plat_b)
    pb_df.to_csv(tc.OUT_DIR / "core30_l4a_breadth_amt_plateau.csv", index=False)
    print("=== Core30 Q_D0 L4a + X9 Breadth x Amt Plateau (W_11 & W_10) ===", flush=True)
    print(pb_df[pb_df["win"].isin(["W_10", "W_11"]) & (pb_df["amt_ge"].isin([20.0, 30.0]))].to_string(index=False))

    # 2. Track 3 Paofu complete node x exit summary on PF00_QueueAll (100% cov) & PF07_MainlineTop20 (Daily0925 100% cov) in W_07
    t3_d = pd.read_csv(tc.OUT_DIR / "track3_daily0925_matrix.csv")
    t3_5 = pd.read_csv(tc.OUT_DIR / "track3_5m_matrix.csv")
    print("\n=== Track 3 PF00_QueueAll (cov=100%) W_07 by Node (Exit=X5_T3Close, X6_T5Close, X7_MA5, X8_MA10) ===", flush=True)
    sub_n = t3_5[(t3_5["pool"] == "PF00_QueueAll") & (t3_5["win"] == "W_07") & (t3_5["exit"].isin(["X3_T1Close", "X5_T3Close", "X6_T5Close", "X7_MA5_TrendHold", "X8_MA10_TrendHold", "X12_Asym_T1Cut_MA10"]))]
    piv = sub_n.pivot(index="node", columns="exit", values="s1_80x").round(4)
    avg_p = sub_n.pivot(index="node", columns="exit", values="avg80%").round(2)
    print("s1_80x:\n", piv.to_string())
    print("avg80%:\n", avg_p.to_string())

    print("\n=== Track 3 Daily0925_FullMkt (cov=100%) W_07 Top Pools x Multi-Period Exits ===", flush=True)
    sub_d = t3_d[(t3_d["win"] == "W_07") & (t3_d["pool"].isin(["PF01_MarginFund5_Amt5", "PF04_NearMA20_0_8", "PF07_MainlineTop20", "PF12_BullML_PM", "PF13_NearMA20_ML_PM"])) & (t3_d["exit"].isin(["X3_T1Close", "X5_T3Close", "X6_T5Close", "X7_MA5_TrendHold", "X8_MA10_TrendHold", "X12_Asym_T1Cut_MA10"]))]
    print(sub_d.pivot(index="pool", columns="exit", values="s1_80x").round(4).to_string())
    print(sub_d.pivot(index="pool", columns="exit", values="avg80%").round(2).to_string())
    print(f"[Step 5 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
