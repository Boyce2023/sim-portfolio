#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_full_d15_matrix.py — Full D15 13x12x6 evaluation, paired-exit mirror & candidate screening."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2b3_data as wd  # noqa: E402
import _w2b3_exits_and_eval as we  # noqa: E402
import _w2b3_fast_eval as wf  # noqa: E402

POOLS = [
    "D0_AllCore30", "D1_StrongUp_FirstDip", "D2_Pullback_2ndWash", "D2b_Pullback_Amt30",
    "D3_TrendCore_MA5_10", "D4a_Breadth_lt35", "D4b_Breadth_lt25", "D4c_Breadth_ge35",
    "D4d_Core30_Breadth_lt35", "D5a_10cm_All", "D5a_10cm_Amt30", "D5b_20cm_All", "D5b_20cm_Amt30",
]


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(wd.OUT_DIR / "step1_cache.pkl", "rb"))
    fills_df: pd.DataFrame = pkg["fills_df"]
    miss_df: pd.DataFrame = pkg["miss_df"]
    stk, cal_all, hs300_map = pkg["stk"], pkg["cal_all"], pkg["hs300_map"]

    cal_slices: dict[str, tuple[list[str], float]] = {}
    for ep_lbl, lo, hi in wf.ALL_EPOCHS:
        csp = [d for d in cal_all if lo <= d <= hi]
        hs_x = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp])) if csp else 1.0
        cal_slices[ep_lbl] = (csp, hs_x)

    rows_out: list[dict[str, Any]] = []
    for (nr, xr), sub_nx in fills_df.groupby(["node_rule", "exit_rule"], sort=False):
        ms_n = miss_df[miss_df["node_rule"] == nr] if not miss_df.empty else miss_df
        for pl in POOLS:
            sub_p = sub_nx[sub_nx[pl]].copy()
            ms_dts = ms_n.loc[ms_n[pl], "buy_date"].tolist() if not ms_n.empty else []
            for er in wf.eval_subset_all_epochs(sub_p, ms_dts, cal_slices, stk):
                rows_out.append({"pool": pl, "node_rule": nr, "exit_rule": xr, **er})

    mdf = pd.DataFrame(rows_out)
    mdf.to_csv(wd.OUT_DIR / "full_d15_matrix.csv", index=False)

    all_ep = mdf[mdf["epoch"] == "ALL"].copy()
    piv_avg = all_ep.pivot_table(index=["pool", "node_rule"], columns="exit_rule", values="avg80%")
    piv_s1 = all_ep.pivot_table(index=["pool", "node_rule"], columns="exit_rule", values="s1_80x")
    exit_deltas = []
    for xr in we.EXIT_RULES:
        if xr == "X3_T1Close" or xr not in piv_avg.columns:
            continue
        diff = (piv_avg[xr] - piv_avg["X3_T1Close"]).dropna()
        exit_deltas.append({
            "exit_rule": xr, "n_pairs": len(diff),
            "mean_avg80_diff_vs_X3_pp": round(float(diff.mean()), 3),
            "win_vs_X3%": round(float((diff > 0).mean() * 100.0), 1),
            "med_s1_ratio_vs_X3": round(float((piv_s1[xr] / piv_s1["X3_T1Close"].clip(lower=1e-6)).median()), 3),
        })
    pd.DataFrame(exit_deltas).to_csv(wd.OUT_DIR / "paired_exit_summary.csv", index=False)

    dip_sub = mdf[~mdf["node_rule"].isin(["B0_0925_OpenDirect", "C1_ChasePop"])]
    p80 = dip_sub.pivot(index=["pool", "node_rule", "exit_rule"], columns="epoch", values="s1_80x")
    p120 = dip_sub.pivot(index=["pool", "node_rule", "exit_rule"], columns="epoch", values="s1_120x")
    pn = dip_sub.pivot(index=["pool", "node_rule", "exit_rule"], columns="epoch", values="n")
    pass_cands = []
    for idx in p80.index:
        r80, r120 = p80.loc[idx], p120.loc[idx]
        if all(r80.get(e, 0.0) > 1.0 for e in ("21_23_IS", "24_25_VAL", "26_OOS", "21_24", "25")) and r120.get("ALL", 0.0) > 1.0:
            pass_cands.append({
                "pool": idx[0], "node_rule": idx[1], "exit_rule": idx[2],
                "ALL_n": int(pn.loc[idx, "ALL"]), "ALL_s1_80x": r80["ALL"], "ALL_s1_120x": r120["ALL"],
                "IS_21_23": r80["21_23_IS"], "VAL_24_25": r80["24_25_VAL"], "OOS_26": r80["26_OOS"],
                "S21_24": r80["21_24"], "S25": r80["25"],
            })

    print(f"[Step 2 DONE in {time.time()-t0:.1f}s] rows={len(mdf):,}, pass_all_splits={len(pass_cands)}")
    print("\n=== PAIRED EXIT DELTA VS X3_T1Close ===")
    print(pd.DataFrame(exit_deltas).to_string(index=False))
    cols_show = ["pool", "node_rule", "exit_rule", "n", "dt_touch%", "cost_vs_open%", "wr%", "avg80%", "paired_d80_pp", "dew_80x", "s1_n", "s1_80x", "s1_120x", "s1_mdd80%", "s1_stripTop1_80x", "s2_80x"]
    top20 = all_ep[~all_ep["node_rule"].isin(["B0_0925_OpenDirect", "C1_ChasePop"])].sort_values("s1_80x", ascending=False).head(20)
    print("\n=== TOP 20 DIP CONFIGS (ALL 2021-2026) ===")
    print(top20[cols_show].to_string(index=False))
    if pass_cands:
        print("\n=== PASS ALL SPLITS CANDIDATES ===")
        print(pd.DataFrame(pass_cands).sort_values("ALL_s1_80x", ascending=False).head(30).to_string(index=False))


if __name__ == "__main__":
    main()
