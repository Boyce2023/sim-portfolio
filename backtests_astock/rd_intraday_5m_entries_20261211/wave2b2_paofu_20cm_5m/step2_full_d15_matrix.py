#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_full_d15_matrix.py — Full D15 8x10x5 evaluation, paired-exit mirror & candidate screening."""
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

import _w2b2_data as wd  # noqa: E402
import _w2b2_signals as ws  # noqa: E402
import _w2b2_exits_and_eval as we  # noqa: E402
import _w2b2_fast_eval as wf  # noqa: E402

POOLS = [
    "U0_AllQueue", "U1_InstTrend_5E", "U2_InstTrend_10E_Core",
    "U3_TrendPullback", "U4_SectorLeader", "U4b_SectorCore",
    "U0_All46k_IncEO1", "U3_Pullback_IncEO1",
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

    # Pre-split fills_df by (node_rule, exit_rule) for rapid pool masking
    rows_out: list[dict[str, Any]] = []
    for (nr, xr), sub_nx in fills_df.groupby(["node_rule", "exit_rule"], sort=False):
        ms_n = miss_df[miss_df["node_rule"] == nr] if not miss_df.empty else miss_df
        for pl in POOLS:
            sub_p = sub_nx[sub_nx[pl]].copy()
            ms_dts = ms_n.loc[ms_n[pl], "buy_date"].tolist() if not ms_n.empty else []
            ep_res = wf.eval_subset_all_epochs(sub_p, ms_dts, cal_slices, stk)
            for er in ep_res:
                rows_out.append({"pool": pl, "node_rule": nr, "exit_rule": xr, **er})

    mdf = pd.DataFrame(rows_out)
    mdf.to_csv(wd.OUT_DIR / "full_d15_matrix.csv", index=False)

    # Paired exit mirror summary on ALL epoch (fixed entry comparison vs X1_T1Close)
    all_ep = mdf[mdf["epoch"] == "ALL"].copy()
    piv_avg = all_ep.pivot_table(index=["pool", "node_rule"], columns="exit_rule", values="avg80%")
    piv_s1 = all_ep.pivot_table(index=["pool", "node_rule"], columns="exit_rule", values="s1_80x")
    exit_deltas = []
    for xr in we.EXIT_RULES:
        if xr == "X1_T1Close" or xr not in piv_avg.columns:
            continue
        diff = (piv_avg[xr] - piv_avg["X1_T1Close"]).dropna()
        exit_deltas.append({
            "exit_rule": xr, "n_pairs": len(diff),
            "mean_avg80_diff_pp": round(float(diff.mean()), 3),
            "win_vs_X1%": round(float((diff > 0).mean() * 100.0), 1),
            "mean_s1_ratio": round(float((piv_s1[xr] / piv_s1["X1_T1Close"].clip(lower=1e-6)).median()), 3),
        })
    pd.DataFrame(exit_deltas).to_csv(wd.OUT_DIR / "paired_exit_summary.csv", index=False)

    # Screen intraday (non-B0) configs across 3-split robustness
    intra_piv = mdf[mdf["node_rule"] != "B0_0925_OpenDirect"].pivot(index=["pool", "node_rule", "exit_rule"], columns="epoch", values="s1_80x")
    intra_120 = mdf[mdf["node_rule"] != "B0_0925_OpenDirect"].pivot(index=["pool", "node_rule", "exit_rule"], columns="epoch", values="s1_120x")
    pass_cands = []
    for idx in intra_piv.index:
        r80, r120 = intra_piv.loc[idx], intra_120.loc[idx]
        if all(r80.get(e, 0.0) > 1.0 for e in ("21_23_IS", "24_25_VAL", "26_OOS", "21_24", "25")) and r120.get("ALL", 0.0) > 1.0:
            pass_cands.append({"pool": idx[0], "node_rule": idx[1], "exit_rule": idx[2], "ALL_s1_80x": r80["ALL"], "ALL_s1_120x": r120["ALL"]})

    print(f"[Step 2 DONE in {time.time()-t0:.1f}s] total rows={len(mdf):,}, pass_all_splits={len(pass_cands)}")
    print("\n=== PAIRED EXIT DELTA VS X1_T1Close ===")
    print(pd.DataFrame(exit_deltas).to_string(index=False))

    eo0_intra = all_ep[(all_ep["pool"].isin(["U0_AllQueue", "U1_InstTrend_5E", "U2_InstTrend_10E_Core", "U3_TrendPullback", "U4_SectorLeader", "U4b_SectorCore"])) & (all_ep["node_rule"] != "B0_0925_OpenDirect")]
    top15 = eo0_intra.sort_values("s1_80x", ascending=False).head(15)
    cols_show = ["pool", "node_rule", "exit_rule", "n", "miss_zt%", "wr%", "avg80%", "paired_d80_pp", "dew_80x", "s1_n", "s1_80x", "s1_120x", "s1_mdd80%", "s2_80x"]
    print("\n=== TOP 15 EO0 INTRADAY CONFIGS (ALL 2021-2026) ===")
    print(top15[cols_show].to_string(index=False))
    if pass_cands:
        print("\n=== PASS ALL SPLITS CANDIDATES ===")
        print(pd.DataFrame(pass_cands).sort_values("ALL_s1_80x", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
