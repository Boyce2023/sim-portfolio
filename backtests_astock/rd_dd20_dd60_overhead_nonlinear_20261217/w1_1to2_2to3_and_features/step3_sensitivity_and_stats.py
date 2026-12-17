#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_sensitivity_and_stats.py — Parameter perturbation & exact stats check for W1."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

RD_OUT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217")
W1_OUT = RD_OUT / "w1_1to2_2to3_and_features"


def main() -> None:
    df = pd.read_parquet(RD_OUT / "s61_overhead_features_all.parquet")
    s1 = df[df["strategy_id"] == "s_1to2"].copy()

    # Parameter perturbation grid on Nonlin_C_PureDD:
    # pen = (-pen20_deep if dd20 < -0.35 else (-pen20_mid if dd20 < thr20 else 0)) + (-pen60_deep if dd60 < -0.35 else (-pen60_mid if dd60 < thr60 else 0))
    rows = []
    for thr20 in (-0.22, -0.25, -0.28):
        for scale in (0.7, 1.0, 1.3):
            p20_m = round(20.0 * scale, 1)
            p20_d = round(45.0 * scale, 1)
            p60_m = round(8.0 * scale, 1)
            p60_d = round(15.0 * scale, 1)
            pen = (
                np.where(s1["dd20_hl"] < -0.35, -p20_d, np.where(s1["dd20_hl"] < thr20, -p20_m, 0.0))
                + np.where(s1["dd60_hl"] < -0.35, -p60_d, np.where(s1["dd60_hl"] < -0.25, -p60_m, 0.0))
            )
            kept = (s1["orig_score"] + pen) >= 304.8
            for pname, pm in [("IS", s1["buy_date"] < "2025-01-01"), ("OOS", s1["buy_date"] >= "2025-01-01")]:
                d = s1[pm]
                k = d[kept[pm]]
                p = d[~kept[pm]]
                rows.append({
                    "thr20": thr20, "scale": scale, "period": pname,
                    "base_N": len(d), "base_m80": round(d["net_ret_080"].mean() * 100, 2),
                    "kept_N": len(k), "kept_WR": round((k["net_ret_080"] > 0).mean() * 100, 2),
                    "kept_m80": round(k["net_ret_080"].mean() * 100, 2),
                    "push_N": len(p),
                    "push_m80": round(p["net_ret_080"].mean() * 100, 2) if len(p) else np.nan,
                    "delta_m80": round((k["net_ret_080"].mean() - d["net_ret_080"].mean()) * 100, 2),
                })
    pert = pd.DataFrame(rows)
    pert.to_csv(W1_OUT / "s1to2_param_perturbation.csv", index=False)
    print("=== s_1to2 Parameter Perturbation ===")
    print(pert.to_string(index=False))

    # Print key bins with p-values from overhead_bins_1to2_2to3_is_oos.csv
    bins = pd.read_csv(W1_OUT / "overhead_bins_1to2_2to3_is_oos.csv")
    for sid in ("s_1to2", "s_2to3"):
        print(f"\n=== {sid} dd20_hl / dd60_hl / overhead_amt_ratio_60d full stats ===")
        sub = bins[(bins["strategy_id"] == sid) & (bins["feature"].isin(["dd20_hl", "dd60_hl", "overhead_amt_ratio_60d"])) & (bins["period"].isin(["IS_2021_2024", "OOS_2025_2026", "OOS_2026_ONLY"]))]
        print(sub[["period", "feature", "bin", "N", "WR_pct", "mean_80bps_pct", "mean_120bps_pct", "median_80bps_pct", "payoff_ratio_80bps", "L5_pct", "L8_pct", "p_ttest", "p_mwu"]].to_string(index=False))


if __name__ == "__main__":
    main()
