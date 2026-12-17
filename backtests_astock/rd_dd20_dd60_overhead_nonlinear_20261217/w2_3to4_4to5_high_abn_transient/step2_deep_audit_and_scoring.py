#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_deep_audit_and_scoring.py — Collinearity check (U01 vs dd20/overhead), scoring simulation on s_3to4/s_high/s_4to5, and leg checks."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_DIR = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
FEAT_PQ = RD_DIR / "s61_overhead_features_all.parquet"
OUT_DIR = RD_DIR / "w2_3to4_4to5_high_abn_transient"

COLS = [
    "strategy_id", "sig_date", "buy_date", "exit_date", "code6", "name",
    "gross_ret", "net_ret_080", "net_ret_120", "orig_score", "orig_tier",
    "dd20_hl", "dd30_hl", "dd60_hl", "pos20_cc", "pos20_hl", "pos60_cc",
    "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "overhead_real_turn_20d",
    "days_since_peak_20d", "days_since_peak_60d", "runup_20d_hl", "zt_cnt_20d",
]


def eval_slice(sub: pd.DataFrame) -> dict[str, Any]:
    if sub.empty:
        return {"N": 0, "WR_120": np.nan, "avg_080": np.nan, "avg_120": np.nan, "med_120": np.nan, "L8_rate": np.nan}
    r120 = sub["net_ret_120"].to_numpy(float)
    r080 = sub["net_ret_080"].to_numpy(float)
    return {
        "N": int(len(sub)),
        "WR_120": round(float(np.mean(r120 > 0) * 100.0), 2),
        "avg_080": round(float(np.mean(r080) * 100.0), 3),
        "avg_120": round(float(np.mean(r120) * 100.0), 3),
        "med_120": round(float(np.median(r120) * 100.0), 3),
        "L8_rate": round(float(np.mean(r120 <= -0.08) * 100.0), 2),
    }


def main() -> None:
    df = pd.read_parquet(FEAT_PQ, columns=COLS)
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]

    # 1. s_3to4 collinearity + candidate nonlinear scoring schemes
    s34 = df[df["strategy_id"] == "s_3to4"].copy().sort_values("buy_date").reset_index(drop=True)
    s34["period"] = np.where(s34["buy_date"] < "2025-01-01", "IS_21_24", "OOS_25_26")
    s34["u01_on"] = s34["pos20_cc"] <= 0.50

    # Define candidate nonlinear adjustments for s_3to4 (all strictly causal on ws_date)
    mid_dd = (s34["dd20_hl"] <= -0.10) & (s34["dd20_hl"] >= -0.25)
    mid_dd_18 = (s34["dd20_hl"] <= -0.10) & (s34["dd20_hl"] > -0.18)
    mid_dd_25 = (s34["dd20_hl"] <= -0.18) & (s34["dd20_hl"] >= -0.25)
    oh50 = s34["overhead_amt_ratio_20d"] >= 0.50
    oh65 = s34["overhead_amt_ratio_20d"] >= 0.65

    schemes_34 = {
        "S0_Base": np.zeros(len(s34)),
        # Cancel U01 +5 bonus when in mid-trap (-25% <= dd20 <= -10%)
        "S1_NoU01_MidDD": np.where(mid_dd & s34["u01_on"], -5.0, 0.0),
        # Nonlinear deduction on mid-trap (-25%..-10%) & u01_on (-10 pts, i.e., net -5 vs no U01)
        "S2_MidDD_U01_m10": np.where(mid_dd & s34["u01_on"], -10.0, 0.0),
        "S3_MidDD_U01_m15": np.where(mid_dd & s34["u01_on"], -15.0, 0.0),
        # Nonlinear tiering across all mid-trap (-25%..-10%) with overhead >= 50%: -12 (if u01) or -8 (all)
        "S4_MidDD_OH50_m10": np.where(mid_dd & oh50, -10.0, 0.0),
        "S5_MidDD_OH65_m12": np.where(mid_dd & oh65, -12.0, 0.0),
        # Asymmetric nonlinear: -10 in B2 (-18..-10), -12 in B3 (-25..-18), 0 in B1 & B4/B5 (<-25%), +0 in B4/B5
        "S6_NL_Ushape_m10_m12": np.where(mid_dd_18 & oh50, -10.0, np.where(mid_dd_25 & oh50, -12.0, 0.0)),
        # Hard veto mid-trap + U01
        "S7_HardCut_MidDD_U01": np.where(mid_dd & s34["u01_on"], -99.0, 0.0),
        # Hard veto mid-trap + OH50
        "S8_HardCut_MidDD_OH50": np.where(mid_dd & oh50, -99.0, 0.0),
    }

    sc_rows = []
    for name, adj in schemes_34.items():
        new_sc = s34["orig_score"] + adj
        kept = new_sc >= 90.0
        dropped = ~kept
        for pname, pmask in (
            ("ALL", np.ones(len(s34), dtype=bool)),
            ("IS_21_24", s34["period"] == "IS_21_24"),
            ("OOS_25_26", s34["period"] == "OOS_25_26"),
            ("Y2026", s34["buy_date"] >= "2026-01-01"),
        ):
            sub_all = s34[pmask]
            sub_keep = s34[pmask & kept]
            sub_drop = s34[pmask & dropped]
            mk = eval_slice(sub_keep)
            md = eval_slice(sub_drop)
            mb = eval_slice(sub_all)
            pw = np.nan
            if len(sub_keep) >= 2 and len(sub_drop) >= 2:
                _, pw = stats.ttest_ind(sub_keep["net_ret_120"], sub_drop["net_ret_120"], equal_var=False)
            sc_rows.append({
                "strategy_id": "s_3to4", "scheme": name, "period": pname,
                "base_N": mb["N"], "base_WR": mb["WR_120"], "base_120": mb["avg_120"],
                "keep_N": mk["N"], "keep_WR": mk["WR_120"], "keep_080": mk["avg_080"], "keep_120": mk["avg_120"], "keep_L8": mk["L8_rate"],
                "drop_N": md["N"], "drop_WR": md["WR_120"], "drop_120": md["avg_120"], "drop_L8": md["L8_rate"],
                "delta_keep_vs_base": round(mk["avg_120"] - mb["avg_120"], 3) if pd.notna(mk["avg_120"]) else np.nan,
                "p_keep_vs_drop": round(float(pw), 4) if pd.notna(pw) else np.nan,
            })
    sc_df = pd.DataFrame(sc_rows)
    sc_df.to_csv(OUT_DIR / "w2_collinearity_and_scoring_test.csv", index=False)

    print("=== s_3to4 SCORING SCHEMES (IS vs OOS vs Y2026) ===")
    print(sc_df[sc_df["period"].isin(["IS_21_24", "OOS_25_26", "Y2026"])][
        ["scheme", "period", "keep_N", "keep_WR", "keep_120", "drop_N", "drop_WR", "drop_120", "delta_keep_vs_base", "p_keep_vs_drop"]
    ].to_string(index=False))

    # Print exact dropped trades for S2_MidDD_U01_m10 and S6_NL_Ushape_m10_m12
    for sname in ("S1_NoU01_MidDD", "S2_MidDD_U01_m10", "S6_NL_Ushape_m10_m12"):
        adj = schemes_34[sname]
        dr = s34[(s34["orig_score"] + adj) < 90.0]
        print(f"\n--- {sname} dropped trades (N={len(dr)}) ---")
        print(dr[["period", "buy_date", "code6", "name", "orig_score", "pos20_cc", "dd20_hl", "overhead_amt_ratio_20d", "zt_cnt_20d", "net_ret_120"]].to_string(index=False))

    # 2. Check s_high candidate bonus/penalty on B1_0_m10 (dd20_hl > -10%)
    sh = df[df["strategy_id"] == "s_high"].copy().sort_values("buy_date").reset_index(drop=True)
    sh["period"] = np.where(sh["buy_date"] < "2025-01-01", "IS_21_24", "OOS_25_26")
    print("\n=== s_high ALL TRADES (N=30) ===")
    print(sh[["period", "buy_date", "code6", "name", "orig_score", "dd20_hl", "dd60_hl", "overhead_amt_ratio_20d", "runup_20d_hl", "net_ret_120"]].to_string(index=False))

    # 3. Check s_4to5 all trades in IS vs OOS
    s45 = df[df["strategy_id"] == "s_4to5"].copy().sort_values("buy_date").reset_index(drop=True)
    s45["period"] = np.where(s45["buy_date"] < "2025-01-01", "IS_21_24", "OOS_25_26")
    print("\n=== s_4to5 SUMMARY BY DD20 <= -10% vs > -10% ===")
    for pname, g in s45.groupby("period"):
        for lbl, c in (("dd20>-10%", g["dd20_hl"] > -0.10), ("dd20<=-10%", g["dd20_hl"] <= -0.10), ("dd20[-25,-10]", g["dd20_hl"].between(-0.25, -0.10))):
            print(pname, lbl, eval_slice(g[c]))

    # 4. Print s_abn12 leg split summary
    abn_leg = pd.read_csv(OUT_DIR / "w2_abn12_leg_split_dd.csv")
    print("\n=== s_abn12 & s_abn12_ge13T LEG SPLIT (dd20_hl & dd20_hl_sig) ===")
    print(abn_leg[abn_leg["feature"].isin(["dd20_hl", "dd20_hl_sig"]) & (abn_leg["period"].isin(["IS_21_24", "OOS_25_26", "ALL"]))][
        ["strategy_id", "leg", "period", "feature", "bucket", "N", "WR_120", "avg_120", "L8_rate"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
