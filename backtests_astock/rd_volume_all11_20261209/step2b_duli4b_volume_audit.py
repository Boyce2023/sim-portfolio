#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_duli4b_volume_audit.py — Deep audit of all 4 volume classes on 独立四板 (Oct15..Dec8 & 2025 vs 2026 vs 2021-2025)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
OUT_DIR = Path(__file__).resolve().parent


def _spearman(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    m = x.notna() & y.notna()
    n = int(m.sum())
    if n < 4 or x[m].nunique() < 3:
        return np.nan, n
    return float(x[m].rank().corr(y[m].rank())), n


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "duli_4b_volume_pit.parquet")
    # 1. Exact Oct15..Dec08 cases (op < 5, hi < 9.5)
    oct15 = df[(df["date"] >= "2026-10-15") & (df["date"] <= "2026-12-08") & (df["op_ret"] < 5.0) & (df["hi_ret"] < 9.5)].sort_values("date").copy()
    cols_show = ["date", "code6", "name", "op_ret", "hi_ret", "cl_ret", "amt_yi", "prev_amt_yi",
                 "real_turn", "turn_pct", "amt_ratio_20d", "amt_ratio_5d_ex", "amt_ratio_1d", "t1_cl_ret", "t1_hi_ret", "zt_ride_net15"]
    oct15_out = oct15[cols_show].round(2)
    oct15_out.to_csv(OUT_DIR / "duli4b_oct15_cases.csv", index=False)
    print(f"=== 独立四板 适用期 2026-10-15..12-08 (op<5, hi<9.5, n={len(oct15_out)}) ===")
    print(oct15_out.to_string(index=False))

    # 2. 4-Class IC comparison across pools & periods
    base_oh = (df["op_ret"] < 5.0) & (df["hi_ret"] < 9.5)
    pools = [
        ("Oct15_AllBreak_op5_hi95", base_oh & (df["date"] >= "2026-10-15")),
        ("Oct15_Green_op5_hi95", base_oh & (df["cl_ret"] < 0) & (df["date"] >= "2026-10-15")),
        ("2025_IS_Green", base_oh & (df["cl_ret"] < 0) & (df["date"].str[:4] == "2025")),
        ("2026_OOS_Green", base_oh & (df["cl_ret"] < 0) & (df["date"].str[:4] == "2026")),
        ("21_25_DEV_Green", base_oh & (df["cl_ret"] < 0) & (df["date"] < "2026-01-01")),
        ("2025_IS_AllBreak", base_oh & (df["date"].str[:4] == "2025")),
        ("2026_OOS_AllBreak", base_oh & (df["date"].str[:4] == "2026")),
        ("21_25_DEV_AllBreak", base_oh & (df["date"] < "2026-01-01")),
    ]
    factors = [
        ("A_amt_yi", "amt_yi"), ("A_prev_amt_yi", "prev_amt_yi"),
        ("B_real_turn", "real_turn"), ("B_turn_pct", "turn_pct"), ("B_prev_rturn", "prev_real_turn"),
        ("C_amt_ratio_20d", "amt_ratio_20d"), ("C_amt_ratio_5d_ex", "amt_ratio_5d_ex"), ("C_amt_ratio_1d", "amt_ratio_1d"),
    ]
    ic_rows = []
    for pnm, pm in pools:
        sub = df[pm]
        for fnm, col in factors:
            r_t1, n = _spearman(sub[col], sub["t1_cl_ret"])
            r_hi, _ = _spearman(sub[col], sub["t1_hi_ret"])
            r_rd, _ = _spearman(sub[col], sub["zt_ride_net15"])
            ic_rows.append({"pool": pnm, "n": n, "factor": fnm, "ic_t1cl": round(r_t1, 4) if pd.notna(r_t1) else np.nan,
                            "ic_t1hi": round(r_hi, 4) if pd.notna(r_hi) else np.nan,
                            "ic_ztride": round(r_rd, 4) if pd.notna(r_rd) else np.nan})
    ic_df = pd.DataFrame(ic_rows)
    ic_df.to_csv(OUT_DIR / "duli4b_4class_ic_comparison.csv", index=False)

    # 3. Threshold sweep on Green & AllBreak across 2025 IS, 2026 OOS, Oct15+, and 21-25 DEV
    cut_defs = [
        ("A_amt>=5亿", df["amt_yi"] >= 5.0), ("A_amt>=8亿", df["amt_yi"] >= 8.0), ("A_amt>=10亿", df["amt_yi"] >= 10.0), ("A_amt>=15亿", df["amt_yi"] >= 15.0),
        ("B_rturn>=30%", df["real_turn"] >= 30.0), ("B_rturn>=35%", df["real_turn"] >= 35.0), ("B_rturn>=40%", df["real_turn"] >= 40.0), ("B_rturn>=45%", df["real_turn"] >= 45.0), ("B_rturn>=50%", df["real_turn"] >= 50.0),
        ("B_nturn>=20%", df["turn_pct"] >= 20.0), ("B_nturn>=25%", df["turn_pct"] >= 25.0), ("B_nturn>=30%", df["turn_pct"] >= 30.0), ("B_nturn>=35%", df["turn_pct"] >= 35.0),
        ("C_r20>=2.0x", df["amt_ratio_20d"] >= 2.0), ("C_r20>=3.0x", df["amt_ratio_20d"] >= 3.0), ("C_r20>=4.0x", df["amt_ratio_20d"] >= 4.0),
        ("C_r5ex>=2.0x", df["amt_ratio_5d_ex"] >= 2.0), ("C_r5ex>=3.0x", df["amt_ratio_5d_ex"] >= 3.0),
        ("C_r1d>=1.2x", df["amt_ratio_1d"] >= 1.2), ("C_r1d>=1.5x", df["amt_ratio_1d"] >= 1.5), ("C_r1d>=2.0x", df["amt_ratio_1d"] >= 2.0),
        ("C_r1d<1.0x(缩)", df["amt_ratio_1d"] < 1.0),
    ]
    cut_rows = []
    for sub_tag, sm in [("Green_op5_hi95", base_oh & (df["cl_ret"] < 0)), ("AllBreak_op5_hi95", base_oh)]:
        for cnm, cm in cut_defs:
            rec = {"pool": sub_tag, "cut": cnm}
            for ptag, pm in [("pOct15", df["date"] >= "2026-10-15"), ("p2025", df["date"].str[:4] == "2025"),
                             ("p2026", df["date"].str[:4] == "2026"), ("pDEV", df["date"] < "2026-01-01")]:
                g = df[sm & pm]
                g1, g0 = g[cm[g.index]], g[~cm[g.index]]
                rec[f"{ptag}_n1"] = len(g1); rec[f"{ptag}_n0"] = len(g0)
                rec[f"{ptag}_cl1"] = round(float(g1["t1_cl_ret"].mean()), 2) if len(g1) else np.nan
                rec[f"{ptag}_cl0"] = round(float(g0["t1_cl_ret"].mean()), 2) if len(g0) else np.nan
                rec[f"{ptag}_rd1"] = round(float(g1["zt_ride_net15"].mean()), 2) if len(g1) else np.nan
                rec[f"{ptag}_rd0"] = round(float(g0["zt_ride_net15"].mean()), 2) if len(g0) else np.nan
                rec[f"{ptag}_wr1"] = round(float((g1["t1_cl_ret"] > 0).mean() * 100), 1) if len(g1) else np.nan
                rec[f"{ptag}_wr0"] = round(float((g0["t1_cl_ret"] > 0).mean() * 100), 1) if len(g0) else np.nan
            cut_rows.append(rec)
    cdf = pd.DataFrame(cut_rows)
    cdf.to_csv(OUT_DIR / "duli4b_buckets_and_cuts.csv", index=False)

    print("\n=== 独立四板 Green(收绿) 核心阈值 2025 vs 2026 vs Oct15 对比 (T+1收 / 涨停骑乘净15bps) ===")
    g_show = cdf[cdf["pool"] == "Green_op5_hi95"]
    for r in g_show.itertuples(index=False):
        print(f"  {r.cut:14s} | Oct15({r.pOct15_n1:2d}/{r.pOct15_n0:2d}) cl={r.pOct15_cl1:+.1f}/{r.pOct15_cl0:+.1f} rd={r.pOct15_rd1:+.1f}/{r.pOct15_rd0:+.1f} | "
              f"25({r.p2025_n1:2d}/{r.p2025_n0:2d}) cl={r.p2025_cl1:+.1f}/{r.p2025_cl0:+.1f} rd={r.p2025_rd1:+.1f}/{r.p2025_rd0:+.1f} | "
              f"26({r.p2026_n1:2d}/{r.p2026_n0:2d}) cl={r.p2026_cl1:+.1f}/{r.p2026_cl0:+.1f} rd={r.p2026_rd1:+.1f}/{r.p2026_rd0:+.1f} wr={r.p2026_wr1}/{r.p2026_wr0}")


if __name__ == "__main__":
    main()
