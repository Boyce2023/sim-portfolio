#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_market_regime_3m.py — Recent 2-3M market regime anatomy through 2026-12-21."""
from __future__ import annotations

import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules

OUT = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SFC = SIM / "data/feature_store/stock_flow_chip_pit.parquet"


def main() -> None:
    cols = ["date", "code6", "is_st", "is_zt", "streak", "ret", "open_ret", "amt_yi", "float_mv_yi"]
    df = pd.read_parquet(SFC, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df = df[df["date"] >= "2025-01-01"].copy()
    df["is_20"] = df["code6"].astype(str).str.startswith(("300", "301", "688", "689"))
    df["is_30"] = df["code6"].astype(str).str.startswith(("4", "8", "92"))
    df = df[~df["is_30"]].copy()

    # Daily market turnover & max streak
    dm = df.groupby("date", as_index=False).agg(
        mkt_T=("amt_yi", lambda s: float(s.sum()) / 10000.0),
        zt_cnt=("is_zt", lambda s: int(s.fillna(False).sum())),
        max_b=("streak", lambda s: int(s.fillna(0).max())),
    )

    # Next trading day open_ret & close ret for ZT stocks
    df = df.sort_values(["code6", "date"]).reset_index(drop=True)
    df["next_ret"] = df.groupby("code6")["ret"].shift(-1)
    df["next_open"] = df.groupby("code6")["open_ret"].shift(-1)
    df["next_zt"] = df.groupby("code6")["is_zt"].shift(-1)

    zt = df[(df["is_zt"] == True) & (~df["is_st"].fillna(False)) & df["next_ret"].notna()].copy()
    zt10 = zt[~zt["is_20"]]
    zt20 = zt[zt["is_20"]]

    windows = [
        ("2025_FULL", "2025-01-01", "2025-12-31"),
        ("2026_M1_M8", "2026-01-01", "2026-09-21"),
        ("RECENT_3M", "2026-09-22", "2026-12-21"),
        ("RECENT_2M", "2026-10-22", "2026-12-21"),
        ("RECENT_1M", "2026-11-22", "2026-12-21"),
    ]
    rows = []
    for wn, lo, hi in windows:
        m = dm[(dm["date"] >= lo) & (dm["date"] <= hi)]
        z1 = zt10[(zt10["date"] >= lo) & (zt10["date"] <= hi)]
        z2 = zt20[(zt20["date"] >= lo) & (zt20["date"] <= hi)]
        b1 = z1[z1["streak"] == 1]
        b2 = z1[z1["streak"] == 2]
        b3 = z1[z1["streak"] == 3]
        b4p = z1[z1["streak"] >= 4]
        small = b1[b1["float_mv_yi"] < 50.0]
        big = b1[b1["float_mv_yi"] >= 100.0]
        ho = b1[b1["next_open"] >= 0.03]
        lo_op = b1[b1["next_open"] <= 0.0]
        rows.append({
            "window": wn, "days": len(m), "mkt_T_avg": round(m["mkt_T"].mean(), 2),
            "pct_days_le18T": round((m["mkt_T"] <= 1.85).mean() * 100, 1),
            "zt_avg": round(m["zt_cnt"].mean(), 1), "max_b_med": round(m["max_b"].median(), 1),
            "1to2_zt%": round(b1["next_zt"].fillna(False).mean() * 100, 1),
            "1to2_ret%": round(b1["next_ret"].mean() * 100, 2),
            "2to3_zt%": round(b2["next_zt"].fillna(False).mean() * 100, 1),
            "2to3_ret%": round(b2["next_ret"].mean() * 100, 2),
            "3to4_zt%": round(b3["next_zt"].fillna(False).mean() * 100, 1),
            "4p_ret%": round(b4p["next_ret"].mean() * 100, 2),
            "20cm_ret%": round(z2["next_ret"].mean() * 100, 2),
            "1b_small_ret%": round(small["next_ret"].mean() * 100, 2),
            "1b_big_ret%": round(big["next_ret"].mean() * 100, 2),
            "1b_ho_ret%": round(ho["next_ret"].mean() * 100, 2),
            "1b_lo_ret%": round(lo_op["next_ret"].mean() * 100, 2),
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "market_regime_3m.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
