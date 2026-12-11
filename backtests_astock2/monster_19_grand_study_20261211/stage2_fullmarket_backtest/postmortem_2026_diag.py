#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""postmortem_2026_diag.py — Purely explanatory post-mortem on why frozen Tracks A/B/C missed 2026 top gainers & lost in OOS26."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import load_px_hub  # noqa: E402
from m_pit_hub import load_pit_mats  # noqa: E402


def main() -> None:
    core = json.loads((OUT_DIR / "stage2_core_results.json").read_text())
    top15 = core["live_2026_top15_gainers"]
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i1 = len(dates) - 1
    tech, safe, rfm, fc_rk, st_px = px["tech"], pit["safe_hyg"], pit["rfm_yi"], pit["fc_rk"], pit["streak_sfc"]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:]

    print("=== 2026 LIVE TOP 15 MONSTERS BLOCKER POST-MORTEM ===")
    for g in top15:
        c6 = g["code6"]
        m = px["c2m"].get(c6, -1)
        ts = range(i0, i1)
        rfm_v = float(rfm[i0, m])
        fc_v = float(fc_rk[i0, m])
        fc_med = float(np.nanmedian(fc_rk[i0:i1+1, m]))
        n_safe = sum(1 for t in ts if safe[t, m])
        n_buy = sum(1 for t in ts if buy_t1[t, m])
        n_st2 = sum(1 for t in ts if st_px[t, m] >= 2)
        max_st = int(np.nanmax(st_px[i0:i1+1, m]))
        n_b_pre = sum(1 for t in ts if safe[t,m] and buy_t1[t,m] and rfm[t,m]<=45 and fc_rk[t,m]<=0.70 and ((tech["max_ret20_in_25d"][t,m]>=0.40) or (tech["max_zt20_in_25d"][t,m]>=3)) and 2<=tech["days_since_hi20"][t,m]<=12 and -0.28<=tech["dd_20"][t,m]<=-0.06 and tech["dist_ma20"][t,m]>=-0.03)
        n_c_pre = sum(1 for t in ts if safe[t,m] and buy_t1[t,m] and rfm[t,m]<=35 and fc_rk[t,m]<=0.70 and tech["brk_120d"][t,m]>=0.94 and tech["ma20_gt_ma60"][t,m]==1 and tech["amt_vs_ma20"][t,m]>=1.4 and tech["ret1"][t,m]>=0.04)
        print(f"  {c6} {g['name']:6s} +{g['max_run_pct']:5.1f}% | jan_rfm={rfm_v:4.1f} fc_jan={fc_v:.2f} fc_med={fc_med:.2f} | maxSt={max_st} nSt2={n_st2:2d} safe={n_safe:3d}/{i1-i0} | preB={n_b_pre:2d} preC={n_c_pre:2d}")

    print("\n=== 2026 OOS SUB-PERIOD DECOMPOSITION (80bps EW_Top1) ===")
    for tk in ("TrackA", "TrackB", "TrackC"):
        tdf = pd.read_csv(OUT_DIR / f"{tk.lower()}_trades_80bps.csv")
        sub = tdf[(tdf["port"] == "EW_Top1") & (tdf["entry_date"] >= "2026-01-01")].copy()
        sub["q"] = pd.to_datetime(sub["entry_date"]).dt.to_period("Q").astype(str)
        grp = sub.groupby("q").agg(n=("ret", "size"), wr=("ret", lambda x: (x > 0).mean() * 100), mean_pct=("ret", lambda x: x.mean() * 100), med_pct=("ret", lambda x: x.median() * 100))
        print(f"  [{tk}] " + " | ".join(f"{q}:n={int(r.n)},WR={r.wr:.0f}%,avg={r.mean_pct:+.1f}%" for q, r in grp.iterrows()))


if __name__ == "__main__":
    main()
