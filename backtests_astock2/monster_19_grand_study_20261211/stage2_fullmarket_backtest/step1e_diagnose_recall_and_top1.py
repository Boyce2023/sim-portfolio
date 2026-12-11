#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1e_diagnose_recall_and_top1.py — Strictly IS+VAL (<=2025-12-31) monster recall blocker audit & Track A/B/C sensitivity."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import load_px_hub, calc_fee_rates  # noqa: E402
from m_pit_hub import load_pit_mats, query_tox_t1_0925  # noqa: E402
from m_exec_eval import trace_trade, build_pool_by_ent, eval_full_d15  # noqa: E402
from step1c_isval_calibrate import build_df_from_mask, score_track_a, score_track_b, score_track_c  # noqa: E402


def audit_13_monsters_isval(px: dict, pit: dict, i_end: int) -> None:
    roster = json.loads(Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/monster_stocks_2019_2025_buwen_roster.json").read_text())["stocks"]
    post21 = [s for s in roster if s["year"] >= 2021 and s["code6"] != "830799"]
    dates = px["dates"][:i_end]
    c2m = px["c2m"]
    tech = px["tech"]
    safe, ld, rfm, fc_rk, st_px = pit["safe_hyg"][:i_end], pit["listed_days"][:i_end], pit["rfm_yi"][:i_end], pit["fc_rk"][:i_end], pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    print("=== 13 MONSTERS DIAGNOSTIC (STRICTLY <= 2025-12-31) ===")
    for s in post21:
        c6, nm = s["code6"], s["name"]
        m = c2m.get(c6, -1)
        if m < 0:
            continue
        w0 = max(0, int(np.searchsorted(dates, f"{s['year']}-01-01", side="left")))
        w1 = min(i_end - 1, int(np.searchsorted(dates, f"{s['year']+1}-02-01", side="right")))
        # find monster run days: ret_20d >= 0.35 or streak >= 2
        ts = [t for t in range(w0, w1) if tech["ret20"][t, m] >= 0.35 or st_px[t, m] >= 2]
        if not ts:
            print(f"  {c6} {nm:8s}: NO wave<=2025 (start_ref={s.get('start_date','?')})")
            continue
        ts_a = [t for t in ts if safe[t,m] and buy_t1[t,m] and rfm[t,m]<=40 and fc_rk[t,m]<=0.70 and ((st_px[t,m]>=2) or (is20[m] and tech["ret1"][t,m]>=0.14))]
        ts_b = [t for t in ts if safe[t,m] and buy_t1[t,m] and rfm[t,m]<=45 and fc_rk[t,m]<=0.70 and ((tech["max_ret20_in_25d"][t,m]>=0.40) or (tech["max_zt20_in_25d"][t,m]>=3)) and 2<=tech["days_since_hi20"][t,m]<=12 and -0.28<=tech["dd_20"][t,m]<=-0.06 and tech["dist_ma20"][t,m]>=-0.03]
        ts_c = [t for t in ts if safe[t,m] and ld[t,m]>=60 and buy_t1[t,m] and rfm[t,m]<=35 and fc_rk[t,m]<=0.70 and tech["brk_120d"][t,m]>=0.94 and tech["ma20_gt_ma60"][t,m]==1 and tech["amt_vs_ma20"][t,m]>=1.4 and tech["ret1"][t,m]>=0.04]
        n_yizi = sum(1 for t in ts if not buy_t1[t, m])
        n_unsafe = sum(1 for t in ts if not safe[t, m])
        rfm_min = np.nanmin(rfm[ts, m])
        print(f"  {c6} {nm:8s}: waveN={len(ts):2d} ({dates[ts[0]]}..{dates[ts[-1]]}) | !buyT1={n_yizi:2d} !safe={n_unsafe:2d} min_rfm={rfm_min:4.1f} | cand A={len(ts_a):2d} B={len(ts_b):2d} C={len(ts_c):2d}")


def check_c_top1_vs_pool(px: dict, pit: dict, i_end: int) -> None:
    tech, safe, ld, rfm, fc_rk = px["tech"], pit["safe_hyg"][:i_end], pit["listed_days"][:i_end], pit["rfm_yi"][:i_end], pit["fc_rk"][:i_end]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    df_c = build_df_from_mask(px, pit, m_c, i_end, "2025-12-31")
    m, sc, tie = score_track_c(df_c, "ALL_1ST")
    cb, cs = calc_fee_rates(80.0)
    sub = df_c[m].copy()
    sub["sc"] = sc[m]
    rets = []
    for r in sub.itertuples():
        _, _, nr, _ = trace_trade(px, int(r.j), int(r.ent_t), i_end - 1, "THICK_20_10_H30", cb, cs)
        rets.append(nr * 100.0)
    sub["r30"] = rets
    is_m = sub["date"] <= "2023-12-31"
    val_m = sub["date"] >= "2024-01-01"
    print("\n=== TRACK C (ALL_1ST) FEATURE SPEARMAN VS THICK_20_10_H30 ===")
    cols = ["sc", "rfm", "fc_rk", "brk_180d", "rturn" if "rturn" in sub else "real_turn", "abps", "dm60", "max_zt20", "prev_avm20", "ret1", "sw2_t4_pct", "mkt_amt_r", "is_20cm"]
    for col in cols:
        if col in sub:
            sp_is = sub.loc[is_m, [col, "r30"]].corr("spearman").iloc[0, 1]
            sp_val = sub.loc[val_m, [col, "r30"]].corr("spearman").iloc[0, 1]
            print(f"  {col:12s}: IS={sp_is:+.4f} | VAL={sp_val:+.4f}")


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    i_end = int(np.searchsorted(px["dates"], "2025-12-31", side="right"))
    audit_13_monsters_isval(px, pit, i_end)
    check_c_top1_vs_pool(px, pit, i_end)
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
