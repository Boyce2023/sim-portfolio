#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1d_polish_isval.py — Strictly IS+VAL (<=2025-12-31) exit/threshold polish & monster recall."""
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

from m_px_hub import load_px_hub  # noqa: E402
from m_pit_hub import load_pit_mats  # noqa: E402
from m_exec_eval import build_pool_by_ent, eval_full_d15  # noqa: E402
from step1c_isval_calibrate import build_df_from_mask, score_track_a, score_track_b, score_track_c, _eval_and_print  # noqa: E402


def check_recall(label: str, df: pd.DataFrame, m: np.ndarray, sc: np.ndarray, thr: float, pool: dict[int, list[int]]) -> None:
    roster = json.loads((Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/monster_stocks_2019_2025_buwen_roster.json")).read_text())["stocks"]
    post21 = [s for s in roster if s["year"] >= 2021 and s["code6"] != "830799"]
    m_pass = m & (sc >= thr)
    sub = df[m_pass]
    top1_rows = [rids[0] for rids in pool.values()]
    sub_t1 = df.iloc[top1_rows] if top1_rows else df.iloc[:0]
    hit_pool, hit_t1 = [], []
    for s in post21:
        c6, yr, nm = s["code6"], s["year"], s["name"]
        d0, d1 = f"{yr}-01-01", f"{yr+1}-03-31"
        p_h = sub[(sub["code6"] == c6) & (sub["date"] >= d0) & (sub["date"] <= d1)]
        t_h = sub_t1[(sub_t1["code6"] == c6) & (sub_t1["date"] >= d0) & (sub_t1["date"] <= d1)]
        if len(p_h):
            hit_pool.append(f"{nm}({p_h.iloc[0]['date']})")
        if len(t_h):
            hit_t1.append(f"{nm}({t_h.iloc[0]['date']})")
    print(f"  [Recall {label}] Pool={len(hit_pool)}/13: {', '.join(hit_pool)}")
    print(f"  [Recall {label}] Top1={len(hit_t1)}/13: {', '.join(hit_t1)}")


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    dates = px["dates"]
    i_end = int(np.searchsorted(dates, "2025-12-31", side="right"))
    tech, safe, ld, rfm, fc_rk, st_px = px["tech"], pit["safe_hyg"][:i_end], pit["listed_days"][:i_end], pit["rfm_yi"][:i_end], pit["fc_rk"][:i_end], pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    # Track A polish: check p85/p90 & THICK_20_10_H30 / NON_ZT
    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 40.0) & (fc_rk <= 0.70) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14)))
    df_a = build_df_from_mask(px, pit, m_a, i_end, "2025-12-31")
    print("=== TRACK A POLISH (IS+VAL) ===")
    for md in ("ALL", "EARLY", "20CM"):
        m, sc, tie = score_track_a(df_a, md)
        for q in (70, 85, 92):
            tv = float(np.nanpercentile(sc[m], q))
            for ex in ("THICK_20_10_H20", "THICK_20_10_H30"):
                r = _eval_and_print(f"A_{md}_p{q}({tv:.0f})", df_a, m, sc, tie, tv, ex, px, i_end)
                if q == 70 and ex == "THICK_20_10_H20" and md in ("ALL", "EARLY"):
                    check_recall(f"A_{md}_p{q}", df_a, m, sc, tv, r["pool"])

    # Track B polish: test WAVE_MA10_H25 & THICK_20_10_H30 across p80, p85, p90, p94
    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03)
    df_b = build_df_from_mask(px, pit, m_b, i_end, "2025-12-31")
    print("\n=== TRACK B POLISH (IS+VAL) ===")
    for md in ("REBOUND", "SHRINK_DIP", "HYBRID"):
        m, sc, tie = score_track_b(df_b, md)
        for q in (75, 85, 92, 95):
            tv = float(np.nanpercentile(sc[m], q))
            for ex in ("THICK_20_10_H20", "WAVE_MA10_H25"):
                r = _eval_and_print(f"B_{md}_p{q}({tv:.0f})", df_b, m, sc, tie, tv, ex, px, i_end)
                if q == 85 and ex == "WAVE_MA10_H25":
                    check_recall(f"B_{md}_p{q}", df_b, m, sc, tv, r["pool"])

    # Track C polish: check p85, p92 & THICK_20_10_H30 / L41_E0_20D
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    df_c = build_df_from_mask(px, pit, m_c, i_end, "2025-12-31")
    print("\n=== TRACK C POLISH (IS+VAL) ===")
    for md in ("20CM_1ST", "ALL_1ST", "ALL"):
        m, sc, tie = score_track_c(df_c, md)
        for q in (75, 85, 92):
            tv = float(np.nanpercentile(sc[m], q))
            for ex in ("THICK_20_10_H20", "THICK_20_10_H30", "L41_E0_20D"):
                r = _eval_and_print(f"C_{md}_p{q}({tv:.0f})", df_c, m, sc, tie, tv, ex, px, i_end)
                if q == 75 and ex == "THICK_20_10_H20":
                    check_recall(f"C_{md}_p{q}", df_c, m, sc, tv, r["pool"])
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
