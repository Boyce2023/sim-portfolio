#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1f_diagnose_scores.py — Strictly IS+VAL (<=2025-12-31) monster score check, Track C Top1 fix, and plateau check."""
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
from step1c_isval_calibrate import pwl, build_df_from_mask, score_track_a, score_track_b, score_track_c, _eval_and_print  # noqa: E402


def score_track_c_clean(df: pd.DataFrame, mode: str = "ALL_1ST") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track C refined strictly from IS+VAL Spearman: drop harmful brk_180d chase & 20cm bonus."""
    rfm, fc = df["rfm"].to_numpy(), df["fc_rk"].to_numpy()
    rturn, abps, dm60 = df["real_turn"].to_numpy(), df["abps"].to_numpy(), df["dm60"].to_numpy()
    pavm, is20, mzt = df["prev_avm20"].to_numpy(), df["is_20cm"].to_numpy(), df["max_zt20"].to_numpy()
    r1, mkt_r, gap = df["ret1"].to_numpy(), df["mkt_amt_r"].to_numpy(), df["t1_open_gap_pct"].to_numpy()
    sc = (
        pwl(rfm, [8.0, 16.0, 25.0, 35.0], [14.0, 10.0, 6.0, 0.0])
        + pwl(fc, [0.15, 0.40, 0.65], [4.0, 8.0, 4.0])
        + pwl(rturn, [3.0, 7.0, 14.0, 25.0], [22.0, 14.0, 0.0, -18.0])
        + pwl(abps, [1.5, 4.0, 9.0, 20.0], [20.0, 12.0, 0.0, -16.0])
        + pwl(dm60, [0.05, 0.16, 0.30, 0.48], [16.0, 10.0, 0.0, -14.0])
        + pwl(mzt, [0.0, 1.0, 3.0, 6.0], [16.0, 10.0, -4.0, -18.0])
        + pwl(pavm, [0.8, 1.4, 2.0, 3.0], [14.0, 8.0, -6.0, -14.0])
        + pwl(r1, [0.04, 0.07, 0.11, 0.18], [14.0, 8.0, 0.0, -12.0])
        + pwl(mkt_r, [0.75, 0.95, 1.15], [-6.0, 2.0, 12.0])
    )
    if mode == "20CM_1ST":
        m = (is20 == 1) & (pavm < 1.5) & (gap >= -2.0) & (gap <= 4.5)
    elif mode == "ALL_1ST":
        m = (pavm < 1.5) & (gap >= -2.0) & (gap <= 4.5)
    else:
        m = (gap >= -2.0) & (gap <= 4.5)
    tie = -0.02 * rturn - 0.02 * abps + 0.05 * mkt_r - 0.05 * dm60
    return m, sc, tie


def inspect_monster_scores(label: str, df: pd.DataFrame, m: np.ndarray, sc: np.ndarray) -> None:
    roster = json.loads(Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/monster_stocks_2019_2025_buwen_roster.json").read_text())["stocks"]
    post21 = [s for s in roster if s["year"] >= 2021 and s["code6"] != "830799"]
    sub = df.copy()
    sub["m_ok"], sub["sc"] = m, sc
    p80 = float(np.nanpercentile(sc[m], 80)) if m.any() else 0.0
    p50 = float(np.nanpercentile(sc[m], 50)) if m.any() else 0.0
    print(f"\n[{label}] pool median={p50:.1f} p80={p80:.1f}")
    for s in post21:
        c6, yr, nm = s["code6"], s["year"], s["name"]
        rows = sub[(sub["code6"] == c6) & (sub["date"] >= f"{yr}-01-01") & (sub["date"] <= f"{yr+1}-03-31")]
        if len(rows):
            best = rows.loc[rows["sc"].idxmax()]
            print(f"  {c6} {nm:8s}: n={len(rows):2d} best_dt={best['date']} sc={best['sc']:5.1f} m_ok={int(best['m_ok'])} (rfm={best['rfm']:.1f}, fc={best['fc_rk']:.2f}, rt={best['real_turn']:.1f}, gap={best['t1_open_gap_pct']:+.1f}%)")


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    i_end = int(np.searchsorted(px["dates"], "2025-12-31", side="right"))
    tech, safe, ld, rfm, fc_rk, st_px = px["tech"], pit["safe_hyg"][:i_end], pit["listed_days"][:i_end], pit["rfm_yi"][:i_end], pit["fc_rk"][:i_end], pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 40.0) & (fc_rk <= 0.70) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14)))
    df_a = build_df_from_mask(px, pit, m_a, i_end, "2025-12-31")
    ma, sca, tiea = score_track_a(df_a, "ALL")
    inspect_monster_scores("TrackA_ALL", df_a, ma, sca)
    print("=== TrackA ZT_MA5 & NON_ZT check ===")
    for md in ("ALL", "EARLY"):
        m, sc, tie = score_track_a(df_a, md)
        for q in (75, 85):
            tv = float(np.nanpercentile(sc[m], q))
            for ex in ("ZT_MA5", "THICK_20_10_H30"):
                _eval_and_print(f"A_{md}_p{q}({tv:.0f})", df_a, m, sc, tie, tv, ex, px, i_end)

    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03)
    df_b = build_df_from_mask(px, pit, m_b, i_end, "2025-12-31")
    mb, scb, _ = score_track_b(df_b, "HYBRID")
    inspect_monster_scores("TrackB_HYBRID", df_b, mb, scb)

    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    df_c = build_df_from_mask(px, pit, m_c, i_end, "2025-12-31")
    mc, scc, tiec = score_track_c_clean(df_c, "ALL_1ST")
    inspect_monster_scores("TrackC_CLEAN", df_c, mc, scc)
    print("\n=== TrackC_CLEAN (IS+VAL) ===")
    for md in ("ALL_1ST", "20CM_1ST", "ALL"):
        m, sc, tie = score_track_c_clean(df_c, md)
        for q in (70, 80, 88, 92):
            tv = float(np.nanpercentile(sc[m], q))
            for ex in ("THICK_20_10_H20", "THICK_20_10_H30", "WAVE_MA10_H25"):
                _eval_and_print(f"Cc_{md}_p{q}({tv:.0f})", df_c, m, sc, tie, tv, ex, px, i_end)
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
