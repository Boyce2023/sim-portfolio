#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1g_isval_plateau_and_extop3.py — Strictly IS+VAL (<=2025-12-31) ExTop3, CSI300 excess & plateau check before freezing."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import load_px_hub  # noqa: E402
from m_pit_hub import load_pit_mats  # noqa: E402
from m_exec_eval import build_pool_by_ent, eval_full_d15  # noqa: E402
from step1c_isval_calibrate import build_df_from_mask, score_track_a, score_track_b  # noqa: E402
from step1f_diagnose_scores import score_track_c_clean  # noqa: E402


def inspect_cand(name: str, df: pd.DataFrame, m: np.ndarray, sc: np.ndarray, tie: np.ndarray, thr: float, ex: str, px: dict, i_end: int) -> None:
    pool = build_pool_by_ent(df, m & (sc >= thr), sc, tie, i_end - 1)
    rows, _ = eval_full_d15(name, df, pool, ex, px, i_end - 1, include_oos=False)
    rdf = pd.DataFrame(rows)
    sub = rdf[(rdf["bps"] == 80) & (rdf["Window"].isin(["IS_21_23", "VAL_24_25_EX924", "DEV_21_25_EX924"]))]
    def _v(w: str, p: str, c: str) -> float:
        r = sub[(sub["Window"] == w) & (sub["Port"] == p)]
        return float(r[c].iloc[0]) if len(r) else np.nan
    r120 = rdf[(rdf["bps"] == 120) & (rdf["Window"] == "DEV_21_25_EX924") & (rdf["Port"] == "EW_Top1")]
    m120 = float(r120["mult"].iloc[0]) if len(r120) else np.nan
    print(f"  {name:24s} thr={thr:5.1f} nD={len(pool):4d} | "
          f"IS(EW={_v('IS_21_23','EW_Top1','mult'):5.2f}x,Ex3={_v('IS_21_23','EW_Top1','ex3_mult'):5.2f}x,XS={_v('IS_21_23','EW_Top1','ex300_pct'):+6.1f}%,2S={_v('IS_21_23','2Slot','mult'):5.2f}x) | "
          f"VAL(EW={_v('VAL_24_25_EX924','EW_Top1','mult'):5.2f}x,Ex3={_v('VAL_24_25_EX924','EW_Top1','ex3_mult'):5.2f}x,XS={_v('VAL_24_25_EX924','EW_Top1','ex300_pct'):+6.1f}%,2S={_v('VAL_24_25_EX924','2Slot','mult'):5.2f}x) | "
          f"DEV120={m120:5.2f}x(Ex3_80={_v('DEV_21_25_EX924','EW_Top1','ex3_mult'):5.2f}x,Pool={_v('DEV_21_25_EX924','EW_Pool','mult'):5.2f}x)")


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    i_end = int(np.searchsorted(px["dates"], "2025-12-31", side="right"))
    tech, safe, ld, rfm, fc_rk, st_px = px["tech"], pit["safe_hyg"][:i_end], pit["listed_days"][:i_end], pit["rfm_yi"][:i_end], pit["fc_rk"][:i_end], pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    print("=== TRACK A PLATEAU (IS+VAL) ===")
    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 40.0) & (fc_rk <= 0.70) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14)))
    df_a = build_df_from_mask(px, pit, m_a, i_end, "2025-12-31")
    for md, thrs in [("ALL", [90.0, 100.0, 108.0, 113.0]), ("EARLY", [105.0, 110.0, 114.0, 118.0])]:
        m, sc, tie = score_track_a(df_a, md)
        for th in thrs:
            inspect_cand(f"A_{md}_H30", df_a, m, sc, tie, th, "THICK_20_10_H30", px, i_end)

    print("\n=== TRACK B PLATEAU (IS+VAL) ===")
    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03)
    df_b = build_df_from_mask(px, pit, m_b, i_end, "2025-12-31")
    for md, thrs in [("SHRINK_DIP", [120.0, 123.0, 125.0, 127.0]), ("HYBRID", [118.0, 120.0, 122.0, 124.0])]:
        m, sc, tie = score_track_b(df_b, md)
        for th in thrs:
            inspect_cand(f"B_{md}_WMA10", df_b, m, sc, tie, th, "WAVE_MA10_H25", px, i_end)

    print("\n=== TRACK C PLATEAU (IS+VAL) ===")
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    df_c = build_df_from_mask(px, pit, m_c, i_end, "2025-12-31")
    for md, thrs in [("ALL_1ST", [96.0, 100.0, 104.0, 107.0, 109.0]), ("ALL", [96.0, 100.0, 104.0])]:
        m, sc, tie = score_track_c_clean(df_c, md)
        for th in thrs:
            inspect_cand(f"Cc_{md}_H30", df_c, m, sc, tie, th, "THICK_20_10_H30", px, i_end)
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
