#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1h_pre_freeze_check.py — Strictly IS+VAL (<=2025-12-31) 4-port D15, true ExTop3, and 20x perturbation check."""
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
from m_exec_eval import CUTOFF_924_HI, CUTOFF_924_LO, build_pool_by_ent, eval_ew_pool, eval_k_slot, eval_full_d15, slice_metrics  # noqa: E402
from step1c_isval_calibrate import build_df_from_mask, score_track_a, score_track_b  # noqa: E402
from step1f_diagnose_scores import score_track_c_clean  # noqa: E402


def true_ex3_nav(px: dict, df: pd.DataFrame, pool: dict[int, list[int]], ex: str, bps: float, i_end: int, tr_df: pd.DataFrame, port: str) -> float:
    if tr_df.empty or len(tr_df) <= 3:
        return 1.0
    top3 = tr_df.nlargest(3, "ret")
    drop = set(zip(top3["ent_t"].astype(int), top3["m"].astype(int)))
    jj = df["j"].to_numpy(np.int32)
    p2 = {et: [r for r in rs if (et, int(jj[r])) not in drop] for et, rs in pool.items()}
    p2 = {et: rs for et, rs in p2.items() if rs}
    if port == "EW_Top1":
        dr, _, _ = eval_ew_pool(px, df, p2, ex, bps, i_end - 1, 1, True)
    elif port == "2Slot":
        dr, _, _ = eval_k_slot(px, df, p2, ex, bps, 2, 0, i_end - 1, True)
    else:
        dr, _, _ = eval_k_slot(px, df, p2, ex, bps, 1, 0, i_end - 1, True)
    return float(np.prod(1.0 + dr))


def eval_cand(label: str, df: pd.DataFrame, m: np.ndarray, sc: np.ndarray, tie: np.ndarray, thr: float, ex: str, px: dict, i_end: int) -> None:
    pool = build_pool_by_ent(df, m & (sc >= thr), sc, tie, i_end - 1)
    rows, vecs = eval_full_d15(label, df, pool, ex, px, i_end - 1, include_oos=False)
    rdf = pd.DataFrame(rows)
    print(f"\n[{label} | thr={thr} | ex={ex} | nD={len(pool)}]")
    for w in ("IS_21_23", "VAL_24_25_EX924", "DEV_21_25_EX924"):
        s80 = rdf[(rdf["bps"] == 80) & (rdf["Window"] == w)].set_index("Port")
        s120 = rdf[(rdf["bps"] == 120) & (rdf["Window"] == w)].set_index("Port")
        parts = []
        for p in ("EW_Pool", "EW_Top1", "2Slot", "Act_1S"):
            ex3s = ""
            if w == "DEV_21_25_EX924" and p != "EW_Pool":
                tkey = {"EW_Top1": "tr_ew1_80", "2Slot": "tr_2s_80", "Act_1S": "tr_1s_80"}[p]
                ex3v = true_ex3_nav(px, df, pool, ex, 80.0, i_end, vecs[tkey], p)
                ex3s = f",Ex3={ex3v:.2f}x"
            parts.append(f"{p}:{s80.loc[p,'mult']:.2f}x/{s120.loc[p,'mult']:.2f}x(XS{s80.loc[p,'ex300_pct']:+.0f}%{ex3s})")
        print(f"  {w:16s} | " + " | ".join(parts))

    # 20x +-10% score perturbation on DEV_21_25_EX924 (80bps EW_Top1 & 2Slot)
    rng = np.random.default_rng(42)
    ew80s, s280s = [], []
    dates, c300 = px["dates"][:i_end], px["c300_c"][:i_end]
    for _ in range(20):
        noise = rng.uniform(0.90, 1.10, size=len(sc))
        sc_p = sc * noise
        thr_p = thr * float(rng.uniform(0.95, 1.05))
        pp = build_pool_by_ent(df, m & (sc_p >= thr_p), sc_p, tie, i_end - 1)
        dr1, h1, t1 = eval_ew_pool(px, df, pp, ex, 80.0, i_end - 1, 1, True)
        dr2, h2, t2 = eval_k_slot(px, df, pp, ex, 80.0, 2, 0, i_end - 1, True)
        ew80s.append(slice_metrics(dates, dr1, h1, c300, t1, "2021-01-04", "2025-12-31", True)["mult"])
        s280s.append(slice_metrics(dates, dr2, h2, c300, t2, "2021-01-04", "2025-12-31", True)["mult"])
    print(f"  20x_ISVAL_Perturb| EW_Top1 med={np.median(ew80s):.2f}x (>1x:{np.mean(np.array(ew80s)>1)*100:.0f}%) | 2Slot med={np.median(s280s):.2f}x (>1x:{np.mean(np.array(s280s)>1)*100:.0f}%)")


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    i_end = int(np.searchsorted(px["dates"], "2025-12-31", side="right"))
    tech, safe, ld, rfm, fc_rk, st_px = px["tech"], pit["safe_hyg"][:i_end], pit["listed_days"][:i_end], pit["rfm_yi"][:i_end], pit["fc_rk"][:i_end], pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    df_a = build_df_from_mask(px, pit, safe & (ld >= 6) & buy_t1 & (rfm <= 40.0) & (fc_rk <= 0.70) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14))), i_end, "2025-12-31")
    for md, th in [("ALL", 104.0), ("EARLY", 114.0)]:
        m, sc, tie = score_track_a(df_a, md)
        eval_cand(f"TrackA_{md}", df_a, m, sc, tie, th, "THICK_20_10_H30", px, i_end)

    df_b = build_df_from_mask(px, pit, safe & (ld >= 20) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03), i_end, "2025-12-31")
    for md, th in [("SHRINK_DIP", 125.0), ("HYBRID", 122.0)]:
        m, sc, tie = score_track_b(df_b, md)
        eval_cand(f"TrackB_{md}", df_b, m, sc, tie, th, "WAVE_MA10_H25", px, i_end)

    df_c = build_df_from_mask(px, pit, safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04), i_end, "2025-12-31")
    for md, th in [("ALL_1ST", 100.0), ("ALL_1ST", 105.0), ("ALL_1ST", 107.0), ("20CM_1ST", 105.0)]:
        m, sc, tie = score_track_c_clean(df_c, md)
        eval_cand(f"TrackC_{md}", df_c, m, sc, tie, th, "THICK_20_10_H30", px, i_end)
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
