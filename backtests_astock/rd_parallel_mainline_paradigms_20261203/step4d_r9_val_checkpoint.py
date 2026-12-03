#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4d_r9_val_checkpoint.py
===========================
Round 9 Final VAL Checkpoint (`2024-01-01 .. 2025-06-30` ex924) + IS_21_23 Monotonicity.
VAULT (`>= 2025-07-01`) REMAINS PHYSICALLY EXCLUDED!
Locks exact final frozen specs for Round 10 One-Shot VAULT Unlock.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402
import step3_factor_atlas_200plus as s3  # noqa: E402
import step4a_scorecard_exploration_is as s4a  # noqa: E402
import step4_10round_evolution as s4  # noqa: E402


def score_p2_final(df: pd.DataFrame) -> np.ndarray:
    """
    Frozen R9 Scorecard for Track P2 (Resonance-20cmB: 20cm ZT Non-Deep > -3%).
    Combines Table 2 Mainline Reflexivity & Freshness + Table 1 Micro Chip/ZT-Tape/IR/Margin/Cycle.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # Mainline Reflexivity & Freshness (Table 2)
    sc += np.where(df["any_q2"] == 1, 5.0, np.where(df["any_q1"] == 1, 3.0, 0.0))
    sc += np.where(df["best_sub_sp"] >= 1.2, 5.0, np.where(df["best_sub_sp"] == 0.0, -4.0, 0.0))
    sc += np.where(df["any_bcn08"] == 1, 4.0, 0.0)
    sc += np.where(df["best_sub_rel10"] <= 0.04, 5.0, np.where(df["best_sub_rel10"] >= 0.10, -8.0, 0.0))
    sc += np.where(df["best_sub_diff"] <= 0.25, 4.0, np.where(df["best_sub_diff"] >= 0.50, -5.0, 0.0))
    sc += np.where(df["all_q3"] == 1, -10.0, 0.0)
    sc += np.where(df["prev_best_sub_zt2"] == 0, -5.0, 0.0)

    # Micro Chip & ZT Tape (Table 1)
    lock = df["lock_top10_pct"].fillna(35.0).to_numpy()
    sc += np.where(lock >= 50.0, 7.0, np.where(lock >= 40.0, 4.0, -3.0))
    reop = df["reopen_cnt"].fillna(0.0).to_numpy()
    sc += np.where(reop >= 2, 7.0, np.where(reop >= 1, 4.0, 0.0))
    sc += np.where(df["prev_is_yizi"], 7.0, 0.0)

    # IR, Concepts, Margin & Smart Flow
    sc += np.where(df["ir_con_20d"] >= 1, 6.0, 0.0)
    sc += np.where(df["ir_qa_20d"] >= 1, 5.0, 0.0)
    sc += np.where(df["kpl_add_tot"] >= 1, 4.0, 0.0)
    sc += np.where(df["rzmre_yi"].fillna(0.0) >= 0.5, 4.0, 0.0)
    sc += np.where((df["fund_cnt"] >= 1) & (df["fund_cnt"] <= 22), 5.0, np.where(df["fund_cnt"] > 22, -6.0, 0.0))
    sc += np.where(df["lhb_listed"], 3.0, -5.0)

    # Cycle Congestion & Risk Guard
    sc += np.where(df["mkt_20cm_zt"] <= 6, 5.0, np.where(df["mkt_20cm_zt"] >= 12, -8.0, 0.0))
    sc += np.where(df["c300_ret_5d"] <= -0.005, 4.0, np.where(df["c300_ret_5d"] >= 0.024, -7.0, 0.0))
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -10.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_p4_fb_final(df: pd.DataFrame) -> np.ndarray:
    """Frozen R9 Scorecard for Track P4-FB (Prev 2-3B First-Break)."""
    return s4.score_p4_firstbreak(df, "r9")


def score_p4_pb_final(df: pd.DataFrame) -> np.ndarray:
    """Frozen R9 Scorecard for Track P4-PB (Wave-2 Pullback)."""
    sc = s4.score_p4_pullback(df, "r9")
    sc += np.where(df["dual_t4_nb"] >= 55.0, 6.0, np.where(df["dual_t4_nb"] < 40.0, -5.0, 0.0))
    sc += np.where(df["kpl_add_20d"] >= 4, -8.0, 0.0)
    sc += np.where(df["ths_cap_count"] >= 5, -7.0, 0.0)
    sc += np.where(df["buy_op_ret"] < -0.04, -5.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def main() -> None:
    t0 = time.time()
    df_raw = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    df = df_raw[df_raw["buy_date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df_raw
    ctx_val = pe.build_pit_context(cutoff="2025-06-30")

    # Fit P1_TouchZT IS-only spec cleanly
    is_df = df[df["buy_date"] <= "2023-12-31"].copy().reset_index(drop=True)
    factor_cols = [c for c in is_df.columns if c not in s3.NON_FACTORS and (pd.api.types.is_numeric_dtype(is_df[c]) or is_df[c].dtype == bool)]
    p1t_is = is_df[is_df["in_p1"] & is_df["buy_touched_zt"]].copy().reset_index(drop=True)
    res1 = pd.DataFrame(s3.eval_factor_pool(p1t_is, factor_cols, "r_touch_ztext", "P1_TouchZT"))
    ch1 = s4a.select_decorrelated_factors(p1t_is, res1, "P1_TouchZT", max_k=10, corr_thr=0.65)
    _, spec1 = s4a.fit_is_quantile_scorecard(p1t_is, ch1, "r_touch_ztext")

    p1_pool = df[df["in_p1"] & df["buy_ok_0925"]].copy().reset_index(drop=True)
    p1_pool["_sc"] = s4a.apply_scorecard_spec(p1_pool, spec1["specs"])

    p2_pool = df[df["in_p2_zt"] & df["buy_ok_0925"] & (df["buy_op_ret"] > -0.03)].copy().reset_index(drop=True)
    p2_pool["_sc"] = score_p2_final(p2_pool)

    p4fb_pool = df[df["in_p4_fb"] & df["buy_ok_0925"] & (df["prev_streak"].isin([2, 3]))].copy().reset_index(drop=True)
    p4fb_pool["_sc"] = score_p4_fb_final(p4fb_pool)

    p4pb_pool = df[df["in_p4_pb"] & df["buy_ok_0925"]].copy().reset_index(drop=True)
    p4pb_pool["_sc"] = score_p4_pb_final(p4pb_pool)

    for nm, pool, bmode, ex_cfg, thrs in [
        ("P2_20cm_NonDeep_ZTExt", p2_pool, "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, [68, 70, 72, 74, 76]),
        ("P2_20cm_NonDeep_D2C", p2_pool, "OPEN", {"mode": "HOLD_CLOSE", "hold_days": 1}, [68, 70, 72, 74, 76]),
        ("P4_FB_Core", p4fb_pool, "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, [68, 72, 75, 78, 80]),
        ("P4_PB_Wave2", p4pb_pool, "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, [78, 80, 82, 84]),
        ("P1_TouchZT", p1_pool, "TOUCH_ZT", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, [55, 60, 65]),
    ]:
        print(f"\n=== [R9 VAL CHECKPOINT] {nm} ===")
        for thr in thrs:
            r = pe.run_standalone_sim(ctx_val, pool[pool["_sc"] >= thr], "_sc", bmode, ex_cfg, lo_cal="2021-03-01", hi_cal="2025-06-30")
            wi = r["windows"]["IS_21_23"]
            wv = r["windows"]["VAL_EX924"]
            ewv = r["ew"]["VAL_EX924"]
            print(f"  thr>={thr:2d} | IS(n={wi['n']:3d} wr={wi['wr_pct']:4.1f}% {wi['nav']:6.2f}x ex3={wi['ex3_mult']:5.2f}x mdd={wi['mdd_pct']:4.1f}%) | VAL_ex924(n={wv['n']:3d} wr={wv['wr_pct']:4.1f}% mean={wv['mean_pct']:+5.2f}% {wv['nav']:5.2f}x ex3={wv['ex3_mult']:4.2f}x mdd={wv['mdd_pct']:4.1f}% xs300={wv['excess_csi300_pp']:+6.1f}pp | EW={ewv['ew_cohort_mult']:.2f}x)")

    # Save P1_TouchZT spec for R10 if it passes VAL
    (CACHE_DIR / "p1_touch_spec.json").write_text(json.dumps(spec1, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R9 VAL Checkpoint COMPLETE in {time.time()-t0:.2f}s]")


if __name__ == "__main__":
    main()
