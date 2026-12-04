#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3d_r9_10cm_fix.py
=====================
Rejects uncentered score inflation from R7 on 10CM_HIT_ZT, compares R4 vs mean-zero-centered R8
strictly inside IS_21_23 + R9 VAL (<= 2025-06-30, ZERO VAULT!), and writes final frozen R9 specs.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _engine as eng
import step3b_r4_to_r6_and_val as s3b
import step3c_r7_to_r9_and_val as s3c


def plin(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.nan_to_num(x.astype(np.float64), nan=xp[len(xp) // 2]), xp, fp)


def score_10cm_hitz_r8(df: pd.DataFrame) -> np.ndarray:
    """Mean-zero centered R8 refinement of R4: adds lock_top10_pct & mainop purity centered cleanly at 0."""
    sc = s3b.score_10cm_hitz_r4(df).astype(np.float64)
    sc += plin(df["lock_top10_pct"].fillna(35.0).to_numpy(), [15.0, 35.0, 50.0, 65.0], [-2.5, 0.0, 2.0, 3.5])
    sc += plin(df["mainop_max_rev_pct"].to_numpy(), [0.0, 0.35, 0.70, 1.0], [-1.0, 0.0, 1.5, 2.5])
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def main():
    t0 = time.time()
    ctx = eng.build_pit_context("2025-06-30")
    df_tr = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")
    df_full = pd.read_parquet(CACHE_DIR / "mother_pool_full_230plus.parquet")
    df_25h1 = df_full[(df_full["buy_date"] >= "2025-01-01") & (df_full["buy_date"] <= "2025-06-30")].copy()
    del df_full
    df = pd.concat([df_tr[df_tr["buy_date"] <= "2024-12-31"], df_25h1], ignore_index=True)
    del df_tr, df_25h1
    df["buy_ti"] = df["buy_date"].map(ctx["d2i"]).astype(np.int32)
    df["j"] = df["code6"].map(ctx["c2j"]).astype(np.int32)

    p10 = df[(df["is_20cm"] == 0) & df["buy_touch_zt"]].copy().reset_index(drop=True)
    p10["sc_r4"] = s3b.score_10cm_hitz_r4(p10)
    p10["sc_r8"] = score_10cm_hitz_r8(p10)

    print("=== [10CM_HIT_ZT R4 vs R8 Monotonicity (IS & VAL_EX924 @80bps)] ===")
    for nm, sc in [("R4", "sc_r4"), ("R8_Centered", "sc_r8")]:
        print(f"  {nm} IS :", s3c.calc_mono_touch(p10, sc, "2021-03-01", "2023-12-31"))
        print(f"  {nm} VAL:", s3c.calc_mono_touch(p10, sc, "2024-01-01", "2025-06-30", ex924=True))

    print("\n=== [10CM_HIT_ZT R4 vs R8_Centered Comparison (S1 & S2 @80bps)] ===")
    for nm, sc in [("R4", "sc_r4"), ("R8_Centered", "sc_r8")]:
        for thr in (76.0, 77.0, 78.0):
            for ds_flag, ds_lbl in [(False, "S1"), (True, "S2")]:
                r = eng.run_hitz_causal_sim(ctx, p10[p10[sc] >= thr], sc, exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2025-06-30", n_mc=20, dual_slot=ds_flag)
                is_ew = r["ew"]["IS_21_23"]; is_mc = r["mc_windows"]["IS_21_23"]
                vl_ew = r["ew"]["VAL_EX924"]; vl_mc = r["mc_windows"]["VAL_EX924"]
                q4_ew = r["ew"]["VAL_24Q4_25H1"]; q4_mc = r["mc_windows"]["VAL_24Q4_25H1"]
                print(f"  {nm:11s} {ds_lbl} >={thr:.0f} | IS: EW={is_ew['mean_pct']:+5.2f}%({is_ew['ew_cohort_mult']:4.2f}x,n={is_ew['n_trades']}) MC={is_mc['nav']:4.2f}x(ex3={is_mc['ex3_mult']:4.2f}x) | VAL: EW={vl_ew['mean_pct']:+5.2f}%({vl_ew['ew_cohort_mult']:4.2f}x,n={vl_ew['n_trades']}) MC={vl_mc['nav']:4.2f}x | 24Q4: EW={q4_ew['mean_pct']:+5.2f}% MC={q4_mc['nav']:4.2f}x")

    print(f"\nElapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
