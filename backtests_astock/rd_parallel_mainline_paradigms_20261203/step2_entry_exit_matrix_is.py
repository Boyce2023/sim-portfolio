#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_entry_exit_matrix_is.py
=============================
Step 2 of 7-Step SOP: Strictly IS-ONLY (`2021-03-01 .. 2023-12-31`) comparison of:
  - Mother Pools: P1 (10cm 1B), P2 (20cm ZT NonDeep / 20cm Surge),
                  P3 (Midcap Switch), P4 (10cm 2B / First-Break / Pullback)
  - Entry Points: OPEN (by open_ret bucket), TOUCH_ZT (intraday ZT w/ ZhaBan in denom), EOD_1455
  - Exit Trees:   D2_Close, D3_Close, D5_Close, ZT_Extend, ZT_Ext+WeakCut, MA5_Trend, Trail
ZERO VAL or VAULT data accessed.
"""
from __future__ import annotations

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


def eval_fast(df: pd.DataFrame, mask: pd.Series, ret_col: str, label: str) -> dict[str, Any] | None:
    g = df[mask & df[ret_col].notna()]
    if len(g) < 30:
        return None
    r = g[ret_col].to_numpy(float)
    ew_d = g.groupby("buy_date")[ret_col].mean()
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else 0.0
    return {
        "cell": label, "ret_col": ret_col, "n": len(g), "days": len(ew_d),
        "wr": round(float((r > 0).mean() * 100), 1),
        "mean_pct": round(float(r.mean() * 100), 2),
        "med_pct": round(float(np.median(r) * 100), 2),
        "plr": round(plr, 2),
        "ew_mult": round(float(np.prod(1.0 + ew_d.to_numpy(float))), 3),
    }


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    # STRICT LOCKBOX: IS ONLY <= 2023-12-31!
    is_df = df[df["buy_date"] <= "2023-12-31"].copy().reset_index(drop=True)
    print(f"[Step 2 IS_21_23 Only] rows={len(is_df)}, dates={is_df['buy_date'].min()}..{is_df['buy_date'].max()} ({time.time()-t0:.2f}s)", flush=True)

    # 1. Fast Matrix over Entry/Exit combinations inside IS_21_23
    cells = []
    # P1: 10cm 1B
    p1 = is_df["in_p1"] & (is_df["clean_reg_flag"] == 1)
    for lbl, m in [
        ("P1_Open_AllBuyable", p1 & is_df["buy_ok_0925"]),
        ("P1_Open_Dip[-4,0)", p1 & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] >= -0.04) & (is_df["buy_op_ret"] < 0.0)),
        ("P1_Open_Flat[0,2.2)", p1 & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] >= 0.0) & (is_df["buy_op_ret"] < 0.022)),
        ("P1_Open_Green[2.2,6)", p1 & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] >= 0.022) & (is_df["buy_op_ret"] < 0.06)),
        ("P1_Open_BigOrHiPx", p1 & is_df["buy_ok_0925"] & ((is_df["float_mv_yi"] > 220) | (is_df["close"] > 60))),
        ("P1_Open_Q1Q2_NoBrk", p1 & is_df["buy_ok_0925"] & ((is_df["any_q1"] == 1) | (is_df["any_q2"] == 1)) & (is_df["any_brk"] == 0)),
    ]:
        for rc in ["r_open_d2c", "r_open_d3c", "r_open_ztext"]:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)
    for lbl, m in [
        ("P1_TouchZT_All", p1 & is_df["buy_touched_zt"]),
        ("P1_TouchZT_Q1Q2_NoBrk", p1 & is_df["buy_touched_zt"] & ((is_df["any_q1"] == 1) | (is_df["any_q2"] == 1)) & (is_df["any_brk"] == 0)),
        ("P1_TouchZT_Sp>=1.5_NoBrk", p1 & is_df["buy_touched_zt"] & (is_df["best_sub_sp"] >= 1.5) & (is_df["any_brk"] == 0)),
    ]:
        for rc in ["r_touch_d2c", "r_touch_ztext"]:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)

    # P2: 20cm (ZT NonDeep >-3% AND Deep <-3% for ref, plus Surge non-ZT)
    p2z = is_df["in_p2_zt"] & (is_df["clean_reg_flag"] == 1)
    p2s = is_df["in_p2_sg"] & (is_df["clean_reg_flag"] == 1)
    for lbl, m in [
        ("P2_ZT_NonDeep(>-3%)", p2z & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > -0.03)),
        ("P2_ZT_Flat[-2.9,+2)", p2z & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > -0.03) & (is_df["buy_op_ret"] < 0.02)),
        ("P2_ZT_Green[+2,+10)", p2z & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] >= 0.02) & (is_df["buy_op_ret"] < 0.10)),
        ("P2_ZT_NonDeep_Q1Q2", p2z & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > -0.03) & ((is_df["any_q1"] == 1) | (is_df["any_q2"] == 1)) & (is_df["any_brk"] == 0)),
        ("P2_Surge>=8%_OpenAll", p2s & is_df["buy_ok_0925"]),
        ("P2_Surge>=10%_Q1Q2_OpenDip", p2s & is_df["buy_ok_0925"] & (is_df["ret"] >= 0.10) & ((is_df["any_q1"] == 1) | (is_df["any_q2"] == 1)) & (is_df["buy_op_ret"] <= 0.02)),
    ]:
        for rc in ["r_open_d2c", "r_open_d3c", "r_open_d4c", "r_open_ztext"]:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)
    for lbl, m in [
        ("P2_Surge>=8%_EOD1455", p2s & is_df["eod_ok"]),
        ("P2_Surge_PrevQ1Q2_EOD1455", p2s & is_df["eod_ok"] & ((is_df["prev_any_q1"] == 1) | (is_df["prev_any_q2"] == 1)) & (is_df["prev_any_brk"] == 0)),
        ("P2_ZT_TouchZT", p2z & is_df["buy_touched_zt"]),
    ]:
        rcs = ["r_touch_d2c", "r_touch_ztext"] if "Touch" in lbl else ["r_eod_d1c", "r_eod_d2c", "r_eod_d3c", "r_eod_d5c"]
        for rc in rcs:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)

    # P3: Midcap amt >= 8yi & ret >= 3%
    p3 = is_df["in_p3"] & (is_df["clean_reg_flag"] == 1)
    for lbl, m in [
        ("P3_Open_All", p3 & is_df["buy_ok_0925"]),
        ("P3_Open_Dip[-4,0)", p3 & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] >= -0.04) & (is_df["buy_op_ret"] < 0.0)),
        ("P3_Open_Top3_Q1Q2_NoBrk", p3 & is_df["buy_ok_0925"] & (is_df["best_sub_rk_t4_nb"] <= 3) & ((is_df["any_q1"] == 1) | (is_df["any_q2"] == 1)) & (is_df["any_brk"] == 0)),
        ("P3_Open_RotTop5_Amt>=12", p3 & is_df["buy_ok_0925"] & (is_df["amt_yi"] >= 12.0) & (is_df["best_sub_rk_rot"] <= 5) & (is_df["any_brk"] == 0)),
    ]:
        for rc in ["r_open_d2c", "r_open_d3c", "r_open_d5c"]:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)
    for lbl, m in [
        ("P3_EOD1455_All", p3 & is_df["eod_ok"]),
        ("P3_EOD1455_PrevTop3_Rot", p3 & is_df["eod_ok"] & (is_df["prev_best_sub_rk_t4_nb"] <= 3) & (is_df["prev_best_sub_rot"] >= 0.15) & (is_df["prev_any_brk"] == 0)),
        ("P3_TouchZT_Amt>=10", p3 & (is_df["amt_yi"] >= 10.0) & is_df["buy_touched_zt"]),
    ]:
        rcs = ["r_touch_d2c", "r_touch_ztext"] if "Touch" in lbl else ["r_eod_d1c", "r_eod_d3c", "r_eod_d5c"]
        for rc in rcs:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)

    # P4: 10cm 2B / First-Break / Pullback
    p4_2b = is_df["in_p4_2b"] & (is_df["clean_reg_flag"] == 1)
    p4_fb = is_df["in_p4_fb"] & (is_df["clean_reg_flag"] == 1)
    p4_pb = is_df["in_p4_pb"] & (is_df["clean_reg_flag"] == 1)
    for lbl, m in [
        ("P4_2B_HiOpen[+2.5,8.5)", p4_2b & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > 0.025) & (is_df["buy_op_ret"] < 0.085)),
        ("P4_2B_OpenAll", p4_2b & is_df["buy_ok_0925"]),
        ("P4_FB_OpenAll", p4_fb & is_df["buy_ok_0925"]),
        ("P4_FB_OpenDip[-5,+1)", p4_fb & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] >= -0.05) & (is_df["buy_op_ret"] < 0.01)),
        ("P4_PB_OpenAll", p4_pb & is_df["buy_ok_0925"]),
        ("P4_PB_Q1Q2_OpenDip[-5,0)", p4_pb & is_df["buy_ok_0925"] & ((is_df["any_q1"] == 1) | (is_df["any_q2"] == 1)) & (is_df["any_brk"] == 0) & (is_df["buy_op_ret"] < 0.0)),
    ]:
        for rc in ["r_open_d2c", "r_open_d3c", "r_open_d5c", "r_open_ztext"]:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)
    for lbl, m in [
        ("P4_2B_TouchZT", p4_2b & is_df["buy_touched_zt"]),
        ("P4_FB_TouchZT", p4_fb & is_df["buy_touched_zt"]),
        ("P4_FB_EOD1455", p4_fb & is_df["eod_ok"]),
        ("P4_PB_EOD1455_PrevQ1Q2", p4_pb & is_df["eod_ok"] & ((is_df["prev_any_q1"] == 1) | (is_df["prev_any_q2"] == 1)) & (is_df["prev_any_brk"] == 0)),
        ("P4_PB_TouchZT", p4_pb & is_df["buy_touched_zt"]),
    ]:
        rcs = ["r_touch_d2c", "r_touch_ztext"] if "Touch" in lbl else ["r_eod_d1c", "r_eod_d3c", "r_eod_d5c"]
        for rc in rcs:
            r = eval_fast(is_df, m, rc, lbl)
            if r: cells.append(r)

    cdf = pd.DataFrame(cells).sort_values("mean_pct", ascending=False)
    print("\n=== [IS_21_23 ONLY] TOP 35 ENTRY x EXIT CELLS (sorted by mean_pct) ===")
    print(cdf.head(35).to_string(index=False))
    print("\n=== [IS_21_23 ONLY] TOP 20 BY EW_MULT ===")
    print(cdf.sort_values("ew_mult", ascending=False).head(20).to_string(index=False))

    # Also test full causal exit trees (WeakOpenCut, MA5_Trend, Trail) on top pool archetypes in IS_21_23
    print("\n=== [IS_21_23 ONLY] CAUSAL EXIT TREE MATRIX ON MOTHER POOLS ===")
    ctx_is = pe.build_pit_context(cutoff="2023-12-31")
    for pnm, sub_m, bmode, rk in [
        ("P1_10cm_1B_Open", p1 & is_df["buy_ok_0925"] & (is_df["dual_t4_nb"] >= 50), "OPEN", "dual_t4_nb"),
        ("P1_10cm_1B_TouchZT", p1 & is_df["buy_touched_zt"] & (is_df["dual_t4_nb"] >= 45), "TOUCH_ZT", "dual_t4_nb"),
        ("P2_20cm_ZT_NonDeep", p2z & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > -0.03), "OPEN", "dual_t4_nb"),
        ("P2_20cm_Surge_EOD", p2s & is_df["eod_ok"] & (is_df["prev_dual_t4_nb"] >= 50), "EOD_1455", "prev_dual_t4_nb"),
        ("P3_Midcap_EOD", p3 & is_df["eod_ok"] & (is_df["prev_best_sub_rk_t4_nb"] <= 5), "EOD_1455", "amt_yi"),
        ("P4_FB_Open", p4_fb & is_df["buy_ok_0925"], "OPEN", "dual_t4_nb"),
        ("P4_PB_EOD", p4_pb & is_df["eod_ok"] & (is_df["prev_dual_t4_nb"] >= 50), "EOD_1455", "prev_dual_t4_nb"),
    ]:
        sub = is_df[sub_m].copy()
        if bmode == "EOD_1455":
            sub["buy_ti"] = sub["sig_ti"]
            sub["buy_date"] = sub["sig_date"]
        for ex_nm, ex_cfg in [
            ("D2C", {"mode": "HOLD_CLOSE", "hold_days": 1}),
            ("ZT_Ext", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}),
            ("ZT_Ext+WkCut(-2%)", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4, "weak_open_cut": -0.02}),
            ("D3C", {"mode": "HOLD_CLOSE", "hold_days": 2}),
            ("D5C", {"mode": "HOLD_CLOSE", "hold_days": 4}),
            ("MA5_Trend(max8)", {"mode": "MA_TREND", "hold_days": 2, "max_hold": 8, "ma_len": 5}),
            ("MA10_Trend(max12)", {"mode": "MA_TREND", "hold_days": 2, "max_hold": 12, "ma_len": 10}),
        ]:
            sim_r = pe.run_standalone_sim(ctx_is, sub, rank_col=rk, buy_mode=bmode, exit_cfg=ex_cfg, lo_cal="2021-03-01", hi_cal="2023-12-31")
            w = sim_r["windows"]["IS_21_23"]
            ew = sim_r["ew"]["IS_21_23"]
            print(f"  {pnm:20s} | {ex_nm:17s} | S1: n={w['n']:3d} wr={w['wr_pct']:4.1f}% mean={w['mean_pct']:+5.2f}% nav={w['nav']:6.2f}x mdd={w['mdd_pct']:4.1f}% | EW: {ew['ew_cohort_mult']:6.2f}x ({ew['mean_pct']:+5.2f}%)")


if __name__ == "__main__":
    main()
