#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_blind_eval.py — Blind 10Y Evaluation (PRE 2016-2020, IS 2021-2023, OOS_ALL, OOS_ex924, REC 2025-2026)
for the 4 IS-locked scorecards (SC_2A, SC_2B, SC_2C_LV, SC_2C_ZT).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _pit_loader import CACHE_DIR, load_10y_pit_matrix
from _exits import EXIT_NAMES, PERIODS_10Y, eval_d15_series
from _is_scorecard_design import score_2a, score_2b, score_2c_lv, score_2c_zt

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"
STAGE3_JSON = CACHE_DIR / "stage3_blind.json"


def summarize_blind(d: dict, sub: pd.DataFrame, sc_col: str, thr: int, ex_mode: str, topk: int, tag: str) -> dict:
    dates, csi = d["dates"], d["csi300_c"]
    s_thr = sub[sub[sc_col] >= thr].copy()
    res = eval_d15_series(s_thr, f"open_{ex_mode}_ret", f"open_{ex_mode}_ex", sc_col, dates, csi, topk=topk, costs_bps=(30, 50, 80, 100, 120))
    print(f"\n[{tag}] thr>={thr} top{topk} exit={ex_mode} | total_cands={len(s_thr)}")
    for wn in ("FULL_10Y", "PRE_16_20", "IS_21_23", "OOS_ALL", "OOS_ex924", "REC_25_26"):
        w = res.get(wn, {})
        c50 = w.get("costs", {}).get("50bps", {})
        c100 = w.get("costs", {}).get("100bps", {})
        c120 = w.get("costs", {}).get("120bps", {})
        print(
            f"  {wn:10s}: d={w.get('days',0):3d} s1={w.get('n_s1',0):3d} | "
            f"50bps: ew={c50.get('ew_mean_pct')}%({c50.get('ew_mult')}x,ex3={c50.get('ew_ex3_mult')}x,wr{c50.get('ew_wr_pct')}%) "
            f"s1={c50.get('s1_mean_pct')}%({c50.get('s1_mult')}x,ex3={c50.get('s1_ex3_mult')}x,wr{c50.get('s1_wr_pct')}%,mdd{c50.get('s1_mdd_pct')}%,exCSI={c50.get('s1_excess_pp')}pp) | "
            f"100bps: s1={c100.get('s1_mult')}x(ex3={c100.get('s1_ex3_mult')}x) ew={c100.get('ew_mult')}x | "
            f"120bps: s1={c120.get('s1_mult')}x"
        )
    return res


def main() -> None:
    d = load_10y_pit_matrix(use_cache=True)
    df = pd.read_parquet(POOL_PARQ)
    base = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1)].copy()
    del df

    out = {}

    # 1. SC_2A
    p2a = base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.07, 0.06))].copy()
    p2a["sc"] = score_2a(p2a)
    for thr in (4, 5):
        for exm in ("E5_4Branch_DynTP", "E6_TP7_ZTR"):
            out[f"SC_2A_t{thr}_{exm}"] = summarize_blind(d, p2a, "sc", thr, exm, 1, f"SC_2A_{exm}")

    # 2. SC_2B (10cm LV Pullback LowOpen [-5%, 0%])
    p2b = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0))].copy()
    p2b["sc"] = score_2b(p2b)
    for thr in (4, 5, 6):
        for exm in ("E2_T2_Close", "E3_B1_zt_ride", "E5_4Branch_DynTP", "E6_TP7_ZTR", "E7_T3_Close"):
            out[f"SC_2B_t{thr}_{exm}_top1"] = summarize_blind(d, p2b, "sc", thr, exm, 1, f"SC_2B_Top1")
    out["SC_2B_t5_E5_top3"] = summarize_blind(d, p2b, "sc", 5, "E5_4Branch_DynTP", 3, "SC_2B_Top3")

    # 3. SC_2C_LV (20cm LV Pullback LowOpen [-8%, 0%])
    p2c_lv = base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.08, 0.0))].copy()
    p2c_lv["sc"] = score_2c_lv(p2c_lv)
    for thr in (4, 5):
        out[f"SC_2C_LV_t{thr}_E5"] = summarize_blind(d, p2c_lv, "sc", thr, "E5_4Branch_DynTP", 1, "SC_2C_LV")

    # 4. SC_2C_ZT (20cm ZT Rebound)
    p2c_zt = base[(base["proto"] == "P2C_20cm_ZT_Rebound") & (base["gap_t1"].between(-0.10, 0.08))].copy()
    p2c_zt["sc"] = score_2c_zt(p2c_zt)
    for thr in (2, 3):
        out[f"SC_2C_ZT_t{thr}_E5"] = summarize_blind(d, p2c_zt, "sc", thr, "E5_4Branch_DynTP", 1, "SC_2C_ZT")

    STAGE3_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
