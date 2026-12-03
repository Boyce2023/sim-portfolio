#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_is_deep_anatomy.py
Deep IS (2021-2024) two-way & sector-regime anatomy on s2_elig_trunc.parquet (zero OOS access).
Tests:
  1. Why do cold sectors fail and Top-5 1d/5d sectors mean-revert in Mode B?
  2. Sector-First ranking vs S3 sector zone (sw2_rk_t5_r20 <= 12) in IS.
  3. Within top sectors, which stock-leader attributes predict 10d net return AND 60d dragon rate?
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_s2_sector_first_leader_20261202")


def _tbl(df: pd.DataFrame, name: str, masks: list[tuple[str, pd.Series]]) -> pd.DataFrame:
    rows = []
    for lbl, m in masks:
        g = df[m & df["fwd_10d_net"].notna()]
        if len(g) == 0:
            continue
        td = (g["mfe_60d"] >= 40.0) & (g["vx60"] >= 2.0)
        rows.append({
            "axis": name, "bucket": lbl, "n": len(g), "days": g["ts"].nunique(),
            "wr5": round(float((g["fwd_5d_net"] > 0).mean() * 100), 1),
            "wr10": round(float((g["fwd_10d_net"] > 0).mean() * 100), 1),
            "m5": round(float(g["fwd_5d_net"].mean()), 2),
            "m10": round(float(g["fwd_10d_net"].mean()), 2),
            "med10": round(float(g["fwd_10d_net"].median()), 2),
            "m20": round(float(g["fwd_20d_net"].mean()), 2),
            "mfe10": round(float(g["mfe_10d"].mean()), 2),
            "td60": round(float(td.mean() * 100), 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "s2_elig_trunc.parquet")
    assert df["date"].max() <= "2024-12-31"
    clean = df[(~df["s5a_strict"]) & df["buyable_next"] & (df["sw2"] != "未知") & (df["sw2_lcnt"] >= 5)].copy()
    p85 = clean[clean["sc_orig"] >= 85].copy()
    p91 = clean[clean["sc_orig"] >= 91].copy()

    # Check 2D Sector axes on p91 & p85:
    # A) Sector Rotation vs Overextension: sw2_dd40_min10 x sw2_r5 vs sw2_el
    print("=== 1. Sector Cold/Hot/Overheated on sc_orig >= 91 (IS) ===")
    t1 = _tbl(p91, "sw2_el_decile", [
        ("rk_el <= 3", p91["sw2_rk_el"] <= 3),
        ("4 <= rk_el <= 8", (p91["sw2_rk_el"] >= 4) & (p91["sw2_rk_el"] <= 8)),
        ("9 <= rk_el <= 15", (p91["sw2_rk_el"] >= 9) & (p91["sw2_rk_el"] <= 15)),
        ("16 <= rk_el <= 25", (p91["sw2_rk_el"] >= 16) & (p91["sw2_rk_el"] <= 25)),
        ("26 <= rk_el <= 40", (p91["sw2_rk_el"] >= 26) & (p91["sw2_rk_el"] <= 40)),
        ("rk_el > 40", p91["sw2_rk_el"] > 40),
    ])
    print(t1.to_string(index=False))

    print("\n=== 2. Sector Rotation Sweet Spot: sw2_rk_r5 x sw2_rk_r20 on sc_orig >= 85 (IS) ===")
    t2 = _tbl(p85, "r5_x_r20", [
        ("Fresh Rot (rk_r5<=15 & rk_r20>15)", (p85["sw2_rk_r5"] <= 15) & (p85["sw2_rk_r20"] > 15)),
        ("Sustained Hot (rk_r5<=15 & rk_r20<=15)", (p85["sw2_rk_r5"] <= 15) & (p85["sw2_rk_r20"] <= 15)),
        ("Pullback Leader (rk_r5>15 & rk_r20<=15)", (p85["sw2_rk_r5"] > 15) & (p85["sw2_rk_r20"] <= 15)),
        ("Cold Laggard (rk_r5>15 & rk_r20>15)", (p85["sw2_rk_r5"] > 15) & (p85["sw2_rk_r20"] > 15)),
    ])
    print(t2.to_string(index=False))

    print("\n=== 3. Sector Pullback + Fresh Ignition (F5_REVERSE style) vs Volume Surge on sc_orig >= 85 (IS) ===")
    t3 = _tbl(p85, "rev_vol", [
        ("dd40<=-4% & r5>=1.5% & shr>=1.05 & not_hot", (p85["sw2_dd40_min10"] <= -0.04) & (p85["sw2_r5"] >= 0.015) & (p85["sw2_sh_ratio"] >= 1.05) & (p85["sw2_streak"] < 2) & (p85["sw2_r20"] < 0.15)),
        ("shr>=1.15 & rk_el<=15 & streak<2", (p85["sw2_sh_ratio"] >= 1.15) & (p85["sw2_rk_el"] <= 15) & (p85["sw2_streak"] < 2)),
        ("rk_r5<=12 & sw2_r20<=0.12 & shr>=1.05", (p85["sw2_rk_r5"] <= 12) & (p85["sw2_r20"] <= 0.12) & (p85["sw2_sh_ratio"] >= 1.05)),
        ("rk_r1<=10 & sw2_r20<=0.10 & zt1>=1", (p85["sw2_rk_r1"] <= 10) & (p85["sw2_r20"] <= 0.10) & (p85["sw2_zt1_cnt"] >= 1)),
        ("sw2_pab20>=0.60 & sw2_d5>=0.65 & inst>=0", (p85["sw2_pab20"] >= 0.60) & (p85["sw2_d5"] >= 0.65) & (p85["sw2_inst_l3"] >= 0.0)),
        ("Cold isolated (rk_el>30 & rk_r5>30 & zt1==0)", (p85["sw2_rk_el"] > 30) & (p85["sw2_rk_r5"] > 30) & (p85["sw2_zt1_cnt"] == 0)),
    ])
    print(t3.to_string(index=False))

    print("\n=== 4. Stock-level features INSIDE Active Sectors (rk_el <= 15, sc_orig >= 85) ===")
    in_sec = p85[p85["sw2_rk_el"] <= 15].copy()
    t4 = _tbl(in_sec, "intra_stock", [
        ("sc_orig >= 94", in_sec["sc_orig"] >= 94),
        ("91 <= sc_orig < 94", (in_sec["sc_orig"] >= 91) & (in_sec["sc_orig"] < 94)),
        ("85 <= sc_orig < 91", (in_sec["sc_orig"] >= 85) & (in_sec["sc_orig"] < 91)),
        ("brk180 >= 0.92 & r1 <= 0.10", (in_sec["brk180"] >= 0.92) & (in_sec["r1"] <= 0.10)),
        ("brk180 >= 0.92 & r1 > 0.10", (in_sec["brk180"] >= 0.92) & (in_sec["r1"] > 0.10)),
        ("intra_r5 >= 0.85 & r20 <= 0.35", (in_sec["intra_r5_rk"] >= 0.85) & (in_sec["r20"] <= 0.35)),
        ("intra_r5 >= 0.85 & r20 > 0.35", (in_sec["intra_r5_rk"] >= 0.85) & (in_sec["r20"] > 0.35)),
        ("r20_25pct_or_less (fresh start)", in_sec["r20"] <= 0.25),
        ("0.25 < r20 <= 0.50", (in_sec["r20"] > 0.25) & (in_sec["r20"] <= 0.50)),
        ("r20 > 0.50 (extended)", in_sec["r20"] > 0.50),
        ("pos180 <= 0.85 & ac_gt_ma20", (in_sec["pos180"] <= 0.85) & in_sec["ac_gt_ma20"]),
        ("pos180 > 0.85", in_sec["pos180"] > 0.85),
        ("amt20v60 >= 1.55", in_sec["amt20v60"] >= 1.55),
        ("amt20v60 < 1.55", in_sec["amt20v60"] < 1.55),
        ("fh_sq >= 0.78 (chip sweet)", in_sec["fh_sq"] >= 0.78),
        ("fh_cnt <= 60 (light chip)", in_sec["fh_cnt"] <= 60),
        ("fh_cnt > 120 (crowded)", in_sec["fh_cnt"] > 120),
    ])
    print(t4.to_string(index=False))

    print("\n=== 5. What if we look at ALL clean buyable stocks inside Top Sectors (even sc_orig < 85)? ===")
    # Check stocks in Top-5 igniting sectors (sw2_rk_d5 / sw2_rk_el / sw2_rk_r5 <= 5) by sc_orig & intra_rk
    sec_top5 = clean[clean["sw2_rk_el"] <= 5].copy()
    t5 = _tbl(sec_top5, "top5_sec_all_clean", [
        ("sc>=91 & brk>=0.92", (sec_top5["sc_orig"] >= 91) & (sec_top5["brk180"] >= 0.92)),
        ("sc>=91 & intra_r5>=0.80", (sec_top5["sc_orig"] >= 91) & (sec_top5["intra_r5_rk"] >= 0.80)),
        ("sc>=85 & brk>=0.92 & r20<=0.35", (sec_top5["sc_orig"] >= 85) & (sec_top5["brk180"] >= 0.92) & (sec_top5["r20"] <= 0.35)),
        ("sc>=85 & intra_r20>=0.85 & r20<=0.35", (sec_top5["sc_orig"] >= 85) & (sec_top5["intra_r20_rk"] >= 0.85) & (sec_top5["r20"] <= 0.35)),
        ("sc>=85 & r1>=0.04 & fh_cnt<=120 & r20<=0.35", (sec_top5["sc_orig"] >= 85) & (sec_top5["r1"] >= 0.04) & (sec_top5["fh_cnt"] <= 120) & (sec_top5["r20"] <= 0.35)),
        ("sc>=80 & w_pts>=5 & r2_pt>=6 & r3_pt>=6", (sec_top5["sc_orig"] >= 80) & (sec_top5["w_pts"] >= 5) & (sec_top5["r2_pt"] >= 6) & (sec_top5["r3_pt"] >= 6)),
    ])
    print(t5.to_string(index=False))


if __name__ == "__main__":
    main()
