#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_evaluate_modules_1_to_4.py — Evaluate Modules 1–4 strictly PIT across
Priority #1 (20cm), #2 (fangong), #3 (high), and V23 control strategies (1to2/2to3/3to4/4to5/pry).
E2/E3 excluded per Buwen directive (astock2 scope).
Outputs full segmented stats (5Y, 3Y 2024-2026, 2026, IS <=2024, OOS 2025-2026) vs CSI300.
"""
from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

from eval_lib import build_csi_lookup, eval_all_windows
from theme_config import CACHE_DIR, OUT_DIR, PX_PKL


def get_target_slices(df_all: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Slice active astock strategies (excluding E2/E3)."""
    v11 = df_all[df_all["pool"] == "20cm_v11"].copy()
    p6 = df_all[df_all["pool"] == "pool6"].copy()
    slices = {
        "20cm_all_809": v11,
        "20cm_s80_335": v11[v11["score"] >= 80].copy(),
        "20cm_76_79": v11[(v11["score"] >= 76) & (v11["score"] < 80)].copy(),
        "fangong_w2_2859": df_all[df_all["pool"] == "fangong_w2"].copy(),
        "fangong_t0_4298": df_all[df_all["pool"] == "fangong_t0_20cm"].copy(),
        "high_p6_41": p6[p6["strategy"] == "high"].copy(),
        "high_v5_119": df_all[df_all["pool"] == "high_v5_119"].copy(),
        "high_cand_all": df_all[df_all["pool"] == "high_cand_all"].copy(),
        "high_cand_yang": df_all[(df_all["pool"] == "high_cand_all") & (df_all["d1_yang"] == 1)].copy(),
        "ctrl_1to2": p6[p6["strategy"] == "1to2"].copy(),
        "ctrl_2to3": p6[p6["strategy"] == "2to3"].copy(),
        "ctrl_3to4": p6[p6["strategy"] == "3to4"].copy(),
        "ctrl_4to5": df_all[df_all["pool"] == "ep45"].copy(),
        "ctrl_lianban_all": p6[p6["strategy"].isin(["1to2", "2to3", "3to4"])].copy(),
    }
    return slices


def bucket_eval(df: pd.DataFrame, col: str, buckets: list[tuple[str, Any]], cal, c3, d2i) -> dict[str, Any]:
    res = {}
    for bname, fn in buckets:
        sub = df[fn(df)]
        res[bname] = eval_all_windows(sub, cal, c3, d2i)
    return res


def run_eval_m1_to_m4() -> dict[str, Any]:
    df_all = pd.read_parquet(CACHE_DIR / "trades_all_features.parquet")
    with open(PX_PKL, "rb") as f:
        px = pickle.load(f)
    cal, c3, d2i, _ = build_csi_lookup(px)
    slices = get_target_slices(df_all)

    report: dict[str, Any] = {"baselines": {}, "module1": {}, "module2": {}, "module3": {}, "module4": {}}

    for sname, sdf in slices.items():
        report["baselines"][sname] = eval_all_windows(sdf, cal, c3, d2i)

    # Module 1: 7-day Flash News deduplication & fresh burst vs stale rehash vs zero news
    m1_buckets = [
        ("Fresh_Burst_7d", lambda d: d["news_regime_m1"] == "Fresh_Burst_7d"),
        ("Mid_Normal", lambda d: d["news_regime_m1"] == "Mid_Normal"),
        ("Stale_Rehash_7d", lambda d: d["news_regime_m1"] == "Stale_Rehash_7d"),
        ("Zero_News_Orphan", lambda d: d["news_regime_m1"] == "Zero_News_Orphan"),
        ("Stk_24h_Novel_Fresh(s7d<=1)", lambda d: (d["stk_24h_novel"] >= 1) & (d["stk_7d_days"] <= 1)),
        ("Stk_7d_Saturated(s7d>=3)", lambda d: d["stk_7d_days"] >= 3),
        ("Stk_No_24h_News", lambda d: d["stk_24h_dedup"] == 0),
    ]
    for sname in ["20cm_all_809", "20cm_s80_335", "20cm_76_79", "fangong_w2_2859", "high_p6_41", "high_v5_119", "high_cand_yang", "ctrl_lianban_all"]:
        report["module1"][sname] = bucket_eval(slices[sname], "news_regime_m1", m1_buckets, cal, c3, d2i)

    # Module 2: Fine Sub-Theme True Mainline Resonance vs Coarse-Plate-Only Pseudo vs None
    m2_buckets = [
        ("Fine_ML_Strong(yest>=2)", lambda d: d["fine_ml2_match"] == 1),
        ("Fine_ML_Any(ge3_5d&yest>=1)", lambda d: d["fine_ml_match"] == 1),
        ("Coarse_Only_Pseudo", lambda d: d["coarse_only_pseudo"] == 1),
        ("No_Mainline", lambda d: (d["fine_ml_match"] == 0) & (d["coarse_only_pseudo"] == 0)),
        ("Fine_ML_MultiOverlap(>=2)", lambda d: d["fine_ml_overlap"] >= 2),
        ("HighBoard_5d>=5_Match", lambda d: d["best_ml_maxb5d"] >= 5),
    ]
    for sname in ["20cm_all_809", "20cm_s80_335", "20cm_76_79", "fangong_w2_2859", "high_p6_41", "high_v5_119", "high_cand_yang", "ctrl_lianban_all"]:
        report["module2"][sname] = bucket_eval(slices[sname], "fine_ml_match", m2_buckets, cal, c3, d2i)

    # Module 3: 4-Stage Theme Lifecycle
    m3_buckets = [
        ("1_Early_Launch_D1_D3", lambda d: d["lifecycle_stage"] == "Early_Launch_D1_D3"),
        ("2_Climax_Accel", lambda d: d["lifecycle_stage"] == "Climax_Accel"),
        ("3_Dormant_Restart_15_59d", lambda d: d["lifecycle_stage"] == "Dormant_Restart_15_59d"),
        ("4_Orphan_OneDay_Niche", lambda d: d["lifecycle_stage"] == "Orphan_OneDay_Niche"),
    ]
    for sname in ["20cm_all_809", "20cm_s80_335", "20cm_76_79", "fangong_w2_2859", "high_p6_41", "high_v5_119", "high_cand_yang", "ctrl_lianban_all"]:
        report["module3"][sname] = bucket_eval(slices[sname], "lifecycle_stage", m3_buckets, cal, c3, d2i)

    # Module 4: US Overnight Cross-Market Sector Feedback
    m4_buckets = [
        ("US_Drop_lt_-5%", lambda d: d["us_overnight_ret"] < -0.05),
        ("US_Drop_lt_-3%", lambda d: d["us_overnight_ret"] < -0.03),
        ("US_Mild_Neg_-3_to_0%", lambda d: (d["us_overnight_ret"] >= -0.03) & (d["us_overnight_ret"] < 0.0)),
        ("US_Mild_Pos_0_to_+3%", lambda d: (d["us_overnight_ret"] >= 0.0) & (d["us_overnight_ret"] <= 0.03)),
        ("US_Surge_gt_+3%", lambda d: d["us_overnight_ret"] > 0.03),
        ("US_Surge_gt_+5%", lambda d: d["us_overnight_ret"] > 0.05),
        ("US_Unmapped_Domestic", lambda d: d["us_overnight_ret"].isna()),
    ]
    for sname in ["20cm_all_809", "20cm_s80_335", "fangong_w2_2859", "high_p6_41", "high_v5_119", "high_cand_all", "ctrl_lianban_all"]:
        report["module4"][sname] = bucket_eval(slices[sname], "us_overnight_ret", m4_buckets, cal, c3, d2i)

    # Module 4 Per-Sector Breakdown (on combined 20cm_all + fangong_w2 + lianban)
    m4_sec = {}
    for sec, g in df_all[df_all["pool"].isin(["20cm_v11", "fangong_w2", "pool6"]) & (df_all["us_sector"] != "")].groupby("us_sector"):
        m4_sec[sec] = {
            "Drop_lt_-3%": eval_all_windows(g[g["us_overnight_ret"] < -0.03], cal, c3, d2i),
            "Neutral_-3_to_+3%": eval_all_windows(g[g["us_overnight_ret"].between(-0.03, 0.03)], cal, c3, d2i),
            "Surge_gt_+3%": eval_all_windows(g[g["us_overnight_ret"] > 0.03], cal, c3, d2i),
        }
    report["module4_by_sector"] = m4_sec

    with open(OUT_DIR / "modules_1_to_4_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved Modules 1-4 evaluation -> {OUT_DIR / 'modules_1_to_4_eval.json'}")
    return report


if __name__ == "__main__":
    run_eval_m1_to_m4()
