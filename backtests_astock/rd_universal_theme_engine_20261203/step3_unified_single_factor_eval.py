#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_unified_single_factor_eval.py — Comprehensive single-factor & bucket matrix
for [4 Self-Researched Pillars + 5 Migrated astock2 PIT Factors] across:
  Priority #1: 20cm (S>=80 335, Full 809, 76-79 borderline)
  Priority #2: fangong (w2 2859, t0_20cm 4298)
  Priority #3: high_dragon (p6 41, v5 119, cand_yang, cand_all)
  Control: 1to2, 2to3, 3to4, 4to5, pry
Reports 5Y, 3Y (2024-2026), 2026, IS (<=2024-12-31), OOS (2025-2026) + CSI300 excess.
"""
from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

from eval_lib import build_csi_lookup, eval_all_windows
from theme_config import CACHE_DIR, OUT_DIR, PX_PKL


def get_slices(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    v11 = df[df["pool"] == "20cm_v11"].copy()
    p6 = df[df["pool"] == "pool6"].copy()
    return {
        "20cm_s80": v11[v11["score"] >= 80].copy(),
        "20cm_all": v11,
        "20cm_76_79": v11[(v11["score"] >= 76) & (v11["score"] < 80)].copy(),
        "fangong_w2": df[df["pool"] == "fangong_w2"].copy(),
        "fangong_t0": df[df["pool"] == "fangong_t0_20cm"].copy(),
        "high_p6_41": p6[p6["strategy"] == "high"].copy(),
        "high_v5_119": df[df["pool"] == "high_v5_119"].copy(),
        "high_yang": df[(df["pool"] == "high_cand_all") & (df["d1_yang"] == 1)].copy(),
        "high_all": df[df["pool"] == "high_cand_all"].copy(),
        "ctrl_1to2": p6[p6["strategy"] == "1to2"].copy(),
        "ctrl_2to3": p6[p6["strategy"] == "2to3"].copy(),
        "ctrl_3to4": p6[p6["strategy"] == "3to4"].copy(),
        "ctrl_4to5": df[df["pool"] == "ep45"].copy(),
        "ctrl_lianban": p6[p6["strategy"].isin(["1to2", "2to3", "3to4"])].copy(),
    }


FACTOR_SUITES = {
    "P1_M1_FlashNews": [
        ("Fresh_Burst_7d", lambda d: d["news_regime_m1"] == "Fresh_Burst_7d"),
        ("Mid_Normal", lambda d: d["news_regime_m1"] == "Mid_Normal"),
        ("Stale_Rehash_7d", lambda d: d["news_regime_m1"] == "Stale_Rehash_7d"),
        ("Zero_News_Orphan", lambda d: d["news_regime_m1"] == "Zero_News_Orphan"),
        ("Stk_Novel_Fresh", lambda d: (d["stk_24h_novel"] >= 1) & (d["stk_7d_days"] <= 1) & (d["stk_24h_denial"] == 0)),
        ("Stk_Denial_Flag", lambda d: d["stk_24h_denial"] >= 1),
    ],
    "P2_M2_Mainline": [
        ("Fine_ML_Strong(>=2)", lambda d: d["fine_ml2_match"] == 1),
        ("Fine_ML_Any(ge3&y>=1)", lambda d: d["fine_ml_match"] == 1),
        ("Coarse_Only_Pseudo", lambda d: d["coarse_only_pseudo"] == 1),
        ("No_Mainline", lambda d: (d["fine_ml_match"] == 0) & (d["coarse_only_pseudo"] == 0)),
        ("HighBoard_5d>=5", lambda d: d["best_ml_maxb5d"] >= 5),
    ],
    "P3_M3_Lifecycle": [
        ("1_Early_Launch_D1_D3", lambda d: d["lifecycle_stage"] == "Early_Launch_D1_D3"),
        ("2_Climax_Accel", lambda d: d["lifecycle_stage"] == "Climax_Accel"),
        ("3_Dormant_Restart_15_59d", lambda d: d["lifecycle_stage"] == "Dormant_Restart_15_59d"),
        ("4_Orphan_OneDay_Niche", lambda d: d["lifecycle_stage"] == "Orphan_OneDay_Niche"),
    ],
    "P4_M4_US_1d": [
        ("US_Drop_lt_-5%", lambda d: d["us_overnight_ret"] < -0.05),
        ("US_Drop_lt_-3%", lambda d: d["us_overnight_ret"] < -0.03),
        ("US_Neg_-3_to_0%", lambda d: (d["us_overnight_ret"] >= -0.03) & (d["us_overnight_ret"] < 0.0)),
        ("US_Pos_0_to_+3%", lambda d: (d["us_overnight_ret"] >= 0.0) & (d["us_overnight_ret"] <= 0.03)),
        ("US_Surge_gt_+3%", lambda d: d["us_overnight_ret"] > 0.03),
        ("US_Unmapped", lambda d: d["us_overnight_ret"].isna()),
    ],
    "A2_F1_SW2_Heat": [
        ("InstLead3_gt0", lambda d: d["a2_sw2_inst_lead3_t1"] > 0),
        ("InstLead3_lt0", lambda d: d["a2_sw2_inst_lead3_t1"] <= 0),
        ("EarlyInstGolden_1", lambda d: d["a2_sw2_golden_t1"] == 1),
        ("HeatZ60_Surge_ge1.5", lambda d: d["a2_sw2_heat_z60_t1"] >= 1.5),
        ("HeatZ60_Cold_lt0", lambda d: d["a2_sw2_heat_z60_t1"] < 0),
    ],
    "A2_F2_KPL_20d": [
        ("KPL20_Pass(inst>=0&r20>0)", lambda d: (d["a2_kpl_in20_nliq"] >= 5) & (d["a2_kpl_in20_inst_aw"] >= 0) & (d["a2_kpl_in20_r20"] > 0)),
        ("KPL20_TopR20_ge10%", lambda d: (d["a2_kpl_in20_nliq"] >= 5) & (d["a2_kpl_in20_r20"] >= 0.10)),
        ("KPL20_TwoStage(dd<=-20&r5>0)", lambda d: (d["a2_kpl_in20_dd120"] <= -0.20) & (d["a2_kpl_in20_r5"] > 0)),
        ("KPL20_NoMatch", lambda d: d["a2_kpl_in20_nliq"] < 5),
    ],
    "A2_F3_US_S4_Multi": [
        ("S4_1d_Drop_lt_-3%", lambda d: d["a2_us_s4_1d"] < -0.03),
        ("S4_1d_Surge_gt_+3%", lambda d: d["a2_us_s4_1d"] > 0.03),
        ("S4_20d_Strong_gt_+5%", lambda d: d["a2_us_s4_20d"] > 0.05),
        ("S4_20d_Weak_lt_-5%", lambda d: d["a2_us_s4_20d"] < -0.05),
        ("S4_exSPY_20d_Pos", lambda d: d["a2_us_s4_ex20"] > 0),
        ("S4_exSPY_20d_Neg", lambda d: d["a2_us_s4_ex20"] <= 0),
    ],
    "A2_F4_Macro_Rebound": [
        ("PB_FourGate_On", lambda d: d["a2_pb_four_gate_t1"] == 1),
        ("PB_Rescue5d_On", lambda d: (d["a2_w1b_rescue5d_t1"] > 0) | (d["a2_pb_me_rescue5d_t1"] > 0)),
        ("W1B_DeepDD60_lt_-15%", lambda d: d["a2_w1b_dd60_t1"] < -0.15),
    ],
    "A2_F5_Reg_Tox": [
        ("Tox_Clean_60d", lambda d: d["a2_tox_60d"] == 0),
        ("Tox_Hit_30d", lambda d: d["a2_tox_30d"] >= 1),
        ("Tox_Hit_60d", lambda d: d["a2_tox_60d"] >= 1),
    ],
}


def run_eval() -> dict[str, Any]:
    df = pd.read_parquet(CACHE_DIR / "trades_full_unified.parquet")
    with open(PX_PKL, "rb") as f:
        px = pickle.load(f)
    cal, c3, d2i, _ = build_csi_lookup(px)
    slices = get_slices(df)

    out: dict[str, Any] = {"baselines": {}, "factors": {}, "us_sectors": {}}
    for sn, sdf in slices.items():
        out["baselines"][sn] = eval_all_windows(sdf, cal, c3, d2i)

    target_strats = [
        "20cm_s80", "20cm_all", "20cm_76_79",
        "fangong_w2", "fangong_t0",
        "high_p6_41", "high_v5_119", "high_yang", "high_all",
        "ctrl_1to2", "ctrl_2to3", "ctrl_3to4", "ctrl_4to5", "ctrl_lianban",
    ]
    for fname, buckets in FACTOR_SUITES.items():
        out["factors"][fname] = {}
        for sn in target_strats:
            sdf = slices[sn]
            out["factors"][fname][sn] = {bname: eval_all_windows(sdf[fn(sdf)], cal, c3, d2i) for bname, fn in buckets}

    # Detailed US sector breakdown for 20cm_all, fangong_w2, ctrl_lianban
    for sn in ["20cm_all", "20cm_s80", "fangong_w2", "high_all", "ctrl_lianban"]:
        sdf = slices[sn]
        sec_res = {}
        for sec, g in sdf[sdf["us_sector"] != ""].groupby("us_sector"):
            sec_res[sec] = {
                "Drop_lt_-3%": eval_all_windows(g[g["us_overnight_ret"] < -0.03], cal, c3, d2i),
                "Neutral": eval_all_windows(g[g["us_overnight_ret"].between(-0.03, 0.03)], cal, c3, d2i),
                "Surge_gt_+3%": eval_all_windows(g[g["us_overnight_ret"] > 0.03], cal, c3, d2i),
            }
        out["us_sectors"][sn] = sec_res

    with open(OUT_DIR / "single_factor_eval_matrix.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved full factor matrix -> {OUT_DIR / 'single_factor_eval_matrix.json'}")
    return out


if __name__ == "__main__":
    run_eval()
