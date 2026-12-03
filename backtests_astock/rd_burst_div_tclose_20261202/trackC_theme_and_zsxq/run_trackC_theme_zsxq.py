#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Track C Master Runner: Mainline KPL Themes & ZSXQ/Community Alpha on Post-Burst First-Divergence T 14:55 Pullbacks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _tc_data_loader import load_market_and_kpl
from _tc_experiments import (
    attach_exits,
    build_s1_s2_datasets,
    run_all_market_community_control,
    run_prop_table,
)
from _tc_today_slice import analyze_20261201_to_1202_slice, calibrate_1455_and_rush_tp


def main() -> None:
    t0 = time.time()
    data = load_market_and_kpl(start_date="2020-06-01")
    df_s1_raw, df_s2_raw, meta = build_s1_s2_datasets(data)
    print(f"[Meta] {meta} | s1_rows={len(df_s1_raw)} s2_rows={len(df_s2_raw)}")

    df_s1 = attach_exits(df_s1_raw, data)
    df_s2 = attach_exits(df_s2_raw, data)

    # Ranking keys for 1-slot & Top-3 rotation
    # Leader-first score: burst_zt (1000) + burst_amt3 (500) + (100 - kpl_rk*10) + log1p(amt_yi)
    def make_rk_leader(df: pd.DataFrame) -> pd.Series:
        return (
            df["burst_zt"].astype(int) * 1000.0
            + df["burst_amt3"].astype(int) * 500.0
            + (100.0 - np.minimum(df["kpl_rk"], 15) * 10.0)
            + np.log1p(np.maximum(df["amt_yi"], 0.0))
        )

    def make_rk_amt(df: pd.DataFrame) -> pd.Series:
        return (100.0 - np.minimum(df["kpl_rk"], 15) * 10.0) + df["amt_yi"]

    def make_rk_anti_crowd(df: pd.DataFrame) -> pd.Series:
        return (
            df["burst_zt"].astype(int) * 200.0
            + (100.0 - np.minimum(df["kpl_rk"], 15) * 10.0)
            - df["gb_spike"].clip(0, 10) * 5.0
            - df["r20"].clip(-0.5, 2.0) * 20.0
        )

    rk_s1_ldr = make_rk_leader(df_s1)
    rk_s2_ldr = make_rk_leader(df_s2)
    rk_s2_amt = make_rk_amt(df_s2)
    rk_s2_ac = make_rk_anti_crowd(df_s2)

    # === PROPOSITION 1: S1 & S2 Theme Rank + Leader vs Laggard ===
    s1_slices = [
        ("S1_Strict_All", df_s1["is_strict_flag"], rk_s1_ldr),
        ("S1_Strict_KPL_Top1", df_s1["is_strict_flag"] & (df_s1["kpl_rk"] == 1) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
        ("S1_Strict_KPL_Top3", df_s1["is_strict_flag"] & (df_s1["kpl_rk"] <= 3) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
        ("S1_Strict_NonMainline", df_s1["is_strict_flag"] & (df_s1["kpl_rk"] == 99), rk_s1_ldr),
        ("S1_Mod_All", pd.Series(True, index=df_s1.index), rk_s1_ldr),
        ("S1_Mod_KPL_Top1_Front", (df_s1["kpl_rk"] == 1) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
        ("S1_Mod_KPL_Top2_3_Front", df_s1["kpl_rk"].isin([2, 3]) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
        ("S1_Mod_KPL_Top3_Front", (df_s1["kpl_rk"] <= 3) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
        ("S1_Mod_KPL_Top3_Leader", (df_s1["kpl_rk"] <= 3) & (df_s1["role"].isin(["FRONT_ZT", "FRONT_AMT3"])), rk_s1_ldr),
        ("S1_Mod_PureLaggard_Top8", df_s1["role"] == "PURE_LAGGARD", rk_s1_ldr),
        ("S1_Mod_NonMainline", df_s1["kpl_rk"] == 99, rk_s1_ldr),
    ]
    prop1_s1 = run_prop_table(df_s1, s1_slices, data, exit_mode="H1_CLOSE", costs=(0.0030,))

    s2_is_front = df_s2["role"].isin(["FRONT_ZT", "FRONT_AMT3", "FRONT_KPL"])
    s2_is_leader = df_s2["role"].isin(["FRONT_ZT", "FRONT_AMT3"])
    s2_slices = [
        ("S2_8_KPL_Top1_Front", (df_s2["kpl_rk"] == 1) & s2_is_front, rk_s2_ldr),
        ("S2_8_KPL_Top2_3_Front", df_s2["kpl_rk"].isin([2, 3]) & s2_is_front, rk_s2_ldr),
        ("S2_8_KPL_Top1_3_Front", (df_s2["kpl_rk"] <= 3) & s2_is_front, rk_s2_ldr),
        ("S2_8_KPL_Top4_8_Front", df_s2["kpl_rk"].between(4, 8) & s2_is_front, rk_s2_ldr),
        ("S2_8_KPL_Top1_3_Leader", (df_s2["kpl_rk"] <= 3) & s2_is_leader, rk_s2_ldr),
        ("S2_8_KPL_Top1_3_AmtTop3", (df_s2["kpl_rk"] <= 3) & df_s2["burst_amt3"], rk_s2_amt),
        ("S2_8_KPL_Top1_3_BurstZT", (df_s2["kpl_rk"] <= 3) & df_s2["burst_zt"], rk_s2_ldr),
        ("S2_8_KPL_Top1_3_NoZT", (df_s2["kpl_rk"] <= 3) & (df_s2["role"] == "FRONT_KPL"), rk_s2_ldr),
        ("S2_8_PureLaggard_Top3", df_s2["role"] == "PURE_LAGGARD", rk_s2_ldr),
        ("S2_8_SameDay_Noise", df_s2["kpl_rk"] == 99, rk_s2_ldr),
        ("S2_10_KPL_Top1_Front", df_s2["is_strict_flag"] & (df_s2["kpl_rk"] == 1) & s2_is_front, rk_s2_ldr),
        ("S2_10_KPL_Top1_3_Front", df_s2["is_strict_flag"] & (df_s2["kpl_rk"] <= 3) & s2_is_front, rk_s2_ldr),
        ("S2_10_KPL_Top1_3_Leader", df_s2["is_strict_flag"] & (df_s2["kpl_rk"] <= 3) & s2_is_leader, rk_s2_ldr),
        # Board, pullback depth, market regime splits on S2_8 Top1_3 Front
        ("S2_Top3_10cm", (df_s2["kpl_rk"] <= 3) & s2_is_front & (df_s2["board"] == 1), rk_s2_ldr),
        ("S2_Top3_20cm", (df_s2["kpl_rk"] <= 3) & s2_is_front & (df_s2["board"] == 2), rk_s2_ldr),
        ("S2_Top3_Drop_1to3", (df_s2["kpl_rk"] <= 3) & s2_is_front & (df_s2["ret_t"] > -0.03), rk_s2_ldr),
        ("S2_Top3_Drop_3to6", (df_s2["kpl_rk"] <= 3) & s2_is_front & df_s2["ret_t"].between(-0.06, -0.03), rk_s2_ldr),
        ("S2_Top3_Drop_6to9", (df_s2["kpl_rk"] <= 3) & s2_is_front & (df_s2["ret_t"] < -0.06), rk_s2_ldr),
        ("S2_Top3_MktUp", (df_s2["kpl_rk"] <= 3) & s2_is_front & (df_s2["mkt_ret_t"] >= 0), rk_s2_ldr),
        ("S2_Top3_MktDown", (df_s2["kpl_rk"] <= 3) & s2_is_front & (df_s2["mkt_ret_t"] < 0), rk_s2_ldr),
        ("S2_Top3_AmtRank", (df_s2["kpl_rk"] <= 3) & s2_is_front, rk_s2_amt),
        ("S2_Top3_AntiCrowdRank", (df_s2["kpl_rk"] <= 3) & s2_is_front, rk_s2_ac),
    ]
    prop1_s2_h1c = run_prop_table(df_s2, s2_slices, data, exit_mode="H1_CLOSE", costs=(0.0030,))
    prop1_s2_exits = {
        ex_m: run_prop_table(
            df_s2,
            [
                ("S2_8_KPL_Top1_Front", (df_s2["kpl_rk"] == 1) & s2_is_front, rk_s2_ldr),
                ("S2_8_KPL_Top1_3_Front", (df_s2["kpl_rk"] <= 3) & s2_is_front, rk_s2_ldr),
                ("S2_8_KPL_Top1_3_Leader", (df_s2["kpl_rk"] <= 3) & s2_is_leader, rk_s2_ldr),
            ],
            data, exit_mode=ex_m, costs=(0.0030,),
        )
        for ex_m in ("H1_OPEN", "H1_CLOSE", "H2_CLOSE", "H3_CLOSE")
    }

    # === PROPOSITION 2: Community (Xueqiu, Guba, JYG/TGB) on S2 & Full Market ===
    print("[TC Run] Running Proposition 2 (5Y Community <= 14:55 PIT)...")
    # Restrict Guba tests strictly to date <= 2026-11-12
    s2_gb_cov = (df_s2["date"] <= "2026-11-12")
    s2_t3 = (df_s2["kpl_rk"] <= 3) & s2_is_front
    s2_comm_slices = [
        ("S2_Top3_XQ_0", s2_t3 & (df_s2["xq_2d"] == 0), rk_s2_ldr),
        ("S2_Top3_XQ_ge1", s2_t3 & (df_s2["xq_2d"] >= 1), rk_s2_ldr),
        ("S2_Top3_XQ_ge3", s2_t3 & (df_s2["xq_2d"] >= 3), rk_s2_ldr),
        ("S2_Top3_XQ_Intraday", s2_t3 & (df_s2["xq_intraday"] >= 1), rk_s2_ldr),
        ("S2_Top3_XQ_Spike3x", s2_t3 & (df_s2["xq_2d"] >= 2) & (df_s2["xq_spike"] >= 3.0), rk_s2_ldr),
        ("S2_Top3_Guba_Cold", s2_t3 & s2_gb_cov & (df_s2["gb_spike"] < 0.8), rk_s2_ldr),
        ("S2_Top3_Guba_Mid", s2_t3 & s2_gb_cov & df_s2["gb_spike"].between(0.8, 2.0), rk_s2_ldr),
        ("S2_Top3_Guba_Hot2x", s2_t3 & s2_gb_cov & (df_s2["gb_spike"] >= 2.0), rk_s2_ldr),
        ("S2_Top3_Guba_Hot4x", s2_t3 & s2_gb_cov & (df_s2["gb_spike"] >= 4.0), rk_s2_ldr),
        ("S2_AllFront_XQ_0", s2_is_front & (df_s2["xq_2d"] == 0), rk_s2_ldr),
        ("S2_AllFront_XQ_ge1", s2_is_front & (df_s2["xq_2d"] >= 1), rk_s2_ldr),
        ("S2_AllFront_XQ_Intraday", s2_is_front & (df_s2["xq_intraday"] >= 1), rk_s2_ldr),
        ("S2_AllFront_Guba_Cold", s2_is_front & s2_gb_cov & (df_s2["gb_spike"] < 0.8), rk_s2_ldr),
        ("S2_AllFront_Guba_Hot2x", s2_is_front & s2_gb_cov & (df_s2["gb_spike"] >= 2.0), rk_s2_ldr),
        # Recent 2026-11-15..2026-12-01 high-SNR JYG/TGB/XQ
        ("Recent_1115_S2_All_Base", (df_s2["date"] >= "2026-11-15") & s2_is_front, rk_s2_ldr),
        ("Recent_1115_S2_JYG_ge1", (df_s2["date"] >= "2026-11-15") & s2_is_front & (df_s2["jyg_2d"] >= 1), rk_s2_ldr),
        ("Recent_1115_S2_TGB_ge1", (df_s2["date"] >= "2026-11-15") & s2_is_front & (df_s2["tgb_2d"] >= 1), rk_s2_ldr),
        ("Recent_1115_S2_XQ_ge1", (df_s2["date"] >= "2026-11-15") & s2_is_front & (df_s2["xq_2d"] >= 1), rk_s2_ldr),
        ("Recent_1115_S2_NoComm", (df_s2["date"] >= "2026-11-15") & s2_is_front & ((df_s2["jyg_2d"] + df_s2["tgb_2d"] + df_s2["xq_2d"]) == 0), rk_s2_ldr),
    ]
    prop2_s2 = run_prop_table(df_s2, s2_comm_slices, data, exit_mode="H1_CLOSE", costs=(0.0030,))
    prop2_mkt = run_all_market_community_control(data)

    # === PROPOSITION 3: 30 / 50 / 80 / 120 bps Friction Stress ===
    print("[TC Run] Running Proposition 3 (30/50/80/120 bps Friction Stress)...")
    stress_s1 = [
        ("S1_Strict_KPL_Top3", df_s1["is_strict_flag"] & (df_s1["kpl_rk"] <= 3) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
        ("S1_Mod_KPL_Top2_3_Front", df_s1["kpl_rk"].isin([2, 3]) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
        ("S1_Mod_KPL_Top3_Front", (df_s1["kpl_rk"] <= 3) & (df_s1["role"] != "PURE_LAGGARD"), rk_s1_ldr),
    ]
    stress_s2 = [
        ("S2_8_KPL_Top1_Front", (df_s2["kpl_rk"] == 1) & s2_is_front, rk_s2_ldr),
        ("S2_8_KPL_Top2_3_Front", df_s2["kpl_rk"].isin([2, 3]) & s2_is_front, rk_s2_ldr),
        ("S2_8_KPL_Top1_3_Front", s2_t3, rk_s2_ldr),
        ("S2_8_KPL_Top4_8_Front", df_s2["kpl_rk"].between(4, 8) & s2_is_front, rk_s2_ldr),
        ("S2_8_KPL_Top1_3_Leader", (df_s2["kpl_rk"] <= 3) & s2_is_leader, rk_s2_ldr),
        ("S2_8_KPL_Top1_3_AntiCrowd", s2_t3, rk_s2_ac),
        ("S2_8_KPL_Top1_3_MktUp", s2_t3 & (df_s2["mkt_ret_t"] >= 0), rk_s2_ldr),
        ("S2_8_KPL_Top1_3_MktDown", s2_t3 & (df_s2["mkt_ret_t"] < 0), rk_s2_ldr),
        ("S2_Top3_XQ_Intraday", s2_t3 & (df_s2["xq_intraday"] >= 1), rk_s2_ldr),
        ("S2_10_KPL_Top1_Front", df_s2["is_strict_flag"] & (df_s2["kpl_rk"] == 1) & s2_is_front, rk_s2_ldr),
        ("S2_8_SameDay_Noise", df_s2["kpl_rk"] == 99, rk_s2_ldr),
    ]
    prop3_s1 = run_prop_table(df_s1, stress_s1, data, exit_mode="H1_CLOSE", costs=(0.0030, 0.0050, 0.0080, 0.0120))
    prop3_s2 = run_prop_table(df_s2, stress_s2, data, exit_mode="H1_CLOSE", costs=(0.0030, 0.0050, 0.0080, 0.0120))

    # === 5m Execution Calibration & 2026-12-01 -> 2026-12-02 Slice ===
    print("[TC Run] Running 5m 14:55 calibration & 2026-12-01 -> 12-02 audit...")
    sub_cal = df_s2[s2_t3]
    cal_5m = calibrate_1455_and_rush_tp(sub_cal["ti"].to_numpy(dtype=np.int32), sub_cal["j"].to_numpy(dtype=np.int32), data)
    slice_1202 = analyze_20261201_to_1202_slice(data)

    summary = {
        "meta": meta,
        "cal_5m_1455": cal_5m,
        "prop1_s1": prop1_s1,
        "prop1_s2_h1c": prop1_s2_h1c,
        "prop1_s2_exits": prop1_s2_exits,
        "prop2_s2": prop2_s2,
        "prop2_mkt_control": prop2_mkt,
        "prop3_stress": {**prop3_s1, **prop3_s2},
        "slice_20261201_to_1202": slice_1202,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = THIS_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TC Done] Wrote {out_json} in {summary['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
