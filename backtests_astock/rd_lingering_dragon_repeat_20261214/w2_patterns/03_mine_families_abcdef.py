#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_mine_families_abcdef.py — Systematic 5Y + transient mining across Families A..F with ±15% plateau & overlap audit."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
sys.path.insert(0, str(OUT_DIR))
import _common_26h2 as c26  # noqa: E402
import eval_lib as ev  # noqa: E402


def compute_overlap_stats(sub: pd.DataFrame) -> dict[str, float]:
    n = max(len(sub), 1)
    return {
        "ov_shigh%": round(float(sub["is_shigh_d1"].fillna(False).mean() * 100.0), 2),
        "ov_abn12%": round(float(sub["is_abn12_pool"].fillna(False).mean() * 100.0), 2),
        "ov_duli4b%": round(float(sub["is_duli4b_pool"].fillna(False).mean() * 100.0), 2),
        "ov_core30%": round(float(sub["is_core30_pool"].fillna(False).mean() * 100.0), 2),
        "ov_f064%": round(float(sub["is_f064_pool"].fillna(False).mean() * 100.0), 2),
    }


def build_patterns() -> list[dict[str, Any]]:
    """Define orthogonal candidate patterns across Families A..F with explicit ±15% perturbation variants."""
    pats: list[dict[str, Any]] = []

    def add(pid: str, fam: str, name: str, exit_mode: str, cond_fn: Callable[[pd.DataFrame, dict[str, float]], pd.Series],
            base_params: dict[str, float], perturbs: list[dict[str, float]], score_fn: Callable[[pd.DataFrame], pd.Series],
            era_scope: str = "5Y", extra_windows: list[tuple[str, str, str]] | None = None):
        pats.append({
            "pid": pid, "family": fam, "name": name, "exit_mode": exit_mode,
            "cond_fn": cond_fn, "base_params": base_params, "perturbs": perturbs,
            "score_fn": score_fn, "era_scope": era_scope, "extra_windows": extra_windows,
        })

    # Common base masks helper inside cond_fn:
    # sp1: is_species1 & ~is_shigh_d1 & buyable_open & a14_pass
    # sp2: is_species2 & ~is_shigh_d1 & buyable_open & a14_pass

    # --- FAMILY A: 急杀/跌停反核与深水低吸 (紫阳东路 11.13/11.19 模式) ---
    add("FamA_A1_DeepDrop_WeakStrong", "Family_A", "高标断板大跌次日弱转强高开", "t1c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["mkt"] != "20cm") & (d["t1_ds_zt"].between(1, int(p["ds_max"])))
                     & (d["t1_ret"] <= p["drop_max"]) & (d["open_ret"].between(p["op_lo"], p["op_hi"]))
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < p["lasa_max"]),
        {"ds_max": 8, "drop_max": -0.05, "op_lo": 0.005, "op_hi": 0.045, "lasa_max": 18.0},
        [{"ds_max": 7, "drop_max": -0.045, "op_lo": 0.004, "op_hi": 0.04, "lasa_max": 15.0},
         {"ds_max": 9, "drop_max": -0.06, "op_lo": 0.006, "op_hi": 0.05, "lasa_max": 20.0},
         {"ds_max": 8, "drop_max": -0.05, "op_lo": 0.005, "op_hi": 0.045, "lasa_max": 15.0}],
        lambda d: -d["t1_ret"] * 100.0 + d["open_ret"] * 100.0)

    add("FamA_A2_DT_AntiNuclear_Open", "Family_A", "高标昨跌停反核低开承接(禁一字跌停)", "t1c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["mkt"] != "20cm") & (d["t1_ds_zt"].between(1, int(p["ds_max"])))
                     & (d["t1_is_dt"].fillna(False) | (d["t1_ret"] <= p["drop_max"]))
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"]))
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < p["lasa_max"]),
        {"ds_max": 6, "drop_max": -0.09, "op_lo": -0.06, "op_hi": 0.015, "lasa_max": 20.0},
        [{"ds_max": 5, "drop_max": -0.085, "op_lo": -0.05, "op_hi": 0.01, "lasa_max": 17.0},
         {"ds_max": 7, "drop_max": -0.092, "op_lo": -0.07, "op_hi": 0.02, "lasa_max": 23.0}],
        lambda d: d["t1_real_turn"].fillna(0.0))

    add("FamA_A3_MA10_PanicDip", "Family_A", "高标急杀回踩MA10缩量深水低吸", "t1c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(2, int(p["ds_max"])))
                     & (d["t1_ret"] <= p["drop_max"]) & (d["t1_dist_ma10"].between(-0.06, 0.03))
                     & (d["t1_amt_vs_ma5"] <= p["vol_max"]) & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 10, "drop_max": -0.05, "vol_max": 0.90, "op_lo": -0.05, "op_hi": 0.01},
        [{"ds_max": 8, "drop_max": -0.045, "vol_max": 0.80, "op_lo": -0.045, "op_hi": 0.008},
         {"ds_max": 12, "drop_max": -0.06, "vol_max": 1.00, "op_lo": -0.06, "op_hi": 0.012}],
        lambda d: -d["t1_ret"] * 100.0)

    add("FamA_A4_Shrink_Wash_LowOpen", "Family_A", "高标断板缩量急跌踢拉萨次日低吸", "t1c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(2, int(p["ds_max"])))
                     & (d["t1_ret"].between(-0.08, p["drop_max"])) & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < p["lasa_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 8, "drop_max": -0.03, "vol_max": 0.75, "lasa_max": 15.0, "op_lo": -0.04, "op_hi": 0.01},
        [{"ds_max": 7, "drop_max": -0.025, "vol_max": 0.65, "lasa_max": 13.0, "op_lo": -0.035, "op_hi": 0.008},
         {"ds_max": 9, "drop_max": -0.035, "vol_max": 0.85, "lasa_max": 17.0, "op_lo": -0.045, "op_hi": 0.012}],
        lambda d: 100.0 / (d["t1_amt_vs_ma5"].clip(0.1, 2.0)))

    add("FamA_A5_20cm_DeepOpen_Dip", "Family_A", "20cm高标断板1至3日昨大跌<=-5%深水(-7%至-2%)承接", "zt93",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["mkt"] == "20cm") & (d["t1_ds_zt"].between(1, int(p["ds_max"])))
                     & (d["t1_ret"] <= p["drop_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 3, "drop_max": -0.05, "op_lo": -0.07, "op_hi": -0.02},
        [{"ds_max": 2, "drop_max": -0.04, "op_lo": -0.06, "op_hi": -0.015},
         {"ds_max": 4, "drop_max": -0.06, "op_lo": -0.08, "op_hi": -0.025}],
        lambda d: -d["t1_ret"] * 100.0)

    # --- FAMILY B: 横盘赖命二次点火 (拒绝 A 杀再转强) ---
    add("FamB_B1_Plat_NoAKill_Gap", "Family_B", "高标横盘抗跌(回撤<=20%)次日高开二次点火", "zt93",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(3, int(p["ds_max"])))
                     & (d["t1_dd_from_peak25"] >= p["dd_min"]) & (d["t1_dist_ma20"] >= p["ma20_min"])
                     & (d["t1_ret"].between(-0.04, 0.05))
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"]))
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < 15.0),
        {"ds_max": 20, "dd_min": -0.20, "ma20_min": -0.02, "op_lo": 0.015, "op_hi": 0.055},
        [{"ds_max": 17, "dd_min": -0.17, "ma20_min": -0.015, "op_lo": 0.012, "op_hi": 0.05},
         {"ds_max": 23, "dd_min": -0.23, "ma20_min": -0.025, "op_lo": 0.018, "op_hi": 0.06}],
        lambda d: d["t1_amt_yi"].fillna(0.0))

    add("FamB_B2_ActiveWave_Plat_Dip", "Family_B", "活跃波次(miss_streak==0)+横盘缩量回踩低吸", "t3c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(3, int(p["ds_max"])))
                     & (d["we_miss_streak"].fillna(99) == 0)
                     & (d["t1_dd_from_peak25"] >= p["dd_min"]) & (d["t1_dist_ma20"].between(p["ma20_lo"], p["ma20_hi"]))
                     & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < 15.0)
                     & (d["open_ret"].between(-0.035, 0.01)),
        {"ds_max": 18, "dd_min": -0.22, "ma20_lo": -0.03, "ma20_hi": 0.12, "vol_max": 0.85},
        [{"ds_max": 15, "dd_min": -0.19, "ma20_lo": -0.025, "ma20_hi": 0.10, "vol_max": 0.75},
         {"ds_max": 21, "dd_min": -0.25, "ma20_lo": -0.035, "ma20_hi": 0.14, "vol_max": 0.95}],
        lambda d: d["we_elo_score"].fillna(1000.0))

    add("FamC_C5_Abn0_15_ds3_15_NoLasa", "Family_C", "控异动(0<余量<=15%,断板3-15天免撞s_abn12)+踢拉萨(<15%)(2025+暂态)", "t3c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"]
                     & (~d["t1_zdjk_active"].fillna(False)) & (d["t1_reg_letter_10d"].fillna(0) == 0)
                     & (d["t1_halt_10d"].fillna(0) == 0) & (~d["t1_tox_90d"].fillna(False))
                     & (d["t1_ds_zt"].between(3, int(p["ds_max"])))
                     & (d["t1_min_abn_space"] > 0.0) & (d["t1_min_abn_space"] <= p["abn_max"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < p["lasa_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 15, "abn_max": 15.0, "lasa_max": 15.0, "op_lo": -0.05, "op_hi": 0.05},
        [{"ds_max": 13, "abn_max": 13.0, "lasa_max": 13.0, "op_lo": -0.04, "op_hi": 0.04},
         {"ds_max": 17, "abn_max": 17.0, "lasa_max": 17.0, "op_lo": -0.06, "op_hi": 0.06}],
        lambda d: 20.0 - d["t1_min_abn_space"], era_scope="2025_PLUS")

    add("FamB_B3_ReFirstBoard_Relay", "Family_B", "老高标破位后再首板次日接力", "zt93",
        lambda d, p: d["is_species1_reb_zt"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["mkt"] != "20cm") & (d["t1_streak"] == 1) & (d["t1_is_zt"].fillna(False))
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"]))
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < 15.0),
        {"op_lo": 0.015, "op_hi": 0.065},
        [{"op_lo": 0.01, "op_hi": 0.06}, {"op_lo": 0.02, "op_hi": 0.07}],
        lambda d: d["t1_real_turn"].fillna(0.0))

    add("FamB_B4_HighTurnPlat_SW2Heat", "Family_B", "高换手横盘(5-15天)+行业热浪二次转强", "t1c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(4, int(p["ds_max"])))
                     & (d["t1_dd_from_peak25"] >= -0.20) & (d["t1_real_turn_5d"] >= p["rt5_min"])
                     & (d["t1_sw2_amt_surge20"].fillna(0.0) >= p["sw_surge"])
                     & (d["open_ret"].between(-0.02, 0.03)),
        {"ds_max": 18, "rt5_min": 12.0, "sw_surge": 1.25},
        [{"ds_max": 15, "rt5_min": 10.0, "sw_surge": 1.15},
         {"ds_max": 20, "rt5_min": 14.0, "sw_surge": 1.35}],
        lambda d: d["t1_sw2_amt_surge20"].fillna(0.0))

    # --- FAMILY C: 反包二波/多波 (冰山冷热模式) ---
    add("FamC_C1_2nd3rd_Yin_Rebound", "Family_C", "高标断板后连续2至3阴+踢拉萨反包买点", "t1c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(2, int(p["ds_max"])))
                     & (d["t1_consec_yin"] >= 2) & (d["t1_ret"] < 0.0)
                     & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < 15.0)
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 5, "vol_max": 0.90, "op_lo": -0.03, "op_hi": 0.025},
        [{"ds_max": 4, "vol_max": 0.80, "op_lo": -0.025, "op_hi": 0.02},
         {"ds_max": 6, "vol_max": 1.00, "op_lo": -0.035, "op_hi": 0.03}],
        lambda d: d["t1_max_stk_25d"].fillna(0.0))

    add("FamC_C2_MultiDiverge_TurnStrong", "Family_C", "20日多板高标爆量分歧后次日弱转强高开", "zt93",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(2, int(p["ds_max"])))
                     & (d["t1_zt_cnt_20d"] >= 2)
                     & ((d["t1_real_turn"] >= p["rt_min"]) | (d["t1_ret"] <= -0.03))
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < 15.0)
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 12, "rt_min": 25.0, "op_lo": 0.01, "op_hi": 0.05},
        [{"ds_max": 10, "rt_min": 22.0, "op_lo": 0.008, "op_hi": 0.045},
         {"ds_max": 14, "rt_min": 28.0, "op_lo": 0.012, "op_hi": 0.055}],
        lambda d: d["t1_zt_cnt_20d"].fillna(0.0) * 10.0 + d["open_ret"] * 100.0)

    add("FamC_C3_AbnCtrl_Wave2_Tight", "Family_C", "控异动(0<余量<=12%,断板3-15天免撞s_abn12)再起", "zt93",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"]
                     & (~d["t1_zdjk_active"].fillna(False)) & (d["t1_reg_letter_10d"].fillna(0) == 0)
                     & (d["t1_halt_10d"].fillna(0) == 0) & (~d["t1_tox_90d"].fillna(False))
                     & (d["t1_ds_zt"].between(3, int(p["ds_max"])))
                     & (d["t1_min_abn_space"] > 0.0) & (d["t1_min_abn_space"] <= p["abn_max"])
                     & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 15, "abn_max": 12.0, "vol_max": 0.90, "op_lo": -0.03, "op_hi": 0.03},
        [{"ds_max": 13, "abn_max": 10.0, "vol_max": 0.80, "op_lo": -0.025, "op_hi": 0.025},
         {"ds_max": 17, "abn_max": 14.0, "vol_max": 1.00, "op_lo": -0.035, "op_hi": 0.035}],
        lambda d: 20.0 - d["t1_min_abn_space"])

    add("FamC_C4_AbnSafe18_Shrink_Active", "Family_C", "合规异动>18%+活跃波次(miss==0)+缩量回踩低吸", "t3c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(2, int(p["ds_max"])))
                     & (d["we_miss_streak"].fillna(99) == 0)
                     & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["t1_ret"] < 0.0)
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < 15.0)
                     & (d["open_ret"].between(-0.04, 0.01)),
        {"ds_max": 15, "vol_max": 0.80},
        [{"ds_max": 13, "vol_max": 0.70}, {"ds_max": 17, "vol_max": 0.90}],
        lambda d: d["we_elo_score"].fillna(1000.0))

    add("FamC_C5_Abn0_15_ds3_15_NoLasa", "Family_C", "控异动(0<余量<=15%,断板3-15天免撞s_abn12)+踢拉萨(<15%)(2025+暂态)", "t3c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"]
                     & (~d["t1_zdjk_active"].fillna(False)) & (d["t1_reg_letter_10d"].fillna(0) == 0)
                     & (d["t1_halt_10d"].fillna(0) == 0) & (~d["t1_tox_90d"].fillna(False))
                     & (d["t1_ds_zt"].between(3, int(p["ds_max"])))
                     & (d["t1_min_abn_space"] > 0.0) & (d["t1_min_abn_space"] <= p["abn_max"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < p["lasa_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 15, "abn_max": 15.0, "lasa_max": 15.0, "op_lo": -0.05, "op_hi": 0.05},
        [{"ds_max": 13, "abn_max": 13.0, "lasa_max": 13.0, "op_lo": -0.04, "op_hi": 0.04},
         {"ds_max": 17, "abn_max": 17.0, "lasa_max": 17.0, "op_lo": -0.06, "op_hi": 0.06}],
        lambda d: 20.0 - d["t1_min_abn_space"], era_scope="2025_PLUS")

    # --- FAMILY D: 大成交人气中军反复波段 (华胜天成模式, 对比 T+1 vs T+3/MA5, 剔重 Core30) ---
    add("FamD_D1_BigAmt_ShrinkMA5_T1", "Family_D", "20亿+人气中军多头缩量回踩MA5分歧低开(T+1)", "t1c",
        lambda d, p: d["is_species2"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (~d["is_core30_pool"])
                     & (d["t1_amt_20d_mean"] >= p["amt_min"]) & (d["t1_dist_ma20"] > 0.0)
                     & (d["t1_dist_ma5"].between(p["ma5_lo"], p["ma5_hi"]))
                     & (d["t1_ret"] < 0.0) & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"amt_min": 15.0, "ma5_lo": -0.04, "ma5_hi": 0.025, "vol_max": 0.90, "op_lo": -0.04, "op_hi": 0.01},
        [{"amt_min": 13.0, "ma5_lo": -0.035, "ma5_hi": 0.02, "vol_max": 0.80, "op_lo": -0.035, "op_hi": 0.008},
         {"amt_min": 18.0, "ma5_lo": -0.045, "ma5_hi": 0.03, "vol_max": 1.00, "op_lo": -0.045, "op_hi": 0.012}],
        lambda d: d["t1_amt_yi"].fillna(0.0))

    add("FamD_D2_BigAmt_ShrinkMA5_T3", "Family_D", "20亿+人气中军多头缩量回踩MA5分歧低开(T+3波段)", "t3c",
        lambda d, p: d["is_species2"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (~d["is_core30_pool"])
                     & (d["t1_amt_20d_mean"] >= p["amt_min"]) & (d["t1_dist_ma20"] > 0.0)
                     & (d["t1_dist_ma5"].between(p["ma5_lo"], p["ma5_hi"]))
                     & (d["t1_ret"] < 0.0) & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"amt_min": 15.0, "ma5_lo": -0.04, "ma5_hi": 0.025, "vol_max": 0.90, "op_lo": -0.04, "op_hi": 0.01},
        [{"amt_min": 13.0, "ma5_lo": -0.035, "ma5_hi": 0.02, "vol_max": 0.80, "op_lo": -0.035, "op_hi": 0.008},
         {"amt_min": 18.0, "ma5_lo": -0.045, "ma5_hi": 0.03, "vol_max": 1.00, "op_lo": -0.045, "op_hi": 0.012}],
        lambda d: d["t1_amt_yi"].fillna(0.0))

    add("FamD_D3_BigAmt_ActiveElo_MA5Exit", "Family_D", "中军活跃波次(miss==0)+中腰活龙+回踩破MA5止盈", "ma5",
        lambda d, p: d["is_species2"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_max_amt_20d"] >= p["max_amt"])
                     & (d["we_miss_streak"].fillna(99) == 0)
                     & (d["t1_dist_ma20"].between(-0.03, 0.12)) & (d["t1_amt_vs_ma5"] <= p["vol_max"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < 15.0)
                     & (d["open_ret"].between(-0.04, 0.01)),
        {"max_amt": 20.0, "vol_max": 0.90},
        [{"max_amt": 17.0, "vol_max": 0.80}, {"max_amt": 23.0, "vol_max": 1.00}],
        lambda d: d["we_elo_score"].fillna(1000.0))

    add("FamC_C5_Abn0_15_ds3_15_NoLasa", "Family_C", "控异动(0<余量<=15%,断板3-15天免撞s_abn12)+踢拉萨(<15%)(2025+暂态)", "t3c",
        lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"]
                     & (~d["t1_zdjk_active"].fillna(False)) & (d["t1_reg_letter_10d"].fillna(0) == 0)
                     & (d["t1_halt_10d"].fillna(0) == 0) & (~d["t1_tox_90d"].fillna(False))
                     & (d["t1_ds_zt"].between(3, int(p["ds_max"])))
                     & (d["t1_min_abn_space"] > 0.0) & (d["t1_min_abn_space"] <= p["abn_max"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < p["lasa_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"ds_max": 15, "abn_max": 15.0, "lasa_max": 15.0, "op_lo": -0.05, "op_hi": 0.05},
        [{"ds_max": 13, "abn_max": 13.0, "lasa_max": 13.0, "op_lo": -0.04, "op_hi": 0.04},
         {"ds_max": 17, "abn_max": 17.0, "lasa_max": 17.0, "op_lo": -0.06, "op_hi": 0.06}],
        lambda d: 20.0 - d["t1_min_abn_space"], era_scope="2025_PLUS")

    add("FamD_D4_BigAmt_DivergeGreen_T5", "Family_D", "30亿+人气大票断板分歧绿开(T+5趋势)", "t5c",
        lambda d, p: d["is_species2"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_max_amt_20d"] >= p["max_amt"]) & (d["t1_zt_cnt_20d"] >= 2)
                     & (d["t1_dist_ma10"].between(-0.03, 0.08))
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"max_amt": 25.0, "op_lo": -0.045, "op_hi": -0.003},
        [{"max_amt": 22.0, "op_lo": -0.04, "op_hi": -0.002},
         {"max_amt": 30.0, "op_lo": -0.05, "op_hi": -0.005}],
        lambda d: d["t1_amt_yi"].fillna(0.0))

    # --- FAMILY E: 知名游资/紫阳东路/量化席位反复进出信号 (严格 T-1 龙虎榜!) ---
    add("FamE_E1_ZYDL_Contrarian_Drop", "Family_E", "紫阳东路昨逆势净买>=1000万(昨未涨停/大跌)次日跟买", "t1c",
        lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_zydl_buy_w"].fillna(0.0) >= p["buy_w"])
                     & (d["t1_zydl_net_w"].fillna(-9e9) >= p["net_w"])
                     & ((~d["t1_is_zt"].fillna(False)) | (d["t1_ret"] <= 0.05))
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"buy_w": 1000.0, "net_w": 500.0, "op_lo": -0.06, "op_hi": 0.04},
        [{"buy_w": 850.0, "net_w": 400.0, "op_lo": -0.055, "op_hi": 0.035},
         {"buy_w": 1150.0, "net_w": 600.0, "op_lo": -0.065, "op_hi": 0.045}],
        lambda d: d["t1_zydl_net_w"].fillna(0.0))

    add("FamE_E2_OldSeat_Reentry_15d", "Family_E", "15日老游资席位二次回流同一高标(昨买>=1000万)", "t1c",
        lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_yz_reentry_cnt"].fillna(0.0) >= p["re_cnt"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) < p["lasa_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"re_cnt": 1.0, "lasa_max": 18.0, "op_lo": -0.05, "op_hi": 0.04},
        [{"re_cnt": 1.0, "lasa_max": 15.0, "op_lo": -0.045, "op_hi": 0.035},
         {"re_cnt": 1.0, "lasa_max": 21.0, "op_lo": -0.055, "op_hi": 0.045}],
        lambda d: d["t1_yz_all_net_w"].fillna(0.0))

    add("FamE_E3_YouziQuant_NoLasa_Diverge", "Family_E", "断板后游资+量化净买合力且低拉萨(<12%)", "t1c",
        lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"] >= 1)
                     & (d["t1_lhb_youzi_net_yi"].fillna(0.0) >= p["yz_min"])
                     & (d["t1_lhb_quant_net_yi"].fillna(0.0) >= p["qt_min"])
                     & (d["t1_lhb_lasa_buy_pct"].fillna(99.0) < p["lasa_max"])
                     & (d["open_ret"].between(-0.04, 0.04)),
        {"yz_min": 0.15, "qt_min": 0.05, "lasa_max": 12.0},
        [{"yz_min": 0.12, "qt_min": 0.03, "lasa_max": 10.0},
         {"yz_min": 0.18, "qt_min": 0.07, "lasa_max": 15.0}],
        lambda d: d["t1_lhb_youzi_net_yi"].fillna(0.0) + d["t1_lhb_quant_net_yi"].fillna(0.0))

    add("FamE_E4_Lasa_Trap_NegControl", "Family_E", "[负向对照]高拉萨接盘(>=20%)断板分歧", "t1c",
        lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_ds_zt"].between(1, 5)) & (d["t1_lhb_lasa_buy_pct"].fillna(0.0) >= 20.0)
                     & (d["open_ret"].between(-0.05, 0.03)),
        {"lasa": 20.0}, [], lambda d: d["t1_lhb_lasa_buy_pct"].fillna(0.0))

    add("FamE_E5_ZYDL_Rebound_FlatOpen", "Family_E", "紫阳东路昨净买>0+次日平开至微红(-2%至+2%,2026阶段)", "t1c",
        lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_zydl_net_w"].fillna(0.0) > p["net_min"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"net_min": 0.0, "op_lo": -0.02, "op_hi": 0.02},
        [{"net_min": 500.0, "op_lo": -0.015, "op_hi": 0.015},
         {"net_min": 0.0, "op_lo": -0.025, "op_hi": 0.025}],
        lambda d: d["t1_zydl_net_w"].fillna(0.0), era_scope="2026_ONLY")

    add("FamE_E6_ZYDL_15dRepeat_Flat", "Family_E", "紫阳东路15日回流高标(净买>0且既往15日曾上榜)+开[-3%,+3%]", "t1c",
        lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_zydl_net_w"].fillna(0.0) > 0.0) & (d["t1_zydl_prev15_cnt"].fillna(0.0) >= 1)
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"op_lo": -0.03, "op_hi": 0.03},
        [{"op_lo": -0.025, "op_hi": 0.025}, {"op_lo": -0.035, "op_hi": 0.035}],
        lambda d: d["t1_zydl_net_w"].fillna(0.0), era_scope="2026_ONLY")

    # --- FAMILY F: 高热度分歧买点 (ZSXQ 2025.02+ / TGB <=09:25 PIT, 严格禁止高潮追涨!) ---
    add("FamF_F1_ZSXQ_HighHeat_DropDip", "Family_F", "知识星球高热度(z60>=1.5)+昨下跌分歧低吸(2025.02+)", "t1c",
        lambda d, p: (d["date"] >= "2025-02-13") & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t1_zsxq_z60"].fillna(-9.0) >= p["z_min"])
                     & (d["t1_zsxq_risk_5d"].fillna(0.0) == 0.0)
                     & (~d["t1_is_zt"].fillna(False)) & (d["t1_ret"] <= p["ret_max"])
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"z_min": 1.5, "ret_max": -0.02, "op_lo": -0.05, "op_hi": 0.005},
        [{"z_min": 1.3, "ret_max": -0.015, "op_lo": -0.045, "op_hi": 0.008},
         {"z_min": 1.7, "ret_max": -0.025, "op_lo": -0.055, "op_hi": 0.0}],
        lambda d: d["t1_zsxq_z60"].fillna(0.0), era_scope="2025_02_PLUS")

    add("FamF_F2_ZSXQ_Preopen_GreenOpen", "Family_F", "知识星球盘前高讨论(preopen>=2)+绿开承接(2025.02+)", "t1c",
        lambda d, p: (d["date"] >= "2025-02-13") & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["t0_zsxq_preopen_cnt"].fillna(0.0) >= p["pre_min"])
                     & (d["t1_zsxq_risk_5d"].fillna(0.0) == 0.0)
                     & (~d["t1_is_zt"].fillna(False))
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"pre_min": 2.0, "op_lo": -0.05, "op_hi": -0.005},
        [{"pre_min": 2.0, "op_lo": -0.045, "op_hi": -0.003},
         {"pre_min": 3.0, "op_lo": -0.055, "op_hi": -0.008}],
        lambda d: d["t0_zsxq_preopen_cnt"].fillna(0.0), era_scope="2025_02_PLUS")

    add("FamF_F3_TGB_HighMention_GreenOpen", "Family_F", "淘股吧<=09:25多人提及(>=2)+非涨停分歧绿开(2025.02+)", "t1c",
        lambda d, p: (d["date"] >= "2025-02-12") & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["tgb_mention_cnt"].fillna(0.0) >= p["m_min"])
                     & (~d["t1_is_zt"].fillna(False)) & (d["t1_ds_zt"] >= 1)
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"m_min": 2.0, "op_lo": -0.05, "op_hi": 0.005},
        [{"m_min": 2.0, "op_lo": -0.045, "op_hi": 0.0},
         {"m_min": 3.0, "op_lo": -0.055, "op_hi": 0.008}],
        lambda d: d["tgb_mention_cnt"].fillna(0.0), era_scope="2025_02_PLUS",
        extra_windows=[("DENSE_26Q4", "2026-10-19", "2026-12-11")])

    add("FamF_F4_TGB_Bull_AntiClimax", "Family_F", "淘股吧<=09:25看多/观察+昨收跌分歧低开(2025.02+)", "t1c",
        lambda d, p: (d["date"] >= "2025-02-12") & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["tgb_bull_cnt"].fillna(0.0) >= p["b_min"])
                     & (d["t1_ret"] < 0.0) & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"b_min": 1.0, "op_lo": -0.05, "op_hi": 0.01},
        [{"b_min": 1.0, "op_lo": -0.045, "op_hi": 0.005},
         {"b_min": 2.0, "op_lo": -0.055, "op_hi": 0.012}],
        lambda d: d["tgb_bull_cnt"].fillna(0.0), era_scope="2025_02_PLUS",
        extra_windows=[("DENSE_26Q4", "2026-10-19", "2026-12-11")])

    add("FamF_F5_TGB_CoreConv_NoBear", "Family_F", "淘股吧<=09:25核心盯盘(conviction=core)+看多且零看空分歧开(2025.02+)", "t1c",
        lambda d, p: (d["date"] >= "2025-02-12") & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                     & (d["tgb_conv_core_cnt"].fillna(0.0) >= 1) & (d["tgb_pure_bull_cnt"].fillna(0.0) >= 1)
                     & (d["tgb_bear_cnt"].fillna(0.0) == 0)
                     & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
        {"op_lo": -0.03, "op_hi": 0.02},
        [{"op_lo": -0.025, "op_hi": 0.015}, {"op_lo": -0.035, "op_hi": 0.025}],
        lambda d: d["tgb_conv_core_cnt"].fillna(0.0) + d["tgb_pure_bull_cnt"].fillna(0.0),
        era_scope="2025_02_PLUS", extra_windows=[("DENSE_26Q4", "2026-10-19", "2026-12-11")])

    return pats


def run_systematic_scan(df: pd.DataFrame, ctx: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run all pattern candidates across primary + alternative exits & ±15% perturbations."""
    pats = build_patterns()
    exit_map = {
        "t1o": ("g_t1o", "ed_t1o", "hs_t1c"),
        "t1c": ("g_t1c", "ed_t1c", "hs_t1c"),
        "t2c": ("g_t2c", "ed_t2c", "hs_t1c"),
        "t3c": ("g_t3c", "ed_t3c", "hs_t3c"),
        "t5c": ("g_t5c", "ed_t5c", "hs_t3c"),
        "zt93": ("g_zt93", "ed_zt93", "hs_zt93"),
        "ma5": ("g_ma5", "ed_ma5", "hs_t3c"),
        "trail": ("g_trail", "ed_trail", "hs_t3c"),
    }
    rows = []
    trades_cache: dict[str, pd.DataFrame] = {}

    for pat in pats:
        pid = pat["pid"]
        m = pat["cond_fn"](df, pat["base_params"]).fillna(False)
        sub = df.loc[m].copy()
        if sub.empty:
            continue
        sub["_rank_score"] = pat["score_fn"](sub).astype(float)
        ov = compute_overlap_stats(sub)

        gcol, ecol, hcol = exit_map[pat["exit_mode"]]
        ws = list(ev.WINDOWS) + (pat["extra_windows"] or [])
        res = ev.eval_all_windows(sub, ctx["cal"], ctx["c3_ret"], gcol, ecol, hcol, "_rank_score", windows=ws)

        # Also check best alternative exit among t1c, t3c, zt93, ma5 on ALL_5Y & P3_2026
        alt_best = {}
        for em in ("t1o", "t1c", "t3c", "zt93", "ma5"):
            ag, ae, ah = exit_map[em]
            r_all = ev.eval_window(sub, ctx["cal"], ctx["c3_ret"], "2021-11-01", "2026-12-11", ag, ae, ah, "_rank_score")
            r_26 = ev.eval_window(sub, ctx["cal"], ctx["c3_ret"], "2026-01-01", "2026-12-11", ag, ae, ah, "_rank_score")
            alt_best[em] = (r_all["s1_nav80x"], r_26["s1_nav80x"], r_all["dew_avg80%"], r_26["dew_avg80%"])

        # Parameter perturbation stability (±15%)
        p_pass = 0
        p_tot = len(pat["perturbs"])
        for pp in pat["perturbs"]:
            mp = pat["cond_fn"](df, pp).fillna(False)
            sp = df.loc[mp].copy()
            if len(sp) < 5:
                continue
            sp["_rank_score"] = pat["score_fn"](sp).astype(float)
            r_p2 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2025-01-01", "2025-12-31", gcol, ecol, hcol, "_rank_score")
            r_p3 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2026-01-01", "2026-12-11", gcol, ecol, hcol, "_rank_score")
            if pat["era_scope"] == "5Y":
                r_p1 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2021-11-01", "2024-10-31", gcol, ecol, hcol, "_rank_score")
                ok = (r_p1["s1_nav80x"] > 1.0 and r_p2["s1_nav80x"] > 1.0 and r_p3["s1_nav80x"] > 1.0)
            elif pat["era_scope"] == "2026_ONLY":
                r_p4 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2026-07-01", "2026-12-11", gcol, ecol, hcol, "_rank_score")
                ok = (r_p3["s1_nav80x"] > 1.0 and r_p4["s1_nav80x"] > 1.0)
            else:
                ok = (r_p2["s1_nav80x"] > 1.0 and r_p3["s1_nav80x"] > 1.0)
            if ok:
                p_pass += 1

        # Flatten window metrics into matrix row
        row = {
            "pid": pid, "family": pat["family"], "name": pat["name"], "exit_mode": pat["exit_mode"],
            "era_scope": pat["era_scope"],
            "perturb_pass": f"{p_pass}/{p_tot}" if p_tot else "N/A",
            "alt_exits_summary": json.dumps(alt_best),
            **ov,
        }
        for wname, mdict in res.items():
            for mk, mv in mdict.items():
                row[f"{wname}__{mk}"] = mv
        rows.append(row)
        sub["pattern_id"] = pid
        sub["family"] = pat["family"]
        sub["exit_mode"] = pat["exit_mode"]
        sub["gross_ret"] = sub[gcol]
        sub["exit_date"] = sub[ecol]
        sub["hs_hold_ret"] = sub[hcol]
        trades_cache[pid] = sub

    return pd.DataFrame(rows), trades_cache


if __name__ == "__main__":
    t0 = time.time()
    ctx = c26.load_market_context()
    univ = pd.read_parquet(CACHE_DIR / "univ_full_pit.parquet")
    print(f"Loaded univ_full_pit: {univ.shape}")
    mat, tcache = run_systematic_scan(univ, ctx)
    mat.to_csv(CACHE_DIR / "raw_abcdef_matrix.csv", index=False)
    print(f"Scan finished in {time.time()-t0:.1f}s | {len(mat)} patterns evaluated")
    for r in mat.itertuples(index=False):
        p1 = getattr(r, "P1_21_24__s1_nav80x", 1.0)
        p2 = getattr(r, "P2_2025__s1_nav80x", 1.0)
        p3 = getattr(r, "P3_2026__s1_nav80x", 1.0)
        p4 = getattr(r, "P4_26H2__s1_nav80x", 1.0)
        d3 = getattr(r, "P3_2026__dew_avg80%", 0.0)
        n3 = getattr(r, "P3_2026__n", 0)
        print(f"  {r.pid:34s} | n26={n3:4d} | P1={p1:6.3f}x P2={p2:6.3f}x P3={p3:6.3f}x(DEW={d3:+.2f}%) P4={p4:6.3f}x | stab={r.perturb_pass}")
