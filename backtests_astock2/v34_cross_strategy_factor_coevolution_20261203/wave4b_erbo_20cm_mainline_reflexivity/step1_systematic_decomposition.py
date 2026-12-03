#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_systematic_decomposition.py — Wave 4B Massive Systematic Decomposition (Strictly IS + VAL_EX924 Only!).
ZERO VAULT PEEK: never reads any row > 2025-06-30.
Dissects all 6 physical sub-engines of Table 2 (SW2 + SUB_THEME), Table 1 stock facts,
dynamic quadrant state transitions, 2nd-order cross-layer interactions, holding windows (3/4/5/7d),
causal SpiralBreak exit paired-entry check, 20cm ZT+Inst continuous slope fusion, and regime slices.
Outputs: decomposition_atlas.csv
Zero yfinance (D12). Peak RSS < 1800 MB.
"""
from __future__ import annotations

import os
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4B_DIR = Path(__file__).resolve().parent
COEV_DIR = W4B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W3_CACHE = COEV_DIR / "wave3_six_strategy_grand_showdown/_cache"
FS_DIR = COEV_DIR.parent.parent / "data/feature_store"
for p in (str(W4B_DIR), str(COEV_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _coev_engine as ce  # noqa: E402
from scorecards_erbo_thermo import compute_erbo_thermo_scorecards  # noqa: E402
from scorecards_20cm_thermo import compute_20cm_thermo_scorecards  # noqa: E402
from run_erbo_r1_to_r9 import gate_erbo, E2_EXITS  # noqa: E402
from run_20cm_r1_to_r9 import gate_20cm, E3_EXITS  # noqa: E402
import wave4b_features as w4f  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"

SFC_COMPACT_COLS = [
    "date", "code6", "lhb_listed", "lhb_inst_net_yi", "lhb_lasa_buy_pct",
    "rz_amt_share", "zt_cnt_20d", "zt_cnt_60d", "dist_ma20", "dd_from_20d_high",
    "fund_cnt", "top50_pm_cnt", "lock_top10_pct", "real_free_mcap_yi",
]


def pwl(arr: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(arr, dtype=np.float64), xp, fp), 1)


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(np.float64)


def compute_causal_open_h_outcomes(df: pd.DataFrame, H: int, buy_mode: str = "OPEN") -> pd.DataFrame:
    """Strictly causal T+1 09:25 (or EOD) entry -> T+buy_h+H 09:25 open sell with LDT deferral."""
    n = len(df)
    bh = 0 if buy_mode == "EOD" else 1
    if buy_mode == "EOD":
        ok_in = (df["t0_sell_c_str"].to_numpy(np.int8) == 1) & np.isfinite(df["t0_p_in"].to_numpy(float)) & (df["t0_p_in"].to_numpy(float) > 0)
        p_in = df["t0_p_in"].to_numpy(float)
    else:
        ok_in = (df["t1_buyable_open"].to_numpy(np.int8) == 1) & np.isfinite(df["t1_p_in"].to_numpy(float)) & (df["t1_p_in"].to_numpy(float) > 0)
        p_in = df["t1_p_in"].to_numpy(float)

    ht_m = np.column_stack([df[f"f_ht_{h}"].to_numpy(np.int8) for h in range(15)])
    ao_m = np.column_stack([df[f"f_ao_{h}"].to_numpy(float) for h in range(15)])
    so_m = np.column_stack([df[f"f_sello_{h}"].to_numpy(np.int8) for h in range(15)])
    dt_m = np.column_stack([df[f"f_dt_{h}"].astype(str).to_numpy() for h in range(15)])

    target_h = bh + H
    ex_h_arr = np.full(n, -1, dtype=np.int16)
    p_ex_arr = np.full(n, np.nan, dtype=float)
    rsn_arr = ["INVALID"] * n
    e_dt_arr = dt_m[:, bh]
    x_dt_arr = [""] * n

    for i in range(n):
        if not ok_in[i]:
            continue
        for h in range(target_h, 15):
            if ht_m[i, h] == 1 and so_m[i, h] == 1 and np.isfinite(ao_m[i, h]) and ao_m[i, h] > 0:
                ex_h_arr[i] = h
                p_ex_arr[i] = ao_m[i, h]
                rsn_arr[i] = f"OPEN_H{H}" if h == target_h else f"OPEN_H{H}_DEFER"
                x_dt_arr[i] = str(dt_m[i, h])
                break
    ok_f = ok_in & (ex_h_arr > bh) & np.isfinite(p_ex_arr) & (p_ex_arr > 0)
    g_ret = np.where(ok_f, p_ex_arr / np.maximum(p_in, 1e-6) - 1.0, np.nan)
    return pd.DataFrame({
        "ok": ok_f, "buy_h": bh, "ex_h": ex_h_arr, "p_in": p_in, "p_ex": p_ex_arr,
        "g_ret": g_ret, "exit_rsn": rsn_arr, "entry_date": e_dt_arr, "exit_date": x_dt_arr,
    }, index=df.index)


def eval_variant(
    df: pd.DataFrame,
    outcomes: pd.DataFrame,
    cal_df: pd.DataFrame,
    sc_arr: np.ndarray,
    thr: float,
    gate: np.ndarray,
    cd_stop: int,
    base_is: float,
    base_val: float,
    strategy: str,
    category: str,
    exp_name: str,
    desc: str,
    ret_col: str = "is_5d_t1o_ret",
    signal_col: str | None = None,
) -> dict[str, Any]:
    df["_sc_tmp"] = np.clip(sc_arr, 0.0, 100.0)
    s_is = ce.run_single_slot_sim(df, outcomes, cal_df, "_sc_tmp", thr, "tie_thermo", gate, IS_LO, IS_HI, 30, cd_stop, 1, False)
    s_vl = ce.run_single_slot_sim(df, outcomes, cal_df, "_sc_tmp", thr, "tie_thermo", gate, VAL_LO, VAL_HI, 30, cd_stop, 1, True)
    mi = ce.compute_metrics(s_is)
    mv = ce.compute_metrics(s_vl)

    ic_is, ic_val = np.nan, np.nan
    if signal_col is not None and signal_col in df.columns and ret_col in df.columns:
        v = pd.to_numeric(df[signal_col], errors="coerce").to_numpy(float)
        r = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(float)
        m_b = gate & outcomes["ok"].to_numpy(bool) & np.isfinite(v) & np.isfinite(r)
        sd_a = df["sig_date"].astype(str).to_numpy()
        m1 = m_b & (sd_a <= IS_HI)
        m2 = m_b & (sd_a >= VAL_LO) & (~((sd_a >= "2024-09-24") & (sd_a <= "2024-10-10")))
        if m1.sum() > 30 and np.std(v[m1]) > 1e-9:
            ic_is = float(spearmanr(v[m1], r[m1]).statistic)
        if m2.sum() > 30 and np.std(v[m2]) > 1e-9:
            ic_val = float(spearmanr(v[m2], r[m2]).statistic)

    comb_mult = mi["mult"] * mv["mult"]
    base_comb = base_is * base_val
    return {
        "strategy": strategy,
        "category": category,
        "exp_name": exp_name,
        "description": desc,
        "is_mult": mi["mult"],
        "is_n": mi["n"],
        "is_wr": mi["wr_pct"],
        "is_mdd": mi["mdd_pct"],
        "is_calmar": mi["calmar"],
        "val_mult": mv["mult"],
        "val_n": mv["n"],
        "val_wr": mv["wr_pct"],
        "val_mdd": mv["mdd_pct"],
        "val_calmar": mv["calmar"],
        "comb_is_val": round(comb_mult, 4),
        "d_is": round(mi["mult"] - base_is, 4),
        "d_val": round(mv["mult"] - base_val, 4),
        "d_comb_pct": round((comb_mult / max(base_comb, 1e-6) - 1.0) * 100.0, 2),
        "both_beat_base": bool((mi["mult"] >= base_is - 1e-4) and (mv["mult"] >= base_val - 1e-4) and (comb_mult > base_comb + 0.01)),
        "ic_is": round(ic_is, 4) if np.isfinite(ic_is) else None,
        "ic_val": round(ic_val, 4) if np.isfinite(ic_val) else None,
    }


def _atomic_pwl_experiments(df: pd.DataFrame, base_sc: np.ndarray, mode: str) -> list[tuple[str, str, str, np.ndarray, str | None]]:
    exps: list[tuple[str, str, str, np.ndarray, str | None]] = []

    def add_pwl(cat: str, nm: str, col: str, xp: list[float], fp: list[float], desc: str):
        delta = pwl(gcol(df, col, xp[0]), xp, fp)
        exps.append((cat, nm, desc, base_sc + delta, col))

    # --- Sub-Engine 1: Capital Flow Scissors & Amount Surge ---
    add_pwl("SE1_Flow", "se1_dual_amt_surge", "mr_dual_amt_surge_20d", [0.8, 1.1, 1.5, 2.2], [-2.5, 0.0, 1.5, 3.0], "双层成交额突增20d斜率")
    add_pwl("SE1_Flow", "se1_bsub_amt_surge", "mr_bsub_amt_surge_20d", [0.8, 1.1, 1.5, 2.2], [-2.5, 0.0, 1.5, 3.0], "细分主线成交额突增20d")
    add_pwl("SE1_Flow", "se1_amt_sh_2d_chg", "mr_dual_F_amt_share_2d_chg", [-0.005, 0.0, 0.004, 0.010], [-2.0, 0.0, 1.5, 3.0], "2日板块占比变化")
    add_pwl("SE1_Flow", "se1_rel_spread_2d", "mr_dual_F_rel_spread_ratio_2d", [-0.25, 0.0, 0.25, 0.55], [-2.5, 0.0, 1.5, 3.0], "2日相对大盘放量净差比")
    add_pwl("SE1_Flow", "se1_up_dn_spread_2d", "mr_dual_F_up_dn_spread_ratio_2d", [-0.20, 0.0, 0.25, 0.50], [-2.5, 0.0, 1.5, 3.0], "2日放量上涨减下跌净差比")
    add_pwl("SE1_Flow", "se1_rk_amt_sh_2d", "mr_dual_rk_amt_sh_2d_chg", [0.25, 0.50, 0.75, 0.92], [-2.0, 0.0, 1.2, 2.5], "占比突增截面分位")

    # --- Sub-Engine 2: Big Core & ZT / 20cm Breadth ---
    add_pwl("SE2_CoreZT", "se2_big_core_up_2d", "mr_dual_F_big_core_up_2d", [0.0, 2.0, 5.0, 10.0], [-2.0, 0.0, 1.8, 3.5], "2日核心大中军>=3%家数")
    add_pwl("SE2_CoreZT", "se2_big_core_up5", "mr_dual_F_big_core_up5", [0.0, 1.0, 3.0, 6.0], [-1.5, 0.0, 1.8, 3.2], "日核心大中军>=5%家数")
    add_pwl("SE2_CoreZT", "se2_big_core_net_pos", "mr_dual_F_big_core_net", [-3.0, 0.0, 2.0, 6.0], [-3.0, 0.0, 1.8, 3.5], "核心大中军净强(涨减跌)")
    add_pwl("SE2_CoreZT", "se2_big_core_dn_pen", "mr_dual_F_big_core_dn", [0.0, 1.5, 4.0], [0.5, -1.0, -3.5], "核心大中军大跌扣分")
    add_pwl("SE2_CoreZT", "se2_zt_breadth_pos", "mr_dual_F_zt_breadth_2d", [0.0, 3.0, 7.0, 14.0], [-1.5, 0.0, 1.5, 3.0], "2日板块涨停广度正向")
    add_pwl("SE2_CoreZT", "se2_zt_breadth_anti_crowd", "mr_dual_F_zt_breadth_2d", [1.0, 5.0, 12.0, 22.0], [1.0, 1.5, -0.5, -3.0], "2日涨停过热反拥挤(适合缩量)")
    add_pwl("SE2_CoreZT", "se2_early_seal_anti_crowd", "mr_dual_F_early_seal_ratio_2d", [0.0, 0.25, 0.55], [1.0, 0.0, -2.5], "早封过热反指")
    add_pwl("SE2_CoreZT", "se2_20cm_elastic_2d", "mr_max_el20_2d", [0.0, 1.0, 3.0, 6.0], [-1.5, 0.5, 2.0, 3.8], "2日20cm弹性股数量")
    add_pwl("SE2_CoreZT", "se2_consec_zt_2d", "mr_dual_F_consec_zt_2d", [0.0, 2.0, 5.0], [-1.0, 0.5, 2.5], "2日连板高度支撑")

    # --- Sub-Engine 3: Institutional LHB + 20cm Beacons + Margin ---
    add_pwl("SE3_InstBcn", "se3_lhb_inst_net_2d", "mr_dual_F_lhb_inst_net_2d_yi", [-0.5, 0.0, 1.0, 3.5], [-1.5, 0.0, 2.0, 4.0], "板块2日龙虎榜机构净买(亿)")
    add_pwl("SE3_InstBcn", "se3_lhb_inst_cnt_2d", "mr_dual_F_lhb_inst_cnt_2d", [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 2.0, 3.5], "板块2日机构上榜次数")
    add_pwl("SE3_InstBcn", "se3_bcn05_2d", "mr_max_b05_2d", [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 3.5, 4.5], "2日20cm>=0.5亿机构灯塔数")
    add_pwl("SE3_InstBcn", "se3_bcn08_2d", "mr_max_b08_2d", [0.0, 1.0, 2.0], [0.0, 2.5, 4.5], "2日20cm>=0.8亿机构扫板灯塔数")
    add_pwl("SE3_InstBcn", "se3_bcn08_net_yi", "mr_max_b08_net", [0.0, 0.8, 2.0, 4.0], [0.0, 2.0, 3.5, 4.5], "2日20cm灯塔机构净买总额(亿)")
    add_pwl("SE3_InstBcn", "se3_margin_net_2d", "mr_dual_F_margin_net_2d_chg", [-0.002, 0.0, 0.002, 0.005], [-1.5, 0.0, 1.2, 2.5], "两融2日净买入变化")

    # --- Sub-Engine 4: Multi-Wave Catalysts vs Dead Broker Hype + Reg/US ---
    add_pwl("SE4_CatInfo", "se4_cat_waves_10d", "mr_dual_F_catalyst_waves_10d", [0.0, 1.0, 2.0, 3.0], [-2.0, 0.0, 2.2, 3.8], "10日独立催化波峰次数")
    add_pwl("SE4_CatInfo", "se4_flash_1d_z60_anti", "mr_sw2_F_flash_1d_z60", [0.0, 1.0, 2.5], [0.5, -0.8, -2.8], "SW2 1日突发快讯拥挤反指")
    add_pwl("SE4_CatInfo", "se4_news_delta_7d", "mr_dual_F_news_delta_7d", [-0.5, 0.3, 1.2, 2.5], [-1.0, 0.5, 1.5, 0.0], "7日快讯增量甜区(倒U防过热)")
    add_pwl("SE4_CatInfo", "se4_broker_z60_anti", "mr_dual_F_broker_z60", [0.0, 1.0, 2.5], [0.5, -1.0, -3.0], "卖方研报密度拥挤陷阱")
    add_pwl("SE4_CatInfo", "se4_ir_z60_pos", "mr_sw2_F_ir_z60", [-0.5, 0.5, 2.0], [-0.5, 0.5, 2.0], "互动易问答热度共振")
    add_pwl("SE4_CatInfo", "se4_us_decouple", "mr_sw2_F_us_decouple_signal", [0.0, 1.0], [0.0, 2.5], "美股隔夜强映射/抗跌信号")
    add_pwl("SE4_CatInfo", "se4_reg_supp_pen", "mr_dual_F_reg_suppression_5d", [0.0, 1.0, 3.0], [0.5, -1.8, -4.0], "5日监管压制密度扣分")

    # --- Sub-Engine 5: Reflexivity Spiral + Break + Diffusion Relay ---
    add_pwl("SE5_Reflex", "se5_spiral_slope", "mr_dual_F_news_to_flow_spiral", [0.0, 0.8, 2.0, 3.2], [-2.0, 0.5, 2.5, 4.0], "新闻->资金正反馈螺旋斜率")
    add_pwl("SE5_Reflex", "se5_diff_new_5d", "mr_dual_F_diffusion_new_5d", [0.0, 1.5, 4.0, 8.0], [-1.5, 0.5, 2.0, 3.5], "5日新领涨股扩散数量")
    add_pwl("SE5_Reflex", "se5_diff_relay_5d", "mr_dual_F_diffusion_relay_5d", [0.0, 0.12, 0.30, 0.55], [-2.0, 0.5, 2.2, 4.0], "5日二次扩散接力比")
    add_pwl("SE5_Reflex", "se5_rot_vel_pos", "mr_dual_F_rotation_velocity", [-0.5, 0.0, 0.5, 1.2], [-2.0, 0.0, 1.8, 3.2], "资金切换流入加速度")
    add_pwl("SE5_Reflex", "se5_brk_penalty", "mr_any_brk", [0.0, 1.0], [0.5, -4.0], "螺旋断裂警报扣分(风控避雷)")
    add_pwl("SE5_Reflex", "se5_brk_contrarian", "mr_bsub_F_spiral_break_alert", [0.0, 1.0], [0.0, 3.0], "螺旋断裂首次分歧低吸加分(对比测试)")
    add_pwl("SE5_Reflex", "se5_dual_t4_slope", "mr_dual_score_track4_reflex", [15.0, 32.0, 50.0, 72.0], [-3.5, -0.5, 1.8, 4.0], "第4轨反身性总分连续斜率")
    add_pwl("SE5_Reflex", "se5_dual_t4_nobrk", "mr_dual_score_t4_no_brk_pen", [15.0, 32.0, 50.0, 72.0], [-3.5, -0.5, 1.8, 4.0], "第4轨无断裂扣分版斜率")
    add_pwl("SE5_Reflex", "se5_bsub_t3_static", "mr_bsub_score_track3_static", [20.0, 40.0, 58.0, 78.0], [-3.0, 0.0, 1.8, 3.5], "细分主线静态共振第3轨")
    add_pwl("SE5_Reflex", "se5_bsub_t2_money", "mr_bsub_score_track2_money", [20.0, 40.0, 60.0, 80.0], [-3.0, 0.0, 1.8, 3.5], "细分主线纯资金第2轨")

    # --- Sub-Engine 6: Dual-Layer Scissors & External Siphon ---
    add_pwl("SE6_Scissor", "se6_scis_t4", "mr_scis_t4", [-15.0, 0.0, 12.0, 28.0], [-2.0, 0.0, 1.5, 3.0], "细分产业减SW2 T4剪刀差")
    add_pwl("SE6_Scissor", "se6_scis_rel5", "mr_scis_rel5", [-0.04, 0.0, 0.03, 0.08], [-1.5, 0.0, 1.5, 2.8], "细分产业减SW2 5日强弱差")
    add_pwl("SE6_Scissor", "se6_theme_rel_5d", "mr_dual_theme_rel_5d", [-0.04, 0.0, 0.04, 0.10], [-2.0, 0.0, 1.5, 3.0], "板块5日超额强弱")
    add_pwl("SE6_Scissor", "se6_theme_rel_10d", "mr_dual_theme_rel_10d", [-0.06, 0.0, 0.06, 0.15], [-2.0, 0.0, 1.5, 3.0], "板块10日超额强弱")
    add_pwl("SE6_Scissor", "se6_other_top1_r1", "mr_dual_other_top1_r1", [0.01, 0.03, 0.06, 0.10], [-2.0, 0.0, 1.5, 3.0], "外部最强板块1日涨幅(风险偏好)")
    add_pwl("SE6_Scissor", "se6_ext_yizi_anti", "mr_dual_ext_yizi_amt_share", [0.0, 0.02, 0.06], [0.5, -0.5, -3.0], "外部一字板抽血占比扣分")

    # --- Dynamic Quadrant State Transitions ---
    qb = gcol(df, "mr_bsub_quad", 0.0)
    q_sc = np.where(qb == 1, 2.5, np.where(qb == 2, 1.5, np.where(qb == 3, -3.0, np.where(qb == 4, -2.5, -1.5))))
    exps.append(("StateTrans", "st_quad_static_pwl", "四象限连续打分(Q1+2.5/Q2+1.5/Q0-1.5/Q3-3/Q4-2.5)", base_sc + q_sc, "mr_bsub_quad"))
    exps.append(("StateTrans", "st_q1_or_q2_bonus", "仅Q1或Q2主线加分(+2.5 vs Q0/Q3/Q4 -1.5)", base_sc + np.where((gcol(df, "mr_any_q1") > 0.5) | (gcol(df, "mr_any_q2") > 0.5), 2.5, -1.5), "mr_any_q1"))
    exps.append(("StateTrans", "st_q2_to_q1_ignite", "Q2潜伏转Q1共振点火(+3.5)", base_sc + np.where(gcol(df, "mr_any_q2q1") > 0.5, 3.5, 0.0), "mr_any_q2q1"))
    q1_stk = gcol(df, "mr_bsub_q1_streak", 0.0)
    exps.append(("StateTrans", "st_q1_streak_early_mid", "Q1连续天数分段(1-3d:+2.5, 4-5d:+1.0, >=7d:-1.5)", base_sc + pwl(q1_stk, [0.0, 1.0, 3.0, 6.0, 9.0], [0.0, 2.5, 2.5, 0.0, -2.0]), "mr_bsub_q1_streak"))
    exps.append(("StateTrans", "st_q1_to_q34_decay_pen", "Q1转Q3/Q4退化重罚(-4.0)", base_sc + np.where(gcol(df, "mr_bsub_tr_q1_to_q34") > 0.5, -4.0, 0.0), "mr_bsub_tr_q1_to_q34"))
    exps.append(("StateTrans", "st_brk_recovery", "螺旋断裂后1-2日修复转Q1/Q2加分(+3.0)", base_sc + np.where(gcol(df, "mr_any_brk_rec") > 0.5, 3.0, 0.0), "mr_any_brk_rec"))
    exps.append(("StateTrans", "st_q1_days_10d", "近10日Q1共振天数斜率", base_sc + pwl(gcol(df, "mr_bsub_q1_days_10d"), [0.0, 2.0, 5.0, 8.0], [-1.5, 0.5, 2.2, 3.0]), "mr_bsub_q1_days_10d"))
    exps.append(("StateTrans", "st_t4_slope_3d", "3日主线反身性加速斜率", base_sc + pwl(gcol(df, "mr_dual_t4_slope_3d"), [-15.0, 0.0, 12.0, 25.0], [-2.5, 0.0, 2.0, 3.5]), "mr_dual_t4_slope_3d"))

    # --- Table 1 Stock-Level Objective Facts ---
    add_pwl("Table1_Stk", "t1_stk_inst_today", "sfc_lhb_inst_net_yi", [-0.3, 0.0, 0.3, 0.8], [-1.5, 0.0, 2.0, 4.0], "个股当日龙虎榜机构净买(亿)")
    add_pwl("Table1_Stk", "t1_stk_inst_5d", "stk_inst_5d_yi", [-0.3, 0.0, 0.3, 1.0], [-1.5, 0.0, 2.0, 4.0], "个股近5日机构净买(亿)")
    add_pwl("Table1_Stk", "t1_lhb_lasa_anti", "sfc_lhb_lasa_buy_pct", [0.0, 10.0, 25.0], [0.5, -1.0, -3.5], "龙虎榜拉萨散户买额占比扣分")
    add_pwl("Table1_Stk", "t1_rz_amt_anti", "sfc_rz_amt_share", [0.03, 0.08, 0.14, 0.22], [0.8, 0.2, -1.2, -3.0], "融资买入占成交额过高拥挤扣分")
    add_pwl("Table1_Stk", "t1_zt_cnt_20d", "sfc_zt_cnt_20d", [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 2.0, 3.0], "个股近20日涨停次数基因")
    add_pwl("Table1_Stk", "t1_fund_cnt", "sfc_fund_cnt", [0.0, 2.0, 10.0, 30.0], [-0.5, 0.5, 1.5, 2.5], "公募持仓家数")
    add_pwl("Table1_Stk", "t1_lock_top10", "sfc_lock_top10_pct", [25.0, 45.0, 65.0], [-1.0, 0.5, 2.0], "前十大流通股东锁仓比例")

    # --- Cross-Layer 2nd-Order Interactions ---
    shr = gcol(df, "e2_shrink_vs_pk", 0.5)
    t4_d = gcol(df, "mr_dual_score_track4_reflex", 30.0)
    t4_nb = gcol(df, "mr_dual_score_t4_no_brk_pen", 30.0)
    bc_u2 = gcol(df, "mr_dual_F_big_core_up_2d", 0.0)
    bc_net = gcol(df, "mr_dual_F_big_core_net", 0.0)
    cw = gcol(df, "mr_dual_F_catalyst_waves_10d", 0.0)
    rel5 = gcol(df, "mr_dual_F_diffusion_relay_5d", 0.0)
    el20 = gcol(df, "mr_max_el20_2d", 0.0)
    b08 = gcol(df, "mr_max_b08_2d", 0.0)
    b05 = gcol(df, "mr_max_b05_2d", 0.0)
    d_ma20_raw = pd.to_numeric(df.get("sfc_dist_ma20", np.nan), errors="coerce").to_numpy(np.float64)
    d_ma20 = np.where(np.isfinite(d_ma20_raw), d_ma20_raw, gcol(df, "d1_bias_ma20", 0.0))
    lasa10 = gcol(df, "d3_lhasa_max_10d", 0.0)
    inst2d = gcol(df, "mr_dual_F_lhb_inst_net_2d_yi", 0.0)
    brk = gcol(df, "mr_any_brk", 0.0)
    stk_i5 = gcol(df, "stk_inst_5d_yi", 0.0) + np.maximum(gcol(df, "sfc_lhb_inst_net_yi", 0.0), 0.0)

    if mode == "ERBO":
        add_pwl("Table1_Stk", "t1_dist_ma20_pos", "sfc_dist_ma20", [-0.08, 0.0, 0.12, 0.30], [-2.5, 0.0, 1.8, 3.0], "20日均线之上强趋势二波(不接破位)")
        inter1 = pwl(cw * np.clip(1.0 - shr, 0.0, 1.0), [0.0, 0.7, 1.5, 2.5], [-1.5, 0.5, 2.2, 3.5])
        exps.append(("Inter_ERBO", "x_erbo_catwave_x_shrink", "多波次催化>=2 × 缩量程度", base_sc + inter1, None))
        inter2 = pwl(bc_u2 * np.clip(1.0 - shr, 0.0, 1.0), [0.0, 1.5, 4.0, 8.0], [-1.5, 0.5, 2.2, 3.8])
        exps.append(("Inter_ERBO", "x_erbo_bigcore_x_shrink", "大中军活跃 × 缩量程度", base_sc + inter2, None))
        inter3 = pwl(np.where(brk < 0.5, 1.0, 0.3) * rel5 * np.clip(bc_net + 2.0, 0.0, 6.0), [0.0, 0.3, 0.9, 2.0], [-1.5, 0.5, 2.2, 3.8])
        exps.append(("Inter_ERBO", "x_erbo_relay_x_core_nobrk", "二次扩散接力 × 大中军稳住 × 非断裂", base_sc + inter3, None))
        inter4 = pwl(inst2d * (1.0 - np.clip(lasa10, 0.0, 0.5)), [-0.3, 0.0, 1.0, 3.0], [-1.5, 0.0, 2.2, 3.8])
        exps.append(("Inter_ERBO", "x_erbo_inst2d_x_clean_chip", "板块机构净买 × 低拉萨散户筹码", base_sc + inter4, None))
        inter5 = pwl(t4_nb, [15.0, 30.0, 50.0, 70.0], [-2.5, 0.0, 1.5, 2.8]) + pwl(d_ma20, [-0.06, 0.02, 0.15], [-2.5, 0.5, 2.0])
        exps.append(("Inter_ERBO", "x_erbo_t4_x_trend_ma20", "反身性主线分 + 均线之上强势二波", base_sc + inter5, None))
        inter6 = pwl(b05, [0.0, 1.0, 2.0], [0.0, 1.8, 3.2]) + pwl(gcol(df, "mr_dual_amt_surge_20d", 1.0), [0.8, 1.1, 1.6], [-1.8, 0.3, 2.5])
        exps.append(("Inter_ERBO", "x_erbo_bcn05_plus_amtsurge", "20cm机构灯塔 + 板块放量承接", base_sc + inter6, None))
    else:
        add_pwl("Table1_Stk", "t1_dist_ma20_low", "sfc_dist_ma20", [-0.05, 0.04, 0.12, 0.24], [2.8, 1.2, -1.0, -3.5], "低位补涨(避免已高偏离追涨)")
        add_pwl("Table1_Stk", "t1_dd20_room", "sfc_dd_from_20d_high", [-0.25, -0.10, -0.02, 0.0], [2.5, 1.2, -0.8, -2.5], "距20日高点留足补涨空间")
        inter1 = pwl(np.where(brk < 0.5, 1.0, 0.0) * (b08 * 1.5 + b05 * 0.7) * (1.0 + rel5), [0.0, 0.8, 2.0, 4.0], [-0.5, 1.8, 3.2, 4.5])
        exps.append(("Inter_20CM", "x_20cm_beacon_x_relay_nobrk", "20cm机构扫板灯塔 × 扩散接力 × 无断裂", base_sc + inter1, None))
        inter2 = pwl(el20, [0.0, 1.0, 3.0, 6.0], [-1.2, 0.8, 2.2, 3.5]) * pwl(d_ma20, [-0.04, 0.06, 0.16, 0.26], [1.4, 1.0, 0.3, -1.2])
        exps.append(("Inter_20CM", "x_20cm_el20_x_low_ma20", "20cm弹性主线活跃 × 个股低偏离真补涨", base_sc + inter2, None))
        inter3 = pwl(stk_i5, [0.0, 0.2, 0.6, 1.2], [0.0, 1.5, 3.0, 4.5]) + pwl(t4_d, [18.0, 35.0, 55.0], [-2.0, 0.8, 2.5])
        exps.append(("Inter_20CM", "x_20cm_stk_inst_plus_t4", "个股机构净买斜率 + 主线反身性", base_sc + inter3, None))
        q_ok = ((gcol(df, "mr_any_q1") > 0.5) | (gcol(df, "mr_any_q2") > 0.5)).astype(float)
        rz_s = gcol(df, "sfc_rz_amt_share", 0.06)
        inter4 = np.where(q_ok > 0.5, 2.2, -1.5) + pwl(rz_s, [0.03, 0.09, 0.18], [1.2, 0.0, -2.5]) + np.where(brk > 0.5, -3.5, 0.3)
        exps.append(("Inter_20CM", "x_20cm_q12_lowrz_nobrk", "Q1/Q2真主线 + 低融资拥挤 + 无螺旋断裂", base_sc + inter4, None))
        inter5 = pwl(gcol(df, "mr_dual_F_diffusion_new_5d", 0.0) * np.clip(bc_net + 2.0, 0.0, 6.0), [0.0, 4.0, 12.0, 28.0], [-2.0, 0.5, 2.5, 4.0])
        exps.append(("Inter_20CM", "x_20cm_diffnew_x_bigcore", "新领涨扩散 × 大中军净强", base_sc + inter5, None))
        dead_trap = np.where(gcol(df, "mr_all_q3") > 0.5, -3.5, 0.0) + np.where(brk > 0.5, -3.0, 0.0) + pwl(gcol(df, "mr_dual_F_broker_z60", 0.0), [0.5, 1.5, 2.8], [0.0, -1.5, -3.0])
        exps.append(("Inter_20CM", "x_20cm_dead_hype_trap", "剔除死叙事Q3+螺旋断裂+卖方过热陷阱", base_sc + dead_trap, None))

    return exps


def _run_erbo_decomp(cal: pd.DataFrame) -> list[dict[str, Any]]:
    print("[Step 1] Loading ERBO IS+VAL pool & attaching Table 1 + Table 2...")
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    df_eb = pd.concat([pd.read_parquet(W3_CACHE / f"pool_erbo_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    df_eb = df_eb.loc[:, ~df_eb.columns.duplicated()].reset_index(drop=True)
    sc_eb = compute_erbo_thermo_scorecards(df_eb, 0.80, 0.80)
    for c in sc_eb.columns:
        df_eb[c] = sc_eb[c].values
    feats_eb = ctx.attach_to_pool(df_eb, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    df_eb = pd.concat([df_eb, feats_eb], axis=1)
    del feats_eb, ctx, sc_eb; gc.collect()

    rows: list[dict[str, Any]] = []
    gate_eb = gate_erbo(df_eb, 0.50, 1e9)
    out_eb_base = ce.precompute_exit_outcomes(df_eb, "OPEN", E2_EXITS["BASE"])
    out_eb_oh7 = compute_causal_open_h_outcomes(df_eb, 7, "OPEN")
    base_eb = gcol(df_eb, "sc_inst_t1o", 50.0)

    r0_eb = eval_variant(df_eb, out_eb_base, cal, base_eb, 88.0, gate_eb, 3, 1.0, 1.0, "ERBO_T1O_BASE", "Baseline", "W2A_Inst_T1O", "Wave 2A基线", "is_5d_t1o_ret")
    b_eb_is, b_eb_vl = r0_eb["is_mult"], r0_eb["val_mult"]
    r0_eb["d_is"] = 0.0; r0_eb["d_val"] = 0.0; r0_eb["d_comb_pct"] = 0.0
    rows.append(r0_eb)

    r0_eb_oh = eval_variant(df_eb, out_eb_oh7, cal, base_eb, 88.0, gate_eb, 3, 1.0, 1.0, "ERBO_OpenH7", "Baseline", "W2A_OpenH7", "严格T+1开盘买/T+7开盘卖", "is_5d_t1o_ret")
    oh_is, oh_vl = r0_eb_oh["is_mult"], r0_eb_oh["val_mult"]
    r0_eb_oh["d_is"] = 0.0; r0_eb_oh["d_val"] = 0.0; r0_eb_oh["d_comb_pct"] = 0.0
    rows.append(r0_eb_oh)

    erbo_exps = _atomic_pwl_experiments(df_eb, base_eb, "ERBO")
    for cat, nm, desc, sc_new, scol in erbo_exps:
        rows.append(eval_variant(df_eb, out_eb_base, cal, sc_new, 88.0, gate_eb, 3, b_eb_is, b_eb_vl, "ERBO_T1O_BASE", cat, nm, desc, "is_5d_t1o_ret", scol))

    for cat, nm, desc, sc_new, scol in [x for x in erbo_exps if x[0] in ("SE2_CoreZT", "SE3_InstBcn", "SE4_CatInfo", "SE5_Reflex", "StateTrans", "Inter_ERBO")]:
        rows.append(eval_variant(df_eb, out_eb_oh7, cal, sc_new, 88.0, gate_eb, 3, oh_is, oh_vl, "ERBO_OpenH7", cat, f"{nm}_OH7", f"{desc} (OpenH7)", "is_5d_t1o_ret", scol))

    rot_med = float(np.nanmedian(gcol(df_eb, "mkt_rot_vel_std", 0.20)))
    for sl_nm, sl_mask, sl_desc in [
        ("slice_erbo_10cm_only", gcol(df_eb, "d2_is_20cm") < 0.5, "仅10cm主板缩量二波"),
        ("slice_erbo_20cm_only", gcol(df_eb, "d2_is_20cm") > 0.5, "仅20cm双创缩量二波"),
        ("slice_erbo_mkt_amt_hi", gcol(df_eb, "mkt_amt_ratio_20d", 1.0) >= 1.00, "放量市场环境(amt>=ma20)"),
        ("slice_erbo_mkt_amt_lo", gcol(df_eb, "mkt_amt_ratio_20d", 1.0) < 1.00, "缩量市场环境(amt<ma20)"),
        ("slice_erbo_rot_hi", gcol(df_eb, "mkt_rot_vel_std", 0.20) >= rot_med, "高轮动电风扇市(>=中位)"),
        ("slice_erbo_rot_lo", gcol(df_eb, "mkt_rot_vel_std", 0.20) < rot_med, "主线抱团市(<中位)"),
    ]:
        rows.append(eval_variant(df_eb, out_eb_base, cal, base_eb, 88.0, gate_eb & sl_mask, 3, b_eb_is, b_eb_vl, "ERBO_T1O_BASE", "RegimeSlice", sl_nm, sl_desc))

    del df_eb, out_eb_base, out_eb_oh7
    gc.collect()
    return rows


def _run_cm20_decomp(cal: pd.DataFrame) -> list[dict[str, Any]]:
    print("[Step 1] Loading CM20 IS+VAL pool & attaching Table 1 + Table 2...")
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    df_cm = pd.concat([pd.read_parquet(W3_CACHE / f"pool_20cm_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    df_cm = df_cm.loc[:, ~df_cm.columns.duplicated()].reset_index(drop=True)
    sc_cm = compute_20cm_thermo_scorecards(df_cm, 0.85, 0.85)
    for c in sc_cm.columns:
        df_cm[c] = sc_cm[c].values
    feats_cm = ctx.attach_to_pool(df_cm, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    df_cm = pd.concat([df_cm, feats_cm], axis=1)
    del feats_cm, ctx, sc_cm; gc.collect()

    rows: list[dict[str, Any]] = []
    gate_cm = gate_20cm(df_cm, 0.35, 150.0)
    out_cm_eod = ce.precompute_exit_outcomes(df_cm, "EOD", E3_EXITS["TP25_T15_60"])
    out_cm_t1o_h3 = compute_causal_open_h_outcomes(df_cm, 3, "OPEN")
    out_cm_t1o_h4 = compute_causal_open_h_outcomes(df_cm, 4, "OPEN")
    out_cm_t1o_h5 = compute_causal_open_h_outcomes(df_cm, 5, "OPEN")
    out_cm_t1o_h7 = compute_causal_open_h_outcomes(df_cm, 7, "OPEN")
    out_cm_eod_oh7 = compute_causal_open_h_outcomes(df_cm, 7, "EOD")

    base_cm_eod = gcol(df_cm, "sc_final_eod", 50.0)
    base_cm_t1o = gcol(df_cm, "sc_inst_t1o", 50.0)

    r0_c_eod = eval_variant(df_cm, out_cm_eod, cal, base_cm_eod, 82.0, gate_cm, 0, 1.0, 1.0, "CM20_Pure_EOD", "Baseline", "W2A_Pure_EOD", "Wave 2A EOD基线", "is_5d_eod_ret")
    bc_eod_is, bc_eod_vl = r0_c_eod["is_mult"], r0_c_eod["val_mult"]
    r0_c_eod["d_is"] = 0.0; r0_c_eod["d_val"] = 0.0; r0_c_eod["d_comb_pct"] = 0.0
    rows.append(r0_c_eod)

    r0_c_t1o = eval_variant(df_cm, out_cm_t1o_h4, cal, base_cm_t1o, 84.0, gate_cm, 0, 1.0, 1.0, "CM20_T1O_H4", "Baseline", "W2A_Inst_T1O_OpenH4", "严格T+1开盘买/T+5(4D)开盘卖基线", "is_5d_t1o_ret")
    bc_t1o_is, bc_t1o_vl = r0_c_t1o["is_mult"], r0_c_t1o["val_mult"]
    r0_c_t1o["d_is"] = 0.0; r0_c_t1o["d_val"] = 0.0; r0_c_t1o["d_comb_pct"] = 0.0
    rows.append(r0_c_t1o)

    r0_c_h3 = eval_variant(df_cm, out_cm_t1o_h3, cal, base_cm_t1o, 84.0, gate_cm, 0, 1.0, 1.0, "CM20_T1O_H3", "Baseline", "W2A_Inst_T1O_OpenH3", "严格T+1开盘买/T+4(3D)开盘卖基线", "is_5d_t1o_ret")
    bc_h3_is, bc_h3_vl = r0_c_h3["is_mult"], r0_c_h3["val_mult"]
    r0_c_h3["d_is"] = 0.0; r0_c_h3["d_val"] = 0.0; r0_c_h3["d_comb_pct"] = 0.0
    rows.append(r0_c_h3)

    for h_lbl, oh_out in [("H3", out_cm_t1o_h3), ("H5", out_cm_t1o_h5), ("H7", out_cm_t1o_h7)]:
        rows.append(eval_variant(df_cm, oh_out, cal, base_cm_t1o, 84.0, gate_cm, 0, bc_t1o_is, bc_t1o_vl, "CM20_T1O_HoldTest", "HoldWindow", f"Base_InstT1O_{h_lbl}", f"严格T+1开盘买/卖 {h_lbl}"))
    rows.append(eval_variant(df_cm, out_cm_eod_oh7, cal, base_cm_eod, 82.0, gate_cm, 0, bc_eod_is, bc_eod_vl, "CM20_EOD_OH7", "Baseline", "W2A_EOD_OpenH7", "EOD买/T+7开盘卖基线"))

    for cat, nm, desc, sc_new, scol in _atomic_pwl_experiments(df_cm, base_cm_eod, "20CM"):
        rows.append(eval_variant(df_cm, out_cm_eod, cal, sc_new, 82.0, gate_cm, 0, bc_eod_is, bc_eod_vl, "CM20_Pure_EOD", cat, nm, desc, "is_5d_eod_ret", scol))

    cm_exps_t1o = _atomic_pwl_experiments(df_cm, base_cm_t1o, "20CM")
    for cat, nm, desc, sc_new, scol in cm_exps_t1o:
        rows.append(eval_variant(df_cm, out_cm_t1o_h4, cal, sc_new, 84.0, gate_cm, 0, bc_t1o_is, bc_t1o_vl, "CM20_T1O_H4", cat, nm, desc, "is_5d_t1o_ret", scol))
        rows.append(eval_variant(df_cm, out_cm_t1o_h3, cal, sc_new, 84.0, gate_cm, 0, bc_h3_is, bc_h3_vl, "CM20_T1O_H3", cat, nm, desc, "is_5d_t1o_ret", scol))

    is_cy = df_cm["code"].astype(str).str.startswith(("300", "301")).to_numpy(bool)
    rot_med = float(np.nanmedian(gcol(df_cm, "mkt_rot_vel_std", 0.20)))
    for sl_nm, sl_mask, sl_desc in [
        ("slice_cm20_chinext", is_cy, "创业板(300/301)"),
        ("slice_cm20_star", ~is_cy, "科创板(688/689)"),
        ("slice_cm20_fmv_le50", gcol(df_cm, "d1_fmv_yi", 50.0) <= 50.0, "流通市值<=50亿小微弹性"),
        ("slice_cm20_fmv_gt50", gcol(df_cm, "d1_fmv_yi", 50.0) > 50.0, "流通市值>50亿中大弹性"),
        ("slice_cm20_mkt_amt_hi", gcol(df_cm, "mkt_amt_ratio_20d", 1.0) >= 1.00, "放量市场环境(amt>=ma20)"),
        ("slice_cm20_mkt_amt_lo", gcol(df_cm, "mkt_amt_ratio_20d", 1.0) < 1.00, "缩量市场环境(amt<ma20)"),
        ("slice_cm20_rot_hi", gcol(df_cm, "mkt_rot_vel_std", 0.20) >= rot_med, "高轮动电风扇市(>=中位)"),
        ("slice_cm20_rot_lo", gcol(df_cm, "mkt_rot_vel_std", 0.20) < rot_med, "主线抱团市(<中位)"),
    ]:
        rows.append(eval_variant(df_cm, out_cm_t1o_h3, cal, base_cm_t1o, 84.0, gate_cm & sl_mask, 0, bc_h3_is, bc_h3_vl, "CM20_T1O_H3", "RegimeSlice", sl_nm, sl_desc))

    del df_cm, out_cm_eod, out_cm_t1o_h3, out_cm_t1o_h4, out_cm_t1o_h5, out_cm_t1o_h7, out_cm_eod_oh7
    gc.collect()
    return rows


def main() -> None:
    t0 = time.time()
    cal = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    rows = _run_erbo_decomp(cal) + _run_cm20_decomp(cal)
    df_atlas = pd.DataFrame(rows)
    df_atlas.to_csv(W4B_DIR / "decomposition_atlas.csv", index=False)
    rss = w4f.rss_mb()
    print(f"\nSaved decomposition_atlas.csv ({len(df_atlas)} systematic experiments) | Time={time.time()-t0:.2f}s | Peak RSS={rss} MB")
    assert rss <= 1800.0, f"RSS exceeded 1800 MB: {rss}"


if __name__ == "__main__":
    main()
