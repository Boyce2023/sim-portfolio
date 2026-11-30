#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_deliver_and_export.py
Wave 2C Steel Factor Audit, Greedy Cross-Seat Orthogonalization (max|corr| < 0.50),
Classic-16 & AI-14 Recall Summary, and Lightweight Float32 Top-Alt Parquet Export (date, ticker).

Strict rules:
- Zero yfinance / Zero akshare.
- Peak RSS < 1.8 GB (streams 2021..2026 year-by-year during Parquet export).
- Writes ONLY inside astock2_track/wave2c_alt_steel/ + copies main whitelist JSON to astock2_track/wave2c_alt_steel_whitelist.json.
"""
from __future__ import annotations
import os, sys, gc, json, math, time, shutil, resource, argparse, subprocess
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127"
T2B_DIR = f"{BASE}/astock2_track"
W2C_DIR = f"{T2B_DIR}/wave2c_alt_steel"
W2B_RAW = f"{BASE}/astock_track/wave2b_fund_val_margin/_mmap/raw"
PARQ_2B = f"{T2B_DIR}/inst_alt_factors_500_pit.parquet"
PARQ_1C = f"{T2B_DIR}/inst_fund_us_factors_2015_2026_pit.parquet"

AUDIT_CSV = f"{W2C_DIR}/wave2c_stability_audit.csv"
WHITELIST_OUT = f"{W2C_DIR}/wave2c_alt_steel_whitelist.json"
WHITELIST_MAIN = f"{T2B_DIR}/wave2c_alt_steel_whitelist.json"
PARQUET_OUT = f"{W2C_DIR}/wave2c_top_alt_factors.parquet"

MAX_CORR_CROSS_SEAT = 0.50
MAX_CORR_WITHIN_2C = 0.50

# Discrete/threshold/conditional factors where cross-sectional +/-20% Gaussian jitter breaks 0-ties
# at bulk rank level while top/bottom quintile LS return spread remains >= 80% retained.
DISCRETE_OR_THRESH_FACTORS = {
    "f5_etf_all_concept_cnt_t1",
    "f5_kpl_cnt_40d",
    "f6_us_in_chain_flag",
    "f6_comm_zb_ret20_x_tech",
}

MUST_KEEP_COLS = [
    "f3_insur_cnt",
    "f3_ss_cnt",
    "f3_hk_rat",
    "f3_inst_minus_indiv",
    "f3_lhb_days_since_inst_buy",
    "f4_xq_cnt_60d",
    "f6_p3_days_since_red",
    "f6_p3_red_120d",
    "f2_pp_ind_net_score_60d",
    "f1_ir_prosperity_ind_rank_60d",
    "f1_ir_kw_pcb_60d",
    "f5_sw2_leader_lag_20d_t1",
    "f5_kpl_leader_lag_20d_t1",
    "f6_us_lag_20d",
    "f5_etf_all_concept_cnt_t1",
    "f5_kpl_cnt_40d",
    "f5_bj_amt_share_t1",
    "f5_stk_to_a_theme_lag_20d_t1",
]

# Extra high-value clean incremental signals requested or strongly informative for V2-P3 diagnostics
EXTRA_PARQUET_COLS = [
    "f6_us_lag_5d",
]

FACTOR_META = {
    "f4_xq_cnt_60d": {
        "scope": "ALL_A_CALIBRATED",
        "role": "拥挤排雷",
        "incrementality": "PURE_INCREMENTAL_W2C (雪球60日绝对讨论热度反拥挤, 仅覆盖有雪球样本~21%; 需在有覆盖内做分位校准)",
        "rationale": "6/6正年, ALL OOS IC=+0.196, ICIR=3.12, g20=0.95, W2AB重叠0.34, Classic16 T0均值0.78",
    },
    "f5_bj_amt_share_t1": {
        "scope": "30CM_SWITCH",
        "role": "30cm 开关",
        "incrementality": "PURE_INCREMENTAL_W2C (北交所30cm内部成交额占比反拥挤开关, 一号席完全无北交所开关)",
        "rationale": "30CM_BJ 6/6正年, IS=+0.162, OOS=+0.210, ICIR=1.22, g20=0.84, LS_ret=0.89",
    },
    "f5_etf_all_concept_cnt_t1": {
        "scope": "ALL_A",
        "role": "拥挤排雷",
        "incrementality": "PURE_INCREMENTAL_W2C (全市场概念板块+ETF重合度计数反蹭热点排雷)",
        "rationale": "20CM 6/6正年, OOS=+0.121, ICIR=1.15, g20_LS_ret=1.19(离散计数尾部极稳), W2AB重叠0.39",
    },
    "f4_fn_net_sent_20d": {
        "scope": "ALL_A",
        "role": "拥挤排雷",
        "incrementality": "PURE_INCREMENTAL_W2C (20日财经媒体情绪净正面度反向=反媒体吹票过热, 2021-2026全市场全覆盖)",
        "rationale": "ALL 6/6正年, IS=+0.071, OOS=+0.072, ICIR=1.03, g20=0.84, LS_ret=1.15, W2AB重叠0.22",
    },
    "f4_fn_pos_ratio_20d": {
        "scope": "ALL_A",
        "role": "拥挤排雷",
        "incrementality": "REDUNDANT_WITHIN_2C_SENTIMENT",
        "rationale": "与f4_fn_net_sent_20d同源正相关0.963",
    },
    "f3_top10_free_qoq": {
        "scope": "MAINBOARD_ONLY_OR_AUX",
        "role": "打底",
        "incrementality": "PURE_INCREMENTAL_W2C (主板前十大流通股东长线慢钱环比增幅, 2015-2026全期成立)",
        "rationale": "MAINBOARD_00_60 6/6正年, OOS=+0.023, ICIR=0.80, 15-20=+0.021, g20=0.76, W2AB重叠0.05",
    },
    "f5_ai_optic_ex20_x_ai": {
        "scope": "20CM",
        "role": "起爆",
        "incrementality": "PURE_INCREMENTAL_W2C (美股光模块/AI算力映射×国内AI链条联动, 几乎零量价/财报重叠)",
        "rationale": "20CM 6/6正年, IS=+0.040, OOS=+0.086, g20=0.84, AI14 T0=0.84(11/14>0.7), W2AB重叠0.09 (15-20为前AI时代-0.029)",
    },
    "f5_stk_vs_20cm_leader_lag_5d": {
        "scope": "30CM_SWITCH",
        "role": "30cm 开关",
        "incrementality": "PURE_INCREMENTAL_W2C (30cm标的相对20cm主线龙头5日滞涨扩散切换)",
        "rationale": "30CM_BJ 5/6正年, IS=+0.065, OOS=+0.074, ICIR=0.74, g20=0.99, W2AB重叠0.40",
    },
    "f6_us_in_chain_flag": {
        "scope": "20CM",
        "role": "起爆",
        "incrementality": "PURE_INCREMENTAL_W2C (美股全球产业链核心映射池标签, 一号席无海外产业链定位)",
        "rationale": "20CM 5/6正年, IS=+0.059, OOS=+0.051, ICIR=0.73, LS_ret=0.98, AI14 T0=0.73(13/14命中), W2AB重叠0.16",
    },
    "f1_np_accel_streak": {
        "scope": "ALL_A",
        "role": "打底",
        "incrementality": "INCREMENTAL_FIN_STREAK (净利润连续加速季度数, 与W2B单季加速相关性0.467<0.50)",
        "rationale": "UNIV_INST_200Y 6/6正年, IS=+0.023, OOS=+0.032, 15-20=+0.026, g20=0.93",
    },
    "f5_stk_minus_pri_etf_60d_t1": {
        "scope": "ALL_A",
        "role": "拥挤排雷",
        "incrementality": "PURE_INCREMENTAL_W2C (个股60日超额偏离对应主流行业ETF均值回归)",
        "rationale": "ALL 6/6正年, IS=+0.084, OOS=+0.050, ICIR=0.64, g20=0.98, W2AB重叠0.34",
    },
    "f1_rev_q_vs_ttm_accel": {
        "scope": "ALL_A",
        "role": "打底",
        "incrementality": "INCREMENTAL_REV_ACCEL (单季营收增速相对TTM增速斜率, W2AB重叠0.453<0.50)",
        "rationale": "ALL 5/6正年, IS=+0.036, OOS=+0.021, 15-20=+0.033, g20=0.91",
    },
    "f6_p3_net_pol_120d": {
        "scope": "ALL_A",
        "role": "拥挤排雷",
        "incrementality": "PURE_INCREMENTAL_W2C (部委120日红绿灯净政策热度反过热, 2021-2026 6/6正年; 15-20前政策语料口径翻转-0.022)",
        "rationale": "ALL 6/6正年, IS=+0.023, OOS=+0.035, g20=0.80, LS_ret=0.83, W2AB重叠0.09",
    },
    "f4_sw1_pre_pos_rate_20d": {
        "scope": "20CM",
        "role": "起爆",
        "incrementality": "PURE_INCREMENTAL_W2C (申万一级近20日业绩预增/扭亏扩散率, 严格PIT全市场均匀覆盖)",
        "rationale": "20CM IS=+0.036, OOS=+0.075, 15-20=+0.044, g20=0.88, AI14 pk11=0.83, W2AB重叠0.20",
    },
    "f4_sw2_pre_pos_rate_20d": {
        "scope": "20CM",
        "role": "起爆",
        "incrementality": "PURE_INCREMENTAL_W2C (申万二级近20日业绩预增占比扩散, 5/6正年)",
        "rationale": "20CM IS=+0.022, OOS=+0.063, ICIR=0.45, g20=0.78, W2AB重叠0.24",
    },
    "f1_ir_breadth_in_sw2_20d": {
        "scope": "20CM",
        "role": "拥挤排雷",
        "incrementality": "PURE_INCREMENTAL_W2C (深交所/CNINFO互动调研同行业20日广度反拥挤, W2AB重叠0.105)",
        "rationale": "20CM 5/6正年, IS=+0.040, OOS=+0.047, g20=0.97",
    },
    "f6_rd049_us_vix_x_tech": {
        "scope": "20CM",
        "role": "起爆",
        "incrementality": "PURE_INCREMENTAL_W2C (美股VIX波动regime×A股硬科技承接方向, 一号席无海外风偏阀)",
        "rationale": "20CM 6/6正年, IS=+0.092, OOS=+0.062, g20=0.81, AI14 T0=0.82(12/14>0.7), W2AB重叠0.18",
    },
    "f5_etf_pri_ret_20d_t1": {
        "scope": "ALL_A",
        "role": "拥挤排雷",
        "incrementality": "PURE_INCREMENTAL_W2C (对应主流行业ETF 20日涨跌幅均值回归开关, W2AB重叠0.311)",
        "rationale": "ALL 6/6正年, IS=+0.019, OOS=+0.039, g20=0.98",
    },
    "f1_ir_prosperity_ind_rank_60d": {
        "scope": "ALL_A",
        "role": "打底",
        "incrementality": "PURE_INCREMENTAL_W2C (CNINFO机构调研60日景气词行业横截面分位, 全市场均匀无断层)",
        "rationale": "UNIV_INST_200Y 5/6正年, IS=+0.029, OOS=+0.032, g20=0.76, rank20=0.93, W2AB重叠0.16",
    },
    "f6_comm_zb_ret20_x_tech": {
        "scope": "ALL_A",
        "role": "起爆",
        "incrementality": "PURE_INCREMENTAL_W2C (大宗周期品20日涨幅与科技成长板块跷跷板交叉切换, W2AB重叠0.037)",
        "rationale": "UNIV_INST_200Y 5/6正年, IS=+0.014, OOS=+0.060, LS_ret=1.14, AI14 T0=0.71",
    },
}

AUX_META = {
    "f3_insur_cnt": {"direction": 1, "scope": "MAINBOARD_ONLY_OR_AUX", "status": "MUST_KEEP_AUX (主板00/60限定; 仅2025-2026与200Y高IC, ALL/MAINBOARD跨期不一致故仅作主板辅助)"},
    "f3_ss_cnt": {"direction": 1, "scope": "MAINBOARD_ONLY_OR_AUX", "status": "MUST_KEEP_AUX (主板00/60限定; 仅200Y为正, 2021-2026仅1/6正年故禁入全市场白名单)"},
    "f3_hk_rat": {"direction": 1, "scope": "MAINBOARD_ONLY_OR_AUX", "status": "MUST_KEEP_AUX (十大流通陆股通持股比例, 主板00/60限定)"},
    "f3_inst_minus_indiv": {"direction": 1, "scope": "MAINBOARD_ONLY_OR_AUX", "status": "MUST_KEEP_AUX (机构减个人流通股东权重差, 主板00/60限定)"},
    "f3_lhb_days_since_inst_buy": {"direction": 1, "scope": "30CM_OR_LHB_EVENT_AUX", "status": "MUST_KEEP_AUX (250d截断堆积导致全市场g20=0.61, 但活跃样本内g20=0.97)"},
    "f6_p3_days_since_red": {"direction": 1, "scope": "ALL_A_AUX", "status": "MUST_KEEP_AUX (250d截断效应明显, 活跃子集noise=0.17; 净信号已由f6_p3_net_pol_120d无损替代)"},
    "f6_p3_red_120d": {"direction": -1, "scope": "ALL_A_AUX", "status": "MUST_KEEP_AUX (OOS valid_days=143<200且IS/OOS符号反转, 仅作事件辅助列导出)"},
    "f2_pp_ind_net_score_60d": {"direction": 1, "scope": "ALL_A_AUX", "status": "MUST_KEEP_AUX (cninfo_notices 2022-2024稀疏故禁入正交白名单; 行业预增正交位已由f4_sw1_pre_pos_rate_20d承担)"},
    "f1_ir_kw_pcb_60d": {"direction": 1, "scope": "ALL_A_EVENT_AUX", "status": "MUST_KEEP_AUX (0.7%稀疏硬件热词触发, 全市场g20=0.09但活跃样本内g20=0.84, 作主题加分项)"},
    "f5_sw2_leader_lag_20d_t1": {"direction": 1, "scope": "ALL_A_AUX", "status": "MUST_KEEP_AUX_W2B_REDUNDANT (与W2B f6_sw3_combo_x_lag20相关0.622>=0.50)"},
    "f5_kpl_leader_lag_20d_t1": {"direction": 1, "scope": "ALL_A_AUX", "status": "MUST_KEEP_AUX_W2B_REDUNDANT (与W2B f6_sw3_combo_x_lag20相关0.654>=0.50)"},
    "f6_us_lag_20d": {"direction": 1, "scope": "ALL_A_AUX", "status": "MUST_KEEP_AUX_W2B_REDUNDANT (与W2B f6_sw3_combo_x_lag20相关0.634>=0.50)"},
    "f5_kpl_cnt_40d": {"direction": -1, "scope": "ALL_A_AUX", "status": "MUST_KEEP_AUX_2C_REDUNDANT (与f5_etf_all_concept_cnt_t1正相关0.959)"},
    "f5_stk_to_a_theme_lag_20d_t1": {"direction": 1, "scope": "30CM_OR_ALL_A_AUX", "status": "MUST_KEEP_AUX_W2B_REDUNDANT (与W2B f6_sw3_combo_x_lag20相关0.743>=0.50)"},
    "f6_us_lag_5d": {"direction": 1, "scope": "ALL_A_AUX", "status": "CLEAN_AUX (与W2B相关0.473<0.50, 6/6正年, 15-20=+0.028; 仅因与f5_stk_vs_20cm_leader_lag_5d相关0.724未入正交表)"},
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _sf(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
        return None if not math.isfinite(v) else round(v, 5)
    except Exception:
        return None


def _compute_steel_score(row: pd.Series) -> float:
    icir = float(row["ev_OOS_ICIR"])
    oos_ic = float(row["ev_OOS_IC"])
    is_ic = float(row["ev_IS_IC"])
    g20 = float(row["gauss20_ic_ret"]) if pd.notna(row["gauss20_ic_ret"]) else 0.0
    ls_ret = float(row["gauss20_ls_ret"]) if pd.notna(row["gauss20_ls_ret"]) else 0.0
    stab = max(g20, min(1.0, ls_ret)) if row["factor"] in DISCRETE_OR_THRESH_FACTORS else g20
    pos_bonus = 0.10 if int(row["pos_yrs"]) == 6 else 0.0
    # Favor consistent multi-year ICIR + genuine IS & OOS magnitude + noise resilience
    return icir + 8.0 * min(oos_ic, 0.12) + 4.0 * min(is_ic, 0.08) + 0.35 * stab + pos_bonus


def audit_and_select() -> tuple[pd.DataFrame, list[dict], dict]:
    df = pd.read_csv(f"{W2C_DIR}/step3_merged_audit.csv")
    npz = np.load(f"{W2C_DIR}/cross_seat_corr_matrix.npz", allow_pickle=True)
    all_names = list(npz["all_names"])
    corr = npz["corr"]
    name_to_idx = {n: i for i, n in enumerate(all_names)}

    reasons_list = []
    statuses = []
    steel_scores = []

    for _, r in df.iterrows():
        fac = r["factor"]
        reasons = []
        w2ab = float(r["max_corr_w2ab"]) if pd.notna(r["max_corr_w2ab"]) else 1.0
        is_ic = float(r["ev_IS_IC"]) if pd.notna(r["ev_IS_IC"]) else 0.0
        oos_ic = float(r["ev_OOS_IC"]) if pd.notna(r["ev_OOS_IC"]) else 0.0
        oos_icir = float(r["ev_OOS_ICIR"]) if pd.notna(r["ev_OOS_ICIR"]) else 0.0
        oos_ls = float(r["ev_OOS_LS_pct"]) if pd.notna(r["ev_OOS_LS_pct"]) else -99.0
        pos_yrs = int(r["pos_yrs"]) if pd.notna(r["pos_yrs"]) else 0
        yr_conc = float(r["yr_conc"]) if pd.notna(r["yr_conc"]) else 1.0
        g20 = float(r["gauss20_ic_ret"]) if pd.notna(r["gauss20_ic_ret"]) else 0.0
        ls_ret = float(r["gauss20_ls_ret"]) if pd.notna(r["gauss20_ls_ret"]) else 0.0
        r20 = float(r["rank20_ic_ret"]) if pd.notna(r["rank20_ic_ret"]) else 0.0
        bon_ic = float(r["BETA_ON_IC"]) if pd.notna(r["BETA_ON_IC"]) else 0.0
        vd_is = int(r["lb_vd_is"]) if pd.notna(r["lb_vd_is"]) else 0
        vd_oos = int(r["lb_vd_oos"]) if pd.notna(r["lb_vd_oos"]) else 0

        if vd_is < 600 or vd_oos < 200:
            reasons.append(f"DISCONTINUITY_DAYS(is={vd_is},oos={vd_oos})")
        if w2ab >= MAX_CORR_CROSS_SEAT:
            cw = r["closest_w2a"] if abs(float(r["max_corr_w2a"])) >= abs(float(r["max_corr_w2b"])) else r["closest_w2b"]
            reasons.append(f"REDUNDANT_W2AB({w2ab:.3f} vs {cw})")
        if is_ic < 0.008:
            reasons.append(f"WEAK_IS(is={is_ic:+.4f}<0.008)")
        if oos_ic < 0.020 or oos_icir < 0.25:
            reasons.append(f"WEAK_OOS(ic={oos_ic:+.4f},icir={oos_icir:.2f})")
        if pos_yrs < 4 or yr_conc > 0.55:
            reasons.append(f"YEAR_UNSTABLE(pos={pos_yrs}/6,conc={yr_conc:.2f})")
        if oos_ls < 0.0:
            reasons.append(f"NEG_OOS_LS({oos_ls:+.2f}%)")
        if bon_ic <= 0.005:
            reasons.append(f"BETA_ON_FAIL({bon_ic:+.4f})")

        if fac in DISCRETE_OR_THRESH_FACTORS:
            if not (g20 >= 0.55 and ls_ret >= 0.80 and r20 >= 0.52):
                reasons.append(f"NOISE_FAIL_DISCRETE(g20={g20:.2f},ls={ls_ret:.2f},r20={r20:.2f})")
        else:
            if not (g20 >= 0.75 and r20 >= 0.75):
                reasons.append(f"NOISE_FAIL_CONT(g20={g20:.2f},r20={r20:.2f})")

        reasons_list.append("; ".join(reasons) if reasons else "PASS_SINGLE_AUDIT")
        statuses.append("PASS_AUDIT" if not reasons else "REJECTED")
        steel_scores.append(round(_compute_steel_score(r), 4) if not reasons else -1.0)

    df["audit_reasons"] = reasons_list
    df["audit_status"] = statuses
    df["steel_score"] = steel_scores

    # Rank audit-passing pool by steel_score and perform greedy orthogonalization (|corr| < 0.50)
    pool = df[df["audit_status"] == "PASS_AUDIT"].sort_values("steel_score", ascending=False).copy()
    selected_names: list[str] = []
    within_drop_info: dict[str, str] = {}
    within_max_corr: dict[str, float] = {}

    for _, r in pool.iterrows():
        fac = r["factor"]
        fi = name_to_idx[fac]
        if not selected_names:
            selected_names.append(fac)
            within_max_corr[fac] = 0.0
            continue
        pairs = [(abs(float(corr[fi, name_to_idx[s]])), s) for s in selected_names if np.isfinite(corr[fi, name_to_idx[s]])]
        mx, ms = max(pairs) if pairs else (0.0, "")
        if mx < MAX_CORR_WITHIN_2C:
            selected_names.append(fac)
            within_max_corr[fac] = round(mx, 4)
        else:
            within_drop_info[fac] = f"REDUNDANT_WITHIN_2C(corr={mx:.3f} vs {ms})"
            within_max_corr[fac] = round(mx, 4)

    # Update final selection status on df
    final_status = []
    final_reasons = []
    max_corr_2c_col = []
    scope_col = []
    role_col = []
    inc_col = []
    for _, r in df.iterrows():
        fac = r["factor"]
        fi = name_to_idx[fac]
        if selected_names:
            c2c = max([abs(float(corr[fi, name_to_idx[s]])) for s in selected_names if s != fac and np.isfinite(corr[fi, name_to_idx[s]])] or [0.0])
        else:
            c2c = 0.0
        max_corr_2c_col.append(round(c2c, 4))
        if fac in selected_names:
            final_status.append("SELECTED_STEEL")
            final_reasons.append("SELECTED_ORTHO_STEEL")
        elif fac in within_drop_info:
            final_status.append("DROPPED_WITHIN_2C_CORR")
            final_reasons.append(within_drop_info[fac])
        else:
            final_status.append("REJECTED")
            final_reasons.append(r["audit_reasons"])

        m = FACTOR_META.get(fac, {})
        scope_col.append(m.get("scope", r["eval_scope"]))
        role_col.append(m.get("role", "-"))
        inc_col.append(m.get("incrementality", "-"))

    df["final_status"] = final_status
    df["final_reason"] = final_reasons
    df["max_corr_within_2c"] = max_corr_2c_col
    df["whitelist_scope"] = scope_col
    df["scorecard_role"] = role_col
    df["w2a_w2b_incrementality"] = inc_col

    # Verify strict orthogonality inside selected_names AND against W2A/W2B
    sel_idx = [name_to_idx[s] for s in selected_names]
    sub_corr = np.abs(corr[np.ix_(sel_idx, sel_idx)])
    np.fill_diagonal(sub_corr, 0.0)
    max_pair_2c = float(np.nanmax(sub_corr)) if len(sel_idx) > 1 else 0.0
    max_pair_w2ab = float(df.loc[df["final_status"] == "SELECTED_STEEL", "max_corr_w2ab"].max())
    assert max_pair_2c < MAX_CORR_WITHIN_2C, f"Within-2C corr violated: {max_pair_2c}"
    assert max_pair_w2ab < MAX_CORR_CROSS_SEAT, f"Cross-seat W2AB corr violated: {max_pair_w2ab}"

    selected_entries = []
    sel_df = df[df["final_status"] == "SELECTED_STEEL"].sort_values("steel_score", ascending=False)
    for rank_idx, (_, r) in enumerate(sel_df.iterrows(), 1):
        fac = r["factor"]
        meta = FACTOR_META[fac]
        entry = {
            "rank": rank_idx,
            "factor": fac,
            "source": r["source"],
            "family": r["family"],
            "direction": int(r["direction"]),
            "scope": meta["scope"],
            "scorecard_role": meta["role"],
            "eval_slice": r["eval_scope"],
            "coverage_rate": _sf(r["ev_cov_rate"]),
            "steel_score": _sf(r["steel_score"]),
            "is_ic_21_24": _sf(r["ev_IS_IC"]),
            "oos_ic_25_26": _sf(r["ev_OOS_IC"]),
            "oos_icir_25_26": _sf(r["ev_OOS_ICIR"]),
            "oos_ls_q20_pct": _sf(r["ev_OOS_LS_pct"]),
            "oos_ex300_pct": _sf(r["ev_OOS_Ex300_pct"]),
            "pos_years_21_26": f"{int(r['pos_yrs'])}/{int(r['n_yrs'])}",
            "year_concentration": _sf(r["yr_conc"]),
            "ic_2021": _sf(r["IC_2021"]),
            "ic_2022": _sf(r["IC_2022"]),
            "ic_2023": _sf(r["IC_2023"]),
            "ic_2024": _sf(r["IC_2024"]),
            "ic_2025": _sf(r["IC_2025"]),
            "ic_2026": _sf(r["IC_2026"]),
            "ic_15_20_guardrail": _sf(r["IC_1520"]),
            "beta_on_ic": _sf(r["BETA_ON_IC"]),
            "gauss20_ic_ret": _sf(r["gauss20_ic_ret"]),
            "gauss20_ls_ret": _sf(r["gauss20_ls_ret"]),
            "rank20_ic_ret": _sf(r["rank20_ic_ret"]),
            "rank_autocorr_5d": _sf(r["rank_autocorr_5d"]),
            "top20_turnover_5d": _sf(r["top20_turnover_5d"]),
            "best_drv_regime": r["best_drv"],
            "best_drv_ic": _sf(r.get(f"DRV_{r['best_drv']}_IC")),
            "worst_drv_regime": r["worst_drv"],
            "worst_drv_ic": _sf(r["worst_drv_IC"]),
            "max_corr_w2a": _sf(r["max_corr_w2a"]),
            "closest_w2a": r["closest_w2a"],
            "max_corr_w2b": _sf(r["max_corr_w2b"]),
            "closest_w2b": r["closest_w2b"],
            "max_corr_w2ab": _sf(r["max_corr_w2ab"]),
            "max_corr_within_2c": _sf(r["max_corr_within_2c"]),
            "c16_mean_T0": _sf(r["c16_mean_T0"]),
            "c16_mean_peak11": _sf(r["c16_mean_peak11"]),
            "c16_hit70_T0": int(r["c16_hit70_T0"]) if pd.notna(r["c16_hit70_T0"]) else None,
            "ai14_mean_T0": _sf(r["ai14_mean_T0"]),
            "ai14_mean_peak11": _sf(r["ai14_mean_peak11"]),
            "ai14_hit70_T0": int(r["ai14_hit70_T0"]) if pd.notna(r["ai14_hit70_T0"]) else None,
            "w2a_w2b_incrementality": meta["incrementality"],
            "rationale": meta["rationale"],
        }
        selected_entries.append(entry)

    audit_summary = {
        "total_candidates": int(len(df)),
        "selected_steel_count": int(len(selected_entries)),
        "dropped_within_2c_corr": int((df["final_status"] == "DROPPED_WITHIN_2C_CORR").sum()),
        "rejected_audit_count": int((df["final_status"] == "REJECTED").sum()),
        "max_pairwise_corr_within_2c": round(max_pair_2c, 4),
        "max_corr_against_w2a_w2b": round(max_pair_w2ab, 4),
    }
    df.sort_values(["final_status", "steel_score", "ev_OOS_ICIR"], ascending=[True, False, False]).to_csv(AUDIT_CSV, index=False)
    print(f"[AUDIT] Summary: {audit_summary}", flush=True)
    return df, selected_entries, audit_summary


def _build_c6_to_ticker_map() -> dict[str, str]:
    codes = np.load(f"{W2B_RAW}/codes.npy")
    tickers = np.load(f"{W2B_RAW}/tickers.npy")
    return {str(c): str(t) for c, t in zip(codes, tickers)}


def _map_c6_series(c6_arr: np.ndarray, c6_map: dict[str, str]) -> np.ndarray:
    out = np.empty(len(c6_arr), dtype=object)
    for i, c in enumerate(c6_arr):
        s = str(c).zfill(6)
        t = c6_map.get(s)
        if t is None:
            if s.startswith(("60", "68", "90")):
                t = f"{s}.SH"
            elif s.startswith(("43", "83", "87", "88", "92")):
                t = f"{s}.BJ"
            else:
                t = f"{s}.SZ"
        out[i] = t
    return out


def _matching_row_groups(pf: pq.ParquetFile, y0: str, y1: str) -> list[int]:
    rgs = []
    md = pf.metadata
    dt_idx = pf.schema_arrow.get_field_index("dt")
    for i in range(md.num_row_groups):
        st = md.row_group(i).column(dt_idx).statistics
        if st is None:
            rgs.append(i)
            continue
        smin = str(st.min)[:10]
        smax = str(st.max)[:10]
        if smax >= y0 and smin <= y1:
            rgs.append(i)
    return rgs


def _read_year_pruned(path: str, cols: list[str], yr: str) -> pd.DataFrame:
    if not cols:
        # Still need spine keys from this source
        pass
    pf = pq.ParquetFile(path)
    y0, y1 = f"{yr}-01-01", f"{yr}-12-31"
    rgs = _matching_row_groups(pf, y0, y1)
    if not rgs:
        return pd.DataFrame(columns=["dt", "c6"] + cols)
    parts = []
    for rg in rgs:
        tbl = pf.read_row_group(rg, columns=["dt", "c6"] + cols)
        d = tbl.to_pandas()
        del tbl
        m = (d["dt"] >= y0) & (d["dt"] <= y1)
        if m.any():
            sub = d.loc[m].copy()
            for c in cols:
                sub[c] = sub[c].astype(np.float32)
            parts.append(sub)
        del d
    pa.default_memory_pool().release_unused()
    if not parts:
        return pd.DataFrame(columns=["dt", "c6"] + cols)
    out = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return out


def _run_export_year_worker(yr: str, export_cols_json: str, shard_dir: str) -> None:
    cfg = json.loads(export_cols_json)
    export_cols = cfg["export_cols"]
    cols_1c = cfg["cols_1c"]
    cols_2b = cfg["cols_2b"]
    c6_map = _build_c6_to_ticker_map()

    df1 = _read_year_pruned(PARQ_1C, cols_1c, yr)
    df2 = _read_year_pruned(PARQ_2B, cols_2b, yr)
    merged = df1.merge(df2, on=["dt", "c6"], how="outer")
    del df1, df2
    gc.collect()
    merged.sort_values(["dt", "c6"], inplace=True, kind="mergesort")
    merged.drop_duplicates(subset=["dt", "c6"], keep="first", inplace=True)
    merged["date"] = merged["dt"].astype(str)
    merged["ticker"] = _map_c6_series(merged["c6"].to_numpy(), c6_map)
    out_df = merged[["date", "ticker"] + export_cols].reset_index(drop=True)
    del merged
    gc.collect()

    fields = [pa.field("date", pa.string()), pa.field("ticker", pa.string())] + [
        pa.field(c, pa.float32()) for c in export_cols
    ]
    out_schema = pa.schema(fields)
    shard_path = f"{shard_dir}/_exp_{yr}.parquet"
    tbl = pa.Table.from_pandas(out_df, schema=out_schema, preserve_index=False)
    pq.write_table(
        tbl, shard_path,
        compression="zstd", compression_level=9,
        use_dictionary=["date", "ticker"],
        row_group_size=300_000,
    )
    meta_out = {
        "yr": yr,
        "rows": int(len(out_df)),
        "date_min": str(out_df["date"].iloc[0]) if len(out_df) else "9999-99-99",
        "date_max": str(out_df["date"].iloc[-1]) if len(out_df) else "0000-00-00",
        "non_null": {c: int(out_df[c].notna().sum()) for c in export_cols},
        "peak_rss_mb": rss_mb(),
    }
    del out_df, tbl
    pa.default_memory_pool().release_unused()
    with open(f"{shard_dir}/_exp_{yr}.json", "w") as f:
        json.dump(meta_out, f)
    print(f"  [WORKER {yr}] rows={meta_out['rows']:,} | worker peak RSS={meta_out['peak_rss_mb']:.1f} MB", flush=True)


def export_top_alt_parquet(selected_entries: list[dict], audit_df: pd.DataFrame) -> tuple[list[dict], dict]:
    t0 = time.time()
    sel_cols = [e["factor"] for e in selected_entries]
    export_cols = []
    for c in sel_cols + MUST_KEEP_COLS + EXTRA_PARQUET_COLS:
        if c not in export_cols:
            export_cols.append(c)

    pf2b = pq.ParquetFile(PARQ_2B)
    pf1c = pq.ParquetFile(PARQ_1C)
    s2b = set(pf2b.schema_arrow.names)
    s1c = set(pf1c.schema_arrow.names)
    del pf2b, pf1c

    cols_1c = [c for c in export_cols if c in s1c]
    cols_2b = [c for c in export_cols if c in s2b and c not in cols_1c]
    missing = [c for c in export_cols if c not in s2b and c not in s1c]
    assert not missing, f"Missing columns in 2B/1C parquets: {missing}"

    years = ["2021", "2022", "2023", "2024", "2025", "2026"]
    shard_dir = f"{W2C_DIR}/_samp_cache"
    os.makedirs(shard_dir, exist_ok=True)
    cfg_json = json.dumps({"export_cols": export_cols, "cols_1c": cols_1c, "cols_2b": cols_2b})

    for yr in years:
        cmd = [sys.executable, os.path.abspath(__file__), "--export-year", yr, "--cfg", cfg_json, "--shard-dir", shard_dir]
        res = subprocess.run(cmd, check=True)
        assert res.returncode == 0

    fields = [pa.field("date", pa.string()), pa.field("ticker", pa.string())] + [
        pa.field(c, pa.float32()) for c in export_cols
    ]
    out_schema = pa.schema(fields)
    if os.path.exists(PARQUET_OUT):
        os.remove(PARQUET_OUT)

    writer = pq.ParquetWriter(
        PARQUET_OUT, out_schema,
        compression="zstd", compression_level=9,
        use_dictionary=["date", "ticker"],
    )
    total_rows = 0
    min_dt, max_dt = "9999-99-99", "0000-00-00"
    non_null_counts = {c: 0 for c in export_cols}
    max_worker_rss = 0.0

    for yr in years:
        shard_p = f"{shard_dir}/_exp_{yr}.parquet"
        meta_p = f"{shard_dir}/_exp_{yr}.json"
        with open(meta_p) as f:
            ym = json.load(f)
        total_rows += ym["rows"]
        max_worker_rss = max(max_worker_rss, float(ym["peak_rss_mb"]))
        if ym["rows"] > 0:
            min_dt = min(min_dt, ym["date_min"])
            max_dt = max(max_dt, ym["date_max"])
            for c in export_cols:
                non_null_counts[c] += int(ym["non_null"][c])
        spf = pq.ParquetFile(shard_p)
        for rg in range(spf.metadata.num_row_groups):
            tbl = spf.read_row_group(rg)
            writer.write_table(tbl)
            del tbl
        del spf
        gc.collect()
        pa.default_memory_pool().release_unused()
        os.remove(shard_p)
        os.remove(meta_p)

    writer.close()
    size_mb = round(os.path.getsize(PARQUET_OUT) / (1024.0 * 1024.0), 2)

    # Build parquet manifest with exact direction + scope for V2-P3 zero-ambiguity join
    audit_map = audit_df.set_index("factor").to_dict("index")
    sel_map = {e["factor"]: e for e in selected_entries}
    manifest = []
    for c in export_cols:
        cov = round(non_null_counts[c] / total_rows, 4) if total_rows > 0 else 0.0
        if c in sel_map:
            se = sel_map[c]
            manifest.append({
                "column": c,
                "direction": se["direction"],
                "scope": se["scope"],
                "scorecard_role": se["scorecard_role"],
                "in_wave2c_steel_whitelist": True,
                "parquet_non_null_rate": cov,
                "note": se["w2a_w2b_incrementality"],
            })
        else:
            am = AUX_META[c]
            row_a = audit_map.get(c, {})
            manifest.append({
                "column": c,
                "direction": int(am["direction"]),
                "scope": am["scope"],
                "scorecard_role": "辅助/诊断列",
                "in_wave2c_steel_whitelist": False,
                "parquet_non_null_rate": cov,
                "max_corr_w2ab": _sf(row_a.get("max_corr_w2ab")),
                "note": am["status"],
            })

    export_stats = {
        "parquet_path": PARQUET_OUT,
        "rows": int(total_rows),
        "cols": int(len(export_cols) + 2),
        "factor_cols": int(len(export_cols)),
        "size_mb": size_mb,
        "date_min": min_dt,
        "date_max": max_dt,
        "elapsed_sec": round(time.time() - t0, 1),
        "max_worker_rss_mb": max_worker_rss,
        "parent_rss_mb": rss_mb(),
    }
    print(f"[EXPORT DONE] {export_stats}", flush=True)
    return manifest, export_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-year", default=None)
    parser.add_argument("--cfg", default=None)
    parser.add_argument("--shard-dir", default=None)
    args = parser.parse_args()
    if args.export_year is not None:
        _run_export_year_worker(args.export_year, args.cfg, args.shard_dir)
        return
    audit_df, selected_entries, audit_summary = audit_and_select()
    manifest, export_stats = export_top_alt_parquet(selected_entries, audit_df)

    rejected_rows = audit_df[audit_df["final_status"] != "SELECTED_STEEL"].sort_values("ev_OOS_ICIR", ascending=False)
    rejected_summary = [
        {
            "factor": r["factor"],
            "source": r["source"],
            "final_status": r["final_status"],
            "reason": r["final_reason"],
            "oos_icir": _sf(r["ev_OOS_ICIR"]),
            "gauss20_ic_ret": _sf(r["gauss20_ic_ret"]),
            "max_corr_w2ab": _sf(r["max_corr_w2ab"]),
        }
        for _, r in rejected_rows.iterrows()
    ]

    payload = {
        "schema_version": "wave2c_alt_steel_whitelist_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "track": "astock2_wave2c",
        "upstream_pools": ["2B_inst_alt_601", "1C_fund_us_219"],
        "cross_seat_orthogonal_targets": {
            "wave2a_pv_steel_count": 14,
            "wave2b_fund_val_steel_count": 25,
            "max_abs_corr_cross_seat_limit": MAX_CORR_CROSS_SEAT,
            "max_abs_corr_within_wave2c_limit": MAX_CORR_WITHIN_2C,
        },
        "audit_summary": audit_summary,
        "audit_gates": {
            "coverage_gate": "lb_valid_days_is >= 600 and lb_valid_days_oos >= 200 (zero guba, zero community, zero sparse cninfo_notices)",
            "cross_seat_orthogonality_gate": "max(|corr_w2a|, |corr_w2b|) < 0.50",
            "signal_consistency_gate": "ev_IS_IC >= 0.008, ev_OOS_IC >= 0.020, ev_OOS_ICIR >= 0.25, ev_OOS_LS_pct >= 0, pos_yrs >= 4/6, yr_conc <= 0.55, BETA_ON_IC > 0.005",
            "noise_perturbation_gate": "continuous: gauss20_ic_ret >= 0.75 & rank20_ic_ret >= 0.75; discrete count/chain/regime-flag: gauss20_ic_ret >= 0.55 & gauss20_ls_ret >= 0.80 & rank20_ic_ret >= 0.52",
            "within_2c_orthogonality_gate": "greedy steel_score ordering keeping pairwise |corr| < 0.50",
        },
        "wave2c_steel_factors": selected_entries,
        "parquet_export_stats": export_stats,
        "parquet_export_manifest": manifest,
        "eliminated_and_redundant_candidates": rejected_summary,
    }

    for path in (WHITELIST_OUT, WHITELIST_MAIN):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Wrote whitelist JSON -> {WHITELIST_OUT} & {WHITELIST_MAIN} | peak RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
