#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_step2_factors_and_discovery.py — Build 240+ Strictly PIT Factors across 9 Dimensions
and Run Pure IS_AUC (first 28 clean days: 2026-09-08..2026-10-26) Factor Discovery.
Zero yfinance (D12). Zero OOS leakage in factor discovery!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _step1_build_auc_panel import CACHE_DIR, WORK_DIR, build_panel


def compute_243_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """
    Compute 243 strictly PIT unique factors.
    Returns (df_with_factors, factor_meta) where factor_meta[fname] = (dimension, pit_tag).
    """
    fmeta: dict[str, tuple[str, str]] = {}
    cols: dict[str, np.ndarray] = {}

    def add(name: str, arr: Any, dim: str, pit: str) -> None:
        a = np.asarray(arr, dtype=np.float32)
        a = np.where(np.isfinite(a), a, np.nan).astype(np.float32)
        cols[name] = a
        fmeta[name] = (dim, pit)

    pc = np.maximum(1e-6, df["prev_c_eff"].to_numpy(dtype=np.float64))
    lim = df["lim"].to_numpy(dtype=np.float64)
    zt_px = df["zt_px"].to_numpy(dtype=np.float64)
    dt_px = df["dt_px"].to_numpy(dtype=np.float64)
    open_px = df["snap_open_px"].fillna(df["open_px_daily"]).to_numpy(dtype=np.float64)
    auc_vol = df["auc_vol"].to_numpy(dtype=np.float64)
    auc_amt = df["auc_amt_rmb"].to_numpy(dtype=np.float64)
    prev_amt = np.maximum(1.0, df["prev_amt_rmb"].to_numpy(dtype=np.float64))
    ma5_amt = np.maximum(1.0, df["ma5_amt_rmb"].to_numpy(dtype=np.float64))
    ma20_amt = np.maximum(1.0, df["ma20_amt_rmb"].to_numpy(dtype=np.float64))
    fmv_rmb = np.maximum(1e6, df["float_mv_yi"].fillna(50.0).to_numpy(dtype=np.float64) * 1e8)

    p1_1 = df["p1_px_first"].to_numpy(dtype=np.float64)
    p1_mx = df["p1_px_max"].to_numpy(dtype=np.float64)
    p1_mn = df["p1_px_min"].to_numpy(dtype=np.float64)
    p1_l = df["p1_px_last"].to_numpy(dtype=np.float64)
    p1_vmx = np.maximum(0.0, df["p1_vvol_max"].to_numpy(dtype=np.float64))
    p1_vl = np.maximum(0.0, df["p1_vvol_last"].to_numpy(dtype=np.float64))
    p1_amx = np.maximum(0.0, df["p1_vamt_max"].to_numpy(dtype=np.float64))

    p2_1 = df["p2_px_first"].to_numpy(dtype=np.float64)
    p2_l = df["p2_px_last"].to_numpy(dtype=np.float64)
    p2_mx = df["p2_px_max"].to_numpy(dtype=np.float64)
    p2_mn = df["p2_px_min"].to_numpy(dtype=np.float64)
    p2_v1 = np.maximum(0.0, df["p2_vvol_first"].to_numpy(dtype=np.float64))
    p2_vl = np.maximum(0.0, df["p2_vvol_last"].to_numpy(dtype=np.float64))
    p2_a1 = np.maximum(0.0, df["p2_vamt_first"].to_numpy(dtype=np.float64))
    p2_al = np.maximum(0.0, df["p2_vamt_last"].to_numpy(dtype=np.float64))

    p2a_l = df["p2a_px_last"].to_numpy(dtype=np.float64)
    p2a_al = np.maximum(0.0, df["p2a_vamt_last"].to_numpy(dtype=np.float64))
    p2b_1 = df["p2b_px_first"].to_numpy(dtype=np.float64)
    p2b_30 = df["p2b_px_30s"].to_numpy(dtype=np.float64)
    p2b_a30 = np.maximum(0.0, df["p2b_vamt_30s"].to_numpy(dtype=np.float64))
    p2b_45 = df["p2b_px_45s"].to_numpy(dtype=np.float64)

    pb1 = df["post_bid1"].to_numpy(dtype=np.float64)
    pbs = np.maximum(0.0, df["post_bidsz1"].to_numpy(dtype=np.float64))
    pa1 = df["post_ask1"].to_numpy(dtype=np.float64)
    pas = np.maximum(0.0, df["post_asksz1"].to_numpy(dtype=np.float64))

    # --- D1: 09:15-09:20 Spoof / Trial-Pump & Cancel (15 factors) ---
    D1 = "D1_auc_spoof"
    add("a1_r_15_open", p1_1 / pc - 1.0, D1, "PRE_MATCH_092500")
    add("a1_r_19_max", p1_mx / pc - 1.0, D1, "PRE_MATCH_092500")
    add("a1_r_19_last", p1_l / pc - 1.0, D1, "PRE_MATCH_092500")
    add("a1_p1_amp", (p1_mx - p1_mn) / pc, D1, "PRE_MATCH_092500")
    add("a1_p1_fake_zt_flag", ((p1_mx >= zt_px - 0.005) & (p2_1 < zt_px - 0.005)).astype(np.float32), D1, "PRE_MATCH_092500")
    add("a1_p1_fake_dt_flag", ((p1_mn <= dt_px + 0.005) & (p2_1 > dt_px + 0.005)).astype(np.float32), D1, "PRE_MATCH_092500")
    cancel_drop_20 = (p2_1 - p1_mx) / pc
    add("a1_cancel_drop_20", cancel_drop_20, D1, "PRE_MATCH_092500")
    add("a1_cancel_drop_19to20", (p2_1 - p1_l) / pc, D1, "PRE_MATCH_092500")
    add("a1_cancel_vol_ratio", (p2_v1 + 1.0) / (p1_vmx + 1.0), D1, "PRE_MATCH_092500")
    add("a1_cancel_vol_drop_pct", (p2_v1 - p1_vl) / (p1_vl + 1.0), D1, "PRE_MATCH_092500")
    add("a1_p1_rebound_20", (p2_1 - p1_mn) / pc, D1, "PRE_MATCH_092500")
    add("a1_p1_vs_end_drop", (open_px - p1_mx) / pc, D1, "POST_MATCH_092506")
    add("a1_p1_fade_pre", (p2_l - p1_mx) / pc, D1, "PRE_MATCH_092500")
    add("a1_p1_vamt_ratio_prev", p1_amx / prev_amt, D1, "PRE_MATCH_092500")
    add("a1_spoof_intensity", np.maximum(0.0, p1_mx - p2_1) / pc * np.log1p(p1_amx / 1e6), D1, "PRE_MATCH_092500")

    # --- D2: 09:20-09:25 Non-Cancellable Trajectory & Purity (22 factors) ---
    D2 = "D2_auc_trajectory"
    add("a2_r_20_first", p2_1 / pc - 1.0, D2, "PRE_MATCH_092500")
    add("a2_r_23_last", p2a_l / pc - 1.0, D2, "PRE_MATCH_092500")
    add("a2_r_24_first", p2b_1 / pc - 1.0, D2, "PRE_MATCH_092500")
    add("a2_r_pre_last", p2_l / pc - 1.0, D2, "PRE_MATCH_092500")
    net_slope_pre = (p2_l - p2_1) / pc
    net_slope_end = (open_px - p2_1) / pc
    slope_20_24 = (p2b_1 - p2_1) / pc
    slope_last60_pre = (p2_l - p2a_l) / pc
    slope_last60_end = (open_px - p2a_l) / pc
    slope_last30_pre = (p2_l - p2b_30) / pc
    slope_last30_end = (open_px - p2b_30) / pc
    add("a2_net_slope_20_25pre", net_slope_pre, D2, "PRE_MATCH_092500")
    add("a2_net_slope_20_25end", net_slope_end, D2, "POST_MATCH_092506")
    add("a2_slope_20_24", slope_20_24, D2, "PRE_MATCH_092500")
    add("a2_slope_last60_pre", slope_last60_pre, D2, "PRE_MATCH_092500")
    add("a2_slope_last60_end", slope_last60_end, D2, "POST_MATCH_092506")
    add("a2_slope_last30_pre", slope_last30_pre, D2, "PRE_MATCH_092500")
    add("a2_slope_last30_end", slope_last30_end, D2, "POST_MATCH_092506")
    add("a2_tail_sneak_pre", (p2_l - p2b_45) / pc, D2, "PRE_MATCH_092500")
    tail_sneak_end = (open_px - p2_l) / pc
    add("a2_tail_sneak_end", tail_sneak_end, D2, "POST_MATCH_092506")
    add("a2_accel_last60_vs_20_24", slope_last60_end - slope_20_24, D2, "POST_MATCH_092506")
    add("a2_accel_pre_60v24", slope_last60_pre - slope_20_24, D2, "PRE_MATCH_092500")
    add("a2_mono_up_ratio", df["mono_up_ratio"].to_numpy(), D2, "PRE_MATCH_092500")
    add("a2_all_step_up_ratio", df["all_step_up_ratio"].to_numpy(), D2, "PRE_MATCH_092500")
    p2_amp = (p2_mx - p2_mn) / pc
    max_dd_20 = df["max_dd_0920"].to_numpy(dtype=np.float64)
    zero_dd_purity = 1.0 - max_dd_20 / np.maximum(1e-4, p2_amp + 0.002)
    add("a2_zero_dd_purity", zero_dd_purity, D2, "PRE_MATCH_092500")
    add("a2_max_dd_0920", max_dd_20, D2, "PRE_MATCH_092500")
    add("a2_clv_0920_pre", (p2_l - p2_mn) / np.maximum(1e-6, p2_mx - p2_mn), D2, "PRE_MATCH_092500")
    p2_mx_all = np.maximum(p2_mx, open_px)
    p2_mn_all = np.minimum(p2_mn, open_px)
    add("a2_clv_0920_end", (open_px - p2_mn_all) / np.maximum(1e-6, p2_mx_all - p2_mn_all), D2, "POST_MATCH_092506")
    add("a2_p2_amp", p2_amp, D2, "PRE_MATCH_092500")

    # --- D3: Volume & Amount Explosion + Capital Absorption (20 factors) ---
    D3 = "D3_auc_volume"
    open_vr_prev = auc_amt / prev_amt
    pre_vr_prev = p2_al / prev_amt
    auc_turn_pct = auc_amt / fmv_rmb * 100.0
    pre_turn_pct = p2_al / fmv_rmb * 100.0
    last60_amt_share_end = np.clip((auc_amt - p2a_al) / np.maximum(1.0, auc_amt), -1.0, 1.0)
    last30_amt_share_end = np.clip((auc_amt - p2b_a30) / np.maximum(1.0, auc_amt), -1.0, 1.0)
    tail_vol_surge = auc_vol / np.maximum(1.0, p2_vl)
    add("a3_auc_amt_yi", auc_amt / 1e8, D3, "POST_MATCH_092506")
    add("a3_log_auc_amt", np.log1p(auc_amt / 1e4), D3, "POST_MATCH_092506")
    add("a3_pre_vamt_yi", p2_al / 1e8, D3, "PRE_MATCH_092500")
    add("a3_open_vol_ratio_prev", open_vr_prev, D3, "POST_MATCH_092506")
    add("a3_open_vol_ratio_ma5", auc_amt / ma5_amt, D3, "POST_MATCH_092506")
    add("a3_open_vol_ratio_ma20", auc_amt / ma20_amt, D3, "POST_MATCH_092506")
    add("a3_pre_vol_ratio_prev", pre_vr_prev, D3, "PRE_MATCH_092500")
    add("a3_auc_turn_pct", auc_turn_pct, D3, "POST_MATCH_092506")
    add("a3_pre_turn_pct", pre_turn_pct, D3, "PRE_MATCH_092500")
    add("a3_vamt_inc_20_25_ratio", np.clip((p2_al - p2_a1) / np.maximum(1.0, p2_al), -1.0, 1.0), D3, "PRE_MATCH_092500")
    add("a3_vamt_inc_20_end_ratio", np.clip((auc_amt - p2_a1) / np.maximum(1.0, auc_amt), -1.0, 1.0), D3, "POST_MATCH_092506")
    add("a3_vamt_growth_20_25", p2_al / (p2_a1 + 1e4), D3, "PRE_MATCH_092500")
    add("a3_last60_vamt_share_pre", np.clip((p2_al - p2a_al) / np.maximum(1.0, p2_al), -1.0, 1.0), D3, "PRE_MATCH_092500")
    add("a3_last60_amt_share_end", last60_amt_share_end, D3, "POST_MATCH_092506")
    add("a3_last30_vamt_share_pre", np.clip((p2_al - p2b_a30) / np.maximum(1.0, p2_al), -1.0, 1.0), D3, "PRE_MATCH_092500")
    add("a3_last30_amt_share_end", last30_amt_share_end, D3, "POST_MATCH_092506")
    add("a3_tail_vol_surge_end", tail_vol_surge, D3, "POST_MATCH_092506")
    add("a3_vol_mono_up_ratio", df["vol_mono_up_ratio"].to_numpy(), D3, "PRE_MATCH_092500")
    add("a3_vamt_vs_p1_max", p2_al / (p1_amx + 1e4), D3, "PRE_MATCH_092500")
    add("a3_px_x_vol_thrust_pre", net_slope_pre * np.log1p(pre_vr_prev * 100.0), D3, "PRE_MATCH_092500")

    # --- D4: Post-Match Residual Orderbook & Absorption (16 factors) ---
    D4 = "D4_auc_orderbook"
    post_imb = (pbs - pas) / (pbs + pas + 1.0)
    post_bid_amt = np.where(pb1 > 0, pb1 * pbs * 100.0, 0.0)
    post_ask_amt = np.where(pa1 > 0, pa1 * pas * 100.0, 0.0)
    add("a4_post_imb_ratio", post_imb, D4, "POST_MATCH_092506")
    add("a4_post_bid_ask_logratio", np.log((pbs + 1.0) / (pas + 1.0)), D4, "POST_MATCH_092506")
    add("a4_post_bid_amt_yi", post_bid_amt / 1e8, D4, "POST_MATCH_092506")
    add("a4_post_ask_amt_yi", post_ask_amt / 1e8, D4, "POST_MATCH_092506")
    add("a4_post_net_book_yi", (post_bid_amt - post_ask_amt) / 1e8, D4, "POST_MATCH_092506")
    add("a4_post_bid_vs_auc_ratio", post_bid_amt / np.maximum(1e4, auc_amt), D4, "POST_MATCH_092506")
    add("a4_post_ask_vs_auc_ratio", post_ask_amt / np.maximum(1e4, auc_amt), D4, "POST_MATCH_092506")
    add("a4_post_bid_vs_fmv_pct", post_bid_amt / fmv_rmb * 100.0, D4, "POST_MATCH_092506")
    spread_bps = np.where((pb1 > 0) & (pa1 > 0), (pa1 - pb1) / np.maximum(1e-6, open_px) * 10000.0, 0.0)
    add("a4_post_spread_bps", spread_bps, D4, "POST_MATCH_092506")
    add("a4_post_open_vs_bid_bps", np.where(pb1 > 0, (open_px - pb1) / np.maximum(1e-6, open_px) * 10000.0, 0.0), D4, "POST_MATCH_092506")
    add("a4_post_ask_locked_flag", ((pas <= 0.1) & (pbs > 0)).astype(np.float32), D4, "POST_MATCH_092506")
    add("a4_pre_vamt_velocity_last60", (p2_al - p2a_al) / fmv_rmb * 10000.0, D4, "PRE_MATCH_092500")
    add("a4_pre_vamt_accel_30v60", ((p2_al - p2b_a30) - (p2b_a30 - p2a_al)) / np.maximum(1e4, p2_al), D4, "PRE_MATCH_092500")
    add("a4_pre_absorb_efficiency", net_slope_pre / (pre_turn_pct + 0.01), D4, "PRE_MATCH_092500")
    open_pct_pct = (open_px / pc - 1.0) * 100.0
    add("a4_open_pct", open_pct_pct, D4, "POST_MATCH_092506")
    add("a4_open_pct_vs_lim", (open_px / pc - 1.0) / lim, D4, "POST_MATCH_092506")

    # --- D5: T-1 Daily Price / Volume / Technicals (45 factors) ---
    D5 = "D5_daily_tech"
    for c in [
        "prev_ret", "d_ret2", "d_ret3", "d_ret5", "d_ret10", "d_ret20", "d_ret60", "d_ret120",
        "d_amp_t1", "d_upper_sh_t1", "d_lower_sh_t1", "d_body_t1", "d_clv_t1",
        "d_bias_ma5", "d_bias_ma10", "d_bias_ma20", "d_bias_ma60", "d_bias_ma120", "d_ma5_slope", "d_ma20_slope",
        "d_pos20", "d_pos60", "d_pos120", "d_pos250", "d_dd20", "d_dd60", "d_dd120",
        "d_vol_ratio_5", "d_vol_ratio_20", "d_turn_t1", "d_turn_5", "d_turn_20", "d_turn_ratio_20",
        "d_zt_cnt_5", "d_zt_cnt_20", "d_zt_cnt_60", "d_zt_cnt_120", "d_dt_cnt_20",
        "d_yang_cnt_5", "d_streak_max_20", "d_days_since_zt", "d_std_ret_20",
    ]:
        add(c, df[c].to_numpy(), D5, "DAILY_T_M1")
    add("d_amt_yi_t1", prev_amt / 1e8, D5, "DAILY_T_M1")
    add("d_ma5_amt_yi", ma5_amt / 1e8, D5, "DAILY_T_M1")
    add("d_ma20_amt_yi", ma20_amt / 1e8, D5, "DAILY_T_M1")

    # --- D6: ZT Micro Tape, LHB, Margin, Valuation & Board (42 factors) ---
    D6 = "D6_zt_tape_lhb_val"
    add("prev_is_zt", df["prev_is_zt"].to_numpy(), D6, "DAILY_T_M1")
    add("prev_is_one_word_zt", df["prev_is_one_word_zt"].to_numpy(), D6, "DAILY_T_M1")
    add("prev_zt_streak", df["prev_zt_streak"].to_numpy(), D6, "DAILY_T_M1")
    add("prev_first_seal_min", df["prev_first_seal_min"].to_numpy(), D6, "DAILY_T_M1")
    p_sa = df["prev_seal_amt_yi"].to_numpy(dtype=np.float64)
    add("prev_seal_amt_yi", p_sa, D6, "DAILY_T_M1")
    add("prev_seal_to_amt_t1", p_sa * 1e8 / prev_amt, D6, "DAILY_T_M1")
    add("prev_seal_to_fmv_pct", p_sa * 1e8 / fmv_rmb * 100.0, D6, "DAILY_T_M1")
    add("prev_open_board_cnt", df["prev_open_board_cnt"].to_numpy(), D6, "DAILY_T_M1")
    add("zt_5d_avg_seal_min", df["zt_5d_avg_seal_min"].to_numpy(), D6, "DAILY_T_M1")
    add("zt_5d_open_cnt_sum", df["zt_5d_open_cnt_sum"].to_numpy(), D6, "DAILY_T_M1")

    for c in [
        "lhb_flag_1d", "lhb_flag_5d", "lhb_flag_20d", "lhb_net_yi_5d",
        "lhb_inst_net_yi_5d", "lhb_inst_buy_cnt_5d", "lhb_lhasa_ratio_5d",
        "lhb_lhasa_cnt_5d", "lhb_quant_ratio_5d", "lhb_famous_cnt_5d",
        "lhb_buy_conc_5d", "lhb_inst_net_yi_20d", "lhb_lhasa_ratio_20d",
    ]:
        add(c, df[c].to_numpy(), D6, "DAILY_T_M1")
    add("lhb_net_to_fmv_5d", df["lhb_net_yi_5d"].to_numpy() * 1e8 / fmv_rmb * 100.0, D6, "DAILY_T_M1")

    rzye = df["d_rzye"].to_numpy(dtype=np.float64)
    rzjme = df["d_rzjme"].to_numpy(dtype=np.float64)
    add("m_is_margin_target", (rzye > 0).astype(np.float32), D6, "DAILY_T_M1")
    add("m_rzye_yi", rzye / 1e8, D6, "DAILY_T_M1")
    add("m_rzye_to_fmv_pct", rzye / fmv_rmb * 100.0, D6, "DAILY_T_M1")
    add("m_rzye_to_amt_t1", rzye / prev_amt, D6, "DAILY_T_M1")
    add("m_rzjme_to_amt_t1", rzjme / prev_amt, D6, "DAILY_T_M1")
    add("m_rzye_5d_chg", df["d_rzye_5d_chg"].to_numpy(), D6, "DAILY_T_M1")
    add("m_rzyezb", df["d_rzyezb"].to_numpy(), D6, "DAILY_T_M1")

    fmv_yi = np.maximum(0.5, df["float_mv_yi"].fillna(50.0).to_numpy(dtype=np.float64))
    tmv_yi = np.maximum(0.5, df["total_mv_yi"].fillna(50.0).to_numpy(dtype=np.float64))
    pe = df["d_peTTM_pit"].to_numpy(dtype=np.float64)
    pb = df["d_pbMRQ_pit"].to_numpy(dtype=np.float64)
    ps = df["d_psTTM_pit"].to_numpy(dtype=np.float64)
    add("v_log_fmv", np.log1p(fmv_yi), D6, "DAILY_T_M1")
    add("v_float_mv_yi", fmv_yi, D6, "DAILY_T_M1")
    add("v_total_mv_yi", tmv_yi, D6, "DAILY_T_M1")
    add("v_free_to_total_ratio", np.clip(fmv_yi / tmv_yi, 0.0, 1.0), D6, "DAILY_T_M1")
    add("v_pe_inv", np.where(np.isfinite(pe) & (pe > 0), 1.0 / pe, 0.0), D6, "DAILY_T_M1")
    add("v_pb_log", np.where(np.isfinite(pb) & (pb > 0), np.log1p(pb), np.nan), D6, "DAILY_T_M1")
    add("v_ps_log", np.where(np.isfinite(ps) & (ps > 0), np.log1p(ps), np.nan), D6, "DAILY_T_M1")
    add("v_is_20cm", df["is_20cm"].to_numpy(), D6, "DAILY_T_M1")
    add("v_days_listed_log", np.log1p(df["days_listed"].to_numpy(dtype=np.float64)), D6, "DAILY_T_M1")
    add("v_prev_c_log", np.log1p(pc), D6, "DAILY_T_M1")
    add("v_idio_vol_proxy", df["d_std_ret_20"].to_numpy(dtype=np.float64) / (np.abs(df["d_ret20"].to_numpy(dtype=np.float64)) + 0.05), D6, "DAILY_T_M1")

    # --- D7: Sector / KPL / Flash IR / ConceptBiz / Notices / Community (36 factors) ---
    D7 = "D7_sector_news_comm"
    for c in ["sw2_ret1_t1", "sw2_ret3_t1", "sw2_ret5_t1", "sw2_ret20_t1", "sw2_zt_cnt_t1", "sw2_up_ratio_t1", "sw2_amt_share_t1"]:
        add(c, df[c].to_numpy(), D7, "DAILY_T_M1")
    add("sw2_ex1_t1", df["prev_ret"].to_numpy() - df["sw2_ret1_t1"].to_numpy(), D7, "DAILY_T_M1")
    add("sw2_ex5_t1", df["d_ret5"].to_numpy() - df["sw2_ret5_t1"].to_numpy(), D7, "DAILY_T_M1")
    for c in [
        "kpl_plate_cnt_t1", "kpl_top_plate_size_t1", "kpl_in_hot_5d",
        "flash_share_t1", "heat_z_60d_t1", "mainline_20d_z120_t1",
        "ir_surge_z_60d_t1", "flash_x_ir_res_t1", "inst_ind_lead_t1",
        "retail_lag_t1", "inst_minus_ret_t1", "broker_share_t1",
        "main_rev_pct", "gross_margin_pit", "biz_item_cnt",
    ]:
        add(c, df[c].to_numpy(), D7, "DAILY_T_M1")
    for c in ["notice_cnt_3d", "notice_cnt_30d", "pos_notice_10d", "neg_tox_notice_30d", "abn_notice_10d", "reg_inquiry_30d", "overnight_notice_flag"]:
        add(c, df[c].to_numpy(), D7, "NEWS_COMM_0925")
    p24 = df["comm_posts_24h"].to_numpy(dtype=np.float64)
    p5d = df["comm_posts_5d"].to_numpy(dtype=np.float64)
    comm_buzz = p24 / np.maximum(1.0, p5d / 5.0)
    add("comm_posts_24h", p24, D7, "NEWS_COMM_0925")
    add("comm_posts_5d", p5d, D7, "NEWS_COMM_0925")
    add("comm_buzz_ratio_24h_5d", comm_buzz, D7, "NEWS_COMM_0925")
    add("comm_likes_24h", df["comm_likes_24h"].to_numpy(), D7, "NEWS_COMM_0925")
    add("comm_overnight_posts", df["comm_overnight_posts"].to_numpy(), D7, "NEWS_COMM_0925")

    # --- D8: Market Regime & Live T 09:25 Cross-Sectional Auction Breadth (21 factors) ---
    D8 = "D8_regime_cross_auc"
    for c in [
        "mkt_up_ratio_t1", "mkt_zt_tot_t1", "mkt_zt10_t1", "mkt_zt20_t1", "mkt_dt_tot_t1",
        "mkt_zhaban_rate_t1", "mkt_ew_ret1_t1", "mkt_ew_ret5_t1", "csi300_ret1_t1",
        "csi300_ret5_t1", "mkt_amt_tril_t1", "mkt_hhi_1d_t1", "mkt_hhi_5d_t1",
    ]:
        add(c, df[c].to_numpy(), D8, "DAILY_T_M1")

    # Cross-sectional T 09:25 live metrics computed strictly within each day's T 09:25 cross-section
    tmp = pd.DataFrame({
        "date": df["date"].to_numpy(),
        "sw2": df["sw2"].to_numpy(),
        "op": open_px / pc - 1.0,
        "zt_op": (open_px >= zt_px - 0.005).astype(np.float32),
        "vr": open_vr_prev,
    })
    mkt_grp = tmp.groupby("date", sort=False)
    auc_mkt_med = mkt_grp["op"].transform("median").to_numpy()
    auc_mkt_up = mkt_grp["op"].transform(lambda s: float((s > 0).mean())).to_numpy()
    auc_mkt_zt_cnt = mkt_grp["zt_op"].transform("sum").to_numpy()
    auc_mkt_rank = mkt_grp["op"].rank(pct=True).to_numpy()

    sw_grp = tmp.groupby(["date", "sw2"], sort=False)
    auc_sw2_mean = sw_grp["op"].transform("mean").to_numpy()
    auc_sw2_rank = sw_grp["op"].rank(pct=True).to_numpy()
    auc_sw2_surge = sw_grp["vr"].transform(lambda s: float((s >= 0.03).sum())).to_numpy()

    add("auc_mkt_med_open_pct", auc_mkt_med * 100.0, D8, "POST_MATCH_092506")
    add("auc_mkt_up_ratio", auc_mkt_up, D8, "POST_MATCH_092506")
    add("auc_mkt_zt_open_cnt", auc_mkt_zt_cnt, D8, "POST_MATCH_092506")
    add("auc_sw2_mean_open_pct", auc_sw2_mean * 100.0, D8, "POST_MATCH_092506")
    add("auc_sw2_open_excess", (tmp["op"].to_numpy() - auc_sw2_mean) * 100.0, D8, "POST_MATCH_092506")
    add("auc_sw2_open_rank_pct", auc_sw2_rank, D8, "POST_MATCH_092506")
    add("auc_sw2_surge_cnt", auc_sw2_surge, D8, "POST_MATCH_092506")
    add("auc_mkt_open_rank_pct", auc_mkt_rank, D8, "POST_MATCH_092506")

    # --- D9: 2nd-Order Auction x Daily/Tape/Sector/Sentiment Interactions (26 factors) ---
    D9 = "D9_interactions"
    pos60 = df["d_pos60"].fillna(0.5).to_numpy(dtype=np.float64)
    dd20 = df["d_dd20"].fillna(0.0).to_numpy(dtype=np.float64)
    seal_min = df["prev_first_seal_min"].to_numpy(dtype=np.float64)
    seal_early = np.clip(1.0 - seal_min / 240.0, 0.0, 1.0)
    lhasa_5d = df["lhb_lhasa_ratio_5d"].to_numpy(dtype=np.float64)
    inst_5d = df["lhb_inst_net_yi_5d"].to_numpy(dtype=np.float64)
    on_not = df["overnight_notice_flag"].to_numpy(dtype=np.float64)
    log_fmv = np.log1p(fmv_yi)
    tr20 = df["d_turn_ratio_20"].fillna(1.0).to_numpy(dtype=np.float64)
    zt20_c = df["d_zt_cnt_20"].to_numpy(dtype=np.float64)
    mkt_up_t1 = df["mkt_up_ratio_t1"].to_numpy(dtype=np.float64)
    c_vr = cols["a1_cancel_vol_ratio"].astype(np.float64)

    add("i_slope20_25_x_low_pos", net_slope_end * (1.0 - pos60), D9, "INTERACTION")
    add("i_slope20_25pre_x_low_pos", net_slope_pre * (1.0 - pos60), D9, "INTERACTION")
    add("i_last60_x_auc_turn", slope_last60_end * np.log1p(auc_turn_pct * 10.0), D9, "INTERACTION")
    add("i_last60pre_x_pre_turn", slope_last60_pre * np.log1p(pre_turn_pct * 10.0), D9, "INTERACTION")
    add("i_cancel_drop_x_high_pos", cancel_drop_20 * pos60, D9, "INTERACTION")
    add("i_zt_early_seal_x_last60", seal_early * slope_last60_end, D9, "INTERACTION")
    add("i_overnight_news_x_auc_vr", on_not * np.log1p(open_vr_prev * 20.0), D9, "INTERACTION")
    add("i_sw2_peer_gap_x_own_slope", auc_sw2_mean * net_slope_end * 100.0, D9, "INTERACTION")
    add("i_post_imb_x_last30_amt", post_imb * last30_amt_share_end, D9, "INTERACTION")
    add("i_tail_surge_x_non_lhasa", np.log1p(tail_vol_surge) * (1.0 - lhasa_5d), D9, "INTERACTION")
    add("i_open_gap_x_cancel_hold", (open_px / pc - 1.0) * np.clip(c_vr, 0.0, 3.0), D9, "INTERACTION")
    add("i_buzz_x_spoof_drop", comm_buzz * np.maximum(0.0, -cancel_drop_20), D9, "INTERACTION")
    add("i_pre_vamt_x_purity", np.log1p(pre_vr_prev * 50.0) * zero_dd_purity, D9, "INTERACTION")
    add("i_zt_open_cnt_x_post_imb", auc_mkt_zt_cnt * post_imb, D9, "INTERACTION")
    add("i_margin_x_last60", (rzye / fmv_rmb * 100.0) * slope_last60_end, D9, "INTERACTION")
    add("i_inst_x_tail_surge", inst_5d * np.log1p(tail_vol_surge), D9, "INTERACTION")
    add("i_small_cap_x_auc_turn", (1.0 / log_fmv) * np.log1p(auc_turn_pct * 20.0), D9, "INTERACTION")
    add("i_cold_mkt_x_surprise", (1.0 - mkt_up_t1) * np.log1p(open_vr_prev * 20.0) * net_slope_end, D9, "INTERACTION")
    add("i_dd20_x_auc_rebound", (-dd20) * (net_slope_end + (open_px / pc - 1.0)), D9, "INTERACTION")
    add("i_prev_turn_x_auc_vr", np.log1p(tr20) * np.log1p(open_vr_prev * 20.0), D9, "INTERACTION")
    add("i_zt20_x_last30_end", zt20_c * slope_last30_end, D9, "INTERACTION")
    add("i_sw2_surge_x_post_imb", auc_sw2_surge * post_imb, D9, "INTERACTION")
    add("i_tail_sneak_x_post_imb", tail_sneak_end * post_imb, D9, "INTERACTION")
    add("i_last60_share_x_slope60", last60_amt_share_end * slope_last60_end, D9, "INTERACTION")
    add("i_spoof_x_lhasa", np.maximum(0.0, -cancel_drop_20) * (0.2 + lhasa_5d), D9, "INTERACTION")
    add("i_zt_streak_x_cancel_drop", df["prev_zt_streak"].to_numpy() * cancel_drop_20, D9, "INTERACTION")

    base = df.drop(columns=[k for k in cols if k in df.columns]).reset_index(drop=True)
    out = pd.concat([base, pd.DataFrame(cols)], axis=1)
    assert len(fmeta) >= 200, f"Factor count {len(fmeta)} < 200"
    print(f"[Factors Built] {len(fmeta)} unique strictly PIT factors across {len(set(v[0] for v in fmeta.values()))} dimensions.")
    return out, fmeta


def _cs_ic_stats(sub: pd.DataFrame, fac_col: str, ret_col: str) -> dict[str, float]:
    """Compute Pooled Spearman IC, Q5-Q1 spread, and Daily Cross-Sectional Mean IC t-stat strictly on sub."""
    valid = sub[[fac_col, ret_col, "date"]].dropna()
    n = len(valid)
    if n < 30 or valid[fac_col].nunique() < 3:
        return {"n": n, "ic": np.nan, "p": np.nan, "cs_ic": np.nan, "cs_t": np.nan, "q5_q1_pct": np.nan, "q5_wr": np.nan}
    ic, p = spearmanr(valid[fac_col].to_numpy(), valid[ret_col].to_numpy())
    # Daily cross-sectional Spearman IC
    cs_ics = []
    for _, g in valid.groupby("date", sort=False):
        if len(g) >= 8 and g[fac_col].nunique() >= 3 and g[ret_col].nunique() >= 3:
            r, _ = spearmanr(g[fac_col].to_numpy(), g[ret_col].to_numpy())
            if np.isfinite(r):
                cs_ics.append(float(r))
    cs_ic = float(np.mean(cs_ics)) if cs_ics else np.nan
    cs_t = float(cs_ic / (np.std(cs_ics, ddof=1) / np.sqrt(len(cs_ics)) + 1e-9)) if len(cs_ics) >= 5 else np.nan
    try:
        q = pd.qcut(valid[fac_col].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        q5_sub = valid[q == 5][ret_col]
        q1_sub = valid[q == 1][ret_col]
        q5_q1 = float((q5_sub.mean() - q1_sub.mean()) * 100.0)
        q5_wr = float((q5_sub > 0).mean() * 100.0)
    except Exception:
        q5_q1, q5_wr = np.nan, np.nan
    return {
        "n": int(n),
        "ic": round(float(ic), 4) if np.isfinite(ic) else np.nan,
        "p": round(float(p), 5) if np.isfinite(p) else np.nan,
        "cs_ic": round(float(cs_ic), 4) if np.isfinite(cs_ic) else np.nan,
        "cs_t": round(float(cs_t), 2) if np.isfinite(cs_t) else np.nan,
        "q5_q1_pct": round(float(q5_q1), 3) if np.isfinite(q5_q1) else np.nan,
        "q5_wr": round(float(q5_wr), 2) if np.isfinite(q5_wr) else np.nan,
    }


def define_pools(df: pd.DataFrame) -> dict[str, pd.Series]:
    buyable = df["open_buyable"] == 1
    p_all = buyable & ((df["prev_ret"] >= 0.03) | (df["prev_is_zt"] == 1) | (df["prev_amt_rmb"] >= 1e8))
    p_zt = buyable & (df["prev_is_zt"] == 1)
    # Non-ZT surprise pool: yesterday NOT ZT, yesterday ret < 5%, prev_amt >= 3000w, AND today either open gap >= +0.5% OR auction volume ratio >= 2.5%
    p_nonzt = (
        buyable
        & (df["prev_is_zt"] == 0)
        & (df["prev_ret"] < 0.05)
        & (df["prev_amt_rmb"] >= 3e7)
        & ((df["open_pct"] >= 0.005) | (df["a3_open_vol_ratio_prev"] >= 0.025))
    )
    return {"Pool_ALL_ACTIVE": p_all, "Pool_ZT_RELAY": p_zt, "Pool_NON_ZT_SURPRISE": p_nonzt}


def run_discovery(use_cache: bool = True) -> dict[str, Any]:
    t0 = time.time()
    res1 = build_panel(use_cache=use_cache)
    raw_df, meta = res1["df"], res1["meta"]
    fac_parq = CACHE_DIR / "auc_panel_243f.parquet"
    fmeta_json = CACHE_DIR / "factor_meta_243.json"
    if use_cache and fac_parq.exists() and fmeta_json.exists():
        df = pd.read_parquet(fac_parq)
        fmeta = json.loads(fmeta_json.read_text(encoding="utf-8"))
        fmeta = {k: tuple(v) for k, v in fmeta.items()}
        print(f"[Step2 Cache Hit] Loaded 243-factor panel {df.shape} in {time.time()-t0:.2f}s.")
    else:
        df, fmeta = compute_243_factors(raw_df)
        df.to_parquet(fac_parq, index=False)
        fmeta_json.write_text(json.dumps(fmeta, ensure_ascii=False, indent=2), encoding="utf-8")

    is_set = set(meta["is_dates"])
    is_mask = df["date"].isin(is_set)
    pools = define_pools(df)
    print(
        f"[IS_AUC Pool Counts (28d)] ALL={int((is_mask & pools['Pool_ALL_ACTIVE']).sum())}, "
        f"ZT={int((is_mask & pools['Pool_ZT_RELAY']).sum())}, "
        f"NON_ZT={int((is_mask & pools['Pool_NON_ZT_SURPRISE']).sum())}"
    )

    is_all = df[is_mask & pools["Pool_ALL_ACTIVE"]].copy()
    is_zt = df[is_mask & pools["Pool_ZT_RELAY"]].copy()
    is_nzt = df[is_mask & pools["Pool_NON_ZT_SURPRISE"]].copy()

    rows = []
    for fname, (dim, pit) in fmeta.items():
        st_all = _cs_ic_stats(is_all, fname, "ret_t1_close")
        st_all_tc = _cs_ic_stats(is_all, fname, "ret_t_close")
        st_zt = _cs_ic_stats(is_zt, fname, "ret_t1_close")
        st_zt_ztr = _cs_ic_stats(is_zt, fname, "ret_zt_ride")
        st_nzt = _cs_ic_stats(is_nzt, fname, "ret_t1_close")
        st_nzt_tc = _cs_ic_stats(is_nzt, fname, "ret_t_close")
        rows.append(
            {
                "factor": fname,
                "dimension": dim,
                "pit_window": pit,
                "n_is_all": st_all["n"],
                "ic_is_all_t1c": st_all["ic"],
                "cs_ic_is_all_t1c": st_all["cs_ic"],
                "cs_t_is_all_t1c": st_all["cs_t"],
                "ic_is_all_tc": st_all_tc["ic"],
                "q5_q1_all_t1c_pct": st_all["q5_q1_pct"],
                "n_is_zt": st_zt["n"],
                "ic_is_zt_t1c": st_zt["ic"],
                "cs_ic_is_zt_t1c": st_zt["cs_ic"],
                "cs_t_is_zt_t1c": st_zt["cs_t"],
                "p_is_zt_t1c": st_zt["p"],
                "q5_q1_zt_t1c_pct": st_zt["q5_q1_pct"],
                "q5_wr_zt_t1c": st_zt["q5_wr"],
                "ic_is_zt_ztr": st_zt_ztr["ic"],
                "n_is_nzt": st_nzt["n"],
                "ic_is_nzt_t1c": st_nzt["ic"],
                "cs_ic_is_nzt_t1c": st_nzt["cs_ic"],
                "cs_t_is_nzt_t1c": st_nzt["cs_t"],
                "p_is_nzt_t1c": st_nzt["p"],
                "q5_q1_nzt_t1c_pct": st_nzt["q5_q1_pct"],
                "q5_wr_nzt_t1c": st_nzt["q5_wr"],
                "ic_is_nzt_tc": st_nzt_tc["ic"],
            }
        )

    atlas = pd.DataFrame(rows)
    atlas["max_abs_ic_auc"] = atlas[["cs_ic_is_all_t1c", "cs_ic_is_zt_t1c", "cs_ic_is_nzt_t1c"]].abs().max(axis=1)
    atlas = atlas.sort_values("max_abs_ic_auc", ascending=False).reset_index(drop=True)
    atlas_path = WORK_DIR / "factor_atlas_200plus.csv"
    atlas.to_csv(atlas_path, index=False, encoding="utf-8-sig")
    print(f"[Step2 Complete] Saved {len(atlas)} factors to {atlas_path.name} in {time.time()-t0:.2f}s.")
    return {"df": df, "meta": meta, "fmeta": fmeta, "atlas": atlas}


if __name__ == "__main__":
    run_discovery(use_cache=True)
