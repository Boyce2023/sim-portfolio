#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part2_a3_a4.py
Generates Domains A3 & A4 (`~202` independent PIT factors) from the shared `deps_dir`:
  - `A3_NewFace_vs_Wave2_PM` (106 factors): Wave 12A S3NW_01..40 + Wave 2 Top50 PM early aesthetic + E_DUAL + Broad Fund Holdings (YoY/semi safe) + Anti-Old-King Trap Shields
  - `A4_Supply_FCF_Dividend_Ballast` (96 factors): Wave 13A SFCF_01..40 (`SFCF_25..32` strictly `cninfo_sparse`) + SW3 supply scarcity/contraction + FCF/EV/ROIC/WC moats.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.3 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2a_common import (
    TMP_SLICE_DIR,
    DiskArrayStore,
    FactorCollector,
    LazyPtrCols,
    check_mem,
    cs_rank_pct,
    within_sw_rank_pct,
)


def _get_stmt_cols(ds: DiskArrayStore):
    return LazyPtrCols(ds, "stmt", max_items=4)


def run_a3(ds: DiskArrayStore, fc: FactorCollector, st: dict[str, np.ndarray]) -> None:
    """Emit all 106 `A3_NewFace_vs_Wave2_PM` factors."""
    D = "A3_NewFace_vs_Wave2_PM"
    trad = ds["trad_e"]
    sw2 = ds["sw2_e"]
    unk2 = ds["vocab"]["unk2"]
    n_sw2 = len(ds["vocab"]["sw2"])
    M, N = trad.shape

    def reg(name, mat, desc="", gran="continuous", era="10y_full"):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        fc.add(name, D, arr, desc, gran, era)
        return arr

    # PM arrays
    cur_pm = ds["pm_cur_pm"]
    prev1_pm = ds["pm_prev1_pm"]
    prev4_max = ds["pm_prev4_max_pm"]
    pk12_pm = ds["pm_pk12_pm"]
    pk2_12 = ds["pm_pk_2_12_pm"]
    in_t30 = ds["pm_in_t30_now"]
    t30_4q = ds["pm_t30_cnt_4q"]
    was_t30 = ds["pm_was_t30_2_12q"]
    qs_t30 = ds["pm_q_since_t30"]
    pm_drop = ds["pm_pm_drop_pk"]
    wt_sum = ds["pm_cur_wt_sum"]
    avg_wt = ds["pm_cur_avg_wt"]
    max_wt = ds["pm_cur_max_wt"]
    wt_drop = ds["pm_wt_drop_pk"]
    nh_ratio = ds["pm_nh_ratio"]
    wchg = ds["pm_cur_wchg"]
    wchg1 = ds["pm_prev1_wchg"]
    wchg2 = ds["pm_prev2_wchg"]
    avg_wt_qoq = ds["pm_avg_wt_qoq"]
    readd_clr = ds["pm_pm_readd_clr"]
    rank_conv = ds["pm_rank_conv"]
    n_filed = ds["pm_n_filed"]
    nh_cnt = ds["pm_pm_nh_cnt"]
    new_cnt = ds["pm_pm_new_cnt"]
    red_cnt = ds["pm_pm_red_cnt"]

    # Broad fund holdings & price/val arrays
    fh_fc, fh_fcy = ds["fh_fc"], ds["fh_fcy"]
    fh_hpf, fh_hpfy = ds["fh_hpf"], ds["fh_hpfy"]
    fh_fcs, fh_hpfs = ds["fh_fc_semi"], ds["fh_hpf_semi"]
    fh_fc_p2, fh_hpf_p2, fh_hpfs_p2 = ds["fh_fc_p2q"], ds["fh_hpf_p2q"], ds["fh_hpf_semi_p2q"]

    dd2y = ds["dd_2y_pt_e"]
    ac, ma20, ma60 = ds["ac_e"], ds["ma20_e"], ds["ma60_e"]
    r60, r120, r250 = ds["r60_e"], ds["r120_e"], ds["r250_e"]
    pe, pb, ps = ds["pe_pit_e"], ds["pb_pit_e"], ds["ps_pit_e"]
    pe_c2, pb_c2, ps_c2 = ds["pe_comp2y_e"], ds["pb_comp2y_e"], ds["ps_comp2y_e"]
    pe_p3, pb_p5 = ds["pe_pct3y_e"], ds["pb_pct5y_e"]
    pos120 = np.where(ds["hi120_e"] > ds["lo120_e"], (ac - ds["lo120_e"]) / np.maximum(ds["hi120_e"] - ds["lo120_e"], 1e-4), np.nan).astype(np.float32)
    amt5_60 = ds["amt5_vs_60_e"]
    turn20, turn_b300 = ds["turn20_e"], ds["turn_base300_e"]
    trapped = ds["trapped_500_60_e"]
    dl_e = ds["dl_e"]

    # 3-stmt & preann intermediates
    gmq_q, gm_pq = st["gm_q_qoq"], st["gm_prev_qoq"]
    gmq = st["gm_q"]
    rqy, rqa = np.clip(st["rev_q_yoy"], -0.5, 2.5), np.clip(st["rev_q_accel"], -1.5, 2.0)
    dqy, dqq = np.clip(st["dnp_q_yoy"], -1.0, 5.0), np.clip(st["dnp_q_qoq"], -0.8, 3.0)
    npy = np.clip(st["np_q_yoy"], -1.0, 5.0)
    nisc = np.clip(st["neg_inv_sc"], -1.0, 1.0)
    clq = np.clip(st["cl_qoq"], -0.8, 3.0)
    ocf_ni = np.clip(st["ocf_ni_t"], -1.0, 4.0)
    cap_rt, cap_3pk = st["cap_rt"], st["capex_3y_pk"]
    cip_fa, inv_rqy, ar_y, roe_t = st["cip_fa"], st["inv_rq_yoy"], st["ar_yoy"], st["roe_t"]
    p_neg, p_dec = ds["pre_neg"], ds["pre_decel"]

    # --- Block 1: Wave 12A NewFace Purity & Latent Incubation (14) ---
    not_t30_4q = (t30_4q == 0).astype(np.float32)
    nf_1_5 = ((t30_4q == 0) & (cur_pm >= 1) & (cur_pm <= 5)).astype(np.float32)
    reg("a3_nw01_not_top30_4q", not_t30_4q, "S3NW_01 4Q absent from Top30 PM crowding pool", "binary")
    reg("a3_nw02_newface_pm1_5", nf_1_5, "S3NW_02 clean new-face 1-5 Top50 PM stealth", "binary")
    reg("a3_nw03_pm_stealth_1_2", ((t30_4q == 0) & (cur_pm >= 1) & (cur_pm <= 2)).astype(np.float32), "New-face 1-2 PM ultra-stealth", "binary")
    reg("a3_nw04_pm_early_3_5", ((t30_4q == 0) & (cur_pm >= 3) & (cur_pm <= 5)).astype(np.float32), "New-face 3-5 PM early consensus", "binary")
    reg("a3_nw05_fresh_entry_wt", np.where(t30_4q == 0, np.clip(wchg, -3.0, 10.0), -1.0), "S3NW_04 new-face PM weight change")
    reg("a3_nw06_nh_ratio_newface", np.where((t30_4q == 0) & (cur_pm >= 1), nh_ratio, 0.0), "S3NW_05 new-face new/heavy add ratio")
    reg("a3_nw07_newface_pos120_sweet", np.where(t30_4q == 0, -np.abs(pos120 - 0.65), -0.5), "S3NW_06 new-face 120d position ~0.65 sweet")
    reg("a3_nw08_newface_amt_pulse", np.where((t30_4q == 0) & (cur_pm <= 5), np.clip(amt5_60, 0.2, 4.0), 0.2), "S3NW_07 new-face 5v60d volume awakening")
    reg("a3_nw09_zero_to_one_pm", ((prev1_pm == 0) & (cur_pm >= 1) & (wt_sum >= 2.0)).astype(np.float32), "S3NW_08 0->1+ Top50 PM heavy icebreaker", "binary")
    reg("a3_nw10_zero2two_to_3plus_flip", ((prev4_max <= 2) & (cur_pm >= 3) & (cur_pm <= 10) & (nh_cnt >= 3)).astype(np.float32), "S3_D3_01 4Q<=2 -> 3..10 PM track switch flip", "binary")
    reg("a3_nw11_pure_fresh_4q_pm_cnt", np.where((prev4_max == 0) & (cur_pm >= 1) & (cur_pm <= 8), cur_pm, 0.0), "Pure 4Q-zero fresh PM initiation count")
    reg("a3_nw12_fresh_entry_share", np.where(new_cnt >= 2, new_cnt / np.maximum(cur_pm, 1.0), 0.0), "S3_D3_05 forced fresh-entry share (>=2 new)")
    reg("a3_nw13_rank_conv_density", rank_conv, "S3_D2_08 mean(11-rank) conviction of new/heavy adds")
    turn_aw = (turn20 / np.maximum(turn_b300, 0.15)) * (ac > ma60).astype(np.float32)
    reg("a3_nw14_dormant_turn_awake", np.where(t30_4q == 0, np.clip(turn_aw, 0.0, 6.0), 0.0), "S3_D3_08 dormant base turnover awakening")

    # --- Block 2: Old-Leader Moderate Reset & Valuation Cleansing (12) ---
    former = (was_t30 > 0.5) | (pk2_12 >= 6.0)
    reg("a3_nw15_dd_2y_depth", dd2y, "S3NW_09 2Y peak-to-trough drawdown depth")
    reg("a3_nw16_mod_reset_15_45", ((dd2y >= 0.15) & (dd2y < 0.45)).astype(np.float32), "S3NW_10 moderate 15-45% drawdown sweet gate", "binary")
    reg("a3_nw17_former_leader_mod_reset", (former & (dd2y >= 0.15) & (dd2y < 0.45)).astype(np.float32), "Former leader moderate 15-45% Wave-2 reset", "binary")
    reg("a3_nw18_pe_comp2y", pe_c2, "S3NW_11 2Y PE_pit compression ratio")
    reg("a3_nw19_pb_comp2y", pb_c2, "S3NW_12 2Y PB_pit compression ratio")
    reg("a3_nw20_ps_comp2y", ps_c2, "S3NW_13 2Y PS_pit compression ratio")
    reg("a3_nw21_days_below_ma60_250", ds["days_below_ma60_250_e"] / np.float32(250.0), "S3NW_14 250d base-building days below MA60")
    reg("a3_nw22_pb_comp_noncrash", np.where(dd2y < 0.50, pb_c2, -0.5), "S3NW_15 PB compression without >=50% crash")
    reg("a3_nw23_pb_low_5y_clean", np.where(dd2y < 0.50, 1.0 - pb_p5, -0.5), "S3NW_16 5Y low PB regression non-crash")
    reg("a3_nw24_pe_low_3y_clean", np.where(dd2y < 0.50, 1.0 - pe_p3, -0.5), "3Y low PE regression non-crash")
    val_comp_max = np.nanmax(np.stack([np.nan_to_num(pe_c2, nan=-1.0), np.nan_to_num(pb_c2, nan=-1.0), np.nan_to_num(ps_c2, nan=-1.0)]), axis=0)
    val_comp_max = np.where(val_comp_max > -0.5, val_comp_max, np.nan).astype(np.float32)
    reg("a3_nw25_val_comp_max", val_comp_max, "Max 2Y PE/PB/PS compression ratio")
    reg("a3_nw26_anti_50pct_deadcat_reset", np.where(former & (dd2y >= 0.50), -1.0, np.where(former & (dd2y >= 0.15) & (dd2y < 0.45), 1.0, 0.0)), "S3NW_33 safety vs >=50% former-king crash trap")

    # --- Block 3: Chip Clearing & Wave-2 Recovery (18) ---
    reg("a3_nw27_pm_drop_from_peak", pm_drop, "S3NW_17 Top50 PM count drop from 12Q peak")
    reg("a3_nw28_wt_drop_from_peak", wt_drop, "S3NW_18 Top50 PM sum weight drop from 12Q peak")
    reg("a3_nw29_q_since_top30", np.where(was_t30 > 0.5, np.minimum(qs_t30, 12.0) / 12.0, 0.0), "S3NW_19 cooling quarters since Top30")
    hard_clr = (pk12_pm >= 6.0) & (cur_pm < 6.0) & (in_t30 < 0.5) & (pm_drop >= 0.50)
    reg("a3_nw30_hard_clear_gate", hard_clr.astype(np.float32), "S3NW_20 PM halved & <6 & out of Top30", "binary")
    reg("a3_nw31_readd_after_clear", readd_clr, "S3NW_21 marginal PM re-entry after clearing")
    reg("a3_nw32_cleared_1to5_nh_ratio", np.where(former & (cur_pm >= 1) & (cur_pm <= 5), nh_ratio, 0.0), "S3NW_22 cleared 1-5 PM new/heavy add share")
    reg("a3_nw33_avg_wt_slope_cleared", np.where((pk12_pm >= 6.0) & (pm_drop >= 0.50), np.clip(avg_wt_qoq, -3.0, 5.0), 0.0), "S3NW_23 surviving PM avg weight slope after halving")
    reg("a3_nw34_avg_wt_qoq_cont", np.clip(avg_wt_qoq, -4.0, 6.0), "Continuous surviving PM avg NAV weight QoQ slope")
    neg_exh = (wchg >= 0.0) & (wchg1 < -0.5) & (wchg2 < -0.5)
    reg("a3_nw35_neg_wt_streak_exhaust", neg_exh.astype(np.float32), "S3NW_24 PM selling exhaustion reversal", "binary")
    reg("a3_nw36_cleared_x_mod_dd", (pm_drop >= 0.40).astype(np.float32) * ((dd2y >= 0.15) & (dd2y < 0.45)).astype(np.float32) * np.clip(avg_wt_qoq + 0.5, 0.0, 4.0), "Cleared PM x moderate DD x surviving weight recovery")
    reg("a3_nw37_former_anti_abandoned_0", np.where(former & (cur_pm == 0) & (np.nan_to_num(gmq_q, nan=0.0) <= 0.0), -1.0, 0.5 * (cur_pm >= 1)), "S3NW_34 safety vs zero-PM abandoned shell")
    reg("a3_nw38_former_anti_unclear_trap", np.where((dd2y >= 0.40) & (cur_pm >= 6) & (wchg < 0), -1.0, 0.0), "S3NW_35 safety vs trapped un-cleared PMs")
    anti_3s = former & (np.nan_to_num(gmq_q, nan=0.0) < 0) & (np.nan_to_num(nisc, nan=0.0) < 0) & (np.nan_to_num(clq, nan=0.0) < 0)
    reg("a3_nw39_former_anti_3stmt_story", np.where(anti_3s, -1.0, 0.0), "S3NW_36 safety vs 3-statement decaying ex-king")
    reg("a3_nw40_former_anti_pre_decel", np.where(former & ((p_neg > 0.5) | (p_dec < -15.0)), -1.0, 0.0), "S3NW_37 safety vs ex-king preann decel trap")

    gate_a = (dd2y >= 0.40) | (np.nan_to_num(val_comp_max, nan=-1.0) >= 0.40)
    gate_c = (np.nan_to_num(gmq_q, nan=-1.0) >= 0.01) | ((np.nan_to_num(rqy, nan=-1.0) >= 0.15) & (np.nan_to_num(rqa, nan=-1.0) >= 0.05)) | (np.nan_to_num(nisc, nan=-1.0) >= 0.10) | (np.nan_to_num(clq, nan=-1.0) >= 0.15)
    reg("a3_nw41_wave2_3gate_baseline", (former & gate_a & hard_clr & gate_c).astype(np.float32), "S3NW_38 classic 3-gate Wave-2 leader", "binary")
    h5d = (
        0.25 * np.clip(val_comp_max, 0.0, 1.0)
        + 0.25 * np.clip(pm_drop, 0.0, 1.0)
        + 0.25 * np.clip(avg_wt_qoq / 2.0 + 0.5, 0.0, 1.0)
        + 0.25 * gate_c.astype(np.float32)
        - 0.50 * (former & (dd2y >= 0.55)).astype(np.float32)
    )
    reg("a3_nw42_wave2_5dim_health", h5d, "S3NW_39 Wave-2 5-dim composite health")
    nf_sc = cs_rank_pct(np.where(t30_4q == 0, cur_pm + 0.5 * wchg, np.nan), trad)
    w2_sc = cs_rank_pct(np.where(former & (dd2y >= 0.15) & (dd2y < 0.45), pm_drop + 0.3 * avg_wt_qoq, np.nan), trad)
    reg("a3_nw43_dual_track_optimal", np.fmax(np.nan_to_num(nf_sc, nan=0.0), np.nan_to_num(w2_sc, nan=0.0)), "S3NW_40 optimal dual-track NewFace vs Wave-2")
    reg("a3_nw44_wave2_cont_soft", cs_rank_pct(pm_drop, trad) * 0.35 + cs_rank_pct(avg_wt_qoq, trad) * 0.35 + cs_rank_pct(-np.abs(dd2y - 0.30), trad) * 0.30, "Smooth continuous Wave-2 clearing x conviction")

    # --- Block 4: Wave 2 Top50 PM Aesthetic + E_DUAL + Broad Fund Holdings (36) ---
    reg("a3_pm_early_3_10_nh3", ((cur_pm >= 3) & (cur_pm <= 10) & (nh_cnt >= 3)).astype(np.float32), "S3_D2_01 3-10 PMs & >=3 new/heavy adds", "binary")
    reg("a3_pm_nh_breadth_intensity", nh_ratio * np.log1p(nh_cnt), "S3_D2_02 PM new/heavy add breadth intensity")
    reg("a3_pm_avg_nav_wt_core", np.clip(avg_wt, 0.0, 10.0) * (cur_pm >= 2).astype(np.float32), "S3_D2_03 Top50 PM avg NAV weight core")
    reg("a3_pm_wchg_qoq_accel", np.clip(wchg - wchg1, -15.0, 15.0), "S3_D2_04 Top50 PM weight change QoQ acceleration")
    reg("a3_pm_anchor_max_wt", np.clip(max_wt, 0.0, 12.0) * np.where(wchg > 0, 1.0, 0.5), "S3_D2_05 single Top50 PM anchor max NAV weight")
    reg("a3_pm_2q_seq_accum", ((cur_pm > prev1_pm) & (prev1_pm >= 1) & (wchg > 0) & (wchg1 > 0) & (cur_pm <= 12)).astype(np.float32), "S3_D2_10 2Q consecutive PM accumulation", "binary")
    reg("a3_pm_cur_cnt", cur_pm, "Current prev_year Top50 PM headcount")
    reg("a3_pm_cur_wt_sum", wt_sum, "Current prev_year Top50 PM total NAV weight")
    reg("a3_pm_cur_wchg", wchg, "Current Top50 PM aggregate weight QoQ change (pp)")
    reg("a3_pm_edual_early_1_5", ((cur_pm >= 1) & (cur_pm <= 5)).astype(np.float32) * np.log1p(np.maximum(wchg, 0.0) + avg_wt), "E_DUAL 1-5 latent PM engine")
    reg("a3_pm_edual_mid_6_10", ((cur_pm >= 6) & (cur_pm <= 10) & (wchg > 0)).astype(np.float32) * np.log1p(avg_wt), "E_DUAL 6-10 momentum PM engine")
    edual_c = np.where((cur_pm >= 1) & (cur_pm <= 5), 1.0, np.where((cur_pm >= 6) & (cur_pm <= 10) & (wchg > 0), 0.8, np.where((cur_pm >= 12) & (wchg < 0), -1.0, 0.0))) + 0.15 * np.clip(avg_wt, 0.0, 10.0)
    reg("a3_pm_edual_composite", edual_c, "E_DUAL dual-engine PM aesthetic composite")
    reg("a3_pm_smart_lead_vs_broad", (cur_pm / np.maximum(n_filed, 1.0)) / np.maximum(fh_fc / 500.0, 0.02), "S3_D2_07 Top50 PM penetration vs broad fund count")

    # SW2 sector PM inflow / exodus
    sw2_tot, sw2_prv, sw2_wc = ds["sw2_pm_tot"], ds["sw2_pm_prev"], ds["sw2_pm_wchg"]
    s2c = np.clip(sw2, 0, n_sw2 - 1)
    rows_ix = np.arange(M)[:, None]
    s2_tot_s = np.where((sw2 != unk2) & (sw2 >= 0), sw2_tot[rows_ix, s2c], np.nan)
    s2_prv_s = np.where((sw2 != unk2) & (sw2 >= 0), sw2_prv[rows_ix, s2c], np.nan)
    s2_wc_s = np.where((sw2 != unk2) & (sw2 >= 0), sw2_wc[rows_ix, s2c], np.nan)
    reg("a3_pm_sw2_inflow_share", np.clip(s2_wc_s / np.maximum(s2_tot_s, 1.0), -2.0, 3.0), "S3_D2_09 SW2 industry PM weight inflow concentration")
    exodus = (s2_tot_s / np.maximum(s2_prv_s, 1.0) <= 0.65) & (s2_wc_s < 0)
    reg("a3_pm_sw2_no_exodus", np.where(np.isfinite(s2_tot_s), np.where(exodus, -1.0, 1.0), np.nan), "S3_D5_10 safety shield against >=35% SW2 PM mass exodus")

    reg("a3_pm_anti_crowd_decay", np.clip(cur_pm - prev1_pm, -10.0, 10.0) - np.where((cur_pm >= 12) & (wchg < 0), 5.0, 0.0), "PM headcount change minus crowded >=12 selling")
    reg("a3_pm_net_add_minus_red", (nh_cnt - red_cnt) / np.maximum(cur_pm, 1.0), "Net heavy-add minus reduce count ratio")
    reg("a3_pm_wt_per_fund_ratio", wt_sum / np.maximum(cur_pm, 1.0), "PM dollar conviction density per holder")
    reg("a3_pm_persistence_4q", ((prev4_max >= 3) & (cur_pm >= 3) & (cur_pm <= 15) & (wchg > 0)).astype(np.float32), "S3_D4_10 continuation flagship PM stickiness", "binary")

    reg("a3_fh_cnt_yoy", fh_fcy, "Broad fund holder count YoY (Q1-Q1/Q2-Q2 safe)")
    reg("a3_fh_hpf_yoy", fh_hpfy, "Broad fund float ownership % YoY")
    reg("a3_fh_low_to_rising_inflect", np.where((fh_hpf_p2 >= 0.3) & (fh_hpf_p2 <= 6.0) & (fh_fcy >= 3), np.clip(fh_hpfy, -5.0, 20.0), 0.0), "S3_D2_06 low-to-rising broad fund ownership inflection")
    reg("a3_fh_underweight_base", ((fh_hpf_p2 <= 2.5) & (fh_fc_p2 <= 20.0)).astype(np.float32), "S3_D3_04 prior cycle broad fund underweight <=2.5%", "binary")
    reg("a3_fh_semi_cnt", fh_fcs, "Q2/Q4 full-holdings fund count (semi-annual safe)")
    reg("a3_fh_semi_hpf", fh_hpfs, "Q2/Q4 full-holdings % float (semi-annual safe)")
    reg("a3_fh_semi_hpf_chg", fh_hpfs - fh_hpfs_p2, "Q2/Q4 full-holdings semi-annual ownership delta")
    reg("a3_fh_anti_overhang_exit", np.where((fh_hpf >= 12.0) & (fh_fcy < 0) & (cur_pm < prev1_pm), -1.0, 0.5 * (fh_hpfy > 0)), "S3_D5_09 safety vs >=12% legacy fund overhang")
    reg("a3_fh_vs_pm_divergence", cs_rank_pct(wchg, trad) - cs_rank_pct(fh_hpf, trad), "Smart Top50 PM adding while broad fund underweight")
    reg("a3_chip_light_young_under3y", (dl_e <= 1000.0).astype(np.float32) * np.clip(1.0 - fh_hpf / 20.0, 0.0, 1.0) * ((cur_pm >= 1) & (cur_pm <= 8)).astype(np.float32), "Young <3Y light chip + early Top50 PM")
    reg("a3_chip_low_trapped_clean_air", np.clip((ac - ds["hi500_pre60_e"]) / np.maximum(ds["hi500_pre60_e"], 1e-4), -0.5, 0.5) + (1.0 - np.nan_to_num(trapped, nan=0.5)), "S3_D3_03 minimal 500d-60d overhead trapped supply")
    for k_sw, arr_sw in [
        ("pm_wchg", wchg), ("pm_cnt", cur_pm), ("fh_yoy", fh_hpfy),
        ("avg_wt", avg_wt), ("pm_drop", pm_drop), ("dd2y_sweet", -np.abs(dd2y - 0.30)),
    ]:
        reg(f"a3_chip_sw2_rk_{k_sw}", within_sw_rank_pct(arr_sw, sw2, trad, unk_id=unk2, min_peers=3), f"Intra-SW2 rank of {k_sw}")

    # --- Block 5: Anti-Old-King Trap Shields (26 positive-safety factors) ---
    ok_gm = (pe > 0) & (pe < 20.0) & (npy > 0.50) & (gmq_q < -0.015)
    ok_inv = (pe > 0) & (pe < 20.0) & (npy > 0.50) & (nisc < -0.20)
    ok_ocf = (pe > 0) & (pe < 20.0) & (npy > 0.50) & (ocf_ni < 0.40)
    ok_cap = (cap_3pk > 0.5) & (r250 > 1.00)
    ok_pmd = (cur_pm >= 4.0) & (wchg < 0.0) & (pe > 0) & (pe < 20.0)
    n_ok5 = ok_gm.astype(np.float32) + ok_inv.astype(np.float32) + ok_ocf.astype(np.float32) + ok_cap.astype(np.float32) + ok_pmd.astype(np.float32)

    reg("a3_shield_no_ok_gm_crack", np.where(ok_gm, -1.0, 0.2), "S3F_D5_01 safety vs low-PE high-YoY GM crack")
    reg("a3_shield_no_ok_inv_glut", np.where(ok_inv, -1.0, 0.2), "S3F_D5_02 safety vs low-PE high-YoY inventory glut")
    reg("a3_shield_no_ok_ocf_collapse", np.where(ok_ocf, -1.0, 0.2), "S3F_D5_03 safety vs low-PE paper profit OCF collapse")
    reg("a3_shield_no_ok_capex3y_100", np.where(ok_cap, -1.0, 0.2), "S3F_D5_04 safety vs 3Y CapEx peak post-100% surge")
    reg("a3_shield_no_ok_pm_distrib", np.where(ok_pmd, -1.0, 0.2), "S3F_D5_05 safety vs low-PE crowded PM net sell")
    reg("a3_shield_zero_ok_cracks", 1.0 - 0.5 * n_ok5, "S3F_D5_06/D8_06 zero old-king crack safety score")

    reg("a3_shield_no_high_pb_cip_glut", np.where((cip_fa > 0.50) & (pb > 5.0) & (gmq_q < 0), -1.0, 0.0), "S3F_D5_07 safety vs high-PB CIP overbuild")
    reg("a3_shield_no_high_roe_low_pe_trap", np.where((roe_t >= 0.20) & (pe > 0) & (pe <= 15.0) & ((gmq_q < 0) | (dqq < 0)), -1.0, 0.0), "S3_D5_03 safety vs peak-ROE low-PE cyclical trap")
    reg("a3_shield_no_2q_gm_decel_boom", np.where((dqy >= 0.30) & (gmq_q <= -0.015) & (gm_pq <= 0.0), -1.0, 0.0), "S3_D5_05 safety vs 2Q GM decel despite EPS boom")
    rk_r60 = cs_rank_pct(r60, trad)
    reg("a3_shield_no_ma60_rs_collapse", np.where((ac < ma60) & (ma20 < ma60) & (rk_r60 <= 0.35) & (dqy >= 0.20), -1.0, 0.0), "S3_D5_06 safety vs MA60+RS collapse despite EPS boom")
    reg("a3_shield_no_passthrough_reseller", np.where((rqy >= 0.30) & (gmq < 0.12) & (st["gm_q_yoy"] < 0) & (ocf_ni < 0.30), -1.0, 0.0), "S3_D6_08 safety vs low-margin trading reseller")
    reg("a3_shield_no_pm_crowd_sat", np.where(((cur_pm >= 12.0) | (pk12_pm >= 15.0)) & (wchg <= 0), -1.0, 0.0), "S3_D5_01 safety vs Top50 PM saturation peak")
    reg("a3_shield_no_pm_net_exit", np.where((wchg < 0) & ((cur_pm - prev1_pm) <= -2.0), -1.0, 0.0), "S3_D5_02 safety vs >=2 Top50 PM net exit")
    reg("a3_shield_no_capex_glut_cliff", np.where((cap_rt > 0.15) & (inv_rqy > 0) & (gmq_q < 0), -np.clip(cap_rt, 0.0, 1.0), 0.0), "S3_D5_04 safety vs CapEx glut + falling GM")
    reg("a3_shield_no_inv_pile_weak_px", np.where((inv_rqy > 0) & (r60 < 0), -np.clip(inv_rqy, 0.0, 0.5), 0.0), "S3_D5_08 safety vs rising inv/rev + weak price")

    n_all_traps = n_ok5 + ((cur_pm >= 12.0) & (wchg <= 0)).astype(np.float32) + ((wchg < 0) & ((cur_pm - prev1_pm) <= -2)).astype(np.float32) + exodus.astype(np.float32)
    reg("a3_shield_composite_hard_veto", 1.0 - np.clip(n_all_traps / 3.0, 0.0, 1.5), "S3_D8_04 anti-old-king composite safety veto")
    reg("a3_shield_cont_crack_deduction", (cs_rank_pct(gmq_q, trad) + cs_rank_pct(nisc, trad) + cs_rank_pct(ocf_ni, trad)) / 3.0 - 0.3 * n_ok5, "Continuous quality minus crack deduction")
    reg("a3_shield_low_pe_genuine_check", np.where((pe > 0) & (pe <= 20.0), np.clip(gmq_q * 10.0 + nisc + np.clip(ocf_ni, 0.0, 2.0) - n_ok5, -3.0, 4.0), 0.0), "Separates genuine low-PE leaders from old-king traps")
    reg("a3_shield_anti_goodwill_bloat", np.where(gmq_q < 0, -np.clip(st["gw_to_eq"], 0.0, 1.0), -0.3 * np.clip(st["gw_to_eq"], 0.0, 1.0)), "Safety vs goodwill bloat during margin dip")
    reg("a3_shield_anti_ar_bloat", np.where(r60 < 0.10, -np.clip(ar_y - rqy, 0.0, 1.5), 0.0), "Safety vs receivables bloat when price lags")
    reg("a3_pm_cont_conviction_x_safety", cs_rank_pct(avg_wt, trad) * (1.0 - 0.4 * n_ok5), "PM conviction density gated by old-king safety")
    reg("a3_pm_early_x_clean_air", cs_rank_pct(edual_c, trad) + cs_rank_pct(1.0 - np.nan_to_num(trapped, nan=0.5), trad), "E_DUAL early PM x minimal trapped overhead")
    reg("a3_newface_x_turn_awake", (nf_1_5 + 0.3 * np.clip(wchg, 0.0, 3.0)) * cs_rank_pct(turn_aw, trad), "NewFace latent PM x turnover awakening")
    reg("a3_wave2_x_gm_turn", ((dd2y >= 0.15) & (dd2y < 0.45)).astype(np.float32) * (pm_drop >= 0.40).astype(np.float32) * np.clip(np.nan_to_num(gmq_q, nan=0.0) * 20.0 + avg_wt_qoq, -2.0, 5.0), "Moderate reset x PM clear x GM/wt recovery")
    reg("a3_chip_sw2_rk_nh_ratio", within_sw_rank_pct(nh_ratio, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 rank of PM new/heavy add ratio")
    reg("a3_chip_sw2_rk_clean_air", within_sw_rank_pct(1.0 - np.nan_to_num(trapped, nan=0.5), sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 rank of clean overhead supply")


def run_a4(ds: DiskArrayStore, fc: FactorCollector, st: dict[str, np.ndarray]) -> None:
    """Emit all 96 `A4_Supply_FCF_Dividend_Ballast` factors."""
    D = "A4_Supply_FCF_Dividend_Ballast"
    trad = ds["trad_e"]
    sw2, sw3 = ds["sw2_e"], ds["sw3_e"]
    unk2, unk3 = ds["vocab"]["unk2"], ds["vocab"]["unk3"]
    n_sw2, n_sw3 = len(ds["vocab"]["sw2"]), len(ds["vocab"]["sw3"])
    M, N = trad.shape
    rows_ix = np.arange(M)[:, None]

    def reg(name, mat, desc="", gran="continuous", era="10y_full"):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        fc.add(name, D, arr, desc, gran, era)
        return arr

    # Map SW2 & SW3 industry arrays onto (M, N)
    s2c = np.clip(sw2, 0, n_sw2 - 1)
    s3c = np.clip(sw3, 0, n_sw3 - 1)
    v2 = (sw2 != unk2) & (sw2 >= 0)
    v3 = (sw3 != unk3) & (sw3 >= 0)
    def m2(mat): return np.where(v2, mat[rows_ix, s2c], np.nan).astype(np.float32)
    def m3(mat): return np.where(v3, mat[rows_ix, s3c], np.nan).astype(np.float32)

    s2_cx_pct = m2(ds["sw2_cx_pct3y"])
    s2_cx_yoy = m2(ds["sw2_cx_yoy"])
    s2_cp_yoy = m2(ds["sw2_cip_yoy"])
    s2_cp_dn = m2(ds["sw2_cip_down_q"])
    s2_fc_yoy = m2(ds["sw2_fcip_yoy"])
    s2_rev = m2(ds["sw2_rev_t"])
    s3_cx_yoy = m3(ds["sw3_cx_yoy"])
    s3_cp_yoy = m3(ds["sw3_cip_yoy"])
    s3_rev = m3(ds["sw3_rev_t"])
    s3_cnt = m3(ds["sw3_cnt"])

    tmv = ds["tmv_e"]
    pe, pb = ds["pe_pit_e"], ds["pb_pit_e"]
    vol60 = ds["vol60_e"]
    hi120 = ds["hi120_e"]
    mdd120 = np.clip(1.0 - ds["ac_e"] / np.maximum(hi120, 1e-4), 0.0, 1.0).astype(np.float32)
    pos120 = np.where(hi120 > ds["lo120_e"], (ds["ac_e"] - ds["lo120_e"]) / np.maximum(hi120 - ds["lo120_e"], 1e-4), np.nan).astype(np.float32)
    r60 = ds["r60_e"]

    d0, d1, d2 = ds["dat12_e"], ds["dat12_p1y_e"], ds["dat12_p2y_e"]
    mv_ok = (tmv > 0.1) & np.isfinite(tmv)
    dy = np.where(mv_ok, np.clip(d0 / np.maximum(tmv, 0.1), 0.0, 0.25), np.nan).astype(np.float32)
    dy1 = np.where(mv_ok, np.clip(d1 / np.maximum(tmv, 0.1), 0.0, 0.25), np.nan).astype(np.float32)
    dy2 = np.where(mv_ok, np.clip(d2 / np.maximum(tmv, 0.1), 0.0, 0.25), np.nan).astype(np.float32)
    div_3y_stab = ((np.nan_to_num(dy, nan=0.0) > 0.002).astype(np.float32) + (np.nan_to_num(dy1, nan=0.0) > 0.002).astype(np.float32) + (np.nan_to_num(dy2, nan=0.0) > 0.002).astype(np.float32))

    fcf_yi, ocf_yi, cap_yi, gp_yi, ni_yi = st["fcf_t_yi"], st["ocf_t_yi"], st["cap_t_yi"], st["gp_t_yi"], st["np_t_yi"]
    rev_yi, rev4_yi, dnet_yi, ncash_yi = st["rev_t_yi"], st["rev_t_l4_yi"], st["dnet_yi"], st["ncash_yi"]
    ev = np.where(mv_ok, np.maximum(tmv + np.maximum(0.0, np.nan_to_num(dnet_yi, nan=0.0)), 1.0), np.nan).astype(np.float32)

    fcf_ev = np.clip(fcf_yi / np.maximum(ev, 1.0), -0.5, 0.5).astype(np.float32)
    fcf_np = np.where(np.isfinite(ni_yi), np.where(ni_yi > 0.01, np.clip(fcf_yi / np.maximum(ni_yi, 0.01), -1.0, 3.0), -1.0), np.nan).astype(np.float32)
    ocf_np = np.where(np.isfinite(ni_yi), np.where(ni_yi > 0.01, np.clip(ocf_yi / np.maximum(ni_yi, 0.01), -1.0, 3.0), -1.0), np.nan).astype(np.float32)
    ncash_mv = np.where(mv_ok, np.clip(ncash_yi / np.maximum(tmv, 0.1), -2.0, 1.5), np.nan).astype(np.float32)
    roic = st["roic_t"]
    roic_sw = np.clip(-np.abs(roic - 0.16), -1.0, 0.0).astype(np.float32)
    rqy, gmq_y = np.clip(st["rev_q_yoy"], -0.5, 2.5), np.clip(st["gm_q_yoy"], -0.3, 0.3)

    # Stock revenue share in SW2 and SW3 (using prior SW2/3 total vs current)
    s2_sh_now = np.where(s2_rev > 1.0, rev_yi / np.maximum(s2_rev, 1.0), np.nan)
    s2_sh_l4 = np.where(s2_rev > 1.0, rev4_yi / np.maximum(s2_rev, 1.0), np.nan)
    s2_sh_yoy = np.clip(s2_sh_now / np.maximum(s2_sh_l4, 1e-5) - 1.0, -0.6, 1.5).astype(np.float32)
    s3_sh_now = np.where(s3_rev > 0.5, rev_yi / np.maximum(s3_rev, 0.5), np.nan)
    s3_sh_l4 = np.where(s3_rev > 0.5, rev4_yi / np.maximum(s3_rev, 0.5), np.nan)
    s3_sh_yoy = np.clip(s3_sh_now / np.maximum(s3_sh_l4, 1e-5) - 1.0, -0.6, 1.5).astype(np.float32)

    # --- Wave 13 SFCF_01..24 (24 full 10Y) ---
    reg("a4_sfcf01_sw2_capex_3y_low", 1.0 - s2_cx_pct, "SFCF_01 SW2 CapEx/FA 3Y low pct")
    reg("a4_sfcf02_sw2_capex_yoy_neg", -s2_cx_yoy, "SFCF_02 SW2 CapEx YoY contraction")
    reg("a4_sfcf03_sw2_cip_yoy_neg", -s2_cp_yoy, "SFCF_03 SW2 CIP YoY contraction")
    reg("a4_sfcf04_sw2_cip_down_q", s2_cp_dn, "SFCF_04 SW2 consecutive CIP contraction quarters")
    reg("a4_sfcf05_sw2_fcip_decel", -s2_fc_yoy, "SFCF_05 SW2 FA+CIP growth deceleration")
    reg("a4_sfcf06_ind_low_gm_up", (1.0 - s2_cx_pct) * np.clip(gmq_y, -0.15, 0.15), "SFCF_06 tight SW2 supply x stock GM expansion")
    reg("a4_sfcf07_ind_low_share_up", (1.0 - s2_cx_pct) * np.clip(s2_sh_yoy, -0.5, 0.5), "SFCF_07 tight SW2 supply x market share gain")
    reg("a4_sfcf08_capex_self_gm_up", 0.5 * cs_rank_pct(-st["cap_fa_yoy"], trad) + 0.5 * cs_rank_pct(gmq_y, trad), "SFCF_08 CapEx discipline + GM expansion")

    reg("a4_sfcf09_fcf_ev_yield", fcf_ev, "SFCF_09 FCF/EV cash flow yield")
    reg("a4_sfcf10_fcf_to_np", fcf_np, "SFCF_10 FCF/NetProfit cash conversion")
    reg("a4_sfcf11_fcf_pos_streak", st["fcf_pos_streak"], "SFCF_11 consecutive positive FCF quarters")
    reg("a4_sfcf12_ocf_to_np", ocf_np, "SFCF_12 OCF/NetProfit cash purity")
    reg("a4_sfcf13_capex_ocf_retain", st["capex_ocf_ret"], "SFCF_13 OCF retained after CapEx")
    reg("a4_sfcf14_net_cash_mv", ncash_mv, "SFCF_14 net cash to total MV ratio")
    reg("a4_sfcf15_roic_sweet_dev", roic_sw, "SFCF_15 ROIC inverted-U ~16% sweet spot")
    sf16 = 0.35 * cs_rank_pct(fcf_ev, trad) + 0.25 * cs_rank_pct(roic_sw, trad) + 0.20 * cs_rank_pct(rqy, trad) + 0.20 * cs_rank_pct(gmq_y, trad)
    reg("a4_sfcf16_cashcow_composite", sf16, "SFCF_16 true cash-cow anti-trap composite")

    fcf_div_cov = np.where(d0 > 0.005, np.clip(fcf_yi / np.maximum(d0, 0.005), -2.0, 4.0), np.where(dy == 0.0, 0.0, np.nan)).astype(np.float32)
    fcf_adj_dy = dy * np.clip(np.where(d0 > 0.005, fcf_yi / np.maximum(d0, 0.005), 1.0), 0.0, 1.5)
    bs_ret = np.where(mv_ok, np.clip(st["bs_imp_div_yi"] / np.maximum(tmv, 0.1), 0.0, 0.25), np.nan).astype(np.float32)
    div_g = np.where(mv_ok, np.clip((d0 - d1) / np.maximum(d1, 0.005 * np.maximum(tmv, 0.1)), -1.0, 3.0), np.nan).astype(np.float32)

    reg("a4_sfcf17_div_yield_12m", dy, "SFCF_17 12m causal cash dividend yield dat12")
    reg("a4_sfcf18_div_3y_stab", div_3y_stab, "SFCF_18 3-year consecutive cash dividend stability")
    reg("a4_sfcf19_fcf_div_cov", fcf_div_cov, "SFCF_19 FCF dividend coverage ratio")
    reg("a4_sfcf20_fcf_adj_div", fcf_adj_dy, "SFCF_20 FCF-covered real dividend yield")
    reg("a4_sfcf21_div_low_vol", 0.5 * cs_rank_pct(dy, trad) + 0.5 * cs_rank_pct(-vol60, trad), "SFCF_21 dividend + low volatility ballast")
    reg("a4_sfcf22_bs_imp_net_ret", bs_ret, "SFCF_22 balance-sheet implied net capital return")
    reg("a4_sfcf23_div_low_pb", 0.5 * cs_rank_pct(dy, trad) + 0.5 * cs_rank_pct(-np.where(pb > 0, pb, np.nan), trad), "SFCF_23 high dividend + low PB_pit margin")
    reg("a4_sfcf24_div_amt_yoy", div_g, "SFCF_24 cash dividend amount YoY growth")

    # --- Wave 13 SFCF_25..32 (`cninfo_sparse` ONLY, strictly NaN outside 2021H1 & 2025+) ---
    cn_bbc, cn_bbe, cn_bbp = ds["cn_bb_cancel_120"], ds["cn_bb_exec_90"], ds["cn_bb_plan_90"]
    cn_ine, cn_inp = ds["cn_inc_exec_90"], ds["cn_inc_plan_90"]
    cn_red60, cn_red90 = ds["cn_reduce_60"], ds["cn_reduce_90"]
    cn_plg60, cn_div60 = ds["cn_pledge_60"], ds["cn_div_impl_60"]
    fcf_pos = (fcf_yi > 0).astype(np.float32)

    s25 = cn_bbc * fcf_pos * (cn_red60 == 0).astype(np.float32)
    s26 = cn_bbe * fcf_pos * (cn_red60 == 0).astype(np.float32)
    s27_trap = ((cn_bbp > 0) & ((fcf_yi <= 0) | (cn_red60 > 0) | (pos120 > 0.80))).astype(np.float32)
    s28 = ((cn_ine > 0) & (cn_red60 == 0) & (pos120 <= 0.60)).astype(np.float32)
    s29_trap = ((cn_inp > 0) & (cn_ine == 0) & ((cn_red60 > 0) | (cn_plg60 > 0) | ((r60 < -0.25) & (fcf_yi <= 0)))).astype(np.float32)
    s30_trap = cn_red90
    s31 = (s25 + s26 + s28) - (s30_trap + s27_trap + s29_trap)
    s32 = ((cn_div60 > 0) & (fcf_yi >= d0)).astype(np.float32)

    for nm_c, mat_c, dc_c in [
        ("a4_sfcf25_bb_cancel_120", s25, "SFCF_25 true buyback-cancel 120d (cninfo_sparse)"),
        ("a4_sfcf26_bb_exec_90", s26, "SFCF_26 true buyback-exec 90d (cninfo_sparse)"),
        ("a4_sfcf27_no_hype_bb_plan_90", np.where(np.isfinite(cn_bbp), -s27_trap, np.nan), "SFCF_27 safety vs hype buyback plan (cninfo_sparse)"),
        ("a4_sfcf28_inc_exec_low_90", np.where(np.isfinite(cn_ine), s28, np.nan), "SFCF_28 true insider buy at low pos (cninfo_sparse)"),
        ("a4_sfcf29_no_hype_inc_plan_90", np.where(np.isfinite(cn_inp), -s29_trap, np.nan), "SFCF_29 safety vs hype insider plan (cninfo_sparse)"),
        ("a4_sfcf30_no_reduce_90", -s30_trap, "SFCF_30 safety vs major shareholder reduction (cninfo_sparse)"),
        ("a4_sfcf31_net_sh_ret_score", s31, "SFCF_31 net true-vs-hype shareholder action score (cninfo_sparse)"),
        ("a4_sfcf32_div_impl_fcf_cov", np.where(np.isfinite(cn_div60), s32, np.nan), "SFCF_32 dividend impl notice + FCF cover (cninfo_sparse)"),
    ]:
        reg(nm_c, mat_c, dc_c, "continuous", "cninfo_sparse")

    # --- Wave 13 SFCF_33..40 (8 full 10Y) ---
    inv_pe = np.where(pe > 0, 1.0 / np.maximum(pe, 1.0), np.nan).astype(np.float32)
    reg("a4_sfcf33_low_pe_fcf_dual", 0.5 * cs_rank_pct(fcf_ev, trad) + 0.5 * cs_rank_pct(inv_pe, trad), "SFCF_33 earnings yield + FCF/EV dual core")
    reg("a4_sfcf34_fcf_plus_div_yield", 0.5 * cs_rank_pct(fcf_ev, trad) + 0.5 * cs_rank_pct(dy, trad), "SFCF_34 FCF/EV + cash dividend dual yield")
    reg("a4_sfcf35_ind_tight_fcf_cow", 0.5 * cs_rank_pct(1.0 - s2_cx_pct, trad) + 0.5 * cs_rank_pct(fcf_ev, trad), "SFCF_35 SW2 supply trough + FCF/EV")
    reg("a4_sfcf36_div_low_vol_low_dd", (cs_rank_pct(-vol60, trad) + cs_rank_pct(-mdd120, trad) + cs_rank_pct(dy, trad)) / 3.0, "SFCF_36 dividend + low vol + low DD shield")
    reg("a4_sfcf37_ocf_ncash_roic", (cs_rank_pct(ocf_np, trad) + cs_rank_pct(ncash_mv, trad) + cs_rank_pct(roic_sw, trad)) / 3.0, "SFCF_37 OCF/NI + net cash + ROIC sweet")
    reg("a4_sfcf38_anti_trap_floor", 0.35 * cs_rank_pct(fcf_ev, trad) + 0.25 * cs_rank_pct(gmq_y, trad) + 0.20 * cs_rank_pct(rqy, trad) + 0.20 * cs_rank_pct(fcf_div_cov, trad), "SFCF_38 anti-value-trap fundamental floor")
    reg("a4_sfcf39_ind_clear_moat", 0.35 * cs_rank_pct(s2_sh_yoy, trad) + 0.35 * cs_rank_pct(gmq_y, trad) + 0.30 * cs_rank_pct(-s2_cx_yoy, trad), "SFCF_39 industry clearing leader share + GM moat")
    sf40 = (cs_rank_pct(1.0 - s2_cx_pct, trad) + sf16 + cs_rank_pct(fcf_adj_dy, trad) + cs_rank_pct(-vol60, trad)) / 4.0
    reg("a4_sfcf40_all_weather_ballast", sf40, "SFCF_40 all-weather non-tech ballast total score")

    # --- Block 2: Additional 56 Original SW3 Supply, Post-CapEx Harvesting & Cash Moat Factors ---
    reg("a4_sw3_scarcity_inv_cnt", 1.0 / np.maximum(s3_cnt, 1.0), "S3_D6_03 SW3 niche scarcity inverse peer count")
    reg("a4_sw3_capex_yoy_neg", -s3_cx_yoy, "SW3 sub-industry CapEx YoY contraction")
    reg("a4_sw3_cip_yoy_neg", -s3_cp_yoy, "SW3 sub-industry CIP YoY contraction")
    reg("a4_sw3_rev_share", np.clip(s3_sh_now, 0.0, 1.0), "SW3 niche revenue dominance share")
    reg("a4_sw3_rev_share_yoy", s3_sh_yoy, "SW3 leader revenue share YoY expansion")
    reg("a4_sw2_rev_share", np.clip(s2_sh_now, 0.0, 1.0), "SW2 industry revenue dominance share")
    reg("a4_sw3_tight_x_share_up", cs_rank_pct(-s3_cx_yoy, trad) * np.clip(s3_sh_yoy, -0.3, 0.6), "SW3 tight supply x share expansion")
    reg("a4_sw3_tight_x_gm_up", cs_rank_pct(-s3_cp_yoy, trad) * np.clip(gmq_y, -0.15, 0.20), "SW3 CIP contraction x stock GM gain")
    reg("a4_sw2_gp_minus_capex_spread", np.clip(m2(ds["sw2_gp_med"]) - s2_cx_yoy, -1.5, 2.5), "SW2 GP growth minus CapEx growth tightness spread")
    reg("a4_sw3_capex_vs_stock_gm", cs_rank_pct(-s3_cx_yoy, trad) * cs_rank_pct(st["gm_q_qoq"], trad), "SW3 CapEx contraction x stock GM inflection")
    reg("a4_sw2_rk_capex_disc", within_sw_rank_pct(-st["cap_fa_yoy"], sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 CapEx self-discipline rank")
    reg("a4_sw2_rk_roic_sweet", within_sw_rank_pct(roic_sw, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 ROIC sweet-spot rank")
    reg("a4_sw2_rk_fcf_ev", within_sw_rank_pct(fcf_ev, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 FCF/EV rank")
    reg("a4_sw2_rk_dy", within_sw_rank_pct(dy, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 cash dividend yield rank")
    reg("a4_sw3_rk_fcf_ev", within_sw_rank_pct(fcf_ev, sw3, trad, unk_id=unk3, min_peers=2), "Intra-SW3 FCF/EV rank")
    reg("a4_sw3_rk_roic", within_sw_rank_pct(roic, sw3, trad, unk_id=unk3, min_peers=2), "Intra-SW3 absolute ROIC rank")

    fcf_mv = np.where(mv_ok, np.clip(fcf_yi / np.maximum(tmv, 0.1), -0.5, 0.5), np.nan).astype(np.float32)
    gp_ev = np.clip(gp_yi / np.maximum(ev, 1.0), -0.3, 0.8).astype(np.float32)
    ocf_ev = np.clip(ocf_yi / np.maximum(ev, 1.0), -0.4, 0.6).astype(np.float32)
    reg("a4_fcf_to_mv", fcf_mv, "FCF_TTM / Total MV yield")
    reg("a4_fcf_to_rev", st["fcf_rt"], "FCF_TTM / Revenue_TTM margin")
    reg("a4_fcf_margin_yoy", np.clip(st["fcf_rt_yoy"], -0.3, 0.4), "FCF margin YoY expansion")
    reg("a4_gp_to_ev", gp_ev, "Novy-Marx Gross Profit TTM / EV")
    reg("a4_ocf_to_ev", ocf_ev, "Operating Cash Flow TTM / EV")
    reg("a4_ebit_proxy_to_ev", np.where(np.isfinite(roic) & np.isfinite(ev), np.clip(gp_ev - np.nan_to_num(st["opex_rq"], nan=0.15) * (rev_yi / np.maximum(ev, 1.0)), -0.3, 0.5), np.nan), "EBIT_proxy / EV yield")
    reg("a4_capex_to_gp_neg", np.where(gp_yi > 0.1, -np.clip(cap_yi / np.maximum(gp_yi, 0.1), 0.0, 2.0), np.nan), "Low CapEx burden per unit Gross Profit")
    reg("a4_post_capex_harvest", ((st["cap_fa_yoy"] < -0.05) & (st["gp_t_yoy"] > 0.10)).astype(np.float32) * np.clip(fcf_ev * 10.0, 0.0, 3.0), "Post-CapEx harvesting inflection (CapEx down + GP up)")
    reg("a4_ocf_minus_capex_rev_gap", np.clip(st["ocf_rt"] - st["cap_rt"], -0.4, 0.6), "OCF/Rev minus CapEx/Rev cash surplus margin")
    reg("a4_capex_self_fund_ratio", np.where(cap_yi > 0.01, np.clip(ocf_yi / np.maximum(cap_yi, 0.01), -2.0, 8.0), np.where(ocf_yi > 0, 8.0, 0.0)), "OCF self-funding ratio over CapEx")
    reg("a4_net_cash_to_ev", np.clip(ncash_yi / np.maximum(ev, 1.0), -2.0, 1.0), "Net Cash / EV valuation cushion")
    reg("a4_low_debt_high_fcf", cs_rank_pct(ncash_mv, trad) * cs_rank_pct(fcf_ev, trad), "Fortress balance sheet x FCF/EV")
    wc_pow = np.clip(st["cl_rq"] - st["ar_rq"] - st["inv_to_rev"] if "inv_to_rev" in st else st["cl_rq"] - st["ar_rq"], -3.0, 2.0)
    reg("a4_wc_opm_cash_power", wc_pow, "Upstream/downstream negative working-cap float power")
    reg("a4_wc_eff_yoy_gain", np.clip(st["cl_rq_yoy"] - st["ar_rq_yoy"] - st["inv_rq_yoy"], -1.5, 1.5), "Working capital YoY efficiency liberation")
    reg("a4_fcf_roic_joint", cs_rank_pct(fcf_ev, trad) * cs_rank_pct(roic, trad), "High FCF yield x high ROIC quality")
    reg("a4_asset_light_compounder", np.where(np.isfinite(st["gm_q"]) & np.isfinite(st["cap_rt"]), np.clip((st["gm_q"] * np.clip(st["aturn_yoy"] + 0.8, 0.2, 2.0)) / np.maximum(st["cap_rt"], 0.03), -2.0, 15.0), np.nan), "Asset-light gross-margin compounding efficiency")
    reg("a4_sustainable_div_cap", np.fmin(np.nan_to_num(dy, nan=0.0), np.maximum(np.nan_to_num(fcf_mv, nan=0.0), 0.0)), "FCF-backed sustainable dividend floor min(DY, FCF/MV)")
    reg("a4_total_sh_yield_fcf_bs", np.clip(np.nan_to_num(dy, nan=0.0) + np.nan_to_num(bs_ret, nan=0.0), 0.0, 0.30), "Cash dividend + balance-sheet net return yield")
    reg("a4_fcf_minus_div_surplus", fcf_mv - np.nan_to_num(dy, nan=0.0), "Excess FCF yield above cash dividend payout")

    dy_clean = np.where((np.nan_to_num(st["gm_q_qoq"], nan=0.0) >= -0.02) & (np.nan_to_num(rqy, nan=0.0) >= -0.15), dy, -0.02)
    reg("a4_div_clean_non_cyc_peak", dy_clean, "Dividend yield excluding shrinking margin/sales traps")
    reg("a4_div_growth_yoy_clean", np.where(div_3y_stab >= 2.0, div_g, 0.0), "Consistent 3Y+ dividend payer YoY payout growth")
    reg("a4_div_3y_stab_x_gm", div_3y_stab * np.clip(st["gm_q"], 0.0, 0.8), "3Y dividend continuity x gross margin moat")
    reg("a4_ev_gp_low_vol_ballast", 0.5 * cs_rank_pct(gp_ev, trad) + 0.5 * cs_rank_pct(-vol60, trad), "GP/EV quality x low-vol ballast")
    reg("a4_sw2_rk_dy_x_fcf", within_sw_rank_pct(fcf_adj_dy, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 FCF-adjusted dividend yield rank")
    reg("a4_sw2_rk_wc_neg", within_sw_rank_pct(wc_pow, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 negative working capital float rank")
    reg("a4_sw2_rk_net_cash", within_sw_rank_pct(ncash_mv, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 net cash / MV rank")
    reg("a4_sw2_rk_ocf_ev", within_sw_rank_pct(ocf_ev, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 OCF/EV rank")
    reg("a4_sw2_rk_gp_ev", within_sw_rank_pct(gp_ev, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 Gross Profit/EV rank")
    reg("a4_roic_x_gm_moat", np.clip(roic, -0.2, 0.8) * np.clip(st["gm_q"], 0.0, 0.8), "ROIC x Gross Margin structural moat")
    reg("a4_low_vol_fcf_ev", 0.6 * cs_rank_pct(fcf_ev, trad) + 0.4 * cs_rank_pct(-vol60, trad), "Low-vol FCF/EV compounder")
    reg("a4_low_dd120_high_fcf", 0.5 * cs_rank_pct(fcf_ev, trad) + 0.5 * cs_rank_pct(-mdd120, trad), "Low 120d drawdown + high FCF/EV")
    reg("a4_sw2_supply_tight_x_roic", cs_rank_pct(1.0 - s2_cx_pct, trad) * cs_rank_pct(roic_sw, trad), "SW2 supply trough x ROIC sweet spot")
    reg("a4_sw2_supply_tight_x_gp", cs_rank_pct(1.0 - s2_cx_pct, trad) * cs_rank_pct(gp_ev, trad), "SW2 supply trough x GP/EV profitability")
    clean_bs = (cs_rank_pct(ncash_mv, trad) + cs_rank_pct(ocf_np, trad) + cs_rank_pct(-st["gw_to_eq"], trad) + cs_rank_pct(-st["ar_rq"], trad)) / 4.0
    reg("a4_clean_balance_sheet_score", clean_bs, "Clean balance sheet (low GW, low AR, net cash, OCF)")
    reg("a4_div_reinvest_compound", np.nan_to_num(dy, nan=0.0) + np.clip(st["roe_t"] * (1.0 - np.clip(np.nan_to_num(dy, nan=0.0) * np.where(pe > 0, pe, 15.0), 0.0, 1.0)), -0.2, 0.4), "Total return: dividend yield + retained ROE compounding")
    reg("a4_ballast_vs_overcapex", cs_rank_pct(fcf_ev, trad) - cs_rank_pct(st["cap_rt"], trad), "FCF/EV harvesting minus capital intensity")
    reg("a4_sw2_share_gainer_fcf_pos", np.where(fcf_yi > 0, np.clip(s2_sh_yoy, -0.3, 0.8), -0.3), "FCF-positive SW2 market-share gainer")
    reg("a4_grand_moat_composite", 0.30 * sf40 + 0.25 * cs_rank_pct(gp_ev, trad) + 0.25 * clean_bs + 0.20 * cs_rank_pct(s3_sh_yoy, trad), "A4 Grand Supply-FCF-Moat composite")


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--deps-dir", required=True)
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=("slice", "cache_selected"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    ds = DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2)
    out_idx = ds["out_idx"]
    keep_names = set(json.loads(Path(args.keep_json).read_text(encoding="utf-8"))) if args.keep_json else None
    cutoff_tag = "trunc2024" if args.cutoff == "2024-12-31" else ("full" if not args.cutoff else args.cutoff.replace("-", ""))
    fc = FactorCollector(args.mode, Path(args.out_dir), out_idx if args.mode == "slice" else None, keep_names, cutoff_tag)

    st = _get_stmt_cols(ds)
    run_a3(ds, fc, st)
    st.clear()
    gc.collect()
    st = _get_stmt_cols(ds)
    run_a4(ds, fc, st)
    st.clear()
    del st
    gc.collect()

    if args.mode == "slice":
        (Path(args.out_dir) / f"_manifest_part2_{cutoff_tag}.json").write_text(json.dumps(fc.registry, ensure_ascii=False, indent=2), encoding="utf-8")
    rss = check_mem("Part2_A3_A4_complete")
    print(f"[Part2 DONE] A3+A4 emitted {len(fc.registry)} factors in {time.time()-t0:.1f}s | RSS={rss:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
