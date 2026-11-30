#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part1_a1_a2.py
Generates Domains A1 & A2 (`~208` independent PIT factors) from the shared `deps_dir`:
  - `A1_Tenbagger_Inflection` (112 factors): Wave 8 single-quarter Rev/GM/OpEx/CL/Prepay/InvScissors/OCF/Preannounce/MAINOP + intra-SW2/SW3 inflections
  - `A2_InvertedU_Fundamental_Sweet` (96 factors): Strictly IS (`<= 2023-12-31`) calibrated inverted-U bell/sweet_zone transforms + Wave 8 explicit physical sweet-spot distance factors.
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
    W2A_DIR,
    DiskArrayStore,
    FactorCollector,
    LazyPtrCols,
    apply_bell_transform,
    check_mem,
    cs_rank_pct,
    fit_is_inverted_u,
    load_grid_context,
    within_sw_rank_pct,
)


def _tent(x: np.ndarray, lo: float, mid: float, hi: float, tail_lo: float | None = None, tail_hi: float | None = None) -> np.ndarray:
    """Asymmetric inverted-U physical sweet-spot score: +1 at mid, 0 at [lo, hi], <0 outside down to -1."""
    tl = (lo - (mid - lo)) if tail_lo is None else tail_lo
    th = (hi + (hi - mid)) if tail_hi is None else tail_hi
    out = np.full_like(x, np.nan, dtype=np.float32)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    xv = x[fin].astype(np.float64)
    val = np.where(
        xv <= mid,
        np.where(xv >= lo, (xv - lo) / max(mid - lo, 1e-6), np.maximum(-1.0, (xv - lo) / max(lo - tl, 1e-6))),
        np.where(xv <= hi, (hi - xv) / max(hi - mid, 1e-6), np.maximum(-1.0, (hi - xv) / max(th - hi, 1e-6))),
    )
    out[fin] = np.clip(val, -1.0, 1.0).astype(np.float32)
    return out


def _get_stmt_cols(ds: DiskArrayStore):
    return LazyPtrCols(ds, "stmt", max_items=4)


def _get_fp_cols(ds: DiskArrayStore):
    return LazyPtrCols(ds, "fp", max_items=2)


def _get_mo_cols(ds: DiskArrayStore):
    return LazyPtrCols(ds, "mo", max_items=2)


def run_a1(ds: DiskArrayStore, fc: FactorCollector) -> dict[str, np.ndarray]:
    """Emit all 112 `A1_Tenbagger_Inflection` factors and return core intermediates for A2 reuse."""
    D = "A1_Tenbagger_Inflection"
    trad = ds["trad_e"]
    sw2 = ds["sw2_e"]
    sw3 = ds["sw3_e"]
    voc = ds["vocab"]
    unk2, unk3 = voc["unk2"], voc["unk3"]
    M, N = trad.shape

    st = _get_stmt_cols(ds)
    fp = _get_fp_cols(ds)
    mo = _get_mo_cols(ds)

    def reg(name, mat, desc="", gran="continuous", era="10y_full"):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        fc.add(name, D, arr, desc, gran, era)
        return arr

    # 1. Single-Q Revenue & Margin Inflections (24)
    rqy = np.clip(st["rev_q_yoy"], -0.5, 2.5).astype(np.float32)
    rqq = np.clip(st["rev_q_qoq"], -0.5, 1.5).astype(np.float32)
    rqa = np.clip(st["rev_q_accel"], -1.5, 2.0).astype(np.float32)
    gmq = st["gm_q"]
    gmq_q = np.clip(st["gm_q_qoq"], -0.3, 0.3).astype(np.float32)
    gmq_y = np.clip(st["gm_q_yoy"], -0.3, 0.3).astype(np.float32)
    gm_pq = st["gm_prev_qoq"]
    gpqy = np.clip(st["gp_q_yoy"], -0.5, 3.0).astype(np.float32)

    reg("a1_rev_q_yoy", rqy, "S3F_D1_04 single-Q revenue YoY")
    reg("a1_rev_q_qoq", rqq, "S3F_D1_03 single-Q revenue QoQ")
    reg("a1_rev_q_accel", rqa, "Single-Q revenue YoY acceleration")
    reg("a1_rev_q_accel10_g15", np.where(np.isfinite(rqa) & np.isfinite(rqy), ((rqa >= 0.10) & (rqy >= 0.15)).astype(np.float32), np.nan), "S3F_D1_02 rev accel>=10pp & YoY>=15%", "binary")
    reg("a1_rev_4q_hi", st["rev_4q_hi"], "S3F_D1_09 single-Q rev 4Q high breakout", "binary")
    reg("a1_rev_ttm_yoy", np.clip(st["rev_t_yoy"], -0.5, 2.5), "TTM revenue YoY")
    reg("a1_ystz_quick", np.clip(fp["YSTZ"] / 100.0, -0.5, 3.0), "Quick report rev YoY YSTZ")
    reg("a1_yshz_quick", np.clip(fp["YSHZ"] / 100.0, -0.5, 2.0), "Quick report rev QoQ YSHZ")
    reg("a1_gm_q", gmq, "Single-Q gross margin")
    reg("a1_gm_q_qoq", gmq_q, "Single-Q GM QoQ delta (S3NW_25)")
    reg("a1_gm_q_yoy", gmq_y, "Single-Q GM YoY delta")
    reg("a1_gm_q_inflect150", np.where(np.isfinite(gmq_q), (gmq_q >= 0.015).astype(np.float32), np.nan), "S3F_D1_01 GM QoQ >= +150bps", "binary")
    reg("a1_gm_first_pos_turn", np.where(np.isfinite(gmq_q) & np.isfinite(gm_pq), ((gm_pq <= 0.0) & (gmq_q >= 0.02)).astype(np.float32), np.nan), "S3F_D1_05 first GM turn >= +200bps", "binary")
    reg("a1_gm_consec_2q", np.where(np.isfinite(gmq_q) & np.isfinite(gm_pq), ((gmq_q > 0.005) & (gm_pq > 0.005)).astype(np.float32), np.nan), "S3F_D1_06 2Q consec GM expansion", "binary")
    reg("a1_gm_dual_yoy_qoq", np.where(np.isfinite(gmq_q) & np.isfinite(gmq_y), ((gmq_q >= 0.01) & (gmq_y >= 0.01)).astype(np.float32), np.nan), "S3F_D1_10 dual YoY & QoQ GM expansion", "binary")
    reg("a1_gm_above_4q_mean", np.clip(st["gm_above_4q"], -0.3, 0.3), "S3NW_26 GM breakout above trailing 4Q mean")
    reg("a1_gp_q_yoy", gpqy, "S3F_D1_07 single-Q gross profit dollar YoY")
    reg("a1_gp_ttm_yoy", np.clip(st["gp_t_yoy"], -0.5, 3.0), "TTM gross profit dollar YoY")
    reg("a1_opm_q", st["opm_q"], "Single-Q operating margin")
    reg("a1_opm_q_qoq", np.clip(st["opm_qoq"], -0.4, 0.4), "Single-Q operating margin QoQ delta")
    reg("a1_opm_q_yoy", np.clip(st["opm_yoy"], -0.4, 0.4), "Single-Q operating margin YoY delta")
    reg("a1_gm_q_seq_norm", gmq_q / np.maximum(np.abs(gmq), 0.08), "Normalized GM QoQ relative jump")
    reg("a1_rev_q_yoy_x_gm_qoq", np.clip(rqy, -0.3, 1.5) * np.clip(gmq_q, -0.1, 0.15) * 10.0, "Top-line growth x GM expansion flywheel")
    reg("a1_xsmll_quick", np.clip(fp["XSMLL"] / 100.0, -0.5, 1.0), "Quick report gross margin XSMLL")

    # 2. Deduct NP & Quick-Report Acceleration (14)
    dqy = np.clip(st["dnp_q_yoy"], -1.0, 5.0).astype(np.float32)
    dqq = np.clip(st["dnp_q_qoq"], -0.8, 3.0).astype(np.float32)
    dqa = np.clip(st["dnp_q_accel"], -3.0, 5.0).astype(np.float32)
    sjlhz = np.clip(fp["SJLHZ"] / 100.0, -0.5, 2.0)

    reg("a1_dnp_q_yoy", dqy, "Single-Q recurring deduct NP YoY")
    reg("a1_dnp_q_qoq", dqq, "S3F_D1_08 single-Q deduct NP QoQ")
    reg("a1_dnp_q_accel", dqa, "Single-Q deduct NP YoY acceleration")
    reg("a1_dnp_ttm_yoy", np.clip(st["dnp_t_yoy"], -1.0, 5.0), "TTM deduct NP YoY")
    reg("a1_np_q_yoy", np.clip(st["np_q_yoy"], -1.0, 5.0), "Single-Q parent NP YoY")
    reg("a1_deduct_np_ratio_q", st["ded_rq"], "Single-Q deduct NP / parent NP ratio")
    reg("a1_deduct_np_purity_85", np.where(np.isfinite(st["ded_rt"]) & np.isfinite(st["np_t_yi"]), ((st["ded_rt"] >= 0.85) & (st["np_t_yi"] > 0)).astype(np.float32), np.nan), "S3F_D3_06 core profit purity >=85%", "binary")
    reg("a1_sjltz_quick", np.clip(fp["SJLTZ"] / 100.0, -1.0, 5.0), "Quick report NP YoY SJLTZ")
    reg("a1_sjlhz_quick", sjlhz, "Quick report NP QoQ SJLHZ")
    reg("a1_sjlhz_runrate_ann", (1.0 + np.clip(sjlhz, -0.30, 0.80)) ** 2 - 1.0, "G3 sequential annualized run-rate from SJLHZ")
    reg("a1_dnp_vs_rev_yoy_spread", np.clip(dqy - rqy, -2.0, 3.0), "Deduct NP YoY minus Rev YoY operating leverage")
    reg("a1_dnp_accel_pos_gate", np.where(np.isfinite(dqa) & np.isfinite(dqy), ((dqa >= 0.15) & (dqy >= 0.20)).astype(np.float32), np.nan), "Deduct NP accel>=15pp & YoY>=20%", "binary")
    reg("a1_core_profit_turnaround", np.where(np.isfinite(dqy) & np.isfinite(st["ded_rq"]) & np.isfinite(rqy), ((dqy > 0.30) & (st["ded_rq"] >= 0.80) & (rqy > 0.10)).astype(np.float32), np.nan), "Core recurring profit & sales inflection", "binary")
    reg("a1_gp_minus_opex_turn", np.clip(gpqy, -0.5, 2.0) * np.where(np.isfinite(st["opex_yoy"]) & (st["opex_yoy"] < 0), 1.0 - np.clip(st["opex_yoy"], -0.15, 0.0) * 5.0, 0.3), "GP growth amplified by OpEx compression")

    # 3. Inventory, Order Backlog, Prepayment & CIP Physics (22)
    nisc = np.clip(st["neg_inv_sc"], -1.0, 1.0).astype(np.float32)
    invy = st["inv_yoy"]
    clq = np.clip(st["cl_qoq"], -0.8, 3.0).astype(np.float32)
    cly = np.clip(st["cl_yoy"], -0.8, 4.0).astype(np.float32)
    ocf_ni_t = np.clip(st["ocf_ni_t"], -1.0, 4.0).astype(np.float32)
    opx_q = st["opex_qoq"]
    opx_y = st["opex_yoy"]
    r120 = ds["r120_e"]

    reg("a1_neg_inv_scissors", nisc, "S3F_D2_03 rev_q_yoy - inv_yoy clean scissors")
    reg("a1_active_restock_gm_hold", np.where(np.isfinite(invy) & np.isfinite(nisc) & np.isfinite(gmq_q), ((invy > 0.15) & (nisc >= -0.05) & (gmq_q >= 0.0)).astype(np.float32), np.nan), "S3F_D2_04 active restock with margin hold", "binary")
    reg("a1_inv_cq_yoy_comp", np.clip(-st["inv_cq_yoy"], -1.5, 1.5), "S3F_D2_09 inventory days-on-cost compression")
    reg("a1_inv_rq_yoy_comp", np.clip(-st["inv_rq_yoy"], -1.5, 1.5), "Inventory-to-revenue YoY compression")
    reg("a1_cl_qoq", clq, "Contract liabilities QoQ growth")
    reg("a1_cl_yoy", cly, "Contract liabilities YoY growth")
    reg("a1_cl_accel", np.clip(st["cl_accel"], -2.0, 3.0), "Contract liabilities QoQ acceleration")
    reg("a1_cl_pulse20", np.where(np.isfinite(clq), (clq >= 0.20).astype(np.float32), np.nan), "S3F_D2_01 contract liab QoQ >= 20%", "binary")
    reg("a1_cl_x_rev_confirm", np.where(np.isfinite(clq) & np.isfinite(rqy), ((clq >= 0.20) & (rqy >= 0.15)).astype(np.float32), np.nan), "S3F_D2_02 backlog surge + rev YoY>=15%", "binary")
    reg("a1_cl_to_rev_q", np.clip(st["cl_rq"], 0.0, 3.0), "S3F_D2_05 order backlog coverage ratio")
    reg("a1_cl_to_rev_yoy", np.clip(st["cl_rq_yoy"], -0.5, 1.0), "S3NW_29 contract liab/rev YoY change")
    reg("a1_cl_to_rev_qoq", np.clip(st["cl_rq_qoq"], -0.5, 1.0), "Contract liab/rev QoQ change")
    reg("a1_prep_to_cost_qoq", np.clip(st["prep_cq_qoq"], -0.4, 0.6), "Prepayment-to-COGS QoQ delta")
    reg("a1_prep_to_rev_yoy", np.clip(st["prep_rq_yoy"], -0.3, 0.5), "S3_D4_03 prepayment/rev YoY supply lock-in")
    reg("a1_prep_surge_confirm", np.where(np.isfinite(st["prep_cq_qoq"]) & np.isfinite(rqy), ((st["prep_cq_qoq"] >= 0.05) & (rqy >= 0.15)).astype(np.float32), np.nan), "S3F_D2_08 upstream prepayment surge", "binary")
    reg("a1_ar_vs_rev_clean", np.clip(rqy - st["ar_yoy"], -1.5, 1.5), "Receivables vs revenue negative scissors")
    reg("a1_ar_rq_comp", np.clip(-st["ar_rq_yoy"], -1.0, 1.0), "AR/Revenue YoY collection improvement")
    reg("a1_ar_clean_gate", np.where(np.isfinite(st["ar_yoy"]) & np.isfinite(rqy), ((st["ar_yoy"] - rqy) <= 0.05).astype(np.float32), np.nan), "S3F_D3_07 AR discipline gate", "binary")
    reg("a1_cip_to_fa", st["cip_fa"], "CIP to Fixed Assets ratio")
    reg("a1_cip_to_fa_yoy", np.clip(st["cip_fa_yoy"], -1.0, 2.0), "S3NW_30 CIP/FA YoY expansion")
    reg("a1_cip_gm_cl_backed", np.where(np.isfinite(st["cip_fa_yoy"]) & np.isfinite(gmq_q) & np.isfinite(clq), np.where((st["cip_fa_yoy"] >= 0.08) & (gmq_q > 0) & (clq > 0), np.clip(st["cip_fa_yoy"], 0.0, 2.0), 0.0), np.nan), "S3F_D2_07 order+GM backed CIP build")
    reg("a1_early_capex_low_pos", np.where(np.isfinite(st["cap_rt_yoy"]) & np.isfinite(r120), ((st["cap_rt_yoy"] >= 0.05) & (r120 < 0.15)).astype(np.float32), np.nan), "S3F_D2_06 early CapEx build before surge", "binary")

    # 4. OpEx Leverage, R&D, Cash Quality & ROE Momentum (16)
    reg("a1_opex_ratio_q_neg", -st["opex_rq"], "Lower single-Q OpEx ratio")
    reg("a1_opex_yoy_comp", np.clip(-opx_y, -0.20, 0.20), "S3F_D3_02 OpEx ratio YoY compression")
    reg("a1_opex_qoq_comp", np.clip(-opx_q, -0.20, 0.20), "OpEx ratio QoQ compression")
    reg("a1_op_leverage_ign", np.where(np.isfinite(opx_q) & np.isfinite(gmq_q), ((opx_q <= -0.01) & (gmq_q >= 0.01)).astype(np.float32), np.nan), "S3F_D3_01 OpEx drop + GM turn ignition", "binary")
    reg("a1_sale_exp_comp", np.where(np.isfinite(st["sale_yoy"]) & np.isfinite(rqy), np.where(rqy >= 0.10, np.clip(-st["sale_yoy"], -0.15, 0.15), -0.05), np.nan), "S3F_D3_08 sales expense efficiency")
    reg("a1_mgmt_exp_comp", np.clip(-st["mgmt_yoy"], -0.15, 0.15), "Management expense ratio compression")
    reg("a1_rd_ratio_q", st["rd_rq"], "Single-Q R&D intensity (NaN pre-2018Q3)")
    reg("a1_rd_yoy_chg", np.clip(st["rd_yoy"], -0.15, 0.15), "Single-Q R&D intensity YoY delta")
    reg("a1_rd_x_ocf_gate", np.where(np.isfinite(st["rd_rq"]) & np.isfinite(ocf_ni_t), ((st["rd_rq"] >= 0.06) & (ocf_ni_t >= 0.60)).astype(np.float32), np.nan), "S3F_D3_03 R&D>=6% backed by OCF", "binary")
    reg("a1_rd_x_gm_expand", np.where(np.isfinite(st["rd_rq"]) & np.isfinite(gmq_y) & np.isfinite(st["cap_rq"]), ((st["rd_rq"] >= 0.04) & (gmq_y >= 0.02) & (st["cap_rq"] >= 0.06)).astype(np.float32), np.nan), "S3_D6_07 R&D moat + GM YoY>=2pp", "binary")
    reg("a1_ocf_to_ni_q", np.clip(st["ocf_ni_q"], -1.0, 4.0), "Single-Q OCF/NI cash conversion")
    reg("a1_ocf_to_ni_ttm", ocf_ni_t, "S3F_D3_04 TTM OCF/NI quality anchor")
    reg("a1_fcf_to_rev_chg", np.clip(st["fcf_rt_yoy"], -0.30, 0.40), "S3F_D3_05 FCF/Rev TTM YoY inflection")
    reg("a1_net_cash_to_liab", np.clip(st["net_cash_to_liab"], 0.0, 2.0), "S3F_D3_09 Cash/Liabilities buffer")
    reg("a1_roe_ttm_yoy_chg", np.clip(st["roe_t_yoy"], -0.30, 0.30), "S3F_D3_10 ROE TTM YoY improvement")
    reg("a1_aturn_roa_dupont", np.clip(st["aturn_yoy"], -0.5, 0.5) + np.clip(st["roa_t_yoy"], -0.2, 0.2) * 3.0, "DuPont asset turnover + ROA inflection")

    # 5. Earnings Preannouncements & MidRun Fundamental Health (14)
    p_amp = ds["pre_amp"] / np.float32(100.0)
    p_pos, p_neg, p_dec = ds["pre_pos"], ds["pre_neg"], ds["pre_decel"]
    p_imp_ep = np.where((ds["tmv_e"] > 0) & np.isfinite(ds["pre_imp_np"]), np.clip(ds["pre_imp_np"] / (ds["tmv_e"] * np.float32(1e8)), -0.3, 0.3), np.nan).astype(np.float32)

    reg("a1_pre_amp_mid_90d", p_amp, "S3F_D4_02 preannounce amp midpoint 90d")
    reg("a1_pre_pos_surprise_50", np.where(np.isfinite(p_amp) & (p_pos > 0.5) & (p_amp >= 0.50), p_amp, np.where(p_pos > 0.5, 0.1, 0.0)), "S3F_D4_01 positive preannounce beat >=50%")
    reg("a1_pre_lvezeng", ds["pre_lve"], "S3F_D4_03 steady beat LveZeng", "binary")
    reg("a1_pre_niukui", ds["pre_niu"], "S3F_D4_04 turnaround Niukui", "binary")
    reg("a1_pre_accel_vs_stmt", np.clip(p_amp - np.clip(st["np_q_yoy"], -1.0, 3.0), -2.0, 3.0), "S3F_D4_05 preannounce beat vs prior NP YoY")
    reg("a1_pre_narrow_high_conf", ds["pre_narrow"], "S3F_D4_10 narrow-range >=30% preannounce", "binary")
    reg("a1_pre_fresh_decay", ds["pre_fresh"], "Exponential decay preannounce surprise pulse")
    reg("a1_pre_tightness", ds["pre_tight"], "Preannounce guidance tightness precision")
    reg("a1_pre_anti_decel_health", np.where((p_neg > 0.5) | (p_dec < -15.0), -1.0, 0.5 * p_pos + np.clip(np.nan_to_num(p_imp_ep, nan=0.0) * 5.0, 0.0, 0.5)), "Anti-decel/miss preannounce health score")
    reg("a1_midrun_no_inv_crack", np.where(np.isfinite(nisc), np.where(nisc >= -0.20, 1.0, -1.0), np.nan), "S3F_D6_02 inverse inventory glut crack shield")
    reg("a1_midrun_no_gm_crack", np.where(np.isfinite(gmq_q), np.where(gmq_q >= -0.015, 1.0, -1.0), np.nan), "S3F_D6_03 inverse GM collapse crack shield")
    reg("a1_midrun_no_backlog_drop", np.where(np.isfinite(clq), np.where(clq >= -0.20, 1.0, -1.0), np.nan), "S3F_D6_08 inverse backlog drop shield")
    mid_clean = (
        np.nan_to_num((gmq_q >= -0.01).astype(np.float32), nan=0.5)
        + np.nan_to_num((nisc >= -0.15).astype(np.float32), nan=0.5)
        + np.nan_to_num((ocf_ni_t >= 0.40).astype(np.float32), nan=0.5)
        + (1.0 - p_neg) - np.nan_to_num((p_dec < -15.0).astype(np.float32), nan=0.0)
    ) / np.float32(4.0)
    reg("a1_midrun_clean_hold_score", mid_clean, "S3F_D6_10 mid-run fundamental hold cleanliness")
    rk_a1_comp = (
        cs_rank_pct(nisc, trad) + cs_rank_pct(gmq_q, trad) + cs_rank_pct(rqa, trad)
        + cs_rank_pct(clq, trad) + cs_rank_pct(-opx_q, trad)
    ) / np.float32(5.0)
    reg("a1_w8_tri_inflection_cont", rk_a1_comp, "5-pillar continuous fundamental inflection rank")

    # 6. MAINOP_PRODUCT_PIT (8 factors, 2021_plus_only)
    dates_out = ds["ctx_info"]["dates_out"]
    pre21_mask = np.array([d < "2021-01-01" for d in dates_out], dtype=bool)
    def reg_mo(nm, mat, dsc):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        if pre21_mask.any():
            arr[pre21_mask] = np.nan
        fc.add(nm, D, arr, dsc, "continuous", "2021_plus_only")

    r60 = ds["r60_e"]
    reg_mo("a1_mainop_hhi", mo["mo_hhi"], "S3F_D4_09 MAINOP product HHI purity (2021+)")
    reg_mo("a1_mainop_higm30_sh", mo["mo_higm_sh"], "MAINOP >=30% GM product share (2021+)")
    reg_mo("a1_mainop_higm30_chg", mo["mo_higm_chg"], "S3F_D4_06/S3NW_32 high-GM share expansion (2021+)")
    reg_mo("a1_mainop_sec_curve_chg", mo["mo_sec_chg"], "S3F_D4_07 2nd-largest product expansion (2021+)")
    reg_mo("a1_mainop_new_prod_sh", mo["mo_new_sh"], "S3NW_31 brand-new MAINOP product rev share (2021+)")
    reg_mo("a1_mainop_wavg_gm", mo["mo_wgm"], "MAINOP revenue-weighted gross margin (2021+)")
    reg_mo("a1_mainop_higm_low_pos", np.where(np.isfinite(mo["mo_higm_chg"]) & np.isfinite(r60), np.where(r60 < 0.15, mo["mo_higm_chg"], -0.1), np.nan), "S3F_D4_08 high-GM upgrade at low 60d pos (2021+)")
    mo_triad = (cs_rank_pct(mo["mo_higm_sh"], trad) + cs_rank_pct(mo["mo_higm_chg"], trad) + cs_rank_pct(gmq_q, trad) + cs_rank_pct(ocf_ni_t, trad)) / np.float32(4.0)
    reg_mo("a1_mainop_triad", mo_triad, "S3F_D8_09 2nd-curve GM+OCF triad (2021+)")

    # 7. Intra-SW2 / Intra-SW3 Industry-Neutral Inflection Ranks (14)
    for tag, arr in [
        ("rev_q_yoy", rqy), ("rev_q_accel", rqa), ("gm_q_qoq", gmq_q), ("gm_q_yoy", gmq_y),
        ("dnp_q_yoy", dqy), ("neg_inv_sc", nisc), ("cl_qoq", clq), ("opex_comp", -opx_y),
        ("ocf_ni_t", ocf_ni_t), ("roe_chg", st["roe_t_yoy"]), ("gp_yoy", gpqy),
    ]:
        reg(f"a1_sw2_rk_{tag}", within_sw_rank_pct(arr, sw2, trad, unk_id=unk2, min_peers=3), f"Intra-SW2 rank of {tag}")
    for tag, arr in [("gm_q_qoq", gmq_q), ("rev_q_yoy", rqy), ("neg_inv_sc", nisc)]:
        reg(f"a1_sw3_rk_{tag}", within_sw_rank_pct(arr, sw3, trad, unk_id=unk3, min_peers=2), f"Intra-SW3 rank of {tag}")

    # Return reusable core variables for A2
    ret = {
        "rqy": rqy, "rqq": rqq, "dqy": dqy, "gpqy": gpqy, "gmq": gmq, "gmq_q": gmq_q,
        "opm_q": st["opm_q"], "cap_rt": st["cap_rt"], "cap_rq": st["cap_rq"], "cip_fa": st["cip_fa"],
        "invy": invy, "nisc": nisc, "opex_rq": st["opex_rq"], "rd_rq": st["rd_rq"],
        "ocf_ni_t": ocf_ni_t, "fcf_rt": st["fcf_rt"], "roic_t": st["roic_t"], "roe_t": st["roe_t"],
        "cl_rq": st["cl_rq"], "ar_rq": st["ar_rq"], "ded_rq": st["ded_rq"],
        "fcf_t_yi": st["fcf_t_yi"], "dnet_yi": st["dnet_yi"],
    }
    del st, fp, mo
    gc.collect()
    return ret


def run_a2(ds: DiskArrayStore, fc: FactorCollector, a1_vars: dict[str, np.ndarray], cutoff_tag: str) -> None:
    """Emit all 96 `A2_InvertedU_Fundamental_Sweet` factors."""
    D = "A2_InvertedU_Fundamental_Sweet"
    trad = ds["trad_e"]
    sw2 = ds["sw2_e"]
    unk2 = ds["vocab"]["unk2"]

    tmv = ds["tmv_e"]
    fmv = ds["fmv_e"]
    pe = ds["pe_pit_e"]
    pb = ds["pb_pit_e"]
    ps = ds["ps_pit_e"]
    dy = np.where((tmv > 0.1) & np.isfinite(ds["dat12_e"]), np.clip(ds["dat12_e"] / np.maximum(tmv, 0.1), 0.0, 0.25), np.nan).astype(np.float32)
    ev = np.maximum(tmv + np.maximum(0.0, a1_vars["dnet_yi"]), 1.0)
    fcf_ev = np.clip(a1_vars["fcf_t_yi"] / ev, -0.5, 0.5).astype(np.float32)
    g3_pct = np.clip(a1_vars["dqy"] * 100.0, 5.0, 150.0)
    peg_g3 = np.where((pe > 0) & (a1_vars["dqy"] > 0.05), np.clip(pe / g3_pct, 0.05, 5.0), np.nan).astype(np.float32)
    pos250 = np.where(ds["hi250_e"] > ds["lo250_e"], (ds["ac_e"] - ds["lo250_e"]) / np.maximum(ds["hi250_e"] - ds["lo250_e"], 1e-4), np.nan).astype(np.float32)

    # 36 CS-rank + 20 intra-SW2 axes
    raw_axes = {
        "rev_q_yoy": a1_vars["rqy"], "rev_q_qoq": a1_vars["rqq"], "dnp_q_yoy": a1_vars["dqy"],
        "gp_q_yoy": a1_vars["gpqy"], "gm_q": a1_vars["gmq"], "gm_q_qoq": a1_vars["gmq_q"],
        "opm_q": a1_vars["opm_q"], "cap_rt": a1_vars["cap_rt"], "cap_rq": a1_vars["cap_rq"],
        "cip_fa": a1_vars["cip_fa"], "inv_yoy": a1_vars["invy"], "neg_inv_sc": a1_vars["nisc"],
        "opex_rq": a1_vars["opex_rq"], "rd_rq": a1_vars["rd_rq"], "ocf_ni_t": a1_vars["ocf_ni_t"],
        "fcf_rt": a1_vars["fcf_rt"], "fcf_ev": fcf_ev, "roic_t": a1_vars["roic_t"],
        "roe_t": a1_vars["roe_t"], "cl_rq": a1_vars["cl_rq"], "ar_rq": a1_vars["ar_rq"],
        "fmv": fmv, "tmv": tmv, "pe_pit": np.where(pe > 0, pe, np.nan).astype(np.float32),
        "pb_pit": np.where(pb > 0, pb, np.nan).astype(np.float32),
        "ps_pit": np.where(ps > 0, ps, np.nan).astype(np.float32),
        "peg_g3": peg_g3, "dat12_yield": dy, "amt_ratio_20": ds["amt_ratio_20_e"],
        "turn20": ds["turn20_e"], "vol60": ds["vol60_e"], "r20": ds["r20_e"],
        "r60": ds["r60_e"], "r120": ds["r120_e"], "pos250": pos250, "days_listed": ds["dl_e"],
    }
    sw2_axes_names = [
        "rev_q_yoy", "dnp_q_yoy", "gm_q", "gm_q_qoq", "cap_rt", "cip_fa", "inv_yoy",
        "opex_rq", "ocf_ni_t", "fcf_ev", "roic_t", "roe_t", "fmv", "pe_pit",
        "pb_pit", "ps_pit", "amt_ratio_20", "vol60", "r60", "dat12_yield",
    ]

    # Calibrate IS (<= 2023-12-31) ONCE using deterministic cache keyed strictly to 2023-12-31 (and re-verified during trunc test!)
    calib_file = W2A_DIR / f"_a2_is_calib_{cutoff_tag}.json"
    if calib_file.exists():
        calib = json.loads(calib_file.read_text(encoding="utf-8"))
    else:
        import shutil, subprocess
        base = np.load(W2A_DIR / "s3_w2a_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        m_is = int(np.sum(u_dates <= "2023-12-31"))
        ev_idx_is = base["eval_ev_indices"][:m_is]
        ctx_is = load_grid_context(cutoff="2023-12-31")
        ck_is = ctx_is["col_keep"]
        ep_is = base["eval_pool"][:m_is, ck_is]
        ex_is = (base["fwd_net_60"][:m_is] - base["pool_ew_fwd_60"][:m_is, None])[:, ck_is]

        is_deps = W2A_DIR / f"_tmp_is23_{cutoff_tag}"
        if is_deps.exists():
            shutil.rmtree(is_deps)
        subprocess.run([
            sys.executable, str(Path(__file__).resolve().parent / "s3_store_builder.py"),
            "--deps-dir", str(is_deps), "--cutoff", "2023-12-31", "--mode", "slice",
        ], check=True)
        with DiskArrayStore(dir_path=is_deps, max_ram_items=2) as ds_is:
            tr_is, s2_is, u2_is = ds_is["trad_e"], ds_is["sw2_e"], ds_is["vocab"]["unk2"]
            st_is = _get_stmt_cols(ds_is)
            tmv_is = ds_is["tmv_e"]
            pe_is, pb_is, ps_is = ds_is["pe_pit_e"], ds_is["pb_pit_e"], ds_is["ps_pit_e"]
            dy_is = np.where((tmv_is > 0.1) & np.isfinite(ds_is["dat12_e"]), np.clip(ds_is["dat12_e"] / np.maximum(tmv_is, 0.1), 0.0, 0.25), np.nan).astype(np.float32)
            ev_is = np.maximum(tmv_is + np.maximum(0.0, np.nan_to_num(st_is["dnet_yi"], nan=0.0)), 1.0)
            fcf_ev_is = np.clip(st_is["fcf_t_yi"] / ev_is, -0.5, 0.5).astype(np.float32)
            dqy_is = np.clip(st_is["dnp_q_yoy"], -1.0, 5.0).astype(np.float32)
            peg_is = np.where((pe_is > 0) & (dqy_is > 0.05), np.clip(pe_is / np.clip(dqy_is * 100.0, 5.0, 150.0), 0.05, 5.0), np.nan).astype(np.float32)
            pos_is = np.where(ds_is["hi250_e"] > ds_is["lo250_e"], (ds_is["ac_e"] - ds_is["lo250_e"]) / np.maximum(ds_is["hi250_e"] - ds_is["lo250_e"], 1e-4), np.nan).astype(np.float32)
            is_map = {
                "rev_q_yoy": np.clip(st_is["rev_q_yoy"], -0.5, 2.5).astype(np.float32),
                "rev_q_qoq": np.clip(st_is["rev_q_qoq"], -0.5, 1.5).astype(np.float32),
                "dnp_q_yoy": dqy_is, "gp_q_yoy": np.clip(st_is["gp_q_yoy"], -0.5, 3.0).astype(np.float32),
                "gm_q": st_is["gm_q"], "gm_q_qoq": np.clip(st_is["gm_q_qoq"], -0.3, 0.3).astype(np.float32),
                "opm_q": st_is["opm_q"], "cap_rt": st_is["cap_rt"], "cap_rq": st_is["cap_rq"], "cip_fa": st_is["cip_fa"],
                "inv_yoy": st_is["inv_yoy"], "neg_inv_sc": np.clip(st_is["neg_inv_sc"], -1.0, 1.0).astype(np.float32),
                "opex_rq": st_is["opex_rq"], "rd_rq": st_is["rd_rq"], "ocf_ni_t": np.clip(st_is["ocf_ni_t"], -1.0, 4.0).astype(np.float32),
                "fcf_rt": st_is["fcf_rt"], "fcf_ev": fcf_ev_is, "roic_t": st_is["roic_t"], "roe_t": st_is["roe_t"],
                "cl_rq": st_is["cl_rq"], "ar_rq": st_is["ar_rq"], "fmv": ds_is["fmv_e"], "tmv": tmv_is,
                "pe_pit": np.where(pe_is > 0, pe_is, np.nan).astype(np.float32),
                "pb_pit": np.where(pb_is > 0, pb_is, np.nan).astype(np.float32),
                "ps_pit": np.where(ps_is > 0, ps_is, np.nan).astype(np.float32),
                "peg_g3": peg_is, "dat12_yield": dy_is, "amt_ratio_20": ds_is["amt_ratio_20_e"],
                "turn20": ds_is["turn20_e"], "vol60": ds_is["vol60_e"], "r20": ds_is["r20_e"],
                "r60": ds_is["r60_e"], "r120": ds_is["r120_e"], "pos250": pos_is, "days_listed": ds_is["dl_e"],
            }
            calib = {}
            for ax, arr_raw in is_map.items():
                r_is = cs_rank_pct(arr_raw, tr_is, min_n=25)
                fit = fit_is_inverted_u(arr_raw, r_is, ex_is, ep_is, np.ones(m_is, dtype=bool), nw_lag=4, min_n=40)
                mu, qlo, qhi = fit["mu_IS"], fit["q_lo_IS"], fit["q_hi_IS"]
                bk, bic = "bell", -9.0
                for kd in ("bell", "sweet_zone_inv"):
                    sg = apply_bell_transform(r_is, kd, mu, qlo, qhi)
                    ics = []
                    for t in range(m_is):
                        mk = ep_is[t] & np.isfinite(sg[t]) & np.isfinite(ex_is[t])
                        if mk.sum() >= 30 and np.std(sg[t, mk]) > 1e-8 and np.std(ex_is[t, mk]) > 1e-8:
                            c = float(np.corrcoef(np.argsort(np.argsort(sg[t, mk])), np.argsort(np.argsort(ex_is[t, mk])))[0, 1])
                            if np.isfinite(c):
                                ics.append(c)
                    if ics and np.mean(ics) > bic:
                        bic, bk = float(np.mean(ics)), kd
                calib[f"cs_{ax}"] = {"kind": bk, "mu_IS": mu, "q_lo_IS": qlo, "q_hi_IS": qhi}
            for ax in sw2_axes_names:
                arr_raw = is_map[ax]
                r_is = within_sw_rank_pct(arr_raw, s2_is, tr_is, unk_id=u2_is, min_peers=3)
                fit = fit_is_inverted_u(arr_raw, r_is, ex_is, ep_is, np.ones(m_is, dtype=bool), nw_lag=4, min_n=40)
                calib[f"sw2_{ax}"] = {"kind": "sweet_zone_inv", "mu_IS": fit["mu_IS"], "q_lo_IS": fit["q_lo_IS"], "q_hi_IS": fit["q_hi_IS"]}
        shutil.rmtree(is_deps, ignore_errors=True)
        calib_file.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")

    # Apply the 56 strictly IS-calibrated nonlinear transforms across target evaluation/chunk rows
    for ax, arr_raw in raw_axes.items():
        p = calib[f"cs_{ax}"]
        r_mat = cs_rank_pct(arr_raw, trad, min_n=12)
        sig = apply_bell_transform(r_mat, p["kind"], p["mu_IS"], p["q_lo_IS"], p["q_hi_IS"])
        fc.add(f"a2_is_{ax}", D, np.where(trad, sig, np.nan).astype(np.float32), f"IS-only calibrated {p['kind']} mu={p['mu_IS']} on {ax}")
    for ax in sw2_axes_names:
        p = calib[f"sw2_{ax}"]
        r_mat = within_sw_rank_pct(raw_axes[ax], sw2, trad, unk_id=unk2, min_peers=3)
        sig = apply_bell_transform(r_mat, p["kind"], p["mu_IS"], p["q_lo_IS"], p["q_hi_IS"])
        fc.add(f"a2_sw2is_{ax}", D, np.where(trad, sig, np.nan).astype(np.float32), f"Intra-SW2 IS-calibrated {p['kind']} mu={p['mu_IS']} on {ax}")

    # 40 Explicit Wave 8 / 12 / 13 Physical Inverted-U Sweet-Spot Bands
    def reg_p(nm, mat, desc):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        fc.add(nm, D, arr, desc)
        return arr

    pm_c = ds["pm_cur_pm"]
    pm_aw = ds["pm_cur_avg_wt"]
    ar20 = ds["amt_ratio_20_e"]
    dd2y = ds["dd_2y_pt_e"]
    fh_hpf = ds["fh_hpf"]

    s_rev = reg_p("a2_phys_rev_15_40_sweet", _tent(a1_vars["rqy"], 0.15, 0.275, 0.40, -0.10, 1.00), "Rev YoY 15-40% inverted-U sweet spot (vs >100% tail)")
    reg_p("a2_phys_rev_20_60_sweet", _tent(a1_vars["rqy"], 0.20, 0.40, 0.60, -0.05, 1.20), "Rev YoY 20-60% growth sweet spot")
    reg_p("a2_phys_dnp_30_80_sweet", _tent(a1_vars["dqy"], 0.30, 0.55, 0.80, -0.20, 2.00), "Deduct NP YoY 30-80% sweet spot (vs >200% peak)")
    s_gm = reg_p("a2_phys_gm_25_40_sweet", _tent(a1_vars["gmq"], 0.25, 0.325, 0.40, 0.08, 0.65), "Single-Q GM 25-40% sweet spot (vs >55% peak)")
    reg_p("a2_phys_gm_qoq_01_05_sweet", _tent(a1_vars["gmq_q"], 0.01, 0.03, 0.05, -0.03, 0.12), "GM QoQ +1..+5pp sustainable turn")
    s_cap = reg_p("a2_phys_capex_rev_05_15", _tent(a1_vars["cap_rt"], 0.05, 0.10, 0.15, 0.0, 0.30), "CapEx/Rev TTM 5-15% sweet spot (vs >25% glut)")
    reg_p("a2_phys_cip_fa_15_30", _tent(a1_vars["cip_fa"], 0.15, 0.225, 0.30, 0.0, 0.70), "CIP/FA 15-30% productive expansion sweet spot")
    s_roic = reg_p("a2_phys_roic_16pct_sweet", np.clip(1.0 - np.abs(a1_vars["roic_t"] - 0.16) / 0.16, -1.0, 1.0), "SFCF_15 ROIC ~16% inverted-U sweet spot")
    reg_p("a2_phys_roe_12_25_sweet", _tent(a1_vars["roe_t"], 0.12, 0.185, 0.25, 0.0, 0.45), "ROE 12-25% quality compounder band")
    s_fmv = reg_p("a2_phys_fmv_80_500_sweet", _tent(fmv, 80.0, 220.0, 500.0, 20.0, 1500.0), "Float MV 80-500yi elasticity band")
    reg_p("a2_phys_fmv_200_1200_inst", _tent(fmv, 200.0, 550.0, 1200.0, 40.0, 3500.0), "S3_D1_06 Float MV 200-1200yi inst sweet spot")
    reg_p("a2_phys_fmv_60_350_newface", _tent(fmv, 60.0, 160.0, 350.0, 20.0, 900.0), "S3_D3_10 Float MV 60-350yi new-face band")
    s_amt = reg_p("a2_phys_amt_ratio_08_13", _tent(ar20, 0.80, 1.05, 1.30, 0.30, 2.50), "Gentle volume 0.8-1.3x sweet spot (vs >2.5x climax)")
    reg_p("a2_phys_amt_ratio_10_18", _tent(ar20, 1.00, 1.35, 1.80, 0.40, 3.00), "Healthy breakout volume 1.0-1.8x")
    reg_p("a2_phys_turn_2_7_sweet", _tent(ds["turn20_e"], 2.0, 4.0, 7.0, 0.3, 15.0), "20d turnover 2-7% sweet spot")
    reg_p("a2_phys_pm_cnt_3_5_early", _tent(pm_c, 3.0, 4.0, 5.0, 0.0, 12.0), "Top50 PM 3-5 latent consensus sweet spot")
    s_pm = reg_p("a2_phys_pm_cnt_3_10_sweet", _tent(pm_c, 3.0, 6.0, 10.0, 0.0, 18.0), "S3_D2_01 Top50 PM 3-10 sweet spot")
    reg_p("a2_phys_pm_wt_2_6_sweet", _tent(pm_aw, 2.0, 4.0, 6.0, 0.0, 11.0), "Top50 PM avg NAV weight 2-6% conviction band")
    s_peg = reg_p("a2_phys_peg_04_12_sweet", _tent(peg_g3, 0.40, 0.80, 1.20, 0.05, 2.20), "S3F_D7_10 PEG 0.4-1.2 growth-adjusted sweet spot")
    reg_p("a2_phys_pe_15_40_growth", _tent(pe, 15.0, 27.0, 40.0, 5.0, 90.0), "PE_pit 15-40x avoiding <8x trap & >80x bubble")
    reg_p("a2_phys_pb_15_45_sweet", _tent(pb, 1.5, 3.0, 4.5, 0.5, 10.0), "PB_pit 1.5-4.5x band")
    reg_p("a2_phys_ps_15_60_sweet", _tent(ps, 1.5, 3.5, 6.0, 0.3, 15.0), "PS_pit 1.5-6.0x band")
    s_p250 = reg_p("a2_phys_pos250_55_88", _tent(pos250, 0.55, 0.72, 0.88, 0.15, 1.05), "250d price position 55-88% rising zone")
    reg_p("a2_phys_r60_05_30_sweet", _tent(ds["r60_e"], 0.05, 0.175, 0.30, -0.25, 0.75), "60d return +5..+30% steady climb before climax")
    reg_p("a2_phys_r250_00_50_sweet", _tent(ds["r250_e"], 0.00, 0.25, 0.50, -0.35, 1.20), "250d return 0..+50% avoiding >100% old king")
    reg_p("a2_phys_dd2y_15_45_sweet", _tent(dd2y, 0.15, 0.30, 0.45, 0.0, 0.70), "S3NW_10 2Y pullback 15-45% Wave-2 sweet spot")
    reg_p("a2_phys_vol60_25_45_sweet", _tent(ds["vol60_e"], 0.25, 0.35, 0.45, 0.10, 0.75), "60d realized vol 25-45% trendable band")
    s_days = reg_p("a2_phys_days_listed_1to5y", _tent(ds["dl_e"], 250.0, 750.0, 1250.0, 60.0, 2500.0), "S3_D3_02 listing age 1-5Y light chip")
    reg_p("a2_phys_ocf_ni_08_18", _tent(a1_vars["ocf_ni_t"], 0.80, 1.20, 1.80, 0.0, 4.0), "OCF/NI 0.8-1.8 healthy cash conversion")
    reg_p("a2_phys_div_yield_2_5", _tent(dy, 0.02, 0.035, 0.05, 0.0, 0.09), "Dividend yield 2-5% quality income")
    reg_p("a2_phys_inv_scissors_05_40", _tent(a1_vars["nisc"], 0.05, 0.22, 0.40, -0.30, 0.90), "Neg inventory scissors +5..+40% healthy demand")
    reg_p("a2_phys_cl_rev_05_35", _tent(a1_vars["cl_rq"], 0.05, 0.18, 0.35, 0.0, 0.90), "Contract liab / Rev_q 5-35% order visibility")
    reg_p("a2_phys_ded_ratio_75_105", _tent(a1_vars["ded_rq"], 0.75, 0.95, 1.05, 0.20, 1.50), "Deduct/Parent NP 0.75-1.05 purity")
    reg_p("a2_phys_fh_hold_2_10", _tent(fh_hpf, 2.0, 6.0, 10.0, 0.0, 22.0), "Broad fund float hold 2-10% pre-crowding")
    reg_p("a2_phys_amt20_3_25", _tent(ds["amt20_e"] / np.float32(1e8), 3.0, 10.0, 25.0, 2.0, 80.0), "Amt20 3-25yi liquid institutional band")

    comp_f = (np.nan_to_num(s_rev, nan=0.0) + np.nan_to_num(s_gm, nan=0.0) + np.nan_to_num(s_cap, nan=0.0) + np.nan_to_num(s_roic, nan=0.0) + np.nan_to_num(s_peg, nan=0.0)) / 5.0
    comp_c = (np.nan_to_num(s_pm, nan=0.0) + np.nan_to_num(s_fmv, nan=0.0) + np.nan_to_num(s_amt, nan=0.0) + np.nan_to_num(s_p250, nan=0.0) + np.nan_to_num(s_days, nan=0.0)) / 5.0
    reg_p("a2_phys_comp_fund_sweet", comp_f, "Composite 5-axis fundamental inverted-U sweet spot")
    reg_p("a2_phys_comp_chip_sweet", comp_c, "Composite 5-axis chip/cap/price inverted-U sweet spot")
    overheat = ((a1_vars["rqy"] > 1.0) | (a1_vars["gmq"] > 0.55) | (ar20 > 2.5) | (pm_c >= 12.0)).astype(np.float32)
    reg_p("a2_phys_dual_sweet_anti_overheat", 0.5 * (comp_f + comp_c) - 0.5 * overheat, "Dual sweet spot minus right-tail overheat penalties")
    sw2_r_rev = within_sw_rank_pct(a1_vars["rqy"], sw2, trad, unk_id=unk2, min_peers=3)
    sw2_r_gm = within_sw_rank_pct(a1_vars["gmq"], sw2, trad, unk_id=unk2, min_peers=3)
    reg_p("a2_phys_sw2_growth_sweet", _tent(sw2_r_rev, 0.45, 0.68, 0.88, 0.10, 1.05), "Intra-SW2 growth rank 45-88% sweet spot")
    reg_p("a2_phys_sw2_margin_sweet", _tent(sw2_r_gm, 0.45, 0.70, 0.90, 0.10, 1.05), "Intra-SW2 margin rank 45-90% sweet spot")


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

    a1_vars = run_a1(ds, fc)
    run_a2(ds, fc, a1_vars, cutoff_tag)
    del a1_vars
    gc.collect()

    if args.mode == "slice":
        (Path(args.out_dir) / f"_manifest_part1_{cutoff_tag}.json").write_text(json.dumps(fc.registry, ensure_ascii=False, indent=2), encoding="utf-8")
    rss = check_mem("Part1_A1_A2_complete")
    print(f"[Part1 DONE] A1+A2 emitted {len(fc.registry)} factors in {time.time()-t0:.1f}s | RSS={rss:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
