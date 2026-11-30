#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecards_v3.py
InstBeta V3.0 Pure Long-Hold Independent Scorecards (Zero Regime_Router, Zero Insurance/Bank pollution in S1).
Four Core Pure Strategies:
1) S1_GrowthMainline   : 景气科技与新兴主线长拿派 (20-60d+ 宽轨趋势, 只看成长宽基+申万成长二级主线)
2) S2_CycleEnergyAero  : 能源/资源/军工航天硬周期大 Beta 波段 (20-50d, 仅周期航天集群起爆开启)
3) S3_PolicyEvent      : 政策底史诗反转首周抢筹 (极低频事件 1-3次/年, 其余时间100%空仓, 20-40d)
4) S4_FreshFaceRotation: 反上一轮重筹码老王者 + 新业态/新面孔小 Beta 轮动 (15-40d)
(Plus S6_BJ30cm satellite bridged directly to astock2 ib6_v2_engine.)

Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.stats import rankdata

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

STRAT_IDS_V3 = [
    "S1_GrowthMainline",
    "S2_CycleEnergyAero",
    "S3_PolicyEvent",
    "S4_FreshFaceRotation",
]


def _rank_on_mask(arr: np.ndarray | None, mask: np.ndarray, default_val: float = 0.45) -> np.ndarray:
    out = np.full(len(mask), np.float32(default_val), dtype=np.float32)
    if arr is None:
        return out
    ok = mask & np.isfinite(arr)
    k = int(ok.sum())
    if k >= 5:
        out[ok] = (rankdata(arr[ok], method="average") / float(k)).astype(np.float32)
    return out


def _neg_rank_on_mask(arr: np.ndarray | None, mask: np.ndarray, default_val: float = 0.50) -> np.ndarray:
    if arr is None:
        return np.full(len(mask), np.float32(default_val), dtype=np.float32)
    return _rank_on_mask(-np.asarray(arr, dtype=np.float32), mask, default_val=default_val)


def score_day_pure_strategies_v3(
    v: dict[str, np.ndarray],
    top_k: int = 30,
    use_cninfo_gates: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """
    Score all 4 pure independent InstBeta V3.0 strategies on day t close vector `v`.
    Strict domain isolation:
    - S1 only scores GROWTH_TECH SW2 sectors (explicitly excluding Insurance, Banks, Express, Utilities, RE).
    - S2 only scores CYCLE_ENERGY_AERO SW2 sectors whose own SW2 index is > MA20 & MA60 & beating CSI300.
    - S3 only scores oversold-repair tech/growth/defense institutional leaders on Epic Policy Bottom windows.
    - S4 strictly filters out heavy-crowded (>=15% fund) & 1Y-overextended (>+120% 250d) old darlings.
    """
    N = len(v["ret_1d"])
    trad = v["tradable_T"].astype(bool)
    is_st = v["is_st"].astype(bool)
    is_bj = v["is_bj"].astype(bool)
    is_20 = v["is_20cm"].astype(bool)
    is_u_pit = v["is_u_pit"].astype(bool)
    ldays = np.nan_to_num(v["days_listed"], copy=True, nan=0.0)
    fmv = np.nan_to_num(v["float_mv_yi"], copy=True, nan=0.0)
    amt20 = np.nan_to_num(v["amt20_yi"], copy=True, nan=0.0)
    amt5 = np.nan_to_num(v["amt5_yi"], copy=True, nan=0.0)
    amt20_60 = np.nan_to_num(v["amt20_60_ratio"], copy=True, nan=0.8)
    amt_spk = np.nan_to_num(v["amt_spike_t0"], copy=True, nan=1.0)
    zt_5d = np.nan_to_num(v["zt_cnt_5d"], copy=True, nan=0)
    is_zt = v["is_zt_t0"].astype(bool)
    r1 = np.nan_to_num(v["ret_1d"], copy=True, nan=0.0)
    r20 = np.nan_to_num(v["ret_20d"], copy=True, nan=0.0)
    r20_pre = np.nan_to_num(v["ret_20d_pre"], copy=True, nan=0.0)
    r180 = np.asarray(v["ret_180d"], dtype=np.float32)
    r250 = np.nan_to_num(v["ret_250d"], copy=True, nan=0.0)
    c_px = np.nan_to_num(v["c_px_raw"], copy=True, nan=0.0)
    hi250 = np.nan_to_num(v["hi250"], copy=True, nan=0.0)
    trn20_120 = np.nan_to_num(v["turn20_120"], copy=True, nan=1.0)
    cma20 = np.nan_to_num(v["c_ma20"], copy=True, nan=-1.0)
    cma60 = np.nan_to_num(v["c_ma60"], copy=True, nan=-1.0)
    cma120 = np.nan_to_num(v["c_ma120"], copy=True, nan=-1.0)

    sw2_cls = v["sw2_cls"].astype(np.int8)      # 1=GrowthTech, 2=CycleEnergyAero, 3=QualityOther, 0=Fin/RE
    sw2_ab20 = v["sw2_ab20"].astype(bool)
    sw2_ab60 = v["sw2_ab60"].astype(bool)
    sw2_ex20 = np.nan_to_num(v["sw2_ex20_300"], copy=True, nan=-1.0)
    sw2_r20 = np.nan_to_num(v["sw2_r20"], copy=True, nan=-1.0)
    sw3_ab20 = v["sw3_ab20"].astype(bool)
    sw3_ex20 = np.nan_to_num(v["sw3_ex20_300"], copy=True, nan=-1.0)

    # Comparable Semi-Annual Full Holdings (06-30 & 12-31, zero Q1/Q3 top-10 distortion)
    hp_semi = np.nan_to_num(v["hp_semi"], copy=True, nan=0.0)
    hp_hoh = np.nan_to_num(v["hp_semi_hoh"], copy=True, nan=0.0)
    fc_hoh = np.nan_to_num(v["fc_semi_hoh_lchg"], copy=True, nan=0.0)
    reg_tox = np.nan_to_num(v["f2_reg_tox_120d"], copy=True, nan=0.0)
    unlock20 = np.nan_to_num(v["f2_not_unlock_20d"], copy=True, nan=0.0)
    reduce60 = np.nan_to_num(v["f2_not_reduce_60d"], copy=True, nan=0.0)
    pledge60 = np.nan_to_num(v["f2_not_pledge_60d"], copy=True, nan=0.0)
    resign45 = v["not_resign_45d"].astype(bool)

    gm_trap = np.nan_to_num(v["f2_trap_gm_collapse_h09"], copy=True, nan=0.0)
    gm_qoq = np.nan_to_num(v["f2_gm_q_chg_qoq"], copy=True, nan=0.0)
    ocf_np = np.nan_to_num(v["f2_ocf_ttm_to_np_ttm"], copy=True, nan=0.5)
    np_qoq = np.nan_to_num(v["f1_np_qoq"], copy=True, nan=0.0)

    gm_ocf_bad = ((gm_trap >= 1.0) & (ocf_np < 0.0)) | ((gm_qoq < -5.0) & (np_qoq < -20.0) & (ocf_np < 0.0))
    rt_clean = trad & (~is_st) & (~is_bj) & (~is_u_pit) & (~gm_ocf_bad)
    if use_cninfo_gates:
        rt_clean = (
            rt_clean
            & (reg_tox <= 0.0)
            & (unlock20 <= 0.0)
            & (~resign45)
            & (pledge60 <= 0.0)
            & (~is_zt)
        )

    red_penalty = (
        np.where(gm_trap >= 1.0, -4.0, 0.0)
        + np.where((gm_qoq < -5.0) & (np_qoq < -20.0), -8.0, 0.0)
        + np.where(reduce60 > 0.0, -5.0, 0.0)
    ).astype(np.float32)

    base_pool = rt_clean & (ldays >= 60) & ((amt20 >= 1.5) | (amt5 >= 2.0)) & (fmv >= 50.0)

    # Sector ignition: W3 baseline for institutional S1, zero-SOE-drag v3 for S2/S3/S4
    rk_sw3_v1 = np.clip(np.nan_to_num(v["sw3_ignit_score"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2_v1 = np.clip(np.nan_to_num(v["sw2_sector_score"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw3_v3 = np.clip(np.nan_to_num(v["sw3_ignit_v3"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2_v3 = np.clip(np.nan_to_num(v["sw2_ignit_v3"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2_ex = _rank_on_mask(sw2_ex20, base_pool, 0.45)
    rk_sw3_ex = _rank_on_mask(sw3_ex20, base_pool, 0.45)
    rk_sw2_lag = _rank_on_mask(v["f6_sw2_combo_x_lag20"], base_pool, 0.45)
    rk_diff40 = _rank_on_mask(v["f9_l2_diffusion_lag_40d"], base_pool, 0.45)

    rk_in3_r20 = np.clip(np.nan_to_num(v["in_sw3_ret20_rank"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_r5 = np.clip(np.nan_to_num(v["in_sw3_ret5_rank"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_fmv = np.clip(np.nan_to_num(v["in_sw3_fmv_rank"], copy=True, nan=0.40), 0.0, 1.0).astype(np.float32)

    # V3-P2 Three-Era Validated 3-Statement Inflection & PIT Steel Factors
    rk_rev_acc_p2 = _rank_on_mask(v["p2_rev_acc"], base_pool, 0.50)
    rk_inflect_p2 = (
        0.35 * rk_rev_acc_p2
        + 0.30 * _rank_on_mask(v["p2_gm_qoq"], base_pool, 0.50)
        + 0.20 * _rank_on_mask(v["p2_cl_yoy"], base_pool, 0.50)
        + 0.15 * _rank_on_mask(v["p2_dnp_acc"], base_pool, 0.50)
    ).astype(np.float32)
    rk_cl = _rank_on_mask(v["f1_cl_qoq"], base_pool, 0.45)
    rk_rev_acc = _rank_on_mask(v["f1_rev_yoy_chg_ytd"], base_pool, 0.45)
    rk_gm_chg = _rank_on_mask(v["f1_gm_chg_qoq"], base_pool, 0.45)
    rk_np_strk = _rank_on_mask(v["f1_np_accel_streak"], base_pool, 0.45)
    rk_dbl_inf = _rank_on_mask(v["f1_dbl_inflect_score"], base_pool, 0.45)
    rk_sciss = _rank_on_mask(v["f3_rev_vs_ps_scissor_a03"], base_pool, 0.45)
    rk_gp3y = _rank_on_mask(v["f3_gp_yield_pct_3y"], base_pool, 0.45)

    rk_amt20 = _rank_on_mask(amt20, base_pool, 0.45)
    rk_rzamt = _rank_on_mask(v["f4_rzye_to_amt20"], base_pool, 0.45)
    rk_ir = _rank_on_mask(v["f1_ir_prosperity_score_60d"], base_pool, 0.45)
    rk_us20 = _rank_on_mask(v["f5_us_lag_scissor_20d"], base_pool, 0.45)
    rk_aiopt = _rank_on_mask(v["f5_ai_optic_ex20_x_ai"], base_pool, 0.45)
    rk_cuau = _rank_on_mask(v["f5_cu_au_20d_x_res"], base_pool, 0.45)

    rk_ac_hp = _rank_on_mask(v["f6_anti_crowd_hp"], base_pool, 0.50)
    rk_underown = _rank_on_mask(v["f3_fund_underowned_growth"], base_pool, 0.45)
    rk_anti_250 = _neg_rank_on_mask(r250, base_pool, 0.50)

    r_prior = np.where(np.isfinite(v["ret_250d"]), v["ret_250d"], np.where(np.isfinite(r180), r180, v["ret_20d"]))
    rk_r_prior = _rank_on_mask(r_prior, base_pool, 0.50)
    rk_hp_hoh = _rank_on_mask(hp_hoh, base_pool, 0.50)
    rk_fc_hoh = _rank_on_mask(fc_hoh, base_pool, 0.50)
    rk_cma20 = _rank_on_mask(cma20, base_pool, 0.50)

    od_doubled_dist = (
        (v["ret_250d"] >= 1.00) & np.isfinite(v["ret_250d"])
        & (hi250 > 0) & (c_px > 0) & ((c_px / np.maximum(hi250, 1e-6)) >= 0.72)
        & ((r20 <= 0.03) | (trn20_120 >= 1.40))
    )
    od_retail_blowoff = (hp_semi < 2.0) & (rk_r_prior >= 0.85)

    ipo_w = np.where((ldays >= 120) & (ldays <= 980), 1.0, 0.25).astype(np.float32)
    light_sweet = np.where(
        (hp_semi >= 0.5) & (hp_semi <= 12.0), 1.0,
        np.where(hp_semi < 0.5, 0.4, np.clip(1.0 - (hp_semi - 12.0) / 15.0, 0.0, 1.0))
    ).astype(np.float32)
    f_fresh_ipo = ipo_w * light_sweet * (0.40 * rk_inflect_p2 + 0.30 * rk_fc_hoh + 0.30 * rk_cma20)
    f_lowbase_climb = np.where(hp_semi <= 12.0, rk_fc_hoh, 0.25 * rk_fc_hoh) * (0.50 + 0.50 * rk_inflect_p2)
    is_heavy = np.clip((hp_semi - 8.0) / 17.0, 0.0, 1.0)
    decel_sig = 0.50 * (1.0 - rk_rev_acc_p2) + 0.50 * (1.0 - rk_hp_hoh)
    f_anti_retail_exhaust = (
        np.where(od_retail_blowoff, -1.0, 0.0)
        + np.where(od_doubled_dist, -0.8, 0.0)
        - is_heavy * decel_sig
    ).astype(np.float32)

    rk_fresh_ipo = _rank_on_mask(f_fresh_ipo, base_pool, 0.45)
    rk_low_climb = _rank_on_mask(f_lowbase_climb, base_pool, 0.45)
    rk_anti_exh = _rank_on_mask(f_anti_retail_exhaust, base_pool, 0.50)
    rk_noclim20 = _rank_on_mask(v["f2_no_climax_ratio_20d"], base_pool, 0.45)

    xq_cov = np.nan_to_num(v["f4_xq_cov_flag"], copy=True, nan=0.0) > 0.5
    xq_cnt = np.nan_to_num(v["f4_xq_cnt_60d"], copy=True, nan=0.0)
    anti_xq_adj = np.where(xq_cov, np.where(xq_cnt >= 16.0, -4.0, np.where(xq_cnt <= 5.0, 2.0, 0.0)), 0.0).astype(np.float32)

    lhb = np.nan_to_num(v["f3_lhb_inst_net_60d_yi"], copy=True, nan=0.0)
    pre_pos = (np.nan_to_num(v["f4_pre_pos_60d"], copy=True, nan=0.0) > 0.5).astype(np.float32)
    rev_qy = np.nan_to_num(v["f1_rev_q_yoy"], copy=True, nan=-999.0)
    eps_qy = np.nan_to_num(v["f1_deduct_eps_yoy"], copy=True, nan=-999.0)

    candidates = {}
    full_scores = {}

    def _pack(sid: str, elig: np.ndarray, raw_sc: np.ndarray):
        sc = np.where(elig, np.clip(raw_sc, 0.0, 100.0), np.float32(-1e4)).astype(np.float32)
        full_scores[sid] = sc
        idx = np.flatnonzero(elig)
        if len(idx) == 0:
            candidates[sid] = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
            return
        vals = sc[idx]
        ord_i = np.argsort(-vals, kind="mergesort")[:top_k]
        candidates[sid] = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float32))

    # =========================================================================
    # S1_GrowthMainline: 景气科技与新兴产业主升长拿派 (V3.1 实证最优版: 原真中军骨架 + hp_semi半年报口径)
    # - Strictly sw2_cls == 1 (ZERO Insurance, Banks, Utilities, Logistics/Express!)
    # - Institutional liquidity >= 80亿, amt20 >= 3亿, semi-annual hp_semi < 32%
    # =========================================================================
    e1 = (
        rt_clean
        & (ldays >= 120)
        & (sw2_cls == 1)
        & ((sw2_ab20 & (sw2_ex20 >= 0.0)) | (sw3_ab20 & (sw3_ex20 >= 0.02)))
        & ((rk_sw3_v1 >= 0.65) | (rk_sw2_v1 >= 0.68))
        & ((rk_in3_r20 >= 0.55) | (rk_in3_r5 >= 0.65))
        & (fmv >= 80.0) & (amt20 >= 3.0) & (amt20_60 >= 0.70)
        & (cma20 >= -0.02) & (zt_5d <= 2) & (amt_spk < 3.20)
        & (hp_semi < 32.0)
    )
    s1_sec = 10.0 * rk_sw3_v1 + 8.0 * rk_sw2_ex + 6.0 * rk_sw2_lag + 4.0 * rk_diff40
    s1_trn = (
        10.0 * rk_in3_r20 + 5.0 * rk_in3_r5 + 4.0 * rk_in3_fmv
        + 3.0 * np.maximum(rk_us20, rk_aiopt)
    )
    s1_fnd = (
        8.0 * rk_cl + 6.0 * rk_rev_acc + 6.0 * np.maximum(rk_sciss, rk_gp3y)
        + 3.0 * rk_np_strk + 2.0 * np.maximum(pre_pos, rk_dbl_inf)
    )
    s1_crd = 6.0 * rk_underown + 4.0 * rk_ac_hp + 3.0 * rk_anti_250 + np.where(hp_semi >= 22.0, -2.0, 2.0) + anti_xq_adj
    s1_liq = (
        4.0 * rk_amt20 + 3.0 * rk_rzamt + 2.0 * rk_ir
        + np.where((amt_spk >= 1.10) & (amt_spk <= 2.50) & (r1 > 0.0), 3.0, 0.5)
        + np.where(lhb > 0.2, 2.0, 0.0)
    )
    _pack("S1_GrowthMainline", e1, s1_sec + s1_trn + s1_fnd + s1_crd + s1_liq + red_penalty)

    # =========================================================================
    # S2_CycleEnergyAero: 能源、资源、周期与军工航天大 Beta 波段
    # - Strictly sw2_cls == 2 (13 Hard Resource / Energy / Aerospace SW2 sectors)
    # - Sector MUST have broken above MA20 & MA60 AND beat CSI300 >= +5% over 20d
    # =========================================================================
    gm_chg_v = np.nan_to_num(v["f1_gm_chg_qoq"], copy=True, nan=-999.0)
    rev_acc_v = np.nan_to_num(v["f1_rev_yoy_chg_ytd"], copy=True, nan=-999.0)
    e2 = (
        rt_clean
        & (ldays >= 120)
        & (sw2_cls == 2)
        & sw2_ab20 & sw2_ab60 & (sw2_ex20 >= 0.05) & (sw2_r20 >= 0.05)
        & (fmv >= 60.0) & (amt20 >= 2.5) & (amt20_60 >= 0.75)
        & (cma20 >= -0.02) & (cma20 <= 0.20) & (cma60 >= 0.0) & (r20 <= 0.45)
        & ((rev_qy >= -10.0) | (gm_chg_v > 0.0) | (rev_acc_v > 0.0))
        & ((rk_in3_r20 >= 0.55) | (rk_in3_r5 >= 0.65))
        & (zt_5d <= 1) & (amt_spk < 3.00)
    )
    s2_sec = 12.0 * rk_sw2_ex + 10.0 * rk_sw3_v1 + 6.0 * rk_sw2_lag + 4.0 * rk_diff40
    s2_rs = 10.0 * rk_in3_r20 + 6.0 * rk_in3_r5 + 5.0 * rk_in3_fmv + 4.0 * np.maximum(rk_cuau, rk_us20)
    s2_fnd = 7.0 * rk_rev_acc + 6.0 * rk_gm_chg + 5.0 * rk_sciss + 4.0 * np.maximum(rk_cl, rk_dbl_inf)
    s2_flw = (
        5.0 * rk_amt20 + 5.0 * rk_rzamt + 4.0 * rk_ac_hp
        + np.where((amt_spk >= 1.15) & (amt_spk <= 2.60) & (r1 > 0.0), 4.0, 1.0)
        + np.where(lhb > 0.2, 3.0, 0.0)
    )
    _pack("S2_CycleEnergyAero", e2, s2_sec + s2_rs + s2_fnd + s2_flw + red_penalty)

    # =========================================================================
    # S3_PolicyEvent: 政策底史诗反转首周抢筹 (RD029 S1_EOD_ge60 极低频事件)
    # =========================================================================
    e3 = (
        rt_clean
        & (ldays >= 120)
        & (sw2_cls == 1)
        & (fmv >= 80.0) & (amt20 >= 2.5)
        & (r1 >= 0.015) & (amt_spk < 2.80)
        & (~is_zt)
    )
    s3_fnd = (
        np.where(rev_qy >= 20.0, 9.0, np.where(rev_qy >= 10.0, 5.5, np.where(rev_qy >= 0.0, 2.0, -3.0)))
        + np.where(eps_qy >= 30.0, 9.0, np.where(eps_qy >= 15.0, 5.5, np.where(eps_qy >= 0.0, 2.0, -3.0)))
        + 5.0 * rk_sciss + 4.0 * pre_pos
    )
    s3_ov = (
        np.where(cma60 <= -0.08, 12.0, np.where(cma60 <= 0.0, 8.0, np.where(cma60 <= 0.12, 3.0, -4.0)))
        + np.where(r20_pre < -0.05, 11.0, np.where(r20_pre <= 0.06, 6.0, np.where(r20_pre <= 0.20, 1.0, -8.0)))
    )
    s3_ela = 11.0 * np.maximum(rk_sw3_v3, rk_sw2_v3) + 5.0 * rk_in3_r5 + np.where(is_20, 7.0, 0.0)
    s3_liq = (
        np.where(amt20 >= 5.0, 6.0, 3.0)
        + np.where((fmv >= 100.0) & (fmv <= 800.0), 5.0, 2.5)
        + 4.0 * rk_anti_exh
        + np.where((amt_spk >= 1.10) & (amt_spk <= 2.20), 6.0, 2.0)
        + np.where(is_20 & (r1 >= 0.06), 6.0, np.where(r1 >= 0.035, 5.0, 2.0))
    )
    _pack("S3_PolicyEvent", e3, s3_fnd + s3_ov + s3_ela + s3_liq + red_penalty)

    # =========================================================================
    # S4_FreshFaceRotation: V3-P2 反重筹码新面孔 + 0.5-4年次新拐点轮动
    # - Strictly GrowthTech + Energy/Cycle/Aero (sw2_cls in 1, 2)
    # - Powered by V3-P2 3-era verified steel trio:
    #   fresh_ipo_sweet_inflect + anti_retail_pump_and_exhaust + fund_lowbase_climb (semi-annual full holdings!)
    # =========================================================================
    e4 = (
        rt_clean
        & (ldays >= 90)
        & ((sw2_cls == 1) | (sw2_cls == 2))
        & (hp_semi <= 14.0)
        & (~od_doubled_dist) & (~od_retail_blowoff)
        & (rk_sw3_v3 >= 0.65) & sw3_ab20 & (sw3_ex20 >= 0.015)
        & ((rk_in3_r20 >= 0.50) | (rk_in3_r5 >= 0.65))
        & (cma20 >= -0.02) & (cma20 <= 0.18) & (cma120 >= -0.03) & (r20 <= 0.35)
        & (fmv >= 50.0) & ((amt20 >= 2.0) | ((amt20 >= 1.6) & (amt5 >= 2.0))) & (amt20_60 >= 0.80)
        & (zt_5d <= 1) & (amt_spk < 2.80)
        & (~(xq_cov & (xq_cnt >= 16.0)))
    )
    is_young = ((ldays >= 120) & (ldays <= 980)).astype(np.float32)
    s4_ign = 14.0 * rk_sw3_v3 + 8.0 * rk_sw3_ex + 6.0 * rk_diff40
    s4_frsh = (
        11.0 * rk_fresh_ipo + 10.0 * rk_low_climb + 9.0 * rk_anti_exh
        + 3.0 * is_young + anti_xq_adj
    )
    s4_fnd = 8.0 * rk_inflect_p2 + 6.0 * rk_sciss + 4.0 * rk_dbl_inf
    s4_brk = (
        7.0 * rk_in3_r20 + 6.0 * rk_in3_r5 + 4.0 * rk_noclim20
        + np.where((amt_spk >= 1.15) & (amt_spk <= 2.50) & (r1 > 0.0), 4.0, 1.0)
    )
    _pack("S4_FreshFaceRotation", e4, s4_ign + s4_frsh + s4_fnd + s4_brk + red_penalty)

    return candidates, full_scores
