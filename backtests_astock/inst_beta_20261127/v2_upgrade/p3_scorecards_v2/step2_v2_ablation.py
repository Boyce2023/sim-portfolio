#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_v2_ablation.py
Clean IS (2021-2024) & OOS (2025-2026) incremental ablation for InstBeta V2.0:
1) Hard-gate cleanup: removing unprofitable `-U` / deduct_np_ttm<=0 (without turnaround)
2) Replacing static PB/BP residual with Wave 2B f2_cfp_ttm_sw2_pct + f1_dbl_inflect_score
3) Testing EVERY Wave 2B Top factor & Wave 2C 18 orthogonal alt steel ace individually and grouped
4) Testing under BOTH V1.0 infra AND P1 V2_Valve_E (board-independent + Mode_ValveCash) + V2_Ratchet!
Outputs: v2_ablation_audit.csv
"""
from __future__ import annotations
import os, sys, gc, time, subprocess
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common_v2 import (
    W2A_MMAP, W2B_MMAP, W3_CACHE, C1_FAC_DIR, W3_ALT_DIR,
    CACHE_DIR, V2_ALT_DIR, OUT_DIR,
    get_grid_meta, check_mem, rss_mb,
)
from backtest_engine_v2 import (
    MarketArraysV2, simulate_portfolio_v2, compute_era_metrics_v2,
)

ABL_CACHE = f"{CACHE_DIR}/abl_ranks"
os.makedirs(ABL_CACHE, exist_ok=True)

STRATS = [
    "IB1_PolicySurge",
    "IB2_MainTrend",
    "IB3_SubBetaRotation",
    "IB4_USMappingScissor",
    "IB5_SlowBullQuality",
    "IB6_30cmPolicyRocket",
]


def _n2n(x, val=0.0):
    return np.nan_to_num(x, copy=True, nan=val)


def _rk(arr: np.ndarray, mask: np.ndarray, default_val: float = 0.45) -> np.ndarray:
    out = np.full(len(arr), np.float32(default_val), dtype=np.float32)
    ok = mask & np.isfinite(arr)
    k = int(ok.sum())
    if k >= 5:
        out[ok] = (rankdata(arr[ok], method="average") / float(k)).astype(np.float32)
    return out


def build_ablation_rank_cache() -> None:
    """Precompute daily rank matrices over [2021-01-04..2026-11-26] (1429 x 5828) incrementally."""
    flag = f"{ABL_CACHE}/abl_ranks_v2c_ready.flag"
    if os.path.exists(flag):
        print("[step2] Ablation V2C rank cache ready.", flush=True)
        return

    t0 = time.time()
    meta = get_grid_meta()
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    dates = meta["dates_ev"]
    i21 = int(np.searchsorted(dates, "2021-01-04"))
    T_sub = T_e - i21
    map_2a = meta["map_2a_to_2b"]

    trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0 + i21:]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0 + i21:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    is_bj = (bt == 2)
    ldays = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0 + i21:]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0 + i21:]
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0 + i21:]

    hp = np.load(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy", mmap_mode="r")[i21:]
    gm_trap = np.load(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy", mmap_mode="r")[i21:]
    gm_qoq = np.load(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy", mmap_mode="r")[i21:]
    ocf_np = np.load(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy", mmap_mode="r")[i21:]
    np_qoq = np.load(f"{C1_FAC_DIR}/f1_np_qoq.npy", mmap_mode="r")[i21:]

    main_pool = np.zeros((T_sub, N), dtype=bool)
    bj_pool = np.zeros((T_sub, N), dtype=bool)
    for ts in range(T_sub):
        gm_bad = ((_n2n(gm_trap[ts], 0.0) >= 1.0) & (_n2n(ocf_np[ts], 0.5) < 0.0)) | (
            (_n2n(gm_qoq[ts], 0.0) < -5.0) & (_n2n(np_qoq[ts], 0.0) < -20.0) & (_n2n(ocf_np[ts], 0.5) < 0.0)
        )
        rtc = trad[ts] & (~is_st[ts]) & (_n2n(hp[ts], 0.0) < 25.0) & (~gm_bad)
        a20_yi = _n2n(amt20[ts], 0.0) / 1e8
        fv = _n2n(fmv[ts], 0.0)
        ld = _n2n(ldays[ts], 0.0)
        main_pool[ts] = rtc & (~is_bj) & (ld >= 120) & (a20_yi >= 2.0) & (fv >= 50.0)
        bj_pool[ts] = rtc & is_bj & (ld >= 60) & (a20_yi >= 0.5)

    specs = [
        # V1 factors (most already cached from prior step)
        ("v1_cl_qoq", f"{W2B_MMAP}/factors/f1_cl_qoq.npy", "2b", 0.40, 1.0, False),
        ("v1_rev_acc", f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy", "2b", 0.40, 1.0, False),
        ("v1_gp3y", f"{C1_FAC_DIR}/f3_gp_yield_pct_3y.npy", "2b", 0.45, 1.0, False),
        ("v1_sciss", f"{C1_FAC_DIR}/f3_rev_vs_ps_scissor_a03.npy", "2b", 0.45, 1.0, False),
        ("v1_pbroe", f"{C1_FAC_DIR}/f3_cheap_pb_roe_resid.npy", "2b", 0.45, 1.0, False),
        ("v1_fcf", f"{W2B_MMAP}/factors/f1_fcf_to_rev_ttm.npy", "2b", 0.45, 1.0, False),
        ("v1_ocfnp", f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy", "2b", 0.45, 1.0, False),
        ("v1_sw2_lag", f"{W2B_MMAP}/factors/f6_sw2_combo_x_lag20.npy", "2b", 0.45, 1.0, False),
        ("v1_diff40", f"{W2A_MMAP}/factors/f9_l2_diffusion_lag_40d.npy", "2a", 0.45, 1.0, False),
        ("v1_ivol", f"{W2A_MMAP}/factors/f8_neg_ivol_60d.npy", "2a", 0.45, 1.0, False),
        ("v1_noclim120", f"{W2A_MMAP}/factors/f2_no_climax_ratio_120d.npy", "2a", 0.45, 1.0, False),
        ("v1_noclim20", f"{W2A_MMAP}/factors/f2_no_climax_ratio_20d.npy", "2a", 0.45, 1.0, False),
        ("v1_rvc20", f"{W2A_MMAP}/factors/f2_ret_vol_corr_20d.npy", "2a", 0.45, 1.0, False),
        ("v1_w2dry", f"{W2A_MMAP}/factors/f10_wave2_ma30_dry_combo.npy", "2a", 0.40, 1.0, False),
        ("v1_chip250", f"{W2A_MMAP}/factors/f7_chip_conc_250d.npy", "2a", 0.45, 1.0, False),
        ("v1_rzamt", f"{W2B_MMAP}/factors/f4_rzye_to_amt20.npy", "2b", 0.45, 1.0, False),
        ("v1_amt20", f"{W2B_MMAP}/raw/amt20.npy", "raw", 0.40, 1.0, False),
        ("v1_ac_hp", f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy", "2b", 0.50, 1.0, False),
        ("v1_ac_qoq", f"{C1_FAC_DIR}/f6_anti_crowd_cnt_qoq.npy", "2b", 0.50, 1.0, False),
        ("v1_ir", f"{W3_ALT_DIR}/f1_ir_prosperity_score_60d.npy", "2b", 0.45, 1.0, False),
        ("v1_us20", f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy", "2b", 0.40, 1.0, False),
        ("v1_us60", f"{C1_FAC_DIR}/f5_us_lag_scissor_60d.npy", "2b", 0.40, 1.0, False),
        ("v1_aiopt", f"{C1_FAC_DIR}/f5_ai_optic_ex20_x_ai.npy", "2b", 0.40, 1.0, False),
        ("bj_gp", f"{C1_FAC_DIR}/f3_gp_yield_pct_3y.npy", "2b", 0.45, 1.0, True),
        ("bj_rev", f"{C1_FAC_DIR}/f1_rev_q_yoy.npy", "2b", 0.45, 1.0, True),
        ("bj_eps", f"{C1_FAC_DIR}/f1_deduct_eps_yoy.npy", "2b", 0.45, 1.0, True),
        ("bj_cl", f"{W2B_MMAP}/factors/f1_cl_qoq.npy", "2b", 0.45, 1.0, True),
        ("bj_amt", f"{W2B_MMAP}/raw/amt20.npy", "raw", 0.45, 1.0, True),
        ("bj_fmv", f"{W2B_MMAP}/raw/float_mv_yi.npy", "raw", 0.45, 1.0, True),
        ("bj_us", f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy", "2b", 0.45, 1.0, True),
        ("bj_r20", f"{W2B_MMAP}/raw/ret_20d.npy", "raw", 0.45, 1.0, True),
        ("bj_ivol", f"{W2A_MMAP}/factors/f8_neg_ivol_60d.npy", "2a", 0.45, 1.0, True),
        # Wave 2B steel
        ("w2b_cfp_sw2", f"{W2B_MMAP}/factors/f2_cfp_ttm_sw2_pct.npy", "2b", 0.45, 1.0, False),
        ("w2b_dbl_inflect", f"{W2B_MMAP}/factors/f1_dbl_inflect_score.npy", "2b", 0.45, 1.0, False),
        ("w2b_sw3_prosp", f"{W2B_MMAP}/factors/f6_sw3_prosperity_combo.npy", "2b", 0.45, 1.0, False),
        ("w2b_cl_accel", f"{W2B_MMAP}/factors/f1_cl_accel.npy", "2b", 0.45, 1.0, False),
        ("w2b_sw2_x_peg", f"{W2B_MMAP}/factors/f6_sw2_combo_x_stock_peg.npy", "2b", 0.45, 1.0, False),
        ("w2b_rev_ps", f"{W2B_MMAP}/factors/f2_rev_vs_ps_scissors.npy", "2b", 0.45, 1.0, False),
        ("w2b_peg_sw2", f"{W2B_MMAP}/factors/f2_peg_g3_inv_sw2_pct.npy", "2b", 0.45, 1.0, False),
        ("w2b_pre_ep", f"{W2B_MMAP}/factors/f5_pre_implied_ep.npy", "2b", 0.45, 1.0, False),
        ("w2b_bp_sw2", f"{W2B_MMAP}/factors/f2_bp_vs_sw2_med.npy", "2b", 0.45, 1.0, False),
        ("w2b_prep_inv", f"{W2B_MMAP}/factors/f1_prep_inv_scissors.npy", "2b", 0.45, 1.0, False),
        ("bj_cfp_sw2", f"{W2B_MMAP}/factors/f2_cfp_ttm_sw2_pct.npy", "2b", 0.45, 1.0, True),
        ("bj_dbl_inflect", f"{W2B_MMAP}/factors/f1_dbl_inflect_score.npy", "2b", 0.45, 1.0, True),
        # Wave 2C 18 orthogonal steel aces
        ("alt_anti_xq60", f"{V2_ALT_DIR}/f4_xq_cnt_60d.npy", "2b", 0.65, -1.0, False),
        ("alt_anti_concept", f"{V2_ALT_DIR}/f5_etf_all_concept_cnt_t1.npy", "2b", 0.55, -1.0, False),
        ("alt_anti_fn20", f"{V2_ALT_DIR}/f4_fn_net_sent_20d.npy", "2b", 0.55, -1.0, False),
        ("alt_anti_p3_pol120", f"{V2_ALT_DIR}/f6_p3_net_pol_120d.npy", "2b", 0.55, -1.0, False),
        ("alt_anti_stk_etf60", f"{V2_ALT_DIR}/f5_stk_minus_pri_etf_60d_t1.npy", "2b", 0.50, -1.0, False),
        ("alt_anti_etf20", f"{V2_ALT_DIR}/f5_etf_pri_ret_20d_t1.npy", "2b", 0.50, -1.0, False),
        ("alt_anti_ir_br20", f"{V2_ALT_DIR}/f1_ir_breadth_in_sw2_20d.npy", "2b", 0.50, -1.0, False),
        ("alt_sw1_pre20", f"{V2_ALT_DIR}/f4_sw1_pre_pos_rate_20d.npy", "2b", 0.45, 1.0, False),
        ("alt_vix_tech", f"{V2_ALT_DIR}/f6_rd049_us_vix_x_tech.npy", "2b", 0.45, 1.0, False),
        ("alt_np_streak", f"{V2_ALT_DIR}/f1_np_accel_streak.npy", "2b", 0.45, 1.0, False),
        ("alt_rev_q_ttm", f"{V2_ALT_DIR}/f1_rev_q_vs_ttm_accel.npy", "2b", 0.45, 1.0, False),
        ("alt_ir_ind_rk", f"{V2_ALT_DIR}/f1_ir_prosperity_ind_rank_60d.npy", "2b", 0.45, 1.0, False),
        ("alt_comm_zb_tech", f"{V2_ALT_DIR}/f6_comm_zb_ret20_x_tech.npy", "2b", 0.50, -1.0, False),
        ("alt_top10_free_qoq", f"{V2_ALT_DIR}/f3_top10_free_qoq.npy", "2b", 0.50, 1.0, False),
        ("bj_anti_share", f"{V2_ALT_DIR}/f5_bj_amt_share_t1.npy", "2b", 0.50, -1.0, True),
        ("bj_vs_20cm_lag5", f"{V2_ALT_DIR}/f5_stk_vs_20cm_leader_lag_5d.npy", "2b", 0.50, 1.0, True),
    ]

    for key, path, kind, dval, sign, use_bj in specs:
        out_p = f"{ABL_CACHE}/{key}.npy"
        if os.path.exists(out_p):
            continue
        arr_raw = np.load(path, mmap_mode="r")
        if kind == "raw":
            src = arr_raw[i0 + i21:]
        elif kind == "2a":
            src2a = arr_raw[i21:]
            src = np.full((T_sub, N), np.nan, dtype=np.float32)
            src[:, map_2a] = src2a
            del src2a
        else:
            src = arr_raw[i21:]

        out = np.full((T_sub, N), np.float32(dval), dtype=np.float32)
        pmask = bj_pool if use_bj else main_pool
        for ts in range(T_sub):
            row = src[ts] if sign > 0 else (-src[ts])
            out[ts] = _rk(row, pmask[ts], dval)
        np.save(out_p, out)
        del out, arr_raw
        gc.collect()

    open(flag, "w").write("v2c")
    check_mem("build_ablation_rank_cache_v2c")
    print(f"[step2] Rank cache ready in {time.time()-t0:.1f}s", flush=True)


def run_ablation_suite() -> None:
    t0 = time.time()
    meta = get_grid_meta()
    mkt = MarketArraysV2(meta)
    dates = meta["dates_ev"]
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    i21 = int(np.searchsorted(dates, "2021-01-04"))
    T_sub = T_e - i21
    tickers = meta["tickers_2b"]

    reg = mkt.mkt_panel
    drv = reg["driver_regime"].fillna("NON_BETA").to_numpy()
    pace = reg["pace_regime"].fillna("DEFENSIVE_FLAT").to_numpy()
    v1_beta_on = (reg["is_beta_on"].fillna(0).to_numpy() == 1)
    mkt_rat = reg["mkt_amt_ratio20"].fillna(1.0).to_numpy()
    bj = np.load(f"{W3_CACHE}/bj30_regime.npz")
    bj_amt, bj_r5 = bj["bj30_amt_yi"], bj["bj30_ew_ret_5d"]

    reg_v1 = {
        "IB1_PolicySurge": np.isin(pace, ["SURGE_WEEK1", "WAVE2_REIGNITE"]) | (v1_beta_on & (mkt_rat >= 1.25)),
        "IB2_MainTrend": v1_beta_on.copy(),
        "IB3_SubBetaRotation": v1_beta_on.copy(),
        "IB4_USMappingScissor": v1_beta_on.copy(),
        "IB5_SlowBullQuality": v1_beta_on & np.isin(pace, ["SLOW_TREND_BULL", "WAVE2_REIGNITE", "DEFENSIVE_FLAT"]),
        "IB6_30cmPolicyRocket": (
            (dates >= "2021-11-15") & v1_beta_on & (~np.isin(pace, ["MANIA_BULL", "SLOW_TREND_BULL"]))
            & ((np.isin(drv, ["POLICY_LIQUIDITY", "DUAL_ENGINE"]) & np.isin(pace, ["SURGE_WEEK1", "WAVE2_REIGNITE"]))
               | ((bj_amt >= 80.0) & (_n2n(bj_r5, -1.0) >= 0.03)))
        ),
    }

    # P1 V2_Valve_E (board-independent!) + fast_lane
    ve_any = (reg["valve_e"].fillna(0).to_numpy() == 1)
    ve_30 = (reg["valve_e_30cm"].fillna(0).to_numpy() == 1)
    fast_ln = (reg["policy_rev_fast_lane"].fillna(0).to_numpy() == 1)
    va = (reg["valve_a"].fillna(0).to_numpy() == 1)
    reg_v2 = {
        "IB1_PolicySurge": fast_ln | (ve_any & (np.isin(pace, ["SURGE_WEEK1", "WAVE2_REIGNITE"]) | (mkt_rat >= 1.25))),
        "IB2_MainTrend": ve_any.copy(),
        "IB3_SubBetaRotation": ve_any.copy(),
        "IB4_USMappingScissor": (reg["valve_e_20cm"].fillna(0).to_numpy() == 1) | ve_any,
        "IB5_SlowBullQuality": va & np.isin(pace, ["SLOW_TREND_BULL", "DEFENSIVE_FLAT", "WAVE2_REIGNITE"]),
        "IB6_30cmPolicyRocket": ve_30.copy(),
    }

    trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0 + i21:]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0 + i21:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    is_bj = (bt == 2)
    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers])
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers])
    is_20 = is_kcb | is_cyb

    ldays = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0 + i21:]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0 + i21:]
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0 + i21:]
    amt20_60 = np.load(f"{W3_CACHE}/amt20_60_ratio.npy", mmap_mode="r")[i21:]
    amt_spk = np.load(f"{W3_CACHE}/amt_spike_t0.npy", mmap_mode="r")[i21:]
    zt_5d = np.load(f"{W3_CACHE}/zt_cnt_5d.npy", mmap_mode="r")[i21:]
    r1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0 + i21:]
    r20_pre = np.load(f"{W3_CACHE}/ret_20d_pre.npy", mmap_mode="r")[i21:]
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0 + i21:]
    ma20 = np.load(f"{W3_CACHE}/ma_20.npy", mmap_mode="r")[i21:]
    ma60 = np.load(f"{W3_CACHE}/ma_60.npy", mmap_mode="r")[i21:]

    hp = np.load(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy", mmap_mode="r")[i21:]
    gm_trap = np.load(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy", mmap_mode="r")[i21:]
    gm_qoq = np.load(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy", mmap_mode="r")[i21:]
    ocf_np = np.load(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy", mmap_mode="r")[i21:]
    np_qoq = np.load(f"{C1_FAC_DIR}/f1_np_qoq.npy", mmap_mode="r")[i21:]
    unprof = np.load(f"{CACHE_DIR}/is_unprofitable_pit.npy", mmap_mode="r")[i21:]

    sw3_sc = np.load(f"{W3_CACHE}/sw3_ignit_score.npy", mmap_mode="r")[i21:]
    sw2_sc = np.load(f"{W3_CACHE}/sw2_sector_score.npy", mmap_mode="r")[i21:]
    in3_r20 = np.load(f"{W3_CACHE}/in_sw3_ret20_rank.npy", mmap_mode="r")[i21:]
    in3_r5 = np.load(f"{W3_CACHE}/in_sw3_ret5_rank.npy", mmap_mode="r")[i21:]
    in3_fmv = np.load(f"{W3_CACHE}/in_sw3_fmv_rank.npy", mmap_mode="r")[i21:]
    us_cid = np.load(f"{W3_CACHE}/us_chain_id.npy", mmap_mode="r")[i21:]
    us20_raw = np.load(f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy", mmap_mode="r")[i21:]

    lhb60 = np.load(f"{W3_ALT_DIR}/f3_lhb_inst_net_60d_yi.npy", mmap_mode="r")[i21:]
    pre_pos = np.load(f"{C1_FAC_DIR}/f4_pre_pos_60d.npy", mmap_mode="r")[i21:]
    not_ctr = np.load(f"{W3_ALT_DIR}/f2_not_contract_60d.npy", mmap_mode="r")[i21:]
    rev_qy = np.load(f"{C1_FAC_DIR}/f1_rev_q_yoy.npy", mmap_mode="r")[i21:]
    eps_qy = np.load(f"{C1_FAC_DIR}/f1_deduct_eps_yoy.npy", mmap_mode="r")[i21:]
    xq60_raw = np.load(f"{V2_ALT_DIR}/f4_xq_cnt_60d.npy", mmap_mode="r")[i21:]
    us_chain_flg = np.load(f"{V2_ALT_DIR}/f6_us_in_chain_flag.npy", mmap_mode="r")[i21:]

    rk_files = [f for f in os.listdir(ABL_CACHE) if f.endswith(".npy")]
    R = {f[:-4]: np.load(f"{ABL_CACHE}/{f}", mmap_mode="r") for f in rk_files}

    e1_m = np.zeros((T_sub, N), dtype=bool)
    e2_m = np.zeros((T_sub, N), dtype=bool)
    e3_m = np.zeros((T_sub, N), dtype=bool)
    e4_m = np.zeros((T_sub, N), dtype=bool)
    e5_m = np.zeros((T_sub, N), dtype=bool)
    e6_m = np.zeros((T_sub, N), dtype=bool)
    base_sc = {s: np.full((T_sub, N), -1e4, dtype=np.float32) for s in STRATS}

    print("[step2] Precomputing V1 base scores across 1429 days...", flush=True)
    for ts in range(T_sub):
        r1 = _n2n(r1d[ts], 0.0)
        zt_thr = np.where(is_bj, 0.295, np.where(is_20, 0.195, 0.095))
        is_zt = _n2n(r1d[ts], -1.0) >= zt_thr
        ld = _n2n(ldays[ts], 0.0)
        fv = _n2n(fmv[ts], 0.0)
        a20 = _n2n(amt20[ts], 0.0) / 1e8
        a2060 = _n2n(amt20_60[ts], 0.8)
        aspk = _n2n(amt_spk[ts], 1.0)
        z5 = _n2n(zt_5d[ts], 0)
        r20p = _n2n(r20_pre[ts], 0.0)
        c_t, m20, m60 = ac[ts], ma20[ts], ma60[ts]
        cm20 = np.where((m20 > 0) & np.isfinite(c_t), c_t / m20 - 1.0, -1.0)
        cm60 = np.where((m60 > 0) & np.isfinite(c_t), c_t / m60 - 1.0, -1.0)

        gmt = _n2n(gm_trap[ts], 0.0)
        gmq = _n2n(gm_qoq[ts], 0.0)
        onp = _n2n(ocf_np[ts], 0.5)
        npq = _n2n(np_qoq[ts], 0.0)
        gmbad = ((gmt >= 1.0) & (onp < 0.0)) | ((gmq < -5.0) & (npq < -20.0) & (onp < 0.0))
        rtc = trad[ts] & (~is_st[ts]) & (_n2n(hp[ts], 0.0) < 25.0) & (~gmbad)
        rpen = np.where(gmt >= 1.0, -4.0, 0.0) + np.where((gmq < -5.0) & (npq < -20.0), -8.0, 0.0)

        rk_sw3 = np.clip(_n2n(sw3_sc[ts], 0.35), 0.0, 1.0)
        rk_sw2 = np.clip(_n2n(sw2_sc[ts], 0.35), 0.0, 1.0)
        rk_i3r20 = np.clip(_n2n(in3_r20[ts], 0.35), 0.0, 1.0)
        rk_i3r5 = np.clip(_n2n(in3_r5[ts], 0.35), 0.0, 1.0)
        rk_i3fmv = np.clip(_n2n(in3_fmv[ts], 0.40), 0.0, 1.0)

        lhb = _n2n(lhb60[ts], 0.0)
        ppos = (_n2n(pre_pos[ts], 0.0) > 0.5).astype(np.float32)
        nctr = (_n2n(not_ctr[ts], 0.0) > 0.0).astype(np.float32)
        rqy = _n2n(rev_qy[ts], -999.0)
        eqy = _n2n(eps_qy[ts], -999.0)

        e1_m[ts] = rtc & (~is_bj) & (ld >= 120) & (fv >= 80.0) & (a20 >= 3.0) & (r1 >= 0.02) & (aspk < 2.50)
        e2_m[ts] = rtc & (~is_bj) & (ld >= 120) & ((rk_sw3 >= 0.75) | (rk_sw2 >= 0.80)) & ((rk_i3r20 >= 0.65) | ((rk_i3r5 >= 0.72) & (rk_i3r20 >= 0.50))) & (cm20 >= -0.02) & (a20 >= 3.0) & (a2060 >= 0.70) & (fv >= 60.0) & ((fv >= 100.0) | (rk_i3fmv >= 0.65)) & (z5 <= 2) & (aspk < 3.20)
        e3_m[ts] = rtc & (~is_bj) & (ld >= 120) & (rk_sw3 >= 0.78) & ((rk_i3r20 >= 0.65) | ((rk_i3r5 >= 0.72) & (rk_i3r20 >= 0.50))) & (rk_i3fmv >= 0.40) & (cm20 >= -0.02) & (a20 >= 2.5) & (a2060 >= 0.75) & (fv >= 50.0) & (z5 <= 2) & (aspk < 3.20)
        ucid = _n2n(us_cid[ts], -1).astype(np.int8)
        ul20 = _n2n(us20_raw[ts], -9.0)
        e4_m[ts] = rtc & (~is_bj) & (ld >= 120) & (ucid >= 0) & (ul20 > -0.15) & (cm20 >= -0.03) & (a20 >= 2.5) & (fv >= 60.0) & (z5 <= 2)
        e5_m[ts] = rtc & (~is_bj) & (ld >= 120) & (a20 >= 2.5) & (fv >= 80.0) & (rqy >= 0.0) & (eqy >= -10.0) & (cm60 >= -0.08) & (cm20 >= -0.05) & (z5 <= 1) & (aspk < 2.50)
        e6_m[ts] = rtc & is_bj & (ld >= 60) & (a20 >= 0.5) & (z5 <= 2)

        cnd1 = np.where(is_20, np.where((~is_zt) & (r1 >= 0.08), 8.5, np.where(is_zt, 4.0, 3.5)), np.where((~is_zt) & (r1 >= 0.045), 8.0, np.where(is_zt, 3.5, 3.0)))
        base_sc["IB1_PolicySurge"][ts] = (
            np.where(rqy >= 20, 9.0, np.where(rqy >= 10, 5.5, np.where(rqy >= 0, 2.0, -3.0)))
            + np.where(eqy >= 30, 8.0, np.where(eqy >= 15, 5.0, np.where(eqy >= 0, 2.0, -3.0)))
            + 4.5 * R["v1_sciss"][ts] + 3.5 * ppos
            + 12.0 * np.maximum(rk_sw3, rk_sw2) + 5.0 * rk_i3r20 + np.where(is_20, 5.0, 0.0)
            + np.where(a20 >= 5.0, 6.0, 3.0) + np.where((fv >= 100) & (fv <= 800), 5.0, 2.5) + np.where(lhb >= 0.3, 4.0, np.where(lhb <= -1.0, -3.0, 1.0)) + 3.0 * R["v1_ac_hp"][ts]
            + np.where(cm60 <= -0.08, 11.0, np.where(cm60 <= 0.0, 7.0, np.where(cm60 <= 0.12, 2.5, -4.0)))
            + np.where(r20p < -0.05, 9.0, np.where(r20p <= 0.06, 5.5, np.where(r20p <= 0.20, 1.0, -8.0)))
            + cnd1 + np.where((aspk >= 1.10) & (aspk <= 1.95), 6.5, np.where(aspk < 2.35, 3.5, 1.0)) + rpen
        )
        base_sc["IB2_MainTrend"][ts] = (
            14.0 * rk_sw3 + 8.0 * R["v1_sw2_lag"][ts]
            + 11.0 * rk_i3r20 + 6.0 * rk_i3r5 + np.where((aspk >= 1.10) & (aspk <= 2.60) & (r1 > 0.01), 7.0, np.where(cm60 > 0.0, 3.5, 1.0))
            + 9.0 * R["v1_cl_qoq"][ts] + 6.0 * R["v1_rev_acc"][ts] + 6.0 * np.maximum(R["v1_gp3y"][ts], R["v1_sciss"][ts]) + 3.0 * np.maximum(ppos, nctr)
            + 5.0 * rk_i3fmv + 4.0 * R["v1_amt20"][ts] + 4.0 * R["v1_rzamt"][ts] + 3.0 * R["v1_noclim120"][ts]
            + 6.0 * R["v1_ac_qoq"][ts] + 5.0 * R["v1_ir"][ts] + np.where(lhb > 0.2, 3.0, 0.5) + rpen
        )
        base_sc["IB3_SubBetaRotation"][ts] = (
            19.0 * rk_sw3 + 9.0 * R["v1_sw2_lag"][ts]
            + 12.0 * rk_i3r20 + 7.0 * rk_i3r5 + 5.0 * rk_i3fmv + 4.0 * R["v1_diff40"][ts]
            + 7.5 * R["v1_cl_qoq"][ts] + 5.5 * R["v1_sciss"][ts] + 4.5 * R["v1_rev_acc"][ts] + 2.5 * ppos
            + np.where((aspk >= 1.15) & (aspk <= 2.60) & (r1 > 0.0), 7.5, 2.5) + 4.0 * R["v1_noclim20"][ts] + np.where(a2060 >= 1.0, 2.5, 1.0)
            + 5.0 * R["v1_ac_qoq"][ts] + 3.5 * R["v1_ir"][ts] + np.where(lhb > 0.2, 1.5, 0.0) + rpen
        )
        base_sc["IB4_USMappingScissor"][ts] = (
            16.0 * R["v1_us20"][ts] + 7.0 * R["v1_us60"][ts] + 7.0 * R["v1_aiopt"][ts]
            + 12.0 * R["v1_ac_qoq"][ts] + 8.0 * R["v1_ac_hp"][ts]
            + 8.0 * rk_sw3 + 6.0 * R["v1_rvc20"][ts] + 6.0 * rk_i3r20
            + 7.0 * R["v1_cl_qoq"][ts] + 6.0 * R["v1_rev_acc"][ts] + 5.0 * R["v1_sciss"][ts]
            + 7.0 * R["v1_ivol"][ts] + 5.0 * R["v1_amt20"][ts] + rpen
        )
        base_sc["IB5_SlowBullQuality"][ts] = (
            10.0 * R["v1_gp3y"][ts] + 9.0 * R["v1_sciss"][ts] + 6.0 * R["v1_pbroe"][ts]
            + 9.0 * R["v1_cl_qoq"][ts] + 7.0 * R["v1_fcf"][ts] + 6.0 * R["v1_ocfnp"][ts]
            + 12.0 * R["v1_w2dry"][ts] + 8.0 * R["v1_chip250"][ts]
            + 10.0 * R["v1_ivol"][ts] + 8.0 * R["v1_noclim120"][ts]
            + 9.0 * R["v1_rzamt"][ts] + 6.0 * np.maximum(rk_sw3, rk_sw2) + rpen
        )
        base_sc["IB6_30cmPolicyRocket"][ts] = (
            10.0 * R["bj_gp"][ts] + 8.0 * R["bj_rev"][ts] + 6.0 * R["bj_eps"][ts] + 6.0 * R["bj_cl"][ts]
            + 16.0 * R["bj_amt"][ts] + 9.0 * R["bj_fmv"][ts]
            + 13.0 * R["bj_us"][ts] + 12.0 * rk_sw3
            + 10.0 * R["bj_r20"][ts] + 6.0 * R["bj_ivol"][ts] + np.where((aspk >= 1.15) & (aspk <= 2.80), 4.0, 1.0)
            + np.where(ld >= 120, 3.0, 0.0) + rpen
        )

    masks = {
        "IB1_PolicySurge": e1_m, "IB2_MainTrend": e2_m, "IB3_SubBetaRotation": e3_m,
        "IB4_USMappingScissor": e4_m, "IB5_SlowBullQuality": e5_m, "IB6_30cmPolicyRocket": e6_m,
    }
    V1_EXITS = {
        "IB1_PolicySurge": ("Fixed_20d", (-0.03, 0.05)),
        "IB2_MainTrend": ("MA20_1d", (-0.03, 0.06)),
        "IB3_SubBetaRotation": ("Regime_Defense", (-0.03, 0.06)),
        "IB4_USMappingScissor": ("Trail_12pct", (-0.03, 0.06)),
        "IB5_SlowBullQuality": ("Regime_Defense", (-0.03, 0.05)),
        "IB6_30cmPolicyRocket": ("MA10_1d", (-0.03, 0.08)),
    }

    def eval_variant(variant_name: str, modifier_fn, use_v2_infra: bool = False) -> list[dict]:
        top_by_sid = {s: [(np.empty(0, np.int32), np.empty(0, np.float32)) for _ in range(i21)] for s in STRATS}
        for ts in range(i21, T_e):
            sc_mod, m_mod = modifier_fn(ts - i21)
            for sid in STRATS:
                idx = np.flatnonzero(m_mod[sid])
                if len(idx) == 0:
                    top_by_sid[sid].append((np.empty(0, np.int32), np.empty(0, np.float32)))
                else:
                    vals = sc_mod[sid][idx]
                    ord_i = np.argsort(-vals, kind="mergesort")[:30]
                    top_by_sid[sid].append((idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float32)))

        out_r = []
        reg_use = reg_v2 if use_v2_infra else reg_v1
        for sid in STRATS:
            em_v1, (glo, ghi) = V1_EXITS[sid]
            em = ("V2_Ratchet" if sid != "IB6_30cmPolicyRocket" else "MA10_1d") if use_v2_infra else em_v1
            bdef = reg_v2[sid] if use_v2_infra else mkt.v1_beta_on
            min_sc = 50.0 if use_v2_infra else 10.0
            bc, sc = (0.0060, 0.0065) if sid == "IB6_30cmPolicyRocket" else (0.00125, 0.00175)
            sim = simulate_portfolio_v2(
                mkt, top_by_sid[sid], None, reg_use[sid],
                beta_defense_t=bdef, n_slots=1, exit_mode=em,
                gap_lo=glo, gap_hi=ghi, buy_cost=bc, sell_cost=sc, min_score_entry=min_sc,
                ratchet_cfg={"beta_off_days": 1},
            )
            m5 = compute_era_metrics_v2(sim, mkt, "2021-01-04", "2026-11-26", 1)
            mis = compute_era_metrics_v2(sim, mkt, "2021-01-04", "2024-12-31", 1)
            moos = compute_era_metrics_v2(sim, mkt, "2025-01-02", "2026-11-26", 1)
            out_r.append({
                "variant": variant_name,
                "infra": "V2_ValveE_Ratchet" if use_v2_infra else "V1_Infra",
                "strategy": sid,
                "exit_mode": em,
                "5Y_cagr": m5.get("cagr_pct"), "5Y_mdd": m5.get("mdd_pct"),
                "5Y_sharpe": m5.get("sharpe"), "5Y_calmar": m5.get("calmar"),
                "5Y_win": m5.get("win_pct"), "5Y_n": m5.get("n_trades"),
                "IS_cagr": mis.get("cagr_pct"), "IS_mdd": mis.get("mdd_pct"), "IS_sharpe": mis.get("sharpe"),
                "OOS_cagr": moos.get("cagr_pct"), "OOS_mdd": moos.get("mdd_pct"), "OOS_sharpe": moos.get("sharpe"),
                "ex_top2_5Y": m5.get("ex_top2_trade_comp_pct"),
            })
        return out_r

    def mod_v1_base(tl):
        return {s: base_sc[s][tl] for s in STRATS}, {s: masks[s][tl] for s in STRATS}

    def mod_no_unprof(tl):
        clean_u = (unprof[tl] == 0)
        ms = {s: (masks[s][tl] & clean_u if s != "IB6_30cmPolicyRocket" else masks[s][tl]) for s in STRATS}
        return {s: base_sc[s][tl] for s in STRATS}, ms

    def mod_replace_pb_cfp_dbl(tl):
        sc = {s: base_sc[s][tl].copy() for s in STRATS}
        for s in STRATS[:4]:
            sc[s] += 5.0 * (R["w2b_cfp_sw2"][tl] - 0.5) + 5.0 * (R["w2b_dbl_inflect"][tl] - 0.5)
        sc["IB5_SlowBullQuality"] += -6.0 * R["v1_pbroe"][tl] + 8.0 * R["w2b_cfp_sw2"][tl] + 5.0 * (R["w2b_dbl_inflect"][tl] - 0.5)
        return sc, {s: masks[s][tl] for s in STRATS}

    def make_single_add(rk_key: str, weight: float = 8.0, strats_apply=None):
        st_set = set(strats_apply or STRATS[:5])
        def _fn(tl):
            sc = {s: (base_sc[s][tl] + weight * (R[rk_key][tl] - 0.5) if s in st_set else base_sc[s][tl]) for s in STRATS}
            return sc, {s: masks[s][tl] for s in STRATS}
        return _fn

    def mod_alt_xq_heavy(tl):
        xq_r = R["alt_anti_xq60"][tl]
        fv = _n2n(fmv[tl], 0.0)
        xq_raw = _n2n(xq60_raw[tl], 0.0)
        xq_pen = np.where((fv >= 150.0) & (fv <= 800.0) & (xq_raw >= 25.0), -10.0, np.where(xq_raw >= 30.0, -6.0, 0.0))
        sc = {s: (base_sc[s][tl] + 8.0 * (xq_r - 0.5) + xq_pen if s != "IB6_30cmPolicyRocket" else base_sc[s][tl]) for s in STRATS}
        return sc, {s: masks[s][tl] for s in STRATS}

    def mod_alt_us_chain_flag(tl):
        flg = (_n2n(us_chain_flg[tl], 0.0) > 0.5).astype(np.float32)
        sc = {s: (base_sc[s][tl] + 6.0 * (flg - 0.3) if s != "IB6_30cmPolicyRocket" else base_sc[s][tl]) for s in STRATS}
        return sc, {s: masks[s][tl] for s in STRATS}

    def mod_w2b_all(tl):
        sc = {}
        sc["IB1_PolicySurge"] = base_sc["IB1_PolicySurge"][tl] + 5.0 * (R["w2b_cfp_sw2"][tl] - 0.5) + 5.0 * (R["w2b_dbl_inflect"][tl] - 0.5) + 5.0 * (R["w2b_sw3_prosp"][tl] - 0.5) + 4.0 * (R["v1_rzamt"][tl] - 0.5)
        sc["IB2_MainTrend"] = base_sc["IB2_MainTrend"][tl] + 5.0 * (R["w2b_cfp_sw2"][tl] - 0.5) + 5.0 * (R["w2b_dbl_inflect"][tl] - 0.5) + 5.0 * (R["w2b_sw3_prosp"][tl] - 0.5) + 5.0 * (R["w2b_cl_accel"][tl] - 0.5) + 4.0 * (R["w2b_sw2_x_peg"][tl] - 0.5)
        sc["IB3_SubBetaRotation"] = base_sc["IB3_SubBetaRotation"][tl] + 5.0 * (R["w2b_sw3_prosp"][tl] - 0.5) + 5.0 * (R["w2b_dbl_inflect"][tl] - 0.5) + 4.0 * (R["w2b_cl_accel"][tl] - 0.5) + 4.0 * (R["w2b_sw2_x_peg"][tl] - 0.5) + 4.0 * (R["v1_rzamt"][tl] - 0.5)
        sc["IB4_USMappingScissor"] = base_sc["IB4_USMappingScissor"][tl] + 5.0 * (R["w2b_cfp_sw2"][tl] - 0.5) + 5.0 * (R["w2b_dbl_inflect"][tl] - 0.5) + 5.0 * (R["w2b_sw2_x_peg"][tl] - 0.5) + 4.0 * (R["v1_rzamt"][tl] - 0.5)
        sc["IB5_SlowBullQuality"] = base_sc["IB5_SlowBullQuality"][tl] - 6.0 * R["v1_pbroe"][tl] + 8.0 * R["w2b_cfp_sw2"][tl] + 5.0 * (R["w2b_dbl_inflect"][tl] - 0.5) + 5.0 * (R["w2b_sw2_x_peg"][tl] - 0.5) + 4.0 * (R["w2b_cl_accel"][tl] - 0.5)
        sc["IB6_30cmPolicyRocket"] = base_sc["IB6_30cmPolicyRocket"][tl] + 6.0 * (R["bj_cfp_sw2"][tl] - 0.5) + 5.0 * (R["bj_dbl_inflect"][tl] - 0.5)
        return sc, {s: masks[s][tl] for s in STRATS}

    def mod_w2c_all(tl):
        xq_r = R["alt_anti_xq60"][tl]
        fv = _n2n(fmv[tl], 0.0)
        xq_raw = _n2n(xq60_raw[tl], 0.0)
        xq_pen = np.where((fv >= 150.0) & (fv <= 800.0) & (xq_raw >= 25.0), -8.0, np.where(xq_raw >= 30.0, -5.0, 0.0))
        flg = (_n2n(us_chain_flg[tl], 0.0) > 0.5).astype(np.float32)
        alt_sig = (
            6.0 * (xq_r - 0.5) + xq_pen
            + 5.0 * (R["alt_anti_concept"][tl] - 0.5)
            + 4.0 * (R["alt_anti_fn20"][tl] - 0.5)
            + 4.0 * (R["alt_anti_p3_pol120"][tl] - 0.5)
            + 4.0 * (R["alt_sw1_pre20"][tl] - 0.5)
            + 4.0 * (R["alt_ir_ind_rk"][tl] - 0.5)
            + 3.0 * (R["alt_np_streak"][tl] - 0.5)
            + 4.0 * (R["v1_aiopt"][tl] - 0.5)
            + 3.0 * (flg - 0.3)
        )
        sc = {}
        for s in STRATS:
            if s != "IB6_30cmPolicyRocket":
                sc[s] = base_sc[s][tl] + alt_sig
            else:
                sc[s] = base_sc[s][tl] + 8.0 * (R["bj_anti_share"][tl] - 0.5) + 6.0 * (R["bj_vs_20cm_lag5"][tl] - 0.5)
        return sc, {s: masks[s][tl] for s in STRATS}

    def mod_full_4domain(tl):
        clean_u = (unprof[tl] == 0)
        ms = {s: (masks[s][tl] & clean_u if s != "IB6_30cmPolicyRocket" else masks[s][tl]) for s in STRATS}
        sc_w, _ = mod_w2b_all(tl)
        sc_c, _ = mod_w2c_all(tl)
        sc = {s: sc_w[s] + (sc_c[s] - base_sc[s][tl]) for s in STRATS}
        return sc, ms

    tests = [
        ("00_V1_Base", mod_v1_base, False),
        ("01_Gate_NoUnprofU", mod_no_unprof, False),
        ("02_Val_ReplacePB_CFP_Dbl", mod_replace_pb_cfp_dbl, False),
        ("03_W2B_CFP_SW2", make_single_add("w2b_cfp_sw2", 8.0), False),
        ("04_W2B_DblInflect", make_single_add("w2b_dbl_inflect", 8.0), False),
        ("05_W2B_SW3_Prosp", make_single_add("w2b_sw3_prosp", 8.0), False),
        ("06_W2B_CL_Accel", make_single_add("w2b_cl_accel", 8.0), False),
        ("07_W2B_SW2_x_PEG", make_single_add("w2b_sw2_x_peg", 8.0), False),
        ("08_W2B_MarginLock", make_single_add("v1_rzamt", 8.0), False),
        ("09_W2B_PreImpliedEP", make_single_add("w2b_pre_ep", 8.0), False),
        ("10_W2B_ALL", mod_w2b_all, False),
        ("11_W2C_Xueqiu_AntiCrowd", mod_alt_xq_heavy, False),
        ("12_W2C_Concept_AntiHype", make_single_add("alt_anti_concept", 8.0), False),
        ("13_W2C_FlashNews_AntiSent", make_single_add("alt_anti_fn20", 8.0), False),
        ("14_W2C_P3_NetPol120_Rev", make_single_add("alt_anti_p3_pol120", 8.0), False),
        ("15_W2C_StkMinusETF60_Rev", make_single_add("alt_anti_stk_etf60", 8.0), False),
        ("16_W2C_ETFPriRet20_Rev", make_single_add("alt_anti_etf20", 8.0), False),
        ("17_W2C_IR_Breadth_Rev", make_single_add("alt_anti_ir_br20", 8.0), False),
        ("18_W2C_SW1_PrePos20", make_single_add("alt_sw1_pre20", 8.0), False),
        ("19_W2C_US_Vix_x_Tech", make_single_add("alt_vix_tech", 8.0), False),
        ("20_W2C_AI_Optic_Ex20", make_single_add("v1_aiopt", 8.0), False),
        ("21_W2C_US_ChainFlag", mod_alt_us_chain_flag, False),
        ("22_W2C_NP_AccelStreak", make_single_add("alt_np_streak", 8.0), False),
        ("23_W2C_RevQ_vs_TTM", make_single_add("alt_rev_q_ttm", 8.0), False),
        ("24_W2C_IR_IndRank", make_single_add("alt_ir_ind_rk", 8.0), False),
        ("25_W2C_CommZB_x_Tech", make_single_add("alt_comm_zb_tech", 8.0), False),
        ("26_W2C_Top10_FreeQoQ", make_single_add("alt_top10_free_qoq", 8.0), False),
        ("27_W2C_BJ_Share_Rev", make_single_add("bj_anti_share", 10.0, ["IB6_30cmPolicyRocket"]), False),
        ("28_W2C_BJ_vs_20cmLag5", make_single_add("bj_vs_20cm_lag5", 10.0, ["IB6_30cmPolicyRocket"]), False),
        ("29_W2C_ALL", mod_w2c_all, False),
        ("30_V1Scores_V2Infra", mod_v1_base, True),
        ("31_NoUnprofU_V2Infra", mod_no_unprof, True),
        ("32_W2B_ALL_V2Infra", mod_w2b_all, True),
        ("33_W2C_ALL_V2Infra", mod_w2c_all, True),
        ("34_Full_4Domain_V2Infra", mod_full_4domain, True),
    ]

    all_rows = []
    for vname, mfn, uv2 in tests:
        res_r = eval_variant(vname, mfn, use_v2_infra=uv2)
        all_rows.extend(res_r)
        mean_5y = np.nanmean([r["5Y_cagr"] for r in res_r[:5]])
        mean_is = np.nanmean([r["IS_cagr"] for r in res_r[:5]])
        mean_oos = np.nanmean([r["OOS_cagr"] for r in res_r[:5]])
        mean_cal = np.nanmean([r["5Y_calmar"] or 0 for r in res_r[:5]])
        print(f"  [{vname:26s} | {'V2inf' if uv2 else 'V1inf'}] IB1-5 avg: 5Y={mean_5y:+6.2f}%, IS={mean_is:+6.2f}%, OOS={mean_oos:+6.2f}%, Calmar={mean_cal:.2f}", flush=True)

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(f"{OUT_DIR}/v2_ablation_audit.csv", index=False, encoding="utf-8-sig")
    check_mem("step2 ablation complete")
    print(f"[step2 DONE] Saved {len(df_out)} rows to v2_ablation_audit.csv in {time.time()-t0:.1f}s | RSS={rss_mb():.1f} MB", flush=True)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--build-ranks":
        build_ablation_rank_cache()
        return
    if not os.path.exists(f"{ABL_CACHE}/abl_ranks_v2c_ready.flag"):
        subprocess.run([sys.executable, os.path.abspath(__file__), "--build-ranks"], check=True)
    run_ablation_suite()


if __name__ == "__main__":
    main()
