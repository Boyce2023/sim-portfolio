#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_atomic_scorers.py — Zero-Shell Pure Physical Atomic Scorers (D1..D5, Low-RSS float32).

STRICTLY ZERO LEGACY SHELLS (sc_orig, score_s1_v3, score_s3_c, orig_sc, V3.3).
STRICTLY ZERO YFINANCE. 100% RELATIVE MONETARY UNITS. ZERO BULL-MARKET PENALTY.
Uses continuous 0.1-pt piecewise-linear `pwl(...)` curves on empirically validated PIT atoms.
"""
from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np
import pandas as pd

from w8_common import CACHE_DIR, load_parquet_sharded, pwl

assert "yfinance" not in sys.modules, "D12 VIOLATION"

FORBIDDEN_OLD_SHELLS = frozenset({
    "sc_orig", "score_s1_v3", "score_s3_c", "orig_sc",
    "sc_C_sector_leader", "sc_w6b_base", "v33_score", "pool_s1", "pool_s2",
})

ACTIVE_1A_COLS = [
    "date", "code6", "sig_ti", "j", "buyable_t1o", "reg_risk_10d",
    "is_zt", "is_yizi", "is_20cm", "streak", "ret", "ret_5d", "ret_20d", "ret_60d",
    "dist_ma20", "dist_ma60", "ma_bull_align", "ma20_gt_ma60",
    "prev_pos_60d_box", "dd_from_20d_high", "hr30_t", "brk_180d", "sw2_r5", "sw2_r20",
    "sw2_dd120", "intra_sw2_rk_r1", "intra_sw2_rk_r20", "days_since_prev_zt",
    "stk_amt_mkt_bps", "stk_rfmv_mkt_ratio", "stk_amt_vs_ma20", "real_turn",
    "stk_lhb_inst_to_amt", "stk_lhb_inst_10d_to_amt20", "fund_cnt",
    "ew_r5", "ew_dd20", "csi300_dd60", "csi300_dd120", "mkt_amt_jump", "mkt_zt20_cnt",
    "lhb_lasa_buy_pct", "lhb_lasa_5d_max", "climax_mine",
]

ACTIVE_1B_COLS = [
    "tox_90d_t1_0925", "pol_dom_5d", "pol_crack_5d", "pol_aligned_score", "pol_macro_shock",
    "pol_rescue_10d", "pol_liq_5d", "us_cid", "us_chain_r1", "us_scissor_20d", "us_scissor_60d",
    "us_chain_ex20", "t2_dual_t4", "t2_bsub_t4", "t2_bsub_bcn08", "t2_bcn_rel_mkt_2d",
    "t2_bsub_sp2", "t2_bsub_cold_ign", "kpl_best_cold_ign", "t2_bsub_ext_zt_sh",
    "t2_sw2_ext_yizi_cnt", "ix_sp_x_lowpos60", "ix_rel_lag_10d", "stk_seal_to_fmv_pct",
    "intra_sub_fb_time_rk", "intra_kpl_fb_time_rk", "t2_any_brk",
]


def load_atomic_feat_df(mode: str, include_str: bool = False) -> pd.DataFrame:
    c1a = ACTIVE_1A_COLS + (["name", "sw2"] if include_str else [])
    a = load_parquet_sharded(CACHE_DIR / f"w8_feat_1a_{mode}.parquet", columns=c1a)
    b = load_parquet_sharded(CACHE_DIR / f"w8_feat_1b_{mode}.parquet", columns=ACTIVE_1B_COLS)
    assert len(a) == len(b), f"Row mismatch 1a={len(a)} vs 1b={len(b)}"
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(a.columns) | set(b.columns)), "OLD SHELL DETECTED!"
    df = pd.concat([a, b], axis=1)
    del a, b
    gc.collect()
    return df


def _arr(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    v = df[col].to_numpy(np.float32)
    return np.where(np.isfinite(v), v, np.float32(default))


def compute_pure_atomic_components(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Compute pure continuous physical sub-scores without any legacy score/pool."""
    c = cfg or {}
    w_exo = float(c.get("w_exo", 1.0))
    w_wave = float(c.get("w_wave", 1.0))
    w_ign = float(c.get("w_ign", 1.0))
    w_inst = float(c.get("w_inst", 1.0))
    w_dem = float(c.get("w_dem", 1.0))
    is20_w = float(c.get("is20_w", 1.0))
    lasa_cap = float(c.get("lasa_cap", 16.0))
    h_pol = int(c.get("h_pol", 15))
    h_us = int(c.get("h_us", 20))
    h_sg = int(c.get("h_sg", 10))
    h_pb = int(c.get("h_pb", 10))
    h_ign = int(c.get("h_ign", 5))

    buy_ok = (_arr(df, "buyable_t1o") == 1) & (_arr(df, "tox_90d_t1_0925") == 0) & (_arr(df, "reg_risk_10d") == 0) & (_arr(df, "is_yizi") == 0)
    ret = _arr(df, "ret"); r20 = _arr(df, "ret_20d"); r60 = _arr(df, "ret_60d")
    dma20 = _arr(df, "dist_ma20"); dma60 = _arr(df, "dist_ma60")
    pos60 = _arr(df, "prev_pos_60d_box", 0.5); dd20 = _arr(df, "dd_from_20d_high")
    hr30 = _arr(df, "hr30_t", 1.0); brk180 = _arr(df, "brk_180d"); dzt = _arr(df, "days_since_prev_zt", 99.0)
    is_zt = _arr(df, "is_zt"); is20 = _arr(df, "is_20cm"); streak = _arr(df, "streak")
    abps = _arr(df, "stk_amt_mkt_bps"); rfmv_r = _arr(df, "stk_rfmv_mkt_ratio")
    avm20 = _arr(df, "stk_amt_vs_ma20", 1.0); rturn = _arr(df, "real_turn")
    ma_bull = _arr(df, "ma_bull_align"); ma20_60 = _arr(df, "ma20_gt_ma60")
    sw2_r5 = _arr(df, "sw2_r5"); sw2_r20 = _arr(df, "sw2_r20"); sw2_dd120 = _arr(df, "sw2_dd120")
    rk1 = _arr(df, "intra_sw2_rk_r1", 0.5); rk20 = _arr(df, "intra_sw2_rk_r20", 0.5)
    inst = _arr(df, "stk_lhb_inst_to_amt"); inst10 = _arr(df, "stk_lhb_inst_10d_to_amt20"); fc = _arr(df, "fund_cnt")
    ew_r5 = _arr(df, "ew_r5"); ew_dd20 = _arr(df, "ew_dd20"); c3_dd120 = _arr(df, "csi300_dd120")
    mkt_dd = np.minimum(ew_dd20, c3_dd120 * 0.6); mkt_zt20 = _arr(df, "mkt_zt20_cnt")
    lasa = _arr(df, "lhb_lasa_buy_pct"); lasa5 = _arr(df, "lhb_lasa_5d_max"); climax = _arr(df, "climax_mine")
    pol_dom = _arr(df, "pol_dom_5d"); mshk = _arr(df, "pol_macro_shock"); pol_crk = _arr(df, "pol_crack_5d")
    pol_res10 = _arr(df, "pol_rescue_10d"); pol_liq5 = _arr(df, "pol_liq_5d")
    ucid = _arr(df, "us_cid", -1.0); usc20 = _arr(df, "us_scissor_20d"); usc60 = _arr(df, "us_scissor_60d")
    uex20 = _arr(df, "us_chain_ex20"); ur1 = _arr(df, "us_chain_r1")
    t4 = _arr(df, "t2_dual_t4", 40.0); t4_b = _arr(df, "t2_bsub_t4", 40.0)
    bcn = _arr(df, "t2_bsub_bcn08"); bcn_mkt = _arr(df, "t2_bcn_rel_mkt_2d"); sp2 = _arr(df, "t2_bsub_sp2")
    cold_max = np.maximum(_arr(df, "t2_bsub_cold_ign"), _arr(df, "kpl_best_cold_ign"))
    ext_zt = _arr(df, "t2_bsub_ext_zt_sh"); ix_sp = _arr(df, "ix_sp_x_lowpos60"); seal_fmv = _arr(df, "stk_seal_to_fmv_pct")
    sub_fb_rk = _arr(df, "intra_sub_fb_time_rk", 99.0); kpl_fb_rk = _arr(df, "intra_kpl_fb_time_rk", 99.0)
    brk = _arr(df, "t2_any_brk")

    demine = w_dem * (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + climax * -9.0 + brk * -3.5 + pwl(pol_crk, [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    safe = buy_ok & ((lasa <= lasa_cap) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    inst_bonus = w_inst * (pwl(inst, [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(inst10, [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0]))

    # 1) Policy Market-Bottom Reversal (IS_sp=+1.000, VAL_sp=+1.000)
    pol_elig = safe & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0)) & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (ret >= 0.035) & (is_zt == 0) & (rk1 >= 0.88) & (fc >= 8.0) & (rturn <= 18.0)
    sc_pol = np.where(
        pol_elig,
        w_exo * (
            pwl(mshk, [0.2, 0.5, 1.0, 1.8], [10.0, 22.0, 34.0, 42.0]) + pwl(pol_liq5, [0.0, 1.0, 2.0], [0.0, 10.0, 16.0])
            + pwl(pol_res10, [0.0, 1.0, 3.0], [0.0, 8.0, 15.0]) + pwl(pol_dom, [0.0, 1.0, 3.0], [0.0, 3.0, 6.0])
            + pwl(-c3_dd120, [0.03, 0.08, 0.16], [5.0, 16.0, 24.0]) + pwl(-sw2_dd120, [0.04, 0.12, 0.25], [2.0, 8.0, 14.0])
        )
        + pwl(pos60, [0.05, 0.30, 0.58], [16.0, 9.0, 0.0]) + pwl(fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
        + is20 * (10.0 * is20_w) + pwl(rturn, [3.0, 10.0, 18.0], [4.0, 0.0, -6.0]) + inst_bonus * 0.5 + demine,
        -1e9,
    )

    # 2) US Overnight Scissor Catch-Up (IS_sp=+0.714, VAL_sp=+0.943)
    us_elig = (
        safe & (abps >= 4.5) & (ucid >= 0) & ((usc20 >= 0.06) | (usc60 >= 0.12)) & (uex20 >= 0.05)
        & (r20 <= 0.10) & (ret >= 0.03) & (is_zt == 0) & (rk1 >= 0.85) & (avm20 >= 1.15) & (rturn <= 22.0)
        & ((ew_r5 >= -0.002) | (ur1 >= 0.04))
    )
    sc_us = np.where(
        us_elig,
        w_exo * (
            pwl(usc60, [0.05, 0.18, 0.35], [4.0, 18.0, 30.0]) + pwl(usc20, [0.05, 0.14, 0.25], [4.0, 14.0, 22.0])
            + pwl(uex20, [0.05, 0.11, 0.20], [6.0, 15.0, 22.0]) + pwl(sp2, [0.05, 0.25, 0.50], [0.0, 8.0, 14.0])
            + pwl(-c3_dd120, [0.0, 0.08, 0.16], [0.0, 10.0, 18.0])
        )
        + pwl(pos60, [0.10, 0.40, 0.70], [14.0, 7.0, 0.0]) + pwl(rturn, [3.0, 10.0, 22.0], [6.0, 0.0, -8.0])
        + is20 * (10.0 * is20_w) + inst_bonus * 0.5 + demine,
        -1e9,
    )

    # 3A) Mainwave Breakout Dragon SG_v4 (IS_sp=+0.943, VAL_sp=+0.600)
    sg_elig = (
        safe & (abps >= 4.5) & (ma_bull == 1) & (rk20 >= 0.90) & (rk1 >= 0.84) & (brk180 >= 0.88)
        & (r20 >= 0.18) & (r20 <= 0.85) & (r60 >= 0.25) & (sw2_r20 >= 0.02) & (ret >= 0.04) & (ret <= 0.165)
        & (is_zt == 0) & (avm20 >= 1.10) & (avm20 <= 2.80) & (rturn <= 25.0) & (dma60 <= 0.65) & (fc >= 4.0)
    )
    sc_sg = np.where(
        sg_elig,
        w_wave * (
            pwl(brk180, [0.88, 0.95, 1.00], [4.0, 14.0, 22.0]) + pwl(sw2_r20, [0.02, 0.08, 0.18], [6.0, 15.0, 22.0])
            + pwl(r20, [0.18, 0.35, 0.60, 0.85], [10.0, 16.0, 12.0, 2.0]) + pwl(dma60, [0.10, 0.28, 0.45, 0.65], [12.0, 12.0, 4.0, -8.0])
            + pwl(rturn, [4.0, 10.0, 17.0, 25.0], [10.0, 10.0, 0.0, -10.0]) + pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 15.0])
            + pwl(t4, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0]) + pwl(mkt_zt20, [4.0, 12.0, 24.0], [0.0, 4.0, 8.0])
        )
        + is20 * (15.0 * is20_w) + inst_bonus * 0.6 + demine,
        -1e9,
    )

    # 3B) Mainwave Shrinkage Pullback PB_v4 (IS_sp=+0.314, VAL_sp=+0.600; high tail q92 IS=2.61x)
    pb_elig = (
        safe & (abps >= 4.2) & (ma20_60 == 1) & (rk20 >= 0.88) & (hr30 >= 1.50) & (r60 >= 0.45) & (r20 >= 0.08)
        & (sw2_r20 >= 0.025) & (ret <= 0.045) & (ret >= -0.05) & (is_zt == 0) & (dma20 >= -0.015) & (dma20 <= 0.20)
        & (avm20 >= 0.45) & (avm20 <= 1.15) & (rturn <= 24.0) & (fc >= 5.0)
    )
    sc_pb = np.where(
        pb_elig,
        w_wave * (
            pwl(abps, [4.2, 9.0, 18.0, 30.0], [8.0, 16.0, 14.0, 6.0]) + pwl(avm20, [0.45, 0.72, 1.00, 1.15], [18.0, 14.0, 6.0, 0.0])
            + pwl(sw2_r20, [0.025, 0.10, 0.22], [6.0, 15.0, 20.0]) + pwl(rturn, [3.0, 10.0, 18.0, 24.0], [8.0, 4.0, -4.0, -10.0])
            + pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0]) + pwl(-dd20, [0.05, 0.14, 0.24], [8.0, 15.0, 18.0])
            + pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 14.0]) + pwl(t4, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0])
        )
        + is20 * (16.0 * is20_w) + inst_bonus * 0.5 + demine,
        -1e9,
    )

    # 4) 20cm Cold-Start & Beacon ZT Ignition IGN_v5 (VAL_sp=+0.886, VAL=1.51x..1.75x)
    ign_elig = (
        safe & (is20 == 1) & (is_zt == 1) & (streak == 1) & (abps >= 2.5)
        & (pos60 <= 0.68) & (dma20 <= 0.22) & (rturn <= 26.0)
        & ((cold_max >= 1.0) | (bcn >= 1.0) | (inst >= 0.025))
    )
    sc_ign = np.where(
        ign_elig,
        w_ign * (
            pwl(ix_sp, [0.0, 0.15, 0.35, 0.60], [0.0, 10.0, 20.0, 28.0])
            + pwl(cold_max, [0.0, 1.2, 2.5, 4.5], [0.0, 9.0, 16.0, 22.0])
            + pwl(bcn, [0.0, 1.0, 2.0, 4.0], [0.0, 9.0, 16.0, 22.0])
            + pwl(bcn_mkt, [0.0, 1.0, 2.0, 4.0], [0.0, 4.0, 8.0, 11.0])
            + pwl(t4, [45.0, 62.0, 75.0], [0.0, 8.0, 15.0])
            + ((sub_fb_rk <= 2.0) | (kpl_fb_rk <= 2.0)) * 3.0
            - pwl(seal_fmv, [1.5, 3.5, 7.0], [0.0, 5.0, 12.0])
        )
        + inst_bonus + demine,
        -1e9,
    )

    us_off = float(c.get("us_off", 10.0))
    sc_us_exo = np.where(us_elig, sc_us + us_off, -1e9)
    sc_exo = np.maximum(sc_pol, sc_us_exo)
    hold_exo = np.where(sc_us_exo > sc_pol, h_us, h_pol).astype(np.int16)

    sg_off = float(c.get("sg_off", 0.0))
    pb_off = float(c.get("pb_off", -6.0))
    sc_sg_al = np.where(sg_elig, sc_sg + sg_off, -1e9)
    sc_pb_al = np.where(pb_elig, sc_pb + pb_off, -1e9)
    sc_wave = np.maximum(sc_sg_al, sc_pb_al)
    hold_wave = np.where(sc_pb_al > sc_sg_al, h_pb, h_sg).astype(np.int16)

    ign_off = float(c.get("ign_off", 36.0))
    sc_ign_al = np.where(ign_elig, sc_ign + ign_off, -1e9)
    sc_endo = np.maximum(sc_wave, sc_ign_al)
    hold_endo = np.where(sc_ign_al > sc_wave, h_ign, hold_wave).astype(np.int16)

    pol_off = float(c.get("pol_off", -24.0))
    us_1c_off = float(c.get("us_1c_off", -10.0))
    sc_pol_1c = np.where(pol_elig, sc_pol + pol_off, -1e9)
    sc_us_1c = np.where(us_elig, sc_us + us_1c_off, -1e9)
    sc_1core = np.maximum.reduce([sc_pol_1c, sc_us_1c, sc_endo])
    hold_1core = np.where(
        sc_us_1c >= np.maximum(sc_pol_1c, sc_endo), h_us,
        np.where(sc_pol_1c >= sc_endo, h_pol, hold_endo)
    ).astype(np.int16)

    return {
        "sc_pol": sc_pol.astype(np.float32), "sc_us": sc_us.astype(np.float32),
        "sc_sg": sc_sg.astype(np.float32), "sc_pb": sc_pb.astype(np.float32),
        "sc_ign": sc_ign.astype(np.float32),
        "sc_exo": sc_exo.astype(np.float32), "hold_exo": hold_exo,
        "sc_wave": sc_wave.astype(np.float32), "hold_wave": hold_wave,
        "sc_endo": sc_endo.astype(np.float32), "hold_endo": hold_endo,
        "sc_1core": sc_1core.astype(np.float32), "hold_1core": hold_1core,
    }
