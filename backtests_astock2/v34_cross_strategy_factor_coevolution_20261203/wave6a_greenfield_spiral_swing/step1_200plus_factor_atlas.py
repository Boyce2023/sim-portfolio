#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_200plus_factor_atlas.py — Strictly IS+VAL_EX924 (<=2025-06-30) 240+ Unique PIT Factor Atlas.

Zero VAULT access (> 2025-06-30 strictly forbidden). Zero fwd_* columns. Zero yfinance.
Evaluates:
  1) Theme-level Table 2 Layer 1 predictive power across SW2 (131) and SUB_THEME (60).
  2) Full-universe deterministic unbiased stock panel (~275k rows across all 1,086 IS+VAL days)
     across 240+ unique PIT factors (Layer 1 SW2, SUB_THEME, Scissors, Transitions, Layer 2
     Relativized Table 1 Stock Factors, and Cross-Layer 2nd-Order Interactions) over H=5/10/15/20d.
Peak RSS <= 1500 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import step0_q8_cube_and_t2_engine as s0  # noqa: E402

CACHE_DIR = WORK_DIR / "_cache"
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def compute_causal_fwd_rets(ti_arr: np.ndarray, jj_arr: np.ndarray, cube: dict[str, Any], horizons: tuple[int, ...] = (5, 10, 15, 20)) -> dict[int, np.ndarray]:
    """Compute strictly causal T+1 Open -> T+1+H Open (with sellable_open LDT deferral) net of 30 bps."""
    T, _ = cube["ao"].shape
    ao = cube["ao"]
    sell_ok = cube["sellable_open"]
    n = len(ti_arr)
    out = {h: np.full(n, np.nan, dtype=np.float32) for h in horizons}
    ent_t = ti_arr + 1
    valid_ent = ent_t < T - 1
    p_in = np.where(valid_ent, ao[np.minimum(ent_t, T - 1), jj_arr], np.nan)
    valid_ent &= np.isfinite(p_in) & (p_in > 0)

    for H in horizons:
        res = np.full(n, np.nan, dtype=np.float32)
        for idx in np.flatnonzero(valid_ent):
            t0 = int(ent_t[idx])
            j = int(jj_arr[idx])
            tgt = t0 + H
            if tgt >= T:
                continue
            p_ex = np.nan
            for h_scan in range(tgt, min(T, tgt + 10)):
                if sell_ok[h_scan, j]:
                    v = float(ao[h_scan, j])
                    if np.isfinite(v) and v > 0:
                        p_ex = v
                        break
            if np.isfinite(p_ex) and p_ex > 0:
                res[idx] = np.float32((p_ex / float(p_in[idx])) * (1.0 - 0.00175) / (1.0 + 0.00125) - 1.0)
        out[H] = res
    return out


def compute_market_regime_series(cube: dict[str, Any]) -> np.ndarray:
    """Strictly causal <= t equal-weight A-share market momentum (ew_vs_ma20) from cube."""
    ao = cube["ao"]
    ac = cube["ac_ff"]
    ht = cube["ht"]
    T = len(cube["cal"])
    ew_r1 = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        m = ht[t] & ht[t - 1] & np.isfinite(ac[t]) & np.isfinite(ac[t - 1]) & (ac[t - 1] > 0)
        if m.sum() >= 50:
            r = ac[t, m] / ac[t - 1, m] - 1.0
            ew_r1[t] = float(np.nanmean(np.clip(r, -0.22, 0.22)))
    idx = np.cumprod(1.0 + ew_r1)
    ma20 = pd.Series(idx).rolling(20, min_periods=5).mean().to_numpy()
    return (idx / np.maximum(ma20, 1e-9) - 1.0).astype(np.float32)


def attach_t2_and_engineer_features(df: pd.DataFrame, ctx: dict[str, Any], cube: dict[str, Any], mkt_ew20: np.ndarray) -> pd.DataFrame:
    """Attach decomposed Layer 1 Table 2 (SW2 + BestSUB + MaxSUB + Dual + Scissors) + Layer 2 Stock + Interactions."""
    d2i, c2j = ctx["d2i"], ctx["c2j"]
    ti = df["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    jj = df["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    ti_k = np.where(ok, ti, 0)
    jj_k = np.where(ok, jj, 0)

    sw2_idx = np.where(ok, ctx["stock_sw2"][ti_k, jj_k], -1).astype(np.int32)
    has_sw2 = sw2_idx >= 0
    sw2_s = np.where(has_sw2, sw2_idx, 0)

    K_sub = len(ctx["sub_ids"])
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    mask_u64 = np.where(ok, ctx["sub_mask"][ti_k, jj_k], np.uint64(0))
    mem = (mask_u64[:, None] & bits[None, :]) != 0
    sub_m = ctx["sub_mats"]
    sw2_m = ctx["sw2_mats"]

    sub_nconst = np.nan_to_num(sub_m["n_const"][ti_k], nan=0.0)
    mem_act = mem & (sub_nconst >= 5.0)
    mem_eff = np.where(mem_act.any(axis=1)[:, None], mem_act, mem)
    has_sub = mem_eff.any(axis=1)

    # Neutral decomposed SUB_THEME selection (WITHOUT touching score_track4_reflex!):
    # Rank stock's active SUB_THEMEs by balanced flow + spiral + breadth activity
    sub_rank_key = (
        np.clip(np.nan_to_num(sub_m["F_rel_spread_ratio_2d"][ti_k], nan=0.0), -1.0, 2.0) * 2.0
        + np.nan_to_num(sub_m["rk_amt_sh_2d_chg"][ti_k], nan=0.5) * 1.5
        + np.clip(np.nan_to_num(sub_m["F_news_to_flow_spiral"][ti_k], nan=0.0), 0.0, 3.0) * 0.6
        + np.clip(np.nan_to_num(sub_m["F_catalyst_waves_10d"][ti_k], nan=0.0), 0.0, 5.0) * 0.25
        - (np.nan_to_num(sub_m["q_code"][ti_k], nan=0.0) == 3.0).astype(np.float32) * 1.5
        - (np.nan_to_num(sub_m["F_spiral_break_alert"][ti_k], nan=0.0) > 0.5).astype(np.float32) * 0.8
    )
    b_idx = np.argmax(np.where(mem_eff, sub_rank_key, -1e9), axis=1)

    feats: dict[str, np.ndarray] = {}
    feats["t2_has_sw2"] = has_sw2.astype(np.float32)
    feats["t2_has_sub"] = has_sub.astype(np.float32)
    feats["t2_sub_cnt"] = mem_eff.sum(axis=1).astype(np.float32)
    feats["t2_mkt_amt_yi"] = ctx["mkt_amt_day"][ti_k].astype(np.float32)
    feats["mkt_ew_vs_ma20"] = mkt_ew20[ti_k].astype(np.float32)

    def _sw2(col: str, dflt: float = 0.0) -> np.ndarray:
        v = np.where(has_sw2, sw2_m[col][ti_k, sw2_s], dflt).astype(np.float32)
        return np.where(np.isfinite(v), v, dflt).astype(np.float32)

    def _bsub(col: str, dflt: float = 0.0) -> np.ndarray:
        vs = sub_m[col][ti_k, b_idx]
        vw = sw2_m[col][ti_k, sw2_s]
        v = np.where(has_sub, vs, np.where(has_sw2, vw, dflt)).astype(np.float32)
        return np.where(np.isfinite(v), v, dflt).astype(np.float32)

    def _sub_agg(col: str, mode: str = "max", dflt: float = 0.0) -> np.ndarray:
        mat = np.where(np.isfinite(sub_m[col][ti_k]), sub_m[col][ti_k], dflt)
        if mode == "max":
            v = np.where(mem_eff, mat, -1e9).max(axis=1)
        elif mode == "min":
            v = np.where(mem_eff, mat, 1e9).min(axis=1)
        else:
            v = np.where(mem_eff, mat, 0.0).sum(axis=1) / np.maximum(mem_eff.sum(axis=1), 1)
        return np.where(has_sub, v, _sw2(col, dflt)).astype(np.float32)

    # All 6 Physical Sub-Engines across SW2, BestSUB, Dual
    t2_cols = [
        ("amt_sh", "amt_share", 0.0), ("amt_surge", "amt_surge_20d", 1.0),
        ("amt_sh1d", "F_amt_share_1d_chg", 0.0), ("amt_sh2d", "F_amt_share_2d_chg", 0.0), ("amt_sh5d", "amt_sh_5d_chg", 0.0),
        ("sp1", "F_up_dn_spread_ratio", 0.0), ("sp2", "F_up_dn_spread_ratio_2d", 0.0), ("sp2_bps", "F_up_dn_spread_2d_bps", 0.0),
        ("rel_updn_bps", "rel_up_dn_bps", 0.0),
        ("rsp1", "F_rel_spread_ratio", 0.0), ("rsp2", "F_rel_spread_ratio_2d", 0.0),
        ("rk_amt_sh", "rk_amt_sh_2d_chg", 0.5), ("rk_sp2", "rk_spread_2d", 0.5), ("rk_rel2", "rk_rel_2d", 0.5), ("rk_rot", "rk_rot_vel", 0.5),
        ("bc_up", "F_big_core_up", 0.0), ("bc_up5", "F_big_core_up5", 0.0), ("bc_dn", "F_big_core_dn", 0.0),
        ("bc_net", "F_big_core_net", 0.0), ("bc_up2", "F_big_core_up_2d", 0.0), ("bc_net_rate", "big_core_net_rate", 0.0),
        ("zt1", "F_zt_1d", 0.0), ("zt2", "F_zt_breadth_2d", 0.0), ("zt2_rate", "zt_rate_2d", 0.0),
        ("el20_2d", "F_20cm_elastic_cnt_2d", 0.0), ("early_r", "F_early_seal_ratio_2d", 0.0), ("consec_zt", "F_consec_zt_2d", 0.0),
        ("lhb_cnt", "F_lhb_inst_cnt_2d", 0.0), ("lhb_net_bps", "rel_lhb_net_bps", 0.0), ("lhb_net5_bps", "lhb_net_5d_bps", 0.0),
        ("bcn08", "F_beacon_20cm_08_cnt_2d", 0.0), ("bcn05", "F_beacon_20cm_05_cnt_2d", 0.0),
        ("bcn08_bps", "rel_bcn08_net_bps", 0.0), ("bcn08_5d", "bcn08_5d_sum", 0.0),
        ("margin_chg", "F_margin_net_2d_chg", 0.0),
        ("rel1", "F_rel_strength_1d", 0.0), ("rel2", "F_rel_strength_2d", 0.0),
        ("rel5", "theme_rel_5d", 0.0), ("rel10", "theme_rel_10d", 0.0),
        ("ex5_pr", "ex_5d_prior", 0.0), ("ex10_pr", "ex_10d_prior", 0.0),
        ("thm_r1", "theme_r1", 0.0), ("oth_top1_r1", "other_top1_r1", 0.0),
        ("ext_yz_sh", "ext_yizi_amt_share", 0.0), ("ext_yz_cnt", "ext_yizi_cnt", 0.0),
        ("flash1", "F_flash_1d_z60", 0.0), ("news5", "F_news_delta_5d", 0.0), ("news7", "F_news_delta_7d", 0.0),
        ("ir_z60", "F_ir_z60", 0.0), ("broker_z60", "F_broker_z60", 0.0),
        ("us_ret1", "us_ret_1d", 0.0), ("us_dec", "F_us_decouple_signal", 0.0), ("reg5d", "F_reg_suppression_5d", 0.0),
        ("rot_vel", "F_rotation_velocity", 0.0), ("waves10", "F_catalyst_waves_10d", 0.0), ("waves_chg3", "waves10_chg_3d", 0.0),
        ("spiral", "F_news_to_flow_spiral", 0.0), ("sp_chg3", "spiral_chg_3d", 0.0), ("sp_ma5", "spiral_ma_5d", 0.0),
        ("brk", "F_spiral_break_alert", 0.0), ("brk_3d", "brk_3d", 0.0), ("brk_recov", "brk_recov", 0.0),
        ("diff_new5", "F_diffusion_new_5d", 0.0), ("diff_rel5", "F_diffusion_relay_5d", 0.0),
        ("info_flow_gap", "info_vs_flow_gap", 0.0),
        ("q1_stk", "q1_streak", 0.0), ("q2_stk", "q2_streak", 0.0), ("q12_stk", "q1q2_streak", 0.0),
        ("q1_d5", "q1_days_5d", 0.0), ("q1_d10", "q1_days_10d", 0.0), ("q2_d10", "q2_days_10d", 0.0), ("q3_d10", "q3_days_10d", 0.0),
        ("tr_q2q1", "trans_q2_to_q1", 0.0), ("tr_q0q1", "trans_q0_to_q1", 0.0),
        ("tr_q1q34", "trans_q1_to_q3q4", 0.0), ("tr_12brk", "trans_q1q2_to_brk", 0.0),
    ]
    for short, col, dflt in t2_cols:
        vw = _sw2(col, dflt)
        vb = _bsub(col, dflt)
        feats[f"sw2_{short}"] = vw
        feats[f"sub_{short}"] = vb

    # Quadrant binaries & multi-sub aggregations
    qc_sw = _sw2("q_code", 0.0)
    qc_sub = _bsub("q_code", 0.0)
    sub_qc_mat = np.nan_to_num(sub_m["q_code"][ti_k], nan=0.0)
    feats["sub_is_q1"] = (qc_sub == 1.0).astype(np.float32)
    feats["sub_is_q2"] = (qc_sub == 2.0).astype(np.float32)
    feats["sub_is_q1q2"] = ((qc_sub == 1.0) | (qc_sub == 2.0)).astype(np.float32)
    feats["sub_is_q3"] = (qc_sub == 3.0).astype(np.float32)
    feats["sub_is_q4"] = (qc_sub == 4.0).astype(np.float32)
    feats["sw2_is_q1"] = (qc_sw == 1.0).astype(np.float32)
    feats["sw2_is_q2"] = (qc_sw == 2.0).astype(np.float32)
    feats["sw2_is_q1q2"] = ((qc_sw == 1.0) | (qc_sw == 2.0)).astype(np.float32)
    feats["sw2_is_q3"] = (qc_sw == 3.0).astype(np.float32)
    feats["sw2_is_q4"] = (qc_sw == 4.0).astype(np.float32)
    feats["any_q1"] = np.where(has_sub, (mem_eff & (sub_qc_mat == 1.0)).any(axis=1), qc_sw == 1.0).astype(np.float32)
    feats["any_q2"] = np.where(has_sub, (mem_eff & (sub_qc_mat == 2.0)).any(axis=1), qc_sw == 2.0).astype(np.float32)
    feats["any_q3_pure"] = np.where(has_sub, (mem_eff & (sub_qc_mat == 3.0)).any(axis=1) & (~(mem_eff & ((sub_qc_mat == 1.0) | (sub_qc_mat == 2.0))).any(axis=1)), qc_sw == 3.0).astype(np.float32)

    for short, col, dflt in [
        ("spiral", "F_news_to_flow_spiral", 0.0), ("waves10", "F_catalyst_waves_10d", 0.0),
        ("rsp2", "F_rel_spread_ratio_2d", 0.0), ("bcn08", "F_beacon_20cm_08_cnt_2d", 0.0),
        ("bcn08_bps", "rel_bcn08_net_bps", 0.0), ("lhb_net_bps", "rel_lhb_net_bps", 0.0),
        ("el20_2d", "F_20cm_elastic_cnt_2d", 0.0), ("brk", "F_spiral_break_alert", 0.0),
        ("tr_q2q1", "trans_q2_to_q1", 0.0), ("tr_q1q34", "trans_q1_to_q3q4", 0.0),
        ("diff_rel5", "F_diffusion_relay_5d", 0.0), ("rot_vel", "F_rotation_velocity", 0.0),
    ]:
        feats[f"maxsub_{short}"] = _sub_agg(col, "max", dflt)

    # Dual-Layer Scissors (SUB_THEME surging while SW2 not yet over-extended!)
    for sc_k in ("rsp2", "sp2", "amt_surge", "spiral", "waves10", "rel5", "rel10", "ex10_pr", "diff_rel5", "broker_z60", "rot_vel"):
        feats[f"scis_{sc_k}"] = np.where(has_sub, feats[f"sub_{sc_k}"] - feats[f"sw2_{sc_k}"], 0.0).astype(np.float32)
    feats["scis_sub_strong_sw2_low_ex"] = np.where(
        has_sub,
        np.clip(feats["sub_spiral"], 0.0, 3.0) * np.clip(0.05 - feats["sw2_ex10_pr"], -0.05, 0.10) * 10.0,
        0.0,
    ).astype(np.float32)
    feats["sub_rel_vs_ext_siphon"] = (feats["sub_thm_r1"] - feats["sub_oth_top1_r1"]).astype(np.float32)
    feats["sw2_rel_vs_ext_siphon"] = (feats["sw2_thm_r1"] - feats["sw2_oth_top1_r1"]).astype(np.float32)

    # Layer 2: Relativized Table 1 Stock Features (ZERO fixed yuan!)
    def g1(c: str, dflt: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").astype(np.float32).fillna(np.float32(dflt)).to_numpy(np.float32)

    mkt_amt = np.maximum(feats["t2_mkt_amt_yi"], 1000.0)
    amt_yi = g1("amt_yi", 0.0)
    fmv = np.maximum(g1("float_mv_yi", 10.0), 1.0)
    lock = np.clip(g1("lock_top10_pct", 35.0), 0.0, 95.0)
    rfm_raw = pd.to_numeric(df["real_free_mcap_yi"], errors="coerce").to_numpy(np.float32)
    rfm = np.where(np.isfinite(rfm_raw) & (rfm_raw > 0.1), rfm_raw, fmv * (1.0 - lock / 100.0)).astype(np.float32)
    rfm = np.maximum(rfm, 0.5)

    feats["stk_ret1"] = g1("ret", 0.0)
    feats["stk_open_ret"] = g1("open_ret", 0.0)
    feats["stk_intraday_ret"] = g1("intraday_ret", 0.0)
    feats["stk_ret5"] = g1("ret_5d", 0.0)
    feats["stk_ret10"] = g1("ret_10d", 0.0)
    feats["stk_ret20"] = g1("ret_20d", 0.0)
    feats["stk_ret60"] = g1("ret_60d", 0.0)
    feats["stk_ex_thm_r5"] = (feats["stk_ret5"] - feats["sub_rel5"]).astype(np.float32)
    feats["stk_ex_thm_r10"] = (feats["stk_ret10"] - feats["sub_rel10"]).astype(np.float32)
    feats["stk_dd20_high"] = g1("dd_from_20d_high", 0.0)
    feats["stk_dist_ma5"] = g1("dist_ma5", 0.0)
    feats["stk_dist_ma20"] = g1("dist_ma20", 0.0)
    feats["stk_dist_ma60"] = g1("dist_ma60", 0.0)
    # Exact MA ratios via dist_ma: price/MA - 1 = dist_ma -> MA5/MA20 - 1 = (1+dist_ma20)/(1+dist_ma5) - 1
    feats["stk_ma5_vs_ma20"] = ((1.0 + feats["stk_dist_ma20"]) / np.maximum(1.0 + feats["stk_dist_ma5"], 0.1) - 1.0).astype(np.float32)
    feats["stk_ma20_vs_ma60"] = ((1.0 + feats["stk_dist_ma60"]) / np.maximum(1.0 + feats["stk_dist_ma20"], 0.1) - 1.0).astype(np.float32)
    feats["stk_above_ma20"] = (feats["stk_dist_ma20"] > 0.0).astype(np.float32)

    # Relativized volume / liquidity / free-float
    amt20 = np.maximum(g1("amt_20d_mean", 0.1), 1e-4)
    trn20 = np.maximum(g1("turn_20d_mean", 0.1), 1e-4)
    turn_pct = g1("turn_pct", 0.0)
    feats["stk_amt_mkt_bps"] = (amt_yi / mkt_amt * 1e4).astype(np.float32)
    feats["stk_amt_ratio_20d"] = (amt_yi / amt20).astype(np.float32)
    feats["stk_turn_pct"] = turn_pct
    feats["stk_turn_20d"] = trn20
    feats["stk_turn_ratio_20d"] = (turn_pct / trn20).astype(np.float32)
    feats["stk_eff_turn_pct"] = (turn_pct / np.maximum(1.0 - lock / 100.0, 0.05)).astype(np.float32)
    feats["stk_rfm_mkt_pct"] = (rfm / mkt_amt * 100.0).astype(np.float32)
    feats["stk_amt_to_rfm_pct"] = (amt_yi / rfm * 100.0).astype(np.float32)
    feats["stk_lock_top10"] = lock
    feats["stk_listed_days_log"] = np.log1p(np.maximum(g1("listed_days", 100.0), 0.0)).astype(np.float32)

    # Dragon genes & limit-up microstructure
    feats["stk_is_20cm"] = (df["board_type"].astype(str) == "20cm").to_numpy(np.float32)
    feats["stk_is_zt"] = g1("is_zt", 0.0)
    feats["stk_streak"] = g1("streak", 0.0)
    feats["stk_zt_cnt20"] = g1("zt_cnt_20d", 0.0)
    feats["stk_zt_cnt60"] = g1("zt_cnt_60d", 0.0)
    feats["stk_seal_ratio"] = g1("seal_ratio", 0.0)
    feats["stk_reopen_cnt"] = g1("reopen_cnt", 0.0)
    hhmm = g1("first_seal_hhmm", 1500.0)
    feats["stk_early_seal_score"] = np.where(feats["stk_is_zt"] > 0.5, np.clip((1500.0 - hhmm) / 530.0, 0.0, 1.0), 0.0).astype(np.float32)

    # Relativized LHB & Margin & Whitelisted Institutional Holdings
    lhb_inst = g1("lhb_inst_net_yi", 0.0)
    lhb_inst1 = g1("lhb_inst_net_1d_yi", 0.0)
    lhb_yz = g1("lhb_youzi_net_yi", 0.0)
    lhb_qnt = g1("lhb_quant_net_yi", 0.0)
    lhb_nth = g1("lhb_north_net_yi", 0.0)
    rzjme = g1("rzjme_yi", 0.0)

    feats["stk_lhb_listed"] = g1("lhb_listed", 0.0)
    feats["stk_lhb_inst_mkt_bps"] = (lhb_inst / mkt_amt * 1e4).astype(np.float32)
    feats["stk_lhb_inst_rfm_pct"] = (lhb_inst / rfm * 100.0).astype(np.float32)
    feats["stk_lhb_inst_1d_mkt_bps"] = (lhb_inst1 / mkt_amt * 1e4).astype(np.float32)
    feats["stk_lhb_youzi_mkt_bps"] = (lhb_yz / mkt_amt * 1e4).astype(np.float32)
    feats["stk_lhb_quant_mkt_bps"] = (lhb_qnt / mkt_amt * 1e4).astype(np.float32)
    feats["stk_lhb_north_mkt_bps"] = (lhb_nth / mkt_amt * 1e4).astype(np.float32)
    feats["stk_lhb_lasa_pct"] = g1("lhb_lasa_buy_pct", 0.0)
    feats["stk_margin_elig"] = g1("margin_elig", 0.0)
    feats["stk_rz_amt_share"] = g1("rz_amt_share", 0.0)
    feats["stk_rzjme_amt_pct"] = (rzjme / np.maximum(amt_yi, 1e-4) * 100.0).astype(np.float32)
    feats["stk_rzjme_rfm_pct"] = (rzjme / rfm * 100.0).astype(np.float32)
    feats["stk_fund_cnt_log"] = np.log1p(np.maximum(g1("fund_cnt", 0.0), 0.0)).astype(np.float32)
    feats["stk_fund_cnt_qoq"] = g1("fund_cnt_qoq", 0.0)
    feats["stk_fund_hold_pct"] = g1("fund_hold_pct_float", 0.0)
    feats["stk_top50_pm_cnt"] = g1("top50_pm_cnt", 0.0)

    # T+1 09:25 causal open gap at execution time
    _t_max = cube["op_ret"].shape[0]
    t1_op_ret = np.where(ok & ((ti_k + 1) < _t_max), cube["op_ret"][np.minimum(ti_k + 1, _t_max - 1), jj_k], 0.0)
    feats["t1_open_gap"] = np.where(np.isfinite(t1_op_ret), t1_op_ret, 0.0).astype(np.float32)

    # Daily cross-sectional relative ranks (100% PIT within date t!)
    tmp_rk = pd.DataFrame({
        "dt": df["date"].astype(str).to_numpy(),
        "rfm": rfm,
        "amt_sh": feats["stk_amt_mkt_bps"],
        "r5": feats["stk_ret5"],
        "r20": feats["stk_ret20"],
        "amt_r20": feats["stk_amt_ratio_20d"],
        "trn": feats["stk_turn_pct"],
    })
    for col, nm in [
        ("rfm", "stk_rk_rfm"), ("amt_sh", "stk_rk_amt_sh"), ("r5", "stk_rk_ret5"),
        ("r20", "stk_rk_ret20"), ("amt_r20", "stk_rk_amt_r20"), ("trn", "stk_rk_turn"),
    ]:
        feats[nm] = tmp_rk.groupby("dt", sort=False)[col].rank(pct=True).to_numpy(np.float32)

    # Cross-Layer 2nd-Order Interactions (Table 2 x Table 1)
    feats["x_sub_spiral_x_amt_r20"] = (feats["sub_spiral"] * np.clip(feats["stk_amt_ratio_20d"], 0.0, 4.0)).astype(np.float32)
    feats["x_sub_spiral_x_ma20"] = (feats["sub_spiral"] * np.clip(feats["stk_dist_ma20"], -0.2, 0.4)).astype(np.float32)
    feats["x_sub_spiral_x_zt20"] = (feats["sub_spiral"] * np.clip(feats["stk_zt_cnt20"], 0.0, 5.0)).astype(np.float32)
    feats["x_sub_waves_x_rk_r5"] = (feats["sub_waves10"] * feats["stk_rk_ret5"]).astype(np.float32)
    feats["x_sub_q2q1_x_amt_r20"] = (feats["sub_tr_q2q1"] * np.clip(feats["stk_amt_ratio_20d"], 0.0, 4.0)).astype(np.float32)
    feats["x_sub_q2q1_x_ma20"] = (feats["sub_tr_q2q1"] * np.clip(feats["stk_dist_ma20"], -0.2, 0.4)).astype(np.float32)
    feats["x_sub_bcn08_x_stk_inst"] = (np.clip(feats["maxsub_bcn08_bps"], 0.0, 3.0) * np.clip(feats["stk_lhb_inst_rfm_pct"], 0.0, 5.0)).astype(np.float32)
    feats["x_sub_bcn08_x_is20"] = (np.clip(feats["maxsub_bcn08"], 0.0, 3.0) * feats["stk_is_20cm"]).astype(np.float32)
    feats["x_sub_rsp2_x_ex_thm_r5"] = (feats["sub_rsp2"] * np.clip(feats["stk_ex_thm_r5"], -0.2, 0.3)).astype(np.float32)
    feats["x_sub_scis_x_rk_r5"] = (feats["scis_rsp2"] * feats["stk_rk_ret5"]).astype(np.float32)
    feats["x_sub_ex10_x_stk_r20"] = (np.clip(feats["sub_ex10_pr"], -0.1, 0.3) * np.clip(feats["stk_ret20"], -0.2, 0.8)).astype(np.float32)
    feats["x_sub_q3_x_stk_lasa"] = (feats["sub_is_q3"] * np.clip(feats["stk_lhb_lasa_pct"] / 20.0, 0.0, 2.0)).astype(np.float32)
    feats["x_sub_brk_x_stk_r20"] = (feats["sub_brk"] * np.clip(feats["stk_ret20"], -0.2, 0.8)).astype(np.float32)
    feats["x_sub_brk_x_stk_turn"] = (feats["sub_brk"] * np.clip(feats["stk_turn_pct"] / 10.0, 0.0, 3.0)).astype(np.float32)
    feats["x_sub_q1d10_x_dd20"] = (feats["sub_q1_d10"] * feats["stk_dd20_high"]).astype(np.float32)
    feats["x_sub_diff_x_stk_amt_sh"] = (feats["sub_diff_rel5"] * feats["stk_rk_amt_sh"]).astype(np.float32)
    feats["x_sub_bcnet_x_fund"] = (feats["sub_bc_net_rate"] * feats["stk_fund_cnt_log"]).astype(np.float32)
    feats["x_sub_brk_recov_x_ma20"] = (feats["sub_brk_recov"] * feats["stk_above_ma20"]).astype(np.float32)
    feats["x_sw2_rsp2_x_sub_rsp2"] = (feats["sw2_rsp2"] * feats["sub_rsp2"]).astype(np.float32)
    feats["x_sub_inst_x_stk_rk_rfm"] = (np.clip(feats["sub_lhb_net_bps"], -2.0, 4.0) * (1.0 - feats["stk_rk_rfm"])).astype(np.float32)

    out_df = pd.DataFrame(feats, index=df.index)
    return out_df


def run_theme_layer1_probe(ctx: dict[str, Any], cube: dict[str, Any]) -> pd.DataFrame:
    """Measure pure Table 2 theme-level Spearman IC against clean constituent T+1->T+1+H Open returns in IS & VAL_EX924."""
    t0 = time.time()
    T = ctx["T"]
    ao = cube["ao"]
    ht = cube["ht"]
    is_st = cube["is_st"]
    buy_ok = cube["buyable_open"]
    cal = np.array(ctx["cal"])

    # Compute stock forward 5d and 10d T+1 open -> T+1+H open returns (all clean non-ST)
    fwd_stk = {}
    for H in (5, 10, 15, 20):
        arr = np.full((T, len(ctx["codes"])), np.nan, dtype=np.float32)
        for t in range(T - H - 1):
            ok = buy_ok[t + 1] & ht[t + 1 + H] & np.isfinite(ao[t + 1 + H]) & (ao[t + 1 + H] > 0) & (~is_st[t])
            arr[t, ok] = (ao[t + 1 + H, ok] / ao[t + 1, ok] - 1.0).astype(np.float32)
        # Excess over market cross-sectional mean on each day t!
        day_mean = np.nanmean(arr, axis=1, keepdims=True)
        fwd_stk[H] = (arr - day_mean).astype(np.float32)

    # Aggregate to SUB_THEME level cleanly
    K_sub = len(ctx["sub_ids"])
    sub_mask = ctx["sub_mask"]
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    sub_rets = {H: np.full((T, K_sub), np.nan, dtype=np.float32) for H in (5, 10, 15, 20)}
    for t in range(T - 6):
        sm_t = sub_mask[t]
        for k in range(K_sub):
            mk = (sm_t & bits[k]) != 0
            if mk.sum() < 5:
                continue
            for H in (5, 10, 15, 20):
                if t + H + 1 < T:
                    v = fwd_stk[H][t, mk]
                    if np.isfinite(v).sum() >= 5:
                        sub_rets[H][t, k] = np.float32(np.nanmean(v))

    m_is = cal <= IS_HI
    m_va = (cal >= VAL_LO) & (cal <= VAL_HI) & (~((cal >= CUTOFF_924_LO) & (cal <= CUTOFF_924_HI)))
    sub_m = ctx["sub_mats"]
    nconst = np.nan_to_num(sub_m["n_const"], nan=0.0) >= 5.0
    rows = []
    for k_name, mat in sub_m.items():
        if k_name == "mkt_amt_yi":
            continue
        rec = {"theme_feature": k_name}
        for H in (5, 10, 15, 20):
            y = sub_rets[H]
            for tag, mt in [("is", m_is), ("val", m_va)]:
                xs = mat[mt][nconst[mt]]
                ys = y[mt][nconst[mt]]
                ok = np.isfinite(xs) & np.isfinite(ys)
                ic = float(spearmanr(xs[ok], ys[ok]).statistic) if ok.sum() >= 200 and np.std(xs[ok]) > 1e-9 else 0.0
                rec[f"{tag}_ic_h{H}"] = round(ic if np.isfinite(ic) else 0.0, 4)
        rows.append(rec)
    tdf = pd.DataFrame(rows).sort_values("is_ic_h10", key=lambda s: s.abs(), ascending=False)
    tdf.to_csv(CACHE_DIR / "theme_layer1_ic_isval.csv", index=False)
    del fwd_stk, sub_rets
    gc.collect()
    print(f"[Theme Layer1 IC] {len(tdf)} features checked in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    return tdf


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ctx = s0.load_table2_dual_ctx("2025-06-30")
    npz_cube = np.load(CACHE_DIR / "exec_cube_2025-06-30.npz", allow_pickle=False)
    cube = {k: npz_cube[k] for k in npz_cube.files}
    npz_cube.close()

    run_theme_layer1_probe(ctx, cube)
    mkt_ew20 = compute_market_regime_series(cube)

    t1_cols = [
        "date", "code6", "board_type", "is_st", "listed_days", "close", "amt_yi", "turn_pct",
        "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "ret", "open_ret", "intraday_ret",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "turn_20d_mean", "amt_20d_mean", "is_zt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
        "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rzjme_yi", "rz_amt_share", "reg_risk_10d", "reg_letter_10d", "halt_10d",
        "zdjk_active", "tox_90d", "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
    ]
    rk_read_cols = [
        "date", "code6", "board_type", "is_st", "listed_days", "close", "amt_yi", "turn_pct",
        "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_20d", "amt_20d_mean",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    d2i, c2j = ctx["d2i"], ctx["c2j"]
    mkt_day_map = dict(zip(ctx["cal"], ctx["mkt_amt_day"].astype(float)))
    buy_open_mat = cube["buyable_open"]
    T_cube = len(ctx["cal"])

    date_windows = [
        ("2021-01-04", "2021-12-31"),
        ("2022-01-01", "2022-12-31"),
        ("2023-01-01", "2023-12-31"),
        ("2024-01-01", "2024-09-23"),
        ("2024-10-11", "2025-06-30"),
    ]
    pf1 = pq.ParquetFile(s0.TABLE1_PARQ)
    sample_parts = []
    tot_clean = 0

    for w0, w1 in date_windows:
        # Pass A: Light read for exact full-market daily ranks & m_sub selection
        rk_chunks = []
        for batch in pf1.iter_batches(batch_size=180_000, columns=rk_read_cols):
            b = batch.to_pandas()
            ds = b["date"].astype(str)
            m_w = (ds >= w0) & (ds <= w1)
            if not m_w.any():
                continue
            b = b.loc[m_w]
            mkt_a = b["date"].astype(str).map(mkt_day_map).fillna(10000.0).to_numpy(np.float32)
            m_cln = (
                (b["board_type"].astype(str) != "30cm").to_numpy()
                & (~b["is_st"].fillna(True).to_numpy(bool))
                & (b["listed_days"].fillna(0).to_numpy(np.float32) >= 60.0)
                & (b["close"].fillna(0).to_numpy(np.float32) >= 2.0)
                & (~b["halt_10d"].fillna(False).to_numpy(bool))
                & (~b["tox_90d"].fillna(False).to_numpy(bool))
                & (b["reg_risk_10d"].fillna(0).to_numpy(np.float32) == 0.0)
                & (b["reg_letter_10d"].fillna(0).to_numpy(np.float32) == 0.0)
                & (~b["zdjk_active"].fillna(False).to_numpy(bool))
                & ((b["amt_yi"].fillna(0).to_numpy(np.float32) / np.maximum(mkt_a, 1000.0)) >= 0.00005)
            )
            b = b.loc[m_cln]
            if b.empty:
                continue
            ti = b["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
            jj = b["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
            ok = (ti >= 0) & (jj >= 0) & (ti + 1 < T_cube)
            ok_b = np.zeros(len(b), dtype=bool)
            ok_b[ok] = buy_open_mat[ti[ok] + 1, jj[ok]]
            if ok_b.any():
                rk_chunks.append(b.loc[ok_b, ["date", "code6", "amt_yi", "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_20d", "amt_20d_mean", "turn_pct"]].copy())
        if not rk_chunks:
            continue
        rw = pd.concat(rk_chunks, ignore_index=True)
        del rk_chunks; gc.collect()
        tot_clean += len(rw)

        ti_w = rw["date"].astype(str).map(d2i).to_numpy(np.int32)
        jj_w = rw["code6"].astype(str).str.zfill(6).map(c2j).to_numpy(np.int32)
        mkt_a_w = rw["date"].astype(str).map(mkt_day_map).fillna(10000.0).to_numpy(np.float32)
        amt_w = pd.to_numeric(rw["amt_yi"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        fmv_w = np.maximum(pd.to_numeric(rw["float_mv_yi"], errors="coerce").fillna(10.0).to_numpy(np.float32), 1.0)
        lock_w = np.clip(pd.to_numeric(rw["lock_top10_pct"], errors="coerce").fillna(35.0).to_numpy(np.float32), 0.0, 95.0)
        rfm_raw_w = pd.to_numeric(rw["real_free_mcap_yi"], errors="coerce").to_numpy(np.float32)
        rfm_w = np.where(np.isfinite(rfm_raw_w) & (rfm_raw_w > 0.1), rfm_raw_w, fmv_w * (1.0 - lock_w / 100.0)).astype(np.float32)
        amt20_w = np.maximum(pd.to_numeric(rw["amt_20d_mean"], errors="coerce").fillna(0.1).to_numpy(np.float32), 1e-4)
        tmp_rk = pd.DataFrame({
            "dt": rw["date"].astype(str).to_numpy(),
            "rfm": rfm_w, "amt_sh": amt_w / np.maximum(mkt_a_w, 1000.0),
            "r5": pd.to_numeric(rw["ret_5d"], errors="coerce").fillna(0.0).to_numpy(np.float32),
            "r20": pd.to_numeric(rw["ret_20d"], errors="coerce").fillna(0.0).to_numpy(np.float32),
            "amt_r20": amt_w / amt20_w,
            "trn": pd.to_numeric(rw["turn_pct"], errors="coerce").fillna(0.0).to_numpy(np.float32),
        })
        h_key = (ti_w.astype(np.uint64) * np.uint64(1315423911) + jj_w.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(14)
        m_sub = (h_key == 0)
        rk_cols_sub = {}
        for col, nm in [
            ("rfm", "stk_rk_rfm"), ("amt_sh", "stk_rk_amt_sh"), ("r5", "stk_rk_ret5"),
            ("r20", "stk_rk_ret20"), ("amt_r20", "stk_rk_amt_r20"), ("trn", "stk_rk_turn"),
        ]:
            rk_cols_sub[nm] = tmp_rk.groupby("dt", sort=False)[col].rank(pct=True).to_numpy(np.float32)[m_sub]
        key_sub = set(zip(rw["date"].astype(str).to_numpy()[m_sub], rw["code6"].astype(str).str.zfill(6).to_numpy()[m_sub]))
        del rw, tmp_rk, mkt_a_w, amt_w, fmv_w, lock_w, rfm_raw_w, rfm_w, amt20_w, ti_w, jj_w, m_sub
        gc.collect()

        # Pass B: Read full 50 cols ONLY for exact ~40k sampled keys in this window
        full_chunks = []
        for batch in pf1.iter_batches(batch_size=200_000, columns=t1_cols):
            b = batch.to_pandas()
            ds = b["date"].astype(str)
            m_w = (ds >= w0) & (ds <= w1)
            if not m_w.any():
                continue
            b = b.loc[m_w]
            km = [((str(d), str(c).zfill(6)) in key_sub) for d, c in zip(b["date"], b["code6"])]
            if any(km):
                full_chunks.append(b.loc[km].copy())
        wdf_sub = pd.concat(full_chunks, ignore_index=True)
        del full_chunks, key_sub; gc.collect()
        ti_sub = wdf_sub["date"].astype(str).map(d2i).to_numpy(np.int32)
        jj_sub = wdf_sub["code6"].astype(str).str.zfill(6).map(c2j).to_numpy(np.int32)

        fdf_sub = attach_t2_and_engineer_features(wdf_sub, ctx, cube, mkt_ew20)
        # Realign ranks from Pass A by exact order or merge? Pass A & Pass B iterate Table 1 in same row order!
        if len(fdf_sub) == len(next(iter(rk_cols_sub.values()))):
            for nm, arr in rk_cols_sub.items():
                fdf_sub[nm] = arr
        del rk_cols_sub

        sub_meta = pd.DataFrame({
            "date": wdf_sub["date"].astype(str).to_numpy(),
            "code6": wdf_sub["code6"].astype(str).str.zfill(6).to_numpy(),
            "ti": ti_sub,
            "jj": jj_sub,
        })
        fwd_dict = compute_causal_fwd_rets(ti_sub, jj_sub, cube, horizons=(5, 10, 15, 20))
        for H, arr in fwd_dict.items():
            sub_meta[f"fwd_h{H}"] = arr
        sample_parts.append(pd.concat([sub_meta, fdf_sub], axis=1))
        del wdf_sub, fdf_sub, sub_meta, ti_sub, jj_sub
        pa.default_memory_pool().release_unused()
        gc.collect()
        print(f"  [Window {w0}..{w1}] cum_clean={tot_clean} | sample_rows={sum(len(p) for p in sample_parts)} | RSS={rss_mb()} MB")

    atlas_df = pd.concat(sample_parts, ignore_index=True)
    del sample_parts
    gc.collect()

    # Save unbiased sample temporarily in _cache (<50MB zstd!)
    samp_path = CACHE_DIR / "atlas_sample_isval.parquet"
    atlas_df.to_parquet(samp_path, index=False, compression="zstd")
    sz_mb = samp_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Atlas Sample] {atlas_df.shape} saved ({sz_mb:.1f} MB) | RSS={rss_mb()} MB")

    # Compute 240+ factor metrics strictly inside IS and VAL_EX924
    ds = atlas_df["date"].astype(str).to_numpy()
    yrs = atlas_df["date"].astype(str).str[:4].to_numpy()
    m_is = ds <= IS_HI
    m_va = ds >= VAL_LO
    ew20 = atlas_df["mkt_ew_vs_ma20"].to_numpy(np.float32)
    is20 = atlas_df["stk_is_20cm"].to_numpy(np.float32) > 0.5
    rk_rfm = atlas_df["stk_rk_rfm"].to_numpy(np.float32)

    meta_cols = {"date", "code6", "ti", "jj", "fwd_h5", "fwd_h10", "fwd_h15", "fwd_h20"}
    fac_cols = [c for c in atlas_df.columns if c not in meta_cols]
    print(f"Scanning {len(fac_cols)} unique PIT factors across H=5,10,15,20...")

    rows = []
    y10 = atlas_df["fwd_h10"].to_numpy(np.float64)
    y5 = atlas_df["fwd_h5"].to_numpy(np.float64)
    y15 = atlas_df["fwd_h15"].to_numpy(np.float64)
    y20 = atlas_df["fwd_h20"].to_numpy(np.float64)

    for c in fac_cols:
        x = atlas_df[c].to_numpy(np.float64)
        ok_base = np.isfinite(x)
        if ok_base.sum() < 500 or np.std(x[ok_base]) < 1e-12:
            continue

        def _ic(mask: np.ndarray, y_arr: np.ndarray) -> float:
            m = mask & ok_base & np.isfinite(y_arr)
            if m.sum() < 200 or np.std(x[m]) < 1e-12:
                return 0.0
            r = float(spearmanr(x[m], y_arr[m]).statistic)
            return round(r if np.isfinite(r) else 0.0, 4)

        ic_is_5 = _ic(m_is, y5)
        ic_is_10 = _ic(m_is, y10)
        ic_is_15 = _ic(m_is, y15)
        ic_is_20 = _ic(m_is, y20)
        ic_va_5 = _ic(m_va, y5)
        ic_va_10 = _ic(m_va, y10)
        ic_va_15 = _ic(m_va, y15)
        ic_va_20 = _ic(m_va, y20)

        # Yearly H=10 sign consistency
        y_ics = [_ic(yrs == yk, y10) for yk in ("2021", "2022", "2023", "2024", "2025")]
        sign_main = 1 if ic_is_10 >= 0 else -1
        yr_cons = sum(1 for v in y_ics if (v * sign_main > 0.002))

        # Top20% - Bot20% spread in bps on H=10
        def _spread_bp(mask: np.ndarray) -> float:
            m = mask & ok_base & np.isfinite(y10)
            if m.sum() < 200:
                return 0.0
            xm, ym = x[m], y10[m]
            u = np.unique(xm)
            if len(u) <= 2:
                hi, lo = ym[xm > u[0]], ym[xm <= u[0]]
            else:
                q20, q80 = np.quantile(xm, 0.2), np.quantile(xm, 0.8)
                hi, lo = ym[xm >= q80], ym[xm <= q20]
            return round((float(hi.mean()) - float(lo.mean())) * 1e4, 1) if (len(hi) >= 30 and len(lo) >= 30) else 0.0

        # Regime / Board / Cap slices inside IS (for Step 2 rescue awareness)
        ic_bull = _ic(m_is & (ew20 >= 0.0), y10)
        ic_bear = _ic(m_is & (ew20 < 0.0), y10)
        ic_20cm = _ic(m_is & is20, y10)
        ic_10cm = _ic(m_is & (~is20), y10)
        ic_small = _ic(m_is & (rk_rfm <= 0.35), y10)
        ic_midlg = _ic(m_is & (rk_rfm > 0.35), y10)

        src = "Table2_SW2" if c.startswith("sw2_") else (
            "Table2_SUB" if c.startswith(("sub_", "maxsub_", "any_")) else (
            "Table2_Scissors" if c.startswith("scis_") else (
            "CrossLayer_Inter" if c.startswith("x_") else (
            "Table1_Stock" if c.startswith("stk_") else "Context"))))
        rows.append({
            "factor": c,
            "source_group": src,
            "n_obs": int(ok_base.sum()),
            "is_ic_h5": ic_is_5, "is_ic_h10": ic_is_10, "is_ic_h15": ic_is_15, "is_ic_h20": ic_is_20,
            "val_ic_h5": ic_va_5, "val_ic_h10": ic_va_10, "val_ic_h15": ic_va_15, "val_ic_h20": ic_va_20,
            "is_abs_ic_h10": round(abs(ic_is_10), 4),
            "same_sign_is_val_h10": bool((ic_is_10 * ic_va_10 > 0) and abs(ic_is_10) >= 0.005 and abs(ic_va_10) >= 0.005),
            "is_spread_bp_h10": _spread_bp(m_is),
            "val_spread_bp_h10": _spread_bp(m_va),
            "ic_2021": y_ics[0], "ic_2022": y_ics[1], "ic_2023": y_ics[2], "ic_2024": y_ics[3], "ic_2025h1": y_ics[4],
            "yr_sign_cons_5": yr_cons,
            "slice_bull_is": ic_bull, "slice_bear_is": ic_bear,
            "slice_20cm_is": ic_20cm, "slice_10cm_is": ic_10cm,
            "slice_small_is": ic_small, "slice_midlg_is": ic_midlg,
        })

    fa = pd.DataFrame(rows).sort_values(["same_sign_is_val_h10", "is_abs_ic_h10"], ascending=[False, False]).reset_index(drop=True)
    fa.to_csv(WORK_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"[Step 1 Done] {len(fa)} factors written to factor_atlas_200plus.csv | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert len(fa) >= 200, f"Expected >=200 factors, got {len(fa)}"
    assert rss_mb() <= 1600.0, f"RSS exceeded 1600 MB: {rss_mb()}"


if __name__ == "__main__":
    main()
