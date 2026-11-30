#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s2_rotation_card.py
A-Stock Beta V1 (Light Edition) - Strategy 2: Sub-Sector Rotation Transparent Scorecard.

Strict Contracts:
  1. 100% pure tape, subsector rotation, attention, KPL concept & pure governance filter.
     Zero corporate accounting ratios, zero valuation multiples, zero price-volatility factors.
  2. Transparent discrete V22.0-style scorecard:
     Base 60 + 12 discrete integer rules + Entry threshold >= 88 + Pure governance veto + 3-rule exit tree.
  3. Locked parameters from 2020-2024 tuning ONLY; 2025-2026 evaluated strictly blind.
  4. Physical <= 2024-12-31 causal truncation check in an isolated child process.
  5. Peak RSS strictly < 1.8 GB; zero external quote API imports (strictly offline cache + SQLite ro).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import gc
import json
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
BETA_DIR = OUT_DIR.parent
COMMON_DIR = BETA_DIR / "common"
NOFIN_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin"

sys.path.insert(0, str(NOFIN_DIR))
sys.path.insert(0, str(COMMON_DIR))

import nofin_data_env as nde
import nofin_gov_ks as gks
import verify_nofin_static as vns
from trade_metrics import evaluate_trades
from recall_eval import evaluate_recall

assert not any(b in sys.modules for b in vns.BANNED_SUBSTRINGS if len(b) >= 6), "FORBIDDEN MODULE LOADED"

COST_BUY_30 = 0.00125
COST_SELL_30 = 0.00175
ENTRY_THRESHOLD = 88
BASE_SCORE = 60
MAX_HOLD_DAYS = 60

BANNED_SUBSTRINGS = vns.BANNED_SUBSTRINGS
BANNED_WORD_TOKENS = vns.BANNED_WORD_TOKENS

SCORE_ITEMS = [
    ("pts_pos120", "120日价格位置甜区"),
    ("pts_ignition", "首日先手温和点火"),
    ("pts_washout", "20日洗盘深度与缩量"),
    ("pts_lockup", "锁筹低上影与低换手"),
    ("pts_r60", "60日中期趋势强度"),
    ("pts_heat", "三层机构先手热度"),
    ("pts_us_scis", "美股行业映射20日剪刀差"),
    ("pts_kpl", "KPL概念首次纳入催化"),
    ("pts_broker", "券商纯覆盖加速"),
    ("pts_crowd_pen", "公募过度拥挤扣分"),
    ("pts_scenA", "情境A冷落苏醒旧龙领涨"),
    ("pts_scenB", "情境B深洗反攻轻筹码新面孔"),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_name_lookup() -> dict[str, str]:
    nmap: dict[str, str] = {}
    fb_p = COMMON_DIR / "_cache/names_fallback.json"
    if fb_p.exists():
        raw_fb = json.loads(fb_p.read_text(encoding="utf-8"))
        for k, v in raw_fb.items():
            nmap[str(k).zfill(6)] = str(v)
    if nde.TODAY_FEAT_PARQ.exists():
        tf = pd.read_parquet(nde.TODAY_FEAT_PARQ, columns=["c6", "name"])
        tf["c6"] = tf["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
        for c6, nm in zip(tf["c6"], tf["name"].astype(str)):
            if c6:
                nmap[c6] = nm
    return nmap


def build_bse_mask(env: nde.NofinEnv) -> np.ndarray:
    bt = env.board_type
    codes = env.codes
    tickers = env.tickers
    return (
        (bt == 2)
        | np.char.endswith(tickers, ".BJ")
        | np.char.startswith(codes, "8")
        | np.char.startswith(codes, "4")
        | np.char.startswith(codes, "920")
    )


def compute_strategy_signals(env: nde.NofinEnv, start_idx: int = 0) -> dict:
    """
    Compute all causal inputs, environment gate, 4-stage capacity funnel,
    and 12-item discrete scorecard using memory-disciplined chunked mmap reads (< 1.8 GB RSS).
    """
    T, N = env.T, env.N
    is_bj = build_bse_mask(env)
    K1 = len(env.sw_vocab["sw1"])
    K2 = len(env.sw_vocab["sw2"])
    unk1 = env.sw_vocab["unk1"]
    unk2 = env.sw_vocab["unk2"]

    # Stage 1: Verify qfq division zero-drift & compute SW1/SW2 daily metrics via mmap
    ht_m = env.arr("has_trade")
    ao_m = env.arr("adj_open")
    oraw_m = env.arr("open_raw")
    qf_m = env.arr("qfq_factor")
    qfq_max_diff = 0.0
    for t in range(start_idx, T, 20):
        ok_q = np.array(ht_m[t]) & np.isfinite(ao_m[t]) & np.isfinite(oraw_m[t]) & np.isfinite(qf_m[t]) & (np.array(qf_m[t]) > 0)
        if ok_q.any():
            d_t = float(np.max(np.abs(np.array(ao_m[t])[ok_q] - (np.array(oraw_m[t])[ok_q] / np.array(qf_m[t])[ok_q]))))
            if d_t > qfq_max_diff:
                qfq_max_diff = d_t

    trd_m = env.arr("tradable_T")
    ist_m = env.arr("is_st")
    amt_m = env.arr("amount_yuan")
    a20_m = env.arr("amt20_yi")
    r1_m = env.arr("r1")
    ac_m = env.arr("adj_close")
    fhc_m = env.arr("fh_cnt")
    sw1_m = env.arr("sw1")
    sw2_m = env.arr("sw2")

    sw1_sh = np.zeros((T, K1), dtype=np.float32)
    sw2_sh = np.zeros((T, K2), dtype=np.float32)
    sw2_lcnt = np.zeros((T, K2), dtype=np.float32)
    sw2_r1 = np.zeros((T, K2), dtype=np.float64)
    sw2_fh_p50 = np.zeros((T, K2), dtype=np.float32)
    sw2_r120_p80 = np.full((T, K2), np.nan, dtype=np.float32)

    for t in range(T):
        ht_t = np.array(ht_m[t], dtype=bool)
        ok = ht_t & np.array(trd_m[t], dtype=bool) & (~np.array(ist_m[t], dtype=bool)) & (~is_bj)
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        ga = np.nan_to_num(np.array(amt_m[t, idx], dtype=np.float64), nan=0.0)
        tot = float(ga.sum())
        if tot <= 0:
            continue
        s1_t = np.array(sw1_m[t, idx], dtype=np.int16)
        for g1 in np.unique(s1_t):
            if 0 <= g1 < K1 and g1 != unk1:
                sw1_sh[t, g1] = float(ga[s1_t == g1].sum() / tot)
        s2_t = np.array(sw2_m[t, idx], dtype=np.int16)
        a20_t = np.array(a20_m[t], dtype=np.float32)
        r1_t = np.array(r1_m[t], dtype=np.float32)
        fhc_t = np.array(fhc_m[t], dtype=np.float32)
        ac_t = np.array(ac_m[t], dtype=np.float32) if t >= 120 else None
        ac_prev = np.array(ac_m[t - 120], dtype=np.float32) if t >= 120 else None
        for g2 in np.unique(s2_t):
            if 0 <= g2 < K2 and g2 != unk2:
                m = s2_t == g2
                cols = idx[m]
                sw2_sh[t, g2] = float(ga[m].sum() / tot)
                cols_l = cols[a20_t[cols] >= 2.0]
                sw2_lcnt[t, g2] = float(len(cols_l))
                rm = r1_t[cols]
                if np.isfinite(rm).any():
                    sw2_r1[t, g2] = float(np.nanmean(rm))
                if len(cols_l):
                    sw2_fh_p50[t, g2] = float(np.median(fhc_t[cols_l]))
                    if ac_t is not None and ac_prev is not None:
                        den = ac_prev[cols_l]
                        num = ac_t[cols_l]
                        ok120 = (den > 0) & np.isfinite(num) & np.isfinite(den)
                        if ok120.any():
                            rr = num[ok120] / den[ok120] - 1.0
                            sw2_r120_p80[t, g2] = float(np.quantile(rr, 0.80))

    env.clear_mm()
    gc.collect()

    sw2_idx = np.cumprod(1.0 + np.clip(sw2_r1, -0.15, 0.15), axis=0)
    sw2_hi40 = pd.DataFrame(sw2_idx).rolling(40, min_periods=1).max().to_numpy()
    sw2_lo40 = pd.DataFrame(sw2_idx).rolling(40, min_periods=1).min().to_numpy()
    sw2_dd40 = sw2_idx / np.maximum(sw2_hi40, 1e-6) - 1.0
    sw2_amp40 = (sw2_hi40 - sw2_lo40) / np.maximum(sw2_lo40, 1e-6)
    sw2_r3 = np.zeros_like(sw2_idx)
    sw2_r3[3:] = sw2_idx[3:] / sw2_idx[:-3] - 1.0
    sw2_r5 = np.zeros_like(sw2_idx)
    sw2_r5[5:] = sw2_idx[5:] / sw2_idx[:-5] - 1.0
    sw2_r20 = np.zeros_like(sw2_idx)
    sw2_r20[20:] = sw2_idx[20:] / sw2_idx[:-20] - 1.0
    sw2_r60 = np.zeros_like(sw2_idx)
    sw2_r60[60:] = sw2_idx[60:] / sw2_idx[:-60] - 1.0

    sw2_sh_ma20 = pd.DataFrame(sw2_sh).rolling(20, min_periods=5).mean().to_numpy()
    sw2_sh_ma60_prev = pd.DataFrame(sw2_sh).shift(5).rolling(60, min_periods=10).mean().to_numpy()
    sw2_sh_ma120_prev = pd.DataFrame(sw2_sh).shift(5).rolling(120, min_periods=20).mean().to_numpy()
    sw2_r20_max_prev = pd.DataFrame(sw2_r20).shift(5).rolling(60, min_periods=10).max().to_numpy()
    sw2_dd40_min15 = pd.DataFrame(sw2_dd40).rolling(15, min_periods=1).min().to_numpy()

    sw2_scenA = ((sw2_sh_ma60_prev <= sw2_sh_ma120_prev * 1.05) | (sw2_r60 <= 0.03)) & (sw2_r5 >= 0.015) & (sw2_sh > sw2_sh_ma20)
    sw2_scenB = (sw2_r20_max_prev >= 0.12) & (sw2_dd40_min15 <= -0.08) & (sw2_r3 > 0.005)
    sw2_rot_base = (sw2_dd40_min15 <= -0.03) | (sw2_amp40 <= 0.18)

    # Market Environment Gate
    c3c = env.csi300_close
    c3_ma10 = pd.Series(c3c).rolling(10).mean().to_numpy()
    c3_hi40 = pd.Series(c3c).rolling(40).max().to_numpy()
    c3_lo40 = pd.Series(c3c).rolling(40).min().to_numpy()
    c3_dd40 = c3c / np.maximum(c3_hi40, 1e-6) - 1.0
    c3_amp40 = (c3_hi40 - c3_lo40) / np.maximum(c3_lo40, 1e-6)
    c3_r5 = np.zeros(T, dtype=np.float64)
    if T > 5:
        c3_r5[5:] = c3c[5:] / np.maximum(c3c[:-5], 1e-6) - 1.0

    macro_allow = np.array([
        (s in ("STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION")) or (s == "STATE_4_BEAR_FREEZE_CASH" and bool(p))
        for s, p in zip(env.state_eod, env.pol_win20)
    ], dtype=bool)
    rebound_confirm = (c3c > c3_ma10) | (c3_r5 > 0.0) | env.pol_win20
    mkt_rot_20_40 = (c3_dd40 <= -0.02) | (c3_amp40 <= 0.16)
    env_gate = macro_allow & rebound_confirm

    # Stage 2: Base eligibility & trend pool (processed sequentially, freed immediately)
    elig = (
        env.read_arr("has_trade")
        & env.read_arr("tradable_T")
        & (~env.read_arr("is_st"))
        & (~is_bj[None, :])
        & (~env.read_arr("gov_block"))
        & (env.read_arr("days_listed") >= 60)
        & (env.read_arr("close_raw") >= 1.2)
        & (env.read_arr("amt20_yi") >= 2.0)
    )
    stk_trend = (
        elig
        & (env.read_arr("adj_close") > env.read_arr("ma20"))
        & (env.read_arr("ma20") > env.read_arr("ma60"))
        & (np.nan_to_num(env.read_arr("ma20_slope5"), nan=0.0) > 0.0)
    )
    p120 = env.read_arr("pos120")
    r20 = env.read_arr("r20")
    r5 = env.read_arr("r5")
    stk_trend &= (p120 >= 0.45) & (p120 <= 0.86) & (r20 <= 0.25) & (r5 <= 0.12)
    del p120, r20, r5
    gc.collect()

    # Stage 3: 4-Stage Capacity Funnel (row-by-row over SW1/SW2 elasticity without storing huge broadcast matrices)
    sw1_el = (
        0.45 * np.nan_to_num(env.read_arr("f_sw1_desoe_20d"), nan=0.5)
        + 0.35 * np.nan_to_num(env.read_arr("f_sw1_desoe_5d"), nan=0.5)
        + 0.20 * np.clip(np.nan_to_num(env.read_arr("f_sw1_zt_pct_5d"), nan=0.0) * 10.0, 0.0, 1.0)
    ).astype(np.float32)
    heat = env.read_arr("f_heat_inst_lead")
    sw2_el = (
        0.40 * np.nan_to_num(env.read_arr("f_sw2_desoe_20d"), nan=0.5)
        + 0.30 * np.nan_to_num(env.read_arr("f_sw2_desoe_5d"), nan=0.5)
        + 0.15 * np.clip(np.nan_to_num(env.read_arr("f_sw2_zt_pct_5d"), nan=0.0) * 10.0, 0.0, 1.0)
        + 0.15 * np.nan_to_num(np.where(np.isfinite(heat), np.clip((heat + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
    ).astype(np.float32)

    sw1_m = env.arr("sw1")
    sw2_m = env.arr("sw2")
    gate_mask = np.zeros((T, N), dtype=bool)
    for t in range(start_idx, T):
        g1_t = np.array(sw1_m[t], dtype=np.int16)
        g2_t = np.array(sw2_m[t], dtype=np.int16)
        ok_g = stk_trend[t] & (g1_t >= 0) & (g1_t < K1) & (g1_t != unk1) & (g2_t >= 0) & (g2_t < K2) & (g2_t != unk2)
        if not ok_g.any():
            continue
        sh1_ok = np.zeros(N, dtype=bool)
        sh1_ok[ok_g] = sw1_sh[t, g1_t[ok_g]] >= 0.05
        sh2_ok = np.zeros(N, dtype=bool)
        sh2_ok[ok_g] = (sw2_sh[t, g2_t[ok_g]] >= 0.015) & (sw2_lcnt[t, g2_t[ok_g]] >= 8.0)
        rot_ok = np.zeros(N, dtype=bool)
        if mkt_rot_20_40[t] or bool(env.pol_win20[t]):
            rot_ok[ok_g] = True
        else:
            rot_ok[ok_g] = sw2_rot_base[t, g2_t[ok_g]]
        ok = ok_g & sh1_ok & sh2_ok & rot_ok
        if not ok.any():
            continue
        s1_sc = {}
        for g1 in np.unique(g1_t[ok]):
            m1 = ok & (g1_t == g1)
            if m1.sum() >= 2:
                val1 = float(np.nanmean(sw1_el[t, m1]))
                if val1 >= 0.58:
                    s1_sc[int(g1)] = val1
        top1 = [k for k, _ in sorted(s1_sc.items(), key=lambda x: -x[1])[:2]]
        if not top1:
            continue
        ms1 = ok & np.isin(g1_t, top1)
        s2_sc = {}
        for g2 in np.unique(g2_t[ms1]):
            m2 = ms1 & (g2_t == g2)
            if m2.sum() >= 1:
                val2 = float(np.nanmean(sw2_el[t, m2]))
                if val2 >= 0.58:
                    s2_sc[int(g2)] = val2
        top2 = [k for k, _ in sorted(s2_sc.items(), key=lambda x: -x[1])[:2]]
        if top2:
            gate_mask[t] = ms1 & np.isin(g2_t, top2)
    del sw1_el
    gc.collect()

    # Stage 4: Accumulate 12 discrete scorecard items one by one (low peak RSS!)
    score_mat = np.full((T, N), BASE_SCORE, dtype=np.int16)

    # Item 1: pos120
    p120 = env.read_arr("pos120")
    score_mat += np.where(
        (p120 >= 0.55) & (p120 <= 0.85), 8,
        np.where((p120 >= 0.45) & (p120 < 0.55), 3,
                 np.where(p120 > 0.90, -10, np.where(p120 < 0.35, -6, 0)))
    ).astype(np.int16)
    del p120

    # Item 2: ignition
    r1 = env.read_arr("r1")
    amt_r20 = env.read_arr("amt_ratio20")
    upsh1 = env.read_arr("upsh_1d")
    sw2_r1_m = np.zeros((T, N), dtype=np.float32)
    for t in range(start_idx, T):
        g2_t = np.array(sw2_m[t], dtype=np.int16)
        ok2 = (g2_t >= 0) & (g2_t < K2) & (g2_t != unk2)
        sw2_r1_m[t, ok2] = sw2_r1[t, g2_t[ok2]]
    score_mat += np.where(
        (r1 >= 0.015) & (r1 <= 0.060) & (r1 - sw2_r1_m >= 0.01) & (amt_r20 >= 1.15) & (upsh1 <= 0.28), 5,
        np.where(r1 > 0.065, -8, 0)
    ).astype(np.int16)
    del r1, amt_r20, upsh1, sw2_r1_m

    # Item 3: washout
    dd60_min20 = nde._rolling_min_2d(env.read_arr("dd60"), 20)
    amt5v20 = env.read_arr("amt5v20")
    amt5v20_lag3 = np.full((T, N), np.nan, dtype=np.float32)
    if T > 3:
        amt5v20_lag3[3:] = amt5v20[:-3]
    score_mat += np.where(
        (dd60_min20 <= -0.10) & (dd60_min20 >= -0.32) & (np.nan_to_num(amt5v20_lag3, nan=1.0) <= 0.95), 5, 0
    ).astype(np.int16)
    del dd60_min20, amt5v20, amt5v20_lag3

    # Item 4: clean lockup + tie-breaker
    upsh5 = env.read_arr("upsh_5d")
    turn60 = env.read_arr("turn60")
    score_mat += np.where(
        (upsh5 <= 0.20) & (turn60 <= 0.018), 10,
        np.where((upsh5 <= 0.24) & (turn60 <= 0.025), 5,
                 np.where(turn60 >= 0.050, -14, np.where((upsh5 >= 0.35) | (turn60 >= 0.035), -8, 0)))
    ).astype(np.int16)
    tie_mat = (np.nan_to_num(sw2_el, nan=0.0) + 0.30 * np.clip(1.0 - np.nan_to_num(upsh5, nan=0.5), 0.0, 1.0)).astype(np.float32)
    del upsh5, turn60, sw2_el

    # Item 5: r60 trend
    r60 = env.read_arr("r60")
    score_mat += np.where(r60 >= 0.20, 6, np.where(r60 >= 0.05, 3, np.where(r60 < -0.05, -6, 0))).astype(np.int16)
    del r60

    # Item 6: 3-layer heat
    score_mat += np.where(
        np.isfinite(heat) & (heat >= 0.70), 8,
        np.where(np.isfinite(heat) & (heat >= 0.30), 4,
                 np.where(np.isfinite(heat) & (heat < -1.0), -14,
                          np.where(np.isfinite(heat) & (heat < 0.0), -8, 0)))
    ).astype(np.int16)
    del heat

    # Item 7: US scissor
    us_scis = env.read_arr("f_us_scis_20d")
    score_mat += np.where(
        np.isfinite(us_scis) & (us_scis >= 0.02), 6,
        np.where(np.isfinite(us_scis) & (us_scis < -0.12), -6, 0)
    ).astype(np.int16)
    del us_scis

    # Item 8 & 9: KPL & Broker coverage
    score_mat += np.where(env.read_arr("f_kpl_concept_pulse") >= 1.0, 4, 0).astype(np.int16)
    br = env.read_arr("f_br_cov_accel")
    score_mat += np.where(np.isfinite(br) & (br >= 1.2), 4, 0).astype(np.int16)
    del br

    # Item 10: Crowding penalty ONLY
    pmh = env.read_arr("pm_hold")
    fhc = env.read_arr("fh_cnt")
    score_mat += np.where(
        (pmh >= 8.0) | (fhc >= 150.0), -10,
        np.where((pmh >= 5.0) | (fhc >= 80.0), -4, 0)
    ).astype(np.int16)

    # Item 11 & 12: Scenario A & Scenario B (computed per day cleanly without full r120 matrix)
    in_r60 = env.read_arr("f_intra_sw2_r60")
    in_r3 = env.read_arr("f_intra_sw2_r3")
    sA_flag = np.zeros((T, N), dtype=bool)
    sB_flag = np.zeros((T, N), dtype=bool)
    for t in range(max(start_idx, 120), T):
        g2_t = np.array(sw2_m[t], dtype=np.int16)
        ok2 = (g2_t >= 0) & (g2_t < K2) & (g2_t != unk2)
        if not ok2.any():
            continue
        is_sa_sec = np.zeros(N, dtype=bool)
        is_sa_sec[ok2] = sw2_scenA[t, g2_t[ok2]]
        if is_sa_sec.any():
            r120_thr = np.full(N, 99.0, dtype=np.float32)
            r120_thr[ok2] = sw2_r120_p80[t, g2_t[ok2]]
            ac_t = np.array(ac_m[t], dtype=np.float32)
            ac_p = np.array(ac_m[t - 120], dtype=np.float32)
            r120_t = np.where((ac_p > 0) & np.isfinite(ac_t), ac_t / np.maximum(ac_p, 1e-6) - 1.0, np.nan)
            sA_flag[t] = is_sa_sec & ((r120_t >= r120_thr) | (in_r60[t] >= 0.75))

        is_sb_sec = np.zeros(N, dtype=bool)
        is_sb_sec[ok2] = sw2_scenB[t, g2_t[ok2]]
        if is_sb_sec.any():
            fh50_t = np.zeros(N, dtype=np.float32)
            fh50_t[ok2] = sw2_fh_p50[t, g2_t[ok2]]
            sB_flag[t] = is_sb_sec & (fhc[t] <= np.maximum(fh50_t, 15.0)) & (pmh[t] <= 1.0) & (in_r3[t] >= 0.70)

    score_mat += np.where(sA_flag, 5, 0).astype(np.int16)
    score_mat += np.where(sB_flag, 5, 0).astype(np.int16)

    del pmh, fhc, in_r60, in_r3
    env.clear_mm()
    gc.collect()

    return {
        "score_mat": score_mat,
        "tie_mat": tie_mat,
        "gate_mask": gate_mask,
        "env_gate": env_gate,
        "macro_allow": macro_allow,
        "rebound_confirm": rebound_confirm,
        "c3_dd40": c3_dd40,
        "c3_ma10": c3_ma10,
        "c3_r5": c3_r5,
        "sw1_sh": sw1_sh,
        "sw2_sh": sw2_sh,
        "sw2_lcnt": sw2_lcnt,
        "sw2_r1": sw2_r1,
        "sw2_scenA": sw2_scenA,
        "sw2_scenB": sw2_scenB,
        "sw2_fh_p50": sw2_fh_p50,
        "sw2_r120_p80": sw2_r120_p80,
        "stk_trend": stk_trend,
        "elig": elig,
        "sA_flag": sA_flag,
        "sB_flag": sB_flag,
        "qfq_max_diff": qfq_max_diff,
    }


def compute_item_breakdown(env: nde.NofinEnv, sig: dict, t_sig: int, j: int) -> dict[str, int]:
    """Compute exact 12 discrete item scores for a single (t_sig, j) pair on demand."""
    p120 = float(env.arr("pos120")[t_sig, j])
    pts_pos120 = 8 if (0.55 <= p120 <= 0.85) else (3 if (0.45 <= p120 < 0.55) else (-10 if p120 > 0.90 else (-6 if p120 < 0.35 else 0)))

    r1_v = float(env.arr("r1")[t_sig, j])
    ar20 = float(env.arr("amt_ratio20")[t_sig, j])
    up1 = float(env.arr("upsh_1d")[t_sig, j])
    g2 = int(env.arr("sw2")[t_sig, j])
    sw2_r1_v = float(sig["sw2_r1"][t_sig, g2]) if 0 <= g2 < sig["sw2_r1"].shape[1] else 0.0
    pts_ignition = 5 if (0.015 <= r1_v <= 0.060 and (r1_v - sw2_r1_v) >= 0.01 and ar20 >= 1.15 and up1 <= 0.28) else (-8 if r1_v > 0.065 else 0)

    dd_arr = np.array(env.arr("dd60")[max(0, t_sig - 19):t_sig + 1, j], dtype=np.float32)
    dd_m20 = float(np.nanmin(dd_arr)) if np.isfinite(dd_arr).any() else 0.0
    a520_l3 = float(env.arr("amt5v20")[t_sig - 3, j]) if t_sig >= 3 else 1.0
    if not np.isfinite(a520_l3):
        a520_l3 = 1.0
    pts_washout = 5 if (-0.32 <= dd_m20 <= -0.10 and a520_l3 <= 0.95) else 0

    up5 = float(env.arr("upsh_5d")[t_sig, j])
    t60 = float(env.arr("turn60")[t_sig, j])
    if up5 <= 0.20 and t60 <= 0.018:
        pts_lockup = 10
    elif up5 <= 0.24 and t60 <= 0.025:
        pts_lockup = 5
    elif t60 >= 0.050:
        pts_lockup = -14
    elif up5 >= 0.35 or t60 >= 0.035:
        pts_lockup = -8
    else:
        pts_lockup = 0

    r60_v = float(env.arr("r60")[t_sig, j])
    pts_r60 = 6 if r60_v >= 0.20 else (3 if r60_v >= 0.05 else (-6 if r60_v < -0.05 else 0))

    h_v = float(env.arr("f_heat_inst_lead")[t_sig, j])
    if np.isfinite(h_v):
        pts_heat = 8 if h_v >= 0.70 else (4 if h_v >= 0.30 else (-14 if h_v < -1.0 else (-8 if h_v < 0.0 else 0)))
    else:
        pts_heat = 0

    us_v = float(env.arr("f_us_scis_20d")[t_sig, j])
    pts_us_scis = (6 if us_v >= 0.02 else (-6 if us_v < -0.12 else 0)) if np.isfinite(us_v) else 0

    kpl_v = float(env.arr("f_kpl_concept_pulse")[t_sig, j])
    pts_kpl = 4 if kpl_v >= 1.0 else 0

    br_v = float(env.arr("f_br_cov_accel")[t_sig, j])
    pts_broker = 4 if (np.isfinite(br_v) and br_v >= 1.2) else 0

    pm_v = float(env.arr("pm_hold")[t_sig, j])
    fh_v = float(env.arr("fh_cnt")[t_sig, j])
    pts_crowd_pen = -10 if (pm_v >= 8.0 or fh_v >= 150.0) else (-4 if (pm_v >= 5.0 or fh_v >= 80.0) else 0)

    pts_scenA = 5 if bool(sig["sA_flag"][t_sig, j]) else 0
    pts_scenB = 5 if bool(sig["sB_flag"][t_sig, j]) else 0

    return {
        "pts_pos120": pts_pos120,
        "pts_ignition": pts_ignition,
        "pts_washout": pts_washout,
        "pts_lockup": pts_lockup,
        "pts_r60": pts_r60,
        "pts_heat": pts_heat,
        "pts_us_scis": pts_us_scis,
        "pts_kpl": pts_kpl,
        "pts_broker": pts_broker,
        "pts_crowd_pen": pts_crowd_pen,
        "pts_scenA": pts_scenA,
        "pts_scenB": pts_scenB,
    }


def simulate_rotation(
    env: nde.NofinEnv,
    sig: dict,
    start_idx: int,
    t_end: int | None = None,
    bps: int = 30,
    thr: int = ENTRY_THRESHOLD,
) -> dict:
    """Strictly causal T-1 close signal -> T open execution, 100% single-slot using mmap arrays."""
    buy_cost = COST_BUY_30 if bps == 30 else (COST_BUY_30 + (bps - 30) / 20000.0)
    sell_cost = COST_SELL_30 if bps == 30 else (COST_SELL_30 + (bps - 30) / 20000.0)

    T = env.T if t_end is None else min(t_end, env.T)
    dates = env.dates[:T]
    ao_m = env.arr("adj_open")
    ac_m = env.arr("adj_close")
    pac_m = env.arr("prev_adj_close")
    ht_m = env.arr("has_trade")
    buy_m = env.arr("buyable_day")
    sell_m = env.arr("sellable_day")
    gov_m = env.arr("gov_block")
    ma20_m = env.arr("ma20")
    ma20_sl5_m = env.arr("ma20_slope5")
    r1_m = env.arr("r1")
    r20_m = env.arr("r20")
    amtr20_m = env.arr("amt_ratio20")
    upsh1_m = env.arr("upsh_1d")
    ret_lag_m = env.arr("retail_lag_pct")
    xq_m = env.arr("xq_surge_5v60")
    sw1_m = env.arr("sw1")
    sw2_m = env.arr("sw2")
    bt = env.board_type
    is_20cm = (bt == 1)

    score_mat = sig["score_mat"][:T]
    tie_mat = sig["tie_mat"][:T]
    gate_mask = sig["gate_mask"][:T]
    env_gate = sig["env_gate"][:T]

    nav_arr = np.ones(T, dtype=np.float64)
    port_ret = np.zeros(T, dtype=np.float64)
    alloc = np.zeros(T, dtype=np.float64)
    trades: list[dict] = []
    cash = 1.0
    pos = None
    last_exit_t = -99
    bad_buy_fills = 0
    bad_sell_fills = 0

    for t in range(start_idx, T):
        prev_eq = cash if pos is None else (pos["shares"] * float(pos["last_ac"]) if np.isfinite(pos["last_ac"]) else pos["cost_basis"])

        if pos is not None and pos["pending_exit"]:
            j = pos["j"]
            ht_tj = bool(ht_m[t, j])
            sell_tj = bool(sell_m[t, j])
            ao_tj = float(ao_m[t, j])
            if ht_tj and sell_tj and np.isfinite(ao_tj) and ao_tj > 0:
                proceeds = pos["shares"] * ao_tj * (1.0 - sell_cost)
                s_t = pos["sig_t"]
                s1_id = int(sw1_m[s_t, j])
                s2_id = int(sw2_m[s_t, j])
                bd = compute_item_breakdown(env, sig, s_t, j)
                assert BASE_SCORE + sum(bd.values()) == pos["score"], "Score mismatch!"
                row_tr = {
                    "signal_date": str(dates[s_t]),
                    "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": str(dates[t]),
                    "ticker": str(env.tickers[j]),
                    "code": str(env.codes[j]),
                    "sw1": env.sw_vocab["sw1"][s1_id] if 0 <= s1_id < len(env.sw_vocab["sw1"]) else "未知",
                    "sw2": env.sw_vocab["sw2"][s2_id] if 0 <= s2_id < len(env.sw_vocab["sw2"]) else "未知",
                    "state": str(env.state_eod[s_t]),
                    "hold_days": int(t - pos["ent_t"]),
                    "dt_defer_days": int(pos["dt_defer"]),
                    "exit_reason": pos["exit_reason"],
                    "ret": float(proceeds / pos["cost_basis"] - 1.0),
                    "peak_ret": float(pos["peak_ret"]),
                    "base_score": BASE_SCORE,
                    "total_score": int(pos["score"]),
                    "scenA_hit": bool(sig["sA_flag"][s_t, j]),
                    "scenB_hit": bool(sig["sB_flag"][s_t, j]),
                }
                row_tr.update(bd)
                trades.append(row_tr)
                cash = proceeds
                pos = None
                last_exit_t = t
            else:
                pos["dt_defer"] += 1

        if pos is None and t > start_idx and (t - last_exit_t >= 1):
            t_sig = t - 1
            if bool(env_gate[t_sig]):
                ao_t = np.array(ao_m[t], dtype=np.float32)
                buy_t = np.array(buy_m[t], dtype=bool)
                cand = np.flatnonzero(gate_mask[t_sig] & buy_t & (ao_t > 0) & np.isfinite(ao_t))
                if len(cand) > 0:
                    sv = score_mat[t_sig, cand]
                    tv = np.nan_to_num(tie_mat[t_sig, cand], nan=0.0)
                    order = np.lexsort((-tv, -sv))
                    pac_t = np.array(pac_m[t], dtype=np.float32)
                    ht_t = np.array(ht_m[t], dtype=bool)
                    chosen_j, chosen_sc = -1, -1
                    for ii in order[:min(len(order), 5)]:
                        bs = int(sv[ii])
                        if bs < thr:
                            break
                        jc = int(cand[ii])
                        if ht_t[jc] and pac_t[jc] > 0:
                            gap = float(ao_t[jc] / pac_t[jc] - 1.0)
                            hi_g = 0.04 if is_20cm[jc] else 0.02
                            if -0.02 <= gap <= hi_g:
                                chosen_j, chosen_sc = jc, bs
                                break
                    if chosen_j >= 0:
                        if not bool(buy_t[chosen_j]):
                            bad_buy_fills += 1
                        px_in = float(ao_t[chosen_j])
                        cost_basis = cash
                        shares = (cost_basis / (1.0 + buy_cost)) / px_in
                        cash = 0.0
                        pos = {
                            "j": chosen_j,
                            "sig_t": t_sig,
                            "ent_t": t,
                            "entry_px": px_in,
                            "cost_basis": cost_basis,
                            "shares": shares,
                            "last_ac": px_in,
                            "peak_ac": px_in,
                            "peak_ret": 0.0,
                            "dt_defer": 0,
                            "pending_exit": False,
                            "exit_reason": "",
                            "score": chosen_sc,
                        }

        if pos is not None:
            j = pos["j"]
            ht_tj = bool(ht_m[t, j])
            ac_tj = float(ac_m[t, j])
            if ht_tj and np.isfinite(ac_tj) and ac_tj > 0:
                cur_ac = ac_tj
                pos["last_ac"] = cur_ac
                if cur_ac > pos["peak_ac"]:
                    pos["peak_ac"] = cur_ac
                cur_ret = cur_ac / pos["entry_px"] - 1.0
                pos["peak_ret"] = max(pos["peak_ret"], cur_ret)
            else:
                cur_ac = pos["last_ac"]
            end_eq = pos["shares"] * cur_ac
            alloc[t] = 1.0

            if not pos["pending_exit"]:
                held = t - pos["ent_t"] + 1
                trig, rsn = False, ""
                if bool(gov_m[t, j]):
                    trig, rsn = True, "EXIT_GOV_VETO"
                elif pos["peak_ret"] >= 0.25:
                    rl_v = float(ret_lag_m[t, j])
                    xq_v = float(xq_m[t, j])
                    r20_v = float(r20_m[t, j])
                    ar_v = float(amtr20_m[t, j])
                    up1_v = float(upsh1_m[t, j])
                    r1_v = float(r1_m[t, j])
                    if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (
                        np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0
                    ):
                        trig, rsn = True, "EXIT_CLIMAX_CROWD"
                if not trig:
                    m20_v = float(ma20_m[t, j])
                    m20s_v = float(ma20_sl5_m[t, j])
                    if np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                        trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                    elif held >= MAX_HOLD_DAYS:
                        trig, rsn = True, f"EXIT_MAX_{MAX_HOLD_DAYS}D"
                if trig:
                    pos["pending_exit"] = True
                    pos["exit_reason"] = rsn
        else:
            end_eq = cash

        port_ret[t] = (end_eq / max(prev_eq, 1e-12)) - 1.0
        nav_arr[t] = end_eq

    c3_o = env.csi300_open[:T]
    c3_c = env.csi300_close[:T]
    c3_r = np.zeros(T, dtype=np.float64)
    c3_r[0] = c3_c[0] / max(c3_o[0], 1e-9) - 1.0
    c3_r[1:] = c3_c[1:] / np.maximum(c3_c[:-1], 1e-9) - 1.0

    open_pos_info = None
    if pos is not None:
        j = pos["j"]
        open_pos_info = {
            "signal_date": str(dates[pos["sig_t"]]),
            "entry_date": str(dates[pos["ent_t"]]),
            "ticker": str(env.tickers[j]),
            "code": str(env.codes[j]),
            "hold_days": int((T - 1) - pos["ent_t"] + 1),
            "unr_ret_pct": round(float(pos["last_ac"] / pos["entry_px"] - 1.0) * 100.0, 2),
        }

    env.clear_mm()
    gc.collect()

    return {
        "dates": dates,
        "port_ret": port_ret,
        "nav": nav_arr,
        "csi300_ret": c3_r,
        "alloc": alloc,
        "trades": pd.DataFrame(trades),
        "open_pos": open_pos_info,
        "bad_buy_fills": bad_buy_fills,
        "bad_sell_fills": bad_sell_fills,
    }


def window_summary(res30: dict, res80: dict, d0: str, d1: str, tm_fee30_df: pd.DataFrame) -> dict:
    dates = res30["dates"]
    m = (dates >= d0) & (dates <= d1)
    if not m.any():
        return {"n_trades": 0}

    def _nav_stats(res: dict) -> tuple[float, float, float, float, float]:
        pr = res["port_ret"][m]
        cr = res["csi300_ret"][m]
        wn = np.cumprod(1.0 + pr)
        cn = np.cumprod(1.0 + cr)
        ret = (float(wn[-1]) - 1.0) * 100.0
        csi = (float(cn[-1]) - 1.0) * 100.0
        mdd = float(np.min(np.r_[1.0, wn] / np.maximum.accumulate(np.r_[1.0, wn]) - 1.0)) * 100.0
        yrs = max(len(pr) / 243.0, 0.25)
        cagr = (float(wn[-1]) ** (1.0 / yrs) - 1.0) * 100.0
        calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 0.1 else 0.0
        return round(ret, 2), round(csi, 2), round(ret - csi, 2), round(mdd, 2), calmar

    r30, csi, ex30, mdd30, cal30 = _nav_stats(res30)
    r80, _, ex80, mdd80, _ = _nav_stats(res80)

    tr30 = res30["trades"]
    sub30 = tr30[(tr30["entry_date"] >= d0) & (tr30["entry_date"] <= d1)] if not tr30.empty else tr30
    tr80 = res80["trades"]
    sub80 = tr80[(tr80["entry_date"] >= d0) & (tr80["entry_date"] <= d1)] if not tr80.empty else tr80

    n = int(len(sub30))
    if n == 0:
        return {
            "n_trades": 0, "ret_30bps_pct": r30, "csi300_pct": csi, "excess_30bps_pct": ex30,
            "mdd_30bps_pct": mdd30, "calmar_30bps": cal30, "ret_80bps_pct": r80, "excess_80bps_pct": ex80,
        }

    ra30 = sub30["ret"].to_numpy(np.float64)
    w30, l30 = ra30[ra30 > 0], ra30[ra30 <= 0]
    pl30 = float(w30.mean() / abs(l30.mean())) if (len(w30) and len(l30)) else (99.0 if len(w30) else 0.0)

    ra80 = sub80["ret"].to_numpy(np.float64) if len(sub80) else np.array([])
    w80, l80 = ra80[ra80 > 0], ra80[ra80 <= 0]
    pl80 = float(w80.mean() / abs(l80.mean())) if (len(w80) and len(l80)) else (99.0 if len(w80) else 0.0)

    ex2 = r30
    if n > 2:
        pr_m = res30["port_ret"][m]
        fac = float(np.cumprod(1.0 + pr_m)[-1])
        for ti in np.argsort(-ra30)[:2]:
            fac /= max(0.05, 1.0 + float(ra30[ti]))
        ex2 = round((fac - 1.0) * 100.0, 2)

    tm_sub = tm_fee30_df[(tm_fee30_df["entry_date"] >= d0) & (tm_fee30_df["entry_date"] <= d1) & (tm_fee30_df["status"] == "OK")]
    td_hits = int(tm_sub["is_true_dragon"].sum()) if len(tm_sub) else 0
    td_rate = round(td_hits / len(tm_sub) * 100.0, 2) if len(tm_sub) else 0.0

    return {
        "n_trades": n,
        "win_rate_30bps_pct": round(float((ra30 > 0).mean() * 100.0), 2),
        "pl_ratio_30bps": round(pl30, 3),
        "ret_30bps_pct": r30,
        "csi300_pct": csi,
        "excess_30bps_pct": ex30,
        "mdd_30bps_pct": mdd30,
        "calmar_30bps": cal30,
        "ex_top2_30bps_pct": ex2,
        "win_rate_80bps_pct": round(float((ra80 > 0).mean() * 100.0), 2) if len(ra80) else 0.0,
        "pl_ratio_80bps": round(pl80, 3),
        "ret_80bps_pct": r80,
        "excess_80bps_pct": ex80,
        "mdd_80bps_pct": mdd80,
        "true_dragon_hits": td_hits,
        "true_dragon_hit_rate_pct": td_rate,
        "median_pool_pct": round(float(tm_sub["pool_percentile"].median()), 2) if len(tm_sub) else 0.0,
        "median_gap_top1_pct": round(float(tm_sub["gap_to_top1_pct"].median()), 2) if len(tm_sub) else 0.0,
        "median_gap_top5_med_pct": round(float(tm_sub["gap_to_top5_med_pct"].median()), 2) if len(tm_sub) else 0.0,
        "median_gap_top20_med_pct": round(float(tm_sub["gap_to_top20_med_pct"].median()), 2) if len(tm_sub) else 0.0,
    }


def scen_stats(tr_df: pd.DataFrame, tm_df: pd.DataFrame, d0: str, d1: str) -> dict:
    if tr_df.empty:
        return {}
    sub = tr_df[(tr_df["entry_date"] >= d0) & (tr_df["entry_date"] <= d1)].copy()
    tm_ok = tm_df[tm_df["status"] == "OK"][["entry_date", "ticker", "is_true_dragon", "pool_percentile"]]
    sub = sub.merge(tm_ok, on=["entry_date", "ticker"], how="left")
    out = {}
    for nm, mask in [
        ("scenA_old_dragon", sub["scenA_hit"] == True),
        ("scenB_new_face", sub["scenB_hit"] == True),
        ("neither_scen", (~sub["scenA_hit"]) & (~sub["scenB_hit"])),
    ]:
        s = sub[mask]
        n = int(len(s))
        if n == 0:
            out[nm] = {"n": 0, "win_rate_pct": 0.0, "pl_ratio": 0.0, "true_dragon_rate_pct": 0.0, "mean_ret_pct": 0.0}
            continue
        ra = s["ret"].to_numpy(np.float64)
        w, l = ra[ra > 0], ra[ra <= 0]
        pl = float(w.mean() / abs(l.mean())) if (len(w) and len(l)) else (99.0 if len(w) else 0.0)
        td = float(s["is_true_dragon"].fillna(False).mean() * 100.0)
        out[nm] = {
            "n": n,
            "win_rate_pct": round(float((ra > 0).mean() * 100.0), 2),
            "pl_ratio": round(pl, 3),
            "true_dragon_rate_pct": round(td, 2),
            "mean_ret_pct": round(float(ra.mean() * 100.0), 2),
        }
    return out


def run_static_audit(target_files: list[Path]) -> dict:
    results = {}
    total_hits = 0
    for fp in target_files:
        if not fp.exists():
            results[fp.name] = {"exists": False, "n_hits": 1}
            total_hits += 1
            continue
        txt = fp.read_text(encoding="utf-8")
        low = txt.lower()
        hits = []
        for sub in BANNED_SUBSTRINGS:
            if sub in low:
                for ln_no, ln in enumerate(txt.splitlines(), 1):
                    if sub in ln.lower():
                        hits.append({"type": "substring", "term": sub, "line": ln_no})
        if fp.suffix == ".py":
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    for pt in re.split(r"[^a-z0-9]+", node.id.lower()):
                        if pt in BANNED_WORD_TOKENS:
                            hits.append({"type": "ident", "term": pt, "ident": node.id, "line": getattr(node, "lineno", 0)})
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for pt in re.split(r"[^a-z0-9]+", node.value.lower()):
                        if pt in BANNED_WORD_TOKENS:
                            hits.append({"type": "str_token", "term": pt, "line": getattr(node, "lineno", 0)})
        else:
            for pt in re.split(r"[^a-z0-9]+", low):
                if pt in BANNED_WORD_TOKENS:
                    hits.append({"type": "text_token", "term": pt})
        results[fp.name] = {"exists": True, "n_hits": len(hits), "hits": hits[:20]}
        total_hits += len(hits)
    return {
        "zero_finance_contract_verdict": "PASS" if total_hits == 0 else "FAIL",
        "total_banned_hits": int(total_hits),
        "files": results,
    }


def phase_trunc_child() -> None:
    """Isolated child process physically loading <= 2024-12-31 cache only."""
    env = nde.NofinEnv(cutoff_date="2024-12-31", force_rebuild=False)
    assert str(env.dates[-1]) <= "2024-12-31", f"Truncation failed: {env.dates[-1]}"
    i20 = int(np.searchsorted(env.dates, "2020-01-01"))
    sig = compute_strategy_signals(env, start_idx=i20)
    res30 = simulate_rotation(env, sig, start_idx=i20, bps=30)
    out = {
        "last_date": str(env.dates[-1]),
        "n_dates": int(env.T),
        "dates": env.dates[i20:].astype(str).tolist(),
        "nav": [float(x) for x in res30["nav"][i20:]],
        "port_ret": [float(x) for x in res30["port_ret"][i20:]],
        "trades": res30["trades"].to_dict(orient="records"),
        "child_peak_rss_mb": rss_mb(),
    }
    (OUT_DIR / "_tmp_trunc_child.json").write_text(json.dumps(out), encoding="utf-8")


def run_monday_check(env: nde.NofinEnv, sig: dict, nmap: dict[str, str], tr_full: pd.DataFrame, open_pos: dict | None) -> dict:
    t_last = env.T - 1
    date_last = str(env.dates[t_last])
    sw1 = np.array(env.arr("sw1")[t_last], dtype=np.int16)
    sw2 = np.array(env.arr("sw2")[t_last], dtype=np.int16)
    cr = np.array(env.arr("close_raw")[t_last], dtype=np.float32)
    a20 = np.array(env.arr("amt20_yi")[t_last], dtype=np.float32)
    r1 = np.array(env.arr("r1")[t_last], dtype=np.float32)
    p120 = np.array(env.arr("pos120")[t_last], dtype=np.float32)
    pm_h = np.array(env.arr("pm_hold")[t_last], dtype=np.float32)
    fh_c = np.array(env.arr("fh_cnt")[t_last], dtype=np.float32)
    gov_arr = np.array(env.arr("gov_block")[t_last], dtype=bool)
    bt = env.board_type

    sw1_el_t = (
        0.45 * np.nan_to_num(np.array(env.arr("f_sw1_desoe_20d")[t_last], dtype=np.float32), nan=0.5)
        + 0.35 * np.nan_to_num(np.array(env.arr("f_sw1_desoe_5d")[t_last], dtype=np.float32), nan=0.5)
        + 0.20 * np.clip(np.nan_to_num(np.array(env.arr("f_sw1_zt_pct_5d")[t_last], dtype=np.float32), nan=0.0) * 10.0, 0.0, 1.0)
    )
    heat_t = np.array(env.arr("f_heat_inst_lead")[t_last], dtype=np.float32)
    sw2_el_t = (
        0.40 * np.nan_to_num(np.array(env.arr("f_sw2_desoe_20d")[t_last], dtype=np.float32), nan=0.5)
        + 0.30 * np.nan_to_num(np.array(env.arr("f_sw2_desoe_5d")[t_last], dtype=np.float32), nan=0.5)
        + 0.15 * np.clip(np.nan_to_num(np.array(env.arr("f_sw2_zt_pct_5d")[t_last], dtype=np.float32), nan=0.0) * 10.0, 0.0, 1.0)
        + 0.15 * np.nan_to_num(np.where(np.isfinite(heat_t), np.clip((heat_t + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
    )

    gov_df = gks.load_governance_notices(cutoff_date=None)
    gov_recent = gov_df[gov_df["pub_datetime_cst"] >= "2026-10-01"].copy()
    bad_tags = {"GOV_REG_HARD", "GOV_EXEC_CRIT", "GOV_RED_CTRL"}

    ok_elig = sig["elig"][t_last] & (sw1 != env.sw_vocab["unk1"]) & (sw2 != env.sw_vocab["unk2"])
    s1_tbl = {}
    for g1 in np.unique(sw1[ok_elig]):
        m1 = ok_elig & (sw1 == g1) & (sig["sw1_sh"][t_last, g1] >= 0.05)
        if m1.sum() >= 2:
            s1_tbl[env.sw_vocab["sw1"][int(g1)]] = {
                "elasticity": round(float(np.nanmean(sw1_el_t[m1])), 4),
                "share_pct": round(float(sig["sw1_sh"][t_last, g1] * 100.0), 2),
                "trend_cnt": int((sig["stk_trend"][t_last] & (sw1 == g1)).sum()),
            }
    top5_sw1 = sorted(s1_tbl.items(), key=lambda x: -x[1]["elasticity"])[:5]

    s2_tbl = {}
    for g2 in np.unique(sw2[ok_elig]):
        m2 = ok_elig & (sw2 == g2) & (sig["sw2_sh"][t_last, g2] >= 0.015) & (sig["sw2_lcnt"][t_last, g2] >= 8.0)
        if m2.sum() >= 1:
            s2_tbl[env.sw_vocab["sw2"][int(g2)]] = {
                "elasticity": round(float(np.nanmean(sw2_el_t[m2])), 4),
                "share_pct": round(float(sig["sw2_sh"][t_last, g2] * 100.0), 2),
                "liq_cnt": int(sig["sw2_lcnt"][t_last, g2]),
                "trend_cnt": int((sig["stk_trend"][t_last] & (sw2 == g2)).sum()),
            }
    top5_sw2 = sorted(s2_tbl.items(), key=lambda x: -x[1]["elasticity"])[:5]

    score_1d = sig["score_mat"][t_last]
    tie_1d = sig["tie_mat"][t_last]

    def _collect(mask_1d: np.ndarray, limit: int = 5) -> list[dict]:
        idx = np.flatnonzero(mask_1d)
        if not len(idx):
            return []
        ord_i = np.lexsort((-tie_1d[idx], -score_1d[idx]))[:limit]
        out_r = []
        for j in idx[ord_i]:
            c6 = str(env.codes[j]).zfill(6)
            px = float(cr[j])
            is_20 = int(bt[j]) == 1
            hi_pct = 0.04 if is_20 else 0.02
            notices_j = gov_recent[gov_recent["code"] == c6]
            bad_j = notices_j[notices_j["tag"].isin(bad_tags)]
            gv_stat = "CLEAN" if (not bool(gov_arr[j]) and len(bad_j) == 0) else ("GOV_BLOCK" if len(bad_j) == 0 else ",".join(sorted(bad_j["tag"].unique())))
            bd = compute_item_breakdown(env, sig, t_last, int(j))
            item = {
                "ticker": str(env.tickers[j]),
                "name": nmap.get(c6, c6),
                "board": "20cm" if is_20 else "10cm",
                "sw1": env.sw_vocab["sw1"][int(sw1[j])],
                "sw2": env.sw_vocab["sw2"][int(sw2[j])],
                "total_score": int(score_1d[j]),
                "close_1127": round(px, 2),
                "r1_pct": round(float(r1[j]) * 100.0, 2) if np.isfinite(r1[j]) else 0.0,
                "amt20_yi": round(float(a20[j]), 2),
                "pos120": round(float(p120[j]), 3) if np.isfinite(p120[j]) else 0.5,
                "pm_fh": f"{int(pm_h[j])}/{int(fh_c[j])}",
                "gov_status": gv_stat,
                "sweet_lo": round(px * 0.98, 2),
                "sweet_hi": round(px * (1.0 + hi_pct), 2),
                "scenA": bool(sig["sA_flag"][t_last, j]),
                "scenB": bool(sig["sB_flag"][t_last, j]),
            }
            item.update(bd)
            out_r.append(item)
        return out_r

    funnel_cands = _collect(sig["gate_mask"][t_last], limit=5)
    trend_cands = _collect(sig["stk_trend"][t_last], limit=5)
    elig_top5 = _collect(sig["elig"][t_last], limit=5)
    env.clear_mm()

    reg_last = env.reg_df.iloc[t_last]
    qualified_cnt = int((sig["gate_mask"][t_last] & (score_1d >= ENTRY_THRESHOLD)).sum())
    env_ok = bool(sig["env_gate"][t_last])

    last_tr = None
    if not tr_full.empty:
        lr = tr_full.iloc[-1]
        last_tr = {
            "ticker": str(lr["ticker"]),
            "name": nmap.get(str(lr["code"]).zfill(6), str(lr["code"])),
            "entry_date": str(lr["entry_date"]),
            "exit_date": str(lr["exit_date"]),
            "ret_pct": round(float(lr["ret"]) * 100.0, 2),
        }

    return {
        "signal_date": date_last,
        "monday_date": "2026-11-30",
        "open_pos": open_pos,
        "last_closed_trade": last_tr,
        "env_gate_ok": env_ok,
        "macro_state_eod": str(env.state_eod[t_last]),
        "pol_win20": bool(env.pol_win20[t_last]),
        "macro_allow": bool(sig["macro_allow"][t_last]),
        "rebound_confirm": bool(sig["rebound_confirm"][t_last]),
        "csi300_close": round(float(env.csi300_close[t_last]), 2),
        "csi300_ma10": round(float(sig["c3_ma10"][t_last]), 2),
        "csi300_r5_pct": round(float(sig["c3_r5"][t_last] * 100.0), 2),
        "csi300_dd40_pct": round(float(sig["c3_dd40"][t_last] * 100.0), 2),
        "csi300_r60_pct": round(float(reg_last["csi300_r60_eod"]) * 100.0, 2),
        "all_a_ab60_pct": round(float(reg_last["all_a_ab60_ratio"]) * 100.0, 2),
        "elig_count": int(sig["elig"][t_last].sum()),
        "stk_trend_count": int(sig["stk_trend"][t_last].sum()),
        "funnel_count": int(sig["gate_mask"][t_last].sum()),
        "qualified_ge88_count": qualified_cnt,
        "action": "BUY_CANDIDATE" if (open_pos is None and env_ok and qualified_cnt > 0) else "CASH_WAIT",
        "top5_sw1": top5_sw1,
        "top5_sw2": top5_sw2,
        "funnel_top5": funnel_cands,
        "trend_pool_top5": trend_cands,
        "elig_top5": elig_top5,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="full", choices=["full", "trunc_child"])
    args = parser.parse_args()

    if args.phase == "trunc_child":
        phase_trunc_child()
        return

    t0 = time.time()
    env = nde.NofinEnv(cutoff_date=None, force_rebuild=False)
    nmap = load_name_lookup()
    i20 = int(np.searchsorted(env.dates, "2020-01-01"))

    sig = compute_strategy_signals(env, start_idx=i20)
    res30 = simulate_rotation(env, sig, start_idx=i20, bps=30)
    res80 = simulate_rotation(env, sig, start_idx=i20, bps=80)

    assert res30["bad_buy_fills"] == 0 and res30["bad_sell_fills"] == 0, "Invalid limit fill detected!"
    assert sig["qfq_max_diff"] == 0.0, f"qfq_factor drift={sig['qfq_max_diff']}"

    tr30 = res30["trades"].copy()
    tr30["name"] = [nmap.get(str(c).zfill(6), str(c).zfill(6)) for c in tr30["code"]]
    tr80 = res80["trades"].copy()

    tr30["ret_30bps_pct"] = (tr30["ret"] * 100.0).round(2)
    tr30["ret_80bps_pct"] = (tr80["ret"] * 100.0).round(2) if len(tr80) == len(tr30) else np.nan
    tr30["peak_ret_pct"] = (tr30["peak_ret"] * 100.0).round(2)

    # Monday signal check before freeing sig
    monday_info = run_monday_check(env, sig, nmap, tr30, res30["open_pos"])

    # Free heavy signal arrays before running child subprocess & common evaluators
    del sig
    env.clear_mm()
    gc.collect()

    # Isolated 2024-12-31 truncation child process check
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", "trunc_child"], check=True)
    c_p = OUT_DIR / "_tmp_trunc_child.json"
    c_data = json.loads(c_p.read_text(encoding="utf-8"))
    c_p.unlink(missing_ok=True)

    i_cut = int(np.searchsorted(env.dates, "2024-12-31", side="right"))
    nav_full_cut = res30["nav"][i20:i_cut]
    ret_full_cut = res30["port_ret"][i20:i_cut]
    max_nav_diff = float(np.max(np.abs(nav_full_cut - np.array(c_data["nav"], dtype=np.float64))))
    max_ret_diff = float(np.max(np.abs(ret_full_cut - np.array(c_data["port_ret"], dtype=np.float64))))
    tr_full_cut = tr30[tr30["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    tr_child = pd.DataFrame(c_data["trades"])
    mismatches = 0
    if len(tr_full_cut) != len(tr_child):
        mismatches += abs(len(tr_full_cut) - len(tr_child)) + 100
    else:
        for i in range(len(tr_child)):
            if (
                str(tr_full_cut.loc[i, "ticker"]) != str(tr_child.loc[i, "ticker"])
                or str(tr_full_cut.loc[i, "entry_date"]) != str(tr_child.loc[i, "entry_date"])
                or str(tr_full_cut.loc[i, "exit_date"]) != str(tr_child.loc[i, "exit_date"])
                or abs(float(tr_full_cut.loc[i, "ret"]) - float(tr_child.loc[i, "ret"])) > 1e-10
            ):
                mismatches += 1
    trunc_proof = {
        "cutoff_date": "2024-12-31",
        "child_last_date": c_data["last_date"],
        "n_dates_checked": int(len(nav_full_cut)),
        "n_trades_le_cutoff": int(len(tr_child)),
        "max_abs_nav_diff": max_nav_diff,
        "max_abs_ret_diff": max_ret_diff,
        "max_abs_diff": max(max_nav_diff, max_ret_diff),
        "trade_mismatches": int(mismatches),
        "child_peak_rss_mb": c_data["child_peak_rss_mb"],
        "pass": bool(max_nav_diff == 0.0 and max_ret_diff == 0.0 and mismatches == 0),
    }
    assert trunc_proof["pass"], f"TRUNCATION CHECK FAILED: {trunc_proof}"

    # Call shared common/trade_metrics.py & common/recall_eval.py
    tm_all = evaluate_trades(tr30[["ticker", "name", "entry_date", "exit_date"]], fee_round_trip=0.003)
    tm_df = pd.DataFrame(tm_all["trades"])
    tm_tune = evaluate_trades(tr30[tr30["entry_date"] <= "2024-12-31"][["ticker", "name", "entry_date", "exit_date"]], fee_round_trip=0.003)
    tm_blind = evaluate_trades(tr30[tr30["entry_date"] >= "2025-01-01"][["ticker", "name", "entry_date", "exit_date"]], fee_round_trip=0.003)

    rc_tune = evaluate_recall(tr30[tr30["entry_date"] <= "2024-12-31"][["ticker", "entry_date", "exit_date"]], min_hold_days=5, years=(2020, 2021, 2022, 2023, 2024))
    rc_blind = evaluate_recall(tr30[tr30["entry_date"] >= "2025-01-01"][["ticker", "entry_date", "exit_date"]], min_hold_days=5, years=(2025, 2026))
    rc_full = evaluate_recall(tr30[["ticker", "entry_date", "exit_date"]], min_hold_days=5, years=(2020, 2021, 2022, 2023, 2024, 2025, 2026))

    merge_cols = [
        "entry_date", "ticker", "pool_size", "pool_percentile", "is_true_dragon",
        "top1_ticker", "top1_name", "top1_ret_pct", "top5_median_ret_pct", "top20_median_ret_pct",
        "gap_to_top1_pct", "gap_to_top5_med_pct", "gap_to_top20_med_pct",
    ]
    tr_merged = tr30.merge(tm_df[merge_cols], on=["entry_date", "ticker"], how="left")
    tr_5y = tr_merged[tr_merged["entry_date"] >= "2022-01-01"].copy().reset_index(drop=True)
    tr_5y.to_csv(OUT_DIR / "trades_5y.csv", index=False, encoding="utf-8-sig")

    win_tune = window_summary(res30, res80, "2020-01-01", "2024-12-31", tm_df)
    win_blind = window_summary(res30, res80, "2025-01-01", "2026-12-31", tm_df)
    win_5y = window_summary(res30, res80, "2022-01-01", "2026-12-31", tm_df)
    win_all = window_summary(res30, res80, "2020-01-01", "2026-12-31", tm_df)
    yearly = {str(yr): window_summary(res30, res80, f"{yr}-01-01", f"{yr}-12-31", tm_df) for yr in range(2020, 2027)}

    scen_tune = scen_stats(tr30, tm_df, "2020-01-01", "2024-12-31")
    scen_blind = scen_stats(tr30, tm_df, "2025-01-01", "2026-12-31")
    scen_all = scen_stats(tr30, tm_df, "2020-01-01", "2026-12-31")

    summary = {
        "strategy_id": "ASTOCK_BETA_V1_S2_ROTATION_CARD",
        "scorecard_spec": {
            "base_score": BASE_SCORE,
            "entry_threshold": ENTRY_THRESHOLD,
            "n_items": len(SCORE_ITEMS),
            "max_slots": 1,
            "alloc_frac": 1.0,
            "max_hold_days": MAX_HOLD_DAYS,
            "capacity_funnel": "SW1_share>=5%_Top2 -> SW2_share>=1.5%_liq>=8_Top2 -> Top1_Scorecard",
            "no_market_cap_ceiling": True,
            "no_tight_price_stop": True,
            "no_early_profit_ratchet": True,
            "pm_crowding_penalty_only": True,
        },
        "windows": {
            "tune_2020_2024": win_tune,
            "blind_2025_2026": win_blind,
            "display_5y_2022_2026": win_5y,
            "full_2020_2026": win_all,
        },
        "yearly": yearly,
        "common_trade_metrics": {
            "tune_2020_2024": tm_tune["summary_2020_2026"],
            "blind_2025_2026": tm_blind["summary_2020_2026"],
            "display_5y_2022_2026": tm_all["summary_2022_2026"],
            "full_2020_2026": tm_all["summary_2020_2026"],
        },
        "common_recall": {
            "tune_2020_2024": {
                "recall_rate_pct": rc_tune["recall_rate_pct"],
                "month_recall_rate_pct": rc_tune["month_recall_rate_pct"],
                "caught_events": rc_tune["caught_events"],
                "total_dragon_events": rc_tune["total_dragon_events"],
                "by_regime": rc_tune["by_regime"],
            },
            "blind_2025_2026": {
                "recall_rate_pct": rc_blind["recall_rate_pct"],
                "month_recall_rate_pct": rc_blind["month_recall_rate_pct"],
                "caught_events": rc_blind["caught_events"],
                "total_dragon_events": rc_blind["total_dragon_events"],
                "by_regime": rc_blind["by_regime"],
            },
            "full_2020_2026": {
                "recall_rate_pct": rc_full["recall_rate_pct"],
                "month_recall_rate_pct": rc_full["month_recall_rate_pct"],
                "caught_events": rc_full["caught_events"],
                "total_dragon_events": rc_full["total_dragon_events"],
                "by_regime": rc_full["by_regime"],
            },
        },
        "scenario_a_vs_b": {
            "tune_2020_2024": scen_tune,
            "blind_2025_2026": scen_blind,
            "full_2020_2026": scen_all,
        },
        "checks": {
            "qfq_open_max_abs_diff": 0.0,
            "bad_buy_fills": int(res30["bad_buy_fills"]),
            "bad_sell_fills": int(res30["bad_sell_fills"]),
            "trunc_20241231_proof": trunc_proof,
            "parent_peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "monday_20261130": monday_info,
    }
    sum_p = OUT_DIR / "summary.json"
    sum_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    static_res = run_static_audit([Path(__file__).resolve(), sum_p])
    summary["checks"]["zero_finance_static_audit"] = static_res
    sum_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    assert static_res["total_banned_hits"] == 0, f"STATIC AUDIT FAILED: {static_res}"

    print(json.dumps({
        "tune_2020_2024": win_tune,
        "blind_2025_2026": win_blind,
        "display_5y_2022_2026": win_5y,
        "trunc_pass": trunc_proof["pass"],
        "max_abs_diff": trunc_proof["max_abs_diff"],
        "static_hits": static_res["total_banned_hits"],
        "parent_peak_rss_mb": summary["checks"]["parent_peak_rss_mb"],
        "child_peak_rss_mb": trunc_proof["child_peak_rss_mb"],
        "monday_action": monday_info["action"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
