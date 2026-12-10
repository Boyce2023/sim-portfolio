#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""stage4_l50_modules.py — L5.0 Stage 4 Logic-First Modular Upgrade, 2021-2025 Calibration & Blind 2026 OOS."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
RES_CACHE = ROOT / "sim-portfolio/backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"
ATT_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_new_attention_3src_20261209"
CORR_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_concept_correlation_20261207"
RESID_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_missed_and_resid_alpha_20261207"

for _p in (str(OUT_DIR), str(ATT_DIR), str(RESID_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import attention_pit_lib as apl  # noqa: E402
import resid_alpha_lib as ral  # noqa: E402

FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")
SANITY_DATES_8 = [
    "2026-12-08", "2026-11-25", "2026-11-11", "2026-11-18",
    "2026-11-26", "2026-09-18", "2025-04-11", "2024-09-26",
]


def _pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


def _safe_mask(df: pd.DataFrame) -> np.ndarray:
    return (
        (df["tox_90d_t1_0925"].to_numpy() == 0)
        & (df["reg_risk_10d"].to_numpy() == 0)
        & (df["is_yizi"].to_numpy() == 0)
    )

def build_m2_seesaw_pit(px: dict[str, Any], cutoff: str) -> dict[str, np.ndarray]:
    """Compute strictly PIT (<= cutoff) midboard wipeout seesaw daily flags (`le1_ro_5d`)."""
    dates = px["dates"]
    T = int(np.searchsorted(dates, cutoff, side="right"))
    cal = dates[:T]
    d2i = {str(d): i for i, d in enumerate(cal)}

    # 1. Exact 10cm 3->4 board promo ratio from stock_flow_chip_pit (<= cutoff, 100% PIT)
    sf = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "is_st", "board_type", "is_zt", "streak"],
        filters=[("date", "<=", cutoff)],
    )
    sf = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g = sf.groupby("code6", sort=False)
    prev_ti = g["date"].shift(1).map(d2i).fillna(-999).to_numpy(np.int32)
    cur_ti = sf["date"].map(d2i).fillna(-999).to_numpy(np.int32)
    prev_st = g["streak"].shift(1).astype(float).fillna(0).to_numpy(np.int16)
    prev_is_st = g["is_st"].shift(1).astype("boolean").fillna(False).to_numpy(bool)
    ok_prev = (cur_ti - prev_ti == 1) & (cur_ti >= 0)
    is10 = sf["board_type"].isin(["SH10", "SZ10"]).to_numpy(bool)
    is_st = sf["is_st"].astype("boolean").fillna(False).to_numpy(bool)
    m_c34 = ok_prev & (~is_st) & (~prev_is_st) & is10 & ((prev_st == 3) | (prev_st == 4))

    cand34 = np.bincount(cur_ti[m_c34], minlength=T)
    promo34 = np.bincount(cur_ti[m_c34 & sf["is_zt"].astype("boolean").fillna(False).to_numpy(bool)], minlength=T)
    del sf, g

    # Also open zt_micro_tape_5y_pit.db strictly mode=ro to verify tape freshness up to cutoff
    con_zt = sqlite3.connect(f"file:{DATA_DIR / 'zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    zt_max = con_zt.execute("SELECT MAX(trade_date) FROM zt_micro_tape WHERE trade_date <= ?", (cutoff,)).fetchone()[0]
    con_zt.close()

    c300 = px["c300_c"][:T].astype(np.float64)
    c3_ret = np.zeros(T, dtype=np.float64)
    c3_ret[1:] = c300[1:] / np.maximum(c300[:-1], 1e-6) - 1.0
    le1_ro_1d = ((cand34 >= 3) & (promo34 <= 1) & (c3_ret > 0.0)).astype(np.int8)
    le1_ro_5d = pd.Series(le1_ro_1d).rolling(5, min_periods=1).max().fillna(0).to_numpy(np.int8)
    return {"le1_ro_1d": le1_ro_1d, "le1_ro_5d": le1_ro_5d, "zt_max": np.array([str(zt_max)], dtype=object)}


def build_m3_resid_pit(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Compute strictly PIT (<= cutoff) LOO-PCA concept residual Sharpe (`resid_sh60`) and SW2/SUB maps."""
    dates = px["dates"]
    T = int(np.searchsorted(dates, cutoff, side="right"))
    cal = dates[:T]

    ce = pd.read_parquet(CORR_DIR / "concept_daily_excess_ew.parquet")
    ce = ce[ce["trade_date"].astype(str) <= cutoff].sort_values("trade_date").reset_index(drop=True)
    ce_dates = ce["trade_date"].astype(str).tolist()
    sub_ids = list(ce.columns[1:])
    KS = len(sub_ids)
    E = np.zeros((T, KS), dtype=np.float64)
    n_ce = len(ce_dates)
    assert list(cal[:n_ce]) == ce_dates, "Date mismatch vs concept_daily_excess_ew.parquet"
    E[:n_ce] = ce.iloc[:, 1:].to_numpy(np.float64)

    npz_t = np.load(RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)
    T0, N0 = len(npz_t["cal"]), len(npz_t["codes"])
    N = int(px["N"])
    sw2_list = np.array([str(x) for x in npz_t["sw2_list"]], dtype=object)
    K2 = len(sw2_list)
    sub_mask = np.zeros((T, N), dtype=np.uint64)
    stock_sw2 = np.full((T, N), -1, dtype=np.int16)
    tc = min(T, T0)
    sub_mask[:tc, :N0] = npz_t["sub_mask"][:tc]
    stock_sw2[:tc, :N0] = npz_t["stock_sw2"][:tc]
    if T > T0:
        sub_mask[T0:, :N0] = npz_t["sub_mask"][T0 - 1 : T0]
        stock_sw2[T0:, :N0] = npz_t["stock_sw2"][T0 - 1 : T0]
    npz_t.close()

    # Causally extend trailing days > ce_max (e.g. 2026-12-07..12-08) from px if needed
    if n_ce < T:
        ht, is_st, ac, pac = px["ht"], px["is_st"], px["ac_ff"], px["pac"]
        for t in range(n_ce, T):
            ok = ht[t] & (~is_st[t]) & np.isfinite(ac[t]) & (ac[t] > 0) & np.isfinite(pac[t]) & (pac[t] > 0)
            r1 = np.where(ok, ac[t] / np.maximum(pac[t], 1e-6) - 1.0, 0.0)
            ew = float(r1[ok].mean()) if ok.any() else 0.0
            for s in range(KS):
                m = ok & ((sub_mask[t] & (np.uint64(1) << np.uint64(s))) != 0)
                cnt = int(m.sum())
                E[t, s] = (float(r1[m].mean()) - ew) if cnt >= 3 else np.nan

    resid_feats = ral.compute_causal_loo_pca_residuals(E, window=120, refit_step=20, n_pcs=6)

    # Strictly PIT SW2 & SUB_THEME Track4 matrices (<= cutoff)
    d2i = {str(d): i for i, d in enumerate(cal)}
    sub_to_k = {str(s): i for i, s in enumerate(sub_ids)}
    sw2_to_k = {str(s): i for i, s in enumerate(sw2_list)}
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "theme_layer", "theme_id", "theme_name", "n_const", "score_track4_reflex", "score_track2_money"],
        filters=[("trade_date", "<=", cutoff)],
    )
    sw2_t4 = np.full((T, K2), 50.0, dtype=np.float32)
    mr_w = mr[mr["theme_layer"] == "SW2"]
    ti_w = mr_w["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_w = mr_w["theme_name"].astype(str).map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_w = (ti_w >= 0) & (ki_w >= 0)
    sw2_t4[ti_w[ok_w], ki_w[ok_w]] = np.nan_to_num(mr_w["score_track4_reflex"].to_numpy(np.float32), nan=50.0)[ok_w]

    sub_t4 = np.full((T, KS), 50.0, dtype=np.float32)
    sub_t2 = np.full((T, KS), 50.0, dtype=np.float32)
    sub_nc = np.zeros((T, KS), dtype=np.float32)
    mr_s = mr[mr["theme_layer"] == "SUB_THEME"]
    ti_s = mr_s["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_s = mr_s["theme_id"].astype(str).map(sub_to_k).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (ki_s >= 0)
    sub_t4[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["score_track4_reflex"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_t2[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["score_track2_money"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_nc[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["n_const"].to_numpy(np.float32), nan=0.0)[ok_s]
    del mr, mr_w, mr_s
    return {
        "resid_sh60": resid_feats["resid_sh60"], "sub_mask": sub_mask, "stock_sw2": stock_sw2,
        "sw2_t4": sw2_t4, "sub_t4": sub_t4, "sub_t2": sub_t2, "sub_nc": sub_nc, "KS": KS, "K2": K2,
    }


def compute_l48_exact_and_wide_pol(
    df: pd.DataFrame, m3: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute exact L4.8 branch scores (strict POL/US/SG/PB + ROT) and M1c widened sweet-zone POL."""
    n = len(df)
    dates = df["date"].to_numpy(object)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    m_safe = _safe_mask(df)

    ret = df["ret1"].to_numpy(np.float64)
    r20 = df["ret20"].to_numpy(np.float64)
    r60 = df["ret60"].to_numpy(np.float64)
    dma20 = df["dist_ma20"].to_numpy(np.float64)
    dma60 = df["dist_ma60"].to_numpy(np.float64)
    pos60 = df["pos60"].to_numpy(np.float64)
    dd20 = df["dd20"].to_numpy(np.float64)
    hr30 = df["hr30"].to_numpy(np.float64)
    b180 = df["brk_180d"].to_numpy(np.float64)
    is_zt = df["is_zt"].to_numpy(np.float64)
    is20 = df["is_20cm"].to_numpy(np.float64)
    amt_yi = df["amt_yi"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].to_numpy(np.float64)
    rturn = df["real_turn"].to_numpy(np.float64)
    rt20 = df["real_turn_20d"].to_numpy(np.float64)
    ma_bull = df["ma_bull"].to_numpy(np.float64)
    ma20_60 = df["ma20_gt_ma60"].to_numpy(np.float64)
    sw2_r20 = df["sw2_r20"].to_numpy(np.float64)
    sw2_dd120 = df["sw2_dd120"].to_numpy(np.float64)
    sw_r20 = df["sw2_pct_r20"].to_numpy(np.float64)
    rk1 = df["intra_sw2_rk_r1"].to_numpy(np.float64)
    rk20 = df["intra_sw2_rk_r20"].to_numpy(np.float64)
    mkt_rk1 = df["mkt_rk_r1"].to_numpy(np.float64)
    inst1 = df["lhb_inst_1d"].to_numpy(np.float64)
    inst10 = df["lhb_inst_10d"].to_numpy(np.float64)
    fc = df["fund_cnt"].to_numpy(np.float64)
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    fyl = df["fund_yoy_log"].to_numpy(np.float64)
    ew_r5 = df["ew_r5"].to_numpy(np.float64)
    ew_dd20 = df["ew_dd20"].to_numpy(np.float64)
    c3_dd120 = df["c3_dd120"].to_numpy(np.float64)
    mkt_dd = np.minimum(ew_dd20, c3_dd120 * 0.6)
    mkt_zt20 = df["mkt_zt20_cnt"].to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].to_numpy(np.float64)
    lasa5 = df["lhb_lasa_5d"].to_numpy(np.float64)
    climax = df["climax_mine"].to_numpy(np.float64)
    pol_dom = df["pol_dom_5d"].to_numpy(np.float64)
    mshk = df["pol_macro_shock"].to_numpy(np.float64)
    pol_crk = df["pol_crack_5d"].to_numpy(np.float64)
    pol_res10 = df["pol_rescue_10d"].to_numpy(np.float64)
    pol_liq5 = df["pol_liq_5d"].to_numpy(np.float64)
    ucid = df["us_cid"].to_numpy(np.float64)
    usc20 = df["us_scissor_20d"].to_numpy(np.float64)
    usc60 = df["us_scissor_60d"].to_numpy(np.float64)
    uex20 = df["us_chain_ex20"].to_numpy(np.float64)
    ur1 = df["us_r1"].to_numpy(np.float64)
    t4 = df["t2_dual_t4"].to_numpy(np.float64)
    sp2 = df["t2_bsub_sp2"].to_numpy(np.float64)
    ext_zt = df["t2_bsub_ext_zt_sh"].to_numpy(np.float64)
    brk = df["t2_any_brk"].to_numpy(np.float64)
    fine_sub = df["fine_sub_buw"].to_numpy(np.float64)
    b2_bad = df["b2_bad"].to_numpy(np.float64)
    pm_nh = df["pm_nh"].to_numpy(np.float64)
    pm1_cnt = df["pm1_cnt"].to_numpy(np.float64)
    hn_v = df["hn_clean"].to_numpy(np.float64)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    b_orgs = df["brok_orgs_90d"].to_numpy(np.float64)
    b_gap = df["brok_gap"].to_numpy(np.float64)
    lhb_cnt60 = df["lhb_inst_cnt60"].to_numpy(np.float64)
    zsxq_win = dates >= "2025-05-15"
    z_gap = df["zsxq_gap"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)

    safe_l48 = m_safe & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        _pwl(lasa, [0, 7, 14, 24, 40], [0, 0, -5, -15, -26])
        + _pwl(lasa5, [0, 12, 22, 35], [0, 0, -3, -8])
        + climax * -9.0 + brk * -3.5 + _pwl(pol_crk, [0, 1, 3], [0, -3, -7])
    )
    inst_bonus = (
        _pwl(inst1, [0, 0.02, 0.06, 0.12], [0, 4, 9, 14])
        + _pwl(inst10, [0, 0.05, 0.15, 0.30], [0, 3, 6, 9])
    )

    pol_core = (
        safe_l48 & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0))
        & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (ret >= 0.035) & (is_zt == 0) & (fc >= 8.0) & (rturn <= 18.0)
    )
    pol_strict_elig = pol_core & (rk1 >= 0.88 - 1e-6)
    pol_wide_sweet_elig = pol_core & (
        (rk1 >= 0.88 - 1e-6)
        | ((mkt_rk1 >= 0.80) & (amt_yi >= 10.0) & (amt_yi <= 85.0) & (ret >= 0.04) & (rturn <= 16.0))
    )
    pol_formula = (
        _pwl(mshk, [0.2, 0.5, 1.0, 1.8], [10, 22, 34, 42])
        + _pwl(pol_liq5, [0, 1, 2], [0, 10, 16])
        + _pwl(pol_res10, [0, 1, 3], [0, 8, 15])
        + _pwl(pol_dom, [0, 1, 3], [0, 3, 6])
        + _pwl(-c3_dd120, [0.03, 0.08, 0.16], [5, 16, 24])
        + _pwl(-sw2_dd120, [0.04, 0.12, 0.25], [2, 8, 14])
        + _pwl(pos60, [0.05, 0.30, 0.58], [16, 9, 0])
        + _pwl(fc, [8, 30, 90], [5, 11, 17])
        + is20 * 10.0 + _pwl(rturn, [3, 10, 18], [4, 0, -6]) + inst_bonus * 0.5 + demine - 22.0
    )
    sc_pol_strict = np.where(pol_strict_elig, pol_formula, -1e9)
    sc_pol_wide = np.where(pol_wide_sweet_elig, pol_formula, -1e9)

    us_elig = safe_l48 & (abps >= 4.5) & (ucid >= 0) & ((usc20 >= 0.06) | (usc60 >= 0.12)) & (uex20 >= 0.05) & (r20 <= 0.10) & (ret >= 0.03) & (is_zt == 0) & (rk1 >= 0.85) & (avm20 >= 1.15) & (rturn <= 22.0) & ((ew_r5 >= -0.002) | (ur1 >= 0.04))
    sc_us = np.where(us_elig, _pwl(usc60, [0.05, 0.18, 0.35], [4, 18, 30]) + _pwl(usc20, [0.05, 0.14, 0.25], [4, 14, 22]) + _pwl(uex20, [0.05, 0.11, 0.20], [6, 15, 22]) + _pwl(sp2, [0.05, 0.25, 0.50], [0, 8, 14]) + _pwl(-c3_dd120, [0, 0.08, 0.16], [0, 10, 18]) + _pwl(pos60, [0.10, 0.40, 0.70], [14, 7, 0]) + _pwl(rturn, [3, 10, 22], [6, 0, -8]) + is20 * 10 + inst_bonus * 0.5 + demine - 10.0, -1e9)
    sg_elig = safe_l48 & (abps >= 4.5) & (ma_bull == 1) & (rk20 >= 0.90) & (rk1 >= 0.84) & (b180 >= 0.88) & (r20 >= 0.18) & (r20 <= 0.85) & (r60 >= 0.25) & (sw2_r20 >= 0.02) & (ret >= 0.04) & (ret <= 0.165) & (is_zt == 0) & (avm20 >= 1.10) & (avm20 <= 2.80) & (rturn <= 25.0) & (dma60 <= 0.65) & (fc >= 4.0)
    sc_sg = np.where(sg_elig, _pwl(b180, [0.88, 0.95, 1.0], [4, 14, 22]) + _pwl(sw2_r20, [0.02, 0.08, 0.18], [6, 15, 22]) + _pwl(r20, [0.18, 0.35, 0.60, 0.85], [10, 16, 12, 2]) + _pwl(dma60, [0.10, 0.28, 0.45, 0.65], [12, 12, 4, -8]) + _pwl(rturn, [4, 10, 17, 25], [10, 10, 0, -10]) + _pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 15]) + _pwl(t4, [20, 40, 60, 80], [-8, 2, 10, 16]) + _pwl(mkt_zt20, [4, 12, 24], [0, 4, 8]) + is20 * 15 + inst_bonus * 0.6 + demine, -1e9)
    pb_elig = safe_l48 & (abps >= 4.2) & (ma20_60 == 1) & (rk20 >= 0.88) & (hr30 >= 1.50) & (r60 >= 0.45) & (r20 >= 0.08) & (sw2_r20 >= 0.025) & (ret <= 0.045) & (ret >= -0.05) & (is_zt == 0) & (dma20 >= -0.015) & (dma20 <= 0.20) & (avm20 >= 0.45) & (avm20 <= 1.15) & (rturn <= 24.0) & (fc >= 5.0)
    sc_pb = np.where(pb_elig, _pwl(abps, [4.2, 9, 18, 30], [8, 16, 14, 6]) + _pwl(avm20, [0.45, 0.72, 1.0, 1.15], [18, 14, 6, 0]) + _pwl(sw2_r20, [0.025, 0.10, 0.22], [6, 15, 20]) + _pwl(rturn, [3, 10, 18, 24], [8, 4, -4, -10]) + _pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14, 16, 8, 0]) + _pwl(-dd20, [0.05, 0.14, 0.24], [8, 15, 18]) + _pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 14]) + _pwl(t4, [15, 40, 60, 80], [-10, 2, 10, 16]) + is20 * 16 + inst_bonus * 0.5 + demine - 12.0, -1e9)

    # SW2 Track4 for M1 gate (exact L4.8)
    s2_idx = m3["stock_sw2"][sig_ti, jj]
    has_s2 = (s2_idx >= 0) & (s2_idx < m3["K2"])
    sw2_t4_row = np.where(has_s2, m3["sw2_t4"][sig_ti, np.maximum(s2_idx, 0)], 50.0)
    sw2_t4_max_d = (m3["sw2_t4"].max(axis=1) >= 60.0)[sig_ti]

    # Resonance bonus (4 orthogonal dims)
    stk_w = np.vstack([sc_pol_wide, sc_us, sc_sg, sc_pb])
    dim1_w = ((stk_w >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = ((t4 >= 58.0) | (sw_r20 >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (fyl >= 0.30))).astype(np.int16)
    rcnt_w = dim1_w + dim2 + dim3 + dim4
    bon_w = np.where((sc_pol_wide >= 92.0) & (rcnt_w >= 3), 6.0, np.where((sc_pol_wide >= 92.0) & (rcnt_w == 2), 3.0, 0.0))
    sc_pol_wide_r = np.where(sc_pol_wide > -1e8, sc_pol_wide + bon_w, -1e9)

    # M1 gate + PF7b + L4.8 attention (unclamped) on wide POL
    m1_blk = (sc_pol_wide_r >= 95.0) & sw2_t4_max_d & (sw2_t4_row < 35.0) & (sw_r20 < 0.50) & (rcnt_w < 2)
    pf_ok = (ew_dd20 <= -0.12) | (df["mkt_up_ratio"].to_numpy(np.float64) >= 0.75) | (pol_liq5 >= 2.0) | (pol_res10 >= 4.0)
    pf7b_blk = (sc_pol_wide_r >= 95.0) & (pm1_cnt == 0.0) & (~pf_ok)
    sc_pol_wide_g = np.where(m1_blk | pf7b_blk, -1e9, sc_pol_wide_r)

    sil = zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))
    b0 = b_cnt == 0.0
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (pm_nh == 0.0)
    sc_pol_wide_unclamped = np.where(
        sc_pol_wide_g >= 95.0,
        sc_pol_wide_g - np.where(sil, 5.0, 0.0) - np.where(b0, 3.0, 0.0) - 3.5 * cr_pen,
        sc_pol_wide_g,
    )

    # Full 4-branch L4.8 reconstruction (for df_san where sc_l48 == -1e9)
    stk_s = np.vstack([sc_pol_strict, sc_us, sc_sg, sc_pb])
    bi = np.argmax(stk_s, axis=0)
    sc_b = stk_s[bi, np.arange(n)]
    br_s = np.array(["POL", "US", "SG", "PB"], dtype=object)[bi]
    hd_s = np.array([15, 20, 10, 10], dtype=np.int16)[bi]
    dim1_s = ((stk_s >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    rcnt_s = dim1_s + dim2 + dim3 + dim4
    bon_s = np.where((sc_b >= 92.0) & (rcnt_s >= 3), 6.0, np.where((sc_b >= 92.0) & (rcnt_s == 2), 3.0, 0.0))
    sc_n = np.where(sc_b > -1e8, sc_b + bon_s, -1e9)
    t4_pwl = _pwl(t4, [20, 40, 60, 80], [-8, 2, 10, 16])
    m_t4 = (br_s == "SG") & (sc_n >= 88) & (sc_n < 95) & (rcnt_s >= 3) & (sw2_r20 >= 0.12) & (t4 < 40)
    sc_n = np.where(sc_n > -1e8, sc_n + np.where(m_t4, np.maximum(0.0, 2.0 - t4_pwl), 0.0), -1e9)
    sc_n = np.where((br_s == "POL") & (sc_n >= 95.0) & sw2_t4_max_d & (sw2_t4_row < 35.0) & (sw_r20 < 0.50) & (rcnt_s < 2), -1e9, sc_n)
    sc_n = np.where((br_s == "POL") & (sc_n >= 95.0) & (pm1_cnt == 0.0) & (~pf_ok), -1e9, sc_n)
    adj_f = np.where(b2_bad == 1, np.minimum(np.where(br_s != "POL", 10 * (fine_sub - 0.5) * 2, 0.0), 0.0), np.where(br_s != "POL", 10 * (fine_sub - 0.5) * 2, 0.0))
    sc_n = np.where(sc_n >= 95.0, sc_n + adj_f, sc_n)

    b30_o2 = (b_gap <= 30.0) | (b_orgs >= 2.0)
    pm_bon = np.where(pm_nh >= 2.0, 4.0, np.where(pm_nh >= 1.0, 2.5, 0.0))
    cr_pen_all = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (br_s != "PB") * (pm_nh == 0.0)
    l48_delta = (
        np.where(sil, -5.0, 0.0)
        + np.where(br_s == "POL", np.where(b0, -3.0, 0.0), 0.0)
        + np.where(br_s == "SG", np.where(b30_o2, 3.0, 0.0), 0.0)
        + np.where(br_s == "PB", np.where(lhb_cnt60 >= 1, 3.0, 0.0) + np.where(b30_o2, 3.0, 0.0) + np.where(b0, -3.0, 0.0), 0.0)
        + np.where(br_s == "US", np.where(b30_o2, 3.0, 0.0) + np.where(b0, -3.0, 0.0), 0.0)
        - 3.5 * cr_pen_all + np.where(br_s != "POL", pm_bon, 0.0)
    )
    sc_l48_clamped = np.where(sc_n >= 95.0, np.maximum(sc_n + l48_delta, 95.01), sc_n)
    sc_l48_clamped = np.where((br_s == "PB") & np.isfinite(hn_v) & (hn_v >= 10.0), -1e9, sc_l48_clamped)
    sc_l48_unclamped = np.where(sc_n >= 95.0, sc_n + l48_delta, sc_n)
    sc_l48_unclamped = np.where((br_s == "PB") & np.isfinite(hn_v) & (hn_v >= 10.0), -1e9, sc_l48_unclamped)

    return {
        "sc_pol_wide_unclamped": sc_pol_wide_unclamped,
        "pol_wide_sweet_elig": pol_wide_sweet_elig,
        "sc_l48_recon_clamped": sc_l48_clamped,
        "sc_l48_recon_unclamped": sc_l48_unclamped,
        "br_recon": br_s,
        "hd_recon": hd_s,
        "tr_recon": np.where(br_s == "POL", 3, 1).astype(np.int32),
        "tie_recon": (b180 - 0.05 * rt20).astype(np.float64),
    }


def build_pit_bundle(
    df: pd.DataFrame, px: dict[str, Any], cutoff: str,
    m2_daily: dict[str, np.ndarray] | None = None,
    m3_mat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach strictly PIT (<= cutoff) features for M1..M5 on df."""
    n = len(df)
    dates = df["date"].astype(str).to_numpy()
    c6 = df["code6"].astype(str).str.zfill(6).to_numpy()
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)

    if m2_daily is None:
        m2_daily = build_m2_seesaw_pit(px, cutoff)
    if m3_mat is None:
        m3_mat = build_m3_resid_pit(px, cutoff)

    l48_rec = compute_l48_exact_and_wide_pol(df, m3_mat)

    # Candidate index mask for heavy lookups (attention tables + row_sub)
    sc48 = df["sc_l48"].to_numpy(np.float64)
    has_sc48 = (sc48 > -1e8).any()
    if has_sc48:
        m_work = (sc48 >= 80.0) | l48_rec["pol_wide_sweet_elig"] | (dates > "2026-12-02")
    else:
        m_work = (l48_rec["sc_l48_recon_clamped"] >= 80.0) | l48_rec["pol_wide_sweet_elig"] | (l48_rec["sc_pol_wide_unclamped"] >= 80.0)
    idx_w = np.flatnonzero(m_work).astype(np.int32)

    # M2 seesaw row flag
    T_m2 = len(m2_daily["le1_ro_5d"])
    ti_c = np.clip(sig_ti, 0, T_m2 - 1)
    le1_ro_5d = np.where((sig_ti >= 0) & (sig_ti < T_m2), m2_daily["le1_ro_5d"][ti_c], 0).astype(np.int8)

    # M3 primary SUB_THEME & resid_sh60 strictly PIT
    KS = int(m3_mat["KS"])
    bits = np.uint64(1) << np.arange(KS, dtype=np.uint64)
    row_sub = np.full(n, -1, dtype=np.int16)
    sh60_row = np.full(n, np.nan, dtype=np.float32)
    if len(idx_w):
        tc = sig_ti[idx_w]
        jc = jj[idx_w]
        mem = (m3_mat["sub_mask"][tc, jc, None] & bits[None, :]) != 0
        m_big = mem & (m3_mat["sub_nc"][tc] >= 5.0)
        mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
        hs = mem_eff.any(axis=1)
        bi = np.argmax(np.where(mem_eff, m3_mat["sub_t4"][tc] + 1e-4 * m3_mat["sub_t2"][tc], -1e9), axis=1).astype(np.int16)
        rsub_w = np.where(hs, bi, -1).astype(np.int16)
        row_sub[idx_w] = rsub_w
        ok_s = rsub_w >= 0
        sh60_mat = m3_mat["resid_sh60"]
        sh60_w = np.full(len(idx_w), np.nan, dtype=np.float32)
        sh60_w[ok_s] = sh60_mat[tc[ok_s], rsub_w[ok_s]]
        sh60_row[idx_w] = sh60_w

    # M4: Inst Survey (30d/60d) & Block Trade 60d/RFM strictly PIT
    rfm_raw = pd.to_numeric(df["float_mv_yi"], errors="coerce").to_numpy(np.float32)
    rfm = np.where(np.isfinite(rfm_raw) & (rfm_raw >= 1.0), rfm_raw, 50.0).astype(np.float32)
    sv_d, _ = apl.attach_inst_survey_pit(dates, c6, idx_w, cutoff)
    bt_d = apl.attach_block_trade_pit(dates, c6, idx_w, rfm, cutoff)

    return {
        "le1_ro_5d": le1_ro_5d,
        "resid_sh60": sh60_row,
        "sv_cnt_30d": sv_d["sv_cnt_30d"],
        "sv_org_30d": sv_d["sv_org_30d"],
        "bt_inst_rfm_pct_60d": bt_d["bt_inst_rfm_pct_60d"],
        **l48_rec,
    }


def _apply_npol_ge2(df: pd.DataFrame, sc: np.ndarray, br: np.ndarray) -> np.ndarray:
    m_p = (br == "POL") & (sc >= 95.0)
    if not m_p.any():
        return sc
    dc = df.loc[m_p, "date"].value_counts()
    keep_d = df["date"].isin(dc[dc >= 2].index).to_numpy()
    return np.where(m_p & (~keep_d), -1e9, sc)


def _compute_base_l5_c0(df: pd.DataFrame, bun: dict[str, Any], keep_rot: bool = False) -> dict[str, Any]:
    """Compute exact L5_C0_BASE (NO ROT, n_pol>=2, unclamped 95.01, A1c tr_l48 preserved)."""
    dates = df["date"].astype(str).to_numpy()
    sc48 = df["sc_l48"].to_numpy(np.float64).copy()
    br48 = df["br_l48"].to_numpy().copy()
    tr48 = df["tr_l48"].to_numpy(np.int32).copy()
    hd48 = df["hd_l48"].to_numpy(np.int16).copy()
    tie48 = df["tie_l48"].to_numpy(np.float64).copy()

    if (sc48 > -1e8).sum() == 0:
        # Sanity panel (2026-12-03..2026-12-08) exact L4.8 reconstruction
        sc = bun["sc_l48_recon_unclamped"].copy()
        br = bun["br_recon"].copy()
        tr = bun["tr_recon"].copy()
        hd = bun["hd_recon"].copy()
        tie = bun["tie_recon"].copy()
        if not keep_rot:
            sc = np.where(br == "ROT", -1e9, sc)
        sc = _apply_npol_ge2(df, sc, br)
        return {"sc": sc, "br": br, "tr": tr, "hd": hd, "tie": tie, "veto": None}

    zsxq_win = dates >= "2025-05-15"
    sil = zsxq_win & ((df["zsxq_gap"].to_numpy(np.float64) > 14) | (df["zsxq_cnt30"].to_numpy(np.float64) < 3))
    b0 = df["brok_cnt_90d"].to_numpy(np.float64) == 0
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    pm_nh = df["pm_nh"].to_numpy(np.float64)
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (br48 != "PB") * (pm_nh == 0)

    sc_in = sc48 if keep_rot else np.where(br48 == "ROT", -1e9, sc48)
    m_p = (br48 == "POL") & (sc_in >= 95.0)
    dc = df.loc[m_p, "date"].value_counts()
    sc_o = np.where(m_p & (~df["date"].isin(dc[dc >= 2].index).to_numpy()), -1e9, sc_in).copy()
    wc = np.abs(sc_o - 95.01) < 1e-3
    sc_o[wc & sil] -= 3.0
    sc_o[wc & np.isin(br48, ["US", "PB", "POL"]) & b0] -= 3.0
    sc_o[wc & (cr_pen > 0.3)] -= 3.5 * cr_pen[wc & (cr_pen > 0.3)]
    veto = (br48 == "ROT") & (df["rot_cons_veto_l48"].to_numpy(np.int8) == 1) if keep_rot else None
    return {"sc": sc_o, "br": br48, "tr": tr48, "hd": hd48, "tie": tie48, "veto": veto}


def apply_spec(df: pd.DataFrame, bun: dict[str, Any], spec_id: str) -> dict[str, Any]:
    """Apply L4.8_BASE, L5_C0_BASE, individual modules (M1..M5), or combined L5_CORE specs."""
    dates = df["date"].astype(str).to_numpy()
    if spec_id == "L4.8_BASE":
        sc48 = df["sc_l48"].to_numpy(np.float64)
        if (sc48 > -1e8).sum() == 0:
            return {
                "sc": bun["sc_l48_recon_clamped"].copy(), "br": bun["br_recon"].copy(),
                "tr": bun["tr_recon"].copy(), "hd": bun["hd_recon"].copy(),
                "tie": bun["tie_recon"].copy(), "veto": None,
            }
        br48 = df["br_l48"].to_numpy()
        veto = (br48 == "ROT") & (df["rot_cons_veto_l48"].to_numpy(np.int8) == 1)
        return {
            "sc": sc48.copy(), "br": br48.copy(), "tr": df["tr_l48"].to_numpy(np.int32).copy(),
            "hd": df["hd_l48"].to_numpy(np.int16).copy(), "tie": df["tie_l48"].to_numpy(np.float64).copy(),
            "veto": veto,
        }

    keep_rot = spec_id in ("L5_CORE_WITH_ROT", "L5_CORE_WITH_ROT_SWAP")
    base = _compute_base_l5_c0(df, bun, keep_rot=keep_rot)
    sc, br, tr, hd, tie, veto = base["sc"], base["br"], base["tr"], base["hd"], base["tie"], base["veto"]
    if spec_id == "L5_C0_BASE":
        return base

    amt_yi = df["amt_yi"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    zsxq_win = dates >= "2025-05-15"
    z_gap = df["zsxq_gap"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)
    z_90 = df["zsxq_90"].to_numpy(np.float64)

    small_liq = (amt_yi < 6.0) | (abps < 3.5)
    low_inst = (b_cnt == 0.0) | (zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))) | (fc_full < 30.0)
    floor_kick = small_liq & low_inst
    strict_kick = (abps < 3.5) & (((b_cnt == 0.0) & (fc_full < 30.0)) | (zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))))

    def _sweet_delta(a: np.ndarray) -> np.ndarray:
        return np.where(a < 6.0, -4.0, np.where((a >= 10.0) & (a <= 80.0), 3.0, np.where(a > 180.0, -3.0, 0.0)))

    # Map composite names to active module flags
    mods: set[str] = set()
    if spec_id == "L5_C0_NPOL2":
        pass
    elif spec_id in ("M1a_FLOOR_KICK", "M1a_ALL_FLOOR_KICK"):
        mods.add("M1a_ALL")
    elif spec_id == "M1a_POL_FLOOR_KICK":
        mods.add("M1a_POL")
    elif spec_id == "M1a_POL_STRICT_KICK":
        mods.add("M1a_STRICT_KICK")
    elif spec_id == "M1_GT180_PEN3":
        mods.add("M1_GT180_PEN3")
    elif spec_id == "M1b_FLOOR_SWEET_BELL":
        mods.update({"M1a_ALL", "M1b_RERANK"})
    elif spec_id == "M1b_FLOOR_SWEET_RESCUE":
        mods.update({"M1a_ALL", "M1b_RESCUE"})
    elif spec_id == "M1c_M1B_WIDE_POL":
        mods.update({"M1a_ALL", "M1b_RERANK", "M1c_WIDE"})
    elif spec_id == "M2a_SEESAW_RERANK":
        mods.add("M2_RERANK")
    elif spec_id == "M2b_SEESAW_RESCUE92":
        mods.add("M2_RESCUE92")
    elif spec_id == "M3a_RESID_ZCS_RERANK":
        mods.add("M3_ZCS_RERANK")
    elif spec_id == "M3b_RESID_ZCS_UNCLAMP":
        mods.add("M3_ZCS_UNCLAMP")
    elif spec_id == "M3c_RESID_SH60_CLIP":
        mods.add("M3_SH60_CLIP")
    elif spec_id == "M4a_US_SV30_RERANK":
        mods.add("M4a_SV30_RERANK")
    elif spec_id == "M4a_US_SV30_PLUS4":
        mods.add("M4a_US_SV30_P4")
    elif spec_id == "M4a_US_SV30_RESCUE88":
        mods.add("M4a_SV30_RESCUE88")
    elif spec_id == "M4a_US_SV60_RESCUE88":
        mods.add("M4a_SV60_RESCUE88")
    elif spec_id == "M4b_POL_BT3_RFM60":
        mods.add("M4b_BT3")
    elif spec_id == "M4b_POL_BT3_RESCUE92":
        mods.add("M4b_BT3_RESCUE92")
    elif spec_id == "M5a_ZSXQ_C25":
        mods.add("M5_C25")
    elif spec_id == "M5b_ZSXQ_C25_Z60":
        mods.add("M5_C25_Z60")
    elif spec_id in ("L5_CORE_CLEAN", "L5_CORE_WITH_ROT", "L5_CORE_WITH_ROT_SWAP"):
        mods.update(ACTIVE_CORE_MODS)
    else:
        raise ValueError(f"Unknown spec_id: {spec_id}")

    # Apply M1a floor kick & >180B soft cap
    if "M1a_ALL" in mods:
        sc = np.where((br != "ROT") & floor_kick, -1e9, sc)
    elif "M1a_POL" in mods:
        sc = np.where((br == "POL") & floor_kick, -1e9, sc)
    if "M1a_STRICT_KICK" in mods:
        sc = np.where((br == "POL") & strict_kick, -1e9, sc)
    if "M1_GT180_PEN3" in mods:
        m_180 = (br == "POL") & (sc >= 95.0) & (amt_yi > 180.0)
        sc[m_180] -= 3.0

    # Apply M1b sweet bell on POL
    if "M1b_RERANK" in mods:
        m_p95 = (br == "POL") & (sc >= 95.0)
        sc[m_p95] += _sweet_delta(amt_yi[m_p95])
    elif "M1b_RESCUE" in mods:
        m_p92 = (br == "POL") & (sc >= 92.0)
        sc[m_p92] += _sweet_delta(amt_yi[m_p92])

    # Apply M1c wide sweet-zone POL (only rows not already >=95 and not floor-kicked)
    if "M1c_WIDE" in mods:
        sc_w = bun["sc_pol_wide_unclamped"] + _sweet_delta(amt_yi)
        add_m = (sc < 95.0) & (~floor_kick) & bun["pol_wide_sweet_elig"] & (sc_w >= 95.0)
        if add_m.any():
            sc48_raw = df["sc_l48"].to_numpy(np.float64)
            tr48_raw = df["tr_l48"].to_numpy(np.int32)
            sc = np.where(add_m, sc_w, sc)
            br = np.where(add_m, "POL", br)
            hd = np.where(add_m, 15, hd).astype(np.int16)
            tr = np.where(add_m, np.where(sc48_raw > -1e8, tr48_raw, 3), tr).astype(np.int32)
            tie = np.where(add_m, bun["tie_recon"], tie)

    # Apply M2 seesaw
    le1 = bun["le1_ro_5d"] == 1
    if "M2_RERANK" in mods:
        m2 = le1 & (br != "POL") & (br != "ROT") & (sc >= 95.0)
        sc[m2] += 3.0
    elif "M2_RESCUE92" in mods:
        m2 = le1 & (br != "POL") & (br != "ROT") & (sc >= 92.0)
        sc[m2] += 3.0

    # Apply M4a US survey
    sv30_hit = (bun["sv_org_30d"] >= 20) | (bun["sv_cnt_30d"] >= 2)
    sv60_hit = (df["inst_survey_org_60d"].to_numpy(np.int32) >= 20) | (df["inst_survey_60d"].to_numpy(np.int16) >= 2)
    if "M4a_SV30_RERANK" in mods:
        m4a = (br == "US") & (sc >= 95.0) & sv30_hit
        sc[m4a] += 4.0
    elif "M4a_US_SV30_P4" in mods:
        m4a = (br == "US") & (sc >= 88.0) & sv30_hit
        sc[m4a] += 4.0
    elif "M4a_SV30_RESCUE88" in mods:
        m4a_95 = (br == "US") & (sc >= 95.0) & sv30_hit
        m4a_88 = (br == "US") & (sc >= 88.0) & (sc < 95.0) & sv30_hit
        sc[m4a_95] += 4.0
        sc[m4a_88] += 7.0
    elif "M4a_SV60_RESCUE88" in mods:
        m4a_95 = (br == "US") & (sc >= 95.0) & sv60_hit
        m4a_88 = (br == "US") & (sc >= 88.0) & (sc < 95.0) & sv60_hit
        sc[m4a_95] += 4.0
        sc[m4a_88] += 7.0

    # Apply M4b POL block-trade 60d/RFM
    bt_hit = bun["bt_inst_rfm_pct_60d"] > 0.5
    if "M4b_BT3" in mods:
        sc[(br == "POL") & (sc >= 95.0) & bt_hit] += 3.0
    elif "M4b_BT3_RESCUE92" in mods:
        sc[(br == "POL") & (sc >= 92.0) & bt_hit] += 3.0

    # Apply M5 ZSXQ high-heat & strict unclamped -5.0 silence
    if "M5_C25" in mods or "M5_C25_Z60" in mods:
        sil = zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))
        wc_ori = np.abs(df["sc_l48"].to_numpy(np.float64) - 95.01) < 1e-3
        sc[wc_ori & sil & (sc > -1e8)] -= 2.0  # -3.0 in base + -2.0 = -5.0 total unclamped
        if "M5_C25" in mods:
            sc[zsxq_win & (sc >= 95.0) & (z_c30 > 25.0)] += 2.0
        else:
            sc[zsxq_win & (sc >= 95.0) & ((z_c30 > 25.0) | (z_90 > 60.0))] += 2.0

    # Apply M3 resid_sh60 cross-sectional / clipped rerank inside passed candidates (before final n_pol>=2)
    sh60 = bun["resid_sh60"].astype(np.float64)
    if "M3_ZCS_RERANK" in mods or "M3_ZCS_UNCLAMP" in mods:
        elig = (sc >= 95.0) & (br != "ROT")
        idxs = np.flatnonzero(elig & np.isfinite(sh60))
        if len(idxs):
            d_sub = dates[idxs]
            s_sub = sh60[idxs]
            tmp = pd.DataFrame({"d": d_sub, "v": s_sub})
            grp = tmp.groupby("d")["v"]
            cnt = grp.transform("count").to_numpy(np.int32)
            mu = grp.transform("mean").to_numpy(np.float64)
            sd = np.maximum(grp.transform("std").fillna(0.0).to_numpy(np.float64), 1e-4)
            z = np.where((cnt >= 2) & (sd > 1e-3), np.clip((s_sub - mu) / sd, -1.0, 1.0) * 3.0, 0.0)
            if "M3_ZCS_RERANK" in mods:
                # Preserve >=95.0 membership while reranking passed pool
                sc[idxs] = np.maximum(sc[idxs] + z, 95.001)
            else:
                sc[idxs] = sc[idxs] + z
    elif "M3_SH60_CLIP" in mods:
        elig = (sc >= 95.0) & (br != "ROT") & np.isfinite(sh60)
        sc[elig] += 1.5 * np.clip(sh60[elig], -2.0, 2.0)

    sc = _apply_npol_ge2(df, sc, br)
    return {"sc": sc, "br": br, "tr": tr, "hd": hd, "tie": tie, "veto": veto}


# Strictly calibrated & frozen on 2021-2025 DEV25 validation (ZERO 2026 peeking)
ACTIVE_CORE_MODS: set[str] = {
    "M1a_STRICT_KICK",
    "M1_GT180_PEN3",
    "M4a_US_SV30_P4",
    "M4b_BT3",
    "M5_C25",
}

DEV25_SPECS: list[str] = [
    "L4.8_BASE",
    "L5_C0_BASE",
    "L5_C0_NPOL2",
    "M1a_ALL_FLOOR_KICK",
    "M1a_POL_FLOOR_KICK",
    "M1a_POL_STRICT_KICK",
    "M1_GT180_PEN3",
    "M1b_FLOOR_SWEET_BELL",
    "M1c_M1B_WIDE_POL",
    "M2a_SEESAW_RERANK",
    "M2b_SEESAW_RESCUE92",
    "M3a_RESID_ZCS_RERANK",
    "M3b_RESID_ZCS_UNCLAMP",
    "M3c_RESID_SH60_CLIP",
    "M4a_US_SV30_RERANK",
    "M4a_US_SV30_PLUS4",
    "M4a_US_SV30_RESCUE88",
    "M4a_US_SV60_RESCUE88",
    "M4b_POL_BT3_RFM60",
    "M5a_ZSXQ_C25",
    "M5b_ZSXQ_C25_Z60",
]


def _trace_trade_rot_d4(
    px: dict[str, Any], m: int, ent_t: int, i1: int, hb: int, px_in: float,
    c_buy: float, c_sell: float, non_rot_ev_sets: list[set[int]],
) -> tuple[int, np.ndarray, float]:
    """Trace ROT trade with D4 swap: if age>=4 & cr<0 & not zt & evening non-ROT signal, sell d+1 open."""
    ht, ao, ac_ff, is_zt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["sellable_open"]
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1, px_in
    for d in range(ent_t, i1 + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        if d == i1:
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = i1
            break
        if not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            has_ev = bool(non_rot_ev_sets[d] - {m}) if d < len(non_rot_ev_sets) else False
            if (not zt_d) and (age >= 4) and (cr < 0.0) and has_ev:
                pending = True
            elif not (zt_d and age < hb + 3):
                win = ac_ff[max(0, d - 4) : d + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                if (not zt_d and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and cur_ac < m5 * 0.998) or (age >= hb):
                    pending = True
    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def eval_rot_d4_swap_ext(
    df: pd.DataFrame, sp: dict[str, Any], px: dict[str, Any],
    l48_p5_ref: dict[str, list[float]] | None, end_date: str,
    df_san: pd.DataFrame | None = None, sp_san: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate keeping ROT + D4 swap (cut losing ROT age>=4 when non-ROT signal arrives) on referee."""
    t0 = time.time()
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    sc, hd, br, tr, tie, veto = sp["sc"], sp["hd"], sp["br"], sp["tr"], sp["tie"], sp["veto"]
    top1_by_ent, pool_by_ent, sig_ti, _, sc_v, hd_v, jj = ref._pick_and_sort_pool(
        df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut,
    )
    ds = df["date"].astype(str).to_numpy()
    m_924 = (ds >= ref.CUTOFF_924_LO) & (ds <= ref.CUTOFF_924_HI)
    yizi = df["is_yizi"].to_numpy(np.int8) == 1
    veto_b = np.zeros(len(sc), dtype=bool) if veto is None else np.asarray(veto, dtype=bool)
    non_rot_ev: list[set[int]] = [set() for _ in range(i1_cut + 1)]
    m_nr = np.isfinite(sc) & (sc >= 95.0) & (br != "ROT") & (~veto_b) & (~m_924) & (~yizi) & (sig_ti >= 0) & (sig_ti < i1_cut)
    for r in np.flatnonzero(m_nr):
        non_rot_ev[int(sig_ti[r])].add(int(jj[r]))

    T_w = i1_cut + 1
    c_b30, c_s30 = calc_fee_rates(30.0)
    c_b120, c_s120 = calc_fee_rates(120.0)
    day_r30: list[list[float]] = [[] for _ in range(T_w)]
    day_r120: list[list[float]] = [[] for _ in range(T_w)]
    ew_trades: list[dict[str, Any]] = []
    tr30: dict[int, tuple[int, np.ndarray, float, int]] = {}
    tr120: dict[int, tuple[int, np.ndarray, float, int]] = {}
    for et in sorted(top1_by_ent):
        if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
            continue
        r0 = top1_by_ent[et]
        m = int(jj[r0])
        px_in = float(px["ao"][et, m])
        is_rot = str(br[r0]) == "ROT"
        if is_rot:
            ex_t, dr30, net30 = _trace_trade_rot_d4(px, m, et, i1_cut, int(hd_v[r0]), px_in, c_b30, c_s30, non_rot_ev)
            _, dr120, net120 = _trace_trade_rot_d4(px, m, et, i1_cut, int(hd_v[r0]), px_in, c_b120, c_s120, non_rot_ev)
        else:
            ex_t, dr30, net30 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, c_b30, c_s30, None, None)
            _, dr120, net120 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, c_b120, c_s120, None, None)
        tr30[et] = (ex_t, dr30, net30, int(sig_ti[r0]))
        tr120[et] = (ex_t, dr120, net120, int(sig_ti[r0]))
        for s_i, rv in enumerate(dr30):
            if et + s_i < T_w:
                day_r30[et + s_i].append(float(rv))
                day_r120[et + s_i].append(float(dr120[s_i]))
        ew_trades.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": net30, "ret120": net120})

    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r30], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r120], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r30], dtype=np.float64)
    ew_df = pd.DataFrame(ew_trades)
    ew_df120 = ew_df.assign(ret=ew_df["ret120"]) if not ew_df.empty else ew_df
    ew_m: dict[str, Any] = {"n_signal_days": len(ew_trades)}
    for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                       ("OOS26", "2026-01-01", str(dates[i1_cut])), ("VLT", "2025-05-15", str(dates[i1_cut])),
                       ("VLT_C2", "2025-07-01", str(dates[i1_cut])), ("FULL", "2021-01-04", str(dates[i1_cut]))]:
        ew_m[f"{nm}_30"] = ref._slice_metrics(dates[:T_w], p30, hf, c300[:T_w], ew_df, lo, hi)
        ew_m[f"{nm}_120"] = ref._slice_metrics(dates[:T_w], p120, hf, c300[:T_w], ew_df120, lo, hi)

    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i0_val = int(np.searchsorted(dates, "2024-01-01", side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    p5_full, _ = rext.eval_mc50_perturb5_window(tr30, dates[:T_w], c300[:T_w], i0_full, i1_cut, 0.05, 50, 42, l48_p5_ref.get("FULL") if l48_p5_ref else None)
    p5_val, _ = rext.eval_mc50_perturb5_window(tr30, dates[:T_w], c300[:T_w], i0_val, i1_cut, 0.05, 50, 42, l48_p5_ref.get("VAL_OOS") if l48_p5_ref else None)
    p5_o26, _ = rext.eval_mc50_perturb5_window(tr30, dates[:T_w], c300[:T_w], i0_o26, i1_cut, 0.05, 50, 42, l48_p5_ref.get("OOS26") if l48_p5_ref else None)

    def _kslot(K: int, rt_bps: float) -> dict[str, Any]:
        c_b, c_s = calc_fee_rates(rt_bps)
        cache_k: dict[tuple[int, int, int], tuple[int, np.ndarray, float]] = {}
        Tw = i1_cut - i0_full + 1
        s_dr = np.zeros((K, Tw), dtype=np.float64)
        s_act = np.zeros((K, Tw), dtype=bool)
        busy, held_j = [-1] * K, [-1] * K
        trs: list[dict[str, Any]] = []
        for t in range(i0_full, i1_cut):
            if ref.CUTOFF_924_LO <= str(dates[t]) <= ref.CUTOFF_924_HI:
                continue
            free_s = [k for k in range(K) if t > busy[k]]
            if not free_s or t not in pool_by_ent:
                continue
            hj = {held_j[k] for k in range(K) if busy[k] >= t and held_j[k] >= 0}
            ch = next((int(rid) for rid in pool_by_ent[t] if (not veto_b[rid]) and sig_ti[rid] >= i0_full and int(jj[rid]) not in hj), -1)
            if ch < 0:
                continue
            key = (t, ch, 1 if str(br[ch]) == "ROT" else 0)
            if key not in cache_k:
                m_c = int(jj[ch])
                px_in = float(px["ao"][t, m_c])
                if key[2] == 1:
                    cache_k[key] = _trace_trade_rot_d4(px, m_c, t, i1_cut, int(hd_v[ch]), px_in, c_b, c_s, non_rot_ev)
                else:
                    cache_k[key] = ref._trace_trade_px(px, m_c, t, i1_cut, int(hd_v[ch]), px_in, c_b, c_s, None, None)
            ex_t, d_rets, net_r = cache_k[key]
            k0 = free_s[0]
            dur = min(len(d_rets), i1_cut - t + 1)
            s_dr[k0, t - i0_full : t - i0_full + dur] = d_rets[:dur]
            s_act[k0, t - i0_full : t - i0_full + dur] = True
            busy[k0], held_j[k0] = int(ex_t), int(jj[ch])
            trs.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r)})
        p_dr = np.mean(s_dr, axis=0)
        p_hf = np.any(s_act, axis=0).astype(np.float64)
        t_df = pd.DataFrame(trs)
        d_sub, c_sub = dates[i0_full : i1_cut + 1], c300[i0_full : i1_cut + 1]
        return {nm: ref._slice_metrics(d_sub, p_dr, p_hf, c_sub, t_df, lo, hi)
                for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                                   ("OOS26", "2026-01-01", str(dates[i1_cut])), ("FULL", "2021-01-04", str(dates[i1_cut]))]}

    s2_30, s2_120 = _kslot(2, 30.0), _kslot(2, 120.0)
    s3_30, s3_120 = _kslot(3, 30.0), _kslot(3, 120.0)
    san = rext.sanity_audit_ext(
        df, df_san, sc, sp_san["sc"] if sp_san else None, thr=95.0,
        tier_master=tr, tier_sanity=sp_san["tr"] if sp_san else None,
        tie_master=tie, tie_sanity=sp_san["tie"] if sp_san else None,
        dates_list=SANITY_DATES_8,
    )
    return {
        "eval_sec": round(time.time() - t0, 3),
        "EW_Top1": ew_m,
        "Ranking_Gradient": {"top1_mean_pct": 0.0, "top1_minus_pool_pct": 0.0},
        "MC50_Perturb5": {"FULL": p5_full, "VAL_OOS": p5_val, "OOS26": p5_o26},
        "TwoSlot": {"30bps": s2_30, "120bps": s2_120},
        "ThreeSlot": {"30bps": s3_30, "120bps": s3_120},
        "Sanity_Audit": san,
    }


def _flatten_row(
    spec_id: str, res: dict[str, Any], px: dict[str, Any], end_date: str,
) -> dict[str, Any]:
    ew = res["EW_Top1"]
    p5f = res["MC50_Perturb5"]["FULL"]
    p5v = res["MC50_Perturb5"]["VAL_OOS"]
    p5o = res["MC50_Perturb5"]["OOS26"]
    s2 = res["TwoSlot"]["30bps"]
    s2_120 = res["TwoSlot"]["120bps"]
    s3 = res["ThreeSlot"]["30bps"]
    rg = res.get("Ranking_Gradient", {})
    val_zsxq_mult = 1.0
    if "_ew_p30" in res:
        i1_c = int(np.searchsorted(px["dates"], end_date, side="right")) - 1
        d_sub = px["dates"][: i1_c + 1]
        c_sub = px["c300_c"][: i1_c + 1]
        p30 = res["_ew_p30"]
        hf = (np.abs(p30) > 0).astype(np.float64)
        val_zsxq_mult = ref._slice_metrics(d_sub, p30, hf, c_sub, pd.DataFrame(columns=["entry_date", "exit_date", "ret"]), "2025-05-15", "2025-12-31")["mult"]

    san = res.get("Sanity_Audit", {})
    def _t1(d: str) -> str:
        arr = san.get(d, [])
        if not arr:
            return "Cash"
        p = arr[0]
        return f"{p['name']}({p['amt_yi']:.1f}亿,{p['score']:.1f})"

    return {
        "Spec": spec_id,
        "nDays": int(ew["n_signal_days"]),
        "EW_TR": ew["TRAIN_30"]["mult"],
        "EW_VAL": ew["VAL_30"]["mult"],
        "EW_VAL_ZSXQ": val_zsxq_mult,
        "EW_26": ew["OOS26_30"]["mult"],
        "EW_FU": ew["FULL_30"]["mult"],
        "EW_120": ew["FULL_120"]["mult"],
        "EW_MDD": ew["FULL_30"]["mdd_pct"],
        "2S_TR": s2["TRAIN"]["mult"],
        "2S_VAL": s2["VAL"]["mult"],
        "2S_FU": s2["FULL"]["mult"],
        "2S_26": s2["OOS26"]["mult"],
        "2S_MDD": s2["FULL"]["mdd_pct"],
        "2S_Cal": s2["FULL"]["calmar"],
        "2S_120": s2_120["FULL"]["mult"],
        "3S_FU": s3["FULL"]["mult"],
        "P5_Med": p5f["Perturb5_Med"],
        "P5_P10": p5f["Perturb5_P10"],
        "P5_Ratio": p5f["Perturb5_Ratio"],
        "VAL_P5_Med": p5v["Perturb5_Med"],
        "VAL_P5_P10": p5v["Perturb5_P10"],
        "Act_1S": p5f["Actual_Start0"],
        "Act_1S_MDD": p5f["Actual_Start0_MDD"],
        "Act_1S_26": p5o["Actual_Start0"],
        "Act_1S_26_N": p5o["Actual_Start0_N"],
        "Act_1S_26_WR": p5o["Actual_Start0_WR"],
        "Top1_Pool": rg.get("top1_minus_pool_pct", 0.0),
        "San_1125": _t1("2026-11-25"),
        "San_1208": _t1("2026-12-08"),
    }


def verify_trunc_2024_parity(
    df_full: pd.DataFrame, px_full: dict[str, Any], full_specs: dict[str, dict[str, Any]], spec_ids: list[str],
) -> dict[str, Any]:
    """Verify computing everything strictly on cutoff <= 2024-12-31 gives bit-identical scores & picks."""
    trunc_cut = "2024-12-31"
    df_t = df_full[df_full["date"] <= trunc_cut].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    m_f24 = (df_full["date"] <= trunc_cut).to_numpy()
    bun_t = build_pit_bundle(df_t, px_full, trunc_cut)

    dates_t = df_t["date"].astype(str).to_numpy()
    c6_t = df_t["code6"].astype(str).to_numpy()
    buy_t = (df_t["buyable_t1o"].to_numpy() == 1) & (df_t["t1_open_gap_pct"].to_numpy() >= -2.0) & (df_t["t1_open_gap_pct"].to_numpy() <= 4.5)

    out: dict[str, Any] = {}
    for sid in spec_ids:
        sp_t = apply_spec(df_t, bun_t, sid)
        sp_f = full_specs[sid]
        sc_f24 = np.asarray(sp_f["sc"], dtype=np.float64)[m_f24]
        sc_t24 = np.asarray(sp_t["sc"], dtype=np.float64)
        diff = float(np.max(np.abs(np.where(sc_f24 > -1e8, sc_f24, 0.0) - np.where(sc_t24 > -1e8, sc_t24, 0.0))))
        hd_ok = bool(np.array_equal(np.asarray(sp_f["hd"])[m_f24], np.asarray(sp_t["hd"])))
        tr_ok = bool(np.array_equal(np.asarray(sp_f["tr"])[m_f24], np.asarray(sp_t["tr"])))
        m1 = (sc_f24 >= 95.0) & buy_t
        m2 = (sc_t24 >= 95.0) & buy_t
        p1 = pd.DataFrame({"d": dates_t[m1], "sc": sc_f24[m1], "tr": np.asarray(sp_f["tr"])[m_f24][m1], "c": c6_t[m1]}).sort_values(["d", "tr", "sc", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        p2 = pd.DataFrame({"d": dates_t[m2], "sc": sc_t24[m2], "tr": np.asarray(sp_t["tr"])[m2], "c": c6_t[m2]}).sort_values(["d", "tr", "sc", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        picks_ok = bool(p1.reset_index(drop=True).equals(p2.reset_index(drop=True)))
        out[sid] = {"max_score_diff": round(diff, 12), "hd_ok": hd_ok, "tr_ok": tr_ok, "picks_ok": picks_ok, "pass": bool(diff < 1e-8 and hd_ok and tr_ok and picks_ok)}
    del df_t, bun_t
    gc.collect()
    return out


def extract_2026_trades(df: pd.DataFrame, sp: dict[str, Any], px: dict[str, Any], end_date: str = "2026-12-02") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract exact 2026 1-Slot and 2-Slot trade lists."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    top1, pool, sig_ti, _, sc, hd, jj = ref._pick_and_sort_pool(
        df, sp["sc"], sp["hd"], None, None, -2.0, 4.5, 95.0, sp["tr"], sp["tie"], sp.get("veto"), i1_cut,
    )
    cb, cs = calc_fee_rates(30.0)
    veto_b = np.zeros(len(sc), dtype=bool) if sp.get("veto") is None else np.asarray(sp["veto"], dtype=bool)

    # 1-Slot from 2026-01-01 (and verify Start0 from 2021-01-04 entry into 2026)
    tr_1s: list[dict[str, Any]] = []
    t, nav = i0_o26, 1.0
    while t < i1_cut:
        r0 = top1.get(t)
        if r0 is None or int(sig_ti[r0]) < i0_o26:
            t += 1
            continue
        m = int(jj[r0])
        ex_t, _, net_r = ref._trace_trade_px(px, m, t, i1_cut, int(hd[r0]), float(px["ao"][t, m]), cb, cs)
        nav *= (1.0 + net_r)
        tr_1s.append({
            "entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i1_cut)]), "days": int(ex_t - t),
            "code6": str(df["code6"].iat[r0]), "name": str(df["name"].iat[r0]), "branch": str(sp["br"][r0]),
            "tier": int(sp["tr"][r0]), "amt_yi": round(float(df["amt_yi"].iat[r0]), 1),
            "score": round(float(sc[r0]), 2), "ret_pct": round(float(net_r) * 100.0, 2), "nav": round(nav, 2),
        })
        t = ex_t + 1

    # 2-Slot full causal from 2021-01-04, filter entries >= 2026-01-01
    tr_2s: list[dict[str, Any]] = []
    busy, held_j = [-1, -1], [-1, -1]
    for t2 in range(i0_full, i1_cut):
        if ref.CUTOFF_924_LO <= str(dates[t2]) <= ref.CUTOFF_924_HI:
            continue
        free_s = [k for k in (0, 1) if t2 > busy[k]]
        if not free_s or t2 not in pool:
            continue
        hj = {held_j[k] for k in (0, 1) if busy[k] >= t2 and held_j[k] >= 0}
        ch = next((int(rid) for rid in pool[t2] if (not veto_b[rid]) and sig_ti[rid] >= i0_full and int(jj[rid]) not in hj), -1)
        if ch < 0:
            continue
        m_c = int(jj[ch])
        ex_t, _, net_r = ref._trace_trade_px(px, m_c, t2, i1_cut, int(hd[ch]), float(px["ao"][t2, m_c]), cb, cs)
        k0 = free_s[0]
        busy[k0], held_j[k0] = int(ex_t), m_c
        if t2 >= i0_o26:
            tr_2s.append({
                "slot": k0 + 1, "entry_date": str(dates[t2]), "exit_date": str(dates[min(ex_t, i1_cut)]),
                "days": int(ex_t - t2), "code6": str(df["code6"].iat[ch]), "name": str(df["name"].iat[ch]),
                "branch": str(sp["br"][ch]), "tier": int(sp["tr"][ch]),
                "amt_yi": round(float(df["amt_yi"].iat[ch]), 1), "score": round(float(sc[ch]), 2),
                "ret_pct": round(float(net_r) * 100.0, 2),
            })
    return tr_1s, tr_2s


def run_dev25() -> None:
    """Strictly 2021-2025 (<= 2025-12-31) individual module ablation — ZERO 2026 peeking."""
    t0 = time.time()
    cut = "2025-12-31"
    df_all = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    df_25 = df_all[df_all["date"] <= cut].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_all
    gc.collect()
    assert not [c for c in df_25.columns if any(k in c.lower() for k in FORBIDDEN_COLS)]
    assert "yfinance" not in sys.modules

    px_25 = ref._get_px(cut)
    bun_25 = build_pit_bundle(df_25, px_25, cut)

    l48_sp = apply_spec(df_25, bun_25, "L4.8_BASE")
    l48_res = rext.evaluate_strategy_ext(
        df_25, l48_sp["sc"], l48_sp["hd"], thr=95.0, tier_vec=l48_sp["tr"], tie_vec=l48_sp["tie"],
        veto_mask=l48_sp["veto"], px=px_25, end_date=cut, return_vectors=True,
    )
    p5_ref = l48_res["perturb5_raw_mults"]

    rows: list[dict[str, Any]] = []
    for sid in DEV25_SPECS:
        sp = apply_spec(df_25, bun_25, sid)
        res = l48_res if sid == "L4.8_BASE" else rext.evaluate_strategy_ext(
            df_25, sp["sc"], sp["hd"], thr=95.0, tier_vec=sp["tr"], tie_vec=sp["tie"],
            veto_mask=sp["veto"], px=px_25, l48_p5_ref=p5_ref, end_date=cut, return_vectors=True,
        )
        rows.append(_flatten_row(sid, res, px_25, cut))

    res_df = pd.DataFrame(rows)
    cols = ["Spec", "nDays", "EW_TR", "EW_VAL", "EW_VAL_ZSXQ", "EW_FU", "EW_120", "EW_MDD",
            "2S_TR", "2S_VAL", "2S_FU", "2S_MDD", "2S_Cal", "P5_Med", "P5_P10", "P5_Ratio", "Act_1S", "Top1_Pool"]
    print(f"\n=== STAGE 4 PHASE 1: STRICT 2021-2025 DEV ABLATION (elapsed={time.time()-t0:.1f}s, ZERO 2026) ===")
    print(res_df[cols].to_string(index=False))


def run_full() -> None:
    """Run one-by-one ablation + frozen L5_CORE_CLEAN / L5_CORE_WITH_ROT_SWAP across blind 2026 OOS."""
    t0 = time.time()
    end_date = "2026-12-02"
    san_cut = "2026-12-08"
    df_m = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    df_s = pd.read_parquet(OUT_DIR / "l50_sanity_20261208.parquet")
    assert not [c for c in df_m.columns if any(k in c.lower() for k in FORBIDDEN_COLS)]
    assert "yfinance" not in sys.modules

    px_full = ref._get_px(san_cut)
    m2_all = build_m2_seesaw_pit(px_full, san_cut)
    m3_all = build_m3_resid_pit(px_full, san_cut)
    bun_m = build_pit_bundle(df_m, px_full, end_date, m2_daily=m2_all, m3_mat=m3_all)
    bun_s = build_pit_bundle(df_s, px_full, san_cut, m2_daily=m2_all, m3_mat=m3_all)

    spec_list = DEV25_SPECS + ["L5_CORE_CLEAN", "L5_CORE_WITH_ROT", "L5_CORE_WITH_ROT_SWAP"]
    specs_m: dict[str, dict[str, Any]] = {}
    specs_s: dict[str, dict[str, Any]] = {}
    for sid in spec_list:
        specs_m[sid] = apply_spec(df_m, bun_m, sid)
        specs_s[sid] = apply_spec(df_s, bun_s, sid)

    l48_sp = specs_m["L4.8_BASE"]
    l48_res = rext.evaluate_strategy_ext(
        df_m, l48_sp["sc"], l48_sp["hd"], thr=95.0, tier_vec=l48_sp["tr"], tie_vec=l48_sp["tie"],
        veto_mask=l48_sp["veto"], px=px_full, end_date=end_date,
        df_sanity=df_s, score_sanity=specs_s["L4.8_BASE"]["sc"],
        tier_sanity=specs_s["L4.8_BASE"]["tr"], tie_sanity=specs_s["L4.8_BASE"]["tie"],
        return_vectors=True,
    )
    # Re-evaluate sanity with SANITY_DATES_8
    l48_res["Sanity_Audit"] = rext.sanity_audit_ext(
        df_m, df_s, l48_sp["sc"], specs_s["L4.8_BASE"]["sc"], thr=95.0,
        tier_master=l48_sp["tr"], tier_sanity=specs_s["L4.8_BASE"]["tr"],
        tie_master=l48_sp["tie"], tie_sanity=specs_s["L4.8_BASE"]["tie"],
        dates_list=SANITY_DATES_8,
    )
    p5_ref = l48_res["perturb5_raw_mults"]

    all_res: dict[str, dict[str, Any]] = {"L4.8_BASE": l48_res}
    rows: list[dict[str, Any]] = [_flatten_row("L4.8_BASE", l48_res, px_full, end_date)]
    for sid in spec_list[1:]:
        sp_m, sp_s = specs_m[sid], specs_s[sid]
        if sid == "L5_CORE_WITH_ROT_SWAP":
            res = eval_rot_d4_swap_ext(df_m, sp_m, px_full, p5_ref, end_date, df_s, sp_s)
        else:
            res = rext.evaluate_strategy_ext(
                df_m, sp_m["sc"], sp_m["hd"], thr=95.0, tier_vec=sp_m["tr"], tie_vec=sp_m["tie"],
                veto_mask=sp_m["veto"], px=px_full, l48_p5_ref=p5_ref, end_date=end_date,
                df_sanity=df_s, score_sanity=sp_s["sc"], tier_sanity=sp_s["tr"], tie_sanity=sp_s["tie"],
                return_vectors=True,
            )
            res["Sanity_Audit"] = rext.sanity_audit_ext(
                df_m, df_s, sp_m["sc"], sp_s["sc"], thr=95.0,
                tier_master=sp_m["tr"], tier_sanity=sp_s["tr"],
                tie_master=sp_m["tie"], tie_sanity=sp_s["tie"],
                dates_list=SANITY_DATES_8,
            )
        all_res[sid] = res
        rows.append(_flatten_row(sid, res, px_full, end_date))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "stage4_l50_ablation.csv", index=False)

    check_ids = ["L5_C0_BASE", "L5_CORE_CLEAN", "L5_CORE_WITH_ROT"]
    trunc_parity = verify_trunc_2024_parity(df_m, px_full, specs_m, check_ids)
    tr_1s, tr_2s = extract_2026_trades(df_m, specs_m["L5_CORE_CLEAN"], px_full, end_date)
    write_stage4_report(res_df, all_res, trunc_parity, tr_1s, tr_2s, time.time() - t0)

    show_cols = ["Spec", "nDays", "EW_TR", "EW_VAL", "EW_26", "EW_FU", "EW_120", "2S_FU", "2S_26", "2S_MDD", "P5_Med", "P5_P10", "Act_1S", "Act_1S_26", "San_1125", "San_1208"]
    print(f"\n=== STAGE 4 FULL BLIND ABLATION (elapsed={time.time()-t0:.1f}s) ===")
    print(res_df[show_cols].to_string(index=False))
    print("\n[Trunc 2024-12-31 Parity]", {k: v["pass"] for k, v in trunc_parity.items()})
    print("\n[L5_CORE_CLEAN 2026 1-Slot Trades]")
    print(pd.DataFrame(tr_1s).to_string(index=False))


def write_stage4_report(
    res_df: pd.DataFrame, all_res: dict[str, Any], trunc_parity: dict[str, Any],
    tr_1s: list[dict[str, Any]], tr_2s: list[dict[str, Any]], elapsed_s: float,
) -> None:
    lines = [
        "# L5.0 Stage 4: Logic-First Core Engine Modular Upgrade & Ablation Report",
        "",
        f"> Strict PIT (`<= cutoff`), `2021-2025` calibrated, blind `2026` OOS (`<= 2026-12-02` + `2026-12-08` sanity), `A1c` (`tr_l48`) preserved, zero `yfinance`, zero financial ratios, zero `fund_cnt_qoq`. Runtime: {elapsed_s:.1f}s.",
        "",
        "## 1. Full Ablation Table (`30bps` primary + `EW_120` + `2Slot_120`)",
        "",
        "| Spec | nDays | EW_TR | EW_VAL | EW_26 | EW_FU | EW_120 | 2S_FU | 2S_26 | 2S_MDD | P5_Med | P5_P10 | Act_1S | 11-25 / 12-08 Top1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| `{r['Spec']}` | {int(r['nDays'])} | {r['EW_TR']:.2f}x | {r['EW_VAL']:.2f}x | {r['EW_26']:.2f}x | {r['EW_FU']:.2f}x | "
            f"{r['EW_120']:.2f}x | {r['2S_FU']:.2f}x | {r['2S_26']:.2f}x | {r['2S_MDD']:.1f}% | "
            f"{r['P5_Med']:.2f}x | {r['P5_P10']:.2f}x | {r['Act_1S']:.2f}x | {r['San_1125']} / {r['San_1208']} |"
        )
    lines.extend(["", "## 2. `2021-2025` Validation Verdict (Zero 2026 Peeking)", ""])
    lines.extend([
        "- **Baseline Fix (`L5_C0_NPOL2`)**: Enforcing `n_pol >= 2` *after* un-clamping `95.01` removes 3 remaining lone-wolf `POL` days (`2023-08-30`, `2024-01-31`, `2025-01-27`), improving `2021-2025` `EW_FU` (`21.55x -> 24.06x`), `EW_MDD` (`-33.4% -> -28.8%`), `2S_FU` (`18.43x -> 19.30x`), `2S_MDD` (`-29.9% -> -26.6%`).",
        "- **PASSED `M1a_POL_STRICT_KICK` + `M1_GT180_PEN3`**: Strict microcap floor-kick on `POL` (`abps < 3.5` AND (`(brok_cnt_90d == 0 & fund_full_cnt < 30)` OR post-`2025-05-15` ZSXQ silenced)) + `-3.0` soft cap on `>180亿` mega-caps preserves `2021-2025` 100% (`0` false kicks on 2022/2025 lower-turnover days) while cleanly kicking ZSXQ-silenced illiquid microcaps. **DROPPED**: `M1a_ALL` (`EW 24.06 -> 18.66x`), `M1b` (`-4 < 6亿` & `+3` sweet bell crashed `P5_Med 61.05 -> 11.83x` via `n_pol < 2 -> Cash`), and `M1c_WIDE` (widening `intra_sw2_rk_r1` let lagging `10-80亿` stocks like `神州泰岳 -6.9%/-8.2%` drop `P5_Med 61.05 -> 52.16x`).",
        "- **DROPPED `M2` (`le1_ro_5d` Seesaw)**: `M2a` rerank produced `0` changes once `ROT` was already removed (`L5_C0` has no `ROT` left to beat); `M2b` (`92-95` rescue) dropped `EW_FU` (`24.06 -> 19.38x`) & `P5_Med` (`61.05 -> 55.06x`).",
        "- **DROPPED `M3` (`resid_sh60`)**: Cross-sectional residual Sharpe rerank hurt `TRAIN` and contrarian `POL` days (`EW_TR 7.47 -> 6.07x`, `2S_FU 19.30 -> 13.72x`, `2S_MDD -26.6% -> -38.3%`, `P5_Med 61.05 -> 33.24x`).",
        "- **PASSED `M4a_US_SV30_PLUS4`**: `+4.0` on `US` (`sc >= 88.0`) when `sv_org_30d >= 20 | sv_cnt_30d >= 2` naturally rescues `91-95` high-conviction survey leaders without artificial threshold hacks (`2S_FU 19.30 -> 22.40x`, `2S_VAL 2.52 -> 2.92x`, `P5_Med 61.05 -> 64.17x`, `P5_P10 35.46 -> 36.79x`, `Act_1S 78.89 -> 82.92x`).",
        "- **PASSED `M4b_POL_BT3_RFM60`**: `+3.0` on `POL >= 95.0` when 60d inst block-trade / float cap `> 0.5%` lifted `EW_VAL` (`3.22 -> 3.27x`), `2S_FU` (`19.30 -> 19.86x`), `P5_Med` (`61.05 -> 64.56x`), `P5_P10` (`35.46 -> 37.50x`), `Top1_Pool` (`+1.75% -> +1.79%`).",
        "- **PASSED `M5a_ZSXQ_C25`**: On `>= 2025-05-15`, `+2.0` for `zsxq_cnt30 > 25` + `-5.0` unclamped silence (no `zsxq_90 >= 140` ban) lifted `EW_VAL` (`3.22 -> 3.28x`), `EW_VAL_ZSXQ` (`2.02 -> 2.06x`), `Top1_Pool` (`+1.75% -> +1.79%`).",
    ])
    lines.extend(["", "## 3. Sanity Picks (`#1 / #2`) Across Key Dates", ""])
    lines.append("| Spec | " + " | ".join(SANITY_DATES_8) + " |")
    lines.append("|---|" + "|".join(["---"] * len(SANITY_DATES_8)) + "|")
    def _fp(ps: list[dict[str, Any]], idx: int) -> str:
        if len(ps) <= idx:
            return "Cash"
        p = ps[idx]
        return f"{p['name']}({p['amt_yi']:.1f}亿,{p['ret1_pct']:+.1f}%,{p['score']:.1f})"
    for _, r in res_df.iterrows():
        sid = str(r["Spec"])
        sa = all_res[sid]["Sanity_Audit"]
        cells = [f"#1 {_fp(sa.get(d, []), 0)} / #2 {_fp(sa.get(d, []), 1)}" for d in SANITY_DATES_8]
        lines.append(f"| `{sid}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 4. `trunc_2024-12-31` Zero-Leakage Parity Check", ""])
    for sid, st in trunc_parity.items():
        lines.append(f"- `{sid}`: pass={st['pass']} (max_score_diff={st['max_score_diff']}, hd_ok={st['hd_ok']}, tr_ok={st['tr_ok']}, picks_ok={st['picks_ok']})")

    lines.extend(["", "## 5. `L5_CORE_CLEAN` Blind `2026` 1-Slot & 2-Slot Trade Lists", "", "### 1-Slot (`2026-01-01..2026-12-02`)", ""])
    lines.append("| Entry | Exit | Days | Code | Name | Branch | Tier | Amt | Score | Ret% | NAV |")
    lines.append("|---|---|---:|---|---|---|---:|---:|---:|---:|---:|")
    for t in tr_1s:
        lines.append(f"| {t['entry_date']} | {t['exit_date']} | {t['days']} | {t['code6']} | {t['name']} | {t['branch']} | {t['tier']} | {t['amt_yi']:.1f}亿 | {t['score']:.2f} | {t['ret_pct']:+.2f}% | {t['nav']:.2f}x |")

    lines.extend(["", "### 2-Slot (`2026-01-01..2026-12-02`)", ""])
    lines.append("| Slot | Entry | Exit | Days | Code | Name | Branch | Tier | Amt | Score | Ret% |")
    lines.append("|---:|---|---|---:|---|---|---|---:|---:|---:|---:|")
    for t in tr_2s:
        lines.append(f"| {t['slot']} | {t['entry_date']} | {t['exit_date']} | {t['days']} | {t['code6']} | {t['name']} | {t['branch']} | {t['tier']} | {t['amt_yi']:.1f}亿 | {t['score']:.2f} | {t['ret_pct']:+.2f}% |")

    (OUT_DIR / "stage4_l50_ablation_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev25", "full"), default="dev25")
    args = ap.parse_args()
    if args.phase == "dev25":
        run_dev25()
    else:
        run_full()
