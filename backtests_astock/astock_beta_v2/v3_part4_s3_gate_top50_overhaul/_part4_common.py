#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part4_common.py
Shared read-only data loader, causal SW2 gate matrices, scoring variants,
fast presorted simulator, and Top-50/Inst20 evaluators for V3 Part 4 S3 Overhaul.
Zero financials, zero valuation, SQLite mode=ro, RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
V2_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(V2_ROOT / "v3_part2_ranking_instgap_opt"),
    str(V2_ROOT / "s3_maintrend_card_v21"),
    str(V2_ROOT / "s3_maintrend_card"),
    str(V2_ROOT.parent / "astock_beta_v1/common"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _part2_common as cm  # noqa: E402
import s3_v2_data as s3d  # noqa: E402
import s3_v21_data as d21  # noqa: E402
import s3_v21_engine as e31  # noqa: E402

OUT_DIR = THIS_DIR
S3_RULE_COLS = [
    "R1_cycle_180d", "R2_sw2_lead_liq", "R3_trend_vwap", "R4_inst_lead3_t1",
    "R5_broker_cov", "R6_us_mapping", "R7_chip_dual", "R8_20cm_washout",
    "R9_crowd_inst", "R10_anti_euph",
]


def load_env_and_arrays(nf_dir: Path, extra_dir: Path, cutoff_date: str) -> tuple[d21.S3V21Env, dict]:
    """Load S3V21Env plus strictly causal ac_ff, ah, r10, and daily SW2 leadership matrices."""
    env = d21.S3V21Env(nf_dir, extra_dir, cutoff_date)
    pad = 25
    s0 = max(0, env.i0 - pad)
    actual_pad = env.i0 - s0

    ac_mm = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
    ht_mm = np.load(nf_dir / "has_trade.npy", mmap_mode="r")

    ac_ff = np.full((env.T, env.N), np.nan, dtype=np.float32)
    r10 = np.full((env.T, env.N), np.nan, dtype=np.float32)
    for c0 in range(0, env.N, 800):
        c1 = min(env.N, c0 + 800)
        ac_s = np.array(ac_mm[s0:env.i1, c0:c1], dtype=np.float32)
        ht_s = np.array(ht_mm[s0:env.i1, c0:c1], dtype=bool)
        ff_s = pd.DataFrame(np.where(ht_s & (ac_s > 0), ac_s, np.nan)).ffill().to_numpy(np.float32)
        ac_ff[:, c0:c1] = ff_s[actual_pad:]
        r10[:, c0:c1] = (ff_s[actual_pad:] / np.maximum(ff_s[actual_pad - 10:-10], 1e-6) - 1.0).astype(np.float32)
        del ac_s, ht_s, ff_s

    ah = np.load(nf_dir / "adj_high.npy", mmap_mode="r")[env.i0:env.i1]
    s3d._close_mm(ac_mm)
    s3d._close_mm(ht_mm)

    T, K2 = env.T, env.K2
    sw2_t5_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_t5_pab20 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_t5_rk20 = np.full((T, K2), 999, dtype=np.int16)
    sw2_t5_nliq5_ok = np.zeros((T, K2), dtype=bool)
    sw2_ew_r5 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_ew_r10 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_rk_r5 = np.full((T, K2), 999, dtype=np.int16)
    sw2_rk_r10 = np.full((T, K2), 999, dtype=np.int16)
    sw2_g1b_rk20 = np.full((T, K2), 999, dtype=np.int16)

    for t in range(T):
        ok_g1 = (env.k2_nliq[t] >= 5.0) & (env.k2_sh5[t] >= 0.006) & np.isfinite(env.k2_r20[t])
        ks_g1 = np.flatnonzero(ok_g1)
        if len(ks_g1):
            for rk, ki in enumerate(ks_g1[np.argsort(-env.k2_r20[t, ks_g1], kind="mergesort")], 1):
                sw2_g1b_rk20[t, ki] = rk

        ht_r = np.asarray(env.nf["has_trade"][t], bool) & np.asarray(env.nf["tradable_T"][t], bool) & (~np.asarray(env.nf["is_st"][t], bool)) & env.non_bj
        sw2_r = np.asarray(env.nf["sw2"][t], np.int32)
        a20_r = np.asarray(env.nf["amt20_yi"][t], np.float64)
        r5_r = np.asarray(env.nf["r5"][t], np.float64)
        r10_r = np.asarray(r10[t], np.float64)
        r20_r = np.asarray(env.nf["r20"][t], np.float64)
        ac_r = np.asarray(env.nf["adj_close"][t], np.float64)
        m20_r = np.asarray(env.nf["ma20"][t], np.float64)

        ok_base = ht_r & (sw2_r >= 0) & (sw2_r < K2)
        for ki in range(K2):
            js = np.flatnonzero(ok_base & (sw2_r == ki))
            if len(js) == 0:
                continue
            a20_j = np.nan_to_num(a20_r[js], nan=-1.0)
            if int(np.sum(a20_j >= 2.0)) < 5:
                continue
            sw2_t5_nliq5_ok[t, ki] = True
            ord_a = js[np.argsort(-a20_j, kind="mergesort")]
            top5 = ord_a[:min(5, len(ord_a))]
            v_r20 = r20_r[top5][np.isfinite(r20_r[top5])]
            if len(v_r20):
                sw2_t5_r20[t, ki] = float(np.mean(v_r20))
            m_ab = np.isfinite(ac_r[top5]) & np.isfinite(m20_r[top5]) & (m20_r[top5] > 0)
            if m_ab.any():
                sw2_t5_pab20[t, ki] = float(np.mean(ac_r[top5][m_ab] > m20_r[top5][m_ab]))
            v_r5 = r5_r[js][np.isfinite(r5_r[js])]
            v_r10 = r10_r[js][np.isfinite(r10_r[js])]
            if len(v_r5):
                sw2_ew_r5[t, ki] = float(np.mean(v_r5))
            if len(v_r10):
                sw2_ew_r10[t, ki] = float(np.mean(v_r10))

        ks_t5 = np.flatnonzero(sw2_t5_nliq5_ok[t] & np.isfinite(sw2_t5_r20[t]))
        if len(ks_t5):
            for rk, ki in enumerate(ks_t5[np.argsort(-sw2_t5_r20[t, ks_t5], kind="mergesort")], 1):
                sw2_t5_rk20[t, ki] = rk
        ks_r5 = np.flatnonzero(sw2_t5_nliq5_ok[t] & np.isfinite(sw2_ew_r5[t]))
        if len(ks_r5):
            for rk, ki in enumerate(ks_r5[np.argsort(-sw2_ew_r5[t, ks_r5], kind="mergesort")], 1):
                sw2_rk_r5[t, ki] = rk
        ks_r10 = np.flatnonzero(sw2_t5_nliq5_ok[t] & np.isfinite(sw2_ew_r10[t]))
        if len(ks_r10):
            for rk, ki in enumerate(ks_r10[np.argsort(-sw2_ew_r10[t, ks_r10], kind="mergesort")], 1):
                sw2_rk_r10[t, ki] = rk

    gc.collect()
    aux = {
        "ac_ff": ac_ff, "ah": ah, "r10": r10,
        "sw2_t5_r20": sw2_t5_r20, "sw2_t5_pab20": sw2_t5_pab20, "sw2_t5_rk20": sw2_t5_rk20,
        "sw2_t5_nliq5_ok": sw2_t5_nliq5_ok,
        "sw2_ew_r5": sw2_ew_r5, "sw2_ew_r10": sw2_ew_r10,
        "sw2_rk_r5": sw2_rk_r5, "sw2_rk_r10": sw2_rk_r10,
        "sw2_g1b_rk20": sw2_g1b_rk20,
    }
    return env, aux


def extract_broad_day_df(env: d21.S3V21Env, aux: dict, t: int) -> pd.DataFrame:
    """Extract all physically eligible stocks (amt20 >= 2e8) on day t with exact V2.1 rules + raw fields."""
    ht = np.asarray(env.nf["has_trade"][t], dtype=bool)
    tr = np.asarray(env.nf["tradable_T"][t], dtype=bool)
    st = np.asarray(env.nf["is_st"][t], dtype=bool)
    gv = np.asarray(env.nf["gov_block"][t], dtype=bool)
    dl = np.asarray(env.nf["days_listed"][t], dtype=np.int32)
    cr = np.asarray(env.nf["close_raw"][t], dtype=np.float64)
    a20 = np.asarray(env.nf["amt20_yi"][t], dtype=np.float64)
    sw2_t = np.asarray(env.nf["sw2"][t], dtype=np.int32)
    sw3_t = np.asarray(env.nf["sw3"][t], dtype=np.int32)

    elig = ht & tr & (~st) & (~gv) & (dl >= e31.LOCKED_MIN_DL) & (cr >= 1.2) & (a20 >= 2.0) & env.non_bj
    cjs = np.flatnonzero(elig)
    if len(cjs) == 0:
        return pd.DataFrame()

    def _f(row) -> np.ndarray:
        v = np.asarray(row[cjs], dtype=np.float64)
        return np.where(np.isfinite(v), v, 0.0)

    k2_c, k3_c = sw2_t[cjs], sw3_t[cjs]
    ok2 = (k2_c >= 0) & (k2_c < env.K2)
    ok3 = (k3_c >= 0) & (k3_c < env.K3)

    in_v21_sec = np.zeros(len(cjs), dtype=bool)
    in_v21_sec[ok2] = env.sw2_v21_ok[t, k2_c[ok2]]
    in_v21_sec[ok3] |= env.sw3_v21_ok[t, k3_c[ok3]]

    # R1
    p18 = np.asarray(env.ex["pos180"][t, cjs], dtype=np.float64)
    bk18 = np.asarray(env.ex["brk180"][t, cjs], dtype=np.float64)
    rlv = _f(env.nf["retail_lag_pct"][t])
    fin18 = np.isfinite(bk18) & np.isfinite(p18)
    r1_pt = np.zeros(len(cjs), dtype=np.int16)
    r1_pt[fin18 & (p18 < 0.45)] = 4
    r1_pt[fin18 & (p18 >= 0.55) & (p18 <= 0.88)] = 7
    r1_pt[fin18 & (bk18 >= 0.88) & (p18 <= 0.92)] = 10
    r1_pt[fin18 & (p18 > 0.92) & (rlv >= 0.70)] -= 10

    # R2
    i20 = np.asarray(env.nf["f_intra_sw2_r20"][t, cjs], dtype=np.float64)
    i60 = np.asarray(env.nf["f_intra_sw2_r60"][t, cjs], dtype=np.float64)
    amv = a20[cjs]
    r2_noamt = np.zeros(len(cjs), dtype=np.int16)
    fi20 = np.isfinite(i20)
    r2_noamt[fi20 & (i20 < 0.45)] = -4
    r2_noamt[fi20 & (i20 >= 0.65)] = 5
    r2_noamt[fi20 & (i20 >= 0.85)] = 8
    r2_noamt[np.isfinite(i60) & (i60 >= 0.75)] += 4
    r2_amt = np.where(amv >= 8.0, 5, np.where(amv >= 4.0, 3, 0)).astype(np.int16)
    r2_pt = (r2_noamt + r2_amt).astype(np.int16)

    # R3
    ac_v = np.asarray(env.nf["adj_close"][t, cjs], dtype=np.float64)
    m20_v = np.asarray(env.nf["ma20"][t, cjs], dtype=np.float64)
    m60_v = np.asarray(env.nf["ma60"][t, cjs], dtype=np.float64)
    sl_v = np.asarray(env.nf["ma20_slope5"][t, cjs], dtype=np.float64)
    vw_v = _f(env.v6_row("f_vwap_support_rate_s20", t))
    ab20 = np.isfinite(m20_v) & (ac_v > m20_v)
    bull = ab20 & np.isfinite(m60_v) & np.isfinite(sl_v) & (m60_v < m20_v) & (sl_v > 0)
    r3_pt = (np.where(bull, 8, np.where(~ab20, -14, 0)) + np.where(vw_v >= 0.76, 6, 0)).astype(np.int16)
    r3_trim = (np.where(bull, 5, np.where(~ab20, -14, 0)) + np.where(vw_v >= 0.76, 3, 0)).astype(np.int16)

    # R4
    il = np.full(len(cjs), np.nan, dtype=np.float64)
    il[ok2] = env.k2_inst3_t1[t, k2_c[ok2]]
    fin_il = np.isfinite(il)
    r4_pt = np.full(len(cjs), -5, dtype=np.int16)
    r4_pt[fin_il & (il < -0.20)] = -14
    r4_pt[fin_il & (il > 0.0)] = 5
    r4_pt[fin_il & (il >= 0.50)] = 10

    # R5
    bf_v = _f(env.v6_row("a_br_first_cov_s30", t))
    ip95 = _f(env.nf["ind_rep_p95"][t])
    r5_pt = (np.where(bf_v >= 0.90, 8, np.where(bf_v >= 0.46, 5, 0)) - np.where(ip95 >= 1.0, 8, 0)).astype(np.int16)

    # R6
    ub60 = np.asarray(env.ex["us_bkt60"][t, cjs], dtype=np.float64)
    ub20 = np.asarray(env.nf["f_us_bkt_r20"][t, cjs], dtype=np.float64)
    us60 = np.asarray(env.ex["us_scis60"][t, cjs], dtype=np.float64)
    r6_pt = np.zeros(len(cjs), dtype=np.int16)
    m_ub60 = np.where(np.isfinite(ub60), ub60, -9.0) >= 0.10
    m_ub20 = (~m_ub60) & (np.where(np.isfinite(ub20), ub20, -9.0) >= 0.04)
    m_ubneg = (~m_ub60) & (~m_ub20) & np.isfinite(ub20) & (ub20 < 0.0)
    r6_pt[m_ub60] = 8
    r6_pt[m_ub20] = 4
    r6_pt[m_ubneg] = -10
    r6_pt[np.where(np.isfinite(us60), us60, -9.0) >= 0.10] += 4

    # R7
    fsq = _f(env.nf["f_fh_sweet_qoq"][t])
    fc = _f(env.nf["fh_cnt"][t])
    pm = _f(env.nf["pm_prev4q_max"][t])
    dd = _f(env.ex["dd120"][t])
    m4 = _f(env.ex["mr40"][t])
    i20_f = np.where(fi20, i20, 0.0)
    dual_m = ((m4 >= 0.50) & (i20_f >= 0.70)) | ((fc <= 60.0) & (pm <= 2.0) & (dd <= -0.25))
    r7_pt = (np.where(fsq >= 0.983, 8, np.where(fsq >= 0.788, 4, 0)) + np.where(dual_m, 4, 0)).astype(np.int16)

    # R8
    e20_v = _f(env.v6_row("d_is_20cm_elastic", t))
    wb_v = _f(env.v6_row("d_washout_bell_s20", t))
    r8_pt = (np.where(env.is_20cm[cjs], 4, 0) + np.where(e20_v >= 0.83, 8, 0) + np.where(wb_v >= 0.78, 4, 0)).astype(np.int16)

    # R9
    dist = np.isfinite(il) & (il < 0.0)
    tier_hi = (fc >= 200.0) & (pm >= 3.0)
    tier_lo = (fc >= 120.0) & (pm >= 2.0) & (~tier_hi)
    r9_pt = np.where(dist & tier_hi, -8, np.where(dist & tier_lo, -4, 0)).astype(np.int16)

    # R10
    xq_raw = env.v6_row("g_xq_surge_s20", t)[cjs]
    gb_raw = env.v6_row("g_gb_euph_s20", t)[cjs]
    lh_raw = env.v6_row("g_lhb_lhasa_crowd_s20", t)[cjs]
    xq_n = np.where(np.isfinite(xq_raw), xq_raw, 0.0)
    gb_n = np.where(np.isfinite(gb_raw), gb_raw, 0.0)
    lh_n = np.where(np.isfinite(lh_raw), lh_raw, 0.0)
    hmz = _f(env.nf["f_heat_mainline_z120"][t])
    sk = np.zeros(len(cjs), dtype=np.float64)
    sk[ok2] = env.k2_strk[t, k2_c[ok2]]

    p_xq490 = np.where(xq_n >= 0.493, -24, np.where(xq_n >= 0.490, -10, 0)).astype(np.int16)
    p_gb = np.where(gb_n >= 0.877, -18, np.where(gb_n >= 0.495, -6, 0)).astype(np.int16)
    p_lh = np.where(lh_n >= 0.882, -24, np.where(lh_n >= 0.464, -8, 0)).astype(np.int16)
    p_sk = np.where(sk > 0.0, -14, 0).astype(np.int16)
    p_hm = np.where(hmz >= 3.66, -6, 0).astype(np.int16)
    p_nan = np.where(np.isnan(xq_raw) & np.isnan(gb_raw), -10, 0).astype(np.int16)
    r10_raw = p_xq490 + p_gb + p_lh + p_sk + p_hm + p_nan
    r10_pt = np.maximum(r10_raw, -16).astype(np.int16)

    tot = e31.BASE_SCORE + r1_pt + r2_pt + r3_pt + r4_pt + r5_pt + r6_pt + r7_pt + r8_pt + r9_pt + r10_pt

    sw2_g1b_rk = np.full(len(cjs), 999, dtype=np.int16)
    sw2_t5_rk = np.full(len(cjs), 999, dtype=np.int16)
    sw2_t5_pab = np.full(len(cjs), np.nan, dtype=np.float32)
    sw2_r5_rk = np.full(len(cjs), 999, dtype=np.int16)
    sw2_r10_rk = np.full(len(cjs), 999, dtype=np.int16)
    sw2_r20 = np.full(len(cjs), np.nan, dtype=np.float32)
    sw2_r60 = np.full(len(cjs), np.nan, dtype=np.float32)
    sw2_pab = np.full(len(cjs), np.nan, dtype=np.float32)

    sw2_g1b_rk[ok2] = aux["sw2_g1b_rk20"][t, k2_c[ok2]]
    sw2_t5_rk[ok2] = aux["sw2_t5_rk20"][t, k2_c[ok2]]
    sw2_t5_pab[ok2] = aux["sw2_t5_pab20"][t, k2_c[ok2]]
    sw2_r5_rk[ok2] = aux["sw2_rk_r5"][t, k2_c[ok2]]
    sw2_r10_rk[ok2] = aux["sw2_rk_r10"][t, k2_c[ok2]]
    sw2_r20[ok2] = env.k2_r20[t, k2_c[ok2]]
    sw2_r60[ok2] = env.k2_r60[t, k2_c[ok2]]
    sw2_pab[ok2] = env.k2_pab20[t, k2_c[ok2]]

    return pd.DataFrame({
        "j": cjs.astype(np.int32),
        "score": tot.astype(np.int16),
        "brk180": np.where(np.isfinite(bk18), bk18, 0.0).astype(np.float32),
        "pos180": np.where(np.isfinite(p18), p18, 0.0).astype(np.float32),
        "amt20_yi": np.round(amv, 2).astype(np.float32),
        "i20": np.where(fi20, i20, np.nan).astype(np.float32),
        "ab20": ab20,
        "fh_cnt": fc.astype(np.float32),
        "pm_prev4q": pm.astype(np.float32),
        "sw2_inst_lead3_t1": il.astype(np.float32),
        "in_v21_sec": in_v21_sec,
        "sw2_g1b_rk": sw2_g1b_rk, "sw2_t5_rk": sw2_t5_rk, "sw2_t5_pab": sw2_t5_pab,
        "sw2_r5_rk": sw2_r5_rk, "sw2_r10_rk": sw2_r10_rk,
        "sw2_r20": sw2_r20, "sw2_r60": sw2_r60, "sw2_pab": sw2_pab,
        "R1_cycle_180d": r1_pt, "R2_sw2_lead_liq": r2_pt, "R3_trend_vwap": r3_pt,
        "R4_inst_lead3_t1": r4_pt, "R5_broker_cov": r5_pt, "R6_us_mapping": r6_pt,
        "R7_chip_dual": r7_pt, "R8_20cm_washout": r8_pt, "R9_crowd_inst": r9_pt, "R10_anti_euph": r10_pt,
        "r2_noamt": r2_noamt, "r3_trim": r3_trim,
        "xq_n": xq_n.astype(np.float32), "gb_n": gb_n.astype(np.float32), "lh_n": lh_n.astype(np.float32),
        "p_xq490": p_xq490, "p_gb": p_gb, "p_lh": p_lh, "p_nan": p_nan, "sk_val": sk.astype(np.float32),
    })


def apply_gate_and_score(df: pd.DataFrame, gate_mode: str, score_mode: str = "V21_BASE", thr_ref: int = 100) -> pd.DataFrame:
    """Apply Module 2 sector gate architecture & Module 3 simplified scoring, then sort cleanly."""
    if df.empty:
        return df
    out = df.copy()
    r1 = out["R1_cycle_180d"].to_numpy(dtype=np.int32)
    r2 = out["R2_sw2_lead_liq"].to_numpy(dtype=np.int32)
    r2_noamt = out["r2_noamt"].to_numpy(dtype=np.int32)
    r3 = out["R3_trend_vwap"].to_numpy(dtype=np.int32)
    r3_trim = out["r3_trim"].to_numpy(dtype=np.int32)
    r4 = out["R4_inst_lead3_t1"].to_numpy(dtype=np.int32)
    r7 = out["R7_chip_dual"].to_numpy(dtype=np.int32)
    r8 = out["R8_20cm_washout"].to_numpy(dtype=np.int32)
    r9 = out["R9_crowd_inst"].to_numpy(dtype=np.int32)
    r10 = out["R10_anti_euph"].to_numpy(dtype=np.int32)

    il = out["sw2_inst_lead3_t1"].to_numpy()
    il_pos = np.isfinite(il) & (il >= 0.0)
    fc = out["fh_cnt"].to_numpy()
    pm = out["pm_prev4q"].to_numpy()
    dist = np.isfinite(il) & (il < 0.0)
    r9_uncond = np.where((fc >= 200.0) & (pm >= 2.0), np.where(dist, -10, -6), r9).astype(np.int32)
    r4_strong = np.where(np.isfinite(il), np.where(il >= 0.50, 12, np.where(il > 0.0, 6, -12)), -6).astype(np.int32)

    xq_hi = out["xq_n"].to_numpy() >= 0.90
    gb_hi = out["gb_n"].to_numpy() >= 0.90
    lh_hi = out["lh_n"].to_numpy() >= 0.95
    r10_ext1 = np.where(xq_hi | gb_hi | lh_hi, -12, 0).astype(np.int32)

    if score_mode == "V21_BASE":
        sc = out["score"].to_numpy(dtype=np.int32).copy()
    elif score_mode == "C_DROP_R5R6_FIX10_R3_FH":
        sc = 50 + r1 + r2 + r3_trim + r4 + r7 + r8 + r9_uncond + r10_ext1
        out["R3_trend_vwap"] = r3_trim.astype(np.int16)
        out["R5_broker_cov"] = np.int16(0)
        out["R6_us_mapping"] = np.int16(0)
        out["R9_crowd_inst"] = r9_uncond.astype(np.int16)
        out["R10_anti_euph"] = r10_ext1.astype(np.int16)
    elif score_mode == "F_MINIMAL_KEEP_AMT_STRONG_R4":
        sc = 50 + r1 + r2 + r3_trim + r4_strong + r7 + r8 + r9_uncond + r10_ext1
        out["R3_trend_vwap"] = r3_trim.astype(np.int16)
        out["R4_inst_lead3_t1"] = r4_strong.astype(np.int16)
        out["R5_broker_cov"] = np.int16(0)
        out["R6_us_mapping"] = np.int16(0)
        out["R9_crowd_inst"] = r9_uncond.astype(np.int16)
        out["R10_anti_euph"] = r10_ext1.astype(np.int16)
    elif score_mode == "D_MINIMAL_NOAMT":
        sc = 50 + r1 + r2_noamt + r3_trim + r4 + r7 + r8 + r9_uncond + r10_ext1
        out["R2_sw2_lead_liq"] = r2_noamt.astype(np.int16)
        out["R3_trend_vwap"] = r3_trim.astype(np.int16)
        out["R5_broker_cov"] = np.int16(0)
        out["R6_us_mapping"] = np.int16(0)
        out["R9_crowd_inst"] = r9_uncond.astype(np.int16)
        out["R10_anti_euph"] = r10_ext1.astype(np.int16)
    elif score_mode == "E_MINIMAL_NOAMT_STRONG_R4":
        sc = 50 + r1 + r2_noamt + r3_trim + r4_strong + r7 + r8 + r9_uncond + r10_ext1
        out["R2_sw2_lead_liq"] = r2_noamt.astype(np.int16)
        out["R3_trend_vwap"] = r3_trim.astype(np.int16)
        out["R4_inst_lead3_t1"] = r4_strong.astype(np.int16)
        out["R5_broker_cov"] = np.int16(0)
        out["R6_us_mapping"] = np.int16(0)
        out["R9_crowd_inst"] = r9_uncond.astype(np.int16)
        out["R10_anti_euph"] = r10_ext1.astype(np.int16)
    elif score_mode == "G_MINIMAL_NO_R10":
        sc = 50 + r1 + r2_noamt + r3_trim + r4_strong + r7 + r8 + r9_uncond
        out["R2_sw2_lead_liq"] = r2_noamt.astype(np.int16)
        out["R3_trend_vwap"] = r3_trim.astype(np.int16)
        out["R4_inst_lead3_t1"] = r4_strong.astype(np.int16)
        out["R5_broker_cov"] = np.int16(0)
        out["R6_us_mapping"] = np.int16(0)
        out["R9_crowd_inst"] = r9_uncond.astype(np.int16)
        out["R10_anti_euph"] = np.int16(0)
    elif score_mode == "B_FIX_R10_R3_FH":
        sc = out["score"].to_numpy(dtype=np.int32) - r10 + r10_ext1 - r3 + r3_trim - r9 + r9_uncond
        out["R3_trend_vwap"] = r3_trim.astype(np.int16)
        out["R9_crowd_inst"] = r9_uncond.astype(np.int16)
        out["R10_anti_euph"] = r10_ext1.astype(np.int16)
    else:
        raise ValueError(score_mode)

    in_v21 = out["in_v21_sec"].to_numpy(dtype=bool)
    rk_g1 = out["sw2_g1b_rk"].to_numpy()
    r20_s = out["sw2_r20"].to_numpy()
    r60_s = out["sw2_r60"].to_numpy()
    pab_s = out["sw2_pab"].to_numpy()
    t5_rk = out["sw2_t5_rk"].to_numpy()
    t5_pab = out["sw2_t5_pab"].to_numpy()
    r5_rk = out["sw2_r5_rk"].to_numpy()
    r10_rk = out["sw2_r10_rk"].to_numpy()
    i20 = out["i20"].to_numpy()
    amv = out["amt20_yi"].to_numpy()
    ab20 = out["ab20"].to_numpy(dtype=bool)

    g1a_base = (rk_g1 <= 5) & np.isfinite(pab_s) & (pab_s >= 0.55) & np.isfinite(r20_s) & (r20_s >= 0.03)
    keep = np.ones(len(out), dtype=bool)
    sec_bonus = np.zeros(len(out), dtype=np.int32)

    if gate_mode == "G0_V21":
        keep = in_v21
    elif gate_mode == "G1a_RELAX_CAP_R60GE0":
        keep = g1a_base & (np.isfinite(r60_s) & (r60_s >= 0.0) | ((rk_g1 <= 2) & (pab_s >= 0.75)))
    elif gate_mode == "G1a_NO_R60":
        keep = g1a_base
    elif gate_mode.startswith("G1b_RK"):
        rk_lim = int(gate_mode.replace("G1b_RK", ""))
        keep = (rk_g1 <= rk_lim) & np.isfinite(pab_s) & (pab_s >= 0.50) & np.isfinite(r20_s) & (r20_s >= 0.02)
    elif gate_mode == "G2_FAST_DUAL":
        keep = in_v21 | (((r5_rk <= 5) | (r10_rk <= 5)) & il_pos & np.isfinite(pab_s) & (pab_s >= 0.40))
    elif gate_mode == "G3_TOP5AMT_R20_RK8":
        keep = (t5_rk <= 8) & np.isfinite(t5_pab) & (t5_pab >= 0.50) & il_pos
    elif gate_mode == "G3_SIMPLE_T5_RK10_INST":
        keep = (t5_rk <= 10) & il_pos
    elif gate_mode == "G4_AMNESTY_6":
        keep = in_v21 | ((sc >= thr_ref + 6) & np.isfinite(i20) & (i20 >= 0.85) & (amv >= 4.0) & ab20)
    elif gate_mode == "G4_AMNESTY_10":
        keep = in_v21 | ((sc >= thr_ref + 10) & np.isfinite(i20) & (i20 >= 0.85) & (amv >= 4.0) & ab20)
    elif gate_mode == "G5_SOFT_GRAD":
        sec_bonus = np.where((t5_rk <= 5) & il_pos, 12, np.where((t5_rk <= 12) & il_pos, 6, np.where(t5_rk <= 25, 0, -10)))
    elif gate_mode == "G5_SOFT_SIMPLE1":
        sec_bonus = np.where((t5_rk <= 10) & il_pos, 10, np.where(t5_rk > 25, -10, 0))
    elif gate_mode == "G5_SOFT_TOP8":
        sec_bonus = np.where(t5_rk <= 8, 12, np.where(t5_rk > 20, -10, 0))
    elif gate_mode == "G5_SOFT_FAST_DUAL":
        hot = ((t5_rk <= 8) | (r5_rk <= 5) | (r10_rk <= 5)) & il_pos
        sec_bonus = np.where(hot, 10, np.where(t5_rk > 20, -10, 0))
    elif gate_mode == "G6_NO_SEC":
        pass
    elif gate_mode == "G6_NO_SEC_INST_FLOOR":
        keep = il_pos
    else:
        raise ValueError(gate_mode)

    out["score"] = (sc + sec_bonus).astype(np.int16)
    out = out[keep]
    if out.empty:
        return out
    return out.sort_values(by=["score", "brk180", "amt20_yi", "j"], ascending=[False, False, False, True]).reset_index(drop=True)


def presort_variant_days(day_dfs: dict[int, pd.DataFrame], gate_mode: str, score_mode: str, thr_ref: int = 100) -> dict[int, list[tuple[int, int]]]:
    """Precompute top-15 sorted (j, score) pairs per day for fast threshold calibration."""
    out = {}
    for ts, df in day_dfs.items():
        if not df.empty:
            df_s = apply_gate_and_score(df, gate_mode, score_mode, thr_ref=thr_ref)
            if not df_s.empty:
                out[ts] = list(zip(df_s["j"].iloc[:15].tolist(), df_s["score"].iloc[:15].tolist()))
    return out


def simulate_presorted(
    env: d21.S3V21Env,
    sorted_days: dict[int, list[tuple[int, int]]],
    pit_names: dict,
    aux: dict,
    d_lo: str,
    d_hi: str | None,
    thr: int,
    with_nav: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Bit-exact fast S3 causal single-slot simulator using presorted daily candidates."""
    c_buy, c_sell = e31.cost_pair(30)
    t_start = int(np.searchsorted(env.dates, d_lo, side="left"))
    t_end = (int(np.searchsorted(env.dates, d_hi, side="right")) - 1) if d_hi else (env.T - 1)
    bear_on = env.g1b
    ah, ac_ff = aux["ah"], aux["ac_ff"]
    nav_ret = np.zeros(env.T, dtype=np.float64) if with_nav else np.empty(0, dtype=np.float64)
    trades: list[dict] = []
    pos_cur: dict | None = None
    cooldown_until = -1

    for t in range(t_start, t_end + 1):
        ds_t = str(env.dates[t])
        ht_t = env.nf["has_trade"][t]
        ao_t = env.nf["adj_open"][t]
        ac_t = env.nf["adj_close"][t]
        ah_t = ah[t]

        if pos_cur is not None and pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            if bool(ht_t[j]) and bool(env.nf["sellable_day"][t, j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0:
                px_x = float(ao_t[j])
                if with_nav:
                    nav_ret[t] = (px_x / pos_cur["prev_val"]) * (1.0 - c_sell) - 1.0
                net_ret = (px_x * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                trades.append({
                    **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                    "ret": float(net_ret), "ret_pct": round(float(net_ret * 100.0), 2),
                    "reason": pos_cur["exit_rsn"], "exit_reason": pos_cur["exit_rsn"],
                    "exit_px": round(px_x, 6), "exit_adj_px": round(px_x, 6), "exit_px_type": "OPEN",
                })
                pos_cur = None
                cooldown_until = t + 1
            elif bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                if with_nav:
                    nav_ret[t] = cx / pos_cur["prev_val"] - 1.0
                pos_cur["prev_val"] = cx
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                if t == t_end:
                    net_ret = (cx * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                    trades.append({
                        **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                        "ret": float(net_ret), "ret_pct": round(float(net_ret * 100.0), 2),
                        "reason": pos_cur["exit_rsn"], "exit_reason": pos_cur["exit_rsn"],
                        "exit_px": round(cx, 6), "exit_adj_px": round(cx, 6), "exit_px_type": "CLOSE",
                    })
                    pos_cur = None
                continue

        if pos_cur is None and t >= cooldown_until and t > t_start and t < t_end and bool(bear_on[t - 1]):
            ts = t - 1
            top_pairs = sorted_days.get(ts)
            if top_pairs:
                buy_t = env.nf["buyable_day"][t]
                ac_ts = env.nf["adj_close"][ts]
                r20_ts = env.nf["r20"][ts]
                cnt = 0
                for j, sc_v in top_pairs:
                    if sc_v < thr or cnt >= 3:
                        break
                    cnt += 1
                    if not (bool(ht_t[j]) and bool(buy_t[j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0):
                        continue
                    px_e = float(ao_t[j])
                    gap = (px_e / float(ac_ts[j]) - 1.0) if (np.isfinite(ac_ts[j]) and ac_ts[j] > 0) else 0.0
                    if gap > 0.08 or (np.isfinite(r20_ts[j]) and float(r20_ts[j]) > 0.0 and gap > 0.05):
                        continue
                    cx = float(ac_t[j]) if (bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0) else px_e
                    hx = float(ah_t[j]) if (bool(ht_t[j]) and np.isfinite(ah_t[j]) and ah_t[j] > 0) else cx
                    if with_nav:
                        nav_ret[t] = (cx / px_e) / (1.0 + c_buy) - 1.0
                    ds_sig = str(env.dates[ts])
                    c6 = str(env.codes[j])
                    k2 = int(env.nf["sw2"][ts, j])
                    mfe_d = cm.compute_forward_mfe_vx(
                        t, ts, np.array([j]), env.nf["has_trade"], env.nf["adj_open"], ah, ac_ff,
                        env.nf["amount_yuan"], env.nf["amt20_yi"], env.T, horizons=(20, 30, 40, 60),
                    )
                    pos_cur = {
                        "j": j, "ent_t": t, "px_e": px_e, "prev_val": cx,
                        "peak_g": cx / px_e - 1.0, "peak_h": hx / px_e - 1.0, "exit_rsn": "",
                        "meta": {
                            "j": j, "code": c6, "ticker": str(env.tickers[j]),
                            "name": cm.lookup_pit_name(c6, ds_sig, pit_names, str(env.tickers[j])),
                            "sw2": env.sw2_names[k2] if 0 <= k2 < env.K2 else "未知",
                            "signal_date": ds_sig, "entry_date": ds_t, "year": int(ds_t[:4]),
                            "pick_rank": cnt, "score": int(sc_v),
                            "entry_px": round(px_e, 6), "entry_adj_px": round(px_e, 6),
                            "mfe_h_20": round(float(mfe_d["mfe20"][0]), 2), "mfe_h_30": round(float(mfe_d["mfe30"][0]), 2),
                            "mfe_h_40": round(float(mfe_d["mfe40"][0]), 2), "mfe_h_60": round(float(mfe_d["mfe60"][0]), 2),
                            "vol_x_40": round(float(mfe_d["vx40"][0]), 2), "vol_x_60": round(float(mfe_d["vx60"][0]), 2),
                        },
                    }
                    break
            continue

        if pos_cur is not None and not pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            gv_flag = bool(env.nf["gov_block"][t, j])
            if bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                if with_nav:
                    nav_ret[t] = cx / pos_cur["prev_val"] - 1.0
                pos_cur["prev_val"] = cx
                pos_cur["peak_g"] = max(pos_cur["peak_g"], cx / pos_cur["px_e"] - 1.0)
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                hd = t - pos_cur["ent_t"]
                m_v, sl_v = float(env.nf["ma20"][t, j]), float(env.nf["ma20_slope5"][t, j])
                cur_ret = cx / pos_cur["px_e"] - 1.0
                if gv_flag:
                    pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"
                elif not bool(bear_on[t]):
                    pos_cur["exit_rsn"] = "BEAR_GATE_OFF"
                elif hd >= 1 and pos_cur["peak_h"] >= e31.LOCKED_BE_TRIG and cur_ret <= 0.0:
                    pos_cur["exit_rsn"] = "BREAKEVEN_GUARD"
                elif hd >= e31.LOCKED_MIN_HOLD and np.isfinite(m_v) and np.isfinite(sl_v) and cx < m_v and sl_v < 0.0:
                    pos_cur["exit_rsn"] = "MA20_SLOPE_NEG"
                elif pos_cur["peak_g"] >= 0.40 and hd >= 5:
                    rl_v = e31._fin(env.nf["retail_lag_pct"][t, j], 0.0)
                    xq_v = e31._fin(env.ex["xq_surge"][t, j], 0.0)
                    x5_v = e31._fin(env.ex["xq_cnt5"][t, j], 0.0)
                    am_v = e31._fin(env.nf["amt_ratio20"][t, j], 0.0)
                    up_v = e31._fin(env.nf["upsh_1d"][t, j], 0.0)
                    r1_v = e31._fin(env.nf["r1"][t, j], 0.0)
                    if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                        pos_cur["exit_rsn"] = "CLIMAX_CIRCUIT"
                elif hd >= e31.LOCKED_MAX_HOLD:
                    pos_cur["exit_rsn"] = f"MAX_HOLD_{e31.LOCKED_MAX_HOLD}"
            elif gv_flag:
                pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"

            if t == t_end and pos_cur is not None:
                px_eod = float(pos_cur["prev_val"])
                net_ret = (px_eod * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                rsn_eod = pos_cur["exit_rsn"] or "EOD_OPEN"
                trades.append({
                    **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                    "ret": float(net_ret), "ret_pct": round(float(net_ret * 100.0), 2),
                    "reason": rsn_eod, "exit_reason": rsn_eod,
                    "exit_px": round(px_eod, 6), "exit_adj_px": round(px_eod, 6), "exit_px_type": "CLOSE",
                })
                pos_cur = None

    return pd.DataFrame(trades), nav_ret


def eval_inst20_gaps_fast(
    trades_df: pd.DataFrame,
    env: d21.S3V21Env,
    aux: dict,
    elig_base: np.ndarray,
) -> dict:
    """Compute exact Inst20 holding-period & 60d Top1 MFE gaps across a trade list."""
    if trades_df.empty:
        return {"n": 0, "med_hold_gap_pp": None, "mean_hold_gap_pp": None, "med_hold_pctile": None, "med_60d_gap_pp": None, "captured_cnt": 0}
    d2i = {str(d): i for i, d in enumerate(env.dates)}
    ah, ac_ff = aux["ah"], aux["ac_ff"]
    ht = env.nf["has_trade"]
    ao = env.nf["adj_open"]
    amt_y = env.nf["amount_yuan"]
    a20 = env.nf["amt20_yi"]
    fh_cnt = env.nf["fh_cnt"]
    pm_p = env.nf["pm_prev4q_max"]

    hold_gaps, d60_gaps, pctiles = [], [], []
    cap_cnt = 0
    for r in trades_df.itertuples(index=False):
        ts = d2i[str(r.signal_date)[:10]]
        ent_t = d2i[str(r.entry_date)[:10]]
        ext_t = d2i[str(r.exit_date)[:10]]
        our_j = int(r.j)
        is_open = str(r.exit_reason) in ("EOD_OPEN", "HOLDING_OPEN_EOD")
        hold_end = min(env.T, ext_t + 1) if is_open else max(ent_t + 1, ext_t)
        w_h = max(1, hold_end - ent_t)
        w_60 = max(1, min(env.T, ent_t + 60) - ent_t)

        base_t = np.asarray(elig_base[ts], bool) & np.asarray(ht[ent_t], bool) & np.isfinite(ao[ent_t]) & (np.asarray(ao[ent_t]) > 0)
        fh_t = np.asarray(fh_cnt[ts], np.float64)
        pm_t = np.asarray(pm_p[ts], np.float64)
        pjs = np.flatnonzero(base_t & ((fh_t >= 20.0) | (pm_t >= 1.0)))
        if not len(pjs):
            continue

        our_hm = float(cm.compute_forward_mfe_vx(ent_t, ts, np.array([our_j]), ht, ao, ah, ac_ff, amt_y, a20, env.T, horizons=(w_h,))[f"mfe{w_h}"][0])
        m_h = cm.compute_forward_mfe_vx(ent_t, ts, pjs, ht, ao, ah, ac_ff, amt_y, a20, env.T, horizons=(w_h, w_60))
        mh_arr = m_h[f"mfe{w_h}"]
        m60_arr = m_h[f"mfe{w_60}"]
        mh_fin = mh_arr[np.isfinite(mh_arr)]
        m60_fin = m60_arr[np.isfinite(m60_arr)]
        if len(mh_fin):
            top1_h = float(np.max(mh_fin))
            hold_gaps.append(top1_h - our_hm)
            pctiles.append(float(np.mean(mh_fin <= our_hm) * 100.0))
            if int(pjs[int(np.argmax(mh_arr))]) == our_j:
                cap_cnt += 1
        if len(m60_fin):
            d60_gaps.append(float(np.max(m60_fin)) - float(r.mfe_h_60))

    return {
        "n": int(len(trades_df)),
        "med_hold_gap_pp": round(float(np.median(hold_gaps)), 2) if hold_gaps else None,
        "mean_hold_gap_pp": round(float(np.mean(hold_gaps)), 2) if hold_gaps else None,
        "med_hold_pctile": round(float(np.median(pctiles)), 2) if pctiles else None,
        "med_60d_gap_pp": round(float(np.median(d60_gaps)), 2) if d60_gaps else None,
        "captured_cnt": int(cap_cnt),
    }
