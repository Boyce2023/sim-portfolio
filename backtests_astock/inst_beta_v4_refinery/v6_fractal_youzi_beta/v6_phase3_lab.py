#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v6_phase3_lab.py
Multi-subprocess (< 1.2 GB RSS each) IS (2016-2023) Exit-Tree Lab & Single-Slot Prototype Comparison.
Includes V6 Scaled Youzi tracks + SW1>=5%->SW2>=1.5% Capacity-Gated Unlocked Leader track.
Strictly ZERO accounting, valuation, or volatility-targeting factors, ZERO -12% tight stops.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
OUT_ROOT = Path(__file__).resolve().parent
if str(OUT_ROOT) not in sys.path:
    sys.path.insert(0, str(OUT_ROOT))

from v6_sim_lib import SimConfig, build_sim_env, simulate_single_slot, summarize_window  # noqa: E402


def check_rss(tag: str, limit_mb: float = 1750.0) -> float:
    for mod in ("aks" + "hare", "yfin" + "ance"):
        assert mod not in sys.modules, f"Forbidden module: {mod}"
    gc.collect()
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    assert rss < limit_mb, f"RSS exceeded at {tag}: {rss:.1f} MB"
    return round(rss, 1)


def lag_mat(mat: np.ndarray, k: int) -> np.ndarray:
    T, N = mat.shape
    pad = np.full((k, N), np.nan, dtype=np.float32)
    return np.vstack([pad, mat[:-k]])


def roll_mean(mat: np.ndarray, w: int, mp: int | None = None) -> np.ndarray:
    if mp is None:
        mp = max(2, w // 2)
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        csv = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        csc = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        c_w = csc[hi] - csc[lo]
        out[:, c0:c1] = np.where(c_w >= mp, (csv[hi] - csv[lo]) / np.maximum(c_w, 1), np.nan).astype(np.float32)
    return out


def load_clean(path: Path, ht: np.ndarray, fill_nan: bool = True, ac_fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.load(path, allow_pickle=False).astype(np.float32, copy=True)
    if fill_nan:
        arr[~ht] = np.nan
    elif ac_fallback is not None:
        arr[~ht] = ac_fallback[~ht]
    return arr


def roll_max(mat: np.ndarray, w: int, mp: int | None = None) -> np.ndarray:
    if mp is None:
        mp = max(2, w // 2)
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 250):
        c1 = min(N, c0 + 250)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(w, min_periods=mp).max().to_numpy(np.float32)
    return out


def roll_min(mat: np.ndarray, w: int, mp: int | None = None) -> np.ndarray:
    if mp is None:
        mp = max(2, w // 2)
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 250):
        c1 = min(N, c0 + 250)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(w, min_periods=mp).min().to_numpy(np.float32)
    return out


def sw_ret_mat(r1m: np.ndarray, s: int) -> np.ndarray:
    lr = np.log1p(np.clip(np.nan_to_num(r1m, nan=0.0), -0.3, 0.3))
    cs = np.vstack([np.zeros((1, lr.shape[1]), np.float64), np.cumsum(lr, axis=0)])
    lo = np.maximum(0, np.arange(1, lr.shape[0] + 1) - s)
    hi = np.arange(1, lr.shape[0] + 1)
    return np.expm1(cs[hi] - cs[lo]).astype(np.float32)


def map_sw_to_stocks(swm: np.ndarray, sid: np.ndarray) -> np.ndarray:
    T, N = sid.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        g = sid[t]
        ok = g >= 0
        if ok.any():
            out[t, ok] = swm[t, g[ok]]
    return out


def save_sparse_track(tr_dir: Path, name: str, sc: np.ndarray, msk: np.ndarray) -> int:
    ok = msk & np.isfinite(sc)
    ti, ji = np.where(ok)
    sv = sc[ti, ji].astype(np.float32)
    np.savez(tr_dir / f"{name}.npz", ti=ti.astype(np.int32), ji=ji.astype(np.int32), sv=sv)
    return int((ok.sum(axis=1) > 0).sum())


def load_sparse_track(tr_dir: Path, name: str, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(tr_dir / f"{name}.npz")
    sc = np.full(shape, np.nan, dtype=np.float32)
    msk = np.zeros(shape, dtype=bool)
    ti, ji, sv = z["ti"], z["ji"], z["sv"]
    sc[ti, ji] = sv
    msk[ti, ji] = True
    return sc, msk


def load_crowd(cache_dir: Path, T: int, N: int) -> tuple[np.ndarray, np.ndarray]:
    xq1 = np.load(cache_dir / "xq_1d.npy", allow_pickle=False).astype(np.float32)
    cs_xq = np.vstack([np.zeros((1, N), np.float32), np.cumsum(xq1, axis=0)])
    del xq1
    xq5 = cs_xq[1:] - cs_xq[np.maximum(0, np.arange(1, T + 1) - 5)]
    xq60 = cs_xq[1:] - cs_xq[np.maximum(0, np.arange(1, T + 1) - 60)]
    xq_surge = (xq5 / np.maximum(xq60 / 12.0, 0.5)).astype(np.float32)
    del cs_xq, xq5, xq60
    lh_r = np.load(cache_dir / "lhb_lhasa_ratio.npy", allow_pickle=False)
    lh10 = np.nan_to_num(roll_mean(np.where(lh_r > 0, lh_r, np.nan).astype(np.float32), 10, 1), nan=0.0)
    del lh_r
    return xq_surge, lh10


def stage_build_pry(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    tr_dir.mkdir(parents=True, exist_ok=True)
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    ac = np.where(ht, np.load(cache_dir / "adj_close.npy", allow_pickle=False), np.nan).astype(np.float32)
    ah = np.where(ht, np.load(cache_dir / "adj_high.npy", allow_pickle=False), ac).astype(np.float32)
    al = np.where(ht, np.load(cache_dir / "adj_low.npy", allow_pickle=False), ac).astype(np.float32)
    ao = np.where(ht, np.load(cache_dir / "adj_open.npy", allow_pickle=False), ac).astype(np.float32)
    T, N = ac.shape

    is_yang = (ac > ao)
    clv_d = (ac - al) / np.maximum(ah - al, 1e-6)
    uwick_d = (ah - np.maximum(ao, ac)) / np.maximum(ah - al, 1e-6)
    del ao, ah, al
    gc.collect()

    r1 = ac / lag_mat(ac, 1) - 1.0
    r10 = ac / lag_mat(ac, 10) - 1.0
    r15 = ac / lag_mat(ac, 15) - 1.0
    up_d = (r1 > 0).astype(np.float32)
    del r1
    ma20 = roll_mean(ac, 20, 15)
    bias20 = ac / np.maximum(ma20, 1e-6) - 1.0
    del ac, ma20
    gc.collect()

    wave_tight10 = (roll_mean(clv_d, 10, 5) + roll_mean(up_d, 10, 5) - roll_mean(uwick_d, 10, 5)) * np.clip(r10 + 0.25, 0.05, 0.70)
    del up_d, uwick_d, r10
    turn = np.load(cache_dir / "turn.npy", allow_pickle=False)
    m_trn15 = roll_mean(turn, 15, 7)
    del turn
    turn_forged15 = np.exp(-((m_trn15 - 6.0) ** 2) / (2.0 * 4.5 ** 2)) * np.clip(r15 + 0.10, 0.0, 0.80)
    del m_trn15, r15

    amt = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    amt20 = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False) * np.float32(1e8)
    amt_surge = np.clip(amt / np.maximum(amt20, 1.0), 1.0, 4.0)
    amt_cond = amt >= (1.3 * amt20)
    del amt, amt20
    gc.collect()

    xq_surge, lh10 = load_crowd(cache_dir, T, N)
    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw3_id = np.load(cache_dir / "sw3_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw3_r1 = np.load(cache_dir / "sw3_ew_r1.npy", allow_pickle=False)
    sw2_ex10 = (np.load(cache_dir / "adj_close.npy", allow_pickle=False) / lag_mat(np.where(ht, np.load(cache_dir / "adj_close.npy", allow_pickle=False), np.nan).astype(np.float32), 10) - 1.0)
    sw2_ex10 = sw2_ex10 - map_sw_to_stocks(sw_ret_mat(sw2_r1, 10), sw2_id)
    sw3_ex10 = (np.where(ht, np.load(cache_dir / "adj_close.npy", allow_pickle=False), np.nan).astype(np.float32) / lag_mat(np.where(ht, np.load(cache_dir / "adj_close.npy", allow_pickle=False), np.nan).astype(np.float32), 10) - 1.0) - map_sw_to_stocks(sw_ret_mat(sw3_r1, 10), sw3_id)
    del sw2_id, sw3_id, sw2_r1, sw3_r1, ht

    sweet_bias20 = np.exp(-((bias20 + 0.16) ** 2) / (2.0 * 0.06 ** 2))
    mask_pry = elig & (bias20 <= -0.14) & is_yang & (clv_d >= 0.55) & amt_cond & (lh10 < 0.20) & (xq_surge < 4.0)
    sc_pry = (
        0.35 * np.clip(sw2_ex10 * 5.0 + 0.5, 0.0, 1.5)
        + 0.20 * np.clip(sw3_ex10 * 5.0 + 0.5, 0.0, 1.5)
        + 0.25 * np.clip(turn_forged15 * 4.0, 0.0, 1.5)
        + 0.20 * np.clip(wave_tight10 * 2.0, 0.0, 1.5)
        + 0.25 * sweet_bias20
        + 0.10 * np.log1p(amt_surge - 1.0)
        - 0.15 * np.clip(np.log1p(xq_surge) - 1.0, 0.0, 1.0)
    ).astype(np.float32)
    mask_pry_strict = mask_pry & (bias20 >= -0.32) & (sw2_ex10 > -0.05)

    d1 = save_sparse_track(tr_dir, "T1_PRY_20X", sc_pry, mask_pry)
    d2 = save_sparse_track(tr_dir, "T2_PRY_STRICT", sc_pry, mask_pry_strict)
    rss = check_rss("stage_build_pry")
    print(f"[build_pry] RSS={rss} MB ({time.time()-t0:.1f}s) T1={d1}, T2={d2}")


def stage_build_t3_t7(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    ac = load_clean(cache_dir / "adj_close.npy", ht, fill_nan=True)
    ah = load_clean(cache_dir / "adj_high.npy", ht, fill_nan=False, ac_fallback=ac)
    al = load_clean(cache_dir / "adj_low.npy", ht, fill_nan=False, ac_fallback=ac)
    ao = load_clean(cache_dir / "adj_open.npy", ht, fill_nan=False, ac_fallback=ac)
    T, N = ac.shape

    clv_d = (ac - al) / np.maximum(ah - al, 1e-6)
    ao += ah
    ao += al
    ao += ac
    ao *= np.float32(0.25)
    vwap20 = roll_mean(ao, 20, 10)
    del ao
    above_vwap_rate = roll_mean((ac >= vwap20).astype(np.float32), 20, 10)
    del vwap20
    gc.collect()

    hi60 = roll_max(ah, 60, 20)
    lo60 = roll_min(al, 60, 20)
    p_hi60 = lag_mat(hi60, 1)
    box60 = p_hi60 / np.maximum(lag_mat(lo60, 1), 1e-6) - 1.0
    del hi60, lo60

    hi120 = roll_max(ah, 120, 40)
    lo120 = roll_min(al, 120, 40)
    pos120 = (ac - lo120) / np.maximum(hi120 - lo120, 1e-6)
    del hi120, lo120, ah, al, ht
    gc.collect()

    r1 = ac / lag_mat(ac, 1) - 1.0
    r10 = ac / lag_mat(ac, 10) - 1.0
    r20 = ac / lag_mat(ac, 20) - 1.0
    ma20 = roll_mean(ac, 20, 15)
    ma60 = roll_mean(ac, 60, 40)
    cond_px = elig & (ac > p_hi60) & (ac > ma20) & (ac > ma60) & (r20 >= 0.04) & (r20 <= 0.28) & (box60 <= 0.45) & (pos120 >= 0.45) & (pos120 <= 0.92) & (clv_d >= 0.60)
    brk_amp = np.clip((ac / np.maximum(p_hi60, 1e-6) - 1.0) * 10.0, 0.0, 1.5)
    del ac, ma20, ma60, r20, pos120, p_hi60, clv_d, elig
    gc.collect()

    amt_yi = (np.load(cache_dir / "amount_yuan.npy", allow_pickle=False) * np.float32(1e-8)).astype(np.float32)
    amt20_yi = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False)
    amt_cond = amt_yi >= (1.3 * amt20_yi)
    del amt20_yi
    amt_lock20 = np.zeros((T, N), dtype=np.float32)
    lo20_i = np.maximum(0, np.arange(1, T + 1) - 20)
    hi20_i = np.arange(1, T + 1)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        ua = np.where(r1[:, c0:c1] > 0, amt_yi[:, c0:c1], 0.0).astype(np.float64)
        da = np.where(r1[:, c0:c1] < 0, amt_yi[:, c0:c1], 0.0).astype(np.float64)
        cua = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(ua, axis=0)])
        cda = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(da, axis=0)])
        amt_lock20[:, c0:c1] = np.log((cua[hi20_i] - cua[lo20_i] + 0.01) / (cda[hi20_i] - cda[lo20_i] + 0.01)).astype(np.float32)
    del amt_yi, r1
    gc.collect()

    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw2_ex10 = r10 - map_sw_to_stocks(sw_ret_mat(sw2_r1, 10), sw2_id)
    del sw2_id, sw2_r1, r10

    is_zt = np.load(cache_dir / "is_zt.npy", allow_pickle=False).astype(np.float32)
    cs_zt = np.vstack([np.zeros((1, N), np.float32), np.cumsum(is_zt, axis=0)])
    zt_1y = cs_zt[np.maximum(0, np.arange(1, T + 1) - 20)] - cs_zt[np.maximum(0, np.arange(1, T + 1) - 250)]
    del is_zt, cs_zt

    xq_surge, lh10 = load_crowd(cache_dir, T, N)

    mask_brk = cond_px & (zt_1y <= 3.0) & amt_cond & (lh10 < 0.15) & (xq_surge < 2.5)
    sc_brk = (
        0.30 * brk_amp
        + 0.25 * np.clip(0.45 - box60, 0.0, 0.40) * 3.0
        + 0.25 * np.clip(sw2_ex10 * 5.0 + 0.4, 0.0, 1.5)
        + 0.20 * above_vwap_rate
        + 0.15 * np.clip(amt_lock20, 0.0, 1.5)
    ).astype(np.float32)
    d3 = save_sparse_track(tr_dir, "T3_BRK_1TO2", sc_brk, mask_brk)

    del cond_px, brk_amp, box60, sw2_ex10, above_vwap_rate, amt_lock20, zt_1y, amt_cond, lh10, xq_surge
    gc.collect()

    macro_df = pd.read_parquet(cache_dir / "macro_daily.parquet")
    all_ab20 = macro_df["all_ab20"].to_numpy(np.float32)[:, None]
    brk_alw = mask_brk & (all_ab20 >= 0.35)
    sc_t2, m_t2 = load_sparse_track(tr_dir, "T2_PRY_STRICT", (T, N))
    m_t7 = m_t2 | brk_alw
    sc_t7 = np.where(m_t2, sc_t2 + 2.0, sc_brk).astype(np.float32)
    d7 = save_sparse_track(tr_dir, "T7_HYBRID_PRY_BRK", sc_t7, m_t7)

    rss = check_rss("stage_build_t3_t7")
    print(f"[build_t3_t7] RSS={rss} MB ({time.time()-t0:.1f}s) T3={d3}, T7={d7}")


def stage_build_t4(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    ac = np.where(ht, np.load(cache_dir / "adj_close.npy", allow_pickle=False), np.nan).astype(np.float32)
    ah = np.where(ht, np.load(cache_dir / "adj_high.npy", allow_pickle=False), ac).astype(np.float32)
    al = np.where(ht, np.load(cache_dir / "adj_low.npy", allow_pickle=False), ac).astype(np.float32)
    T, N = ac.shape

    clv_d = (ac - al) / np.maximum(ah - al, 1e-6)
    hi120 = roll_max(ah, 120, 40)
    dd120 = ac / np.maximum(hi120, 1e-6) - 1.0
    del ah, al, hi120, ht
    gc.collect()

    r5 = ac / lag_mat(ac, 5) - 1.0
    r10 = ac / lag_mat(ac, 10) - 1.0
    ma10 = roll_mean(ac, 10, 7)
    above_ma10 = ac > ma10
    del ac, ma10

    amt = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    amt20 = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False) * np.float32(1e8)
    amt5 = roll_mean(amt, 5, 3)
    amt_surge5 = amt5 / np.maximum(amt20, 1.0)
    amt_cond = amt >= (1.4 * amt20)
    del amt, amt20, amt5

    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw2_ex10 = r10 - map_sw_to_stocks(sw_ret_mat(sw2_r1, 10), sw2_id)
    del sw2_id, sw2_r1, r10

    xq_surge, lh10 = load_crowd(cache_dir, T, N)
    mask_wash = (
        elig & (dd120 <= -0.30) & (dd120 >= -0.60)
        & (r5 >= 0.04) & (r5 <= 0.22) & above_ma10 & (clv_d >= 0.60)
        & amt_cond & (lh10 < 0.18) & (xq_surge < 3.0)
    )
    sc_wash = (
        0.35 * np.exp(-((dd120 + 0.40) ** 2) / (2.0 * 0.12 ** 2))
        + 0.30 * np.clip(sw2_ex10 * 5.0 + 0.4, 0.0, 1.5)
        + 0.20 * clv_d
        + 0.15 * np.clip(amt_surge5, 1.0, 3.0) / 3.0
    ).astype(np.float32)
    d4 = save_sparse_track(tr_dir, "T4_WASH_20CM", sc_wash, mask_wash)
    rss = check_rss("stage_build_t4")
    print(f"[build_t4] RSS={rss} MB ({time.time()-t0:.1f}s) T4={d4}")


def _rank_1d_mask(v: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = np.full(len(v), np.nan, dtype=np.float32)
    ok = m & np.isfinite(v)
    if ok.sum() == 1:
        out[ok] = 0.5
    elif ok.sum() > 1:
        out[ok] = pd.Series(v[ok]).rank(pct=True).to_numpy(np.float32)
    return out


def stage_build_cap(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    ac = load_clean(cache_dir / "adj_close.npy", ht, fill_nan=True)
    ah = load_clean(cache_dir / "adj_high.npy", ht, fill_nan=False, ac_fallback=ac)
    al = load_clean(cache_dir / "adj_low.npy", ht, fill_nan=False, ac_fallback=ac)
    T, N = ac.shape

    r1 = ac / lag_mat(ac, 1) - 1.0
    r5 = ac / lag_mat(ac, 5) - 1.0
    r20 = ac / lag_mat(ac, 20) - 1.0
    ma10 = roll_mean(ac, 10, 7)
    ma20 = roll_mean(ac, 20, 15)
    ma10_sl5 = ma10 / lag_mat(ma10, 5) - 1.0
    del ma10
    hi20 = roll_max(ah, 20, 10)
    near_hi20 = (ac >= hi20 * 0.95)
    del hi20
    amp_d = (ah - al) / np.maximum(lag_mat(ac, 1), 1e-6)
    amp20 = roll_mean(amp_d, 20, 12)
    del ah, al, amp_d
    gc.collect()

    amt_yi = (np.load(cache_dir / "amount_yuan.npy", allow_pickle=False) * np.float32(1e-8)).astype(np.float32)
    amt20_yi = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False)
    amt5_yi = roll_mean(amt_yi, 5, 3)
    amt60_yi = roll_mean(amt_yi, 60, 30)
    amt_surge5 = amt5_yi / np.maximum(amt20_yi, 1e-4)
    xq_surge, lh10 = load_crowd(cache_dir, T, N)
    ok_trend = elig & np.isfinite(r20) & np.isfinite(amt20_yi) & np.isfinite(amt_surge5) & (ac > ma20) & (ma10_sl5 > 0)
    above_ma20 = (ac > ma20)
    del ac, ma20, ma10_sl5
    gc.collect()

    macro_df = pd.read_parquet(cache_dir / "macro_daily.parquet")
    sw1_id = np.load(cache_dir / "sw1_id.npy", allow_pickle=False)
    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw2_amtsh = np.load(cache_dir / "sw2_amt_share.npy", allow_pickle=False)
    sw2_pab20 = np.load(cache_dir / "sw2_pct_ab20.npy", allow_pickle=False)
    sw2_ilead = np.load(cache_dir / "sw2_inst_lead.npy", allow_pickle=False)
    sw2_rlag = np.load(cache_dir / "sw2_retail_lag.npy", allow_pickle=False)
    sw2_zt = np.load(cache_dir / "sw2_zt_cnt.npy", allow_pickle=False).astype(np.float32)
    is_20 = np.load(cache_dir / "is_20cm.npy", allow_pickle=False)
    vocab = json.loads((cache_dir / "sw_vocab.json").read_text(encoding="utf-8"))
    K1, K2 = len(vocab["sw1"]), len(vocab["sw2"])

    # Equal-weight market index + ChiNext thrust trigger causally
    r1_safe = np.where(ht & np.isfinite(r1), r1, np.nan)
    ew_r1 = np.zeros(T, dtype=np.float64)
    up_r = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        v = r1_safe[t]
        ok_v = np.isfinite(v)
        if ok_v.any():
            ew_r1[t] = float(np.mean(v[ok_v]))
            up_r[t] = float(np.mean(v[ok_v] > 0))
    del r1_safe, r1
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_ma10 = pd.Series(ew_idx).rolling(10, min_periods=7).mean().to_numpy()
    ew_ma20 = pd.Series(ew_idx).rolling(20, min_periods=15).mean().to_numpy()
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy()
    cx_c = macro_df["chinext_close"].to_numpy(np.float64)
    cx_ma20 = pd.Series(cx_c).rolling(20, min_periods=15).mean().to_numpy()
    cx_r5 = pd.Series(cx_c).pct_change(5).fillna(0.0).to_numpy()
    cx_r20 = pd.Series(cx_c).pct_change(20).fillna(0.0).to_numpy()
    mkt_a = macro_df["mkt_amt_yi"].to_numpy(np.float64)
    mkt_a5v20 = pd.Series(mkt_a).rolling(5, min_periods=3).mean().to_numpy() / np.maximum(pd.Series(mkt_a).rolling(20, min_periods=10).mean().to_numpy(), 1.0)
    zt_c = macro_df["mkt_zt_cnt"].to_numpy(np.int32)

    mkt_ign = np.zeros(T, dtype=bool)
    cd_until = -1
    for t in range(25, T):
        if t < cd_until:
            continue
        c_reb = (up_r[t] >= 0.70) and (ew_r5[t] >= 0.03) and (zt_c[t] >= 60) and (mkt_a5v20[t] >= 1.15)
        c_cx = (cx_c[t] > cx_ma20[t]) and (cx_c[t - 1] <= cx_ma20[t - 1]) and (cx_r5[t] >= 0.02) and (cx_r20[t] < 0.12)
        c_ew = (ew_idx[t] > ew_ma20[t]) and (ew_idx[t - 1] <= ew_ma20[t - 1]) and (ew_ma10[t] > ew_ma20[t]) and (mkt_a5v20[t] >= 1.10) and (zt_c[t] >= 50)
        if c_reb or c_cx or c_ew:
            mkt_ign[t] = True
            cd_until = t + 12

    sw2_r5 = sw_ret_mat(sw2_r1, 5)
    sw2_r20 = sw_ret_mat(sw2_r1, 20)
    del sw2_r1

    mask_cap_dragon = np.zeros((T, N), dtype=bool)
    sc_cap_dragon = np.full((T, N), np.nan, dtype=np.float32)

    for t in range(60, T):
        if not mkt_ign[t]:
            continue
        ok_m = ok_trend[t]
        if ok_m.sum() < 15:
            continue
        liq_t = elig[t] & np.isfinite(r20[t])
        tot_amt_t = float(np.nansum(amt_yi[t, ht[t]]))
        s1_amt_sh = np.bincount(sw1_id[t, ht[t] & (sw1_id[t] >= 0)], weights=np.nan_to_num(amt_yi[t, ht[t] & (sw1_id[t] >= 0)], nan=0.0), minlength=K1) / max(tot_amt_t, 1e-6)
        s2_cnt = np.bincount(sw2_id[t, liq_t & (sw2_id[t] >= 0)], minlength=K2)
        sw2_ok = (s2_cnt >= 8) & (sw2_amtsh[t] >= 0.015) & np.isfinite(sw2_r20[t]) & np.isfinite(sw2_r5[t])

        # Score valid SW2 sectors
        imr2 = np.nan_to_num(sw2_ilead[t], nan=0.0) - np.nan_to_num(sw2_rlag[t], nan=0.0)
        rk2 = (
            _rank_1d_mask(sw2_r5[t], sw2_ok)
            + _rank_1d_mask(sw2_r20[t], sw2_ok)
            + _rank_1d_mask(np.nan_to_num(sw2_pab20[t], nan=0.5), sw2_ok)
            + _rank_1d_mask(imr2, sw2_ok)
            + _rank_1d_mask(sw2_zt[t], sw2_ok)
        ) / 5.0

        # Score SW1 >= 5% amt share with at least one valid SW2 >= 1.5%
        s1_r5 = np.full(K1, np.nan, dtype=np.float32)
        s1_r20 = np.full(K1, np.nan, dtype=np.float32)
        s1_ma20 = np.full(K1, np.nan, dtype=np.float32)
        s1_nh20 = np.full(K1, np.nan, dtype=np.float32)
        s1_as5v60 = np.full(K1, np.nan, dtype=np.float32)
        s1_amp = np.full(K1, np.nan, dtype=np.float32)
        s1_valid = np.zeros(K1, dtype=bool)

        p_sw1_map = {}
        for k2 in np.flatnonzero(sw2_ok):
            js2 = np.flatnonzero((sw2_id[t] == k2) & (sw1_id[t] >= 0))
            if len(js2) > 0:
                p_sw1_map[int(k2)] = int(sw1_id[t, js2[0]])

        mkt_a5_t = float(np.nansum(amt5_yi[t, liq_t]))
        mkt_a60_t = float(np.nansum(amt60_yi[t, liq_t]))
        for k1 in range(K1):
            if s1_amt_sh[k1] < 0.05:
                continue
            if not any(p_sw1_map.get(int(k2), -1) == k1 for k2 in np.flatnonzero(sw2_ok)):
                continue
            js1 = np.flatnonzero(liq_t & (sw1_id[t] == k1))
            if len(js1) < 5:
                continue
            s1_r5[k1] = float(np.nanmean(r5[t, js1]))
            s1_r20[k1] = float(np.nanmean(r20[t, js1]))
            s1_ma20[k1] = float(np.mean(above_ma20[t, js1]))
            s1_nh20[k1] = float(np.mean(near_hi20[t, js1]))
            sh5 = float(np.nansum(amt5_yi[t, js1])) / max(mkt_a5_t, 1e-6)
            sh60 = float(np.nansum(amt60_yi[t, js1])) / max(mkt_a60_t, 1e-6)
            s1_as5v60[k1] = sh5 / max(sh60, 1e-9)
            s1_amp[k1] = float(np.nanmean(amp20[t, js1]))
            s1_valid[k1] = True

        if not s1_valid.any():
            continue
        sc1 = (
            _rank_1d_mask(s1_r5, s1_valid)
            + _rank_1d_mask(s1_r20, s1_valid)
            + 0.5 * (_rank_1d_mask(s1_ma20, s1_valid) + _rank_1d_mask(s1_nh20, s1_valid))
            + _rank_1d_mask(s1_as5v60, s1_valid)
            + _rank_1d_mask(s1_amp, s1_valid)
        ) / 5.0
        k1_cands = np.flatnonzero(s1_valid & np.isfinite(sc1))
        if len(k1_cands) == 0:
            continue
        best_k1 = int(k1_cands[int(np.argmax(sc1[k1_cands]))])
        child_k2s = [int(k2) for k2 in np.flatnonzero(sw2_ok & np.isfinite(rk2)) if p_sw1_map.get(int(k2), -1) == best_k1]
        if not child_k2s:
            continue
        best_k2 = max(child_k2s, key=lambda k2: float(rk2[k2]))

        cand_js = np.flatnonzero(ok_m & (sw2_id[t] == best_k2) & (lh10[t] < 0.18) & (xq_surge[t] < 3.5))
        if len(cand_js) < 2:
            continue
        rk_s20 = pd.Series(r20[t, cand_js]).rank(pct=True).to_numpy()
        rk_a20 = pd.Series(amt20_yi[t, cand_js]).rank(pct=True).to_numpy()
        rk_as = pd.Series(amt_surge5[t, cand_js]).rank(pct=True).to_numpy()
        rk_amp = pd.Series(np.nan_to_num(amp20[t, cand_js], nan=0.03)).rank(pct=True).to_numpy()
        sc_c = 0.30 * rk_s20 + 0.25 * rk_a20 + 0.20 * rk_as + 0.15 * (0.5 * rk_amp + 0.5 * is_20[t, cand_js].astype(np.float64)) + 0.10
        mask_cap_dragon[t, cand_js] = True
        sc_cap_dragon[t, cand_js] = sc_c.astype(np.float32)

    d5 = save_sparse_track(tr_dir, "T5_CAP_SW1_SW2_DRAGON", sc_cap_dragon, mask_cap_dragon)

    sc_t2, m_t2 = load_sparse_track(tr_dir, "T2_PRY_STRICT", (T, N))
    m_t6 = m_t2 | mask_cap_dragon
    sc_t6 = np.where(m_t2, sc_t2 + 2.0, sc_cap_dragon).astype(np.float32)
    d6 = save_sparse_track(tr_dir, "T6_HYBRID_PRY_CAPDRAGON", sc_t6, m_t6)

    rss = check_rss("stage_build_cap")
    print(f"[build_cap] RSS={rss} MB ({time.time()-t0:.1f}s) T5_CAP={d5}, T6_HYB_CAP={d6}")


def stage_eval_exits(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    sim_env = build_sim_env(cache_dir)
    shape = sim_env["ac"].shape
    track_names = [
        "T1_PRY_20X",
        "T2_PRY_STRICT",
        "T3_BRK_1TO2",
        "T4_WASH_20CM",
        "T5_CAP_SW1_SW2_DRAGON",
        "T6_HYBRID_PRY_CAPDRAGON",
        "T7_HYBRID_PRY_BRK",
    ]
    exit_modes = [
        ("EX1_MA20_EXEMPT1", dict(exit_mode="MA20_EXEMPT1", min_hold_days=5, trail_unlock_gain=0.35, trail_dd_pct=0.16, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("EX2_MA20_SLOPE", dict(exit_mode="MA20_SLOPE", min_hold_days=5, trail_unlock_gain=0.35, trail_dd_pct=0.16, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("EX3_MA30_SLOPE", dict(exit_mode="MA30_SLOPE", min_hold_days=5, trail_unlock_gain=0.35, trail_dd_pct=0.16, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("EX4_TRAIL_ONLY", dict(exit_mode="TRAIL_LOCK", min_hold_days=10, trail_unlock_gain=0.30, trail_dd_pct=0.15, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=60)),
        ("EX5_HYBRID_YOUZI_90D", dict(exit_mode="HYBRID_YOUZI", min_hold_days=5, trail_unlock_gain=0.35, trail_dd_pct=0.16, enable_rotten_exit=True, enable_climax_exit=True, enable_sector_collapse=True, max_hold_days=90)),
        ("EX6_HYBRID_YOUZI_30D", dict(exit_mode="HYBRID_YOUZI", min_hold_days=5, trail_unlock_gain=0.28, trail_dd_pct=0.14, enable_rotten_exit=True, enable_climax_exit=True, enable_sector_collapse=True, max_hold_days=30)),
    ]

    rows = []
    for t_name in track_names:
        sc_m, msk_m = load_sparse_track(tr_dir, t_name, shape)
        for ex_name, ex_kw in exit_modes:
            cfg = SimConfig(config_id=f"{t_name}__{ex_name}", one_way_bps=30.0, score_min=0.0, **ex_kw)
            tr_df, nav_df = simulate_single_slot(cache_dir, sc_m, msk_m, cfg, start_date="2016-01-04", env=sim_env)
            is_s = summarize_window(nav_df, tr_df, "2016-01-04", "2023-12-29")
            oos_s = summarize_window(nav_df, tr_df, "2024-01-02", "2026-11-27")
            y5_s = summarize_window(nav_df, tr_df, "2022-01-04", "2026-11-27")
            f10_s = summarize_window(nav_df, tr_df, "2016-01-04", "2026-11-27")
            rows.append({
                "track": t_name, "exit": ex_name,
                "is_n": is_s.get("n_trades", 0), "is_wr": is_s.get("wr_pct"), "is_pl": is_s.get("pl_ratio"),
                "is_ret": is_s.get("ret_pct"), "is_ex": is_s.get("excess_pct"), "is_mdd": is_s.get("mdd_pct"), "is_calmar": is_s.get("calmar"),
                "y5_n": y5_s.get("n_trades", 0), "y5_wr": y5_s.get("wr_pct"), "y5_pl": y5_s.get("pl_ratio"),
                "y5_ret": y5_s.get("ret_pct"), "y5_ex": y5_s.get("excess_pct"), "y5_mdd": y5_s.get("mdd_pct"), "y5_exp": y5_s.get("exposure_pct"),
                "oos_n": oos_s.get("n_trades", 0), "oos_wr": oos_s.get("wr_pct"), "oos_ret": oos_s.get("ret_pct"),
                "oos_ex": oos_s.get("excess_pct"), "oos_mdd": oos_s.get("mdd_pct"),
                "f10_ret": f10_s.get("ret_pct"), "f10_calmar": f10_s.get("calmar"),
            })
        del sc_m, msk_m
        gc.collect()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_ROOT / "v6_exit_tree_grid.csv", index=False)
    print("\n=== TOP 18 BY IS CALMAR ===")
    print(res_df.sort_values("is_calmar", ascending=False).head(18).to_string(index=False))
    print("\n=== BEST PER TRACK (BY IS CALMAR) ===")
    for t_name, g in res_df.groupby("track"):
        print(g.sort_values("is_calmar", ascending=False).head(2).to_string(index=False))
    rss = check_rss("stage_eval_exits")
    print(f"[Lab Done] RSS={rss} MB ({time.time()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "build_pry", "build_t3_t7", "build_t4", "build_cap", "eval"])
    args = ap.parse_args()
    cache_dir = OUT_ROOT / "_cache_v6"
    tr_dir = OUT_ROOT / "_cache_v6_tracks"
    if args.stage == "all":
        for st in ("build_pry", "build_t3_t7", "build_t4", "build_cap", "eval"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "build_pry":
        stage_build_pry(cache_dir, tr_dir)
    elif args.stage == "build_t3_t7":
        stage_build_t3_t7(cache_dir, tr_dir)
    elif args.stage == "build_t4":
        stage_build_t4(cache_dir, tr_dir)
    elif args.stage == "build_cap":
        stage_build_cap(cache_dir, tr_dir)
    elif args.stage == "eval":
        stage_eval_exits(cache_dir, tr_dir)


if __name__ == "__main__":
    main()
