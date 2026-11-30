#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v6_phase3b_is_ablation.py
Strictly In-Sample (2016-01-04 to 2023-12-29) ablation lab testing:
1. T2_PRY_STRICT + PRY_ADAPT scaled pry exit & strictness variants
2. T5_CAP_SW1_SW2_DRAGON (SW1>=5% -> SW2>=1.5%) + macro regime & anti-chase V6 factors
3. Proto A (60d Brk) and Proto C (First Dip) WITH SW1>=5% -> SW2>=1.5% capacity gate
4. Combined Complementary Regime Engine (Bull/Healthy -> Capacity Dragon, Panic/Oversold -> Scaled 20x Pry)
Strictly ZERO OOS tuning, ZERO accounting/valuation/low-volatility items, RSS < 1.7 GB.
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
from v6_phase3_lab import (  # noqa: E402
    _rank_1d_mask,
    check_rss,
    lag_mat,
    load_clean,
    load_crowd,
    load_sparse_track,
    map_sw_to_stocks,
    roll_max,
    roll_mean,
    roll_min,
    save_sparse_track,
    sw_ret_mat,
)


def stage_build_variants(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    tr_dir.mkdir(parents=True, exist_ok=True)
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    ac = load_clean(cache_dir / "adj_close.npy", ht, fill_nan=True)
    ah = load_clean(cache_dir / "adj_high.npy", ht, fill_nan=False, ac_fallback=ac)
    al = load_clean(cache_dir / "adj_low.npy", ht, fill_nan=False, ac_fallback=ac)
    ao = load_clean(cache_dir / "adj_open.npy", ht, fill_nan=False, ac_fallback=ac)
    T, N = ac.shape

    clv_d = (ac - al) / np.maximum(ah - al, 1e-6)
    uwick_d = (ah - np.maximum(ao, ac)) / np.maximum(ah - al, 1e-6)
    clean_wave20 = roll_mean(clv_d, 20, 10) - roll_mean(uwick_d, 20, 10)
    is_yang = (ac > ao)
    del ao, uwick_d
    hi20 = roll_max(ah, 20, 10)
    near_hi20 = (ac >= hi20 * 0.95)
    del hi20
    hi60 = roll_max(ah, 60, 20)
    lo60 = roll_min(al, 60, 20)
    p_hi60 = lag_mat(hi60, 1)
    box60 = p_hi60 / np.maximum(lag_mat(lo60, 1), 1e-6) - 1.0
    del hi60, lo60
    hi120 = roll_max(ah, 120, 40)
    lo120 = roll_min(al, 120, 40)
    pos120 = (ac - lo120) / np.maximum(hi120 - lo120, 1e-6)
    del hi120, lo120
    amp_d = (ah - al) / np.maximum(lag_mat(ac, 1), 1e-6)
    amp20 = roll_mean(amp_d, 20, 12)
    del ah, al, amp_d
    gc.collect()

    r1 = ac / lag_mat(ac, 1) - 1.0
    r5 = ac / lag_mat(ac, 5) - 1.0
    r10 = ac / lag_mat(ac, 10) - 1.0
    r20 = ac / lag_mat(ac, 20) - 1.0
    r60 = ac / lag_mat(ac, 60) - 1.0
    ma10 = roll_mean(ac, 10, 7)
    ma20 = roll_mean(ac, 20, 15)
    ma60 = roll_mean(ac, 60, 40)
    ma10_sl5 = ma10 / lag_mat(ma10, 5) - 1.0
    ma20_sl5 = ma20 / lag_mat(ma20, 5) - 1.0
    above_ma20 = (ac > ma20)
    above_ma60 = (ac > ma60)
    brk60_gt = (ac > p_hi60)
    del ac, ma10, ma20, ma60, p_hi60
    gc.collect()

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

    amt_yi = (np.load(cache_dir / "amount_yuan.npy", allow_pickle=False) * np.float32(1e-8)).astype(np.float32)
    amt20_yi = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False)
    amt5_yi = roll_mean(amt_yi, 5, 3)
    amt60_yi = roll_mean(amt_yi, 60, 30)
    amt_surge5 = amt5_yi / np.maximum(amt20_yi, 1e-4)
    xq_surge, lh10 = load_crowd(cache_dir, T, N)

    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw2_ex10 = r10 - map_sw_to_stocks(sw_ret_mat(sw2_r1, 10), sw2_id)
    del r10

    sc_t2, m_t2 = load_sparse_track(tr_dir, "T2_PRY_STRICT", (T, N))
    save_sparse_track(tr_dir, "A_PRY_STRICT_POS", sc_t2, m_t2 & (sw2_ex10 > 0.0))
    del sc_t2, m_t2
    gc.collect()

    # Build macro signals
    macro_df = pd.read_parquet(cache_dir / "macro_daily.parquet")
    all_ab20 = macro_df["all_ab20"].to_numpy(np.float64)
    all_ab60 = macro_df["all_ab60"].to_numpy(np.float64)
    c3_c = macro_df["csi300_close"].to_numpy(np.float64)
    c3_ma60 = pd.Series(c3_c).rolling(60, min_periods=40).mean().to_numpy()
    cx_c = macro_df["chinext_close"].to_numpy(np.float64)
    cx_ma20 = pd.Series(cx_c).rolling(20, min_periods=15).mean().to_numpy()
    cx_ma60 = pd.Series(cx_c).rolling(60, min_periods=40).mean().to_numpy()
    cx_r5 = pd.Series(cx_c).pct_change(5).fillna(0.0).to_numpy()
    cx_r20 = pd.Series(cx_c).pct_change(20).fillna(0.0).to_numpy()

    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_ma10 = pd.Series(ew_idx).rolling(10, min_periods=7).mean().to_numpy()
    ew_ma20 = pd.Series(ew_idx).rolling(20, min_periods=15).mean().to_numpy()
    ew_ma60 = pd.Series(ew_idx).rolling(60, min_periods=40).mean().to_numpy()
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy()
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

    # Healthy bull macro regimes (all strictly causal!)
    bull_ab60 = (all_ab60 >= 0.35) | (c3_c > c3_ma60) | (cx_c > cx_ma60)
    bull_strict = (all_ab60 >= 0.42) & ((c3_c > c3_ma60) | (ew_idx > ew_ma60))
    # Continuous healthy days: any day with strong macro trend + no ign cooldown lock
    healthy_always = (all_ab60 >= 0.45) & (all_ab20 >= 0.50)

    sw1_id = np.load(cache_dir / "sw1_id.npy", allow_pickle=False)
    sw2_amtsh = np.load(cache_dir / "sw2_amt_share.npy", allow_pickle=False)
    sw2_pab20 = np.load(cache_dir / "sw2_pct_ab20.npy", allow_pickle=False)
    sw2_ilead = np.load(cache_dir / "sw2_inst_lead.npy", allow_pickle=False)
    sw2_rlag = np.load(cache_dir / "sw2_retail_lag.npy", allow_pickle=False)
    sw2_zt = np.load(cache_dir / "sw2_zt_cnt.npy", allow_pickle=False).astype(np.float32)
    is_20 = np.load(cache_dir / "is_20cm.npy", allow_pickle=False)
    vocab = json.loads((cache_dir / "sw_vocab.json").read_text(encoding="utf-8"))
    K1, K2 = len(vocab["sw1"]), len(vocab["sw2"])
    sw2_r5 = sw_ret_mat(sw2_r1, 5)
    sw2_r20 = sw_ret_mat(sw2_r1, 20)
    del sw2_r1

    sp_bull: list[tuple[int, np.ndarray, np.ndarray]] = []
    sp_anti: list[tuple[int, np.ndarray, np.ndarray]] = []
    sp_brk: list[tuple[int, np.ndarray, np.ndarray]] = []
    sp_dip: list[tuple[int, np.ndarray, np.ndarray]] = []

    def _emit_sp(buf: list, t_idx: int, js_arr: np.ndarray, sv_arr: np.ndarray) -> None:
        buf.append((t_idx, js_arr.astype(np.int32), sv_arr.astype(np.float32)))

    def _save_sp(name: str, buf: list) -> None:
        if buf:
            ti = np.concatenate([np.full(len(j), t_i, dtype=np.int32) for t_i, j, _ in buf])
            ji = np.concatenate([j for _, j, _ in buf])
            sv = np.concatenate([s for _, _, s in buf])
        else:
            ti = np.empty(0, dtype=np.int32); ji = np.empty(0, dtype=np.int32); sv = np.empty(0, dtype=np.float32)
        np.savez(tr_dir / f"{name}.npz", ti=ti, ji=ji, sv=sv)

    for t in range(60, T):
        if not (mkt_ign[t] or bull_strict[t] or bull_ab60[t]):
            continue
        liq_t = elig[t] & np.isfinite(r20[t])
        if liq_t.sum() < 50:
            continue
        tot_amt_t = float(np.nansum(amt_yi[t, ht[t]]))
        s1_amt_sh = np.bincount(sw1_id[t, ht[t] & (sw1_id[t] >= 0)], weights=np.nan_to_num(amt_yi[t, ht[t] & (sw1_id[t] >= 0)], nan=0.0), minlength=K1) / max(tot_amt_t, 1e-6)
        s2_cnt = np.bincount(sw2_id[t, liq_t & (sw2_id[t] >= 0)], minlength=K2)
        sw2_ok = (s2_cnt >= 8) & (sw2_amtsh[t] >= 0.015) & np.isfinite(sw2_r20[t]) & np.isfinite(sw2_r5[t])

        imr2 = np.nan_to_num(sw2_ilead[t], nan=0.0) - np.nan_to_num(sw2_rlag[t], nan=0.0)
        rk2 = (
            _rank_1d_mask(sw2_r5[t], sw2_ok)
            + _rank_1d_mask(sw2_r20[t], sw2_ok)
            + _rank_1d_mask(np.nan_to_num(sw2_pab20[t], nan=0.5), sw2_ok)
            + _rank_1d_mask(imr2, sw2_ok)
            + _rank_1d_mask(sw2_zt[t], sw2_ok)
        ) / 5.0

        p_sw1_map = {}
        for k2 in np.flatnonzero(sw2_ok):
            js2 = np.flatnonzero((sw2_id[t] == k2) & (sw1_id[t] >= 0))
            if len(js2) > 0:
                p_sw1_map[int(k2)] = int(sw1_id[t, js2[0]])

        s1_r5 = np.full(K1, np.nan, dtype=np.float32); s1_r20 = np.full(K1, np.nan, dtype=np.float32)
        s1_ma20 = np.full(K1, np.nan, dtype=np.float32); s1_nh20 = np.full(K1, np.nan, dtype=np.float32)
        s1_as = np.full(K1, np.nan, dtype=np.float32); s1_amp = np.full(K1, np.nan, dtype=np.float32)
        s1_valid = np.zeros(K1, dtype=bool)
        mkt_a5_t = float(np.nansum(amt5_yi[t, liq_t])); mkt_a60_t = float(np.nansum(amt60_yi[t, liq_t]))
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
            s1_as[k1] = (float(np.nansum(amt5_yi[t, js1])) / max(mkt_a5_t, 1e-6)) / max(float(np.nansum(amt60_yi[t, js1])) / max(mkt_a60_t, 1e-6), 1e-9)
            s1_amp[k1] = float(np.nanmean(amp20[t, js1]))
            s1_valid[k1] = True
        if not s1_valid.any():
            continue
        sc1 = (_rank_1d_mask(s1_r5, s1_valid) + _rank_1d_mask(s1_r20, s1_valid) + 0.5 * (_rank_1d_mask(s1_ma20, s1_valid) + _rank_1d_mask(s1_nh20, s1_valid)) + _rank_1d_mask(s1_as, s1_valid) + _rank_1d_mask(s1_amp, s1_valid)) / 5.0
        k1_cands = np.flatnonzero(s1_valid & np.isfinite(sc1))
        if len(k1_cands) == 0:
            continue
        best_k1 = int(k1_cands[int(np.argmax(sc1[k1_cands]))])
        child_k2s = [int(k2) for k2 in np.flatnonzero(sw2_ok & np.isfinite(rk2)) if p_sw1_map.get(int(k2), -1) == best_k1]
        if not child_k2s:
            continue
        best_k2 = max(child_k2s, key=lambda k2: float(rk2[k2]))

        in_k2 = elig[t] & (sw2_id[t] == best_k2) & (lh10[t] < 0.16) & (xq_surge[t] < 3.0)

        if mkt_ign[t] and bull_ab60[t]:
            c_bull = np.flatnonzero(in_k2 & above_ma20[t] & (ma10_sl5[t] > 0) & np.isfinite(r20[t]))
            if len(c_bull) >= 2:
                sc_b = (
                    0.30 * pd.Series(r20[t, c_bull]).rank(pct=True).to_numpy()
                    + 0.25 * pd.Series(amt20_yi[t, c_bull]).rank(pct=True).to_numpy()
                    + 0.20 * pd.Series(amt_surge5[t, c_bull]).rank(pct=True).to_numpy()
                    + 0.15 * (0.5 * pd.Series(np.nan_to_num(amp20[t, c_bull], nan=0.03)).rank(pct=True).to_numpy() + 0.5 * is_20[t, c_bull])
                    + 0.10
                )
                _emit_sp(sp_bull, t, c_bull, sc_b)

        if (mkt_ign[t] and bull_ab60[t]) or bull_strict[t]:
            c_ac = np.flatnonzero(
                in_k2 & above_ma20[t] & above_ma60[t] & (ma20_sl5[t] > 0)
                & (pos120[t] >= 0.40) & (pos120[t] <= 0.88)
                & (r20[t] >= 0.02) & (r20[t] <= 0.28) & (r5[t] <= 0.14)
            )
            if len(c_ac) >= 1:
                rk_cln = pd.Series(np.nan_to_num(clean_wave20[t, c_ac], nan=0.0)).rank(pct=True).to_numpy() if len(c_ac) > 1 else np.array([0.5])
                rk_a20 = pd.Series(amt20_yi[t, c_ac]).rank(pct=True).to_numpy() if len(c_ac) > 1 else np.array([0.5])
                rk_ex = pd.Series(np.nan_to_num(sw2_ex10[t, c_ac], nan=0.0)).rank(pct=True).to_numpy() if len(c_ac) > 1 else np.array([0.5])
                rk_as = pd.Series(amt_surge5[t, c_ac]).rank(pct=True).to_numpy() if len(c_ac) > 1 else np.array([0.5])
                sc_a = 0.30 * rk_cln + 0.30 * rk_a20 + 0.20 * rk_ex + 0.20 * rk_as
                _emit_sp(sp_anti, t, c_ac, sc_a)

        c_brk = np.flatnonzero(in_k2 & bull_ab60[t] & brk60_gt[t] & above_ma20[t] & above_ma60[t] & (box60[t] <= 0.45) & (pos120[t] <= 0.90) & (r20[t] <= 0.28))
        if len(c_brk) >= 1:
            sc_br = (
                0.35 * (pd.Series(amt20_yi[t, c_brk]).rank(pct=True).to_numpy() if len(c_brk) > 1 else np.array([0.5]))
                + 0.35 * np.clip(clean_wave20[t, c_brk] + 0.5, 0.0, 1.5)
                + 0.30 * np.clip(0.45 - box60[t, c_brk], 0.0, 0.40) * 2.5
            )
            _emit_sp(sp_brk, t, c_brk, sc_br)

        c_dip = np.flatnonzero(in_k2 & (r60[t] >= 0.30) & (r5[t] <= -0.04) & (r5[t] >= -0.22) & is_yang[t] & (clv_d[t] >= 0.55) & above_ma60[t])
        if len(c_dip) >= 1:
            sc_dp = 0.50 * (pd.Series(amt20_yi[t, c_dip]).rank(pct=True).to_numpy() if len(c_dip) > 1 else np.array([0.5])) + 0.50 * clv_d[t, c_dip]
            _emit_sp(sp_dip, t, c_dip, sc_dp)

    del ht, elig, r5, r20, r60, ma10_sl5, ma20_sl5, clv_d, clean_wave20, is_yang, box60, pos120, near_hi20, amp20, above_ma20, above_ma60, brk60_gt, amt_yi, amt20_yi, amt5_yi, amt60_yi, amt_surge5, xq_surge, lh10, sw2_id, sw2_ex10, sw1_id, sw2_amtsh, sw2_pab20, sw2_ilead, sw2_rlag, sw2_zt, is_20, sw2_r5, sw2_r20
    gc.collect()

    _save_sp("A_CAP_BULL_IGN", sp_bull)
    _save_sp("A_CAP_ANTICHA", sp_anti)
    _save_sp("A_CAP_BRK60", sp_brk)
    _save_sp("A_CAP_DIP", sp_dip)

    sc_t2, m_t2 = load_sparse_track(tr_dir, "T2_PRY_STRICT", (T, N))
    sc_b, m_b = load_sparse_track(tr_dir, "A_CAP_BULL_IGN", (T, N))
    save_sparse_track(tr_dir, "A_HYB_PRY_CAPBULL", np.where(m_t2, sc_t2 + 2.0, sc_b).astype(np.float32), m_t2 | m_b)
    del sc_b, m_b
    sc_a, m_a = load_sparse_track(tr_dir, "A_CAP_ANTICHA", (T, N))
    save_sparse_track(tr_dir, "A_HYB_PRY_CAPANTI", np.where(m_t2, sc_t2 + 2.0, sc_a).astype(np.float32), m_t2 | m_a)

    rss = check_rss("stage_build_variants")
    print(f"[build_variants] RSS={rss} MB ({time.time()-t0:.1f}s)")


def stage_eval_is(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    sim_env = build_sim_env(cache_dir)
    shape = sim_env["ac"].shape
    # Test ONLY on IS (2016-01-04 to 2023-12-29)!
    tests = [
        ("T2_PRY_STRICT", "PRY_HORIZON_8D", dict(exit_mode="PRY_HORIZON", min_hold_days=5, pry_max_hold=8, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("T2_PRY_STRICT", "PRY_HORIZON_10D", dict(exit_mode="PRY_HORIZON", min_hold_days=5, pry_max_hold=10, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("T2_PRY_STRICT", "PRY_HORIZON_12D", dict(exit_mode="PRY_HORIZON", min_hold_days=5, pry_max_hold=12, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("A_PRY_STRICT_POS", "PRY_HORIZON_8D", dict(exit_mode="PRY_HORIZON", min_hold_days=5, pry_max_hold=8, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("A_PRY_STRICT_POS", "PRY_HORIZON_10D", dict(exit_mode="PRY_HORIZON", min_hold_days=5, pry_max_hold=10, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, max_hold_days=90)),
        ("T5_CAP_SW1_SW2_DRAGON", "PURE_MA20_SLOPE", dict(exit_mode="PURE_MA20_SLOPE", min_hold_days=5, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("A_CAP_BULL_IGN", "PURE_MA20_SLOPE", dict(exit_mode="PURE_MA20_SLOPE", min_hold_days=5, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("A_CAP_BULL_IGN", "PURE_MA20_W_REG", dict(exit_mode="PURE_MA20_SLOPE", min_hold_days=5, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=True, max_hold_days=90)),
        ("A_CAP_BULL_IGN", "PURE_MA20_TRAIL22", dict(exit_mode="PURE_MA20_SLOPE", min_hold_days=5, trail_unlock_gain=0.50, trail_dd_pct=0.22, enable_rotten_exit=False, enable_climax_exit=True, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("A_HYB_PRY_CAPBULL", "DUAL_10D_PUREMA20", dict(exit_mode="DUAL_FRACTAL", min_hold_days=5, pry_max_hold=10, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("A_HYB_PRY_CAPBULL", "DUAL_8D_PUREMA20", dict(exit_mode="DUAL_FRACTAL", min_hold_days=5, pry_max_hold=8, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("A_HYB_PRY_CAPBULL", "DUAL_10D_TRAIL50", dict(exit_mode="DUAL_FRACTAL", min_hold_days=5, pry_max_hold=10, trail_unlock_gain=0.50, trail_dd_pct=0.22, enable_rotten_exit=False, enable_climax_exit=True, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("T6_HYBRID_PRY_CAPDRAGON", "DUAL_10D_PUREMA20", dict(exit_mode="DUAL_FRACTAL", min_hold_days=5, pry_max_hold=10, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("A_CAP_BRK60", "PURE_MA20_SLOPE", dict(exit_mode="PURE_MA20_SLOPE", min_hold_days=5, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
        ("A_CAP_DIP", "PURE_MA20_SLOPE", dict(exit_mode="PURE_MA20_SLOPE", min_hold_days=5, trail_unlock_gain=9.0, trail_dd_pct=0.25, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False, max_hold_days=90)),
    ]

    rows = []
    cur_tn = None
    sc_m, msk_m = None, None
    for tn, exn, kw in tests:
        if tn != cur_tn:
            del sc_m, msk_m
            gc.collect()
            sc_m, msk_m = load_sparse_track(tr_dir, tn, shape)
            cur_tn = tn
        cfg = SimConfig(config_id=f"{tn}__{exn}", one_way_bps=30.0, score_min=0.0, **kw)
        tr_df, nav_df = simulate_single_slot(cache_dir, sc_m, msk_m, cfg, start_date="2016-01-04", env=sim_env)
        is_s = summarize_window(nav_df, tr_df, "2016-01-04", "2023-12-29")
        rows.append({"track": tn, "exit": exn, **{f"is_{k}": v for k, v in is_s.items()}})

    df = pd.DataFrame(rows).sort_values("is_calmar", ascending=False)
    df.to_csv(OUT_ROOT / "v6_is_ablation.csv", index=False)
    print("\n=== STRICT IS (2016-2023) ABLATION LEADERBOARD ===")
    print(df[["track", "exit", "is_n_trades", "is_wr_pct", "is_pl_ratio", "is_ret_pct", "is_excess_pct", "is_mdd_pct", "is_calmar", "is_exposure_pct"]].to_string(index=False))
    rss = check_rss("stage_eval_is")
    print(f"[eval_is] RSS={rss} MB ({time.time()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "build", "eval_is"])
    args = ap.parse_args()
    cache_dir = OUT_ROOT / "_cache_v6"
    tr_dir = OUT_ROOT / "_cache_v6_tracks"
    if args.stage == "all":
        for st in ("build", "eval_is"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "build":
        stage_build_variants(cache_dir, tr_dir)
    elif args.stage == "eval_is":
        stage_eval_is(cache_dir, tr_dir)


if __name__ == "__main__":
    main()
