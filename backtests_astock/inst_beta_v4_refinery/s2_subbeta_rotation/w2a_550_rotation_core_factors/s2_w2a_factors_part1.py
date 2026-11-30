#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w2a_factors_part1.py
Staged ultra-low-RSS (<1.4 GB) strictly PIT factor engine for InstBeta V4 S2_SubBetaRotation W2A Domains 1 & 2 (180 factors):
  - Domain 1 (96): Non-SOE-drag SW2/SW3 subsector ignition momentum, breadth acceleration, turnover share surge & Wave-2 diffusion
  - Domain 2 (84): Intra-sector true leader positioning, cap-tier split (50-200y vs 200-800y), non-yizi gentle breakout, bull MA & shrinking-vol pullback, 60/120/250d breakout
Supports `--mode slice`, `--mode cache_selected`, `--cutoff 2024-12-31`, `--stage (all|store|d1|d2)`.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2a_common import (
    TMP_SLICE_DIR,
    W2A_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_max,
    rolling_mean,
    rolling_sum,
    sel_rows,
    within_sw_rank_pct,
)


def _accum_ret_group(
    arr: np.ndarray,
    sw_mat: np.ndarray,
    unk_id: int,
    n_groups: int,
    min_peers: int,
    active_non_drag: np.ndarray,
    g_mats: dict[str, np.ndarray],
    ew_key: str,
    top5_key: str | None = None,
    mkt_out: np.ndarray | None = None,
    trad_e: np.ndarray | None = None,
    do_extra20: bool = False,
) -> None:
    T_ev = arr.shape[0]
    for t in range(T_ev):
        if mkt_out is not None and trad_e is not None:
            ok_a = trad_e[t] & np.isfinite(arr[t])
            if ok_a.any():
                mkt_out[t] = np.float32(np.mean(arr[t, ok_a]))
        ok = active_non_drag[t] & (sw_mat[t] != unk_id) & (sw_mat[t] >= 0) & np.isfinite(arr[t])
        if not ok.any():
            continue
        cols = np.flatnonzero(ok)
        g = sw_mat[t, cols].astype(np.int32)
        v = arr[t, cols]
        cnt = np.bincount(g, minlength=n_groups)
        sums = np.bincount(g, weights=v.astype(np.float64), minlength=n_groups)
        vg = cnt >= min_peers
        g_mats[ew_key][t, vg] = (sums[vg] / cnt[vg]).astype(np.float32)
        if top5_key is not None:
            ord_g = np.argsort(g, kind="mergesort")
            gs = g[ord_g]
            vs = v[ord_g]
            brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
            for s_i, e_i in zip(np.concatenate(([0], brk)), np.concatenate((brk, [len(gs)]))):
                if e_i - s_i < min_peers:
                    continue
                gi = int(gs[s_i])
                sv = np.sort(vs[s_i:e_i])[::-1]
                k5 = min(5, len(sv))
                k3 = min(3, len(sv))
                g_mats[top5_key][t, gi] = np.float32(np.mean(sv[:k5]))
                if top5_key == "top5_r5":
                    g_mats["top3_r5"][t, gi] = np.float32(np.mean(sv[:k3]))
                if do_extra20:
                    g_mats["top5_med20"][t, gi] = np.float32(np.median(sv[:k5]))
                    g_mats["top3_r20"][t, gi] = np.float32(np.mean(sv[:k3]))
                    g_mats["disp_top3_med20"][t, gi] = np.float32(np.mean(sv[:k3]) - np.median(sv))


def _accum_breadth_group(
    cond_mat: np.ndarray,
    valid_mat: np.ndarray,
    sw_mat: np.ndarray,
    unk_id: int,
    n_groups: int,
    min_peers: int,
    active_non_drag: np.ndarray,
    out_mat: np.ndarray,
) -> None:
    for t in range(cond_mat.shape[0]):
        ok = active_non_drag[t] & (sw_mat[t] != unk_id) & (sw_mat[t] >= 0) & valid_mat[t]
        if not ok.any():
            continue
        cols = np.flatnonzero(ok)
        g = sw_mat[t, cols].astype(np.int32)
        cnt = np.bincount(g, minlength=n_groups)
        s_b = np.bincount(g, weights=cond_mat[t, cols].astype(np.float64), minlength=n_groups)
        vg = cnt >= min_peers
        out_mat[t, vg] = (s_b[vg] / cnt[vg]).astype(np.float32)


def _accum_amt_group(
    arr: np.ndarray,
    sw_mat: np.ndarray,
    unk_id: int,
    n_groups: int,
    min_peers: int,
    active_non_drag: np.ndarray,
    trad_e: np.ndarray,
    sh_out: np.ndarray | None,
) -> np.ndarray:
    T_ev = arr.shape[0]
    sa_mat = np.zeros((T_ev, n_groups), dtype=np.float64)
    for t in range(T_ev):
        ok = active_non_drag[t] & (sw_mat[t] != unk_id) & (sw_mat[t] >= 0)
        if not ok.any():
            continue
        cols = np.flatnonzero(ok)
        g = sw_mat[t, cols].astype(np.int32)
        cnt = np.bincount(g, minlength=n_groups)
        sa = np.bincount(g, weights=np.nan_to_num(arr[t, cols], nan=0.0).astype(np.float64), minlength=n_groups)
        vg = cnt >= min_peers
        sa_mat[t, vg] = sa[vg]
        if sh_out is not None:
            tot = float(np.nansum(arr[t, trad_e[t]]))
            if tot > 0:
                sh_out[t, vg] = (sa[vg] / tot).astype(np.float32)
    return sa_mat


def _init_g_buf(T_ev: int, n_groups: int) -> dict[str, np.ndarray]:
    keys = [
        "top5_r5", "top5_r10", "top5_r20", "top5_r40", "top5_r60",
        "top5_med20", "top3_r5", "top3_r20",
        "ew_r1", "ew_r5", "ew_r10", "ew_r20", "ew_r40", "ew_r60",
        "br_up1", "br_ma10", "br_ma20", "br_ma60", "br_hi60",
        "amt_sh1", "amt_sh5", "amt_sh20", "amt_5_60", "amt_1_20",
        "disp_top3_med20",
    ]
    return {k: np.full((T_ev, n_groups), np.nan, dtype=np.float32) for k in keys}


def _stage_store(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Stream all OHLCV/SW/temporal ops one array at a time, saving `(M, N)` + daily `g2/g3` to deps_dir."""
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]

    fl = compute_trad_and_flags(ctx, need_zt=True)
    trad_full = fl["trad_e"]
    ht_all = fl["ht_all"]
    ht_full = fl["ht_e"]
    ac_ff = fl["ac_ff"]
    ds.put("trad_e", sel_rows(trad_full, out_idx).copy())
    ds.put("ht_e", sel_rows(ht_full, out_idx).copy())
    ds.put("is_20_e", sel_rows(fl["is_20_e"], out_idx).astype(np.float32))
    is_zt_full = fl["is_zt_e"].astype(np.float32)
    is_yz_full = fl["is_yz_e"].astype(np.float32)
    ds.put("is_zt_e", sel_rows(is_zt_full, out_idx).copy())
    ds.put("is_yz_e", sel_rows(is_yz_full, out_idx).copy())
    del fl
    gc.collect()

    # Precompute D2 rolling ZT/YZ counts on daily rows then slice
    ds.put("yz20_e", sel_rows(rolling_sum(is_yz_full, 20, min_p=1), out_idx).copy())
    ds.put("zt10_e", sel_rows(rolling_sum(is_zt_full, 10, min_p=1), out_idx).copy())
    ds.put("zt20_e", sel_rows(rolling_sum(is_zt_full, 20, min_p=1), out_idx).copy())
    del is_zt_full, is_yz_full
    gc.collect()

    # SW classification (kept full during group accumulation, then sliced)
    _, sw2_full, sw3_full, vocab = build_sw123_pit(ctx)
    sw2_names = vocab["sw2"]
    unk2, unk3 = vocab["unk2"], vocab["unk3"]
    n_sw2, n_sw3 = len(sw2_names), len(vocab["sw3"])
    ds.put("sw2_e", sel_rows(sw2_full, out_idx).copy())
    ds.put("sw3_e", sel_rows(sw3_full, out_idx).copy())
    ds.put_meta("vocab", vocab)

    tmv_full = load_raw_slice(ctx, "total_mv_yi", eval_only=True)
    pb_full = load_raw_slice(ctx, "pbMRQ", eval_only=True)
    mega_soe_sw2 = {"国有大型银行Ⅱ", "股份制银行Ⅱ", "石油石化", "油气开采Ⅱ", "炼化及贸易", "煤炭开采", "电力"}
    is_soe_sw2 = np.array([nm in mega_soe_sw2 for nm in sw2_names], dtype=bool)[np.clip(sw2_full, 0, n_sw2 - 1)]
    non_drag = trad_full & (~((tmv_full >= 800.0) & np.isfinite(pb_full) & (pb_full < 1.5))) & (~(is_soe_sw2 & (tmv_full >= 400.0)))
    ds.put("tmv_e", sel_rows(tmv_full, out_idx).copy())
    del tmv_full, pb_full, is_soe_sw2
    ds.put("fmv_e", load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx))
    gc.collect()

    g2 = _init_g_buf(T_ev, n_sw2)
    g3 = _init_g_buf(T_ev, n_sw3)
    mkt_ew = {w: np.full(T_ev, np.nan, dtype=np.float32) for w in (5, 10, 20, 60)}

    ac_full = ac_ff[i16:]
    ds.put("ac_e", sel_rows(ac_full, out_idx).copy())

    # 1) Returns one-by-one (max 1 full return array in RAM)
    r1_full = load_raw_slice(ctx, "ret_1d", eval_only=True)
    ds.put("r1_e", sel_rows(r1_full, out_idx).copy())
    _accum_ret_group(r1_full, sw2_full, unk2, n_sw2, 4, non_drag, g2, "ew_r1")
    _accum_ret_group(r1_full, sw3_full, unk3, n_sw3, 3, non_drag, g3, "ew_r1")
    fin_r1 = np.isfinite(r1_full)
    _accum_breadth_group((r1_full > 0), fin_r1, sw2_full, unk2, n_sw2, 4, non_drag, g2["br_up1"])
    _accum_breadth_group((r1_full > 0), fin_r1, sw3_full, unk3, n_sw3, 3, non_drag, g3["br_up1"])
    del r1_full, fin_r1
    gc.collect()

    for w in (3, 5, 10, 20, 40, 60):
        lg = lag_mat(ac_ff, w)[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rw = np.where((lg > 0) & ht_full, ac_full / lg - 1.0, np.nan).astype(np.float32)
        del lg
        ds.put(f"r{w}_e", sel_rows(rw, out_idx).copy())
        if w != 3:
            t5k = f"top5_r{w}"
            _accum_ret_group(rw, sw2_full, unk2, n_sw2, 4, non_drag, g2, f"ew_r{w}", t5k, mkt_ew.get(w), trad_full, w == 20)
            _accum_ret_group(rw, sw3_full, unk3, n_sw3, 3, non_drag, g3, f"ew_r{w}", t5k, None, None, w == 20)
        del rw
        gc.collect()

    for w in (5, 10, 20, 60):
        g2[f"mkt_ew_r{w}"] = mkt_ew[w]

    # 2) Moving averages & slopes one-by-one
    fin_ac = np.isfinite(ac_full)
    for m in (5, 10, 20, 60):
        ma = rolling_mean(ac_ff, m, min_p=max(3, m // 2))[i16:]
        ds.put(f"ma{m}_e", sel_rows(ma, out_idx).copy())
        if m in (10, 20, 60):
            cond = ac_full >= ma
            vld = fin_ac & np.isfinite(ma)
            _accum_breadth_group(cond, vld, sw2_full, unk2, n_sw2, 4, non_drag, g2[f"br_ma{m}"])
            _accum_breadth_group(cond, vld, sw3_full, unk3, n_sw3, 3, non_drag, g3[f"br_ma{m}"])
            del cond, vld
        if m == 10:
            slp5 = (ma / np.maximum(lag_mat(ma, 5), 1e-6) - 1.0).astype(np.float32)
            ds.put("ma10_slp5_e", sel_rows(slp5, out_idx).copy())
            del slp5
        elif m == 20:
            slp10 = (ma / np.maximum(lag_mat(ma, 10), 1e-6) - 1.0).astype(np.float32)
            ds.put("ma20_slp10_e", sel_rows(slp10, out_idx).copy())
            del slp10
        del ma
        gc.collect()

    # 3) Rolling highs & fresh breakouts one-by-one
    for h, fresh_lag in [(60, 10), (120, 15), (250, 20)]:
        hi = rolling_max(ac_ff, h, min_p=max(15, h // 3))[i16:]
        ds.put(f"hi{h}_e", sel_rows(hi, out_idx).copy())
        if h == 60:
            cond = ac_full >= 0.95 * hi
            vld = fin_ac & np.isfinite(hi)
            _accum_breadth_group(cond, vld, sw2_full, unk2, n_sw2, 4, non_drag, g2["br_hi60"])
            _accum_breadth_group(cond, vld, sw3_full, unk3, n_sw3, 3, non_drag, g3["br_hi60"])
            del cond, vld
        hi_l1 = lag_mat(hi, 1)
        fresh = ((ac_full >= 0.99 * hi_l1) & (lag_mat(ac_full, fresh_lag) < 0.95 * lag_mat(hi, fresh_lag))).astype(np.float32)
        ds.put(f"brk_fresh{h}_e", sel_rows(fresh, out_idx).copy())
        if h in (60, 250):
            str_h = (ac_full / np.maximum(hi_l1, 1e-6) - 1.0).astype(np.float32)
            ds.put(f"brk_str{h}_e", sel_rows(str_h, out_idx).copy())
            del str_h
        del hi, hi_l1, fresh
        gc.collect()

    del ac_ff, ac_full, fin_ac
    gc.collect()

    # 4) Volume / amount + sector share sums
    amt = load_raw_slice(ctx, "amount")
    amt_tr = np.where(ht_all & (amt > 0), amt, np.nan).astype(np.float32)
    amt_full = amt[i16:].astype(np.float32)
    del amt, ht_all
    ds.put("amt_e", sel_rows(amt_full, out_idx).copy())
    sa2_1 = _accum_amt_group(amt_full, sw2_full, unk2, n_sw2, 4, non_drag, trad_full, g2["amt_sh1"])
    sa3_1 = _accum_amt_group(amt_full, sw3_full, unk3, n_sw3, 3, non_drag, trad_full, g3["amt_sh1"])

    amt5 = rolling_mean(amt_tr, 5, min_p=3)[i16:]
    sa2_5 = _accum_amt_group(amt5, sw2_full, unk2, n_sw2, 4, non_drag, trad_full, g2["amt_sh5"])
    sa3_5 = _accum_amt_group(amt5, sw3_full, unk3, n_sw3, 3, non_drag, trad_full, g3["amt_sh5"])

    amt20_pre = lag_mat(rolling_mean(amt_tr, 20, min_p=10), 1)[i16:]
    sa2_20 = _accum_amt_group(amt20_pre, sw2_full, unk2, n_sw2, 4, non_drag, trad_full, g2["amt_sh20"])
    sa3_20 = _accum_amt_group(amt20_pre, sw3_full, unk3, n_sw3, 3, non_drag, trad_full, g3["amt_sh20"])

    amt60_pre = lag_mat(rolling_mean(amt_tr, 60, min_p=20), 1)[i16:]
    sa2_60 = _accum_amt_group(amt60_pre, sw2_full, unk2, n_sw2, 4, non_drag, trad_full, None)
    sa3_60 = _accum_amt_group(amt60_pre, sw3_full, unk3, n_sw3, 3, non_drag, trad_full, None)
    del amt_tr

    g2["amt_5_60"] = np.where(sa2_60 > 1e6, sa2_5 / np.maximum(sa2_60, 1e6), np.nan).astype(np.float32)
    g2["amt_1_20"] = np.where(sa2_20 > 1e6, sa2_1 / np.maximum(sa2_20, 1e6), np.nan).astype(np.float32)
    g3["amt_5_60"] = np.where(sa3_60 > 1e6, sa3_5 / np.maximum(sa3_60, 1e6), np.nan).astype(np.float32)
    g3["amt_1_20"] = np.where(sa3_20 > 1e6, sa3_1 / np.maximum(sa3_20, 1e6), np.nan).astype(np.float32)
    del sa2_1, sa2_5, sa2_20, sa2_60, sa3_1, sa3_5, sa3_20, sa3_60, sw2_full, sw3_full, non_drag, trad_full

    np.savez(ds._root / "_g2_daily.npz", **g2)
    np.savez(ds._root / "_g3_daily.npz", **g3)
    del g2, g3

    with np.errstate(divide="ignore", invalid="ignore"):
        spk1 = np.where(ht_full, amt_full / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32)
        spk5 = np.where(ht_full, amt5 / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32)
        spk5_60 = np.where(ht_full, amt5 / np.maximum(amt60_pre, 1e5), np.nan).astype(np.float32)
    ds.put("spk1_e", sel_rows(spk1, out_idx).copy())
    ds.put("spk5_e", sel_rows(spk5, out_idx).copy())
    ds.put("spk5_60_e", sel_rows(spk5_60, out_idx).copy())
    del amt_full, amt5, amt20_pre, amt60_pre, spk1, spk5, spk5_60
    gc.collect()

    # 5) CLV & upper shadow 5d means
    ao_full = load_raw_slice(ctx, "adj_open", eval_only=True)
    ah_full = load_raw_slice(ctx, "adj_high", eval_only=True)
    al_full = load_raw_slice(ctx, "adj_low", eval_only=True)
    ac_full = load_raw_slice(ctx, "adj_close", eval_only=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        rng = np.maximum(ah_full - al_full, 1e-6)
        clv = np.where(ht_full & (ah_full >= al_full), (2.0 * ac_full - ah_full - al_full) / rng, np.nan).astype(np.float32)
        ush = np.where(ht_full & (ah_full >= al_full), (ah_full - np.maximum(ao_full, ac_full)) / rng, np.nan).astype(np.float32)
    del ao_full, ah_full, al_full, ac_full, rng, ht_full
    ds.put("clv5_e", sel_rows(rolling_mean(clv, 5, min_p=2), out_idx).copy())
    del clv
    ds.put("ush5_e", sel_rows(rolling_mean(ush, 5, min_p=2), out_idx).copy())
    del ush
    gc.collect()
    check_mem("Part1_Store")


def _build_domain1(ctx: dict, collector: FactorCollector, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Domain 1: Non-SOE-Drag SW2/SW3 Subsector Ignition Momentum & Diffusion (96 factors)."""
    print("[S2-P1] Building Domain 1 (SW_Subsector_Ignition_Diffusion, 96 factors)...", flush=True)
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    sw2_e = ds["sw2_e"]
    sw3_e = ds["sw3_e"]
    vocab = ds.get("vocab")
    unk2, unk3 = vocab["unk2"], vocab["unk3"]
    M = len(ht_e)
    rows_m = np.arange(M, dtype=np.int32)[:, None]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    def _bcast_g(g_daily: np.ndarray, sw_mat: np.ndarray, unk: int) -> np.ndarray:
        g_sl = sel_rows(g_daily, out_idx)
        n_g = g_sl.shape[1]
        sc = np.clip(sw_mat, 0, n_g - 1)
        return np.where(sw_mat != unk, g_sl[rows_m, sc], np.nan).astype(np.float32)

    def _emit_g(nm: str, g_daily: np.ndarray, sw_mat: np.ndarray, unk: int) -> None:
        arr = _bcast_g(g_daily, sw_mat, unk)
        collector.add(nm, "D1_SW_Subsector_Ignition_Diffusion", _m(arr))
        del arr

    g2_npz = np.load(ds._root / "_g2_daily.npz")
    g2 = {k: g2_npz[k] for k in g2_npz.files}
    del g2_npz
    mkt5, mkt10, mkt20, mkt60 = g2["mkt_ew_r5"][:, None], g2["mkt_ew_r10"][:, None], g2["mkt_ew_r20"][:, None], g2["mkt_ew_r60"][:, None]

    # Temporal diffs on daily (T_ev x n_sw2), THEN sliced cleanly inside _bcast_g!
    g2_br10_chg3 = g2["br_ma10"] - lag_mat(g2["br_ma10"], 3)
    g2_br10_chg5 = g2["br_ma10"] - lag_mat(g2["br_ma10"], 5)
    g2_br10_accel = g2_br10_chg5 - lag_mat(g2_br10_chg5, 5)
    g2_br20_chg5 = g2["br_ma20"] - lag_mat(g2["br_ma20"], 5)
    g2_br20_chg10 = g2["br_ma20"] - lag_mat(g2["br_ma20"], 10)
    g2_br20_accel = g2_br20_chg5 - lag_mat(g2_br20_chg5, 5)

    sh5_s = pd.DataFrame(g2["amt_sh5"])
    sh60_mu = sh5_s.rolling(60, min_periods=15).mean().shift(1).to_numpy(np.float32)
    sh60_sd = sh5_s.rolling(60, min_periods=15).std().shift(1).to_numpy(np.float32)
    g2_sh_surge60 = np.where(sh60_mu > 1e-6, g2["amt_sh5"] / sh60_mu, np.nan).astype(np.float32)
    g2_sh_z60 = np.where(sh60_sd > 1e-6, np.clip((g2["amt_sh5"] - sh60_mu) / sh60_sd, -5.0, 8.0), np.nan).astype(np.float32)

    g2_ex5 = g2["ew_r5"] - mkt5
    g2_ex10 = g2["ew_r10"] - mkt10
    g2_ex20 = g2["ew_r20"] - mkt20
    g2_ex60 = g2["ew_r60"] - mkt60
    g2_top5_ex20 = g2["top5_r20"] - mkt20
    g2_top5_ex60 = g2["top5_r60"] - mkt60
    g2_accel_5_20 = g2["top5_r5"] - g2["top5_r20"] / 4.0
    g2_turn_inflect = np.where((g2["ew_r5"] > 0.01) & (g2["ew_r20"] < 0.02) & (g2_br10_chg5 > 0.05), g2_br10_chg5 * (g2["ew_r5"] - g2["ew_r20"]), 0.0).astype(np.float32)

    sw2_top5_r20_b = _bcast_g(g2["top5_r20"], sw2_e, unk2)
    sw2_sh_surge_b = _bcast_g(g2_sh_surge60, sw2_e, unk2)
    sw2_br10_acc_b = _bcast_g(g2_br10_accel, sw2_e, unk2)
    sw2_br20_chg5_b = _bcast_g(g2_br20_chg5, sw2_e, unk2)
    sw2_ew_r20_b = _bcast_g(g2["ew_r20"], sw2_e, unk2)
    sw2_ew_r5_b = _bcast_g(g2["ew_r5"], sw2_e, unk2)

    _emit_g("d1_sw2_top5_r5", g2["top5_r5"], sw2_e, unk2)
    _emit_g("d1_sw2_top5_r10", g2["top5_r10"], sw2_e, unk2)
    collector.add("d1_sw2_top5_r20", "D1_SW_Subsector_Ignition_Diffusion", _m(sw2_top5_r20_b))
    _emit_g("d1_sw2_top5_r40", g2["top5_r40"], sw2_e, unk2)
    _emit_g("d1_sw2_top5_r60", g2["top5_r60"], sw2_e, unk2)
    _emit_g("d1_sw2_top5_med20", g2["top5_med20"], sw2_e, unk2)
    _emit_g("d1_sw2_top3_r5", g2["top3_r5"], sw2_e, unk2)
    _emit_g("d1_sw2_top3_r20", g2["top3_r20"], sw2_e, unk2)
    _emit_g("d1_sw2_ew_r1", g2["ew_r1"], sw2_e, unk2)
    collector.add("d1_sw2_ew_r5", "D1_SW_Subsector_Ignition_Diffusion", _m(sw2_ew_r5_b))
    _emit_g("d1_sw2_ew_r10", g2["ew_r10"], sw2_e, unk2)
    collector.add("d1_sw2_ew_r20", "D1_SW_Subsector_Ignition_Diffusion", _m(sw2_ew_r20_b))
    _emit_g("d1_sw2_ew_r40", g2["ew_r40"], sw2_e, unk2)
    _emit_g("d1_sw2_ew_r60", g2["ew_r60"], sw2_e, unk2)
    _emit_g("d1_sw2_ex_mkt_5d", g2_ex5, sw2_e, unk2)
    _emit_g("d1_sw2_ex_mkt_10d", g2_ex10, sw2_e, unk2)
    _emit_g("d1_sw2_ex_mkt_20d", g2_ex20, sw2_e, unk2)
    _emit_g("d1_sw2_ex_mkt_60d", g2_ex60, sw2_e, unk2)
    _emit_g("d1_sw2_top5_ex_mkt_20d", g2_top5_ex20, sw2_e, unk2)
    _emit_g("d1_sw2_top5_ex_mkt_60d", g2_top5_ex60, sw2_e, unk2)
    _emit_g("d1_sw2_br_up1", g2["br_up1"], sw2_e, unk2)
    _emit_g("d1_sw2_br_ma10", g2["br_ma10"], sw2_e, unk2)
    _emit_g("d1_sw2_br_ma20", g2["br_ma20"], sw2_e, unk2)
    _emit_g("d1_sw2_br_ma60", g2["br_ma60"], sw2_e, unk2)
    _emit_g("d1_sw2_br_hi60", g2["br_hi60"], sw2_e, unk2)
    _emit_g("d1_sw2_br_ma10_chg3", g2_br10_chg3, sw2_e, unk2)
    _emit_g("d1_sw2_br_ma10_chg5", g2_br10_chg5, sw2_e, unk2)
    collector.add("d1_sw2_br_ma10_accel", "D1_SW_Subsector_Ignition_Diffusion", _m(sw2_br10_acc_b))
    collector.add("d1_sw2_br_ma20_chg5", "D1_SW_Subsector_Ignition_Diffusion", _m(sw2_br20_chg5_b))
    _emit_g("d1_sw2_br_ma20_chg10", g2_br20_chg10, sw2_e, unk2)
    _emit_g("d1_sw2_br_ma20_accel", g2_br20_accel, sw2_e, unk2)
    _emit_g("d1_sw2_amt_sh1", g2["amt_sh1"], sw2_e, unk2)
    _emit_g("d1_sw2_amt_sh5", g2["amt_sh5"], sw2_e, unk2)
    _emit_g("d1_sw2_amt_sh20", g2["amt_sh20"], sw2_e, unk2)
    collector.add("d1_sw2_amt_sh_surge60", "D1_SW_Subsector_Ignition_Diffusion", _m(sw2_sh_surge_b))
    _emit_g("d1_sw2_amt_sh_z60", g2_sh_z60, sw2_e, unk2)
    _emit_g("d1_sw2_amt_5_60", g2["amt_5_60"], sw2_e, unk2)
    _emit_g("d1_sw2_amt_1_20", g2["amt_1_20"], sw2_e, unk2)
    _emit_g("d1_sw2_disp_top3_med20", g2["disp_top3_med20"], sw2_e, unk2)
    _emit_g("d1_sw2_accel_5_20", g2_accel_5_20, sw2_e, unk2)
    _emit_g("d1_sw2_turn_inflect", g2_turn_inflect, sw2_e, unk2)

    rk_sw2_top5_r20 = cs_rank_pct(sw2_top5_r20_b, trad_e)
    rk_sw2_sh_surge = cs_rank_pct(sw2_sh_surge_b, trad_e)
    rk_sw2_br20_chg5 = cs_rank_pct(sw2_br20_chg5_b, trad_e)
    rk_sw2_ew_r20 = cs_rank_pct(sw2_ew_r20_b, trad_e)
    ex10_b = _bcast_g(g2_ex10, sw2_e, unk2)
    rk_sw2_ex10 = cs_rank_pct(ex10_b, trad_e)
    del ex10_b
    collector.add("d1_sw2_top5_r20_rk", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_top5_r20))
    collector.add("d1_sw2_amt_surge60_rk", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_sh_surge))
    collector.add("d1_sw2_br20_chg5_rk", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_br20_chg5))
    collector.add("d1_sw2_ignit_top5_x_surge", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_top5_r20 * rk_sw2_sh_surge))
    collector.add("d1_sw2_ignit_br_x_surge", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_br20_chg5 * rk_sw2_sh_surge))
    collector.add("d1_sw2_ignit_ex10_x_br10acc", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_ex10 * cs_rank_pct(sw2_br10_acc_b, trad_e)))
    collector.add("d1_sw2_ignit_core_combo", "D1_SW_Subsector_Ignition_Diffusion", _m(0.35 * rk_sw2_top5_r20 + 0.35 * rk_sw2_sh_surge + 0.30 * rk_sw2_br20_chg5))

    ds.put("sw2_ew_r5_b", sw2_ew_r5_b)
    ds.put("sw2_ew_r20_b", sw2_ew_r20_b)
    ds.put("sw2_top5_r20_b", sw2_top5_r20_b)
    ds.put("sw2_sh_surge_b", sw2_sh_surge_b)
    ds.put("rk_sw2_top5_r20", rk_sw2_top5_r20)
    ds.put("rk_sw2_sh_surge", rk_sw2_sh_surge)
    ds.put("rk_sw2_br20_chg5", rk_sw2_br20_chg5)
    ds.put("rk_sw2_ew_r20", rk_sw2_ew_r20)
    del g2, g2_br10_chg3, g2_br10_chg5, g2_br20_chg10, g2_br20_accel, g2_ex5, g2_ex10, g2_ex20, g2_ex60
    del g2_top5_ex20, g2_top5_ex60, g2_accel_5_20, g2_turn_inflect, sh5_s, sh60_mu, sh60_sd, g2_sh_z60
    del sw2_br10_acc_b, rk_sw2_ex10, sw2_ew_r5_b, sw2_ew_r20_b, sw2_top5_r20_b, sw2_sh_surge_b, sw2_br20_chg5_b
    del rk_sw2_top5_r20, rk_sw2_sh_surge, rk_sw2_br20_chg5, rk_sw2_ew_r20
    gc.collect()

    # --- SW3 group metrics (34 factors) ---
    g3_npz = np.load(ds._root / "_g3_daily.npz")
    g3 = {k: g3_npz[k] for k in g3_npz.files}
    del g3_npz
    g3_br10_chg5 = g3["br_ma10"] - lag_mat(g3["br_ma10"], 5)
    g3_br10_accel = g3_br10_chg5 - lag_mat(g3_br10_chg5, 5)
    g3_br20_chg5 = g3["br_ma20"] - lag_mat(g3["br_ma20"], 5)
    g3_br20_accel = g3_br20_chg5 - lag_mat(g3_br20_chg5, 5)
    sh3_s = pd.DataFrame(g3["amt_sh5"])
    sh3_60_mu = sh3_s.rolling(60, min_periods=15).mean().shift(1).to_numpy(np.float32)
    g3_sh_surge60 = np.where(sh3_60_mu > 1e-6, g3["amt_sh5"] / sh3_60_mu, np.nan).astype(np.float32)
    g3_ex5 = g3["ew_r5"] - mkt5
    g3_ex10 = g3["ew_r10"] - mkt10
    g3_ex20 = g3["ew_r20"] - mkt20
    g3_ex60 = g3["ew_r60"] - mkt60
    g3_accel_5_20 = g3["top5_r5"] - g3["top5_r20"] / 4.0

    sw3_top5_r20_b = _bcast_g(g3["top5_r20"], sw3_e, unk3)
    sw3_ew_r5_b = _bcast_g(g3["ew_r5"], sw3_e, unk3)
    sw3_ew_r20_b = _bcast_g(g3["ew_r20"], sw3_e, unk3)
    sw3_sh_surge_b = _bcast_g(g3_sh_surge60, sw3_e, unk3)
    sw3_br20_chg5_b = _bcast_g(g3_br20_chg5, sw3_e, unk3)

    _emit_g("d1_sw3_top5_r5", g3["top5_r5"], sw3_e, unk3)
    _emit_g("d1_sw3_top5_r10", g3["top5_r10"], sw3_e, unk3)
    collector.add("d1_sw3_top5_r20", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_top5_r20_b))
    _emit_g("d1_sw3_top5_r40", g3["top5_r40"], sw3_e, unk3)
    _emit_g("d1_sw3_top5_r60", g3["top5_r60"], sw3_e, unk3)
    _emit_g("d1_sw3_top5_med20", g3["top5_med20"], sw3_e, unk3)
    _emit_g("d1_sw3_top3_r20", g3["top3_r20"], sw3_e, unk3)
    collector.add("d1_sw3_ew_r5", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_ew_r5_b))
    _emit_g("d1_sw3_ew_r10", g3["ew_r10"], sw3_e, unk3)
    collector.add("d1_sw3_ew_r20", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_ew_r20_b))
    _emit_g("d1_sw3_ew_r60", g3["ew_r60"], sw3_e, unk3)
    _emit_g("d1_sw3_ex_mkt_5d", g3_ex5, sw3_e, unk3)
    _emit_g("d1_sw3_ex_mkt_10d", g3_ex10, sw3_e, unk3)
    _emit_g("d1_sw3_ex_mkt_20d", g3_ex20, sw3_e, unk3)
    _emit_g("d1_sw3_ex_mkt_60d", g3_ex60, sw3_e, unk3)
    _emit_g("d1_sw3_br_ma10", g3["br_ma10"], sw3_e, unk3)
    _emit_g("d1_sw3_br_ma20", g3["br_ma20"], sw3_e, unk3)
    _emit_g("d1_sw3_br_ma60", g3["br_ma60"], sw3_e, unk3)
    _emit_g("d1_sw3_br_hi60", g3["br_hi60"], sw3_e, unk3)
    _emit_g("d1_sw3_br_ma10_chg5", g3_br10_chg5, sw3_e, unk3)
    _emit_g("d1_sw3_br_ma10_accel", g3_br10_accel, sw3_e, unk3)
    collector.add("d1_sw3_br_ma20_chg5", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_br20_chg5_b))
    _emit_g("d1_sw3_br_ma20_accel", g3_br20_accel, sw3_e, unk3)
    _emit_g("d1_sw3_amt_sh5", g3["amt_sh5"], sw3_e, unk3)
    _emit_g("d1_sw3_amt_sh20", g3["amt_sh20"], sw3_e, unk3)
    collector.add("d1_sw3_amt_sh_surge60", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_sh_surge_b))
    _emit_g("d1_sw3_amt_5_60", g3["amt_5_60"], sw3_e, unk3)
    _emit_g("d1_sw3_disp_top3_med20", g3["disp_top3_med20"], sw3_e, unk3)
    _emit_g("d1_sw3_accel_5_20", g3_accel_5_20, sw3_e, unk3)

    rk_sw3_top5_r20 = cs_rank_pct(sw3_top5_r20_b, trad_e)
    rk_sw3_sh_surge = cs_rank_pct(sw3_sh_surge_b, trad_e)
    rk_sw3_br20_chg5 = cs_rank_pct(sw3_br20_chg5_b, trad_e)
    collector.add("d1_sw3_top5_r20_rk", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw3_top5_r20))
    collector.add("d1_sw3_amt_surge60_rk", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw3_sh_surge))
    collector.add("d1_sw3_ignit_top5_x_surge", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw3_top5_r20 * rk_sw3_sh_surge))
    collector.add("d1_sw3_ignit_br_x_surge", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw3_br20_chg5 * rk_sw3_sh_surge))
    collector.add("d1_sw3_ignit_core_combo", "D1_SW_Subsector_Ignition_Diffusion", _m(0.35 * rk_sw3_top5_r20 + 0.35 * rk_sw3_sh_surge + 0.30 * rk_sw3_br20_chg5))

    del g3, g3_br10_chg5, g3_br10_accel, g3_br20_accel, sh3_s, sh3_60_mu, g3_ex5, g3_ex10, g3_ex20, g3_ex60, g3_accel_5_20
    del sw3_br20_chg5_b, rk_sw3_br20_chg5
    gc.collect()

    # --- Wave-2 Diffusion & Regime Interactions (14 factors) ---
    r5_e = ds["r5_e"]
    r20_e = ds["r20_e"]
    spk5_e = ds["spk5_e"]
    rk_spk5 = cs_rank_pct(spk5_e, trad_e)
    rk_sw2_top5_r20 = ds["rk_sw2_top5_r20"]
    rk_sw2_sh_surge = ds["rk_sw2_sh_surge"]
    rk_sw2_br20_chg5 = ds["rk_sw2_br20_chg5"]
    rk_sw2_ew_r20 = ds["rk_sw2_ew_r20"]
    sw2_top5_r20_b = ds["sw2_top5_r20_b"]

    collector.add("d1_sw3_minus_sw2_r5", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_ew_r5_b - ds["sw2_ew_r5_b"]))
    collector.add("d1_sw3_minus_sw2_r20", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_ew_r20_b - ds["sw2_ew_r20_b"]))
    collector.add("d1_sw3_minus_sw2_surge", "D1_SW_Subsector_Ignition_Diffusion", _m(sw3_sh_surge_b - ds["sw2_sh_surge_b"]))
    collector.add("d1_sw_dual_hot_r20", "D1_SW_Subsector_Ignition_Diffusion", _m(0.5 * rk_sw2_top5_r20 + 0.5 * rk_sw3_top5_r20))
    collector.add("d1_sw_dual_surge60", "D1_SW_Subsector_Ignition_Diffusion", _m(0.5 * rk_sw2_sh_surge + 0.5 * rk_sw3_sh_surge))

    lag_vs_sw2_top5 = np.clip(sw2_top5_r20_b - r20_e, -0.3, 0.5).astype(np.float32)
    lag_vs_sw3_top5 = np.clip(sw3_top5_r20_b - r20_e, -0.3, 0.5).astype(np.float32)
    sweet_lag_sw2 = np.where((lag_vs_sw2_top5 > 0.0) & (sw2_top5_r20_b > 0.05) & (r5_e > 0.0), lag_vs_sw2_top5 * rk_spk5, 0.0).astype(np.float32)
    sweet_lag_sw3 = np.where((lag_vs_sw3_top5 > 0.0) & (sw3_top5_r20_b > 0.05) & (r5_e > 0.0), lag_vs_sw3_top5 * rk_spk5, 0.0).astype(np.float32)
    collector.add("d1_wave2_lag_vs_sw2_top5", "D1_SW_Subsector_Ignition_Diffusion", _m(lag_vs_sw2_top5))
    collector.add("d1_wave2_lag_vs_sw3_top5", "D1_SW_Subsector_Ignition_Diffusion", _m(lag_vs_sw3_top5))
    collector.add("d1_wave2_catchup_sw2_vol", "D1_SW_Subsector_Ignition_Diffusion", _m(sweet_lag_sw2))
    collector.add("d1_wave2_catchup_sw3_vol", "D1_SW_Subsector_Ignition_Diffusion", _m(sweet_lag_sw3))
    collector.add("d1_wave2_br_rise_x_laggard", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_br20_chg5 * cs_rank_pct(lag_vs_sw2_top5, trad_e) * (r5_e > -0.02).astype(np.float32)))
    collector.add("d1_wave2_sw2_hot_x_stk_ignit5", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_top5_r20 * cs_rank_pct(r5_e, trad_e) * rk_spk5))
    collector.add("d1_wave2_sw3_hot_x_stk_ignit5", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw3_top5_r20 * cs_rank_pct(r5_e, trad_e) * rk_spk5))
    collector.add("d1_wave2_sw2_ex_x_anti_chase", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_ew_r20 * (1.0 - cs_rank_pct(r20_e, trad_e)) * rk_spk5))
    collector.add("d1_wave2_sw2_top5_x_rk_surge", "D1_SW_Subsector_Ignition_Diffusion", _m(rk_sw2_top5_r20 * rk_sw2_sh_surge * rk_sw2_br20_chg5))

    ds.put("sw3_ew_r5_b", sw3_ew_r5_b)
    ds.put("sw3_ew_r20_b", sw3_ew_r20_b)
    ds.put("rk_sw3_top5_r20", rk_sw3_top5_r20)
    ds._lru.clear()
    gc.collect()
    check_mem("Part1_Domain1")


def _build_domain2(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    """Domain 2: Intra-Sector True Leader Positioning & Microstructure (84 factors) using lazy DiskArrayStore."""
    print("[S2-P1] Building Domain 2 (IntraSector_Leader_Micro, 84 factors)...", flush=True)
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    sw2_e = ds["sw2_e"]
    sw3_e = ds["sw3_e"]
    vocab = ds.get("vocab")
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    def _emit_d2(nm: str, mat: np.ndarray, gran: str = "continuous") -> None:
        collector.add(nm, "D2_IntraSector_Leader_Micro", _m(mat), granularity=gran)

    # 1) Stock excess & within-SW ranks (22 factors)
    r5_e = ds["r5_e"]
    r20_e = ds["r20_e"]
    _emit_d2("d2_stk_ex_sw2_5d", (r5_e - ds["sw2_ew_r5_b"]).astype(np.float32))
    ex_sw2_20 = (r20_e - ds["sw2_ew_r20_b"]).astype(np.float32)
    _emit_d2("d2_stk_ex_sw2_20d", ex_sw2_20)
    _emit_d2("d2_stk_ex_sw3_5d", (r5_e - ds["sw3_ew_r5_b"]).astype(np.float32))
    _emit_d2("d2_stk_ex_sw3_20d", (r20_e - ds["sw3_ew_r20_b"]).astype(np.float32))
    ds.put("d2_ex_sw2_20", ex_sw2_20)
    del ex_sw2_20

    _emit_d2("d2_rk_in_sw2_1d", within_sw_rank_pct(ds["r1_e"], sw2_e, trad_e, unk2, 4))
    rk_sw2_5 = within_sw_rank_pct(r5_e, sw2_e, trad_e, unk2, 4); _emit_d2("d2_rk_in_sw2_5d", rk_sw2_5)
    rk_sw2_10 = within_sw_rank_pct(ds["r10_e"], sw2_e, trad_e, unk2, 4); _emit_d2("d2_rk_in_sw2_10d", rk_sw2_10)
    rk_sw2_20 = within_sw_rank_pct(r20_e, sw2_e, trad_e, unk2, 4); _emit_d2("d2_rk_in_sw2_20d", rk_sw2_20)
    _emit_d2("d2_rk_in_sw2_40d", within_sw_rank_pct(ds["r40_e"], sw2_e, trad_e, unk2, 4))
    rk_sw2_60 = within_sw_rank_pct(ds["r60_e"], sw2_e, trad_e, unk2, 4); _emit_d2("d2_rk_in_sw2_60d", rk_sw2_60)
    rk_sw3_5 = within_sw_rank_pct(r5_e, sw3_e, trad_e, unk3, 3); _emit_d2("d2_rk_in_sw3_5d", rk_sw3_5)
    _emit_d2("d2_rk_in_sw3_10d", within_sw_rank_pct(ds["r10_e"], sw3_e, trad_e, unk3, 3))
    rk_sw3_20 = within_sw_rank_pct(r20_e, sw3_e, trad_e, unk3, 3); _emit_d2("d2_rk_in_sw3_20d", rk_sw3_20)
    _emit_d2("d2_rk_sw2_acc_5_20", rk_sw2_5 - rk_sw2_20)
    _emit_d2("d2_rk_sw2_acc_10_60", rk_sw2_10 - rk_sw2_60)
    _emit_d2("d2_rk_sw3_acc_5_20", rk_sw3_5 - rk_sw3_20)

    rk_sw2_amt = within_sw_rank_pct(ds["amt_e"], sw2_e, trad_e, unk2, 4); _emit_d2("d2_rk_in_sw2_amt", rk_sw2_amt)
    spk5_e = ds["spk5_e"]
    _emit_d2("d2_rk_in_sw2_spk5", within_sw_rank_pct(spk5_e, sw2_e, trad_e, unk2, 4))
    _emit_d2("d2_rk_in_sw3_spk5", within_sw_rank_pct(spk5_e, sw3_e, trad_e, unk3, 3))
    _emit_d2("d2_ldr_sw2_20d_x_hot", rk_sw2_20 * ds["rk_sw2_top5_r20"])
    _emit_d2("d2_ldr_sw3_20d_x_hot", rk_sw3_20 * ds["rk_sw3_top5_r20"])
    _emit_d2("d2_ldr_sw2_amt_x_r10", rk_sw2_amt * rk_sw2_10)
    del rk_sw2_60, rk_sw3_5, r20_e
    ds._lru.clear(); gc.collect()

    # 2) Market-cap tiers (16 factors)
    fmv_e = ds["fmv_e"]
    tmv_e = ds["tmv_e"]
    mid_50_200 = ((fmv_e >= 50.0) & (fmv_e < 200.0)).astype(np.float32)
    core_200_800 = ((tmv_e >= 200.0) & (tmv_e < 800.0)).astype(np.float32)
    bell_mid100 = np.where(fmv_e > 1.0, np.exp(-0.5 * ((np.log(np.maximum(fmv_e, 1.0)) - np.log(100.0)) / 0.65) ** 2), 0.0).astype(np.float32)
    bell_core350 = np.where(tmv_e > 1.0, np.exp(-0.5 * ((np.log(np.maximum(tmv_e, 1.0)) - np.log(350.0)) / 0.65) ** 2), 0.0).astype(np.float32)
    rk_spk5 = cs_rank_pct(spk5_e, trad_e)

    _emit_d2("d2_cap_mid_50_200", mid_50_200, "binary")
    _emit_d2("d2_cap_core_200_800", core_200_800, "binary")
    _emit_d2("d2_cap_bell_100y", bell_mid100)
    _emit_d2("d2_cap_bell_350y", bell_core350)
    _emit_d2("d2_cap_log_fmv", np.where(fmv_e > 0, np.log1p(fmv_e), np.nan).astype(np.float32))
    _emit_d2("d2_cap_mid_x_sw2_ldr20", mid_50_200 * rk_sw2_20)
    _emit_d2("d2_cap_mid_x_sw2_ldr5", mid_50_200 * rk_sw2_5)
    _emit_d2("d2_cap_mid_x_sw2_hot", mid_50_200 * ds["rk_sw2_top5_r20"])
    _emit_d2("d2_cap_mid_x_spk5", mid_50_200 * rk_spk5)
    _emit_d2("d2_cap_mid_x_20cm_x_ldr10", mid_50_200 * ds["is_20_e"] * rk_sw2_10)
    _emit_d2("d2_cap_core_x_sw2_ldr20", core_200_800 * rk_sw2_20)
    _emit_d2("d2_cap_core_x_sw2_surge", core_200_800 * ds["rk_sw2_sh_surge"])
    _emit_d2("d2_cap_core_x_sw2_amt_rk", core_200_800 * rk_sw2_amt)
    _emit_d2("d2_cap_bell100_x_sw2_ldr10", bell_mid100 * rk_sw2_10)
    _emit_d2("d2_cap_bell350_x_sw2_ldr20", bell_core350 * rk_sw2_20)
    _emit_d2("d2_cap_bell100_x_sw3_ldr20", bell_mid100 * rk_sw3_20)
    del fmv_e, tmv_e, rk_spk5, rk_sw2_amt, rk_sw2_5, rk_sw3_20
    ds._lru.clear(); gc.collect()

    # 3) Non-consecutive one-word gentle volume breakout (16 factors)
    no_yizi20 = (ds["yz20_e"] == 0.0).astype(np.float32)
    no_consec_zt = (ds["zt10_e"] <= 2.0).astype(np.float32)
    gentle_vol_bell = np.exp(-0.5 * ((np.clip(spk5_e, 0.2, 6.0) - 1.8) / 0.75) ** 2).astype(np.float32)
    spk1_e = ds["spk1_e"]

    _emit_d2("d2_vol_no_yizi_20d", no_yizi20, "binary")
    _emit_d2("d2_vol_no_consec_zt", no_consec_zt, "binary")
    _emit_d2("d2_vol_gentle_bell_5d", gentle_vol_bell)
    _emit_d2("d2_vol_gentle_bell_1d", np.exp(-0.5 * ((np.clip(spk1_e, 0.2, 6.0) - 1.7) / 0.7) ** 2).astype(np.float32))
    _emit_d2("d2_vol_gentle_flag_5d", ((spk5_e >= 1.2) & (spk5_e <= 3.0)).astype(np.float32), "binary")
    _emit_d2("d2_vol_spk5_20", spk5_e)
    _emit_d2("d2_vol_spk5_60", ds["spk5_60_e"])
    _emit_d2("d2_vol_anti_blowoff_35x", -np.maximum(spk1_e - 3.5, 0.0).astype(np.float32))
    _emit_d2("d2_vol_nonyizi_x_gentle5", no_yizi20 * gentle_vol_bell)
    _emit_d2("d2_vol_nonyizi_x_gentle_x_r5pos", no_yizi20 * gentle_vol_bell * (r5_e > 0.02).astype(np.float32))
    _emit_d2("d2_vol_gentle_x_sw2_ldr10", no_yizi20 * gentle_vol_bell * rk_sw2_10)
    _emit_d2("d2_vol_gentle_x_sw2_hot", no_yizi20 * gentle_vol_bell * ds["rk_sw2_top5_r20"])
    _emit_d2("d2_vol_gentle_x_midcap", no_yizi20 * gentle_vol_bell * mid_50_200)
    _emit_d2("d2_vol_gentle_x_corecap", no_yizi20 * gentle_vol_bell * core_200_800)
    _emit_d2("d2_vol_neg_zt20_excess", -np.maximum(ds["zt20_e"] - 3.0, 0.0), "discrete")
    _emit_d2("d2_vol_clv_5d_x_gentle", ds["clv5_e"] * gentle_vol_bell)
    del no_consec_zt, spk1_e, rk_sw2_10, r5_e
    ds._lru.clear(); gc.collect()

    # 4) Moving average bullish alignment + shrinking-vol pullback support (16 factors)
    ac_e = ds["ac_e"]
    ma5 = ds["ma5_e"]
    ma10 = ds["ma10_e"]
    ma20 = ds["ma20_e"]
    ma60 = ds["ma60_e"]

    bull_ma_cnt = ((ac_e > ma5).astype(np.float32) + (ma5 > ma10).astype(np.float32) + (ma10 > ma20).astype(np.float32) + (ma20 > ma60).astype(np.float32))
    bull_ma_perfect = ((ma5 > ma10) & (ma10 > ma20) & (ma20 > ma60)).astype(np.float32)
    bias_ma10 = (ac_e / np.maximum(ma10, 1e-6) - 1.0).astype(np.float32)
    near_ma10 = ((ac_e >= 0.975 * ma10) & (ac_e <= 1.035 * ma10)).astype(np.float32)
    near_ma5 = ((ac_e >= 0.98 * ma5) & (ac_e <= 1.025 * ma5)).astype(np.float32)
    pullback_ma10_soft = ((ma10 > ma20) & (ac_e >= 0.97 * ma20)).astype(np.float32) * np.exp(-0.5 * (bias_ma10 / 0.03) ** 2).astype(np.float32) * np.clip(1.1 - spk5_e, 0.0, 0.8).astype(np.float32)

    _emit_d2("d2_ma_bull_align_cnt", bull_ma_cnt, "discrete")
    _emit_d2("d2_ma_bull_perfect", bull_ma_perfect, "binary")
    _emit_d2("d2_ma10_slope5", ds["ma10_slp5_e"])
    _emit_d2("d2_ma20_slope10", ds["ma20_slp10_e"])
    _emit_d2("d2_ma_bias_10", bias_ma10)
    _emit_d2("d2_ma_bias_20", (ac_e / np.maximum(ma20, 1e-6) - 1.0).astype(np.float32))
    _emit_d2("d2_ma_pullback_10_shrink", ((ma10 > ma20) & (ma20 > ma60) & (near_ma10 > 0) & (spk5_e < 0.90) & (ds["r3_e"] <= 0.01)).astype(np.float32), "binary")
    _emit_d2("d2_ma_pullback_10_soft", pullback_ma10_soft)
    _emit_d2("d2_ma_pullback_5_shrink", ((ma5 > ma10) & (ma10 > ma20) & (near_ma5 > 0) & (spk5_e < 0.90)).astype(np.float32), "binary")
    _emit_d2("d2_ma_bull_x_dry_pull", bull_ma_perfect * np.clip(1.0 - spk5_e, -0.5, 0.7).astype(np.float32))
    _emit_d2("d2_ma_bull_x_sw2_ldr20", bull_ma_perfect * rk_sw2_20)
    _emit_d2("d2_ma_bull_x_midcap", bull_ma_cnt * mid_50_200)
    _emit_d2("d2_ma_bull_x_corecap", bull_ma_cnt * core_200_800)
    _emit_d2("d2_ma_pullback_x_sw2_hot", pullback_ma10_soft * ds["rk_sw2_top5_r20"])
    _emit_d2("d2_ma_pullback_x_bell100", pullback_ma10_soft * bell_mid100)
    _emit_d2("d2_ma_anti_upper_shadow_5d", -ds["ush5_e"])
    del ma5, ma10, ma20, ma60, bull_ma_cnt, bull_ma_perfect, bias_ma10, near_ma10, near_ma5, pullback_ma10_soft, spk5_e, rk_sw2_20
    ds._lru.clear(); gc.collect()

    # 5) Breakout strength over 60d / 120d / 250d highs (14 factors)
    dist_hi60 = (ac_e / np.maximum(ds["hi60_e"], 1e-6)).astype(np.float32)
    _emit_d2("d2_brk_dist_hi60", dist_hi60)
    _emit_d2("d2_brk_fresh_hi60", ds["brk_fresh60_e"], "binary")
    _emit_d2("d2_brk_str_60d", ds["brk_str60_e"])
    _emit_d2("d2_brk_hi60_x_gentle_vol", dist_hi60 * gentle_vol_bell * no_yizi20)
    _emit_d2("d2_brk_hi60_x_ex_sw2_20", cs_rank_pct(dist_hi60, trad_e) * cs_rank_pct(ds["d2_ex_sw2_20"], trad_e))
    del dist_hi60; ds._lru.clear(); gc.collect()

    dist_hi120 = (ac_e / np.maximum(ds["hi120_e"], 1e-6)).astype(np.float32)
    _emit_d2("d2_brk_dist_hi120", dist_hi120)
    _emit_d2("d2_brk_fresh_hi120", ds["brk_fresh120_e"], "binary")
    _emit_d2("d2_brk_hi120_x_gentle_vol", dist_hi120 * gentle_vol_bell * no_yizi20)
    _emit_d2("d2_brk_hi120_x_sw2_surge", cs_rank_pct(dist_hi120, trad_e) * ds["rk_sw2_sh_surge"])
    del dist_hi120; ds._lru.clear(); gc.collect()

    dist_hi250 = (ac_e / np.maximum(ds["hi250_e"], 1e-6)).astype(np.float32)
    _emit_d2("d2_brk_dist_hi250", dist_hi250)
    _emit_d2("d2_brk_fresh_hi250", ds["brk_fresh250_e"], "binary")
    _emit_d2("d2_brk_str_250d", ds["brk_str250_e"])
    _emit_d2("d2_brk_hi250_x_gentle_vol", dist_hi250 * gentle_vol_bell * no_yizi20)
    _emit_d2("d2_brk_hi250_x_core350", dist_hi250 * bell_core350)

    del ac_e, dist_hi250, gentle_vol_bell, no_yizi20, bell_mid100, bell_core350, mid_50_200, core_200_800
    ds._lru.clear(); gc.collect()
    check_mem("Part1_Domain2")


def _build_out_idx(args, ctx: dict) -> np.ndarray | None:
    if args.mode == "slice":
        base = np.load(W2A_DIR / "s2_w2a_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        if args.cutoff:
            u_dates = u_dates[u_dates <= args.cutoff]
        return np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
    if args.t_start >= 0:
        t0_i = max(0, args.t_start)
        t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        return np.arange(t0_i, t1_i, dtype=np.int32)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", choices=("all", "store", "d1", "d2"), default="all")
    ap.add_argument("--deps-dir", default="")
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None

    if args.stage == "all":
        deps_dir = Path(args.deps_dir) if args.deps_dir else Path(tempfile.mkdtemp(prefix="_tmp_p1_deps_", dir=str(W2A_DIR)))
        deps_dir.mkdir(parents=True, exist_ok=True)
        try:
            base_cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", args.mode, "--out-dir", args.out_dir, "--deps-dir", str(deps_dir),
                "--t-start", str(args.t_start), "--t-end", str(args.t_end),
            ]
            if cutoff:
                base_cmd.extend(["--cutoff", cutoff])
            if args.keep_json:
                base_cmd.extend(["--keep-json", args.keep_json])

            keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
            need_d1 = (keep_names is None) or any(f.startswith("d1_") for f in keep_names)
            need_d2 = (keep_names is None) or any(f.startswith("d2_") for f in keep_names)

            subprocess.run([*base_cmd, "--stage", "store"], check=True)
            merged: list[dict] = []
            # In cache_selected mode, d2 still needs d1's shared rank/bcast intermediates unless we also run d1
            if need_d1 or need_d2:
                subprocess.run([*base_cmd, "--stage", "d1"], check=True)
                p_d1 = deps_dir / "_reg_d1.json"
                if p_d1.exists():
                    merged.extend(json.load(open(p_d1, encoding="utf-8")))
            if need_d2:
                subprocess.run([*base_cmd, "--stage", "d2"], check=True)
                p_d2 = deps_dir / "_reg_d2.json"
                if p_d2.exists():
                    merged.extend(json.load(open(p_d2, encoding="utf-8")))

            if args.mode == "slice" and cutoff is None:
                with open(W2A_DIR / "_part1_manifest.json", "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
            print(f"[S2-Part1 DONE] {len(merged)} factors ({args.mode}, cutoff={cutoff or 'full'}) in {time.time()-t0:.1f}s", flush=True)
        finally:
            if not args.deps_dir:
                shutil.rmtree(deps_dir, ignore_errors=True)
        return

    assert args.deps_dir, "--deps-dir required for sub-stage"
    ctx = load_grid_context(cutoff=cutoff)
    out_idx = _build_out_idx(args, ctx)
    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode,
        out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx if args.mode == "slice" else None,
        keep_names=keep_names,
        cutoff_tag=ctx["cutoff"],
    )

    with DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2) as ds:
        if args.stage == "store":
            _stage_store(ctx, ds, out_idx)
        elif args.stage == "d1":
            _build_domain1(ctx, collector, ds, out_idx)
            with open(Path(args.deps_dir) / "_reg_d1.json", "w", encoding="utf-8") as f:
                json.dump(collector.registry, f, ensure_ascii=False, indent=2)
        elif args.stage == "d2":
            _build_domain2(ctx, collector, ds)
            with open(Path(args.deps_dir) / "_reg_d2.json", "w", encoding="utf-8") as f:
                json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
