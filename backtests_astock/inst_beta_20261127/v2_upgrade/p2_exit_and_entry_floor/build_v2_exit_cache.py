#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_v2_exit_cache.py
Strictly causal (zero lookahead) float32 cache for InstBeta V2.0 Exit Engine:
1) Chain-linked PIT SW3 (421) and SW2 (132 fallback) sub-industry indices + MA10 / MA20
2) Strict pre-t 20d turnover surge ratio (turn[t] / mean(turn[t-20:t]))
3) Intraday Close Location Value CLV = (C - L) / (H - L) (limit-up safe)
4) CSI300 5-day return (for smart relative-weakness swap)
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

V1_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards"
sys.path.insert(0, V1_DIR)
from wave3_common import W2B_MMAP, CACHE_DIR as V1_CACHE, get_grid_meta, check_mem, rss_mb

P2_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/p2_exit_and_entry_floor"
V2_CACHE = f"{P2_DIR}/_cache"
os.makedirs(V2_CACHE, exist_ok=True)


def build_sw_indices(meta: dict) -> None:
    req = [
        f"{V2_CACHE}/sw3_idx.npy", f"{V2_CACHE}/sw3_ma10.npy", f"{V2_CACHE}/sw3_ma20.npy", f"{V2_CACHE}/sw3_cnt.npy",
        f"{V2_CACHE}/sw2_idx.npy", f"{V2_CACHE}/sw2_ma10.npy", f"{V2_CACHE}/sw2_ma20.npy", f"{V2_CACHE}/sw2_cnt.npy",
    ]
    if all(os.path.exists(p) for p in req):
        print("[v2_cache] SW3/SW2 index caches already exist.", flush=True)
        return

    t0 = time.time()
    i0 = meta["i0_2b"]
    T_e = meta["T_e"]
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    n_sw3 = len(vocab["sw3"]) + 1
    n_sw2 = len(vocab["sw2"]) + 1
    unk3 = int(vocab["unk3"])
    unk2 = int(vocab["unk2"])

    sw3 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0:]
    sw2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0:]
    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[i0:]
    r1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:]
    ldays = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0:]

    idx3 = np.ones((T_e, n_sw3), dtype=np.float64)
    cnt3 = np.zeros((T_e, n_sw3), dtype=np.int16)
    idx2 = np.ones((T_e, n_sw2), dtype=np.float64)
    cnt2 = np.zeros((T_e, n_sw2), dtype=np.int16)

    for t in range(T_e):
        # Use strictly established stocks (days_listed >= 20) trading on day t with finite ret_1d
        ok = ht[t] & (ldays[t] >= 20) & np.isfinite(r1d[t])
        cols = np.flatnonzero(ok)
        if len(cols) == 0:
            if t > 0:
                idx3[t] = idx3[t - 1]
                idx2[t] = idx2[t - 1]
            continue

        # Winsorize single-day extreme outliers (+/-31%) only for index aggregation stability
        rv = np.clip(r1d[t, cols].astype(np.float64), -0.31, 0.31)

        # SW3
        g3 = sw3[t, cols].astype(np.int32)
        m3 = (g3 >= 0) & (g3 < n_sw3) & (g3 != unk3)
        if m3.any():
            c3 = np.bincount(g3[m3], minlength=n_sw3)
            s3 = np.bincount(g3[m3], weights=rv[m3], minlength=n_sw3)
            cnt3[t] = np.minimum(c3, 32000).astype(np.int16)
            if t > 0:
                valid = c3 > 0
                mean_r3 = np.where(valid, s3 / np.maximum(c3, 1), 0.0)
                idx3[t] = idx3[t - 1] * (1.0 + mean_r3)
        elif t > 0:
            idx3[t] = idx3[t - 1]

        # SW2
        g2 = sw2[t, cols].astype(np.int32)
        m2 = (g2 >= 0) & (g2 < n_sw2) & (g2 != unk2)
        if m2.any():
            c2 = np.bincount(g2[m2], minlength=n_sw2)
            s2 = np.bincount(g2[m2], weights=rv[m2], minlength=n_sw2)
            cnt2[t] = np.minimum(c2, 32000).astype(np.int16)
            if t > 0:
                valid2 = c2 > 0
                mean_r2 = np.where(valid2, s2 / np.maximum(c2, 1), 0.0)
                idx2[t] = idx2[t - 1] * (1.0 + mean_r2)
        elif t > 0:
            idx2[t] = idx2[t - 1]

    def _save_ma(idx_arr: np.ndarray, cnt_arr: np.ndarray, prefix: str) -> None:
        df = pd.DataFrame(idx_arr)
        ma10 = df.rolling(10, min_periods=5).mean().to_numpy(dtype=np.float32)
        ma20 = df.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        np.save(f"{V2_CACHE}/{prefix}_idx.npy", idx_arr.astype(np.float32))
        np.save(f"{V2_CACHE}/{prefix}_ma10.npy", ma10)
        np.save(f"{V2_CACHE}/{prefix}_ma20.npy", ma20)
        np.save(f"{V2_CACHE}/{prefix}_cnt.npy", cnt_arr)

    _save_ma(idx3, cnt3, "sw3")
    _save_ma(idx2, cnt2, "sw2")
    del sw3, sw2, ht, r1d, ldays, idx3, cnt3, idx2, cnt2
    gc.collect()
    check_mem("SW3/SW2 indices")
    print(f"[v2_cache] Built SW3/SW2 indices in {time.time()-t0:.2f}s", flush=True)


def build_turn_clv_and_bm(meta: dict) -> None:
    req = [
        f"{V2_CACHE}/turn_ratio_pre20.npy",
        f"{V2_CACHE}/clv.npy",
        f"{V2_CACHE}/csi300_ret5.npy",
        f"{V2_CACHE}/ma_25.npy",
    ]
    if all(os.path.exists(p) for p in req):
        print("[v2_cache] turn_ratio_pre20, clv, csi300_ret5, ma_25 already exist.", flush=True)
        return

    t0 = time.time()
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    s0 = max(0, i0 - 30)
    off = i0 - s0

    if not os.path.exists(f"{V2_CACHE}/ma_25.npy"):
        ht_full = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[s0:]
        ac_full = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[s0:]
        ac_ff = pd.DataFrame(np.where(ht_full, ac_full, np.nan)).ffill().to_numpy(dtype=np.float32)
        ma25 = pd.DataFrame(ac_ff).rolling(25, min_periods=12).mean().to_numpy(dtype=np.float32)[off:]
        np.save(f"{V2_CACHE}/ma_25.npy", ma25)
        del ht_full, ac_full, ac_ff, ma25
        gc.collect()
        check_mem("ma_25")

    # 1) Strict pre-t 20d turnover ratio: turn[t] / mean(turn[t-20:t])
    ht_sl = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[s0:]
    turn_sl = np.load(f"{W2B_MMAP}/raw/turn.npy", mmap_mode="r")[s0:]
    t_clean = np.where(ht_sl & (turn_sl > 0) & np.isfinite(turn_sl), turn_sl, np.nan).astype(np.float32)
    # Shift by 1 so day t is strictly excluded from its own 20d average!
    t_pre20 = pd.DataFrame(t_clean).shift(1).rolling(20, min_periods=8).mean().to_numpy(dtype=np.float32)[off:]
    t_cur = t_clean[off:]
    turn_ratio = np.where((t_pre20 > 1e-8) & np.isfinite(t_cur), t_cur / t_pre20, np.nan).astype(np.float32)
    np.save(f"{V2_CACHE}/turn_ratio_pre20.npy", turn_ratio)
    del ht_sl, turn_sl, t_clean, t_pre20, t_cur, turn_ratio
    gc.collect()
    check_mem("turn_ratio_pre20")

    # 2) Intraday Close Location Value (CLV): (C - L) / (H - L)
    # Safe handling when H == L (e.g., one-word limit-up -> 1.0, limit-down -> 0.0)
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:]
    ah = np.load(f"{W2B_MMAP}/raw/adj_high.npy", mmap_mode="r")[i0:]
    al = np.load(f"{W2B_MMAP}/raw/adj_low.npy", mmap_mode="r")[i0:]
    r1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:]

    rng = (ah - al).astype(np.float32)
    flat_clv = np.where(r1d > 0.03, 1.0, np.where(r1d < -0.03, 0.0, 0.5)).astype(np.float32)
    clv = np.where(rng > 1e-6, np.clip((ac - al) / np.maximum(rng, 1e-6), 0.0, 1.0), flat_clv).astype(np.float32)
    np.save(f"{V2_CACHE}/clv.npy", clv)
    del ac, ah, al, r1d, rng, flat_clv, clv
    gc.collect()
    check_mem("clv")

    # 3) CSI300 5d return
    bm = np.load(f"{V1_CACHE}/benchmarks.npz")
    c300 = bm["csi300_close"].astype(np.float64)
    r5_bm = np.zeros(T_e, dtype=np.float32)
    r5_bm[5:] = (c300[5:] / np.maximum(c300[:-5], 1e-6) - 1.0).astype(np.float32)
    np.save(f"{V2_CACHE}/csi300_ret5.npy", r5_bm)
    print(f"[v2_cache] Built turn_ratio_pre20, clv, csi300_ret5 in {time.time()-t0:.2f}s", flush=True)


def main():
    meta = get_grid_meta()
    build_sw_indices(meta)
    build_turn_clv_and_bm(meta)
    print(f"[v2_cache ALL DONE] peak RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
