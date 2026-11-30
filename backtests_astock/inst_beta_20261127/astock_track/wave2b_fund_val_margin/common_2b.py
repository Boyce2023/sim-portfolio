#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
common_2b.py
Shared low-RSS mmap utilities, cross-sectional & within-SW2/SW3 grouped percentile rankers,
and factor manifest helpers for Wave 2B.
ZERO yfinance, ZERO akshare.
"""
from __future__ import annotations
import os, sys, gc, json, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert "yfinance" not in sys.modules, "D12 VIOLATION"
assert "akshare" not in sys.modules, "FORBIDDEN akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA = f"{ROOT}/sim-portfolio/data"
PATCH = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
OUT_ROOT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1900.0):
    mb = rss_mb()
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb} MB at {tag}")
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)


def get_eval_slice(mmap_dir: str):
    dates_all = np.load(f"{mmap_dir}/raw/dates.npy")
    tickers = np.load(f"{mmap_dir}/raw/tickers.npy")
    codes = np.load(f"{mmap_dir}/raw/codes.npy")
    ev_mask = dates_all >= "2015-01-05"
    i0 = int(np.flatnonzero(ev_mask)[0])
    T_all = len(dates_all)
    T_e = T_all - i0
    return dates_all, tickers, codes, i0, T_all, T_e


def save_eval_factor(fac_dir: str, name: str, mat_full: np.ndarray, i0: int):
    """Slice [i0:] and save float32 uncompressed .npy."""
    arr = np.asarray(mat_full[i0:], dtype=np.float32)
    np.save(f"{fac_dir}/{name}.npy", arr)


def cs_rank_pct(mat: np.ndarray, active_mask: np.ndarray, min_n: int = 12) -> np.ndarray:
    """Cross-sectional percentile rank in (0, 1] over active & finite stocks per day."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]))
        k = len(cols)
        if k >= min_n:
            out[t, cols] = (rankdata(mat[t, cols], method="average") / float(k)).astype(np.float32)
    return out


def grouped_rank_pct_vec(g: np.ndarray, v: np.ndarray, min_peers: int = 3) -> np.ndarray:
    """
    Pure-NumPy tie-averaged percentile rank within integer group IDs g for 1D day vector v.
    Matches pandas Series(v).groupby(g).rank(pct=True) with min_peers filter.
    """
    n = len(v)
    res = np.full(n, np.nan, dtype=np.float32)
    if n < min_peers:
        return res
    ord_idx = np.lexsort((v, g))
    gs = g[ord_idx]
    vs = v[ord_idx]
    # Group boundaries
    g_brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    g_starts = np.concatenate(([0], g_brk))
    g_ends = np.concatenate((g_brk, [n]))
    g_lens = g_ends - g_starts
    # Map each sorted element to its group start & group size
    g_id_per_elem = np.repeat(np.arange(len(g_starts)), g_lens)
    elem_glen = g_lens[g_id_per_elem]
    elem_gstart = g_starts[g_id_per_elem]
    # 1-based ordinal rank within group
    ord_rank = (np.arange(n, dtype=np.float64) - elem_gstart) + 1.0

    # Average ties where both g and v match
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (gs[1:] == gs[:-1]) & (vs[1:] == vs[:-1])
    if np.any(same_prev):
        # Run boundaries of identical (g, v)
        tie_starts = np.flatnonzero(~same_prev)
        tie_ends = np.concatenate((tie_starts[1:], [n]))
        # Prefix sum of ord_rank
        cs = np.concatenate(([0.0], np.cumsum(ord_rank)))
        tie_means = (cs[tie_ends] - cs[tie_starts]) / (tie_ends - tie_starts)
        avg_rank = np.repeat(tie_means, tie_ends - tie_starts)
    else:
        avg_rank = ord_rank

    pct = np.where(elem_glen >= min_peers, avg_rank / elem_glen, np.nan).astype(np.float32)
    res[ord_idx] = pct
    return res


def within_sw_rank_pct(mat: np.ndarray, sw_mat: np.ndarray, active_mask: np.ndarray,
                       unk_id: int = -1, min_peers: int = 3) -> np.ndarray:
    """Compute daily within-SW2/SW3 percentile rank over active_mask & valid values (excluding '未知')."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]) & (sw_mat[t] != unk_id))
        if len(cols) >= min_peers:
            out[t, cols] = grouped_rank_pct_vec(sw_mat[t, cols].astype(np.int32), mat[t, cols].astype(np.float64), min_peers=min_peers)
    return out


def register_factors(manifest_path: str, family: str, items: list[dict]):
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"candidates": []}
    existing = {x["factor"]: idx for idx, x in enumerate(data["candidates"])}
    for it in items:
        it["family"] = family
        if it["factor"] in existing:
            data["candidates"][existing[it["factor"]]] = it
        else:
            existing[it["factor"]] = len(data["candidates"])
            data["candidates"].append(it)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
