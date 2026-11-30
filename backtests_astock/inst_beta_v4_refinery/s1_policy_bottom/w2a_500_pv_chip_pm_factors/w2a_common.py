#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2a_common.py
Shared low-RSS (<2.0 GB) utilities, strict PIT grid alignment, cross-sectional & SW rankers,
and tie-aware Top-K / RankIC helpers for InstBeta V4 Strategy 1 Wave 2A.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
W2B_MMAP = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap"
W2B_RAW = W2B_MMAP / "raw"
V3_PM_DIR = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127"
S1_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W1_DIR = S1_ROOT / "w1_data_and_events"
RD029_DIR = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf"
W2A_DIR = S1_ROOT / "w2a_500_pv_chip_pm_factors"
TMP_SLICE_DIR = W2A_DIR / "_tmp_eval_slices"
TOP60_CACHE_DIR = W2A_DIR / "_cache/w2a_top60_factors"
S1_SHARED_TOP60 = S1_ROOT / "_cache/w2a_top60_factors"

COST_RT = 0.0030  # 30bps round-trip cost (buy + sell)
EVAL_START = "2016-01-04"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1900.0) -> float:
    mb = rss_mb()
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb} MB at {tag}")
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    return mb


def load_grid_context(cutoff: str | None = None) -> dict:
    """
    Load strictly truncated W2B_RAW grid metadata.
    When cutoff is given (e.g. '2024-12-31'), physically removes dates > cutoff AND stocks
    that had zero trades on or before cutoff, ensuring zero future columns/rows leak.
    """
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    codes_full = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers_full = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt_full = np.load(W2B_RAW / "board_type.npy")

    if cutoff is not None:
        t_end = int(np.searchsorted(dates_full, cutoff, side="right"))
        ht_tmp = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")[:t_end]
        col_keep = np.flatnonzero(ht_tmp.any(axis=0))
        del ht_tmp
    else:
        t_end = len(dates_full)
        col_keep = np.arange(len(codes_full), dtype=np.int32)

    dates_all = dates_full[:t_end]
    i16 = int(np.searchsorted(dates_all, EVAL_START, side="left"))
    dates_ev = dates_all[i16:]
    codes = codes_full[col_keep]
    tickers = tickers_full[col_keep]
    bt = bt_full[col_keep]

    return {
        "cutoff": cutoff or str(dates_all[-1]),
        "t_end": t_end,
        "i16": i16,
        "T_all": len(dates_all),
        "T_ev": len(dates_ev),
        "N": len(codes),
        "col_keep": col_keep,
        "dates_all": dates_all,
        "dates_ev": dates_ev,
        "codes": codes,
        "tickers": tickers,
        "bt": bt,
        "c6_to_j": {str(c): j for j, c in enumerate(codes)},
        "d_all_to_i": {str(d): i for i, d in enumerate(dates_all)},
        "d_ev_to_i": {str(d): i for i, d in enumerate(dates_ev)},
    }


def load_raw_slice(ctx: dict, name: str, eval_only: bool = False, out_idx: np.ndarray | None = None) -> np.ndarray:
    """Load a raw W2B array physically truncated to [:t_end, col_keep] (or [i16:t_end, col_keep][out_idx])."""
    mm = np.load(W2B_RAW / f"{name}.npy", mmap_mode="r")
    ck = ctx["col_keep"]
    if out_idx is not None:
        assert eval_only, "out_idx only valid when eval_only=True"
        rows = ctx["i16"] + out_idx
        if len(ck) == mm.shape[1]:
            return np.array(mm[rows], copy=True)
        return np.array(mm[np.ix_(rows, ck)], copy=True)
    r0 = ctx["i16"] if eval_only else 0
    r1 = ctx["t_end"]
    if len(ck) == mm.shape[1]:
        return np.array(mm[r0:r1], copy=True)
    return np.array(mm[r0:r1, ck], copy=True)


def sel_rows(mat: np.ndarray, out_idx: np.ndarray | None) -> np.ndarray:
    """Slice rows by out_idx if provided (slice mode), keeping full array when out_idx is None."""
    return mat if out_idx is None else mat[out_idx]


def lag_mat(arr: np.ndarray, k: int, fill_val: float = np.nan) -> np.ndarray:
    out = np.full_like(arr, fill_val)
    if k == 0:
        return arr.copy()
    if k < arr.shape[0]:
        out[k:] = arr[:-k]
    return out


def rolling_mean(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).mean().to_numpy(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).sum().to_numpy(np.float32)
    return out


def rolling_std(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(2, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).std(ddof=1).to_numpy(np.float32)
    return out


def rolling_max(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).max().to_numpy(np.float32)
    return out


def rolling_min(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).min().to_numpy(np.float32)
    return out


def rolling_median(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(2, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).median().to_numpy(np.float32)
    return out


def rolling_rank_pct(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(5, w // 3) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).rank(pct=True).to_numpy(np.float32)
    return out


def cs_rank_pct(mat: np.ndarray, active_mask: np.ndarray, min_n: int = 12) -> np.ndarray:
    """Vectorized daily cross-sectional percentile rank in (0, 1] over active & finite cells."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]))
        k = len(cols)
        if k >= min_n:
            out[t, cols] = (rankdata(mat[t, cols], method="average") / float(k)).astype(np.float32)
    return out


def grouped_rank_pct_vec(g: np.ndarray, v: np.ndarray, min_peers: int = 3) -> np.ndarray:
    n = len(v)
    res = np.full(n, np.nan, dtype=np.float32)
    if n < min_peers:
        return res
    ord_idx = np.lexsort((v, g))
    gs = g[ord_idx]
    vs = v[ord_idx]
    g_brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    g_starts = np.concatenate(([0], g_brk))
    g_ends = np.concatenate((g_brk, [n]))
    g_lens = g_ends - g_starts
    g_id_per_elem = np.repeat(np.arange(len(g_starts)), g_lens)
    elem_glen = g_lens[g_id_per_elem]
    elem_gstart = g_starts[g_id_per_elem]
    ord_rank = (np.arange(n, dtype=np.float64) - elem_gstart) + 1.0
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (gs[1:] == gs[:-1]) & (vs[1:] == vs[:-1])
    if np.any(same_prev):
        tie_starts = np.flatnonzero(~same_prev)
        tie_ends = np.concatenate((tie_starts[1:], [n]))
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
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]) & (sw_mat[t] != unk_id))
        if len(cols) >= min_peers:
            out[t, cols] = grouped_rank_pct_vec(sw_mat[t, cols].astype(np.int32), mat[t, cols].astype(np.float64), min_peers=min_peers)
    return out


class FactorCollector:
    """
    Collects factors one by one or in small batches.
    In `slice` mode, immediately slices `eval_ev_indices` (M_union x N) and writes to `_tmp_eval_slices/`
    so full (2647 x 5828) arrays never pile up in RAM!
    In `cache_selected` mode, writes full (T_ev x N) arrays ONLY for `keep_names` into `out_dir`.
    """
    def __init__(
        self,
        mode: str,
        out_dir: Path,
        eval_ev_indices: np.ndarray | None = None,
        keep_names: set[str] | None = None,
        cutoff_tag: str = "full",
    ):
        self.mode = mode  # "slice" or "cache_selected"
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.eval_ev_indices = eval_ev_indices
        self.keep_names = keep_names
        self.cutoff_tag = cutoff_tag
        self.registry: list[dict] = []

    def add(self, name: str, domain: str, mat_ev: np.ndarray, desc: str = "", granularity: str = "continuous") -> None:
        if self.keep_names is not None and name not in self.keep_names:
            return
        self.registry.append({
            "factor": name,
            "domain": domain,
            "desc": desc,
            "granularity": granularity,
        })
        if self.mode == "slice":
            assert self.eval_ev_indices is not None
            if mat_ev.shape[0] == len(self.eval_ev_indices):
                sl = np.asarray(mat_ev, dtype=np.float32)
            else:
                sl = np.asarray(mat_ev[self.eval_ev_indices], dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", sl)
        elif self.mode == "cache_selected":
            arr = np.asarray(mat_ev, dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", arr)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
