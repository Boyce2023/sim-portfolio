#!/opt/homebrew/bin/python3.13
"""
Thread 2 Core 3D Quantitative Engine:
1. Stock x Track x Multi-Horizon Strict PIT Cross-Correlation Tensor (Top-5 tracks/stock)
2. Track x Track x Multi-Horizon Strict PIT Cross-Correlation & Dynamic Mainline Clustering

Zero future leakage, zero yfinance, vectorized BLAS matrix ops, <2GB memory.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_pillar4_tape_pit import (  # noqa: E402
    DAILY_PATH,
    DELIST_PATH,
    FLOW_CHIP_PATH,
    HISTORY_START,
    SNAPSHOT_START,
    MarketPanel,
    _compute_upday_stats,
    _select_top_up_days,
    atomic_write_parquet,
)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DEFAULT_WORK_DIR = ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"
DEFAULT_OUT_DIR = ROOT / "sim-portfolio/data/mainline_master"

# (window_label, lower_key, lookback_days, top_k_updays, min_corr_obs, cluster_thresh)
CORR_WINDOWS: List[Tuple[str, str, int, int, int, float]] = [
    ("1M", "1m", 20, 5, 12, 0.58),
    ("3M", "3m", 60, 12, 28, 0.55),
    ("6M", "6m", 120, 20, 50, 0.50),
    ("1Y", "1y", 250, 30, 80, 0.48),
]


def blas_pearson_mat(
    X: np.ndarray, Y: np.ndarray, min_obs: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact pairwise-complete Pearson corr(X[:, i], Y[:, k]) via 6 BLAS matmuls."""
    Mx = np.isfinite(X).astype(np.float64)
    My = np.isfinite(Y).astype(np.float64)
    X0 = np.where(Mx > 0.5, X, 0.0)
    Y0 = np.where(My > 0.5, Y, 0.0)

    cnt = Mx.T @ My
    sxy = X0.T @ Y0
    sx = X0.T @ My
    sy = Mx.T @ Y0
    sxx = (X0 * X0).T @ My
    syy = Mx.T @ (Y0 * Y0)

    n = np.maximum(cnt, 1.0)
    cov = sxy - (sx * sy) / n
    vx = np.maximum(sxx - (sx * sx) / n, 0.0)
    vy = np.maximum(syy - (sy * sy) / n, 0.0)
    denom = np.sqrt(vx * vy)
    ok = (cnt >= float(min_obs)) & (denom > 1e-12)
    corr = np.full(cnt.shape, np.nan, dtype=np.float64)
    corr[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
    return corr, np.rint(cnt).astype(np.int32)


def blas_lead_lag_mat(Y: np.ndarray, min_obs: int) -> np.ndarray:
    """Compute K x K 1-day lead-lag matrix: corr(Y[:-1, a], Y[1:, b]) - transpose.
    Positive entry (a, b) means track_a leads track_b by 1 trading day.
    """
    if Y.shape[0] < max(min_obs, 11):
        K = Y.shape[1]
        return np.full((K, K), np.nan, dtype=np.float64)
    c_ab, _ = blas_pearson_mat(Y[:-1], Y[1:], min_obs=max(min_obs - 1, 10))
    return c_ab - c_ab.T


def _colwise_pearson_pairs(
    X: np.ndarray, Y: np.ndarray, min_obs: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized column-wise Pearson corr(X[:, m], Y[:, m]) for shape (W, M)."""
    valid = np.isfinite(X) & np.isfinite(Y)
    cnt = valid.sum(axis=0)
    Xv = np.where(valid, X, 0.0)
    Yv = np.where(valid, Y, 0.0)
    sx = Xv.sum(axis=0)
    sy = Yv.sum(axis=0)
    sxx = (Xv * Xv).sum(axis=0)
    syy = (Yv * Yv).sum(axis=0)
    sxy = (Xv * Yv).sum(axis=0)
    n = np.maximum(cnt, 1).astype(np.float64)
    cov = sxy - (sx * sy) / n
    vx = np.maximum(sxx - (sx * sx) / n, 0.0)
    vy = np.maximum(syy - (sy * sy) / n, 0.0)
    denom = np.sqrt(vx * vy)
    ok = (cnt >= min_obs) & (denom > 1e-12)
    corr = np.full(X.shape[1], np.nan, dtype=np.float64)
    corr[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
    return corr, cnt.astype(np.int32)


def compute_loo_curves(
    EC_win: np.ndarray,
    y_track: np.ndarray,
    cnt_track: np.ndarray,
    anchor_cols: np.ndarray,
) -> np.ndarray:
    """Exact O(1) leave-one-out track excess curves for anchor columns, shape (W, M)."""
    A = EC_win[:, anchor_cols]
    has_a = np.isfinite(A)
    y_ok = np.isfinite(y_track) & (cnt_track >= 3)
    new_cnt = cnt_track[:, None] - has_a.astype(np.int32)
    sum_all = np.where(y_ok, y_track * cnt_track.astype(np.float64), 0.0)[:, None]
    sum_loo = sum_all - np.where(has_a, A, 0.0)
    valid_loo = y_ok[:, None] & (new_cnt >= 3)
    return np.where(valid_loo, sum_loo / np.maximum(new_cnt, 1), np.nan)


def _score_upday_window(stats: Dict[str, np.ndarray], is_20cm: np.ndarray) -> np.ndarray:
    """Pure track up-day follow score in [0, 100] (no correlation double-counting)."""
    ex = stats["up_mean_ex"]
    win = stats["up_win_ex"]
    nv = np.maximum(stats["n_valid"], 1).astype(np.float64)
    has = np.isfinite(ex) & np.isfinite(win)
    s_ex = np.clip((ex + 0.005) / 0.045, 0.0, 1.0) * 40.0
    s_win = np.clip((win - 0.40) / 0.55, 0.0, 1.0) * 30.0
    s_ge5 = np.clip((stats["up_ge5_cnt"] / nv) / 0.50, 0.0, 1.0) * 20.0
    zt_rate = stats["true_zt_cnt"] / nv
    ge10_rate = stats["up_ge10_cnt"] / nv
    burst = np.where(is_20cm, np.maximum(zt_rate / 0.20, ge10_rate / 0.30), zt_rate / 0.25)
    s_zt = np.clip(burst, 0.0, 1.0) * 10.0
    return np.where(has, np.clip(s_ex + s_win + s_ge5 + s_zt, 0.0, 100.0), np.nan)


def blas_rolling_peak_20d(
    X: np.ndarray, Y: np.ndarray, win: int = 20, min_obs: int = 15
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized BLAS rolling 20d peak corr across all (N, K) simultaneously."""
    W, N = X.shape
    K = Y.shape[1]
    if W < win:
        return np.full((N, K), np.nan, dtype=np.float64), np.full((N, K), -1, dtype=np.int32)
    Mx = np.isfinite(X).astype(np.float64)
    My = np.isfinite(Y).astype(np.float64)
    X0 = np.where(Mx > 0.5, X, 0.0)
    Y0 = np.where(My > 0.5, Y, 0.0)
    X2 = X0 * X0
    Y2 = Y0 * Y0

    best_v = np.full((N, K), -2.0, dtype=np.float64)
    best_p = np.full((N, K), -1, dtype=np.int32)
    for t in range(W - win + 1):
        sl = slice(t, t + win)
        cnt = Mx[sl].T @ My[sl]
        sxy = X0[sl].T @ Y0[sl]
        sx = X0[sl].T @ My[sl]
        sy = Mx[sl].T @ Y0[sl]
        sxx = X2[sl].T @ My[sl]
        syy = Mx[sl].T @ Y2[sl]
        n = np.maximum(cnt, 1.0)
        cov = sxy - (sx * sy) / n
        vx = np.maximum(sxx - (sx * sx) / n, 0.0)
        vy = np.maximum(syy - (sy * sy) / n, 0.0)
        denom = np.sqrt(vx * vy)
        ok = (cnt >= float(min_obs)) & (denom > 1e-12)
        c = np.where(ok, np.clip(cov / np.where(ok, denom, 1.0), -1.0, 1.0), -2.0)
        better = c > best_v
        best_v = np.where(better, c, best_v)
        best_p = np.where(better, t + win - 1, best_p)

    has = best_v > -1.5
    return np.where(has, best_v, np.nan), np.where(has, best_p, -1).astype(np.int32)


def _rolling_peak_corr_pairs(
    X: np.ndarray, Y: np.ndarray, win: int = 20, min_obs: int = 15
) -> Tuple[np.ndarray, np.ndarray]:
    """Column-wise rolling peak Pearson corr(X[:, m], Y[:, m]) for shape (W, M)."""
    W, M = X.shape
    if W < win or M == 0:
        return np.full(M, np.nan, dtype=np.float64), np.full(M, -1, dtype=np.int32)
    valid = np.isfinite(X) & np.isfinite(Y)
    Xv = np.where(valid, X, 0.0)
    Yv = np.where(valid, Y, 0.0)

    def _cs(arr: np.ndarray) -> np.ndarray:
        return np.vstack([np.zeros((1, M), dtype=arr.dtype), np.cumsum(arr, axis=0)])

    c_cnt = _cs(valid.astype(np.int32))
    c_x, c_y = _cs(Xv), _cs(Yv)
    c_xx, c_yy, c_xy = _cs(Xv * Xv), _cs(Yv * Yv), _cs(Xv * Yv)

    cnt = c_cnt[win:] - c_cnt[:-win]
    sx, sy = c_x[win:] - c_x[:-win], c_y[win:] - c_y[:-win]
    sxx, syy = c_xx[win:] - c_xx[:-win], c_yy[win:] - c_yy[:-win]
    sxy = c_xy[win:] - c_xy[:-win]

    n = np.maximum(cnt, 1).astype(np.float64)
    cov = sxy - (sx * sy) / n
    vx = np.maximum(sxx - (sx * sx) / n, 0.0)
    vy = np.maximum(syy - (sy * sy) / n, 0.0)
    denom = np.sqrt(vx * vy)
    ok = (cnt >= min_obs) & (denom > 1e-12)
    c_roll = np.where(ok, np.clip(cov / np.where(ok, denom, 1.0), -1.0, 1.0), -2.0)

    best_pos = np.argmax(c_roll, axis=0)
    best_val = c_roll[best_pos, np.arange(M)]
    has = best_val > -1.5
    return np.where(has, best_val, np.nan), np.where(has, best_pos + win - 1, -1).astype(np.int32)


def _combine_upday_scores(
    s1m: np.ndarray, s3m: np.ndarray, s6m: np.ndarray, win1m: np.ndarray
) -> np.ndarray:
    """Combine 1M/3M/6M track up-day follow scores into [0, 100] with fresh-wave boost."""
    w_sum = np.zeros_like(s6m)
    v_sum = np.zeros_like(s6m)
    for arr, wt in ((s6m, 0.45), (s3m, 0.35), (s1m, 0.20)):
        ok = np.isfinite(arr)
        w_sum += np.where(ok, wt, 0.0)
        v_sum += np.where(ok, arr * wt, 0.0)
    steady = np.where(w_sum > 0, v_sum / np.maximum(w_sum, 1e-9), np.nan)
    fresh31 = np.where(np.isfinite(s3m) & np.isfinite(s1m), 0.95 * (0.60 * s3m + 0.40 * s1m), -1.0)
    fresh1 = np.where(np.isfinite(s1m) & (np.nan_to_num(win1m, nan=0.0) >= 0.75), 0.88 * s1m, -1.0)
    return np.where(
        np.isfinite(steady),
        np.clip(np.maximum(steady, np.maximum(fresh31, fresh1)), 0.0, 100.0),
        np.nan,
    )


def compute_stock_track_matrices(
    EC_win: np.ndarray,
    R_win: np.ndarray,
    E_win: np.ndarray,
    LD_win: np.ndarray,
    ST_win: np.ndarray,
    is_20cm_act: np.ndarray,
    Y_win: np.ndarray,
    C_win: np.ndarray,
    anchor_local_by_k: List[np.ndarray],
    dates_win: List[str],
) -> Dict[str, np.ndarray]:
    """Compute all (N, K) correlation, rolling-peak, and up-day follow matrices."""
    W_max, N = EC_win.shape
    K = Y_win.shape[1]

    loo_by_k: List[Optional[np.ndarray]] = []
    for k in range(K):
        cols = anchor_local_by_k[k]
        if len(cols) > 0:
            loo_by_k.append(compute_loo_curves(EC_win, Y_win[:, k], C_win[:, k], cols))
        else:
            loo_by_k.append(None)

    res: Dict[str, np.ndarray] = {}
    for _, w_key, w_len, _, min_c, _ in CORR_WINDOWS:
        wl = min(w_len, W_max)
        st = W_max - wl
        corr_w, _ = blas_pearson_mat(EC_win[st:], Y_win[st:], min_obs=min_c)
        for k in range(K):
            cols = anchor_local_by_k[k]
            if len(cols) > 0 and loo_by_k[k] is not None:
                c_loo, _ = _colwise_pearson_pairs(EC_win[st:, cols], loo_by_k[k][st:], min_c)
                corr_w[cols, k] = c_loo
        res[f"corr_{w_key}"] = corr_w

    s_up = {k: np.full((N, K), np.nan, dtype=np.float64) for k in ("1m", "3m", "6m")}
    up_ex_3m = np.full((N, K), np.nan, dtype=np.float64)
    up_win_3m = np.full((N, K), np.nan, dtype=np.float64)
    up_win_1m = np.full((N, K), np.nan, dtype=np.float64)
    up_ex_6m = np.full((N, K), np.nan, dtype=np.float64)
    up_win_6m = np.full((N, K), np.nan, dtype=np.float64)

    w6 = min(120, W_max)
    s6 = W_max - w6
    peak_20d, pk_rel = blas_rolling_peak_20d(EC_win[s6:], Y_win[s6:], win=20, min_obs=15)
    peak_pos = np.where(pk_rel >= 0, s6 + pk_rel, -1).astype(np.int32)

    for k in range(K):
        yk = Y_win[:, k]
        cols = anchor_local_by_k[k]
        yloo = loo_by_k[k]
        if len(cols) > 0 and yloo is not None:
            pv_l, pp_l = _rolling_peak_corr_pairs(EC_win[s6:, cols], yloo[s6:], win=20, min_obs=15)
            peak_20d[cols, k] = pv_l
            peak_pos[cols, k] = np.where(pp_l >= 0, s6 + pp_l, -1).astype(np.int32)

        for _, w_key, w_len, top_k, _, _ in CORR_WINDOWS[:3]:
            st = W_max - min(w_len, W_max)
            up_rel = _select_top_up_days(yk[st:], top_k)
            if len(up_rel) > 0:
                ua = st + up_rel
                m_u = max(2, min(4, len(up_rel) // 3))
                stats = _compute_upday_stats(R_win[ua], E_win[ua], LD_win[ua], ST_win[ua], is_20cm_act, m_u)
            else:
                stats = _compute_upday_stats(R_win[:0], E_win[:0], LD_win[:0], ST_win[:0], is_20cm_act, 999)
            if len(cols) > 0 and yloo is not None:
                for m_idx, col in enumerate(cols):
                    ul = _select_top_up_days(yloo[st:, m_idx], top_k)
                    if len(ul) > 0:
                        ual = st + ul
                        mu_l = max(2, min(4, len(ul) // 3))
                        stl = _compute_upday_stats(
                            R_win[ual, col:col+1], E_win[ual, col:col+1],
                            LD_win[ual, col:col+1], ST_win[ual, col:col+1],
                            is_20cm_act[col:col+1], mu_l,
                        )
                        for fld, val in stl.items():
                            stats[fld][col] = val[0]
            s_up[w_key][:, k] = _score_upday_window(stats, is_20cm_act)
            if w_key == "1m":
                up_win_1m[:, k] = stats["up_win_ex"]
            elif w_key == "3m":
                up_ex_3m[:, k], up_win_3m[:, k] = stats["up_mean_ex"], stats["up_win_ex"]
            elif w_key == "6m":
                up_ex_6m[:, k], up_win_6m[:, k] = stats["up_mean_ex"], stats["up_win_ex"]

    res["peak_20d_corr"] = peak_20d
    res["peak_20d_pos"] = peak_pos
    res["upday_follow_score"] = _combine_upday_scores(s_up["1m"], s_up["3m"], s_up["6m"], up_win_1m)
    res["up_mean_ex_3m"], res["up_win_ex_3m"] = up_ex_3m, up_win_3m
    res["up_mean_ex_6m"], res["up_win_ex_6m"] = up_ex_6m, up_win_6m
    res["up_win_ex_1m"] = up_win_1m
    return res


def deterministic_upgma_clusters(
    corr_mat: np.ndarray,
    track_ids: List[str],
    track_names: List[str],
    valid_mask: np.ndarray,
    merge_thresh: float,
    max_cluster_size: int = 8,
) -> Tuple[Dict[int, str], Dict[int, float], Dict[int, int], Dict[int, str], str]:
    """Deterministic average-linkage (UPGMA) dynamic mainline clustering on KxK tracks."""
    valid_idx = [i for i in range(len(track_ids)) if bool(valid_mask[i])]
    clusters: List[List[int]] = [[i] for i in valid_idx]

    def _pair_avg(c1: List[int], c2: List[int]) -> float:
        sub = corr_mat[np.ix_(c1, c2)]
        if not np.all(np.isfinite(sub)):
            return -2.0
        return float(np.mean(sub))

    def _intra_stats(c: List[int]) -> Tuple[float, float]:
        if len(c) <= 1:
            return 1.0, 1.0
        sub = corr_mat[np.ix_(c, c)]
        tri = sub[np.triu_indices(len(c), k=1)]
        if not np.all(np.isfinite(tri)):
            return -2.0, -2.0
        return float(np.mean(tri)), float(np.min(tri))

    min_pair_floor = merge_thresh - 0.12
    while len(clusters) > 1:
        best_val = -2.0
        best_tie: Tuple[str, str] = ("~", "~")
        best_pair: Optional[Tuple[int, int]] = None
        m = len(clusters)
        for a in range(m):
            ta = min(track_ids[u] for u in clusters[a])
            for b in range(a + 1, m):
                if len(clusters[a]) + len(clusters[b]) > max_cluster_size:
                    continue
                avg_c = _pair_avg(clusters[a], clusters[b])
                if avg_c < merge_thresh:
                    continue
                tb = min(track_ids[u] for u in clusters[b])
                tie = (ta, tb) if ta <= tb else (tb, ta)
                if (avg_c > best_val + 1e-12) or (abs(avg_c - best_val) <= 1e-12 and tie < best_tie):
                    merged = clusters[a] + clusters[b]
                    m_avg, m_min = _intra_stats(merged)
                    if m_avg >= merge_thresh and m_min >= min_pair_floor:
                        best_val, best_tie, best_pair = avg_c, tie, (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        clusters[a] = sorted(clusters[a] + clusters[b], key=lambda u: track_ids[u])
        clusters.pop(b)

    scored = []
    for c in clusters:
        c_sorted = sorted(c, key=lambda u: track_ids[u])
        avg_c, _ = _intra_stats(c_sorted)
        scored.append((c_sorted, avg_c, track_ids[c_sorted[0]]))
    scored.sort(key=lambda x: (-(1 if len(x[0]) >= 2 else 0), -round(x[1], 8), -len(x[0]), x[2]))

    cid_map: Dict[int, str] = {}
    cavg_map: Dict[int, float] = {}
    csize_map: Dict[int, int] = {}
    cmem_map: Dict[int, str] = {}
    summary_parts: List[str] = []
    for rank, (c_sorted, avg_c, _) in enumerate(scored, start=1):
        cid = f"C{rank:02d}"
        mem_csv = ",".join(track_names[u] for u in c_sorted)
        for u in c_sorted:
            cid_map[u] = cid
            cavg_map[u] = round(avg_c, 4)
            csize_map[u] = len(c_sorted)
            cmem_map[u] = mem_csv
        if len(c_sorted) >= 2 and len(summary_parts) < 12:
            names_str = "+".join(track_names[u] for u in c_sorted)
            summary_parts.append(f"{cid}(r={avg_c:.2f}): {names_str}")

    summary = " | ".join(summary_parts) if summary_parts else "NO_STRONG_CLUSTER"
    return cid_map, cavg_map, csize_map, cmem_map, summary


def compute_track_track_snapshot(
    as_of_date: str,
    Y_win: np.ndarray,
    track_ids: List[str],
    track_names: List[str],
    l1_ids: List[str],
    l1_names: List[str],
    anchor_sets: List[Set[str]],
    cross_l1_min_abs_corr: float = 0.25,
) -> List[Dict[str, object]]:
    """Compute sparse long-form Track x Track x Window correlation & dynamic cluster rows."""
    W_max, K = Y_win.shape
    overlap = np.zeros((K, K), dtype=np.int32)
    for a in range(K):
        sa = anchor_sets[a]
        if not sa:
            continue
        for b in range(a + 1, K):
            ov = len(sa & anchor_sets[b])
            overlap[a, b] = ov
            overlap[b, a] = ov

    rows: List[Dict[str, object]] = []
    for w_label, _, w_len, top_k, min_c, c_thresh in CORR_WINDOWS:
        wl = min(w_len, W_max)
        Yw = Y_win[W_max - wl :]
        corr_mat, cnt_mat = blas_pearson_mat(Yw, Yw, min_obs=min_c)
        ll_mat = blas_lead_lag_mat(Yw, min_obs=min_c)

        # Symmetric conditional co-up rate on each track's top-K up-days
        cond_up = np.full((K, K), np.nan, dtype=np.float64)
        for a in range(K):
            up_a = _select_top_up_days(Yw[:, a], top_k)
            if len(up_a) < 2:
                continue
            sub = Yw[up_a]  # (U, K)
            fin = np.isfinite(sub)
            n_fin = fin.sum(axis=0)
            pos = (fin & (sub > 0.0)).sum(axis=0)
            ok = n_fin >= 2
            cond_up[a, ok] = pos[ok] / n_fin[ok].astype(np.float64)
        co_up = 0.5 * (cond_up + cond_up.T)

        valid_track = np.isfinite(np.diag(corr_mat))
        cid_map, cavg_map, csize_map, cmem_map, dyn_summary = deterministic_upgma_clusters(
            corr_mat, track_ids, track_names, valid_track, merge_thresh=c_thresh
        )

        for a in range(K):
            for b in range(a + 1, K):
                c_val = corr_mat[a, b]
                if not np.isfinite(c_val):
                    continue
                same_l1 = l1_ids[a] == l1_ids[b]
                if (not same_l1) and (abs(c_val) < cross_l1_min_abs_corr):
                    continue
                ca = cid_map.get(a, "C00")
                cb = cid_map.get(b, "C00")
                same_cl = bool(ca and ca == cb)
                cluster_id = ca if same_cl else f"{ca}|{cb}"
                cluster_members = (
                    cmem_map.get(a, track_names[a])
                    if same_cl
                    else f"{track_names[a]}({ca})|{track_names[b]}({cb})"
                )
                rows.append({
                    "as_of_date": as_of_date,
                    "window": w_label,
                    "l1_a": l1_ids[a],
                    "l1_a_name": l1_names[a],
                    "track_a": track_ids[a],
                    "track_a_name": track_names[a],
                    "l1_b": l1_ids[b],
                    "l1_b_name": l1_names[b],
                    "track_b": track_ids[b],
                    "track_b_name": track_names[b],
                    "same_l1": same_l1,
                    "corr": np.float32(round(float(c_val), 6)),
                    "co_up_rate": np.float32(round(float(co_up[a, b]), 6)) if np.isfinite(co_up[a, b]) else np.float32(np.nan),
                    "lead_lag_1d": np.float32(round(float(ll_mat[a, b]), 6)) if np.isfinite(ll_mat[a, b]) else np.float32(np.nan),
                    "n_obs": np.int32(cnt_mat[a, b]),
                    "anchor_overlap_cnt": np.int16(overlap[a, b]),
                    "cluster_id": cluster_id,
                    "cluster_members": cluster_members,
                    "same_dynamic_cluster": same_cl,
                    "cluster_a_id": ca,
                    "cluster_b_id": cb,
                    "cluster_a_avg_corr": np.float32(cavg_map.get(a, np.nan)),
                    "cluster_a_size": np.int16(csize_map.get(a, 0)),
                    "dynamic_mainline_summary": dyn_summary,
                })
    return rows


def load_taxonomy_l2_map(taxonomy_path: Path) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    """Load canonical sorted L2 track list and metadata from mainline_taxonomy_v1.json."""
    with open(taxonomy_path, "r", encoding="utf-8") as f:
        tax = json.load(f)
    meta: Dict[str, Dict[str, str]] = {}
    for m in tax["mainlines"]:
        l1_id = str(m["l1_id"])
        l1_name = str(m["l1_name"])
        for sub in m.get("subsectors", []):
            l2_id = str(sub["l2_id"])
            l2_name = str(sub["l2_name"])
            meta[l2_id] = {
                "l1_id": l1_id,
                "l1_name": l1_name,
                "l2_id": l2_id,
                "l2_name": l2_name,
            }
    return sorted(meta.keys()), meta


def load_pit_fund_coverage(
    p1_path: Path,
    p2_path: Path,
    truncate_date: Optional[str],
    fund_thresh: float = 15.0,
) -> Tuple[Dict[str, Set[Tuple[str, str]]], Dict[str, Set[Tuple[str, str]]]]:
    """Build per-snapshot PIT lookup of fundamental/sellside-covered (code6, l1_id/l2_id)."""
    cov_l1: Dict[str, Set[Tuple[str, str]]] = {}
    cov_l2: Dict[str, Set[Tuple[str, str]]] = {}

    sources = [
        (p1_path, "fund_score"),
        (p2_path, "sell_score"),
    ]
    for path, score_col in sources:
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["as_of_date", "code6", "l1_id", "l2_id", score_col])
        df["as_of_date"] = df["as_of_date"].astype(str)
        if truncate_date:
            df = df[df["as_of_date"] <= truncate_date]
        df = df[df[score_col].fillna(0.0) >= fund_thresh]
        for dt, grp in df.groupby("as_of_date", sort=False):
            s1 = cov_l1.setdefault(str(dt), set())
            s2 = cov_l2.setdefault(str(dt), set())
            codes = grp["code6"].astype(str).tolist()
            l1s = grp["l1_id"].astype(str).tolist()
            l2s = grp["l2_id"].astype(str).tolist()
            for c, l1, l2 in zip(codes, l1s, l2s):
                s1.add((c, l1))
                if l2:
                    s2.add((c, l2))
        del df
    return cov_l1, cov_l2


def build_stock_track_top5_df(
    as_of_date: str,
    act_codes: np.ndarray,
    act_is_delisted: np.ndarray,
    act_is_st_last: np.ndarray,
    act_amt_20d: np.ndarray,
    track_ids: List[str],
    track_names: List[str],
    l1_ids: List[str],
    l1_names: List[str],
    dates_win: List[str],
    mats: Dict[str, np.ndarray],
    cov_l1_snap: Set[Tuple[str, str]],
    cov_l2_snap: Set[Tuple[str, str]],
    top_k_tracks: int = 5,
) -> pd.DataFrame:
    """Select deterministic Top-K tracks per active stock and build typed DataFrame."""
    c1m, c3m, c6m, c1y = mats["corr_1m"], mats["corr_3m"], mats["corr_6m"], mats["corr_1y"]
    pk20, pk_pos = mats["peak_20d_corr"], mats["peak_20d_pos"]
    up_sc = mats["upday_follow_score"]
    up_ex3, up_w3 = mats["up_mean_ex_3m"], mats["up_win_ex_3m"]
    up_ex6, up_w6 = mats["up_mean_ex_6m"], mats["up_win_ex_6m"]
    up_w1 = mats["up_win_ex_1m"]
    N, K = c1m.shape

    w_sum = np.zeros((N, K), dtype=np.float64)
    v_sum = np.zeros((N, K), dtype=np.float64)
    for arr, wt in ((c6m, 0.35), (c3m, 0.35), (c1m, 0.15), (c1y, 0.15)):
        ok = np.isfinite(arr)
        w_sum += np.where(ok, wt, 0.0)
        v_sum += np.where(ok, arr * wt, 0.0)
    c_steady = np.where(w_sum > 0.0, v_sum / np.maximum(w_sum, 1e-9), np.nan)
    c_fresh = np.where(
        np.isfinite(c1m) & np.isfinite(c3m),
        0.55 * c1m + 0.45 * c3m,
        np.where(np.isfinite(c1m) & (np.nan_to_num(up_w1, nan=0.0) >= 0.60), 0.90 * c1m, -2.0),
    )
    c_comp = np.where(
        np.isfinite(c_steady),
        np.maximum(c_steady, 0.92 * c_fresh),
        np.where(c_fresh > -1.5, c_fresh, np.nan),
    )
    shift = np.where(
        np.isfinite(c1m) & np.isfinite(c1y), c1m - c1y,
        np.where(np.isfinite(c3m) & np.isfinite(c1y), c3m - c1y,
                 np.where(np.isfinite(c1m) & np.isfinite(c6m), c1m - c6m, np.nan)),
    )
    has_any = np.isfinite(c1m) | np.isfinite(c3m) | np.isfinite(c6m) | np.isfinite(c1y)
    rank_key = np.where(
        has_any & np.isfinite(c_comp),
        c_comp
        + 0.15 * np.nan_to_num(up_sc, nan=0.0) / 100.0
        + 0.08 * np.maximum(np.nan_to_num(pk20, nan=0.0) - 0.35, 0.0),
        -1e9,
    )

    k_take = min(top_k_tracks, K)
    order = np.argsort(-rank_key, axis=1, kind="stable")[:, :k_take]
    r_grid = np.broadcast_to(np.arange(N, dtype=np.int32)[:, None], (N, k_take))
    keep = rank_key[r_grid, order] > -1e8
    rr = r_grid[keep]
    kk = order[keep]
    ranks = np.broadcast_to(np.arange(1, k_take + 1, dtype=np.int8)[None, :], (N, k_take))[keep]

    t_ids = np.asarray(track_ids, dtype=object)[kk]
    t_names = np.asarray(track_names, dtype=object)[kk]
    l1_arr = np.asarray(l1_ids, dtype=object)[kk]
    l1_narr = np.asarray(l1_names, dtype=object)[kk]
    codes_out = act_codes[rr]
    delist_out = act_is_delisted[rr]

    v_c1m, v_c3m, v_c6m, v_c1y = c1m[rr, kk], c3m[rr, kk], c6m[rr, kk], c1y[rr, kk]
    v_pk, v_pkp = pk20[rr, kk], pk_pos[rr, kk]
    v_up, v_comp, v_sh = up_sc[rr, kk], c_comp[rr, kk], shift[rr, kk]
    pk_dates = [dates_win[p] if p >= 0 else "" for p in v_pkp.tolist()]

    cov1_flags = np.fromiter(((c, l1) in cov_l1_snap for c, l1 in zip(codes_out, l1_arr)), dtype=bool, count=len(rr))
    cov2_flags = np.fromiter(((c, l2) in cov_l2_snap for c, l2 in zip(codes_out, t_ids)), dtype=bool, count=len(rr))
    low_1y_base = (~np.isfinite(v_c1y)) | (v_c1y < 0.35)
    recent_surge = (np.nan_to_num(v_c1m, nan=-1.0) >= 0.55) | (np.nan_to_num(v_c3m, nan=-1.0) >= 0.50)
    vs_1y_jump = (
        (np.isfinite(v_c1m) & np.isfinite(v_c1y) & ((v_c1m - v_c1y) >= 0.25))
        | (np.isfinite(v_c3m) & np.isfinite(v_c1y) & ((v_c3m - v_c1y) >= 0.22))
        | ((~np.isfinite(v_c1y)) & (np.nan_to_num(v_pk, nan=-1.0) >= 0.70))
    )
    pure_disc = (
        (ranks <= 2) & (~cov1_flags) & (~act_is_st_last[rr]) & (act_amt_20d[rr] >= 0.5)
        & low_1y_base & recent_surge & (np.nan_to_num(v_up, nan=0.0) >= 60.0) & vs_1y_jump
    )
    return pd.DataFrame({
        "as_of_date": as_of_date, "code6": codes_out.astype(str), "is_delisted": delist_out,
        "l1_id": l1_arr.astype(str), "l1_name": l1_narr.astype(str),
        "l2_id": t_ids.astype(str), "l2_name": t_names.astype(str),
        "corr_1m": v_c1m.astype(np.float32), "corr_3m": v_c3m.astype(np.float32),
        "corr_6m": v_c6m.astype(np.float32), "corr_1y": v_c1y.astype(np.float32),
        "peak_20d_corr": v_pk.astype(np.float32), "peak_20d_date": pk_dates,
        "up_follow_score": v_up.astype(np.float32),
        "up_mean_ex_3m": up_ex3[rr, kk].astype(np.float32), "up_win_ex_3m": up_w3[rr, kk].astype(np.float32),
        "up_mean_ex_6m": up_ex6[rr, kk].astype(np.float32), "up_win_ex_6m": up_w6[rr, kk].astype(np.float32),
        "corr_composite": v_comp.astype(np.float32), "corr_regime_shift": v_sh.astype(np.float32),
        "corr_rank_in_stock": ranks, "pure_tape_discovery_flag": pure_disc,
        "is_fund_covered_l1": cov1_flags, "is_fund_covered_l2": cov2_flags,
    })


def _stream_daily_active(
    truncate_date: Optional[str],
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dict[str, int], Dict[str, int], Dict[str, float], Set[str]]:
    """Stream a_daily + a_delisted_daily in batches (<1.2GB peak RAM) with exact pre-start state."""
    cols = ["date", "ticker", "open", "close", "qfq_factor", "volume", "amount"]
    hist_ts = pd.Timestamp(HISTORY_START)
    trunc_ts = pd.Timestamp(truncate_date) if truncate_date else None
    delist_codes: Set[str] = set()
    first_ns: Dict[str, int] = {}
    pre_cnt: Dict[str, int] = {}
    pre_last_ns: Dict[str, int] = {}
    pre_last_px: Dict[str, float] = {}
    post_chunks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for path, is_del in ((DAILY_PATH, False), (DELIST_PATH, True)):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=250_000, columns=cols):
            b = batch.to_pandas()
            if is_del:
                delist_codes.update(b["ticker"].str[:6].unique().tolist())
            b = b[~b["ticker"].str.endswith(".BJ")]
            if b.empty:
                continue
            b["date"] = pd.to_datetime(b["date"])
            if trunc_ts is not None:
                b = b[b["date"] <= trunc_ts]
            b = b[(b["open"] > 0) & (b["close"] > 0) & (b["volume"] > 0)]
            if b.empty:
                continue
            b["code6"] = b["ticker"].str[:6]
            qfq = b["qfq_factor"].where(b["qfq_factor"].notna() & (b["qfq_factor"] > 0), 1.0)
            b["adj_px"] = b["close"].astype(np.float64) / qfq.astype(np.float64)

            d_ns = b["date"].astype("int64")
            for c, mn in d_ns.groupby(b["code6"]).min().items():
                mn_i = int(mn)
                if c not in first_ns or mn_i < first_ns[c]:
                    first_ns[c] = mn_i

            pre_m = b["date"] < hist_ts
            if pre_m.any():
                pre = b.loc[pre_m, ["code6", "date", "adj_px"]]
                for c, cnt_v in pre.groupby("code6").size().items():
                    pre_cnt[c] = pre_cnt.get(c, 0) + int(cnt_v)
                idx_max = pre.groupby("code6")["date"].idxmax()
                last_rows = pre.loc[idx_max]
                for c, dt_v, px_v in zip(last_rows["code6"], last_rows["date"].astype("int64"), last_rows["adj_px"]):
                    dt_i = int(dt_v)
                    if c not in pre_last_ns or dt_i > pre_last_ns[c]:
                        pre_last_ns[c] = dt_i
                        pre_last_px[c] = float(px_v)

            if (~pre_m).any():
                sub = b.loc[~pre_m]
                post_chunks.append((
                    sub["date"].astype("int64").to_numpy(),
                    sub["code6"].astype(np.int32).to_numpy(),
                    sub["adj_px"].to_numpy(dtype=np.float64),
                    sub["amount"].to_numpy(dtype=np.float32),
                ))

    d_arr = np.concatenate([c[0] for c in post_chunks])
    c_arr = np.concatenate([c[1] for c in post_chunks])
    p_arr = np.concatenate([c[2] for c in post_chunks])
    a_arr = np.concatenate([c[3] for c in post_chunks])
    del post_chunks
    pa.default_memory_pool().release_unused()
    gc.collect()

    order = np.lexsort((d_arr, c_arr))
    d_arr, c_arr, p_arr, a_arr = d_arr[order], c_arr[order], p_arr[order], a_arr[order]
    del order
    gc.collect()
    return (d_arr, c_arr, p_arr, a_arr), first_ns, pre_cnt, pre_last_px, delist_codes


def load_market_panel_lean(truncate_date: Optional[str] = None) -> MarketPanel:
    """Memory-lean (<1.2GB RSS) streaming loader bit-identical to Pillar 4's MarketPanel."""
    (d_arr, c_arr, p_arr, a_arr), first_ns, pre_cnt, pre_last_px, delist_codes = _stream_daily_active(truncate_date)
    uniq_d_ns = np.unique(d_arr)
    dates = uniq_d_ns.astype("datetime64[ns]")
    date_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
    code_ints = np.unique(c_arr)
    codes = np.array([f"{int(ci):06d}" for ci in code_ints], dtype=object)
    code_to_col = {c: i for i, c in enumerate(codes)}
    date_to_row = {d: i for i, d in enumerate(dates)}
    T, N = len(dates), len(codes)

    r_idx = np.searchsorted(uniq_d_ns, d_arr).astype(np.int32)
    c_idx = np.searchsorted(code_ints, c_arr).astype(np.int32)
    del d_arr

    # Vectorized per-code cumcount & pct_change (c_arr already sorted by (code_int, date))
    n_rows = len(c_arr)
    starts = np.flatnonzero(np.concatenate(([True], c_arr[1:] != c_arr[:-1])))
    counts = np.diff(np.append(starts, n_rows))
    within = np.arange(n_rows, dtype=np.int32) - np.repeat(starts.astype(np.int32), counts)
    pre_off = np.array([pre_cnt.get(f"{int(ci):06d}", 0) for ci in code_ints], dtype=np.int32)
    ld_vals = within + 1 + pre_off[c_idx]

    prev_px = np.empty(n_rows, dtype=np.float64)
    prev_px[1:] = p_arr[:-1]
    pre_px_vec = np.array([pre_last_px.get(f"{int(ci):06d}", np.nan) for ci in code_ints], dtype=np.float64)
    prev_px[starts] = pre_px_vec[c_idx[starts]]
    ret_vals = (p_arr / prev_px) - 1.0
    amt_vals = a_arr.astype(np.float64) / 1e8
    del c_arr, p_arr, a_arr, prev_px, within, starts, counts
    gc.collect()

    ret_mat = np.full((T, N), np.nan, dtype=np.float64)
    amt_yi_mat = np.zeros((T, N), dtype=np.float64)
    listed_days_mat = np.zeros((T, N), dtype=np.int32)
    is_st_mat = np.zeros((T, N), dtype=bool)
    ret_mat[r_idx, c_idx] = ret_vals
    amt_yi_mat[r_idx, c_idx] = np.where(np.isfinite(amt_vals) & (amt_vals > 0), amt_vals, 0.0)
    listed_days_mat[r_idx, c_idx] = ld_vals
    del r_idx, c_idx, ret_vals, amt_vals, ld_vals
    gc.collect()

    hist_ts = pd.Timestamp(HISTORY_START)
    trunc_ts = pd.Timestamp(truncate_date) if truncate_date else None
    pf_fc = pq.ParquetFile(FLOW_CHIP_PATH)
    for batch in pf_fc.iter_batches(batch_size=250_000, columns=["date", "code6", "is_st", "amt_yi"]):
        fc = batch.to_pandas()
        fc["date"] = pd.to_datetime(fc["date"])
        fc = fc[fc["date"] >= hist_ts]
        if trunc_ts is not None:
            fc = fc[fc["date"] <= trunc_ts]
        if fc.empty:
            continue
        fr = fc["date"].map(date_to_row)
        fc_c = fc["code6"].map(code_to_col)
        ok = fr.notna() & fc_c.notna()
        if not ok.any():
            continue
        fr_i = fr[ok].to_numpy(dtype=np.int32)
        fc_i = fc_c[ok].to_numpy(dtype=np.int32)
        is_st_mat[fr_i, fc_i] = fc.loc[ok, "is_st"].fillna(False).to_numpy(dtype=bool)
        fc_amt = fc.loc[ok, "amt_yi"].to_numpy(dtype=np.float64)
        need = (amt_yi_mat[fr_i, fc_i] <= 0) & np.isfinite(fc_amt) & (fc_amt > 0)
        amt_yi_mat[fr_i[need], fc_i[need]] = fc_amt[need]
    pa.default_memory_pool().release_unused()
    gc.collect()

    r_all_a_ew = np.full(T, np.nan, dtype=np.float64)
    all_a_amt_yi = np.zeros(T, dtype=np.float64)
    for t in range(T):
        valid = np.isfinite(ret_mat[t]) & (listed_days_mat[t] > 5) & (~is_st_mat[t])
        if np.any(valid):
            r_all_a_ew[t] = float(np.mean(np.clip(ret_mat[t, valid], -0.30, 0.30)))
        pos_a = amt_yi_mat[t] > 0
        if np.any(pos_a):
            all_a_amt_yi[t] = float(np.sum(amt_yi_mat[t, pos_a]))

    ex_mat = ret_mat - r_all_a_ew[:, None]
    ex_clip_mat = np.where(listed_days_mat > 5, np.clip(ret_mat, -0.30, 0.30) - r_all_a_ew[:, None], np.nan)
    is_20cm = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
    is_delisted = np.array([c in delist_codes for c in codes], dtype=bool)
    first_date_ns = np.array([first_ns[c] for c in codes], dtype=np.int64)

    s_dt = pd.Series(pd.to_datetime(dates))
    me = s_dt[s_dt >= pd.Timestamp(SNAPSHOT_START)].groupby(s_dt.dt.to_period("M")).max()
    snap_ts = sorted(me.tolist())
    snapshot_indices = [date_to_row[np.datetime64(ts)] for ts in snap_ts]
    snapshot_dates = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in snap_ts]

    return MarketPanel(
        dates=dates, date_strs=date_strs, codes=codes, code_to_col=code_to_col,
        is_20cm=is_20cm, is_delisted=is_delisted, first_date_ns=first_date_ns,
        ret_mat=ret_mat, ex_mat=ex_mat, ex_clip_mat=ex_clip_mat, amt_yi_mat=amt_yi_mat,
        is_st_mat=is_st_mat, listed_days_mat=listed_days_mat,
        r_all_a_ew=r_all_a_ew, all_a_amt_yi=all_a_amt_yi,
        snapshot_indices=snapshot_indices, snapshot_dates=snapshot_dates, snap_names={},
    )


def _load_track_inputs(
    exret_path: Path,
    anchors_path: Path,
    truncate_date: Optional[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly PIT L2 track daily excess returns and anchor baskets."""
    ex_cols = ["as_of_date", "level", "l1_id", "track_id", "track_name", "trade_date", "ex_ret", "anchor_cnt"]
    df_ex = pd.read_parquet(exret_path, columns=ex_cols)
    df_ex = df_ex[df_ex["level"] == "L2"].copy()
    df_ex["as_of_date"] = df_ex["as_of_date"].astype(str)
    df_ex["trade_date"] = df_ex["trade_date"].astype(str)
    if truncate_date:
        df_ex = df_ex[(df_ex["as_of_date"] <= truncate_date) & (df_ex["trade_date"] <= truncate_date)]
    # Hard PIT guard: never allow trade_date > as_of_date
    df_ex = df_ex[df_ex["trade_date"] <= df_ex["as_of_date"]]

    an_cols = ["as_of_date", "level", "track_id", "code6"]
    df_an = pd.read_parquet(anchors_path, columns=an_cols)
    df_an = df_an[df_an["level"] == "L2"].copy()
    df_an["as_of_date"] = df_an["as_of_date"].astype(str)
    df_an["code6"] = df_an["code6"].astype(str)
    if truncate_date:
        df_an = df_an[df_an["as_of_date"] <= truncate_date]
    return df_ex, df_an


def run_pipeline(args: argparse.Namespace) -> None:
    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    tax_path = Path(args.taxonomy) if args.taxonomy else (work_dir / "mainline_taxonomy_v1.json")
    exret_path = Path(args.track_exret) if args.track_exret else (work_dir / "track_daily_exret_pit.parquet")
    anchors_path = Path(args.track_anchors) if args.track_anchors else (work_dir / "track_anchor_baskets_pit.parquet")
    p1_path = Path(args.p1) if args.p1 else (work_dir / "evidence_pillar1_pit.parquet")
    p2_path = Path(args.p2) if args.p2 else (work_dir / "evidence_pillar2_pit.parquet")

    track_ids, tax_meta = load_taxonomy_l2_map(tax_path)
    track_to_k = {tid: k for k, tid in enumerate(track_ids)}
    track_names = [tax_meta[t]["l2_name"] for t in track_ids]
    l1_ids = [tax_meta[t]["l1_id"] for t in track_ids]
    l1_names = [tax_meta[t]["l1_name"] for t in track_ids]
    K = len(track_ids)

    print(f"[3D-Corr] Loading lean market panel (truncate_date={args.truncate_date})...", flush=True)
    panel = load_market_panel_lean(truncate_date=args.truncate_date)
    non_bse = np.array([not c.startswith(("8", "4", "92")) for c in panel.codes], dtype=bool)
    date_to_idx = {d: i for i, d in enumerate(panel.date_strs)}

    print(f"[3D-Corr] Loading PIT track curves ({K} L2 tracks) & Pillar 1/2 coverage...", flush=True)
    df_ex, df_an = _load_track_inputs(exret_path, anchors_path, args.truncate_date)
    cov_l1, cov_l2 = load_pit_fund_coverage(p1_path, p2_path, args.truncate_date)

    ex_by_snap = {str(dt): g for dt, g in df_ex.groupby("as_of_date", sort=False)}
    an_by_snap = {str(dt): g for dt, g in df_an.groupby("as_of_date", sort=False)}
    del df_ex, df_an
    pa.default_memory_pool().release_unused()
    gc.collect()

    snap_pairs = [(idx, dt) for idx, dt in zip(panel.snapshot_indices, panel.snapshot_dates) if dt in ex_by_snap]
    if args.max_snapshots > 0:
        snap_pairs = snap_pairs[-args.max_snapshots :]
    print(f"[3D-Corr] Processing {len(snap_pairs)} PIT snapshots ({snap_pairs[0][1]} .. {snap_pairs[-1][1]})...", flush=True)
    st_dfs: List[pd.DataFrame] = []
    tt_rows: List[Dict[str, object]] = []

    for s_i, (t_idx, as_of_date) in enumerate(snap_pairs):
        win_start = max(0, t_idx - 249)
        W_max = t_idx - win_start + 1
        dates_win = panel.date_strs[win_start : t_idx + 1]
        win_dmap = {d: i for i, d in enumerate(dates_win)}

        EC_full = panel.ex_clip_mat[win_start : t_idx + 1]
        snap_ns = pd.Timestamp(as_of_date).value
        act_mask = non_bse & (panel.first_date_ns <= snap_ns) & (np.isfinite(EC_full).sum(axis=0) >= 12)
        act_cols = np.flatnonzero(act_mask)
        if len(act_cols) == 0:
            continue

        EC_win = EC_full[:, act_cols]
        R_win = panel.ret_mat[win_start : t_idx + 1, act_cols]
        E_win = panel.ex_mat[win_start : t_idx + 1, act_cols]
        LD_win = panel.listed_days_mat[win_start : t_idx + 1, act_cols]
        ST_win = panel.is_st_mat[win_start : t_idx + 1, act_cols]
        amt_20_slice = panel.amt_yi_mat[max(win_start, t_idx - 19) : t_idx + 1, act_cols]
        act_amt_20d = amt_20_slice.mean(axis=0)
        act_is_st_last = np.any(ST_win[-5:], axis=0)
        act_codes = panel.codes[act_cols]
        act_delist = panel.is_delisted[act_cols]
        act_20cm = panel.is_20cm[act_cols]
        g2l = {int(gc_i): li for li, gc_i in enumerate(act_cols)}

        Y_win = np.full((W_max, K), np.nan, dtype=np.float64)
        C_win = np.zeros((W_max, K), dtype=np.int32)
        g_ex = ex_by_snap[as_of_date]
        r_m = g_ex["trade_date"].map(win_dmap)
        k_m = g_ex["track_id"].map(track_to_k)
        ok_m = r_m.notna() & k_m.notna()
        if ok_m.any():
            rr_e = r_m[ok_m].to_numpy(dtype=np.int32)
            kk_e = k_m[ok_m].to_numpy(dtype=np.int32)
            Y_win[rr_e, kk_e] = g_ex.loc[ok_m, "ex_ret"].to_numpy(dtype=np.float64)
            C_win[rr_e, kk_e] = g_ex.loc[ok_m, "anchor_cnt"].to_numpy(dtype=np.int32)

        anchor_sets: List[Set[str]] = [set() for _ in range(K)]
        anchor_local_by_k: List[np.ndarray] = [np.array([], dtype=np.int32) for _ in range(K)]
        if as_of_date in an_by_snap:
            g_an = an_by_snap[as_of_date]
            for tid, grp in g_an.groupby("track_id", sort=False):
                k = track_to_k.get(str(tid))
                if k is None:
                    continue
                c_list = grp["code6"].tolist()
                anchor_sets[k] = set(c_list)
                l_idx = sorted(
                    g2l[panel.code_to_col[c]]
                    for c in c_list
                    if c in panel.code_to_col and panel.code_to_col[c] in g2l
                )
                if l_idx:
                    anchor_local_by_k[k] = np.array(l_idx, dtype=np.int32)

        mats = compute_stock_track_matrices(
            EC_win, R_win, E_win, LD_win, ST_win, act_20cm,
            Y_win, C_win, anchor_local_by_k, dates_win,
        )
        df_st = build_stock_track_top5_df(
            as_of_date, act_codes, act_delist, act_is_st_last, act_amt_20d,
            track_ids, track_names, l1_ids, l1_names, dates_win, mats,
            cov_l1.get(as_of_date, set()), cov_l2.get(as_of_date, set()),
            top_k_tracks=args.top_k_tracks,
        )
        st_dfs.append(df_st)

        tt_rows.extend(
            compute_track_track_snapshot(
                as_of_date, Y_win, track_ids, track_names, l1_ids, l1_names,
                anchor_sets, cross_l1_min_abs_corr=args.cross_l1_min_abs_corr,
            )
        )
        if (s_i + 1) % 12 == 0 or (s_i + 1) == len(snap_pairs):
            print(f"[3D-Corr] Snapshot {s_i+1}/{len(snap_pairs)} ({as_of_date}): active_stocks={len(act_cols)}, elapsed={time.time()-t0:.1f}s", flush=True)

    df_stock_track = pd.concat(st_dfs, ignore_index=True) if st_dfs else pd.DataFrame()
    df_track_track = pd.DataFrame(tt_rows)
    if not df_track_track.empty:
        df_track_track["corr"] = df_track_track["corr"].astype(np.float32)
        df_track_track["co_up_rate"] = df_track_track["co_up_rate"].astype(np.float32)
        df_track_track["lead_lag_1d"] = df_track_track["lead_lag_1d"].astype(np.float32)
        df_track_track["cluster_a_avg_corr"] = df_track_track["cluster_a_avg_corr"].astype(np.float32)

    out_st = out_dir / "stock_track_3d_corr_pit.parquet"
    out_tt = out_dir / "track_track_3d_corr_pit.parquet"
    atomic_write_parquet(df_stock_track, out_st)
    atomic_write_parquet(df_track_track, out_tt)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    disc_n = int(df_stock_track["pure_tape_discovery_flag"].sum()) if not df_stock_track.empty else 0
    print(
        f"[3D-Corr] DONE in {time.time()-t0:.1f}s | peak_rss={rss_mb:.1f}MB | "
        f"stock_track={len(df_stock_track):,} rows ({df_stock_track['code6'].nunique() if not df_stock_track.empty else 0} codes, "
        f"pure_tape_discovery={disc_n:,}) -> {out_st} | "
        f"track_track={len(df_track_track):,} rows -> {out_tt}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 3D Stock x Track & Track x Track PIT Correlation Tensors")
    p.add_argument("--truncate-date", type=str, default=None, help="Strict PIT physical cutoff YYYY-MM-DD")
    p.add_argument("--work-dir", type=str, default=str(DEFAULT_WORK_DIR), help="Upstream intermediate artifacts dir")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output directory for 3D parquets")
    p.add_argument("--taxonomy", type=str, default=None, help="Override path to mainline_taxonomy_v1.json")
    p.add_argument("--track-exret", type=str, default=None, help="Override path to track_daily_exret_pit.parquet")
    p.add_argument("--track-anchors", type=str, default=None, help="Override path to track_anchor_baskets_pit.parquet")
    p.add_argument("--p1", type=str, default=None, help="Override path to evidence_pillar1_pit.parquet")
    p.add_argument("--p2", type=str, default=None, help="Override path to evidence_pillar2_pit.parquet")
    p.add_argument("--top-k-tracks", type=int, default=5, help="Top-K tracks retained per (as_of_date, code6)")
    p.add_argument("--cross-l1-min-abs-corr", type=float, default=0.25, help="Min |corr| for cross-L1 track pairs")
    p.add_argument("--max-snapshots", type=int, default=0, help="Optional debug limit on number of latest snapshots")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
