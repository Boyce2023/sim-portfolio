#!/opt/homebrew/bin/python3.13
"""
Pillar 4: 5-Year Strict PIT Multi-Window Tape Linkage + L1/L2 Internal Rotation Engine.
Zero future leakage, zero yfinance, strictly <= as_of_date at every snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"
MASTER_DIR = ROOT / "sim-portfolio/data/mainline_master"

DAILY_PATH = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
DELIST_PATH = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
FLOW_CHIP_PATH = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"

HISTORY_START = "2019-11-01"
SNAPSHOT_START = "2021-01-01"

WINDOWS = [
    ("1m", 20, 5, 12),
    ("3m", 60, 12, 28),
    ("6m", 120, 20, 50),
    ("1y", 250, 30, 80),
]


@dataclass
class MarketPanel:
    dates: np.ndarray          # datetime64[ns], shape (T,)
    date_strs: List[str]       # YYYY-MM-DD, len T
    codes: np.ndarray          # str code6 sorted asc, shape (N,)
    code_to_col: Dict[str, int]
    is_20cm: np.ndarray        # bool, shape (N,)
    is_delisted: np.ndarray    # bool, shape (N,) (source flag, NOT used for PIT filtering)
    first_date_ns: np.ndarray  # int64 ns of first trade in full <= truncate DB, shape (N,)
    ret_mat: np.ndarray        # float64, shape (T, N), raw daily return, NaN if suspended/unlisted
    ex_mat: np.ndarray         # float64, shape (T, N), ret_mat - r_all_a_ew[:, None]
    ex_clip_mat: np.ndarray    # float64, shape (T, N), clipped [-0.30, 0.30] excess, NaN if ld<=5
    amt_yi_mat: np.ndarray     # float64, shape (T, N), daily amount in 1e8 RMB, 0 if NaN
    is_st_mat: np.ndarray      # bool, shape (T, N)
    listed_days_mat: np.ndarray  # int32, shape (T, N), cumulative traded days since IPO
    r_all_a_ew: np.ndarray     # float64, shape (T,), deterministic PIT equal-weight all-A return
    all_a_amt_yi: np.ndarray   # float64, shape (T,), total all-A daily turnover in 1e8 RMB
    snapshot_indices: List[int]  # indices into dates for monthly snapshots + latest
    snapshot_dates: List[str]
    snap_names: Dict[str, Dict[str, str]]  # as_of_date -> {code6: latest_pit_name}


def atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, target)


def _load_raw_daily(
    truncate_date: Optional[str],
) -> Tuple[pd.DataFrame, pd.Series, set, List[str]]:
    cols = ["date", "ticker", "open", "close", "qfq_factor", "volume", "amount"]
    d1 = pd.read_parquet(DAILY_PATH, columns=cols)
    d2 = pd.read_parquet(DELIST_PATH, columns=cols)
    d1["date"] = pd.to_datetime(d1["date"])
    d2["date"] = pd.to_datetime(d2["date"])
    if truncate_date:
        ts_tr = pd.Timestamp(truncate_date)
        d1 = d1[d1["date"] <= ts_tr]
        d2 = d2[d2["date"] <= ts_tr]

    # Exact Section 1.4 snapshot calendar from a_daily.parquet
    dts = sorted(d1["date"].dt.strftime("%Y-%m-%d").unique())
    by_m = {d[:7]: d for d in dts if d >= SNAPSHOT_START}
    as_of_dates = [by_m[m] for m in sorted(by_m)]

    delist_codes = set(d2["ticker"].str[:6].unique())
    df = pd.concat([d1, d2], ignore_index=True)
    df = df[~df["ticker"].str.endswith(".BJ")]
    df["code6"] = df["ticker"].str[:6]
    df = df[~df["code6"].str.startswith(("8", "4", "92"))]
    df = df.sort_values(["code6", "date"]).drop_duplicates(subset=["code6", "date"], keep="last")

    active = df[(df["open"] > 0) & (df["close"] > 0) & (df["volume"] > 0)].copy()
    first_dates = active.groupby("code6")["date"].min()
    active["listed_days"] = active.groupby("code6").cumcount().astype(np.int32) + 1
    qfq = active["qfq_factor"].where(active["qfq_factor"].notna() & (active["qfq_factor"] > 0), 1.0)
    active["adj_px"] = active["close"].astype(np.float64) / qfq.astype(np.float64)
    active["ret"] = active.groupby("code6")["adj_px"].pct_change()
    active = active[active["date"] >= pd.Timestamp(HISTORY_START)].copy()
    return active, first_dates, delist_codes, as_of_dates


def load_market_panel(truncate_date: Optional[str] = None) -> MarketPanel:
    active, first_dates, delist_codes, as_of_dates = _load_raw_daily(truncate_date)
    dates = np.sort(active["date"].unique())
    date_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
    codes = np.sort(active["code6"].unique())
    code_to_col = {c: i for i, c in enumerate(codes)}
    date_to_row = {d: i for i, d in enumerate(dates)}
    date_str_to_row = {s: i for i, s in enumerate(date_strs)}
    T, N = len(dates), len(codes)

    r_idx = active["date"].map(date_to_row).to_numpy(dtype=np.int32)
    c_idx = active["code6"].map(code_to_col).to_numpy(dtype=np.int32)

    ret_mat = np.full((T, N), np.nan, dtype=np.float64)
    amt_yi_mat = np.zeros((T, N), dtype=np.float64)
    listed_days_mat = np.zeros((T, N), dtype=np.int32)
    is_st_mat = np.zeros((T, N), dtype=bool)

    ret_mat[r_idx, c_idx] = active["ret"].to_numpy(dtype=np.float64)
    amt_vals = active["amount"].to_numpy(dtype=np.float64) / 1e8
    amt_yi_mat[r_idx, c_idx] = np.where(np.isfinite(amt_vals) & (amt_vals > 0), amt_vals, 0.0)
    listed_days_mat[r_idx, c_idx] = active["listed_days"].to_numpy(dtype=np.int32)

    # Merge PIT is_st, amt_yi fallback, and strictly PIT names from stock_flow_chip_pit
    fc = pd.read_parquet(FLOW_CHIP_PATH, columns=["date", "code6", "name", "is_st", "amt_yi"])
    fc["date_str"] = fc["date"].astype(str).str[:10]
    if truncate_date:
        fc = fc[fc["date_str"] <= truncate_date]
    fc = fc[fc["date_str"].isin(date_str_to_row) & fc["code6"].isin(code_to_col)]
    fr = fc["date_str"].map(date_str_to_row).to_numpy(dtype=np.int32)
    fc_c = fc["code6"].map(code_to_col).to_numpy(dtype=np.int32)
    is_st_mat[fr, fc_c] = fc["is_st"].fillna(False).to_numpy(dtype=bool)
    fc_amt = fc["amt_yi"].to_numpy(dtype=np.float64)
    need_fill = (amt_yi_mat[fr, fc_c] <= 0) & np.isfinite(fc_amt) & (fc_amt > 0)
    amt_yi_mat[fr[need_fill], fc_c[need_fill]] = fc_amt[need_fill]

    # Build strictly PIT snap_names by sweeping fc sorted by date_str asc
    snap_names: Dict[str, Dict[str, str]] = {}
    fc_nm = fc[["date_str", "code6", "name"]].dropna(subset=["name"]).sort_values(["date_str", "code6"])
    nm_dates = fc_nm["date_str"].to_numpy()
    nm_codes = fc_nm["code6"].to_numpy()
    nm_vals = fc_nm["name"].to_numpy()
    cur_names: Dict[str, str] = {}
    ptr = 0
    n_nm = len(nm_dates)
    for sd in as_of_dates:
        while ptr < n_nm and nm_dates[ptr] <= sd:
            cur_names[str(nm_codes[ptr])] = str(nm_vals[ptr])
            ptr += 1
        snap_names[sd] = dict(cur_names)

    # Deterministic PIT All-A equal-weight daily return (non-ST, listed_days>5, clipped [-0.3, 0.3])
    r_all_a_ew = np.full(T, np.nan, dtype=np.float64)
    all_a_amt_yi = np.zeros(T, dtype=np.float64)
    for t in range(T):
        row_r = ret_mat[t]
        valid = np.isfinite(row_r) & (listed_days_mat[t] > 5) & (~is_st_mat[t])
        if np.any(valid):
            vals = np.clip(row_r[valid], -0.30, 0.30)
            r_all_a_ew[t] = float(np.mean(vals))
        row_a = amt_yi_mat[t]
        pos_a = row_a > 0
        if np.any(pos_a):
            all_a_amt_yi[t] = float(np.sum(row_a[pos_a]))

    ex_mat = ret_mat - r_all_a_ew[:, None]
    ret_clip = np.clip(ret_mat, -0.30, 0.30)
    ex_clip_mat = np.where(listed_days_mat > 5, ret_clip - r_all_a_ew[:, None], np.nan)

    is_20cm = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
    is_delisted = np.array([c in delist_codes for c in codes], dtype=bool)
    first_date_ns = np.array([pd.Timestamp(first_dates[c]).value for c in codes], dtype=np.int64)

    snapshot_dates = [sd for sd in as_of_dates if sd in date_str_to_row]
    snapshot_indices = [date_str_to_row[sd] for sd in snapshot_dates]

    return MarketPanel(
        dates=dates, date_strs=date_strs, codes=codes, code_to_col=code_to_col,
        is_20cm=is_20cm, is_delisted=is_delisted, first_date_ns=first_date_ns,
        ret_mat=ret_mat, ex_mat=ex_mat, ex_clip_mat=ex_clip_mat, amt_yi_mat=amt_yi_mat,
        is_st_mat=is_st_mat, listed_days_mat=listed_days_mat,
        r_all_a_ew=r_all_a_ew, all_a_amt_yi=all_a_amt_yi,
        snapshot_indices=snapshot_indices, snapshot_dates=snapshot_dates,
        snap_names=snap_names,
    )


def _pearson_cols_vs_vec(X: np.ndarray, y: np.ndarray, min_obs: int) -> np.ndarray:
    """Vectorized Pearson corr between each column of X (W, N) and 1D y (W,)."""
    y_ok = np.isfinite(y)
    valid = np.isfinite(X) & y_ok[:, None]
    cnt = valid.sum(axis=0)
    Xv = np.where(valid, X, 0.0)
    yv = np.where(valid, y[:, None], 0.0)
    sx = Xv.sum(axis=0)
    sy = yv.sum(axis=0)
    sxx = (Xv * Xv).sum(axis=0)
    syy = (yv * yv).sum(axis=0)
    sxy = (Xv * yv).sum(axis=0)

    n = np.maximum(cnt, 1).astype(np.float64)
    cov = sxy - (sx * sy) / n
    vx = np.maximum(sxx - (sx * sx) / n, 0.0)
    vy = np.maximum(syy - (sy * sy) / n, 0.0)
    denom = np.sqrt(vx * vy)
    ok = (cnt >= min_obs) & (denom > 1e-12)
    out = np.full(X.shape[1], np.nan, dtype=np.float64)
    out[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
    return out


def _rolling_peak_corr(
    X: np.ndarray, y: np.ndarray, dates_slice: List[str], win: int = 20, min_obs: int = 15
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast O(W*N) prefix-sum rolling 20d Pearson corr peak & peak-end-date index."""
    W, N = X.shape
    if W < win:
        return np.full(N, np.nan, dtype=np.float64), np.full(N, -1, dtype=np.int32)
    y_ok = np.isfinite(y)
    valid = np.isfinite(X) & y_ok[:, None]
    Xv = np.where(valid, X, 0.0)
    yv = np.where(valid, y[:, None], 0.0)

    def _cs(arr: np.ndarray) -> np.ndarray:
        z = np.zeros((1, arr.shape[1]), dtype=arr.dtype)
        return np.vstack([z, np.cumsum(arr, axis=0)])

    c_cnt = _cs(valid.astype(np.int32))
    c_x = _cs(Xv)
    c_y = _cs(yv)
    c_xx = _cs(Xv * Xv)
    c_yy = _cs(yv * yv)
    c_xy = _cs(Xv * yv)

    cnt = c_cnt[win:] - c_cnt[:-win]
    sx = c_x[win:] - c_x[:-win]
    sy = c_y[win:] - c_y[:-win]
    sxx = c_xx[win:] - c_xx[:-win]
    syy = c_yy[win:] - c_yy[:-win]
    sxy = c_xy[win:] - c_xy[:-win]

    n = np.maximum(cnt, 1).astype(np.float64)
    cov = sxy - (sx * sy) / n
    vx = np.maximum(sxx - (sx * sx) / n, 0.0)
    vy = np.maximum(syy - (sy * sy) / n, 0.0)
    denom = np.sqrt(vx * vy)
    ok = (cnt >= min_obs) & (denom > 1e-12)
    corr_roll = np.where(ok, np.clip(cov / np.where(ok, denom, 1.0), -1.0, 1.0), -2.0)

    best_pos = np.argmax(corr_roll, axis=0)
    best_val = corr_roll[best_pos, np.arange(N)]
    has_any = best_val > -1.5
    peak_val = np.where(has_any, best_val, np.nan)
    peak_day_idx = np.where(has_any, best_pos + win - 1, -1).astype(np.int32)
    return peak_val, peak_day_idx


def _select_top_up_days(ml_ex: np.ndarray, top_k: int) -> np.ndarray:
    """Deterministically select up to top_k strongest mainline excess-return days."""
    valid_idx = np.where(np.isfinite(ml_ex))[0]
    if len(valid_idx) == 0:
        return np.array([], dtype=np.int32)
    pos_idx = valid_idx[ml_ex[valid_idx] > 0.0]
    cand = pos_idx if len(pos_idx) >= 3 else valid_idx
    # Sort descending by (ml_ex, day_idx) deterministically
    order = np.lexsort((-cand, -ml_ex[cand]))
    chosen = cand[order[: min(top_k, len(cand))]]
    return np.sort(chosen).astype(np.int32)


def _compute_upday_stats(
    R_up: np.ndarray,
    E_up: np.ndarray,
    LD_up: np.ndarray,
    ST_up: np.ndarray,
    is_20cm: np.ndarray,
    min_valid: int,
) -> Dict[str, np.ndarray]:
    """Compute up-day linkage metrics for all stocks on selected top-K up-days."""
    valid = np.isfinite(R_up) & np.isfinite(E_up) & (LD_up > 5)
    cnt = valid.sum(axis=0)
    ok = cnt >= min_valid
    denom = np.maximum(cnt, 1).astype(np.float64)

    mean_ret = np.where(ok, np.where(valid, R_up, 0.0).sum(axis=0) / denom, np.nan)
    mean_ex = np.where(ok, np.where(valid, E_up, 0.0).sum(axis=0) / denom, np.nan)
    win_ex = np.where(ok, (valid & (E_up > 0.0)).sum(axis=0) / denom, np.nan)
    ge5_cnt = (valid & (R_up >= 0.05)).sum(axis=0).astype(np.int32)
    ge10_cnt = (valid & (R_up >= 0.10)).sum(axis=0).astype(np.int32)
    is_zt = np.where(
        is_20cm[None, :],
        R_up >= 0.195,
        (~ST_up) & (R_up >= 0.095),
    )
    true_zt_cnt = (valid & is_zt).sum(axis=0).astype(np.int32)
    return {
        "n_valid": cnt.astype(np.int32),
        "up_mean_ret": mean_ret,
        "up_mean_ex": mean_ex,
        "up_win_ex": win_ex,
        "up_ge5_cnt": ge5_cnt,
        "up_ge10_cnt": ge10_cnt,
        "true_zt_cnt": true_zt_cnt,
    }


def _score_single_window(
    stats: Dict[str, np.ndarray],
    corr: np.ndarray,
    is_20cm: np.ndarray,
    peak_corr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Objective 0-100 absolute physical tape score for one horizon."""
    ex = stats["up_mean_ex"]
    win = stats["up_win_ex"]
    nv = np.maximum(stats["n_valid"], 1).astype(np.float64)
    has_stats = np.isfinite(ex) & np.isfinite(win)

    s_ex = np.clip((ex + 0.005) / 0.045, 0.0, 1.0) * 30.0
    s_win = np.clip((win - 0.40) / 0.55, 0.0, 1.0) * 22.0

    c_eff = np.where(np.isfinite(corr), corr, 0.0)
    if peak_corr is not None:
        pk = np.where(np.isfinite(peak_corr), np.maximum(peak_corr - 0.20, 0.0), 0.0)
        c_eff = 0.80 * c_eff + 0.20 * pk
    s_corr = np.clip(c_eff / 0.65, 0.0, 1.0) * 28.0

    ge5_rate = stats["up_ge5_cnt"] / nv
    zt_rate = stats["true_zt_cnt"] / nv
    ge10_rate = stats["up_ge10_cnt"] / nv
    s_ge5 = np.clip(ge5_rate / 0.50, 0.0, 1.0) * 13.0
    burst_hi = np.where(is_20cm, np.maximum(zt_rate / 0.20, ge10_rate / 0.30), zt_rate / 0.25)
    s_zt = np.clip(burst_hi, 0.0, 1.0) * 7.0

    raw = s_ex + s_win + s_corr + s_ge5 + s_zt
    # Soft correlation firewall against uncorrelated cross-sector high-beta false positives
    c_raw = np.where(np.isfinite(corr), corr, -0.1)
    gate = np.where(c_raw < 0.15, 0.50 + 0.50 * np.clip(c_raw / 0.15, 0.0, 1.0), 1.0)
    return np.where(has_stats, np.clip(raw * gate, 0.0, 100.0), np.nan)


def _build_anchor_excess(
    EC_win: np.ndarray, anchor_local_idx: np.ndarray, min_members: int = 3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build equal-weight excess return curve for anchor basket (sorted col indices)."""
    A = EC_win[:, anchor_local_idx]
    valid = np.isfinite(A)
    cnt = valid.sum(axis=1)
    s = np.where(valid, A, 0.0).sum(axis=1)
    ml_ex = np.where(cnt >= min_members, s / np.maximum(cnt, 1), np.nan)
    return ml_ex, s, cnt


def compute_basket_tape_metrics(
    R_win: np.ndarray,
    E_win: np.ndarray,
    EC_win: np.ndarray,
    LD_win: np.ndarray,
    ST_win: np.ndarray,
    is_20cm_act: np.ndarray,
    dates_win: List[str],
    anchor_local_idx: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Vectorized 4-window tape linkage + leave-one-out for anchor members."""
    W_max, N = R_win.shape
    ml_ex, a_sum, a_cnt = _build_anchor_excess(EC_win, anchor_local_idx)
    res: Dict[str, np.ndarray] = {"ml_ex_series": ml_ex}

    # Pre-compute leave-one-out mainline series for the <=25 anchor stocks
    loo_series: Dict[int, np.ndarray] = {}
    for col in anchor_local_idx:
        x = EC_win[:, col]
        has_x = np.isfinite(x)
        cnt_loo = a_cnt - has_x.astype(np.int32)
        sum_loo = a_sum - np.where(has_x, x, 0.0)
        loo_series[int(col)] = np.where(cnt_loo >= 3, sum_loo / np.maximum(cnt_loo, 1), np.nan)

    # Rolling 20d peak corr over past 6m (120d)
    w6 = min(120, W_max)
    s6 = W_max - w6
    pk_val, pk_pos = _rolling_peak_corr(EC_win[s6:], ml_ex[s6:], dates_win[s6:], win=20, min_obs=15)
    for col, y_loo in loo_series.items():
        pv, pp = _rolling_peak_corr(EC_win[s6:, col : col + 1], y_loo[s6:], dates_win[s6:], win=20, min_obs=15)
        pk_val[col] = pv[0]
        pk_pos[col] = pp[0]
    res["peak_20d_corr"] = pk_val
    res["peak_20d_pos"] = np.where(pk_pos >= 0, s6 + pk_pos, -1).astype(np.int32)

    win_scores: Dict[str, np.ndarray] = {}
    for w_name, w_len, top_k, min_c in WINDOWS:
        wl = min(w_len, W_max)
        st = W_max - wl
        ml_w = ml_ex[st:]
        corr_w = _pearson_cols_vs_vec(EC_win[st:], ml_w, min_obs=min_c)
        up_rel = _select_top_up_days(ml_w, top_k)
        min_up = max(2, min(4, len(up_rel) // 3)) if len(up_rel) > 0 else 999
        if len(up_rel) > 0:
            up_abs = st + up_rel
            stats = _compute_upday_stats(
                R_win[up_abs], E_win[up_abs], LD_win[up_abs], ST_win[up_abs], is_20cm_act, min_up
            )
        else:
            stats = _compute_upday_stats(
                R_win[:0], E_win[:0], LD_win[:0], ST_win[:0], is_20cm_act, 999
            )
        # Exact leave-one-out overwrite for anchor stocks
        for col, y_loo in loo_series.items():
            yl_w = y_loo[st:]
            corr_w[col] = _pearson_cols_vs_vec(EC_win[st:, col : col + 1], yl_w, min_obs=min_c)[0]
            up_loo = _select_top_up_days(yl_w, top_k)
            if len(up_loo) > 0:
                ua = st + up_loo
                m_u = max(2, min(4, len(up_loo) // 3))
                st_loo = _compute_upday_stats(
                    R_win[ua, col : col + 1], E_win[ua, col : col + 1],
                    LD_win[ua, col : col + 1], ST_win[ua, col : col + 1],
                    is_20cm_act[col : col + 1], m_u,
                )
                for k, v in st_loo.items():
                    stats[k][col] = v[0]

        res[f"corr_{w_name}"] = corr_w
        for k in ("up_mean_ret", "up_mean_ex", "up_win_ex", "up_ge5_cnt", "true_zt_cnt"):
            res[f"{k}_{w_name}"] = stats[k]
        pk_arg = pk_val if w_name == "6m" else None
        win_scores[w_name] = _score_single_window(stats, corr_w, is_20cm_act, peak_corr=pk_arg)
        res[f"score_{w_name}"] = win_scores[w_name]

    # Combine multi-horizon tape_score & tape_regime_shift
    s6m, s3m, s1m, s1y = win_scores["6m"], win_scores["3m"], win_scores["1m"], win_scores["1y"]
    w_sum = np.zeros(N, dtype=np.float64)
    val_sum = np.zeros(N, dtype=np.float64)
    for arr, wt in ((s6m, 0.50), (s3m, 0.35), (s1m, 0.15)):
        ok = np.isfinite(arr)
        w_sum += np.where(ok, wt, 0.0)
        val_sum += np.where(ok, arr * wt, 0.0)
    base = np.where(w_sum > 0, val_sum / np.maximum(w_sum, 1e-9), np.nan)

    # Fresh switcher boost: recent 3M+1M wave or strong confirmed 1M surge
    ok31 = np.isfinite(s3m) & np.isfinite(s1m)
    fresh31 = np.where(ok31, 0.95 * (0.65 * s3m + 0.35 * s1m), -1.0)
    ok1 = np.isfinite(s1m) & (np.nan_to_num(res["corr_1m"], nan=-1.0) >= 0.35) & (
        np.nan_to_num(res["up_win_ex_1m"], nan=0.0) >= 0.75
    )
    fresh1 = np.where(ok1, 0.88 * s1m, -1.0)
    tape_score = np.where(
        np.isfinite(base),
        np.clip(np.maximum(base, np.maximum(fresh31, fresh1)), 0.0, 100.0),
        np.nan,
    )
    res["tape_score"] = tape_score

    # Regime shift: positive = recently breaking into this mainline vs 6m/1y baseline
    sh_1_6 = np.where(np.isfinite(s1m) & np.isfinite(s6m), s1m - s6m, np.nan)
    sh_3_1y = np.where(np.isfinite(s3m) & np.isfinite(s1y), s3m - s1y, np.nan)
    sh_1_3 = np.where(np.isfinite(s1m) & np.isfinite(s3m), s1m - s3m, np.nan)
    shift = np.where(
        np.isfinite(sh_1_6) & np.isfinite(sh_3_1y),
        0.60 * sh_1_6 + 0.40 * sh_3_1y,
        np.where(np.isfinite(sh_1_6), sh_1_6, sh_1_3),
    )
    res["tape_regime_shift"] = np.clip(shift, -100.0, 100.0)
    return res


def _batch_pearson_mat(X: np.ndarray, Y: np.ndarray, min_obs: int) -> np.ndarray:
    """Exact missing-data-aware Pearson corr between X (W, N) and Y (W, M) via BLAS -> (N, M)."""
    VX = np.isfinite(X).astype(np.float64)
    VY = np.isfinite(Y).astype(np.float64)
    X0 = np.where(VX > 0.5, X, 0.0)
    Y0 = np.where(VY > 0.5, Y, 0.0)

    cnt = VX.T @ VY
    sx = X0.T @ VY
    sxx = (X0 * X0).T @ VY
    sy = VX.T @ Y0
    syy = VX.T @ (Y0 * Y0)
    sxy = X0.T @ Y0

    n = np.maximum(cnt, 1.0)
    cov = sxy - (sx * sy) / n
    vx = np.maximum(sxx - (sx * sx) / n, 0.0)
    vy = np.maximum(syy - (sy * sy) / n, 0.0)
    denom = np.sqrt(vx * vy)
    ok = (cnt >= min_obs) & (denom > 1e-12)
    out = np.full((X.shape[1], Y.shape[1]), np.nan, dtype=np.float64)
    out[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
    return out


class _Peak20dCache:
    """Precomputed snapshot-level prefix sums for O(W*N) rolling 20d peak corr across all tracks."""

    def __init__(self, X120: np.ndarray, win: int = 20, min_obs: int = 15):
        self.X = X120
        self.W, self.N = X120.shape
        self.win = win
        self.min_obs = min_obs
        self.valid_x = np.isfinite(X120)
        self.full_mask = self.valid_x.all(axis=0)
        self.full_cols = np.where(self.full_mask)[0]
        self.part_cols = np.where(~self.full_mask)[0]
        if self.W >= win and len(self.full_cols) > 0:
            Xf = X120[:, self.full_cols]
            self.Xf = Xf
            z = np.zeros((1, Xf.shape[1]), dtype=np.float64)
            cx = np.vstack([z, np.cumsum(Xf, axis=0)])
            cxx = np.vstack([z, np.cumsum(Xf * Xf, axis=0)])
            self.sx_f = cx[win:] - cx[:-win]
            self.sxx_f = cxx[win:] - cxx[:-win]
            self.vx_f = np.maximum(self.sxx_f - (self.sx_f * self.sx_f) / float(win), 0.0)
        else:
            self.Xf = None

    def compute(self, y: np.ndarray) -> np.ndarray:
        if self.W < self.win:
            return np.full(self.N, np.nan, dtype=np.float64)
        out = np.full(self.N, np.nan, dtype=np.float64)
        y_all_ok = bool(np.all(np.isfinite(y)))
        if y_all_ok and self.Xf is not None and len(self.full_cols) > 0:
            w = self.win
            cy = np.concatenate([[0.0], np.cumsum(y)])
            cyy = np.concatenate([[0.0], np.cumsum(y * y)])
            sy = (cy[w:] - cy[:-w])[:, None]
            syy = (cyy[w:] - cyy[:-w])[:, None]
            vy = np.maximum(syy - (sy * sy) / float(w), 0.0)

            xy = self.Xf * y[:, None]
            z = np.zeros((1, xy.shape[1]), dtype=np.float64)
            cxy = np.vstack([z, np.cumsum(xy, axis=0)])
            sxy = cxy[w:] - cxy[:-w]
            cov = sxy - (self.sx_f * sy) / float(w)
            denom = np.sqrt(self.vx_f * vy)
            ok = denom > 1e-12
            cr = np.where(ok, np.clip(cov / np.where(ok, denom, 1.0), -1.0, 1.0), -2.0)
            best = cr.max(axis=0)
            out[self.full_cols] = np.where(best > -1.5, best, np.nan)
            if len(self.part_cols) > 0:
                pv, _ = _rolling_peak_corr(self.X[:, self.part_cols], y, [], self.win, self.min_obs)
                out[self.part_cols] = pv
        else:
            pv, _ = _rolling_peak_corr(self.X, y, [], self.win, self.min_obs)
            out[:] = pv
        return out


def load_taxonomy(path: Path) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str], Dict[str, List[str]]]:
    """Return l1_names, l2_names, l2_to_l1, l1_to_l2s from mainline_taxonomy_v1.json."""
    with open(path, "r", encoding="utf-8") as f:
        tax = json.load(f)
    l1_names: Dict[str, str] = {}
    l2_names: Dict[str, str] = {}
    l2_to_l1: Dict[str, str] = {}
    l1_to_l2s: Dict[str, List[str]] = {}
    for m in tax["mainlines"]:
        l1_id = str(m["l1_id"])
        l1_names[l1_id] = str(m["l1_name"])
        subs: List[str] = []
        for s in m.get("subsectors", []):
            l2_id = str(s["l2_id"])
            l2_names[l2_id] = str(s["l2_name"])
            l2_to_l1[l2_id] = l1_id
            subs.append(l2_id)
        l1_to_l2s[l1_id] = sorted(subs)
    return l1_names, l2_names, l2_to_l1, l1_to_l2s


def _read_pillar_slice(path: Path, score_col: str, share_col: str, truncate_date: Optional[str]) -> pd.DataFrame:
    cols = ["as_of_date", "code6", "l1_id", "l2_id", score_col, share_col]
    df = pd.read_parquet(path, columns=cols)
    df["as_of_date"] = df["as_of_date"].astype(str).str[:10]
    if truncate_date:
        df = df[df["as_of_date"] <= truncate_date]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["l1_id"] = df["l1_id"].astype(str)
    df["l2_id"] = df["l2_id"].fillna("").astype(str)
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce").fillna(0.0).astype(np.float64)
    df[share_col] = pd.to_numeric(df[share_col], errors="coerce").fillna(0.0).astype(np.float64)
    df = df.groupby(["as_of_date", "code6", "l1_id", "l2_id"], as_index=False)[[score_col, share_col]].max()
    return df


def load_upstream_evidence(
    p1_path: Path, p2_path: Path, p3_path: Path, debunk_path: Path, truncate_date: Optional[str]
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Load Pillar 1/2/3 + Debunk strictly <= truncate_date, indexed by as_of_date."""
    p1 = _read_pillar_slice(p1_path, "fund_score", "fund_share", truncate_date)
    p2 = _read_pillar_slice(p2_path, "sell_score", "sell_share", truncate_date)
    p3 = _read_pillar_slice(p3_path, "hot_score", "hot_share", truncate_date)

    ev = p1.merge(p2, on=["as_of_date", "code6", "l1_id", "l2_id"], how="outer")
    ev = ev.merge(p3, on=["as_of_date", "code6", "l1_id", "l2_id"], how="outer")
    for c in ("fund_score", "fund_share", "sell_score", "sell_share", "hot_score", "hot_share"):
        ev[c] = ev[c].fillna(0.0)

    ev_by_date: Dict[str, pd.DataFrame] = {
        str(k): g.reset_index(drop=True) for k, g in ev.groupby("as_of_date", sort=False)
    }

    deb_by_date: Dict[str, pd.DataFrame] = {}
    if debunk_path.exists():
        deb = pd.read_parquet(debunk_path, columns=["as_of_date", "code6", "l1_id", "debunk_level", "debunk_penalty"])
        deb["as_of_date"] = deb["as_of_date"].astype(str).str[:10]
        if truncate_date:
            deb = deb[deb["as_of_date"] <= truncate_date]
        deb["code6"] = deb["code6"].astype(str).str.zfill(6)
        deb["l1_id"] = deb["l1_id"].astype(str)
        deb_by_date = {str(k): g.reset_index(drop=True) for k, g in deb.groupby("as_of_date", sort=False)}
    return ev_by_date, deb_by_date


def select_snapshot_anchors(
    ev_df: Optional[pd.DataFrame],
    deb_df: Optional[pd.DataFrame],
    c2loc: Dict[str, int],
    eligible_mask: np.ndarray,
    l1_names: Dict[str, str],
    l2_names: Dict[str, str],
    l2_to_l1: Dict[str, str],
) -> Tuple[
    Dict[Tuple[str, str, str], List[Tuple[int, str, float]]],  # (level, l1_id, track_id) -> [(local_col, code6, score)]
    Dict[str, int],  # track_id -> active_stock_cnt in P1+P2+P3
    pd.DataFrame,    # deduplicated valid candidate (code6, l1_id, l2_id) for this snapshot
]:
    """Select strict PIT pure-core anchor baskets (5..25 stocks) for every active L1 and L2."""
    empty_cand = pd.DataFrame(columns=["code6", "l1_id", "l2_id", "local_col"])
    if ev_df is None or len(ev_df) == 0:
        return {}, {}, empty_cand

    df = ev_df[ev_df["code6"].isin(c2loc) & ev_df["l1_id"].isin(l1_names)].copy()
    if len(df) == 0:
        return {}, {}, empty_cand
    df["local_col"] = df["code6"].map(c2loc).astype(np.int32)

    # Multi-pillar raw evidence score + corroboration multiplier
    n_pil = (
        (df["fund_score"] > 0).astype(np.int8)
        + (df["sell_score"] > 0).astype(np.int8)
        + (df["hot_score"] > 0).astype(np.int8)
    )
    mult_pil = np.where(n_pil >= 3, 1.30, np.where(n_pil == 2, 1.18, 1.00))
    df["raw_ev"] = (0.45 * df["fund_score"] + 0.25 * df["sell_score"] + 0.30 * df["hot_score"]) * mult_pil

    # Apply strict PIT debunk penalties / exclusions
    deb_excl = set()
    deb_soft = set()
    if deb_df is not None and len(deb_df) > 0:
        for row in deb_df.itertuples(index=False):
            key = (str(row.code6), str(row.l1_id))
            if int(row.debunk_level) >= 2 or float(row.debunk_penalty) >= 25.0:
                deb_excl.add(key)
            elif int(row.debunk_level) == 1:
                deb_soft.add(key)

    keys_exact = list(zip(df["code6"], df["l1_id"]))
    keys_all = list(zip(df["code6"], ["ALL"] * len(df)))
    is_hard_deb = np.array([(k1 in deb_excl) or (k2 in deb_excl) for k1, k2 in zip(keys_exact, keys_all)], dtype=bool)
    is_soft_deb = np.array([(k1 in deb_soft) or (k2 in deb_soft) for k1, k2 in zip(keys_exact, keys_all)], dtype=bool)
    df["raw_ev"] = np.where(is_soft_deb, df["raw_ev"] * 0.5, df["raw_ev"])

    # Candidate pairs for output retention (valid l2_id only)
    cand_df = df[df["l2_id"].isin(l2_names)][["code6", "l1_id", "l2_id", "local_col"]].drop_duplicates().copy()

    # Eligibility for anchor basket: non-ST, listed>=20d, traded>=30/60d, not hard-debunked
    df["elig"] = eligible_mask[df["local_col"].to_numpy()] & (~is_hard_deb) & (df["raw_ev"] > 0)
    stock_tot = df.groupby("code6")["raw_ev"].transform("sum").clip(lower=1e-6)
    l1_tot = df.groupby(["code6", "l1_id"])["raw_ev"].transform("sum")
    df["l1_purity"] = l1_tot / stock_tot
    df["l2_purity"] = df["raw_ev"] / stock_tot

    active_cnt: Dict[str, int] = {}
    for l1_id, cnt in df[df["raw_ev"] >= 10.0].groupby("l1_id")["code6"].nunique().items():
        active_cnt[str(l1_id)] = int(cnt)
    for l2_id, cnt in df[(df["l2_id"].isin(l2_names)) & (df["raw_ev"] >= 10.0)].groupby("l2_id")["code6"].nunique().items():
        active_cnt[str(l2_id)] = int(cnt)

    baskets: Dict[Tuple[str, str, str], List[Tuple[int, str, float]]] = {}
    elig_df = df[df["elig"]]

    # L1 anchor baskets (target 20, cap 25, min 5)
    l1_agg = elig_df.groupby(["l1_id", "code6", "local_col"], as_index=False).agg(
        raw_ev=("raw_ev", "max"), l1_purity=("l1_purity", "max")
    )
    l1_agg["anchor_score"] = l1_agg["raw_ev"] * (0.40 + 0.60 * l1_agg["l1_purity"])
    for l1_id in sorted(l1_names.keys()):
        sub = l1_agg[l1_agg["l1_id"] == l1_id]
        if len(sub) < 5:
            continue
        p1 = sub[(sub["l1_purity"] >= 0.40) & (sub["raw_ev"] >= 12.0)].sort_values(["anchor_score", "code6"], ascending=[False, True])
        chosen = p1.head(25)
        if len(chosen) < 15:
            p2 = sub[~sub["code6"].isin(chosen["code6"]) & (sub["l1_purity"] >= 0.20) & (sub["raw_ev"] >= 5.0)].sort_values(["anchor_score", "code6"], ascending=[False, True])
            chosen = pd.concat([chosen, p2.head(15 - len(chosen))], ignore_index=True)
        if len(chosen) < 5:
            p3 = sub[~sub["code6"].isin(chosen["code6"])].sort_values(["anchor_score", "code6"], ascending=[False, True])
            chosen = pd.concat([chosen, p3.head(5 - len(chosen))], ignore_index=True)
        if len(chosen) >= 5:
            chosen = chosen.sort_values(["anchor_score", "code6"], ascending=[False, True])
            baskets[("L1", l1_id, l1_id)] = [
                (int(r.local_col), str(r.code6), float(r.anchor_score)) for r in chosen.itertuples(index=False)
            ]

    # L2 anchor baskets (target 15..20, cap 20, min 5)
    l2_elig = elig_df[elig_df["l2_id"].isin(l2_names)].copy()
    l2_elig["anchor_score"] = l2_elig["raw_ev"] * (0.35 + 0.65 * l2_elig["l2_purity"])
    for l2_id in sorted(l2_names.keys()):
        sub = l2_elig[l2_elig["l2_id"] == l2_id]
        if len(sub) < 5:
            continue
        l1_id = l2_to_l1[l2_id]
        p1 = sub[(sub["l2_purity"] >= 0.30) & (sub["raw_ev"] >= 12.0)].sort_values(["anchor_score", "code6"], ascending=[False, True])
        chosen = p1.head(20)
        if len(chosen) < 15:
            p2 = sub[~sub["code6"].isin(chosen["code6"]) & (sub["l2_purity"] >= 0.15) & (sub["raw_ev"] >= 5.0)].sort_values(["anchor_score", "code6"], ascending=[False, True])
            chosen = pd.concat([chosen, p2.head(15 - len(chosen))], ignore_index=True)
        if len(chosen) < 5:
            p3 = sub[~sub["code6"].isin(chosen["code6"])].sort_values(["anchor_score", "code6"], ascending=[False, True])
            chosen = pd.concat([chosen, p3.head(5 - len(chosen))], ignore_index=True)
        if len(chosen) >= 5:
            chosen = chosen.sort_values(["anchor_score", "code6"], ascending=[False, True])
            baskets[("L2", l1_id, l2_id)] = [
                (int(r.local_col), str(r.code6), float(r.anchor_score)) for r in chosen.itertuples(index=False)
            ]
    return baskets, active_cnt, cand_df


def _compute_snapshot_all_tracks(
    R_win: np.ndarray,
    E_win: np.ndarray,
    EC_win: np.ndarray,
    LD_win: np.ndarray,
    ST_win: np.ndarray,
    is_20cm_act: np.ndarray,
    baskets: Dict[Tuple[str, str, str], List[Tuple[int, str, float]]],
) -> Tuple[List[Tuple[str, str, str]], Dict[Tuple[str, str, str], Dict[str, np.ndarray]]]:
    """Compute all active L1 & L2 track metrics in one BLAS-batched snapshot pass + exact LOO."""
    track_keys = sorted(baskets.keys())
    M = len(track_keys)
    W_max, N = R_win.shape
    if M == 0:
        return [], {}

    Y_mat = np.full((W_max, M), np.nan, dtype=np.float64)
    a_sums: List[np.ndarray] = []
    a_cnts: List[np.ndarray] = []
    a_cols_list: List[np.ndarray] = []

    for j, tk in enumerate(track_keys):
        cols = np.array(sorted(x[0] for x in baskets[tk]), dtype=np.int32)
        ml_ex, a_s, a_c = _build_anchor_excess(EC_win, cols, min_members=3)
        Y_mat[:, j] = ml_ex
        a_sums.append(a_s)
        a_cnts.append(a_c)
        a_cols_list.append(cols)

    # Batch Pearson corr across ALL tracks simultaneously via BLAS
    corr_mats: Dict[str, np.ndarray] = {}
    for w_name, w_len, _, min_c in WINDOWS:
        wl = min(w_len, W_max)
        st = W_max - wl
        corr_mats[w_name] = _batch_pearson_mat(EC_win[st:], Y_mat[st:], min_obs=min_c)

    # Precompute snapshot X prefix sums once for rolling 20d peak corr
    w6 = min(120, W_max)
    s6 = W_max - w6
    pk_cache = _Peak20dCache(EC_win[s6:], win=20, min_obs=15)

    out_metrics: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}
    for j, tk in enumerate(track_keys):
        ml_ex = Y_mat[:, j]
        cols = a_cols_list[j]
        a_s, a_c = a_sums[j], a_cnts[j]

        # Build exact leave-one-out mainline series for <=25 anchor stocks
        loo_map: Dict[int, np.ndarray] = {}
        for col in cols:
            x = EC_win[:, col]
            hx = np.isfinite(x)
            cl = a_c - hx.astype(np.int32)
            sl = a_s - np.where(hx, x, 0.0)
            loo_map[int(col)] = np.where(cl >= 3, sl / np.maximum(cl, 1), np.nan)

        pk_val = pk_cache.compute(ml_ex[s6:])
        for col, yl in loo_map.items():
            pv, _ = _rolling_peak_corr(EC_win[s6:, col : col + 1], yl[s6:], [], win=20, min_obs=15)
            pk_val[col] = pv[0]

        tr: Dict[str, np.ndarray] = {"ml_ex": ml_ex, "anchor_cnt_day": a_c, "peak_20d_corr": pk_val}
        win_scores: Dict[str, np.ndarray] = {}

        for w_name, w_len, top_k, min_c in WINDOWS:
            wl = min(w_len, W_max)
            st = W_max - wl
            ml_w = ml_ex[st:]
            corr_w = corr_mats[w_name][:, j].copy()
            up_rel = _select_top_up_days(ml_w, top_k)
            min_up = max(2, min(4, len(up_rel) // 3)) if len(up_rel) > 0 else 999
            if len(up_rel) > 0:
                ua = st + up_rel
                stats = _compute_upday_stats(R_win[ua], E_win[ua], LD_win[ua], ST_win[ua], is_20cm_act, min_up)
            else:
                stats = _compute_upday_stats(R_win[:0], E_win[:0], LD_win[:0], ST_win[:0], is_20cm_act, 999)

            for col, yl in loo_map.items():
                yl_w = yl[st:]
                corr_w[col] = _pearson_cols_vs_vec(EC_win[st:, col : col + 1], yl_w, min_obs=min_c)[0]
                up_loo = _select_top_up_days(yl_w, top_k)
                if len(up_loo) > 0:
                    ua_l = st + up_loo
                    m_u = max(2, min(4, len(up_loo) // 3))
                    st_l = _compute_upday_stats(
                        R_win[ua_l, col : col + 1], E_win[ua_l, col : col + 1],
                        LD_win[ua_l, col : col + 1], ST_win[ua_l, col : col + 1],
                        is_20cm_act[col : col + 1], m_u,
                    )
                    for k, v in st_l.items():
                        stats[k][col] = v[0]

            tr[f"corr_{w_name}"] = corr_w
            for k in ("up_mean_ret", "up_mean_ex", "up_win_ex", "up_ge5_cnt", "true_zt_cnt"):
                tr[f"{k}_{w_name}"] = stats[k]
            win_scores[w_name] = _score_single_window(stats, corr_w, is_20cm_act, peak_corr=pk_val if w_name == "6m" else None)

        _finalize_track_summary_fields(tr, win_scores, N)
        out_metrics[tk] = tr
    return track_keys, out_metrics


def _finalize_track_summary_fields(
    tr: Dict[str, np.ndarray], win_scores: Dict[str, np.ndarray], N: int
) -> None:
    """Populate primary up_* columns, tape_score (0-100), and tape_regime_shift."""
    s6m, s3m, s1m = win_scores["6m"], win_scores["3m"], win_scores["1m"]
    w_sum = np.zeros(N, dtype=np.float64)
    val_sum = np.zeros(N, dtype=np.float64)
    for arr, wt in ((s6m, 0.50), (s3m, 0.35), (s1m, 0.15)):
        ok = np.isfinite(arr)
        w_sum += np.where(ok, wt, 0.0)
        val_sum += np.where(ok, arr * wt, 0.0)
    base = np.where(w_sum > 0, val_sum / np.maximum(w_sum, 1e-9), np.nan)

    ok31 = np.isfinite(s3m) & np.isfinite(s1m)
    fresh31 = np.where(ok31, 0.95 * (0.65 * s3m + 0.35 * s1m), -1.0)
    ok1 = (
        np.isfinite(s1m)
        & (np.nan_to_num(tr["corr_1m"], nan=-1.0) >= 0.35)
        & (np.nan_to_num(tr["up_win_ex_1m"], nan=0.0) >= 0.75)
    )
    fresh1 = np.where(ok1, 0.88 * s1m, -1.0)
    tr["tape_score"] = np.where(
        np.isfinite(base), np.clip(np.maximum(base, np.maximum(fresh31, fresh1)), 0.0, 100.0), np.nan
    )

    # Exact schema_spec Section 2.4.3: tape_regime_shift = corr_1m - max(corr_6m, corr_1y)
    c1, c3, c6, cy = tr["corr_1m"], tr["corr_3m"], tr["corr_6m"], tr["corr_1y"]
    base_c = np.where(
        np.isfinite(c6) & np.isfinite(cy),
        np.maximum(c6, cy),
        np.where(np.isfinite(c6), c6, np.where(np.isfinite(cy), cy, c3)),
    )
    tr["tape_regime_shift"] = np.where(np.isfinite(c1) & np.isfinite(base_c), c1 - base_c, np.nan)

    # Primary up-day fields: 6m primary with graceful 3m -> 1m fallback for recent IPOs
    has6 = np.isfinite(tr["up_mean_ex_6m"])
    has3 = np.isfinite(tr["up_mean_ex_3m"])
    for src, dst in (
        ("up_mean_ret", "up_mean_ret"),
        ("up_mean_ex", "up_mean_ex"),
        ("up_win_ex", "up_win_ex"),
        ("up_ge5_cnt", "up_ge5_cnt"),
        ("true_zt_cnt", "up_true_zt_cnt"),
    ):
        tr[dst] = np.where(has6, tr[f"{src}_6m"], np.where(has3, tr[f"{src}_3m"], tr[f"{src}_1m"]))


def _build_snapshot_tape_df(
    sd: str,
    act_codes: np.ndarray,
    cand_df: pd.DataFrame,
    out_metrics: Dict[Tuple[str, str, str], Dict[str, np.ndarray]],
    l1_names: Dict[str, str],
    l2_names: Dict[str, str],
    l2_to_l1: Dict[str, str],
) -> pd.DataFrame:
    """Assemble (as_of_date, code6, l1_id, l2_id) tape rows: all P1/2/3 candidates + Top 5 L2 by tape_score."""
    N = len(act_codes)
    l2_keys = sorted([tk for tk in out_metrics.keys() if tk[0] == "L2"])
    selected_pairs: Dict[Tuple[int, str], str] = {}  # (local_col, l2_id) -> l1_id

    # 1. Retain 100% of Pillar 1/2/3 candidate (code6, l1_id, l2_id)
    if len(cand_df) > 0:
        for r in cand_df.itertuples(index=False):
            selected_pairs[(int(r.local_col), str(r.l2_id))] = str(r.l1_id)

    # 2. Add Top 5 active L2 tracks by tape_score per stock (pure tape resonance)
    if len(l2_keys) > 0:
        M2 = len(l2_keys)
        S_mat = np.full((N, M2), -1.0, dtype=np.float64)
        for j, tk in enumerate(l2_keys):
            ts = out_metrics[tk]["tape_score"]
            S_mat[:, j] = np.where(np.isfinite(ts), ts, -1.0)
        k_top = min(5, M2)
        # Deterministic descending tie-break by track_id asc (j asc): negate small epsilon*j
        S_tie = S_mat - (np.arange(M2, dtype=np.float64)[None, :] * 1e-9)
        top_idx = np.argpartition(-S_tie, k_top - 1, axis=1)[:, :k_top]
        for i in range(N):
            for j in top_idx[i]:
                if S_mat[i, j] >= 20.0:
                    _, l1_id, l2_id = l2_keys[j]
                    selected_pairs[(i, l2_id)] = l1_id

    if not selected_pairs:
        return pd.DataFrame()

    # Group selected pairs by l2_id for fast vectorized extraction
    by_l2: Dict[str, List[int]] = {}
    for (col_i, l2_id) in selected_pairs.keys():
        by_l2.setdefault(l2_id, []).append(col_i)

    chunks: List[pd.DataFrame] = []
    for l2_id in sorted(by_l2.keys()):
        l1_id = l2_to_l1[l2_id]
        tr = out_metrics.get(("L2", l1_id, l2_id)) or out_metrics.get(("L1", l1_id, l1_id))
        if tr is None:
            continue
        cols_arr = np.array(sorted(by_l2[l2_id]), dtype=np.int32)
        l1_tr = out_metrics.get(("L1", l1_id, l1_id))
        l1_ts = l1_tr["tape_score"][cols_arr].astype(np.float32) if l1_tr is not None else np.full(len(cols_arr), np.nan, dtype=np.float32)
        chunks.append(pd.DataFrame({
            "as_of_date": sd,
            "code6": act_codes[cols_arr],
            "l1_id": l1_id,
            "l1_name": l1_names[l1_id],
            "l2_id": l2_id,
            "l2_name": l2_names[l2_id],
            "up_mean_ret": tr["up_mean_ret"][cols_arr].astype(np.float32),
            "up_mean_ex": tr["up_mean_ex"][cols_arr].astype(np.float32),
            "up_win_ex": tr["up_win_ex"][cols_arr].astype(np.float32),
            "up_ge5_cnt": tr["up_ge5_cnt"][cols_arr].astype(np.int16),
            "up_true_zt_cnt": tr["up_true_zt_cnt"][cols_arr].astype(np.int16),
            "corr_1m": tr["corr_1m"][cols_arr].astype(np.float32),
            "corr_3m": tr["corr_3m"][cols_arr].astype(np.float32),
            "corr_6m": tr["corr_6m"][cols_arr].astype(np.float32),
            "corr_1y": tr["corr_1y"][cols_arr].astype(np.float32),
            "peak_20d_corr": tr["peak_20d_corr"][cols_arr].astype(np.float32),
            "tape_regime_shift": tr["tape_regime_shift"][cols_arr].astype(np.float32),
            "tape_score": tr["tape_score"][cols_arr].astype(np.float32),
            "up_mean_ex_1m": tr["up_mean_ex_1m"][cols_arr].astype(np.float32),
            "up_mean_ex_3m": tr["up_mean_ex_3m"][cols_arr].astype(np.float32),
            "l1_tape_score": l1_ts,
        }))
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def _cum_ret(daily_r: np.ndarray) -> float:
    v = daily_r[np.isfinite(daily_r)]
    if len(v) == 0:
        return float("nan")
    return float(np.prod(1.0 + np.clip(v, -0.30, 0.30)) - 1.0)


def _classify_regime_tag(
    level: str, ex1m: float, ex3m: float, ex_vs_l1_1m: float, rank_in_mkt: int
) -> str:
    e1 = 0.0 if not np.isfinite(ex1m) else ex1m
    e3 = 0.0 if not np.isfinite(ex3m) else ex3m
    el1 = 0.0 if not np.isfinite(ex_vs_l1_1m) else ex_vs_l1_1m
    if level == "L1":
        if e1 >= 0.04 and (e3 >= 0.04 or rank_in_mkt <= 5):
            return "主升领涨"
        if e1 >= 0.012 or (e3 >= 0.06 and e1 >= -0.01):
            return "强势轮动"
        if e1 <= -0.03 or (e1 < 0.0 and e3 <= -0.05):
            return "退潮走弱"
        return "分化震荡"
    else:
        if e1 >= 0.04 and el1 >= -0.005:
            return "主升领涨"
        if e1 >= 0.012 or (el1 >= 0.018 and e1 >= -0.01):
            return "强势轮动"
        if e1 <= -0.03 or (el1 <= -0.035 and e1 < 0.01):
            return "退潮走弱"
        return "分化震荡"


def _build_snapshot_regime_rows(
    sd: str,
    baskets: Dict[Tuple[str, str, str], List[Tuple[int, str, float]]],
    out_metrics: Dict[Tuple[str, str, str], Dict[str, np.ndarray]],
    active_cnt: Dict[str, int],
    mkt_ew_win: np.ndarray,
    amt_win: np.ndarray,
    all_amt_win: np.ndarray,
    R_win: np.ndarray,
    ST_win: np.ndarray,
    is_20cm_act: np.ndarray,
    l1_names: Dict[str, str],
    l2_names: Dict[str, str],
    pit_names: Dict[str, str],
    prev_l2_rank: Dict[str, int],
) -> Tuple[List[dict], Dict[str, int]]:
    """Build strict PIT L1 & L2 mainline rotation rows for mainline_wave_regime_pit.parquet."""
    W = len(mkt_ew_win)
    w20, w60, w120 = min(20, W), min(60, W), min(120, W)
    mkt_1m = _cum_ret(mkt_ew_win[W - w20 :])
    mkt_3m = _cum_ret(mkt_ew_win[W - w60 :])
    mkt_6m = _cum_ret(mkt_ew_win[W - w120 :])
    tot_amt_20 = max(float(np.sum(all_amt_win[W - w20 :])), 1e-6)
    tot_amt_60 = max(float(np.sum(all_amt_win[W - w60 :])), 1e-6)

    raw_rows: List[dict] = []
    l1_ex1m_map: Dict[str, float] = {}
    l1_ex3m_map: Dict[str, float] = {}

    for tk in sorted(out_metrics.keys()):
        level, l1_id, track_id = tk
        tr = out_metrics[tk]
        ml_ex = tr["ml_ex"]
        ml_raw = ml_ex + mkt_ew_win
        ret_1m = _cum_ret(ml_raw[W - w20 :])
        ret_3m = _cum_ret(ml_raw[W - w60 :])
        ret_6m = _cum_ret(ml_raw[W - w120 :])
        ex_1m = ret_1m - mkt_1m if np.isfinite(ret_1m) else float("nan")
        ex_3m = ret_3m - mkt_3m if np.isfinite(ret_3m) else float("nan")
        ex_6m = ret_6m - mkt_6m if np.isfinite(ret_6m) else float("nan")
        if level == "L1":
            l1_ex1m_map[l1_id] = ex_1m
            l1_ex3m_map[l1_id] = ex_3m

        anc = baskets[tk]
        anc_cols = np.array([x[0] for x in anc], dtype=np.int32)
        amt20 = float(np.sum(amt_win[W - w20 :, anc_cols]))
        amt60 = float(np.sum(amt_win[W - w60 :, anc_cols]))
        amt_sh_1m = amt20 / tot_amt_20
        amt_sh_3m = amt60 / tot_amt_60
        amt_chg = amt_sh_1m / max(amt_sh_3m, 1e-9)

        # True limit-up density in past 20d among anchor basket
        R20 = R_win[W - w20 :, anc_cols]
        ST20 = ST_win[W - w20 :, anc_cols]
        zt20 = np.where(is_20cm_act[None, anc_cols], R20 >= 0.195, (~ST20) & (R20 >= 0.095))
        zt_dens = float(np.sum(np.isfinite(R20) & zt20)) / max(w20 * len(anc_cols), 1)

        # Deterministic PIT leader selection within anchor basket
        ts_arr = tr["tape_score"]
        max_as = max((x[2] for x in anc), default=1.0)
        best_score, leader_code = -1e9, anc[0][1]
        for col, code6, ascore in anc:
            ts_v = float(ts_arr[col]) if np.isfinite(ts_arr[col]) else 0.0
            comb = 0.65 * ts_v + 0.35 * (100.0 * ascore / max(max_as, 1e-6))
            if (comb > best_score) or (comb == best_score and code6 < leader_code):
                best_score, leader_code = comb, code6

        raw_rows.append({
            "as_of_date": sd, "level": level, "l1_id": l1_id, "l1_name": l1_names[l1_id],
            "track_id": track_id, "track_name": l1_names[l1_id] if level == "L1" else l2_names[track_id],
            "ret_1m": ret_1m, "ret_3m": ret_3m, "ret_6m": ret_6m,
            "ex_ret_1m": ex_1m, "ex_ret_3m": ex_3m, "ex_ret_6m": ex_6m,
            "amt_share_1m": amt_sh_1m, "amt_share_chg_1m_vs_3m": amt_chg, "zt_density_1m": zt_dens,
            "anchor_cnt": len(anc), "active_stock_cnt": active_cnt.get(track_id, len(anc)),
            "leader_code6": leader_code, "leader_name": pit_names.get(leader_code, leader_code),
            "ex_ret_vs_l1_1m": 0.0, "ex_ret_vs_l1_3m": 0.0,
            "_sort_key": 0.65 * (0.0 if not np.isfinite(ex_1m) else ex_1m) + 0.35 * (0.0 if not np.isfinite(ex_3m) else ex_3m),
        })
    return _rank_and_tag_regime_rows(raw_rows, l1_ex1m_map, l1_ex3m_map, prev_l2_rank)


def _rank_and_tag_regime_rows(
    raw_rows: List[dict],
    l1_ex1m_map: Dict[str, float],
    l1_ex3m_map: Dict[str, float],
    prev_l2_rank: Dict[str, int],
) -> Tuple[List[dict], Dict[str, int]]:
    """Assign rank_in_market, rank_within_l1, regime_tag, and L1 leading/fading L2 summaries."""
    l1_rows = [r for r in raw_rows if r["level"] == "L1"]
    l2_rows = [r for r in raw_rows if r["level"] == "L2"]

    l1_rows.sort(key=lambda r: (-r["_sort_key"], r["track_id"]))
    for rank_i, r in enumerate(l1_rows, start=1):
        r["rank_in_market"] = rank_i
        r["rank_within_l1"] = 0
        r["rank_within_l1_prev_1m"] = 0
        r["rank_delta_1m"] = 0
        r["regime_tag"] = _classify_regime_tag("L1", r["ex_ret_1m"], r["ex_ret_3m"], 0.0, rank_i)

    l2_rows.sort(key=lambda r: (-r["_sort_key"], r["track_id"]))
    for rank_i, r in enumerate(l2_rows, start=1):
        r["rank_in_market"] = rank_i
        p1 = l1_ex1m_map.get(r["l1_id"], float("nan"))
        p3 = l1_ex3m_map.get(r["l1_id"], float("nan"))
        r["ex_ret_vs_l1_1m"] = (r["ex_ret_1m"] - p1) if (np.isfinite(r["ex_ret_1m"]) and np.isfinite(p1)) else 0.0
        r["ex_ret_vs_l1_3m"] = (r["ex_ret_3m"] - p3) if (np.isfinite(r["ex_ret_3m"]) and np.isfinite(p3)) else 0.0

    # Rank L2 within each parent L1 strictly by 1M relative + 3M relative momentum
    by_l1: Dict[str, List[dict]] = {}
    for r in l2_rows:
        by_l1.setdefault(r["l1_id"], []).append(r)

    cur_l2_rank: Dict[str, int] = {}
    l1_summaries: Dict[str, Tuple[str, str]] = {}
    for l1_id, subs in by_l1.items():
        subs.sort(key=lambda r: (-(0.75 * r["ex_ret_vs_l1_1m"] + 0.25 * r["ex_ret_vs_l1_3m"]), r["track_id"]))
        for sub_rk, r in enumerate(subs, start=1):
            r["rank_within_l1"] = sub_rk
            prev_rk = prev_l2_rank.get(r["track_id"], sub_rk)
            r["rank_within_l1_prev_1m"] = prev_rk
            r["rank_delta_1m"] = prev_rk - sub_rk
            r["regime_tag"] = _classify_regime_tag("L2", r["ex_ret_1m"], r["ex_ret_3m"], r["ex_ret_vs_l1_1m"], r["rank_in_market"])
            r["leading_l2_top3"] = ""
            r["fading_l2_top2"] = ""
            cur_l2_rank[r["track_id"]] = sub_rk
        lead_str = ",".join(f"{s['track_name']}({s['ex_ret_1m']*100:+.1f}%)" for s in subs[:2])
        fade_str = ",".join(f"{s['track_name']}({s['ex_ret_1m']*100:+.1f}%)" for s in reversed(subs[-2:])) if len(subs) >= 2 else ""
        l1_summaries[l1_id] = (lead_str, fade_str)

    for r in l1_rows:
        ls, fs = l1_summaries.get(r["l1_id"], ("", ""))
        r["leading_l2_top3"] = ls
        r["fading_l2_top2"] = fs

    all_rows = l1_rows + l2_rows
    for r in all_rows:
        r.pop("_sort_key", None)
    return all_rows, cur_l2_rank


def run_pipeline(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_regime = Path(args.out_regime) if args.out_regime else (
        out_dir / "mainline_wave_regime_pit.parquet" if args.out_dir != str(OUT_DIR)
        else MASTER_DIR / "mainline_wave_regime_pit.parquet"
    )
    tax_path = Path(args.taxonomy)
    p1_path = Path(args.p1) if args.p1 else (out_dir / "evidence_pillar1_pit.parquet" if (out_dir / "evidence_pillar1_pit.parquet").exists() else OUT_DIR / "evidence_pillar1_pit.parquet")
    p2_path = Path(args.p2) if args.p2 else (out_dir / "evidence_pillar2_pit.parquet" if (out_dir / "evidence_pillar2_pit.parquet").exists() else OUT_DIR / "evidence_pillar2_pit.parquet")
    p3_path = Path(args.p3) if args.p3 else (out_dir / "evidence_pillar3_pit.parquet" if (out_dir / "evidence_pillar3_pit.parquet").exists() else OUT_DIR / "evidence_pillar3_pit.parquet")
    deb_path = Path(args.debunk) if args.debunk else (out_dir / "debunk_flags_pit.parquet" if (out_dir / "debunk_flags_pit.parquet").exists() else OUT_DIR / "debunk_flags_pit.parquet")

    l1_names, l2_names, l2_to_l1, _ = load_taxonomy(tax_path)
    panel = load_market_panel(args.truncate_date)
    ev_by_date, deb_by_date = load_upstream_evidence(p1_path, p2_path, p3_path, deb_path, args.truncate_date)
    print(f"[pillar4] Loaded panel ({panel.ret_mat.shape}) + upstream evidence in {time.time()-t0:.2f}s | snaps={len(panel.snapshot_dates)}")

    exret_dfs: List[pd.DataFrame] = []
    anchor_rows: List[dict] = []
    tape_dfs: List[pd.DataFrame] = []
    regime_rows: List[dict] = []
    prev_l2_rank: Dict[str, int] = {}

    t_loop = time.time()
    for snap_i, (t_idx, sd) in enumerate(zip(panel.snapshot_indices, panel.snapshot_dates)):
        as_of_ns = panel.dates[t_idx].astype("int64")
        act_cols = np.where(panel.first_date_ns <= as_of_ns)[0]
        act_codes = panel.codes[act_cols]
        c2loc = {c: i for i, c in enumerate(act_codes)}

        s250 = max(0, t_idx - 249)
        R_win = panel.ret_mat[s250 : t_idx + 1, act_cols]
        E_win = panel.ex_mat[s250 : t_idx + 1, act_cols]
        EC_win = panel.ex_clip_mat[s250 : t_idx + 1, act_cols]
        LD_win = panel.listed_days_mat[s250 : t_idx + 1, act_cols]
        ST_win = panel.is_st_mat[s250 : t_idx + 1, act_cols]
        AMT_win = panel.amt_yi_mat[s250 : t_idx + 1, act_cols]
        is20_act = panel.is_20cm[act_cols]
        mkt_ew_win = panel.r_all_a_ew[s250 : t_idx + 1]
        all_amt_win = panel.all_a_amt_yi[s250 : t_idx + 1]
        d_win = np.array(panel.date_strs[s250 : t_idx + 1], dtype=object)

        # Eligibility at snapshot t: non-ST, listed>=20d, traded >=30 of last 60d
        w60 = min(60, R_win.shape[0])
        traded_60 = np.isfinite(R_win[-w60:]).sum(axis=0)
        elig_mask = (~ST_win[-1]) & (LD_win[-1] >= 20) & (traded_60 >= 30)

        baskets, active_cnt, cand_df = select_snapshot_anchors(
            ev_by_date.get(sd), deb_by_date.get(sd), c2loc, elig_mask, l1_names, l2_names, l2_to_l1
        )
        if not baskets:
            continue

        track_keys, out_metrics = _compute_snapshot_all_tracks(
            R_win, E_win, EC_win, LD_win, ST_win, is20_act, baskets
        )

        # 1 & 2. Collect track_daily_exret_pit & track_anchor_baskets_pit
        for tk in track_keys:
            level, l1_id, track_id = tk
            t_name = l1_names[l1_id] if level == "L1" else l2_names[track_id]
            tr = out_metrics[tk]
            ml_ex = tr["ml_ex"]
            a_c = tr["anchor_cnt_day"]
            ok_d = np.isfinite(ml_ex) & (a_c >= 3)
            if np.any(ok_d):
                exret_dfs.append(pd.DataFrame({
                    "as_of_date": sd, "level": level, "l1_id": l1_id, "track_id": track_id,
                    "track_name": t_name, "trade_date": d_win[ok_d],
                    "raw_ret": (ml_ex[ok_d] + mkt_ew_win[ok_d]).astype(np.float64),
                    "ex_ret": ml_ex[ok_d].astype(np.float64),
                    "mkt_ew_ret": mkt_ew_win[ok_d].astype(np.float64),
                    "anchor_cnt": a_c[ok_d].astype(np.int32),
                }))
            for _, code6, ascore in baskets[tk]:
                anchor_rows.append({
                    "as_of_date": sd, "level": level, "l1_id": l1_id,
                    "track_id": track_id, "code6": code6, "anchor_score": np.float32(ascore),
                })

        # 3. Collect evidence_pillar4_tape_pit
        tdf = _build_snapshot_tape_df(sd, act_codes, cand_df, out_metrics, l1_names, l2_names, l2_to_l1)
        if len(tdf) > 0:
            tape_dfs.append(tdf)

        # 4. Collect mainline_wave_regime_pit
        r_rows, prev_l2_rank = _build_snapshot_regime_rows(
            sd, baskets, out_metrics, active_cnt, mkt_ew_win, AMT_win, all_amt_win,
            R_win, ST_win, is20_act, l1_names, l2_names, panel.snap_names.get(sd, {}), prev_l2_rank,
        )
        regime_rows.extend(r_rows)
        if (snap_i + 1) % 12 == 0 or snap_i == len(panel.snapshot_dates) - 1:
            print(f"  snap {snap_i+1}/{len(panel.snapshot_dates)} ({sd}) | tracks={len(track_keys)} | elapsed={time.time()-t_loop:.1f}s")

    _write_all_outputs(out_dir, out_regime, exret_dfs, anchor_rows, tape_dfs, regime_rows, t0)


def _write_all_outputs(
    out_dir: Path,
    out_regime: Path,
    exret_dfs: List[pd.DataFrame],
    anchor_rows: List[dict],
    tape_dfs: List[pd.DataFrame],
    regime_rows: List[dict],
    t0: float,
) -> None:
    exret_df = pd.concat(exret_dfs, ignore_index=True) if exret_dfs else pd.DataFrame()
    anchor_df = pd.DataFrame(anchor_rows)
    if len(anchor_df) > 0:
        anchor_df["anchor_score"] = anchor_df["anchor_score"].astype(np.float32)

    tape_df = pd.concat(tape_dfs, ignore_index=True) if tape_dfs else pd.DataFrame()
    if len(tape_df) > 0:
        tape_df = tape_df.drop_duplicates(subset=["as_of_date", "code6", "l1_id", "l2_id"], keep="first")
        tape_df = tape_df.sort_values(["as_of_date", "code6", "l1_id", "l2_id"]).reset_index(drop=True)

    regime_df = pd.DataFrame(regime_rows)
    if len(regime_df) > 0:
        for col in ("ret_1m", "ret_3m", "ret_6m", "ex_ret_1m", "ex_ret_3m", "ex_ret_6m",
                    "amt_share_1m", "amt_share_chg_1m_vs_3m", "zt_density_1m",
                    "ex_ret_vs_l1_1m", "ex_ret_vs_l1_3m"):
            regime_df[col] = regime_df[col].astype(np.float32)
        for col in ("rank_in_market", "rank_within_l1", "rank_within_l1_prev_1m", "rank_delta_1m"):
            regime_df[col] = regime_df[col].astype(np.int16)
        for col in ("anchor_cnt", "active_stock_cnt"):
            regime_df[col] = regime_df[col].astype(np.int32)
        regime_df = regime_df.sort_values(["as_of_date", "level", "rank_in_market", "track_id"]).reset_index(drop=True)

    p_exret = out_dir / "track_daily_exret_pit.parquet"
    p_anc = out_dir / "track_anchor_baskets_pit.parquet"
    p_tape = out_dir / "evidence_pillar4_tape_pit.parquet"
    atomic_write_parquet(exret_df, p_exret)
    atomic_write_parquet(anchor_df, p_anc)
    atomic_write_parquet(tape_df, p_tape)
    atomic_write_parquet(regime_df, out_regime)

    print(
        f"[pillar4] DONE in {time.time()-t0:.2f}s | "
        f"exret={len(exret_df):,} | anchors={len(anchor_df):,} | "
        f"tape={len(tape_df):,} | regime={len(regime_df):,}"
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pillar 4 strict PIT multi-window tape linkage & rotation engine")
    ap.add_argument("--truncate-date", type=str, default=None, help="Hard PIT cutoff YYYY-MM-DD")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR), help="Output dir for tape & track files")
    ap.add_argument("--out-regime", type=str, default=None, help="Output path for mainline_wave_regime_pit.parquet")
    ap.add_argument("--taxonomy", type=str, default=str(OUT_DIR / "mainline_taxonomy_v1.json"))
    ap.add_argument("--p1", type=str, default=None, help="Path to evidence_pillar1_pit.parquet")
    ap.add_argument("--p2", type=str, default=None, help="Path to evidence_pillar2_pit.parquet")
    ap.add_argument("--p3", type=str, default=None, help="Path to evidence_pillar3_pit.parquet")
    ap.add_argument("--debunk", type=str, default=None, help="Path to debunk_flags_pit.parquet")
    return ap.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
