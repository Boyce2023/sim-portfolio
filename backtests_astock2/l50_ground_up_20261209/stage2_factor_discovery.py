#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""stage2_factor_discovery.py — Unbiased L5.0 Atomic Non-Linearity, Regime Sign-Flips, Neg Synergies & ML Peaks."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
PANEL_PQ = OUT_DIR / "l50_master_panel_2021_2026.parquet"
GATE_JSON = OUT_DIR / "stage1_data_gate.json"

CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
TRAIN_END = "2023-12-31"
VAL_START, VAL_END = "2024-01-01", "2025-12-31"
ZSXQ_SILENCE_START = "2025-05-15"

EXCL_COLS = {
    "date", "code6", "name", "sig_ti", "j", "sw1", "sw2",
    "buyable_t1o", "t1_open_gap_pct", "is_yizi", "tox_90d_t1_0925", "reg_risk_10d",
    "sc_l48", "br_l48", "tr_l48", "hd_l48", "tie_l48", "rot_cons_veto_l48",
}
ZSXQ_COLS = ("zsxq_cnt30", "zsxq_gap", "zsxq_risk_5d", "zsxq_90")
TARGET_COLS = ("fwd_open_5d_net30", "fwd_open_10d_net30", "fwd_open_15d_net30", "fwd_l41exit_10d_net30")
FORBIDDEN_SUBSTRS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")


def load_train_val_panel() -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Load strictly <= 2025-12-31 rows (2026 LOCKED!) and apply realistic buyable universe filters."""
    gate = json.loads(GATE_JSON.read_text(encoding="utf-8"))
    pf = pq.ParquetFile(PANEL_PQ)
    all_cols = [f.name for f in pf.schema_arrow]
    bad = [c for c in all_cols if any(k in c.lower() for k in FORBIDDEN_SUBSTRS)]
    assert not bad, f"FORBIDDEN VALUATION/QOQ COLS: {bad}"
    atomic_cols = [c for c in all_cols if c not in EXCL_COLS and not c.startswith("fwd_")]
    need_cols = ["date", "code6", "buyable_t1o", "is_yizi", "tox_90d_t1_0925", "reg_risk_10d", "t1_open_gap_pct"] + atomic_cols + list(TARGET_COLS)

    tbl = pq.read_table(PANEL_PQ, columns=need_cols, filters=[("date", "<=", VAL_END)], use_threads=False)
    df = tbl.to_pandas()
    del tbl
    assert str(df["date"].max()) <= VAL_END, "OOS SEAL VIOLATION: 2026 leaked!"
    m_buy = (
        (df["buyable_t1o"] == 1) & (df["is_yizi"] == 0) & (df["tox_90d_t1_0925"] == 0)
        & (df["reg_risk_10d"] == 0) & (df["t1_open_gap_pct"] >= -2.0) & (df["t1_open_gap_pct"] <= 4.5)
    )
    m_924 = (df["date"] >= CUTOFF_924_LO) & (df["date"] <= CUTOFF_924_HI)
    df = df.loc[m_buy & (~m_924)].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    for c in atomic_cols + list(TARGET_COLS):
        df[c] = df[c].astype(np.float32)
    df.drop(columns=["buyable_t1o", "is_yizi", "tox_90d_t1_0925", "reg_risk_10d", "t1_open_gap_pct"], inplace=True)
    return df, atomic_cols, gate


def get_day_slices(dates: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return unique sorted dates and contiguous [start, end) slices (dates must be sorted)."""
    u_dates, idx_start, counts = np.unique(dates, return_index=True, return_counts=True)
    order = np.argsort(idx_start)
    u_dates = u_dates[order]
    slices = [(int(idx_start[i]), int(idx_start[i] + counts[i])) for i in order]
    return u_dates, slices


def fast_daily_ic_matrix(X: np.ndarray, y: np.ndarray, slices: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized daily Spearman Rank IC and Folded-Bell IC (1 - 2*|r_pct - 0.5|) for (N, P) matrix."""
    T, P = len(slices), X.shape[1]
    ic_mat = np.full((T, P), np.nan, dtype=np.float32)
    bell_mat = np.full((T, P), np.nan, dtype=np.float32)
    for t, (s, e) in enumerate(slices):
        yt = y[s:e]
        fy = np.isfinite(yt)
        if fy.sum() < 10:
            continue
        Xt = X[s:e]
        all_fin = fy.all() and np.isfinite(Xt).all()
        if all_fin:
            ry = rankdata(yt).astype(np.float64)
            ry -= ry.mean()
            ny = np.linalg.norm(ry)
            if ny < 1e-9:
                continue
            ry /= ny
            rx = rankdata(Xt, axis=0).astype(np.float64)
            n = float(e - s)
            rp = (rx - 0.5) / n
            bx = 1.0 - 2.0 * np.abs(rp - 0.5)
            rx -= rx.mean(axis=0, keepdims=True)
            bx -= bx.mean(axis=0, keepdims=True)
            nx = np.linalg.norm(rx, axis=0)
            nb = np.linalg.norm(bx, axis=0)
            ok_x = nx > 1e-8
            ok_b = nb > 1e-8
            if ok_x.any():
                ic_mat[t, ok_x] = ((rx[:, ok_x] * ry[:, None]).sum(axis=0) / nx[ok_x]).astype(np.float32)
            if ok_b.any():
                bell_mat[t, ok_b] = ((bx[:, ok_b] * ry[:, None]).sum(axis=0) / nb[ok_b]).astype(np.float32)
        else:
            for p in range(P):
                m = fy & np.isfinite(Xt[:, p])
                nm = int(m.sum())
                if nm < 10:
                    continue
                xp, yp = Xt[m, p], yt[m]
                ry = rankdata(yp).astype(np.float64)
                rx = rankdata(xp).astype(np.float64)
                ry -= ry.mean()
                rx -= rx.mean()
                ny, nx = np.linalg.norm(ry), np.linalg.norm(rx)
                if ny > 1e-9 and nx > 1e-8:
                    ic_mat[t, p] = float(np.dot(rx, ry) / (nx * ny))
                    rp = (rankdata(xp) - 0.5) / nm
                    bx = 1.0 - 2.0 * np.abs(rp - 0.5)
                    bx -= bx.mean()
                    nb = np.linalg.norm(bx)
                    if nb > 1e-8:
                        bell_mat[t, p] = float(np.dot(bx, ry) / (nb * ny))
    return ic_mat, bell_mat


def _uniq_cuts(arr: np.ndarray, n_bins: int) -> np.ndarray:
    if n_bins <= 1 or len(arr) < n_bins:
        return np.empty(0, dtype=np.float64)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    cuts = np.unique(np.quantile(arr.astype(np.float64), qs))
    if len(cuts) == 0:
        return cuts
    mn, mx = float(arr.min()), float(arr.max())
    return cuts[(cuts > mn + 1e-12) & (cuts < mx - 1e-12)]


def fit_train_bins_10(x_tr: np.ndarray) -> dict[str, Any] | None:
    """Fit up-to-10 ordered bins strictly on TRAIN, separating any large tie-spike (>8%)."""
    xv = x_tr[np.isfinite(x_tr)]
    if len(xv) < 200:
        return None
    u_vals, cnts = np.unique(xv, return_counts=True)
    if len(u_vals) < 2:
        return None
    if len(u_vals) <= 10:
        cuts = (u_vals[:-1].astype(np.float64) + u_vals[1:].astype(np.float64)) * 0.5
        k = len(u_vals)
        slots = [int(round(i * 9.0 / (k - 1))) for i in range(k)]
        return {"mode": "cuts", "cuts": cuts, "k": k, "slots": slots}
    edges = np.quantile(xv.astype(np.float64), np.linspace(0.0, 1.0, 11))
    if len(np.unique(edges)) == 11 and np.all(np.diff(edges) > 1e-12):
        return {"mode": "cuts", "cuts": edges[1:-1], "k": 10, "slots": list(range(10))}
    v_sp = float(u_vals[int(np.argmax(cnts))])
    tol = 1e-6 * max(1.0, abs(v_sp))
    x_lt, x_gt = xv[xv < v_sp - tol], xv[xv > v_sp + tol]
    tot = len(x_lt) + len(x_gt)
    n_lt = int(round(9.0 * len(x_lt) / max(tot, 1))) if len(x_lt) > 0 else 0
    if len(x_lt) > 0 and n_lt == 0:
        n_lt = 1
    n_gt = (9 - n_lt) if len(x_gt) > 0 else 0
    if len(x_gt) > 0 and n_gt == 0:
        n_gt = 1
        n_lt = max(0, 8) if len(x_lt) > 0 else 0
    lt_cuts = _uniq_cuts(x_lt, n_lt)
    gt_cuts = _uniq_cuts(x_gt, n_gt)
    k_lt = (len(lt_cuts) + 1) if len(x_lt) > 0 else 0
    k_gt = (len(gt_cuts) + 1) if len(x_gt) > 0 else 0
    k = k_lt + 1 + k_gt
    slots = [int(round(i * 9.0 / (k - 1))) for i in range(k)] if k > 1 else [0]
    return {"mode": "spike", "spike": v_sp, "tol": tol, "lt_cuts": lt_cuts, "gt_cuts": gt_cuts,
            "has_lt": len(x_lt) > 0, "has_gt": len(x_gt) > 0, "k_lt": k_lt, "k": k, "slots": slots}


def apply_bins_10(x: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Apply fitted TRAIN bin spec to array; returns 0..k-1 or -1 for NaN."""
    out = np.full(len(x), -1, dtype=np.int16)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    xf = x[fin].astype(np.float64)
    if spec["mode"] == "cuts":
        out[fin] = np.searchsorted(spec["cuts"], xf, side="right").astype(np.int16)
        return out
    sp, tol, k_lt = spec["spike"], spec["tol"], spec["k_lt"]
    b = np.full(len(xf), k_lt, dtype=np.int16)
    if spec["has_lt"]:
        m_lt = xf < (sp - tol)
        if m_lt.any():
            b[m_lt] = np.searchsorted(spec["lt_cuts"], xf[m_lt], side="right").astype(np.int16)
    if spec["has_gt"]:
        m_gt = xf > (sp + tol)
        if m_gt.any():
            b[m_gt] = (k_lt + 1 + np.searchsorted(spec["gt_cuts"], xf[m_gt], side="right")).astype(np.int16)
    out[fin] = b
    return out


def bin_means_10(b_idx: np.ndarray, y: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Compute mean return (in %) for each Q1..Q10 slot."""
    res = np.full(10, np.nan, dtype=np.float64)
    m = (b_idx >= 0) & np.isfinite(y)
    if not m.any():
        return res
    bm, ym = b_idx[m], y[m].astype(np.float64) * 100.0
    k = int(spec["k"])
    cnts = np.bincount(bm, minlength=k)
    sums = np.bincount(bm, weights=ym, minlength=k)
    for b_i, slot in enumerate(spec["slots"]):
        if cnts[b_i] > 0:
            res[slot] = sums[b_i] / cnts[b_i]
    return res


def classify_shape(q_pct: np.ndarray, n_bins_eff: int) -> tuple[str, float, float, int, int]:
    """Classify functional shape on Q1..Q10 (%): return (shape, mid_vs_max_end, mid_vs_min_end, peak_q, trough_q)."""
    valid = np.flatnonzero(np.isfinite(q_pct))
    if len(valid) < 2:
        return "NO_DATA", np.nan, np.nan, 0, 0
    q1, q10 = float(q_pct[valid[0]]), float(q_pct[valid[-1]])
    peak_q = int(valid[int(np.argmax(q_pct[valid]))]) + 1
    trough_q = int(valid[int(np.argmin(q_pct[valid]))]) + 1
    mids = q_pct[3:7]
    mids_v = mids[np.isfinite(mids)]
    mid_mean = float(np.mean(mids_v)) if len(mids_v) > 0 else np.nan
    inv_u_m = min(mid_mean - q1, mid_mean - q10) if np.isfinite(mid_mean) else np.nan
    u_m = min(q1 - mid_mean, q10 - mid_mean) if np.isfinite(mid_mean) else np.nan
    sp_r = float(spearmanr(valid, q_pct[valid]).statistic) if len(valid) >= 3 else (1.0 if q10 > q1 else -1.0)
    if not np.isfinite(sp_r):
        sp_r = 0.0
    sp_diff = q10 - q1
    if n_bins_eff >= 5 and np.isfinite(inv_u_m):
        if inv_u_m >= 0.20 and (abs(sp_r) < 0.72 or inv_u_m >= 0.35 * abs(sp_diff)):
            return "INVERTED_U", inv_u_m, u_m, peak_q, trough_q
        if u_m >= 0.20 and (abs(sp_r) < 0.72 or u_m >= 0.35 * abs(sp_diff)):
            return "U_SHAPE", inv_u_m, u_m, peak_q, trough_q
    if sp_diff >= 0.25 and (len(valid) < 3 or sp_r >= 0.55):
        return "MONO_POS", inv_u_m, u_m, peak_q, trough_q
    if sp_diff <= -0.25 and (len(valid) < 3 or sp_r <= -0.55):
        return "MONO_NEG", inv_u_m, u_m, peak_q, trough_q
    return "FLAT_NOISY", inv_u_m, u_m, peak_q, trough_q


def summarize_ic(ic_mat: np.ndarray, d_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sub = ic_mat[d_mask]
    cnt = np.sum(np.isfinite(sub), axis=0)
    with np.errstate(all="ignore"):
        mn = np.nanmean(sub, axis=0)
        sd = np.nanstd(sub, axis=0)
    ir = np.where((cnt >= 10) & (sd > 1e-8), mn / sd, np.nan)
    mn = np.where(cnt >= 10, mn, np.nan)
    return mn, ir


def run_analysis1_deciles(
    df: pd.DataFrame, atomic_cols: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Analysis 1 across FULL_BUYABLE and ACTIVE_MOVER slices; return decile DataFrame and cached intermediates."""
    dates = df["date"].to_numpy(object)
    m_tr_row = dates <= TRAIN_END
    m_va_row = dates >= VAL_START
    m_act = (df["abps"].to_numpy() >= 4.0) & (df["ret1"].to_numpy() >= 0.03)
    X_all = df[atomic_cols].to_numpy(np.float32)
    y5 = df["fwd_open_5d_net30"].to_numpy(np.float32)
    y10 = df["fwd_open_10d_net30"].to_numpy(np.float32)
    y15 = df["fwd_open_15d_net30"].to_numpy(np.float32)
    yl41 = df["fwd_l41exit_10d_net30"].to_numpy(np.float32)

    u_dates_full, slices_full = get_day_slices(dates)
    ic10_full, bell10_full = fast_daily_ic_matrix(X_all, y10, slices_full)
    ic5_full, _ = fast_daily_ic_matrix(X_all, y5, slices_full)
    ic15_full, _ = fast_daily_ic_matrix(X_all, y15, slices_full)
    icl41_full, _ = fast_daily_ic_matrix(X_all, yl41, slices_full)

    act_idx = np.flatnonzero(m_act)
    u_dates_act, slices_act = get_day_slices(dates[act_idx])
    ic10_act, bell10_act = fast_daily_ic_matrix(X_all[act_idx], y10[act_idx], slices_act)
    ic5_act, _ = fast_daily_ic_matrix(X_all[act_idx], y5[act_idx], slices_act)
    ic15_act, _ = fast_daily_ic_matrix(X_all[act_idx], y15[act_idx], slices_act)
    icl41_act, _ = fast_daily_ic_matrix(X_all[act_idx], yl41[act_idx], slices_act)

    rows_out: list[dict[str, Any]] = []
    specs_full: dict[str, Any] = {}
    bins_full: dict[str, np.ndarray] = {}
    slices_cfg = [
        ("FULL_BUYABLE", np.arange(len(df)), u_dates_full, ic10_full, bell10_full, ic5_full, ic15_full, icl41_full, True),
        ("ACTIVE_MOVER", act_idx, u_dates_act, ic10_act, bell10_act, ic5_act, ic15_act, icl41_act, False),
    ]
    for univ_nm, idx_u, ud, ic10_m, bl10_m, ic5_m, ic15_m, icl41_m, save_cache in slices_cfg:
        d_tr, d_va = ud <= TRAIN_END, ud >= VAL_START
        ic10_tr, ir10_tr = summarize_ic(ic10_m, d_tr)
        ic10_va, ir10_va = summarize_ic(ic10_m, d_va)
        bl10_tr, _ = summarize_ic(bl10_m, d_tr)
        bl10_va, _ = summarize_ic(bl10_m, d_va)
        ic5_tr, _ = summarize_ic(ic5_m, d_tr)
        ic5_va, _ = summarize_ic(ic5_m, d_va)
        ic15_tr, _ = summarize_ic(ic15_m, d_tr)
        ic15_va, _ = summarize_ic(ic15_m, d_va)
        icl41_tr, _ = summarize_ic(icl41_m, d_tr)
        icl41_va, _ = summarize_ic(icl41_m, d_va)

        m_u_tr = m_tr_row[idx_u]
        m_u_va = m_va_row[idx_u]
        y10_u, y5_u, y15_u, yl41_u = y10[idx_u], y5[idx_u], y15[idx_u], yl41[idx_u]
        for p, col in enumerate(atomic_cols):
            xu = X_all[idx_u, p]
            spec = fit_train_bins_10(xu[m_u_tr])
            if spec is None:
                continue
            bu = apply_bins_10(xu, spec)
            if save_cache:
                specs_full[col] = spec
                bins_full[col] = bu
            q_tr = bin_means_10(bu[m_u_tr], y10_u[m_u_tr], spec)
            q_va = bin_means_10(bu[m_u_va], y10_u[m_u_va], spec)
            sh_tr, inv_tr, u_tr, pk_tr, tr_tr = classify_shape(q_tr, spec["k"])
            sh_va, inv_va, u_va, pk_va, tr_va = classify_shape(q_va, spec["k"])
            sp10_tr, sp10_va = float(q_tr[9] - q_tr[0]), float(q_va[9] - q_va[0])
            ic_flip = (np.isfinite(ic10_tr[p]) and np.isfinite(ic10_va[p]) and ((ic10_tr[p] > 0.01 and ic10_va[p] < -0.01) or (ic10_tr[p] < -0.01 and ic10_va[p] > 0.01)))
            sp_flip = (sp10_tr > 0.40 and sp10_va < -0.40) or (sp10_tr < -0.40 and sp10_va > 0.40)
            q5_tr, q5_va = bin_means_10(bu[m_u_tr], y5_u[m_u_tr], spec), bin_means_10(bu[m_u_va], y5_u[m_u_va], spec)
            q15_tr, q15_va = bin_means_10(bu[m_u_tr], y15_u[m_u_tr], spec), bin_means_10(bu[m_u_va], y15_u[m_u_va], spec)
            ql41_tr, ql41_va = bin_means_10(bu[m_u_tr], yl41_u[m_u_tr], spec), bin_means_10(bu[m_u_va], yl41_u[m_u_va], spec)
            rec = {
                "universe": univ_nm, "factor": col, "n_bins_eff": int(spec["k"]),
                "n_tr": int(np.isfinite(xu[m_u_tr]).sum()), "n_va": int(np.isfinite(xu[m_u_va]).sum()),
                "ic_10d_tr": round(float(ic10_tr[p]), 5) if np.isfinite(ic10_tr[p]) else np.nan,
                "ir_10d_tr": round(float(ir10_tr[p]), 3) if np.isfinite(ir10_tr[p]) else np.nan,
                "ic_10d_va": round(float(ic10_va[p]), 5) if np.isfinite(ic10_va[p]) else np.nan,
                "ir_10d_va": round(float(ir10_va[p]), 3) if np.isfinite(ir10_va[p]) else np.nan,
                "bell_ic_10d_tr": round(float(bl10_tr[p]), 5) if np.isfinite(bl10_tr[p]) else np.nan,
                "bell_ic_10d_va": round(float(bl10_va[p]), 5) if np.isfinite(bl10_va[p]) else np.nan,
                "ic_5d_tr": round(float(ic5_tr[p]), 5) if np.isfinite(ic5_tr[p]) else np.nan,
                "ic_5d_va": round(float(ic5_va[p]), 5) if np.isfinite(ic5_va[p]) else np.nan,
                "ic_15d_tr": round(float(ic15_tr[p]), 5) if np.isfinite(ic15_tr[p]) else np.nan,
                "ic_15d_va": round(float(ic15_va[p]), 5) if np.isfinite(ic15_va[p]) else np.nan,
                "ic_l41_tr": round(float(icl41_tr[p]), 5) if np.isfinite(icl41_tr[p]) else np.nan,
                "ic_l41_va": round(float(icl41_va[p]), 5) if np.isfinite(icl41_va[p]) else np.nan,
                **{f"tr_q{i+1}": (round(float(q_tr[i]), 3) if np.isfinite(q_tr[i]) else np.nan) for i in range(10)},
                **{f"va_q{i+1}": (round(float(q_va[i]), 3) if np.isfinite(q_va[i]) else np.nan) for i in range(10)},
                "tr_q10_q1": round(sp10_tr, 3), "va_q10_q1": round(sp10_va, 3),
                "tr_q10_q1_5d": round(float(q5_tr[9] - q5_tr[0]), 3), "va_q10_q1_5d": round(float(q5_va[9] - q5_va[0]), 3),
                "tr_q10_q1_15d": round(float(q15_tr[9] - q15_tr[0]), 3), "va_q10_q1_15d": round(float(q15_va[9] - q15_va[0]), 3),
                "tr_q10_q1_l41": round(float(ql41_tr[9] - ql41_tr[0]), 3), "va_q10_q1_l41": round(float(ql41_va[9] - ql41_va[0]), 3),
                "tr_inv_u_margin": round(float(inv_tr), 3) if np.isfinite(inv_tr) else np.nan,
                "va_inv_u_margin": round(float(inv_va), 3) if np.isfinite(inv_va) else np.nan,
                "tr_peak_q": pk_tr, "va_peak_q": pk_va, "tr_trough_q": tr_tr, "va_trough_q": tr_va,
                "shape_tr": sh_tr, "shape_va": sh_va,
                "shape_holds": bool(sh_tr == sh_va and sh_tr not in ("FLAT_NOISY", "NO_DATA")),
                "era_sign_flip": bool(ic_flip or sp_flip),
            }
            rows_out.append(rec)
    cache = {"u_dates_full": u_dates_full, "ic10_full": ic10_full, "ic15_full": ic15_full,
             "specs_full": specs_full, "bins_full": bins_full, "X_all": X_all,
             "y10": y10, "y15": y15, "y5": y5, "dates": dates, "m_tr_row": m_tr_row, "m_va_row": m_va_row, "m_act": m_act}
    return pd.DataFrame(rows_out), cache


def _safe_q_spread(q_arr: np.ndarray) -> float:
    v = np.flatnonzero(np.isfinite(q_arr))
    return float(q_arr[v[-1]] - q_arr[v[0]]) if len(v) >= 2 else np.nan


def run_analysis2_regimes(
    df: pd.DataFrame, atomic_cols: list[str], cache: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 4-regime IC & spread matrix + detect Top Dramatic Regime Sign-Flips."""
    dates, u_dates = cache["dates"], cache["u_dates_full"]
    X_all, y10, y15 = cache["X_all"], cache["y10"], cache["y15"]
    m_tr, m_va = cache["m_tr_row"], cache["m_va_row"]

    r1 = ((df["c3_dd120"].to_numpy() <= -0.05) | (df["ew_dd20"].to_numpy() <= -0.07)) & (
        (df["pol_macro_shock"].to_numpy() >= 0.20) | (df["mkt_up_ratio"].to_numpy() >= 0.60)
    )
    r2 = (df["reg_dual"].to_numpy() == 1) & (df["ew_dd20"].to_numpy() > -0.04) & (df["ew_r5"].to_numpy() > 0) & (~r1)
    r3 = (~r1) & (~r2)
    r4 = (df["ret1"].to_numpy() >= 0.035) & (df["abps"].to_numpy() >= 5.0)

    day_r1 = pd.Series(r1).groupby(dates, sort=False).first().reindex(u_dates).to_numpy(bool)
    day_r2 = pd.Series(r2).groupby(dates, sort=False).first().reindex(u_dates).to_numpy(bool)
    day_r3 = pd.Series(r3).groupby(dates, sort=False).first().reindex(u_dates).to_numpy(bool)
    d_tr, d_va = u_dates <= TRAIN_END, u_dates >= VAL_START

    r4_idx = np.flatnonzero(r4)
    ud_r4, sl_r4 = get_day_slices(dates[r4_idx])
    ic10_r4, _ = fast_daily_ic_matrix(X_all[r4_idx], y10[r4_idx], sl_r4)
    ic15_r4, _ = fast_daily_ic_matrix(X_all[r4_idx], y15[r4_idx], sl_r4)
    d4_tr, d4_va = ud_r4 <= TRAIN_END, ud_r4 >= VAL_START

    reg_stats: dict[str, dict[str, dict[str, float]]] = {c: {} for c in atomic_cols}
    for r_nm, row_m, ud_r, ic10_m, ic15_m, dt_m, dv_m, refit in [
        ("R1_BOTTOM_BOUNCE", r1, u_dates, cache["ic10_full"], cache["ic15_full"], d_tr & day_r1, d_va & day_r1, False),
        ("R2_BULL_TREND", r2, u_dates, cache["ic10_full"], cache["ic15_full"], d_tr & day_r2, d_va & day_r2, False),
        ("R3_CHOP_ROTATION", r3, u_dates, cache["ic10_full"], cache["ic15_full"], d_tr & day_r3, d_va & day_r3, False),
        ("R4_STRONG_MOVERS", r4, ud_r4, ic10_r4, ic15_r4, d4_tr, d4_va, True),
    ]:
        i10_t, _ = summarize_ic(ic10_m, dt_m)
        i10_v, _ = summarize_ic(ic10_m, dv_m)
        i15_t, _ = summarize_ic(ic15_m, dt_m)
        i15_v, _ = summarize_ic(ic15_m, dv_m)
        rm_tr, rm_va = row_m & m_tr, row_m & m_va
        for p, col in enumerate(atomic_cols):
            if col in ZSXQ_COLS:
                continue
            spec = fit_train_bins_10(X_all[rm_tr, p]) if refit else cache["specs_full"].get(col)
            if spec is None:
                continue
            b_vec = apply_bins_10(X_all[row_m, p], spec) if refit else cache["bins_full"][col][row_m]
            m_rt, m_rv = m_tr[row_m], m_va[row_m]
            sp10_t = _safe_q_spread(bin_means_10(b_vec[m_rt], y10[row_m][m_rt], spec))
            sp10_v = _safe_q_spread(bin_means_10(b_vec[m_rv], y10[row_m][m_rv], spec))
            sp15_t = _safe_q_spread(bin_means_10(b_vec[m_rt], y15[row_m][m_rt], spec))
            sp15_v = _safe_q_spread(bin_means_10(b_vec[m_rv], y15[row_m][m_rv], spec))
            reg_stats[col][r_nm] = {
                "n_tr": int(rm_tr.sum()), "n_va": int(rm_va.sum()),
                "ic10_tr": float(i10_t[p]), "ic10_va": float(i10_v[p]),
                "sp10_tr": sp10_t, "sp10_va": sp10_v,
                "ic15_tr": float(i15_t[p]), "ic15_va": float(i15_v[p]),
                "sp15_tr": sp15_t, "sp15_va": sp15_v,
            }

    recs, flips = [], []
    reg_names = ["R1_BOTTOM_BOUNCE", "R2_BULL_TREND", "R3_CHOP_ROTATION", "R4_STRONG_MOVERS"]
    for col in atomic_cols:
        st = reg_stats.get(col, {})
        if not st:
            continue
        best_score, best_pair, best_mode, best_desc = 0.0, "", "", ""
        for i in range(4):
            for j in range(i + 1, 4):
                ra, rb = reg_names[i], reg_names[j]
                if ra not in st or rb not in st:
                    continue
                sa, sb = st[ra], st[rb]
                if all(np.isfinite([sa["ic10_tr"], sa["ic10_va"], sb["ic10_tr"], sb["ic10_va"]])):
                    if (sa["ic10_tr"] * sa["ic10_va"] > 0) and (sb["ic10_tr"] * sb["ic10_va"] > 0) and (sa["ic10_tr"] * sb["ic10_tr"] < 0):
                        sc = float(min(abs(sa["ic10_tr"] - sb["ic10_tr"]), abs(sa["ic10_va"] - sb["ic10_va"]))) * 100.0
                        if sc > best_score:
                            best_score, best_pair, best_mode = sc, f"{ra}_vs_{rb}", "IC_FLIP"
                            best_desc = f"{ra}:IC({sa['ic10_tr']:+.3f}/{sa['ic10_va']:+.3f}) vs {rb}:IC({sb['ic10_tr']:+.3f}/{sb['ic10_va']:+.3f})"
                if all(np.isfinite([sa["sp10_tr"], sa["sp10_va"], sb["sp10_tr"], sb["sp10_va"]])):
                    if (sa["sp10_tr"] * sa["sp10_va"] > 0) and (sb["sp10_tr"] * sb["sp10_va"] > 0) and (sa["sp10_tr"] * sb["sp10_tr"] < 0):
                        sc_sp = float(min(abs(sa["sp10_tr"] - sb["sp10_tr"]), abs(sa["sp10_va"] - sb["sp10_va"]))) * 0.5
                        if best_mode == "" and sc_sp > best_score:
                            best_score, best_pair, best_mode = sc_sp, f"{ra}_vs_{rb}", "SPREAD_FLIP"
                            best_desc = f"{ra}:Sp({sa['sp10_tr']:+.2f}%/{sa['sp10_va']:+.2f}%) vs {rb}:Sp({sb['sp10_tr']:+.2f}%/{sb['sp10_va']:+.2f}%)"
        row = {"factor": col, "flip_score": round(best_score, 3), "flip_mode": best_mode, "best_flip_pair": best_pair, "flip_summary": best_desc}
        for rn in reg_names:
            s = st.get(rn, {})
            tag = rn[:2]
            for k in ("ic10_tr", "ic10_va", "sp10_tr", "sp10_va", "ic15_tr", "ic15_va", "sp15_tr", "sp15_va"):
                v = s.get(k, np.nan)
                row[f"{tag}_{k}"] = round(float(v), 4 if "ic" in k else 3) if np.isfinite(v) else np.nan
        recs.append(row)
        if best_score > 0:
            flips.append(row)
    res_df = pd.DataFrame(recs).sort_values("flip_score", ascending=False).reset_index(drop=True)
    flips_df = pd.DataFrame(flips).sort_values("flip_score", ascending=False).reset_index(drop=True) if flips else pd.DataFrame()
    return res_df, flips_df


def fit_3buckets_train(x_tr: np.ndarray) -> dict[str, Any] | None:
    """Fit 3 interpretable buckets (0=LOW, 1=MID, 2=HIGH) on TRAIN, spike-aware."""
    xv = x_tr[np.isfinite(x_tr)]
    if len(xv) < 500:
        return None
    u_vals, cnts = np.unique(xv, return_counts=True)
    if len(u_vals) < 2:
        return None
    if len(u_vals) == 2:
        mid = 0.5 * (float(u_vals[0]) + float(u_vals[1]))
        return {"kind": "bin", "cut": mid, "labels": {0: f"=={u_vals[0]:.3g}", 2: f"=={u_vals[1]:.3g}"}}
    max_i = int(np.argmax(cnts))
    if cnts[max_i] >= 0.35 * len(xv):
        sp = float(u_vals[max_i])
        tol = 1e-6 * max(1.0, abs(sp))
        x_lt, x_gt = xv[xv < sp - tol], xv[xv > sp + tol]
        if len(x_lt) > 50 and len(x_gt) > 50:
            return {"kind": "mid_sp", "sp": sp, "tol": tol,
                    "labels": {0: f"<{sp:.3g}", 1: f"=={sp:.3g}", 2: f">{sp:.3g}"}}
        if len(x_lt) == 0 and len(x_gt) >= 50:
            med = float(np.median(x_gt))
            if med > sp + tol and len(np.unique(x_gt)) >= 2:
                return {"kind": "bot_sp", "sp": sp, "tol": tol, "cut": med,
                        "labels": {0: f"=={sp:.3g}", 1: f"({sp:.3g},{med:.3g}]", 2: f">{med:.3g}"}}
            return {"kind": "bin", "cut": sp + tol, "labels": {0: f"<={sp:.3g}", 2: f">{sp:.3g}"}}
        if len(x_gt) == 0 and len(x_lt) >= 50:
            med = float(np.median(x_lt))
            if med < sp - tol and len(np.unique(x_lt)) >= 2:
                return {"kind": "top_sp", "sp": sp, "tol": tol, "cut": med,
                        "labels": {0: f"<={med:.3g}", 1: f"({med:.3g},{sp:.3g})", 2: f"=={sp:.3g}"}}
            return {"kind": "bin", "cut": sp - tol, "labels": {0: f"<{sp:.3g}", 2: f">={sp:.3g}"}}
    p33, p67 = np.quantile(xv.astype(np.float64), [1.0 / 3.0, 2.0 / 3.0])
    if p67 <= p33 + 1e-12:
        med = float(np.median(xv))
        return {"kind": "bin", "cut": med, "labels": {0: f"<={med:.3g}", 2: f">{med:.3g}"}}
    return {"kind": "q3", "c1": float(p33), "c2": float(p67),
            "labels": {0: f"<={p33:.3g}", 1: f"({p33:.3g},{p67:.3g}]", 2: f">{p67:.3g}"}}


def apply_3buckets(x: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Apply 3-bucket spec; returns 0 (LOW), 1 (MID), 2 (HIGH), or -1 (NaN)."""
    out = np.full(len(x), -1, dtype=np.int8)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    xf = x[fin].astype(np.float64)
    k = spec["kind"]
    if k == "bin":
        out[fin] = np.where(xf <= spec["cut"], 0, 2).astype(np.int8)
    elif k == "q3":
        b = np.ones(len(xf), dtype=np.int8)
        b[xf <= spec["c1"]] = 0
        b[xf > spec["c2"]] = 2
        out[fin] = b
    elif k == "mid_sp":
        b = np.ones(len(xf), dtype=np.int8)
        b[xf < spec["sp"] - spec["tol"]] = 0
        b[xf > spec["sp"] + spec["tol"]] = 2
        out[fin] = b
    elif k == "bot_sp":
        b = np.zeros(len(xf), dtype=np.int8)
        m_hi = xf > spec["sp"] + spec["tol"]
        b[m_hi] = np.where(xf[m_hi] <= spec["cut"], 1, 2).astype(np.int8)
        out[fin] = b
    elif k == "top_sp":
        b = np.full(len(xf), 2, dtype=np.int8)
        m_lo = xf < spec["sp"] - spec["tol"]
        b[m_lo] = np.where(xf[m_lo] <= spec["cut"], 0, 1).astype(np.int8)
        out[fin] = b
    return out


def run_analysis3_neg_synergies(
    atomic_cols: list[str], decile_df: pd.DataFrame, cache: dict[str, Any],
) -> pd.DataFrame:
    """Scan 2-way Low/Mid/High combinations: Negative/Flat Factor A + Catalyst B -> High-Alpha Cell."""
    col2i = {c: i for i, c in enumerate(atomic_cols)}
    df_full = decile_df[decile_df["universe"] == "FULL_BUYABLE"]
    auto_neg = df_full.loc[df_full["ic_10d_tr"].fillna(0.0) <= 0.005, "factor"].tolist()
    named_neg = [
        "real_turn", "real_turn_20d", "abps", "pos60", "dd20", "dd60", "dd120", "ret10", "ret20", "ret60",
        "amp20", "fund_cnt", "fund_full_cnt", "brok_cnt_90d", "brok_orgs_90d", "margin_net_buy_5d_to_amt",
        "hn_clean", "lhb_lasa_1d", "lhb_lasa_5d", "dist_ma20", "dist_ma60", "float_mv_yi", "upper_shadow",
        "inst_survey_60d", "amt_yi", "youzi_famous_5d", "zt_cnt_20d", "zt_cnt_60d", "streak", "flash_ir_heat_sw2", "bt_inst_30d_cnt",
    ]
    neg_factors = [c for c in dict.fromkeys(named_neg + auto_neg) if c in col2i and c not in ZSXQ_COLS]
    cond_factors = [c for c in [
        "abps", "ret1", "ret5", "amt_vs_ma20", "amt_vs_ma5", "real_turn_ratio", "sw2_r5", "sw2_r20", "sw2_pct_r20",
        "intra_sw2_rk_r1", "t2_dual_t4", "t2_bsub_sp2", "fine_sub_buw", "pol_macro_shock", "pol_liq_5d", "pol_rescue_10d",
        "ew_dd20", "ew_r5", "c3_dd120", "mkt_up_ratio", "mkt_amt_ratio", "reg_dual", "us_scissor_20d", "us_r20",
        "us_chain_ex20", "pm_nh", "pm1_cnt", "lhb_inst_1d", "lhb_inst_10d", "lhb_inst_cnt60", "clv", "is_20cm",
        "is_zt", "brk_180d", "ma_bull", "sis_r3", "brok_orgs_90d", "hn_clean", "fund_yoy_log", "ind_rep_30d",
    ] if c in col2i]

    X_all, y10, y5, y15 = cache["X_all"], cache["y10"], cache["y5"], cache["y15"]
    m_tr, m_va, m_act = cache["m_tr_row"], cache["m_va_row"], cache["m_act"]
    _, day_id = np.unique(cache["dates"], return_inverse=True)
    D_tot = int(day_id.max()) + 1
    u_tr10, u_va10 = float(np.nanmean(y10[m_tr]) * 100.0), float(np.nanmean(y10[m_va]) * 100.0)
    u_tr15, u_va15 = float(np.nanmean(y15[m_tr]) * 100.0), float(np.nanmean(y15[m_va]) * 100.0)
    u_tr5, u_va5 = float(np.nanmean(y5[m_tr]) * 100.0), float(np.nanmean(y5[m_va]) * 100.0)
    u_act_tr, u_act_va = float(np.nanmean(y10[m_tr & m_act]) * 100.0), float(np.nanmean(y10[m_va & m_act]) * 100.0)

    b_cache, b_specs, marg = {}, {}, {}
    for c in set(neg_factors) | set(cond_factors):
        x = X_all[:, col2i[c]]
        sp = fit_3buckets_train(x[m_tr])
        if sp is None:
            continue
        bv = apply_3buckets(x, sp)
        b_cache[c], b_specs[c] = bv, sp
        marg[c] = {}
        for bk in (0, 1, 2):
            mtr_k, mva_k = m_tr & (bv == bk), m_va & (bv == bk)
            marg[c][bk] = (
                float(np.nanmean(y10[mtr_k]) * 100.0 - u_tr10) if mtr_k.sum() >= 50 else np.nan,
                float(np.nanmean(y10[mva_k]) * 100.0 - u_va10) if mva_k.sum() >= 20 else np.nan,
            )

    y10_tr, y10_va = y10[m_tr].astype(np.float64) * 100.0, y10[m_va].astype(np.float64) * 100.0
    did_tr, did_va = day_id[m_tr], day_id[m_va]
    b_tr = {c: b_cache[c][m_tr] for c in b_cache}
    b_va = {c: b_cache[c][m_va] for c in b_cache}
    bname = {0: "LOW", 1: "MID", 2: "HIGH"}

    hits: list[dict[str, Any]] = []
    for fa in neg_factors:
        if fa not in b_cache:
            continue
        ba_t, ba_v = b_tr[fa], b_va[fa]
        for fb in cond_factors:
            if fb == fa or fb not in b_cache:
                continue
            bb_t, bb_v = b_tr[fb], b_va[fb]
            ok_t = (ba_t >= 0) & (bb_t >= 0) & np.isfinite(y10_tr)
            ok_v = (ba_v >= 0) & (bb_v >= 0) & np.isfinite(y10_va)
            code_t = ba_t[ok_t].astype(np.int16) * 3 + bb_t[ok_t].astype(np.int16)
            code_v = ba_v[ok_v].astype(np.int16) * 3 + bb_v[ok_v].astype(np.int16)
            cnt_t = np.bincount(code_t, minlength=9)
            cnt_v = np.bincount(code_v, minlength=9)
            sum_t = np.bincount(code_t, weights=y10_tr[ok_t], minlength=9)
            sum_v = np.bincount(code_v, weights=y10_va[ok_v], minlength=9)
            for cell in range(9):
                nt, nv = int(cnt_t[cell]), int(cnt_v[cell])
                if nt < 150 or nv < 50:
                    continue
                ka, kb = cell // 3, cell % 3
                a_ex_t, a_ex_v = marg[fa][ka]
                b_ex_t, b_ex_v = marg[fb][kb]
                if not (np.isfinite(a_ex_t) and a_ex_t <= 0.50 and np.isfinite(a_ex_v)):
                    continue
                c_ex_t = float(sum_t[cell] / nt - u_tr10)
                c_ex_v = float(sum_v[cell] / nv - u_va10)
                if c_ex_t <= 1.50 or c_ex_v <= 1.50:
                    continue
                lift_t = c_ex_t - max(a_ex_t, b_ex_t)
                lift_v = c_ex_v - max(a_ex_v, b_ex_v)
                if lift_t < 0.50 or lift_v < 0.50:
                    continue
                ndt = int((np.bincount(did_tr[ok_t][code_t == cell], minlength=D_tot) > 0).sum())
                ndv = int((np.bincount(did_va[ok_v][code_v == cell], minlength=D_tot) > 0).sum())
                if ndt < 30 or ndv < 10:
                    continue
                mc_all = (b_cache[fa] == ka) & (b_cache[fb] == kb)
                act_t_m, act_v_m = mc_all & m_tr & m_act, mc_all & m_va & m_act
                hits.append({
                    "factor_a": fa, "bucket_a": bname[ka], "rule_a": b_specs[fa]["labels"][ka],
                    "factor_b": fb, "bucket_b": bname[kb], "rule_b": b_specs[fb]["labels"][kb],
                    "n_tr": nt, "dates_tr": ndt, "n_va": nv, "dates_va": ndv,
                    "a_alone_ex10_tr": round(a_ex_t, 2), "a_alone_ex10_va": round(a_ex_v, 2),
                    "b_alone_ex10_tr": round(b_ex_t, 2), "b_alone_ex10_va": round(b_ex_v, 2),
                    "cell_ex10_tr": round(c_ex_t, 2), "cell_ex10_va": round(c_ex_v, 2),
                    "lift_tr": round(lift_t, 2), "lift_va": round(lift_v, 2),
                    "cell_ex5_tr": round(float(np.nanmean(y5[mc_all & m_tr]) * 100.0 - u_tr5), 2),
                    "cell_ex5_va": round(float(np.nanmean(y5[mc_all & m_va]) * 100.0 - u_va5), 2),
                    "cell_ex15_tr": round(float(np.nanmean(y15[mc_all & m_tr]) * 100.0 - u_tr15), 2),
                    "cell_ex15_va": round(float(np.nanmean(y15[mc_all & m_va]) * 100.0 - u_va15), 2),
                    "act_n_tr": int(act_t_m.sum()), "act_n_va": int(act_v_m.sum()),
                    "act_ex10_tr": round(float(np.nanmean(y10[act_t_m]) * 100.0 - u_act_tr), 2) if act_t_m.sum() >= 30 else np.nan,
                    "act_ex10_va": round(float(np.nanmean(y10[act_v_m]) * 100.0 - u_act_va), 2) if act_v_m.sum() >= 20 else np.nan,
                    "synergy_score": round(min(c_ex_t, c_ex_v) + 0.5 * min(lift_t, lift_v), 3),
                })
    out = pd.DataFrame(hits)
    if out.empty:
        return out
    out = out.sort_values("synergy_score", ascending=False).drop_duplicates(["factor_a", "factor_b"]).reset_index(drop=True)
    return out


def _eval_pred_metrics(pred: np.ndarray, y: np.ndarray, slices: list[tuple[int, int]]) -> dict[str, float]:
    """Compute VAL daily Top-1, Top-3, Pool mean (in %), Top-1 WR, and Rank IC/IR."""
    t1_list, t3_list, pm_list, ic_list = [], [], [], []
    for s, e in slices:
        if e - s < 10:
            continue
        ps, ys = pred[s:e], y[s:e]
        ok = np.isfinite(ps) & np.isfinite(ys)
        if ok.sum() < 10:
            continue
        ps, ys = ps[ok], ys[ok]
        ord_i = np.argsort(-ps, kind="mergesort")
        t1_list.append(float(ys[ord_i[0]]) * 100.0)
        t3_list.append(float(np.mean(ys[ord_i[:3]])) * 100.0)
        pm_list.append(float(np.mean(ys)) * 100.0)
        rp, ry = rankdata(ps).astype(np.float64), rankdata(ys).astype(np.float64)
        rp -= rp.mean(); ry -= ry.mean()
        denom = np.linalg.norm(rp) * np.linalg.norm(ry)
        if denom > 1e-9:
            ic_list.append(float(np.dot(rp, ry) / denom))
    t1, t3, pm, ic = np.array(t1_list), np.array(t3_list), np.array(pm_list), np.array(ic_list)
    return {
        "n_days": int(len(t1)),
        "top1_mean_pct": round(float(t1.mean()), 3),
        "top3_mean_pct": round(float(t3.mean()), 3),
        "pool_mean_pct": round(float(pm.mean()), 3),
        "top1_excess_pct": round(float((t1 - pm).mean()), 3),
        "top3_excess_pct": round(float((t3 - pm).mean()), 3),
        "top1_wr_pct": round(float((t1 > 0).mean() * 100.0), 1),
        "rank_ic_mean": round(float(ic.mean()), 5),
        "rank_ic_ir": round(float(ic.mean() / max(ic.std(), 1e-9)), 3),
    }


def _fast_daily_ic_only(pred: np.ndarray, y: np.ndarray, slices: list[tuple[int, int]]) -> float:
    ics = []
    for s, e in slices:
        if e - s < 10:
            continue
        ps, ys = pred[s:e], y[s:e]
        rp, ry = rankdata(ps).astype(np.float64), rankdata(ys).astype(np.float64)
        rp -= rp.mean(); ry -= ry.mean()
        dn = np.linalg.norm(rp) * np.linalg.norm(ry)
        if dn > 1e-9:
            ics.append(float(np.dot(rp, ry) / dn))
    return float(np.mean(ics)) if ics else 0.0


def _build_rank_bell_matrix(X: np.ndarray, slices: list[tuple[int, int]]) -> np.ndarray:
    """Build [rank_pct, bell = 1 - 2*|rank_pct - 0.5|] per day for (N, K) matrix."""
    N, K = X.shape
    out = np.empty((N, K * 2), dtype=np.float32)
    for s, e in slices:
        Xt = X[s:e]
        n = e - s
        if np.isfinite(Xt).all():
            rp = (rankdata(Xt, axis=0).astype(np.float32) - 0.5) / float(n)
        else:
            rp = np.full((n, K), 0.5, dtype=np.float32)
            for k in range(K):
                col = Xt[:, k]
                fin = np.isfinite(col)
                nf = int(fin.sum())
                if nf >= 2:
                    rp[fin, k] = (rankdata(col[fin]).astype(np.float32) - 0.5) / float(nf)
        out[s:e, :K] = rp
        out[s:e, K:] = 1.0 - 2.0 * np.abs(rp - 0.5)
    return out


def _precompute_ry(y: np.ndarray, slices: list[tuple[int, int]]) -> list[tuple[int, int, np.ndarray]]:
    res = []
    for s, e in slices:
        if e - s < 10:
            continue
        ry = rankdata(y[s:e]).astype(np.float64)
        ry -= ry.mean()
        ny = np.linalg.norm(ry)
        if ny > 1e-9:
            res.append((s, e, ry / ny))
    return res


def _ic_with_ry(pred: np.ndarray, ry_cache: list[tuple[int, int, np.ndarray]]) -> float:
    tot, n = 0.0, 0
    for s, e, ry_u in ry_cache:
        rp = rankdata(pred[s:e]).astype(np.float64)
        rp -= rp.mean()
        nr = np.linalg.norm(rp)
        if nr > 1e-9:
            tot += float(np.dot(rp, ry_u) / nr)
            n += 1
    return tot / max(n, 1)


def _compute_pfi(model: Any, X_va: np.ndarray, y_va: np.ndarray, pred_base: np.ndarray,
                 ry_cache: list[tuple[int, int, np.ndarray]], feat_names: list[str],
                 group_pairs: bool = False, n_rep: int = 2) -> list[dict[str, Any]]:
    """Compute VAL Permutation Feature Importance by daily Rank IC drop AND R2 drop."""
    rng = np.random.default_rng(42)
    base_ic = _ic_with_ry(pred_base, ry_cache)
    yv = y_va.astype(np.float64)
    y_var = float(np.var(yv))
    base_r2 = 1.0 - float(np.mean((yv - pred_base) ** 2)) / max(y_var, 1e-12)
    K = len(feat_names)
    Xp = X_va.copy()
    pfi_rows = []
    for j in range(K):
        ic_drops, r2_drops = [], []
        cols_j = [j, j + K] if group_pairs else [j]
        saved = Xp[:, cols_j].copy()
        for _ in range(n_rep):
            perm = rng.permutation(len(Xp))
            Xp[:, cols_j] = saved[perm]
            pr = model.predict(Xp)
            ic_drops.append(base_ic - _ic_with_ry(pr, ry_cache))
            r2_p = 1.0 - float(np.mean((yv - pr) ** 2)) / max(y_var, 1e-12)
            r2_drops.append(base_r2 - r2_p)
        Xp[:, cols_j] = saved
        pfi_rows.append({
            "feature": feat_names[j],
            "ic_drop": round(float(np.mean(ic_drops)), 6),
            "r2_drop": round(float(np.mean(r2_drops)), 6),
        })
    pfi_rows.sort(key=lambda r: r["ic_drop"], reverse=True)
    return pfi_rows


def run_analysis4_ml_peaks(df: pd.DataFrame, atomic_cols: list[str], cache: dict[str, Any]) -> dict[str, Any]:
    """Fit 4 constrained models strictly on TRAIN (2021-2023) and evaluate on VAL (2024-2025)."""
    m_ml = (
        (df["ret1"].to_numpy() >= 0.02) | (df["ret20"].to_numpy() >= 0.10)
        | (df["dd20"].to_numpy() <= -0.08) | (df["abps"].to_numpy() >= 10.0)
    )
    ml_idx = np.flatnonzero(m_ml)
    dates_ml = cache["dates"][ml_idx]
    split_i = int(np.searchsorted(dates_ml, TRAIN_END, side="right"))
    _, tr_sl = get_day_slices(dates_ml[:split_i])
    _, va_sl = get_day_slices(dates_ml[split_i:])

    full_cols = [c for c in atomic_cols if c not in ZSXQ_COLS]
    c2i = {c: i for i, c in enumerate(atomic_cols)}
    full_i = [c2i[c] for c in full_cols]
    X_ml = cache["X_all"][ml_idx][:, full_i]
    X_tr, X_va = X_ml[:split_i], X_ml[split_i:]

    sample_sl = tr_sl[:: max(1, len(tr_sl) // 30)]
    feat_stats = []
    for j, c in enumerate(full_cols):
        nan_r = float(np.mean(~np.isfinite(X_tr[:, j])))
        med_u = float(np.median([len(np.unique(X_tr[s:e, j][np.isfinite(X_tr[s:e, j])])) for s, e in sample_sl]))
        if nan_r < 0.25 and med_u >= 5.0:
            feat_stats.append((med_u, -nan_r, j, c))
    feat_stats.sort(reverse=True)
    rb_idx = [t[2] for t in feat_stats[:45]]
    rb_cols = [t[3] for t in feat_stats[:45]]

    y5_tr, y5_va = cache["y5"][ml_idx][:split_i], cache["y5"][ml_idx][split_i:]
    y10_tr, y10_va = cache["y10"][ml_idx][:split_i], cache["y10"][ml_idx][split_i:]
    y15_tr, y15_va = cache["y15"][ml_idx][:split_i], cache["y15"][ml_idx][split_i:]
    ry5, ry10, ry15 = _precompute_ry(y5_va, va_sl), _precompute_ry(y10_va, va_sl), _precompute_ry(y15_va, va_sl)

    X_rb_tr = _build_rank_bell_matrix(X_tr[:, rb_idx], tr_sl)
    X_rb_va = _build_rank_bell_matrix(X_va[:, rb_idx], va_sl)
    y10_tr_dm = y10_tr.copy()
    for s, e in tr_sl:
        y10_tr_dm[s:e] -= float(np.mean(y10_tr_dm[s:e]))
    ridge = Ridge(alpha=1000.0, random_state=42)
    ridge.fit(X_rb_tr, y10_tr_dm)
    pr_rb = ridge.predict(X_rb_va)
    pfi_rb = _compute_pfi(ridge, X_rb_va, y10_va, pr_rb, ry10, rb_cols, group_pairs=True, n_rep=2)
    K_rb = len(rb_cols)
    bell_w = sorted([{"feature": rb_cols[k], "bell_coef": round(float(ridge.coef_[K_rb + k]), 5),
                      "rank_coef": round(float(ridge.coef_[k]), 5)} for k in range(K_rb)],
                    key=lambda d: abs(d["bell_coef"]), reverse=True)[:15]
    results: dict[str, Any] = {
        "panel_counts": {"train_rows": int(split_i), "val_rows": int(len(ml_idx) - split_i),
                         "train_days": len(tr_sl), "val_days": len(va_sl),
                         "n_ridge_features": K_rb, "n_gbdt_features": len(full_cols)},
        "M1_RIDGE_RANK_BELL": {
            "val_metrics": _eval_pred_metrics(pr_rb, y10_va, va_sl),
            "top15_pfi_ic": pfi_rb[:15],
            "top15_bell_weights": bell_w,
        },
    }
    del X_rb_tr, X_rb_va

    for m_name, yt, yv, ryc in [
        ("M2_GBDT_5D", y5_tr, y5_va, ry5),
        ("M3_GBDT_10D", y10_tr, y10_va, ry10),
        ("M4_GBDT_15D", y15_tr, y15_va, ry15),
    ]:
        gb = HistGradientBoostingRegressor(
            max_depth=3, min_samples_leaf=500, l2_regularization=50.0,
            max_iter=120, learning_rate=0.05, random_state=42,
        )
        gb.fit(X_tr, yt)
        pr = gb.predict(X_va)
        pfi_all = _compute_pfi(gb, X_va, yv, pr, ryc, full_cols, group_pairs=False, n_rep=2)
        pfi_r2 = sorted(pfi_all, key=lambda r: r["r2_drop"], reverse=True)[:15]
        results[m_name] = {
            "val_metrics": _eval_pred_metrics(pr, yv, va_sl),
            "top15_pfi_ic_drop": pfi_all[:15],
            "top15_pfi_r2_drop": pfi_r2,
        }
    return results


def run_val_zsxq_check(df: pd.DataFrame, atomic_cols: list[str], cache: dict[str, Any]) -> dict[str, Any]:
    """Evaluate ZSXQ features strictly on VAL_ZSXQ (2025-05-15..2025-12-31, zero 2026!)."""
    m_z = cache["dates"] >= ZSXQ_SILENCE_START
    m_act = cache["m_act"]
    c2i = {c: i for i, c in enumerate(atomic_cols)}
    z_idx = [c2i[c] for c in ZSXQ_COLS]
    out: dict[str, Any] = {}
    bucket_defs = {
        "zsxq_cnt30": [("0", lambda x: x == 0), ("1..3", lambda x: (x >= 1) & (x <= 3)),
                       ("4..10", lambda x: (x >= 4) & (x <= 10)), ("11..25", lambda x: (x >= 11) & (x <= 25)),
                       (">25", lambda x: x > 25)],
        "zsxq_gap": [("0..1d", lambda x: x <= 1), ("2..7d", lambda x: (x >= 2) & (x <= 7)),
                     ("8..14d", lambda x: (x >= 8) & (x <= 14)), ("15..45d", lambda x: (x >= 15) & (x <= 45)),
                     ("46..9000d", lambda x: (x >= 46) & (x < 9999)), ("9999(never)", lambda x: x >= 9999)],
        "zsxq_90": [("0", lambda x: x == 0), ("1..5", lambda x: (x >= 1) & (x <= 5)),
                    ("6..20", lambda x: (x >= 6) & (x <= 20)), ("21..60", lambda x: (x >= 21) & (x <= 60)),
                    (">60", lambda x: x > 60)],
        "zsxq_risk_5d": [("0", lambda x: x == 0), (">=1", lambda x: x >= 1)],
    }
    for sub_nm, sub_m in [("FULL_BUYABLE_ZSXQ", m_z), ("ACTIVE_MOVER_ZSXQ", m_z & m_act)]:
        idx = np.flatnonzero(sub_m)
        _, sl = get_day_slices(cache["dates"][idx])
        Xz = cache["X_all"][idx][:, z_idx]
        y5, y10, y15 = cache["y5"][idx], cache["y10"][idx], cache["y15"][idx]
        ic5, _ = fast_daily_ic_matrix(Xz, y5, sl)
        ic10, bl10 = fast_daily_ic_matrix(Xz, y10, sl)
        ic15, _ = fast_daily_ic_matrix(Xz, y15, sl)
        u10, u5, u15 = float(np.nanmean(y10) * 100.0), float(np.nanmean(y5) * 100.0), float(np.nanmean(y15) * 100.0)
        sub_res: dict[str, Any] = {"n_rows": int(len(idx)), "n_days": len(sl),
                                   "univ_mean_5d_pct": round(u5, 3), "univ_mean_10d_pct": round(u10, 3), "univ_mean_15d_pct": round(u15, 3)}
        for k, zc in enumerate(ZSXQ_COLS):
            xk = Xz[:, k]
            b_rows = []
            for lbl, fn in bucket_defs[zc]:
                bm = fn(xk) & np.isfinite(xk)
                nb = int(bm.sum())
                if nb >= 10:
                    b_rows.append({"bucket": lbl, "n": nb,
                                   "r5_pct": round(float(np.nanmean(y5[bm]) * 100.0), 3),
                                   "r10_pct": round(float(np.nanmean(y10[bm]) * 100.0), 3),
                                   "r15_pct": round(float(np.nanmean(y15[bm]) * 100.0), 3),
                                   "ex10_pct": round(float(np.nanmean(y10[bm]) * 100.0 - u10), 3)})
            with np.errstate(all="ignore"):
                sub_res[zc] = {
                    "ic_5d": round(float(np.nanmean(ic5[:, k])), 5),
                    "ic_10d": round(float(np.nanmean(ic10[:, k])), 5),
                    "bell_ic_10d": round(float(np.nanmean(bl10[:, k])), 5),
                    "ic_15d": round(float(np.nanmean(ic15[:, k])), 5),
                    "buckets": b_rows,
                }
        out[sub_nm] = sub_res
    return out


def write_report(
    decile_df: pd.DataFrame, reg_df: pd.DataFrame, flips_df: pd.DataFrame,
    syn_df: pd.DataFrame, ml_res: dict[str, Any], zsxq_res: dict[str, Any], elapsed_s: float,
) -> None:
    """Generate concise evidence-backed stage2_factor_report.md from verified outputs."""
    lines = [
        "# L5.0 Stage 2 Unbiased Atomic Factor & Nonlinear Peak Discovery Report",
        "",
        f"> **Strict OOS Compliance**: All quantiles, regime splits, 2-way synergy buckets, and ML models fit ONLY on `TRAIN (2021-01-04..2023-12-31)` and validated on `VAL (2024-01-01..2025-12-31)` (2026 strictly untouched; `2024-09-24..2024-10-10` rescue surge excluded; zero `yfinance`, zero financial ratios, zero `fund_cnt_qoq`). Runtime: {elapsed_s:.1f}s.",
        "",
        "## 1. Non-Linear Functional Shapes That Hold Across TRAIN & VAL",
        "",
    ]
    for univ in ("FULL_BUYABLE", "ACTIVE_MOVER"):
        sub = decile_df[decile_df["universe"] == univ]
        inv_u = sub[(sub["shape_tr"] == "INVERTED_U") & (sub["shape_va"] == "INVERTED_U")].sort_values("va_inv_u_margin", ascending=False)
        u_sh = sub[(sub["shape_tr"] == "U_SHAPE") & (sub["shape_va"] == "U_SHAPE")].sort_values("bell_ic_10d_va")
        mono = sub[sub["shape_holds"] & sub["shape_tr"].isin(["MONO_POS", "MONO_NEG"])].sort_values("ic_10d_va", key=lambda s: s.abs(), ascending=False)
        era_f = sub[sub["era_sign_flip"]].sort_values("ic_10d_va", key=lambda s: s.abs(), ascending=False)
        lines.append(f"### {univ} (`INVERTED_U`={len(inv_u)}, `U_SHAPE`={len(u_sh)}, `MONO_HOLD`={len(mono)}, `ERA_FLIP`={len(era_f)})")
        if not inv_u.empty:
            lines.append("**Top Inverted-U (Middle Q4..Q7 beats BOTH Q1 & Q10 in TRAIN & VAL):**")
            lines.append("| Factor | TR Q1 | TR Mid(4-7) | TR Q10 | VA Q1 | VA Mid(4-7) | VA Q10 | Bell IC (TR/VA) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for _, r in inv_u.head(10).iterrows():
                tm = float(np.nanmean([r["tr_q4"], r["tr_q5"], r["tr_q6"], r["tr_q7"]]))
                vm = float(np.nanmean([r["va_q4"], r["va_q5"], r["va_q6"], r["va_q7"]]))
                lines.append(f"| `{r['factor']}` | {r['tr_q1']:+.2f}% | {tm:+.2f}% | {r['tr_q10']:+.2f}% | {r['va_q1']:+.2f}% | {vm:+.2f}% | {r['va_q10']:+.2f}% | {r['bell_ic_10d_tr']:+.4f} / {r['bell_ic_10d_va']:+.4f} |")
        if not u_sh.empty:
            lines.append("**Confirmed U-Shape (Q1 & Q10 beat middle in TRAIN & VAL):** " + ", ".join(
                f"`{r['factor']}` (Bell VA {r['bell_ic_10d_va']:+.4f})" for _, r in u_sh.head(6).iterrows()))
        if not mono.empty:
            lines.append("**Top Monotonic Factors Holding in Both Eras:** " + ", ".join(
                f"`{r['factor']}` ({r['shape_tr']} IC {r['ic_10d_tr']:+.4f}/{r['ic_10d_va']:+.4f})" for _, r in mono.head(8).iterrows()))
        if not era_f.empty:
            lines.append("**Era Sign-Flips (21-23 vs 24-25):** " + ", ".join(
                f"`{r['factor']}` (IC {r['ic_10d_tr']:+.4f}->{r['ic_10d_va']:+.4f}, Sp {r['tr_q10_q1']:+.2f}%->{r['va_q10_q1']:+.2f}%)" for _, r in era_f.head(8).iterrows()))
        lines.append("")

    lines.append("## 2. Top 20 Regime Sign-Flips (Consistent in Both TRAIN & VAL)")
    lines.append("| # | Factor | Mode | Best Flip Pair | Summary (TRAIN / VAL) | R4 Mover IC (TR/VA) |")
    lines.append("|---:|---|---|---|---|---:|")
    for idx_i, (_, r) in enumerate(flips_df.head(20).iterrows(), 1):
        r4s = f"{r['R4_ic10_tr']:+.4f}/{r['R4_ic10_va']:+.4f}" if pd.notna(r.get("R4_ic10_tr")) else "NaN"
        lines.append(f"| {idx_i} | `{r['factor']}` | {r['flip_mode']} | `{r['best_flip_pair']}` | {r['flip_summary']} | {r4s} |")
    lines.append("")

    lines.append("## 3. Top Negative-Standalone + Catalyst Synergies (Both TRAIN & VAL Excess > +1.5%)")
    if not syn_df.empty:
        lines.append("| # | Neg/Flat Factor A | Bucket A | A Alone Ex10 (TR/VA) | Catalyst B | Bucket B | B Alone Ex10 (TR/VA) | Cell N (TR/VA) | Cell Ex10 (TR/VA) | Lift (TR/VA) |")
        lines.append("|---:|---|---|---:|---|---|---:|---|---:|---:|")
        for idx_i, (_, r) in enumerate(syn_df.head(25).iterrows(), 1):
            lines.append(
                f"| {idx_i} | `{r['factor_a']}` | {r['bucket_a']} `{r['rule_a']}` | {r['a_alone_ex10_tr']:+.2f}%/{r['a_alone_ex10_va']:+.2f}% | "
                f"`{r['factor_b']}` | {r['bucket_b']} `{r['rule_b']}` | {r['b_alone_ex10_tr']:+.2f}%/{r['b_alone_ex10_va']:+.2f}% | "
                f"{r['n_tr']}/{r['n_va']} | **{r['cell_ex10_tr']:+.2f}%/{r['cell_ex10_va']:+.2f}%** | +{r['lift_tr']:.2f}/+{r['lift_va']:.2f}% |"
            )
    lines.append("")

    lines.append("## 4. Unbiased ML Peaks (Fit on TRAIN 21-23 -> Eval on VAL 24-25)")
    for mn in ("M1_RIDGE_RANK_BELL", "M2_GBDT_5D", "M3_GBDT_10D", "M4_GBDT_15D"):
        vm = ml_res[mn]["val_metrics"]
        pfi_key = "top15_pfi_ic" if mn == "M1_RIDGE_RANK_BELL" else "top15_pfi_ic_drop"
        top_feats = ", ".join(f"`{d['feature']}`({d['ic_drop']:+.5f})" for d in ml_res[mn][pfi_key][:10])
        lines.append(
            f"- **{mn}**: VAL Top1={vm['top1_mean_pct']:+.2f}% (ex {vm['top1_excess_pct']:+.2f}%, WR {vm['top1_wr_pct']:.1f}%), "
            f"Top3={vm['top3_mean_pct']:+.2f}% (ex {vm['top3_excess_pct']:+.2f}%), Pool={vm['pool_mean_pct']:+.2f}%, "
            f"RankIC={vm['rank_ic_mean']:+.5f} (IR {vm['rank_ic_ir']:+.3f})\n  Top10 IC-PFI: {top_feats}"
        )
    lines.append("")
    lines.append("## 5. Late-Coverage ZSXQ Check (`VAL_ZSXQ` 2025-05-15..2025-12-31, Zero 2026)")
    for sub_nm in ("FULL_BUYABLE_ZSXQ", "ACTIVE_MOVER_ZSXQ"):
        sr = zsxq_res[sub_nm]
        lines.append(f"### {sub_nm} (N={sr['n_rows']}, days={sr['n_days']}, mean10d={sr['univ_mean_10d_pct']:+.2f}%)")
        for zc in ZSXQ_COLS:
            zr = sr[zc]
            b_str = " | ".join(f"{b['bucket']}(n={b['n']}): 10d={b['r10_pct']:+.2f}%(ex{b['ex10_pct']:+.2f}%)" for b in zr["buckets"])
            lines.append(f"- `{zc}` IC(5/10/15d)={zr['ic_5d']:+.4f}/{zr['ic_10d']:+.4f}/{zr['ic_15d']:+.4f}, Bell10d={zr['bell_ic_10d']:+.4f}: {b_str}")

    (OUT_DIR / "stage2_factor_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    df, atomic_cols, _ = load_train_val_panel()
    print(f"[Load] rows={len(df):,} cols={len(atomic_cols)} max_date={df['date'].max()}")
    decile_df, cache = run_analysis1_deciles(df, atomic_cols)
    decile_df.to_csv(OUT_DIR / "stage2_decile_curves.csv", index=False)
    print(f"[A1 Deciles] shape={decile_df.shape} elapsed={time.time()-t0:.1f}s")

    reg_df, flips_df = run_analysis2_regimes(df, atomic_cols, cache)
    reg_df.to_csv(OUT_DIR / "stage2_regime_signflips.csv", index=False)
    print(f"[A2 Regimes] rows={len(reg_df)} flips={len(flips_df)} elapsed={time.time()-t0:.1f}s")

    syn_df = run_analysis3_neg_synergies(atomic_cols, decile_df, cache)
    syn_df.to_csv(OUT_DIR / "stage2_neg_synergies.csv", index=False)
    print(f"[A3 NegSynergies] qualifying_pairs={len(syn_df)} elapsed={time.time()-t0:.1f}s")

    ml_res = run_analysis4_ml_peaks(df, atomic_cols, cache)
    zsxq_res = run_val_zsxq_check(df, atomic_cols, cache)
    payload = {"ml_models": ml_res, "val_zsxq_20250515_20251231": zsxq_res, "strict_train_end": TRAIN_END, "strict_val_end": VAL_END}
    (OUT_DIR / "stage2_ml_peaks.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A4 ML+ZSXQ] done elapsed={time.time()-t0:.1f}s")

    write_report(decile_df, reg_df, flips_df, syn_df, ml_res, zsxq_res, time.time() - t0)
    print(f"[DONE] All 6 Stage 2 artifacts written to {OUT_DIR} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
