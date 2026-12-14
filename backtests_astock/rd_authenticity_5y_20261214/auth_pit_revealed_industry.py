#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Buwen 2-layer orthodox definition: Layer 1 (SW2/SW3/MAINOP alignment) + Layer 2 (Cross-industry revealed correlation)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from auth_pit_common import SW2_PQ, get_plate_keywords


def _pairwise_corr_window(X: np.ndarray, Y: np.ndarray, min_p: int) -> np.ndarray:
    """Exact pairwise Pearson correlation matrix (N_x, M_y) for window (W, N_x) vs (W, M_y)."""
    mx = np.isfinite(X)
    my = np.isfinite(Y)
    X0 = np.where(mx, X, 0.0)
    Y0 = np.where(my, Y, 0.0)
    mxf = mx.astype(np.float64)
    myf = my.astype(np.float64)

    n = mxf.T @ myf
    sx = X0.T @ myf
    sy = mxf.T @ Y0
    sxx = (X0 * X0).T @ myf
    syy = mxf.T @ (Y0 * Y0)
    sxy = X0.T @ Y0

    n_safe = np.maximum(n, 1.0)
    vx = sxx - (sx * sx) / n_safe
    vy = syy - (sy * sy) / n_safe
    cov = sxy - (sx * sy) / n_safe
    denom = np.sqrt(np.maximum(vx, 0.0) * np.maximum(vy, 0.0))
    ok = (n >= min_p) & (vx > 1e-12) & (vy > 1e-12) & (denom > 1e-12)
    out = np.full(n.shape, np.nan, dtype=np.float64)
    out[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
    return out


def _vectorized_top_and_rank(
    X_w: np.ndarray,
    Y_w: np.ndarray,
    min_p: int,
    max_col_id: int,
    own_id_row: np.ndarray,
    own_corr_row: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized cross-industry top-1 & own-target rank for day t. Returns (act_j, best_id, best_val, rk_j, rk, pct)."""
    act_j = np.flatnonzero(np.isfinite(X_w).sum(axis=0) >= min_p)
    act_c = np.flatnonzero(np.isfinite(Y_w).sum(axis=0) >= min_p)
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float32)
    if len(act_j) == 0 or len(act_c) == 0:
        return empty_i, empty_i, empty_f, empty_i, empty_i, empty_f

    cmat = _pairwise_corr_window(X_w[:, act_j], Y_w[:, act_c], min_p)
    col_map = np.full(max_col_id + 1, -1, dtype=np.int32)
    col_map[act_c] = np.arange(len(act_c), dtype=np.int32)

    own_act = own_id_row[act_j]
    mapped = np.where(own_act >= 0, col_map[np.maximum(own_act, 0)], -1)
    has_own = mapped >= 0
    if has_own.any():
        r_idx = np.flatnonzero(has_own)
        cmat[r_idx, mapped[has_own]] = own_corr_row[act_j[has_own]].astype(np.float64)

    cf = np.where(np.isfinite(cmat), cmat, -9.0)
    best_col = np.argmax(cf, axis=1)
    best_val = cf[np.arange(len(act_j)), best_col]
    ok_b = best_val > -2.0

    own_v = np.full(len(act_j), -9.0, dtype=np.float64)
    if has_own.any():
        r_idx = np.flatnonzero(has_own)
        own_v[r_idx] = cf[r_idx, mapped[has_own]]
    ok_r = has_own & (own_v > -2.0)
    n_valid = (cf[ok_r] > -2.0).sum(axis=1)
    rk = (cf[ok_r] > own_v[ok_r, None]).sum(axis=1) + 1
    pct = 1.0 - (rk - 1) / np.maximum(n_valid - 1, 1)

    return (
        act_j[ok_b],
        act_c[best_col[ok_b]],
        best_val[ok_b].astype(np.float32),
        act_j[ok_r],
        rk.astype(np.int16),
        pct.astype(np.float32),
    )


def compute_revealed_and_orthodox(
    ctx: dict[str, Any],
    sw2_id: np.ndarray,
    sw2_names: list[str],
    sw2_idx: np.ndarray,
    sw2_c20_own: np.ndarray,
    sw2_c60_own: np.ndarray,
    prim_pid: np.ndarray,
    plates: list[str],
    kpl_idx_mat: np.ndarray,
    kpl_c20_own: np.ndarray,
    kpl_c60_own: np.ndarray,
    kpl_c120_own: np.ndarray,
    mainop_match: np.ndarray,
    mainop_rev_only: np.ndarray,
    mainop_new_match: np.ndarray,
    sw2_purity: np.ndarray,
    cutoff: str,
) -> dict[str, np.ndarray]:
    """Compute Buwen's Layer 1 (mainbiz alignment) & Layer 2 (cross-all-industry revealed attribution)."""
    ext_dates = ctx["ext_dates"]
    T_ext, N, i21 = ctx["T_ext"], ctx["N"], ctx["i21"]
    c2j, st, sj = ctx["c2j"], ctx["st"], ctx["sj"]
    ex_ret = ctx["ex_ret"]
    d_arr = np.array(ext_dates, dtype="<U10")

    sw = pd.read_parquet(SW2_PQ)
    sw["code"] = sw["code"].astype(str).str.zfill(6)
    sw["start_date"] = sw["start_date"].astype(str).str[:10]
    sw["end_date"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw[(sw["start_date"] <= cutoff) & sw["code"].isin(c2j)].copy()

    sw_txt_list = sorted(set(sw["sw2"].dropna().astype(str)) | set(sw["sw3"].dropna().astype(str)))
    t2id = {x: i for i, x in enumerate(sw_txt_list)}
    sw2_txt_id = np.full((T_ext, N), -1, dtype=np.int16)
    sw3_txt_id = np.full((T_ext, N), -1, dtype=np.int16)
    for r in sw.itertuples(index=False):
        j = c2j[r.code]
        t0 = int(np.searchsorted(d_arr, r.start_date, side="left"))
        t1 = int(np.searchsorted(d_arr, r.end_date, side="right"))
        if t1 > t0:
            if pd.notna(r.sw2):
                sw2_txt_id[t0:t1, j] = t2id[str(r.sw2)]
            if pd.notna(r.sw3):
                sw3_txt_id[t0:t1, j] = t2id[str(r.sw3)]

    plate_kw_map = {pid: get_plate_keywords(p) for pid, p in enumerate(plates)}
    P = len(plates)
    sw_kpl_hit = np.zeros((len(sw_txt_list) + 1, P), dtype=np.int8)
    for tid, s_nm in enumerate(sw_txt_list):
        for pid in range(P):
            if any(kw in s_nm for kw in plate_kw_map[pid]):
                sw_kpl_hit[tid, pid] = 1

    has_k = prim_pid >= 0
    s2_hit = np.zeros((T_ext, N), dtype=np.int8)
    s3_hit = np.zeros((T_ext, N), dtype=np.int8)
    for t in range(i21, T_ext):
        m_t = has_k[t]
        if not m_t.any():
            continue
        js_t = np.flatnonzero(m_t)
        pids_t = prim_pid[t, js_t]
        s2_t = np.where(sw2_txt_id[t - 1, js_t] >= 0, sw2_txt_id[t - 1, js_t], len(sw_txt_list))
        s3_t = np.where(sw3_txt_id[t - 1, js_t] >= 0, sw3_txt_id[t - 1, js_t], len(sw_txt_list))
        s2_hit[t, js_t] = sw_kpl_hit[s2_t, pids_t]
        s3_hit[t, js_t] = sw_kpl_hit[s3_t, pids_t]

    sw_match_kpl = ((s2_hit == 1) | (s3_hit == 1) | (np.nan_to_num(sw2_purity, 0.0) >= 0.25)).astype(np.int8)
    mainbiz_match_kpl = ((mainop_match >= 0.10) | (sw_match_kpl == 1)).astype(np.int8)
    # 0=unrelated, 1=emerging/new product or IR mention or <20% rev, 2=veteran high-rev>=20% or direct SW2/SW3 align
    mainbiz_tier = np.zeros((T_ext, N), dtype=np.int8)
    mainbiz_tier[mainop_match > 0.0] = 1
    mainbiz_tier[(mainop_rev_only >= 0.20) & (mainop_new_match == 0)] = 2
    mainbiz_tier[sw_match_kpl == 1] = 2

    S = len(sw2_names)
    rev_top1_sw2_id = np.full((T_ext, N), -1, dtype=np.int16)
    rev_top1_sw2_c60 = np.full((T_ext, N), np.nan, dtype=np.float32)
    rev_own_sw2_rk60 = np.full((T_ext, N), -1, dtype=np.int16)

    rev_top1_kpl_id20 = np.full((T_ext, N), -1, dtype=np.int16)
    rev_top1_kpl_c20 = np.full((T_ext, N), np.nan, dtype=np.float32)
    rev_top1_kpl_id60 = np.full((T_ext, N), -1, dtype=np.int16)
    rev_top1_kpl_c60 = np.full((T_ext, N), np.nan, dtype=np.float32)
    tgt_rk20 = np.full((T_ext, N), -1, dtype=np.int16)
    tgt_rk60 = np.full((T_ext, N), -1, dtype=np.int16)
    tgt_rk120 = np.full((T_ext, N), -1, dtype=np.int16)
    tgt_pct20 = np.full((T_ext, N), np.nan, dtype=np.float32)
    tgt_pct60 = np.full((T_ext, N), np.nan, dtype=np.float32)
    tgt_pct120 = np.full((T_ext, N), np.nan, dtype=np.float32)

    for t in range(i21, T_ext):
        # SW2 60d
        aj, bid, bval, rj, rk, _ = _vectorized_top_and_rank(
            ex_ret[max(0, t - 60) : t, :], sw2_idx[max(0, t - 60) : t, :],
            20, S, sw2_id[t - 1], sw2_c60_own[t],
        )
        rev_top1_sw2_id[t, aj] = bid
        rev_top1_sw2_c60[t, aj] = bval
        rev_own_sw2_rk60[t, rj] = rk

        # KPL 20d
        aj, bid, bval, rj, rk, pct = _vectorized_top_and_rank(
            ex_ret[max(0, t - 20) : t, :], kpl_idx_mat[max(0, t - 20) : t, :],
            10, P, prim_pid[t], kpl_c20_own[t],
        )
        rev_top1_kpl_id20[t, aj] = bid
        rev_top1_kpl_c20[t, aj] = bval
        tgt_rk20[t, rj] = rk
        tgt_pct20[t, rj] = pct

        # KPL 60d
        aj, bid, bval, rj, rk, pct = _vectorized_top_and_rank(
            ex_ret[max(0, t - 60) : t, :], kpl_idx_mat[max(0, t - 60) : t, :],
            15, P, prim_pid[t], kpl_c60_own[t],
        )
        rev_top1_kpl_id60[t, aj] = bid
        rev_top1_kpl_c60[t, aj] = bval
        tgt_rk60[t, rj] = rk
        tgt_pct60[t, rj] = pct

        # KPL 120d
        _, _, _, rj, rk, pct = _vectorized_top_and_rank(
            ex_ret[max(0, t - 120) : t, :], kpl_idx_mat[max(0, t - 120) : t, :],
            20, P, prim_pid[t], kpl_c120_own[t],
        )
        tgt_rk120[t, rj] = rk
        tgt_pct120[t, rj] = pct

    reg_shift = (
        has_k
        & (mainbiz_match_kpl == 0)
        & (tgt_rk20 >= 1)
        & (tgt_rk20 <= 3)
        & (np.nan_to_num(kpl_c20_own, 0.0) >= 0.40)
        & (np.nan_to_num(kpl_c120_own, 0.0) < 0.25)
    ).astype(np.int8)

    ortho_kpl = (
        has_k
        & (
            (mainbiz_match_kpl == 1)
            | ((tgt_rk20 >= 1) & (tgt_rk20 <= 3) & (np.nan_to_num(kpl_c20_own, 0.0) >= 0.35))
            | ((tgt_rk60 >= 1) & (tgt_rk60 <= 3) & (np.nan_to_num(kpl_c60_own, 0.0) >= 0.35))
        )
    )
    ortho_nokpl = (~has_k) & (rev_own_sw2_rk60 >= 1) & (rev_own_sw2_rk60 <= 3) & (np.nan_to_num(sw2_c60_own, 0.0) >= 0.35)
    is_orthodox_union = (ortho_kpl | ortho_nokpl).astype(np.int8)

    sw_arr = np.array([""] + sw2_names, dtype=object)
    kp_arr = np.array([""] + plates, dtype=object)
    return {
        "sw_match_kpl": sw_match_kpl[st, sj],
        "mainbiz_match_kpl": mainbiz_match_kpl[st, sj],
        "mainbiz_tier": mainbiz_tier[st, sj],
        "rev_top1_sw2_60d": sw_arr[rev_top1_sw2_id[st, sj] + 1],
        "rev_top1_sw2_corr_60d": rev_top1_sw2_c60[st, sj],
        "rev_own_sw2_rank_60d": rev_own_sw2_rk60[st, sj],
        "rev_top1_kpl_20d": kp_arr[rev_top1_kpl_id20[st, sj] + 1],
        "rev_top1_kpl_corr_20d": rev_top1_kpl_c20[st, sj],
        "rev_top1_kpl_60d": kp_arr[rev_top1_kpl_id60[st, sj] + 1],
        "rev_top1_kpl_corr_60d": rev_top1_kpl_c60[st, sj],
        "target_kpl_corr_rank_20d": tgt_rk20[st, sj],
        "target_kpl_corr_rank_60d": tgt_rk60[st, sj],
        "target_kpl_corr_rank_120d": tgt_rk120[st, sj],
        "target_kpl_corr_pct_20d": tgt_pct20[st, sj],
        "target_kpl_corr_pct_60d": tgt_pct60[st, sj],
        "target_kpl_corr_pct_120d": tgt_pct120[st, sj],
        "revealed_regime_shift": reg_shift[st, sj],
        "is_orthodox_union": is_orthodox_union[st, sj],
    }
