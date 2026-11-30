#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_dim1_dim2_audit.py
Wave 2A Dimensions 1 & 2 (Modular zero-swap mmap phases, strictly < 1.5 GB RSS per process):
  --phase main0   : factors [0..mid) on Main_3e8 + Dim 2B noise
  --phase main1   : factors [mid..F) on Main_3e8 + Dim 2B noise
  --phase allbuy  : all F factors on All_Buy (H20/H40 + autocorr/turnover)
  --phase sweep   : Dim 2A parameter perturbation sweep (114 variants)
  --phase merge   : merge partials -> final dim1/dim2 CSVs & daily_main_eval.npz
"""
from __future__ import annotations
import os, sys, gc, json, time, resource, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert "yfinance" not in sys.modules, "D12 VIOLATION"
assert "akshare" not in sys.modules, "FORBIDDEN akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave2_pv_stability"
MMAP_DIR = f"{OUT}/_mmap"
RAW_DIR = f"{MMAP_DIR}/raw"
FAC_DIR = f"{MMAP_DIR}/factors"
SWEEP_DIR = f"{MMAP_DIR}/sweep"
EVAL_CACHE = f"{MMAP_DIR}/eval_cache"
os.makedirs(EVAL_CACHE, exist_ok=True)


def _close_mmap(arr):
    if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
        try:
            arr.flush()
        except Exception:
            pass


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1900.0):
    mb = rss_mb()
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb} MB exceeded {limit_mb} MB at {tag}")


def build_pool_y_cache(pool_mask, ret_fwd_dict, csi300_fwd_dict):
    T_e = pool_mask.shape[0]
    cache = []
    for t in range(T_e):
        cols = np.flatnonzero(pool_mask[t])
        if len(cols) < 12:
            continue
        h_data = {}
        for H, rmat in ret_fwd_dict.items():
            y = rmat[t, cols].astype(np.float64)
            v = np.isfinite(y)
            if int(v.sum()) < 12:
                continue
            yv = y[v]
            ry = rankdata(yv, method="average")
            ry_z = (ry - ry.mean()) / (ry.std() + 1e-12)
            h_data[H] = (v, yv, ry_z, float(yv.mean()), float(csi300_fwd_dict[H][t]))
        if h_data:
            cache.append((t, cols, h_data))
    return cache


def eval_batch_fast(mats_list, T_e, pool_cache, horizons, need_q=True):
    B = len(mats_list)
    out = {}
    for H in horizons:
        out[H] = {
            "ic": np.full((B, T_e), np.nan, dtype=np.float32),
            "t5_ew": np.full((B, T_e), np.nan, dtype=np.float32),
            "t5_300": np.full((B, T_e), np.nan, dtype=np.float32),
            "q5_q1": np.full((B, T_e), np.nan, dtype=np.float32) if need_q else None,
        }

    for t, cols, h_data in pool_cache:
        X_full = np.vstack([m[t, cols] for m in mats_list])
        fm_full = np.isfinite(X_full)
        rank_memo = {}
        for H in horizons:
            if H not in h_data:
                continue
            v, yv, ry_z, y_mean, csi_r = h_data[H]
            k = int(v.sum())
            X = X_full[:, v]
            fm = fm_full[:, v]
            all_ok = fm.all(axis=1)
            d = out[H]

            v_key = v.tobytes()
            if v_key not in rank_memo:
                ok_rows = np.flatnonzero(all_ok)
                na_rows = np.flatnonzero((~all_ok) & (fm.sum(axis=1) >= 12))
                memo_ok, memo_na = None, None
                if len(ok_rows) > 0:
                    R_ok = rankdata(X[ok_rows], method="average", axis=1)
                    pct_ok = R_ok / float(k)
                    Rc_ok = R_ok - (k + 1.0) / 2.0
                    Rsd_ok = np.sqrt(np.mean(Rc_ok ** 2, axis=1))
                    vv_ok = Rsd_ok > 1e-3
                    t5_ok = (pct_ok >= 0.95).astype(np.float64)
                    t5c_ok = t5_ok.sum(axis=1)
                    no_t5 = t5c_ok == 0
                    if np.any(no_t5):
                        k_t5 = max(1, k // 20)
                        thr_fb = np.partition(pct_ok[no_t5], -k_t5, axis=1)[:, -k_t5][:, None]
                        t5_ok[no_t5] = (pct_ok[no_t5] >= thr_fb).astype(np.float64)
                        t5c_ok = t5_ok.sum(axis=1)
                    memo_ok = (ok_rows, Rc_ok, Rsd_ok, vv_ok, pct_ok, t5_ok, t5c_ok)
                if len(na_rows) > 0:
                    fm_na = fm[na_rows]
                    n_i = fm_na.sum(axis=1).astype(np.float64)
                    R_na = pd.DataFrame(X[na_rows]).rank(axis=1, method="average").values
                    Rx_0 = np.where(fm_na, R_na - np.nanmean(R_na, axis=1, keepdims=True), 0.0)
                    Rx_ss = np.sum(Rx_0 ** 2, axis=1)
                    vv_na = Rx_ss > (1e-3 * n_i)
                    pct_na = R_na / n_i[:, None]
                    with np.errstate(invalid="ignore"):
                        t5_na = (fm_na & (pct_na >= 0.95)).astype(np.float64)
                    t5c_na = t5_na.sum(axis=1)
                    no_t5n = t5c_na == 0
                    if np.any(no_t5n):
                        pmax = np.nanmax(pct_na[no_t5n], axis=1, keepdims=True)
                        with np.errstate(invalid="ignore"):
                            t5_na[no_t5n] = (fm_na[no_t5n] & (pct_na[no_t5n] >= pmax - 1e-6)).astype(np.float64)
                        t5c_na = t5_na.sum(axis=1)
                    memo_na = (na_rows, fm_na, n_i, Rx_0, Rx_ss, vv_na, pct_na, t5_na, t5c_na)
                rank_memo[v_key] = (memo_ok, memo_na)

            memo_ok, memo_na = rank_memo[v_key]
            if memo_ok is not None:
                ok_rows, Rc_ok, Rsd_ok, vv_ok, pct_ok, t5_ok, t5c_ok = memo_ok
                d["ic"][ok_rows, t] = np.where(vv_ok, (Rc_ok @ ry_z) / (k * np.maximum(Rsd_ok, 1e-12)), np.nan).astype(np.float32)
                t5_ret = np.where(vv_ok & (t5c_ok > 0), (t5_ok @ yv) / np.maximum(t5c_ok, 1.0), np.nan)
                d["t5_ew"][ok_rows, t] = (t5_ret - y_mean).astype(np.float32)
                if np.isfinite(csi_r):
                    d["t5_300"][ok_rows, t] = (t5_ret - csi_r).astype(np.float32)
                if need_q:
                    q_idx = np.clip((pct_ok * 5.0 - 1e-7).astype(np.int32), 0, 4)
                    qm0 = ((q_idx == 0) & vv_ok[:, None]).astype(np.float64)
                    qm4 = ((q_idx == 4) & vv_ok[:, None]).astype(np.float64)
                    c0, c4 = qm0.sum(axis=1), qm4.sum(axis=1)
                    q0r = np.where(c0 > 0, (qm0 @ yv) / np.maximum(c0, 1.0), np.nan)
                    q4r = np.where(c4 > 0, (qm4 @ yv) / np.maximum(c4, 1.0), np.nan)
                    d["q5_q1"][ok_rows, t] = (q4r - q0r).astype(np.float32)

            if memo_na is not None:
                na_rows, fm_na, n_i, Rx_0, Rx_ss, vv_na, pct_na, t5_na, t5c_na = memo_na
                Y_na = np.where(fm_na, yv[None, :], np.nan)
                R_y = pd.DataFrame(Y_na).rank(axis=1, method="average").values
                Ry_0 = np.where(fm_na, R_y - np.nanmean(R_y, axis=1, keepdims=True), 0.0)
                Ry_ss = np.sum(Ry_0 ** 2, axis=1)
                vv = vv_na & (Ry_ss > 1e-3)
                d["ic"][na_rows, t] = np.where(vv, np.sum(Rx_0 * Ry_0, axis=1) / np.maximum(np.sqrt(Rx_ss * Ry_ss), 1e-12), np.nan).astype(np.float32)
                y_mean_n = np.sum(np.where(fm_na, yv[None, :], 0.0), axis=1) / n_i
                t5_ret_n = np.where(vv & (t5c_na > 0), (t5_na @ yv) / np.maximum(t5c_na, 1.0), np.nan)
                d["t5_ew"][na_rows, t] = (t5_ret_n - y_mean_n).astype(np.float32)
                if np.isfinite(csi_r):
                    d["t5_300"][na_rows, t] = (t5_ret_n - csi_r).astype(np.float32)
                if need_q:
                    with np.errstate(invalid="ignore"):
                        q_idx = np.clip((pct_na * 5.0 - 1e-7), 0, 4)
                    qm0 = (fm_na & (np.floor(q_idx) == 0) & vv[:, None]).astype(np.float64)
                    qm4 = (fm_na & (np.floor(q_idx) == 4) & vv[:, None]).astype(np.float64)
                    c0, c4 = qm0.sum(axis=1), qm4.sum(axis=1)
                    q0r = np.where(c0 > 0, (qm0 @ yv) / np.maximum(c0, 1.0), np.nan)
                    q4r = np.where(c4 > 0, (qm4 @ yv) / np.maximum(c4, 1.0), np.nan)
                    d["q5_q1"][na_rows, t] = (q4r - q0r).astype(np.float32)
    return out


def compute_rank_autocorr_and_turnover_vec(mat, pool_mask, mask_5y, mask_15_20, return_ranks=False):
    """Low-RAM chunked float32 Rank Autocorrelation (1d/5d/10d/20d) & Top5% Turnover (1d/5d/20d)."""
    T_e, N = mat.shape
    ranks = np.full((T_e, N), np.nan, dtype=np.float32)
    top5 = np.zeros((T_e, N), dtype=bool)
    for t in range(T_e):
        cols = np.flatnonzero(pool_mask[t])
        if len(cols) < 20:
            continue
        vals = mat[t, cols]
        ok = np.isfinite(vals)
        k = int(ok.sum())
        if k < 20:
            continue
        ok_cols = cols[ok]
        pct = (rankdata(vals[ok], method="average") / float(k)).astype(np.float32)
        ranks[t, ok_cols] = pct
        t5 = pct >= 0.95
        if not np.any(t5):
            k_t5 = max(1, k // 20)
            t5 = pct >= np.partition(pct, -k_t5)[-k_t5]
        top5[t, ok_cols[t5]] = True

    res = {}
    CHUNK = 300
    for era_tag, emask in [("5y", mask_5y), ("15_20", mask_15_20)]:
        idx_e = np.flatnonzero(emask)
        if len(idx_e) < 30:
            continue
        t_lo, t_hi = int(idx_e[0]), int(idx_e[-1]) + 1
        for lag in (1, 5, 10, 20):
            corr_parts, turn_parts = [], []
            for r0 in range(t_lo, t_hi - lag, CHUNK):
                r1 = min(t_hi - lag, r0 + CHUNK)
                A = ranks[r0:r1]
                B = ranks[r0 + lag : r1 + lag]
                M = np.isfinite(A) & np.isfinite(B)
                cnt = M.sum(axis=1).astype(np.float32)
                A0 = np.where(M, A, 0.0)
                B0 = np.where(M, B, 0.0)
                ma = A0.sum(axis=1) / np.maximum(cnt, 1.0)
                mb = B0.sum(axis=1) / np.maximum(cnt, 1.0)
                da = np.where(M, A0 - ma[:, None], 0.0)
                db = np.where(M, B0 - mb[:, None], 0.0)
                va = (da * da).sum(axis=1)
                vb = (db * db).sum(axis=1)
                cov = (da * db).sum(axis=1)
                vc = (cnt >= 20) & (va > 1e-5) & (vb > 1e-5)
                if np.any(vc):
                    corr_parts.append((cov[vc] / np.sqrt(va[vc] * vb[vc])).astype(np.float64))
                if lag in (1, 5, 20):
                    T1 = top5[r0:r1]
                    T2 = top5[r0 + lag : r1 + lag]
                    c1 = T1.sum(axis=1).astype(np.float64)
                    c2 = T2.sum(axis=1).astype(np.float64)
                    ov = (T1 & T2).sum(axis=1).astype(np.float64)
                    vt = (c1 >= 3) & (c2 >= 3)
                    if np.any(vt):
                        turn_parts.append(1.0 - ov[vt] / c1[vt])
            res[f"rank_autocorr_{lag}d_{era_tag}"] = float(np.mean(np.concatenate(corr_parts))) if corr_parts else np.nan
            if lag in (1, 5, 20):
                res[f"top5_turnover_{lag}d_{era_tag}"] = float(np.mean(np.concatenate(turn_parts))) if turn_parts else np.nan

    del top5
    if return_ranks:
        return res, ranks
    del ranks
    return res


def summarize_ic_series(ic_arr, t5_arr, t5_300_arr, q5_q1_arr, mask_days, ym_arr, yr_arr, years_list):
    ic_sub = ic_arr[mask_days]
    v = ic_sub[np.isfinite(ic_sub)].astype(np.float64)
    if len(v) < 10:
        return {
            "IC_mean": np.nan, "IC_std": np.nan, "ICIR": np.nan, "IC_skew": np.nan,
            "Top5ExEW": np.nan, "Top5ExEW_std": np.nan, "Top5ExEW_win": np.nan,
            "Top5Ex300": np.nan, "Q5_Q1": np.nan,
            "max_consec_neg_mo": np.nan, "pos_mo_pct": np.nan,
            "worst_yr_IC": np.nan, "worst_yr": "", "best_yr_IC": np.nan, "yr_conc": np.nan,
            "worst_yr_Top5Ex": np.nan, "pos_yrs_IC": 0, "n_yrs": 0, "n_days": len(v),
        }
    mu = float(v.mean())
    sd = float(v.std(ddof=1))
    icir = mu / sd if sd > 1e-12 else np.nan
    skew = float(pd.Series(v).skew()) if len(v) > 10 else np.nan

    t5_v = t5_arr[mask_days]
    t5_ok = t5_v[np.isfinite(t5_v)].astype(np.float64)
    t53_v = t5_300_arr[mask_days]
    t53_ok = t53_v[np.isfinite(t53_v)].astype(np.float64)
    q_v = q5_q1_arr[mask_days]
    q_ok = q_v[np.isfinite(q_v)].astype(np.float64)

    df_m = pd.DataFrame({"ym": ym_arr[mask_days], "ic": ic_sub})
    m_ic = df_m.groupby("ym", sort=True)["ic"].mean().dropna()
    max_neg_streak, cur_streak = 0, 0
    for val in m_ic.values:
        if val < 0:
            cur_streak += 1
            max_neg_streak = max(max_neg_streak, cur_streak)
        else:
            cur_streak = 0
    pos_mo_pct = float((m_ic > 0).mean()) if len(m_ic) > 0 else np.nan

    df_y = pd.DataFrame({"yr": yr_arr[mask_days], "ic": ic_sub, "t5": t5_v})
    yr_grp = df_y.groupby("yr")
    yr_ics, yr_t5s = {}, {}
    for yr in years_list:
        if yr in yr_grp.groups:
            g = yr_grp.get_group(yr)
            iv, tv = g["ic"].dropna(), g["t5"].dropna()
            if len(iv) >= 10:
                yr_ics[yr] = float(iv.mean())
            if len(tv) >= 10:
                yr_t5s[yr] = float(tv.mean())
    if yr_ics:
        w_yr = min(yr_ics, key=yr_ics.get)
        worst_yr_ic = yr_ics[w_yr]
        best_yr_ic = max(yr_ics.values())
        pos_sum = sum(max(0.0, x) for x in yr_ics.values())
        yr_conc = (max(0.0, best_yr_ic) / pos_sum) if pos_sum > 1e-6 else np.nan
        pos_yrs = sum(1 for x in yr_ics.values() if x > 0)
    else:
        w_yr, worst_yr_ic, best_yr_ic, yr_conc, pos_yrs = "", np.nan, np.nan, np.nan, 0

    return {
        "IC_mean": mu, "IC_std": sd, "ICIR": icir, "IC_skew": skew,
        "Top5ExEW": float(t5_ok.mean()) if len(t5_ok) else np.nan,
        "Top5ExEW_std": float(t5_ok.std(ddof=1)) if len(t5_ok) > 1 else np.nan,
        "Top5ExEW_win": float((t5_ok > 0).mean()) if len(t5_ok) else np.nan,
        "Top5Ex300": float(t53_ok.mean()) if len(t53_ok) else np.nan,
        "Q5_Q1": float(q_ok.mean()) if len(q_ok) else np.nan,
        "max_consec_neg_mo": int(max_neg_streak), "pos_mo_pct": pos_mo_pct,
        "worst_yr_IC": worst_yr_ic, "worst_yr": str(w_yr), "best_yr_IC": best_yr_ic, "yr_conc": yr_conc,
        "worst_yr_Top5Ex": min(yr_t5s.values()) if yr_t5s else np.nan,
        "pos_yrs_IC": int(pos_yrs), "n_yrs": len(yr_ics), "n_days": len(v),
    }


def run_noise_perturbation_batched(clean_pct, pool_cache_beta, mask_5y_beta, mask_15_20_beta, ic20_clean, t5_20_clean, ic40_clean, t5_40_clean):
    T_e = clean_pct.shape[0]
    horizons = (20, 40)
    res_agg = {
        "H20_n0_IC_5y": float(np.nanmean(ic20_clean[mask_5y_beta])),
        "H20_n0_Top5Ex_5y": float(np.nanmean(t5_20_clean[mask_5y_beta])),
        "H40_n0_IC_5y": float(np.nanmean(ic40_clean[mask_5y_beta])),
        "H40_n0_Top5Ex_5y": float(np.nanmean(t5_40_clean[mask_5y_beta])),
        "H20_n0_IC_15_20": float(np.nanmean(ic20_clean[mask_15_20_beta])),
        "H20_n0_Top5Ex_15_20": float(np.nanmean(t5_20_clean[mask_15_20_beta])),
        "H40_n0_IC_15_20": float(np.nanmean(ic40_clean[mask_15_20_beta])),
        "H40_n0_Top5Ex_15_20": float(np.nanmean(t5_40_clean[mask_15_20_beta])),
    }
    rngs10 = [np.random.default_rng(20261127 + s * 101 + 100) for s in range(5)]
    rngs20 = [np.random.default_rng(20261127 + s * 101 + 200) for s in range(5)]
    ic_10 = {H: np.full(T_e, np.nan, dtype=np.float32) for H in horizons}
    t5_10 = {H: np.full(T_e, np.nan, dtype=np.float32) for H in horizons}
    ic_20 = {H: np.full(T_e, np.nan, dtype=np.float32) for H in horizons}
    t5_20 = {H: np.full(T_e, np.nan, dtype=np.float32) for H in horizons}

    for t, cols, h_data in pool_cache_beta:
        p_full = clean_pct[t, cols]
        fm_full = np.isfinite(p_full)
        if int(fm_full.sum()) < 12:
            continue
        m_c = len(cols)
        n10_mat = np.vstack([r.uniform(-0.10, 0.10, size=m_c).astype(np.float32) for r in rngs10])
        n20_mat = np.vstack([r.uniform(-0.20, 0.20, size=m_c).astype(np.float32) for r in rngs20])
        X_full = np.vstack([p_full + n10_mat, p_full + n20_mat])
        rank_memo = {}

        for H in horizons:
            if H not in h_data:
                continue
            v, yv, ry_z, y_mean, _ = h_data[H]
            v_key = v.tobytes()
            if v_key not in rank_memo:
                fm = fm_full[v]
                k = int(fm.sum())
                if k < 12:
                    rank_memo[v_key] = None
                else:
                    Xv = X_full[:, v][:, fm]
                    yvf = yv[fm]
                    if k == len(yv):
                        ryz_use, ym_use = ry_z, y_mean
                    else:
                        ry = rankdata(yvf, method="average")
                        ryz_use = (ry - ry.mean()) / (ry.std() + 1e-12)
                        ym_use = float(yvf.mean())
                    R = rankdata(Xv, method="average", axis=1)
                    Rc = R - (k + 1.0) / 2.0
                    Rsd = np.sqrt(np.mean(Rc ** 2, axis=1))
                    vv = Rsd > 1e-3
                    ics = np.where(vv, (Rc @ ryz_use) / (k * np.maximum(Rsd, 1e-12)), np.nan)
                    pct = R / float(k)
                    t5m = (pct >= 0.95).astype(np.float64)
                    t5c = t5m.sum(axis=1)
                    no_t5 = t5c == 0
                    if np.any(no_t5):
                        kt5 = max(1, k // 20)
                        thr = np.partition(pct[no_t5], -kt5, axis=1)[:, -kt5][:, None]
                        t5m[no_t5] = (pct[no_t5] >= thr).astype(np.float64)
                        t5c = t5m.sum(axis=1)
                    t5ex = np.where(vv & (t5c > 0), (t5m @ yvf) / np.maximum(t5c, 1.0) - ym_use, np.nan)
                    rank_memo[v_key] = (
                        float(np.nanmean(ics[:5])), float(np.nanmean(t5ex[:5])),
                        float(np.nanmean(ics[5:])), float(np.nanmean(t5ex[5:])),
                    )
            val = rank_memo[v_key]
            if val is not None:
                ic_10[H][t], t5_10[H][t], ic_20[H][t], t5_20[H][t] = val

    for H in horizons:
        for era_k, em in [("5y", mask_5y_beta), ("15_20", mask_15_20_beta)]:
            res_agg[f"H{H}_n10_IC_{era_k}"] = float(np.nanmean(ic_10[H][em])) if np.any(np.isfinite(ic_10[H][em])) else np.nan
            res_agg[f"H{H}_n10_Top5Ex_{era_k}"] = float(np.nanmean(t5_10[H][em])) if np.any(np.isfinite(t5_10[H][em])) else np.nan
            res_agg[f"H{H}_n20_IC_{era_k}"] = float(np.nanmean(ic_20[H][em])) if np.any(np.isfinite(ic_20[H][em])) else np.nan
            res_agg[f"H{H}_n20_Top5Ex_{era_k}"] = float(np.nanmean(t5_20[H][em])) if np.any(np.isfinite(t5_20[H][em])) else np.nan
    return res_agg


def load_ctx():
    reg_df = pd.read_parquet(f"{MMAP_DIR}/aligned_regimes.parquet")
    eval_mask = (reg_df["date_str"] >= "2015-01-01") & (reg_df["date_str"] <= "2026-11-26")
    i0 = int(np.flatnonzero(eval_mask)[0])
    i1 = int(np.flatnonzero(eval_mask)[-1]) + 1
    reg_e = reg_df.iloc[i0:i1].reset_index(drop=True)
    with open(f"{MMAP_DIR}/candidate_factors_manifest.json") as f:
        manifest = json.load(f)
    return i0, i1, reg_e, manifest["candidates"]


def run_main_shard(shard_idx, n_shards=2):
    t0 = time.time()
    i0, i1, reg_e, candidates = load_ctx()
    T_e = i1 - i0
    date_arr = reg_e["date_str"].values
    ym_arr, yr_arr = reg_e["ym"].values, reg_e["year"].values
    mask_5y = (date_arr >= "2021-01-01") & (date_arr <= "2026-11-26")
    mask_15_20 = (date_arr >= "2015-01-01") & (date_arr <= "2020-12-31")
    mask_oos = (date_arr >= "2025-01-01") & (date_arr <= "2026-11-26")
    mask_beta2 = reg_e["is_beta_on"].fillna(0).values == 1
    mask_beta1 = reg_e["beta_uptrend"].fillna(False).to_numpy(dtype=bool)
    mask_5y_b, mask_15_20_b, mask_full_b, mask_oos_b = mask_5y & mask_beta2, mask_15_20 & mask_beta2, mask_beta2, mask_oos & mask_beta2

    buyable = np.load(f"{RAW_DIR}/buyable_T1.npy", mmap_mode="r")[i0:i1].copy()
    amt20 = np.load(f"{RAW_DIR}/amt20.npy", mmap_mode="r")[i0:i1].copy()
    main_pool = buyable & (amt20 >= 3e8)
    del buyable, amt20; gc.collect()

    ret_fwd = {H: np.load(f"{RAW_DIR}/ret_fwd_{H}.npy", mmap_mode="r")[i0:i1] for H in (10, 20, 40, 60)}
    csi300_fwd = {H: reg_e[f"csi300_fwd_{H}"].values.astype(np.float64) for H in (10, 20, 40, 60)}
    cache_main = build_pool_y_cache(main_pool, ret_fwd, csi300_fwd)
    cache_main_b = [x for x in cache_main if mask_beta2[x[0]]]
    for m in ret_fwd.values():
        _close_mmap(m)
    del ret_fwd; gc.collect()
    check_mem(f"main{shard_idx}_cache")

    mid = len(candidates) // 2
    sub_idx = list(range(0, mid)) if shard_idx == 0 else list(range(mid, len(candidates)))
    S_cnt = len(sub_idx)
    ic_store = {H: np.full((S_cnt, T_e), np.nan, dtype=np.float32) for H in (10, 20, 40, 60)}
    t5_store = {H: np.full((S_cnt, T_e), np.nan, dtype=np.float32) for H in (10, 20, 40, 60)}
    t53_store = {H: np.full((S_cnt, T_e), np.nan, dtype=np.float32) for H in (10, 20, 40, 60)}
    qq_store = {H: np.full((S_cnt, T_e), np.nan, dtype=np.float32) for H in (10, 20, 40, 60)}

    d1_rows, d2n_rows, yr_rows = [], [], []
    BATCH = 6
    for b0 in range(0, S_cnt, BATCH):
        b1 = min(S_cnt, b0 + BATCH)
        b_indices = sub_idx[b0:b1]
        mats = [np.load(f"{FAC_DIR}/{candidates[fi]['factor']}.npy", mmap_mode="r") for fi in b_indices]
        rm = eval_batch_fast(mats, T_e, cache_main, (10, 20, 40, 60), need_q=True)

        for bi, fi in enumerate(b_indices):
            si = b0 + bi
            cinfo = candidates[fi]
            fn, fam, sgrp = cinfo["factor"], cinfo["family"], cinfo["source_group"]
            for H in (10, 20, 40, 60):
                ic_store[H][si] = rm[H]["ic"][bi]
                t5_store[H][si] = rm[H]["t5_ew"][bi]
                t53_store[H][si] = rm[H]["t5_300"][bi]
                qq_store[H][si] = rm[H]["q5_q1"][bi]

            ac_main, ranks_main = compute_rank_autocorr_and_turnover_vec(mats[bi], main_pool, mask_5y, mask_15_20, return_ranks=True)
            rec = {"_fi": fi, "factor": fn, "family": fam, "source_group": sgrp}
            for k, v in ac_main.items():
                rec[f"Main_{k}"] = v
            rec["W1_check_H20_IC_Beta1"] = float(np.nanmean(ic_store[20][si][mask_beta1]))

            for H in (10, 20, 40, 60):
                for ek, em, ylist in [
                    ("5y_Beta", mask_5y_b, [2021, 2022, 2023, 2024, 2025, 2026]),
                    ("5y_All", mask_5y, [2021, 2022, 2023, 2024, 2025, 2026]),
                    ("15_20_Beta", mask_15_20_b, [2015, 2016, 2017, 2018, 2019, 2020]),
                    ("OOS_Beta", mask_oos_b, [2025, 2026]),
                    ("FULL_Beta", mask_full_b, list(range(2015, 2027))),
                ]:
                    st = summarize_ic_series(ic_store[H][si], t5_store[H][si], t53_store[H][si], qq_store[H][si], em, ym_arr, yr_arr, ylist)
                    for sk, sv in st.items():
                        rec[f"Main_H{H}_{ek}_{sk}"] = sv

            for yr in range(2015, 2027):
                ymk = mask_beta2 & (yr_arr == yr)
                yr_rows.append({
                    "factor": fn, "family": fam, "year": yr, "n_beta_days": int(ymk.sum()),
                    "Main_H20_IC": float(np.nanmean(ic_store[20][si][ymk])) if np.any(np.isfinite(ic_store[20][si][ymk])) else np.nan,
                    "Main_H20_Top5Ex": float(np.nanmean(t5_store[20][si][ymk])) if np.any(np.isfinite(t5_store[20][si][ymk])) else np.nan,
                    "Main_H40_IC": float(np.nanmean(ic_store[40][si][ymk])) if np.any(np.isfinite(ic_store[40][si][ymk])) else np.nan,
                    "Main_H40_Top5Ex": float(np.nanmean(t5_store[40][si][ymk])) if np.any(np.isfinite(t5_store[40][si][ymk])) else np.nan,
                })
            d1_rows.append(rec)

            nres = run_noise_perturbation_batched(ranks_main, cache_main_b, mask_5y_b, mask_15_20_b,
                                                  ic_store[20][si], t5_store[20][si], ic_store[40][si], t5_store[40][si])
            del ranks_main
            nrec = {"_fi": fi, "factor": fn, "family": fam, "source_group": sgrp, **nres}
            for H in (20, 40):
                c_t5, n10_t5, n20_t5 = nres[f"H{H}_n0_Top5Ex_5y"], nres[f"H{H}_n10_Top5Ex_5y"], nres[f"H{H}_n20_Top5Ex_5y"]
                c_ic, n10_ic, n20_ic = nres[f"H{H}_n0_IC_5y"], nres[f"H{H}_n10_IC_5y"], nres[f"H{H}_n20_IC_5y"]
                nrec[f"H{H}_ic_decay_10pct_5y"] = (1.0 - n10_ic / c_ic) if (np.isfinite(c_ic) and c_ic > 0.003) else np.nan
                nrec[f"H{H}_ic_decay_20pct_5y"] = (1.0 - n20_ic / c_ic) if (np.isfinite(c_ic) and c_ic > 0.003) else np.nan
                if np.isfinite(c_t5) and c_t5 >= 0.0005:
                    nrec[f"H{H}_top5_decay_10pct_5y"] = 1.0 - n10_t5 / c_t5
                    nrec[f"H{H}_top5_decay_20pct_5y"] = 1.0 - n20_t5 / c_t5
                else:
                    nrec[f"H{H}_top5_decay_10pct_5y"] = np.nan
                    nrec[f"H{H}_top5_decay_20pct_5y"] = np.nan

            d20, d40 = nrec["H20_top5_decay_20pct_5y"], nrec["H40_top5_decay_20pct_5y"]
            c20, c40 = nrec["H20_n0_Top5Ex_5y"], nrec["H40_n0_Top5Ex_5y"]
            ic_d20 = nrec["H20_ic_decay_20pct_5y"]
            if (not np.isfinite(d20) and not np.isfinite(d40)) or (max(c20, c40) < 0.0005):
                nrec["noise_grade"] = "NO_CLEAN_TOP5_ALPHA"
            else:
                best_d = min(x for x in (d20, d40) if np.isfinite(x))
                if best_d < 0.20 and (not np.isfinite(ic_d20) or ic_d20 < 0.25):
                    nrec["noise_grade"] = "STEEL_ROBUST"
                elif best_d <= 0.50:
                    nrec["noise_grade"] = "MODERATE_DECAY"
                else:
                    nrec["noise_grade"] = "FRAGILE_OVERFIT"
            d2n_rows.append(nrec)

        for m in mats:
            _close_mmap(m)
        del mats, rm; gc.collect()
        print(f"  [main{shard_idx} {b1}/{S_cnt}] elapsed={time.time()-t0:.1f}s | RSS={rss_mb():.1f}MB", flush=True)

    pd.DataFrame(d1_rows).to_parquet(f"{EVAL_CACHE}/main_d1_s{shard_idx}.parquet", index=False)
    pd.DataFrame(d2n_rows).to_parquet(f"{EVAL_CACHE}/main_d2n_s{shard_idx}.parquet", index=False)
    pd.DataFrame(yr_rows).to_parquet(f"{EVAL_CACHE}/main_yr_s{shard_idx}.parquet", index=False)
    np.savez(
        f"{EVAL_CACHE}/main_daily_s{shard_idx}.npz",
        sub_idx=np.array(sub_idx),
        ic_10=ic_store[10], ic_20=ic_store[20], ic_40=ic_store[40], ic_60=ic_store[60],
        t5_10=t5_store[10], t5_20=t5_store[20], t5_40=t5_store[40], t5_60=t5_store[60],
        t5_300_20=t53_store[20], t5_300_40=t53_store[40],
        q5q1_20=qq_store[20], q5q1_40=qq_store[40],
    )
    check_mem(f"main{shard_idx}_done")


def run_allbuy():
    t0 = time.time()
    i0, i1, reg_e, candidates = load_ctx()
    T_e, F_cnt = i1 - i0, len(candidates)
    date_arr = reg_e["date_str"].values
    ym_arr, yr_arr = reg_e["ym"].values, reg_e["year"].values
    mask_5y = (date_arr >= "2021-01-01") & (date_arr <= "2026-11-26")
    mask_15_20 = (date_arr >= "2015-01-01") & (date_arr <= "2020-12-31")
    mask_beta2 = reg_e["is_beta_on"].fillna(0).values == 1
    mask_5y_b, mask_15_20_b = mask_5y & mask_beta2, mask_15_20 & mask_beta2

    all_pool = np.load(f"{RAW_DIR}/buyable_T1.npy", mmap_mode="r")[i0:i1].copy()
    ret_fwd = {H: np.load(f"{RAW_DIR}/ret_fwd_{H}.npy", mmap_mode="r")[i0:i1] for H in (20, 40)}
    csi300_fwd = {H: reg_e[f"csi300_fwd_{H}"].values.astype(np.float64) for H in (20, 40)}
    cache_all = build_pool_y_cache(all_pool, ret_fwd, csi300_fwd)
    for m in ret_fwd.values():
        _close_mmap(m)
    del ret_fwd; gc.collect()
    check_mem("allbuy_cache")

    all_ic20 = np.full((F_cnt, T_e), np.nan, dtype=np.float32)
    all_t520 = np.full((F_cnt, T_e), np.nan, dtype=np.float32)
    all_ic40 = np.full((F_cnt, T_e), np.nan, dtype=np.float32)
    all_t540 = np.full((F_cnt, T_e), np.nan, dtype=np.float32)

    rows, yr_rows = [], []
    BATCH = 6
    for b0 in range(0, F_cnt, BATCH):
        b1 = min(F_cnt, b0 + BATCH)
        mats = [np.load(f"{FAC_DIR}/{c['factor']}.npy", mmap_mode="r") for c in candidates[b0:b1]]
        ra = eval_batch_fast(mats, T_e, cache_all, (20, 40), need_q=True)
        for bi in range(b1 - b0):
            fi = b0 + bi
            fn = candidates[fi]["factor"]
            all_ic20[fi], all_t520[fi] = ra[20]["ic"][bi], ra[20]["t5_ew"][bi]
            all_ic40[fi], all_t540[fi] = ra[40]["ic"][bi], ra[40]["t5_ew"][bi]

            ac_all = compute_rank_autocorr_and_turnover_vec(mats[bi], all_pool, mask_5y, mask_15_20, return_ranks=False)
            rec = {"factor": fn}
            for k, v in ac_all.items():
                rec[f"AllBuy_{k}"] = v
            for H in (20, 40):
                ica, t5a = (all_ic20[fi], all_t520[fi]) if H == 20 else (all_ic40[fi], all_t540[fi])
                for ek, em, ylist in [
                    ("5y_Beta", mask_5y_b, [2021, 2022, 2023, 2024, 2025, 2026]),
                    ("5y_All", mask_5y, [2021, 2022, 2023, 2024, 2025, 2026]),
                    ("15_20_Beta", mask_15_20_b, [2015, 2016, 2017, 2018, 2019, 2020]),
                ]:
                    st = summarize_ic_series(ica, t5a, t5a, ra[H]["q5_q1"][bi], em, ym_arr, yr_arr, ylist)
                    for sk, sv in st.items():
                        rec[f"AllBuy_H{H}_{ek}_{sk}"] = sv
            for yr in range(2015, 2027):
                ymk = mask_beta2 & (yr_arr == yr)
                yr_rows.append({
                    "factor": fn, "year": yr,
                    "AllBuy_H20_IC": float(np.nanmean(all_ic20[fi][ymk])) if np.any(np.isfinite(all_ic20[fi][ymk])) else np.nan,
                    "AllBuy_H20_Top5Ex": float(np.nanmean(all_t520[fi][ymk])) if np.any(np.isfinite(all_t520[fi][ymk])) else np.nan,
                })
            rows.append(rec)
        for m in mats:
            _close_mmap(m)
        del mats, ra; gc.collect()
        if (b1 % 24 == 0) or b1 == F_cnt:
            print(f"  [allbuy {b1}/{F_cnt}] elapsed={time.time()-t0:.1f}s | RSS={rss_mb():.1f}MB", flush=True)

    pd.DataFrame(rows).to_parquet(f"{EVAL_CACHE}/allbuy_d1.parquet", index=False)
    pd.DataFrame(yr_rows).to_parquet(f"{EVAL_CACHE}/allbuy_yr.parquet", index=False)
    np.savez(f"{EVAL_CACHE}/allbuy_daily.npz", all_ic_20=all_ic20, all_t5_20=all_t520, all_ic_40=all_ic40, all_t5_40=all_t540)
    check_mem("allbuy_done")


def run_sweep():
    t0 = time.time()
    i0, i1, reg_e, _ = load_ctx()
    T_e = i1 - i0
    date_arr = reg_e["date_str"].values
    mask_5y = (date_arr >= "2021-01-01") & (date_arr <= "2026-11-26")
    mask_15_20 = (date_arr >= "2015-01-01") & (date_arr <= "2020-12-31")
    mask_beta2 = reg_e["is_beta_on"].fillna(0).values == 1
    mask_5y_b, mask_15_20_b = mask_5y & mask_beta2, mask_15_20 & mask_beta2

    with open(f"{MMAP_DIR}/sweep_registry.json") as f:
        sweep_reg = json.load(f)
    flat_sw = [(fam_name, it["param"], str(it["val"]), it["factor"]) for fam_name, items in sweep_reg.items() for it in items]

    # Step 1: Main_3e8 sweep
    buyable = np.load(f"{RAW_DIR}/buyable_T1.npy", mmap_mode="r")[i0:i1].copy()
    amt20 = np.load(f"{RAW_DIR}/amt20.npy", mmap_mode="r")[i0:i1].copy()
    main_pool = buyable & (amt20 >= 3e8)
    del amt20; gc.collect()
    ret_fwd = {H: np.load(f"{RAW_DIR}/ret_fwd_{H}.npy", mmap_mode="r")[i0:i1] for H in (10, 20, 40, 60)}
    csi300_fwd = {H: reg_e[f"csi300_fwd_{H}"].values.astype(np.float64) for H in (10, 20, 40, 60)}
    cache_main = build_pool_y_cache(main_pool, ret_fwd, csi300_fwd)
    del main_pool; gc.collect()

    BATCH = 6
    sw_dict = {}
    for s0 in range(0, len(flat_sw), BATCH):
        s1 = min(len(flat_sw), s0 + BATCH)
        chunk = flat_sw[s0:s1]
        mats = [np.load(f"{SWEEP_DIR}/{x[3]}.npy", mmap_mode="r") for x in chunk]
        rm = eval_batch_fast(mats, T_e, cache_main, (10, 20, 40, 60), need_q=False)
        for bi, (fam_name, pname, pval, fn) in enumerate(chunk):
            srec = {"sweep_family": fam_name, "param_name": pname, "param_val": pval, "factor": fn}
            for H in (10, 20, 40, 60):
                srec[f"Main_H{H}_IC_5yB"] = float(np.nanmean(rm[H]["ic"][bi, mask_5y_b]))
                srec[f"Main_H{H}_Top5Ex_5yB"] = float(np.nanmean(rm[H]["t5_ew"][bi, mask_5y_b]))
                srec[f"Main_H{H}_IC_5yAll"] = float(np.nanmean(rm[H]["ic"][bi, mask_5y]))
                srec[f"Main_H{H}_IC_15_20B"] = float(np.nanmean(rm[H]["ic"][bi, mask_15_20_b]))
                srec[f"Main_H{H}_Top5Ex_15_20B"] = float(np.nanmean(rm[H]["t5_ew"][bi, mask_15_20_b]))
            sw_dict[f"{fam_name}||{fn}"] = srec
        for m in mats:
            _close_mmap(m)
        del mats, rm; gc.collect()
    del cache_main; gc.collect()

    # Step 2: All_Buy sweep
    cache_all = build_pool_y_cache(buyable, {20: ret_fwd[20], 40: ret_fwd[40]}, csi300_fwd)
    for m in ret_fwd.values():
        _close_mmap(m)
    del ret_fwd, buyable; gc.collect()

    for s0 in range(0, len(flat_sw), BATCH):
        s1 = min(len(flat_sw), s0 + BATCH)
        chunk = flat_sw[s0:s1]
        mats = [np.load(f"{SWEEP_DIR}/{x[3]}.npy", mmap_mode="r") for x in chunk]
        ra = eval_batch_fast(mats, T_e, cache_all, (20, 40), need_q=False)
        for bi, (fam_name, pname, pval, fn) in enumerate(chunk):
            srec = sw_dict[f"{fam_name}||{fn}"]
            for H in (20, 40):
                srec[f"AllBuy_H{H}_IC_5yB"] = float(np.nanmean(ra[H]["ic"][bi, mask_5y_b]))
                srec[f"AllBuy_H{H}_Top5Ex_5yB"] = float(np.nanmean(ra[H]["t5_ew"][bi, mask_5y_b]))
        for m in mats:
            _close_mmap(m)
        del mats, ra; gc.collect()

    sw_df = pd.DataFrame(list(sw_dict.values()))
    sw_df.to_csv(f"{OUT}/dim2_param_sweep_detail.csv", index=False)

    fam_sum_rows = []
    for fam_name, g in sw_df.groupby("sweep_family"):
        ic20 = g["Main_H20_IC_5yB"].values
        ic40 = g["Main_H40_IC_5yB"].values
        t5_20 = g["Main_H20_Top5Ex_5yB"].values
        t5_40 = g["Main_H40_Top5Ex_5yB"].values
        a_ic20 = g["AllBuy_H20_IC_5yB"].values

        def _cv(arr):
            arr = arr[np.isfinite(arr)]
            if len(arr) < 2 or abs(arr.mean()) < 1e-5:
                return np.nan
            return float(arr.std(ddof=1) / abs(arr.mean()))

        peak_ic20, peak_ic40 = float(np.nanmax(ic20)), float(np.nanmax(ic40))
        best_idx = int(np.nanargmax(ic20))
        fam_sum_rows.append({
            "sweep_family": fam_name, "n_grid": len(g),
            "best_param_H20": g.iloc[best_idx]["param_val"],
            "H20_IC_mean_5yB": float(np.nanmean(ic20)), "H20_IC_peak_5yB": peak_ic20, "H20_IC_min_5yB": float(np.nanmin(ic20)),
            "H20_IC_CV_5yB": _cv(ic20), "H40_IC_CV_5yB": _cv(ic40),
            "H20_Top5Ex_mean_5yB": float(np.nanmean(t5_20)), "H20_Top5Ex_CV_5yB": _cv(t5_20),
            "H40_Top5Ex_mean_5yB": float(np.nanmean(t5_40)), "H40_Top5Ex_CV_5yB": _cv(t5_40),
            "AllBuy_H20_IC_mean_5yB": float(np.nanmean(a_ic20)), "AllBuy_H20_IC_CV_5yB": _cv(a_ic20),
            "plateau_width_IC80_H20": float(np.mean(ic20 >= 0.80 * peak_ic20)) if peak_ic20 > 0 else 0.0,
            "plateau_width_IC80_H40": float(np.mean(ic40 >= 0.80 * peak_ic40)) if peak_ic40 > 0 else 0.0,
            "plateau_width_Top5Pos_H20": float(np.mean(t5_20 > 0)),
            "plateau_width_Top5Pos_H40": float(np.mean(t5_40 > 0)),
        })
    fam_sum_df = pd.DataFrame(fam_sum_rows).sort_values("H20_IC_mean_5yB", ascending=False)
    fam_sum_df.to_csv(f"{OUT}/dim2_param_family_summary.csv", index=False)
    check_mem("sweep_done")
    print(f"[sweep DONE] {len(sw_df)} variants in {time.time()-t0:.1f}s", flush=True)


def run_merge():
    _, _, _, candidates = load_ctx()
    fnames_list = np.array([c["factor"] for c in candidates])

    d1_m = pd.concat([pd.read_parquet(f"{EVAL_CACHE}/main_d1_s0.parquet"), pd.read_parquet(f"{EVAL_CACHE}/main_d1_s1.parquet")], ignore_index=True).sort_values("_fi").drop(columns=["_fi"])
    d1_a = pd.read_parquet(f"{EVAL_CACHE}/allbuy_d1.parquet")
    dim1_df = d1_m.merge(d1_a, on="factor")
    dim1_df.to_csv(f"{OUT}/dim1_factor_volatility_turnover.csv", index=False)

    d2n_df = pd.concat([pd.read_parquet(f"{EVAL_CACHE}/main_d2n_s0.parquet"), pd.read_parquet(f"{EVAL_CACHE}/main_d2n_s1.parquet")], ignore_index=True).sort_values("_fi").drop(columns=["_fi"])
    d2n_df.to_csv(f"{OUT}/dim2_noise_perturbation.csv", index=False)

    yr_m = pd.concat([pd.read_parquet(f"{EVAL_CACHE}/main_yr_s0.parquet"), pd.read_parquet(f"{EVAL_CACHE}/main_yr_s1.parquet")], ignore_index=True)
    yr_a = pd.read_parquet(f"{EVAL_CACHE}/allbuy_yr.parquet")
    yearly_df = yr_m.merge(yr_a, on=["factor", "year"])
    yearly_df.to_csv(f"{OUT}/dim1_yearly_ic_breakdown.csv", index=False)

    z0 = np.load(f"{EVAL_CACHE}/main_daily_s0.npz")
    z1 = np.load(f"{EVAL_CACHE}/main_daily_s1.npz")
    za = np.load(f"{EVAL_CACHE}/allbuy_daily.npz")
    np.savez(
        f"{EVAL_CACHE}/daily_main_eval.npz",
        fnames=fnames_list,
        ic_10=np.vstack([z0["ic_10"], z1["ic_10"]]), ic_20=np.vstack([z0["ic_20"], z1["ic_20"]]),
        ic_40=np.vstack([z0["ic_40"], z1["ic_40"]]), ic_60=np.vstack([z0["ic_60"], z1["ic_60"]]),
        t5_10=np.vstack([z0["t5_10"], z1["t5_10"]]), t5_20=np.vstack([z0["t5_20"], z1["t5_20"]]),
        t5_40=np.vstack([z0["t5_40"], z1["t5_40"]]), t5_60=np.vstack([z0["t5_60"], z1["t5_60"]]),
        t5_300_20=np.vstack([z0["t5_300_20"], z1["t5_300_20"]]), t5_300_40=np.vstack([z0["t5_300_40"], z1["t5_300_40"]]),
        q5q1_20=np.vstack([z0["q5q1_20"], z1["q5q1_20"]]), q5q1_40=np.vstack([z0["q5q1_40"], z1["q5q1_40"]]),
        all_ic_20=za["all_ic_20"], all_ic_40=za["all_ic_40"],
        all_t5_20=za["all_t5_20"], all_t5_40=za["all_t5_40"],
    )
    print(f"[merge DONE] dim1={len(dim1_df)}, dim2_noise={len(d2n_df)}, yearly={len(yearly_df)}", flush=True)
    print("Noise counts:", d2n_df["noise_grade"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["main0", "main1", "allbuy", "sweep", "merge"])
    args = ap.parse_args()
    if args.phase == "main0":
        run_main_shard(0)
    elif args.phase == "main1":
        run_main_shard(1)
    elif args.phase == "allbuy":
        run_allbuy()
    elif args.phase == "sweep":
        run_sweep()
    elif args.phase == "merge":
        run_merge()
