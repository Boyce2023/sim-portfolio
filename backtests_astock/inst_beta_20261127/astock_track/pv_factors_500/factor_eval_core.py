#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
factor_eval_core.py
Shared vectorized rolling primitives & ultra-fast cross-sectional RankIC / Q1-Q5 / Top5%
evaluator across Unified, 10cm, 20cm, 30cm, Regime subtypes, and IS/Val/OOS eras.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def rolling_mean(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(2, w // 2)).mean().values.astype(np.float32)


def rolling_sum(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(2, w // 2)).sum().values.astype(np.float32)


def rolling_std(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(3, w // 2)).std().values.astype(np.float32)


def rolling_max(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(2, w // 2)).max().values.astype(np.float32)


def rolling_min(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(2, w // 2)).min().values.astype(np.float32)


def rolling_median(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(3, w // 2)).median().values.astype(np.float32)


def rolling_skew(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(10, w // 2)).skew().values.astype(np.float32)


def rolling_kurt(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(12, w // 2)).kurt().values.astype(np.float32)


def rolling_ols_slope_r2(Y, w):
    """Exact O(T*N) vectorized rolling OLS slope & R^2 against time t=0..w-1."""
    T, N = Y.shape
    Y64 = pd.DataFrame(Y).ffill(limit=5).values.astype(np.float64)
    valid = np.isfinite(Y64)
    Y0 = np.where(valid, Y64, 0.0)
    idx = np.arange(T, dtype=np.float64)[:, None]

    c_v = np.cumsum(valid.astype(np.float64), axis=0)
    c_y = np.cumsum(Y0, axis=0)
    c_y2 = np.cumsum(Y0 * Y0, axis=0)
    c_iy = np.cumsum(idx * Y0, axis=0)

    n_w = np.empty((T, N), dtype=np.float64)
    s_y = np.empty((T, N), dtype=np.float64)
    s_y2 = np.empty((T, N), dtype=np.float64)
    s_iy = np.empty((T, N), dtype=np.float64)

    n_w[:w] = c_v[:w]
    n_w[w:] = c_v[w:] - c_v[:-w]
    s_y[:w] = c_y[:w]
    s_y[w:] = c_y[w:] - c_y[:-w]
    s_y2[:w] = c_y2[:w]
    s_y2[w:] = c_y2[w:] - c_y2[:-w]
    s_iy[:w] = c_iy[:w]
    s_iy[w:] = c_iy[w:] - c_iy[:-w]

    # When full window is valid (n_w == w), exact closed-form x = 0..w-1
    t_start = np.maximum(0.0, np.arange(T, dtype=np.float64)[:, None] - w + 1.0)
    s_ky = s_iy - t_start * s_y
    mean_y = s_y / w
    sum_uy = s_ky - ((w - 1.0) / 2.0) * s_y
    S_uu = w * (w * w - 1.0) / 12.0
    S_yy = s_y2 - w * mean_y * mean_y

    ok = (n_w >= w) & (S_yy > 1e-12)
    slope = np.full((T, N), np.nan, dtype=np.float32)
    r2 = np.full((T, N), np.nan, dtype=np.float32)
    slope[ok] = (sum_uy[ok] / S_uu).astype(np.float32)
    r2[ok] = np.clip((sum_uy[ok] ** 2) / (S_uu * S_yy[ok]), 0.0, 1.0).astype(np.float32)
    return slope, r2


def cs_pct_rank(mat, mask=None):
    """Cross-sectional percentile rank in (0, 1] per row, vectorized with scipy.rankdata."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        row = mat[t]
        v = np.isfinite(row) if mask is None else (mask[t] & np.isfinite(row))
        k = int(v.sum())
        if k >= 5:
            r = rankdata(row[v], method="average")
            out[t, v] = (r / k).astype(np.float32)
    return out


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    q = np.ones(n, dtype=np.float64)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q
    idx = np.flatnonzero(valid)
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    # enforce monotonicity from largest p down
    mon = np.minimum.accumulate(ranked[::-1])[::-1]
    mon = np.clip(mon, 0.0, 1.0)
    q[idx[order]] = mon
    return q


class FactorEvaluator:
    """Fast vectorized evaluator over Beta-uptrend slices, boards, regimes, and IS/Val/OOS eras."""

    def __init__(self, panel_npz, reg_df):
        self.dates = pd.to_datetime(panel_npz["dates"]).values
        self.date_str = np.array([str(pd.Timestamp(d).date()) for d in self.dates])
        self.tickers = panel_npz["tickers"]
        self.board_type = panel_npz["board_type"]
        self.buyable = panel_npz["buyable_T1"]
        self.amt20 = panel_npz["amt20"]
        self.fcap = panel_npz["fcap"]

        # Align regime flags
        self.beta_up = reg_df["beta_uptrend"].fillna(False).values
        self.regime = reg_df["regime_label"].fillna("NonBeta").values
        self.csi300_fwd = {H: reg_df[f"csi300_fwd_{H}"].values.astype(np.float64) for H in (10, 20, 40, 60)}
        self.ret_fwd = {H: panel_npz[f"ret_fwd_{H}"].astype(np.float64) for H in (10, 20, 40, 60)}

        T, N = self.buyable.shape
        self.T, self.N = T, N
        eval_mask_t = (self.date_str >= "2015-01-01") & (self.date_str <= "2026-11-26")
        self.beta_t = np.flatnonzero(eval_mask_t & self.beta_up)
        self.nonbeta_t = np.flatnonzero(eval_mask_t & (~self.beta_up))

        # Era boolean masks over self.beta_t
        ds_b = self.date_str[self.beta_t]
        self.era_idx = {
            "FULL": np.ones(len(self.beta_t), dtype=bool),
            "IS": (ds_b >= "2015-01-01") & (ds_b <= "2021-12-31"),
            "Val": (ds_b >= "2022-01-01") & (ds_b <= "2024-12-31"),
            "OOS": (ds_b >= "2025-01-01") & (ds_b <= "2026-11-26"),
        }
        reg_b = self.regime[self.beta_t]
        self.reg_idx = {
            "Policy": reg_b == "PolicyReversal",
            "SlowBull": reg_b == "SlowBull",
            "Frenzied": reg_b == "FrenziedBull",
        }

        # Universe masks (T, N) for primary and stratified evaluations
        self.pools = {
            "Main_3e8": self.buyable & (self.amt20 >= 3e8),
            "Main_2e8": self.buyable & (self.amt20 >= 2e8),
            "Main_5e8": self.buyable & (self.amt20 >= 5e8),
            "Cap_100e8": self.buyable & (self.fcap >= 100e8) & (self.amt20 >= 2e8),
            "Cap_150e8": self.buyable & (self.fcap >= 150e8) & (self.amt20 >= 2e8),
            "Cap_200e8": self.buyable & (self.fcap >= 200e8) & (self.amt20 >= 3e8),
            "Board_10cm": self.buyable & (self.amt20 >= 3e8) & (self.board_type[None, :] == 0),
            "Board_20cm": self.buyable & (self.amt20 >= 3e8) & (self.board_type[None, :] == 1),
            "Board_20cm_15": self.buyable & (self.amt20 >= 1.5e8) & (self.board_type[None, :] == 1),
            "Board_30cm_05": self.buyable & (self.amt20 >= 0.5e8) & (self.board_type[None, :] == 2),
            "Board_30cm_10": self.buyable & (self.amt20 >= 1.0e8) & (self.board_type[None, :] == 2),
        }

        # Precompute rank-standardized forward returns and valid stock indices for primary pool
        self._precompute_pool_cache()

        # Sampled days (every 5th beta day) for fast cross-factor correlation matrix
        self.corr_days = self.beta_t[::5]

    def _precompute_pool_cache(self):
        self.pool_cache = {}
        for pname, pmask in self.pools.items():
            # Use beta_t days for all beta pools
            days = self.beta_t
            cache_days = []
            for d_pos, t in enumerate(days):
                cols = np.flatnonzero(pmask[t])
                if len(cols) < 12:
                    continue
                h_data = {}
                for H in (10, 20, 40, 60):
                    y = self.ret_fwd[H][t, cols]
                    v = np.isfinite(y)
                    if int(v.sum()) < 12:
                        continue
                    yv = y[v]
                    ry = rankdata(yv, method="average")
                    ry_z = (ry - ry.mean()) / (ry.std() + 1e-12)
                    h_data[H] = (v, yv, ry_z, float(yv.mean()), self.csi300_fwd[H][t])
                if h_data:
                    cache_days.append((d_pos, t, cols, h_data))
            self.pool_cache[pname] = cache_days

        # Also precompute non-beta cache on Main_3e8 for comparison
        nb_cache = []
        pmask = self.pools["Main_3e8"]
        for d_pos, t in enumerate(self.nonbeta_t):
            cols = np.flatnonzero(pmask[t])
            if len(cols) < 15:
                continue
            y20 = self.ret_fwd[20][t, cols]
            v = np.isfinite(y20)
            if int(v.sum()) < 15:
                continue
            yv = y20[v]
            ry = rankdata(yv, method="average")
            ry_z = (ry - ry.mean()) / (ry.std() + 1e-12)
            nb_cache.append((d_pos, t, cols, v, yv, ry_z, float(yv.mean())))
        self.nonbeta_cache_20 = nb_cache


    def evaluate_batch(self, factor_dict, corr_store=None):
        """
        Evaluate a dict of {factor_name: (family, hypothesis_sign, mat_T_N)} across:
        - Main_3e8 (H=10, 20, 40, 60; FULL, IS, Val, OOS; Policy, SlowBull, Frenzied)
        - Boards (10cm, 20cm, 20cm_15, 30cm_05, 30cm_10) at H=20 & H=40
        - Threshold sensitivity (2e8, 5e8, Cap_100/150/200) at H=20
        - Non-Beta comparison at H=20
        Also appends sampled cross-sectional pct-ranks (on corr_days x Main_3e8 union) to corr_store if provided.
        """
        names = list(factor_dict.keys())
        B = len(names)
        mats = [factor_dict[k][2] for k in names]

        # 1. Sampled cross-sectional ranks for correlation clustering (beta_t[::5] on Main_3e8)
        if corr_store is not None:
            for k_idx, name in enumerate(names):
                m = mats[k_idx]
                vec_list = []
                for t in self.corr_days:
                    cols = np.flatnonzero(self.pools["Main_3e8"][t])
                    if len(cols) < 12:
                        continue
                    v = m[t, cols]
                    ok = np.isfinite(v)
                    r = np.full(len(cols), np.nan, dtype=np.float32)
                    if int(ok.sum()) >= 5:
                        r[ok] = (rankdata(v[ok], method="average") / float(ok.sum())).astype(np.float32)
                    vec_list.append(r)
                corr_store[name] = np.concatenate(vec_list)

        # Helper to compute daily RankIC + Top5% excess + Q1..Q5 returns on a given pool & horizon list
        def _eval_pool(pname, horizons, need_q=False):
            cache = self.pool_cache[pname]
            n_d = len(self.beta_t)
            out = {
                H: (
                    np.full((B, n_d), np.nan, dtype=np.float32),
                    np.full((B, n_d), np.nan, dtype=np.float32),
                    np.full((B, n_d), np.nan, dtype=np.float32),
                    np.full((B, n_d, 5), np.nan, dtype=np.float32) if need_q else None,
                )
                for H in horizons
            }

            for d_pos, t, cols, h_data in cache:
                X_full = np.vstack([m[t, cols] for m in mats])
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
                    ic_arr, top5_ex_ew, top5_ex_300, q_ret = out[H]

                    v_key = v.tobytes()
                    if v_key not in rank_memo:
                        # Precompute ranks once for this valid mask v
                        ok_rows = np.flatnonzero(all_ok)
                        na_rows = np.flatnonzero((~all_ok) & (fm.sum(axis=1) >= 12))
                        memo_ok = None
                        memo_na = None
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
                        ics = np.where(vv_ok, (Rc_ok @ ry_z) / (k * np.maximum(Rsd_ok, 1e-12)), np.nan)
                        ic_arr[ok_rows, d_pos] = ics.astype(np.float32)
                        t5_ret = np.where(vv_ok & (t5c_ok > 0), (t5_ok @ yv) / np.maximum(t5c_ok, 1.0), np.nan)
                        top5_ex_ew[ok_rows, d_pos] = (t5_ret - y_mean).astype(np.float32)
                        if np.isfinite(csi_r):
                            top5_ex_300[ok_rows, d_pos] = (t5_ret - csi_r).astype(np.float32)
                        if need_q:
                            q_idx = np.clip((pct_ok * 5.0 - 1e-7).astype(np.int32), 0, 4)
                            for q in range(5):
                                qm = ((q_idx == q) & vv_ok[:, None]).astype(np.float64)
                                qc = qm.sum(axis=1)
                                q_ret[ok_rows, d_pos, q] = np.where(qc > 0, (qm @ yv) / np.maximum(qc, 1.0), np.nan).astype(np.float32)

                    if memo_na is not None:
                        na_rows, fm_na, n_i, Rx_0, Rx_ss, vv_na, pct_na, t5_na, t5c_na = memo_na
                        Y_na = np.where(fm_na, yv[None, :], np.nan)
                        R_y = pd.DataFrame(Y_na).rank(axis=1, method="average").values
                        Ry_0 = np.where(fm_na, R_y - np.nanmean(R_y, axis=1, keepdims=True), 0.0)
                        Ry_ss = np.sum(Ry_0 ** 2, axis=1)
                        vv = vv_na & (Ry_ss > 1e-3)
                        ics_n = np.where(vv, np.sum(Rx_0 * Ry_0, axis=1) / np.maximum(np.sqrt(Rx_ss * Ry_ss), 1e-12), np.nan)
                        ic_arr[na_rows, d_pos] = ics_n.astype(np.float32)
                        y_mean_n = np.sum(np.where(fm_na, yv[None, :], 0.0), axis=1) / n_i
                        t5_ret_n = np.where(vv & (t5c_na > 0), (t5_na @ yv) / np.maximum(t5c_na, 1.0), np.nan)
                        top5_ex_ew[na_rows, d_pos] = (t5_ret_n - y_mean_n).astype(np.float32)
                        if np.isfinite(csi_r):
                            top5_ex_300[na_rows, d_pos] = (t5_ret_n - csi_r).astype(np.float32)
                        if need_q:
                            with np.errstate(invalid="ignore"):
                                q_idx = np.clip((pct_na * 5.0 - 1e-7), 0, 4)
                            for q in range(5):
                                qm = (fm_na & (np.floor(q_idx) == q) & vv[:, None]).astype(np.float64)
                                qc = qm.sum(axis=1)
                                q_ret[na_rows, d_pos, q] = np.where(qc > 0, (qm @ yv) / np.maximum(qc, 1.0), np.nan).astype(np.float32)

            return out

        res_main = _eval_pool("Main_3e8", (10, 20, 40, 60), need_q=True)
        res_10 = _eval_pool("Board_10cm", (20, 40))
        res_20 = _eval_pool("Board_20cm", (20, 40))
        res_20_15 = _eval_pool("Board_20cm_15", (20, 40))
        res_30_05 = _eval_pool("Board_30cm_05", (20, 40))
        res_30_10 = _eval_pool("Board_30cm_10", (20, 40))
        res_amt2 = _eval_pool("Main_2e8", (20,))
        res_amt5 = _eval_pool("Main_5e8", (20,))
        res_c100 = _eval_pool("Cap_100e8", (20,))
        res_c150 = _eval_pool("Cap_150e8", (20,))
        res_c200 = _eval_pool("Cap_200e8", (20,))

        # Non-beta H=20 benchmark
        nb_ic = np.full((B, len(self.nonbeta_t)), np.nan, dtype=np.float32)
        for d_pos, t, cols, v, yv, ry_z, y_mean in self.nonbeta_cache_20:
            cols_v = cols[v]
            k = len(cols_v)
            X = np.vstack([m[t, cols_v] for m in mats])
            fm = np.isfinite(X)
            all_ok = fm.all(axis=1)
            if np.any(all_ok):
                R = rankdata(X[all_ok], method="average", axis=1)
                Rc = R - (k + 1.0) / 2.0
                Rs = np.sqrt(np.mean(Rc ** 2, axis=1)) + 1e-12
                nb_ic[all_ok, d_pos] = ((Rc @ ry_z) / (k * Rs)).astype(np.float32)
            na_rows = np.flatnonzero((~all_ok) & (fm.sum(axis=1) >= 15))
            if len(na_rows) > 0:
                fm_na = fm[na_rows]
                R_na = pd.DataFrame(X[na_rows]).rank(axis=1, method="average").values
                Rx_0 = np.where(fm_na, R_na - np.nanmean(R_na, axis=1, keepdims=True), 0.0)
                Rx_ss = np.sum(Rx_0 ** 2, axis=1)
                R_y = pd.DataFrame(np.where(fm_na, yv[None, :], np.nan)).rank(axis=1, method="average").values
                Ry_0 = np.where(fm_na, R_y - np.nanmean(R_y, axis=1, keepdims=True), 0.0)
                Ry_ss = np.sum(Ry_0 ** 2, axis=1)
                vv = (Rx_ss > 1e-3 * fm_na.sum(axis=1)) & (Ry_ss > 1e-3)
                nb_ic[na_rows, d_pos] = np.where(vv, np.sum(Rx_0 * Ry_0, axis=1) / np.maximum(np.sqrt(Rx_ss * Ry_ss), 1e-12), np.nan).astype(np.float32)

        # Summarize rows
        from scipy.stats import t as student_t
        rows = []

        def _stats(arr_1d):
            v = arr_1d[np.isfinite(arr_1d)]
            n = len(v)
            if n < 5:
                return np.nan, np.nan, np.nan, 1.0, 0
            mu = float(v.mean())
            sd = float(v.std(ddof=1)) if n > 1 else np.nan
            icir = mu / sd if (sd and sd > 1e-12) else np.nan
            tstat = mu / (sd / np.sqrt(n)) if (sd and sd > 1e-12) else np.nan
            pval = float(2.0 * (1.0 - student_t.cdf(abs(tstat), df=max(1, n - 1)))) if np.isfinite(tstat) else 1.0
            return mu, sd, icir, pval, n

        for bi, name in enumerate(names):
            fam, hsign, _ = factor_dict[name]
            rec = {"factor": name, "family": fam, "prior_sign": hsign}
            # Main horizons
            for H in (10, 20, 40, 60):
                ic_a, t5_ew, t5_300, qr = res_main[H]
                for era_k, emask in self.era_idx.items():
                    mu, sd, icir, pval, n = _stats(ic_a[bi, emask])
                    rec[f"H{H}_IC_{era_k}"] = mu
                    rec[f"H{H}_ICIR_{era_k}"] = icir
                    if era_k == "FULL":
                        rec[f"H{H}_tstat"] = mu / (sd / np.sqrt(n)) if (n > 5 and sd and sd > 1e-12) else np.nan
                        rec[f"H{H}_pval"] = pval
                        rec[f"H{H}_n_days"] = n
                        # Q1..Q5 & monotonicity
                        qm = np.nanmean(qr[bi, emask], axis=0)
                        rec[f"H{H}_Q5_Q1"] = float(qm[4] - qm[0]) if np.all(np.isfinite(qm[[0, 4]])) else np.nan
                        if np.all(np.isfinite(qm)):
                            rec[f"H{H}_mono"] = float(np.corrcoef(np.arange(5), rankdata(qm))[0, 1])
                        else:
                            rec[f"H{H}_mono"] = np.nan
                    t5_m = float(np.nanmean(t5_ew[bi, emask])) if np.any(np.isfinite(t5_ew[bi, emask])) else np.nan
                    t5_3m = float(np.nanmean(t5_300[bi, emask])) if np.any(np.isfinite(t5_300[bi, emask])) else np.nan
                    rec[f"H{H}_Top5ExEW_{era_k}"] = t5_m
                    rec[f"H{H}_Top5Ex300_{era_k}"] = t5_3m

                rec[f"H{H}_all3_pos"] = bool(
                    (rec[f"H{H}_IC_IS"] > 0) and (rec[f"H{H}_IC_Val"] > 0) and (rec[f"H{H}_IC_OOS"] > 0)
                )

            # Regimes at H=20 & H=40
            for H in (20, 40):
                ic_a, t5_ew, _, _ = res_main[H]
                for rk, rmask in self.reg_idx.items():
                    mu, _, icir, _, _ = _stats(ic_a[bi, rmask])
                    rec[f"H{H}_IC_{rk}"] = mu
                    rec[f"H{H}_Top5ExEW_{rk}"] = float(np.nanmean(t5_ew[bi, rmask])) if np.any(np.isfinite(t5_ew[bi, rmask])) else np.nan

            # Board stratifications at H=20 & H=40
            for bname, rdict in [("10cm", res_10), ("20cm", res_20), ("20cm15", res_20_15), ("30cm05", res_30_05), ("30cm10", res_30_10)]:
                for H in (20, 40):
                    ic_a, t5_ew, _, _ = rdict[H]
                    mu, _, icir, _, nd = _stats(ic_a[bi])
                    rec[f"H{H}_IC_{bname}"] = mu
                    rec[f"H{H}_ICIR_{bname}"] = icir
                    rec[f"H{H}_Top5ExEW_{bname}"] = float(np.nanmean(t5_ew[bi])) if np.any(np.isfinite(t5_ew[bi])) else np.nan
                    if H == 20:
                        rec[f"ndays_{bname}"] = nd

            # Threshold sensitivity at H=20
            for tname, rdict in [("Amt2e8", res_amt2), ("Amt5e8", res_amt5), ("Cap100", res_c100), ("Cap150", res_c150), ("Cap200", res_c200)]:
                ic_a, t5_ew, _, _ = rdict[20]
                mu, _, _, _, _ = _stats(ic_a[bi])
                rec[f"H20_IC_{tname}"] = mu
                rec[f"H20_Top5ExEW_{tname}"] = float(np.nanmean(t5_ew[bi])) if np.any(np.isfinite(t5_ew[bi])) else np.nan

            # Non-Beta IC at H=20
            nb_mu, _, nb_icir, _, _ = _stats(nb_ic[bi])
            rec["H20_IC_NonBeta"] = nb_mu
            rec["H20_ICIR_NonBeta"] = nb_icir
            rows.append(rec)

        return pd.DataFrame(rows)
