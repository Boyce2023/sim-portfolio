#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_eval_core.py: Fast chunked vectorized RankIC/Top5Ex evaluator + noise/turnover/Classic-16."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import rankdata

CLASSIC16_T0 = [
    ("300308", "中际旭创", "Wave1_光模块", "2025-05-16"),
    ("300502", "新易盛", "Wave1_光模块", "2025-05-08"),
    ("300750", "宁德时代", "Wave1_新能源", "2020-04-17"),
    ("601012", "隆基绿能", "Wave1_光伏", "2020-04-17"),
    ("300394", "天孚通信", "Wave2_光器件", "2025-05-29"),
    ("300570", "太辰光", "Wave2_MPO连接器", "2025-06-04"),
    ("688183", "生益电子", "Wave2_AI_PCB", "2025-05-08"),
    ("002463", "沪电股份", "Wave2_AI_PCB", "2025-06-04"),
    ("002938", "鹏鼎控股", "Wave2_PCB", "2025-06-27"),
    ("002428", "云南锗业", "Wave3_上游锗材料", "2026-03-25"),
    ("603678", "火炬电子", "Wave3_MLCC", "2026-05-22"),
    ("300408", "三环集团", "Wave3_MLCC", "2026-04-14"),
    ("688146", "中船特气", "Wave3_半导体特气", "2026-04-03"),
    ("603186", "华正新材", "Wave3_高频CCL", "2026-04-08"),
    ("603629", "利通电子", "Wave3_算力租赁", "2026-03-11"),
    ("002929", "润建股份", "Wave3_算力租赁", "2026-04-08"),
]

def build_pool_cache(pool_mask: np.ndarray, ret_fwd: dict[int, np.ndarray], csi_fwd: dict[int, np.ndarray],
                     lew_fwd: dict[int, np.ndarray], horizons: tuple[int, ...], t_range: tuple[int, int] | None = None) -> list:
    T_e = pool_mask.shape[0]
    t0, t1 = t_range if t_range is not None else (0, T_e)
    cache = []
    for t in range(t0, t1):
        cols = np.flatnonzero(pool_mask[t])
        if len(cols) < 12: continue
        h_d = {}
        for H in horizons:
            y = ret_fwd[H][t, cols].astype(np.float64)
            v = np.isfinite(y)
            if int(v.sum()) < 12: continue
            yv = y[v]; ry = rankdata(yv, method="average")
            ry -= ry.mean(); nrm = np.linalg.norm(ry)
            if nrm <= 1e-12: continue
            h_d[H] = (v, yv.astype(np.float32), (ry / nrm).astype(np.float32), float(yv.mean()), float(lew_fwd[H][t]), float(csi_fwd[H][t]))
        if h_d:
            cache.append((t, cols, h_d))
    return cache

def _prep_x_stats(Xv: np.ndarray, compute_q5q1: bool):
    """Precompute cross-sectional X ranks & Top5/Q1/Q5 weights ONCE per unique valid-y mask."""
    k_v, B = Xv.shape
    fin = np.isfinite(Xv)
    cnt = fin.sum(axis=0)
    ok_cols = np.flatnonzero(cnt >= 12)
    if len(ok_cols) == 0:
        return None
    rx_all = pd.DataFrame(Xv[:, ok_cols]).rank(method="average").to_numpy(np.float64)
    is_db = (cnt[ok_cols] == k_v)

    db_info = None
    if is_db.any():
        dbo0 = ok_cols[is_db]
        rxc = rx_all[:, is_db] - (k_v + 1.0) / 2.0
        nrm = np.linalg.norm(rxc, axis=0)
        ok_n = nrm > 1e-6
        if ok_n.any():
            dbo = dbo0[ok_n]
            rx_u = rxc[:, ok_n] / nrm[ok_n]
            pct = rx_all[:, is_db][:, ok_n] / float(k_v)
            t5m = pct >= 0.95
            no_t5 = ~t5m.any(axis=0)
            if no_t5.any():
                kt5 = max(1, k_v // 20)
                for ii in np.flatnonzero(no_t5):
                    pcol = pct[:, ii]
                    t5m[:, ii] = pcol >= np.partition(pcol, -kt5)[-kt5]
            t5_w = t5m.astype(np.float64) / np.maximum(t5m.sum(axis=0), 1)[None, :]
            q_info = None
            if compute_q5q1:
                qi = np.clip((pct * 5.0 - 1e-7).astype(np.int32), 0, 4)
                q0, q4 = (qi == 0), (qi == 4)
                c0, c4 = q0.sum(axis=0), q4.sum(axis=0)
                okq = (c0 >= 2) & (c4 >= 2)
                if okq.any():
                    q_info = (dbo[okq], (q4[:, okq] / c4[okq][None, :]) - (q0[:, okq] / c0[okq][None, :]))
            db_info = (dbo, rx_u, t5_w, q_info)

    pb_info = None
    if (~is_db).any():
        pbo0 = ok_cols[~is_db]
        fp0 = fin[:, pbo0]; cp0 = cnt[pbo0].astype(np.float64)
        rx_p0 = rx_all[:, ~is_db]
        rxc0 = np.where(fp0, rx_p0 - ((cp0 + 1.0) / 2.0)[None, :], 0.0)
        nx0 = np.sqrt(np.sum(rxc0 * rxc0, axis=0))
        ok_nx = nx0 > 1e-6
        if ok_nx.any():
            pb1 = pbo0[ok_nx]; fp1 = fp0[:, ok_nx]; cp1 = cp0[ok_nx]
            rx_u_p = rxc0[:, ok_nx] / nx0[ok_nx]
            pct = rx_p0[:, ok_nx] / cp1[None, :]
            t5m = np.where(fp1, pct >= 0.95, False)
            no_t5 = ~t5m.any(axis=0)
            if no_t5.any():
                for ii in np.flatnonzero(no_t5):
                    kc = int(cp1[ii]); kt5 = max(1, kc // 20)
                    pcol = pct[:, ii]; mcol = fp1[:, ii]
                    t5m[:, ii] = mcol & (pcol >= np.partition(pcol[mcol], -kt5)[-kt5])
            t5_w = t5m.astype(np.float64) / np.maximum(t5m.sum(axis=0), 1)[None, :]
            ym_w = fp1.astype(np.float64) / cp1[None, :]
            # Deduplicate missingness patterns across pb1 columns
            umap = {}; u_cols = []; col_to_u = np.empty(len(pb1), dtype=np.int32)
            for j in range(len(pb1)):
                key = fp1[:, j].tobytes()
                uid = umap.get(key)
                if uid is None:
                    uid = len(u_cols); umap[key] = uid; u_cols.append(j)
                col_to_u[j] = uid
            fp_u = fp1[:, u_cols]; cp_u = cp1[u_cols]
            q_info = None
            if compute_q5q1:
                qi = np.where(fp1, np.clip(np.where(fp1, pct * 5.0 - 1e-7, 0.0), 0.0, 4.0).astype(np.int32), -1)
                q0, q4 = (qi == 0), (qi == 4)
                c0, c4 = q0.sum(axis=0), q4.sum(axis=0)
                okq = (c0 >= 2) & (c4 >= 2)
                if okq.any():
                    q_info = (okq, (q4[:, okq] / c4[okq][None, :]) - (q0[:, okq] / c0[okq][None, :]))
            pb_info = (pb1, rx_u_p, t5_w, ym_w, fp_u, cp_u, col_to_u, q_info)
    return db_info, pb_info

def _fast_ry_unit(yv64: np.ndarray, fp_u: np.ndarray, cp_u: np.ndarray):
    """Exact tie-averaged rank of yv64 across unique masks fp_u via cumsum (10x faster than pandas)."""
    y_ord = np.argsort(yv64, kind="mergesort")
    ys = yv64[y_ord]
    inv_y = np.empty_like(y_ord); inv_y[y_ord] = np.arange(len(yv64))
    fp_s = fp_u[y_ord, :]
    cs = np.cumsum(fp_s, axis=0, dtype=np.int32)
    ry_s = cs.astype(np.float64)
    if len(ys) > 1 and np.any(ys[1:] == ys[:-1]):
        diff = np.empty(len(ys), dtype=bool); diff[0] = True; diff[1:] = (ys[1:] != ys[:-1])
        starts = np.flatnonzero(diff); ends = np.concatenate((starts[1:], [len(ys)]))
        for r in np.flatnonzero((ends - starts) > 1):
            s0, e0 = starts[r], ends[r]
            cnt_r = fp_s[s0:e0].sum(axis=0)
            ry_s[s0:e0] = cs[e0 - 1].astype(np.float64) - 0.5 * (cnt_r - 1.0)
    ry_c = np.where(fp_u, ry_s[inv_y] - ((cp_u + 1.0) / 2.0)[None, :], 0.0)
    ny = np.sqrt(np.sum(ry_c * ry_c, axis=0))
    ok_ny = ny > 1e-6
    ry_u = np.where(ok_ny[None, :], ry_c / np.maximum(ny[None, :], 1e-12), 0.0)
    return ry_u, ok_ny

def eval_chunk_on_cache(X_chunk: np.ndarray, cache_chunk: list, horizons: tuple[int, ...],
                        t_offset: int, out_res: dict, b0: int, b1: int, compute_q5q1: bool = False):
    """Evaluate factor batch [b0:b1] over chunk [t_offset, t_offset + len(X_chunk))."""
    for t, cols, h_d in cache_chunk:
        Xs = X_chunk[t - t_offset, cols, :]
        # Group horizons by identical valid-y mask v so Xs is ranked at most ONCE per day in 99% cases
        v_groups = {}
        for H in horizons:
            if H not in h_d: continue
            v = h_d[H][0]
            key = b"ALL" if v.all() else v.tobytes()
            if key not in v_groups: v_groups[key] = (v, [])
            v_groups[key][1].append(H)

        for key, (v, hs_g) in v_groups.items():
            Xv = Xs if key == b"ALL" else Xs[v]
            prep = _prep_x_stats(Xv, compute_q5q1)
            if prep is None: continue
            db_info, pb_info = prep

            for H in hs_g:
                _, yv, ry_u, ym, lew_r, csi_r = h_d[H]
                yv64 = yv.astype(np.float64)
                dH = out_res[H]

                if db_info is not None:
                    dbo, rx_u, t5_w, q_info = db_info
                    gi = b0 + dbo
                    dH["ic"][gi, t] = (ry_u.astype(np.float64) @ rx_u).astype(np.float32)
                    t5r = yv64 @ t5_w
                    dH["t5_ew"][gi, t] = (t5r - ym).astype(np.float32)
                    if np.isfinite(lew_r): dH["t5_lew"][gi, t] = (t5r - lew_r).astype(np.float32)
                    if np.isfinite(csi_r): dH["t5_300"][gi, t] = (t5r - csi_r).astype(np.float32)
                    if compute_q5q1 and q_info is not None:
                        dH["q5_q1"][b0 + q_info[0], t] = (yv64 @ q_info[1]).astype(np.float32)

                if pb_info is not None:
                    pb1, rx_u_p, t5_w, ym_w, fp_u, cp_u, col_to_u, q_info = pb_info
                    ry_unit, ok_ny = _fast_ry_unit(yv64, fp_u, cp_u)
                    ok_p = ok_ny[col_to_u]
                    if ok_p.any():
                        pbo = b0 + pb1[ok_p]
                        dH["ic"][pbo, t] = np.sum(rx_u_p[:, ok_p] * ry_unit[:, col_to_u[ok_p]], axis=0).astype(np.float32)
                        t5r = yv64 @ t5_w[:, ok_p]
                        ym_p = yv64 @ ym_w[:, ok_p]
                        dH["t5_ew"][pbo, t] = (t5r - ym_p).astype(np.float32)
                        if np.isfinite(lew_r): dH["t5_lew"][pbo, t] = (t5r - lew_r).astype(np.float32)
                        if np.isfinite(csi_r): dH["t5_300"][pbo, t] = (t5r - csi_r).astype(np.float32)
                        if compute_q5q1 and q_info is not None:
                            okq, qw = q_info
                            m_q = okq & ok_p
                            if m_q.any():
                                sel_q = np.flatnonzero(m_q)
                                idx_in_q = np.flatnonzero(okq)
                                pos_in_qw = np.searchsorted(idx_in_q, sel_q)
                                dH["q5_q1"][b0 + pb1[sel_q], t] = (yv64 @ qw[:, pos_in_qw]).astype(np.float32)

def summarize_series(ic, t5_ew, t5_lew, t5_300, q5q1, mask, ym_arr, yr_arr, ylist):
    v = ic[mask]; v = v[np.isfinite(v)].astype(np.float64)
    if len(v) < 10:
        return {"IC_mean": np.nan, "IC_std": np.nan, "ICIR": np.nan, "IC_skew": np.nan,
                "Top5ExEW": np.nan, "Top5ExLargeEW": np.nan, "Top5Ex300": np.nan, "Q5_Q1": np.nan,
                "max_consec_neg_mo": np.nan, "pos_mo_pct": np.nan, "worst_yr_IC": np.nan, "worst_yr": "",
                "best_yr_IC": np.nan, "yr_conc": np.nan, "worst_yr_Top5Ex": np.nan, "pos_yrs_IC": 0, "n_yrs": 0, "n_days": len(v)}
    mu, sd = float(v.mean()), float(v.std(ddof=1))
    icir = mu / sd if sd > 1e-12 else np.nan
    skew = float(pd.Series(v).skew())
    t5e = t5_ew[mask]; t5e = t5e[np.isfinite(t5e)].astype(np.float64)
    t5l = t5_lew[mask]; t5l = t5l[np.isfinite(t5l)].astype(np.float64)
    t53 = t5_300[mask]; t53 = t53[np.isfinite(t53)].astype(np.float64)
    qv = q5q1[mask] if q5q1 is not None else np.empty(0); qv = qv[np.isfinite(qv)].astype(np.float64)

    m_ic = pd.DataFrame({"ym": ym_arr[mask], "ic": ic[mask]}).groupby("ym", sort=True)["ic"].mean().dropna()
    mxs = cur = 0
    for val in m_ic.values:
        if val < 0: cur += 1; mxs = max(mxs, cur)
        else: cur = 0
    df_y = pd.DataFrame({"yr": yr_arr[mask], "ic": ic[mask], "t5": t5_ew[mask]})
    yg = df_y.groupby("yr"); yics, yt5s = {}, {}
    for yr in ylist:
        if yr in yg.groups:
            g = yg.get_group(yr); iv = g["ic"].dropna(); tv = g["t5"].dropna()
            if len(iv) >= 10: yics[yr] = float(iv.mean())
            if len(tv) >= 10: yt5s[yr] = float(tv.mean())
    if yics:
        wyr = min(yics, key=yics.get); wyic, byic = yics[wyr], max(yics.values())
        psum = sum(max(0.0, x) for x in yics.values())
        yconc = (max(0.0, byic) / psum) if psum > 1e-6 else np.nan
        pyrs = sum(1 for x in yics.values() if x > 0)
    else:
        wyr, wyic, byic, yconc, pyrs = "", np.nan, np.nan, np.nan, 0
    return {
        "IC_mean": mu, "IC_std": sd, "ICIR": icir, "IC_skew": skew,
        "Top5ExEW": float(t5e.mean()) if len(t5e) else np.nan,
        "Top5ExLargeEW": float(t5l.mean()) if len(t5l) else np.nan,
        "Top5Ex300": float(t53.mean()) if len(t53) else np.nan,
        "Q5_Q1": float(qv.mean()) if len(qv) else np.nan,
        "max_consec_neg_mo": int(mxs), "pos_mo_pct": float((m_ic > 0).mean()) if len(m_ic) else np.nan,
        "worst_yr_IC": wyic, "worst_yr": str(wyr), "best_yr_IC": byic,
        "yr_conc": yconc, "worst_yr_Top5Ex": min(yt5s.values()) if yt5s else np.nan,
        "pos_yrs_IC": int(pyrs), "n_yrs": len(yics), "n_days": len(v),
    }

def single_factor_autocorr_noise(mat: np.ndarray, main_pool: np.ndarray, mask_5y: np.ndarray, mask_15_20: np.ndarray,
                                 cache_beta2040: list, mask_5y_b: np.ndarray, res20_ic, res20_t5, res40_ic, res40_t5) -> dict:
    T_e, N = mat.shape
    ranks = np.full((T_e, N), np.nan, dtype=np.float32)
    top5 = np.zeros((T_e, N), dtype=bool)
    for t in range(T_e):
        cols = np.flatnonzero(main_pool[t])
        if len(cols) < 20: continue
        vals = mat[t, cols]; ok = np.isfinite(vals); k = int(ok.sum())
        if k < 20: continue
        okc = cols[ok]
        pct = (rankdata(vals[ok], method="average") / float(k)).astype(np.float32)
        ranks[t, okc] = pct
        t5 = pct >= 0.95
        if not t5.any():
            kt5 = max(1, k // 20); t5 = pct >= np.partition(pct, -kt5)[-kt5]
        top5[t, okc[t5]] = True

    out = {"cov_pct_5y": float(np.isfinite(ranks[mask_5y]).sum() / max(1, main_pool[mask_5y].sum()))}
    for etag, em in [("5y", mask_5y), ("15_20", mask_15_20)]:
        idx = np.flatnonzero(em)
        if len(idx) < 30: continue
        t0, t1 = int(idx[0]), int(idx[-1])
        for lag in (1, 5, 10, 20):
            cs, ts = [], []
            for t in range(t0, t1 - lag + 1):
                if not em[t]: continue
                r1, r2 = ranks[t], ranks[t + lag]; m = np.isfinite(r1) & np.isfinite(r2)
                if m.sum() >= 20:
                    a, b = r1[m], r2[m]; sa, sb = a.std(), b.std()
                    if sa > 1e-4 and sb > 1e-4: cs.append(float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb)))
                if lag in (1, 5, 20):
                    c1, c2 = int(top5[t].sum()), int(top5[t + lag].sum())
                    if c1 >= 3 and c2 >= 3: ts.append(1.0 - int((top5[t] & top5[t + lag]).sum()) / float(c1))
            out[f"rank_autocorr_{lag}d_{etag}"] = float(np.mean(cs)) if cs else np.nan
            if lag in (1, 5, 20): out[f"top5_turnover_{lag}d_{etag}"] = float(np.mean(ts)) if ts else np.nan
    del top5

    for H, clean_ic, clean_t5 in [(20, res20_ic, res20_t5), (40, res40_ic, res40_t5)]:
        c_ic = float(np.nanmean(clean_ic[mask_5y_b])) if np.any(np.isfinite(clean_ic[mask_5y_b])) else np.nan
        c_t5 = float(np.nanmean(clean_t5[mask_5y_b])) if np.any(np.isfinite(clean_t5[mask_5y_b])) else np.nan
        rng = np.random.default_rng(20261127 + H)
        ict = np.full((5, T_e), np.nan, dtype=np.float32)
        t5t = np.full((5, T_e), np.nan, dtype=np.float32)
        for t, cols, h_d in cache_beta2040:
            if (not mask_5y_b[t]) or (H not in h_d): continue
            pf = ranks[t, cols]; fm = np.isfinite(pf)
            if fm.sum() < 12: continue
            v, yv, ry_u, ym, _, _ = h_d[H]
            m = fm & v; k = int(m.sum())
            if k < 12: continue
            yvf = yv[m[v]] if not v.all() else yv[m]
            if k == len(yv):
                ry_unit = ry_u.astype(np.float64); ym_k = ym
            else:
                ry = rankdata(yvf, method="average"); ry -= ry.mean()
                ry_unit = ry / (np.linalg.norm(ry) + 1e-12); ym_k = float(yvf.mean())
            xf = pf[m, None] + rng.uniform(-0.15, 0.15, size=(k, 5)).astype(np.float32)
            # Vectorized average-rank for 5 continuous draws (rare ties fallback)
            rx = np.argsort(np.argsort(xf, axis=0, kind="quicksort"), axis=0).astype(np.float64) + 1.0
            rxc = rx - (k + 1.0) / 2.0
            nrm = np.linalg.norm(rxc, axis=0)
            ok = nrm > 1e-6
            if ok.any():
                ict[ok, t] = ((rxc[:, ok] / nrm[ok]).T @ ry_unit).astype(np.float32)
            kt5 = max(1, int(np.ceil(k * 0.05)))
            thr = np.partition(xf, -kt5, axis=0)[-kt5, :]
            top_m = xf >= thr[None, :]
            t5t[:, t] = ((top_m.astype(np.float64).T @ yvf.astype(np.float64)) / np.maximum(top_m.sum(axis=0), 1) - ym_k).astype(np.float32)
        n_ic = float(np.nanmean(np.nanmean(ict, axis=0)[mask_5y_b]))
        n_t5 = float(np.nanmean(np.nanmean(t5t, axis=0)[mask_5y_b]))
        out[f"H{H}_n15_IC_5y"] = n_ic; out[f"H{H}_n15_Top5Ex_5y"] = n_t5
        out[f"H{H}_ic_decay_15pct_5y"] = (1.0 - n_ic / c_ic) if (np.isfinite(c_ic) and c_ic > 0.003) else np.nan
        out[f"H{H}_top5_decay_15pct_5y"] = (1.0 - n_t5 / c_t5) if (np.isfinite(c_t5) and c_t5 > 0.0005) else np.nan
    del ranks
    return out

def eval_pools_chunked(fpaths: list[str], pool_masks: dict[str, np.ndarray], pool_horizons: dict[str, tuple[int, ...]],
                       pool_q5q1: dict[str, bool], ret_fwd: dict[int, np.ndarray], csi_fwd: dict[int, np.ndarray],
                       lew_fwd: dict[int, np.ndarray], T_e: int, N: int, chunk_days: int = 125, batch_sz: int = 135,
                       log_prefix: str = "") -> dict:
    """Evaluate multiple pools in time-chunks x large factor batches so each .npy is read minimally and RSS < 1.1GB."""
    import gc, time
    F = len(fpaths)
    res = {}
    for pname, hs in pool_horizons.items():
        ms = ("ic", "t5_ew", "t5_lew", "t5_300", "q5_q1") if pool_q5q1.get(pname, False) else ("ic", "t5_ew", "t5_lew", "t5_300")
        res[pname] = {H: {m: np.full((F, T_e), np.nan, dtype=np.float32) for m in ms} for H in hs}

    t_start = time.time()
    for t0 in range(0, T_e, chunk_days):
        t1 = min(t0 + chunk_days, T_e)
        caches = {pn: build_pool_cache(pm, ret_fwd, csi_fwd, lew_fwd, pool_horizons[pn], (t0, t1))
                  for pn, pm in pool_masks.items()}
        for b0 in range(0, F, batch_sz):
            b1 = min(b0 + batch_sz, F)
            X_c = np.empty((t1 - t0, N, b1 - b0), dtype=np.float32)
            for bi, fp in enumerate(fpaths[b0:b1]):
                mm = np.load(fp, mmap_mode="r")
                X_c[:, :, bi] = mm[t0:t1]
                del mm
            for pn, cc in caches.items():
                eval_chunk_on_cache(X_c, cc, pool_horizons[pn], t0, res[pn], b0, b1, pool_q5q1.get(pn, False))
            del X_c; gc.collect()
        del caches; gc.collect()
        if log_prefix and ((t0 // chunk_days + 1) % 6 == 0 or t1 == T_e):
            print(f"  {log_prefix} chunk {t1}/{T_e} elapsed={time.time()-t_start:.1f}s", flush=True)
    return res
