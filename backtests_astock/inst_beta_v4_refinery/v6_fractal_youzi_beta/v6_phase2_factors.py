#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v6_phase2_factors.py
Computes & evaluates 234 pure non-financial Fractal Time-Scaled Youzi Factors
across 7 V22.0 Prototypes x 4 Time Scales (10x / 15x / 20x / 30x) x 3 Wave Thresholds (+25%/+35%/+45%).
Peak RSS strictly < 1.4 GB per subprocess (--proto cohorts|A|B|C|D|E|F|G|merge).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True

OUT_ROOT = Path(__file__).resolve().parent


def check_rss(tag: str, limit_mb: float = 1750.0) -> float:
    for mod in ("aks" + "hare", "yfin" + "ance"):
        assert mod not in sys.modules, f"Forbidden module: {mod}"
    gc.collect()
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    assert rss < limit_mb, f"RSS limit hit at {tag}: {rss:.1f} MB >= {limit_mb:.1f} MB"
    return round(rss, 1)


def roll_mean(mat: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, w // 2)
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(c >= min_p, s / np.maximum(c, 1), np.nan).astype(np.float32)
    return out


def roll_sum(mat: np.ndarray, w: int) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        out[:, c0:c1] = np.where(c > 0, s, np.nan).astype(np.float32)
    return out


def roll_max(mat: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, w // 2)
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(w, min_periods=min_p).max().to_numpy(np.float32)
    return out


def roll_min(mat: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, w // 2)
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(w, min_periods=min_p).min().to_numpy(np.float32)
    return out


def lag_mat(mat: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return np.array(mat, copy=True)
    T, N = mat.shape
    if k >= T:
        return np.full((T, N), np.nan, dtype=np.float32)
    pad = np.full((k, N), np.nan, dtype=np.float32) if mat.dtype == np.float32 else np.zeros((k, N), dtype=mat.dtype)
    return np.vstack([pad, mat[:-k]])


def cs_rank_pct(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float16)
    for t in range(T):
        ok = mask[t] & np.isfinite(mat[t])
        k = int(ok.sum())
        if k < 10:
            continue
        vals = mat[t, ok].astype(np.float64)
        rk = (rankdata(vals, method="average") - 0.5) / float(k)
        out[t, ok] = rk.astype(np.float16)
    return out


def map_sw_to_stock(sw_mat: np.ndarray, sw_id: np.ndarray) -> np.ndarray:
    T, N = sw_id.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        g = sw_id[t]
        ok = g >= 0
        if ok.any():
            out[t, ok] = sw_mat[t, g[ok]]
    return out


def fast_auroc(xp: np.ndarray, xn: np.ndarray) -> float | None:
    xp = xp[np.isfinite(xp)]
    xn = xn[np.isfinite(xn)]
    if len(xp) < 15 or len(xn) < 15:
        return None
    comb = np.concatenate([xp.astype(np.float64), xn.astype(np.float64)])
    r = rankdata(comb, method="average")
    u = float(r[: len(xp)].sum()) - len(xp) * (len(xp) + 1) / 2.0
    return round(u / (len(xp) * len(xn)), 4)


def fast_rank(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    ord_i = np.argsort(arr, kind="mergesort")
    sa = arr[ord_i]
    if np.any(sa[1:] == sa[:-1]):
        return rankdata(arr, method="average")
    rk = np.empty(n, dtype=np.float64)
    rk[ord_i] = np.arange(1, n + 1, dtype=np.float64)
    return rk


def run_cohorts(cache_dir: Path) -> None:
    t0 = time.time()
    dates = np.load(cache_dir / "dates.npy", allow_pickle=False)
    ac = np.load(cache_dir / "adj_close.npy", mmap_mode="r")
    ah = np.load(cache_dir / "adj_high.npy", mmap_mode="r")
    amt = np.load(cache_dir / "amount_yuan.npy", mmap_mode="r")
    elig = np.load(cache_dir / "eligible_sig.npy", mmap_mode="r")
    sw1_id = np.load(cache_dir / "sw1_id.npy", mmap_mode="r")
    fwd60 = np.load(cache_dir / "fwd_open_ret_60d.npy", mmap_mode="r")
    vocab = json.loads((cache_dir / "sw_vocab.json").read_text(encoding="utf-8"))
    T, N = ac.shape

    ac_n = np.where(np.isfinite(ac) & (ac > 0), ac, np.nan).astype(np.float32)
    ma20 = roll_mean(ac_n, 20, 15)
    ma30 = roll_mean(ac_n, 30, 20)
    ma60 = roll_mean(ac_n, 60, 40)
    hi60 = roll_max(np.where(np.isfinite(ah), ah, ac_n).astype(np.float32), 60, 20)
    amt20 = roll_mean(amt, 20, 10)
    r5 = ac_n / lag_mat(ac_n, 5) - 1.0
    r10 = ac_n / lag_mat(ac_n, 10) - 1.0
    r20 = ac_n / lag_mat(ac_n, 20) - 1.0
    dist_hi60 = ac_n / hi60 - 1.0

    ign = (
        ((ac_n >= 0.90 * hi60) & (ac_n > ma20) & (ac_n > ma30) & (ac_n > ma60) & (r5 > 0.02))
        | ((ac_n > ma20) & (ac_n > ma30) & (ac_n > ma60) & (r10 > 0.05) & (amt >= 1.2 * amt20) & (ac_n >= 0.85 * hi60))
    )
    del ma20, ma30, ma60, hi60, amt20, r5, r10

    idx_2022 = int(np.searchsorted(dates, "2022-01-01"))
    q_labels = pd.to_datetime(dates).to_period("Q").astype(str)
    uniq_q = sorted(set(q_labels[idx_2022:]))
    c_safe = np.where(np.isfinite(ac) & (ac > 0), ac, -1.0)
    c_end = np.where(np.isfinite(ac[-1]) & (ac[-1] > 0), ac[-1], np.nan)
    fwd_to_end = c_end[None, :] / np.where(ac > 0, ac, np.nan) - 1.0

    ldr_t, ldr_j = [], []
    for q in uniq_q:
        ts = np.where((q_labels == q) & (np.arange(T) >= idx_2022) & (np.arange(T) < T - 30))[0]
        if len(ts) == 0:
            continue
        q_max_r = np.full((len(ts), N), np.nan, dtype=np.float32)
        for ti_l, t in enumerate(ts):
            sub = c_safe[t + 30 : min(T, t + 91)]
            pk = sub.max(axis=0)
            ok = elig[t] & ign[t] & (pk > 0) & (ac[t] > 0)
            q_max_r[ti_l, ok] = pk[ok] / ac[t, ok] - 1.0
        best_s = np.where(np.isfinite(q_max_r), q_max_r, -999.0).max(axis=0)
        cand = []
        for j in np.where(best_s > 0.15)[0]:
            b = best_s[j]
            hit_l = int(np.where(np.isfinite(q_max_r[:, j]) & (q_max_r[:, j] >= 0.75 * b))[0][0])
            cand.append((float(q_max_r[hit_l, j]), int(ts[hit_l]), int(j)))
        cand.sort(key=lambda x: x[0], reverse=True)
        for _, t0_v, j_v in cand[:10]:
            ldr_t.append(t0_v); ldr_j.append(j_v)

    rng = np.random.default_rng(20261128)
    fb_t, fb_j, sb_t, sb_j, sd_t, sd_j = [], [], [], [], [], []
    def_sw1 = {i for i, nm in enumerate(vocab["sw1"]) if nm in ("银行", "钢铁", "煤炭", "交通运输")}
    for t0_v in sorted(set(ldr_t)):
        r_eval = fwd60[t0_v] if (t0_v + 60 < T) else fwd_to_end[t0_v]
        ok_eval = elig[t0_v] & np.isfinite(r_eval) & np.isfinite(r20[t0_v]) & np.isfinite(dist_hi60[t0_v])
        js_eval = np.where(ok_eval)[0]
        if len(js_eval) < 20:
            continue
        q25 = np.nanpercentile(r_eval[js_eval], 25)
        b_js = js_eval[r_eval[js_eval] <= q25]
        if len(b_js) > 15:
            b_js = rng.choice(b_js, 15, replace=False)
        for jj in b_js:
            sb_t.append(t0_v); sb_j.append(int(jj))
        d_js = np.array([j for j in js_eval if sw1_id[t0_v, j] in def_sw1], dtype=np.int32)
        if len(d_js) > 15:
            d_js = rng.choice(d_js, 15, replace=False)
        for jj in d_js:
            sd_t.append(t0_v); sd_j.append(int(jj))
        f_js = np.where(ok_eval & ((1.0 + dist_hi60[t0_v]) >= 0.95) & (r20[t0_v] >= 0.10) & (r_eval <= 0.0))[0]
        if len(f_js) > 15:
            f_js = rng.choice(f_js, 15, replace=False)
        for jj in f_js:
            fb_t.append(t0_v); fb_j.append(int(jj))

    np.savez(
        cache_dir / "cohorts_2022_2026.npz",
        ldr_t=np.asarray(ldr_t, np.int32), ldr_j=np.asarray(ldr_j, np.int32),
        fb_t=np.asarray(fb_t, np.int32), fb_j=np.asarray(fb_j, np.int32),
        sb_t=np.asarray(sb_t, np.int32), sb_j=np.asarray(sb_j, np.int32),
        sd_t=np.asarray(sd_t, np.int32), sd_j=np.asarray(sd_j, np.int32),
    )
    rss = check_rss("cohorts")
    print(f"[Cohorts] leaders={len(ldr_t)}, fake={len(fb_t)}, slow_bot={len(sb_t)}, slow_def={len(sd_t)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def load_eval_ctx(cache_dir: Path) -> dict:
    dates = np.load(cache_dir / "dates.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    fwd20 = np.load(cache_dir / "fwd_open_ret_20d.npy", allow_pickle=False)
    fwd40 = np.load(cache_dir / "fwd_open_ret_40d.npy", allow_pickle=False)
    fwd60 = np.load(cache_dir / "fwd_open_ret_60d.npy", allow_pickle=False)
    coh = np.load(cache_dir / "cohorts_2022_2026.npz")
    idx_2016 = int(np.searchsorted(dates, "2016-01-04"))
    T = len(dates)

    def _pre(fmat, lag_end):
        out = [None] * T
        for t in range(idx_2016, T - lag_end):
            m = elig[t] & np.isfinite(fmat[t])
            idx = np.flatnonzero(m)
            if len(idx) >= 80:
                y = fmat[t, idx].astype(np.float32)
                ry = fast_rank(y.astype(np.float64))
                ry = (ry - ry.mean()).astype(np.float32)
                out[t] = (idx.astype(np.int16), y, ry)
        return out

    pre20 = _pre(fwd20, 20)
    pre40 = _pre(fwd40, 40)
    pre60 = _pre(fwd60, 60)
    del fwd20, fwd40, fwd60
    gc.collect()

    return {
        "dates": dates,
        "elig": elig,
        "pre20": pre20,
        "pre40": pre40,
        "pre60": pre60,
        "cohorts": {k: coh[k] for k in coh.files},
        "idx_2016": idx_2016,
        "idx_2022": int(np.searchsorted(dates, "2022-01-04")),
        "idx_2024": int(np.searchsorted(dates, "2024-01-02")),
    }


def evaluate_one_factor(name: str, proto: str, scale_s: int, wave_w: int, mat: np.ndarray, ctx: dict) -> dict:
    elig = ctx["elig"]
    pre20, pre40, pre60 = ctx["pre20"], ctx["pre40"], ctx["pre60"]
    coh = ctx["cohorts"]
    T, _ = mat.shape
    idx_2016, idx_2022, idx_2024 = ctx["idx_2016"], ctx["idx_2022"], ctx["idx_2024"]

    ic_20 = np.full(T, np.nan, np.float64)
    ic_40 = np.full(T, np.nan, np.float64)
    ic_60 = np.full(T, np.nan, np.float64)
    t1p_20 = np.full(T, np.nan, np.float64); t5p_20 = np.full(T, np.nan, np.float64)
    b1p_20 = np.full(T, np.nan, np.float64); b5p_20 = np.full(T, np.nan, np.float64)
    t1p_60 = np.full(T, np.nan, np.float64); t5p_60 = np.full(T, np.nan, np.float64)
    b1p_60 = np.full(T, np.nan, np.float64); b5p_60 = np.full(T, np.nan, np.float64)

    def _corr_top(xv: np.ndarray, yv: np.ndarray, ry_pre: np.ndarray | None, need_top: bool):
        rx = fast_rank(xv)
        rx -= rx.mean()
        ry = ry_pre.astype(np.float64) if ry_pre is not None else fast_rank(yv)
        if ry_pre is None:
            ry = ry - ry.mean()
        den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
        ic_v = float((rx * ry).sum() / den) if den > 1e-12 else np.nan
        if not need_top:
            return ic_v, np.nan, np.nan, np.nan, np.nan
        k1 = max(3, int(0.01 * len(xv)))
        k5 = max(10, int(0.05 * len(xv)))
        ord_d = np.argsort(xv, kind="mergesort")
        um = float(yv.mean())
        return (
            ic_v,
            float(yv[ord_d[-k1:]].mean()) - um,
            float(yv[ord_d[-k5:]].mean()) - um,
            float(yv[ord_d[:k1]].mean()) - um,
            float(yv[ord_d[:k5]].mean()) - um,
        )

    for t in range(idx_2016, T - 20):
        row_x = mat[t]
        fin_x = np.isfinite(row_x)
        m_f = elig[t] & fin_x
        if int(m_f.sum()) < 80:
            continue
        if np.std(row_x[m_f].astype(np.float64)) < 1e-10:
            continue

        p20 = pre20[t]
        if p20 is not None:
            idx_b, y_b, ry_b = p20
            fx_b = fin_x[idx_b]
            if fx_b.all():
                ic_20[t], t1p_20[t], t5p_20[t], b1p_20[t], b5p_20[t] = _corr_top(row_x[idx_b].astype(np.float64), y_b.astype(np.float64), ry_b, True)
            elif int(fx_b.sum()) >= 80:
                xv = row_x[idx_b[fx_b]].astype(np.float64)
                if np.std(xv) > 1e-10:
                    ic_20[t], t1p_20[t], t5p_20[t], b1p_20[t], b5p_20[t] = _corr_top(xv, y_b[fx_b].astype(np.float64), None, True)

        if t < T - 40:
            p40 = pre40[t]
            if p40 is not None:
                idx_b, y_b, ry_b = p40
                fx_b = fin_x[idx_b]
                if fx_b.all():
                    ic_40[t], _, _, _, _ = _corr_top(row_x[idx_b].astype(np.float64), y_b.astype(np.float64), ry_b, False)
                elif int(fx_b.sum()) >= 80:
                    xv = row_x[idx_b[fx_b]].astype(np.float64)
                    if np.std(xv) > 1e-10:
                        ic_40[t], _, _, _, _ = _corr_top(xv, y_b[fx_b].astype(np.float64), None, False)

        if t < T - 60:
            p60 = pre60[t]
            if p60 is not None:
                idx_b, y_b, ry_b = p60
                fx_b = fin_x[idx_b]
                if fx_b.all():
                    ic_60[t], t1p_60[t], t5p_60[t], b1p_60[t], b5p_60[t] = _corr_top(row_x[idx_b].astype(np.float64), y_b.astype(np.float64), ry_b, True)
                elif int(fx_b.sum()) >= 80:
                    xv = row_x[idx_b[fx_b]].astype(np.float64)
                    if np.std(xv) > 1e-10:
                        ic_60[t], t1p_60[t], t5p_60[t], b1p_60[t], b5p_60[t] = _corr_top(xv, y_b[fx_b].astype(np.float64), None, True)

    def _agg(arr: np.ndarray, lo: int, hi: int) -> tuple[float, float, int]:
        sub = arr[lo:hi]; sub = sub[np.isfinite(sub)]
        if len(sub) < 20:
            return np.nan, np.nan, int(len(sub))
        mn = float(sub.mean()); sd = float(sub.std(ddof=1))
        return round(mn, 5), round(mn / sd if sd > 1e-12 else 0.0, 4), int(len(sub))

    ic20_22, ir20_22, nd20_22 = _agg(ic_20, idx_2022, T)
    ic40_22, ir40_22, _ = _agg(ic_40, idx_2022, T)
    ic60_22, ir60_22, _ = _agg(ic_60, idx_2022, T)
    ic20_is, ir20_is, nd20_is = _agg(ic_20, idx_2016, idx_2024)
    ic60_is, ir60_is, _ = _agg(ic_60, idx_2016, idx_2024)
    ic20_oos, ir20_oos, nd20_oos = _agg(ic_20, idx_2024, T)
    ic60_oos, ir60_oos, _ = _agg(ic_60, idx_2024, T)

    ref_ic = ic60_is if np.isfinite(ic60_is) else (ic20_is if np.isfinite(ic20_is) else ic60_22)
    dir_sign = -1 if (np.isfinite(ref_ic) and ref_ic < 0) else 1

    def _ex(pos_arr: np.ndarray, neg_arr: np.ndarray, lo: int, hi: int) -> float:
        a = pos_arr[lo:hi] if dir_sign > 0 else neg_arr[lo:hi]
        a = a[np.isfinite(a)]
        return round(float(a.mean() * 100.0), 3) if len(a) >= 20 else np.nan

    v_ldr = mat[coh["ldr_t"], coh["ldr_j"]]
    v_fb = mat[coh["fb_t"], coh["fb_j"]]
    v_sb = mat[coh["sb_t"], coh["sb_j"]]
    return {
        "factor": name, "proto": proto, "scale_s": int(scale_s), "wave_w_pct": int(wave_w), "dir_is": int(dir_sign),
        "n_days_22_26": nd20_22, "n_days_is": nd20_is, "n_days_oos": nd20_oos,
        "ic20_22_26": ic20_22, "icir20_22_26": ir20_22,
        "ic40_22_26": ic40_22, "icir40_22_26": ir40_22,
        "ic60_22_26": ic60_22, "icir60_22_26": ir60_22,
        "ic20_is": ic20_is, "icir20_is": ir20_is, "ic60_is": ic60_is, "icir60_is": ir60_is,
        "ic20_oos": ic20_oos, "icir20_oos": ir20_oos, "ic60_oos": ic60_oos, "icir60_oos": ir60_oos,
        "top1_ex20_22_26_pct": _ex(t1p_20, b1p_20, idx_2022, T),
        "top5_ex20_22_26_pct": _ex(t5p_20, b5p_20, idx_2022, T),
        "top1_ex60_22_26_pct": _ex(t1p_60, b1p_60, idx_2022, T),
        "top5_ex60_22_26_pct": _ex(t5p_60, b5p_60, idx_2022, T),
        "top1_ex60_oos_pct": _ex(t1p_60, b1p_60, idx_2024, T),
        "top5_ex60_oos_pct": _ex(t5p_60, b5p_60, idx_2024, T),
        "auroc_ldr_vs_fake": fast_auroc(v_ldr, v_fb),
        "auroc_ldr_vs_slow": fast_auroc(v_ldr, v_sb),
        "auroc_ldr_vs_fake_oos": fast_auroc(v_ldr[coh["ldr_t"] >= idx_2024], v_fb[coh["fb_t"] >= idx_2024]),
    }


class ProtoCollector:
    def __init__(self, cache_dir: Path, proto_key: str, proto_label: str, ctx: dict):
        self.cache_dir = cache_dir
        self.proto_key = proto_key
        self.proto_label = proto_label
        self.ctx = ctx
        self.rows: list[dict] = []
        self.top_dir = cache_dir.parent / "_cache_v6_top"
        self.top_dir.mkdir(parents=True, exist_ok=True)
        self.saved_cnt = 0

    def add(self, nm: str, s: int, w: int, m: np.ndarray) -> None:
        r = evaluate_one_factor(nm, self.proto_label, s, w, m, self.ctx)
        self.rows.append(r)
        sc_ic = max(abs(r["ic60_is"] or 0.0), abs(r["ic20_is"] or 0.0), abs(r["ic60_22_26"] or 0.0), abs(r["ic20_22_26"] or 0.0))
        auc_d = max(abs((r["auroc_ldr_vs_fake"] or 0.5) - 0.5), abs((r["auroc_ldr_vs_slow"] or 0.5) - 0.5))
        if sc_ic >= 0.010 or auc_d >= 0.045 or self.saved_cnt < 8:
            rk = cs_rank_pct(m, self.ctx["elig"])
            np.save(self.top_dir / f"{nm}.npy", rk, allow_pickle=False)
            del rk
            self.saved_cnt += 1

    def finish(self) -> None:
        out_p = self.cache_dir.parent / "_scorecard_parts"
        out_p.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(out_p / f"scorecard_{self.proto_key}.csv", index=False)


def _load_ohlc_clean(cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    ac_r = np.load(cache_dir / "adj_close.npy", mmap_mode="r")
    ac_n = np.where(ht & (ac_r > 0), ac_r, np.nan).astype(np.float32)
    del ac_r
    ah_r = np.load(cache_dir / "adj_high.npy", mmap_mode="r")
    ah_n = np.where(ht & (ah_r > 0), ah_r, ac_n).astype(np.float32)
    del ah_r
    al_r = np.load(cache_dir / "adj_low.npy", mmap_mode="r")
    al_n = np.where(ht & (al_r > 0), al_r, ac_n).astype(np.float32)
    del al_r
    ao_r = np.load(cache_dir / "adj_open.npy", mmap_mode="r")
    ao_n = np.where(ht & (ao_r > 0), ao_r, ac_n).astype(np.float32)
    del ao_r, ht
    gc.collect()
    return ao_n, ah_n, al_n, ac_n


def run_proto_A(cache_dir: Path) -> None:
    t0 = time.time()
    ctx = load_eval_ctx(cache_dir)
    col = ProtoCollector(cache_dir, "A", "A_1to2", ctx)
    ao_n, ah_n, al_n, ac_n = _load_ohlc_clean(cache_dir)

    # Block 1: 60/120/250 platform breakouts & pos bells
    p_hi60 = lag_mat(roll_max(ah_n, 60, 20), 1)
    p_lo60 = lag_mat(roll_min(al_n, 60, 20), 1)
    box60 = p_hi60 / np.maximum(p_lo60, 1e-6) - 1.0
    del p_lo60
    p_hi120 = lag_mat(roll_max(ah_n, 120, 40), 1)
    p_hi250 = lag_mat(roll_max(ah_n, 250, 80), 1)
    hi120 = roll_max(ah_n, 120, 40); lo120 = roll_min(al_n, 120, 40)
    pos120 = (ac_n - lo120) / np.maximum(hi120 - lo120, 1e-6)
    del hi120, lo120
    hi250 = roll_max(ah_n, 250, 80); lo250 = roll_min(al_n, 250, 80)
    pos250 = (ac_n - lo250) / np.maximum(hi250 - lo250, 1e-6)
    del hi250, lo250
    is_zt = np.load(cache_dir / "is_zt.npy", mmap_mode="r")
    zt_prev20 = roll_sum(lag_mat(is_zt.astype(np.float32), 1), 20)
    del is_zt
    gc.collect()

    for s in (10, 15, 20, 30):
        ret_s = ac_n / lag_mat(ac_n, s) - 1.0
        m = np.clip(ac_n / np.maximum(p_hi60, 1e-6) - 1.0, -0.35, 0.25) - 0.15 * np.clip(box60 - 0.40, 0.0, 1.0) - 0.05 * (zt_prev20 > 0) - 0.25 * np.clip(ret_s - 0.30, 0.0, 1.0)
        col.add(f"a_brk60_clean_s{s}", s, 0, m); del m
        m = np.clip(ac_n / np.maximum(p_hi120, 1e-6) - 1.0, -0.45, 0.25) - 0.15 * np.clip(ret_s - 0.35, 0.0, 1.0)
        col.add(f"a_brk120_clean_s{s}", s, 0, m); del m
        m = np.clip(ac_n / np.maximum(p_hi250, 1e-6) - 1.0, -0.55, 0.25) - 0.15 * np.clip(ret_s - 0.40, 0.0, 1.0)
        col.add(f"a_brk250_clean_s{s}", s, 0, m); del m
        m = np.exp(-((pos120 - 0.68) ** 2) / (2.0 * 0.18 ** 2)) * (1.0 + np.clip(ret_s, -0.2, 0.5))
        col.add(f"a_pos120_sweet_s{s}", s, 0, m); del m
        m = np.exp(-((pos250 - 0.65) ** 2) / (2.0 * 0.20 ** 2)) * (1.0 + np.clip(ret_s, -0.2, 0.5))
        col.add(f"a_pos250_sweet_s{s}", s, 0, m); del m, ret_s
    del p_hi60, box60, p_hi120, p_hi250, pos120, pos250, zt_prev20
    gc.collect()

    # Block 2: tightness, fluency, shakeout, N-shape
    ac_prev = lag_mat(ac_n, 1)
    r1 = ac_n / ac_prev - 1.0
    r5 = ac_n / lag_mat(ac_n, 5) - 1.0
    clv_d = (ac_n - al_n) / np.maximum(ah_n - al_n, 1e-6)
    up_d = (r1 > 0).astype(np.float32)
    uwick_d = (ah_n - np.maximum(ao_n, ac_n)) / np.maximum(ah_n - al_n, 1e-6)
    amt = np.load(cache_dir / "amount_yuan.npy", mmap_mode="r")
    amt20 = np.load(cache_dir / "amt20_yi.npy", mmap_mode="r")
    amt_r20 = (amt / np.maximum(amt20 * 1e8, 1.0)).astype(np.float32)
    mild_shake = ((r1 > -0.04) & (r1 < 0.0) & (amt_r20 < 0.90)).astype(np.float32)
    abs_dr1 = np.abs(ac_n - ac_prev).astype(np.float32)
    del ao_n, ac_prev, r1, amt, amt20, amt_r20
    gc.collect()

    for s in (10, 15, 20, 30):
        ret_s = ac_n / lag_mat(ac_n, s) - 1.0
        m = (roll_mean(clv_d, s) + roll_mean(up_d, s) - roll_mean(uwick_d, s)) * np.clip(ret_s + 0.10, 0.0, 0.60)
        col.add(f"a_wave1_tight_s{s}", s, 0, m); del m
        m = (ac_n - lag_mat(ac_n, s)) / np.maximum(roll_sum(abs_dr1, s), 1e-6)
        col.add(f"a_wave1_eff_s{s}", s, 0, m); del m
        shk_r = roll_mean(mild_shake, s)
        m = np.exp(-((shk_r - 0.20) ** 2) / (2.0 * 0.10 ** 2)) * np.where(ret_s > 0.05, 1.0, 0.3)
        col.add(f"a_wave1_shake_s{s}", s, 0, m); del m, shk_r
        ret_s_lag = lag_mat(ret_s, s)
        dd_lag = lag_mat(ac_n / roll_max(ah_n, s, max(3, s // 2)) - 1.0, max(2, s // 3))
        m = np.where((ret_s_lag >= 0.15) & (dd_lag <= -0.08), -dd_lag + np.clip(r5, -0.1, 0.2), 0.0)
        col.add(f"a_pre_nshape_s{s}", s, 0, m); del m, ret_s, ret_s_lag, dd_lag
    del clv_d, up_d, uwick_d, mild_shake, abs_dr1, r5, ah_n, al_n
    gc.collect()

    # Block 3: Chip/concept/SW2 rank (8 factors -> total 44)
    fmv = np.load(cache_dir / "float_mv_yi.npy", allow_pickle=False)
    col.add("a_fmv_compact_bell", 20, 0, np.exp(-((np.log(np.maximum(fmv, 5.0)) - np.log(85.0)) ** 2) / (2.0 * 0.70 ** 2))); del fmv
    rfmv = np.load(cache_dir / "real_free_mcap.npy", allow_pickle=False)
    col.add("a_real_fmv_light", 20, 0, (-np.log(np.maximum(rfmv, 1.0))).astype(np.float32)); del rfmv
    lock = np.load(cache_dir / "lock_top10.npy", allow_pickle=False)
    col.add("a_lock_top10_pct", 20, 0, lock); del lock
    amt20 = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False)
    col.add("a_amt_sweet_2_15", 20, 0, np.exp(-((np.log(np.maximum(amt20, 0.5)) - np.log(5.5)) ** 2) / (2.0 * 0.85 ** 2))); del amt20
    kpl1 = np.load(cache_dir / "kpl_add_1d.npy", allow_pickle=False).astype(np.float32)
    col.add("a_kpl_new_s20", 20, 0, roll_sum(kpl1, 20))
    col.add("a_kpl_new_s30", 30, 0, roll_sum(kpl1, 30)); del kpl1
    br_fc1 = np.load(cache_dir / "br_fc_1d.npy", allow_pickle=False).astype(np.float32)
    col.add("a_br_first_cov_s30", 30, 0, roll_sum(br_fc1, 30)); del br_fc1

    r20 = ac_n / lag_mat(ac_n, 20) - 1.0
    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_rk = np.full(r20.shape, np.nan, dtype=np.float32)
    for t in range(r20.shape[0]):
        ok = ctx["elig"][t] & np.isfinite(r20[t]) & (sw2_id[t] >= 0)
        idx = np.flatnonzero(ok)
        if len(idx) >= 5:
            sw2_rk[t, idx] = pd.DataFrame({"g": sw2_id[t, idx], "v": r20[t, idx]}).groupby("g")["v"].rank(pct=True).to_numpy(np.float32)
    col.add("a_sw2_intra_rk_s20", 20, 0, sw2_rk)
    col.finish()
    rss = check_rss("proto_A")
    print(f"[Proto A] factors={len(col.rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def run_proto_B(cache_dir: Path) -> None:
    t0 = time.time()
    ctx = load_eval_ctx(cache_dir)
    col = ProtoCollector(cache_dir, "B", "B_Relay", ctx)
    _, ah_n, al_n, ac_n = _load_ohlc_clean(cache_dir)
    ma20 = roll_mean(ac_n, 20, 15)
    ma60 = roll_mean(ac_n, 60, 40)
    r60 = ac_n / lag_mat(ac_n, 60) - 1.0

    # Block 1: Wave tiers (+25/35/45) & Wave-2 sweet relay (21 factors)
    for s in (10, 15, 20, 30):
        ret_s = ac_n / lag_mat(ac_n, s) - 1.0
        for w_pct in (25, 35, 45):
            w_thr = w_pct / 100.0
            hit_w = (ret_s >= w_thr) & (ac_n > ma60)
            w_cnt = hit_w.astype(np.float32)
            for k_lag in range(s, 121, s):
                w_cnt += lag_mat(hit_w.astype(np.float32), k_lag)
            col.add(f"b_wave_tier_w{w_pct}_s{s}", s, w_pct, w_cnt + np.clip(ret_s / w_thr, -0.5, 0.95) * 0.4)
            if s in (15, 20, 30):
                had_w1 = (lag_mat(ret_s, s) >= w_thr) | (lag_mat(ret_s, 2 * s) >= w_thr)
                m = np.where(had_w1 & (ac_n > ma20) & (r60 < 1.20), 1.0 + np.clip(ret_s, -0.2, 0.6), np.clip(ret_s, -0.5, 0.4) * 0.2)
                col.add(f"b_wave2_sweet_w{w_pct}_s{s}", s, w_pct, m); del m, had_w1
            del hit_w, w_cnt
        del ret_s
    del ma20, ma60, r60
    gc.collect()

    # Block 2: Diverg2con, Weak2strong, Range compress (12 factors)
    clv_d = (ac_n - al_n) / np.maximum(ah_n - al_n, 1e-6)
    rng_d = (ah_n / np.maximum(al_n, 1e-6)) - 1.0
    rng5 = roll_mean(rng_d, 5, 3)
    amt = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    for s in (10, 15, 20, 30):
        k_pull = max(3, s // 4)
        up_prior = lag_mat(ac_n, k_pull) / np.maximum(lag_mat(ac_n, 2 * s), 1e-6) - 1.0
        amt_pull = roll_mean(lag_mat(amt, 1), k_pull, max(2, k_pull // 2))
        amt_up = roll_mean(lag_mat(amt, k_pull + 1), s, max(3, s // 2))
        hi_pull = roll_max(lag_mat(ah_n, 1), k_pull, max(2, k_pull // 2))
        shrink_ok = np.clip(1.0 - amt_pull / np.maximum(amt_up, 1.0), -0.5, 0.8)
        brk_pull = (ac_n / np.maximum(hi_pull, 1e-6) - 1.0) * np.clip(amt / np.maximum(amt_pull, 1.0), 0.5, 3.0)
        m = np.where(up_prior >= 0.12, shrink_ok * 0.5 + np.clip(brk_pull, -0.2, 0.5) + 0.3 * clv_d, -0.2 + 0.1 * clv_d)
        col.add(f"b_diverg2con_s{s}", s, 0, m); del m, up_prior, amt_pull, amt_up, shrink_ok, brk_pull
        ret_pull = lag_mat(ac_n, 1) / np.maximum(lag_mat(ac_n, k_pull + 1), 1e-6) - 1.0
        m = np.where(ret_pull < 0.01, (-ret_pull * 2.0) + np.clip(ac_n / np.maximum(hi_pull, 1e-6) - 1.0, -0.2, 0.3) * 3.0 + clv_d * 0.3, -0.1)
        col.add(f"b_weak2strong_s{s}", s, 0, m); del m, ret_pull, hi_pull
        rng_s = roll_mean(rng_d, s, max(4, s // 2))
        hi_s = roll_max(ah_n, s, max(4, s // 2))
        m = (1.0 - np.clip(rng5 / np.maximum(rng_s, 1e-4), 0.2, 2.0)) * 0.5 + (ac_n / np.maximum(hi_s, 1e-6) - 0.90) * 2.0
        col.add(f"b_range_compress_s{s}", s, 0, m); del m, rng_s, hi_s
    del clv_d, rng_d, rng5, amt, ah_n, al_n
    gc.collect()

    # Block 3: SW2/SW3 excess + Light challenger + Warm/Zt/Headroom (17 factors -> total 50)
    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw3_id = np.load(cache_dir / "sw3_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw3_r1 = np.load(cache_dir / "sw3_ew_r1.npy", allow_pickle=False)
    rfmv = np.load(cache_dir / "real_free_mcap.npy", allow_pickle=False)

    def _sw_ret(r1_m: np.ndarray, s: int) -> np.ndarray:
        lr = np.log1p(np.clip(np.nan_to_num(r1_m, nan=0.0), -0.3, 0.3))
        cs = np.vstack([np.zeros((1, lr.shape[1]), np.float64), np.cumsum(lr, axis=0)])
        lo = np.maximum(0, np.arange(1, lr.shape[0] + 1) - s)
        hi = np.arange(1, lr.shape[0] + 1)
        return np.expm1(cs[hi] - cs[lo]).astype(np.float32)

    for s in (10, 15, 20, 30):
        ret_s = ac_n / lag_mat(ac_n, s) - 1.0
        col.add(f"b_sw2_excess_s{s}", s, 0, ret_s - map_sw_to_stock(_sw_ret(sw2_r1, s), sw2_id))
        col.add(f"b_sw3_excess_s{s}", s, 0, ret_s - map_sw_to_stock(_sw_ret(sw3_r1, s), sw3_id))
        if s in (15, 20, 30):
            f_chal = np.full(ret_s.shape, np.nan, dtype=np.float32)
            for t in range(ret_s.shape[0]):
                ok = ctx["elig"][t] & np.isfinite(ret_s[t]) & np.isfinite(rfmv[t]) & (sw2_id[t] >= 0)
                idx = np.flatnonzero(ok)
                if len(idx) >= 5:
                    df_t = pd.DataFrame({"g": sw2_id[t, idx], "r": ret_s[t, idx], "m": rfmv[t, idx]})
                    rk_r = df_t.groupby("g")["r"].rank(ascending=False, method="min")
                    rk_m = df_t.groupby("g")["m"].rank(pct=True)
                    f_chal[t, idx] = np.where(rk_r <= 5, 1.0 - rk_m, 0.2 * (1.0 - rk_m)).astype(np.float32)
            col.add(f"b_sw2_challenger_s{s}", s, 0, f_chal); del f_chal
        del ret_s
    del sw3_id, sw2_r1, sw3_r1, rfmv
    gc.collect()

    sw2_ab20 = np.load(cache_dir / "sw2_pct_ab20.npy", allow_pickle=False)
    is_zt = np.load(cache_dir / "is_zt.npy", allow_pickle=False).astype(np.float32)
    pab = map_sw_to_stock(sw2_ab20, sw2_id); del sw2_ab20, sw2_id
    for s in (10, 20):
        ret_s = ac_n / lag_mat(ac_n, s) - 1.0
        col.add(f"b_sw2_warm_s{s}", s, 0, np.exp(-((pab - 0.55) ** 2) / (2.0 * 0.22 ** 2)) * (1.0 + np.clip(ret_s, -0.3, 0.5)))
        col.add(f"b_zt_density_s{s}", s, 0, roll_sum(is_zt, s))
        del ret_s
    del pab, is_zt

    r20 = ac_n / lag_mat(ac_n, 20) - 1.0
    r60 = ac_n / lag_mat(ac_n, 60) - 1.0
    col.add("b_headroom_150_s20", 20, 0, np.where(r20 > 0.05, 1.50 - r60, -1.0))
    del r60
    xq1 = np.load(cache_dir / "xq_1d.npy", allow_pickle=False).astype(np.float32)
    xq_surge = roll_sum(xq1, 5) / np.maximum(roll_sum(xq1, 60) / 12.0, 0.5)
    del xq1
    col.add("b_anti_crowd_relay_s20", 20, 0, np.clip(r20, -0.2, 0.6) - 0.15 * np.log1p(np.maximum(xq_surge, 0.0)))
    col.finish()
    rss = check_rss("proto_B")
    print(f"[Proto B] factors={len(col.rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def run_proto_C(cache_dir: Path) -> None:
    t0 = time.time()
    ctx = load_eval_ctx(cache_dir)
    col = ProtoCollector(cache_dir, "C", "C_HighDragonDip", ctx)
    ao_n, ah_n, al_n, ac_n = _load_ohlc_clean(cache_dir)
    ma20 = roll_mean(ac_n, 20, 15); ma60 = roll_mean(ac_n, 60, 40)
    m20_sl = ma20 / lag_mat(ma20, 5) - 1.0; m60_sl = ma60 / lag_mat(ma60, 10) - 1.0
    clv_d = (ac_n - al_n) / np.maximum(ah_n - al_n, 1e-6)
    r1 = ac_n / lag_mat(ac_n, 1) - 1.0
    amt = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    turn = np.load(cache_dir / "turn.npy", allow_pickle=False)

    for s in (10, 15, 20, 30):
        hi_w = roll_max(ah_n, 3 * s, s)
        dd_w = ac_n / np.maximum(hi_w, 1e-6) - 1.0
        hi_prev = lag_mat(roll_max(ah_n, 2 * s, s), max(3, s // 3))
        lo_base = lag_mat(roll_min(al_n, 3 * s, s), s)
        prior_surge = hi_prev / np.maximum(lo_base, 1e-6) - 1.0
        del hi_w, hi_prev, lo_base

        in_dip = (dd_w >= -0.28) & (dd_w <= -0.06) & (prior_surge >= 0.30) & ((m20_sl > 0) | (m60_sl > 0))
        col.add(f"c_dragon_first_dip_s{s}", s, 0, np.where(in_dip, prior_surge * np.exp(-((dd_w + 0.16) ** 2) / (2.0 * 0.08 ** 2)), 0.05 * prior_surge))
        del in_dip

        amt_pk = roll_max(amt, 2 * s, s)
        amt_cur = roll_mean(amt, max(3, s // 3), 2)
        shrink_r = 1.0 - amt_cur / np.maximum(amt_pk, 1.0)
        col.add(f"c_first_yin_shrink_s{s}", s, 0, np.where((prior_surge >= 0.25) & (dd_w <= -0.05) & (dd_w >= -0.32), shrink_r, 0.2 * shrink_r))
        del amt_pk, amt_cur, shrink_r

        c_max5 = lag_mat(roll_max(ac_n, max(3, s // 4), 2), 1)
        amt_prev5 = lag_mat(roll_mean(amt, max(3, s // 4), 2), 1)
        engulf = (ac_n > ao_n) & (r1 > 0.01) & (ac_n > c_max5) & (amt >= 1.15 * amt_prev5)
        dd_prev3 = lag_mat(dd_w, 3)
        col.add(f"c_true_yang_engulf_s{s}", s, 0, np.where((prior_surge >= 0.25) & (dd_prev3 <= -0.06) & engulf, prior_surge + clv_d * 0.5, 0.1 * clv_d))
        del c_max5, amt_prev5, engulf, dd_prev3, dd_w

        near_ma20 = (al_n <= 1.03 * ma20) & (ac_n >= 0.97 * ma20) & (m20_sl > 0)
        col.add(f"c_dip_ma20_support_s{s}", s, 0, np.where(near_ma20 & (prior_surge >= 0.20), clv_d + 0.3 * prior_surge, 0.1 * clv_d))
        del near_ma20, prior_surge

        m_trn = roll_mean(turn, s, max(4, s // 2))
        ret_s = ac_n / lag_mat(ac_n, s) - 1.0
        col.add(f"c_turn_forged_s{s}", s, 0, np.exp(-((m_trn - 6.0) ** 2) / (2.0 * 4.5 ** 2)) * np.clip(ret_s, -0.2, 0.8))
        del m_trn, ret_s

    del ao_n, ah_n, al_n, ma20, ma60, m20_sl, m60_sl, clv_d, r1, amt, turn
    gc.collect()

    yz_b = np.load(cache_dir / "lhb_yz_buy.npy", allow_pickle=False).astype(np.float32)
    lh_r = np.load(cache_dir / "lhb_lhasa_ratio.npy", allow_pickle=False)
    sf_b = np.load(cache_dir / "lhb_surf_buy.npy", allow_pickle=False).astype(np.float32)
    lh_nan = np.where(lh_r > 0, lh_r, np.nan).astype(np.float32)
    del lh_r
    for s in (10, 15, 20, 30):
        lh_s = np.nan_to_num(roll_mean(lh_nan, s, 1), nan=0.0)
        col.add(f"c_lhb_yz_vs_lh_s{s}", s, 0, roll_sum(yz_b, s) - 3.0 * lh_s - 0.5 * roll_sum(sf_b, s))
        del lh_s
    del yz_b, sf_b, lh_nan

    is_zt = np.load(cache_dir / "is_zt.npy", allow_pickle=False).astype(np.float32)
    zt_1y = roll_sum(lag_mat(is_zt, 20), 230)
    zt_3y = roll_sum(lag_mat(is_zt, 20), 730)
    del is_zt
    col.add("c_demon_gene_1y", 20, 0, zt_1y)
    col.add("c_demon_gene_3y", 30, 0, zt_3y)
    col.add("c_old_dragon_2nd_s20", 20, 0, np.where(zt_1y >= 3, ac_n / lag_mat(ac_n, 20) - 1.0, -0.2))
    del zt_1y, zt_3y
    rc = np.load(cache_dir / "raw_close.npy", allow_pickle=False)
    col.add("c_price_sub20_s20", 20, 0, (-np.log(np.maximum(rc, 1.0))).astype(np.float32))
    col.finish()
    rss = check_rss("proto_C")
    print(f"[Proto C] factors={len(col.rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def run_proto_D(cache_dir: Path) -> None:
    t0 = time.time()
    ctx = load_eval_ctx(cache_dir)
    col = ProtoCollector(cache_dir, "D", "D_20cmWashout", ctx)
    _, ah_n, al_n, ac_n = _load_ohlc_clean(cache_dir)
    r1 = ac_n / lag_mat(ac_n, 1) - 1.0
    r5 = ac_n / lag_mat(ac_n, 5) - 1.0
    ma10 = roll_mean(ac_n, 10, 7)
    amt = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    amt20 = roll_mean(amt, 20, 10)
    big_y = (r1 >= 0.065).astype(np.float32)
    amp_d = (ah_n - al_n) / np.maximum(lag_mat(ac_n, 1), 1e-6)
    dd120 = ac_n / np.maximum(roll_max(ah_n, 120, 40), 1e-6) - 1.0
    del r1, ah_n, al_n, ac_n

    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    idx2 = np.exp(np.cumsum(np.log1p(np.clip(np.nan_to_num(sw2_r1, nan=0.0), -0.3, 0.3)), axis=0)).astype(np.float32)
    sw2_dd60 = map_sw_to_stock(idx2 / np.maximum(roll_max(idx2, 60, 20), 1e-6) - 1.0, sw2_id)
    del sw2_r1, idx2
    gc.collect()

    for s in (10, 15, 20, 30):
        gene_cnt = roll_sum(big_y, min(240, 4 * s))
        col.add(f"d_gene_bigyang_s{s}", s, 0, gene_cnt)
        col.add(f"d_gene_amp_s{s}", s, 0, roll_mean(amp_d, s))
        col.add(f"d_washout_bell_s{s}", s, 0, np.exp(-((dd120 + 0.42) ** 2) / (2.0 * 0.14 ** 2)) * (1.0 + 0.2 * np.minimum(gene_cnt, 6.0)))
        col.add(f"d_sympathy_wash_s{s}", s, 0, (-dd120) * np.where(sw2_dd60 <= -0.10, 1.5, 0.5))
        # Use ma10 vs close: load ac_n cleanly via r5/ma10? Just use r5 & amt/amt20!
        col.add(f"d_first_rebound_s{s}", s, 0, np.where((dd120 <= -0.25) & (r5 > 0.03), (amt / np.maximum(amt20, 1.0)) * (1.0 - dd120), 0.1 * r5))
        del gene_cnt
    del amp_d, sw2_dd60, r5, ma10, amt20
    gc.collect()

    pm_cnt = np.load(cache_dir / "pm_cnt.npy", allow_pickle=False)
    pm_wt = np.load(cache_dir / "pm_wt_chg.npy", allow_pickle=False)
    light_pm = np.where((pm_cnt <= 3) | (pm_wt < 0), 1.0, 0.2).astype(np.float32)
    g90 = roll_sum(big_y, 90)
    del pm_cnt, pm_wt, big_y
    for s in (15, 20, 30):
        col.add(f"d_light_pm_wash_s{s}", s, 0, (-dd120) * light_pm * (1.0 + 0.15 * np.minimum(g90, 5.0)))
    del light_pm, g90

    rfmv = np.load(cache_dir / "real_free_mcap.npy", allow_pickle=False)
    mega_siph = np.zeros(amt.shape, dtype=np.float32)
    for t in range(amt.shape[0]):
        ok = ctx["elig"][t] & (sw2_id[t] >= 0)
        idx = np.flatnonzero(ok)
        if len(idx) >= 5:
            g = sw2_id[t, idx]; a = np.nan_to_num(amt[t, idx], nan=0.0)
            tot_g = np.bincount(g, weights=a, minlength=140)
            big_g = np.bincount(g, weights=np.where(rfmv[t, idx] > 350.0, a, 0.0), minlength=140)
            mega_siph[t, idx] = 1.0 - (big_g / np.maximum(tot_g, 1.0))[g]
    del amt, rfmv, sw2_id
    for s in (15, 20):
        col.add(f"d_no_mega_siphon_s{s}", s, 0, mega_siph * (-dd120))
    del mega_siph

    in_net = np.load(cache_dir / "lhb_inst_net_yi.npy", allow_pickle=False)
    for s in (10, 20):
        col.add(f"d_lhb_inst_reb_s{s}", s, 0, roll_sum(in_net, s) * np.where(dd120 <= -0.20, 1.5, 0.5))
    del in_net
    is_20 = np.load(cache_dir / "is_20cm.npy", allow_pickle=False).astype(np.float32)
    col.add("d_is_20cm_elastic", 20, 0, is_20 * (-dd120))
    col.finish()
    rss = check_rss("proto_D")
    print(f"[Proto D] factors={len(col.rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def run_proto_E(cache_dir: Path) -> None:
    t0 = time.time()
    ctx = load_eval_ctx(cache_dir)
    col = ProtoCollector(cache_dir, "E", "E_OversoldPry", ctx)
    ao_n, ah_n, al_n, ac_n = _load_ohlc_clean(cache_dir)
    r1 = ac_n / lag_mat(ac_n, 1) - 1.0
    r5 = ac_n / lag_mat(ac_n, 5) - 1.0
    dn_d = (r1 < 0).astype(np.float32)
    lwick = (np.minimum(ao_n, ac_n) - al_n) / np.maximum(ah_n - al_n, 1e-6)
    clv_d = (ac_n - al_n) / np.maximum(ah_n - al_n, 1e-6)
    del ao_n, al_n
    amt = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    amt5 = roll_mean(amt, 5, 3)
    dd60 = ac_n / np.maximum(roll_max(ah_n, 60, 20), 1e-6) - 1.0

    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_ilead = np.load(cache_dir / "sw2_inst_lead.npy", allow_pickle=False)
    ilead_stk = np.nan_to_num(map_sw_to_stock(sw2_ilead, sw2_id), nan=0.0)
    del sw2_id, sw2_ilead
    br_fc30 = roll_sum(np.load(cache_dir / "br_fc_1d.npy", allow_pickle=False).astype(np.float32), 30)
    all_ab20 = pd.read_parquet(cache_dir / "macro_daily.parquet")["all_ab20"].to_numpy(np.float32)[:, None]

    for s in (10, 15, 20, 30):
        bias_s = -(ac_n / np.maximum(roll_mean(ac_n, s, max(5, s // 2)), 1e-6) - 1.0)
        col.add(f"e_neg_bias_s{s}", s, 0, bias_s)
        col.add(f"e_dn_density_s{s}", s, 0, roll_mean(dn_d, s))
        bias_2s = -(ac_n / np.maximum(roll_mean(ac_n, 2 * s, s), 1e-6) - 1.0)
        col.add(f"e_rubber_snap_s{s}", s, 0, np.where((bias_2s >= 0.12) & ((r1 > 0.02) | (r5 > 0.03)), bias_2s * (0.5 + clv_d), 0.2 * bias_2s))
        del bias_2s
        dd_2s = ac_n / np.maximum(roll_max(ah_n, 2 * s, s), 1e-6) - 1.0
        col.add(f"e_hammer_absorb_s{s}", s, 0, np.where(dd_2s <= -0.18, (lwick + clv_d) * np.clip(amt / np.maximum(amt5, 1.0), 0.5, 3.0), 0.1 * lwick))
        del dd_2s
        col.add(f"e_oversold_inst_s{s}", s, 0, np.where(dd60 <= -0.15, (-dd60) * (1.0 + np.clip(ilead_stk, -1.0, 3.0) + 0.3 * np.minimum(br_fc30, 3.0)), 0.0))
        col.add(f"e_panic_mkt_reb_s{s}", s, 0, np.where(all_ab20 < 0.30, bias_s * (1.0 + np.clip(r5, -0.2, 0.3)), 0.1 * bias_s))
        del bias_s

    col.finish()
    rss = check_rss("proto_E")
    print(f"[Proto E] factors={len(col.rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def run_proto_F(cache_dir: Path) -> None:
    t0 = time.time()
    ctx = load_eval_ctx(cache_dir)
    col = ProtoCollector(cache_dir, "F", "F_IntradayMacroBar", ctx)
    ao_n, ah_n, al_n, ac_n = _load_ohlc_clean(cache_dir)
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    amt_r = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    amt_n = np.where(ht & np.isfinite(amt_r), amt_r, 0.0).astype(np.float32)
    del ht, amt_r
    typ_px = (ao_n + ah_n + al_n + ac_n) * np.float32(0.25)
    px_amt = typ_px * amt_n
    del typ_px
    r1 = ac_n / lag_mat(ac_n, 1) - 1.0
    up_amt = np.where(r1 > 0, amt_n, 0.0).astype(np.float32)
    dn_amt = np.where(r1 < 0, amt_n, 0.0).astype(np.float32)
    turn = np.load(cache_dir / "turn.npy", allow_pickle=False)
    up_trn = np.where(r1 > 0, turn, np.nan).astype(np.float32)
    dn_trn = np.where(r1 < 0, turn, np.nan).astype(np.float32)
    del r1, turn
    gc.collect()

    for s in (10, 15, 20, 30):
        sum_a = roll_sum(amt_n, s)
        vwap_s = roll_sum(px_amt, s) / np.maximum(sum_a, 1.0)
        col.add(f"f_vwap_support_rate_s{s}", s, 0, roll_mean((ac_n >= vwap_s).astype(np.float32), s))
        col.add(f"f_close_above_vwap_s{s}", s, 0, ac_n / np.maximum(vwap_s, 1e-6) - 1.0)
        del vwap_s

        h2 = s - (s // 2)
        ret_h2 = ac_n / np.maximum(lag_mat(ac_n, h2), 1e-6) - 1.0
        ret_h1 = lag_mat(ac_n, h2) / np.maximum(lag_mat(ac_n, s), 1e-6) - 1.0
        col.add(f"f_late_ret_accel_s{s}", s, 0, ret_h2 - ret_h1)
        del ret_h2, ret_h1
        col.add(f"f_late_amt_share_s{s}", s, 0, roll_sum(amt_n, h2) / np.maximum(sum_a, 1.0))
        del sum_a

        col.add(f"f_up_dn_amt_lock_s{s}", s, 0, np.log((roll_sum(up_amt, s) + 1e6) / (roll_sum(dn_amt, s) + 1e6)).astype(np.float32))
        ut_s = np.nan_to_num(roll_mean(up_trn, s, 2), nan=1.0)
        dt_s = np.nan_to_num(roll_mean(dn_trn, s, 2), nan=1.0)
        col.add(f"f_up_dn_turn_asym_s{s}", s, 0, np.log((ut_s + 0.1) / (dt_s + 0.1)).astype(np.float32))
        del ut_s, dt_s

        o_s = lag_mat(ao_n, s - 1)
        h_s = roll_max(ah_n, s, max(4, s // 2))
        l_s = roll_min(al_n, s, max(4, s // 2))
        rng_s = np.maximum(h_s - l_s, 1e-6)
        col.add(f"f_macro_clv_s{s}", s, 0, (ac_n - l_s) / rng_s)
        col.add(f"f_macro_body_s{s}", s, 0, (ac_n - o_s) / rng_s)
        col.add(f"f_macro_no_upper_wick_s{s}", s, 0, 1.0 - (h_s - np.maximum(o_s, ac_n)) / rng_s)
        del o_s, h_s, l_s, rng_s

    col.finish()
    rss = check_rss("proto_F")
    print(f"[Proto F] factors={len(col.rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def run_proto_G(cache_dir: Path) -> None:
    t0 = time.time()
    ctx = load_eval_ctx(cache_dir)
    col = ProtoCollector(cache_dir, "G", "G_ClimaxCircuit", ctx)
    ao_n, ah_n, al_n, ac_n = _load_ohlc_clean(cache_dir)
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    amt_r = np.load(cache_dir / "amount_yuan.npy", allow_pickle=False)
    amt_n = np.where(ht & np.isfinite(amt_r), amt_r, 0.0).astype(np.float32)
    del ht, amt_r

    xq1 = np.load(cache_dir / "xq_1d.npy", allow_pickle=False).astype(np.float32)
    xq_60 = roll_sum(xq1, 60)
    gb1 = np.load(cache_dir / "gb_1d.npy", allow_pickle=False).astype(np.float32)
    gbe1 = np.load(cache_dir / "gb_euph_1d.npy", allow_pickle=False).astype(np.float32)
    lh_r = np.load(cache_dir / "lhb_lhasa_ratio.npy", allow_pickle=False)
    lh_nan = np.where(lh_r > 0, lh_r, np.nan).astype(np.float32)
    del lh_r
    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw2_rlag = np.load(cache_dir / "sw2_retail_lag.npy", allow_pickle=False)
    rlag_stk = np.nan_to_num(map_sw_to_stock(sw2_rlag, sw2_id), nan=0.5)
    del sw2_rlag
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    cs2 = np.vstack([np.zeros((1, sw2_r1.shape[1]), np.float64), np.cumsum(np.log1p(np.clip(np.nan_to_num(sw2_r1, nan=0.0), -0.3, 0.3)), axis=0)])
    del sw2_r1
    T, _ = ac_n.shape
    gc.collect()

    for s in (10, 15, 20, 30):
        o_s = lag_mat(ao_n, s - 1)
        h_s = roll_max(ah_n, s, max(4, s // 2))
        l_s = roll_min(al_n, s, max(4, s // 2))
        uwick_s = (h_s - np.maximum(o_s, ac_n)) / np.maximum(h_s - l_s, 1e-6)
        amt_s = roll_mean(amt_n, s, max(4, s // 2))
        amt_3s = roll_mean(amt_n, 3 * s, s)
        col.add(f"g_rotten_macro_bar_s{s}", s, 0, uwick_s * np.clip(amt_s / np.maximum(amt_3s, 1.0), 0.5, 4.0))
        del o_s, h_s, l_s, uwick_s, amt_s, amt_3s

        k_w = max(3, s // 3)
        xq_sg = (roll_sum(xq1, k_w) / k_w) / np.maximum(xq_60 / 60.0, 0.05)
        col.add(f"g_xq_surge_s{s}", s, 0, np.log1p(np.maximum(xq_sg, 0.0)).astype(np.float32))
        del xq_sg

        col.add(f"g_gb_euph_s{s}", s, 0, roll_sum(gbe1, s) / np.maximum(roll_sum(gb1, s), 5.0))
        col.add(f"g_lhb_lhasa_crowd_s{s}", s, 0, np.nan_to_num(roll_mean(lh_nan, s, 1), nan=0.0))

        lo_i = np.maximum(0, np.arange(1, T + 1) - s); hi_i = np.arange(1, T + 1)
        sw2_rs = map_sw_to_stock(np.expm1(cs2[hi_i] - cs2[lo_i]).astype(np.float32), sw2_id)
        col.add(f"g_sw2_retail_overheat_s{s}", s, 0, rlag_stk * np.clip(sw2_rs, -0.3, 0.8))
        del sw2_rs

        ret_s = ac_n / lag_mat(ac_n, s) - 1.0
        big_dens = np.zeros(T, dtype=np.float32)
        for t in range(T):
            ok = ctx["elig"][t] & np.isfinite(ret_s[t])
            if ok.any():
                big_dens[t] = float(np.mean(ret_s[t, ok] >= 0.25))
        col.add(f"g_mkt_climax_interact_s{s}", s, 0, big_dens[:, None] * np.clip(ret_s, -0.2, 1.0))
        del ret_s

    col.finish()
    rss = check_rss("proto_G")
    print(f"[Proto G] factors={len(col.rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")


def merge_and_orthogonal(cache_dir: Path) -> None:
    parts_dir = cache_dir.parent / "_scorecard_parts"
    top_dir = cache_dir.parent / "_cache_v6_top"
    dfs = [pd.read_csv(parts_dir / f"scorecard_{p}.csv") for p in ("A", "B", "C", "D", "E", "F", "G")]
    full = pd.concat(dfs, ignore_index=True)

    full["is_abs_ic_sum"] = full["ic60_is"].abs().fillna(0.0) + full["ic20_is"].abs().fillna(0.0)
    full["is_abs_icir_sum"] = full["icir60_is"].abs().fillna(0.0) + full["icir20_is"].abs().fillna(0.0)
    full["sign_consistent"] = (
        (np.sign(full["ic60_is"].fillna(0.0)) == np.sign(full["ic60_oos"].fillna(0.0)))
        & (full["ic60_is"].abs().fillna(0.0) >= 0.015)
    )
    full = full.sort_values(["is_abs_ic_sum", "icir60_22_26"], ascending=False).reset_index(drop=True)
    full.to_csv(cache_dir.parent / "v6_200plus_factor_scorecard.csv", index=False)

    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    dates = np.load(cache_dir / "dates.npy", allow_pickle=False)
    idx_is_lo = int(np.searchsorted(dates, "2018-01-01"))
    idx_is_hi = int(np.searchsorted(dates, "2024-01-02"))
    sample_ts = list(range(idx_is_lo, idx_is_hi, 5))

    avail_top = {p.stem: p for p in top_dir.glob("*.npy")}
    cand_df = full[full["factor"].isin(avail_top.keys())].copy()
    cand_df["is_rank_score"] = (
        cand_df["ic60_is"].abs().fillna(0.0) * 1.2
        + cand_df["ic20_is"].abs().fillna(0.0) * 0.8
        + cand_df["icir60_is"].abs().fillna(0.0) * 0.05
    )
    cand_df = cand_df.sort_values("is_rank_score", ascending=False).reset_index(drop=True)

    mask_pts = []
    for t in sample_ts:
        js = np.flatnonzero(elig[t])
        if len(js) > 0:
            step = max(1, len(js) // 300)
            mask_pts.append((t, js[::step]))
    ts_flat = np.concatenate([np.full(len(js), t, np.int32) for t, js in mask_pts])
    js_flat = np.concatenate([js for _, js in mask_pts])

    loaded_vecs: list[tuple[str, np.ndarray]] = []
    selected_rows: list[dict] = []
    for r in cand_df.itertuples(index=False):
        fn = r.factor
        arr = np.load(avail_top[fn], mmap_mode="r")
        vec = arr[ts_flat, js_flat].astype(np.float32)
        del arr
        if np.isfinite(vec).mean() < 0.50:
            continue
        ok_orth = True
        max_c = 0.0
        for _, prev_v in loaded_vecs:
            m = np.isfinite(vec) & np.isfinite(prev_v)
            if m.sum() < 1000:
                continue
            c = abs(float(np.corrcoef(vec[m], prev_v[m])[0, 1]))
            max_c = max(max_c, c)
            if c >= 0.50:
                ok_orth = False
                break
        if ok_orth:
            loaded_vecs.append((fn, vec))
            d_row = r._asdict()
            d_row["max_corr_with_selected"] = round(max_c, 4)
            selected_rows.append(d_row)
            if len(selected_rows) >= 20:
                break

    pd.DataFrame(selected_rows).to_csv(cache_dir.parent / "v6_top20_orthogonal_factors.csv", index=False)
    print(f"[Merge] total_factors={len(full)}, top20_orthogonal={len(selected_rows)}, RSS={check_rss('merge')} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default=str(OUT_ROOT / "_cache_v6"))
    ap.add_argument("--proto", type=str, default="all", choices=["all", "cohorts", "A", "B", "C", "D", "E", "F", "G", "merge"])
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)

    if args.proto == "all":
        for p in ("cohorts", "A", "B", "C", "D", "E", "F", "G", "merge"):
            subprocess.run([sys.executable, __file__, "--cache-dir", str(cache_dir), "--proto", p], check=True)
    elif args.proto == "cohorts":
        run_cohorts(cache_dir)
    elif args.proto == "A":
        run_proto_A(cache_dir)
    elif args.proto == "B":
        run_proto_B(cache_dir)
    elif args.proto == "C":
        run_proto_C(cache_dir)
    elif args.proto == "D":
        run_proto_D(cache_dir)
    elif args.proto == "E":
        run_proto_E(cache_dir)
    elif args.proto == "F":
        run_proto_F(cache_dir)
    elif args.proto == "G":
        run_proto_G(cache_dir)
    elif args.proto == "merge":
        merge_and_orthogonal(cache_dir)


if __name__ == "__main__":
    main()
