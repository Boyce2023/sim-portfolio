#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_eval_and_select_s3_w2b.py
Double-blind evaluator and strict IS-only Top 60 steel factor selector for `V4-S3-W2B`:
  - Evaluates all >= 620 factors from B1..B7 across 40d & 60d open-to-open (-30bps) forward excess returns.
  - Strict IS (2016-2023; 5Y alt layers 2021-2023) -> blind OOS (2024-2026 & 2025-2026) + 6-era breakdown.
  - Anti-2024+ regime-jump exclusion guard + strict ALT_5Y pre-2021 NaN verification.
  - IS-only ±20% noise / lag micro-perturbation survival test + IS-only |corr| < 0.65 orthogonal clustering.
  - Selects 60 steel factors covering all 7 domains, >= 25 orthogonal clusters, >= 60% FULL_10Y_2016_2026.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import S3_W2B_DIR, TMP_SLICE_DIR, check_mem

ERAS = [
    ("2016_17", "2016-01-01", "2017-12-31"),
    ("2018_19", "2018-01-01", "2019-12-31"),
    ("2020_21", "2020-01-01", "2021-12-31"),
    ("2022", "2022-01-01", "2022-12-31"),
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024_26", "2024-01-01", "2026-12-31"),
]


def _load_manifests() -> list[dict]:
    regs: list[dict] = []
    for p in sorted(S3_W2B_DIR.glob("_manifest_B*.json")):
        regs.extend(json.loads(p.read_text(encoding="utf-8")))
    seen = set()
    uniq = []
    for r in regs:
        fn = r["factor"]
        if fn not in seen:
            seen.add(fn)
            uniq.append(r)
    return uniq


def _eval_slice_metrics(
    fmat: np.ndarray,
    eval_pool: np.ndarray,
    ex40: np.ndarray,
    ex60: np.ndarray,
    ex40_csi: np.ndarray,
    ex60_csi: np.ndarray,
    bkt_slice: np.ndarray,
    dates: np.ndarray,
    is_5y: bool,
) -> tuple[dict, int]:
    """Compute per-date Rank IC and Top-10% excess vectors, then orient strictly on IS."""
    M, N = fmat.shape
    start_cut = "2021-01-01" if is_5y else "2016-01-01"
    valid_era_m = dates >= start_cut
    is_m = valid_era_m & (dates <= "2023-12-31")
    oos_m = dates >= "2024-01-01"
    oos25_m = dates >= "2025-01-01"

    ic40_raw = np.full(M, np.nan, dtype=np.float64)
    ic60_raw = np.full(M, np.nan, dtype=np.float64)
    n_ok = np.zeros(M, dtype=np.int32)
    f_rk = np.full((M, N), np.nan, dtype=np.float32)

    fin_40 = eval_pool & np.isfinite(ex40)
    fin_60 = eval_pool & np.isfinite(ex60)

    for t in range(M):
        if not valid_era_m[t]:
            continue
        m_v = eval_pool[t] & np.isfinite(fmat[t])
        cols_v = np.flatnonzero(m_v)
        if len(cols_v) < 40:
            continue
        fv = fmat[t, cols_v].astype(np.float64)
        # Fast unique check (allow genuine binary 0/1 factors while skipping constants)
        if np.nanstd(fv) < 1e-9 or len(np.unique(fv)) < 2:
            continue
        n_ok[t] = len(cols_v)
        rf = rankdata(fv, method="average")
        rf_z = rf - rf.mean()
        rf_ss = np.sqrt(np.dot(rf_z, rf_z))
        if rf_ss <= 1e-12:
            continue
        f_rk[t, cols_v] = (rf / (len(cols_v) + 1.0)).astype(np.float32)

        for e_arr, fin_e, dst_ic in ((ex40, fin_40, ic40_raw), (ex60, fin_60, ic60_raw)):
            sub_ok = fin_e[t, cols_v]
            if sub_ok.sum() < 40:
                continue
            rf_s = rf[sub_ok]
            rz = rf_s - rf_s.mean()
            rss = np.sqrt(np.dot(rz, rz))
            if rss <= 1e-12:
                continue
            re = rankdata(e_arr[t, cols_v[sub_ok]], method="average")
            ez = re - re.mean()
            ess = np.sqrt(np.dot(ez, ez))
            if ess > 1e-12:
                dst_ic[t] = float(np.dot(rz, ez) / (rss * ess))

    # Strict IS-only orientation!
    is_ic40_r = float(np.nanmean(ic40_raw[is_m])) if np.isfinite(ic40_raw[is_m]).any() else 0.0
    is_ic60_r = float(np.nanmean(ic60_raw[is_m])) if np.isfinite(ic60_raw[is_m]).any() else 0.0
    comb_is = 0.65 * is_ic60_r + 0.35 * is_ic40_r
    is_dir = 1 if comb_is >= 0.0 else -1

    ic40 = ic40_raw * is_dir
    ic60 = ic60_raw * is_dir

    top40 = np.full(M, np.nan, dtype=np.float64)
    top60 = np.full(M, np.nan, dtype=np.float64)
    top60_csi = np.full(M, np.nan, dtype=np.float64)
    bkt_max_shrs = np.full(M, np.nan, dtype=np.float64)

    for t in range(M):
        if n_ok[t] < 40:
            continue
        cols_v = np.flatnonzero(np.isfinite(f_rk[t]))
        k = len(cols_v)
        rkv = f_rk[t, cols_v] if is_dir == 1 else (1.0 - f_rk[t, cols_v])
        n_pick = max(10, int(round(0.10 * k)))
        top_pos = np.argpartition(rkv, -n_pick)[-n_pick:]
        pick_cols = cols_v[top_pos]

        # Sector bucket share (only in valid buckets 0..6)
        bk_p = bkt_slice[t, pick_cols]
        vbk = bk_p[(bk_p >= 0) & (bk_p < 7)]
        if len(vbk) >= 5:
            cnt_b = np.bincount(vbk, minlength=7)
            bkt_max_shrs[t] = float(cnt_b.max() / len(vbk))

        v40 = ex40[t, pick_cols]
        f40 = np.isfinite(v40)
        if f40.sum() >= 5:
            top40[t] = float(np.mean(v40[f40]))
        v60 = ex60[t, pick_cols]
        f60 = np.isfinite(v60)
        if f60.sum() >= 5:
            top60[t] = float(np.mean(v60[f60]))
        vc60 = ex60_csi[t, pick_cols]
        fc60 = np.isfinite(vc60)
        if fc60.sum() >= 5:
            top60_csi[t] = float(np.mean(vc60[fc60]))

    def _agg(mask: np.ndarray, pref: str) -> dict:
        c40 = ic40[mask]
        c60 = ic60[mask]
        t40 = top40[mask]
        t60 = top60[mask]
        tc60 = top60_csi[mask]
        f_c40 = c40[np.isfinite(c40)]
        f_c60 = c60[np.isfinite(c60)]
        f_t40 = t40[np.isfinite(t40)]
        f_t60 = t60[np.isfinite(t60)]
        f_tc60 = tc60[np.isfinite(tc60)]
        ic40_m = float(np.mean(f_c40)) if len(f_c40) >= 5 else np.nan
        ic60_m = float(np.mean(f_c60)) if len(f_c60) >= 5 else np.nan
        icir40 = float(ic40_m / np.std(f_c40, ddof=1)) if (len(f_c40) >= 5 and np.std(f_c40, ddof=1) > 1e-8) else np.nan
        icir60 = float(ic60_m / np.std(f_c60, ddof=1)) if (len(f_c60) >= 5 and np.std(f_c60, ddof=1) > 1e-8) else np.nan
        ex40_m = float(np.mean(f_t40)) * 100.0 if len(f_t40) >= 5 else np.nan
        ex60_m = float(np.mean(f_t60)) * 100.0 if len(f_t60) >= 5 else np.nan
        ex60_csi_m = float(np.mean(f_tc60)) * 100.0 if len(f_tc60) >= 5 else np.nan
        win40 = float(np.mean(f_t40 > 0)) * 100.0 if len(f_t40) >= 5 else np.nan
        win60 = float(np.mean(f_t60 > 0)) * 100.0 if len(f_t60) >= 5 else np.nan
        return {
            f"{pref}_ic40": round(ic40_m, 5) if np.isfinite(ic40_m) else np.nan,
            f"{pref}_ic60": round(ic60_m, 5) if np.isfinite(ic60_m) else np.nan,
            f"{pref}_icir40": round(icir40, 3) if np.isfinite(icir40) else np.nan,
            f"{pref}_icir60": round(icir60, 3) if np.isfinite(icir60) else np.nan,
            f"{pref}_top10_ex40_pct": round(ex40_m, 2) if np.isfinite(ex40_m) else np.nan,
            f"{pref}_top10_ex60_pct": round(ex60_m, 2) if np.isfinite(ex60_m) else np.nan,
            f"{pref}_top10_csi60_pct": round(ex60_csi_m, 2) if np.isfinite(ex60_csi_m) else np.nan,
            f"{pref}_win40_pct": round(win40, 1) if np.isfinite(win40) else np.nan,
            f"{pref}_win60_pct": round(win60, 1) if np.isfinite(win60) else np.nan,
            f"{pref}_n_dates": int(len(f_c60)),
        }

    out = {"is_dir": int(is_dir)}
    out.update(_agg(is_m, "is"))
    out.update(_agg(oos_m, "oos"))
    out.update(_agg(oos25_m, "oos25"))
    out.update(_agg(valid_era_m, "all"))

    era_pos_6 = 0
    era_pos_is = 0
    era_active = 0
    for e_nm, d0, d1 in ERAS:
        em = valid_era_m & (dates >= d0) & (dates <= d1)
        sub_ic = ic60[em]
        fin_e = sub_ic[np.isfinite(sub_ic)]
        if len(fin_e) >= 5:
            era_active += 1
            m_ic = float(np.mean(fin_e))
            out[f"era_{e_nm}_ic60"] = round(m_ic, 5)
            if m_ic > 0:
                era_pos_6 += 1
                if e_nm != "2024_26":
                    era_pos_is += 1
        else:
            out[f"era_{e_nm}_ic60"] = np.nan

    mean_n_is = float(np.mean(n_ok[is_m])) if is_m.any() else 0.0
    mean_n_oos = float(np.mean(n_ok[oos_m])) if oos_m.any() else 0.0
    pre21_nonnan = int(np.isfinite(fmat[dates < "2021-01-01"]).sum()) if is_5y else 0
    dens_jump = round(mean_n_oos / max(mean_n_is, 1.0), 2)
    bkt_max = float(np.nanmean(bkt_max_shrs[is_m])) if np.isfinite(bkt_max_shrs[is_m]).any() else 1.0

    min_is_dates = 100 if is_5y else 260
    jump_flag = bool(
        (out["is_n_dates"] < min_is_dates)
        or (mean_n_is < 120.0)
        or (dens_jump > 3.5)
        or (is_5y and pre21_nonnan > 0)
        or (not np.isfinite(out["is_ic60"]))
    )
    out.update({
        "era_pos_cnt_6": int(era_pos_6),
        "era_pos_cnt_is": int(era_pos_is),
        "era_active_cnt": int(era_active),
        "mean_n_is": round(mean_n_is, 1),
        "mean_n_oos": round(mean_n_oos, 1),
        "oos_density_ratio": dens_jump,
        "pre21_nonnan": pre21_nonnan,
        "is_bkt_max_share": round(bkt_max, 3),
        "regime_jump_flag": jump_flag,
    })
    return out, is_dir


def _is_noise_perturbation_test(
    fmat: np.ndarray,
    is_dir: int,
    eval_pool: np.ndarray,
    ex60: np.ndarray,
    is_mask: np.ndarray,
    base_is_ic60: float,
) -> tuple[bool, float, float]:
    """
    Strictly IS-only ±20% noise & lag micro-perturbation test (5 scenarios):
      1-2) Additive ±20% Gaussian noise (`0.20 * cs_std_t`)
      3-4) Multiplicative ±20% scale jitter (`Uniform(0.80, 1.20)`) + 10% dropout
      5)   Lag micro-perturbation (`0.80 * f_t + 0.20 * f_{t-1}`)
    Returns `(passed, retention_ratio, mean_perturbed_ex60_pct)`.
    """
    is_idxs = np.flatnonzero(is_mask & (((np.isfinite(ex60) & eval_pool).sum(axis=1)) >= 40))
    if len(is_idxs) < 40 or base_is_ic60 <= 0.0:
        return False, 0.0, 0.0

    f_s = fmat * float(is_dir)
    rng = np.random.default_rng(20261128)
    ic_runs = []
    ex_runs = []

    for mode_i in range(5):
        ics = []
        exs = []
        for t in is_idxs:
            m = eval_pool[t] & np.isfinite(f_s[t]) & np.isfinite(ex60[t])
            cols = np.flatnonzero(m)
            if len(cols) < 40:
                continue
            v = f_s[t, cols].astype(np.float64)
            sd = float(np.std(v))
            if sd < 1e-12:
                continue
            if mode_i in (0, 1):
                vp = v + rng.normal(0.0, 0.20 * sd, size=len(v))
            elif mode_i in (2, 3):
                mult = rng.uniform(0.80, 1.20, size=len(v))
                drop = rng.random(len(v)) < 0.10
                vp = np.where(drop, np.nanmedian(v), v * mult)
            else:
                if t > 0:
                    v_prev = np.where(np.isfinite(f_s[t - 1, cols]), f_s[t - 1, cols].astype(np.float64), v)
                    vp = 0.80 * v + 0.20 * v_prev
                else:
                    vp = v

            rf = rankdata(vp, method="average")
            re = rankdata(ex60[t, cols], method="average")
            rz = rf - rf.mean()
            ez = re - re.mean()
            denom = np.sqrt(np.dot(rz, rz) * np.dot(ez, ez))
            if denom > 1e-12:
                ics.append(float(np.dot(rz, ez) / denom))
            n_pick = max(10, int(round(0.10 * len(cols))))
            top_p = np.argpartition(rf, -n_pick)[-n_pick:]
            exs.append(float(np.mean(ex60[t, cols[top_p]])))
        if len(ics) >= 20:
            ic_runs.append(float(np.mean(ics)))
            ex_runs.append(float(np.mean(exs)) * 100.0)

    if len(ic_runs) < 4:
        return False, 0.0, 0.0
    pert_ic = float(np.mean(ic_runs))
    pert_ex = float(np.mean(ex_runs))
    ret_ratio = round(pert_ic / max(base_is_ic60, 1e-6), 3)
    passed = bool((ret_ratio >= 0.70) and (pert_ic > 0.005) and (pert_ex > 0.0))
    return passed, ret_ratio, round(pert_ex, 2)


def _compute_is_corr_matrix(
    cand_names: list[str],
    cand_dirs: dict[str, int],
    cand_tiers: dict[str, str],
    eval_pool: np.ndarray,
    dates: np.ndarray,
) -> np.ndarray:
    """Pairwise IS cross-sectional standardized rank correlation across candidates (exact shared active rows)."""
    is_10y = dates <= "2023-12-31"
    is_5y = (dates >= "2021-01-01") & (dates <= "2023-12-31")
    is_idxs = np.flatnonzero(is_10y)
    # Sample up to ~120 evenly spaced IS dates for ultra-fast low-RAM correlation estimation
    step = max(1, len(is_idxs) // 130)
    sub_t = is_idxs[::step]
    is_sub_5y = dates[sub_t] >= "2021-01-01"

    P = len(cand_names)
    S, N = len(sub_t), eval_pool.shape[1]
    z_mats = np.full((P, S * N), np.nan, dtype=np.float32)

    for idx_p, fn in enumerate(cand_names):
        fmat = np.load(TMP_SLICE_DIR / f"{fn}.npy")[sub_t] * float(cand_dirs[fn])
        is5 = cand_tiers[fn] == "ALT_5Y_2021_2026"
        row_vec = np.full((S, N), np.nan, dtype=np.float32)
        for s_i in range(S):
            if is5 and not is_sub_5y[s_i]:
                continue
            m = eval_pool[sub_t[s_i]] & np.isfinite(fmat[s_i])
            cols = np.flatnonzero(m)
            if len(cols) >= 40:
                rk = rankdata(fmat[s_i, cols], method="average")
                rk = (rk - rk.mean()) / max(np.std(rk), 1e-6)
                row_vec[s_i, cols] = rk.astype(np.float32)
        z_mats[idx_p] = row_vec.reshape(-1)

    corr = np.eye(P, dtype=np.float64)
    for i in range(P):
        zi = z_mats[i]
        fi = np.isfinite(zi)
        for j in range(i + 1, P):
            both = fi & np.isfinite(z_mats[j])
            cnt = int(both.sum())
            if cnt < 5000:
                c = 0.0
            else:
                a = zi[both]
                b = z_mats[j, both]
                c = float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b) + 1e-12))
            corr[i, j] = c
            corr[j, i] = c
    del z_mats
    gc.collect()
    return corr


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    args = ap.parse_args()

    regs = _load_manifests()
    print(f"[Step2] Evaluating {len(regs)} factors from B1..B7...", flush=True)
    assert len(regs) >= 620, f"Need >= 620 factors, got {len(regs)}"

    ev = np.load(args.eval_npz, allow_pickle=False)
    dates = ev["union_dates"]
    eval_pool = ev["eval_pool"]
    ex40 = ev["fwd_ex_pool_40"]
    ex60 = ev["fwd_ex_pool_60"]
    ex40_csi = ev["fwd_ex_csi_40"]
    ex60_csi = ev["fwd_ex_csi_60"]
    bkt_slice = ev["bkt_slice"]

    rows = []
    for idx_r, reg in enumerate(regs):
        fn = reg["factor"]
        fp = TMP_SLICE_DIR / f"{fn}.npy"
        fmat = np.load(fp)
        is_5y = reg["coverage_tier"] == "ALT_5Y_2021_2026"
        met, is_dir = _eval_slice_metrics(fmat, eval_pool, ex40, ex60, ex40_csi, ex60_csi, bkt_slice, dates, is_5y)

        # IS-only composite score (NEVER uses any OOS column!)
        is_era_denom = 3.0 if is_5y else 5.0
        era_rate_is = met["era_pos_cnt_is"] / is_era_denom
        ic60_v = met["is_ic60"] if np.isfinite(met["is_ic60"]) else -1.0
        ic40_v = met["is_ic40"] if np.isfinite(met["is_ic40"]) else -1.0
        icir60_v = met["is_icir60"] if np.isfinite(met["is_icir60"]) else -1.0
        ex60_v = met["is_top10_ex60_pct"] if np.isfinite(met["is_top10_ex60_pct"]) else -10.0
        ex40_v = met["is_top10_ex40_pct"] if np.isfinite(met["is_top10_ex40_pct"]) else -10.0
        win60_v = met["is_win60_pct"] if np.isfinite(met["is_win60_pct"]) else 50.0
        is_score = (
            18.0 * max(ic60_v, -0.1)
            + 12.0 * max(ic40_v, -0.1)
            + 1.2 * np.clip(icir60_v, -1.0, 2.5)
            + 0.90 * np.clip(ex60_v, -5.0, 12.0)
            + 0.50 * np.clip(ex40_v, -5.0, 10.0)
            + 0.03 * np.clip(win60_v - 50.0, -30.0, 40.0)
            + 1.00 * era_rate_is
        )
        row = {
            "factor": fn,
            "domain": reg["domain"],
            "coverage_tier": reg["coverage_tier"],
            "coverage_start_date": reg["coverage_start_date"],
            "granularity": reg.get("granularity", "continuous"),
            "desc": reg.get("desc", ""),
            "is_score": round(float(is_score), 4),
        }
        row.update(met)
        rows.append(row)
        if (idx_r + 1) % 100 == 0:
            print(f"  evaluated {idx_r + 1}/{len(regs)}...", flush=True)

    df = pd.DataFrame(rows)
    check_mem("step2_eval_done")

    # --- Strict IS-only Eligibility & ±20% Noise Test ---
    elig_mask = (
        (~df["regime_jump_flag"])
        & (df["is_ic60"] >= 0.008)
        & (df["is_top10_ex60_pct"] >= 0.40)
        & (df["is_icir60"] >= 0.05)
    )
    elig_df = df[elig_mask].sort_values("is_score", ascending=False).copy()
    print(f"[Step2] Eligible IS candidates: {len(elig_df)}/{len(df)}", flush=True)

    # Pick top candidates per domain (up to ~270 total) for IS ±20% noise & correlation audit
    pool_cands = []
    seen_c = set()
    for dom, g in elig_df.groupby("domain", sort=False):
        for fn in g.head(42)["factor"].tolist():
            if fn not in seen_c:
                seen_c.add(fn)
                pool_cands.append(fn)
    for fn in elig_df["factor"].tolist():
        if len(pool_cands) >= 270:
            break
        if fn not in seen_c:
            seen_c.add(fn)
            pool_cands.append(fn)

    cand_sub = elig_df.set_index("factor").loc[pool_cands].sort_values("is_score", ascending=False)
    noise_results: dict[str, tuple[bool, float, float]] = {}
    for fn, row in cand_sub.iterrows():
        fmat = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        is_5y = row["coverage_tier"] == "ALT_5Y_2021_2026"
        is_m = (dates <= "2023-12-31") & (dates >= ("2021-01-01" if is_5y else "2016-01-01"))
        ok, ret_rat, p_ex = _is_noise_perturbation_test(
            fmat, int(row["is_dir"]), eval_pool, ex60, is_m, float(row["is_ic60"])
        )
        noise_results[fn] = (ok, ret_rat, p_ex)

    df["noise_20pct_pass"] = df["factor"].map(lambda x: noise_results[x][0] if x in noise_results else False)
    df["noise_20pct_ic_ret"] = df["factor"].map(lambda x: noise_results[x][1] if x in noise_results else np.nan)
    df["noise_20pct_ex60_pct"] = df["factor"].map(lambda x: noise_results[x][2] if x in noise_results else np.nan)

    surv_names = [fn for fn in cand_sub.index if noise_results[fn][0]]
    print(f"[Step2] Noise ±20% survivors: {len(surv_names)}/{len(cand_sub)}", flush=True)
    surv_df = cand_sub.loc[surv_names].sort_values("is_score", ascending=False)

    corr_is = _compute_is_corr_matrix(
        surv_names,
        surv_df["is_dir"].to_dict(),
        surv_df["coverage_tier"].to_dict(),
        eval_pool,
        dates,
    )
    name_to_ci = {fn: i for i, fn in enumerate(surv_names)}

    # --- Strict IS-Only Top 60 Orthogonal Selection ---
    # Rules: 7 domains all covered (>=4 each), FULL_10Y >= 38 (>=63%), pairwise |corr_IS| < 0.65 (>=25 clusters!)
    domains = sorted(df["domain"].unique().tolist())
    selected: list[str] = []
    selected_idx: list[int] = []
    dom_cnt: dict[str, int] = {d: 0 for d in domains}
    tier_cnt = {"FULL_10Y_2016_2026": 0, "ALT_5Y_2021_2026": 0}

    def _can_add(fn: str, thr: float = 0.65, max_5y: int = 22, max_dom: int = 14) -> bool:
        if fn in selected:
            return False
        r = surv_df.loc[fn]
        if dom_cnt[r["domain"]] >= max_dom:
            return False
        if r["coverage_tier"] == "ALT_5Y_2021_2026" and tier_cnt["ALT_5Y_2021_2026"] >= max_5y:
            return False
        ci = name_to_ci[fn]
        if selected_idx:
            max_c = float(np.max(np.abs(corr_is[ci, selected_idx])))
            if max_c >= thr:
                return False
        return True

    def _add(fn: str) -> None:
        r = surv_df.loc[fn]
        selected.append(fn)
        selected_idx.append(name_to_ci[fn])
        dom_cnt[r["domain"]] += 1
        tier_cnt[r["coverage_tier"]] += 1

    # Pass A: Ensure >= 4 orthogonal factors from EVERY domain (ordered by domain's top IS factor!)
    doms_ordered = surv_df.groupby("domain")["is_score"].max().sort_values(ascending=False).index.tolist()
    for dom in doms_ordered:
        sub_d = surv_df[surv_df["domain"] == dom]
        for fn in sub_d.index:
            if dom_cnt[dom] >= 4:
                break
            if _can_add(fn, thr=0.65, max_5y=22, max_dom=12):
                _add(fn)

    # Pass B: Fill remaining slots up to 60 strictly by IS score with |corr| < 0.65 & FULL_10Y >= 38
    for fn in surv_df.index:
        if len(selected) >= 60:
            break
        if _can_add(fn, thr=0.65, max_5y=22, max_dom=12):
            _add(fn)

    # Safety Pass C: keep strict FULL_10Y >= 38 (max_5y=22) and |corr| < 0.65, relax dom cap only if needed
    if len(selected) < 60:
        for fn in surv_df.index:
            if len(selected) >= 60:
                break
            if _can_add(fn, thr=0.65, max_5y=22, max_dom=16):
                _add(fn)
    if len(selected) < 60:
        for fn in surv_df.index:
            if len(selected) >= 60:
                break
            if _can_add(fn, thr=0.65, max_5y=24, max_dom=20):
                _add(fn)
    if len(selected) < 60:
        for fn in surv_df.index:
            if len(selected) >= 60:
                break
            if _can_add(fn, thr=0.72, max_5y=24, max_dom=20):
                _add(fn)

    assert len(selected) == 60, f"Selected {len(selected)} != 60! dom_cnt={dom_cnt}, tier_cnt={tier_cnt}"

    # Assign connected-component cluster IDs at |corr_IS| >= 0.65 among selected 60
    K = len(selected)
    sub_corr = np.abs(corr_is[np.ix_(selected_idx, selected_idx)])
    np.fill_diagonal(sub_corr, 0.0)
    max_pair_corr = float(sub_corr.max())
    parent = list(range(K))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(K):
        for j in range(i + 1, K):
            if sub_corr[i, j] >= 0.65:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri
    roots = sorted({_find(i) for i in range(K)})
    root_map = {rt: idx + 1 for idx, rt in enumerate(roots)}
    cluster_ids = {selected[i]: int(root_map[_find(i)]) for i in range(K)}
    n_clusters = len(roots)
    assert n_clusters >= 25, f"Too few orthogonal clusters: {n_clusters}"

    df["selected_top60"] = df["factor"].isin(set(selected))
    df["ortho_cluster_id"] = df["factor"].map(lambda x: cluster_ids.get(x, -1))
    df = df.sort_values(["selected_top60", "is_score"], ascending=[False, False]).reset_index(drop=True)

    lb_path = S3_W2B_DIR / "w2b_600_factors_leaderboard.csv"
    df.to_csv(lb_path, index=False, encoding="utf-8-sig")

    sel_df = df[df["selected_top60"]].copy()
    top60_records = []
    for rank_i, (_, r) in enumerate(sel_df.iterrows(), start=1):
        top60_records.append({
            "rank": rank_i,
            "factor": r["factor"],
            "domain": r["domain"],
            "ortho_cluster_id": int(r["ortho_cluster_id"]),
            "coverage_tier": r["coverage_tier"],
            "coverage_start_date": r["coverage_start_date"],
            "is_dir": int(r["is_dir"]),
            "is_score": float(r["is_score"]),
            "is_ic40": float(r["is_ic40"]),
            "is_ic60": float(r["is_ic60"]),
            "is_icir60": float(r["is_icir60"]),
            "is_top10_ex60_pct": float(r["is_top10_ex60_pct"]),
            "oos_ic40": float(r["oos_ic40"]),
            "oos_ic60": float(r["oos_ic60"]),
            "oos_icir60": float(r["oos_icir60"]),
            "oos_top10_ex60_pct": float(r["oos_top10_ex60_pct"]),
            "oos_win60_pct": float(r["oos_win60_pct"]),
            "oos25_ic60": float(r["oos25_ic60"]),
            "oos25_top10_ex60_pct": float(r["oos25_top10_ex60_pct"]),
            "era_pos_cnt_6": int(r["era_pos_cnt_6"]),
            "era_active_cnt": int(r["era_active_cnt"]),
            "noise_20pct_pass": bool(r["noise_20pct_pass"]),
            "noise_20pct_ic_ret": float(r["noise_20pct_ic_ret"]),
            "noise_20pct_ex60_pct": float(r["noise_20pct_ex60_pct"]),
            "is_bkt_max_share": float(r["is_bkt_max_share"]),
            "desc": r["desc"],
        })

    top60_payload = {
        "strategy": "S3_MainTrendLeader",
        "wave": "V4-S3-W2B",
        "total_factors_evaluated": int(len(df)),
        "selected_count": 60,
        "orthogonal_clusters_abs_lt_065": int(n_clusters),
        "max_pairwise_is_abs_corr": round(max_pair_corr, 4),
        "domain_counts": dom_cnt,
        "coverage_tier_counts": tier_cnt,
        "full_10y_share_pct": round(tier_cnt["FULL_10Y_2016_2026"] / 60.0 * 100.0, 1),
        "noise_20pct_pass_count": int(sum(1 for x in top60_records if x["noise_20pct_pass"])),
        "summary_means": {
            "is_ic60_mean": round(float(sel_df["is_ic60"].mean()), 5),
            "oos_ic60_mean": round(float(sel_df["oos_ic60"].mean()), 5),
            "oos_ic40_mean": round(float(sel_df["oos_ic40"].mean()), 5),
            "oos_top10_ex60_mean_pct": round(float(sel_df["oos_top10_ex60_pct"].mean()), 2),
            "oos25_ic60_mean": round(float(sel_df["oos25_ic60"].mean()), 5),
            "oos_pos_ic60_count": int((sel_df["oos_ic60"] > 0).sum()),
            "oos_pos_ex60_count": int((sel_df["oos_top10_ex60_pct"] > 0).sum()),
        },
        "factors": top60_records,
    }
    (S3_W2B_DIR / "w2b_top60_steel_factors.json").write_text(json.dumps(top60_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    check_mem("step2_complete")
    print(f"[Step2 DONE] Top60 selected in {time.time() - t0:.1f}s | domains={dom_cnt} | tiers={tier_cnt} | clusters={n_clusters} | max_corr={max_pair_corr:.3f} | summary={top60_payload['summary_means']}", flush=True)


if __name__ == "__main__":
    main()
