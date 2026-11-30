#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Wave 2C Step 3A: Cross-seat Spearman correlation (vs Wave 2A 14 + Wave 2B 25),
active-subset noise check for sparse factors, and Classic-16 T0 recall.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
assert "yfinance" not in sys.modules and "akshare" not in sys.modules
sys.dont_write_bytecode = True

BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127")
T2 = BASE / "astock2_track"
OUT = T2 / "wave2c_alt_steel"
SAMP_DIR = OUT / "_samp_cache"
W2A_DIR = BASE / "astock_track/wave2_pv_stability"
W2B_DIR = BASE / "astock_track/wave2b_fund_val_margin"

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


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def compute_cross_seat_corr(cands: pd.DataFrame):
    t0 = time.time()
    w2a = json.load(open(W2A_DIR / "wave2_pv_steel_whitelist.json"))
    w2b = json.load(open(W2B_DIR / "wave2b_steel_whitelist.json"))
    w2a_names = [x["factor"] for x in w2a["groupA_steel_anchor_whitelist"]] + [x["factor"] for x in w2a["groupB_steel_launch_diffusion_whitelist"]]
    w2b_names = [x["factor"] for x in w2b["groupA_fund_val_margin_steel_whitelist"]] + [x["factor"] for x in w2b["groupB_small_beta_sector_steel_whitelist"]]

    d2a = [str(x) for x in np.load(W2A_DIR / "_mmap/raw/dates.npy", allow_pickle=True)[-2891:]]
    d2a_map = {d: i for i, d in enumerate(d2a)}
    t2a = [str(x)[:6] for x in np.load(W2A_DIR / "_mmap/raw/tickers.npy", allow_pickle=True)]
    c2a_map = {c: i for i, c in enumerate(t2a)}

    d2b = [str(x) for x in np.load(W2B_DIR / "_mmap/raw/dates.npy", allow_pickle=True)[-2891:]]
    d2b_map = {d: i for i, d in enumerate(d2b)}
    c2b = [str(x)[:6] for x in np.load(W2B_DIR / "_mmap/raw/codes.npy", allow_pickle=True)]
    c2b_map = {c: i for i, c in enumerate(c2b)}

    n_2c = len(cands)
    n_2a = len(w2a_names)
    n_2b = len(w2b_names)
    F_tot = n_2c + n_2a + n_2b
    all_names = cands["factor"].tolist() + w2a_names + w2b_names

    # Pass 1: compute mean and std for all F_tot rank series year-by-year
    sum_f = np.zeros(F_tot, dtype=np.float64)
    sq_f = np.zeros(F_tot, dtype=np.float64)
    cnt_f = np.zeros(F_tot, dtype=np.int64)

    def load_yr_block(yr: str):
        with np.load(SAMP_DIR / f"samp_{yr}.npz", allow_pickle=True) as z:
            r_2c = z["samp_ranks"].astype(np.float32)
            s_dt = [str(x) for x in z["samp_dt"]]
            s_c6 = [str(x) for x in z["samp_c6"]]
        n_obs = len(s_dt)
        r_ext = np.full((n_2a + n_2b, n_obs), np.nan, dtype=np.float32)

        ti_2a = np.array([d2a_map.get(d, -1) for d in s_dt], dtype=np.int32)
        ci_2a = np.array([c2a_map.get(c, -1) for c in s_c6], dtype=np.int32)
        ok_2a = (ti_2a >= 0) & (ci_2a >= 0)

        ti_2b = np.array([d2b_map.get(d, -1) for d in s_dt], dtype=np.int32)
        ci_2b = np.array([c2b_map.get(c, -1) for c in s_c6], dtype=np.int32)
        ok_2b = (ti_2b >= 0) & (ci_2b >= 0)

        # Find day groups for cross-sectional ranking
        s_dt_arr = np.array(s_dt)
        uniq_d, d_inv = np.unique(s_dt_arr, return_inverse=True)
        d_rows = [np.flatnonzero(d_inv == d) for d in range(len(uniq_d))]

        for k, fn in enumerate(w2a_names):
            mat = np.load(W2A_DIR / f"_mmap/factors/{fn}.npy", mmap_mode="r")
            vals = np.full(n_obs, np.nan, dtype=np.float32)
            vals[ok_2a] = mat[ti_2a[ok_2a], ci_2a[ok_2a]]
            del mat
            for dr in d_rows:
                v = vals[dr]; ok = np.isfinite(v)
                if ok.sum() >= 15:
                    r_ext[k, dr[ok]] = (rankdata(v[ok], method="average") / float(ok.sum())).astype(np.float32)

        for k, fn in enumerate(w2b_names):
            mat = np.load(W2B_DIR / f"_mmap/factors/{fn}.npy", mmap_mode="r")
            vals = np.full(n_obs, np.nan, dtype=np.float32)
            vals[ok_2b] = mat[ti_2b[ok_2b], ci_2b[ok_2b]]
            del mat
            for dr in d_rows:
                v = vals[dr]; ok = np.isfinite(v)
                if ok.sum() >= 15:
                    r_ext[n_2a + k, dr[ok]] = (rankdata(v[ok], method="average") / float(ok.sum())).astype(np.float32)

        return np.vstack([r_2c, r_ext])

    yrs = ("2021", "2022", "2023", "2024", "2025", "2026")
    for yr in yrs:
        S = load_yr_block(yr)
        fin = np.isfinite(S)
        cnt_f += fin.sum(axis=1)
        S0 = np.where(fin, S, 0.0).astype(np.float64)
        sum_f += S0.sum(axis=1)
        sq_f += (S0 * S0).sum(axis=1)
        del S, fin, S0; gc.collect()

    means = np.where(cnt_f > 100, sum_f / np.maximum(cnt_f, 1), 0.0)
    stds = np.sqrt(np.maximum(sq_f / np.maximum(cnt_f, 1) - means * means, 1e-12))
    valid_r = cnt_f > 100

    # Pass 2: accumulate cross-products year-by-year
    cnt_mat = np.zeros((F_tot, F_tot), dtype=np.float64)
    num_mat = np.zeros((F_tot, F_tot), dtype=np.float64)
    for yr in yrs:
        S = load_yr_block(yr)
        fin = np.isfinite(S)
        F_b = fin.astype(np.float32)
        Z_b = np.where(fin & valid_r[:, None], (S - means[:, None]) / stds[:, None], 0.0).astype(np.float32)
        cnt_mat += (F_b @ F_b.T).astype(np.float64)
        num_mat += (Z_b @ Z_b.T).astype(np.float64)
        del S, fin, F_b, Z_b; gc.collect()

    corr = np.where(cnt_mat >= 300, num_mat / np.maximum(cnt_mat, 1.0), 0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    np.savez_compressed(OUT / "cross_seat_corr_matrix.npz",
                        all_names=np.array(all_names), w2a_names=np.array(w2a_names),
                        w2b_names=np.array(w2b_names), corr=corr, cnt_mat=cnt_mat)
    print(f"[Step3A Corr] {F_tot}x{F_tot} matrix in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return all_names, w2a_names, w2b_names, corr


def eval_classic16_and_active_noise(cands: pd.DataFrame):
    t0 = time.time()
    cal = json.load(open(T2 / "_cache/cal_full.json"))
    dt_to_i = {d: i for i, d in enumerate(cal)}
    c16_dts_21 = set()
    c16_dts_all = set()
    c16_windows = []
    for code, name, wave, t0s in CLASSIC16_T0:
        idx = dt_to_i.get(t0s, int(np.searchsorted(cal, t0s)))
        tm1 = cal[max(0, idx - 1)]
        t0_real = cal[idx]
        pk_dts = [cal[tt] for tt in range(max(0, idx - 5), min(len(cal), idx + 6))]
        c16_windows.append((code, name, wave, t0_real, tm1, pk_dts))
        c16_dts_all.update(pk_dts)
        if t0s >= "2021-01-01":
            c16_dts_21.update(pk_dts)

    n_c = len(cands)
    idx_2b = cands.index[cands["source"] == "2B"].tolist()
    idx_1c = cands.index[cands["source"] == "1C"].tolist()
    cols_2b = [cands.loc[i, "factor"] for i in idx_2b]
    cols_1c = [cands.loc[i, "factor"] for i in idx_1c]
    signs = cands["direction"].to_numpy(dtype=np.float32)

    # Read ONLY ~115 dates for 2B (2021+) and ~130 dates for 1C (2020+) & 2B_long (2020)
    p2b_long = T2 / "inst_alt_factors_long_2015_2026_pit.parquet"
    long_2b_cols = set(pq.ParquetFile(p2b_long).schema_arrow.names)
    cols_2b_l = [c for c in cols_2b if c in long_2b_cols]

    u2b_w = pd.read_parquet(T2 / "_cache/univ_full.parquet", columns=["dt", "c6", "is_bj", "amt20_yi_t1"],
                            filters=[("dt", "in", sorted(c16_dts_all))])
    df_2b_21 = pd.read_parquet(T2 / "inst_alt_factors_500_pit.parquet", columns=["dt", "c6"] + cols_2b,
                               filters=[("dt", "in", sorted(c16_dts_21))])
    dts_20 = sorted(c16_dts_all - c16_dts_21)
    if dts_20 and cols_2b_l:
        df_2b_20 = pd.read_parquet(p2b_long, columns=["dt", "c6"] + cols_2b_l, filters=[("dt", "in", dts_20)])
        df_2b_all = pd.concat([df_2b_20, df_2b_21], ignore_index=True)
        del df_2b_20
    else:
        df_2b_all = df_2b_21
    df_2b_all = u2b_w.merge(df_2b_all, on=["dt", "c6"], how="left")
    del u2b_w, df_2b_21

    u1c_w = pd.read_parquet(T2 / "_cache_1c/univ_full.parquet", columns=["dt", "c6", "is_bj", "amt20_yi_t1"],
                            filters=[("dt", "in", sorted(c16_dts_all))])
    df_1c_all = pd.read_parquet(T2 / "inst_fund_us_factors_2015_2026_pit.parquet", columns=["dt", "c6"] + cols_1c,
                                filters=[("dt", "in", sorted(c16_dts_all))])
    df_1c_all = u1c_w.merge(df_1c_all, on=["dt", "c6"], how="left")
    del u1c_w; gc.collect()

    def group_by_dt(df_in):
        return {d: g for d, g in df_in.groupby("dt", sort=False)}

    g2b = group_by_dt(df_2b_all)
    g1c = group_by_dt(df_1c_all)

    c16_rows = []
    for ci in range(n_c):
        fn = cands.loc[ci, "factor"]; src = cands.loc[ci, "source"]; sg = float(signs[ci])
        gmap = g2b if src == "2B" else g1c
        tm1_v, t0_v, pk_v = [], [], []
        tm1_ai, t0_ai, pk_ai = [], [], []
        for code, name, wave, t0_r, tm1_r, pk_dts in c16_windows:
            def pct_at(dt_s):
                sub = gmap.get(dt_s)
                if sub is None: return np.nan
                # Evaluate across non-BJ liquid or all non-BJ A-shares (Mainboard + 20cm) so all 16 leaders are eligible
                pool = sub[(sub["is_bj"] == 0)]
                row = pool[pool["c6"] == code]
                if row.empty: return np.nan
                val = float(row[fn].iloc[0]) * sg
                if not np.isfinite(val): return np.nan
                pv = pool[fn].to_numpy(dtype=np.float64) * sg
                pv = pv[np.isfinite(pv)]
                if len(pv) < 20: return np.nan
                return float((np.sum(pv < val) + 0.5 * np.sum(pv == val)) / len(pv))

            p1 = pct_at(tm1_r); p0 = pct_at(t0_r)
            wp = [pct_at(dd) for dd in pk_dts]
            pk = float(np.nanmax(wp)) if np.any(np.isfinite(wp)) else np.nan
            tm1_v.append(p1); t0_v.append(p0); pk_v.append(pk)
            if t0_r >= "2021-01-01":
                tm1_ai.append(p1); t0_ai.append(p0); pk_ai.append(pk)

        c16_rows.append({
            "factor": fn,
            "c16_valid": int(np.sum(np.isfinite(t0_v))),
            "c16_mean_Tm1": round(float(np.nanmean(tm1_v)), 4) if np.any(np.isfinite(tm1_v)) else np.nan,
            "c16_mean_T0": round(float(np.nanmean(t0_v)), 4) if np.any(np.isfinite(t0_v)) else np.nan,
            "c16_mean_peak11": round(float(np.nanmean(pk_v)), 4) if np.any(np.isfinite(pk_v)) else np.nan,
            "c16_hit70_T0": int(np.nansum(np.array(t0_v) >= 0.70)),
            "c16_hit80_T0": int(np.nansum(np.array(t0_v) >= 0.80)),
            "c16_hit80_peak11": int(np.nansum(np.array(pk_v) >= 0.80)),
            "ai14_valid": int(np.sum(np.isfinite(t0_ai))),
            "ai14_mean_Tm1": round(float(np.nanmean(tm1_ai)), 4) if np.any(np.isfinite(tm1_ai)) else np.nan,
            "ai14_mean_T0": round(float(np.nanmean(t0_ai)), 4) if np.any(np.isfinite(t0_ai)) else np.nan,
            "ai14_mean_peak11": round(float(np.nanmean(pk_ai)), 4) if np.any(np.isfinite(pk_ai)) else np.nan,
            "ai14_hit70_T0": int(np.nansum(np.array(t0_ai) >= 0.70)),
        })
    del df_2b_all, df_1c_all, g2b, g1c; gc.collect()
    pd.DataFrame(c16_rows).to_csv(OUT / "classic16_recall_2c.csv", index=False)
    print(f"[Step3B C16] Done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


def main():
    cands = pd.read_csv(OUT / "step1_candidates.csv")
    all_names, w2a_names, w2b_names, corr = compute_cross_seat_corr(cands)
    eval_classic16_and_active_noise(cands)

    # Summarize cross-seat max correlations per candidate
    n_2c = len(cands); n_2a = len(w2a_names); n_2b = len(w2b_names)
    rows = []
    for i in range(n_2c):
        ca = np.abs(corr[i, n_2c:n_2c + n_2a])
        cb = np.abs(corr[i, n_2c + n_2a:])
        ia, ib = int(np.argmax(ca)), int(np.argmax(cb))
        rows.append({
            "factor": all_names[i],
            "max_corr_w2a": round(float(ca[ia]), 4), "closest_w2a": w2a_names[ia],
            "max_corr_w2b": round(float(cb[ib]), 4), "closest_w2b": w2b_names[ib],
            "max_corr_w2ab": round(float(max(ca[ia], cb[ib])), 4),
        })
    df_c = pd.DataFrame(rows)
    s2 = pd.read_csv(OUT / "step2_candidates_audit.csv")
    c16 = pd.read_csv(OUT / "classic16_recall_2c.csv")
    m = s2.merge(df_c, on="factor").merge(c16, on="factor")
    m.to_csv(OUT / "step3_merged_audit.csv", index=False)
    print("\n=== Top Survivors Cross-Seat Corr & C16 Preview ===")
    sub = m[(m["ev_IS_IC"] > 0.005) & (m["ev_OOS_IC"] >= 0.020) & (m["pos_yrs"] >= 4)].sort_values("ev_OOS_ICIR", ascending=False)
    cols = ["factor", "source", "eval_scope", "direction", "ev_OOS_IC", "ev_OOS_ICIR",
            "gauss20_ic_ret", "gauss20_ls_ret", "max_corr_w2a", "closest_w2a", "max_corr_w2b", "closest_w2b",
            "ai14_mean_T0", "ai14_mean_peak11", "ai14_hit70_T0"]
    print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
