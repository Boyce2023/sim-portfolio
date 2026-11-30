#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 6 (Vectorized Year-by-Batch Streaming < 1.5 GB Peak RSS):
1) Evaluates ALL Module 1C factors across 28 slices (core, 20cm, 30cm BJ, 6 abs mcap, 5 pct mcap,
   4 Beta regimes on ALL & UNIV_INST_200Y) x 4 horizons (5d/10d/20d/60d) over 2015-2026.
2) Primary ranking anchored on 5Y (2021-2026, IS 2021-2024 vs OOS 2025-2026) with 2015-2020 kept as
   Long-Cycle Guardrail columns (ic_1520 / ls_q20_1520_pct) plus all 12 annual IC columns (2015..2026)!
3) Outputs:
   - astock2_track/inst_fund_us_ic_leaderboard.csv
   - astock2_track/task1c_fund_us_audit.json
"""
import gc
import json
import multiprocessing as mp
import shutil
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

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import t1c_common as cm

SLICE_NAMES = [
    "ALL", "UNIV_INST_100Y", "UNIV_INST_200Y", "UNIV_200_700Y", "UNIV_700Y_PLUS",
    "UNIV_20CM_CORE", "UNIV_20CM_ALL", "UNIV_30CM_BJ", "UNIV_30CM_BJ_LIQ",
    "CAP_P00_50", "CAP_P50_70", "CAP_P70_85", "CAP_P85_95", "CAP_P95_100",
    "CAP_LT50Y", "CAP_50_100Y", "CAP_100_200Y", "CAP_200_500Y", "CAP_500_1000Y", "CAP_GE1000Y",
    "REG_SURGE_WEEK1", "REG_MANIA_BULL", "REG_SLOW_TREND_BULL", "REG_NON_BETA",
    "REG200_SURGE_WEEK1", "REG200_MANIA_BULL", "REG200_SLOW_TREND_BULL", "REG200_NON_BETA",
]
HORIZONS = [5, 10, 20, 60]
YEARS_ALL = [str(y) for y in range(2015, 2027)]

FAMILY_MAP = {
    "f1_": "F1_GROWTH_ACCEL",
    "f2_": "F2_QUALITY_INFLECT_ANTITRAP",
    "f3_": "F3_VALUATION_PEG_ERP",
    "f4_": "F4_PREANNOUNCE_CATALYST",
    "f5_": "F5_US_CHAIN_CAPEX_MACRO",
    "f6_": "F6_MUTUAL_FUND_HOLDINGS",
}


def factor_family(col: str) -> str:
    for p, nm in FAMILY_MAP.items():
        if col.startswith(p):
            return nm
    return "OTHER"


def eval_day_slice(X_s: np.ndarray, R_s: np.ndarray, EX3_s: np.ndarray, EX5_s: np.ndarray, yr_c: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_obs, n_f = X_s.shape
    ic = np.full((n_f, 4), np.nan, dtype=np.float64)
    ls = np.full((n_f, 4), np.nan, dtype=np.float64)
    e3 = np.full((n_f, 4), np.nan, dtype=np.float64)
    e5 = np.full((n_f, 4), np.nan, dtype=np.float64)
    if n_obs < 15:
        return ic, ls, e3, e5

    fin_x = np.isfinite(X_s)
    cnt_x = fin_x.sum(axis=0)
    valid_cols = np.flatnonzero(cnt_x >= 15)
    if len(valid_cols) == 0:
        return ic, ls, e3, e5

    r_fin_mat = np.isfinite(R_s)
    col_keys = {int(j): np.packbits(fin_x[:, j]).tobytes() for j in valid_cols}
    xr_cache: dict[tuple, np.ndarray | None] = {}
    yv_cache: dict[tuple, np.ndarray | None] = {}

    for h_i in range(4):
        rf = r_fin_mat[:, h_i]
        if rf.sum() < 15:
            continue
        rf_all = bool(rf.all())
        groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
        for j_np in valid_cols:
            j = int(j_np)
            if rf_all:
                key = col_keys[j]
                m = fin_x[:, j]
            else:
                m = fin_x[:, j] & rf
                if m.sum() < 15:
                    continue
                key = np.packbits(m).tobytes()
            if key not in groups:
                groups[key] = (m, [j])
            else:
                groups[key][1].append(j)

        for key, (m, cols) in groups.items():
            yk = (h_i, key)
            if yk in yv_cache:
                yv = yv_cache[yk]
            else:
                yv_raw = rankdata(R_s[m, h_i], method="average")
                yv_raw -= yv_raw.mean()
                yn = np.linalg.norm(yv_raw)
                yv = (yv_raw / yn) if yn > 1e-9 else None
                yv_cache[yk] = yv
            if yv is None:
                continue

            ck = (key, tuple(cols))
            if ck in xr_cache:
                xr = xr_cache[ck]
            else:
                if len(cols) == 1:
                    xr1 = rankdata(X_s[m, cols[0]], method="average")
                    xr1 -= xr1.mean()
                    xn1 = np.linalg.norm(xr1)
                    xr = (xr1 / xn1)[:, None] if xn1 > 1e-9 else None
                else:
                    xr = pd.DataFrame(X_s[np.ix_(m, cols)]).rank(method="average").to_numpy(dtype=np.float64)
                    xr -= xr.mean(axis=0, keepdims=True)
                    xn = np.linalg.norm(xr, axis=0)
                    ok_x = xn > 1e-9
                    xr[:, ok_x] /= xn[ok_x]
                    xr[:, ~ok_x] = np.nan
                xr_cache[ck] = xr
            if xr is not None:
                ic[cols, h_i] = xr.T @ yv

    Xv = X_s[:, valid_cols]
    q20, q80 = np.nanpercentile(Xv, [20.0, 80.0], axis=0)
    xmax = np.nanmax(Xv, axis=0); xmin = np.nanmin(Xv, axis=0)
    top_m = np.zeros((n_obs, len(valid_cols)), dtype=np.float64)
    bot_m = np.zeros((n_obs, len(valid_cols)), dtype=np.float64)
    for k in range(len(valid_cols)):
        if xmax[k] <= xmin[k] + 1e-12:
            continue
        col = Xv[:, k]
        if q80[k] > q20[k] + 1e-12:
            tm = col >= q80[k]; bm = col <= q20[k]
        elif xmax[k] > q20[k] + 1e-12:
            tm = col > q20[k]; bm = col <= q20[k]
        else:
            tm = col >= q80[k]; bm = col < q80[k]
        if tm.sum() >= 2 and bm.sum() >= 2:
            top_m[:, k] = tm.astype(np.float64)
            bot_m[:, k] = bm.astype(np.float64)

    for h_i in range(4):
        rc = R_s[:, h_i]; rf = r_fin_mat[:, h_i]
        if rf.sum() < 15:
            continue
        rcl = np.where(rf, rc, 0.0)
        e3cl = np.where(rf, EX3_s[:, h_i], 0.0)
        e5cl = np.where(rf, EX5_s[:, h_i], 0.0)
        rff = rf.astype(np.float64)
        tc = top_m.T @ rff; bc = bot_m.T @ rff
        ok = (tc >= 2) & (bc >= 2)
        tm_v = np.where(ok, (top_m.T @ rcl) / np.maximum(tc, 1.0), np.nan)
        bm_v = np.where(ok, (bot_m.T @ rcl) / np.maximum(bc, 1.0), np.nan)
        ls[valid_cols, h_i] = tm_v - bm_v
        e3[valid_cols, h_i] = np.where(tc >= 2, (top_m.T @ e3cl) / np.maximum(tc, 1.0), np.nan)
        e5[valid_cols, h_i] = np.where(tc >= 2, (top_m.T @ e5cl) / np.maximum(tc, 1.0), np.nan)

    return ic, ls, e3, e5


def _worker_eval_range(args_t: tuple) -> None:
    yi, yr, h_tag, sd, ed, p_mat_s, p_univ_s, factor_cols, tmp_dir_s = args_t
    t_y = time.time()
    n_f = len(factor_cols)
    n_sl = len(SLICE_NAMES)

    reg = pd.read_parquet(
        cm.TRACK_DIR / "beta_regimes_2015_2026_pit.parquet",
        columns=["date", "driver_regime_t1", "pace_regime_t1"],
    ).rename(columns={"date": "dt"})
    reg_pace_map = dict(zip(reg["dt"], reg["pace_regime_t1"]))
    reg_drv_map = dict(zip(reg["dt"], reg["driver_regime_t1"]))
    del reg

    u_cols = ["dt", "is_bj", "is_20cm", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1", "is_open_zt_t"] + \
             [f"fwd_ret_{h}d" for h in HORIZONS] + [f"fwd_ex300_{h}d" for h in HORIZONS] + [f"fwd_ex500_{h}d" for h in HORIZONS]

    ic_sum_y = np.zeros((n_f, n_sl, 4), dtype=np.float64)
    ic_sq_y = np.zeros((n_f, n_sl, 4), dtype=np.float64)
    ic_cnt_y = np.zeros((n_f, n_sl, 4), dtype=np.int32)
    ls_sum_y = np.zeros((n_f, n_sl, 4), dtype=np.float64)
    ls_cnt_y = np.zeros((n_f, n_sl, 4), dtype=np.int32)
    ex3_sum_y = np.zeros((n_f, n_sl, 4), dtype=np.float64)
    ex3_cnt_y = np.zeros((n_f, n_sl, 4), dtype=np.int32)
    ex5_sum_y = np.zeros((n_f, n_sl, 4), dtype=np.float64)
    ex5_cnt_y = np.zeros((n_f, n_sl, 4), dtype=np.int32)
    fin_y = np.zeros(n_f, dtype=np.int64)
    nz_y = np.zeros(n_f, dtype=np.int64)

    flt = [("dt", ">=", sd), ("dt", "<=", ed)]
    yu = pd.read_parquet(p_univ_s, columns=u_cols, filters=flt).reset_index(drop=True)
    n_obs_y = len(yu)
    tot_y = n_obs_y if int(yr) >= 2021 else 0
    dts = yu["dt"].to_numpy()
    uniq_dts, dt_inv = np.unique(dts, return_inverse=True)
    n_dy = len(uniq_dts)

    bj = yu["is_bj"].to_numpy() == 1
    cm20 = yu["is_20cm"].to_numpy() == 1
    mc = yu["mcap_yi_t1"].to_numpy()
    a5 = yu["amt5_yi_t1"].to_numpy()
    a20 = yu["amt20_yi_t1"].to_numpy()
    pct = yu["mcap_pct_t1"].to_numpy()
    non_bj = ~bj
    u200 = non_bj & (mc >= 200.0)

    sl_masks = {
        "ALL": np.ones(n_obs_y, dtype=bool),
        "UNIV_INST_100Y": non_bj & ((mc >= 100.0) | (a20 >= 1.0)),
        "UNIV_INST_200Y": u200,
        "UNIV_200_700Y": non_bj & (mc >= 200.0) & (mc < 700.0),
        "UNIV_700Y_PLUS": non_bj & (mc >= 700.0),
        "UNIV_20CM_CORE": cm20 & (mc >= 100.0),
        "UNIV_20CM_ALL": cm20,
        "UNIV_30CM_BJ": bj,
        "UNIV_30CM_BJ_LIQ": bj & (a5 >= 0.5),
        "CAP_P00_50": pct < 0.50,
        "CAP_P50_70": (pct >= 0.50) & (pct < 0.70),
        "CAP_P70_85": (pct >= 0.70) & (pct < 0.85),
        "CAP_P85_95": (pct >= 0.85) & (pct < 0.95),
        "CAP_P95_100": pct >= 0.95,
        "CAP_LT50Y": mc < 50.0,
        "CAP_50_100Y": (mc >= 50.0) & (mc < 100.0),
        "CAP_100_200Y": (mc >= 100.0) & (mc < 200.0),
        "CAP_200_500Y": (mc >= 200.0) & (mc < 500.0),
        "CAP_500_1000Y": (mc >= 500.0) & (mc < 1000.0),
        "CAP_GE1000Y": mc >= 1000.0,
    }
    day_pace = np.array([reg_pace_map.get(d, "") for d in uniq_dts])
    day_drv = np.array([reg_drv_map.get(d, "") for d in uniq_dts])

    R_yr = yu[[f"fwd_ret_{h}d" for h in HORIZONS]].to_numpy(dtype=np.float64)
    EX3_yr = yu[[f"fwd_ex300_{h}d" for h in HORIZONS]].to_numpy(dtype=np.float64)
    EX5_yr = yu[[f"fwd_ex500_{h}d" for h in HORIZONS]].to_numpy(dtype=np.float64)
    del yu

    day_rows = [np.flatnonzero(dt_inv == d) for d in range(n_dy)]
    day_slice_idx = []
    for d in range(n_dy):
        dr = day_rows[d]
        p_d = day_pace[d]; drv_d = day_drv[d]
        sl_list = []
        for s_nm in SLICE_NAMES:
            if s_nm.startswith("REG_"):
                ok_reg = (p_d == s_nm[4:]) if s_nm != "REG_NON_BETA" else (drv_d == "NON_BETA")
                loc_r = dr if ok_reg else np.empty(0, dtype=np.int64)
            elif s_nm.startswith("REG200_"):
                ok_reg = (p_d == s_nm[7:]) if s_nm != "REG200_NON_BETA" else (drv_d == "NON_BETA")
                loc_r = dr[u200[dr]] if ok_reg else np.empty(0, dtype=np.int64)
            else:
                loc_r = dr[sl_masks[s_nm][dr]]
            sl_list.append(loc_r)
        day_slice_idx.append(sl_list)

    del sl_masks, u200, bj, cm20, mc, a5, a20, pct, non_bj, dts, dt_inv, day_rows

    batch_sz = 75
    for fs in range(0, n_f, batch_sz):
        fe = min(fs + batch_sz, n_f)
        bcols = factor_cols[fs:fe]
        tbl = pq.read_table(p_mat_s, columns=bcols, filters=flt, use_threads=False)
        X_yr = np.empty((tbl.num_rows, len(bcols)), dtype=np.float32)
        for k_c, col_nm in enumerate(bcols):
            X_yr[:, k_c] = tbl[col_nm].to_numpy(zero_copy_only=False)
        del tbl
        pa.default_memory_pool().release_unused()

        if int(yr) >= 2021:
            fb = np.isfinite(X_yr)
            fin_y[fs:fe] += fb.sum(axis=0)
            nz_y[fs:fe] += (fb & (np.abs(X_yr) > 1e-12)).sum(axis=0)
            del fb

        for d in range(n_dy):
            for s_i in range(n_sl):
                loc_r = day_slice_idx[d][s_i]
                if len(loc_r) < 15:
                    continue
                ic, ls, e3, e5 = eval_day_slice(X_yr[loc_r], R_yr[loc_r], EX3_yr[loc_r], EX5_yr[loc_r], None)
                ok_ic = np.isfinite(ic)
                ic_sum_y[fs:fe, s_i][ok_ic] += ic[ok_ic]
                ic_sq_y[fs:fe, s_i][ok_ic] += ic[ok_ic] ** 2
                ic_cnt_y[fs:fe, s_i][ok_ic] += 1
                ok_ls = np.isfinite(ls); ls_sum_y[fs:fe, s_i][ok_ls] += ls[ok_ls]; ls_cnt_y[fs:fe, s_i][ok_ls] += 1
                ok_e3 = np.isfinite(e3); ex3_sum_y[fs:fe, s_i][ok_e3] += e3[ok_e3]; ex3_cnt_y[fs:fe, s_i][ok_e3] += 1
                ok_e5 = np.isfinite(e5); ex5_sum_y[fs:fe, s_i][ok_e5] += e5[ok_e5]; ex5_cnt_y[fs:fe, s_i][ok_e5] += 1
        del X_yr
        pa.default_memory_pool().release_unused()
        gc.collect()

    out_npz = Path(tmp_dir_s) / f"part_{yr}_{h_tag}.npz"
    cm.check_mem_guard(f"Step6 {yr} {h_tag}")
    rss = cm.rss_mb()
    np.savez(
        out_npz,
        ic_sum_y=ic_sum_y, ic_sq_y=ic_sq_y, ic_cnt_y=ic_cnt_y,
        ls_sum_y=ls_sum_y, ls_cnt_y=ls_cnt_y,
        ex3_sum_y=ex3_sum_y, ex3_cnt_y=ex3_cnt_y,
        ex5_sum_y=ex5_sum_y, ex5_cnt_y=ex5_cnt_y,
        fin_y=fin_y, nz_y=nz_y, tot_y=np.int64(tot_y), yr_rss=np.float64(rss),
    )
    print(f"[1C-Step6] {yr} {h_tag} done in {time.time()-t_y:.1f}s | RSS={rss} MB", flush=True)


def main():
    t0 = time.time()
    p_mat = cm.TRACK_DIR / "inst_fund_us_factors_2015_2026_pit.parquet"
    p_univ = cm.CACHE_DIR / "univ_full.parquet"

    pf_m = pq.ParquetFile(p_mat)
    all_cols = pf_m.schema_arrow.names
    meta_cols = ["dt", "c6", "is_bj", "is_20cm", "is_cyb", "is_kcb", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"]
    factor_cols = [c for c in all_cols if c not in meta_cols]
    n_f = len(factor_cols)
    del pf_m
    print(f"[1C-Step6] Evaluating {n_f} factors across {len(SLICE_NAMES)} slices x 4 horizons (2015-2026)...", flush=True)

    n_sl = len(SLICE_NAMES)
    n_yr = len(YEARS_ALL)
    ic_sum = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.float64)
    ic_sq = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.float64)
    ic_cnt = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.int32)
    ls_sum = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.float64)
    ls_cnt = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.int32)
    ex3_sum = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.float64)
    ex3_cnt = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.int32)
    ex5_sum = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.float64)
    ex5_cnt = np.zeros((n_f, n_sl, n_yr, 4), dtype=np.int32)
    fin_2126 = np.zeros(n_f, dtype=np.int64)
    nz_2126 = np.zeros(n_f, dtype=np.int64)
    tot_2126 = 0

    tmp_dir = cm.CACHE_DIR / "_tmp_s6_yr"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    missing_tasks = []
    for yi, yr in enumerate(YEARS_ALL):
        yp = tmp_dir / f"yr_{yr}.npz"
        if yp.exists():
            print(f"[1C-Step6] Reusing cached {yp.name}", flush=True)
            continue
        for h_tag, sd, ed in (("H1", f"{yr}-01-01", f"{yr}-06-30"), ("H2", f"{yr}-07-01", f"{yr}-12-31")):
            pp = tmp_dir / f"part_{yr}_{h_tag}.npz"
            if not pp.exists():
                missing_tasks.append((yi, yr, h_tag, sd, ed, str(p_mat), str(p_univ), factor_cols, str(tmp_dir)))

    ctx = mp.get_context("spawn")
    max_yr_rss = 0.0
    for b_i in range(0, len(missing_tasks), 3):
        batch_t = missing_tasks[b_i : b_i + 3]
        procs = []
        for t_arg in batch_t:
            p = ctx.Process(target=_worker_eval_range, args=(t_arg,))
            p.start()
            procs.append((t_arg[1], t_arg[2], p))
        for yr_s, ht_s, p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Step6 {yr_s} {ht_s} worker failed with exitcode {p.exitcode}")

    for yi, yr in enumerate(YEARS_ALL):
        yp = tmp_dir / f"yr_{yr}.npz"
        if yp.exists():
            d = np.load(yp)
            max_yr_rss = max(max_yr_rss, float(d["yr_rss"]))
            ic_sum[:, :, yi, :] = d["ic_sum_y"]
            ic_sq[:, :, yi, :] = d["ic_sq_y"]
            ic_cnt[:, :, yi, :] = d["ic_cnt_y"]
            ls_sum[:, :, yi, :] = d["ls_sum_y"]
            ls_cnt[:, :, yi, :] = d["ls_cnt_y"]
            ex3_sum[:, :, yi, :] = d["ex3_sum_y"]
            ex3_cnt[:, :, yi, :] = d["ex3_cnt_y"]
            ex5_sum[:, :, yi, :] = d["ex5_sum_y"]
            ex5_cnt[:, :, yi, :] = d["ex5_cnt_y"]
            fin_2126 += d["fin_y"]
            nz_2126 += d["nz_y"]
            tot_2126 += int(d["tot_y"])
        else:
            for h_tag in ("H1", "H2"):
                d = np.load(tmp_dir / f"part_{yr}_{h_tag}.npz")
                max_yr_rss = max(max_yr_rss, float(d["yr_rss"]))
                ic_sum[:, :, yi, :] += d["ic_sum_y"]
                ic_sq[:, :, yi, :] += d["ic_sq_y"]
                ic_cnt[:, :, yi, :] += d["ic_cnt_y"]
                ls_sum[:, :, yi, :] += d["ls_sum_y"]
                ls_cnt[:, :, yi, :] += d["ls_cnt_y"]
                ex3_sum[:, :, yi, :] += d["ex3_sum_y"]
                ex3_cnt[:, :, yi, :] += d["ex3_cnt_y"]
                ex5_sum[:, :, yi, :] += d["ex5_sum_y"]
                ex5_cnt[:, :, yi, :] += d["ex5_cnt_y"]
                fin_2126 += d["fin_y"]
                nz_2126 += d["nz_y"]
                tot_2126 += int(d["tot_y"])
    shutil.rmtree(tmp_dir, ignore_errors=True)

    cm.check_mem_guard("Step6 evaluated 2015-2026")

    def agg_stats(yids: list[int]):
        s = ic_sum[:, :, yids, :].sum(axis=2)
        sq = ic_sq[:, :, yids, :].sum(axis=2)
        c = ic_cnt[:, :, yids, :].sum(axis=2)
        mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        var = np.where(c > 1, np.maximum(sq / np.maximum(c, 1) - mean ** 2, 0.0), np.nan)
        std = np.sqrt(var)
        icir = np.where((c > 5) & (std > 1e-9), mean / std, np.nan)
        return mean, icir, c

    def agg_mean(s_arr, c_arr, yids):
        s = s_arr[:, :, yids, :].sum(axis=2)
        c = c_arr[:, :, yids, :].sum(axis=2)
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    # Indices: 0..5 = 2015..2020, 6..9 = 2021..2024 (IS), 10..11 = 2025..2026 (OOS), 6..11 = 5Y (2021-2026)
    y_1520 = [0, 1, 2, 3, 4, 5]
    y_2124 = [6, 7, 8, 9]
    y_2526 = [10, 11]
    y_5y = [6, 7, 8, 9, 10, 11]
    y_all = list(range(12))

    ic_5y, icir_5y, c_5y = agg_stats(y_5y)
    ic_is, icir_is, c_is = agg_stats(y_2124)
    ic_oos, icir_oos, c_oos = agg_stats(y_2526)
    ic_1520, icir_1520, c_1520 = agg_stats(y_1520)
    ic_1526, icir_1526, _ = agg_stats(y_all)

    ls_5y = agg_mean(ls_sum, ls_cnt, y_5y)
    ls_is = agg_mean(ls_sum, ls_cnt, y_2124)
    ls_oos = agg_mean(ls_sum, ls_cnt, y_2526)
    ls_1520 = agg_mean(ls_sum, ls_cnt, y_1520)
    ls_1526 = agg_mean(ls_sum, ls_cnt, y_all)

    e3_5y = agg_mean(ex3_sum, ex3_cnt, y_5y)
    e3_is = agg_mean(ex3_sum, ex3_cnt, y_2124)
    e3_oos = agg_mean(ex3_sum, ex3_cnt, y_2526)
    e3_1520 = agg_mean(ex3_sum, ex3_cnt, y_1520)
    e5_5y = agg_mean(ex5_sum, ex5_cnt, y_5y)
    e5_oos = agg_mean(ex5_sum, ex5_cnt, y_2526)

    ic_yr = np.where(ic_cnt > 0, ic_sum / np.maximum(ic_cnt, 1), np.nan)

    def fmt(v, mult=1.0, dec=5):
        return round(float(v) * mult, dec) if np.isfinite(v) else np.nan

    rows = []
    for fi, col in enumerate(factor_cols):
        fam = factor_family(col)
        nzr = round(float(nz_2126[fi] / max(1, fin_2126[fi])), 4) if fin_2126[fi] > 0 else 0.0
        cov_2126 = round(float(fin_2126[fi] / max(1, tot_2126)), 4)
        for si, snm in enumerate(SLICE_NAMES):
            for hi, h in enumerate(HORIZONS):
                v5 = ic_5y[fi, si, hi]; vis = ic_is[fi, si, hi]; voos = ic_oos[fi, si, hi]; v1520 = ic_1520[fi, si, hi]
                ret_2526 = (voos / vis) if (np.isfinite(vis) and np.isfinite(voos) and abs(vis) >= 0.005) else np.nan
                sign_flip = int(np.isfinite(v5) and np.isfinite(v1520) and abs(v5) >= 0.008 and abs(v1520) >= 0.008 and (v5 * v1520 < 0))
                row = {
                    "factor": col, "family": fam, "slice": snm, "horizon": f"{h}d",
                    "ic_5y": fmt(v5), "icir_5y": fmt(icir_5y[fi, si, hi], 1, 4),
                    "ic_is_2124": fmt(vis), "icir_is_2124": fmt(icir_is[fi, si, hi], 1, 4),
                    "ic_oos_2526": fmt(voos), "icir_oos_2526": fmt(icir_oos[fi, si, hi], 1, 4),
                    "oos_retention": fmt(ret_2526, 1, 3),
                    "ls_q20_5y_pct": fmt(ls_5y[fi, si, hi], 100.0, 3),
                    "ls_q20_is_2124_pct": fmt(ls_is[fi, si, hi], 100.0, 3),
                    "ls_q20_oos_2526_pct": fmt(ls_oos[fi, si, hi], 100.0, 3),
                    "top20_ex300_5y_pct": fmt(e3_5y[fi, si, hi], 100.0, 3),
                    "top20_ex300_is_2124_pct": fmt(e3_is[fi, si, hi], 100.0, 3),
                    "top20_ex300_oos_2526_pct": fmt(e3_oos[fi, si, hi], 100.0, 3),
                    "top20_ex500_5y_pct": fmt(e5_5y[fi, si, hi], 100.0, 3),
                    "top20_ex500_oos_2526_pct": fmt(e5_oos[fi, si, hi], 100.0, 3),
                    # Long-cycle 2015-2020 guardrail + 12Y overall
                    "ic_1520": fmt(v1520), "icir_1520": fmt(icir_1520[fi, si, hi], 1, 4),
                    "ls_q20_1520_pct": fmt(ls_1520[fi, si, hi], 100.0, 3),
                    "top20_ex300_1520_pct": fmt(e3_1520[fi, si, hi], 100.0, 3),
                    "sign_flip_1520_vs_5y": sign_flip,
                    "ic_1526": fmt(ic_1526[fi, si, hi]), "icir_1526": fmt(icir_1526[fi, si, hi], 1, 4),
                    "ls_q20_1526_pct": fmt(ls_1526[fi, si, hi], 100.0, 3),
                    "valid_days_2124": int(c_is[fi, si, hi]), "valid_days_2526": int(c_oos[fi, si, hi]),
                    "valid_days_1520": int(c_1520[fi, si, hi]),
                    "cov_2126": cov_2126, "non_zero_rate": nzr,
                }
                for yi_2, yr_2 in enumerate(YEARS_ALL):
                    row[f"ic_{yr_2}"] = fmt(ic_yr[fi, si, yi_2, hi])
                rows.append(row)

    lb = pd.DataFrame(rows)
    lb_path = cm.TRACK_DIR / "inst_fund_us_ic_leaderboard.csv"
    lb.to_csv(lb_path, index=False)
    print(f"[1C-Step6] Saved {lb_path} rows={len(lb):,} in {time.time()-t0:.1f}s", flush=True)

    # Build comprehensive task1c_fund_us_audit.json
    univ_audit = json.load(open(cm.CACHE_DIR / "univ_full_audit.json"))
    step5_audit = json.load(open(cm.CACHE_DIR / "step5_assembly_audit.json"))
    fam_counts = pd.Series([factor_family(c) for c in factor_cols]).value_counts().to_dict()

    def top_view(df_sub: pd.DataFrame, k: int = 20, sort_col: str = "abs_ic_oos"):
        s = df_sub.copy()
        s["abs_ic_oos"] = s["ic_oos_2526"].abs()
        s["abs_ic_5y"] = s["ic_5y"].abs()
        s = s.sort_values([sort_col, "abs_ic_5y"], ascending=False).head(k)
        keep = [
            "factor", "family", "ic_5y", "ic_is_2124", "ic_oos_2526", "icir_oos_2526",
            "ls_q20_oos_2526_pct", "top20_ex300_oos_2526_pct", "ic_1520", "ls_q20_1520_pct",
            "sign_flip_1520_vs_5y", "ic_2021", "ic_2022", "ic_2023", "ic_2024", "ic_2025", "ic_2026",
        ]
        return s[keep].to_dict("records")

    # Top 20 by family on UNIV_INST_200Y 20d (anchored on 2021-2026 / OOS 2025-2026)
    u200_20d = lb[(lb["slice"] == "UNIV_INST_200Y") & (lb["horizon"] == "20d") & (lb["valid_days_2526"] >= 120)]
    all_20d = lb[(lb["slice"] == "ALL") & (lb["horizon"] == "20d") & (lb["valid_days_2526"] >= 120)]

    top20_by_fam = {}
    for fam in sorted(fam_counts.keys()):
        top20_by_fam[fam] = top_view(u200_20d[u200_20d["family"] == fam], 20)

    # Ruthless US mapping & Pick verdict (what passed vs what was eliminated!)
    us_sub = u200_20d[u200_20d["family"] == "F5_US_CHAIN_CAPEX_MACRO"].copy()
    us_sub["abs_oos"] = us_sub["ic_oos_2526"].abs()
    us_sub["abs_is"] = us_sub["ic_is_2124"].abs()
    us_winners = us_sub[(us_sub["abs_oos"] >= 0.020) & (us_sub["ic_is_2124"] * us_sub["ic_oos_2526"] > 0)].sort_values("abs_oos", ascending=False)
    us_losers = us_sub[(us_sub["abs_oos"] < 0.012) | (us_sub["ic_is_2124"] * us_sub["ic_oos_2526"] < 0)].sort_values("abs_oos")

    # Pick 6 US features audit on UNIV_INST_200Y 20d
    pick_cols = [
        "f3_pick_cheap_ps_resid", "f3_pick_cheap_mgp_resid", "f3_roic_pb_resid_a10",
        "f2_pick_b46_bottom_inflect", "f2_pick_b46_score", "f2_pick_neg_ni_narrow_score",
        "f2_pick_peer_washout_52w", "f3_pick_cycle_top_warn", "f5_pick_washout_x_us_ignit5d",
    ]
    pick_verdict = u200_20d[u200_20d["factor"].isin(pick_cols)][
        ["factor", "ic_5y", "ic_is_2124", "ic_oos_2526", "ls_q20_oos_2526_pct", "top20_ex300_oos_2526_pct", "ic_1520"]
    ].to_dict("records")

    regime_tops = {}
    for rs in ["REG200_SURGE_WEEK1", "REG200_MANIA_BULL", "REG200_SLOW_TREND_BULL", "REG200_NON_BETA"]:
        sub_r = lb[(lb["slice"] == rs) & (lb["horizon"] == "20d") & (lb["valid_days_2124"] + lb["valid_days_2526"] >= 40)]
        regime_tops[rs] = top_view(sub_r, 10, sort_col="abs_ic_5y")

    audit = {
        "module": "Wave1_1C_Fundamentals_US_Mapping_FundHoldings",
        "evaluation_anchor": "Primary 2021-2026 (IS 2021-2024 vs OOS 2025-2026), 2015-2020 as Long-Cycle Guardrail",
        "total_factors": n_f,
        "family_counts": fam_counts,
        "universe_audit": univ_audit,
        "assembly_and_truncation_2024_12_31": step5_audit,
        "top20_overall_inst200y_20d": top_view(u200_20d, 20),
        "top20_overall_all_20d": top_view(all_20d, 20),
        "top20_20cm_core_20d": top_view(lb[(lb["slice"] == "UNIV_20CM_CORE") & (lb["horizon"] == "20d") & (lb["valid_days_2526"] >= 120)], 20),
        "top15_30cm_bj_20d": top_view(lb[(lb["slice"] == "UNIV_30CM_BJ") & (lb["horizon"] == "20d") & (lb["valid_days_2526"] >= 60)], 15),
        "top20_oos_by_family": top20_by_fam,
        "pick_6_us_features_verdict": pick_verdict,
        "us_mapping_ruthless_verdict": {
            "winners_consistent_oos_ge_002": us_winners[["factor", "ic_5y", "ic_is_2124", "ic_oos_2526", "ls_q20_oos_2526_pct", "ic_1520"]].head(15).to_dict("records"),
            "eliminated_weak_or_flipped": us_losers[["factor", "ic_5y", "ic_is_2124", "ic_oos_2526", "ls_q20_oos_2526_pct", "ic_1520"]].head(20).to_dict("records"),
        },
        "regime_top10_inst200y_20d": regime_tops,
        "peak_rss_mb": cm.rss_mb(),
        "worker_peak_rss_mb": round(max_yr_rss, 1),
    }

    with open(cm.TRACK_DIR / "task1c_fund_us_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    cm.check_mem_guard("Step6 complete")
    print(f"[1C-Step6] ALL DONE in {time.time()-t0:.1f}s | Peak RSS={cm.rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
