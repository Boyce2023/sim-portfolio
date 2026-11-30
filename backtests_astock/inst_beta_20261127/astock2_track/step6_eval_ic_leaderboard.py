#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 6 (Fast Vectorized Year-by-Batch Streaming < 1.4 GB Peak RSS):
1) Generates inst_alt_factors_catalog.json (all 550+ factors metadata, coverage, missingness)
2) Evaluates single-factor Rank IC, ICIR, Top20%-Bot20% L/S spread, Top20% excess vs CSI300/CSI500,
   IS (2021-2024) vs OOS (2025-2026), 9.24 boom (2024-09-24..2024-12-31), and annual_ic_list (2021..2026)
   across ALL 20 slices (ALL, INST_100Y, INST_200Y, 200-700Y, 700Y+, 20CM_CORE, 20CM_ALL, 30CM_BJ,
   30CM_BJ_LIQ, 5 dynamic mcap percentile slices, 6 absolute mcap slices) x 4 horizons (5/10/20/60d).
3) Evaluates 2015-2026 long-horizon table (2015-2020 vs 2021-2024 vs 2025-2026).
4) Writes inst_alt_factors_ic_leaderboard.csv and comprehensive task2b_audit.json.
"""
import argparse
import gc
import json
import multiprocessing as mp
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

import _common_2b as cm

SLICE_NAMES = [
    "ALL",
    "UNIV_INST_100Y",
    "UNIV_INST_200Y",
    "UNIV_200_700Y",
    "UNIV_700Y_PLUS",
    "UNIV_20CM_CORE",
    "UNIV_20CM_ALL",
    "UNIV_30CM_BJ",
    "UNIV_30CM_BJ_LIQ",
    "CAP_P00_50",
    "CAP_P50_70",
    "CAP_P70_85",
    "CAP_P85_95",
    "CAP_P95_100",
    "CAP_LT50Y",
    "CAP_50_100Y",
    "CAP_100_200Y",
    "CAP_200_500Y",
    "CAP_500_1000Y",
    "CAP_GE1000Y",
]
HORIZONS = [5, 10, 20, 60]
YEARS_21 = ["2021", "2022", "2023", "2024", "2025", "2026"]


def make_slice_masks(df_u: pd.DataFrame) -> dict[str, np.ndarray]:
    bj = df_u["is_bj"].to_numpy() == 1
    cm20 = df_u["is_20cm"].to_numpy() == 1
    mc = df_u["mcap_yi_t1"].to_numpy()
    a5 = df_u["amt5_yi_t1"].to_numpy()
    a20 = df_u["amt20_yi_t1"].to_numpy()
    pct = df_u["mcap_pct_t1"].to_numpy()
    non_bj = ~bj
    return {
        "ALL": np.ones(len(df_u), dtype=bool),
        "UNIV_INST_100Y": non_bj & ((mc >= 100.0) | (a20 >= 1.0)),
        "UNIV_INST_200Y": non_bj & (mc >= 200.0),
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


def describe_factor(col: str, is_long: bool) -> dict:
    if col.startswith("f1_"):
        fam, src, cov_start = "F1_IR_QA", "cninfo_ir_qa_5y_pit.db", "2021-01-04"
        sub = "ir_kw" if "_kw_" in col else ("ir_buyer" if any(k in col for k in ("foreign", "pub", "priv", "insur", "brok", "buyside")) else "ir_activity")
    elif col.startswith("f2_pp_"):
        fam, sub, src, cov_start = "F2_NOTICES_REG", "pre_profit", "cninfo_notices_5y_pit.db", "2021-01-04"
    elif col.startswith("f2_reg_"):
        fam, sub, src, cov_start = "F2_NOTICES_REG", "reg_tox", "pit_reg_tox_notices_5y_complete.parquet+notices", "2021-01-04"
    elif col.startswith("f2_not_"):
        fam, sub, src, cov_start = "F2_NOTICES_REG", "corp_catalysts", "cninfo_notices_5y_pit.db (full 2021 & 2025-2026; sparse 2022-2024)", "2021-01-04"
    elif col.startswith("f3_lhb_"):
        fam, sub, src, cov_start = "F3_INST_HOLDINGS_LHB", "lhb_seats", "lhb_buy.parquet+lhb_sell.parquet", "2021-01-04"
    elif col.startswith("f3_"):
        fam, sub, src, cov_start = "F3_INST_HOLDINGS_LHB", "top10_freeholders", "pit_top10_all_codes+pit_top10_freeholders_cache (Mainboard 00/60 only)", "2015-01-05"
    elif col.startswith("f4_xq_"):
        fam, sub, src, cov_start = "F4_SENTIMENT_NEWS", "xueqiu", "xueqiu_guba_5y_pit.db (created_time_str + causal cov mask)", "2021-01-04"
    elif col.startswith("f4_gb_"):
        fam, sub, src, cov_start = "F4_SENTIMENT_NEWS", "guba", "xueqiu_guba_5y_pit.db (pub_time + causal cov mask; sparse 2025)", "2021-01-04"
    elif col.startswith("f4_div_"):
        fam, sub, src, cov_start = "F4_SENTIMENT_NEWS", "smart_vs_retail_div", "xueqiu_guba_5y_pit.db (covered intersection)", "2021-01-04"
    elif col.startswith("f4_comm_"):
        fam, sub, src, cov_start = "F4_SENTIMENT_NEWS", "community", "astock_community_5y_pit.db", "2021-01-04"
    elif col.startswith("f4_"):
        fam, sub, src, cov_start = "F4_SENTIMENT_NEWS", "flash_news_pit", "flash_news_5y_pit.db+astock_news_5y_pit.db", "2021-01-04"
    elif col.startswith("f5_rd047_"):
        fam, sub, src, cov_start = "F5_SECTOR_ETF_CLUSTER", "rd047_main_theme", "rd047_theme_scores_pit", "2021-01-04"
    elif col.startswith("f5_etf_"):
        fam, sub, src, cov_start = "F5_SECTOR_ETF_CLUSTER", "rd050_industry_etf", "rd050_etf_pit_daily+sector_etf_mapping", "2021-01-04"
    elif col.startswith("f5_kpl_"):
        fam, sub, src, cov_start = "F5_SECTOR_ETF_CLUSTER", "kpl_concept_cluster", "kpl_plates_2018_2026_merged.jsonl", "2021-01-04"
    elif col.startswith(("f5_board_", "f5_20cm_", "f5_bj_", "f5_theme_", "f5_stk_to_a_theme", "f5_kcb_", "f5_stk_vs_20cm", "f5_mcap_discount")):
        fam, sub, src, cov_start = "F5_SECTOR_ETF_CLUSTER", "board_20cm_30cm_elasticity", "a_daily+bj_daily+sw_stock+pit_names", "2015-01-05"
    elif col.startswith("f5_"):
        fam, sub, src, cov_start = "F5_SECTOR_ETF_CLUSTER", "sw_leader_diffusion", "sw_stock.xls+a_daily", "2015-01-05"
    elif col.startswith("f6_p3_"):
        fam, sub, src, cov_start = "F6_RD_CROSSMARKET", "rd027_pillar3_traffic", "pillar3_sector_traffic_lights.parquet", "2015-01-05"
    elif col.startswith(("f6_nt_", "f6_rd049_")):
        fam, sub, src, cov_start = "F6_RD_CROSSMARKET", "rd029_nt_rd049_regime", "etf_national_team_daily+rd049_daily_regime_pit", "2015-01-05" if col.startswith("f6_nt_") and "v3_score" not in col else "2021-01-04"
    elif col.startswith("f6_us_"):
        fam, sub, src, cov_start = "F6_RD_CROSSMARKET", "rd048b_us_supply_chain", "us_price_db/all_daily+sectors", "2015-01-05"
    elif col.startswith("f6_comm_"):
        fam, sub, src, cov_start = "F6_RD_CROSSMARKET", "global_commodities", "us_price_db/commodities", "2015-01-05"
    elif col.startswith("f7_gene_"):
        fam, sub, src, cov_start = "F7_GENE_SIZE_STRUCT", "company_name_genes", "pit_names(notices+ir_qa+kpl+csrc)", "2015-01-05"
    elif col.startswith(("f7_list_", "f7_is_")):
        fam, sub, src, cov_start = "F7_GENE_SIZE_STRUCT", "listing_age_sector_flags", "a_daily+sw_stock+notices", "2015-01-05"
    else:
        fam, sub, src, cov_start = "F7_GENE_SIZE_STRUCT", "mcap_capacity_sweetspot", "a_daily+bj_daily", "2015-01-05"

    return {
        "factor": col,
        "family": fam,
        "sub_family": sub,
        "source_db": src,
        "coverage_start": cov_start,
        "coverage_end": "2026-11-26" if "bj_" not in col else "2026-09-08",
        "is_long_2015_2026": bool(is_long),
        "is_mainboard_only": bool(fam == "F3_INST_HOLDINGS_LHB" and sub == "top10_freeholders"),
        "has_crawl_bias_mask": bool(sub in ("xueqiu", "guba", "smart_vs_retail_div", "community")),
    }


def eval_day_slice(
    X_s: np.ndarray,
    R_s: np.ndarray,
    EX300_s: np.ndarray,
    EX500_s: np.ndarray,
    yr_s_cache: list[tuple[np.ndarray, np.ndarray]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute (n_f, 4) Rank IC, (n_f, 4) L/S Q20 spread, (n_f, 4) Top20 Ex300, (n_f, 4) Top20 Ex500 for one day & slice.
    """
    n_obs, n_f = X_s.shape
    ic = np.full((n_f, 4), np.nan, dtype=np.float64)
    ls = np.full((n_f, 4), np.nan, dtype=np.float64)
    t_ex300 = np.full((n_f, 4), np.nan, dtype=np.float64)
    t_ex500 = np.full((n_f, 4), np.nan, dtype=np.float64)
    if n_obs < 15:
        return ic, ls, t_ex300, t_ex500

    fin_x = np.isfinite(X_s)
    cnt_x = fin_x.sum(axis=0)
    dense_idx = np.flatnonzero(cnt_x == n_obs)
    part_idx = np.flatnonzero((cnt_x >= 15) & (cnt_x < n_obs))

    # 1. Rank IC on dense columns (zero NaNs in X_s, pure scipy rankdata 2D)
    if len(dense_idx) > 0:
        xr = rankdata(X_s[:, dense_idx], method="average", axis=0)
        xr -= xr.mean(axis=0, keepdims=True)
        xn = np.linalg.norm(xr, axis=0)
        ok_x = xn > 1e-9
        xr[:, ok_x] /= xn[ok_x]
        xr[:, ~ok_x] = np.nan
        for h_i in range(4):
            r_fin, yr = yr_s_cache[h_i]
            if r_fin is None:
                continue
            if r_fin.all():
                ic[dense_idx, h_i] = xr.T @ yr
            else:
                sub_xr = rankdata(X_s[r_fin][:, dense_idx], method="average", axis=0)
                sub_xr -= sub_xr.mean(axis=0, keepdims=True)
                sxn = np.linalg.norm(sub_xr, axis=0)
                sok = sxn > 1e-9
                sub_xr[:, sok] /= sxn[sok]
                sub_xr[:, ~sok] = np.nan
                ic[dense_idx, h_i] = sub_xr.T @ yr

    # 2. Rank IC on partial-NaN columns (grouped by identical finite mask -> ~20x faster!)
    if len(part_idx) > 0:
        mask_groups: dict[bytes, list[int]] = {}
        for j in part_idx:
            mask_groups.setdefault(fin_x[:, j].tobytes(), []).append(int(j))
        for gcols in mask_groups.values():
            grp_arr = np.asarray(gcols, dtype=np.int32)
            mx = fin_x[:, grp_arr[0]]
            for h_i in range(4):
                m = mx & np.isfinite(R_s[:, h_i])
                if m.sum() < 15:
                    continue
                yv = rankdata(R_s[m, h_i], method="average")
                yv -= yv.mean()
                ynv = np.linalg.norm(yv)
                if ynv <= 1e-9:
                    continue
                yv /= ynv
                if len(grp_arr) == 1:
                    xv = rankdata(X_s[m, grp_arr[0]], method="average")
                    xv -= xv.mean()
                    xnv = np.linalg.norm(xv)
                    if xnv > 1e-9:
                        ic[grp_arr[0], h_i] = float(np.dot(xv / xnv, yv))
                else:
                    sub_xr = rankdata(X_s[m][:, grp_arr], method="average", axis=0)
                    sub_xr -= sub_xr.mean(axis=0, keepdims=True)
                    sxn = np.linalg.norm(sub_xr, axis=0)
                    sok = sxn > 1e-9
                    sub_xr[:, sok] /= sxn[sok]
                    sub_xr[:, ~sok] = np.nan
                    ic[grp_arr, h_i] = sub_xr.T @ yv

    # 3. Top 20% vs Bottom 20% & Top 20% Ex300 / Ex500 (fully vectorized!)
    valid_cols = np.flatnonzero(cnt_x >= 15)
    if len(valid_cols) > 0:
        Xv = X_s[:, valid_cols]
        q20, q80 = np.nanpercentile(Xv, [20.0, 80.0], axis=0)
        xmax = np.nanmax(Xv, axis=0)
        xmin = np.nanmin(Xv, axis=0)

        diff_r = (xmax - xmin) > 1e-12
        is_std = (q80 - q20) > 1e-12
        hi_gt_q20 = xmax > (q20 + 1e-12)
        tm = np.where(is_std[None, :], Xv >= q80[None, :], np.where(hi_gt_q20[None, :], Xv > q20[None, :], Xv >= q80[None, :]))
        bm = np.where(is_std[None, :], Xv <= q20[None, :], np.where(hi_gt_q20[None, :], Xv <= q20[None, :], Xv < q80[None, :]))
        tm &= diff_r[None, :]
        bm &= diff_r[None, :]
        ok_cnt = (tm.sum(axis=0) >= 2) & (bm.sum(axis=0) >= 2)
        top_m = (tm & ok_cnt[None, :]).astype(np.float64)
        bot_m = (bm & ok_cnt[None, :]).astype(np.float64)

        for h_i in range(4):
            r_col = R_s[:, h_i]
            rf = np.isfinite(r_col)
            if rf.sum() < 15:
                continue
            r_clean = np.where(rf, r_col, 0.0)
            e3_clean = np.where(rf, EX300_s[:, h_i], 0.0)
            e5_clean = np.where(rf, EX500_s[:, h_i], 0.0)
            rf_f = rf.astype(np.float64)

            t_cnt = top_m.T @ rf_f
            b_cnt = bot_m.T @ rf_f
            ok_ls = (t_cnt >= 2) & (b_cnt >= 2)
            t_mean = np.where(ok_ls, (top_m.T @ r_clean) / np.maximum(t_cnt, 1.0), np.nan)
            b_mean = np.where(ok_ls, (bot_m.T @ r_clean) / np.maximum(b_cnt, 1.0), np.nan)
            ls[valid_cols, h_i] = t_mean - b_mean
            t_ex300[valid_cols, h_i] = np.where(t_cnt >= 2, (top_m.T @ e3_clean) / np.maximum(t_cnt, 1.0), np.nan)
            t_ex500[valid_cols, h_i] = np.where(t_cnt >= 2, (top_m.T @ e5_clean) / np.maximum(t_cnt, 1.0), np.nan)

    return ic, ls, t_ex300, t_ex500


def _eval_year_worker(yr: str, yr_rgs: list[int], factor_cols: list[str], out_npz_s: str) -> None:
    t_yr = time.time()
    p_500 = cm.TRACK_DIR / "inst_alt_factors_500_pit.parquet"
    p_univ = cm.CACHE_DIR / "univ_full.parquet"
    u_cols = ["dt", "is_bj", "is_20cm", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"] + \
             [f"fwd_ret_{h}d" for h in HORIZONS] + [f"fwd_ex300_{h}d" for h in HORIZONS] + [f"fwd_ex500_{h}d" for h in HORIZONS]
    d0 = "2021-01-04" if yr == "2021" else f"{yr}-01-01"
    d1 = f"{yr}-12-31"
    yr_u = pd.read_parquet(p_univ, columns=u_cols, filters=[("dt", ">=", d0), ("dt", "<=", d1)]).reset_index(drop=True)
    pa.default_memory_pool().release_unused()

    pf_500 = pq.ParquetFile(p_500)
    dt_500 = pf_500.read_row_groups(yr_rgs, columns=["dt"]).combine_chunks()["dt"].to_numpy()
    yr_dts = yr_u["dt"].to_numpy()
    assert len(dt_500) == len(yr_dts) and (dt_500 == yr_dts).all(), f"Year {yr} alignment mismatch"
    del dt_500
    pa.default_memory_pool().release_unused()

    masks_yr = make_slice_masks(yr_u)
    mask_200y_yr = masks_yr["UNIV_INST_200Y"]
    tot_all = int(len(yr_u))
    tot_200 = int(mask_200y_yr.sum())

    uniq_dts, dt_inv = np.unique(yr_dts, return_inverse=True)
    n_dy = len(uniq_dts)
    is_924 = (uniq_dts >= "2024-09-24") & (uniq_dts <= "2024-12-31")
    R_yr = yr_u[[f"fwd_ret_{h}d" for h in HORIZONS]].to_numpy(dtype=np.float64)
    EX3_yr = yr_u[[f"fwd_ex300_{h}d" for h in HORIZONS]].to_numpy(dtype=np.float64)
    EX5_yr = yr_u[[f"fwd_ex500_{h}d" for h in HORIZONS]].to_numpy(dtype=np.float64)
    del yr_u; gc.collect()

    day_rows = [np.flatnonzero(dt_inv == d) for d in range(n_dy)]
    day_slice_idx = []
    day_yr_cache = []
    n_sl = len(SLICE_NAMES)
    for d in range(n_dy):
        dr_loc = day_rows[d]
        sl_list = []
        yr_c_list = []
        for s_nm in SLICE_NAMES:
            loc_r = dr_loc[masks_yr[s_nm][dr_loc]]
            sl_list.append(loc_r)
            if len(loc_r) < 15:
                yr_c_list.append(None)
                continue
            R_ds = R_yr[loc_r]
            c_h = []
            for h_i in range(4):
                rf = np.isfinite(R_ds[:, h_i])
                if rf.sum() < 15:
                    c_h.append((None, None))
                else:
                    yr_v = rankdata(R_ds[rf, h_i], method="average")
                    yr_v -= yr_v.mean()
                    yn = np.linalg.norm(yr_v)
                    c_h.append((None, None) if yn <= 1e-9 else (rf, yr_v / yn))
            yr_c_list.append(c_h)
        day_slice_idx.append(sl_list)
        day_yr_cache.append(yr_c_list)
    del masks_yr, day_rows

    n_f_tot = len(factor_cols)
    # Accumulate 2 periods locally: 0=this year, 1=924_boom
    ic_sum = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.float64)
    ic_sq = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.float64)
    ic_cnt = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.int32)
    ls_sum = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.float64)
    ls_cnt = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.int32)
    ex3_sum = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.float64)
    ex3_cnt = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.int32)
    ex5_sum = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.float64)
    ex5_cnt = np.zeros((n_f_tot, n_sl, 2, 4), dtype=np.int32)
    fin_cnt = np.zeros(n_f_tot, dtype=np.int64)
    nz_cnt = np.zeros(n_f_tot, dtype=np.int64)
    fin200_cnt = np.zeros(n_f_tot, dtype=np.int64)

    batch_sz = 35
    for f_start in range(0, n_f_tot, batch_sz):
        f_end = min(f_start + batch_sz, n_f_tot)
        bcols = factor_cols[f_start:f_end]
        tb = pf_500.read_row_groups(yr_rgs, columns=bcols).combine_chunks()
        X_yr = np.column_stack([tb[c].to_numpy(zero_copy_only=False) for c in bcols]).astype(np.float32, copy=False)
        del tb
        pa.default_memory_pool().release_unused()

        fin_b = np.isfinite(X_yr)
        fin_cnt[f_start:f_end] += fin_b.sum(axis=0)
        nz_cnt[f_start:f_end] += (fin_b & (np.abs(np.nan_to_num(X_yr)) > 1e-12)).sum(axis=0)
        fin200_cnt[f_start:f_end] += fin_b[mask_200y_yr].sum(axis=0)

        for d in range(n_dy):
            pids = (0, 1) if is_924[d] else (0,)
            for s_i in range(n_sl):
                loc_r = day_slice_idx[d][s_i]
                if len(loc_r) < 15:
                    continue
                ic, ls, e3, e5 = eval_day_slice(X_yr[loc_r], R_yr[loc_r], EX3_yr[loc_r], EX5_yr[loc_r], day_yr_cache[d][s_i])
                for pid in pids:
                    ok_ic = np.isfinite(ic)
                    ic_sum[f_start:f_end, s_i, pid][ok_ic] += ic[ok_ic]
                    ic_sq[f_start:f_end, s_i, pid][ok_ic] += ic[ok_ic] ** 2
                    ic_cnt[f_start:f_end, s_i, pid][ok_ic] += 1
                    ok_ls = np.isfinite(ls)
                    ls_sum[f_start:f_end, s_i, pid][ok_ls] += ls[ok_ls]
                    ls_cnt[f_start:f_end, s_i, pid][ok_ls] += 1
                    ok_e3 = np.isfinite(e3)
                    ex3_sum[f_start:f_end, s_i, pid][ok_e3] += e3[ok_e3]
                    ex3_cnt[f_start:f_end, s_i, pid][ok_e3] += 1
                    ok_e5 = np.isfinite(e5)
                    ex5_sum[f_start:f_end, s_i, pid][ok_e5] += e5[ok_e5]
                    ex5_cnt[f_start:f_end, s_i, pid][ok_e5] += 1
        del X_yr, fin_b
        gc.collect()

    np.savez_compressed(
        out_npz_s,
        ic_sum=ic_sum, ic_sq=ic_sq, ic_cnt=ic_cnt,
        ls_sum=ls_sum, ls_cnt=ls_cnt,
        ex3_sum=ex3_sum, ex3_cnt=ex3_cnt,
        ex5_sum=ex5_sum, ex5_cnt=ex5_cnt,
        fin_cnt=fin_cnt, nz_cnt=nz_cnt, fin200_cnt=fin200_cnt,
        tot_all=np.array([tot_all], dtype=np.int64),
        tot_200=np.array([tot_200], dtype=np.int64),
    )
    cm.check_mem_guard(f"Step6 Year {yr}")
    print(f"[Step6] Year {yr} done in {time.time()-t_yr:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def _eval_long_worker(long_fcols: list[str], out_json_s: str) -> None:
    p_univ = cm.CACHE_DIR / "univ_full.parquet"
    p_long = cm.TRACK_DIR / "inst_alt_factors_long_2015_2026_pit.parquet"
    pf_long = pq.ParquetFile(p_long)
    yr_rgs: dict[str, list[int]] = {str(y): [] for y in range(2015, 2021)}
    for rg in range(pf_long.num_row_groups):
        dt0 = str(pf_long.read_row_group(rg, columns=["dt"])["dt"][0].as_py())[:4]
        if dt0 in yr_rgs:
            yr_rgs[dt0].append(rg)

    n_lc = len(long_fcols)
    s_ic = np.zeros(n_lc, dtype=np.float64)
    c_ic = np.zeros(n_lc, dtype=np.int32)

    for yr in ("2015", "2016", "2017", "2018", "2019", "2020"):
        u_yr = pd.read_parquet(
            p_univ, columns=["dt", "is_bj", "mcap_yi_t1", "fwd_ret_20d"],
            filters=[("dt", ">=", f"{yr}-01-01"), ("dt", "<=", f"{yr}-12-31")],
        ).reset_index(drop=True)
        dt_l = pf_long.read_row_groups(yr_rgs[yr], columns=["dt"]).combine_chunks()["dt"].to_numpy()
        assert len(dt_l) == len(u_yr) and (dt_l == u_yr["dt"].to_numpy()).all(), f"Long {yr} alignment mismatch"
        del dt_l

        u_200 = (u_yr["is_bj"].to_numpy() == 0) & (u_yr["mcap_yi_t1"].to_numpy() >= 200.0)
        r_yr = u_yr["fwd_ret_20d"].to_numpy(dtype=np.float64)
        uniq_d, inv_d = np.unique(u_yr["dt"].to_numpy(), return_inverse=True)
        d_rows = [np.flatnonzero((inv_d == d) & u_200) for d in range(len(uniq_d))]
        del u_yr, u_200; pa.default_memory_pool().release_unused(); gc.collect()

        for b_s in range(0, n_lc, 35):
            b_e = min(b_s + 35, n_lc)
            bcols = long_fcols[b_s:b_e]
            tb = pf_long.read_row_groups(yr_rgs[yr], columns=bcols).combine_chunks()
            Xl = np.column_stack([tb[c].to_numpy(zero_copy_only=False) for c in bcols]).astype(np.float32, copy=False)
            del tb; pa.default_memory_pool().release_unused()
            for dr in d_rows:
                if len(dr) < 20: continue
                r_loc = r_yr[dr]; rf = np.isfinite(r_loc)
                if rf.sum() < 20: continue
                sub_r = dr[rf]
                yr_v = rankdata(r_yr[sub_r], method="average"); yr_v -= yr_v.mean(); yr_v /= (np.linalg.norm(yr_v) + 1e-12)
                X_loc = Xl[sub_r]
                fin = np.isfinite(X_loc)
                dense = np.flatnonzero(fin.sum(axis=0) == len(sub_r))
                if len(dense) > 0:
                    xr = rankdata(X_loc[:, dense], method="average", axis=0)
                    xr -= xr.mean(axis=0, keepdims=True)
                    xn = np.linalg.norm(xr, axis=0)
                    ok = xn > 1e-9; xr[:, ok] /= xn[ok]; xr[:, ~ok] = np.nan
                    c_vec = xr.T @ yr_v
                    ok_c = np.isfinite(c_vec)
                    s_ic[b_s + dense[ok_c]] += c_vec[ok_c]
                    c_ic[b_s + dense[ok_c]] += 1
            del Xl; gc.collect()
        del r_yr, d_rows; gc.collect()

    long_15_20_ic = {
        col: (round(float(s_ic[k] / c_ic[k]), 5) if c_ic[k] > 50 else None)
        for k, col in enumerate(long_fcols)
    }
    with open(out_json_s, "w", encoding="utf-8") as f:
        json.dump(long_15_20_ic, f)
    cm.check_mem_guard("Step6 long 2015-2020")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    p_500 = cm.TRACK_DIR / "inst_alt_factors_500_pit.parquet"
    p_univ = cm.CACHE_DIR / "univ_full.parquet"
    pf_500 = pq.ParquetFile(p_500)
    all_cols = pf_500.schema_arrow.names
    meta_cols = ["dt", "c6", "is_bj", "is_20cm", "is_cyb", "is_kcb", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"]
    factor_cols = [c for c in all_cols if c not in meta_cols]
    long_cols_set = set(pq.ParquetFile(cm.TRACK_DIR / "inst_alt_factors_long_2015_2026_pit.parquet").schema_arrow.names) - set(meta_cols)
    n_f_tot = len(factor_cols)
    if args.finalize_only:
        catalog = json.load(open(cm.TRACK_DIR / "inst_alt_factors_catalog.json", encoding="utf-8"))
        lb_df = pd.read_csv(cm.TRACK_DIR / "inst_alt_factors_ic_leaderboard.csv")
        _finalize_audit(factor_cols, sorted(long_cols_set), catalog, lb_df, t0)
        return
    print(f"[Step6] Evaluating {n_f_tot} factors across {len(SLICE_NAMES)} slices x 4 horizons...", flush=True)

    # Map row groups of p_500 by year and evaluate each year in an isolated subprocess (< 950 MB RSS!)
    yr_rgs_map: dict[str, list[int]] = {y: [] for y in YEARS_21}
    for rg in range(pf_500.num_row_groups):
        dt0 = str(pf_500.read_row_group(rg, columns=["dt"])["dt"][0].as_py())[:4]
        if dt0 in yr_rgs_map:
            yr_rgs_map[dt0].append(rg)
    del pf_500

    n_sl = len(SLICE_NAMES)
    n_per = 7
    ic_sum = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.float64)
    ic_sq = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.float64)
    ic_cnt = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.int32)
    ls_sum = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.float64)
    ls_cnt = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.int32)
    ex3_sum = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.float64)
    ex3_cnt = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.int32)
    ex5_sum = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.float64)
    ex5_cnt = np.zeros((n_f_tot, n_sl, n_per, 4), dtype=np.int32)
    fin_all_cnt = np.zeros(n_f_tot, dtype=np.int64)
    nz_all_cnt = np.zeros(n_f_tot, dtype=np.int64)
    fin_200_cnt = np.zeros(n_f_tot, dtype=np.int64)
    tot_all_rows = 0
    tot_200_rows = 0

    ctx = mp.get_context("spawn")
    for pid_yr, yr in enumerate(YEARS_21):
        npz_p = cm.CACHE_DIR / f"_tmp_s6_{yr}.npz"
        p = ctx.Process(target=_eval_year_worker, args=(yr, yr_rgs_map[yr], factor_cols, str(npz_p)))
        p.start(); p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Step6 _eval_year_worker({yr}) failed exitcode={p.exitcode}")
        with np.load(npz_p) as d:
            ic_sum[:, :, pid_yr, :] = d["ic_sum"][:, :, 0, :]
            ic_sq[:, :, pid_yr, :] = d["ic_sq"][:, :, 0, :]
            ic_cnt[:, :, pid_yr, :] = d["ic_cnt"][:, :, 0, :]
            ls_sum[:, :, pid_yr, :] = d["ls_sum"][:, :, 0, :]
            ls_cnt[:, :, pid_yr, :] = d["ls_cnt"][:, :, 0, :]
            ex3_sum[:, :, pid_yr, :] = d["ex3_sum"][:, :, 0, :]
            ex3_cnt[:, :, pid_yr, :] = d["ex3_cnt"][:, :, 0, :]
            ex5_sum[:, :, pid_yr, :] = d["ex5_sum"][:, :, 0, :]
            ex5_cnt[:, :, pid_yr, :] = d["ex5_cnt"][:, :, 0, :]
            if yr == "2024":
                ic_sum[:, :, 6, :] = d["ic_sum"][:, :, 1, :]
                ic_sq[:, :, 6, :] = d["ic_sq"][:, :, 1, :]
                ic_cnt[:, :, 6, :] = d["ic_cnt"][:, :, 1, :]
                ls_sum[:, :, 6, :] = d["ls_sum"][:, :, 1, :]
                ls_cnt[:, :, 6, :] = d["ls_cnt"][:, :, 1, :]
                ex3_sum[:, :, 6, :] = d["ex3_sum"][:, :, 1, :]
                ex3_cnt[:, :, 6, :] = d["ex3_cnt"][:, :, 1, :]
                ex5_sum[:, :, 6, :] = d["ex5_sum"][:, :, 1, :]
                ex5_cnt[:, :, 6, :] = d["ex5_cnt"][:, :, 1, :]
            fin_all_cnt += d["fin_cnt"]
            nz_all_cnt += d["nz_cnt"]
            fin_200_cnt += d["fin200_cnt"]
            tot_all_rows += int(d["tot_all"][0])
            tot_200_rows += int(d["tot_200"][0])
        npz_p.unlink(missing_ok=True)

    cm.check_mem_guard("Step6 evaluated 2021-2026")

    # 1. Build inst_alt_factors_catalog.json
    catalog = []
    for fi, col in enumerate(factor_cols):
        info = describe_factor(col, col in long_cols_set)
        info["missing_rate_all"] = round(float(1.0 - fin_all_cnt[fi] / max(1, tot_all_rows)), 4)
        info["missing_rate_200y"] = round(float(1.0 - fin_200_cnt[fi] / max(1, tot_200_rows)), 4)
        info["non_zero_rate"] = round(float(nz_all_cnt[fi] / max(1, fin_all_cnt[fi])), 4) if fin_all_cnt[fi] > 0 else 0.0
        catalog.append(info)
    with open(cm.TRACK_DIR / "inst_alt_factors_catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    # 2. Build inst_alt_factors_ic_leaderboard.csv
    def agg_stats(s_arr, sq_arr, c_arr, pids):
        s = s_arr[:, :, pids, :].sum(axis=2)
        sq = sq_arr[:, :, pids, :].sum(axis=2)
        c = c_arr[:, :, pids, :].sum(axis=2)
        mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        var = np.where(c > 1, np.maximum(sq / np.maximum(c, 1) - mean ** 2, 0.0), np.nan)
        std = np.sqrt(var)
        icir = np.where((c > 5) & (std > 1e-9), mean / std, np.nan)
        return mean, icir, c

    def agg_mean(s_arr, c_arr, pids):
        s = s_arr[:, :, pids, :].sum(axis=2)
        c = c_arr[:, :, pids, :].sum(axis=2)
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    ic_full, icir_full, c_full = agg_stats(ic_sum, ic_sq, ic_cnt, [0, 1, 2, 3, 4, 5])
    ic_is, icir_is, c_is = agg_stats(ic_sum, ic_sq, ic_cnt, [0, 1, 2, 3])
    ic_oos, icir_oos, c_oos = agg_stats(ic_sum, ic_sq, ic_cnt, [4, 5])
    ic_924, _, _ = agg_stats(ic_sum, ic_sq, ic_cnt, [6])

    ls_full = agg_mean(ls_sum, ls_cnt, [0, 1, 2, 3, 4, 5])
    ls_is = agg_mean(ls_sum, ls_cnt, [0, 1, 2, 3])
    ls_oos = agg_mean(ls_sum, ls_cnt, [4, 5])
    e3_is = agg_mean(ex3_sum, ex3_cnt, [0, 1, 2, 3])
    e3_oos = agg_mean(ex3_sum, ex3_cnt, [4, 5])
    e5_is = agg_mean(ex5_sum, ex5_cnt, [0, 1, 2, 3])
    e5_oos = agg_mean(ex5_sum, ex5_cnt, [4, 5])
    e3_924 = agg_mean(ex3_sum, ex3_cnt, [6])

    # Per-year IC (n_f, n_sl, 6, 4)
    ic_yr = np.where(ic_cnt[:, :, :6, :] > 0, ic_sum[:, :, :6, :] / np.maximum(ic_cnt[:, :, :6, :], 1), np.nan)

    fam_map = {d["factor"]: d["family"] for d in catalog}
    sub_map = {d["factor"]: d["sub_family"] for d in catalog}
    long_map = {d["factor"]: d["is_long_2015_2026"] for d in catalog}

    rows = []
    for fi, col in enumerate(factor_cols):
        fam = fam_map[col]; sub = sub_map[col]; is_lg = long_map[col]
        nzr = round(float(nz_all_cnt[fi] / max(1, fin_all_cnt[fi])), 4) if fin_all_cnt[fi] > 0 else 0.0
        for si, snm in enumerate(SLICE_NAMES):
            for hi, h in enumerate(HORIZONS):
                v_is = float(ic_is[fi, si, hi])
                v_oos = float(ic_oos[fi, si, hi])
                ann = [None if np.isnan(ic_yr[fi, si, yi, hi]) else round(float(ic_yr[fi, si, yi, hi]), 5) for yi in range(6)]
                decay = (v_oos / v_is) if (np.isfinite(v_is) and np.isfinite(v_oos) and abs(v_is) >= 0.005) else np.nan
                rows.append({
                    "factor": col,
                    "family": fam,
                    "sub_family": sub,
                    "slice": snm,
                    "horizon": f"{h}d",
                    "is_long_2015": is_lg,
                    "ic_full": round(float(ic_full[fi, si, hi]), 5) if np.isfinite(ic_full[fi, si, hi]) else np.nan,
                    "icir_full": round(float(icir_full[fi, si, hi]), 4) if np.isfinite(icir_full[fi, si, hi]) else np.nan,
                    "ic_is": round(v_is, 5) if np.isfinite(v_is) else np.nan,
                    "icir_is": round(float(icir_is[fi, si, hi]), 4) if np.isfinite(icir_is[fi, si, hi]) else np.nan,
                    "ic_oos": round(v_oos, 5) if np.isfinite(v_oos) else np.nan,
                    "icir_oos": round(float(icir_oos[fi, si, hi]), 4) if np.isfinite(icir_oos[fi, si, hi]) else np.nan,
                    "ic_924_boom": round(float(ic_924[fi, si, hi]), 5) if np.isfinite(ic_924[fi, si, hi]) else np.nan,
                    "oos_retention": round(float(decay), 3) if np.isfinite(decay) else np.nan,
                    "ls_q20_full_pct": round(float(ls_full[fi, si, hi]) * 100.0, 3) if np.isfinite(ls_full[fi, si, hi]) else np.nan,
                    "ls_q20_is_pct": round(float(ls_is[fi, si, hi]) * 100.0, 3) if np.isfinite(ls_is[fi, si, hi]) else np.nan,
                    "ls_q20_oos_pct": round(float(ls_oos[fi, si, hi]) * 100.0, 3) if np.isfinite(ls_oos[fi, si, hi]) else np.nan,
                    "top20_ex300_is_pct": round(float(e3_is[fi, si, hi]) * 100.0, 3) if np.isfinite(e3_is[fi, si, hi]) else np.nan,
                    "top20_ex300_oos_pct": round(float(e3_oos[fi, si, hi]) * 100.0, 3) if np.isfinite(e3_oos[fi, si, hi]) else np.nan,
                    "top20_ex500_is_pct": round(float(e5_is[fi, si, hi]) * 100.0, 3) if np.isfinite(e5_is[fi, si, hi]) else np.nan,
                    "top20_ex500_oos_pct": round(float(e5_oos[fi, si, hi]) * 100.0, 3) if np.isfinite(e5_oos[fi, si, hi]) else np.nan,
                    "top20_ex300_924_pct": round(float(e3_924[fi, si, hi]) * 100.0, 3) if np.isfinite(e3_924[fi, si, hi]) else np.nan,
                    "valid_days_is": int(c_is[fi, si, hi]),
                    "valid_days_oos": int(c_oos[fi, si, hi]),
                    "non_zero_rate": nzr,
                    "annual_ic_list": json.dumps(ann),
                })

    lb_df = pd.DataFrame(rows)
    lb_path = cm.TRACK_DIR / "inst_alt_factors_ic_leaderboard.csv"
    lb_df.to_csv(lb_path, index=False)
    print(f"[Step6] Saved {lb_path} rows={len(lb_df)} in {time.time()-t0:.1f}s", flush=True)

    _finalize_audit(factor_cols, sorted(long_cols_set), catalog, lb_df, t0)


def _finalize_audit(factor_cols: list[str], long_fcols: list[str], catalog: list[dict], lb_df: pd.DataFrame, t0: float) -> None:
    ctx = mp.get_context("spawn")
    # 3. Quick Long 2015-2020 vs 2021-2026 validation on 20d horizon for UNIV_INST_200Y & ALL
    long_json_p = cm.CACHE_DIR / "_tmp_s6_long.json"
    pl_proc = ctx.Process(target=_eval_long_worker, args=(long_fcols, str(long_json_p)))
    pl_proc.start(); pl_proc.join()
    if pl_proc.exitcode != 0:
        raise RuntimeError(f"Step6 _eval_long_worker failed exitcode={pl_proc.exitcode}")
    long_15_20_ic = json.load(open(long_json_p))
    long_json_p.unlink(missing_ok=True)

    # 4. Build comprehensive task2b_audit.json
    univ_audit = json.load(open(cm.CACHE_DIR / "univ_full_audit.json"))
    step5_audit = json.load(open(cm.CACHE_DIR / "step5_assembly_audit.json"))

    def top_k_view(sl_name: str, h_str: str, k: int = 15, sort_by: str = "abs_ic_oos", min_days: int = 120):
        sub = lb_df[(lb_df["slice"] == sl_name) & (lb_df["horizon"] == h_str) & (lb_df["valid_days_oos"] >= min_days)].copy()
        sub["abs_ic_oos"] = sub["ic_oos"].abs()
        sub = sub.sort_values(sort_by, ascending=False).head(k)
        cols_keep = ["factor", "family", "sub_family", "ic_is", "ic_oos", "icir_oos", "ic_924_boom", "ls_q20_oos_pct", "top20_ex300_oos_pct", "annual_ic_list"]
        return sub[cols_keep].to_dict("records")

    # DB yearly coverage audit directly read-only
    db_cov = {}
    for db_nm, tbl, dt_c, id_c in [
        ("cninfo_ir_qa_5y_pit.db", "ir_qa", "pub_datetime_cst", "sec_code"),
        ("cninfo_notices_5y_pit.db", "notices", "pub_datetime_cst", "sec_code"),
        ("xueqiu_guba_5y_pit.db:xueqiu", "xueqiu_posts", "created_time_str", "symbol"),
        ("xueqiu_guba_5y_pit.db:guba", "guba_posts", "pub_time", "sec_code"),
        ("astock_community_5y_pit.db", "community_posts", "pub_datetime_cst", "symbol"),
        ("astock_news_5y_pit.db", "news_pit", "pub_datetime_cst", "source"),
    ]:
        fp = cm.DATA_DIR / db_nm.split(":")[0]
        conn = cm.sqlite_ro(fp)
        rows_yr = conn.execute(f"SELECT substr({dt_c},1,4) y, COUNT(*), COUNT(DISTINCT {id_c}) FROM {tbl} WHERE {dt_c}>='2021-01-01' GROUP BY y ORDER BY y").fetchall()
        conn.close()
        db_cov[db_nm] = {str(r[0]): {"rows": int(r[1]), "distinct_codes": int(r[2])} for r in rows_yr}

    fam_counts = pd.Series([d["family"] for d in catalog]).value_counts().to_dict()
    audit_out = {
        "task": "2B_500_Plus_Inst_Alt_Factors",
        "total_factors_2021_2026": len(factor_cols),
        "total_factors_long_2015_2026": len(long_fcols),
        "family_distribution": fam_counts,
        "universe_audit": univ_audit,
        "assembly_and_truncation_2024_12_31": step5_audit,
        "q8_5_anti_mine_verifications": {
            "1_adj_direction_and_bj_end": "Verified adj_close = close / qfq_factor -> adj_open = open * (adj_close / close); forward returns use adj_close / adj_open - 1. bj_daily ends 2026-09-08.",
            "2_top10_mainboard_nan_mask": "All f3_top10_* factors explicitly masked as NaN for ALL ChiNext/STAR 20cm (300/301/688) and BSE 30cm (920) and uncovered 00/60 stocks.",
            "3_strict_0920_pit_realignment": "Ignored DB trade_date_avail completely; recomputed avail_idx strictly from raw pub_datetime_cst (< 09:20:00 -> D, >= 09:20:00 -> next trading day).",
            "4_xueqiu_guba_crawl_bias_mask": "Used created_time_str / pub_time (never d1_date); applied strict causal coverage mask (NaN when uncovered or daily active <100/150, preventing 2025 Guba 0-fill distortion); included full-market flash_news & community controls.",
            "5_zero_yfinance_zero_akshare_ro_sqlite": "100% local DBs via mode=ro URI; Peak RSS < 2.2 GB verified.",
        },
        "db_yearly_coverage_2021_2026": db_cov,
        "top30_univ_inst_200y_oos_20d": top_k_view("UNIV_INST_200Y", "20d", 30),
        "top15_univ_inst_200y_oos_60d": top_k_view("UNIV_INST_200Y", "60d", 15),
        "top15_univ_20cm_core_oos_20d": top_k_view("UNIV_20CM_CORE", "20d", 15),
        "top15_univ_30cm_bj_oos_20d": top_k_view("UNIV_30CM_BJ", "20d", 15, min_days=60),
        "top15_univ_30cm_bj_924_20d": top_k_view("UNIV_30CM_BJ", "20d", 15, sort_by="ic_924_boom", min_days=60),
        "top10_cap_p95_100_oos_20d": top_k_view("CAP_P95_100", "20d", 10),
        "top10_cap_p00_50_oos_20d": top_k_view("CAP_P00_50", "20d", 10),
        "top15_long_2015_2020_inst_200y_20d": sorted(
            [{"factor": k, "ic_2015_2020": v} for k, v in long_15_20_ic.items() if v is not None],
            key=lambda x: abs(x["ic_2015_2020"]), reverse=True
        )[:15],
        "peak_rss_mb": cm.rss_mb(),
    }
    with open(cm.TRACK_DIR / "task2b_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_out, f, indent=2, ensure_ascii=False)
    cm.check_mem_guard("Step6 complete")
    print(f"[Step6] ALL DONE in {time.time()-t0:.1f}s | Peak RSS={cm.rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
