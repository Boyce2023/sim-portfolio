#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p2_b3_broker.py
Domain 3 (`B3_Broker_Report_Consensus`, 96 factors, `ALT_5Y_2021_2026`):
  - Strictly PIT 2016-2020 = NaN (`add_21`, zero pre-2021 zero-filling!)
  - Sources: `a_broker_reports_5y_pit.parquet` & `a_industry_reports_5y_pit.parquet`
  - HARD PIT RULES:
    1) HARD EXCLUDE `org_name == '头豹研究院'`!
    2) Reports with `publish_datetime == 00:00:00` or `>= 15:00:00` or non-trading day map strictly to `T+1` (`map_report_dt_to_idx`)!
    3) FORBIDDEN to read or compute cross-year `eps_pred_y0/y1/y2` or `pe_pred` growth (zero 2025+ jump contamination)!
  - Key mechanics:
    * 30d/60d/90d coverage count inverted-U sweet zone (0-4 / 1-5 cold-start ignition vs >=p95 crowding)
    * Cold-start first coverage shock (`is_first_coverage`) x low-pos / breakout / within-SW2 RS
    * Rating upgrade density (`调高`) & top-broker coverage concentration & 2nd-order acceleration
    * Industry report (`a_industry_reports_5y_pit`) acceleration gated below 95th-percentile crowding
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    DATA_DIR,
    IND_TO_SW2_ALIASES,
    RAW_CACHE_FULL,
    S3_W2B_DIR,
    TMP_SLICE_DIR,
    TOP_INST_BROKERS,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    load_arr,
    load_raw_ctx,
    map_report_dt_to_idx,
    rolling_mean,
    rolling_sum,
    within_group_rank_pct,
)


def _is_top_broker(org: str) -> bool:
    s = str(org or "")
    return any(b in s for b in TOP_INST_BROKERS)


def build_domain3_broker(
    ctx: dict,
    collector: FactorCollector,
    out_idx: np.ndarray | None = None,
) -> None:
    t0 = time.time()
    cutoff = str(ctx["cutoff"])
    dates_ev = ctx["dates_ev"]
    i21 = ctx["i21_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    dates_21 = dates_ev[i21:]
    T21 = len(dates_21)
    c6_map = ctx["c6_to_j"]
    sw2_names = ctx["sw_vocab"]["sw2"]
    sw2_map = {nm: i for i, nm in enumerate(sw2_names)}
    n_sw2 = len(sw2_names)

    assert out_idx is not None
    M_tot = len(out_idx)
    mask21 = out_idx >= i21
    idx_21 = out_idx[mask21]
    rel_21 = idx_21 - i21
    M21 = len(rel_21)
    if M21 == 0:
        empty = np.full((M_tot, N), np.nan, dtype=np.float32)
        for nm in sorted(collector.keep_names or ()):
            if nm.startswith("b3_"):
                collector.add(nm, "B3_Broker_Report_Consensus", empty, coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04")
        return

    # Start buffer 190 trading days before 2021-01-04 so 180d sums are warm by 2021-01-04
    buf_i0 = max(0, i21 - 195)
    dates_buf = dates_ev[buf_i0:]
    T_buf = len(dates_buf)
    sl_21 = i21 - buf_i0
    print(f"[S3-W2B-B3] Building Domain 3 (B3_Broker_Report_Consensus, 96 factors, M21={M21})...", flush=True)

    # --- 1. Stock Broker Reports (NO eps_pred / pe_pred columns read at all!) ---
    b_cols = ["publish_date", "publish_datetime", "code", "org_name", "em_rating_name", "rating_change_label", "is_first_coverage"]
    df_b = pq.read_table(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=b_cols).to_pandas()
    df_b["org_name"] = df_b["org_name"].astype(str).str.strip()
    df_b = df_b[df_b["org_name"] != "头豹研究院"].copy()
    df_b["publish_date"] = df_b["publish_date"].astype(str).str.slice(0, 10)
    df_b["publish_datetime"] = df_b["publish_datetime"].astype(str)
    # STRICT PHYSICAL TRUNCATION before calendar mapping
    df_b = df_b[df_b["publish_date"] <= cutoff].copy()

    bi_arr = map_report_dt_to_idx(df_b["publish_date"].to_numpy(), df_b["publish_datetime"].to_numpy(), dates_buf)
    ji_arr = df_b["code"].astype(str).str.zfill(6).map(c6_map).fillna(-1).to_numpy(np.int32)
    valid = (bi_arr >= 0) & (bi_arr < T_buf) & (ji_arr >= 0)
    df_b = df_b.iloc[valid].copy()
    bi = bi_arr[valid]
    ji = ji_arr[valid]

    is_first = ((df_b["is_first_coverage"].fillna(0).to_numpy(np.float32) > 0.5) | (df_b["rating_change_label"].astype(str) == "首次覆盖")).astype(np.float32)
    is_upg = (df_b["rating_change_label"].astype(str) == "调高").astype(np.float32)
    is_dng = (df_b["rating_change_label"].astype(str) == "调低").astype(np.float32)
    is_buy = (df_b["em_rating_name"].astype(str) == "买入").astype(np.float32)
    is_top = df_b["org_name"].map(_is_top_broker).to_numpy(np.float32)
    org_codes = pd.factorize(df_b["org_name"])[0].astype(np.int32)

    cnt_d = np.zeros((T_buf, N), dtype=np.float32)
    fst_d = np.zeros((T_buf, N), dtype=np.float32)
    upg_d = np.zeros((T_buf, N), dtype=np.float32)
    dng_d = np.zeros((T_buf, N), dtype=np.float32)
    buy_d = np.zeros((T_buf, N), dtype=np.float32)
    top_d = np.zeros((T_buf, N), dtype=np.float32)

    np.add.at(cnt_d, (bi, ji), 1.0)
    np.add.at(fst_d, (bi, ji), is_first)
    np.add.at(upg_d, (bi, ji), is_upg)
    np.add.at(dng_d, (bi, ji), is_dng)
    np.add.at(buy_d, (bi, ji), is_buy)
    np.add.at(top_d, (bi, ji), is_top)

    # Distinct broker coverage counts in rolling 30d/60d/90d per stock (sliced immediately to rel_21!)
    uniq_30 = np.zeros((M21, N), dtype=np.float32)
    uniq_60 = np.zeros((M21, N), dtype=np.float32)
    uniq_90 = np.zeros((M21, N), dtype=np.float32)
    order = np.argsort(ji, kind="mergesort")
    ji_s, bi_s, oc_s = ji[order], bi[order], org_codes[order]
    brk = np.flatnonzero(ji_s[1:] != ji_s[:-1]) + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [len(ji_s)]))
    sel_buf = sl_21 + rel_21
    for s0, e0 in zip(starts, ends):
        j = int(ji_s[s0])
        b_j = bi_s[s0:e0]
        o_j = oc_s[s0:e0]
        last_seen: dict[int, int] = {}
        d_cnt = np.zeros(T_buf + 95, dtype=np.int32)
        d_60 = np.zeros(T_buf + 95, dtype=np.int32)
        d_90 = np.zeros(T_buf + 95, dtype=np.int32)
        sub_ord = np.argsort(b_j)
        for idx_ev in sub_ord:
            t_ev = int(b_j[idx_ev])
            org = int(o_j[idx_ev])
            prev_t = last_seen.get(org, -1000)
            last_seen[org] = t_ev
            for w, diff_arr in ((30, d_cnt), (60, d_60), (90, d_90)):
                a = max(t_ev, prev_t + w)
                b = min(T_buf, t_ev + w)
                if a < b:
                    diff_arr[a] += 1
                    diff_arr[b] -= 1
        uniq_30[:, j] = np.cumsum(d_cnt[:T_buf])[sel_buf].astype(np.float32)
        uniq_60[:, j] = np.cumsum(d_60[:T_buf])[sel_buf].astype(np.float32)
        uniq_90[:, j] = np.cumsum(d_90[:T_buf])[sel_buf].astype(np.float32)

    del df_b, bi_arr, ji_arr, bi, ji, is_first, is_upg, is_dng, is_buy, is_top, org_codes, ji_s, bi_s, oc_s
    gc.collect()

    cov_5 = rolling_sum(cnt_d, 5, min_p=1)[sel_buf]
    cov_10 = rolling_sum(cnt_d, 10, min_p=1)[sel_buf]
    cov_30 = rolling_sum(cnt_d, 30, min_p=1)[sel_buf]
    cov_60 = rolling_sum(cnt_d, 60, min_p=1)[sel_buf]
    cov_90 = rolling_sum(cnt_d, 90, min_p=1)[sel_buf]
    cov_180 = rolling_sum(cnt_d, 180, min_p=1)[sel_buf]
    del cnt_d
    fst_30 = rolling_sum(fst_d, 30, min_p=1)[sel_buf]
    fst_60 = rolling_sum(fst_d, 60, min_p=1)[sel_buf]
    del fst_d
    upg_30 = rolling_sum(upg_d, 30, min_p=1)[sel_buf]
    upg_60 = rolling_sum(upg_d, 60, min_p=1)[sel_buf]
    upg_90 = rolling_sum(upg_d, 90, min_p=1)[sel_buf]
    del upg_d
    dng_60 = rolling_sum(dng_d, 60, min_p=1)[sel_buf]
    del dng_d
    buy_60 = rolling_sum(buy_d, 60, min_p=1)[sel_buf]
    del buy_d
    top_30 = rolling_sum(top_d, 30, min_p=1)[sel_buf]
    top_60 = rolling_sum(top_d, 60, min_p=1)[sel_buf]
    top_90 = rolling_sum(top_d, 90, min_p=1)[sel_buf]
    del top_d
    gc.collect()

    # --- 2. Industry Reports mapped causally to SW2 ---
    i_cols = ["publish_date", "publish_datetime", "org_name", "industry_name"]
    df_i = pq.read_table(DATA_DIR / "a_industry_reports_5y_pit.parquet", columns=i_cols).to_pandas()
    df_i["org_name"] = df_i["org_name"].astype(str).str.strip()
    df_i = df_i[df_i["org_name"] != "头豹研究院"].copy()
    df_i["publish_date"] = df_i["publish_date"].astype(str).str.slice(0, 10)
    df_i["publish_datetime"] = df_i["publish_datetime"].astype(str)
    df_i = df_i[df_i["publish_date"] <= cutoff].copy()

    ii_arr = map_report_dt_to_idx(df_i["publish_date"].to_numpy(), df_i["publish_datetime"].to_numpy(), dates_buf)
    ind_cnt_buf = np.zeros((T_buf, n_sw2 + 1), dtype=np.float32)
    ind_top_buf = np.zeros((T_buf, n_sw2 + 1), dtype=np.float32)

    inames = df_i["industry_name"].astype(str).tolist()
    itop = df_i["org_name"].map(_is_top_broker).to_numpy(np.float32)
    for t_r, iname, tp_r in zip(ii_arr, inames, itop):
        if t_r < 0 or t_r >= T_buf:
            continue
        if iname in sw2_map:
            targets = [sw2_map[iname]]
        else:
            targets = [sw2_map[a] for a in IND_TO_SW2_ALIASES.get(iname, []) if a in sw2_map]
        if targets:
            wt = 1.0 / len(targets)
            for sw_i in targets:
                ind_cnt_buf[t_r, sw_i] += wt
                ind_top_buf[t_r, sw_i] += wt * tp_r
    del df_i, ii_arr, inames, itop
    gc.collect()

    ind_sum_tot = np.maximum(ind_cnt_buf[:, :-1].sum(axis=1, keepdims=True), 1e-4)
    ind_share_buf = np.zeros_like(ind_cnt_buf)
    ind_share_buf[:, :-1] = ind_cnt_buf[:, :-1] / ind_sum_tot

    ind_5_sw = pd.DataFrame(ind_cnt_buf).rolling(5, min_periods=1).sum().to_numpy(np.float32)[sel_buf]
    ind_20_sw = pd.DataFrame(ind_cnt_buf).rolling(20, min_periods=1).sum().to_numpy(np.float32)[sel_buf]
    ind_30_full = pd.DataFrame(ind_cnt_buf).rolling(30, min_periods=1).sum().to_numpy(np.float32)[sl_21:]
    ind_30_sw = ind_30_full[rel_21]
    ind_p95_sw = pd.DataFrame(ind_30_full).rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32)[rel_21]
    del ind_30_full
    ind_60_sw = pd.DataFrame(ind_cnt_buf).rolling(60, min_periods=1).sum().to_numpy(np.float32)[sel_buf]
    ind_top30_sw = pd.DataFrame(ind_top_buf).rolling(30, min_periods=1).sum().to_numpy(np.float32)[sel_buf]
    ind_shr20_sw = pd.DataFrame(ind_share_buf).rolling(20, min_periods=1).mean().to_numpy(np.float32)[sel_buf]
    ind_shr60_sw = pd.DataFrame(ind_share_buf).rolling(60, min_periods=1).mean().to_numpy(np.float32)[sel_buf]
    del ind_cnt_buf, ind_top_buf, ind_share_buf

    # --- 3. Load Stock Context ONLY at `idx_21` ---
    ht = load_arr(ctx, "has_trade", out_idx=idx_21) > 0
    is_st = load_arr(ctx, "is_st", out_idx=idx_21) > 0
    dl = load_arr(ctx, "days_listed", out_idx=idx_21) >= 60
    rc = load_arr(ctx, "raw_close", out_idx=idx_21)
    a20 = load_arr(ctx, "amt20_yi", out_idx=idx_21)
    trad = ht & (~is_st) & dl & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del ht, is_st, dl, rc, a20

    sw2_21 = load_arr(ctx, "sw2_id", out_idx=idx_21).astype(np.int32)
    ac = load_arr(ctx, "adj_close", out_idx=idx_21)
    ma20 = load_arr(ctx, "ma20", out_idx=idx_21)
    ma60 = load_arr(ctx, "ma60", out_idx=idx_21)
    p120 = load_arr(ctx, "pos_120d", out_idx=idx_21)
    p250 = load_arr(ctx, "pos_250d", out_idx=idx_21)
    dhi120 = load_arr(ctx, "dist_high_120d", out_idx=idx_21)
    dhi250 = load_arr(ctx, "dist_high_250d", out_idx=idx_21)
    r20 = load_arr(ctx, "ret_20d", out_idx=idx_21)
    r60 = load_arr(ctx, "ret_60d", out_idx=idx_21)
    amtr = load_arr(ctx, "amt_ratio_20d", out_idx=idx_21)
    a5v20 = load_arr(ctx, "amt5_vs_amt20", out_idx=idx_21)
    trn20 = load_arr(ctx, "turn_20d", out_idx=idx_21)
    vol60 = load_arr(ctx, "vol_60d", out_idx=idx_21)
    fmv = load_arr(ctx, "float_mv_yi", out_idx=idx_21)
    wash = load_arr(ctx, "washout_dn_up_10d", out_idx=idx_21)

    bull_20_60 = np.where(trad & np.isfinite(ma20) & np.isfinite(ma60) & (ma20 > ma60) & (ac > ma60), 1.0, 0.0).astype(np.float32)
    del ac, ma20, ma60

    rows_i = np.arange(M21, dtype=np.int32)[:, None]
    sw2_idx = np.where((sw2_21 >= 0) & (sw2_21 < n_sw2), sw2_21, n_sw2)
    ind5 = ind_5_sw[rows_i, sw2_idx]
    ind20 = ind_20_sw[rows_i, sw2_idx]
    ind30 = ind_30_sw[rows_i, sw2_idx]
    ind60 = ind_60_sw[rows_i, sw2_idx]
    ind_top30 = ind_top30_sw[rows_i, sw2_idx]
    ind_shr20 = ind_shr20_sw[rows_i, sw2_idx]
    ind_shr60 = ind_shr60_sw[rows_i, sw2_idx]
    ind_rk = np.nan_to_num(ind_p95_sw[rows_i, sw2_idx], nan=0.5).astype(np.float32)

    low_120 = np.clip(1.0 - p120, 0.0, 1.0).astype(np.float32)
    low_250 = np.clip(1.0 - p250, 0.0, 1.0).astype(np.float32)
    rk_low_vol = np.nan_to_num(1.0 - cs_rank_pct(vol60, trad), nan=0.5).astype(np.float32)
    rk_low_trn = np.nan_to_num(1.0 - cs_rank_pct(trn20, trad), nan=0.5).astype(np.float32)
    rk_low_pos = np.nan_to_num(1.0 - cs_rank_pct(p120, trad), nan=0.5).astype(np.float32)
    rk_shrink = np.nan_to_num(1.0 - cs_rank_pct(a5v20, trad), nan=0.5).astype(np.float32)
    rk_r60_in = np.nan_to_num(within_group_rank_pct(r60, sw2_21, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_dhi120_in = np.nan_to_num(within_group_rank_pct(dhi120, sw2_21, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_dhi120 = np.nan_to_num(cs_rank_pct(dhi120, trad), nan=0.5).astype(np.float32)
    rk_wash = np.nan_to_num(cs_rank_pct(1.0 / np.clip(wash, 0.2, 5.0), trad), nan=0.5).astype(np.float32)
    log_fmv = np.log1p(np.clip(fmv, 1.0, 20000.0)).astype(np.float32)

    # Cross-sectional crowding pct on covered universe (>0 reports)
    cov_rk_30 = np.nan_to_num(cs_rank_pct(np.where(uniq_30 > 0, uniq_30, np.nan), trad), nan=0.0).astype(np.float32)
    cov_rk_60 = np.nan_to_num(cs_rank_pct(np.where(uniq_60 > 0, uniq_60, np.nan), trad), nan=0.0).astype(np.float32)
    no_cov_95 = (cov_rk_30 <= 0.90).astype(np.float32)
    no_ind_95 = (ind_rk <= 0.95).astype(np.float32)

    # Inverted-U sweet zones (0-4 cold-start ignition vs >=8..12 crowded)
    sweet_u30 = np.exp(-0.5 * ((uniq_30 - 2.0) / 1.8) ** 2).astype(np.float32) * (uniq_30 > 0).astype(np.float32)
    sweet_u60 = np.exp(-0.5 * ((uniq_60 - 3.0) / 2.2) ** 2).astype(np.float32) * (uniq_60 > 0).astype(np.float32)
    sweet_u90 = np.exp(-0.5 * ((uniq_90 - 4.0) / 2.8) ** 2).astype(np.float32) * (uniq_90 > 0).astype(np.float32)
    sweet_c30 = np.exp(-0.5 * ((cov_30 - 2.5) / 2.2) ** 2).astype(np.float32) * (cov_30 > 0).astype(np.float32)
    zone_1_4_30 = ((uniq_30 >= 1) & (uniq_30 <= 4)).astype(np.float32)
    zone_1_4_60 = ((uniq_60 >= 1) & (uniq_60 <= 4)).astype(np.float32)
    zone_1_5_90 = ((uniq_90 >= 1) & (uniq_90 <= 5)).astype(np.float32)

    # Ratios & 2nd-order accelerations (strictly on report counts/breadth, zero EPS!)
    top_shr30 = np.where(cov_30 > 0, top_30 / np.maximum(cov_30, 1.0), 0.0).astype(np.float32)
    top_shr60 = np.where(cov_60 > 0, top_60 / np.maximum(cov_60, 1.0), 0.0).astype(np.float32)
    top_shr90 = np.where(cov_90 > 0, top_90 / np.maximum(cov_90, 1.0), 0.0).astype(np.float32)
    buy_shr60 = np.where(cov_60 > 0, buy_60 / np.maximum(cov_60, 1.0), 0.0).astype(np.float32)
    cov_acc_30v180 = ((cov_30 / 30.0 + 0.02) / (cov_180 / 180.0 + 0.02) - 1.0).astype(np.float32)
    cov_acc_10v60 = ((cov_10 / 10.0 + 0.02) / (cov_60 / 60.0 + 0.02) - 1.0).astype(np.float32)
    cov_2nd_order = ((cov_10 / 10.0 - cov_30 / 30.0) - (cov_30 / 30.0 - cov_90 / 90.0)).astype(np.float32)
    top_acc_30v90 = ((top_30 / 30.0 + 0.01) / (top_90 / 90.0 + 0.01) - 1.0).astype(np.float32)
    top_2nd_order = ((top_30 / 30.0 - top_60 / 60.0) - (top_60 / 60.0 - top_90 / 90.0)).astype(np.float32)
    cov_per_fmv = (uniq_60 / np.maximum(log_fmv, 1.0)).astype(np.float32)
    ind_acc_20v60 = ((ind20 / 20.0 + 0.05) / (ind60 / 60.0 + 0.05) - 1.0).astype(np.float32)
    ind_shr_slp = (ind_shr20 - ind_shr60).astype(np.float32)
    ind_top_shr = np.where(ind30 > 0, ind_top30 / np.maximum(ind30, 1.0), 0.0).astype(np.float32)

    def _emit(nm: str, raw_mat: np.ndarray, desc: str, gr: str = "continuous") -> None:
        out_m = np.full((M_tot, N), np.nan, dtype=np.float32)
        if M21 > 0:
            out_m[mask21] = np.where(trad, raw_mat, np.nan).astype(np.float32)
        collector.add(
            nm, "B3_Broker_Report_Consensus", out_m,
            desc=desc, granularity=gr,
            coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04",
        )

    # === Group A (1..24): Inverted-U 30d/60d/90d Coverage Sweet Zone (0-4 Cold-Start Ignition) ===
    _emit("b3_r01_uniq30_sweet_bell", sweet_u30, "Unique broker 30d count inverted-U sweet bell (mu=2)")
    _emit("b3_r02_uniq60_sweet_bell", sweet_u60, "Unique broker 60d count inverted-U sweet bell (mu=3)")
    _emit("b3_r03_uniq90_sweet_bell", sweet_u90, "Unique broker 90d count inverted-U sweet bell (mu=4)")
    _emit("b3_r04_cov30_sweet_bell", sweet_c30, "Report count 30d inverted-U sweet bell (mu=2.5)")
    _emit("b3_r05_zone_1_4_30d", zone_1_4_30 * (0.5 + low_120), "Cold-start 1-4 unique brokers in 30d x low-pos")
    _emit("b3_r06_zone_1_4_60d", zone_1_4_60 * (0.5 + low_250), "Cold-start 1-4 unique brokers in 60d x 250d low-pos")
    _emit("b3_r07_zone_1_5_90d", zone_1_5_90 * (0.5 + rk_dhi120), "1-5 unique brokers in 90d x breakout proximity")
    _emit("b3_r08_sweet30_x_lowpos", sweet_u30 * low_120, "30d sweet coverage x 120d low-pos")
    _emit("b3_r09_sweet60_x_low250", sweet_u60 * low_250, "60d sweet coverage x 250d low-pos")
    _emit("b3_r10_sweet30_x_brk120", sweet_u30 * rk_dhi120, "30d sweet coverage x 120d breakout proximity")
    _emit("b3_r11_sweet60_x_trend", sweet_u60 * bull_20_60, "60d sweet coverage x MA20>MA60 uptrend")
    _emit("b3_r12_sweet60_x_sw2_rs", sweet_u60 * rk_r60_in, "60d sweet coverage x intra-SW2 60d leader")
    _emit("b3_r13_sweet30_x_lowvol", sweet_u30 * rk_low_vol, "30d sweet coverage x low volatility")
    _emit("b3_r14_sweet60_x_lowtrn", sweet_u60 * rk_low_trn, "60d sweet coverage x low turnover")
    _emit("b3_r15_sweet90_x_shrink", sweet_u90 * rk_shrink, "90d sweet coverage x volume-dry consolidation")
    _emit("b3_r16_sweet60_x_washout", sweet_u60 * rk_wash, "60d sweet coverage x washout ratio")
    _emit("b3_r17_anti_cov_crowding30", -np.maximum(0.0, uniq_30 - 6.0) * (0.5 + np.nan_to_num(p120, nan=0.5)), "Shield: >6 unique brokers in 30d crowding")
    _emit("b3_r18_anti_cov_crowding60", -np.maximum(0.0, uniq_60 - 10.0) * (0.5 + np.nan_to_num(p250, nan=0.5)), "Shield: >10 unique brokers in 60d crowding")
    _emit("b3_r19_anti_cov_p95_chasing", -(cov_rk_30 > 0.90).astype(np.float32) * np.nan_to_num(p120, nan=0.5), "Shield against top-10% broker crowding x high-pos")
    _emit("b3_r20_cov_surprise_5v180", ((cov_5 / 5.0 + 0.02) / (cov_180 / 180.0 + 0.02)) * no_cov_95, "5d coverage spike over 180d baseline (non-p95)")
    _emit("b3_r21_cov_acc_30v180", cov_acc_30v180 * no_cov_95, "30d vs 180d broker coverage acceleration (non-p95)")
    _emit("b3_r22_cov_acc_10v60", cov_acc_10v60 * no_cov_95, "10d vs 60d broker coverage acceleration (non-p95)")
    _emit("b3_r23_cov_per_logmcap_bell", np.exp(-0.5 * ((np.clip(cov_per_fmv, 0.0, 5.0) - 0.8) / 0.7) ** 2) * (uniq_60 > 0).astype(np.float32), "Coverage normalized by log float mcap inverted-U")
    _emit("b3_r24_cov_persist_vs_burst", (uniq_30 / np.maximum(cov_30, 1.0)) * (cov_30 > 0).astype(np.float32) * sweet_u30, "Broker breadth per report x 30d sweet bell")

    # === Group B (25..48): Cold-Start First Coverage & Rating Upgrades ===
    _emit("b3_r25_first_cov_30d", fst_30, "First-coverage report count in 30d")
    _emit("b3_r26_first_cov_60d", fst_60, "First-coverage report count in 60d")
    _emit("b3_r27_first30_x_lowpos", fst_30 * low_120, "First coverage 30d x 120d low-pos")
    _emit("b3_r28_first60_x_low250", fst_60 * low_250, "First coverage 60d x 250d low-pos")
    _emit("b3_r29_first30_x_brk120", fst_30 * rk_dhi120, "First coverage 30d x 120d breakout")
    _emit("b3_r30_first60_x_trend", fst_60 * bull_20_60, "First coverage 60d x MA20>MA60 trend")
    _emit("b3_r31_first60_x_cold_base", fst_60 * (cov_180 <= 4).astype(np.float32), "True cold-start first coverage (<=4 reports in 180d)")
    _emit("b3_r32_first30_x_amt_ignite", fst_30 * cs_rank_pct(amtr, trad) * low_120, "First coverage 30d x low-pos volume ignition")
    _emit("b3_r33_first60_x_lowvol", fst_60 * rk_low_vol, "First coverage 60d x low volatility")
    _emit("b3_r34_first60_x_sw2_rs", fst_60 * rk_r60_in, "First coverage 60d x intra-SW2 leader")
    _emit("b3_r35_first30_x_no95", fst_30 * no_cov_95, "First coverage 30d gated below 90th pct crowding")
    _emit("b3_r36_first_share_60d", np.where(cov_60 > 0, fst_60 / np.maximum(cov_60, 1.0), 0.0).astype(np.float32) * (cov_60 > 0).astype(np.float32), "Share of first-coverage reports in 60d")
    _emit("b3_r37_upgrade_30d", upg_30, "Rating upgrade density in 30d")
    _emit("b3_r38_upgrade_60d", upg_60, "Rating upgrade density in 60d")
    _emit("b3_r39_upgrade_90d", upg_90, "Rating upgrade density in 90d")
    _emit("b3_r40_upg_net_minus_dng60", upg_60 - dng_60, "Net rating upgrades minus downgrades in 60d")
    _emit("b3_r41_upg60_x_lowpos", upg_60 * low_120, "Rating upgrades 60d x 120d low-pos")
    _emit("b3_r42_upg60_x_brk120", upg_60 * rk_dhi120, "Rating upgrades 60d x 120d breakout")
    _emit("b3_r43_upg90_x_trend", upg_90 * bull_20_60, "Rating upgrades 90d x uptrend")
    _emit("b3_r44_upg60_x_sweet", upg_60 * sweet_u60, "Rating upgrades 60d x sweet coverage zone")
    _emit("b3_r45_anti_downgrade60", -dng_60 * (0.5 + np.nan_to_num(p120, nan=0.5)), "Shield against broker rating downgrades in 60d")
    _emit("b3_r46_buy_share60_x_sweet", buy_shr60 * sweet_u60, "Buy-rating share 60d x sweet coverage bell")
    _emit("b3_r47_first_plus_upg_60d", (fst_60 + 1.5 * upg_60) * no_cov_95, "Combined first-coverage + upgrade catalyst (non-p95)")
    _emit("b3_r48_first_plus_upg_x_low", (fst_60 + 1.5 * upg_60) * low_250 * rk_low_vol, "First-cov + upgrade x low250 x low-vol")

    # === Group C (49..72): Top Institutional Broker Share & 2nd-Order Acceleration ===
    _emit("b3_r49_top_broker_30d", top_30 * no_cov_95, "Top-18 institutional broker reports 30d (non-p95)")
    _emit("b3_r50_top_broker_60d", top_60 * no_cov_95, "Top-18 institutional broker reports 60d (non-p95)")
    _emit("b3_r51_top_broker_share30", top_shr30 * (cov_30 > 0).astype(np.float32), "Top broker share of 30d coverage")
    _emit("b3_r52_top_broker_share60", top_shr60 * (cov_60 > 0).astype(np.float32), "Top broker share of 60d coverage")
    _emit("b3_r53_top_broker_share90", top_shr90 * (cov_90 > 0).astype(np.float32), "Top broker share of 90d coverage")
    _emit("b3_r54_top_shr60_x_sweet", top_shr60 * sweet_u60, "Top broker share 60d x sweet coverage zone")
    _emit("b3_r55_top_shr60_x_lowpos", top_shr60 * low_120 * (cov_60 > 0).astype(np.float32), "Top broker share 60d x 120d low-pos")
    _emit("b3_r56_top_shr60_x_brk120", top_shr60 * rk_dhi120 * (cov_60 > 0).astype(np.float32), "Top broker share 60d x 120d breakout")
    _emit("b3_r57_top_shr60_x_trend", top_shr60 * bull_20_60 * (cov_60 > 0).astype(np.float32), "Top broker share 60d x MA20>MA60 uptrend")
    _emit("b3_r58_top_acc_30v90", top_acc_30v90 * no_cov_95, "Top broker coverage 30v90 acceleration (non-p95)")
    _emit("b3_r59_top_acc_x_lowpos", top_acc_30v90 * low_120 * no_cov_95, "Top broker acceleration x 120d low-pos")
    _emit("b3_r60_top_2nd_order_accel", top_2nd_order * no_cov_95, "Top broker coverage 2nd-order acceleration (30-60)-(60-90)")
    _emit("b3_r61_cov_2nd_order_accel", cov_2nd_order * no_cov_95, "All broker coverage 2nd-order acceleration (10-30)-(30-90)")
    _emit("b3_r62_cov_2nd_order_x_low", cov_2nd_order * low_250 * no_cov_95, "All broker 2nd-order acceleration x 250d low-pos")
    _emit("b3_r63_top_minus_nontop_slp", (top_shr30 - top_shr90) * (cov_60 > 0).astype(np.float32), "Rising top-broker migration (30d vs 90d share)")
    _emit("b3_r64_top_x_first_cov60", top_shr60 * fst_60 * no_cov_95, "Top broker share x first-coverage event")
    _emit("b3_r65_top_x_upg60", top_shr60 * upg_60 * no_cov_95, "Top broker share x rating upgrade")
    _emit("b3_r66_top_x_sw2_rs", top_shr60 * rk_r60_in * (cov_60 > 0).astype(np.float32), "Top broker share x intra-SW2 60d leader")
    _emit("b3_r67_top_x_lowtrn", top_shr60 * rk_low_trn * (cov_60 > 0).astype(np.float32), "Top broker share x low stock turnover")
    _emit("b3_r68_top_x_lowvol", top_shr60 * rk_low_vol * (cov_60 > 0).astype(np.float32), "Top broker share x low stock volatility")
    _emit("b3_r69_cov_persist_60_90", (uniq_30 + uniq_60) * sweet_u90 * no_cov_95, "Sustained early coverage accumulation inside 90d sweet zone")
    _emit("b3_r70_cov_rank_in_sw2", within_group_rank_pct(sweet_u60, sw2_21, trad, unk_id=-1), "Within-SW2 relative rank of 60d sweet coverage")
    _emit("b3_r71_top_rank_in_sw2", within_group_rank_pct(top_shr60 * no_cov_95, sw2_21, trad, unk_id=-1), "Within-SW2 relative rank of top-broker share")
    _emit("b3_r72_cov_stealth_build", (uniq_30 >= 1).astype(np.float32) * (uniq_30 <= 4).astype(np.float32) * rk_shrink * low_120, "Cold-start 1-4 coverage during volume-dry consolidation")

    # === Group D (73..96): Industry Reports Acceleration (<95th Pct Crowding) x Stock Alpha ===
    _emit("b3_r73_ind_acc_20v60_no95", ind_acc_20v60 * no_ind_95, "SW2 industry report 20v60 acceleration (<95th pct crowding)")
    _emit("b3_r74_ind_shr_slp_20v60_no95", ind_shr_slp * no_ind_95, "SW2 industry report share slope 20v60 (<95th pct)")
    _emit("b3_r75_ind_top_shr_no95", ind_top_shr * no_ind_95, "SW2 industry top-broker share (<95th pct)")
    _emit("b3_r76_ind_sweet30_bell", np.exp(-0.5 * ((ind_rk - 0.65) / 0.25) ** 2) * no_ind_95, "Industry report 30d rank inverted-U sweet zone (mu=0.65)")
    _emit("b3_r77_ind_acc_x_sw2_rs", ind_acc_20v60 * no_ind_95 * rk_r60_in, "Industry report accel x intra-SW2 60d leader")
    _emit("b3_r78_ind_acc_x_sw2_brk", ind_acc_20v60 * no_ind_95 * rk_dhi120_in, "Industry report accel x intra-SW2 120d breakout")
    _emit("b3_r79_ind_acc_x_lowpos", ind_acc_20v60 * no_ind_95 * low_120, "Industry report accel x stock 120d low-pos")
    _emit("b3_r80_ind_acc_x_trend", ind_acc_20v60 * no_ind_95 * bull_20_60, "Industry report accel x MA20>MA60 uptrend")
    _emit("b3_r81_ind_acc_x_cold_stk", ind_acc_20v60 * no_ind_95 * (uniq_30 == 0).astype(np.float32) * rk_low_trn, "Industry report accel x uncovered low-turn stock catch-up")
    _emit("b3_r82_ind_acc_x_stk_sweet", ind_acc_20v60 * no_ind_95 * sweet_u30, "Industry report accel x stock 30d sweet coverage")
    _emit("b3_r83_ind_shr_slp_x_first", ind_shr_slp * no_ind_95 * (0.5 + fst_30), "Industry report share slope x stock first coverage")
    _emit("b3_r84_ind_shr_slp_x_top_stk", ind_shr_slp * no_ind_95 * (0.5 + top_shr60), "Industry report share slope x stock top-broker share")
    _emit("b3_r85_ind_shr_slp_x_lowvol", ind_shr_slp * no_ind_95 * rk_low_vol, "Industry report share slope x low-vol stock")
    _emit("b3_r86_ind_top_x_sw2_rs", ind_top_shr * no_ind_95 * rk_r60_in, "Industry top-broker share x intra-SW2 leader")
    _emit("b3_r87_ind_top_x_lowtrn", ind_top_shr * no_ind_95 * rk_low_trn, "Industry top-broker share x low turnover")
    _emit("b3_r88_ind_5v60_surge_no95", ((ind5 / 5.0 + 0.05) / (ind60 / 60.0 + 0.05) - 1.0) * no_ind_95, "Industry report 5v60 short ignition (<95th pct)")
    _emit("b3_r89_ind_5v60_x_lowpos", ((ind5 / 5.0 + 0.05) / (ind60 / 60.0 + 0.05) - 1.0) * no_ind_95 * low_250, "Industry 5v60 ignition x 250d low-pos")
    _emit("b3_r90_anti_ind_p95_euphoria", -(ind_rk > 0.92).astype(np.float32) * np.nan_to_num(p120, nan=0.5), "Shield against >92nd-pct industry report crowding")
    _emit("b3_r91_ind_vs_stk_cov_gap", np.clip(ind_rk - cov_rk_60, -1.0, 1.0) * no_ind_95 * rk_r60_in, "Industry research heating ahead of stock coverage")
    _emit("b3_r92_ind_sweet_x_r20", np.exp(-0.5 * ((ind_rk - 0.65) / 0.25) ** 2) * no_ind_95 * cs_rank_pct(r20, trad), "Industry report sweet zone x 20d stock momentum")
    _emit("b3_r93_ind_sweet_x_washout", np.exp(-0.5 * ((ind_rk - 0.65) / 0.25) ** 2) * no_ind_95 * rk_wash, "Industry report sweet zone x washout ratio")
    _emit("b3_r94_dual_ind_stk_2nd_accel", np.tanh(ind_acc_20v60) * no_ind_95 * (0.5 + np.tanh(cov_2nd_order) * 0.5) * no_cov_95, "Dual industry + stock broker 2nd-order acceleration")
    _emit("b3_r95_dual_research_quality", (0.5 * top_shr60 + 0.5 * ind_top_shr) * no_ind_95 * no_cov_95 * rk_low_vol, "Dual top-broker stock + industry quality x low-vol")
    _emit("b3_r96_s3_broker_master", (0.30 * sweet_u60 * low_120 + 0.25 * top_shr60 * no_cov_95 * rk_r60_in + 0.25 * np.clip(ind_acc_20v60, -1.0, 2.0) * no_ind_95 * bull_20_60 + 0.20 * cs_rank_pct((fst_60 + upg_60) * no_cov_95, trad)).astype(np.float32), "S3 broker & industry research consensus composite")

    del uniq_30, uniq_60, uniq_90, cov_5, cov_10, cov_30, cov_60, cov_90, cov_180, fst_30, fst_60, upg_30, upg_60, upg_90, dng_60, buy_60, top_30, top_60, top_90, trad, sw2_21
    gc.collect()
    check_mem("b3_broker_done")
    print(f"[S3-W2B-B3] Done 96 factors in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--t-start", type=int, default=0)
    ap.add_argument("--t-end", type=int, default=-1)
    ap.add_argument("--manifest-out", default=str(S3_W2B_DIR / "_manifest_B3.json"))
    args = ap.parse_args()

    ctx = load_raw_ctx(Path(args.raw_dir))
    if args.mode == "slice":
        req_idx = np.load(args.eval_npz)["eval_ev_indices"]
    else:
        te = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        req_idx = np.arange(args.t_start, te, dtype=np.int32)
    keep_names = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None

    collector = FactorCollector(
        mode=args.mode, out_dir=Path(args.out_dir),
        eval_ev_indices=req_idx if args.mode == "slice" else None,
        keep_names=keep_names, i21_ev=ctx["i21_ev"], t_start=args.t_start,
    )
    build_domain3_broker(ctx, collector, out_idx=req_idx)
    if args.mode == "slice":
        Path(args.manifest_out).write_text(json.dumps(collector.registry, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
