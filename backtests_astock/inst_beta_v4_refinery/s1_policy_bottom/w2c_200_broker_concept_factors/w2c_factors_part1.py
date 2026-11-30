#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2c_factors_part1.py
Strictly PIT, ultra-low-RSS (<1.3 GB) stage-isolated factor engine for W2C Domains 1, 2 & 3 (150 factors):
  - `--stage d1`: Domain 1 (63 factors, D1_BrokerCoverage_FirstCov)
  - `--stage d2`: Domain 2 (47 factors, D2_EPS_Revision_Flow: 25 5Y + 22 2024+ paired/consensus EPS)
  - `--stage d3`: Domain 3 (40 factors, D3_BrokerLead_RetailLag_Scissor)
  - `--stage all`: Run all 3 (or filtered by `--keep-json` for Top 40 caching)
Zero sell-side target price / rating usage (D8). Zero akshare, zero yfinance, SQLite ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2c_common import (
    DATA_DIR,
    TMP_SLICE_DIR,
    TOP_INST_BROKERS,
    W2C_DIR,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    map_pub_dt_to_idx,
    map_report_dt_to_idx,
    rolling_max,
    rolling_mean,
    rolling_median,
    rolling_rank_pct,
    rolling_std,
    rolling_sum,
    sqlite_ro,
    stream_pit_parquet,
    within_sw_rank_pct,
)


def _exact_unique_org_single(ei_arr: np.ndarray, cj_arr: np.ndarray, org_arr: np.ndarray, T_len: int, N: int, w: int) -> np.ndarray:
    if len(ei_arr) == 0:
        return np.zeros((T_len, N), dtype=np.float32)
    df_u = pd.DataFrame({"cj": cj_arr, "org": org_arr, "ei": ei_arr}).drop_duplicates().sort_values(["cj", "org", "ei"])
    c_u = df_u["cj"].to_numpy(np.int32)
    o_u = df_u["org"].to_numpy(np.int32)
    e_u = df_u["ei"].to_numpy(np.int32)
    del df_u
    n_rows = len(e_u)
    same_pair = np.zeros(n_rows, dtype=bool)
    same_pair[1:] = (c_u[1:] == c_u[:-1]) & (o_u[1:] == o_u[:-1])
    next_ei = np.full(n_rows, T_len + 1000, dtype=np.int32)
    if n_rows > 1:
        next_ei[:-1] = np.where(same_pair[1:], e_u[1:], T_len + 1000)

    diff = np.zeros((T_len + 1, N), dtype=np.int16)
    np.add.at(diff, (e_u, c_u), 1)
    end_i = np.minimum(next_ei, e_u + w)
    mask_end = end_i < T_len
    if mask_end.any():
        np.add.at(diff, (end_i[mask_end], c_u[mask_end]), -1)
    out = np.cumsum(diff[:T_len], axis=0, dtype=np.int32).astype(np.float32)
    del diff
    return out


def _scan_xueqiu_guba(ctx: dict, start_ev: int) -> dict[str, np.ndarray]:
    """Low-RSS streaming scan of `xueqiu_posts` (`created_time_str`) & `guba_posts` (`pub_time`), NEVER `d1_date`."""
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    s0_ev = max(0, start_ev)
    T_sub = T_ev - s0_ev
    c6_j = ctx["c6_to_j"]
    d_min = str(dates_ev[s0_ev])

    xq_cnt = np.zeros((T_sub, N), dtype=np.float32)
    xq_eng = np.zeros((T_sub, N), dtype=np.float32)
    gb_cnt = np.zeros((T_sub, N), dtype=np.float32)

    conn = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
    conn.execute("PRAGMA cache_size = -16384")
    conn.execute("PRAGMA temp_store = MEMORY")
    cur_x = conn.execute(
        "SELECT symbol, created_time_str, reply_count, retweet_count, fav_count FROM xueqiu_posts "
        "WHERE substr(created_time_str,1,10) >= ? AND substr(created_time_str,1,10) <= ?",
        (d_min, cutoff),
    )
    xb = cur_x.fetchmany(15000)
    while xb:
        pdts = np.array([r[1] or "" for r in xb], dtype=object)
        eod = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00") - s0_ev
        for i, (sym, _pdt, rep, rtw, fav) in enumerate(xb):
            ei = int(eod[i])
            if ei < 0 or ei >= T_sub:
                continue
            cj = c6_j.get(str(sym or "").strip().zfill(6))
            if cj is None:
                continue
            xq_cnt[ei, cj] += 1.0
            xq_eng[ei, cj] += float(1.0 + np.log1p(max(0.0, float(rep or 0) + 2.0 * float(rtw or 0) + float(fav or 0))))
        xb = cur_x.fetchmany(15000)

    cur_g = conn.execute(
        "SELECT sec_code, pub_time FROM guba_posts "
        "WHERE substr(pub_time,1,10) >= ? AND substr(pub_time,1,10) <= ?",
        (d_min, cutoff),
    )
    gb = cur_g.fetchmany(30000)
    while gb:
        pdts = np.array([r[1] or "" for r in gb], dtype=object)
        eod = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00") - s0_ev
        c_arr = np.array([c6_j.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
        ok = (eod >= 0) & (eod < T_sub) & (c_arr >= 0)
        if ok.any():
            np.add.at(gb_cnt, (eod[ok], c_arr[ok]), 1.0)
        gb = cur_g.fetchmany(30000)
    conn.close()
    gc.collect()
    return {"xq_cnt": xq_cnt, "xq_eng": xq_eng, "gb_cnt": gb_cnt}


def _load_base_21(ctx: dict, need_ac: bool = False, need_prevldr: bool = True, need_sw2: bool = False, need_tape: bool = False) -> dict:
    i21_ev, T_ev = ctx["i21_ev"], ctx["T_ev"]
    start_ev = max(0, i21_ev - 300)
    fl = compute_trad_and_flags(ctx, start_ev=start_ev)
    s0_ev = fl["s0_ev"]
    off21 = i21_ev - s0_ev

    out = {
        "trad_21": fl["trad_e"][off21:].copy(),
        "listed_21": fl["listed_e"][off21:].copy(),
        "is_20_21": fl["is_20_e"][off21:].astype(np.float32),
    }
    ac_sub = fl["ac_ff"]
    ht_sub = fl["ht_all"]
    del fl
    gc.collect()

    ac_21 = ac_sub[off21:].copy()
    hi60 = rolling_max(ac_sub, 60, min_p=15)[off21:]
    dd60_21 = (ac_21 / np.maximum(hi60, 1e-6) - 1.0).astype(np.float32)
    del hi60
    out["dd60_21"] = dd60_21
    out["rk_dd60"] = cs_rank_pct(-dd60_21, out["trad_21"])

    if need_ac:
        out["ac_21"] = ac_21
    else:
        del ac_21

    if need_prevldr:
        hi120 = rolling_max(ac_sub, 120, min_p=30)[off21:]
        dd120_21 = (out.get("ac_21", ac_sub[off21:]) / np.maximum(hi120, 1e-6) - 1.0).astype(np.float32)
        del hi120
        lag40 = lag_mat(ac_sub, 40)
        r40_tmp = np.where(lag40 > 0, ac_sub / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
        del lag40, ac_sub
        mr40_21 = rolling_max(lag_mat(r40_tmp, 15), 235, min_p=30)[off21:].copy()
        del r40_tmp

        fh_21 = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["fund_cnt"], max_stale=220, out_start_ev=i21_ev)["fund_cnt"]
        roe_21 = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["WEIGHTAVG_ROE"], max_stale=240, out_start_ev=i21_ev)["WEIGHTAVG_ROE"]
        out["rk_mr40"] = cs_rank_pct(mr40_21, out["trad_21"])
        rk_dd120 = cs_rank_pct(-dd120_21, out["trad_21"])
        rk_fund = cs_rank_pct(np.log1p(np.nan_to_num(fh_21, nan=0.0)), out["trad_21"])
        rk_roe = cs_rank_pct(roe_21, out["trad_21"])
        out["prev_ldr"] = (0.35 * out["rk_mr40"] + 0.30 * rk_dd120 + 0.20 * rk_fund + 0.15 * np.nan_to_num(rk_roe, nan=0.5)).astype(np.float32)
        del fh_21, roe_21, dd120_21, mr40_21, rk_dd120, rk_fund, rk_roe
    else:
        del ac_sub

    amt_sub = load_raw_slice(ctx, "amount", start_ev=s0_ev)
    amt_21 = amt_sub[off21:].copy()
    amt_tr = np.where(ht_sub & (amt_sub > 0), amt_sub, np.nan).astype(np.float32)
    del amt_sub, ht_sub
    amt_med20_pre = lag_mat(rolling_median(amt_tr, 20, min_p=10), 1)[off21:]
    del amt_tr
    amt_spk_21 = (amt_21 / np.maximum(amt_med20_pre, 1e5)).astype(np.float32)
    out["rk_spk"] = cs_rank_pct(amt_spk_21, out["trad_21"])
    del amt_21, amt_med20_pre, amt_spk_21

    if need_tape:
        out["r1_21"] = load_raw_slice(ctx, "ret_1d", start_ev=i21_ev)
        out["tmv_21"] = load_raw_slice(ctx, "total_mv_yi", start_ev=i21_ev)

    if need_sw2:
        _, sw2_ev, _, vocab = build_sw123_pit(ctx)
        out["sw2_21"] = sw2_ev[i21_ev:].copy()
        out["vocab"] = vocab
        del sw2_ev

    gc.collect()
    return out


def _load_broker_df(ctx: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev = ctx["i21_ev"], ctx["T_ev"]
    T_21 = T_ev - i21_ev
    c6_j = ctx["c6_to_j"]

    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=[
            "publish_date", "publish_datetime", "code", "title", "org_name", "org_code",
            "is_first_coverage", "eps_pred_y0", "eps_pred_y1",
        ],
    )
    br["pdate"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[(br["pdate"] <= cutoff) & (br["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
    br["cj"] = br["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    br = br[br["cj"] >= 0].copy()
    ei_all = map_report_dt_to_idx(br["pdate"].to_numpy(object), br["publish_datetime"].to_numpy(object), dates_ev)
    br["ei21"] = ei_all - i21_ev
    br = br[(br["ei21"] >= 0) & (br["ei21"] < T_21)].reset_index(drop=True)

    ei_a = br["ei21"].to_numpy(np.int32)
    cj_a = br["cj"].to_numpy(np.int32)
    fc_a = br["is_first_coverage"].fillna(False).to_numpy(bool)
    is_top_a = np.array([str(nm or "").strip() in TOP_INST_BROKERS for nm in br["org_name"]], dtype=bool)
    org_key = np.where(br["org_code"].fillna("").astype(str).str.strip() != "", br["org_code"].fillna("").astype(str).str.strip(), br["org_name"].fillna("").astype(str).str.strip())
    _, org_id_a = np.unique(org_key, return_inverse=True)
    return br, ei_a, cj_a, fc_a, is_top_a, org_id_a.astype(np.int32)


def run_d1(ctx: dict, collector: FactorCollector) -> None:
    t0 = time.time()
    T_21, N = ctx["T_ev"] - ctx["i21_ev"], ctx["N"]
    st = _load_base_21(ctx, need_ac=False, need_prevldr=True, need_sw2=True, need_tape=False)
    trad_21, listed_21 = st["trad_21"], st["listed_21"]
    m21 = lambda arr: np.where(trad_21, arr, np.nan).astype(np.float32)
    add1 = lambda nm, mat, desc, gr="continuous": collector.add_21(nm, "D1_BrokerCoverage_FirstCov", m21(mat), desc, gr, "2021_plus_only")

    br, ei_a, cj_a, fc_a, is_top_a, org_id_a = _load_broker_df(ctx)
    del br

    br_day = np.zeros((T_21, N), dtype=np.float32)
    np.add.at(br_day, (ei_a, cj_a), 1.0)
    def _br_share(cnt_mat: np.ndarray) -> np.ndarray:
        tot = np.sum(np.where(listed_21, cnt_mat, 0.0), axis=1, keepdims=True)
        return np.where(tot >= 5.0, cnt_mat / np.maximum(tot, 1.0), np.nan).astype(np.float32)

    c180 = rolling_sum(br_day, 180, min_p=1)
    c180_p = lag_mat(c180, 1, fill_val=0.0)
    c180_p30 = lag_mat(c180, 30, fill_val=0.0)
    c180_p60 = lag_mat(c180, 60, fill_val=0.0)
    sh180 = _br_share(c180); sh180_p = lag_mat(sh180, 1); sh180_p30 = lag_mat(sh180, 30)
    del c180, sh180

    # Emit 5, 10, 90, 20, 30, 60 counts, shares & surges one by one to keep peak RSS tiny
    c5 = rolling_sum(br_day, 5, min_p=1); sh5 = _br_share(c5)
    add1("d1_br_cnt_5d", c5, "Broker reports count in 5d")
    add1("d1_br_share_5d", sh5, "Broker reports cross-sectional share in 5d")
    add1("d1_br_surge_5v180", (c5 / 5.0 + 0.01) / (c180_p / 180.0 + 0.01), "5d daily report rate surge vs prior 180d")
    add1("d1_br_share_surge_5v180", (sh5 + 1e-4) / (sh180_p + 1e-4), "5d report share surge vs prior 180d share")
    del c5, sh5

    c10 = rolling_sum(br_day, 10, min_p=1); sh10 = _br_share(c10)
    add1("d1_br_cnt_10d", c10, "Broker reports count in 10d")
    add1("d1_br_share_10d", sh10, "Broker reports cross-sectional share in 10d")
    add1("d1_br_surge_10v180", (c10 / 10.0 + 0.01) / (c180_p / 180.0 + 0.01), "10d daily report rate surge vs prior 180d")
    add1("d1_br_share_surge_10v180", (sh10 + 1e-4) / (sh180_p + 1e-4), "10d report share surge vs prior 180d share")
    sh10_mu180 = lag_mat(rolling_mean(sh10, 180, min_p=20), 1)
    sh10_sd180 = np.maximum(lag_mat(rolling_std(sh10, 180, min_p=20), 1), 1e-4)
    add1("d1_br_share_z_10v180", (sh10 - sh10_mu180) / sh10_sd180, "10d report share Z-score vs prior 180d")
    del sh10, sh10_mu180, sh10_sd180

    c90 = rolling_sum(br_day, 90, min_p=1); sh90 = _br_share(c90)
    add1("d1_br_cnt_90d", c90, "Broker reports count in 90d")
    add1("d1_br_share_90d", sh90, "Broker reports cross-sectional share in 90d")
    del c90, sh90

    c20 = rolling_sum(br_day, 20, min_p=1); sh20 = _br_share(c20)
    sh_sg20 = (sh20 + 1e-4) / (sh180_p + 1e-4)
    add1("d1_br_cnt_20d", c20, "Broker reports count in 20d")
    add1("d1_br_share_20d", sh20, "Broker reports cross-sectional share in 20d")
    add1("d1_br_surge_20v180", (c20 / 20.0 + 0.01) / (c180_p / 180.0 + 0.01), "20d daily report rate surge vs prior 180d")
    add1("d1_br_share_surge_20v180", sh_sg20, "20d report share surge vs prior 180d share")
    rk_br_sg20 = cs_rank_pct(sh_sg20, trad_21)
    add1("d1_br_surge20_x_spk", rk_br_sg20 * st["rk_spk"], "20d broker surge rank x T0 volume spike")
    del c20, sh_sg20, rk_br_sg20, sh180_p, c180_p

    c60 = rolling_sum(br_day, 60, min_p=1); sh60 = _br_share(c60)
    add1("d1_br_cnt_60d", c60, "Broker reports count in 60d")
    add1("d1_br_share_60d", sh60, "Broker reports cross-sectional share in 60d")
    add1("d1_br_log_cnt_60d", np.log1p(c60), "Log1p broker reports in 60d")
    add1("d1_br_accel_10v60", (c10 / 10.0) - (c60 / 60.0), "10d minus 60d daily report intensity acceleration")
    add1("d1_br_share_delta_20v60", sh20 - lag_mat(sh60, 20), "20d report share minus lagged 60d share")
    rk_br_sh60 = cs_rank_pct(sh60, trad_21)
    del c10, sh20, sh60

    c30 = rolling_sum(br_day, 30, min_p=1); sh30 = _br_share(c30)
    add1("d1_br_cnt_30d", c30, "Broker reports count in 30d")
    add1("d1_br_share_30d", sh30, "Broker reports cross-sectional share in 30d")
    add1("d1_br_log_cnt_30d", np.log1p(c30), "Log1p broker reports in 30d")
    add1("d1_br_surge_30v180", (c30 / 30.0 + 0.01) / (c180_p30 / 180.0 + 0.01), "30d daily report rate surge vs non-overlapping 180d")
    add1("d1_br_share_surge_30v180", (sh30 + 1e-4) / (sh180_p30 + 1e-4), "30d report share surge vs non-overlapping 180d share")
    sh30_mu180 = lag_mat(rolling_mean(sh30, 180, min_p=20), 1)
    sh30_sd180 = np.maximum(lag_mat(rolling_std(sh30, 180, min_p=20), 1), 1e-4)
    add1("d1_br_share_z_30v180", (sh30 - sh30_mu180) / sh30_sd180, "30d report share Z-score vs prior 180d")
    del sh30_mu180, sh30_sd180, sh180_p30

    rk_br_sh30 = cs_rank_pct(sh30, trad_21)
    add1("d1_crowd_p95_escape_pen", -np.where((rk_br_sh60 >= 0.95) | (rk_br_sh30 >= 0.95), np.maximum(rk_br_sh60, rk_br_sh30), 0.0).astype(np.float32), "95% crowding peak escape penalty on broker concentration")
    add1("d1_sw2_rk_br_sh30", within_sw_rank_pct(sh30, st["sw2_21"], trad_21, st["vocab"]["unk2"]), "Intra-SW2 rank of 30d broker report share")
    add1("d1_br_sh30_x_dd60", rk_br_sh30 * st["rk_dd60"], "30d broker share rank x dd60 oversold")
    del sh30, rk_br_sh30, rk_br_sh60, br_day

    # First coverage
    fc_day = np.zeros((T_21, N), dtype=np.float32)
    if fc_a.any():
        np.add.at(fc_day, (ei_a[fc_a], cj_a[fc_a]), 1.0)
    fc10 = rolling_sum(fc_day, 10, min_p=1)
    fc20 = rolling_sum(fc_day, 20, min_p=1)
    fc30 = rolling_sum(fc_day, 30, min_p=1)
    fc60 = rolling_sum(fc_day, 60, min_p=1)
    fc180_p30 = lag_mat(rolling_sum(fc_day, 180, min_p=1), 30, fill_val=0.0)
    add1("d1_fc_cnt_10d", fc10, "First-coverage reports count in 10d")
    add1("d1_fc_cnt_20d", fc20, "First-coverage reports count in 20d")
    add1("d1_fc_cnt_30d", fc30, "First-coverage reports count in 30d")
    add1("d1_fc_cnt_60d", fc60, "First-coverage reports count in 60d")
    add1("d1_fc_share_20d", _br_share(fc20), "First-coverage cross-sectional share 20d")
    fc_sh30 = _br_share(fc30)
    add1("d1_fc_share_30d", fc_sh30, "First-coverage cross-sectional share 30d")
    add1("d1_fc_share_60d", _br_share(fc60), "First-coverage cross-sectional share 60d")
    add1("d1_fc_ratio_30d", fc30 / np.maximum(c30, 1.0), "First-coverage ratio of total reports 30d")
    add1("d1_fc_ratio_60d", fc60 / np.maximum(c60, 1.0), "First-coverage ratio of total reports 60d")
    fc_sg = (fc30 / 30.0 + 0.005) / (fc180_p30 / 180.0 + 0.005)
    add1("d1_fc_surge_30v180", fc_sg, "30d first-coverage rate surge vs prior 180d")
    add1("d1_fc_recent_15d_flag", (rolling_sum(fc_day, 15, min_p=1) >= 1.0).astype(np.float32), "Binary flag: >=1 first-coverage report in 15d", "binary")
    add1("d1_sw2_rk_fc_sh30", within_sw_rank_pct(fc_sh30, st["sw2_21"], trad_21, st["vocab"]["unk2"]), "Intra-SW2 rank of 30d first-coverage share")
    add1("d1_fc_sh30_x_dd60", cs_rank_pct(fc_sh30, trad_21) * st["rk_dd60"], "30d first-coverage share rank x dd60 oversold")
    add1("d1_fc_surge_x_mr40", cs_rank_pct(fc_sg, trad_21) * st["rk_mr40"], "First-coverage surge x prior momentum")
    del fc10, fc20, fc60, fc180_p30, fc_sh30, fc_sg, fc_day, c30, c60

    # Unique brokers & Cold-start icebreaker
    u20 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 20)
    u30 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 30)
    u60 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 60)
    u90 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 90)
    u_fc30 = _exact_unique_org_single(ei_a[fc_a], cj_a[fc_a], org_id_a[fc_a], T_21, N, 30)
    u_fc60 = _exact_unique_org_single(ei_a[fc_a], cj_a[fc_a], org_id_a[fc_a], T_21, N, 60)
    u_210 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 210)
    u_180p = lag_mat(_exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 180), 30, fill_val=0.0)
    new_org_30d = np.maximum(u_210 - u_180p, 0.0).astype(np.float32)
    del u_210, u_180p

    add1("d1_uniq_org_20d", u20, "Unique broker count covering stock in 20d")
    add1("d1_uniq_org_30d", u30, "Unique broker count covering stock in 30d")
    add1("d1_uniq_org_60d", u60, "Unique broker count covering stock in 60d")
    add1("d1_uniq_org_90d", u90, "Unique broker count covering stock in 90d")
    add1("d1_uniq_org_fc_30d", u_fc30, "Unique brokers issuing first-coverage in 30d")
    add1("d1_uniq_org_fc_60d", u_fc60, "Unique brokers issuing first-coverage in 60d")
    add1("d1_new_org_entry_30d", new_org_30d, "New brokers covering in 30d absent in prior 180d")
    add1("d1_uniq_org30_x_prevldr", cs_rank_pct(u30, trad_21) * st["prev_ldr"], "30d unique broker rank x prev-leader")
    del u20, u90, u_fc30, u_fc60, new_org_30d

    cold_strict_30 = ((c180_p30 == 0.0) & (u30 >= 2.0) & (u30 <= 5.0)).astype(np.float32)
    cold_strict_60 = ((c180_p60 == 0.0) & (u60 >= 2.0)).astype(np.float32)
    cold_soft_30 = ((c180_p30 <= 1.0) & (u30 >= 2.0)).astype(np.float32)
    cold_fc_30 = ((c180_p30 <= 1.0) & (u30 >= 2.0) & (fc30 >= 1.0)).astype(np.float32)
    add1("d1_cold_breakout_30d_2to5", cold_strict_30, "Zero reports in prior 180d -> 2..5 unique brokers in 30d", "binary")
    add1("d1_cold_breakout_60d_ge2", cold_strict_60, "Zero reports in prior 180d -> >=2 unique brokers in 60d", "binary")
    add1("d1_cold_breakout_soft_30d", cold_soft_30, "<=1 report in prior 180d -> >=2 unique brokers in 30d", "binary")
    add1("d1_cold_fc_breakout_30d", cold_fc_30, "<=1 report in prior 180d -> >=2 brokers & >=1 first-cov in 30d", "binary")
    cold_blend = np.maximum(cold_strict_30, 0.6 * cold_soft_30)
    add1("d1_cold_breakout_x_dd60", (0.2 + 0.8 * cold_blend) * st["rk_dd60"], "Cold broker breakout x dd60 oversold")
    add1("d1_cold_breakout_x_spk", (0.2 + 0.8 * cold_blend) * st["rk_spk"], "Cold broker breakout x T0 volume spike")
    add1("d1_cold_breakout_x_20cm", (0.2 + 0.8 * cold_blend) * (0.4 + 0.6 * st["is_20_21"]) * st["rk_dd60"], "Cold broker breakout x 20cm oversold")
    del cold_strict_30, cold_strict_60, cold_soft_30, cold_fc_30, cold_blend, u30, u60, fc30, c180_p30, c180_p60

    top_day = np.zeros((T_21, N), dtype=np.float32)
    top_fc_day = np.zeros((T_21, N), dtype=np.float32)
    if is_top_a.any():
        np.add.at(top_day, (ei_a[is_top_a], cj_a[is_top_a]), 1.0)
    tfc = is_top_a & fc_a
    if tfc.any():
        np.add.at(top_fc_day, (ei_a[tfc], cj_a[tfc]), 1.0)
    top30 = rolling_sum(top_day, 30, min_p=1)
    top180_p30 = lag_mat(rolling_sum(top_day, 180, min_p=1), 30, fill_val=0.0)
    u_top60 = _exact_unique_org_single(ei_a[is_top_a], cj_a[is_top_a], org_id_a[is_top_a], T_21, N, 60)
    add1("d1_top_org_cnt_30d", top30, "Top-18 institutional broker reports in 30d")
    add1("d1_top_org_uniq_60d", u_top60, "Unique Top-18 brokers covering in 60d")
    add1("d1_top_org_fc_60d", rolling_sum(top_fc_day, 60, min_p=1), "Top-18 broker first-coverage reports in 60d")
    add1("d1_top_org_surge_30v180", (top30 / 30.0 + 0.01) / (top180_p30 / 180.0 + 0.01), "Top-18 broker report surge 30d vs prior 180d")

    gc.collect()
    check_mem("w2c_d1_done")
    print(f"[W2C Part1 D1] Done {len(collector.registry)} factors in {time.time()-t0:.1f}s | RSS", flush=True)


def run_d2a(ctx: dict, collector: FactorCollector) -> None:
    """Domain 2A (25 factors, `2021_plus_only`): full 5Y broker beat/miss title NLP x PIT fundamentals."""
    t0 = time.time()
    T_21, N = ctx["T_ev"] - ctx["i21_ev"], ctx["N"]
    st = _load_base_21(ctx, need_ac=False, need_prevldr=True, need_sw2=False, need_tape=False)
    trad_21, listed_21 = st["trad_21"], st["listed_21"]
    m21 = lambda arr: np.where(trad_21, arr, np.nan).astype(np.float32)
    add2_21 = lambda nm, mat, desc, gr="continuous": collector.add_21(nm, "D2_EPS_Revision_Flow", m21(mat), desc, gr, "2021_plus_only")

    br, ei_a, cj_a, fc_a, _, _ = _load_broker_df(ctx)
    rx_beat = re.compile(r"(超预期|上调|大幅增长|倍增|大增|扭亏|拐点|业绩高增|加速|放量|景气|创新高)")
    rx_miss = re.compile(r"(低于预期|不及预期|下调|承压|下滑|下降|亏损|减值|短期波动|筑底)")
    rx_depth = re.compile(r"(深度|首次|专题|重塑|重构|拐点)")
    titles = br["title"].fillna("").astype(str).tolist()
    del br
    t_beat_a = np.array([bool(rx_beat.search(s)) for s in titles], dtype=bool)
    t_miss_a = np.array([bool(rx_miss.search(s)) for s in titles], dtype=bool)
    t_depth_a = np.array([bool(rx_depth.search(s)) for s in titles], dtype=bool)
    del titles

    br_day = np.zeros((T_21, N), dtype=np.float32)
    fc_day = np.zeros((T_21, N), dtype=np.float32)
    beat_day = np.zeros((T_21, N), dtype=np.float32)
    miss_day = np.zeros((T_21, N), dtype=np.float32)
    depth_day = np.zeros((T_21, N), dtype=np.float32)
    depth_fc_day = np.zeros((T_21, N), dtype=np.float32)
    np.add.at(br_day, (ei_a, cj_a), 1.0)
    if fc_a.any():
        np.add.at(fc_day, (ei_a[fc_a], cj_a[fc_a]), 1.0)
    if t_beat_a.any():
        np.add.at(beat_day, (ei_a[t_beat_a], cj_a[t_beat_a]), 1.0)
    if t_miss_a.any():
        np.add.at(miss_day, (ei_a[t_miss_a], cj_a[t_miss_a]), 1.0)
    if t_depth_a.any():
        np.add.at(depth_day, (ei_a[t_depth_a], cj_a[t_depth_a]), 1.0)
    dfc = t_depth_a & fc_a
    if dfc.any():
        np.add.at(depth_fc_day, (ei_a[dfc], cj_a[dfc]), 1.0)
    del ei_a, cj_a, fc_a, t_beat_a, t_miss_a, t_depth_a, dfc

    c20 = rolling_sum(br_day, 20, min_p=1)
    c30 = rolling_sum(br_day, 30, min_p=1)
    c60 = rolling_sum(br_day, 60, min_p=1)
    fc60 = rolling_sum(fc_day, 60, min_p=1)
    bt20 = rolling_sum(beat_day, 20, min_p=1)
    bt30 = rolling_sum(beat_day, 30, min_p=1)
    bt60 = rolling_sum(beat_day, 60, min_p=1)
    ms20 = rolling_sum(miss_day, 20, min_p=1)
    ms30 = rolling_sum(miss_day, 30, min_p=1)
    ms60 = rolling_sum(miss_day, 60, min_p=1)
    dp60 = rolling_sum(depth_day, 60, min_p=1)
    dpfc60 = rolling_sum(depth_fc_day, 60, min_p=1)
    del br_day, fc_day, beat_day, miss_day, depth_day, depth_fc_day
    gc.collect()

    def _br_share(cnt_mat: np.ndarray) -> np.ndarray:
        tot = np.sum(np.where(listed_21, cnt_mat, 0.0), axis=1, keepdims=True)
        return np.where(tot >= 5.0, cnt_mat / np.maximum(tot, 1.0), np.nan).astype(np.float32)

    t_net20 = (bt20 - ms20) / np.maximum(c20, 1.0)
    t_net30 = (bt30 - ms30) / np.maximum(c30, 1.0)
    t_net60 = (bt60 - ms60) / np.maximum(c60, 1.0)
    no_miss_60 = np.where(c60 >= 1.0, 1.0 - ms60 / np.maximum(c60, 1.0), np.nan).astype(np.float32)

    add2_21("d2_title_beat_cnt_20d", bt20, "Broker title earnings-beat/upgrade count 20d")
    add2_21("d2_title_beat_cnt_30d", bt30, "Broker title earnings-beat/upgrade count 30d")
    add2_21("d2_title_beat_cnt_60d", bt60, "Broker title earnings-beat/upgrade count 60d")
    add2_21("d2_title_beat_ratio_30d", bt30 / np.maximum(c30, 1.0), "Broker title beat ratio in 30d")
    add2_21("d2_title_beat_ratio_60d", bt60 / np.maximum(c60, 1.0), "Broker title beat ratio in 60d")
    add2_21("d2_title_beat_share_30d", _br_share(bt30), "Broker title beat cross-sectional share 30d")
    add2_21("d2_title_net_rev_20d", t_net20, "Broker title (beat - miss)/total 20d")
    add2_21("d2_title_net_rev_30d", t_net30, "Broker title (beat - miss)/total 30d")
    add2_21("d2_title_net_rev_60d", t_net60, "Broker title (beat - miss)/total 60d")
    add2_21("d2_title_net_rev_accel", t_net20 - lag_mat(t_net60, 30), "Broker title net revision 20d minus lagged 60d")
    add2_21("d2_title_no_miss_ratio_60d", no_miss_60, "Zero-miss ratio among covered stocks 60d")
    add2_21("d2_title_depth_cnt_60d", dp60, "Depth/inflection broker reports count 60d")
    add2_21("d2_title_depth_fc_60d", dpfc60, "Depth + first-coverage reports count 60d")

    rk_tbeat = cs_rank_pct(bt30, trad_21)
    rk_tnet = cs_rank_pct(t_net60, trad_21)
    rk_nomiss = cs_rank_pct(no_miss_60, trad_21)
    rk_c60 = cs_rank_pct(np.log1p(c60), trad_21)
    rk_fc60 = cs_rank_pct(fc60, trad_21)
    c60_ge2 = np.where(c60 >= 2.0, 1.0, 0.3).astype(np.float32)
    log_c60 = np.log1p(c60)
    del bt20, bt30, bt60, ms20, ms30, ms60, dp60, dpfc60, t_net20, t_net30, t_net60, no_miss_60, c20, c30, c60, fc60
    gc.collect()

    add2_21("d2_title_beat_x_dd60", rk_tbeat * st["rk_dd60"], "30d title beat count x dd60 oversold")
    add2_21("d2_title_beat_x_prevldr", rk_tbeat * st["prev_ldr"], "30d title beat count x prev-leader")
    add2_21("d2_title_net_rev_x_dd60", rk_tnet * st["rk_dd60"], "60d title net revision x dd60 oversold")
    add2_21("d2_title_net_rev_x_spk", rk_tnet * st["rk_spk"], "60d title net revision x T0 vol spike")
    add2_21("d2_br_no_miss_x_dd60", c60_ge2 * np.nan_to_num(rk_nomiss, nan=0.4) * st["rk_dd60"], "Dense coverage without miss x dd60")
    del rk_tbeat, rk_nomiss, c60_ge2, st
    gc.collect()

    i21_ev = ctx["i21_ev"]
    fn_21 = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["YSTZ", "SJLTZ", "DEDUCT_BASIC_EPS"], max_stale=240, out_start_ev=i21_ev)
    ystz = fn_21["YSTZ"]; sjltz = fn_21["SJLTZ"]; ded_eps = fn_21["DEDUCT_BASIC_EPS"]
    del fn_21
    ded_eps_qoq = ded_eps - lag_mat(ded_eps, 65)
    sj_accel = sjltz - lag_mat(sjltz, 65)
    rk_sj = cs_rank_pct(sjltz, trad_21)
    rk_ys = cs_rank_pct(ystz, trad_21)
    rk_ded_q = cs_rank_pct(ded_eps_qoq, trad_21)
    rk_sj_ac = cs_rank_pct(sj_accel, trad_21)
    del ded_eps, ded_eps_qoq, sj_accel, ystz, sjltz
    gc.collect()

    add2_21("d2_br_cov_x_deduct_eps_qoq", rk_c60 * np.nan_to_num(rk_ded_q, nan=0.5), "60d broker coverage x quarterly deduct EPS QoQ")
    add2_21("d2_br_cov_x_np_yoy_accel", rk_c60 * np.nan_to_num(rk_sj_ac, nan=0.5), "60d broker coverage x NP YoY acceleration")
    add2_21("d2_br_cov_x_rev_yoy", rk_c60 * np.nan_to_num(rk_ys, nan=0.5), "60d broker coverage x PIT revenue YoY")
    add2_21("d2_fc_x_rev_pos", rk_fc60 * np.nan_to_num(rk_ys, nan=0.5), "60d first-coverage x revenue YoY")
    add2_21("d2_br_fund_confirm_comp", 0.35 * np.nan_to_num(rk_tnet, nan=0.5) + 0.30 * rk_c60 + 0.20 * np.nan_to_num(rk_sj, nan=0.5) + 0.15 * np.nan_to_num(rk_ys, nan=0.5), "Domain 2A composite broker + fundamental confirmation")
    del rk_ded_q, rk_sj_ac, rk_fc60, rk_sj, rk_ys, rk_tnet
    gc.collect()

    def _pa_extra(df_in: pd.DataFrame) -> pd.DataFrame:
        df_in = df_in.copy()
        lo = pd.to_numeric(df_in["ADD_AMP_LOWER"], errors="coerce")
        hi = pd.to_numeric(df_in["ADD_AMP_UPPER"], errors="coerce")
        df_in["pa_amp_mid"] = np.where(np.isfinite(lo) & np.isfinite(hi), 0.5 * (lo + hi), np.where(np.isfinite(lo), lo, hi))
        df_in["pa_sign"] = np.where(df_in["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈"]), 1.0, np.where(df_in["PREDICT_TYPE"].isin(["预减", "首亏", "续亏", "略减"]), -1.0, 0.0))
        return df_in
    pa_d = stream_pit_parquet(
        ctx, DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE",
        ["pa_amp_mid", "pa_sign"], max_stale=90, extra_fn=_pa_extra, raw_cols=["PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"], out_start_ev=i21_ev,
    )
    pa_amp = pa_d["pa_amp_mid"]; pa_sgn = pa_d["pa_sign"]
    del pa_d
    rk_pa = cs_rank_pct(np.nan_to_num(pa_amp, nan=0.0) * np.where(np.isfinite(pa_sgn), np.maximum(pa_sgn, 0.0), 0.5), trad_21)
    add2_21("d2_br_cov_x_preann_amp", rk_c60 * rk_pa, "60d broker coverage x PIT preannouncement amplitude")
    add2_21("d2_br_cov_x_preann_pos", log_c60 * np.maximum(np.nan_to_num(pa_sgn, nan=0.0), 0.0), "60d broker coverage x positive preannouncement")

    gc.collect()
    check_mem("w2c_d2a_done")
    print(f"[W2C Part1 D2A] Done {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)


def run_d2b(ctx: dict, collector: FactorCollector) -> None:
    """Domain 2B (22 factors, `2024_plus_eps`): quantitative FY26E/27E same-broker paired & consensus EPS revisions + dynamic Fwd PE."""
    t0 = time.time()
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev
    st = _load_base_21(ctx, need_ac=True, need_prevldr=True, need_sw2=False, need_tape=False)
    trad_21 = st["trad_21"]
    m21 = lambda arr: np.where(trad_21, arr, np.nan).astype(np.float32)
    i24_21 = int(np.searchsorted(ctx["dates_ev"][i21_ev:], "2024-02-01", side="left"))
    def add2_eps(nm: str, mat: np.ndarray, desc: str, gr: str = "continuous") -> None:
        res = m21(mat)
        res[:i24_21] = np.nan
        collector.add_21(nm, "D2_EPS_Revision_Flow", res, desc, gr, "2024_plus_eps")

    br, ei_a, cj_a, fc_a, _, org_id_a = _load_broker_df(ctx)
    qf_21 = load_raw_slice(ctx, "qfq_factor", start_ev=i21_ev)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub_q = np.where(qf_21[:, c0:c1] > 0, qf_21[:, c0:c1], np.nan)
        qf_21[:, c0:c1] = pd.DataFrame(sub_q).ffill().bfill().fillna(1.0).to_numpy(np.float32)
    qf_pt = np.maximum(qf_21[ei_a, cj_a].astype(np.float64), 1e-4)
    del qf_21

    e0_adj = pd.to_numeric(br["eps_pred_y0"], errors="coerce").to_numpy(np.float64) / qf_pt
    e1_adj = pd.to_numeric(br["eps_pred_y1"], errors="coerce").to_numpy(np.float64) / qf_pt
    del br, qf_pt, fc_a

    pair_rev_sum = np.zeros((T_21, N), dtype=np.float32)
    pair_rev_cnt = np.zeros((T_21, N), dtype=np.float32)
    pair_up_cnt = np.zeros((T_21, N), dtype=np.float32)
    m_e0 = np.isfinite(e0_adj)
    if m_e0.any():
        df_p = pd.DataFrame({
            "cj": cj_a[m_e0], "org": org_id_a[m_e0], "ei": ei_a[m_e0],
            "e0": e0_adj[m_e0], "ord": np.flatnonzero(m_e0),
        }).sort_values(["cj", "org", "ei", "ord"], kind="mergesort")
        p_cj = df_p["cj"].to_numpy(np.int32)
        p_or = df_p["org"].to_numpy(np.int32)
        p_ei = df_p["ei"].to_numpy(np.int32)
        p_e0 = df_p["e0"].to_numpy(np.float64)
        for k in range(1, len(p_e0)):
            if p_cj[k] == p_cj[k - 1] and p_or[k] == p_or[k - 1] and 0 < (p_ei[k] - p_ei[k - 1]) <= 180 and p_e0[k - 1] > 0.03:
                rv = max(-0.8, min(2.0, p_e0[k] / p_e0[k - 1] - 1.0))
                ei_k, cj_k = int(p_ei[k]), int(p_cj[k])
                pair_rev_sum[ei_k, cj_k] += np.float32(rv)
                pair_rev_cnt[ei_k, cj_k] += 1.0
                if rv > 0.01:
                    pair_up_cnt[ei_k, cj_k] += 1.0
        del df_p, p_cj, p_or, p_ei, p_e0
    del org_id_a

    pair_sum60 = rolling_sum(pair_rev_sum, 60, min_p=1)
    pair_cnt60 = rolling_sum(pair_rev_cnt, 60, min_p=1)
    pair_up60 = rolling_sum(pair_up_cnt, 60, min_p=1)
    pair_eps_rev60 = np.where(pair_cnt60 >= 1.0, pair_sum60 / np.maximum(pair_cnt60, 1.0), np.nan).astype(np.float32)
    pair_eps_up_rat60 = np.where(pair_cnt60 >= 1.0, pair_up60 / np.maximum(pair_cnt60, 1.0), np.nan).astype(np.float32)
    add2_eps("d2_pair_eps_rev_60d", pair_eps_rev60, "Same-broker same-FY paired FY26E EPS revision 60d")
    add2_eps("d2_pair_eps_up_ratio_60d", pair_eps_up_rat60, "Same-broker same-FY paired upward revision ratio 60d")
    add2_eps("d2_pair_eps_up_cnt_60d", np.where(pair_cnt60 >= 1.0, pair_up60, np.nan), "Same-broker same-FY paired upward revision count 60d")
    rk_pair_rev = cs_rank_pct(pair_eps_rev60, trad_21)
    add2_eps("d2_pair_eps_rev_x_dd60", rk_pair_rev * st["rk_dd60"], "Same-broker paired EPS revision x dd60 oversold")
    del pair_rev_sum, pair_rev_cnt, pair_up_cnt, pair_sum60, pair_cnt60, pair_up60, pair_eps_rev60, pair_eps_up_rat60, rk_pair_rev
    gc.collect()

    e0_sum = np.zeros((T_21, N), dtype=np.float64); e0_cnt = np.zeros((T_21, N), dtype=np.float32)
    e1_sum = np.zeros((T_21, N), dtype=np.float64); e1_cnt = np.zeros((T_21, N), dtype=np.float32)
    m_e1 = np.isfinite(e1_adj)
    if m_e0.any():
        np.add.at(e0_sum, (ei_a[m_e0], cj_a[m_e0]), e0_adj[m_e0])
        np.add.at(e0_cnt, (ei_a[m_e0], cj_a[m_e0]), 1.0)
    if m_e1.any():
        np.add.at(e1_sum, (ei_a[m_e1], cj_a[m_e1]), e1_adj[m_e1])
        np.add.at(e1_cnt, (ei_a[m_e1], cj_a[m_e1]), 1.0)
    e0_day = np.where(e0_cnt > 0, e0_sum / np.maximum(e0_cnt, 1.0), np.nan).astype(np.float32)
    e1_day = np.where(e1_cnt > 0, e1_sum / np.maximum(e1_cnt, 1.0), np.nan).astype(np.float32)
    del e0_sum, e1_sum, e0_cnt, e1_cnt, e1_adj

    e0_med30 = rolling_median(e0_day, 30, min_p=1)
    e0_med60 = rolling_median(e0_day, 60, min_p=1)
    e0_prior_60_180 = lag_mat(rolling_median(e0_day, 120, min_p=1), 60)
    e0_prior_30_90 = lag_mat(rolling_median(e0_day, 60, min_p=1), 30)
    del e0_day
    e1_med60 = rolling_median(e1_day, 60, min_p=1)
    e1_prior_60_180 = lag_mat(rolling_median(e1_day, 120, min_p=1), 60)
    del e1_day
    gc.collect()

    def _safe_rev(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
        ok = np.isfinite(cur) & np.isfinite(prev) & (prev > 0.03)
        safe_p = np.where(ok, prev, 1.0)
        return np.where(ok, np.clip(cur / safe_p - 1.0, -0.8, 2.0), np.nan).astype(np.float32)

    eps_rev_30v180 = _safe_rev(e0_med30, e0_prior_60_180)
    eps_rev_60v180 = _safe_rev(e0_med60, e0_prior_60_180)
    eps_rev_30v90 = _safe_rev(e0_med30, e0_prior_30_90)
    eps1_rev_60v180 = _safe_rev(e1_med60, e1_prior_60_180)
    eps_rev_blend = np.where(np.isfinite(eps_rev_60v180) & np.isfinite(eps1_rev_60v180), 0.5 * eps_rev_60v180 + 0.5 * eps1_rev_60v180, eps_rev_60v180).astype(np.float32)
    add2_eps("d2_eps_rev_30v180", eps_rev_30v180, "30d vs 60-180d FY26E EPS median revision")
    add2_eps("d2_eps_rev_60v180", eps_rev_60v180, "60d vs 60-180d FY26E EPS median revision")
    add2_eps("d2_eps_rev_30v90", eps_rev_30v90, "30d vs 30-90d FY26E EPS median revision")
    add2_eps("d2_eps_y1_rev_60v180", eps1_rev_60v180, "60d vs 60-180d FY27E EPS median revision")
    add2_eps("d2_eps_rev_blend_60v180", eps_rev_blend, "Blended FY26E+FY27E same-FY EPS revision")
    del e0_med30, e0_prior_30_90, e1_med60, e1_prior_60_180, eps_rev_30v180, eps_rev_30v90, eps1_rev_60v180, eps_rev_blend

    up_rep = np.zeros((T_21, N), dtype=np.float32); dn_rep = np.zeros((T_21, N), dtype=np.float32); tot_rev_rep = np.zeros((T_21, N), dtype=np.float32)
    if m_e0.any():
        idx_e0 = np.flatnonzero(m_e0)
        p_ref = e0_prior_60_180[ei_a[idx_e0], cj_a[idx_e0]]
        cur_v = e0_adj[idx_e0]
        ok_cmp = np.isfinite(p_ref) & (p_ref > 0.03)
        if ok_cmp.any():
            sel = idx_e0[ok_cmp]
            ratio = cur_v[ok_cmp] / p_ref[ok_cmp] - 1.0
            np.add.at(tot_rev_rep, (ei_a[sel], cj_a[sel]), 1.0)
            m_up = ratio > 0.01; m_dn = ratio < -0.01
            if m_up.any():
                np.add.at(up_rep, (ei_a[sel[m_up]], cj_a[sel[m_up]]), 1.0)
            if m_dn.any():
                np.add.at(dn_rep, (ei_a[sel[m_dn]], cj_a[sel[m_dn]]), 1.0)
    del e0_adj, e0_prior_60_180, ei_a, cj_a, m_e0

    up30 = rolling_sum(up_rep, 30, min_p=1); dn30 = rolling_sum(dn_rep, 30, min_p=1); tot30 = rolling_sum(tot_rev_rep, 30, min_p=1)
    up60 = rolling_sum(up_rep, 60, min_p=1); dn60 = rolling_sum(dn_rep, 60, min_p=1); tot60 = rolling_sum(tot_rev_rep, 60, min_p=1)
    del up_rep, dn_rep, tot_rev_rep
    up_rat30 = np.where(tot30 >= 1.0, up30 / np.maximum(tot30, 1.0), np.nan).astype(np.float32)
    up_rat60 = np.where(tot60 >= 1.0, up60 / np.maximum(tot60, 1.0), np.nan).astype(np.float32)
    net_up_rat30 = np.where(tot30 >= 1.0, (up30 - dn30) / np.maximum(tot30, 1.0), np.nan).astype(np.float32)
    net_up_rat60 = np.where(tot60 >= 1.0, (up60 - dn60) / np.maximum(tot60, 1.0), np.nan).astype(np.float32)
    add2_eps("d2_eps_up_rev_cnt_30d", np.where(tot30 >= 1.0, up30, np.nan), "Count of EPS upward revisions in 30d")
    add2_eps("d2_eps_up_rev_cnt_60d", np.where(tot60 >= 1.0, up60, np.nan), "Count of EPS upward revisions in 60d")
    add2_eps("d2_eps_up_rev_ratio_30d", up_rat30, "Share of upward EPS revisions in 30d")
    add2_eps("d2_eps_up_rev_ratio_60d", up_rat60, "Share of upward EPS revisions in 60d")
    add2_eps("d2_eps_net_up_ratio_30d", net_up_rat30, "Net (up - down) EPS revision ratio 30d")
    add2_eps("d2_eps_net_up_ratio_60d", net_up_rat60, "Net (up - down) EPS revision ratio 60d")
    del up30, dn30, tot30, up60, dn60, tot60, up_rat30, up_rat60, net_up_rat30

    ac_21 = st["ac_21"]
    with np.errstate(divide="ignore", invalid="ignore"):
        dyn_fwd_pe = np.where(np.isfinite(e0_med60) & (e0_med60 > 0.02) & np.isfinite(ac_21) & (ac_21 > 0), ac_21 / np.maximum(e0_med60, 0.02), np.nan).astype(np.float32)
    dyn_fwd_pe = np.where((dyn_fwd_pe > 1.0) & (dyn_fwd_pe < 500.0), dyn_fwd_pe, np.nan).astype(np.float32)
    dyn_fwd_ey = np.where(np.isfinite(dyn_fwd_pe), 1.0 / np.maximum(dyn_fwd_pe, 1.0), np.nan).astype(np.float32)
    fwd_pe_cheap_pct = (1.0 - rolling_rank_pct(dyn_fwd_pe, 250, min_p=20)).astype(np.float32)
    eps_intact_flag = np.where(np.isfinite(eps_rev_60v180), (eps_rev_60v180 >= -0.05).astype(np.float32), np.nan).astype(np.float32)
    del ac_21, e0_med60, dyn_fwd_pe

    add2_eps("d2_eps_intact_flag", eps_intact_flag, "Binary: EPS 60v180 revision >= -5% (not downgraded)")
    add2_eps("d2_dyn_fwd_ey", dyn_fwd_ey, "Dynamic FY26E forward earnings yield (EPS/Price)")
    add2_eps("d2_dyn_fwd_pe_cheap_1y", fwd_pe_cheap_pct, "1 - 1Y causal percentile of dynamic forward PE")

    rk_eps_rev = cs_rank_pct(eps_rev_60v180, trad_21)
    rk_up_rat = cs_rank_pct(net_up_rat60, trad_21)
    rk_fey = cs_rank_pct(dyn_fwd_ey, trad_21)
    add2_eps("d2_eps_rev_x_dd60", rk_eps_rev * st["rk_dd60"], "Consensus EPS revision rank x dd60 oversold")
    add2_eps("d2_eps_rev_x_cheap_pe", rk_eps_rev * fwd_pe_cheap_pct, "EPS revision rank x cheap 1Y forward PE")
    add2_eps("d2_eps_up_ratio_x_prevldr", rk_up_rat * st["prev_ldr"], "Net upward EPS revision ratio x prev-leader")
    add2_eps("d2_eps_intact_wrongkill", np.where(np.isfinite(eps_intact_flag), eps_intact_flag * (0.5 * st["rk_dd60"] + 0.5 * st["prev_ldr"]) * (0.4 + 0.6 * np.nan_to_num(rk_fey, nan=0.5)), np.nan), "EPS intact (>= -5%) x wrongkill prev-leader x cheap EY")

    gc.collect()
    check_mem("w2c_d2b_done")
    print(f"[W2C Part1 D2B] Done {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)


def run_d3(ctx: dict, collector: FactorCollector) -> None:
    t0 = time.time()
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev

    # Phase 1: Scan Xueqiu & Guba BEFORE loading large broker/market arrays (keeps peak RSS < 1.35 GB)
    xq_s0 = max(0, i21_ev - 90)
    xq_off = i21_ev - xq_s0
    ret_d = _scan_xueqiu_guba(ctx, start_ev=xq_s0)

    st = _load_base_21(ctx, need_ac=False, need_prevldr=True, need_sw2=True, need_tape=False)
    st.pop("rk_mr40", None)
    trad_21, listed_21 = st["trad_21"], st["listed_21"]
    m21 = lambda arr: np.where(trad_21, arr, np.nan).astype(np.float32)
    add3 = lambda nm, mat, desc, gr="continuous": collector.add_21(nm, "D3_BrokerLead_RetailLag_Scissor", m21(mat), desc, gr, "2021_plus_only")

    def _ret_share_pop(key: str, win: int, min_cov_stocks: int = 80, pop: bool = True) -> np.ndarray:
        mat_pad = ret_d.pop(key) if pop else ret_d[key]
        rs = rolling_sum(mat_pad, win, min_p=1)[xq_off:]
        del mat_pad
        tot = np.nansum(np.where(listed_21, rs, 0.0), axis=1, keepdims=True)
        n_act = np.sum(listed_21 & (rs > 0), axis=1, keepdims=True)
        ok = (n_act >= min_cov_stocks) & (tot >= 50.0)
        return np.where(ok, rs / np.maximum(tot, 1.0), np.nan).astype(np.float32)

    xq_sh1 = _ret_share_pop("xq_cnt", 1, 20, pop=False)
    xq_sh5 = _ret_share_pop("xq_cnt", 5, 80, pop=False)
    xq_sh20 = _ret_share_pop("xq_cnt", 20, 150, pop=True)
    xq_esh20 = _ret_share_pop("xq_eng", 20, 150, pop=True)
    gb_sh20 = _ret_share_pop("gb_cnt", 20, 100, pop=True)
    del ret_d
    gc.collect()

    xq_mu60 = lag_mat(rolling_mean(xq_sh5, 60, min_p=15), 1)
    xq_surge_5v60 = np.where(np.isfinite(xq_sh5) & np.isfinite(xq_mu60), (xq_sh5 + 1e-4) / (xq_mu60 + 1e-4), np.nan).astype(np.float32)
    xq_1v60 = np.where(np.isfinite(xq_sh1) & np.isfinite(xq_mu60), (xq_sh1 + 1e-4) / (xq_mu60 + 1e-4), np.nan).astype(np.float32)
    del xq_mu60, xq_sh1

    rk_xq5 = cs_rank_pct(xq_sh5, trad_21)
    rk_xq20 = cs_rank_pct(xq_sh20, trad_21)
    rk_xq_e20 = cs_rank_pct(xq_esh20, trad_21)
    rk_gb20 = cs_rank_pct(gb_sh20, trad_21)
    rk_xq_sg = cs_rank_pct(xq_surge_5v60, trad_21)
    del xq_esh20, gb_sh20, xq_surge_5v60
    gc.collect()

    # Phase 2: Broker coverage & scissor vs Xueqiu/Guba
    br, ei_a, cj_a, fc_a, _, org_id_a = _load_broker_df(ctx)
    del br
    br_day = np.zeros((T_21, N), dtype=np.float32); fc_day = np.zeros((T_21, N), dtype=np.float32)
    np.add.at(br_day, (ei_a, cj_a), 1.0)
    if fc_a.any():
        np.add.at(fc_day, (ei_a[fc_a], cj_a[fc_a]), 1.0)

    def _br_share(cnt_mat: np.ndarray) -> np.ndarray:
        tot = np.sum(np.where(listed_21, cnt_mat, 0.0), axis=1, keepdims=True)
        return np.where(tot >= 5.0, cnt_mat / np.maximum(tot, 1.0), np.nan).astype(np.float32)

    u60 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 60)
    u90 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 90)
    del ei_a, cj_a, fc_a, org_id_a

    c5 = rolling_sum(br_day, 5, min_p=1); sh5 = _br_share(c5); rk_br5 = cs_rank_pct(sh5, trad_21)
    add3("d3_br_sh5_minus_xq_sh5", sh5 - xq_sh5, "Broker 5d share minus Xueqiu 5d share")
    add3("d3_br_rk5_minus_xq_rk5", rk_br5 - rk_xq5, "Rank(Broker 5d share) minus Rank(Xueqiu 5d share)")
    del c5, sh5, xq_sh5, rk_br5, rk_xq5

    c180 = rolling_sum(br_day, 180, min_p=1); sh180_p = lag_mat(_br_share(c180), 1)
    c20 = rolling_sum(br_day, 20, min_p=1); sh20 = _br_share(c20); rk_br20 = cs_rank_pct(sh20, trad_21)
    rk_br_sg20 = cs_rank_pct((sh20 + 1e-4) / (sh180_p + 1e-4), trad_21)
    add3("d3_br_sh20_minus_xq_sh20", sh20 - xq_sh20, "Broker 20d share minus Xueqiu 20d share")
    add3("d3_br_rk20_minus_xq_rk20", rk_br20 - rk_xq20, "Rank(Broker 20d share) minus Rank(Xueqiu 20d share)")
    add3("d3_br_rk20_minus_gb_rk20", rk_br20 - rk_gb20, "Rank(Broker 20d share) minus Rank(Guba 20d share)")
    add3("d3_br_surge_minus_xq_surge", rk_br_sg20 - rk_xq_sg, "Broker 20v180 surge rank minus Xueqiu 5v60 surge rank")
    del sh20, sh180_p, rk_br20, rk_gb20, rk_br_sg20, rk_xq_sg

    c90 = rolling_sum(br_day, 90, min_p=1)
    add3("d3_br_decel_from_crowd", np.where(u90 > 12.0, (c20 / 20.0) - (c90 / 90.0), 0.0).astype(np.float32), "Coverage momentum shift among crowded >12 broker names")
    del u90, c90

    c30 = rolling_sum(br_day, 30, min_p=1); sh30 = _br_share(c30); rk_br_sh30 = cs_rank_pct(sh30, trad_21)
    fc30 = rolling_sum(fc_day, 30, min_p=1); fc_sh30 = _br_share(fc30); rk_fc_sh30 = cs_rank_pct(fc_sh30, trad_21)
    del br_day, fc_day, fc_sh30

    add3("d3_br_sh30_minus_xq_sh20", sh30 - xq_sh20, "Broker 30d share minus Xueqiu 20d share")
    add3("d3_anti_crowd_peak_ratio", -np.where(c180 > 15.0, c30 / np.maximum(c180, 1.0), 0.0).astype(np.float32), "Anti-peak ratio when already >15 total 180d reports")
    del sh30, xq_sh20, c180

    scis_rk30_xq20 = rk_br_sh30 - rk_xq20
    scis_fc30_xq20 = rk_fc_sh30 - rk_xq20
    scis_u30_xq20 = cs_rank_pct(c30, trad_21) - rk_xq20
    del c30

    add3("d3_br_rk30_minus_xq_rk20", scis_rk30_xq20, "Rank(Broker 30d share) minus Rank(Xueqiu 20d share)")
    add3("d3_br_rk30_minus_xq_eng20", rk_br_sh30 - rk_xq_e20, "Rank(Broker 30d share) minus Rank(Xueqiu engagement 20d)")
    add3("d3_fc_rk30_minus_xq_rk20", scis_fc30_xq20, "Rank(First-coverage 30d share) minus Rank(Xueqiu 20d)")
    add3("d3_uniq_org30_minus_xq_rk20", scis_u30_xq20, "Rank(Broker 30d cnt) minus Rank(Xueqiu 20d)")
    add3("d3_br_early_stealth_flag", np.where(np.isfinite(rk_xq20), ((rk_br_sh30 >= 0.70) & (rk_xq20 <= 0.45)).astype(np.float32), np.nan), "Golden stealth: top-30% broker cov + bottom-45% Xueqiu", "binary")
    add3("d3_fc_early_stealth_flag", np.where(np.isfinite(rk_xq20), ((fc30 >= 1.0) & (rk_xq20 <= 0.45)).astype(np.float32), np.nan), "Golden stealth: first-cov 30d + quiet Xueqiu", "binary")
    add3("d3_br_lead_xq_lag_x_dd60", cs_rank_pct(scis_rk30_xq20, trad_21) * st["rk_dd60"], "Broker-lead minus Xueqiu-lag x dd60 oversold")
    add3("d3_br_lead_xq_lag_x_prevldr", cs_rank_pct(scis_rk30_xq20, trad_21) * st["prev_ldr"], "Broker-lead minus Xueqiu-lag x prev-leader")
    add3("d3_fc_lead_xq_lag_x_dd60", cs_rank_pct(scis_fc30_xq20, trad_21) * st["rk_dd60"], "First-coverage minus Xueqiu-lag x dd60 oversold")
    add3("d3_anti_crowd_br_xq_overheat", -np.where(np.isfinite(rk_xq20) & (rk_br_sh30 >= 0.85) & (rk_xq20 >= 0.85), rk_br_sh30 * rk_xq20, 0.0).astype(np.float32), "Anti-overheat penalty when both broker & Xueqiu top 15%")
    del fc30, rk_xq_e20, scis_rk30_xq20, scis_fc30_xq20, scis_u30_xq20
    gc.collect()

    # Phase 3: SW2 Flash + Institutional Lead vs Retail Lag
    heat = pd.read_parquet(
        DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=[
            "trade_date", "theme_layer", "theme_id", "heat_z_60d", "ir_surge_z_60d",
            "inst_ind_lead_z", "retail_sector_share", "retail_lag_z", "retail_lag_pct_rank",
        ],
    )
    heat = heat[(heat["trade_date"] <= ctx["cutoff"]) & (heat["theme_layer"] == "SW2")].copy()
    d21_i = {str(d): i for i, d in enumerate(ctx["dates_ev"][i21_ev:])}
    sw2_21, vocab = st["sw2_21"], st["vocab"]
    sw2_to_id = {nm: idx for idx, nm in enumerate(vocab["sw2"])}
    heat["di"] = heat["trade_date"].map(d21_i).fillna(-1).astype(np.int32)
    heat["ki"] = heat["theme_id"].map(sw2_to_id).fillna(-1).astype(np.int32)
    heat = heat[(heat["di"] >= 0) & (heat["ki"] >= 0)]
    K_sw2 = len(vocab["sw2"]) + 1
    sw2_idx = np.where((sw2_21 >= 0) & (sw2_21 < len(vocab["sw2"])), sw2_21, len(vocab["sw2"]))
    rows_t = np.arange(T_21)[:, None]

    def _sw2_h(col: str) -> np.ndarray:
        m = np.full((T_21, K_sw2), np.nan, dtype=np.float32)
        m[heat["di"].to_numpy(np.int32), heat["ki"].to_numpy(np.int32)] = heat[col].to_numpy(np.float32)
        return m[rows_t, sw2_idx]

    sw2_rlrk = _sw2_h("retail_lag_pct_rank"); sw2_rlz = _sw2_h("retail_lag_z")
    sw2_irz = _sw2_h("ir_surge_z_60d"); sw2_ilead = _sw2_h("inst_ind_lead_z")
    sw2_hz60 = _sw2_h("heat_z_60d"); sw2_rsh = _sw2_h("retail_sector_share")
    del heat

    br_sw2_mat = np.full((T_21, K_sw2), np.nan, dtype=np.float32)
    sw2_valid = (sw2_21 >= 0) & (sw2_21 < len(vocab["sw2"])) & listed_21
    for t in range(T_21):
        ok = sw2_valid[t]
        if not ok.any():
            continue
        sids = sw2_21[t, ok].astype(np.int32)
        vals = c20[t, ok]
        tot_t = float(vals.sum())
        if tot_t >= 10.0:
            br_sw2_mat[t, : len(vocab["sw2"])] = (np.bincount(sids, weights=vals, minlength=len(vocab["sw2"])) / tot_t).astype(np.float32)
    del c20, sw2_21, sw2_valid
    br_sw2_mu60 = lag_mat(rolling_mean(br_sw2_mat, 60, min_p=15), 1)
    br_sw2_sd60 = np.maximum(lag_mat(rolling_std(br_sw2_mat, 60, min_p=15), 1), 1e-4)
    sw2_br_sh = br_sw2_mat[rows_t, sw2_idx]
    sw2_br_z60 = ((br_sw2_mat - br_sw2_mu60) / br_sw2_sd60)[rows_t, sw2_idx]
    del br_sw2_mat, br_sw2_mu60, br_sw2_sd60

    scis_br_sw2_ret = rk_br_sh30 - sw2_rlrk
    add3("d3_br_rk30_minus_sw2_retail", scis_br_sw2_ret, "Rank(Broker 30d share) minus SW2 retail lag pct rank")
    add3("d3_sw2_br_sh_minus_retail_sh", sw2_br_sh - sw2_rsh, "SW2 broker 20d share minus SW2 retail share")
    add3("d3_sw2_br_z60_minus_retail_z", sw2_br_z60 - sw2_rlz, "SW2 broker 60d Z-score minus SW2 retail lag Z-score")
    add3("d3_sw2_br_overcrowd_pen", -np.maximum(sw2_br_z60 - 1.5, 0.0) * np.maximum(sw2_rlz, 0.0), "SW2 sector broker+retail simultaneous overheat penalty")
    del sw2_br_sh, sw2_rsh, sw2_rlz

    rk_sw2_ir = cs_rank_pct(sw2_irz, trad_21); del sw2_irz
    rk_sw2_il = cs_rank_pct(sw2_ilead, trad_21); del sw2_ilead
    rk_sw2_hz = cs_rank_pct(sw2_hz60, trad_21); del sw2_hz60
    add3("d3_br_x_sw2_ir_surge", rk_br_sh30 * np.nan_to_num(rk_sw2_ir, nan=0.5), "Stock broker 30d rank x SW2 IR surge")
    add3("d3_br_x_sw2_inst_lead", rk_br_sh30 * np.nan_to_num(rk_sw2_il, nan=0.5), "Stock broker 30d rank x SW2 institutional lead Z")
    add3("d3_fc_x_sw2_inst_lead", rk_fc_sh30 * np.nan_to_num(rk_sw2_il, nan=0.5), "First-coverage 30d rank x SW2 institutional lead Z")
    add3("d3_sw2_br_z_x_flash_z", cs_rank_pct(sw2_br_z60, trad_21) * np.nan_to_num(rk_sw2_hz, nan=0.5), "SW2 broker Z60 x SW2 Flash heat Z60")
    add3("d3_tri_inst_vs_retail_gap", (0.5 * rk_br_sh30 + 0.5 * np.nan_to_num(rk_sw2_il, nan=0.5)) - np.nan_to_num(rk_xq20, nan=sw2_rlrk), "Tri-institutional lead minus retail lag")
    rk_scis_sw2 = cs_rank_pct(scis_br_sw2_ret, trad_21)
    add3("d3_br_lead_sw2_ret_x_spk", rk_scis_sw2 * st["rk_spk"], "Broker-lead vs SW2 retail x T0 volume spike")
    add3("d3_br_lead_sw2_ret_x_dd60", rk_scis_sw2 * st["rk_dd60"], "Broker-lead vs SW2 retail x dd60 oversold")
    add3("d3_br_lead_x_xq_ice_x_20cm", (0.4 + 0.6 * st["is_20_21"]) * rk_scis_sw2 * st["rk_dd60"], "20cm elastic x broker-lead vs retail-lag x dd60")
    del rk_br_sh30, rk_fc_sh30, sw2_br_z60, rk_sw2_ir, rk_sw2_il, rk_sw2_hz, scis_br_sw2_ret, rk_scis_sw2

    sweet_2_8 = ((u60 >= 2.0) & (u60 <= 8.0)).astype(np.float32)
    sweet_2_10 = ((u60 >= 2.0) & (u60 <= 10.0)).astype(np.float32)
    add3("d3_anti_crowd_gt15_pen", np.where(u60 > 15.0, -(u60 - 15.0), 0.0).astype(np.float32), "Anti-crowding penalty when >15 unique brokers in 60d")
    add3("d3_anti_crowd_le15_flag", (u60 <= 15.0).astype(np.float32), "Binary filter: <=15 unique brokers in 60d", "binary")
    add3("d3_anti_crowd_gt10_non_ov", -np.where((u60 > 10.0) & (st["dd60_21"] > -0.10), u60 - 10.0, 0.0).astype(np.float32), "Penalty for >10 brokers without deep pullback")
    add3("d3_sweet_spot_2_to_8_orgs", sweet_2_8, "Institutional sweet-spot: 2..8 unique brokers in 60d", "binary")
    add3("d3_sweet_spot_2_to_8_x_dd60", (0.2 + 0.8 * sweet_2_8) * st["rk_dd60"], "Broker sweet-spot 2..8 x dd60 oversold")
    add3("d3_sweet_spot_2_to_10_x_xq_ice", (0.2 + 0.8 * sweet_2_10) * (1.0 - np.nan_to_num(rk_xq20, nan=sw2_rlrk)), "Broker sweet-spot 2..10 x Xueqiu/SW2 retail ice-point")
    add3("d3_sweet_spot_x_prevldr", (0.2 + 0.8 * sweet_2_8) * st["prev_ldr"], "Broker sweet-spot 2..8 x prev-leader")
    del u60, sweet_2_8, sweet_2_10, rk_xq20, sw2_rlrk
    gc.collect()

    # Phase 4: Late-load tape only for Wave4 150yi + ZT + Xueqiu buzz hard mine
    r1_21 = load_raw_slice(ctx, "ret_1d", start_ev=i21_ev)
    tmv_21 = load_raw_slice(ctx, "total_mv_yi", start_ev=i21_ev)
    is_150yi_zt_xq = (tmv_21 >= 150.0) & (r1_21 >= 0.085) & (np.nan_to_num(xq_1v60, nan=0.0) >= 2.0)
    del r1_21, tmv_21, xq_1v60
    add3("d3_anti_150yi_zt_xq_mine", np.where(is_150yi_zt_xq, -1.0, 0.0).astype(np.float32), "Wave4 Hard Mine: >=150yi cap + >=8.5% surge + Xueqiu >=2x buzz penalty")
    add3("d3_clean_anti_150yi_x_prevldr", np.where(is_150yi_zt_xq, st["prev_ldr"] - 2.0, st["prev_ldr"]).astype(np.float32), "Prev-leader excluding >=150yi + ZT + Xueqiu buzz mine")

    gc.collect()
    check_mem("w2c_d3_done")
    print(f"[W2C Part1 D3] Done {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=["slice", "cache_selected"])
    ap.add_argument("--stage", default="all", choices=["all", "d1", "d2a", "d2b", "d3"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    cutoff = args.cutoff.strip() or None
    ctx = load_grid_context(cutoff=cutoff)

    if args.mode == "slice":
        base = np.load(W2C_DIR / "w2c_eval_base.npz")
        u_dates = [str(d) for d in base["union_dates"]]
        if cutoff is not None:
            u_dates = [d for d in u_dates if d <= cutoff]
        ev_idxs = np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
        out_dir = Path(args.out_dir) if args.out_dir else TMP_SLICE_DIR
    else:
        ev_idxs = None
        out_dir = Path(args.out_dir)

    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode, out_dir=out_dir, eval_ev_indices=ev_idxs,
        keep_names=keep_names, i21_ev=ctx["i21_ev"], T_ev=ctx["T_ev"],
    )

    if args.stage in ("all", "d1"):
        run_d1(ctx, collector)
    if args.stage in ("all", "d2a"):
        run_d2a(ctx, collector)
    if args.stage in ("all", "d2b"):
        run_d2b(ctx, collector)
    if args.stage in ("all", "d3"):
        run_d3(ctx, collector)

    if args.mode == "slice" and cutoff is None:
        mf_name = "_part1_manifest.json" if args.stage == "all" else f"_part1_{args.stage}_manifest.json"
        with open(W2C_DIR / mf_name, "w", encoding="utf-8") as f:
            json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
