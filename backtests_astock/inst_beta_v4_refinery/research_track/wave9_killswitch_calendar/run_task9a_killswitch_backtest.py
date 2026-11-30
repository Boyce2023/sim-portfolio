#!/usr/bin/env python3
"""
Wave 9 Task 9A: Empirical PIT Backtest of 15 Forensic Kill-Switch Rules (KS_01..KS_15)
Train window ONLY: 2016-01-01 to 2024-12-31 (t + H <= 2024-12-31).
Strict constraints:
- NO akshare, NO yfinance
- SQLite read-only mode=ro (uri=True)
- Peak RSS strictly < 2.0 GB (2-phase subprocess execution: --phase build -> engine_cache.npz -> --phase eval)
- Zero D8 sell-side target prices or ratings
"""

import argparse
import gc
import json
import os
import re
import sqlite3
import time
from datetime import datetime

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_memory_pool(pa.system_memory_pool())

OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave9_killswitch_calendar"
DATA_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data"
PRICE_DIR = f"{DATA_DIR}/cn_hk_price_db"
SW_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"
PM_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
CACHE_PATH = f"{OUT_DIR}/_tmp_engine_cache.npz"

PROC = psutil.Process(os.getpid())
PEAK_RSS_MB = 0.0


def log(msg: str):
    global PEAK_RSS_MB
    rss = PROC.memory_info().rss / 1048576.0
    if rss > PEAK_RSS_MB:
        PEAK_RSS_MB = rss
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg} (RSS={rss:.1f} MB)", flush=True)


def to_f16(arr):
    return np.clip(arr, -60000.0, 60000.0).astype(np.float16)


def phase_build():
    t0 = time.time()
    log("PHASE BUILD: Discovering dates & codes via pq.ParquetFile.iter_batches (2015-06 to 2024-12)...")
    t_lo, t_hi = pd.Timestamp("2015-06-01"), pd.Timestamp("2024-12-31")
    date_set, code_set = set(), set()
    for fname in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(f"{PRICE_DIR}/{fname}")
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker"]):
            bdf = batch.to_pandas()
            bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
            if not bdf.empty:
                date_set.update(bdf["date"].dt.strftime("%Y-%m-%d").unique().tolist())
                code_set.update(bdf["ticker"].str[:6].unique().tolist())
            del bdf, batch
    pa.default_memory_pool().release_unused()
    gc.collect()

    all_dates = sorted(date_set)
    all_codes = sorted(code_set)
    date_to_tid = {d: i for i, d in enumerate(all_dates)}
    code_to_sid = {c: i for i, c in enumerate(all_codes)}
    n_s, n_t = len(all_codes), len(all_dates)
    t_start_2016 = date_to_tid[next(d for d in all_dates if d >= "2016-01-01")]
    log(f"Discovered grid {n_s} x {n_t}")

    # PASS A: raw_open, raw_high, raw_close, amount -> amt20_ok, is_limit_up, unbuyable_open
    raw_open = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_high = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_close = np.full((n_s, n_t), np.nan, dtype=np.float32)
    amount = np.full((n_s, n_t), np.nan, dtype=np.float32)

    for fname in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(f"{PRICE_DIR}/{fname}")
        for batch in pf.iter_batches(batch_size=120_000, columns=["date", "ticker", "open", "high", "close", "amount"]):
            bdf = batch.to_pandas()
            bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
            if bdf.empty:
                del bdf, batch
                continue
            sids = bdf["ticker"].str[:6].map(code_to_sid).to_numpy(dtype=np.int32)
            tids = bdf["date"].dt.strftime("%Y-%m-%d").map(date_to_tid).to_numpy(dtype=np.int32)
            raw_open[sids, tids] = bdf["open"].to_numpy(dtype=np.float32)
            raw_high[sids, tids] = bdf["high"].to_numpy(dtype=np.float32)
            raw_close[sids, tids] = bdf["close"].to_numpy(dtype=np.float32)
            amount[sids, tids] = bdf["amount"].to_numpy(dtype=np.float32)
            del bdf, batch
        pa.default_memory_pool().release_unused()
        gc.collect()

    amt20_ok = np.zeros((n_s, n_t), dtype=bool)
    amt_zero = np.where(np.isnan(amount), 0.0, amount)
    amt_cs = np.cumsum(amt_zero, axis=1, dtype=np.float64)
    amt20_ok[:, 20:] = ((amt_cs[:, 20:] - amt_cs[:, :-20]) / 20.0 / 1e8) >= 2.0
    amt20_ok[:, 19] = (amt_cs[:, 19] / 20.0 / 1e8) >= 2.0
    del amt_zero, amt_cs, amount

    is_limit_up = np.zeros((n_s, n_t), dtype=bool)
    unbuyable_open = np.zeros((n_s, n_t), dtype=bool)
    is_20cm = np.array([c.startswith(("30", "68")) for c in all_codes], dtype=bool)[:, None]
    thr = np.where(is_20cm, 1.195, 1.095)
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(1, n_t):
            pc = raw_close[:, t - 1]
            valid_pc = pc > 0
            is_limit_up[:, t] = valid_pc & (raw_close[:, t] >= pc * thr[:, 0])
            unbuyable_open[:, t] = valid_pc & (raw_open[:, t] >= raw_high[:, t] * 0.999) & (raw_open[:, t] >= pc * thr[:, 0])
    del raw_open, raw_high, raw_close, is_20cm, thr
    gc.collect()
    log("Pass A complete")

    # PASS B: adj_open, adj_close
    adj_open = np.full((n_s, n_t), np.nan, dtype=np.float32)
    adj_close = np.full((n_s, n_t), np.nan, dtype=np.float32)
    for fname in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(f"{PRICE_DIR}/{fname}")
        for batch in pf.iter_batches(batch_size=120_000, columns=["date", "ticker", "open", "close", "adj_close"]):
            bdf = batch.to_pandas()
            bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
            if bdf.empty:
                del bdf, batch
                continue
            sids = bdf["ticker"].str[:6].map(code_to_sid).to_numpy(dtype=np.int32)
            tids = bdf["date"].dt.strftime("%Y-%m-%d").map(date_to_tid).to_numpy(dtype=np.int32)
            c_arr = bdf["close"].to_numpy(dtype=np.float32)
            ac_arr = bdf["adj_close"].to_numpy(dtype=np.float32)
            o_arr = bdf["open"].to_numpy(dtype=np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                ao_arr = np.where(c_arr > 0, o_arr * (ac_arr / c_arr), np.nan).astype(np.float32)
            adj_open[sids, tids] = ao_arr
            adj_close[sids, tids] = ac_arr
            del bdf, batch
        pa.default_memory_pool().release_unused()
        gc.collect()
    log("Pass B complete")

    valid_px = ~np.isnan(adj_close)
    first_tid = np.argmax(valid_px, axis=1).astype(np.int16)
    first_tid[~valid_px.any(axis=1)] = n_t

    prior_ret120 = np.full((n_s, n_t), np.nan, dtype=np.float16)
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(120, n_t):
            prior_ret120[:, t] = to_f16(adj_close[:, t] / adj_close[:, t - 120] - 1.0)

    ma20_below = np.zeros((n_s, n_t), dtype=bool)
    ac_zero = np.where(np.isnan(adj_close), 0.0, adj_close)
    cnt_valid = np.cumsum(valid_px.astype(np.int32), axis=1)
    ac_cs = np.cumsum(ac_zero, axis=1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(20, n_t):
            cw = cnt_valid[:, t] - cnt_valid[:, t - 20]
            sw = ac_cs[:, t] - ac_cs[:, t - 20]
            mv = np.where(cw >= 15, sw / np.maximum(cw, 1), np.nan)
            ma20_below[:, t] = adj_close[:, t] < mv
    del ac_zero, cnt_valid, ac_cs, valid_px
    gc.collect()

    fwd60_ret = np.full((n_s, n_t), np.nan, dtype=np.float32)
    fwd120_ret = np.full((n_s, n_t), np.nan, dtype=np.float16)
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(n_t - 61):
            ep = adj_open[:, t + 1]
            xp = adj_close[:, t + 61]
            vt = (ep > 0) & (xp > 0) & (~unbuyable_open[:, t + 1])
            fwd60_ret[:, t] = np.where(vt, xp / ep - 1.0, np.nan)
            if t < n_t - 121:
                x120 = adj_close[:, t + 121]
                v120 = (ep > 0) & (x120 > 0) & (~unbuyable_open[:, t + 1])
                fwd120_ret[:, t] = to_f16(np.where(v120, x120 / ep - 1.0, np.nan))

    grid_t_all = np.arange(t_start_2016, n_t - 21, 20, dtype=np.int32)
    winner_grid = np.zeros((n_s, len(grid_t_all)), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for gi, t in enumerate(grid_t_all):
            hi_t = min(n_t, t + 121)
            sub_px = adj_close[:, t + 1:hi_t]
            has_px = ~np.all(np.isnan(sub_px), axis=1)
            mx = np.zeros(n_s, dtype=np.float32)
            if has_px.any():
                mx[has_px] = np.nanmax(sub_px[has_px], axis=1)
            ep = adj_open[:, t + 1]
            v = has_px & (ep > 0) & (mx > 0) & (~unbuyable_open[:, t + 1])
            winner_grid[:, gi] = v & ((mx / np.where(v, ep, 1.0) - 1.0) >= 0.80)

    del adj_open, adj_close, unbuyable_open
    gc.collect()
    log("Computed forward returns & freed price matrices")

    # PASS C: Stream valuation_isst
    is_st = np.full((n_s, n_t), -1, dtype=np.int8)
    pe_pit = np.full((n_s, n_t), np.nan, dtype=np.float16)
    pb_pit = np.full((n_s, n_t), np.nan, dtype=np.float16)
    float_ratio = np.full((n_s, n_t), np.nan, dtype=np.float16)
    total_mv_yi = np.full((n_s, n_t), np.nan, dtype=np.float16)

    pf_val = pq.ParquetFile(f"{DATA_DIR}/a_valuation_isst_pit_2015_2026.parquet")
    val_cols = ["date", "code", "isST", "peTTM_pit", "pbMRQ_pit", "float_mv_yi", "total_mv_yi"]
    for batch in pf_val.iter_batches(batch_size=50_000, columns=val_cols):
        bdf = batch.to_pandas()
        bdf = bdf[(bdf["date"] >= "2016-01-01") & (bdf["date"] <= "2024-12-31")]
        if bdf.empty:
            del bdf, batch
            continue
        bs = bdf["code"].map(code_to_sid)
        bt = bdf["date"].map(date_to_tid)
        m = bs.notna() & bt.notna()
        if m.any():
            bs_a = bs[m].to_numpy(dtype=np.int32)
            bt_a = bt[m].to_numpy(dtype=np.int32)
            sub = bdf[m]
            is_st[bs_a, bt_a] = sub["isST"].fillna(0).to_numpy(dtype=np.int8)
            pe_pit[bs_a, bt_a] = to_f16(sub["peTTM_pit"].to_numpy(dtype=np.float32))
            pb_pit[bs_a, bt_a] = to_f16(sub["pbMRQ_pit"].to_numpy(dtype=np.float32))
            tmv = sub["total_mv_yi"].to_numpy(dtype=np.float32)
            fmv = sub["float_mv_yi"].to_numpy(dtype=np.float32)
            total_mv_yi[bs_a, bt_a] = to_f16(tmv)
            with np.errstate(divide="ignore", invalid="ignore"):
                float_ratio[bs_a, bt_a] = to_f16(np.where(tmv > 0, fmv / tmv, np.nan))
        del bdf, batch
    pa.default_memory_pool().release_unused()
    gc.collect()
    log("Streamed valuation & isST onto grid")

    inst_mask = (is_st == 0) & amt20_ok & (~np.isnan(fwd60_ret))
    inst_mask[:, :t_start_2016] = False
    del is_st, amt20_ok
    gc.collect()

    ew60 = np.full(n_t, np.nan, dtype=np.float32)
    for t in range(t_start_2016, n_t - 61):
        m = inst_mask[:, t]
        if m.sum() >= 20:
            ew60[t] = np.nanmean(fwd60_ret[m, t])

    ew120 = np.full(n_t, np.nan, dtype=np.float32)
    for t in range(t_start_2016, n_t - 121):
        m = inst_mask[:, t] & (~np.isnan(fwd120_ret[:, t]))
        if m.sum() >= 20:
            ew120[t] = np.nanmean(fwd120_ret[m, t].astype(np.float32))

    winner_grid &= inst_mask[:, grid_t_all]

    np.savez(
        CACHE_PATH,
        all_dates=np.array(all_dates),
        all_codes=np.array(all_codes),
        t_start_2016=np.int32(t_start_2016),
        grid_t_all=grid_t_all,
        winner_grid=winner_grid,
        ma20_below=ma20_below,
        prior_ret120=prior_ret120,
        is_limit_up=is_limit_up,
        pe_pit=pe_pit,
        pb_pit=pb_pit,
        float_ratio=float_ratio,
        total_mv_yi=total_mv_yi,
        first_tid=first_tid,
        fwd60_ret=fwd60_ret,
        ew60=ew60,
        fwd120_ret=fwd120_ret,
        ew120=ew120,
        inst_mask=inst_mask,
    )
    log(f"PHASE BUILD DONE -> {CACHE_PATH}. Peak RSS={PEAK_RSS_MB:.1f} MB, Elapsed={time.time()-t0:.1f}s")


def build_sw_mapping():
    sw = pd.read_parquet(SW_PATH)
    sw_true = sw[sw["is_sw2021"] == True].copy()
    p2_map = {}
    for p2, grp in sw_true.groupby(sw_true["industry_code"].astype(str).str[:2]):
        p2_map[p2] = grp["sw1"].mode().iloc[0]
    p2_map.update({
        "21": "煤炭",
        "25": "建筑材料",
        "26": "机械设备",
        "31": "汽车",
        "32": "通信",
        "44": "非银金融",
        "47": "计算机",
    })
    sw["sw1_causal"] = sw["sw1"]
    mask_null = sw["sw1_causal"].isna()
    sw.loc[mask_null, "sw1_causal"] = sw.loc[mask_null, "industry_code"].astype(str).str[:2].map(p2_map)
    sw["start_date"] = sw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw["end_date"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_dict = {}
    for code, s, e, s1 in zip(sw["code"], sw["start_date"], sw["end_date"], sw["sw1_causal"]):
        if isinstance(s1, str):
            sw_dict.setdefault(str(code).zfill(6), []).append((s, e, s1))
    for k in sw_dict:
        sw_dict[k].sort()
    return sw_dict


def build_statements_pit(code_to_sid):
    cols = [
        "code", "report_date", "NOTICE_DATE", "ORG_TYPE",
        "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_PARENT_EQUITY", "MONETARYFUNDS",
        "INVENTORY", "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "contract_liab_eff", "GOODWILL",
        "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST",
        "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE",
    ]
    df = pd.read_parquet(f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet", columns=cols)
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["report_date"] = df["report_date"].astype(str).str[:10]
    df["NOTICE_DATE"] = df["NOTICE_DATE"].astype(str).str[:10]
    df = df[(df["NOTICE_DATE"] <= "2024-12-31") & (df["code"].isin(code_to_sid))].copy()
    df = df.sort_values(["code", "report_date", "NOTICE_DATE"]).drop_duplicates(["code", "report_date"], keep="first")

    df["ryear"] = df["report_date"].str[:4].astype(int)
    df["q_num"] = df["report_date"].str[5:10].map({"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4})
    df = df[df["q_num"].notna()].copy()
    df["q_num"] = df["q_num"].astype(int)
    df["q_idx"] = df["ryear"] * 4 + df["q_num"]

    df["rev_ytd"] = df["OPERATE_INCOME"].fillna(df["TOTAL_OPERATE_INCOME"])
    df["cost_ytd"] = df["OPERATE_COST"]
    df["np_ytd"] = df["PARENT_NETPROFIT"]
    df["deduct_np_ytd"] = df["DEDUCT_PARENT_NETPROFIT"]
    df["ocf_ytd"] = df["NETCASH_OPERATE"]
    df["cl_eff"] = df["contract_liab_eff"].fillna(df["CONTRACT_LIAB"].fillna(0.0) + df["ADVANCE_RECEIVABLES"].fillna(0.0))

    df = df.sort_values(["code", "q_idx"]).reset_index(drop=True)
    g = df.groupby("code", sort=False)

    same_fy_consec = (df["q_num"] > 1) & (g["ryear"].shift(1) == df["ryear"]) & (g["q_idx"].shift(1) == df["q_idx"] - 1)
    for col in ["rev", "cost", "np", "deduct_np", "ocf"]:
        ytd_col = f"{col}_ytd"
        df[f"{col}_q"] = np.where(df["q_num"] == 1, df[ytd_col], np.where(same_fy_consec, df[ytd_col] - g[ytd_col].shift(1), np.nan)).astype(np.float64)

    consec_4 = (df["q_idx"] - g["q_idx"].shift(3)) == 3
    for col in ["rev", "np", "deduct_np", "ocf"]:
        s4 = df[f"{col}_q"] + g[f"{col}_q"].shift(1) + g[f"{col}_q"].shift(2) + g[f"{col}_q"].shift(3)
        df[f"{col}_ttm"] = np.where(consec_4, s4, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        df["gm_q"] = np.where(df["rev_q"] > 0, (df["rev_q"] - df["cost_q"]) / df["rev_q"], np.nan)
        consec_1 = (df["q_idx"] - g["q_idx"].shift(1)) == 1
        consec_4y = (df["q_idx"] - g["q_idx"].shift(4)) == 4

        df["gm_q_prev"] = np.where(consec_1, g["gm_q"].shift(1), np.nan)
        df["gm_q_chg_qoq"] = df["gm_q"] - df["gm_q_prev"]
        df["gm_q_chg_yoy"] = df["gm_q"] - np.where(consec_4y, g["gm_q"].shift(4), np.nan)

        rev_p4 = g["rev_q"].shift(4)
        df["rev_q_yoy"] = np.where(consec_4y & (rev_p4 > 0), df["rev_q"] / rev_p4 - 1.0, np.nan)
        df["np_q_prev4"] = np.where(consec_4y, g["np_q"].shift(4), np.nan)
        df["deduct_np_q_prev4"] = np.where(consec_4y, g["deduct_np_q"].shift(4), np.nan)
        df["np_q_yoy"] = np.where(consec_4y & (df["np_q_prev4"].abs() > 1e-6), (df["np_q"] - df["np_q_prev4"]) / df["np_q_prev4"].abs(), np.nan)
        df["deduct_np_q_yoy"] = np.where(consec_4y & (df["deduct_np_q_prev4"].abs() > 1e-6), (df["deduct_np_q"] - df["deduct_np_q_prev4"]) / df["deduct_np_q_prev4"].abs(), np.nan)

        df["deduct_np_q_prev1"] = np.where(consec_1, g["deduct_np_q"].shift(1), np.nan)
        df["deduct_np_q_qoq"] = np.where(consec_1 & (df["deduct_np_q_prev1"] > 0), df["deduct_np_q"] / df["deduct_np_q_prev1"] - 1.0, np.nan)
        df["np_abs_roll4_lag4"] = (g["np_q"].shift(5).abs() + g["np_q"].shift(6).abs() + g["np_q"].shift(7).abs() + g["np_q"].shift(8).abs()) / 4.0

        inv_p4 = np.where(consec_4y, g["INVENTORY"].shift(4), np.nan)
        df["inv_yoy"] = np.where(inv_p4 > 0, df["INVENTORY"] / inv_p4 - 1.0, np.nan)

        cl_p1 = np.where(consec_1, g["cl_eff"].shift(1), np.nan)
        cl_p4 = np.where(consec_4y, g["cl_eff"].shift(4), np.nan)
        rev_q_p1 = np.where(consec_1, g["rev_q"].shift(1), np.nan)
        df["cl_qoq"] = np.where(cl_p1 > 0, df["cl_eff"] / cl_p1 - 1.0, np.nan)
        df["cl_yoy"] = np.where(cl_p4 > 0, df["cl_eff"] / cl_p4 - 1.0, np.nan)
        df["cl_to_rev_prev1"] = np.where(rev_q_p1 > 0, cl_p1 / rev_q_p1, np.nan)

        df["ocf_q_prev1"] = np.where(consec_1, g["ocf_q"].shift(1), np.nan)
        df["ocf_to_ni_ttm"] = np.where(df["np_ttm"] > 0, df["ocf_ttm"] / df["np_ttm"], np.nan)

        df["gw_to_eq"] = np.where(df["TOTAL_PARENT_EQUITY"] > 0, df["GOODWILL"].fillna(0.0) / df["TOTAL_PARENT_EQUITY"], np.nan)
        df["debt_to_assets"] = np.where(df["TOTAL_ASSETS"] > 0, df["TOTAL_LIABILITIES"] / df["TOTAL_ASSETS"], np.nan)
        df["cash_to_assets"] = np.where(df["TOTAL_ASSETS"] > 0, df["MONETARYFUNDS"].fillna(0.0) / df["TOTAL_ASSETS"], np.nan)
        df["cash_to_liab"] = np.where(df["TOTAL_LIABILITIES"] > 0, df["MONETARYFUNDS"].fillna(0.0) / df["TOTAL_LIABILITIES"], np.nan)

    df = df.sort_values(["code", "NOTICE_DATE", "report_date"]).reset_index(drop=True)
    log(f"Three-statements PIT ready: {len(df)} rows")
    return df


def build_preannounce_pit(code_to_sid):
    cols = ["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"]
    df = pd.read_parquet(f"{DATA_DIR}/a_earnings_preannounce_pit_2015_2026.parquet", columns=cols)
    df = df[df["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
    df["code"] = df["SECURITY_CODE"].astype(str).str.zfill(6)
    df["NOTICE_DATE"] = df["NOTICE_DATE"].astype(str).str[:10]
    df["REPORT_DATE"] = df["REPORT_DATE"].astype(str).str[:10]
    df = df[(df["NOTICE_DATE"] <= "2024-12-31") & (df["code"].isin(code_to_sid))].copy()
    df = df.sort_values(["code", "NOTICE_DATE", "REPORT_DATE"]).drop_duplicates(["code", "REPORT_DATE"], keep="last")
    df["amp_mid"] = df[["ADD_AMP_LOWER", "ADD_AMP_UPPER"]].mean(axis=1) / 100.0
    return df[["code", "REPORT_DATE", "NOTICE_DATE", "PREDICT_TYPE", "amp_mid"]].reset_index(drop=True)


def build_notices_pit(all_dates, code_to_sid):
    con = sqlite3.connect(f"file:{DATA_DIR}/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    cn = pd.read_sql_query(
        "SELECT sec_code, title, ann_type, pub_datetime_cst, trade_date_avail FROM notices WHERE trade_date_avail <= '2024-12-31'",
        con,
    )
    con.close()
    cn["code"] = cn["sec_code"].astype(str).str.zfill(6)
    cn["avail_date"] = cn["trade_date_avail"].astype(str).str[:10]

    reg = pd.read_parquet(f"{DATA_DIR}/pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst", "title"])
    reg["code"] = reg["sec_code"].astype(str).str.zfill(6)
    reg["pub_datetime_cst"] = reg["pub_datetime_cst"].astype(str)
    reg = reg[reg["pub_datetime_cst"] <= "2024-12-31 23:59:59"].copy()
    dates_arr = np.array(all_dates)
    pub_d = reg["pub_datetime_cst"].str[:10].to_numpy()
    pub_t = reg["pub_datetime_cst"].str[11:19].to_numpy()
    idx = np.searchsorted(dates_arr, pub_d, side="left")
    after_close = (pub_t > "15:00:00") & (idx < len(dates_arr)) & (dates_arr[np.minimum(idx, len(dates_arr)-1)] == pub_d)
    idx = idx + after_close.astype(np.int32)
    valid = idx < len(dates_arr)
    reg = reg[valid].copy()
    reg["avail_date"] = dates_arr[idx[valid]]
    reg["ann_type"] = ""

    merged = pd.concat([
        cn[["code", "avail_date", "title", "ann_type"]],
        reg[["code", "avail_date", "title", "ann_type"]],
    ], ignore_index=True)
    merged = merged[(merged["avail_date"] >= "2021-01-01") & (merged["avail_date"] <= "2024-12-31") & (merged["code"].isin(code_to_sid))].copy()
    merged = merged.drop_duplicates(["code", "avail_date", "title"], keep="first").sort_values(["code", "avail_date"]).reset_index(drop=True)
    log(f"Merged 2021-2024 PIT notices: {len(merged):,} rows")
    return merged


def build_pm_and_xueqiu_pit(all_dates, code_to_sid):
    pm = pd.read_parquet(PM_PATH)
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"] <= "2024-12-31")].copy()
    pm["code"] = pm["stock_code"].astype(str).str.zfill(6)
    pm = pm[pm["code"].isin(code_to_sid)].sort_values(["code", "pit_avail_date"]).reset_index(drop=True)
    pm["prev_n_hold"] = pm.groupby("code")["n_top_pm_hold"].shift(1)

    con = sqlite3.connect(f"file:{DATA_DIR}/xueqiu_guba_5y_pit.db?mode=ro", uri=True)
    xq = pd.read_sql_query(
        "SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2016-01-01' AND created_time_str <= '2024-12-31 15:00:00'",
        con,
    )
    con.close()
    xq["code"] = xq["symbol"].astype(str).str.zfill(6)
    xq = xq[xq["code"].isin(code_to_sid)].copy()
    dates_arr = np.array(all_dates)
    pd_arr = xq["created_time_str"].str[:10].to_numpy()
    pt_arr = xq["created_time_str"].str[11:19].to_numpy()
    idx = np.searchsorted(dates_arr, pd_arr, side="left")
    after = (pt_arr > "15:00:00") & (idx < len(dates_arr)) & (dates_arr[np.minimum(idx, len(dates_arr)-1)] == pd_arr)
    idx = idx + after.astype(np.int32)
    valid = idx < len(dates_arr)
    xq_sids = xq.loc[valid, "code"].map(code_to_sid).to_numpy(dtype=np.int32)
    xq_tids = idx[valid].astype(np.int32)
    log(f"Loaded PM rows={len(pm):,}, Xueqiu valid PIT posts={len(xq_sids):,}")
    return pm, xq_sids, xq_tids


def compute_baseline(eng, start_tid):
    inst = eng["inst_mask"]
    f60 = eng["fwd60_ret"]
    ew60 = eng["ew60"]
    base_sub = inst[:, start_tid:]
    base_crash = float((f60[:, start_tid:][base_sub] <= -0.20).mean())
    base_exew = float(np.nanmean((f60[:, start_tid:] - ew60[None, start_tid:])[base_sub]))
    return base_crash, base_exew


def evaluate_rule(mask_2d, eng, start_tid, base_cache, cooldown=20):
    inst = eng["inst_mask"]
    f60 = eng["fwd60_ret"]
    ew60 = eng["ew60"]
    grid_t_all = eng["grid_t_all"]
    win_grid = eng["winner_grid"]

    if start_tid not in base_cache:
        base_cache[start_tid] = compute_baseline(eng, start_tid)
    base_crash, base_exew = base_cache[start_tid]

    trig = mask_2d & inst
    trig[:, :start_tid] = False
    trig_sids, trig_tids = np.where(trig)
    del trig
    order = np.lexsort((trig_tids, trig_sids))
    trig_sids = trig_sids[order]
    trig_tids = trig_tids[order]

    sel_s, sel_t = [], []
    last_s, last_t = -1, -999
    for s, t in zip(trig_sids, trig_tids):
        if s != last_s or (t - last_t) >= cooldown:
            sel_s.append(s)
            sel_t.append(t)
            last_s, last_t = s, t
    sel_s = np.array(sel_s, dtype=np.int32)
    sel_t = np.array(sel_t, dtype=np.int32)

    n = len(sel_s)
    if n > 0:
        vals_raw = f60[sel_s, sel_t]
        vals_ex = vals_raw - ew60[sel_t]
        mean_ex = float(np.nanmean(vals_ex))
        med_ex = float(np.nanmedian(vals_ex))
        crash_rate = float(np.mean(vals_raw <= -0.20))
        crash_lift = crash_rate / base_crash if base_crash > 0 else 0.0
    else:
        mean_ex = med_ex = crash_rate = crash_lift = 0.0

    g_mask = grid_t_all >= start_tid
    g_tids = grid_t_all[g_mask]
    w_sub = win_grid[:, g_mask]
    m_sub = mask_2d[:, g_tids]
    n_win_obs = int(w_sub.sum())
    n_win_killed = int((w_sub & m_sub).sum())
    false_kill_rate = (n_win_killed / n_win_obs) if n_win_obs > 0 else 0.0

    return {
        "n_triggers": int(n),
        "fwd60_exew_mean": round(mean_ex * 100, 2),
        "fwd60_exew_median": round(med_ex * 100, 2),
        "left_tail_crash_rate": round(crash_rate * 100, 2),
        "baseline_crash_rate": round(base_crash * 100, 2),
        "crash_lift": round(crash_lift, 3),
        "winner_false_kill_rate": round(false_kill_rate * 100, 2),
        "winner_obs_total": n_win_obs,
        "winner_obs_killed": n_win_killed,
        "baseline_exew_mean": round(base_exew * 100, 2),
    }


def phase_eval():
    t0 = time.time()
    log("PHASE EVAL: Loading compact engine cache...")
    npz = np.load(CACHE_PATH, allow_pickle=False)
    all_dates = npz["all_dates"].tolist()
    all_codes = npz["all_codes"].tolist()
    eng = {k: npz[k] for k in npz.files if k not in ("all_dates", "all_codes")}
    eng["all_dates"] = all_dates
    eng["all_codes"] = all_codes
    eng["t_start_2016"] = int(eng["t_start_2016"])
    date_to_tid = {d: i for i, d in enumerate(all_dates)}
    code_to_sid = {c: i for i, c in enumerate(all_codes)}
    eng["date_to_tid"] = date_to_tid
    eng["code_to_sid"] = code_to_sid
    n_s, n_t = eng["inst_mask"].shape
    dates_arr = np.array(all_dates)
    log(
        f"Loaded cache {n_s} x {n_t}: inst_obs={int(eng['inst_mask'].sum()):,}, "
        f"winner_obs={int(eng['winner_grid'].sum()):,}"
    )

    sw_dict = build_sw_mapping()
    stmts = build_statements_pit(code_to_sid)
    pre = build_preannounce_pit(code_to_sid)

    sw_names = sorted({s1 for ivs in sw_dict.values() for _, _, s1 in ivs} | {"UNKNOWN"})
    sw_to_id = {name: i for i, name in enumerate(sw_names)}
    sw_grid = np.full((n_s, n_t), sw_to_id["UNKNOWN"], dtype=np.int8)
    for code, ivs in sw_dict.items():
        sid = code_to_sid.get(code)
        if sid is None:
            continue
        for s_dt, e_dt, s1 in ivs:
            i0 = int(np.searchsorted(dates_arr, s_dt, side="left"))
            i1 = int(np.searchsorted(dates_arr, e_dt, side="right"))
            if i1 > i0:
                sw_grid[sid, i0:i1] = sw_to_id[s1]
    del sw_dict

    def sw_in(sector_set):
        ids = [sw_to_id[s] for s in sector_set if s in sw_to_id]
        return np.isin(sw_grid, ids)

    st_codes = stmts["code"].to_numpy()
    st_nd = stmts["NOTICE_DATE"].to_numpy()
    avail_tids_all = np.searchsorted(dates_arr, st_nd, side="right").astype(np.int32)
    code_changes = np.where(st_codes[1:] != st_codes[:-1])[0] + 1
    starts = np.concatenate(([0], code_changes))
    ends = np.concatenate((code_changes, [len(st_codes)]))

    gm_qoq_grid = np.full((n_s, n_t), np.nan, dtype=np.float16)
    rev_yoy_grid = np.full((n_s, n_t), np.nan, dtype=np.float16)
    ocf_ni_grid = np.full((n_s, n_t), np.nan, dtype=np.float16)
    debt_a_grid = np.full((n_s, n_t), np.nan, dtype=np.float16)

    st_gm_qoq = to_f16(stmts["gm_q_chg_qoq"].to_numpy())
    st_rev_yoy = to_f16(stmts["rev_q_yoy"].to_numpy())
    st_ocf_ni = to_f16(stmts["ocf_to_ni_ttm"].to_numpy())
    st_debt_a = to_f16(stmts["debt_to_assets"].to_numpy())

    for s_i, e_i in zip(starts, ends):
        sid = code_to_sid[st_codes[s_i]]
        for idx in range(s_i, e_i):
            t0_id = avail_tids_all[idx]
            if t0_id >= n_t:
                continue
            t1_id = avail_tids_all[idx + 1] if (idx + 1 < e_i) else n_t
            if t1_id <= t0_id:
                continue
            gm_qoq_grid[sid, t0_id:t1_id] = st_gm_qoq[idx]
            rev_yoy_grid[sid, t0_id:t1_id] = st_rev_yoy[idx]
            ocf_ni_grid[sid, t0_id:t1_id] = st_ocf_ni[idx]
            debt_a_grid[sid, t0_id:t1_id] = st_debt_a[idx]

    results = {}
    base_cache = {}
    t_start_2016 = eng["t_start_2016"]
    t_start_2021 = date_to_tid[next(d for d in all_dates if d >= "2021-01-01")]

    def record_rule(rid, cov_dt, st_tid, m_raw, m_cln):
        st_raw = evaluate_rule(m_raw, eng, st_tid, base_cache, cooldown=20)
        st_cln = evaluate_rule(m_cln, eng, st_tid, base_cache, cooldown=20)
        results[rid] = {"coverage_start_date": cov_dt, "before_exemption": st_raw, "after_exemption": st_cln}
        log(
            f"{rid} [{cov_dt}..2024] | "
            f"RAW(n={st_raw['n_triggers']:5d}, med={st_raw['fwd60_exew_median']:+5.2f}%, mean={st_raw['fwd60_exew_mean']:+5.2f}%, crash={st_raw['left_tail_crash_rate']:5.2f}% [{st_raw['crash_lift']:.2f}x], wk={st_raw['winner_false_kill_rate']:5.2f}%) -> "
            f"CLEAN(n={st_cln['n_triggers']:5d}, med={st_cln['fwd60_exew_median']:+5.2f}%, mean={st_cln['fwd60_exew_mean']:+5.2f}%, crash={st_cln['left_tail_crash_rate']:5.2f}% [{st_cln['crash_lift']:.2f}x], wk={st_cln['winner_false_kill_rate']:5.2f}%)"
        )

    def project_stmt_bool(cond_raw_vec, cond_cln_vec):
        m_raw = np.zeros((n_s, n_t), dtype=bool)
        m_cln = np.zeros((n_s, n_t), dtype=bool)
        for s_i, e_i in zip(starts, ends):
            sid = code_to_sid[st_codes[s_i]]
            for idx in range(s_i, e_i):
                t0_id = avail_tids_all[idx]
                if t0_id >= n_t:
                    continue
                t1_id = avail_tids_all[idx + 1] if (idx + 1 < e_i) else n_t
                if t1_id <= t0_id:
                    continue
                if cond_raw_vec[idx]:
                    m_raw[sid, t0_id:t1_id] = True
                if cond_cln_vec[idx]:
                    m_cln[sid, t0_id:t1_id] = True
        return m_raw, m_cln

    log("=== EVALUATING FINANCIAL RULES KS_01..KS_08 ===")
    org_gen = (stmts["ORG_TYPE"] == "通用").to_numpy()

    # KS_01: Single-quarter GM cliff
    c_raw = (stmts["gm_q_chg_qoq"] <= -0.05) & (stmts["gm_q_chg_yoy"] <= -0.03)
    c_cln = (
        (stmts["gm_q_chg_qoq"] <= -0.06) & (stmts["gm_q_chg_yoy"] <= -0.03)
        & org_gen & (stmts["gm_q_prev"] > 0.0) & (stmts["gm_q"] > -0.50)
        & (~((stmts["deduct_np_q"] > 0) & (stmts["deduct_np_q_prev1"] < 0)))
    )
    m_raw, m_cln = project_stmt_bool(c_raw.to_numpy(), c_cln.to_numpy())
    m_cln &= ~sw_in({"银行", "非银金融", "房地产", "建筑装饰"})
    record_rule("KS_01", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln; gc.collect()

    # KS_02: Low-base fake-boom illusion
    low_base = (
        (stmts["np_q_prev4"] <= 0)
        | (stmts["deduct_np_q_prev4"] <= 0)
        | (stmts["np_q_prev4"].abs() < 0.15 * stmts["np_abs_roll4_lag4"])
    )
    c_raw = (stmts["np_q_yoy"] >= 2.0) & low_base & (stmts["deduct_np_q_qoq"] < -0.25)
    c_cln = c_raw & (stmts["gm_q_chg_qoq"] < -0.04) & (stmts["q_num"] != 1)
    m_raw, m_cln = project_stmt_bool(c_raw.to_numpy(), c_cln.to_numpy())
    pre_pos = pre[pre["amp_mid"] >= 2.0]
    pre_tids = np.searchsorted(dates_arr, pre_pos["NOTICE_DATE"].to_numpy(), side="right")
    for code, tid in zip(pre_pos["code"], pre_tids):
        if tid < n_t:
            m_raw[code_to_sid[code], tid:min(n_t, tid + 40)] = True
    m_cln &= (~sw_in({"银行", "非银金融", "农林牧渔"})) & (eng["prior_ret120"] >= 0.0)
    record_rule("KS_02", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln, pre, pre_pos; gc.collect()

    # KS_03: Dead-inventory surge + cash burn
    c_raw = (stmts["inv_yoy"] > 0.35) & ((stmts["inv_yoy"] - stmts["rev_q_yoy"]) > 0.20) & ((stmts["ocf_to_ni_ttm"] < 0.35) | (stmts["ocf_ttm"] < 0))
    c_cln = c_raw & (stmts["gm_q_chg_qoq"] < -0.015)
    m_raw, m_cln = project_stmt_bool(c_raw.to_numpy(), c_cln.to_numpy())
    m_cln &= ~sw_in({"房地产", "建筑装饰", "国防军工", "银行", "非银金融"})
    record_rule("KS_03", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln
    c_good = (stmts["inv_yoy"] > 0.15) & (stmts["rev_q_yoy"] >= stmts["inv_yoy"] - 0.05) & (stmts["gm_q_chg_qoq"] >= 0.0) & (stmts["ocf_to_ni_ttm"] >= 0.60)
    _, m_good = project_stmt_bool(c_good.to_numpy(), c_good.to_numpy())
    m_good &= ~sw_in({"房地产", "建筑装饰", "国防军工", "银行", "非银金融"})
    st_good = evaluate_rule(m_good, eng, t_start_2016, base_cache, cooldown=20)
    log(f"KS_03_ACTIVE_RESTOCK_CTRL: n={st_good['n_triggers']}, med={st_good['fwd60_exew_median']:+.2f}%, mean={st_good['fwd60_exew_mean']:+.2f}%, crash={st_good['left_tail_crash_rate']:.2f}% ({st_good['crash_lift']:.2f}x)")
    del m_good; gc.collect()

    # KS_04: Severe cash-flow bleeding
    c_raw = (stmts["ocf_q"] < 0) & (stmts["ocf_q_prev1"] < 0) & (stmts["ocf_ytd"] < 0) & (stmts["np_ttm"] > 0)
    c_cln = c_raw & org_gen & (stmts["ocf_ttm"] < 0)
    m_raw, m_cln = project_stmt_bool(c_raw.to_numpy(), c_cln.to_numpy())
    m_cln &= ~sw_in({"银行", "非银金融", "建筑装饰", "房地产", "国防军工"})
    record_rule("KS_04", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln; gc.collect()

    # KS_05: Contract liabilities collapse
    c_raw = (stmts["cl_qoq"] <= -0.35) & (stmts["cl_yoy"] <= -0.15)
    healthy_conv = (stmts["rev_q_yoy"] >= 0.30) & (stmts["gm_q_chg_qoq"] >= 0.0)
    c_cln = c_raw & (stmts["cl_to_rev_prev1"] >= 0.02) & (~healthy_conv)
    m_raw, m_cln = project_stmt_bool(c_raw.to_numpy(), c_cln.to_numpy())
    m_cln &= ~sw_in({"银行", "非银金融", "美容护理", "纺织服饰", "商贸零售", "社会服务", "交通运输", "公用事业", "石油石化", "钢铁", "煤炭", "有色金属", "农林牧渔"})
    record_rule("KS_05", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln; gc.collect()

    # KS_06: Non-recurring profit illusion
    c_raw = (stmts["np_ttm"] > 0) & ((stmts["deduct_np_ttm"] <= 0) | ((stmts["deduct_np_ttm"] / stmts["np_ttm"]) < 0.40))
    sq_turning = (stmts["deduct_np_q"] > 0) & (stmts["deduct_np_q_qoq"] > 0.25)
    c_cln = (stmts["np_ttm"] > 0) & ((stmts["deduct_np_ttm"] <= 0) | ((stmts["deduct_np_ttm"] / stmts["np_ttm"]) < 0.30)) & (stmts["ocf_to_ni_ttm"] < 0.80) & org_gen & (~sq_turning)
    m_raw, m_cln = project_stmt_bool(c_raw.to_numpy(), c_cln.to_numpy())
    m_cln &= ~(sw_in({"银行", "非银金融"}) | (sw_in({"公用事业", "交通运输", "环保"}) & (ocf_ni_grid >= 1.0)))
    record_rule("KS_06", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln; gc.collect()

    # KS_08: Debt/liquidity solvency stress
    c_raw = (stmts["debt_to_assets"] >= 0.75)
    c_cln = c_raw & org_gen & (stmts["cash_to_assets"] < 0.08) & ((stmts["ocf_ttm"] < 0) | (stmts["cash_to_liab"] < 0.12))
    m_raw, m_cln = project_stmt_bool(c_raw.to_numpy(), c_cln.to_numpy())
    m_cln &= ~sw_in({"银行", "非银金融", "公用事业", "建筑装饰", "交通运输", "房地产"})
    record_rule("KS_08", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln; gc.collect()

    # Extract KS_07 & KS_14 statement masks and FREE stmts before loading notices
    c_07_raw = (stmts["gw_to_eq"] >= 0.30).to_numpy()
    c_07_cln = c_07_raw & (stmts["deduct_np_q_yoy"] <= -0.25).to_numpy()
    m_07_raw, m_07_cln = project_stmt_bool(c_07_raw, c_07_cln)

    c_14_yoy = (stmts["rev_q_yoy"] > 0.50) | (stmts["np_q_yoy"] > 0.50)
    c_14_ex = (stmts["gm_q_chg_yoy"] > 0.02) | (stmts["cl_qoq"] >= 0.15)
    c_14_inv_crack = (stmts["inv_yoy"] - stmts["rev_q_yoy"] > 0.15) | (stmts["cl_qoq"] <= -0.15)
    m_14_yoy, m_14_ex = project_stmt_bool(c_14_yoy.to_numpy(), c_14_ex.to_numpy())
    _, m_14_crack = project_stmt_bool(c_14_inv_crack.to_numpy(), c_14_inv_crack.to_numpy())
    del stmts; gc.collect()

    # Load notices NOW
    notices = build_notices_pit(all_dates, code_to_sid)
    notices["tid"] = np.searchsorted(dates_arr, notices["avail_date"].to_numpy(), side="left")
    notices = notices[notices["tid"] < n_t].copy()
    notices["dt"] = pd.to_datetime(notices["avail_date"])

    # KS_07: Goodwill bomb & impairment overhang
    re_impair = re.compile(r"计提.*减值|资产减值|商誉减值")
    for code, tid, title in zip(notices["code"], notices["tid"], notices["title"]):
        if re_impair.search(str(title)):
            sid = code_to_sid[code]
            t_e = min(n_t, tid + 40)
            m_07_raw[sid, tid:t_e] = True
            m_07_cln[sid, tid:t_e] |= (gm_qoq_grid[sid, tid:t_e] < 0)
    m_07_cln &= ~(sw_in({"银行", "非银金融"}) | (sw_in({"石油石化", "公用事业", "食品饮料", "家用电器"}) & (ocf_ni_grid >= 1.0)))
    record_rule("KS_07", "2016-01-01", t_start_2016, m_07_raw, m_07_cln)
    del m_07_raw, m_07_cln; gc.collect()

    # KS_09: Core Executive / CFO / Core-Tech Resignation Cluster
    re_resign = re.compile(r"辞职|离任")
    re_resign_excl = re.compile(r"独立董事|监事|证券事务代表|职工代表|届满|换届|退休|工作调动|独立非执行董事")
    re_resign_exec = re.compile(r"财务总监|财务负责人|CFO|核心技术|总工程师|副总经理|副总裁|总经理|总裁|董事长|高级管理人员|高管|董事|董事会秘书|生产总监|技术总监")
    re_resign_crit = re.compile(r"财务总监|财务负责人|CFO|核心技术|总工程师|生产总监|技术总监")
    m_raw = np.zeros((n_s, n_t), dtype=bool)
    m_cln = np.zeros((n_s, n_t), dtype=bool)
    m_solv_ex = sw_in({"银行", "非银金融", "公用事业", "交通运输"})
    for code, grp in notices.groupby("code", sort=False):
        sid = code_to_sid[code]
        res_cln = []
        for tid, title, dt in zip(grp["tid"], grp["title"], grp["dt"]):
            ts = str(title)
            if re_resign.search(ts):
                t_e = min(n_t, tid + 40)
                m_raw[sid, tid:t_e] = True
                if not re_resign_excl.search(ts) and re_resign_exec.search(ts):
                    is_crit = bool(re_resign_crit.search(ts))
                    res_cln.append((dt, is_crit))
                    res_cln = [x for x in res_cln if (dt - x[0]) <= np.timedelta64(90, "D")]
                    if len(res_cln) >= 2 or is_crit:
                        if not (m_solv_ex[sid, tid] and eng["total_mv_yi"][sid, tid] >= 500):
                            m_cln[sid, tid:t_e] = True
    record_rule("KS_09", "2021-01-01", t_start_2021, m_raw, m_cln)
    del m_raw, m_cln, m_solv_ex; gc.collect()

    # KS_10: Active Controller / Major Shareholder Reduction Window + GM/price weakening
    re_red_plan = re.compile(r"减持.*(计划|预披露)")
    re_red_done = re.compile(r"减持.*(结果|完成|完毕|届满|终止|实施情况)")
    re_red_excl = re.compile(r"不减持|承诺不减持|增持|回购")
    re_red_ctrl = re.compile(r"实控人|实际控制人|控股股东|第一大股东|5%以上|董事|高管|高级管理人员")
    m_raw = np.zeros((n_s, n_t), dtype=bool)
    m_cln = np.zeros((n_s, n_t), dtype=bool)
    for code, grp in notices.groupby("code", sort=False):
        sid = code_to_sid[code]
        open_end = -1
        for tid, title, atype in zip(grp["tid"], grp["title"], grp["ann_type"]):
            ts, as_ = str(title), str(atype)
            if ("减持" in ts or "减持" in as_) and not re_red_excl.search(ts):
                if re_red_done.search(ts):
                    if open_end > tid:
                        m_cln[sid, tid:open_end] = False
                    open_end = tid
                elif re_red_plan.search(ts) or as_ in ("股东/实际控制人股份减持", "高管人员持股变动"):
                    t_e = min(n_t, tid + 120)
                    m_raw[sid, tid:t_e] = True
                    if re_red_plan.search(ts) and (re_red_ctrl.search(ts) or as_ in ("股东/实际控制人股份减持", "高管人员持股变动")):
                        open_end = max(open_end, t_e)
                        m_cln[sid, tid:t_e] = True
    weak_cond = (gm_qoq_grid < -0.03) | (eng["ma20_below"] & (gm_qoq_grid < -0.015))
    strong_accel = (gm_qoq_grid >= 0.02) & (rev_yoy_grid >= 0.25)
    m_cln &= weak_cond & (~strong_accel)
    record_rule("KS_10", "2021-01-01", t_start_2021, m_raw, m_cln)
    del m_raw, m_cln, weak_cond, strong_accel; gc.collect()

    # KS_11: Regulatory Investigation / Inquiry / Warning Letter / Delisting Risk
    re_reg_hard = re.compile(r"立案调查|立案告知书|中国证监会立案|警示函|监管函|监管工作函|监管关注|实施退市风险警示|退市风险")
    re_reg_inq = re.compile(r"问询函|关注函")
    re_reg_fin_inq = re.compile(r"向特定对象发行|再融资|可转债|发行股份|IPO|首发|创业板|北交所")
    m_raw = np.zeros((n_s, n_t), dtype=bool)
    m_cln = np.zeros((n_s, n_t), dtype=bool)
    for code, tid, title in zip(notices["code"], notices["tid"], notices["title"]):
        ts = str(title)
        is_hard = bool(re_reg_hard.search(ts))
        is_inq = bool(re_reg_inq.search(ts))
        if is_hard or is_inq:
            sid = code_to_sid[code]
            t_e = min(n_t, tid + 40)
            m_raw[sid, tid:t_e] = True
            if is_hard:
                m_cln[sid, tid:t_e] = True
            elif not re_reg_fin_inq.search(ts):
                m_cln[sid, tid:t_e] |= (ocf_ni_grid[sid, tid:t_e] < 0.8) | (gm_qoq_grid[sid, tid:t_e] < 0)
    record_rule("KS_11", "2021-01-01", t_start_2021, m_raw, m_cln)
    del m_raw, m_cln; gc.collect()

    # KS_12: Massive IPO Lockup / Restricted Share Overhang
    re_lockup = re.compile(r"限售股.*上市流通|首次公开发行.*上市流通|限售股份上市流通")
    m_raw = np.zeros((n_s, n_t), dtype=bool)
    m_cln = np.zeros((n_s, n_t), dtype=bool)
    for code, tid, title, atype in zip(notices["code"], notices["tid"], notices["title"], notices["ann_type"]):
        if re_lockup.search(str(title)) or str(atype) == "限售股份上市流通":
            sid = code_to_sid[code]
            t_e = min(n_t, tid + 40)
            m_raw[sid, tid:t_e] = True
            m_cln[sid, tid:t_e] |= (eng["float_ratio"][sid, tid:t_e] < 0.25)
    st_12_notice = evaluate_rule(m_cln, eng, t_start_2021, base_cache, cooldown=20)
    t_idx_grid = np.arange(n_t)[None, :]
    days_since_list = t_idx_grid - eng["first_tid"][:, None]
    ipo_cliff = (eng["float_ratio"] < 0.25) & (days_since_list >= 200) & (days_since_list <= 265) & (eng["first_tid"][:, None] > 10)
    m_raw |= ipo_cliff
    m_cln |= ipo_cliff & ((eng["pe_pit"] > 40.0) | (eng["pe_pit"] < 0) | (ocf_ni_grid < 0.6))
    record_rule("KS_12", "2016-01-01", t_start_2016, m_raw, m_cln)
    del m_raw, m_cln, ipo_cliff, days_since_list, t_idx_grid; gc.collect()

    # KS_13: Failed M&A / Termination of Restructuring / High Pledge Crisis
    re_ma_term = re.compile(r"终止.*重大资产重组|终止.*发行股份购买|终止.*重组|终止.*并购")
    re_pledge_stress = re.compile(r"补充质押|冻结|轮候|平仓|违约|50%|60%|70%|80%")
    re_pledge_rel = re.compile(r"解除质押")
    m_raw = np.zeros((n_s, n_t), dtype=bool)
    m_cln = np.zeros((n_s, n_t), dtype=bool)
    for code, grp in notices.groupby("code", sort=False):
        sid = code_to_sid[code]
        p_dts = []
        for tid, title, atype, dt in zip(grp["tid"], grp["title"], grp["ann_type"], grp["dt"]):
            ts, as_ = str(title), str(atype)
            t_e = min(n_t, tid + 40)
            if re_ma_term.search(ts):
                m_raw[sid, tid:t_e] = True
                exempt_ma = (eng["total_mv_yi"][sid, tid] >= 300) & (ocf_ni_grid[sid, tid:t_e] >= 1.0) & (debt_a_grid[sid, tid:t_e] < 0.50)
                m_cln[sid, tid:t_e] |= (~exempt_ma)
            if ("质押" in ts or as_ == "股份质押、冻结") and not re_pledge_rel.search(ts):
                m_raw[sid, tid:t_e] = True
                p_dts.append(dt)
                p_dts = [d for d in p_dts if (dt - d) <= np.timedelta64(60, "D")]
                if re_pledge_stress.search(ts) or len(p_dts) >= 2:
                    m_cln[sid, tid:t_e] = True
    record_rule("KS_13", "2021-01-01", t_start_2021, m_raw, m_cln)
    del m_raw, m_cln, notices, debt_a_grid; gc.collect()

    # Load PM + Xueqiu
    pm, xq_sids, xq_tids = build_pm_and_xueqiu_pit(all_dates, code_to_sid)
    pm_hold_grid = np.full((n_s, n_t), np.nan, dtype=np.float16)
    pm_wchg_grid = np.full((n_s, n_t), np.nan, dtype=np.float16)
    pm_nchg_grid = np.full((n_s, n_t), np.nan, dtype=np.float16)
    for code, grp in pm.groupby("code", sort=False):
        sid = code_to_sid[code]
        p_tids = np.searchsorted(dates_arr, grp["pit_avail_date"].to_numpy(), side="right")
        holds = to_f16(grp["n_top_pm_hold"].to_numpy(dtype=np.float32))
        wchgs = to_f16(grp["sum_weight_chg_pp"].to_numpy(dtype=np.float32))
        nchgs = to_f16((grp["n_top_pm_hold"] - grp["prev_n_hold"]).to_numpy(dtype=np.float32))
        for i in range(len(p_tids)):
            t0_i = int(p_tids[i])
            if t0_i >= n_t:
                continue
            t1_i = int(p_tids[i + 1]) if (i + 1 < len(p_tids)) else n_t
            pm_hold_grid[sid, t0_i:t1_i] = holds[i]
            pm_wchg_grid[sid, t0_i:t1_i] = wchgs[i]
            pm_nchg_grid[sid, t0_i:t1_i] = nchgs[i]
    del pm; gc.collect()

    # KS_14: Cyclical-peak low-PE high-YoY value trap
    ks14_raw = (eng["pe_pit"] > 0) & (eng["pe_pit"] < 20.0) & m_14_yoy & (gm_qoq_grid < -0.02)
    ks14_cln = (
        ks14_raw
        & (eng["prior_ret120"] >= 0.15)
        & ((pm_wchg_grid < 0) | (pm_nchg_grid < 0) | m_14_crack)
        & (~sw_in({"银行"}))
        & (~((eng["pb_pit"] <= 1.2) & m_14_ex))
        & (~m_14_ex)
    )
    record_rule("KS_14", "2016-01-01", t_start_2016, ks14_raw, ks14_cln)
    ks14_cln_sub = ks14_cln & eng["inst_mask"] & (~np.isnan(eng["fwd120_ret"]))
    s14, t14 = np.where(ks14_cln_sub)
    ord14 = np.lexsort((t14, s14))
    sel_s14, sel_t14 = [], []
    ls, lt = -1, -999
    for s, t in zip(s14[ord14], t14[ord14]):
        if s != ls or (t - lt) >= 20:
            sel_s14.append(s); sel_t14.append(t); ls, lt = s, t
    if sel_s14:
        s14a = np.array(sel_s14, dtype=np.int32)
        t14a = np.array(sel_t14, dtype=np.int32)
        ks14_120d_exew = float(np.nanmean(eng["fwd120_ret"][s14a, t14a].astype(np.float32) - eng["ew120"][t14a]) * 100)
    else:
        ks14_120d_exew = 0.0
    log(f"KS_14_120d_exEW: n={len(sel_s14)}, fwd120_exEW={ks14_120d_exew:+.2f}%")
    del ks14_raw, ks14_cln, ks14_cln_sub, m_14_yoy, m_14_ex, m_14_crack, sw_grid, rev_yoy_grid, pm_nchg_grid; gc.collect()

    # KS_15: Extreme institutional crowding + retail takeover poison
    xq_daily = np.zeros((n_s, n_t), dtype=np.int16)
    np.add.at(xq_daily, (xq_sids, xq_tids), 1)
    xq_cs = np.cumsum(xq_daily, axis=1, dtype=np.int32)
    xq_5d = np.zeros((n_s, n_t), dtype=np.int16)
    xq_5d[:, 5:] = (xq_cs[:, 5:] - xq_cs[:, :-5]).astype(np.int16)
    xq_5d[:, :5] = xq_cs[:, :5].astype(np.int16)
    del xq_daily, xq_cs

    crowd_exit = (pm_hold_grid >= 12) & (pm_wchg_grid < -1.0)
    retail_spike = eng["is_limit_up"] & (xq_5d >= 2)
    ks15_raw = (pm_hold_grid >= 12) | retail_spike
    low_pos_turn = (eng["prior_ret120"] < 0.20) & (gm_qoq_grid >= 0.02) & (ocf_ni_grid >= 0.80) & (~(pm_hold_grid >= 12))
    ks15_cln = (crowd_exit | retail_spike) & (~low_pos_turn)
    record_rule("KS_15", "2016-01-01", t_start_2016, ks15_raw, ks15_cln)
    del ks15_raw, ks15_cln, xq_5d; gc.collect()

    log(f"KS_12_notice_only_2021_2024: n={st_12_notice['n_triggers']}, med={st_12_notice['fwd60_exew_median']:+.2f}%, mean={st_12_notice['fwd60_exew_mean']:+.2f}%, crash={st_12_notice['left_tail_crash_rate']:.2f}% ({st_12_notice['crash_lift']:.2f}x), winKill={st_12_notice['winner_false_kill_rate']:.2f}%")

    # Read build RSS if logged or record current eval RSS
    out_stats = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_window": "2016-01-01 to 2024-12-31",
        "universe_filter": "non-ST (isST==0), amt20_yi >= 2.0, buyable T+1 adj_open, T+61 <= 2024-12-31",
        "baseline_2016_2024": {
            "inst_obs_count": int(eng["inst_mask"].sum()),
            "crash_rate_le_minus20pct": round(float((eng["fwd60_ret"][eng["inst_mask"]] <= -0.20).mean() * 100), 2),
            "winner_obs_count_20d_grid": results["KS_01"]["after_exemption"]["winner_obs_total"],
        },
        "baseline_2021_2024": {
            "crash_rate_le_minus20pct": results["KS_09"]["after_exemption"]["baseline_crash_rate"],
            "winner_obs_count_20d_grid": results["KS_09"]["after_exemption"]["winner_obs_total"],
        },
        "ks03_active_restock_control": st_good,
        "ks12_notice_only_2021_2024": st_12_notice,
        "ks14_120d_exew_pct": round(ks14_120d_exew, 2),
        "rules": results,
        "eval_peak_rss_mb": round(PEAK_RSS_MB, 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    stats_path = f"{OUT_DIR}/pit_kill_switch_backtest_stats.json"
    with open(stats_path, "w") as f:
        json.dump(out_stats, f, indent=2, ensure_ascii=False)
    if os.path.exists(CACHE_PATH):
        os.remove(CACHE_PATH)
    log(f"Saved {stats_path}. Eval Peak RSS={PEAK_RSS_MB:.1f} MB, Elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "eval"], required=True)
    args = ap.parse_args()
    if args.phase == "build":
        phase_build()
    else:
        phase_eval()
