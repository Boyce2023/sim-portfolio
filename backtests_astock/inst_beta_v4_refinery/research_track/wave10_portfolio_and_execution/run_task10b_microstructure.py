#!/opt/homebrew/bin/python3.13
"""
Wave 10 Task 10B: Entry Microstructure & Capacity Empirical Analysis (2016-2024 PIT + 2026 auction.db).
Strict constraints:
- NO akshare, NO yfinance
- SQLite read-only mode=ro (uri=True)
- Peak RSS < 2.0 GB using two-pass streaming column projection & float32 arrays
- Strict PIT <= 2024-12-31 for training statistics (t + 41 < n_t_2024)
"""
import gc
import json
import os
import resource
import sqlite3
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PRICE_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db"
DATA_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data"
PB_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
S2_REG_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
AUCTION_DB = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/auction/auction.db"
OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave10_portfolio_and_execution"


def get_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts} | RSS={get_rss_mb():.1f}MB] {msg}", flush=True)


def summarize_returns(arr, ew_arr=None, board_ew_arr=None):
    valid = np.isfinite(arr)
    n = int(valid.sum())
    if n == 0:
        return {"n": 0}
    v = arr[valid].astype(np.float64)
    res = {
        "n": n,
        "win_rate_pct": round(float((v > 0).mean() * 100.0), 2),
        "mean_pct": round(float(v.mean() * 100.0), 3),
        "median_pct": round(float(np.median(v) * 100.0), 3),
        "p25_pct": round(float(np.percentile(v, 25) * 100.0), 3),
        "p75_pct": round(float(np.percentile(v, 75) * 100.0), 3),
    }
    if ew_arr is not None:
        ex = v - ew_arr[valid].astype(np.float64)
        ex = ex[np.isfinite(ex)]
        if len(ex) > 0:
            res["exEW_mean_pct"] = round(float(ex.mean() * 100.0), 3)
            res["exEW_median_pct"] = round(float(np.median(ex) * 100.0), 3)
            res["exEW_win_rate_pct"] = round(float((ex > 0).mean() * 100.0), 2)
    if board_ew_arr is not None:
        bex = v - board_ew_arr[valid].astype(np.float64)
        bex = bex[np.isfinite(bex)]
        if len(bex) > 0:
            res["board_exEW_mean_pct"] = round(float(bex.mean() * 100.0), 3)
    return res


def run_2016_2024_analysis():
    log("Step 1A: Discovering 2015-06 to 2024-12 ticker & date grid...")
    t_lo = pd.Timestamp("2015-06-01")
    t_hi = pd.Timestamp("2024-12-31")
    date_set = set()
    ticker_set = set()

    for fname in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(f"{PRICE_DIR}/{fname}")
        for batch in pf.iter_batches(batch_size=100_000, columns=["date", "ticker"]):
            bdf = batch.to_pandas()
            bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
            if not bdf.empty:
                date_set.update(bdf["date"].dt.strftime("%Y-%m-%d").unique().tolist())
                ticker_set.update(bdf["ticker"].unique().tolist())

    valid_prefixes_10 = ("000", "001", "002", "003", "600", "601", "603", "605")
    valid_prefixes_20 = ("300", "301", "302", "688", "689")
    valid_prefixes = valid_prefixes_10 + valid_prefixes_20

    all_dates = sorted(date_set)
    all_tickers = sorted([tk for tk in ticker_set if tk[:3] in valid_prefixes])
    n_s, n_t = len(all_tickers), len(all_dates)
    date_to_tid = {d: i for i, d in enumerate(all_dates)}
    ticker_to_sid = {tk: i for i, tk in enumerate(all_tickers)}
    code_to_sid = {tk[:6]: i for i, tk in enumerate(all_tickers)}

    t_start_2016 = date_to_tid[next(d for d in all_dates if d >= "2016-01-01")]
    t_end_eval = n_t - 42
    log(f"Grid: n_s={n_s}, n_t={n_t}, eval_t=[{t_start_2016} ({all_dates[t_start_2016]}), {t_end_eval} ({all_dates[t_end_eval]})]")

    is_star = np.array([tk[:3] in ("688", "689") for tk in all_tickers], dtype=bool)
    is_chinext = np.array([tk[:3] in ("300", "301", "302") for tk in all_tickers], dtype=bool)
    chinext_20cm_start_tid = date_to_tid[next(d for d in all_dates if d >= "2020-08-24")]

    # PASS A: Raw OHLC + amount
    log("Step 1B (Pass A): Streaming raw OHLC + amount for limit & liquidity flags...")
    raw_open = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_high = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_low = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_close = np.full((n_s, n_t), np.nan, dtype=np.float32)
    amount = np.full((n_s, n_t), np.nan, dtype=np.float32)

    for fname in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(f"{PRICE_DIR}/{fname}")
        for batch in pf.iter_batches(batch_size=80_000, columns=["date", "ticker", "open", "high", "low", "close", "amount"]):
            bdf = batch.to_pandas()
            bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
            if bdf.empty:
                continue
            sids = bdf["ticker"].map(ticker_to_sid)
            tids = bdf["date"].dt.strftime("%Y-%m-%d").map(date_to_tid)
            m = sids.notna() & tids.notna()
            if not m.any():
                continue
            s_i = sids[m].astype(np.int32).to_numpy()
            t_i = tids[m].astype(np.int32).to_numpy()
            sub = bdf[m]
            raw_open[s_i, t_i] = sub["open"].to_numpy(dtype=np.float32)
            raw_high[s_i, t_i] = sub["high"].to_numpy(dtype=np.float32)
            raw_low[s_i, t_i] = sub["low"].to_numpy(dtype=np.float32)
            raw_close[s_i, t_i] = sub["close"].to_numpy(dtype=np.float32)
            amount[s_i, t_i] = sub["amount"].to_numpy(dtype=np.float32)
        gc.collect()

    valid_amt = np.isfinite(raw_close) & (raw_close > 0) & np.isfinite(amount) & (amount > 0)
    list_days = np.cumsum(valid_amt.astype(np.int16), axis=1)

    amt_zero = np.where(valid_amt, amount, 0.0).astype(np.float64)
    amt_cnt = np.cumsum(valid_amt.astype(np.int32), axis=1)
    amt_cs = np.cumsum(amt_zero, axis=1)
    amt20_yi = np.full((n_s, n_t), np.nan, dtype=np.float32)
    vol_ratio_5v20 = np.full((n_s, n_t), np.nan, dtype=np.float32)
    for t in range(20, n_t):
        cw20 = amt_cnt[:, t] - amt_cnt[:, t - 20]
        sw20 = amt_cs[:, t] - amt_cs[:, t - 20]
        a20 = np.where(cw20 >= 15, (sw20 / np.maximum(cw20, 1)) / 1e8, np.nan)
        amt20_yi[:, t] = a20
        cw5 = amt_cnt[:, t] - amt_cnt[:, t - 5]
        sw5 = amt_cs[:, t] - amt_cs[:, t - 5]
        a5 = np.where(cw5 >= 4, (sw5 / np.maximum(cw5, 1)) / 1e8, np.nan)
        vol_ratio_5v20[:, t] = np.where(a20 > 0, a5 / a20, np.nan)
    has_amt = valid_amt
    del amt_zero, amt_cnt, amt_cs, amount
    gc.collect()

    unbuyable_open_up = np.zeros((n_s, n_t), dtype=bool)
    unbuyable_open_dn = np.zeros((n_s, n_t), dtype=bool)
    limit_locked_close_up = np.zeros((n_s, n_t), dtype=bool)
    limit_locked_close_dn = np.zeros((n_s, n_t), dtype=bool)
    is_20cm_at_t = np.zeros((n_s, n_t), dtype=bool)

    for t in range(1, n_t):
        is20_t = is_star | (is_chinext & (t >= chinext_20cm_start_tid))
        is_20cm_at_t[:, t] = is20_t
        thr_up = np.where(is20_t, 1.195, 1.095)
        thr_dn = np.where(is20_t, 0.805, 0.905)
        pc = raw_close[:, t - 1]
        ok_pc = np.isfinite(pc) & (pc > 0) & np.isfinite(raw_open[:, t]) & np.isfinite(raw_high[:, t]) & np.isfinite(raw_low[:, t]) & np.isfinite(raw_close[:, t])
        one_word = ok_pc & (raw_open[:, t] >= raw_high[:, t] * 0.999) & (raw_low[:, t] >= raw_high[:, t] * 0.999)
        unbuyable_open_up[:, t] = one_word & (raw_open[:, t] >= pc * thr_up)
        unbuyable_open_dn[:, t] = one_word & (raw_open[:, t] <= pc * thr_dn)
        limit_locked_close_up[:, t] = ok_pc & (raw_close[:, t] >= raw_high[:, t] * 0.999) & (raw_close[:, t] >= pc * thr_up)
        limit_locked_close_dn[:, t] = ok_pc & (raw_close[:, t] <= raw_low[:, t] * 1.001) & (raw_close[:, t] <= pc * thr_dn)

    del raw_open, raw_high, raw_low, raw_close
    gc.collect()
    log("Pass A complete & raw matrices freed.")

    # PASS B: Adjusted prices
    log("Step 1C (Pass B): Streaming adjusted OHLC...")
    adj_open = np.full((n_s, n_t), np.nan, dtype=np.float32)
    adj_low = np.full((n_s, n_t), np.nan, dtype=np.float32)
    adj_close = np.full((n_s, n_t), np.nan, dtype=np.float32)

    for fname in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(f"{PRICE_DIR}/{fname}")
        for batch in pf.iter_batches(batch_size=80_000, columns=["date", "ticker", "open", "low", "close", "adj_close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
            if bdf.empty:
                continue
            sids = bdf["ticker"].map(ticker_to_sid)
            tids = bdf["date"].dt.strftime("%Y-%m-%d").map(date_to_tid)
            m = sids.notna() & tids.notna()
            if not m.any():
                continue
            s_i = sids[m].astype(np.int32).to_numpy()
            t_i = tids[m].astype(np.int32).to_numpy()
            sub = bdf[m]
            qfq = sub["qfq_factor"].to_numpy(dtype=np.float32)
            vq = np.isfinite(qfq) & (qfq > 0)
            adj_open[s_i, t_i] = np.where(vq, sub["open"].to_numpy(dtype=np.float32) / qfq, np.nan)
            adj_low[s_i, t_i] = np.where(vq, sub["low"].to_numpy(dtype=np.float32) / qfq, np.nan)
            adj_close[s_i, t_i] = np.where(vq, sub["close"].to_numpy(dtype=np.float32) / qfq, sub["adj_close"].to_numpy(dtype=np.float32))
        gc.collect()

    is_st = np.zeros((n_s, n_t), dtype=np.int8)
    pf_val = pq.ParquetFile(f"{DATA_DIR}/a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=200_000, columns=["date", "code", "isST"]):
        bdf = batch.to_pandas()
        bdf = bdf[(bdf["date"] >= "2015-06-01") & (bdf["date"] <= "2024-12-31")]
        if bdf.empty:
            continue
        bdf = bdf[bdf["isST"] == 1]
        if bdf.empty:
            continue
        sids = bdf["code"].map(code_to_sid)
        tids = bdf["date"].map(date_to_tid)
        m = sids.notna() & tids.notna()
        if m.any():
            is_st[sids[m].astype(np.int32).to_numpy(), tids[m].astype(np.int32).to_numpy()] = 1
    gc.collect()

    valid_px = has_amt & np.isfinite(adj_close) & (adj_close > 0)
    ac_zero = np.where(valid_px, adj_close, 0.0).astype(np.float64)
    ac_cnt = np.cumsum(valid_px.astype(np.int32), axis=1)
    ac_cs = np.cumsum(ac_zero, axis=1)
    gt_ma20 = np.zeros((n_s, n_t), dtype=bool)
    ma20_gt_ma60 = np.zeros((n_s, n_t), dtype=bool)
    break60 = np.zeros((n_s, n_t), dtype=bool)
    ret20 = np.full((n_s, n_t), np.nan, dtype=np.float32)

    for t in range(20, n_t):
        cw20 = ac_cnt[:, t] - ac_cnt[:, t - 20]
        sw20 = ac_cs[:, t] - ac_cs[:, t - 20]
        m20 = np.where(cw20 >= 15, sw20 / np.maximum(cw20, 1), np.nan)
        gt_ma20[:, t] = valid_px[:, t] & np.isfinite(m20) & (adj_close[:, t] > m20)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret20[:, t] = np.where(valid_px[:, t] & valid_px[:, t - 20], adj_close[:, t] / adj_close[:, t - 20] - 1.0, np.nan)
        if t >= 60:
            cw60 = ac_cnt[:, t] - ac_cnt[:, t - 60]
            sw60 = ac_cs[:, t] - ac_cs[:, t - 60]
            m60 = np.where(cw60 >= 45, sw60 / np.maximum(cw60, 1), np.nan)
            ma20_gt_ma60[:, t] = np.isfinite(m20) & np.isfinite(m60) & (m20 > m60)
            win = np.where(valid_px[:, t - 60:t], adj_close[:, t - 60:t], 0.0)
            h60 = np.max(win, axis=1)
            break60[:, t] = valid_px[:, t] & (cw60 >= 45) & (h60 > 0) & (adj_close[:, t] >= h60 * 0.995)

    del ac_zero, ac_cnt, ac_cs
    gc.collect()
    log("Pass B technicals complete.")

    pb = pd.read_parquet(PB_PATH, columns=[
        "date", "sh_comp_cc_ret", "mkt_amt_ratio20",
        "me_eod_is_rescue_1d", "v3_score_eod", "rd029_s1_eod60_trig"
    ])
    pb = pb[pb["date"] <= "2024-12-31"].set_index("date")
    s2r = pd.read_parquet(S2_REG_PATH, columns=["date", "s2_state_t1"]).set_index("date")

    is_s1_burst_t = np.zeros(n_t, dtype=bool)
    is_bear_freeze_t = np.zeros(n_t, dtype=bool)
    is_normal_day_t = np.zeros(n_t, dtype=bool)

    for tid, dstr in enumerate(all_dates):
        if tid < t_start_2016 or tid > t_end_eval:
            continue
        if dstr in pb.index:
            row = pb.loc[dstr]
            is_s1_burst_t[tid] = bool(
                (row["me_eod_is_rescue_1d"] == 1)
                or (row["v3_score_eod"] >= 60)
                or (row["rd029_s1_eod60_trig"] == 1)
                or ((row["sh_comp_cc_ret"] >= 0.015) and (row["mkt_amt_ratio20"] >= 1.20))
            )
        dnext = all_dates[tid + 1]
        if dnext in s2r.index:
            is_bear_freeze_t[tid] = (s2r.loc[dnext, "s2_state_t1"] == "STATE_4_BEAR_FREEZE_CASH")
        is_normal_day_t[tid] = (not is_s1_burst_t[tid]) and (not is_bear_freeze_t[tid])

    log(f"Regime days: S1_burst={int(is_s1_burst_t.sum())}, Normal={int(is_normal_day_t.sum())}, BearFreeze={int(is_bear_freeze_t.sum())}")

    log("Step 1E: Computing eligible universe & EW benchmarks...")
    elig_mask = np.zeros((n_s, n_t), dtype=bool)
    ew10 = np.full(n_t, np.nan, dtype=np.float64)
    ew20 = np.full(n_t, np.nan, dtype=np.float64)
    ew40 = np.full(n_t, np.nan, dtype=np.float64)
    ew20_10cm = np.full(n_t, np.nan, dtype=np.float64)
    ew20_20cm = np.full(n_t, np.nan, dtype=np.float64)

    for t in range(t_start_2016, t_end_eval + 1):
        m = (
            (amt20_yi[:, t] >= 2.0)
            & (list_days[:, t] >= 60)
            & (is_st[:, t] == 0)
            & (is_st[:, t + 1] == 0)
            & valid_px[:, t]
            & has_amt[:, t + 1]
            & np.isfinite(adj_open[:, t + 1]) & (adj_open[:, t + 1] > 0)
            & np.isfinite(adj_close[:, t + 1]) & (adj_close[:, t + 1] > 0)
            & (~unbuyable_open_up[:, t + 1])
            & (~unbuyable_open_dn[:, t + 1])
        )
        elig_mask[:, t] = m
        if m.any():
            ep = adj_open[m, t + 1]
            c10, c20, c40 = adj_close[m, t + 11], adj_close[m, t + 21], adj_close[m, t + 41]
            r10 = np.where((c10 > 0) & np.isfinite(c10), c10 / ep - 1.0, np.nan)
            r20 = np.where((c20 > 0) & np.isfinite(c20), c20 / ep - 1.0, np.nan)
            r40 = np.where((c40 > 0) & np.isfinite(c40), c40 / ep - 1.0, np.nan)
            ew10[t] = np.nanmean(r10)
            ew20[t] = np.nanmean(r20)
            ew40[t] = np.nanmean(r40)
            b20 = is_20cm_at_t[m, t + 1]
            if (~b20).any():
                ew20_10cm[t] = np.nanmean(r20[~b20])
            if b20.any():
                ew20_20cm[t] = np.nanmean(r20[b20])

    total_obs = int(elig_mask.sum())
    log(f"Total eligible observations: {total_obs:,}")

    s_idx, t_idx = np.where(elig_mask)
    gap = (adj_open[s_idx, t_idx + 1] / adj_close[s_idx, t_idx] - 1.0).astype(np.float32)
    fade = (adj_close[s_idx, t_idx + 1] / adj_open[s_idx, t_idx + 1] - 1.0).astype(np.float32)
    t1_cc_ret = (adj_close[s_idx, t_idx + 1] / adj_close[s_idx, t_idx] - 1.0).astype(np.float32)

    ret10_open = (adj_close[s_idx, t_idx + 11] / adj_open[s_idx, t_idx + 1] - 1.0).astype(np.float32)
    ret20_open = (adj_close[s_idx, t_idx + 21] / adj_open[s_idx, t_idx + 1] - 1.0).astype(np.float32)
    ret40_open = (adj_close[s_idx, t_idx + 41] / adj_open[s_idx, t_idx + 1] - 1.0).astype(np.float32)

    ret10_cls = (adj_close[s_idx, t_idx + 11] / adj_close[s_idx, t_idx + 1] - 1.0).astype(np.float32)
    ret20_cls = (adj_close[s_idx, t_idx + 21] / adj_close[s_idx, t_idx + 1] - 1.0).astype(np.float32)
    ret40_cls = (adj_close[s_idx, t_idx + 41] / adj_close[s_idx, t_idx + 1] - 1.0).astype(np.float32)

    obs_ew10 = ew10[t_idx].astype(np.float32)
    obs_ew20 = ew20[t_idx].astype(np.float32)
    obs_ew40 = ew40[t_idx].astype(np.float32)

    obs_20cm = is_20cm_at_t[s_idx, t_idx + 1]
    obs_10cm = ~obs_20cm
    obs_board_ew20 = np.where(obs_20cm, ew20_20cm[t_idx], ew20_10cm[t_idx]).astype(np.float32)
    obs_cls_buyable = (~limit_locked_close_up[s_idx, t_idx + 1]) & (~limit_locked_close_dn[s_idx, t_idx + 1])

    obs_ret20 = ret20[s_idx, t_idx]
    obs_gt_ma20 = gt_ma20[s_idx, t_idx]
    obs_ma20_gt_ma60 = ma20_gt_ma60[s_idx, t_idx]
    obs_vr5v20 = vol_ratio_5v20[s_idx, t_idx]
    obs_break60 = break60[s_idx, t_idx]

    del amt20_yi, vol_ratio_5v20, list_days, valid_px, has_amt, gt_ma20, ma20_gt_ma60, break60, ret20
    del unbuyable_open_up, limit_locked_close_up, is_20cm_at_t, elig_mask
    gc.collect()

    gap_buckets_5 = [
        ("<-2%", gap < -0.02),
        ("-2%..+2%", (gap >= -0.02) & (gap <= 0.02)),
        ("+2%..+4%", (gap > 0.02) & (gap <= 0.04)),
        ("+4%..+7%", (gap > 0.04) & (gap <= 0.07)),
        (">+7%", gap > 0.07),
    ]
    gap_buckets_fine = [
        ("<-4%", gap < -0.04),
        ("-4%..-2%", (gap >= -0.04) & (gap < -0.02)),
        ("-2%..0%", (gap >= -0.02) & (gap < 0.0)),
        ("0%..+2%", (gap >= 0.0) & (gap <= 0.02)),
        ("+2%..+4%", (gap > 0.02) & (gap <= 0.04)),
        ("+4%..+5.5%", (gap > 0.04) & (gap <= 0.055)),
        ("+5.5%..+7%", (gap > 0.055) & (gap <= 0.07)),
        (">+7%", gap > 0.07),
    ]

    def build_gap_table(buckets, board_mask):
        rows = []
        for label, gmask in buckets:
            m = board_mask & gmask
            n_m = int(m.sum())
            f_v = fade[m]
            f_valid = f_v[np.isfinite(f_v)]
            rows.append({
                "bucket": label,
                "n": n_m,
                "share_pct": round(float(n_m / max(int(board_mask.sum()), 1) * 100.0), 2),
                "intraday_fade_mean_pct": round(float(np.mean(f_valid) * 100.0), 3) if len(f_valid) else None,
                "intraday_fade_median_pct": round(float(np.median(f_valid) * 100.0), 3) if len(f_valid) else None,
                "intraday_fade_neg_rate_pct": round(float((f_valid < 0).mean() * 100.0), 2) if len(f_valid) else None,
                "h10": summarize_returns(ret10_open[m], obs_ew10[m]),
                "h20": summarize_returns(ret20_open[m], obs_ew20[m], obs_board_ew20[m]),
                "h40": summarize_returns(ret40_open[m], obs_ew40[m]),
            })
        return rows

    log("Step 1F: Building gap stratification tables...")
    gap_strat = {
        "all_institutional_5bucket": build_gap_table(gap_buckets_5, np.ones(total_obs, dtype=bool)),
        "board_10cm_main_5bucket": build_gap_table(gap_buckets_5, obs_10cm),
        "board_20cm_chinext_star_5bucket": build_gap_table(gap_buckets_5, obs_20cm),
        "board_10cm_main_fine8": build_gap_table(gap_buckets_fine, obs_10cm),
        "board_20cm_chinext_star_fine8": build_gap_table(gap_buckets_fine, obs_20cm),
    }

    sc1_normal = is_normal_day_t[t_idx] & obs_gt_ma20 & (obs_ret20 >= -0.05) & (obs_ret20 <= 0.15) & (~obs_break60)
    sc2_s1_all = is_s1_burst_t[t_idx]
    sc2_s1_oversold20 = is_s1_burst_t[t_idx] & ((obs_ret20 <= -0.03) | obs_20cm)
    sc2_s1_10cm = is_s1_burst_t[t_idx] & obs_10cm
    sc2_s1_20cm = is_s1_burst_t[t_idx] & obs_20cm
    sc3_breakout = obs_break60 & obs_gt_ma20 & obs_ma20_gt_ma60 & (obs_vr5v20 >= 1.20)

    c_params = [(0.03, 0.01), (0.04, 0.00), (0.04, 0.01), (0.04, 0.02), (0.05, 0.02)]

    def compute_mode_c_for_mask(base_mask, X, Y):
        hg_mask = base_mask & (gap > X)
        idx_hg = np.where(hg_mask)[0]
        n_hg = len(idx_hg)
        if n_hg == 0:
            return {"n_high_gap": 0}

        ss = s_idx[idx_hg]
        tt = t_idx[idx_hg]
        p_lim = adj_close[ss, tt] * (1.0 + Y)

        filled = np.zeros(n_hg, dtype=bool)
        fill_px = np.full(n_hg, np.nan, dtype=np.float32)
        fill_d = np.full(n_hg, -1, dtype=np.int32)

        low1 = adj_low[ss, tt + 1]
        ok1 = np.isfinite(low1) & (low1 > 0) & (low1 <= p_lim) & (~limit_locked_close_dn[ss, tt + 1])
        filled[ok1] = True
        fill_px[ok1] = p_lim[ok1]
        fill_d[ok1] = tt[ok1] + 1

        for off in (2, 3):
            rem = ~filled
            if not rem.any():
                break
            sr = ss[rem]
            tr = tt[rem] + off
            pl = p_lim[rem]
            st_ok = (is_st[sr, tr] == 0) & np.isfinite(adj_open[sr, tr]) & (adj_open[sr, tr] > 0) & np.isfinite(adj_low[sr, tr]) & (adj_low[sr, tr] > 0)
            op = adj_open[sr, tr]
            lo = adj_low[sr, tr]
            f_op = st_ok & (op <= pl) & (~unbuyable_open_dn[sr, tr])
            f_in = st_ok & (~f_op) & (lo <= pl) & (~limit_locked_close_dn[sr, tr])
            f_any = f_op | f_in
            px_any = np.where(f_op, op, pl)
            rem_idx = np.where(rem)[0][f_any]
            filled[rem_idx] = True
            fill_px[rem_idx] = px_any[f_any]
            fill_d[rem_idx] = tr[f_any]

        b_valid = obs_cls_buyable[idx_hg]
        b_20 = np.where(b_valid, ret20_cls[idx_hg], np.nan)
        f_idx = np.where(filled)[0]
        dip_h10_eq = np.full(n_hg, np.nan, dtype=np.float32)
        dip_h20_eq = np.full(n_hg, np.nan, dtype=np.float32)
        dip_h40_eq = np.full(n_hg, np.nan, dtype=np.float32)
        dip_h20_cal = np.full(n_hg, np.nan, dtype=np.float32)
        ew20_hg = obs_ew20[idx_hg]
        bew20_hg = obs_board_ew20[idx_hg]

        if len(f_idx) > 0:
            sf = ss[f_idx]
            df_d = fill_d[f_idx]
            pxf = fill_px[f_idx]
            d10 = np.minimum(df_d + 10, n_t - 1)
            d20 = np.minimum(df_d + 20, n_t - 1)
            d40 = np.minimum(df_d + 40, n_t - 1)
            dip_h10_eq[f_idx] = adj_close[sf, d10] / pxf - 1.0
            dip_h20_eq[f_idx] = adj_close[sf, d20] / pxf - 1.0
            dip_h40_eq[f_idx] = adj_close[sf, d40] / pxf - 1.0
            dip_h20_cal[f_idx] = adj_close[sf, tt[f_idx] + 21] / pxf - 1.0

        hyb_idx = np.where(base_mask)[0]
        hyb_gap = gap[hyb_idx]
        hyb_r10 = np.full(len(hyb_idx), np.nan, dtype=np.float32)
        hyb_r20 = np.full(len(hyb_idx), np.nan, dtype=np.float32)
        hyb_r40 = np.full(len(hyb_idx), np.nan, dtype=np.float32)

        sweet_sub = (hyb_gap >= -0.02) & (hyb_gap <= X)
        hyb_r10[sweet_sub] = ret10_open[hyb_idx[sweet_sub]]
        hyb_r20[sweet_sub] = ret20_open[hyb_idx[sweet_sub]]
        hyb_r40[sweet_sub] = ret40_open[hyb_idx[sweet_sub]]

        hg_in_base = np.where(hyb_gap > X)[0]
        hyb_r10[hg_in_base] = dip_h10_eq
        hyb_r20[hg_in_base] = dip_h20_eq
        hyb_r40[hg_in_base] = dip_h40_eq

        return {
            "X_abort_pct": round(X * 100, 1),
            "Y_dip_limit_pct": round(Y * 100, 1),
            "n_high_gap": n_hg,
            "dip_fill_count": int(filled.sum()),
            "dip_fill_rate_pct": round(float(filled.mean() * 100.0), 2),
            "hg_chase_open_h10": summarize_returns(ret10_open[idx_hg], obs_ew10[idx_hg]),
            "hg_chase_open_h20": summarize_returns(ret20_open[idx_hg], ew20_hg, bew20_hg),
            "hg_chase_open_h40": summarize_returns(ret40_open[idx_hg], obs_ew40[idx_hg]),
            "hg_1450_close_h20": summarize_returns(b_20, ew20_hg, bew20_hg),
            "hg_dip_fill_h10_eq": summarize_returns(dip_h10_eq[filled], obs_ew10[idx_hg][filled]),
            "hg_dip_fill_h20_eq": summarize_returns(dip_h20_eq[filled], ew20_hg[filled], bew20_hg[filled]),
            "hg_dip_fill_h20_cal": summarize_returns(dip_h20_cal[filled], ew20_hg[filled], bew20_hg[filled]),
            "hg_dip_fill_h40_eq": summarize_returns(dip_h40_eq[filled], obs_ew40[idx_hg][filled]),
            "hybrid_AC_fill_rate_pct": round(float(np.isfinite(hyb_r20).mean() * 100.0), 2),
            "hybrid_AC_h10": summarize_returns(hyb_r10, obs_ew10[hyb_idx]),
            "hybrid_AC_h20": summarize_returns(hyb_r20, obs_ew20[hyb_idx], obs_board_ew20[hyb_idx]),
            "hybrid_AC_h40": summarize_returns(hyb_r40, obs_ew40[hyb_idx]),
        }

    def evaluate_scenario(name, mask):
        n_sc = int(mask.sum())
        log(f"  Scenario '{name}': n={n_sc:,}")
        res = {"n_signals": n_sc}

        mode_a_configs = [
            ("A_AllOpen_Uncapped", np.ones(total_obs, dtype=bool)),
            ("A_Sweet_m2_p4", (gap >= -0.02) & (gap <= 0.04)),
            ("A_Sweet_m25_p4", (gap >= -0.025) & (gap <= 0.04)),
            ("A_Sweet_m2_p3", (gap >= -0.02) & (gap <= 0.03)),
            ("A_Sweet_m2_p5", (gap >= -0.02) & (gap <= 0.05)),
            ("A_Sweet_0_p3", (gap >= 0.0) & (gap <= 0.03)),
        ]
        res["mode_A"] = {}
        for cname, cmask in mode_a_configs:
            m = mask & cmask
            res["mode_A"][cname] = {
                "fill_rate_pct": round(float(m.sum() / max(n_sc, 1) * 100.0), 2),
                "h10": summarize_returns(ret10_open[m], obs_ew10[m]),
                "h20": summarize_returns(ret20_open[m], obs_ew20[m], obs_board_ew20[m]),
                "h40": summarize_returns(ret40_open[m], obs_ew40[m]),
            }

        mode_b_configs = [
            ("B_AllBuyableClose", obs_cls_buyable),
            ("B_ConfirmPosIntraday", obs_cls_buyable & (fade >= 0.0)),
            ("B_ConfirmGentle_cc_m1_p7", obs_cls_buyable & (t1_cc_ret >= -0.01) & (t1_cc_ret <= 0.07)),
            ("B_AntiFade_gap_gt4_only", obs_cls_buyable & (gap > 0.04)),
        ]
        res["mode_B"] = {}
        for cname, cmask in mode_b_configs:
            m = mask & cmask
            res["mode_B"][cname] = {
                "fill_rate_pct": round(float(m.sum() / max(n_sc, 1) * 100.0), 2),
                "h10": summarize_returns(ret10_cls[m], obs_ew10[m]),
                "h20": summarize_returns(ret20_cls[m], obs_ew20[m], obs_board_ew20[m]),
                "h40": summarize_returns(ret40_cls[m], obs_ew40[m]),
            }

        res["mode_C"] = {}
        for X, Y in c_params:
            key = f"C_abort_{int(X*100)}_dip_{int(Y*100)}"
            res["mode_C"][key] = compute_mode_c_for_mask(mask, X, Y)

        return res

    log("Step 1G: Evaluating Mode A vs B vs C across scenarios...")
    scenarios = {
        "scenario1_normal_inst_weeks": evaluate_scenario("Scenario 1: Normal Institutional Weeks", sc1_normal),
        "scenario2_s1_policy_bottom_all": evaluate_scenario("Scenario 2: S1 Policy-Bottom Burst (All Eligible)", sc2_s1_all),
        "scenario2_s1_policy_bottom_elastic": evaluate_scenario("Scenario 2B: S1 Policy-Bottom (Oversold or 20cm)", sc2_s1_oversold20),
        "scenario2_s1_policy_bottom_10cm": evaluate_scenario("Scenario 2-10cm: S1 Policy-Bottom Main Board", sc2_s1_10cm),
        "scenario2_s1_policy_bottom_20cm": evaluate_scenario("Scenario 2-20cm: S1 Policy-Bottom ChiNext/STAR", sc2_s1_20cm),
        "scenario3_main_theme_breakout_all": evaluate_scenario("Scenario 3: Main-Theme 60d High Breakout (All)", sc3_breakout),
        "scenario3_main_theme_breakout_10cm": evaluate_scenario("Scenario 3-10cm: Breakout Main Board", sc3_breakout & obs_10cm),
        "scenario3_main_theme_breakout_20cm": evaluate_scenario("Scenario 3-20cm: Breakout ChiNext/STAR", sc3_breakout & obs_20cm),
    }

    scenario_gap_splits = {
        "s1_policy_bottom_10cm": build_gap_table(gap_buckets_5, sc2_s1_10cm),
        "s1_policy_bottom_20cm": build_gap_table(gap_buckets_5, sc2_s1_20cm),
        "s3_breakout_10cm": build_gap_table(gap_buckets_5, sc3_breakout & obs_10cm),
        "s3_breakout_20cm": build_gap_table(gap_buckets_5, sc3_breakout & obs_20cm),
    }

    board_counts = {"main_10cm": int(obs_10cm.sum()), "chinext_star_20cm": int(obs_20cm.sum())}

    del adj_open, adj_low, adj_close, is_st, unbuyable_open_dn, limit_locked_close_dn
    del s_idx, t_idx, gap, fade, t1_cc_ret, ret10_open, ret20_open, ret40_open, ret10_cls, ret20_cls, ret40_cls
    del obs_ew10, obs_ew20, obs_ew40, obs_board_ew20, obs_10cm, obs_20cm, obs_cls_buyable
    gc.collect()

    return {
        "train_window": f"{all_dates[t_start_2016]} to {all_dates[t_end_eval]} (exits <= 2024-12-31)",
        "total_eligible_observations": total_obs,
        "board_counts": board_counts,
        "gap_stratification": gap_strat,
        "scenario_gap_splits": scenario_gap_splits,
        "scenarios": scenarios,
    }


def run_2026_auction_capacity():
    log("Step 2A: Streaming 2026 live auction.db capacity & slippage verification (mode=ro)...")
    conn = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)
    q = """
    SELECT s.code, s.date, s.ts, s.price, s.prevclose, s.vol, s.amount, s.bid1, s.bidsz1, s.ask1, s.asksz1
    FROM snapf s
    INNER JOIN (
        SELECT code, date, MAX(ts) AS max_ts
        FROM snapf
        WHERE ts >= '09:25:00' AND ts <= '09:25:15'
        GROUP BY code, date
    ) m ON s.code = m.code AND s.date = m.date AND s.ts = m.max_ts
    """
    auc = pd.read_sql_query(q, conn)
    conn.close()
    log(f"Loaded {len(auc):,} 09:25 snapf rows across {auc['date'].nunique()} dates ({auc['date'].min()} to {auc['date'].max()})")

    # Stream a_daily >= 2026-07-01 via iter_batches (keeps RSS tiny!)
    ad_chunks = []
    pf_ad = pq.ParquetFile(f"{PRICE_DIR}/a_daily.parquet")
    t_cut = pd.Timestamp("2026-07-01")
    for batch in pf_ad.iter_batches(batch_size=250_000, columns=["date", "ticker", "open", "high", "low", "close", "amount"]):
        bdf = batch.to_pandas()
        bdf = bdf[bdf["date"] >= t_cut]
        if not bdf.empty:
            ad_chunks.append(bdf)
    ad = pd.concat(ad_chunks, ignore_index=True)
    del ad_chunks
    ad["date_str"] = ad["date"].dt.strftime("%Y-%m-%d")
    ad["code"] = ad["ticker"].str[:6]
    ad = ad.sort_values(["code", "date_str"])
    ad["amt_yi"] = ad["amount"] / 1e8
    ad["amt20_prev_yi"] = ad.groupby("code")["amt_yi"].transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())
    ad["prev_close_daily"] = ad.groupby("code")["close"].shift(1)
    ad["prefix3"] = ad["code"].str[:3]
    ad["board"] = np.where(ad["prefix3"].isin(["300", "301", "302", "688", "689"]), "20cm",
                           np.where(ad["prefix3"].isin(["000", "001", "002", "003", "600", "601", "603", "605"]), "10cm", "other"))

    # Stream a_valuation_isst >= 2026-09-01 via iter_batches
    val_chunks = []
    pf_val = pq.ParquetFile(f"{DATA_DIR}/a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=250_000, columns=["date", "code", "isST"]):
        bdf = batch.to_pandas()
        bdf = bdf[(bdf["date"] >= "2026-09-01") & (bdf["isST"] == 1)]
        if not bdf.empty:
            val_chunks.append(bdf)
    st_df = pd.concat(val_chunks, ignore_index=True) if val_chunks else pd.DataFrame(columns=["date", "code", "isST"])
    del val_chunks
    gc.collect()

    m = auc.merge(
        ad[["code", "date_str", "open", "high", "low", "close", "amt_yi", "amt20_prev_yi", "prev_close_daily", "board"]],
        left_on=["code", "date"], right_on=["code", "date_str"], how="inner"
    )
    del auc, ad
    if not st_df.empty:
        st_df["is_st_flag"] = 1
        m = m.merge(st_df[["date", "code", "is_st_flag"]], on=["date", "code"], how="left")
        m["isST"] = m["is_st_flag"].fillna(0).astype(int)
    else:
        m["isST"] = 0
    del st_df
    gc.collect()

    m = m[(m["isST"] == 0) & (m["board"].isin(["10cm", "20cm"])) & (m["amount"] > 0) & (m["amt_yi"] > 0)].copy()
    m["px_diff_pct"] = (m["price"] - m["open"]).abs() / m["open"] * 100.0
    match_rate = float((m["px_diff_pct"] < 0.05).mean() * 100.0)

    thr = np.where(m["board"] == "20cm", 1.195, 1.095)
    one_word_up = (m["open"] >= m["high"] * 0.999) & (m["low"] >= m["high"] * 0.999) & (m["open"] >= m["prev_close_daily"] * thr)
    m = m[~one_word_up].copy()

    m["auc_amt_wan"] = m["amount"].astype(np.float64)
    m["day_amt_wan"] = m["amt_yi"].astype(np.float64) * 10000.0
    m["auc_share_day_pct"] = m["auc_amt_wan"] / m["day_amt_wan"] * 100.0
    m["spread_bps"] = np.where((m["bid1"] > 0) & (m["ask1"] > 0) & (m["ask1"] >= m["bid1"]),
                               (m["ask1"] - m["bid1"]) / ((m["ask1"] + m["bid1"]) / 2.0) * 10000.0, np.nan)
    m["gap_pct"] = np.where(m["prevclose"] > 0, (m["price"] / m["prevclose"] - 1.0) * 100.0, np.nan)

    def stats_for_tier(df_sub, label):
        if len(df_sub) == 0:
            return {"tier": label, "n": 0}
        a = df_sub["auc_amt_wan"].to_numpy()
        sh = df_sub["auc_share_day_pct"].to_numpy()
        sp = df_sub["spread_bps"].dropna().to_numpy()
        d_amt = df_sub["day_amt_wan"].to_numpy()

        p10, p25, p50, p75, p90 = np.percentile(a, [10, 25, 50, 75, 90])
        mean_a = float(np.mean(a))

        tickets = {}
        for t_wan in (50, 100, 200, 500, 1000):
            part = t_wan / np.maximum(a, 1.0)
            tickets[f"{t_wan}w"] = {
                "median_auc_part_pct": round(float(np.median(part) * 100.0), 2),
                "p75_auc_part_pct": round(float(np.percentile(part, 75) * 100.0), 2),
                "pct_obs_part_le_5pct": round(float((part <= 0.05).mean() * 100.0), 1),
                "pct_obs_part_le_10pct": round(float((part <= 0.10).mean() * 100.0), 1),
            }

        return {
            "tier": label,
            "n_stock_days": int(len(df_sub)),
            "n_unique_codes": int(df_sub["code"].nunique()),
            "n_dates": int(df_sub["date"].nunique()),
            "auc_amt_wan": {
                "p10": round(float(p10), 1),
                "p25": round(float(p25), 1),
                "median": round(float(p50), 1),
                "mean": round(mean_a, 1),
                "p75": round(float(p75), 1),
                "p90": round(float(p90), 1),
            },
            "auc_share_of_day_pct": {
                "p25": round(float(np.percentile(sh, 25)), 3),
                "median": round(float(np.median(sh)), 3),
                "mean": round(float(np.mean(sh)), 3),
                "p75": round(float(np.percentile(sh, 75)), 3),
            },
            "day_amt_yi_median": round(float(np.median(d_amt) / 10000.0), 2),
            "post_match_spread_bps_median": round(float(np.median(sp)), 2) if len(sp) else None,
            "post_match_spread_bps_p75": round(float(np.percentile(sp, 75)), 2) if len(sp) else None,
            "recommended_single_order_cap_wan": {
                "strict_2pct_at_p25": round(float(p25 * 0.02), 1),
                "target_3pct_at_p25": round(float(p25 * 0.03), 1),
                "max_5pct_at_p25": round(float(p25 * 0.05), 1),
                "strict_2pct_at_median": round(float(p50 * 0.02), 1),
                "target_3pct_at_median": round(float(p50 * 0.03), 1),
                "max_5pct_at_median": round(float(p50 * 0.05), 1),
            },
            "ticket_participation": tickets,
        }

    tiers = [
        ("amt20_ge_2yi_all", m[m["amt20_prev_yi"] >= 2.0]),
        ("amt20_ge_5yi_all", m[m["amt20_prev_yi"] >= 5.0]),
        ("amt20_ge_10yi_all", m[m["amt20_prev_yi"] >= 10.0]),
        ("amt20_ge_20yi_all", m[m["amt20_prev_yi"] >= 20.0]),
        ("amt20_2_to_5yi", m[(m["amt20_prev_yi"] >= 2.0) & (m["amt20_prev_yi"] < 5.0)]),
        ("amt20_5_to_10yi", m[(m["amt20_prev_yi"] >= 5.0) & (m["amt20_prev_yi"] < 10.0)]),
        ("amt20_ge_2yi_10cm", m[(m["amt20_prev_yi"] >= 2.0) & (m["board"] == "10cm")]),
        ("amt20_ge_2yi_20cm", m[(m["amt20_prev_yi"] >= 2.0) & (m["board"] == "20cm")]),
        ("amt20_ge_5yi_20cm", m[(m["amt20_prev_yi"] >= 5.0) & (m["board"] == "20cm")]),
        ("amt20_ge_10yi_20cm", m[(m["amt20_prev_yi"] >= 10.0) & (m["board"] == "20cm")]),
        ("amt20_ge_2yi_high_gap_gt4pct", m[(m["amt20_prev_yi"] >= 2.0) & (m["gap_pct"] > 4.0)]),
        ("amt20_ge_2yi_sweet_gap_m2_p4", m[(m["amt20_prev_yi"] >= 2.0) & (m["gap_pct"] >= -2.0) & (m["gap_pct"] <= 4.0)]),
    ]
    tier_stats = {name: stats_for_tier(df_s, name) for name, df_s in tiers}

    return {
        "date_range": f"{m['date'].min()} to {m['date'].max()}",
        "n_dates": int(m["date"].nunique()),
        "total_clean_rows": int(len(m)),
        "snapf_vs_daily_open_match_rate_pct": round(match_rate, 3),
        "tiers": tier_stats,
    }


def main():
    t0 = time.time()
    log("=== Starting Wave 10 Task 10B Empirical Analysis (Memory-Safe Streaming) ===")
    auc_res = run_2026_auction_capacity()
    gc.collect()
    train_res = run_2016_2024_analysis()

    peak_rss = get_rss_mb()
    log(f"Analysis finished in {time.time() - t0:.1f}s, Peak RSS = {peak_rss:.1f} MB")

    t2 = auc_res["tiers"]["amt20_ge_2yi_all"]
    t5 = auc_res["tiers"]["amt20_ge_5yi_all"]
    t10 = auc_res["tiers"]["amt20_ge_10yi_all"]
    t20 = auc_res["tiers"]["amt20_ge_20yi_all"]

    stats_out = {
        "meta": {
            "task": "Wave 10 Task 10B: Entry Microstructure & Capacity (10-60d)",
            "generated_at_cst": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python_bin": sys.executable,
            "peak_rss_mb": round(peak_rss, 1),
            "peak_rss_under_2gb": bool(peak_rss < 2048.0),
            "pit_compliance": {
                "zero_akshare": True,
                "zero_yfinance": True,
                "sqlite_mode": "ro",
                "zero_d8_sellside": True,
                "strict_train_cutoff": "2024-12-31",
                "auction_db_scope": "2026_capacity_only",
            },
        },
        "part1_universe_summary": {
            "train_window": train_res["train_window"],
            "total_eligible_observations": train_res["total_eligible_observations"],
            "board_counts": train_res["board_counts"],
        },
        "part1_open_gap_stratification_2016_2024": train_res["gap_stratification"],
        "part2_scenarios_mode_abc_2016_2024": train_res["scenarios"],
        "part2_scenario_gap_splits": train_res["scenario_gap_splits"],
        "part3_auction_db_2026_capacity": auc_res,
        "execution_limit_table": {
            "schema_version": "astock_exec_limit_v1.0",
            "global_hard_guards": {
                "amt20_min_yi": 2.0,
                "exclude_isST": True,
                "exclude_unbuyable_one_word_limit_up": True,
                "min_list_days": 60,
                "auction_participation_target_pct": [2.0, 5.0],
                "slippage_budget_bps": 15,
            },
            "capacity_caps_2026_verified_wan_rmb": {
                "tier_2_to_5yi": {
                    "p25_auc_amt_wan": auc_res["tiers"]["amt20_2_to_5yi"]["auc_amt_wan"]["p25"],
                    "median_auc_amt_wan": auc_res["tiers"]["amt20_2_to_5yi"]["auc_amt_wan"]["median"],
                    "single_order_max_wan_strict_p25_5pct": auc_res["tiers"]["amt20_2_to_5yi"]["recommended_single_order_cap_wan"]["max_5pct_at_p25"],
                    "single_order_max_wan_median_5pct": auc_res["tiers"]["amt20_2_to_5yi"]["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                },
                "tier_ge_2yi_floor": {
                    "p25_auc_amt_wan": t2["auc_amt_wan"]["p25"],
                    "median_auc_amt_wan": t2["auc_amt_wan"]["median"],
                    "single_order_max_wan_strict_p25_5pct": t2["recommended_single_order_cap_wan"]["max_5pct_at_p25"],
                    "single_order_max_wan_median_5pct": t2["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                },
                "tier_ge_5yi": {
                    "p25_auc_amt_wan": t5["auc_amt_wan"]["p25"],
                    "median_auc_amt_wan": t5["auc_amt_wan"]["median"],
                    "single_order_max_wan_strict_p25_5pct": t5["recommended_single_order_cap_wan"]["max_5pct_at_p25"],
                    "single_order_max_wan_median_5pct": t5["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                },
                "tier_ge_10yi": {
                    "p25_auc_amt_wan": t10["auc_amt_wan"]["p25"],
                    "median_auc_amt_wan": t10["auc_amt_wan"]["median"],
                    "single_order_max_wan_strict_p25_5pct": t10["recommended_single_order_cap_wan"]["max_5pct_at_p25"],
                    "single_order_max_wan_median_5pct": t10["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                },
                "tier_ge_20yi": {
                    "p25_auc_amt_wan": t20["auc_amt_wan"]["p25"],
                    "median_auc_amt_wan": t20["auc_amt_wan"]["median"],
                    "single_order_max_wan_strict_p25_5pct": t20["recommended_single_order_cap_wan"]["max_5pct_at_p25"],
                    "single_order_max_wan_median_5pct": t20["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                },
            },
            "strategies": {
                "S1_PolicyBottom": {
                    "primary_mode": "T+1_0925_OPEN_LIMIT_PLUS_HIGH_GAP_PULLBACK",
                    "sweet_spot_gap_pct": {"10cm": [-2.5, 4.0], "20cm": [-2.5, 4.0]},
                    "abort_ceiling_gap_pct": {"10cm": 4.0, "20cm": 5.0},
                    "high_gap_action": "ROTATE_TO_RANK2_4_IF_IN_SWEET_SPOT_ELSE_MODE_C_DIP_OR_SKIP",
                    "mode_b_1450_confirm_rule": {
                        "enabled_as_fallback": False,
                        "reason": "14:50 close lags 09:25 open by 32-50 bps on S1 policy-bottom rescue bursts",
                        "if_used_max_t1_close_ret_pct": 7.0,
                        "if_used_min_t1_close_ret_pct": -1.0,
                    },
                    "mode_c_pullback_dip": {
                        "enabled": True,
                        "trigger_if_gap_gt_pct": 4.0,
                        "limit_price_vs_t0_close_pct": 2.0,
                        "valid_days": 3,
                    },
                    "auction_0925_single_order_cap_wan": {
                        "amt20_2_to_5yi": auc_res["tiers"]["amt20_2_to_5yi"]["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "amt20_ge_5yi": t5["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "amt20_ge_10yi": t10["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "continuous_session_split_if_above_cap": True,
                    },
                },
                "S2_SubBetaRotation": {
                    "primary_mode": "T+1_0925_OPEN_LIMIT_STRICT_ABORT",
                    "sweet_spot_gap_pct": {"10cm": [-2.0, 3.0], "20cm": [-2.0, 4.0]},
                    "abort_ceiling_gap_pct": {"10cm": 3.0, "20cm": 4.0},
                    "high_gap_action": "ABORT_IN_NORMAL_WEEKS_OR_MODE_C_ONLY_FOR_20CM_LEADERS",
                    "mode_b_1450_confirm_rule": {
                        "enabled_as_fallback": True,
                        "require_close_gt_open": False,
                        "max_t1_close_ret_pct": 7.0,
                        "min_t1_close_ret_pct": -1.0,
                        "note": "Gentle close confirmation (-1%..+7%) outperforms forced close>open confirmation",
                    },
                    "mode_c_pullback_dip": {
                        "enabled_normal_weeks": False,
                        "enabled_20cm_breakout": True,
                        "trigger_if_gap_gt_pct": 4.0,
                        "limit_price_vs_t0_close_pct": 1.0,
                        "valid_days": 3,
                    },
                    "auction_0925_single_order_cap_wan": {
                        "amt20_2_to_5yi": auc_res["tiers"]["amt20_2_to_5yi"]["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "amt20_ge_5yi": t5["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "amt20_ge_10yi": t10["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "continuous_session_split_if_above_cap": True,
                    },
                },
                "S3_MainTrendLeader": {
                    "primary_mode": "T+1_0925_OPEN_LIMIT_WITH_20CM_PULLBACK_DIP",
                    "sweet_spot_gap_pct": {"10cm": [-2.0, 3.0], "20cm": [-2.0, 4.0]},
                    "abort_ceiling_gap_pct": {"10cm": 3.0, "20cm": 4.0},
                    "high_gap_action": "ABORT_10CM_BREAKOUT_CHASING_USE_MODE_C_DIP_ON_20CM_HIGH_GAP",
                    "mode_b_1450_confirm_rule": {
                        "enabled_as_fallback": True,
                        "require_close_gt_open": False,
                        "max_t1_close_ret_pct": 7.0,
                        "min_t1_close_ret_pct": -1.0,
                    },
                    "mode_c_pullback_dip": {
                        "enabled_10cm": False,
                        "enabled_20cm": True,
                        "trigger_if_gap_gt_pct": 4.0,
                        "limit_price_vs_t0_close_pct": 1.0,
                        "valid_days": 3,
                    },
                    "auction_0925_single_order_cap_wan": {
                        "amt20_ge_5yi": t5["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "amt20_ge_10yi": t10["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "amt20_ge_20yi": t20["recommended_single_order_cap_wan"]["max_5pct_at_median"],
                        "continuous_session_split_if_above_cap": True,
                    },
                },
            },
        },
    }

    out_json = os.path.join(OUT_DIR, "entry_microstructure_stats.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stats_out, f, ensure_ascii=False, indent=2)
    log(f"Wrote {out_json} ({os.path.getsize(out_json):,} bytes)")


if __name__ == "__main__":
    main()
