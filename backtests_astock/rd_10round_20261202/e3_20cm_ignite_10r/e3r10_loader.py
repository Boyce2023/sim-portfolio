#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v2_loader.py
Strictly causal 8-year PIT data loader for Engine 3 V2:
- All 10cm/20cm (a_daily + a_delisted_daily, 2017-06-01 .. 2026-12-02)
- All 30cm BSE (bj_daily, strictly 2021-11-15 .. 2026-09-08, zero old NEEQ Select tier)
- Strictly PIT valuation/ST, 90d toxic & 10d regulatory shields, LHB, hr10_pit
- Canonical Theme Matrix (T x K_themes): returns, ranks, ZT density, persistence streak,
  dragon streak, dragon hr10_pit, dragon Wave 2, dragon yizi, peer confirmation
Zero yfinance (D12). Zero a_concept_live_snapshot. All SQLite strictly ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import pickle
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from e3r10_themes import build_pit_theme_universe_and_events

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
BJ_PARQ = DATA_DIR / "cn_hk_price_db/bj_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
LHB_BUY_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
DMP_V2_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
DMP_2000_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
CAL_BENCH_PARQ = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline/cal_benchmarks.parquet"

BJ_OPEN_DATE = "2021-11-15"
BJ_MAX_DATE = "2026-09-08"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
REG_INC = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")


def classify_board_id(ticker: str) -> int:
    """1=Mainboard (60/00/302), 2=ChiNext (300/301), 3=STAR (688/689), 4=BSE 30cm (BJ), 0=Exclude."""
    if ticker.endswith(".BJ"):
        return 4
    c = ticker[:6]
    if c.startswith(("688", "689")):
        return 3
    if c.startswith(("300", "301")):
        return 2
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "004", "302")):
        return 1
    return 0


def round2_arr(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).max().to_numpy(dtype=np.float32)


def rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).min().to_numpy(dtype=np.float32)


def rolling_mean(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).sum().to_numpy(dtype=np.float32)


def load_e3r10_data(
    start_slice: str = "2019-05-01",
    end_cutoff: str | None = "2026-12-01",
    use_cache: bool = True,
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"trunc_{end_cutoff}" if end_cutoff else "full"
    cache_path = CACHE_DIR / f"e3r10_pit_{tag}.pkl"
    if use_cache and cache_path.exists():
        t_c = time.time()
        with open(cache_path, "rb") as f:
            obj = pickle.load(f)
        print(f"[E3V2 Loader Cache Hit] {cache_path.name} in {time.time() - t_c:.2f}s", flush=True)
        return obj

    t0 = time.time()
    print(f"[E3V2 Loader 1/6] Loading a_daily + a_delisted_daily + bj_daily (cutoff={end_cutoff})...", flush=True)
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    frames = []
    prior_counts: dict[str, int] = {}
    t_cut = pd.Timestamp(start_slice)
    t_end = pd.Timestamp(end_cutoff) if end_cutoff else pd.Timestamp("2099-12-31")
    t_bj_open = pd.Timestamp(BJ_OPEN_DATE)

    for p in (AD_PARQ, DELIST_PARQ, BJ_PARQ):
        is_bj_file = (p == BJ_PARQ)
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=500_000, columns=cols):
            df_b = batch.to_pandas()
            b_ids = np.array([classify_board_id(t) for t in df_b["ticker"].to_numpy()], dtype=np.int8)
            df_b = df_b[b_ids > 0]
            if df_b.empty:
                continue
            if is_bj_file:
                # Strict BSE opening cutoff: zero NEEQ Select tier pre-2021-11-15
                df_b = df_b[(df_b["date"] >= t_bj_open) & (df_b["date"] <= t_end)]
                if not df_b.empty:
                    frames.append(df_b)
            else:
                pre = df_b[df_b["date"] < t_cut]
                if not pre.empty:
                    for k, v in pre["ticker"].value_counts().items():
                        prior_counts[str(k)] = prior_counts.get(str(k), 0) + int(v)
                sub_b = df_b[(df_b["date"] >= t_cut) & (df_b["date"] <= t_end)]
                if not sub_b.empty:
                    frames.append(sub_b)

    sub = pd.concat(frames, ignore_index=True)
    del frames
    sub["date_s"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
    sub = sub.sort_values(["ticker", "date_s"], kind="mergesort").drop_duplicates(["ticker", "date_s"], keep="first").reset_index(drop=True)
    na_q = sub["qfq_factor"].isna() | (sub["qfq_factor"] <= 0)
    if na_q.any():
        sub.loc[na_q, "qfq_factor"] = 1.0
        sub.loc[na_q, "adj_close"] = sub.loc[na_q, "close"]

    dates = np.array(sorted(sub["date_s"].unique()), dtype=str)
    tickers = np.array(sorted(sub["ticker"].unique()), dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype=str)
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    board_id = np.array([classify_board_id(t) for t in tickers], dtype=np.int8)
    bj_c6_set = {str(codes[j]) for j in range(N) if board_id[j] == 4}
    valid_c6_set = set(codes.tolist())

    ti = sub["date_s"].map(d2i).to_numpy(dtype=np.int32)
    tj = sub["ticker"].map(t2j).to_numpy(dtype=np.int32)

    def make_mat(val: np.ndarray, dtype=np.float32, fill=np.nan) -> np.ndarray:
        m = np.full((T, N), fill, dtype=dtype)
        m[ti, tj] = val.astype(dtype, copy=False)
        return m

    open_raw = make_mat(sub["open"].to_numpy())
    high_raw = make_mat(sub["high"].to_numpy())
    low_raw = make_mat(sub["low"].to_numpy())
    close_raw = make_mat(sub["close"].to_numpy())
    adj_close = make_mat(sub["adj_close"].to_numpy())
    qfq = make_mat(sub["qfq_factor"].to_numpy())
    vol = make_mat(sub["volume"].to_numpy(), fill=0.0)
    amt = make_mat(sub["amount"].to_numpy(), fill=0.0)
    oshare = make_mat(sub["oshare"].to_numpy())
    turn = make_mat(sub["turn"].to_numpy(), fill=np.nan)
    del sub

    has_trade = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    # Enforce strict BJ window
    bj_cols = (board_id == 4)
    bj_bad_rows = (dates < BJ_OPEN_DATE) | (dates > BJ_MAX_DATE)
    has_trade[np.ix_(bj_bad_rows, bj_cols)] = False

    days_listed = np.zeros((T, N), dtype=np.int32)
    traded_i = (has_trade | (np.isfinite(close_raw) & (close_raw > 0))).astype(np.int32)
    for j, tk in enumerate(tickers):
        days_listed[:, j] = prior_counts.get(str(tk), 0) + np.cumsum(traded_i[:, j])

    adj_open = np.where(has_trade & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    adj_high = np.where(has_trade & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    adj_low = np.where(has_trade & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)
    adj_close_ff = pd.DataFrame(adj_close).ffill().to_numpy(dtype=np.float32)
    prev_adj_c = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_close_ff[:-1]])
    ref_prev_c = prev_adj_c * qfq

    print(f"[E3V2 Loader 2/6] Matrix ({T}x{N}) built in {time.time() - t0:.1f}s. Loading PIT isST & float_mv...", flush=True)
    val = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi"])
    val = val[(val["date"] >= start_slice) & val["ticker"].isin(t2j)]
    if end_cutoff:
        val = val[val["date"] <= end_cutoff]
    v_ti = val["date"].map(d2i).to_numpy()
    v_tj = val["ticker"].map(t2j).to_numpy()
    ok_v = pd.notna(v_ti) & pd.notna(v_tj)
    v_ti, v_tj = v_ti[ok_v].astype(np.int32), v_tj[ok_v].astype(np.int32)

    is_st = np.full((T, N), np.nan, dtype=np.float32)
    is_st[v_ti, v_tj] = val.loc[ok_v, "isST"].to_numpy(dtype=np.float32)
    is_st_bool = (pd.DataFrame(is_st).ffill().fillna(0.0).to_numpy() > 0.5)

    # Also PIT ST flags for BJ from cninfo_notices_5y_pit.db (sec_name containing ST)
    conn_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    q_bj_st = "SELECT sec_code, sec_name, trade_date_avail FROM notices WHERE substr(sec_code,1,2)='92' AND sec_name LIKE '%ST%'"
    if end_cutoff:
        q_bj_st += f" AND trade_date_avail <= '{end_cutoff}'"
    bj_st_df = pd.read_sql_query(q_bj_st, conn_cn)
    for r in bj_st_df.itertuples(index=False):
        jj = c2j.get(str(r.sec_code).zfill(6))
        if jj is None:
            continue
        ti_s = int(np.searchsorted(dates, str(r.trade_date_avail)[:10], side="left"))
        if ti_s < T:
            is_st_bool[ti_s:, jj] = True

    if (not end_cutoff) or (end_cutoff > "2026-11-26"):
        st_json = json.load(open(ST_UNIV_JSON, encoding="utf-8"))
        st_codes = {str(x)[-6:].zfill(6) for x in (st_json.get("codes", st_json) if isinstance(st_json, dict) else st_json)}
        st_mask_j = np.array([c in st_codes for c in codes], dtype=bool)
        post_val = dates > "2026-11-26"
        if post_val.any():
            is_st_bool[post_val, :] |= st_mask_j[None, :]

    float_mv = np.full((T, N), np.nan, dtype=np.float32)
    float_mv[v_ti, v_tj] = val.loc[ok_v, "float_mv_yi"].to_numpy(dtype=np.float32)
    est_fmv = close_raw * oshare / 1e8
    float_mv = np.where(np.isfinite(float_mv) & (float_mv > 0), float_mv, est_fmv).astype(np.float32)
    float_mv = pd.DataFrame(np.where(float_mv > 0, float_mv, np.nan)).ffill().to_numpy(dtype=np.float32)
    del val

    # Price limit bands: 30% for BJ(4), 20% for STAR(3) & ChiNext(2)>=2020-08-24, 10% for Mainboard(1)
    is_30_mat = (board_id[None, :] == 4)
    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    st_lim = np.where(is_30_mat, 0.30, np.where((~is_20_mat) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10)))
    eff_lim = np.where(is_st_bool, st_lim, np.where(is_30_mat, 0.30, np.where(is_20_mat, 0.20, 0.10))).astype(np.float32)

    zt_px = round2_arr(ref_prev_c * (1.0 + eff_lim))
    dt_px = round2_arr(ref_prev_c * (1.0 - eff_lim))
    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    touched_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word = has_trade & (np.abs(high_raw - low_raw) <= 0.005)
    is_one_word_zt = is_zt & is_one_word
    is_zt_open = has_trade & np.isfinite(zt_px) & (open_raw >= zt_px - 0.005)

    streak = np.zeros((T, N), dtype=np.int16)
    cur_s = np.zeros(N, dtype=np.int16)
    for ti_d in range(T):
        tr_m = has_trade[ti_d]
        zt_m = is_zt[ti_d]
        cur_s = np.where(~tr_m, cur_s, np.where(zt_m & (days_listed[ti_d] >= 2), cur_s + 1, 0))
        streak[ti_d] = cur_s

    ret1 = np.where(has_trade & (prev_adj_c > 0), adj_close / prev_adj_c - 1.0, np.nan).astype(np.float32)
    open_gap = np.where(has_trade & (prev_adj_c > 0), adj_open / prev_adj_c - 1.0, np.nan).astype(np.float32)

    print("[E3V2 Loader 3/6] Technicals, market indices (CSI300/CSI1000/BJ_EW) & hr10 chains...", flush=True)
    ma5 = rolling_mean(adj_close_ff, 5, 3)
    ma10 = rolling_mean(adj_close_ff, 10, 5)
    ma20 = rolling_mean(adj_close_ff, 20, 10)
    r3 = adj_close_ff / np.vstack([np.full((3, N), np.nan, dtype=np.float32), adj_close_ff[:-3]]) - 1.0
    r5 = adj_close_ff / np.vstack([np.full((5, N), np.nan, dtype=np.float32), adj_close_ff[:-5]]) - 1.0
    r10 = adj_close_ff / np.vstack([np.full((10, N), np.nan, dtype=np.float32), adj_close_ff[:-10]]) - 1.0
    r20 = adj_close_ff / np.vstack([np.full((20, N), np.nan, dtype=np.float32), adj_close_ff[:-20]]) - 1.0

    hi60 = rolling_max(np.where(has_trade, adj_high, np.nan), 60)
    lo60 = rolling_min(np.where(has_trade, adj_low, np.nan), 60)
    pos60 = np.where(hi60 > lo60, (adj_close_ff - lo60) / (hi60 - lo60), 0.5).astype(np.float32)
    hi120 = rolling_max(np.where(has_trade, adj_high, np.nan), 120)
    lo120 = rolling_min(np.where(has_trade, adj_low, np.nan), 120)
    pos120 = np.where(hi120 > lo120, (adj_close_ff - lo120) / (hi120 - lo120), 0.5).astype(np.float32)
    hi20 = rolling_max(np.where(has_trade, adj_high, np.nan), 20)
    lo20 = rolling_min(np.where(has_trade, adj_low, np.nan), 20)
    pos20 = np.where(hi20 > lo20, (adj_close_ff - lo20) / (hi20 - lo20), 0.5).astype(np.float32)

    vol_nan = np.where(has_trade, vol, np.nan)
    ma5_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), rolling_mean(vol_nan, 5, 3)[:-1]])
    ma20_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), rolling_mean(vol_nan, 20, 5)[:-1]])
    prev_vol = np.vstack([np.full((1, N), np.nan, dtype=np.float32), vol[:-1]])
    vol_prev_ratio = np.where(has_trade & (prev_vol > 0), vol / prev_vol, np.nan).astype(np.float32)
    vol_ma5_ratio = np.where(has_trade & (ma5_vol_prev > 0), vol / ma5_vol_prev, np.nan).astype(np.float32)
    vol_ma20_ratio = np.where(has_trade & (ma20_vol_prev > 0), vol / ma20_vol_prev, np.nan).astype(np.float32)

    amt_nan = np.where(has_trade, amt, np.nan)
    amt_ma5 = rolling_mean(amt_nan, 5, 2)
    zt_cnt_60d = rolling_sum(is_zt.astype(np.float32), 60)

    rng_t = np.maximum(high_raw - low_raw, 1e-6)
    clv = np.where(has_trade, (close_raw - low_raw) / rng_t, 0.5).astype(np.float32)
    upper_shadow = np.where(has_trade, (high_raw - np.maximum(open_raw, close_raw)) / rng_t, 0.0).astype(np.float32)

    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6) & np.isfinite(ret1)
    a_non_st = non_st_tr & (board_id[None, :] != 4)
    n_active_a = np.maximum(1, np.sum(a_non_st, axis=1))
    mkt_ew_ret = np.sum(np.where(a_non_st, ret1, 0.0), axis=1) / n_active_a
    mkt_zt_tot = np.sum(is_zt & a_non_st, axis=1)
    mkt_dt_tot = np.sum(is_dt & a_non_st, axis=1)
    mkt_amt = np.nansum(np.where(has_trade & (board_id[None, :] != 4), amt, 0.0), axis=1) / 1e8
    is_zb = has_trade & (~is_st_bool) & touched_zt & (~is_zt)
    zt_20_cnt = np.sum(is_zt & a_non_st & is_20_mat, axis=1).astype(np.int16)
    zt_10_cnt = np.sum(is_zt & a_non_st & (~is_20_mat), axis=1).astype(np.int16)
    zb_20_cnt = np.sum(is_zb & a_non_st & is_20_mat, axis=1).astype(np.int16)
    zb_all_cnt = np.sum(is_zb & a_non_st, axis=1).astype(np.int16)
    mkt_zb_rate = zb_all_cnt / np.maximum(1.0, mkt_zt_tot + zb_all_cnt)
    max_streak_mkt = np.max(np.where(a_non_st, streak, 0), axis=1).astype(np.int16)
    yest_zt20_open_prem = np.zeros(T, dtype=np.float32)
    yest_zt20_close_prem = np.zeros(T, dtype=np.float32)
    yest_zt20_wr = np.full(T, 0.5, dtype=np.float32)
    yest_zt10_open_prem = np.zeros(T, dtype=np.float32)
    yest_zt10_close_prem = np.zeros(T, dtype=np.float32)
    for ti_d in range(1, T):
        m20 = a_non_st[ti_d - 1] & is_20_mat[ti_d - 1] & is_zt[ti_d - 1] & (~is_one_word_zt[ti_d - 1]) & has_trade[ti_d]
        if m20.any():
            op20 = open_gap[ti_d, m20]
            cl20 = ret1[ti_d, m20]
            yest_zt20_open_prem[ti_d] = float(np.nanmean(op20)) if np.isfinite(op20).any() else 0.0
            yest_zt20_close_prem[ti_d] = float(np.nanmean(cl20)) if np.isfinite(cl20).any() else 0.0
            yest_zt20_wr[ti_d] = float(np.nanmean(cl20 > 0)) if np.isfinite(cl20).any() else 0.5
        m10 = a_non_st[ti_d - 1] & (~is_20_mat[ti_d - 1]) & is_zt[ti_d - 1] & (~is_one_word_zt[ti_d - 1]) & has_trade[ti_d]
        if m10.any():
            op10 = open_gap[ti_d, m10]
            cl10 = ret1[ti_d, m10]
            yest_zt10_open_prem[ti_d] = float(np.nanmean(op10)) if np.isfinite(op10).any() else 0.0
            yest_zt10_close_prem[ti_d] = float(np.nanmean(cl10)) if np.isfinite(cl10).any() else 0.0

    # BJ Equal Weight Daily Return & Index (days_listed >= 10)
    bj_tr = has_trade & (~is_st_bool) & (board_id[None, :] == 4) & (days_listed >= 10) & np.isfinite(ret1)
    n_active_bj = np.sum(bj_tr, axis=1)
    bj_ew_ret = np.where(n_active_bj > 0, np.sum(np.where(bj_tr, ret1, 0.0), axis=1) / np.maximum(1, n_active_bj), 0.0)
    bj_ew_idx = np.cumprod(1.0 + np.nan_to_num(bj_ew_ret, nan=0.0))
    bj_ew_r5 = pd.Series(bj_ew_idx).pct_change(5).fillna(0.0).to_numpy(dtype=np.float64)

    # CSI300 / CSI1000 / CHINEXT / STAR50 / SH_A / SZ_A (strictly from dmp_v2 up to end_cutoff)
    dmp_v2 = pd.read_parquet(DMP_V2_PARQ, columns=["date", "sh_comp_close", "csi300_close", "csi1000_close", "chinext_close", "star50_close"])
    dmp_v2["date"] = dmp_v2["date"].astype(str).str[:10]
    if end_cutoff:
        dmp_v2 = dmp_v2[dmp_v2["date"] <= end_cutoff]
    dmp_v2 = dmp_v2.set_index("date").reindex(dates)
    idx_5y = json.load(open(IDX_5Y_JSON, encoding="utf-8"))

    csi300_c = dmp_v2["csi300_close"].to_numpy(dtype=np.float64)
    csi1000_c = dmp_v2["csi1000_close"].to_numpy(dtype=np.float64)
    chinext_c = pd.Series(dmp_v2["chinext_close"].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy(dtype=np.float64)
    star50_c = pd.Series(dmp_v2["star50_close"].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy(dtype=np.float64)
    sh_a_idx = np.full(T, np.nan, dtype=np.float64)
    sz_a_idx = np.full(T, np.nan, dtype=np.float64)
    sh_comp = dmp_v2["sh_comp_close"].to_numpy(dtype=np.float64)

    for ti_d, ds_str in enumerate(dates):
        if not np.isfinite(csi300_c[ti_d]) and ds_str in idx_5y.get("sh000300", {}):
            csi300_c[ti_d] = float(idx_5y["sh000300"][ds_str])
        if ds_str in idx_5y.get("sh000002", {}):
            sh_a_idx[ti_d] = float(idx_5y["sh000002"][ds_str])
        if ds_str in idx_5y.get("sz399107", {}):
            sz_a_idx[ti_d] = float(idx_5y["sz399107"][ds_str])

    csi300_c = pd.Series(csi300_c).ffill().bfill().to_numpy(dtype=np.float64)
    csi1000_c = pd.Series(csi1000_c).ffill().bfill().to_numpy(dtype=np.float64)
    csi300_r5 = pd.Series(csi300_c).pct_change(5).fillna(0.0).to_numpy(dtype=np.float64)

    sh_comp_s = pd.Series(sh_comp).ffill().bfill().to_numpy(dtype=np.float64)
    ew_idx = np.cumprod(1.0 + np.nan_to_num(mkt_ew_ret, nan=0.0))
    first_sha = int(np.where(np.isfinite(sh_a_idx))[0][0]) if np.isfinite(sh_a_idx).any() else T
    if 0 < first_sha < T:
        sh_a_idx[:first_sha] = sh_comp_s[:first_sha] * (sh_a_idx[first_sha] / max(sh_comp_s[first_sha], 1e-6))
    first_sza = int(np.where(np.isfinite(sz_a_idx))[0][0]) if np.isfinite(sz_a_idx).any() else T
    if 0 < first_sza < T:
        sz_a_idx[:first_sza] = ew_idx[:first_sza] * (sz_a_idx[first_sza] / max(ew_idx[first_sza], 1e-6))
    sh_a_idx = pd.Series(sh_a_idx).ffill().bfill().to_numpy(dtype=np.float64)
    sz_a_idx = pd.Series(sz_a_idx).ffill().bfill().to_numpy(dtype=np.float64)

    print("[E3V2 Loader 4/6] Loading PIT Reg/Tox notices & cninfo severe abnormal notices...", flush=True)
    tox_dt_by_code: dict[str, np.ndarray] = {}
    reg_dt_by_code: dict[str, np.ndarray] = {}
    cn_sev_by_code: dict[str, set[str]] = defaultdict(set)
    tox_tmp = defaultdict(list)
    reg_tmp = defaultdict(list)

    for c6, pub_cst, title in conn_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices"):
        ti_s = str(title or "")
        c6z = str(c6).zfill(6)
        pub_s = str(pub_cst or "")[:19]
        if not pub_s or (end_cutoff and pub_s[:10] > end_cutoff):
            continue
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(pub_s)
        if "严重异常波动" in ti_s and ("可转债" not in ti_s and "可转换公司债券" not in ti_s):
            cn_sev_by_code[c6z].add(pub_s[:10])
    q_nm = "SELECT sec_code, sec_name, MAX(pub_datetime_cst) as mx FROM notices"
    if end_cutoff:
        q_nm += f" WHERE substr(pub_datetime_cst,1,10) <= '{end_cutoff}'"
    q_nm += " GROUP BY sec_code"
    code_name_map: dict[str, str] = {}
    for c6_n, snm, _ in conn_cn.execute(q_nm):
        if snm:
            code_name_map[str(c6_n).zfill(6)] = str(snm).strip()
    conn_cn.close()

    rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        c6z = str(r.sec_code).zfill(6)
        pub_s = str(r.pub_datetime_cst or "")[:19]
        ti_s = str(r.title or "")
        if not pub_s or (end_cutoff and pub_s[:10] > end_cutoff):
            continue
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(pub_s)
    del rtx

    for c6, lst in tox_tmp.items():
        tox_dt_by_code[c6] = np.array(sorted(set(lst)), dtype=str)
    for c6, lst in reg_tmp.items():
        reg_dt_by_code[c6] = np.array(sorted(set(lst)), dtype=str)

    print("[E3V2 Loader 5/6] Building strict PIT theme universe & new-addition events...", flush=True)
    th_pkg = build_pit_theme_universe_and_events(dates, valid_c6_set, bj_c6_set, end_cutoff=end_cutoff)
    themes = th_pkg["themes"]
    K = len(themes)
    th2k = {th: k for k, th in enumerate(themes)}

    # Build (N, K) earliest available ti matrix (and separate non-KPL / MAINOP / IR earliest matrices)
    INF_TI = 999999
    theme_avail_ti = np.full((N, K), INF_TI, dtype=np.int32)
    theme_src_mask = np.zeros((N, K), dtype=np.int8)  # bit 1=KPL, 2=IR, 4=MAINOP
    for (c6, th), av_ti in th_pkg["link_earliest"].items():
        jj = c2j.get(c6)
        kk = th2k.get(th)
        if jj is not None and kk is not None:
            if av_ti < theme_avail_ti[jj, kk]:
                theme_avail_ti[jj, kk] = av_ti
    for (c6, th, src), av_ti in th_pkg["link_src_earliest"].items():
        jj = c2j.get(c6)
        kk = th2k.get(th)
        if jj is not None and kk is not None:
            bit = 1 if src == "KPL" else (4 if src == "MAINOP" else 2)
            theme_src_mask[jj, kk] |= bit

    print(f"[E3V2 Loader 6/6] Computing Daily Theme Persistence & Dragon State ({T}x{K})...", flush=True)
    th_ew_r1 = np.full((T, K), np.nan, dtype=np.float32)
    th_ew_r3 = np.full((T, K), np.nan, dtype=np.float32)
    th_ew_r5 = np.full((T, K), np.nan, dtype=np.float32)
    th_ew_r10 = np.full((T, K), np.nan, dtype=np.float32)
    th_rk_r1 = np.full((T, K), 0.5, dtype=np.float32)
    th_rk_r3 = np.full((T, K), 0.5, dtype=np.float32)
    th_rk_r5 = np.full((T, K), 0.5, dtype=np.float32)
    th_rk_r10 = np.full((T, K), 0.5, dtype=np.float32)

    th_zt_cnt = np.zeros((T, K), dtype=np.int16)
    th_20cm_zt_cnt = np.zeros((T, K), dtype=np.int16)
    th_10cm_zt_cnt = np.zeros((T, K), dtype=np.int16)
    th_zb_cnt = np.zeros((T, K), dtype=np.int16)
    th_zt_3d = np.zeros((T, K), dtype=np.int16)
    th_zt_5d = np.zeros((T, K), dtype=np.int16)
    th_hot_days_5d = np.zeros((T, K), dtype=np.int16)
    th_hot_streak = np.zeros((T, K), dtype=np.int16)

    th_dragon_streak = np.zeros((T, K), dtype=np.int16)
    th_dragon_r10 = np.zeros((T, K), dtype=np.float32)
    th_dragon_r20 = np.zeros((T, K), dtype=np.float32)
    th_dragon_min_hr10 = np.full((T, K), 100.0, dtype=np.float32)
    th_dragon_yizi = np.zeros((T, K), dtype=bool)
    th_dragon_wave2 = np.zeros((T, K), dtype=bool)
    th_dragon_break = np.zeros((T, K), dtype=bool)
    th_bj_peer_up = np.zeros((T, K), dtype=bool)
    th_c20_peer_zt = np.zeros((T, K), dtype=bool)
    th_heat_z20 = np.zeros((T, K), dtype=np.float32)

    # Precompute past-30d max streak & r20 for fast wave2 detection: window [ti-35 .. ti-4]
    streak_prev30 = np.zeros((T, N), dtype=np.int16)
    r20_prev30 = np.zeros((T, N), dtype=np.float32)
    for ti_d in range(35, T):
        streak_prev30[ti_d] = np.max(streak[ti_d - 35 : ti_d - 3], axis=0)
        r20_prev30[ti_d] = np.nanmax(r20[ti_d - 35 : ti_d - 3], axis=0)

    # Helper to compute hr10 quickly only for theme top dragons (saves massive CPU!)
    hr10_cache: dict[tuple[int, int], float] = {}

    def get_hr10(ti_d: int, j: int) -> float:
        key = (ti_d, j)
        if key in hr10_cache:
            return hr10_cache[key]
        c6 = str(codes[j])
        idx_arr = bj_ew_idx if board_id[j] == 4 else (sh_a_idx if c6.startswith("6") else sz_a_idx)
        ac = adj_close[:, j]
        ht = has_trade[:, j]
        cn_sev = cn_sev_by_code.get(c6, set())
        t_lo = max(0, ti_d - 80)
        tr_idx = [t for t in range(t_lo, ti_d + 1) if ht[t] and np.isfinite(ac[t]) and ac[t] > 0]
        if len(tr_idx) < 2:
            hr10_cache[key] = 100.0
            return 100.0
        floor_pos = 0
        dev_cur = 0.0
        for p in range(1, len(tr_idx)):
            t_cur = tr_idx[p]
            t_prev = tr_idx[p - 1]
            if t_cur - t_prev > 1:
                floor_pos = max(floor_pos, p - 1)
            lo_p = max(floor_pos, p - 10)
            if lo_p <= p - 1:
                base_ts = tr_idx[lo_p:p]
                s_rets = ac[t_cur] / ac[base_ts] - 1.0
                i_rets = idx_arr[t_cur] / idx_arr[base_ts] - 1.0
                dev_p = float(np.max((s_rets - i_rets) * 100.0))
            else:
                dev_p = 0.0
            if p == len(tr_idx) - 1:
                dev_cur = dev_p
            if dev_p >= 100.0 or (str(dates[t_cur]) in cn_sev and dev_p >= 95.0):
                floor_pos = max(floor_pos, p)
        val_hr = 100.0 - dev_cur
        hr10_cache[key] = val_hr
        return val_hr

    kpl_dt_zt = th_pkg["kpl_daily_theme_zt"]
    heat_map = th_pkg["heat_map"]
    i_th_start = max(20, d2i.get("2019-07-01", 20))

    # Prebuild list of (j_indices) per theme sorted by avail_ti for fast lookup
    k_stock_avail: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(K):
        js = np.flatnonzero(theme_avail_ti[:, k] < INF_TI)
        avs = theme_avail_ti[js, k]
        order = np.argsort(avs)
        k_stock_avail.append((js[order], avs[order]))

    for ti_d in range(i_th_start, T):
        dt_s = str(dates[ti_d])
        ok_day = has_trade[ti_d] & (~is_st_bool[ti_d]) & (days_listed[ti_d] >= 20)
        for k in range(K):
            th = themes[k]
            js_all, avs_all = k_stock_avail[k]
            n_av = int(np.searchsorted(avs_all, ti_d, side="right"))
            if n_av == 0:
                continue
            js_u = js_all[:n_av]
            u_ok = js_u[ok_day[js_u]]
            if len(u_ok) < 4:
                continue

            # Equal weight returns on non-BJ + BJ constituents (or 10cm/20cm core + BJ)
            v_r1 = ret1[ti_d, u_ok]
            v_r3 = r3[ti_d, u_ok]
            v_r5 = r5[ti_d, u_ok]
            v_r10 = r10[ti_d, u_ok]
            if np.isfinite(v_r1).any():
                th_ew_r1[ti_d, k] = float(np.nanmean(v_r1))
            if np.isfinite(v_r3).any():
                th_ew_r3[ti_d, k] = float(np.nanmean(v_r3))
            if np.isfinite(v_r5).any():
                th_ew_r5[ti_d, k] = float(np.nanmean(v_r5))
            if np.isfinite(v_r10).any():
                th_ew_r10[ti_d, k] = float(np.nanmean(v_r10))

            # ZT count = union of U(k, ti) ZTs and KPL plate ZTs today
            kpl_c6s = kpl_dt_zt.get((dt_s, th), set())
            kpl_js = [c2j[c] for c in kpl_c6s if c in c2j and ok_day[c2j[c]]]
            u_zt_js = u_ok[is_zt[ti_d, u_ok]]
            zt_union = np.unique(np.concatenate([u_zt_js, np.asarray(kpl_js, dtype=np.int32)])) if kpl_js else u_zt_js
            th_zt_cnt[ti_d, k] = len(zt_union)
            if len(zt_union):
                th_20cm_zt_cnt[ti_d, k] = int(np.sum(is_20_mat[ti_d, zt_union]))
                th_10cm_zt_cnt[ti_d, k] = int(np.sum((~is_20_mat[ti_d, zt_union]) & (board_id[zt_union] != 4)))
            th_zb_cnt[ti_d, k] = int(np.sum(is_zb[ti_d, u_ok]))

            # All theme active stocks including KPL today for dragon detection
            comb_js = np.unique(np.concatenate([u_ok, np.asarray(kpl_js, dtype=np.int32)])) if kpl_js else u_ok
            strk_v = streak[ti_d, comb_js]
            max_strk = int(np.max(strk_v)) if len(strk_v) else 0
            th_dragon_streak[ti_d, k] = max_strk

            r10_v = np.nan_to_num(r10[ti_d, comb_js], nan=-1.0)
            r20_v = np.nan_to_num(r20[ti_d, comb_js], nan=-1.0)
            th_dragon_r10[ti_d, k] = float(np.max(r10_v)) if len(r10_v) else 0.0
            th_dragon_r20[ti_d, k] = float(np.max(r20_v)) if len(r20_v) else 0.0

            # Dragon hr10 & yizi & wave2 & break
            if max_strk >= 2 or th_dragon_r10[ti_d, k] >= 0.35:
                top_idx = np.argsort(-(strk_v * 10.0 + r10_v))[:2]
                drag_js = comb_js[top_idx]
                th_dragon_min_hr10[ti_d, k] = min(get_hr10(ti_d, int(dj)) for dj in drag_js)
                if is_one_word_zt[ti_d, drag_js[0]]:
                    th_dragon_yizi[ti_d, k] = True

            # Wave 2: former >=3B or >=50% r20 dragon cooled >=3d (prev 3d streak==0 or non-ZT) and hits ZT or breaks 20d high today/yesterday
            if ti_d >= 36:
                w2_m = ((streak_prev30[ti_d, comb_js] >= 3) | (r20_prev30[ti_d, comb_js] >= 0.50)) & (
                    is_zt[ti_d, comb_js] | (has_trade[ti_d, comb_js] & (ret1[ti_d, comb_js] >= 0.07) & (pos20[ti_d, comb_js] >= 0.90))
                ) & (streak[ti_d, comb_js] <= 2)
                if w2_m.any():
                    th_dragon_wave2[ti_d, k] = True

            # Dragon break today: yesterday had >=3B dragon in comb_js that did NOT hit ZT today while theme still has >=2 ZTs
            if ti_d >= 1 and th_zt_cnt[ti_d, k] >= 2:
                yest_3b = comb_js[streak[ti_d - 1, comb_js] >= 3]
                if len(yest_3b) and (not is_zt[ti_d, yest_3b].any()):
                    th_dragon_break[ti_d, k] = True

            # Peer confirmation inside 30cm BJ / 20cm
            bj_u = comb_js[board_id[comb_js] == 4]
            if len(bj_u):
                if (ret1[ti_d, bj_u] >= 0.10).any() or (ti_d >= 1 and (ret1[ti_d - 1, bj_u] >= 0.15).any()):
                    th_bj_peer_up[ti_d, k] = True
            c20_u = comb_js[(board_id[comb_js] == 2) | (board_id[comb_js] == 3)]
            if len(c20_u):
                if is_zt[ti_d, c20_u].any() or (ti_d >= 1 and is_zt[ti_d - 1, c20_u].any()):
                    th_c20_peer_zt[ti_d, k] = True

            # Heat z20
            hm = heat_map.get((dt_s, th))
            if hm:
                th_heat_z20[ti_d, k] = hm[0]

        # Cross-sectional ranks across themes on day ti_d
        for src_m, rk_m in [(th_ew_r1, th_rk_r1), (th_ew_r3, th_rk_r3), (th_ew_r5, th_rk_r5), (th_ew_r10, th_rk_r10)]:
            row = src_m[ti_d]
            val_m = np.isfinite(row)
            if val_m.sum() >= 5:
                s_rk = pd.Series(row[val_m]).rank(pct=True).to_numpy(dtype=np.float32)
                rk_m[ti_d, val_m] = s_rk

        # Rolling theme ZT sums & hot streak
        lo3, lo5 = max(0, ti_d - 2), max(0, ti_d - 4)
        th_zt_3d[ti_d] = np.sum(th_zt_cnt[lo3 : ti_d + 1], axis=0)
        th_zt_5d[ti_d] = np.sum(th_zt_cnt[lo5 : ti_d + 1], axis=0)
        hot_d = (th_zt_cnt[lo5 : ti_d + 1] >= 2) | (th_rk_r1[lo5 : ti_d + 1] >= 0.78)
        th_hot_days_5d[ti_d] = np.sum(hot_d, axis=0)
        is_hot_today = (th_zt_cnt[ti_d] >= 2) | (th_rk_r1[ti_d] >= 0.78)
        if ti_d > 0:
            th_hot_streak[ti_d] = np.where(is_hot_today, th_hot_streak[ti_d - 1] + 1, 0)

    out = {
        "dates": dates, "tickers": tickers, "codes": codes,
        "T": T, "N": N, "K": K, "d2i": d2i, "t2j": t2j, "c2j": c2j,
        "board_id": board_id, "is_20_mat": is_20_mat, "is_30_mat": is_30_mat,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "ref_prev_c": ref_prev_c, "qfq": qfq,
        "vol": vol, "amt": amt, "amt_ma5": amt_ma5, "turn": turn, "oshare": oshare, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool, "float_mv": float_mv,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word,
        "is_one_word_zt": is_one_word_zt, "is_zt_open": is_zt_open, "streak": streak,
        "ret1": ret1, "open_gap": open_gap,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "r3": r3, "r5": r5, "r10": r10, "r20": r20,
        "pos20": pos20, "pos60": pos60, "pos120": pos120, "zt_cnt_60d": zt_cnt_60d,
        "vol_prev_ratio": vol_prev_ratio, "vol_ma5_ratio": vol_ma5_ratio, "vol_ma20_ratio": vol_ma20_ratio,
        "clv": clv, "upper_shadow": upper_shadow,
        "mkt_ew_ret": mkt_ew_ret, "mkt_zt_tot": mkt_zt_tot, "mkt_dt_tot": mkt_dt_tot, "mkt_amt": mkt_amt,
        "bj_ew_ret": bj_ew_ret, "bj_ew_idx": bj_ew_idx, "bj_ew_r5": bj_ew_r5,
        "csi300_c": csi300_c, "csi1000_c": csi1000_c, "csi300_r5": csi300_r5,
        "sh_a_idx": sh_a_idx, "sz_a_idx": sz_a_idx,
        "tox_dt_by_code": tox_dt_by_code, "reg_dt_by_code": reg_dt_by_code, "cn_sev_by_code": dict(cn_sev_by_code),
        "themes": themes, "th2k": th2k, "theme_avail_ti": theme_avail_ti, "theme_src_mask": theme_src_mask,
        "mainop_max_pct": th_pkg["mainop_max_pct"],
        "c1_events": th_pkg["c1_events"], "c2_events": th_pkg["c2_events"],
        "kpl_daily_theme_zt": kpl_dt_zt, "kpl_daily_stock_themes": th_pkg["kpl_daily_stock_themes"],
        "th_ew_r1": th_ew_r1, "th_ew_r3": th_ew_r3, "th_ew_r5": th_ew_r5, "th_ew_r10": th_ew_r10,
        "th_rk_r1": th_rk_r1, "th_rk_r3": th_rk_r3, "th_rk_r5": th_rk_r5, "th_rk_r10": th_rk_r10,
        "th_zt_cnt": th_zt_cnt, "th_zt_3d": th_zt_3d, "th_zt_5d": th_zt_5d,
        "th_hot_days_5d": th_hot_days_5d, "th_hot_streak": th_hot_streak,
        "th_dragon_streak": th_dragon_streak, "th_dragon_r10": th_dragon_r10, "th_dragon_r20": th_dragon_r20,
        "th_dragon_min_hr10": th_dragon_min_hr10, "th_dragon_yizi": th_dragon_yizi,
        "th_dragon_wave2": th_dragon_wave2, "th_dragon_break": th_dragon_break,
        "th_bj_peer_up": th_bj_peer_up, "th_c20_peer_zt": th_c20_peer_zt, "th_heat_z20": th_heat_z20,
        "is_zb": is_zb, "zt_20_cnt": zt_20_cnt, "zt_10_cnt": zt_10_cnt,
        "zb_20_cnt": zb_20_cnt, "zb_all_cnt": zb_all_cnt, "mkt_zb_rate": mkt_zb_rate, "max_streak_mkt": max_streak_mkt,
        "yest_zt20_open_prem": yest_zt20_open_prem, "yest_zt20_close_prem": yest_zt20_close_prem, "yest_zt20_wr": yest_zt20_wr,
        "yest_zt10_open_prem": yest_zt10_open_prem, "yest_zt10_close_prem": yest_zt10_close_prem,
        "chinext_c": chinext_c, "star50_c": star50_c,
        "th_20cm_zt_cnt": th_20cm_zt_cnt, "th_10cm_zt_cnt": th_10cm_zt_cnt, "th_zb_cnt": th_zb_cnt,
        "code_name_map": code_name_map,
    }
    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[E3V2 Loader Done] Full 8Y + 30cm PIT data built in {time.time() - t0:.1f}s ({T}x{N}, {K} themes).", flush=True)
    return out
