#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3_data_loader.py
Strictly causal 8-year (2018-04-03 .. 2026-12-02) PIT data loader for Engine 3:
Mainline Total-Dragon High-Low Rotation (Catch-Up Dragon).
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = SIM / "backtests_astock/rd_new_alpha_3engines_20261202/engine3_catchup_dragon"
CACHE_DIR = OUT_DIR / "_cold_cache"

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CONCEPT_BIZ_PARQ = DATA_DIR / "a_concept_business_pit.parquet"
ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
LHB_BUY_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
DMP_V2_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
DMP_2000_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
V23_TRADES_PARQ = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline/v23_trades.parquet"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
REG_INC = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")
RE_LHASA = re.compile(r"(?:拉萨|山南|昌都)")
RE_INST = re.compile(r"机构专用")
LHB_CAT_EXPLAIN_RE = re.compile(r"(?:10个交易日|30个交易日|严重异常)")
LHB_CAT_NAMES = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "机构", "沪股通", "投资者分类"}

KPL_META_EXCLUDE = {
    "其他", "ST板块", "ST摘帽", "新股与次新股", "次新股", "公告", "复牌",
    "业绩增长", "年报增长", "一季报增长", "中报增长", "三季报增长",
    "高送转", "再融资", "超跌", "",
}


def classify_board_id(ticker: str) -> int:
    """1=Mainboard (60/00/302), 2=ChiNext (300/301), 3=STAR (688/689), 0=Exclude."""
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


def load_8y_pit_data(
    start_slice: str = "2017-06-01",
    end_cutoff: str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Load strictly causal PIT matrices up to end_cutoff (for truncation gate)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"trunc_{end_cutoff}" if end_cutoff else "full"
    cache_path = CACHE_DIR / f"pit_8y_data_{tag}.pkl"
    if use_cache and cache_path.exists():
        t_c = time.time()
        with open(cache_path, "rb") as f:
            obj = pickle.load(f)
        print(f"[E3 Loader Cache Hit] {cache_path.name} in {time.time() - t_c:.2f}s", flush=True)
        return obj

    t0 = time.time()
    print(f"[E3 Loader 1/6] Loading a_daily + a_delisted_daily (start={start_slice}, cutoff={end_cutoff})...", flush=True)
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    frames = []
    prior_counts: dict[str, int] = {}
    t_cut = pd.Timestamp(start_slice)
    t_end = pd.Timestamp(end_cutoff) if end_cutoff else pd.Timestamp("2099-12-31")

    for p in (AD_PARQ, DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=500_000, columns=cols):
            df_b = batch.to_pandas()
            b_ids = np.array([classify_board_id(t) for t in df_b["ticker"].to_numpy()], dtype=np.int8)
            df_b = df_b[b_ids > 0]
            if df_b.empty:
                continue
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

    print(f"[E3 Loader 2/6] Matrix ({T}x{N}) built in {time.time() - t0:.1f}s. Loading PIT isST & float_mv...", flush=True)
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

    # Price limit bands & limit-up / limit-down / streak
    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    st_lim = np.where((~is_20_mat) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    eff_lim = np.where(is_st_bool, st_lim, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)

    zt_px = round2_arr(ref_prev_c * (1.0 + eff_lim))
    dt_px = round2_arr(ref_prev_c * (1.0 - eff_lim))
    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    touched_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word = has_trade & (np.abs(high_raw - low_raw) <= 0.005)
    is_one_word_zt = is_zt & is_one_word
    is_zt_open = has_trade & np.isfinite(zt_px) & (open_raw >= zt_px - 0.005)

    # Consecutive limit-up streak (reset on traded non-ZT days; carry across suspension if next day ZT)
    streak = np.zeros((T, N), dtype=np.int16)
    cur_s = np.zeros(N, dtype=np.int16)
    for ti_d in range(T):
        tr_m = has_trade[ti_d]
        zt_m = is_zt[ti_d]
        # Listed >= 2 days (exclude IPO debut day from counting as consecutive board unless traded)
        cur_s = np.where(~tr_m, cur_s, np.where(zt_m & (days_listed[ti_d] >= 2), cur_s + 1, 0))
        streak[ti_d] = cur_s

    ret1 = np.where(has_trade & (prev_adj_c > 0), adj_close / prev_adj_c - 1.0, np.nan).astype(np.float32)
    open_gap = np.where(has_trade & (prev_adj_c > 0), adj_open / prev_adj_c - 1.0, np.nan).astype(np.float32)

    print("[E3 Loader 3/6] Computing technicals, market stats, CSI300 & official index chains...", flush=True)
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
    hi20 = rolling_max(np.where(has_trade, adj_high, np.nan), 20)
    lo20 = rolling_min(np.where(has_trade, adj_low, np.nan), 20)
    pos20 = np.where(hi20 > lo20, (adj_close_ff - lo20) / (hi20 - lo20), 0.5).astype(np.float32)

    vol_nan = np.where(has_trade, vol, np.nan)
    ma20_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), rolling_mean(vol_nan, 20, 5)[:-1]])
    prev_vol = np.vstack([np.full((1, N), np.nan, dtype=np.float32), vol[:-1]])
    vol_prev_ratio = np.where(has_trade & (prev_vol > 0), vol / prev_vol, np.nan).astype(np.float32)
    vol_ma20_ratio = np.where(has_trade & (ma20_vol_prev > 0), vol / ma20_vol_prev, np.nan).astype(np.float32)

    zt_cnt_60d = rolling_sum(is_zt.astype(np.float32), 60)
    zt_cnt_20d = rolling_sum(is_zt.astype(np.float32), 20)

    rng_t = np.maximum(high_raw - low_raw, 1e-6)
    clv = np.where(has_trade, (close_raw - low_raw) / rng_t, 0.5).astype(np.float32)
    upper_shadow_ratio = np.where(has_trade, (high_raw - np.maximum(open_raw, close_raw)) / rng_t, 0.0).astype(np.float32)
    lower_shadow_ratio = np.where(has_trade, (np.minimum(open_raw, close_raw) - low_raw) / rng_t, 0.0).astype(np.float32)

    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6) & np.isfinite(ret1)
    n_active = np.maximum(1, np.sum(non_st_tr, axis=1))
    mkt_ew_ret = np.sum(np.where(non_st_tr, ret1, 0.0), axis=1) / n_active
    mkt_up_ratio = np.sum(non_st_tr & (ret1 > 0), axis=1) / n_active
    mkt_zt10 = np.sum(is_zt & non_st_tr & (~is_20_mat), axis=1)
    mkt_zt20 = np.sum(is_zt & non_st_tr & is_20_mat, axis=1)
    mkt_zt_tot = mkt_zt10 + mkt_zt20
    mkt_dt_tot = np.sum(is_dt & non_st_tr, axis=1)
    mkt_amt = np.nansum(np.where(has_trade, amt, 0.0), axis=1) / 1e8

    # Index benchmarks: CSI300 + SH A / SZ A for hr10_pit
    dmp_v2 = pd.read_parquet(DMP_V2_PARQ, columns=["date", "csi300_close"])
    dmp_v2["date"] = dmp_v2["date"].astype(str).str[:10]
    dmp_v2 = dmp_v2.set_index("date").reindex(dates)
    dmp_2000 = pd.read_parquet(DMP_2000_PARQ, columns=["date", "sh_comp_close"])
    dmp_2000["date"] = dmp_2000["date"].astype(str).str[:10]
    dmp_2000 = dmp_2000.set_index("date").reindex(dates)
    idx_5y = json.load(open(IDX_5Y_JSON, encoding="utf-8"))

    csi300_c = dmp_v2["csi300_close"].to_numpy(dtype=np.float64)
    sh_a_idx = np.full(T, np.nan, dtype=np.float64)
    sz_a_idx = np.full(T, np.nan, dtype=np.float64)
    sh_comp = dmp_2000["sh_comp_close"].to_numpy(dtype=np.float64)

    for ti_d, ds_str in enumerate(dates):
        if not np.isfinite(csi300_c[ti_d]) and ds_str in idx_5y.get("sh000300", {}):
            csi300_c[ti_d] = float(idx_5y["sh000300"][ds_str])
        if ds_str in idx_5y.get("sh000002", {}):
            sh_a_idx[ti_d] = float(idx_5y["sh000002"][ds_str])
        if ds_str in idx_5y.get("sz399107", {}):
            sz_a_idx[ti_d] = float(idx_5y["sz399107"][ds_str])

    csi300_c = pd.Series(csi300_c).ffill().bfill().to_numpy(dtype=np.float64)
    csi300_s = pd.Series(csi300_c)
    csi300_r5 = (csi300_s / csi300_s.shift(5) - 1.0).fillna(0.0).to_numpy(dtype=np.float64)

    # Backfill pre-2020-09 sh_a_idx / sz_a_idx smoothly via sh_comp / ew_idx ratio
    sh_comp_s = pd.Series(sh_comp).ffill().bfill().to_numpy(dtype=np.float64)
    ew_idx = np.cumprod(1.0 + np.nan_to_num(mkt_ew_ret, nan=0.0))
    first_sha = int(np.where(np.isfinite(sh_a_idx))[0][0]) if np.isfinite(sh_a_idx).any() else T
    if first_sha > 0 and first_sha < T:
        sh_a_idx[:first_sha] = sh_comp_s[:first_sha] * (sh_a_idx[first_sha] / max(sh_comp_s[first_sha], 1e-6))
    first_sza = int(np.where(np.isfinite(sz_a_idx))[0][0]) if np.isfinite(sz_a_idx).any() else T
    if first_sza > 0 and first_sza < T:
        sz_a_idx[:first_sza] = ew_idx[:first_sza] * (sz_a_idx[first_sza] / max(ew_idx[first_sza], 1e-6))
    sh_a_idx = pd.Series(sh_a_idx).ffill().bfill().to_numpy(dtype=np.float64)
    sz_a_idx = pd.Series(sz_a_idx).ffill().bfill().to_numpy(dtype=np.float64)

    print("[E3 Loader 4/6] Loading SW2 sector rankings & KPL 8Y plates...", flush=True)
    w2b_dates = np.load(W2B_DIR / "dates.npy", allow_pickle=True).astype(str)
    w2b_tickers = np.load(W2B_DIR / "tickers.npy", allow_pickle=True).astype(str)
    w2b_sw2 = np.load(W2B_DIR / "sw_l2.npy")
    sw_vocab = json.load(open(W2B_DIR / "sw_vocab.json", encoding="utf-8"))
    sw2_names = sw_vocab["sw2"]
    unk2 = int(sw_vocab["unk2"])

    sw2 = np.full((T, N), unk2, dtype=np.int16)
    w_d_idx = np.array([d2i.get(str(d), -1) for d in w2b_dates], dtype=np.int32)
    w_t_idx = np.array([t2j.get(str(t), -1) for t in w2b_tickers], dtype=np.int32)
    valid_wd, valid_wt = w_d_idx >= 0, w_t_idx >= 0
    sw2[np.ix_(w_d_idx[valid_wd], w_t_idx[valid_wt])] = w2b_sw2[np.ix_(valid_wd, valid_wt)]
    last_w_ti = d2i.get("2026-11-26", T - 1)
    for ti_post in range(last_w_ti + 1, T):
        sw2[ti_post] = sw2[last_w_ti]

    # Precompute SW2 20d return rank (for DoubleHotTrap test)
    sw2_ret20_rank = np.full((T, N), 0.5, dtype=np.float32)
    i_start_sw = max(0, d2i.get("2018-04-01", 0))
    for ti_d in range(i_start_sw, T):
        ok_m = has_trade[ti_d] & (~is_st_bool[ti_d]) & (sw2[ti_d] != unk2) & np.isfinite(r20[ti_d])
        if not ok_m.any():
            continue
        gids = sw2[ti_d, ok_m]
        r20_v = r20[ti_d, ok_m]
        s_df = pd.DataFrame({"gid": gids, "r20": r20_v})
        grp = s_df.groupby("gid").agg(r20=("r20", "mean"), n=("r20", "count"))
        grp_valid = grp[grp["n"] >= 3]
        rk20 = grp_valid["r20"].rank(pct=True).to_dict() if len(grp_valid) >= 5 else {}
        ok_idx = np.flatnonzero(ok_m)
        for idx_k, j in enumerate(ok_idx):
            sw2_ret20_rank[ti_d, j] = rk20.get(int(gids[idx_k]), 0.5)

    # KPL plates (strictly filtered to trading dates <= end_cutoff)
    kpl_by_date: dict[str, dict[str, Any]] = {}
    dates_set = set(str(x) for x in dates)
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            if dt_s not in dates_set:
                continue
            if end_cutoff and dt_s > end_cutoff:
                continue
            plates_raw = []
            c_plates = defaultdict(list)
            c_multi_tag: dict[str, str] = {}
            rk = 0
            for pl in o.get("plates", []):
                pname = str(pl.get("plate", "")).strip()
                stks = pl.get("stocks", [])
                c_set = set()
                for s in stks:
                    if not s or not s[0]:
                        continue
                    c6 = str(s[0]).strip().zfill(6)
                    c_set.add(c6)
                    if len(s) >= 4 and s[3] and str(s[3]) != "无":
                        c_multi_tag[c6] = str(s[3])
                if not c_set or pname in KPL_META_EXCLUDE:
                    continue
                rk += 1
                plates_raw.append((pname, rk, len(c_set), c_set))
            plates_raw.sort(key=lambda x: (-x[2], x[1]))
            plates_ranked = {}
            c_plates_ranked = defaultdict(list)
            for idx_p, (pname, _, cnt, c_set) in enumerate(plates_raw, 1):
                plates_ranked[pname] = (idx_p, cnt, c_set)
                for c6 in c_set:
                    c_plates_ranked[c6].append((pname, idx_p, cnt))
            kpl_by_date[dt_s] = {
                "plates": plates_ranked,
                "code_plates": dict(c_plates_ranked),
                "multi_tag": c_multi_tag,
            }

    print("[E3 Loader 5/6] Loading PIT Business Concept Purity, ZT Micro Tape, LHB & Community...", flush=True)
    # Business concept purity: code -> sorted list of (pit_avail_date, record_type, item_name, revenue_pct)
    cb_df = pd.read_parquet(CONCEPT_BIZ_PARQ, columns=["record_type", "pit_avail_date", "code", "item_name", "revenue_pct"])
    if end_cutoff:
        cb_df = cb_df[cb_df["pit_avail_date"].astype(str).str[:10] <= end_cutoff]
    cb_df["d"] = cb_df["pit_avail_date"].astype(str).str[:10]
    cb_df["c6"] = cb_df["code"].astype(str).str.zfill(6)
    cb_df = cb_df.sort_values(["c6", "d"])
    biz_by_code: dict[str, tuple[np.ndarray, list[tuple[str, str, float]]]] = {}
    for c6, grp in cb_df.groupby("c6", sort=False):
        dts_arr = grp["d"].to_numpy(dtype=str)
        recs = [
            (str(rt), str(it), float(rp) if pd.notna(rp) else 0.0)
            for rt, it, rp in zip(grp["record_type"], grp["item_name"], grp["revenue_pct"])
        ]
        biz_by_code[str(c6)] = (dts_arr, recs)
    del cb_df

    # ZT micro tape (mode=ro)
    zt_tape_map: dict[tuple[str, str], tuple[int, int, float, str]] = {}
    conn_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    q_zt = "SELECT trade_date, sec_code, board_count, open_board_count, seal_amount, first_seal_time FROM zt_micro_tape"
    if end_cutoff:
        q_zt += f" WHERE trade_date <= '{end_cutoff}'"
    for dt_s, c6, bc, obc, samt, fst in conn_zt.execute(q_zt):
        zt_tape_map[(str(dt_s)[:10], str(c6).zfill(6))] = (int(bc or 1), int(obc or 0), float(samt or 0.0), str(fst or ""))
    conn_zt.close()

    # LHB (2021-01-04+)
    lb = pd.read_parquet(LHB_BUY_PARQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"])
    ls = pd.read_parquet(LHB_SELL_PARQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"])
    lb["TRADE_DATE"] = lb["TRADE_DATE"].astype(str).str[:10]
    ls["TRADE_DATE"] = ls["TRADE_DATE"].astype(str).str[:10]
    if end_cutoff:
        lb = lb[lb["TRADE_DATE"] <= end_cutoff]
        ls = ls[ls["TRADE_DATE"] <= end_cutoff]
    lhb_all = pd.concat([lb.assign(_side=1), ls.assign(_side=0)], ignore_index=True)
    lhb_all["c6"] = lhb_all["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb_map: dict[tuple[str, str], tuple[float, int, float]] = {}
    for (dt_s, c6), grp in lhb_all.groupby(["TRADE_DATE", "c6"], sort=False):
        seen_keys = set()
        inst_net = 0.0
        lhasa_cnt = 0
        lhasa_buy = 0.0
        tot_buy = 0.0
        for r in grp.itertuples(index=False):
            exp_s = str(r.EXPLANATION or "")
            dept_s = str(r.OPERATEDEPT_NAME or "").strip()
            if LHB_CAT_EXPLAIN_RE.search(exp_s) or dept_s in LHB_CAT_NAMES:
                continue
            bf = float(r.BUY or 0.0)
            sf = float(r.SELL or 0.0)
            k = (str(r.TRADE_ID or ""), dept_s, round(bf, 2), round(sf, 2))
            if k in seen_keys:
                continue
            seen_keys.add(k)
            tot_buy += bf
            if RE_INST.search(dept_s):
                inst_net += (bf - sf)
            if RE_LHASA.search(dept_s) and bf > 0:
                lhasa_cnt += 1
                lhasa_buy += bf
        lhasa_share = (lhasa_buy / tot_buy) if tot_buy > 0 else 0.0
        lhb_map[(dt_s, c6)] = (inst_net / 1e4, lhasa_cnt, lhasa_share)  # inst_net in 万元
    del lb, ls, lhb_all

    # Community (xueqiu & eastmoney_guba) PIT post timestamps per symbol
    comm_xq_by_code: dict[str, np.ndarray] = {}
    comm_gb_by_code: dict[str, np.ndarray] = {}
    xq_tmp: dict[str, list[str]] = defaultdict(list)
    gb_tmp: dict[str, list[str]] = defaultdict(list)
    conn_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    q_cm = "SELECT source, symbol, pub_datetime_cst FROM community_posts WHERE source IN ('xueqiu', 'eastmoney_guba', 'guba')"
    for src, sym, pub_cst in conn_cm.execute(q_cm):
        if not sym or not pub_cst:
            continue
        p_s = str(pub_cst)[:19]
        if end_cutoff and p_s[:10] > end_cutoff:
            continue
        c6z = str(sym)[-6:].zfill(6)
        if src == "xueqiu":
            xq_tmp[c6z].append(p_s)
        else:
            gb_tmp[c6z].append(p_s)
    conn_cm.close()
    for c6, lst in xq_tmp.items():
        comm_xq_by_code[c6] = np.array(sorted(lst), dtype=str)
    for c6, lst in gb_tmp.items():
        comm_gb_by_code[c6] = np.array(sorted(lst), dtype=str)
    del xq_tmp, gb_tmp

    print("[E3 Loader 6/6] Loading CNINFO + Reg/Tox PIT notices (mode=ro)...", flush=True)
    tox_dt_by_code: dict[str, np.ndarray] = {}
    reg_dt_by_code: dict[str, np.ndarray] = {}
    cn_sev_by_code: dict[str, set[str]] = defaultdict(set)
    tox_tmp = defaultdict(list)
    reg_tmp = defaultdict(list)

    conn_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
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

    out = {
        "dates": dates, "tickers": tickers, "codes": codes,
        "T": T, "N": N, "d2i": d2i, "t2j": t2j, "c2j": c2j,
        "board_id": board_id, "is_20_mat": is_20_mat,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "ref_prev_c": ref_prev_c, "qfq": qfq,
        "vol": vol, "amt": amt, "turn": turn, "oshare": oshare, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool, "float_mv": float_mv,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word,
        "is_one_word_zt": is_one_word_zt, "is_zt_open": is_zt_open, "streak": streak,
        "ret1": ret1, "open_gap": open_gap,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "r3": r3, "r5": r5, "r10": r10, "r20": r20,
        "pos20": pos20, "pos60": pos60, "zt_cnt_20d": zt_cnt_20d, "zt_cnt_60d": zt_cnt_60d,
        "vol_prev_ratio": vol_prev_ratio, "vol_ma20_ratio": vol_ma20_ratio,
        "clv": clv, "upper_shadow_ratio": upper_shadow_ratio, "lower_shadow_ratio": lower_shadow_ratio,
        "mkt_ew_ret": mkt_ew_ret, "mkt_up_ratio": mkt_up_ratio,
        "mkt_zt10": mkt_zt10, "mkt_zt20": mkt_zt20, "mkt_zt_tot": mkt_zt_tot,
        "mkt_dt_tot": mkt_dt_tot, "mkt_amt": mkt_amt,
        "csi300_c": csi300_c, "csi300_r5": csi300_r5,
        "sh_a_idx": sh_a_idx, "sz_a_idx": sz_a_idx,
        "sw2": sw2, "sw2_names": sw2_names, "unk2": unk2, "sw2_ret20_rank": sw2_ret20_rank,
        "kpl_by_date": kpl_by_date, "biz_by_code": biz_by_code,
        "zt_tape_map": zt_tape_map, "lhb_map": lhb_map,
        "comm_xq_by_code": comm_xq_by_code, "comm_gb_by_code": comm_gb_by_code,
        "tox_dt_by_code": tox_dt_by_code, "reg_dt_by_code": reg_dt_by_code,
        "cn_sev_by_code": dict(cn_sev_by_code),
    }
    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[E3 Loader Done] 8Y PIT data ready in {time.time() - t0:.1f}s ({T}x{N}).", flush=True)
    return out


def compute_hr10_at(d: dict[str, Any], ti: int, j: int) -> tuple[float, float]:
    """
    Compute strictly causal 10-day severe abnormal deviation & headroom (hr10_pit = 100 - dev10_c)
    for stock j at end of day ti. Uses SH000002 for 60/688 and SZ399107 for 00/300.
    Returns (dev10_c_pct, hr10_pit_pct).
    """
    c6 = str(d["codes"][j])
    idx_arr = d["sh_a_idx"] if c6.startswith("6") else d["sz_a_idx"]
    ac = d["adj_close"][:, j]
    ht = d["has_trade"][:, j]
    cn_sev = d["cn_sev_by_code"].get(c6, set())
    dates = d["dates"]

    # Look back up to 90 trading days to cleanly capture any prior >=100% reset
    t_lo = max(0, ti - 90)
    tr_idx = [t for t in range(t_lo, ti + 1) if ht[t] and np.isfinite(ac[t]) and ac[t] > 0]
    if len(tr_idx) < 2:
        return 0.0, 100.0

    # Track floor_idx reset after >= 100% 10d dev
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

    return dev_cur, 100.0 - dev_cur
