#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
pit_loader.py
Strictly PIT (point-in-time) data loader & dense matrix builder for Track 1:
Hot-Regime 1-Day Pullback Re-Acceleration (2021-01-01 .. 2026-11-30).
Zero yfinance (D12). All SQLite connections strictly mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
MARGIN_PARQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
FUND_HOLD_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"

W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
DMP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
TOP10_10CM = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
TOP10_20CM = SIM / "backtests_astock2/rd022_20cm_strategy_suite_20261124/part2_native_strategies/pit_top10_20cm_summary.json"
LHB_BUY_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
REG_INC = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")
RE_LHASA = re.compile(r"(?:拉萨|山南|昌都)")
RE_INST = re.compile(r"机构专用")
LHB_CAT_EXPLAIN_RE = re.compile(r"(?:10个交易日|30个交易日|严重异常)")
LHB_CAT_NAMES = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "机构", "沪股通", "投资者分类"}

TECH_GROWTH_KW = (
    "芯片", "半导体", "算力", "AI", "人工智能", "大模型", "机器人", "光模块", "CPO",
    "存储", "信创", "软件", "鸿蒙", "消费电子", "华为", "英伟达", "PCB", "数据中心",
    "低空", "飞行", "卫星", "军工", "商业航天", "量子", "脑机", "新能源", "固态电池",
    "锂电", "光伏", "储能", "创新药", "生物医药", "医疗器械", "传感器", "自动化",
)


def classify_board(ticker: str) -> int:
    """Return 1 for 10cm mainboard, 2 for 20cm (ChiNext/STAR), 0 otherwise."""
    c = ticker[:6]
    if c.startswith(("688", "689", "300", "301")):
        return 2
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "004", "302")):
        return 1
    return 0


def round2_arr(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    df = pd.DataFrame(arr)
    return df.rolling(w, min_periods=1).max().to_numpy(dtype=np.float32)


def rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    df = pd.DataFrame(arr)
    return df.rolling(w, min_periods=1).min().to_numpy(dtype=np.float32)


def rolling_mean(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    df = pd.DataFrame(arr)
    return df.rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    df = pd.DataFrame(arr)
    return df.rolling(w, min_periods=1).sum().to_numpy(dtype=np.float32)


def build_pit_market_data() -> dict[str, Any]:
    t0 = time.time()
    print("[Loader 1/6] Loading a_daily + a_delisted_daily (including full listing history)...")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    ad = pd.read_parquet(AD_PARQ, columns=cols)
    dl = pd.read_parquet(DELIST_PARQ, columns=cols)
    full = pd.concat([ad, dl], ignore_index=True)
    full["date"] = pd.to_datetime(full["date"]).dt.strftime("%Y-%m-%d")
    full["board"] = [classify_board(t) for t in full["ticker"].to_numpy()]
    full = full[full["board"] > 0].copy()

    # Exact PIT cumulative trading days listed from full history (1990-2026)
    full = full.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    full["days_listed"] = full.groupby("ticker").cumcount() + 1

    # Slice from 2020-01-02 for >=180d lookback before 2021-01-04
    sub = full[full["date"] >= "2020-01-02"].copy()
    del full, ad, dl

    # Fix 689009.SH missing qfq_factor / adj_close
    na_q = sub["qfq_factor"].isna() | (sub["qfq_factor"] <= 0)
    if na_q.any():
        sub.loc[na_q, "qfq_factor"] = 1.0
        sub.loc[na_q, "adj_close"] = sub.loc[na_q, "close"]

    dates = np.array(sorted(sub["date"].unique()), dtype=str)
    tickers = np.array(sorted(sub["ticker"].unique()), dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype=str)
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    board_arr = np.array([classify_board(t) for t in tickers], dtype=np.int8)

    ti = sub["date"].map(d2i).to_numpy(dtype=np.int32)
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
    days_listed = make_mat(sub["days_listed"].to_numpy(), dtype=np.int32, fill=0)

    has_trade = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    adj_open = np.where(has_trade & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    adj_high = np.where(has_trade & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    adj_low = np.where(has_trade & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)

    # Forward-fill last valid adj_close & close_raw across suspended days for prev_close lookup
    adj_close_ff = pd.DataFrame(adj_close).ffill().to_numpy(dtype=np.float32)
    prev_adj_c = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_close_ff[:-1]])
    # Exact ex-dividend reference price in today's nominal scale:
    ref_prev_c = prev_adj_c * qfq

    print(f"[Loader 2/6] Matrix built ({T}x{N}) in {time.time()-t0:.1f}s. Loading PIT isST, float_mv, SW2...")
    # Load PIT isST & float_mv_yi
    val = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi"])
    val = val[(val["date"] >= "2020-01-02") & val["ticker"].isin(t2j)].copy()
    v_ti = val["date"].map(d2i).to_numpy()
    v_tj = val["ticker"].map(t2j).to_numpy()
    ok_v = pd.notna(v_ti) & pd.notna(v_tj)
    v_ti = v_ti[ok_v].astype(np.int32)
    v_tj = v_tj[ok_v].astype(np.int32)

    is_st = np.full((T, N), np.nan, dtype=np.float32)
    is_st[v_ti, v_tj] = val.loc[ok_v, "isST"].to_numpy(dtype=np.float32)
    is_st_df = pd.DataFrame(is_st).ffill()
    is_st_bool = (is_st_df.fillna(0.0).to_numpy() > 0.5)

    # For dates > 2026-11-26 (where a_valuation_isst_pit ends), union st_universe.json safely
    st_json = json.load(open(ST_UNIV_JSON, encoding="utf-8"))
    st_codes = {str(x)[-6:].zfill(6) for x in (st_json.get("codes", st_json) if isinstance(st_json, dict) else st_json)}
    st_mask_j = np.array([c in st_codes for c in codes], dtype=bool)
    post_val_mask = dates > "2026-11-26"
    if post_val_mask.any():
        is_st_bool[post_val_mask, :] |= st_mask_j[None, :]

    float_mv = np.full((T, N), np.nan, dtype=np.float32)
    float_mv[v_ti, v_tj] = val.loc[ok_v, "float_mv_yi"].to_numpy(dtype=np.float32)
    # Fallback float_mv from close * oshare / 1e8 where missing (e.g. post 2026-11-26)
    est_fmv = close_raw * oshare / 1e8
    float_mv = np.where(np.isfinite(float_mv) & (float_mv > 0), float_mv, est_fmv).astype(np.float32)
    del val

    # SW2 mapping from W2B (100% ticker coverage!)
    w2b_dates = np.load(W2B_DIR / "dates.npy", allow_pickle=True).astype(str)
    w2b_tickers = np.load(W2B_DIR / "tickers.npy", allow_pickle=True).astype(str)
    w2b_sw2 = np.load(W2B_DIR / "sw_l2.npy")
    sw_vocab = json.load(open(W2B_DIR / "sw_vocab.json", encoding="utf-8"))
    sw2_names = sw_vocab["sw2"]
    unk2 = int(sw_vocab["unk2"])

    sw2 = np.full((T, N), unk2, dtype=np.int16)
    w_d_idx = np.array([d2i.get(str(d), -1) for d in w2b_dates], dtype=np.int32)
    w_t_idx = np.array([t2j.get(str(t), -1) for t in w2b_tickers], dtype=np.int32)
    valid_wd = w_d_idx >= 0
    valid_wt = w_t_idx >= 0
    sub_sw = w2b_sw2[np.ix_(valid_wd, valid_wt)]
    sw2[np.ix_(w_d_idx[valid_wd], w_t_idx[valid_wt])] = sub_sw
    # Forward-fill SW2 for dates > 2026-11-26
    last_w_ti = d2i.get("2026-11-26", T - 1)
    for ti_post in range(last_w_ti + 1, T):
        sw2[ti_post] = sw2[last_w_ti]

    # Limit up / Limit down / Return arrays (exact ex-div)
    pct_lim = np.where(board_arr == 2, 0.20, 0.10).astype(np.float32)[None, :]
    # ST limit change (5% before 2026-07-06 on 10cm) — ST excluded anyway, but keep accurate for market counts
    st_pct = np.where((board_arr[None, :] == 1) & (dates[:, None] < "2026-07-06"), 0.05, pct_lim)
    eff_lim = np.where(is_st_bool, st_pct, pct_lim)

    zt_px = round2_arr(ref_prev_c * (1.0 + eff_lim))
    dt_px = round2_arr(ref_prev_c * (1.0 - eff_lim))
    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    touched_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word = has_trade & (np.abs(high_raw - low_raw) <= 0.005)
    is_one_word_zt = is_zt & is_one_word

    ret1 = np.where(has_trade & (prev_adj_c > 0), adj_close / prev_adj_c - 1.0, np.nan).astype(np.float32)
    open_gap = np.where(has_trade & (prev_adj_c > 0), adj_open / prev_adj_c - 1.0, np.nan).astype(np.float32)

    print(f"[Loader 3/6] Computing technicals, market regime, & SW2 sector metrics...")
    # Forward-filled adj_close for rolling indicators (never look ahead!)
    ma5 = rolling_mean(adj_close_ff, 5, 3)
    ma10 = rolling_mean(adj_close_ff, 10, 5)
    ma20 = rolling_mean(adj_close_ff, 20, 10)
    ma60 = rolling_mean(adj_close_ff, 60, 20)

    r3 = adj_close_ff / np.vstack([np.full((3, N), np.nan, dtype=np.float32), adj_close_ff[:-3]]) - 1.0
    r5 = adj_close_ff / np.vstack([np.full((5, N), np.nan, dtype=np.float32), adj_close_ff[:-5]]) - 1.0
    r10 = adj_close_ff / np.vstack([np.full((10, N), np.nan, dtype=np.float32), adj_close_ff[:-10]]) - 1.0
    r20 = adj_close_ff / np.vstack([np.full((20, N), np.nan, dtype=np.float32), adj_close_ff[:-20]]) - 1.0

    # 5-day max gain up to day t: adj_close[t] / min(adj_close[t-5..t-1]) - 1
    min_c_5d = rolling_min(adj_close_ff, 5)
    min_c_prev5 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), min_c_5d[:-1]])
    max_gain_5d = adj_close_ff / np.maximum(min_c_prev5, 1e-6) - 1.0

    hi180 = rolling_max(np.where(has_trade, adj_high, np.nan), 180)
    lo180 = rolling_min(np.where(has_trade, adj_low, np.nan), 180)
    pos180 = np.where(hi180 > lo180, (adj_close_ff - lo180) / (hi180 - lo180), 0.5).astype(np.float32)

    hi60 = rolling_max(np.where(has_trade, adj_high, np.nan), 60)
    lo60 = rolling_min(np.where(has_trade, adj_low, np.nan), 60)
    pos60 = np.where(hi60 > lo60, (adj_close_ff - lo60) / (hi60 - lo60), 0.5).astype(np.float32)

    hi20 = rolling_max(np.where(has_trade, adj_high, np.nan), 20)
    lo20 = rolling_min(np.where(has_trade, adj_low, np.nan), 20)
    pos20 = np.where(hi20 > lo20, (adj_close_ff - lo20) / (hi20 - lo20), 0.5).astype(np.float32)

    vol_nan = np.where(has_trade, vol, np.nan)
    ma20_vol_raw = rolling_mean(vol_nan, 20, 5)
    ma20_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ma20_vol_raw[:-1]])
    vol_ma20_ratio = np.where(has_trade & (ma20_vol_prev > 0), vol / ma20_vol_prev, np.nan).astype(np.float32)
    prev_vol = np.vstack([np.full((1, N), np.nan, dtype=np.float32), vol[:-1]])
    vol_prev_ratio = np.where(has_trade & (prev_vol > 0), vol / prev_vol, np.nan).astype(np.float32)

    turn_nan = np.where(has_trade, turn, np.nan)
    ma3_turn = rolling_mean(turn_nan, 3, 1)
    ma3_turn_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ma3_turn[:-1]])
    turn_contract = np.where(has_trade & (ma3_turn_prev > 0), turn / ma3_turn_prev, np.nan).astype(np.float32)

    zt_f = is_zt.astype(np.float32)
    zt_cnt_3d = rolling_sum(zt_f, 3)
    zt_cnt_5d = rolling_sum(zt_f, 5)
    zt_cnt_60d = rolling_sum(zt_f, 60)
    max_ret_3d = rolling_max(ret1, 3)
    max_ret_5d = rolling_max(ret1, 5)

    # Candle microstructure on day t
    rng_t = np.maximum(high_raw - low_raw, 1e-6)
    upper_shadow_ratio = np.where(has_trade, (high_raw - np.maximum(open_raw, close_raw)) / rng_t, 0.0).astype(np.float32)
    lower_shadow_ratio = np.where(has_trade, (np.minimum(open_raw, close_raw) - low_raw) / rng_t, 0.0).astype(np.float32)
    clv = np.where(has_trade, (close_raw - low_raw) / rng_t, 0.5).astype(np.float32)
    body_pct = np.where(has_trade & (open_raw > 0), (close_raw - open_raw) / open_raw, 0.0).astype(np.float32)

    # Market-level daily stats (strictly non-ST for ZT/DT counts to match convention, plus total market amt)
    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6)
    mkt_amt = np.nansum(np.where(has_trade, amt, 0.0), axis=1)
    mkt_amt_ma20 = pd.Series(mkt_amt).rolling(20, min_periods=5).mean().shift(1).to_numpy(dtype=np.float64)
    mkt_amt_ratio20 = np.where(mkt_amt_ma20 > 0, mkt_amt / mkt_amt_ma20, 1.0)

    mkt_zt10 = np.sum(is_zt & non_st_tr & (board_arr[None, :] == 1), axis=1)
    mkt_zt20 = np.sum(is_zt & non_st_tr & (board_arr[None, :] == 2), axis=1)
    mkt_zt_tot = mkt_zt10 + mkt_zt20
    mkt_dt_tot = np.sum(is_dt & non_st_tr, axis=1)
    mkt_touched_zt = np.sum(touched_zt & non_st_tr, axis=1)
    mkt_zt_fail_rate = np.where(mkt_touched_zt > 0, (mkt_touched_zt - mkt_zt_tot) / mkt_touched_zt, 0.0)
    mkt_up_ratio = np.sum((ret1 > 0) & non_st_tr, axis=1) / np.maximum(1, np.sum(non_st_tr, axis=1))

    # Previous ZT premium & nuke count on day t
    prev_is_zt = np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]]) & non_st_tr
    mkt_zt_prev_prem = np.zeros(T, dtype=np.float64)
    mkt_zt_prev_open = np.zeros(T, dtype=np.float64)
    mkt_nuke_cnt = np.zeros(T, dtype=np.int32)
    for ti_d in range(1, T):
        m_pz = prev_is_zt[ti_d]
        if m_pz.any():
            mkt_zt_prev_prem[ti_d] = float(np.nanmean(ret1[ti_d, m_pz]))
            mkt_zt_prev_open[ti_d] = float(np.nanmean(open_gap[ti_d, m_pz]))
        # Nuke: prev ZT or high>=zt_px*0.99 closing <= -5% or DT today
        nuke_m = non_st_tr[ti_d] & ((prev_is_zt[ti_d] & (ret1[ti_d] <= -0.05)) | is_dt[ti_d])
        mkt_nuke_cnt[ti_d] = int(nuke_m.sum())

    # Index series (CSI300, CSI1000, ChiNext, sh000002, sz399107)
    dmp = pd.read_parquet(DMP_PARQ)
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp.set_index("date").reindex(dates)
    idx_5y = json.load(open(IDX_5Y_JSON, encoding="utf-8"))
    csi300_c = dmp["csi300_close"].to_numpy(dtype=np.float64)
    # Fill 2026-12-02 if missing from idx_5y
    for ti_d, ds_str in enumerate(dates):
        if not np.isfinite(csi300_c[ti_d]) and ds_str in idx_5y.get("sh000300", {}):
            csi300_c[ti_d] = float(idx_5y["sh000300"][ds_str])
    csi300_s = pd.Series(csi300_c).ffill()
    csi300_c = csi300_s.to_numpy(dtype=np.float64)
    csi1000_c = dmp["csi1000_close"].ffill().to_numpy(dtype=np.float64)
    chinext_c = dmp["chinext_close"].ffill().to_numpy(dtype=np.float64)

    idx_csi300_r5 = csi300_c / np.maximum(np.roll(csi300_c, 5), 1e-6) - 1.0
    idx_csi1000_r5 = csi1000_c / np.maximum(np.roll(csi1000_c, 5), 1e-6) - 1.0
    idx_chinext_r5 = chinext_c / np.maximum(np.roll(chinext_c, 5), 1e-6) - 1.0
    idx_csi300_r5[:5] = 0.0
    idx_csi1000_r5[:5] = 0.0
    idx_chinext_r5[:5] = 0.0

    # Sh000002 & sz399107 for exact 10d/30d severe abnormal volatility headroom
    sh_a_idx = np.array([idx_5y["sh000002"].get(str(d), np.nan) for d in dates], dtype=np.float64)
    sz_a_idx = np.array([idx_5y["sz399107"].get(str(d), np.nan) for d in dates], dtype=np.float64)
    sh_a_idx = pd.Series(sh_a_idx).ffill().bfill().to_numpy(dtype=np.float64)
    sz_a_idx = pd.Series(sz_a_idx).ffill().bfill().to_numpy(dtype=np.float64)

    # Precompute SW2 sector daily metrics (only for dates >= 2020-12-01 to save time)
    print(f"[Loader 4/6] Computing SW2 sector rankings & teammate ZT counts...")
    sw2_ret20_rank = np.full((T, N), 0.5, dtype=np.float32)
    sw2_ret5_rank = np.full((T, N), 0.5, dtype=np.float32)
    sw2_zt_cnt = np.zeros((T, N), dtype=np.int16)
    sw2_in_r20_rank = np.full((T, N), 0.5, dtype=np.float32)

    i_start_sw = max(0, d2i.get("2020-12-01", 0))
    for ti_d in range(i_start_sw, T):
        ok_m = has_trade[ti_d] & (~is_st_bool[ti_d]) & (sw2[ti_d] != unk2) & np.isfinite(r20[ti_d])
        if not ok_m.any():
            continue
        gids = sw2[ti_d, ok_m]
        r20_v = r20[ti_d, ok_m]
        r5_v = r5[ti_d, ok_m]
        zt_v = is_zt[ti_d, ok_m].astype(np.int32)
        s_df = pd.DataFrame({"gid": gids, "r20": r20_v, "r5": r5_v, "zt": zt_v})
        grp = s_df.groupby("gid").agg(r20=("r20", "mean"), r5=("r5", "mean"), zt=("zt", "sum"), n=("zt", "count"))
        grp_valid = grp[grp["n"] >= 3]
        if len(grp_valid) >= 5:
            rk20 = grp_valid["r20"].rank(pct=True).to_dict()
            rk5 = grp_valid["r5"].rank(pct=True).to_dict()
        else:
            rk20, rk5 = {}, {}
        zt_map = grp["zt"].to_dict()

        # In-sector 20d return rank
        s_df["in_rk20"] = s_df.groupby("gid")["r20"].rank(pct=True)
        ok_idx = np.where(ok_m)[0]
        sw2_in_r20_rank[ti_d, ok_idx] = s_df["in_rk20"].to_numpy(dtype=np.float32)
        for idx_k, j in enumerate(ok_idx):
            g = int(gids[idx_k])
            sw2_ret20_rank[ti_d, j] = rk20.get(g, 0.5)
            sw2_ret5_rank[ti_d, j] = rk5.get(g, 0.5)
            sw2_zt_cnt[ti_d, j] = int(zt_map.get(g, 0)) - int(is_zt[ti_d, j])

    print(f"[Loader 5/6] Loading KPL plates, zt_micro_tape, Top10 lockup, Margin, Fund, LHB, Notices...")
    # KPL plates: per date -> {plate_name: (rank_1based, cnt_stocks, set_codes)} and code -> list of plates
    kpl_by_date: dict[str, dict[str, Any]] = {}
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = o["date"]
            if dt_s < "2020-12-01":
                continue
            p_rank = {}
            c_plates = defaultdict(list)
            rk = 0
            for pl in o.get("plates", []):
                pname = pl.get("plate", "").strip()
                stks = pl.get("stocks", [])
                if pname and pname != "其他":
                    rk += 1
                    this_rk = rk
                else:
                    this_rk = 99
                c_set = set()
                for s in stks:
                    c6 = str(s[0]).strip().zfill(6)
                    c_set.add(c6)
                    c_plates[c6].append((pname, this_rk, len(stks)))
                p_rank[pname] = (this_rk, len(stks), c_set)
            kpl_by_date[dt_s] = {"plates": p_rank, "code_plates": dict(c_plates)}

    # zt_micro_tape lookup: (date, code) -> (board_count, open_board_count, seal_amount, first_seal_time)
    zt_tape_map: dict[tuple[str, str], tuple[int, int, float, str]] = {}
    conn_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    for dt_s, c6, bc, obc, samt, fst in conn_zt.execute(
        "SELECT trade_date, sec_code, board_count, open_board_count, seal_amount, first_seal_time FROM zt_micro_tape WHERE trade_date >= '2020-12-01'"
    ):
        zt_tape_map[(dt_s, str(c6).zfill(6))] = (int(bc or 1), int(obc or 0), float(samt or 0.0), str(fst or ""))
    conn_zt.close()

    # Top10 lockup merged (10cm + 20cm): code -> sorted list of (notice_date, report_date, lock_pct)
    p10 = json.load(open(TOP10_10CM, encoding="utf-8"))
    p20 = json.load(open(TOP10_20CM, encoding="utf-8"))
    holders_map: dict[str, list[tuple[str, str, float]]] = {}
    for src in (p10, p20):
        for c6, recs in src.items():
            c6z = str(c6).zfill(6)
            if recs:
                clean_recs = [(str(r[0])[:10], str(r[1])[:10], float(r[2])) for r in recs if len(r) >= 3 and r[2] is not None]
                if clean_recs:
                    holders_map[c6z] = sorted(clean_recs, key=lambda x: (x[0], x[1]))

    # Margin PIT: date_avail -> or per code sorted arrays? Build per-code (pit_avail_date, rzye)
    mdf = pd.read_parquet(MARGIN_PARQ, columns=["pit_avail_date", "code", "rzye"])
    mdf = mdf[mdf["pit_avail_date"] >= "2020-12-01"].sort_values(["code", "pit_avail_date"])
    margin_by_code: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c6, grp in mdf.groupby("code", sort=False):
        margin_by_code[str(c6).zfill(6)] = (
            grp["pit_avail_date"].astype(str).to_numpy(),
            grp["rzye"].to_numpy(dtype=np.float64),
        )
    del mdf

    # Fund holdings PIT: per code (pit_avail_date, hold_pct_float, hold_pct_float_qoq)
    fdf = pd.read_parquet(FUND_HOLD_PARQ, columns=["code", "pit_avail_date", "hold_pct_float", "hold_pct_float_qoq"])
    fdf = fdf[fdf["pit_avail_date"] >= "2020-01-01"].sort_values(["code", "pit_avail_date"])
    fund_by_code: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in fdf.groupby("code", sort=False):
        fund_by_code[str(c6).zfill(6)] = (
            grp["pit_avail_date"].astype(str).to_numpy(),
            grp["hold_pct_float"].fillna(0.0).to_numpy(dtype=np.float32),
            grp["hold_pct_float_qoq"].fillna(0.0).to_numpy(dtype=np.float32),
        )
    del fdf

    # LHB PIT: build (trade_date, code) -> (inst_net, lhasa_cnt, total_buy) with exact TRADE_ID dedup
    lb = pd.read_parquet(LHB_BUY_PARQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"])
    ls = pd.read_parquet(LHB_SELL_PARQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"])
    lb["TRADE_DATE"] = lb["TRADE_DATE"].astype(str).str[:10]
    ls["TRADE_DATE"] = ls["TRADE_DATE"].astype(str).str[:10]
    lb = lb[lb["TRADE_DATE"] >= "2020-12-01"]
    ls = ls[ls["TRADE_DATE"] >= "2020-12-01"]
    lhb_all = pd.concat([lb.assign(_side=1), ls.assign(_side=0)], ignore_index=True)
    lhb_all["c6"] = lhb_all["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb_map: dict[tuple[str, str], tuple[float, int]] = {}
    for (dt_s, c6), grp in lhb_all.groupby(["TRADE_DATE", "c6"], sort=False):
        seen_keys = set()
        inst_net = 0.0
        lhasa_cnt = 0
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
            if RE_INST.search(dept_s):
                inst_net += (bf - sf)
            if RE_LHASA.search(dept_s) and bf > 0:
                lhasa_cnt += 1
        lhb_map[(dt_s, c6)] = (inst_net / 1e4, lhasa_cnt)  # inst_net in 万元
    del lb, ls, lhb_all

    # CNINFO & REG_TOX PIT: per code sorted list of (trade_date_avail, is_tox90, is_reg10)
    print(f"[Loader 6/6] Loading CNINFO + Reg/Tox PIT notices (mode=ro)...")
    tox_dates_by_code: dict[str, np.ndarray] = {}
    reg_dates_by_code: dict[str, np.ndarray] = {}
    tox_tmp = defaultdict(list)
    reg_tmp = defaultdict(list)

    conn_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for c6, dt_avail, title in conn_cn.execute(
        "SELECT sec_code, trade_date_avail, title FROM notices WHERE trade_date_avail >= '2020-09-01'"
    ):
        ti_s = str(title or "")
        c6z = str(c6).zfill(6)
        dt_s = str(dt_avail)[:10]
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(dt_s)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(dt_s)
    conn_cn.close()

    rtx = pd.read_parquet(REG_TOX_PARQ)
    for r in rtx.itertuples(index=False):
        c6z = str(r.sec_code).zfill(6)
        pub_s = str(r.pub_datetime_cst)
        # Convert pub_datetime_cst to effective buy_date availability string
        dt_part = pub_s[:10]
        hhmm = pub_s[11:16] if len(pub_s) >= 16 else "00:00"
        ti_s = str(r.title or "")
        eff_dt = dt_part if hhmm <= "09:25" else dt_part + "_PM"
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(eff_dt)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(eff_dt)
    del rtx

    for c6, lst in tox_tmp.items():
        tox_dates_by_code[c6] = np.array(sorted(lst), dtype=str)
    for c6, lst in reg_tmp.items():
        reg_dates_by_code[c6] = np.array(sorted(lst), dtype=str)

    print(f"[Loader Done] Full PIT data ready in {time.time()-t0:.1f}s.")
    return {
        "dates": dates, "tickers": tickers, "codes": codes,
        "T": T, "N": N, "d2i": d2i, "t2j": t2j, "c2j": c2j, "board": board_arr,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "ref_prev_c": ref_prev_c, "qfq": qfq,
        "vol": vol, "amt": amt, "turn": turn, "oshare": oshare, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool, "float_mv": float_mv,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word, "is_one_word_zt": is_one_word_zt,
        "ret1": ret1, "open_gap": open_gap,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60,
        "r3": r3, "r5": r5, "r10": r10, "r20": r20, "max_gain_5d": max_gain_5d,
        "pos20": pos20, "pos60": pos60, "pos180": pos180,
        "vol_ma20_ratio": vol_ma20_ratio, "vol_prev_ratio": vol_prev_ratio, "turn_contract": turn_contract,
        "zt_cnt_3d": zt_cnt_3d, "zt_cnt_5d": zt_cnt_5d, "zt_cnt_60d": zt_cnt_60d,
        "max_ret_3d": max_ret_3d, "max_ret_5d": max_ret_5d,
        "upper_shadow_ratio": upper_shadow_ratio, "lower_shadow_ratio": lower_shadow_ratio,
        "clv": clv, "body_pct": body_pct,
        "mkt_amt_ratio20": mkt_amt_ratio20, "mkt_zt10": mkt_zt10, "mkt_zt20": mkt_zt20,
        "mkt_zt_tot": mkt_zt_tot, "mkt_dt_tot": mkt_dt_tot, "mkt_zt_fail_rate": mkt_zt_fail_rate,
        "mkt_up_ratio": mkt_up_ratio, "mkt_zt_prev_prem": mkt_zt_prev_prem, "mkt_zt_prev_open": mkt_zt_prev_open,
        "mkt_nuke_cnt": mkt_nuke_cnt,
        "csi300_c": csi300_c, "idx_csi300_r5": idx_csi300_r5, "idx_csi1000_r5": idx_csi1000_r5, "idx_chinext_r5": idx_chinext_r5,
        "sh_a_idx": sh_a_idx, "sz_a_idx": sz_a_idx,
        "sw2": sw2, "sw2_names": sw2_names, "unk2": unk2,
        "sw2_ret20_rank": sw2_ret20_rank, "sw2_ret5_rank": sw2_ret5_rank,
        "sw2_zt_cnt": sw2_zt_cnt, "sw2_in_r20_rank": sw2_in_r20_rank,
        "kpl_by_date": kpl_by_date, "zt_tape_map": zt_tape_map,
        "holders_map": holders_map, "margin_by_code": margin_by_code, "fund_by_code": fund_by_code,
        "lhb_map": lhb_map, "tox_dates_by_code": tox_dates_by_code, "reg_dates_by_code": reg_dates_by_code,
    }
