#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_panel_engine.py — Historical Survivorship-Free Panel, Benchmark Splicing & Daily-Bar Execution Engine (2011–2026)

Zero yfinance (D12). Read-only on all upstream parquets/JSON/SQLite (?mode=ro).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import datetime
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_ISST_PQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
W1B_PQ = DATA_DIR / "v3_deps/w1b_daily_pit_panel_2016_2026.parquet"
CSI300_PQ = SIM / "output/extreme_commodities_3ring_backtest_20261125/data_cache/csi300.parquet"
SH000001_CSV = SIM / "backtest/2026-08-24/sh000001_index.csv"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
BREADTH_PQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/breadth_daily_2005_20261125.parquet"
MACRO_PAIN_PQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/macro_pain_daily_2005_20261125.parquet"
V3_RAW_PQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/v3_raw_panel_2016_20261125.parquet"

HOLDERS_ALL_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"
KPL_MERGED_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
KPL_5Y_JSONL = DATA_DIR / "kpl_plates_5y_2021_2026_complete.jsonl"
DB_XQ_GB = DATA_DIR / "xueqiu_guba_5y_pit.db"
DB_COMM = DATA_DIR / "astock_community_5y_pit.db"
DB_PIT_NOTICES = DATA_DIR / "cninfo_notices_5y_pit.db"
CSRC_PIT_CSV = DATA_DIR / "csrc_industry_pit_clean.csv"
CSRC_L2_CSV = DATA_DIR / "csrc_industry_l2.csv"
FUND_BASIC_PQ = DATA_DIR / "a_fundamentals_pit_2015_2026.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
US_ALL_PQ = DATA_DIR / "us_price_db/all_daily.parquet"
COMM_DIR = SIM / "output/extreme_commodities_3ring_backtest_20261125"
CN_FUT_PQ = COMM_DIR / "data_cache/cn_futures_close.parquet"
GL_FUT_PQ = COMM_DIR / "data_cache/global_futures_close.parquet"
THREE_RING_JSON = COMM_DIR / "three_ring_mapping.json"
FROZEN_ML_PKL = CACHE_DIR / "frozen_20241231_ml.pkl"
REBUILD_FULL_PKL = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/rebuild_assets_full.pkl"


def compute_listed_days_map() -> pd.DataFrame:
    """Compute exact total trading days listed since 1990 for every (ticker, date) >= 2011-01-01."""
    cols = ["date", "ticker"]
    da = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=cols).to_table().to_pandas()
    da["dl"] = np.int8(0)
    dd = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=cols).to_table().to_pandas()
    dd["dl"] = np.int8(1)
    df = pd.concat([da, dd], ignore_index=True)
    del da, dd
    df["c6"] = df["ticker"].astype(str).str[:6]
    suf = df["ticker"].astype(str).str[-3:]
    df = df[df["c6"].str.startswith(("00", "60", "30", "688", "689")) & suf.isin([".SH", ".SZ"])].copy()
    df["dt"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df[df["dt"] <= "2026-11-26"].sort_values(["ticker", "dt", "dl"]).drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    df["listed_days"] = (df.groupby("ticker", sort=False).cumcount() + 1).astype(np.int32)
    df = df[df["dt"] >= "2011-01-01"][["ticker", "dt", "listed_days"]].copy().reset_index(drop=True)
    return df


def load_historical_panel() -> dict[str, Any]:
    """
    Build survivorship-bias-free daily panel 2011-01-01 .. 2026-11-26 with exact PIT isST,
    float_mv_yi, historical price-limit regimes (pre-2020-08 CYB 10% vs post 20%, KCB 2019-07-29+),
    and full trailing OHLCV features.
    """
    t0 = time.time()
    print("[Panel] 1/4 Computing true 1990..2026 listed_days...", flush=True)
    ld_df = compute_listed_days_map()
    dl_tickers = set(
        ds.dataset(A_DELISTED_PQ, format="parquet")
        .scanner(columns=["ticker"])
        .to_table()
        .to_pandas()["ticker"]
        .astype(str)
        .unique()
    )

    print("[Panel] 2/4 Loading 2011..2026-11-26 active + delisted OHLCV + PIT isST/MV...", flush=True)
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn"]
    flt = (ds.field("date") >= pd.Timestamp("2011-01-01")) & (ds.field("date") <= pd.Timestamp("2026-11-26"))
    da = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    da["dl"] = np.int8(0)
    dd = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    dd["dl"] = np.int8(1)
    df = pd.concat([da, dd], ignore_index=True)
    del da, dd
    df["c6"] = df["ticker"].astype(str).str[:6]
    suf = df["ticker"].astype(str).str[-3:]
    df = df[df["c6"].str.startswith(("00", "60", "30", "688", "689")) & suf.isin([".SH", ".SZ"])].copy()
    df["dt"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df.sort_values(["ticker", "dt", "dl"]).drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    df = df.merge(ld_df, on=["ticker", "dt"], how="left")
    del ld_df
    df["listed_days"] = df["listed_days"].fillna(999).astype(np.int32)
    df["is_delisted_ticker"] = df["ticker"].isin(dl_tickers).to_numpy(bool)
    df.drop(columns=["date", "dl"], inplace=True)

    # Merge exact PIT isST & float_mv_yi (2015-01-05 .. 2026-11-26)
    val = ds.dataset(VAL_ISST_PQ, format="parquet").scanner(
        columns=["date", "code", "isST", "float_mv_yi", "total_mv_yi"],
        filter=(ds.field("date") >= "2015-01-05") & (ds.field("date") <= "2026-11-26"),
    ).to_table().to_pandas()
    val = val.rename(columns={"date": "dt", "code": "c6"})
    val["c6"] = val["c6"].astype(str).str.zfill(6)
    val = val.drop_duplicates(["c6", "dt"], keep="first")
    df = df.merge(val, on=["c6", "dt"], how="left")
    del val

    df["is_st"] = (df["isST"].fillna(0).to_numpy(np.int8) == 1)
    df["turn_pct"] = (df["turn"].fillna(0.0).to_numpy(float) * 100.0).astype(np.float32)
    mcap_raw = df["close"].to_numpy(float) * df["oshare"].fillna(0.0).to_numpy(float) / 1e8
    mcap_amt = np.where(df["turn"].fillna(0.0).to_numpy(float) > 0, df["amount"].fillna(0.0).to_numpy(float) / df["turn"].to_numpy(float) / 1e8, 50.0)
    fmv = df["float_mv_yi"].to_numpy(float)
    df["mcap_yi"] = np.where(np.isfinite(fmv) & (fmv > 0), fmv, np.where(mcap_raw > 0, mcap_raw, mcap_amt)).astype(np.float32)
    df.drop(columns=["isST", "float_mv_yi"], inplace=True)

    print("[Panel] 3/4 Computing historical limit regimes, streaks & rolling OHLCV features...", flush=True)
    df = df.sort_values(["ticker", "dt"]).reset_index(drop=True)
    all_dts = sorted(df["dt"].unique().tolist())
    d2i_cal = {d: i for i, d in enumerate(all_dts)}
    df["d_idx"] = df["dt"].map(d2i_cal).astype(np.int32)

    close_v = df["close"].to_numpy(float)
    open_v = df["open"].to_numpy(float)
    high_v = df["high"].to_numpy(float)
    low_v = df["low"].to_numpy(float)
    ac_raw = df["adj_close"].to_numpy(float)
    vol_v = df["volume"].fillna(0.0).to_numpy(float)
    adjf = np.where((close_v > 0) & np.isfinite(ac_raw) & (ac_raw > 0), ac_raw / close_v, 1.0)
    ac_v = np.where(np.isfinite(ac_raw) & (ac_raw > 0), ac_raw, close_v)
    df["adjf"] = adjf.astype(np.float64)
    df["adj_c"] = ac_v.astype(np.float64)
    df["adj_o"] = (open_v * adjf).astype(np.float64)
    df["adj_h"] = (high_v * adjf).astype(np.float64)
    df["adj_l"] = (low_v * adjf).astype(np.float64)

    g = df.groupby("ticker", sort=False)
    prev_ac = g["adj_c"].shift(1).to_numpy(float)
    prev_c_raw = g["close"].shift(1).to_numpy(float)
    prev_adjf = g["adjf"].shift(1).to_numpy(float)
    pre_c = np.where((prev_c_raw > 0) & (prev_adjf > 0) & (adjf > 0), prev_c_raw * prev_adjf / adjf, np.nan)
    df["pre_c"] = pre_c.astype(np.float64)
    df["prev_d_idx"] = g["d_idx"].shift(1).fillna(-99).to_numpy(np.int32)

    c6_s = df["c6"].astype(str)
    dt_s = df["dt"].astype(str)
    ld_v = df["listed_days"].to_numpy(np.int32)
    is_st = df["is_st"].to_numpy(bool)

    is_kcb20 = c6_s.str.startswith(("688", "689")).to_numpy(bool) & (dt_s.to_numpy() >= "2019-07-29") & (ld_v > 5)
    is_cyb20 = c6_s.str.startswith(("300", "301")).to_numpy(bool) & (dt_s.to_numpy() >= "2020-08-24")
    is_20_eff = is_kcb20 | is_cyb20
    is_nolim_ipo = (
        (c6_s.str.startswith(("688", "689")).to_numpy(bool) & (ld_v <= 5))
        | (c6_s.str.startswith(("300", "301")).to_numpy(bool) & (dt_s.to_numpy() >= "2020-08-24") & (ld_v <= 5))
    )
    df["is_20_eff"] = is_20_eff

    lim = np.where(is_st, 0.05, np.where(is_20_eff, 0.20, 0.10))
    zt_px = np.where(np.isfinite(pre_c) & (pre_c > 0), np.floor(pre_c * (1.0 + lim) * 100.0 + 0.5) / 100.0, np.nan)
    dt_px = np.where(np.isfinite(pre_c) & (pre_c > 0), np.floor(pre_c * (1.0 - lim) * 100.0 + 0.5) / 100.0, np.nan)
    df["zt_px"] = zt_px
    df["dt_px"] = dt_px

    ret_1d = np.where((prev_ac > 0) & (ac_v > 0), ac_v / prev_ac - 1.0, np.nan)
    o_pct = np.where((pre_c > 0) & (open_v > 0), open_v / pre_c - 1.0, np.nan)
    l_pct = np.where((pre_c > 0) & (low_v > 0), low_v / pre_c - 1.0, np.nan)
    h_pct = np.where((pre_c > 0) & (high_v > 0), high_v / pre_c - 1.0, np.nan)
    oc_ret = np.where((open_v > 0) & (close_v > 0), close_v / open_v - 1.0, np.nan)
    df["ret_1d"] = ret_1d.astype(np.float32)
    df["o_pct"] = o_pct.astype(np.float32)
    df["l_pct"] = l_pct.astype(np.float32)
    df["oc_ret"] = oc_ret.astype(np.float32)

    r_th = np.where(is_st, 0.045, np.where(is_20_eff, 0.195, 0.095))
    max_r = np.where(is_20_eff, 0.22, 0.12)
    vp_raw = (vol_v > 0) & np.isfinite(pre_c) & (pre_c > 0) & (~is_st) & (~is_nolim_ipo) & (ld_v >= 2)
    is_zt_raw = vp_raw & (close_v >= zt_px - 0.011) & (ret_1d >= r_th) & (np.abs(ret_1d) <= max_r)
    is_dt_raw = vp_raw & (close_v <= dt_px + 0.011) & (ret_1d <= -r_th) & (np.abs(ret_1d) <= max_r)
    is_yz_raw = is_zt_raw & (open_v >= zt_px - 0.011) & (low_v >= zt_px - 0.011)
    is_yz_dt = is_dt_raw & (open_v <= dt_px + 0.011) & (high_v <= dt_px + 0.011)
    touch_zt = vp_raw & ((high_v >= zt_px - 0.011) | (h_pct >= np.where(is_20_eff, 0.198, 0.098)))

    # Post-IPO opening guard: exclude initial unbroken IPO yizi runs from polluting 2016-2020 streaks/pools
    non_yz_trd = ((vol_v > 0) & (ld_v >= 2) & (~is_yz_raw) & (~is_nolim_ipo)).astype(np.int32)
    df["_nyz"] = non_yz_trd
    cum_nyz = g["_nyz"].cumsum().to_numpy(np.int32)
    df.drop(columns=["_nyz"], inplace=True)
    age_gate = np.where(is_20_eff, ld_v > 10, ld_v > 20) & (cum_nyz >= 5)

    df["is_zt"] = is_zt_raw
    df["is_dt"] = is_dt_raw
    df["touch_zt"] = touch_zt
    df["is_yizi"] = is_yz_raw
    df["is_yizi_dt"] = is_yz_dt
    df["age_ok"] = age_gate
    df["buyable_open"] = (vol_v > 0) & np.isfinite(pre_c) & (pre_c > 0) & (~is_st) & (~is_nolim_ipo) & age_gate & (open_v > 0) & (~is_yz_raw) & (open_v < zt_px - 0.005) & (np.abs(o_pct) < max_r)

    # Exact consecutive streak & yizi streak along ticker bars
    tk_v = df["ticker"].to_numpy()
    n_tot = len(df)
    stk = np.zeros(n_tot, dtype=np.int16)
    ystk = np.zeros(n_tot, dtype=np.int16)
    ptk = ""
    cs = cy = 0
    for i in range(n_tot):
        tk = tk_v[i]
        if tk != ptk:
            cs = cy = 0
            ptk = tk
        cs = (cs + 1) if is_zt_raw[i] else 0
        cy = (cy + 1) if is_yz_raw[i] else 0
        stk[i] = cs
        ystk[i] = cy
    df["streak"] = stk
    df["yz_streak"] = ystk
    df["prev_streak"] = g["streak"].shift(1).fillna(0).to_numpy(np.int16)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).to_numpy(bool)
    df["prev2_is_zt"] = g["is_zt"].shift(2).fillna(False).to_numpy(bool)
    df["prev_is_yizi"] = g["is_yizi"].shift(1).fillna(False).to_numpy(bool)
    df["prev_age_ok"] = g["age_ok"].shift(1).fillna(False).to_numpy(bool)

    # Rolling OHLCV indicators for 1to2, 2to3, 3to4, fangong, 20cm, ML cards
    df["f_d0_close"] = g["adj_c"].shift(1)
    df["f_d0_pct"] = g["ret_1d"].shift(1)
    df["f_ret_pre10"] = df["f_d0_close"] / (g["adj_c"].shift(11) + 1e-9) - 1.0
    df["f_max20_d0"] = g["adj_h"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).max())
    df["f_max60_d0"] = g["adj_h"].transform(lambda s: s.shift(1).rolling(60, min_periods=20).max())
    df["f_min20_d0"] = g["adj_l"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).min())
    df["f_dd20_d0"] = df["f_d0_close"] / (df["f_max20_d0"] + 1e-9)
    df["f_dd60_d0"] = df["f_d0_close"] / (df["f_max60_d0"] + 1e-9)
    df["f_pos20_d0"] = (df["f_d0_close"] - df["f_min20_d0"]) / (df["f_max20_d0"] - df["f_min20_d0"] + 1e-9)
    df["f_vol_ma5_d0"] = g["amount"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    df["f_amt_ma20"] = g["amount"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    df["f_amt_pre20"] = g["amount"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    df["f_vol_ratio5"] = df["amount"] / (df["f_vol_ma5_d0"] + 1e-9)
    df["zt_int"] = df["is_zt"].astype(np.int8)
    df["f_zt_cnt_pre20"] = g["zt_int"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).sum()).fillna(0)
    df["zt_cnt_60d"] = g["zt_int"].transform(lambda s: s.rolling(60, min_periods=1).sum()).fillna(0)
    df["f_break60"] = (df["adj_c"] >= df["f_max60_d0"] * 0.998).astype(np.int8)

    # Rolling MA / 250d / 1y / 3d ret (used for 20cm/2to3/3to4/fangong)
    ma5 = g["adj_c"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    ma10 = g["adj_c"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    ma20 = g["adj_c"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    ma60 = g["adj_c"].transform(lambda s: s.rolling(60, min_periods=40).mean())
    df["ma5_pre"] = g["adj_c"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
    df["hi20_pre"] = df["f_max20_d0"]
    df["hi60_pre"] = df["f_max60_d0"]
    df["ret3"] = df["adj_c"] / (g["adj_c"].shift(3) + 1e-9) - 1.0
    min250_l = g["adj_l"].transform(lambda s: s.rolling(250, min_periods=60).min())
    max250_h = g["adj_h"].transform(lambda s: s.rolling(250, min_periods=60).max())
    df["off_low_250d"] = (df["adj_c"] / (min250_l + 1e-9) - 1.0) * 100.0
    df["dd_1y_high"] = df["adj_c"] / (max250_h + 1e-9) - 1.0
    df["abn_above_ma10"] = (np.isfinite(ma10) & (df["adj_c"] >= ma10 * 0.995)).astype(np.float32)
    df["ma_bull_score"] = (
        (ma5 > ma10).astype(np.float32)
        + (ma10 > ma20).astype(np.float32)
        + (ma20 > ma60).astype(np.float32)
        + (df["adj_c"] > ma20).astype(np.float32)
    )

    # D1 seal tightness proxy (clean_wf_1to2_v14_ironclad_master.py lines 157-166)
    d1_ent = (close_v - open_v) / (np.where(np.isfinite(pre_c) & (pre_c > 0), pre_c, close_v) + 1e-9)
    df["d1_seal_tightness"] = (
        (close_v == high_v).astype(float) * 30.0
        + np.clip(np.nan_to_num(l_pct, 0.0) * 100.0, -10.0, 10.0) * 1.5
        + np.clip(np.nan_to_num(d1_ent, 0.0) * 100.0, 0.0, 10.0) * 2.0
        - np.where(df["f_vol_ratio5"].fillna(1.0) > 4.0, 15.0, 0.0)
    ).astype(np.float32)
    rng0 = df["adj_h"] - df["adj_l"]
    df["upsh"] = np.where(rng0 > np.maximum(df["pre_c"].fillna(0) * 1e-4, 1e-6), (df["adj_h"] - np.maximum(df["adj_o"], df["adj_c"])) / rng0, 0.0).astype(np.float32)

    # Cross-sectional mcap percentile on >= 2015-01-05 (for L3_mcap_pct_t1)
    mc_valid = (~df["is_st"]) & (df["volume"] > 0) & (df["listed_days"] > 20) & (df["dt"] >= "2015-01-05")
    df["mcap_pct"] = np.nan
    df.loc[mc_valid, "mcap_pct"] = df[mc_valid].groupby("dt")["mcap_yi"].rank(pct=True).astype(np.float32)
    df["cum_turn20"] = g["turn_pct"].transform(lambda s: s.rolling(20, min_periods=5).sum()).astype(np.float32)

    # T+1 raw pool helper o2t1c_030
    t1_ac = g["adj_c"].shift(-1).to_numpy(float)
    t1_d = g["d_idx"].shift(-1).fillna(-99).to_numpy(np.int32)
    ao_v = df["adj_o"].to_numpy(float)
    d_idx_v = df["d_idx"].to_numpy(np.int32)
    valid_op = (ao_v > 0) & (d_idx_v - df["prev_d_idx"].to_numpy(np.int32) <= 3)
    df["o2t1c_030"] = np.where(valid_op & (t1_ac > 0) & (t1_d - d_idx_v <= 5), t1_ac / ao_v - 1.0 - 0.0030, np.nan).astype(np.float32)

    # Store per-ticker CSR index for fast daily-bar execution & OH history
    df = df.reset_index(drop=True)
    tk_arr = df["ticker"].to_numpy()
    chg = np.flatnonzero(np.concatenate([[True], tk_arr[1:] != tk_arr[:-1], [True]]))
    tk_ranges = {str(tk_arr[chg[k]]): (int(chg[k]), int(chg[k + 1])) for k in range(len(chg) - 1)}

    c6_arr = df["c6"].to_numpy()
    c6_tickers: dict[str, list[str]] = defaultdict(list)
    for tk in tk_ranges:
        c6_tickers[tk[:6]].append(tk)

    # Daily calendar arrays & next-market-day map (only 2015-01-05 .. 2026-11-26 for eval/warmup)
    eval_dts = [d for d in all_dts if d >= "2015-01-05"]
    nxt_mkt_dt = {eval_dts[i]: eval_dts[i + 1] for i in range(len(eval_dts) - 1)}

    print(f"[Panel] 4/4 Panel ready: {len(df):,} rows ({df['ticker'].nunique()} tickers, {df.loc[df['is_delisted_ticker'], 'ticker'].nunique()} delisted) in {time.time()-t0:.1f}s", flush=True)
    return {
        "df": df,
        "all_dts": all_dts,
        "eval_dts": eval_dts,
        "d2i_cal": d2i_cal,
        "nxt_mkt_dt": nxt_mkt_dt,
        "tk_ranges": tk_ranges,
        "c6_tickers": dict(c6_tickers),
        "dl_tickers": dl_tickers,
    }

def build_benchmarks_and_macro(panel: dict[str, Any]) -> dict[str, Any]:
    """Build exact 2015-01-05..2026-11-26 benchmarks, sh000002/sz399107 splices, and causal T-1 macro table."""
    t0 = time.time()
    df = panel["df"]
    eval_dts = panel["eval_dts"]

    # 1. Survivorship-free Equal-Weight All-A return directly from panel
    sub_ew = df[(df["dt"] >= "2015-01-05") & (df["volume"] > 0) & df["ret_1d"].notna() & (df["ret_1d"].abs() <= 0.35)][["dt", "ret_1d"]].copy()
    sub_ew["up_flag"] = (sub_ew["ret_1d"] > 0).astype(np.float64)
    ew_grp = sub_ew.groupby("dt", sort=True).agg(ew_ret=("ret_1d", "mean"), up_ratio=("up_flag", "mean")).reindex(eval_dts)
    ew_grp["ew_ret"] = ew_grp["ew_ret"].fillna(0.0)
    ew_grp["up_ratio"] = ew_grp["up_ratio"].fillna(0.5)
    ew_grp["ew_lvl"] = (1.0 + ew_grp["ew_ret"]).cumprod()
    ew_grp["ew_dd60"] = ew_grp["ew_lvl"] / ew_grp["ew_lvl"].rolling(60, min_periods=10).max() - 1.0
    ew_grp["pre_ew_dd60"] = ew_grp["ew_dd60"].shift(1).rolling(3, min_periods=1).min()

    # 2. Indices from breadth_daily (2005..2026-11-25) spliced with w1b (..2026-11-27) & csi300.parquet
    bp = pd.read_parquet(BREADTH_PQ)
    bp["dt"] = pd.to_datetime(bp["date"]).dt.strftime("%Y-%m-%d")
    bp = bp.sort_values("dt").drop_duplicates("dt")
    full_cal_2005 = bp["dt"].tolist()
    bp_idx = bp.set_index("dt")

    w1b_cols = set(pd.read_parquet(W1B_PQ).head(1).columns)
    w1b_want = [c for c in ["date", "dmp_sh_comp_close", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close", "dmp_ew_cc_ret"] if c in w1b_cols]
    w1b = pd.read_parquet(W1B_PQ, columns=w1b_want)
    w1b["dt"] = w1b["date"].astype(str).str[:10]
    w1b_m = w1b.set_index("dt")

    c300_pq = pd.read_parquet(CSI300_PQ)
    c300_pq["dt"] = pd.to_datetime(c300_pq.index).strftime("%Y-%m-%d")
    c300_pq = c300_pq.set_index("dt")

    # Unified index close series over eval_dts + pre-2015 tail for 60d/250d rolling
    pre_eval = [d for d in bp["dt"].tolist() if "2014-01-01" <= d < "2015-01-05"]
    idx_dts = pre_eval + eval_dts
    idx_df = pd.DataFrame({"dt": idx_dts}).set_index("dt")
    for dst, bcol, wcol in [
        ("csi300", "csi300_close", "dmp_csi300_close"),
        ("chinext", "chinext_close", "dmp_chinext_close"),
        ("csi1000", "csi1000_close", "dmp_csi1000_close"),
        ("sh_comp", "sh_comp_close", "dmp_sh_comp_close"),
    ]:
        s = bp_idx[bcol].reindex(idx_dts).copy() if bcol in bp_idx.columns else pd.Series(np.nan, index=idx_dts)
        if dst == "csi300":
            c3_over = c300_pq["csi300_close"].reindex(idx_dts)
            s = s.fillna(c3_over)
        if wcol in w1b_m.columns:
            w_over = w1b_m[wcol].reindex(idx_dts)
            s = s.fillna(w_over)
        idx_df[dst] = s.ffill()

    for col in ("csi300", "chinext", "csi1000", "sh_comp"):
        idx_df[f"{col}_ret"] = idx_df[col] / idx_df[col].shift(1) - 1.0
    idx_df["csi300_dd60"] = idx_df["csi300"] / idx_df["csi300"].rolling(60, min_periods=10).max() - 1.0
    idx_df["pre_c3_dd60"] = idx_df["csi300_dd60"].shift(1).rolling(3, min_periods=1).min()

    # Exact sh000002 & sz399107 splicing for headroom / 95% TP line
    idx5y = json.loads(IDX_5Y_JSON.read_text(encoding="utf-8"))
    sh02_off = {str(k)[:10]: float(v) for k, v in idx5y.get("sh000002", {}).items()}
    sz107_off = {str(k)[:10]: float(v) for k, v in idx5y.get("sz399107", {}).items()}
    sh01_df = pd.read_csv(SH000001_CSV)
    sh01_df["dt"] = sh01_df["date"].astype(str).str[:10]
    sh01_m = dict(zip(sh01_df["dt"], sh01_df["close"].astype(float)))
    # Anchor sh000002 on first official overlap date
    sh_anchor = min(d for d in sh02_off if d >= "2020-09-02")
    sh02_ratio = sh02_off[sh_anchor] / sh01_m.get(sh_anchor, float(idx_df.loc[sh_anchor, "sh_comp"]))
    sh000002_map = {}
    for d in eval_dts:
        if d in sh02_off:
            sh000002_map[d] = sh02_off[d]
        elif d in sh01_m:
            sh000002_map[d] = sh01_m[d] * sh02_ratio
        else:
            sh000002_map[d] = float(idx_df.loc[d, "sh_comp"]) * sh02_ratio

    # Build SZ Total-MV proxy from panel for pre-2020-09-02 (verified 0.999653 corr with sz399107!)
    sz_sub = df[(df["dt"] >= "2015-01-05") & (~df["is_st"]) & df["c6"].str.startswith(("00", "30")) & (df["volume"] > 0)].copy()
    sz_sub["tmv"] = np.where(sz_sub["total_mv_yi"].fillna(0) > 0, sz_sub["total_mv_yi"].fillna(0), sz_sub["mcap_yi"])
    sz_sub["w_ret"] = sz_sub["ret_1d"].clip(-0.22, 0.22).fillna(0.0) * sz_sub["tmv"].clip(0.0, 1e6)
    sz_mv_day = sz_sub.groupby("dt", sort=True).agg(wr=("w_ret", "sum"), mv=("tmv", "sum")).reindex(eval_dts).fillna(0.0)
    sz_r = np.where(sz_mv_day["mv"] > 0, sz_mv_day["wr"] / sz_mv_day["mv"], 0.0)
    sz_lvl = np.cumprod(1.0 + sz_r)
    sz_anchor = min(d for d in sz107_off if d >= "2020-09-02")
    sz_ai = eval_dts.index(sz_anchor)
    sz_scale = sz107_off[sz_anchor] / sz_lvl[sz_ai]
    sz399107_map = {}
    for i, d in enumerate(eval_dts):
        if d in sz107_off:
            sz399107_map[d] = sz107_off[d]
        else:
            sz399107_map[d] = float(sz_lvl[i] * sz_scale)

    # 3. Causal T-1 Macro Panel (for frozen 20cm/2to3 ML overlays)
    mp = pd.read_parquet(MACRO_PAIN_PQ, columns=["date", "cn_bond_10y", "us_vix"])
    mp["dt"] = pd.to_datetime(mp["date"]).dt.strftime("%Y-%m-%d")
    mp = mp.sort_values("dt").drop_duplicates("dt").set_index("dt")
    mp_al = mp.reindex(eval_dts).ffill()
    mp_al["macro_cn_bond_10y_t1"] = mp_al["cn_bond_10y"].shift(1)
    mp_al["us_vix_level_on"] = mp_al["us_vix"].shift(1)

    v3r = pd.read_parquet(V3_RAW_PQ, columns=["date", "big4_oil_ret"])
    v3r["dt"] = v3r["date"].astype(str).str[:10]
    v3r = v3r.sort_values("dt").drop_duplicates("dt").set_index("dt")
    v3r_al = v3r.reindex(eval_dts)
    nt_b4o_t1 = (v3r_al["big4_oil_ret"] * 100.0).shift(1)

    bp_amt = bp_idx["amount_pct_3y"].reindex(idx_dts).ffill().shift(1)
    anchor_pos = int(np.searchsorted(full_cal_2005, "2008-11-04"))
    cal2005_pos = {d: i for i, d in enumerate(full_cal_2005)}
    last_2005_i = len(full_cal_2005) - 1
    cyc_cos = {}
    extra = 0
    for d in eval_dts:
        if d in cal2005_pos:
            pos = cal2005_pos[d] - 1
        else:
            extra += 1
            pos = last_2005_i + extra - 1
        cyc_cos[d] = float(math.cos(2.0 * math.pi * (pos - anchor_pos) / 820.0))

    # Bank vs Tech 1d ret from panel CSRC/index or breadth? Compute bank vs tech proxy using Big4+large banks vs chiNext/tech or check if bank/tech exists in breadth!
    # Wait: check bank vs tech in w1b or compute cleanly from panel: c6 bank codes vs chinext!
    bank_codes = {"601398", "601288", "601988", "601939", "600036", "601166", "600000", "600016", "000001", "601328"}
    bk_ret = df[(df["dt"].isin(eval_dts)) & (df["c6"].isin(bank_codes))].groupby("dt")["ret_1d"].mean().reindex(eval_dts).fillna(0.0)
    tc_ret = idx_df["chinext_ret"].reindex(eval_dts).fillna(0.0)
    bank_vs_tech_t1 = ((bk_ret - tc_ret) * 100.0).shift(1)

    bp_turn = bp_idx["turn_pct_3y"].reindex(idx_dts).ffill().shift(1) if "turn_pct_3y" in bp_idx.columns else pd.Series(0.5, index=idx_dts)
    bp_mgn = bp_idx["margin_to_float_mcap_pct"].reindex(idx_dts).ffill().shift(1) if "margin_to_float_mcap_pct" in bp_idx.columns else pd.Series(2.0, index=idx_dts)
    amt5v60 = (
        bp_idx["total_amount_yi"].rolling(5, min_periods=1).mean()
        / bp_idx["total_amount_yi"].rolling(60, min_periods=10).mean().replace(0, np.nan)
    ).reindex(idx_dts).ffill().shift(1) if "total_amount_yi" in bp_idx.columns else pd.Series(1.0, index=idx_dts)

    comm_cyc_s = pd.Series(np.nan, index=eval_dts, dtype=float)
    if CN_FUT_PQ.exists() and GL_FUT_PQ.exists():
        cf_d = pd.read_parquet(CN_FUT_PQ)
        gf_d = pd.read_parquet(GL_FUT_PQ)
        cf_d.index = pd.to_datetime(cf_d.index).strftime("%Y-%m-%d")
        gf_d.index = pd.to_datetime(gf_d.index).strftime("%Y-%m-%d")
        f_idx = sorted(set(cf_d.index) | set(gf_d.index))
        gf_al = gf_d.reindex(f_idx).ffill()
        cf_al = cf_d.reindex(f_idx).ffill()
        cyc_df = pd.DataFrame({
            "f_ts": pd.to_datetime(f_idx),
            "comm_cyc_t1": ((gf_al["HG_F"].pct_change(5) + gf_al["GC_F"].pct_change(5) + cf_al["AL0"].pct_change(5)) * 100.0).to_numpy(float),
        }).sort_values("f_ts")
        eval_ts_df = pd.DataFrame({"dt": eval_dts, "e_ts": pd.to_datetime(eval_dts)}).sort_values("e_ts")
        mg_c = pd.merge_asof(eval_ts_df, cyc_df, left_on="e_ts", right_on="f_ts", direction="backward", allow_exact_matches=False)
        comm_cyc_s = pd.Series(mg_c["comm_cyc_t1"].to_numpy(float), index=mg_c["dt"].tolist()).reindex(eval_dts)

    bench_df = pd.DataFrame({
        "dt": eval_dts,
        "csi300_close": idx_df["csi300"].reindex(eval_dts).to_numpy(float),
        "csi300_ret": idx_df["csi300_ret"].reindex(eval_dts).fillna(0.0).to_numpy(float),
        "pre_c3_dd60": idx_df["pre_c3_dd60"].reindex(eval_dts).fillna(0.0).to_numpy(float),
        "chinext_ret": idx_df["chinext_ret"].reindex(eval_dts).fillna(0.0).to_numpy(float),
        "csi1000_ret": idx_df["csi1000_ret"].reindex(eval_dts).fillna(0.0).to_numpy(float),
        "ew_ret": ew_grp["ew_ret"].to_numpy(float),
        "up_ratio": ew_grp["up_ratio"].to_numpy(float),
        "pre_ew_dd60": ew_grp["pre_ew_dd60"].fillna(0.0).to_numpy(float),
        "sh000002_close": [sh000002_map[d] for d in eval_dts],
        "sz399107_close": [sz399107_map[d] for d in eval_dts],
        "macro_cn_bond_10y_t1": mp_al["macro_cn_bond_10y_t1"].to_numpy(float),
        "us_vix_level_on": mp_al["us_vix_level_on"].to_numpy(float),
        "nt_big4_oil_ret_t1": nt_b4o_t1.to_numpy(float),
        "mkt_amt_pct_3y_t1": bp_amt.reindex(eval_dts).to_numpy(float),
        "mkt_turn_pct_3y_t1": bp_turn.reindex(eval_dts).to_numpy(float),
        "mkt_margin_to_float_pct_t1": bp_mgn.reindex(eval_dts).to_numpy(float),
        "L1_amt_ratio5v60_t1": amt5v60.reindex(eval_dts).to_numpy(float),
        "comm_cyc_t1": comm_cyc_s.reindex(eval_dts).to_numpy(float),
        "th_macro_40m_cycle_cos_t1": [cyc_cos[d] for d in eval_dts],
        "mkt_csi1000_ret1d_t1": (idx_df["csi1000_ret"].shift(1) * 100.0).reindex(eval_dts).to_numpy(float),
        "mkt_bank_vs_tech_ret_t1": bank_vs_tech_t1.to_numpy(float),
    }).set_index("dt")

    print(f"[Bench] Built 2015..2026 benchmarks & macro in {time.time()-t0:.1f}s (2016-01-04 CSI300={bench_df.loc['2016-01-04','csi300_close']:.2f})", flush=True)
    return {
        "bench_df": bench_df,
        "sh000002_map": sh000002_map,
        "sz399107_map": sz399107_map,
    }

def build_daily_market_stats(panel: dict[str, Any], bench: dict[str, Any]) -> dict[str, Any]:
    """Compute exact daily market breadth, emotion, and T0_TAPE triggers across 2015-2026."""
    t0 = time.time()
    df = panel["df"]
    eval_dts = panel["eval_dts"]
    bench_df = bench["bench_df"]

    sub = df[df["dt"].isin(eval_dts) & (~df["is_st"]) & (df["volume"] > 0) & df["age_ok"]].copy()
    sub["is_main10"] = (~sub["is_20_eff"]) & sub["c6"].str.startswith(("00", "60"))
    sub["is_all10"] = ~sub["is_20_eff"]

    # Daily market aggregates (all 10cm = 00/60 + pre-2020-08 300; main10 = 00/60)
    sub["zt_10"] = sub["is_all10"] & sub["is_zt"]
    sub["zt_main10"] = sub["is_main10"] & sub["is_zt"]
    sub["zt_20"] = sub["is_20_eff"] & sub["is_zt"]
    sub["dt_10"] = sub["is_all10"] & sub["is_dt"]
    sub["dt_20"] = sub["is_20_eff"] & sub["is_dt"]
    sub["yz_zt"] = sub["is_zt"] & sub["is_yizi"]
    sub["brk_zt"] = sub["touch_zt"] & (~sub["is_zt"])
    sub["fb10_m"] = sub["is_main10"] & (sub["prev_streak"] == 1)
    sub["fb10_2b"] = sub["fb10_m"] & sub["is_zt"]
    sub["fb10_touch"] = sub["fb10_m"] & sub["touch_zt"]
    sub["s2_10"] = sub["is_main10"] & (sub["prev_streak"] == 2)
    sub["s2_3b"] = sub["s2_10"] & sub["is_zt"]
    sub["s3_10"] = sub["is_main10"] & (sub["prev_streak"] == 3)
    sub["s3_dt"] = sub["s3_10"] & sub["is_dt"]
    sub["b4_brk"] = sub["is_main10"] & (sub["prev_streak"] >= 4) & (~sub["is_zt"])
    sub["b4_brk_dt"] = sub["b4_brk"] & sub["is_dt"]
    sub["nuke_10"] = sub["is_main10"] & (sub["prev_streak"] >= 2) & (sub["ret_1d"] <= -0.09)
    sub["pzt_oc"] = np.where(sub["prev_is_zt"] & sub["oc_ret"].notna(), sub["oc_ret"] * 100.0, np.nan)
    sub["zt_open_20"] = sub["is_20_eff"] & (sub["o_pct"] >= 0.195) & (sub["open"] >= sub["zt_px"] - 0.011)
    sub["fb20_deep"] = sub["is_20_eff"] & (sub["prev_streak"] == 1) & (sub["o_pct"] <= -0.03)
    sub["fb_auc"] = np.where(sub["is_main10"] & sub["prev_is_zt"] & (~sub["prev2_is_zt"]) & (sub["open"] > 0), sub["o_pct"], np.nan)
    sub["max_b10"] = np.where(sub["is_main10"] & sub["is_zt"], sub["streak"], 0)
    sub["max_b_all"] = np.where(sub["is_zt"], sub["streak"], 0)

    grp = sub.groupby("dt", sort=True)
    m = grp.agg(
        mkt_zt_cnt=("is_zt", "sum"),
        mkt10_zt_cnt=("zt_10", "sum"),
        mkt_main10_zt=("zt_main10", "sum"),
        mkt20_zt_cnt=("zt_20", "sum"),
        mkt10_dt_cnt=("dt_10", "sum"),
        mkt20_dt_cnt=("dt_20", "sum"),
        mkt_dt_cnt=("is_dt", "sum"),
        mkt_yizi_cnt=("yz_zt", "sum"),
        mkt_touch_zt=("touch_zt", "sum"),
        mkt_brk_zt=("brk_zt", "sum"),
        mkt_max_b10=("max_b10", "max"),
        mkt_max_ball=("max_b_all", "max"),
        fb10_cnt=("fb10_m", "sum"),
        fb10_2b=("fb10_2b", "sum"),
        fb10_touch=("fb10_touch", "sum"),
        s2_cnt=("s2_10", "sum"),
        s2_3b=("s2_3b", "sum"),
        s3_dt_cnt=("s3_dt", "sum"),
        b4_brk_cnt=("b4_brk", "sum"),
        b4_brk_dt=("b4_brk_dt", "sum"),
        nuke_cnt=("nuke_10", "sum"),
        zt_next_oc=("pzt_oc", "mean"),
        mkt20_0925_yizi_cnt=("zt_open_20", "sum"),
        mkt_0925_fb20_deep=("fb20_deep", "sum"),
        fb_auc_avg=("fb_auc", "mean"),
    ).reindex(eval_dts).fillna(0.0)

    m["mkt_broken_rate"] = np.where(m["mkt_touch_zt"] > 0, m["mkt_brk_zt"] / m["mkt_touch_zt"], 0.0)
    m["mkt_p12"] = np.where(m["fb10_cnt"] > 0, m["fb10_2b"] / m["fb10_cnt"], 0.0)
    m["mkt_p23"] = np.where(m["s2_cnt"] > 0, m["s2_3b"] / m["s2_cnt"], 0.0)
    m["d1_1to2_seal_rate"] = np.where(m["fb10_touch"] > 0, m["fb10_2b"] / m["fb10_touch"], 0.55)
    m["d1_1to2_promo_ma5"] = m["mkt_p12"].rolling(5, min_periods=1).mean()
    m["b4_r10"] = m["b4_brk_dt"].rolling(10, min_periods=1).sum() / np.maximum(1.0, m["b4_brk_cnt"].rolling(10, min_periods=1).sum())
    # Rebound rate for 4to5 f47 (past 10d >=4 board broken then next day ZT or positive? Wait check fast_4to5 f47!)
    # Check f47 exact def: broken 4+ board stock rebound ZT rate on next day over 10d; approximate cleanly via max(0, 1 - brk_dt/brk) or compute exact next-day ZT rebound!
    sub_b4 = sub[sub["is_main10"] & (sub["prev_streak"] >= 4) & (~sub["is_zt"])].copy()
    sub_b4_next = sub[["ticker", "d_idx", "is_zt", "ret_1d"]].copy()
    sub_b4_next["d_idx"] = sub_b4_next["d_idx"] - 1
    sub_b4 = sub_b4.merge(sub_b4_next, on=["ticker", "d_idx"], how="left", suffixes=("", "_nxt"))
    sub_b4["reb_ok"] = sub_b4["is_zt_nxt"].fillna(False)
    f47_d = sub_b4.groupby("dt").agg(n=("reb_ok", "size"), ok=("reb_ok", "sum")).reindex(eval_dts).fillna(0.0)
    # Shift by 1 so it's known as of sig_date! Wait: reb_ok uses next day (which equals sig_date when broken day <= prev_sig_date!)
    m["f47_reb_zt_r10"] = (f47_d["ok"].shift(1).rolling(10, min_periods=1).sum() / np.maximum(1.0, f47_d["n"].shift(1).rolling(10, min_periods=1).sum())).fillna(0.0)

    # CSI 300 1d / 5d returns
    m["csi300_ret"] = bench_df["csi300_ret"]
    c3 = bench_df["csi300_close"]
    m["csi300_5d"] = (c3 / c3.shift(5) - 1.0).fillna(0.0)

    # T0_TAPE triggers across 2015-2026 (strictly causal 8-day cooldown)
    idx_surge = (
        (bench_df["chinext_ret"] >= 0.035)
        | (bench_df["csi300_ret"] >= 0.025)
        | (bench_df["csi1000_ret"] >= 0.035)
    )
    deep_pre = (bench_df["pre_ew_dd60"] <= -0.06) | (bench_df["pre_c3_dd60"] <= -0.06)
    raw_tape = idx_surge & (bench_df["up_ratio"] >= 0.82) & deep_pre
    last_ti = -999
    trig_tape = []
    for i, d in enumerate(eval_dts):
        if bool(raw_tape.iloc[i]) and (i - last_ti > 8):
            trig_tape.append(True)
            last_ti = i
        else:
            trig_tape.append(False)
    m["raw_tape"] = raw_tape.to_numpy(bool)
    m["t0_tape_triggered"] = np.array(trig_tape, dtype=bool)
    m["mkt_max_b10"] = m["mkt_max_b10"].astype(int)

    print(f"[MktStats] Computed {len(m)} daily market snapshots & {int(m['t0_tape_triggered'].sum())} T0_TAPE events in {time.time()-t0:.1f}s", flush=True)
    return m

def load_ancillary_pit_sources(panel: dict[str, Any]) -> dict[str, Any]:
    """
    Load strictly read-only, causal PIT holders (2012-2026), Xueqiu (2012-2026),
    CSRC industry, CNINFO notices (2020-09-11+), and 8-year KPL engine (2018-04-03..2026-11-26).
    Zero yfinance (D12). SQLite strictly ?mode=ro.
    """
    t0 = time.time()
    # 1. Holders PIT (notice_date <= sig_date)
    holders: dict[str, list[tuple[str, str, float]]] = {}
    if HOLDERS_ALL_JSON.exists():
        raw_all = json.loads(HOLDERS_ALL_JSON.read_text(encoding="utf-8"))
        for ck, lst in raw_all.items():
            c6 = str(ck).zfill(6)
            recs = [(str(x[0])[:10], str(x[1])[:10], float(x[2])) for x in lst if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0])[:10] >= "2000-01-01" and x[2] is not None]
            if recs:
                holders[c6] = recs
    if HOLDERS_FREE_JSON.exists():
        raw_free = json.loads(HOLDERS_FREE_JSON.read_text(encoding="utf-8"))
        for ck, lst in raw_free.items():
            c6 = str(ck).zfill(6)
            if lst and c6 not in holders:
                by_ed: dict[str, list[Any]] = {}
                for it in lst:
                    nd = str(it.get("NOTICE_DATE") or "")[:10]
                    ed = str(it.get("END_DATE") or "")[:10]
                    rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                    if nd >= "2000-01-01" and ed and rt > 0:
                        rec = by_ed.setdefault(ed, [nd, 0.0])
                        rec[0] = min(rec[0], nd)
                        rec[1] += rt
                if by_ed:
                    holders[c6] = sorted([(v[0], ed, round(min(95.0, v[1]), 2)) for ed, v in by_ed.items()])

    # 2. CSRC industry lookup (PIT clean + a_fundamentals fallback + l2 fallback)
    csrc_pit_lookup: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    if CSRC_PIT_CSV.exists():
        df_cp = pd.read_csv(CSRC_PIT_CSV, dtype=str).fillna("")
        cc = "sec_code" if "sec_code" in df_cp.columns else "code"
        for r in df_cp.itertuples(index=False):
            c6 = str(getattr(r, cc))[-6:].zfill(6)
            csrc_pit_lookup[c6].append((str(r.start_date)[:10], str(r.end_date)[:10], str(r.industry)))
        for c6 in csrc_pit_lookup:
            csrc_pit_lookup[c6].sort()
    csrc_static: dict[str, str] = {}
    if CSRC_L2_CSV.exists():
        df_cl = pd.read_csv(CSRC_L2_CSV, dtype=str).fillna("")
        cc = "sec_code" if "sec_code" in df_cl.columns else "code"
        for r in df_cl.itertuples(index=False):
            csrc_static[str(getattr(r, cc))[-6:].zfill(6)] = str(r.industry)

    # 3. Xueqiu PIT timestamps (2012-08..2026-11-26) strictly mapped to effective trading day index
    eval_dts = panel["eval_dts"]
    all_dts = panel["all_dts"]
    xq_rows = []
    if DB_XQ_GB.exists():
        con1 = sqlite3.connect(f"file:{DB_XQ_GB}?mode=ro", uri=True)
        try:
            xq_rows.append(pd.read_sql_query(
                "SELECT CAST(post_id AS TEXT) AS pid, symbol AS c6, created_time_str AS ts FROM xueqiu_posts WHERE substr(created_time_str,1,10) <= '2026-11-26'",
                con1,
            ))
        finally:
            con1.close()
    if DB_COMM.exists():
        con2 = sqlite3.connect(f"file:{DB_COMM}?mode=ro", uri=True)
        try:
            x2 = pd.read_sql_query(
                "SELECT post_id AS pid, symbol AS c6, pub_datetime_cst AS ts FROM community_posts WHERE source='xueqiu' AND substr(pub_datetime_cst,1,10) <= '2026-11-26'",
                con2,
            )
            x2["pid"] = x2["pid"].astype(str).str.replace("xueqiu_", "", regex=False)
            xq_rows.append(x2)
        finally:
            con2.close()
    xq_df = pd.concat(xq_rows, ignore_index=True).drop_duplicates(["pid"]) if xq_rows else pd.DataFrame(columns=["pid", "c6", "ts"])
    xq_df["c6"] = xq_df["c6"].astype(str).str[:6].str.zfill(6)
    xq_df["dt"] = xq_df["ts"].astype(str).str[:10]
    xq_df["hm"] = xq_df["ts"].astype(str).str[11:19]
    pos = np.searchsorted(all_dts, xq_df["dt"].to_numpy(), side="left")
    n_c = len(all_dts)
    same_d = (pos < n_c) & (np.array(all_dts)[np.minimum(pos, n_c - 1)] == xq_df["dt"].to_numpy())
    eff = np.where(same_d & (xq_df["hm"].to_numpy() >= "09:25:00"), pos + 1, pos)
    ok_eff = eff < n_c
    xq_eff_df = pd.DataFrame({"c6": xq_df["c6"].to_numpy()[ok_eff], "eff": eff[ok_eff]}).sort_values(["c6", "eff"])
    xq_eff_map: dict[str, np.ndarray] = {c: g["eff"].to_numpy(np.int32) for c, g in xq_eff_df.groupby("c6", sort=False)}
    # Also map post dates for 2d raw timestamp check [d1_date 00:00:00, buy_date 09:25:00)
    xq_ts_map: dict[str, list[str]] = defaultdict(list)
    for c, ts_s in zip(xq_df["c6"].to_numpy(), xq_df["ts"].astype(str).to_numpy()):
        xq_ts_map[c].append(ts_s[:19])
    for c in xq_ts_map:
        xq_ts_map[c].sort()

    # 4. CNINFO PIT Notices (2020-09-11+ only) -> reg_10 / tox_90 / hard_cat
    TOX_RE = re.compile(r"(?:减持计划|股东减持|减持股份|减持.*(?:计划|预披露)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
    REG_INC = ("监管工作函", "监管函", "关注函", "重点监控", "停牌核查", "问询函", "通报批评", "公开谴责")
    REG_EXC = ("回复", "回函", "延期", "核查意见", "复牌", "募集资金", "监事", "独立董事", "保荐", "取消", "撤销")
    tox_ts_map: dict[str, list[str]] = defaultdict(list)
    reg_ts_map: dict[str, list[str]] = defaultdict(list)
    hard_ts_map: dict[str, list[str]] = defaultdict(list)
    ma_ts_map: dict[str, list[str]] = defaultdict(list)
    earn_ts_map: dict[str, list[str]] = defaultdict(list)
    HARD_PAT = re.compile(r"(重组|收购|股权转让|控制权|实控人变更|资产注入|借壳|重大合同|中标|战略合作|框架协议|投资设立)")
    MA_NPAT = re.compile(r"(重组|收购|股权转让|控制权变更|实控人变更|资产注入|借壳|重大合同|中标)")
    EARN_NPAT = re.compile(r"(业绩预增|业绩快报|扭亏为盈|半年度业绩|年度业绩|季度业绩|业绩预亏|亏损)")
    if DB_PIT_NOTICES.exists():
        con_n = sqlite3.connect(f"file:{DB_PIT_NOTICES}?mode=ro", uri=True)
        try:
            for sc, pdt, ti in con_n.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst <= '2026-11-26 23:59:59'"):
                c6 = str(sc)[:6].zfill(6)
                ts_s = str(pdt or "")[:19]
                t_s = str(ti or "")
                if TOX_RE.search(t_s):
                    tox_ts_map[c6].append(ts_s)
                if any(w in t_s for w in REG_INC) and not any(w in t_s for w in REG_EXC):
                    reg_ts_map[c6].append(ts_s)
                if HARD_PAT.search(t_s):
                    hard_ts_map[c6].append(ts_s)
                if MA_NPAT.search(t_s):
                    ma_ts_map[c6].append(ts_s)
                if EARN_NPAT.search(t_s):
                    earn_ts_map[c6].append(ts_s)
        finally:
            con_n.close()
    for mp_d in (tox_ts_map, reg_ts_map, hard_ts_map, ma_ts_map, earn_ts_map):
        for k in mp_d:
            mp_d[k].sort()

    # 5. SW2 PIT history (1990-2026)
    sw2_hist: dict[str, tuple[list[str], list[str], list[str]]] = {}
    if SW_PIT_PQ.exists():
        sw = pd.read_parquet(SW_PIT_PQ)
        sw = sw[sw["start_date"].astype(str).str[:10] <= "2026-11-26"].copy()
        sw21 = sw[sw["is_sw2021"]].sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
        sw14 = sw[~sw["is_sw2021"]].sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
        m_cw = sw14.merge(sw21, on="code", how="inner")
        xwalk = {}
        if not m_cw.empty:
            cw = m_cw.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt").sort_values(["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort").drop_duplicates("industry_code", keep="first")
            xwalk = dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))
        sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].map(xwalk))
        sw = sw[sw["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort")
        tmp_sw: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for r in sw.itertuples(index=False):
            tmp_sw[str(r.code).zfill(6)].append((str(r.start_date)[:10], str(r.sw1 or ""), str(r.sw2_res)))
        for c6, lst in tmp_sw.items():
            sw2_hist[c6] = ([x[0] for x in lst], [x[1] for x in lst], [x[2] for x in lst])

    # 6. Commodity 3-ring tier map
    comm_ring_map: dict[str, int] = {}
    if THREE_RING_JSON.exists():
        tm = json.loads(THREE_RING_JSON.read_text(encoding="utf-8"))
        for _, item in tm.get("commodities", {}).items():
            for tr, ky in [(1, "ring1"), (2, "ring2"), (3, "ring3")]:
                for tk in item.get(ky, []):
                    c6_t = str(tk)[:6].zfill(6)
                    if c6_t not in comm_ring_map or tr < comm_ring_map[c6_t]:
                        comm_ring_map[c6_t] = tr

    # 7. US Sector & US_CHAINS_S4 daily returns (1990-2026)
    us_sec_baskets = {
        "AI硬件/光模块": ["NVDA", "AVGO", "MRVL", "COHR", "LITE", "CIEN", "ANET", "VRT", "SMCI", "AAOI", "CRDO", "ALAB", "CLS", "FN"],
        "算力租赁/AI云": ["MSFT", "AMZN", "GOOGL", "META", "ORCL", "PLTR", "SNOW", "NET", "DDOG", "MDB", "CRM", "NOW"],
        "半导体设备芯片": ["TSM", "ASML", "AMAT", "LRCX", "KLAC", "MU", "AMD", "INTC", "TER", "ARM"],
        "机器人/智驾": ["TSLA", "ISRG", "SYM", "ROK", "CGNX", "MBLY", "AUR", "UBER", "RIVN"],
        "商业航天/军工": ["RKLB", "ASTS", "PL", "LMT", "NOC", "RTX", "KTOS", "AVAV", "LHX", "GD"],
        "医药/创新药": ["LLY", "NVO", "AMGN", "GILD", "REGN", "VRTX", "MRNA", "BIIB", "CRSP", "BNTX", "ALNY", "IONS", "TMO", "DHR"],
        "有色黄金": ["NEM", "AEM", "WPM", "RGLD", "KGC", "FNV", "FCX", "SCCO", "AA", "ALB", "SQM"],
        "消费电子/XR": ["AAPL", "QCOM", "SWKS", "QRVO", "GLW"],
        "电力/核电电网": ["CEG", "VST", "CCJ", "OKLO", "ETN", "PWR", "GEV"],
    }
    us_chains_s4 = {
        0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
        1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
        2: ["ETN", "PWR", "EME", "FIX", "GEV"],
        3: ["TSLA", "ENPH", "FSLR"],
        4: ["AAPL"],
        5: ["LLY", "NVO", "VRTX", "REGN"],
        6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
    }
    us_sec_daily: dict[str, dict[str, float]] = {}
    us_dates: list[str] = []
    us_s4_tk: dict[str, tuple[list[str], np.ndarray]] = {}
    if US_ALL_PQ.exists():
        all_utk = sorted({t for l in us_sec_baskets.values() for t in l} | {t for l in us_chains_s4.values() for t in l})
        us = pd.read_parquet(US_ALL_PQ, columns=["date", "ticker", "adj_close"])
        us = us[us["ticker"].isin(all_utk)].copy()
        us["dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
        us = us[(us["dt"] >= "2015-01-01") & (us["dt"] <= "2026-11-26")].sort_values(["ticker", "dt"])
        us["ret"] = us.groupby("ticker")["adj_close"].pct_change()
        udts: set[str] = set()
        for sec, tks in us_sec_baskets.items():
            mp = us[us["ticker"].isin(tks)].dropna(subset=["ret"]).groupby("dt")["ret"].mean().to_dict()
            us_sec_daily[sec] = {str(k): float(v) for k, v in mp.items()}
            udts.update(us_sec_daily[sec].keys())
        us_dates = sorted(udts)
        s4_all = {t for l in us_chains_s4.values() for t in l}
        for tk, g in us[us["ticker"].isin(s4_all)].groupby("ticker", sort=False):
            g = g.drop_duplicates("dt", keep="last").reset_index(drop=True)
            us_s4_tk[str(tk)] = (g["dt"].tolist(), g["ret"].to_numpy(float))

    print(f"[Anc] Holders={len(holders)}, XQ={len(xq_eff_map)}, Notices_tox={len(tox_ts_map)}, SW2={len(sw2_hist)}, Ring={len(comm_ring_map)} in {time.time()-t0:.1f}s", flush=True)
    return {
        "holders": holders,
        "csrc_pit": dict(csrc_pit_lookup),
        "csrc_static": csrc_static,
        "xq_eff_map": xq_eff_map,
        "xq_ts_map": dict(xq_ts_map),
        "tox_ts": dict(tox_ts_map),
        "reg_ts": dict(reg_ts_map),
        "hard_ts": dict(hard_ts_map),
        "ma_ts": dict(ma_ts_map),
        "earn_ts": dict(earn_ts_map),
        "sw2_hist": sw2_hist,
        "comm_ring_map": comm_ring_map,
        "us_sec_daily": us_sec_daily,
        "us_dates": us_dates,
        "us_s4_tk": us_s4_tk,
        "us_chains_s4": us_chains_s4,
    }

NON_THEME = {
    "其他", "公告", "ST板块", "三季报增长", "业绩增长", "半年报增长",
    "年报增长", "一季报增长", "中报增长", "次新股",
}
EVENT_BASKET_PLATES = {
    "公告", "其他", "ST板块", "次新股", "业绩增长", "一季报增长", "半年报增长", "中报增长", "三季报增长", "年报增长",
    "年报预增", "业绩预增", "股权转让", "实控人变更", "回购", "高送转", "举牌", "超跌反弹", "连板", "龙虎榜",
}
MA_PAT = re.compile(r"(重组|收购|股权转让|实控人变更|控制权变更|资产注入|借壳|控股|整合|中标|重大合同)")
TECH_PAT_TIMELESS = re.compile(
    r"(芯片|半导体|光刻|集成电路|软件|信创|云计算|大数据|人工智能|AI|机器人|智能制造|自动化|"
    r"通信|5G|光通信|卫星|航天|军工|锂电|光伏|储能|风电|氢能|新材料|消费电子|智能驾驶|无人驾驶|算力|华为)"
)
EARN_PAT = re.compile(r"(业绩|预增|扭亏|季报|年报|半年报|分红)")


def _split_terms(s: str) -> set[str]:
    out = set()
    for part in re.split(r"[+、,，/；;]", s or ""):
        part = part.strip()
        if not part:
            continue
        out.add(part)
        for x in re.split(r"[()（）]", part):
            x = x.strip()
            if x:
                out.add(x)
    return {t for t in out if 2 <= len(t) <= 20 and t not in NON_THEME}


def _norm_term(t: str) -> str:
    t = re.sub(r"（.*?）|\(.*?\)", "", t or "")
    return re.sub(r"[\s·\-_()（）“”\"'《》/]", "", t).lower().removesuffix("概念")


def build_kpl_8y_metadata(panel: dict[str, Any]) -> dict[str, Any]:
    """
    Build unified strictly-causal 8-year KPL plate/stock metadata across 2018-04-03 .. 2026-11-26.
    """
    t0 = time.time()
    df = panel["df"]
    kpl_days_map: dict[str, dict] = {}
    if KPL_MERGED_JSONL.exists():
        with open(KPL_MERGED_JSONL, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    d = json.loads(ln)
                    dt = str(d.get("date", ""))[:10]
                    if dt and dt <= "2026-11-26" and sum(len(p.get("stocks", [])) for p in d.get("plates", [])) > 0:
                        kpl_days_map[dt] = d
    if KPL_5Y_JSONL.exists():
        with open(KPL_5Y_JSONL, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    d = json.loads(ln)
                    dt = str(d.get("date", ""))[:10]
                    if dt >= "2021-01-01" and dt <= "2026-11-26" and sum(len(p.get("stocks", [])) for p in d.get("plates", [])) > 0:
                        kpl_days_map[dt] = d

    kpl_dates = sorted(kpl_days_map.keys())
    kpl_dt_set = set(kpl_dates)
    sub = df[df["dt"].isin(kpl_dt_set) & (~df["is_st"])][["dt", "c6", "is_zt", "touch_zt", "is_yizi", "ret_1d", "mcap_yi", "streak"]].copy()
    sub["is_2b_plus"] = sub["streak"] >= 2
    day_stock_map = {
        (r.dt, r.c6): (bool(r.is_zt), bool(r.touch_zt), bool(r.is_yizi), float(r.ret_1d or 0.0), float(r.mcap_yi or 50.0), bool(r.is_2b_plus), int(r.streak))
        for r in sub.itertuples(index=False)
    }

    elo: dict[str, float] = defaultdict(lambda: 100.0)
    sub_elo: dict[str, float] = defaultdict(lambda: 100.0)
    plate_recent_zts: dict[str, list[tuple[int, int]]] = defaultdict(list)
    plate_last_idx: dict[str, int] = {}
    sub_last_idx: dict[str, int] = {}
    prev_p: dict[str, list[str]] = {}
    prev_sub: dict[str, list[str]] = {}
    term_seen: Counter = Counter()
    term_first: dict[str, str] = {}
    pioneer_hist: dict[str, list[str]] = defaultdict(list)
    hist_hhi: list[float] = []

    stock_kpl_meta: dict[tuple[str, str], dict[str, Any]] = {}
    day_kpl_summary: dict[str, dict[str, Any]] = {}
    day_plate_stocks: dict[tuple[str, str], list[str]] = {}
    stock_all_plates: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    stock_zt_history: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for idx, dt in enumerate(kpl_dates):
        cut15 = (datetime.date.fromisoformat(dt) - datetime.timedelta(days=15)).isoformat()
        plates = kpl_days_map[dt].get("plates", [])

        # Update Elo from yesterday's plate stocks evaluated on today's prices
        for pname, c6_l in prev_p.items():
            touches = seals = 0
            rets = []
            for c6 in c6_l:
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    rets.append(st[3]); touches += int(st[1]); seals += int(st[0])
            if touches >= 2 and (seals / touches) < 0.50:
                elo[pname] -= 12.0 * ((touches - seals) / touches)
            elif rets and float(np.mean(rets)) < -0.025:
                elo[pname] -= 10.0
            elif seals >= 2 and (seals / max(touches, 1)) >= 0.70:
                elo[pname] += min(10.0, 5.0 + seals * 1.2)
            elif rets and float(np.mean(rets)) > 0.025:
                elo[pname] += 6.0

        for sname, c6_l in prev_sub.items():
            touches = seals = 0
            rets = []
            for c6 in c6_l:
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    rets.append(st[3]); touches += int(st[1]); seals += int(st[0])
            if touches >= 2 and (seals / touches) < 0.50:
                sub_elo[sname] -= 10.0 * ((touches - seals) / touches)
            elif rets and float(np.mean(rets)) < -0.025:
                sub_elo[sname] -= 8.0
            elif seals >= 1 and (seals / max(touches, 1)) >= 0.70:
                sub_elo[sname] += min(9.0, 4.0 + seals * 1.5)
            elif rets and float(np.mean(rets)) > 0.025:
                sub_elo[sname] += 5.0

        for pk in list(elo.keys()):
            if idx - plate_last_idx.get(pk, idx) > 3:
                elo[pk] = 100.0 + (elo[pk] - 100.0) * 0.85
        for sk in list(sub_elo.keys()):
            if idx - sub_last_idx.get(sk, idx) > 3:
                sub_elo[sk] = 100.0 + (sub_elo[sk] - 100.0) * 0.85

        new_prev_p: dict[str, list[str]] = {}
        new_prev_sub: dict[str, list[str]] = defaultdict(list)
        plate_meta: dict[str, tuple] = {}
        day_terms: set[str] = set()
        sz_all: list[int] = []
        noev_list: list[tuple[str, int]] = []

        for p in plates:
            pname = str(p.get("plate", ""))
            if not pname or pname in NON_THEME:
                continue
            stocks = p.get("stocks", [])
            sz = len(stocks)
            if sz == 0:
                continue
            sz_all.append(sz)
            if pname not in EVENT_BASKET_PLATES:
                noev_list.append((pname, sz))

            c6_l = []
            n_ma = n_tech = n_earn = n_big = n_yz = n_new = n2b = 0
            spark_b = 0.0
            sub_cnts: Counter = Counter()
            for s in stocks:
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                if r_sh and r_sh not in NON_THEME:
                    sub_cnts[r_sh] += 1

            for s in stocks:
                c6 = str(s[0]).strip()[:6].zfill(6)
                c6_l.append(c6)
                stock_zt_history[c6].append((dt, pname))
                day_plate_stocks[(dt, pname)] = c6_l
                stock_all_plates[(dt, c6)].append((pname, sz))
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    if st[5]: n2b += 1
                    if st[4] >= 150.0: n_big += 1
                    if st[2]: n_yz += 1
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                r_lg = str(s[3]).strip() if len(s) > 3 else ""
                if r_sh and r_sh not in NON_THEME:
                    new_prev_sub[r_sh].append(c6)
                    sub_last_idx[r_sh] = idx
                txt = f"{pname} {r_sh} {r_lg}"
                if MA_PAT.search(txt): n_ma += 1
                if TECH_PAT_TIMELESS.search(txt): n_tech += 1
                if EARN_PAT.search(txt): n_earn += 1
                for m in re.finditer(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}(?:技术|材料|产品|装备|芯片|器件|电池|系统|模块|平台|光模块|算法|模型|协议)", txt):
                    w = _norm_term(m.group(0))
                    if len(w) >= 3 and w not in NON_THEME:
                        pioneer_hist[w].append(dt)
                for t in (_split_terms(pname) | _split_terms(r_sh)):
                    day_terms.add(t)
                    pcnt = term_seen[t]
                    if pcnt == 0 or term_first.get(t, dt) >= cut15:
                        n_new += 1

            new_prev_p[pname] = c6_l
            plate_last_idx[pname] = idx
            past_cl = any(zc >= 5 for pi, zc in plate_recent_zts[pname] if idx - 8 <= pi <= idx - 3)
            dyp = bool(past_cl and n2b == 0)
            r5_zts = sum(zc for pi, zc in plate_recent_zts[pname] if idx - pi <= 5)
            plate_recent_zts[pname].append((idx, sz))
            sc_base = (
                elo[pname] + min(sz, 15) * 1.8 + min(r5_zts, 30) * 0.35
                + (8.0 if n_ma > 0 else 0.0) + (5.0 if n_new > 0 else 0.0)
                + spark_b + min(n_yz * 4.0, 8.0) - (n_earn / sz) * 12.0 - (n_big / sz) * 10.0
            )
            sc_clean = sc_base + (6.0 if (TECH_PAT_TIMELESS.search(pname) or n_tech >= max(1, sz // 2)) else 0.0)
            plate_meta[pname] = (sc_clean, float(elo[pname]), sz, n_yz, n_new > 0, spark_b, stocks, n2b > 0, dyp, sub_cnts, n_ma > 0, n_tech > 0, n_earn > 0)

        ranked_c = sorted(plate_meta.keys(), key=lambda k: plate_meta[k][0], reverse=True)
        rk_map = {k: i + 1 for i, k in enumerate(ranked_c)}
        top2_sc = plate_meta[ranked_c[1]][0] if len(ranked_c) >= 2 else 100.0
        noev_list.sort(key=lambda x: x[1], reverse=True)
        top1_noev_sz = noev_list[0][1] if noev_list else 0
        noev_rk = {pn: i + 1 for i, (pn, _) in enumerate(noev_list)}

        tot_s = sum(sz_all)
        hhi_all = sum((x / tot_s) ** 2 for x in sz_all) if tot_s > 0 else 1.0
        win = hist_hhi[-250:]
        hhi_pct = float(np.mean([1.0 if x <= hhi_all else 0.0 for x in win])) if len(win) >= 20 else 0.5
        hist_hhi.append(hhi_all)
        b01_q25 = int(hhi_pct <= 0.25)

        day_kpl_summary[dt] = {
            "b01_hhi_low_q25": b01_q25,
            "top1_noev_sz": top1_noev_sz,
            "plate_elos": {k: float(v[1]) for k, v in plate_meta.items()},
        }

        for pname, pm in plate_meta.items():
            sc_c, p_elo, sz, n_yz, has_new, spk, stocks, has_2b_lead, dyp, sub_cnts, p_ma, p_tech, p_earn = pm
            rk_c = rk_map[pname]
            gap_c = (sc_c - top2_sc) if rk_c == 1 else 0.0
            n_rk_noev = noev_rk.get(pname, 99)
            for s in stocks:
                c6 = str(s[0]).strip()[:6].zfill(6)
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                r_lg = str(s[3]).strip() if len(s) > 3 else ""
                own_new = any((term_seen[t] == 0 or term_first.get(t, dt) >= cut15) for t in _split_terms(r_sh + "+" + r_lg))
                s_elo = float(sub_elo[r_sh]) if (r_sh and r_sh not in NON_THEME) else p_elo
                is_pw = False
                for mw in re.finditer(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}(?:技术|材料|产品|装备|芯片|器件|电池|系统|模块|平台|光模块|算法|模型|协议)", f"{pname} {r_sh} {r_lg}"):
                    w = _norm_term(mw.group(0))
                    pr = [d_seen for d_seen in pioneer_hist.get(w, []) if d_seen <= dt]
                    if 1 <= len(pr) <= 3:
                        is_pw = True
                        break
                txt_s = f"{pname} {r_sh} {r_lg}"
                cur = stock_kpl_meta.get((dt, c6))
                if cur is None or sc_c > cur["t_score_c"]:
                    stock_kpl_meta[(dt, c6)] = {
                        "plate": pname,
                        "r_short": r_sh or pname,
                        "reason_desc": txt_s,
                        "rk_c": rk_c,
                        "rk_noev": n_rk_noev,
                        "t_score_c": float(sc_c),
                        "gap_c": float(gap_c),
                        "p_elo": float(p_elo),
                        "s_elo": float(s_elo),
                        "p_sz": int(sz),
                        "n_yizi": int(n_yz),
                        "has_new": bool(has_new),
                        "own_new": bool(own_new),
                        "spark": float(spk),
                        "has_2b_lead": bool(has_2b_lead),
                        "is_ma": bool(MA_PAT.search(txt_s)),
                        "is_tech_c": bool(TECH_PAT_TIMELESS.search(txt_s) or p_tech),
                        "is_earn": bool(EARN_PAT.search(txt_s) or p_earn),
                        "is_event_basket": bool(pname in EVENT_BASKET_PLATES),
                        "is_dying_pulse": bool(dyp),
                        "sub_cluster_cnt": int(sub_cnts.get(r_sh, 1)),
                        "is_pioneer_word": bool(is_pw),
                        "plate_stocks": list(day_plate_stocks.get((dt, pname), [])),
                    }

        for t in day_terms:
            term_seen[t] += 1
            if t not in term_first:
                term_first[t] = dt
        prev_p, prev_sub = new_prev_p, new_prev_sub

    print(f"[KPL] Built causal 8Y KPL engine ({kpl_dates[0]}..{kpl_dates[-1]}, {len(stock_kpl_meta):,} entries) in {time.time()-t0:.1f}s", flush=True)
    return {
        "kpl_dates_set": kpl_dt_set,
        "stock_kpl": stock_kpl_meta,
        "day_kpl": day_kpl_summary,
        "day_plate_stocks": day_plate_stocks,
        "stock_all_plates": dict(stock_all_plates),
        "stock_zt_hist": dict(stock_zt_history),
    }

def build_panel_arrays(panel: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract contiguous numpy arrays for microsecond Daily-Bar Execution Engine."""
    df = panel["df"]
    return {
        "dt": df["dt"].to_numpy(),
        "ticker": df["ticker"].to_numpy(),
        "c6": df["c6"].to_numpy(),
        "open": df["open"].to_numpy(np.float64),
        "high": df["high"].to_numpy(np.float64),
        "low": df["low"].to_numpy(np.float64),
        "close": df["close"].to_numpy(np.float64),
        "pre_c": df["pre_c"].to_numpy(np.float64),
        "adjf": df["adjf"].to_numpy(np.float64),
        "adj_o": df["adj_o"].to_numpy(np.float64),
        "adj_h": df["adj_h"].to_numpy(np.float64),
        "adj_l": df["adj_l"].to_numpy(np.float64),
        "adj_c": df["adj_c"].to_numpy(np.float64),
        "zt_px": df["zt_px"].to_numpy(np.float64),
        "dt_px": df["dt_px"].to_numpy(np.float64),
        "is_zt": df["is_zt"].to_numpy(bool),
        "is_yizi": df["is_yizi"].to_numpy(bool),
        "is_yizi_dt": df["is_yizi_dt"].to_numpy(bool),
        "vol": df["volume"].fillna(0.0).to_numpy(np.float64),
        "turn_pct": df["turn_pct"].to_numpy(np.float64),
        "cum_turn20": df["cum_turn20"].to_numpy(np.float64),
        "d_idx": df["d_idx"].to_numpy(np.int32),
        "is_delisted": df["is_delisted_ticker"].to_numpy(bool),
    }


def _find_sell_row_defer_dt(arrs: dict[str, np.ndarray], s_row: int, k_row: int, e_row: int) -> int:
    """Defer exit past any suspended (vol==0) or yizi limit-down bars."""
    vol = arrs["vol"]
    yz_dt = arrs["is_yizi_dt"]
    k = min(max(k_row, s_row + 1), e_row - 1)
    while k < e_row - 1 and (vol[k] <= 0 or yz_dt[k]):
        k += 1
    return k


def _build_mtm_and_ret(arrs: dict[str, np.ndarray], b_row: int, buy_adj: float, sell_row: int, sell_adj: float, fee_rt: float) -> tuple[float, list[tuple[str, float]]]:
    net_ret = (sell_adj * (1.0 - fee_rt)) / buy_adj - 1.0
    dt_v = arrs["dt"]
    ac_v = arrs["adj_c"]
    pairs: list[tuple[str, float]] = []
    prev_a = buy_adj
    for k in range(b_row, sell_row):
        c_k = float(ac_v[k]) if float(ac_v[k]) > 0 else prev_a
        pairs.append((str(dt_v[k]), float(c_k / prev_a)))
        prev_a = c_k
    final_adj = buy_adj * (1.0 + net_ret)
    pairs.append((str(dt_v[sell_row]), float(final_adj / prev_a)))
    return float(net_ret), pairs


def sim_chain_d2(arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]], tk: str, b_row: int, buy_px_raw: float, fee_rt: float, max_hold: int = 15) -> dict[str, Any]:
    """
    Unified Daily-Bar Chain-Ride Exit Engine (identical across 2016-2026):
      - Day b0 closed ZT -> ride ZT chain up to max_hold days, sell at first non-ZT close (deferring yizi DT).
      - Else -> exit at D2 close (deferring yizi DT).
    """
    s_row, e_row = tk_ranges[tk]
    buy_adj = float(buy_px_raw) * float(arrs["adjf"][b_row])
    if buy_adj <= 0 or b_row + 1 >= e_row:
        nr, pairs = _build_mtm_and_ret(arrs, b_row, max(buy_adj, 1e-6), b_row, max(float(arrs["adj_c"][b_row]), 1e-6), fee_rt)
        return {"exit_date": str(arrs["dt"][b_row]), "exit_hhmm": 1500, "net_ret": nr, "mtm_pairs": pairs, "exit_reason": "eod_data"}

    is_zt = arrs["is_zt"]
    yz_dt = arrs["is_yizi_dt"]
    vol = arrs["vol"]

    if bool(is_zt[b_row]):
        k = b_row + 1
        while k < e_row and (k - b_row) <= max_hold:
            if vol[k] <= 0 or yz_dt[k]:
                k = _find_sell_row_defer_dt(arrs, b_row, k, e_row)
                break
            if bool(is_zt[k]) and k + 1 < e_row:
                k += 1
                continue
            break
        k = min(k, e_row - 1)
        rsn = "chain_zt_break" if not bool(yz_dt[k]) else "chain_dt_end"
    else:
        k = _find_sell_row_defer_dt(arrs, b_row, b_row + 1, e_row)
        rsn = "d2_close" if k == b_row + 1 else "d2_dt_defer"

    sell_adj = float(arrs["adj_c"][k])
    nr, pairs = _build_mtm_and_ret(arrs, b_row, buy_adj, k, sell_adj, fee_rt)
    return {"exit_date": str(arrs["dt"][k]), "exit_hhmm": 1500, "net_ret": nr, "mtm_pairs": pairs, "exit_reason": rsn}


def _calc_p95_line_hist(arrs: dict[str, np.ndarray], s_row: int, k_row: int, idx_map: dict[str, float]) -> float | None:
    """Exact 10-day 95% severe-deviation TP price frozen as of k_row - 1 close."""
    if k_row <= s_row + 1:
        return None
    dt_v = arrs["dt"]
    cl_v = arrs["close"]
    adjf_v = arrs["adjf"]
    frozen_dt = str(dt_v[k_row - 1])
    idx_prev = idx_map.get(frozen_dt)
    if not idx_prev or idx_prev <= 0:
        return None
    cur_adjf = float(adjf_v[k_row - 1])
    lo_r = max(s_row, k_row - 10)
    best_p95 = None
    for b in range(lo_r, k_row):
        ib = idx_map.get(str(dt_v[b]))
        if not ib or ib <= 0:
            continue
        # Convert base close into k_row-1's raw price frame cleanly via adjf
        bc_raw = float(cl_v[b]) * (float(adjf_v[b]) / cur_adjf)
        p95 = bc_raw * (0.95 + idx_prev / ib)
        if best_p95 is None or p95 < best_p95:
            best_p95 = p95
    if best_p95 is None:
        return None
    return math.ceil(best_p95 * 100.0 - 1e-8) / 100.0


def sim_five_board_daily(arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]], bench: dict[str, Any], tk: str, b_row: int, buy_px_raw: float, fee_rt: float) -> dict[str, Any]:
    """
    Exact Buwen 《五板策略》 Daily-Bar Engine:
      Day 1 (b0) buy at open <= +5.5% non-yizi.
      Days 2..4 (b0+1..b0+3): TP at exact 95% line (+0.3% penetration buffer) else Day 4 close (deferring yizi DT).
    """
    s_row, e_row = tk_ranges[tk]
    c6 = str(arrs["c6"][b_row])
    idx_map = bench["sh000002_map"] if c6.startswith("6") else bench["sz399107_map"]
    buy_adj = float(buy_px_raw) * float(arrs["adjf"][b_row])
    if buy_adj <= 0 or b_row + 1 >= e_row:
        nr, pairs = _build_mtm_and_ret(arrs, b_row, max(buy_adj, 1e-6), b_row, max(float(arrs["adj_c"][b_row]), 1e-6), fee_rt)
        return {"exit_date": str(arrs["dt"][b_row]), "exit_hhmm": 1500, "net_ret": nr, "mtm_pairs": pairs, "exit_reason": "eod_data"}

    max_k = min(b_row + 3, e_row - 1)
    for k in range(b_row + 1, max_k + 1):
        if arrs["vol"][k] <= 0 or arrs["is_yizi_dt"][k]:
            continue
        p95 = _calc_p95_line_hist(arrs, s_row, k, idx_map)
        if p95 is not None and p95 > 0:
            # Adjust p95 into day k raw frame if ex-dividend occurred between k-1 and k
            p95_k = p95 * (float(arrs["adjf"][k - 1]) / float(arrs["adjf"][k]))
            op_k = float(arrs["open"][k])
            hi_k = float(arrs["high"][k])
            zt_k = float(arrs["zt_px"][k]) if np.isfinite(arrs["zt_px"][k]) else 1e9
            if op_k >= p95_k:
                sell_adj = op_k * float(arrs["adjf"][k])
                nr, pairs = _build_mtm_and_ret(arrs, b_row, buy_adj, k, sell_adj, fee_rt)
                return {"exit_date": str(arrs["dt"][k]), "exit_hhmm": 925, "net_ret": nr, "mtm_pairs": pairs, "exit_reason": "5b_gap_p95"}
            need_h = min(p95_k * 1.003, zt_k - 1e-4)
            if hi_k >= need_h:
                sell_adj = p95_k * float(arrs["adjf"][k])
                nr, pairs = _build_mtm_and_ret(arrs, b_row, buy_adj, k, sell_adj, fee_rt)
                return {"exit_date": str(arrs["dt"][k]), "exit_hhmm": 1100, "net_ret": nr, "mtm_pairs": pairs, "exit_reason": "5b_hit_p95"}

    k_sell = _find_sell_row_defer_dt(arrs, b_row, max_k, e_row)
    sell_adj = float(arrs["adj_c"][k_sell])
    nr, pairs = _build_mtm_and_ret(arrs, b_row, buy_adj, k_sell, sell_adj, fee_rt)
    return {"exit_date": str(arrs["dt"][k_sell]), "exit_hhmm": 1500, "net_ret": nr, "mtm_pairs": pairs, "exit_reason": "5b_d4_close"}

def sim_fangong_basket_daily(arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]], legs: list[dict[str, Any]], fee_rt: float) -> dict[str, Any]:
    """Simulate Top-3 EW Fangong basket cleanly on Daily-Bar Engine up to Day 5 close (defer yizi DT)."""
    leg_outs = []
    for lg in legs:
        tk = lg["ticker"]
        b_row = int(lg["b_row"])
        s_row, e_row = tk_ranges[tk]
        buy_adj = float(arrs["adj_o"][b_row])
        k_tgt = min(b_row + 4, e_row - 1)
        k_sell = _find_sell_row_defer_dt(arrs, b_row, k_tgt, e_row) if b_row + 1 < e_row else b_row
        sell_adj = float(arrs["adj_c"][k_sell])
        nr, pairs = _build_mtm_and_ret(arrs, b_row, max(buy_adj, 1e-6), k_sell, sell_adj, fee_rt)
        leg_outs.append({
            "ticker": tk, "c6": lg["c6"], "b_row": b_row, "buy_adj": buy_adj,
            "exit_date": str(arrs["dt"][k_sell]), "net_ret": nr, "pairs": pairs,
        })
    all_dts_w = sorted({d for lo in leg_outs for d, _ in lo["pairs"]})
    # Equal-weight basket daily NAV
    n_l = len(leg_outs)
    leg_nav = [1.0] * n_l
    leg_pmap = [{d: m for d, m in lo["pairs"]} for lo in leg_outs]
    prev_tot = 1.0
    pairs_w: list[tuple[str, float]] = []
    for dt_w in all_dts_w:
        for i in range(n_l):
            if dt_w in leg_pmap[i]:
                leg_nav[i] *= leg_pmap[i][dt_w]
        cur_tot = float(sum(leg_nav) / n_l)
        pairs_w.append((dt_w, float(cur_tot / prev_tot)))
        prev_tot = cur_tot
    net_ret = float(prev_tot - 1.0)
    return {
        "exit_date": all_dts_w[-1],
        "exit_hhmm": 1500,
        "net_ret": net_ret,
        "mtm_pairs": pairs_w,
        "exit_reason": "fangong_d5",
        "leg_details": leg_outs,
    }


def _calc_plr(rets: np.ndarray) -> float | None:
    if len(rets) == 0:
        return None
    w = rets[rets > 0]
    l = rets[rets < 0]
    if len(l) == 0:
        return 99.0 if len(w) > 0 else None
    if len(w) == 0:
        return 0.0
    return round(float(np.mean(w) / abs(np.mean(l))), 3)


def _calc_mdd_sharpe(dr: np.ndarray, td_per_yr: float = 242.0) -> tuple[float, float, float]:
    if len(dr) == 0:
        return 0.0, 0.0, 0.0
    nav = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.max((pk - nav) / pk) * 100.0) if len(nav) else 0.0
    sd = float(np.std(dr, ddof=1)) if len(dr) > 1 else 0.0
    ann_ret = float(nav[-1] ** (td_per_yr / max(1, len(dr))) - 1.0) if nav[-1] > 0 else -1.0
    sharpe = float(np.mean(dr) / sd * math.sqrt(td_per_yr)) if sd > 1e-12 else 0.0
    calmar = float((ann_ret * 100.0) / mdd) if mdd > 0.01 else 0.0
    return round(mdd, 2), round(sharpe, 2), round(calmar, 2)


def select_standalone_slot(df_cands: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """Strict non-overlapping single-slot rotation sorting by (-score, buy_hhmm, c6)."""
    if df_cands.empty:
        return df_cands.copy()
    srt = df_cands.sort_values(["buy_date", score_col, "buy_hhmm", "c6"], ascending=[True, False, True, True], kind="mergesort")
    taken = []
    cur_ed, cur_eh = "", 0
    for r in srt.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            taken.append(r)
            cur_ed = str(r["exit_date"])[:10]
            cur_eh = int(r.get("exit_hhmm", 1500))
    return pd.DataFrame(taken)


def summarize_strategy_window(
    slot_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    raw_df: pd.DataFrame | None,
    cal_dts: list[str],
    bench_df: pd.DataFrame,
    start_dt: str,
    end_dt: str,
    ret_col: str = "net_ret_030",
    mtm_col: str = "mtm_030",
) -> dict[str, Any]:
    """Compute full D15 metrics (Single-Slot + Daily-EW + Ex3 + PLR + MDD + CSI300 excess + Selection Alpha)."""
    win_dts = [d for d in cal_dts if start_dt <= d <= end_dt]
    d2i_w = {d: i for i, d in enumerate(win_dts)}
    c300_r = bench_df["csi300_ret"].reindex(win_dts).fillna(0.0).to_numpy(float)
    ew_r = bench_df["ew_ret"].reindex(win_dts).fillna(0.0).to_numpy(float)
    c300_mult = float(np.prod(1.0 + c300_r)) if len(c300_r) else 1.0
    ew_mult = float(np.prod(1.0 + ew_r)) if len(ew_r) else 1.0

    # 1. Single-slot MTM & trade stats (trades initiated in [start_dt, end_dt])
    sl_w = slot_df[(slot_df["buy_date"] >= start_dt) & (slot_df["buy_date"] <= end_dt)].copy() if not slot_df.empty else pd.DataFrame()
    mult_w = np.ones(len(win_dts), dtype=np.float64)
    if not sl_w.empty:
        for r in sl_w.to_dict("records"):
            for d_p, m_v in (r.get(mtm_col) or []):
                ti = d2i_w.get(str(d_p)[:10])
                if ti is not None:
                    mult_w[ti] *= float(m_v)
    dr_w = mult_w - 1.0
    mdd_s, sh_s, cal_s = _calc_mdd_sharpe(dr_w)
    rn_s = sl_w[ret_col].dropna().to_numpy(float) if not sl_w.empty else np.array([], dtype=float)
    sr_s = np.sort(rn_s)
    ex3_s = float(sr_s[:-3].mean() * 100.0) if len(rn_s) > 5 else (float(sr_s[:-1].mean() * 100.0) if len(rn_s) > 2 else None)
    comp_s = float(np.prod(1.0 + rn_s)) if len(rn_s) else 1.0

    # 2. Daily-EW stats across all eligible trades in pool_df
    pl_w = pool_df[(pool_df["buy_date"] >= start_dt) & (pool_df["buy_date"] <= end_dt)].copy() if not pool_df.empty else pd.DataFrame()
    if not pl_w.empty:
        day_grp = pl_w.groupby("buy_date", sort=True)[ret_col].mean().to_numpy(float)
        rn_p = pl_w[ret_col].dropna().to_numpy(float)
        sr_d = np.sort(day_grp)
        ex3_d = float(sr_d[:-3].mean() * 100.0) if len(day_grp) > 5 else (float(sr_d[:-1].mean() * 100.0) if len(day_grp) > 2 else None)
        comp_d = float(np.prod(1.0 + day_grp))
        n_dl_slot = int(sl_w["is_delisted"].sum()) if ("is_delisted" in sl_w.columns and not sl_w.empty) else 0
        n_dl_pool = int(pl_w["is_delisted"].sum()) if "is_delisted" in pl_w.columns else 0
    else:
        day_grp = np.array([], dtype=float)
        rn_p = np.array([], dtype=float)
        ex3_d = None
        comp_d = 1.0
        n_dl_slot = n_dl_pool = 0

    # 3. Selection alpha vs raw same-board pool
    raw_o2_m = sel_o2_pp = raw_ch_m = sel_ch_pp = None
    if raw_df is not None and not raw_df.empty:
        rw = raw_df[(raw_df["buy_date"] >= start_dt) & (raw_df["buy_date"] <= end_dt)]
        if not rw.empty:
            if "o2t1c_030" in rw.columns and "o2t1c_030" in sl_w.columns and not sl_w.empty:
                r_o2 = rw["o2t1c_030"].dropna().to_numpy(float)
                s_o2 = sl_w["o2t1c_030"].dropna().to_numpy(float)
                if len(r_o2) and len(s_o2):
                    raw_o2_m = round(float(r_o2.mean() * 100.0), 2)
                    sel_o2_pp = round(float(s_o2.mean() * 100.0) - raw_o2_m, 2)
            if "net_ret_030" in rw.columns and len(rn_s):
                r_ch = rw["net_ret_030"].dropna().to_numpy(float)
                if len(r_ch):
                    raw_ch_m = round(float(r_ch.mean() * 100.0), 2)
                    sel_ch_pp = round(float(rn_s.mean() * 100.0) - raw_ch_m, 2)

    return {
        "n_slot": int(len(rn_s)),
        "n_pool": int(len(rn_p)),
        "n_days_ew": int(len(day_grp)),
        "n_delisted_slot": n_dl_slot,
        "n_delisted_pool": n_dl_pool,
        "slot_wr_pct": round(float((rn_s > 0).mean() * 100.0), 2) if len(rn_s) else None,
        "slot_plr": _calc_plr(rn_s),
        "slot_mean_pct": round(float(rn_s.mean() * 100.0), 2) if len(rn_s) else None,
        "slot_ex3_pct": round(ex3_s, 2) if ex3_s is not None else None,
        "slot_comp_mult": round(comp_s, 4),
        "slot_mdd_pct": mdd_s,
        "slot_sharpe": sh_s,
        "slot_calmar": cal_s,
        "slot_excess_csi300_pp": round((comp_s - c300_mult) * 100.0, 2),
        "slot_excess_ew_pp": round((comp_s - ew_mult) * 100.0, 2),
        "ew_wr_pct": round(float((day_grp > 0).mean() * 100.0), 2) if len(day_grp) else None,
        "ew_plr": _calc_plr(day_grp),
        "ew_mean_pct": round(float(day_grp.mean() * 100.0), 2) if len(day_grp) else None,
        "ew_ex3_pct": round(ex3_d, 2) if ex3_d is not None else None,
        "ew_comp_mult": round(comp_d, 4),
        "ew_excess_csi300_pp": round((comp_d - c300_mult) * 100.0, 2),
        "raw_o2t1c_pct": raw_o2_m,
        "sel_alpha_o2_pp": sel_o2_pp,
        "raw_chain_pct": raw_ch_m,
        "sel_alpha_chain_pp": sel_ch_pp,
        "csi300_mult": round(c300_mult, 4),
        "ew_bench_mult": round(ew_mult, 4),
    }
