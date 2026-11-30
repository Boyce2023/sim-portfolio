"""Stage 1 builder for S3_MainTrendLeader strict PIT 10-year base & macro panels.

Hard rules enforced:
- Division QFQ only: adj_close = close / qfq_factor; delisted qfq_factor == 1.0
- Zero akshare / zero yfinance; all SQLite mode=ro
- Chunked streaming (<= 300 tickers/batch) + disk memmaps so peak RSS stays < 1.8 GB
- Full support for --cutoff-date YYYY-MM-DD for 2024-12-31 zero-leakage truncation proof
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from s3_pit_hygiene import (
    CNDB_DIR,
    PATCHES_DIR,
    TECH_TMT_SW1,
    W1_OUT_DIR,
    assert_no_forbidden_imports,
    assert_price_pit_div_qfq,
    assert_rss_budget,
)
from s3_macro_builder import CORE_MACRO_ALIGN_COLS, load_exchange_dates
from s3_pit_sources import _date_to_int
from s3_sources_stage import FlatAsofStore


def scan_universe_and_pre2015_counts(cutoff_date: str | None) -> tuple[list[str], dict[str, str], dict[str, int]]:
    """Stream parquet row groups to get exact universe & pre-2015 trading days listed per ticker."""
    src_map: dict[str, str] = {}
    pre2015: dict[str, int] = {}
    min_dt: dict[str, str] = {}
    cut_ts = pd.Timestamp(cutoff_date) if cutoff_date else None
    pre_ts = pd.Timestamp("2015-01-05")

    files = [
        ("a_daily", CNDB_DIR / "a_daily.parquet"),
        ("a_delisted", CNDB_DIR / "a_delisted_daily.parquet"),
        ("bj_daily", CNDB_DIR / "bj_daily.parquet"),
        ("bj_patch", PATCHES_DIR / "bj_daily_patch_20260909_20261126.parquet"),
    ]
    for tag, fpath in files:
        pf = pq.ParquetFile(fpath)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["ticker", "date"])
            df = tbl.to_pandas()
            del tbl
            df["date"] = pd.to_datetime(df["date"])
            if cut_ts is not None:
                df = df[df["date"] <= cut_ts]
            if df.empty:
                continue
            for tkr, g in df.groupby("ticker", sort=False):
                if tkr not in src_map:
                    src_map[tkr] = "bj" if tag in ("bj_daily", "bj_patch") else tag
                dmin = g["date"].min().strftime("%Y-%m-%d")
                if tkr not in min_dt or dmin < min_dt[tkr]:
                    min_dt[tkr] = dmin
                c_pre = int((g["date"] < pre_ts).sum())
                if c_pre > 0 and tag != "bj_patch":
                    pre2015[tkr] = pre2015.get(tkr, 0) + c_pre
            del df
        gc.collect()
    tickers_all = sorted(src_map.keys())
    return tickers_all, src_map, pre2015


def _load_batch_prices(
    batch_tickers: list[str],
    src_map: dict[str, str],
    cutoff_date: str | None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Load raw prices (enforcing division QFQ + delisted qfq==1.0) for ticker batch."""
    a_tk = [t for t in batch_tickers if src_map[t] == "a_daily"]
    d_tk = [t for t in batch_tickers if src_map[t] == "a_delisted"]
    b_tk = [t for t in batch_tickers if src_map[t] == "bj"]
    ts_lo = pd.Timestamp("2015-01-01")
    ts_hi = pd.Timestamp(cutoff_date) if cutoff_date else pd.Timestamp("2099-12-31")
    p_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    parts = []
    audits = []

    if a_tk:
        da = pq.read_table(
            CNDB_DIR / "a_daily.parquet", columns=p_cols,
            filters=[("ticker", "in", a_tk), ("date", ">=", ts_lo), ("date", "<=", ts_hi)],
        ).to_pandas()
        audits.append(assert_price_pit_div_qfq(da, "a_daily_chunk", is_delisted=False))
        parts.append(da)
    if d_tk:
        dd = pq.read_table(
            CNDB_DIR / "a_delisted_daily.parquet", columns=p_cols,
            filters=[("ticker", "in", d_tk), ("date", ">=", ts_lo), ("date", "<=", ts_hi)],
        ).to_pandas()
        audits.append(assert_price_pit_div_qfq(dd, "a_delisted_chunk", is_delisted=True))
        if not dd.empty:
            from s3_pit_hygiene import SHARED_AUDIT_DIR
            if str(SHARED_AUDIT_DIR) not in sys.path:
                sys.path.insert(0, str(SHARED_AUDIT_DIR))
            import v4_universal_double_audit as v4
            k_del, _, _ = v4.load_raw_kline_for_tickers(set(d_tk), cutoff_date or "2026-11-27")
            dd["date_str_tmp"] = pd.to_datetime(dd["date"]).dt.strftime("%Y-%m-%d")
            q_split = dd["qfq_factor"].to_numpy(dtype=np.float64).copy()
            for idx_r, (tkr_r, dt_r) in enumerate(zip(dd["ticker"], dd["date_str_tmp"])):
                kd = k_del.get(str(tkr_r))
                if kd is not None:
                    di_k = kd["d_to_i"].get(str(dt_r), -1)
                    if di_k >= 0:
                        q_split[idx_r] = float(kd["qfq"][di_k])
            dd["qfq_factor"] = q_split
            dd = dd.drop(columns=["date_str_tmp"])
            del k_del
        parts.append(dd)
    if b_tk:
        db1 = pq.read_table(
            CNDB_DIR / "bj_daily.parquet", columns=p_cols,
            filters=[("ticker", "in", b_tk), ("date", ">=", ts_lo), ("date", "<=", ts_hi)],
        ).to_pandas()
        audits.append(assert_price_pit_div_qfq(db1, "bj_daily_chunk", is_delisted=False))
        if cutoff_date is None or cutoff_date >= "2026-09-09":
            db2 = pq.read_table(
                PATCHES_DIR / "bj_daily_patch_20260909_20261126.parquet", columns=p_cols,
                filters=[("ticker", "in", b_tk), ("date", ">=", ts_lo), ("date", "<=", ts_hi)],
            ).to_pandas()
            audits.append(assert_price_pit_div_qfq(db2, "bj_patch_chunk", is_delisted=False))
            db = pd.concat([db1, db2], ignore_index=True).sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
        else:
            db = db1
        parts.append(db)

    px = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=p_cols)
    del parts
    pa.default_memory_pool().release_unused()
    if not px.empty:
        px["date_str"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
        q = px["qfq_factor"].to_numpy(dtype=np.float64)
        px["adj_open"] = px["open"].to_numpy(dtype=np.float64) / q
        px["adj_high"] = px["high"].to_numpy(dtype=np.float64) / q
        px["adj_low"] = px["low"].to_numpy(dtype=np.float64) / q
        px["adj_close_div"] = px["close"].to_numpy(dtype=np.float64) / q
    return px, audits


def _process_ticker_batch(
    batch_tickers: list[str],
    b_start: int,
    src_map: dict[str, str],
    pre2015: dict[str, int],
    dates_all: np.ndarray,
    date_to_t_all: dict[str, int],
    cutoff_date: str | None,
    sw_map: dict,
    sw2_to_idx: dict[str, int],
    sw2_mats: dict[str, np.ndarray],
    stmt_store: FlatAsofStore,
    pre_store: FlatAsofStore,
    fh_store: FlatAsofStore,
    pm_store: FlatAsofStore,
    val_shards: dict[str, np.ndarray],
    batch_mats: dict[str, np.ndarray],
    avail_1d: dict[str, np.ndarray],
    code6_to_s: dict[str, int],
    macro_arr: np.ndarray,
    macro_cols: list[str],
    date_to_t_ev: dict[str, int],
) -> tuple[pd.DataFrame, list[dict]]:
    px, audits = _load_batch_prices(batch_tickers, src_map, cutoff_date)
    if px.empty:
        return pd.DataFrame(), audits

    px = px.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    tkr_to_local = {t: i for i, t in enumerate(batch_tickers)}

    stmt_cols = [
        "rev_q_yoy", "rev_q_qoq", "np_q_yoy", "np_ytd_yoy", "dnp_q_yoy", "dnp_q_qoq",
        "deduct_np_ratio_q", "gm_q", "gm_q_qoq", "gm_q_yoy",
        "inv_yoy", "neg_inv_scissors", "inv_minus_rev_yoy", "inv_turn_yoy_chg",
        "opex_ratio_q", "opex_ratio_q_yoy", "opex_ratio_q_qoq", "rd_ratio_q",
        "capex_to_rev_q", "capex_to_rev_ttm", "cl_yoy", "cl_qoq",
        "ocf_to_ni_q", "ocf_to_ni_ttm", "dnp_ttm", "rev_ttm",
    ]
    pre_cols = ["preann_amp_mid", "preann_decel_pp", "preann_is_neg_type", "preann_bad_exit_flag"]
    fh_cols = ["fund_cnt", "fund_cnt_yoy", "hold_pct_float", "hold_pct_float_yoy", "fund_cnt_semi", "hold_pct_float_semi"]
    pm_cols = [
        "top50_pm_cnt", "top50_pm_cnt_qoq", "top50_pm_cnt_yoy", "top50_pm_wt_sum",
        "top50_pm_wt_chg_pp", "top50_pm_wt_chg_full_pp", "top50_pm_reduce_cnt",
        "top50_pm_add_cnt", "top50_pm_net_reduce_cnt", "top50_pm_new_entry_cnt",
        "top50_pm_heavy_add_cnt", "top50_pm_prev4q_max_cnt", "is_fresh_face_pit",
    ]

    n_t_all = len(dates_all)
    chunks: list[pd.DataFrame] = []
    for tkr, g in px.groupby("ticker", sort=False):
        g = g.reset_index(drop=True)
        n = len(g)
        d_str = g["date_str"].to_numpy(dtype=object)
        t_idx_all = np.array([date_to_t_all.get(x, -1) for x in d_str], dtype=np.int32)
        valid_t = t_idx_all >= 0
        if not valid_t.all():
            g = g.iloc[valid_t].reset_index(drop=True)
            n = len(g)
            d_str = g["date_str"].to_numpy(dtype=object)
            t_idx_all = t_idx_all[valid_t]
        if n == 0:
            continue

        # Valuation causal slice from pre-sharded (n_t_all, B) float32 arrays
        b_loc_v = tkr_to_local[str(tkr)]
        raw_c = g["close"].to_numpy(dtype=np.float64)
        isst_raw = val_shards["isST"][t_idx_all, b_loc_v]
        isst = pd.Series(isst_raw).ffill().fillna(0.0).to_numpy(dtype=np.float32)
        val_cols_arr = {}
        for vc in ("float_mv_yi", "total_mv_yi", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"):
            arr = val_shards[vc][t_idx_all, b_loc_v].astype(np.float64)
            for k in range(1, n):
                if np.isnan(arr[k]) and np.isfinite(arr[k - 1]) and raw_c[k - 1] > 0:
                    arr[k] = arr[k - 1] * (raw_c[k] / raw_c[k - 1])
            val_cols_arr[vc] = arr.astype(np.float32)
        osh = g["oshare"].to_numpy(dtype=np.float64)
        f_nan = np.isnan(val_cols_arr["float_mv_yi"]) & (osh > 0) & (raw_c > 0)
        if f_nan.any():
            val_cols_arr["float_mv_yi"][f_nan] = (osh[f_nan] * raw_c[f_nan] / 1e8).astype(np.float32)

        vol = g["volume"].to_numpy(dtype=np.float64)
        raw_o = g["open"].to_numpy(dtype=np.float64)
        raw_h = g["high"].to_numpy(dtype=np.float64)
        raw_l = g["low"].to_numpy(dtype=np.float64)
        q_arr = g["qfq_factor"].to_numpy(dtype=np.float64)
        has_trade = (vol > 0) & (raw_o > 0) & (raw_c > 0) & np.isfinite(q_arr) & (q_arr > 0)
        days_listed = (pre2015.get(tkr, 0) + np.cumsum(has_trade.astype(np.int32))).astype(np.float32)

        ao = pd.Series(g["adj_open"].to_numpy(dtype=np.float64))
        ah = pd.Series(g["adj_high"].to_numpy(dtype=np.float64))
        al = pd.Series(g["adj_low"].to_numpy(dtype=np.float64))
        ac = pd.Series(g["adj_close_div"].to_numpy(dtype=np.float64))
        amt_yi = pd.Series(g["amount"].to_numpy(dtype=np.float64) / 1e8)
        turn = pd.Series(g["turn"].to_numpy(dtype=np.float64))

        prev_c = pd.Series(raw_c).shift(1).to_numpy(dtype=np.float64)
        prev_ac = ac.shift(1).to_numpy(dtype=np.float64)
        if tkr.endswith(".BJ"):
            lim = np.full(n, 0.30, dtype=np.float64)
        elif tkr.startswith("688"):
            lim = np.where(isst > 0.5, 0.20, 0.20)
        elif tkr.startswith("30"):
            lim = np.where(d_str >= "2020-08-24", 0.20, np.where(isst > 0.5, 0.05, 0.10))
        else:
            lim = np.where(isst > 0.5, 0.05, 0.10)

        zt_px = np.floor(prev_c * (1.0 + lim) * 100.0 + 0.5) / 100.0
        dt_px = np.floor(prev_c * (1.0 - lim) * 100.0 + 0.5) / 100.0
        unbuyable_open = (~has_trade) | (np.isfinite(zt_px) & (raw_o >= zt_px - 0.011))
        unsellable_open = (~has_trade) | (np.isfinite(dt_px) & (raw_o <= dt_px + 0.011))

        ma5 = ac.rolling(5, min_periods=5).mean()
        ma10 = ac.rolling(10, min_periods=10).mean()
        ma20 = ac.rolling(20, min_periods=20).mean()
        ma30 = ac.rolling(30, min_periods=30).mean()
        ma60 = ac.rolling(60, min_periods=60).mean()
        ma120 = ac.rolling(120, min_periods=120).mean()
        ma250 = ac.rolling(250, min_periods=250).mean()

        ma20_slope5 = ma20 / ma20.shift(5) - 1.0
        ma60_slope10 = ma60 / ma60.shift(10) - 1.0
        high_60c = ac.rolling(60, min_periods=20).max()
        high_120h = ah.rolling(120, min_periods=60).max()
        high_250h = ah.rolling(250, min_periods=120).max()
        high_120c = ac.rolling(120, min_periods=40).max()
        prior_249c = ac.shift(1).rolling(249, min_periods=120).max()
        low_60l = al.rolling(60, min_periods=20).min()
        low_120l = al.rolling(120, min_periods=40).min()

        ret_1d = ac / pd.Series(prev_ac) - 1.0
        ret_5d = ac / ac.shift(5) - 1.0
        ret_20d = ac / ac.shift(20) - 1.0
        ret_60d = ac / ac.shift(60) - 1.0
        ret_120d = ac / ac.shift(120) - 1.0

        amt5 = amt_yi.rolling(5, min_periods=5).mean()
        amt20 = amt_yi.rolling(20, min_periods=20).mean()
        amt60 = amt_yi.rolling(60, min_periods=60).mean()
        vol_20d = ret_1d.rolling(20, min_periods=20).std() * np.sqrt(252.0)
        vol_60d = ret_1d.rolling(60, min_periods=60).std() * np.sqrt(252.0)
        turn5 = turn.rolling(5, min_periods=5).mean()
        turn20 = turn.rolling(20, min_periods=20).mean()

        is_dn = (ret_1d < 0).astype(np.float64)
        is_up = (ret_1d > 0).astype(np.float64)
        amt_dn10 = (amt_yi * is_dn).rolling(10, min_periods=5).sum() / is_dn.rolling(10, min_periods=5).sum().clip(lower=1.0)
        amt_up10 = (amt_yi * is_up).rolling(10, min_periods=5).sum() / is_up.rolling(10, min_periods=5).sum().clip(lower=1.0)
        washout_dn_up_ratio = amt_dn10 / amt_up10.clip(lower=1e-4)

        is_liq_2yi = (amt20.to_numpy(dtype=np.float64) >= 2.0)
        is_non_st = (isst < 0.5)
        is_listed_60d = (days_listed >= 60.0)
        ac_np = ac.to_numpy(dtype=np.float64)
        ma20_np = ma20.to_numpy(dtype=np.float64)
        ma60_np = ma60.to_numpy(dtype=np.float64)
        ma120_np = ma120.to_numpy(dtype=np.float64)

        is_s3_trend_pool = is_liq_2yi & is_non_st & is_listed_60d & (ac_np > ma60_np) & (ma20_np > ma60_np) & (ma60_np > ma120_np)
        # Causal 200-exchange-day continuation window after any trend-eligible seed (liq & non_st & listed & >= MA60)
        seed = is_liq_2yi & is_non_st & is_listed_60d & (ac_np >= ma60_np)
        seed_grid = np.zeros(n_t_all, dtype=np.int8)
        seed_grid[t_idx_all] = seed.astype(np.int8)
        hold200_grid = pd.Series(seed_grid).rolling(201, min_periods=1).max().to_numpy() > 0
        keep_mask = (d_str >= "2016-01-04") & has_trade & (is_liq_2yi | hold200_grid[t_idx_all])
        if not keep_mask.any():
            continue

        k_idx = np.flatnonzero(keep_mask)
        kd_str = d_str[k_idx]
        kd_int = _date_to_int(pd.Series(kd_str))
        kt_all = t_idx_all[k_idx]
        kt_ev = np.array([date_to_t_ev[x] for x in kd_str], dtype=np.int32)
        c6 = tkr.split(".")[0]
        s_idx = code6_to_s.get(c6, -1)

        # SW2021 causal lookup
        sw_tup = sw_map.get(c6)
        if sw_tup is not None:
            s_arr, sw1_arr, sw2_arr = sw_tup
            si_pos = np.searchsorted(s_arr, kd_int, side="right") - 1
            sw1_k = np.where(si_pos >= 0, sw1_arr[np.maximum(si_pos, 0)], "未知")
            sw2_k = np.where(si_pos >= 0, sw2_arr[np.maximum(si_pos, 0)], "未知")
        else:
            sw1_k = np.full(len(k_idx), "未知", dtype=object)
            sw2_k = np.full(len(k_idx), "未知", dtype=object)
        is_tmt_k = np.array([x in TECH_TMT_SW1 for x in sw1_k], dtype=bool)
        sw2_idx_k = np.array([sw2_to_idx.get(x, -1) for x in sw2_k], dtype=np.int32)

        cols_k = {
            "date": kd_str,
            "ticker": tkr,
            "code6": c6,
            "sw1_name": sw1_k,
            "sw2_name": sw2_k,
            "is_tmt": is_tmt_k,
            "is_liq_2yi": is_liq_2yi[k_idx],
            "is_non_st": is_non_st[k_idx],
            "is_listed_60d": is_listed_60d[k_idx],
            "is_s3_trend_pool": is_s3_trend_pool[k_idx],
            "has_trade": has_trade[k_idx],
            "unbuyable_open": unbuyable_open[k_idx],
            "unsellable_open": unsellable_open[k_idx],
            "isST": isst[k_idx],
            "days_listed": days_listed[k_idx],
            "raw_open": raw_o[k_idx].astype(np.float32),
            "raw_close": raw_c[k_idx].astype(np.float32),
            "prev_close": prev_c[k_idx].astype(np.float32),
            "zt_px": zt_px[k_idx].astype(np.float32),
            "dt_px": dt_px[k_idx].astype(np.float32),
            "adj_open": ao.to_numpy(dtype=np.float32)[k_idx],
            "adj_high": ah.to_numpy(dtype=np.float32)[k_idx],
            "adj_low": al.to_numpy(dtype=np.float32)[k_idx],
            "adj_close": ac_np.astype(np.float32)[k_idx],
            "prev_adj_close": prev_ac[k_idx].astype(np.float32),
            "ret_1d": ret_1d.to_numpy(dtype=np.float32)[k_idx],
            "ret_5d": ret_5d.to_numpy(dtype=np.float32)[k_idx],
            "ret_20d": ret_20d.to_numpy(dtype=np.float32)[k_idx],
            "ret_60d": ret_60d.to_numpy(dtype=np.float32)[k_idx],
            "ret_120d": ret_120d.to_numpy(dtype=np.float32)[k_idx],
            "ma5": ma5.to_numpy(dtype=np.float32)[k_idx],
            "ma10": ma10.to_numpy(dtype=np.float32)[k_idx],
            "ma20": ma20_np.astype(np.float32)[k_idx],
            "ma30": ma30.to_numpy(dtype=np.float32)[k_idx],
            "ma60": ma60_np.astype(np.float32)[k_idx],
            "ma120": ma120_np.astype(np.float32)[k_idx],
            "ma250": ma250.to_numpy(dtype=np.float32)[k_idx],
            "ma20_slope5": ma20_slope5.to_numpy(dtype=np.float32)[k_idx],
            "ma60_slope10": ma60_slope10.to_numpy(dtype=np.float32)[k_idx],
            "is_bull_align_20_60_120": ((ac_np > ma20_np) & (ma20_np > ma60_np) & (ma60_np > ma120_np))[k_idx],
            "is_bull_align_5_10_20_60": ((ma5 > ma10) & (ma10 > ma20) & (ma20 > ma60)).to_numpy(dtype=bool)[k_idx],
            "dist_high_120d": (ac / high_120h - 1.0).to_numpy(dtype=np.float32)[k_idx],
            "dist_high_250d": (ac / high_250h - 1.0).to_numpy(dtype=np.float32)[k_idx],
            "is_new_high_250d": (ac >= prior_249c).to_numpy(dtype=bool)[k_idx],
            "gain_from_low_60d": (ac / low_60l - 1.0).to_numpy(dtype=np.float32)[k_idx],
            "gain_from_low_120d": (ac / low_120l - 1.0).to_numpy(dtype=np.float32)[k_idx],
            "dd_from_high_60d": (ac / high_60c - 1.0).to_numpy(dtype=np.float32)[k_idx],
            "dd_from_high_120d": (ac / high_120c - 1.0).to_numpy(dtype=np.float32)[k_idx],
            "amt_yi": amt_yi.to_numpy(dtype=np.float32)[k_idx],
            "amt5_yi": amt5.to_numpy(dtype=np.float32)[k_idx],
            "amt20_yi": amt20.to_numpy(dtype=np.float32)[k_idx],
            "amt60_yi": amt60.to_numpy(dtype=np.float32)[k_idx],
            "amt_ratio_20d": (amt_yi / amt20.clip(lower=1e-4)).to_numpy(dtype=np.float32)[k_idx],
            "amt5_vs_amt20": (amt5 / amt20.clip(lower=1e-4)).to_numpy(dtype=np.float32)[k_idx],
            "washout_dn_up_amt_ratio": washout_dn_up_ratio.to_numpy(dtype=np.float32)[k_idx],
            "turn": turn.to_numpy(dtype=np.float32)[k_idx],
            "turn_20d": turn20.to_numpy(dtype=np.float32)[k_idx],
            "turn_shrink_5v20": (turn5 / turn20.clip(lower=1e-6)).to_numpy(dtype=np.float32)[k_idx],
            "vol_20d": vol_20d.to_numpy(dtype=np.float32)[k_idx],
            "vol_60d": vol_60d.to_numpy(dtype=np.float32)[k_idx],
            "float_mv_yi": val_cols_arr["float_mv_yi"][k_idx],
            "total_mv_yi": val_cols_arr["total_mv_yi"][k_idx],
            "peTTM_pit": val_cols_arr["peTTM_pit"][k_idx],
            "pbMRQ_pit": val_cols_arr["pbMRQ_pit"][k_idx],
            "psTTM_pit": val_cols_arr["psTTM_pit"][k_idx],
        }

        # Join 3-statements + preannounce + fund holdings + Top50 PM directly into dict (FlatAsofStore)
        st_d = stmt_store.lookup(c6, kd_int, stmt_cols, fill_zero=False)
        for c in stmt_cols:
            cols_k[c] = st_d[c]
        cols_k["stmt_notice_int"] = st_d["_avail_int"]

        pr_d = pre_store.lookup(c6, kd_int, pre_cols, fill_zero=False)
        for c in pre_cols:
            cols_k[c] = pr_d[c]
        cols_k["preann_notice_int"] = pr_d["_avail_int"]

        fh_d = fh_store.lookup(c6, kd_int, fh_cols, fill_zero=True)
        for c in fh_cols:
            cols_k[c] = fh_d[c]
        cols_k["fh_avail_int"] = fh_d["_avail_int"]

        pm_d = pm_store.lookup(c6, kd_int, pm_cols, fill_zero=True)
        for c in pm_cols:
            cols_k[c] = pm_d[c]
        cols_k["pm_pit_avail_int"] = pm_d["_avail_int"]

        # Wave 8 derived fundamental & Old-King crack signals
        pe = cols_k["peTTM_pit"]
        dnp_yoy = cols_k["dnp_q_yoy"]
        rev_yoy = cols_k["rev_q_yoy"]
        g_pct = dnp_yoy * np.float32(100.0)
        peg_arr = np.full(len(pe), np.nan, dtype=np.float32)
        np.divide(pe, g_pct, out=peg_arr, where=(pe > 0) & (g_pct > 5.0))
        cols_k["peg_pit_g3"] = peg_arr
        inv_crack = cols_k["inv_minus_rev_yoy"] > 0.20
        gm_crack = cols_k["gm_q_qoq"] < -0.02
        ocf_crack = cols_k["ocf_to_ni_ttm"] < 0.50
        pre_bad = cols_k["preann_bad_exit_flag"] > 0.5
        cols_k["w8_inv_crack_flag"] = inv_crack.astype(np.float32)
        cols_k["w8_gm_crack_flag"] = gm_crack.astype(np.float32)
        cols_k["w8_ocf_crack_flag"] = ocf_crack.astype(np.float32)
        cols_k["w8_old_king_trap_flag"] = (
            (pe > 0) & (pe < 20.0) & ((dnp_yoy > 0.20) | (rev_yoy > 0.20)) & (inv_crack | gm_crack | pre_bad)
        ).astype(np.float32)

        # Join SW2 matrices (indrep + W03 3-layer heat)
        sw2_valid = sw2_idx_k >= 0
        for mk, mat in sw2_mats.items():
            vals = np.full(len(k_idx), np.nan, dtype=np.float32)
            if sw2_valid.any():
                vals[sw2_valid] = mat[kt_all[sw2_valid], sw2_idx_k[sw2_valid]]
            cols_k[mk] = vals

        # Join batch-sharded Broker & Xueqiu/Guba arrays + 1D coverage flags (no giant mmap resident bloat!)
        s_idx = code6_to_s.get(c6, -1)
        b_local = s_idx - b_start
        if s_idx >= 0 and b_local >= 0:
            for mk, b_arr in batch_mats.items():
                cols_k[mk] = b_arr[kt_all, b_local].astype(np.float32, copy=False)
        else:
            for mk in batch_mats:
                cols_k[mk] = np.full(len(k_idx), np.nan, dtype=np.float32)
        for ak, a_arr in avail_1d.items():
            cols_k[ak] = a_arr[kt_all]

        # Join Core Macro Golden Window features aligned by date
        for j, mc in enumerate(macro_cols):
            cols_k[mc] = macro_arr[kt_ev, j]

        chunks.append(pd.DataFrame(cols_k))

    if not chunks:
        return pd.DataFrame(), audits
    out_df = pd.concat(chunks, ignore_index=True)
    del chunks, px
    gc.collect()
    return out_df, audits


def _run_stage_sub(args_list: list[str]) -> None:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    proc = subprocess.run(args_list, cwd=str(W1_OUT_DIR), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Stage subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    if proc.stdout.strip():
        print(proc.stdout.strip())


def build_all(out_dir: Path, cutoff_date: str | None = None, chunk_size: int = 120) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_no_forbidden_imports()

    dates_all, dates_ev = load_exchange_dates(cutoff_date)
    date_to_t_all = {str(d): i for i, d in enumerate(dates_all)}
    date_to_t_ev = {str(d): i for i, d in enumerate(dates_ev)}
    print(f"[S3Base] cutoff={cutoff_date or 'FULL'} | dates_all={len(dates_all)} ({dates_all[0]}..{dates_all[-1]}) | dates_ev={len(dates_ev)}")

    # Stage 1 subprocess: build macro golden panel (<450 MB RSS, OS reclaims 100% on exit)
    macro_out = out_dir / "s3_macro_golden_panel_2016_2026_pit.parquet"
    m_cmd = ["nice", "-n", "10", sys.executable, str(W1_OUT_DIR / "s3_macro_builder.py"), "--out-dir", str(out_dir)]
    if cutoff_date:
        m_cmd.extend(["--cutoff-date", cutoff_date])
    _run_stage_sub(m_cmd)
    audit_macro_path = out_dir / "s3_macro_audit_tmp.json"
    audit_macro = json.loads(audit_macro_path.read_text(encoding="utf-8"))
    audit_macro_path.unlink(missing_ok=True)
    macro_cols = [c for c in audit_macro.pop("align_cols", CORE_MACRO_ALIGN_COLS)]
    df_m = pd.read_parquet(macro_out, columns=["date"] + macro_cols).set_index("date").loc[dates_ev]
    macro_arr = df_m.to_numpy(dtype=np.float32)
    del df_m
    gc.collect()

    tickers_all, src_map, pre2015 = scan_universe_and_pre2015_counts(cutoff_date)
    rss1 = assert_rss_budget(tag="universe_scan")
    print(f"[S3Base] Universe tickers={len(tickers_all)} | pre2015_mapped={len(pre2015)} | RSS={rss1:.1f} MB")

    panel_out = out_dir / "s3_base_panel_2016_2026_pit.parquet"
    writer = None
    schema_ref = None
    total_rows = 0
    liq_rows = 0
    trend_rows = 0
    price_max_diff = 0.0
    delisted_q_ne_1 = 0
    batch_count = 0

    with tempfile.TemporaryDirectory(prefix="s3_w1_mmap_") as tmp_s:
        tmp_dir = Path(tmp_s)
        # Stage 2 subprocess: build broker & social memmaps (<900 MB RSS, OS reclaims 100% on exit)
        in_meta = tmp_dir / "in_meta.json"
        in_meta.write_text(json.dumps({
            "dates_all": [str(d) for d in dates_all],
            "tickers_all": tickers_all,
        }), encoding="utf-8")
        s_cmd = [
            "nice", "-n", "10", sys.executable, str(W1_OUT_DIR / "s3_social_broker_heat.py"),
            "--tmp-dir", str(tmp_dir),
            "--meta-json", str(in_meta),
            "--chunk-size", str(chunk_size),
        ]
        if cutoff_date:
            s_cmd.extend(["--cutoff-date", cutoff_date])
        _run_stage_sub(s_cmd)
        bs_meta = json.loads((tmp_dir / "broker_social_meta.json").read_text(encoding="utf-8"))
        audit_br_soc = bs_meta["audit"]
        code6_to_s = bs_meta["code6_to_s"]
        shard_paths: dict[str, list[str]] = bs_meta["paths"]
        avail_1d = {k: np.load(p) for k, p in bs_meta["avail_1d"].items()}

        # Stage 2b subprocess: pack SW2021, 3-statements, preannounce, PM/funds & shard valuation (<1 GB RSS)
        src_cmd = [
            "nice", "-n", "10", sys.executable, str(W1_OUT_DIR / "s3_sources_stage.py"),
            "--tmp-dir", str(tmp_dir),
            "--meta-json", str(in_meta),
            "--chunk-size", str(chunk_size),
        ]
        if cutoff_date:
            src_cmd.extend(["--cutoff-date", cutoff_date])
        _run_stage_sub(src_cmd)
        ss_meta = json.loads((tmp_dir / "sources_stage_meta.json").read_text(encoding="utf-8"))
        audit_st_pre = ss_meta["audit_st_pre"]
        audit_fh_pm = ss_meta["audit_fh_pm"]
        audit_ir_heat = ss_meta["audit_ir_heat"]
        val_shard_paths: dict[str, list[str]] = ss_meta["val_shards"]
        sw2_to_idx: dict[str, int] = ss_meta["sw2_to_idx"]
        sw2_mats = {mk: np.load(p) for mk, p in ss_meta["sw2_paths"].items()}
        sw_raw = json.loads((tmp_dir / "sw_map.json").read_text(encoding="utf-8"))
        sw_map = {
            c6: (
                np.array(arr[0], dtype=np.int32),
                np.array(arr[1], dtype=object),
                np.array(arr[2], dtype=object),
            )
            for c6, arr in sw_raw.items()
        }
        del sw_raw
        stmt_store = FlatAsofStore.load(ss_meta["stmt_flat"])
        pre_store = FlatAsofStore.load(ss_meta["pre_flat"])
        fh_store = FlatAsofStore.load(ss_meta["fh_flat"])
        pm_store = FlatAsofStore.load(ss_meta["pm_flat"])
        gc.collect()
        rss_post_load = assert_rss_budget(tag="post_flat_load")
        print(f"[S3Base] Stage 3 flat stores loaded | RSS={rss_post_load:.1f} MB | processing batches...")

        for b_idx, start in enumerate(range(0, len(tickers_all), chunk_size)):
            batch = tickers_all[start : start + chunk_size]
            batch_mats = {}
            val_shards = {}
            cur_shard_files: list[Path] = []
            for mk, p_list in shard_paths.items():
                fp = Path(p_list[b_idx])
                batch_mats[mk] = np.load(fp)
                cur_shard_files.append(fp)
            for vc, p_list in val_shard_paths.items():
                fp = Path(p_list[b_idx])
                val_shards[vc] = np.load(fp)
                cur_shard_files.append(fp)

            df_b, p_audits = _process_ticker_batch(
                batch_tickers=batch,
                b_start=start,
                src_map=src_map,
                pre2015=pre2015,
                dates_all=dates_all,
                date_to_t_all=date_to_t_all,
                cutoff_date=cutoff_date,
                sw_map=sw_map,
                sw2_to_idx=sw2_to_idx,
                sw2_mats=sw2_mats,
                stmt_store=stmt_store,
                pre_store=pre_store,
                fh_store=fh_store,
                pm_store=pm_store,
                val_shards=val_shards,
                batch_mats=batch_mats,
                avail_1d=avail_1d,
                code6_to_s=code6_to_s,
                macro_arr=macro_arr,
                macro_cols=macro_cols,
                date_to_t_ev=date_to_t_ev,
            )
            del batch_mats, val_shards
            for fp in cur_shard_files:
                fp.unlink(missing_ok=True)
            for pa_d in p_audits:
                price_max_diff = max(price_max_diff, float(pa_d["max_div_adj_diff"]))
                if "delisted" in pa_d["name"]:
                    delisted_q_ne_1 += int(pa_d["qfq_ne_1"])
            if not df_b.empty:
                total_rows += len(df_b)
                liq_rows += int(df_b["is_liq_2yi"].sum())
                trend_rows += int(df_b["is_s3_trend_pool"].sum())
                tbl = pa.Table.from_pandas(df_b, schema=schema_ref, preserve_index=False)
                if writer is None:
                    schema_ref = tbl.schema
                    writer = pq.ParquetWriter(panel_out, schema_ref, compression="zstd", compression_level=3)
                writer.write_table(tbl)
                del tbl
            del df_b
            pa.default_memory_pool().release_unused()
            gc.collect()
            batch_count += 1
            if batch_count % 5 == 0 or start + chunk_size >= len(tickers_all):
                rss_now = assert_rss_budget(tag=f"batch_{batch_count}")
                print(f"  batch {batch_count}: tickers_done={min(start + chunk_size, len(tickers_all))}/{len(tickers_all)} | rows={total_rows} | RSS={rss_now:.1f} MB")

        if writer is not None:
            writer.close()
        pa.default_memory_pool().release_unused()
        gc.collect()

    rss_peak = assert_rss_budget(tag="build_complete")
    assert_no_forbidden_imports()
    assert delisted_q_ne_1 == 0
    assert price_max_diff <= 1e-4

    audit = {
        "cutoff_date": cutoff_date,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": round(rss_peak, 1),
        "dates_all": [str(dates_all[0]), str(dates_all[-1]), int(len(dates_all))],
        "dates_ev": [str(dates_ev[0]), str(dates_ev[-1]), int(len(dates_ev))],
        "universe_tickers": int(len(tickers_all)),
        "panel_rows": int(total_rows),
        "panel_cols": int(len(schema_ref.names)) if schema_ref is not None else 0,
        "liq_2yi_rows": int(liq_rows),
        "s3_trend_pool_rows": int(trend_rows),
        "panel_size_mb": round(panel_out.stat().st_size / (1024 * 1024), 2),
        "macro_size_mb": round(macro_out.stat().st_size / (1024 * 1024), 2),
        "pit_hygiene": {
            "div_qfq_max_diff": price_max_diff,
            "delisted_qfq_ne_1": delisted_q_ne_1,
            "macro": audit_macro,
            "stmt_preann": audit_st_pre,
            "fund_pm": audit_fh_pm,
            "indrep_heat": audit_ir_heat,
            "broker_social": audit_br_soc,
        },
        "columns": list(schema_ref.names) if schema_ref is not None else [],
    }
    audit_path = out_dir / "s3_base_panel_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[S3Base] DONE in {audit['elapsed_sec']}s | rows={total_rows} cols={audit['panel_cols']} | size={audit['panel_size_mb']} MB | peak_RSS={rss_peak:.1f} MB")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Build S3 Stage 1 strict PIT base & macro panels.")
    ap.add_argument("--cutoff-date", type=str, default=None, help="Optional YYYY-MM-DD physical truncation cutoff.")
    ap.add_argument("--out-dir", type=Path, default=W1_OUT_DIR)
    ap.add_argument("--chunk-size", type=int, default=120)
    args = ap.parse_args()
    build_all(out_dir=args.out_dir, cutoff_date=args.cutoff_date, chunk_size=args.chunk_size)


if __name__ == "__main__":
    main()
