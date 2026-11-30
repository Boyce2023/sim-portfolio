#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Memory-safe (<1.0 GB RSS per child phase) builder for pure non-financial V5.1-S3 panel."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from nofin_sources import (  # noqa: E402
    CNDB_DIR,
    DATA_DIR,
    W2B_RAW,
    assert_hygiene_and_rss,
    date_to_int,
    load_exchange_dates,
    load_stock_names,
    load_sw2021_map,
    load_top50_pm_store,
    load_us_cross_asset_by_sw1,
)
from nofin_sources_social import (  # noqa: E402
    load_broker_concept_social_zt,
    load_macro_prices_and_policy,
    load_nonfin_reg_risk_matrix,
    load_sw2_heat_and_indrep,
)


def scan_universe(cutoff_date: str | None) -> tuple[list[str], dict[str, str], dict[str, int]]:
    src_map: dict[str, str] = {}
    pre2015: dict[str, int] = {}
    cut_ts = pd.Timestamp(cutoff_date) if cutoff_date else None
    pre_ts = pd.Timestamp("2015-01-05")
    for tag, fp in (("a_daily", CNDB_DIR / "a_daily.parquet"), ("a_delisted", CNDB_DIR / "a_delisted_daily.parquet")):
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=["ticker", "date"]).to_pandas()
            df["date"] = pd.to_datetime(df["date"])
            if cut_ts is not None:
                df = df[df["date"] <= cut_ts]
            if df.empty:
                continue
            df = df[~df["ticker"].astype(str).str.endswith(".BJ")]
            for tkr, g in df.groupby("ticker", sort=False):
                t_s = str(tkr)
                if t_s not in src_map:
                    src_map[t_s] = tag
                c_pre = int((g["date"] < pre_ts).sum())
                if c_pre > 0:
                    pre2015[t_s] = pre2015.get(t_s, 0) + c_pre
            del df
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()
    return sorted(src_map.keys()), src_map, pre2015


def build_isst_matrix(dates_all: np.ndarray, tickers_all: list[str], cutoff_date: str | None) -> np.ndarray:
    cal_u = dates_all.astype("<U10")
    d_to_t = {str(d): i for i, d in enumerate(cal_u)}
    t_to_s = {t: i for i, t in enumerate(tickers_all)}
    mat = np.full((len(cal_u), len(tickers_all)), -1, dtype=np.int8)
    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=["date", "ticker", "isST"]).to_pandas()
        df["d"] = df["date"].astype(str).str.slice(0, 10)
        if cutoff_date:
            df = df[df["d"] <= cutoff_date]
        df = df[df["d"] >= "2015-01-05"]
        if df.empty:
            continue
        ti = df["d"].map(d_to_t).fillna(-1).to_numpy(dtype=np.int32)
        si = df["ticker"].map(t_to_s).fillna(-1).to_numpy(dtype=np.int32)
        ok = (ti >= 0) & (si >= 0)
        if ok.any():
            mat[ti[ok], si[ok]] = df["isST"].iloc[ok].fillna(0).to_numpy(dtype=np.int8)
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()
    return mat


def _load_delisted_qfq_fix(delist_tks: list[str], cutoff_date: str | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not delist_tks or not (W2B_RAW / "qfq_factor.npy").exists():
        return out
    w2b_dates = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    if cutoff_date:
        valid_d = w2b_dates <= cutoff_date
        w2b_dates = w2b_dates[valid_d]
        n_d = int(valid_d.sum())
    else:
        n_d = len(w2b_dates)
    w2b_tks = {str(t): j for j, t in enumerate(np.load(W2B_RAW / "tickers.npy"))}
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    for tk in delist_tks:
        j = w2b_tks.get(tk, -1)
        if j >= 0 and n_d > 0:
            out[tk] = (w2b_dates, np.array(qf_mm[:n_d, j], dtype=np.float64))
    del qf_mm
    return out


def _read_rg_pruned_prices(fp: Path, tks: list[str], cols: list[str], ts_lo: pd.Timestamp, ts_hi: pd.Timestamp) -> pd.DataFrame:
    if not tks:
        return pd.DataFrame(columns=cols)
    t_set = set(tks)
    t_min, t_max = min(t_set), max(t_set)
    pf = pq.ParquetFile(fp, memory_map=False)
    parts = []
    for rg in range(pf.num_row_groups):
        meta_rg = pf.metadata.row_group(rg)
        # Check ticker column statistics (index 1) if present
        skip = False
        for ci in range(meta_rg.num_columns):
            col_m = meta_rg.column(ci)
            if col_m.path_in_schema == "ticker" and col_m.is_stats_set and col_m.statistics.has_min_max:
                if str(col_m.statistics.max) < t_min or str(col_m.statistics.min) > t_max:
                    skip = True
                break
        if skip:
            continue
        df = pf.read_row_group(rg, columns=cols, use_threads=False).to_pandas()
        df = df[df["ticker"].isin(t_set)]
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= ts_lo) & (df["date"] <= ts_hi)]
            if not df.empty:
                parts.append(df)
        del df
    del pf
    pa.default_memory_pool().release_unused()
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def _load_batch_prices(
    batch_tickers: list[str],
    src_map: dict[str, str],
    cutoff_date: str | None,
    delist_qfq_map: dict[str, tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    a_tk = [t for t in batch_tickers if src_map[t] == "a_daily"]
    d_tk = [t for t in batch_tickers if src_map[t] == "a_delisted"]
    ts_lo = pd.Timestamp("2015-01-01")
    ts_hi = pd.Timestamp(cutoff_date) if cutoff_date else pd.Timestamp("2099-12-31")
    p_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    parts = []
    if a_tk:
        da = _read_rg_pruned_prices(CNDB_DIR / "a_daily.parquet", a_tk, p_cols, ts_lo, ts_hi)
        chk = (da["volume"] > 0) & (da["qfq_factor"] > 0) & (da["close"] > 0) & np.isfinite(da["adj_close"])
        if chk.any():
            assert float(np.max(np.abs(da.loc[chk, "close"] / da.loc[chk, "qfq_factor"] - da.loc[chk, "adj_close"]))) <= 1e-3
        parts.append(da)
    if d_tk:
        dd = _read_rg_pruned_prices(CNDB_DIR / "a_delisted_daily.parquet", d_tk, p_cols, ts_lo, ts_hi)
        if not dd.empty:
            dd["d_tmp"] = pd.to_datetime(dd["date"]).dt.strftime("%Y-%m-%d")
            qf_arr = dd["qfq_factor"].to_numpy(dtype=np.float64).copy()
            for idx_r, (tk_r, d_r) in enumerate(zip(dd["ticker"], dd["d_tmp"])):
                tup = delist_qfq_map.get(str(tk_r))
                if tup is not None:
                    w_dates, w_qf = tup
                    pos = int(np.searchsorted(w_dates, str(d_r)))
                    if pos < len(w_dates) and w_dates[pos] == str(d_r) and np.isfinite(w_qf[pos]) and w_qf[pos] > 0:
                        qf_arr[idx_r] = float(w_qf[pos])
            dd["qfq_factor"] = qf_arr
            dd.drop(columns=["d_tmp"], inplace=True)
        parts.append(dd)
    px = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=p_cols)
    del parts
    if not px.empty:
        px["date_str"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
        q = px["qfq_factor"].to_numpy(dtype=np.float64)
        px["adj_open"] = px["open"].to_numpy(dtype=np.float64) / q
        px["adj_high"] = px["high"].to_numpy(dtype=np.float64) / q
        px["adj_low"] = px["low"].to_numpy(dtype=np.float64) / q
        px["adj_close_calc"] = px["close"].to_numpy(dtype=np.float64) / q
    return px


def phase_sources(work_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    dates_all, dates_trade = load_exchange_dates(cutoff_date)
    tickers_all, src_map, pre2015 = scan_universe(cutoff_date)

    soc_paths = load_broker_concept_social_zt(dates_all, tickers_all, cutoff_date, work_dir)
    gc.collect()
    reg_mat = load_nonfin_reg_risk_matrix(dates_all, tickers_all, cutoff_date)
    reg_p = work_dir / "reg_risk.npy"
    np.save(reg_p, np.ascontiguousarray(reg_mat.T), allow_pickle=False)
    del reg_mat
    gc.collect()

    isst_mat = build_isst_matrix(dates_all, tickers_all, cutoff_date)
    isst_p = work_dir / "isst.npy"
    np.save(isst_p, np.ascontiguousarray(isst_mat.T), allow_pickle=False)
    del isst_mat
    gc.collect()

    sw_map = load_sw2021_map(cutoff_date)
    sw2_list = sorted({sw2 for arrs in sw_map.values() for sw2 in arrs[2] if sw2 and sw2 != "未知"})
    sw2_mats, sw2_to_idx = load_sw2_heat_and_indrep(dates_all, sw2_list, cutoff_date)
    sw2_paths = {}
    for k, arr in sw2_mats.items():
        p = work_dir / f"sw2_{k}.npy"
        np.save(p, arr, allow_pickle=False)
        sw2_paths[k] = str(p)
    del sw2_mats
    gc.collect()

    pm_store = load_top50_pm_store(cutoff_date)
    us_by_sw1 = load_us_cross_asset_by_sw1(dates_all, cutoff_date)
    macro_df = load_macro_prices_and_policy(dates_all, cutoff_date)
    macro_df.to_parquet(work_dir / "macro_all.parquet", index=False)

    with open(work_dir / "sources_bundle.pkl", "wb") as f:
        pickle.dump({
            "dates_all": dates_all,
            "dates_trade": dates_trade,
            "tickers_all": tickers_all,
            "src_map": src_map,
            "pre2015": pre2015,
            "soc_paths": {k: str(v) for k, v in soc_paths.items()},
            "reg_p": str(reg_p),
            "isst_p": str(isst_p),
            "sw_map": sw_map,
            "sw2_to_idx": sw2_to_idx,
            "sw2_paths": sw2_paths,
            "pm_store": pm_store,
            "us_by_sw1": us_by_sw1,
        }, f)

    rss = assert_hygiene_and_rss(tag="phase_sources")
    (work_dir / "rss_sources.json").write_text(json.dumps({"rss_mb": rss, "elapsed_sec": round(time.time() - t0, 2)}), encoding="utf-8")
    print(f"[Phase Sources] tickers={len(tickers_all)} dates={len(dates_all)} RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def phase_batches(work_dir: Path, cutoff_date: str | None, batch_size: int = 100, wave_idx: int = 0, n_waves: int = 3) -> None:
    t0 = time.time()
    with open(work_dir / "sources_bundle.pkl", "rb") as f:
        b = pickle.load(f)
    dates_all = b["dates_all"]
    tickers_all = b["tickers_all"]
    src_map = b["src_map"]
    pre2015 = b["pre2015"]
    sw_map = b["sw_map"]
    sw2_to_idx = b["sw2_to_idx"]
    pm_store = b["pm_store"]
    us_by_sw1 = b["us_by_sw1"]

    n_t_all = len(dates_all)
    n_s = len(tickers_all)
    date_to_t_all = {str(d): i for i, d in enumerate(dates_all)}
    tkr_to_s = {t: i for i, t in enumerate(tickers_all)}
    stock_names = load_stock_names()
    delist_qfq = _load_delisted_qfq_fix([t for t, s in src_map.items() if s == "a_delisted"], cutoff_date)

    soc_mms = {k: np.load(p, mmap_mode="r") for k, p in b["soc_paths"].items()}
    sw2_mms = {k: np.load(p, mmap_mode="r") for k, p in b["sw2_paths"].items()}
    reg_mm = np.load(b["reg_p"], mmap_mode="r")
    isst_mm = np.load(b["isst_p"], mmap_mode="r")

    mkt_cnt = np.zeros(n_t_all, dtype=np.int32)
    mkt_ab20 = np.zeros(n_t_all, dtype=np.int32)
    mkt_ab60 = np.zeros(n_t_all, dtype=np.int32)
    mkt_up = np.zeros(n_t_all, dtype=np.int32)
    mkt_amt = np.zeros(n_t_all, dtype=np.float64)

    shard_paths: list[str] = []
    ind_paths: list[str] = []

    all_batches = list(range(0, n_s, batch_size))
    w_start = (len(all_batches) * wave_idx) // n_waves
    w_end = (len(all_batches) * (wave_idx + 1)) // n_waves
    for b_idx in range(w_start, w_end):
        b0 = all_batches[b_idx]
        b1 = min(n_s, b0 + batch_size)
        b_tks = tickers_all[b0:b1]
        px = _load_batch_prices(b_tks, src_map, cutoff_date, delist_qfq)
        if px.empty:
            continue
        # Copy only this batch's contiguous ticker slice (~3 MB per matrix) so OS never pages in entire 63 MB arrays
        soc_batch = {k: np.array(mm[b0:b1], copy=True) for k, mm in soc_mms.items()}
        reg_batch = np.array(reg_mm[b0:b1], copy=True)
        isst_batch = np.array(isst_mm[b0:b1], copy=True)
        px = px.sort_values(["ticker", "date_str"]).drop_duplicates(["ticker", "date_str"], keep="first").reset_index(drop=True)
        b_chunks: list[pd.DataFrame] = []
        ind_chunks: list[pd.DataFrame] = []

        for tkr, g in px.groupby("ticker", sort=False):
            g = g.reset_index(drop=True)
            d_str = g["date_str"].to_numpy(dtype=object)
            t_idx_all = np.array([date_to_t_all.get(str(x), -1) for x in d_str], dtype=np.int32)
            valid_t = t_idx_all >= 0
            if not valid_t.all():
                g = g.iloc[valid_t].reset_index(drop=True)
                d_str = g["date_str"].to_numpy(dtype=object)
                t_idx_all = t_idx_all[valid_t]
            n = len(g)
            if n == 0:
                continue

            si = tkr_to_s[str(tkr)] - b0
            c6 = str(tkr).split(".")[0]
            isst_raw = isst_batch[si, t_idx_all].astype(np.float32)
            isst_raw[isst_raw < 0] = np.nan
            isst = pd.Series(isst_raw).ffill().fillna(0.0).to_numpy(dtype=np.int8)

            vol = g["volume"].to_numpy(dtype=np.float64)
            raw_o = g["open"].to_numpy(dtype=np.float64)
            raw_c = g["close"].to_numpy(dtype=np.float64)
            q_arr = g["qfq_factor"].to_numpy(dtype=np.float64)
            has_trade = (vol > 0) & (raw_o > 0) & (raw_c > 0) & np.isfinite(q_arr) & (q_arr > 0)
            days_listed = (pre2015.get(str(tkr), 0) + np.cumsum(has_trade.astype(np.int32))).astype(np.int32)

            ao = pd.Series(g["adj_open"].to_numpy(dtype=np.float64))
            ah = pd.Series(g["adj_high"].to_numpy(dtype=np.float64))
            al = pd.Series(g["adj_low"].to_numpy(dtype=np.float64))
            ac = pd.Series(g["adj_close_calc"].to_numpy(dtype=np.float64))
            amt_yi = pd.Series(np.where(has_trade, g["amount"].to_numpy(dtype=np.float64) / 1e8, 0.0))
            turn = pd.Series(g["turn"].to_numpy(dtype=np.float64))

            prev_c = pd.Series(raw_c).shift(1).to_numpy(dtype=np.float64)
            prev_ac = ac.shift(1).to_numpy(dtype=np.float64)
            if str(tkr).startswith("688") or str(tkr).startswith("689"):
                lim = np.full(n, 0.20, dtype=np.float64)
            elif str(tkr).startswith("30"):
                lim = np.where(d_str >= "2020-08-24", 0.20, np.where(isst > 0, 0.05, 0.10))
            else:
                lim = np.where(isst > 0, 0.05, 0.10)
            zt_px = np.floor(prev_c * (1.0 + lim) * 100.0 + 0.5) / 100.0
            dt_px = np.floor(prev_c * (1.0 - lim) * 100.0 + 0.5) / 100.0
            unbuyable_open = (~has_trade) | (np.isfinite(zt_px) & (raw_o >= zt_px - 0.011))
            unsellable_open = (~has_trade) | (np.isfinite(dt_px) & (raw_o <= dt_px + 0.011))
            is_zt_close = has_trade & np.isfinite(zt_px) & (raw_c >= zt_px - 0.011)

            ma5 = ac.rolling(5, min_periods=5).mean()
            ma10 = ac.rolling(10, min_periods=10).mean()
            ma20 = ac.rolling(20, min_periods=20).mean()
            ma30 = ac.rolling(30, min_periods=30).mean()
            ma60 = ac.rolling(60, min_periods=60).mean()
            ma120 = ac.rolling(120, min_periods=120).mean()
            ma10_slope5 = ma10 / ma10.shift(5) - 1.0
            ma20_slope5 = ma20 / ma20.shift(5) - 1.0
            ma30_slope5 = ma30 / ma30.shift(5) - 1.0
            ma60_slope10 = ma60 / ma60.shift(10) - 1.0

            hi60 = ah.rolling(60, min_periods=20).max()
            hi120 = ah.rolling(120, min_periods=40).max()
            hi250 = ah.rolling(250, min_periods=80).max()
            prior_249c = ac.shift(1).rolling(249, min_periods=80).max()
            lo60 = al.rolling(60, min_periods=20).min()
            lo120 = al.rolling(120, min_periods=40).min()
            pos_60d = (ac - lo60) / (hi60 - lo60).clip(lower=1e-6)
            pos_120d = (ac - lo120) / (hi120 - lo120).clip(lower=1e-6)
            dd_250 = ac / hi250.clip(lower=1e-6) - 1.0
            max_washout_120 = dd_250.rolling(120, min_periods=20).min()
            amp_1d = (ah - al) / pd.Series(prev_ac).clip(lower=1e-6)
            amp_20d = amp_1d.rolling(20, min_periods=12).mean()
            float_cap_yi = pd.Series(g["oshare"].to_numpy(dtype=np.float64) * raw_c / 1e8)

            ret_1d = ac / pd.Series(prev_ac) - 1.0
            ret_5d = ac / ac.shift(5) - 1.0
            ret_10d = ac / ac.shift(10) - 1.0
            ret_20d = ac / ac.shift(20) - 1.0
            ret_60d = ac / ac.shift(60) - 1.0
            ret_120d = ac / ac.shift(120) - 1.0
            ret_250d = ac / ac.shift(250) - 1.0

            amt5 = amt_yi.rolling(5, min_periods=3).mean()
            amt20 = amt_yi.rolling(20, min_periods=15).mean()
            amt60 = amt_yi.rolling(60, min_periods=30).mean()
            turn5 = turn.rolling(5, min_periods=3).mean()
            turn20 = turn.rolling(20, min_periods=15).mean()
            turn120 = turn.rolling(120, min_periods=40).mean()

            is_up = (ret_1d > 0).astype(np.float64)
            is_dn = (ret_1d < 0).astype(np.float64)
            up_amt20 = (amt_yi * is_up).rolling(20, min_periods=10).sum()
            dn_amt20 = (amt_yi * is_dn).rolling(20, min_periods=10).sum()
            up_dn_amt_20 = up_amt20 / dn_amt20.clip(lower=1e-4)
            pos_r2 = np.maximum(ret_1d.fillna(0.0), 0.0) ** 2
            neg_r2 = np.minimum(ret_1d.fillna(0.0), 0.0) ** 2
            upside_asym_20 = np.sqrt(pos_r2.rolling(20, min_periods=12).mean()) / np.sqrt(neg_r2.rolling(20, min_periods=12).mean()).clip(lower=1e-4)
            abs_r1 = ret_1d.abs()
            trend_eff_20 = ret_20d / abs_r1.rolling(20, min_periods=12).sum().clip(lower=1e-4)
            trend_eff_60 = ret_60d / abs_r1.rolling(60, min_periods=30).sum().clip(lower=1e-4)
            up_day_frac_20 = is_up.rolling(20, min_periods=12).mean()
            zt_cnt_5d = pd.Series(is_zt_close.astype(np.float64)).rolling(5, min_periods=1).sum()
            zt_cnt_20d = pd.Series(is_zt_close.astype(np.float64)).rolling(20, min_periods=1).sum()

            ac_np = ac.to_numpy(dtype=np.float64)
            ma20_np = ma20.to_numpy(dtype=np.float64)
            ma60_np = ma60.to_numpy(dtype=np.float64)
            amt20_np = amt20.to_numpy(dtype=np.float64)

            tr_m = has_trade & (days_listed >= 20)
            if tr_m.any():
                ti_m = t_idx_all[tr_m]
                np.add.at(mkt_cnt, ti_m, 1)
                np.add.at(mkt_ab20, ti_m, (ac_np[tr_m] > ma20_np[tr_m]).astype(np.int32))
                np.add.at(mkt_ab60, ti_m, (ac_np[tr_m] > ma60_np[tr_m]).astype(np.int32))
                np.add.at(mkt_up, ti_m, (ret_1d.to_numpy(np.float64)[tr_m] > 0).astype(np.int32))
                np.add.at(mkt_amt, ti_m, amt_yi.to_numpy(np.float64)[tr_m])

            m_ge16 = (d_str >= "2016-01-04") & has_trade
            if not m_ge16.any():
                continue
            all16_idx = np.flatnonzero(m_ge16)
            d16_str = d_str[all16_idx]
            d16_int = date_to_int(pd.Series(d16_str))
            sw_tup = sw_map.get(c6)
            if sw_tup is not None:
                s_arr, sw1_arr, sw2_arr, sw3_arr = sw_tup
                sp = np.searchsorted(s_arr, d16_int, side="right") - 1
                sw1_16 = np.where(sp >= 0, sw1_arr[np.maximum(sp, 0)], "未知")
                sw2_16 = np.where(sp >= 0, sw2_arr[np.maximum(sp, 0)], "未知")
                sw3_16 = np.where(sp >= 0, sw3_arr[np.maximum(sp, 0)], "未知")
            else:
                sw1_16 = np.full(len(all16_idx), "未知", dtype=object)
                sw2_16 = np.full(len(all16_idx), "未知", dtype=object)
                sw3_16 = np.full(len(all16_idx), "未知", dtype=object)

            liq_m = (amt20_np[all16_idx] >= 1.5) & (isst[all16_idx] == 0) & (days_listed[all16_idx] >= 60)
            if liq_m.any():
                li = all16_idx[liq_m]
                ind_chunks.append(pd.DataFrame({
                    "date": d16_str[liq_m],
                    "ticker": str(tkr),
                    "sw1": sw1_16[liq_m],
                    "sw2": sw2_16[liq_m],
                    "sw3": sw3_16[liq_m],
                    "amt_yi": amt_yi.to_numpy(np.float32)[li],
                    "amt20_yi": amt20_np.astype(np.float32)[li],
                    "ret_5d": ret_5d.to_numpy(np.float32)[li],
                    "ret_20d": ret_20d.to_numpy(np.float32)[li],
                    "ret_60d": ret_60d.to_numpy(np.float32)[li],
                    "amp_20d": amp_20d.to_numpy(np.float32)[li],
                    "dist_hi250": (ac / hi250.clip(lower=1e-6)).to_numpy(np.float32)[li],
                    "ab20": (ac_np[li] > ma20_np[li]).astype(np.int8),
                    "ab60": (ac_np[li] > ma60_np[li]).astype(np.int8),
                    "zt_5d": (zt_cnt_5d.to_numpy(np.float32)[li] > 0).astype(np.int8),
                    "bigup_5d": (ret_5d.to_numpy(np.float32)[li] >= 0.08).astype(np.int8),
                    "newhi60": (ac_np[li] >= hi60.to_numpy(np.float64)[li] * 0.99).astype(np.int8),
                }))

            is_liq_2yi = (amt20_np >= 2.0)
            seed = (amt20_np >= 1.5) & (isst == 0) & (days_listed >= 60) & (ac_np > ma20_np * 0.90)
            seed_grid = np.zeros(n_t_all, dtype=np.int8)
            seed_grid[t_idx_all] = seed.astype(np.int8)
            hold200 = pd.Series(seed_grid).rolling(210, min_periods=1).max().to_numpy() > 0
            keep_pos = np.flatnonzero(m_ge16 & (is_liq_2yi | hold200[t_idx_all]))
            if len(keep_pos) == 0:
                continue

            k_map = {int(v): idx for idx, v in enumerate(all16_idx)}
            k_in16 = np.array([k_map[int(v)] for v in keep_pos], dtype=np.int32)
            kd_str = d_str[keep_pos]
            kd_int = d16_int[k_in16]
            kt_all = t_idx_all[keep_pos]
            sw1_k, sw2_k, sw3_k = sw1_16[k_in16], sw2_16[k_in16], sw3_16[k_in16]
            is20_full = np.full(n, True, dtype=bool) if (str(tkr).startswith("688") or str(tkr).startswith("689")) else ((d_str >= "2020-08-24") if str(tkr).startswith("30") else np.full(n, False, dtype=bool))

            pm_d = pm_store.lookup(
                c6, kd_int,
                ["pm_cnt", "pm_wt_sum", "pm_wt_chg_pp", "pm_net_reduce_cnt", "pm_new_cnt", "pm_heavy_add_cnt", "pm_cnt_qoq", "pm_prev4q_max", "pm_is_fresh_face"],
                fill_zero=True,
            )
            sw2_i_k = np.array([sw2_to_idx.get(str(x), -1) for x in sw2_k], dtype=np.int32)

            row_dict = {
                "date": kd_str, "ticker": str(tkr), "code6": c6, "name": stock_names.get(c6, c6),
                "sw1": sw1_k, "sw2": sw2_k, "sw3": sw3_k,
                "is_liq_2yi": is_liq_2yi[keep_pos], "is_non_st": (isst[keep_pos] == 0),
                "is_listed_60d": (days_listed[keep_pos] >= 60), "days_listed": days_listed[keep_pos],
                "has_trade": has_trade[keep_pos], "unbuyable_open": unbuyable_open[keep_pos],
                "unsellable_open": unsellable_open[keep_pos], "isST": isst[keep_pos],
                "reg_risk_60d": reg_batch[si, kt_all],
                "raw_open": raw_o[keep_pos].astype(np.float32), "raw_close": raw_c[keep_pos].astype(np.float32),
                "prev_close": prev_c[keep_pos].astype(np.float32),
                "adj_open": ao.to_numpy(np.float32)[keep_pos], "adj_high": ah.to_numpy(np.float32)[keep_pos],
                "adj_low": al.to_numpy(np.float32)[keep_pos], "adj_close": ac_np.astype(np.float32)[keep_pos],
                "ma5": ma5.to_numpy(np.float32)[keep_pos], "ma10": ma10.to_numpy(np.float32)[keep_pos],
                "ma20": ma20_np.astype(np.float32)[keep_pos], "ma30": ma30.to_numpy(np.float32)[keep_pos],
                "ma60": ma60_np.astype(np.float32)[keep_pos], "ma120": ma120.to_numpy(np.float32)[keep_pos],
                "ma10_slope5": ma10_slope5.to_numpy(np.float32)[keep_pos],
                "ma20_slope5": ma20_slope5.to_numpy(np.float32)[keep_pos],
                "ma30_slope5": ma30_slope5.to_numpy(np.float32)[keep_pos],
                "ma60_slope10": ma60_slope10.to_numpy(np.float32)[keep_pos],
                "ret_1d": ret_1d.to_numpy(np.float32)[keep_pos], "ret_5d": ret_5d.to_numpy(np.float32)[keep_pos],
                "ret_10d": ret_10d.to_numpy(np.float32)[keep_pos], "ret_20d": ret_20d.to_numpy(np.float32)[keep_pos],
                "ret_60d": ret_60d.to_numpy(np.float32)[keep_pos], "ret_120d": ret_120d.to_numpy(np.float32)[keep_pos],
                "ret_250d": ret_250d.to_numpy(np.float32)[keep_pos],
                "dist_hi60": (ac / hi60.clip(lower=1e-6)).to_numpy(np.float32)[keep_pos],
                "dist_hi120": (ac / hi120.clip(lower=1e-6)).to_numpy(np.float32)[keep_pos],
                "dist_hi250": (ac / hi250.clip(lower=1e-6)).to_numpy(np.float32)[keep_pos],
                "pos_60d": pos_60d.to_numpy(np.float32)[keep_pos], "pos_120d": pos_120d.to_numpy(np.float32)[keep_pos],
                "amp_20d": amp_20d.to_numpy(np.float32)[keep_pos], "float_cap_yi": float_cap_yi.to_numpy(np.float32)[keep_pos],
                "is_20cm": is20_full[keep_pos], "is_new_hi250": (ac >= prior_249c).to_numpy(bool)[keep_pos],
                "max_washout_120": max_washout_120.to_numpy(np.float32)[keep_pos],
                "gain_from_lo60": (ac / lo60.clip(lower=1e-6) - 1.0).to_numpy(np.float32)[keep_pos],
                "amt_yi": amt_yi.to_numpy(np.float32)[keep_pos], "amt5_yi": amt5.to_numpy(np.float32)[keep_pos],
                "amt20_yi": amt20_np.astype(np.float32)[keep_pos], "amt60_yi": amt60.to_numpy(np.float32)[keep_pos],
                "amt_ratio_20d": (amt_yi / amt20.clip(lower=1e-4)).to_numpy(np.float32)[keep_pos],
                "amt_5v20": (amt5 / amt20.clip(lower=1e-4)).to_numpy(np.float32)[keep_pos],
                "amt_20v60": (amt20 / amt60.clip(lower=1e-4)).to_numpy(np.float32)[keep_pos],
                "turn": turn.to_numpy(np.float32)[keep_pos], "turn_20d": turn20.to_numpy(np.float32)[keep_pos],
                "turn_5v20": (turn5 / turn20.clip(lower=1e-6)).to_numpy(np.float32)[keep_pos],
                "turn_20v120": (turn20 / turn120.clip(lower=1e-6)).to_numpy(np.float32)[keep_pos],
                "up_dn_amt_20": up_dn_amt_20.to_numpy(np.float32)[keep_pos],
                "upside_asym_20": upside_asym_20.to_numpy(np.float32)[keep_pos],
                "trend_eff_20": trend_eff_20.to_numpy(np.float32)[keep_pos],
                "trend_eff_60": trend_eff_60.to_numpy(np.float32)[keep_pos],
                "up_day_frac_20": up_day_frac_20.to_numpy(np.float32)[keep_pos],
                "zt_cnt_5d": zt_cnt_5d.to_numpy(np.float32)[keep_pos],
                "zt_cnt_20d": zt_cnt_20d.to_numpy(np.float32)[keep_pos],
            }
            for pm_k, pm_v in pm_d.items():
                if pm_k != "_avail_int":
                    row_dict[pm_k] = pm_v
            for sk, mm_b in soc_batch.items():
                row_dict[sk] = mm_b[si, kt_all]
            for sw2k, sw2m in sw2_mms.items():
                arr_s = np.full(len(keep_pos), np.nan, dtype=np.float32)
                ok_s = sw2_i_k >= 0
                if ok_s.any():
                    arr_s[ok_s] = sw2m[kt_all[ok_s], sw2_i_k[ok_s]]
                row_dict[sw2k] = arr_s

            us_r20_v = np.zeros(len(keep_pos), dtype=np.float32)
            us_ab20_v = np.zeros(len(keep_pos), dtype=np.float32)
            for sw1_val in np.unique(sw1_k):
                proxy = us_by_sw1.get(str(sw1_val))
                if proxy is not None:
                    m_u = sw1_k == sw1_val
                    us_r20_v[m_u] = proxy["us_r20"][kt_all[m_u]]
                    us_ab20_v[m_u] = proxy["us_ab20"][kt_all[m_u]]
            row_dict["us_sw1_r20"] = us_r20_v
            row_dict["us_sw1_ab20"] = us_ab20_v
            b_chunks.append(pd.DataFrame(row_dict))

        if b_chunks:
            sp_p = work_dir / f"shard_{b_idx:03d}.parquet"
            pd.concat(b_chunks, ignore_index=True).to_parquet(sp_p, index=False)
            shard_paths.append(str(sp_p))
        if ind_chunks:
            ip_p = work_dir / f"ind_{b_idx:03d}.parquet"
            pd.concat(ind_chunks, ignore_index=True).to_parquet(ip_p, index=False)
            ind_paths.append(str(ip_p))
        del px, b_chunks, ind_chunks, soc_batch, reg_batch, isst_batch
        pa.default_memory_pool().release_unused()
        gc.collect()

    np.savez(
        work_dir / f"mkt_wave_{wave_idx}.npz",
        mkt_cnt=mkt_cnt, mkt_ab20=mkt_ab20, mkt_ab60=mkt_ab60, mkt_up=mkt_up, mkt_amt=mkt_amt,
    )
    rss = assert_hygiene_and_rss(tag=f"phase_batches_w{wave_idx}")
    (work_dir / f"batches_manifest_w{wave_idx}.json").write_text(
        json.dumps({"shard_paths": shard_paths, "ind_paths": ind_paths, "rss_mb": rss, "elapsed_sec": round(time.time() - t0, 2)}),
        encoding="utf-8",
    )
    print(f"[Phase Batches w{wave_idx}] shards={len(shard_paths)} RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def phase_layers(work_dir: Path, out_dir: Path, cutoff_date: str | None, n_waves: int = 3) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: list[Path] = []
    ind_paths: list[Path] = []
    macro_df = pd.read_parquet(work_dir / "macro_all.parquet")
    n_t_all = len(macro_df)
    mkt_cnt = np.zeros(n_t_all, dtype=np.int32)
    mkt_ab20 = np.zeros(n_t_all, dtype=np.int32)
    mkt_ab60 = np.zeros(n_t_all, dtype=np.int32)
    mkt_up = np.zeros(n_t_all, dtype=np.int32)
    mkt_amt = np.zeros(n_t_all, dtype=np.float64)

    for w_i in range(n_waves):
        bm = json.loads((work_dir / f"batches_manifest_w{w_i}.json").read_text(encoding="utf-8"))
        shard_paths.extend(Path(p) for p in bm["shard_paths"])
        ind_paths.extend(Path(p) for p in bm["ind_paths"])
        mz = np.load(work_dir / f"mkt_wave_{w_i}.npz")
        mkt_cnt += mz["mkt_cnt"]
        mkt_ab20 += mz["mkt_ab20"]
        mkt_ab60 += mz["mkt_ab60"]
        mkt_up += mz["mkt_up"]
        mkt_amt += mz["mkt_amt"]

    macro_df["mkt_cnt"] = mkt_cnt
    macro_df["all_a_ab20"] = np.where(mkt_cnt > 0, mkt_ab20 / np.maximum(mkt_cnt, 1), np.nan).astype(np.float32)
    macro_df["all_a_ab60"] = np.where(mkt_cnt > 0, mkt_ab60 / np.maximum(mkt_cnt, 1), np.nan).astype(np.float32)
    macro_df["mkt_up_ratio"] = np.where(mkt_cnt > 0, mkt_up / np.maximum(mkt_cnt, 1), np.nan).astype(np.float32)
    macro_df["mkt_amt_yi"] = mkt_amt.astype(np.float32)
    macro_df["mkt_amt_ratio60"] = (macro_df["mkt_amt_yi"] / macro_df["mkt_amt_yi"].rolling(60, min_periods=20).mean().clip(lower=1.0)).astype(np.float32)
    macro_df["mkt_amt_pct250"] = (
        macro_df["mkt_amt_yi"].rolling(250, min_periods=60).apply(lambda w: float(np.mean(w <= w.iloc[-1])), raw=False).fillna(0.5).astype(np.float32)
    )
    macro_trade = macro_df[macro_df["date"] >= "2016-01-04"].copy().reset_index(drop=True)
    macro_trade.to_parquet(out_dir / "nofin_macro.parquet", index=False)
    dates_trade = macro_trade["date"].to_numpy(dtype=object)
    date_to_di = {str(d): i for i, d in enumerate(dates_trade)}
    del macro_df, macro_trade
    gc.collect()

    tkr_to_sh: dict[str, int] = {}
    for sh_idx, sp in enumerate(shard_paths):
        t_col = pq.read_table(sp, columns=["ticker"])["ticker"].to_pylist()
        for ts in set(t_col):
            tkr_to_sh[str(ts)] = sh_idx

    tkr_vocab: list[str] = []
    tkr_to_ti: dict[str, int] = {}
    sw1_vocab: list[str] = ["未知"]
    sw1_to_ci: dict[str, int] = {"未知": 0}
    sw2_vocab: list[str] = ["未知"]
    sw2_to_ci: dict[str, int] = {"未知": 0}
    sw3_vocab: list[str] = ["未知"]
    sw3_to_ci: dict[str, int] = {"未知": 0}

    buf_sh: list[np.ndarray] = []
    buf_di: list[np.ndarray] = []
    buf_ti: list[np.ndarray] = []
    buf_s1: list[np.ndarray] = []
    buf_s2: list[np.ndarray] = []
    buf_s3: list[np.ndarray] = []
    f_cols = ["amt_yi", "amt20_yi", "ret_5d", "ret_20d", "ret_60d", "amp_20d", "dist_hi250"]
    b_cols = ["ab20", "ab60", "zt_5d", "bigup_5d", "newhi60"]
    buf_f: dict[str, list[np.ndarray]] = {c: [] for c in f_cols}
    buf_b: dict[str, list[np.ndarray]] = {c: [] for c in b_cols}

    for ip in ind_paths:
        df_p = pd.read_parquet(ip)
        if df_p.empty:
            continue
        buf_di.append(df_p["date"].map(date_to_di).to_numpy(dtype=np.int16))
        t_list = df_p["ticker"].astype(str).tolist()
        t_arr = np.empty(len(t_list), dtype=np.int32)
        sh_arr = np.empty(len(t_list), dtype=np.int16)
        for idx_r, ts in enumerate(t_list):
            ti = tkr_to_ti.get(ts)
            if ti is None:
                ti = len(tkr_vocab)
                tkr_vocab.append(ts)
                tkr_to_ti[ts] = ti
            t_arr[idx_r] = ti
            sh_arr[idx_r] = tkr_to_sh.get(ts, -1)
        buf_ti.append(t_arr)
        buf_sh.append(sh_arr)

        for col_n, vocab, cmap, dst_buf in [
            ("sw1", sw1_vocab, sw1_to_ci, buf_s1),
            ("sw2", sw2_vocab, sw2_to_ci, buf_s2),
            ("sw3", sw3_vocab, sw3_to_ci, buf_s3),
        ]:
            cats = pd.Categorical(df_p[col_n].astype(str))
            lmap = np.empty(len(cats.categories), dtype=np.int16)
            for k_c, cv in enumerate(cats.categories):
                ci = cmap.get(cv)
                if ci is None:
                    ci = len(vocab)
                    vocab.append(cv)
                    cmap[cv] = ci
                lmap[k_c] = ci
            dst_buf.append(lmap[cats.codes])

        for c in f_cols:
            buf_f[c].append(df_p[c].to_numpy(dtype=np.float32))
        for c in b_cols:
            buf_b[c].append(df_p[c].to_numpy(dtype=np.int8))
        del df_p

    if not buf_di:
        raise RuntimeError("No liquid industry rows built in phase_batches")

    ind_sh = np.concatenate(buf_sh); del buf_sh
    ind_di = np.concatenate(buf_di); del buf_di
    ind_ti = np.concatenate(buf_ti); del buf_ti
    ind_s1 = np.concatenate(buf_s1); del buf_s1
    ind_s2 = np.concatenate(buf_s2); del buf_s2
    ind_s3 = np.concatenate(buf_s3); del buf_s3
    ind_f = {c: np.concatenate(buf_f[c]) for c in f_cols}; del buf_f
    ind_b = {c: np.concatenate(buf_b[c]) for c in b_cols}; del buf_b
    (work_dir / "tkr_vocab.json").write_text(json.dumps(tkr_vocab, ensure_ascii=False), encoding="utf-8")
    gc.collect()

    def _build_layer(c_arr: np.ndarray, c_vocab: list[str], col_ind: str, prefix: str) -> None:
        ok = c_arr > 0
        di_ok = ind_di[ok]
        ci_ok = c_arr[ok]
        sh_v = ind_sh[ok]
        ti_v = ind_ti[ok]

        # 1) Ranks only on 6 slim columns
        df_rk = pd.DataFrame({
            "d_i": di_ok, "c_i": ci_ok,
            "r20": ind_f["ret_20d"][ok], "r60": ind_f["ret_60d"][ok],
            "dh": ind_f["dist_hi250"][ok], "a20": ind_f["amt20_yi"][ok],
        })
        g_dc = df_rk.groupby(["d_i", "c_i"], sort=False)
        rk_r20 = g_dc["r20"].rank(pct=True, na_option="bottom").to_numpy(np.float32)
        rk_r60 = g_dc["r60"].rank(pct=True, na_option="bottom").to_numpy(np.float32)
        rk_dh250 = g_dc["dh"].rank(pct=True, na_option="bottom").to_numpy(np.float32)
        rk_amt20 = g_dc["a20"].rank(pct=True, na_option="bottom").to_numpy(np.float32)
        del df_rk, g_dc
        gc.collect()

        rk_dir = work_dir / f"_rk_{prefix}"
        rk_dir.mkdir(parents=True, exist_ok=True)
        ord_sh = np.argsort(sh_v, kind="mergesort")
        sh_s = sh_v[ord_sh]
        chg = np.flatnonzero(sh_s[1:] != sh_s[:-1]) + 1
        for s_p, e_p in zip(np.concatenate([[0], chg]), np.concatenate([chg, [len(ord_sh)]])):
            sh_id = int(sh_s[s_p])
            if sh_id < 0:
                continue
            ix = ord_sh[s_p:e_p]
            np.savez(
                rk_dir / f"sh_{sh_id:03d}.npz",
                d_i=di_ok[ix], t_i=ti_v[ix],
                rk_r20=rk_r20[ix], rk_r60=rk_r60[ix], rk_dh250=rk_dh250[ix], rk_amt20=rk_amt20[ix],
            )
        del rk_r20, rk_r60, rk_dh250, rk_amt20, ord_sh, sh_s, sh_v, ti_v
        gc.collect()

        # 2) Top-5 on 3 cols
        top_df = pd.DataFrame({"d_i": di_ok, "c_i": ci_ok, "ret_20d": ind_f["ret_20d"][ok]}).sort_values(
            ["d_i", "c_i", "ret_20d"], ascending=[True, True, False]
        )
        top5 = top_df.groupby(["d_i", "c_i"], sort=False).head(5).groupby(["d_i", "c_i"], sort=False)["ret_20d"].mean().rename(f"{prefix}_top5_r20")
        del top_df
        gc.collect()

        # 3) Sector aggregation
        df_ag = pd.DataFrame({
            "d_i": di_ok, "c_i": ci_ok,
            "amt_yi": ind_f["amt_yi"][ok], "ret_5d": ind_f["ret_5d"][ok],
            "ret_20d": ind_f["ret_20d"][ok], "ret_60d": ind_f["ret_60d"][ok],
            "amp_20d": ind_f["amp_20d"][ok], "ab20": ind_b["ab20"][ok],
            "ab60": ind_b["ab60"][ok], "zt_5d": ind_b["zt_5d"][ok],
            "bigup_5d": ind_b["bigup_5d"][ok], "newhi60": ind_b["newhi60"][ok],
        })
        agg = df_ag.groupby(["d_i", "c_i"], sort=False).agg(
            n_liq=("amt_yi", "size"), ew_r5=("ret_5d", "mean"), ew_r20=("ret_20d", "mean"), ew_r60=("ret_60d", "mean"),
            ew_amp20=("amp_20d", "mean"), pct_ab20=("ab20", "mean"), pct_ab60=("ab60", "mean"), zt_pct_5d=("zt_5d", "mean"),
            bigup_pct_5d=("bigup_5d", "mean"), newhi60_pct=("newhi60", "mean"), amt_sum=("amt_yi", "sum"),
        ).join(top5, how="left").reset_index()
        del df_ag, top5
        gc.collect()

        day_tot = agg.groupby("d_i", sort=False)["amt_sum"].transform("sum").clip(lower=1.0)
        agg["amt_share"] = (agg["amt_sum"] / day_tot).astype(np.float32)
        agg = agg.sort_values(["c_i", "d_i"]).reset_index(drop=True)
        ga = agg.groupby("c_i", sort=False)
        agg["amt_share_5"] = ga["amt_share"].transform(lambda s: s.rolling(5, min_periods=3).mean())
        agg["amt_share_60"] = ga["amt_share"].transform(lambda s: s.rolling(60, min_periods=20).mean())
        agg["amt_share_5v60"] = (agg["amt_share_5"] / agg["amt_share_60"].clip(lower=1e-6)).astype(np.float32)
        agg["pct_ab20_chg5d"] = (agg["pct_ab20"] - ga["pct_ab20"].shift(5)).astype(np.float32)

        elig = agg["n_liq"] >= 3
        for rc in ("ew_r20", "ew_r60", f"{prefix}_top5_r20", "ew_amp20", "pct_ab20", "amt_share_5v60", "newhi60_pct", "bigup_pct_5d"):
            rk = agg[elig].groupby("d_i", sort=False)[rc].rank(pct=True)
            agg[f"rk_{rc}"] = np.nan
            agg.loc[elig, f"rk_{rc}"] = rk.astype(np.float32)

        agg[f"{prefix}_mainline_sc"] = (
            0.25 * agg[f"rk_{prefix}_top5_r20"].fillna(0.4)
            + 0.20 * agg["rk_ew_r20"].fillna(0.4)
            + 0.15 * agg["rk_ew_r60"].fillna(0.4)
            + 0.15 * agg["rk_pct_ab20"].fillna(0.4)
            + 0.10 * agg["rk_amt_share_5v60"].fillna(0.4)
            + 0.10 * agg["rk_newhi60_pct"].fillna(0.4)
            + 0.05 * agg["rk_ew_amp20"].fillna(0.4)
        ).astype(np.float32)

        c_arr_vocab = np.asarray(c_vocab, dtype=object)
        agg_out = pd.DataFrame({
            "date": dates_trade[agg["d_i"].to_numpy(np.int32)],
            col_ind: c_arr_vocab[agg["c_i"].to_numpy(np.int32)],
            f"{prefix}_n_liq": agg["n_liq"].astype(np.int32),
            f"{prefix}_ew_r20": agg["ew_r20"].astype(np.float32),
            f"{prefix}_ew_r60": agg["ew_r60"].astype(np.float32),
            f"{prefix}_ew_amp20": agg["ew_amp20"].astype(np.float32),
            f"{prefix}_top5_r20": agg[f"{prefix}_top5_r20"].astype(np.float32),
            f"{prefix}_pct_ab20": agg["pct_ab20"].astype(np.float32),
            f"{prefix}_pct_ab60": agg["pct_ab60"].astype(np.float32),
            f"{prefix}_pct_ab20_chg5d": agg["pct_ab20_chg5d"].astype(np.float32),
            f"{prefix}_amt_share_5v60": agg["amt_share_5v60"].astype(np.float32),
            f"{prefix}_zt_pct_5d": agg["zt_pct_5d"].astype(np.float32),
            f"{prefix}_newhi60_pct": agg["newhi60_pct"].astype(np.float32),
            f"{prefix}_mainline_sc": agg[f"{prefix}_mainline_sc"].astype(np.float32),
            f"{prefix}_elast_sc": (0.40 * agg[f"rk_{prefix}_top5_r20"].fillna(0.4) + 0.30 * agg["rk_ew_amp20"].fillna(0.4) + 0.30 * agg["rk_pct_ab20"].fillna(0.4)).astype(np.float32),
        })
        agg_out.to_parquet(work_dir / f"{prefix}_agg.parquet", index=False)
        del agg, agg_out
        gc.collect()

    _build_layer(ind_s1, sw1_vocab, "sw1", "sw1")
    _build_layer(ind_s2, sw2_vocab, "sw2", "sw2")
    _build_layer(ind_s3, sw3_vocab, "sw3", "sw3")
    rss = assert_hygiene_and_rss(tag="phase_layers")
    (work_dir / "rss_layers.json").write_text(json.dumps({"rss_mb": rss, "elapsed_sec": round(time.time() - t0, 2)}), encoding="utf-8")
    print(f"[Phase Layers] RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def phase_assemble(work_dir: Path, out_dir: Path, cutoff_date: str | None, n_waves: int = 3) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: list[Path] = []
    bat_rss_max = 0.0
    for w_i in range(n_waves):
        bm = json.loads((work_dir / f"batches_manifest_w{w_i}.json").read_text(encoding="utf-8"))
        shard_paths.extend(Path(p) for p in bm["shard_paths"])
        bat_rss_max = max(bat_rss_max, float(bm["rss_mb"]))

    macro_trade = pd.read_parquet(out_dir / "nofin_macro.parquet")
    dates_trade = macro_trade["date"].to_numpy(dtype=object)
    date_to_di = {str(d): i for i, d in enumerate(dates_trade)}
    n_t = len(dates_trade)
    del macro_trade

    tkr_vocab = json.loads((work_dir / "tkr_vocab.json").read_text(encoding="utf-8"))
    tkr_to_ti = {str(t): i for i, t in enumerate(tkr_vocab)}

    def _agg_to_dense_cube(agg_path: Path, col_ind: str, prefix: str):
        df = pd.read_parquet(agg_path)
        names = ["__MISSING__"] + sorted(df[col_ind].astype(str).unique().tolist())
        c_to_idx = {nm: i for i, nm in enumerate(names)}
        di = df["date"].map(date_to_di).to_numpy(np.int32)
        ci = df[col_ind].astype(str).map(c_to_idx).to_numpy(np.int32)
        n_c = len(names)
        num_cols = [c for c in df.columns if c not in ("date", col_ind)]
        cube_f: dict[str, np.ndarray] = {}
        n_col_name = f"{prefix}_n_liq"
        for nc in num_cols:
            if nc == n_col_name:
                mat = np.zeros((n_t, n_c), dtype=np.int32)
                mat[di, ci] = df[nc].fillna(0).to_numpy(np.int32)
            else:
                mat = np.full((n_t, n_c), np.nan, dtype=np.float32)
                mat[di, ci] = df[nc].to_numpy(np.float32)
            cube_f[nc] = mat
        del df
        return c_to_idx, cube_f

    sw1_map_i, sw1_cube = _agg_to_dense_cube(work_dir / "sw1_agg.parquet", "sw1", "sw1")
    sw2_map_i, sw2_cube = _agg_to_dense_cube(work_dir / "sw2_agg.parquet", "sw2", "sw2")
    sw3_map_i, sw3_cube = _agg_to_dense_cube(work_dir / "sw3_agg.parquet", "sw3", "sw3")
    r1_dir = work_dir / "_rk_sw1"
    r2_dir = work_dir / "_rk_sw2"
    r3_dir = work_dir / "_rk_sw3"
    gc.collect()

    def _lookup_rk_cols(rk_dir: Path, sh_idx: int, prefix: str, di_sh: np.ndarray, ti_sh: np.ndarray) -> dict[str, np.ndarray]:
        n_r = len(di_sh)
        out = {
            f"in_{prefix}_rk_r20": np.full(n_r, np.nan, dtype=np.float32),
            f"in_{prefix}_rk_r60": np.full(n_r, np.nan, dtype=np.float32),
            f"in_{prefix}_rk_dh250": np.full(n_r, np.nan, dtype=np.float32),
            f"in_{prefix}_rk_amt20": np.full(n_r, np.nan, dtype=np.float32),
        }
        fp = rk_dir / f"sh_{sh_idx:03d}.npz"
        if not fp.exists() or n_r == 0:
            return out
        z = np.load(fp)
        rk_key = z["t_i"].astype(np.int64) * 10000 + z["d_i"].astype(np.int64)
        sh_key = ti_sh.astype(np.int64) * 10000 + di_sh.astype(np.int64)
        ord_rk = np.argsort(rk_key)
        rk_sorted = rk_key[ord_rk]
        pos = np.searchsorted(rk_sorted, sh_key)
        pos_c = np.minimum(pos, max(len(rk_sorted) - 1, 0))
        hit = (len(rk_sorted) > 0) & (pos < len(rk_sorted)) & (rk_sorted[pos_c] == sh_key)
        if hit.any():
            src_idx = ord_rk[pos_c[hit]]
            out[f"in_{prefix}_rk_r20"][hit] = z["rk_r20"][src_idx]
            out[f"in_{prefix}_rk_r60"][hit] = z["rk_r60"][src_idx]
            out[f"in_{prefix}_rk_dh250"][hit] = z["rk_dh250"][src_idx]
            out[f"in_{prefix}_rk_amt20"][hit] = z["rk_amt20"][src_idx]
        return out

    panel_out = out_dir / "nofin_panel.parquet"
    writer = None
    tot_rows = 0
    for sh_idx, sp in enumerate(shard_paths):
        tbl_in = pq.read_table(sp)
        col_names = tbl_in.column_names
        cols_dict = {cn: tbl_in[cn].to_numpy(zero_copy_only=False) for cn in col_names}
        del tbl_in

        di_sh = pd.Series(cols_dict["date"]).map(date_to_di).to_numpy(np.int32)
        ti_sh = pd.Series(cols_dict["ticker"]).astype(str).map(tkr_to_ti).fillna(-1).to_numpy(np.int64)
        c1_sh = pd.Series(cols_dict["sw1"]).astype(str).map(sw1_map_i).fillna(0).to_numpy(np.int32)
        c2_sh = pd.Series(cols_dict["sw2"]).astype(str).map(sw2_map_i).fillna(0).to_numpy(np.int32)
        c3_sh = pd.Series(cols_dict["sw3"]).astype(str).map(sw3_map_i).fillna(0).to_numpy(np.int32)

        for nc, mat in sw1_cube.items():
            cols_dict[nc] = mat[di_sh, c1_sh]
        for nc, mat in sw2_cube.items():
            cols_dict[nc] = mat[di_sh, c2_sh]
        for nc, mat in sw3_cube.items():
            cols_dict[nc] = mat[di_sh, c3_sh]

        cols_dict.update(_lookup_rk_cols(r1_dir, sh_idx, "sw1", di_sh, ti_sh))
        cols_dict.update(_lookup_rk_cols(r2_dir, sh_idx, "sw2", di_sh, ti_sh))
        cols_dict.update(_lookup_rk_cols(r3_dir, sh_idx, "sw3", di_sh, ti_sh))

        pa_cols = {}
        for k_c, arr_c in cols_dict.items():
            if k_c in ("date", "ticker", "code6", "name", "sw1", "sw2", "sw3"):
                pa_cols[k_c] = pa.array([str(x) for x in arr_c], type=pa.string())
            else:
                pa_cols[k_c] = pa.array(arr_c)
        tbl_out = pa.table(pa_cols)
        if writer is None:
            writer = pq.ParquetWriter(panel_out, tbl_out.schema, compression="zstd", compression_level=3, use_dictionary=False)
        writer.write_table(tbl_out)
        tot_rows += len(di_sh)
        del cols_dict, pa_cols, tbl_out, di_sh, ti_sh, c1_sh, c2_sh, c3_sh
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer is not None:
        writer.close()

    rss = assert_hygiene_and_rss(tag="phase_assemble")
    src_r = json.loads((work_dir / "rss_sources.json").read_text())["rss_mb"]
    lay_r = json.loads((work_dir / "rss_layers.json").read_text())["rss_mb"]
    max_rss = max(src_r, bat_rss_max, lay_r, rss)
    audit = {
        "cutoff_date": cutoff_date or "FULL",
        "rows": tot_rows,
        "dates_trade": len(dates_trade),
        "max_date": str(dates_trade[-1]) if len(dates_trade) else "",
        "peak_rss_mb_by_phase": {"sources": src_r, "batches": bat_rss_max, "layers": lay_r, "assemble": rss},
        "peak_rss_mb_max": max_rss,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "nofin_panel_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Phase Assemble] rows={tot_rows} max_date={audit['max_date']} MaxRSS={max_rss} MB (assemble={rss} MB, {time.time()-t0:.1f}s)", flush=True)


def run_all_phases(out_dir: Path, cutoff_date: str | None = None) -> dict:
    work_dir = out_dir / "_tmp_build"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cmds = [
        ["--phase", "sources", "--work-dir", str(work_dir), "--out-dir", str(out_dir)],
        ["--phase", "batches", "--wave", "0", "--work-dir", str(work_dir), "--out-dir", str(out_dir)],
        ["--phase", "batches", "--wave", "1", "--work-dir", str(work_dir), "--out-dir", str(out_dir)],
        ["--phase", "batches", "--wave", "2", "--work-dir", str(work_dir), "--out-dir", str(out_dir)],
        ["--phase", "layers", "--work-dir", str(work_dir), "--out-dir", str(out_dir)],
        ["--phase", "assemble", "--work-dir", str(work_dir), "--out-dir", str(out_dir)],
    ]
    for c_args in cmds:
        cmd = [sys.executable, __file__] + c_args
        if cutoff_date:
            cmd += ["--cutoff-date", cutoff_date]
        subprocess.run(cmd, check=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    return json.loads((out_dir / "nofin_panel_audit.json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "sources", "batches", "layers", "assemble"])
    ap.add_argument("--wave", type=int, default=0)
    ap.add_argument("--cutoff-date", type=str, default=None)
    ap.add_argument("--work-dir", type=Path, default=CUR_DIR / "_panel_cache/_tmp_build")
    ap.add_argument("--out-dir", type=Path, default=CUR_DIR / "_panel_cache")
    args = ap.parse_args()
    if args.phase == "sources":
        phase_sources(args.work_dir, args.cutoff_date)
    elif args.phase == "batches":
        phase_batches(args.work_dir, args.cutoff_date, wave_idx=args.wave)
    elif args.phase == "layers":
        phase_layers(args.work_dir, args.out_dir, args.cutoff_date)
    elif args.phase == "assemble":
        phase_assemble(args.work_dir, args.out_dir, args.cutoff_date)
    else:
        run_all_phases(args.out_dir, args.cutoff_date)


if __name__ == "__main__":
    main()
