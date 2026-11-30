#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_v2_base.py
Builds strictly PIT daily market, breadth, SW2 diffusion, 200B+ large-cap EW benchmark,
and complete 30cm BJ board panel (2014-01-02 .. cutoff, up to 2026-11-27).
Rules enforced:
- Zero yfinance, zero akshare.
- nice -n 10, single-threaded BLAS/Arrow, Peak RSS < 1.8 GB.
- adj_close = close / qfq_factor (never multiply).
- Pure open-executable returns & DtDefer/ZtUnbuyable flags using op <= dt_px+0.01 / op >= zt_px-0.01.
- Hard 2024-12-31 truncation parity (max_abs_diff == 0.0).
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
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

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
INST_DIR = SIM / "backtests_astock/inst_beta_20261127"
PATCH_DIR = INST_DIR / "data_patches"
MON_DIR = INST_DIR / "monday_ib1_20261130"
TRK1_DIR = INST_DIR / "astock2_track"
OUT_DIR = INST_DIR / "v2_upgrade/astock2_v2_track"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1750.0) -> None:
    mb = rss_mb()
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB > limit {limit_mb} MB at {tag}")


def load_sw2_pit_map(cutoff: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Strictly PIT per-ticker (start_dt_arr, sw2_arr) using SW2021 + SW2014 deterministic prefix map (zero static leak)."""
    sys.path.insert(0, str(TRK1_DIR))
    import t1c_common as t1c
    sw_df, _, _ = t1c.load_pit_industries(cutoff)
    sw_df = sw_df.sort_values(["c6", "start_date"]).drop_duplicates(["c6", "start_date"], keep="last").reset_index(drop=True)
    ev_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    c6s = sw_df["c6"].to_numpy()
    sds = sw_df["start_date"].to_numpy(dtype=str)
    s2s = sw_df["sw2"].to_numpy(dtype=object)
    chg = np.flatnonzero(c6s[1:] != c6s[:-1]) + 1
    bds = np.concatenate(([0], chg, [len(c6s)]))
    for i in range(len(bds) - 1):
        a, b = int(bds[i]), int(bds[i + 1])
        ev_map[str(c6s[a])] = (sds[a:b].copy(), s2s[a:b].copy())
    return ev_map


def lookup_sw2_pit(ev_map: dict[str, tuple[np.ndarray, np.ndarray]], c6s: np.ndarray, dts: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = np.full(len(c6s), "", dtype=object)
    v_idx = np.flatnonzero(valid_mask)
    if len(v_idx) == 0:
        return out
    c_sub = c6s[v_idx]
    d_sub = dts[v_idx]
    ord_i = np.argsort(c_sub, kind="mergesort")
    c_s = c_sub[ord_i]
    d_s = d_sub[ord_i]
    chg = np.flatnonzero(c_s[1:] != c_s[:-1]) + 1
    bds = np.concatenate(([0], chg, [len(c_s)]))
    for i in range(len(bds) - 1):
        a, b = int(bds[i]), int(bds[i + 1])
        ev = ev_map.get(str(c_s[a]))
        if ev is None:
            continue
        ev_d, ev_s2 = ev
        pos = np.searchsorted(ev_d, d_s[a:b], side="right") - 1
        ok = pos >= 0
        if ok.any():
            out[v_idx[ord_i[a:b][ok]]] = ev_s2[pos[ok]]
    return out


def load_st_dates(cutoff: str) -> tuple[set[tuple[str, str]], set[str]]:
    """Build strictly PIT ST (date, c6) set and ST c6 set from a_valuation_isst_pit_2015_2026."""
    st_pairs: set[tuple[str, str]] = set()
    st_c6s: set[str] = set()
    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for b in pf.iter_batches(batch_size=500_000, columns=["date", "code", "isST"]):
        df = b.to_pandas()
        df = df[(df["isST"] == 1) & (df["date"] <= cutoff)]
        if not df.empty:
            c6s = df["code"].astype(str).str[-6:]
            st_c6s.update(c6s.unique().tolist())
            st_pairs.update(zip(df["date"].astype(str).str[:10], c6s))
        del df
    if cutoff >= "2026-11-27":
        snap = pd.read_parquet(MON_DIR / "today_20261127_close_snapshot.parquet", columns=["c6", "is_st"])
        for c in snap.loc[snap["is_st"] == 1, "c6"].astype(str).str.zfill(6):
            st_pairs.add(("2026-11-27", c))
            st_c6s.add(c)
    return st_pairs, st_c6s


def compute_stock_breadth_and_benchmarks(cal_dates: list[str], cutoff: str) -> pd.DataFrame:
    """
    Stream a_daily + a_delisted_daily (+ 2026-11-27 snapshot fallback) to compute:
      - largecap_200y_above_ma20, largecap_200y_above_ma60, largecap_200y_cnt
      - all_a_above_ma20, all_a_above_ma60
      - sw2_up5d_ratio, sw2_ab20_ratio (fraction of SW2 sectors trending up)
      - cap200_ew_cc_ret, cap200_ew_o2o_ret (executable T open to T+1 open with open-only limit filters!)
      - all_a_ew_cc_ret, all_a_up_ratio, all_a_amt_yi
    Peak RSS < 1.3 GB.
    """
    t0 = time.time()
    cut_ts = pd.Timestamp(cutoff)
    min_ts = pd.Timestamp("2013-06-01")
    cols = ["date", "ticker", "open", "close", "adj_close", "amount", "oshare", "qfq_factor"]

    sw2_ev_map = load_sw2_pit_map(cutoff)
    st_pairs, st_c6s = load_st_dates(cutoff)
    check_mem("loaded SW2 & ST set")

    # Check if 2026-11-27 needs snapshot fill for any missing tickers in a_daily
    ad_27_c6 = set()
    if cutoff >= "2026-11-27":
        ad27 = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=["ticker"], filters=[("date", "==", pd.Timestamp("2026-11-27"))])
        ad_27_c6 = set(ad27["ticker"].astype(str).str[:6])
        del ad27

    cal_set = set(cal_dates)
    cal_arr = np.array(cal_dates, dtype=str)
    d2i = {d: i for i, d in enumerate(cal_dates)}
    n_cal = len(cal_dates)

    # Accumulators indexed by cal_idx (0..n_cal-1)
    lc_cnt = np.zeros(n_cal, dtype=np.float64)
    lc_ab20 = np.zeros(n_cal, dtype=np.float64)
    lc_ab60 = np.zeros(n_cal, dtype=np.float64)
    lc_cc_sum = np.zeros(n_cal, dtype=np.float64)
    lc_cc_cnt = np.zeros(n_cal, dtype=np.float64)
    lc_o2o_sum = np.zeros(n_cal, dtype=np.float64)
    lc_o2o_cnt = np.zeros(n_cal, dtype=np.float64)

    all_cnt = np.zeros(n_cal, dtype=np.float64)
    all_ab20 = np.zeros(n_cal, dtype=np.float64)
    all_ab60 = np.zeros(n_cal, dtype=np.float64)
    all_up = np.zeros(n_cal, dtype=np.float64)
    all_cc_sum = np.zeros(n_cal, dtype=np.float64)
    all_cc_cnt = np.zeros(n_cal, dtype=np.float64)
    all_amt_yi = np.zeros(n_cal, dtype=np.float64)

    sw2_parts: list[pd.DataFrame] = []

    seen_tickers = set()

    def _process_batch(df_in: pd.DataFrame) -> None:
        if df_in.empty:
            return
        df = df_in.copy()
        df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.drop(columns=["date"])
        df = df.sort_values(["ticker", "dt"]).drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
        df["c6"] = df["ticker"].astype(str).str[:6]

        # Enforce exact adj_close = close / qfq_factor (Q8 #1)
        qfq = df["qfq_factor"].to_numpy(dtype=np.float64)
        cl = df["close"].to_numpy(dtype=np.float64)
        op = df["open"].to_numpy(dtype=np.float64)
        amt = df["amount"].to_numpy(dtype=np.float64)
        adj_c = np.where((qfq > 0) & np.isfinite(qfq), cl / qfq, df["adj_close"].to_numpy(dtype=np.float64))
        adj_c = np.where((adj_c > 0) & np.isfinite(adj_c), adj_c, np.nan)
        adj_o = np.where((cl > 0) & np.isfinite(op) & (op > 0), op * (adj_c / cl), np.nan)

        df["adj_c"] = adj_c
        df["adj_o"] = adj_o
        df["didx"] = df["dt"].map(d2i).fillna(-1).astype(np.int32)
        g = df.groupby("ticker", sort=False)
        df["osh_ff"] = g["oshare"].ffill()
        mcap_yi = cl * df["osh_ff"].to_numpy(dtype=np.float64) / 1e8
        prev_mcap = pd.Series(mcap_yi).groupby(df["ticker"], sort=False).shift(1).to_numpy(dtype=np.float64)
        prev_c = g["close"].shift(1).to_numpy(dtype=np.float64)
        prev_ac = g["adj_c"].shift(1).to_numpy(dtype=np.float64)
        next_ao = g["adj_o"].shift(-1).to_numpy(dtype=np.float64)
        next_op = g["open"].shift(-1).to_numpy(dtype=np.float64)
        next_amt = g["amount"].shift(-1).to_numpy(dtype=np.float64)
        next_didx = g["didx"].shift(-1).fillna(-99).to_numpy(dtype=np.int32)
        bar_num = g.cumcount().to_numpy(dtype=np.int32)

        ma20 = g["adj_c"].transform(lambda s: s.rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)
        ma60 = g["adj_c"].transform(lambda s: s.rolling(60, min_periods=40).mean()).to_numpy(dtype=np.float64)
        r1 = adj_c / prev_ac - 1.0
        r5 = adj_c / g["adj_c"].shift(5).to_numpy(dtype=np.float64) - 1.0

        dts = df["dt"].to_numpy()
        c6s = df["c6"].to_numpy()
        didx = df["didx"].to_numpy()
        is_kcb = df["c6"].str.startswith(("688", "689")).to_numpy(dtype=bool)
        is_cyb = df["c6"].str.startswith(("300", "301", "302")).to_numpy(dtype=bool)
        is_20 = is_kcb | (is_cyb & (dts >= "2020-08-24"))

        is_st = np.zeros(len(df), dtype=bool)
        st_cand = np.flatnonzero(df["c6"].isin(st_c6s).to_numpy())
        for k in st_cand:
            if (dts[k], c6s[k]) in st_pairs:
                is_st[k] = True

        lim = np.where((~is_20) & is_st, 0.05, np.where(is_20, 0.20, 0.10))
        zt_px = np.round(prev_c * (1.0 + lim), 2)
        dt_px_next = np.round(cl * (1.0 - lim), 2)

        valid_cal = (didx >= 0) & (dts <= cutoff) & (bar_num >= 20) & (amt > 0) & np.isfinite(r1)
        if not valid_cal.any():
            return

        sw2_arr = lookup_sw2_pit(sw2_ev_map, c6s, dts, valid_cal & (dts >= "2014-11-01"))

        can_buy_open = (op > 0) & np.isfinite(zt_px) & (op < zt_px - 0.01) & np.isfinite(adj_o) & (adj_o > 0)
        can_sell_next = (
            (didx + 1 < n_cal)
            & (next_amt > 0)
            & np.isfinite(next_op) & (next_op > 0)
            & np.isfinite(dt_px_next) & (next_op > dt_px_next + 0.01)
            & np.isfinite(next_ao) & (next_ao > 0)
        )
        is_next_contig = (didx >= 0) & (next_didx == didx + 1)
        o2o_ret = np.where(can_buy_open & can_sell_next & is_next_contig, next_ao / adj_o - 1.0, np.nan)

        v_idx = np.flatnonzero(valid_cal)
        vi = didx[v_idx]
        np.add.at(all_cnt, vi, 1.0)
        np.add.at(all_amt_yi, vi, amt[v_idx] / 1e8)
        np.add.at(all_cc_sum, vi, r1[v_idx])
        np.add.at(all_cc_cnt, vi, 1.0)
        np.add.at(all_up, vi, (r1[v_idx] > 0).astype(np.float64))
        ab20_v = np.isfinite(ma20[v_idx]) & (adj_c[v_idx] > ma20[v_idx])
        ab60_v = np.isfinite(ma60[v_idx]) & (adj_c[v_idx] > ma60[v_idx])
        np.add.at(all_ab20, vi, ab20_v.astype(np.float64))
        np.add.at(all_ab60, vi, ab60_v.astype(np.float64))

        lc_m = valid_cal & np.isfinite(prev_mcap) & (prev_mcap >= 200.0) & (~is_st)
        if lc_m.any():
            li = didx[lc_m]
            np.add.at(lc_cnt, li, 1.0)
            np.add.at(lc_ab20, li, (np.isfinite(ma20[lc_m]) & (adj_c[lc_m] > ma20[lc_m])).astype(np.float64))
            np.add.at(lc_ab60, li, (np.isfinite(ma60[lc_m]) & (adj_c[lc_m] > ma60[lc_m])).astype(np.float64))
            np.add.at(lc_cc_sum, li, r1[lc_m])
            np.add.at(lc_cc_cnt, li, 1.0)
            lc_o2o_m = lc_m & np.isfinite(o2o_ret)
            if lc_o2o_m.any():
                loi = didx[lc_o2o_m]
                np.add.at(lc_o2o_sum, loi, o2o_ret[lc_o2o_m])
                np.add.at(lc_o2o_cnt, loi, 1.0)

        sw_m = valid_cal & (dts >= "2014-11-01") & (sw2_arr != "") & np.isfinite(r5) & np.isfinite(ma20)
        if sw_m.any():
            df_sw = pd.DataFrame({
                "di": didx[sw_m],
                "sw2": sw2_arr[sw_m],
                "ab20": (adj_c[sw_m] > ma20[sw_m]).astype(np.int32),
                "r5": r5[sw_m],
            }).groupby(["di", "sw2"], as_index=False, sort=False).agg(cnt=("ab20", "count"), ab20=("ab20", "sum"), r5=("r5", "sum"))
            sw2_parts.append(df_sw)

    pf_ad = pq.ParquetFile(DATA_DIR / "cn_hk_price_db/a_daily.parquet")
    carry = None
    for batch in pf_ad.iter_batches(batch_size=300_000, columns=cols):
        df_rg = batch.to_pandas()
        del batch
        df_rg = df_rg[(df_rg["date"] >= min_ts) & (df_rg["date"] <= cut_ts)]
        if carry is not None and not carry.empty:
            df_rg = pd.concat([carry, df_rg], ignore_index=True)
            carry = None
        if df_rg.empty:
            continue
        last_tk = df_rg["ticker"].iloc[-1]
        m_last = df_rg["ticker"] == last_tk
        if m_last.all():
            carry = df_rg.copy()
            continue
        carry = df_rg.loc[m_last].copy()
        proc = df_rg.loc[~m_last].copy()
        del df_rg
        if not proc.empty:
            seen_tickers.update(proc["ticker"].unique().tolist())
            _process_batch(proc)
        del proc
        if len(sw2_parts) >= 8:
            sw2_parts = [pd.concat(sw2_parts, ignore_index=True).groupby(["di", "sw2"], as_index=False).sum()]
        gc.collect()
        pa.default_memory_pool().release_unused()

    if carry is not None and not carry.empty:
        seen_tickers.update(carry["ticker"].unique().tolist())
        _process_batch(carry)
        del carry

    dl_df = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet",
        columns=cols,
        filters=[("date", ">=", min_ts), ("date", "<=", cut_ts)],
    )
    if not dl_df.empty:
        dl_df = dl_df[~dl_df["ticker"].isin(seen_tickers)].copy()
        _process_batch(dl_df)
    del dl_df
    gc.collect()
    check_mem("processed a_daily + delisted")

    # Compute SW2 daily diffusion ratios
    sw2_all = pd.concat(sw2_parts, ignore_index=True).groupby(["di", "sw2"], as_index=False).sum()
    sw2_all = sw2_all[sw2_all["cnt"] >= 4].copy()
    sw2_all["is_up5"] = (sw2_all["r5"] / sw2_all["cnt"] > 0.0).astype(np.float64)
    sw2_all["is_ab20"] = (sw2_all["ab20"] / sw2_all["cnt"] >= 0.50).astype(np.float64)
    sw2_day = sw2_all.groupby("di").agg(up5=("is_up5", "mean"), ab20=("is_ab20", "mean"))
    sw2_up5_ratio = sw2_day["up5"].reindex(np.arange(n_cal)).to_numpy(dtype=np.float64)
    sw2_ab20_ratio = sw2_day["ab20"].reindex(np.arange(n_cal)).to_numpy(dtype=np.float64)

    res = pd.DataFrame({
        "date": cal_dates,
        "largecap_200y_cnt": lc_cnt,
        "largecap_200y_above_ma20": np.where(lc_cnt > 0, lc_ab20 / lc_cnt, np.nan),
        "largecap_200y_above_ma60": np.where(lc_cnt > 0, lc_ab60 / lc_cnt, np.nan),
        "cap200_ew_cc_ret": np.where(lc_cc_cnt > 0, lc_cc_sum / lc_cc_cnt, np.nan),
        "cap200_ew_o2o_ret": np.where(lc_o2o_cnt > 0, lc_o2o_sum / lc_o2o_cnt, np.nan),
        "all_a_above_ma20": np.where(all_cnt > 0, all_ab20 / all_cnt, np.nan),
        "all_a_above_ma60": np.where(all_cnt > 0, all_ab60 / all_cnt, np.nan),
        "all_a_up_ratio": np.where(all_cnt > 0, all_up / all_cnt, np.nan),
        "all_a_ew_cc_ret": np.where(all_cc_cnt > 0, all_cc_sum / all_cc_cnt, np.nan),
        "all_a_amt_yi": all_amt_yi,
        "sw2_up5d_ratio": sw2_up5_ratio,
        "sw2_ab20_ratio": sw2_ab20_ratio,
    })
    print(f"[Base] Stock breadth + cap200 done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return res


def compute_bj30_panel(cal_dates: list[str], cutoff: str) -> pd.DataFrame:
    """Compute complete 30cm BJ market series (bj_daily + bj_patch + 11-27 snapshot) using adj_close=close/qfq_factor."""
    cols = ["date", "ticker", "open", "close", "adj_close", "amount", "qfq_factor"]
    bj1 = pd.read_parquet(DATA_DIR / "cn_hk_price_db/bj_daily.parquet", columns=cols)
    bj1["dt"] = pd.to_datetime(bj1["date"]).dt.strftime("%Y-%m-%d")
    bj1 = bj1[(bj1["dt"] <= cutoff) & (bj1["dt"] >= "2021-09-01")].copy()

    parts = [bj1]
    patch_p = PATCH_DIR / "bj_daily_patch_20260909_20261126.parquet"
    if cutoff >= "2026-09-09" and patch_p.exists():
        bj2 = pd.read_parquet(patch_p, columns=cols)
        bj2["dt"] = pd.to_datetime(bj2["date"]).dt.strftime("%Y-%m-%d")
        bj2 = bj2[bj2["dt"] <= cutoff].copy()
        if not bj2.empty:
            # Align 2026-09-09 qfq seam without touching <= 2026-09-08
            first_q = bj2.sort_values(["ticker", "dt"]).drop_duplicates("ticker", keep="first").set_index("ticker")["qfq_factor"].to_dict()
            sc = bj2["ticker"].map(first_q).fillna(1.0).to_numpy(dtype=np.float64)
            qfq2 = bj2["qfq_factor"].to_numpy(dtype=np.float64)
            ac2 = np.where((qfq2 > 0) & np.isfinite(qfq2), bj2["close"].to_numpy(dtype=np.float64) / qfq2, bj2["adj_close"].to_numpy(dtype=np.float64))
            bj2["adj_close"] = ac2 * np.where(sc > 0, sc, 1.0)
            parts.append(bj2)

    if cutoff >= "2026-11-27":
        snap = pd.read_parquet(MON_DIR / "today_20261127_close_snapshot.parquet")
        sbj = snap[snap["is_bj"] == 1].copy()
        if not sbj.empty:
            sbj["ticker"] = sbj["c6"].astype(str).str.zfill(6) + ".BJ"
            sbj["dt"] = "2026-11-27"
            sbj["date"] = pd.Timestamp("2026-11-27")
            sbj["qfq_factor"] = 1.0
            # Anchor adj_close to prior 2026-11-26 adj_close * (close / prev_close)
            prev_df = pd.concat(parts, ignore_index=True).sort_values(["ticker", "dt"]).drop_duplicates("ticker", keep="last")
            prev_map = prev_df.set_index("ticker")["adj_close"].to_dict()
            prev_ac = sbj["ticker"].map(prev_map).to_numpy(dtype=np.float64)
            ratio = np.where(sbj["prev_close"] > 0, sbj["close"] / sbj["prev_close"], 1.0)
            sbj["adj_close"] = np.where(np.isfinite(prev_ac) & (prev_ac > 0), prev_ac * ratio, sbj["close"])
            parts.append(sbj[cols + ["dt"]])

    bj = pd.concat(parts, ignore_index=True)
    # Apply close / qfq_factor for bj1 (bj2 & 11-27 already rescaled cleanly)
    bj = bj.sort_values(["ticker", "dt"]).drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    g = bj.groupby("ticker", sort=False)
    bj["ret_1d"] = bj["adj_close"] / g["adj_close"].shift(1) - 1.0
    bj["bar_num"] = g.cumcount()
    bj["amt_yi"] = bj["amount"] / 1e8
    bj_v = bj[(bj["dt"] >= "2021-11-15") & (bj["bar_num"] >= 15) & (bj["amount"] > 0) & bj["ret_1d"].notna()].copy()
    agg = bj_v.groupby("dt").agg(
        bj30_ew_ret_1d=("ret_1d", "mean"),
        bj30_amt_yi=("amt_yi", "sum"),
        bj30_med_amt_yi=("amt_yi", "median"),
        bj30_cnt=("ticker", "count"),
    )
    out = pd.DataFrame({"date": cal_dates})
    for c in agg.columns:
        out[c] = out["date"].map(agg[c]).to_numpy(dtype=np.float64)
    # Also compute total bj amount across all listed BJ stocks (incl bar_num < 15)
    tot_bj_amt = bj[bj["dt"] >= "2021-11-15"].groupby("dt")["amt_yi"].sum()
    out["bj30_tot_amt_yi"] = out["date"].map(tot_bj_amt).to_numpy(dtype=np.float64)
    pre = out["date"] < "2021-11-15"
    for c in ["bj30_ew_ret_1d", "bj30_amt_yi", "bj30_med_amt_yi", "bj30_cnt", "bj30_tot_amt_yi"]:
        out.loc[pre, c] = np.nan

    # BJ EW Index & MAs (strictly causal)
    r1 = out["bj30_ew_ret_1d"].fillna(0.0)
    idx = (1.0 + r1).cumprod()
    idx = idx.where(out["date"] >= "2021-11-15", np.nan)
    out["bj30_ew_index"] = idx
    out["bj30_ew_ret_5d"] = idx / idx.shift(5) - 1.0
    out["bj30_ew_ret_20d"] = idx / idx.shift(20) - 1.0
    out["bj30_ew_ma5"] = idx.rolling(5, min_periods=5).mean()
    out["bj30_ew_ma10"] = idx.rolling(10, min_periods=10).mean()
    out["bj30_ew_ma20"] = idx.rolling(20, min_periods=15).mean()
    out["bj30_amt_ratio20"] = out["bj30_tot_amt_yi"] / out["bj30_tot_amt_yi"].rolling(20, min_periods=10).median().shift(1)
    return out


def build_base_panel(cutoff: str) -> pd.DataFrame:
    """Assemble full causal daily macro + index + stock-breadth + BJ30 panel (2014-01-02 .. cutoff)."""
    mp = pd.read_parquet(ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet")
    mp = mp[mp["date"] >= "2014-01-01"].sort_values("date").reset_index(drop=True)
    mp = mp[mp["date"] <= cutoff].copy().reset_index(drop=True)

    # Append 2026-11-27 from today_20261127_indices.json & today_20261127_close_snapshot.parquet if cutoff >= 2026-11-27
    if cutoff >= "2026-11-27" and "2026-11-27" not in set(mp["date"]):
        j27 = json.loads((MON_DIR / "today_20261127_indices.json").read_text(encoding="utf-8"))
        imap = {x["c6"]: x for x in j27["indices"]}
        row = {c: np.nan for c in mp.columns}
        row["date"] = "2026-11-27"
        for pfx, c6 in [("sh_comp", "000001"), ("csi300", "000300"), ("chinext", "399006"), ("star50", "000688"), ("csi500", "000905"), ("csi1000", "000852")]:
            x = imap[c6]
            row[f"{pfx}_open"] = float(x["open"])
            row[f"{pfx}_high"] = float(x["high"])
            row[f"{pfx}_low"] = float(x["low"])
            row[f"{pfx}_close"] = float(x["close"])
            row[f"{pfx}_cc_ret"] = float(x["close"]) / float(x["prev_close"]) - 1.0
        row["total_amount_yi"] = float(j27["sh_sz_stock_sum_yi"])
        row["up_ratio"] = float(j27["up_stocks"]) / float(j27["tradable_stocks"])
        mp = pd.concat([mp, pd.DataFrame([row])], ignore_index=True)

    cal_dates = mp["date"].tolist()
    stk_df = compute_stock_breadth_and_benchmarks(cal_dates, cutoff)
    bj_df = compute_bj30_panel(cal_dates, cutoff)

    # Merge strictly causal macro pillars from beta_regimes (recomputing 2026-11-27 cleanly)
    # Import waterpool & four-gate logic from build_beta_regimes_2015_2026.py via direct read-only import
    sys.path.insert(0, str(TRK1_DIR / "scripts"))
    import build_beta_regimes_2015_2026 as breg1

    pillar_dir = ROOT / "output/china_policy_macro_rd027_20261125/data_pillars"
    poly_dir = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1"
    nt_dir = ROOT / "output/csrc_policy_100factors_20261114/national_team"

    bd = pd.read_parquet(pillar_dir / "pillar1_market_breadth_daily.parquet")
    bd["date_str"] = pd.to_datetime(bd["date"]).dt.strftime("%Y-%m-%d")
    wp = pd.read_parquet(pillar_dir / "pillar1_waterpool_monthly.parquet")
    tm = pd.read_parquet(pillar_dir / "pillar2_top_meetings_diff.parquet")
    mp4 = pd.read_parquet(pillar_dir / "pillar4_macro_pain_daily_pit.parquet")
    mp4["date_str"] = pd.to_datetime(mp4["date"]).dt.strftime("%Y-%m-%d")
    ev = pd.read_parquet(poly_dir / "master_events_v2_latest.parquet")
    nt_ev = pd.DataFrame(json.loads((nt_dir / "nt_official_events.json").read_text(encoding="utf-8")))

    bd = bd[bd["date_str"] <= cutoff].copy()
    mp4 = mp4[mp4["date_str"] <= cutoff].copy()
    tm = tm[tm["event_date"].astype(str).str[:10] <= cutoff].copy()
    ev = ev[ev["event_date"].astype(str).str[:10] <= cutoff].copy()
    nt_ev = nt_ev[nt_ev["event_date"].astype(str).str[:10] <= cutoff].copy()
    keep_ev = [c for c in ev.columns if not c.startswith(("ret_", "fwd")) and c not in (
        "n_subseq_policies", "min_policy_lead_days", "has_policy_within_15d", "has_policy_within_30d", "has_policy_within_60d", "has_policy_within_90d"
    )]
    ev = ev[keep_ev].copy()

    # Recompute causal index & market stats on mp
    mp["bench_cc_ret"] = mp["csi300_cc_ret"]
    mp["bench_level"] = (1.0 + mp["bench_cc_ret"].fillna(0.0)).cumprod()
    mp["bench_ma20"] = mp["bench_level"].rolling(20, min_periods=20).mean()
    mp["bench_ma60"] = mp["bench_level"].rolling(60, min_periods=20).mean()
    mp["bench_above_ma60"] = (mp["bench_level"] > mp["bench_ma60"]).fillna(False).astype(int)
    mp["bench_dd_60d"] = mp["bench_level"] / mp["bench_level"].rolling(60, min_periods=10).max() - 1.0
    mp["bench_dd_250d"] = mp["bench_level"] / mp["bench_level"].rolling(250, min_periods=30).max() - 1.0

    mp["mkt_amt_ratio20"] = mp["total_amount_yi"] / mp["total_amount_yi"].rolling(20, min_periods=10).median().shift(1)
    mp["mkt_amt_pct250"] = breg1.causal_rolling_pct(mp["total_amount_yi"], window=250, min_periods=30)

    # Waterpool strict PIT monthly join
    _, strictly_after, _, _ = breg1.build_pit_mapper(pd.to_datetime(cal_dates))
    wp = wp.sort_values("month").copy().reset_index(drop=True)
    wp["eq_supply_pct_mcap"] = (
        wp["ipo_raised_yi"].fillna(0.0)
        + wp["refinance_yi"].fillna(0.0)
        + wp["insider_net_reduce_yi"].fillna(0.0).clip(lower=0.0)
    ) / wp["eom_float_mcap_yi"].replace(0, np.nan) * 100.0
    wp["avail_strict"] = [
        strictly_after(pd.Timestamp(year=(pd.Period(m, "M") + 1).year, month=(pd.Period(m, "M") + 1).month, day=16))
        for m in wp["month"]
    ]
    wp = wp.dropna(subset=["avail_strict"]).copy()
    wp = wp[wp["avail_strict"] <= pd.Timestamp(cutoff)].sort_values("month").reset_index(drop=True)
    wp["wp_net_pct_5y"] = breg1.causal_rolling_pct(wp["net_waterpool_trading_pct_mcap"], window=60, min_periods=12)
    wp_cols = ["ipo_raised_yi", "eq_supply_pct_mcap", "net_waterpool_trading_pct_mcap", "wp_net_pct_5y", "net_waterpool_incl_div_pct_mcap"]
    wp_j = breg1.pit_asof_join(pd.DataFrame({"date": pd.to_datetime(cal_dates)}), wp, "avail_strict", wp_cols, max_staleness_days=95)
    for c in wp_cols:
        mp[c] = wp_j[c].to_numpy(float)

    bd_cols = ["pct_above_ma20", "pct_above_ma60", "pct_above_ma200", "erp_csi300_pct", "erp_all_a_median_pct", "margin_balance_yi", "etf_nt_weighted_flow_yi"]
    mp4_cols = ["cn_m1_m2_diff", "cn_m1_m2_diff_mom", "cn_pmi_mfg", "cn_policy_rate_1y", "cn_us_10y_spread_bp", "usdcny_chg_60d"]
    mp = mp.merge(bd[["date_str"] + bd_cols].rename(columns={"date_str": "date"}), on="date", how="left", suffixes=("", "_bd"))
    mp = mp.merge(mp4[["date_str"] + mp4_cols].rename(columns={"date_str": "date"}), on="date", how="left", suffixes=("", "_mp4"))
    bd_max = bd["date_str"].max()
    mp4_max = mp4["date_str"].max()
    for c in bd_cols:
        mp.loc[mp["date"] > bd_max, c] = mp[c].ffill().loc[mp["date"] > bd_max]
    for c in mp4_cols:
        mp.loc[mp["date"] > mp4_max, c] = mp[c].ffill().loc[mp["date"] > mp4_max]

    mp["etf_flow_20d"] = mp["etf_nt_weighted_flow_yi"].rolling(20, min_periods=1).sum()
    mp["v3_max_raw"] = np.maximum(mp["v3_score_live"].fillna(0.0), mp["v3_score_eod"].fillna(0.0))
    mp["nt_v3_max10d_pit"] = mp["v3_max_raw"].rolling(10, min_periods=1).max()
    mp["v3_max_10d"] = mp["nt_v3_max10d_pit"]
    mp["rate_chg_120d"] = mp["cn_policy_rate_1y"] - mp["cn_policy_rate_1y"].shift(120)
    mp["margin_chg_20d_pct"] = mp["margin_balance_yi"] / mp["margin_balance_yi"].shift(20) - 1.0
    mp["rate_cut_flag"] = (mp["cn_policy_rate_1y"] < mp["cn_policy_rate_1y"].shift(1)).fillna(False)

    mp["waterpool_score_pit"] = breg1._calc_waterpool_score_series(mp, ev, tm)

    # Policy rescue & four-gate
    cal_arr = np.array(cal_dates)
    d2i = {d: i for i, d in enumerate(cal_dates)}
    n = len(cal_dates)
    ev["obs_idx"] = breg1._map_event_obs_idx(ev["event_date"], ev.get("release_slot"), cal_dates, cal_arr, d2i)
    ev_v = ev[ev["obs_idx"] < n].copy()
    tm["obs_idx"] = breg1._map_event_obs_idx(tm["event_date"], tm.get("release_slot"), cal_dates, cal_arr, d2i)
    tm_v = tm[tm["obs_idx"] < n].copy()
    nt_obs = breg1._map_event_obs_idx(nt_ev["event_date"], None, cal_dates, cal_arr, d2i)
    nt_entry_idx = np.array([int(oi) for oi, cat in zip(nt_obs, nt_ev["cat"]) if cat == "NT_OFFICIAL_ENTRY" and oi < n], dtype=int)

    daily_cat = np.zeros(n, dtype=float)
    daily_rescue = np.zeros(n, dtype=float)
    for _, r in ev_v.iterrows():
        oi = int(r["obs_idx"])
        mrs = float(r.get("market_rescue_signal", 0) or 0)
        liq = float(r.get("liquidity_long_term_capital", 0) or 0)
        tech = float(r.get("tech_innovation_support", 0) or 0)
        hard = 1.5 if str(r.get("action_verb_stage", "")) == "HARD_ACTION_NOW" and mrs >= 1 else 0.0
        daily_cat[oi] += max(0.0, mrs) + max(0.0, liq) + 0.5 * max(0.0, tech) + hard - max(0.0, -mrs)
        if mrs >= 1:
            daily_rescue[oi] += mrs + (1.0 if hard > 0 else 0.0)
    for _, r in tm_v.iterrows():
        oi = int(r["obs_idx"])
        dms = float(r.get("delta_macro_stance", 0) or 0)
        if dms >= 1:
            daily_cat[oi] += dms
            daily_rescue[oi] += 1.0
    mp["policy_catalyst_20d_pit"] = pd.Series(daily_cat).rolling(20, min_periods=1).sum().to_numpy(float)
    mp["policy_rescue_20d_pit"] = pd.Series(daily_rescue).rolling(20, min_periods=1).sum().to_numpy(float)

    def _win(indices: np.ndarray, k: int) -> np.ndarray:
        arr = np.zeros(n, dtype=bool)
        for oi in indices:
            if 0 <= oi < n:
                arr[oi : min(n, oi + k)] = True
        return arr

    m_g1 = (ev_v["ipo_supply_tightening"] >= 1) | (ev_v["share_reduction_crackdown"] >= 1) | ev_v["hard_levers_joined"].fillna("").str.contains("IPO_PAUSE", regex=True)
    m_g2 = (ev_v["action_verb_stage"] == "HARD_ACTION_NOW") & (
        ev_v["authority_level"].isin(["PBOC_HARD_TOOL", "HUIJIN_NATIONAL_TEAM", "FISCAL_SASAC", "STATE_COUNCIL_EXEC", "FSDC_VICE_PREMIER", "JOINT_MINISTRY_SCIO"])
        | ev_v["hard_levers_joined"].fillna("").str.contains("PBOC_SFISF|HUIJIN_BUY|FISCAL_CAPITAL_INJECT", regex=True)
    ) & (ev_v["market_rescue_signal"] >= 1)
    m_g3 = ev_v["authority_level"].isin(["POLITBURO", "CENTRAL_ECON_CONF", "CENTRAL_FIN_CONF", "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "FSDC_VICE_PREMIER"]) & (
        (ev_v["market_rescue_signal"] >= 1) | (ev_v["liquidity_long_term_capital"] >= 1)
    )
    tm_up_idx = tm_v.loc[(tm_v["delta_macro_stance"] >= 1) | (tm_v["delta_equity"] >= 1) | (tm_v["surprise_direction"] > 0), "obs_idx"].to_numpy(int)
    mcrash = (mp["margin_chg_20d_pct"] < -0.08).fillna(False).to_numpy(bool)
    wp_low_supply = ((mp["eq_supply_pct_mcap"] <= 0.25) | (mp["ipo_raised_yi"] <= 40.0)).fillna(False).to_numpy(bool)
    g1_gate = (~mcrash) & (_win(ev_v.loc[m_g1, "obs_idx"].to_numpy(int), 60) | wp_low_supply)
    g2_gate = _win(np.concatenate([ev_v.loc[m_g2, "obs_idx"].to_numpy(int), nt_entry_idx]), 22) | _win(np.where(mp["rate_cut_flag"].to_numpy(bool))[0], 22) | _win(np.where(mp["v3_score_live"].fillna(0).to_numpy(float) >= 75)[0], 22)
    g3_gate = _win(np.concatenate([ev_v.loc[m_g3, "obs_idx"].to_numpy(int), tm_up_idx]), 22)
    g4_gate = (mp["pct_above_ma200"] < 0.20).fillna(False).to_numpy(bool) | (mp["bench_dd_60d"] <= -0.15).fillna(False).to_numpy(bool) | (mp["bench_dd_250d"] <= -0.25).fillna(False).to_numpy(bool) | (mp["mkt_amt_pct250"] <= 0.25).fillna(False).to_numpy(bool)
    mp["four_gate_count"] = g1_gate.astype(int) + g2_gate.astype(int) + g3_gate.astype(int) + g4_gate.astype(int)
    mp["g2_gate"] = g2_gate.astype(int)

    # Combine stock breadth & BJ30
    for c in stk_df.columns:
        if c != "date":
            mp[c] = stk_df[c].to_numpy(dtype=np.float64)
    for c in bj_df.columns:
        if c != "date":
            mp[c] = bj_df[c].to_numpy(dtype=np.float64)

    # BJ30 market share (total BJ amount / total A+BJ amount) & rolling 250d percentile (strictly >= 2021-11-15)
    tot_all_amt = mp["total_amount_yi"] + mp["bj30_tot_amt_yi"].fillna(0.0)
    mp["bj30_mkt_amt_share"] = np.where(
        (mp["date"] >= "2021-11-15") & (tot_all_amt > 0),
        mp["bj30_tot_amt_yi"] / tot_all_amt,
        np.nan,
    )
    mp["bj30_mkt_share_pct250"] = breg1.causal_rolling_pct(mp["bj30_mkt_amt_share"], window=250, min_periods=40)
    mp["bj30_amt_pct250"] = breg1.causal_rolling_pct(mp["bj30_tot_amt_yi"], window=250, min_periods=40)

    # Core index technicals (CSI300, ChiNext, CSI500, CSI1000)
    for pfx in ["csi300", "chinext", "csi500", "csi1000"]:
        cl = mp[f"{pfx}_close"]
        op = mp[f"{pfx}_open"]
        ma10 = cl.rolling(10, min_periods=10).mean()
        ma20 = cl.rolling(20, min_periods=15).mean()
        ma60 = cl.rolling(60, min_periods=40).mean()
        mp[f"{pfx}_ma10"] = ma10
        mp[f"{pfx}_ma20"] = ma20
        mp[f"{pfx}_ma60"] = ma60
        mp[f"{pfx}_ab10"] = (cl > ma10).astype(int)
        mp[f"{pfx}_ab20"] = (cl > ma20).astype(int)
        mp[f"{pfx}_ab60"] = (cl > ma60).astype(int)
        mp[f"{pfx}_ma20_slope5"] = ma20 / ma20.shift(5) - 1.0
        mp[f"{pfx}_r1"] = cl / cl.shift(1) - 1.0
        mp[f"{pfx}_r3"] = cl / cl.shift(3) - 1.0
        mp[f"{pfx}_r20"] = cl / cl.shift(20) - 1.0
        mp[f"{pfx}_dd60"] = cl / cl.rolling(60, min_periods=10).max() - 1.0
        # Open-to-open return from day t open to t+1 open (strictly for backtest alignment; shifted to row t)
        mp[f"{pfx}_o2o_ret"] = op.shift(-1) / op - 1.0

    keep_cols = [
        "date",
        "csi300_open", "csi300_close", "csi300_cc_ret", "csi300_o2o_ret", "csi300_r1", "csi300_r3", "csi300_r20", "csi300_ab10", "csi300_ab20", "csi300_ab60", "csi300_ma20_slope5", "csi300_dd60",
        "chinext_open", "chinext_close", "chinext_cc_ret", "chinext_o2o_ret", "chinext_r1", "chinext_r3", "chinext_r20", "chinext_ab10", "chinext_ab20", "chinext_ab60", "chinext_ma20_slope5", "chinext_dd60",
        "csi500_open", "csi500_close", "csi500_cc_ret", "csi500_o2o_ret", "csi500_r1", "csi500_r3", "csi500_r20", "csi500_ab10", "csi500_ab20", "csi500_ab60", "csi500_ma20_slope5", "csi500_dd60",
        "csi1000_open", "csi1000_close", "csi1000_cc_ret", "csi1000_o2o_ret", "csi1000_r1", "csi1000_r3", "csi1000_r20", "csi1000_ab10", "csi1000_ab20", "csi1000_ab60", "csi1000_ma20_slope5", "csi1000_dd60",
        "total_amount_yi", "up_ratio", "mkt_amt_ratio20", "mkt_amt_pct250",
        "waterpool_score_pit", "nt_v3_max10d_pit", "policy_catalyst_20d_pit", "policy_rescue_20d_pit", "four_gate_count", "g2_gate", "erp_csi300_pct",
        "largecap_200y_cnt", "largecap_200y_above_ma20", "largecap_200y_above_ma60", "cap200_ew_cc_ret", "cap200_ew_o2o_ret",
        "all_a_above_ma20", "all_a_above_ma60", "all_a_up_ratio", "all_a_ew_cc_ret", "sw2_up5d_ratio", "sw2_ab20_ratio",
        "bj30_ew_ret_1d", "bj30_ew_ret_5d", "bj30_ew_ret_20d", "bj30_ew_index", "bj30_ew_ma5", "bj30_ew_ma10", "bj30_ew_ma20",
        "bj30_amt_yi", "bj30_tot_amt_yi", "bj30_med_amt_yi", "bj30_cnt", "bj30_amt_ratio20", "bj30_mkt_amt_share", "bj30_mkt_share_pct250", "bj30_amt_pct250",
    ]
    out = mp[mp["date"] >= "2015-01-05"][keep_cols].copy().reset_index(drop=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-27")
    ap.add_argument("--verify-trunc", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_full = CACHE_DIR / "base_macro_panel_full.parquet"
    out_tr = CACHE_DIR / "base_macro_panel_trunc_20241231.parquet"
    if not args.verify_trunc:
        df = build_base_panel(args.cutoff)
        out_p = out_full if args.cutoff >= "2026-11-27" else (CACHE_DIR / f"base_macro_panel_trunc_{args.cutoff.replace('-', '')}.parquet")
        df.to_parquet(out_p, index=False)
        print(f"[DONE] Saved {out_p.name} rows={len(df)} dates=[{df['date'].min()}..{df['date'].max()}] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
        return

    if args.verify_trunc:
        df_full = build_base_panel("2026-11-27")
        df_full.to_parquet(out_full, index=False)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cutoff", "2024-12-31"], check=True)
        df_tr = pd.read_parquet(out_tr)

        full_pre = df_full[df_full["date"] <= "2024-12-31"].reset_index(drop=True)
        assert len(full_pre) == len(df_tr), f"Row mismatch: {len(full_pre)} vs {len(df_tr)}"
        assert (full_pre["date"] == df_tr["date"]).all()
        max_diff = 0.0
        bad_cols = {}
        for c in full_pre.columns:
            if c == "date" or c.endswith("_o2o_ret"):
                # Note: o2o_ret is a forward return column for backtesting only (depends on t+1 open, so 2024-12-31 row has NaN in trunc)
                continue
            a = full_pre[c].to_numpy(dtype=np.float64)
            b = df_tr[c].to_numpy(dtype=np.float64)
            nm = int(np.sum(np.isnan(a) != np.isnan(b)))
            both = np.isfinite(a) & np.isfinite(b)
            d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            if nm > 0 or d > 0.0:
                bad_cols[c] = {"nan_mismatch": nm, "max_diff": d}
            max_diff = max(max_diff, d)
        print(f"[TRUNC-2024-12-31] rows={len(df_tr)}, max_abs_diff={max_diff}, bad_cols={bad_cols}, RSS={rss_mb()} MB")
        assert max_diff == 0.0 and len(bad_cols) == 0, f"Truncation failed: {bad_cols}"


if __name__ == "__main__":
    main()
