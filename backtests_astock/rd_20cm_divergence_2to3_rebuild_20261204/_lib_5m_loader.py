#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_5m_loader.py — Local 5m/1m loader + targeted Baostock 5m backfill (zero yfinance)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import glob
import sys
import time
from collections import defaultdict
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
BS_CACHE = CACHE_DIR / "bs_5m_20cm_rebuild.parquet"


def _scale_bars(arr: np.ndarray, raw_open: float | None) -> np.ndarray:
    if arr is None or len(arr) == 0:
        return arr
    o_bar = float(arr[0, 1])
    if raw_open and raw_open > 0 and o_bar > 0 and abs(o_bar / raw_open - 1.0) > 0.02:
        sc = raw_open / o_bar
        arr = arr.copy()
        arr[:, 1:5] *= sc
        arr[:, 6] *= sc
    return arr


def _resample_1m_to_5m(arr1: np.ndarray) -> np.ndarray:
    buckets = {}
    for row in arr1:
        hh = int(row[0])
        h, m = hh // 100, hh % 100
        b_hh = 935 if hh <= 930 else min(1500, (((h * 60 + m - 1) // 5 + 1) * 5) // 60 * 100 + (((h * 60 + m - 1) // 5 + 1) * 5) % 60)
        if 1131 <= b_hh <= 1259:
            b_hh = 1130
        if b_hh not in buckets:
            buckets[b_hh] = [b_hh, float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6])]
        else:
            bk = buckets[b_hh]
            bk[2] = max(bk[2], float(row[2]))
            bk[3] = min(bk[3], float(row[3]))
            bk[4] = float(row[4])
            bk[5] += float(row[5])
            bk[6] += float(row[6])
    return np.array([buckets[x] for x in sorted(buckets.keys())], dtype=np.float64)


def load_5m_for_pairs(
    needed_pairs: set[tuple[str, str]],
    raw_open_map: dict[tuple[str, str], float],
    max_dt: str = "2026-12-03",
    allow_baostock: bool = True,
) -> dict[tuple[str, str], np.ndarray]:
    """Load 5m bars from local parquets (+ QMT 1m resampled + Baostock backfill for missing)."""
    target = {p for p in needed_pairs if p[1] <= max_dt}
    b5m: dict[tuple[str, str], np.ndarray] = {}
    if not target:
        return b5m

    miss = set(target)
    miss_codes = {c for c, _ in miss}
    miss_dts = {d for _, d in miss}

    files = ([BS_CACHE] if BS_CACHE.exists() else []) + sorted(set(
        glob.glob(str(SIM / "data/*5m*.parquet"))
        + glob.glob(str(SIM / "backtests_astock/**/*5m*.parquet"), recursive=True)
        + glob.glob(str(SIM / "backtests_astock2/**/*5m*.parquet"), recursive=True)
    ))

    for fp in files:
        if not miss:
            break
        fp_p = Path(fp)
        if not fp_p.exists():
            continue
        try:
            cols = set(pq.ParquetFile(fp_p).schema_arrow.names)
        except Exception:
            continue
        cc = "c6" if "c6" in cols else ("code" if "code" in cols else None)
        dc = "date" if "date" in cols else ("dt" if "dt" in cols else None)
        hc = "hhmm_int" if "hhmm_int" in cols else ("hhmm" if "hhmm" in cols else None)
        if not (cc and dc and hc and {"open", "high", "low", "close"}.issubset(cols)):
            continue
        req = [cc, dc, hc, "open", "high", "low", "close"]
        if "volume" in cols:
            req.append("volume")
        if "amount" in cols:
            req.append("amount")
        df = pd.read_parquet(fp_p, columns=req)
        df["_c6"] = df[cc].astype(str).str[:6].str.zfill(6)
        df = df[df["_c6"].isin(miss_codes)].copy()
        if df.empty:
            continue
        df["_dt"] = df[dc].astype(str).str[:10]
        df = df[df["_dt"].isin(miss_dts) & (df["_dt"] <= max_dt)].copy()
        if df.empty:
            continue
        if df[hc].dtype == object:
            df["_hh"] = df[hc].astype(str).str.replace(":", "").str[:4].astype(int)
        else:
            df["_hh"] = df[hc].astype(int)
        if "volume" not in df.columns:
            df["volume"] = 0.0
        if "amount" not in df.columns:
            df["amount"] = 0.0
        df.sort_values(["_c6", "_dt", "_hh"], inplace=True)
        for (c6, dt), grp in df.groupby(["_c6", "_dt"], sort=False):
            k = (c6, dt)
            if k in miss:
                arr = grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                if len(arr) >= 4:
                    b5m[k] = _scale_bars(arr, raw_open_map.get(k))
                    miss.discard(k)

    # Also check QMT 1m archives for remaining 2025-12..2026-12 pairs
    if miss:
        for qf in (SIM / "data/qmt_1y_1m_bars_202512_202611.parquet", SIM / "data/qmt_daily_1m_archive.parquet"):
            if not qf.exists() or not miss:
                continue
            dq = pd.read_parquet(qf, columns=["c6", "dt", "hhmmss", "open", "high", "low", "close", "volume", "amount"])
            dq["_c6"] = dq["c6"].astype(str).str[:6].str.zfill(6)
            dq["_dt"] = dq["dt"].astype(str).str[:10]
            dq = dq[dq["_c6"].isin({c for c, _ in miss}) & dq["_dt"].isin({d for _, d in miss}) & (dq["_dt"] <= max_dt)].copy()
            if dq.empty:
                continue
            dq["_hh"] = (dq["hhmmss"].astype(int) // 100).astype(int)
            dq.sort_values(["_c6", "_dt", "_hh"], inplace=True)
            for (c6, dt), grp in dq.groupby(["_c6", "_dt"], sort=False):
                k = (c6, dt)
                if k in miss:
                    arr5 = _resample_1m_to_5m(grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64))
                    if len(arr5) >= 4:
                        b5m[k] = _scale_bars(arr5, raw_open_map.get(k))
                        miss.discard(k)

    if allow_baostock and miss:
        by_code = defaultdict(list)
        for c6, dt in sorted(miss):
            by_code[c6].append(dt)
        # Cluster dates within 20 calendar days per code to avoid huge multi-year downloads while minimizing calls
        clusters = []
        for c6, dts in sorted(by_code.items()):
            cur = [dts[0]]
            for d in dts[1:]:
                if (pd.Timestamp(d) - pd.Timestamp(cur[-1])).days <= 20:
                    cur.append(d)
                else:
                    clusters.append((c6, cur))
                    cur = [d]
            clusters.append((c6, cur))
        print(f"  [Baostock 5m] Fetching {len(miss)} pairs across {len(clusters)} clusters...", flush=True)
        bs_old = pd.read_parquet(BS_CACHE) if BS_CACHE.exists() else pd.DataFrame()
        new_rows = []
        bs.login()
        try:
            for idx_c, (c6, dts) in enumerate(clusters, 1):
                pref = "sh" if c6.startswith(("6", "9")) else "sz"
                rs = bs.query_history_k_data_plus(
                    f"{pref}.{c6}", "date,time,open,high,low,close,volume,amount",
                    start_date=dts[0], end_date=dts[-1], frequency="5", adjustflag="3",
                )
                dts_set = set(dts)
                while rs.error_code == "0" and rs.next():
                    row = rs.get_row_data()
                    dt_s = row[0]
                    if dt_s not in dts_set:
                        continue
                    hh = int(str(row[1])[8:12])
                    new_rows.append({
                        "c6": c6, "dt": dt_s, "hhmm": hh,
                        "open": float(row[2]), "high": float(row[3]),
                        "low": float(row[4]), "close": float(row[5]),
                        "volume": float(row[6] or 0.0), "amount": float(row[7] or 0.0),
                    })
                if idx_c % 50 == 0 or idx_c == len(clusters):
                    print(f"    [{idx_c}/{len(clusters)}] rows={len(new_rows)}", flush=True)
                    if new_rows:
                        df_new = pd.DataFrame(new_rows)
                        df_comb = pd.concat([bs_old, df_new], ignore_index=True).drop_duplicates(["c6", "dt", "hhmm"])
                        BS_CACHE.parent.mkdir(parents=True, exist_ok=True)
                        tmp_p = BS_CACHE.with_suffix(".parquet.tmp")
                        df_comb.to_parquet(tmp_p, index=False)
                        os.replace(tmp_p, BS_CACHE)
                        bs_old = df_comb
                        new_rows = []
        finally:
            bs.logout()
        if BS_CACHE.exists():
            df_bs = pd.read_parquet(BS_CACHE)
            df_bs = df_bs[df_bs["c6"].isin({c for c, _ in miss}) & df_bs["dt"].isin({d for _, d in miss}) & (df_bs["dt"] <= max_dt)].copy()
            for (c6, dt), grp in df_bs.sort_values(["c6", "dt", "hhmm"]).groupby(["c6", "dt"], sort=False):
                k = (c6, dt)
                arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                if len(arr) >= 4:
                    b5m[k] = _scale_bars(arr, raw_open_map.get(k))
                    miss.discard(k)
    return b5m
