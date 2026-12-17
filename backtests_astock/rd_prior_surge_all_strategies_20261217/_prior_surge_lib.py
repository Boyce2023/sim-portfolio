#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_prior_surge_lib.py — Causal daily OHLC/ZT loader, wave_start locator, abnormal space & prior-surge feature extractor."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
ADD_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}


def to_ticker(c6: str) -> str:
    c = str(c6).zfill(6)
    return f"{c}.SH" if c.startswith(("6", "9")) else f"{c}.SZ"


def load_index_context() -> tuple[list[str], dict[str, int], dict[str, np.ndarray]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    cal = sorted({str(d)[:10] for d in raw["sh000002"].keys()})
    d2i = {d: i for i, d in enumerate(cal)}
    imaps: dict[str, np.ndarray] = {}
    for p2, sym in BENCH_MAP.items():
        mp = raw[sym]
        arr = np.zeros(len(cal), dtype=np.float64)
        last_v = 0.0
        for i, d in enumerate(cal):
            v = mp.get(d)
            if v is not None and float(v) > 0:
                last_v = float(v)
            arr[i] = last_v
        imaps[p2] = arr
    return cal, d2i, imaps


def load_unified_stock_series(codes: set[str]) -> dict[str, dict[str, Any]]:
    """Load seamless 2017..2026-12-16 daily OHLC + ZT + qfq series for target codes only."""
    clean_codes = sorted({str(c).zfill(6) for c in codes if str(c).strip().isdigit()})
    tickers = [to_ticker(c) for c in clean_codes]

    sfc_cols = [
        "date", "code6", "mkt", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "is_zt", "is_dt", "is_yizi", "streak",
    ]
    sfc = pq.read_table(SFC_PQ, columns=sfc_cols, filters=[("code6", "in", clean_codes)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    ad_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"]
    min_dt = pd.Timestamp("2017-01-01")
    ad1 = pq.read_table(AD_PQ, columns=ad_cols, filters=[("ticker", "in", tickers), ("date", ">=", min_dt)]).to_pandas()
    ad2 = pq.read_table(ADD_PQ, columns=ad_cols, filters=[("ticker", "in", tickers), ("date", ">=", min_dt)]).to_pandas()
    ad = pd.concat([ad1, ad2], ignore_index=True)
    if not ad.empty:
        ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
        ad["code6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
        ad = ad.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    sfc_by = {c: g.reset_index(drop=True) for c, g in sfc.groupby("code6", sort=False)}
    ad_by = {c: g.reset_index(drop=True) for c, g in ad.groupby("code6", sort=False)} if not ad.empty else {}

    out: dict[str, dict[str, Any]] = {}
    for c6 in clean_codes:
        g_s = sfc_by.get(c6)
        if g_s is None or g_s.empty:
            continue
        first_sfc_dt = str(g_s["date"].iloc[0])
        g_a = ad_by.get(c6)
        if g_a is not None and not g_a.empty:
            ov = g_a[g_a["date"] == first_sfc_dt]
            scale = 1.0
            if not ov.empty:
                ac_a = float(ov["adj_close"].iloc[0])
                ac_s = float(g_s["adj_close"].iloc[0])
                if ac_a > 0 and ac_s > 0:
                    scale = ac_s / ac_a
            pre = g_a[g_a["date"] < first_sfc_dt].copy()
        else:
            pre = pd.DataFrame()
            scale = 1.0

        if not pre.empty:
            pre = pre.sort_values("date").reset_index(drop=True)
            ac_p = pre["adj_close"].to_numpy(float) * scale
            qf_p = pre["qfq_factor"].to_numpy(float)
            qf_p = np.where((qf_p > 0) & np.isfinite(qf_p), qf_p / scale, np.nan)
            op_p = pre["open"].to_numpy(float)
            hi_p = pre["high"].to_numpy(float)
            lo_p = pre["low"].to_numpy(float)
            cl_p = pre["close"].to_numpy(float)
            ao_p = np.where(qf_p > 0, op_p / qf_p, ac_p)
            ah_p = np.where(qf_p > 0, hi_p / qf_p, ac_p)
            al_p = np.where(qf_p > 0, lo_p / qf_p, ac_p)
            ret_p = np.zeros(len(pre), dtype=np.float64)
            for k in range(1, len(pre)):
                if ac_p[k - 1] > 0 and ac_p[k] > 0:
                    ret_p[k] = ac_p[k] / ac_p[k - 1] - 1.0
            is_20 = c6.startswith(("30", "68"))
            zt_thr = 0.195 if is_20 else 0.095
            iz_p = ret_p >= zt_thr
            stk_p = np.zeros(len(pre), dtype=np.int32)
            cur = 0
            for k in range(len(pre)):
                cur = cur + 1 if iz_p[k] else 0
                stk_p[k] = cur
            dts_p = pre["date"].tolist()
            ld_p = np.arange(1, len(pre) + 1, dtype=np.float64)
        else:
            dts_p = []
            ac_p = ao_p = ah_p = al_p = cl_p = ret_p = ld_p = np.array([], dtype=np.float64)
            iz_p = np.array([], dtype=bool)
            stk_p = np.array([], dtype=np.int32)

        qf_s = g_s["qfq_factor"].to_numpy(float)
        cl_s = g_s["close"].to_numpy(float)
        ac_s = g_s["adj_close"].to_numpy(float)
        ac_s = np.where((ac_s > 0) & np.isfinite(ac_s), ac_s, np.where(qf_s > 0, cl_s / qf_s, np.nan))
        ao_s = np.where(qf_s > 0, g_s["open"].to_numpy(float) / qf_s, ac_s)
        ah_s = np.where(qf_s > 0, g_s["high"].to_numpy(float) / qf_s, ac_s)
        al_s = np.where(qf_s > 0, g_s["low"].to_numpy(float) / qf_s, ac_s)
        ret_s = g_s["ret"].fillna(0.0).to_numpy(float)
        iz_s = g_s["is_zt"].fillna(False).to_numpy(bool)
        stk_s = g_s["streak"].fillna(0).to_numpy(np.int32)
        ld_s = g_s["listed_days"].fillna(100).to_numpy(np.float64)
        dts_s = g_s["date"].tolist()

        # Seamless streak stitch across 2021-01-04 boundary if needed
        if len(stk_p) > 0 and len(stk_s) > 0 and iz_s[0] and stk_p[-1] > 0:
            base_k = int(stk_p[-1])
            for j in range(len(stk_s)):
                if iz_s[j]:
                    stk_s[j] = base_k + j + 1
                else:
                    break

        dts = dts_p + dts_s
        out[c6] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "ac": np.concatenate([ac_p, ac_s]),
            "ao": np.concatenate([ao_p, ao_s]),
            "ah": np.concatenate([ah_p, ah_s]),
            "al": np.concatenate([al_p, al_s]),
            "cl": np.concatenate([cl_p, cl_s]),
            "ret": np.concatenate([ret_p, ret_s]),
            "is_zt": np.concatenate([iz_p, iz_s]),
            "streak": np.concatenate([stk_p, stk_s]),
            "ld": np.concatenate([ld_p, ld_s]),
        }
    return out
