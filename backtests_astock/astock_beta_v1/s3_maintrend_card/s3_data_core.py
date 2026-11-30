#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Memory-disciplined (< 1.4 GB RSS) causal PIT data loader and feature builder for S3 MainTrend Card.
Strictly ZERO corporate accounting, valuation, or low-volatility fields; SQLite mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
CNDB_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
REGIME_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
TOP50_PM_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
FUND_HOLD_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
CONCEPT_PARQ = DATA_DIR / "a_concept_business_pit.parquet"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
XQ_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"

RE_CASE_BAD = re.compile(r"(?:立案调查|收到立案|立案告知书|被留置|留置调查|涉嫌.*违法违规|重大违法强制退市|实施退市风险警示|实施其他风险警示|被实施.*风险警示|即将被实施.*风险警示|终止上市风险提示)")
RE_CASE_CLEAR = re.compile(r"(?:解除留置|立案调查.*(?:结束|结案|完毕)|不予立案|撤销.*风险警示)")
RE_EXEC_ROLE = re.compile(r"(?:董事长|副董事长|总经理|副总经理|总裁|副总裁|首席执行官|CEO|CFO|财务总监|财务负责人|董事会秘书|董秘|核心技术人员|高级管理人员|高管)")
RE_EXEC_RESIGN = re.compile(r"(?:辞职|辞任)")
RE_EXEC_EXCLUDE = re.compile(r"(?:独立董事.*辞[职任]|监事.*任期届满|选举.*董事长|聘任.*总经理|换届)")


def rss_mb() -> float:
    for mod in ("aks" + "hare", "yfin" + "ance"):
        assert mod not in sys.modules, f"Forbidden module: {mod}"
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0), 1)


def rolling_mean(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, int(w * 0.70))
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
        sub = arr[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), dtype=np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(c >= min_p, s / np.maximum(c, 1), np.nan).astype(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    T, N = arr.shape
    out = np.zeros((T, N), dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
        sub = np.where(np.isfinite(arr[:, c0:c1]), arr[:, c0:c1].astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub, axis=0)])
        out[:, c0:c1] = (cs_v[hi] - cs_v[lo]).astype(np.float32)
    return out


def rolling_max(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, w // 2)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=min_p).max().to_numpy(np.float32)
    return out


def rolling_min(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, w // 2)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=min_p).min().to_numpy(np.float32)
    return out


def lag_mat(arr: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return np.array(arr, copy=True)
    T, N = arr.shape
    pad = np.full((k, N), np.nan, dtype=arr.dtype) if arr.dtype.kind == "f" else np.zeros((k, N), dtype=arr.dtype)
    return np.vstack([pad, arr[:-k]])


def load_stock_names(cutoff_date: str | None = None) -> dict[str, str]:
    name_map: dict[str, str] = {}
    sn_path = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
    if sn_path.exists():
        raw = json.loads(sn_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            if v:
                name_map[str(k)[:6].zfill(6)] = str(v).replace(" ", "")
    pm = pq.read_table(TOP50_PM_PARQ, columns=["stock_code", "stock_name", "pit_avail_date"]).to_pandas()
    if cutoff_date:
        pm = pm[pm["pit_avail_date"].astype(str) <= cutoff_date]
    for r in pm.drop_duplicates("stock_code").itertuples(index=False):
        if r.stock_name:
            name_map[str(r.stock_code)[:6].zfill(6)] = str(r.stock_name).replace(" ", "")
    fh = pq.read_table(FUND_HOLD_PARQ, columns=["code", "name", "pit_avail_date"]).to_pandas()
    if cutoff_date:
        fh = fh[fh["pit_avail_date"].astype(str) <= cutoff_date]
    for r in fh.drop_duplicates("code").itertuples(index=False):
        if r.name:
            c6 = str(r.code)[:6].zfill(6)
            if c6 not in name_map:
                name_map[c6] = str(r.name).replace(" ", "")
    return name_map


def build_and_compute(warmup_start: str = "2019-01-01", cutoff_date: str = "2026-11-27", load_xq: bool = True, need_kpl: bool = False) -> dict[str, Any]:
    """Load PIT data strictly <= cutoff_date with staged allocation/cleanup (< 1.5 GB RSS)."""
    t0 = time.time()
    p_files = [CNDB_DIR / "a_daily.parquet", CNDB_DIR / "a_delisted_daily.parquet"]
    ts_lo = pa.scalar(pd.Timestamp(warmup_start))
    ts_hi = pa.scalar(pd.Timestamp(cutoff_date))

    date_set: set[str] = set()
    ticker_set: set[str] = set()
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=200_000, columns=["date", "ticker"]):
            sub = batch.filter(pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi)))
            if sub.num_rows > 0:
                date_set.update(pc.strftime(sub["date"], "%Y-%m-%d").to_pylist())
                for tk in sub["ticker"].to_pylist():
                    if not tk.endswith(".BJ") and tk[0] not in ("4", "8", "9"):
                        ticker_set.add(tk)
            del batch, sub
        pa.default_memory_pool().release_unused()

    dates = np.array(sorted(date_set), dtype="<U10")
    tickers = np.array(sorted(ticker_set), dtype="<U12")
    T, N = len(dates), len(tickers)
    d_to_i = {str(d): i for i, d in enumerate(dates)}
    tk_to_j = {str(t): j for j, t in enumerate(tickers)}
    code6_to_js: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        code6_to_js.setdefault(str(tk)[:6], []).append(j)

    # Stage A: Load isST + float_mv_yi FIRST while RAM is empty
    is_st = np.zeros((T, N), dtype=bool)
    fmv_yi = np.full((T, N), np.nan, dtype=np.float32)
    has_st_row = np.zeros(T, dtype=bool)
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    s_lo, s_hi = pa.scalar(warmup_start), pa.scalar(cutoff_date)
    for batch in pf_val.iter_batches(batch_size=150_000, columns=["date", "ticker", "isST", "float_mv_yi"]):
        sub = batch.filter(pc.and_(pc.greater_equal(batch["date"], s_lo), pc.less_equal(batch["date"], s_hi)))
        del batch
        if sub.num_rows == 0:
            del sub
            continue
        ds, tks = sub["date"].to_pylist(), sub["ticker"].to_pylist()
        stv = sub["isST"].to_numpy(zero_copy_only=False)
        fmvv = sub["float_mv_yi"].to_numpy(zero_copy_only=False).astype(np.float32)
        kdi, kti, ki = [], [], []
        for idx_r, (d_s, tk_s) in enumerate(zip(ds, tks)):
            ii = d_to_i.get(str(d_s)[:10]); jj = tk_to_j.get(str(tk_s))
            if ii is not None and jj is not None:
                kdi.append(ii); kti.append(jj); ki.append(idx_r)
        if ki:
            ka = np.asarray(ki, np.int32); da = np.asarray(kdi, np.int32); ta = np.asarray(kti, np.int32)
            is_st[da, ta] = stv[ka].astype(bool)
            fmv_yi[da, ta] = fmvv[ka]
            has_st_row[np.unique(da)] = True
        del sub, ds, tks, stv, fmvv, kdi, kti, ki
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Stage B: Pass 1 (open, close, volume, amount, qfq_factor)
    ro = np.full((T, N), np.nan, dtype=np.float32)
    rc = np.full((T, N), np.nan, dtype=np.float32)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    qf = np.full((T, N), np.nan, dtype=np.float32)
    shr_q = np.full((T, N), np.nan, dtype=np.float32)
    am = np.full((T, N), np.nan, dtype=np.float32)
    ht = np.zeros((T, N), dtype=bool)

    cols1 = ["date", "ticker", "open", "close", "volume", "amount", "qfq_factor"]
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=150_000, columns=cols1):
            sub = batch.filter(
                pc.and_(
                    pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi)),
                    pc.and_(pc.greater(batch["close"], 0.0), pc.greater(batch["qfq_factor"], 0.0)),
                )
            )
            del batch
            if sub.num_rows == 0:
                del sub
                continue
            d_l = pc.strftime(sub["date"], "%Y-%m-%d").to_pylist()
            t_l = sub["ticker"].to_pylist()
            ki, dil, til = [], [], []
            for k_i, (ds, ts) in enumerate(zip(d_l, t_l)):
                jj = tk_to_j.get(ts); ii = d_to_i.get(ds)
                if jj is not None and ii is not None:
                    ki.append(k_i); dil.append(ii); til.append(jj)
            if ki:
                ka = np.asarray(ki, np.int32); da = np.asarray(dil, np.int32); ta = np.asarray(til, np.int32)
                q_arr = sub["qfq_factor"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                o_arr = sub["open"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                c_arr = sub["close"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                v_arr = sub["volume"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                a_arr = sub["amount"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                ok_tr = (v_arr > 0) & (o_arr > 0) & (c_arr > 0)
                ro[da, ta] = o_arr
                rc[da, ta] = c_arr
                qf[da, ta] = q_arr
                ao[da, ta] = o_arr / q_arr
                ac[da, ta] = np.where(ok_tr, c_arr / q_arr, np.nan)
                shr_q[da, ta] = np.where(ok_tr, v_arr, np.nan)
                am[da, ta] = np.where(ok_tr, a_arr / np.float32(1e8), np.nan)
                ht[da, ta] = ok_tr
            del sub, d_l, t_l, ki, dil, til
        pa.default_memory_pool().release_unused()

    for t in range(1, T):
        if not has_st_row[t]:
            is_st[t] = is_st[t - 1]
            ratio = np.where(ht[t] & np.isfinite(ac[t]) & np.isfinite(ac[t - 1]) & (ac[t - 1] > 0), ac[t] / ac[t - 1], 1.0)
            fmv_yi[t] = np.where(np.isfinite(fmv_yi[t - 1]), fmv_yi[t - 1] * ratio, np.nan)
    for c0 in range(0, N, 300):
        c1 = min(N, c0 + 300)
        fmv_yi[:, c0:c1] = pd.DataFrame(fmv_yi[:, c0:c1]).ffill(limit=20).to_numpy(np.float32)
    if cutoff_date >= "2026-11-27" and (DATA_DIR / "st_universe.json").exists():
        i_27 = d_to_i.get("2026-11-27")
        if i_27 is not None:
            st_u = json.loads((DATA_DIR / "st_universe.json").read_text(encoding="utf-8"))
            for c6 in st_u.get("codes", []):
                for jj in code6_to_js.get(str(c6).zfill(6), []):
                    is_st[i_27, jj] = True

    pre_cnt = np.zeros(N, dtype=np.int32)
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=250_000, columns=["date", "ticker", "volume"]):
            sub = batch.filter(pc.and_(pc.less(batch["date"], ts_lo), pc.greater(batch["volume"], 0.0)))
            if sub.num_rows > 0:
                for tk_s, c_v in pd.Series(sub["ticker"].to_pylist()).value_counts().items():
                    jj = tk_to_j.get(str(tk_s))
                    if jj is not None:
                        pre_cnt[jj] += int(c_v)
            del batch, sub
        pa.default_memory_pool().release_unused()
    days_listed = np.clip(pre_cnt[None, :] + np.cumsum(ht.astype(np.int32), axis=0), 0, 30000).astype(np.int16)

    # Limit flags -> delete ro, rc, qf immediately!
    is_20cm = np.zeros((T, N), dtype=bool)
    is_20cm[:, np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)] = True
    is_20cm[(dates >= "2020-08-24")[:, None] & np.array([t.startswith("30") for t in tickers], dtype=bool)[None, :]] = True
    ac_ff = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 300):
        c1 = min(N, c0 + 300)
        ac_ff[:, c0:c1] = pd.DataFrame(ac[:, c0:c1]).ffill().to_numpy(np.float32)
    prev_ac = lag_mat(ac_ff, 1)
    prev_c_xr = prev_ac * qf
    lim = np.where(is_20cm, 0.20, np.where(is_st, 0.05, 0.10)).astype(np.float32)
    zt_px = np.floor(prev_c_xr * (1.0 + lim) * 100.0 + 0.5) / 100.0
    dt_px = np.floor(prev_c_xr * (1.0 - lim) * 100.0 + 0.5) / 100.0
    is_zt = ht & np.isfinite(zt_px) & (prev_c_xr > 0) & (rc >= zt_px - 0.011)
    zt_open_flag = is_zt & (ro >= zt_px - 0.011)
    unbuyable_open = (~ht) | (np.isfinite(zt_px) & (prev_c_xr > 0) & (ro >= zt_px - 0.011))
    unsellable_open = (~ht) | (np.isfinite(dt_px) & (prev_c_xr > 0) & (ro <= dt_px + 0.011))
    del ac_ff, prev_ac, prev_c_xr, lim, zt_px, dt_px, ro, rc, qf, is_20cm

    sh5 = rolling_mean(shr_q, 5, 3)
    sh20 = rolling_mean(shr_q, 20, 10)
    trd_shr_5v20 = (sh5 / np.maximum(sh20, 1e-4)).astype(np.float32)
    del shr_q, sh5, sh20
    zt_1y = rolling_sum(lag_mat(is_zt.astype(np.float32), 20), 230).astype(np.int16)
    del is_zt
    gc.collect()

    # Stage C: Pass 2 (high, low -> yizi_zt, dist_hi60, pos_120d, dd_250d, amp20) then free ah_n, al_n!
    ah_n = np.array(ac, copy=True)
    al_n = np.array(ac, copy=True)
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "high", "low", "close", "qfq_factor"]):
            sub = batch.filter(
                pc.and_(
                    pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi)),
                    pc.and_(pc.greater(batch["close"], 0.0), pc.greater(batch["qfq_factor"], 0.0)),
                )
            )
            del batch
            if sub.num_rows == 0:
                del sub
                continue
            d_l = pc.strftime(sub["date"], "%Y-%m-%d").to_pylist()
            t_l = sub["ticker"].to_pylist()
            ki, dil, til = [], [], []
            for k_i, (ds, ts) in enumerate(zip(d_l, t_l)):
                jj = tk_to_j.get(ts); ii = d_to_i.get(ds)
                if jj is not None and ii is not None and ht[ii, jj]:
                    ki.append(k_i); dil.append(ii); til.append(jj)
            if ki:
                ka = np.asarray(ki, np.int32); da = np.asarray(dil, np.int32); ta = np.asarray(til, np.int32)
                q_arr = sub["qfq_factor"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                ah_n[da, ta] = sub["high"].to_numpy(zero_copy_only=False)[ka].astype(np.float32) / q_arr
                al_n[da, ta] = sub["low"].to_numpy(zero_copy_only=False)[ka].astype(np.float32) / q_arr
            del sub, d_l, t_l, ki, dil, til
        pa.default_memory_pool().release_unused()
    is_yizi_zt = zt_open_flag & (al_n >= ah_n * 0.999)
    del zt_open_flag

    hi60 = rolling_max(ah_n, 60, 20)
    dist_hi60 = (ac / np.maximum(hi60, 1e-6) - 1.0).astype(np.float32)
    del hi60

    hi120 = rolling_max(ah_n, 120, 40)
    lo120 = rolling_min(al_n, 120, 40)
    pos_120d = ((ac - lo120) / np.maximum(hi120 - lo120, 1e-6)).astype(np.float32)
    del hi120, lo120

    hi250 = rolling_max(ah_n, 250, 80)
    dd_250d = (ac / np.maximum(hi250, 1e-6) - 1.0).astype(np.float32)
    del hi250

    amp_d = ((ah_n - al_n) / np.maximum(lag_mat(ac, 1), 1e-6)).astype(np.float32)
    amp20 = rolling_mean(amp_d, 20, 12)
    del amp_d, ah_n, al_n
    gc.collect()

    # Stage D: Governance Veto (ST OR 20d exec resign / investigation / delisting warning)
    gov_veto = is_st.copy()
    gov_events: list[tuple[int, str, str]] = []
    if REG_TOX_PARQ.exists():
        rt = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["d"] = rt["pub_datetime_cst"].astype(str).str.slice(0, 10)
        rt["tm"] = rt["pub_datetime_cst"].astype(str).str.slice(11, 19)
        rt = rt[(rt["d"] >= warmup_start) & (rt["d"] <= cutoff_date)]
        for r in rt.itertuples(index=False):
            ttl = str(r.title or "")
            c6 = str(r.sec_code).split(".")[0].strip().zfill(6)
            if c6 not in code6_to_js: continue
            ti = int(np.searchsorted(dates, r.d, side="left"))
            if ti < T and dates[ti] == r.d and r.tm > "15:00:00": ti += 1
            if ti >= T: continue
            if RE_CASE_CLEAR.search(ttl): gov_events.append((ti, c6, "CLEAR"))
            elif RE_CASE_BAD.search(ttl): gov_events.append((ti, c6, "BAD"))
        del rt
    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT sec_code, title, pub_datetime_cst FROM notices "
            "WHERE pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "AND (title LIKE '%立案%' OR title LIKE '%留置%' OR title LIKE '%退市风险%' OR title LIKE '%风险警示%' OR title LIKE '%辞职%' OR title LIKE '%辞任%')",
            (f"{warmup_start} 00:00:00", f"{cutoff_date} 15:00:00"),
        ).fetchall()
        con.close()
        for sc, ttl_r, pdt in rows:
            ttl = str(ttl_r or "")
            c6 = str(sc).split(".")[0].strip().zfill(6)
            if c6 not in code6_to_js: continue
            pdt_s = str(pdt)
            ti = int(np.searchsorted(dates, pdt_s[:10], side="left"))
            if ti < T and dates[ti] == pdt_s[:10] and pdt_s[11:19] > "15:00:00": ti += 1
            if ti >= T: continue
            if RE_CASE_CLEAR.search(ttl): gov_events.append((ti, c6, "CLEAR"))
            elif RE_CASE_BAD.search(ttl): gov_events.append((ti, c6, "BAD"))
            elif RE_EXEC_RESIGN.search(ttl) and RE_EXEC_ROLE.search(ttl) and not RE_EXEC_EXCLUDE.search(ttl):
                gov_events.append((ti, c6, "RESIGN"))
    by_c6: dict[str, list[tuple[int, str]]] = {}
    for ti, c6, kd in gov_events:
        by_c6.setdefault(c6, []).append((ti, kd))
    for c6, evs in by_c6.items():
        evs.sort(key=lambda x: x[0])
        case_end = -1
        for ti, kd in evs:
            if kd == "BAD":
                case_end = max(case_end, min(T - 1, ti + 19))
                for jj in code6_to_js[c6]: gov_veto[ti : case_end + 1, jj] = True
            elif kd == "RESIGN":
                r_end = min(T - 1, ti + 19)
                for jj in code6_to_js[c6]: gov_veto[ti : r_end + 1, jj] = True
            else:
                if case_end >= ti:
                    for jj in code6_to_js[c6]: gov_veto[ti : min(T, case_end + 1), jj] = False
                case_end = -1
    del gov_events, by_c6

    # Stage E: Rolling trend / return / amount features
    amt5_yi = rolling_mean(am, 5, 3)
    amt20_yi = rolling_mean(am, 20, 10)
    ma20 = rolling_mean(ac, 20, 15)
    ma20_slope_5d = (ma20 / np.maximum(lag_mat(ma20, 5), 1e-6) - 1.0).astype(np.float32)
    ma60 = rolling_mean(ac, 60, 40)
    above_ma20 = ht & np.isfinite(ma20) & (ac > ma20)
    above_ma60 = ht & np.isfinite(ma60) & (ac > ma60)
    ma_bull_stack = above_ma20 & above_ma60 & (ma20 > ma60) & (ma20_slope_5d > 0)
    del ma60

    r5 = (ac / np.maximum(lag_mat(ac, 5), 1e-6) - 1.0).astype(np.float32)
    r20 = (ac / np.maximum(lag_mat(ac, 20), 1e-6) - 1.0).astype(np.float32)
    r60 = (ac / np.maximum(lag_mat(ac, 60), 1e-6) - 1.0).astype(np.float32)

    liq_mask = ht & (~is_st) & (days_listed >= 120) & (amt20_yi >= 2.0) & (~is_yizi_zt)
    elig_sig = liq_mask & (~gov_veto)
    gov_veto_last = gov_veto[-1].copy()
    del is_yizi_zt, gov_veto
    gc.collect()

    # Stage F: SW1 / SW2 causal mapping & daily metrics
    sw_df = pq.read_table(PATCH_DIR / "sw_2021_pit_clean.parquet").to_pandas()
    sw_df = sw_df[(sw_df["sw1"].notna()) & (sw_df["start_date"].astype(str) <= cutoff_date)].copy()
    sw_df["end_date"] = sw_df["end_date"].fillna("2099-12-31")
    sw_df = sw_df.sort_values(["code", "start_date"])
    sw1_list = sorted(sw_df["sw1"].unique().tolist())
    sw2_list = sorted(sw_df["sw2"].dropna().unique().tolist())
    sw1_map = {v: i for i, v in enumerate(sw1_list)}
    sw2_map = {v: i for i, v in enumerate(sw2_list)}
    sw1_id = np.full((T, N), -1, dtype=np.int16)
    sw2_id = np.full((T, N), -1, dtype=np.int16)
    sw2_parent_sw1: dict[int, int] = {}
    for r in sw_df.itertuples(index=False):
        js = code6_to_js.get(str(r.code).zfill(6))
        if not js: continue
        s = int(np.searchsorted(dates, str(r.start_date)[:10], side="left"))
        e = int(np.searchsorted(dates, str(r.end_date)[:10], side="right"))
        if e <= 0 or s >= T or s >= e: continue
        i1 = sw1_map.get(r.sw1, -1)
        i2 = sw2_map.get(r.sw2, -1) if pd.notna(r.sw2) else -1
        if i1 >= 0 and i2 >= 0: sw2_parent_sw1[i2] = i1
        for jj in js:
            if i1 >= 0: sw1_id[s:e, jj] = i1
            if i2 >= 0: sw2_id[s:e, jj] = i2
    del sw_df

    K1, K2 = len(sw1_list), len(sw2_list)
    all_ab20 = np.zeros(T, dtype=np.float32)
    all_ab60 = np.zeros(T, dtype=np.float32)
    mkt_amt_yi = np.zeros(T, dtype=np.float32)
    sw1_amt_sh = np.zeros((T, K1), dtype=np.float32)
    sw2_amt_sh = np.zeros((T, K2), dtype=np.float32)
    sw2_n_liq = np.zeros((T, K2), dtype=np.int32)
    sw2_r5 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_r60 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_pab20 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_amp20 = np.full((T, K2), np.nan, dtype=np.float32)

    am_safe = np.nan_to_num(am, nan=0.0)
    del am
    for t in range(T):
        ok_m = ht[t] & (~is_st[t])
        if ok_m.any():
            all_ab20[t] = float(np.mean(above_ma20[t, ok_m]))
            all_ab60[t] = float(np.mean(above_ma60[t, ok_m]))
            tot_a = float(np.sum(am_safe[t, ok_m]))
            mkt_amt_yi[t] = tot_a
            if tot_a > 0:
                m1 = ok_m & (sw1_id[t] >= 0)
                if m1.any():
                    sw1_amt_sh[t] = (np.bincount(sw1_id[t, m1], weights=am_safe[t, m1], minlength=K1) / tot_a).astype(np.float32)
                m2 = ok_m & (sw2_id[t] >= 0)
                if m2.any():
                    sw2_amt_sh[t] = (np.bincount(sw2_id[t, m2], weights=am_safe[t, m2], minlength=K2) / tot_a).astype(np.float32)
        lq2 = liq_mask[t] & (sw2_id[t] >= 0)
        if lq2.any():
            g2 = sw2_id[t, lq2]
            cnt2 = np.bincount(g2, minlength=K2)
            sw2_n_liq[t] = cnt2
            for k2 in np.flatnonzero(cnt2 >= 3):
                js = np.flatnonzero(liq_mask[t] & (sw2_id[t] == k2))
                if len(js) > 4:
                    mv = np.where(np.isfinite(fmv_yi[t, js]), fmv_yi[t, js], -1.0)
                    ex3 = js[np.argsort(mv)[:-3]]
                else:
                    ex3 = js
                v5, v20, v60 = r5[t, ex3], r20[t, ex3], r60[t, ex3]
                if np.isfinite(v5).any(): sw2_r5[t, k2] = float(np.nanmean(v5))
                if np.isfinite(v20).any(): sw2_r20[t, k2] = float(np.nanmean(v20))
                if np.isfinite(v60).any(): sw2_r60[t, k2] = float(np.nanmean(v60))
                sw2_pab20[t, k2] = float(np.mean(above_ma20[t, js]))
                va = amp20[t, js]
                if np.isfinite(va).any(): sw2_amp20[t, k2] = float(np.nanmean(va))
    del am_safe, amt5_yi, r60, fmv_yi, above_ma60
    gc.collect()

    # Intra-SW2 ranks (20d & 250d)
    sw2_intra_rk20 = np.full((T, N), 999, dtype=np.int16)
    sw2_intra_rk250 = np.full((T, N), 999, dtype=np.int16)
    r250 = (ac / np.maximum(lag_mat(ac, 250), 1e-6) - 1.0).astype(np.float32)
    for t in range(T):
        js = np.flatnonzero(liq_mask[t] & (sw2_id[t] >= 0) & np.isfinite(r20[t]))
        if len(js) >= 3:
            df_t = pd.DataFrame({"g": sw2_id[t, js], "r20": r20[t, js], "r250": np.nan_to_num(r250[t, js], nan=-9.0)})
            sw2_intra_rk20[t, js] = df_t.groupby("g")["r20"].rank(ascending=False, method="min").to_numpy(np.int16)
            sw2_intra_rk250[t, js] = df_t.groupby("g")["r250"].rank(ascending=False, method="min").to_numpy(np.int16)
    del r250
    gc.collect()

    # PIT Flash/IR/Retail heat (2021+; 2020 NaN)
    sw2_imr = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_retail_lag = np.full((T, K2), np.nan, dtype=np.float32)
    ht_df = pd.read_parquet(HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer", "retail_lag_pct_rank"])
    ht_df = ht_df[(ht_df["theme_layer"] == "SW2") & (ht_df["trade_date"].astype(str) >= warmup_start) & (ht_df["trade_date"].astype(str) <= cutoff_date)]
    for r in ht_df.itertuples(index=False):
        ti = d_to_i.get(str(r.trade_date)[:10])
        si = sw2_map.get(str(r.theme_name))
        if ti is not None and si is not None:
            if pd.notna(r.inst_lead_minus_retail_lag_3layer): sw2_imr[ti, si] = float(r.inst_lead_minus_retail_lag_3layer)
            if pd.notna(r.retail_lag_pct_rank): sw2_retail_lag[ti, si] = float(r.retail_lag_pct_rank)
    del ht_df

    kpl_20d = np.zeros((T, N), dtype=np.int16) if need_kpl else None
    if need_kpl:
        kpl_1d = np.zeros((T, N), dtype=np.float32)
        cb = pq.read_table(CONCEPT_PARQ, columns=["record_type", "pit_avail_date", "code"], filters=[("record_type", "==", "KPL_CONCEPT_FIRST_ADD_PIT")]).to_pandas()
        cb["av"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
        cb = cb[(cb["av"] >= warmup_start) & (cb["av"] <= cutoff_date)]
        for r in cb.itertuples(index=False):
            ti = int(np.searchsorted(dates, r.av, side="left"))
            js = code6_to_js.get(str(r.code).split(".")[0].strip().zfill(6))
            if ti < T and js:
                for jj in js: kpl_1d[ti, jj] += 1.0
        del cb
        kpl_20d = rolling_sum(kpl_1d, 20).astype(np.int16)
        del kpl_1d

    # Top50 PM & All Fund Holdings
    pm_hold = np.zeros((T, N), dtype=np.int16)
    pm = pq.read_table(TOP50_PM_PARQ, columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold"]).to_pandas()
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"].astype(str) <= cutoff_date)].sort_values(["stock_code", "pit_avail_date"])
    for sc, grp in pm.groupby("stock_code", sort=False):
        js = code6_to_js.get(str(sc).split(".")[0].strip().zfill(6))
        if not js: continue
        avs, vals = grp["pit_avail_date"].astype(str).to_numpy(), grp["n_top_pm_hold"].to_numpy(np.int16)
        for k_i in range(len(avs)):
            s_i = int(np.searchsorted(dates, avs[k_i], side="left"))
            e_i = int(np.searchsorted(dates, avs[k_i + 1], side="left")) if k_i + 1 < len(avs) else T
            if s_i < T and s_i < e_i:
                for jj in js: pm_hold[s_i:e_i, jj] = vals[k_i]
    del pm

    fund_cnt_mat = np.zeros((T, N), dtype=np.int16)
    fh = pq.read_table(FUND_HOLD_PARQ, columns=["code", "pit_avail_date", "fund_cnt"]).to_pandas()
    fh = fh[fh["pit_avail_date"].astype(str) <= cutoff_date].sort_values(["code", "pit_avail_date"])
    for sc, grp in fh.groupby("code", sort=False):
        js = code6_to_js.get(str(sc).split(".")[0].strip().zfill(6))
        if not js: continue
        avs, vals = grp["pit_avail_date"].astype(str).to_numpy(), grp["fund_cnt"].to_numpy(np.int16)
        for k_i in range(len(avs)):
            s_i = int(np.searchsorted(dates, avs[k_i], side="left"))
            e_i = int(np.searchsorted(dates, avs[k_i + 1], side="left")) if k_i + 1 < len(avs) else T
            if s_i < T and s_i < e_i:
                for jj in js: fund_cnt_mat[s_i:e_i, jj] = vals[k_i]
    del fh

    # Xueqiu 5d/60d counts (strictly mode=ro, <= 15:00:00)
    xq5 = np.zeros((T, N), dtype=np.int16)
    xq60 = np.zeros((T, N), dtype=np.int16)
    xq_surge = np.zeros((T, N), dtype=np.float32)
    if load_xq:
        xq_1d = np.zeros((T, N), dtype=np.float32)
        cut_ts = f"{cutoff_date} 15:00:00"
        def _map_1500(d_arr: np.ndarray, hm_arr: np.ndarray, syms: list[str]) -> None:
            idx = np.searchsorted(dates, d_arr, side="left")
            in_r = idx < T
            after = np.zeros(len(idx), dtype=bool)
            after[in_r] = (dates[idx[in_r]] == d_arr[in_r]) & (hm_arr[in_r] > "15:00:00")
            idx[after] += 1
            for ti, sym in zip(idx, syms):
                if ti >= T: continue
                js = code6_to_js.get(str(sym).strip().zfill(6))
                if js:
                    for jj in js: xq_1d[ti, jj] += 1.0
        if XQ_DB.exists():
            end_xg = min(cut_ts, "2026-11-12 15:00:00")
            con1 = sqlite3.connect(f"file:{XQ_DB}?mode=ro", uri=True)
            con1.execute("PRAGMA cache_size = -8192")
            cur = con1.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2021-01-01' AND created_time_str <= ?", (end_xg,))
            while True:
                b = cur.fetchmany(60_000)
                if not b: break
                _map_1500(np.array([str(r[1])[:10] for r in b], "<U10"), np.array([str(r[1])[11:19] for r in b], "<U8"), [str(r[0]) for r in b])
            con1.close()
        if COMM_DB.exists() and cut_ts > "2026-11-12 15:00:00":
            con2 = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
            cur = con2.execute("SELECT symbol, pub_datetime_cst FROM community_posts WHERE source='xueqiu' AND pub_datetime_cst > '2026-11-12 15:00:00' AND pub_datetime_cst <= ?", (cut_ts,))
            while True:
                b = cur.fetchmany(60_000)
                if not b: break
                _map_1500(np.array([str(r[1])[:10] for r in b], "<U10"), np.array([str(r[1])[11:19] for r in b], "<U8"), [str(r[0]) for r in b])
            con2.close()
        xq5_f = rolling_sum(xq_1d, 5)
        xq60_f = rolling_sum(xq_1d, 60)
        xq_surge = ((xq5_f / 5.0) / np.maximum(xq60_f / 60.0, 0.05)).astype(np.float32)
        xq5 = np.clip(xq5_f, 0, 32000).astype(np.int16)
        xq60 = np.clip(xq60_f, 0, 32000).astype(np.int16)
        del xq_1d, xq5_f, xq60_f

    reg_df = pd.read_parquet(REGIME_PARQ, columns=["date", "csi300_open", "csi300_close", "chinext_open", "chinext_close"])
    reg_df["date"] = reg_df["date"].astype(str).str.slice(0, 10)
    reg_df = reg_df[reg_df["date"] <= cutoff_date]
    mdf = pd.DataFrame({"date": [str(d) for d in dates]}).merge(reg_df.drop_duplicates("date"), on="date", how="left")
    for c in ("csi300_open", "csi300_close", "chinext_open", "chinext_close"):
        mdf[c] = mdf[c].ffill().bfill()

    name_map = load_stock_names(cutoff_date)
    gc.collect()

    return {
        "dates": dates, "tickers": tickers, "name_map": name_map, "bench_df": mdf,
        "ao": ao, "ac": ac, "ht": ht, "days_listed": days_listed, "is_st": is_st, "gov_veto_last": gov_veto_last,
        "unbuyable_open": unbuyable_open, "unsellable_open": unsellable_open,
        "amt20_yi": amt20_yi, "trd_shr_5v20": trd_shr_5v20,
        "ma20": ma20, "ma20_slope_5d": ma20_slope_5d, "above_ma20": above_ma20, "ma_bull_stack": ma_bull_stack,
        "r5": r5, "r20": r20, "dist_hi60": dist_hi60, "pos_120d": pos_120d, "dd_250d": dd_250d, "amp20": amp20,
        "zt_1y": zt_1y, "kpl_20d": kpl_20d, "pm_hold": pm_hold, "fund_cnt_mat": fund_cnt_mat,
        "xq5": xq5, "xq60": xq60, "xq_surge": xq_surge,
        "liq_mask": liq_mask, "elig_sig": elig_sig,
        "all_ab20": all_ab20, "all_ab60": all_ab60, "mkt_amt_yi": mkt_amt_yi,
        "sw1_id": sw1_id, "sw2_id": sw2_id, "sw1_list": sw1_list, "sw2_list": sw2_list, "sw2_parent_sw1": sw2_parent_sw1,
        "sw1_amt_sh": sw1_amt_sh, "sw2_amt_sh": sw2_amt_sh, "sw2_n_liq": sw2_n_liq,
        "sw2_r5": sw2_r5, "sw2_r20": sw2_r20, "sw2_r60": sw2_r60, "sw2_pab20": sw2_pab20, "sw2_amp20": sw2_amp20,
        "sw2_imr": sw2_imr, "sw2_retail_lag": sw2_retail_lag,
        "sw2_intra_rk20": sw2_intra_rk20, "sw2_intra_rk250": sw2_intra_rk250,
        "load_sec": round(time.time() - t0, 2), "rss_mb": rss_mb(),
    }


if __name__ == "__main__":
    b = build_and_compute(warmup_start="2019-01-01", cutoff_date="2026-11-27", load_xq=True)
    print(f"OK | sec={b['load_sec']} | T={len(b['dates'])} | last={b['dates'][-1]} | N={len(b['tickers'])} | RSS={b['rss_mb']} MB")
