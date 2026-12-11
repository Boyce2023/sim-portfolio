#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m_pit_hub.py — Strictly PIT (T,N) feature matrices (SFC + SW2 Table2 + CNINFO ?mode=ro)."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest"
CACHE_DIR = OUT_DIR / "_cache"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
MAINLINE_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"
THEME_PQ = DATA_DIR / "local_stock_theme_master.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"

FORBIDDEN_SUBSTRS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq", "fwd_")
TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")


def _to_days(vals: Any) -> np.ndarray:
    s = pd.to_datetime(pd.Series(vals).astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    return np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000).astype(np.int32)


def _rank_row_pct(mat: np.ndarray, valid: np.ndarray) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        js = np.flatnonzero(valid[t] & np.isfinite(mat[t]))
        if len(js) >= 10:
            out[t, js] = (rankdata(mat[t, js], method="average") / float(len(js))).astype(np.float32)
    return out


def build_pit_mats(px: dict[str, Any], cutoff: str = "2026-12-10", use_cache: bool = True) -> dict[str, Any]:
    """Build or load strictly PIT (T,N) chip, fund, safety, market, and SW2 matrices (<= cutoff)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = cutoff.replace("-", "")
    cache_p = CACHE_DIR / f"m_pit_mats_{tag}.npz"
    if use_cache and cache_p.exists():
        return load_pit_mats(cutoff)

    T, N = int(px["T"]), int(px["N"])
    d2i, c2j = px["d2i"], px["c2m"]
    sf_cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "amt_yi", "turn_pct", "lock_top10_pct",
        "real_free_mcap_yi", "float_mv_yi", "streak", "lhb_inst_net_yi", "lhb_lasa_buy_pct",
        "reg_risk_10d", "zdjk_active", "tox_90d", "fund_cnt_strict_pit", "ret",
    ]
    assert not [c for c in sf_cols if any(k in c.lower() for k in FORBIDDEN_SUBSTRS)]

    listed_days = np.zeros((T, N), dtype=np.float32)
    rfm_yi = np.full((T, N), np.nan, dtype=np.float32)
    real_turn = np.zeros((T, N), dtype=np.float32)
    fc_strict = np.full((T, N), np.nan, dtype=np.float32)
    streak_sfc = np.zeros((T, N), dtype=np.float32)
    lhb_inst = np.zeros((T, N), dtype=np.float32)
    lhb_lasa = np.zeros((T, N), dtype=np.float32)
    safe_hyg = np.zeros((T, N), dtype=bool)
    ret_sfc = np.zeros((T, N), dtype=np.float32)
    active_sfc = np.zeros((T, N), dtype=bool)

    pf = pq.ParquetFile(STOCK_PQ)
    for rg_i in range(pf.num_row_groups):
        b = pf.read_row_group(rg_i, columns=sf_cols, use_threads=False).to_pandas()
        b["ds"] = b["date"].astype(str).str[:10]
        b = b[(b["ds"] >= "2021-01-04") & (b["ds"] <= cutoff) & b["mkt"].isin(["SH10", "SZ10", "20cm"])]
        if b.empty:
            continue
        ti = b["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            continue
        b = b.loc[ok]
        ti, jj = ti[ok], jj[ok]

        ld = pd.to_numeric(b["listed_days"], errors="coerce").fillna(0).to_numpy(np.float32)
        am = pd.to_numeric(b["amt_yi"], errors="coerce").fillna(0).to_numpy(np.float32)
        is_st_b = b["is_st"].fillna(True).to_numpy(bool)
        rf = pd.to_numeric(b["real_free_mcap_yi"], errors="coerce").to_numpy(np.float32)
        fm = pd.to_numeric(b["float_mv_yi"], errors="coerce").to_numpy(np.float32)
        rf_u = np.where(np.isfinite(rf) & (rf >= 1.0), rf, fm)
        lp = np.clip(pd.to_numeric(b["lock_top10_pct"], errors="coerce").fillna(0).to_numpy(np.float32), 0.0, 92.0)
        rt = (pd.to_numeric(b["turn_pct"], errors="coerce").fillna(0).to_numpy(np.float32) / np.maximum(0.08, 1.0 - lp / 100.0)).astype(np.float32)

        listed_days[ti, jj] = ld
        rfm_yi[ti, jj] = rf_u
        real_turn[ti, jj] = rt
        fc_strict[ti, jj] = pd.to_numeric(b["fund_cnt_strict_pit"], errors="coerce").to_numpy(np.float32)
        streak_sfc[ti, jj] = pd.to_numeric(b["streak"], errors="coerce").fillna(0).to_numpy(np.float32)
        lhb_inst[ti, jj] = pd.to_numeric(b["lhb_inst_net_yi"], errors="coerce").fillna(0).to_numpy(np.float32)
        lhb_lasa[ti, jj] = pd.to_numeric(b["lhb_lasa_buy_pct"], errors="coerce").fillna(0).to_numpy(np.float32)
        ret_sfc[ti, jj] = pd.to_numeric(b["ret"], errors="coerce").fillna(0).to_numpy(np.float32)

        act_m = (~is_st_b) & (am > 0) & px["ht"][ti, jj]
        active_sfc[ti, jj] = act_m
        hyg_m = act_m & (b["reg_risk_10d"].fillna(0).to_numpy() == 0) & (~b["zdjk_active"].fillna(True).to_numpy(bool)) & (~b["tox_90d"].fillna(True).to_numpy(bool))
        safe_hyg[ti, jj] = hyg_m
        del b
    del pf
    gc.collect()

    # Cross-sectional ranks on valid active universe (listed_days >= 6, non-ST, non-BJ, amt > 0)
    valid_cs = active_sfc & (listed_days >= 6.0)
    fc_rk = _rank_row_pct(fc_strict, valid_cs)
    rfm_rk = _rank_row_pct(rfm_yi, valid_cs)
    amt_rk = _rank_row_pct(px["amt_yi"], valid_cs)

    mkt_amt = np.maximum(np.where(active_sfc, px["amt_yi"], 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)
    abps = (px["amt_yi"] / mkt_amt[:, None] * 1e4).astype(np.float32)
    cs_ma = np.concatenate([[0.0], np.cumsum(mkt_amt, dtype=np.float64)])
    hi_i = np.arange(1, T + 1)
    lo_i = np.maximum(0, hi_i - 20)
    mkt_amt_ma20 = ((cs_ma[hi_i] - cs_ma[lo_i]) / np.maximum(hi_i - lo_i, 1)).astype(np.float32)
    mkt_amt_ratio = (mkt_amt / np.maximum(mkt_amt_ma20, 100.0)).astype(np.float32)

    n_act = np.maximum(active_sfc.sum(axis=1), 1)
    mkt_adv_pct = ((active_sfc & (ret_sfc > 0)).sum(axis=1) / n_act * 100.0).astype(np.float32)
    mkt_zt_cnt = (active_sfc & px["is_zt"]).sum(axis=1).astype(np.float32)
    mkt_dt_cnt = (active_sfc & px["is_dt"]).sum(axis=1).astype(np.float32)

    # SW2 mapping (PIT sw_2021_pit_clean + local_stock_theme_master fallback) & Table 2 SW2 metrics (ZERO fwd_*)
    tm = pd.read_parquet(THEME_PQ, columns=["code6", "sw2"])
    c6_to_sw2 = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw2"].fillna("未知").astype(str)))
    mr = pd.read_parquet(
        MAINLINE_PQ,
        columns=["trade_date", "theme_layer", "theme_name", "score_track4_reflex", "score_track2_money", "F_rel_strength_1d", "F_zt_1d"],
        filters=[("trade_date", "<=", cutoff), ("theme_layer", "==", "SW2")],
    )
    mr["ds"] = mr["trade_date"].astype(str).str[:10]
    mr["sw2"] = mr["theme_name"].astype(str)
    mr = mr.sort_values(["ds", "sw2"]).drop_duplicates(["ds", "sw2"])
    mr["sw2_t4_pct"] = mr.groupby("ds")["score_track4_reflex"].rank(pct=True).astype(np.float32)
    mr["sw2_rk_t4"] = mr.groupby("ds")["score_track4_reflex"].rank(ascending=False, method="min").astype(np.float32)

    sw2_list = sorted(mr["sw2"].unique().tolist())
    sw2_to_k = {s: k for k, s in enumerate(sw2_list)}
    K2 = len(sw2_list)
    stock_sw2_k = np.array([sw2_to_k.get(c6_to_sw2.get(str(c), "未知"), -1) for c in px["codes"]], dtype=np.int16)

    # Also compute daily SW2 20d return pct rank directly from active_sfc + ret_sfc
    sw2_r1_m = np.zeros((T, K2), dtype=np.float32)
    for k in range(K2):
        mk = (stock_sw2_k == k)[None, :] & active_sfc
        cnt_k = mk.sum(axis=1)
        ok_k = cnt_k >= 2
        sw2_r1_m[ok_k, k] = np.where(mk[ok_k], ret_sfc[ok_k], 0.0).sum(axis=1) / cnt_k[ok_k]
    sw2_r20_m = pd.DataFrame(1.0 + sw2_r1_m).rolling(20, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_r20_pct_m = pd.DataFrame(sw2_r20_m).rank(axis=1, pct=True).fillna(0.5).to_numpy(np.float32)

    sw2_t4_m = np.full((T, K2), 50.0, dtype=np.float32)
    sw2_t2_m = np.full((T, K2), 50.0, dtype=np.float32)
    sw2_t4p_m = np.full((T, K2), 0.5, dtype=np.float32)
    sw2_zt_m = np.zeros((T, K2), dtype=np.float32)
    ti_m = mr["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    ki_m = mr["sw2"].map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_m = (ti_m >= 0) & (ki_m >= 0)
    sw2_t4_m[ti_m[ok_m], ki_m[ok_m]] = np.nan_to_num(mr["score_track4_reflex"].to_numpy(np.float32)[ok_m], nan=50.0)
    sw2_t2_m[ti_m[ok_m], ki_m[ok_m]] = np.nan_to_num(mr["score_track2_money"].to_numpy(np.float32)[ok_m], nan=50.0)
    sw2_t4p_m[ti_m[ok_m], ki_m[ok_m]] = np.nan_to_num(mr["sw2_t4_pct"].to_numpy(np.float32)[ok_m], nan=0.5)
    sw2_zt_m[ti_m[ok_m], ki_m[ok_m]] = np.nan_to_num(mr["F_zt_1d"].to_numpy(np.float32)[ok_m], nan=0.0)

    has_s2 = stock_sw2_k >= 0
    s2_safe = np.maximum(stock_sw2_k, 0)
    sw2_t4 = np.where(has_s2[None, :], sw2_t4_m[:, s2_safe], 50.0).astype(np.float32)
    sw2_t2 = np.where(has_s2[None, :], sw2_t2_m[:, s2_safe], 50.0).astype(np.float32)
    sw2_t4_pct = np.where(has_s2[None, :], sw2_t4p_m[:, s2_safe], 0.5).astype(np.float32)
    sw2_zt1d = np.where(has_s2[None, :], sw2_zt_m[:, s2_safe], 0.0).astype(np.float32)
    sw2_r20_pct = np.where(has_s2[None, :], sw2_r20_pct_m[:, s2_safe], 0.5).astype(np.float32)

    out = {
        "listed_days": listed_days, "rfm_yi": rfm_yi, "real_turn": real_turn,
        "fc_strict": fc_strict, "fc_rk": fc_rk, "rfm_rk": rfm_rk, "amt_rk": amt_rk,
        "abps": abps, "streak_sfc": streak_sfc, "lhb_inst": lhb_inst, "lhb_lasa": lhb_lasa,
        "active_sfc": active_sfc, "safe_hyg": safe_hyg,
        "mkt_amt_ratio": mkt_amt_ratio, "mkt_adv_pct": mkt_adv_pct, "mkt_zt_cnt": mkt_zt_cnt, "mkt_dt_cnt": mkt_dt_cnt,
        "sw2_t4": sw2_t4, "sw2_t2": sw2_t2, "sw2_t4_pct": sw2_t4_pct, "sw2_zt1d": sw2_zt1d, "sw2_r20_pct": sw2_r20_pct,
    }
    if use_cache:
        np.savez_compressed(cache_p, **out)
    del mr, tm
    gc.collect()
    return out


def load_pit_mats(cutoff: str = "2026-12-10") -> dict[str, Any]:
    tag = cutoff.replace("-", "")
    z = np.load(CACHE_DIR / f"m_pit_mats_{tag}.npz", allow_pickle=False)
    out = {k: z[k] for k in z.files}
    z.close()
    return out


def query_tox_t1_0925(buy_dates: np.ndarray, c6_arr: np.ndarray, cutoff: str) -> np.ndarray:
    """Return 1 if CNINFO toxic notice in (buy_date-90d, buy_date 09:25:00] strictly <= cutoff."""
    req_c6 = {str(c).zfill(6) for c in c6_arr}
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    tx = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE pub_datetime_cst <= ? "
        "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con, params=(f"{cutoff} 09:25:00",),
    )
    con.close()
    tx["c6"] = tx["sec_code"].astype(str).str[:6].str.zfill(6)
    tx = tx[tx["c6"].isin(req_c6) & tx["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tx["pub_dt"] = tx["pub_datetime_cst"].astype(str).str[:10]
    tx["pub_hm"] = tx["pub_datetime_cst"].astype(str).str[11:16]
    tx["eff"] = np.where(tx["pub_hm"] <= "09:25", tx["pub_dt"], pd.to_datetime(tx["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tx["eff_d"] = _to_days(tx["eff"])
    tx_by_c = {c: np.sort(g["eff_d"].to_numpy(np.int32)) for c, g in tx.groupby("c6", sort=False)}
    del tx

    t1_ord = _to_days(buy_dates)
    tox = np.zeros(len(c6_arr), dtype=np.int8)
    for cs, r_idx in pd.Series(np.arange(len(c6_arr), dtype=np.int32)).groupby(pd.Series(c6_arr), sort=False):
        ev = tx_by_c.get(str(cs).zfill(6))
        if ev is not None:
            idx_a = r_idx.to_numpy(np.int32)
            tq = t1_ord[idx_a]
            tox[idx_a] = (np.searchsorted(ev, tq, side="right") > np.searchsorted(ev, tq - 90, side="right")).astype(np.int8)
    return tox


def load_name_and_sw2_maps(cutoff: str) -> tuple[dict[str, str], dict[str, str]]:
    tm = pd.read_parquet(THEME_PQ, columns=["code6", "name", "sw2"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    c6_name = dict(zip(tm["c6"], tm["name"].fillna("").astype(str)))
    c6_sw2 = dict(zip(tm["c6"], tm["sw2"].fillna("未知").astype(str)))
    return c6_name, c6_sw2
