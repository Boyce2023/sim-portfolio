#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_sub1a_mkt_tech.py — Low-RSS (<=1150 MB) Scoped Full-Market Atomic Technicals & Active Pool.

Each pass runs in its own isolated scope + gc.collect() so Peak RSS never exceeds ~1150 MB.
Zero yfinance (D12). Zero absolute-yuan columns exported.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _w8_build_px_hub import load_px_hub
from _w8_policy_us_lib import POL_SW2_MAP, load_strict_policy_ctx, load_us_chain_ctx, map_sw2_to_us_cid
from w8_common import (
    A_DAILY_PQ, A_DELIST_PQ, CACHE_DIR, RES_CACHE, STOCK_PQ, W8_DIR,
    load_parquet_sharded, rss_mb, save_cols_parquet_sharded,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _roll_sum_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return (cs[hi] - cs[lo]).astype(np.float32)


def _roll_ext_1d(x: np.ndarray, w: int, is_max: bool = True) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=1)
    return (s.max() if is_max else s.min()).to_numpy(np.float32)


def _pass1_market_and_select(cutoff: str, tag: str) -> dict[str, Any]:
    meta = np.load(CACHE_DIR / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    all_dates = meta["dates"].astype("<U10")
    T = int(np.searchsorted(all_dates, cutoff, side="right"))
    cal = all_dates[:T]
    codes = meta["codes"].astype("<U6")
    N = len(codes)
    tickers = meta["tickers"].astype("<U9")
    board_id = meta["board_id"]
    ht = meta["ht"][:T]
    is_st = meta["is_st"][:T]
    is_zt = meta["is_zt"][:T]
    is_yz = meta["is_yizi"][:T]
    is_dt = meta["is_dt"][:T]
    buyable_open = meta["buyable_open"][:T]
    del meta
    amt_z = np.load(CACHE_DIR / f"w8_px_amt_{tag}.npz", allow_pickle=False)
    amt_yi = amt_z["amt_yi"][:T]
    c300 = amt_z["c300_c"][:T]
    del amt_z
    d2i = {str(d): i for i, d in enumerate(cal)}
    c2j = {str(c): i for i, c in enumerate(codes)}
    gc.collect()

    npz_t = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    assert np.array_equal(npz_t["codes"].astype("<U6"), codes), "Code ordering mismatch!"
    stock_sw2 = npz_t["stock_sw2"][:T].astype(np.int16)
    sw2_list = np.array([str(x) for x in npz_t["sw2_list"]], dtype=object)
    del npz_t
    gc.collect()

    ret = np.zeros((T, N), dtype=np.float32)
    intra_ret = np.zeros((T, N), dtype=np.float32)
    ret20 = np.zeros((T, N), dtype=np.float32)
    ret60 = np.zeros((T, N), dtype=np.float32)
    dist_ma20 = np.zeros((T, N), dtype=np.float32)
    amt20_yi = np.zeros((T, N), dtype=np.float32)
    zt_cnt_20d = np.zeros((T, N), dtype=np.int16)
    rfmv_yi = np.full((T, N), np.nan, dtype=np.float32)
    clean_base = np.zeros((T, N), dtype=bool)

    cols_p1 = [
        "date", "code6", "mkt", "is_st", "listed_days", "close", "ret", "intraday_ret",
        "ret_20d", "ret_60d", "dist_ma20", "amt_20d_mean", "zt_cnt_20d",
        "real_free_mcap_yi", "float_mv_yi", "halt_10d", "zdjk_active", "reg_letter_10d",
    ]
    pf = pq.ParquetFile(STOCK_PQ)
    for rg_i in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_i, columns=cols_p1, use_threads=False)
        b = tbl.to_pandas()
        del tbl
        b = b[(b["date"] >= cal[0]) & (b["date"] <= cutoff) & b["mkt"].isin(["SH10", "SZ10", "20cm"])]
        if b.empty:
            del b
            pa.default_memory_pool().release_unused()
            continue
        ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            del b
            pa.default_memory_pool().release_unused()
            continue
        b = b.loc[ok]
        ti, jj = ti[ok], jj[ok]
        ret[ti, jj] = np.nan_to_num(b["ret"].to_numpy(np.float32), nan=0.0)
        intra_ret[ti, jj] = np.nan_to_num(b["intraday_ret"].to_numpy(np.float32), nan=0.0)
        ret20[ti, jj] = np.nan_to_num(b["ret_20d"].to_numpy(np.float32), nan=0.0)
        ret60[ti, jj] = np.nan_to_num(b["ret_60d"].to_numpy(np.float32), nan=0.0)
        dist_ma20[ti, jj] = np.nan_to_num(b["dist_ma20"].to_numpy(np.float32), nan=-1.0)
        amt20_yi[ti, jj] = np.nan_to_num(b["amt_20d_mean"].to_numpy(np.float32), nan=0.0)
        zt_cnt_20d[ti, jj] = np.nan_to_num(b["zt_cnt_20d"].to_numpy(np.float32), nan=0.0).astype(np.int16)
        rf = b["real_free_mcap_yi"].to_numpy(np.float32); fm = b["float_mv_yi"].to_numpy(np.float32)
        rfmv_yi[ti, jj] = np.where(np.isfinite(rf) & (rf > 0), rf, fm)
        clean_base[ti, jj] = (
            (~b["is_st"].fillna(True).to_numpy(bool))
            & (b["listed_days"].fillna(0).to_numpy(np.int32) >= 20)
            & (b["close"].fillna(0.0).to_numpy(np.float32) >= 1.5)
            & (b["halt_10d"].fillna(1).to_numpy(np.int32) == 0)
            & (~b["zdjk_active"].fillna(True).to_numpy(bool))
            & (b["reg_letter_10d"].fillna(1).to_numpy(np.int32) == 0)
        )
        del b
        pa.default_memory_pool().release_unused()
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    mkt_amt = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)
    mkt_amt_jump = (mkt_amt / np.maximum(_roll_mean_1d(mkt_amt, 20), 100.0)).astype(np.float32)

    is20_j = board_id >= 2
    K2 = len(sw2_list)
    sw2_r1, sw2_amt_sh, sw2_zt = np.zeros((T, K2), dtype=np.float32), np.zeros((T, K2), dtype=np.float32), np.zeros((T, K2), dtype=np.float32)
    sw2_n = np.zeros((T, K2), dtype=np.int16)
    ew_r1, l_vs_m_1d = np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)
    mkt_zt_cnt, mkt_zt20_cnt, mkt_dt_cnt, mkt_yz_cnt, mkt_up_ratio = [np.zeros(T, dtype=np.float32) for _ in range(5)]

    for t in range(T):
        js = np.flatnonzero(ht[t] & (~is_st[t]))
        if not len(js):
            continue
        r_t = ret[t, js]
        ew_r1[t] = float(np.mean(r_t))
        mkt_up_ratio[t] = float(np.mean(r_t > 0))
        mkt_zt_cnt[t] = float(is_zt[t, js].sum())
        mkt_zt20_cnt[t] = float((is_zt[t, js] & is20_j[js]).sum())
        mkt_dt_cnt[t] = float(is_dt[t, js].sum())
        mkt_yz_cnt[t] = float(is_yz[t, js].sum())
        fm = rfmv_yi[t, js]; fin = np.isfinite(fm) & (fm > 0)
        if fin.sum() >= 100:
            fv, rv = fm[fin], r_t[fin]
            l_vs_m_1d[t] = float(np.mean(rv[fv >= np.quantile(fv, 0.90)]) - np.mean(rv[fv <= np.quantile(fv, 0.30)]))
        s2 = stock_sw2[t, js]; vs = (s2 >= 0) & (s2 < K2)
        if vs.any():
            sv = s2[vs]; cnt = np.bincount(sv, minlength=K2)
            sw2_n[t] = cnt
            sw2_r1[t] = np.where(cnt > 0, np.bincount(sv, weights=r_t[vs], minlength=K2) / np.maximum(cnt, 1), 0.0)
            sw2_amt_sh[t] = np.bincount(sv, weights=amt_yi[t, js[vs]], minlength=K2) / mkt_amt[t]
            sw2_zt[t] = np.bincount(sv, weights=is_zt[t, js[vs]].astype(np.float64), minlength=K2)

    del rfmv_yi
    ew_idx = np.cumprod(1.0 + ew_r1.astype(np.float64))
    ew_ma20 = pd.Series(ew_idx).rolling(20, min_periods=5).mean().to_numpy()
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy(np.float32)
    ew_r20 = pd.Series(ew_idx).pct_change(20).fillna(0.0).to_numpy(np.float32)
    ew_dd20 = (ew_idx / pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    ew_gt_ma20 = (ew_idx >= ew_ma20).astype(np.int8)
    l_vs_m_3d = _roll_sum_1d(l_vs_m_1d, 3)

    c3_r5 = pd.Series(c300).pct_change(5).fillna(0.0).to_numpy(np.float32)
    c3_r20 = pd.Series(c300).pct_change(20).fillna(0.0).to_numpy(np.float32)
    c3_dd60 = (c300 / pd.Series(c300).rolling(60, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    c3_dd120 = (c300 / pd.Series(c300).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)

    sw2_r5 = pd.DataFrame(1.0 + sw2_r1).rolling(5, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_r20 = pd.DataFrame(1.0 + sw2_r1).rolling(20, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_sh5 = pd.DataFrame(sw2_amt_sh).rolling(5, min_periods=1).mean().shift(1).fillna(0.002).to_numpy(np.float32)
    sw2_sh_ratio = (sw2_amt_sh / np.maximum(sw2_sh5, 0.001)).astype(np.float32)
    sw2_idx = np.cumprod(1.0 + sw2_r1.astype(np.float64), axis=0)
    sw2_dd120 = (sw2_idx / pd.DataFrame(sw2_idx).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)

    sw2_top1_r1, sw2_top2_r1 = np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)
    sw2_top1_id = np.full(T, -1, dtype=np.int16)
    for t in range(T):
        liq = np.flatnonzero(sw2_n[t] >= 5)
        if len(liq) >= 2:
            ord_s = liq[np.argsort(-sw2_r1[t, liq], kind="mergesort")]
            sw2_top1_id[t], sw2_top1_r1[t], sw2_top2_r1[t] = ord_s[0], sw2_r1[t, ord_s[0]], sw2_r1[t, ord_s[1]]

    pol_ctx = load_strict_policy_ctx(cal, cutoff)
    us_ctx = load_us_chain_ctx(cal, cutoff)
    sw2_us_cid = np.array([map_sw2_to_us_cid(s) for s in sw2_list], dtype=np.int8)
    sw2_has_dom_pol = np.zeros((T, K2), dtype=bool)
    for dom, sw_tup in POL_SW2_MAP.items():
        sids = [i for i, s in enumerate(sw2_list) if str(s) in sw_tup]
        if sids:
            sw2_has_dom_pol[:, sids] |= (pol_ctx["dom_5d"][dom] > 0)[:, None]
    pol_macro_day = (pol_ctx["rescue_5d"] >= 1.5) | (pol_ctx["top_auth_5d"] >= 1.5)

    csrk_ret1 = np.full((T, N), 0.5, dtype=np.float32)
    csrk_ret20 = np.full((T, N), 0.5, dtype=np.float32)
    csrk_amt = np.full((T, N), 0.5, dtype=np.float32)
    for t in range(T):
        js = np.flatnonzero(ht[t] & (~is_st[t]))
        if len(js) >= 50:
            csrk_ret1[t, js] = pd.Series(ret[t, js]).rank(pct=True).to_numpy(np.float32)
            csrk_ret20[t, js] = pd.Series(ret20[t, js]).rank(pct=True).to_numpy(np.float32)
            csrk_amt[t, js] = pd.Series(amt_yi[t, js]).rank(pct=True).to_numpy(np.float32)

    amt_bps = (amt_yi / mkt_amt[:, None]) * 1e4
    amt_ratio = amt_yi / np.maximum(amt20_yi, 0.05)
    base_ok = clean_base & ht & (~is_st) & (amt_bps >= 0.35)
    base_ok[-1, :] = False

    ch1_ign = is_zt | (ret >= 0.05) | (intra_ret >= 0.05) | ((ret >= 0.03) & (amt_ratio >= 1.60))
    ch2_trend = ((ret20 >= 0.22) | (ret60 >= 0.32) | (zt_cnt_20d >= 2)) & (dist_ma20 >= -0.012) & (amt_ratio >= 0.52) & (ret >= -0.05)
    s2_safe = np.maximum(stock_sw2, 0)
    pol_hit = np.where(stock_sw2 >= 0, sw2_has_dom_pol[np.arange(T)[:, None], s2_safe], False) | pol_macro_day[:, None]
    us_cid_m = np.where(stock_sw2 >= 0, sw2_us_cid[s2_safe], -1)
    us_r20_m = np.where(us_cid_m >= 0, us_ctx["r20"][np.arange(T)[:, None], np.maximum(us_cid_m, 0)], np.nan)
    us_hit = (us_r20_m >= 0.04) & ((us_r20_m - ret20) >= 0.04) & (dist_ma20 >= -0.015)
    ch3_cat = (pol_hit & (ret >= 0.015)) | (us_hit & (ret >= 0.015))

    cand_ti, cand_jj = np.nonzero(base_ok & (ch1_ign | ch2_trend | ch3_cat))
    cand_ti, cand_jj = cand_ti.astype(np.int32), cand_jj.astype(np.int32)
    M = len(cand_ti)
    cand_sw2_i = stock_sw2[cand_ti, cand_jj]

    # Intra-SW2 ranks
    sw2_rk_r1, sw2_rk_r20 = np.full(M, 0.5, dtype=np.float32), np.full(M, 0.5, dtype=np.float32)
    by_t: dict[int, list[int]] = {}
    for ri, tv in enumerate(cand_ti):
        by_t.setdefault(int(tv), []).append(ri)
    for tv, r_idxs in by_t.items():
        ok_t = ht[tv] & (~is_st[tv])
        s1_m, s20_m = {}, {}
        for ri in r_idxs:
            sid = int(cand_sw2_i[ri])
            if sid < 0:
                continue
            if sid not in s1_m:
                ms = ok_t & (stock_sw2[tv] == sid)
                s1_m[sid] = np.sort(ret[tv, ms])
                s20_m[sid] = np.sort(ret20[tv, ms])
            a1, a20 = s1_m[sid], s20_m[sid]
            jv = int(cand_jj[ri])
            if len(a1) >= 2:
                sw2_rk_r1[ri] = float(np.searchsorted(a1, ret[tv, jv], side="right")) / len(a1)
                sw2_rk_r20[ri] = float(np.searchsorted(a20, ret20[tv, jv], side="right")) / len(a20)

    cols = {
        "date": cal[cand_ti].astype("<U10"), "code6": codes[cand_jj].astype("<U6"), "ticker": tickers[cand_jj].astype("<U9"),
        "sig_ti": cand_ti, "j": cand_jj, "is_20cm": (board_id[cand_jj] >= 2).astype(np.int8),
        "sw2_id": cand_sw2_i, "sw2": np.where(cand_sw2_i >= 0, sw2_list[np.maximum(cand_sw2_i, 0)], "未知").astype("<U12"),
        "buyable_t1o": buyable_open[cand_ti + 1, cand_jj].astype(np.int8),
        "mkt_amt_yi": mkt_amt[cand_ti], "mkt_amt_jump": mkt_amt_jump[cand_ti],
        "mkt_zt_cnt": mkt_zt_cnt[cand_ti], "mkt_zt20_cnt": mkt_zt20_cnt[cand_ti],
        "mkt_dt_cnt": mkt_dt_cnt[cand_ti], "mkt_yz_cnt": mkt_yz_cnt[cand_ti], "mkt_up_ratio": mkt_up_ratio[cand_ti],
        "ew_r1": ew_r1[cand_ti], "ew_r5": ew_r5[cand_ti], "ew_r20": ew_r20[cand_ti],
        "ew_dd20": ew_dd20[cand_ti], "ew_gt_ma20": ew_gt_ma20[cand_ti],
        "l_vs_m_1d": l_vs_m_1d[cand_ti], "l_vs_m_3d": l_vs_m_3d[cand_ti],
        "csi300_r5": c3_r5[cand_ti], "csi300_r20": c3_r20[cand_ti],
        "csi300_dd60": c3_dd60[cand_ti], "csi300_dd120": c3_dd120[cand_ti],
        "sw2_r1": np.where(cand_sw2_i >= 0, sw2_r1[cand_ti, np.maximum(cand_sw2_i, 0)], 0.0).astype(np.float32),
        "sw2_r5": np.where(cand_sw2_i >= 0, sw2_r5[cand_ti, np.maximum(cand_sw2_i, 0)], 0.0).astype(np.float32),
        "sw2_r20": np.where(cand_sw2_i >= 0, sw2_r20[cand_ti, np.maximum(cand_sw2_i, 0)], 0.0).astype(np.float32),
        "sw2_dd120": np.where(cand_sw2_i >= 0, sw2_dd120[cand_ti, np.maximum(cand_sw2_i, 0)], 0.0).astype(np.float32),
        "sw2_sh_ratio": np.where(cand_sw2_i >= 0, sw2_sh_ratio[cand_ti, np.maximum(cand_sw2_i, 0)], 1.0).astype(np.float32),
        "sw2_zt_1d": np.where(cand_sw2_i >= 0, sw2_zt[cand_ti, np.maximum(cand_sw2_i, 0)], 0.0).astype(np.float32),
        "sw2_r1_siphon_gap": (np.where(cand_sw2_i == sw2_top1_id[cand_ti], sw2_top2_r1[cand_ti], sw2_top1_r1[cand_ti]) - np.where(cand_sw2_i >= 0, sw2_r1[cand_ti, np.maximum(cand_sw2_i, 0)], 0.0)).astype(np.float32),
        "stk_amt_mkt_bps": amt_bps[cand_ti, cand_jj].astype(np.float32),
        "csrk_ret1": csrk_ret1[cand_ti, cand_jj], "csrk_ret20": csrk_ret20[cand_ti, cand_jj], "csrk_amt_mkt_bps": csrk_amt[cand_ti, cand_jj],
        "intra_sw2_rk_r1": sw2_rk_r1, "intra_sw2_rk_r20": sw2_rk_r20,
        "trig_ch1": ch1_ign[cand_ti, cand_jj].astype(np.int8),
        "trig_ch2": ch2_trend[cand_ti, cand_jj].astype(np.int8),
        "trig_ch3": ch3_cat[cand_ti, cand_jj].astype(np.int8),
    }
    del ret, intra_ret, ret20, ret60, dist_ma20, amt20_yi, zt_cnt_20d, clean_base, stock_sw2
    del ht, is_st, is_zt, is_yz, is_dt, amt_yi, buyable_open, c300, csrk_ret1, csrk_ret20, csrk_amt
    gc.collect()
    return {"cols": cols, "cal": cal, "codes": codes, "cand_ti": cand_ti, "cand_jj": cand_jj, "M": M, "T": T, "N": N, "d2i": d2i, "c2j": c2j}


def _pass2_attach_sf(p1: dict[str, Any], cutoff: str) -> None:
    cols, cal, M = p1["cols"], p1["cal"], p1["M"]
    T, N, d2i, c2j = p1["T"], p1["N"], p1["d2i"], p1["c2j"]
    cand_grid = np.full((T, N), -1, dtype=np.int32)
    cand_grid[p1["cand_ti"], p1["cand_jj"]] = np.arange(M, dtype=np.int32)
    sf_cols = [
        "date", "code6", "name", "listed_days", "open_ret", "intraday_ret", "ret",
        "amt_yi", "turn_pct", "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rzye_yi", "rzjme_yi", "rz_amt_share", "reg_risk_10d", "tox_90d",
        "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
    ]
    att: dict[str, np.ndarray] = {}
    for c in sf_cols[2:]:
        if c == "name":
            att[c] = np.full(M, "", dtype="<U12")
        elif c in ("is_zt", "is_yizi", "lhb_listed", "margin_elig", "tox_90d"):
            att[c] = np.zeros(M, dtype=np.int8)
        else:
            att[c] = np.full(M, np.nan, dtype=np.float32)

    pf = pq.ParquetFile(STOCK_PQ)
    feat_cols = sf_cols[2:]
    for rg_i in range(pf.num_row_groups):
        t_idx = pf.read_row_group(rg_i, columns=["date", "code6"], use_threads=False)
        b_idx = t_idx.to_pandas()
        del t_idx
        dts = b_idx["date"].to_numpy()
        in_d = (dts >= cal[0]) & (dts <= cutoff)
        if not in_d.any():
            del b_idx
            pa.default_memory_pool().release_unused()
            continue
        ti = b_idx["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b_idx["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        del b_idx
        in_rng = in_d & (ti >= 0) & (jj >= 0)
        rids = np.full(len(ti), -1, dtype=np.int32)
        if in_rng.any():
            rids[in_rng] = cand_grid[ti[in_rng], jj[in_rng]]
        ok_pos = np.flatnonzero(rids >= 0)
        if not len(ok_pos):
            pa.default_memory_pool().release_unused()
            continue
        ri_arr = rids[ok_pos]
        pa_pos = pa.array(ok_pos, type=pa.int32())
        for c0 in range(0, len(feat_cols), 6):
            sub_c = feat_cols[c0 : c0 + 6]
            t_sub = pf.read_row_group(rg_i, columns=sub_c, use_threads=False).take(pa_pos)
            b = t_sub.to_pandas()
            del t_sub
            for c in sub_c:
                if c == "name":
                    att[c][ri_arr] = b[c].fillna("").astype(str).to_numpy(dtype="<U12")
                elif c in ("is_zt", "is_yizi", "lhb_listed", "margin_elig", "tox_90d"):
                    att[c][ri_arr] = b[c].fillna(False).to_numpy(np.int8)
                else:
                    att[c][ri_arr] = pd.to_numeric(b[c], errors="coerce").to_numpy(np.float32)
            del b
            pa.default_memory_pool().release_unused()
        del pa_pos
    del pf, cand_grid
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Compute 100% relativeized monetary/chip ratios & drop raw yuan columns immediately!
    mkt_a = np.maximum(cols["mkt_amt_yi"], 100.0)
    rfmv = np.where(np.isfinite(att["real_free_mcap_yi"]) & (att["real_free_mcap_yi"] > 0), att["real_free_mcap_yi"], att["float_mv_yi"])
    rfmv = np.maximum(np.nan_to_num(rfmv, nan=10.0), 5.0)
    fmv = np.where(np.isfinite(att["float_mv_yi"]) & (att["float_mv_yi"] > 0), att["float_mv_yi"], rfmv)
    amt_t = np.maximum(np.nan_to_num(att["amt_yi"], nan=0.05), 0.05)
    amt20 = np.maximum(np.nan_to_num(att["amt_20d_mean"], nan=0.05), 0.05)
    lock_p = np.clip(np.nan_to_num(att["lock_top10_pct"], nan=0.0), 0.0, 92.0)

    cols["stk_amt20_mkt_bps"] = (amt20 / mkt_a * 1e4).astype(np.float32)
    cols["stk_amt_vs_ma20"] = (amt_t / amt20).astype(np.float32)
    cols["stk_fmv_mkt_ratio"] = (fmv / mkt_a * 100.0).astype(np.float32)
    cols["stk_rfmv_mkt_ratio"] = (rfmv / mkt_a * 100.0).astype(np.float32)
    cols["real_turn"] = (np.nan_to_num(att["turn_pct"], nan=0.0) / np.maximum(0.08, 1.0 - lock_p / 100.0)).astype(np.float32)
    cols["real_turn_20d"] = (np.nan_to_num(att["turn_20d_mean"], nan=0.0) / np.maximum(0.08, 1.0 - lock_p / 100.0)).astype(np.float32)
    cols["turn_ratio_20d"] = (np.nan_to_num(att["turn_pct"], nan=0.0) / np.maximum(np.nan_to_num(att["turn_20d_mean"], nan=0.01), 0.01)).astype(np.float32)

    i1 = np.nan_to_num(att["lhb_inst_net_yi"], nan=0.0)
    y1 = np.nan_to_num(att["lhb_youzi_net_yi"], nan=0.0)
    q1 = np.nan_to_num(att["lhb_quant_net_yi"], nan=0.0)
    n1 = np.nan_to_num(att["lhb_north_net_yi"], nan=0.0)
    cols["stk_lhb_inst_to_amt"] = (i1 / amt_t).astype(np.float32)
    cols["stk_lhb_inst_to_fmv_pct"] = (i1 / rfmv * 100.0).astype(np.float32)
    cols["stk_lhb_inst_to_mkt_bps"] = (i1 / mkt_a * 1e4).astype(np.float32)
    cols["stk_lhb_youzi_to_amt"] = (y1 / amt_t).astype(np.float32)
    cols["stk_lhb_youzi_to_fmv_pct"] = (y1 / rfmv * 100.0).astype(np.float32)
    cols["stk_lhb_quant_to_amt"] = (q1 / amt_t).astype(np.float32)
    cols["stk_lhb_north_to_amt"] = (n1 / amt_t).astype(np.float32)
    cols["stk_lhb_smart_to_amt"] = ((i1 + y1 + n1) / amt_t).astype(np.float32)
    cols["stk_lhb_smart_minus_lasa"] = (cols["stk_lhb_smart_to_amt"] - np.nan_to_num(att["lhb_lasa_buy_pct"], nan=0.0) / 100.0).astype(np.float32)
    cols["stk_rzye_to_fmv_pct"] = (np.nan_to_num(att["rzye_yi"], nan=0.0) / rfmv * 100.0).astype(np.float32)
    cols["stk_rzjme_to_amt"] = (np.nan_to_num(att["rzjme_yi"], nan=0.0) / amt_t).astype(np.float32)

    drop_raw = {"amt_yi", "amt_20d_mean", "float_mv_yi", "real_free_mcap_yi", "lhb_inst_net_yi",
                "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_north_net_yi", "rzye_yi", "rzjme_yi"}
    for c, arr in att.items():
        if c not in drop_raw:
            cols[c] = arr


def _pass3_rolling(p1: dict[str, Any], cutoff: str, tag: str) -> None:
    cols, cal, codes, cand_ti, cand_jj, M = p1["cols"], p1["cal"], p1["codes"], p1["cand_ti"], p1["cand_jj"], p1["M"]
    T, N = len(cal), len(codes)
    d2i, c2j = p1["d2i"], p1["c2j"]
    tickers = np.array([f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in codes], dtype="<U9")
    t2j = {str(t): j for j, t in enumerate(tickers)}

    # Load 2020 calendar dates cleanly (without accumulating rows_tmp list!)
    pre_dts_s: set[str] = set()
    pf0 = pq.ParquetFile(A_DAILY_PQ)
    for b in pf0.iter_batches(batch_size=250_000, columns=["date"]):
        d = b.to_pandas()["date"]
        d = d[(d >= pd.Timestamp("2020-01-01")) & (d <= pd.Timestamp("2020-12-31"))]
        if not d.empty:
            pre_dts_s.update(pd.to_datetime(d).dt.strftime("%Y-%m-%d").unique().tolist())
    del pf0
    pre_dts = sorted(pre_dts_s)
    Tp = len(pre_dts)
    pd2i = {d: i for i, d in enumerate(pre_dts)}

    p_ht = np.zeros((Tp, N), dtype=bool)
    p_ah = np.full((Tp, N), np.nan, dtype=np.float32)
    p_al = np.full((Tp, N), np.nan, dtype=np.float32)
    p_ac = np.full((Tp, N), np.nan, dtype=np.float32)
    t_lo, t_hi = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        pf = pq.ParquetFile(pq_p)
        for bi, batch in enumerate(pf.iter_batches(batch_size=60_000, columns=["date", "ticker", "high", "low", "close", "adj_close", "volume"])):
            b = batch.to_pandas(); del batch
            b = b[(b["date"] >= t_lo) & (b["date"] <= t_hi)]
            if b.empty:
                continue
            jj = b["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            ti = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").map(pd2i).fillna(-1).to_numpy(np.int32)
            ok = (jj >= 0) & (ti >= 0)
            if not ok.any():
                continue
            b = b.loc[ok]; ti, jj = ti[ok], jj[ok]
            cl, ac, vl = b["close"].to_numpy(np.float32), b["adj_close"].to_numpy(np.float32), b["volume"].to_numpy(np.float32)
            ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
            ok_p = np.isfinite(cl) & (cl > 0) & np.isfinite(vl) & (vl > 0) & np.isfinite(ac_u) & (ac_u > 0)
            if not ok_p.any():
                continue
            ti_p, jj_p = ti[ok_p], jj[ok_p]
            qr = ac_u[ok_p] / cl[ok_p]
            p_ht[ti_p, jj_p] = True
            p_ah[ti_p, jj_p] = (b["high"].to_numpy(np.float32)[ok_p] * qr).astype(np.float32)
            p_al[ti_p, jj_p] = (b["low"].to_numpy(np.float32)[ok_p] * qr).astype(np.float32)
            p_ac[ti_p, jj_p] = ac_u[ok_p].astype(np.float32)
            if bi % 3 == 2:
                pa.default_memory_pool().release_unused()
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    meta_z = np.load(CACHE_DIR / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    ht_f = meta_z["ht"][:T]
    zt_f = meta_z["is_zt"][:T]
    del meta_z
    ah_f = np.load(CACHE_DIR / f"w8_px_ah_{tag}.npz", allow_pickle=False)["ah"][:T]
    al_f = np.load(CACHE_DIR / f"w8_px_al_{tag}.npz", allow_pickle=False)["al"][:T]
    ac_f = np.load(CACHE_DIR / f"w8_px_ac_{tag}.npz", allow_pickle=False)["ac_ff"][:T]
    ao_f = np.load(CACHE_DIR / f"w8_px_ao_{tag}.npz", allow_pickle=False)["ao"][:T]
    amt_f = np.load(CACHE_DIR / f"w8_px_amt_{tag}.npz", allow_pickle=False)["amt_yi"][:T]

    # Load lhb_inst & lhb_lasa only for 3d/10d/5d rolling
    lhb_inst = np.zeros((T, N), dtype=np.float32)
    lhb_lasa = np.zeros((T, N), dtype=np.float32)
    amt20_m = np.full((T, N), 1.0, dtype=np.float32)
    pf_l = pq.ParquetFile(STOCK_PQ)
    for bi, batch in enumerate(pf_l.iter_batches(batch_size=60_000, columns=["date", "code6", "amt_20d_mean", "lhb_inst_net_yi", "lhb_lasa_buy_pct"])):
        b = batch.to_pandas(); del batch
        b = b[(b["date"] >= cal[0]) & (b["date"] <= cutoff)]
        if b.empty:
            continue
        ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if ok.any():
            b = b.loc[ok]; ti, jj = ti[ok], jj[ok]
            lhb_inst[ti, jj] = np.nan_to_num(b["lhb_inst_net_yi"].to_numpy(np.float32), nan=0.0)
            lhb_lasa[ti, jj] = np.nan_to_num(b["lhb_lasa_buy_pct"].to_numpy(np.float32), nan=0.0)
            amt20_m[ti, jj] = np.maximum(np.nan_to_num(b["amt_20d_mean"].to_numpy(np.float32), nan=1.0), 0.05)
        if bi % 3 == 2:
            pa.default_memory_pool().release_unused()
    del pf_l
    pa.default_memory_pool().release_unused()
    gc.collect()

    by_j: dict[int, list[int]] = {}
    for ri, jv in enumerate(cand_jj):
        by_j.setdefault(int(jv), []).append(ri)

    roll_d = {
        "ret_2d": np.zeros(M, dtype=np.float32), "ret_3d": np.zeros(M, dtype=np.float32),
        "clv": np.full(M, 0.5, dtype=np.float32), "amp_1d": np.zeros(M, dtype=np.float32),
        "amp_5d": np.zeros(M, dtype=np.float32), "hr30_t": np.ones(M, dtype=np.float32),
        "dist_ma10": np.zeros(M, dtype=np.float32),
        "ma5_gt_ma10": np.zeros(M, dtype=np.int8), "ma10_gt_ma20": np.zeros(M, dtype=np.int8),
        "ma20_gt_ma60": np.zeros(M, dtype=np.int8), "ma_bull_align": np.zeros(M, dtype=np.int8),
        "ma20_slope_5d": np.zeros(M, dtype=np.float32), "ma60_slope_5d": np.zeros(M, dtype=np.float32),
        "pos_20d_box": np.full(M, 0.5, dtype=np.float32), "pos_60d_box": np.full(M, 0.5, dtype=np.float32),
        "pos_120d_box": np.full(M, 0.5, dtype=np.float32), "pos_180d_box": np.full(M, 0.5, dtype=np.float32),
        "prev_pos_60d_box": np.full(M, 0.5, dtype=np.float32), "brk_180d": np.full(M, 0.5, dtype=np.float32),
        "dd_from_60d_high": np.zeros(M, dtype=np.float32), "dd_from_120d_high": np.zeros(M, dtype=np.float32),
        "vol_compress_3v20": np.ones(M, dtype=np.float32), "zt_cnt_5d": np.zeros(M, dtype=np.int16),
        "zt_cnt_120d": np.zeros(M, dtype=np.int16), "days_since_prev_zt": np.full(M, 999, dtype=np.int16),
        "up_days_5d": np.zeros(M, dtype=np.int16),
        "stk_lhb_inst_3d_to_amt20": np.zeros(M, dtype=np.float32),
        "stk_lhb_inst_10d_to_amt20": np.zeros(M, dtype=np.float32),
        "lhb_lasa_5d_max": np.zeros(M, dtype=np.float32), "climax_mine": np.zeros(M, dtype=np.int8),
    }

    for jv, r_idxs in by_j.items():
        ht_s = np.concatenate([p_ht[:, jv], ht_f[:, jv]])
        tr_pos = np.flatnonzero(ht_s)
        if not len(tr_pos):
            continue
        pos_map = np.full(Tp + T, -1, dtype=np.int32)
        pos_map[tr_pos] = np.arange(len(tr_pos), dtype=np.int32)

        ac_all = np.concatenate([p_ac[:, jv], ac_f[:, jv]])[tr_pos]
        ah_all = np.concatenate([p_ah[:, jv], ah_f[:, jv]])[tr_pos]
        al_all = np.concatenate([p_al[:, jv], al_f[:, jv]])[tr_pos]
        ao_only = np.concatenate([p_ac[:, jv], ao_f[:, jv]])[tr_pos]
        amt_s = np.concatenate([np.zeros(Tp, dtype=np.float32), amt_f[:, jv]])[tr_pos]
        zt_s = np.concatenate([np.zeros(Tp, dtype=np.float32), zt_f[:, jv].astype(np.float32)])[tr_pos]
        inst_s = np.concatenate([np.zeros(Tp, dtype=np.float32), lhb_inst[:, jv]])[tr_pos]
        lasa_s = np.concatenate([np.zeros(Tp, dtype=np.float32), lhb_lasa[:, jv]])[tr_pos]
        a20_s = np.concatenate([np.ones(Tp, dtype=np.float32), amt20_m[:, jv]])[tr_pos]

        n_tr = len(ac_all)
        pac_s = np.concatenate([[ac_all[0]], ac_all[:-1]])
        ret1_s = ac_all / np.maximum(pac_s, 1e-6) - 1.0
        amp_s = (ah_all - al_all) / np.maximum(pac_s, 1e-6)
        clv_s = np.where(ah_all > al_all + 1e-6, (ac_all - al_all) / np.maximum(ah_all - al_all, 1e-6), 0.5)
        ma5, ma10, ma20, ma60 = _roll_mean_1d(ac_all, 5), _roll_mean_1d(ac_all, 10), _roll_mean_1d(ac_all, 20), _roll_mean_1d(ac_all, 60)
        hi20, lo20 = _roll_ext_1d(ah_all, 20, True), _roll_ext_1d(al_all, 20, False)
        hi30, lo30 = _roll_ext_1d(ah_all, 30, True), _roll_ext_1d(al_all, 30, False)
        hi60, lo60 = _roll_ext_1d(ah_all, 60, True), _roll_ext_1d(al_all, 60, False)
        hi120, lo120 = _roll_ext_1d(ah_all, 120, True), _roll_ext_1d(al_all, 120, False)
        hi180, lo180 = _roll_ext_1d(ah_all, 180, True), _roll_ext_1d(al_all, 180, False)
        amp5, amt3, amt20 = _roll_mean_1d(amp_s, 5), _roll_mean_1d(amt_s, 3), _roll_mean_1d(amt_s, 20)
        zt5, zt120, up5 = _roll_sum_1d(zt_s, 5), _roll_sum_1d(zt_s, 120), _roll_sum_1d((ret1_s > 0).astype(np.float32), 5)
        i3, i10, ls5 = _roll_sum_1d(inst_s, 3), _roll_sum_1d(inst_s, 10), _roll_ext_1d(lasa_s, 5, True)

        prev_zt_idx = np.full(n_tr, -999, dtype=np.int32)
        lz = -999
        for k in range(n_tr):
            prev_zt_idx[k] = lz
            if zt_s[k] > 0.5:
                lz = k

        for ri in r_idxs:
            k = int(pos_map[Tp + int(cand_ti[ri])])
            if k < 0:
                continue
            roll_d["ret_2d"][ri] = ac_all[k] / max(ac_all[max(0, k - 2)], 1e-6) - 1.0
            roll_d["ret_3d"][ri] = ac_all[k] / max(ac_all[max(0, k - 3)], 1e-6) - 1.0
            roll_d["clv"][ri] = float(clv_s[k])
            roll_d["amp_1d"][ri] = float(amp_s[k])
            roll_d["amp_5d"][ri] = float(amp5[k])
            roll_d["hr30_t"][ri] = float(hi30[k] / max(lo30[k], 1e-6))
            roll_d["dist_ma10"][ri] = float(ac_all[k] / max(ma10[k], 1e-6) - 1.0)
            roll_d["ma5_gt_ma10"][ri] = 1 if ma5[k] > ma10[k] else 0
            roll_d["ma10_gt_ma20"][ri] = 1 if ma10[k] > ma20[k] else 0
            roll_d["ma20_gt_ma60"][ri] = 1 if ma20[k] > ma60[k] else 0
            roll_d["ma_bull_align"][ri] = 1 if (ma5[k] > ma10[k] > ma20[k] > ma60[k]) else 0
            roll_d["ma20_slope_5d"][ri] = float(ma20[k] / max(ma20[max(0, k - 5)], 1e-6) - 1.0)
            roll_d["ma60_slope_5d"][ri] = float(ma60[k] / max(ma60[max(0, k - 5)], 1e-6) - 1.0)
            roll_d["pos_20d_box"][ri] = float((ac_all[k] - lo20[k]) / max(hi20[k] - lo20[k], 1e-6))
            roll_d["pos_60d_box"][ri] = float((ac_all[k] - lo60[k]) / max(hi60[k] - lo60[k], 1e-6))
            roll_d["pos_120d_box"][ri] = float((ac_all[k] - lo120[k]) / max(hi120[k] - lo120[k], 1e-6))
            roll_d["pos_180d_box"][ri] = float((ac_all[k] - lo180[k]) / max(hi180[k] - lo180[k], 1e-6))
            km1 = max(0, k - 1)
            roll_d["prev_pos_60d_box"][ri] = float((ac_all[km1] - lo60[km1]) / max(hi60[km1] - lo60[km1], 1e-6))
            roll_d["brk_180d"][ri] = float(ac_all[k] / max(hi180[k], 1e-6))
            roll_d["dd_from_60d_high"][ri] = float(ac_all[k] / max(hi60[k], 1e-6) - 1.0)
            roll_d["dd_from_120d_high"][ri] = float(ac_all[k] / max(hi120[k], 1e-6) - 1.0)
            roll_d["vol_compress_3v20"][ri] = float(amt3[k] / max(amt20[k], 0.05))
            roll_d["zt_cnt_5d"][ri] = int(zt5[k]); roll_d["zt_cnt_120d"][ri] = int(zt120[k])
            roll_d["days_since_prev_zt"][ri] = int(min(999, k - prev_zt_idx[k])) if prev_zt_idx[k] >= 0 else 999
            roll_d["up_days_5d"][ri] = int(up5[k])
            roll_d["stk_lhb_inst_3d_to_amt20"][ri] = float(i3[k] / a20_s[k])
            roll_d["stk_lhb_inst_10d_to_amt20"][ri] = float(i10[k] / a20_s[k])
            roll_d["lhb_lasa_5d_max"][ri] = float(ls5[k])
            roll_d["climax_mine"][ri] = 1 if (amt_s[k] >= 2.8 * max(amt20[k], 0.05) and clv_s[k] < 0.35 and ac_all[k] < ao_only[k]) else 0

    cols.update(roll_d)
    del p_ht, p_ah, p_al, p_ac, ah_f, al_f, ac_f, ao_f, ht_f, amt_f, zt_f, lhb_inst, lhb_lasa, amt20_m
    gc.collect()


def _run_stage_p1(mode: str, cutoff: str, tag: str) -> None:
    t0 = time.time()
    p1 = _pass1_market_and_select(cutoff, tag)
    gc.collect()
    print(f"  [Sub1A {mode} P1] selected {p1['M']:,} active rows | RSS={rss_mb()} MB", flush=True)

    _pass3_rolling(p1, cutoff, tag)
    gc.collect()
    print(f"  [Sub1A {mode} P1] rolling done | RSS={rss_mb()} MB", flush=True)

    cols = p1["cols"]
    M = int(p1["M"])
    p1.clear()
    gc.collect()
    tmp_base = CACHE_DIR / f"_tmp_1a_{mode}.parquet"
    paths = save_cols_parquet_sharded(cols, tmp_base, M, chunk_rows=50_000)
    cols.clear()
    gc.collect()
    print(f"  [Sub1A {mode} P1] wrote {len(paths)} temp shards in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"Stage P1 RSS > 1600: {rss_mb()}"


def _run_stage_sf(mode: str, cutoff: str, tag: str) -> None:
    t0 = time.time()
    meta = np.load(CACHE_DIR / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    all_dates = meta["dates"].astype("<U10")
    T = int(np.searchsorted(all_dates, cutoff, side="right"))
    cal = all_dates[:T]
    codes = meta["codes"].astype("<U6")
    N = len(codes)
    del meta
    d2i = {str(d): i for i, d in enumerate(cal)}
    c2j = {str(c): i for i, c in enumerate(codes)}

    tmp_parts = sorted(CACHE_DIR.glob(f"_tmp_1a_{mode}_part*.parquet"))
    assert tmp_parts, f"Missing temp shards for {mode}"
    key_df = pd.concat([pd.read_parquet(p, columns=["sig_ti", "j", "mkt_amt_yi"]) for p in tmp_parts], ignore_index=True)
    M = len(key_df)
    sf_cols_out: dict[str, Any] = {"mkt_amt_yi": key_df["mkt_amt_yi"].to_numpy(np.float32)}
    p1 = {
        "cols": sf_cols_out, "cal": cal, "M": M, "T": T, "N": N, "d2i": d2i, "c2j": c2j,
        "cand_ti": key_df["sig_ti"].to_numpy(np.int32),
        "cand_jj": key_df["j"].to_numpy(np.int32),
    }
    del key_df
    gc.collect()

    _pass2_attach_sf(p1, cutoff)
    sf_cols_out.pop("mkt_amt_yi", None)
    p1.clear()
    gc.collect()

    # Merge shard-by-shard into final w8_feat_1a_{mode}_part*.parquet (<= 25 MB/shard, low RSS!)
    base_out = CACHE_DIR / f"w8_feat_1a_{mode}.parquet"
    base_out.unlink(missing_ok=True)
    for old_p in CACHE_DIR.glob(f"w8_feat_1a_{mode}_part*.parquet"):
        old_p.unlink(missing_ok=True)

    sf_keys = list(sf_cols_out.keys())
    bad = [c for c in sf_keys if str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* columns: {bad}"

    off = 0
    n_cols = 0
    for i, tp in enumerate(tmp_parts):
        sub_df = pd.read_parquet(tp)
        n_sub = len(sub_df)
        for k in sf_keys:
            sub_df[k] = sf_cols_out[k][off : off + n_sub]
        off += n_sub
        n_cols = sub_df.shape[1]
        out_p = CACHE_DIR / f"w8_feat_1a_{mode}_part{i:03d}.parquet"
        sub_df.to_parquet(out_p, index=False, compression="zstd")
        del sub_df
        tp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()
    sf_cols_out.clear()
    gc.collect()
    print(f"[Sub1A {mode}] saved {M:,} rows, {n_cols} cols across {len(tmp_parts)} shards in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1600.0, f"Stage SF RSS > 1600: {rss_mb()}"


def build_sub1a(mode: str, stage: str = "all") -> None:
    cutoff = {"iv": "2025-06-30", "trunc": "2024-12-31", "full": "2026-12-02"}[mode]
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    if stage == "all":
        py = sys.executable
        subprocess.run([py, str(W8_DIR / "_w8_sub1a_mkt_tech.py"), "--mode", mode, "--stage", "p1"], check=True)
        subprocess.run([py, str(W8_DIR / "_w8_sub1a_mkt_tech.py"), "--mode", mode, "--stage", "sf"], check=True)
        return
    if stage == "p1":
        _run_stage_p1(mode, cutoff, tag)
    else:
        _run_stage_sf(mode, cutoff, tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["iv", "trunc", "full"])
    ap.add_argument("--stage", default="all", choices=["all", "p1", "sf"])
    args = ap.parse_args()
    build_sub1a(args.mode, args.stage)
