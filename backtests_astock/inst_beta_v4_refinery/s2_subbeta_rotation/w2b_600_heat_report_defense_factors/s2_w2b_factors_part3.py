#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w2b_factors_part3.py
Staged ultra-low-RSS (<1.5 GB) driver for W2B Part 3 (225 factors across Domains 5, 6, 7):
  - Domain 5 (`B5_Research_80_Hypotheses`, 80 factors): ALL 80 `s2_rotation_hypotheses_80.json` rules strictly PIT
  - Domain 6 (`B6_TechBreak_Defense_Rebound`, 75 factors): `DEF_01..30` + 5-state defense + `tmt20d<-8%` rebound
  - Domain 7 (`B7_AntiRetail_V3_Overlay`, 70 factors): Xueqiu/Guba anti-retail NLP + National Team V3 overlays
Supports `--mode slice|cache_selected`, `--cutoff 2024-12-31`, `--stage all|store1|store2|b5|b6|b7`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2b_common import (
    DATA_DIR,
    TMP_SLICE_DIR,
    W2B_DIR,
    W2B_RAW,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_max,
    rolling_mean,
    rolling_std,
    rolling_sum,
    sel_rows,
    stream_pit_parquet,
    within_sw_rank_pct,
)
from p3_d5_hyp80 import build_domain5_hyp80
from p3_d6_defense import build_domain6_defense
from p3_d7_antiretail_v3 import build_domain7_antiretail_v3


def _build_out_idx(args, ctx: dict) -> np.ndarray | None:
    if args.mode == "slice":
        base = np.load(W2B_DIR / "s2_w2b_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        if args.cutoff:
            u_dates = u_dates[u_dates <= args.cutoff]
        return np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
    if args.t_start >= 0:
        t0_i = max(0, args.t_start)
        t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        return np.arange(t0_i, t1_i, dtype=np.int32)
    return None


def _stage_store1(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    T_ev, N = ctx["T_ev"], ctx["N"]
    i21_ev = ctx["i21_ev"]
    ev_req = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    ge21_pos = np.flatnonzero(ev_req >= i21_ev).astype(np.int32)
    idx_21_req = (ev_req[ge21_pos] - i21_ev).astype(np.int32)
    M = int(len(ev_req))

    ds.put_meta("M", M)
    ds.put("ev_req", ev_req)
    ds.put("ge21_pos", ge21_pos)
    ds.put("idx_21_req", idx_21_req)
    ds.put("dates_req", ctx["dates_ev"][ev_req])

    fl = compute_trad_and_flags(ctx, need_zt=True, start_ev=-265)
    off_ev = int(fl["off_ev"])
    trad_e = sel_rows(fl["trad_e"], out_idx).copy()
    ht_e = sel_rows(fl["ht_e"], out_idx).copy()
    listed_e = sel_rows(fl["listed_e"], out_idx).copy()
    dl_e = sel_rows(fl["dl_e"], out_idx).copy()
    is_20_e = sel_rows(fl["is_20_e"], out_idx).astype(np.float32)
    is_zt_e = sel_rows(fl["is_zt_e"], out_idx).copy()
    is_yz_e = sel_rows(fl["is_yz_e"], out_idx).copy()
    zt_all_f = fl["is_zt_all"].astype(np.float32)
    zt_5d_e = sel_rows(rolling_sum(zt_all_f, 5, min_p=1)[off_ev:], out_idx).copy()
    zt_3d_e = sel_rows(rolling_sum(zt_all_f, 3, min_p=1)[off_ev:], out_idx).copy()
    zt_20d_pre1 = sel_rows(lag_mat(rolling_sum(zt_all_f, 20, min_p=1), 1, 0.0)[off_ev:], out_idx).copy()
    del zt_all_f
    ac_ff = fl["ac_ff"]
    ht_all = fl["ht_all"]
    del fl
    gc.collect()

    ds.put("trad_e", trad_e)
    ds.put("ht_e", ht_e)
    ds.put("listed_e", listed_e)
    ds.put("dl_e", dl_e)
    ds.put("is_20_e", is_20_e)
    ds.put("is_zt_e", is_zt_e)
    ds.put("is_yz_e", is_yz_e)
    ds.put("zt_5d_e", zt_5d_e)
    ds.put("zt_3d_e", zt_3d_e)
    ds.put("zt_20d_pre1", zt_20d_pre1)
    del dl_e, is_20_e, is_zt_e, zt_5d_e, zt_3d_e, zt_20d_pre1, listed_e

    ac_full = ac_ff[off_ev:]
    ac_sl = sel_rows(ac_full, out_idx).copy()
    for w in (1, 5, 10, 20, 60):
        lg = lag_mat(ac_ff, w)[off_ev:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rw = np.where((lg > 0) & (ht_all[off_ev:]), ac_full / lg - 1.0, np.nan).astype(np.float32)
        rw_sl = sel_rows(rw, out_idx).copy()
        ds.put(f"r{w}_e", rw_sl)
        if w in (5, 20):
            ds.put(f"rk_r{w}", cs_rank_pct(rw_sl, trad_e))
        if w == 10:
            r10_all = np.where(lag_mat(ac_ff, 10) > 0, ac_ff / np.maximum(lag_mat(ac_ff, 10), 1e-6) - 1.0, np.nan).astype(np.float32)
            ds.put("max10_pre1_e", sel_rows(lag_mat(rolling_max(r10_all, 10, min_p=1), 1)[off_ev:], out_idx).copy())
            del r10_all
        del lg, rw, rw_sl

    hi60_sl = sel_rows(rolling_max(ac_ff, 60, min_p=15)[off_ev:], out_idx)
    dd60_sl = (ac_sl / np.maximum(hi60_sl, 1e-6) - 1.0).astype(np.float32)
    ds.put("dd60_e", dd60_sl)
    ds.put("rk_dd60", cs_rank_pct(-dd60_sl, trad_e))
    del hi60_sl, dd60_sl

    hi120_sl = sel_rows(rolling_max(ac_ff, 120, min_p=30)[off_ev:], out_idx)
    dd120_sl = (ac_sl / np.maximum(hi120_sl, 1e-6) - 1.0).astype(np.float32)
    ds.put("rk_dd120_tmp", cs_rank_pct(-dd120_sl, trad_e))
    del hi120_sl, dd120_sl, ac_sl, ac_full

    lag40 = lag_mat(ac_ff, 40)
    with np.errstate(divide="ignore", invalid="ignore"):
        r40_all = np.where(lag40 > 0, ac_ff / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
    del lag40
    mr40_sl = sel_rows(rolling_max(lag_mat(r40_all, 15), 235, min_p=30)[off_ev:], out_idx)
    ds.put("rk_mr40_tmp", cs_rank_pct(mr40_sl, trad_e))
    del r40_all, mr40_sl

    ma5_all = rolling_mean(ac_ff, 5, min_p=3)
    ma5_e = sel_rows(ma5_all[off_ev:], out_idx).copy(); del ma5_all
    ma10_all = rolling_mean(ac_ff, 10, min_p=5)
    ma10_e = sel_rows(ma10_all[off_ev:], out_idx).copy()
    ma10_brk2_e = sel_rows(((ac_ff < ma10_all) & (lag_mat(ac_ff, 1) < lag_mat(ma10_all, 1)))[off_ev:], out_idx).astype(np.float32)
    del ma10_all
    ma20_all = rolling_mean(ac_ff, 20, min_p=10)
    ma20_e = sel_rows(ma20_all[off_ev:], out_idx).copy()
    ma20_slope5_e = sel_rows((ma20_all > lag_mat(ma20_all, 5))[off_ev:], out_idx).astype(np.float32)
    ab20_sub = (ht_all & np.isfinite(ma20_all) & (ac_ff > ma20_all))
    del ma20_all
    ds.put("ab20_ev_full", ab20_sub[off_ev:].copy())
    ds.put("ab20_e", sel_rows(ab20_sub[off_ev:], out_idx).astype(np.float32))
    del ab20_sub
    ds.put("ma20_e", ma20_e); ds.put("ma10_brk2_e", ma10_brk2_e)
    del ma20_e, ma10_brk2_e

    r1_sub = np.where(lag_mat(ac_ff, 1) > 0, ac_ff / np.maximum(lag_mat(ac_ff, 1), 1e-6) - 1.0, np.nan).astype(np.float32)
    vol20_e = sel_rows(rolling_std(np.where(ht_all, r1_sub, np.nan).astype(np.float32), 20, min_p=10)[off_ev:], out_idx).copy()
    ds.put("vol20_e", vol20_e)
    del r1_sub, vol20_e, ac_ff
    gc.collect()

    # OHLCV tape features sequentially (`start_ev=-30` -> ~62 MB/arr max)
    ah = load_raw_slice(ctx, "adj_high", start_ev=-30).astype(np.float32)
    al = load_raw_slice(ctx, "adj_low", start_ev=-30).astype(np.float32)
    ac = load_raw_slice(ctx, "adj_close", start_ev=-30).astype(np.float32)
    off30 = len(ac) - T_ev
    prev_ac = lag_mat(ac, 1)
    tr_s = np.maximum(ah - al, np.maximum(np.abs(ah - prev_ac), np.abs(al - prev_ac))).astype(np.float32)
    del prev_ac
    ds.put("atr14_e", sel_rows(rolling_mean(tr_s, 14, min_p=5)[off30:], out_idx).copy())
    del tr_s
    hi_e = sel_rows(ah[off30:], out_idx).copy(); del ah
    lo_e = sel_rows(al[off30:], out_idx).copy(); del al
    cl_e = sel_rows(ac[off30:], out_idx).copy(); del ac

    ao = load_raw_slice(ctx, "adj_open", start_ev=-30).astype(np.float32)
    op_e = sel_rows(ao[off30:], out_idx).copy(); del ao
    turn_e = load_raw_slice(ctx, "turn", eval_only=True, out_idx=out_idx).astype(np.float32)
    upper_wick_e = np.where(ht_e & (hi_e > lo_e), (hi_e - np.maximum(op_e, cl_e)) / np.maximum(hi_e - lo_e, 1e-4), 0.0).astype(np.float32)
    healthy_tape_e = ((~is_yz_e) & ht_e & (cl_e > op_e) & (turn_e >= 2.0) & (turn_e <= 18.0)).astype(np.float32)
    ds.put("turn_e", turn_e); ds.put("upper_wick_e", upper_wick_e); ds.put("healthy_tape_e", healthy_tape_e)
    del hi_e, cl_e, op_e, turn_e, upper_wick_e, healthy_tape_e, is_yz_e

    vol_s = load_raw_slice(ctx, "volume", start_ev=-30).astype(np.float32)
    vol_max5p = sel_rows(lag_mat(rolling_max(vol_s, 5, min_p=2), 1)[off30:], out_idx).copy()
    vol_e = sel_rows(vol_s[off30:], out_idx).copy(); del vol_s
    pullback_e = (
        ht_e & (ds["max10_pre1_e"] >= 0.12) & (lo_e <= 1.02 * ma5_e) & (lo_e >= 0.98 * ma10_e)
        & (vol_e <= 0.65 * np.maximum(vol_max5p, 1.0)) & (ma20_slope5_e > 0.5)
    ).astype(np.float32)
    ds.put("pullback_ma5_10_e", pullback_e)
    del lo_e, vol_max5p, vol_e, pullback_e, ma5_e, ma10_e, ma20_slope5_e
    gc.collect()

    amt_sub = load_raw_slice(ctx, "amount", start_ev=-off_ev).astype(np.float32)
    amt_tr = np.where(ht_all & (amt_sub > 0), amt_sub, np.nan).astype(np.float32)
    amt_e = sel_rows(amt_sub[off_ev:], out_idx).copy()
    del amt_sub, ht_all
    amt5_e = sel_rows(rolling_mean(amt_tr, 5, min_p=3)[off_ev:], out_idx)
    amt20_pre = sel_rows(lag_mat(rolling_mean(amt_tr, 20, min_p=10), 1)[off_ev:], out_idx)
    del amt_tr
    spk1_e = np.where(ht_e, amt_e / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32)
    spk5_e = np.where(ht_e, amt5_e / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32)
    ds.put("amt_e", amt_e); ds.put("spk1_e", spk1_e); ds.put("spk5_e", spk5_e)
    ds.put("rk_spk5", cs_rank_pct(spk5_e, trad_e))
    del amt_e, amt5_e, amt20_pre, spk1_e, spk5_e

    for nm in ("float_mv_yi", "total_mv_yi", "peTTM_pit", "psTTM"):
        short = {"float_mv_yi": "fmv_e", "total_mv_yi": "tmv_e", "peTTM_pit": "pe_pit_e", "psTTM": "ps_pit_e"}[nm]
        ds.put(short, load_raw_slice(ctx, nm, eval_only=True, out_idx=out_idx).astype(np.float32))
    gc.collect()
    check_mem("W2B_P3_Store1")


def _stage_store2(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    import pyarrow as pa

    T_ev, N = ctx["T_ev"], ctx["N"]
    M = int(ds.get("M"))
    ev_req = ds["ev_req"]
    trad_e = ds["trad_e"].copy()
    ht_e = ds["ht_e"].copy()
    listed_e = ds["listed_e"].copy()
    fmv_e = ds["fmv_e"].copy()
    ds._lru.clear()

    # Stream 3-statements in two 3-col batches (~200 MB peak instead of 408 MB)
    for cols in (["rd_to_rev", "capex_to_rev", "contract_liab_yoy"], ["ocf_to_ni", "rev_yoy", "gross_margin"]):
        ts_d = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", cols, max_stale=240, out_idx=out_idx)
        for k, v in ts_d.items():
            ds.put(f"ts_{k}", v)
        del ts_d
        pa.default_memory_pool().release_unused(); gc.collect()

    fh_c = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["fund_cnt", "fund_cnt_qoq"], max_stale=220, out_idx=out_idx)
    fh_cnt = fh_c.pop("fund_cnt"); ds.put("fh_cnt", fh_cnt)
    ds.put("fh_qoq", fh_c.pop("fund_cnt_qoq"))
    del fh_c
    pa.default_memory_pool().release_unused()

    rk_fund = cs_rank_pct(np.log1p(np.nan_to_num(fh_cnt, nan=0.0)), trad_e)
    fn_d = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["WEIGHTAVG_ROE"], max_stale=240, out_idx=out_idx)
    rk_roe = cs_rank_pct(fn_d.pop("WEIGHTAVG_ROE"), trad_e)
    del fn_d
    pa.default_memory_pool().release_unused()
    rk_mr40 = ds["rk_mr40_tmp"].copy(); ds.pop("rk_mr40_tmp")
    rk_dd120 = ds["rk_dd120_tmp"].copy(); ds.pop("rk_dd120_tmp")
    ds.put("prev_ldr", (0.35 * rk_mr40 + 0.30 * rk_dd120 + 0.20 * rk_fund + 0.15 * np.nan_to_num(rk_roe, nan=0.5)).astype(np.float32))
    del rk_mr40, rk_dd120, rk_fund, rk_roe
    gc.collect()

    mg_d = stream_pit_parquet(ctx, DATA_DIR / "a_margin_pit_2015_2026.parquet", "code", "pit_avail_date", ["rzjme"], max_stale=10, eval_only_out=True)
    mg_sum5 = sel_rows(rolling_sum(np.nan_to_num(mg_d.pop("rzjme"), nan=0.0), 5, min_p=1), out_idx).copy()
    del mg_d
    pa.default_memory_pool().release_unused()
    mg_ratio5_e = np.where(ht_e & (fmv_e > 0), mg_sum5 / np.maximum(fmv_e * 1e8, 1e8), np.nan).astype(np.float32)
    ds.put("mg_sum5_e", mg_sum5); ds.put("mg_ratio5_e", mg_ratio5_e)
    del mg_sum5

    fh_mv_d = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["hold_mv"], max_stale=220, eval_only_out=True)
    fh_mv_full = fh_mv_d.pop("hold_mv")
    del fh_mv_d
    ds.put("fh_mv", sel_rows(fh_mv_full, out_idx).copy())
    pa.default_memory_pool().release_unused(); gc.collect()

    # Strictly PIT SW1/SW2 + truncation-invariant sector breadth, dispersion, & dynamic flagship
    sw1_full, sw2_full, _, vocab = build_sw123_pit(ctx)
    sw1_e = sel_rows(sw1_full, out_idx).copy()
    sw2_e = sel_rows(sw2_full, out_idx).copy()
    ds.put("sw1_e", sw1_e); ds.put("sw2_e", sw2_e); ds.put_meta("vocab", vocab)
    r20_e = ds["r20_e"].copy()
    ds.put("in_sw2_r20", within_sw_rank_pct(r20_e, sw2_e, trad_e, vocab["unk2"], 4))
    del r20_e

    sw1_names, sw2_names = vocab["sw1"], vocab["sw2"]
    K1, K2 = len(sw1_names), len(sw2_names)
    sw1_to_id = {nm: i for i, nm in enumerate(sw1_names)}
    ph_id_tmp = sw1_to_id.get("医药生物", -1)
    cons_ids_tmp = [sw1_to_id[x] for x in ("食品饮料", "美容护理", "社会服务", "商贸零售") if x in sw1_to_id]
    ds.put("is_ph_ev_full", (sw1_full == ph_id_tmp) if ph_id_tmp >= 0 else np.zeros((T_ev, N), dtype=bool))
    ds.put("is_co_ev_full", np.isin(sw1_full, cons_ids_tmp))

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ck = ctx["col_keep"]; r1 = ctx["t_end"]; i16 = ctx["i16"]
    listed_ev_full = np.zeros((T_ev, N), dtype=bool)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        ht_c = np.array(ht_mm[:r1, ck[c0:c1]], dtype=bool)
        listed_ev_full[:, c0:c1] = (np.cumsum(ht_c.astype(np.int16), axis=0) > 0)[i16:]
        del ht_c
    del ht_mm

    r1_ev = load_raw_slice(ctx, "ret_1d", eval_only=True).astype(np.float32)
    amt_ev = load_raw_slice(ctx, "amount", eval_only=True).astype(np.float32)
    ab20_ev = ds["ab20_ev_full"].copy()
    ds._lru.clear()

    sw2_dret = np.full((T_ev, K2 + 1), np.nan, dtype=np.float32)
    sw2_amt_tbl = np.zeros((T_ev, K2 + 1), dtype=np.float32)
    sw2_ab20_tbl = np.full((T_ev, K2 + 1), np.nan, dtype=np.float32)
    sw1_amt_tbl = np.zeros((T_ev, K1 + 1), dtype=np.float32)
    tot_amt_listed = np.zeros(T_ev, dtype=np.float64)
    ph_hmv_d = np.zeros(T_ev, dtype=np.float64)
    tot_hmv_d = np.zeros(T_ev, dtype=np.float64)
    ph_id_tmp = sw1_to_id.get("医药生物", -1)

    for t in range(T_ev):
        lt = listed_ev_full[t]
        if not lt.any():
            continue
        s2_t = sw2_full[t]
        s1_t = sw1_full[t]
        m_am = lt & np.isfinite(amt_ev[t]) & (amt_ev[t] > 0)
        tot_amt_listed[t] = float(np.sum(amt_ev[t, m_am], dtype=np.float64)) if m_am.any() else 0.0
        m_hmv = lt & np.isfinite(fh_mv_full[t]) & (fh_mv_full[t] > 0)
        tot_hmv_d[t] = float(np.sum(fh_mv_full[t, m_hmv], dtype=np.float64)) if m_hmv.any() else 0.0
        if ph_id_tmp >= 0:
            m_ph_h = m_hmv & (s1_t == ph_id_tmp)
            ph_hmv_d[t] = float(np.sum(fh_mv_full[t, m_ph_h], dtype=np.float64)) if m_ph_h.any() else 0.0

        m2_r = lt & (s2_t >= 0) & (s2_t < K2) & np.isfinite(r1_ev[t])
        if m2_r.any():
            si = s2_t[m2_r].astype(np.int32)
            cnt = np.bincount(si, minlength=K2)
            s_r = np.bincount(si, weights=r1_ev[t, m2_r], minlength=K2)
            s_ab = np.bincount(si, weights=ab20_ev[t, m2_r].astype(np.float32), minlength=K2)
            sw2_dret[t, :K2] = np.where(cnt >= 3, s_r / np.maximum(cnt, 1), np.nan)
            sw2_ab20_tbl[t, :K2] = np.where(cnt >= 3, s_ab / np.maximum(cnt, 1), np.nan)

        m2_a = m_am & (s2_t >= 0) & (s2_t < K2)
        if m2_a.any():
            sw2_amt_tbl[t, :K2] = np.bincount(s2_t[m2_a].astype(np.int32), weights=amt_ev[t, m2_a], minlength=K2).astype(np.float32)
        m1_a = m_am & (s1_t >= 0) & (s1_t < K1)
        if m1_a.any():
            sw1_amt_tbl[t, :K1] = np.bincount(s1_t[m1_a].astype(np.int32), weights=amt_ev[t, m1_a], minlength=K1).astype(np.float32)

    del r1_ev, amt_ev, ab20_ev, listed_ev_full, sw1_full, sw2_full, fh_mv_full
    gc.collect()

    df_r1 = pd.DataFrame(sw2_dret[:, :K2])
    sw2_r5_tbl = np.full((T_ev, K2 + 1), np.nan, dtype=np.float32)
    sw2_r10_tbl = np.full((T_ev, K2 + 1), np.nan, dtype=np.float32)
    sw2_r60_tbl = np.full((T_ev, K2 + 1), np.nan, dtype=np.float32)
    sw2_r5_tbl[:, :K2] = df_r1.rolling(5, min_periods=2).sum().to_numpy(np.float32)
    sw2_r10_tbl[:, :K2] = df_r1.rolling(10, min_periods=4).sum().to_numpy(np.float32)
    sw2_r60_tbl[:, :K2] = df_r1.rolling(60, min_periods=20).sum().to_numpy(np.float32)
    sw2_disp_10d = np.nanstd(sw2_r10_tbl[:, :K2], axis=1).astype(np.float32)
    sw2_ab20_chg5_tbl = sw2_ab20_tbl - lag_mat(sw2_ab20_tbl, 5)

    sw2_sh_tbl = np.where(tot_amt_listed[:, None] > 1e6, sw2_amt_tbl / np.maximum(tot_amt_listed[:, None], 1.0), np.nan).astype(np.float32)
    top2_sh_1d = np.sum(np.sort(sw2_amt_tbl[:, :K2], axis=1)[:, -2:], axis=1) / np.maximum(tot_amt_listed, 1.0)
    top2_5m60 = (pd.Series(top2_sh_1d).rolling(5, min_periods=2).mean() - pd.Series(top2_sh_1d).rolling(60, min_periods=15).mean()).to_numpy(np.float32)

    s2_m = np.where((sw2_e >= 0) & (sw2_e < K2), sw2_e, K2)
    ds.put("sw2_ew_r5_e", sw2_r5_tbl[ev_req[:, None], s2_m])
    ds.put("sw2_ew_r10_e", sw2_r10_tbl[ev_req[:, None], s2_m])
    ds.put("sw2_r60_e", sw2_r60_tbl[ev_req[:, None], s2_m])
    ds.put("sw2_ab20_e", sw2_ab20_tbl[ev_req[:, None], s2_m])
    ds.put("sw2_ab20_chg5_e", sw2_ab20_chg5_tbl[ev_req[:, None], s2_m])
    ds.put("sw2_amt_sh_e", sw2_sh_tbl[ev_req[:, None], s2_m])
    ds.put("sw2_top2_5m60_v", top2_5m60[ev_req])
    ds.put("sw2_disp_10d_v", sw2_disp_10d[ev_req])

    tmt_ids = [sw1_to_id[x] for x in ("电子", "通信", "计算机", "传媒") if x in sw1_to_id]
    ph_id = sw1_to_id.get("医药生物", -1)
    cons_ids = [sw1_to_id[x] for x in ("食品饮料", "美容护理", "社会服务", "商贸零售") if x in sw1_to_id]

    tmt_sh_d = np.sum(sw1_amt_tbl[:, tmt_ids], axis=1) / np.maximum(tot_amt_listed, 1.0)
    tmt_sh_p250 = pd.Series(tmt_sh_d).rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32)
    tmt_sh_p60 = pd.Series(tmt_sh_d).rolling(60, min_periods=15).rank(pct=True).to_numpy(np.float32)
    ph_sh_d = (sw1_amt_tbl[:, ph_id] / np.maximum(tot_amt_listed, 1.0)) if ph_id >= 0 else np.zeros(T_ev, dtype=np.float32)
    co_sh_d = np.sum(sw1_amt_tbl[:, cons_ids], axis=1) / np.maximum(tot_amt_listed, 1.0)
    ph_co_amt_s5 = ((pd.Series(ph_sh_d) - pd.Series(ph_sh_d).shift(5)) - (pd.Series(co_sh_d) - pd.Series(co_sh_d).shift(5))).to_numpy(np.float32)
    ds.put("sw1_tmt_sh_p250_v", tmt_sh_p250[ev_req])
    ds.put("sw1_tmt_sh_p60_v", tmt_sh_p60[ev_req])
    ds.put("sw1_ph_cons_amt_s5_v", ph_co_amt_s5[ev_req])
    ph_fund_sh = ph_hmv_d / np.maximum(tot_hmv_d, 1.0)
    ph_fund_pct5y = pd.Series(ph_fund_sh).rolling(1250, min_periods=20).rank(pct=True).fillna(0.5).to_numpy(np.float32)
    ds.put("sw1_ph_fund_pct_v", ph_fund_pct5y[ev_req])
    del df_r1, sw2_dret, sw2_amt_tbl, sw2_ab20_tbl, sw2_r5_tbl, sw2_r10_tbl, sw2_r60_tbl, sw2_disp_10d, sw2_ab20_chg5_tbl, sw2_sh_tbl, sw1_amt_tbl, ph_hmv_d, tot_hmv_d, ph_fund_pct5y
    gc.collect()

    flag_r10_e = np.full((M, N), np.nan, dtype=np.float32)
    flag_fmv_e = np.full((M, N), np.nan, dtype=np.float32)
    flag_ps_e = np.full((M, N), np.nan, dtype=np.float32)
    flag_r1_e = np.full((M, N), np.nan, dtype=np.float32)
    flag_zt3d_e = np.zeros((M, N), dtype=np.float32)
    flag_fh_e = np.full((M, N), np.nan, dtype=np.float32)
    flag_mg5_e = np.full((M, N), np.nan, dtype=np.float32)
    sw2_vol20_med_e = np.full((M, N), np.nan, dtype=np.float32)

    ps_pit_e = ds["ps_pit_e"].copy()
    r1_e = ds["r1_e"].copy(); r10_e = ds["r10_e"].copy()
    zt3_e = ds["zt_3d_e"].copy(); vol20_e = ds["vol20_e"].copy()
    ds._lru.clear()
    for t_i in range(M):
        ok = listed_e[t_i] & (sw2_e[t_i] >= 0) & (sw2_e[t_i] < K2) & np.isfinite(fmv_e[t_i])
        if not ok.any():
            continue
        cols = np.flatnonzero(ok)
        s2_c = sw2_e[t_i, cols].astype(np.int32)
        fmv_c = fmv_e[t_i, cols]
        ord_f = np.argsort(-fmv_c, kind="mergesort")
        s2_s = s2_c[ord_f]
        cols_s = cols[ord_f]
        _, first_pos = np.unique(s2_s, return_index=True)
        ldr_idx = cols_s[first_pos]
        ldr_s2 = s2_s[first_pos]
        tb_r10 = np.full(K2 + 1, np.nan, dtype=np.float32); tb_r10[ldr_s2] = r10_e[t_i, ldr_idx]
        tb_fmv = np.full(K2 + 1, np.nan, dtype=np.float32); tb_fmv[ldr_s2] = fmv_e[t_i, ldr_idx]
        tb_ps = np.full(K2 + 1, np.nan, dtype=np.float32); tb_ps[ldr_s2] = ps_pit_e[t_i, ldr_idx]
        tb_r1 = np.full(K2 + 1, np.nan, dtype=np.float32); tb_r1[ldr_s2] = r1_e[t_i, ldr_idx]
        tb_zt = np.zeros(K2 + 1, dtype=np.float32); tb_zt[ldr_s2] = (zt3_e[t_i, ldr_idx] >= 2.0).astype(np.float32)
        tb_fh = np.full(K2 + 1, np.nan, dtype=np.float32); tb_fh[ldr_s2] = fh_cnt[t_i, ldr_idx]
        tb_mg = np.full(K2 + 1, np.nan, dtype=np.float32); tb_mg[ldr_s2] = mg_ratio5_e[t_i, ldr_idx]

        s2_row = s2_m[t_i]
        flag_r10_e[t_i] = tb_r10[s2_row]
        flag_fmv_e[t_i] = tb_fmv[s2_row]
        flag_ps_e[t_i] = tb_ps[s2_row]
        flag_r1_e[t_i] = tb_r1[s2_row]
        flag_zt3d_e[t_i] = tb_zt[s2_row]
        flag_fh_e[t_i] = tb_fh[s2_row]
        flag_mg5_e[t_i] = tb_mg[s2_row]

        v_ok = listed_e[t_i] & (sw2_e[t_i] >= 0) & (sw2_e[t_i] < K2) & np.isfinite(vol20_e[t_i])
        if v_ok.any():
            vc = np.flatnonzero(v_ok)
            s_ser = pd.Series(vol20_e[t_i, vc]).groupby(sw2_e[t_i, vc]).median()
            tb_v = np.full(K2 + 1, np.nan, dtype=np.float32)
            for k_s, val_s in s_ser.items():
                tb_v[int(k_s)] = float(val_s)
            sw2_vol20_med_e[t_i] = tb_v[s2_row]

    ds.put("flag_r10_e", flag_r10_e); ds.put("flag_fmv_e", flag_fmv_e); ds.put("flag_ps_e", flag_ps_e)
    ds.put("flag_r1_e", flag_r1_e); ds.put("flag_zt3d_e", flag_zt3d_e); ds.put("flag_fh_e", flag_fh_e)
    ds.put("flag_mg5_e", flag_mg5_e); ds.put("sw2_vol20_med_e", sw2_vol20_med_e)
    del flag_r10_e, flag_fmv_e, flag_ps_e, flag_r1_e, flag_zt3d_e, flag_fh_e, flag_mg5_e, sw2_vol20_med_e
    del fmv_e, ps_pit_e, r1_e, r10_e, zt3_e, vol20_e, fh_cnt, mg_ratio5_e, sw1_e, sw2_e, s2_m, listed_e, trad_e, ht_e
    gc.collect()
    check_mem("W2B_P3_Store2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", choices=("all", "store1", "store2", "b5", "b6", "b7"), default="all")
    ap.add_argument("--deps-dir", default="")
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None

    if args.stage == "all":
        deps_dir = Path(args.deps_dir) if args.deps_dir else Path(tempfile.mkdtemp(prefix="_tmp_w2b_p3_", dir=str(W2B_DIR)))
        deps_dir.mkdir(parents=True, exist_ok=True)
        try:
            base_cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", args.mode, "--out-dir", args.out_dir, "--deps-dir", str(deps_dir),
                "--t-start", str(args.t_start), "--t-end", str(args.t_end),
            ]
            if cutoff:
                base_cmd.extend(["--cutoff", cutoff])
            if args.keep_json:
                base_cmd.extend(["--keep-json", args.keep_json])
            keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
            need_b5 = (keep_names is None) or any(f.startswith("b5_") for f in keep_names)
            need_b6 = (keep_names is None) or any(f.startswith("b6_") for f in keep_names)
            need_b7 = (keep_names is None) or any(f.startswith("b7_") for f in keep_names)

            subprocess.run([*base_cmd, "--stage", "store1"], check=True)
            subprocess.run([*base_cmd, "--stage", "store2"], check=True)
            merged: list[dict] = []
            for st_nm, flag in [("b5", need_b5), ("b6", need_b6), ("b7", need_b7)]:
                if flag:
                    subprocess.run([*base_cmd, "--stage", st_nm], check=True)
                    rp = deps_dir / f"_reg_{st_nm}.json"
                    if rp.exists():
                        merged.extend(json.load(open(rp, encoding="utf-8")))
            if args.mode == "slice" and cutoff is None:
                with open(W2B_DIR / "_part3_manifest.json", "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
            print(f"[S2-W2B-Part3 DONE] {len(merged)} factors ({args.mode}, cutoff={cutoff or 'full'}) in {time.time()-t0:.1f}s", flush=True)
        finally:
            if not args.deps_dir:
                shutil.rmtree(deps_dir, ignore_errors=True)
        return

    assert args.deps_dir, "--deps-dir required"
    ctx = load_grid_context(cutoff=cutoff)
    out_idx = _build_out_idx(args, ctx)
    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode,
        out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx if args.mode == "slice" else None,
        keep_names=keep_names,
        cutoff_tag=ctx["cutoff"],
        i21_ev=ctx["i21_ev"],
        t_start=max(0, args.t_start) if args.mode == "cache_selected" else 0,
    )
    with DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2) as ds:
        if args.stage == "store1":
            _stage_store1(ctx, ds, out_idx)
        elif args.stage == "store2":
            _stage_store2(ctx, ds, out_idx)
        elif args.stage == "b5":
            build_domain5_hyp80(ctx, collector, ds)
        elif args.stage == "b6":
            build_domain6_defense(ctx, collector, ds)
        elif args.stage == "b7":
            build_domain7_antiretail_v3(ctx, collector, ds)
        if args.stage in ("b5", "b6", "b7"):
            with open(Path(args.deps_dir) / f"_reg_{args.stage}.json", "w", encoding="utf-8") as f:
                json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
