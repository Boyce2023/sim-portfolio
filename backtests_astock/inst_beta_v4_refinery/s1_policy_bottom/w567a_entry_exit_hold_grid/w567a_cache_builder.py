#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w567a_cache_builder.py
Builds strictly causal, ultra-low-RSS (<1.0 GB via open_memmap) mmap feature & execution cache
for W567A (Stage 5/6/7 Policy Bottom Entry/Exit/Hold Grid), plus 2024-12-31 truncation parity proof.
ZERO akshare, ZERO yfinance.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
P4_CACHE = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/p4_v21_final/_cache"
PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w567a_entry_exit_hold_grid"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _open_out(path: Path, shape: tuple[int, ...], dtype) -> np.ndarray:
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)


def build_cache(cache_dir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    codes = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt = np.load(W2B_RAW / "board_type.npy")

    i15 = int(np.searchsorted(dates_full, "2015-01-05"))
    i16 = int(np.searchsorted(dates_full, "2016-01-04"))
    t_end = int(np.searchsorted(dates_full, cutoff_date, side="right")) if cutoff_date else len(dates_full)
    dates_all = dates_full[:t_end]
    dates_ev = dates_all[i16:]
    T_all, T_ev, N = len(dates_all), len(dates_ev), len(codes)
    c2j = {str(c): j for j, c in enumerate(codes)}
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sw_vocab = json.load(f)
    n_sw2 = len(sw_vocab["sw2"])

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    ah_mm = np.load(W2B_RAW / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(W2B_RAW / "adj_low.npy", mmap_mode="r")
    op_raw_mm = np.load(W2B_RAW / "open_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    turn_mm = np.load(W2B_RAW / "turn.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")
    b1_mm = np.load(W2B_RAW / "buyable_T1.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    sw2_mm = np.load(W2B_RAW / "sw_l2.npy", mmap_mode="r")

    f32_names = [
        "adj_open", "adj_c_ff", "ret_1d", "ma5", "ma10", "ma20", "ma30",
        "turn_ratio_20", "clv", "dd60", "dd120", "mr40", "zt250", "amt20_yi", "amt_spk",
        "float_mv_yi",
    ]
    mats = {k: _open_out(cache_dir / f"{k}.npy", (T_ev, N), np.float32) for k in f32_names}
    buy_open = _open_out(cache_dir / "buyable_open.npy", (T_ev, N), bool)
    sell_open = _open_out(cache_dir / "sellable_open.npy", (T_ev, N), bool)
    is_st_ev = _open_out(cache_dir / "is_st.npy", (T_ev, N), bool)
    dl_ev = _open_out(cache_dir / "days_listed.npy", (T_ev, N), np.int64)
    sw2_ev = _open_out(cache_dir / "sw_l2.npy", (T_ev, N), sw2_mm.dtype)
    last_idx = np.full(N, -1, dtype=np.int32)

    is_20_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_all = int(np.searchsorted(dates_all, "2020-08-24"))

    sw2_sum = np.zeros((T_ev, n_sw2), dtype=np.float64)
    sw2_cnt = np.zeros((T_ev, n_sw2), dtype=np.int32)

    chunk = 500
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = np.array(ht_mm[:t_end, c0:c1], copy=True)
        ac_c = np.array(ac_mm[:t_end, c0:c1], copy=True)
        ao_c = np.array(ao_mm[:t_end, c0:c1], copy=True)
        ah_c = np.array(ah_mm[:t_end, c0:c1], copy=True)
        al_c = np.array(al_mm[:t_end, c0:c1], copy=True)
        opr_c = np.array(op_raw_mm[:t_end, c0:c1], copy=True)
        qf_c = np.array(qf_mm[:t_end, c0:c1], copy=True)
        amt_c = np.array(amt_mm[:t_end, c0:c1], copy=True)
        trn_c = np.array(turn_mm[:t_end, c0:c1], copy=True)
        r1_c = np.array(r1_mm[:t_end, c0:c1], copy=True)
        st_c = np.array(st_mm[:t_end, c0:c1], copy=True)
        b1_c = np.array(b1_mm[:t_end, c0:c1], copy=True)
        dl_c_ev = np.array(dl_mm[i16:t_end, c0:c1], copy=True)
        sw2_c_ev = np.array(sw2_mm[i16:t_end, c0:c1], copy=True)
        bt_c = bt[c0:c1]

        is_st_ev[:, c0:c1] = st_c[i16:]
        dl_ev[:, c0:c1] = dl_c_ev
        sw2_ev[:, c0:c1] = sw2_c_ev

        for j_loc in range(c1 - c0):
            nz = np.flatnonzero(ht_c[i16:, j_loc])
            if len(nz) > 0:
                last_idx[c0 + j_loc] = int(nz[-1])

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        df_ac = pd.DataFrame(ac_ff)
        ma5 = df_ac.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
        ma10 = df_ac.rolling(10, min_periods=10).mean().to_numpy(dtype=np.float32)
        ma20 = df_ac.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float32)
        ma30 = df_ac.rolling(30, min_periods=30).mean().to_numpy(dtype=np.float32)
        hi60 = df_ac.rolling(60, min_periods=20).max().to_numpy(dtype=np.float32)
        hi120 = df_ac.rolling(120, min_periods=40).max().to_numpy(dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r40_all = (ac_ff / np.vstack([np.full((40, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-40]]) - 1.0).astype(np.float32)
        mr40_p = pd.DataFrame(r40_all).shift(15).rolling(235, min_periods=40).max().to_numpy(dtype=np.float32)

        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        df_amt = pd.DataFrame(amt_tr)
        amt20 = df_amt.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt_med_p = df_amt.rolling(20, min_periods=10).median().shift(1).to_numpy(dtype=np.float32)
        amt_spk = (amt_c / np.maximum(amt_med_p, 1.0)).astype(np.float32)

        trn_tr = np.where(ht_c & (trn_c > 0), trn_c, np.nan).astype(np.float32)
        trn20_p = pd.DataFrame(trn_tr).rolling(20, min_periods=10).mean().shift(1).to_numpy(dtype=np.float32)
        trn_rat = (trn_c / np.maximum(trn20_p, 1e-6)).astype(np.float32)

        rng = np.maximum(ah_c - al_c, 1e-6)
        clv_c = np.where(ah_c > al_c + 1e-6, (ac_c - al_c) / rng, np.where(r1_c >= 0, 1.0, 0.0)).astype(np.float32)

        lim_zt = np.full((T_all, c1 - c0), 0.095, dtype=np.float32)
        lim_zt[:, is_20_kcb[c0:c1]] = 0.195
        if i20_all < T_all:
            lim_zt[i20_all:, is_cyb[c0:c1]] = 0.195
        lim_zt[:, bt_c == 2] = 0.292
        zt_c = (ht_c & (r1_c >= lim_zt)).astype(np.float32)
        zt250 = pd.DataFrame(zt_c).rolling(250, min_periods=20).sum().to_numpy(dtype=np.float32)

        lim_px = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
        lim_px[:, is_20_kcb[c0:c1]] = 0.20
        if i20_all < T_all:
            lim_px[i20_all:, is_cyb[c0:c1]] = 0.20
        lim_px[:, bt_c == 2] = 0.30
        lim_px = np.where((bt_c[None, :] == 0) & st_c, np.float32(0.05), lim_px)

        prev_ac = np.vstack([np.full((1, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-1]])
        prev_ref = prev_ac * qf_c
        dt_px = np.round(prev_ref * (1.0 - lim_px), 2)
        zt_px = np.round(prev_ref * (1.0 + lim_px), 2)
        yz_dn = (opr_c <= dt_px + 0.01)
        yz_up = (opr_c >= zt_px - 0.01)
        sell_c = ht_c & (opr_c > 0) & (~yz_dn)
        buy_open_t = ht_c & (opr_c > 0) & (~yz_up)
        b_open_c = np.zeros((T_all, c1 - c0), dtype=bool)
        b_open_c[:-1] = b1_c[:-1] & buy_open_t[1:]

        mats["adj_open"][:, c0:c1] = ao_c[i16:]
        mats["adj_c_ff"][:, c0:c1] = ac_ff[i16:]
        mats["ret_1d"][:, c0:c1] = r1_c[i16:]
        mats["ma5"][:, c0:c1] = ma5[i16:]
        mats["ma10"][:, c0:c1] = ma10[i16:]
        mats["ma20"][:, c0:c1] = ma20[i16:]
        mats["ma30"][:, c0:c1] = ma30[i16:]
        mats["turn_ratio_20"][:, c0:c1] = trn_rat[i16:]
        mats["clv"][:, c0:c1] = clv_c[i16:]
        mats["dd60"][:, c0:c1] = (ac_ff[i16:] / np.maximum(hi60[i16:], 1e-6) - 1.0).astype(np.float32)
        mats["dd120"][:, c0:c1] = (ac_ff[i16:] / np.maximum(hi120[i16:], 1e-6) - 1.0).astype(np.float32)
        mats["mr40"][:, c0:c1] = mr40_p[i16:]
        mats["zt250"][:, c0:c1] = zt250[i16:]
        mats["amt20_yi"][:, c0:c1] = (amt20[i16:] / 1e8).astype(np.float32)
        mats["amt_spk"][:, c0:c1] = amt_spk[i16:]
        mats["float_mv_yi"][:, c0:c1] = fmv_mm[i16:t_end, c0:c1]
        buy_open[:, c0:c1] = b_open_c[i16:]
        sell_open[:, c0:c1] = sell_c[i16:]

        valid_sw = ht_c[i16:] & (~st_c[i16:]) & (bt_c[None, :] != 2) & (dl_c_ev >= 60) & np.isfinite(r1_c[i16:])
        for ti in range(T_ev):
            cols_v = np.flatnonzero(valid_sw[ti] & (sw2_c_ev[ti] >= 0) & (sw2_c_ev[ti] < n_sw2))
            if len(cols_v):
                np.add.at(sw2_sum[ti], sw2_c_ev[ti, cols_v], r1_c[i16 + ti, cols_v].astype(np.float64))
                np.add.at(sw2_cnt[ti], sw2_c_ev[ti, cols_v], 1)

        del ht_c, ac_c, ao_c, ah_c, al_c, opr_c, qf_c, amt_c, trn_c, r1_c, st_c, b1_c, dl_c_ev, sw2_c_ev
        del ac_ff, df_ac, ma5, ma10, ma20, ma30, hi60, hi120, r40_all, mr40_p
        del amt_tr, df_amt, amt20, amt_med_p, amt_spk, trn_tr, trn20_p, trn_rat, clv_c, lim_zt, zt_c, zt250
        del lim_px, prev_ac, prev_ref, dt_px, zt_px, yz_dn, yz_up, sell_c, buy_open_t, b_open_c
        gc.collect()

    for m in mats.values():
        m.flush()
    mats.clear()
    buy_open.flush(); sell_open.flush(); is_st_ev.flush(); dl_ev.flush(); sw2_ev.flush()
    del buy_open, sell_open, is_st_ev, dl_ev, sw2_ev
    gc.collect()

    sw2_ret = np.where(sw2_cnt > 0, sw2_sum / np.maximum(sw2_cnt, 1), 0.0).astype(np.float32)
    sw2_idx = np.ones((T_ev, n_sw2), dtype=np.float32) * 100.0
    for ti in range(1, T_ev):
        sw2_idx[ti] = sw2_idx[ti - 1] * (1.0 + sw2_ret[ti])
    sw2_ma10 = pd.DataFrame(sw2_idx).rolling(10, min_periods=5).mean().to_numpy(dtype=np.float32)
    sw2_ma20 = pd.DataFrame(sw2_idx).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    np.save(cache_dir / "last_trade_idx.npy", last_idx)
    np.save(cache_dir / "sw2_ret.npy", sw2_ret)
    np.save(cache_dir / "sw2_cnt.npy", sw2_cnt)
    np.save(cache_dir / "sw2_idx.npy", sw2_idx)
    np.save(cache_dir / "sw2_ma10.npy", sw2_ma10)
    np.save(cache_dir / "sw2_ma20.npy", sw2_ma20)
    del sw2_ret, sw2_cnt, sw2_idx, sw2_ma10, sw2_ma20
    gc.collect()

    # PIT Unprofitable STAR (-U/-UW)
    u_file = P4_CACHE / ("pit_unprofitable_star_20241231.npy" if cutoff_date == "2024-12-31" else "pit_unprofitable_star.npy")
    pit_u_mm = np.load(u_file, mmap_mode="r")
    pit_u_out = _open_out(cache_dir / "pit_u.npy", (T_ev, N), np.int8)
    pit_u_out[:] = pit_u_mm[i16 - i15 : t_end - i15]
    pit_u_out.flush()
    del pit_u_out, pit_u_mm
    gc.collect()

    # Strictly PIT Top-50 PM (prev_year_top50_pit ONLY)
    pm = pd.read_parquet(PM_PARQ)
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["c6"] = pm["stock_code"].astype(str).str.zfill(6)
    pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        pm = pm[pm["avail"] <= cutoff_date].copy()
    pm = pm.sort_values(["avail", "quarter", "c6"]).reset_index(drop=True)
    pm_q_list = [(av, qtr, g) for (av, qtr), g in pm.groupby(["avail", "quarter"], sort=True)]

    pm_max4q = _open_out(cache_dir / "pm_max4q.npy", (T_ev, N), np.float32)
    pm_wt = _open_out(cache_dir / "pm_wt.npy", (T_ev, N), np.float32)
    pm_max4q[:] = 0.0
    pm_wt[:] = 0.0
    q_hold_vecs, q_wt_vecs, q_avail_dates = [], [], [x[0] for x in pm_q_list]
    for _, _, grp in pm_q_list:
        hv = np.zeros(N, dtype=np.float32)
        wv = np.zeros(N, dtype=np.float32)
        for r in grp.itertuples(index=False):
            j = c2j.get(r.c6)
            if j is not None:
                hv[j] = float(r.n_top_pm_hold)
                wv[j] = float(r.sum_nav_weight)
        q_hold_vecs.append(hv)
        q_wt_vecs.append(wv)
    if q_avail_dates:
        av_idx = np.searchsorted(dates_ev, np.array(q_avail_dates, dtype="<U10"), side="left")
        for qi in range(len(q_avail_dates)):
            s_i = int(av_idx[qi])
            e_i = int(av_idx[qi + 1]) if qi + 1 < len(q_avail_dates) else T_ev
            if s_i < T_ev and e_i > s_i:
                max_hv = np.max(np.vstack(q_hold_vecs[max(0, qi - 3) : qi + 1]), axis=0)
                pm_max4q[s_i:e_i] = max_hv[None, :]
                pm_wt[s_i:e_i] = q_wt_vecs[qi][None, :]
    pm_max4q.flush(); pm_wt.flush()
    del pm, pm_q_list, q_hold_vecs, q_wt_vecs, pm_max4q, pm_wt
    gc.collect()

    # PIT Fund Holdings
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str.zfill(6)
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        fh = fh[fh["avail"] <= cutoff_date].copy()
    fh = fh.sort_values(["c6", "avail", "report_date"]).reset_index(drop=True)
    fund_cnt = _open_out(cache_dir / "fund_cnt.npy", (T_ev, N), np.float32)
    fund_cnt[:] = 0.0
    for c6, grp in fh.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        avs = grp["avail"].to_numpy("<U10")
        vals = grp["fund_cnt"].fillna(0).to_numpy(dtype=np.float32)
        idxs = np.searchsorted(dates_ev, avs, side="left")
        for k in range(len(idxs)):
            s_i = int(idxs[k])
            e_i = int(idxs[k + 1]) if k + 1 < len(idxs) else T_ev
            if s_i < T_ev and e_i > s_i:
                fund_cnt[s_i:e_i, j] = vals[k]
    fund_cnt.flush()
    del fh, fund_cnt
    gc.collect()

    # PIT Fundamentals (rev_yoy, np_yoy)
    fn = pd.read_parquet(DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", columns=["SECURITY_CODE", "NOTICE_DATE", "REPORTDATE", "YSTZ", "SJLTZ"])
    fn["c6"] = fn["SECURITY_CODE"].astype(str).str.zfill(6)
    fn["ntc"] = pd.to_datetime(fn["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        fn = fn[fn["ntc"] <= cutoff_date].copy()
    fn = fn.sort_values(["c6", "ntc", "REPORTDATE"]).reset_index(drop=True)
    rev_yoy = _open_out(cache_dir / "rev_yoy.npy", (T_ev, N), np.float32)
    np_yoy = _open_out(cache_dir / "np_yoy.npy", (T_ev, N), np.float32)
    rev_yoy[:] = np.nan
    np_yoy[:] = np.nan
    for c6, grp in fn.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        ntcs = grp["ntc"].to_numpy("<U10")
        rv = pd.to_numeric(grp["YSTZ"], errors="coerce").to_numpy(dtype=np.float32)
        nv = pd.to_numeric(grp["SJLTZ"], errors="coerce").to_numpy(dtype=np.float32)
        idxs = np.searchsorted(dates_ev, ntcs, side="left")
        for k in range(len(idxs)):
            s_i = int(idxs[k])
            e_i = int(idxs[k + 1]) if k + 1 < len(idxs) else T_ev
            if s_i < T_ev and e_i > s_i:
                rev_yoy[s_i:e_i, j] = rv[k]
                np_yoy[s_i:e_i, j] = nv[k]
    rev_yoy.flush(); np_yoy.flush()
    del fn, rev_yoy, np_yoy
    gc.collect()

    # PIT Preannounce Neg
    ep = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
    ep["c6"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
    ep["ntc"] = pd.to_datetime(ep["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        ep = ep[ep["ntc"] <= cutoff_date].copy()
    ep["is_neg"] = ep["PREDICT_TYPE"].isin(["预减", "首亏", "增亏", "续亏"]).astype(np.int8)
    ep = ep.sort_values(["c6", "ntc"]).reset_index(drop=True)
    preann_neg = _open_out(cache_dir / "preann_neg.npy", (T_ev, N), np.int8)
    preann_neg[:] = 0
    for c6, grp in ep.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        ntcs = grp["ntc"].to_numpy("<U10")
        ineg = grp["is_neg"].to_numpy(dtype=np.int8)
        for k in range(len(ntcs)):
            if ineg[k] == 1:
                s_i = int(np.searchsorted(dates_ev, str(ntcs[k]), side="left"))
                end_dt = (pd.Timestamp(str(ntcs[k])) + pd.Timedelta(days=120)).strftime("%Y-%m-%d")
                e_i = int(np.searchsorted(dates_ev, end_dt, side="right"))
                if s_i < T_ev and e_i > s_i:
                    preann_neg[s_i:e_i, j] = 1
    preann_neg.flush()
    del ep, preann_neg
    gc.collect()

    # KPL Fintech concept first appearance
    is_kpl_ft = _open_out(cache_dir / "is_kpl_ft.npy", (T_ev, N), np.int8)
    is_kpl_ft[:] = 0
    kpl_kw = ("互联网金融", "金融科技", "券商", "跨境支付")
    kp_path = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
    if kp_path.exists():
        first_ft = {}
        with open(kp_path, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                if cutoff_date is not None and dt > cutoff_date:
                    continue
                for pl in obj.get("plates", []):
                    pname = str(pl.get("plate", ""))
                    if any(kw in pname for kw in kpl_kw):
                        for st in pl.get("stocks", []):
                            if isinstance(st, list) and len(st) >= 1:
                                c6 = str(st[0]).zfill(6)
                                if c6 not in first_ft or dt < first_ft[c6]:
                                    first_ft[c6] = dt
        for c6, dt in first_ft.items():
            j = c2j.get(c6)
            if j is not None:
                s_i = int(np.searchsorted(dates_ev, dt, side="left"))
                if s_i < T_ev:
                    is_kpl_ft[s_i:, j] = 1
    is_kpl_ft.flush()
    del is_kpl_ft
    gc.collect()

    meta = {
        "cutoff_date": cutoff_date or str(dates_ev[-1]),
        "T_ev": int(T_ev),
        "N": int(N),
        "dates_ev": dates_ev.tolist(),
        "codes": codes.tolist(),
        "tickers": tickers.tolist(),
        "bt": bt.tolist(),
        "sw2_names": sw_vocab["sw2"],
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(cache_dir / "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"[W567A Cache] cutoff={cutoff_date} | shape=({T_ev},{N}) | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return meta


def verify_cache_truncation() -> dict:
    full_dir = OUT_DIR / "_cache"
    trun_dir = OUT_DIR / "_cache_trunc24"
    if trun_dir.exists():
        shutil.rmtree(trun_dir)
    meta_full = build_cache(full_dir, cutoff_date=None)
    meta_trun = build_cache(trun_dir, cutoff_date="2024-12-31")

    T_tr = meta_trun["T_ev"]
    assert meta_full["dates_ev"][:T_tr] == meta_trun["dates_ev"], "Date mismatch!"
    assert meta_full["codes"] == meta_trun["codes"], "Code mismatch!"

    check_files = [
        "adj_open.npy", "adj_c_ff.npy", "ret_1d.npy", "ma5.npy", "ma10.npy", "ma20.npy", "ma30.npy",
        "turn_ratio_20.npy", "clv.npy", "dd60.npy", "dd120.npy", "mr40.npy", "zt250.npy",
        "amt20_yi.npy", "amt_spk.npy", "float_mv_yi.npy", "buyable_open.npy", "sellable_open.npy",
        "is_st.npy", "days_listed.npy", "sw_l2.npy", "sw2_ret.npy", "sw2_cnt.npy",
        "sw2_idx.npy", "sw2_ma10.npy", "sw2_ma20.npy", "pit_u.npy",
        "pm_max4q.npy", "pm_wt.npy", "fund_cnt.npy", "rev_yoy.npy", "np_yoy.npy",
        "preann_neg.npy", "is_kpl_ft.npy",
    ]
    max_diff = 0.0
    nan_mismatches = 0
    bad = {}
    for fn in check_files:
        af = np.load(full_dir / fn, mmap_mode="r")
        at = np.load(trun_dir / fn, mmap_mode="r")
        r_lim = (T_tr - 1) if fn == "buyable_open.npy" else T_tr
        d_file = 0.0
        nm_file = 0
        # Row-chunk compare to keep RSS low
        for r0 in range(0, r_lim, 500):
            r1 = min(r_lim, r0 + 500)
            a = np.asarray(af[r0:r1], dtype=np.float64)
            b = np.asarray(at[r0:r1], dtype=np.float64)
            nm = int(np.sum(np.isnan(a) != np.isnan(b)))
            nm_file += nm
            fin = np.isfinite(a) & np.isfinite(b)
            d = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
            d_file = max(d_file, d)
            del a, b
        nan_mismatches += nm_file
        max_diff = max(max_diff, d_file)
        if nm_file > 0 or d_file > 0.0:
            bad[fn] = {"nan_mismatch": nm_file, "max_abs_diff": d_file}
        del af, at

    shutil.rmtree(trun_dir, ignore_errors=True)
    assert max_diff == 0.0 and nan_mismatches == 0, f"TRUNCATION LEAK: {bad}"
    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows_checked": T_tr,
        "arrays_checked": len(check_files),
        "nan_mismatches": nan_mismatches,
        "max_abs_diff": max_diff,
        "bad_arrays": bad,
        "cache_peak_rss_mb": rss_mb(),
        "status": "PASS",
    }
    print(f"[W567A Cache Truncation PASS] {len(check_files)} arrays x {T_tr} days | max_abs_diff={max_diff} | RSS={rss_mb()} MB", flush=True)
    return proof


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proof = verify_cache_truncation()
    with open(OUT_DIR / "cache_trunc_20241231_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
