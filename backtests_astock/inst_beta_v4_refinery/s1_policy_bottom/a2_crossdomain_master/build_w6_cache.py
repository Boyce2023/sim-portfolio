#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_w6_cache.py
Builds strictly causal, low-RSS (<1.8 GB), 2024-12-31 truncation-verified
Wave 6 Sniper Blow-Off Exit & Shakeout Shield arrays in `a2_crossdomain_master/_w6_cache/`
aligned to (T_ev, N) = (2647, 5828):
  - turn, amt_ratio_20d, atr20, hi20, upper_shadow_pct, close_off_high_pct
  - ret_10d, ret_20d, ret_30d, ret_60d
  - xq_cnt_5d, xq_surge_5v60 (xueqiu_posts created_time_str <= T 15:00:00, ?mode=ro)
  - gb_cnt_5d, gb_euph_ratio_5d, gb_surge_1v60, gb_surge_5v60 (guba_posts pub_time <= T 15:00:00, ?mode=ro)
  - pm_n_hold, pm_sum_weight, pm_weight_chg_pp (prev_year_top50_pit ONLY, pit_avail_date <= T)
  - gm_q_qoq, contract_liab_qoq_pit (a_three_statements_pit NOTICE_DATE < T, YTD de-cumulated)
  - open_board_count, late_seal_1400, seal_ratio_vs_prev_zt (zt_micro_tape trade_date <= T, ?mode=ro)
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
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
PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
A2M_DIR = S1_DIR / "a2_crossdomain_master"
W6_CACHE = A2M_DIR / "_w6_cache"

RX_EUPH = re.compile(
    r"翻倍|起飞|主升|满仓|涨停|发财|暴涨|连板|龙头|十倍|牛市|梭哈|爆发|大肉|吃肉|冲锋|新高|必涨|稳了|加仓|抢筹|妖股|板了|牛股|大涨"
)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _open_mm(path: Path, shape: tuple[int, int], dtype) -> np.ndarray:
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)


def _get_axes(cutoff_date: str | None):
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    codes = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    i16 = int(np.searchsorted(dates_full, "2016-01-04"))
    t_end = int(np.searchsorted(dates_full, cutoff_date, side="right")) if cutoff_date else len(dates_full)
    dates_all = dates_full[:t_end]
    dates_ev = dates_all[i16:]
    T_all, T_ev, N = len(dates_all), len(dates_ev), len(codes)
    eff_cutoff = cutoff_date or str(dates_ev[-1])
    c2j = {str(c): j for j, c in enumerate(codes)}
    d2i_ev = {str(d): i for i, d in enumerate(dates_ev)}
    return i16, t_end, dates_all, dates_ev, T_all, T_ev, N, eff_cutoff, c2j, d2i_ev


def build_w6_cache(out_dir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    i16, t_end, dates_all, dates_ev, T_all, T_ev, N, eff_cutoff, c2j, d2i_ev = _get_axes(cutoff_date)

    # 1. Price/Tape Microstructure (strictly <= t_end)
    turn_mm = np.load(W2B_RAW / "turn.npy", mmap_mode="r")
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ah_mm = np.load(W2B_RAW / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(W2B_RAW / "adj_low.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")

    turn_ev = _open_mm(out_dir / "turn.npy", (T_ev, N), np.float32)
    amt_rat_ev = _open_mm(out_dir / "amt_ratio_20d.npy", (T_ev, N), np.float32)
    ret10_ev = _open_mm(out_dir / "ret_10d.npy", (T_ev, N), np.float32)
    ret20_ev = _open_mm(out_dir / "ret_20d.npy", (T_ev, N), np.float32)
    ret30_ev = _open_mm(out_dir / "ret_30d.npy", (T_ev, N), np.float32)
    ret60_ev = _open_mm(out_dir / "ret_60d.npy", (T_ev, N), np.float32)
    atr20_ev = _open_mm(out_dir / "atr20.npy", (T_ev, N), np.float32)
    hi20_ev = _open_mm(out_dir / "hi20.npy", (T_ev, N), np.float32)
    ush_ev = _open_mm(out_dir / "upper_shadow_pct.npy", (T_ev, N), np.float32)

    chunk = 500
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = np.array(ht_mm[:t_end, c0:c1], dtype=bool)
        tr_c = np.array(turn_mm[i16:t_end, c0:c1], dtype=np.float32)
        turn_ev[:, c0:c1] = np.where(ht_c[i16:], tr_c, 0.0).astype(np.float32)

        amt_c = np.where(ht_c & (np.array(amt_mm[:t_end, c0:c1], dtype=np.float32) > 0),
                         np.array(amt_mm[:t_end, c0:c1], dtype=np.float32), np.nan)
        amt_m20_lag = pd.DataFrame(amt_c).rolling(20, min_periods=10).mean().shift(1).to_numpy(dtype=np.float32)
        amt_rat_ev[:, c0:c1] = np.where(
            np.isfinite(amt_c[i16:]) & np.isfinite(amt_m20_lag[i16:]) & (amt_m20_lag[i16:] > 1e4),
            amt_c[i16:] / np.maximum(amt_m20_lag[i16:], 1e4),
            np.nan,
        ).astype(np.float32)
        del amt_c, amt_m20_lag

        ac_c = np.where(ht_c, np.array(ac_mm[:t_end, c0:c1], dtype=np.float32), np.nan)
        ac_ff = pd.DataFrame(ac_c).ffill().to_numpy(dtype=np.float32)
        for k, out_arr in ((10, ret10_ev), (20, ret20_ev), (30, ret30_ev), (60, ret60_ev)):
            prev_k = np.vstack([np.full((k, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-k]])
            rk = np.where(np.isfinite(prev_k) & (prev_k > 0) & np.isfinite(ac_ff), ac_ff / np.maximum(prev_k, 1e-6) - 1.0, np.nan)
            out_arr[:, c0:c1] = rk[i16:].astype(np.float32)

        ah_c = np.where(ht_c, np.array(ah_mm[:t_end, c0:c1], dtype=np.float32), np.nan)
        al_c = np.where(ht_c, np.array(al_mm[:t_end, c0:c1], dtype=np.float32), np.nan)
        ao_c = np.where(ht_c, np.array(ao_mm[:t_end, c0:c1], dtype=np.float32), np.nan)

        prev_c = np.vstack([np.full((1, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-1]])
        tr_rng = np.fmax(ah_c - al_c, np.fmax(np.abs(ah_c - prev_c), np.abs(al_c - prev_c)))
        atr20_all = pd.DataFrame(tr_rng).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        hi20_all = pd.DataFrame(ah_c).rolling(20, min_periods=5).max().to_numpy(dtype=np.float32)
        atr20_ev[:, c0:c1] = atr20_all[i16:]
        hi20_ev[:, c0:c1] = hi20_all[i16:]

        body_top = np.maximum(ao_c[i16:], ac_c[i16:])
        ush_ev[:, c0:c1] = np.where(
            np.isfinite(ah_c[i16:]) & np.isfinite(body_top) & (ac_c[i16:] > 0),
            np.maximum(0.0, ah_c[i16:] - body_top) / np.maximum(ac_c[i16:], 1e-6),
            0.0,
        ).astype(np.float32)

        del ht_c, tr_c, ac_c, ac_ff, ah_c, al_c, ao_c, prev_c, tr_rng, atr20_all, hi20_all, body_top

    for mm in (turn_ev, amt_rat_ev, ret10_ev, ret20_ev, ret30_ev, ret60_ev, atr20_ev, hi20_ev, ush_ev):
        mm.flush()
    del turn_mm, ht_mm, ac_mm, ah_mm, al_mm, ao_mm, amt_mm
    del turn_ev, amt_rat_ev, ret10_ev, ret20_ev, ret30_ev, ret60_ev, atr20_ev, hi20_ev, ush_ev
    gc.collect()

    # 2. Top-50 PM Quarterly Consensus (STRICTLY prev_year_top50_pit, pit_avail_date <= T)
    pm_n_hold = _open_mm(out_dir / "pm_n_hold.npy", (T_ev, N), np.int16)
    pm_sum_wt = _open_mm(out_dir / "pm_sum_weight.npy", (T_ev, N), np.float32)
    pm_wt_chg = _open_mm(out_dir / "pm_weight_chg_pp.npy", (T_ev, N), np.float32)
    pm_n_hold[:] = 0
    pm_sum_wt[:] = 0.0
    pm_wt_chg[:] = 0.0

    pm = pd.read_parquet(
        PM_PARQ,
        columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "sum_nav_weight", "sum_weight_chg_pp"],
    )
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    pm = pm[pm["avail"] <= eff_cutoff].copy()
    pm["j"] = pm["stock_code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    pm = pm[pm["j"] >= 0].sort_values(["avail", "quarter"]).reset_index(drop=True)

    av_list = sorted(pm["avail"].unique())
    av_eis = [int(np.searchsorted(dates_ev, av, side="left")) for av in av_list]
    pm_by_av = {av: g for av, g in pm.groupby("avail", sort=False)}
    for idx_a, (av, s_i) in enumerate(zip(av_list, av_eis)):
        if s_i >= T_ev:
            continue
        e_i = min(av_eis[idx_a + 1] if (idx_a + 1 < len(av_eis)) else T_ev, T_ev)
        if e_i <= s_i:
            continue
        g = pm_by_av[av]
        js = g["j"].to_numpy(np.int32)
        pm_n_hold[s_i:e_i, js] = g["n_top_pm_hold"].fillna(0).to_numpy(np.int16)[None, :]
        pm_sum_wt[s_i:e_i, js] = g["sum_nav_weight"].fillna(0.0).to_numpy(np.float32)[None, :]
        pm_wt_chg[s_i:e_i, js] = g["sum_weight_chg_pp"].fillna(0.0).to_numpy(np.float32)[None, :]
    pm_n_hold.flush(); pm_sum_wt.flush(); pm_wt_chg.flush()
    del pm, pm_by_av, pm_n_hold, pm_sum_wt, pm_wt_chg
    gc.collect()

    # 3. Three-Statement Single-Quarter De-Cumulated GM QoQ & Contract Liab QoQ (NOTICE_DATE < T)
    gm_q_qoq = _open_mm(out_dir / "gm_q_qoq.npy", (T_ev, N), np.float32)
    cl_qoq_pit = _open_mm(out_dir / "contract_liab_qoq_pit.npy", (T_ev, N), np.float32)
    gm_q_qoq[:] = np.nan
    cl_qoq_pit[:] = np.nan

    f3 = pd.read_parquet(
        DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "OPERATE_INCOME", "OPERATE_COST", "contract_liab_eff"],
    )
    f3["ntc"] = pd.to_datetime(f3["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    f3 = f3[f3["ntc"] <= eff_cutoff].copy()
    f3["j"] = f3["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    f3 = f3[f3["j"] >= 0].copy()
    f3["rdate"] = f3["report_date"].astype(str).str[:10]
    f3["fyear"] = f3["rdate"].str[:4].astype(np.int32)
    f3["q_mo"] = f3["rdate"].str[5:7]
    f3["q_idx"] = f3["fyear"] * 4 + f3["q_mo"].map({"03": 0, "06": 1, "09": 2, "12": 3}).fillna(-1).astype(np.int32)
    f3 = f3[f3["q_idx"] >= 0].sort_values(["j", "rdate", "ntc"]).reset_index(drop=True)

    js_f3 = f3["j"].to_numpy(np.int32)
    ntcs_f3 = f3["ntc"].to_numpy("<U10")
    qis_f3 = f3["q_idx"].to_numpy(np.int32)
    qm_f3 = f3["q_mo"].to_numpy("<U2")
    rev_f3 = pd.to_numeric(f3["OPERATE_INCOME"], errors="coerce").to_numpy(np.float64)
    cst_f3 = pd.to_numeric(f3["OPERATE_COST"], errors="coerce").to_numpy(np.float64)
    cl_f3 = pd.to_numeric(f3["contract_liab_eff"], errors="coerce").to_numpy(np.float64)
    ei_f3 = np.searchsorted(dates_ev, ntcs_f3, side="right").astype(np.int32)

    brk = np.flatnonzero(js_f3[1:] != js_f3[:-1]) + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [len(js_f3)]))

    for s, e in zip(starts, ends):
        j_v = int(js_f3[s])
        sub_ord = np.lexsort((qis_f3[s:e], ei_f3[s:e]))
        ytd_by_q: dict[int, tuple[float, float]] = {}
        gm_by_q: dict[int, float] = {}
        cl_by_q: dict[int, float] = {}
        events_j = []
        for idx_k in sub_ord:
            p = s + int(idx_k)
            ei_v = int(ei_f3[p])
            qi = int(qis_f3[p])
            qm = str(qm_f3[p])
            rv, cs, clv = rev_f3[p], cst_f3[p], cl_f3[p]
            if np.isfinite(rv) and np.isfinite(cs):
                ytd_by_q[qi] = (rv, cs)
            if np.isfinite(clv):
                cl_by_q[qi] = clv
            if qm == "03":
                rq, cq = rv, cs
            else:
                prev_ytd = ytd_by_q.get(qi - 1)
                if prev_ytd is not None and np.isfinite(rv) and np.isfinite(cs):
                    rq = rv - prev_ytd[0]
                    cq = cs - prev_ytd[1]
                else:
                    rq, cq = np.nan, np.nan
            gm_cur = ((rq - cq) / rq) if (np.isfinite(rq) and np.isfinite(cq) and rq > 1e4) else np.nan
            if np.isfinite(gm_cur):
                gm_by_q[qi] = gm_cur
            gm_prev = gm_by_q.get(qi - 1, np.nan)
            gm_qoq_val = (gm_cur - gm_prev) if (np.isfinite(gm_cur) and np.isfinite(gm_prev)) else np.nan
            cl_prev = cl_by_q.get(qi - 1, np.nan)
            cl_qoq_val = (clv / cl_prev - 1.0) if (np.isfinite(clv) and np.isfinite(cl_prev) and cl_prev > 1e4) else np.nan
            if ei_v < T_ev:
                events_j.append((ei_v, gm_qoq_val, cl_qoq_val))
        for k in range(len(events_j)):
            s_i = events_j[k][0]
            e_i = events_j[k + 1][0] if (k + 1 < len(events_j)) else T_ev
            if e_i > s_i:
                if np.isfinite(events_j[k][1]):
                    gm_q_qoq[s_i:e_i, j_v] = np.float32(events_j[k][1])
                if np.isfinite(events_j[k][2]):
                    cl_qoq_pit[s_i:e_i, j_v] = np.float32(events_j[k][2])

    gm_q_qoq.flush(); cl_qoq_pit.flush()
    del f3, js_f3, ntcs_f3, qis_f3, qm_f3, rev_f3, cst_f3, cl_f3, ei_f3, gm_q_qoq, cl_qoq_pit
    gc.collect()

    # 4. ZT Micro Tape (?mode=ro)
    obc_mm = _open_mm(out_dir / "open_board_count.npy", (T_ev, N), np.int8)
    late_mm = _open_mm(out_dir / "late_seal_1400.npy", (T_ev, N), np.int8)
    srat_mm = _open_mm(out_dir / "seal_ratio_vs_prev_zt.npy", (T_ev, N), np.float32)
    obc_mm[:] = 0; late_mm[:] = 0; srat_mm[:] = np.nan

    con_zt = sqlite3.connect(f"file:{DATA_DIR / 'zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    zt_df = pd.read_sql(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count "
        "FROM zt_micro_tape WHERE trade_date <= ? ORDER BY trade_date",
        con_zt, params=(eff_cutoff,),
    )
    con_zt.close()
    zt_df["j"] = zt_df["sec_code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    zt_df["ti"] = zt_df["trade_date"].map(d2i_ev).fillna(-1).astype(np.int32)
    zt_df = zt_df[(zt_df["j"] >= 0) & (zt_df["ti"] >= 0)].sort_values(["j", "ti"]).reset_index(drop=True)

    prev_seal = np.full(N, np.nan, dtype=np.float64)
    for r in zt_df.itertuples(index=False):
        ti, j = int(r.ti), int(r.j)
        obc_v = r.open_board_count
        obc_mm[ti, j] = 1 if (obc_v is not None and np.isfinite(obc_v) and float(obc_v) >= 1.0) else 0
        if str(r.first_seal_time or "") >= "14:00:00":
            late_mm[ti, j] = 1
        sa = float(r.seal_amount) if (r.seal_amount is not None and np.isfinite(r.seal_amount)) else np.nan
        if np.isfinite(sa) and sa > 0:
            if np.isfinite(prev_seal[j]) and prev_seal[j] > 0:
                srat_mm[ti, j] = np.float32(sa / prev_seal[j])
            prev_seal[j] = sa
    obc_mm.flush(); late_mm.flush(); srat_mm.flush()
    del zt_df, prev_seal, obc_mm, late_mm, srat_mm
    gc.collect()

    # 5. Xueqiu & Guba (strictly created_time_str / pub_time <= T 15:00:00, NEVER d1_date, ?mode=ro)
    xq_d_cnt = np.zeros((T_ev, N), dtype=np.float32)
    gb_d_cnt = np.zeros((T_ev, N), dtype=np.float32)
    gb_d_euph = np.zeros((T_ev, N), dtype=np.float32)

    con_xq = sqlite3.connect(f"file:{DATA_DIR / 'xueqiu_guba_5y_pit.db'}?mode=ro", uri=True)
    con_xq.execute("PRAGMA cache_size = -16384")
    con_xq.execute("PRAGMA temp_store = MEMORY")

    cur_x = con_xq.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts "
        "WHERE created_time_str >= '2016-01-01' AND substr(created_time_str,1,10) <= ?",
        (eff_cutoff,),
    )
    while True:
        xb = cur_x.fetchmany(30000)
        if not xb:
            break
        d_part = np.array([str(r[1] or "")[:10] for r in xb], dtype="<U10")
        h_part = np.array([str(r[1] or "")[11:19] for r in xb], dtype="<U8")
        idx_l = np.searchsorted(dates_ev, d_part, side="left")
        idx_r = np.searchsorted(dates_ev, d_part, side="right")
        ti_x = np.where(h_part > "15:00:00", idx_r, idx_l)
        j_x = np.array([c2j.get(str(r[0] or "").strip().zfill(6), -1) for r in xb], dtype=np.int32)
        ok_x = (ti_x < T_ev) & (j_x >= 0)
        if np.any(ok_x):
            np.add.at(xq_d_cnt, (ti_x[ok_x], j_x[ok_x]), 1.0)

    rx_euph_search = RX_EUPH.search
    cur_g = con_xq.execute(
        "SELECT sec_code, pub_time, title FROM guba_posts "
        "WHERE pub_time >= '2020-06-01' AND substr(pub_time,1,10) <= ?",
        (eff_cutoff,),
    )
    while True:
        gb = cur_g.fetchmany(50000)
        if not gb:
            break
        d_part = np.array([str(r[1] or "")[:10] for r in gb], dtype="<U10")
        h_part = np.array([str(r[1] or "")[11:19] for r in gb], dtype="<U8")
        idx_l = np.searchsorted(dates_ev, d_part, side="left")
        idx_r = np.searchsorted(dates_ev, d_part, side="right")
        ti_g = np.where(h_part > "15:00:00", idx_r, idx_l)
        j_g = np.array([c2j.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
        eu_g = np.array([bool(rx_euph_search(str(r[2] or ""))) for r in gb], dtype=bool)
        ok_g = (ti_g < T_ev) & (j_g >= 0)
        if np.any(ok_g):
            np.add.at(gb_d_cnt, (ti_g[ok_g], j_g[ok_g]), 1.0)
            ok_e = ok_g & eu_g
            if np.any(ok_e):
                np.add.at(gb_d_euph, (ti_g[ok_e], j_g[ok_e]), 1.0)
    con_xq.close()

    xq_cnt_5d = _open_mm(out_dir / "xq_cnt_5d.npy", (T_ev, N), np.int16)
    xq_surge_5v60 = _open_mm(out_dir / "xq_surge_5v60.npy", (T_ev, N), np.float32)
    gb_cnt_5d = _open_mm(out_dir / "gb_cnt_5d.npy", (T_ev, N), np.int16)
    gb_euph_ratio_5d = _open_mm(out_dir / "gb_euph_ratio_5d.npy", (T_ev, N), np.float32)
    gb_surge_1v60 = _open_mm(out_dir / "gb_surge_1v60.npy", (T_ev, N), np.float32)
    gb_surge_5v60 = _open_mm(out_dir / "gb_surge_5v60.npy", (T_ev, N), np.float32)

    lo5 = np.maximum(0, np.arange(T_ev) - 4)
    lo60 = np.maximum(0, np.arange(T_ev) - 59)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        sub_x = xq_d_cnt[:, c0:c1].astype(np.float64)
        cs_x = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub_x, axis=0)])
        x5 = cs_x[1:] - cs_x[lo5]
        x60_lag = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), (cs_x[1:] - cs_x[lo60])[:-1]])
        xq_cnt_5d[:, c0:c1] = np.clip(np.round(x5), 0, 32000).astype(np.int16)
        xq_surge_5v60[:, c0:c1] = ((x5 / 5.0) / np.maximum(x60_lag / 60.0, 0.05)).astype(np.float32)

        sub_g = gb_d_cnt[:, c0:c1].astype(np.float64)
        cs_g = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub_g, axis=0)])
        g5 = cs_g[1:] - cs_g[lo5]
        g60_lag = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), (cs_g[1:] - cs_g[lo60])[:-1]])

        sub_e = gb_d_euph[:, c0:c1].astype(np.float64)
        cs_e = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub_e, axis=0)])
        e5 = cs_e[1:] - cs_e[lo5]

        gb_cnt_5d[:, c0:c1] = np.clip(np.round(g5), 0, 32000).astype(np.int16)
        gb_euph_ratio_5d[:, c0:c1] = np.where(g5 >= 3.0, e5 / np.maximum(g5, 1.0), 0.0).astype(np.float32)
        gb_surge_1v60[:, c0:c1] = (sub_g / np.maximum(g60_lag / 60.0, 0.20)).astype(np.float32)
        gb_surge_5v60[:, c0:c1] = ((g5 / 5.0) / np.maximum(g60_lag / 60.0, 0.20)).astype(np.float32)

    xq_cnt_5d.flush(); xq_surge_5v60.flush()
    gb_cnt_5d.flush(); gb_euph_ratio_5d.flush(); gb_surge_1v60.flush(); gb_surge_5v60.flush()
    del xq_d_cnt, gb_d_cnt, gb_d_euph, xq_cnt_5d, xq_surge_5v60, gb_cnt_5d, gb_euph_ratio_5d, gb_surge_1v60, gb_surge_5v60
    gc.collect()

    meta = {
        "cutoff_date": eff_cutoff,
        "T_ev": int(T_ev),
        "N": int(N),
        "dates_ev": dates_ev.tolist(),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "_w6_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"[A2M W6 Cache] cutoff={cutoff_date} shape=({T_ev},{N}) RSS={meta['peak_rss_mb']} MB in {meta['elapsed_sec']}s", flush=True)
    return meta


def verify_w6_truncation() -> dict:
    trun_dir = A2M_DIR / "_tmp_w6_trunc24"
    if trun_dir.exists():
        shutil.rmtree(trun_dir)
    env = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[_k] = "1"

    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(W6_CACHE)], check=True, env=env)
    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(trun_dir), "--cutoff", "2024-12-31"], check=True, env=env)

    mf = json.loads((W6_CACHE / "_w6_meta.json").read_text(encoding="utf-8"))
    mt = json.loads((trun_dir / "_w6_meta.json").read_text(encoding="utf-8"))
    T_tr = int(mt["T_ev"])
    assert mf["dates_ev"][:T_tr] == mt["dates_ev"], "Date mismatch!"

    files = [
        "turn.npy", "amt_ratio_20d.npy", "atr20.npy", "hi20.npy", "upper_shadow_pct.npy",
        "ret_10d.npy", "ret_20d.npy", "ret_30d.npy", "ret_60d.npy",
        "pm_n_hold.npy", "pm_sum_weight.npy", "pm_weight_chg_pp.npy",
        "gm_q_qoq.npy", "contract_liab_qoq_pit.npy",
        "open_board_count.npy", "late_seal_1400.npy", "seal_ratio_vs_prev_zt.npy",
        "xq_cnt_5d.npy", "xq_surge_5v60.npy",
        "gb_cnt_5d.npy", "gb_euph_ratio_5d.npy", "gb_surge_1v60.npy", "gb_surge_5v60.npy",
    ]
    max_diff = 0.0
    nan_mm = 0
    bad = {}
    for fn in files:
        af = np.load(W6_CACHE / fn, mmap_mode="r")
        at = np.load(trun_dir / fn, mmap_mode="r")
        d_f = 0.0
        nm_f = 0
        for r0 in range(0, T_tr, 600):
            r1 = min(T_tr, r0 + 600)
            a = np.asarray(af[r0:r1], dtype=np.float64)
            b = np.asarray(at[r0:r1], dtype=np.float64)
            nm_f += int(np.sum(np.isnan(a) != np.isnan(b)))
            fin = np.isfinite(a) & np.isfinite(b)
            if np.any(fin):
                d_f = max(d_f, float(np.max(np.abs(a[fin] - b[fin]))))
            del a, b
        max_diff = max(max_diff, d_f)
        nan_mm += nm_f
        if nm_f > 0 or d_f > 0.0:
            bad[fn] = {"nan_mismatch": nm_f, "max_abs_diff": d_f}
        del af, at

    shutil.rmtree(trun_dir, ignore_errors=True)
    assert max_diff == 0.0 and nan_mm == 0, f"W6 CACHE TRUNCATION LEAK: {bad}"
    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows_checked": T_tr,
        "arrays_checked": len(files),
        "nan_mismatches": nan_mm,
        "max_abs_diff": max_diff,
        "full_peak_rss_mb": mf["peak_rss_mb"],
        "trunc_peak_rss_mb": mt["peak_rss_mb"],
        "status": "PASS",
    }
    (A2M_DIR / "_w6_cache_trunc_proof.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"[A2M W6 Truncation PASS] {len(files)} arrays x {T_tr} rows | max_abs_diff={max_diff} | RSS={mf['peak_rss_mb']} MB", flush=True)
    return proof


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--out", type=str, default=str(W6_CACHE))
    ap.add_argument("--cutoff", type=str, default=None)
    args = ap.parse_args()
    if args.build_only:
        build_w6_cache(Path(args.out), cutoff_date=args.cutoff)
    else:
        verify_w6_truncation()
