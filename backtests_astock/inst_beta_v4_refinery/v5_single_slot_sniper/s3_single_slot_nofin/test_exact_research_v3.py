#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_exact_research_v3.py
Fixes SW1 nh20 (20d high via roll-max) & 20d up5pct_days & SW2-mean imr to match exact 4-stage capacity funnel,
plus adds CoreDragon Uptrend Integrity (r60>0, c>ma60, pos120>=0.45), Macro Gates, and PM Dialectical Tests (2016-2026).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import pickle
import subprocess
import sys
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

from nofin_sources import assert_hygiene_and_rss  # noqa: E402
from v51_s3_audit import run_static_zero_fin_audit  # noqa: E402
from v51_s3_engine import NofinStore, V51Config, simulate_v51_nofin, summarize_window  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
S2_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
CACHE_DIR = CUR_DIR / "_panel_cache"
PANEL_PATH = CACHE_DIR / "nofin_panel.parquet"
MACRO_PATH = CACHE_DIR / "nofin_macro.parquet"

SLIM_STORE_COLS = [
    "is_liq_2yi", "is_non_st", "is_listed_60d", "has_trade",
    "unbuyable_open", "unsellable_open", "isST", "reg_risk_60d", "is_20cm",
    "adj_open", "adj_high", "adj_low", "adj_close",
    "ma10", "ma20", "ma30", "ma60", "ma20_slope5", "ma30_slope5",
    "ret_1d", "ret_20d", "amt_ratio_20d",
    "pm_cnt", "pm_net_reduce_cnt",
    "xq_cnt_5d", "xq_cnt_60d", "xq_1d_p95_pit", "gb_euph_5d", "indrep_30d_p95",
    "sw2_pct_ab20", "sw2_mainline_sc", "sw2_retail_lag_rk",
]


def _rank01_by_day(d_i: np.ndarray, vals: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float32)
    m = np.isfinite(vals)
    if valid_mask is not None:
        m &= valid_mask
    if not m.any():
        return out
    sub = pd.DataFrame({"d_i": d_i[m], "v": vals[m].astype(np.float64)})
    out[m] = sub.groupby("d_i", sort=False)["v"].rank(pct=True, na_option="keep").to_numpy(np.float32)
    return out


def compute_maps() -> dict:
    macro_df = pd.read_parquet(MACRO_PATH).sort_values("date").reset_index(drop=True)
    dates_trade = macro_df["date"].to_numpy(dtype=object)
    date_to_di = {str(d): i for i, d in enumerate(dates_trade)}
    n_t = len(dates_trade)
    pf = pq.ParquetFile(PANEL_PATH)
    avail = set(pf.schema_arrow.names)

    p1_cols = [
        "date", "ticker", "sw1", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade",
        "reg_risk_60d", "is_20cm", "adj_close", "adj_high", "ma20", "ret_1d", "ret_5d", "ret_20d",
        "amp_20d", "float_cap_yi", "amt_yi", "amt5_yi", "amt20_yi", "amt60_yi", "pm_cnt",
    ]
    p1_cols = [c for c in p1_cols if c in avail]

    sw1_vocab, sw1_to_i = ["未知"], {"未知": 0}
    sw2_vocab, sw2_to_i = ["未知"], {"未知": 0}
    sw2_parent_sw1: dict[int, int] = {}

    day_tot_amt1 = np.zeros(n_t, dtype=np.float64)
    day_tot_amt5 = np.zeros(n_t, dtype=np.float64)
    day_tot_amt60 = np.zeros(n_t, dtype=np.float64)
    day_mkt_r1_sum = np.zeros(n_t, dtype=np.float64)
    day_mkt_cnt = np.zeros(n_t, dtype=np.int32)
    day_mkt_up = np.zeros(n_t, dtype=np.int32)
    day_mkt_zt = np.zeros(n_t, dtype=np.int32)
    day_cx_r1_sum = np.zeros(n_t, dtype=np.float64)
    day_cx_cnt = np.zeros(n_t, dtype=np.int32)

    b_di, b_s1, b_s2 = [], [], []
    b_f: dict[str, list[np.ndarray]] = {k: [] for k in ("fcap", "amt_yi", "amt5_yi", "amt60_yi", "ret_5d", "ret_20d", "amp_20d", "ab20", "nh20", "up5_20", "pm")}

    # Note: compute exact 20d high & 20d up5pct count per ticker cleanly inside each row group (ordered by ticker, date)!
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p1_cols).to_pandas()
        g_tk = df.groupby("ticker", sort=False)
        h20 = g_tk["adj_high"].transform(lambda s: s.rolling(20, min_periods=10).max()).to_numpy(np.float32)
        up5_1d = (df["ret_1d"].to_numpy(np.float32) >= 0.05).astype(np.float32)
        df["_up5"] = up5_1d
        up5_20 = df.groupby("ticker", sort=False)["_up5"].transform(lambda s: s.rolling(20, min_periods=10).sum()).to_numpy(np.float32) / 20.0
        df.drop(columns=["_up5"], inplace=True)

        ok_t = df["has_trade"].to_numpy(bool) & df["is_non_st"].to_numpy(bool) & (df["days_listed"].to_numpy(np.int32) >= 120)
        d_all = df["date"].map(date_to_di).to_numpy(np.int16)
        amt1 = df["amt_yi"].fillna(0.0).to_numpy(np.float32)
        amt5 = df["amt5_yi"].fillna(0.0).to_numpy(np.float32)
        amt60 = df["amt60_yi"].fillna(0.0).to_numpy(np.float32)
        r1 = df["ret_1d"].to_numpy(np.float32)
        r5 = df["ret_5d"].to_numpy(np.float32)
        tks = df["ticker"].astype(str)
        is20 = df["is_20cm"].to_numpy(bool)
        lim = np.where(is20, 0.20, 0.10)
        ac_a = df["adj_close"].to_numpy(np.float32)
        ah_a = df["adj_high"].to_numpy(np.float32)

        # Match research valid_c denominator for amt_share!
        m_valid_c = df["has_trade"].to_numpy(bool) & np.isfinite(ac_a) & (ac_a > 0)
        if m_valid_c.any():
            np.add.at(day_tot_amt1, d_all[m_valid_c], amt1[m_valid_c])
        if ok_t.any():
            ok_r1 = ok_t & np.isfinite(r1)
            if ok_r1.any():
                zt_f = (r1[ok_r1] >= lim[ok_r1] - 0.005) & (ac_a[ok_r1] >= ah_a[ok_r1] * 0.998)
                np.add.at(day_mkt_zt, d_all[ok_r1], zt_f.astype(np.int32))

        liq = ok_t & df["is_liq_2yi"].to_numpy(bool) & (df["amt20_yi"].to_numpy(np.float32) >= 2.0)
        if liq.any():
            sub_d = d_all[liq]
            np.add.at(day_tot_amt5, sub_d, amt5[liq])
            np.add.at(day_tot_amt60, sub_d, amt60[liq])
            r1l = r1[liq]
            ok_r = np.isfinite(r1l)
            if ok_r.any():
                np.add.at(day_mkt_r1_sum, sub_d[ok_r], r1l[ok_r])
                np.add.at(day_mkt_cnt, sub_d[ok_r], 1)
                np.add.at(day_mkt_up, sub_d[ok_r], (r1l[ok_r] > 0).astype(np.int32))
                cx_m = tks.iloc[liq].str.startswith(("300", "301")).to_numpy(bool) & ok_r
                if cx_m.any():
                    np.add.at(day_cx_r1_sum, sub_d[cx_m], r1l[cx_m])
                    np.add.at(day_cx_cnt, sub_d[cx_m], 1)

            def _enc(cn, vv, cm):
                cats = pd.Categorical(df[cn].iloc[liq].astype(str))
                lm = np.empty(len(cats.categories), dtype=np.int16)
                for k, cv in enumerate(cats.categories):
                    ci = cm.get(cv)
                    if ci is None: ci = len(vv); vv.append(cv); cm[cv] = ci
                    lm[k] = ci
                return lm[cats.codes]

            s1a = _enc("sw1", sw1_vocab, sw1_to_i)
            s2a = _enc("sw2", sw2_vocab, sw2_to_i)
            for k2_v, k1_v in zip(s2a, s1a):
                if k2_v > 0 and k1_v > 0:
                    sw2_parent_sw1[int(k2_v)] = int(k1_v)

            ma20_v = df["ma20"].iloc[liq].to_numpy(np.float32)
            b_di.append(sub_d); b_s1.append(s1a); b_s2.append(s2a)
            b_f["fcap"].append(df["float_cap_yi"].iloc[liq].fillna(0.0).to_numpy(np.float32))
            b_f["amt_yi"].append(amt1[liq]); b_f["amt5_yi"].append(amt5[liq]); b_f["amt60_yi"].append(amt60[liq])
            b_f["ret_5d"].append(r5[liq]); b_f["ret_20d"].append(df["ret_20d"].iloc[liq].to_numpy(np.float32))
            b_f["amp_20d"].append(df["amp_20d"].iloc[liq].to_numpy(np.float32))
            b_f["ab20"].append((ac_a[liq] > ma20_v).astype(np.float32))
            b_f["nh20"].append((ac_a[liq] >= 0.98 * np.maximum(h20[liq], 1e-6)).astype(np.float32))
            b_f["up5_20"].append(up5_20[liq])
            b_f["pm"].append(df["pm_cnt"].iloc[liq].to_numpy(np.float32))
        del df

    p1 = pd.DataFrame({"d_i": np.concatenate(b_di), "s1_i": np.concatenate(b_s1), "s2_i": np.concatenate(b_s2), **{k: np.concatenate(v) for k, v in b_f.items()}})
    del b_di, b_s1, b_s2, b_f
    gc.collect()

    # S2 SW2 daily scores
    s2_cols = [
        "trade_date", "layer", "ind_name", "n_stocks_amt20_ge2y", "ind_amt_yi", "ind_amt_share",
        "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d", "pct_above_ma20", "new_high_20d_pct", "zt_pct_1d",
        "ind_amt_share_surge_5v60", "ind_amt_surge_20v60", "inst_lead_minus_retail_lag_3layer",
        "ind_rep_crowding_escape_alarm",
    ]
    s2_df = pq.read_table(S2_PARQ, columns=s2_cols).to_pandas()
    s2_df = s2_df[s2_df["layer"] == "SW2"].copy()
    s2_df["d_i"] = s2_df["trade_date"].astype(str).str.slice(0, 10).map(date_to_di)
    s2_df["s2_i"] = s2_df["ind_name"].astype(str).map(sw2_to_i)
    s2_df = s2_df.dropna(subset=["d_i", "s2_i"]).copy()
    s2_df["d_i"] = s2_df["d_i"].astype(np.int32); s2_df["s2_i"] = s2_df["s2_i"].astype(np.int32)

    g_s2_amp = p1[p1["s2_i"] > 0].groupby(["d_i", "s2_i"], sort=False).agg(amp=("amp_20d", "mean"), pm_med=("pm", "median")).reset_index()
    n_s2 = len(sw2_vocab)
    sw2_pm = np.zeros((n_t, n_s2), dtype=np.float32)
    sw2_amp = np.full((n_t, n_s2), np.nan, dtype=np.float32)
    sw2_pm[g_s2_amp["d_i"].to_numpy(np.int32), g_s2_amp["s2_i"].to_numpy(np.int32)] = g_s2_amp["pm_med"].fillna(0).to_numpy(np.float32)
    sw2_amp[g_s2_amp["d_i"].to_numpy(np.int32), g_s2_amp["s2_i"].to_numpy(np.int32)] = g_s2_amp["amp"].to_numpy(np.float32)
    del g_s2_amp

    s2_df["amp"] = sw2_amp[s2_df["d_i"].to_numpy(np.int32), s2_df["s2_i"].to_numpy(np.int32)]
    di_s2 = s2_df["d_i"].to_numpy(np.int32)
    v2 = (s2_df["n_stocks_amt20_ge2y"].to_numpy(np.float32) >= 3) & np.isfinite(s2_df["ex_top3_ew_ret_5d"].to_numpy()) & np.isfinite(s2_df["ex_top3_ew_ret_20d"].to_numpy())
    rk2_r5 = _rank01_by_day(di_s2, s2_df["ex_top3_ew_ret_5d"].to_numpy(np.float32), v2)
    rk2_r20 = _rank01_by_day(di_s2, s2_df["ex_top3_ew_ret_20d"].to_numpy(np.float32), v2)
    rk2_br = 0.5 * _rank01_by_day(di_s2, s2_df["pct_above_ma20"].to_numpy(np.float32), v2) + 0.5 * _rank01_by_day(di_s2, s2_df["new_high_20d_pct"].to_numpy(np.float32), v2)
    rk2_amt = 0.5 * _rank01_by_day(di_s2, s2_df["ind_amt_share_surge_5v60"].to_numpy(np.float32), v2) + 0.5 * _rank01_by_day(di_s2, s2_df["ind_amt_surge_20v60"].to_numpy(np.float32), v2)
    rk2_el = 0.5 * _rank01_by_day(di_s2, s2_df["zt_pct_1d"].to_numpy(np.float32), v2) + 0.5 * _rank01_by_day(di_s2, s2_df["amp"].to_numpy(np.float32), v2)
    imr2 = np.where(np.isfinite(s2_df["inst_lead_minus_retail_lag_3layer"].to_numpy()), s2_df["inst_lead_minus_retail_lag_3layer"].to_numpy(np.float32), 0.0)
    rk2_inst = _rank01_by_day(di_s2, imr2, v2)
    esc2 = np.where(np.nan_to_num(s2_df["ind_rep_crowding_escape_alarm"].to_numpy(np.float32), nan=0.0) == 1.0, 0.15, 0.0).astype(np.float32)
    dead2 = np.where(np.nan_to_num(rk2_el, nan=0.0) < 0.25, 0.25, 0.0).astype(np.float32)
    sc2 = np.where(v2, (rk2_r5 + rk2_r20 + rk2_br + rk2_amt + rk2_el + rk2_inst) / 6.0 - esc2 - dead2, np.nan).astype(np.float32)

    sw2_sc = np.full((n_t, n_s2), np.nan, dtype=np.float32)
    sw2_ash = np.zeros((n_t, n_s2), dtype=np.float32)
    sw2_nliq = np.zeros((n_t, n_s2), dtype=np.int32)
    sw2_imr = np.full((n_t, n_s2), np.nan, dtype=np.float32)
    ci2 = s2_df["s2_i"].to_numpy(np.int32)
    sw2_sc[di_s2, ci2] = sc2; sw2_ash[di_s2, ci2] = s2_df["ind_amt_share"].fillna(0).to_numpy(np.float32)
    sw2_nliq[di_s2, ci2] = s2_df["n_stocks_amt20_ge2y"].fillna(0).to_numpy(np.int32)
    sw2_imr[di_s2, ci2] = s2_df["inst_lead_minus_retail_lag_3layer"].to_numpy(np.float32)
    last_s2_di = int(di_s2.max())
    if last_s2_di < n_t - 1:
        for d_f in range(last_s2_di + 1, n_t):
            sw2_sc[d_f] = sw2_sc[last_s2_di]; sw2_ash[d_f] = sw2_ash[last_s2_di]; sw2_nliq[d_f] = sw2_nliq[last_s2_di]; sw2_imr[d_f] = sw2_imr[last_s2_di]
    del s2_df

    # SW1: exact nh20 (20d high!), exact up5_20 (20d sum/20!), exact child_imrs (mean across child SW2s!)
    sub1 = p1[p1["s1_i"] > 0].copy()
    sub1["fcap_rk"] = sub1.groupby(["d_i", "s1_i"], sort=False)["fcap"].rank(ascending=False, method="first")
    n1_grp = sub1.groupby(["d_i", "s1_i"], sort=False)["amt_yi"].transform("size")
    keep1 = (n1_grp <= 5) | (sub1["fcap_rk"] > 3)
    sub1["r5_ex3"] = np.where(keep1, sub1["ret_5d"], np.nan)
    sub1["r20_ex3"] = np.where(keep1, sub1["ret_20d"], np.nan)
    g1 = sub1.groupby(["d_i", "s1_i"], sort=False).agg(
        n_liq=("amt_yi", "size"),
        amt1=("amt_yi", "sum"), amt5=("amt5_yi", "sum"), amt60=("amt60_yi", "sum"),
        r5=("r5_ex3", "mean"), r20=("r20_ex3", "mean"),
        ab20=("ab20", "mean"), nh20=("nh20", "mean"), amp=("amp_20d", "mean"), up5=("up5_20", "mean"),
    ).reset_index()
    del sub1, p1
    gc.collect()

    # Map unique child SW2 IMR per (d_i, s1_i) matching lines 866-867 of research
    sw1_children: dict[int, list[int]] = {}
    for k2, k1 in sw2_parent_sw1.items():
        sw1_children.setdefault(k1, []).append(k2)
    di_1 = g1["d_i"].to_numpy(np.int32)
    s1_1 = g1["s1_i"].to_numpy(np.int32)
    imr_1 = np.zeros(len(g1), dtype=np.float32)
    has_cap15_kid = np.zeros(len(g1), dtype=bool)
    for row_i, (di_v, k1_v) in enumerate(zip(di_1, s1_1)):
        kids = sw1_children.get(int(k1_v), [])
        vals = [float(sw2_imr[di_v, k2]) for k2 in kids if np.isfinite(sw2_imr[di_v, k2])]
        imr_1[row_i] = float(np.mean(vals)) if vals else 0.0
        has_cap15_kid[row_i] = any(np.isfinite(sw2_sc[di_v, k2]) and sw2_ash[di_v, k2] >= 0.015 and sw2_nliq[di_v, k2] >= 8 for k2 in kids)

    s1_ash_v = (g1["amt1"].to_numpy(np.float64) / np.maximum(day_tot_amt1[di_1], 1.0)).astype(np.float32)
    as5_1 = g1["amt5"].to_numpy(np.float64) / np.maximum(day_tot_amt5[di_1], 1.0)
    as60_1 = g1["amt60"].to_numpy(np.float64) / np.maximum(day_tot_amt60[di_1], 1.0)
    as5v60_1 = (as5_1 / np.maximum(as60_1, 1e-6)).astype(np.float32)
    v1 = has_cap15_kid & (g1["n_liq"].to_numpy(np.int32) >= 5) & np.isfinite(g1["r5"].to_numpy()) & np.isfinite(g1["r20"].to_numpy())
    rk1_r5 = _rank01_by_day(di_1, g1["r5"].to_numpy(np.float32), v1)
    rk1_r20 = _rank01_by_day(di_1, g1["r20"].to_numpy(np.float32), v1)
    rk1_br = 0.5 * _rank01_by_day(di_1, g1["ab20"].to_numpy(np.float32), v1) + 0.5 * _rank01_by_day(di_1, g1["nh20"].to_numpy(np.float32), v1)
    rk1_amt = _rank01_by_day(di_1, as5v60_1, v1)
    rk1_el = 0.5 * _rank01_by_day(di_1, g1["amp"].to_numpy(np.float32), v1) + 0.5 * _rank01_by_day(di_1, g1["up5"].to_numpy(np.float32), v1)
    rk1_inst = _rank01_by_day(di_1, imr_1, v1)
    dead1 = np.where(np.nan_to_num(rk1_el, nan=0.0) < 0.25, 0.25, 0.0).astype(np.float32)
    sc1 = np.where(v1, (rk1_r5 + rk1_r20 + rk1_br + rk1_amt + rk1_el + rk1_inst) / 6.0 - dead1, np.nan).astype(np.float32)

    n_s1 = len(sw1_vocab)
    sw1_sc = np.full((n_t, n_s1), np.nan, dtype=np.float32)
    sw1_ash = np.zeros((n_t, n_s1), dtype=np.float32)
    sw1_sc[di_1, s1_1] = sc1; sw1_ash[di_1, s1_1] = s1_ash_v
    del g1

    top_sw1_sw2_arr = np.full(n_t, -1, dtype=np.int16)
    skip_sw2_arr = np.full(n_t, -1, dtype=np.int16)
    for di in range(n_t):
        s2_cands = [k2 for k2 in range(1, n_s2) if np.isfinite(sw2_sc[di, k2]) and sw2_ash[di, k2] >= 0.015 and sw2_nliq[di, k2] >= 8]
        s2_cands.sort(key=lambda k: -float(sw2_sc[di, k]))
        if s2_cands:
            skip_sw2_arr[di] = s2_cands[0]
        s1_cands = [k1 for k1 in range(1, n_s1) if np.isfinite(sw1_sc[di, k1]) and sw1_ash[di, k1] >= 0.05]
        s1_cands.sort(key=lambda k: -float(sw1_sc[di, k]))
        for k1 in s1_cands:
            kids = [k2 for k2 in s2_cands if sw2_parent_sw1.get(k2) == k1]
            if kids:
                top_sw1_sw2_arr[di] = kids[0]
                break

    # Pass 2: Read CoreDragon cols ONLY for rows in target Top SW2 buckets
    p2_cols = [
        "date", "ticker", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade",
        "unbuyable_open", "reg_risk_60d", "is_20cm", "adj_close", "ma20", "ma60", "ma10_slope5",
        "ret_5d", "ret_20d", "ret_60d", "pos_120d", "dist_hi60", "amt20_yi", "amt_5v20", "amp_20d",
        "max_washout_120", "pm_cnt", "pm_new_cnt", "pm_cnt_qoq", "pm_is_fresh_face", "sw2_pct_ab60",
    ]
    p2_cols = [c for c in p2_cols if c in avail]
    chunks = []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p2_cols).to_pandas()
        elig = (
            df["is_liq_2yi"].to_numpy(bool) & df["is_non_st"].to_numpy(bool)
            & (df["days_listed"].to_numpy(np.int32) >= 120) & df["has_trade"].to_numpy(bool)
            & (~df["reg_risk_60d"].to_numpy(bool)) & (~df["unbuyable_open"].to_numpy(bool))
            & (df["amt20_yi"].to_numpy(np.float32) >= 2.0)
            & np.isfinite(df["ret_20d"].to_numpy(np.float32)) & np.isfinite(df["ma20"].to_numpy(np.float32))
            & np.isfinite(df["ma10_slope5"].to_numpy(np.float32)) & np.isfinite(df["amt_5v20"].to_numpy(np.float32))
        )
        if elig.any():
            di_e = df["date"].iloc[elig].map(date_to_di).to_numpy(np.int32)
            s2_e = df["sw2"].iloc[elig].astype(str).map(sw2_to_i).fillna(0).to_numpy(np.int16)
            in_bkt = (s2_e > 0) & ((s2_e == top_sw1_sw2_arr[di_e]) | (s2_e == skip_sw2_arr[di_e]))
            if in_bkt.any():
                s = df.iloc[np.flatnonzero(elig)[in_bkt]].copy()
                s["d_i"] = di_e[in_bkt].astype(np.int16)
                s["s2_i"] = s2_e[in_bkt]
                s.drop(columns=["date", "sw2", "is_liq_2yi", "is_non_st", "has_trade", "reg_risk_60d", "unbuyable_open"], inplace=True)
                chunks.append(s)
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()
    el = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    el_di = el["d_i"].to_numpy(np.int32)
    el_s2 = el["s2_i"].to_numpy(np.int32)

    def _score(mask: np.ndarray, filter_mode: str, pm_mode: str = "P0") -> dict[int, list[tuple[str, float]]]:
        sub = el.loc[mask].copy()
        if sub.empty:
            return {}
        ac = sub["adj_close"].to_numpy(np.float32)
        ma20 = sub["ma20"].to_numpy(np.float32)
        ma60 = sub["ma60"].to_numpy(np.float32)
        r20 = sub["ret_20d"].to_numpy(np.float32)
        r60 = sub["ret_60d"].fillna(-1.0).to_numpy(np.float32)
        p120 = sub["pos_120d"].fillna(0.0).to_numpy(np.float32)

        if filter_mode == "Uptrend":
            # Prevent cellar dead-cat bounce traps (钧达/汇金) while keeping all genuine leaders!
            keep = (ac > ma20) & np.isfinite(ma60) & (ac > ma60) & (r60 > 0.0) & (r20 > 0.03) & (p120 >= 0.45)
            sub = sub.iloc[keep].copy()
        elif filter_mode == "UptrendSoft":
            keep = (ac > ma20) & (r60 > -0.05) & (r20 > 0.0) & (p120 >= 0.35)
            sub = sub.iloc[keep].copy()
        if sub.empty:
            return {}

        d_a = sub["d_i"].to_numpy(np.int32)
        rk_r20 = _rank01_by_day(d_a, sub["ret_20d"].to_numpy(np.float32))
        rk_a20 = _rank01_by_day(d_a, sub["amt20_yi"].to_numpy(np.float32))
        rk_vr = _rank01_by_day(d_a, sub["amt_5v20"].to_numpy(np.float32))
        rk_el = 0.5 * _rank01_by_day(d_a, sub["amp_20d"].to_numpy(np.float32)) + 0.5 * sub["is_20cm"].to_numpy(np.float32)
        r_tr = 0.5 * (sub["adj_close"].to_numpy(np.float32) > sub["ma20"].to_numpy(np.float32)).astype(np.float32) + 0.5 * (sub["ma10_slope5"].to_numpy(np.float32) > 0).astype(np.float32)
        base = (0.30 * rk_r20 + 0.25 * rk_a20 + 0.20 * rk_vr + 0.15 * rk_el + 0.10 * r_tr).astype(np.float32)

        pm_cnt = sub["pm_cnt"].to_numpy(np.float32)
        pm_qoq = sub["pm_cnt_qoq"].to_numpy(np.float32)
        pm_new = sub["pm_new_cnt"].to_numpy(np.float32)
        pm_fresh = sub["pm_is_fresh_face"].to_numpy(np.float32)
        w120 = sub["max_washout_120"].fillna(0.0).to_numpy(np.float32)
        p60 = sub["sw2_pct_ab60"].fillna(0.5).to_numpy(np.float32)
        s2_med = sw2_pm[d_a, sub["s2_i"].to_numpy(np.int32)]

        if pm_mode == "P1":
            sc = base + np.where(((pm_cnt >= 1) & (pm_cnt <= 6)) | (pm_fresh > 0.5), 0.08, np.where(pm_cnt >= 35, -0.08, 0.0)).astype(np.float32)
        elif pm_mode == "P2":
            wave2 = (w120 >= 0.35) & (p60 <= 0.55)
            light = pm_cnt <= np.maximum(3.0, 0.50 * s2_med)
            sc = base + np.where(pm_cnt >= 45, -0.15, np.where(wave2 & light & ((pm_new > 0) | (pm_qoq < 0) | (pm_cnt <= 5)), 0.10, 0.0)).astype(np.float32)
        else:
            sc = base

        sub["sc"] = sc
        sub = sub.sort_values(["d_i", "sc"], ascending=[True, False])
        top3 = sub.groupby("d_i", sort=False).head(3)
        return {int(dv): list(zip(g["ticker"].astype(str), g["sc"].to_numpy(float))) for dv, g in top3.groupby("d_i", sort=False)}

    m_a1 = (el_s2 > 0) & (el_s2 == top_sw1_sw2_arr[el_di])
    m_b1 = (el_s2 > 0) & (el_s2 == skip_sw2_arr[el_di])
    raw_maps = {
        "A1_Raw_P0": _score(m_a1, "Raw", "P0"),
        "A1_UpSoft_P0": _score(m_a1, "UptrendSoft", "P0"),
        "A1_Uptrend_P0": _score(m_a1, "Uptrend", "P0"),
        "A1_Uptrend_P1": _score(m_a1, "Uptrend", "P1"),
        "A1_Uptrend_P2": _score(m_a1, "Uptrend", "P2"),
        "B1_SkipSW1_Up_P0": _score(m_b1, "Uptrend", "P0"),
        "B1_SkipSW1_Raw_P0": _score(m_b1, "Raw", "P0"),
    }

    ew_r1 = np.where(day_mkt_cnt > 0, day_mkt_r1_sum / np.maximum(day_mkt_cnt, 1), 0.0)
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_ma10 = pd.Series(ew_idx).rolling(10).mean().to_numpy()
    ew_ma20 = pd.Series(ew_idx).rolling(20).mean().to_numpy()
    ew_max20 = pd.Series(ew_idx).rolling(20).max().to_numpy()
    ew_r5 = ew_idx / np.maximum(np.roll(ew_idx, 5), 1e-9) - 1.0

    cx_r1 = np.where(day_cx_cnt > 0, day_cx_r1_sum / np.maximum(day_cx_cnt, 1), 0.0)
    cx_idx = np.cumprod(1.0 + cx_r1)
    cx_ma10 = pd.Series(cx_idx).rolling(10).mean().to_numpy()
    cx_ma20 = pd.Series(cx_idx).rolling(20).mean().to_numpy()

    mkt_a1 = np.where(day_tot_amt1 > 0, day_tot_amt1, 1.0)
    mkt_ar = (pd.Series(mkt_a1).rolling(5).mean() / pd.Series(mkt_a1).rolling(20).mean().clip(lower=1.0)).fillna(1.0).to_numpy()
    up_ratio = np.where(day_mkt_cnt > 0, day_mkt_up / np.maximum(day_mkt_cnt, 1), 0.0)

    def _build_trig(start_year: int) -> np.ndarray:
        tv = np.zeros(n_t, dtype=np.float32)
        cool = -1
        start_di = next(i for i, d in enumerate(dates_trade) if str(d) >= f"{start_year}-01-01")
        for t in range(max(25, start_di), n_t):
            if t <= cool: continue
            prior_dd = (ew_idx[t - 1] / max(ew_max20[t - 1], 1e-9) - 1.0) <= -0.025
            cross_ma = (ew_idx[t] > ew_ma10[t]) or (ew_idx[t] > ew_ma20[t])
            cond_reb = (up_ratio[t] >= 0.72) and (ew_r5[t] >= 0.03) and (prior_dd or cross_ma)
            cond_cx = (cx_idx[t] > cx_ma20[t]) and (cx_idx[t - 1] <= cx_ma20[t - 1]) and (cx_ma10[t] > cx_ma20[t]) and (mkt_ar[t] >= 1.10) and (day_mkt_zt[t] >= 50)
            cond_ew = (ew_idx[t] > ew_ma20[t]) and (ew_idx[t - 1] <= ew_ma20[t - 1]) and (ew_ma10[t] > ew_ma20[t]) and (mkt_ar[t] >= 1.10) and (day_mkt_zt[t] >= 50)
            if cond_reb or cond_cx or cond_ew:
                tv[t] = 1.0
                cool = t + 15
        return tv

    return {"raw_maps": raw_maps, "trig_16": _build_trig(2016), "trig_22": _build_trig(2022)}


def phase_score(out_pkl: Path) -> None:
    sa = run_static_zero_fin_audit(CUR_DIR)
    assert sa["pass"], f"Static audit failed: {sa}"
    res = compute_maps()
    rss = assert_hygiene_and_rss(tag="phase_score")
    with open(out_pkl, "wb") as f:
        pickle.dump(res, f)
    print(f"[Phase Score] RSS={rss} MB", flush=True)


def phase_sim(in_pkl: Path) -> None:
    with open(in_pkl, "rb") as f:
        d = pickle.load(f)
    raw_maps = d["raw_maps"]
    t16, t22 = d["trig_16"], d["trig_22"]

    store = NofinStore.from_parquet(PANEL_PATH, MACRO_PATH, cols_needed=SLIM_STORE_COLS)
    mdf = store.macro_df
    ab20 = mdf["all_a_ab20"].fillna(0.5).to_numpy(np.float32)
    ab60 = mdf["all_a_ab60"].fillna(0.5).to_numpy(np.float32)
    c_ab20 = mdf["c300_ab20"].fillna(0).to_numpy(int) == 1
    c_ab60 = mdf["c300_ab60"].fillna(0).to_numpy(int) == 1
    x_ab20 = mdf["chx_ab20"].fillna(0).to_numpy(int) == 1
    x_ab60 = mdf["chx_ab60"].fillna(0).to_numpy(int) == 1
    c60 = mdf["c300_ma60"].fillna(0).to_numpy(np.float32)
    c_sl = (c60 - pd.Series(c60).shift(10).fillna(c60[0]).to_numpy(np.float32)) > 0
    x60 = mdf["chx_ma60"].fillna(0).to_numpy(np.float32)
    x_sl = (x60 - pd.Series(x60).shift(10).fillna(x60[0]).to_numpy(np.float32)) > 0
    up_r = mdf["mkt_up_ratio"].fillna(0.5).to_numpy(np.float32)

    idx_bull = ((c_ab20 & c_ab60 & c_sl) | (x_ab20 & x_ab60 & x_sl)) & (ab20 <= 0.85)
    gates = {
        "G0_Trig16": t16,
        "G0_Trig22": t22,
        "G1_TrigConstructive": ((t16 > 0.5) & ((c_ab20 & c_ab60) | (x_ab20 & x_ab60) | (up_r >= 0.85))).astype(np.float32),
        "G2_ContBull60": (idx_bull & (ab20 >= 0.40)).astype(np.float32),
    }

    import ablation_v51_s3 as ab
    res_maps = {vn: ab.resolve_by_day(store, rm) for vn, rm in raw_maps.items()}
    print(f"[Phase Sim] RSS={assert_hygiene_and_rss(tag='sim_ready')} MB", flush=True)

    for vn in raw_maps:
        for gn, gv in gates.items():
            if gn == "G0_Trig22" and vn not in ("A1_Raw_P0", "A1_Uptrend_P0", "B1_SkipSW1_Raw_P0"):
                continue
            for tag_ex, consec, tug, tdd, euph in [
                ("PureEX3", 0, 9.9, 0.99, False),
                ("EX3+4dMA20", 4, 9.9, 0.99, False),
                ("EX3+4d+Tr55/18", 4, 0.55, 0.18, True),
            ]:
                if tag_ex != "PureEX3" and vn not in ("A1_Raw_P0", "A1_Uptrend_P0", "A1_Uptrend_P2"):
                    continue
                cfg = V51Config(
                    config_id=f"{vn}|{gn}|{tag_ex}", score_min=0.0, cooldown_days=3,
                    exit_ma_mode="MA20_SLOPE_NEG", min_hold_trend_days=3, consec_below_ma20_days=consec,
                    enable_euphoria_exit=euph, euphoria_gain_min=0.50, enable_pm_crowd_exit=False,
                    trail_unlock_gain=tug, trail_dd_pct=tdd, enable_sector_collapse_exit=False,
                )
                tr, nav = simulate_v51_nofin(store, res_maps[vn], cfg, macro_gate_vec=gv)
                is_m = summarize_window(nav, tr, "2016-01-04", "2023-12-31")
                y5_m = summarize_window(nav, tr, "2022-01-01", "2026-11-27")
                o25 = summarize_window(nav, tr, "2025-01-01", "2026-11-27")
                ann = {yr: summarize_window(nav, tr, f"{yr}-01-01", f"{yr}-12-31") for yr in range(2022, 2027)}
                print(
                    f"{vn:17s} | {gn:19s} | {tag_ex:14s} | "
                    f"IS: n={str(is_m.get('n_trades')):>2} wr={str(is_m.get('wr_pct')):>5}% ret={str(is_m.get('ret_pct')):>7}% exc={str(is_m.get('excess_pct')):>7}% mdd={str(is_m.get('mdd_pct')):>6}% | "
                    f"5Y: n={str(y5_m.get('n_trades')):>2} wr={str(y5_m.get('wr_pct')):>5}% ret={str(y5_m.get('ret_pct')):>7}% exc={str(y5_m.get('excess_pct')):>7}% mdd={str(y5_m.get('mdd_pct')):>6}% cal={y5_m.get('calmar')} | "
                    f"O25={o25.get('ret_pct')}% | 22={ann[2022].get('ret_pct')}% 23={ann[2023].get('ret_pct')}% 24={ann[2024].get('ret_pct')}% 25={ann[2025].get('ret_pct')}% 26={ann[2026].get('ret_pct')}%"
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "score", "sim"])
    args = ap.parse_args()
    pkl = Path("/tmp/_exact_cap_v3.pkl")
    if args.phase == "score":
        phase_score(pkl)
    elif args.phase == "sim":
        phase_sim(pkl)
    else:
        subprocess.run([sys.executable, __file__, "--phase", "score"], check=True)
        subprocess.run([sys.executable, __file__, "--phase", "sim"], check=True)
        if pkl.exists():
            pkl.unlink()


if __name__ == "__main__":
    main()
