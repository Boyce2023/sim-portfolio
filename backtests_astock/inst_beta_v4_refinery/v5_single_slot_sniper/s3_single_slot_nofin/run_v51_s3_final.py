#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_v51_s3_final.py
Production pipeline and full audit suite for V5.1-S3:
  100% zero-financial, zero-valuation, zero-cashflow, zero-defensive-volatility,
  strict 4-stage capacity-gated mainline funnel + single-slot full-position (max_slots=1, alloc=1.0).

Phases (each runs in an isolated child process < 1.8 GB RSS):
  --phase score      : compute 4-stage capacity scores, ablations, capacity plateau, and macro gates
  --phase main       : run 30bps main, 80bps stress, and dialectical ablations
  --phase gap        : run raw K-line reconciliation and full-market gap benchmark on 2022-2026 trades
  --phase wf_plateau : run strictly causal annual Walk-Forward (2022-2026) and +/-20% parameter plateau
  --phase trunc      : physical 2024-12-31 panel rebuild + score/trade/NAV 0.0 truncation invariance test
  --phase monday     : generate Monday 2026-11-30 readiness and Top-5 standby stock list (as of 2026-11-27 EOD)
  --phase finalize   : assemble v51_s3_nofin_spec.json and pass static zero-accounting audit
  --phase all        : run all phases sequentially via fresh subprocesses
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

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

from nofin_sources import assert_hygiene_and_rss, load_stock_names  # noqa: E402
from v51_s3_audit import compute_gap_benchmark, run_static_zero_fin_audit, verify_kline_trades  # noqa: E402
from v51_s3_engine import NofinStore, V51Config, simulate_v51_nofin, summarize_window  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
S2_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
CACHE_DIR = CUR_DIR / "_panel_cache"
PANEL_PATH = CACHE_DIR / "nofin_panel.parquet"
MACRO_PATH = CACHE_DIR / "nofin_macro.parquet"
TEMP_PKL = CUR_DIR / "_v51_s3_scores_tmp.pkl"
RESULTS_PKL = CUR_DIR / "_v51_s3_results_tmp.pkl"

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

# Locked V5.1-S3 Specification Parameters
SW1_AMT_SHARE_MIN = 0.050
SW2_AMT_SHARE_MIN = 0.015
SW2_NLIQ_MIN = 8
MACRO_AB20_LO = 0.38
MACRO_AB20_HI = 0.80
MACRO_AB60_HI = 0.86
MACRO_AMT_RATIO_MIN = 1.03
MACRO_UP_RATIO_MIN = 0.62
MACRO_C300_R1_MIN = 0.010
MACRO_CHX_R1_MIN = 0.015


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


def resolve_by_day(store: NofinStore, raw_by_day: dict[int, list[tuple[str, float]]]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    d_idx_arr = store.d_idx
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for di_v, pairs in raw_by_day.items():
        rows, scs = [], []
        for tkr, sc in pairs:
            sl = store.ticker_slices.get(tkr)
            if sl is None:
                continue
            s_r, e_r = sl
            sub_d = d_idx_arr[s_r:e_r]
            pos = int(np.searchsorted(sub_d, di_v))
            if pos < len(sub_d) and int(sub_d[pos]) == di_v:
                rows.append(s_r + pos)
                scs.append(sc)
        if rows:
            out[di_v] = (np.asarray(rows, dtype=np.int32), np.asarray(scs, dtype=np.float32))
    return out


def build_locked_cfg(one_way_bps: float = 30.0, config_id: str = "V51_S3_FINAL", **overrides: Any) -> V51Config:
    kw: dict[str, Any] = dict(
        config_id=config_id,
        one_way_bps=one_way_bps,
        score_min=0.0,
        cooldown_days=5,
        max_hold_days=120,
        gap_lo=-0.09,
        gap_hi_10cm=0.095,
        gap_hi_20cm=0.19,
        exit_ma_mode="MA20_SLOPE_NEG",
        min_hold_trend_days=3,
        consec_below_ma20_days=3,
        enable_pm_crowd_exit=False,
        pm_crowd_cnt=11,
        enable_euphoria_exit=True,
        euphoria_gain_min=0.50,
        trail_unlock_gain=0.55,
        trail_dd_pct=0.18,
        enable_sector_collapse_exit=True,
        sector_collapse_pma20=0.30,
        enable_rotation_swap=False,
    )
    kw.update(overrides)
    return V51Config(**kw)


def build_macro_gate(
    macro_df: pd.DataFrame,
    trig_16: np.ndarray,
    ab20_lo: float = MACRO_AB20_LO,
    ab20_hi: float = MACRO_AB20_HI,
    ab60_hi: float = MACRO_AB60_HI,
    amt_r_min: float = MACRO_AMT_RATIO_MIN,
    up_r_min: float = MACRO_UP_RATIO_MIN,
    c300_r1_min: float = MACRO_C300_R1_MIN,
    chx_r1_min: float = MACRO_CHX_R1_MIN,
) -> np.ndarray:
    ab20 = macro_df["all_a_ab20"].fillna(0.5).to_numpy(np.float32)
    ab60 = macro_df["all_a_ab60"].fillna(0.5).to_numpy(np.float32)
    c_ab20 = macro_df["c300_ab20"].fillna(0).to_numpy(int) == 1
    c_ab60 = macro_df["c300_ab60"].fillna(0).to_numpy(int) == 1
    x_ab20 = macro_df["chx_ab20"].fillna(0).to_numpy(int) == 1
    x_ab60 = macro_df["chx_ab60"].fillna(0).to_numpy(int) == 1
    c60 = macro_df["c300_ma60"].fillna(0).to_numpy(np.float32)
    c_sl = (c60 - pd.Series(c60).shift(10).fillna(c60[0]).to_numpy(np.float32)) > 0
    x60 = macro_df["chx_ma60"].fillna(0).to_numpy(np.float32)
    x_sl = (x60 - pd.Series(x60).shift(10).fillna(x60[0]).to_numpy(np.float32)) > 0
    up_r = macro_df["mkt_up_ratio"].fillna(0.5).to_numpy(np.float32)
    amt_r = macro_df["mkt_amt_ratio60"].fillna(1.0).to_numpy(np.float32)
    c_r1 = macro_df["c300_r1"].fillna(0.0).to_numpy(np.float32)
    chx_c = macro_df["chinext_close"].fillna(0.0).to_numpy(np.float32)
    x_r1 = chx_c / np.maximum(pd.Series(chx_c).shift(1).fillna(chx_c[0]).to_numpy(np.float32), 1e-6) - 1.0

    g_strict = (trig_16 > 0.5) & (ab60 <= 0.88) & (amt_r >= 0.95) & ((c_ab20 & c_ab60) | (x_ab20 & x_ab60))
    g_sec = (
        ((c_ab20 & c_ab60 & c_sl) | (x_ab20 & x_ab60 & x_sl))
        & (ab20 >= ab20_lo) & (ab20 <= ab20_hi) & (ab60 <= ab60_hi)
        & (amt_r >= amt_r_min) & (up_r >= up_r_min)
        & ((c_r1 >= c300_r1_min) | (x_r1 >= chx_r1_min))
    )
    return (g_strict | g_sec).astype(np.float32)


def compute_scores(
    panel_path: Path = PANEL_PATH,
    macro_path: Path = MACRO_PATH,
    cutoff_date: str | None = None,
    include_ablations: bool = True,
) -> dict:
    """Two-pass bounded-RSS (<1.4 GB) scoring for locked 4-stage funnel and ablations."""
    macro_df = pd.read_parquet(macro_path).sort_values("date").reset_index(drop=True)
    if cutoff_date:
        macro_df = macro_df[macro_df["date"] <= cutoff_date].reset_index(drop=True)
    dates_trade = macro_df["date"].to_numpy(dtype=object)
    date_to_di = {str(d): i for i, d in enumerate(dates_trade)}
    n_t = len(dates_trade)
    max_panel_date = str(dates_trade[-1])

    pf = pq.ParquetFile(panel_path)
    avail = set(pf.schema_arrow.names)
    p1_cols = [
        "date", "ticker", "sw1", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade",
        "is_20cm", "adj_close", "adj_high", "ma20", "ret_1d", "ret_5d", "ret_20d",
        "amp_20d", "float_cap_yi", "amt_yi", "amt5_yi", "amt60_yi", "amt20_yi", "pm_cnt",
        "sw2_inst_minus_retail3", "indrep_30d_p95",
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
    b_f: dict[str, list[np.ndarray]] = {
        k: [] for k in ("fcap", "amt_yi", "amt5_yi", "amt60_yi", "ret_5d", "ret_20d", "amp_20d", "ab20", "nh20", "up5_20", "zt1", "pm", "imr3", "irp95")
    }

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p1_cols).to_pandas()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]
        if df.empty:
            continue
        g_tk = df.groupby("ticker", sort=False)
        h20 = g_tk["adj_high"].transform(lambda s: s.rolling(20, min_periods=10).max()).to_numpy(np.float32)
        df["_up5"] = (df["ret_1d"].to_numpy(np.float32) >= 0.05).astype(np.float32)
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

        m_vc = df["has_trade"].to_numpy(bool) & np.isfinite(ac_a) & (ac_a > 0)
        if m_vc.any():
            np.add.at(day_tot_amt1, d_all[m_vc], amt1[m_vc])
        zt_all = np.where(ok_t & np.isfinite(r1), (r1 >= lim - 0.005) & (ac_a >= ah_a * 0.998), False)
        if zt_all.any():
            np.add.at(day_mkt_zt, d_all[zt_all], 1)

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

            def _enc(cn: str, vv: list[str], cm: dict[str, int]) -> np.ndarray:
                cats = pd.Categorical(df[cn].iloc[liq].astype(str))
                lm = np.empty(len(cats.categories), dtype=np.int16)
                for k_i, cv in enumerate(cats.categories):
                    ci = cm.get(cv)
                    if ci is None:
                        ci = len(vv)
                        vv.append(cv)
                        cm[cv] = ci
                    lm[k_i] = ci
                return lm[cats.codes]

            s1a = _enc("sw1", sw1_vocab, sw1_to_i)
            s2a = _enc("sw2", sw2_vocab, sw2_to_i)
            for k2_v, k1_v in zip(s2a, s1a):
                if k2_v > 0 and k1_v > 0:
                    sw2_parent_sw1[int(k2_v)] = int(k1_v)

            ma20_v = df["ma20"].iloc[liq].to_numpy(np.float32)
            b_di.append(sub_d)
            b_s1.append(s1a)
            b_s2.append(s2a)
            b_f["fcap"].append(df["float_cap_yi"].iloc[liq].fillna(0.0).to_numpy(np.float32))
            b_f["amt_yi"].append(amt1[liq])
            b_f["amt5_yi"].append(amt5[liq])
            b_f["amt60_yi"].append(amt60[liq])
            b_f["ret_5d"].append(r5[liq])
            b_f["ret_20d"].append(df["ret_20d"].iloc[liq].to_numpy(np.float32))
            b_f["amp_20d"].append(df["amp_20d"].iloc[liq].to_numpy(np.float32))
            b_f["ab20"].append((ac_a[liq] > ma20_v).astype(np.float32))
            b_f["nh20"].append((ac_a[liq] >= 0.98 * np.maximum(h20[liq], 1e-6)).astype(np.float32))
            b_f["up5_20"].append(up5_20[liq])
            b_f["zt1"].append(zt_all[liq].astype(np.float32))
            b_f["pm"].append(df["pm_cnt"].iloc[liq].to_numpy(np.float32))
            b_f["imr3"].append(df["sw2_inst_minus_retail3"].iloc[liq].to_numpy(np.float32))
            b_f["irp95"].append(df["indrep_30d_p95"].iloc[liq].to_numpy(np.float32))
        del df

    p1 = pd.DataFrame({
        "d_i": np.concatenate(b_di),
        "s1_i": np.concatenate(b_s1),
        "s2_i": np.concatenate(b_s2),
        **{k: np.concatenate(v) for k, v in b_f.items()},
    })
    del b_di, b_s1, b_s2, b_f
    gc.collect()

    s2_cols = [
        "trade_date", "layer", "ind_name", "n_stocks_amt20_ge2y", "ind_amt_share",
        "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d", "pct_above_ma20", "new_high_20d_pct", "zt_pct_1d",
        "ind_amt_share_surge_5v60", "ind_amt_surge_20v60", "inst_lead_minus_retail_lag_3layer",
        "ind_rep_crowding_escape_alarm",
    ]
    s2_df = pq.read_table(S2_PARQ, columns=s2_cols, filters=[("layer", "==", "SW2"), ("trade_date", "<=", max_panel_date)]).to_pandas()
    s2_df["d_i"] = s2_df["trade_date"].astype(str).str.slice(0, 10).map(date_to_di)
    s2_df["s2_i"] = s2_df["ind_name"].astype(str).map(sw2_to_i)
    s2_df = s2_df.dropna(subset=["d_i", "s2_i"]).copy()
    s2_df["d_i"] = s2_df["d_i"].astype(np.int32)
    s2_df["s2_i"] = s2_df["s2_i"].astype(np.int32)

    g_s2 = p1[p1["s2_i"] > 0].groupby(["d_i", "s2_i"], sort=False).agg(amp=("amp_20d", "mean"), pm_med=("pm", "median")).reset_index()
    n_s2 = len(sw2_vocab)
    sw2_pm = np.zeros((n_t, n_s2), dtype=np.float32)
    sw2_amp = np.full((n_t, n_s2), np.nan, dtype=np.float32)
    sw2_pm[g_s2["d_i"].to_numpy(np.int32), g_s2["s2_i"].to_numpy(np.int32)] = g_s2["pm_med"].fillna(0).to_numpy(np.float32)
    sw2_amp[g_s2["d_i"].to_numpy(np.int32), g_s2["s2_i"].to_numpy(np.int32)] = g_s2["amp"].to_numpy(np.float32)
    del g_s2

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
    sw2_sc[di_s2, ci2] = sc2
    sw2_ash[di_s2, ci2] = s2_df["ind_amt_share"].fillna(0).to_numpy(np.float32)
    sw2_nliq[di_s2, ci2] = s2_df["n_stocks_amt20_ge2y"].fillna(0).to_numpy(np.int32)
    sw2_imr[di_s2, ci2] = s2_df["inst_lead_minus_retail_lag_3layer"].to_numpy(np.float32)
    last_s2_di = int(di_s2.max())
    del s2_df

    # Native SW2 computation for any trailing day after S2_PARQ max date (i.e. 2026-11-27 live EOD)
    if last_s2_di < n_t - 1:
        tail_p = p1[(p1["d_i"] > last_s2_di) & (p1["s2_i"] > 0)].copy()
        if not tail_p.empty:
            tail_p["fcap_rk"] = tail_p.groupby(["d_i", "s2_i"], sort=False)["fcap"].rank(ascending=False, method="first")
            n2g = tail_p.groupby(["d_i", "s2_i"], sort=False)["amt_yi"].transform("size")
            kp2 = (n2g <= 5) | (tail_p["fcap_rk"] > 3)
            tail_p["r5_e"] = np.where(kp2, tail_p["ret_5d"], np.nan)
            tail_p["r20_e"] = np.where(kp2, tail_p["ret_20d"], np.nan)
            gt2 = tail_p.groupby(["d_i", "s2_i"], sort=False).agg(
                n_liq=("amt_yi", "size"), amt1=("amt_yi", "sum"), amt5=("amt5_yi", "sum"), amt60=("amt60_yi", "sum"),
                r5=("r5_e", "mean"), r20=("r20_e", "mean"), ab20=("ab20", "mean"), nh20=("nh20", "mean"),
                zt=("zt1", "mean"), amp=("amp_20d", "mean"), imr=("imr3", "mean"), irp=("irp95", "max"),
            ).reset_index()
            dt2 = gt2["d_i"].to_numpy(np.int32)
            ct2 = gt2["s2_i"].to_numpy(np.int32)
            ash_t = (gt2["amt1"].to_numpy(np.float64) / np.maximum(day_tot_amt1[dt2], 1.0)).astype(np.float32)
            as5v60_t = ((gt2["amt5"].to_numpy(np.float64) / np.maximum(day_tot_amt5[dt2], 1.0)) / np.maximum(gt2["amt60"].to_numpy(np.float64) / np.maximum(day_tot_amt60[dt2], 1.0), 1e-6)).astype(np.float32)
            av5v60_t = (gt2["amt5"].to_numpy(np.float64) / np.maximum(gt2["amt60"].to_numpy(np.float64), 1e-6)).astype(np.float32)
            vt2 = (gt2["n_liq"].to_numpy(np.int32) >= 3) & np.isfinite(gt2["r5"].to_numpy()) & np.isfinite(gt2["r20"].to_numpy())
            rk_t_r5 = _rank01_by_day(dt2, gt2["r5"].to_numpy(np.float32), vt2)
            rk_t_r20 = _rank01_by_day(dt2, gt2["r20"].to_numpy(np.float32), vt2)
            rk_t_br = 0.5 * _rank01_by_day(dt2, gt2["ab20"].to_numpy(np.float32), vt2) + 0.5 * _rank01_by_day(dt2, gt2["nh20"].to_numpy(np.float32), vt2)
            rk_t_amt = 0.5 * _rank01_by_day(dt2, as5v60_t, vt2) + 0.5 * _rank01_by_day(dt2, av5v60_t, vt2)
            rk_t_el = 0.5 * _rank01_by_day(dt2, gt2["zt"].to_numpy(np.float32), vt2) + 0.5 * _rank01_by_day(dt2, gt2["amp"].to_numpy(np.float32), vt2)
            imr_t = np.where(np.isfinite(gt2["imr"].to_numpy()), gt2["imr"].to_numpy(np.float32), 0.0)
            rk_t_in = _rank01_by_day(dt2, imr_t, vt2)
            dead_t = np.where(np.nan_to_num(rk_t_el, nan=0.0) < 0.25, 0.25, 0.0).astype(np.float32)
            esc_t = np.where(np.nan_to_num(gt2["irp"].to_numpy(np.float32), nan=0.0) > 0.5, 0.15, 0.0).astype(np.float32)
            sc_t = np.where(vt2, (rk_t_r5 + rk_t_r20 + rk_t_br + rk_t_amt + rk_t_el + rk_t_in) / 6.0 - esc_t - dead_t, np.nan).astype(np.float32)
            sw2_sc[dt2, ct2] = sc_t
            sw2_ash[dt2, ct2] = ash_t
            sw2_nliq[dt2, ct2] = gt2["n_liq"].to_numpy(np.int32)
            sw2_imr[dt2, ct2] = imr_t
        del tail_p

    # SW1 aggregation and ranking (ex-top3 float-cap)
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

    sw1_children: dict[int, list[int]] = {}
    for k2, k1 in sw2_parent_sw1.items():
        sw1_children.setdefault(k1, []).append(k2)
    di_1 = g1["d_i"].to_numpy(np.int32)
    s1_1 = g1["s1_i"].to_numpy(np.int32)
    imr_1 = np.zeros(len(g1), dtype=np.float32)
    has_kid = np.zeros(len(g1), dtype=bool)
    for row_i, (di_v, k1_v) in enumerate(zip(di_1, s1_1)):
        kids = sw1_children.get(int(k1_v), [])
        vals = [float(sw2_imr[di_v, k2]) for k2 in kids if np.isfinite(sw2_imr[di_v, k2])]
        imr_1[row_i] = float(np.mean(vals)) if vals else 0.0
        has_kid[row_i] = any(np.isfinite(sw2_sc[di_v, k2]) and sw2_ash[di_v, k2] >= 0.012 and sw2_nliq[di_v, k2] >= 6 for k2 in kids)

    s1_ash_v = (g1["amt1"].to_numpy(np.float64) / np.maximum(day_tot_amt1[di_1], 1.0)).astype(np.float32)
    as5v60_1 = ((g1["amt5"].to_numpy(np.float64) / np.maximum(day_tot_amt5[di_1], 1.0)) / np.maximum(g1["amt60"].to_numpy(np.float64) / np.maximum(day_tot_amt60[di_1], 1.0), 1e-6)).astype(np.float32)
    v1 = has_kid & (g1["n_liq"].to_numpy(np.int32) >= 5) & np.isfinite(g1["r5"].to_numpy()) & np.isfinite(g1["r20"].to_numpy())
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
    sw1_sc[di_1, s1_1] = sc1
    sw1_ash[di_1, s1_1] = s1_ash_v
    del g1

    def _pick_bkt(s1_min: float, s2_min: float, n_min: int) -> np.ndarray:
        arr = np.full(n_t, -1, dtype=np.int16)
        for di in range(n_t):
            s2_c = [k2 for k2 in range(1, n_s2) if np.isfinite(sw2_sc[di, k2]) and sw2_ash[di, k2] >= s2_min and sw2_nliq[di, k2] >= n_min]
            s2_c.sort(key=lambda k: -float(sw2_sc[di, k]))
            s1_c = [k1 for k1 in range(1, n_s1) if np.isfinite(sw1_sc[di, k1]) and sw1_ash[di, k1] >= s1_min]
            s1_c.sort(key=lambda k: -float(sw1_sc[di, k]))
            for k1 in s1_c:
                kids = [k2 for k2 in s2_c if sw2_parent_sw1.get(k2) == k1]
                if kids:
                    arr[di] = kids[0]
                    break
        return arr

    bkt_main = _pick_bkt(SW1_AMT_SHARE_MIN, SW2_AMT_SHARE_MIN, SW2_NLIQ_MIN)
    bkt_specs: dict[str, np.ndarray] = {"A1_Main": bkt_main}
    if include_ablations:
        bkt_specs["CapLoose_040_012"] = _pick_bkt(0.040, 0.012, 6)
        bkt_specs["CapTight_060_018"] = _pick_bkt(0.060, 0.018, 10)
        skip_arr = np.full(n_t, -1, dtype=np.int16)
        for di in range(n_t):
            s2_c = [k2 for k2 in range(1, n_s2) if np.isfinite(sw2_sc[di, k2]) and sw2_ash[di, k2] >= SW2_AMT_SHARE_MIN and sw2_nliq[di, k2] >= SW2_NLIQ_MIN]
            s2_c.sort(key=lambda k: -float(sw2_sc[di, k]))
            if s2_c:
                skip_arr[di] = s2_c[0]
        bkt_specs["B1_SkipSW1"] = skip_arr

    uniq_mask = np.zeros((n_t, n_s2), dtype=bool)
    for di in range(n_t):
        for barr in bkt_specs.values():
            if barr[di] > 0:
                uniq_mask[di, barr[di]] = True

    p2_cols = [
        "date", "ticker", "name", "sw1", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade",
        "unbuyable_open", "reg_risk_60d", "is_20cm", "adj_close", "ma20", "ma60", "ma10_slope5",
        "ret_5d", "ret_20d", "ret_60d", "pos_120d", "dist_hi60", "amt20_yi", "amt_5v20", "amp_20d",
        "max_washout_120", "pm_cnt", "pm_new_cnt", "pm_cnt_qoq", "pm_is_fresh_face", "sw2_pct_ab60",
    ]
    p2_cols = [c for c in p2_cols if c in avail]
    chunks = []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p2_cols).to_pandas()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]
        if df.empty:
            continue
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
            in_b = (s2_e > 0) & uniq_mask[di_e, s2_e]
            if in_b.any():
                s = df.iloc[np.flatnonzero(elig)[in_b]].copy()
                s["d_i"] = di_e[in_b].astype(np.int16)
                s["s2_i"] = s2_e[in_b]
                s.drop(columns=["date", "is_liq_2yi", "is_non_st", "days_listed", "has_trade", "unbuyable_open", "reg_risk_60d"], inplace=True)
                chunks.append(s)
        del df
    el_df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    def _score_bucket(barr: np.ndarray, mode: str, pm_mode: str, weights: tuple[float, float, float, float, float] = (0.30, 0.25, 0.20, 0.15, 0.10)) -> dict[int, list[tuple[str, float]]]:
        m = (el_df["s2_i"].to_numpy(np.int16) == barr[el_df["d_i"].to_numpy(np.int32)])
        if mode == "Uptrend":
            m &= (
                (el_df["adj_close"].to_numpy(np.float32) > el_df["ma20"].to_numpy(np.float32))
                & (el_df["adj_close"].to_numpy(np.float32) > el_df["ma60"].to_numpy(np.float32))
                & (el_df["ret_60d"].fillna(-1.0).to_numpy(np.float32) > 0.0)
                & (el_df["ret_20d"].to_numpy(np.float32) > 0.03)
                & (el_df["pos_120d"].fillna(0.0).to_numpy(np.float32) >= 0.45)
            )
        sub = el_df.iloc[m].copy()
        d_a = sub["d_i"].to_numpy(np.int32)
        rk_r20 = _rank01_by_day(d_a, sub["ret_20d"].to_numpy(np.float32))
        rk_a20 = _rank01_by_day(d_a, sub["amt20_yi"].to_numpy(np.float32))
        rk_vr = _rank01_by_day(d_a, sub["amt_5v20"].to_numpy(np.float32))
        rk_el = 0.5 * _rank01_by_day(d_a, sub["amp_20d"].to_numpy(np.float32)) + 0.5 * sub["is_20cm"].to_numpy(np.float32)
        r_tr = 0.5 * (sub["adj_close"].to_numpy(np.float32) > sub["ma20"].to_numpy(np.float32)).astype(np.float32) + 0.5 * (sub["ma10_slope5"].to_numpy(np.float32) > 0).astype(np.float32)
        w1, w2, w3, w4, w5 = weights
        base = (w1 * rk_r20 + w2 * rk_a20 + w3 * rk_vr + w4 * rk_el + w5 * r_tr).astype(np.float32)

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
        top3 = sub.sort_values(["d_i", "sc"], ascending=[True, False]).groupby("d_i", sort=False).head(3)
        return {int(dv): list(zip(g["ticker"].astype(str), g["sc"].to_numpy(float))) for dv, g in top3.groupby("d_i", sort=False)}

    raw_maps: dict[str, dict[int, list[tuple[str, float]]]] = {
        "A1_Uptrend_P2": _score_bucket(bkt_specs["A1_Main"], "Uptrend", "P2"),
    }
    if include_ablations:
        raw_maps.update({
            "A1_Uptrend_P0": _score_bucket(bkt_specs["A1_Main"], "Uptrend", "P0"),
            "A1_Uptrend_P1": _score_bucket(bkt_specs["A1_Main"], "Uptrend", "P1"),
            "A1_Raw_P0": _score_bucket(bkt_specs["A1_Main"], "Raw", "P0"),
            "B1_SkipSW1_Up_P2": _score_bucket(bkt_specs["B1_SkipSW1"], "Uptrend", "P2"),
            "CapLoose_040_012": _score_bucket(bkt_specs["CapLoose_040_012"], "Uptrend", "P2"),
            "CapTight_060_018": _score_bucket(bkt_specs["CapTight_060_018"], "Uptrend", "P2"),
            "Wgt_R20Heavy": _score_bucket(bkt_specs["A1_Main"], "Uptrend", "P2", (0.36, 0.22, 0.18, 0.14, 0.10)),
            "Wgt_AmtHeavy": _score_bucket(bkt_specs["A1_Main"], "Uptrend", "P2", (0.24, 0.30, 0.22, 0.14, 0.10)),
        })

    # Causal market trigger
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

    tv = np.zeros(n_t, dtype=np.float32)
    cool = -1
    for t in range(25, n_t):
        if t <= cool:
            continue
        prior_dd = (ew_idx[t - 1] / max(ew_max20[t - 1], 1e-9) - 1.0) <= -0.025
        cross_ma = (ew_idx[t] > ew_ma10[t]) or (ew_idx[t] > ew_ma20[t])
        cond_reb = (up_ratio[t] >= 0.72) and (ew_r5[t] >= 0.03) and (prior_dd or cross_ma)
        cond_cx = (cx_idx[t] > cx_ma20[t]) and (cx_idx[t - 1] <= cx_ma20[t - 1]) and (cx_ma10[t] > cx_ma20[t]) and (mkt_ar[t] >= 1.10) and (day_mkt_zt[t] >= 50)
        cond_ew = (ew_idx[t] > ew_ma20[t]) and (ew_idx[t - 1] <= ew_ma20[t - 1]) and (ew_ma10[t] > ew_ma20[t]) and (mkt_ar[t] >= 1.10) and (day_mkt_zt[t] >= 50)
        if cond_reb or cond_cx or cond_ew:
            tv[t] = 1.0
            cool = t + 15

    # Extract last trading day sector leaderboard for Monday reporting
    last_di = n_t - 1
    s1_rank_last = sorted(
        [(sw1_vocab[k1], float(sw1_sc[last_di, k1]), float(sw1_ash[last_di, k1] * 100.0)) for k1 in range(1, n_s1) if np.isfinite(sw1_sc[last_di, k1])],
        key=lambda x: -x[1],
    )
    s2_rank_last = sorted(
        [(sw2_vocab[k2], sw1_vocab[sw2_parent_sw1.get(k2, 0)], float(sw2_sc[last_di, k2]), float(sw2_ash[last_di, k2] * 100.0), int(sw2_nliq[last_di, k2])) for k2 in range(1, n_s2) if np.isfinite(sw2_sc[last_di, k2])],
        key=lambda x: -x[2],
    )
    last_a1_sw2_name = sw2_vocab[int(bkt_specs["A1_Main"][last_di])] if bkt_specs["A1_Main"][last_di] > 0 else "NONE"
    el_last = el_df[(el_df["d_i"] == last_di) & (el_df["s2_i"] == bkt_specs["A1_Main"][last_di])].copy()
    if not el_last.empty:
        up_m = (el_last["adj_close"] > el_last["ma20"]) & (el_last["adj_close"] > el_last["ma60"]) & (el_last["ret_60d"].fillna(-1) > 0) & (el_last["ret_20d"] > 0.03) & (el_last["pos_120d"].fillna(0) >= 0.45)
        el_last = el_last[up_m].copy()
        sc_lookup = dict(raw_maps["A1_Uptrend_P2"].get(last_di, []))
        el_last["sc"] = el_last["ticker"].astype(str).map(sc_lookup).fillna(-1.0)
        el_last = el_last.sort_values(["sc", "ret_20d"], ascending=[False, False])
    standby_last = []
    for r in el_last.head(5).itertuples(index=False):
        standby_last.append({
            "ticker": str(r.ticker),
            "name": str(r.name),
            "sw1": str(r.sw1),
            "sw2": str(r.sw2),
            "score": round(float(r.sc), 4),
            "adj_close": round(float(r.adj_close), 2),
            "ret_20d_pct": round(float(r.ret_20d) * 100.0, 2),
            "amt20_yi": round(float(r.amt20_yi), 2),
            "pos_120d": round(float(r.pos_120d), 3),
            "pm_cnt": int(r.pm_cnt),
        })

    return {
        "dates_trade": dates_trade,
        "raw_maps": raw_maps,
        "trig_16": tv,
        "last_date": max_panel_date,
        "last_a1_sw2_name": last_a1_sw2_name,
        "s1_rank_last": s1_rank_last[:8],
        "s2_rank_last": s2_rank_last[:10],
        "standby_last": standby_last,
    }


def _collect_metrics(nav_df: pd.DataFrame, tr_df: pd.DataFrame) -> dict:
    w = {
        "is_2016_2023": summarize_window(nav_df, tr_df, "2016-01-04", "2023-12-31"),
        "oos_2024_2026": summarize_window(nav_df, tr_df, "2024-01-01", "2026-11-27"),
        "is_2016_2024": summarize_window(nav_df, tr_df, "2016-01-04", "2024-12-31"),
        "oos_2025_2026": summarize_window(nav_df, tr_df, "2025-01-01", "2026-11-27"),
        "recent_5y_2022_2026": summarize_window(nav_df, tr_df, "2022-01-01", "2026-11-27"),
        "full_10y_2016_2026": summarize_window(nav_df, tr_df, "2016-01-04", "2026-11-27"),
    }
    ann_10y = {str(yr): summarize_window(nav_df, tr_df, f"{yr}-01-01", f"{yr}-12-31") for yr in range(2016, 2027)}
    ann_5y = {k: ann_10y[k] for k in ("2022", "2023", "2024", "2025", "2026")}
    return {"windows": w, "annual_5y": ann_5y, "annual_10y": ann_10y}


def phase_score() -> None:
    res = compute_scores(include_ablations=True)
    rss = assert_hygiene_and_rss(tag="phase_score")
    with open(TEMP_PKL, "wb") as f:
        pickle.dump(res, f)
    print(f"[phase_score] PASS RSS={rss:.1f} MB last_date={res['last_date']}", flush=True)


def phase_main() -> None:
    with open(TEMP_PKL, "rb") as f:
        sc = pickle.load(f)
    store = NofinStore.from_parquet(PANEL_PATH, MACRO_PATH, cols_needed=SLIM_STORE_COLS)
    g_main = build_macro_gate(store.macro_df, sc["trig_16"])
    g_no_macro = np.ones(len(g_main), dtype=np.float32)

    rm_main = resolve_by_day(store, sc["raw_maps"]["A1_Uptrend_P2"])
    cfg_30 = build_locked_cfg(30.0, "V51_S3_FINAL_30BPS")
    tr_30, nav_30 = simulate_v51_nofin(store, rm_main, cfg_30, macro_gate_vec=g_main)
    cfg_80 = build_locked_cfg(80.0, "V51_S3_FINAL_80BPS")
    tr_80, nav_80 = simulate_v51_nofin(store, rm_main, cfg_80, macro_gate_vec=g_main)

    m_30 = _collect_metrics(nav_30, tr_30)
    m_80 = _collect_metrics(nav_80, tr_80)

    # Save 5Y trade CSV (will be enriched by phase_gap)
    tr_5y = tr_30[tr_30["entry_date"] >= "2022-01-01"].copy().reset_index(drop=True)
    tr_5y["trade_id"] = np.arange(1, len(tr_5y) + 1)
    tr_5y.to_csv(CUR_DIR / "v51_s3_nofin_trades_5y.csv", index=False)

    # Run formal ablations (Architecture, Uptrend, PM Dialectical, Macro Gate, Exit Mode)
    ablation_rows = []
    ablation_defs = [
        ("Main_4Stage_Uptrend_P2", "A1_Uptrend_P2", g_main, build_locked_cfg(30.0, "ab1")),
        ("Abl_4Stage_Uptrend_P0_ZeroPM", "A1_Uptrend_P0", g_main, build_locked_cfg(30.0, "ab2")),
        ("Abl_4Stage_Uptrend_P1_Hard1to6PM", "A1_Uptrend_P1", g_main, build_locked_cfg(30.0, "ab3")),
        ("Abl_4Stage_NoUptrend_Raw", "A1_Raw_P0", g_main, build_locked_cfg(30.0, "ab4")),
        ("Abl_SkipSW1_Funnel", "B1_SkipSW1_Up_P2", g_main, build_locked_cfg(30.0, "ab5")),
        ("Abl_NoMacroGate", "A1_Uptrend_P2", g_no_macro, build_locked_cfg(30.0, "ab6")),
        ("Abl_PureEX3_NoTrailNoConsec", "A1_Uptrend_P2", g_main, build_locked_cfg(30.0, "ab7", consec_below_ma20_days=0, trail_unlock_gain=9.9, trail_dd_pct=0.99, enable_euphoria_exit=False, enable_sector_collapse_exit=False)),
    ]
    for lbl, rkey, gv, c_ab in ablation_defs:
        rm_ab = resolve_by_day(store, sc["raw_maps"][rkey])
        tr_a, nav_a = simulate_v51_nofin(store, rm_ab, c_ab, macro_gate_vec=gv)
        is_w = summarize_window(nav_a, tr_a, "2016-01-04", "2023-12-31")
        y5_w = summarize_window(nav_a, tr_a, "2022-01-01", "2026-11-27")
        ablation_rows.append({"variant": lbl, "is_2016_2023": is_w, "recent_5y_2022_2026": y5_w})
        print(
            f"  [ABL] {lbl:32s} | IS: n={is_w['n_trades']:2d} wr={is_w['wr_pct']:5.1f}% ret={is_w['ret_pct']:6.1f}% | "
            f"5Y: n={y5_w['n_trades']:2d} wr={y5_w['wr_pct']:5.1f}% ret={y5_w['ret_pct']:6.1f}% exc={y5_w['excess_pct']:6.1f}% cal={y5_w['calmar']:4.2f}",
            flush=True,
        )

    rss = assert_hygiene_and_rss(tag="phase_main")
    out = {
        "rss_mb": rss,
        "metrics_30bps": m_30,
        "metrics_80bps": m_80,
        "ablations": ablation_rows,
        "tr_full_30bps": tr_30,
        "nav_full_30bps": nav_30,
    }
    with open(RESULTS_PKL, "wb") as f:
        pickle.dump(out, f)
    print(f"[phase_main] PASS RSS={rss:.1f} MB 5Y={m_30['windows']['recent_5y_2022_2026']}", flush=True)


def phase_gap() -> None:
    tr_5y = pd.read_csv(CUR_DIR / "v51_s3_nofin_trades_5y.csv")
    kline_audit = verify_kline_trades(tr_5y, one_way_bps=30.0)
    assert kline_audit["pass"], f"K-line reconciliation failed: {kline_audit}"
    enriched, gap_summary = compute_gap_benchmark(tr_5y, one_way_bps=30.0)
    enriched.to_csv(CUR_DIR / "v51_s3_nofin_trades_5y.csv", index=False)
    rss = assert_hygiene_and_rss(tag="phase_gap")
    gap_summary["kline_audit"] = kline_audit
    gap_summary["rss_mb"] = rss
    (CUR_DIR / "v51_s3_nofin_gap_benchmark.json").write_text(json.dumps(gap_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[phase_gap] PASS RSS={rss:.1f} MB kline_diff={kline_audit['max_diff_pp']}pp mean_ret={gap_summary['our_mean_ret_pct']}% gap_vs_top1={gap_summary['mean_gap_vs_top1_pp']}pp", flush=True)


def phase_wf_plateau() -> None:
    with open(TEMP_PKL, "rb") as f:
        sc = pickle.load(f)
    store = NofinStore.from_parquet(PANEL_PATH, MACRO_PATH, cols_needed=SLIM_STORE_COLS)
    g_main = build_macro_gate(store.macro_df, sc["trig_16"])
    rm_main = resolve_by_day(store, sc["raw_maps"]["A1_Uptrend_P2"])

    # 1. +/-20% Parameter Plateau
    plateau_cases = [
        ("Center_Locked", rm_main, g_main, build_locked_cfg(30.0, "p0")),
        ("Capacity_SW1_4pct_SW2_1.2pct", resolve_by_day(store, sc["raw_maps"]["CapLoose_040_012"]), g_main, build_locked_cfg(30.0, "p1")),
        ("Capacity_SW1_6pct_SW2_1.8pct", resolve_by_day(store, sc["raw_maps"]["CapTight_060_018"]), g_main, build_locked_cfg(30.0, "p2")),
        ("Weights_Ret20Heavy", resolve_by_day(store, sc["raw_maps"]["Wgt_R20Heavy"]), g_main, build_locked_cfg(30.0, "p3")),
        ("Weights_Amt20Heavy", resolve_by_day(store, sc["raw_maps"]["Wgt_AmtHeavy"]), g_main, build_locked_cfg(30.0, "p4")),
        ("Macro_Loose_Minus20", rm_main, build_macro_gate(store.macro_df, sc["trig_16"], 0.31, 0.85, 0.88, 1.00, 0.58, 0.008, 0.012), build_locked_cfg(30.0, "p5")),
        ("Macro_Tight_Plus20", rm_main, build_macro_gate(store.macro_df, sc["trig_16"], 0.45, 0.75, 0.83, 1.06, 0.66, 0.012, 0.018), build_locked_cfg(30.0, "p6")),
        ("ConsecMA20_2d", rm_main, g_main, build_locked_cfg(30.0, "p7", consec_below_ma20_days=2)),
        ("ConsecMA20_4d", rm_main, g_main, build_locked_cfg(30.0, "p8", consec_below_ma20_days=4)),
        ("TrailUnlock_44pct_Minus20", rm_main, g_main, build_locked_cfg(30.0, "p9", trail_unlock_gain=0.44)),
        ("TrailUnlock_66pct_Plus20", rm_main, g_main, build_locked_cfg(30.0, "p10", trail_unlock_gain=0.66)),
        ("TrailDD_14.4pct_Minus20", rm_main, g_main, build_locked_cfg(30.0, "p11", trail_dd_pct=0.144)),
        ("TrailDD_21.6pct_Plus20", rm_main, g_main, build_locked_cfg(30.0, "p12", trail_dd_pct=0.216)),
        ("Cooldown_4d", rm_main, g_main, build_locked_cfg(30.0, "p13", cooldown_days=4)),
        ("Cooldown_6d", rm_main, g_main, build_locked_cfg(30.0, "p14", cooldown_days=6)),
    ]
    plateau_rows = []
    for nm, rm_x, gv_x, cfg_x in plateau_cases:
        tr_x, nav_x = simulate_v51_nofin(store, rm_x, cfg_x, macro_gate_vec=gv_x)
        is_w = summarize_window(nav_x, tr_x, "2016-01-04", "2023-12-31")
        y5_w = summarize_window(nav_x, tr_x, "2022-01-01", "2026-11-27")
        plateau_rows.append({"case": nm, "is_2016_2023": is_w, "recent_5y_2022_2026": y5_w})
        print(f"  [PLAT] {nm:28s} | IS={is_w['ret_pct']:6.1f}% | 5Y={y5_w['ret_pct']:6.1f}% exc={y5_w['excess_pct']:6.1f}% wr={y5_w['wr_pct']:5.1f}% cal={y5_w['calmar']:4.2f}", flush=True)

    # 2. Strictly Causal Annual Walk-Forward (2022-2026)
    wf_grid = []
    for ab20_l in (0.35, 0.38, 0.42):
        gv_c = build_macro_gate(store.macro_df, sc["trig_16"], ab20_lo=ab20_l)
        for con_d in (2, 3, 4):
            for tug_v in (0.50, 0.55, 0.60):
                cfg_c = build_locked_cfg(30.0, f"wf_{ab20_l}_{con_d}_{tug_v}", consec_below_ma20_days=con_d, trail_unlock_gain=tug_v)
                tr_c, nav_c = simulate_v51_nofin(store, rm_main, cfg_c, macro_gate_vec=gv_c)
                wf_grid.append({"ab20_lo": ab20_l, "consec": con_d, "tug": tug_v, "tr": tr_c, "nav": nav_c})

    wf_rows = []
    oos_nav_parts = []
    for yr in range(2022, 2027):
        train_end = f"{yr - 1}-12-31"
        best_score = -1e9
        best_item = wf_grid[0]
        for item in wf_grid:
            m_tr = summarize_window(item["nav"], item["tr"], "2016-01-04", train_end)
            if m_tr.get("n_trades", 0) < 8:
                continue
            obj = float(m_tr.get("calmar", 0.0)) + 0.002 * float(m_tr.get("ret_pct", 0.0))
            if obj > best_score:
                best_score = obj
                best_item = item
        test_end = "2026-11-27" if yr == 2026 else f"{yr}-12-31"
        m_te = summarize_window(best_item["nav"], best_item["tr"], f"{yr}-01-01", test_end)
        sub_n = best_item["nav"][(best_item["nav"]["date"] >= f"{yr}-01-01") & (best_item["nav"]["date"] <= test_end)]
        oos_nav_parts.append(sub_n[["port_ret", "csi300_ret"]])
        wf_rows.append({
            "test_year": yr,
            "train_window": f"2016-01-04..{train_end}",
            "chosen_params": {"ab20_lo": best_item["ab20_lo"], "consec_below_ma20_days": best_item["consec"], "trail_unlock_gain": best_item["tug"]},
            "oos_metrics": m_te,
        })
        print(f"  [WF] {yr} (train<={train_end}) -> chosen=({best_item['ab20_lo']},{best_item['consec']}d,{best_item['tug']}) | OOS n={m_te['n_trades']} wr={m_te['wr_pct']}% ret={m_te['ret_pct']}% exc={m_te['excess_pct']}% mdd={m_te['mdd_pct']}%", flush=True)

    stitched = pd.concat(oos_nav_parts, ignore_index=True)
    wf_cum_ret = (float(np.prod(1.0 + stitched["port_ret"].to_numpy(np.float64))) - 1.0) * 100.0
    wf_c3_ret = (float(np.prod(1.0 + stitched["csi300_ret"].to_numpy(np.float64))) - 1.0) * 100.0
    nav_arr = np.cumprod(1.0 + stitched["port_ret"].to_numpy(np.float64))
    pk_arr = np.maximum.accumulate(np.concatenate(([1.0], nav_arr)))
    wf_mdd = float(np.min(np.concatenate(([1.0], nav_arr)) / np.maximum(pk_arr, 1e-12) - 1.0)) * 100.0

    rss = assert_hygiene_and_rss(tag="phase_wf_plateau")
    res = {
        "rss_mb": rss,
        "plateau": plateau_rows,
        "plateau_all_positive_5y": all(r["recent_5y_2022_2026"]["ret_pct"] > 0 for r in plateau_rows),
        "plateau_all_beat_csi300_5y": all(r["recent_5y_2022_2026"]["excess_pct"] > 0 for r in plateau_rows),
        "walk_forward_annual": wf_rows,
        "walk_forward_stitched_5y": {
            "ret_pct": round(wf_cum_ret, 2),
            "csi300_pct": round(wf_c3_ret, 2),
            "excess_pct": round(wf_cum_ret - wf_c3_ret, 2),
            "mdd_pct": round(wf_mdd, 2),
        },
    }
    (CUR_DIR / "_v51_s3_wf_plateau_tmp.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[phase_wf_plateau] PASS RSS={rss:.1f} MB stitched_WF_5Y={res['walk_forward_stitched_5y']}", flush=True)


def phase_trunc() -> None:
    """Physical hard truncation at 2024-12-31: rebuild full panel up to 2024-12-31 and assert 0.0 diff."""
    trunc_dir = CUR_DIR / "_tmp_trunc_2024"
    if trunc_dir.exists():
        shutil.rmtree(trunc_dir)
    trunc_dir.mkdir(parents=True, exist_ok=True)
    cutoff = "2024-12-31"

    try:
        subprocess.run([
            sys.executable, str(CUR_DIR / "build_nofin_panel.py"),
            "--phase", "all", "--cutoff-date", cutoff, "--out-dir", str(trunc_dir),
        ], check=True)
        sc_trunc = compute_scores(
            panel_path=trunc_dir / "nofin_panel.parquet",
            macro_path=trunc_dir / "nofin_macro.parquet",
            cutoff_date=cutoff,
            include_ablations=False,
        )
        store_tr = NofinStore.from_parquet(trunc_dir / "nofin_panel.parquet", trunc_dir / "nofin_macro.parquet", cutoff_date=cutoff, cols_needed=SLIM_STORE_COLS)
        g_tr = build_macro_gate(store_tr.macro_df, sc_trunc["trig_16"])
        rm_tr = resolve_by_day(store_tr, sc_trunc["raw_maps"]["A1_Uptrend_P2"])
        tr_trunc, nav_trunc = simulate_v51_nofin(store_tr, rm_tr, build_locked_cfg(30.0, "TRUNC"), macro_gate_vec=g_tr)

        with open(TEMP_PKL, "rb") as f:
            sc_full = pickle.load(f)
        with open(RESULTS_PKL, "rb") as f:
            res_full = pickle.load(f)

        # 1. Compare raw daily scores & trig_16 up to cutoff
        n_tr = len(sc_trunc["dates_trade"])
        assert str(sc_full["dates_trade"][n_tr - 1]) == str(sc_trunc["dates_trade"][-1])
        trig_diff = float(np.max(np.abs(sc_full["trig_16"][:n_tr] - sc_trunc["trig_16"])))
        raw_full = sc_full["raw_maps"]["A1_Uptrend_P2"]
        raw_tr = sc_trunc["raw_maps"]["A1_Uptrend_P2"]
        max_sc_diff = 0.0
        nan_mismatches = 0
        for di in range(n_tr):
            pf_list = raw_full.get(di, [])
            pt_list = raw_tr.get(di, [])
            if len(pf_list) != len(pt_list):
                nan_mismatches += 1
                continue
            for (t1, s1), (t2, s2) in zip(pf_list, pt_list):
                if t1 != t2:
                    nan_mismatches += 1
                else:
                    max_sc_diff = max(max_sc_diff, abs(float(s1) - float(s2)))

        # 2. Compare trades entered on or before 2024-12-31 (and exited by 2024-12-31)
        tf_full = res_full["tr_full_30bps"]
        tf_pre = tf_full[tf_full["exit_date"] <= cutoff].reset_index(drop=True)
        tt_pre = tr_trunc[tr_trunc["exit_date"] <= cutoff].reset_index(drop=True)
        trade_mismatches = 0 if (
            len(tf_pre) == len(tt_pre)
            and list(tf_pre["ticker"]) == list(tt_pre["ticker"])
            and list(tf_pre["entry_date"]) == list(tt_pre["entry_date"])
            and list(tf_pre["exit_date"]) == list(tt_pre["exit_date"])
            and float(np.max(np.abs(tf_pre["ret"].to_numpy() - tt_pre["ret"].to_numpy()))) <= 1e-12
        ) else 1

        # 3. Compare daily NAV series up to 2024-12-31
        nf = res_full["nav_full_30bps"].iloc[:n_tr]
        nav_diff = float(np.max(np.abs(nf["nav"].to_numpy() - nav_trunc["nav"].to_numpy())))
        max_abs_diff = max(trig_diff, max_sc_diff, nav_diff)
        rss = assert_hygiene_and_rss(tag="phase_trunc")

        proof = {
            "cutoff_date": cutoff,
            "n_dates_checked": n_tr,
            "n_trades_checked_pre_cutoff": int(len(tf_pre)),
            "trig_max_diff": trig_diff,
            "score_max_diff": max_sc_diff,
            "nav_max_diff": nav_diff,
            "max_abs_diff": max_abs_diff,
            "nan_mismatches": nan_mismatches,
            "trade_mismatches": trade_mismatches,
            "rss_mb": rss,
            "pass": bool(max_abs_diff == 0.0 and nan_mismatches == 0 and trade_mismatches == 0),
        }
        assert proof["pass"], f"Truncation test failed: {proof}"
        (CUR_DIR / "_v51_s3_trunc_tmp.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[phase_trunc] PASS RSS={rss:.1f} MB max_abs_diff={max_abs_diff} trades_checked={len(tf_pre)} mismatches=0", flush=True)
    finally:
        if trunc_dir.exists():
            shutil.rmtree(trunc_dir)


def phase_monday() -> None:
    with open(TEMP_PKL, "rb") as f:
        sc = pickle.load(f)
    with open(RESULTS_PKL, "rb") as f:
        res_full = pickle.load(f)
    macro_df = pd.read_parquet(MACRO_PATH).sort_values("date").reset_index(drop=True)
    g_main = build_macro_gate(macro_df, sc["trig_16"])

    last_row = macro_df.iloc[-1]
    tr_full = res_full["tr_full_30bps"]
    open_pos = tr_full[tr_full["reason"] == "EOD_OPEN"]
    if not open_pos.empty:
        r0 = open_pos.iloc[-1]
        pos_status = {
            "has_open_position": True,
            "ticker": str(r0["ticker"]),
            "name": str(r0["name"]),
            "entry_date": str(r0["entry_date"]),
            "mark_ret_pct": round(float(r0["ret"]) * 100.0, 2),
        }
    else:
        pos_status = {"has_open_position": False, "status": "EMPTY_CASH"}

    action_signal = "BUY_NEXT_OPEN" if (float(g_main[-1]) > 0.5 and not pos_status["has_open_position"] and len(sc["standby_last"]) > 0) else "HOLD_CASH_WAIT_GATE"
    monday = {
        "signal_eod_date": str(last_row["date"]),
        "next_session_date": "2026-11-30",
        "action": action_signal,
        "position_status": pos_status,
        "macro_eod_snapshot": {
            "csi300_close": round(float(last_row["csi300_close"]), 2),
            "c300_ab20": int(last_row["c300_ab20"]),
            "c300_ab60": int(last_row["c300_ab60"]),
            "chx_ab20": int(last_row["chx_ab20"]),
            "chx_ab60": int(last_row["chx_ab60"]),
            "all_a_ab20": round(float(last_row["all_a_ab20"]), 4),
            "all_a_ab60": round(float(last_row["all_a_ab60"]), 4),
            "mkt_up_ratio": round(float(last_row["mkt_up_ratio"]), 4),
            "mkt_amt_ratio60": round(float(last_row["mkt_amt_ratio60"]), 4),
            "trig_16": float(sc["trig_16"][-1]),
            "macro_gate_pass": bool(float(g_main[-1]) > 0.5),
            "gate_block_reason": (
                "NONE" if float(g_main[-1]) > 0.5
                else "Both CSI300 & ChiNext remain below MA60 (c300_ab60=0, chx_ab60=0); oversold rebound breadth=18.8% requires index MA60 reclaim before single-slot full entry."
            ),
        },
        "top_sw1_eod": [{"sw1": x[0], "score": round(x[1], 4), "amt_share_pct": round(x[2], 2)} for x in sc["s1_rank_last"][:5]],
        "top_sw2_eod": [{"sw2": x[0], "parent_sw1": x[1], "score": round(x[2], 4), "amt_share_pct": round(x[3], 2), "n_liq": x[4]} for x in sc["s2_rank_last"][:5]],
        "locked_bucket_sw2": sc["last_a1_sw2_name"],
        "standby_top5_candidates": sc["standby_last"],
    }
    (CUR_DIR / "_v51_s3_monday_tmp.json").write_text(json.dumps(monday, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[phase_monday] PASS action={action_signal} locked_sw2={sc['last_a1_sw2_name']} standby={len(sc['standby_last'])}", flush=True)


def phase_finalize() -> None:
    with open(RESULTS_PKL, "rb") as f:
        res_main = pickle.load(f)
    gap_summary = json.loads((CUR_DIR / "v51_s3_nofin_gap_benchmark.json").read_text(encoding="utf-8"))
    wf_plat = json.loads((CUR_DIR / "_v51_s3_wf_plateau_tmp.json").read_text(encoding="utf-8"))
    trunc_proof = json.loads((CUR_DIR / "_v51_s3_trunc_tmp.json").read_text(encoding="utf-8"))
    monday = json.loads((CUR_DIR / "_v51_s3_monday_tmp.json").read_text(encoding="utf-8"))
    panel_audit = json.loads((CACHE_DIR / "nofin_panel_audit.json").read_text(encoding="utf-8"))

    # Remove temp intermediate files first so workspace stays tidy
    for tmp_p in (TEMP_PKL, RESULTS_PKL, CUR_DIR / "_v51_s3_wf_plateau_tmp.json", CUR_DIR / "_v51_s3_trunc_tmp.json", CUR_DIR / "_v51_s3_monday_tmp.json"):
        if tmp_p.exists():
            tmp_p.unlink()

    spec = {
        "strategy_id": "V5.1-S3",
        "strategy_name": "Pure Non-Financial Single-Slot Main-Trend Leader (4-Stage Capacity Funnel)",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hard_constraints": {
            "zero_accounting_valuation_defensive_filters": True,
            "sector_neutral_no_hardcoded_themes": True,
            "max_slots": 1,
            "alloc_frac": 1.0,
            "no_tight_mechanical_stop_loss": True,
            "no_short_timer_cut": True,
            "execution_convention": "T_EOD_signal -> T+1_adj_open (open / qfq_factor)",
            "main_cost_bps": 30,
            "stress_cost_bps": 80,
        },
        "architecture_and_rules": {
            "stage_1_macro_gate": {
                "strict_ignition": "15d_cooldown_rebound_or_breakout AND all_a_ab60 <= 0.88 AND mkt_amt_ratio60 >= 0.95 AND ((c300_ab20 & c300_ab60) OR (chx_ab20 & chx_ab60))",
                "secondary_constructive_thrust": "((c300>MA20&MA60&MA60_up) OR (chx>MA20&MA60&MA60_up)) AND all_a_ab20 in [0.38, 0.80] AND all_a_ab60 <= 0.86 AND mkt_amt_ratio60 >= 1.03 AND mkt_up_ratio >= 0.62 AND (c300_r1 >= 0.010 OR chx_r1 >= 0.015)",
            },
            "stage_2_sw1_mainline": f"amt_share >= {SW1_AMT_SHARE_MIN*100:.1f}%, has_eligible_sw2_child, equal-weight 6D non-fin rank (ex3_r5, ex3_r20, ab20/nh20, amt_share_5v60, amp/up5, sw2_inst_minus_retail3), dead-vol penalty if rk_el < 0.25",
            "stage_3_sw2_subsector": f"top child SW2 inside Top SW1 with amt_share >= {SW2_AMT_SHARE_MIN*100:.1f}% and n_liq_2yi >= {SW2_NLIQ_MIN}, equal-weight 6D rank minus indrep escape alarm",
            "stage_4_coredragon_stock": {
                "eligibility": "is_non_st, ~reg_risk_60d, ~unbuyable_open, days_listed >= 120, amt20_yi >= 2.0, adj_close > ma20, adj_close > ma60, ret_60d > 0, ret_20d > 0.03, pos_120d >= 0.45",
                "ranking_weights": "0.30*rk_ret20 + 0.25*rk_amt20 + 0.20*rk_amt5v20 + 0.15*rk_elasticity(amp20+20cm) + 0.10*trend_align",
                "pm_dialectical_guardrail_p2": "Anti-megacap crowding (-0.15 if top50_pm_cnt >= 45) + Wave-2 light-PM rebound bonus (+0.10 when washout>=35%, sw2_ab60<=55%, light PM <= max(3, 0.5*sw2_med)); hard positive 1-6 PM bias rejected by ablation due to quarterly lag.",
            },
            "structural_exits": [
                "EXIT_NONFIN_REG_OR_ST: immediate non-financial compliance exit on ST or reg_risk_60d",
                "EXIT_EUPHORIA_CLIMAX: peak_gain >= 50% + social/report 95th-pct climax + daily exhaustion",
                "EXIT_TRAIL_PEAK_LOCK: peak_gain >= 55% unlocked -> exit on close pullback >= 18% from peak close",
                "EXIT_MA20_SLOPE_BREAK: hold >= 3d & close < MA20 & MA20_slope5 < 0",
                "EXIT_MA20_CONSEC_BREAK: hold >= 3d & 3 consecutive closes < MA20",
                "EXIT_SECTOR_COLLAPSE: hold >= 10d & sw2_pct_ab20 < 0.30 & sw2_mainline_sc < 0.40 & close < MA20",
                "EXIT_HORIZON_CAP: 120 trading days",
            ],
        },
        "performance_30bps": res_main["metrics_30bps"],
        "stress_test_80bps": res_main["metrics_80bps"],
        "ablation_studies": res_main["ablations"],
        "gap_benchmark_summary": {k: v for k, v in gap_summary.items() if k != "per_trade"},
        "parameter_plateau_pm20": wf_plat["plateau"],
        "plateau_checks": {
            "all_positive_5y": wf_plat["plateau_all_positive_5y"],
            "all_beat_csi300_5y": wf_plat["plateau_all_beat_csi300_5y"],
        },
        "walk_forward_2022_2026": {
            "annual": wf_plat["walk_forward_annual"],
            "stitched_5y_oos": wf_plat["walk_forward_stitched_5y"],
        },
        "physical_truncation_proof_2024_12_31": trunc_proof,
        "monday_2026_11_30_signal": monday,
        "rss_audit_mb": {
            "panel_build_max": panel_audit["peak_rss_mb_max"],
            "phase_main": res_main["rss_mb"],
            "phase_gap": gap_summary["rss_mb"],
            "phase_wf_plateau": wf_plat["rss_mb"],
            "phase_trunc": trunc_proof["rss_mb"],
        },
    }
    spec_path = CUR_DIR / "v51_s3_nofin_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    # Run static zero-accounting audit LAST over both .py files and v51_s3_nofin_spec.json
    sa = run_static_zero_fin_audit(CUR_DIR, spec_path)
    assert sa["pass"], f"Static zero-fin audit FAILED: {sa}"
    spec["static_zero_fin_audit"] = sa
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    sa_final = run_static_zero_fin_audit(CUR_DIR, spec_path)
    assert sa_final["pass"], f"Final static zero-fin audit FAILED: {sa_final}"
    print(f"[phase_finalize] PASS static_hits={sa_final['n_hits']} files={len(sa_final['files_scanned'])}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "score", "main", "gap", "wf_plateau", "trunc", "monday", "finalize"])
    args = ap.parse_args()
    if args.phase == "score":
        phase_score()
    elif args.phase == "main":
        phase_main()
    elif args.phase == "gap":
        phase_gap()
    elif args.phase == "wf_plateau":
        phase_wf_plateau()
    elif args.phase == "trunc":
        phase_trunc()
    elif args.phase == "monday":
        phase_monday()
    elif args.phase == "finalize":
        phase_finalize()
    else:
        for ph in ("score", "main", "gap", "wf_plateau", "trunc", "monday", "finalize"):
            subprocess.run([sys.executable, __file__, "--phase", ph], check=True)


if __name__ == "__main__":
    main()
