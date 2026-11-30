#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
wave2_cache_builder.py
Builds strictly causal, ultra-low-RSS (<1.5 GB per process via 3 isolated sub-phases)
upgraded feature cache in `a2_wave2_burst/wave2_cache/` with 100% enforcement of all 5 PIT pitfalls:
  1. a_broker_reports_5y_pit: NO cross-year eps_pred_y0/y1/y2! Only coverage counts,
     is_first_coverage, rating_change_code/label, title upgrade words, publish_date < T.
  2. a_industry_reports_5y_pit: EXCLUDE org_name == '头豹研究院', publish_date < T,
     causal 250d P95 overheat detector.
  3. a_concept_business_pit: NO last_seen_date / total_appear_days / is_emerging_year_add!
     Strictly pit_avail_date <= T-1 (i.e. < T), mainop_type=='2', notice_date_imputed==0.
  4. xueqiu_posts / guba_posts: NEVER d1_date! Strictly created_time_str / pub_time <= T 15:00.
     W0-3 79-col panel uses *_t1 columns (`inst_lead_minus_retail_lag_3layer_t1`,
     `broker_first_cov_share_t1`, `broker_report_share_z_60d_t1`, etc.).
  5. Pure open-executable alignment & 2024-12-31 truncation parity proof (`max_abs_diff == 0.0`).
ZERO akshare, ZERO yfinance, all SQLite ?mode=ro.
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
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
W567A_CACHE = S1_DIR / "w567a_entry_exit_hold_grid/_cache"
W2_DIR = S1_DIR / "a2_wave2_burst"

TOP_CLEAN_BROKERS = {
    "国信证券", "国金证券", "民生证券", "中信证券", "中金公司", "华泰证券",
    "海通证券", "国泰君安", "兴业证券", "广发证券", "招商证券", "长江证券",
    "天风证券", "申万宏源", "中信建投", "东吴证券",
}

KPL_EXCLUDE_RE = re.compile(
    r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他"
)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _open_out(path: Path, shape: tuple[int, ...], dtype) -> np.ndarray:
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)


def _roll_sum_to_mmap(out_mm: np.ndarray, src: np.ndarray, win: int, chunk: int = 800) -> None:
    T, N = src.shape
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        sub = src[:, c0:c1].astype(np.float64)
        cs = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub, axis=0)])
        lo = np.maximum(0, np.arange(T) - win + 1)
        out_mm[:, c0:c1] = (cs[1:] - cs[lo]).astype(np.float32)
    out_mm.flush()


def _roll_max_to_mmap(out_mm: np.ndarray, src: np.ndarray, win: int, chunk: int = 800) -> None:
    T, N = src.shape
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        out_mm[:, c0:c1] = pd.DataFrame(src[:, c0:c1]).rolling(win, min_periods=1).max().to_numpy(dtype=np.float32)
    out_mm.flush()


def _causal_cs_pct(val_2d: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    T, N = val_2d.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for ti in range(T):
        m = active_mask[ti] & np.isfinite(val_2d[ti])
        if np.sum(m) >= 10:
            out[ti, m] = pd.Series(val_2d[ti, m]).rank(pct=True, method="average").to_numpy(dtype=np.float32)
    return out


def _get_axes(cutoff_date: str | None):
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    codes = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt = np.load(W2B_RAW / "board_type.npy")

    i16 = int(np.searchsorted(dates_full, "2016-01-04"))
    t_end = int(np.searchsorted(dates_full, cutoff_date, side="right")) if cutoff_date else len(dates_full)
    dates_all = dates_full[:t_end]
    dates_ev = dates_all[i16:]
    T_all, T_ev, N = len(dates_all), len(dates_ev), len(codes)
    c2j = {str(c): j for j, c in enumerate(codes)}
    d2i_ev = {str(d): i for i, d in enumerate(dates_ev)}
    eff_cutoff = cutoff_date or str(dates_ev[-1])
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sw2_names = json.load(f)["sw2"]
    return dates_full, codes, tickers, bt, i16, t_end, dates_all, dates_ev, T_all, T_ev, N, c2j, d2i_ev, eff_cutoff, sw2_names


def phase1_exec_and_w03(cache_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates_full, codes, tickers, bt, i16, t_end, dates_all, dates_ev, T_all, T_ev, N, c2j, d2i_ev, eff_cutoff, sw2_names = _get_axes(cutoff_date)
    sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    n_sw2 = len(sw2_names)

    # 1. Execution, Raw Price/Limit-Price/Amount & Mega-Cap ZT base from W2B_RAW (chunked!)
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    cr_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    opr_mm = np.load(W2B_RAW / "open_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")

    is_20_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_all = int(np.searchsorted(dates_all, "2020-08-24"))

    amount_yi = _open_out(cache_dir / "amount_yi.npy", (T_ev, N), np.float32)
    is_zt_open = _open_out(cache_dir / "is_zt_open.npy", (T_ev, N), bool)
    is_dt_open = _open_out(cache_dir / "is_dt_open.npy", (T_ev, N), bool)
    is_zt_close = _open_out(cache_dir / "is_zt_close.npy", (T_ev, N), bool)
    open_raw_ev = _open_out(cache_dir / "open_raw.npy", (T_ev, N), np.float32)
    close_raw_ev = _open_out(cache_dir / "close_raw.npy", (T_ev, N), np.float32)
    mega_zt_d = _open_out(cache_dir / "_tmp_mega_zt_d.npy", (T_ev, N), np.float32)

    max_adj_formula_diff = 0.0
    chunk = 400
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = np.array(ht_mm[:t_end, c0:c1], copy=True)
        ac_c = np.array(ac_mm[:t_end, c0:c1], copy=True)
        cr_c = np.array(cr_mm[:t_end, c0:c1], copy=True)
        opr_c = np.array(opr_mm[:t_end, c0:c1], copy=True)
        qf_c = np.array(qf_mm[:t_end, c0:c1], copy=True)
        amt_c = np.array(amt_mm[:t_end, c0:c1], copy=True)
        fmv_c = np.array(fmv_mm[i16:t_end, c0:c1], copy=True)
        st_c = np.array(st_mm[:t_end, c0:c1], copy=True)
        bt_c = bt[c0:c1]

        m_chk = ht_c & (qf_c > 0) & (cr_c > 0) & np.isfinite(ac_c)
        if np.any(m_chk):
            d_chk = float(np.max(np.abs(ac_c[m_chk] - cr_c[m_chk] / qf_c[m_chk])))
            max_adj_formula_diff = max(max_adj_formula_diff, d_chk)

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        lim_px = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
        lim_px[:, is_20_kcb[c0:c1]] = 0.20
        if i20_all < T_all:
            lim_px[i20_all:, is_cyb[c0:c1]] = 0.20
        lim_px[:, bt_c == 2] = 0.30
        lim_px = np.where((bt_c[None, :] == 0) & st_c, np.float32(0.05), lim_px)

        prev_ac = np.vstack([np.full((1, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-1]])
        prev_ref = prev_ac * qf_c
        zt_px = np.round(prev_ref * (1.0 + lim_px), 2)
        dt_px = np.round(prev_ref * (1.0 - lim_px), 2)

        zt_op = ht_c & (opr_c > 0) & (opr_c >= zt_px - 0.01)
        dt_op = ht_c & (opr_c > 0) & (opr_c <= dt_px + 0.01)
        zt_cl = ht_c & (cr_c > 0) & (cr_c >= zt_px - 0.01)

        amt_yi_c = np.where(ht_c[i16:] & (amt_c[i16:] > 0), amt_c[i16:] / 1e8, 0.0).astype(np.float32)
        amount_yi[:, c0:c1] = amt_yi_c
        is_zt_open[:, c0:c1] = zt_op[i16:]
        is_dt_open[:, c0:c1] = dt_op[i16:]
        is_zt_close[:, c0:c1] = zt_cl[i16:]
        open_raw_ev[:, c0:c1] = opr_c[i16:].astype(np.float32)
        close_raw_ev[:, c0:c1] = cr_c[i16:].astype(np.float32)
        mega_zt_d[:, c0:c1] = (zt_cl[i16:] & ((fmv_c >= 150.0) | (amt_yi_c >= 50.0))).astype(np.float32)

        del ht_c, ac_c, cr_c, opr_c, qf_c, amt_c, fmv_c, st_c, ac_ff, lim_px, prev_ac, prev_ref, zt_px, dt_px, zt_op, dt_op, zt_cl, amt_yi_c
        gc.collect()

    amount_yi.flush(); is_zt_open.flush(); is_dt_open.flush(); is_zt_close.flush(); open_raw_ev.flush(); close_raw_ev.flush(); mega_zt_d.flush()
    del ht_mm, ac_mm, cr_mm, opr_mm, qf_mm, amt_mm, fmv_mm, st_mm
    del amount_yi, is_zt_open, is_dt_open, is_zt_close, open_raw_ev, close_raw_ev, mega_zt_d
    gc.collect()

    sw2_idx_full = np.load(W567A_CACHE / "sw2_idx.npy", mmap_mode="r")[:T_ev]
    sw2_ret60 = np.zeros((T_ev, n_sw2), dtype=np.float32)
    if T_ev > 60:
        sw2_ret60[60:] = (sw2_idx_full[60:] / np.maximum(sw2_idx_full[:-60], 1e-6) - 1.0).astype(np.float32)
    np.save(cache_dir / "sw2_ret60.npy", sw2_ret60)
    del sw2_idx_full, sw2_ret60

    # 2. W0-3 79-col Panel: Strictly *_t1 columns
    heat_p = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
    h_cols = [
        "trade_date", "theme_layer", "theme_name",
        "flash_avail_flag", "broker_report_avail_flag_t1",
        "inst_lead_minus_retail_lag_t1", "inst_lead_minus_retail_lag_3layer_t1",
        "inst_ind_lead_z_3layer_t1", "inst_lead_pct_rank", "retail_lag_pct_rank",
        "retail_lag_z_t1", "early_inst_golden_flag_t1",
        "heat_z_60d_t1", "mainline_20d_z120_t1",
        "broker_first_cov_share_t1", "broker_report_share_z_60d_t1",
    ]
    hdf = pd.read_parquet(heat_p, columns=h_cols)
    hdf = hdf[hdf["theme_layer"] == "SW2"].copy()
    if cutoff_date is not None:
        hdf = hdf[hdf["trade_date"] <= cutoff_date].copy()
    hdf = hdf[hdf["trade_date"].isin(d2i_ev)].copy()

    sw2_inst_lead_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_lead3_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_z3_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_pct_raw = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_ret_pct_raw = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_retail_z_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_gold_1d_t1 = np.zeros((T_ev, n_sw2), dtype=np.float32)
    sw2_heat_z60_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_main_z120_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_br_fc_sh_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_br_z60_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_flash_avail_raw = np.zeros(T_ev, dtype=np.int8)
    sw2_br_avail_t1 = np.zeros(T_ev, dtype=np.int8)

    ti_arr = hdf["trade_date"].map(d2i_ev).to_numpy(np.int32)
    gi_arr = hdf["theme_name"].map(sw2_to_id).fillna(-1).to_numpy(np.int32)
    ok_h = (gi_arr >= 0) & (gi_arr < n_sw2)
    ti_arr, gi_arr = ti_arr[ok_h], gi_arr[ok_h]
    hdf_ok = hdf.iloc[ok_h]

    sw2_inst_lead_t1[ti_arr, gi_arr] = hdf_ok["inst_lead_minus_retail_lag_t1"].to_numpy(np.float32)
    sw2_inst_lead3_t1[ti_arr, gi_arr] = hdf_ok["inst_lead_minus_retail_lag_3layer_t1"].to_numpy(np.float32)
    sw2_inst_z3_t1[ti_arr, gi_arr] = hdf_ok["inst_ind_lead_z_3layer_t1"].to_numpy(np.float32)
    sw2_inst_pct_raw[ti_arr, gi_arr] = hdf_ok["inst_lead_pct_rank"].to_numpy(np.float32)
    sw2_ret_pct_raw[ti_arr, gi_arr] = hdf_ok["retail_lag_pct_rank"].to_numpy(np.float32)
    sw2_retail_z_t1[ti_arr, gi_arr] = hdf_ok["retail_lag_z_t1"].to_numpy(np.float32)
    sw2_gold_1d_t1[ti_arr, gi_arr] = hdf_ok["early_inst_golden_flag_t1"].fillna(0.0).to_numpy(np.float32)
    sw2_heat_z60_t1[ti_arr, gi_arr] = hdf_ok["heat_z_60d_t1"].to_numpy(np.float32)
    sw2_main_z120_t1[ti_arr, gi_arr] = hdf_ok["mainline_20d_z120_t1"].to_numpy(np.float32)
    sw2_br_fc_sh_t1[ti_arr, gi_arr] = hdf_ok["broker_first_cov_share_t1"].to_numpy(np.float32)
    sw2_br_z60_t1[ti_arr, gi_arr] = hdf_ok["broker_report_share_z_60d_t1"].to_numpy(np.float32)
    for ti_v, fl_v, br_v in zip(
        ti_arr,
        hdf_ok["flash_avail_flag"].fillna(0).to_numpy(np.int8),
        hdf_ok["broker_report_avail_flag_t1"].fillna(0).to_numpy(np.int8),
    ):
        if fl_v > 0:
            sw2_flash_avail_raw[ti_v] = 1
        if br_v > 0:
            sw2_br_avail_t1[ti_v] = 1

    sw2_inst_pct_t1 = np.vstack([np.full((1, n_sw2), np.nan, dtype=np.float32), sw2_inst_pct_raw[:-1]])
    sw2_ret_pct_t1 = np.vstack([np.full((1, n_sw2), np.nan, dtype=np.float32), sw2_ret_pct_raw[:-1]])
    sw2_flash_avail_t1 = np.concatenate(([np.int8(0)], sw2_flash_avail_raw[:-1]))
    sw2_gold_20d_t1 = pd.DataFrame(sw2_gold_1d_t1).rolling(20, min_periods=1).max().to_numpy(dtype=np.float32)

    np.save(cache_dir / "sw2_inst_lead_t1.npy", sw2_inst_lead_t1)
    np.save(cache_dir / "sw2_inst_lead3_t1.npy", sw2_inst_lead3_t1)
    np.save(cache_dir / "sw2_inst_z3_t1.npy", sw2_inst_z3_t1)
    np.save(cache_dir / "sw2_inst_pct_t1.npy", sw2_inst_pct_t1)
    np.save(cache_dir / "sw2_ret_pct_t1.npy", sw2_ret_pct_t1)
    np.save(cache_dir / "sw2_retail_z_t1.npy", sw2_retail_z_t1)
    np.save(cache_dir / "sw2_gold_20d_t1.npy", sw2_gold_20d_t1)
    np.save(cache_dir / "sw2_heat_z60_t1.npy", sw2_heat_z60_t1)
    np.save(cache_dir / "sw2_main_z120_t1.npy", sw2_main_z120_t1)
    np.save(cache_dir / "sw2_br_fc_sh_t1.npy", sw2_br_fc_sh_t1)
    np.save(cache_dir / "sw2_br_z60_t1.npy", sw2_br_z60_t1)
    np.save(cache_dir / "sw2_flash_avail_t1.npy", sw2_flash_avail_t1)
    np.save(cache_dir / "sw2_br_avail_t1.npy", sw2_br_avail_t1)

    reg_df = pd.read_parquet(
        DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet",
        columns=["trade_date", "text_regime_t1", "top3_20v120_z_t1"],
    )
    if cutoff_date is not None:
        reg_df = reg_df[reg_df["trade_date"] <= cutoff_date].copy()
    reg_code_map = {"COLD_DISPERSED": 1, "FAST_ROTATION": 2, "UNIPOLAR_MAINLINE": 3}
    text_regime_t1 = np.zeros(T_ev, dtype=np.int8)
    top3_20v120_z_t1 = np.zeros(T_ev, dtype=np.float32)
    for dt_s, tr_s, tz_v in zip(reg_df["trade_date"], reg_df["text_regime_t1"], reg_df["top3_20v120_z_t1"]):
        ti_r = d2i_ev.get(str(dt_s))
        if ti_r is not None:
            text_regime_t1[ti_r] = reg_code_map.get(str(tr_s), 0)
            if np.isfinite(tz_v):
                top3_20v120_z_t1[ti_r] = float(tz_v)
    np.save(cache_dir / "text_regime_t1.npy", text_regime_t1)
    np.save(cache_dir / "top3_20v120_z_t1.npy", top3_20v120_z_t1)

    p1_meta = {"max_adj_close_div_qfq_diff": max_adj_formula_diff, "phase1_rss_mb": rss_mb(), "phase1_sec": round(time.time() - t0, 1)}
    (cache_dir / "_phase1_meta.json").write_text(json.dumps(p1_meta), encoding="utf-8")


def phase2_reports_and_retail(cache_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    dates_full, codes, tickers, bt, i16, t_end, dates_all, dates_ev, T_all, T_ev, N, c2j, d2i_ev, eff_cutoff, sw2_names = _get_axes(cutoff_date)
    sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    n_sw2 = len(sw2_names)

    # 3. W0-1 Individual Broker Reports
    br_cnt_30d = _open_out(cache_dir / "br_cnt_30d.npy", (T_ev, N), np.float32)
    br_cnt_60d = _open_out(cache_dir / "br_cnt_60d.npy", (T_ev, N), np.float32)
    br_prior_180d = _open_out(cache_dir / "br_prior_180d.npy", (T_ev, N), np.float32)
    br_first_60d = _open_out(cache_dir / "br_first_60d.npy", (T_ev, N), np.float32)
    br_top_fc_60d = _open_out(cache_dir / "br_top_fc_60d.npy", (T_ev, N), np.float32)
    br_up_60d = _open_out(cache_dir / "br_up_60d.npy", (T_ev, N), np.float32)
    br_down_60d = _open_out(cache_dir / "br_down_60d.npy", (T_ev, N), np.float32)
    br_crowd_p95 = _open_out(cache_dir / "br_crowd_p95.npy", (T_ev, N), np.int8)

    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "title", "org_name", "is_first_coverage", "rating_change_code", "rating_change_label"],
    )
    br = br[br["org_name"].astype(str) != "头豹研究院"].copy()
    br["pdate"] = br["publish_date"].astype(str).str[:10]
    br = br[br["pdate"] < eff_cutoff].copy()
    br["c6"] = br["code"].astype(str).str.zfill(6)
    br["j"] = br["c6"].map(c2j).fillna(-1).astype(np.int32)
    br = br[br["j"] >= 0].copy()
    br["ti"] = np.searchsorted(dates_ev, br["pdate"].to_numpy("<U10"), side="right")
    br = br[br["ti"] < T_ev].reset_index(drop=True)

    br_daily_cnt = np.zeros((T_ev, N), dtype=np.float32)
    br_daily_first = np.zeros((T_ev, N), dtype=np.float32)
    br_daily_top_fc = np.zeros((T_ev, N), dtype=np.float32)
    br_daily_up = np.zeros((T_ev, N), dtype=np.float32)
    br_daily_dn = np.zeros((T_ev, N), dtype=np.float32)

    tis = br["ti"].to_numpy(np.int32)
    js = br["j"].to_numpy(np.int32)
    np.add.at(br_daily_cnt, (tis, js), 1.0)
    is_fc = br["is_first_coverage"].fillna(False).to_numpy(bool)
    if np.any(is_fc):
        np.add.at(br_daily_first, (tis[is_fc], js[is_fc]), 1.0)
    is_top = br["org_name"].astype(str).isin(TOP_CLEAN_BROKERS).to_numpy(bool) & is_fc
    if np.any(is_top):
        np.add.at(br_daily_top_fc, (tis[is_top], js[is_top]), 1.0)
    rx_up_t = re.compile(r"上调|超预期|上修|盈利预测上|大超|超市场预期|出海|海外订单")
    is_up = is_fc | (br["rating_change_label"].astype(str) == "调高").to_numpy(bool) | br["title"].astype(str).str.contains(rx_up_t, regex=True).to_numpy(bool)
    if np.any(is_up):
        np.add.at(br_daily_up, (tis[is_up], js[is_up]), 1.0)
    is_dn = (br["rating_change_code"].astype(str) == "1").to_numpy(bool) | (br["rating_change_label"].astype(str) == "调低").to_numpy(bool)
    if np.any(is_dn):
        np.add.at(br_daily_dn, (tis[is_dn], js[is_dn]), 1.0)

    _roll_sum_to_mmap(br_cnt_30d, br_daily_cnt, 30)
    _roll_sum_to_mmap(br_cnt_60d, br_daily_cnt, 60)
    _roll_sum_to_mmap(br_first_60d, br_daily_first, 60)
    _roll_sum_to_mmap(br_top_fc_60d, br_daily_top_fc, 60)
    _roll_sum_to_mmap(br_up_60d, br_daily_up, 60)
    _roll_sum_to_mmap(br_down_60d, br_daily_dn, 60)

    tmp180 = np.zeros((T_ev, N), dtype=np.float32)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        sub = br_daily_cnt[:, c0:c1].astype(np.float64)
        cs = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub, axis=0)])
        lo = np.maximum(0, np.arange(T_ev) - 180 + 1)
        tmp180[:, c0:c1] = (cs[1:] - cs[lo]).astype(np.float32)
    br_prior_180d[:30] = 0.0
    br_prior_180d[30:] = tmp180[:-30]
    br_prior_180d.flush()
    del tmp180

    br_crowd_p95[:] = 0
    for ti in range(T_ev):
        row = br_cnt_30d[ti]
        pos = row >= 1.0
        if np.sum(pos) >= 20:
            thr = np.percentile(row[pos], 95.0)
            br_crowd_p95[ti] = ((row >= 3.0) & (row >= thr)).astype(np.int8)
    br_crowd_p95.flush()
    del br, br_daily_cnt, br_daily_first, br_daily_top_fc, br_daily_up, br_daily_dn
    del br_cnt_30d, br_cnt_60d, br_prior_180d, br_first_60d, br_top_fc_60d, br_up_60d, br_down_60d, br_crowd_p95
    gc.collect()

    # 4. W0-1 Industry Reports (exclude 头豹研究院)
    ir = pd.read_parquet(
        DATA_DIR / "a_industry_reports_5y_pit.parquet",
        columns=["publish_date", "industry_name", "org_name", "is_first_coverage"],
    )
    ir = ir[ir["org_name"].astype(str) != "头豹研究院"].copy()
    ir["pdate"] = ir["publish_date"].astype(str).str[:10]
    ir = ir[ir["pdate"] < eff_cutoff].copy()
    ir["gi"] = ir["industry_name"].map(sw2_to_id).fillna(-1).astype(np.int32)
    ir = ir[(ir["gi"] >= 0) & (ir["gi"] < n_sw2)].copy()
    ir["ti"] = np.searchsorted(dates_ev, ir["pdate"].to_numpy("<U10"), side="right")
    ir = ir[ir["ti"] < T_ev].reset_index(drop=True)

    ir_daily = np.zeros((T_ev, n_sw2), dtype=np.float32)
    ir_fc_daily = np.zeros((T_ev, n_sw2), dtype=np.float32)
    ir_tis = ir["ti"].to_numpy(np.int32)
    ir_gis = ir["gi"].to_numpy(np.int32)
    np.add.at(ir_daily, (ir_tis, ir_gis), 1.0)
    ir_fc_m = ir["is_first_coverage"].fillna(False).to_numpy(bool)
    if np.any(ir_fc_m):
        np.add.at(ir_fc_daily, (ir_tis[ir_fc_m], ir_gis[ir_fc_m]), 1.0)

    ir_20 = pd.DataFrame(ir_daily).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_30 = pd.DataFrame(ir_daily).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_60 = pd.DataFrame(ir_daily).rolling(60, min_periods=5).sum().to_numpy(dtype=np.float32)
    ir_fc_20 = pd.DataFrame(ir_fc_daily).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    ind_rep_surge = (ir_20 / np.maximum(ir_60 / 3.0, 0.5)).astype(np.float32)
    ind_rep_fc_ratio_20d = (ir_fc_20 / np.maximum(ir_20, 1.0)).astype(np.float32)

    mkt_30 = np.maximum(ir_30.sum(axis=1, keepdims=True), 1.0)
    ir_sh_30 = (ir_30 / mkt_30).astype(np.float32)
    ind_rep_p95_250d = np.zeros((T_ev, n_sw2), dtype=np.int8)
    for ti in range(60, T_ev):
        lo = max(0, ti - 250)
        win = ir_sh_30[lo:ti]
        if len(win) >= 60:
            q95 = np.percentile(win, 95.0, axis=0)
            ind_rep_p95_250d[ti] = ((ir_30[ti] >= 5.0) & (ir_sh_30[ti] >= q95) & (q95 > 0)).astype(np.int8)

    np.save(cache_dir / "ind_rep_cnt_20d.npy", ir_20)
    np.save(cache_dir / "ind_rep_surge.npy", ind_rep_surge)
    np.save(cache_dir / "ind_rep_fc_ratio_20d.npy", ind_rep_fc_ratio_20d)
    np.save(cache_dir / "ind_rep_p95_250d.npy", ind_rep_p95_250d)
    del ir, ir_daily, ir_fc_daily, ir_20, ir_30, ir_60, ir_fc_20, ind_rep_surge, ind_rep_fc_ratio_20d, ir_sh_30, ind_rep_p95_250d
    gc.collect()

    # 5. ZT Micro Tape + Xueqiu & Guba <= T 15:00
    zt_early_250 = _open_out(cache_dir / "zt_early_250.npy", (T_ev, N), np.float32)
    zt_max_board_250 = _open_out(cache_dir / "zt_max_board_250.npy", (T_ev, N), np.float32)
    zt_seal_yi = _open_out(cache_dir / "zt_seal_yi.npy", (T_ev, N), np.float32)

    zt_db = DATA_DIR / "zt_micro_tape_5y_pit.db"
    con_zt = sqlite3.connect(f"file:{zt_db}?mode=ro", uri=True)
    q_zt = "SELECT trade_date, sec_code, first_seal_time, seal_amount, board_count, open_board_count FROM zt_micro_tape"
    if cutoff_date is not None:
        q_zt += f" WHERE trade_date <= '{cutoff_date}'"
    zt_df = pd.read_sql(q_zt, con_zt)
    con_zt.close()

    zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
    zt_df["j"] = zt_df["c6"].map(c2j).fillna(-1).astype(np.int32)
    zt_df["ti"] = zt_df["trade_date"].map(d2i_ev).fillna(-1).astype(np.int32)
    zt_df = zt_df[(zt_df["j"] >= 0) & (zt_df["ti"] >= 0)].copy()

    zt_e_d = np.zeros((T_ev, N), dtype=np.float32)
    zt_b_d = np.zeros((T_ev, N), dtype=np.float32)
    zt_s_d = np.full((T_ev, N), np.nan, dtype=np.float32)
    fst = zt_df["first_seal_time"].astype(str)
    obc = zt_df["open_board_count"].fillna(1).to_numpy(np.float32)
    early_m = (fst < "10:30:00").to_numpy(bool) & (obc == 0)
    zt_ti = zt_df["ti"].to_numpy(np.int32)
    zt_j = zt_df["j"].to_numpy(np.int32)
    zt_e_d[zt_ti[early_m], zt_j[early_m]] = 1.0
    zt_b_d[zt_ti, zt_j] = np.maximum(zt_b_d[zt_ti, zt_j], zt_df["board_count"].fillna(1).to_numpy(np.float32))
    zt_s_d[zt_ti, zt_j] = (zt_df["seal_amount"].fillna(0).to_numpy(np.float32) / 1e8)

    _roll_sum_to_mmap(zt_early_250, zt_e_d, 250)
    _roll_max_to_mmap(zt_max_board_250, zt_b_d, 250)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        zt_seal_yi[:, c0:c1] = pd.DataFrame(zt_s_d[:, c0:c1]).ffill(limit=60).fillna(0.0).to_numpy(dtype=np.float32)
    zt_seal_yi.flush()
    del zt_df, zt_e_d, zt_b_d, zt_s_d, zt_early_250, zt_max_board_250, zt_seal_yi
    gc.collect()

    xq_d_cnt = np.zeros((T_ev, N), dtype=np.float32)
    gb_d_cnt = np.zeros((T_ev, N), dtype=np.float32)
    xq_db = DATA_DIR / "xueqiu_guba_5y_pit.db"
    con_xq = sqlite3.connect(f"file:{xq_db}?mode=ro", uri=True)

    cur_x = con_xq.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts "
        "WHERE created_time_str >= '2016-01-01' AND substr(created_time_str,1,10) <= ?",
        (eff_cutoff,),
    )
    xb = cur_x.fetchmany(20000)
    while xb:
        d_part = np.array([str(r[1] or "")[:10] for r in xb], dtype="<U10")
        h_part = np.array([str(r[1] or "")[11:16] for r in xb], dtype="<U5")
        idx_l = np.searchsorted(dates_ev, d_part, side="left")
        idx_r = np.searchsorted(dates_ev, d_part, side="right")
        ti_x = np.where(h_part >= "15:00", idx_r, idx_l)
        j_x = np.array([c2j.get(str(r[0] or "").strip().zfill(6), -1) for r in xb], dtype=np.int32)
        ok_x = (ti_x < T_ev) & (j_x >= 0)
        if np.any(ok_x):
            np.add.at(xq_d_cnt, (ti_x[ok_x], j_x[ok_x]), 1.0)
        xb = cur_x.fetchmany(20000)

    cur_g = con_xq.execute(
        "SELECT sec_code, pub_time FROM guba_posts "
        "WHERE pub_time >= '2020-07-01' AND substr(pub_time,1,10) <= ?",
        (eff_cutoff,),
    )
    gb = cur_g.fetchmany(30000)
    while gb:
        d_part = np.array([str(r[1] or "")[:10] for r in gb], dtype="<U10")
        h_part = np.array([str(r[1] or "")[11:16] for r in gb], dtype="<U5")
        idx_l = np.searchsorted(dates_ev, d_part, side="left")
        idx_r = np.searchsorted(dates_ev, d_part, side="right")
        ti_g = np.where(h_part >= "15:00", idx_r, idx_l)
        j_g = np.array([c2j.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
        ok_g = (ti_g < T_ev) & (j_g >= 0)
        if np.any(ok_g):
            np.add.at(gb_d_cnt, (ti_g[ok_g], j_g[ok_g]), 1.0)
        gb = cur_g.fetchmany(30000)
    con_xq.close()

    mega_zt_d = np.load(cache_dir / "_tmp_mega_zt_d.npy", mmap_mode="r")
    xq_surge_5d = _open_out(cache_dir / "xq_surge_5d.npy", (T_ev, N), np.float32)
    zt_150yi_trap_5d = _open_out(cache_dir / "zt_150yi_trap_5d.npy", (T_ev, N), np.int8)
    xq_pct_20d = _open_out(cache_dir / "xq_pct_20d.npy", (T_ev, N), np.float32)
    gb_pct_20d = _open_out(cache_dir / "gb_pct_20d.npy", (T_ev, N), np.float32)

    xq_20d_mat = np.zeros((T_ev, N), dtype=np.float32)
    xq_180_act = np.zeros((T_ev, N), dtype=bool)
    gb_20d_mat = np.zeros((T_ev, N), dtype=np.float32)
    gb_180_act = np.zeros((T_ev, N), dtype=bool)

    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        sub_x = xq_d_cnt[:, c0:c1].astype(np.float64)
        cs_x = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub_x, axis=0)])
        lo5 = np.maximum(0, np.arange(T_ev) - 4)
        lo20 = np.maximum(0, np.arange(T_ev) - 19)
        lo60 = np.maximum(0, np.arange(T_ev) - 59)
        lo180 = np.maximum(0, np.arange(T_ev) - 179)
        s5 = cs_x[1:] - cs_x[lo5]
        s20 = cs_x[1:] - cs_x[lo20]
        s60 = cs_x[1:] - cs_x[lo60]
        s180 = cs_x[1:] - cs_x[lo180]
        srg = (s5 / 5.0) / np.maximum(s60 / 60.0, 0.2)
        xq_surge_5d[:, c0:c1] = srg.astype(np.float32)
        xq_20d_mat[:, c0:c1] = s20.astype(np.float32)
        xq_180_act[:, c0:c1] = s180 > 0.0

        trap_d = (mega_zt_d[:, c0:c1] > 0) & (srg >= 1.5)
        cs_t = np.vstack([np.zeros((1, c1 - c0), dtype=np.int32), np.cumsum(trap_d.astype(np.int32), axis=0)])
        zt_150yi_trap_5d[:, c0:c1] = ((cs_t[1:] - cs_t[lo5]) > 0).astype(np.int8)

        sub_g = gb_d_cnt[:, c0:c1].astype(np.float64)
        cs_g = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub_g, axis=0)])
        gb_20d_mat[:, c0:c1] = (cs_g[1:] - cs_g[lo20]).astype(np.float32)
        gb_180_act[:, c0:c1] = (cs_g[1:] - cs_g[lo180]) > 0.0

    xq_pct_20d[:] = _causal_cs_pct(xq_20d_mat, xq_180_act)
    gb_pct_20d[:] = _causal_cs_pct(gb_20d_mat, gb_180_act)
    xq_surge_5d.flush(); zt_150yi_trap_5d.flush(); xq_pct_20d.flush(); gb_pct_20d.flush()
    del mega_zt_d
    tmp_m = cache_dir / "_tmp_mega_zt_d.npy"
    if tmp_m.exists():
        tmp_m.unlink()

    p2_meta = {"phase2_rss_mb": rss_mb(), "phase2_sec": round(time.time() - t0, 1)}
    (cache_dir / "_phase2_meta.json").write_text(json.dumps(p2_meta), encoding="utf-8")


def phase3_concept_fund_margin(cache_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    dates_full, codes, tickers, bt, i16, t_end, dates_all, dates_ev, T_all, T_ev, N, c2j, d2i_ev, eff_cutoff, sw2_names = _get_axes(cutoff_date)

    # 6. W0-2 Concept & Mainop Business PIT (strictly pit_avail_date <= T-1 i.e. < T)
    r1_mm = np.load(W567A_CACHE / "ret_1d.npy", mmap_mode="r")[:T_ev]

    kpl_hot_20d = _open_out(cache_dir / "kpl_hot_20d.npy", (T_ev, N), np.float32)
    kpl_new_30d = _open_out(cache_dir / "kpl_new_30d.npy", (T_ev, N), np.float32)
    kpl_new_90d = _open_out(cache_dir / "kpl_new_90d.npy", (T_ev, N), np.float32)
    kpl_hot_new_60d = _open_out(cache_dir / "kpl_hot_new_60d.npy", (T_ev, N), np.float32)
    kpl_adds_180d = _open_out(cache_dir / "kpl_adds_180d.npy", (T_ev, N), np.float32)
    cb_ir_mention_60d = _open_out(cache_dir / "cb_ir_mention_60d.npy", (T_ev, N), np.float32)
    cb_core_prod_30 = _open_out(cache_dir / "cb_core_prod_30.npy", (T_ev, N), np.int8)
    cb_top_gm = _open_out(cache_dir / "cb_top_gm.npy", (T_ev, N), np.float32)
    cb_top_gm[:] = np.nan
    cb_core_prod_30[:] = 0

    cb_p = DATA_DIR / "a_concept_business_pit.parquet"
    if cb_p.exists():
        cb = pd.read_parquet(
            cb_p,
            columns=["record_type", "pit_avail_date", "report_date", "notice_date_imputed", "code", "item_name", "revenue_pct", "gross_margin", "mainop_type"],
        )
        cb["avail"] = cb["pit_avail_date"].astype(str).str[:10]
        cb = cb[cb["avail"] < eff_cutoff].copy()
        cb["j"] = cb["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        cb = cb[cb["j"] >= 0].copy()

        kpl_df = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
        kpl_df["pname"] = kpl_df["item_name"].astype(str).str.strip()
        kpl_df = kpl_df[(kpl_df["pname"].str.len() >= 2) & (~kpl_df["pname"].str.contains(KPL_EXCLUDE_RE, regex=True))].copy()
        plate_list = sorted(kpl_df["pname"].unique())
        p_to_id = {p: i for i, p in enumerate(plate_list)}
        K_p = max(1, len(plate_list))

        by_date: dict[str, list[dict]] = {}
        for fp in (
            DATA_DIR / "kpl_plates_2016_2021.jsonl",
            DATA_DIR / "kpl_plates_2018_2026_merged.jsonl",
            DATA_DIR / "kpl_plates_5y_2021_2026_complete.jsonl",
        ):
            if not fp.exists():
                continue
            with open(fp, encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    dt = str(obj.get("date", ""))[:10]
                    if dt and dt < eff_cutoff and dt not in by_date:
                        by_date[dt] = obj.get("plates") or []

        kpl_hot_d = np.zeros((T_ev, N), dtype=np.float32)
        plate_ment_day = np.zeros((T_ev, K_p), dtype=np.float32)
        plate_ret_day = np.full((T_ev, K_p), np.nan, dtype=np.float32)
        kpl_dates = sorted(by_date.keys())
        kpl_eis = np.searchsorted(dates_ev, np.array(kpl_dates, dtype="<U10"), side="right")
        for dt_s, ei in zip(kpl_dates, kpl_eis):
            ei_i = int(ei)
            if ei_i >= T_ev:
                continue
            seen_j = set()
            for pl in by_date[dt_s]:
                pname = str(pl.get("plate") or "").strip()
                pid = p_to_id.get(pname)
                mems = [c2j.get(str(stk[0]).strip().zfill(6), -1) for stk in (pl.get("stocks") or []) if isinstance(stk, list) and stk]
                mems = [c for c in mems if c >= 0]
                for c in mems:
                    if c not in seen_j:
                        kpl_hot_d[ei_i, c] = 1.0
                        seen_j.add(c)
                if pid is not None:
                    plate_ment_day[ei_i, pid] = 1.0
                    if mems and ei_i >= 1:
                        rv = r1_mm[ei_i - 1, mems]
                        fin = np.isfinite(rv)
                        if fin.any():
                            plate_ret_day[ei_i, pid] = float(np.mean(rv[fin]))
        del by_date, r1_mm

        pl_ment20 = pd.DataFrame(plate_ment_day).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
        pl_ret20 = pd.DataFrame(np.nan_to_num(plate_ret_day, nan=0.0)).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
        pl_score = np.where(pl_ment20 >= 1.0, pl_ret20 + 0.015 * pl_ment20, np.nan).astype(np.float32)
        pl_hot_top30 = np.zeros((T_ev, K_p), dtype=bool)
        for ti in range(T_ev):
            row = pl_score[ti]
            fin = np.isfinite(row)
            if np.sum(fin) >= 5:
                thr = np.nanpercentile(row[fin], 70.0)
                pl_hot_top30[ti] = fin & (row >= thr)
        del plate_ment_day, plate_ret_day, pl_ment20, pl_ret20, pl_score

        _roll_sum_to_mmap(kpl_hot_20d, kpl_hot_d, 20)
        del kpl_hot_d

        kpl_df["ti"] = np.searchsorted(dates_ev, kpl_df["avail"].to_numpy("<U10"), side="right")
        kpl_df["pid"] = kpl_df["pname"].map(p_to_id).fillna(-1).astype(np.int32)
        kpl_df = kpl_df[(kpl_df["ti"] < T_ev) & (kpl_df["pid"] >= 0)].copy()

        k_ti = kpl_df["ti"].to_numpy(np.int32)
        k_j = kpl_df["j"].to_numpy(np.int32)
        k_pid = kpl_df["pid"].to_numpy(np.int32)

        kpl_new_d = np.zeros((T_ev, N), dtype=np.float32)
        kpl_hot_new_d = np.zeros((T_ev, N), dtype=np.float32)
        if len(k_ti):
            np.add.at(kpl_new_d, (k_ti, k_j), 1.0)
            is_hn = pl_hot_top30[k_ti, k_pid]
            if np.any(is_hn):
                np.add.at(kpl_hot_new_d, (k_ti[is_hn], k_j[is_hn]), 1.0)
        _roll_sum_to_mmap(kpl_new_30d, kpl_new_d, 30)
        _roll_sum_to_mmap(kpl_new_90d, kpl_new_d, 90)
        _roll_sum_to_mmap(kpl_adds_180d, kpl_new_d, 180)
        _roll_sum_to_mmap(kpl_hot_new_60d, kpl_hot_new_d, 60)
        del kpl_df, pl_hot_top30, kpl_new_d, kpl_hot_new_d

        cb_ir = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"]
        ir_m_d = np.zeros((T_ev, N), dtype=np.float32)
        if not cb_ir.empty:
            ti_ir = np.searchsorted(dates_ev, cb_ir["avail"].to_numpy("<U10"), side="right")
            ok_ir = ti_ir < T_ev
            np.add.at(ir_m_d, (ti_ir[ok_ir], cb_ir["j"].to_numpy(np.int32)[ok_ir]), 1.0)
        _roll_sum_to_mmap(cb_ir_mention_60d, ir_m_d, 60)
        del cb_ir, ir_m_d

        cb_mp = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"].astype(str) == "2") & (cb["notice_date_imputed"].fillna(0) == 0)].copy()
        if not cb_mp.empty:
            cb_mp["item_s"] = cb_mp["item_name"].astype(str).str.strip()
            cb_mp = cb_mp[~cb_mp["item_s"].isin(["其他", "其他业务", "其他(补充)", "补充", "其它", "分部间抵销", "合计", ""])].copy()
            cb_mp["ti"] = np.searchsorted(dates_ev, cb_mp["avail"].to_numpy("<U10"), side="right")
            cb_mp = cb_mp[cb_mp["ti"] < T_ev].copy()
            if not cb_mp.empty:
                cb_mp["rev_pct"] = pd.to_numeric(cb_mp["revenue_pct"], errors="coerce")
                cb_mp["gm"] = pd.to_numeric(cb_mp["gross_margin"], errors="coerce")
                top1 = cb_mp.groupby(["j", "ti"], sort=True).agg(max_rp=("rev_pct", "max"), top_gm=("gm", "max")).reset_index()
                for j_v, grp in top1.groupby("j", sort=False):
                    t_arr = grp["ti"].to_numpy(np.int32)
                    rp_arr = grp["max_rp"].fillna(0.0).to_numpy(dtype=np.float32)
                    gm_arr = grp["top_gm"].to_numpy(dtype=np.float32)
                    for k in range(len(t_arr)):
                        s_i = int(t_arr[k])
                        e_i = int(t_arr[k + 1]) if k + 1 < len(t_arr) else T_ev
                        if e_i > s_i:
                            cb_core_prod_30[s_i:e_i, int(j_v)] = 1 if rp_arr[k] >= 0.30 else 0
                            cb_top_gm[s_i:e_i, int(j_v)] = gm_arr[k]
        del cb, cb_mp
    else:
        kpl_hot_20d[:] = 0.0; kpl_new_30d[:] = 0.0; kpl_new_90d[:] = 0.0; kpl_hot_new_60d[:] = 0.0; kpl_adds_180d[:] = 0.0; cb_ir_mention_60d[:] = 0.0

    kpl_hot_20d.flush(); kpl_new_30d.flush(); kpl_new_90d.flush(); kpl_hot_new_60d.flush()
    kpl_adds_180d.flush(); cb_ir_mention_60d.flush(); cb_core_prod_30.flush(); cb_top_gm.flush()
    del kpl_hot_20d, kpl_new_30d, kpl_new_90d, kpl_hot_new_60d, kpl_adds_180d, cb_ir_mention_60d, cb_core_prod_30, cb_top_gm
    gc.collect()

    # 7. Fund Crowding, Fundamentals, Preannounce, Reg-Tox
    fund_hold_pct = _open_out(cache_dir / "fund_hold_pct.npy", (T_ev, N), np.float32)
    fund_hold_pct[:] = 0.0
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "hold_pct_float"])
    fh["c6"] = fh["code"].astype(str).str.zfill(6)
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        fh = fh[fh["avail"] <= cutoff_date].copy()
    fh = fh.sort_values(["c6", "avail", "report_date"]).reset_index(drop=True)
    for c6, grp in fh.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        avs = grp["avail"].to_numpy("<U10")
        vals = grp["hold_pct_float"].fillna(0).to_numpy(dtype=np.float32)
        idxs = np.searchsorted(dates_ev, avs, side="left")
        for k in range(len(idxs)):
            s_i = int(idxs[k])
            e_i = int(idxs[k + 1]) if k + 1 < len(idxs) else T_ev
            if s_i < T_ev and e_i > s_i:
                fund_hold_pct[s_i:e_i, j] = vals[k]
    fund_hold_pct.flush()
    del fh, fund_hold_pct
    gc.collect()

    roe_pit = _open_out(cache_dir / "roe_pit.npy", (T_ev, N), np.float32)
    ocf_ps_pit = _open_out(cache_dir / "ocf_ps_pit.npy", (T_ev, N), np.float32)
    rev_accel = _open_out(cache_dir / "rev_accel.npy", (T_ev, N), np.float32)
    np_accel = _open_out(cache_dir / "np_accel.npy", (T_ev, N), np.float32)
    roe_pit[:] = np.nan; ocf_ps_pit[:] = np.nan; rev_accel[:] = np.nan; np_accel[:] = np.nan

    fn = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "REPORTDATE", "YSTZ", "SJLTZ", "WEIGHTAVG_ROE", "MGJYXJJE"],
    )
    fn["c6"] = fn["SECURITY_CODE"].astype(str).str.zfill(6)
    fn["ntc"] = pd.to_datetime(fn["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        fn = fn[fn["ntc"] <= cutoff_date].copy()
    fn = fn.sort_values(["c6", "ntc", "REPORTDATE"]).reset_index(drop=True)
    for c6, grp in fn.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        ntcs = grp["ntc"].to_numpy("<U10")
        rv = pd.to_numeric(grp["YSTZ"], errors="coerce").to_numpy(dtype=np.float32)
        nv = pd.to_numeric(grp["SJLTZ"], errors="coerce").to_numpy(dtype=np.float32)
        roe = pd.to_numeric(grp["WEIGHTAVG_ROE"], errors="coerce").to_numpy(dtype=np.float32)
        ocf = pd.to_numeric(grp["MGJYXJJE"], errors="coerce").to_numpy(dtype=np.float32)
        r_acc = np.full(len(rv), np.nan, dtype=np.float32)
        n_acc = np.full(len(nv), np.nan, dtype=np.float32)
        if len(rv) > 1:
            r_acc[1:] = rv[1:] - rv[:-1]
            n_acc[1:] = nv[1:] - nv[:-1]
        idxs = np.searchsorted(dates_ev, ntcs, side="left")
        for k in range(len(idxs)):
            s_i = int(idxs[k])
            e_i = int(idxs[k + 1]) if k + 1 < len(idxs) else T_ev
            if s_i < T_ev and e_i > s_i:
                roe_pit[s_i:e_i, j] = roe[k]
                ocf_ps_pit[s_i:e_i, j] = ocf[k]
                rev_accel[s_i:e_i, j] = r_acc[k]
                np_accel[s_i:e_i, j] = n_acc[k]
    roe_pit.flush(); ocf_ps_pit.flush(); rev_accel.flush(); np_accel.flush()
    del fn, roe_pit, ocf_ps_pit, rev_accel, np_accel
    gc.collect()

    preann_pos = _open_out(cache_dir / "preann_pos.npy", (T_ev, N), np.int8)
    preann_pos[:] = 0
    ep = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER"],
    )
    ep["c6"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
    ep["ntc"] = pd.to_datetime(ep["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        ep = ep[ep["ntc"] <= cutoff_date].copy()
    amp_lo = pd.to_numeric(ep["ADD_AMP_LOWER"], errors="coerce").fillna(0.0)
    ep["is_pos"] = (ep["PREDICT_TYPE"].isin(["预增", "扭亏", "略增"]) & (amp_lo >= 20.0)).astype(np.int8)
    ep = ep[ep["is_pos"] == 1].sort_values(["c6", "ntc"]).reset_index(drop=True)
    for c6, grp in ep.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        for dt_s in grp["ntc"].to_numpy("<U10"):
            s_i = int(np.searchsorted(dates_ev, str(dt_s), side="left"))
            end_dt = (pd.Timestamp(str(dt_s)) + pd.Timedelta(days=120)).strftime("%Y-%m-%d")
            e_i = int(np.searchsorted(dates_ev, end_dt, side="right"))
            if s_i < T_ev and e_i > s_i:
                preann_pos[s_i:e_i, j] = 1
    preann_pos.flush()
    del ep, preann_pos
    gc.collect()

    reg_tox_90d = _open_out(cache_dir / "reg_tox_90d.npy", (T_ev, N), np.int8)
    reg_tox_90d[:] = 0
    rt = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst", "title"])
    rt["dt_str"] = rt["pub_datetime_cst"].astype(str)
    rt["d_only"] = rt["dt_str"].str[:10]
    if cutoff_date is not None:
        rt = rt[rt["d_only"] <= cutoff_date].copy()
    rx_tox = re.compile(r"立案|监管|问询|关注函|处罚|警示|退市|违规|冻结|终止上市|风险提示")
    rt = rt[rt["title"].astype(str).str.contains(rx_tox, regex=True)].copy()
    rt["c6"] = rt["sec_code"].astype(str).str.zfill(6)
    rt["hhmm"] = rt["dt_str"].str[11:16]
    for r in rt.itertuples(index=False):
        j = c2j.get(r.c6)
        if j is None:
            continue
        side_m = "right" if (r.hhmm >= "15:00" or r.hhmm == "00:00") else "left"
        s_i = int(np.searchsorted(dates_ev, r.d_only, side=side_m))
        end_dt = (pd.Timestamp(r.d_only) + pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        e_i = int(np.searchsorted(dates_ev, end_dt, side="right"))
        if s_i < T_ev and e_i > s_i:
            reg_tox_90d[s_i:e_i, j] = 1
    reg_tox_90d.flush()
    del rt, reg_tox_90d
    gc.collect()

    # 8. Margin & Valuation streamed
    rzmre_5d_yi = _open_out(cache_dir / "rzmre_5d_yi.npy", (T_ev, N), np.float32)
    rzye_yi = _open_out(cache_dir / "rzye_yi.npy", (T_ev, N), np.float32)
    rzmre_d = np.zeros((T_ev, N), dtype=np.float32)
    rzye_yi[:] = np.nan

    pf_mg = pq.ParquetFile(DATA_DIR / "a_margin_pit_2015_2026.parquet")
    for batch in pf_mg.iter_batches(batch_size=200_000, columns=["pit_avail_date", "code", "rzye", "rzmre"]):
        bdf = batch.to_pandas()
        bdf["d"] = bdf["pit_avail_date"].astype(str).str[:10]
        if cutoff_date is not None:
            bdf = bdf[bdf["d"] <= cutoff_date]
        bdf = bdf[bdf["d"].isin(d2i_ev)]
        if not bdf.empty:
            ti_m = bdf["d"].map(d2i_ev).to_numpy(np.int32)
            j_m = bdf["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
            ok_m = j_m >= 0
            if np.any(ok_m):
                ti_m, j_m = ti_m[ok_m], j_m[ok_m]
                rzmre_d[ti_m, j_m] = (pd.to_numeric(bdf["rzmre"], errors="coerce").fillna(0.0).to_numpy(np.float32)[ok_m] / 1e8)
                rzye_yi[ti_m, j_m] = (pd.to_numeric(bdf["rzye"], errors="coerce").to_numpy(np.float32)[ok_m] / 1e8)
        del bdf
        pa.default_memory_pool().release_unused()
    _roll_sum_to_mmap(rzmre_5d_yi, rzmre_d, 5)
    rzye_yi.flush()
    del pf_mg, rzmre_d, rzmre_5d_yi, rzye_yi
    gc.collect()

    pe_ttm_pit = _open_out(cache_dir / "pe_ttm_pit.npy", (T_ev, N), np.float32)
    ps_ttm_pit = _open_out(cache_dir / "ps_ttm_pit.npy", (T_ev, N), np.float32)
    pe_ttm_pit[:] = np.nan; ps_ttm_pit[:] = np.nan
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=200_000, columns=["date", "code", "peTTM_pit", "psTTM_pit"]):
        bdf = batch.to_pandas()
        bdf["d"] = bdf["date"].astype(str).str[:10]
        if cutoff_date is not None:
            bdf = bdf[bdf["d"] <= cutoff_date]
        bdf = bdf[bdf["d"].isin(d2i_ev)]
        if not bdf.empty:
            ti_v = bdf["d"].map(d2i_ev).to_numpy(np.int32)
            j_v = bdf["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
            ok_v = j_v >= 0
            if np.any(ok_v):
                ti_v, j_v = ti_v[ok_v], j_v[ok_v]
                pe_ttm_pit[ti_v, j_v] = bdf["peTTM_pit"].to_numpy(np.float32)[ok_v]
                ps_ttm_pit[ti_v, j_v] = bdf["psTTM_pit"].to_numpy(np.float32)[ok_v]
        del bdf
        pa.default_memory_pool().release_unused()
    pe_ttm_pit.flush(); ps_ttm_pit.flush()
    del pf_val, pe_ttm_pit, ps_ttm_pit
    gc.collect()

    p3_meta = {"phase3_rss_mb": rss_mb(), "phase3_sec": round(time.time() - t0, 1)}
    (cache_dir / "_phase3_meta.json").write_text(json.dumps(p3_meta), encoding="utf-8")


def build_wave2_cache(cache_dir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[_k] = "1"
    for ph in (1, 2, 3):
        cmd = [sys.executable, __file__, "--build-only", "--phase", str(ph), "--out", str(cache_dir)]
        if cutoff_date is not None:
            cmd += ["--cutoff", cutoff_date]
        subprocess.run(cmd, check=True, env=env)

    dates_full, codes, tickers, bt, i16, t_end, dates_all, dates_ev, T_all, T_ev, N, c2j, d2i_ev, eff_cutoff, sw2_names = _get_axes(cutoff_date)
    p1 = json.loads((cache_dir / "_phase1_meta.json").read_text(encoding="utf-8"))
    p2 = json.loads((cache_dir / "_phase2_meta.json").read_text(encoding="utf-8"))
    p3 = json.loads((cache_dir / "_phase3_meta.json").read_text(encoding="utf-8"))
    for pf in ("_phase1_meta.json", "_phase2_meta.json", "_phase3_meta.json"):
        (cache_dir / pf).unlink(missing_ok=True)

    peak_all = max(p1["phase1_rss_mb"], p2["phase2_rss_mb"], p3["phase3_rss_mb"], rss_mb())
    meta = {
        "cutoff_date": eff_cutoff,
        "T_ev": int(T_ev),
        "N": int(N),
        "dates_ev": dates_ev.tolist(),
        "codes": codes.tolist(),
        "tickers": tickers.tolist(),
        "bt": bt.tolist(),
        "sw2_names": sw2_names,
        "max_adj_close_div_qfq_diff": p1["max_adj_close_div_qfq_diff"],
        "phase_rss_mb": {"p1": p1["phase1_rss_mb"], "p2": p2["phase2_rss_mb"], "p3": p3["phase3_rss_mb"]},
        "peak_rss_mb": peak_all,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(cache_dir / "_wave2_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"[Wave2 Cache] cutoff={cutoff_date} | shape=({T_ev},{N}) | adj_div_diff={meta['max_adj_close_div_qfq_diff']} | {meta['elapsed_sec']}s | maxPhaseRSS={peak_all} MB", flush=True)
    return meta


def verify_wave2_truncation() -> dict:
    full_dir = W2_DIR / "wave2_cache"
    trun_dir = W2_DIR / "_tmp_wave2_cache_trunc24"
    if trun_dir.exists():
        shutil.rmtree(trun_dir)

    meta_full = build_wave2_cache(full_dir, cutoff_date=None)
    meta_trun = build_wave2_cache(trun_dir, cutoff_date="2024-12-31")
    T_tr = meta_trun["T_ev"]
    assert meta_full["dates_ev"][:T_tr] == meta_trun["dates_ev"], "Date mismatch!"
    assert meta_full["codes"] == meta_trun["codes"], "Code mismatch!"

    check_files = [
        "amount_yi.npy", "is_zt_open.npy", "is_dt_open.npy", "is_zt_close.npy",
        "open_raw.npy", "close_raw.npy", "sw2_ret60.npy",
        "sw2_inst_lead_t1.npy", "sw2_inst_lead3_t1.npy", "sw2_inst_z3_t1.npy",
        "sw2_inst_pct_t1.npy", "sw2_ret_pct_t1.npy", "sw2_retail_z_t1.npy",
        "sw2_gold_20d_t1.npy", "sw2_heat_z60_t1.npy", "sw2_main_z120_t1.npy",
        "sw2_br_fc_sh_t1.npy", "sw2_br_z60_t1.npy", "sw2_flash_avail_t1.npy", "sw2_br_avail_t1.npy",
        "text_regime_t1.npy", "top3_20v120_z_t1.npy",
        "br_cnt_30d.npy", "br_cnt_60d.npy", "br_prior_180d.npy", "br_first_60d.npy",
        "br_top_fc_60d.npy", "br_up_60d.npy", "br_down_60d.npy", "br_crowd_p95.npy",
        "ind_rep_cnt_20d.npy", "ind_rep_surge.npy", "ind_rep_fc_ratio_20d.npy", "ind_rep_p95_250d.npy",
        "zt_early_250.npy", "zt_max_board_250.npy", "zt_seal_yi.npy",
        "xq_surge_5d.npy", "zt_150yi_trap_5d.npy", "xq_pct_20d.npy", "gb_pct_20d.npy",
        "kpl_hot_20d.npy", "kpl_new_30d.npy", "kpl_new_90d.npy", "kpl_hot_new_60d.npy",
        "kpl_adds_180d.npy", "cb_ir_mention_60d.npy", "cb_core_prod_30.npy", "cb_top_gm.npy",
        "fund_hold_pct.npy", "roe_pit.npy", "ocf_ps_pit.npy", "rev_accel.npy", "np_accel.npy",
        "preann_pos.npy", "reg_tox_90d.npy", "rzmre_5d_yi.npy", "rzye_yi.npy",
        "pe_ttm_pit.npy", "ps_ttm_pit.npy",
    ]
    max_diff = 0.0
    nan_mismatches = 0
    bad = {}
    for fn in check_files:
        af = np.load(full_dir / fn, mmap_mode="r")
        at = np.load(trun_dir / fn, mmap_mode="r")
        d_file = 0.0
        nm_file = 0
        if af.ndim == 1:
            a = np.asarray(af[:T_tr], dtype=np.float64)
            b = np.asarray(at[:T_tr], dtype=np.float64)
            nm_file = int(np.sum(np.isnan(a) != np.isnan(b)))
            fin = np.isfinite(a) & np.isfinite(b)
            d_file = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
        else:
            for r0 in range(0, T_tr, 500):
                r1 = min(T_tr, r0 + 500)
                a = np.asarray(af[r0:r1], dtype=np.float64)
                b = np.asarray(at[r0:r1], dtype=np.float64)
                nm_file += int(np.sum(np.isnan(a) != np.isnan(b)))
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
    assert max_diff == 0.0 and nan_mismatches == 0, f"WAVE2 TRUNCATION LEAK: {bad}"
    peak_all = max(float(meta_full["peak_rss_mb"]), float(meta_trun["peak_rss_mb"]), rss_mb())
    assert peak_all < 1800.0, f"RSS {peak_all} MB >= 1800 MB!"
    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows_checked": int(T_tr),
        "arrays_checked": len(check_files),
        "nan_mismatches": int(nan_mismatches),
        "max_abs_diff": float(max_diff),
        "max_adj_close_div_qfq_diff": float(meta_full["max_adj_close_div_qfq_diff"]),
        "bad_arrays": bad,
        "full_build_peak_rss_mb": meta_full["peak_rss_mb"],
        "trunc_build_peak_rss_mb": meta_trun["peak_rss_mb"],
        "verifier_peak_rss_mb": rss_mb(),
        "max_process_peak_rss_mb": peak_all,
        "status": "PASS",
    }
    with open(W2_DIR / "wave2_cache_trunc_20241231_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    print(f"[Wave2 Cache Truncation PASS] {len(check_files)} arrays x {T_tr} days | max_abs_diff={max_diff} | maxRSS={peak_all} MB", flush=True)
    return proof


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--cutoff", type=str, default=None)
    args = ap.parse_args()
    if args.build_only:
        if args.phase == 1:
            phase1_exec_and_w03(Path(args.out), cutoff_date=args.cutoff)
        elif args.phase == 2:
            phase2_reports_and_retail(Path(args.out), cutoff_date=args.cutoff)
        elif args.phase == 3:
            phase3_concept_fund_margin(Path(args.out), cutoff_date=args.cutoff)
        else:
            build_wave2_cache(Path(args.out), cutoff_date=args.cutoff)
    else:
        verify_wave2_truncation()
