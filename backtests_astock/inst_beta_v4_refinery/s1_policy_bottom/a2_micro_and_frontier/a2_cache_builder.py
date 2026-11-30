#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
a2_cache_builder.py
Builds strictly causal, ultra-low-RSS (<1.0 GB via chunked numpy rolling & PyArrow streaming)
microstructure, W0-3 3-layer heat, W0-1 broker/industry reports, W0-2 KPL/IR/mainop concept,
ZT micro tape (incl. >=150yi limit-up x Xueqiu retail surge trap), fund crowding, reg-tox,
and valuation cache for S1_A2_MicroAndFrontier.
Includes physical `2024-12-31` truncation parity proof (`max_abs_diff == 0.0`).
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
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
A2_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_micro_and_frontier"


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


def build_a2_cache(cache_dir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)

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

    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw2_names = sw_vocab["sw2"]
    sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    n_sw2 = len(sw2_names)

    # 1. Execution, Raw Price/Limit-Price/Amount & Mega-Cap ZT base from W2B_RAW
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
    mega_zt_d = np.zeros((T_ev, N), dtype=np.float32)

    max_adj_formula_diff = 0.0
    chunk = 500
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

    amount_yi.flush(); is_zt_open.flush(); is_dt_open.flush(); is_zt_close.flush(); open_raw_ev.flush(); close_raw_ev.flush()
    del amount_yi, is_zt_open, is_dt_open, is_zt_close, open_raw_ev, close_raw_ev
    gc.collect()

    # 2. W0-3 PIT Flash, IR & 3-Layer Broker Industry Heat (SW2 level, 2021-2026)
    heat_p = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
    h_cols = [
        "trade_date", "theme_layer", "theme_name", "flash_avail_flag", "broker_report_avail_flag",
        "inst_lead_minus_retail_lag", "inst_lead_minus_retail_lag_3layer",
        "inst_ind_lead_z_3layer", "inst_lead_pct_rank", "retail_lag_pct_rank",
        "early_inst_golden_flag", "heat_z_60d", "mainline_20d_z120",
        "broker_first_cov_share", "broker_report_share_z_60d",
    ]
    hdf = pd.read_parquet(heat_p, columns=h_cols)
    hdf = hdf[hdf["theme_layer"] == "SW2"].copy()
    if cutoff_date is not None:
        hdf = hdf[hdf["trade_date"] <= cutoff_date].copy()
    hdf = hdf[hdf["trade_date"].isin(d2i_ev)].copy()

    sw2_inst_lead = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_lead3 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_z3 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_pct = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_ret_pct = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_gold_1d = np.zeros((T_ev, n_sw2), dtype=np.float32)
    sw2_heat_z60 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_main_z120 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_br_fc_sh = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_br_z60 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_flash_avail = np.zeros(T_ev, dtype=np.int8)

    ti_arr = hdf["trade_date"].map(d2i_ev).to_numpy(np.int32)
    gi_arr = hdf["theme_name"].map(sw2_to_id).fillna(-1).to_numpy(np.int32)
    ok_h = (gi_arr >= 0) & (gi_arr < n_sw2)
    ti_arr, gi_arr = ti_arr[ok_h], gi_arr[ok_h]
    hdf_ok = hdf.iloc[ok_h]

    sw2_inst_lead[ti_arr, gi_arr] = hdf_ok["inst_lead_minus_retail_lag"].to_numpy(np.float32)
    sw2_inst_lead3[ti_arr, gi_arr] = hdf_ok["inst_lead_minus_retail_lag_3layer"].to_numpy(np.float32)
    sw2_inst_z3[ti_arr, gi_arr] = hdf_ok["inst_ind_lead_z_3layer"].to_numpy(np.float32)
    sw2_inst_pct[ti_arr, gi_arr] = hdf_ok["inst_lead_pct_rank"].to_numpy(np.float32)
    sw2_ret_pct[ti_arr, gi_arr] = hdf_ok["retail_lag_pct_rank"].to_numpy(np.float32)
    sw2_gold_1d[ti_arr, gi_arr] = hdf_ok["early_inst_golden_flag"].fillna(0.0).to_numpy(np.float32)
    sw2_heat_z60[ti_arr, gi_arr] = hdf_ok["heat_z_60d"].to_numpy(np.float32)
    sw2_main_z120[ti_arr, gi_arr] = hdf_ok["mainline_20d_z120"].to_numpy(np.float32)
    sw2_br_fc_sh[ti_arr, gi_arr] = hdf_ok["broker_first_cov_share"].to_numpy(np.float32)
    sw2_br_z60[ti_arr, gi_arr] = hdf_ok["broker_report_share_z_60d"].to_numpy(np.float32)
    for ti_v, fl_v in zip(ti_arr, hdf_ok["flash_avail_flag"].fillna(0).to_numpy(np.int8)):
        if fl_v > 0:
            sw2_flash_avail[ti_v] = 1

    sw2_gold_20d = pd.DataFrame(sw2_gold_1d).rolling(20, min_periods=1).max().to_numpy(dtype=np.float32)
    np.save(cache_dir / "sw2_inst_lead.npy", sw2_inst_lead)
    np.save(cache_dir / "sw2_inst_lead3.npy", sw2_inst_lead3)
    np.save(cache_dir / "sw2_inst_z3.npy", sw2_inst_z3)
    np.save(cache_dir / "sw2_inst_pct.npy", sw2_inst_pct)
    np.save(cache_dir / "sw2_ret_pct.npy", sw2_ret_pct)
    np.save(cache_dir / "sw2_gold_20d.npy", sw2_gold_20d)
    np.save(cache_dir / "sw2_heat_z60.npy", sw2_heat_z60)
    np.save(cache_dir / "sw2_main_z120.npy", sw2_main_z120)
    np.save(cache_dir / "sw2_br_fc_sh.npy", sw2_br_fc_sh)
    np.save(cache_dir / "sw2_br_z60.npy", sw2_br_z60)
    np.save(cache_dir / "sw2_flash_avail.npy", sw2_flash_avail)
    del hdf, hdf_ok, sw2_inst_lead, sw2_inst_lead3, sw2_inst_z3, sw2_inst_pct, sw2_ret_pct
    del sw2_gold_1d, sw2_gold_20d, sw2_heat_z60, sw2_main_z120, sw2_br_fc_sh, sw2_br_z60, sw2_flash_avail
    gc.collect()

    # 3. W0-1 Broker Stock Reports & Industry Reports (strictly publish_date < T; NO cross-year eps_pred_y1!)
    br_cnt_60d = _open_out(cache_dir / "br_cnt_60d.npy", (T_ev, N), np.float32)
    br_first_60d = _open_out(cache_dir / "br_first_60d.npy", (T_ev, N), np.float32)
    br_up_60d = _open_out(cache_dir / "br_up_60d.npy", (T_ev, N), np.float32)

    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "title", "is_first_coverage", "rating_change_label"],
    )
    br["pdate"] = br["publish_date"].astype(str).str[:10]
    if cutoff_date is not None:
        br = br[br["pdate"] < cutoff_date].copy()
    br["c6"] = br["code"].astype(str).str.zfill(6)
    br["j"] = br["c6"].map(c2j).fillna(-1).astype(np.int32)
    br = br[br["j"] >= 0].copy()
    br["ti"] = np.searchsorted(dates_ev, br["pdate"].to_numpy("<U10"), side="right")
    br = br[br["ti"] < T_ev].reset_index(drop=True)

    br_daily_cnt = np.zeros((T_ev, N), dtype=np.float32)
    br_daily_first = np.zeros((T_ev, N), dtype=np.float32)
    br_daily_up = np.zeros((T_ev, N), dtype=np.float32)

    tis = br["ti"].to_numpy(np.int32)
    js = br["j"].to_numpy(np.int32)
    np.add.at(br_daily_cnt, (tis, js), 1.0)
    is_fc = br["is_first_coverage"].fillna(False).to_numpy(bool)
    if np.any(is_fc):
        np.add.at(br_daily_first, (tis[is_fc], js[is_fc]), 1.0)
    rx_up_t = re.compile(r"上调|超预期|上修|盈利预测上|大超|超市场预期")
    is_up = is_fc | (br["rating_change_label"].astype(str) == "调高").to_numpy(bool) | br["title"].astype(str).str.contains(rx_up_t, regex=True).to_numpy(bool)
    if np.any(is_up):
        np.add.at(br_daily_up, (tis[is_up], js[is_up]), 1.0)

    _roll_sum_to_mmap(br_cnt_60d, br_daily_cnt, 60)
    _roll_sum_to_mmap(br_first_60d, br_daily_first, 60)
    _roll_sum_to_mmap(br_up_60d, br_daily_up, 60)
    del br, br_daily_cnt, br_daily_first, br_daily_up, br_cnt_60d, br_first_60d, br_up_60d
    gc.collect()

    # Industry reports (SW2 surge; exclude 头豹研究院 per 2023+ drift rule)
    ir = pd.read_parquet(DATA_DIR / "a_industry_reports_5y_pit.parquet", columns=["publish_date", "industry_name", "org_name"])
    ir = ir[ir["org_name"].astype(str) != "头豹研究院"].copy()
    ir["pdate"] = ir["publish_date"].astype(str).str[:10]
    if cutoff_date is not None:
        ir = ir[ir["pdate"] < cutoff_date].copy()
    ir["gi"] = ir["industry_name"].map(sw2_to_id).fillna(-1).astype(np.int32)
    ir = ir[(ir["gi"] >= 0) & (ir["gi"] < n_sw2)].copy()
    ir["ti"] = np.searchsorted(dates_ev, ir["pdate"].to_numpy("<U10"), side="right")
    ir = ir[ir["ti"] < T_ev]
    ir_daily = np.zeros((T_ev, n_sw2), dtype=np.float32)
    np.add.at(ir_daily, (ir["ti"].to_numpy(np.int32), ir["gi"].to_numpy(np.int32)), 1.0)
    ir_20 = pd.DataFrame(ir_daily).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_60 = pd.DataFrame(ir_daily).rolling(60, min_periods=5).sum().to_numpy(dtype=np.float32)
    ind_rep_surge = (ir_20 / np.maximum(ir_60 / 3.0, 0.5)).astype(np.float32)
    np.save(cache_dir / "ind_rep_cnt_20d.npy", ir_20)
    np.save(cache_dir / "ind_rep_surge.npy", ind_rep_surge)
    del ir, ir_daily, ir_20, ir_60, ind_rep_surge
    gc.collect()

    # 4. ZT Micro Tape + Xueqiu Individual Stock Surge (strictly created_time_str <= T 15:00, NEVER d1_date!)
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

    # Xueqiu posts strictly by created_time_str <= T 15:00 + >=150yi Mega ZT Trap
    xq_db = DATA_DIR / "xueqiu_guba_5y_pit.db"
    con_xq = sqlite3.connect(f"file:{xq_db}?mode=ro", uri=True)
    q_xq = "SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2016-01-01'"
    if cutoff_date is not None:
        q_xq += f" AND created_time_str <= '{cutoff_date} 15:00:00'"
    xq_df = pd.read_sql(q_xq, con_xq)
    con_xq.close()

    xq_d_cnt = np.zeros((T_ev, N), dtype=np.float32)
    if not xq_df.empty:
        xq_df["j"] = xq_df["symbol"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        xq_df = xq_df[xq_df["j"] >= 0].copy()
        d_part = xq_df["created_time_str"].astype(str).str[:10].to_numpy("<U10")
        h_part = xq_df["created_time_str"].astype(str).str[11:16].to_numpy("<U5")
        # Map <= 15:00 to T (left), > 15:00 to next trading day (right)
        idx_l = np.searchsorted(dates_ev, d_part, side="left")
        idx_r = np.searchsorted(dates_ev, d_part, side="right")
        ti_xq = np.where(h_part >= "15:00", idx_r, idx_l)
        ok_xq = ti_xq < T_ev
        np.add.at(xq_d_cnt, (ti_xq[ok_xq], xq_df["j"].to_numpy(np.int32)[ok_xq]), 1.0)
    del xq_df

    xq_surge_5d = _open_out(cache_dir / "xq_surge_5d.npy", (T_ev, N), np.float32)
    zt_150yi_trap_5d = _open_out(cache_dir / "zt_150yi_trap_5d.npy", (T_ev, N), np.int8)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        sub = xq_d_cnt[:, c0:c1].astype(np.float64)
        cs = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub, axis=0)])
        lo5 = np.maximum(0, np.arange(T_ev) - 4)
        lo60 = np.maximum(0, np.arange(T_ev) - 59)
        s5 = cs[1:] - cs[lo5]
        s60 = cs[1:] - cs[lo60]
        srg = (s5 / 5.0) / np.maximum(s60 / 60.0, 0.2)
        xq_surge_5d[:, c0:c1] = srg.astype(np.float32)

        trap_d = (mega_zt_d[:, c0:c1] > 0) & (srg >= 1.5)
        cs_t = np.vstack([np.zeros((1, c1 - c0), dtype=np.int32), np.cumsum(trap_d.astype(np.int32), axis=0)])
        zt_150yi_trap_5d[:, c0:c1] = ((cs_t[1:] - cs_t[lo5]) > 0).astype(np.int8)

    xq_surge_5d.flush(); zt_150yi_trap_5d.flush()
    del xq_d_cnt, mega_zt_d, xq_surge_5d, zt_150yi_trap_5d
    gc.collect()

    # 5. KPL PIT Hot & New Concept Inclusion (2018-2026)
    kpl_hot_20d = _open_out(cache_dir / "kpl_hot_20d.npy", (T_ev, N), np.float32)
    kpl_new_20d = _open_out(cache_dir / "kpl_new_20d.npy", (T_ev, N), np.float32)
    kpl_hot_d = np.zeros((T_ev, N), dtype=np.float32)
    kpl_new_d = np.zeros((T_ev, N), dtype=np.float32)
    kp_path = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
    if kp_path.exists():
        last_plate_ti: dict[tuple[int, str], int] = {}
        with open(kp_path, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                if cutoff_date is not None and dt > cutoff_date:
                    continue
                ti = d2i_ev.get(dt)
                if ti is None:
                    continue
                seen_j_today = set()
                for pl in obj.get("plates", []):
                    pname = str(pl.get("plate", ""))
                    for st in pl.get("stocks", []):
                        if isinstance(st, list) and len(st) >= 1:
                            j = c2j.get(str(st[0]).zfill(6))
                            if j is None:
                                continue
                            if j not in seen_j_today:
                                kpl_hot_d[ti, j] = 1.0
                                seen_j_today.add(j)
                            key_p = (j, pname)
                            prev_ti = last_plate_ti.get(key_p, -999)
                            if ti - prev_ti > 60:
                                kpl_new_d[ti, j] += 1.0
                            last_plate_ti[key_p] = ti
        del last_plate_ti
    _roll_sum_to_mmap(kpl_hot_20d, kpl_hot_d, 20)
    _roll_sum_to_mmap(kpl_new_20d, kpl_new_d, 20)
    del kpl_hot_d, kpl_new_d, kpl_hot_20d, kpl_new_20d
    gc.collect()

    # 6. Fund Crowding, Fundamentals, Preannounce, Reg-Tox, W0-2 Concept/Business PIT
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

    # W0-2 Concept & Mainop Business PIT (strictly pit_avail_date; ZERO post-hoc summary columns!)
    cb_kpl_first_60d = _open_out(cache_dir / "cb_kpl_first_60d.npy", (T_ev, N), np.float32)
    cb_ir_mention_60d = _open_out(cache_dir / "cb_ir_mention_60d.npy", (T_ev, N), np.float32)
    cb_emerg_biz_1y = _open_out(cache_dir / "cb_emerg_biz_1y.npy", (T_ev, N), np.float32)
    cb_top_gm = _open_out(cache_dir / "cb_top_gm.npy", (T_ev, N), np.float32)
    cb_top_gm[:] = np.nan

    cb_p = DATA_DIR / "a_concept_business_pit.parquet"
    if cb_p.exists():
        cb = pd.read_parquet(
            cb_p,
            columns=["record_type", "pit_avail_date", "code", "revenue_pct", "gross_margin"],
        )
        cb["avail"] = cb["pit_avail_date"].astype(str).str[:10]
        if cutoff_date is not None:
            cb = cb[cb["avail"] <= cutoff_date].copy()
        cb["j"] = cb["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        cb = cb[cb["j"] >= 0].copy()

        kpl_f_d = np.zeros((T_ev, N), dtype=np.float32)
        ir_m_d = np.zeros((T_ev, N), dtype=np.float32)

        cb_kpl = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"]
        if not cb_kpl.empty:
            ti_k = np.searchsorted(dates_ev, cb_kpl["avail"].to_numpy("<U10"), side="left")
            ok_k = ti_k < T_ev
            np.add.at(kpl_f_d, (ti_k[ok_k], cb_kpl["j"].to_numpy(np.int32)[ok_k]), 1.0)

        cb_ir = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"]
        if not cb_ir.empty:
            if cutoff_date is not None:
                cb_ir = cb_ir[cb_ir["avail"] < cutoff_date].copy()
            if not cb_ir.empty:
                ti_ir = np.searchsorted(dates_ev, cb_ir["avail"].to_numpy("<U10"), side="right")
                ok_ir = ti_ir < T_ev
                np.add.at(ir_m_d, (ti_ir[ok_ir], cb_ir["j"].to_numpy(np.int32)[ok_ir]), 1.0)

        cb_mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
        if not cb_mp.empty:
            ti_mp = np.searchsorted(dates_ev, cb_mp["avail"].to_numpy("<U10"), side="left")
            cb_mp["ti"] = ti_mp
            core_mp = cb_mp[(cb_mp["ti"] < T_ev) & (cb_mp["revenue_pct"].fillna(0) >= 0.25) & cb_mp["gross_margin"].notna()]
            if not core_mp.empty:
                gm_agg = core_mp.groupby(["j", "ti"], sort=True)["gross_margin"].max().reset_index()
                for j_v, grp in gm_agg.groupby("j", sort=False):
                    t_arr = grp["ti"].to_numpy(np.int32)
                    g_arr = grp["gross_margin"].to_numpy(dtype=np.float32)
                    for k in range(len(t_arr)):
                        s_i = int(t_arr[k])
                        e_i = int(t_arr[k + 1]) if k + 1 < len(t_arr) else T_ev
                        if e_i > s_i:
                            cb_top_gm[s_i:e_i, int(j_v)] = g_arr[k]

        em_add_d = (kpl_f_d + ir_m_d).astype(np.float32)
        _roll_sum_to_mmap(cb_kpl_first_60d, kpl_f_d, 60)
        _roll_sum_to_mmap(cb_ir_mention_60d, ir_m_d, 60)
        _roll_sum_to_mmap(cb_emerg_biz_1y, em_add_d, 250)
        del cb, cb_kpl, cb_ir, cb_mp, kpl_f_d, ir_m_d, em_add_d
    else:
        cb_kpl_first_60d[:] = 0.0; cb_ir_mention_60d[:] = 0.0; cb_emerg_biz_1y[:] = 0.0
        cb_kpl_first_60d.flush(); cb_ir_mention_60d.flush(); cb_emerg_biz_1y.flush()
    cb_top_gm.flush()
    del cb_kpl_first_60d, cb_ir_mention_60d, cb_emerg_biz_1y, cb_top_gm
    gc.collect()

    # 7. PIT Valuation streamed with batch_size=200_000 (< 800MB RSS)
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
    pe_ttm_pit.flush(); ps_ttm_pit.flush()
    del pf_val, pe_ttm_pit, ps_ttm_pit
    gc.collect()

    meta = {
        "cutoff_date": cutoff_date or str(dates_ev[-1]),
        "T_ev": int(T_ev),
        "N": int(N),
        "dates_ev": dates_ev.tolist(),
        "codes": codes.tolist(),
        "tickers": tickers.tolist(),
        "bt": bt.tolist(),
        "sw2_names": sw2_names,
        "max_adj_close_div_qfq_diff": max_adj_formula_diff,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(cache_dir / "_a2_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"[A2 Cache] cutoff={cutoff_date} | shape=({T_ev},{N}) | adj_div_diff={max_adj_formula_diff} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return meta


def verify_a2_truncation() -> dict:
    full_dir = A2_DIR / "a2_cache"
    trun_dir = A2_DIR / "_a2_cache_trunc24"
    if trun_dir.exists():
        shutil.rmtree(trun_dir)

    # Run builds in isolated subprocesses so each build's OS mmap RSS stays strictly < 1.2 GB!
    env = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[_k] = "1"
    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(full_dir)], check=True, env=env)
    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(trun_dir), "--cutoff", "2024-12-31"], check=True, env=env)

    meta_full = json.loads((full_dir / "_a2_meta.json").read_text(encoding="utf-8"))
    meta_trun = json.loads((trun_dir / "_a2_meta.json").read_text(encoding="utf-8"))
    T_tr = meta_trun["T_ev"]
    assert meta_full["dates_ev"][:T_tr] == meta_trun["dates_ev"], "Date mismatch!"
    assert meta_full["codes"] == meta_trun["codes"], "Code mismatch!"

    check_files = [
        "amount_yi.npy", "is_zt_open.npy", "is_dt_open.npy", "is_zt_close.npy",
        "open_raw.npy", "close_raw.npy",
        "sw2_inst_lead.npy", "sw2_inst_lead3.npy", "sw2_inst_z3.npy",
        "sw2_inst_pct.npy", "sw2_ret_pct.npy", "sw2_gold_20d.npy",
        "sw2_heat_z60.npy", "sw2_main_z120.npy", "sw2_br_fc_sh.npy", "sw2_br_z60.npy", "sw2_flash_avail.npy",
        "br_cnt_60d.npy", "br_first_60d.npy", "br_up_60d.npy",
        "ind_rep_cnt_20d.npy", "ind_rep_surge.npy",
        "zt_early_250.npy", "zt_max_board_250.npy", "zt_seal_yi.npy",
        "xq_surge_5d.npy", "zt_150yi_trap_5d.npy",
        "kpl_hot_20d.npy", "kpl_new_20d.npy",
        "fund_hold_pct.npy", "roe_pit.npy", "ocf_ps_pit.npy",
        "rev_accel.npy", "np_accel.npy", "preann_pos.npy", "reg_tox_90d.npy",
        "cb_kpl_first_60d.npy", "cb_ir_mention_60d.npy", "cb_emerg_biz_1y.npy", "cb_top_gm.npy",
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
    assert max_diff == 0.0 and nan_mismatches == 0, f"A2 TRUNCATION LEAK: {bad}"
    peak_all = max(float(meta_full["peak_rss_mb"]), float(meta_trun["peak_rss_mb"]), rss_mb())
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
    with open(A2_DIR / "a2_cache_trunc_20241231_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    print(f"[A2 Cache Truncation PASS] {len(check_files)} arrays x {T_tr} days | max_abs_diff={max_diff} | maxRSS={peak_all} MB", flush=True)
    return proof


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--cutoff", type=str, default=None)
    args = ap.parse_args()
    if args.build_only:
        build_a2_cache(Path(args.out), cutoff_date=args.cutoff)
    else:
        verify_a2_truncation()
