#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_230plus_pit_pool.py
===============================
Step 1 & Step 3 Data Foundation:
Builds the minimal-physical-filter Mother Pool for:
  "Multi-Wave Mainline Resonance Day-2 First-Board (10cm + 20cm Dual-Track)"
Condition at T-1 (sig_date):
  - Stock is NOT limit-up & NOT consec board on T-1 (~is_zt & streak == 0)
  - Stock belongs to a T-1 high-resonance mainline candidate pool
  - Minimal physical tradability & safety floor (non-ST, non-halt, non-tox, listed>=10d, close>=1.5, amt>=0.3亿, non-yizi on T)
Attaches >= 235 unique strictly PIT features across ALL 9 dimensions from ALL local PIT sources.
Runs physical 2024-12-31 truncation check proving max_drift == 0.0 across all feature columns.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _engine as eng  # noqa: E402

DATA_DIR = eng.DATA_DIR
THS_YZ_PQ = DATA_DIR / "ths_pit_youzi_5y.parquet"
LHB_CLEAN_PQ = DATA_DIR / "clean_lhb_5y.parquet"
MARGIN_PQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
VAL_PQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
IH_PQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
REGIME_PQ = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
CB_PQ = DATA_DIR / "a_concept_business_pit.parquet"
BROKER_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
TOX_PQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
IR_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)


def _attach_event_rolling_counts(
    cand_dates: np.ndarray,
    cand_codes: np.ndarray,
    events_by_code: dict[str, np.ndarray],
    cal_arr: np.ndarray,
    cal_d2i: dict[str, int],
    win_days: tuple[int, ...],
    prefix: str,
) -> dict[str, np.ndarray]:
    """Strictly PIT trailing trading-day window counts in [t - W + 1, t]."""
    M = len(cand_dates)
    out = {f"{prefix}_{w}d": np.zeros(M, dtype=np.int16) for w in win_days}
    out[f"{prefix}_tot"] = np.zeros(M, dtype=np.int32)
    cand_ti = np.array([cal_d2i.get(d, -1) for d in cand_dates], dtype=np.int32)

    ev_ti_by_c: dict[str, np.ndarray] = {}
    for c6, dts in events_by_code.items():
        idxs = np.searchsorted(cal_arr, dts, side="left")
        idxs = idxs[idxs < len(cal_arr)]
        if len(idxs):
            ev_ti_by_c[c6] = np.sort(idxs.astype(np.int32))

    by_c: dict[str, list[int]] = defaultdict(list)
    for idx_r, c6 in enumerate(cand_codes):
        if c6 in ev_ti_by_c:
            by_c[c6].append(idx_r)

    for c6, r_idxs in by_c.items():
        ev = ev_ti_by_c[c6]
        t_q = cand_ti[r_idxs]
        hi_pos = np.searchsorted(ev, t_q, side="right")
        out[f"{prefix}_tot"][r_idxs] = hi_pos.astype(np.int32)
        for w in win_days:
            lo_pos = np.searchsorted(ev, t_q - (w - 1), side="left")
            out[f"{prefix}_{w}d"][r_idxs] = np.maximum(0, hi_pos - lo_pos).astype(np.int16)
    return out


def build_pool_for_cutoff(cutoff: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    print(f"\n[Step 1] Building 235+ PIT Mother Pool <= {cutoff} ...", flush=True)
    ctx = eng.build_pit_context(cutoff=cutoff)
    cal = ctx["cal"]
    cal_arr = np.array(cal, dtype="<U10")
    d2i = ctx["d2i"]
    c2j = ctx["c2j"]
    T, N = ctx["T"], ctx["N"]
    K_sub = len(ctx["sub_ids"])

    # 1. Load stock_flow_chip_pit strictly <= cutoff
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "lock_top10_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
        "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
        "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
    ]
    df = pq.read_table(eng.STOCK_PQ, columns=cols, filters=[("date", "<=", cutoff)]).to_pandas()
    df = df[df["code6"].isin(c2j) & df["date"].isin(d2i) & df["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # 2. Strictly causal stock-level lags & rolling structures BEFORE Mother Pool slicing
    g = df.groupby("code6", sort=False)
    df["prev_date"] = g["date"].shift(1).fillna("")
    df["prev_ret"] = g["ret"].shift(1).fillna(0.0).astype(np.float32)
    df["prev2_ret"] = g["ret"].shift(2).fillna(0.0).astype(np.float32)
    df["prev_amt_yi"] = g["amt_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_turn"] = g["turn_pct"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_is_dt"] = g["is_dt"].shift(1).fillna(False).astype(bool)
    df["prev_dist_ma5"] = g["dist_ma5"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_dist_ma20"] = g["dist_ma20"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_amp_pct"] = ((g["high"].shift(1) - g["low"].shift(1)) / np.maximum(g["pre_close"].shift(1), 1e-4)).fillna(0.0).astype(np.float32)
    df["prev_lhb_inst_net_yi"] = g["lhb_inst_net_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_lhb_youzi_net_yi"] = g["lhb_youzi_net_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_rzjme_yi"] = g["rzjme_yi"].shift(1).fillna(0.0).astype(np.float32)

    df["ret_2d"] = ((1.0 + df["ret"]) * (1.0 + df["prev_ret"]) - 1.0).astype(np.float32)
    df["ret_3d"] = ((1.0 + df["ret_2d"]) * (1.0 + df["prev2_ret"]) - 1.0).astype(np.float32)
    df["ret_5d_ex_t1"] = ((1.0 + df["ret_5d"]) / np.maximum(1.0 + df["ret"], 0.1) - 1.0).astype(np.float32)

    # Box positions (20d & 60d strictly <= sig_date)
    qfq_s = np.where(df["qfq_factor"].to_numpy(np.float32) > 0, df["qfq_factor"].to_numpy(np.float32), 1.0)
    df["_ah"] = (df["high"].to_numpy(np.float32) / qfq_s).astype(np.float32)
    df["_al"] = (df["low"].to_numpy(np.float32) / qfq_s).astype(np.float32)
    df["_ac"] = df["adj_close"].to_numpy(np.float32)
    hi20 = df["_ah"].groupby(df["code6"], sort=False).rolling(20, min_periods=1).max().reset_index(level=0, drop=True).to_numpy(np.float32)
    lo20 = df["_al"].groupby(df["code6"], sort=False).rolling(20, min_periods=1).min().reset_index(level=0, drop=True).to_numpy(np.float32)
    hi60 = df["_ah"].groupby(df["code6"], sort=False).rolling(60, min_periods=1).max().reset_index(level=0, drop=True).to_numpy(np.float32)
    lo60 = df["_al"].groupby(df["code6"], sort=False).rolling(60, min_periods=1).min().reset_index(level=0, drop=True).to_numpy(np.float32)
    df["pos_20d_box"] = ((df["_ac"].to_numpy(np.float32) - lo20) / np.maximum(hi20 - lo20, 1e-4)).astype(np.float32)
    df["pos_60d_box"] = ((df["_ac"].to_numpy(np.float32) - lo60) / np.maximum(hi60 - lo60, 1e-4)).astype(np.float32)
    df["amp_20d_box"] = ((hi20 - lo20) / np.maximum(lo20, 1e-4)).astype(np.float32)
    df["amp_60d_box"] = ((hi60 - lo60) / np.maximum(lo60, 1e-4)).astype(np.float32)
    df["prev_hi20_adj"] = hi20

    # Trailing volume/ZT/LHB rolling structures
    zt_num = df["is_zt"].astype(np.float32)
    up_num = (df["ret"] > 0).astype(np.float32)
    red_num = (df["close"] > df["open"]).astype(np.float32)
    lim_s = np.where(df["mkt"] == "20cm", 0.20, 0.10)
    zt_px_s = np.round(df["pre_close"].to_numpy(np.float32) * (1.0 + lim_s) + 1e-9, 2)
    sig_touched_zt = (df["high"].to_numpy(np.float32) >= zt_px_s - 1e-4) & (~df["is_zt"].to_numpy(bool))
    df["sig_touched_zt"] = sig_touched_zt.astype(np.int8)
    df["sig_near_zt"] = (df["ret"].to_numpy(np.float32) >= lim_s * 0.5).astype(np.int8)

    df["zt_cnt_5d"] = zt_num.groupby(df["code6"], sort=False).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["zt_cnt_10d"] = zt_num.groupby(df["code6"], sort=False).rolling(10, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["zt_cnt_120d"] = zt_num.groupby(df["code6"], sort=False).rolling(120, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["broken_zt_20d"] = df["sig_touched_zt"].astype(np.float32).groupby(df["code6"], sort=False).rolling(20, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["broken_zt_60d"] = df["sig_touched_zt"].astype(np.float32).groupby(df["code6"], sort=False).rolling(60, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["max_streak_20d"] = df["streak"].astype(np.float32).groupby(df["code6"], sort=False).rolling(20, min_periods=1).max().reset_index(level=0, drop=True).astype(np.int16)
    df["max_streak_60d"] = df["streak"].astype(np.float32).groupby(df["code6"], sort=False).rolling(60, min_periods=1).max().reset_index(level=0, drop=True).astype(np.int16)
    df["up_days_5d"] = up_num.groupby(df["code6"], sort=False).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["red_days_5d"] = red_num.groupby(df["code6"], sort=False).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)

    amt_3d = df["amt_yi"].groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True)
    amt_5d = df["amt_yi"].groupby(df["code6"], sort=False).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)
    df["amt_3d_mean"] = (amt_3d / 3.0).astype(np.float32)
    df["amt_5d_mean"] = (amt_5d / 5.0).astype(np.float32)
    df["vol_contraction_3v20"] = (df["amt_3d_mean"] / np.maximum(df["amt_20d_mean"], 0.05)).astype(np.float32)
    df["amt_ratio_5d"] = (df["amt_yi"] / np.maximum(df["amt_5d_mean"], 0.05)).astype(np.float32)
    df["lhb_inst_3d_sum"] = df["lhb_inst_net_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df["lhb_youzi_3d_sum"] = df["lhb_youzi_net_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df["lhb_inst_10d_sum"] = df["lhb_inst_net_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(10, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df["lhb_youzi_10d_sum"] = df["lhb_youzi_net_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(10, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df["lhb_lasa_5d_max"] = df["lhb_lasa_buy_pct"].fillna(0.0).groupby(df["code6"], sort=False).rolling(5, min_periods=1).max().reset_index(level=0, drop=True).astype(np.float32)
    df["rzjme_3d_sum"] = df["rzjme_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)

    df["_ti"] = df["date"].map(d2i).astype(np.int32)
    # Last ZT trading days ago, plus last ZT quality (strictly <= sig_date)
    zt_ti = np.where(df["is_zt"], df["_ti"], np.nan)
    last_zt_ti = pd.Series(zt_ti, index=df.index).groupby(df["code6"], sort=False).ffill()
    df["days_since_prev_zt"] = (df["_ti"] - last_zt_ti).fillna(999.0).clip(0, 999).astype(np.int16)

    for zc, fb in [("first_seal_hhmm", 1500.0), ("reopen_cnt", 0.0), ("seal_ratio", 0.0)]:
        zv = np.where(df["is_zt"], df[zc].fillna(fb).to_numpy(np.float32), np.nan)
        df[f"last_zt_{zc}"] = pd.Series(zv, index=df.index).groupby(df["code6"], sort=False).ffill().fillna(fb).astype(np.float32)
    yz_z = np.where(df["is_zt"], df["is_yizi"].astype(np.float32), np.nan)
    df["last_zt_was_yizi"] = pd.Series(yz_z, index=df.index).groupby(df["code6"], sort=False).ffill().fillna(0.0).astype(np.int8)

    # Candle geometry on T-1
    pc = np.maximum(df["pre_close"].to_numpy(np.float32), 1e-4)
    hi = df["high"].to_numpy(np.float32)
    lo = df["low"].to_numpy(np.float32)
    op = df["open"].to_numpy(np.float32)
    cl = df["close"].to_numpy(np.float32)
    df["upper_shadow_pct"] = ((hi - np.maximum(op, cl)) / pc).astype(np.float32)
    df["lower_shadow_pct"] = ((np.minimum(op, cl) - lo) / pc).astype(np.float32)
    df["clv"] = ((2.0 * cl - hi - lo) / np.maximum(hi - lo, 1e-4)).astype(np.float32)
    df["amp_pct"] = ((hi - lo) / pc).astype(np.float32)
    df["amt_ratio_20d"] = (df["amt_yi"] / np.maximum(df["amt_20d_mean"], 0.05)).astype(np.float32)
    df["amt_ratio_1d"] = (df["amt_yi"] / np.maximum(df["prev_amt_yi"], 0.05)).astype(np.float32)
    df["turn_ratio_20d"] = (df["turn_pct"] / np.maximum(df["turn_20d_mean"], 0.1)).astype(np.float32)
    df["ma5_slope_3d"] = (df["dist_ma5"] - df["prev_dist_ma5"]).astype(np.float32)
    df["ma20_slope_1d"] = (df["dist_ma20"] - df["prev_dist_ma20"]).astype(np.float32)
    df["real_turn_pct"] = (df["turn_pct"] / np.maximum(1.0 - df["lock_top10_pct"].fillna(0.0) / 100.0, 0.1)).astype(np.float32)
    df["log_real_mcap"] = np.log1p(np.maximum(df["real_free_mcap_yi"].fillna(df["float_mv_yi"]), 0.0)).astype(np.float32)
    df["log_float_mv"] = np.log1p(np.maximum(df["float_mv_yi"], 0.0)).astype(np.float32)
    df["log_amt_yi"] = np.log1p(np.maximum(df["amt_yi"], 0.0)).astype(np.float32)
    df["log_price"] = np.log1p(np.maximum(df["close"], 0.0)).astype(np.float32)

    # 3. Minimal Physical Filter BEFORE attaching heavy auxiliary sources:
    #    T-1 (sig_date) MUST be non-ZT & streak==0, non-ST, non-halt, non-tox, listed>=10d, close>=1.5, amt>=0.3
    min_phys = (
        (~df["is_st"])
        & (df["listed_days"] >= 10)
        & (~df["tox_90d"])
        & (df["halt_10d"] == 0)
        & (~df["is_zt"])
        & (df["streak"] == 0)
        & (df["close"] >= 1.5)
        & (df["amt_yi"] >= 0.3)
        & (df["date"] >= "2021-03-01")
        & (df["_ti"] < T - 1)
    )
    cand_pre = df[min_phys].copy().reset_index(drop=True)
    del df

    cand_pre["sig_date"] = cand_pre["date"]
    cand_pre["sig_ti"] = cand_pre["_ti"].astype(np.int32)
    cand_pre["j"] = cand_pre["code6"].map(c2j).astype(np.int32)

    # Attach Table 2 Mainline Reflexivity at T-1 (sig_ti)
    ml_t = eng.attach_mainline_vec(ctx, cand_pre["sig_ti"].to_numpy(np.int32), cand_pre["j"].to_numpy(np.int32))
    cand_pre = pd.concat([cand_pre, ml_t], axis=1)

    # Mother Pool Mainline Gate: broad candidate pool (no premature pruning of good themes!)
    ml_ok = (
        (cand_pre["best_sub_t4_nb"] >= 45.0)
        | (cand_pre["best_sub_t4"] >= 45.0)
        | (cand_pre["any_q1"] == 1)
        | (cand_pre["any_q2"] == 1)
        | (cand_pre["best_sub_rk_t4_nb"] <= 3)
    )
    cand = cand_pre[ml_ok].copy().reset_index(drop=True)
    del cand_pre

    # Attach T-2 Mainline delta (sig_ti - 1) to measure spiral deepening vs fade
    prev_ti = np.maximum(cand["sig_ti"].to_numpy(np.int32) - 1, 0)
    ml_prev = eng.attach_mainline_vec(ctx, prev_ti, cand["j"].to_numpy(np.int32))
    for col in ["dual_t4_nb", "best_sub_t4_nb", "best_sub_sp", "any_q1", "any_q2", "any_brk", "best_sub_zt2"]:
        cand[f"prev_{col}"] = ml_prev[col].to_numpy()
    cand["ml_t4_1d_chg"] = (cand["best_sub_t4_nb"] - cand["prev_best_sub_t4_nb"]).astype(np.float32)
    cand["ml_sp_1d_chg"] = (cand["best_sub_sp"] - cand["prev_best_sub_sp"]).astype(np.float32)

    # 4. Strictly Causal T (buy_date) 09:25 Auction Observables + Theme Peer Tensors
    bti = cand["sig_ti"].to_numpy(np.int32) + 1
    jj = cand["j"].to_numpy(np.int32)
    cand["buy_ti"] = bti
    cand["buy_date"] = [cal[t] for t in bti]
    cand["is_20cm"] = (cand["mkt"] == "20cm").astype(np.int8)

    # Compute T-1 pioneer counts & T 09:25 auction peer vectors across all K_sub themes
    sub_mask = ctx["sub_mask"]
    is_zt_arr = ctx["is_zt"] & (~ctx["is_st"])
    is_yizi_arr = ctx["is_yizi"] & (~ctx["is_st"])
    is_dt_arr = ctx["is_dt"] & (~ctx["is_st"])
    op_ret_arr = ctx["ao"] / np.maximum(ctx["pac"], 1e-4) - 1.0
    bit_idx = np.arange(K_sub, dtype=np.uint64)

    sub_pion_cnt_t1 = np.zeros((T, K_sub), dtype=np.int16)
    sub_pion_max_streak_t1 = np.zeros((T, K_sub), dtype=np.int16)
    sub_pion_yz_t1 = np.zeros((T, K_sub), dtype=np.int16)
    sub_pion_yizi_t = np.zeros((T, K_sub), dtype=np.int16)
    sub_pion_hiop_t = np.zeros((T, K_sub), dtype=np.int16)
    sub_pion_lowop_t = np.zeros((T, K_sub), dtype=np.int16)
    sub_pion_meanop_t = np.zeros((T, K_sub), dtype=np.float32)
    sub_pion_maxop_t = np.zeros((T, K_sub), dtype=np.float32)
    sub_nonzt_meanop_t = np.zeros((T, K_sub), dtype=np.float32)
    sub_nonzt_hiop_t = np.zeros((T, K_sub), dtype=np.int16)
    # Strictly Mode D EOD-only price/volume tape on day T
    sub_eod_zt_t = np.zeros((T, K_sub), dtype=np.int16)
    sub_eod_ew_ret_t = np.zeros((T, K_sub), dtype=np.float32)
    sub_eod_amt_ratio_t = np.zeros((T, K_sub), dtype=np.float32)

    mkt_op_mean_t = np.zeros(T, dtype=np.float32)
    mkt_yizi_0925_t = np.zeros(T, dtype=np.int16)
    mkt_10cm_op3_t = np.zeros(T, dtype=np.int16)
    mkt_20cm_op5_t = np.zeros(T, dtype=np.int16)

    for t in range(1, T):
        tr = ctx["has_trade"][t] & (~ctx["is_st"][t])
        op_v = op_ret_arr[t]
        ok_op = tr & np.isfinite(op_v)
        if ok_op.any():
            mkt_op_mean_t[t] = float(np.mean(op_v[ok_op]))
            mkt_yizi_0925_t[t] = int(np.sum(is_yizi_arr[t] & tr))
            mkt_10cm_op3_t[t] = int(np.sum(ok_op & (ctx["lim"][t] < 0.15) & (op_v >= 0.03)))
            mkt_20cm_op5_t[t] = int(np.sum(ok_op & (ctx["lim"][t] > 0.15) & (ctx["lim"][t] < 0.25) & (op_v >= 0.05)))

        # T-1 ZT pioneers belonging to theme at T-1, inspected at T-1 & T 09:25
        p_idx = np.flatnonzero(is_zt_arr[t - 1] & tr)
        if len(p_idx):
            bm = ((sub_mask[t - 1, p_idx, None] >> bit_idx[None, :]) & 1).astype(bool)
            cnt_k = bm.sum(axis=0)
            sub_pion_cnt_t1[t] = cnt_k
            st_mat = np.where(bm, ctx["streak_arr"][t - 1, p_idx, None], 0)
            sub_pion_max_streak_t1[t] = st_mat.max(axis=0)
            sub_pion_yz_t1[t] = (bm & is_yizi_arr[t - 1, p_idx, None]).sum(axis=0)
            sub_pion_yizi_t[t] = (bm & is_yizi_arr[t, p_idx, None]).sum(axis=0)
            op_p = np.nan_to_num(op_v[p_idx], nan=0.0)
            sub_pion_hiop_t[t] = (bm & (op_p[:, None] >= 0.04)).sum(axis=0)
            sub_pion_lowop_t[t] = (bm & (op_p[:, None] <= -0.02)).sum(axis=0)
            sum_op = (bm * op_p[:, None]).sum(axis=0)
            sub_pion_meanop_t[t] = np.where(cnt_k > 0, sum_op / np.maximum(cnt_k, 1), 0.0)
            op_m = np.where(bm, op_p[:, None], -1.0)
            sub_pion_maxop_t[t] = np.where(cnt_k > 0, op_m.max(axis=0), 0.0)

        # T-1 non-ZT peers in theme evaluated at T 09:25
        np_idx = np.flatnonzero((~is_zt_arr[t - 1]) & ok_op)
        if len(np_idx):
            bm_n = ((sub_mask[t - 1, np_idx, None] >> bit_idx[None, :]) & 1).astype(bool)
            cnt_n = bm_n.sum(axis=0)
            op_n = op_v[np_idx]
            sub_nonzt_hiop_t[t] = (bm_n & (op_n[:, None] >= 0.02)).sum(axis=0)
            sub_nonzt_meanop_t[t] = np.where(cnt_n > 0, (bm_n * op_n[:, None]).sum(axis=0) / np.maximum(cnt_n, 1), 0.0)

        # T day EOD pure price/volume tape (for Mode D 14:55 ONLY)
        all_t = np.flatnonzero(tr)
        if len(all_t):
            bm_e = ((sub_mask[t - 1, all_t, None] >> bit_idx[None, :]) & 1).astype(bool)
            cnt_e = bm_e.sum(axis=0)
            sub_eod_zt_t[t] = (bm_e & is_zt_arr[t, all_t, None]).sum(axis=0)
            sub_eod_ew_ret_t[t] = np.where(cnt_e > 0, (bm_e * ctx["ret_arr"][t, all_t, None]).sum(axis=0) / np.maximum(cnt_e, 1), 0.0)
            amt_t_s = (bm_e * ctx["amt_arr"][t, all_t, None]).sum(axis=0)
            amt_p_s = (bm_e * ctx["amt_arr"][t - 1, all_t, None]).sum(axis=0)
            sub_eod_amt_ratio_t[t] = np.where(amt_p_s > 0.1, amt_t_s / np.maximum(amt_p_s, 0.1), 1.0)

    sub_id2k = ctx["sub_id2k"]
    bk = cand["best_sub_id_nb"].map(sub_id2k).fillna(-1).to_numpy(np.int32)
    bk_safe = np.maximum(bk, 0)
    has_bk = bk >= 0

    cand["t_pion_cnt_t1"] = np.where(has_bk, sub_pion_cnt_t1[bti, bk_safe], 0).astype(np.int16)
    cand["t_pion_max_streak_t1"] = np.where(has_bk, sub_pion_max_streak_t1[bti, bk_safe], 0).astype(np.int16)
    cand["t_pion_yz_t1"] = np.where(has_bk, sub_pion_yz_t1[bti, bk_safe], 0).astype(np.int16)
    cand["t_pion_yizi_0925"] = np.where(has_bk, sub_pion_yizi_t[bti, bk_safe], 0).astype(np.int16)
    cand["t_pion_hiop_0925"] = np.where(has_bk, sub_pion_hiop_t[bti, bk_safe], 0).astype(np.int16)
    cand["t_pion_lowop_0925"] = np.where(has_bk, sub_pion_lowop_t[bti, bk_safe], 0).astype(np.int16)
    cand["t_pion_meanop_0925"] = np.where(has_bk, sub_pion_meanop_t[bti, bk_safe], 0.0).astype(np.float32)
    cand["t_pion_maxop_0925"] = np.where(has_bk, sub_pion_maxop_t[bti, bk_safe], 0.0).astype(np.float32)
    cand["t_nonzt_meanop_0925"] = np.where(has_bk, sub_nonzt_meanop_t[bti, bk_safe], 0.0).astype(np.float32)
    cand["t_nonzt_hiop_0925"] = np.where(has_bk, sub_nonzt_hiop_t[bti, bk_safe], 0).astype(np.int16)
    cand["t_mkt_op_mean"] = mkt_op_mean_t[bti]
    cand["t_mkt_yizi_0925"] = mkt_yizi_0925_t[bti]
    cand["t_mkt_10cm_op3"] = mkt_10cm_op3_t[bti]
    cand["t_mkt_20cm_op5"] = mkt_20cm_op5_t[bti]

    # Mode D EOD_1455 strictly separated price/volume features
    cand["eod_sub_zt_cnt"] = np.where(has_bk, sub_eod_zt_t[bti, bk_safe], 0).astype(np.int16)
    cand["eod_sub_ew_ret"] = np.where(has_bk, sub_eod_ew_ret_t[bti, bk_safe], 0.0).astype(np.float32)
    cand["eod_sub_amt_ratio"] = np.where(has_bk, sub_eod_amt_ratio_t[bti, bk_safe], 1.0).astype(np.float32)

    # Stock T 09:25 open observables
    cand["buy_has_trade"] = ctx["has_trade"][bti, jj]
    cand["buy_is_st"] = ctx["is_st"][bti, jj]
    cand["buy_is_yizi"] = ctx["is_yizi"][bti, jj]
    cand["buy_is_zt"] = ctx["is_zt"][bti, jj]
    cand["buy_is_dt"] = ctx["is_dt"][bti, jj]
    cand["buy_lim"] = ctx["lim"][bti, jj]
    cand["buy_op_ret"] = (ctx["ao"][bti, jj] / ctx["pac"][bti, jj] - 1.0).astype(np.float32)
    cand["buy_hi_ret"] = (ctx["ah"][bti, jj] / ctx["pac"][bti, jj] - 1.0).astype(np.float32)
    cand["buy_op_abs"] = np.abs(cand["buy_op_ret"]).astype(np.float32)
    cand["buy_op_vs_ma5"] = ((1.0 + cand["dist_ma5"]) * (1.0 + cand["buy_op_ret"]) - 1.0).astype(np.float32)
    cand["buy_op_vs_theme"] = (cand["buy_op_ret"] - cand["t_nonzt_meanop_0925"]).astype(np.float32)
    cand["buy_op_vs_mkt"] = (cand["buy_op_ret"] - cand["t_mkt_op_mean"]).astype(np.float32)
    cand["buy_op_break_hi20"] = ((ctx["ao"][bti, jj] >= cand["prev_hi20_adj"] * 0.995).astype(np.int8))
    bdt_dt = pd.to_datetime(cand["buy_date"])
    cand["t_is_monday"] = (bdt_dt.dt.dayofweek == 0).astype(np.int8)
    cand["t_is_friday"] = (bdt_dt.dt.dayofweek == 4).astype(np.int8)

    # Stock Mode D EOD_1455 own price/volume observables (strictly prefixed eod_!)
    cand["eod_cl_ret"] = ctx["ret_arr"][bti, jj].astype(np.float32)
    cand["eod_intraday_ret"] = (ctx["ac"][bti, jj] / np.maximum(ctx["ao"][bti, jj], 1e-4) - 1.0).astype(np.float32)
    cand["eod_clv"] = ((2.0 * ctx["ac"][bti, jj] - ctx["ah"][bti, jj] - ctx["al"][bti, jj]) / np.maximum(ctx["ah"][bti, jj] - ctx["al"][bti, jj], 1e-4)).astype(np.float32)
    cand["eod_amp_pct"] = ((ctx["ah"][bti, jj] - ctx["al"][bti, jj]) / np.maximum(ctx["pac"][bti, jj], 1e-4)).astype(np.float32)
    cand["eod_amt_yi"] = ctx["amt_arr"][bti, jj].astype(np.float32)
    cand["eod_amt_ratio_20d"] = (cand["eod_amt_yi"] / np.maximum(cand["amt_20d_mean"], 0.05)).astype(np.float32)
    cand["eod_touched_zt_broken"] = ((cand["buy_hi_ret"] >= cand["buy_lim"] - 0.002) & (~cand["buy_is_zt"])).astype(np.int8)

    # Exact 09:25 PIT TOX_STRICT_RE filter from pit_reg_tox_notices_5y_complete.parquet
    tox_df = pd.read_parquet(TOX_PQ, filters=[("pub_datetime_cst", "<=", f"{cutoff} 23:59:59")])
    tox_df["code6"] = tox_df["sec_code"].astype(str).str[:6].str.zfill(6)
    tox_df["pub_dt"] = tox_df["pub_datetime_cst"].astype(str).str[:10]
    tox_df["pub_hm"] = tox_df["pub_datetime_cst"].astype(str).str[11:16]
    # Notice available before 09:25 on buy_date: either pub_dt < buy_date, or (pub_dt == buy_date and pub_hm <= '09:25')
    # Map pub_dt to trading-day effective availability date: if pub_hm > '09:25', avail on NEXT date (> pub_dt)
    tox_df["eff_avail_dt"] = np.where(tox_df["pub_hm"] <= "09:25", tox_df["pub_dt"], pd.to_datetime(tox_df["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tox_strict = tox_df[tox_df["title"].astype(str).str.contains(TOX_STRICT_RE)]
    tox_ev = {c6: grp["eff_avail_dt"].to_numpy() for c6, grp in tox_strict.groupby("code6", sort=False)}
    tox_cnt = _attach_event_rolling_counts(cand["buy_date"].to_numpy(), cand["code6"].to_numpy(), tox_ev, cal_arr, d2i, (90,), "tox0925")
    cand["tox_90d_exact_0925"] = (tox_cnt["tox0925_90d"] > 0).astype(np.int8)

    # Physical tradability on buy_date (T)
    cand["buy_inst_seal"] = [((d, c) in ctx["instant_seal_set"]) for d, c in zip(cand["buy_date"], cand["code6"])]
    cand["buy_ok_0925"] = (
        cand["buy_has_trade"]
        & (~cand["buy_is_st"])
        & (~cand["buy_is_yizi"])
        & (cand["tox_90d_exact_0925"] == 0)
        & np.isfinite(cand["buy_op_ret"])
        & (cand["buy_op_ret"] < cand["buy_lim"] - 0.004)
        & (cand["buy_op_ret"] > -cand["buy_lim"] + 0.004)
    )
    cand["buy_touch_zt"] = cand["buy_ok_0925"] & (cand["buy_hi_ret"] >= cand["buy_lim"] - 0.002) & (~cand["buy_inst_seal"])
    cand["eod_ok"] = cand["buy_has_trade"] & (~cand["buy_is_st"]) & (~cand["buy_is_zt"]) & (~cand["buy_is_dt"]) & (cand["tox_90d_exact_0925"] == 0)

    # Filter Mother Pool down to physically tradable on buy_date (either 09:25 or EOD ok)
    cand = cand[cand["buy_ok_0925"] | cand["eod_ok"]].copy().reset_index(drop=True)

    # Cross-sectional rank of buy_op_ret within best_sub_id_nb & mkt on buy_date (09:25 causal!)
    cand["t_sub_op_rank_pct"] = cand.groupby(["buy_date", "best_sub_id_nb", "is_20cm"])["buy_op_ret"].rank(pct=True).astype(np.float32)

    # 5. Attach Valuation (PE/PB/PS) strictly on sig_date (<= cutoff)
    val_df = pq.read_table(
        VAL_PQ, columns=["date", "code", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"],
        filters=[("date", ">=", "2021-01-01"), ("date", "<=", cutoff)],
    ).to_pandas()
    val_df = val_df.rename(columns={"date": "sig_date", "code": "code6", "peTTM_pit": "val_pe_ttm", "pbMRQ_pit": "val_pb_mrq", "psTTM_pit": "val_ps_ttm"})
    val_df["code6"] = val_df["code6"].astype(str).str[:6].str.zfill(6)
    val_df = val_df.drop_duplicates(["sig_date", "code6"], keep="last")
    cand = cand.merge(val_df, on=["sig_date", "code6"], how="left")
    for vc in ("val_pe_ttm", "val_pb_mrq", "val_ps_ttm"):
        cand[vc] = cand[vc].fillna(0.0).clip(-500.0, 2000.0).astype(np.float32)
    cand["val_is_loss"] = (cand["val_pe_ttm"] <= 0.0).astype(np.int8)

    # 6. Attach clean_lhb_5y detailed seat concentration + THS youzi + T-1 Margin (pit_avail_date <= buy_date)
    lhb = pd.read_parquet(LHB_CLEAN_PQ, columns=["date", "stock_code", "BUY", "SELL", "NET"], filters=[("date", "<=", cutoff)])
    lhb["code6"] = lhb["stock_code"].astype(str).str[:6].str.zfill(6)
    lhb["buy_sq"] = lhb["BUY"].fillna(0.0) ** 2
    lhb_agg = lhb.groupby(["date", "code6"], as_index=False).agg(
        lhb_tot_buy=("BUY", "sum"),
        lhb_tot_sell=("SELL", "sum"),
        lhb_tot_net=("NET", "sum"),
        lhb_top1_buy=("BUY", "max"),
        lhb_buy_sq=("buy_sq", "sum"),
        lhb_n_rows=("BUY", "count"),
    )
    lhb_agg["lhb_buy_conc_hhi"] = (lhb_agg["lhb_buy_sq"] / np.maximum(lhb_agg["lhb_tot_buy"] ** 2, 1.0)).astype(np.float32)
    lhb_agg["lhb_buy_top1_share"] = (lhb_agg["lhb_top1_buy"] / np.maximum(lhb_agg["lhb_tot_buy"], 1.0)).astype(np.float32)
    lhb_agg["lhb_net_total_yi"] = (lhb_agg["lhb_tot_net"] / 1e8).astype(np.float32)
    lhb_agg = lhb_agg.rename(columns={"date": "sig_date"})
    cand = cand.merge(lhb_agg[["sig_date", "code6", "lhb_buy_conc_hhi", "lhb_buy_top1_share", "lhb_net_total_yi", "lhb_n_rows"]], on=["sig_date", "code6"], how="left")
    for c_l in ("lhb_buy_conc_hhi", "lhb_buy_top1_share", "lhb_net_total_yi", "lhb_n_rows"):
        cand[c_l] = cand[c_l].fillna(0.0).astype(np.float32)

    yz = pd.read_parquet(THS_YZ_PQ, columns=["date", "stock_code", "is_three", "all_inflow", "cap_inflow", "cap_count", "org_inflow", "org_count", "n_capital_icons"], filters=[("date", "<=", cutoff)])
    yz["code6"] = yz["stock_code"].astype(str).str[:6].str.zfill(6)
    yz = yz.sort_values(["date", "code6", "is_three"]).drop_duplicates(["date", "code6"], keep="first")
    yz["ths_all_inflow_yi"] = (yz["all_inflow"].fillna(0.0) / 1e8).astype(np.float32)
    yz["ths_cap_inflow_yi"] = (yz["cap_inflow"].fillna(0.0) / 1e8).astype(np.float32)
    yz["ths_org_inflow_yi"] = (yz["org_inflow"].fillna(0.0) / 1e8).astype(np.float32)
    yz = yz.rename(columns={"date": "sig_date", "cap_count": "ths_cap_count", "org_count": "ths_org_count", "n_capital_icons": "ths_n_icons"})
    cand = cand.merge(yz[["sig_date", "code6", "ths_all_inflow_yi", "ths_cap_inflow_yi", "ths_cap_count", "ths_org_inflow_yi", "ths_org_count", "ths_n_icons"]], on=["sig_date", "code6"], how="left")
    for c_yz in ("ths_all_inflow_yi", "ths_cap_inflow_yi", "ths_cap_count", "ths_org_inflow_yi", "ths_org_count", "ths_n_icons"):
        cand[c_yz] = cand[c_yz].fillna(0.0).astype(np.float32)

    # Trailing 20d THS youzi events <= sig_date
    yz_ev = {c6: grp["sig_date"].to_numpy() for c6, grp in yz[yz["ths_cap_count"] > 0].groupby("code6", sort=False)}
    for k, v in _attach_event_rolling_counts(cand["sig_date"].to_numpy(), cand["code6"].to_numpy(), yz_ev, cal_arr, d2i, (5, 20), "ths_cap_ev").items():
        cand[k] = v

    # Margin PIT available at 08:30 on buy_date (pit_avail_date <= buy_date)
    mg = pd.read_parquet(MARGIN_PQ, columns=["pit_avail_date", "code", "rzye", "rzmre", "rzjme", "rqye", "rzyezb"], filters=[("pit_avail_date", ">=", "2021-01-01"), ("pit_avail_date", "<=", cutoff)])
    mg["code6"] = mg["code"].astype(str).str[:6].str.zfill(6)
    mg = mg.rename(columns={"pit_avail_date": "buy_date"}).drop_duplicates(["buy_date", "code6"], keep="last")
    mg["mg_t1_rzye_yi"] = (mg["rzye"].fillna(0.0) / 1e8).astype(np.float32)
    mg["mg_t1_rzmre_yi"] = (mg["rzmre"].fillna(0.0) / 1e8).astype(np.float32)
    mg["mg_t1_rzjme_yi"] = (mg["rzjme"].fillna(0.0) / 1e8).astype(np.float32)
    mg["mg_t1_rq_ratio"] = (mg["rqye"].fillna(0.0) / np.maximum(mg["rzye"].fillna(0.0), 1e5)).astype(np.float32)
    mg["mg_t1_rzyezb"] = mg["rzyezb"].fillna(0.0).astype(np.float32)
    cand = cand.merge(mg[["buy_date", "code6", "mg_t1_rzye_yi", "mg_t1_rzmre_yi", "mg_t1_rzjme_yi", "mg_t1_rq_ratio", "mg_t1_rzyezb"]], on=["buy_date", "code6"], how="left")
    for c_m in ("mg_t1_rzye_yi", "mg_t1_rzmre_yi", "mg_t1_rzjme_yi", "mg_t1_rq_ratio", "mg_t1_rzyezb"):
        cand[c_m] = cand[c_m].fillna(0.0).astype(np.float32)

    # 7. Cross-source industry heat & text regime strictly on sig_date
    ih_cols = [
        "trade_date", "theme_layer", "theme_id", "flash_share_5d", "surge_ratio_5d_vs_60d", "heat_z_60d",
        "mainline_20d_z120", "top3_streak_days", "top5_days_in_20d", "ir_surge_z_60d", "flash_x_ir_resonance",
        "broker_report_share_z_60d", "broker_first_cov_share", "inst_ind_lead_z", "retail_lag_z",
        "inst_lead_minus_retail_lag", "early_inst_golden_flag", "sw2_ew_ret_5d",
    ]
    ih = pd.read_parquet(IH_PQ, columns=ih_cols, filters=[("trade_date", "<=", cutoff)])
    ih = ih[ih["theme_layer"] == "SUB_THEME"].drop(columns=["theme_layer"]).rename(columns={
        "trade_date": "sig_date", "theme_id": "best_sub_id_nb",
        "flash_share_5d": "ih_flash_share_5d", "surge_ratio_5d_vs_60d": "ih_surge_5v60", "heat_z_60d": "ih_heat_z_60d",
        "mainline_20d_z120": "ih_mainline_20d_z120", "top3_streak_days": "ih_top3_streak", "top5_days_in_20d": "ih_top5_days_20d",
        "ir_surge_z_60d": "ih_ir_surge_z60", "flash_x_ir_resonance": "ih_flash_x_ir",
        "broker_report_share_z_60d": "ih_broker_share_z60", "broker_first_cov_share": "ih_broker_first_cov",
        "inst_ind_lead_z": "ih_inst_ind_lead_z", "retail_lag_z": "ih_retail_lag_z",
        "inst_lead_minus_retail_lag": "ih_inst_minus_retail", "early_inst_golden_flag": "ih_early_inst_golden",
        "sw2_ew_ret_5d": "ih_sw2_ew_ret_5d",
    })
    cand = cand.merge(ih, on=["sig_date", "best_sub_id_nb"], how="left")
    for c_ih in ih.columns:
        if c_ih not in ("sig_date", "best_sub_id_nb"):
            cand[c_ih] = cand[c_ih].fillna(0.0).astype(np.float32)

    rg_cols = ["trade_date", "heat_hhi_5d", "heat_hhi_20d", "top3_jaccard_5d", "leader_turnover_20d", "n_surging_themes_z15", "top1_streak_days"]
    rg = pd.read_parquet(REGIME_PQ, columns=rg_cols, filters=[("trade_date", "<=", cutoff)]).rename(columns={
        "trade_date": "sig_date", "heat_hhi_5d": "reg_heat_hhi_5d", "heat_hhi_20d": "reg_heat_hhi_20d",
        "top3_jaccard_5d": "reg_top3_jaccard_5d", "leader_turnover_20d": "reg_leader_turnover_20d",
        "n_surging_themes_z15": "reg_n_surging_themes", "top1_streak_days": "reg_top1_streak_days",
    })
    cand = cand.merge(rg, on="sig_date", how="left")
    for c_rg in rg.columns:
        if c_rg != "sig_date":
            cand[c_rg] = cand[c_rg].fillna(0.0).astype(np.float32)

    # 8. Concept purity, KPL first-add, IR concept mentions, Broker Reports, IR Q&A, Community (strictly <= sig_date)
    c_dates = cand["sig_date"].to_numpy()
    c_codes = cand["code6"].to_numpy()

    cb = pd.read_parquet(CB_PQ, columns=["record_type", "pit_avail_date", "code", "revenue_pct"], filters=[("pit_avail_date", "<=", cutoff)])
    cb["code6"] = cb["code"].astype(str).str[:6].str.zfill(6)
    cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["dt"] <= cutoff]

    mo = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].groupby(["code6", "dt"])["revenue_pct"].agg(["max", "count"]).reset_index().sort_values(["code6", "dt"])
    mo_map = {c6: (grp["dt"].to_numpy(), grp["max"].fillna(0.0).to_numpy(np.float32), grp["count"].to_numpy(np.float32)) for c6, grp in mo.groupby("code6", sort=False)}
    mo_max = np.zeros(len(cand), dtype=np.float32)
    mo_cnt = np.zeros(len(cand), dtype=np.float32)
    by_c_idx: dict[str, list[int]] = defaultdict(list)
    for ri, c6 in enumerate(c_codes):
        if c6 in mo_map:
            by_c_idx[c6].append(ri)
    for c6, r_idxs in by_c_idx.items():
        dts, mxv, cntv = mo_map[c6]
        pos = np.searchsorted(dts, c_dates[r_idxs], side="right") - 1
        ok = pos >= 0
        ok_r = np.array(r_idxs)[ok]
        ok_p = pos[ok]
        mo_max[ok_r] = mxv[ok_p]
        mo_cnt[ok_r] = cntv[ok_p]
    cand["mainop_max_rev_pct"] = mo_max
    cand["mainop_n_items"] = mo_cnt

    kpl_ev = {c6: grp["dt"].to_numpy() for c6, grp in cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].groupby("code6", sort=False)}
    for k, v in _attach_event_rolling_counts(c_dates, c_codes, kpl_ev, cal_arr, d2i, (5, 20), "kpl_add").items():
        cand[k] = v

    ir_c_ev = {c6: grp["dt"].to_numpy() for c6, grp in cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"].groupby("code6", sort=False)}
    for k, v in _attach_event_rolling_counts(c_dates, c_codes, ir_c_ev, cal_arr, d2i, (20, 60), "ir_con").items():
        cand[k] = v

    br = pd.read_parquet(BROKER_PQ, columns=["publish_date", "code", "rating_change_code", "is_first_coverage"], filters=[("publish_date", "<=", cutoff)])
    br["code6"] = br["code"].astype(str).str[:6].str.zfill(6)
    br["dt"] = br["publish_date"].astype(str).str[:10]
    br = br[br["dt"] <= cutoff]
    cand["broker_rep_30d"] = _attach_event_rolling_counts(c_dates, c_codes, {c6: g["dt"].to_numpy() for c6, g in br.groupby("code6", sort=False)}, cal_arr, d2i, (30,), "br")["br_30d"]
    cand["broker_first_30d"] = _attach_event_rolling_counts(c_dates, c_codes, {c6: g["dt"].to_numpy() for c6, g in br[br["is_first_coverage"].fillna(False)].groupby("code6", sort=False)}, cal_arr, d2i, (30,), "brfc")["brfc_30d"]
    cand["broker_up_30d"] = _attach_event_rolling_counts(c_dates, c_codes, {c6: g["dt"].to_numpy() for c6, g in br[br["rating_change_code"].astype(str) == "0"].groupby("code6", sort=False)}, cal_arr, d2i, (30,), "brup")["brup_30d"]

    con_ir = sqlite3.connect(f"file:{IR_DB}?mode=ro", uri=True)
    ir_df = pd.read_sql_query("SELECT sec_code, trade_date_avail FROM ir_qa WHERE trade_date_avail <= ?", con_ir, params=(cutoff,))
    con_ir.close()
    ir_df["code6"] = ir_df["sec_code"].astype(str).str[:6].str.zfill(6)
    ir_ev = {c6: grp["trade_date_avail"].astype(str).str[:10].to_numpy() for c6, grp in ir_df.groupby("code6", sort=False)}
    for k, v in _attach_event_rolling_counts(c_dates, c_codes, ir_ev, cal_arr, d2i, (5, 20, 60), "ir_qa").items():
        cand[k] = v

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    cm_df = pd.read_sql_query("SELECT symbol, substr(pub_datetime_cst,1,10) AS dt FROM community_posts WHERE symbol != '' AND pub_datetime_cst <= ?", con_cm, params=(f"{cutoff} 23:59:59",))
    con_cm.close()
    cm_df["code6"] = cm_df["symbol"].astype(str).str.replace(r"^[A-Za-z]+", "", regex=True).str[:6].str.zfill(6)
    cm_df = cm_df[cm_df["code6"].isin(c2j)]
    cm_cnt = _attach_event_rolling_counts(c_dates, c_codes, {c6: grp["dt"].to_numpy() for c6, grp in cm_df.groupby("code6", sort=False)}, cal_arr, d2i, (5, 20), "comm")
    cand["comm_5d"] = cm_cnt["comm_5d"]
    cand["comm_20d"] = cm_cnt["comm_20d"]
    cand["comm_heat_ratio"] = (cand["comm_5d"].astype(np.float32) * 4.0 / np.maximum(cand["comm_20d"].astype(np.float32), 1.0)).astype(np.float32)

    # 9. Attach Market Sentiment (strictly on sig_date = T-1) & Derived Features & 30+ 2nd-order Interactions
    mc = ctx["mkt_ctx"].copy()
    mc["mkt_zt_5d_ma"] = mc["mkt_zt_cnt"].rolling(5, min_periods=1).mean().astype(np.float32)
    mc["mkt_zt_vs_ma5"] = (mc["mkt_zt_cnt"] / np.maximum(mc["mkt_zt_5d_ma"], 1.0)).astype(np.float32)
    mc["mkt_dt_to_zt"] = (mc["mkt_dt_cnt"] / np.maximum(mc["mkt_zt_cnt"], 1.0)).astype(np.float32)
    mc = mc.rename(columns={"date": "sig_date"})
    cand = cand.merge(mc, on="sig_date", how="left")

    cand["lhb_inst_amt_share"] = (cand["lhb_inst_net_yi"].fillna(0.0) / np.maximum(cand["amt_yi"], 0.1)).astype(np.float32)
    cand["lhb_youzi_amt_share"] = (cand["lhb_youzi_net_yi"].fillna(0.0) / np.maximum(cand["amt_yi"], 0.1)).astype(np.float32)
    cand["lhb_smart_net_yi"] = (cand["lhb_inst_net_yi"].fillna(0.0) + cand["lhb_youzi_net_yi"].fillna(0.0) + cand["lhb_north_net_yi"].fillna(0.0)).astype(np.float32)
    cand["lhb_smart_minus_lasa"] = (cand["lhb_smart_net_yi"] - cand["lhb_lasa_buy_pct"].fillna(0.0) / 100.0).astype(np.float32)
    cand["rzye_to_real_mcap"] = (cand["mg_t1_rzye_yi"].fillna(0.0) / np.maximum(cand["real_free_mcap_yi"].fillna(cand["float_mv_yi"]), 5.0)).astype(np.float32)
    cand["rzjme_to_amt"] = (cand["mg_t1_rzjme_yi"].fillna(0.0) / np.maximum(cand["amt_yi"], 0.1)).astype(np.float32)
    cand["reg_total_10d"] = (cand["reg_risk_10d"] + cand["reg_letter_10d"]).astype(np.int16)
    cand["clean_reg_flag"] = ((cand["reg_total_10d"] == 0) & (~cand["zdjk_active"])).astype(np.int8)

    # 30+ High-Value 2nd-Order Interactions tailored to Day-2 Mainline Catch-Up First-Board
    cand["ix_t4_no_brk"] = (cand["dual_t4_nb"] * (1.0 - cand["any_brk"])).astype(np.float32)
    cand["ix_sp_x_amt"] = (cand["best_sub_sp"] * cand["amt_ratio_20d"]).astype(np.float32)
    cand["ix_bcn08_x_lowpos"] = (cand["any_bcn08"] * (1.0 - cand["pos_20d_box"])).astype(np.float32)
    cand["ix_bcn08_x_t4"] = (cand["any_bcn08"] * cand["best_sub_t4_nb"]).astype(np.float32)
    cand["ix_bcn08_x_op"] = (cand["any_bcn08"] * cand["buy_op_ret"]).astype(np.float32)
    cand["ix_rel_lag_1d"] = (cand["best_sub_r1"] - cand["ret"]).astype(np.float32)
    cand["ix_rel_lag_5d"] = (cand["best_sub_rel5"] - cand["ret_5d"]).astype(np.float32)
    cand["ix_stock_amt_sh_sub"] = (cand["amt_yi"] / np.maximum(cand["best_sub_amt_yi"], 1.0)).astype(np.float32)
    cand["ix_pion_yz_x_lowpos"] = (cand["t_pion_yizi_0925"].astype(np.float32) * (1.0 - cand["pos_20d_box"])).astype(np.float32)
    cand["ix_pion_hi_no_yizi"] = (cand["t_pion_hiop_0925"].astype(np.float32) - cand["t_pion_yizi_0925"].astype(np.float32)).astype(np.float32)
    cand["ix_pion_yizi_ratio"] = (cand["t_pion_yizi_0925"].astype(np.float32) / np.maximum(cand["t_pion_cnt_t1"].astype(np.float32), 1.0)).astype(np.float32)
    cand["ix_op_x_rank"] = (cand["buy_op_ret"] * cand["t_sub_op_rank_pct"]).astype(np.float32)
    cand["ix_op_x_sp"] = (cand["buy_op_ret"] * cand["best_sub_sp"]).astype(np.float32)
    cand["ix_op_x_t4"] = (cand["buy_op_ret"] * (cand["best_sub_t4_nb"] - 50.0)).astype(np.float32)
    cand["ix_op_x_dd20"] = (cand["buy_op_ret"] * (-cand["dd_from_20d_high"])).astype(np.float32)
    cand["ix_op_x_lock"] = (cand["buy_op_ret"] * cand["lock_top10_pct"].fillna(0.0)).astype(np.float32)
    cand["ix_clv_t1_x_op"] = (cand["clv"] * cand["buy_op_ret"]).astype(np.float32)
    cand["ix_broken_t1_x_op"] = (cand["sig_touched_zt"].astype(np.float32) * cand["buy_op_ret"]).astype(np.float32)
    cand["ix_zt60_x_sp"] = (cand["zt_cnt_60d"].astype(np.float32) * cand["best_sub_sp"]).astype(np.float32)
    cand["ix_zt20_zero_x_sp"] = ((cand["zt_cnt_20d"] == 0).astype(np.float32) * cand["best_sub_sp"]).astype(np.float32)
    cand["ix_ir_qa_x_sp"] = (cand["ir_qa_20d"].astype(np.float32) * cand["best_sub_sp"]).astype(np.float32)
    cand["ix_kpl_x_t4"] = (cand["kpl_add_20d"].astype(np.float32) * cand["best_sub_t4_nb"]).astype(np.float32)
    cand["ix_mainop_x_t4"] = (cand["mainop_max_rev_pct"] * cand["best_sub_t4_nb"]).astype(np.float32)
    cand["ix_smart_x_q1q2"] = (cand["lhb_smart_minus_lasa"] * ((cand["any_q1"] == 1) | (cand["any_q2"] == 1))).astype(np.float32)
    cand["ix_inst_lead_clean"] = (cand["ih_inst_minus_retail"] * (1.0 - cand["all_q3"])).astype(np.float32)
    cand["ix_turn_x_no_extyz"] = (cand["turn_ratio_20d"] * (1.0 - cand["best_sub_ext_yz"])).astype(np.float32)
    cand["ix_low_mcap_x_amt"] = ((1.0 / np.maximum(cand["log_real_mcap"], 1.0)) * cand["amt_ratio_20d"]).astype(np.float32)
    cand["ix_rz_x_sp"] = (cand["rzjme_to_amt"] * cand["best_sub_sp"]).astype(np.float32)
    cand["ix_ths_cap_x_q1q2"] = (cand["ths_cap_inflow_yi"] * ((cand["any_q1"] == 1) | (cand["any_q2"] == 1))).astype(np.float32)
    cand["ix_q1_x_low_lasa"] = (((cand["any_q1"] == 1) | (cand["any_q2"] == 1)) * (1.0 - cand["lhb_lasa_buy_pct"].fillna(0.0) / 100.0)).astype(np.float32)

    # 10. Precompute Fast Forward Returns (evaluation targets ONLY, never used as features!)
    bti2 = cand["buy_ti"].to_numpy(np.int32)
    jj2 = cand["j"].to_numpy(np.int32)
    ao = ctx["ao"]; ac_ff = ctx["ac_ff"]; ac = ctx["ac"]; pre_raw = ctx["pre_raw"]; qfq = ctx["qfq"]; lim = ctx["lim"]; is_zt = ctx["is_zt"]
    buy_open = ao[bti2, jj2]
    zt_raw = np.round(pre_raw[bti2, jj2] * (1.0 + lim[bti2, jj2]) + 1e-9, 2)
    zt_adj = zt_raw / qfq[bti2, jj2]

    for k, cname in [(1, "r_open_d2c"), (2, "r_open_d3c"), (4, "r_open_d5c")]:
        tk = np.minimum(bti2 + k, T - 1)
        cand[cname] = np.where(cand["buy_ok_0925"], ac_ff[tk, jj2] / buy_open - 1.0 - 0.0030, np.nan).astype(np.float32)

    t1, t2, t3, t4 = np.minimum(bti2 + 1, T - 1), np.minimum(bti2 + 2, T - 1), np.minimum(bti2 + 3, T - 1), np.minimum(bti2 + 4, T - 1)
    z1 = is_zt[t1, jj2]; z2 = z1 & is_zt[t2, jj2]; z3 = z2 & is_zt[t3, jj2]
    ex_ti = np.where(z3, t4, np.where(z2, t3, np.where(z1, t2, t1)))
    cand["r_open_ztext"] = np.where(cand["buy_ok_0925"], ac_ff[ex_ti, jj2] / buy_open - 1.0 - 0.0030, np.nan).astype(np.float32)
    cand["r_touch_d2c"] = np.where(cand["buy_touch_zt"], ac_ff[t1, jj2] / zt_adj - 1.0 - 0.0030, np.nan).astype(np.float32)
    cand["r_touch_ztext"] = np.where(cand["buy_touch_zt"], ac_ff[ex_ti, jj2] / zt_adj - 1.0 - 0.0030, np.nan).astype(np.float32)

    sig_c = ac[bti2, jj2]
    for k, cname in [(1, "r_eod_d1c"), (2, "r_eod_d2c"), (4, "r_eod_d4c")]:
        tk = np.minimum(bti2 + k, T - 1)
        cand[cname] = np.where(cand["eod_ok"], ac_ff[tk, jj2] / sig_c - 1.0 - 0.0030, np.nan).astype(np.float32)

    # Drop temporary private helper cols
    drop_tmp = [c for c in cand.columns if c.startswith("_")]
    if drop_tmp:
        cand = cand.drop(columns=drop_tmp)

    elapsed = round(time.time() - t0, 2)
    print(f"  [DONE <= {cutoff}] rows={len(cand):,}, cols={cand.shape[1]}, elapsed={elapsed}s", flush=True)
    return cand, {"rows": len(cand), "cols": int(cand.shape[1]), "elapsed": elapsed}


def verify_trunc2024_zero_drift(df_full: pd.DataFrame, df_trunc: pd.DataFrame) -> float:
    safe_cut = "2024-12-30"
    a = df_full[df_full["sig_date"] <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    b = df_trunc[df_trunc["sig_date"] <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(a) == len(b), f"Row mismatch <= {safe_cut}: {len(a)} vs {len(b)}"
    assert (a["sig_date"].to_numpy() == b["sig_date"].to_numpy()).all()
    assert (a["code6"].to_numpy() == b["code6"].to_numpy()).all()

    excl = {"buy_ti", "sig_ti", "j", "date", "code6", "name", "mkt", "sig_date", "buy_date", "prev_date", "best_sub_id", "best_sub_id_nb"}
    feat_cols = [c for c in a.columns if not c.startswith("r_") and c not in excl]
    max_drift = 0.0
    worst_col = ""
    for c in feat_cols:
        if pd.api.types.is_numeric_dtype(a[c]) or a[c].dtype == bool:
            va = a[c].to_numpy(np.float64)
            vb = b[c].to_numpy(np.float64)
            diff = np.where(np.isnan(va) & np.isnan(vb), 0.0, np.abs(np.nan_to_num(va, nan=1e9) - np.nan_to_num(vb, nan=1e9)))
            md = float(np.max(diff)) if len(diff) else 0.0
            if md > max_drift:
                max_drift = md
                worst_col = c
    print(f"  [TRUNC2024 AUDIT] rows_checked={len(a):,}, cols_checked={len(feat_cols)}, max_drift={max_drift:.2e} (worst={worst_col})", flush=True)
    assert max_drift < 1e-5, f"Truncation drift detected on {worst_col}: {max_drift}"
    return max_drift


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-trunc", action="store_true", default=True)
    args = parser.parse_args()

    df_full, _ = build_pool_for_cutoff("2026-12-02")
    out_pq = CACHE_DIR / "mother_pool_full_230plus.parquet"
    df_full.to_parquet(out_pq, index=False)
    print(f"  Saved {out_pq} ({out_pq.stat().st_size / 1024 / 1024:.1f} MB)")

    if args.verify_trunc:
        df_tr, _ = build_pool_for_cutoff("2024-12-31")
        df_tr.to_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet", index=False)
        drift = verify_trunc2024_zero_drift(df_full, df_tr)
        print(f"  [PASS] Truncation zero-drift verified: {drift:.2e}")


if __name__ == "__main__":
    main()
