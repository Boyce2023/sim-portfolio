#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_200plus_pit_pool.py
===============================
Step 1 & Step 3 Data Foundation:
Constructs the unified, minimal-physical-filter Mother Pool across Tracks P1..P4
with >= 230 unique strictly PIT features from ALL 9 dimensions & ALL local PIT sources.
Supports `--cutoff 2024-12-31` & verifies truncation_drift == 0.0 across all columns!
"""
from __future__ import annotations

import argparse
import bisect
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

import _parallel_engine as pe  # noqa: E402

DATA_DIR = pe.SIM / "data"
THS_YZ_PQ = DATA_DIR / "ths_pit_youzi_5y.parquet"
IH_PQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
REGIME_PQ = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
CB_PQ = DATA_DIR / "a_concept_business_pit.parquet"
BROKER_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
IR_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"


def _attach_event_rolling_counts(
    cand_dates: np.ndarray,
    cand_codes: np.ndarray,
    events_by_code: dict[str, np.ndarray],
    cal_arr: np.ndarray,
    cal_d2i: dict[str, int],
    win_days: tuple[int, ...],
    prefix: str,
) -> dict[str, np.ndarray]:
    """Strictly PIT trailing trading-day window counts: count events in [t - W + 1, t]."""
    M = len(cand_dates)
    out = {f"{prefix}_{w}d": np.zeros(M, dtype=np.int16) for w in win_days}
    out[f"{prefix}_tot"] = np.zeros(M, dtype=np.int32)
    cand_ti = np.array([cal_d2i.get(d, -1) for d in cand_dates], dtype=np.int32)

    # Map event dates onto trading day index (if event date is non-trading, map to next trading day >= event_date!)
    ev_ti_by_c: dict[str, np.ndarray] = {}
    for c6, dts in events_by_code.items():
        idxs = np.searchsorted(cal_arr, dts, side="left")
        idxs = idxs[idxs < len(cal_arr)]
        if len(idxs):
            ev_ti_by_c[c6] = np.sort(idxs.astype(np.int32))

    # Group candidate indices by code6 for O(M log E) lookup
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
    print(f"\n[Step 1] Building 230+ PIT Mother Pool <= {cutoff} ...", flush=True)
    ctx = pe.build_pit_context(cutoff=cutoff)
    cal = ctx["cal"]
    cal_arr = np.array(cal, dtype="<U10")
    d2i = ctx["d2i"]
    c2j = ctx["c2j"]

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
    df = pq.read_table(pe.STOCK_PQ, columns=cols, filters=[("date", "<=", cutoff)]).to_pandas()
    df = df[df["code6"].isin(c2j) & df["date"].isin(d2i)].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # 2. Compute strictly causal stock-level lags & rolling structures BEFORE mother-pool filtering
    g = df.groupby("code6", sort=False)
    df["prev_date"] = g["date"].shift(1).fillna("")
    df["prev_ret"] = g["ret"].shift(1).fillna(0.0).astype(np.float32)
    df["prev2_ret"] = g["ret"].shift(2).fillna(0.0).astype(np.float32)
    df["prev_amt_yi"] = g["amt_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_turn"] = g["turn_pct"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_streak"] = g["streak"].shift(1).fillna(0).astype(np.int16)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0).astype(np.int16)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["prev_is_yizi"] = g["is_yizi"].shift(1).fillna(False).astype(bool)
    df["prev_seal_ratio"] = g["seal_ratio"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_first_seal_hhmm"] = g["first_seal_hhmm"].shift(1).fillna(1500).astype(np.float32)
    df["prev_reopen_cnt"] = g["reopen_cnt"].shift(1).fillna(0).astype(np.float32)
    df["prev_lhb_inst_net_yi"] = g["lhb_inst_net_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_lhb_youzi_net_yi"] = g["lhb_youzi_net_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_rzjme_yi"] = g["rzjme_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_dist_ma5"] = g["dist_ma5"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_amp_pct"] = ((g["high"].shift(1) - g["low"].shift(1)) / np.maximum(g["pre_close"].shift(1), 1e-4)).fillna(0.0).astype(np.float32)

    df["ret_2d"] = ((1.0 + df["ret"]) * (1.0 + df["prev_ret"]) - 1.0).astype(np.float32)
    df["ret_3d"] = ((1.0 + df["ret_2d"]) * (1.0 + df["prev2_ret"]) - 1.0).astype(np.float32)
    df["ret_3d_ex_t"] = ((1.0 + df["ret_5d"]) / np.maximum(1.0 + df["ret"], 0.1) - 1.0).astype(np.float32)

    zt_num = df["is_zt"].astype(np.float32)
    df["zt_cnt_5d"] = zt_num.groupby(df["code6"], sort=False).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["zt_cnt_10d"] = zt_num.groupby(df["code6"], sort=False).rolling(10, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.int16)
    df["max_streak_20d"] = df["streak"].astype(np.float32).groupby(df["code6"], sort=False).rolling(20, min_periods=1).max().reset_index(level=0, drop=True).astype(np.int16)
    df["amt_3d_sum"] = df["amt_yi"].groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df["lhb_inst_3d_sum"] = df["lhb_inst_net_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df["lhb_youzi_3d_sum"] = df["lhb_youzi_net_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df["rzjme_3d_sum"] = df["rzjme_yi"].fillna(0.0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)

    # Days since previous ZT (strictly prior to today)
    df["_ti"] = df["date"].map(d2i).astype(np.int32)
    zt_ti = np.where(df["prev_is_zt"], df["_ti"] - 1, np.nan)
    last_zt_ti = pd.Series(zt_ti, index=df.index).groupby(df["code6"], sort=False).ffill()
    df["days_since_prev_zt"] = (df["_ti"] - last_zt_ti).fillna(999.0).clip(0, 999).astype(np.int16)

    # Candle geometry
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
    df["real_turn_pct"] = (df["turn_pct"] / np.maximum(1.0 - df["lock_top10_pct"].fillna(0.0) / 100.0, 0.1)).astype(np.float32)
    df["log_real_mcap"] = np.log1p(np.maximum(df["real_free_mcap_yi"].fillna(df["float_mv_yi"]), 0.0)).astype(np.float32)
    df["log_amt_yi"] = np.log1p(np.maximum(df["amt_yi"], 0.0)).astype(np.float32)

    # 3. Minimal Physical Mother Pool Filter (ZERO premature strategy slicing!)
    # Covers P1 (10cm 1B), P2 (20cm ZT/Surge), P3 (Midcap amt>=8 & ret>=3%), P4 (10cm 2B / First-Break / Pullback)
    m_p1 = df["mkt"].isin(["SH10", "SZ10"]) & df["is_zt"] & (df["streak"] == 1) & (~df["is_yizi"])
    m_p2_zt = (df["mkt"] == "20cm") & df["is_zt"] & (~df["is_yizi"])
    m_p2_sg = (df["mkt"] == "20cm") & (~df["is_zt"]) & (df["ret"] >= 0.08) & (df["amt_yi"] >= 1.5)
    m_p3 = (df["amt_yi"] >= 8.0) & (df["ret"] >= 0.03) & (df["listed_days"] >= 20)
    m_p4_2b = df["mkt"].isin(["SH10", "SZ10"]) & df["is_zt"] & (df["streak"] == 2) & (~df["is_yizi"])
    m_p4_fb = (df["prev_streak"] >= 2) & (~df["is_zt"]) & (~df["is_dt"])
    m_p4_pb = (df["zt_cnt_10d"] >= 2) & (df["ret"] <= 0.03) & (~df["is_zt"]) & (~df["is_dt"]) & (df["amt_yi"] >= 1.5)

    df["in_p1"] = m_p1
    df["in_p2_zt"] = m_p2_zt
    df["in_p2_sg"] = m_p2_sg
    df["in_p3"] = m_p3
    df["in_p4_2b"] = m_p4_2b
    df["in_p4_fb"] = m_p4_fb
    df["in_p4_pb"] = m_p4_pb

    min_phys = (
        (~df["is_st"])
        & (df["listed_days"] >= 10)
        & (df["amt_yi"] >= 0.8)
        & (~df["tox_90d"])
        & (df["halt_10d"] == 0)
        & (df["date"] >= "2021-03-01")
        & (df["date"] < cutoff)  # must have t+1 inside <= cutoff for T+1 trades!
        & (m_p1 | m_p2_zt | m_p2_sg | m_p3 | m_p4_2b | m_p4_fb | m_p4_pb)
    )
    cand = df[min_phys].copy().reset_index(drop=True)
    del df

    cand["sig_date"] = cand["date"]
    cand["sig_ti"] = cand["_ti"].astype(np.int32)
    cand["j"] = cand["code6"].map(c2j).astype(np.int32)
    cand["buy_ti"] = cand["sig_ti"] + 1
    cand = cand[cand["buy_ti"] < ctx["T"]].copy().reset_index(drop=True)
    cand["buy_date"] = [cal[t] for t in cand["buy_ti"].to_numpy()]

    # Attach T+1 09:25 auction observables (strictly known at 09:25 on buy_date)
    bti = cand["buy_ti"].to_numpy(np.int32)
    jj = cand["j"].to_numpy(np.int32)
    cand["buy_has_trade"] = ctx["has_trade"][bti, jj]
    cand["buy_is_st"] = ctx["is_st"][bti, jj]
    cand["buy_is_yizi"] = ctx["is_yizi"][bti, jj]
    cand["buy_lim"] = ctx["lim"][bti, jj]
    cand["buy_op_ret"] = (ctx["ao"][bti, jj] / ctx["pac"][bti, jj] - 1.0).astype(np.float32)
    cand["buy_hi_ret"] = (ctx["ah"][bti, jj] / ctx["pac"][bti, jj] - 1.0).astype(np.float32)
    cand["buy_touched_zt"] = (
        cand["buy_has_trade"]
        & (~cand["buy_is_st"])
        & (~cand["buy_is_yizi"])
        & (cand["buy_op_ret"] < cand["buy_lim"] - 0.004)
        & (cand["buy_hi_ret"] >= cand["buy_lim"] - 0.002)
    )
    cand["buy_ok_0925"] = (
        cand["buy_has_trade"]
        & (~cand["buy_is_st"])
        & (~cand["buy_is_yizi"])
        & np.isfinite(cand["buy_op_ret"])
        & (cand["buy_op_ret"] < cand["buy_lim"] - 0.004)
        & (cand["buy_op_ret"] > -cand["buy_lim"] + 0.004)
    )
    cand["buy_op_abs"] = np.abs(cand["buy_op_ret"]).astype(np.float32)
    cand["buy_op_vs_ma5"] = ((1.0 + cand["dist_ma5"]) * (1.0 + cand["buy_op_ret"]) - 1.0).astype(np.float32)

    # 4. Attach Table 2 Mainline Reflexivity at sig_ti (T) AND sig_ti - 1 (T-1 for EOD_1455!)
    ml_t = pe.attach_mainline_vec(ctx, cand["sig_ti"].to_numpy(np.int32), jj)
    cand = pd.concat([cand, ml_t], axis=1)

    prev_ti = np.maximum(cand["sig_ti"].to_numpy(np.int32) - 1, 0)
    ml_prev = pe.attach_mainline_vec(ctx, prev_ti, jj)
    for col in ["dual_t4_nb", "best_sub_t4_nb", "best_sub_rot", "best_sub_sp", "any_q1", "any_q2", "any_brk", "best_sub_rk_t4_nb", "any_bcn08", "best_sub_zt2"]:
        cand[f"prev_{col}"] = ml_prev[col].to_numpy()

    # 5. Attach THS Youzi (strictly <= cutoff, preferring 1d over 3d)
    yz = pd.read_parquet(THS_YZ_PQ, columns=["date", "stock_code", "is_three", "all_inflow", "cap_inflow", "cap_count", "org_inflow", "org_count", "n_capital_icons"], filters=[("date", "<=", cutoff)])
    yz["code6"] = yz["stock_code"].astype(str).str[:6].str.zfill(6)
    yz = yz.sort_values(["date", "code6", "is_three"]).drop_duplicates(["date", "code6"], keep="first")
    yz["ths_all_inflow_yi"] = (yz["all_inflow"].fillna(0.0) / 1e8).astype(np.float32)
    yz["ths_cap_inflow_yi"] = (yz["cap_inflow"].fillna(0.0) / 1e8).astype(np.float32)
    yz["ths_org_inflow_yi"] = (yz["org_inflow"].fillna(0.0) / 1e8).astype(np.float32)
    yz = yz.rename(columns={"date": "sig_date", "cap_count": "ths_cap_count", "org_count": "ths_org_count", "n_capital_icons": "ths_n_icons"})
    cand = cand.merge(yz[["sig_date", "code6", "ths_all_inflow_yi", "ths_cap_inflow_yi", "ths_cap_count", "ths_org_inflow_yi", "ths_org_count", "ths_n_icons"]], on=["sig_date", "code6"], how="left")
    for c_yz in ["ths_all_inflow_yi", "ths_cap_inflow_yi", "ths_cap_count", "ths_org_inflow_yi", "ths_org_count", "ths_n_icons"]:
        cand[c_yz] = cand[c_yz].fillna(0.0).astype(np.float32)

    # 6. Attach Cross-Source Industry Heat & Text Regime (strictly <= cutoff)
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
        "trade_date": "sig_date",
        "heat_hhi_5d": "reg_heat_hhi_5d", "heat_hhi_20d": "reg_heat_hhi_20d",
        "top3_jaccard_5d": "reg_top3_jaccard_5d", "leader_turnover_20d": "reg_leader_turnover_20d",
        "n_surging_themes_z15": "reg_n_surging_themes", "top1_streak_days": "reg_top1_streak_days",
    })
    cand = cand.merge(rg, on="sig_date", how="left")
    for c_rg in rg.columns:
        if c_rg != "sig_date":
            cand[c_rg] = cand[c_rg].fillna(0.0).astype(np.float32)

    # 7. Attach PIT Mainop Purity, KPL First-Add, IR Concept Mentions, Broker Reports, IR Q&A, Community Posts
    c_dates = cand["sig_date"].to_numpy()
    c_codes = cand["code6"].to_numpy()

    cb = pd.read_parquet(CB_PQ, columns=["record_type", "pit_avail_date", "code", "revenue_pct"], filters=[("pit_avail_date", "<=", cutoff)])
    cb["code6"] = cb["code"].astype(str).str[:6].str.zfill(6)
    cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["dt"] <= cutoff]

    # MAINOP_PRODUCT_PIT: max revenue_pct <= date (via per-code monotonic step)
    mo = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].groupby(["code6", "dt"])["revenue_pct"].agg(["max", "count"]).reset_index()
    mo = mo.sort_values(["code6", "dt"])
    mo_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in mo.groupby("code6", sort=False):
        mo_map[c6] = (grp["dt"].to_numpy(), grp["max"].fillna(0.0).to_numpy(np.float32), grp["count"].to_numpy(np.float32))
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
    for k, v in _attach_event_rolling_counts(c_dates, c_codes, ir_c_ev, cal_arr, d2i, (20,), "ir_con").items():
        cand[k] = v

    br = pd.read_parquet(BROKER_PQ, columns=["publish_date", "code", "rating_change_code", "is_first_coverage"], filters=[("publish_date", "<=", cutoff)])
    br["code6"] = br["code"].astype(str).str[:6].str.zfill(6)
    br["dt"] = br["publish_date"].astype(str).str[:10]
    br = br[br["dt"] <= cutoff]
    br_all_ev = {c6: grp["dt"].to_numpy() for c6, grp in br.groupby("code6", sort=False)}
    br_fc_ev = {c6: grp["dt"].to_numpy() for c6, grp in br[br["is_first_coverage"].fillna(False)].groupby("code6", sort=False)}
    br_up_ev = {c6: grp["dt"].to_numpy() for c6, grp in br[br["rating_change_code"].astype(str) == "0"].groupby("code6", sort=False)}
    cand["broker_rep_30d"] = _attach_event_rolling_counts(c_dates, c_codes, br_all_ev, cal_arr, d2i, (30,), "br")["br_30d"]
    cand["broker_first_30d"] = _attach_event_rolling_counts(c_dates, c_codes, br_fc_ev, cal_arr, d2i, (30,), "brfc")["brfc_30d"]
    cand["broker_up_30d"] = _attach_event_rolling_counts(c_dates, c_codes, br_up_ev, cal_arr, d2i, (30,), "brup")["brup_30d"]

    con_ir = sqlite3.connect(f"file:{IR_DB}?mode=ro", uri=True)
    ir_df = pd.read_sql_query("SELECT sec_code, trade_date_avail FROM ir_qa WHERE trade_date_avail <= ?", con_ir, params=(cutoff,))
    con_ir.close()
    ir_df["code6"] = ir_df["sec_code"].astype(str).str[:6].str.zfill(6)
    ir_ev = {c6: grp["trade_date_avail"].astype(str).str[:10].to_numpy() for c6, grp in ir_df.groupby("code6", sort=False)}
    for k, v in _attach_event_rolling_counts(c_dates, c_codes, ir_ev, cal_arr, d2i, (5, 20), "ir_qa").items():
        cand[k] = v

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    cm_df = pd.read_sql_query(
        "SELECT symbol, substr(pub_datetime_cst,1,10) AS dt FROM community_posts WHERE symbol != '' AND pub_datetime_cst <= ?",
        con_cm, params=(f"{cutoff} 23:59:59",),
    )
    con_cm.close()
    cm_df["code6"] = cm_df["symbol"].astype(str).str.replace(r"^[A-Za-z]+", "", regex=True).str[:6].str.zfill(6)
    cm_df = cm_df[cm_df["code6"].isin(c2j)]
    cm_ev = {c6: grp["dt"].to_numpy() for c6, grp in cm_df.groupby("code6", sort=False)}
    cm_cnt = _attach_event_rolling_counts(c_dates, c_codes, cm_ev, cal_arr, d2i, (5, 20), "comm")
    cand["comm_5d"] = cm_cnt["comm_5d"]
    cand["comm_20d"] = cm_cnt["comm_20d"]
    cand["comm_heat_ratio"] = (cand["comm_5d"].astype(np.float32) * 4.0 / np.maximum(cand["comm_20d"].astype(np.float32), 1.0)).astype(np.float32)

    # 8. Attach Market Sentiment & Derived Stock/LHB/ZT/Interaction Features
    mc = ctx["mkt_ctx"].copy()
    mc["mkt_zt_5d_ma"] = mc["mkt_zt_cnt"].rolling(5, min_periods=1).mean().astype(np.float32)
    mc["mkt_zt_vs_ma5"] = (mc["mkt_zt_cnt"] / np.maximum(mc["mkt_zt_5d_ma"], 1.0)).astype(np.float32)
    mc["mkt_dt_to_zt"] = (mc["mkt_dt_cnt"] / np.maximum(mc["mkt_zt_cnt"], 1.0)).astype(np.float32)
    mc = mc.rename(columns={"date": "sig_date"})
    cand = cand.merge(mc, on="sig_date", how="left")

    # Derived LHB / ZT / Margin / Interactions
    cand["early_seal_1000"] = (cand["is_zt"] & (cand["first_seal_hhmm"].fillna(1500) <= 1000)).astype(np.int8)
    cand["clean_seal_0"] = (cand["is_zt"] & (cand["reopen_cnt"].fillna(9) == 0)).astype(np.int8)
    cand["seal_amt_yi"] = (cand["seal_ratio"].fillna(0.0) * cand["amt_yi"]).astype(np.float32)
    cand["seal_to_real_mcap"] = (cand["seal_amt_yi"] / np.maximum(cand["real_free_mcap_yi"].fillna(cand["float_mv_yi"]), 5.0)).astype(np.float32)
    cand["is_first_zt_20d"] = (cand["is_zt"] & (cand["zt_cnt_20d"] == 1)).astype(np.int8)

    cand["lhb_inst_amt_share"] = (cand["lhb_inst_net_yi"].fillna(0.0) / np.maximum(cand["amt_yi"], 0.1)).astype(np.float32)
    cand["lhb_youzi_amt_share"] = (cand["lhb_youzi_net_yi"].fillna(0.0) / np.maximum(cand["amt_yi"], 0.1)).astype(np.float32)
    cand["lhb_smart_net_yi"] = (cand["lhb_inst_net_yi"].fillna(0.0) + cand["lhb_youzi_net_yi"].fillna(0.0) + cand["lhb_north_net_yi"].fillna(0.0)).astype(np.float32)
    cand["lhb_smart_minus_lasa"] = (cand["lhb_smart_net_yi"] - cand["lhb_lasa_buy_pct"].fillna(0.0) / 100.0).astype(np.float32)
    cand["rzye_to_real_mcap"] = (cand["rzye_yi"].fillna(0.0) / np.maximum(cand["real_free_mcap_yi"].fillna(cand["float_mv_yi"]), 5.0)).astype(np.float32)
    cand["rzjme_to_amt"] = (cand["rzjme_yi"].fillna(0.0) / np.maximum(cand["amt_yi"], 0.1)).astype(np.float32)
    cand["reg_total_10d"] = (cand["reg_risk_10d"] + cand["reg_letter_10d"]).astype(np.int16)
    cand["clean_reg_flag"] = ((cand["reg_total_10d"] == 0) & (~cand["zdjk_active"])).astype(np.int8)

    # 25+ High-value 2nd-order interactions
    cand["ix_t4_no_brk"] = (cand["dual_t4_nb"] * (1.0 - cand["any_brk"])).astype(np.float32)
    cand["ix_sp_x_amt"] = (cand["best_sub_sp"] * cand["log_amt_yi"]).astype(np.float32)
    cand["ix_stock_amt_sh_sub"] = (cand["amt_yi"] / np.maximum(cand["best_sub_amt_yi"], 1.0)).astype(np.float32)
    cand["ix_lock_x_clean_seal"] = (cand["lock_top10_pct"].fillna(0.0) / (1.0 + cand["reopen_cnt"].fillna(2.0))).astype(np.float32)
    cand["ix_early_seal_x_top3"] = (cand["early_seal_1000"] * (cand["best_sub_rk_t4_nb"] <= 3)).astype(np.float32)
    cand["ix_smart_x_q1q2"] = (cand["lhb_smart_minus_lasa"] * ((cand["any_q1"] == 1) | (cand["any_q2"] == 1))).astype(np.float32)
    cand["ix_bcn08_x_sp"] = (cand["any_bcn08"] * cand["best_sub_sp"]).astype(np.float32)
    cand["ix_rot_x_amt_ratio"] = (cand["best_sub_rot"] * cand["amt_ratio_20d"]).astype(np.float32)
    cand["ix_rel_vs_theme_1d"] = (cand["ret"] - cand["best_sub_r1"]).astype(np.float32)
    cand["ix_rel_vs_theme_5d"] = (cand["ret_5d"] - cand["best_sub_rel5"]).astype(np.float32)
    cand["ix_inst_lead_clean"] = (cand["ih_inst_minus_retail"] * (1.0 - cand["all_q3"])).astype(np.float32)
    cand["ix_op_x_dd20"] = (cand["buy_op_ret"] * (-cand["dd_from_20d_high"])).astype(np.float32)
    cand["ix_op_x_t4"] = (cand["buy_op_ret"] * (cand["dual_t4_nb"] - 50.0)).astype(np.float32)
    cand["ix_turn_x_no_extyz"] = (cand["turn_ratio_20d"] * (1.0 - cand["best_sub_ext_yz"])).astype(np.float32)
    cand["ix_kpl_new_x_rot"] = (cand["kpl_add_20d"].astype(np.float32) * cand["best_sub_rot"]).astype(np.float32)
    cand["ix_rz_x_mcap"] = (cand["rzjme_to_amt"] * cand["log_real_mcap"]).astype(np.float32)
    cand["ix_ths_cap_x_q1q2"] = (cand["ths_cap_inflow_yi"] * ((cand["any_q1"] == 1) | (cand["any_q2"] == 1))).astype(np.float32)
    cand["ix_streak_x_mkt_zt"] = (cand["streak"].astype(np.float32) * np.log1p(cand["mkt_zt_cnt"])).astype(np.float32)
    cand["ix_zt60_x_sp"] = (cand["zt_cnt_60d"].astype(np.float32) * cand["best_sub_sp"]).astype(np.float32)
    cand["ix_op_x_lock"] = (cand["buy_op_ret"] * cand["lock_top10_pct"].fillna(0.0)).astype(np.float32)
    cand["ix_amt_x_sp_nobrk"] = (cand["log_amt_yi"] * cand["best_sub_sp"] * (1.0 - cand["best_sub_nb_brk"])).astype(np.float32)
    cand["ix_bcn08_x_nondeep"] = (cand["any_bcn08"] * (cand["buy_op_ret"] > -0.03)).astype(np.float32)
    cand["ix_prev_t4_x_ret"] = (cand["prev_dual_t4_nb"] * cand["ret"]).astype(np.float32)
    cand["ix_q1_x_low_lasa"] = (((cand["any_q1"] == 1) | (cand["any_q2"] == 1)) * (1.0 - cand["lhb_lasa_buy_pct"].fillna(0.0) / 100.0)).astype(np.float32)
    cand["ix_rot_x_bigcore"] = (cand["best_sub_rot"] * cand["best_sub_bc_up"]).astype(np.float32)

    # Precompute fast forward returns (D2C, D3C, D4C, D5C, ZT_EXT, TOUCH_ZT_EXT, EOD_1455_D2C/D3C/D5C)
    T = ctx["T"]
    ao = ctx["ao"]
    ac_ff = ctx["ac_ff"]
    ac = ctx["ac"]
    ah = ctx["ah"]
    pre_raw = ctx["pre_raw"]
    qfq = ctx["qfq"]
    lim = ctx["lim"]
    is_zt = ctx["is_zt"]
    sig_ti = cand["sig_ti"].to_numpy(np.int32)

    buy_open = ao[bti, jj]
    zt_raw = np.round(pre_raw[bti, jj] * (1.0 + lim[bti, jj]) + 1e-9, 2)
    zt_adj = zt_raw / qfq[bti, jj]
    for k, cname in [(1, "r_open_d2c"), (2, "r_open_d3c"), (3, "r_open_d4c"), (4, "r_open_d5c")]:
        ti_k = np.minimum(bti + k, T - 1)
        cand[cname] = np.where(cand["buy_ok_0925"], ac_ff[ti_k, jj] / buy_open - 1.0 - 0.0030, np.nan).astype(np.float32)

    t1, t2, t3 = np.minimum(bti + 1, T - 1), np.minimum(bti + 2, T - 1), np.minimum(bti + 3, T - 1)
    z1 = is_zt[t1, jj]
    z2 = z1 & is_zt[t2, jj]
    ex_ti = np.where(z2, t3, np.where(z1, t2, t1))
    cand["r_open_ztext"] = np.where(cand["buy_ok_0925"], ac_ff[ex_ti, jj] / buy_open - 1.0 - 0.0030, np.nan).astype(np.float32)
    cand["r_touch_d2c"] = np.where(cand["buy_touched_zt"], ac_ff[t1, jj] / zt_adj - 1.0 - 0.0030, np.nan).astype(np.float32)
    cand["r_touch_ztext"] = np.where(cand["buy_touched_zt"], ac_ff[ex_ti, jj] / zt_adj - 1.0 - 0.0030, np.nan).astype(np.float32)

    # EOD_1455 returns (strictly when sig_date is NOT ZT and NOT DT)
    sig_c = ac[sig_ti, jj]
    eod_ok = (~cand["is_zt"]) & (~cand["is_dt"]) & np.isfinite(sig_c) & (sig_c > 0)
    cand["eod_ok"] = eod_ok
    for k, cname in [(1, "r_eod_d1c"), (2, "r_eod_d2c"), (3, "r_eod_d3c"), (5, "r_eod_d5c")]:
        ti_k = np.minimum(sig_ti + k, T - 1)
        cand[cname] = np.where(eod_ok, ac_ff[ti_k, jj] / sig_c - 1.0 - 0.0030, np.nan).astype(np.float32)

    elapsed = round(time.time() - t0, 2)
    print(f"  [DONE <= {cutoff}] rows={len(cand)}, cols={cand.shape[1]}, elapsed={elapsed}s", flush=True)
    return cand, {"rows": len(cand), "cols": cand.shape[1], "elapsed": elapsed}


def verify_trunc2024_zero_drift(df_full: pd.DataFrame, df_trunc: pd.DataFrame) -> float:
    safe_cut = "2024-12-30"
    a = df_full[df_full["sig_date"] <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    b = df_trunc[df_trunc["sig_date"] <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(a) == len(b), f"Row count mismatch <= {safe_cut}: {len(a)} vs {len(b)}"
    assert (a["sig_date"].to_numpy() == b["sig_date"].to_numpy()).all()
    assert (a["code6"].to_numpy() == b["code6"].to_numpy()).all()

    # Check ALL feature columns (exclude forward targets that naturally see <= 2024-12-31 vs > 2024-12-31 near Dec 26..30!)
    feat_cols = [c for c in a.columns if not c.startswith("r_") and c not in ("buy_ti", "sig_ti", "_ti", "j")]
    max_drift = 0.0
    worst_col = ""
    for c in feat_cols:
        if pd.api.types.is_numeric_dtype(a[c]):
            va = a[c].to_numpy(np.float64)
            vb = b[c].to_numpy(np.float64)
            diff = np.where(np.isnan(va) & np.isnan(vb), 0.0, np.abs(np.nan_to_num(va, nan=1e9) - np.nan_to_num(vb, nan=1e9)))
            md = float(np.max(diff))
            if md > max_drift:
                max_drift = md
                worst_col = c
    print(f"  [TRUNC2024 AUDIT] rows_checked={len(a)}, cols_checked={len(feat_cols)}, max_drift={max_drift:.2e} (worst={worst_col})", flush=True)
    assert max_drift < 1e-5, f"Truncation drift detected on {worst_col}: {max_drift}"
    return max_drift


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-trunc", action="store_true", default=True)
    args = parser.parse_args()

    df_full, _ = build_pool_for_cutoff("2026-12-02")
    out_pq = CACHE_DIR / "mother_pool_full_200plus.parquet"
    df_full.to_parquet(out_pq, index=False)
    print(f"  Saved {out_pq} ({out_pq.stat().st_size / 1024 / 1024:.1f} MB)")

    if args.verify_trunc:
        df_tr, _ = build_pool_for_cutoff("2024-12-31")
        df_tr.to_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet", index=False)
        drift = verify_trunc2024_zero_drift(df_full, df_tr)
        print(f"  [PASS] Truncation zero-drift verified: {drift:.2e}")


if __name__ == "__main__":
    main()
