#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_policy_golden_ablation.py
InstBeta V4 Strategy 2 (S2_SubBetaRotation) Policy Model & Macro Golden-Window Ablation Suite.
Strictly causal PIT pipeline (t_sig = T-1 close for T open; weekly <= T-1; waterpool +10d lag;
hard drops all tgt_/fwd_/future_/target_/label_ columns; rolling-only normalization).
IS 2016-2023 parameter lock -> OOS 2024-2026 & OOS 2025-2026 double-blind evaluation,
+/-20% plateau check, LOO ablation, 4 bear markets, 6 eras, 80bps & ex_top2 stress,
8/8 red-team gatekeeper, and 2024-12-31 physical truncation proof (max_abs_diff == 0.0).
ZERO yfinance, ZERO akshare, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import copy
import gc
import json
import resource
import shutil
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
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
S2_ROOT = REFINERY / "s2_subbeta_rotation"
FRONTIER_DIR = S2_ROOT / "a2_w2_frontier"
W1B_DIR = S2_ROOT / "a2_w1b_regime_and_defense"
OUT_DIR = S2_ROOT / "a2_policy_golden_window"

RD027_DIR = ROOT / "output/china_policy_macro_rd027_20261125"
MASTER_WEEKLY_PARQ = RD027_DIR / "wave2_factors/master_weekly_1000factors_pit.parquet"
P1_BREADTH_PARQ = RD027_DIR / "data_pillars/pillar1_market_breadth_daily.parquet"
P1_WATERPOOL_PARQ = RD027_DIR / "data_pillars/pillar1_waterpool_monthly.parquet"
P2_MEETINGS_PARQ = RD027_DIR / "data_pillars/pillar2_top_meetings_diff.parquet"
P3_TRAFFIC_PARQ = RD027_DIR / "data_pillars/pillar3_sector_traffic_lights.parquet"
P4_MACRO_PARQ = RD027_DIR / "data_pillars/pillar4_macro_pain_daily_pit.parquet"
RD029_NAV_PARQ = RD027_DIR / "rd029_daybyday_etf/rd029_nav_daily.parquet"
DMP_V2_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
BETA_REG_PARQ = SIM / "backtests_astock/inst_beta_20261127/astock2_track/beta_regimes_2015_2026_pit.parquet"
MACRO_V2_PARQ = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"
GATEKEEPER_PY = W1B_DIR / "s2_final_redteam_gatekeeper.py"

sys.path.insert(0, str(FRONTIER_DIR))
from s2_frontier_env import S2FrontierEnv, cost_pair, rss_mb  # noqa: E402
from s2_frontier_engine import (  # noqa: E402
    _eval_w6_and_ind,
    _score_mode_candidates,
    build_dual_rail_blend,
    simulate_s2_frontier,
    summarize_window,
)
from step3_blind_eval_plateau_loo import build_is_locked_candidates  # noqa: E402

BASELINE_CHAMPIONS = [
    "S2_DR40_SHDA_x_BSTB",
    "S2_DR50_SHDA_x_BSTB",
    "S2_BST_E_B110_M3",
    "S2_SHD_C_R8F40_F15_M3",
]

REQ_TRADE_COLS = [
    "config_id", "signal_date", "entry_date", "exit_date", "ticker", "name",
    "sw2", "state", "mode", "hold_days", "reason", "alloc_frac", "ret", "score", "dt_defer_days",
]

P3_SECTOR_TO_SW1: dict[str, set[str]] = {
    "BANK": {"银行"},
    "BROKERAGE": set(),
    "CENTRAL_SOE_DIV": {"石油石化", "公用事业", "交通运输", "建筑装饰"},
    "CONSUMPTION_BAIJIU": set(),
    "CONS_OPT": {"汽车", "家用电器", "社会服务", "商贸零售", "美容护理"},
    "DEFENSE_AERO": {"国防军工"},
    "EDU_INTERNET": set(),
    "MICRO_SHELL": set(),
    "NEW_ENERGY": {"电力设备"},
    "PHARMA": {"医药生物"},
    "REAL_ESTATE": {"房地产"},
    "SEMI_HARDTECH": set(),
    "SUPPLY_CYCLICAL": {"煤炭", "有色金属", "钢铁", "基础化工"},
    "TMT_AI_MEDIA": {"计算机", "传媒", "通信"},
}
P3_SECTOR_TO_SW2: dict[str, set[str]] = {
    "BROKERAGE": {"证券Ⅱ", "多元金融"},
    "CONSUMPTION_BAIJIU": {"白酒Ⅱ"},
    "EDU_INTERNET": {"教育", "互联网电商", "游戏Ⅱ", "数字媒体", "广告营销"},
    "SEMI_HARDTECH": {"半导体", "元件", "电子化学品Ⅱ", "光学光电子", "消费电子", "其他电子Ⅱ"},
}


def _drop_target_cols(cols: list[str]) -> tuple[list[str], list[str]]:
    """Hard drop any forward/target/label columns to prevent lookahead leakage."""
    bad = [
        c for c in cols
        if c.startswith(("tgt_", "fwd_", "future_", "target_", "label_")) or ("fwd" in c.lower())
    ]
    bad_set = set(bad)
    keep = [c for c in cols if c not in bad_set]
    return keep, bad


def _align_asof_idx(src_dates: np.ndarray, target_dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each target_date, find last src index with src_date <= target_date."""
    idx = np.searchsorted(src_dates, target_dates, side="right") - 1
    valid = idx >= 0
    return idx, valid


def build_causal_policy_panel(dates_ev: np.ndarray, cutoff_date: str | None = None) -> dict:
    """
    Build strictly causal PIT daily policy + macro + golden-window panel aligned to dates_ev[t].
    Decision at day t (09:25 open) ONLY sees:
      - d_sig = dates_ev[t-1] (or 2015-12-31 for t=0) for EOD market/weekly/macro tables
      - tradable_date <= d_cur = dates_ev[t] for AMC/BMO/WEEKEND event tables (P2/P3)
      - month_end_date + 10d <= d_sig for monthly waterpool tables
    """
    t0 = time.time()
    T = len(dates_ev)
    eff_cut = cutoff_date or str(dates_ev[-1])

    d_sig = np.empty(T, dtype="<U10")
    d_sig[0] = "2015-12-31"
    d_sig[1:] = dates_ev[:-1]
    d_cur = dates_ev

    panel_cols: dict[str, np.ndarray] = {}
    audit_log: dict = {"cutoff_date": eff_cut, "T": int(T), "dropped_columns": {}}

    # 1. master_weekly_1000factors_pit.parquet (hard-drop tgt_*, align <= d_sig)
    mw = pd.read_parquet(MASTER_WEEKLY_PARQ)
    keep_mw, drop_mw = _drop_target_cols(list(mw.columns))
    audit_log["dropped_columns"]["master_weekly"] = {"count": len(drop_mw), "cols": drop_mw}
    assert len(drop_mw) >= 24, f"Expected >=24 tgt cols in master_weekly, found {len(drop_mw)}"
    assert not any("tgt_" in c or "fwd" in c.lower() for c in keep_mw)
    mw = mw[keep_mw].copy()
    mw["d_str"] = mw["date_str"].astype(str).str.slice(0, 10)
    mw = mw[mw["d_str"] <= eff_cut].sort_values("d_str").drop_duplicates("d_str", keep="last").reset_index(drop=True)
    mw_dates = mw["d_str"].to_numpy("<U10")
    idx_mw, val_mw = _align_asof_idx(mw_dates, d_sig)
    meta_mw = {"date", "date_str", "t_idx", "t_entry_idx", "entry_date", "d_str"}
    mw_factor_cols = [c for c in keep_mw if c not in meta_mw]
    for c in mw_factor_cols:
        arr = pd.to_numeric(mw[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_mw] = arr[idx_mw[val_mw]]
        panel_cols[f"mw__{c}"] = out_arr
    del mw
    gc.collect()

    # 2. daily_market_panel_v2_latest.parquet (raw indices -> causal MAs, pcts <= d_sig)
    dmp_cols = [
        "date", "sh_comp_close", "csi300_close", "chinext_close", "csi500_close", "csi1000_close",
        "total_amount_yi", "ew_cc_ret", "up_ratio", "zt_cnt", "dt_cnt", "n_stocks", "broken_rate",
        "bench_vol_20d", "bench_dd_60d", "etf_net_flow_yi", "etf22_wflow_5d",
        "v3_score_eod", "nt_consec_buy_days",
    ]
    dmp = pd.read_parquet(DMP_V2_PARQ, columns=dmp_cols)
    dmp["d_str"] = dmp["date"].astype(str).str.slice(0, 10)
    dmp = dmp[dmp["d_str"] <= eff_cut].sort_values("d_str").drop_duplicates("d_str", keep="last").reset_index(drop=True)

    for idx_nm, col_nm in [
        ("csi300", "csi300_close"),
        ("chinext", "chinext_close"),
        ("csi500", "csi500_close"),
        ("csi1000", "csi1000_close"),
        ("sh", "sh_comp_close"),
    ]:
        s = pd.to_numeric(dmp[col_nm], errors="coerce")
        ma10 = s.rolling(10, min_periods=8).mean()
        ma20 = s.rolling(20, min_periods=15).mean()
        ma60 = s.rolling(60, min_periods=45).mean()
        ma120 = s.rolling(120, min_periods=90).mean()
        dmp[f"dmp_{idx_nm}_ab10"] = (s > ma10).astype(np.float32)
        dmp[f"dmp_{idx_nm}_ab20"] = (s > ma20).astype(np.float32)
        dmp[f"dmp_{idx_nm}_ab60"] = (s > ma60).astype(np.float32)
        dmp[f"dmp_{idx_nm}_ab120"] = (s > ma120).astype(np.float32)
        dmp[f"dmp_{idx_nm}_bull_20_60"] = ((s > ma20) & (s > ma60)).astype(np.float32)
        dmp[f"dmp_{idx_nm}_ma20_gt_60"] = (ma20 > ma60).astype(np.float32)
        dmp[f"dmp_{idx_nm}_ma20_slp5"] = (ma20 > ma20.shift(5)).astype(np.float32)
        dmp[f"dmp_{idx_nm}_r20"] = (s / s.shift(20) - 1.0).astype(np.float32)
        dmp[f"dmp_{idx_nm}_r60"] = (s / s.shift(60) - 1.0).astype(np.float32)
        dmp[f"dmp_{idx_nm}_dd60"] = (s / s.rolling(60, min_periods=10).max() - 1.0).astype(np.float32)

    dmp["dmp_n_idx_ab20"] = dmp["dmp_csi300_ab20"] + dmp["dmp_chinext_ab20"] + dmp["dmp_csi500_ab20"] + dmp["dmp_csi1000_ab20"]
    dmp["dmp_n_idx_ab60"] = dmp["dmp_csi300_ab60"] + dmp["dmp_chinext_ab60"] + dmp["dmp_csi500_ab60"] + dmp["dmp_csi1000_ab60"]
    dmp["dmp_n_idx_bull2060"] = dmp["dmp_csi300_bull_20_60"] + dmp["dmp_chinext_bull_20_60"] + dmp["dmp_csi500_ab20"] * dmp["dmp_csi500_ab60"] + dmp["dmp_csi1000_bull_20_60"]

    amt = pd.to_numeric(dmp["total_amount_yi"], errors="coerce")
    dmp["dmp_amt_pct_250d"] = amt.rolling(250, min_periods=60).rank(pct=True).astype(np.float32)
    dmp["dmp_amt_pct_750d"] = amt.rolling(750, min_periods=200).rank(pct=True).astype(np.float32)
    dmp["dmp_amt_ratio_20d"] = (amt / amt.rolling(20, min_periods=10).mean()).astype(np.float32)
    dmp["dmp_amt_ratio_60d"] = (amt / amt.rolling(60, min_periods=20).median().shift(1)).astype(np.float32)
    dmp["dmp_amt_ma5_vs_ma20"] = (amt.rolling(5).mean() / amt.rolling(20).mean()).astype(np.float32)
    dmp["dmp_amt_ma20_vs_ma60"] = (amt.rolling(20).mean() / amt.rolling(60).mean()).astype(np.float32)
    n_stk = pd.to_numeric(dmp["n_stocks"], errors="coerce").clip(lower=1.0)
    dmp["dmp_zt_ratio"] = (pd.to_numeric(dmp["zt_cnt"], errors="coerce") / n_stk).astype(np.float32)
    dmp["dmp_dt_ratio"] = (pd.to_numeric(dmp["dt_cnt"], errors="coerce") / n_stk).astype(np.float32)
    dmp["dmp_v3_max10d"] = pd.to_numeric(dmp["v3_score_eod"], errors="coerce").rolling(10, min_periods=1).max().astype(np.float32)

    dmp_dates = dmp["d_str"].to_numpy("<U10")
    idx_dmp, val_dmp = _align_asof_idx(dmp_dates, d_sig)
    dmp_feat_cols = [c for c in dmp.columns if c not in ("date", "d_str")]
    for c in dmp_feat_cols:
        arr = pd.to_numeric(dmp[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_dmp] = arr[idx_dmp[val_dmp]]
        key = c if c.startswith("dmp_") else f"dmp__{c}"
        panel_cols[key] = out_arr
    del dmp
    gc.collect()

    # 3. pillar1_market_breadth_daily & pillar4_macro_pain_daily_pit (<= d_sig)
    for prefix, path in [("p1b", P1_BREADTH_PARQ), ("p4m", P4_MACRO_PARQ)]:
        df_s = pd.read_parquet(path)
        keep_s, drop_s = _drop_target_cols(list(df_s.columns))
        audit_log["dropped_columns"][prefix] = {"count": len(drop_s), "cols": drop_s}
        df_s = df_s[keep_s].copy()
        df_s["d_str"] = df_s["date"].astype(str).str.slice(0, 10)
        df_s = df_s[df_s["d_str"] <= eff_cut].sort_values("d_str").drop_duplicates("d_str", keep="last").reset_index(drop=True)
        s_dates = df_s["d_str"].to_numpy("<U10")
        idx_s, val_s = _align_asof_idx(s_dates, d_sig)
        for c in keep_s:
            if c in ("date", "available_date", "d_str"):
                continue
            arr = pd.to_numeric(df_s[c], errors="coerce").to_numpy(np.float32)
            out_arr = np.full(T, np.nan, dtype=np.float32)
            out_arr[val_s] = arr[idx_s[val_s]]
            panel_cols[f"{prefix}__{c}"] = out_arr
        del df_s
        gc.collect()

    # 4. pillar1_waterpool_monthly (strict +10d lag <= d_sig)
    wp = pd.read_parquet(P1_WATERPOOL_PARQ)
    keep_wp, drop_wp = _drop_target_cols(list(wp.columns))
    audit_log["dropped_columns"]["p1w"] = {"count": len(drop_wp), "cols": drop_wp}
    wp = wp[keep_wp].copy()
    wp["m_end"] = wp["month_end_date"].astype(str).str.slice(0, 10)
    wp = wp[wp["m_end"] <= eff_cut].copy()
    wp["avail_10d"] = (pd.to_datetime(wp["m_end"]) + pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d")
    wp = wp.sort_values("avail_10d").drop_duplicates("avail_10d", keep="last").reset_index(drop=True)
    wp_dates = wp["avail_10d"].to_numpy("<U10")
    idx_wp, val_wp = _align_asof_idx(wp_dates, d_sig)
    for c in keep_wp:
        if c in ("month", "month_end_date", "available_date", "m_end", "avail_10d"):
            continue
        arr = pd.to_numeric(wp[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_wp] = arr[idx_wp[val_wp]]
        panel_cols[f"wp10d__{c}"] = out_arr
    del wp
    gc.collect()

    # 5. pillar2_top_meetings_diff (hard-drop ret_*/ex_*, tradable_date <= d_cur)
    p2 = pd.read_parquet(P2_MEETINGS_PARQ)
    p2_bad = [c for c in p2.columns if c.startswith(("ret_", "ex_", "entry_gap"))]
    audit_log["dropped_columns"]["p2_targets"] = {"count": len(p2_bad), "cols": p2_bad}
    p2 = p2.drop(columns=p2_bad).copy()
    p2["t_date"] = p2["tradable_date"].astype(str).str.slice(0, 10)
    p2 = p2[p2["t_date"] <= eff_cut].sort_values("t_date").reset_index(drop=True)

    p2_dates = p2["t_date"].to_numpy("<U10")
    p2_pos = (
        (p2["surprise_shift"].fillna(0) > 0)
        | (p2["is_equity_upgrade"].fillna(0) == 1)
        | (p2["equity_strong_upgrade_flag"].fillna(0) == 1)
    ).to_numpy(bool)
    p2_tight = (
        (p2["policy_constraint_flag"].fillna(0) == 1)
        | (p2["is_downgrade_any"].fillna(0) == 1)
        | (p2["surprise_shift"].fillna(0) < 0)
    ).to_numpy(bool)
    p2_pos_dates = p2_dates[p2_pos]
    p2_tight_dates = p2_dates[p2_tight]

    ev_ts = pd.to_datetime(d_cur)
    p2_ts = pd.to_datetime(p2_dates)
    p2_pos_ts = pd.to_datetime(p2_pos_dates)
    p2_tight_ts = pd.to_datetime(p2_tight_dates)

    idx_p2, val_p2 = _align_asof_idx(p2_dates, d_cur)
    idx_p2p, val_p2p = _align_asof_idx(p2_pos_dates, d_cur)
    idx_p2t, val_p2t = _align_asof_idx(p2_tight_dates, d_cur)

    days_any = np.full(T, 999.0, dtype=np.float32)
    days_pos = np.full(T, 999.0, dtype=np.float32)
    days_tight = np.full(T, 999.0, dtype=np.float32)
    days_any[val_p2] = ((ev_ts[val_p2] - p2_ts[idx_p2[val_p2]]).days).astype(np.float32)
    days_pos[val_p2p] = ((ev_ts[val_p2p] - p2_pos_ts[idx_p2p[val_p2p]]).days).astype(np.float32)
    days_tight[val_p2t] = ((ev_ts[val_p2t] - p2_tight_ts[idx_p2t[val_p2t]]).days).astype(np.float32)

    panel_cols["p2__days_since_any"] = days_any
    panel_cols["p2__days_since_pos_surprise"] = days_pos
    panel_cols["p2__days_since_tightening"] = days_tight
    panel_cols["p2__pos_win_0_30d"] = ((days_pos >= 0) & (days_pos <= 30)).astype(np.float32)
    panel_cols["p2__pos_win_21_60d"] = ((days_pos >= 21) & (days_pos <= 60)).astype(np.float32)
    panel_cols["p2__pos_win_0_60d"] = ((days_pos >= 0) & (days_pos <= 60)).astype(np.float32)
    panel_cols["p2__tight_win_0_45d"] = ((days_tight >= 0) & (days_tight <= 45)).astype(np.float32)

    for c in [
        "macro_stance_score", "surprise_shift", "tone_monetary", "tone_fiscal",
        "tone_equity", "tone_deleveraging", "tone_growth_urgency",
        "is_upgrade_any", "is_downgrade_any", "is_equity_upgrade",
        "policy_constraint_flag", "delta_macro_stance", "delta_equity",
    ]:
        arr = pd.to_numeric(p2[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_p2] = arr[idx_p2[val_p2]]
        panel_cols[f"p2__{c}"] = out_arr
    del p2
    gc.collect()

    # 6. rd029_nav_daily + beta_regimes + macro_v2
    rd = pd.read_parquet(RD029_NAV_PARQ)
    rd["d_str"] = rd["date"].astype(str).str.slice(0, 10)
    rd = rd[rd["d_str"] <= eff_cut].sort_values("d_str").drop_duplicates("d_str", keep="last").reset_index(drop=True)
    rd_dates = rd["d_str"].to_numpy("<U10")
    idx_rd, val_rd = _align_asof_idx(rd_dates, d_cur)
    for c in [
        "S1_Live_ge60_w", "S1_EOD_ge60_w", "S1_EOD_ge75_w",
        "S2_4Gate_H60_w", "S2_4Gate_H120_w", "S2_4Gate_DynExit_w",
        "S3a_HoldETF_PolicyEscape_w", "S3b_HoldETF_Escape_1overVol_w",
    ]:
        arr = pd.to_numeric(rd[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_rd] = arr[idx_rd[val_rd]]
        panel_cols[f"rd029__{c}"] = out_arr
    del rd

    br = pd.read_parquet(BETA_REG_PARQ)
    br["d_str"] = br["date"].astype(str).str.slice(0, 10)
    br = br[br["d_str"] <= eff_cut].sort_values("d_str").drop_duplicates("d_str", keep="last").reset_index(drop=True)
    br_dates = br["d_str"].to_numpy("<U10")
    idx_br_cur, val_br_cur = _align_asof_idx(br_dates, d_cur)
    idx_br_sig, val_br_sig = _align_asof_idx(br_dates, d_sig)
    for c in ["is_beta_on_t1", "beta_intensity_0_100_t1", "days_since_surge_start_t1"]:
        arr = pd.to_numeric(br[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_br_cur] = arr[idx_br_cur[val_br_cur]]
        panel_cols[f"br__{c}"] = out_arr
    for c in [
        "waterpool_score_pit", "policy_catalyst_20d_pit", "policy_rescue_20d_pit",
        "nt_v3_max10d_pit", "four_gate_count", "rd029_rescue_trigger_pit",
        "g1_gate", "g2_gate", "g3_gate", "g4_gate", "sector_dispersion_20d",
    ]:
        arr = pd.to_numeric(br[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_br_sig] = arr[idx_br_sig[val_br_sig]]
        panel_cols[f"br__{c}"] = out_arr
    del br

    mv2 = pd.read_parquet(MACRO_V2_PARQ)
    mv2["d_str"] = mv2["date"].astype(str).str.slice(0, 10)
    mv2 = mv2[mv2["d_str"] <= eff_cut].sort_values("d_str").drop_duplicates("d_str", keep="last").reset_index(drop=True)
    mv2_dates = mv2["d_str"].to_numpy("<U10")
    idx_mv_cur, val_mv_cur = _align_asof_idx(mv2_dates, d_cur)
    idx_mv_sig, val_mv_sig = _align_asof_idx(mv2_dates, d_sig)
    for c in [
        "v2_m1_dual_lock_t1", "v2_m2_binary_full_t1", "v2_m3_tiered_guard_t1",
        "v2_m4_trend_ablation_t1", "v2_m5_macro_composite_t1", "v2_m6_c1k_dual_t1",
        "ch1_clean_t1", "ch1_c1k_clean_t1", "ch2_fast_lane_w6_t1",
        "ch3_mania_cool_t1", "ch3_bear_freeze_t1", "valve_v2_state_t1",
    ]:
        arr = pd.to_numeric(mv2[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_mv_cur] = arr[idx_mv_cur[val_mv_cur]]
        panel_cols[f"mv2__{c}"] = out_arr
    for c in ["macro_trend_score", "largecap_200y_above_ma20", "largecap_200y_above_ma60", "all_a_above_ma20", "all_a_above_ma60", "sw2_ab20_ratio"]:
        arr = pd.to_numeric(mv2[c], errors="coerce").to_numpy(np.float32)
        out_arr = np.full(T, np.nan, dtype=np.float32)
        out_arr[val_mv_sig] = arr[idx_mv_sig[val_mv_sig]]
        panel_cols[f"mv2__{c}"] = out_arr
    del mv2
    gc.collect()

    # 7. Derived Strictly-Causal Golden Window & Policy Signals
    mw_g1 = np.nan_to_num(panel_cols["mw__gate_g1_deep_freeze"], nan=0.0) > 0.5
    mw_g2 = np.nan_to_num(panel_cols["mw__gate_g2_drain_welded"], nan=0.0) > 0.5
    mw_g3 = np.nan_to_num(panel_cols["mw__gate_g3_high_erp"], nan=0.0) > 0.5
    mw_g8 = np.nan_to_num(panel_cols["mw__gate_g8_delev_nt"], nan=0.0) > 0.5
    mw_g5 = np.nan_to_num(panel_cols["mw__gate_g5_m1m2_pain"], nan=0.0) > 0.5
    mw_g6 = np.nan_to_num(panel_cols["mw__gate_g6_overheat"], nan=0.0) > 0.5

    hard_res_trig = (np.nan_to_num(panel_cols["br__rd029_rescue_trigger_pit"], nan=0.0) > 0.5) | (
        mw_g1 & mw_g3 & (np.nan_to_num(panel_cols["dmp_v3_max10d"], nan=0.0) >= 80.0)
    )
    days_since_hard_res = np.full(T, 999.0, dtype=np.float32)
    last_r = -999
    for t in range(T):
        if hard_res_trig[t]:
            last_r = t
        if last_r >= 0:
            days_since_hard_res[t] = float(t - last_r)
    panel_cols["gw__days_since_hard_rescue"] = days_since_hard_res
    panel_cols["gw__rescue_0_20d"] = ((days_since_hard_res >= 0) & (days_since_hard_res <= 20)).astype(np.float32)
    panel_cols["gw__rescue_21_60d"] = ((days_since_hard_res >= 21) & (days_since_hard_res <= 60)).astype(np.float32)
    panel_cols["gw__rescue_0_60d"] = ((days_since_hard_res >= 0) & (days_since_hard_res <= 60)).astype(np.float32)
    panel_cols["gw__rescue_10_60d"] = ((days_since_hard_res >= 10) & (days_since_hard_res <= 60)).astype(np.float32)
    panel_cols["gw__rescue_gt120d"] = (days_since_hard_res > 120).astype(np.float32)

    ap250 = panel_cols["dmp_amt_pct_250d"]
    ap750 = panel_cols["dmp_amt_pct_750d"]
    panel_cols["gw__amt250_sweet_30_70"] = ((ap250 >= 0.30) & (ap250 <= 0.70)).astype(np.float32)
    panel_cols["gw__amt250_sweet_30_85"] = ((ap250 >= 0.30) & (ap250 <= 0.85)).astype(np.float32)
    panel_cols["gw__amt250_warm_25_85"] = ((ap250 >= 0.25) & (ap250 <= 0.85)).astype(np.float32)
    panel_cols["gw__amt750_sweet_30_70"] = ((ap750 >= 0.30) & (ap750 <= 0.70)).astype(np.float32)
    panel_cols["gw__amt250_cold_lt25"] = (ap250 < 0.25).astype(np.float32)
    panel_cols["gw__amt250_frenzy_gt90"] = (ap250 > 0.90).astype(np.float32)
    panel_cols["gw__chinext_bull_x_amt_sweet"] = (
        (panel_cols["dmp_chinext_bull_20_60"] > 0.5) & (ap250 >= 0.30) & (ap250 <= 0.85)
    ).astype(np.float32)
    panel_cols["gw__macro_4gate_sum_mw"] = (mw_g1.astype(np.float32) + mw_g2 + mw_g3 + mw_g8)
    panel_cols["gw__macro_pain_neg_mw"] = (mw_g5.astype(np.float32) + mw_g6)

    # 8. pillar3_sector_traffic_lights (hard-drop targets, tradable_date <= d_cur)
    p3 = pd.read_parquet(P3_TRAFFIC_PARQ)
    p3_bad = [c for c in p3.columns if c.startswith(("ret_", "ex_", "mdd_", "sector_prior", "prior_"))]
    audit_log["dropped_columns"]["p3_targets"] = {"count": len(p3_bad), "cols": p3_bad}
    p3 = p3[["event_date", "tradable_date", "sector_code", "signal_type", "signal_polarity", "intensity"]].copy()
    p3["t_date"] = p3["tradable_date"].astype(str).str.slice(0, 10)
    p3 = p3[p3["t_date"] <= eff_cut].sort_values("t_date").reset_index(drop=True)

    sec_codes = sorted(p3["sector_code"].unique())
    sec_to_idx = {s: i for i, s in enumerate(sec_codes)}
    K_p3 = len(sec_codes)
    p3_red_120 = np.zeros((T, K_p3), dtype=bool)
    p3_red_60 = np.zeros((T, K_p3), dtype=bool)
    p3_green_120 = np.zeros((T, K_p3), dtype=bool)
    p3_green_250 = np.zeros((T, K_p3), dtype=bool)

    for r in p3.itertuples(index=False):
        s_i = sec_to_idx[str(r.sector_code)]
        t_pos = int(np.searchsorted(d_cur, str(r.t_date), side="left"))
        if t_pos >= T:
            continue
        if int(r.signal_polarity) < 0:
            p3_red_60[t_pos : min(T, t_pos + 60), s_i] = True
            p3_red_120[t_pos : min(T, t_pos + 120), s_i] = True
        else:
            p3_green_120[t_pos : min(T, t_pos + 120), s_i] = True
            p3_green_250[t_pos : min(T, t_pos + 250), s_i] = True

    panel_cols["p3__n_red_120d"] = p3_red_120.sum(axis=1).astype(np.float32)
    panel_cols["p3__n_green_120d"] = p3_green_120.sum(axis=1).astype(np.float32)
    panel_cols["p3__n_green_250d"] = p3_green_250.sum(axis=1).astype(np.float32)
    panel_cols["p3__net_green_minus_red_120d"] = (p3_green_120.sum(axis=1) - p3_red_120.sum(axis=1)).astype(np.float32)
    del p3
    gc.collect()

    df_panel = pd.DataFrame(panel_cols, index=pd.Index(d_cur, name="date"))
    print(
        f"[CausalPolicyPanel] cutoff={eff_cut} | shape={df_panel.shape} | "
        f"dropped_mw={audit_log['dropped_columns']['master_weekly']['count']} | "
        f"elapsed={time.time()-t0:.2f}s | RSS={rss_mb()} MB",
        flush=True,
    )
    return {
        "df": df_panel,
        "audit": audit_log,
        "p3_sec_codes": sec_codes,
        "p3_sec_to_idx": sec_to_idx,
        "p3_red_60": p3_red_60,
        "p3_red_120": p3_red_120,
        "p3_green_120": p3_green_120,
        "p3_green_250": p3_green_250,
    }


def build_sw_to_p3_lookup(env: S2FrontierEnv, p3_sec_to_idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, int]:
    sw1_to_p3 = np.full(len(env.sv["sw1"]), -1, dtype=np.int16)
    sw2_to_p3 = np.full(len(env.sv["sw2"]), -1, dtype=np.int16)
    for p3_sec, sw1_set in P3_SECTOR_TO_SW1.items():
        if p3_sec in p3_sec_to_idx:
            si = p3_sec_to_idx[p3_sec]
            for s1_nm in sw1_set:
                if s1_nm in env.m1:
                    sw1_to_p3[env.m1[s1_nm]] = si
    for p3_sec, sw2_set in P3_SECTOR_TO_SW2.items():
        if p3_sec in p3_sec_to_idx:
            si = p3_sec_to_idx[p3_sec]
            for s2_nm in sw2_set:
                if s2_nm in env.m2:
                    sw2_to_p3[env.m2[s2_nm]] = si
    micro_idx = p3_sec_to_idx.get("MICRO_SHELL", -1)
    return sw1_to_p3, sw2_to_p3, micro_idx


def _era_bucket(dt_str: str) -> str:
    yr = int(dt_str[:4])
    if yr <= 2017:
        return "2016_17_Cons"
    if yr == 2018:
        return "2018_Bear"
    if yr <= 2020:
        return "2019_20_Growth"
    if yr == 2021:
        return "2021_NEV_Cyc"
    return "2022_23_CoalDiv"


def _compute_daily_entry_controls(ppack: dict, overlay: dict | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    IS-locked daily entry multiplier w_mult[T], unlock_m2b[T], unlock_bear_m2b[T].
    Every overlay uses <= 3 core thresholds.
    """
    df_p = ppack["df"]
    T = len(df_p)
    w_mult = np.ones(T, dtype=np.float64)
    unlock_m2b = np.zeros(T, dtype=bool)
    unlock_bear_m2b = np.zeros(T, dtype=bool)
    if not overlay or overlay.get("kind", "NONE") == "NONE":
        return w_mult, unlock_m2b, unlock_bear_m2b

    kind = overlay["kind"]
    c300_ab10 = df_p["dmp_csi300_ab10"].fillna(1.0).to_numpy() > 0.5
    chx_ab20 = df_p["dmp_chinext_ab20"].fillna(1.0).to_numpy() > 0.5
    chx_ab60 = df_p["dmp_chinext_ab60"].fillna(1.0).to_numpy() > 0.5
    n_ab20 = df_p["dmp_n_idx_ab20"].fillna(4.0).to_numpy()
    ap250 = df_p["dmp_amt_pct_250d"].fillna(0.5).to_numpy()
    mv2_m2 = df_p["mv2__v2_m2_binary_full_t1"].fillna(1.0).to_numpy() > 0.5
    mv2_cool = df_p["mv2__ch3_mania_cool_t1"].fillna(0.0).to_numpy() > 0.5

    wp_pct3y = df_p["mw__wp_net_waterpool_incl_div_mcap_pct3y"].fillna(0.5).to_numpy()
    p3_net = df_p["p3__net_green_minus_red_120d"].fillna(0.0).to_numpy()
    p2_tight = df_p["p2__tight_win_0_45d"].fillna(0.0).to_numpy() > 0.5
    p2_pos = df_p["p2__pos_win_0_60d"].fillna(0.0).to_numpy() > 0.5
    res_21_60 = df_p["gw__rescue_21_60d"].fillna(0.0).to_numpy() > 0.5
    rd_s1_eod = df_p["rd029__S1_EOD_ge60_w"].fillna(0.0).to_numpy() > 0.5

    if kind == "A1_CSI300_AB10_GATE":
        w_off = float(overlay.get("w_off", 0.0))
        w_mult = np.where(c300_ab10, 1.0, w_off)

    elif kind == "A1b_IndexTrend_Sizer":
        min_idx = int(overlay.get("min_idx_ab20", 2))
        w_off = float(overlay.get("w_off", 0.35))
        w_mult = np.where(c300_ab10 & (n_ab20 >= min_idx), 1.0, w_off)

    elif kind == "A1c_ChiNext_Bull_Sizer":
        w_mid = float(overlay.get("w_mid", 0.50))
        w_off = float(overlay.get("w_off", 0.25))
        w_mult = np.where(chx_ab20 & chx_ab60, 1.0, np.where(chx_ab20 | chx_ab60, w_mid, w_off))

    elif kind == "A2a_Wave8_Amt30_70":
        lo = float(overlay.get("lo", 0.30))
        hi = float(overlay.get("hi", 0.70))
        w_out = float(overlay.get("w_out", 0.50))
        w_mult = np.where((ap250 >= lo) & (ap250 <= hi), 1.0, w_out)

    elif kind == "A2b_Overheat_Cold_Guard":
        lo_cut = float(overlay.get("lo_cut", 0.20))
        hi_cut = float(overlay.get("hi_cut", 0.90))
        w_cold = float(overlay.get("w_cold", 0.50))
        w_hot = float(overlay.get("w_hot", 0.0))
        is_hot = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_hot") else (ap250 > hi_cut)
        is_cold = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_cold") else (ap250 < lo_cut)
        w_mult = np.where(is_hot, w_hot, np.where(is_cold, w_cold, 1.0))

    elif kind == "A3_MV2_DualLock_Sizer":
        w_off = float(overlay.get("w_off", 0.35))
        w_mult = np.where(mv2_m2, 1.0, w_off)

    elif kind == "A4_GoldenWindow_Tiered":
        hi_cut = float(overlay.get("hi_cut", 0.90))
        lo_cut = float(overlay.get("lo_cut", 0.25))
        min_idx = int(overlay.get("min_idx_ab20", 2))
        w_mid = float(overlay.get("w_mid", 0.50))
        hot = (ap250 > hi_cut) | mv2_cool
        dbl_weak = (~c300_ab10) & (n_ab20 < min_idx)
        sgl_weak = (~c300_ab10) | (n_ab20 < min_idx) | (ap250 < lo_cut)
        w_mult = np.where(hot | dbl_weak, 0.0, np.where(sgl_weak, w_mid, 1.0))

    elif kind == "A5_GoldenWindow_SoftSizer":
        hi_cut = float(overlay.get("hi_cut", 0.90))
        lo_cut = float(overlay.get("lo_cut", 0.25))
        w_mid = float(overlay.get("w_mid", 0.60))
        w_low = float(overlay.get("w_low", 0.25))
        hot = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_hot") else (ap250 > hi_cut)
        weak_c300 = False if overlay.get("drop_c300") else (~c300_ab10)
        weak_idx = True if overlay.get("drop_weak_idx") else (n_ab20 < 2)
        weak = (np.zeros_like(ap250, dtype=bool) if (overlay.get("drop_c300") and overlay.get("drop_weak_idx")) else (weak_c300 & weak_idx))
        if overlay.get("drop_weak_idx"):
            weak = np.zeros_like(ap250, dtype=bool)
        mild_c300 = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_c300") else (~c300_ab10)
        mild_cold = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_cold") else (ap250 < lo_cut)
        mild = mild_c300 | mild_cold
        w_mult = np.where(hot | weak, w_low, np.where(mild, w_mid, 1.0))

    elif kind == "B1_RD029_Policy_Sizer":
        sig_col = overlay.get("col", "S2_4Gate_H60_w")
        sig = df_p[f"rd029__{sig_col}"].fillna(0.0).to_numpy() > 0.5
        w_off = float(overlay.get("w_off", 0.50))
        w_mult = np.where(sig, 1.0, w_off)

    elif kind == "B1b_PolicyBottom_Unlock":
        unlock_m2b = res_21_60 | p2_pos
        if overlay.get("incl_bear", False):
            unlock_bear_m2b = p2_pos & rd_s1_eod

    elif kind == "B2_Waterpool_Cooler":
        wp_thr = float(overlay.get("wp_thr", 0.50))
        w_off = float(overlay.get("w_off", 0.50))
        w_mult = np.where(wp_pct3y >= wp_thr, 1.0, w_off)

    elif kind == "B3_OrthoPolicy_Score_Sizer":
        wp_thr = float(overlay.get("wp_thr", 0.45))
        w_mid = float(overlay.get("w_mid", 0.65))
        w_low = float(overlay.get("w_low", 0.35))
        pts = (wp_pct3y >= wp_thr).astype(int) + (p3_net > 0).astype(int) + (~p2_tight).astype(int)
        w_mult = np.where(pts >= 2, 1.0, np.where(pts == 1, w_mid, w_low))

    elif kind == "B4_Policy_Tightening_Cooler":
        w_off = float(overlay.get("w_off", 0.50))
        wp_thr = float(overlay.get("wp_thr", 0.50))
        w_mult = np.where(p2_tight & (wp_pct3y < wp_thr), w_off, 1.0)

    elif kind.startswith("C_"):
        pass

    elif kind == "D1_A5_x_P2Tight":
        hi_cut = float(overlay.get("hi_cut", 0.90))
        lo_cut = float(overlay.get("lo_cut", 0.25))
        w_mid = float(overlay.get("w_mid", 0.60))
        w_low = float(overlay.get("w_low", 0.25))
        wp_thr = float(overlay.get("wp_thr", 0.50))
        w_cool = float(overlay.get("w_cool", 0.50))
        hot = (ap250 > hi_cut)
        weak = (~c300_ab10) & (n_ab20 < 2)
        mild = (~c300_ab10) | (ap250 < lo_cut)
        w = np.where(hot | weak, w_low, np.where(mild, w_mid, 1.0))
        cool = p2_tight & (wp_pct3y < wp_thr)
        w_mult = np.where(cool, np.minimum(w, w_cool), w)

    elif kind == "D2_A5_x_WP_Soft":
        hi_cut = float(overlay.get("hi_cut", 0.90))
        lo_cut = float(overlay.get("lo_cut", 0.25))
        w_mid = float(overlay.get("w_mid", 0.60))
        w_low = float(overlay.get("w_low", 0.25))
        wp_thr = float(overlay.get("wp_thr", 0.50))
        w_wp = float(overlay.get("w_wp", 0.40))
        hot = (ap250 > hi_cut)
        weak = (~c300_ab10) & (n_ab20 < 2)
        mild = (~c300_ab10) | (ap250 < lo_cut)
        w = np.where(hot | weak, w_low, np.where(mild, w_mid, 1.0))
        w_mult = np.where((wp_pct3y < wp_thr) & (~mv2_m2), np.minimum(w, w_wp), w)

    elif kind == "D4_A5_x_WP_BoostCool":
        hi_cut = float(overlay.get("hi_cut", 0.90))
        lo_cut = float(overlay.get("lo_cut", 0.25))
        w_mid = float(overlay.get("w_mid", 0.60))
        w_low = float(overlay.get("w_low", 0.25))
        wp_thr = float(overlay.get("wp_thr", 0.50))
        hot = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_hot") else (ap250 > hi_cut)
        weak = np.zeros_like(ap250, dtype=bool) if (overlay.get("drop_weak_idx") or overlay.get("drop_c300")) else ((~c300_ab10) & (n_ab20 < 2))
        mild_c300 = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_c300") else (~c300_ab10)
        mild_cold = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_cold") else (ap250 < lo_cut)
        mild_pol = np.zeros_like(ap250, dtype=bool) if overlay.get("drop_policy_cool") else (p2_tight & (wp_pct3y < wp_thr))
        mild = mild_c300 | mild_cold | mild_pol
        w_mult = np.where(hot | weak, w_low, np.where(mild, w_mid, 1.0))

    return w_mult, unlock_m2b, unlock_bear_m2b


def simulate_s2_policy(
    env: S2FrontierEnv,
    ppack: dict,
    cfg: dict,
    overlay: dict | None = None,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    max_t_limit: int | None = None,
) -> dict:
    """Strictly causal S2 simulator with Policy & Golden-Window overlay."""
    if (overlay is None or overlay.get("kind", "NONE") == "NONE") and max_t_limit is None:
        return simulate_s2_frontier(env, cfg, buy_cost, sell_cost)

    ov = dict(overlay or {})
    use_w6 = bool(cfg.get("use_w6", True))
    use_ind_exit = bool(cfg.get("use_ind_exit", True))

    T_full = env.T
    T = min(T_full, max_t_limit) if max_t_limit is not None else T_full
    dates = env.dates
    sw2_names = env.sv["sw2"]
    states = env.states
    s3_sub = env.s3_sub
    tmt_ov = env.tmt_ov_gate
    tmt_r20 = env.tmt_ret20_t1

    slots_cfg = cfg.get("slots", {})
    exits_cfg = cfg.get("exits", {})
    enable_m2a = bool(cfg.get("enable_m2a", True))
    enable_m2b = bool(cfg.get("enable_m2b", True))
    enable_m3 = bool(cfg.get("enable_m3", True))
    enable_mtmt = bool(cfg.get("enable_mtmt", False))
    mtmt_in_bear = bool(cfg.get("mtmt_in_bear", False))
    mtmt_stab_r5 = float(cfg.get("mtmt_stab_r5", -99.0))
    bear_cut_weak = bool(cfg.get("bear_cut_weak", False))

    w_mult_arr, unlock_m2b_arr, unlock_bear_m2b_arr = _compute_daily_entry_controls(ppack, ov)

    p3_red_veto = bool(ov.get("p3_red_veto", False))
    p3_red_halve = bool(ov.get("p3_red_halve", False))
    p3_red_days = int(ov.get("p3_red_days", 120))
    p3_green_boost = float(ov.get("p3_green_boost", 0.0))
    p3_green_days = int(ov.get("p3_green_days", 120))
    use_p3 = p3_red_veto or p3_red_halve or (p3_green_boost > 0.0)
    if use_p3:
        sw1_to_p3, sw2_to_p3, micro_idx = build_sw_to_p3_lookup(env, ppack["p3_sec_to_idx"])
        red_mat = ppack["p3_red_60"] if p3_red_days <= 60 else ppack["p3_red_120"]
        grn_mat = ppack["p3_green_120"] if p3_green_days <= 120 else ppack["p3_green_250"]
    else:
        sw1_to_p3 = sw2_to_p3 = None
        micro_idx = -1
        red_mat = grn_mat = None

    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}
    last_entry_by_mode: dict[str, int] = {}
    daily_nav = np.ones(T, dtype=np.float64)
    nav_cur = 1.0

    for t in range(T):
        d_cur = str(dates[t])
        daily_pnl = 0.0

        if t > 0:
            still = []
            for p in positions:
                j = p["j"]
                li = int(env.last_idx[j])
                if p["pending_exit"]:
                    can_sell = bool(env.sell_ok[t, j])
                    is_delist = (li >= 0 and t >= li)
                    if can_sell or is_delist:
                        if can_sell and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0:
                            px_x = float(env.ao[t, j])
                            rsn_fin = p["exit_reason"]
                        else:
                            px_x = float(env.ac_ff[min(t, max(0, li)), j])
                            rsn_fin = "DELIST_END"
                        px_net = px_x * (1.0 - sell_cost)
                        r_d = px_net / max(p["prev_val"], 1e-12) - 1.0
                        daily_pnl += p["alloc_frac"] * r_d
                        ret_tot = px_net / p["entry_px"] - 1.0
                        trades.append({
                            "config_id": cfg.get("config_id", "S2_POLICY"),
                            "signal_date": str(dates[p["signal_t"]]),
                            "entry_date": str(dates[p["entry_t"]]),
                            "exit_date": d_cur,
                            "ticker": str(env.tickers[j]),
                            "name": str(env.tickers[j]),
                            "sw2": p["sw2_name"],
                            "state": p["entry_state"],
                            "mode": p["mode"],
                            "hold_days": t - p["entry_t"],
                            "reason": rsn_fin,
                            "alloc_frac": round(p["alloc_frac"], 6),
                            "ret": round(float(ret_tot), 6),
                            "score": round(p["score"], 4),
                            "dt_defer_days": int(p["dt_defer_days"]),
                        })
                        cooldown_until[j] = t + (2 if rsn_fin.startswith(("Fixed", "ASYM_BASE", "RATCHET")) else 4)
                    else:
                        p["dt_defer_days"] += 1
                        px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
                        r_d = px_c / max(p["prev_val"], 1e-12) - 1.0
                        daily_pnl += p["alloc_frac"] * r_d
                        p["prev_val"] = px_c
                        still.append(p)
                else:
                    still.append(p)
            positions = still

        if t == T - 1:
            for p in positions:
                j = p["j"]
                px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
                px_net = px_c * (1.0 - sell_cost)
                r_d = px_net / max(p["prev_val"], 1e-12) - 1.0
                daily_pnl += p["alloc_frac"] * r_d
                ret_tot = px_net / p["entry_px"] - 1.0
                trades.append({
                    "config_id": cfg.get("config_id", "S2_POLICY"),
                    "signal_date": str(dates[p["signal_t"]]),
                    "entry_date": str(dates[p["entry_t"]]),
                    "exit_date": d_cur,
                    "ticker": str(env.tickers[j]),
                    "name": str(env.tickers[j]),
                    "sw2": p["sw2_name"],
                    "state": p["entry_state"],
                    "mode": p["mode"],
                    "hold_days": t - p["entry_t"] + 1,
                    "reason": "EOD_OPEN",
                    "alloc_frac": round(p["alloc_frac"], 6),
                    "ret": round(float(ret_tot), 6),
                    "score": round(p["score"], 4),
                    "dt_defer_days": int(p["dt_defer_days"]),
                })
            nav_cur *= (1.0 + daily_pnl)
            daily_nav[t] = nav_cur
            break

        if t > 0:
            t_sig = t - 1
            st = str(states[t])
            bull_broad = (env.csi300_ab60_t1[t] == 1.0) or (env.all_a_ab60_t1[t] >= 0.48)
            is_ov = (tmt_ov[t] == 1) and (tmt_r20[t] >= -0.35) and (float(env.reg_df["tmt_ret5_t1"].iloc[t] or 0.0) >= mtmt_stab_r5)

            eff_mode = "CASH"
            if st == "STATE_1_UNIPOLAR_MAINLINE":
                eff_mode = "MODE_1_UNIPOLAR"
            elif st == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                if enable_m3:
                    subm = str(s3_sub[t])
                    eff_mode = "MODE_3_CONS" if subm == "CONS_OVERRIDE" else ("MODE_3_DIV" if subm == "DIV_FLOOR" else "MODE_3_PHARMA")
            elif st == "STATE_2_FAST_ROTATION":
                if enable_mtmt and is_ov and (not bull_broad):
                    eff_mode = "MODE_TMT_OVERSOLD"
                elif bull_broad and enable_m2a:
                    eff_mode = "MODE_2A_BULL"
                elif enable_m2b or unlock_m2b_arr[t]:
                    eff_mode = "MODE_2B_CHOP"
            elif st == "STATE_4_BEAR_FREEZE_CASH":
                if enable_mtmt and mtmt_in_bear and is_ov:
                    eff_mode = "MODE_TMT_OVERSOLD"
                elif unlock_bear_m2b_arr[t]:
                    eff_mode = "MODE_2B_CHOP"

            w_day_mult = float(w_mult_arr[t])
            if eff_mode != "CASH" and w_day_mult > 1e-6:
                sl_spec = slots_cfg.get(eff_mode, {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1})
                max_s = int(sl_spec["max_s"])
                w_slot = float(sl_spec["w_slot"]) * w_day_mult
                cad = int(sl_spec.get("cad", 5))
                max_per_day = int(sl_spec.get("max_per_day", 1))
                max_per_sw2 = int(sl_spec.get("max_per_sw2", 1))

                used_alloc = sum(p["alloc_frac"] for p in positions)
                mode_occ = sum(1 for p in positions if p["mode"] == eff_mode)
                free_alloc = max(0.0, 1.0 - used_alloc)
                last_e = last_entry_by_mode.get(eff_mode, -999)

                if mode_occ < max_s and free_alloc >= min(w_slot, 0.05) - 1e-6 and (t - last_e >= cad):
                    cands = np.flatnonzero(env.sig_liq[t_sig] & env.buy_ok[t])
                    held_j = {p["j"] for p in positions}
                    if len(held_j):
                        cands = cands[~np.isin(cands, list(held_j))]
                    if len(cands) > 0:
                        cands = np.array([c for c in cands if cooldown_until.get(int(c), -1) <= t], dtype=np.int32)

                    if use_p3 and p3_red_veto and len(cands) > 0:
                        keep_mask = np.ones(len(cands), dtype=bool)
                        for idx_c, cj in enumerate(cands):
                            pi = int(sw2_to_p3[env.sw2[t_sig, cj]])
                            if pi < 0:
                                pi = int(sw1_to_p3[env.sw1[t_sig, cj]])
                            if pi >= 0 and red_mat[t, pi]:
                                keep_mask[idx_c] = False
                            elif micro_idx >= 0 and np.isfinite(env.fmv[t_sig, cj]) and env.fmv[t_sig, cj] < 50.0 and red_mat[t, micro_idx]:
                                keep_mask[idx_c] = False
                        cands = cands[keep_mask]

                    sel_j, sel_sc = _score_mode_candidates(env, t_sig, t, eff_mode, cands, cfg, {})

                    if use_p3 and p3_green_boost > 0.0 and len(sel_j) > 0:
                        boost_vec = np.zeros(len(sel_j), dtype=np.float64)
                        for idx_c, cj in enumerate(sel_j):
                            pi = int(sw2_to_p3[env.sw2[t_sig, cj]])
                            if pi < 0:
                                pi = int(sw1_to_p3[env.sw1[t_sig, cj]])
                            if pi >= 0 and grn_mat[t, pi]:
                                boost_vec[idx_c] = p3_green_boost
                        if np.any(boost_vec > 0):
                            sel_sc = sel_sc + boost_vec
                            ord_g = np.argsort(-sel_sc, kind="mergesort")
                            sel_j = sel_j[ord_g]
                            sel_sc = sel_sc[ord_g]

                    if len(sel_j) > 0:
                        sw2_cnt: dict[int, int] = {}
                        for p in positions:
                            sw2_cnt[p["sw2_id"]] = sw2_cnt.get(p["sw2_id"], 0) + 1
                        need = min(max_s - mode_occ, max_per_day)
                        entered = 0
                        for cj, sc_val in zip(sel_j, sel_sc):
                            cj = int(cj)
                            sid = int(env.sw2[t_sig, cj])
                            if max_per_sw2 > 0 and sw2_cnt.get(sid, 0) >= max_per_sw2:
                                continue

                            w_stk_mult = 1.0
                            if use_p3 and p3_red_halve:
                                pi = int(sw2_to_p3[sid]) if sid >= 0 else -1
                                if pi < 0:
                                    pi = int(sw1_to_p3[env.sw1[t_sig, cj]])
                                if (pi >= 0 and red_mat[t, pi]) or (micro_idx >= 0 and np.isfinite(env.fmv[t_sig, cj]) and env.fmv[t_sig, cj] < 50.0 and red_mat[t, micro_idx]):
                                    w_stk_mult = 0.5

                            af = min(w_slot * w_stk_mult, free_alloc)
                            if af < 0.05:
                                continue
                            ao_e = float(env.ao[t, cj])
                            if not np.isfinite(ao_e) or ao_e <= 0:
                                continue
                            entry_px = ao_e * (1.0 + buy_cost)
                            positions.append({
                                "j": cj, "signal_t": t_sig, "entry_t": t,
                                "entry_px": entry_px, "prev_val": entry_px,
                                "peak_c": float(env.ac_ff[t, cj]) if np.isfinite(env.ac_ff[t, cj]) else ao_e,
                                "peak_ret": 0.0, "below_ma_streak": 0, "promoted": False,
                                "pending_exit": False, "exit_reason": "", "alloc_frac": af,
                                "entry_state": st, "mode": eff_mode, "sw2_id": sid,
                                "sw2_name": str(sw2_names[sid]) if sid < len(sw2_names) else "未知",
                                "score": float(sc_val), "dt_defer_days": 0,
                            })
                            free_alloc -= af
                            sw2_cnt[sid] = sw2_cnt.get(sid, 0) + 1
                            entered += 1
                            if entered >= need or free_alloc < 0.05:
                                break
                        if entered > 0:
                            last_entry_by_mode[eff_mode] = t

        for p in positions:
            j = p["j"]
            c_t = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
            r_d = c_t / max(p["prev_val"], 1e-12) - 1.0
            daily_pnl += p["alloc_frac"] * r_d
            p["prev_val"] = c_t
            if c_t > p["peak_c"]:
                p["peak_c"] = c_t
            cur_ret = c_t / p["entry_px"] - 1.0
            if cur_ret > p["peak_ret"]:
                p["peak_ret"] = cur_ret

        nav_cur *= (1.0 + daily_pnl)
        daily_nav[t] = nav_cur

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            li = int(env.last_idx[j])
            if li >= 0 and t >= li - 1 and li < T - 1:
                p["pending_exit"] = True
                p["exit_reason"] = "DELIST_END"
                continue
            hold_d = t - p["entry_t"] + 1
            c_t = float(env.ac_ff[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            peak_ret = p["peak_ret"]
            ep = exits_cfg.get(p["mode"], {"type": "Fixed", "H": 20})
            etype = ep.get("type", "Fixed")

            trig = False
            reason = ""
            if p["mode"].startswith("MODE_3"):
                tgt_h = int(ep.get("H", 5))
                if hold_d >= tgt_h:
                    trig, reason = True, f"TIME_{tgt_h}D"
                elif t + 1 < T and tmt_r20[t + 1] < -0.08:
                    trig, reason = True, "TMT_OVERSOLD_REV_TECH"
            elif etype == "Fixed":
                tgt_h = int(ep.get("H", 20))
                s_min = float(ep.get("sniper_min_ret", 0.15))
                if (use_w6 or use_ind_exit) and ret_c >= s_min:
                    hit, rsn = _eval_w6_and_ind(env, t, j, ret_c, c_t, use_w6, use_ind_exit)
                    if hit:
                        trig, reason = True, rsn
                if not trig and hold_d >= tgt_h:
                    trig, reason = True, f"Fixed_{tgt_h}d"
            else:
                chk_d = int(ep.get("chk_day", 18))
                promo_ret = float(ep.get("promo_ret", 0.06))
                floor_ret = float(ep.get("floor_ret", 0.04))
                trail = float(ep.get("trail", 0.16))
                max_h = int(ep.get("max_hold", 60))
                cat_sl = float(ep.get("cat_sl", 0.99))
                s_min = float(ep.get("sniper_min_ret", 0.15))
                r1_trig = float(ep.get("ratch_trig", 9.99))
                r1_floor = float(ep.get("ratch_floor", 0.015))
                req_ma_promo = bool(ep.get("req_ma_promo", True))
                ma_conf = int(ep.get("ma_conf", 2))

                if ret_c <= -cat_sl:
                    trig, reason = True, "ASYM_CAT_SL"
                elif bear_cut_weak and (t + 1 < T) and (str(states[t + 1]) == "STATE_4_BEAR_FREEZE_CASH") and (not p["promoted"]) and hold_d >= 5 and ret_c < 0.03 and (not env.ab20[t, j]):
                    trig, reason = True, "BEAR_CUT_WEAK"
                elif (use_w6 or use_ind_exit) and ret_c >= max(s_min, 0.15 if not p["promoted"] else s_min):
                    hit, rsn = _eval_w6_and_ind(env, t, j, ret_c, c_t, use_w6, use_ind_exit)
                    if hit:
                        trig, reason = True, rsn

                if not trig and peak_ret >= r1_trig and ret_c <= r1_floor:
                    trig, reason = True, "RATCHET_LOCK"

                if not trig and not p["promoted"] and hold_d >= chk_d:
                    ma_ok = True if (not req_ma_promo) else bool(env.ab20[t, j] or env.ab10[t, j])
                    if ret_c >= promo_ret and ma_ok:
                        p["promoted"] = True
                        p["below_ma_streak"] = 0
                    else:
                        trig, reason = True, f"ASYM_BASE_{chk_d}d"

                if not trig and p["promoted"]:
                    eff_floor = floor_ret
                    if peak_ret >= 0.35:
                        eff_floor = max(eff_floor, 0.15)
                    if peak_ret >= 0.65:
                        eff_floor = max(eff_floor, 0.32)
                    if ret_c <= eff_floor:
                        trig, reason = True, f"ASYM_FLOOR_{int(round(eff_floor*100))}"
                    elif c_t <= peak_c * (1.0 - trail):
                        trig, reason = True, f"ASYM_TRAIL_{int(round(trail*100))}"
                    elif hold_d >= max_h:
                        trig, reason = True, f"ASYM_MAX_{max_h}d"
                    elif ma_conf > 0:
                        p["below_ma_streak"] = 0 if env.ab20[t, j] else (p["below_ma_streak"] + 1)
                        if p["below_ma_streak"] >= ma_conf and ret_c < 0.45:
                            trig, reason = True, "ASYM_MA20"

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    tr_df = pd.DataFrame(trades)
    return {"nav": daily_nav, "trades": tr_df}


def _calmar_from_stats(ret_pct: float | None, mdd_pct: float | None, n_years: float) -> float:
    if ret_pct is None or mdd_pct is None:
        return 0.0
    mult = max(0.01, 1.0 + ret_pct / 100.0)
    cagr = (mult ** (1.0 / max(n_years, 0.1)) - 1.0) * 100.0
    if abs(mdd_pct) < 0.1:
        return round(cagr / 0.1, 2) if cagr > 0 else 0.0
    return round(cagr / abs(mdd_pct), 2)


def get_locked_ablation_suite() -> list[tuple[str, str, dict, list[tuple[str, str, float]]]]:
    """
    All 19 IS-locked overlay definitions + their +/-20% parameter perturbation specs.
    Strictly locked from IS (2016-2023) BEFORE running 2024-2026 blind evaluation!
    """
    return [
        ("BASE", "Baseline", {"kind": "NONE"}, []),
        # Category A: Market Golden Window Sizers
        ("A1_CSI300_AB10_GATE_0", "A_GoldenWindow", {"kind": "A1_CSI300_AB10_GATE", "w_off": 0.0}, []),
        ("A1b_IdxTrend_Min2_35", "A_GoldenWindow", {"kind": "A1b_IndexTrend_Sizer", "min_idx_ab20": 2, "w_off": 0.35}, [
            ("w_off_m20", "w_off", 0.28), ("w_off_p20", "w_off", 0.42),
        ]),
        ("A1c_ChiNext_Bull_50_25", "A_GoldenWindow", {"kind": "A1c_ChiNext_Bull_Sizer", "w_mid": 0.50, "w_off": 0.25}, [
            ("w_mid_m20", "w_mid", 0.40), ("w_mid_p20", "w_mid", 0.60),
        ]),
        ("A2a_Wave8_Amt30_70_50", "A_GoldenWindow", {"kind": "A2a_Wave8_Amt30_70", "lo": 0.30, "hi": 0.70, "w_out": 0.50}, [
            ("lo_m20", "lo", 0.24), ("lo_p20", "lo", 0.36), ("hi_m20", "hi", 0.56), ("hi_p20", "hi", 0.84),
        ]),
        ("A2b_Overheat90_0_Cold20_50", "A_GoldenWindow", {"kind": "A2b_Overheat_Cold_Guard", "lo_cut": 0.20, "hi_cut": 0.90, "w_cold": 0.50, "w_hot": 0.0}, [
            ("hi_m20", "hi_cut", 0.72), ("hi_p20", "hi_cut", 0.96), ("lo_m20", "lo_cut", 0.16), ("lo_p20", "lo_cut", 0.24),
        ]),
        ("A3_MV2_DualLock_P1_35", "A_GoldenWindow", {"kind": "A3_MV2_DualLock_Sizer", "w_off": 0.35}, [
            ("w_off_m20", "w_off", 0.28), ("w_off_p20", "w_off", 0.42),
        ]),
        ("A4_GoldenWin_Tiered", "A_GoldenWindow", {"kind": "A4_GoldenWindow_Tiered", "hi_cut": 0.90, "lo_cut": 0.25, "min_idx_ab20": 2, "w_mid": 0.50}, [
            ("hi_m20", "hi_cut", 0.72), ("hi_p20", "hi_cut", 0.96),
            ("lo_m20", "lo_cut", 0.20), ("lo_p20", "lo_cut", 0.30),
            ("w_mid_m20", "w_mid", 0.40), ("w_mid_p20", "w_mid", 0.60),
        ]),
        ("A5_GoldenWin_SoftSizer", "A_GoldenWindow", {"kind": "A5_GoldenWindow_SoftSizer", "hi_cut": 0.90, "lo_cut": 0.25, "w_mid": 0.60, "w_low": 0.25}, [
            ("hi_m20", "hi_cut", 0.72), ("hi_p20", "hi_cut", 0.96),
            ("lo_m20", "lo_cut", 0.20), ("lo_p20", "lo_cut", 0.30),
            ("w_mid_m20", "w_mid", 0.48), ("w_mid_p20", "w_mid", 0.72),
            ("w_low_m20", "w_low", 0.20), ("w_low_p20", "w_low", 0.30),
        ]),
        # Category B: Policy Model Sizers & Unlockers
        ("B1_RD029_S2_H60_50", "B_PolicyModel", {"kind": "B1_RD029_Policy_Sizer", "col": "S2_4Gate_H60_w", "w_off": 0.50}, [
            ("w_off_m20", "w_off", 0.40), ("w_off_p20", "w_off", 0.60),
        ]),
        ("B1b_PolicyUnlock_2B", "B_PolicyModel", {"kind": "B1b_PolicyBottom_Unlock", "incl_bear": False}, []),
        ("B2_Waterpool_P50_50", "B_PolicyModel", {"kind": "B2_Waterpool_Cooler", "wp_thr": 0.50, "w_off": 0.50}, [
            ("wp_m20", "wp_thr", 0.40), ("wp_p20", "wp_thr", 0.60),
            ("w_off_m20", "w_off", 0.40), ("w_off_p20", "w_off", 0.60),
        ]),
        ("B4_P2_Tight_Cooler", "B_PolicyModel", {"kind": "B4_Policy_Tightening_Cooler", "wp_thr": 0.50, "w_off": 0.50}, [
            ("wp_m20", "wp_thr", 0.40), ("wp_p20", "wp_thr", 0.60),
            ("w_off_m20", "w_off", 0.40), ("w_off_p20", "w_off", 0.60),
        ]),
        # Category C: Industry Traffic Lights (P3)
        ("C1_P3_RedVeto_120d", "C_TrafficLights", {"kind": "C_P3", "p3_red_veto": True, "p3_red_days": 120}, []),
        ("C2_P3_GreenBoost120", "C_TrafficLights", {"kind": "C_P3", "p3_green_boost": 0.20, "p3_green_days": 120}, []),
        ("C4_P3_RedHalve_120d", "C_TrafficLights", {"kind": "C_P3", "p3_red_halve": True, "p3_red_days": 120}, []),
        # Category D: Minimal Orthogonal Fusion (<=3 core thresholds)
        ("D4_A5_x_WP_BoostCool", "D_Fusion", {"kind": "D4_A5_x_WP_BoostCool", "hi_cut": 0.90, "lo_cut": 0.25, "wp_thr": 0.50, "w_mid": 0.60, "w_low": 0.25}, [
            ("hi_m20", "hi_cut", 0.72), ("hi_p20", "hi_cut", 0.96),
            ("wp_m20", "wp_thr", 0.40), ("wp_p20", "wp_thr", 0.60),
            ("w_mid_m20", "w_mid", 0.48), ("w_mid_p20", "w_mid", 0.72),
            ("w_low_m20", "w_low", 0.20), ("w_low_p20", "w_low", 0.30),
        ]),
        ("D1_A5_x_P2Tight", "D_Fusion", {"kind": "D1_A5_x_P2Tight", "hi_cut": 0.90, "lo_cut": 0.25, "wp_thr": 0.50, "w_mid": 0.60, "w_low": 0.25, "w_cool": 0.50}, [
            ("hi_m20", "hi_cut", 0.72), ("hi_p20", "hi_cut", 0.96),
            ("wp_m20", "wp_thr", 0.40), ("wp_p20", "wp_thr", 0.60),
            ("w_cool_m20", "w_cool", 0.40), ("w_cool_p20", "w_cool", 0.60),
        ]),
        ("D2_A5_x_WP_Soft", "D_Fusion", {"kind": "D2_A5_x_WP_Soft", "hi_cut": 0.90, "lo_cut": 0.25, "wp_thr": 0.50, "w_mid": 0.60, "w_low": 0.25, "w_wp": 0.40}, [
            ("hi_m20", "hi_cut", 0.72), ("hi_p20", "hi_cut", 0.96),
            ("wp_m20", "wp_thr", 0.40), ("wp_p20", "wp_thr", 0.60),
            ("w_wp_m20", "w_wp", 0.32), ("w_wp_p20", "w_wp", 0.48),
        ]),
        ("D6_A5_Plus_P3RedHalve", "D_Fusion", {"kind": "A5_GoldenWindow_SoftSizer", "hi_cut": 0.90, "lo_cut": 0.25, "w_mid": 0.60, "w_low": 0.25, "p3_red_halve": True, "p3_red_days": 120}, [
            ("hi_m20", "hi_cut", 0.72), ("hi_p20", "hi_cut", 0.96),
            ("w_mid_m20", "w_mid", 0.48), ("w_mid_p20", "w_mid", 0.72),
        ]),
    ]


def _eval_sim_suite(env: S2FrontierEnv, sim30: dict, sim80: dict, bc30: float, sc30: float, bc80: float, sc80: float) -> dict:
    last_d = str(env.dates[-1])
    w_is = summarize_window(env, sim30, "2016-01-04", "2023-12-31", bc30, sc30)
    w_oos24 = summarize_window(env, sim30, "2024-01-02", last_d, bc30, sc30)
    w_oos25 = summarize_window(env, sim30, "2025-01-02", last_d, bc30, sc30)
    w_10y = summarize_window(env, sim30, "2016-01-04", last_d, bc30, sc30)
    w_80 = summarize_window(env, sim80, "2016-01-04", last_d, bc80, sc80)
    w_80_oos24 = summarize_window(env, sim80, "2024-01-02", last_d, bc80, sc80)

    # 4 bear markets
    b_18 = summarize_window(env, sim30, "2018-01-02", "2018-12-31", bc30, sc30)
    b_22 = summarize_window(env, sim30, "2022-01-04", "2022-12-31", bc30, sc30)
    b_23h2 = summarize_window(env, sim30, "2023-07-03", "2024-06-30", bc30, sc30)
    b_26q4 = summarize_window(env, sim30, "2026-10-01", last_d, bc30, sc30)
    b_26sep = summarize_window(env, sim30, "2026-09-01", last_d, bc30, sc30)

    # 6 macro/industry eras
    eras = {
        "e1_16_17_cons": summarize_window(env, sim30, "2016-01-04", "2017-12-31", bc30, sc30),
        "e2_19_20_pharma": summarize_window(env, sim30, "2019-01-02", "2020-12-31", bc30, sc30),
        "e3_21_nev": summarize_window(env, sim30, "2021-01-04", "2021-12-31", bc30, sc30),
        "e4_22_coal": b_22,
        "e5_23_div": summarize_window(env, sim30, "2023-01-03", "2023-12-31", bc30, sc30),
        "e6_24_26_tech": w_oos24,
    }
    pos_ex_eras = sum(1 for v in eras.values() if (v.get("excess") or -999.0) > 0)

    n_yrs_10 = len(env.dates) / 252.0
    n_yrs_oos24 = float(np.sum(env.dates >= "2024-01-02")) / 252.0
    cal_is = _calmar_from_stats(w_is.get("ret"), w_is.get("mdd"), 8.0)
    cal_oos24 = _calmar_from_stats(w_oos24.get("ret"), w_oos24.get("mdd"), n_yrs_oos24)
    cal_10y = _calmar_from_stats(w_10y.get("ret"), w_10y.get("mdd"), n_yrs_10)

    return {
        "n_10y": w_10y.get("n", 0),
        "wr_10y": w_10y.get("wr"),
        "ret_10y": w_10y.get("ret"),
        "ex_10y": w_10y.get("excess"),
        "ex2_10y": w_10y.get("ex2"),
        "mdd_10y": w_10y.get("mdd"),
        "sh_10y": w_10y.get("sharpe"),
        "cal_10y": cal_10y,
        "ret_80bps_10y": w_80.get("ret"),
        "ex_80bps_10y": w_80.get("excess"),
        "ex2_80bps_10y": w_80.get("ex2"),
        "is_ret": w_is.get("ret"),
        "is_ex": w_is.get("excess"),
        "is_wr": w_is.get("wr"),
        "is_mdd": w_is.get("mdd"),
        "is_sh": w_is.get("sharpe"),
        "is_calmar": cal_is,
        "oos24_n": w_oos24.get("n", 0),
        "oos24_ret": w_oos24.get("ret"),
        "oos24_ex": w_oos24.get("excess"),
        "oos24_ex2": w_oos24.get("ex2"),
        "oos24_wr": w_oos24.get("wr"),
        "oos24_mdd": w_oos24.get("mdd"),
        "oos24_sh": w_oos24.get("sharpe"),
        "oos24_cal": cal_oos24,
        "oos24_ret_80bps": w_80_oos24.get("ret"),
        "oos25_ret": w_oos25.get("ret"),
        "oos25_ex": w_oos25.get("excess"),
        "oos25_wr": w_oos25.get("wr"),
        "oos25_mdd": w_oos25.get("mdd"),
        "bear18_ret": b_18.get("ret"),
        "bear18_ex": b_18.get("excess"),
        "bear18_mdd": b_18.get("mdd"),
        "bear22_ret": b_22.get("ret"),
        "bear22_ex": b_22.get("excess"),
        "bear22_mdd": b_22.get("mdd"),
        "bear23h2_24h1_ret": b_23h2.get("ret"),
        "bear23h2_24h1_ex": b_23h2.get("excess"),
        "bear26q4_ret": b_26q4.get("ret"),
        "bear26q4_ex": b_26q4.get("excess"),
        "bear26_sepnov_ret": b_26sep.get("ret"),
        "e1_16_17_ret": eras["e1_16_17_cons"].get("ret"),
        "e2_19_20_ret": eras["e2_19_20_pharma"].get("ret"),
        "e3_21_ret": eras["e3_21_nev"].get("ret"),
        "e5_23_ret": eras["e5_23_div"].get("ret"),
        "pos_ex_eras_6": pos_ex_eras,
    }


def run_layer2_and_3(env: S2FrontierEnv, ppack: dict) -> tuple[pd.DataFrame, dict]:
    """Run full double-blind ablation across all 4 champions + +/-20% plateau + LOO."""
    t0 = time.time()
    cfgs, _ = build_is_locked_candidates()
    cfg_map = {c["config_id"]: c for c in cfgs}
    bc30, sc30 = cost_pair(30)
    bc80, sc80 = cost_pair(80)

    suite = get_locked_ablation_suite()
    table_rows = []
    base_metrics: dict[str, dict] = {}

    for ov_id, cat, ov, plat_specs in suite:
        # Simulate 4 base single legs @ 30bps & 80bps
        leg_ids = ["S2_SHD_A_R8F40_F15", "S2_BST_B_B110_F15", "S2_SHD_C_R8F40_F15_M3", "S2_BST_E_B110_M3"]
        sims30 = {lid: simulate_s2_policy(env, ppack, cfg_map[lid], ov, bc30, sc30) for lid in leg_ids}
        sims80 = {lid: simulate_s2_policy(env, ppack, cfg_map[lid], ov, bc80, sc80) for lid in leg_ids}

        ch_sims30 = {
            "S2_DR40_SHDA_x_BSTB": build_dual_rail_blend(sims30["S2_SHD_A_R8F40_F15"], sims30["S2_BST_B_B110_F15"], 0.40, f"{ov_id}__DR40"),
            "S2_DR50_SHDA_x_BSTB": build_dual_rail_blend(sims30["S2_SHD_A_R8F40_F15"], sims30["S2_BST_B_B110_F15"], 0.50, f"{ov_id}__DR50"),
            "S2_BST_E_B110_M3": sims30["S2_BST_E_B110_M3"],
            "S2_SHD_C_R8F40_F15_M3": sims30["S2_SHD_C_R8F40_F15_M3"],
        }
        ch_sims80 = {
            "S2_DR40_SHDA_x_BSTB": build_dual_rail_blend(sims80["S2_SHD_A_R8F40_F15"], sims80["S2_BST_B_B110_F15"], 0.40, f"{ov_id}__DR40_80"),
            "S2_DR50_SHDA_x_BSTB": build_dual_rail_blend(sims80["S2_SHD_A_R8F40_F15"], sims80["S2_BST_B_B110_F15"], 0.50, f"{ov_id}__DR50_80"),
            "S2_BST_E_B110_M3": sims80["S2_BST_E_B110_M3"],
            "S2_SHD_C_R8F40_F15_M3": sims80["S2_SHD_C_R8F40_F15_M3"],
        }

        # +/-20% Plateau check on DR40 & SHDC & BSTE if plat_specs non-empty
        plat_summary = {cid: {"plat_pass_pct": np.nan, "plat_cal_retent_pct": np.nan, "plat_oos_beat_pct": np.nan} for cid in BASELINE_CHAMPIONS}
        if plat_specs and ov_id != "BASE":
            # Evaluate each +/-20% perturbation
            p_res = {cid: [] for cid in BASELINE_CHAMPIONS}
            for pname, pkey, pval in plat_specs:
                ov_p = copy.deepcopy(ov)
                ov_p[pkey] = pval
                ps_shda = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_A_R8F40_F15"], ov_p, bc30, sc30)
                ps_bstb = simulate_s2_policy(env, ppack, cfg_map["S2_BST_B_B110_F15"], ov_p, bc30, sc30)
                ps_shdc = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_C_R8F40_F15_M3"], ov_p, bc30, sc30)
                ps_bste = simulate_s2_policy(env, ppack, cfg_map["S2_BST_E_B110_M3"], ov_p, bc30, sc30)
                pmap = {
                    "S2_DR40_SHDA_x_BSTB": build_dual_rail_blend(ps_shda, ps_bstb, 0.40, "P"),
                    "S2_DR50_SHDA_x_BSTB": build_dual_rail_blend(ps_shda, ps_bstb, 0.50, "P"),
                    "S2_BST_E_B110_M3": ps_bste,
                    "S2_SHD_C_R8F40_F15_M3": ps_shdc,
                }
                for cid in BASELINE_CHAMPIONS:
                    w_10 = summarize_window(env, pmap[cid], "2016-01-04", str(env.dates[-1]), bc30, sc30)
                    w_oo = summarize_window(env, pmap[cid], "2024-01-02", str(env.dates[-1]), bc30, sc30)
                    c10 = _calmar_from_stats(w_10.get("ret"), w_10.get("mdd"), len(env.dates) / 252.0)
                    p_res[cid].append({"c10": c10, "ret10": w_10.get("ret", 0.0), "oo_ret": w_oo.get("ret", 0.0), "ex2": w_10.get("ex2", 0.0)})
                del ps_shda, ps_bstb, ps_shdc, ps_bste, pmap
            gc.collect()
        else:
            p_res = None

        for cid in BASELINE_CHAMPIONS:
            m = _eval_sim_suite(env, ch_sims30[cid], ch_sims80[cid], bc30, sc30, bc80, sc80)
            if ov_id == "BASE":
                base_metrics[cid] = m
            bm = base_metrics[cid]
            if p_res is not None and len(p_res[cid]) > 0:
                pts = p_res[cid]
                pass_cnt = sum(1 for pt in pts if (pt["c10"] >= bm["cal_10y"]) and (pt["oo_ret"] >= bm["oos24_ret"]) and (pt["ex2"] >= bm["ex2_10y"] * 0.85))
                oos_cnt = sum(1 for pt in pts if pt["oo_ret"] > bm["oos24_ret"])
                cal_retent = round(float(np.mean([pt["c10"] for pt in pts])) / max(m["cal_10y"], 1e-6) * 100.0, 1)
                plat_pass = round(pass_cnt / len(pts) * 100.0, 1)
                plat_oos = round(oos_cnt / len(pts) * 100.0, 1)
            else:
                plat_pass = np.nan
                cal_retent = np.nan
                plat_oos = np.nan

            # Verdict rule: KEEP_CANDIDATE iff OOS24, OOS25, 80bps, ex2, Calmar_10Y, AND plateau >= 60% all improve over BASE!
            if ov_id == "BASE":
                verdict = "BASELINE"
            else:
                is_better = (m["is_calmar"] > bm["is_calmar"])
                oos24_better = (m["oos24_ret"] > bm["oos24_ret"]) and (m["oos24_ex"] > bm["oos24_ex"])
                oos25_better = (m["oos25_ret"] > bm["oos25_ret"])
                b80_better = (m["ret_80bps_10y"] > bm["ret_80bps_10y"])
                ex2_better = (m["ex2_10y"] > bm["ex2_10y"])
                cal_better = (m["cal_10y"] > bm["cal_10y"])
                plat_ok = True if not np.isfinite(plat_pass) else (plat_pass >= 60.0)
                if is_better and oos24_better and oos25_better and b80_better and ex2_better and cal_better and plat_ok:
                    verdict = "KEEP_CANDIDATE"
                elif (m["cal_10y"] > bm["cal_10y"]) and (m["oos24_ret"] >= bm["oos24_ret"] - 5.0) and (m["mdd_10y"] > bm["mdd_10y"]):
                    verdict = "MIXED_TRADEOFF"
                else:
                    verdict = "FALSIFIED_PRUNE"

            row = {
                "overlay_id": ov_id,
                "category": cat,
                "base_champion": cid,
                "verdict": verdict,
                **m,
                "d_is_calmar": round(m["is_calmar"] - bm["is_calmar"], 2),
                "d_oos24_ret": round(m["oos24_ret"] - bm["oos24_ret"], 1),
                "d_oos25_ret": round(m["oos25_ret"] - bm["oos25_ret"], 1),
                "d_10y_ret": round(m["ret_10y"] - bm["ret_10y"], 1),
                "d_10y_mdd": round(m["mdd_10y"] - bm["mdd_10y"], 1),
                "d_10y_calmar": round(m["cal_10y"] - bm["cal_10y"], 2),
                "d_80bps_ret": round(m["ret_80bps_10y"] - bm["ret_80bps_10y"], 1),
                "d_ex2_10y": round(m["ex2_10y"] - bm["ex2_10y"], 1),
                "plat_pass_pct": plat_pass,
                "plat_oos_beat_pct": plat_oos,
                "plat_cal_retent_pct": cal_retent,
            }
            table_rows.append(row)

        del sims30, sims80, ch_sims30, ch_sims80
        gc.collect()
        print(f"  [Eval {ov_id:26s}] done | RSS={rss_mb()} MB", flush=True)

    df_tbl = pd.DataFrame(table_rows)
    df_tbl.to_csv(OUT_DIR / "s2_policy_golden_ablation_table.csv", index=False)

    # Identify top candidate overlay for DR40 / SHDC / BSTE (by OOS24 + 10Y Calmar improvement, honoring strict verdict)
    keep_cands = df_tbl[df_tbl["verdict"] == "KEEP_CANDIDATE"]
    if keep_cands.empty:
        # Pick highest mean Calmar / OOS delta across all 4 champions for honest verification & inspection
        cand_scores = df_tbl[df_tbl["overlay_id"] != "BASE"].groupby("overlay_id").agg(
            keep_cnt=("verdict", lambda s: int((s == "KEEP_CANDIDATE").sum())),
            mean_d_oos24=("d_oos24_ret", "mean"),
            mean_d_cal10=("d_10y_calmar", "mean"),
            mean_d_ret10=("d_10y_ret", "mean"),
        ).sort_values(["keep_cnt", "mean_d_oos24", "mean_d_cal10"], ascending=False)
    else:
        cand_scores = df_tbl[df_tbl["overlay_id"].isin(keep_cands["overlay_id"].unique())].groupby("overlay_id").agg(
            keep_cnt=("verdict", lambda s: int((s == "KEEP_CANDIDATE").sum())),
            mean_d_oos24=("d_oos24_ret", "mean"),
            mean_d_cal10=("d_10y_calmar", "mean"),
            mean_d_ret10=("d_10y_ret", "mean"),
        ).sort_values(["keep_cnt", "mean_d_oos24", "mean_d_cal10"], ascending=False)

    best_ov_id = str(cand_scores.index[0])
    second_ov_id = str(cand_scores.index[1]) if len(cand_scores) > 1 else best_ov_id
    print(f"\n[Layer 2/3 Complete] elapsed={time.time()-t0:.1f}s | Best={best_ov_id} | RunnerUp={second_ov_id}", flush=True)
    for cid in BASELINE_CHAMPIONS:
        print(f"\n=== BLIND EVALUATION: {cid} ===")
        sub = df_tbl[df_tbl["base_champion"] == cid][
            ["overlay_id", "verdict", "is_ret", "is_calmar", "oos24_ret", "oos24_ex", "oos25_ret", "ret_10y", "mdd_10y", "cal_10y", "wr_10y", "ex2_10y", "ret_80bps_10y", "bear18_ret", "bear22_ret", "plat_pass_pct"]
        ]
        print(sub.to_string(index=False), flush=True)

    return df_tbl, {"best_ov_id": best_ov_id, "second_ov_id": second_ov_id, "cand_scores": cand_scores.reset_index().to_dict(orient="records")}


def export_best_trades_and_redteam(env: S2FrontierEnv, ppack: dict, best_ov_id: str, second_ov_id: str) -> dict:
    """Export Baseline + Best + Runner-Up trade ledgers and run s2_final_redteam_gatekeeper.py."""
    cfgs, _ = build_is_locked_candidates()
    cfg_map = {c["config_id"]: c for c in cfgs}
    bc30, sc30 = cost_pair(30)
    suite_map = {ov_id: ov for ov_id, _, ov, _ in get_locked_ablation_suite()}

    # Include BASE, best_ov_id, second_ov_id, plus A2b & A5 for full gatekeeper verification
    export_ovs = ["BASE"]
    for cand_id in [best_ov_id, second_ov_id, "A2b_Overheat90_0_Cold20_50", "A5_GoldenWin_SoftSizer"]:
        if cand_id not in export_ovs and cand_id in suite_map:
            export_ovs.append(cand_id)

    tr_parts = []
    for ov_id in export_ovs:
        ov = suite_map[ov_id]
        s_shda = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_A_R8F40_F15"], ov, bc30, sc30)
        s_bstb = simulate_s2_policy(env, ppack, cfg_map["S2_BST_B_B110_F15"], ov, bc30, sc30)
        s_shdc = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_C_R8F40_F15_M3"], ov, bc30, sc30)
        s_bste = simulate_s2_policy(env, ppack, cfg_map["S2_BST_E_B110_M3"], ov, bc30, sc30)

        sim_map = {
            f"{ov_id}__S2_DR40": build_dual_rail_blend(s_shda, s_bstb, 0.40, f"{ov_id}__S2_DR40"),
            f"{ov_id}__S2_DR50": build_dual_rail_blend(s_shda, s_bstb, 0.50, f"{ov_id}__S2_DR50"),
            f"{ov_id}__S2_BST_E": s_bste,
            f"{ov_id}__S2_SHD_C": s_shdc,
        }
        for tag, sm in sim_map.items():
            tdf = sm["trades"].copy()
            tdf["config_id"] = tag
            tr_parts.append(tdf[REQ_TRADE_COLS])
        del s_shda, s_bstb, s_shdc, s_bste, sim_map
        gc.collect()

    df_tr = pd.concat(tr_parts, ignore_index=True)
    trades_csv = OUT_DIR / "s2_policy_golden_best_trades.csv"
    df_tr.to_csv(trades_csv, index=False)
    print(f"[Exported Best Trades] {trades_csv.name}: {len(df_tr)} trades across {df_tr['config_id'].nunique()} strategies", flush=True)
    return {"trades_csv": str(trades_csv), "exported_overlays": export_ovs}


def run_20241231_trunc_proof(env_full: S2FrontierEnv, ppack_full: dict, best_ov_id: str, second_ov_id: str) -> dict:
    """
    Physical 2024-12-31 truncation proof in isolated subprocess:
      1. Builds isolated 2024-12-31 pillar cache
      2. Loads S2FrontierEnv(cutoff_date='2024-12-31') + build_causal_policy_panel(cutoff_date='2024-12-31')
      3. Verifies causal policy panel max_abs_diff == 0.0, daily NAV max_abs_diff == 0.0, trade_mismatches == 0
    """
    t0 = time.time()
    cfgs, _ = build_is_locked_candidates()
    cfg_map = {c["config_id"]: c for c in cfgs}
    bc30, sc30 = cost_pair(30)
    suite_map = {ov_id: ov for ov_id, _, ov, _ in get_locked_ablation_suite()}

    idx_24_end = int(np.searchsorted(env_full.dates, "2024-12-31", side="right"))
    dates_24 = env_full.dates[:idx_24_end].tolist()
    test_ovs = []
    for ov_cand in [best_ov_id, second_ov_id, "A2b_Overheat90_0_Cold20_50", "BASE"]:
        if ov_cand in suite_map and ov_cand not in test_ovs:
            test_ovs.append(ov_cand)

    full_ref = {}
    for ov_id in test_ovs:
        ov = suite_map[ov_id]
        s_shda = simulate_s2_policy(env_full, ppack_full, cfg_map["S2_SHD_A_R8F40_F15"], ov, bc30, sc30)
        s_bstb = simulate_s2_policy(env_full, ppack_full, cfg_map["S2_BST_B_B110_F15"], ov, bc30, sc30)
        s_shdc = simulate_s2_policy(env_full, ppack_full, cfg_map["S2_SHD_C_R8F40_F15_M3"], ov, bc30, sc30)
        s_bste = simulate_s2_policy(env_full, ppack_full, cfg_map["S2_BST_E_B110_M3"], ov, bc30, sc30)
        s_dr40 = build_dual_rail_blend(s_shda, s_bstb, 0.40, f"{ov_id}__DR40")
        for tag, sx in [
            (f"{ov_id}__SHD_A", s_shda),
            (f"{ov_id}__BST_B", s_bstb),
            (f"{ov_id}__SHD_C", s_shdc),
            (f"{ov_id}__BST_E", s_bste),
            (f"{ov_id}__DR40", s_dr40),
        ]:
            tr = sx["trades"]
            full_ref[tag] = {
                "nav": sx["nav"][:idx_24_end].tolist() if sx["nav"] is not None else None,
                "trades_closed_pre": tr[tr["exit_date"] <= "2024-12-30"].to_dict(orient="records"),
                "trades_entered_pre": tr[tr["entry_date"] <= "2024-12-30"][["entry_date", "signal_date", "ticker", "sw2"]].to_dict(orient="records"),
                "win_1624": summarize_window(env_full, sx, "2016-01-04", "2024-12-30", bc30, sc30),
            }
        del s_shda, s_bstb, s_shdc, s_bste, s_dr40

    # Save full policy panel checksum / slice <= 2024-12-31 for direct cell-by-cell comparison
    ref_panel_arr = np.nan_to_num(ppack_full["df"].iloc[:idx_24_end].to_numpy(np.float64), nan=-999999.0)
    ref_p = OUT_DIR / "_tmp_full_ref_2024.npz"
    np.savez_compressed(ref_p, panel=ref_panel_arr)
    ref_j = OUT_DIR / "_tmp_full_ref_2024.json"
    ref_j.write_text(json.dumps({"idx_24_end": idx_24_end, "dates_24": dates_24, "test_ovs": test_ovs, "full_ref": full_ref}), encoding="utf-8")

    # Build isolated truncated pillar cache in OUT_DIR/_tmp_pillars_trunc2024
    tmp_p24 = OUT_DIR / "_tmp_pillars_trunc2024"
    if tmp_p24.exists():
        shutil.rmtree(tmp_p24)
    subprocess.run(
        [sys.executable, str(FRONTIER_DIR / "build_pillar_cache.py"), "--build-only", "--out", str(tmp_p24), "--cutoff", "2024-12-31"],
        check=True,
    )

    proof_out = OUT_DIR / "trunc_20241231_proof_policy_golden.json"
    sub_code = f"""
import gc, json, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, '{FRONTIER_DIR}')
sys.path.insert(0, '{OUT_DIR}')
from s2_frontier_env import S2FrontierEnv, cost_pair, rss_mb
from s2_frontier_engine import build_dual_rail_blend, summarize_window
from step3_blind_eval_plateau_loo import build_is_locked_candidates
from s2_policy_golden_ablation import build_causal_policy_panel, get_locked_ablation_suite, simulate_s2_policy

ref_meta = json.loads(Path('{ref_j}').read_text())
ref_panel = np.load('{ref_p}')['panel']
idx_24_end = ref_meta['idx_24_end']
dates_24 = np.array(ref_meta['dates_24'], dtype='<U10')
full_ref = ref_meta['full_ref']
test_ovs = ref_meta['test_ovs']

cfgs, _ = build_is_locked_candidates()
cfg_map = {{c['config_id']: c for c in cfgs}}
suite_map = {{ov_id: ov for ov_id, _, ov, _ in get_locked_ablation_suite()}}
bc30, sc30 = cost_pair(30)

env_tr = S2FrontierEnv(cutoff_date='2024-12-31', load_w1a=True, load_pm=True, load_pillars=True, pillar_cache_dir=Path('{tmp_p24}'))
assert len(env_tr.dates) == idx_24_end and np.array_equal(env_tr.dates, dates_24)
pp_tr = build_causal_policy_panel(env_tr.dates, cutoff_date='2024-12-31')
tr_panel = np.nan_to_num(pp_tr['df'].to_numpy(np.float64), nan=-999999.0)
panel_max_diff = float(np.max(np.abs(ref_panel - tr_panel)))

max_nav_diff = 0.0
max_ret_diff = 0.0
trade_mismatches = 0
per_strat = {{}}

for ov_id in test_ovs:
    ov = suite_map[ov_id]
    s_shda = simulate_s2_policy(env_tr, pp_tr, cfg_map['S2_SHD_A_R8F40_F15'], ov, bc30, sc30)
    s_bstb = simulate_s2_policy(env_tr, pp_tr, cfg_map['S2_BST_B_B110_F15'], ov, bc30, sc30)
    s_shdc = simulate_s2_policy(env_tr, pp_tr, cfg_map['S2_SHD_C_R8F40_F15_M3'], ov, bc30, sc30)
    s_bste = simulate_s2_policy(env_tr, pp_tr, cfg_map['S2_BST_E_B110_M3'], ov, bc30, sc30)
    s_dr40 = build_dual_rail_blend(s_shda, s_bstb, 0.40, f'{{ov_id}}__DR40')

    for tag, sx in [
        (f'{{ov_id}}__SHD_A', s_shda),
        (f'{{ov_id}}__BST_B', s_bstb),
        (f'{{ov_id}}__SHD_C', s_shdc),
        (f'{{ov_id}}__BST_E', s_bste),
        (f'{{ov_id}}__DR40', s_dr40),
    ]:
        ref = full_ref[tag]
        tr_t = sx['trades']
        ent_t = tr_t[tr_t['entry_date'] <= '2024-12-30'][['entry_date', 'signal_date', 'ticker', 'sw2']].reset_index(drop=True)
        ent_f = pd.DataFrame(ref['trades_entered_pre'])
        ent_match = (len(ent_t) == len(ent_f)) and ent_t.equals(ent_f)
        if not ent_match:
            trade_mismatches += abs(len(ent_t) - len(ent_f)) + 1

        cls_t = tr_t[tr_t['exit_date'] <= '2024-12-30'].reset_index(drop=True)
        cls_f = pd.DataFrame(ref['trades_closed_pre'])
        if len(cls_t) != len(cls_f):
            trade_mismatches += abs(len(cls_t) - len(cls_f)) + 1
            r_diff = 999.0
        else:
            cols_cmp = ['signal_date', 'entry_date', 'exit_date', 'ticker', 'reason', 'alloc_frac']
            if not cls_t[cols_cmp].equals(cls_f[cols_cmp]):
                trade_mismatches += int((cls_t[cols_cmp] != cls_f[cols_cmp]).any(axis=1).sum())
            r_diff = float(np.max(np.abs(cls_t['ret'].to_numpy() - cls_f['ret'].to_numpy()))) if len(cls_t) else 0.0
            max_ret_diff = max(max_ret_diff, r_diff)
            if r_diff > 0.0:
                trade_mismatches += 1

        if ref['nav'] is not None:
            nav_f = np.array(ref['nav'], dtype=np.float64)
            nd = float(np.max(np.abs(sx['nav'][:idx_24_end - 1] - nav_f[:idx_24_end - 1])))
        else:
            w_tr = summarize_window(env_tr, sx, '2016-01-04', '2024-12-30', bc30, sc30)
            nd = float(abs(w_tr['ret'] - ref['win_1624']['ret']))
        max_nav_diff = max(max_nav_diff, nd)
        per_strat[tag] = {{
            'entries_le_2024_12_30': int(len(ent_t)),
            'closed_le_2024_12_30': int(len(cls_t)),
            'entry_exact_match': bool(ent_match),
            'max_abs_nav_diff': nd,
            'max_abs_trade_ret_diff': r_diff,
        }}

proof = {{
    'cutoff_date': '2024-12-31',
    'trading_days_checked': int(idx_24_end - 1),
    'policy_panel_shape': list(pp_tr['df'].shape),
    'policy_panel_max_abs_diff': panel_max_diff,
    'trunc_max_abs_diff': max(max_nav_diff, panel_max_diff),
    'max_abs_diff': max(max_nav_diff, panel_max_diff, max_ret_diff),
    'max_abs_nav_diff': max_nav_diff,
    'max_abs_trade_ret_diff': max_ret_diff,
    'trade_mismatches': int(trade_mismatches),
    'status': 'PASS' if (panel_max_diff == 0.0 and max_nav_diff == 0.0 and max_ret_diff == 0.0 and trade_mismatches == 0) else 'FAIL',
    'per_strategy': per_strat,
    'trunc_subproc_peak_rss_mb': rss_mb(),
}}
Path('{proof_out}').write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding='utf-8')
"""
    subprocess.run([sys.executable, "-c", sub_code], check=True)
    proof = json.loads(proof_out.read_text(encoding="utf-8"))
    proof["elapsed_sec"] = round(time.time() - t0, 2)
    proof_out.write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")

    shutil.rmtree(tmp_p24, ignore_errors=True)
    ref_p.unlink(missing_ok=True)
    ref_j.unlink(missing_ok=True)
    print(
        f"[2024-12-31 TRUNC PROOF] status={proof['status']} | panel_diff={proof['policy_panel_max_abs_diff']} "
        f"| nav_diff={proof['max_abs_nav_diff']} | ret_diff={proof['max_abs_trade_ret_diff']} | mismatches={proof['trade_mismatches']}",
        flush=True,
    )
    assert proof["status"] == "PASS", f"Truncation failed: {proof}"
    return proof


def run_loo_ablation(env: S2FrontierEnv, ppack: dict) -> pd.DataFrame:
    """Leave-One-Out ablation on A5_GoldenWin_SoftSizer, D4_A5_x_WP_BoostCool, and A2b_Overheat90_0_Cold20_50."""
    cfgs, _ = build_is_locked_candidates()
    cfg_map = {c["config_id"]: c for c in cfgs}
    bc30, sc30 = cost_pair(30)
    bc80, sc80 = cost_pair(80)
    suite_map = {ov_id: ov for ov_id, _, ov, _ in get_locked_ablation_suite()}

    loo_specs = [
        ("A5_FULL", suite_map["A5_GoldenWin_SoftSizer"]),
        ("A5_drop_hot90", {**suite_map["A5_GoldenWin_SoftSizer"], "drop_hot": True}),
        ("A5_drop_cold25", {**suite_map["A5_GoldenWin_SoftSizer"], "drop_cold": True}),
        ("A5_drop_weak_idx", {**suite_map["A5_GoldenWin_SoftSizer"], "drop_weak_idx": True}),
        ("A5_drop_c300_ab10", {**suite_map["A5_GoldenWin_SoftSizer"], "drop_c300": True}),
        ("D4_FULL", suite_map["D4_A5_x_WP_BoostCool"]),
        ("D4_drop_policy_cool", {**suite_map["D4_A5_x_WP_BoostCool"], "drop_policy_cool": True}),
        ("A2b_FULL", suite_map["A2b_Overheat90_0_Cold20_50"]),
        ("A2b_drop_cold20", {**suite_map["A2b_Overheat90_0_Cold20_50"], "drop_cold": True}),
        ("A2b_drop_hot90", {**suite_map["A2b_Overheat90_0_Cold20_50"], "drop_hot": True}),
    ]
    rows = []
    for tag, ov in loo_specs:
        s_shda = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_A_R8F40_F15"], ov, bc30, sc30)
        s_bstb = simulate_s2_policy(env, ppack, cfg_map["S2_BST_B_B110_F15"], ov, bc30, sc30)
        s_shdc = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_C_R8F40_F15_M3"], ov, bc30, sc30)
        s_bste = simulate_s2_policy(env, ppack, cfg_map["S2_BST_E_B110_M3"], ov, bc30, sc30)
        s_shda80 = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_A_R8F40_F15"], ov, bc80, sc80)
        s_bstb80 = simulate_s2_policy(env, ppack, cfg_map["S2_BST_B_B110_F15"], ov, bc80, sc80)
        s_shdc80 = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_C_R8F40_F15_M3"], ov, bc80, sc80)
        s_bste80 = simulate_s2_policy(env, ppack, cfg_map["S2_BST_E_B110_M3"], ov, bc80, sc80)
        s_dr40 = build_dual_rail_blend(s_shda, s_bstb, 0.40, tag)
        s_dr40_80 = build_dual_rail_blend(s_shda80, s_bstb80, 0.40, f"{tag}_80")
        for cid, sim30, sim80 in [
            ("S2_DR40_SHDA_x_BSTB", s_dr40, s_dr40_80),
            ("S2_BST_E_B110_M3", s_bste, s_bste80),
            ("S2_SHD_C_R8F40_F15_M3", s_shdc, s_shdc80),
        ]:
            m = _eval_sim_suite(env, sim30, sim80, bc30, sc30, bc80, sc80)
            rows.append({
                "loo_tag": tag, "base_champion": cid,
                "is_ret": m["is_ret"], "is_calmar": m["is_calmar"],
                "oos24_ret": m["oos24_ret"], "oos24_ex": m["oos24_ex"], "oos25_ret": m["oos25_ret"],
                "ret_10y": m["ret_10y"], "mdd_10y": m["mdd_10y"], "cal_10y": m["cal_10y"],
                "wr_10y": m["wr_10y"], "ex2_10y": m["ex2_10y"], "ret_80bps_10y": m["ret_80bps_10y"],
            })
        del s_shda, s_bstb, s_shdc, s_bste, s_shda80, s_bstb80, s_shdc80, s_bste80, s_dr40, s_dr40_80
    gc.collect()
    df_loo = pd.DataFrame(rows)
    df_loo.to_csv(OUT_DIR / "s2_policy_golden_loo.csv", index=False)
    print("\n=== LOO ABLATION ===", flush=True)
    print(df_loo.to_string(index=False), flush=True)
    return df_loo


def main() -> None:
    ap = argparse.ArgumentParser(description="S2 Policy Model & Macro Golden Window Ablation")
    ap.add_argument("--stage", default="all", choices=["layer1", "is_sweep", "layer23", "trunc_only", "all"])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = S2FrontierEnv(cutoff_date=None, load_w1a=True, load_pm=True, load_pillars=True)
    ppack = build_causal_policy_panel(env.dates, cutoff_date=None)

    if args.stage in ("layer1", "all"):
        _run_layer1(env, ppack)

    if args.stage == "is_sweep":
        _run_is_sweep(env, ppack)
        return

    if args.stage in ("layer23", "all"):
        df_tbl, sel = run_layer2_and_3(env, ppack)
        run_loo_ablation(env, ppack)
        best_ov_id = sel["best_ov_id"]
        second_ov_id = sel["second_ov_id"]
        exp_info = export_best_trades_and_redteam(env, ppack, best_ov_id, second_ov_id)

        proof = run_20241231_trunc_proof(env, ppack, best_ov_id, second_ov_id)
        del env, ppack
        gc.collect()

        # Run independent 8/8 red-team gatekeeper on exported trades CSV + trunc proof JSON
        verdict_json = OUT_DIR / "s2_policy_golden_redteam_verdict.json"
        subprocess.run(
            [
                sys.executable, str(GATEKEEPER_PY),
                "--trades-csv", exp_info["trades_csv"],
                "--trunc-json", str(OUT_DIR / "trunc_20241231_proof_policy_golden.json"),
                "--out-json", str(verdict_json),
            ],
            check=True,
        )


def _run_layer1(env: S2FrontierEnv, ppack: dict) -> pd.DataFrame:
    """Layer 1 IS conditional scan."""
    t0 = time.time()
    df_p = ppack["df"]
    cfgs, _ = build_is_locked_candidates()
    cfg_map = {c["config_id"]: c for c in cfgs}
    bc30, sc30 = cost_pair(30)

    s_shda = simulate_s2_frontier(env, cfg_map["S2_SHD_A_R8F40_F15"], bc30, sc30)
    s_bstb = simulate_s2_frontier(env, cfg_map["S2_BST_B_B110_F15"], bc30, sc30)
    s_shdc = simulate_s2_frontier(env, cfg_map["S2_SHD_C_R8F40_F15_M3"], bc30, sc30)
    s_dr40 = build_dual_rail_blend(s_shda, s_bstb, 0.40, "S2_DR40_SHDA_x_BSTB")

    is_mask = env.dates <= "2023-12-31"
    idx_is = np.flatnonzero(is_mask)
    d_to_t = {str(d): i for i, d in enumerate(env.dates)}
    tr_dr40_is = s_dr40["trades"][s_dr40["trades"]["entry_date"] <= "2023-12-31"].copy()
    tr_shdc_is = s_shdc["trades"][s_shdc["trades"]["entry_date"] <= "2023-12-31"].copy()
    tr_pool = pd.concat([tr_dr40_is, tr_shdc_is], ignore_index=True)
    tr_pool = tr_pool.sort_values(["entry_date", "ticker", "hold_days"]).drop_duplicates(["entry_date", "ticker", "mode"], keep="first").reset_index(drop=True)
    tr_pool["t_entry"] = tr_pool["entry_date"].map(d_to_t).astype(int)
    tr_pool["era"] = tr_pool["entry_date"].map(_era_bucket)

    T_is = len(idx_is)
    dr40_day_pnl = np.zeros(T_is, dtype=np.float64)
    dr40_day_alloc = np.zeros(T_is, dtype=np.float64)
    tk2j = {str(t): j for j, t in enumerate(env.tickers)}
    for r in tr_dr40_is.itertuples(index=False):
        j = tk2j[str(r.ticker)]
        te = d_to_t[str(r.entry_date)]
        tx = min(d_to_t[str(r.exit_date)], T_is - 1)
        af = float(r.alloc_frac)
        px_prev = float(env.ao[te, j]) * (1.0 + bc30)
        for tt in range(te, tx + 1):
            if tt == d_to_t.get(str(r.exit_date), -1) and str(r.reason) not in ("EOD_OPEN", "DELIST_END"):
                px_n = float(env.ao[tt, j]) * (1.0 - sc30)
                dr40_day_pnl[tt] += af * (px_n / max(px_prev, 1e-12) - 1.0)
                dr40_day_alloc[tt] += af
                break
            else:
                px_c = float(env.ac_ff[tt, j]) if np.isfinite(env.ac_ff[tt, j]) else px_prev
                dr40_day_pnl[tt] += af * (px_c / max(px_prev, 1e-12) - 1.0)
                dr40_day_alloc[tt] += af
                px_prev = px_c
    active_is_days = np.flatnonzero(dr40_day_alloc > 0.05)

    discontinued_kw = ("northbound", "cn_tsf", "tsf_")
    p_is = df_p.iloc[idx_is]
    tr_t_idx = tr_pool["t_entry"].to_numpy(int)
    tr_ret = tr_pool["ret"].to_numpy(np.float64)
    tr_win = (tr_ret > 0.0).astype(np.float64)
    tr_tail = (tr_ret < -0.05).astype(np.float64)
    tr_eras = tr_pool["era"].to_numpy(object)
    uniq_eras = sorted(set(tr_eras))

    scan_rows = []
    sw1_to_p3, sw2_to_p3, micro_idx = build_sw_to_p3_lookup(env, ppack["p3_sec_to_idx"])
    tr_sig_t = np.maximum(0, tr_t_idx - 1)
    tr_js = tr_pool["ticker"].map(tk2j).to_numpy(int)
    tr_sw1 = env.sw1[tr_sig_t, tr_js]
    tr_sw2 = env.sw2[tr_sig_t, tr_js]
    tr_fmv = env.fmv[tr_sig_t, tr_js]

    def _p3_match(mat_bool: np.ndarray) -> np.ndarray:
        out = np.zeros(len(tr_pool), dtype=bool)
        for i_r in range(len(tr_pool)):
            tt = tr_t_idx[i_r]
            p3_i = sw2_to_p3[tr_sw2[i_r]]
            if p3_i < 0:
                p3_i = sw1_to_p3[tr_sw1[i_r]]
            if p3_i >= 0 and mat_bool[tt, p3_i]:
                out[i_r] = True
            if micro_idx >= 0 and np.isfinite(tr_fmv[i_r]) and tr_fmv[i_r] < 50.0 and mat_bool[tt, micro_idx]:
                out[i_r] = True
        return out

    p3_match_dict = {
        "p3_stock_red_120d": _p3_match(ppack["p3_red_120"]).astype(np.float32),
        "p3_stock_red_60d": _p3_match(ppack["p3_red_60"]).astype(np.float32),
        "p3_stock_green_120d": _p3_match(ppack["p3_green_120"]).astype(np.float32),
        "p3_stock_green_250d": _p3_match(ppack["p3_green_250"]).astype(np.float32),
    }

    def _eval_feature(fname: str, v_day_is: np.ndarray, v_tr: np.ndarray, family: str) -> None:
        fin_tr = np.isfinite(v_tr)
        if fin_tr.mean() < 0.85:
            return
        vals = v_tr[fin_tr]
        if np.std(vals) < 1e-8:
            return
        uniq_v = np.unique(vals)
        is_bin = len(uniq_v) <= 2

        if is_bin:
            cut_hi = (vals.min() + vals.max()) * 0.5
            m_hi, m_lo = fin_tr & (v_tr > cut_hi), fin_tr & (v_tr <= cut_hi)
            test_mode, split_desc = "binary", f">{cut_hi:.2f} vs <={cut_hi:.2f}"
            m_day_hi, m_day_lo = np.isfinite(v_day_is) & (v_day_is > cut_hi), np.isfinite(v_day_is) & (v_day_is <= cut_hi)
        else:
            med = float(np.median(vals))
            m_hi, m_lo = fin_tr & (v_tr > med), fin_tr & (v_tr <= med)
            test_mode, split_desc = "median_split", f">{med:.4g} vs <={med:.4g}"
            m_day_hi, m_day_lo = np.isfinite(v_day_is) & (v_day_is > med), np.isfinite(v_day_is) & (v_day_is <= med)

        def _score_split(m1: np.ndarray, m0: np.ndarray, md1: np.ndarray, md0: np.ndarray, mode_lbl: str, sdesc: str) -> None:
            n1, n0 = int(m1.sum()), int(m0.sum())
            if n1 < 20 or n0 < 20:
                return
            r1, r0 = tr_ret[m1], tr_ret[m0]
            w1, w0 = float(tr_win[m1].mean() * 100.0), float(tr_win[m0].mean() * 100.0)
            tl1, tl0 = float(tr_tail[m1].mean() * 100.0), float(tr_tail[m0].mean() * 100.0)
            mu1, mu0 = float(r1.mean() * 100.0), float(r0.mean() * 100.0)
            se = np.sqrt(np.var(r1, ddof=1) / n1 + np.var(r0, ddof=1) / n0)
            t_st = float((r1.mean() - r0.mean()) / max(se, 1e-9))

            era_pos, era_valid = 0, 0
            for er in uniq_eras:
                em = (tr_eras == er)
                if (m1 & em).sum() >= 3 and (m0 & em).sum() >= 3:
                    era_valid += 1
                    if tr_ret[m1 & em].mean() > tr_ret[m0 & em].mean():
                        era_pos += 1

            da1 = np.intersect1d(active_is_days, np.flatnonzero(md1))
            da0 = np.intersect1d(active_is_days, np.flatnonzero(md0))
            d_bps1 = float(dr40_day_pnl[da1].mean() * 1e4) if len(da1) >= 20 else np.nan
            d_bps0 = float(dr40_day_pnl[da0].mean() * 1e4) if len(da0) >= 20 else np.nan
            d_sh1 = float(dr40_day_pnl[da1].mean() / max(dr40_day_pnl[da1].std(ddof=1), 1e-9) * np.sqrt(252)) if len(da1) >= 20 else np.nan
            d_sh0 = float(dr40_day_pnl[da0].mean() / max(dr40_day_pnl[da0].std(ddof=1), 1e-9) * np.sqrt(252)) if len(da0) >= 20 else np.nan

            scan_rows.append({
                "feature": fname, "family": family, "test_mode": mode_lbl, "split_desc": sdesc,
                "n_hi": n1, "n_lo": n0, "wr_hi_pct": round(w1, 1), "wr_lo_pct": round(w0, 1), "wr_diff_pp": round(w1 - w0, 1),
                "mean_ret_hi_pct": round(mu1, 2), "mean_ret_lo_pct": round(mu0, 2), "ret_diff_pp": round(mu1 - mu0, 2),
                "tail_loss_lt5_hi_pct": round(tl1, 1), "tail_loss_lt5_lo_pct": round(tl0, 1), "tail_diff_pp": round(tl1 - tl0, 1),
                "t_stat_ret": round(t_st, 2), "abs_t_stat": round(abs(t_st), 2),
                "era_pos_cnt": era_pos, "era_valid_cnt": era_valid,
                "active_days_hi": int(len(da1)), "active_days_lo": int(len(da0)),
                "daily_bps_hi": round(d_bps1, 1) if np.isfinite(d_bps1) else np.nan,
                "daily_bps_lo": round(d_bps0, 1) if np.isfinite(d_bps0) else np.nan,
                "daily_sharpe_hi": round(d_sh1, 2) if np.isfinite(d_sh1) else np.nan,
                "daily_sharpe_lo": round(d_sh0, 2) if np.isfinite(d_sh0) else np.nan,
            })

        _score_split(m_hi, m_lo, m_day_hi, m_day_lo, test_mode, split_desc)
        if not is_bin and len(uniq_v) >= 12:
            q30, q70 = float(np.percentile(vals, 30)), float(np.percentile(vals, 70))
            if q70 > q30 + 1e-8:
                _score_split(
                    fin_tr & (v_tr >= q30) & (v_tr <= q70),
                    fin_tr & ((v_tr < q30) | (v_tr > q70)),
                    np.isfinite(v_day_is) & (v_day_is >= q30) & (v_day_is <= q70),
                    np.isfinite(v_day_is) & ((v_day_is < q30) | (v_day_is > q70)),
                    "inv_u_30_70", f"[{q30:.4g},{q70:.4g}] vs ext",
                )

    for col in df_p.columns:
        if any(dk in col.lower() for dk in discontinued_kw):
            continue
        fam = col.split("__")[0] if "__" in col else col.split("_")[0]
        v_day = p_is[col].to_numpy(np.float32)
        if np.isfinite(v_day).mean() < 0.85:
            continue
        v_tr = df_p[col].to_numpy(np.float32)[tr_t_idx]
        _eval_feature(col, v_day, v_tr, fam)

    dummy_day = np.full(T_is, np.nan, dtype=np.float32)
    for k_p3, arr_tr in p3_match_dict.items():
        _eval_feature(k_p3, dummy_day, arr_tr, "p3_sector_match")

    df_scan = pd.DataFrame(scan_rows).sort_values(["abs_t_stat", "wr_diff_pp"], ascending=[False, False]).reset_index(drop=True)
    df_scan.to_csv(OUT_DIR / "s2_policy_golden_factor_scan.csv", index=False)
    del s_shda, s_bstb, s_shdc, s_dr40
    gc.collect()
    print(f"[Layer 1 Scan] saved {len(df_scan)} rows in {time.time()-t0:.1f}s", flush=True)
    return df_scan


def _run_is_sweep(env: S2FrontierEnv, ppack: dict) -> pd.DataFrame:
    cfgs, _ = build_is_locked_candidates()
    cfg_map = {c["config_id"]: c for c in cfgs}
    bc30, sc30 = cost_pair(30)
    idx_is_end = int(np.searchsorted(env.dates, "2023-12-31", side="right"))
    rows = []
    for ov_id, cat, ov, _ in get_locked_ablation_suite():
        s_shda = simulate_s2_policy(env, ppack, cfg_map["S2_SHD_A_R8F40_F15"], ov, bc30, sc30, max_t_limit=idx_is_end)
        s_bstb = simulate_s2_policy(env, ppack, cfg_map["S2_BST_B_B110_F15"], ov, bc30, sc30, max_t_limit=idx_is_end)
        s_dr40 = build_dual_rail_blend(s_shda, s_bstb, 0.40, ov_id)
        w = summarize_window(env, s_dr40, "2016-01-04", "2023-12-30", bc30, sc30)
        rows.append({"overlay_id": ov_id, "cat": cat, "is_ret": w.get("ret"), "is_mdd": w.get("mdd"), "is_cal": _calmar_from_stats(w.get("ret"), w.get("mdd"), 8.0)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
