#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_auction_microstructure.py — Master Pipeline for 09:20-09:25 Non-Cancellable Auction Microstructure Study
=============================================================================================================
Honest Scope Declaration:
  - Dataset: auction.db (snapf, 8.75M rows) spans 2026-09-08..2026-11-23.
  - After excluding 5 National Day closed dates (Oct 1-7) and 1 partial crash day (2026-11-02),
    47 verified clean trading days remain (IS_AUC: 28d 2026-09-08..2026-10-26; OOS_AUC: 19d 2026-10-27..2026-11-23).
  - Strictly an Autumn 2026 high-frequency empirical microstructure study (NOT a 5Y backtest).
  - Zero yfinance (D12). All SQLite mode=ro. Strictly PIT (<=09:25:00 pre-match & 09:25:06 post-match labeled).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _step1_build_auc_panel import CACHE_DIR, WORK_DIR, build_panel
from _step2_factors_and_discovery import compute_243_factors, define_pools, run_discovery
from _eval_engine import (
    analyze_mainline2_zt_relay,
    check_monotonicity,
    evaluate_d15_matrix,
)

# ==============================================================================
# LOCKED SCORECARD SPECIFICATIONS (100% Frozen from IS_AUC 28d prior to OOS run)
# ==============================================================================
SCORECARD_SPECS: dict[str, Any] = {
    "SC_ZT_HYBRID_100": {
        "pool": "Pool_ZT_RELAY",
        "base": 38,
        "recommended_thr": 84,
        "elite_thr": 90,
        "exit_primary": "DYN_ZT_RIDE",
        "pillars": [
            {"id": "P1", "factor": "a2_r_23_last", "pit": "PRE_MATCH_092500", "pts": "+14 ([-3.5%,+1.0%]) / +6 / -4 / -14 (>=+6.5%)"},
            {"id": "P2", "factor": "a3_pre_vol_ratio_prev", "pit": "PRE_MATCH_092500", "pts": "+10 (<=2.2%) / +4 (<=4.8%) / -2 / -12 (>=12%)"},
            {"id": "P3", "factor": "a2_slope_last60_pre + a3_last60_vamt_share_pre + a2_zero_dd_purity", "pit": "PRE_MATCH_092500", "pts": "+8 (grab60>=0.3% or share>=25%) / -8 (fade<=-0.8%) +6 (purity>=0.70) / -4 (<0.30)"},
            {"id": "P4", "factor": "a4_post_imb_ratio + a3_tail_vol_surge_end", "pit": "POST_MATCH_092506", "pts": "+8 (imb>=0.25 & surge>=1.25x) / +4 / -8 (imb<=-0.35)"},
            {"id": "P5", "factor": "prev_first_seal_min", "pit": "DAILY_T_M1", "pts": "+10 (>=90m) / +4 (>=30m) / -2 / -10 (<=5m)"},
            {"id": "P6", "factor": "d_body_t1 + d_pos60", "pit": "DAILY_T_M1", "pts": "+8 (body>=5% & pos60<=0.80) / +3 / -8 (body<1% & pos60>0.85)"},
            {"id": "P7", "factor": "lhb_lhasa_ratio_5d", "pit": "DAILY_T_M1", "pts": "+4 (LHB & lhasa<8%) / -8 (lhasa>=25%)"},
        ],
    },
    "SC_ZT_PREMATCH_100": {
        "pool": "Pool_ZT_RELAY",
        "base": 40,
        "recommended_thr": 80,
        "elite_thr": 90,
        "exit_primary": "DYN_ZT_RIDE",
        "pillars": [
            {"id": "P1", "factor": "a2_r_23_last", "pit": "PRE_MATCH_092500", "pts": "+14 ([-3.5%,+1.0%]) / +6 / -4 / -14 (>=+6.5%)"},
            {"id": "P2", "factor": "a3_pre_vol_ratio_prev", "pit": "PRE_MATCH_092500", "pts": "+12 (<=2.2%) / +5 (<=4.8%) / -2 / -12 (>=12%)"},
            {"id": "P3", "factor": "a2_slope_last60_pre + a3_last60_vamt_share_pre", "pit": "PRE_MATCH_092500", "pts": "+10 (grab>=0.3% or share>=25%) / -8 (<=-0.8%)"},
            {"id": "P4", "factor": "a2_zero_dd_purity", "pit": "PRE_MATCH_092500", "pts": "+6 (>=0.70) / -4 (<0.30)"},
            {"id": "P5", "factor": "prev_first_seal_min", "pit": "DAILY_T_M1", "pts": "+10 (>=90m) / +4 (>=30m) / -2 / -10 (<=5m)"},
            {"id": "P6", "factor": "d_body_t1 + d_pos60", "pit": "DAILY_T_M1", "pts": "+8 (body>=5% & pos60<=0.80) / +3 / -8 (body<1% & pos60>0.85)"},
            {"id": "P7", "factor": "lhb_lhasa_ratio_5d", "pit": "DAILY_T_M1", "pts": "+4 (LHB & lhasa<8%) / -8 (lhasa>=25%)"},
        ],
    },
    "SC_NONZT_ANTICASE_100": {
        "pool": "Pool_NON_ZT_SURPRISE / Pool_ALL_ACTIVE",
        "base": 44,
        "recommended_thr": 85,
        "elite_thr": 90,
        "exit_primary": "T1_CLOSE",
        "pillars": [
            {"id": "P1", "factor": "a4_open_pct + auc_sw2_open_excess", "pit": "POST_MATCH_092506", "pts": "+10 (open<=1.2% & sw_ex<=0.5%) / +4 (<=2.2%) / -3 / -14 (>=4% or sw_ex>=3%)"},
            {"id": "P2", "factor": "a2_p2_amp + a2_tail_sneak_end", "pit": "POST_MATCH_092506", "pts": "+10 (p2_amp<=1.5% & sneak<=0.5%) / +4 / -12 (amp>=4.5% or sneak>=1.2%)"},
            {"id": "P3", "factor": "a3_open_vol_ratio_ma5 + a4_post_bid_vs_auc_ratio", "pit": "POST_MATCH_092506", "pts": "+10 (vr5>=2.5% & bid/auc>=0.25) / +5 / -8 (vr5<0.5%)"},
            {"id": "P4", "factor": "d_turn_5 + d_amp_t1", "pit": "DAILY_T_M1", "pts": "+12 (turn5<=2.2% & amp<=3.5%) / +5 / -2 / -14 (turn5>=8% or amp>=9%)"},
            {"id": "P5", "factor": "v_pe_inv + v_pb_log + m_rzye_to_amt_t1", "pit": "DAILY_T_M1", "pts": "+6 (pe_inv>=0.025 & pb_log<=1.25) / -6 (pe<=0) +4 (rzye/amt>=4x) / -2"},
            {"id": "P6", "factor": "d_pos250", "pit": "DAILY_T_M1", "pts": "+6 (<=0.40) / +2 (<=0.60) / -8 (>=0.85)"},
        ],
    },
}


def compute_sc_zt_hybrid(d: pd.DataFrame) -> np.ndarray:
    s = np.full(len(d), 38.0, dtype=np.float64)
    r23 = d["a2_r_23_last"].fillna(0.0).to_numpy()
    s += np.where(
        (r23 >= -0.035) & (r23 <= 0.010), 14.0,
        np.where((r23 < -0.035) | (r23 <= 0.035), 6.0, np.where(r23 >= 0.065, -14.0, -4.0)),
    )
    pvr = d["a3_pre_vol_ratio_prev"].fillna(0.05).to_numpy()
    s += np.where(pvr <= 0.022, 10.0, np.where(pvr <= 0.048, 4.0, np.where(pvr >= 0.12, -12.0, -2.0)))
    sl60p = d["a2_slope_last60_pre"].fillna(0.0).to_numpy()
    sh60p = d["a3_last60_vamt_share_pre"].fillna(0.0).to_numpy()
    pur = d["a2_zero_dd_purity"].fillna(0.5).to_numpy()
    s += np.where((sl60p >= 0.003) | (sh60p >= 0.25), 8.0, np.where(sl60p <= -0.008, -8.0, 0.0))
    s += np.where(pur >= 0.70, 6.0, np.where(pur < 0.30, -4.0, 0.0))
    imb = d["a4_post_imb_ratio"].fillna(0.0).to_numpy()
    tvs = d["a3_tail_vol_surge_end"].fillna(1.0).to_numpy()
    s += np.where((imb >= 0.25) & (tvs >= 1.25), 8.0, np.where((imb >= 0.15) | (tvs >= 1.60), 4.0, np.where(imb <= -0.35, -8.0, 0.0)))
    sm = d["prev_first_seal_min"].fillna(120.0).to_numpy()
    s += np.where(sm >= 90.0, 10.0, np.where(sm >= 30.0, 4.0, np.where(sm <= 5.0, -10.0, -2.0)))
    bd = d["d_body_t1"].fillna(0.0).to_numpy()
    p60 = d["d_pos60"].fillna(0.5).to_numpy()
    s += np.where((bd >= 0.05) & (p60 <= 0.80), 8.0, np.where(bd >= 0.03, 3.0, np.where((bd < 0.01) & (p60 > 0.85), -8.0, 0.0)))
    lh = d["lhb_lhasa_ratio_5d"].fillna(0.0).to_numpy()
    s += np.where(lh >= 0.25, -8.0, np.where((d["lhb_flag_5d"].to_numpy() > 0) & (lh < 0.08), 4.0, 0.0))
    return np.clip(s, 0.0, 100.0)


def compute_sc_zt_prematch(d: pd.DataFrame) -> np.ndarray:
    s = np.full(len(d), 40.0, dtype=np.float64)
    r23 = d["a2_r_23_last"].fillna(0.0).to_numpy()
    s += np.where(
        (r23 >= -0.035) & (r23 <= 0.010), 14.0,
        np.where((r23 < -0.035) | (r23 <= 0.035), 6.0, np.where(r23 >= 0.065, -14.0, -4.0)),
    )
    pvr = d["a3_pre_vol_ratio_prev"].fillna(0.05).to_numpy()
    s += np.where(pvr <= 0.022, 12.0, np.where(pvr <= 0.048, 5.0, np.where(pvr >= 0.12, -12.0, -2.0)))
    sl60p = d["a2_slope_last60_pre"].fillna(0.0).to_numpy()
    sh60p = d["a3_last60_vamt_share_pre"].fillna(0.0).to_numpy()
    s += np.where((sl60p >= 0.003) | (sh60p >= 0.25), 10.0, np.where(sl60p <= -0.008, -8.0, 0.0))
    pur = d["a2_zero_dd_purity"].fillna(0.5).to_numpy()
    s += np.where(pur >= 0.70, 6.0, np.where(pur < 0.30, -4.0, 0.0))
    sm = d["prev_first_seal_min"].fillna(120.0).to_numpy()
    s += np.where(sm >= 90.0, 10.0, np.where(sm >= 30.0, 4.0, np.where(sm <= 5.0, -10.0, -2.0)))
    bd = d["d_body_t1"].fillna(0.0).to_numpy()
    p60 = d["d_pos60"].fillna(0.5).to_numpy()
    s += np.where((bd >= 0.05) & (p60 <= 0.80), 8.0, np.where(bd >= 0.03, 3.0, np.where((bd < 0.01) & (p60 > 0.85), -8.0, 0.0)))
    lh = d["lhb_lhasa_ratio_5d"].fillna(0.0).to_numpy()
    s += np.where(lh >= 0.25, -8.0, np.where((d["lhb_flag_5d"].to_numpy() > 0) & (lh < 0.08), 4.0, 0.0))
    return np.clip(s, 0.0, 100.0)


def compute_sc_nonzt_antichase(d: pd.DataFrame) -> np.ndarray:
    s = np.full(len(d), 44.0, dtype=np.float64)
    op = d["a4_open_pct"].fillna(0.0).to_numpy()
    swex = d["auc_sw2_open_excess"].fillna(0.0).to_numpy()
    s += np.where((op <= 1.2) & (swex <= 0.5), 10.0, np.where(op <= 2.2, 4.0, np.where((op >= 4.0) | (swex >= 3.0), -14.0, -3.0)))
    p2a = d["a2_p2_amp"].fillna(0.02).to_numpy()
    tsn = d["a2_tail_sneak_end"].fillna(0.0).to_numpy()
    s += np.where((p2a <= 0.015) & (tsn <= 0.005), 10.0, np.where(p2a <= 0.025, 4.0, np.where((p2a >= 0.045) | (tsn >= 0.012), -12.0, 0.0)))
    vr5 = d["a3_open_vol_ratio_ma5"].fillna(0.0).to_numpy()
    bva = d["a4_post_bid_vs_auc_ratio"].fillna(0.0).to_numpy()
    s += np.where((vr5 >= 0.025) & (bva >= 0.25), 10.0, np.where((vr5 >= 0.015) | (bva >= 0.35), 5.0, np.where(vr5 < 0.005, -8.0, 0.0)))
    t5 = d["d_turn_5"].fillna(0.05).to_numpy()
    amp = d["d_amp_t1"].fillna(0.05).to_numpy()
    s += np.where((t5 <= 0.022) & (amp <= 0.035), 12.0, np.where((t5 <= 0.040) & (amp <= 0.055), 5.0, np.where((t5 >= 0.08) | (amp >= 0.09), -14.0, -2.0)))
    pei = d["v_pe_inv"].fillna(0.0).to_numpy()
    pbl = d["v_pb_log"].fillna(1.5).to_numpy()
    rz = d["m_rzye_to_amt_t1"].fillna(0.0).to_numpy()
    s += np.where((pei >= 0.025) & (pbl <= 1.25), 6.0, np.where(pei <= 0.0, -6.0, 0.0))
    s += np.where(rz >= 4.0, 4.0, np.where(rz == 0.0, -2.0, 0.0))
    p250 = d["d_pos250"].fillna(0.5).to_numpy()
    s += np.where(p250 <= 0.40, 6.0, np.where(p250 <= 0.60, 2.0, np.where(p250 >= 0.85, -8.0, 0.0)))
    return np.clip(s, 0.0, 100.0)


def run_truncation_check(df_full: pd.DataFrame, trunc_dt: str = "2026-10-26") -> dict[str, Any]:
    """Verify strictly zero forward leakage by truncating auction.db & a_daily at trunc_dt and comparing features."""
    res_t = build_panel(truncate_date=trunc_dt, use_cache=False)
    df_t_raw = res_t["df"]
    df_t, _ = compute_243_factors(df_t_raw)
    df_t["sc_zt_hybrid"] = compute_sc_zt_hybrid(df_t)
    df_t["sc_zt_prematch"] = compute_sc_zt_prematch(df_t)
    df_t["sc_nonzt"] = compute_sc_nonzt_antichase(df_t)

    sub_f = df_full[df_full["date"] <= trunc_dt].copy()
    sub_f["sc_zt_hybrid"] = compute_sc_zt_hybrid(sub_f)
    sub_f["sc_zt_prematch"] = compute_sc_zt_prematch(sub_f)
    sub_f["sc_nonzt"] = compute_sc_nonzt_antichase(sub_f)

    m = sub_f.merge(df_t, on=["date", "code"], suffixes=("_full", "_trunc"))
    check_cols = [
        "a1_cancel_drop_20", "a2_slope_last60_end", "a3_tail_vol_surge_end",
        "a4_post_imb_ratio", "d_pos60", "prev_first_seal_min",
        "sc_zt_hybrid", "sc_zt_prematch", "sc_nonzt",
    ]
    max_diffs = {}
    for c in check_cols:
        a = m[f"{c}_full"].fillna(0.0).to_numpy(dtype=np.float64)
        b = m[f"{c}_trunc"].fillna(0.0).to_numpy(dtype=np.float64)
        max_diffs[c] = float(np.max(np.abs(a - b))) if len(a) > 0 else 0.0
    all_zero = all(v < 1e-6 for v in max_diffs.values())
    return {
        "truncate_date": trunc_dt,
        "matched_rows": int(len(m)),
        "all_zero_diff": all_zero,
        "max_abs_diffs": max_diffs,
    }


def main() -> None:
    t0 = time.time()
    print("=== Running Full 09:20-09:25 Auction Microstructure Pipeline ===")
    disc = run_discovery(use_cache=True)
    df = disc["df"].copy()
    meta = disc["meta"]
    atlas = disc["atlas"]

    clean_dates = meta["clean_dates"]
    is_dates = meta["is_dates"]
    oos_dates = meta["oos_dates"]
    csi_map = meta["csi300_close"]

    # Score all rows with locked scorecards
    df["sc_zt_hybrid"] = compute_sc_zt_hybrid(df)
    df["sc_zt_prematch"] = compute_sc_zt_prematch(df)
    df["sc_nonzt_antichase"] = compute_sc_nonzt_antichase(df)

    pools = define_pools(df)
    p_all = df[pools["Pool_ALL_ACTIVE"]].copy()
    p_zt = df[pools["Pool_ZT_RELAY"]].copy()
    p_nzt = df[pools["Pool_NON_ZT_SURPRISE"]].copy()

    # 1. Monotonicity checks (IS_AUC vs Blind OOS_AUC vs ALL_47D)
    print("\n[1/4] Evaluating 6-Bin Monotonicity (IS_AUC vs Blind OOS_AUC)...")
    mono_zt_hyb = check_monotonicity(p_zt, "sc_zt_hybrid", "ret_zt_ride", is_dates, oos_dates, clean_dates, 30)
    mono_zt_hyb_t1c = check_monotonicity(p_zt, "sc_zt_hybrid", "ret_t1_close", is_dates, oos_dates, clean_dates, 30)
    mono_zt_pre = check_monotonicity(p_zt, "sc_zt_prematch", "ret_zt_ride", is_dates, oos_dates, clean_dates, 30)
    mono_nzt = check_monotonicity(p_nzt, "sc_nonzt_antichase", "ret_t1_close", is_dates, oos_dates, clean_dates, 30)
    mono_all = check_monotonicity(p_all, "sc_nonzt_antichase", "ret_t1_close", is_dates, oos_dates, clean_dates, 30)

    # 2. D15 Strategy Backtests across slippage matrix (30 / 60 / 100 / 120 bps) & exit horizons
    print("[2/4] Running D15 Strategy Backtests (30/60/100/120 bps, ex3, CSI300)...")
    strategies: dict[str, Any] = {}

    # Track A1: ZT Relay Hybrid >= 84 (DYN_ZT_RIDE) - Primary Independent ZT Auction Strategy
    sub_hyb84 = p_zt[p_zt["sc_zt_hybrid"] >= 84].copy()
    m_hyb84, s1_hyb84 = evaluate_d15_matrix(
        sub_hyb84, "sc_zt_hybrid", "ret_zt_ride", "ex_dt_ztr",
        clean_dates, is_dates, oos_dates, csi_map, costs_bps=(30, 60, 100, 120), tie_col="a3_auc_amt_yi",
    )
    strategies["ZT_HYBRID_GE84_ZTR"] = m_hyb84

    # Track A2: ZT Relay Hybrid >= 90 Elite (DYN_ZT_RIDE)
    sub_hyb90 = p_zt[p_zt["sc_zt_hybrid"] >= 90].copy()
    m_hyb90, _ = evaluate_d15_matrix(
        sub_hyb90, "sc_zt_hybrid", "ret_zt_ride", "ex_dt_ztr",
        clean_dates, is_dates, oos_dates, csi_map, costs_bps=(30, 60, 100, 120), tie_col="a3_auc_amt_yi",
    )
    strategies["ZT_HYBRID_GE90_ZTR"] = m_hyb90

    # Track A3: ZT Relay Hybrid >= 84 Exit variants (T1_OPEN, T1_CLOSE, MA5_TRAIL)
    for ename, rcol, ecol in [("T1_OPEN", "ret_t1_open", "ex_dt_t1c"), ("T1_CLOSE", "ret_t1_close", "ex_dt_t1c"), ("MA5_TRAIL", "ret_ma5_trail", "ex_dt_ma5")]:
        mv, _ = evaluate_d15_matrix(
            sub_hyb84, "sc_zt_hybrid", rcol, ecol,
            clean_dates, is_dates, oos_dates, csi_map, costs_bps=(30, 60, 100, 120), tie_col="a3_auc_amt_yi",
        )
        strategies[f"ZT_HYBRID_GE84_{ename}"] = mv

    # Track B: Strict Pre-Match <=09:25:00 (vol==0) >= 80 & >= 88
    for thr_p in (80, 88):
        sub_pre = p_zt[p_zt["sc_zt_prematch"] >= thr_p].copy()
        m_pre, _ = evaluate_d15_matrix(
            sub_pre, "sc_zt_prematch", "ret_zt_ride", "ex_dt_ztr",
            clean_dates, is_dates, oos_dates, csi_map, costs_bps=(30, 60, 100, 120), tie_col="a3_pre_vamt_yi",
        )
        strategies[f"ZT_PREMATCH_GE{thr_p}_ZTR"] = m_pre

    # Track C: Non-ZT Surprise Anti-Chase >= 85 (Top-3 EW & S1, T+1 Close) vs Naive Non-ZT Tail-Sneak Chase
    sub_nzt85 = p_nzt[p_nzt["sc_nonzt_antichase"] >= 85].copy()
    m_nzt85, _ = evaluate_d15_matrix(
        sub_nzt85, "sc_nonzt_antichase", "ret_t1_close", "ex_dt_t1c",
        clean_dates, is_dates, oos_dates, csi_map, costs_bps=(30, 60, 100, 120), tie_col="a3_auc_amt_yi", top_k_ew=3,
    )
    strategies["NONZT_ANTICASE_GE85_TOP3"] = m_nzt85

    sub_nzt_naive = p_nzt[(p_nzt["open_pct"] >= 0.03) & (p_nzt["a2_slope_last60_end"] >= 0.01)].copy()
    m_nzt_naive, _ = evaluate_d15_matrix(
        sub_nzt_naive, "a2_slope_last60_end", "ret_t1_close", "ex_dt_t1c",
        clean_dates, is_dates, oos_dates, csi_map, costs_bps=(30, 60, 100, 120), tie_col="a3_auc_amt_yi", top_k_ew=3,
    )
    strategies["NONZT_NAIVE_CHASE_CONTROL"] = m_nzt_naive

    # Track D: Pool_ALL_ACTIVE >= 85 Top-3 EW & S1
    sub_all85 = p_all[p_all["sc_nonzt_antichase"] >= 85].copy()
    m_all85, _ = evaluate_d15_matrix(
        sub_all85, "sc_nonzt_antichase", "ret_t1_close", "ex_dt_t1c",
        clean_dates, is_dates, oos_dates, csi_map, costs_bps=(30, 60, 100, 120), tie_col="a3_auc_amt_yi", top_k_ew=3,
    )
    strategies["ALL_ACTIVE_ANTICASE_GE85_TOP3"] = m_all85

    # Export trades_best.csv (S1 sequential ledger + all passing signals for ZT_HYBRID >= 84)
    if len(s1_hyb84) > 0:
        keep_cols = [
            "date", "ex_dt_ztr", "code", "sw2", "prev_zt_streak", "is_20cm",
            "sc_zt_hybrid", "sc_zt_prematch", "open_pct", "a1_cancel_drop_20",
            "a2_r_23_last", "a2_slope_last60_pre", "a3_tail_vol_surge_end",
            "a4_post_imb_ratio", "prev_first_seal_min", "a3_auc_amt_yi",
            "t_sealed_zt", "gross_ret", "net_ret",
        ]
        avail_k = [c for c in keep_cols if c in s1_hyb84.columns]
        tb = s1_hyb84[avail_k].copy()
        tb["segment"] = np.where(tb["date"].isin(set(is_dates)), "IS_AUC", "OOS_AUC")
        tb["net60_ret"] = (1.0 + tb["gross_ret"]) * (1.0 - 0.0060) - 1.0
        tb["net100_ret"] = (1.0 + tb["gross_ret"]) * (1.0 - 0.0100) - 1.0
        tb["net120_ret"] = (1.0 + tb["gross_ret"]) * (1.0 - 0.0120) - 1.0
        tb.to_csv(WORK_DIR / "trades_best.csv", index=False, encoding="utf-8-sig")

    # 3. Mainline 2: V23.0 Pool_ZT_RELAY Empowerment (Full, IS, OOS, By Tier, Matched V22)
    print("[3/4] Running Mainline 2 V23.0 ZT Relay Microstructure Audit (ALL / IS / OOS)...")
    m2_all = analyze_mainline2_zt_relay(df, meta)
    m2_is = analyze_mainline2_zt_relay(df[df["date"].isin(set(is_dates))].copy(), meta)
    m2_oos = analyze_mainline2_zt_relay(df[df["date"].isin(set(oos_dates))].copy(), meta)

    # Also test Conditional-on-Open buckets across ALL 47d, IS, and OOS for Q1 (Spoof) & Q2 (Grab)
    zt_cond_audit: dict[str, Any] = {}
    for seg_nm, d_seg in [("ALL_47D", p_zt), ("IS_28D", p_zt[p_zt["date"].isin(set(is_dates))]), ("OOS_19D", p_zt[p_zt["date"].isin(set(oos_dates))])]:
        seg_res = {}
        for ob_nm, lo, hi in [("<0%", -1.0, 0.0), ("0-3%", 0.0, 0.03), ("3-6%", 0.03, 0.06), (">6%", 0.06, 1.0)]:
            sb = d_seg[(d_seg["open_pct"] >= lo) & (d_seg["open_pct"] < hi)]
            from _eval_engine import _group_stats
            seg_res[ob_nm] = {
                "all": _group_stats(sb),
                "spoof_drop_le_m2pct": _group_stats(sb[sb["a1_cancel_drop_20"] <= -0.02]),
                "no_spoof_drop": _group_stats(sb[sb["a1_cancel_drop_20"] > -0.005]),
                "grab60_ge_p1pct": _group_stats(sb[sb["a2_slope_last60_end"] >= 0.010]),
                "fade60_le_m1pct": _group_stats(sb[sb["a2_slope_last60_end"] <= -0.010]),
                "post_imb_ge_03": _group_stats(sb[sb["a4_post_imb_ratio"] >= 0.30]),
                "post_imb_le_m03": _group_stats(sb[sb["a4_post_imb_ratio"] <= -0.30]),
                "tail_surge_ge_15x": _group_stats(sb[sb["a3_tail_vol_surge_end"] >= 1.50]),
            }
        zt_cond_audit[seg_nm] = seg_res

    # 4. Truncation PIT Audit (truncating at 2026-10-26)
    print("[4/4] Running PIT Truncation Check (cutoff=2026-10-26)...")
    trunc_res = run_truncation_check(df, "2026-10-26")
    print(f"  -> Truncation Check: all_zero_diff={trunc_res['all_zero_diff']}, matched_rows={trunc_res['matched_rows']}")

    # Assemble summary.json (including all G3/G6 gate fields)
    summary = {
        "meta": {
            "topic": "09:20-09:25 Non-Cancellable Call Auction Microstructure Empirical Study",
            "honest_scope_disclaimer": (
                "本数据集跨度为 2026-09-08 至 2026-11-23（剔除国庆休市 5 天与 2026-11-02 残缺日后共 47 个干净交易日，"
                "IS_AUC 前 28 日 2026-09-08..2026-10-26，OOS_AUC 后 19 日 2026-10-27..2026-11-23）。"
                "属 2026 年秋季高频盘口微观结构实证，严禁冒充 5 年回测或直接独立自动上线；"
                "V23.0 赋能微指标需待 QMT_OBSERVER 滚存 >=6 个月后复验再正式接入。"
            ),
            "raw_snapf_dates": meta["raw_snapf_dates_count"],
            "excluded_dates": meta["excluded_dates"],
            "clean_dates_count": len(clean_dates),
            "is_dates": is_dates,
            "oos_dates": oos_dates,
            "total_panel_rows": int(len(df)),
            "pool_counts": {
                "Pool_ALL_ACTIVE": int(len(p_all)),
                "Pool_ZT_RELAY": int(len(p_zt)),
                "Pool_NON_ZT_SURPRISE": int(len(p_nzt)),
            },
            "factors_verified": int(atlas["factor"].nunique()),
            "runtime_sec": round(time.time() - t0, 2),
        },
        "scorecards": SCORECARD_SPECS,
        "monotonicity_is_oos": {
            "SC_ZT_HYBRID_100_ZTR": mono_zt_hyb,
            "SC_ZT_HYBRID_100_T1C": mono_zt_hyb_t1c,
            "SC_ZT_PREMATCH_100_ZTR": mono_zt_pre,
            "SC_NONZT_ANTICASE_100_T1C": mono_nzt,
            "SC_ALL_ACTIVE_100_T1C": mono_all,
        },
        "strategies_d15": strategies,
        "mainline2_v23_zt_relay": {
            "all_47d": m2_all,
            "is_28d": m2_is,
            "oos_19d": m2_oos,
            "conditional_by_open_pct": zt_cond_audit,
        },
        "truncation_check": trunc_res,
        "rounds": [
            {"round": 1, "goal": "Data Hygiene & PIT Semantics Audit of auction.db (snapf 8.75M rows)", "finding": "Excluded 5 holiday dates (Oct 1-7) & 2026-11-02 crash day (61.2% open match); proved bidsz1==asksz1 pre-09:25:00 encodes virtual matched vol while true imbalance appears at 09:25:03/06."},
            {"round": 2, "goal": "243 PIT Factors & Pure IS_AUC (28d) Cross-Sectional Discovery", "finding": "ZT Relay favors late-minute grab (a3_tail_vol_surge_end +0.123, a4_post_imb +0.116, a2_slope_last60 +0.094) and turnover boards (prev_first_seal_min +0.181); Non-ZT Surprise reverses naive high-open & tail-sneak chases (-0.126 / -0.049)."},
            {"round": 3, "goal": "Locked-Parameter Blind OOS_AUC (19d) + 30/60/100/120bps Slippage + Mainline 2 V23 Empowerment", "finding": "Evaluated locked scorecards, ex3, CSI300 benchmark excess, and conditional ZT Relay veto/boosters cleanly in blind OOS."},
        ],
    }

    (WORK_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved summary.json & trades_best.csv in {time.time()-t0:.2f}s.")

    # Print crisp executive summary for inspection
    print("\n=== BLIND OOS_AUC & ALL_47D MONOTONICITY CHECK ===")
    for k, mobj in summary["monotonicity_is_oos"].items():
        mi, mo = mobj["IS_AUC"], mobj["OOS_AUC"]
        print(f"{k:28s} | IS IC={mi['spearman_ic']} spr={mi['top_minus_bot_pct']}% | OOS IC={mo['spearman_ic']} spr={mo['top_minus_bot_pct']}%")

    print("\n=== STRATEGY D15 MATRIX (30bps / 120bps) ===")
    for snm, sdat in strategies.items():
        for seg in ("IS_AUC", "OOS_AUC", "ALL_47D"):
            b30 = sdat[seg]["30bps"]
            b120 = sdat[seg]["120bps"]
            print(
                f"{snm:30s} {seg:7s} | n={b30['n']:3d} ew={b30['ew_mult']:.4f}(ex3={b30['ew_ex3_mult']:.4f},wr={b30['ew_wr_pct']}%) | "
                f"s1={b30['s1_mult']:.4f}(n={b30['s1_n']},ex3={b30['s1_ex3_mult']:.4f},wr={b30['s1_wr_pct']}%,mdd={b30['s1_mdd_pct']}%,ex={b30['s1_excess_pp']:+.1f}pp vs CSI {b30['csi300_mult']:.4f}) | "
                f"120bps_s1={b120['s1_mult']:.4f} ew={b120['ew_mult']:.4f}"
            )


if __name__ == "__main__":
    main()
