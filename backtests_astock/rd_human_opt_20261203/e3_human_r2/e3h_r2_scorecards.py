#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3h_r2_scorecards.py — Round 2 Human-Consensus Sniper Scorecard (SC_H_ELITE_R2).
Strictly locked inside IS + VAL before Round 2 VAULT evaluation:
  - Universe liquidity floor: cand_amt_wan >= 6000.0 (rejects <6000w illiquid zombie signals)
  - 6-pillar V3_ELITE600 symmetric core (base=32)
  - Hard human-consensus trap deductions: real_turn>=25% (-8), oneday_surf_trap (-6), reg_notice_30d>=1 (-5)
  - Gentle Round 2 identity penalties: close_raw >= 50 RMB (-2), ChiNext 301 subnew (-2)
  - Within-day tie-breaker tie_h1: 0.40*small_fmv + 0.30*CLV + 0.15*turn_eff + 0.15*anti_crowd_acc_rfm
  - Primary Exit: X16_TP30_T16_60_EXT2 (ext_min_cum=0.02, tp=0.30, trail_arm=0.16, trail_keep=0.60)
Zero yfinance (D12). Zero pseudo-signals (zero guba, zero kpl_elo_5d).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600
from e3h_name_consensus import enrich_name_consensus


SCORECARD_DEFS_R2: dict[str, Any] = {
    "SC_H_ELITE_R2": {
        "role": "Round 2 Primary High-Purity 20cm Sniper (>=6000w liquidity + gentle 301/price>=50 penalties + EXT2 runner exit)",
        "base_model": "SC_V3_ELITE600 (base=32, 6 orthogonal pillars)",
        "liquidity_floor": "cand_amt_wan >= 6000.0 (eliminates 3000w-5999w zombie first-movers)",
        "human_consensus_adjustments": [
            "Real float turnover exhaustion veto (-8): d10_real_turn_pct >= 25.0",
            "LHB one-day surf / Lhasa trap veto (-6): n4_lhb_oneday_surf_trap == 1",
            "30d regulatory warning / poison pill veto (-5): n4_reg_notice_30d_cnt >= 1",
            "High-price >=50 RMB penalty (-2): d4_close_raw >= 50.0 (allows >=84 ultra-elite, cuts 82-83 high-price)",
            "ChiNext 301 registration-era subnew penalty (-2): n1_is_chinext_301 == 1",
        ],
        "within_day_tie_breaker": "tie_h1 = 0.01 * (0.40*cs_rk(small_fmv) + 0.30*cs_rk(d3_clv) + 0.15*cs_rk(d9_ret_per_turn_x_clv) + 0.15*cs_rk(d14_int_anti_crowd_x_acc_x_smallrfm))",
        "entry_gate": "(cand_amt_wan >= 6000.0) & eco_r10_pass & (d12_zb20_rate > 0.001) & (he_r2_int >= 82)",
        "exit_rule": "X16_TP30_T16_60_EXT2 (TP30, trail_arm=0.16 keep=0.60, ext_min_cum=0.02, EXT8, ZT uncapped up to 13d, SL_CLOSE -8%)",
        "threshold": 82,
    },
    "SC_H_ELITE_R1": {
        "role": "Round 1 Sniper Baseline (amt>=3000w, X16_TP30_T16_60, zero -2/-2 high-price/301 penalty)",
        "threshold": 82,
    },
    "SC_H_MAIN_R1": {
        "role": "Wide Mainline Companion (amt>=3000w, X3_TP30_EXT8_NBL)",
        "threshold": 78,
    },
}


def attach_human_tie_h1(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    if x.empty:
        x["tie_h1"] = 0.0
        return x
    rk_fmv = x.groupby("buy_ti")["d4_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_clv = x.groupby("buy_ti")["d3_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = x.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_ac = x.groupby("buy_ti")["d14_int_anti_crowd_x_acc_x_smallrfm"].rank(pct=True, ascending=True).fillna(0.5)
    x["tie_h1"] = 0.01 * (0.40 * rk_fmv + 0.30 * rk_clv + 0.15 * rk_eff + 0.15 * rk_ac)
    return x


def compute_sc_h_r2_all(df: pd.DataFrame, d: dict[str, Any], nc_ctx: dict[str, Any]) -> pd.DataFrame:
    x = attach_eco_flags(df, d)
    x = compute_sc_v3_deinf600(x)
    x = compute_sc_v3_elite600(x)
    x, _ = enrich_name_consensus(x, d, nc_ctx)
    x = attach_human_tie_h1(x)

    veto_pen = (
        np.where(x["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(x["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(x["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
    )
    r2_soft_pen = (
        np.where(x["d4_close_raw"] >= 50.0, -2, 0)
        + np.where(x["n1_is_chinext_301"] > 0.5, -2, 0)
    )
    x["he_int"] = np.clip(x["elite_sc_int"] + veto_pen, 0, 100).astype(int)
    x["he_score"] = x["he_int"].astype(float) + x["tie_h1"]
    x["he_r2_int"] = np.clip(x["he_int"] + r2_soft_pen, 0, 100).astype(int)
    x["he_r2_score"] = x["he_r2_int"].astype(float) + x["tie_h1"]

    bp_main = np.where(x["d4_close_raw"] >= 50.0, -4, 0) + np.where(x["n1_is_chinext_301"] > 0.5, -4, 0)
    x["hm_int"] = np.clip(x["sc_int"] + veto_pen + bp_main, 0, 100).astype(int)
    x["hm_score"] = x["hm_int"].astype(float) + x["tie_h1"]
    x["clean_notrap"] = (
        (x["d10_real_turn_pct"] < 25.0)
        & (x["n4_lhb_oneday_surf_trap"] < 0.5)
        & (x["n4_reg_notice_30d_cnt"] == 0)
    )
    x["clean_main"] = x["clean_notrap"] & (x["d4_close_raw"] < 50.0) & (x["n1_is_chinext_301"] < 0.5)
    return x
