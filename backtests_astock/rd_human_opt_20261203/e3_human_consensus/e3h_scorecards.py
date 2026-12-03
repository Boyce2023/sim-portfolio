#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3h_scorecards.py — Human-Consensus Locked Scorecards for E3 20cm Catchup & Catalyst Engine.
Strictly IS + VAL locked BEFORE VAULT unboxing.
Zero pseudo-signals (zero xueqiu_guba, zero d10_kpl_elo_5d). Zero yfinance (D12).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600
from e3h_name_consensus import enrich_name_consensus


SCORECARD_DEFS: dict[str, Any] = {
    "SC_H_ELITE": {
        "role": "Primary High-Purity 20cm Sniper (and Sniper+ >=84 read-only tier)",
        "base_model": "SC_V3_ELITE600 (base=32, 6 orthogonal pillars)",
        "human_consensus_adjustments": [
            "Real float turnover exhaustion veto (-8): d10_real_turn_pct >= 25.0 (post-lockup true float churn kills continuation)",
            "LHB one-day surf / scattergun Lhasa trap veto (-6): n4_lhb_oneday_surf_trap == 1",
            "30d regulatory warning / poison pill risk veto (-5): n4_reg_notice_30d_cnt >= 1",
        ],
        "within_day_tie_breaker": "tie_h1 = 0.01 * (0.40*cs_rk(small_fmv) + 0.30*cs_rk(d3_clv) + 0.15*cs_rk(d9_ret_per_turn_x_clv) + 0.15*cs_rk(d14_int_anti_crowd_x_acc_x_smallrfm))",
        "entry_gate": "eco_r10_pass & (d12_zb20_rate > 0.001) & (he_int >= 82)",
        "sniper_plus_tier": "he_int >= 84 (read-only high-purity slice)",
        "exit_rule": "X16_TP30_T16_60 (TP30, trailing stop armed at >=+16% peak close keeping 60%, EXT8, ZT uncapped up to 13d, SL_CLOSE -8%)",
        "threshold": 82,
    },
    "SC_H_MAIN": {
        "role": "Wide Mainline Companion (Human-Adjusted De-Inflated Champion)",
        "base_model": "SC_V3_DEINF600 (base=36, 6 orthogonal pillars)",
        "human_consensus_adjustments": [
            "Real float turnover exhaustion veto (-8): d10_real_turn_pct >= 25.0",
            "LHB one-day surf / Lhasa trap veto (-6): n4_lhb_oneday_surf_trap == 1",
            "30d regulatory warning / poison pill veto (-5): n4_reg_notice_30d_cnt >= 1",
            "301 subnew & >=50 RMB high-price exclusion (-4 score penalty + explicit clean_main gate: ~301 & price<50 & notrap)",
        ],
        "within_day_tie_breaker": "tie_h1 (40% small float MV + 30% CLV + 15% turn efficiency + 15% anti-crowd accel)",
        "entry_gate": "eco_v3_pass & (hm_int >= 78) & clean_main",
        "exit_rule": "X3_TP30_EXT8_NBL (TP30, EXT8 if cum>=0%, ZT uncapped up to 13d, SL_CLOSE -8%)",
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


def compute_sc_h_main(df: pd.DataFrame) -> pd.DataFrame:
    x = df if "sc_int" in df.columns else compute_sc_v3_deinf600(df)
    x = attach_human_tie_h1(x) if "tie_h1" not in x.columns else x.copy()
    veto_pen = (
        np.where(x["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(x["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(x["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
    )
    board_price_pen = (
        np.where(x["d4_close_raw"] >= 50.0, -4, 0)
        + np.where(x["n1_is_chinext_301"] > 0.5, -4, 0)
    )
    x["hm_int"] = np.clip(x["sc_int"] + veto_pen + board_price_pen, 0, 100).astype(int)
    x["hm_score"] = x["hm_int"].astype(float) + x["tie_h1"]
    x["clean_notrap"] = (
        (x["d10_real_turn_pct"] < 25.0)
        & (x["n4_lhb_oneday_surf_trap"] < 0.5)
        & (x["n4_reg_notice_30d_cnt"] == 0)
    )
    x["clean_main"] = x["clean_notrap"] & (x["d4_close_raw"] < 50.0) & (x["n1_is_chinext_301"] < 0.5)
    return x


def compute_sc_h_elite(df: pd.DataFrame) -> pd.DataFrame:
    x = df if "elite_sc_int" in df.columns else compute_sc_v3_elite600(df)
    x = attach_human_tie_h1(x) if "tie_h1" not in x.columns else x.copy()
    veto_pen = (
        np.where(x["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(x["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(x["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
    )
    x["he_int"] = np.clip(x["elite_sc_int"] + veto_pen, 0, 100).astype(int)
    x["he_score"] = x["he_int"].astype(float) + x["tie_h1"]
    if "clean_notrap" not in x.columns:
        x["clean_notrap"] = (
            (x["d10_real_turn_pct"] < 25.0)
            & (x["n4_lhb_oneday_surf_trap"] < 0.5)
            & (x["n4_reg_notice_30d_cnt"] == 0)
        )
    return x


def attach_e3h_all(df: pd.DataFrame, d: dict[str, Any], nc_ctx: dict[str, Any]) -> pd.DataFrame:
    x = attach_eco_flags(df, d)
    x = compute_sc_v3_deinf600(x)
    x = compute_sc_v3_elite600(x)
    x, _ = enrich_name_consensus(x, d, nc_ctx)
    x = compute_sc_h_main(x)
    x = compute_sc_h_elite(x)
    return x
