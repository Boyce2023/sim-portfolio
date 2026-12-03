#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v3_scorecards.py — Prior R10 baseline + Locked Round 9 500+ Vector Orthogonal Scorecards
  - SC_V3_DEINF600 (Primary Locked Champion, thr>=78 + eco_v3_pass + E11_TP15_EXT8_NBL)
  - SC_V3_ELITE600 (Companion High-Selectivity V3.3+600 Multi-Factor, thr>=82 + zb20>0)
+ Monotonicity Evaluator + Ecological Regime Gates.
Zero yfinance (D12). Strictly PIT causal.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from e3v3_eval import EX924_HI, EX924_LO, calc_plr


SCORECARD_DEFS: dict[str, Any] = {
    "SC_V3_DEINF600": {
        "base": 36,
        "max_positive": 64,
        "ceiling": 100,
        "threshold": 78,
        "exit_rule": "E11_TP15_EXT8_NBL",
        "pillars": [
            "P1_ThemeRankThrust(-11..+16): th_ew_r1>=2.5%(+7)/1.5%(+4)/0.5%(+2)/<0(-7), sw2_r1>=2.5%(+3)/<-0.5%(-4), hot_streak>=3(+3)/2(+1), th_rk_r1>=0.88(+3) [replaces static accel]",
            "P2_DragonSwitch(0..+10): hr10<=20(+4)/<=30(+2), wave2(+3), drag_streak>=4(+3)",
            "P3_StagGeneWashout(-15..+13): r10_prev<-3%(+4)/<3%(+2)/>=10%(-6), ~ma_bull&pos60<=0.55(+4)/<=0.70(+2)|ma_bull(-6), dd120<-35%(+2), zt_cnt_60d>=1(+3), bias_ma60>=14%(-3)",
            "P4_EffAntiCrowd(-12..+9): ret_per_turn*clv>=0.012(+5)/0.006(+2), clv>=0.80(+4)/0.65(+2), upsh>=0.35(-5), turn>=11%|amt>=2.9e(-7)",
            "P5_CapValueInst(-11..+10): fmv<=30(+5)/<=55(+2)/>75(-5), newadd20|th_org_3d>=1.5e(+3), th_org_gt_cap(+2), pb>=5.5(-3), kpl_add20(-3)",
            "P6_MarketEco600(-12..+6): mkt_amt_5v20>=1.05(+2), mkt_ew_r1>=0.8%(+2), mkt_zt20_30>=8|yest_zt20_wr>=0.75(+2), zb20_rate<0.001(-3), bj_r20>=10%(-5), mkt_zb_rate>=35%(-4)",
        ],
        "tie_breaker": "0.01 * (0.70*cs_rk(small_fmv) + 0.15*cs_rk(d14_int_anti_crowd_x_acc_x_smallrfm) + 0.15*cs_rk(d9_ret_per_turn_x_clv))",
        "eco_lights": [
            "L1_ChiNext_Trend: chinext_vs_ma20 > -0.04 (exempt if csi1000_dd20 <= -0.11)",
            "L2_AntiPanic: mkt_dt_tot < 35",
            "L3_AntiBlowout: mkt_zb_rate < 0.45",
            "L4_RD049_RelayEco: d12_rd049_y_eco >= -0.45 (hb2_promo - duanban_damian - zb_rate_ma3)",
        ],
    },
    "SC_V3_ELITE600": {
        "base": 32,
        "max_positive": 68,
        "ceiling": 100,
        "threshold": 82,
        "exit_rule": "E11_TP15_EXT8_NBL",
        "pillars": [
            "P1_ThemeExcessRank(-12..+18): th_rk_r1>=0.88(+5)/0.75(+2), th_ex_mkt_1d>=1.5%(+3)/0.7%(+1), th_ew_r1>=2.5%(+3)/1.2%(+1), sw2_r1, hot_streak, th_20cm_share<=18%(+1)/(18-30% -1)",
            "P2_DragonSwitch(0..+10): hr10, wave2, streak>=4",
            "P3_SectorWashout600(-15..+15): r10_prev, ~ma_bull&pos60, dd120, zt_cnt_60d, sw2_dd120<=-18%(+2), bias_ma60>=14%(-3)",
            "P4_ThrustAntiNews(-16..+10): eff, clv, ret_minus_gap>=3.5%(+1)/<2%(-2), d13_fn_3d_cs>=0.70(-2), upsh, turn/amt",
            "P5_CapValueInst(-11..+10): fmv, newadd|org, org>cap, pb, kpl_add20",
            "P6_MarketEco600(-12..+6): amt_5v20, mkt_ew_r1, zt20_30|yest_wr, zb20_rate<0.001(-3), bj_r20, zb_rate",
        ],
        "tie_breaker": "0.01 * (0.70*cs_rk(small_fmv) + 0.15*cs_rk(d14_int_anti_crowd_x_acc_x_smallrfm) + 0.15*cs_rk(d9_ret_per_turn_x_clv))",
        "eco_lights": ["L1..L3 eco_r10_pass & d12_zb20_rate > 0.001"],
    },
}


def compute_sc_r10_prior(df: pd.DataFrame) -> pd.DataFrame:
    """Exact prior Round 10 SC_R10_20CM scorecard (for baseline parity)."""
    x = df.copy()
    p1 = (
        np.where(x["d1_th_ew_r1"] >= 0.025, 7, np.where(x["d1_th_ew_r1"] >= 0.015, 4, np.where(x["d1_th_ew_r1"] >= 0.005, 2, np.where(x["d1_th_ew_r1"] < 0.0, -7, 0))))
        + np.where(x["d1_sw2_r1"] >= 0.025, 3, np.where(x["d1_sw2_r1"] < -0.005, -4, 0))
        + np.where(x["d1_th_hot_streak"] >= 3, 3, np.where(x["d1_th_hot_streak"] >= 2, 1, 0))
        + np.where(x["d1_th_r1_accel"] >= 0.008, 3, 0)
    )
    p2 = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 4, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
    )
    p3 = (
        np.where(x["d3_r10_prev"] < -0.03, 4, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 4, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
        + np.where(x["d4_deep_drawdown_120"] > 0.5, 2, 0)
        + np.where(x["d3_zt_cnt_60d"] >= 1.0, 3, 0)
        + np.where(x["d3_bias_ma60"] >= 0.14, -3, 0)
    )
    p4 = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 5, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 2, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0), -7, 0)
    )
    p5 = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where((x["d5_any_newadd_20d"] > 0.5) | (x["d7_th_yz_org_3d"] >= 15000.0), 3, 0)
        + np.where(x["d7_th_org_gt_cap"] > 0.5, 2, 0)
        + np.where(x["d4_pb_mrq"] >= 5.5, -3, 0)
        + np.where(x["d5_kpl_add_20d"] > 0.5, -3, 0)
    )
    p6 = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 2, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 2, 0)
        + np.where((x["d8_mkt_zt_20_30"] >= 8) | (x["d8_yest_zt20_wr"] >= 0.75), 2, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
        + np.where(x["d8_mkt_zb_rate"] >= 0.35, -4, 0)
    )
    raw = np.clip(36 + p1 + p2 + p3 + p4 + p5 + p6, 0, 100).astype(int)
    tie = 0.001 * np.clip((90.0 - x["d4_fmv_yi"]) * 0.1, 0.0, 9.0)
    x["r10_sc_int"] = raw
    x["r10_score"] = raw.astype(float) + tie
    return x


def attach_eco_flags(df: pd.DataFrame, d: dict[str, Any]) -> pd.DataFrame:
    x = df.copy()
    ti = x["sig_ti"].to_numpy(dtype=int)
    c1k_s = pd.Series(d["csi1000_c"])
    c1k_dd20 = (c1k_s / c1k_s.rolling(20, min_periods=5).max() - 1.0).fillna(0.0).to_numpy()
    x["dt_today"] = d["mkt_dt_tot"][ti]
    x["zt20_today"] = d["zt_20_cnt"][ti]
    x["c1k_dd20"] = c1k_dd20[ti]
    x["eco_r10_pass"] = (
        ((x["d8_chinext_vs_ma20"] > -0.04) | (x["c1k_dd20"] <= -0.11))
        & (x["dt_today"] < 35)
        & (x["d8_mkt_zb_rate"] < 0.45)
    )
    x["eco_v3_pass"] = x["eco_r10_pass"] & (x["d12_rd049_y_eco"] >= -0.45)
    return x


def attach_within_day_tie(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal day-t cross-sectional quality tie-breaker inside tradable entry pool."""
    x = df.copy()
    if x.empty:
        x["tie_fmv_orth"] = 0.0
        return x
    rk_sm_fmv = x.groupby("buy_ti")["d4_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_acacc = x.groupby("buy_ti")["d14_int_anti_crowd_x_acc_x_smallrfm"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = x.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    x["tie_fmv_orth"] = 0.01 * (0.70 * rk_sm_fmv + 0.15 * rk_acacc + 0.15 * rk_eff)
    return x


def compute_sc_v3_deinf600(df: pd.DataFrame) -> pd.DataFrame:
    """Primary Locked Round 9 Champion: SC_V3_DEINF600 (base=36, zero static accel drift)."""
    x = attach_within_day_tie(df)
    p1 = (
        np.where(x["d1_th_ew_r1"] >= 0.025, 7, np.where(x["d1_th_ew_r1"] >= 0.015, 4, np.where(x["d1_th_ew_r1"] >= 0.005, 2, np.where(x["d1_th_ew_r1"] < 0.0, -7, 0))))
        + np.where(x["d1_sw2_r1"] >= 0.025, 3, np.where(x["d1_sw2_r1"] < -0.005, -4, 0))
        + np.where(x["d1_th_hot_streak"] >= 3, 3, np.where(x["d1_th_hot_streak"] >= 2, 1, 0))
        + np.where(x["d1_th_rk_r1"] >= 0.88, 3, 0)
    )
    p2 = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 4, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
    )
    p3 = (
        np.where(x["d3_r10_prev"] < -0.03, 4, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 4, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
        + np.where(x["d4_deep_drawdown_120"] > 0.5, 2, 0)
        + np.where(x["d3_zt_cnt_60d"] >= 1.0, 3, 0)
        + np.where(x["d3_bias_ma60"] >= 0.14, -3, 0)
    )
    p4 = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 5, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 2, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0), -7, 0)
    )
    p5 = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where((x["d5_any_newadd_20d"] > 0.5) | (x["d7_th_yz_org_3d"] >= 15000.0), 3, 0)
        + np.where(x["d7_th_org_gt_cap"] > 0.5, 2, 0)
        + np.where(x["d4_pb_mrq"] >= 5.5, -3, 0)
        + np.where(x["d5_kpl_add_20d"] > 0.5, -3, 0)
    )
    p6 = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 2, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 2, 0)
        + np.where((x["d8_mkt_zt_20_30"] >= 8) | (x["d8_yest_zt20_wr"] >= 0.75), 2, 0)
        + np.where(x["d12_zb20_rate"] < 0.001, -3, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
        + np.where(x["d8_mkt_zb_rate"] >= 0.35, -4, 0)
    )
    x["p1_theme_thrust"] = p1
    x["p2_dragon_switch"] = p2
    x["p3_stag_gene"] = p3
    x["p4_eff_anticrowd"] = p4
    x["p5_cap_val_inst"] = p5
    x["p6_mkt_eco"] = p6
    raw = np.clip(36 + p1 + p2 + p3 + p4 + p5 + p6, 0, 100).astype(int)
    x["sc_int"] = raw
    x["score"] = raw.astype(float) + x["tie_fmv_orth"]
    return x


def compute_sc_v3_elite600(df: pd.DataFrame) -> pd.DataFrame:
    """Companion High-Selectivity Multi-Factor Scorecard: SC_V3_ELITE600 (base=32, thr>=82)."""
    x = attach_within_day_tie(df) if "tie_fmv_orth" not in df.columns else df.copy()
    p1 = (
        np.where(x["d1_th_rk_r1"] >= 0.88, 5, np.where(x["d1_th_rk_r1"] >= 0.75, 2, np.where(x["d1_th_ew_r1"] < 0.0, -7, 0)))
        + np.where(x["d1_th_ex_mkt_1d"] >= 0.015, 3, np.where(x["d1_th_ex_mkt_1d"] >= 0.007, 1, 0))
        + np.where(x["d1_th_ew_r1"] >= 0.025, 3, np.where(x["d1_th_ew_r1"] >= 0.012, 1, 0))
        + np.where(x["d1_sw2_r1"] >= 0.025, 3, np.where(x["d1_sw2_r1"] < -0.005, -4, 0))
        + np.where(x["d1_th_hot_streak"] >= 3, 3, np.where(x["d1_th_hot_streak"] >= 2, 1, 0))
        + np.where(x["d1_th_20cm_share"] <= 0.18, 1, np.where((x["d1_th_20cm_share"] > 0.18) & (x["d1_th_20cm_share"] < 0.30), -1, 0))
    )
    p2 = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 4, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
    )
    p3 = (
        np.where(x["d3_r10_prev"] < -0.03, 4, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 4, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
        + np.where(x["d4_deep_drawdown_120"] > 0.5, 2, 0)
        + np.where(x["d3_zt_cnt_60d"] >= 1.0, 3, 0)
        + np.where(x["d11_sw2_dd120"] <= -0.18, 2, 0)
        + np.where(x["d3_bias_ma60"] >= 0.14, -3, 0)
    )
    p4 = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 5, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 2, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d10_ret_minus_gap"] >= 0.035, 1, np.where(x["d10_ret_minus_gap"] < 0.020, -2, 0))
        + np.where(x["d13_fn_3d_cs"] >= 0.70, -2, 0)
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0), -7, 0)
    )
    p5 = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where((x["d5_any_newadd_20d"] > 0.5) | (x["d7_th_yz_org_3d"] >= 15000.0), 3, 0)
        + np.where(x["d7_th_org_gt_cap"] > 0.5, 2, 0)
        + np.where(x["d4_pb_mrq"] >= 5.5, -3, 0)
        + np.where(x["d5_kpl_add_20d"] > 0.5, -3, 0)
    )
    p6 = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 2, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 2, 0)
        + np.where((x["d8_mkt_zt_20_30"] >= 8) | (x["d8_yest_zt20_wr"] >= 0.75), 2, 0)
        + np.where(x["d12_zb20_rate"] < 0.001, -3, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
        + np.where(x["d8_mkt_zb_rate"] >= 0.35, -4, 0)
    )
    raw = np.clip(32 + p1 + p2 + p3 + p4 + p5 + p6, 0, 100).astype(int)
    x["elite_sc_int"] = raw
    x["elite_score"] = raw.astype(float) + x["tie_fmv_orth"]
    return x


def eval_monotonicity_3split(
    df: pd.DataFrame, score_col: str, ret_col: str, bps: int = 50,
    include_vault: bool = False,
) -> dict[str, Any]:
    bins = (("<50", -999.0, 50.0), ("50-60", 50.0, 60.0), ("60-70", 60.0, 70.0), ("70-80", 70.0, 80.0), ("80-90", 80.0, 90.0), (">=90", 90.0, 999.0))
    cost = bps / 10000.0
    work = df[np.isfinite(df[ret_col]) & np.isfinite(df[score_col])].copy()
    work["net"] = (1.0 + work[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0

    def _slice(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0, "spearman_rho": None, "bins": []}
        b_rows = []
        for lbl, lo, hi in bins:
            g = sub[(sub[score_col] >= lo) & (sub[score_col] < hi)]
            if g.empty:
                b_rows.append({"bin": lbl, "n": 0})
                continue
            raw_n = g["net"].to_numpy(float)
            ew = g.groupby("buy_ti")["net"].mean().to_numpy(float)
            b_rows.append({
                "bin": lbl, "n": int(len(g)), "ew_days": int(len(ew)),
                "net_mean_pct": round(float(raw_n.mean() * 100.0), 2),
                "net_med_pct": round(float(np.median(raw_n) * 100.0), 2),
                "ew_net_mean_pct": round(float(ew.mean() * 100.0), 2),
                "wr_pct": round(float((raw_n > 0).mean() * 100.0), 1),
                "plr": calc_plr(raw_n),
            })
        rho, pv = stats.spearmanr(sub[score_col].to_numpy(float), sub["net"].to_numpy(float))
        return {"n": int(len(sub)), "spearman_rho": round(float(rho), 4), "spearman_p": round(float(pv), 6), "bins": b_rows}

    out = {
        "bps": bps,
        "IS_20_23": _slice(work[(work["buy_date"] >= "2020-08-24") & (work["buy_date"] <= "2023-12-31")]),
        "VAL_24_25H1": _slice(work[(work["buy_date"] >= "2024-01-01") & (work["buy_date"] <= "2025-06-30") & (~((work["buy_date"] >= EX924_LO) & (work["buy_date"] <= EX924_HI)))]),
    }
    if include_vault:
        out["VAULT_25H2_26"] = _slice(work[(work["buy_date"] >= "2025-07-01") & (work["buy_date"] <= "2026-12-01")])
        out["OOS_ALL_24_26"] = _slice(work[(work["buy_date"] >= "2024-01-01") & (work["buy_date"] <= "2026-12-01") & (~((work["buy_date"] >= EX924_LO) & (work["buy_date"] <= EX924_HI)))])
    return out
