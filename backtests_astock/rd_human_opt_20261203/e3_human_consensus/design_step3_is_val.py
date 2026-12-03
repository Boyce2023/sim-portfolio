#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 3 Design & Experiments (STRICTLY IS + VAL ONLY — ZERO VAULT PEEKING!):
Tests:
1. SC_H_MAIN (Human-Consensus Mainline) + upgraded multi-factor tie-breaker vs SC_V3_DEINF600
2. SC_H_ELITE (Human-Consensus High-Purity Sniper) vs SC_V3_ELITE600
3. 20cm Asymmetric Runner Exit Trees (TP25 / TP30 / Trailing65-70 / EXT8-10) vs TP15
4. Dual-Engine Resonance (Hot Catchup + Earnings Preannounce / Flash Catalyst)
All tuned and locked STRICTLY on IS (2020-08-24..2023-12-31) + VAL (2024-01-01..2025-06-30 ex924).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SRC_E3))
sys.path.insert(0, str(OUT_DIR))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = CACHE_DIR

from e3v3_eval import EX924_HI, EX924_LO, SPLIT_IS, SPLIT_VAL, eval_kslot_mtm, eval_split_d15  # noqa: E402
from e3v3_exits import EXIT_CONFIGS, simulate_exit_vec  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus  # noqa: E402

# Add candidate 20cm asymmetric runner exits
CAND_EXITS: dict[str, dict[str, Any]] = {
    "E11_TP15_EXT8_NBL": EXIT_CONFIGS["E11_TP15_EXT8_NBL"],
    "E14_TP15_H5": EXIT_CONFIGS["E14_TP15_H5"],
    "X1_TP20_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.20, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "X2_TP25_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "X3_TP30_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "X4_TP30_TR65_EXT8": dict(
        base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
        tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X11_TP25_TR65_EXT8": dict(
        base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X12_TP28_TR65_EXT9": dict(
        base_h=5, ext_h=9, ext_min_cum=0.01, zt_cap_h=14,
        tp_intra=0.28, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X13_TP25_TR60_H5_NBL": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=11,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_dyn", sell_zb=False, extend_zt=True,
    ),
    "X14_TP25_TR65_EXT8_SL7": dict(
        base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.07, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
}
EXIT_CONFIGS.update(CAND_EXITS)


def base_entry_mask(df: pd.DataFrame, min_amt: float = 3000.0) -> pd.Series:
    return (
        (df["cand_amt_wan"] >= min_amt)
        & (df["float_mv_yi"] <= 90.0)
        & (df["ret1_sig"].between(0.03, 0.18))
        & (df["r5_prev"] <= 0.20)
        & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2))
        & (df["eco_r10_pass"])
    )


def compute_human_scorecards(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly PIT, Human-Consensus Scorecards built purely from IS+VAL verified logic:
    1) SC_H_MAIN: Fixed 20cm catchup mainline (fixes zt_cnt_60d polarity, removes kpl_add dilution,
       adds 20cm sweet-share, low-price/real-turn/one-day-trap/301-subnew adjustments + upgraded tie-breaker)
    2) SC_H_ELITE: High-Purity Sniper combining Double-Washout + Mainline-Thrust + Smart-Money-vs-Lhasa
       + Clean-Dormancy + Low-Price/Light-Chip + Earnings/Flash Hard-Catalyst Resonance.
    """
    x = df.copy()
    # Upgraded Human-Consensus Tie-Breaker (strictly within-day cross-sectional ranks):
    # Human picks: higher closing conviction (clv & eff) + lower 180d chase position + light real float mv (not blind smallest trash!) + smart-money edge
    rk_clv = x.groupby("buy_ti")["d3_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = x.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_lowpos = x.groupby("buy_ti")["d11_pos180"].rank(pct=True, ascending=False).fillna(0.5)
    rk_sm_rfm = x.groupby("buy_ti")["d10_real_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_smart = x.groupby("buy_ti")["d10_smart_minus_lhasa"].rank(pct=True, ascending=True).fillna(0.5)
    x["tie_human"] = 0.01 * (0.30 * rk_sm_rfm + 0.25 * rk_clv + 0.20 * rk_lowpos + 0.15 * rk_eff + 0.10 * rk_smart)

    # --- Scorecard 1: SC_H_MAIN (Base=36, Ceiling=100) ---
    p1_m = (
        np.where(x["d1_th_ew_r1"] >= 0.025, 7, np.where(x["d1_th_ew_r1"] >= 0.015, 4, np.where(x["d1_th_ew_r1"] >= 0.005, 2, np.where(x["d1_th_ew_r1"] < 0.0, -7, 0))))
        + np.where(x["d1_sw2_r1"] >= 0.025, 3, np.where(x["d1_sw2_r1"] < -0.005, -4, 0))
        + np.where(x["d1_th_hot_streak"] >= 3, 3, np.where(x["d1_th_hot_streak"] >= 2, 1, 0))
        + np.where(x["d1_th_rk_r1"] >= 0.88, 3, 0)
        + np.where((x["d1_th_20cm_share"] > 0.001) & (x["d1_th_20cm_share"] <= 0.35), 1, np.where(x["d1_th_20cm_share"] > 0.35, -2, -1))
    )
    p2_m = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 4, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
    )
    # P3: Replace misleading zt_cnt_60d>=1 (+3) with true human dormancy + sector washout!
    p3_m = (
        np.where(x["d3_r10_prev"] < -0.03, 4, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 4, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
        + np.where(x["d4_deep_drawdown_120"] > 0.5, 2, 0)
        + np.where(x["d11_sw2_dd120"] <= -0.18, 2, 0)
        + np.where(x["d3_zt_cnt_60d"] == 0.0, 2, np.where(x["d3_zt_cnt_60d"] >= 2.0, -3, 0))
        + np.where(x["d3_bias_ma60"] >= 0.14, -3, 0)
    )
    p4_m = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 5, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 2, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0) | (x["d10_real_turn_pct"] >= 25.0), -7, 0)
    )
    # P5: Low price small mv bonus, 301/high-price/one-day-surf penalties, true earnings catalyst bonus, clean KPL penalty
    p5_m = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where((x["n1_lowprice_x_smallmv"] > 0.5), 2, np.where(x["n1_price_high_ge50"] > 0.5, -3, 0))
        + np.where((x["n1_is_chinext_301"] > 0.5) | (x["n1_subnew_250d"] > 0.5), -2, 0)
        + np.where(x["d7_th_yz_org_3d"] >= 15000.0, 2, 0)
        + np.where(x["d7_th_org_gt_cap"] > 0.5, 2, 0)
        + np.where((x["n4_hc_preann_high_growth"] > 0.5) | (x["d13_fn_pos_cat_3d"] >= 1.0), 2, 0)
        + np.where(x["d4_pb_mrq"] >= 5.5, -3, 0)
        + np.where(x["d5_kpl_add_20d"] > 0.5, -5, 0)
        + np.where(x["n4_lhb_oneday_surf_trap"] > 0.5, -5, 0)
    )
    p6_m = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 2, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 2, 0)
        + np.where((x["d8_mkt_zt_20_30"] >= 8) | (x["d8_yest_zt20_wr"] >= 0.75), 2, 0)
        + np.where(x["d12_zb20_rate"] < 0.001, -3, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
        + np.where(x["d8_mkt_zb_rate"] >= 0.35, -4, 0)
    )
    raw_m = np.clip(34 + p1_m + p2_m + p3_m + p4_m + p5_m + p6_m, 0, 100).astype(int)
    x["h_main_int"] = raw_m
    x["h_main_score"] = raw_m.astype(float) + x["tie_human"]

    # --- Scorecard 2: SC_H_ELITE (High-Purity Sniper, Base=30, Ceiling=100) ---
    # Built directly on IS+VAL high-purity findings:
    # P1: Theme Rank + Excess vs Market + Sweet 20cm Share (1..35%)
    p1_e = (
        np.where(x["d1_th_rk_r1"] >= 0.88, 5, np.where(x["d1_th_rk_r1"] >= 0.75, 2, np.where(x["d1_th_ew_r1"] < 0.0, -8, 0)))
        + np.where(x["d1_th_ex_mkt_1d"] >= 0.015, 3, np.where(x["d1_th_ex_mkt_1d"] >= 0.007, 1, 0))
        + np.where(x["d1_th_ew_r1"] >= 0.025, 3, np.where(x["d1_th_ew_r1"] >= 0.012, 1, 0))
        + np.where(x["d1_sw2_r1"] >= 0.025, 3, np.where(x["d1_sw2_r1"] < -0.005, -4, 0))
        + np.where(x["d1_th_hot_streak"] >= 3, 3, np.where(x["d1_th_hot_streak"] >= 2, 1, 0))
        + np.where((x["d1_th_20cm_share"] > 0.001) & (x["d1_th_20cm_share"] <= 0.35), 2, np.where(x["d1_th_20cm_share"] > 0.35, -2, -2))
    )
    # P2: Dragon Switch & Safety Headroom
    p2_e = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 4, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
        + np.where(x["d2_drag_r20"] >= 0.80, -2, 0)
    )
    # P3: Double Washout (Stock + SW2 Sector + Below MA60 + Dormant 60d + 2Y 20cm Gene)
    p3_e = (
        np.where(x["d3_r10_prev"] < -0.03, 4, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 4, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
        + np.where((x["d11_sw2_dd120"] <= -0.18) | (x["d11_sw2_dd40"] <= -0.10), 3, 0)
        + np.where((x["d4_deep_drawdown_120"] > 0.5) | (x["d11_pos180"] <= 0.35), 2, np.where(x["d11_pos180"] > 0.85, -3, 0))
        + np.where(x["d3_bias_ma60"] <= 0.02, 2, np.where(x["d3_bias_ma60"] >= 0.14, -4, 0))
        + np.where(x["d3_zt_cnt_60d"] == 0.0, 2, np.where(x["d3_zt_cnt_60d"] >= 2.0, -4, 0))
    )
    # P4: Clean Thrust & Anti-Crowding
    p4_e = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 4, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 2, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d10_ret_minus_gap"] >= 0.035, 2, np.where(x["d10_ret_minus_gap"] < 0.020, -2, 0))
        + np.where((x["n4_real_turn_sweet"] > 0.5), 1, np.where(x["n4_real_turn_high_risk"] > 0.5, -6, 0))
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0), -7, 0)
    )
    # P5: Light-Cap + Low-Price + Board-Identity + Catalyst Resonance + Anti-Trap
    p5_e = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where(x["n1_lowprice_x_smallmv"] > 0.5, 2, np.where(x["n1_price_high_ge50"] > 0.5, -4, 0))
        + np.where(x["n1_star_x_tech_theme"] > 0.5, -2, 0)
        + np.where((x["n1_is_chinext_301"] > 0.5) | (x["n1_subnew_250d"] > 0.5), -2, 0)
        + np.where((x["n4_hc_preann_high_growth"] > 0.5) | (x["n4_hc_earn_x_hot"] > 0.5), 4, np.where(x["d13_fn_pos_cat_3d"] >= 1.0, 2, 0))
        + np.where(x["d13_fn_3d_cs"] >= 0.75, -2, 0)
        + np.where(x["d7_th_yz_org_3d"] >= 15000.0, 2, 0)
        + np.where(x["d7_th_org_gt_cap"] > 0.5, 2, 0)
        + np.where(x["d4_pb_mrq"] >= 5.5, -3, 0)
        + np.where(x["d5_kpl_add_20d"] > 0.5, -5, 0)
        + np.where(x["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(x["n4_reg_notice_30d_cnt"] >= 1.0, -3, 0)
    )
    # P6: Market Regime & 20cm Ecology (CSI1000 rebound + policy rescue + anti-BJ/anti-deadboard)
    p6_e = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 2, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 2, 0)
        + np.where((x["d8_mkt_zt_20_30"] >= 8) | (x["d8_yest_zt20_wr"] >= 0.75), 2, 0)
        + np.where(x["d8_csi1000_r20"] <= -0.04, 2, 0)
        + np.where(x["d12_zb20_rate"] < 0.001, -4, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
        + np.where(x["d8_mkt_zb_rate"] >= 0.35, -4, 0)
    )
    raw_e = np.clip(30 + p1_e + p2_e + p3_e + p4_e + p5_e + p6_e, 0, 100).astype(int)
    x["h_elite_int"] = raw_e
    x["h_elite_score"] = raw_e.astype(float) + x["tie_human"]
    return x


def main() -> None:
    t0 = time.time()
    print("=== Step 3 Design Experiments (STRICTLY IS + VAL ONLY) ===", flush=True)
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")

    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    df_iv = attach_eco_flags(df_iv, d)
    trad = compute_sc_v3_elite600(compute_sc_v3_deinf600(df_iv[base_entry_mask(df_iv, 3000.0)].copy()))
    trad, _ = enrich_name_consensus(trad, d, nc_ctx)
    trad = compute_human_scorecards(trad)

    # Simulate exits on candidate superset for speed
    sup_mask = (
        ((trad["sc_int"] >= 76) & trad["eco_v3_pass"])
        | ((trad["elite_sc_int"] >= 80) & (trad["d12_zb20_rate"] > 0.001))
        | ((trad["h_main_int"] >= 74) & trad["eco_v3_pass"])
        | ((trad["h_elite_int"] >= 78) & (trad["d12_zb20_rate"] > 0.001))
    )
    sup = trad[sup_mask].copy()
    print(f"[Superset IS+VAL] rows={len(sup)}", flush=True)
    for rl in CAND_EXITS:
        g, ex, _ = simulate_exit_vec(sup, d, rl, "EOD")
        sup[f"g_{rl}"] = g
        sup[f"ex_{rl}"] = ex

    print("\n=== 1. Baseline vs SC_H_MAIN (IS & VAL ex924, 50bps) ===")
    rows_m = []
    configs_m = [
        ("V3_DEINF600>=78 + E11", (sup["sc_int"] >= 78) & sup["eco_v3_pass"], "E11_TP15_EXT8_NBL", "score"),
        ("SC_H_MAIN>=78 + E11 (orig_tie)", (sup["h_main_int"] >= 78) & sup["eco_v3_pass"], "E11_TP15_EXT8_NBL", "h_main_int"),
        ("SC_H_MAIN>=78 + E11 (tie_human)", (sup["h_main_int"] >= 78) & sup["eco_v3_pass"], "E11_TP15_EXT8_NBL", "h_main_score"),
        ("SC_H_MAIN>=80 + E11 (tie_human)", (sup["h_main_int"] >= 80) & sup["eco_v3_pass"], "E11_TP15_EXT8_NBL", "h_main_score"),
        ("SC_H_MAIN>=78 + X2_TP25", (sup["h_main_int"] >= 78) & sup["eco_v3_pass"], "X2_TP25_EXT8_NBL", "h_main_score"),
        ("SC_H_MAIN>=78 + X11_TP25_TR65", (sup["h_main_int"] >= 78) & sup["eco_v3_pass"], "X11_TP25_TR65_EXT8", "h_main_score"),
        ("SC_H_MAIN>=80 + X11_TP25_TR65", (sup["h_main_int"] >= 80) & sup["eco_v3_pass"], "X11_TP25_TR65_EXT8", "h_main_score"),
        ("SC_H_MAIN>=78 + X4_TP30_TR65", (sup["h_main_int"] >= 78) & sup["eco_v3_pass"], "X4_TP30_TR65_EXT8", "h_main_score"),
    ]
    for nm, msk, rl, rkc in configs_m:
        r = eval_split_d15(sup[msk], d, f"g_{rl}", f"ex_{rl}", rk_col=rkc, bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
        rows_m.append({
            "cfg": nm, "is_n": ri["n_s1"], "is_m": ri["s1_mult"], "is_ex3": ri["s1_ex3_mult"], "is_wr": ri["s1_wr_pct"],
            "is_mean": ri["s1_mean_pct"], "is_med": ri["s1_med_pct"], "is_ew": ri["ew_mult"],
            "val_n": rv["n_s1"], "val_m": rv["s1_mult"], "val_ex3": rv["s1_ex3_mult"], "val_wr": rv["s1_wr_pct"],
            "val_mean": rv["s1_mean_pct"], "val_med": rv["s1_med_pct"], "val_ew": rv["ew_mult"],
        })
    print(pd.DataFrame(rows_m).to_string(index=False))

    print("\n=== 2. SC_V3_ELITE600 vs SC_H_ELITE (Thresholds & Asymmetric 20cm Exits, IS & VAL ex924) ===")
    rows_e = []
    # Baseline elite
    for rl in ("E11_TP15_EXT8_NBL", "E14_TP15_H5", "X2_TP25_EXT8_NBL", "X3_TP30_EXT8_NBL", "X4_TP30_TR65_EXT8"):
        r = eval_split_d15(sup[(sup["elite_sc_int"] >= 82) & (sup["d12_zb20_rate"] > 0.001)], d, f"g_{rl}", f"ex_{rl}", rk_col="elite_score", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
        rows_e.append({
            "cfg": f"V3_ELITE>=82 + {rl}", "is_n": ri["n_s1"], "is_m": ri["s1_mult"], "is_ex3": ri["s1_ex3_mult"],
            "is_wr": ri["s1_wr_pct"], "is_mean": ri["s1_mean_pct"], "is_med": ri["s1_med_pct"],
            "val_n": rv["n_s1"], "val_m": rv["s1_mult"], "val_ex3": rv["s1_ex3_mult"],
            "val_wr": rv["s1_wr_pct"], "val_mean": rv["s1_mean_pct"], "val_med": rv["s1_med_pct"],
        })
    # Human Elite across thresholds & exits & eco filters
    for thr in (80, 82, 84, 86):
        for eco_lbl, eco_m in [("zb20>0", sup["d12_zb20_rate"] > 0.001), ("ecoV3+zb20", sup["eco_v3_pass"] & (sup["d12_zb20_rate"] > 0.001))]:
            for rl in ("E11_TP15_EXT8_NBL", "E14_TP15_H5", "X2_TP25_EXT8_NBL", "X3_TP30_EXT8_NBL", "X4_TP30_TR65_EXT8", "X11_TP25_TR65_EXT8", "X12_TP28_TR65_EXT9", "X13_TP25_TR60_H5_NBL"):
                msk = (sup["h_elite_int"] >= thr) & eco_m
                r = eval_split_d15(sup[msk], d, f"g_{rl}", f"ex_{rl}", rk_col="h_elite_score", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
                ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
                if ri["n_s1"] >= 10 and rv["n_s1"] >= 6:
                    rows_e.append({
                        "cfg": f"H_ELITE>={thr}({eco_lbl})+{rl}", "is_n": ri["n_s1"], "is_m": ri["s1_mult"], "is_ex3": ri["s1_ex3_mult"],
                        "is_wr": ri["s1_wr_pct"], "is_mean": ri["s1_mean_pct"], "is_med": ri["s1_med_pct"],
                        "val_n": rv["n_s1"], "val_m": rv["s1_mult"], "val_ex3": rv["s1_ex3_mult"],
                        "val_wr": rv["s1_wr_pct"], "val_mean": rv["s1_mean_pct"], "val_med": rv["s1_med_pct"],
                    })
    edf = pd.DataFrame(rows_e)
    edf.to_csv(CACHE_DIR / "step3_elite_grid_iv.csv", index=False)
    print(edf.to_string(index=False))
    print(f"\n[Step 3 Grid Done in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
