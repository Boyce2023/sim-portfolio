#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
One-at-a-time Ablation & Error Diagnosis (STRICTLY IS + VAL ONLY — ZERO VAULT PEEKING!):
Tests:
1. Tie-breaker variations directly on V3_DEINF600 & V3_ELITE600 (IS & VAL)
2. Exit-tree variations directly on V3_DEINF600 & V3_ELITE600 (IS & VAL)
3. Single-factor incremental +/- adjustments on V3_DEINF600 (>=78) & V3_ELITE600 (>=80/82)
4. Inside-Elite factor correlation (what boosts V3_ELITE>=80 from 58% to 65%+ WR & +8-10% mean?)
"""
from __future__ import annotations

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

from e3v3_eval import EX924_HI, EX924_LO, SPLIT_IS, SPLIT_VAL, eval_split_d15  # noqa: E402
from e3v3_exits import EXIT_CONFIGS, simulate_exit_vec  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus  # noqa: E402

EXIT_CONFIGS["X1_TP20_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.20, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail=None, sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X2_TP25_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.25, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail=None, sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X3_TP30_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail=None, sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X4_TP30_TR65_EXT8"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail="close_65", sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X11_TP25_TR65_EXT8"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, tp_intra=0.25, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail="close_65", sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X15_TP25_TR65_H5"] = dict(
    base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=11, tp_intra=0.25, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail="close_65", sell_zb=False, extend_zt=True,
)


def base_entry_mask(df: pd.DataFrame, min_amt: float = 3000.0) -> pd.Series:
    return (
        (df["cand_amt_wan"] >= min_amt)
        & (df["float_mv_yi"] <= 90.0)
        & (df["ret1_sig"].between(0.03, 0.18))
        & (df["r5_prev"] <= 0.20)
        & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2))
        & (df["eco_r10_pass"])
    )


def main() -> None:
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")
    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    df_iv = attach_eco_flags(df_iv, d)
    trad = compute_sc_v3_elite600(compute_sc_v3_deinf600(df_iv[base_entry_mask(df_iv, 3000.0)].copy()))
    trad, _ = enrich_name_consensus(trad, d, nc_ctx)

    sup = trad[((trad["sc_int"] >= 74) & trad["eco_v3_pass"]) | ((trad["elite_sc_int"] >= 76) & (trad["d12_zb20_rate"] > 0.001))].copy()
    for rl in ("E11_TP15_EXT8_NBL", "E14_TP15_H5", "X1_TP20_EXT8_NBL", "X2_TP25_EXT8_NBL", "X3_TP30_EXT8_NBL", "X4_TP30_TR65_EXT8", "X11_TP25_TR65_EXT8", "X15_TP25_TR65_H5"):
        g, ex, _ = simulate_exit_vec(sup, d, rl, "EOD")
        sup[f"g_{rl}"] = g
        sup[f"ex_{rl}"] = ex

    # Build several clean tie-breakers on sup
    rk_sm_fmv = sup.groupby("buy_ti")["d4_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_sm_rfm = sup.groupby("buy_ti")["d10_real_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_clv = sup.groupby("buy_ti")["d3_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = sup.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_acacc = sup.groupby("buy_ti")["d14_int_anti_crowd_x_acc_x_smallrfm"].rank(pct=True, ascending=True).fillna(0.5)
    rk_lowpos = sup.groupby("buy_ti")["d11_pos180"].rank(pct=True, ascending=False).fillna(0.5)
    rk_smart = sup.groupby("buy_ti")["d10_smart_minus_lhasa"].rank(pct=True, ascending=True).fillna(0.5)
    rk_el = sup.groupby("buy_ti")["elite_sc_int"].rank(pct=True, ascending=True).fillna(0.5)

    ties = {
        "T0_orig": sup["tie_fmv_orth"],
        "T1_clv_sm": 0.01 * (0.40 * rk_sm_fmv + 0.30 * rk_clv + 0.15 * rk_eff + 0.15 * rk_acacc),
        "T2_human_bal": 0.01 * (0.30 * rk_sm_rfm + 0.25 * rk_clv + 0.20 * rk_lowpos + 0.15 * rk_eff + 0.10 * rk_smart),
        "T3_el_clv": 0.01 * (0.40 * rk_el + 0.25 * rk_clv + 0.20 * rk_sm_rfm + 0.15 * rk_acacc),
        "T4_no_micro": 0.01 * (0.35 * rk_clv + 0.35 * rk_eff + 0.30 * rk_el),
    }

    print("=== 1. Exit + Tie-Breaker directly on V3_DEINF600 (>=78, eco_v3_pass) ===")
    cd = sup[(sup["sc_int"] >= 78) & sup["eco_v3_pass"]].copy()
    for tnm, tser in ties.items():
        cd["rk_tmp"] = cd["sc_int"].astype(float) + tser.loc[cd.index]
        for rl in ("E11_TP15_EXT8_NBL", "X2_TP25_EXT8_NBL", "X4_TP30_TR65_EXT8"):
            r = eval_split_d15(cd, d, f"g_{rl}", f"ex_{rl}", rk_col="rk_tmp", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
            ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
            print(f"  {tnm:12s} | {rl:20s} | IS: n={ri['n_s1']:2d} {ri['s1_mult']:6.2f}x ex3={ri['s1_ex3_mult']:5.2f}x wr={ri['s1_wr_pct']:5.1f}% m={ri['s1_mean_pct']:+5.2f}% | VAL: n={rv['n_s1']:2d} {rv['s1_mult']:5.2f}x ex3={rv['s1_ex3_mult']:5.2f}x wr={rv['s1_wr_pct']:5.1f}% m={rv['s1_mean_pct']:+5.2f}%")

    print("\n=== 2. 1-Factor-at-a-Time Incremental Ablation on V3_DEINF600 (>=78) with X2_TP25 ===")
    base_d = sup["sc_int"].to_numpy(int)
    base_e = sup["elite_sc_int"].to_numpy(int)
    # Check each single incremental filter or +/-2..3 pt nudge on V3_DEINF600 (IS & VAL)
    deltas = [
        ("BASELINE", np.zeros(len(sup), int)),
        ("zt_cnt_60d==1(+3),>=2(-3),0(0)", np.where(sup["d3_zt_cnt_60d"] >= 2, -6, np.where(sup["d3_zt_cnt_60d"] == 1, 0, -3))),
        ("zt_cnt_60d==0(+2),>=2(-3)", np.where(sup["d3_zt_cnt_60d"] == 0, -1, np.where(sup["d3_zt_cnt_60d"] >= 2, -6, 0))),
        ("kpl_add_20d_extra(-3)", np.where(sup["d5_kpl_add_20d"] > 0.5, -3, 0)),
        ("hc_preann_high_growth(+3)", np.where(sup["n4_hc_preann_high_growth"] > 0.5, 3, 0)),
        ("fn_pos_cat_3d(+2)", np.where(sup["d13_fn_pos_cat_3d"] >= 1.0, 2, 0)),
        ("ir_pos_10d(+2)", np.where(sup["d13_ir_pos_10d"] >= 1.0, 2, 0)),
        ("lowprice_smallmv(+2)_highge50(-3)", np.where(sup["n1_lowprice_x_smallmv"] > 0.5, 2, np.where(sup["n1_price_high_ge50"] > 0.5, -3, 0))),
        ("real_turn>=25(-6)", np.where(sup["n4_real_turn_high_risk"] > 0.5, -6, 0)),
        ("oneday_surf_trap(-6)", np.where(sup["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)),
        ("301_subnew(-2)", np.where((sup["n1_is_chinext_301"] > 0.5) | (sup["n1_subnew_250d"] > 0.5), -2, 0)),
        ("star_x_tech(-2)", np.where(sup["n1_star_x_tech_theme"] > 0.5, -2, 0)),
        ("th_20cm_sweet(1_35 +2, else -1)", np.where(sup["n4_th_20cm_sweet_1_35"] > 0.5, 2, -1)),
        ("sw2_dd40<=-0.10(+2)", np.where(sup["d11_sw2_dd40"] <= -0.10, 2, 0)),
        ("sw2_dd120<=-0.18(+2)", np.where(sup["d11_sw2_dd120"] <= -0.18, 2, 0)),
        ("pos180<=0.35(+2),>0.85(-3)", np.where(sup["d11_pos180"] <= 0.35, 2, np.where(sup["d11_pos180"] > 0.85, -3, 0))),
        ("smart_minus_lhasa>0(+2)", np.where(sup["d10_smart_minus_lhasa"] > 0, 2, 0)),
        ("same_char_dragon(+1)", np.where(sup["n2_name_same_first_char_dragon"] > 0.5, 1, 0)),
        ("reg_30d>=1(-4)", np.where(sup["n4_reg_notice_30d_cnt"] >= 1, -4, 0)),
    ]
    print("  [On V3_DEINF600 >= 78 | E11_TP15_EXT8_NBL]")
    for dnm, dlt in deltas:
        sc_t = base_d + dlt
        sub = sup[(sc_t >= 78) & sup["eco_v3_pass"]].copy()
        sub["rk"] = sc_t[(sc_t >= 78) & sup["eco_v3_pass"]].astype(float) + sub["tie_fmv_orth"]
        r = eval_split_d15(sub, d, "g_E11_TP15_EXT8_NBL", "ex_E11_TP15_EXT8_NBL", rk_col="rk", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
        print(f"    {dnm:32s} | IS: n={ri['n_s1']:2d} {ri['s1_mult']:6.2f}x wr={ri['s1_wr_pct']:5.1f}% m={ri['s1_mean_pct']:+5.2f}% ew={ri['ew_mult']:5.2f}x | VAL: n={rv['n_s1']:2d} {rv['s1_mult']:5.2f}x wr={rv['s1_wr_pct']:5.1f}% m={rv['s1_mean_pct']:+5.2f}% ew={rv['ew_mult']:5.2f}x")

    print("\n  [On V3_ELITE600 >= 82 | X3_TP30_EXT8_NBL (also check >=80 for expanded pool!)]")
    for thr in (82, 80):
        print(f"  -- thr >= {thr} --")
        for dnm, dlt in deltas:
            sc_t = base_e + dlt
            m_ok = (sc_t >= thr) & (sup["d12_zb20_rate"] > 0.001)
            sub = sup[m_ok].copy()
            sub["rk"] = sc_t[m_ok].astype(float) + sub["tie_fmv_orth"]
            r = eval_split_d15(sub, d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="rk", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
            ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
            print(f"    {dnm:32s} | IS: n={ri['n_s1']:2d} {ri['s1_mult']:6.2f}x wr={ri['s1_wr_pct']:5.1f}% m={ri['s1_mean_pct']:+5.2f}% ew={ri['ew_mult']:5.2f}x | VAL: n={rv['n_s1']:2d} {rv['s1_mult']:5.2f}x wr={rv['s1_wr_pct']:5.1f}% m={rv['s1_mean_pct']:+5.2f}% ew={rv['ew_mult']:5.2f}x")


if __name__ == "__main__":
    main()
