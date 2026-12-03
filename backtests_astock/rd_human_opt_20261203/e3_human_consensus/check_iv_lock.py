#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
IS + VAL Year-by-Year Stability, Monotonicity & Clean Lock Candidate Check.
STRICTLY <= 2025-06-30 — ZERO VAULT PEEKING!
"""
from __future__ import annotations

import sys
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

from e3v3_eval import EX924_HI, EX924_LO, eval_split_d15, select_s1_trades  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600, eval_monotonicity_3split  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus  # noqa: E402
from refine_step3_iv import base_entry_mask, sim_vec_custom  # noqa: E402


def yr_periods_iv() -> list[tuple[str, str, str, bool]]:
    return [
        ("IS_20_23", "2020-08-24", "2023-12-31", False),
        ("VAL_24_25H1", "2024-01-01", "2025-06-30", True),
        ("Y2020H2", "2020-08-24", "2020-12-31", False),
        ("Y2021", "2021-01-01", "2021-12-31", False),
        ("Y2022", "2022-01-01", "2022-12-31", False),
        ("Y2023", "2023-01-01", "2023-12-31", False),
        ("Y2024_ex924", "2024-01-01", "2024-12-31", True),
        ("Y2025H1", "2025-01-01", "2025-06-30", False),
    ]


def main() -> None:
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")
    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    df_iv = attach_eco_flags(df_iv, d)
    trad = compute_sc_v3_elite600(compute_sc_v3_deinf600(df_iv[base_entry_mask(df_iv, 3000.0)].copy()))
    trad, _ = enrich_name_consensus(trad, d, nc_ctx)

    # Global within-day tie-breaker on full tradable pool (same for all scores)
    rk_sm_fmv = trad.groupby("buy_ti")["d4_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_clv = trad.groupby("buy_ti")["d3_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = trad.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_acacc = trad.groupby("buy_ti")["d14_int_anti_crowd_x_acc_x_smallrfm"].rank(pct=True, ascending=True).fillna(0.5)
    trad["tie_h1"] = 0.01 * (0.40 * rk_sm_fmv + 0.30 * rk_clv + 0.15 * rk_eff + 0.15 * rk_acacc)
    # tie_h2 adds soft preference for preannounce high growth & same_char_dragon inside ties (only breaks exact integer ties!)
    has_hc = ((trad["n4_hc_preann_high_growth"] > 0.5) | (trad["n4_hc_earn_x_hot"] > 0.5) | (trad["d13_fn_pos_cat_3d"] >= 1.0)).astype(float)
    same_drag = (trad["n2_name_same_first_char_dragon"] > 0.5).astype(float)
    trad["tie_h2"] = 0.01 * (0.35 * rk_sm_fmv + 0.25 * rk_clv + 0.12 * rk_eff + 0.13 * rk_acacc + 0.10 * has_hc + 0.05 * same_drag)

    # Candidate Clean Human-Adjusted Scorecards (built strictly from IS+VAL consensus principles)
    # 1. SC_H_MAIN_A: V3_DEINF600 base - anti_trap (rturn>=25 -8, surf -6, reg30>=1 -5, kpl_add -2, price>=50 -3, 301 -2) + hc_resonance (+2 if base>=76)
    adj_m = (
        np.where(trad["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(trad["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(trad["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
        + np.where(trad["d5_kpl_add_20d"] > 0.5, -2, 0)
        + np.where(trad["d4_close_raw"] >= 50.0, -3, 0)
        + np.where(trad["n1_is_chinext_301"] > 0.5, -2, 0)
        + np.where((trad["sc_int"] >= 76) & (has_hc > 0.5), 2, 0)
    )
    trad["hm_int"] = np.clip(trad["sc_int"] + adj_m, 0, 100).astype(int)
    trad["hm_score_t1"] = trad["hm_int"].astype(float) + trad["tie_h1"]
    trad["hm_score_t2"] = trad["hm_int"].astype(float) + trad["tie_h2"]

    # 2. SC_H_MAIN_B (no 301/p50 penalty in score, only hard anti-trap vetoes + tie_h1):
    adj_m0 = (
        np.where(trad["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(trad["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(trad["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
        + np.where(trad["d5_kpl_add_20d"] > 0.5, -2, 0)
        + np.where((trad["sc_int"] >= 76) & (has_hc > 0.5), 2, 0)
    )
    trad["hm0_int"] = np.clip(trad["sc_int"] + adj_m0, 0, 100).astype(int)
    trad["hm0_score_t1"] = trad["hm0_int"].astype(float) + trad["tie_h1"]

    # 3. SC_H_ELITE_A (Clean V3_ELITE600 + hard anti-trap -6/-8 + hc/lowprice_smallmv resonance ONLY when elite_sc_int >= 80, keeping d1_th_20cm_share intact!)
    adj_ea = (
        np.where(trad["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(trad["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(trad["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
        + np.where((trad["elite_sc_int"] >= 80) & (has_hc > 0.5), 2, 0)
        + np.where((trad["elite_sc_int"] >= 80) & (trad["n1_lowprice_x_smallmv"] > 0.5), 1, 0)
        + np.where((trad["elite_sc_int"] >= 80) & (trad["n1_star_x_tech_theme"] > 0.5), -2, 0)
    )
    trad["hea_int"] = np.clip(trad["elite_sc_int"] + adj_ea, 0, 100).astype(int)
    trad["hea_t1"] = trad["hea_int"].astype(float) + trad["tie_h1"]
    trad["hea_t2"] = trad["hea_int"].astype(float) + trad["tie_h2"]

    # 4. SC_H_ELITE_B (Pure human exclusion on V3_ELITE600 without lifting 80->82, plus >=82/83/84 cuts):
    adj_eb = (
        np.where(trad["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(trad["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(trad["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
        + np.where(trad["n1_star_x_tech_theme"] > 0.5, -2, 0)
        + np.where(trad["d4_close_raw"] >= 50.0, -2, 0)
        + np.where((trad["elite_sc_int"] >= 81) & (has_hc > 0.5), 2, 0)
    )
    trad["heb_int"] = np.clip(trad["elite_sc_int"] + adj_eb, 0, 100).astype(int)
    trad["heb_t1"] = trad["heb_int"].astype(float) + trad["tie_h1"]

    trad["v3_el_t1"] = trad["elite_sc_int"].astype(float) + trad["tie_h1"]
    trad["v3_el_t2"] = trad["elite_sc_int"].astype(float) + trad["tie_h2"]

    # Sim exits ONLY on union of candidates to be super fast
    sup_m = (trad["sc_int"] >= 74) | (trad["elite_sc_int"] >= 76) | (trad["hm_int"] >= 74) | (trad["hea_int"] >= 76) | (trad["heb_int"] >= 76)
    sup = trad[sup_m].copy()
    exits = {
        "E11_TP15_EXT8": dict(base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.15, sl_close=-0.08, trail_arm=None),
        "E14_TP15_H5": dict(base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=9, tp_intra=0.15, sl_close=-0.08, trail_arm=None),
        "X3_TP30_EXT8": dict(base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=None),
        "X4_TP30_T12_65": dict(base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=0.12, trail_keep=0.65),
        "X16_TP30_T16_60": dict(base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60),
    }
    for enm, kw in exits.items():
        sup[f"g_{enm}"], sup[f"ex_{enm}"], _ = sim_vec_custom(sup, d, **kw)

    # Also compute X3/X16 on full tradable for monotonicity checks!
    trad["g_X3"], trad["ex_X3"], _ = sim_vec_custom(trad, d, **exits["X3_TP30_EXT8"])
    trad["g_X16"], trad["ex_X16"], _ = sim_vec_custom(trad, d, **exits["X16_TP30_T16_60"])

    notrap = (sup["d10_real_turn_pct"] < 25.0) & (sup["n4_lhb_oneday_surf_trap"] < 0.5) & (sup["n4_reg_notice_30d_cnt"] == 0)
    zb_ok = sup["d12_zb20_rate"] > 0.001

    pds = yr_periods_iv()
    print("=== A. Year-by-Year IS & VAL Comparison (50 bps) ===")
    cands = [
        ("V3_DEINF>=78 + E11", (sup["sc_int"] >= 78) & sup["eco_v3_pass"], "E11_TP15_EXT8", "score"),
        ("H_MAIN_A>=77 + X3 (t1)", (sup["hm_int"] >= 77) & sup["eco_v3_pass"], "X3_TP30_EXT8", "hm_score_t1"),
        ("H_MAIN_A>=78 + X3 (t1)", (sup["hm_int"] >= 78) & sup["eco_v3_pass"], "X3_TP30_EXT8", "hm_score_t1"),
        ("H_MAIN_A>=78 + X3 (t2)", (sup["hm_int"] >= 78) & sup["eco_v3_pass"], "X3_TP30_EXT8", "hm_score_t2"),
        ("H_MAIN_A>=78 + E11 (t1)", (sup["hm_int"] >= 78) & sup["eco_v3_pass"], "E11_TP15_EXT8", "hm_score_t1"),
        ("V3_ELITE>=82 + E11", (sup["elite_sc_int"] >= 82) & zb_ok, "E11_TP15_EXT8", "elite_score"),
        ("V3_ELITE>=82+notrap + X3(t1)", (sup["elite_sc_int"] >= 82) & zb_ok & notrap, "X3_TP30_EXT8", "v3_el_t1"),
        ("V3_ELITE>=82+notrap + X16(t1)", (sup["elite_sc_int"] >= 82) & zb_ok & notrap, "X16_TP30_T16_60", "v3_el_t1"),
        ("V3_ELITE>=82+notrap + X16(t2)", (sup["elite_sc_int"] >= 82) & zb_ok & notrap, "X16_TP30_T16_60", "v3_el_t2"),
        ("H_ELITE_A>=82 + X3 (t1)", (sup["hea_int"] >= 82) & zb_ok, "X3_TP30_EXT8", "hea_t1"),
        ("H_ELITE_A>=82 + X16 (t1)", (sup["hea_int"] >= 82) & zb_ok, "X16_TP30_T16_60", "hea_t1"),
        ("H_ELITE_A>=83 + X3 (t1)", (sup["hea_int"] >= 83) & zb_ok, "X3_TP30_EXT8", "hea_t1"),
        ("H_ELITE_A>=83 + X16 (t1)", (sup["hea_int"] >= 83) & zb_ok, "X16_TP30_T16_60", "hea_t1"),
        ("H_ELITE_A>=83 + X4 (t1)", (sup["hea_int"] >= 83) & zb_ok, "X4_TP30_T12_65", "hea_t1"),
        ("H_ELITE_B>=82 + X3 (t1)", (sup["heb_int"] >= 82) & zb_ok, "X3_TP30_EXT8", "heb_t1"),
        ("H_ELITE_B>=82 + X16 (t1)", (sup["heb_int"] >= 82) & zb_ok, "X16_TP30_T16_60", "heb_t1"),
    ]
    for nm, msk, rl, rkc in cands:
        res = eval_split_d15(sup[msk], d, f"g_{rl}", f"ex_{rl}", rk_col=rkc, bps_list=(50,), periods=pds)["50bps"]
        ri, rv = res["IS_20_23"], res["VAL_24_25H1"]
        yr_str = " | ".join(
            f"{yn}:n={res[yn]['n_s1']}/{res[yn]['s1_mult']:.2f}x({res[yn]['s1_wr_pct']:.0f}%)"
            for yn in ["Y2020H2", "Y2021", "Y2022", "Y2023", "Y2024_ex924", "Y2025H1"]
        )
        iv_wr = (ri["s1_wr_pct"] * ri["n_s1"] + rv["s1_wr_pct"] * rv["n_s1"]) / max(1, ri["n_s1"] + rv["n_s1"])
        iv_m = (ri["s1_mean_pct"] * ri["n_s1"] + rv["s1_mean_pct"] * rv["n_s1"]) / max(1, ri["n_s1"] + rv["n_s1"])
        print(f"  {nm:30s} | IS={ri['s1_mult']:5.2f}x(n={ri['n_s1']:2d},wr={ri['s1_wr_pct']:4.1f}%,m={ri['s1_mean_pct']:+5.2f}%) VAL={rv['s1_mult']:4.2f}x(n={rv['n_s1']:2d},wr={rv['s1_wr_pct']:4.1f}%,m={rv['s1_mean_pct']:+5.2f}%) | IV:{ri['s1_mult']*rv['s1_mult']:6.2f}x wr={iv_wr:4.1f}% m={iv_m:+5.2f}%")
        print(f"     Yrs: {yr_str}")

    print("\n=== B. Monotonicity on Tradable Pool (IS & VAL) ===")
    for sc_lbl, sc_c, r_c in [
        ("V3_DEINF (X3)", "sc_int", "g_X3"),
        ("SC_H_MAIN_A (X3)", "hm_int", "g_X3"),
        ("V3_ELITE (X16)", "elite_sc_int", "g_X16"),
        ("SC_H_ELITE_A (X16)", "hea_int", "g_X16"),
        ("SC_H_ELITE_B (X16)", "heb_int", "g_X16"),
    ]:
        m = eval_monotonicity_3split(trad, sc_c, r_c, bps=50, include_vault=False)
        for sp in ("IS_20_23", "VAL_24_25H1"):
            bs = " | ".join(f"{b['bin']}:n={b.get('n',0)} m={b.get('net_mean_pct',0):+.2f}% wr={b.get('wr_pct',0):.1f}%" for b in m[sp]["bins"] if b.get("n", 0) > 0)
            print(f"  {sc_lbl:20s} | {sp:11s} | rho={m[sp]['spearman_rho']} | {bs}")


if __name__ == "__main__":
    main()
