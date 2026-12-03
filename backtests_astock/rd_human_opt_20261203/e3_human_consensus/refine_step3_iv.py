#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 3 Refinement (STRICTLY IS + VAL ONLY — ZERO VAULT PEEKING!):
Tests:
1. Gentle, asymmetric human-consensus anti-trap penalties & hard-catalyst resonance on V3_DEINF600 & V3_ELITE600
2. Asymmetric 20cm runner exits (TP25/TP30 + trailing profit protection armed at >=+15%..+18% peak)
3. Year-by-year stability across 2020H2..2025H1 BEFORE locking final formulas!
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

from e3v3_eval import EX924_HI, EX924_LO, SPLIT_IS, SPLIT_VAL, eval_kslot_mtm, eval_split_d15  # noqa: E402
from e3v3_exits import EXIT_CONFIGS  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus  # noqa: E402


def simulate_exit_custom(
    d: dict[str, Any], buy_ti: int, j: int,
    base_h: int = 5, ext_h: int = 8, ext_min_cum: float | None = 0.0, zt_cap_h: int = 13,
    tp_intra: float | None = 0.30, sl_close: float = -0.08,
    trail_arm: float | None = None, trail_keep: float = 0.65,
) -> tuple[float, int, str]:
    T = d["T"]
    ht, ao, ah, al, ac = d["has_trade"], d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    is_zt, is_ldt = d["is_zt"], d["is_locked_dt"]
    p_in = float(ac[buy_ti, j])
    if not (np.isfinite(p_in) and p_in > 0) or buy_ti + 1 >= T:
        return np.nan, -1, "INVALID"
    zt_cap_ti = min(T - 1, buy_ti + zt_cap_h)
    max_scan_ti = min(T - 1, buy_ti + max(ext_h, zt_cap_h))
    riding_zt = False
    prev_pk_close = 0.0
    ex_i, ex_px, rsn = -1, np.nan, "MAX_H"

    for tc in range(buy_ti + 1, max_scan_ti + 1):
        if not ht[tc, j]:
            continue
        s_o = (not is_ldt[tc, j]) and np.isfinite(ao[tc, j])
        s_c = (not is_ldt[tc, j]) and np.isfinite(ac[tc, j])
        o_p = float(ao[tc, j]) if np.isfinite(ao[tc, j]) else np.nan
        h_p = float(ah[tc, j]) if np.isfinite(ah[tc, j]) else np.nan
        c_p = float(ac[tc, j]) if np.isfinite(ac[tc, j]) else np.nan
        age = tc - buy_ti

        if s_c and c_p <= p_in * (1.0 + sl_close):
            ex_i, ex_px, rsn = tc, c_p, "SL_CLOSE"
            break
        if riding_zt:
            if is_zt[tc, j]:
                if tc >= zt_cap_ti and s_c:
                    ex_i, ex_px, rsn = tc, c_p, "ZT_CAP"
                    break
                if np.isfinite(c_p):
                    prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
                continue
            if s_c:
                ex_i, ex_px, rsn = tc, c_p, "ZT_BREAK"
                break
            continue
        if is_zt[tc, j]:
            riding_zt = True
            if tc >= zt_cap_ti and s_c:
                ex_i, ex_px, rsn = tc, c_p, "ZT_CAP"
                break
            if np.isfinite(c_p):
                prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
            continue
        if tp_intra is not None and np.isfinite(h_p):
            tp_px = p_in * (1.0 + tp_intra)
            if h_p >= tp_px:
                if np.isfinite(o_p) and o_p >= tp_px and s_o:
                    ex_i, ex_px, rsn = tc, o_p, "TP_OPEN"
                    break
                if s_c:
                    ex_i, ex_px, rsn = tc, tp_px, "TP_HIT"
                    break
        if s_c:
            cum = c_p / p_in - 1.0
            if trail_arm is not None and prev_pk_close >= trail_arm and cum < prev_pk_close * trail_keep:
                ex_i, ex_px, rsn = tc, c_p, "TRAIL_CLOSE"
                break
            if age >= base_h:
                if age >= ext_h or ext_min_cum is None or cum < ext_min_cum:
                    ex_i, ex_px, rsn = tc, c_p, ("EXT_CLOSE" if age > base_h else f"H{base_h}_CLOSE")
                    break
        if np.isfinite(c_p):
            prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)

    if ex_i == -1:
        for tc in range(min(T - 1, buy_ti + ext_h), min(T, buy_ti + ext_h + 10)):
            if ht[tc, j] and (not is_ldt[tc, j]) and np.isfinite(ac[tc, j]) and ac[tc, j] > 0:
                ex_i, ex_px, rsn = tc, float(ac[tc, j]), "DEFER_LDT"
                break
    return ((ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan), ex_i, rsn


def sim_vec_custom(df: pd.DataFrame, d: dict[str, Any], **kw: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    gs, exs, rsns = np.full(len(df), np.nan), np.full(len(df), -1, np.int32), []
    for i, r in enumerate(df.itertuples(index=False)):
        g, e, rn = simulate_exit_custom(d, int(r.buy_ti), int(r.j), **kw)
        gs[i], exs[i] = g, e
        rsns.append(rn)
    return gs, exs, rsns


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

    sup = trad[((trad["sc_int"] >= 74) & trad["eco_v3_pass"]) | ((trad["elite_sc_int"] >= 78) & (trad["d12_zb20_rate"] > 0.001))].copy()
    exits = {
        "E11_TP15_EXT8": dict(base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.15, sl_close=-0.08, trail_arm=None),
        "E14_TP15_H5": dict(base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=9, tp_intra=0.15, sl_close=-0.08, trail_arm=None),
        "X3_TP30_EXT8": dict(base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=None),
        "X4_TP30_T12_65": dict(base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=0.12, trail_keep=0.65),
        "X16_TP30_T16_60": dict(base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60),
        "X17_TP28_T15_65": dict(base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13, tp_intra=0.28, sl_close=-0.08, trail_arm=0.15, trail_keep=0.65),
        "X18_TP25_T15_60": dict(base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13, tp_intra=0.25, sl_close=-0.08, trail_arm=0.15, trail_keep=0.60),
        "X19_TP35_T18_60": dict(base_h=5, ext_h=9, ext_min_cum=0.01, zt_cap_h=14, tp_intra=0.35, sl_close=-0.08, trail_arm=0.18, trail_keep=0.60),
    }
    for enm, kw in exits.items():
        g, ex, _ = sim_vec_custom(sup, d, **kw)
        sup[f"g_{enm}"], sup[f"ex_{enm}"] = g, ex

    # Tie-breakers
    rk_sm_fmv = sup.groupby("buy_ti")["d4_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_clv = sup.groupby("buy_ti")["d3_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = sup.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_acacc = sup.groupby("buy_ti")["d14_int_anti_crowd_x_acc_x_smallrfm"].rank(pct=True, ascending=True).fillna(0.5)
    sup["tie_v3"] = sup["tie_fmv_orth"]
    sup["tie_h1"] = 0.01 * (0.40 * rk_sm_fmv + 0.30 * rk_clv + 0.15 * rk_eff + 0.15 * rk_acacc)

    # Hard-catalyst bonus (only boosts borderline stocks OR ranks same-day ties!)
    has_hc = ((sup["n4_hc_preann_high_growth"] > 0.5) | (sup["d13_fn_pos_cat_3d"] >= 1.0) | (sup["n4_hc_earn_x_hot"] > 0.5))
    # Anti-trap gate (strictly negative exclusions grounded in Step 1/2!)
    clean_notrap = (
        (sup["d10_real_turn_pct"] < 25.0)
        & (sup["n4_lhb_oneday_surf_trap"] < 0.5)
        & (sup["n4_reg_notice_30d_cnt"] == 0)
    )
    clean_no301_p50 = clean_notrap & (sup["d4_close_raw"] < 50.0) & (sup["n1_is_chinext_301"] < 0.5)

    # Construct Human-Adjusted Scores cleanly:
    # A) SC_H_MAIN: V3_DEINF600 base + gentle asymmetric human penalties/resonance:
    #    - real_turn >= 25% (-6), surf_trap (-6), reg_30d>=1 (-4), price >= 50 (-3), 301_subnew (-2), kpl_add (-2),
    #    + preann_high_growth / fn_pos_cat (+2 if already >=76!)
    adj_main = (
        np.where(sup["d10_real_turn_pct"] >= 25.0, -6, 0)
        + np.where(sup["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(sup["n4_reg_notice_30d_cnt"] >= 1.0, -4, 0)
        + np.where(sup["d4_close_raw"] >= 50.0, -3, 0)
        + np.where(sup["n1_is_chinext_301"] > 0.5, -2, 0)
        + np.where(sup["d5_kpl_add_20d"] > 0.5, -2, 0)
        + np.where((sup["sc_int"] >= 76) & has_hc, 2, 0)
    )
    sup["hm_int"] = np.clip(sup["sc_int"] + adj_main, 0, 100).astype(int)
    sup["hm_score_t0"] = sup["hm_int"].astype(float) + sup["tie_v3"]
    sup["hm_score_t1"] = sup["hm_int"].astype(float) + sup["tie_h1"]

    # B) SC_H_ELITE: V3_ELITE600 base + gentle asymmetric human refinements:
    #    - real_turn >= 25% (-6), surf_trap (-6), reg_30d>=1 (-4), price >= 50 (-3), 301 (-2),
    #    + th_20cm_share in (0, 35%] (+1 vs ==0 -1), smart_minus_lhasa>0 (+1),
    #    + hard-catalyst resonance (+2 if already >=80!)
    adj_el = (
        np.where(sup["d10_real_turn_pct"] >= 25.0, -6, 0)
        + np.where(sup["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(sup["n4_reg_notice_30d_cnt"] >= 1.0, -4, 0)
        + np.where(sup["d4_close_raw"] >= 50.0, -3, 0)
        + np.where(sup["n1_is_chinext_301"] > 0.5, -2, 0)
        + np.where((sup["d1_th_20cm_share"] > 0.001) & (sup["d1_th_20cm_share"] <= 0.35), 1, np.where(sup["d1_th_20cm_share"] < 0.001, -1, 0))
        + np.where(sup["d10_smart_minus_lhasa"] > 0.0, 1, 0)
        + np.where((sup["elite_sc_int"] >= 80) & has_hc, 2, 0)
    )
    sup["he_int"] = np.clip(sup["elite_sc_int"] + adj_el, 0, 100).astype(int)
    sup["he_score_t0"] = sup["he_int"].astype(float) + sup["tie_v3"]
    sup["he_score_t1"] = sup["he_int"].astype(float) + sup["tie_h1"]

    print("=== 1. Mainline (V3_DEINF vs SC_H_MAIN) IS & VAL (50bps) ===")
    m_tests = [
        ("V3_DEINF>=78 + E11", (sup["sc_int"] >= 78) & sup["eco_v3_pass"], "E11_TP15_EXT8", "score"),
        ("SC_H_MAIN>=77 + E11 (t1)", (sup["hm_int"] >= 77) & sup["eco_v3_pass"], "E11_TP15_EXT8", "hm_score_t1"),
        ("SC_H_MAIN>=78 + E11 (t1)", (sup["hm_int"] >= 78) & sup["eco_v3_pass"], "E11_TP15_EXT8", "hm_score_t1"),
        ("SC_H_MAIN>=77 + X3_TP30 (t1)", (sup["hm_int"] >= 77) & sup["eco_v3_pass"], "X3_TP30_EXT8", "hm_score_t1"),
        ("SC_H_MAIN>=78 + X3_TP30 (t1)", (sup["hm_int"] >= 78) & sup["eco_v3_pass"], "X3_TP30_EXT8", "hm_score_t1"),
        ("SC_H_MAIN>=77 + X17_TP28_T15", (sup["hm_int"] >= 77) & sup["eco_v3_pass"], "X17_TP28_T15_65", "hm_score_t1"),
        ("V3_DEINF>=78 + no301_p50 + E11(t1)", (sup["sc_int"] >= 78) & sup["eco_v3_pass"] & clean_no301_p50, "E11_TP15_EXT8", "tie_h1_deinf"),
        ("V3_DEINF>=78 + no301_p50 + X3(t1)", (sup["sc_int"] >= 78) & sup["eco_v3_pass"] & clean_no301_p50, "X3_TP30_EXT8", "tie_h1_deinf"),
        ("V3_DEINF>=76 + no301_p50 + X3(t1)", (sup["sc_int"] >= 76) & sup["eco_v3_pass"] & clean_no301_p50, "X3_TP30_EXT8", "tie_h1_deinf"),
    ]
    sup["tie_h1_deinf"] = sup["sc_int"].astype(float) + sup["tie_h1"]
    for nm, msk, rl, rkc in m_tests:
        r = eval_split_d15(sup[msk], d, f"g_{rl}", f"ex_{rl}", rk_col=rkc, bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
        print(f"  {nm:35s} | IS: n={ri['n_s1']:2d} {ri['s1_mult']:5.2f}x ex3={ri['s1_ex3_mult']:4.2f}x wr={ri['s1_wr_pct']:4.1f}% m={ri['s1_mean_pct']:+5.2f}% md={ri['s1_med_pct']:+5.2f}% ew={ri['ew_mult']:5.2f}x | VAL: n={rv['n_s1']:2d} {rv['s1_mult']:5.2f}x ex3={rv['s1_ex3_mult']:4.2f}x wr={rv['s1_wr_pct']:4.1f}% m={rv['s1_mean_pct']:+5.2f}% md={rv['s1_med_pct']:+5.2f}% ew={rv['ew_mult']:5.2f}x")

    print("\n=== 2. Sniper Elite (V3_ELITE vs SC_H_ELITE) across 20cm Asymmetric Exits (IS & VAL) ===")
    sup["elite_t1"] = sup["elite_sc_int"].astype(float) + sup["tie_h1"]
    e_tests = []
    for lbl, msk, rkc in [
        ("V3_ELITE>=82 (zb20>0)", (sup["elite_sc_int"] >= 82) & (sup["d12_zb20_rate"] > 0.001), "elite_score"),
        ("V3_ELITE>=82 + no301_p50 (t1)", (sup["elite_sc_int"] >= 82) & (sup["d12_zb20_rate"] > 0.001) & clean_no301_p50, "elite_t1"),
        ("V3_ELITE>=82 + notrap (t1)", (sup["elite_sc_int"] >= 82) & (sup["d12_zb20_rate"] > 0.001) & clean_notrap, "elite_t1"),
        ("V3_ELITE>=84 (zb20>0)", (sup["elite_sc_int"] >= 84) & (sup["d12_zb20_rate"] > 0.001), "elite_score"),
        ("SC_H_ELITE>=82 (zb20>0, t1)", (sup["he_int"] >= 82) & (sup["d12_zb20_rate"] > 0.001), "he_score_t1"),
        ("SC_H_ELITE>=83 (zb20>0, t1)", (sup["he_int"] >= 83) & (sup["d12_zb20_rate"] > 0.001), "he_score_t1"),
        ("SC_H_ELITE>=84 (zb20>0, t1)", (sup["he_int"] >= 84) & (sup["d12_zb20_rate"] > 0.001), "he_score_t1"),
        ("SC_H_ELITE>=85 (zb20>0, t1)", (sup["he_int"] >= 85) & (sup["d12_zb20_rate"] > 0.001), "he_score_t1"),
        ("SC_H_ELITE>=83 (ecoV3+zb20, t1)", (sup["he_int"] >= 83) & sup["eco_v3_pass"] & (sup["d12_zb20_rate"] > 0.001), "he_score_t1"),
        ("SC_H_ELITE>=84 (ecoV3+zb20, t1)", (sup["he_int"] >= 84) & sup["eco_v3_pass"] & (sup["d12_zb20_rate"] > 0.001), "he_score_t1"),
    ]:
        for rl in ("E11_TP15_EXT8", "E14_TP15_H5", "X3_TP30_EXT8", "X4_TP30_T12_65", "X16_TP30_T16_60", "X17_TP28_T15_65", "X18_TP25_T15_60", "X19_TP35_T18_60"):
            r = eval_split_d15(sup[msk], d, f"g_{rl}", f"ex_{rl}", rk_col=rkc, bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
            ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
            iv_wr = round((ri["s1_wr_pct"] * ri["n_s1"] + rv["s1_wr_pct"] * rv["n_s1"]) / max(1, ri["n_s1"] + rv["n_s1"]), 1)
            iv_m = round((ri["s1_mean_pct"] * ri["n_s1"] + rv["s1_mean_pct"] * rv["n_s1"]) / max(1, ri["n_s1"] + rv["n_s1"]), 2)
            iv_mult = round(ri["s1_mult"] * rv["s1_mult"], 2)
            print(f"  {lbl:32s} | {rl:15s} | IS:n={ri['n_s1']:2d} {ri['s1_mult']:4.2f}x wr={ri['s1_wr_pct']:4.1f}% m={ri['s1_mean_pct']:+5.2f}% | VAL:n={rv['n_s1']:2d} {rv['s1_mult']:4.2f}x wr={rv['s1_wr_pct']:4.1f}% m={rv['s1_mean_pct']:+5.2f}% | IV:n={ri['n_s1']+rv['n_s1']:2d} {iv_mult:5.2f}x wr={iv_wr:4.1f}% m={iv_m:+5.2f}%")


if __name__ == "__main__":
    main()
