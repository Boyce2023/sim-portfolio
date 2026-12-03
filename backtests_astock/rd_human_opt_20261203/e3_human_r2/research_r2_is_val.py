#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
research_r2_is_val.py — Round 2 Optimization Research STRICTLY inside IS + VAL (<= 2025-06-30).
ZERO VAULT PEEKING! Read-only reuse of R1 PIT & NameConsensus caches for speed.
Tests:
  1. Smoothness plateau of entry min liquidity (amt >= 3000w..8000w) on IS & VAL
  2. Stagnation early-slot release (Day 3 / Day 4 checks) vs X16_TP30_T16_60 vs X3_TP30_EXT8
  3. Gentle anti-trap penalties (price>=50 / 301) & within-day tie_h2 enhancements (lowprice_smallmv / hc_preann / same_dragon_char / no_ge50)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
R1_DIR = ROOT / "sim-portfolio/backtests_astock/rd_human_opt_20261203/e3_human_consensus"
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SRC_E3))
sys.path.insert(0, str(R1_DIR))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = R1_DIR / "_cache"
import e3h_name_consensus  # noqa: E402
e3h_name_consensus.CACHE_DIR = R1_DIR / "_cache"

from e3v3_eval import SPLIT_IS, SPLIT_VAL, eval_split_d15  # noqa: E402
from e3v3_scorecards import attach_eco_flags  # noqa: E402
from e3h_scorecards import attach_e3h_all  # noqa: E402


def sim_r2_exit(
    d: dict[str, Any], buy_ti: int, j: int,
    base_h: int = 5, ext_h: int = 8, ext_min_cum: float | None = 0.01, zt_cap_h: int = 13,
    tp_intra: float | None = 0.30, sl_close: float = -0.08,
    trail_arm: float | None = 0.16, trail_keep: float = 0.60,
    stag_day: int | None = None, stag_close_lt: float = 0.0, stag_peak_high_lt: float | None = None,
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
    max_pk_high = -1.0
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

        if np.isfinite(h_p):
            max_pk_high = max(max_pk_high, h_p / p_in - 1.0)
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
            if stag_day is not None and age == stag_day and cum < stag_close_lt:
                if stag_peak_high_lt is None or max_pk_high < stag_peak_high_lt:
                    ex_i, ex_px, rsn = tc, c_p, f"STAG_D{stag_day}"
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


def sim_r2_vec(df: pd.DataFrame, d: dict[str, Any], **kw: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    gs, exs, rsns = np.full(len(df), np.nan), np.full(len(df), -1, np.int32), []
    for i, r in enumerate(df.itertuples(index=False)):
        g, e, rn = sim_r2_exit(d, int(r.buy_ti), int(r.j), **kw)
        gs[i], exs[i] = g, e
        rsns.append(rn)
    return gs, exs, rsns


def fmt_iv(r: dict[str, Any]) -> str:
    ri, rv = r["IS_20_23"], r["VAL_24_25H1"]
    iv_n = ri["n_s1"] + rv["n_s1"]
    iv_wr = (ri["s1_wr_pct"] * ri["n_s1"] + rv["s1_wr_pct"] * rv["n_s1"]) / max(1, iv_n)
    iv_m = (ri["s1_mean_pct"] * ri["n_s1"] + rv["s1_mean_pct"] * rv["n_s1"]) / max(1, iv_n)
    return (
        f"IS:n={ri['n_s1']:2d} {ri['s1_mult']:5.2f}x ex3={ri['s1_ex3_mult']:4.2f}x wr={ri['s1_wr_pct']:4.1f}% m={ri['s1_mean_pct']:+5.2f}% | "
        f"VAL:n={rv['n_s1']:2d} {rv['s1_mult']:4.2f}x ex3={rv['s1_ex3_mult']:4.2f}x wr={rv['s1_wr_pct']:4.1f}% m={rv['s1_mean_pct']:+5.2f}% | "
        f"IV:n={iv_n:2d} {ri['s1_mult']*rv['s1_mult']:5.2f}x wr={iv_wr:4.1f}% m={iv_m:+5.2f}%"
    )


def main() -> None:
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = e3h_name_consensus.build_name_consensus_ctx(d, end_cutoff="2026-12-01")
    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    pre_m = (
        (df_iv["cand_amt_wan"] >= 3000.0) & (df_iv["float_mv_yi"] <= 90.0)
        & (df_iv["ret1_sig"].between(0.03, 0.18)) & (df_iv["r5_prev"] <= 0.20)
        & ((df_iv["vol_ma20_ratio"] >= 1.2) | (df_iv["vol_prev_ratio"] >= 1.2))
    )
    df_pre = attach_eco_flags(df_iv[pre_m].copy(), d)
    del df_iv
    trad = attach_e3h_all(df_pre[df_pre["eco_r10_pass"]].copy(), d, nc_ctx)
    del df_pre

    # Precompute exits on >=76 pool
    sup = trad[(trad["he_int"] >= 76) | (trad["hm_int"] >= 74) | (trad["elite_sc_int"] >= 78)].copy()
    exit_specs = {
        "X16_TP30_T16_60": dict(base_h=5, ext_h=8, ext_min_cum=0.01, tp_intra=0.30, trail_arm=0.16, trail_keep=0.60),
        "X3_TP30_EXT8": dict(base_h=5, ext_h=8, ext_min_cum=0.0, tp_intra=0.30, trail_arm=None),
        "S4_N2_X16": dict(base_h=5, ext_h=8, ext_min_cum=0.01, tp_intra=0.30, trail_arm=0.16, trail_keep=0.60, stag_day=4, stag_close_lt=0.0, stag_peak_high_lt=0.02),
        "S4_N1_X16": dict(base_h=5, ext_h=8, ext_min_cum=0.01, tp_intra=0.30, trail_arm=0.16, trail_keep=0.60, stag_day=4, stag_close_lt=0.0, stag_peak_high_lt=0.01),
        "S4_N2_X3": dict(base_h=5, ext_h=8, ext_min_cum=0.0, tp_intra=0.30, trail_arm=None, stag_day=4, stag_close_lt=0.0, stag_peak_high_lt=0.02),
        "S3_N2_X16": dict(base_h=5, ext_h=8, ext_min_cum=0.01, tp_intra=0.30, trail_arm=0.16, trail_keep=0.60, stag_day=3, stag_close_lt=-0.02, stag_peak_high_lt=0.02),
        "X16_EXT2": dict(base_h=5, ext_h=8, ext_min_cum=0.02, tp_intra=0.30, trail_arm=0.16, trail_keep=0.60),
        "X4_T12_65": dict(base_h=5, ext_h=8, ext_min_cum=0.02, tp_intra=0.30, trail_arm=0.12, trail_keep=0.65),
        "X20_T18_65": dict(base_h=5, ext_h=8, ext_min_cum=0.01, tp_intra=0.30, trail_arm=0.18, trail_keep=0.65),
    }
    for nm, kw in exit_specs.items():
        sup[f"g_{nm}"], sup[f"ex_{nm}"], _ = sim_r2_vec(sup, d, **kw)

    pds_iv = [SPLIT_IS, SPLIT_VAL]
    yr_pds = [
        ("2020H2", "2020-08-24", "2020-12-31", False), ("2021", "2021-01-01", "2021-12-31", False),
        ("2022", "2022-01-01", "2022-12-31", False), ("2023", "2023-01-01", "2023-12-31", False),
        ("2024_ex924", "2024-01-01", "2024-12-31", True), ("2025H1", "2025-01-01", "2025-06-30", False),
    ]

    print("=== 1. Liquidity Floor Plateau on SC_H_ELITE >= 82 (IS & VAL ONLY) ===")
    he_base = sup[(sup["he_int"] >= 82) & (sup["d12_zb20_rate"] > 0.001) & sup["eco_r10_pass"]].copy()
    for rl in ("X16_TP30_T16_60", "X3_TP30_EXT8"):
        print(f"  -- Exit = {rl} --")
        for amin in (3000.0, 4500.0, 5000.0, 5500.0, 6000.0, 6500.0, 7000.0, 8000.0):
            r = eval_split_d15(he_base[he_base["cand_amt_wan"] >= amin], d, f"g_{rl}", f"ex_{rl}", rk_col="he_score", bps_list=(50,), periods=pds_iv)["50bps"]
            print(f"    amt>={int(amin):4d}w | {fmt_iv(r)}")

    print("\n=== 1B. Liquidity Floor Plateau on SC_H_MAIN >= 78 (IS & VAL ONLY) ===")
    hm_base = sup[(sup["hm_int"] >= 78) & sup["eco_v3_pass"] & sup["clean_main"]].copy()
    for rl in ("X3_TP30_EXT8", "X16_TP30_T16_60"):
        print(f"  -- Main Exit = {rl} --")
        for amin in (3000.0, 5000.0, 5500.0, 6000.0, 6500.0, 7000.0):
            r = eval_split_d15(hm_base[hm_base["cand_amt_wan"] >= amin], d, f"g_{rl}", f"ex_{rl}", rk_col="hm_score", bps_list=(50,), periods=pds_iv)["50bps"]
            print(f"    amt>={int(amin):4d}w | {fmt_iv(r)}")

    print("\n=== 2. Exit Tree + Stagnation Cut on amt>=6000w Pool (IS & VAL ONLY) ===")
    he60 = he_base[he_base["cand_amt_wan"] >= 6000.0].copy()
    for nm in exit_specs:
        r = eval_split_d15(he60, d, f"g_{nm}", f"ex_{nm}", rk_col="he_score", bps_list=(50,), periods=pds_iv + yr_pds)["50bps"]
        yr_s = " | ".join(f"{yn}:n={r[yn]['n_s1']}/{r[yn]['s1_mult']:.2f}x" for yn, _, _, _ in yr_pds)
        print(f"  {nm:16s} | {fmt_iv(r)}")
        print(f"     Yrs: {yr_s}")

    print("\n=== 3. Gentle Anti-Trap Penalties & tie_h2 on amt>=6000w (IS & VAL ONLY) ===")
    sub60 = sup[(sup["cand_amt_wan"] >= 6000.0) & (sup["d12_zb20_rate"] > 0.001) & sup["eco_r10_pass"]].copy()
    # Recompute rank percentiles inside amt>=6000w filtered pool!
    rk_fmv = sub60.groupby("buy_ti")["d4_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_clv = sub60.groupby("buy_ti")["d3_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = sub60.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_ac = sub60.groupby("buy_ti")["d14_int_anti_crowd_x_acc_x_smallrfm"].rank(pct=True, ascending=True).fillna(0.5)
    b_lps = (sub60["n1_lowprice_x_smallmv"] > 0.5).astype(float)
    b_hc = ((sub60["n4_hc_preann_high_growth"] > 0.5) | (sub60["n4_hc_earn_x_hot"] > 0.5)).astype(float)
    b_drg = (sub60["n2_name_same_first_char_dragon"] > 0.5).astype(float)
    b_nop50 = (sub60["d4_close_raw"] < 50.0).astype(float)

    sub60["t_h1"] = 0.01 * (0.40 * rk_fmv + 0.30 * rk_clv + 0.15 * rk_eff + 0.15 * rk_ac)
    sub60["t_h2a"] = 0.01 * (0.30 * rk_fmv + 0.25 * rk_clv + 0.15 * rk_eff + 0.10 * rk_ac + 0.08 * b_lps + 0.05 * b_hc + 0.04 * b_drg + 0.03 * b_nop50)
    sub60["t_h2b"] = 0.01 * (0.35 * rk_fmv + 0.25 * rk_clv + 0.15 * rk_eff + 0.10 * rk_ac + 0.07 * b_lps + 0.04 * b_hc + 0.04 * b_drg)
    sub60["t_h2c"] = 0.01 * (0.35 * rk_fmv + 0.25 * rk_clv + 0.12 * rk_eff + 0.13 * rk_ac + 0.05 * b_lps + 0.05 * b_hc + 0.05 * b_nop50)

    # Penalty variations on he_int:
    p_orig = sub60["he_int"]
    p_nop50_m2 = np.clip(p_orig + np.where(sub60["d4_close_raw"] >= 50.0, -2, 0), 0, 100)
    p_no301_m2 = np.clip(p_orig + np.where(sub60["n1_is_chinext_301"] > 0.5, -2, 0), 0, 100)
    p_both_m2 = np.clip(p_orig + np.where(sub60["d4_close_raw"] >= 50.0, -2, 0) + np.where(sub60["n1_is_chinext_301"] > 0.5, -2, 0), 0, 100)
    p_both_m3_m2 = np.clip(p_orig + np.where(sub60["d4_close_raw"] >= 50.0, -3, 0) + np.where(sub60["n1_is_chinext_301"] > 0.5, -2, 0), 0, 100)

    tests = [
        ("orig_he>=82 + t_h1", p_orig >= 82, p_orig.astype(float) + sub60["t_h1"], "X16_TP30_T16_60"),
        ("orig_he>=82 + t_h2a", p_orig >= 82, p_orig.astype(float) + sub60["t_h2a"], "X16_TP30_T16_60"),
        ("orig_he>=82 + t_h2b", p_orig >= 82, p_orig.astype(float) + sub60["t_h2b"], "X16_TP30_T16_60"),
        ("orig_he>=82 + t_h2c", p_orig >= 82, p_orig.astype(float) + sub60["t_h2c"], "X16_TP30_T16_60"),
        ("orig_he>=82 + t_h2a (X3)", p_orig >= 82, p_orig.astype(float) + sub60["t_h2a"], "X3_TP30_EXT8"),
        ("nop50(-2)>=82 + t_h1", p_nop50_m2 >= 82, p_nop50_m2.astype(float) + sub60["t_h1"], "X16_TP30_T16_60"),
        ("nop50(-2)>=82 + t_h2a", p_nop50_m2 >= 82, p_nop50_m2.astype(float) + sub60["t_h2a"], "X16_TP30_T16_60"),
        ("no301(-2)>=82 + t_h1", p_no301_m2 >= 82, p_no301_m2.astype(float) + sub60["t_h1"], "X16_TP30_T16_60"),
        ("both(-2,-2)>=82 + t_h1", p_both_m2 >= 82, p_both_m2.astype(float) + sub60["t_h1"], "X16_TP30_T16_60"),
        ("both(-2,-2)>=82 + t_h2a", p_both_m2 >= 82, p_both_m2.astype(float) + sub60["t_h2a"], "X16_TP30_T16_60"),
        ("both(-3,-2)>=82 + t_h2a", p_both_m3_m2 >= 82, p_both_m3_m2.astype(float) + sub60["t_h2a"], "X16_TP30_T16_60"),
        ("orig_he>=82+~p50_gate+t_h2a", (p_orig >= 82) & (sub60["d4_close_raw"] < 50.0), p_orig.astype(float) + sub60["t_h2a"], "X16_TP30_T16_60"),
        ("orig_he>=82+~301_gate+t_h2a", (p_orig >= 82) & (sub60["n1_is_chinext_301"] < 0.5), p_orig.astype(float) + sub60["t_h2a"], "X16_TP30_T16_60"),
        ("orig_he>=82+no301p50+t_h2a", (p_orig >= 82) & (sub60["d4_close_raw"] < 50.0) & (sub60["n1_is_chinext_301"] < 0.5), p_orig.astype(float) + sub60["t_h2a"], "X16_TP30_T16_60"),
    ]
    for lbl, msk, rks, rl in tests:
        w = sub60[msk].copy()
        w["_rk"] = rks[msk]
        r = eval_split_d15(w, d, f"g_{rl}", f"ex_{rl}", rk_col="_rk", bps_list=(50,), periods=pds_iv + yr_pds)["50bps"]
        yr_s = " | ".join(f"{yn}:n={r[yn]['n_s1']}/{r[yn]['s1_mult']:.2f}x" for yn, _, _, _ in yr_pds)
        print(f"  {lbl:28s} | {fmt_iv(r)}")
        print(f"     Yrs: {yr_s}")


if __name__ == "__main__":
    main()
