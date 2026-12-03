#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Quick IS+VAL check of pure clean SC_H_ELITE & SC_H_MAIN lock candidates (zero VAULT peeking)."""
from __future__ import annotations

import sys
from pathlib import Path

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

from e3v3_eval import eval_split_d15  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600, eval_monotonicity_3split  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus  # noqa: E402
from refine_step3_iv import base_entry_mask, sim_vec_custom  # noqa: E402
from check_iv_lock import yr_periods_iv  # noqa: E402


def main() -> None:
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")
    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    df_iv = attach_eco_flags(df_iv, d)
    trad = compute_sc_v3_elite600(compute_sc_v3_deinf600(df_iv[base_entry_mask(df_iv, 3000.0)].copy()))
    trad, _ = enrich_name_consensus(trad, d, nc_ctx)

    rk_sm_fmv = trad.groupby("buy_ti")["d4_fmv_yi"].rank(pct=True, ascending=False).fillna(0.5)
    rk_clv = trad.groupby("buy_ti")["d3_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_eff = trad.groupby("buy_ti")["d9_ret_per_turn_x_clv"].rank(pct=True, ascending=True).fillna(0.5)
    rk_acacc = trad.groupby("buy_ti")["d14_int_anti_crowd_x_acc_x_smallrfm"].rank(pct=True, ascending=True).fillna(0.5)
    trad["tie_h1"] = 0.01 * (0.40 * rk_sm_fmv + 0.30 * rk_clv + 0.15 * rk_eff + 0.15 * rk_acacc)

    has_hc = ((trad["n4_hc_preann_high_growth"] > 0.5) | (trad["n4_hc_earn_x_hot"] > 0.5) | (trad["d13_fn_pos_cat_3d"] >= 1.0))
    veto_pen = (
        np.where(trad["d10_real_turn_pct"] >= 25.0, -8, 0)
        + np.where(trad["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0)
        + np.where(trad["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
    )
    # Variant C1: Pure Veto + HC(>=80 +2)
    trad["hec1_int"] = np.clip(trad["elite_sc_int"] + veto_pen + np.where((trad["elite_sc_int"] >= 80) & has_hc, 2, 0), 0, 100).astype(int)
    # Variant C2: Pure Veto + HC(>=80 +2) + lowprice_smallmv(>=80 +1) - high_ge50(-2)
    trad["hec2_int"] = np.clip(
        trad["elite_sc_int"] + veto_pen
        + np.where(trad["d4_close_raw"] >= 50.0, -2, 0)
        + np.where((trad["elite_sc_int"] >= 80) & has_hc, 2, 0)
        + np.where((trad["elite_sc_int"] >= 80) & (trad["n1_lowprice_x_smallmv"] > 0.5), 1, 0),
        0, 100
    ).astype(int)
    # Variant C3: Pure Veto ONLY (-8/-6/-5, zero threshold stretch) + tie_h1 (plus HC inside tie_h2!)
    trad["hec3_int"] = np.clip(trad["elite_sc_int"] + veto_pen, 0, 100).astype(int)
    # Mainline M2: V3_DEINF + veto_pen + 301(-2) + price>=50(-3) + kpl(-2) + HC(>=76 +2) + same_char_dragon(+1 if >=76? No test pure veto + 301/p50)
    trad["hm_int"] = np.clip(
        trad["sc_int"] + veto_pen
        + np.where(trad["d5_kpl_add_20d"] > 0.5, -2, 0)
        + np.where(trad["d4_close_raw"] >= 50.0, -3, 0)
        + np.where(trad["n1_is_chinext_301"] > 0.5, -2, 0)
        + np.where((trad["sc_int"] >= 76) & has_hc, 2, 0),
        0, 100
    ).astype(int)

    for c in ("hec1", "hec2", "hec3", "hm"):
        trad[f"{c}_t1"] = trad[f"{c}_int"].astype(float) + trad["tie_h1"]

    sup = trad[(trad["sc_int"] >= 74) | (trad["elite_sc_int"] >= 78) | (trad["hec2_int"] >= 78) | (trad["hm_int"] >= 76)].copy()
    exits = {
        "E11_TP15_EXT8": dict(base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.15, sl_close=-0.08, trail_arm=None),
        "X3_TP30_EXT8": dict(base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=None),
        "X16_TP30_T16_60": dict(base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60),
    }
    for enm, kw in exits.items():
        sup[f"g_{enm}"], sup[f"ex_{enm}"], _ = sim_vec_custom(sup, d, **kw)

    zb_ok = sup["d12_zb20_rate"] > 0.001
    pds = yr_periods_iv()
    rows = [
        ("HEC1>=82 + X3", (sup["hec1_int"] >= 82) & zb_ok, "X3_TP30_EXT8", "hec1_t1"),
        ("HEC1>=82 + X16", (sup["hec1_int"] >= 82) & zb_ok, "X16_TP30_T16_60", "hec1_t1"),
        ("HEC1>=84 + X3", (sup["hec1_int"] >= 84) & zb_ok, "X3_TP30_EXT8", "hec1_t1"),
        ("HEC1>=84 + X16", (sup["hec1_int"] >= 84) & zb_ok, "X16_TP30_T16_60", "hec1_t1"),
        ("HEC2>=82 + X3", (sup["hec2_int"] >= 82) & zb_ok, "X3_TP30_EXT8", "hec2_t1"),
        ("HEC2>=82 + X16", (sup["hec2_int"] >= 82) & zb_ok, "X16_TP30_T16_60", "hec2_t1"),
        ("HEC2>=84 + X3", (sup["hec2_int"] >= 84) & zb_ok, "X3_TP30_EXT8", "hec2_t1"),
        ("HEC2>=84 + X16", (sup["hec2_int"] >= 84) & zb_ok, "X16_TP30_T16_60", "hec2_t1"),
        ("HEC3>=82 (Veto) + X3", (sup["hec3_int"] >= 82) & zb_ok, "X3_TP30_EXT8", "hec3_t1"),
        ("HEC3>=82 (Veto) + X16", (sup["hec3_int"] >= 82) & zb_ok, "X16_TP30_T16_60", "hec3_t1"),
        ("HEC3>=84 (Veto) + X3", (sup["hec3_int"] >= 84) & zb_ok, "X3_TP30_EXT8", "hec3_t1"),
        ("HEC3>=84 (Veto) + X16", (sup["hec3_int"] >= 84) & zb_ok, "X16_TP30_T16_60", "hec3_t1"),
        ("HM>=77 + X16", (sup["hm_int"] >= 77) & sup["eco_v3_pass"], "X16_TP30_T16_60", "hm_t1"),
        ("HM>=78 + X16", (sup["hm_int"] >= 78) & sup["eco_v3_pass"], "X16_TP30_T16_60", "hm_t1"),
    ]
    for nm, msk, rl, rkc in rows:
        res = eval_split_d15(sup[msk], d, f"g_{rl}", f"ex_{rl}", rk_col=rkc, bps_list=(50,), periods=pds)["50bps"]
        ri, rv = res["IS_20_23"], res["VAL_24_25H1"]
        yr_str = " | ".join(f"{yn}:n={res[yn]['n_s1']}/{res[yn]['s1_mult']:.2f}x({res[yn]['s1_wr_pct']:.0f}%)" for yn in ["Y2020H2", "Y2021", "Y2022", "Y2023", "Y2024_ex924", "Y2025H1"])
        iv_wr = (ri["s1_wr_pct"] * ri["n_s1"] + rv["s1_wr_pct"] * rv["n_s1"]) / max(1, ri["n_s1"] + rv["n_s1"])
        iv_m = (ri["s1_mean_pct"] * ri["n_s1"] + rv["s1_mean_pct"] * rv["n_s1"]) / max(1, ri["n_s1"] + rv["n_s1"])
        print(f"  {nm:24s} | IS={ri['s1_mult']:4.2f}x(n={ri['n_s1']:2d},wr={ri['s1_wr_pct']:4.1f}%,m={ri['s1_mean_pct']:+5.2f}%) VAL={rv['s1_mult']:4.2f}x(n={rv['n_s1']:2d},wr={rv['s1_wr_pct']:4.1f}%,m={rv['s1_mean_pct']:+5.2f}%) | IV:{ri['s1_mult']*rv['s1_mult']:5.2f}x wr={iv_wr:4.1f}% m={iv_m:+5.2f}%")
        print(f"     Yrs: {yr_str}")


if __name__ == "__main__":
    main()
