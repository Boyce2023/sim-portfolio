#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 2c: Strictly IS-Only (2016-2023) Species Architecture Refinement.
Goal: Unlock high-Sharpe/high-Calmar orthogonal Growth & Ballast designs strictly in IS
before touching any OOS (2024-2026) data.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CHALLENGER_DIR = Path(__file__).resolve().parent
if str(CHALLENGER_DIR) not in sys.path:
    sys.path.insert(0, str(CHALLENGER_DIR))

import a2_pool_sim as a2  # noqa: E402
import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import E6Config, S3PanelStore  # noqa: E402


def rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def eval_is(store, legs_df, diags_df, nav_df, csi_ret, cid):
    dates = store.dates_ev.astype(str)
    r = nav_df["ret"].to_numpy(np.float64)
    exp = nav_df["exposure"].to_numpy(np.float64)
    w_is = wc._window_stats(dates, r, csi_ret, exp, "2016-01-01", "2023-12-31")
    w_1617 = wc._window_stats(dates, r, csi_ret, exp, "2016-01-04", "2017-12-29")
    w_b18 = wc._window_stats(dates, r, csi_ret, exp, "2018-01-02", "2018-12-28")
    w_1921 = wc._window_stats(dates, r, csi_ret, exp, "2019-01-02", "2021-12-31")
    w_b22 = wc._window_stats(dates, r, csi_ret, exp, "2022-01-04", "2022-12-30")
    w_23 = wc._window_stats(dates, r, csi_ret, exp, "2023-01-03", "2023-12-29")
    n_par = int(len(diags_df)) if not diags_df.empty else 0
    wr = round(float((diags_df["blended_ret"] > 0).mean() * 100.0), 1) if n_par else 0.0
    hmed = float(diags_df["hold_days"].median()) if n_par else 0.0
    non_tmt = round(float((~legs_df.drop_duplicates("parent_trade_id")["sw1"].isin(["电子","计算机","通信","传媒"])).mean() * 100.0), 1) if not legs_df.empty else 100.0
    return {
        "config_id": cid, "n": n_par, "wr": wr, "hmed": hmed, "ntmt": non_tmt,
        "cagr": w_is["cagr_pct"], "ex": w_is["excess_cagr_pct"], "mdd": w_is["mdd_pct"],
        "calmar": w_is["calmar"], "sharpe": w_is["sharpe"], "exp": round(float(np.mean(exp)*100), 1),
        "e1617": w_1617["excess_cagr_pct"], "r18": w_b18["ret_pct"], "m18": w_b18["mdd_pct"],
        "e1921": w_1921["excess_cagr_pct"], "r22": w_b22["ret_pct"], "e23": w_23["excess_cagr_pct"],
    }


def main():
    t0 = time.perf_counter()
    sig = pd.read_parquet(CHALLENGER_DIR / "_cache_full" / "a2_pool_cache.parquet")
    sig_is = sig[sig["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    del sig
    gc.collect()

    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date="2023-12-31")
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date="2023-12-31")
    w10a = valves["std"]

    chx_t1 = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)
    c300_ab60_t1 = (mdf["dmp_csi300_ab60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)
    c300_bull_t1 = (mdf["gw_w8_csi300_gt20_gt60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)

    w_chx_w10a = np.minimum(chx_t1, w10a)
    # Tight clean asymmetric gates (avoid 2018 early weak market leak!)
    w_asym_c3bull_eq1 = np.where(chx_t1 > 0.5, w10a, np.where((c300_bull_t1 > 0.5) & (w10a >= 0.99), 0.5, 0.0))
    w_asym_c3bull_10 = np.where(chx_t1 > 0.5, w10a, np.where((c300_bull_t1 > 0.5) & (w10a >= 0.99), 1.0, 0.0))
    w_asym_c3ab60_eq1 = np.where(chx_t1 > 0.5, w10a, np.where((c300_ab60_t1 > 0.5) & (w10a >= 0.99), 0.5, 0.0))
    w_asym_c3bull_half = np.where(chx_t1 > 0.5, w10a, np.where((c300_bull_t1 > 0.5) & (w10a >= 0.5), 0.5, 0.0))

    e6 = E6Config(mode="E6_STAGED_V4", max_hold_days=120, enable_ma60_floor=False, one_way_bps=30.0)
    def rk(col):
        return sig_is[f"rk_{col}"].to_numpy(np.float64) if f"rk_{col}" in sig_is else sig_is[col].to_numpy(np.float64)
    def mean_rk(cols):
        return np.mean([rk(c) for c in cols], axis=0)

    amt20 = sig_is["amt20_yi"].to_numpy(np.float64)
    pm_cnt = sig_is["top50_pm_cnt"].fillna(0).to_numpy(np.float64)
    ff = sig_is["is_fresh_face_pit"].fillna(0).to_numpy(np.float64)
    dd2y = sig_is["dd_2y_recent"].to_numpy(np.float64)
    dh250 = rk("dh250")

    rows = []
    # Anchor
    bd0 = a2.build_by_day_from_scores(sig_is, store, sig_is["score_w567a"].to_numpy(np.float64), ks_mode="HYGIENE_4")
    l0, d0, n0 = a2.simulate_dual_species_portfolio(store, bd0, None, a2.DualSpeciesPolicy("ANCHOR_W567A", e6, max_g_slots=5, max_b_slots=0, g_slot_alloc=0.2, b_slot_alloc=0.0, g_entry_weight_vec=w_chx_w10a))
    rows.append(eval_is(store, l0, d0, n0, csi_ret, "ANCHOR_W567A"))

    # --- Species 1 (Growth/NewFace) IS Refinements ---
    nf_soft = 0.08 * (((pm_cnt >= 1) & (pm_cnt <= 5)).astype(float) + 0.5 * (ff > 0.5)) - 0.15 * (amt20 >= 15.0) - 0.10 * (pm_cnt >= 12)
    g6_core = mean_rk(["a1_pre_anti_decel_health", "a7_a1a6_gm_turn_x_peg1", "a6_g2_minus_ps_spread", "a3_pm_anti_crowd_decay", "b1_glb_33_corr60_us_cn", "b5_m67_wp_pct3y_x_bkt_rs"])
    g_specs = {
        "G_A_6F_NF": (g6_core + nf_soft, None),
        "G_B_6F_NF_DH": (0.80 * g6_core + 0.20 * dh250 + nf_soft, None),
        "G_C_6F_BRK_S69": (mean_rk(["a1_pre_anti_decel_health", "a7_a1a6_gm_turn_x_peg1", "a6_g2_minus_ps_spread", "a3_pm_anti_crowd_decay", "b1_glb_33_corr60_us_cn", "b5_m67_wp_pct3y_x_bkt_rs", "b7_s69_nl10y_x_r90_lowvol", "b5_m53_cx_bull_x_amt_sweet_x_r60"]) + nf_soft, None),
        "G_D_4F_FOCUSED": (mean_rk(["a1_pre_anti_decel_health", "a3_pm_anti_crowd_decay", "b1_glb_33_corr60_us_cn", "b5_m67_wp_pct3y_x_bkt_rs", "b7_s69_nl10y_x_r90_lowvol"]) + 0.20 * dh250 + nf_soft, None),
        "G_E_FOCUSED_NODH": (mean_rk(["a1_pre_anti_decel_health", "a7_a1a6_gm_turn_x_peg1", "a3_pm_anti_crowd_decay", "b1_glb_33_corr60_us_cn", "b7_s69_nl10y_x_r90_lowvol", "b5_m53_cx_bull_x_amt_sweet_x_r60"]) + nf_soft, None),
        "G_F_LT15_HYBRID": (mean_rk(["a1_pre_anti_decel_health", "a7_a1a6_gm_turn_x_peg1", "a3_pm_anti_crowd_decay", "b1_glb_33_corr60_us_cn", "b5_m67_wp_pct3y_x_bkt_rs", "b7_s69_nl10y_x_r90_lowvol"]) + 0.15 * dh250 + 0.08 * ((pm_cnt >= 1) & (pm_cnt <= 5)), amt20 < 15.0),
    }
    for cid, (sc, msk) in g_specs.items():
        bd = a2.build_by_day_from_scores(sig_is, store, sc, ks_mode="HYGIENE_4", row_mask=msk)
        l, d, n = a2.simulate_dual_species_portfolio(store, bd, None, a2.DualSpeciesPolicy(cid, e6, max_g_slots=5, max_b_slots=0, g_slot_alloc=0.2, b_slot_alloc=0.0, g_entry_weight_vec=w_chx_w10a))
        rows.append(eval_is(store, l, d, n, csi_ret, cid))

    # --- Species 2 (Ballast/Wave2/FCF + Trend Leadership) IS Refinements ---
    b_core_base = mean_rk(["a4_sfcf40_all_weather_ballast", "a6_ev_gp_order_adj", "a4_div_clean_non_cyc_peak", "b5_m74_rd029_s2_x_bkt_rs", "b7_s18_bell_trn_sw2_orth", "a3_nw44_wave2_cont_soft"])
    b_trend_base = mean_rk(["a4_sfcf40_all_weather_ballast", "a6_ev_gp_order_adj", "a4_sw2_rev_share", "b5_m74_rd029_s2_x_bkt_rs", "b5_m51_amt_bell_continuous_x_trend", "b7_s70_nl10y_x_is_quad_bell", "b6_s33_lockup_trend_vs_crowd", "a3_nw44_wave2_cont_soft"])
    w2_tilt = 0.10 * (rk("s3nw23") - 0.5) + 0.06 * ((dd2y >= 0.15) & (dd2y < 0.45)) - 0.12 * (dd2y >= 0.50)

    b_specs = {
        "B_A_TREND8_SYM": (b_trend_base + w2_tilt, w_chx_w10a),
        "B_B_TREND8_DH_SYM": (0.80 * b_trend_base + 0.20 * dh250 + w2_tilt, w_chx_w10a),
        "B_C_COMPACT6_SYM": (mean_rk(["a4_sfcf40_all_weather_ballast", "a6_ev_gp_order_adj", "b5_m74_rd029_s2_x_bkt_rs", "b7_s70_nl10y_x_is_quad_bell", "b6_s33_lockup_trend_vs_crowd", "a3_nw44_wave2_cont_soft"]) + 0.15 * dh250 + w2_tilt, w_chx_w10a),
        "B_D_W2DIV_SYM": (mean_rk(["a4_sfcf40_all_weather_ballast", "a4_div_clean_non_cyc_peak", "a4_sw2_rev_share", "a6_ev_gp_order_adj", "b5_m51_amt_bell_continuous_x_trend", "b7_s70_nl10y_x_is_quad_bell", "a3_nw44_wave2_cont_soft"]) + 0.15 * dh250 + w2_tilt, w_chx_w10a),
        # Asymmetric gate tests on B_B & B_D
        "B_B_C3BULL_EQ1_HALF": (0.80 * b_trend_base + 0.20 * dh250 + w2_tilt, w_asym_c3bull_eq1),
        "B_B_C3BULL_EQ1_FULL": (0.80 * b_trend_base + 0.20 * dh250 + w2_tilt, w_asym_c3bull_10),
        "B_B_C3AB60_EQ1_HALF": (0.80 * b_trend_base + 0.20 * dh250 + w2_tilt, w_asym_c3ab60_eq1),
        "B_B_C3BULL_HALF": (0.80 * b_trend_base + 0.20 * dh250 + w2_tilt, w_asym_c3bull_half),
        "B_D_C3BULL_EQ1_HALF": (mean_rk(["a4_sfcf40_all_weather_ballast", "a4_div_clean_non_cyc_peak", "a4_sw2_rev_share", "a6_ev_gp_order_adj", "b5_m51_amt_bell_continuous_x_trend", "b7_s70_nl10y_x_is_quad_bell", "a3_nw44_wave2_cont_soft"]) + 0.15 * dh250 + w2_tilt, w_asym_c3bull_eq1),
    }
    for cid, (sc, wv) in b_specs.items():
        bd = a2.build_by_day_from_scores(sig_is, store, sc, ks_mode="HYGIENE_4")
        l, d, n = a2.simulate_dual_species_portfolio(store, None, bd, a2.DualSpeciesPolicy(cid, e6, max_g_slots=0, max_b_slots=5, g_slot_alloc=0.0, b_slot_alloc=0.2, b_entry_weight_vec=wv))
        rows.append(eval_is(store, l, d, n, csi_ret, cid))

    # Top Dual IS Combos (3G+2B, 2G+3B, 3G+3B)
    for g_name in ["G_C_6F_BRK_S69", "G_B_6F_NF_DH"]:
        bd_g = a2.build_by_day_from_scores(sig_is, store, g_specs[g_name][0], ks_mode="HYGIENE_4")
        for b_name in ["B_B_TREND8_DH_SYM", "B_D_W2DIV_SYM"]:
            bd_b = a2.build_by_day_from_scores(sig_is, store, b_specs[b_name][0], ks_mode="HYGIENE_4")
            for tag, mg, mb, ga, ba, bw in [
                (f"{g_name[:3]}+{b_name[:3]}_3G2B_SYM", 3, 2, 0.2, 0.2, w_chx_w10a),
                (f"{g_name[:3]}+{b_name[:3]}_2G3B_SYM", 2, 3, 0.2, 0.2, w_chx_w10a),
                (f"{g_name[:3]}+{b_name[:3]}_3G3B_SYM", 3, 3, 1.0/6, 1.0/6, w_chx_w10a),
                (f"{g_name[:3]}+{b_name[:3]}_3G2B_C3B", 3, 2, 0.2, 0.2, w_asym_c3bull_eq1),
                (f"{g_name[:3]}+{b_name[:3]}_2G3B_C3B", 2, 3, 0.2, 0.2, w_asym_c3bull_eq1),
            ]:
                pol = a2.DualSpeciesPolicy(tag, e6, max_g_slots=mg, max_b_slots=mb, g_slot_alloc=ga, b_slot_alloc=ba, g_entry_weight_vec=w_chx_w10a, b_entry_weight_vec=bw)
                l, d, n = a2.simulate_dual_species_portfolio(store, bd_g, bd_b, pol)
                rows.append(eval_is(store, l, d, n, csi_ret, tag))

    out = pd.DataFrame(rows)
    out.to_csv(CHALLENGER_DIR / "_step2c_is_refined.csv", index=False)
    print(out.to_string(index=False))
    print(f"Elapsed: {time.perf_counter()-t0:.1f}s | Peak RSS: {rss_mb():.1f} MB")


if __name__ == "__main__":
    main()
