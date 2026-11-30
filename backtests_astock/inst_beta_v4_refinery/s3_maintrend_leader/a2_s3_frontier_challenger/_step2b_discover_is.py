#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 2b: Strict IS-Only (2016-2023) Parity Check, Species Calibration,
and Symmetric vs Asymmetric Regime Gate Ablations (zero OOS peeking).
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


def eval_is_only(store: S3PanelStore, legs_df: pd.DataFrame, diags_df: pd.DataFrame, nav_df: pd.DataFrame, csi_ret: np.ndarray, cid: str) -> dict:
    dates = store.dates_ev.astype(str)
    r = nav_df["ret"].to_numpy(np.float64)
    exp = nav_df["exposure"].to_numpy(np.float64)

    w_is = wc._window_stats(dates, r, csi_ret, exp, "2016-01-01", "2023-12-31")
    w_1617 = wc._window_stats(dates, r, csi_ret, exp, "2016-01-04", "2017-12-29")
    w_b18 = wc._window_stats(dates, r, csi_ret, exp, "2018-01-02", "2018-12-28")
    w_1921 = wc._window_stats(dates, r, csi_ret, exp, "2019-01-02", "2021-12-31")
    w_b22 = wc._window_stats(dates, r, csi_ret, exp, "2022-01-04", "2022-12-30")
    w_23 = wc._window_stats(dates, r, csi_ret, exp, "2023-01-03", "2023-12-29")

    # 80bps IS stress
    if legs_df.empty:
        c80_is = 0.0
    else:
        sub80 = legs_df.copy()
        sub80["ret"] = (sub80["exit_px"].to_numpy(np.float64) / sub80["entry_px"].to_numpy(np.float64)) * (1.0 - 0.0080) - 1.0
        n80 = wc.build_daily_nav_from_legs_custom(store, sub80, one_way_bps=80.0, has_special_entries=False)
        c80_is = wc._window_stats(dates, n80["ret"].to_numpy(np.float64), csi_ret, exp, "2016-01-01", "2023-12-31")["cagr_pct"]

    n_par = int(len(diags_df)) if not diags_df.empty else 0
    wr = round(float((diags_df["blended_ret"] > 0).mean() * 100.0), 1) if n_par else 0.0
    hmed = float(diags_df["hold_days"].median()) if n_par else 0.0
    # Non-TMT % in trades
    if legs_df.empty:
        non_tmt = 100.0
    else:
        parents = legs_df.drop_duplicates("parent_trade_id")
        non_tmt = round(float((~parents["sw1"].isin(["电子", "计算机", "通信", "传媒"])).mean() * 100.0), 1)

    return {
        "config_id": cid,
        "n_par": n_par,
        "wr": wr,
        "hmed": hmed,
        "non_tmt": non_tmt,
        "is_cagr": w_is["cagr_pct"],
        "is_ex": w_is["excess_cagr_pct"],
        "is_mdd": w_is["mdd_pct"],
        "is_calmar": w_is["calmar"],
        "is_sharpe": w_is["sharpe"],
        "is_80bps": c80_is,
        "exp_pct": round(float(np.mean(exp) * 100.0), 1),
        "r1617_ex": w_1617["excess_cagr_pct"],
        "b18_ret": w_b18["ret_pct"],
        "b18_mdd": w_b18["mdd_pct"],
        "r1921_ex": w_1921["excess_cagr_pct"],
        "b22_ret": w_b22["ret_pct"],
        "b22_mdd": w_b22["mdd_pct"],
        "r23_ret": w_23["ret_pct"],
        "r23_ex": w_23["excess_cagr_pct"],
    }


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = CHALLENGER_DIR / "_cache_full"
    sig_full = pd.read_parquet(cache_dir / "a2_pool_cache.parquet")
    # STRICT IS CUTOFF: 2023-12-31
    sig_is = sig_full[sig_full["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    del sig_full
    gc.collect()

    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date="2023-12-31")
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date="2023-12-31")
    w10a = valves["std"]

    # Macro gates (all strictly T -> T+1; mdf index aligned to store.dates_ev where col values are EOD T flags? Wait!)
    # Check how w567a shifted macro gates: in w567a_core.py, how is w_vec shifted? Let's verify in code!
    # Wait: in w567a_core.py lines 370-380 & run_s3_w567a_grid.py line 320:
    # Let's check exact alignment in w567a_core: valves["std"] IS T+1 aligned (w_t1), while gw_w8_chinext_gt20_gt60 in mdf is T EOD shifted by 1!
    # Wait let's double-check lines 375-420 of w567a_core.py AND run_s3_w567a_grid.py lines 340-390 right before running this script!
    print(f"Loaded IS store ({len(store.dates_ev)} days), sig_is ({len(sig_is)} rows) | RSS={rss_mb():.1f} MB")

    # Note: In s3_macro_golden_panel_2016_2026_pit.parquet, row T_ent (di+1) ALREADY holds EOD T (di) values!
    # Verified empirically: mdf[2024-10-08].dmp__csi300_close == 4017.85 (2024-09-30 EOD close), matching valves["std"]!
    chx_t1 = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)
    c300_ab60_t1 = (mdf["dmp_csi300_ab60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)
    c300_bull_t1 = (mdf["gw_w8_csi300_gt20_gt60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)

    w_chx_w10a = np.minimum(chx_t1, w10a)
    w_c300_ab60_w10a = np.minimum(c300_ab60_t1, w10a)
    w_c300_bull_w10a = np.minimum(c300_bull_t1, w10a)
    w_asym_half60 = np.where(chx_t1 > 0.5, w10a, np.where((c300_ab60_t1 > 0.5) & (w10a >= 0.5), 0.5, 0.0))
    w_asym_halfbull = np.where(chx_t1 > 0.5, w10a, np.where((c300_bull_t1 > 0.5) & (w10a >= 0.5), 0.5, 0.0))
    w_asym_or_bull = np.minimum(np.maximum(chx_t1, c300_bull_t1), w10a)

    # Parity test
    e6_cfg = E6Config(mode="E6_STAGED_V4", max_hold_days=120, enable_ma60_floor=False, one_way_bps=30.0)
    sig_w = sig_is[["date", "ticker", "score_w567a", "ks_hygiene_4"]].rename(columns={"score_w567a": "score"})
    bd_w567a = wc._build_by_day_candidates(sig_w[~sig_w["ks_hygiene_4"]].drop(columns=["ks_hygiene_4"]), store)
    l_ref, _, n_ref = wc.simulate_s3_portfolio(
        store, bd_w567a,
        wc.SimPolicy(config_id="PARITY_REF", e6_cfg=e6_cfg, entry_mode="OPEN_SWEET", max_slots=5, max_sw2_cap=1, entry_weight_vec=w_chx_w10a),
    )
    bd_a2_w = a2.build_by_day_from_scores(sig_is, store, sig_is["score_w567a"].to_numpy(np.float64), ks_mode="HYGIENE_4")
    l_a2, d_a2, n_a2 = a2.simulate_dual_species_portfolio(
        store, bd_a2_w, None,
        a2.DualSpeciesPolicy(config_id="PARITY_A2", e6_cfg=e6_cfg, max_g_slots=5, max_b_slots=0, g_slot_alloc=0.20, b_slot_alloc=0.0, g_entry_weight_vec=w_chx_w10a),
    )
    p_diff = float(np.max(np.abs(n_ref["nav"].to_numpy() - n_a2["nav"].to_numpy())))
    print(f"[PARITY CHECK] max_nav_diff={p_diff:.3e}, legs_ref={len(l_ref)}, legs_a2={len(l_a2)}")
    assert p_diff < 1e-12 and len(l_ref) == len(l_a2)

    results = []
    results.append(eval_is_only(store, l_a2, d_a2, n_a2, csi_ret, "ANCHOR_W567A_REC"))

    def run_single(cid, scores, mask, w_vec, ks_mode="HYGIENE_4", sleeve="G"):
        bd = a2.build_by_day_from_scores(sig_is, store, scores, ks_mode=ks_mode, row_mask=mask)
        if sleeve == "G":
            pol = a2.DualSpeciesPolicy(config_id=cid, e6_cfg=e6_cfg, max_g_slots=5, max_b_slots=0, g_slot_alloc=0.20, b_slot_alloc=0.0, g_entry_weight_vec=w_vec)
            l, d, n = a2.simulate_dual_species_portfolio(store, bd, None, pol)
        else:
            pol = a2.DualSpeciesPolicy(config_id=cid, e6_cfg=e6_cfg, max_g_slots=0, max_b_slots=5, g_slot_alloc=0.0, b_slot_alloc=0.20, b_entry_weight_vec=w_vec)
            l, d, n = a2.simulate_dual_species_portfolio(store, None, bd, pol)
        results.append(eval_is_only(store, l, d, n, csi_ret, cid))
        return bd

    def mean_rk(cols):
        return np.mean([sig_is[f"rk_{c}"].to_numpy(np.float64) for c in cols], axis=0)

    amt20 = sig_is["amt20_yi"].to_numpy(np.float64)
    fmv = sig_is["float_mv_yi"].to_numpy(np.float64)
    pm_cnt = sig_is["top50_pm_cnt"].fillna(0).to_numpy(np.float64)
    ff = sig_is["is_fresh_face_pit"].fillna(0).to_numpy(np.float64)
    dd2y = sig_is["dd_2y_recent"].to_numpy(np.float64)

    # --- Species 1: Growth / NewFace IS Candidates ---
    g6_cols = [
        "a1_pre_anti_decel_health", "a7_a1a6_gm_turn_x_peg1", "a6_g2_minus_ps_spread",
        "a3_pm_anti_crowd_decay", "b1_glb_33_corr60_us_cn", "b5_m67_wp_pct3y_x_bkt_rs",
    ]
    g8_cols = g6_cols + ["a3_shield_cont_crack_deduction", "a4_sw3_rev_share"]
    g_base6 = mean_rk(g6_cols)
    g_base8 = mean_rk(g8_cols)
    nf_bonus = 0.08 * (((pm_cnt >= 1) & (pm_cnt <= 5)).astype(np.float64) + 0.5 * (ff > 0.5)) - 0.15 * (amt20 >= 15.0) - 0.10 * (pm_cnt >= 12)

    g_specs = {
        "G1_6F_RAW": (g_base6, None),
        "G2_6F_SOFT_NF": (g_base6 + nf_bonus, None),
        "G3_6F_HARD_LT15YI": (g_base6 + 0.06 * ((pm_cnt >= 1) & (pm_cnt <= 5)), amt20 < 15.0),
        "G4_8F_RAW": (g_base8, None),
        "G5_8F_SOFT_NF": (g_base8 + nf_bonus, None),
        "G6_8F_HARD_LT15YI": (g_base8 + 0.06 * ((pm_cnt >= 1) & (pm_cnt <= 5)), amt20 < 15.0),
    }
    for cid, (sc, msk) in g_specs.items():
        run_single(cid, sc, msk, w_chx_w10a, "HYGIENE_4", "G")

    # --- Species 2: Ballast / Wave2 / FCF IS Candidates ---
    b6_cols = [
        "a4_sfcf40_all_weather_ballast", "a6_ev_gp_order_adj", "a4_div_clean_non_cyc_peak",
        "b5_m74_rd029_s2_x_bkt_rs", "b7_s18_bell_trn_sw2_orth", "a3_nw44_wave2_cont_soft",
    ]
    b8_cols = b6_cols + ["b6_s33_lockup_trend_vs_crowd", "b6_s08_fh_cnt_sweet_bell"]
    b_base6 = mean_rk(b6_cols)
    b_base8 = mean_rk(b8_cols)
    w2_tilt = 0.12 * (sig_is["rk_s3nw23"].to_numpy(np.float64) - 0.5) + 0.06 * ((dd2y >= 0.15) & (dd2y < 0.45)) - 0.12 * (dd2y >= 0.50)
    liq_tilt = 0.10 * (sig_is["rk_fmv_yi"].to_numpy(np.float64) - 0.5)

    b_specs = {
        "B1_6F_SYM": (b_base6, None, w_chx_w10a),
        "B2_8F_SYM": (b_base8, None, w_chx_w10a),
        "B3_8F_W2LIQ_SYM": (b_base8 + w2_tilt + liq_tilt, None, w_chx_w10a),
        "B4_8F_FMV80_SYM": (b_base8 + w2_tilt, fmv >= 80.0, w_chx_w10a),
        "B5_8F_FMV120_SYM": (b_base8 + w2_tilt, fmv >= 120.0, w_chx_w10a),
        # Asymmetric gate tests on B3 & B4
        "B3_ASYM_C300_AB60": (b_base8 + w2_tilt + liq_tilt, None, w_c300_ab60_w10a),
        "B3_ASYM_C300_BULL": (b_base8 + w2_tilt + liq_tilt, None, w_c300_bull_w10a),
        "B3_ASYM_HALF60": (b_base8 + w2_tilt + liq_tilt, None, w_asym_half60),
        "B3_ASYM_HALFBULL": (b_base8 + w2_tilt + liq_tilt, None, w_asym_halfbull),
        "B3_ASYM_OR_BULL": (b_base8 + w2_tilt + liq_tilt, None, w_asym_or_bull),
        "B4_FMV80_HALF60": (b_base8 + w2_tilt, fmv >= 80.0, w_asym_half60),
        "B4_FMV80_C300AB60": (b_base8 + w2_tilt, fmv >= 80.0, w_c300_ab60_w10a),
        "B5_FMV120_HALF60": (b_base8 + w2_tilt, fmv >= 120.0, w_asym_half60),
    }
    for cid, (sc, msk, wv) in b_specs.items():
        run_single(cid, sc, msk, wv, "HYGIENE_4", "B")

    # Quick Dual-Species IS preview (3G+2B, 2G+3B, 3G+3B) with G5 & B3 under SYM & HALF60 & C300AB60
    bd_g = a2.build_by_day_from_scores(sig_is, store, g_specs["G5_8F_SOFT_NF"][0], ks_mode="HYGIENE_4", row_mask=None)
    bd_b = a2.build_by_day_from_scores(sig_is, store, b_specs["B3_8F_W2LIQ_SYM"][0], ks_mode="HYGIENE_4", row_mask=None)
    for tag, mg, mb, ga, ba, bw in [
        ("DUAL_3G2B_SYM", 3, 2, 0.20, 0.20, w_chx_w10a),
        ("DUAL_2G3B_SYM", 2, 3, 0.20, 0.20, w_chx_w10a),
        ("DUAL_3G3B_SYM", 3, 3, 1.0/6.0, 1.0/6.0, w_chx_w10a),
        ("DUAL_3G2B_HALF60", 3, 2, 0.20, 0.20, w_asym_half60),
        ("DUAL_2G3B_HALF60", 2, 3, 0.20, 0.20, w_asym_half60),
        ("DUAL_3G3B_HALF60", 3, 3, 1.0/6.0, 1.0/6.0, w_asym_half60),
        ("DUAL_3G2B_C300AB60", 3, 2, 0.20, 0.20, w_c300_ab60_w10a),
        ("DUAL_2G3B_C300AB60", 2, 3, 0.20, 0.20, w_c300_ab60_w10a),
    ]:
        pol = a2.DualSpeciesPolicy(config_id=tag, e6_cfg=e6_cfg, max_g_slots=mg, max_b_slots=mb, g_slot_alloc=ga, b_slot_alloc=ba, g_entry_weight_vec=w_chx_w10a, b_entry_weight_vec=bw)
        l, d, n = a2.simulate_dual_species_portfolio(store, bd_g, bd_b, pol)
        results.append(eval_is_only(store, l, d, n, csi_ret, tag))

    res_df = pd.DataFrame(results)
    res_df.to_csv(CHALLENGER_DIR / "_step2b_is_discovery.csv", index=False)
    print("\n=== STEP 2B PURE IS (2016-2023) ABLATION RESULTS ===")
    print(res_df.to_string(index=False))
    print(f"Elapsed: {time.perf_counter()-t0:.1f}s | Peak RSS: {rss_mb():.1f} MB")


if __name__ == "__main__":
    main()
