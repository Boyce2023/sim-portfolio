#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2a_is_scorer_calibration.py — Pure IS (2021-2023) Calibration of Coarse Equal-Weight Cores.

Strictly touches ONLY IS (2021-01-04..2023-12-31). Tests coarse IS-normalized [0..100]
equal-weight primitives (1 DOF per primitive!) for:
  - EXO_Lite (Policy / US Catalyst)
  - ENDO_Lite (Mainwave / Breakout / Pullback)
  - Lite_S2 (Sector Rotation)
  - Lite_W6B (Mainline 1st-Board Mode B)
  - A1_Lite (Unified Sparse 1-Core)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from step1_factor_atlas_and_is_primitives import compute_causal_mode_b
from v40_common import (
    CACHE_DIR, IS_HI, IS_LO, W8_CACHE,
    compute_quantile_mono, load_w8_parquet, load_w8_px_hub, rss_mb, slice_d15_metrics,
)
from v40_sim_engine import build_core_queue, run_v40_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def fit_is_norm_params(x: np.ndarray, mask_is: np.ndarray, direction: int) -> tuple[float, float, int]:
    """Fit IS-only [q10, q90] linear scaling bounds (zero lookahead)."""
    v = x[mask_is]
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return 0.0, 1.0, direction
    lo = float(np.quantile(v, 0.10))
    hi = float(np.quantile(v, 0.90))
    if hi - lo < 1e-6:
        lo, hi = float(np.min(v)), float(np.max(v))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return lo, hi, direction


def apply_equal_weight_score(
    feats: dict[str, np.ndarray],
    spec_items: list[tuple[str, int]],
    mask_is: np.ndarray,
    fitted_bounds: dict[str, tuple[float, float, int]] | None = None,
) -> tuple[np.ndarray, dict[str, tuple[float, float, int]]]:
    """Compute equal-weight continuous [0, 100] score from IS-normalized primitives."""
    bounds = fitted_bounds if fitted_bounds is not None else {}
    n = len(next(iter(feats.values())))
    acc = np.zeros(n, dtype=np.float64)
    for col, d in spec_items:
        x = feats[col].astype(np.float64)
        if col not in bounds:
            bounds[col] = fit_is_norm_params(x, mask_is, d)
        lo, hi, dr = bounds[col]
        norm = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        if dr < 0:
            norm = 1.0 - norm
        acc += np.where(np.isfinite(norm), norm, 0.5)
    score = np.round((acc / max(len(spec_items), 1)) * 100.0, 2)
    return score, bounds


def main() -> None:
    t0 = time.time()
    px = load_w8_px_hub(IS_HI)
    fwd = pd.read_parquet(W8_CACHE / "w8_fwd_iv.parquet", columns=["date", "code6", "fwd_5d", "fwd_10d", "fwd_15d"])
    df1a = load_w8_parquet(W8_CACHE / "w8_feat_1a_iv.parquet", columns=[
        "date", "code6", "name", "sw2", "buyable_t1o", "reg_risk_10d", "is_zt", "is_yizi", "is_20cm",
        "streak", "listed_days", "ret", "ret_5d", "ret_20d", "ret_60d", "dist_ma20", "dist_ma60",
        "prev_pos_60d_box", "brk_180d", "dd_from_20d_high", "zt_cnt_20d", "zt_cnt_60d", "days_since_prev_zt",
        "stk_amt_mkt_bps", "stk_amt20_mkt_bps", "stk_amt_vs_ma20", "real_turn", "fund_cnt", "top50_pm_cnt",
        "stk_lhb_inst_to_amt", "lhb_lasa_buy_pct", "lhb_lasa_5d_max", "climax_mine",
        "sw2_r5", "sw2_r20", "sw2_dd120", "intra_sw2_rk_r1", "intra_sw2_rk_r20",
        "mkt_zt_cnt", "mkt_zt20_cnt", "mkt_amt_jump", "csi300_dd120", "ew_dd20",
    ])
    df1b = load_w8_parquet(W8_CACHE / "w8_feat_1b_iv.parquet", columns=[
        "tox_90d_t1_0925", "pol_aligned_score", "pol_macro_shock", "pol_liq_5d", "pol_rescue_10d", "pol_crack_5d",
        "us_cid", "us_scissor_20d", "us_scissor_60d", "us_chain_ex20",
        "t2_dual_t4", "t2_bsub_t4", "t2_bsub_sp1", "t2_bsub_bcn08", "t2_bcn_rel_mkt_2d",
        "t2_bsub_cold_ign", "kpl_best_cold_ign", "t2_bsub_ext_zt_sh", "t2_dual_ext_zt_sh",
        "t2_sw2_news_z7", "ih_ir_surge_z_60d", "t2_any_brk", "stk_seal_to_fmv_pct", "ix_sp_x_lowpos60",
    ])

    ds = df1a["date"].astype(str).to_numpy()
    m_is_slice = ds <= IS_HI
    df1a = df1a.loc[m_is_slice].reset_index(drop=True)
    df1b = df1b.loc[m_is_slice].reset_index(drop=True)
    fwd = fwd.loc[m_is_slice].reset_index(drop=True)
    ds = df1a["date"].astype(str).to_numpy()

    g1a = lambda c, d=0.0: np.nan_to_num(df1a[c].to_numpy(np.float32), nan=d)
    g1b = lambda c, d=0.0: np.nan_to_num(df1b[c].to_numpy(np.float32), nan=d)

    safe = (
        (g1a("buyable_t1o") == 1) & (g1b("tox_90d_t1_0925") == 0)
        & (g1a("reg_risk_10d") == 0) & (g1a("is_yizi") == 0)
    )

    # Mode B for 1st boards
    fb_idx = np.flatnonzero((g1a("is_zt") == 1) & (g1a("streak") == 1) & (g1b("tox_90d_t1_0925") == 0) & (g1a("reg_risk_10d") == 0))
    mb_sub = compute_causal_mode_b(df1a.iloc[fb_idx], px, hold_days=10)
    mb_t1_cl = np.full(len(df1a), np.nan, dtype=np.float32)
    mb_t1_zt = np.zeros(len(df1a), dtype=np.int8)
    mb_t2_op = np.full(len(df1a), np.nan, dtype=np.float32)
    mb_buy = np.zeros(len(df1a), dtype=bool)
    mb_fwd = np.full(len(df1a), np.nan, dtype=np.float32)
    mb_t1_cl[fb_idx] = mb_sub["t1_cl_ret"]
    mb_t1_zt[fb_idx] = mb_sub["t1_is_zt"]
    mb_t2_op[fb_idx] = mb_sub["t2_op_ret"]
    mb_buy[fb_idx] = mb_sub["t2_buyable"]
    mb_fwd[fb_idx] = mb_sub["fwd_mb_10d"]

    # Clean derived scalar features (zero hand-tuned PWL!)
    feats: dict[str, np.ndarray] = {c: g1a(c) for c in df1a.columns if c not in ("date", "code6", "name", "sw2")}
    for c in df1b.columns:
        feats[c] = g1b(c)
    feats["neg_lasa"] = -np.maximum(g1a("lhb_lasa_buy_pct"), g1a("lhb_lasa_5d_max") * 0.7)
    feats["neg_rturn"] = -g1a("real_turn", 10.0)
    feats["neg_dma60"] = -g1a("dist_ma60")
    feats["neg_pos60"] = -g1a("prev_pos_60d_box", 0.5)
    feats["neg_sw2_dd120"] = -g1a("sw2_dd120")
    feats["pol_impulse"] = g1b("pol_macro_shock") + 0.5 * g1b("pol_liq_5d") + 0.5 * g1b("pol_rescue_10d") - 0.5 * g1b("pol_crack_5d")
    feats["us_impulse"] = np.where(g1b("us_cid") >= 0, g1b("us_scissor_60d") + g1b("us_scissor_20d"), 0.0)
    feats["exo_impulse"] = np.maximum(feats["pol_impulse"], feats["us_impulse"] * 5.0)
    feats["dead_sw2_heat"] = np.where(g1a("sw2_r5") <= 0.015, np.maximum(g1b("t2_sw2_news_z7"), g1b("ih_ir_surge_z_60d")), -0.5)
    feats["fund_sweet_dist"] = -np.abs(np.log1p(g1a("fund_cnt")) - np.log1p(10.0))  # peak near ~10 funds, smooth!
    feats["mb_t1_sweet"] = -np.abs(np.nan_to_num(mb_t1_cl, nan=0.0) - 0.025)
    feats["neg_mb_t2_op"] = -np.nan_to_num(mb_t2_op, nan=0.0)
    feats["neg_brk"] = -g1b("t2_any_brk") - g1a("climax_mine")
    feats["cold_any"] = np.maximum(g1b("t2_bsub_cold_ign"), g1b("kpl_best_cold_ign"))
    feats["neg_seal_fmv"] = -np.nan_to_num(g1b("stk_seal_to_fmv_pct", 1.0), nan=1.0)
    feats["neg_abps"] = -g1a("stk_amt_mkt_bps")
    feats["neg_zt60"] = -g1a("zt_cnt_60d")

    y5 = fwd["fwd_5d"].to_numpy(np.float64)
    y10 = fwd["fwd_10d"].to_numpy(np.float64)
    y15 = fwd["fwd_15d"].to_numpy(np.float64)

    # Define candidate sparse pools & equal-weight specs (6 primitives each!)
    pool_exo = safe & (
        (g1b("pol_aligned_score") >= 0.5) | (g1b("pol_macro_shock") >= 0.25)
        | ((g1b("us_cid") >= 0) & (g1b("us_scissor_20d") >= 0.05))
    ) & (g1a("ret") >= 0.025) & (g1a("is_zt") == 0) & (g1a("lhb_lasa_buy_pct") <= 16.0) & (g1a("climax_mine") == 0)

    pool_endo = safe & (
        (g1a("ret_20d") >= 0.12) | (g1a("zt_cnt_20d") >= 2.0) | (g1a("brk_180d") >= 0.88)
    ) & (g1a("dist_ma20") >= -0.02) & (g1a("stk_amt_mkt_bps") >= 2.5) & (g1a("lhb_lasa_buy_pct") <= 16.0) & (g1a("climax_mine") == 0)

    pool_s2 = safe & (g1a("listed_days") >= 60.0) & (g1a("stk_amt20_mkt_bps") >= 1.5) & (
        (g1a("brk_180d") >= 0.88) & (g1a("ret_20d") >= 0.12) & (g1a("dist_ma20") >= 0.0) & (g1a("ret") >= 0.02)
    ) & (g1a("lhb_lasa_buy_pct") <= 16.0) & (g1a("climax_mine") == 0)

    pool_w6b = (
        (g1a("is_zt") == 1) & (g1a("streak") == 1)
        & (g1b("tox_90d_t1_0925") == 0) & (g1a("reg_risk_10d") == 0)
        & mb_buy & (mb_t1_zt == 0) & (mb_t1_cl >= -0.02) & (mb_t1_cl <= 0.075) & (mb_t2_op <= 0.04)
        & (g1a("lhb_lasa_buy_pct") <= 16.0)
    )

    pool_a1 = safe & (g1a("stk_amt_mkt_bps") >= 2.0) & (g1a("lhb_lasa_buy_pct") <= 16.0) & (g1a("climax_mine") == 0)

    configs = [
        ("EXO_Lite_v1", pool_exo, y10, 10, 0, -2.5, 4.0, [
            ("exo_impulse", +1), ("neg_rturn", +1), ("neg_dma60", +1), ("neg_sw2_dd120", +1), ("dead_sw2_heat", +1), ("mkt_zt20_cnt", +1),
        ]),
        ("EXO_Lite_v2_NoMkt", pool_exo, y12 if False else y10, 12, 0, -2.5, 4.0, [
            ("exo_impulse", +1), ("neg_rturn", +1), ("neg_dma60", +1), ("neg_pos60", +1), ("dead_sw2_heat", +1), ("neg_lasa", +1),
        ]),
        ("ENDO_Lite_v1", pool_endo, y10, 10, 0, -2.0, 4.5, [
            ("neg_rturn", +1), ("neg_lasa", +1), ("neg_dma60", +1), ("t2_dual_ext_zt_sh", +1), ("mkt_amt_jump", +1), ("neg_brk", +1),
        ]),
        ("ENDO_Lite_v2_Mom", pool_endo, y10, 10, 0, -2.0, 4.5, [
            ("neg_rturn", +1), ("neg_lasa", +1), ("t2_bsub_t4", +1), ("t2_dual_ext_zt_sh", +1), ("is_20cm", +1), ("days_since_prev_zt", +1),
        ]),
        ("ENDO_Lite_v3_Bal", pool_endo, y10, 8, 0, -2.0, 4.5, [
            ("neg_rturn", +1), ("neg_lasa", +1), ("neg_pos60", +1), ("t2_bsub_t4", +1), ("t2_dual_ext_zt_sh", +1), ("mkt_amt_jump", +1),
        ]),
        ("S2_Lite_v1", pool_s2, y10, 10, 0, -2.0, 4.5, [
            ("intra_sw2_rk_r20", +1), ("fund_sweet_dist", +1), ("dead_sw2_heat", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("neg_dma60", +1),
        ]),
        ("S2_Lite_v2_20cm", pool_s2, y10, 10, 0, -2.0, 4.5, [
            ("intra_sw2_rk_r20", +1), ("fund_sweet_dist", +1), ("dead_sw2_heat", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("is_20cm", +1),
        ]),
        ("W6B_Lite_v1", pool_w6b, mb_fwd.astype(np.float64), 10, 1, None, 4.0, [
            ("neg_dma60", +1), ("neg_sw2_dd120", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("mb_t1_sweet", +1), ("neg_mb_t2_op", +1),
        ]),
        ("W6B_Lite_v2_Thm", pool_w6b, mb_fwd.astype(np.float64), 7, 1, None, 4.0, [
            ("neg_dma60", +1), ("t2_bsub_sp1", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("mkt_zt20_cnt", +1), ("neg_mb_t2_op", +1),
        ]),
        ("A1_Lite_v1", pool_a1, y10, 10, 0, -2.0, 4.5, [
            ("exo_impulse", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("neg_sw2_dd120", +1), ("t2_dual_ext_zt_sh", +1), ("mkt_amt_jump", +1),
        ]),
        ("A1_Lite_v2_CatMom", pool_a1, y10, 8, 0, -2.0, 4.5, [
            ("exo_impulse", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("neg_dma60", +1), ("dead_sw2_heat", +1), ("days_since_prev_zt", +1),
        ]),
    ]

    meta_df = df1a[["date", "code6", "name", "sw2"]].copy()
    print("=== IS (2021-2023) Calibration Results ===", flush=True)
    for cname, pm, py, h_d, sig_off, g_min, g_max, spec_it in configs:
        sc, _ = apply_equal_weight_score(feats, spec_it, pm)
        mono_is = compute_quantile_mono(sc[pm], py[pm], n_bins=6)
        qs_vals = [round(float(np.quantile(sc[pm], q)), 1) for q in (0.70, 0.80, 0.88)]
        res_strs = []
        for thr in qs_vals:
            q_d = build_core_queue(meta_df, px, sc, sc, h_d, cname, thr, mask=pm, sig_offset=sig_off, end_cutoff=IS_HI, min_gap_pct=g_min, max_gap_pct=g_max)
            sim = run_v40_sim(px, {cname: q_d}, (cname,), IS_LO, IS_HI, 30.0, {cname: thr}, (cname,), exit_cfg={"zt_ext_max": 3})
            m = slice_d15_metrics(sim, IS_LO, IS_HI)
            res_strs.append(f"t={thr:.0f}:{m['mult']:.2f}x({m['n']}t,wr={m['wr_pct']:.0f}%,mdd={m['mdd_pct']:.0f}%)")
        print(f"  {cname:18s} | N_pool={int(pm.sum()):6d} | IS_Sp={mono_is['bin_spearman']} | " + " | ".join(res_strs), flush=True)

    print(f"[Step 2a DONE in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
