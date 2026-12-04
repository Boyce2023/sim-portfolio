#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2c_is_r1_to_r4_clean.py — Pure IS (2021-2023) R1..R4 Evolution with Zero-Inflation-Safe Coarse Primitives."""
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


def build_feature_dict(df1a: pd.DataFrame, df1b: pd.DataFrame, mb_t1_cl: np.ndarray, mb_t2_op: np.ndarray) -> dict[str, np.ndarray]:
    g1a = lambda c, d=0.0: np.nan_to_num(df1a[c].to_numpy(np.float32), nan=d)
    g1b = lambda c, d=0.0: np.nan_to_num(df1b[c].to_numpy(np.float32), nan=d)
    f: dict[str, np.ndarray] = {c: g1a(c) for c in df1a.columns if c not in ("date", "code6", "name", "sw2")}
    for c in df1b.columns:
        f[c] = g1b(c)
    # Clean physical scalars (zero-yuan, zero old shell)
    f["neg_rturn"] = -g1a("real_turn", 10.0)
    f["neg_dma60"] = -g1a("dist_ma60")
    f["neg_dma20"] = -g1a("dist_ma20")
    f["neg_pos60"] = -g1a("prev_pos_60d_box", 0.5)
    f["neg_sw2_dd120"] = -g1a("sw2_dd120")
    f["neg_r20"] = -g1a("ret_20d")
    f["pol_impulse"] = np.maximum(0.0, g1b("pol_macro_shock") + 0.5 * g1b("pol_liq_5d") + 0.5 * g1b("pol_rescue_10d") - 0.5 * g1b("pol_crack_5d"))
    f["us_impulse"] = np.where(g1b("us_cid") >= 0, np.maximum(0.0, g1b("us_scissor_60d") + g1b("us_scissor_20d")), 0.0)
    f["exo_impulse"] = np.maximum(f["pol_impulse"], f["us_impulse"] * 4.0)
    f["dead_sw2_heat"] = np.where(g1a("sw2_r5") <= 0.015, np.maximum(0.0, np.maximum(g1b("t2_sw2_news_z7"), g1b("ih_ir_surge_z_60d"))), 0.0)
    f["fund_sweet_dist"] = -np.abs(np.log1p(np.maximum(g1a("fund_cnt"), 0.0)) - np.log1p(12.0))
    f["inst_flow"] = np.maximum(0.0, g1a("stk_lhb_inst_to_amt")) + 0.5 * np.maximum(0.0, g1a("stk_lhb_inst_10d_to_amt20"))
    f["mb_t1_sweet"] = -np.abs(np.nan_to_num(mb_t1_cl, nan=0.0) - 0.025)
    f["neg_mb_t2_op"] = -np.nan_to_num(mb_t2_op, nan=0.0)
    f["lasa_pen"] = -np.clip((np.maximum(g1a("lhb_lasa_buy_pct"), g1a("lhb_lasa_5d_max")) - 8.0) / 16.0, 0.0, 1.0)
    f["brk_pen"] = -np.maximum(g1b("t2_any_brk"), g1a("climax_mine"))
    f["neg_seal_fmv"] = -np.clip(g1b("stk_seal_to_fmv_pct", 0.5), 0.0, 4.0)
    f["dzt_fresh_log"] = np.log1p(np.clip(g1a("days_since_prev_zt", 60.0), 0.0, 120.0))
    f["sw2_outperf"] = g1a("ret") - g1a("sw2_r5") / 5.0
    f["sw2_r20_ex_c3"] = g1a("sw2_r20") - g1a("csi300_r20") if "csi300_r20" in f else g1a("sw2_r20")
    return f


def fit_safe_scaler(x: np.ndarray, mask_is: np.ndarray, kind: str) -> dict[str, Any]:
    """Fit zero-inflation-safe IS-only scaling parameters (1 DOF per primitive!)."""
    v = x[mask_is]
    v = v[np.isfinite(v)]
    if kind == "pen":
        return {"kind": "pen"}  # already in [-1, 0]
    if kind == "pos_sparse":
        pos = v[v > 0]
        hi = float(np.quantile(pos, 0.90)) if len(pos) >= 20 else (float(np.max(v)) if len(v) else 1.0)
        return {"kind": "pos_sparse", "hi": max(hi, 1e-4)}
    if kind == "bin":
        return {"kind": "bin"}
    # dense continuous -> [q10, q90]
    lo = float(np.quantile(v, 0.10)) if len(v) >= 20 else 0.0
    hi = float(np.quantile(v, 0.90)) if len(v) >= 20 else 1.0
    if hi - lo < 1e-6:
        lo, hi = float(np.min(v)), float(np.max(v))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return {"kind": "dense", "lo": lo, "hi": hi}


def score_sparse_model(
    feats: dict[str, np.ndarray],
    spec: list[tuple[str, str]],
    mask_is: np.ndarray,
    fitted: dict[str, dict[str, Any]] | None = None,
) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """Equal-weight continuous [0, 100] score (+ symmetric penalty adjustment)."""
    sc_params = fitted if fitted is not None else {}
    n = len(next(iter(feats.values())))
    pos_acc = np.zeros(n, dtype=np.float64)
    pen_acc = np.zeros(n, dtype=np.float64)
    n_pos = 0
    for col, kind in spec:
        x = np.nan_to_num(feats[col].astype(np.float64), nan=0.0)
        if col not in sc_params:
            sc_params[col] = fit_safe_scaler(x, mask_is, kind)
        p = sc_params[col]
        if p["kind"] == "pen":
            pen_acc += np.clip(x, -1.0, 0.0)
        elif p["kind"] == "pos_sparse":
            pos_acc += np.clip(x / p["hi"], 0.0, 1.0)
            n_pos += 1
        elif p["kind"] == "bin":
            pos_acc += (x > 0.5).astype(np.float64)
            n_pos += 1
        else:
            pos_acc += np.clip((x - p["lo"]) / (p["hi"] - p["lo"]), 0.0, 1.0)
            n_pos += 1
    base = (pos_acc / max(n_pos, 1)) * 100.0
    # Each active penalty deducts 15 pts smoothly (0..15 pts, zero hand-tuning!)
    score = np.round(np.clip(base + pen_acc * 15.0, 0.0, 100.0), 2)
    return score, sc_params


def main() -> None:
    t0 = time.time()
    px = load_w8_px_hub(IS_HI)
    fwd = pd.read_parquet(W8_CACHE / "w8_fwd_iv.parquet", columns=["date", "code6", "fwd_5d", "fwd_10d", "fwd_15d"])
    df1a = load_w8_parquet(W8_CACHE / "w8_feat_1a_iv.parquet", columns=[
        "date", "code6", "name", "sw2", "buyable_t1o", "reg_risk_10d", "is_zt", "is_yizi", "is_20cm",
        "streak", "listed_days", "ret", "ret_5d", "ret_20d", "ret_60d", "dist_ma20", "dist_ma60",
        "prev_pos_60d_box", "brk_180d", "dd_from_20d_high", "zt_cnt_20d", "zt_cnt_60d", "days_since_prev_zt",
        "stk_amt_mkt_bps", "stk_amt20_mkt_bps", "stk_amt_vs_ma20", "real_turn", "fund_cnt", "fund_cnt_qoq",
        "fund_hold_pct_float", "top50_pm_cnt", "stk_lhb_inst_to_amt", "stk_lhb_inst_10d_to_amt20",
        "lhb_lasa_buy_pct", "lhb_lasa_5d_max", "climax_mine", "hr30_t", "ma20_gt_ma60", "ma_bull_align",
        "sw2_r5", "sw2_r20", "sw2_dd120", "intra_sw2_rk_r1", "intra_sw2_rk_r20",
        "mkt_zt_cnt", "mkt_zt20_cnt", "mkt_amt_jump", "csi300_dd120", "csi300_r20", "ew_dd20", "up_days_5d",
    ])
    df1b = load_w8_parquet(W8_CACHE / "w8_feat_1b_iv.parquet", columns=[
        "tox_90d_t1_0925", "pol_aligned_score", "pol_macro_shock", "pol_liq_5d", "pol_rescue_10d", "pol_dom_5d", "pol_crack_5d",
        "us_cid", "us_scissor_20d", "us_scissor_60d", "us_chain_ex20", "us_chain_r1",
        "t2_dual_t4", "t2_bsub_t4", "t2_bsub_sp1", "t2_bsub_bcn08", "t2_bcn_rel_mkt_2d",
        "t2_bsub_cold_ign", "kpl_best_cold_ign", "t2_bsub_ext_zt_sh", "t2_dual_ext_zt_sh",
        "t2_sw2_news_z7", "ih_ir_surge_z_60d", "t2_any_brk", "stk_seal_to_fmv_pct", "ix_sp_x_lowpos60", "t2_bsub_other_top1_r1",
    ])

    ds = df1a["date"].astype(str).to_numpy()
    m_is = ds <= IS_HI
    df1a = df1a.loc[m_is].reset_index(drop=True)
    df1b = df1b.loc[m_is].reset_index(drop=True)
    fwd = fwd.loc[m_is].reset_index(drop=True)

    g1a = lambda c, d=0.0: np.nan_to_num(df1a[c].to_numpy(np.float32), nan=d)
    g1b = lambda c, d=0.0: np.nan_to_num(df1b[c].to_numpy(np.float32), nan=d)
    safe = (g1a("buyable_t1o") == 1) & (g1b("tox_90d_t1_0925") == 0) & (g1a("reg_risk_10d") == 0) & (g1a("is_yizi") == 0)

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

    feats = build_feature_dict(df1a, df1b, mb_t1_cl, mb_t2_op)
    y10 = fwd["fwd_10d"].to_numpy(np.float64)
    y15 = fwd["fwd_15d"].to_numpy(np.float64)

    # Focused Physical Pools (only 2-3 hard gates per pool, zero legacy shells)
    p_exo_pol = safe & (g1b("pol_aligned_score") >= 1.0) & (g1a("intra_sw2_rk_r1") >= 0.85) & (g1a("ret") >= 0.03) & (g1a("is_zt") == 0)
    p_exo_us = safe & (g1b("us_cid") >= 0) & (g1b("us_scissor_20d") >= 0.06) & (g1b("us_chain_ex20") >= 0.05) & (g1a("intra_sw2_rk_r1") >= 0.85) & (g1a("ret") >= 0.03) & (g1a("is_zt") == 0)
    p_exo = p_exo_pol | p_exo_us

    p_endo_sg = safe & (g1a("ma20_gt_ma60") == 1) & (g1a("intra_sw2_rk_r20") >= 0.88) & (g1a("brk_180d") >= 0.88) & (g1a("ret") >= 0.035) & (g1a("is_zt") == 0) & (g1a("stk_amt_mkt_bps") >= 4.0)
    p_endo_pb = safe & (g1a("ma20_gt_ma60") == 1) & (g1a("intra_sw2_rk_r20") >= 0.88) & (g1a("ret_60d") >= 0.40) & (g1a("stk_amt_vs_ma20") <= 1.10) & (g1a("dist_ma20") <= 0.18) & (g1a("stk_amt_mkt_bps") >= 4.0)
    p_endo = p_endo_sg | p_endo_pb

    p_s2 = safe & (g1a("listed_days") >= 60.0) & (g1a("stk_amt20_mkt_bps") >= 2.0) & (g1a("brk_180d") >= 0.90) & (g1a("intra_sw2_rk_r20") >= 0.88) & (g1a("ret_20d") >= 0.15) & (g1a("ret") >= 0.03) & (g1a("fund_cnt") >= 3.0)

    p_w6b = (
        (g1a("is_zt") == 1) & (g1a("streak") == 1) & (g1b("tox_90d_t1_0925") == 0) & (g1a("reg_risk_10d") == 0)
        & mb_buy & (mb_t1_zt == 0) & (mb_t1_cl >= -0.01) & (mb_t1_cl <= 0.075) & (mb_t2_op <= 0.035)
    )

    p_a1 = p_exo | p_endo | p_s2

    specs = [
        ("EXO_PolUS_12d", p_exo, y10, 12, 0, -2.0, 4.5, [
            ("exo_impulse", "pos_sparse"), ("neg_rturn", "dense"), ("neg_pos60", "dense"),
            ("neg_sw2_dd120", "dense"), ("dead_sw2_heat", "pos_sparse"), ("lasa_pen", "pen"),
        ]),
        ("EXO_PolUS_10d", p_exo, y10, 10, 0, -2.0, 4.5, [
            ("exo_impulse", "pos_sparse"), ("neg_rturn", "dense"), ("neg_dma60", "dense"),
            ("neg_sw2_dd120", "dense"), ("inst_flow", "pos_sparse"), ("lasa_pen", "pen"),
        ]),
        ("ENDO_SG_10d", p_endo_sg, y10, 10, 0, -2.0, 4.5, [
            ("neg_rturn", "dense"), ("neg_dma60", "dense"), ("t2_dual_ext_zt_sh", "dense"),
            ("t2_bsub_t4", "dense"), ("inst_flow", "pos_sparse"), ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("ENDO_Comb_10d", p_endo, y10, 10, 0, -2.0, 4.5, [
            ("neg_rturn", "dense"), ("neg_dma60", "dense"), ("t2_dual_ext_zt_sh", "dense"),
            ("t2_bsub_t4", "dense"), ("inst_flow", "pos_sparse"), ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("ENDO_Comb_8d", p_endo, y10, 8, 0, -2.0, 4.5, [
            ("neg_rturn", "dense"), ("neg_pos60", "dense"), ("t2_dual_ext_zt_sh", "dense"),
            ("t2_bsub_t4", "dense"), ("inst_flow", "pos_sparse"), ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("S2_Rot_10d", p_s2, y10, 10, 0, -2.0, 4.5, [
            ("intra_sw2_rk_r20", "dense"), ("fund_sweet_dist", "dense"), ("dead_sw2_heat", "pos_sparse"),
            ("neg_rturn", "dense"), ("neg_dma60", "dense"), ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("S2_Rot_10d_T2", p_s2, y10, 10, 0, -2.0, 4.5, [
            ("intra_sw2_rk_r20", "dense"), ("fund_sweet_dist", "dense"), ("dead_sw2_heat", "pos_sparse"),
            ("t2_dual_ext_zt_sh", "dense"), ("neg_rturn", "dense"), ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("W6B_MB_10d", p_w6b, mb_fwd.astype(np.float64), 10, 1, None, 3.5, [
            ("neg_dma60", "dense"), ("neg_sw2_dd120", "dense"), ("neg_rturn", "dense"),
            ("t2_bsub_sp1", "dense"), ("mb_t1_sweet", "dense"), ("neg_mb_t2_op", "dense"), ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("W6B_MB_10d_Mkt", p_w6b, mb_fwd.astype(np.float64), 10, 1, None, 3.5, [
            ("neg_dma60", "dense"), ("neg_sw2_dd120", "dense"), ("neg_rturn", "dense"),
            ("t2_bsub_sp1", "dense"), ("mkt_zt20_cnt", "dense"), ("neg_mb_t2_op", "dense"), ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("A1_Unif_10d", p_a1, y10, 10, 0, -2.0, 4.5, [
            ("exo_impulse", "pos_sparse"), ("neg_rturn", "dense"), ("neg_dma60", "dense"),
            ("t2_dual_ext_zt_sh", "dense"), ("dead_sw2_heat", "pos_sparse"), ("inst_flow", "pos_sparse"),
            ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
        ("A1_Unif_10d_S2", p_a1, y10, 10, 0, -2.0, 4.5, [
            ("exo_impulse", "pos_sparse"), ("neg_rturn", "dense"), ("neg_pos60", "dense"),
            ("t2_dual_ext_zt_sh", "dense"), ("fund_sweet_dist", "dense"), ("dead_sw2_heat", "pos_sparse"),
            ("lasa_pen", "pen"), ("brk_pen", "pen"),
        ]),
    ]

    meta_df = df1a[["date", "code6", "name", "sw2"]].copy()
    print("=== IS (2021-2023) Clean Safe-Scaled Sparse Cores ===", flush=True)
    for cname, pm, py, h_d, sig_off, g_min, g_max, spec_it in specs:
        sc, _ = score_sparse_model(feats, spec_it, pm)
        mono_is = compute_quantile_mono(sc[pm], py[pm], n_bins=6)
        qs = [round(float(np.quantile(sc[pm], q)), 1) for q in (0.70, 0.80, 0.88, 0.93)]
        rs = []
        for thr in qs:
            q_d = build_core_queue(meta_df, px, sc, sc, h_d, cname, thr, mask=pm, sig_offset=sig_off, end_cutoff=IS_HI, min_gap_pct=g_min, max_gap_pct=g_max)
            sim = run_v40_sim(px, {cname: q_d}, (cname,), IS_LO, IS_HI, 30.0, {cname: thr}, (cname,), exit_cfg={"zt_ext_max": 3})
            m = slice_d15_metrics(sim, IS_LO, IS_HI)
            rs.append(f"t={thr:.0f}:{m['mult']:.2f}x({m['n']}t,wr={m['wr_pct']:.0f}%,mdd={m['mdd_pct']:.0f}%)")
        print(f"  {cname:16s} | N={int(pm.sum()):5d} | Sp={mono_is['bin_spearman']} | " + " | ".join(rs), flush=True)

    print(f"[Step 2c DONE in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
