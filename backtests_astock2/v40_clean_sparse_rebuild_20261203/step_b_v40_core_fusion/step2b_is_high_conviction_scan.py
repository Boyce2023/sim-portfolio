#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_is_high_conviction_scan.py — Test High-Conviction Physical Pools & Equal-Weight Scorers in IS ONLY."""
from __future__ import annotations

import gc
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from step1_factor_atlas_and_is_primitives import compute_causal_mode_b
from step2a_is_scorer_calibration import apply_equal_weight_score
from v40_common import (
    IS_HI, IS_LO, W8_CACHE,
    compute_quantile_mono, load_w8_parquet, load_w8_px_hub, rss_mb, slice_d15_metrics,
)
from v40_sim_engine import build_core_queue, run_v40_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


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
        "mkt_zt_cnt", "mkt_zt20_cnt", "mkt_amt_jump", "csi300_dd120", "ew_dd20", "up_days_5d",
    ])
    df1b = load_w8_parquet(W8_CACHE / "w8_feat_1b_iv.parquet", columns=[
        "tox_90d_t1_0925", "pol_aligned_score", "pol_macro_shock", "pol_liq_5d", "pol_rescue_10d", "pol_dom_5d", "pol_crack_5d",
        "us_cid", "us_scissor_20d", "us_scissor_60d", "us_chain_ex20", "us_chain_r1",
        "t2_dual_t4", "t2_bsub_t4", "t2_bsub_sp1", "t2_bsub_sp2", "t2_bsub_bcn08", "t2_bcn_rel_mkt_2d",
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

    safe = (
        (g1a("buyable_t1o") == 1) & (g1b("tox_90d_t1_0925") == 0)
        & (g1a("reg_risk_10d") == 0) & (g1a("is_yizi") == 0)
        & (g1a("lhb_lasa_buy_pct") <= 16.0) & (g1a("climax_mine") == 0)
    )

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
    feats["exo_impulse"] = np.maximum(feats["pol_impulse"], feats["us_impulse"] * 4.5)
    feats["dead_sw2_heat"] = np.where(g1a("sw2_r5") <= 0.015, np.maximum(g1b("t2_sw2_news_z7"), g1b("ih_ir_surge_z_60d")), -0.5)
    feats["fund_sweet_dist"] = -np.abs(np.log1p(g1a("fund_cnt")) - np.log1p(12.0))
    feats["mb_t1_sweet"] = -np.abs(np.nan_to_num(mb_t1_cl, nan=0.0) - 0.025)
    feats["neg_mb_t2_op"] = -np.nan_to_num(mb_t2_op, nan=0.0)
    feats["neg_brk"] = -g1b("t2_any_brk")
    feats["neg_seal_fmv"] = -np.nan_to_num(g1b("stk_seal_to_fmv_pct", 1.0), nan=1.0)
    feats["sw2_outperf"] = g1a("ret") - g1a("sw2_r5") / 5.0
    feats["inst_flow"] = g1a("stk_lhb_inst_to_amt") + 0.5 * g1a("stk_lhb_inst_10d_to_amt20")

    y10 = fwd["fwd_10d"].to_numpy(np.float64)
    y15 = fwd["fwd_15d"].to_numpy(np.float64)

    # Focused, clean, physically meaningful pools (<=3 hard gate conditions per core!)
    # 1. EXO_Lite: sector-leading catalyst stock (intra_sw2_rk_r1 >= 0.85, ret >= 3%, real_turn <= 18%)
    pool_exo_lead = safe & (
        ((g1b("pol_macro_shock") >= 0.35) | (g1b("pol_liq_5d") >= 1.0) | (g1b("pol_rescue_10d") >= 1.0)
         | ((g1b("us_cid") >= 0) & (g1b("us_scissor_20d") >= 0.06) & (g1b("us_chain_ex20") >= 0.05)))
    ) & (g1a("intra_sw2_rk_r1") >= 0.85) & (g1a("ret") >= 0.03) & (g1a("is_zt") == 0) & (g1a("real_turn") <= 18.0)

    # 2. ENDO_Lite (Breakout + Shrinkage Pullback): liquid sector leader breaking 180d or pulling back cleanly
    pool_endo_sg = safe & (g1a("ma20_gt_ma60") == 1) & (g1a("intra_sw2_rk_r20") >= 0.85) & (g1a("brk_180d") >= 0.88) & (g1a("ret") >= 0.035) & (g1a("is_zt") == 0) & (g1a("stk_amt_mkt_bps") >= 4.0) & (g1a("real_turn") <= 22.0)
    pool_endo_pb = safe & (g1a("ma20_gt_ma60") == 1) & (g1a("intra_sw2_rk_r20") >= 0.85) & (g1a("ret_60d") >= 0.40) & (g1a("stk_amt_vs_ma20") <= 1.10) & (g1a("dist_ma20") <= 0.18) & (g1a("stk_amt_mkt_bps") >= 4.0)
    pool_endo_comb = pool_endo_sg | pool_endo_pb

    # 3. Lite_S2 (Rotation): liquid mature sector rotation leader
    pool_s2_rot = safe & (g1a("listed_days") >= 60.0) & (g1a("stk_amt20_mkt_bps") >= 2.0) & (g1a("brk_180d") >= 0.88) & (g1a("intra_sw2_rk_r20") >= 0.85) & (g1a("ret_20d") >= 0.15) & (g1a("ret") >= 0.025) & (g1a("fund_cnt") >= 3.0)

    # 4. Lite_W6B (Mainline 1st-Board Mode B): mainline theme + Mode B confirm
    pool_w6b_mb = (
        (g1a("is_zt") == 1) & (g1a("streak") == 1)
        & (g1b("tox_90d_t1_0925") == 0) & (g1a("reg_risk_10d") == 0)
        & mb_buy & (mb_t1_zt == 0) & (mb_t1_cl >= -0.01) & (mb_t1_cl <= 0.075) & (mb_t2_op <= 0.035)
        & (g1a("lhb_lasa_5d_max") <= 16.0) & (g1b("t2_any_brk") == 0)
    )

    tests = [
        ("EXO_Lead_12d", pool_exo_lead, y10, 12, 0, -2.0, 4.5, [
            ("exo_impulse", +1), ("neg_rturn", +1), ("neg_dma60", +1), ("neg_sw2_dd120", +1), ("dead_sw2_heat", +1), ("mkt_zt20_cnt", +1),
        ]),
        ("EXO_Lead_10d", pool_exo_lead, y10, 10, 0, -2.0, 4.5, [
            ("exo_impulse", +1), ("neg_rturn", +1), ("neg_pos60", +1), ("neg_sw2_dd120", +1), ("dead_sw2_heat", +1), ("inst_flow", +1),
        ]),
        ("ENDO_SG_10d", pool_endo_sg, y10, 10, 0, -2.0, 4.5, [
            ("neg_rturn", +1), ("neg_lasa", +1), ("neg_dma60", +1), ("t2_dual_ext_zt_sh", +1), ("t2_bsub_t4", +1), ("inst_flow", +1),
        ]),
        ("ENDO_Comb_10d", pool_endo_comb, y10, 10, 0, -2.0, 4.5, [
            ("neg_rturn", +1), ("neg_lasa", +1), ("neg_dma60", +1), ("t2_dual_ext_zt_sh", +1), ("t2_bsub_t4", +1), ("inst_flow", +1),
        ]),
        ("ENDO_Comb_8d_Mkt", pool_endo_comb, y10, 8, 0, -2.0, 4.5, [
            ("neg_rturn", +1), ("neg_lasa", +1), ("neg_pos60", +1), ("t2_dual_ext_zt_sh", +1), ("mkt_amt_jump", +1), ("is_20cm", +1),
        ]),
        ("S2_Rot_10d", pool_s2_rot, y10, 10, 0, -2.0, 4.5, [
            ("intra_sw2_rk_r20", +1), ("fund_sweet_dist", +1), ("dead_sw2_heat", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("neg_dma60", +1),
        ]),
        ("S2_Rot_10d_v2", pool_s2_rot, y10, 10, 0, -2.0, 4.5, [
            ("sw2_r20", +1), ("fund_sweet_dist", +1), ("dead_sw2_heat", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("t2_dual_ext_zt_sh", +1),
        ]),
        ("S2_Rot_7d", pool_s2_rot, y10, 7, 0, -2.0, 4.5, [
            ("intra_sw2_rk_r20", +1), ("fund_sweet_dist", +1), ("dead_sw2_heat", +1), ("neg_rturn", +1), ("neg_lasa", +1), ("neg_dma60", +1),
        ]),
        ("W6B_MB_10d", pool_w6b_mb, mb_fwd.astype(np.float64), 10, 1, None, 3.5, [
            ("neg_dma60", +1), ("neg_sw2_dd120", +1), ("neg_rturn", +1), ("t2_bsub_sp1", +1), ("mb_t1_sweet", +1), ("neg_mb_t2_op", +1),
        ]),
        ("W6B_MB_7d", pool_w6b_mb, mb_fwd.astype(np.float64), 7, 1, None, 3.5, [
            ("neg_dma60", +1), ("neg_sw2_dd120", +1), ("neg_rturn", +1), ("t2_bsub_sp1", +1), ("mkt_zt20_cnt", +1), ("neg_mb_t2_op", +1),
        ]),
    ]

    meta_df = df1a[["date", "code6", "name", "sw2"]].copy()
    print("=== IS (2021-2023) High-Conviction Pools & Quantiles ===", flush=True)
    for cname, pm, py, h_d, sig_off, g_min, g_max, spec_it in tests:
        sc, _ = apply_equal_weight_score(feats, spec_it, pm)
        mono_is = compute_quantile_mono(sc[pm], py[pm], n_bins=6)
        qs_vals = [round(float(np.quantile(sc[pm], q)), 1) for q in (0.75, 0.85, 0.90, 0.94)]
        res_strs = []
        for thr in qs_vals:
            q_d = build_core_queue(meta_df, px, sc, sc, h_d, cname, thr, mask=pm, sig_offset=sig_off, end_cutoff=IS_HI, min_gap_pct=g_min, max_gap_pct=g_max)
            sim = run_v40_sim(px, {cname: q_d}, (cname,), IS_LO, IS_HI, 30.0, {cname: thr}, (cname,), exit_cfg={"zt_ext_max": 3})
            m = slice_d15_metrics(sim, IS_LO, IS_HI)
            res_strs.append(f"t={thr:.0f}:{m['mult']:.2f}x({m['n']}t,wr={m['wr_pct']:.0f}%,mdd={m['mdd_pct']:.0f}%)")
        print(f"  {cname:16s} | N={int(pm.sum()):5d} | Sp={mono_is['bin_spearman']} | " + " | ".join(res_strs), flush=True)

    print(f"[Step 2b DONE in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
