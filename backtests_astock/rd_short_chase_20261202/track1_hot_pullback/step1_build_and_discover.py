#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_and_discover.py
Builds Track 1 broad PIT candidate cache + base exit simulations, then prints
strictly In-Sample (2021-2023) baseline matrix & 40+ PIT factor screening results.
Zero OOS peeking during factor selection!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pit_loader import build_pit_market_data
from factor_engine import extract_broad_candidates
from eval_utils import simulate_exits_for_candidates, compute_metrics_block


def main() -> None:
    t0 = time.time()
    data = build_pit_market_data()
    df = extract_broad_candidates(data)

    # Pre-simulate core exit horizons for Route A (open buy) and Route B (yhigh break)
    t1_arr = df["t1_idx"].to_numpy(dtype=np.int32)
    j_arr = df["j_idx"].to_numpy(dtype=np.int32)
    ao_adj = df["adj_open_t1"].to_numpy(dtype=np.float64)
    zt_adj = (df["zt_px_t1"] / df["qfq_t1"]).to_numpy(dtype=np.float64)

    ex_modes = ["H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "DYN_ZT_RIDE", "DYN_RELAY_TREE", "DYN_MA5_TRAIL", "DYN_STOP6_TRAIL"]
    print("[Discover 1/4] Simulating exits for Route A (open buy)...")
    res_a = simulate_exits_for_candidates(t1_arr, j_arr, ao_adj, data, ex_modes)
    for m, (gr, eti, dd) in res_a.items():
        df[f"ra_gr_{m}"] = gr.astype(np.float32)
        df[f"ra_ex_{m}"] = eti

    # Route B1: Intraday break yesterday high (adj_open_t1 < adj_high_t0 and adj_high_t1 >= adj_high_t0)
    trig_yh = df["adj_high_t0"].to_numpy(dtype=np.float64)
    b1_valid = (ao_adj < trig_yh) & (df["adj_high_t1"].to_numpy(dtype=np.float64) >= trig_yh) & (trig_yh <= zt_adj * 0.99)
    b1_px = np.where(b1_valid, np.minimum(zt_adj, trig_yh * 1.005), np.nan)
    print(f"[Discover 2/4] Simulating exits for Route B1 (yhigh break, n={int(b1_valid.sum()):,})...")
    res_b1 = simulate_exits_for_candidates(t1_arr, j_arr, b1_px, data, ex_modes)
    for m, (gr, eti, dd) in res_b1.items():
        df[f"rb1_gr_{m}"] = gr.astype(np.float32)
        df[f"rb1_ex_{m}"] = eti
    df["rb1_valid"] = b1_valid

    # Route B2: Intraday break pullback body top max(open_t0, close_t0)
    trig_yt = np.maximum(df["adj_open_t0"].to_numpy(dtype=np.float64), df["adj_close_t0"].to_numpy(dtype=np.float64))
    b2_valid = (ao_adj < trig_yt) & (df["adj_high_t1"].to_numpy(dtype=np.float64) >= trig_yt) & (trig_yt <= zt_adj * 0.99)
    b2_px = np.where(b2_valid, np.minimum(zt_adj, trig_yt * 1.005), np.nan)
    print(f"[Discover 2b/4] Simulating exits for Route B2 (body-top break, n={int(b2_valid.sum()):,})...")
    res_b2 = simulate_exits_for_candidates(t1_arr, j_arr, b2_px, data, ["H1_CLOSE", "H2_CLOSE", "DYN_RELAY_TREE", "DYN_MA5_TRAIL"])
    for m, (gr, eti, dd) in res_b2.items():
        df[f"rb2_gr_{m}"] = gr.astype(np.float32)
        df[f"rb2_ex_{m}"] = eti
    df["rb2_valid"] = b2_valid

    # Route B3: Intraday surge break (+5% for 10cm, +8% for 20cm, or max(open*1.01, +5%/+8%))
    ref_adj = (df["ref_prev_c_t1"] / df["qfq_t1"]).to_numpy(dtype=np.float64)
    pct_b3 = np.where(df["board"].to_numpy() == 2, 1.08, 1.05)
    trig_5 = ref_adj * pct_b3
    b3_valid = (ao_adj < trig_5) & (df["adj_high_t1"].to_numpy(dtype=np.float64) >= trig_5) & (trig_5 <= zt_adj * 0.99)
    b3_px = np.where(b3_valid, np.minimum(zt_adj, trig_5 * 1.005), np.nan)
    print(f"[Discover 2c/4] Simulating exits for Route B3 (+5%/+8% surge break, n={int(b3_valid.sum()):,})...")
    res_b3 = simulate_exits_for_candidates(t1_arr, j_arr, b3_px, data, ["H1_CLOSE", "H2_CLOSE", "DYN_RELAY_TREE", "DYN_MA5_TRAIL"])
    for m, (gr, eti, dd) in res_b3.items():
        df[f"rb3_gr_{m}"] = gr.astype(np.float32)
        df[f"rb3_ex_{m}"] = eti
    df["rb3_valid"] = b3_valid

    # Save candidate cache & date/csi300 meta
    cache_pq = HERE / "_cache_candidates.parquet"
    df.to_parquet(cache_pq, index=False)
    meta_np = {"dates": data["dates"].tolist(), "csi300_c": data["csi300_c"].tolist()}
    with open(HERE / "_cache_meta.json", "w") as f:
        json.dump(meta_np, f)
    print(f"[Discover 3/4] Saved {len(df):,} rows to {cache_pq.name}. Running IS (2021-2023) baseline & factor atlas...")

    # STRICTLY IS (2021-2023) EXPLORATION ONLY!
    is_m = (df["buy_date"] >= "2021-01-01") & (df["buy_date"] <= "2023-12-31")
    is_df = df[is_m].copy()

    # Define Prior patterns & Pullback patterns
    p_defs = {
        "P1_5d15": is_df["f_mg5_prev"] >= 0.15,
        "P2_zt3d": is_df["f_zt3d_prev"] >= 1,
        "P3_thrust": (is_df["f_zt3d_prev"] >= 1) | (is_df["f_mr3d_prev"] >= np.where(is_df["board"] == 2, 0.12, 0.08)),
        "P4_trend": (is_df["f_r20_prev"] >= 0.15) & (is_df["ma_bull_prev"] == 1) & (is_df["f_mr5d_prev"] >= np.where(is_df["board"] == 2, 0.11, 0.08)),
    }
    d_defs = {
        "D1_neg": (is_df["f_ret_t"] >= -0.08) & (is_df["f_ret_t"] <= -0.005),
        "D2_yin": (is_df["f_body_pct_t"] < 0) & (is_df["f_ret_t"] >= -0.09) & (is_df["f_ret_t"] <= 0.02),
        "D3_ma5sup": (is_df["f_ret_t"] >= -0.07) & (is_df["f_ret_t"] <= 0.01) & ((is_df["f_body_pct_t"] < 0) | (is_df["f_upper_shadow_t"] >= 0.25)) & (is_df["f_low_vs_ma5_t"] <= 0.015) & (is_df["f_bias_ma10_t"] >= -0.02),
        "D4_shrk_dip": (is_df["f_ret_t"] >= -0.06) & (is_df["f_ret_t"] <= -0.003) & (is_df["f_body_pct_t"] < 0) & (is_df["f_vol_prev_ratio"] <= 1.2),
    }

    print("\n=== IS (2021-2023) BASELINE MATRIX (0.30% friction, H1_CLOSE & H2_CLOSE) ===")
    for b_lbl, bm in [("10cm", is_df["board"] == 1), ("20cm", is_df["board"] == 2)]:
        print(f"\n--- Board: {b_lbl} ---")
        for pn, pm in p_defs.items():
            for dn, dm in d_defs.items():
                sub = is_df[bm & pm & dm]
                # Route A1: open +0.5%..+5.5%, Route A2: open -1%..+4%, Route A_deep: open -5%..-0.5%, Route B1: yhigh brk, Route B3: +5%/+8% brk
                ra1 = sub[(sub["f_open_gap_t1"] >= 0.005) & (sub["f_open_gap_t1"] <= 0.055)]
                ra2 = sub[(sub["f_open_gap_t1"] >= -0.01) & (sub["f_open_gap_t1"] <= 0.04)]
                rad = sub[(sub["f_open_gap_t1"] >= -0.05) & (sub["f_open_gap_t1"] <= -0.005)]
                rb1 = sub[sub["rb1_valid"]]
                rb3 = sub[sub["rb3_valid"]]

                def fmt(s_df, col):
                    if len(s_df) < 20:
                        return f"n={len(s_df)}"
                    v = (1.0 + s_df[col].dropna()) * 0.997 - 1.0
                    return f"n={len(v)} wr={(v>0).mean()*100:.1f}% m={v.mean()*100:+.2f}%"

                print(f"  {pn:9s} x {dn:11s} | A(+0.5~5.5) H1:{fmt(ra1,'ra_gr_H1_CLOSE')} H2:{fmt(ra1,'ra_gr_H2_CLOSE')} | A(-1~4) H1:{fmt(ra2,'ra_gr_H1_CLOSE')} | A(-5~-0.5) H1:{fmt(rad,'ra_gr_H1_CLOSE')} | B1_yh H1:{fmt(rb1,'rb1_gr_H1_CLOSE')} | B3_5/8 H1:{fmt(rb3,'rb3_gr_H1_CLOSE')}")

    # Factor screening on IS using base pool (P3_thrust & D2_yin/D1_neg) for Route A (-1%..+5.5%) and Route B1
    print("\n=== IS (2021-2023) UNIVARIATE FACTOR SCREENING (P3_thrust & D1/D2 union) ===")
    pool_base = is_df[
        p_defs["P3_thrust"]
        & ((is_df["f_ret_t"] >= -0.08) & (is_df["f_ret_t"] <= 0.01) & ((is_df["f_body_pct_t"] < 0) | (is_df["f_ret_t"] <= -0.005)))
    ].copy()
    pool_a = pool_base[(pool_base["f_open_gap_t1"] >= -0.01) & (pool_base["f_open_gap_t1"] <= 0.055)].copy()
    pool_b1 = pool_base[pool_base["rb1_valid"]].copy()

    fac_cols = [c for c in df.columns if c.startswith("f_")]
    for b_lbl, b_val in [("10cm", 1), ("20cm", 2)]:
        for r_lbl, p_df, ret_col in [
            (f"{b_lbl}_RouteA_H1", pool_a[pool_a["board"] == b_val], "ra_gr_H1_CLOSE"),
            (f"{b_lbl}_RouteA_DYN", pool_a[pool_a["board"] == b_val], "ra_gr_DYN_RELAY_TREE"),
            (f"{b_lbl}_RouteB1_H1", pool_b1[pool_b1["board"] == b_val], "rb1_gr_H1_CLOSE"),
        ]:
            print(f"\n--- Top IS Factor Spreads: {r_lbl} (n={len(p_df)}) ---")
            y = (1.0 + p_df[ret_col]) * 0.997 - 1.0
            rows = []
            for fc in fac_cols:
                x = p_df[fc]
                valid = x.notna() & y.notna()
                if valid.sum() < 100:
                    continue
                xv, yv = x[valid], y[valid]
                if xv.nunique() <= 3:
                    # Binary / discrete
                    g1 = yv[xv == xv.max()]
                    g0 = yv[xv == xv.min()]
                    spread = g1.mean() - g0.mean()
                    rows.append((fc, f"bin({xv.min()}->{xv.max()})", len(g0), g0.mean()*100, len(g1), g1.mean()*100, spread*100, (g1>0).mean()*100))
                else:
                    q20, q80 = xv.quantile(0.20), xv.quantile(0.80)
                    g_lo = yv[xv <= q20]
                    g_hi = yv[xv >= q80]
                    if len(g_lo) < 20 or len(g_hi) < 20:
                        continue
                    spread = g_hi.mean() - g_lo.mean()
                    rows.append((fc, f"Q5-Q1({q20:.2g}..{q80:.2g})", len(g_lo), g_lo.mean()*100, len(g_hi), g_hi.mean()*100, spread*100, (g_hi>0).mean()*100))
            rows.sort(key=lambda r: abs(r[6]), reverse=True)
            for fc, desc, n0, m0, n1, m1, sp, wr1 in rows[:18]:
                print(f"  {fc:22s} {desc:22s} | lo({n0:4d})={m0:+.2f}% vs hi({n1:4d})={m1:+.2f}% (wr={wr1:.1f}%) | spread={sp:+.2f}%")

    print(f"\n[Discover 4/4] Done in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
