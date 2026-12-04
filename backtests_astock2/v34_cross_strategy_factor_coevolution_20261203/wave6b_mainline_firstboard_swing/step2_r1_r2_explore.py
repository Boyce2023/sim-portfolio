#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_r1_r2_explore.py — Round 1 (IS Baseline Anatomy) & Round 2 (250+ PIT Atlas & Slicing)."""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from _wave6b_atlas import build_is_factor_atlas, run_is_structure_slicing
from _wave6b_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, W6B_DIR, gcol, pwl, rss_mb
from _wave6b_metrics import compute_metrics_slice, greedy_ortho_prune
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "pool_isval.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "fwd_isval.parquet")
    cal_df = pd.read_parquet(CACHE_DIR / "cal_full.parquet")
    assert str(df["sig_date"].max()) <= VAL_HI, "LOCKBOX VIOLATION: VAULT FOUND IN ISVAL"

    is_m = (df["sig_date"].astype(str) <= IS_HI).to_numpy(bool)
    df_is = df.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    cal_is = cal_df[cal_df["date"] <= IS_HI].reset_index(drop=True)

    # Neutral naive continuous baseline score (pure Table 2 track4_no_brk + tiny tie)
    df_is["sc_naive"] = np.clip(50.0 + 0.35 * (gcol(df_is, "t2_bsub_t4_nb", 50.0) - 50.0), 0.0, 100.0)
    df_is["tie_naive"] = gcol(df_is, "stk_amt_mkt_bps", 0.0)
    g_all = np.ones(len(df_is), dtype=bool)
    g_10 = df_is["is_20cm"].to_numpy(int) == 0
    g_20 = df_is["is_20cm"].to_numpy(int) == 1

    # --- ROUND 1: IS Baseline Anatomy (Mode A vs Mode B, Full/10cm/20cm, Exit Horizons) ---
    exit_cfgs = [
        ("MODE_A", "FIX_5D", {"mode": "FIXED", "h": 5}),
        ("MODE_A", "FIX_10D", {"mode": "FIXED", "h": 10}),
        ("MODE_A", "FIX_15D", {"mode": "FIXED", "h": 15}),
        ("MODE_A", "FIX_20D", {"mode": "FIXED", "h": 20}),
        ("MODE_A", "MA5_H20", {"mode": "MA_BREAK", "ma_len": 5, "h_min": 2, "h": 20}),
        ("MODE_A", "MA10_H20", {"mode": "MA_BREAK", "ma_len": 10, "h_min": 3, "h": 20}),
        ("MODE_A", "T2HARV_H15", {"mode": "T2_HARV", "h_min": 3, "h": 15, "t2_kind": "ABRK_OR_DEG", "req_ma5": True}),
        ("MODE_B", "FIX_5D", {"mode": "FIXED", "h": 5}),
        ("MODE_B", "FIX_10D", {"mode": "FIXED", "h": 10}),
        ("MODE_B", "FIX_15D", {"mode": "FIXED", "h": 15}),
        ("MODE_B", "FIX_20D", {"mode": "FIXED", "h": 20}),
        ("MODE_B", "MA10_H20", {"mode": "MA_BREAK", "ma_len": 10, "h_min": 3, "h": 20}),
    ]
    out_map = {}
    r1_rows = []
    print("=== ROUND 1: IS BASELINE ANATOMY (2021-03-01 .. 2023-12-31, 30 bps) ===")
    for bm, ek, ecfg in exit_cfgs:
        out_df = precompute_swing_outcomes(df_is, fwd_is, buy_mode=bm, exit_cfg=ecfg)
        out_map[f"{bm}_{ek}"] = out_df
        for bname, gm in [("ALL", g_all), ("10CM", g_10), ("20CM", g_20)]:
            sim = run_single_slot_wave6b(df_is, fwd_is, out_df, cal_is, "sc_naive", 50.0, "tie_naive", gm, IS_LO, IS_HI, 30.0)
            m = compute_metrics_slice(sim)
            ew_mean = float(np.nanmean(out_df.loc[out_df["ok"].to_numpy(bool) & gm, "g_ret"]) - 0.0030) * 100.0
            r1_rows.append({"buy_mode": bm, "exit_key": ek, "board": bname, "ew_mean_pct": round(ew_mean, 3), **m})
            if bname == "ALL":
                print(f"  {bm:6s} {ek:10s} | ALL: {m['mult']:6.4f}x (n={m['n']:3d}, WR={m['wr_pct']:5.1f}%, MDD={m['mdd_pct']:6.2f}%, EW={ew_mean:+.3f}%)", flush=True)
            elif ek in ("FIX_10D", "MA10_H20", "FIX_15D"):
                print(f"    -> {bname:4s} {ek:10s}: {m['mult']:6.4f}x (n={m['n']:3d}, WR={m['wr_pct']:5.1f}%, EW={ew_mean:+.3f}%)", flush=True)

    pd.DataFrame(r1_rows).to_csv(CACHE_DIR / "r1_baseline_anatomy.csv", index=False)

    # --- ROUND 2: 250+ PIT Factor Atlas + Structure Slicing + Collinearity Pruning ---
    print("\n=== ROUND 2: 250+ PIT FACTOR ATLAS & STRUCTURE SLICING (IS ONLY) ===")
    def _net_ret(key: str) -> np.ndarray:
        od = out_map[key]
        return np.where(od["ok"].to_numpy(bool), od["g_ret"].to_numpy(float) - 0.0030, np.nan)

    r_h5 = _net_ret("MODE_A_FIX_5D")
    r_h10 = _net_ret("MODE_A_FIX_10D")
    r_h15 = _net_ret("MODE_A_FIX_15D")
    r_h20 = _net_ret("MODE_A_FIX_20D")
    r_mb10 = _net_ret("MODE_B_FIX_10D")

    atlas = build_is_factor_atlas(df_is, r_h5, r_h10, r_h15, r_h20, r_mb10)
    atlas.to_csv(W6B_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"  Atlas factors scanned: {len(atlas)} (dims: {atlas['dim'].value_counts().to_dict()})")

    # Top factors printout across key dims
    print("  Top 25 IS factors by |t_stat| (Mode A H10):")
    for r in atlas.head(25).itertuples(index=False):
        print(f"    {r.factor:32s} | {r.dim:26s} | IC={r.is_ic:+.4f} (t={r.t_stat:+5.2f}) | h5={r.ic_h5:+.4f} h15={r.ic_h15:+.4f} h20={r.ic_h20:+.4f} mB={r.ic_mb_h10:+.4f} | 10={r.ic_10cm:+.4f} 20={r.ic_20cm:+.4f} | sp={r.spread_bps:+.0f}bp mid={r.mid_sweet_bps:+.0f}bp")

    kept_ortho, ortho_log = greedy_ortho_prune(atlas, df_is, max_corr=0.65, max_keep=85)
    ortho_log.to_csv(W6B_DIR / "collinearity_pruned.csv", index=False)

    top_slice_f = list(dict.fromkeys(atlas.head(40)["factor"].tolist() + [
        "t1_op_ret", "t1_op_vs_mkt", "t1_op_vs_theme", "t2_bcn_rel_mkt_2d_max", "t2_bcn_rel_mcap_2d_max",
        "t2_thm_inst_rel_mkt_bps_max", "t2_bsub_t4_nb", "t2_bsub_sp2", "t2_scis_t4", "t2_bsub_waves10",
        "t2_bsub_spiral", "t2_bsub_trans_q2_q1", "t2_bsub_ex10_prior", "t2_bsub_early_r", "t2_any_brk",
        "t2_any_q3_pure", "t2_sw2_other_top1_r1", "stk_lhb_inst_to_amt", "stk_lhb_inst_to_mkt_bps",
        "lhb_lasa_buy_pct", "stk_seal_to_fmv_pct", "stk_first_seal_min", "stk_clean_seal", "is_yizi",
        "pos_60d_box", "prev_pos_60d_box", "ret_20d_ex_t0", "ret_60d_ex_t0", "dist_ma20", "ma_bull_align",
        "shrink_before_zt", "amt_ratio_20d", "real_turn_pct", "fund_cnt", "top50_pm_cnt", "t1_cl_ret", "t1_intraday_ret",
    ]))
    sl_df = run_is_structure_slicing(df_is, top_slice_f, r_h10)
    sl_df.to_csv(W6B_DIR / "structure_slicing_is.csv", index=False)

    flips = []
    for fn, grp in sl_df.groupby("factor"):
        if grp["ic"].min() < -0.02 and grp["ic"].max() > 0.02:
            mx = grp.loc[grp["ic"].idxmax()]
            mn = grp.loc[grp["ic"].idxmin()]
            flips.append({"factor": fn, "pos_slice": mx["slice"], "pos_ic": mx["ic"], "neg_slice": mn["slice"], "neg_ic": mn["ic"]})
    flips_df = pd.DataFrame(flips)
    print(f"  Ortho kept: {len(kept_ortho)} | Structure sign-flips: {len(flips_df)}")
    if not flips_df.empty:
        print(flips_df.head(15).to_string(index=False))

    (CACHE_DIR / "r1_r2_summary.json").write_text(json.dumps({
        "n_atlas": int(len(atlas)), "n_ortho_kept": int(len(kept_ortho)), "n_flips": int(len(flips_df)),
        "rss_mb": rss_mb(), "elapsed_s": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    assert rss_mb() <= 1600.0


if __name__ == "__main__":
    main()
