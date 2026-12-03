#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Track 3 Master Runner:
1. Build strictly PIT candidate dataset (2021-01-01 .. 2026-11-30) & 34 features.
2. Run 3-window expanding Walk-Forward with 5-day Purge/Embargo (Base_R1, M1_Ridge, M1B_RankIC, M2_HistGBDT, M3A_Phys7, M3B_Ortho4).
3. Evaluate H1/H2/H3/DynTree under 30/100/120 bps slippage (Daily EW & 1-Slot Rotation, D15 metrics + OOS_ex924).
4. Evaluate High-Conviction Selective Thresholds, Double-Hottest & s5a_trap diagnostics, 20cm fuse slices, and V23.0 Empty-Day Marginal Gain.
5. Run 2024-12-31 Physical Truncation Proof (diff == 0.0) and save summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker")
sys.path.insert(0, str(OUT_DIR))

import data_and_features as daf  # noqa: E402
import walkforward_models as wfm  # noqa: E402
import backtest_engine as bte  # noqa: E402


def _load_or_build(use_cache: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    p_cand = OUT_DIR / "cand_pit_cache.parquet"
    p_cal = OUT_DIR / "cal_pit_cache.parquet"
    p_ctx = OUT_DIR / "exec_ctx_cache.npz"
    if use_cache and p_cand.exists() and p_cal.exists() and p_ctx.exists():
        cand = pd.read_parquet(p_cand)
        cal = pd.read_parquet(p_cal)
        npz = np.load(p_ctx)
        ctx = {
            "dates": cal["date"].tolist(),
            "ao": npz["ao"], "ac": npz["ac"], "dt_px": npz["dt_px"],
            "cl": npz["cl"], "hi": npz["hi"], "vol": npz["vol"],
        }
        return cand, cal, ctx
    cand, cal, ctx = daf.build_pit_dataset()
    cand.to_parquet(p_cand, index=False)
    cal.to_parquet(p_cal, index=False)
    np.savez_compressed(p_ctx, ao=ctx["ao"], ac=ctx["ac"], dt_px=ctx["dt_px"], cl=ctx["cl"], hi=ctx["hi"], vol=ctx["vol"])
    return cand, cal, ctx


def _slice_diagnostics(cand: pd.DataFrame, oos: pd.DataFrame) -> dict:
    """Compute OOS & IS diagnostic slices: Double-Hottest, s5a_trap, 10cm vs 20cm, Type A vs B, 20cm>=16 fuse, hot mkt."""
    def stats_blk(df: pd.DataFrame) -> dict:
        if df.empty:
            return {"n": 0}
        return {
            "n": int(len(df)),
            "h1_gross_pct": round(float(df["ret_h1"].mean() * 100.0), 3),
            "h2_gross_pct": round(float(df["ret_h2"].mean() * 100.0), 3),
            "h3_gross_pct": round(float(df["ret_h3"].mean() * 100.0), 3),
            "dyn_gross_pct": round(float(df["ret_dyn"].mean() * 100.0), 3),
            "dyn_wr_pct": round(float((df["ret_dyn"] > 0).mean() * 100.0), 2),
        }

    is_df = cand[cand["date"] <= "2023-12-31"]
    oos24 = oos[oos["date"] <= "2024-12-31"]
    oos25_26 = oos[oos["date"] >= "2025-01-01"]
    oos_ex924 = oos[~((oos["date"] >= "2024-09-20") & (oos["date"] <= "2024-10-15"))]

    out = {
        "double_hottest_check": {
            "IS_21_23": {str(k): stats_blk(g) for k, g in is_df.groupby("double_hottest_flag")},
            "OOS_2024": {str(k): stats_blk(g) for k, g in oos24.groupby("double_hottest_flag")},
            "OOS_25_26": {str(k): stats_blk(g) for k, g in oos25_26.groupby("double_hottest_flag")},
        },
        "s5a_trap_check": {
            "IS_21_23": {str(k): stats_blk(g) for k, g in is_df.groupby("s5a_trap_risk")},
            "OOS_25_26": {str(k): stats_blk(g) for k, g in oos25_26.groupby("s5a_trap_risk")},
        },
        "oos_ex924_board": {
            "10cm": stats_blk(oos_ex924[oos_ex924["is_20cm"] < 0.5]),
            "20cm": stats_blk(oos_ex924[oos_ex924["is_20cm"] > 0.5]),
        },
        "oos_ex924_cand_type": {k: stats_blk(g) for k, g in oos_ex924.groupby("cand_type")},
        "oos_ex924_regime": {
            "20cm_fuse_ge16": stats_blk(oos_ex924[oos_ex924["mkt_20cm_zt_cnt"] >= 16]),
            "20cm_normal_lt16": stats_blk(oos_ex924[oos_ex924["mkt_20cm_zt_cnt"] < 16]),
            "hot_vol_ge115": stats_blk(oos_ex924[oos_ex924["mkt_amt_ratio20"] >= 1.15]),
            "cool_vol_lt115": stats_blk(oos_ex924[oos_ex924["mkt_amt_ratio20"] < 1.15]),
        },
    }
    return out


def _truncation_proof(cand_full: pd.DataFrame) -> dict:
    """Prove 0.0 lookahead by physically truncating raw input data at 2024-12-31."""
    cand_tr, _, _ = daf.build_pit_dataset(cutoff_date="2024-12-31")
    chk_end = "2024-12-20"
    a = cand_full[cand_full["date"] <= chk_end].sort_values(["date", "ticker"]).reset_index(drop=True)
    b = cand_tr[cand_tr["date"] <= chk_end].sort_values(["date", "ticker"]).reset_index(drop=True)
    same_keys = (len(a) == len(b)) and bool((a["date"] == b["date"]).all()) and bool((a["ticker"] == b["ticker"]).all())
    if not same_keys:
        return {"pass": False, "n_full": len(a), "n_trunc": len(b)}
    diff_cols = daf.MODEL_FEATURES + ["ret_h1", "ret_h2", "ret_h3", "ret_dyn"]
    max_diff = float(np.max(np.abs(a[diff_cols].to_numpy(np.float64) - b[diff_cols].to_numpy(np.float64))))
    return {"pass": bool(max_diff < 1e-6), "n_checked": int(len(a)), "max_abs_diff": max_diff}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--skip-trunc", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cand_df, cal_df, ctx = _load_or_build(args.use_cache)
    oos_df, wf_diag = wfm.run_walkforward_models(cand_df, cal_df)

    models = [
        ("Base_R1", "score_base_r1", None),
        ("M1_Ridge", "score_m1_ridge", None),
        ("M1B_RankIC", "score_m1b_rankic", None),
        ("M2_HistGBDT", "score_m2_hgbt", None),
        ("M3A_Phys7", "score_m3a_phy7", None),
        ("M3B_Ortho4", "score_m3b_ortho4", None),
        ("M3C_Chase4", "score_m3c_chase4", None),
    ]

    # Selective high-conviction threshold checks (purely rolling-IS quantiles for ML, fixed physical score for M3)
    # Compute rolling OOS top-10% per-window threshold derived STRICTLY from IS quantiles or fixed integer tiers
    eval_grid = {}
    for m_name, sc_col, thr in models:
        eval_grid[m_name] = {}
        for ex_mode in ("h1", "h2", "h3", "dyn"):
            eval_grid[m_name][ex_mode] = bte.evaluate_model_portfolio(
                oos_df, sc_col, cal_df, ctx, exit_mode=ex_mode, top_k_ew=3, min_score=thr,
            )

    # Selective threshold tests (e.g., M3B >= 80, M3A >= 66, M2_HistGBDT >= 0.005, M1_Ridge >= 0.005)
    selective = {}
    sel_specs = [
        ("M1_Ridge_ge005", "score_m1_ridge", 0.005),
        ("M1_Ridge_ge010", "score_m1_ridge", 0.010),
        ("M2_HistGBDT_ge005", "score_m2_hgbt", 0.005),
        ("M2_HistGBDT_ge010", "score_m2_hgbt", 0.010),
        ("M3A_Phys7_ge66", "score_m3a_phy7", 66.0),
        ("M3A_Phys7_ge74", "score_m3a_phy7", 74.0),
        ("M3B_Ortho4_ge76", "score_m3b_ortho4", 76.0),
        ("M3B_Ortho4_ge84", "score_m3b_ortho4", 84.0),
        ("M3C_Chase4_ge80", "score_m3c_chase4", 80.0),
        ("M3C_Chase4_ge86", "score_m3c_chase4", 86.0),
    ]
    for s_name, sc_col, thr in sel_specs:
        selective[s_name] = {
            "h2": bte.evaluate_model_portfolio(oos_df, sc_col, cal_df, ctx, exit_mode="h2", top_k_ew=3, min_score=thr),
            "dyn": bte.evaluate_model_portfolio(oos_df, sc_col, cal_df, ctx, exit_mode="dyn", top_k_ew=3, min_score=thr),
        }

    # V23.0 empty-day marginal gain across models (H2 & DynTree)
    v23_marginal = {}
    for m_name, sc_col, thr in [
        ("Base_R1", "score_base_r1", None),
        ("M1_Ridge", "score_m1_ridge", None),
        ("M2_HistGBDT", "score_m2_hgbt", None),
        ("M3A_Phys7", "score_m3a_phy7", None),
        ("M3B_Ortho4", "score_m3b_ortho4", None),
        ("M3B_Ortho4_ge76", "score_m3b_ortho4", 76.0),
        ("M3C_Chase4_ge80", "score_m3c_chase4", 80.0),
        ("M2_HistGBDT_ge005", "score_m2_hgbt", 0.005),
    ]:
        v23_marginal[m_name] = {
            "h2": bte.evaluate_v23_empty_slot_marginal(oos_df, sc_col, cal_df, ctx, exit_mode="h2", min_score=thr),
            "dyn": bte.evaluate_v23_empty_slot_marginal(oos_df, sc_col, cal_df, ctx, exit_mode="dyn", min_score=thr),
        }

    slices = _slice_diagnostics(cand_df, oos_df)
    trunc = {"skipped": True} if args.skip_trunc else _truncation_proof(cand_df)

    # Save OOS predictions for deeper inspection if needed
    oos_df.to_parquet(OUT_DIR / "oos_predictions.parquet", index=False)

    summary = {
        "meta": {
            "cand_total": int(len(cand_df)),
            "oos_total": int(len(oos_df)),
            "date_range": [str(cand_df["date"].min()), str(cand_df["date"].max())],
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "walkforward_diagnostics": wf_diag,
        "eval_grid": eval_grid,
        "selective_thresholds": selective,
        "v23_empty_marginal": v23_marginal,
        "slice_diagnostics": slices,
        "truncation_proof_20241231": trunc,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved summary.json in {time.time() - t0:.2f}s | trunc_pass={trunc.get('pass')}")


if __name__ == "__main__":
    main()
