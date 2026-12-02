#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_is_design_and_cal.py
Step 2: STRICTLY In-Sample (IS: 2021-01-04 .. 2024-12-31) calibration & architecture comparison
across Candidate Families A, B, C, D. Uses ONLY truncated caches (NF_TRUNC / BD_TRUNC <= 2024-12-31)
and df[df['split']=='IS'] so ZERO OOS (2025-2026) or 2026/11/27 leakage is physically possible.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_policy_v3_drawdown_stratification_20261202")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def main() -> None:
    df_all = pd.read_parquet(OUT_DIR / "s1_policy_candidates.parquet")
    # HARD ISOLATION: Strictly IS (<= 2024-12-31) ONLY!
    df_is = df_all[df_all["split"] == "IS"].copy()
    assert df_is["date"].max() <= "2024-12-31"
    del df_all

    df_is = lib.compute_candidate_scores(df_is)
    print(f"IS candidates loaded: {len(df_is)} rows across {df_is['date'].nunique()} policy days ({df_is['date'].min()}..{df_is['date'].max()})")

    ctx = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str="2024-12-31")
    lib.extend_ctx_with_candidates(ctx, lib.NF_TRUNC, df_is, cutoff_str="2024-12-31")
    env = ctx["env"]
    print(f"Truncated IS ctx loaded & extended: T={env.T} ({env.dates[0]}..{env.dates[-1]}), M={env.M}, RSS={rss_mb()} MB")

    IS_WIN = (("IS", "2021-01-04", "2024-12-31"),)
    YR_WINS = tuple((f"Y{y}", f"{y}-01-01", f"{y}-12-31") for y in (2021, 2022, 2023, 2024))

    # 1. Baseline IS verification (BD_TRUNC exact vs reconstructed score_v3)
    res_s1_base_b, _ = vs.sim_v32(ctx, strat_spec={"S1": ("S1", 133, 40)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip")
    res_v32_base_b, _ = vs.sim_v32(ctx, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")
    res_v32_base_a, _ = vs.sim_v32(ctx, strat_spec=vs.V32_SPEC, mode="PEAK_IN_WINDOW", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")
    res_no_s1_b, _ = vs.sim_v32(ctx, strat_spec={k: v for k, v in vs.V32_SPEC.items() if k != "S1"}, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")

    b_s1 = lib.eval_windows(env, res_s1_base_b, IS_WIN)["IS"]
    b_v32_b = lib.eval_windows(env, res_v32_base_b, IS_WIN)["IS"]
    b_v32_a = lib.eval_windows(env, res_v32_base_a, IS_WIN)["IS"]
    b_nos1 = lib.eval_windows(env, res_no_s1_b, IS_WIN)["IS"]

    print(f"\n[IS Baseline Mode_B] S1_ORIG_H40: n={b_s1['n_trades']} wr={b_s1['win_rate_pct']}% mean={b_s1['mean_ret_pct']}% med={b_s1['med_ret_pct']}% mult={b_s1['mult']:.3f}x ex3={b_s1['ex_top3_mult']:.3f}x mdd={b_s1['mdd_pct']}% cal={b_s1['calmar']}")
    print(f"[IS Baseline Mode_B] V32_ORIG:    n={b_v32_b['n_trades']} (S1={b_v32_b['n_S1']}) wr={b_v32_b['win_rate_pct']}% mean={b_v32_b['mean_ret_pct']}% mult={b_v32_b['mult']:.3f}x ex3={b_v32_b['ex_top3_mult']:.3f}x mdd={b_v32_b['mdd_pct']}% cal={b_v32_b['calmar']}")
    print(f"[IS Baseline Mode_B] V32_NO_S1:   n={b_nos1['n_trades']} wr={b_nos1['win_rate_pct']}% mult={b_nos1['mult']:.3f}x mdd={b_nos1['mdd_pct']}% cal={b_nos1['calmar']}")
    print(f"[IS Baseline Mode_A] V32_ORIG:    n={b_v32_a['n_trades']} mult={b_v32_a['mult']:.1f}x mdd={b_v32_a['mdd_pct']}%")

    # Score distributions in IS
    cands_cols = [
        ("D1_clip0", "sc_D1_clip0", [125, 130, 133, 138, 143]),
        ("D2_dropR1", "sc_D2_dropR1", [115, 120, 125, 130, 135]),
        ("D3_softR1", "sc_D3_softR1", [125, 130, 135, 140, 145]),
        ("D4_regimedR1", "sc_D4_regimedR1", [130, 135, 140, 145, 150]),
        ("A_dual", "sc_A_dual", [125, 130, 135, 140, 145, 150, 155]),
        ("A2_tight", "sc_A2_tight", [125, 130, 135, 140, 145, 150, 155]),
        ("B_matrix", "sc_B_matrix", [125, 130, 135, 140, 145, 150, 155]),
        ("C_sec_lead", "sc_C_sector_leader", [120, 125, 130, 135, 140, 145, 150]),
        ("C2_top3_sec", "sc_C2_top3_sec", [120, 125, 130, 135, 140, 145, 150]),
    ]

    print("\n=== IS Score Quantiles (Max per day across 70 IS days) ===")
    for nm, col, _ in cands_cols:
        dmax = df_is.groupby("date")[col].max()
        q = dmax.quantile([0.5, 0.7, 0.8, 0.9, 1.0]).round(1).to_dict()
        print(f"  {nm:13s}: daily_max p50={q[0.5]} p70={q[0.7]} p80={q[0.8]} p90={q[0.9]} max={q[1.0]}")

    rows = []
    for nm, col, thrs in cands_cols:
        for thr in thrs:
            s1_sigs = lib.build_s1_sigs_from_df(ctx, df_is, col, thr, top_k=5)
            ovr_sigs = {k: v for k, v in ctx["sigs"].items()}
            ovr_sigs["S1"] = s1_sigs
            sp_s1 = {"S1": ("S1", thr, 40)}
            sp_v32 = dict(vs.V32_SPEC)
            sp_v32["S1"] = ("S1", thr, 40)

            r_s1_b, _ = vs.sim_v32(ctx, strat_spec=sp_s1, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr_sigs)
            r_s1_a, _ = vs.sim_v32(ctx, strat_spec=sp_s1, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr_sigs)
            r_v32_b, _ = vs.sim_v32(ctx, strat_spec=sp_v32, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr_sigs)
            r_v32_a, _ = vs.sim_v32(ctx, strat_spec=sp_v32, mode="PEAK_IN_WINDOW", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr_sigs)

            e_s1_b = lib.eval_windows(env, r_s1_b, IS_WIN)["IS"]
            e_s1_a = lib.eval_windows(env, r_s1_a, IS_WIN)["IS"]
            e_v32_b = lib.eval_windows(env, r_v32_b, IS_WIN)["IS"]
            e_v32_a = lib.eval_windows(env, r_v32_a, IS_WIN)["IS"]
            yr_v32 = lib.eval_windows(env, r_v32_b, YR_WINS)

            rows.append({
                "name": nm,
                "col": col,
                "thr": thr,
                "s1_n": e_s1_b["n_trades"],
                "s1_wr": e_s1_b["win_rate_pct"],
                "s1_mean": e_s1_b["mean_ret_pct"],
                "s1_med": e_s1_b["med_ret_pct"],
                "s1_mult": e_s1_b["mult"],
                "s1_ex1": e_s1_b["ex_top1_mult"],
                "s1_ex3": e_s1_b["ex_top3_mult"],
                "s1_mdd": e_s1_b["mdd_pct"],
                "s1_cal": e_s1_b["calmar"],
                "s1_A_mult": e_s1_a["mult"],
                "v32_n": e_v32_b["n_trades"],
                "v32_nS1": e_v32_b["n_S1"],
                "v32_wr": e_v32_b["win_rate_pct"],
                "v32_mean": e_v32_b["mean_ret_pct"],
                "v32_mult": e_v32_b["mult"],
                "v32_ex1": e_v32_b["ex_top1_mult"],
                "v32_ex3": e_v32_b["ex_top3_mult"],
                "v32_mdd": e_v32_b["mdd_pct"],
                "v32_cal": e_v32_b["calmar"],
                "v32_A_mult": e_v32_a["mult"],
                "y21_m": yr_v32["Y2021"]["mult"],
                "y22_m": yr_v32["Y2022"]["mult"],
                "y23_m": yr_v32["Y2023"]["mult"],
                "y24_m": yr_v32["Y2024"]["mult"],
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "step2_is_grid_results.csv", index=False)

    print("\n=== IS (2021-2024) Grid Results: Standalone S1 (H=40) & Merged V3.2 (Mode_B Primary) ===")
    disp = res_df[["name", "thr", "s1_n", "s1_wr", "s1_mean", "s1_mult", "s1_ex3", "s1_mdd", "v32_nS1", "v32_mult", "v32_ex3", "v32_mdd", "v32_cal", "y21_m", "y22_m", "y23_m", "y24_m"]]
    print(disp.to_string(index=False))

    # Best per family by IS V3.2 Calmar & S1 Standalone (beat baseline both S1 and V3.2)
    print("\n=== Candidates Beating Baseline on BOTH IS S1_mult (>2.130) & IS V32_mult (>4.402) & V32_cal (>0.76) ===")
    beats = res_df[(res_df["s1_mult"] > b_s1["mult"]) & (res_df["v32_mult"] > b_v32_b["mult"]) & (res_df["v32_cal"] > b_v32_b["calmar"])].sort_values(["v32_cal", "v32_mult"], ascending=False)
    print(beats[["name", "thr", "s1_n", "s1_wr", "s1_mult", "s1_mdd", "v32_nS1", "v32_mult", "v32_ex3", "v32_mdd", "v32_cal"]].to_string(index=False))
    print(f"\nDone Step 2 IS scan. Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
