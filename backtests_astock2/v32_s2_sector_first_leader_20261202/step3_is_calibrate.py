#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_is_calibrate.py
Strictly In-Sample (IS: 2021-01-04 .. 2024-12-31) calibration for S2 (Rotation V3).
ZERO OOS peeking: reads ONLY s2_elig_trunc_kpl.parquet, NF_TRUNC, BD_TRUNC, and S1 date <= 2024-12-31.
Evaluates Standalone S2 (H=10), V3.2 Merge, and V3.3 (C125) Merge + S3 overlap.
Peak RSS strictly kept < 1800 MB via early filtering + explicit gc.collect() before loading ctx_t.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import resource
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
S1_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (str(OUT_DIR), str(S1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _s2_lib as s2l  # noqa: E402
import _s1_strat_lib as s1l  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


IS_WIN = (("IS", "2021-01-04", "2024-12-31"),)

# Coarse grid cleanly calibrated on IS score densities (~1,000-4,500 eligible rows in IS)
GRID_SPECS = [
    ("ORIG", "S2_ORIG", "sc_orig", "tie_orig", (91,)),
    # Family D: Minimal Cold-Sector Isolation Gate
    ("D", "D1_cold30", "sc_D1_cold30", "tie_orig", (89, 91, 93)),
    ("D", "D2_cold20", "sc_D2_cold20", "tie_orig", (89, 91, 93)),
    ("D", "D3_cold_shr", "sc_D3_cold_shr", "tie_orig", (89, 91, 93)),
    ("D", "D4_cold35", "sc_D4_cold35", "tie_orig", (89, 91, 93)),
    # Family A: Bring sw2_el / sub-items into sc + cold penalty
    ("A", "A1_sw2el", "sc_A1_sw2el", "tie_orig", (95, 97, 99, 101, 103)),
    ("A", "A2_sub", "sc_A2_sub", "tie_orig", (99, 101, 103, 105, 107)),
    # Family B: Two-Stage Fresh Rotation Ignition Sector Top K -> Intra-Sector Leader
    ("B", "B_top6", "sc_B_top6", "tie_orig", (93, 95, 97, 99, 101)),
    ("B", "B_top10", "sc_B_top10", "tie_orig", (95, 97, 99, 101, 103)),
    ("B", "B_top14", "sc_B_top14", "tie_orig", (95, 97, 99, 101, 103)),
    ("B", "B_top10_antiS3", "sc_B_top10_antiS3", "tie_orig", (95, 97, 99, 101, 103)),
    # Family C: Two-Stage Broad Mainline Sector Top K -> Intra-Sector Leader
    ("C", "C_top6", "sc_C_top6", "tie_orig", (95, 97, 99, 101, 103)),
    ("C", "C_top10", "sc_C_top10", "tie_orig", (95, 97, 99, 101, 103)),
    ("C", "C_top14", "sc_C_top14", "tie_orig", (97, 99, 101, 103, 105)),
    ("C", "C_pure_top10", "sc_C_pure_top10", "tie_orig", (89, 91, 93)),
    ("C", "C_pure_top15", "sc_C_pure_top15", "tie_orig", (89, 91, 93)),
    # Family E: Local KPL PIT Concept Dual-Track
    ("E_KPL", "E1_kpl_top5", "sc_E1_kpl_top5", "tie_sec", (99, 101, 103, 105, 107)),
    ("E_KPL", "E1_kpl_top8", "sc_E1_kpl_top8", "tie_sec", (99, 101, 103, 105, 107)),
    ("E_KPL", "E1_kpl_top12", "sc_E1_kpl_top12", "tie_sec", (99, 101, 103, 105, 107)),
    ("E_KPL", "E1_pure_top8", "sc_E1_pure_top8", "tie_sec", (89, 91, 93)),
    ("E_DUAL", "E2_dual_res", "sc_E2_dual_res", "tie_sec", (101, 103, 105, 107, 109)),
    ("E_DUAL", "E2_both_strict", "sc_E2_both_strict", "tie_sec", (93, 95, 97, 99)),
    ("E_DUAL", "E2_dual_soft", "sc_E2_dual_soft", "tie_sec", (95, 97, 99, 101)),
    ("E_DUAL", "E3_dual_rot", "sc_E3_dual_rot", "tie_sec", (99, 101, 103, 105)),
]


def main() -> None:
    print(f"[Step3-IS] Start RSS={rss_mb()} MB")
    df_raw = pd.read_parquet(OUT_DIR / "s2_elig_trunc_kpl.parquet")
    assert str(df_raw["date"].max()) <= "2024-12-31"
    df_feat = s2l.compute_s2_families(df_raw)
    del df_raw
    gc.collect()

    # Keep only rows that pass at least one minimum grid threshold (cuts 500k -> ~30k rows!)
    keep_mask = df_feat["sc_orig"] >= 87
    sc_cols = []
    for _, _, col, _, thrs in GRID_SPECS:
        if col not in sc_cols:
            sc_cols.append(col)
        keep_mask = keep_mask | (df_feat[col] >= min(thrs))

    keep_cols = [
        "ts", "j", "date", "ticker", "name", "sw2",
        "buyable_next", "gap_pct", "s5a_strict",
        "tie_orig", "tie_sec",
    ] + [c for c in sc_cols if c not in ("ts", "j", "date", "ticker", "name", "sw2")]
    cand_df = df_feat.loc[keep_mask, keep_cols].copy().reset_index(drop=True)
    del df_feat, keep_mask
    gc.collect()
    print(f"[Step3-IS] Filtered cand_df rows={len(cand_df)}, RSS={rss_mb()} MB")

    # Load S1 candidates strictly IS <= 2024-12-31
    s1_raw = pd.read_parquet(S1_DIR / "s1_policy_candidates.parquet")
    s1_is = s1_raw[s1_raw["date"] <= "2024-12-31"].copy()
    del s1_raw
    s1_is = s1l.compute_candidate_scores(s1_is)
    s1_need = s1_is[(s1_is["sc_C_sector_leader"] >= 125) | (s1_is["score_v3"] >= 133)].copy().reset_index(drop=True)
    del s1_is
    gc.collect()

    # Load truncated V3.2 context
    ctx_t = vs.load_v32_context(s2l.NF_TRUNC, s2l.BD_TRUNC, cutoff_str="2024-12-31")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s1l.extend_ctx_with_candidates(ctx_t, s2l.NF_TRUNC, s1_need, cutoff_str="2024-12-31")
        s2l.extend_ctx_with_s2_candidates(ctx_t, s2l.NF_TRUNC, cand_df, cutoff_str="2024-12-31")
    print(f"[Step3-IS] ctx_t loaded & extended, RSS={rss_mb()} MB")

    s1_bundle_sigs = dict(ctx_t["sigs"]["S1"])
    s1_c125_sigs = s1l.build_s1_sigs_from_df(ctx_t, s1_need, "sc_C_sector_leader", 125, 5)
    del s1_need
    gc.collect()

    # Parity check on exact S2_ORIG IS standalone and merges
    ovr_base = dict(ctx_t["sigs"])
    r_s2b, _ = vs.sim_v32(
        ctx_t, strat_spec={"S2": ("S2", 91, 10)}, mode="PURE_TIME_NO_SL",
        arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S2",), s5a_mode="skip",
        sigs_override=ovr_base,
    )
    w_s2b = s2l.eval_windows(ctx_t["env"], r_s2b, IS_WIN)["IS"]
    assert w_s2b["n_trades"] == 49 and abs(w_s2b["mult"] - 3.433) < 0.002, f"S2_ORIG parity fail: {w_s2b}"
    print(f"[Step3-IS] Parity S2_ORIG IS OK: n={w_s2b['n_trades']} mult={w_s2b['mult']} mdd={w_s2b['mdd_pct']}")

    rows = []
    # Also test tie_orig vs tie_sec on key candidates so tiebreaker effect is explicitly measured
    tasks = []
    for fam, nm, col, tie_def, thrs in GRID_SPECS:
        for thr in thrs:
            tasks.append((fam, nm, col, tie_def, thr))
            if fam in ("A", "B", "C", "D") and thr == thrs[len(thrs) // 2]:
                tasks.append((fam, f"{nm}_tiesec", col, "tie_sec", thr))
            if fam in ("E_KPL", "E_DUAL") and thr == thrs[len(thrs) // 2]:
                tasks.append((fam, f"{nm}_tieorig", col, "tie_orig", thr))

    for fam, nm, col, tie_col, thr in tasks:
        if nm == "S2_ORIG":
            s2_sigs = ctx_t["sigs"]["S2"]
        else:
            s2_sigs = s2l.build_s2_sigs_from_df(ctx_t, cand_df, col, tie_col, thr, top_k=12)

        n_sig_days = sum(
            1 for ts, lst in s2_sigs.items()
            if any(c["score"] >= thr and c["buyable_next"] and not ctx_t["v3_tags"].get((ts, c["m"]), {}).get("s5a_strict", False) for c in lst)
        )
        col_stats = s2l.compute_s3_collision_stats(ctx_t, s2_sigs, thr, "2021-01-04", "2024-12-31")

        # 1) Standalone S2 Mode B
        ovr_s2 = dict(ctx_t["sigs"])
        ovr_s2["S2"] = s2_sigs
        r_sa, _ = vs.sim_v32(
            ctx_t, strat_spec={"S2": ("S2", thr, 10)}, mode="PURE_TIME_NO_SL",
            arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S2",), s5a_mode="skip",
            sigs_override=ovr_s2,
        )
        w_sa = s2l.eval_windows(ctx_t["env"], r_sa, IS_WIN)["IS"]

        # 2) Merged V3.2 (bundle S1 + orig S3/S4 + new S2)
        sp_v32 = dict(vs.V32_SPEC)
        sp_v32["S2"] = ("S2", thr, 10)
        r_v32, _ = vs.sim_v32(
            ctx_t, strat_spec=sp_v32, mode="PURE_TIME_NO_SL",
            arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
            sigs_override=ovr_s2,
        )
        w_v32 = s2l.eval_windows(ctx_t["env"], r_v32, IS_WIN)["IS"]

        # 3) Merged V3.3 (S1 C_sec_lead_125 + orig S3/S4 + new S2)
        ovr_v33 = dict(ovr_s2)
        ovr_v33["S1"] = s1_c125_sigs
        sp_v33 = dict(sp_v32)
        sp_v33["S1"] = ("S1", 125, 40)
        r_v33, _ = vs.sim_v32(
            ctx_t, strat_spec=sp_v33, mode="PURE_TIME_NO_SL",
            arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
            sigs_override=ovr_v33,
        )
        w_v33 = s2l.eval_windows(ctx_t["env"], r_v33, IS_WIN)["IS"]

        rows.append({
            "family": fam,
            "variant": nm,
            "score_col": col,
            "tie_col": tie_col,
            "thr": int(thr),
            "sig_days": n_sig_days,
            # Standalone S2
            "sa_n": w_sa["n_trades"],
            "sa_mult": w_sa["mult"],
            "sa_cagr": w_sa["cagr_pct"],
            "sa_mdd": w_sa["mdd_pct"],
            "sa_sharpe": w_sa["sharpe"],
            "sa_wr": w_sa["win_rate_pct"],
            "sa_payoff": w_sa["payoff_ratio"],
            "sa_ex1": w_sa["ex_top1_mult"],
            "sa_ex3": w_sa["ex_top3_mult"],
            # Merged V3.2
            "v32_n": w_v32["n_trades"],
            "v32_nS2": w_v32["n_S2"],
            "v32_mult": w_v32["mult"],
            "v32_cagr": w_v32["cagr_pct"],
            "v32_mdd": w_v32["mdd_pct"],
            "v32_sharpe": w_v32["sharpe"],
            "v32_wr": w_v32["win_rate_pct"],
            "v32_ex3": w_v32["ex_top3_mult"],
            # Merged V3.3
            "v33_n": w_v33["n_trades"],
            "v33_nS2": w_v33["n_S2"],
            "v33_mult": w_v33["mult"],
            "v33_cagr": w_v33["cagr_pct"],
            "v33_mdd": w_v33["mdd_pct"],
            "v33_sharpe": w_v33["sharpe"],
            "v33_wr": w_v33["win_rate_pct"],
            "v33_ex3": w_v33["ex_top3_mult"],
            # S3 Collision
            "s3_both_days": col_stats["n_both_s2_s3_days"],
            "s3_same_sw2": col_stats["n_same_sw2"],
            "s3_same_sw2_pct": col_stats["same_sw2_pct_of_both"],
            "s3_same_tk": col_stats["n_same_ticker"],
        })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "step3_is_grid.csv", index=False)

    print("\n=== IS TOP STANDALONE & MERGE SUMMARY (sorted by v33_mult * sa_mult score, keeping all families) ===")
    for fam in ("ORIG", "D", "A", "B", "C", "E_KPL", "E_DUAL"):
        sub = res_df[res_df["family"] == fam].sort_values(["v33_mult", "sa_mult"], ascending=False)
        print(f"\n--- Family {fam} ---")
        cols_disp = [
            "variant", "tie_col", "thr", "sig_days",
            "sa_n", "sa_mult", "sa_mdd", "sa_wr", "sa_ex3",
            "v32_mult", "v32_mdd", "v32_nS2",
            "v33_mult", "v33_mdd", "v33_ex3", "s3_same_sw2_pct",
        ]
        print(sub[cols_disp].to_string(index=False))

    print(f"\n[Step3-IS] Done. Saved step3_is_grid.csv ({len(res_df)} rows). Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
