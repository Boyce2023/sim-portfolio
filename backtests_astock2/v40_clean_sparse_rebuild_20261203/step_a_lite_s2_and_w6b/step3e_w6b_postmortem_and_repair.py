#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3e_w6b_postmortem_and_repair.py — Honest forensic postmortem of why W6B_V1 (0.934x)
and W6B_V2 (0.601x) had negative VAULT / 2026 compounding, plus check EOD_FORCE_EXIT on W6B trunc2024.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import rss_mb, slice_metrics_and_sel_alpha  # noqa: E402
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_scorecard import compute_wave6b_scorecard  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


def main() -> None:
    p_iv = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    p_v = pd.read_parquet(W6B_DIR / "_cache/pool_vault.parquet")
    f_iv = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    f_v = pd.read_parquet(W6B_DIR / "_cache/fwd_vault.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    pool = pd.concat([p_iv, p_v], ignore_index=True)
    fwd = pd.concat([f_iv, f_v], ignore_index=True)
    del p_iv, p_v, f_iv, f_v; gc.collect()

    max_date = str(cal_df["date"].astype(str).max())
    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    print("oc_ez cols:", list(oc_ez.columns), flush=True)
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net_ez"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)

    sd = pool["sig_date"].astype(str)
    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    for label, m in [
        ("IS", sd <= "2023-12-31"),
        ("VAL_EX924", (sd >= "2024-01-01") & (sd <= "2025-06-30") & (~((sd >= "2024-09-24") & (sd <= "2024-10-10")))),
        ("VAULT", sd >= "2025-07-01"),
        ("Y2025H2", (sd >= "2025-07-01") & (sd <= "2025-12-31")),
        ("Y2026", sd >= "2026-01-01"),
    ]:
        ok_r = m & np.isfinite(pool["raw_net_ez"])
        ok_h = ok_r & gm_hyg
        print(f"  Raw pool {label:10s}: n={ok_r.sum():5d} mean={pool.loc[ok_r, 'raw_net_ez'].mean()*100:+.2f}% | HYG n={ok_h.sum():5d} mean={pool.loc[ok_h, 'raw_net_ez'].mean()*100:+.2f}%", flush=True)

    # Check original 52-DOF Wave 6B vs W6B_V2 in VAULT & Y2026
    import json
    with open(W6B_DIR / "round_9_frozen_params.json") as f:
        r9 = json.load(f)
    r9_p = r9.get("params", r9)
    pool["_sc_orig"] = compute_wave6b_scorecard(pool, r9_p, return_parts=False)
    gm_orig = np.ones(len(pool), dtype=bool)
    ew_map = pool[np.isfinite(pool["raw_net_ez"])].groupby("sig_date")["raw_net_ez"].mean().to_dict()
    sim_o = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc_orig", 60.0, "dist_ma60", gm_orig, "2021-03-01", max_date, rt_bps=30.0)
    for k, lo, hi, ex9 in [("IS", "2021-03-01", "2023-12-31", False), ("VALex", "2024-01-01", "2025-06-30", True), ("VAULT", "2025-07-01", max_date, False), ("Y2026", "2026-01-01", max_date, False)]:
        mm = slice_metrics_and_sel_alpha(sim_o, ew_map, lo, hi, exclude_924=ex9)
        print(f"  Orig_52DOF {k:6s}: mult={mm['mult']:5.2f}x n={mm['n']:2d} sel={mm['sel_alpha_pp']}pp", flush=True)

    # Print V2 VAULT trades to see WHY V2 lost in 2026!
    tr2 = pd.read_csv(WORK_DIR / "lite_w6b_trades.csv")
    print("\n  W6B_V2 VAULT trades (2025/07-2026/12):")
    print(tr2[tr2["entry_date"] >= "2025-07-01"][["sig_date", "entry_date", "exit_date", "code", "name", "score", "ret_pct", "exit_reason"]].to_string(index=False))

    # Also check IS-only top feature IC INSIDE gm_hyg across IS, VALex, VAULT (purely diagnostic!)
    pool["_d60"] = -pool["dist_ma60"].fillna(0.15)
    pool["_pt"] = -pool["prev_turn"].fillna(4.0)
    pool["_rt"] = -pool["real_turn_pct"].fillna(10.0)
    pool["_seal"] = -pool["stk_seal_to_fmv_pct"].fillna(1.0)
    pool["_lhb"] = pool["t2_bsub_lhb_net_thm_bps"].fillna(0.0)
    pool["_bcn"] = pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0)
    pool["_mkt"] = pool["mkt_up_ratio"].fillna(0.5)
    pool["_r20"] = -pool["ret_20d_ex_t0"].fillna(0.1)
    pool["_op2"] = -pool["t2_op_ret"].fillna(0.0)
    pool["_cl1"] = -pool["t1_cl_ret"].fillna(0.0)
    pool["_pos120"] = -pool["pos_120d_box"].fillna(0.5)
    pool["_sp1"] = pool["t2_bsub_sp1"].fillna(0.3)
    print("\n  Spearman IC inside gm_hyg by regime (IS / VALex / VAULT):")
    from scipy.stats import spearmanr
    for fc in ["_d60", "_pt", "_rt", "_seal", "_lhb", "_bcn", "_mkt", "_r20", "_op2", "_cl1", "_pos120", "_sp1"]:
        ics = []
        for m in [sd <= "2023-12-31", (sd >= "2024-01-01") & (sd <= "2025-06-30"), sd >= "2025-07-01"]:
            sub = m & gm_hyg & np.isfinite(pool["raw_net_ez"]) & np.isfinite(pool[fc])
            ics.append(round(float(spearmanr(pool.loc[sub, fc], pool.loc[sub, "raw_net_ez"]).statistic), 4))
        print(f"    {fc:8s}: IS={ics[0]:+.4f} | VAL={ics[1]:+.4f} | VAULT={ics[2]:+.4f}", flush=True)


if __name__ == "__main__":
    main()
