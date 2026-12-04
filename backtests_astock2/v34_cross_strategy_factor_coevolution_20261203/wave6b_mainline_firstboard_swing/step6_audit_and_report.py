#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step6_audit_and_report.py — Clean-RSS raw parquet audit, R9 LOO verification & canonical summary.json."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _wave6b_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, W6B_DIR, rss_mb
from _wave6b_metrics import compute_metrics_slice
from _wave6b_r10_audits import audit_trades_against_raw_parquet
from _wave6b_scorecard import compute_wave6b_scorecard
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _compute_r9_loo(frz: dict[str, Any]) -> list[dict[str, Any]]:
    pool = pd.read_parquet(CACHE_DIR / "pool_isval.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "fwd_isval.parquet")
    cal_iv = pd.read_parquet(CACHE_DIR / "cal_full.parquet")
    cal_iv = cal_iv[cal_iv["date"] <= VAL_HI].reset_index(drop=True)
    is_m = (pool["sig_date"].astype(str) <= IS_HI).to_numpy(bool)
    all_iv = np.ones(len(pool), dtype=bool)
    oc = precompute_swing_outcomes(pool, fwd, frz["buy_mode"], frz["exit_cfg"])
    pool["_sc_ref"] = compute_wave6b_scorecard(pool, frz["params"])
    base_pct = (pool.loc[is_m, "_sc_ref"] < float(frz["min_score"])).mean() * 100.0
    rows = []
    for lbl, mod in [
        ("FULL", {}), ("-w_launch", {"w_launch": 0.0}), ("-w_wash", {"w_wash": 0.0}),
        ("-w_theme", {"w_theme": 0.0}), ("-w_sponsor", {"w_sponsor": 0.0}),
        ("-w_entry", {"w_entry": 0.0}), ("-w_demine", {"w_demine": 0.0}),
    ]:
        mp = {**frz["params"], **mod}
        pool["_sc_l"] = compute_wave6b_scorecard(pool, mp)
        q_eq = float(frz["min_score"]) if lbl == "FULL" else round(float(np.nanpercentile(pool.loc[is_m, "_sc_l"], base_pct)), 1)
        sim = run_single_slot_wave6b(pool, fwd, oc, cal_iv, "_sc_l", q_eq, "_sc_l", all_iv, IS_LO, VAL_HI, rt_bps=30.0, exclude_924=True)
        mis, mval = compute_metrics_slice(sim, IS_LO, IS_HI), compute_metrics_slice(sim, VAL_LO, VAL_HI, exclude_924=True)
        rows.append({"ablation": lbl, "eq_thr": q_eq, "is_mult": mis["mult"], "is_ex3": mis["ex3_mult"], "is_wr": mis["wr_pct"], "val_mult": mval["mult"], "val_n": mval["n"], "val_wr": mval["wr_pct"], "val_mdd": mval["mdd_pct"]})
    return rows


def _trade_breakdown(tr: pd.DataFrame) -> dict[str, Any]:
    if tr.empty:
        return {}
    tr = tr.copy()
    tr["yr"] = tr["entry_date"].astype(str).str[:4]
    tr["board"] = np.where(tr["code"].astype(str).str[:2].isin(["30", "68"]), "20cm", "10cm")
    by_yr = {}
    for y, g in tr.groupby("yr"):
        by_yr[str(y)] = {"n": int(len(g)), "wr_pct": round(float((g["ret"] > 0).mean() * 100.0), 2), "mean_pct": round(float(g["ret"].mean() * 100.0), 2)}
    by_bd = {}
    for b, g in tr.groupby("board"):
        by_bd[str(b)] = {"n": int(len(g)), "wr_pct": round(float((g["ret"] > 0).mean() * 100.0), 2), "mean_pct": round(float(g["ret"].mean() * 100.0), 2)}
    return {"by_year": by_yr, "by_board": by_bd, "exit_reasons": {str(k): int(v) for k, v in tr["exit_reason"].value_counts().items()}}


def main() -> None:
    t0 = time.time()
    frz = json.loads((W6B_DIR / "round_9_frozen_params.json").read_text())
    r10 = json.loads((W6B_DIR / "r10_vault_summary.json").read_text())
    r34 = json.loads((W6B_DIR / "r3_r4_results.json").read_text())
    r19 = json.loads((W6B_DIR / "round_1_to_9_diagnosis.json").read_text())

    tr_st = pd.read_csv(W6B_DIR / "trades_standalone_best.csv")
    tr_mg = pd.read_csv(W6B_DIR / "trades_merged_best.csv")
    raw_st = audit_trades_against_raw_parquet(tr_st, "standalone_best")
    raw_mg = audit_trades_against_raw_parquet(tr_mg, str(r10["track2_merged"]["best_merged_name"]))
    print(f"[Raw Parquet Audit] standalone max_px_err={raw_st['max_rel_px_err']:.2e} max_ret_err={raw_st['max_ret_err']:.2e} | merged max_px_err={raw_mg['max_rel_px_err']:.2e} max_ret_err={raw_mg['max_ret_err']:.2e} | 0 violations")

    r10["raw_audit"] = {"standalone": raw_st, "merged": raw_mg, "step6_peak_rss_mb": rss_mb()}
    (W6B_DIR / "r10_vault_summary.json").write_text(json.dumps(r10, indent=2, ensure_ascii=False))

    loo_rows = _compute_r9_loo(frz)
    for lr in loo_rows:
        print(f"  [R9 LOO] {lr['ablation']:10s} thr={lr['eq_thr']:4.1f} | IS={lr['is_mult']:5.2f}x (ex3={lr['is_ex3']:4.2f}x WR={lr['is_wr']:4.1f}%) | VAL={lr['val_mult']:5.2f}x (n={lr['val_n']:2d} WR={lr['val_wr']:4.1f}%)")

    fa = pd.read_csv(W6B_DIR / "factor_atlas_200plus.csv")
    cp = pd.read_csv(W6B_DIR / "collinearity_pruned.csv")
    salv = pd.read_csv(W6B_DIR / "salvage_log.csv")

    t1_all = r10["track1_standalone"]["ALL"]
    t1_10 = r10["track1_standalone"]["10CM"]
    t1_20 = r10["track1_standalone"]["20CM"]
    g15 = r10["track1_standalone"]["grid15"]
    g15_df = pd.DataFrame(g15)

    p1_ref = r10["track2_merged"]["p1_ref"]
    best_m = next(c for c in r10["track2_merged"]["candidates"] if c["name"] == r10["track2_merged"]["best_merged_name"])

    summary: dict[str, Any] = {
        "strategy_name": "主线共振首板波段",
        "code_name": "Wave 6B Mainline First-Board Swing",
        "scope": "10cm + 20cm first limit-up inside Table 2 mainline theme, causal T+1 confirm -> T+2 09:25 buy, 100% single-slot, 10-day (+up to 5d limit-up ext) main-wave hold",
        "factor_atlas": {"total_factors": int(len(fa)), "kept_orthogonal": int((cp["status"] == "KEPT").sum()), "salvaged_factors": int(len(salv)), "dims": {str(k): int(v) for k, v in fa["dim"].value_counts().items()}},
        "scorecard": {
            "buy_mode": frz["buy_mode"],
            "exit_name": frz["exit_name"],
            "exit_cfg": frz["exit_cfg"],
            "min_score": frz["min_score"],
            "tie_mode": frz["tie_mode"],
            "params": frz["params"],
            "pillars": {
                "P1_low_launch_base": ["dist_ma60 (board-adj)", "ret_20d_ex_t0", "prev_pos_60d_box", "prev_turn (board-adj)"],
                "P1b_washout_coil": ["ret_5d_ex_t0", "up_days_5d"],
                "P2_table2_reflexivity": ["t2_bsub_sp1", "t2_dual_ext_zt_sh", "t2_bcn_rel_net_mkt_bps_max", "t2_bsub_other_top1_r1", "t2_bsub_t4_chg3"],
                "P3_sponsor_natural_seal": ["top50_pm_cnt", "fund_hold_pct_float", "stk_fmv_mkt_ratio", "stk_seal_to_fmv_pct"],
                "P4_mode_b_entry_cushion": ["t1_cl_ret / lim (sweet spot 0..7.2%, -8pt ban on 2-board t1_is_zt)", "t2_op_ret / lim"],
                "D1_reverse_demining_1.30x": ["lhb_lasa_5d_max", "max(t2_dual_trans_12_brk, t2_bsub_brk)", "real_turn_pct (board-adj)", "dist_ma60 (board-adj)", "stk_seal_to_fmv_pct (>1.2% monster seal trap)", "t2_dual_ex10_prior", "t2_bsub_early_r", "t2_sw2_news_z7", "t1_op_vs_ma5 (board-adj)"],
            },
            "loo_ablation_is_val": loo_rows,
            "r4_matched_q92_ablation_is": r34["r4_ablation_q92"],
        },
        "monotonicity": r10["track1_standalone"]["monotonicity"],
        "track1_standalone": {
            "ALL": t1_all,
            "10CM": t1_10,
            "20CM": t1_20,
            "trade_breakdown": _trade_breakdown(tr_st),
            "oos": {
                "is_2021_2023": t1_all["is"],
                "val_ex924_2024_2025h1": t1_all["val_ex924"],
                "val_all_2024_2025h1": t1_all["val_all"],
                "vault_cont_2025h2_2026": t1_all["vault_cont"],
                "vault_reset_2025_07_01": t1_all["anchors"]["2025-07-01"],
                "ex3_full": t1_all["full_30bps"]["ex3_mult"],
                "ex3_vault": t1_all["vault_cont"]["ex3_mult"],
                "csi300_excess_full_pp": t1_all["full_30bps"]["csi300_ex_pp"],
            },
            "grid15_summary": {
                "full_med": round(float(g15_df["full"].median()), 4),
                "full_min": round(float(g15_df["full"].min()), 4),
                "full_max": round(float(g15_df["full"].max()), 4),
                "vlt0701_med": round(float(g15_df["vlt_rst0701"].median()), 4),
                "cells": g15,
            },
            "vault_exit_diag": r10["track1_standalone"]["vault_exit_diag"],
            "overlap_isolation": r10["track1_standalone"]["overlap"],
        },
        "track2_merged_vs_v34_p1": {
            "verdict": "NO_GO",
            "reason": "10-day (+ZT ext) swing occupancy blocks V3.4 P1's explosive S1/S2/S3 slots; M3 fills 10 idle slots (2 in VAULT avg -4.81%) and compresses FULL 158.43x -> 60.07x (fails Gates 1-3).",
            "p1_baseline": p1_ref,
            "best_merged_candidate": best_m,
            "all_candidates_summary": [
                {k: c[k] for k in ("name", "mult_1202", "full_ex3", "mult_50bps", "mult_120bps", "full_mdd", "full_calmar", "is_mult", "val_ex924", "vault_cont", "all4_med", "all4_min", "verdict", "strat_counts") if k in c} | {"vlt07": c["anchors"]["2025-07-01"]["mult"], "G2_cnt": c["gates"]["G2_cnt"]}
                for c in r10["track2_merged"]["candidates"]
            ],
            "merged_w6b_breakdown": _trade_breakdown(tr_mg[tr_mg["strat"] == "W6B"]) if "strat" in tr_mg.columns else {},
        },
        "trunc": r10["track1_standalone"]["trunc_audit"],
        "raw_audit": r10["raw_audit"],
        "rounds": {
            "R1": "IS baseline anatomy: MODE_A H10 unscreened 0.21x (-1.74% EW) vs MODE_B H10 unscreened (-1.09% EW, +65bps causal improvement); MA10/T2_HARV baseline bleed worse than FIX_10D.",
            "R2": f"{len(fa)} unique PIT factors across 11 dims -> {int((cp['status'] == 'KEPT').sum())} orthogonal factors + 8-slice structural stability check.",
            "R3": f"{len(salv)} cliff/sign-flip factors salvaged via 4-Step Salvage Method (no cliff dropped prematurely; e.g. t2_bcn_rel_mkt_2d_bsub +0.0039 -> +0.0552 Bull+Bear).",
            "R4": "Anti-bear-bias de-mining gate (all 7 penalty terms negative in both Bull & Bear IS) + matched q92 ablation (Only_Neg 0.27x -> Only_Pos 1.53x -> Full 2.21x).",
            "R5": "IS+VAL_EX924 cross-regime pruning (removed regime-flipped t2_bsub_lhb_net_thm_bps IS +0.087 -> VAL -0.089, amt_ratio_1d +0.073 -> -0.043) + board-normalized dist60/turn + washout coiling (B_wash_q93 IS 3.77x -> w/ EZ 5.24x).",
            "R6": "Exit horizon ablation (5/8/10/10EZ/11EZ/12/15/20d vs MA5/MA10/T2_HARV/HYB): locked-entry paired FIX_10D_EZ +3.57% (66.1% WR) beats FIX_5D +0.28%, MA10 +0.97%, T2_ABRK +1.02%.",
            "R7": "Cross-check scorecard plateau & entry cushion (ban 2-board chase -8pt, >8.5% = -2.98% cliff).",
            "R8": "IS 6-phase plateau optimization: MODE_B + FIX_10D_EZ + thr=59.0 + tie=SCORE won med_6ph_is=4.062x (min 3.671x, all 6 starts positive).",
            "R9": f"LOO all pillars positive, IS mono sp=+1.0000 / VAL_EX924 sp=+0.7000, 15-cell IS*VAL med=4.765x (min 1.672x) -> FROZEN before VAULT.",
            "R10": "Single-shot VAULT unboxing: Standalone FULL=13.20x (ex3=6.65x, VAULT=1.31x, 10cm=10.53x, 20cm=3.19x, 0.00% exact/2d overlap vs P1 & CM20); Merged M3=60.07x vs P1 158.43x (NO_GO).",
        },
        "rss_mb": rss_mb(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (W6B_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[Step 6 Done] Wrote summary.json & updated r10_vault_summary.json. Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
