#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_tail_rev_10r.py — Round 10 ONE-SHOT VAULT Unboxing (2025-07-01..2026-12-01),
Modern 5Y D15 Matrix, V23.0 Correlation/Fusion, 2024-12-31 Truncation Check & Gate Delivery.
Zero yfinance (D12). Read-only on upstream files. Large caches strictly in _cache/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_aux2 import build_aux_panel
from _hub_loader import CACHE_DIR, WORK_DIR, build_core_panel
from _round10_utils import evaluate_v23_synergy, run_truncation_check_20241231
from _round4_scan import build_deferred_fwd_rets
from _round5_6_7 import compute_monotonicity_table
from _scorecard_14f import S_MR_14F_SPEC, compute_scorecard_and_regime
from _sim_engine import PERIOD_SPECS, build_sell_masks, in_period_mask, simulate_basket_mtm, summarize_daily_returns

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"
SUMMARY_PATH = WORK_DIR / "summary.json"
TRADES_PATH = WORK_DIR / "trades_best.csv"


def _add_canonical_bins(score: np.ndarray, elig: np.ndarray, fwd3: np.ndarray, dates: np.ndarray, dip: np.ndarray) -> dict[str, Any]:
    bins = [(-1, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 101, ">=90")]
    out: dict[str, Any] = {}
    for wn in ("IS_20_23", "VAL_EX924", "VAULT", "FULL_MODERN"):
        pm = in_period_mask(dates, PERIOD_SPECS[wn])
        t_idx = np.flatnonzero(pm & dip)
        rows = []
        for lo, hi, lbl in bins:
            vals = [float(np.mean(fwd3[t, elig[t] & np.isfinite(fwd3[t]) & (score[t] >= lo) & (score[t] < hi)])) for t in t_idx if (elig[t] & np.isfinite(fwd3[t]) & (score[t] >= lo) & (score[t] < hi)).any()]
            if not vals:
                rows.append({"bin": lbl, "days": 0, "gross_bps": None, "net25_bps": None})
            else:
                arr = np.array(vals, float)
                net = (1.0 + arr) * 0.9975 - 1.0
                rows.append({"bin": lbl, "days": int(len(arr)), "gross_bps": round(float(arr.mean() * 1e4), 1), "net25_bps": round(float(net.mean() * 1e4), 1)})
        out[wn] = rows
    return out


def main() -> None:
    t0 = time.time()
    print("=== ROUND 10: ONE-SHOT LOCKED VAULT UNBOXING (2025-07-01..2026-12-01) ===")
    d = build_core_panel(use_cache=True)
    a = build_aux_panel(d, use_cache=True)
    sm = build_sell_masks(d)
    dates = d["dates"]
    i0 = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_end = int(np.searchsorted(dates, "2026-12-01", side="right") - 1)

    sr = compute_scorecard_and_regime(d, a, max_ti=i_end, min_amt=5e7)
    score, elig = sr["score"], sr["elig"]
    dip_ab = (sr["mkt_ew3"] < -0.012) | (sr["mkt_ew5"] < -0.020)

    # 1. Locked Specs Evaluation across 25 / 35 / 50 / 80 bps
    all_wins = tuple(PERIOD_SPECS.keys())
    specs = [
        ("Primary_Buf_K10_R40_m3_M5", "buffer", 5, 10, 40, 3, 5, dip_ab),
        ("Secondary_Tr_H3_K10", "tranche", 3, 10, 0, 3, 3, dip_ab),
        ("Baseline_AlwaysIn_H3_K8", "tranche", 3, 8, 0, 3, 3, np.ones(i_end + 1, dtype=bool)),
    ]
    d15_matrix: dict[str, Any] = {}
    dr_25_map: dict[str, np.ndarray] = {}
    trades_25_map: dict[str, pd.DataFrame] = {}

    for snm, md, hd, kp, bfr, mnh, mxh, ab in specs:
        d15_matrix[snm] = {}
        for bps in (25, 35, 50, 80):
            rr = simulate_basket_mtm(d, sm, score, elig, i0, i_end, k_per_rebal=kp, hold_days=hd, rt_bps=float(bps), allow_buy=ab, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True, record_trades=(bps == 25))
            if bps == 25:
                dr_25_map[snm] = rr["dr"]
                trades_25_map[snm] = rr["trades_df"]
            d15_matrix[snm][f"{bps}bps"] = summarize_daily_returns(rr["dates"], rr["dr"], d["csi300_c"][i0 : i_end + 1], all_wins, rr["daily_to"], rr["trades_df"] if bps == 25 else None)

    key_wins = ("IS_20_23", "VAL_EX924", "VAL_ALL", "VAULT", "MODERN_5Y", "FULL_MODERN", "FULL_MODERN_EX924", "Y2025", "Y2026")
    for snm in ("Primary_Buf_K10_R40_m3_M5", "Secondary_Tr_H3_K10", "Baseline_AlwaysIn_H3_K8"):
        print(f"\n[{snm}] (25 bps / 35 bps / 50 bps / 80 bps)")
        rows = []
        for wn in key_wins:
            w25 = d15_matrix[snm]["25bps"][wn]
            w35 = d15_matrix[snm]["35bps"][wn]
            w50 = d15_matrix[snm]["50bps"][wn]
            w80 = d15_matrix[snm]["80bps"][wn]
            rows.append({
                "window": wn, "days": w25["days"], "csi300_cagr": w25["csi300_cagr_pct"],
                "c25%": w25["cagr_pct"], "mult25": w25["mult"], "mdd25%": w25["mdd_pct"], "sh25": w25["sharpe"], "cal25": w25["calmar"],
                "ex3_25%": w25["ex3_cagr_pct"], "exc25_pp": w25["excess_cagr_pp"],
                "c35%": w35["cagr_pct"], "c50%": w50["cagr_pct"], "c80%": w80["cagr_pct"],
            })
        print(pd.DataFrame(rows).to_string(index=False))

    # 2. Export trades_best.csv (Primary) with segment tags
    tr_best = trades_25_map["Primary_Buf_K10_R40_m3_M5"].copy()
    tr_best["segment"] = np.where(tr_best["entry_date"] <= "2023-12-31", "IS", np.where(tr_best["entry_date"] <= "2025-06-30", np.where((tr_best["entry_date"] >= "2024-09-24") & (tr_best["entry_date"] <= "2024-10-10"), "VAL_924", "VAL_EX924"), "VAULT"))
    tr_best["amt_yi"] = np.round(d["amt"][tr_best["ent_ti"].to_numpy(int), tr_best["j"].to_numpy(int)] / 1e8, 3)
    tr_best["net25_ret_pct"] = np.round(tr_best["net_ret"] * 100.0, 3)
    tr_best["gross_ret_pct"] = np.round(tr_best["gross_ret"] * 100.0, 3)
    tr_best.to_csv(TRADES_PATH, index=False, encoding="utf-8-sig")
    print(f"\n[Trades Exported] {len(tr_best)} trades -> {TRADES_PATH}")

    # 3. Full Monotonicity (IS, VAL_EX924, VAULT, FULL_MODERN)
    fwd_full = build_deferred_fwd_rets(d, sm, i_end)
    mono_dec = compute_monotonicity_table(score, elig, fwd_full[3], dates[: i_end + 1], dip_ab, ("IS_20_23", "VAL_EX924", "VAULT", "FULL_MODERN"))
    mono_bins = _add_canonical_bins(score, elig, fwd_full[3], dates[: i_end + 1], dip_ab)

    # 4. V23.0 Correlation & 80/20 / 70/30 Fusion
    v23_syn = evaluate_v23_synergy(dates[i0 : i_end + 1], {k: dr_25_map[k] for k in ("Primary_Buf_K10_R40_m3_M5", "Secondary_Tr_H3_K10")}, trades_25_map)
    print("\n=== V23.0 CORRELATION & PORTFOLIO SYNERGY ===")
    print("V23 Baseline:", v23_syn["v23_baseline"], "idle_pct:", v23_syn["v23_idle_day_pct"])
    for k, v in v23_syn["variants"].items():
        print(f"  [{k}] corr={v['daily_corr']} ov_ex={v['overlap_exact']} ov_win={v['overlap_window']}")
        print("    80/20:", v["parallel_80_20"])
        print("    70/30:", v["parallel_70_30"])
        print("    V23+IdleCash(100%):", v["v23_idle_cash_100pct_sleeve"])

    # 5. Physical Truncation Check 2024-12-31
    trunc_chk = run_truncation_check_20241231(d, sr, dr_25_map["Primary_Buf_K10_R40_m3_M5"], i0)
    print("\n=== 2024-12-31 TRUNCATION ZERO-DRIFT CHECK ===")
    print(json.dumps(trunc_chk, indent=2))

    # 6. Write rounds_ledger.json & summary.json
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 10]
    ledger["rounds"].append({
        "round": 10,
        "name": "One-Shot VAULT Unboxing, Modern 5Y D15 Matrix, V23.0 Synergy & 2024-12-31 Truncation Check",
        "primary_key_windows": {wn: d15_matrix["Primary_Buf_K10_R40_m3_M5"]["25bps"][wn] for wn in key_wins},
        "secondary_key_windows": {wn: d15_matrix["Secondary_Tr_H3_K10"]["25bps"][wn] for wn in key_wins},
        "v23_synergy_summary": v23_syn,
        "truncation_check_20241231": trunc_chk,
    })
    ledger["rounds"].sort(key=lambda x: x["round"])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    r9_blk = next((r for r in ledger["rounds"] if r["round"] == 9), {})
    summary = {
        "strategy_id": "Tail1455_MicroRev_Basket_10R",
        "modern_time_window": "2020-08-24 .. 2026-12-01 (ZERO 2016-2020 pre-registration data)",
        "three_segment_lock": {
            "IS": "2020-08-24 .. 2023-12-31 (Rounds 1-9 tuning)",
            "VAL": "2024-01-01 .. 2025-06-30 excl 2024-09-24..10-10 (Rounds 3, 6, 9 checkpoints)",
            "VAULT": "2025-07-01 .. 2026-12-01 (One-shot blind unboxing in Round 10 ONLY)",
        },
        "locked_spec": r9_blk.get("locked_spec_frozen_before_vault", {}),
        "scorecard_s_mr_14f": {
            "name": "S_MR_14F",
            "max_abs_corr_is": 0.617,
            "factors": [{"id": x[0], "pts": x[1], "desc": x[2]} for x in S_MR_14F_SPEC],
        },
        "monotonicity_is_oos_vault": {
            "deciles": mono_dec,
            "bins": mono_bins,
            "oos_alias": "VAL_EX924 + VAULT verified",
        },
        "d15_matrix": d15_matrix,
        "red_team_round9": {
            "neighborhood_20pct": r9_blk.get("neighborhood_20pct", []),
            "loo_ablation_14f": r9_blk.get("loo_ablation_14f", []),
        },
        "truncation_check_20241231": trunc_chk,
        "v23_integration": v23_syn,
        "rounds": ledger["rounds"],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R10 COMPLETE in {time.time()-t0:.1f}s] -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
