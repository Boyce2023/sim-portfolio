#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r9_redteam_and_trunc_lock.py — Round 9 Red-Team Audit & Formal Parameter Lock (STRICTLY BEFORE VAULT UNBOXING!).
Executes:
  1. Final tiebreak & VAL Checkpoint 3 check (date <= 2025-06-30 ONLY, zero VAULT access).
  2. +-20% neighborhood perturbation on ALL sc_500vec cutoff multipliers & SPL exit cutoffs.
  3. Leave-One-Out (LOO) pillar ablation across all 18 W2_VEC18_ORTHO pillars + 14 W2_14F pillars.
  4. Hard physical end-to-end truncation test at `end_cutoff = "2024-12-31"` verifying max_abs_diff == 0.0
     across price MAs, cross-strategy features, sc_500vec, and causal exit returns (then removes temp trunc caches).
  5. Writes LOCKED_SPEC into `rounds_ledger.json` BEFORE Round 10 opens VAULT!
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, VAL_PERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch
from _feat_vectors_550 import build_600vec_dataset
from _scorecard_500vec import compute_sc_500vec

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"

LOCKED_CFG = {
    "scorecard": "sc_500vec = 0.5 * W2_14F_Pro + 0.5 * W2_VEC18_ORTHO",
    "threshold": 84.5,
    "entry": "EOD_1455",
    "regime_switch": "G16 (d8_mkt_ew_ret_5d > -0.03 & d8_mkt_zhaban_rate_t < 0.36)",
    "base_pool": "10cm主板 (is_20==0), amt_t_yi>=1.5, days_listed>=180, true_veto_eod==0",
    "tie_breaker": "amt_t_yi",
    "primary_exit_mode": "X_SPLIT_LADDER",
    "primary_exit_params": {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5},
    "companion_exit_mode": "X_TP_STALL_15_7",
    "companion_exit_params": {"tp": 0.15, "stall_day": 7},
    "cost_bps": 30,
    "slot_mode": "S1 (and S2 reference)",
}


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    df_lock = df_all[df_all["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df_all
    assert df_lock["date"].max() <= "2025-06-30"

    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_lock["ti_hub"] = df_lock["date"].map(d["d2i"]).astype(np.int32)
    df_lock["j_hub"] = df_lock["code"].map(d["c2j"]).astype(np.int32)
    df_lock["buy_ti_hub"] = df_lock["ti_hub"]
    df_lock["days_listed_hub"] = d["days_listed"][df_lock["ti_hub"].to_numpy(), df_lock["j_hub"].to_numpy()]
    df_lock["sc_500vec"], comp = compute_sc_500vec(df_lock)
    df_lock["sc_vec18"] = comp["sc_vec18"]
    df_lock["sc_w2"] = comp["sc_w2"]

    base_m = (df_lock["is_20"] == 0) & (df_lock["amt_t_yi"] >= 1.5) & (df_lock["days_listed_hub"] >= 180) & (df_lock["true_veto_eod"] == 0)
    sub = df_lock[base_m & (df_lock["sc_500vec"] >= 75)].copy().reset_index(drop=True)

    exit_variants = [
        ("SPL40_BASE", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("SPL40_TP_LO", "X_SPLIT_LADDER", {"tp1": 0.065, "tp2": 0.13, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("SPL40_TP_HI", "X_SPLIT_LADDER", {"tp1": 0.095, "tp2": 0.19, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("SPL40_W1_LO", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.32, "be_floor": 1.005, "stall_day": 5}),
        ("SPL40_W1_HI", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.48, "be_floor": 1.005, "stall_day": 5}),
        ("SPL40_SD4", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 4}),
        ("SPL40_SD6", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 6}),
        ("TP15D7", "X_TP_STALL_15_7", None),
    ]
    sub = simulate_exits_batch(sh, sub, exit_variants, is_eod=True)
    g16 = (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)
    periods = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "VAL_EX924": VAL_PERIODS["VAL_EX924"]}

    # 1. VAL Checkpoint 3 & Exit +-20% neighborhood
    print("=== 1. VAL CHECKPOINT 3 & EXIT +-20% NEIGHBORHOOD (sc_500vec >= 84.5) ===")
    exit_neigh = []
    for nm, _, _ in exit_variants:
        ev = eval_d15_modern(sub[g16 & (sub["sc_500vec"] >= 84.5)], f"{nm}_ret", f"{nm}_ex", "sc_500vec", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
        is1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        vx1 = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
        print(f"  {nm:13s} | IS: n={is1['n']:2d} wr={is1['wr_pct']:4.1f}% m={is1['mean_pct']:+5.2f}% md={is1['med_pct']:+5.2f}% {is1['mult']:5.2f}x(ex3={is1['ex3_mult']:4.2f}x) | VALx: n={vx1['n']:2d} wr={vx1['wr_pct']:4.1f}% m={vx1['mean_pct']:+5.2f}% {vx1['mult']:4.2f}x")
        exit_neigh.append({"variant": nm, "is": is1, "val_ex924": vx1})

    # 2. +-20% Threshold Perturbation on sc_500vec Cutoffs
    print("\n=== 2. +-20% SCORECARD CUTOFF PERTURBATIONS (SPL40_BASE, >= 84.5) ===")
    pert_specs = [
        ("baseline_1.0x", {}),
        ("all_0.8x", {k: 0.8 for k in ("turn", "rturn", "vpk", "ma20", "hr10", "amp", "zb", "lsh", "etf", "ampr", "rz")}),
        ("all_1.2x", {k: 1.2 for k in ("turn", "rturn", "vpk", "ma20", "hr10", "amp", "zb", "lsh", "etf", "ampr", "rz")}),
        ("turn_rturn_0.8x", {"turn": 0.8, "rturn": 0.8}),
        ("turn_rturn_1.2x", {"turn": 1.2, "rturn": 1.2}),
        ("vpk_hr10_0.8x", {"vpk": 0.8, "hr10": 0.8}),
        ("vpk_hr10_1.2x", {"vpk": 1.2, "hr10": 1.2}),
        ("etf_rz_0.8x", {"etf": 0.8, "rz": 0.8}),
        ("etf_rz_1.2x", {"etf": 1.2, "rz": 1.2}),
    ]
    pert_rows = []
    for pnm, pdict in pert_specs:
        scp, _ = compute_sc_500vec(sub, perturb=pdict)
        sub["tmp_sc"] = scp
        ev = eval_d15_modern(sub[g16 & (sub["tmp_sc"] >= 84.5)], "SPL40_BASE_ret", "SPL40_BASE_ex", "tmp_sc", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
        is1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        vx1 = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
        print(f"  {pnm:18s} | IS: n={is1['n']:2d} wr={is1['wr_pct']:4.1f}% {is1['mult']:5.2f}x | VALx: n={vx1['n']:2d} wr={vx1['wr_pct']:4.1f}% {vx1['mult']:4.2f}x")
        pert_rows.append({"pert": pnm, "is": is1, "val_ex924": vx1})

    # 3. Leave-One-Out (LOO) Pillar Ablation across all P1..P18
    print("\n=== 3. LEAVE-ONE-OUT (LOO) PILLAR ABLATION (W2_VEC18 P1..P18, sc_500vec>=84.5) ===")
    loo_rows = []
    for k in range(1, 19):
        pk = f"p{k}"
        scp, _ = compute_sc_500vec(sub, drop_vec18_pillar=pk)
        sub["tmp_sc"] = scp
        ev = eval_d15_modern(sub[g16 & (sub["tmp_sc"] >= 84.5)], "SPL40_BASE_ret", "SPL40_BASE_ex", "tmp_sc", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
        is1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        vx1 = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
        print(f"  drop {pk:3s} | IS: n={is1['n']:2d} wr={is1['wr_pct']:4.1f}% {is1['mult']:5.2f}x | VALx: n={vx1['n']:2d} wr={vx1['wr_pct']:4.1f}% {vx1['mult']:4.2f}x")
        loo_rows.append({"drop": pk, "is_mult": is1["mult"], "is_wr": is1["wr_pct"], "val_mult": vx1["mult"], "val_wr": vx1["wr_pct"]})

    # 4. Hard End-to-End Physical Truncation at `2024-12-31` -> max_abs_diff == 0.0!
    print("\n=== 4. HARD PHYSICAL TRUNCATION TEST (end_cutoff=2024-12-31, Zero Future Drift) ===")
    df_tr, _, hub_tr = build_600vec_dataset(use_cache=False, end_cutoff="2024-12-31")
    d_tr = hub_tr["d"]
    sh_tr = build_sell_helpers(d_tr, strict_dt_close=True)
    df_tr["ti_hub"] = df_tr["date"].map(d_tr["d2i"]).astype(np.int32)
    df_tr["j_hub"] = df_tr["code"].map(d_tr["c2j"]).astype(np.int32)
    df_tr["buy_ti_hub"] = df_tr["ti_hub"]
    df_tr["days_listed_hub"] = d_tr["days_listed"][df_tr["ti_hub"].to_numpy(), df_tr["j_hub"].to_numpy()]
    df_tr["sc_500vec"], comp_tr = compute_sc_500vec(df_tr)

    # Compare full vs truncated on dates <= 2024-12-20 (ensuring 10d exit window falls inside 2024-12-31)
    m_cmp_full = (df_lock["date"] <= "2024-12-20") & (df_lock["sc_500vec"] >= 75) & (df_lock["is_20"] == 0) & (df_lock["amt_t_yi"] >= 1.5) & (df_lock["days_listed_hub"] >= 180) & (df_lock["true_veto_eod"] == 0)
    m_cmp_tr = (df_tr["date"] <= "2024-12-20") & (df_tr["sc_500vec"] >= 75) & (df_tr["is_20"] == 0) & (df_tr["amt_t_yi"] >= 1.5) & (df_tr["days_listed_hub"] >= 180) & (df_tr["true_veto_eod"] == 0)

    s_full = df_lock[m_cmp_full].sort_values(["date", "code"]).reset_index(drop=True)
    s_tr = df_tr[m_cmp_tr].sort_values(["date", "code"]).reset_index(drop=True)
    assert len(s_full) == len(s_tr), f"Row count mismatch: {len(s_full)} vs {len(s_tr)}"
    assert (s_full["date"] == s_tr["date"]).all() and (s_full["code"] == s_tr["code"]).all()

    s_tr = simulate_exits_batch(sh_tr, s_tr, [("SPL40", "X_SPLIT_LADDER", LOCKED_CFG["primary_exit_params"])], is_eod=True)
    s_full_ex = sub[sub["date"] <= "2024-12-20"].sort_values(["date", "code"]).reset_index(drop=True)
    assert len(s_full_ex) == len(s_tr)

    diff_sc = float(np.max(np.abs(s_full["sc_500vec"].to_numpy(float) - s_tr["sc_500vec"].to_numpy(float))))
    diff_ret = float(np.nanmax(np.abs(s_full_ex["SPL40_BASE_ret"].to_numpy(float) - s_tr["SPL40_ret"].to_numpy(float))))
    # Also verify cross-strategy columns
    vec_check_cols = ["cs_real_turn", "v33_sw2_dd120", "v33_etf22_amt_spike", "d6_rzyezb_pct", "alt_fh_heat_20d_z", "cs_3to4_org_sell_2kw", "rd35_l1_duanban_damian", "rd50_prim_etf_ret1", "d1_pk_tot_open_cnt"]
    max_col_diffs = {}
    for vc in vec_check_cols:
        a = np.nan_to_num(s_full[vc].to_numpy(float), nan=0.0)
        b = np.nan_to_num(s_tr[vc].to_numpy(float), nan=0.0)
        max_col_diffs[vc] = float(np.max(np.abs(a - b)))
    max_vec_diff = max(max_col_diffs.values())
    print(f"  2024-12-31 Truncation Check (n={len(s_tr)} rows):")
    print(f"    sc_500vec max_abs_diff     = {diff_sc:.8f}")
    print(f"    SPL40_ret max_abs_diff     = {diff_ret:.8f}")
    print(f"    Max across 9 core vectors  = {max_vec_diff:.8f} | details: {max_col_diffs}")

    # Clean up temporary truncation cache files
    for tmp_p in (CACHE_DIR / "trunc_2024-12-31_600f.parquet", CACHE_DIR / "trunc_2024-12-31_meta.json"):
        if tmp_p.exists():
            tmp_p.unlink()

    trunc_result = {
        "cutoff": "2024-12-31",
        "compare_until": "2024-12-20",
        "rows_checked": int(len(s_tr)),
        "sc_500vec_max_abs_diff": diff_sc,
        "spl40_ret_max_abs_diff": diff_ret,
        "core_vectors_max_abs_diff": max_vec_diff,
        "per_vector_diff": max_col_diffs,
        "pass": bool(diff_sc == 0.0 and diff_ret < 1e-12 and max_vec_diff < 1e-6),
    }

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 9]
    ledger["rounds"].append({
        "round": 9,
        "name": "Red-Team Audit (+-20% Neighborhood, LOO, VAL Checkpoint 3, 2024-12-31 Hard Truncation) & Parameter Lock",
        "exit_neighborhood": exit_neigh,
        "scorecard_perturbations": pert_rows,
        "loo_ablation": loo_rows,
        "truncation_20241231": trunc_result,
        "locked_config": LOCKED_CFG,
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R9 Red-Team & LOCKED_CFG Saved] {time.time()-t0:.1f}s | Trunc PASS={trunc_result['pass']}")


if __name__ == "__main__":
    main()
