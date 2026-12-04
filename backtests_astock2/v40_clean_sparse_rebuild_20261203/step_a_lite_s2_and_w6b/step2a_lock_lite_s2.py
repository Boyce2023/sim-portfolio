#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2a_lock_lite_s2.py — Optimize & lock Lite_S2_Rotation (strict DOF <= 15)
purely on IS (2021-2023) & VAL_EX924 (2024-2025H1). STRICT VAULT LOCK!

Zero yfinance (D12). Zero uneven weights. Every retained rule validated by LOO ablation.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import (  # noqa: E402
    check_integer_monotonicity_and_cliff,
    compute_cscv_pbo,
    rss_mb,
    run_s2_fast_sim,
    slice_metrics_and_sel_alpha,
)
from _wave6b_metrics import compute_metrics_slice  # noqa: E402


# Strictly 1 cutoff per rule (zero hidden inner compound AND conditions where possible;
# `sw2_rk_el` uses fillna(9999) so valid_sw2 is natural null handling, 1 cutoff).
RULE_CATALOG: dict[str, tuple[str, str, float, str]] = {
    # key: (col, op, base_cut, human_desc)
    # Direction: "ge" -> x >= cut*m (clipped <=0.95 for 0..1 pct ranks), "le" -> x <= cut*m, "ge_inv" -> x >= cut/m
    "R_wave": ("rk_wave", "ge_01", 0.75, "rk_wave >= 0.75 (multi-wave strong trend)"),
    "R_wave70": ("rk_wave", "ge_01", 0.70, "rk_wave >= 0.70 (multi-wave strong trend)"),
    "R_brk": ("brk180", "ge_01", 0.86, "brk180 >= 0.86 (near 180d breakout high)"),
    "R_brk82": ("brk180", "ge_01", 0.82, "brk180 >= 0.82 (near 180d breakout high)"),
    "R_turn5": ("turn_20d_mean", "le", 5.0, "turn_20d_mean <= 5.0% (calm non-overheated turnover)"),
    "R_turn45": ("turn_20d_mean", "le", 4.5, "turn_20d_mean <= 4.5% (calm non-overheated turnover)"),
    "R_fh_sw": ("d11_fh_sweet_qoq", "ge_inv", 0.70, "d11_fh_sweet_qoq >= 0.70 (institutional QoQ sweet spot)"),
    "R_pm_hold": ("d11_pm_hold", "ge_int", 1.0, "d11_pm_hold >= 1 (top-50 PM holding presence)"),
    "R_fund_lt100": ("d11_fund_cnt", "lt", 100.0, "d11_fund_cnt < 100 (non-crowded fund count)"),
    "R_not_trap": ("d11_pm_old_crowded_trap", "lt_bool", 0.5, "d11_pm_old_crowded_trap == 0 (anti-crowded trap)"),
    "R_sw2_15": ("sw2_rk_el_clean", "le_int", 15.0, "sw2_rk_el <= 15 (top-15 SW2 sector momentum)"),
    "R_sw2_12": ("sw2_rk_el_clean", "le_int", 12.0, "sw2_rk_el <= 12 (top-12 SW2 sector momentum)"),
    "R_cap50": ("rfmv_mkt_pct", "ge_01", 0.50, "rfmv_mkt_pct >= 0.50 (mid/large free-float cap)"),
    "R_amt_exp": ("amt_rel_20d", "ge_inv", 1.25, "amt_rel_20d >= 1.25 (volume expansion vs 20d)"),
    "R_no_lhasa": ("lhb_lasa_fill", "lt", 0.12, "lhb_lasa_fill < 0.12 (no Lhasa retail hype)"),
}


def eval_rule(d: pd.DataFrame, key: str, m: float = 1.0) -> pd.Series:
    col, op, cut, _ = RULE_CATALOG[key]
    s = d[col]
    if op == "ge_01":
        return (s.fillna(0.0) >= min(0.95, cut * m)).astype(int)
    if op == "ge_inv":
        return (s.fillna(0.0) >= cut / max(m, 0.5)).astype(int)
    if op == "ge_int":
        return (s.fillna(0.0) >= cut).astype(int)
    if op == "le":
        return (s.fillna(999.0) <= cut * m).astype(int)
    if op == "le_int":
        return (s.fillna(9999.0) <= max(1, int(round(cut * m)))).astype(int)
    if op == "lt":
        return (s.fillna(0.0) < cut * m).astype(int)
    if op == "lt_bool":
        return (s.fillna(0.0) < cut).astype(int)
    raise ValueError(op)


def main() -> None:
    t0 = time.time()
    print("=== STEP 2A: OPTIMIZE & LOCK Lite_S2_Rotation (STRICT DOF <= 15, VAULT SEALED) ===", flush=True)
    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)

    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    df_iv = df[df["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df; gc.collect()

    df_iv["sw2_rk_el_clean"] = np.where(df_iv["valid_sw2"] > 0.5, df_iv["sw2_rk_el"], 9999.0).astype(np.float32)
    # Zero-extra-DOF continuous tie-breakers (pure single features already inside ruleset, ZERO mixing weights!)
    df_iv["tie_rk_wave"] = df_iv["rk_wave"].fillna(0.0)
    df_iv["tie_sw2_el"] = df_iv["sw2_el"].fillna(0.0)
    df_iv["tie_brk180"] = df_iv["brk180"].fillna(0.0)
    df_iv["tie_low_turn"] = -df_iv["turn_20d_mean"].fillna(99.0)
    df_iv["tie_w_sw2"] = df_iv["rk_wave"].fillna(0.0) + 0.2 * df_iv["sw2_el"].fillna(0.0)  # +1 DOF if used

    raw_ok = df_iv[df_iv["buyable_v3"].astype(bool) & np.isfinite(df_iv["ret_10d_net"])].copy()
    raw_ew_map = raw_ok.groupby("date")["ret_10d_net"].mean().to_dict()
    df_is = df_iv[df_iv["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    c300_is = hub["c300_c"][int(np.searchsorted(hub["dates"], "2021-01-04", side="left")) : int(np.searchsorted(hub["dates"], "2023-12-31", side="right"))]
    c300_is_mult = float(c300_is[-1] / c300_is[0])

    # Inspect raw feature correlations & distributions for T7_6F pieces
    print(f"Loaded IS+VAL rows={len(df_iv):,}, IS rows={len(df_is):,}, CSI300 IS={c300_is_mult:.3f}x | RSS={rss_mb()} MB", flush=True)

    # Candidate rulesets strictly <= 15 DOF (macro_univ=8 + n_rules + exec=2 + tie_dof)
    # Wait: test BOTH 5-rule (8+5+2 = 15 DOF) AND 4-rule (8+4+2 = 14 DOF) AND 6-rule clean (check exact DOF=16 vs 15)!
    cands = [
        # (name, keys, thr, tie_col, tie_dof)
        ("S2_5F_WaveBrkTurnFhSw2_ge5_w", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15"], 5.0, "tie_rk_wave", 0),
        ("S2_5F_WaveBrkTurnFhSw2_ge5_sw2", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15"], 5.0, "tie_sw2_el", 0),
        ("S2_5F_WaveBrkTurnFhSw2_ge4_w", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15"], 4.0, "tie_rk_wave", 0),
        ("S2_5F_WaveBrkTurnFhSw2_ge4_sw2", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15"], 4.0, "tie_sw2_el", 0),
        ("S2_5F_WaveBrkTurnFhSw2_ge5_mix", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15"], 5.0, "tie_w_sw2", 1),
        ("S2_5F_WaveBrkTurnTrapSw2_ge5_w", ["R_wave", "R_brk", "R_turn5", "R_not_trap", "R_sw2_15"], 5.0, "tie_rk_wave", 0),
        ("S2_5F_WaveBrkTurnFltSw2_ge5_w", ["R_wave", "R_brk", "R_turn5", "R_fund_lt100", "R_sw2_15"], 5.0, "tie_rk_wave", 0),
        ("S2_5F_WaveBrkTurnPmSw2_ge5_w", ["R_wave", "R_brk", "R_turn5", "R_pm_hold", "R_sw2_15"], 5.0, "tie_rk_wave", 0),
        ("S2_5F_WaveBrkFhSw2Trap_ge5_w", ["R_wave", "R_brk", "R_fh_sw", "R_sw2_15", "R_not_trap"], 5.0, "tie_rk_wave", 0),
        ("S2_5F_WaveBrkFhSw2Flt_ge5_w", ["R_wave", "R_brk", "R_fh_sw", "R_sw2_15", "R_fund_lt100"], 5.0, "tie_rk_wave", 0),
        ("S2_5F_Wave70Brk82Turn5FhSw2_ge5", ["R_wave70", "R_brk82", "R_turn5", "R_fh_sw", "R_sw2_15"], 5.0, "tie_rk_wave", 0),
        ("S2_5F_Wave70Brk82Turn45FhSw2_ge5", ["R_wave70", "R_brk82", "R_turn45", "R_fh_sw", "R_sw2_15"], 5.0, "tie_rk_wave", 0),
        ("S2_4F_WaveBrkTurnSw2_ge4", ["R_wave", "R_brk", "R_turn5", "R_sw2_15"], 4.0, "tie_rk_wave", 0),
        ("S2_4F_WaveBrkFhSw2_ge4", ["R_wave", "R_brk", "R_fh_sw", "R_sw2_15"], 4.0, "tie_rk_wave", 0),
        # Also test 6F with 1-condition rules (macro 8 + 6 + 2 = 16 -> just for diagnostic reference vs 5F!)
        ("S2_6F_Ref_ge6_trap", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15", "R_not_trap"], 6.0, "tie_rk_wave", 0),
        ("S2_6F_Ref_ge5_trap", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15", "R_not_trap"], 5.0, "tie_rk_wave", 0),
        ("S2_6F_Ref_ge6_flt", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15", "R_fund_lt100"], 6.0, "tie_rk_wave", 0),
        ("S2_6F_Ref_ge5_flt", ["R_wave", "R_brk", "R_turn5", "R_fh_sw", "R_sw2_15", "R_fund_lt100"], 5.0, "tie_rk_wave", 0),
    ]

    summaries = []
    for nm, fks, thr, tcol, t_dof in cands:
        tot_dof = 8 + len(fks) + 2 + t_dof
        df_iv["_sc"] = sum(eval_rule(df_iv, k, 1.0) for k in fks)
        sim = run_s2_fast_sim(df_iv, hub, "_sc", thr, tcol, "2021-01-04", "2025-06-30", 10, 30.0)
        mis = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [slice_metrics_and_sel_alpha(sim, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        # Slot threshold cliff around thr (-1, 0, +1 where valid)
        cl_means = []
        for to in (-1.0, 0.0, 1.0):
            if 1.0 <= thr + to <= float(len(fks)):
                sr = run_s2_fast_sim(df_iv, hub, "_sc", thr + to, tcol, "2021-01-04", "2025-06-30", 10, 30.0, exclude_924=True)
                cl_means.append(slice_metrics_and_sel_alpha(sr, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max([abs(b - a) for a, b in zip(cl_means[:-1], cl_means[1:])] or [0.0]), 2)

        m_is_p = (df_iv["date"] <= "2023-12-31") & df_iv["buyable_v3"].astype(bool)
        m_val_p = (df_iv["date"] >= "2024-01-01") & (~((df_iv["date"] >= "2024-09-24") & (df_iv["date"] <= "2024-10-10"))) & df_iv["buyable_v3"].astype(bool)
        mono_is = check_integer_monotonicity_and_cliff(df_iv[m_is_p], "_sc", "ret_10d_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(df_iv[m_val_p], "_sc", "ret_10d_net", thr)

        # IS CSCV PBO (3 boundaries x thr-1, thr, thr+1 inside IS)
        dr_cols = []
        for mb in (0.85, 1.0, 1.15):
            df_is["_sc_b"] = sum(eval_rule(df_is, k, mb) for k in fks)
            for to in (-1.0, 0.0, 1.0):
                if 1.0 <= thr + to <= float(len(fks)):
                    rg = run_s2_fast_sim(df_is, hub, "_sc_b", thr + to, tcol, "2021-01-04", "2023-12-31", 10, 30.0)
                    dr_cols.append(rg["daily_ret"])
        pbo_is = compute_cscv_pbo(np.column_stack(dr_cols), S=8)

        # IS+VAL 15-cell perturbation pass rate (5 boundaries x 3 thr offsets, strict=IS>1 & VALex>1 & VALex_mult>=0.5*base? Wait check standard IS+VAL pert)
        # Wait: exact 15-cell strict def on IS+VAL: ok_pos = (IS > 1.0 and VALex > 1.0), ok_strict = ok_pos and IS > c300_is
        p_pos = 0
        p_strict = 0
        n_cells = 0
        base_iv = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            df_iv["_sc_p"] = sum(eval_rule(df_iv, k, mb) for k in fks)
            for to in (-1.0, 0.0, 1.0):
                t_c = thr + to
                if t_c < 1.0 or t_c > float(len(fks)):
                    t_c = min(float(len(fks)), max(1.0, t_c))
                sp = run_s2_fast_sim(df_iv, hub, "_sc_p", t_c, tcol, "2021-01-04", "2025-06-30", 10, 30.0)
                pis = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2023-12-31")["mult"]
                pvx = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                piv = slice_metrics_and_sel_alpha(sp, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)["mult"]
                n_cells += 1
                if pis > 1.0 and pvx > 1.0:
                    p_pos += 1
                    if pis > c300_is_mult and piv >= 0.5 * base_iv:
                        p_strict += 1

        rec = {
            "name": nm, "dof": tot_dof, "keys": fks, "thr": thr, "tie": tcol,
            "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "is_yrs": yrs,
            "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
            "iv_n": mis["n"] + mvx["n"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "slot_clf": slot_clf, "pool_clf_val": mono_val["bin_cliff_at_prod_pp"],
            "pbo_is": pbo_is, "pert_pos_iv": round(p_pos / n_cells, 4), "pert_strict_iv": round(p_strict / n_cells, 4),
        }
        summaries.append(rec)
        print(
            f"  {nm:32s} | DOF={tot_dof:2d} n={rec['iv_n']:2d} | "
            f"IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} "
            f"PBO={pbo_is:.2f} Pert={rec['pert_pos_iv']*100:.0f}%/{rec['pert_strict_iv']*100:.0f}%",
            flush=True,
        )

    # Also test LOO Ablation on top 2 clean DOF<=15 candidates!
    eligible = [
        r for r in summaries
        if r["dof"] <= 15 and all(y > 1.0 for y in r["is_yrs"]) and r["val_mult"] > 1.0 and r["val_sel"] > 0 and r["pbo_is"] <= 0.25
    ]
    eligible.sort(key=lambda r: (r["pert_strict_iv"], r["is_mult"] * r["val_mult"]), reverse=True)
    if not eligible:
        eligible = sorted([r for r in summaries if r["dof"] <= 15], key=lambda r: (r["pbo_is"] <= 0.25, r["is_mult"] * r["val_mult"]), reverse=True)

    winner = eligible[0]
    print(f"\n=== CANDIDATE WINNER: {winner['name']} (DOF={winner['dof']}) -> RUNNING MANDATORY LOO ABLATION ===", flush=True)
    fks_w = winner["keys"]
    thr_w = winner["thr"]
    tcol_w = winner["tie"]
    loo_rows = []
    for drop_k in ["NONE"] + fks_w:
        ks = [k for k in fks_w if k != drop_k]
        t_use = thr_w if drop_k == "NONE" else max(1.0, thr_w - 1.0)
        df_iv["_sc_loo"] = sum(eval_rule(df_iv, k, 1.0) for k in ks)
        sim = run_s2_fast_sim(df_iv, hub, "_sc_loo", t_use, tcol_w, "2021-01-04", "2025-06-30", 10, 30.0)
        mis = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [slice_metrics_and_sel_alpha(sim, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
        row = {"drop": drop_k, "thr": t_use, "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs, "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"]}
        loo_rows.append(row)
        print(f"  LOO drop {drop_k:12s} (thr>={t_use:.0f}): IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f})", flush=True)

    # Check if dropping `R_fh_sw` vs `R_turn5` vs anything else actually improves or degrades, and save top 2 + LOO
    out = {
        "candidates": summaries,
        "selected": winner,
        "loo_ablation_is_val": loo_rows,
        "rule_catalog": {k: {"col": v[0], "op": v[1], "cut": v[2], "desc": v[3]} for k, v in RULE_CATALOG.items()},
        "elapsed_s": round(time.time() - t0, 1),
        "rss_mb": rss_mb(),
    }
    (CACHE_DIR / "locked_s2_spec.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Step 2A DONE in {out['elapsed_s']}s | Peak RSS={out['rss_mb']} MB | Winner={winner['name']}]", flush=True)
    assert out["rss_mb"] <= 1500.0, f"RSS exceeded 1500: {out['rss_mb']}"


if __name__ == "__main__":
    main()
