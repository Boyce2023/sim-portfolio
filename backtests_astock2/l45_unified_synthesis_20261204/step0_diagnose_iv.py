#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_diagnose_iv.py — Pure IS+VAL (<= 2025-06-30) component diagnosis & priority reconciliation."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L45 = Path(__file__).resolve().parent
sys.path.insert(0, str(L45))

from l45_common import (  # noqa: E402
    B1_SPEC, EX_C6, IS_HI, IS_LO, VAL_HI, VAL_LO, build_l45_bundle, rss_mb, slice_d15_metrics,
)
from l45_schemes import apply_l45_scheme  # noqa: E402
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l43_sim_engine import eval_paired_diff_l43, run_l43_sim  # noqa: E402


def eval_iv(
    name: str, b: dict[str, Any], rmaps: dict[str, Any], cfg: dict[str, Any],
    qd_e0: dict[int, list[dict[str, Any]]], e0_exit: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    sp = {"label": name, "cfg": cfg, "exit": e0_exit}
    sc, tier, tk = apply_l45_scheme(b, sp)
    qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VAL_HI)
    riv = run_l43_sim(b["px"], qd, b["ma5"], b["ctx43"], b["max_sc"], IS_LO, VAL_HI, 30.0, 95.0, e0_exit, True, -2.0, 4.5)
    mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
    ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
    pi = build_paired_inputs_l45(b, b["sc0"], qd_e0, sc, qd, 95.0, -2.0, 4.5)
    pdt = eval_paired_diff_l43(
        b["px"], b["ma5"], b["ctx43"], pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"],
        pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], b["max_sc"], b["max_sc"], e0_exit, e0_exit,
    )
    t1 = pdt["iv"]
    print(
        f"  {name:30s} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x "
        f"(ex3={ma['ex3_mult']:5.2f}x MDD={ma['mdd_pct']:5.1f}% Cal={ma['calmar']:4.2f} n={ma['n']:2d}) | "
        f"T1_IV={t1['d_mean_pp']:+6.3f}pp(chg={t1['n_chg']:3d},wr={t1['chg_wr_pct']:5.1f}%,ex1={t1['d_ex1_pp']:+6.3f}pp)"
    )
    return {"name": name, "is": mi["mult"], "val": mv["mult"], "iv": ma["mult"], "mdd": ma["mdd_pct"], "cal": ma["calmar"], "t1": t1}, riv["trades"]


def diff_trades(t_a: pd.DataFrame, t_b: pd.DataFrame, lbl_a: str, lbl_b: str) -> None:
    ma = {(r.entry_date, r.code): (r.name, r.strat, r.ret_pct, r.hold_days) for r in t_a.itertuples()}
    mb = {(r.entry_date, r.code): (r.name, r.strat, r.ret_pct, r.hold_days) for r in t_b.itertuples()}
    print(f"  [Diff {lbl_a} -> {lbl_b}]")
    for k in sorted(set(ma) ^ set(mb)):
        side = f"-{lbl_a}" if k in ma else f"+{lbl_b}"
        v = ma[k] if k in ma else mb[k]
        print(f"    {side:14s} {k[0]} {k[1]} {v[0]:6s} ({v[1]:3s}) ret={v[2]:+6.2f}% hd={v[3]}")


def main() -> None:
    b = build_l45_bundle(VAL_HI, "iv")
    rmaps = build_row_maps(b, b["sc0"] >= 95.0)
    e0_exit = {"exit_mode": "e0", **EX_C6}
    sp_e0 = {"label": "E0", "cfg": {"top_k": 8}, "exit": e0_exit}
    qd_e0 = build_l45_queue(b, b["sc0"], b["tr0"], 8, sp_e0, rmaps, VAL_HI)

    print("=== [0. PARITY BASELINES ON IS+VAL (<= 2025-06-30)] ===")
    _, tr_e0 = eval_iv("E0", b, rmaps, {"top_k": 8}, qd_e0, e0_exit)
    _, tr_a1c = eval_iv("A1c", b, rmaps, {"a_mode": "a1c_nonpol", "tier_mode": "a1c_only"}, qd_e0, e0_exit)
    _, tr_c2 = eval_iv("C2 (M1+A1c)", b, rmaps, {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only"}, qd_e0, e0_exit)

    print("\n=== [1. DIAGNOSE ROT_AvoidDead & SoftBeta HIERARCHY ON IS+VAL] ===")
    for base_nm, m_m, a_m in [("E0", "none", "none"), ("A1c", "none", "a1c_nonpol"), ("C2", "m1_gate", "a1c_nonpol")]:
        if base_nm == "E0":
            eval_iv(f"{base_nm}+ROT_AvoidDead", b, rmaps, {"m_mode": m_m, "a_mode": a_m, "tier_mode": "rot_only"}, qd_e0, e0_exit)
            eval_iv(f"{base_nm}+SoftBeta>=0.8", b, rmaps, {"m_mode": m_m, "a_mode": a_m, "tier_mode": "beta_only"}, qd_e0, e0_exit)
        else:
            _, t_ra = eval_iv(f"{base_nm}+rot_then_a1c", b, rmaps, {"m_mode": m_m, "a_mode": a_m, "tier_mode": "rot_then_a1c"}, qd_e0, e0_exit)
            _, t_ar = eval_iv(f"{base_nm}+a1c_then_rot", b, rmaps, {"m_mode": m_m, "a_mode": a_m, "tier_mode": "a1c_then_rot"}, qd_e0, e0_exit)
            _, t_sum = eval_iv(f"{base_nm}+l44e_sum(collide)", b, rmaps, {"m_mode": m_m, "a_mode": a_m, "tier_mode": "l44e_sum"}, qd_e0, e0_exit)
            eval_iv(f"{base_nm}+beta_then_a1c", b, rmaps, {"m_mode": m_m, "a_mode": a_m, "tier_mode": "beta_then_a1c"}, qd_e0, e0_exit)
            eval_iv(f"{base_nm}+a1c_then_beta", b, rmaps, {"m_mode": m_m, "a_mode": a_m, "tier_mode": "a1c_then_beta"}, qd_e0, e0_exit)
            if base_nm == "C2":
                diff_trades(tr_c2, t_ar, "C2", "C2+a1c_then_rot")
                diff_trades(tr_c2, t_ra, "C2", "C2+rot_then_a1c")
                diff_trades(tr_c2, t_sum, "C2", "C2+l44e_sum")

    print("\n=== [2. DIAGNOSE CloseTie_D1D2 ON IS+VAL (WHY DID C2 DROP IN L44D?)] ===")
    for nm, cfg in [
        ("E0+CloseTie(<=3)", {"top_k": 8, "ct_mode": "d1d2", "ct_same_tier": True}),
        ("A1c+CloseTie(<=3,sameTier)", {"a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "d1d2", "ct_same_tier": True}),
        ("C2+CloseTie(<=3,sameTier)", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "d1d2", "ct_same_tier": True}),
        ("C2+CloseTie(<=3,crossTier)", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "d1d2", "ct_same_tier": False}),
        ("C2+CloseTie(allBr,sameTier)", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "d1d2", "ct_same_tier": True, "ct_skip_pol": False}),
        ("C2+rot_a1c+CloseTie", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "rot_then_a1c", "ct_mode": "d1d2", "ct_same_tier": True}),
        ("C2+a1c_rot+CloseTie", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot", "ct_mode": "d1d2", "ct_same_tier": True}),
    ]:
        _, tc = eval_iv(nm, b, rmaps, cfg, qd_e0, e0_exit)
        if "sameTier" in nm and "C2+CloseTie(<=3,sameTier)" == nm:
            diff_trades(tr_c2, tc, "C2", nm)

    print("\n=== [3. DIAGNOSE Branch_Greeks ON IS+VAL] ===")
    for nm, cfg in [
        ("E0+BG_TierOnly", {"top_k": 8, "tier_mode": "bg_only"}),
        ("E0+BG_CloseTie(<=3)", {"top_k": 8, "ct_mode": "bg", "ct_skip_pol": False}),
        ("E0+BG_Nudge(w=1.0)", {"top_k": 8, "bg_nudge_w": 1.0}),
        ("A1c+a1c_then_bg", {"a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg"}),
        ("A1c+bg_then_a1c", {"a_mode": "a1c_nonpol", "tier_mode": "bg_then_a1c"}),
        ("A1c+BG_CloseTie(<=3)", {"a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "bg", "ct_skip_pol": False}),
        ("C2+a1c_then_bg", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg"}),
        ("C2+bg_then_a1c", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "bg_then_a1c"}),
        ("C2+rot_a1c_bg", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "rot_a1c_bg"}),
        ("C2+a1c_rot_bg", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_rot_bg"}),
        ("C2+BG_CloseTie(<=3)", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "bg", "ct_skip_pol": False}),
        ("C2+BG_Nudge(w=1.0)", {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "bg_nudge_w": 1.0}),
    ]:
        eval_iv(nm, b, rmaps, cfg, qd_e0, e0_exit)

    print(f"\n[DIAGNOSIS DONE] RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
