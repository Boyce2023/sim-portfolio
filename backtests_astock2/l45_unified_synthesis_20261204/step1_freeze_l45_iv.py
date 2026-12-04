#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_freeze_l45_iv.py — Lock 10 L4.5 showdown specs strictly on IS+VAL (<= 2025-06-30, ZERO VAULT)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

L45 = Path(__file__).resolve().parent
sys.path.insert(0, str(L45))

from l45_common import (  # noqa: E402
    EX_C6, IS_HI, IS_LO, L45_CACHE, VAL_HI, VAL_LO, build_l45_bundle,
    compute_cscv_pbo, rss_mb, slice_d15_metrics,
)
from l45_schemes import apply_l45_scheme  # noqa: E402
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l43_sim_engine import eval_paired_diff_l43, run_l43_sim  # noqa: E402

E0_EXIT = {"exit_mode": "e0", **EX_C6}

FROZEN_L45_SPECS: dict[str, dict[str, Any]] = {
    "E0": {
        "label": "E0: L4.1 B1 Baseline (Fixed Clocks + ThickTrail)",
        "cfg": {"m_mode": "none", "a_mode": "none", "tier_mode": "base", "ct_mode": "none", "top_k": 8},
        "exit": E0_EXIT,
    },
    "A1c": {
        "label": "A1c: Non-POL 09:25 Top20% Mainline Priority",
        "cfg": {"m_mode": "none", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "none", "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "top_k": 999},
        "exit": E0_EXIT,
    },
    "C2": {
        "label": "C2: M1 + A1c (L4.4 Winner)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "none", "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "top_k": 999},
        "exit": E0_EXIT,
    },
    "S1_A1c_Rot": {
        "label": "S1: A1c + ROT_AvoidDead (No M1, 2-Comp Minimalist)",
        "cfg": {"m_mode": "none", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot", "ct_mode": "none", "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "rot_amp_min": 0.030, "rot_beta_min": 0.70, "top_k": 999},
        "exit": E0_EXIT,
    },
    "S2_C2_SoftBeta": {
        "label": "S2: M1 + A1c + SoftBeta>=0.80 (Universal Beta Control)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_beta", "ct_mode": "none", "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "soft_beta_min": 0.80, "top_k": 999},
        "exit": E0_EXIT,
    },
    "S3_C2_Rot": {
        "label": "S3: M1 + A1c + ROT_AvoidDead (A1c First, 3-Comp Core)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot", "ct_mode": "none", "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "rot_amp_min": 0.030, "rot_beta_min": 0.70, "top_k": 999},
        "exit": E0_EXIT,
    },
    "S4_C2_Rot_Prior": {
        "label": "S4: M1 + ROT_AvoidDead + A1c (AvoidDead First Alt Priority)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "rot_then_a1c", "ct_mode": "none", "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "rot_amp_min": 0.030, "rot_beta_min": 0.70, "top_k": 999},
        "exit": E0_EXIT,
    },
    "S5_C2_CloseTie": {
        "label": "S5: M1 + A1c + CloseTie_D1D2(<=3, SameTier)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_only", "ct_mode": "d1d2", "ct_gap": 3.0, "ct_d1": 35.0, "ct_d2": 48.0, "ct_same_tier": True, "ct_skip_pol": True, "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "top_k": 999},
        "exit": E0_EXIT,
    },
    "S6_C2_BG": {
        "label": "S6: M1 + A1c + Branch_Greeks (POL Vega/Beta + SG Gamma/Beta + PB Alpha + ROT AvoidDead)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg", "ct_mode": "none", "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "rot_amp_min": 0.030, "rot_beta_min": 0.70, "pol_vega_min": 1.05, "top_k": 999},
        "exit": E0_EXIT,
    },
    "S7_Full_All": {
        "label": "S7: Full Synthesis (M1 + A1c + Branch_Greeks + CloseTie_D1D2<=3)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_bg", "ct_mode": "d1d2", "ct_gap": 3.0, "ct_d1": 35.0, "ct_d2": 48.0, "ct_same_tier": True, "ct_skip_pol": True, "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30, "rot_amp_min": 0.030, "rot_beta_min": 0.70, "pol_vega_min": 1.05, "top_k": 999},
        "exit": E0_EXIT,
    },
}


def main() -> None:
    b = build_l45_bundle(VAL_HI, "iv")
    assert str(b["df"]["date"].max()) <= VAL_HI
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    sp_e0 = FROZEN_L45_SPECS["E0"]
    sc_e0, tr_e0, tk_e0 = apply_l45_scheme(b, sp_e0)
    qd_e0 = build_l45_queue(b, sc_e0, tr_e0, tk_e0, sp_e0, rmaps, VAL_HI)

    iv_summary: dict[str, Any] = {}
    daily_cols: list[np.ndarray] = []
    print("=== [L4.5 Step 1: Strictly IS+VAL Freeze (<= 2025-06-30, ZERO VAULT)] ===")
    for eid, sp in FROZEN_L45_SPECS.items():
        sc, tier, tk = apply_l45_scheme(b, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VAL_HI)
        riv = run_l43_sim(b["px"], qd, b["ma5"], b["ctx43"], b["max_sc"], IS_LO, VAL_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5)
        assert riv["n_code6_ties"] == 0, f"{eid} code6 tie violation"
        mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        pi = build_paired_inputs_l45(b, sc_e0, qd_e0, sc, qd, 95.0, -2.0, 4.5)
        pda = eval_paired_diff_l43(b["px"], b["ma5"], b["ctx43"], pi["ds_a"], pi["ent_ao"], pi["jj_ao"], pi["hd_ao"], pi["ent_an"], pi["jj_an"], pi["hd_an"], b["max_sc"], b["max_sc"], E0_EXIT, sp["exit"])
        pdt = eval_paired_diff_l43(b["px"], b["ma5"], b["ctx43"], pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"], pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], b["max_sc"], b["max_sc"], E0_EXIT, sp["exit"])
        iv_summary[eid] = {
            "label": sp["label"], "is_mult": mi["mult"], "val_mult": mv["mult"], "iv_mult": ma["mult"],
            "ex3_mult": ma["ex3_mult"], "mdd_pct": ma["mdd_pct"], "calmar": ma["calmar"], "n": ma["n"],
            "pd_top1_is": pdt["is"], "pd_top1_val": pdt["val_ex924"], "pd_top1_iv": pdt["iv"], "pd_all_iv": pda["iv"],
        }
        daily_cols.append(riv["daily_ret"])
        t1 = pdt["iv"]
        print(
            f"  {eid:15s} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x "
            f"(ex3={ma['ex3_mult']:5.2f}x MDD={ma['mdd_pct']:5.1f}% Cal={ma['calmar']:4.2f} n={ma['n']:2d}) | "
            f"T1_IV={t1['d_mean_pp']:+5.3f}pp(ex1={t1['d_ex1_pp']:+5.3f}pp,chg={t1['n_chg']:3d},wr={t1['chg_wr_pct']:4.1f}%)"
        )

    pbo = compute_cscv_pbo(np.column_stack(daily_cols), S=8)
    print(f"  [CSCV PBO across 10 frozen L4.5 specs on IS+VAL] PBO={pbo:.4f} | RSS={rss_mb()} MB")
    out = {"frozen_at_cutoff": VAL_HI, "cscv_pbo_iv": round(float(pbo), 4), "specs": FROZEN_L45_SPECS, "iv_summary": iv_summary}
    (L45_CACHE / "l45_frozen_specs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[FROZEN] Saved -> {L45_CACHE / 'l45_frozen_specs.json'}")


if __name__ == "__main__":
    main()
