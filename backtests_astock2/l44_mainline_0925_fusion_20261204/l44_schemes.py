#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44_schemes.py — Unified M/A/S/C scheme configs, causal evaluator, and +-10% MC perturber."""
from __future__ import annotations

from typing import Any

import numpy as np

from l44_common import EX_C6, compute_best_comp_rk, pwl

BASE_SPECS: dict[str, dict[str, Any]] = {
    "E0": {
        "label": "E0: L4.1 B1 Baseline (Fixed Clocks + ThickTrail)",
        "cfg": {"m_mode": "none", "a_mode": "none", "s_mode": "none", "top_k": 8},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "M1": {
        "label": "M1_POL_MainlineGate (MktStrong -> POL requires t4>=35|sw_r20>=0.5|rcnt>=1)",
        "cfg": {"m_mode": "m1_gate", "a_mode": "none", "s_mode": "none", "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "M2": {
        "label": "M2_POL_SoftResBoost (MktStrong -> POL t4<20 -5 / t4>=50 +4)",
        "cfg": {"m_mode": "m2_soft", "a_mode": "none", "s_mode": "none", "m2_lo": 20.0, "m2_hi": 50.0, "m2_pen": 5.0, "m2_bon": 4.0, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "A1a": {
        "label": "A1a_0925_Top20_All (SW2/Sub Top20% priority across all branches, fallback #1)",
        "cfg": {"m_mode": "none", "a_mode": "a1a_all", "s_mode": "none", "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "A1b": {
        "label": "A1b_0925_Top20_Veto (Strict veto to cash if no cand in 09:25 Top20%)",
        "cfg": {"m_mode": "none", "a_mode": "a1b_veto", "s_mode": "none", "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "A1c": {
        "label": "A1c_0925_Top20_NonPOL (09:25 Top20% priority on Non-POL, keep POL parity)",
        "cfg": {"m_mode": "none", "a_mode": "a1c_nonpol", "s_mode": "none", "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "A2": {
        "label": "A2_0925_Rerank_92 (>=92 sweet spot, -4..+6 pts by 09:25 open rank + open ZT)",
        "cfg": {"m_mode": "none", "a_mode": "a2_rerank", "s_mode": "none", "a2_gate": 92.0, "a2_scale": 1.0},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "S1a": {
        "label": "S1a_RelayBoost_All (All branches: sector prev-ZT 09:25 prem [-3,+3] + open ZT [0,+2])",
        "cfg": {"m_mode": "none", "a_mode": "none", "s_mode": "s1a_all", "s1_scale": 1.0},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "S1b": {
        "label": "S1b_RelayBoost_NonPOL (Non-POL only: sector prev-ZT 09:25 prem + open ZT [-3,+5])",
        "cfg": {"m_mode": "none", "a_mode": "none", "s_mode": "s1b_nonpol", "s1_scale": 1.0},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "S2": {
        "label": "S2_ShortTerm_NukeVeto (Literal: all prev_zt prem<=-2% or nuke>=30% -> POL/ROT only)",
        "cfg": {"m_mode": "none", "a_mode": "none", "s_mode": "s2_literal", "s2_prem": -0.02, "s2_nuke": 0.30},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "S2b": {
        "label": "S2b_ShortTerm_IceVeto (Calibrated 5% tail: NY prev_zt prem<=0% or nuke>=12% -> POL/ROT)",
        "cfg": {"m_mode": "none", "a_mode": "none", "s_mode": "s2b_ice", "s2_prem": 0.00, "s2_nuke": 0.12},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
}


def apply_l44_scheme(
    feat: dict[str, Any], rf: dict[str, Any], ctx43: dict[str, Any], ctx44: dict[str, Any],
    sc_base: np.ndarray, br_base: np.ndarray, rcnt_base: np.ndarray, tier_base: np.ndarray,
    sp: dict[str, Any], default_comp_rk: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply L4.4 M/A/S entry routing & scoring cleanly on top of L4.1 B1 base scores."""
    cfg = sp["cfg"]
    sc = sc_base.astype(np.float64, copy=True)
    tier = tier_base.astype(np.int32, copy=True)
    top_k = int(cfg.get("top_k", 999))

    is_pol = br_base == "POL"
    is_nonpol = ~is_pol
    is_low_pos = np.isin(br_base, ["POL", "ROT"])
    valid_sc = sc > -1e8

    # 1) Group M: POL mainline state routing (strictly T-day close)
    m_mode = str(cfg.get("m_mode", "none"))
    if m_mode != "none":
        mkt_str = ((ctx43["t4"] >= float(cfg.get("m1_mk_t4", 60.0))) & (ctx43["t2"] >= float(cfg.get("m1_mk_t2", 55.0)))).any(axis=1)[rf["sig_ti"]]
        if m_mode == "m1_gate":
            ok_pol = (rf["row_sw2_t4"] >= float(cfg.get("m1_t4", 35.0))) | (feat["sw_r20"] >= float(cfg.get("m1_sw", 0.50))) | (rcnt_base >= 1)
            sc = np.where(is_pol & mkt_str & (~ok_pol), np.float64(-1e9), sc)
        elif m_mode == "m2_soft":
            adj_m2 = np.where(rf["row_sw2_t4"] < float(cfg.get("m2_lo", 20.0)), -float(cfg.get("m2_pen", 5.0)),
                              np.where(rf["row_sw2_t4"] >= float(cfg.get("m2_hi", 50.0)), float(cfg.get("m2_bon", 4.0)), 0.0))
            sc = np.where(valid_sc & is_pol & mkt_str, sc + adj_m2, sc)
        valid_sc = sc > -1e8

    # 2) Group S: T+1 09:25 short-term relay boost / market cold nuke veto
    s_mode = str(cfg.get("s_mode", "none"))
    if s_mode in ("s1a_all", "s1b_nonpol"):
        scale_s = float(cfg.get("s1_scale", 1.0))
        adj_s = scale_s * (
            np.where(rf["has_any_p"], pwl(rf["comb_prem"], [-0.04, -0.01, 0.01, 0.03, 0.06], [-3.0, -1.5, 0.0, 1.5, 3.0]), 0.0)
            + pwl(rf["best_ozt"], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        )
        mask_s = valid_sc if s_mode == "s1a_all" else (valid_sc & is_nonpol)
        sc = np.where(mask_s, sc + adj_s, sc)
    elif s_mode == "s2_literal":
        cold = (rf["mkt_prem_all"] <= float(cfg.get("s2_prem", -0.02))) | (rf["mkt_nuke_all"] >= float(cfg.get("s2_nuke", 0.30)))
        sc = np.where(cold & (~is_low_pos), np.float64(-1e9), sc)
    elif s_mode == "s2b_ice":
        cold = (rf["mkt_prem_ny"] <= float(cfg.get("s2_prem", 0.00))) | (rf["mkt_nuke_ny"] >= float(cfg.get("s2_nuke", 0.12)))
        sc = np.where(cold & (~is_low_pos), np.float64(-1e9), sc)
    valid_sc = sc > -1e8

    # 3) Group A: T+1 09:25 all-market 5,000-stock mainline ranking
    a_mode = str(cfg.get("a_mode", "none"))
    if a_mode in ("a1a_all", "a1b_veto", "a1c_nonpol"):
        w_op, w_zt, w_t4 = float(cfg.get("w_op", 0.40)), float(cfg.get("w_zt", 0.30)), float(cfg.get("w_t4", 0.30))
        if default_comp_rk is not None and abs(w_op - 0.40) < 1e-9 and abs(w_zt - 0.30) < 1e-9 and abs(w_t4 - 0.30) < 1e-9:
            b_rk = default_comp_rk
        else:
            b_rk = compute_best_comp_rk(ctx44, rf, w_op, w_zt, w_t4)
        top20 = b_rk >= float(cfg.get("a1_top_rk", 0.80))
        if a_mode == "a1a_all":
            tier = top20.astype(np.int32)
        elif a_mode == "a1b_veto":
            sc = np.where(top20, sc, np.float64(-1e9))
        elif a_mode == "a1c_nonpol":
            tier = ((top20 & is_nonpol) | is_pol).astype(np.int32)
    elif a_mode == "a2_rerank":
        gate = float(cfg.get("a2_gate", 92.0))
        sc_a2 = float(cfg.get("a2_scale", 1.0)) * (
            pwl(rf["best_op_rk"], [0.0, 0.25, 0.50, 0.75, 0.95], [-4.0, -2.0, 0.0, 2.0, 4.0])
            + pwl(rf["best_ozt"], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        )
        sc = np.where(sc >= gate, sc + sc_a2, np.float64(-1e9))

    return sc, tier, top_k


def perturb_l44_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply neutral +-10% joint parameter perturbation to L4.4 entry and exit specs."""
    cfg = dict(sp["cfg"])
    ex = dict(sp["exit"])
    ex["harv_pk"] = float(ex.get("harv_pk", 0.20)) * float(rng.uniform(0.9, 1.1))
    ex["harv_dd"] = float(ex.get("harv_dd", 0.09)) * float(rng.uniform(0.9, 1.1))

    mm = str(cfg.get("m_mode", "none"))
    if mm == "m1_gate":
        for k, dv in (("m1_t4", 35.0), ("m1_sw", 0.50), ("m1_mk_t4", 60.0), ("m1_mk_t2", 55.0)):
            cfg[k] = float(cfg.get(k, dv)) * float(rng.uniform(0.9, 1.1))
    elif mm == "m2_soft":
        for k, dv in (("m2_lo", 20.0), ("m2_hi", 50.0), ("m2_pen", 5.0), ("m2_bon", 4.0), ("m1_mk_t4", 60.0), ("m1_mk_t2", 55.0)):
            cfg[k] = float(cfg.get(k, dv)) * float(rng.uniform(0.9, 1.1))

    am = str(cfg.get("a_mode", "none"))
    if am in ("a1a_all", "a1b_veto", "a1c_nonpol"):
        for k, dv in (("a1_top_rk", 0.80), ("w_op", 0.40), ("w_zt", 0.30), ("w_t4", 0.30)):
            cfg[k] = float(cfg.get(k, dv)) * float(rng.uniform(0.9, 1.1))
    elif am == "a2_rerank":
        cfg["a2_gate"] = 92.0 + float(rng.uniform(-1.5, 1.5))
        cfg["a2_scale"] = float(cfg.get("a2_scale", 1.0)) * float(rng.uniform(0.9, 1.1))

    sm = str(cfg.get("s_mode", "none"))
    if sm in ("s1a_all", "s1b_nonpol"):
        cfg["s1_scale"] = float(cfg.get("s1_scale", 1.0)) * float(rng.uniform(0.9, 1.1))
    elif sm in ("s2_literal", "s2b_ice"):
        cfg["s2_nuke"] = float(cfg.get("s2_nuke", 0.12)) * float(rng.uniform(0.9, 1.1))

    return {"label": sp["label"], "cfg": cfg, "exit": ex}, ex
