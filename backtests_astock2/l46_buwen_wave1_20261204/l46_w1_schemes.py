#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w1_schemes.py — L4.6 Wave 1 scheme definitions, soft scorer & MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np

from l46_w1_common import E0_EXIT
from l45_schemes import compute_branch_greek_flags
from l44_common import compute_best_comp_rk

BASE_L45_CFG: dict[str, Any] = {
    "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot", "ct_mode": "none",
    "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0,
    "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30,
    "rot_amp_min": 0.030, "rot_beta_min": 0.70, "top_k": 999,
}


def _sp(label: str, **overrides: Any) -> dict[str, Any]:
    return {"label": label, "cfg": {**BASE_L45_CFG, **overrides}, "exit": E0_EXIT}


FROZEN_W1_SPECS: dict[str, dict[str, Any]] = {
    "BASE_L45": _sp("L4.5 Baseline (S3_C2_Rot: M1 + A1c + ROT_AvoidDead)"),
    "B1_All": _sp("B1 Literal: All-Branch SpikeFade250 (-2*c, cap -6)", b1_mode="all", b1_w=2.0, b1_cap=6.0),
    "B1_NonPOL": _sp("B1 Iterated: Non-POL SpikeFade250 (-4*c, cap -8)", b1_mode="nonpol", b1_w=4.0, b1_cap=8.0),
    "B2_Literal": _sp("B2 Literal: Full Name Orthodoxy (Reg+Trad+Bio+OldM-Ortho)", b2_mode="literal", b2_w_trad=4.0, b2_w_bio=6.0, b2_w_reg=2.0, b2_w_old=2.0, b2_w_ortho=2.0),
    "B2_Clean": _sp("B2 Iterated: Trad+BioSmall Soft Penalty (-6pt)", b2_mode="clean", b2_w_trad=6.0, b2_w_bio=6.0),
    "B2_RotTier": _sp("B2 Iterated: Trad+BioSmall (-4pt) + ROT Tier-1", b2_mode="clean_rot_tier", b2_w_trad=4.0, b2_w_bio=6.0),
    "B3_M1Exempt": _sp("B3 Iterated: Subleader M1 Surgical Exemption", b3_m1_exempt=True, b3_w=0.0),
    "B3_WeakComp": _sp("B3 Iterated: Subleader M1 Exempt + WeakSW2 (+3pt)", b3_m1_exempt=True, b3_w=3.0),
    "B4_Regime": _sp("B4 Literal: US Tech Regime (SOXX/QQQ x Hardware/Heavy)", b4_mode="regime", b4_w_bull=3.0, b4_w_bear=4.0, b4_w_buf=2.0),
    "B4_Cont": _sp("B4 Iterated: Continuous SOXX 20d Slope on Hardware", b4_mode="cont", b4_w_bull=3.0, b4_w_buf=2.0),
    "B5_Literal": _sp("B5 Literal: Overext(-4) + DeadAll(-4) + LightAct(+2.5)", b5_mode="literal", b5_w_dead=4.0, b5_w_over=4.0, b5_w_act=2.5, b5_rt_th=2.5),
    "B5_DeadNonROT": _sp("B5 Iterated: Dead Low-Turn Non-ROT (rt20<2.5, -4pt)", b5_mode="dead_nonrot", b5_w_dead=4.0, b5_rt_th=2.5),
    "B5_DeadStrict": _sp("B5 Iterated: Strict Dead Non-ROT (rt20<1.8, -4pt)", b5_mode="dead_nonrot", b5_w_dead=4.0, b5_rt_th=1.8),
    "C1_B2_B5": _sp("Combo C1: B2_Clean(-4) + B5_DeadNonROT(rt<2.5, -4)", b2_mode="clean", b2_w_trad=4.0, b2_w_bio=6.0, b5_mode="dead_nonrot", b5_w_dead=4.0, b5_rt_th=2.5),
    "C2_B2_B3ex_B5": _sp("Combo C2: B2_Clean(-4) + B3_M1Exempt + B5_DeadNonROT(-4)", b2_mode="clean", b2_w_trad=4.0, b2_w_bio=6.0, b3_m1_exempt=True, b5_mode="dead_nonrot", b5_w_dead=4.0, b5_rt_th=2.5),
    "C3_B2_B3ex_B5s": _sp("Combo C3: B2_Clean(-6) + B3_M1Exempt + B5_DeadStrict(rt<1.8,-4)", b2_mode="clean", b2_w_trad=6.0, b2_w_bio=6.0, b3_m1_exempt=True, b5_mode="dead_nonrot", b5_w_dead=4.0, b5_rt_th=1.8),
    "C4_B1np_B2_B3_B5": _sp("Combo C4: B1_NonPOL + B2_Clean + B3_M1Exempt + B5_DeadNonROT", b1_mode="nonpol", b1_w=4.0, b1_cap=8.0, b2_mode="clean", b2_w_trad=4.0, b2_w_bio=6.0, b3_m1_exempt=True, b5_mode="dead_nonrot", b5_w_dead=4.0, b5_rt_th=2.5),
    "C5_WithB4": _sp("Combo C5: C2 + B4_Regime", b2_mode="clean", b2_w_trad=4.0, b2_w_bio=6.0, b3_m1_exempt=True, b4_mode="regime", b4_w_bull=3.0, b4_w_bear=4.0, b4_w_buf=2.0, b5_mode="dead_nonrot", b5_w_dead=4.0, b5_rt_th=2.5),
}


def apply_w1_scheme(
    bundle: dict[str, Any], w1: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply L4.5 base + Wave 1 soft adjustments strictly within >=95 pool."""
    cfg = sp["cfg"]
    sc = (bundle["sc0"] if sc_in is None else sc_in).astype(np.float64, copy=True)
    br = bundle["br0"] if br_in is None else br_in
    rcnt = bundle["rc0"] if rc_in is None else rc_in
    rf, feat, ctx43, ctx44 = bundle["rf"], bundle["feat"], bundle["ctx43"], bundle["ctx44"]

    is_pol = br == "POL"
    is_nonpol = ~is_pol
    top_k = int(cfg.get("top_k", 999))

    # 1. M1 gate (with optional B3 Subleader surgical exemption)
    if str(cfg.get("m_mode", "none")) == "m1_gate":
        mkt_str = ((ctx43["t4"] >= float(cfg.get("m1_mk_t4", 60.0))) & (ctx43["t2"] >= float(cfg.get("m1_mk_t2", 55.0)))).any(axis=1)[rf["sig_ti"]]
        ok_pol = (rf["row_sw2_t4"] >= float(cfg.get("m1_t4", 35.0))) | (feat["sw_r20"] >= float(cfg.get("m1_sw", 0.50))) | (rcnt >= 1)
        if bool(cfg.get("b3_m1_exempt", False)):
            ok_pol = ok_pol | w1["b3_sub15"]
        sc = np.where(is_pol & mkt_str & (~ok_pol), np.float64(-1e9), sc)

    # 2. A1c 09:25 top20% flag on Non-POL
    w_op, w_zt, w_t4 = float(cfg.get("w_op", 0.40)), float(cfg.get("w_zt", 0.30)), float(cfg.get("w_t4", 0.30))
    if abs(w_op - 0.40) < 1e-9 and abs(w_zt - 0.30) < 1e-9 and abs(w_t4 - 0.30) < 1e-9:
        b_rk = bundle["def_rk"]
    else:
        b_rk = compute_best_comp_rk(ctx44, rf, w_op, w_zt, w_t4)
    a1c_flag = ((b_rk >= float(cfg.get("a1_top_rk", 0.80))) & is_nonpol) | is_pol

    # 3. ROT_AvoidDead
    gflags = compute_branch_greek_flags(br, bundle["greeks"], cfg)
    non_dead = gflags["non_dead"]
    tier = (2 * a1c_flag.astype(np.int32) + non_dead.astype(np.int32))

    # 4. Wave 1 Soft Scoring Adjustments (strictly clamped >= 95.01 so zero forced cash!)
    adj = np.zeros(len(sc), dtype=np.float64)

    # B1
    b1_mode = str(cfg.get("b1_mode", "none"))
    if b1_mode != "none":
        pen1 = np.minimum(float(cfg.get("b1_cap", 6.0)), float(cfg.get("b1_w", 2.0)) * w1["b1_250"])
        if b1_mode == "all":
            adj -= pen1
        elif b1_mode == "nonpol":
            adj -= np.where(is_nonpol, pen1, 0.0)

    # B2
    b2_mode = str(cfg.get("b2_mode", "none"))
    if b2_mode == "literal":
        adj += (
            -float(cfg.get("b2_w_trad", 4.0)) * w1["b2_trad"]
            - float(cfg.get("b2_w_bio", 6.0)) * w1["b2_biosm"]
            - float(cfg.get("b2_w_reg", 2.0)) * w1["b2_reg"]
            - float(cfg.get("b2_w_old", 2.0)) * w1["b2_oldm2y"]
            + float(cfg.get("b2_w_ortho", 2.0)) * w1["b2_ortho"]
        )
    elif b2_mode in ("clean", "clean_rot_tier"):
        adj += -float(cfg.get("b2_w_trad", 4.0)) * w1["b2_trad"] - float(cfg.get("b2_w_bio", 6.0)) * w1["b2_biosm"]
        if b2_mode == "clean_rot_tier":
            bad_nm = (w1["b2_trad"] > 0.5) | (w1["b2_biosm"] > 0.5)
            tier = np.where(bad_nm & (br == "ROT"), np.maximum(tier - 1, 0), tier)

    # B3 weak-SW2 score compensation
    b3_w = float(cfg.get("b3_w", 0.0))
    if b3_w > 0.0:
        weak_sw2 = (rf["row_sw2_t4"] < float(cfg.get("m1_t4", 35.0))) | (feat["sw_r20"] < float(cfg.get("m1_sw", 0.50)))
        adj += np.where(w1["b3_sub15"] & weak_sw2, b3_w, 0.0)

    # B4 US Tech Regime
    b4_mode = str(cfg.get("b4_mode", "none"))
    if b4_mode == "regime":
        us_bull = (w1["soxx_r20"] > 0.03) & (w1["soxx_r60"] > 0.05)
        us_bear = (w1["soxx_r20"] < -0.02) | (w1["qqq_r20"] < -0.02)
        is_hw = np.isin(w1["us_cid"], [0.0, 4.0])
        is_tech = np.isin(w1["us_cid"], [0.0, 1.0, 4.0])
        adj += np.where(us_bull & is_hw, float(cfg.get("b4_w_bull", 3.0)), 0.0)
        adj -= np.where(us_bear & is_tech & (w1["r60"] > 0.25) & (w1["fc"] >= 15.0), float(cfg.get("b4_w_bear", 4.0)), 0.0)
        adj += np.where(us_bear & (~is_hw), float(cfg.get("b4_w_buf", 2.0)), 0.0)
    elif b4_mode == "cont":
        is_hw = np.isin(w1["us_cid"], [0.0, 4.0])
        is_tech = np.isin(w1["us_cid"], [0.0, 1.0, 4.0])
        wb = float(cfg.get("b4_w_bull", 3.0))
        adj += np.where(is_hw, np.clip(w1["soxx_r20"] * 25.0, -wb, wb), 0.0)
        adj += np.where((~is_tech) & (w1["soxx_r20"] < -0.02), float(cfg.get("b4_w_buf", 2.0)), 0.0)

    # B5 LightChip vs Overextended / Dead Low-Turn
    b5_mode = str(cfg.get("b5_mode", "none"))
    rt_th = float(cfg.get("b5_rt_th", 2.5))
    if b5_mode == "literal":
        overext = (w1["r60"] > 0.40) & ((w1["rturn"] >= 12.0) | (w1["avm20"] >= 2.0)) & (w1["gap_px"] <= 0.5)
        dead_all = w1["rt20"] < rt_th
        light_act = (w1["r20"] >= 0.0) & (w1["r20"] <= 0.25) & (w1["avm20"] >= 1.3) & (w1["rturn"] >= 3.0) & (w1["rturn"] <= 15.0)
        adj += -float(cfg.get("b5_w_over", 4.0)) * overext - float(cfg.get("b5_w_dead", 4.0)) * dead_all + float(cfg.get("b5_w_act", 2.5)) * light_act
    elif b5_mode == "dead_nonrot":
        dead_nr = (w1["rt20"] < rt_th) & (br != "ROT")
        adj -= np.where(dead_nr, float(cfg.get("b5_w_dead", 4.0)), 0.0)

    elig = sc >= 95.0
    sc = np.where(elig, np.maximum(sc + adj, 95.01), sc)
    return sc, tier, top_k


def perturb_w1_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Joint +-10% perturbation of L4.5 and Wave 1 thresholds/weights."""
    cfg = dict(sp["cfg"])
    ex = dict(sp["exit"])
    ex["harv_pk"] = float(ex.get("harv_pk", 0.20)) * float(rng.uniform(0.9, 1.1))
    ex["harv_dd"] = float(ex.get("harv_dd", 0.09)) * float(rng.uniform(0.9, 1.1))
    for k in (
        "m1_t4", "m1_sw", "m1_mk_t4", "m1_mk_t2", "a1_top_rk", "w_op", "w_zt", "w_t4",
        "rot_amp_min", "rot_beta_min", "b1_w", "b1_cap", "b2_w_trad", "b2_w_bio",
        "b3_w", "b4_w_bull", "b4_w_bear", "b4_w_buf", "b5_w_dead", "b5_rt_th",
    ):
        if k in cfg:
            cfg[k] = float(cfg[k]) * float(rng.uniform(0.9, 1.1))
    return {"label": sp["label"], "cfg": cfg, "exit": ex}, ex
