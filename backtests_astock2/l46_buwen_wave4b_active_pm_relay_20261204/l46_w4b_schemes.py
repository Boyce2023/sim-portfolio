#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w4b_schemes.py — Frozen L4.6 Wave 4B (Active PM & 3-Stage Relay) specs, scorer & MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np

from l46_w4b_common import E0_EXIT, FROZEN_W2_SPECS, apply_w2_scheme, perturb_w2_spec

BASE_L45_CFG = dict(FROZEN_W2_SPECS["BASE_L45"]["cfg"])
W1_C3_OVR = {
    "b2_mode": "clean", "b2_w_trad": 6.0, "b2_w_bio": 6.0,
    "b3_m1_exempt": True, "b5_mode": "dead_nonrot", "b5_w_dead": 4.0, "b5_rt_th": 1.8,
}
W12_OVR = {**W1_C3_OVR, "w2c_w_lag": 5.0, "w2c_w_bon": 0.0}


def _sp(label: str, base_mode: str = "w12", **overrides: Any) -> dict[str, Any]:
    if base_mode == "base":
        cfg = {**BASE_L45_CFG, **overrides}
        use_w1c3 = False
    elif base_mode == "w1":
        cfg = {**BASE_L45_CFG, **W1_C3_OVR, **overrides}
        use_w1c3 = True
    elif base_mode == "w2c":
        cfg = {**BASE_L45_CFG, "w2c_w_lag": 5.0, "w2c_w_bon": 0.0, **overrides}
        use_w1c3 = False
    else:
        cfg = {**BASE_L45_CFG, **W12_OVR, **overrides}
        use_w1c3 = True
    return {"label": label, "use_w1c3": use_w1c3, "cfg": cfg, "exit": E0_EXIT}


FROZEN_W4B_SPECS: dict[str, dict[str, Any]] = {
    # Baselines & Refs
    "BASE_L45": _sp("L4.5 Baseline (S3_C2_Rot)", "base"),
    "W1_C3": _sp("Wave 1 Winner (C3_B2_B3ex_B5s)", "w1"),
    "W2C_LagOnly_Pen5": _sp("Wave 2 Winner (W2C_LagOnly_Pen5)", "w2c"),
    "W12_Base": _sp("Wave 1 + Wave 2 Winner (W1_C3 + W2C_Pen5)", "w12"),

    # Module 4B-1: True Active PM + Crowding Inverted-U
    "W4B1_Crowd350_BASE": _sp("4B-1 CrowdPen(>350 & pm1_nh==0, NonPB -3.5) on BASE", "base", w4b_cr_th=350.0, w4b_w_cr=3.5),
    "W4B1_Crowd350_W12": _sp("4B-1 CrowdPen(>350 & pm1_nh==0, NonPB -3.5) on W12", "w12", w4b_cr_th=350.0, w4b_w_cr=3.5),
    "W4B1_Crowd300_W12": _sp("4B-1 Plateau(>300 & pm1_nh==0, NonPB -3.5) on W12", "w12", w4b_cr_th=300.0, w4b_w_cr=3.5),
    "W4B1_InvU_W12": _sp("4B-1 Full Inv-U (Sweet 15..220 +2, Crowd>350 -3.5) on W12", "w12", w4b_cr_th=350.0, w4b_w_cr=3.5, w4b_w_sw=2.0),
    "W4B1_ActPM_BASE": _sp("4B-1 Active PM SG/US(+3) + CrowdPen(>350,-3.5) on BASE", "base", w4b_cr_th=350.0, w4b_w_cr=3.5, w4b_w_act=3.0, w4b_act_mode="sg_us"),
    "W4B1_ActPM_W12": _sp("4B-1 Active PM SG/US(+3) + CrowdPen(>350,-3.5) on W12", "w12", w4b_cr_th=350.0, w4b_w_cr=3.5, w4b_w_act=3.0, w4b_act_mode="sg_us"),
    "W4B1_S1Repl_W3": _sp("4B-1 Replace W3 S1 (W12 + W3_S2/S3/D3/Kn + 4B1 S1 Fixed)", "w12", w3_safe=True, w4b_cr_th=350.0, w4b_w_cr=3.5, w4b_w_act=3.5, w4b_act_mode="s1_nonpol"),

    # Module 4B-2: 3-Stage Sector Relay
    "W4B2_SGOvh_W12": _sp("4B-2 Pure SG Overext Soft Penalty (-5pt) on W12", "w12", w4b_ovh_mode="sg_basic", w4b_w_ovh=5.0),
    "W4B2_OvhComb_W12": _sp("4B-2 Climax/Crowded Overext NonPB (-6pt) on W12", "w12", w4b_ovh_mode="comb", w4b_w_ovh=6.0),
    "W4B2_Relay_BASE": _sp("4B-2 Full Relay (OvhComb -6 + Healthy Relay +3) on BASE", "base", w4b_ovh_mode="comb", w4b_w_ovh=6.0, w4b_w_rel=3.0),
    "W4B2_Relay_W12": _sp("4B-2 Full Relay (OvhComb -6 + Healthy Relay +3) on W12", "w12", w4b_ovh_mode="comb", w4b_w_ovh=6.0, w4b_w_rel=3.0),
    "W4B2_TierDemote_Neg": _sp("4B-2 Neg Control: Hard Tier Demote Overext Leader", "w12", w4b_ovh_mode="comb", w4b_w_ovh=6.0, w4b_ovh_demote=True),

    # Combined 4B-1 + 4B-2 Flagships
    "W4B_Combo_BASE": _sp("Wave 4B Combo (4B1_ActPM + 4B2_Relay) on BASE", "base", w4b_cr_th=350.0, w4b_w_cr=3.5, w4b_w_act=3.0, w4b_act_mode="sg_us", w4b_ovh_mode="comb", w4b_w_ovh=6.0, w4b_w_rel=3.0),
    "W4B_Combo_W12": _sp("Wave 4B Combo (4B1_ActPM + 4B2_Relay) on W12", "w12", w4b_cr_th=350.0, w4b_w_cr=3.5, w4b_w_act=3.0, w4b_act_mode="sg_us", w4b_ovh_mode="comb", w4b_w_ovh=6.0, w4b_w_rel=3.0),
    "W4B_FullSynth_W123": _sp("Wave 4B Full Synthesis (W12 + W3_Safe + 4B1_S1 + 4B2_Relay)", "w12", w3_safe=True, w4b_cr_th=350.0, w4b_w_cr=3.5, w4b_w_act=3.5, w4b_act_mode="s1_nonpol", w4b_ovh_mode="comb", w4b_w_ovh=6.0, w4b_w_rel=3.0),
}


def apply_w4b_scheme(
    b: dict[str, Any], w2: dict[str, Any], w4b: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Apply L4.5/W1/W2 base + Wave 4B Active PM, Crowding Inv-U & 3-Stage Relay adjustments."""
    sc, tier, top_k, br, hd = apply_w2_scheme(b, w2, sp, sc_in, br_in, rc_in, tr_in)
    cfg = sp["cfg"]
    elig = sc >= 95.0

    adj = np.zeros(len(sc), dtype=np.float64)
    ret_pen = np.zeros(len(sc), dtype=np.float64)

    # Optional Wave 3 safe stack (S2_Bear + S3_Youzi + D3_US + Knife, zero old S1)
    if bool(cfg.get("w3_safe", False)):
        w1s, w2s, w3s = w4b["w1s"], w4b["w2s"], w4b["w3s"]
        inst_w3, yz, wash, dead = w4b["inst_w3"], w4b["yz"], w4b["wash"], w4b["dead"]
        fmv = w4b["fmv"]
        is_us = np.isin(w4b["us_cid"], [0.0, 1.0, 4.0])
        us_bear = (w4b["d3_soxx"] < -0.03) & is_us
        us_bull = (w4b["d3_soxx"] > 0.03) & is_us
        safe_wash = np.where(us_bear, 0.0, wash * (0.4 + 0.6 * inst_w3))
        adj += 2.5 * w2s * (safe_wash - 0.7 * (1.0 - wash) * (br != "POL") - 0.8 * (br == "ROT") * dead)
        adj += 2.5 * w3s * (1.0 * yz + 0.4 * wash - 0.8 * dead * np.clip((fmv - 150.0) / 200.0, 0.0, 1.0))
        adj -= 1.5 * dead * (1.0 - 0.6 * w1s * inst_w3)
        adj += np.where(us_bull & (inst_w3 >= 0.28), 2.0, 0.0) - np.where(us_bear, 3.0, 0.0)
        ret_pen += 8.0 * np.clip((-w4b["dd20"] - 0.25) / 0.15, 0.0, 1.0) * np.clip((0.28 - inst_w3) / 0.28, 0.0, 1.0)

    # 4B-1 Crowding Inverted-U (penalize passive-crowded full_fc > th with zero prev1Y Top50 PM new/heavy add)
    w_cr = float(cfg.get("w4b_w_cr", 0.0))
    if w_cr > 0.0:
        cr_th = float(cfg.get("w4b_cr_th", 350.0))
        cr_pen = np.clip((w4b["full_fc"] - cr_th) / 200.0, 0.0, 1.0)
        adj -= w_cr * cr_pen * (br != "PB") * (w4b["pm1_nh"] == 0)

    w_sw = float(cfg.get("w4b_w_sw", 0.0))
    if w_sw > 0.0:
        sw_spot = np.clip((w4b["full_fc"] - 10.0) / 20.0, 0.0, 1.0) * np.clip((260.0 - w4b["full_fc"]) / 100.0, 0.0, 1.0)
        adj += w_sw * sw_spot * (br != "PB")

    # 4B-1 True Active PM Attack Boost
    w_act = float(cfg.get("w4b_w_act", 0.0))
    if w_act > 0.0:
        amode = str(cfg.get("w4b_act_mode", "sg_us"))
        if amode == "sg_us":
            adj += w_act * w4b["act_sizable"] * np.isin(br, ["SG", "US"])
        elif amode == "s1_nonpol":
            adj += w_act * w4b["w1s"] * w4b["act_sizable"] * (br != "POL")
        elif amode == "all_nonrot":
            adj += w_act * w4b["act_sizable"] * (br != "ROT")

    # 4B-2 Overextended Leader Exhaustion & Healthy Second-Line Relay
    ovh_mode = str(cfg.get("w4b_ovh_mode", "none"))
    w_ovh = float(cfg.get("w4b_w_ovh", 0.0))
    if ovh_mode != "none" and w_ovh > 0.0:
        r20, r5, avm20, ffc = w4b["r20"], w4b["r5"], w4b["avm20"], w4b["full_fc"]
        if ovh_mode == "sg_basic":
            ovh = np.clip((r20 - 0.30) / 0.14, 0.0, 1.0) * np.clip((r5 - 0.08) / 0.10, 0.0, 1.0)
            adj -= w_ovh * ovh * (br == "SG")
        else:
            ovh_clx = np.clip((r20 - 0.28) / 0.14, 0.0, 1.0) * np.clip((r5 - 0.06) / 0.10, 0.0, 1.0) * np.clip((avm20 - 1.3) / 0.6, 0.0, 1.0)
            ovh_cr = np.clip((r20 - 0.30) / 0.14, 0.0, 1.0) * np.clip((ffc - 250.0) / 150.0, 0.0, 1.0)
            ovh = np.maximum(ovh_clx, ovh_cr)
            adj -= w_ovh * ovh * (~np.isin(br, ["PB", "POL"]))
            if bool(cfg.get("w4b_ovh_demote", False)):
                tier = np.where((ovh >= 0.5) & (~np.isin(br, ["PB", "POL"])), np.maximum(tier - 1, 0), tier)

    w_rel = float(cfg.get("w4b_w_rel", 0.0))
    if w_rel > 0.0:
        rel_ok = (
            (w4b["ldr_r20"] >= float(cfg.get("w4b_ldr_th", 0.28)))
            & (w4b["r20"] >= 0.03)
            & (w4b["r20"] <= float(cfg.get("w4b_rel_r20_hi", 0.25)))
            & w4b["not_w2c"]
            & (w4b["b180"] >= 0.85)
            & (w4b["avm20"] >= 1.15)
            & (w4b["rt20"] >= 2.0)
        )
        adj += w_rel * rel_ok * (br != "POL")

    if adj.any() or ret_pen.any():
        sc = np.where(elig, np.maximum(sc + adj, 95.01) - ret_pen, sc)
    return sc, tier, top_k, br, hd


def perturb_w4b_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Joint +-10% perturbation of L4.5, W1, W2, and Wave 4B thresholds/weights."""
    sp2, ex = perturb_w2_spec(sp, rng)
    cfg = dict(sp2["cfg"])
    for k in ("w4b_cr_th", "w4b_w_cr", "w4b_w_sw", "w4b_w_act", "w4b_w_ovh", "w4b_w_rel", "w4b_ldr_th", "w4b_rel_r20_hi"):
        if k in cfg:
            cfg[k] = float(cfg[k]) * float(rng.uniform(0.9, 1.1))
    return {"label": sp["label"], "use_w1c3": sp.get("use_w1c3", False), "cfg": cfg, "exit": ex}, ex
