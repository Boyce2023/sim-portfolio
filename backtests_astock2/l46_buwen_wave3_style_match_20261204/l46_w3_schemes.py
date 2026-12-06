#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w3_schemes.py — Frozen L4.6 Wave 3 (Style x Market Regime) specs, scorer & MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np

from l46_w3_common import E0_EXIT, FROZEN_W1_SPECS, apply_w1_scheme

BASE_L45_CFG = dict(FROZEN_W1_SPECS["BASE_L45"]["cfg"])
W1_C3_CFG = dict(FROZEN_W1_SPECS["C3_B2_B3ex_B5s"]["cfg"])


def _sp(label: str, base_cfg: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    return {"label": label, "cfg": {**base_cfg, **overrides}, "exit": E0_EXIT}


FROZEN_W3_SPECS: dict[str, dict[str, Any]] = {
    "BASE_L45": _sp("L4.5 Baseline (S3_C2_Rot)", BASE_L45_CFG),
    "W1_C3": _sp("Wave 1 Winner (C3_B2_B3ex_B5s)", W1_C3_CFG),
    "SM_S1_Bull": _sp("Ablation: State 1 Inst Bull Only on C3", W1_C3_CFG, w_bull=3.0),
    "SM_S2_Bear": _sp("Ablation: State 2 Bear Washout-Core Only on C3", W1_C3_CFG, w_bear=3.0),
    "SM_S3_Youzi": _sp("Ablation: State 3 Youzi Warm Only on C3", W1_C3_CFG, w_yz=3.0),
    "SM_D3_US": _sp("Ablation: D3 US Tech Chain Guard Only on C3", W1_C3_CFG, w_d3=2.0),
    "SM_DeadTurn": _sp("Ablation: Universal Dead-Turn Penalty Only on C3", W1_C3_CFG, w_dead=1.5),
    "SM_Core_L45": _sp("StyleMatch Pure Soft on L4.5 (No Cash Retreat)", BASE_L45_CFG, w_bull=2.5, w_bear=2.5, w_yz=2.5, w_dead=1.5, w_d3=2.0),
    "SM_Core_C3": _sp("StyleMatch Pure Soft on C3 (No Cash Retreat)", W1_C3_CFG, w_bull=2.5, w_bear=2.5, w_yz=2.5, w_dead=1.5, w_d3=2.0),
    "SM_Demote_Giant": _sp("StyleMatch C3 + Dead Giant ROT Tier Demote", W1_C3_CFG, w_bull=2.5, w_bear=2.5, w_yz=2.5, w_dead=1.5, w_d3=2.0, dem_mode="giant_rot"),
    "SM_Demote_All": _sp("StyleMatch C3 + Dead/Bear ROT Tier Demote", W1_C3_CFG, w_bull=3.5, w_bear=3.5, w_yz=3.5, w_dead=2.0, w_d3=2.5, dem_mode="all_dead_bear"),
    "SM_Knife_C3": _sp("StyleMatch C3 + Weak-Inst Falling Knife Guard", W1_C3_CFG, w_bull=2.5, w_bear=2.5, w_yz=2.5, w_dead=1.5, w_d3=2.0, w_knife=8.0),
    "SM_BearRet_C3": _sp("StyleMatch C3 + Knife + Severe Bear Soft Retreat", W1_C3_CFG, w_bull=2.5, w_bear=2.5, w_yz=2.5, w_dead=1.5, w_d3=2.0, w_knife=8.0, w_bear_ret=6.0),
    "SM_NoD3_Knife_C3": _sp("StyleMatch C3 + Knife (Zero D3 US Tilt)", W1_C3_CFG, w_bull=2.5, w_bear=2.5, w_yz=2.5, w_dead=1.5, w_d3=0.0, w_knife=8.0),
}


def apply_w3_scheme(
    b: dict[str, Any], w1: dict[str, Any], w3: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply Wave 1 base + Wave 3 continuous soft Style x Market Regime matching."""
    sc, tier, top_k = apply_w1_scheme(b, w1, sp, sc_in, br_in, rc_in, tr_in)
    cfg = sp["cfg"]
    br = b["br0"] if br_in is None else br_in
    elig = sc >= 95.0

    w_bull = float(cfg.get("w_bull", 0.0))
    w_bear = float(cfg.get("w_bear", 0.0))
    w_yz = float(cfg.get("w_yz", 0.0))
    w_dead = float(cfg.get("w_dead", 0.0))
    w_d3 = float(cfg.get("w_d3", 0.0))
    dem_mode = str(cfg.get("dem_mode", "none"))
    w_knife = float(cfg.get("w_knife", 0.0))
    w_bear_ret = float(cfg.get("w_bear_ret", 0.0))

    if w_bull == 0.0 and w_bear == 0.0 and w_yz == 0.0 and w_dead == 0.0 and w_d3 == 0.0 and dem_mode == "none" and w_knife == 0.0 and w_bear_ret == 0.0:
        return sc, tier, top_k

    inst, yz, wash = w3["inst"], w3["youzi"], w3["wash"]
    dead, lact = w3["dead_turn"], w3["light_act"]
    w1s, w2s, w3s = w3["w_s1"], w3["w_s2"], w3["w_s3"]
    fmv, dd20 = w3["fmv"], w3["dd20"]
    is_us = np.isin(w3["us_cid"], [0.0, 1.0, 4.0])
    us_bear = (w3["d3_soxx"] < -0.03) & is_us
    us_bull = (w3["d3_soxx"] > 0.03) & is_us

    adj = np.zeros(len(sc), dtype=np.float64)
    if w_bull > 0.0:
        small_wild = np.clip((70.0 - fmv) / 40.0, 0.0, 1.0) * np.clip((0.35 - inst) / 0.35, 0.0, 1.0)
        adj += w_bull * w1s * (0.8 * inst * (1.0 - 0.5 * dead) + 0.5 * lact - 0.8 * small_wild)

    if w_bear > 0.0:
        safe_wash = np.where(us_bear, 0.0, wash * (0.4 + 0.6 * inst))
        adj += w_bear * w2s * (safe_wash - 0.7 * (1.0 - wash) * (br != "POL") - 0.8 * (br == "ROT") * dead)

    if w_yz > 0.0:
        dead_giant = dead * np.clip((fmv - 150.0) / 200.0, 0.0, 1.0)
        adj += w_yz * w3s * (1.0 * yz + 0.4 * wash - 0.8 * dead_giant)

    if w_dead > 0.0:
        adj -= w_dead * dead * (1.0 - 0.6 * w1s * inst)

    if w_d3 > 0.0:
        adj += np.where(us_bull & (inst >= 0.28), w_d3, 0.0) - np.where(us_bear, 1.5 * w_d3, 0.0)

    if dem_mode == "giant_rot":
        m_dem = (br == "ROT") & (dead > 0.4) & (fmv >= 300.0) & (w1s < 0.5)
        tier = np.where(m_dem, np.maximum(tier - 1, 0), tier)
    elif dem_mode == "all_dead_bear":
        m_dem = (br == "ROT") & (((dead > 0.5) & (w1s < 0.5)) | (w2s > 0.5))
        tier = np.where(m_dem, np.maximum(tier - 1, 0), tier)

    ret_pen = np.zeros(len(sc), dtype=np.float64)
    if w_knife > 0.0:
        knife = np.clip((-dd20 - 0.25) / 0.15, 0.0, 1.0) * np.clip((0.28 - inst) / 0.28, 0.0, 1.0)
        ret_pen += w_knife * knife
    if w_bear_ret > 0.0:
        sb = np.maximum(0.0, w2s - 0.65) / 0.35
        bad_b = np.maximum((br == "ROT") * dead, (1.0 - wash) * (br != "POL") * (1.0 - inst))
        ret_pen += w_bear_ret * sb * bad_b

    sc = np.where(elig, np.maximum(sc + adj, 95.01) - ret_pen, sc)
    return sc, tier, top_k


def perturb_w3_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Joint +-10% perturbation of L4.5, Wave 1, and Wave 3 StyleMatch parameters."""
    cfg = dict(sp["cfg"])
    ex = dict(sp["exit"])
    ex["harv_pk"] = float(ex.get("harv_pk", 0.20)) * float(rng.uniform(0.9, 1.1))
    ex["harv_dd"] = float(ex.get("harv_dd", 0.09)) * float(rng.uniform(0.9, 1.1))
    for k in (
        "m1_t4", "m1_sw", "m1_mk_t4", "m1_mk_t2", "a1_top_rk", "w_op", "w_zt", "w_t4",
        "rot_amp_min", "rot_beta_min", "b2_w_trad", "b2_w_bio", "b5_w_dead", "b5_rt_th",
        "w_bull", "w_bear", "w_yz", "w_dead", "w_d3", "w_knife", "w_bear_ret",
    ):
        if k in cfg:
            cfg[k] = float(cfg[k]) * float(rng.uniform(0.9, 1.1))
    return {"label": sp["label"], "cfg": cfg, "exit": ex}, ex
