#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l45_schemes.py — Unified L4.5 component scorer, hierarchy builder, close-tie queue & MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from l44_common import EX_C6, compute_best_comp_rk
from l43_sim_engine import build_l41_queue


def compute_branch_greek_flags(
    br: np.ndarray, gr: dict[str, np.ndarray], cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute strictly causal binary/score branch-aligned Greek indicators."""
    amp20, vol20, beta = gr["amp20"], gr["vol20"], gr["beta"]
    alpha, gamma, vega = gr["alpha"], gr["gamma"], gr["vega"]

    rot_amp = float(cfg.get("rot_amp_min", 0.030))
    rot_beta = float(cfg.get("rot_beta_min", 0.70))
    soft_beta = float(cfg.get("soft_beta_min", 0.80))
    pol_vega = float(cfg.get("pol_vega_min", 1.05))

    dead_rot = (br == "ROT") & ((amp20 < rot_amp) | (beta < rot_beta))
    good_beta = beta >= soft_beta

    pol_ok = (br == "POL") & (vega >= pol_vega) & (beta >= rot_beta)
    sg_ok = (br == "SG") & (gamma > 0.0) & (beta >= rot_beta)
    pb_ok = (br == "PB") & (alpha > 0.0) & (vol20 >= 0.025)
    rot_ok = (br == "ROT") & (~dead_rot)
    us_ok = br == "US"
    bg_tier_ok = pol_ok | sg_ok | pb_ok | rot_ok | us_ok

    # Continuous centered branch-Greek score (used only for close-tie or bounded nudge)
    bg_score = np.zeros(len(br), dtype=np.float64)
    m_pol = br == "POL"
    bg_score[m_pol] = np.clip((vega[m_pol] - 1.0) * 2.0, -1.5, 1.5) + np.clip((beta[m_pol] - 0.8) * 1.5, -1.5, 1.5)
    m_sg = br == "SG"
    bg_score[m_sg] = np.clip(gamma[m_sg] * 0.8, -1.5, 1.5) + np.clip((beta[m_sg] - 0.8) * 1.5, -1.5, 1.5)
    m_pb = br == "PB"
    bg_score[m_pb] = np.clip(alpha[m_pb] * 8.0, -1.5, 1.5) + np.clip((vol20[m_pb] - 0.03) * 60.0, -1.5, 1.5)
    m_rot = br == "ROT"
    bg_score[m_rot] = np.where(dead_rot[m_rot], -2.0, np.clip((beta[m_rot] - 0.7) * 1.5, 0.0, 1.5))

    return {
        "dead_rot": dead_rot, "non_dead": ~dead_rot, "good_beta": good_beta,
        "pol_ok": pol_ok, "sg_ok": sg_ok, "pb_ok": pb_ok, "bg_tier_ok": bg_tier_ok,
        "bg_score": bg_score,
    }


def apply_l45_scheme(
    bundle: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply L4.5 components strictly within L4.1 >=95 pool, returning (sc, tier, top_k)."""
    cfg = sp["cfg"]
    sc = (bundle["sc0"] if sc_in is None else sc_in).astype(np.float64, copy=True)
    br = bundle["br0"] if br_in is None else br_in
    rcnt = bundle["rc0"] if rc_in is None else rc_in
    tr0 = (bundle["tr0"] if tr_in is None else tr_in).astype(np.int32, copy=True)
    rf, feat, ctx43, ctx44 = bundle["rf"], bundle["feat"], bundle["ctx43"], bundle["ctx44"]

    is_pol = br == "POL"
    is_nonpol = ~is_pol
    top_k = int(cfg.get("top_k", 999))

    # 1. M1 mainline gate on POL
    if str(cfg.get("m_mode", "none")) == "m1_gate":
        mkt_str = ((ctx43["t4"] >= float(cfg.get("m1_mk_t4", 60.0))) & (ctx43["t2"] >= float(cfg.get("m1_mk_t2", 55.0)))).any(axis=1)[rf["sig_ti"]]
        ok_pol = (rf["row_sw2_t4"] >= float(cfg.get("m1_t4", 35.0))) | (feat["sw_r20"] >= float(cfg.get("m1_sw", 0.50))) | (rcnt >= 1)
        sc = np.where(is_pol & mkt_str & (~ok_pol), np.float64(-1e9), sc)

    # 2. A1c 09:25 top20% flag on Non-POL (POL stays parity)
    a_mode = str(cfg.get("a_mode", "none"))
    if a_mode == "a1c_nonpol":
        w_op, w_zt, w_t4 = float(cfg.get("w_op", 0.40)), float(cfg.get("w_zt", 0.30)), float(cfg.get("w_t4", 0.30))
        if abs(w_op - 0.40) < 1e-9 and abs(w_zt - 0.30) < 1e-9 and abs(w_t4 - 0.30) < 1e-9:
            b_rk = bundle["def_rk"]
        else:
            b_rk = compute_best_comp_rk(ctx44, rf, w_op, w_zt, w_t4)
        top20 = b_rk >= float(cfg.get("a1_top_rk", 0.80))
        a1c_flag = (top20 & is_nonpol) | is_pol
    else:
        a1c_flag = np.zeros(len(sc), dtype=bool)

    # 3. Greeks / dead-ROT / SoftBeta flags
    gflags = compute_branch_greek_flags(br, bundle["greeks"], cfg)
    non_dead = gflags["non_dead"]
    good_beta = gflags["good_beta"]
    bg_ok = gflags["bg_tier_ok"]

    # Optional bounded score nudge (strictly clamped >= 95.01 for eligible >= 95 rows)
    bg_nudge_w = float(cfg.get("bg_nudge_w", 0.0))
    if bg_nudge_w > 0.0:
        elig = sc >= 95.0
        sc = np.where(elig, np.maximum(sc + bg_nudge_w * gflags["bg_score"], 95.01), sc)

    # Optional D2/D1 bounded nudge (strictly clamped >= 95.01)
    d2_nudge_w = float(cfg.get("d2_nudge_w", 0.0))
    if d2_nudge_w > 0.0:
        elig = sc >= 95.0
        d2 = bundle["proj"]["d2_breadth_dual"]
        q3 = bundle["proj"]["is_q3_pri"].astype(np.float64)
        adj = d2_nudge_w * (np.clip((d2 - 45.0) / 15.0, -1.0, 1.5) - 1.5 * q3)
        sc = np.where(elig, np.maximum(sc + adj, 95.01), sc)

    # 4. Non-colliding tier hierarchy
    tmode = str(cfg.get("tier_mode", "base"))
    if tmode == "base":
        tier = tr0
    elif tmode == "a1c_only":
        tier = a1c_flag.astype(np.int32)
    elif tmode == "rot_only":
        tier = non_dead.astype(np.int32)
    elif tmode == "beta_only":
        tier = good_beta.astype(np.int32)
    elif tmode == "bg_only":
        tier = bg_ok.astype(np.int32)
    elif tmode == "rot_then_a1c":
        tier = (2 * non_dead.astype(np.int32) + a1c_flag.astype(np.int32))
    elif tmode == "a1c_then_rot":
        tier = (2 * a1c_flag.astype(np.int32) + non_dead.astype(np.int32))
    elif tmode == "l44e_sum":
        tier = (non_dead.astype(np.int32) + a1c_flag.astype(np.int32))
    elif tmode == "beta_then_a1c":
        tier = (2 * good_beta.astype(np.int32) + a1c_flag.astype(np.int32))
    elif tmode == "a1c_then_beta":
        tier = (2 * a1c_flag.astype(np.int32) + good_beta.astype(np.int32))
    elif tmode == "rot_a1c_bg":
        tier = (4 * non_dead.astype(np.int32) + 2 * a1c_flag.astype(np.int32) + bg_ok.astype(np.int32))
    elif tmode == "a1c_rot_bg":
        tier = (4 * a1c_flag.astype(np.int32) + 2 * non_dead.astype(np.int32) + bg_ok.astype(np.int32))
    elif tmode == "a1c_then_bg":
        tier = (2 * a1c_flag.astype(np.int32) + bg_ok.astype(np.int32))
    elif tmode == "bg_then_a1c":
        tier = (2 * bg_ok.astype(np.int32) + a1c_flag.astype(np.int32))
    else:
        raise ValueError(f"Unknown tier_mode={tmode}")

    return sc, tier, top_k
