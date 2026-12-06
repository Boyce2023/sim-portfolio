#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w2_schemes.py — L4.6 Wave 2 scheme specs, scorer & MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np

from l46_w2_common import E0_EXIT, compute_best_comp_rk, compute_branch_greek_flags
from l46_w1_schemes import apply_w1_scheme, perturb_w1_spec

BASE_L45_CFG: dict[str, Any] = {
    "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot", "ct_mode": "none",
    "m1_t4": 35.0, "m1_sw": 0.50, "m1_mk_t4": 60.0, "m1_mk_t2": 55.0,
    "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30,
    "rot_amp_min": 0.030, "rot_beta_min": 0.70, "top_k": 999,
}
W1C3_OVR: dict[str, Any] = {
    "b2_mode": "clean", "b2_w_trad": 6.0, "b2_w_bio": 6.0,
    "b3_m1_exempt": True, "b5_mode": "dead_nonrot", "b5_w_dead": 4.0, "b5_rt_th": 1.8,
}


def _sp(label: str, use_w1c3: bool = False, **overrides: Any) -> dict[str, Any]:
    cfg = {**BASE_L45_CFG, **(W1C3_OVR if use_w1c3 else {}), **overrides}
    return {"label": label, "use_w1c3": use_w1c3, "cfg": cfg, "exit": E0_EXIT}


FROZEN_W2_SPECS: dict[str, dict[str, Any]] = {
    "BASE_L45": _sp("L4.5 Baseline (S3_C2_Rot)"),
    "W1_C3": _sp("Wave 1 Winner (C3_B2_B3ex_B5s)", use_w1c3=True),
    "W2A_ROT_Unlock": _sp("W2A Literal: ROT Unlock on CoreLeader50 Strong", w2a_mode="rot_unlock", w2a_r20_th=0.02, w2a_ma20_th=0.55, w2a_t4_th=50.0),
    "W2A_SGRecov_Safe": _sp("W2A Iterated: SG_Recov Unlock (c3_lag + CL50, Tier-0 Safe)", w2a_mode="sg_recov_safe", w2a_r20_th=0.01, w2a_ma20_th=0.50, w2a_t4_th=45.0, w2a_off=7.0),
    "W2A_SGRecov_Comp": _sp("W2A Compete: SG_Recov Unlock (c3_lag + CL50, A1c Tier)", w2a_mode="sg_recov_comp", w2a_r20_th=0.01, w2a_ma20_th=0.50, w2a_t4_th=45.0, w2a_off=7.0),
    "W2A_SGRecov_Th80": _sp("W2A Sensitivity: SG_Recov Unlock (Top-80 CL Thermometer)", w2a_mode="sg_recov_th80", w2a_r20_th=0.01, w2a_ma20_th=0.50, w2a_t4_th=45.0, w2a_off=7.0),
    "W2B_BearVeto_ROT": _sp("W2B Literal: ROT Hard Veto on Fake-Stable Bear", w2b_mode="veto_rot", w2b_r20_th=-0.03, w2b_ma20_th=0.35, w2b_c3dd_th=-0.10),
    "W2B_FakeBear_Soft6": _sp("W2B Iterated: Uncapped -6pt Fake-Stable Bear on NonPOL", w2b_mode="fake_uncap", w2b_w=6.0, w2b_r20_th=-0.01, w2b_ma20_th=0.42),
    "W2B_DivBear_Soft5": _sp("W2B Refined: Divergence Bear Guard (-5pt NonPOL, c3-cl>=3%)", w2b_mode="div_uncap", w2b_w=5.0, w2b_div_th=0.03, w2b_ma20_th=0.38),
    "W2B_BearClamp": _sp("W2B SoftRank: Clamped -6pt Bear Guard (Zero Cash Forced)", w2b_mode="bear_clamp", w2b_w=6.0, w2b_r20_th=-0.01, w2b_ma20_th=0.42),
    "W2C_LagOnly_Pen5": _sp("W2C Core: 60d Wave-2 Laggard Continuous Penalty (-5pt NonPOL)", w2c_w_lag=5.0, w2c_w_bon=0.0),
    "W2C_Lag5_W1_15": _sp("W2C Full: Wave-2 Laggard (-5pt) + Wave-1 Light Inst (+1.5pt)", w2c_w_lag=5.0, w2c_w_bon=1.5),
    "W2_Combo_AC": _sp("W2 Combo AC: SG_Recov_Safe + W2C_Full", w2a_mode="sg_recov_safe", w2a_r20_th=0.01, w2a_ma20_th=0.50, w2a_t4_th=45.0, w2a_off=7.0, w2c_w_lag=5.0, w2c_w_bon=1.5),
    "W2_Combo_ABC": _sp("W2 Combo ABC: SG_Recov_Safe + W2B_Div5 + W2C_Full", w2a_mode="sg_recov_safe", w2a_r20_th=0.01, w2a_ma20_th=0.50, w2a_t4_th=45.0, w2a_off=7.0, w2b_mode="div_uncap", w2b_w=5.0, w2b_div_th=0.03, w2b_ma20_th=0.38, w2c_w_lag=5.0, w2c_w_bon=1.5),
    "W1C3_Plus_W2AC": _sp("Fusion AC: W1_C3 + W2A_SGRecov_Safe + W2C_Full", use_w1c3=True, w2a_mode="sg_recov_safe", w2a_r20_th=0.01, w2a_ma20_th=0.50, w2a_t4_th=45.0, w2a_off=7.0, w2c_w_lag=5.0, w2c_w_bon=1.5),
    "W1C3_Plus_W2ABC": _sp("Fusion ABC: W1_C3 + W2A_SGRecov_Safe + W2B_Div5 + W2C_Full", use_w1c3=True, w2a_mode="sg_recov_safe", w2a_r20_th=0.01, w2a_ma20_th=0.50, w2a_t4_th=45.0, w2a_off=7.0, w2b_mode="div_uncap", w2b_w=5.0, w2b_div_th=0.03, w2b_ma20_th=0.38, w2c_w_lag=5.0, w2c_w_bon=1.5),
}


def apply_w2_scheme(
    bundle: dict[str, Any], w2: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Apply L4.5/W1 base + Wave 2 mechanisms, returning (sc, tier, top_k, br, hd)."""
    cfg = sp["cfg"]
    br = (bundle["br0"] if br_in is None else br_in).copy()
    hd = bundle["hd0"].copy()
    rcnt = bundle["rc0"] if rc_in is None else rc_in

    if bool(sp.get("use_w1c3", False)):
        sc, tier, top_k = apply_w1_scheme(bundle, w2["w1"], sp, sc_in, br_in, rc_in, tr_in)
    else:
        sc = (bundle["sc0"] if sc_in is None else sc_in).astype(np.float64, copy=True)
        rf, feat, ctx43, ctx44 = bundle["rf"], bundle["feat"], bundle["ctx43"], bundle["ctx44"]
        is_pol = br == "POL"
        mkt_str = ((ctx43["t4"] >= float(cfg["m1_mk_t4"])) & (ctx43["t2"] >= float(cfg["m1_mk_t2"]))).any(axis=1)[rf["sig_ti"]]
        ok_pol = (rf["row_sw2_t4"] >= float(cfg["m1_t4"])) | (feat["sw_r20"] >= float(cfg["m1_sw"])) | (rcnt >= 1)
        sc = np.where(is_pol & mkt_str & (~ok_pol), np.float64(-1e9), sc)

        w_op, w_zt, w_t4 = float(cfg["w_op"]), float(cfg["w_zt"]), float(cfg["w_t4"])
        b_rk = bundle["def_rk"] if (abs(w_op - 0.40) < 1e-9 and abs(w_zt - 0.30) < 1e-9 and abs(w_t4 - 0.30) < 1e-9) else compute_best_comp_rk(ctx44, rf, w_op, w_zt, w_t4)
        a1c_flag = ((b_rk >= float(cfg["a1_top_rk"])) & (~is_pol)) | is_pol
        gflags = compute_branch_greek_flags(br, bundle["greeks"], cfg)
        tier = (2 * a1c_flag.astype(np.int32) + gflags["non_dead"].astype(np.int32))
        top_k = int(cfg.get("top_k", 999))

    ti = w2["ti"]
    is_nonpol = br != "POL"
    th50, th80 = w2["th50"], w2["th80"]

    # W2B: Fake-Stable Bear Guard
    w2b_mode = str(cfg.get("w2b_mode", "none"))
    if w2b_mode == "veto_rot":
        fb = (w2["c300_dd120"] > float(cfg["w2b_c3dd_th"])) & (th50["med_r20"] < float(cfg["w2b_r20_th"])) & (th50["pct_ma20"] < float(cfg["w2b_ma20_th"]))
        sc = np.where(fb[ti] & (br == "ROT"), np.float64(-1e9), sc)
    elif w2b_mode == "fake_uncap":
        bear_i = np.clip((-th50["med_r20"] + float(cfg["w2b_r20_th"])) / 0.05, 0.0, 1.0) * np.clip((float(cfg["w2b_ma20_th"]) - th50["pct_ma20"]) / 0.15, 0.0, 1.0)
        fake_i = bear_i * np.clip((w2["c300_dd120"] + 0.14) / 0.08, 0.0, 1.0)
        sc = np.where(sc >= 95.0, sc - float(cfg["w2b_w"]) * fake_i[ti] * is_nonpol, sc)
    elif w2b_mode == "div_uncap":
        div_i = np.clip(((w2["c300_r20"] - th50["med_r20"]) - float(cfg["w2b_div_th"])) / 0.05, 0.0, 1.0) * np.clip((float(cfg["w2b_ma20_th"]) - th50["pct_ma20"]) / 0.15, 0.0, 1.0)
        sc = np.where(sc >= 95.0, sc - float(cfg["w2b_w"]) * div_i[ti] * is_nonpol, sc)
    elif w2b_mode == "bear_clamp":
        bear_i = np.clip((-th50["med_r20"] + float(cfg["w2b_r20_th"])) / 0.05, 0.0, 1.0) * np.clip((float(cfg["w2b_ma20_th"]) - th50["pct_ma20"]) / 0.15, 0.0, 1.0)
        sc = np.where(sc >= 95.0, np.maximum(sc - float(cfg["w2b_w"]) * bear_i[ti] * is_nonpol, 95.01), sc)

    # W2C: 60d Wave-1 vs Wave-2 Laggard (strictly Non-POL)
    w_lag = float(cfg.get("w2c_w_lag", 0.0))
    w_bon = float(cfg.get("w2c_w_bon", 0.0))
    if w_lag > 0.0 or w_bon > 0.0:
        w2_lag_cont = (
            is_nonpol
            * np.clip((w2["prior_wave_amp"] - 0.25) / 0.30, 0.0, 1.0)
            * np.clip((-w2["dd_pk60"] - 0.03) / 0.12, 0.0, 1.0)
            * np.clip((0.90 - w2["rk20"]) / 0.25, 0.0, 1.0)
        )
        w1_light = is_nonpol & (w2["prior_max_r20"] < 0.25) & (w2["fc"] >= 15.0) & (w2["rt20"] <= 8.0) & (w2["avm20"] >= 1.25) & (w2["r20"] >= 0.02) & (w2["r20"] <= 0.30)
        sc = np.where(sc >= 95.0, sc - w_lag * w2_lag_cont + w_bon * w1_light, sc)

    # W2A: CoreLeader Recovery Clock Unlock
    w2a_mode = str(cfg.get("w2a_mode", "none"))
    if w2a_mode == "rot_unlock":
        cl_s = (th50["med_r20"] > float(cfg["w2a_r20_th"])) & (th50["pct_ma20"] > float(cfg["w2a_ma20_th"])) & (th50["top3_t4"] >= float(cfg["w2a_t4_th"]))
        u = (~w2["reg_dual"][ti]) & cl_s[ti] & (sc < 95.0) & (w2["sc_rot_noreg"] >= 95.0)
        sc = np.where(u, w2["sc_rot_noreg"], sc)
        br = np.where(u, "ROT", br)
        hd = np.where(u, np.int16(8), hd)
        tier = np.where(u, np.int32(0), tier)
    elif w2a_mode in ("sg_recov_safe", "sg_recov_comp", "sg_recov_th80"):
        th = th80 if w2a_mode == "sg_recov_th80" else th50
        cl_r = (th["med_r20"] > float(cfg["w2a_r20_th"])) & (th["pct_ma20"] > float(cfg["w2a_ma20_th"])) & (th["top3_t4"] >= float(cfg["w2a_t4_th"]))
        sc_rec = np.where(w2["sg_rec_elig"] & cl_r[ti] & w2["c3_lag"][ti], w2["sc_sg_rec_raw"] + float(cfg["w2a_off"]), np.float64(-1e9))
        if w2a_mode in ("sg_recov_safe", "sg_recov_th80"):
            has_day = np.zeros(w2["T"], dtype=bool)
            m95 = sc >= 95.0
            if m95.any():
                has_day[ti[m95]] = True
            u = (~has_day[ti]) & (sc_rec >= 95.0)
            tier = np.where(u, np.int32(0), tier)
        else:
            u = (sc_rec >= 95.0) & (sc_rec > sc)
            a1c_rec = bundle["def_rk"] >= float(cfg["a1_top_rk"])
            tier = np.where(u, 2 * a1c_rec.astype(np.int32) + 1, tier)
        sc = np.where(u, sc_rec, sc)
        br = np.where(u, "SG", br)
        hd = np.where(u, np.int16(10), hd)

    return sc, tier, top_k, br, hd


def perturb_w2_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Joint +-10% perturbation of L4.5/W1 and Wave 2 thresholds/weights."""
    sp1, ex = perturb_w1_spec(sp, rng)
    cfg = dict(sp1["cfg"])
    for k in ("w2a_ma20_th", "w2a_t4_th", "w2a_off", "w2b_w", "w2b_ma20_th", "w2b_div_th", "w2c_w_lag", "w2c_w_bon"):
        if k in cfg:
            cfg[k] = float(cfg[k]) * float(rng.uniform(0.9, 1.1))
    return {"label": sp["label"], "use_w1c3": sp.get("use_w1c3", False), "cfg": cfg, "exit": ex}, ex
