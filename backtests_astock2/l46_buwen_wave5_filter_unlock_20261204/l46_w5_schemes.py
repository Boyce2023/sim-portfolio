#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w5_schemes.py — Frozen L4.6 Wave 5 specs, scorer & MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from l46_w5_common import E0_EXIT, FROZEN_W4B_SPECS, apply_w4b_scheme, perturb_w4b_spec, pwl

BASE_L45_CFG = dict(FROZEN_W4B_SPECS["BASE_L45"]["cfg"])
W12_CFG = dict(FROZEN_W4B_SPECS["W12_Base"]["cfg"])
W4B1_CFG = dict(FROZEN_W4B_SPECS["W4B1_ActPM_W12"]["cfg"])
W4BC_CFG = dict(FROZEN_W4B_SPECS["W4B_Combo_W12"]["cfg"])


def _sp(label: str, base_mode: str = "w4b1", **overrides: Any) -> dict[str, Any]:
    if base_mode == "base":
        cfg = {**BASE_L45_CFG, **overrides}; use_w1c3 = False
    elif base_mode == "w12":
        cfg = {**W12_CFG, **overrides}; use_w1c3 = True
    elif base_mode == "combo":
        cfg = {**W4BC_CFG, **overrides}; use_w1c3 = True
    else:
        cfg = {**W4B1_CFG, **overrides}; use_w1c3 = True
    return {"label": label, "use_w1c3": use_w1c3, "cfg": cfg, "exit": E0_EXIT}


W5A_CORE = {"w5a_mode": "act_nonclx", "w5a_act_th": 0.65, "w5a_pen_r": 3.0, "w5a_pen_a": 1.5}
W5B_CORE = {"w5b_mode": "fresh2_al", "w5b_dd60_th": -0.12, "w5b_dd20_th": -0.12, "w5b_r20_hi": -0.05, "w5b_abps_th": 12.0, "w5b_ov_cnt": 2}
W5C_CORE = {"w5c_mode": "sg_t4", "w5c_sw_th": 0.12, "w5c_t4_fl": 2.0}

FROZEN_W5_SPECS: dict[str, dict[str, Any]] = {
    "BASE_L45": _sp("L4.5 Baseline (S3_C2_Rot)", "base"),
    "W12_Base": _sp("Wave 1 + Wave 2 Winner (W1_C3 + W2C_Pen5)", "w12"),
    "W4B1_ActPM_W12": _sp("Wave 4B Robust Winner (4B1_ActPM on W12)", "w4b1"),
    "W4B_Combo_W12": _sp("Wave 4B Combo (4B1_ActPM + 4B2_Relay on W12)", "combo"),

    # Module 5A: Split tox_90d (True Fatal vs Ordinary Reduction & Risk Alert)
    "W5A_AlertOnly_W4B1": _sp("5A: Routine Risk Alert Only Unlock (-1.5pt)", "w4b1", w5a_mode="alert_only", w5a_pen_a=1.5),
    "W5A_ActPM_Pen3_W4B1": _sp("5A Core: NonROT ActPM(>=0.65,~Clx) Red -3pt + Alert -1.5pt", "w4b1", **W5A_CORE),
    "W5A_PM5_Pen3_W4B1": _sp("5A Plateau: NonROT PM1(>=5,~Clx) Red -3pt + Alert -1.5pt", "w4b1", w5a_mode="pm5_nonclx", w5a_pm_th=5.0, w5a_pen_r=3.0, w5a_pen_a=1.5),
    "W5A_Neg_AllNonFatal": _sp("5A Neg Ctrl: Blind Unlock All Non-Fatal (incl ROT/Small)", "w4b1", w5a_mode="all_nonfatal", w5a_pen_r=0.0, w5a_pen_a=0.0),

    # Module 5B: US Hardware Short-Covering Rebound -> A-share Overseas Chain
    "W5B_Fresh2_Al_W4B1": _sp("5B Core: Fresh2 US Rebound + Overseas Deep Pullback + PM1", "w4b1", **W5B_CORE),
    "W5B_Fresh1_W4B1": _sp("5B Tight: T-1 Only US Rebound + Overseas Deep Pullback", "w4b1", **{**W5B_CORE, "w5b_mode": "fresh1_al"}),
    "W5B_Neg_NoUSPremise": _sp("5B Neg Ctrl: Overseas Deep Pullback WITHOUT US Premise", "w4b1", **{**W5B_CORE, "w5b_mode": "no_us_neg"}),
    "W5B_Neg_AllowRed": _sp("5B Neg Ctrl: Allow Active Reduction Inside 5B Rebound", "w4b1", **{**W5B_CORE, "w5b_mode": "allow_red_neg"}),

    # Module 5C: Near-Miss True Leader SG t4 Fix & PB Negative Control
    "W5C_SGt4_W4B1": _sp("5C Core: SG t4 Blink Floor (rc>=3 & sw2_r20>=12%)", "w4b1", **W5C_CORE),
    "W5C_SGt4_Sw08": _sp("5C Plateau: SG t4 Blink Floor (sw2_r20>=8%)", "w4b1", w5c_mode="sg_t4", w5c_sw_th=0.08, w5c_t4_fl=2.0),
    "W5C_Neg_PBWide30": _sp("5C Neg Ctrl: Widen PB dist_ma20 to 0.30 (Huazheng-type)", "w4b1", w5c_mode="pb_wide_neg"),

    # Wave 5 Combined Synthesis
    "W5_5AC_W4B1": _sp("Wave 5 Synth (5A + 5C) on W4B1", "w4b1", **W5A_CORE, **W5C_CORE),
    "W5_5ABC_W4B1": _sp("Wave 5 Flagship (5A + 5B + 5C) on W4B1", "w4b1", **W5A_CORE, **W5B_CORE, **W5C_CORE),
    "W5_5ABC_W12": _sp("Wave 5 Robust (5A + 5B + 5C) on W12_Base", "w12", **W5A_CORE, **W5B_CORE, **W5C_CORE),
    "W5_5ABC_Combo": _sp("Wave 5 Aggressive (5A + 5B + 5C) on W4B_Combo", "combo", **W5A_CORE, **W5B_CORE, **W5C_CORE),
}


def apply_w5_scheme(
    b: dict[str, Any], w2: dict[str, Any], w5: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None, hd_in: np.ndarray | None = None,
    sc_nt_in: np.ndarray | None = None, br_nt_in: np.ndarray | None = None,
    rc_nt_in: np.ndarray | None = None, tr_nt_in: np.ndarray | None = None, hd_nt_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Apply L4.5/W1/W2/W4B + Wave 5 (5A/5B/5C) filter unlocks cleanly."""
    cfg = sp["cfg"]
    w4b = w5["w4b_ext"]
    sc_0 = (b["sc0"] if sc_in is None else sc_in).astype(np.float64, copy=True)
    br_0 = (b["br0"] if br_in is None else br_in).copy()
    rc_0 = (b["rc0"] if rc_in is None else rc_in).copy()
    tr_0 = (b["tr0"] if tr_in is None else tr_in).copy()
    hd_0 = (b["hd0"] if hd_in is None else hd_in).copy()

    sc_n = (w5["sc_nt"] if sc_nt_in is None else sc_nt_in).astype(np.float64, copy=True)
    br_n = w5["br_nt"] if br_nt_in is None else br_nt_in
    rc_n = w5["rc_nt"] if rc_nt_in is None else rc_nt_in
    tr_n = w5["tr_nt"] if tr_nt_in is None else tr_nt_in
    hd_n = w5["hd_nt"] if hd_nt_in is None else hd_nt_in

    # Module 5C: Near-miss SG t4 blink floor (or PB wide negative control)
    w5c_mode = str(cfg.get("w5c_mode", "none"))
    if w5c_mode == "sg_t4":
        sw_th, t4_fl = float(cfg.get("w5c_sw_th", 0.12)), float(cfg.get("w5c_t4_fl", 2.0))
        t4_pwl = pwl(w5["t4"], [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0])
        for arr_sc, arr_br, arr_rc in ((sc_0, br_0, rc_0), (sc_n, br_n, rc_n)):
            m_t4 = (arr_br == "SG") & (arr_sc >= 88.0) & (arr_sc < 95.0) & (arr_rc >= 3) & (w5["sw_r20"] >= sw_th) & (w5["t4"] < 40.0)
            adj_t4 = np.where(m_t4, np.maximum(0.0, t4_fl - t4_pwl), 0.0)
            cross = (arr_sc < 92.0) & (arr_sc + adj_t4 >= 92.0)
            arr_sc[:] = np.where(arr_sc > -1e8, arr_sc + adj_t4 + np.where(cross, 6.0, 0.0), -1e9)
    elif w5c_mode == "pb_wide_neg":
        m_pw = (sc_0 < 95.0) & (w5["sc_pb_wide"] >= 95.0)
        sc_0 = np.where(m_pw, w5["sc_pb_wide"], sc_0)
        br_0 = np.where(m_pw, "PB", br_0)
        hd_0 = np.where(m_pw, np.int16(10), hd_0)

    # Module 5A: Split tox_90d (Fatal/HardP hard-veto vs Active-PM Non-ROT Reduction & Routine Risk Alert)
    w5a_mode = str(cfg.get("w5a_mode", "none"))
    if w5a_mode != "none":
        tox_raw, fatal, hard_p = w5["tox_raw"], w5["has_fatal"], w5["has_hard_p"]
        h_red, h_alt = w5["has_red"], w5["has_alert"]
        ovh_clx = (w5["r20"] >= 0.30) & (w5["r5"] >= 0.15)
        if w5a_mode == "alert_only":
            m_5a = tox_raw & (~fatal) & (~hard_p) & (br_n != "ROT") & h_alt & (~h_red)
        elif w5a_mode == "act_nonclx":
            m_5a = tox_raw & (~fatal) & (~hard_p) & (br_n != "ROT") & (h_alt | (h_red & (w4b["act_sizable"] >= float(cfg.get("w5a_act_th", 0.65))) & (~ovh_clx)))
        elif w5a_mode == "pm5_nonclx":
            m_5a = tox_raw & (~fatal) & (~hard_p) & (br_n != "ROT") & (h_alt | (h_red & (w4b["pm1_cnt"] >= float(cfg.get("w5a_pm_th", 5.0))) & (~ovh_clx)))
        elif w5a_mode == "all_nonfatal":
            m_5a = tox_raw & (~fatal)
        else:
            raise ValueError(f"Unknown w5a_mode={w5a_mode}")
        m_5a &= (sc_n >= 95.0)
        pen = np.where(h_red, float(cfg.get("w5a_pen_r", 3.0)), np.where(h_alt, float(cfg.get("w5a_pen_a", 1.5)), 0.0))
        sc_0 = np.where(m_5a, sc_n - pen, sc_0)
        br_0 = np.where(m_5a, br_n, br_0); rc_0 = np.where(m_5a, rc_n, rc_0)
        tr_0 = np.where(m_5a, tr_n, tr_0); hd_0 = np.where(m_5a, hd_n, hd_0)

    sc, tier, top_k, br, _ = apply_w4b_scheme(b, w2, w4b, sp, sc_in=sc_0, br_in=br_0, rc_in=rc_0, tr_in=tr_0)
    hd = hd_0

    # Module 5B: US Hardware Short-Covering Rebound -> A-share Overseas Chain
    w5b_mode = str(cfg.get("w5b_mode", "none"))
    if w5b_mode != "none":
        T = int(w5["T"])
        ti = w5["ti"]
        ux = w5["us_sc"]
        dd60_th = float(cfg.get("w5b_dd60_th", -0.12))
        us_f1 = (
            ((ux["nv_dd60_p"] <= dd60_th) & (ux["nv_r1"] >= -0.01) & (((ux["nv_r3"] >= 0.07) & (ux["nv_r5"] >= 0.04)) | (ux["nv_r1"] >= 0.07)))
            | ((ux["sx_dd60_p"] <= dd60_th) & (ux["sx_r1"] >= -0.01) & (((ux["sx_r3"] >= 0.06) & (ux["sx_r5"] >= 0.03)) | (ux["sx_r1"] >= 0.06)))
        )
        if w5b_mode == "fresh1_al":
            us_ok = us_f1
        elif w5b_mode == "no_us_neg":
            us_ok = np.ones(T, dtype=bool)
        else:
            us_ok = (pd.Series(us_f1.astype(int)).rolling(2, min_periods=1).max().to_numpy() > 0) & (ux["nv_r1"] >= -0.015) & (ux["sx_r1"] >= -0.015)

        has_day = np.zeros(T, dtype=bool)
        m95 = sc >= 95.0
        if m95.any():
            has_day[ti[m95]] = True

        if w5b_mode == "allow_red_neg":
            tox_ok = (~w5["has_fatal"]) & (~w5["has_hard_p"]) & ((~w5["tox_raw"]) | w5["has_alert"] | (w5["has_red"] & (w4b["act_sizable"] >= float(cfg.get("w5a_act_th", 0.65)))))
        else:
            tox_ok = (~w5["has_fatal"]) & (~w5["has_hard_p"]) & ((~w5["tox_raw"]) | (w5["has_alert"] & (~w5["has_red"])))

        m_5b = (
            (sc < 95.0) & w5["clean_base"] & tox_ok & w5["is_overseas"] & us_ok[ti]
            & (w5["dd20"] <= float(cfg.get("w5b_dd20_th", -0.12)))
            & (w5["r20"] <= float(cfg.get("w5b_r20_hi", -0.05)))
            & (w5["ret"] >= 0.04) & (w5["abps"] >= float(cfg.get("w5b_abps_th", 12.0)))
            & (w5["avm20"] >= 0.90) & (w5["ov_day_cnt"] >= int(cfg.get("w5b_ov_cnt", 2)))
            & (w4b["pm1_cnt"] >= 1) & (~has_day[ti])
        )
        sc_5b = (
            90.0 + pwl(-w5["dd20"], [0.12, 0.22, 0.35], [0.0, 5.0, 9.0])
            + pwl(w5["ret"], [0.04, 0.08, 0.15], [0.0, 4.0, 8.0])
            + pwl(w5["abps"], [10.0, 25.0, 60.0], [0.0, 4.0, 7.0])
            + pwl(w4b["pm1_cnt"], [1.0, 4.0, 10.0], [0.0, 3.0, 6.0])
        )
        sc = np.where(m_5b, np.maximum(sc_5b, 95.01), sc)
        tier = np.where(m_5b, np.int32(0), tier)
        br = np.where(m_5b, "US", br)
        hd = np.where(m_5b, np.int16(10), hd)

    return sc, tier, top_k, br, hd


def perturb_w5_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Joint +-10% perturbation of L4.5, W1, W2, W4B, and Wave 5 thresholds/weights."""
    sp2, ex = perturb_w4b_spec(sp, rng)
    cfg = dict(sp2["cfg"])
    for k in ("w5a_act_th", "w5a_pm_th", "w5a_pen_r", "w5a_pen_a", "w5b_dd60_th", "w5b_dd20_th", "w5b_abps_th", "w5c_sw_th", "w5c_t4_fl"):
        if k in cfg:
            cfg[k] = float(cfg[k]) * float(rng.uniform(0.9, 1.1))
    return {"label": sp["label"], "use_w1c3": sp.get("use_w1c3", False), "cfg": cfg, "exit": ex}, ex
