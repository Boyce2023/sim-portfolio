#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_final_schemes.py — Pre-registered L4.6 gradient schemes, unified scorer & paired CRN MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from l46_final_common import (
    BASE_L45_CFG, B1_SPEC, E0_EXIT, apply_w2_scheme, pwl, run_w4a_sim,
)

W1_C3_OVR: dict[str, Any] = {
    "b2_mode": "clean", "b2_w_trad": 6.0, "b2_w_bio": 6.0,
    "b3_m1_exempt": True,
    "b5_mode": "dead_nonrot", "b5_w_dead": 4.0, "b5_rt_th": 1.8,
}
W2C_OVR: dict[str, Any] = {"w2c_w_lag": 5.0, "w2c_w_bon": 0.0}
W4A_SPREAD_OVR: dict[str, Any] = {"w4_fine_mode": "sub_buw", "w4_w_fine": 10.0}
W4A_CORE10_OVR: dict[str, Any] = {
    "w4_fine_mode": "sub_buw", "w4_w_fine": 10.0,
    "w4_swd_pen": 8.0, "w4_pwr_pen": 8.0, "w4_cyz_pen": 10.0,
}
W4A_CORE12_OVR: dict[str, Any] = {**W4A_CORE10_OVR, "w4_w_fine": 12.0}
W4A_BOC_OVR: dict[str, Any] = {
    "w4_def_mode": "boc", "w4_def_trig": "cons_weak",
    "w4_def_c_ma20": 0.35, "w4_def_w_ma20": 0.20, "w4_boc_hold": 5,
}
W4B1_OVR: dict[str, Any] = {
    "w4b_cr_th": 350.0, "w4b_w_cr": 3.5, "w4b_w_act": 3.0, "w4b_act_mode": "sg_us",
}
W5B_OVR: dict[str, Any] = {
    "w5b_mode": "fresh2_al", "w5b_dd60_th": -0.12, "w5b_dd20_th": -0.12,
    "w5b_r20_hi": -0.05, "w5b_abps_th": 12.0, "w5b_ov_cnt": 2,
}
W5C_OVR: dict[str, Any] = {"w5c_mode": "sg_t4", "w5c_sw_th": 0.12, "w5c_t4_fl": 2.0}


def make_spec(
    label: str, use_w1c3: bool = False, modules: list[str] | None = None, **overrides: Any,
) -> dict[str, Any]:
    cfg = {**BASE_L45_CFG, **(W1_C3_OVR if use_w1c3 else {}), **overrides}
    return {
        "label": label, "use_w1c3": use_w1c3,
        "modules": modules or [], "cfg": cfg, "exit": E0_EXIT,
    }


FROZEN_FINAL_SPECS: dict[str, dict[str, Any]] = {
    "BASE_L45": make_spec("L4.5 Baseline (M1 + A1c + ROT_AvoidDead)", False, []),
    "T1_W12": make_spec("T1: W1_C3 + W2C", True, ["W1", "W2C"], **W2C_OVR),
    "T2_W12_W4A": make_spec(
        "T2: W1_C3 + W2C + W4A_Core(w=10)", True, ["W1", "W2C", "W4A"], **W2C_OVR, **W4A_CORE10_OVR,
    ),
    "T3_W12_W4A_W4B1": make_spec(
        "T3: W1_C3 + W2C + W4A_Core(w=10) + W4B1_ActPM",
        True, ["W1", "W2C", "W4A", "W4B1"], **W2C_OVR, **W4A_CORE10_OVR, **W4B1_OVR,
    ),
    "T4_Lean_W2_W4A_W5BC": make_spec(
        "T4: Lean 4 (W2C + W4A_Core + W5B + W5C, No W1/W4B1)",
        False, ["W2C", "W4A", "W5B", "W5C"], **W2C_OVR, **W4A_CORE10_OVR, **W5B_OVR, **W5C_OVR,
    ),
    "T5_Core5_NoW4B1": make_spec(
        "T5: Core5 (W1_C3 + W2C + W4A_Core + W5B + W5C, No W4B1)",
        True, ["W1", "W2C", "W4A", "W5B", "W5C"], **W2C_OVR, **W4A_CORE10_OVR, **W5B_OVR, **W5C_OVR,
    ),
    "T6_Core6_W10": make_spec(
        "T6: Core6 (W1_C3 + W2C + W4A_Core10 + W4B1 + W5B + W5C)",
        True, ["W1", "W2C", "W4A", "W4B1", "W5B", "W5C"],
        **W2C_OVR, **W4A_CORE10_OVR, **W4B1_OVR, **W5B_OVR, **W5C_OVR,
    ),
    "T7_Core6_W12": make_spec(
        "T7: Core6 Wide12 (W1_C3 + W2C + W4A_Core12 + W4B1 + W5B + W5C)",
        True, ["W1", "W2C", "W4A12", "W4B1", "W5B", "W5C"],
        **W2C_OVR, **W4A_CORE12_OVR, **W4B1_OVR, **W5B_OVR, **W5C_OVR,
    ),
    "T8_Core6_W10_BOC": make_spec(
        "T8: Core6(w=10) + BOC(601988>MA20) Defense Switch",
        True, ["W1", "W2C", "W4A", "W4B1", "W5B", "W5C", "BOC"],
        **W2C_OVR, **W4A_CORE10_OVR, **W4B1_OVR, **W5B_OVR, **W5C_OVR, **W4A_BOC_OVR,
    ),
    "T9_Minimal_3": make_spec(
        "T9: Minimal 3 (W2C + W4A_SpreadOnly + W5B)",
        False, ["W2C", "W4A_Spread", "W5B"], **W2C_OVR, **W4A_SPREAD_OVR, **W5B_OVR,
    ),
    "T10_Lean4_Spread": make_spec(
        "T10: Lean 4 Spread (W2C + W4A_SpreadOnly + W5B + W5C)",
        False, ["W2C", "W4A_Spread", "W5B", "W5C"], **W2C_OVR, **W4A_SPREAD_OVR, **W5B_OVR, **W5C_OVR,
    ),
    "T11_Core6_W12_BOC": make_spec(
        "T11: Core6(w=12) + BOC(601988>MA20) Defense Switch",
        True, ["W1", "W2C", "W4A12", "W4B1", "W5B", "W5C", "BOC"],
        **W2C_OVR, **W4A_CORE12_OVR, **W4B1_OVR, **W5B_OVR, **W5C_OVR, **W4A_BOC_OVR,
    ),
}


def apply_final_scheme(
    ctx: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None,
    hd_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Compose frozen W1 + W2C + W4A + W4B1 + W5B + W5C cleanly without VAULT re-tuning."""
    b, w2, w4a, w45 = ctx["b"], ctx["w2"], ctx["w4a"], ctx["w45"]
    cfg = sp["cfg"]

    sc_0 = (b["sc0"] if sc_in is None else sc_in).astype(np.float64, copy=True)
    br_0 = (b["br0"] if br_in is None else br_in).copy()
    rc_0 = (b["rc0"] if rc_in is None else rc_in).copy()
    tr_0 = (b["tr0"] if tr_in is None else tr_in).copy()
    hd_0 = (b["hd0"] if hd_in is None else hd_in).copy()

    # 1. Wave 5C: Near-miss SG t4 blink floor (before W1/W2/W4A/W4B1 so rescued leaders get full ranking)
    if str(cfg.get("w5c_mode", "none")) == "sg_t4":
        sw_th = float(cfg.get("w5c_sw_th", 0.12))
        t4_fl = float(cfg.get("w5c_t4_fl", 2.0))
        t4_pwl = pwl(w45["t4"], [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0])
        m_t4 = (
            (br_0 == "SG") & (sc_0 >= 88.0) & (sc_0 < 95.0) & (rc_0 >= 3)
            & (w45["sw_r20"] >= sw_th) & (w45["t4"] < 40.0)
        )
        adj_t4 = np.where(m_t4, np.maximum(0.0, t4_fl - t4_pwl), 0.0)
        cross = (sc_0 < 92.0) & (sc_0 + adj_t4 >= 92.0)
        sc_0 = np.where(sc_0 > -1e8, sc_0 + adj_t4 + np.where(cross, 6.0, 0.0), -1e9)

    # 2. L4.5 Base + Wave 1 (W1_C3) + Wave 2 (W2C)
    sc, tier, top_k, br, _ = apply_w2_scheme(b, w2, sp, sc_0, br_0, rc_0, tr_0)
    hd = hd_0

    # 3. Wave 4A + Wave 4B1 additive soft adjustments strictly inside >=95 pool (clamped >= 95.01)
    elig = sc >= 95.0
    is_np = br != "POL"
    reg_d = w2["reg_dual"][w4a["ti"]]
    adj = np.zeros(len(sc), dtype=np.float64)

    f_mode = str(cfg.get("w4_fine_mode", "none"))
    w_fine = float(cfg.get("w4_w_fine", 0.0))
    if f_mode != "none" and w_fine > 0.0:
        rk_arr = w4a["fine_sub_sw3"] if f_mode == "sub_sw3" else w4a["fine_sub_buw"]
        adj_f = np.where(is_np, w_fine * (rk_arr - 0.5) * 2.0, 0.0)
        adj += np.where(w4a["b2_bad"], np.minimum(adj_f, 0.0), adj_f)

    swd_pen = float(cfg.get("w4_swd_pen", 0.0))
    if swd_pen > 0.0:
        adj -= np.where(w4a["is_sw_dev"] & reg_d, swd_pen, 0.0)

    pwr_pen = float(cfg.get("w4_pwr_pen", 0.0))
    if pwr_pen > 0.0:
        adj -= np.where(w4a["is_big_pwr"], pwr_pen, 0.0)

    cyz_pen = float(cfg.get("w4_cyz_pen", 0.0))
    if cyz_pen > 0.0:
        cons_yz = w4a["is_cons_nr"] & ((w2["fc"] < 20.0) | w4a["is_zt"])
        adj -= np.where(cons_yz, cyz_pen, 0.0)

    w_cr = float(cfg.get("w4b_w_cr", 0.0))
    if w_cr > 0.0:
        cr_th = float(cfg.get("w4b_cr_th", 350.0))
        cr_pen = np.clip((w45["full_fc"] - cr_th) / 200.0, 0.0, 1.0)
        adj -= w_cr * cr_pen * (br != "PB") * (w45["pm1_nh"] == 0)

    w_act = float(cfg.get("w4b_w_act", 0.0))
    if w_act > 0.0:
        adj += w_act * w45["act_sizable"] * np.isin(br, ["SG", "US"])

    if adj.any():
        sc = np.where(elig, np.maximum(sc + adj, 95.01), sc)

    # 4. Wave 5B: US Hardware Rebound -> A-share Overseas Chain (empty conventional queue only)
    if str(cfg.get("w5b_mode", "none")) == "fresh2_al":
        T = int(w45["T"])
        ti = w45["ti"]
        ux = w45["us_sc"]
        dd60_th = float(cfg.get("w5b_dd60_th", -0.12))
        us_f1 = (
            ((ux["nv_dd60_p"] <= dd60_th) & (ux["nv_r1"] >= -0.01) & (((ux["nv_r3"] >= 0.07) & (ux["nv_r5"] >= 0.04)) | (ux["nv_r1"] >= 0.07)))
            | ((ux["sx_dd60_p"] <= dd60_th) & (ux["sx_r1"] >= -0.01) & (((ux["sx_r3"] >= 0.06) & (ux["sx_r5"] >= 0.03)) | (ux["sx_r1"] >= 0.06)))
        )
        us_ok = (pd.Series(us_f1.astype(int)).rolling(2, min_periods=1).max().to_numpy() > 0) & (ux["nv_r1"] >= -0.015) & (ux["sx_r1"] >= -0.015)

        has_day = np.zeros(T, dtype=bool)
        m95 = sc >= 95.0
        if m95.any():
            has_day[ti[m95]] = True

        tox_ok = (~w45["has_fatal"]) & (~w45["has_hard_p"]) & ((~w45["tox_raw"]) | (w45["has_alert"] & (~w45["has_red"])))
        m_5b = (
            (sc < 95.0) & w45["clean_base"] & tox_ok & w45["is_overseas"] & us_ok[ti]
            & (w45["dd20"] <= float(cfg.get("w5b_dd20_th", -0.12)))
            & (w45["r20"] <= float(cfg.get("w5b_r20_hi", -0.05)))
            & (w45["ret"] >= 0.04) & (w45["abps"] >= float(cfg.get("w5b_abps_th", 12.0)))
            & (w45["avm20"] >= 0.90) & (w45["ov_day_cnt"] >= int(cfg.get("w5b_ov_cnt", 2)))
            & (w45["pm1_cnt"] >= 1) & (~has_day[ti])
        )
        sc_5b = (
            90.0 + pwl(-w45["dd20"], [0.12, 0.22, 0.35], [0.0, 5.0, 9.0])
            + pwl(w45["ret"], [0.04, 0.08, 0.15], [0.0, 4.0, 8.0])
            + pwl(w45["abps"], [10.0, 25.0, 60.0], [0.0, 4.0, 7.0])
            + pwl(w45["pm1_cnt"], [1.0, 4.0, 10.0], [0.0, 3.0, 6.0])
        )
        sc = np.where(m_5b, np.maximum(sc_5b, 95.01), sc)
        tier = np.where(m_5b, np.int32(0), tier)
        br = np.where(m_5b, "US", br)
        hd = np.where(m_5b, np.int16(10), hd)

    return sc, tier, top_k, br, hd


def run_final_sim(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]], sp: dict[str, Any],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    exclude_924: bool = True, min_gap: float = -2.0, max_gap: float = 4.5,
) -> dict[str, Any]:
    return run_w4a_sim(ctx["b"], ctx["w4a"], qd, sp, start_date, end_date, rt_bps, thr, exclude_924, min_gap, max_gap)


ALL_PERTURB_KEYS = (
    "harv_pk", "harv_dd",
    "m1_t4", "m1_sw", "m1_mk_t4", "m1_mk_t2", "a1_top_rk", "w_op", "w_zt", "w_t4",
    "rot_amp_min", "rot_beta_min",
    "b2_w_trad", "b2_w_bio", "b5_w_dead", "b5_rt_th",
    "w2c_w_lag", "w2c_w_bon",
    "w4_w_fine", "w4_swd_pen", "w4_pwr_pen", "w4_cyz_pen", "w4_def_c_ma20", "w4_def_w_ma20",
    "w4b_cr_th", "w4b_w_cr", "w4b_w_act",
    "w5b_dd60_th", "w5b_dd20_th", "w5b_abps_th", "w5c_sw_th", "w5c_t4_fl",
)


def sample_mc_world(rng: np.random.Generator, all_dates: np.ndarray) -> dict[str, Any]:
    """Sample one common random world (10% date drop + shared +-10% multipliers) for paired MC100."""
    mc_w = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
    dt = float(rng.uniform(-2.0, 2.0))
    g_sc = float(rng.uniform(0.9, 1.1))
    keep_d = set(rng.choice(all_dates, size=int(len(all_dates) * 0.90), replace=False).tolist())
    param_mults = {k: float(rng.uniform(0.9, 1.1)) for k in ALL_PERTURB_KEYS}
    return {"mc_w": mc_w, "dt": dt, "g_sc": g_sc, "keep_d": keep_d, "param_mults": param_mults}


def perturb_final_spec(sp: dict[str, Any], world: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply shared world +-10% multipliers to active spec thresholds/weights & exit rules."""
    mults = world["param_mults"]
    cfg = dict(sp["cfg"])
    ex = dict(sp["exit"])
    ex["harv_pk"] = float(ex.get("harv_pk", 0.20)) * mults["harv_pk"]
    ex["harv_dd"] = float(ex.get("harv_dd", 0.09)) * mults["harv_dd"]
    for k in ALL_PERTURB_KEYS[2:]:
        if k in cfg:
            cfg[k] = float(cfg[k]) * mults[k]
    return {"label": sp["label"], "use_w1c3": sp.get("use_w1c3", False), "modules": sp.get("modules", []), "cfg": cfg, "exit": ex}, ex
