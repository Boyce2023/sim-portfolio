#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l47_variants.py — Pre-registered M1..M7 specs, causal scorer, queue modifiers & simulator."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from pol_t2_common import (
    E0_EXIT, _eval_exit_l43, _compute_mae, apply_pol_fix_scheme,
    build_l45_queue, calc_fee_rates, pwl,
)


def build_l47_specs() -> dict[str, dict[str, Any]]:
    """Return 39 pre-registered variants across M1..M7 on frozen L4.6.1 (T10_Lean4_Spread_PF7b)."""
    return {
        "BASE_L461": {"grp": "BASE", "label": "Frozen L4.6.1 (T10_Lean4_Spread + PF7b)"},
        # M1: Weak policy day unlock ROT / non-POL light-chip youzi
        "M1a_ROT95_Prio": {"grp": "M1", "label": "M1a: WeakPolDay unlock ROT>=95 tier=4 priority", "m1_mode": "rot_prio", "rot_thr": 95.0, "light_sort": False},
        "M1a_ROT92_LightSort": {"grp": "M1", "label": "M1a: WeakPolDay unlock ROT>=92 tier=4 light-turn sort", "m1_mode": "rot_prio", "rot_thr": 92.0, "light_sort": True},
        "M1a_ROT90_LightSort": {"grp": "M1", "label": "M1a: WeakPolDay unlock ROT>=90 tier=4 light-turn sort", "m1_mode": "rot_prio", "rot_thr": 90.0, "light_sort": True},
        "M1a_ROT92_FillEmpty": {"grp": "M1", "label": "M1a: WeakPolDay unlock ROT>=92 only if queue empty", "m1_mode": "rot_empty", "rot_thr": 92.0, "light_sort": True},
        "M1b_Youzi92_Prio": {"grp": "M1", "label": "M1b: WeakPolDay non-POL light-chip(<=150y,rt>=2.5)>=92 tier=4", "m1_mode": "youzi_prio", "rot_thr": 92.0, "fmv_max": 150.0, "rt_min": 2.5},
        "M1b_Youzi92_Comp": {"grp": "M1", "label": "M1b: WeakPolDay non-POL light-chip(<=150y,rt>=2.5)>=92 tier=3", "m1_mode": "youzi_comp", "rot_thr": 92.0, "fmv_max": 150.0, "rt_min": 2.5},
        # M2: Static merge of single-stock isolated themes in W4A_Spread
        "M2a_Fix17_Static": {"grp": "M2", "label": "M2a: Merge 17 override/knowledge cnt==1 themes & recompute W4A", "m2_mode": "m2_17"},
        "M2b_Fix26_AllSingle": {"grp": "M2", "label": "M2b: Merge all 26 cnt==1 effective themes & recompute W4A", "m2_mode": "m2_26"},
        # M3: Market downturn cash + narrow consumer ban
        "M3a_TH50_20_R2": {"grp": "M3", "label": "M3a: ~Counter & th50_ma20<0.20 & mkt_med_r20<-2% -> Cash", "m3a_mode": "th50", "ma_th": 0.20, "r20_th": -0.02},
        "M3a_Mkt_20_R2": {"grp": "M3", "label": "M3a: ~Counter & mkt_ma20<0.20 & mkt_med_r20<-2% -> Cash", "m3a_mode": "mkt", "ma_th": 0.20, "r20_th": -0.02},
        "M3a_TH50_25_R3": {"grp": "M3", "label": "M3a: ~Counter & th50_ma20<0.25 & mkt_med_r20<-3% -> Cash", "m3a_mode": "th50", "ma_th": 0.25, "r20_th": -0.03},
        "M3b_Cons_StrictBan": {"grp": "M3", "label": "M3b: Full-period ban on narrow consumer (6 SW1 + CONS_NARROW)", "m3b_mode": "strict_sw1"},
        "M3b_Cons_WeakBan": {"grp": "M3", "label": "M3b: Weak-market ban (th50_ma20<0.35) on narrow consumer", "m3b_mode": "weak_sw1", "cons_ma_th": 0.35},
        "M3c_TH50_20_Plus_Cons": {"grp": "M3", "label": "M3c: M3a(th50<0.20,r20<-2%) + M3b(Strict Consumer Ban)", "m3a_mode": "th50", "ma_th": 0.20, "r20_th": -0.02, "m3b_mode": "strict_sw1"},
        "M3c_Mkt_20_Plus_Cons": {"grp": "M3", "label": "M3c: M3a(mkt<0.20,r20<-2%) + M3b(Strict Consumer Ban)", "m3a_mode": "mkt", "ma_th": 0.20, "r20_th": -0.02, "m3b_mode": "strict_sw1"},
        # M4: US/Korea overnight peak warning (PIT <= ent_date - 1d)
        "M4a_BanHiOv_EWY_8_2": {"grp": "M4", "label": "M4a: EWY dd60<=-8% & r5<-2% -> Ban high overseas", "m4_src": "ewy", "m4_act": "ban_hi", "dd_th": -0.08, "r5_th": -0.02},
        "M4a_BanHiOv_SOXX_5_0": {"grp": "M4", "label": "M4a: SOXX dd60<=-5% & r5<0% -> Ban high overseas", "m4_src": "soxx", "m4_act": "ban_hi", "dd_th": -0.05, "r5_th": 0.0},
        "M4a_BanHiOv_Any_8_2": {"grp": "M4", "label": "M4a: Any(EWY/SOXX/NVDA) dd60<=-8% & r5<-2% -> Ban high overseas", "m4_src": "any", "m4_act": "ban_hi", "dd_th": -0.08, "r5_th": -0.02},
        "M4a_BanAllOv_Any_10_2": {"grp": "M4", "label": "M4a: Any(EWY/SOXX/NVDA) dd60<=-10% & r5<-2% -> Ban ALL overseas", "m4_src": "any", "m4_act": "ban_all", "dd_th": -0.10, "r5_th": -0.02},
        "M4b_Pen15_Any_8_2": {"grp": "M4", "label": "M4b: Any(EWY/SOXX/NVDA) dd60<=-8% & r5<-2% -> -15pt high overseas", "m4_src": "any", "m4_act": "pen_hi", "dd_th": -0.08, "r5_th": -0.02, "m4_pen": 15.0},
        "M4b_Pen10_EwySoxx_5_0": {"grp": "M4", "label": "M4b: EWY|SOXX dd60<=-5% & r5<0% -> -10pt high overseas", "m4_src": "ewy_soxx", "m4_act": "pen_hi", "dd_th": -0.05, "r5_th": 0.0, "m4_pen": 10.0},
        "M4c_EarlyExit_Any_8_2": {"grp": "M4", "label": "M4c: Any(EWY/SOXX/NVDA) dd60<=-8% & r5<-2% -> Ban hi + Early exit held overseas", "m4_src": "any", "m4_act": "exit_hi", "dd_th": -0.08, "r5_th": -0.02},
        "M4c_EarlyExit_Any_10_2": {"grp": "M4", "label": "M4c: Any(EWY/SOXX/NVDA) dd60<=-10% & r5<-2% -> Ban hi + Early exit held overseas", "m4_src": "any", "m4_act": "exit_hi", "dd_th": -0.10, "r5_th": -0.02},
        # M5: Overseas weak -> Domestic substitution boost
        "M5_DomBoost_6": {"grp": "M5", "label": "M5: SOXX r20<0 & A-ov r20<0 -> Domestic chain +6pt (floor 95.01)", "m5_bon": 6.0, "m5_tier": False},
        "M5_DomBoost_8": {"grp": "M5", "label": "M5: SOXX r20<0 & A-ov r20<0 -> Domestic chain +8pt (floor 95.01)", "m5_bon": 8.0, "m5_tier": False},
        "M5_DomBoost_10": {"grp": "M5", "label": "M5: SOXX r20<0 & A-ov r20<0 -> Domestic chain +10pt (floor 95.01)", "m5_bon": 10.0, "m5_tier": False},
        "M5_DomBoost_8_Tier": {"grp": "M5", "label": "M5: SOXX r20<0 & A-ov r20<0 -> Domestic chain +8pt + tier>=3", "m5_bon": 8.0, "m5_tier": True},
        # M6: MCap floor for SG/US/PB & r60 deep slump filter
        "M6a_FMV_100": {"grp": "M6", "label": "M6a: Drop SG/US/PB with float_mv < 100y", "m6a_col": "fmv", "m6a_th": 100.0},
        "M6a_FMV_150": {"grp": "M6", "label": "M6a: Drop SG/US/PB with float_mv < 150y", "m6a_col": "fmv", "m6a_th": 150.0},
        "M6a_FMV_200": {"grp": "M6", "label": "M6a: Drop SG/US/PB with float_mv < 200y", "m6a_col": "fmv", "m6a_th": 200.0},
        "M6a_TMV_150": {"grp": "M6", "label": "M6a: Drop SG/US/PB with total_mv < 150y", "m6a_col": "tot_mv", "m6a_th": 150.0},
        "M6b_R60_Drop15": {"grp": "M6", "label": "M6b: Drop non-POL with r60 < -15%", "m6b_act": "drop", "m6b_th": -0.15},
        "M6b_R60_Drop20": {"grp": "M6", "label": "M6b: Drop non-POL with r60 < -20%", "m6b_act": "drop", "m6b_th": -0.20},
        "M6b_R60_Pen10_15": {"grp": "M6", "label": "M6b: Unclamped -10pt non-POL with r60 < -15%", "m6b_act": "pen", "m6b_th": -0.15, "m6b_pen": 10.0},
        "M6b_R60_Pen10_20": {"grp": "M6", "label": "M6b: Unclamped -10pt non-POL with r60 < -20%", "m6b_act": "pen", "m6b_th": -0.20, "m6b_pen": 10.0},
        # M7: Wave 3 SM_S3_Youzi directly on L4.6.1
        "M7_SM_S3_Youzi": {"grp": "M7", "label": "M7: Direct transplant Wave-3 SM_S3_Youzi (w_yz=3.0) on L4.6.1", "w_yz": 3.0},
        "M7_SM_S3_w225": {"grp": "M7", "label": "M7: Wave-3 SM_S3 sensitivity (w_yz=2.25)", "w_yz": 2.25},
        "M7_SM_S3_w375": {"grp": "M7", "label": "M7: Wave-3 SM_S3 sensitivity (w_yz=3.75)", "w_yz": 3.75},
    }


def _m4_warn_vec(f47: dict[str, Any], src: str, dd_th: float, r5_th: float) -> np.ndarray:
    ewy_w = (f47["ewy_dd60"] <= dd_th) & (f47["ewy_r5"] < r5_th)
    sox_w = (f47["soxx_dd60"] <= dd_th) & (f47["soxx_r5"] < r5_th)
    nvd_w = (f47["nvda_dd60"] <= dd_th) & (f47["nvda_r5"] < r5_th)
    if src == "ewy":
        return ewy_w
    if src == "soxx":
        return sox_w
    if src == "ewy_soxx":
        return ewy_w | sox_w
    return ewy_w | sox_w | nvd_w


def _m3a_cash_vec(ctx: dict[str, Any], pctx: dict[str, Any], f47: dict[str, Any], vcfg: dict[str, Any]) -> np.ndarray:
    m3a = str(vcfg.get("m3a_mode", "none"))
    if m3a == "none":
        return np.zeros(int(ctx["b"]["px"]["T"]), dtype=bool)
    th50 = ctx["w2"]["th50"]
    ew20_t = np.zeros(int(ctx["b"]["px"]["T"]), dtype=np.float64)
    ew20_t[ctx["w45"]["ti"]] = pctx["ew20_row"]
    non_counter = (~f47["gate_t"]) & (ew20_t > -0.12)
    ma_arr = th50["pct_ma20"] if m3a == "th50" else f47["mkt_pct_ma20"]
    return non_counter & (ma_arr < float(vcfg["ma_th"])) & (f47["mkt_med_r20"] < float(vcfg["r20_th"]))


def apply_l47_scheme(
    ctx: dict[str, Any], pctx: dict[str, Any], f47: dict[str, Any],
    sp_champ: dict[str, Any], pf7b_cfg: dict[str, Any], vcfg: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None, hd_in: np.ndarray | None = None,
    base_out: tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray] | None = None,
    thr_cur: float = 95.0,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Apply L4.6.1 base + single variant M1/M2/M3b/M4b/M5/M6/M7 cleanly."""
    b, w2, w4a, w45 = ctx["b"], ctx["w2"], ctx["w4a"], ctx["w45"]
    T = int(w45["T"])
    ti = w45["ti"]

    # M2 swaps fine_sub_buw in W4A_Spread cleanly before W5B
    m2_mode = str(vcfg.get("m2_mode", "none"))
    if m2_mode != "none":
        orig_fine = w4a["fine_sub_buw"]
        w4a["fine_sub_buw"] = f47["fine_m2_17"] if m2_mode == "m2_17" else f47["fine_m2_26"]
        try:
            sc, tier, top_k, br, hd = apply_pol_fix_scheme(ctx, pctx, sp_champ, pf7b_cfg, sc_in, br_in, rc_in, tr_in, hd_in)
        finally:
            w4a["fine_sub_buw"] = orig_fine
    elif base_out is not None:
        sc, tier, top_k, br, hd = (
            base_out[0].copy(), base_out[1].copy(), int(base_out[2]), base_out[3].copy(), base_out[4].copy()
        )
    else:
        sc, tier, top_k, br, hd = apply_pol_fix_scheme(ctx, pctx, sp_champ, pf7b_cfg, sc_in, br_in, rc_in, tr_in, hd_in)

    # M1: Weak policy day unlock ROT / non-POL light-chip youzi
    m1_mode = str(vcfg.get("m1_mode", "none"))
    if m1_mode != "none":
        wk_row = f47["weak_pol_day_t"][ti]
        fmv_s = np.where(np.isfinite(f47["fmv"]), f47["fmv"], 150.0)
        rt20 = f47["rt20"]
        rot_thr = float(vcfg.get("rot_thr", 95.0))
        rc = b["rc0"] if rc_in is None else rc_in
        res_b = np.where(rc >= 4, 9.0, np.where(rc == 3, 6.0, np.where(rc == 2, 3.0, 0.0)))
        sc_rv = b["feat"]["sc_rot_v10"]
        sc_rv_adj = np.where(sc_rv > -1e8, sc_rv + 0.8 * b["extras"]["rot_sp_clean"] - 2.0, -1e9)
        sc_rv_adj = np.where(sc_rv_adj >= 92.0, sc_rv_adj + res_b, sc_rv_adj)
        rot_sc = np.where(w2["reg_dual"][ti], sc_rv_adj, w2["sc_rot_noreg"])
        rot_sc = np.where(br == "ROT", np.maximum(sc, rot_sc), rot_sc)
        lt_sc = (thr_cur + 0.01) + 4.0 * np.clip((150.0 - fmv_s) / 125.0, 0.0, 1.0) + 4.0 * np.clip((rt20 - 1.5) / 6.0, 0.0, 1.0) + 0.5 * np.maximum(rot_sc - rot_thr, 0.0)

        if m1_mode in ("rot_prio", "rot_empty"):
            m_rot = wk_row & (rot_sc >= rot_thr)
            if m1_mode == "rot_empty":
                has_day = np.zeros(T, dtype=bool)
                m95 = sc >= thr_cur
                if m95.any():
                    has_day[ti[m95]] = True
                m_rot = m_rot & (~has_day[ti])
                tier = np.where(m_rot, np.int32(0), tier)
            else:
                tier = np.where(m_rot, np.int32(4), tier)
            new_sc = lt_sc if bool(vcfg.get("light_sort", False)) else np.maximum(rot_sc, thr_cur + 0.01)
            sc = np.where(m_rot, new_sc, sc)
            br = np.where(m_rot, "ROT", br)
            hd = np.where(m_rot, np.int16(8), hd)
        elif m1_mode in ("youzi_prio", "youzi_comp"):
            fmv_max = float(vcfg.get("fmv_max", 150.0))
            rt_min = float(vcfg.get("rt_min", 2.5))
            nonpol_sc = np.where(br != "POL", sc, -1e9)
            cand_sc = np.maximum(nonpol_sc, rot_sc)
            use_rot = rot_sc > nonpol_sc
            m_yz = wk_row & (cand_sc >= rot_thr) & (fmv_s <= fmv_max) & (rt20 >= rt_min)
            yz_sc = (thr_cur + 0.01) + 4.0 * np.clip((fmv_max - fmv_s) / max(fmv_max - 25.0, 1.0), 0.0, 1.0) + 4.0 * np.clip((rt20 - rt_min) / 6.0, 0.0, 1.0) + 0.5 * np.maximum(cand_sc - rot_thr, 0.0)
            sc = np.where(m_yz, yz_sc, sc)
            br = np.where(m_yz & use_rot, "ROT", br)
            hd = np.where(m_yz & use_rot, np.int16(8), hd)
            tier = np.where(m_yz, np.int32(4 if m1_mode == "youzi_prio" else 3), tier)

    # M3b: Narrow consumer ban
    m3b = str(vcfg.get("m3b_mode", "none"))
    if m3b == "strict_sw1":
        sc = np.where(f47["is_cons_sw1"], np.float64(-1e9), sc)
    elif m3b == "weak_sw1":
        wk_c = w2["th50"]["pct_ma20"][ti] < float(vcfg.get("cons_ma_th", 0.35))
        sc = np.where(f47["is_cons_sw1"] & wk_c, np.float64(-1e9), sc)

    # M4b: Penalty on high-position overseas when US/Korea overnight warning active
    if str(vcfg.get("m4_act", "none")) == "pen_hi":
        ent_ti = np.minimum(ti + 1, T - 1)
        warn_t = _m4_warn_vec(f47, str(vcfg["m4_src"]), float(vcfg["dd_th"]), float(vcfg["r5_th"]))
        hi_ov = w45["is_overseas"] & ((f47["r60"] >= 0.15) | (w45["dd20"] >= -0.08))
        pen = float(vcfg.get("m4_pen", 15.0))
        sc = np.where((sc > -1e8) & warn_t[ent_ti] & hi_ov, sc - pen, sc)

    # M5: Domestic substitution boost when SOXX r20 < 0 & A-share overseas EW r20 < 0
    m5_bon = float(vcfg.get("m5_bon", 0.0))
    if m5_bon > 0.0:
        m5_trig = (f47["soxx_r20"][ti] < 0.0) & (f47["ov_ew_r20"][ti] < 0.0)
        m_dom = (sc >= thr_cur) & f47["is_dom"] & m5_trig
        sc = np.where(m_dom, np.maximum(sc + m5_bon, thr_cur + 0.01), sc)
        if bool(vcfg.get("m5_tier", False)):
            tier = np.where(m_dom, np.maximum(tier, np.int32(3)), tier)

    # M6a: SG/US/PB MCap floor
    m6a_col = str(vcfg.get("m6a_col", "none"))
    if m6a_col != "none":
        mv_arr = f47["fmv"] if m6a_col == "fmv" else f47["tot_mv"]
        mv_th = float(vcfg["m6a_th"])
        is_inst_br = np.isin(br, ["SG", "US", "PB"])
        bad_mv = is_inst_br & ((~np.isfinite(mv_arr)) | (mv_arr < mv_th))
        sc = np.where(bad_mv, np.float64(-1e9), sc)

    # M6b: Non-POL r60 deep slump filter
    m6b_act = str(vcfg.get("m6b_act", "none"))
    if m6b_act != "none":
        bad_r60 = (br != "POL") & (f47["r60"] < float(vcfg["m6b_th"]))
        if m6b_act == "drop":
            sc = np.where(bad_r60, np.float64(-1e9), sc)
        elif m6b_act == "pen":
            sc = np.where((sc > -1e8) & bad_r60, sc - float(vcfg.get("m6b_pen", 10.0)), sc)

    # M7: Wave 3 SM_S3_Youzi directly on L4.6.1
    w_yz = float(vcfg.get("w_yz", 0.0))
    if w_yz > 0.0:
        w3 = f47["w3"]
        dead_giant = w3["dead_turn"] * np.clip((w3["fmv"] - 150.0) / 200.0, 0.0, 1.0)
        adj_s3 = w_yz * w3["w_s3"] * (1.0 * w3["youzi"] + 0.4 * w3["wash"] - 0.8 * dead_giant)
        sc = np.where(sc >= thr_cur, np.maximum(sc + adj_s3, thr_cur + 0.01), sc)

    return sc, tier, top_k, br, hd


def run_l47_sim(
    ctx: dict[str, Any], pctx: dict[str, Any], f47: dict[str, Any],
    qd: dict[int, list[dict[str, Any]]], vcfg: dict[str, Any],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    exclude_924: bool = True, min_gap_pct: float = -2.0, max_gap_pct: float = 4.5,
) -> dict[str, Any]:
    """Causal simulator supporting M3a cash gate, M4a entry veto, and M4c held-overseas early exit."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    cash_gate_t = _m3a_cash_vec(ctx, pctx, f47, vcfg)
    m4_act = str(vcfg.get("m4_act", "none"))
    m4_warn_t = _m4_warn_vec(f47, str(vcfg["m4_src"]), float(vcfg["dd_th"]), float(vcfg["r5_th"])) if m4_act in ("ban_hi", "ban_all", "exit_hi") else None
    ov_mask_n = f47["ov_mask_n"]

    # Map (sig_t, m) -> is_high_ov for exact M4a high-overseas veto
    ti_all = ctx["w45"]["ti"]
    jj_all = b["df"]["j"].to_numpy(np.int32)
    hi_ov_arr = ctx["w45"]["is_overseas"] & ((f47["r60"] >= 0.15) | (ctx["w45"]["dd20"] >= -0.08))
    hi_ov_map: dict[tuple[int, int], bool] = {}
    if m4_act in ("ban_hi", "exit_hi"):
        for idx in np.flatnonzero(hi_ov_arr):
            hi_ov_map[(int(ti_all[idx]), int(jj_all[idx]))] = True

    def _pick(t: int) -> dict[str, Any] | None:
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        st = t - 1
        if st >= i0 and cash_gate_t[st]:
            return None
        w_active = (m4_warn_t is not None) and bool(m4_warn_t[t])
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < float(thr):
                continue
            if exclude_924 and ("2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10"):
                continue
            if cand["gap_pct"] > max_gap_pct or cand["gap_pct"] < min_gap_pct:
                continue
            if w_active:
                m_c = int(cand["m"])
                if m4_act == "ban_all" and bool(ov_mask_n[m_c]):
                    continue
                if m4_act in ("ban_hi", "exit_hi") and hi_ov_map.get((int(cand["sig_t"]), m_c), False):
                    continue
            return cand
        return None

    cash, pos, last_exit_t = 1.0, None, -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else (pos["sh"] * pos["last_ac"]))

        # M4c early exit at 09:25 open on held overseas position when overnight warning triggers (t > ent_t)
        if pos is not None and (not pos["pending"]) and m4_act == "exit_hi" and (t > pos["ent_t"]):
            m_h = pos["m"]
            if bool(ov_mask_n[m_h]) and (m4_warn_t is not None) and bool(m4_warn_t[t]):
                pos["pending"] = True
                pos["reason"] = "M4C_USKR_EARLY_OPEN"

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                mae_l, mae_c = _compute_mae(px, pos["ent_t"], t, m, pos["px_in"])
                trades.append({
                    "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
                    "exit_date": str(dates[t]), "exit_hhmm": 925,
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]),
                    "res_cnt": int(pos["res_cnt"]), "pick_rank": int(pos["rank"]),
                    "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                })
                cash = proc; pos = None; last_exit_t = t

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            c = _pick(t)
            if c is not None:
                if c.get("tied_code6", False):
                    n_code6_ties += 1
                px_e = float(c["p_in"])
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
                }
                cash = 0.0

        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                trig, rsn = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, E0_EXIT)
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn
        else:
            end_eq = cash
        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(px, pos["ent_t"], i1, m, pos["px_in"])
        trades.append({
            "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[i1]), "exit_hhmm": 1500,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]),
            "res_cnt": int(pos["res_cnt"]), "pick_rank": int(pos["rank"]),
            "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1], "n_code6_ties": n_code6_ties,
    }


def perturb_l47_cfg(vcfg: dict[str, Any], mults: dict[str, float]) -> dict[str, Any]:
    """Perturb M1..M7 variant parameters +-10% in paired CRN MC50."""
    out = dict(vcfg)
    for k in (
        "fmv_max", "rt_min", "ma_th", "r20_th", "cons_ma_th",
        "dd_th", "m4_pen", "m5_bon", "m6a_th", "m6b_th", "m6b_pen", "w_yz",
    ):
        if k in out:
            out[k] = float(out[k]) * mults[k]
    if "rot_thr" in out:
        out["rot_thr"] = float(out["rot_thr"]) + (mults["rot_thr"] - 1.0) * 20.0  # +-2pt threshold jitter
    if "r5_th" in out:
        out["r5_th"] = float(out["r5_th"]) * mults["r5_th"] if float(out["r5_th"]) != 0.0 else (mults["r5_th"] - 1.0) * 0.05
    return out

