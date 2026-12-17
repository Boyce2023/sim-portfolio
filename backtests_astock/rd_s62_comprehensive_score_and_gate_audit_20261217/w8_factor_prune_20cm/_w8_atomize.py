#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_atomize.py — Exact S4.5/S6.0 atomic scoring for L4, L2, L1 across 5 years."""
from __future__ import annotations

import datetime
import re
from typing import Any

import numpy as np
import pandas as pd

from _w8_common import SD_L1, SD_L2, SD_L4, THR_L1, THR_L2, THR_L4, pwl
import fast_20cm_ranglu_today as f20  # noqa: E402


def calc_p1_delta(plate: str, plate_stats: dict, thm_map: dict, w_p1: float) -> float:
    ps = plate_stats.get(plate) or {}
    tm = thm_map.get(plate) or {}
    act5 = float(ps.get("kpl_active_5d") or 0.0)
    mon5 = float(tm.get("zsxq_mon_5d") or 0.0)
    sr = float(pwl(act5, [0.0, 1.0, 2.5, 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0]))
    sf = float(pwl(mon5, [-0.02, 0.0, 0.015], [-0.8, 0.0, 1.0]))
    return w_p1 * (0.65 * sr + 0.35 * sf)


def atomize_l4(r: Any, op: float, ctx: dict[str, Any]) -> dict[str, Any]:
    c6 = str(r.c6)
    r3 = float(ctx["ret3_map"].get(c6, 0.0))
    dist3 = 0.30 - (r3 - float(ctx["idx_r3"]))
    rfm = float(r.real_free_mcap_yi) if pd.notna(r.real_free_mcap_yi) else 999.0
    zt60 = float(r.zt_cnt_60d or 0.0)
    sr = float(r.seal_ratio or 0.0)
    inst = float(r.lhb_inst_net_yi or 0.0)
    m10 = float(ctx["prev_mkt10_zt"])
    yz20 = float(ctx["mkt20_yz0925"])

    f_op = -10.0 if op < -0.080 else (4.0 if -0.070 <= op <= -0.030 else 0.0)
    f_rfm = 4.0 if rfm <= 20.0 else 0.0
    f_dist3 = 4.0 if dist3 >= 0.10 else 0.0
    f_zt60 = 5.0 if zt60 >= 2.0 else 0.0
    f_sr_s45 = 0.0 if sr < 0.10 else float(pwl(sr, [0.10, 0.15], [-2.5, -5.0]))
    f_inst = 5.0 if inst > 0.0 else 0.0
    f_m10 = 7.0 if m10 > 70.0 else (4.0 if m10 > 55.0 else 0.0)
    f_yz20_s45 = -5.0 if yz20 >= 2.0 else (-3.0 if yz20 >= 1.0 else 0.0)
    f_mon = -8.0 if ctx["is_monday"] else 0.0

    v11_sc = 70.0 + f_op + f_rfm + f_dist3 + f_zt60 + f_sr_s45 + f_inst + f_m10 + f_yz20_s45 + f_mon
    base_sc = 70.0 + (v11_sc - THR_L4) / SD_L4 * 10.0
    p1_d = 0.5 * calc_p1_delta(str(r.kpl_plate or ""), ctx["plate_stats"], ctx["thm_map"], 2.2)
    b1_250 = int(ctx["l4_b1_map"].get(c6, 0))
    b1_pen = min(8.0, 4.0 * float(b1_250))
    sc_uni = round(base_sc + p1_d - b1_pen, 4)

    clean_nm = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", str(r.name or "").strip().replace(" ", ""))
    full_fc = float(ctx["l4_full_fc_map"].get(c6, 0.0))
    b2_trad = bool(f20.RE_TRAD.search(clean_nm))
    b2_bio = bool(f20.RE_BIO.search(clean_nm)) and (full_fc < 15.0)
    return {
        "score": sc_uni, "v11_sc": v11_sc, "base_sc": base_sc,
        "f_op": f_op, "f_rfm": f_rfm, "f_dist3": f_dist3, "f_zt60": f_zt60,
        "f_sr_s45": f_sr_s45, "f_inst": f_inst, "f_m10": f_m10, "f_yz20_s45": f_yz20_s45, "f_mon": f_mon,
        "p1_d": p1_d, "b1_250": b1_250, "b1_pen": b1_pen,
        "b2_trad": b2_trad, "b2_bio": b2_bio, "b2_veto": b2_trad or b2_bio,
        "rfm": rfm, "dist3": dist3, "zt60": zt60, "sr": sr, "inst": inst, "m10": m10, "yz20": yz20,
    }


def atomize_l2(r: Any, op: float, ctx: dict[str, Any]) -> dict[str, Any]:
    c6, plate = str(r.c6), str(r.kpl_plate or "")
    has_z = ctx["buy_date"] >= "2025-02-13"
    inst = float(r.lhb_inst_net_yi or 0.0) if pd.notna(r.lhb_inst_net_yi) else 0.0
    tm = ctx["thm_map"].get(plate) or {}
    zt60, m_pct = float(r.zt_cnt_60d or 0.0), float(r.mcap_pct_20cm or 0.5)
    w250 = float(ctx["wave250_map"].get(c6, 0.0))
    p_zt_cnt = float(ctx["plate_zt_cnt"].get(plate, 0))
    amt_rk = int(ctx["plate_rk_map"].get((plate, c6), 99))
    zr60 = float(ctx["stk_sol60"].get(c6, 0.0)) if has_z else 0.0

    k_mon = float(tm.get("kpl_ind_money_confirm_5d") or 0.0) if (has_z and tm) else 0.0
    k_spb = bool(tm.get("kpl_spiral_break_flag") or False) if (has_z and tm) else False
    k_msg = float(tm.get("kpl_msg_20d_sum") or 0.0) if (has_z and tm) else 0.0
    sc_b_kpl_mon = 5.0 * float(pwl(k_mon, [-0.025, 0.0, 0.015], [-1.0, -0.1, 0.85])) if (has_z and tm) else 0.0
    sc_b_kpl_spb = (-2.0 if k_spb else 0.0) if (has_z and tm) else 0.0
    sc_b_air = -2.0 if (has_z and k_msg <= 1.0 and op > 0.01) else 0.0
    sc_b = sc_b_kpl_mon + sc_b_kpl_spb + sc_b_air

    sc_c_micro = -3.5 * float(pwl(m_pct, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0]))
    sc_c_op = float(pwl(op, [-0.06, -0.02, 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5]))
    rk_wt = 1.0 if amt_rk == 1 else (0.6 if amt_rk == 2 else 0.3)
    sc_d_old = 2.5 * (0.6 * float(pwl(zt60, [0.0, 1.0, 3.0], [0.0, 0.4, 1.0])) + 0.4 * float(pwl(w250, [0.15, 0.45, 1.0], [0.0, 0.5, 1.0])))
    sc_d_core = 3.0 * float(pwl(p_zt_cnt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0])) * rk_wt
    sc_d_inst = 2.0 * float(pwl(inst, [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0]))
    sc_d_zsxq = 3.5 * float(pwl(zr60, [0.0, 3.0, 10.0], [0.0, 0.5, 1.0])) * float(pwl(m_pct, [0.0, 0.25, 0.60, 0.90], [0.0, 0.5, 1.0, 1.1])) if has_z else 0.0
    score_l2 = sc_b + sc_c_micro + sc_c_op + sc_d_old + sc_d_core + sc_d_inst + sc_d_zsxq
    base_sc = 70.0 + (score_l2 - THR_L2) / SD_L2 * 10.0 + 0.5

    d_p1 = calc_p1_delta(plate, ctx["plate_stats"], ctx["thm_map"], 2.2)
    cb = ctx["cb_10_by_plate"].get(plate) or {}
    d_p2 = 2.2 * (0.7 * float(pwl(float(cb.get("t1_10cm_2plus_cnt") or 0.0), [0.0, 1.0, 3.0, 6.0], [-0.6, 0.6, 1.0, 1.2])) + 0.3 * float(pwl(float(cb.get("t1_10cm_seal_mean") or 0.0), [0.0, 0.15, 0.40], [-0.2, 0.5, 1.0])))
    pm4, f4 = float(ctx["pm_ge1_map"].get(c6, 0)), float(ctx["q_ge2_map"].get(c6, 0))
    d_p3a = 2.5 * (0.7 * float(pwl(pm4, [0.0, 1.0, 2.0, 5.0, 10.0], [-0.8, -0.3, 0.8, 1.2, 1.4])) + 0.3 * float(pwl(f4, [0.0, 2.0, 6.0, 12.0], [-1.2, 0.0, 0.5, 0.8]))) * float(pwl(zr60, [0.0, 3.0, 10.0], [0.4, 0.9, 1.2])) * (0.6 + 0.6 * m_pct)
    d_quad1 = 6.0 if ctx["quad1"] else 0.0
    sec_lead = int(ctx["sec_lead_map"].get(c6, -1))
    d_nolead = -6.0 if (sec_lead == 0) else 0.0
    sc_pre_c2 = round(base_sc + d_p1 + d_p2 + d_p3a + d_quad1 + d_nolead, 4)

    att = ctx["l2_att_map"].get(c6) or {}
    f_same = float(att.get("fund_same_chg", 0.0))
    hn_chg = float(att.get("hn_chg_pct", 0.0))
    brok = int(att.get("brok_orgs90", 0))
    c2_elig = (hn_chg >= 10.0) or (brok >= 2)
    sc_out = round(max(70.01, sc_pre_c2 - 5.0), 4) if (sc_pre_c2 >= 70.0 and c2_elig) else sc_pre_c2
    c2_yield_pen = -5.0 if (sc_pre_c2 >= 70.0 and c2_elig) else 0.0
    zov = ctx["zsxq_overlay_map"].get(c6) or {}
    tb = 4.0 if (has_z and bool(zov.get("l2_tiebreak_hit"))) else 0.0
    return {
        "score": sc_out, "score_pre_c2": sc_pre_c2, "score_l2": score_l2, "base_sc": base_sc,
        "sc_b_kpl_mon": sc_b_kpl_mon, "sc_b_kpl_spb": sc_b_kpl_spb, "sc_b_air": sc_b_air,
        "sc_c_micro": sc_c_micro, "sc_c_op": sc_c_op,
        "sc_d_old": sc_d_old, "sc_d_core": sc_d_core, "sc_d_inst": sc_d_inst, "sc_d_zsxq": sc_d_zsxq,
        "d_p1": d_p1, "d_p2": d_p2, "d_p3a": d_p3a, "d_quad1": d_quad1, "d_nolead": d_nolead,
        "fund_same_chg": f_same, "hn_chg_pct": hn_chg, "brok_orgs90": brok,
        "l2_c2_yield_elig": c2_elig, "c2_yield_pen": c2_yield_pen, "l2_tiebreak_bonus": tb,
        "amt_rk": amt_rk, "rk_wt": rk_wt, "p_zt_cnt": p_zt_cnt, "zr60": zr60, "m_pct": m_pct, "pm4": pm4, "f4": f4,
    }


def atomize_l1(r: Any, op: float, ctx: dict[str, Any], elig_a: bool, elig_b: bool) -> dict[str, Any]:
    c6, plate = str(r.c6), str(r.kpl_plate or "")
    has_z = ctx["buy_date"] >= "2025-02-13"
    mkt_amt = float(ctx["prev_mkt_amt_yi"])
    yz20 = float(ctx["mkt20_yz0925"])
    demine = float(pwl(yz20, [0.0, 0.5, 1.5], [0.0, -2.0, -16.0]))
    cb = ctx["cb_10_by_plate"].get(plate) or {}
    d10_st = float(cb.get("d10_max_streak") or 0.0)
    d10_op = float(cb.get("d10_open_ret") or -1.0)
    d10_yz = float(cb.get("d10_yizi_open") or 0.0)
    p_str = float(cb.get("plate_0925_strong_cnt_ex") or 0.0)
    yz09 = float(cb.get("t0_0925_10cm_yizi_cnt") or 0.0)
    sr = float(r.seal_ratio or 0.5)
    zt60 = float(r.zt_cnt_60d or 0.0)
    pr1 = float(r.ret or 0.0)
    amt20 = max(0.05, float(ctx["amt20_map"].get(c6, float(r.amt_yi or 1.0))))
    amt20_bps = amt20 / mkt_amt * 10000.0

    b_demine = 0.5 * demine
    b_d10st = float(pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [-4.0, 1.0, 3.0, 4.0]))
    b_d10op = 3.0 if d10_yz >= 1.0 else float(pwl(d10_op, [-0.04, 0.0, 0.03, 0.07], [-6.0, 0.0, 2.0, 3.0]))
    b_pcnt = float(pwl(p_str, [0.0, 2.0, 4.0, 9.0, 16.0], [-6.0, 0.0, 3.0, 1.0, -1.0]))
    b_pr1 = float(pwl(pr1, [0.03, 0.06, 0.09, 0.14, 0.19], [-10.0, 0.0, 4.0, 2.0, -1.0]))
    b_op = float(pwl(op, [-0.05, -0.02, 0.01, 0.045, 0.07, 0.09], [-6.0, 0.0, 3.0, 4.0, 0.0, -14.0]))
    b_amt = float(pwl(amt20_bps, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, -1.0, 3.0, 3.0, 0.0]))
    raw_b = b_demine + b_d10st + b_d10op + b_pcnt + b_pr1 + b_op + b_amt

    a_op = float(pwl(op, [-0.10, -0.06, -0.04, -0.02, 0.0, 0.025, 0.05], [4.0, 9.0, 11.5, 8.5, 5.5, 1.5, -8.0]))
    a_sr = float(pwl(sr, [0.0, 0.05, 0.11, 0.22], [5.0, 4.0, 0.0, -6.0]))
    a_zt60 = float(pwl(zt60, [1.0, 2.0, 4.0], [-4.0, 4.0, 6.0]))
    a_yz20 = float(pwl(yz20, [0.0, 0.5, 1.5], [0.0, -1.5, -10.0]))
    sc_a = (a_op + a_sr + a_zt60 + a_yz20) if elig_a else -12.0
    b_contrib = float(pwl(raw_b, [8.0, 12.0, 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0]))
    if elig_a and elig_b:
        score_l1 = max(sc_a, sc_a + 0.35 * max(0.0, b_contrib))
    elif elig_b and (not elig_a):
        score_l1 = b_contrib
    else:
        score_l1 = sc_a

    tm = ctx["thm_map"].get(plate) or {}
    mon5 = float(tm.get("kpl_ind_money_confirm_5d") or 0.0) if (has_z and tm) else 0.0
    k_mon_pts = float(pwl(mon5, [-0.03, -0.005, 0.0, 0.008, 0.025], [-5.0, -1.5, 0.0, 3.5, 6.0])) if (has_z and tm) else 0.0
    score_l1 += k_mon_pts
    base_sc = 70.0 + (score_l1 - THR_L1) / SD_L1 * 10.0
    d_p1 = calc_p1_delta(plate, ctx["plate_stats"], ctx["thm_map"], 2.2)
    d_p2_siph = -1.2 * float(pwl(yz09, [0.0, 1.0, 3.0], [0.0, 0.6, 1.2]))
    sc_uni = round(base_sc + d_p1 + d_p2_siph, 4)
    return {
        "score": sc_uni, "score_l1": score_l1, "base_sc": base_sc,
        "elig_a": elig_a, "elig_b": elig_b, "sc_a": sc_a, "raw_b": raw_b, "b_contrib": b_contrib,
        "a_op": a_op, "a_sr": a_sr, "a_zt60": a_zt60, "a_yz20": a_yz20,
        "b_demine": b_demine, "b_d10st": b_d10st, "b_d10op": b_d10op, "b_pcnt": b_pcnt,
        "b_pr1": b_pr1, "b_op": b_op, "b_amt": b_amt,
        "k_mon_pts": k_mon_pts, "d_p1": d_p1, "d_p2_siph": d_p2_siph,
        "sr": sr, "zt60": zt60, "yz20": yz20, "pr1": pr1, "amt20_bps": amt20_bps, "yz09": yz09,
    }
