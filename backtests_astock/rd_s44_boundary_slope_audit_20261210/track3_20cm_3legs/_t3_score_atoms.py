#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_score_atoms.py — Bit-for-bit atomic decomposition of live L4, L2, L1 scores."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

import _t3_common as tc  # noqa: E402
import fast_20cm_ranglu_today as f20  # noqa: E402

pwl = tc.pwl


def atomize_l4_row(r: Any, qf: dict[str, Any], ctx: dict[str, Any], b2_chk: bool = True) -> dict[str, Any]:
    p = f20.PARAMS_L4_V11
    c6 = str(r.c6)
    op = float(qf["open_ret"])
    r3 = float(ctx["ret3_map"].get(c6, 0.0))
    dist3 = 0.30 - (r3 - float(ctx["idx_r3_sz399107"]))
    rfm = float(r.real_free_mcap_yi) if pd.notna(r.real_free_mcap_yi) else 999.0
    zt60 = float(r.zt_cnt_60d or 0.0)
    sr = float(r.seal_ratio or 0.0)
    inst = float(r.lhb_inst_net_yi or 0.0)
    m10 = float(ctx["prev_mkt10_zt"])
    yz20 = float(ctx["mkt20_yz0925"])
    f1 = -10.0 if op < -0.080 else (4.0 if -0.070 <= op <= -0.030 else 0.0)
    f2 = 4.0 if rfm <= 20.0 else 0.0
    f3 = 4.0 if dist3 >= 0.10 else 0.0
    f4 = 5.0 if zt60 >= 2.0 else 0.0
    f5 = -5.0 if sr >= 0.10 else 0.0
    f6 = 5.0 if inst > 0.0 else 0.0
    f7 = 7.0 if m10 > 70.0 else (4.0 if m10 > 55.0 else 0.0)
    f8 = -5.0 if yz20 >= 1.0 else 0.0
    f9 = -8.0 if ctx["is_monday"] else 0.0
    v11_sc = 70.0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9
    base_sc = 70.0 + (v11_sc - p["thr_v11_dev"]) / p["sd_v11_dev"] * 10.0
    plate = str(r.kpl_plate or "")
    ps = (ctx.get("plate_stats") or {}).get(plate) or {}
    tm = (ctx.get("thm_map") or {}).get(plate) or {}
    act5, mon5 = float(ps.get("kpl_active_5d") or 0.0), float(tm.get("zsxq_mon_5d") or 0.0)
    p1_d = p["p1_mult"] * f20._calc_p1_short_delta(plate, ctx, p["w_p1_short"])
    b1_250 = int((ctx.get("l4_b1_map") or {}).get(c6, 0))
    b1_pen = min(float(p["b1_cap"]), float(p["w_b1_soft"]) * float(b1_250))
    sc_uni = round(base_sc + p1_d - b1_pen, 4)
    clean_nm = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", str(r.name or "").strip().replace(" ", ""))
    full_fc = float((ctx.get("l4_full_fc_map") or {}).get(c6, 0.0))
    b2_veto = bool(f20.RE_TRAD.search(clean_nm)) or (bool(f20.RE_BIO.search(clean_nm)) and full_fc < 15.0)
    return {
        "score_uni": sc_uni, "v11_sc": v11_sc, "base_sc": base_sc, "p1_d": p1_d,
        "b1_250": b1_250, "b1_pen": b1_pen, "b2_veto": b2_veto,
        "f_op": f1, "f_rfm": f2, "f_dist3": f3, "f_zt60": f4, "f_sr": f5,
        "f_inst": f6, "f_m10": f7, "f_yz20": f8, "f_mon": f9,
        "rfm": rfm, "dist3": dist3, "zt60": zt60, "sr": sr, "inst": inst,
        "m10": m10, "yz20": yz20, "is_monday": bool(ctx["is_monday"]),
        "act5": act5, "mon5": mon5,
    }


def atomize_l2_row(r: Any, qf: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    p = f20.PARAMS_L2_INST
    c6, plate = str(r.c6), str(r.kpl_plate or "")
    op = float(qf["open_ret"])
    inst = float(r.lhb_inst_net_yi or 0.0) if pd.notna(r.lhb_inst_net_yi) else 0.0
    tm = (ctx.get("thm_map") or {}).get(plate) or {}
    zt60, m_pct = float(r.zt_cnt_60d or 0.0), float(r.mcap_pct_20cm or 0.5)
    w250 = float(ctx["wave250_map"].get(c6, 0.0))
    p_zt_cnt = float(ctx["plate_zt_cnt"].get(plate, 0))
    amt_rk = int(ctx["plate_rk_map"].get((plate, c6), 99))
    zr60 = float(ctx["stk_sol60"].get(c6, 0.0))
    k_mon = float(tm.get("kpl_ind_money_confirm_5d") or 0.0)
    k_spb = bool(tm.get("kpl_spiral_break_flag") or False)
    k_msg = float(tm.get("kpl_msg_20d_sum") or 0.0)
    sc_b = (p["w_kpl_money"] * float(pwl(k_mon, [-0.025, 0.0, 0.015], [-1.0, -0.1, 0.85])) - (2.0 if k_spb else 0.0)) if tm else 0.0
    if k_msg <= 1.0 and op > 0.01:
        sc_b -= p["w_kpl_air"]
    sc_c_micro = -p["w_micro_pen"] * float(pwl(m_pct, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0]))
    sc_c_op = float(pwl(op, [-0.06, p["op_mid"], 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5]))
    rk_wt = 1.0 if amt_rk == 1 else (0.4 if amt_rk == 2 else 0.0)
    sc_d_old = p["w_old_lead"] * (0.6 * float(pwl(zt60, [0.0, 1.0, 3.0], [0.0, 0.4, 1.0])) + 0.4 * float(pwl(w250, [0.15, 0.45, 1.00], [0.0, 0.5, 1.0])))
    sc_d_core = p["w_core_drag"] * float(pwl(p_zt_cnt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0])) * rk_wt
    sc_d_inst = p["w_inst_lhb"] * float(pwl(inst, [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0]))
    sc_d_zsxq = p["w_zsxq_fund"] * float(pwl(zr60, [0.0, 3.0, 10.0], [0.0, 0.5, 1.0])) * float(pwl(m_pct, [0.0, 0.25, 0.60, 0.90], [0.0, 0.5, 1.0, 1.1]))
    score_l2 = sc_b + sc_c_micro + sc_c_op + sc_d_old + sc_d_core + sc_d_inst + sc_d_zsxq
    base_sc = 70.0 + (score_l2 - p["thr_l2_dev"]) / p["sd_l2_dev"] * 10.0 + p["l2_shift"]
    d_p1 = f20._calc_p1_short_delta(plate, ctx, p["w_p1_short"])
    cb = (ctx.get("cb_10_by_plate") or {}).get(plate) or {}
    d_p2 = p["w_p2_10to20"] * (0.7 * float(pwl(float(cb.get("t1_10cm_2plus_cnt") or 0.0), [0.0, 1.0, 3.0, 6.0], [-0.6, 0.6, 1.0, 1.2])) + 0.3 * float(pwl(float(cb.get("t1_10cm_seal_mean") or 0.0), [0.0, 0.15, 0.40], [-0.2, 0.5, 1.0])))
    pm4, f4 = float(ctx["pm_ge1_map"].get(c6, 0)), float(ctx["q_ge2_map"].get(c6, 0))
    d_p3a = p["w_p3a_fund4y"] * (0.7 * float(pwl(pm4, [0.0, 1.0, 2.0, 5.0, 10.0], [-0.8, -0.3, 0.8, 1.2, 1.4])) + 0.3 * float(pwl(f4, [0.0, 2.0, 6.0, 12.0], [-1.2, 0.0, 0.5, 0.8]))) * float(pwl(zr60, [0.0, 3.0, 10.0], [0.4, 0.9, 1.2])) * (0.6 + 0.6 * m_pct)
    l2_sl = ctx.get("l2_seesaw_lead") or {}
    d_quad1 = p["w_quad1_bonus"] if bool(l2_sl.get("quad1")) else 0.0
    sec_lead_cnt = (l2_sl.get("sw2_leaders") or {}).get((l2_sl.get("sw2_map") or {}).get(c6, ""), -1) if l2_sl.get("ok") else -1
    d_nolead = -p["w_nolead_pen"] if (sec_lead_cnt == 0) else 0.0
    sc_pre_c2 = round(base_sc + d_p1 + d_p2 + d_p3a + d_quad1 + d_nolead, 4)
    return {
        "score_pre_c2": sc_pre_c2, "score_l2": score_l2, "base_sc": base_sc,
        "sc_b": sc_b, "sc_c_micro": sc_c_micro, "sc_c_op": sc_c_op,
        "sc_d_old": sc_d_old, "sc_d_core": sc_d_core, "sc_d_inst": sc_d_inst, "sc_d_zsxq": sc_d_zsxq,
        "d_p1": d_p1, "d_p2": d_p2, "d_p3a": d_p3a, "d_quad1": d_quad1, "d_nolead": d_nolead,
        "amt_rk": amt_rk, "rk_wt": rk_wt, "p_zt_cnt": p_zt_cnt, "zt60": zt60, "w250": w250,
        "inst": inst, "zr60": zr60, "m_pct": m_pct, "pm4": pm4, "f4": f4, "sec_lead_cnt": sec_lead_cnt,
        "k_mon": k_mon, "k_spb": k_spb, "k_msg": k_msg,
    }


def atomize_l1_row(r: Any, qf: dict[str, Any], ctx: dict[str, Any], elig_a: bool, elig_b: bool) -> dict[str, Any]:
    p = f20.PARAMS_L1_LOWOPEN
    c6, plate = str(r.c6), str(r.kpl_plate or "")
    op = float(qf["open_ret"])
    mkt_amt = float(ctx["prev_mkt_amt_yi"])
    yz20 = float(ctx["mkt20_yz0925"])
    demine = float(pwl(yz20, [0.0, 0.5, 1.5], [0.0, -2.0, -16.0]))
    cb = (ctx.get("cb_10_by_plate") or {}).get(plate) or {}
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
    b_d10st = float(pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [-4.0, 1.0, 3.0, 4.0]))
    b_d10op = 3.0 if d10_yz >= 1.0 else float(pwl(d10_op, [-0.04, 0.0, 0.03, 0.07], [-6.0, 0.0, 2.0, 3.0]))
    b_pcnt = float(pwl(p_str, [0.0, 2.0, 4.0, 9.0, 16.0], [-6.0, 0.0, 3.0, 1.0, -1.0]))
    b_pr1 = float(pwl(pr1, [0.03, 0.06, 0.09, 0.14, 0.19], [-10.0, 0.0, 4.0, 2.0, -1.0]))
    b_op = float(pwl(op, [-0.05, -0.02, 0.01, 0.045, 0.07, 0.09], [-6.0, 0.0, 3.0, 4.0, 0.0, -14.0]))
    b_amt = float(pwl(amt20_bps, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, -1.0, 3.0, 3.0, 0.0]))
    raw_b = 0.5 * demine + b_d10st + b_d10op + b_pcnt + b_pr1 + b_op + b_amt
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
    tm = (ctx.get("thm_map") or {}).get(plate) or {}
    mon5 = float(tm.get("kpl_ind_money_confirm_5d") or 0.0) if tm else 0.0
    spb = bool(tm.get("kpl_spiral_break_flag") or False) if tm else False
    k_mon_pts = float(pwl(mon5, [-0.03, -0.005, 0.0, 0.008, 0.025], [-5.0, -1.5, 0.0, 3.5, 6.0])) if tm else 0.0
    k_spb_pts = (-4.0 if spb else 0.0) if tm else 0.0
    score_l1 += k_mon_pts + k_spb_pts
    base_sc = 70.0 + (score_l1 - p["thr_l1_dev"]) / p["sd_l1_dev"] * 10.0
    ps = (ctx.get("plate_stats") or {}).get(plate) or {}
    act5 = float(ps.get("kpl_active_5d") or 0.0)
    d_p1 = f20._calc_p1_short_delta(plate, ctx, p["w_p1_short"])
    d_p2_siph = -p["w_p2_yizi_siph"] * float(pwl(yz09, [0.0, 1.0, 3.0], [0.0, 0.6, 1.2]))
    sc_uni = round(base_sc + d_p1 + d_p2_siph, 4)
    return {
        "score_uni": sc_uni, "score_l1": score_l1, "base_sc": base_sc,
        "elig_a": elig_a, "elig_b": elig_b, "sc_a": sc_a, "raw_b": raw_b, "b_contrib": b_contrib,
        "a_op": a_op, "a_sr": a_sr, "a_zt60": a_zt60, "a_yz20": a_yz20,
        "b_d10st": b_d10st, "b_d10op": b_d10op, "b_pcnt": b_pcnt, "b_pr1": b_pr1, "b_op": b_op, "b_amt": b_amt,
        "k_mon_pts": k_mon_pts, "k_spb_pts": k_spb_pts, "d_p1": d_p1, "d_p2_siph": d_p2_siph,
        "sr": sr, "zt60": zt60, "yz20": yz20, "pr1": pr1, "amt20_bps": amt20_bps,
        "d10_st": d10_st, "d10_op": d10_op, "d10_yz": d10_yz, "p_str": p_str,
        "act5": act5, "mon5": mon5, "spb": spb, "yz09": yz09,
    }
