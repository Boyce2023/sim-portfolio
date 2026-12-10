#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_new_factors_and_merge.py — New factor replacements (real_turn, Boom, Wave2DT), clean simplification & 3to5 merge."""
from __future__ import annotations

import json
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

import _w2a_common as wc  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, load_daily_ashare  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402


def _eval_1to2_rt_boom_wave(d12: dict, s42: dict, p_trib: dict, tf30: dict, tf80: dict, base_tdf: pd.DataFrame) -> list[dict]:
    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    vt3_h, vt3_t = hf["f_v18_t3"].to_numpy(float), tf["f_v18_t3"].to_numpy(float)
    rows = []

    def _rec(tag: str, sh: np.ndarray, sph: np.ndarray, st: np.ndarray, spt: np.ndarray, mh_extra: np.ndarray | None = None, mt_extra: np.ndarray | None = None):
        # If extra mask blocks rows, subtract 9999 so all 4 tracks reject cleanly
        sh2 = np.where(mh_extra, sh, -9999.0) if mh_extra is not None else sh
        st2 = np.where(mt_extra, st, -9999.0) if mt_extra is not None else st
        ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30, tf80, sh2, sph, sh2 - vt3_h, st2, spt, st2 - vt3_t)
        rows.append(s1._flatten_ev("1to2", tag, ev, base_tdf))

    # 1. real_turn replacement plateau (note t1_real_turn is D1 real_turn, matching D1 to)
    rth = hf["t1_real_turn"].fillna(hf["to"]).to_numpy(float)
    rtt = tf["t1_real_turn"].fillna(tf["to"]).to_numpy(float)
    old_to_h, old_to_t = hf["f_sq_to"].to_numpy(float), tf["f_sq_to"].to_numpy(float)
    for lo_b, mid_b, hi_b in [(12, 24, 32), (15, 28, 36), (18, 30, 40), (20, 32, 42)]:
        new_h = np.where(rth <= lo_b, 15.0, np.where(rth <= mid_b, 8.0, np.where(rth > hi_b, -25.0, 0.0)))
        new_t = np.where(rtt <= lo_b, 15.0, np.where(rtt <= mid_b, 8.0, np.where(rtt > hi_b, -25.0, 0.0)))
        _rec(f"RT_Score_{lo_b}_{mid_b}_{hi_b}", sc_h0 - old_to_h + new_h, sp_h0, sc_t0 - old_to_t + new_t, sp_t0)
    # Also test capping rth <= 35 / 40 on top of RT score
    new_h15 = np.where(rth <= 15, 15.0, np.where(rth <= 28, 8.0, np.where(rth > 36, -25.0, 0.0)))
    new_t15 = np.where(rtt <= 15, 15.0, np.where(rtt <= 28, 8.0, np.where(rtt > 36, -25.0, 0.0)))
    _rec("RT_15_28_36_Cap40", sc_h0 - old_to_h + new_h15, sp_h0, sc_t0 - old_to_t + new_t15, sp_t0, rth <= 40.0, rtt <= 40.0)
    _rec("RT_15_28_36_Cap35", sc_h0 - old_to_h + new_h15, sp_h0, sc_t0 - old_to_t + new_t15, sp_t0, rth <= 35.0, rtt <= 35.0)

    # 2. Boom bonus plateau
    bh = hf["t1_boom"].to_numpy(bool)
    bt = tf["t1_boom"].to_numpy(bool)
    bh_rzq = bh & hf["d2_o_pct"].between(0.01, 0.06).to_numpy()
    bt_rzq = bt & tf["open_pct"].between(0.01, 0.06).to_numpy()
    ar5_h = hf["t1_ar5"].fillna(0).to_numpy(float) >= 2.0
    ar5_t = tf["t1_ar5"].fillna(0).to_numpy(float) >= 2.0
    for pts in (8.0, 12.0, 15.0, 20.0):
        _rec(f"Boom_Add_{int(pts)}", sc_h0 + np.where(bh, pts, 0.0), sp_h0, sc_t0 + np.where(bt, pts, 0.0), sp_t0)
        _rec(f"BoomRZQ_Add_{int(pts)}", sc_h0 + np.where(bh_rzq, pts, 0.0), sp_h0, sc_t0 + np.where(bt_rzq, pts, 0.0), sp_t0)
    _rec("AR5ge2_Add_15", sc_h0 + np.where(ar5_h, 15.0, 0.0), sp_h0, sc_t0 + np.where(ar5_t, 15.0, 0.0), sp_t0)

    # 3. Wave2_DT bonus plateau
    wh = hf["t1_wave2_dt"].to_numpy(bool)
    wt = tf["t1_wave2_dt"].to_numpy(bool)
    pwh = hf["post3d_wave2"].to_numpy(bool)
    pwt = tf["post3d_wave2"].to_numpy(bool)
    for pts in (5.0, 10.0, 15.0):
        _rec(f"Wave2DT_Add_{int(pts)}", sc_h0 + np.where(wh, pts, 0.0), sp_h0, sc_t0 + np.where(wt, pts, 0.0), sp_t0)
        _rec(f"Post3dWave2_Add_{int(pts)}", sc_h0 + np.where(pwh, pts, 0.0), sp_h0, sc_t0 + np.where(pwt, pts, 0.0), sp_t0)

    # 4. 1to2 Clean combos (from Step 1 LOO: f_sp_nbad/f_bon_tp_ir are 0-diff, no_struct/no_nd/no_fbdom beat or tie all periods)
    def _rec_fl(tag: str, sh: np.ndarray, st: np.ndarray, fl: dict):
        ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30, tf80, sh, sp_h0, sh - vt3_h, st, sp_t0, st - vt3_t, flags=fl)
        rows.append(s1._flatten_ev("1to2", tag, ev, base_tdf))

    _rec_fl("1to2_Clean_NoStruct", sc_h0, sc_t0, {"no_struct": True})
    _rec_fl("1to2_Clean_NoStruct_NoFbdom", sc_h0, sc_t0, {"no_struct": True, "no_fbdom": True})
    _rec_fl("1to2_Clean_NoStruct_NoNd_NoFbdom", sc_h0, sc_t0, {"no_struct": True, "no_nd": True, "no_fbdom": True})
    _rec_fl("1to2_Clean_NoStruct_RT15", sc_h0 - old_to_h + new_h15, sc_t0 - old_to_t + new_t15, {"no_struct": True, "no_fbdom": True})
    _rec_fl("1to2_Clean_NoStruct_BoomRZQ12", sc_h0 + np.where(bh_rzq, 12.0, 0.0), sc_t0 + np.where(bt_rzq, 12.0, 0.0), {"no_struct": True, "no_fbdom": True})
    return rows


def _eval_2to3_rt_boom_wave(d23: dict, s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame, base_tdf: pd.DataFrame) -> list[dict]:
    df_h, df_tf = d23["df_h"], d23["df_tf"]
    sc_h0, sc_t0 = df_h["base_sc"].to_numpy(float), df_tf["base_sc"].to_numpy(float)
    rows = []

    def _rec(tag: str, sh: np.ndarray, st: np.ndarray):
        ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, sh, st, 15)
        rows.append(s1._flatten_ev("2to3", tag, ev, base_tdf))

    # Compare P4_4 (d2_real_turn) vs nominal prev_turn
    p44_h, p44_t = df_h["f_P4_4"].to_numpy(float), df_tf["f_P4_4"].to_numpy(float)
    pth = df_h["prev_turn"].fillna(df_h["t1_turn_pct"]).fillna(15.0).to_numpy(float)
    ptt = df_tf["prev_turn"].fillna(df_tf["t1_turn_pct"]).fillna(15.0).to_numpy(float)
    lkh, lkt = df_h["lock_top10"].fillna(0.0).to_numpy(float), df_tf["lock_top10"].fillna(0.0).to_numpy(float)
    # Nominal equivalent (about 0.55x of real_turn)
    nom_h = np.where(pth < 8.0, -8.0, np.where((lkh >= 50.0) & (pth >= 13.0) & (pth <= 35.0), 8.0, np.where((lkh >= 50.0) & (pth >= 8.0) & (pth < 13.0), 5.0, 0.0)))
    nom_t = np.where(ptt < 8.0, -8.0, np.where((lkt >= 50.0) & (ptt >= 13.0) & (ptt <= 35.0), 8.0, np.where((lkt >= 50.0) & (ptt >= 8.0) & (ptt < 13.0), 5.0, 0.0)))
    _rec("Ctrl_Nominal_P4_4", sc_h0 - p44_h + nom_h, sc_t0 - p44_t + nom_t)

    # Pure real_turn without lock_top10>=50 restriction
    rth = df_h["t1_real_turn"].fillna(df_h["d2_real_turn"]).fillna(30.0).to_numpy(float)
    rtt = df_tf["t1_real_turn"].fillna(df_tf["d2_real_turn"]).fillna(30.0).to_numpy(float)
    nolock_h = np.where(rth < 15.0, -8.0, np.where((rth >= 25.0) & (rth <= 65.0), 8.0, np.where((rth >= 15.0) & (rth < 25.0), 5.0, 0.0)))
    nolock_t = np.where(rtt < 15.0, -8.0, np.where((rtt >= 25.0) & (rtt <= 65.0), 8.0, np.where((rtt >= 15.0) & (rtt < 25.0), 5.0, 0.0)))
    _rec("RT_NoLock50", sc_h0 - p44_h + nolock_h, sc_t0 - p44_t + nolock_t)

    # Boom & Wave2_DT
    bh, bt = df_h["t1_boom"].to_numpy(bool), df_tf["t1_boom"].to_numpy(bool)
    wh, wt = df_h["t1_wave2_dt"].to_numpy(bool), df_tf["t1_wave2_dt"].to_numpy(bool)
    for pts in (4.0, 6.0, 10.0):
        _rec(f"Boom_Add_{int(pts)}", sc_h0 + np.where(bh, pts, 0.0), sc_t0 + np.where(bt, pts, 0.0))
        _rec(f"Wave2DT_Add_{int(pts)}", sc_h0 + np.where(wh, pts, 0.0), sc_t0 + np.where(wt, pts, 0.0))

    # Clean 2to3 combos (from Step 1 LOO: f_P4_3 pos20<=0.40 hurts IS+OOS+WR+MDD; U5 -6 hurts 21_24)
    p43_h, p43_t = df_h["f_P4_3"].to_numpy(float), df_tf["f_P4_3"].to_numpy(float)
    u5_h, u5_t = df_h["f_U5"].to_numpy(float), df_tf["f_U5"].to_numpy(float)
    p32_h, p32_t = df_h["f_P3_2"].to_numpy(float), df_tf["f_P3_2"].to_numpy(float)
    _rec("2to3_Clean_DropP43", sc_h0 - p43_h, sc_t0 - p43_t)
    _rec("2to3_Clean_DropP43_U5", sc_h0 - p43_h - u5_h, sc_t0 - p43_t - u5_t)
    _rec("2to3_Clean_DropP43_P32", sc_h0 - p43_h - p32_h, sc_t0 - p43_t - p32_t)
    _rec("2to3_Clean_DropP43_NoLock50", sc_h0 - p43_h - p44_h + nolock_h, sc_t0 - p43_t - p44_t + nolock_t)
    _rec("2to3_Clean_DropP43_Boom6", sc_h0 - p43_h + np.where(bh, 6.0, 0.0), sc_t0 - p43_t + np.where(bt, 6.0, 0.0))
    return rows


def _eval_3to4_rt_boom_wave(d34: dict, s42: dict, base_tdf: pd.DataFrame) -> list[dict]:
    df = d34["df_all"]
    sc0 = df["base_sc"].to_numpy(float)
    rt = df["t1_real_turn"].fillna(df["prev_real_to"]).fillna(df["prev_to"] * 2.0).to_numpy(float)
    old_t08, old_t17 = df["f_T08_to_gold"].to_numpy(float), df["f_T17_to_out"].to_numpy(float)
    rows = []

    def _rec(tag: str, sc: np.ndarray):
        ev = s1.eval_3to4_variant(d34, s42, sc, 90.0, True)
        rows.append(s1._flatten_ev("3to4", tag, ev, base_tdf))

    # real_turn replacing T08 / T17 plateau
    for lo_g, hi_g in [(14, 52), (16, 55), (18, 50), (15, 60)]:
        ng = np.where((rt >= lo_g) & (rt <= hi_g), 3.0, 0.0)
        _rec(f"RT_GoldOnly_{lo_g}_{hi_g}_NoT17", sc0 - old_t08 - old_t17 + ng)
        no = np.where((rt < lo_g - 2) | (rt > hi_g + 8), -10.0, 0.0)
        _rec(f"RT_Both_{lo_g}_{hi_g}", sc0 - old_t08 - old_t17 + ng + no)
    _rec("Drop_T17_Keep_T08", sc0 - old_t17)

    # Boom bonus
    bm = df["t1_boom"].to_numpy(bool)
    bm_rzq = bm & df["open_pct"].between(0.01, 0.06).to_numpy()
    ar5 = df["t1_ar5"].fillna(0).to_numpy(float) >= 2.0
    for pts in (4.0, 6.0, 8.0, 10.0):
        _rec(f"Boom_Add_{int(pts)}", sc0 + np.where(bm, pts, 0.0))
        _rec(f"Boom_NoT17_Add_{int(pts)}", sc0 - old_t17 + np.where(bm, pts, 0.0))
        _rec(f"BoomRZQ_Add_{int(pts)}", sc0 + np.where(bm_rzq, pts, 0.0))
    _rec("AR5ge2_Add_6", sc0 + np.where(ar5, 6.0, 0.0))

    # Wave2_DT bonus
    w2 = df["t1_wave2_dt"].to_numpy(bool)
    pw2 = df["post3d_wave2"].to_numpy(bool)
    for pts in (4.0, 6.0, 10.0):
        _rec(f"Wave2DT_Add_{int(pts)}", sc0 + np.where(w2, pts, 0.0))
        _rec(f"Post3dWave2_Add_{int(pts)}", sc0 + np.where(pw2, pts, 0.0))

    # Clean minimal core 3to4 (drop redundant T15, T18, T21 + drag T17, T22, T23)
    drop_clean = df["f_T15_peers_nuke"] + df["f_T18_csi_drop"] + df["f_T21_lh3"] + df["f_T17_to_out"] + df["f_T22_3bdt2"] + df["f_T23_jan_may"]
    sc_clean = sc0 - drop_clean.to_numpy(float)
    _rec("3to4_Clean6Dropped", sc_clean)
    _rec("3to4_Clean_RT16_55", sc_clean - old_t08 + np.where((rt >= 16) & (rt <= 55), 3.0, 0.0))
    _rec("3to4_Clean_RT16_55_Boom6", sc_clean - old_t08 + np.where((rt >= 16) & (rt <= 55), 3.0, 0.0) + np.where(bm, 6.0, 0.0))
    _rec("3to4_Clean6_BoomRZQ6", sc_clean + np.where(bm_rzq, 6.0, 0.0))
    _rec("3to4_DropT17_BoomRZQ4", sc0 - old_t17 + np.where(bm_rzq, 4.0, 0.0))
    return rows


def _eval_4to5_rt_boom_wave(d45: dict, s42: dict, base_tdf: pd.DataFrame) -> list[dict]:
    df = d45["df_all"]
    sc0 = df["base_sc"].to_numpy(float)
    rt = df["t1_real_turn"].fillna(30.0).to_numpy(float)
    rows = []

    def _rec(tag: str, sc: np.ndarray, thr: float = 114.0):
        ev = s1.eval_4to5_variant(d45, s42, sc, thr)
        rows.append(s1._flatten_ev("4to5", tag, ev, base_tdf))

    # real_turn additions on 4to5
    for lo_r, hi_r, pts in [(15, 65, 4.0), (20, 60, 4.0), (18, 65, 6.0)]:
        _rec(f"RT_Band_{lo_r}_{hi_r}_p{int(pts)}", sc0 + np.where((rt >= lo_r) & (rt <= hi_r), pts, 0.0))
    _rec("RT_PenLow15_Hi80", sc0 + np.where((rt < 15) | (rt > 80), -6.0, 0.0))

    bm = df["t1_boom"].to_numpy(bool)
    w2 = df["t1_wave2_dt"].to_numpy(bool)
    for pts in (4.0, 6.0, 8.0):
        _rec(f"Boom_Add_{int(pts)}", sc0 + np.where(bm, pts, 0.0))
        _rec(f"Wave2DT_Add_{int(pts)}", sc0 + np.where(w2, pts, 0.0))

    # Clean minimal core 4to5: drop redundant lh3 + weak left_obc_turn, test quant_sell half or drop
    c_drop0 = (df["f45_lhb_lh3"] + df["f45_left_obc_turn"]).to_numpy(float)
    _rec("4to5_Clean_DropLhObc", sc0 - c_drop0)
    _rec("4to5_Clean_DropQuant", sc0 - c_drop0 - df["f45_lhb_quant_sell"].to_numpy(float))
    _rec("4to5_Clean_HalfQuant", sc0 - c_drop0 - 0.5 * df["f45_lhb_quant_sell"].to_numpy(float))
    # Minimal 8-feature 4to5 core (drop calendar thufri/jan_may/lh3/obc/topyz/inst/nuke -> only chip/headroom/lead/rival/left_yizi/plate3b/px20/f47/dow_mon)
    core_cols = ["f45_f49_chip", "f45_f58_headroom", "f45_status_lead", "f45_rival_open", "f45_left_v34_sole",
                 "f45_left_yizi_sweet", "f45_env_plate_3b", "f45_env_px_gt20", "f45_env_f47_reb", "f45_env_dow_mon"]
    sc_min = 100.0 + df[core_cols].sum(axis=1).to_numpy(float)
    _rec("4to5_Minimal10Core_114", sc_min, 114.0)
    _rec("4to5_Minimal10Core_112", sc_min, 112.0)
    _rec("4to5_Minimal10Core_110", sc_min, 110.0)
    return rows


def _sim_3to5_slot(df_pool: pd.DataFrame, cal: list[str], c300: np.ndarray, order_mode: str) -> dict[str, Any]:
    """Simulate unified 3to5 single-slot where 3to4 (10:30) and 4to5 (09:25) share one slot."""
    if df_pool.empty:
        return wc.eval_single_slot_d15(df_pool, "3to5", cal, c300)
    rows = df_pool.to_dict("records")
    if order_mode == "prio34":
        rows.sort(key=lambda r: (r["dt"], 0 if r["src_leg"] == "3to4" else 1, -r["_sc_use"], int(r["buy_hhmm"]), r["c6"]))
    elif order_mode == "prio45":
        rows.sort(key=lambda r: (r["dt"], 0 if r["src_leg"] == "4to5" else 1, -r["_sc_use"], int(r["buy_hhmm"]), r["c6"]))
    elif order_mode == "unified_score":
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], int(r["buy_hhmm"]), r["c6"]))
    else:  # bh_then_score
        rows.sort(key=lambda r: (r["dt"], int(r["buy_hhmm"]), -r["_sc_use"], r["c6"]))

    taken, fdt, fhh = [], "", 0
    for r in rows:
        bd, bh = r["dt"], int(r["buy_hhmm"])
        if (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh):
            taken.append(r)
            fdt, fhh = r["exit_dt"], int(r["exit_hhmm"])

    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    m30, m80 = np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64)
    for r in taken:
        pairs = r["mtm_pairs_030"]
        r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
        rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
        vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for ki, (ti, mv) in enumerate(vp):
            m30[ti] *= mv
            m80[ti] *= (mv * rat if ki == len(vp) - 1 else mv)
    dr30, dr80 = m30 - 1.0, m80 - 1.0
    tdf = pd.DataFrame(taken) if taken else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use", "src_leg"])
    cal_arr = np.array(cal, dtype="<U10")
    out: dict[str, Any] = {"_picked": tdf, "_top1": tdf}
    for ep, lo, hi in wc.EPOCHS:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s30, s80, c3 = dr30[m], dr80[m], c300[m]
        nav30 = float(np.prod(1.0 + s30)) if len(s30) else 1.0
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv80 = np.cumprod(1.0 + s80) if len(s80) else np.array([1.0])
        pk80 = np.maximum.accumulate(np.concatenate([[1.0], cv80]))[1:]
        mdd80 = float(np.max((pk80 - cv80) / np.maximum(pk80, 1e-12)) * 100.0) if len(cv80) else 0.0
        yrs = max(len(s80) / 242.0, 0.1)
        cal80 = ((nav80 ** (1.0 / yrs) - 1.0) * 100.0) / max(mdd80, 1.0) if nav80 > 0 else 0.0
        st = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r30 = st["net_ret_030"].to_numpy(float) if not st.empty else np.array([])
        r80 = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([])
        sr80 = np.sort(r80)
        ex3_avg80 = float(np.mean(sr80[:-3]) * 100.0) if len(sr80) > 3 else (float(np.mean(sr80) * 100.0) if len(sr80) else 0.0)
        ex3_x80 = float(np.prod(1.0 + sr80[:-3])) if len(sr80) > 3 else 1.0
        w, l = r80[r80 > 0], r80[r80 <= 0]
        plr80 = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else 9.99
        out[ep] = {
            "n": int(len(r80)), "wr80": round(float(np.mean(r80 > 0) * 100.0), 2) if len(r80) else 0.0,
            "plr80": round(plr80, 2), "avg80": round(float(np.mean(r80) * 100.0), 2) if len(r80) else 0.0,
            "avg30": round(float(np.mean(r30) * 100.0), 2) if len(r30) else 0.0,
            "nav80": round(nav80, 4), "nav30": round(nav30, 4), "c300": round(c3_nav, 4),
            "ex300_80": round(nav80 - c3_nav, 4), "ex300_pp": round((nav80 - c3_nav) * 100.0, 2),
            "ex3_avg80": round(ex3_avg80, 2), "ex3_x80": round(ex3_x80, 4),
            "mdd80": round(mdd80, 2), "cal80": round(cal80, 2), "top1_n": int(len(r80)), "top1_x80": round(nav80, 4),
        }
    return out


def eval_3to5_merge(d34: dict, d45: dict, s42: dict) -> pd.DataFrame:
    df34 = d34["df_all"][d34["df_all"]["bmask"] & d34["df_all"]["can_buy"]].copy().reset_index(drop=True)
    df45 = d45["df_all"][d45["df_all"]["can_buy"]].copy().reset_index(drop=True)
    cal, c300 = s42["cal"], s42["c300"]

    df34["src_leg"] = "3to4"
    df45["src_leg"] = "4to5"
    # Precompute independent clean & unified scores
    rt34 = df34["t1_real_turn"].fillna(df34["prev_real_to"]).fillna(25.0).to_numpy(float)
    sc34_clean = df34["base_sc"].to_numpy(float) - (
        df34["f_T15_peers_nuke"] + df34["f_T18_csi_drop"] + df34["f_T21_lh3"]
        + df34["f_T17_to_out"] + df34["f_T22_3bdt2"] + df34["f_T23_jan_may"]
    ).to_numpy(float)
    sc34_rt = sc34_clean - df34["f_T08_to_gold"].to_numpy(float) + np.where((rt34 >= 16) & (rt34 <= 55), 3.0, 0.0)

    rt45 = df45["t1_real_turn"].fillna(30.0).to_numpy(float)
    sc45_clean = df45["base_sc"].to_numpy(float) - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"]).to_numpy(float)
    sc45_min10 = (100.0 + df45[["f45_f49_chip", "f45_f58_headroom", "f45_status_lead", "f45_rival_open",
                                "f45_left_v34_sole", "f45_left_yizi_sweet", "f45_env_plate_3b", "f45_env_px_gt20",
                                "f45_env_f47_reb", "f45_env_dow_mon"]].sum(axis=1)).to_numpy(float)

    # Pure common 8-factor shared core (no leg-specific crutches, base=85, thr=90)
    c34_core = (
        85.0
        + np.where(df34["f_T16_lock_bad"] == 0, 5.0, -10.0)
        + np.where(df34["f_T02_maxb4"] > 0, 6.0, 0.0)
        + np.where(df34["f_T01_px20"] > 0, 6.0, -4.0)
        + np.where(df34["f_T13_not_top1"] == 0, 4.0, -10.0)
        + np.where((rt34 >= 15) & (rt34 <= 60), 4.0, -5.0)
        + df34["f_T11_ex_reg"].to_numpy(float) + df34["f_T12_surf_yz"].to_numpy(float)
        + df34["f_T05_no_lh"].to_numpy(float) + df34["f_T04_fb_ho"].to_numpy(float) + df34["f_T19_fb_yz"].to_numpy(float)
        + df34["f_U01_pos20"].to_numpy(float) + df34["f_U02_xq4"].to_numpy(float)
    )
    c45_core = (
        85.0
        + df45["f45_f49_chip"].to_numpy(float)
        + np.where(df45["f45_status_lead"] >= 5, 6.0, np.where(df45["f45_status_lead"] < 0, -6.0, 0.0))
        + np.where(df45["f45_env_px_gt20"] == 0, 6.0, -6.0)
        + df45["f45_rival_open"].to_numpy(float)
        + np.where((rt45 >= 15) & (rt45 <= 60), 4.0, -5.0)
        + df45["f45_env_plate_3b"].to_numpy(float)
        + df45["f45_f58_headroom"].to_numpy(float)
        + df45["f45_left_yizi_sweet"].to_numpy(float)
        + df45["f45_env_f47_reb"].to_numpy(float)
        + df45["f45_lhb_inst_sell"].to_numpy(float)
        + df45["f45_lhb_topyz_buy"].to_numpy(float)
    )

    keep_cols = ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "net_ret_030", "net_ret_080", "mtm_pairs_030", "src_leg"]
    rows = []

    def _run_m(tag: str, m34: np.ndarray, s34: np.ndarray, m45: np.ndarray, s45: np.ndarray, omode: str):
        p34 = df34.loc[m34, keep_cols].copy(); p34["_sc_use"] = s34[m34]
        p45 = df45.loc[m45, keep_cols].copy(); p45["_sc_use"] = s45[m45]
        comb = pd.concat([p34, p45], ignore_index=True)
        ev = _sim_3to5_slot(comb, cal, c300, omode)
        pk = ev["_picked"]
        n34 = int((pk["src_leg"] == "3to4").sum()) if not pk.empty else 0
        n45 = int((pk["src_leg"] == "4to5").sum()) if not pk.empty else 0
        r = s1._flatten_ev("3to5", tag, ev)
        r["n_3to4"], r["n_4to5"] = n34, n45
        rows.append(r)

    sc34_0, sc45_0 = df34["base_sc"].to_numpy(float), df45["base_sc"].to_numpy(float)
    _run_m("01_IND_BASE_Prio34", sc34_0 >= 90, sc34_0, sc45_0 >= 114, sc45_0 - 24.0, "prio34")
    _run_m("02_IND_BASE_Prio45", sc34_0 >= 90, sc34_0, sc45_0 >= 114, sc45_0 - 24.0, "prio45")
    _run_m("03_IND_BASE_UnifiedScore", sc34_0 >= 90, sc34_0, sc45_0 >= 114, sc45_0 - 24.0, "unified_score")
    _run_m("04_CLEAN_RT_Prio34", sc34_rt >= 90, sc34_rt, sc45_clean >= 114, sc45_clean - 24.0, "prio34")
    _run_m("05_CLEAN_RT_UnifiedScore", sc34_rt >= 90, sc34_rt, sc45_clean >= 114, sc45_clean - 24.0, "unified_score")
    _run_m("06_CLEAN_Min10_45_Prio34", sc34_rt >= 90, sc34_rt, sc45_min10 >= 114, sc45_min10 - 24.0, "prio34")
    _run_m("07_CLEAN_Min10_45_UniSc", sc34_rt >= 90, sc34_rt, sc45_min10 >= 114, sc45_min10 - 24.0, "unified_score")
    for off45 in (-4.0, -2.0, 0.0, 2.0, 4.0):
        _run_m(f"08_COMMON_CORE_off{off45:+.0f}_Uni", c34_core >= 90.0, c34_core, (c45_core + off45) >= 90.0, c45_core + off45, "unified_score")
    _run_m("09_COMMON_CORE_thr88_Uni", c34_core >= 88.0, c34_core, c45_core >= 88.0, c45_core, "unified_score")
    _run_m("10_COMMON_CORE_thr92_Uni", c34_core >= 92.0, c34_core, c45_core >= 92.0, c45_core, "unified_score")
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    d12 = pickle.load(open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "rb"))
    d23 = pickle.load(open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "rb"))
    d34 = pickle.load(open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(wc.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))

    ev12_b = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, d12["df_h"]["score_active"].to_numpy(float), d12["df_h"]["sp_v"].to_numpy(float), (d12["df_h"]["score_active"] - d12["df_h"]["f_v18_t3"]).to_numpy(float), d12["df_tf"]["sc_kpl"].to_numpy(float), d12["df_tf"]["sp_kpl"].to_numpy(float), (d12["df_tf"]["sc_kpl"] - d12["df_tf"]["f_v18_t3"]).to_numpy(float))
    ev23_b = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, d23["df_h"]["base_sc"].to_numpy(float), d23["df_tf"]["base_sc"].to_numpy(float), 15)
    ev34_b = s1.eval_3to4_variant(d34, s42, d34["df_all"]["base_sc"].to_numpy(float), 90.0, True)
    ev45_b = s1.eval_4to5_variant(d45, s42, d45["df_all"]["base_sc"].to_numpy(float), 114.0)

    nf_rows = (
        [s1._flatten_ev("1to2", "00_BASE", ev12_b)] + _eval_1to2_rt_boom_wave(d12, s42, p_trib, tf30_12, tf80_12, ev12_b["_picked"])
        + [s1._flatten_ev("2to3", "00_BASE", ev23_b)] + _eval_2to3_rt_boom_wave(d23, s42, ra_full, p_trib, df_d18, ev23_b["_picked"])
        + [s1._flatten_ev("3to4", "00_BASE", ev34_b)] + _eval_3to4_rt_boom_wave(d34, s42, ev34_b["_picked"])
        + [s1._flatten_ev("4to5", "00_BASE", ev45_b)] + _eval_4to5_rt_boom_wave(d45, s42, ev45_b["_picked"])
    )
    pd.DataFrame(nf_rows).to_csv(wc.OUT_DIR / "new_factor_tests.csv", index=False)
    d12.pop("_struct_static", None)
    d23.pop("_pref_raw", None)
    pickle.dump(d12, open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "wb"))
    pickle.dump(d23, open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "wb"))

    m35 = eval_3to5_merge(d34, d45, s42)
    m35.to_csv(wc.OUT_DIR / "ladder_merge_3to5.csv", index=False)
    print("=== LADDER MERGE 3to5 PREVIEW ===")
    print(m35[["variant", "n_3to4", "n_4to5", "21_24_nav80", "25_nav80", "26_nav80", "5Y_n", "5Y_wr80", "5Y_nav80", "5Y_ex3_x80", "5Y_mdd80"]].to_string(index=False))
    print(f"[step2 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
