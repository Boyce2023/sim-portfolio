#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2a_s43_helper.py — Build exact S4.3 / 21-24 override DataFrames with PIT C2 & abnormal flags."""
from __future__ import annotations

import json
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

import _w2a_common as wc  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import astock_attention_pit_helper as ah  # noqa: E402

ABN_COLS = [
    "space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "reg_letter_10d",
    "halt_10d", "zdjk_active", "zdjk_json_same_dt",
]


def assign_tier(strat: str, sc: float) -> str:
    if strat == "1to2":
        return "1to2_S(>=340)" if sc >= 340 else ("1to2_A(304.8-339.9)" if sc >= 304.8 else "1to2_FB(295-304.7)")
    if strat == "2to3":
        return "2to3_S(>=96)" if sc >= 96 else "2to3_A(90-95)"
    if strat == "3to4":
        return "3to4_S(>=102)" if sc >= 102 else "3to4_A(90-101)"
    return "4to5_SJ114_7f_DtDefer"


def build_ref_lookups(enr_df: pd.DataFrame) -> dict[tuple[str, str, str, bool], dict]:
    return {
        (str(r["sid"]), str(r["buy_date"])[:10], str(r["code6"]).zfill(6), bool(r["is_untrig"])): r
        for r in enr_df.to_dict("records")
    }


def _enrich_new_rows(rows: list[dict], prev_m: dict[str, str], dm: pd.DataFrame, abn_cache: dict) -> list[dict]:
    if not rows:
        return rows
    need_pairs = sorted({(prev_m.get(r["buy_date"], ""), r["code6"]) for r in rows if r.get("_needs_abn") and prev_m.get(r["buy_date"], "")})
    miss = [p for p in need_pairs if p not in abn_cache]
    if miss:
        abn_df = wlib.compute_pit_abn_for_pairs(miss)
        for ar in abn_df.to_dict("records"):
            abn_cache[(str(ar["sig_date"])[:10], str(ar["code6"]).zfill(6))] = ar
        for p in miss:
            abn_cache.setdefault(p, {})

    dm_map = dm.set_index("date")["mkt_ice_3d_max"].to_dict()
    sv_cache: dict[str, dict[str, int]] = {}
    for r in rows:
        r.pop("_needs_abn", None)
        sd = prev_m.get(r["buy_date"], "")
        r["sig_date"] = sd
        r["mkt_ice_3d_max"] = int(dm_map.get(sd, 0) or 0)
        if r.get("_need_sv20") and r["buy_date"] >= "2025-01-01" and sd:
            if sd not in sv_cache:
                sv_cache[sd] = ah.load_2to3_survey_org60(sd, [r["code6"]])
            elif r["code6"] not in sv_cache[sd]:
                sv_cache[sd].update(ah.load_2to3_survey_org60(sd, [r["code6"]]))
            r["sv_org_60d"] = int(sv_cache[sd].get(r["code6"], 0))
        r.pop("_need_sv20", None)
        if not r.get("_has_abn"):
            ar = abn_cache.get((sd, r["code6"]), {})
            for col in ABN_COLS:
                default = False if "zdjk" in col else (100.0 if "10d100" in col else (200.0 if "30d200" in col else 0))
                r[col] = ar.get(col, default)
        r.pop("_has_abn", None)
    return rows


def get_1to2_s43_rows(
    d12: dict, s42: dict, p_trib: dict, tf30: dict, tf80: dict, var: str,
    ref30: dict, ref80: dict, bps_lu: dict, prev_m: dict, dm: pd.DataFrame, abn_cache: dict,
) -> tuple[list[dict], list[dict]]:
    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h, sp_h = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    sc_t, sp_t = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    flags: dict[str, bool] = {}

    if var in ("CLEAN_NO_STRUCT_NO_FBDOM", "CLEAN_PLUS_BOOM8"):
        flags = {"no_struct": True, "no_fbdom": True}
    if var in ("BOOM_RZQ8", "CLEAN_PLUS_BOOM8"):
        bh = hf["t1_boom"].to_numpy(bool) & hf["d2_o_pct"].between(0.01, 0.06).to_numpy()
        bt = tf["t1_boom"].to_numpy(bool) & tf["open_pct"].between(0.01, 0.06).to_numpy()
        sc_h = sc_h + np.where(bh, 8.0, 0.0)
        sc_t = sc_t + np.where(bt, 8.0, 0.0)

    nt3_h, nt3_t = sc_h - hf["f_v18_t3"].to_numpy(float), sc_t - tf["f_v18_t3"].to_numpy(float)
    ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30, tf80, sc_h, sp_h, nt3_h, sc_t, sp_t, nt3_t, flags=flags)
    pk = ev["_picked"]

    # Also extract untriggered passing rows (blockers till 11:30 for lower-prio strategies)
    wk = (hf["gap_days"] >= 3).to_numpy()
    p_tight = (hf["d1_seal_tightness"] >= 37.0).to_numpy()
    l1, l2, l3, nd, ac = hf["pass_l1"].to_numpy(), hf["pass_l2"].to_numpy(), hf["pass_l3"].to_numpy(), hf["pass_nd"].to_numpy(), hf["pass_ac"].to_numpy()
    c_ok, o_win, thr = hf["common_ok"].to_numpy(), hf["open_in_win"].to_numpy(), hf["thr_vec"].to_numpy()
    m_t1 = c_ok & o_win & (sp_h >= 45.0) & (sc_h >= thr) & l1 & l2 & l3 & nd & ac & p_tight
    m_t2 = hf["m_t2_flag"].to_numpy()
    m_mon = c_ok & wk & hf["d2_o_pct"].between(0.015, 0.090).to_numpy() & (sp_h >= 38.0) & (sc_h >= thr) & l1 & l2 & l3 & nd & ac & p_tight
    tot_h = m_t1 | m_t2 | m_mon

    out30, out80 = [], []
    picked_keys = set()
    for r in pk.to_dict("records"):
        bd, c6, sc = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["_sc_use"])
        picked_keys.add((bd, c6))
        k = ("s_1to2", bd, c6, False)
        if k in ref30:
            out30.append({**ref30[k], "score": sc, "tier": assign_tier("1to2", sc), "_has_abn": True})
            out80.append({**ref80[k], "score": sc, "tier": assign_tier("1to2", sc), "_has_abn": True})
        else:
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            base = {
                "buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]),
                "strategy": "1to2", "sid": "s_1to2", "tier": assign_tier("1to2", sc), "score": sc,
                "is_untrig": False, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": float(r.get("open_pct", 0.0)),
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True,
            }
            out30.append({**base, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
            out80.append({**base, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})

    # Add untriggered hist passing candidates whose cache entry is None
    hc = d12["h_cache"]
    for idx in np.flatnonzero(tot_h):
        rr = hf.iloc[idx]
        bd, c6, sc = str(rr["d2_dt"])[:10], str(rr["c6"]).zfill(6), float(sc_h[idx])
        if (bd, c6) in picked_keys:
            continue
        do_dir = bool(int(rr["gap_days"]) >= 3 and sc >= 310.0 and float(rr["buy_open_lead"]) >= 0.025)
        if hc.get((bd, c6, do_dir)) is None:
            k = ("s_1to2", bd, c6, True)
            if k in ref30:
                out30.append({**ref30[k], "score": sc, "tier": assign_tier("1to2", sc), "_has_abn": True})
                out80.append({**ref80[k], "score": sc, "tier": assign_tier("1to2", sc), "_has_abn": True})
            else:
                rec = {
                    "buy_date": bd, "buy_hhmm": 935, "exit_date": bd, "exit_hhmm": 1130, "code6": c6,
                    "name": str(rr["name"]), "strategy": "1to2", "sid": "s_1to2", "tier": assign_tier("1to2", sc),
                    "score": sc, "is_untrig": True, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)),
                    "open_pct": float(rr["d2_o_pct"]), "net_ret": 0.0, "mtm_pairs_json": "[]",
                    "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True,
                }
                out30.append(rec); out80.append(rec)
    # Also preserve TF 1to2 untrig rows when score >= thr_vec
    c_ok_t, o_ok_t, is_m_t = tf["common_ok"].to_numpy(), tf["o_ok"].to_numpy(), tf["is_monday"].to_numpy()
    l1_t, l2_t, l3_t, nd_t, ac_t, pt_t = tf["pass_l1"].to_numpy(), tf["pass_l2"].to_numpy(), tf["pass_l3"].to_numpy(), tf["pass_nd"].to_numpy(), tf["pass_ac"].to_numpy(), tf["p_tight"].to_numpy()
    pur_t = c_ok_t & l1_t & l2_t & ac_t & pt_t
    cat_t = (tf["notice_hard"] | tf["is_ma"] | tf["is_pioneer_word"] | tf["has_new_term"] | tf["own_new"]).to_numpy()
    mt1_t = pur_t & o_ok_t & l3_t & nd_t & (sp_t >= 45.0) & (sc_t >= tf["thr_vec"].to_numpy())
    mt2_t = c_ok_t & (tf["p_sz"] == 1).to_numpy() & cat_t & tf["open_pct"].between(0.035, 0.078).to_numpy() & (tf["mkt_open_rk"] <= 3).to_numpy() & l2_t & pt_t & ((tf["dd20_d0"] <= 0.88) | tf["clean_brk60"]).to_numpy()
    mmon_t = pur_t & is_m_t & tf["open_pct"].between(0.015, 0.090).to_numpy() & l3_t & nd_t & (sp_t >= 38.0) & (sc_t >= tf["thr_vec"].to_numpy())
    tot_t_pass = mt1_t | mt2_t | mmon_t
    for idx in np.flatnonzero(tot_t_pass):
        rr = tf.iloc[idx]
        bd, c6, sc = str(rr["dt"])[:10], str(rr["c6"]).zfill(6), float(sc_t[idx])
        if (bd, c6) in picked_keys:
            continue
        k = ("s_1to2", bd, c6, True)
        if k in ref30:
            out30.append({**ref30[k], "score": sc, "tier": assign_tier("1to2", sc), "_has_abn": True})
            out80.append({**ref80[k], "score": sc, "tier": assign_tier("1to2", sc), "_has_abn": True})
    return _enrich_new_rows(out30, prev_m, dm, abn_cache), _enrich_new_rows(out80, prev_m, dm, abn_cache)


def get_2to3_s43_rows(
    d23: dict, s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame, var: str,
    ref30: dict, ref80: dict, bps_lu: dict, prev_m: dict, dm: pd.DataFrame, abn_cache: dict,
) -> tuple[list[dict], list[dict]]:
    df_h, df_tf = d23["df_h"], d23["df_tf"]
    sc_h, sc_t = df_h["base_sc"].to_numpy(float), df_tf["base_sc"].to_numpy(float)
    if "DROP_P43" in var:
        sc_h = sc_h - df_h["f_P4_3"].to_numpy(float)
        sc_t = sc_t - df_tf["f_P4_3"].to_numpy(float)
    if "U5" in var:
        sc_h = sc_h - df_h["f_U5"].to_numpy(float)
        sc_t = sc_t - df_tf["f_U5"].to_numpy(float)

    ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, sc_h, sc_t, 15)
    pk = ev["_picked"]
    out30, out80 = [], []
    for r in pk.to_dict("records"):
        bd, c6, sc = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["_sc_use"])
        k = ("s_2to3", bd, c6, False)
        if k in ref30:
            out30.append({**ref30[k], "score": sc, "tier": assign_tier("2to3", sc), "_has_abn": True})
            out80.append({**ref80[k], "score": sc, "tier": assign_tier("2to3", sc), "_has_abn": True})
        else:
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            base = {
                "buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]),
                "strategy": "2to3", "sid": "s_2to3", "tier": assign_tier("2to3", sc), "score": sc,
                "is_untrig": False, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": 0.0,
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0,
                "_needs_abn": True, "_need_sv20": True,
            }
            out30.append({**base, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
            out80.append({**base, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})
    return _enrich_new_rows(out30, prev_m, dm, abn_cache), _enrich_new_rows(out80, prev_m, dm, abn_cache)


def get_3to4_s43_rows(
    d34: dict, s42: dict, var: str,
    ref30: dict, ref80: dict, bps_lu: dict, prev_m: dict, dm: pd.DataFrame, abn_cache: dict,
) -> tuple[list[dict], list[dict]]:
    df = d34["df_all"]
    sc = df["base_sc"].to_numpy(float)
    if var == "DROP_T17":
        sc = sc - df["f_T17_to_out"].to_numpy(float)
    elif var == "DROP_T17_BOOM_RZQ4":
        bm_rzq = df["t1_boom"].to_numpy(bool) & df["open_pct"].between(0.01, 0.06).to_numpy()
        sc = sc - df["f_T17_to_out"].to_numpy(float) + np.where(bm_rzq, 4.0, 0.0)
    elif var == "CLEAN6":
        sc = sc - (df["f_T15_peers_nuke"] + df["f_T18_csi_drop"] + df["f_T21_lh3"] + df["f_T17_to_out"] + df["f_T22_3bdt2"] + df["f_T23_jan_may"]).to_numpy(float)

    ev = s1.eval_3to4_variant(d34, s42, sc, 90.0, True)
    pk = ev["_picked"]
    out30, out80 = [], []
    for r in pk.to_dict("records"):
        bd, c6, sc_v = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["_sc_use"])
        k = ("s_3to4", bd, c6, False)
        if k in ref30:
            out30.append({**ref30[k], "score": sc_v, "tier": assign_tier("3to4", sc_v), "_has_abn": True})
            out80.append({**ref80[k], "score": sc_v, "tier": assign_tier("3to4", sc_v), "_has_abn": True})
        else:
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            base = {
                "buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]),
                "strategy": "3to4", "sid": "s_3to4", "tier": assign_tier("3to4", sc_v), "score": sc_v,
                "is_untrig": False, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": float(r.get("open_pct", 0.0)),
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True,
            }
            out30.append({**base, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
            out80.append({**base, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})

    # Preserve/evaluate untrig blockers from ref30 + any new bmask & sc>=90 & ~can_buy
    pk_dts = set(pk["dt"].astype(str)) if not pk.empty else set()
    m_ut = df["bmask"].to_numpy(bool) & (~df["can_buy"].to_numpy(bool)) & (sc >= 90.0)
    for idx in np.flatnonzero(m_ut):
        rr = df.iloc[idx]
        bd, c6, sc_v = str(rr["dt"])[:10], str(rr["c6"]).zfill(6), float(sc[idx])
        k = ("s_3to4", bd, c6, True)
        if k in ref30:
            out30.append({**ref30[k], "score": sc_v, "tier": assign_tier("3to4", sc_v), "_has_abn": True})
            out80.append({**ref80[k], "score": sc_v, "tier": assign_tier("3to4", sc_v), "_has_abn": True})
        elif bd >= "2025-01-01" and bd not in pk_dts:
            rec = {
                "buy_date": bd, "buy_hhmm": 935, "exit_date": bd, "exit_hhmm": 1030, "code6": c6,
                "name": str(rr["name"]), "strategy": "3to4", "sid": "s_3to4", "tier": assign_tier("3to4", sc_v),
                "score": sc_v, "is_untrig": True, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)),
                "open_pct": float(rr.get("open_pct", 0.0)), "net_ret": 0.0, "mtm_pairs_json": "[]",
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True,
            }
            out30.append(rec); out80.append(rec)
    return _enrich_new_rows(out30, prev_m, dm, abn_cache), _enrich_new_rows(out80, prev_m, dm, abn_cache)


def get_4to5_s43_rows(
    d45: dict, var: str,
    ref30: dict, ref80: dict, bps_lu: dict, prev_m: dict, dm: pd.DataFrame, abn_cache: dict,
) -> tuple[list[dict], list[dict]]:
    df = d45["df_all"]
    sc = df["base_sc"].to_numpy(float)
    if var == "CLEAN_DROP_LH_OBC":
        sc = sc - (df["f45_lhb_lh3"] + df["f45_left_obc_turn"]).to_numpy(float)
    elif var == "CLEAN_HALF_QUANT":
        sc = sc - (df["f45_lhb_lh3"] + df["f45_left_obc_turn"] + 0.5 * df["f45_lhb_quant_sell"]).to_numpy(float)
    elif var == "CLEAN_DROP_QUANT":
        sc = sc - (df["f45_lhb_lh3"] + df["f45_left_obc_turn"] + df["f45_lhb_quant_sell"]).to_numpy(float)

    m = df["can_buy"].to_numpy(bool) & (sc >= 114.0)
    out30, out80 = [], []
    for idx in np.flatnonzero(m):
        r = df.iloc[idx]
        bd, c6, sc_v = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(sc[idx])
        k = ("s_4to5", bd, c6, False)
        if k in ref30:
            out30.append({**ref30[k], "score": sc_v, "_has_abn": True})
            out80.append({**ref80[k], "score": sc_v, "_has_abn": True})
        else:
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            base = {
                "buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]),
                "strategy": "4to5", "sid": "s_4to5", "tier": "4to5_SJ114_7f_DtDefer", "score": sc_v,
                "is_untrig": False, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": float(r["open_pct"]),
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True,
            }
            out30.append({**base, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
            out80.append({**base, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})
    return _enrich_new_rows(out30, prev_m, dm, abn_cache), _enrich_new_rows(out80, prev_m, dm, abn_cache)
