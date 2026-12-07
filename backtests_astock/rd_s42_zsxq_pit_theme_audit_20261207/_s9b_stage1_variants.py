#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s9b_stage1_variants.py — Clean Dual-Table (KPL + ZSXQ) variants for all 4 10cm ladder strategies."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from _s7b_common import CUTOFF
import _s9b_dual_lib as s9


def _fmt_ev(ev: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for ep in ("full_5y", "pre_cutoff", "last_2y", "y2025_2y", "y2026"):
        m = ev[ep]
        out[ep] = {
            "n": m["n"], "wr_pct": m["wr_pct"],
            "avg_30": m["avg_30bps_pct"], "avg_80": m["avg_80bps_pct"],
            "nav_30": m["nav_30bps"], "nav_80": m["nav_80bps"],
            "mdd_pct": m["mdd_pct"], "csi300_excess_pp": m["csi300_excess_pp"],
        }
    return out


def run_1to2_variants(b: dict[str, Any]) -> list[dict[str, Any]]:
    d12 = b["d12"]
    h, t = d12["df_h"], d12["df_tf"]
    pre_h = (h["d2_dt"] < CUTOFF).to_numpy(bool)
    pk_h, pz_h = h["pass_kpl"].to_numpy(bool), h["pass_zsxq"].to_numpy(bool)
    sk_h, sz_h = h["sc_kpl"].to_numpy(float), h["sc_zsxq"].to_numpy(float)
    spk_h, spz_h = h["sp_kpl"].to_numpy(float), h["sp_zsxq"].to_numpy(float)
    svo_k_h, svo_z_h = (h["sv_kpl"] - h["sc_kpl"]).to_numpy(float), (h["sv_zsxq"] - h["sc_zsxq"]).to_numpy(float)
    plk_h, plz_h = h["plate_kpl"].to_numpy(), h["plate_zsxq"].to_numpy()
    lk_h, lz_h = h["buy_open_lead_kpl"].to_numpy(float), h["buy_open_lead_zsxq"].to_numpy(float)
    thr_h, zr_h = h["thr_vec"].to_numpy(float), h["z_role"].to_numpy()

    pk_t, pz_t = t["pass_kpl"].to_numpy(bool), t["pass_zsxq"].to_numpy(bool)
    sk_t, sz_t = t["sc_kpl"].to_numpy(float), t["sc_zsxq"].to_numpy(float)
    spk_t, spz_t = t["sp_kpl"].to_numpy(float), t["sp_zsxq"].to_numpy(float)
    svo_k_t, svo_z_t = (t["sv_kpl"] - t["sc_kpl"]).to_numpy(float), (t["sv_zsxq"] - t["sc_zsxq"]).to_numpy(float)
    plk_t, plz_t = t["plate_kpl"].to_numpy(), t["plate_zsxq"].to_numpy()
    lk_t, lz_t = t["open_lead_kpl"].to_numpy(float), t["open_lead_zsxq"].to_numpy(float)
    thr_t, zr_t = t["thr_vec"].to_numpy(float), t["z_role"].to_numpy()

    def _w_masks(wk: float):
        scm_h, spm_h = wk * sk_h + (1.0 - wk) * sz_h, wk * spk_h + (1.0 - wk) * spz_h
        mt1_h = h["pur_all_flag"].to_numpy(bool) & (spm_h >= 45.0) & (scm_h >= thr_h)
        mmon_h = h["mon_all_flag"].to_numpy(bool) & (spm_h >= 38.0) & (scm_h >= thr_h)
        mh_post = (mt1_h | mmon_h | h["m_t2_kpl"].to_numpy(bool) | h["fb_dom_kpl"].to_numpy(bool)) & (~h["struct_blk_kpl"].to_numpy(bool))
        mh = np.where(pre_h, pk_h, mh_post)
        scm_t, spm_t = wk * sk_t + (1.0 - wk) * sz_t, wk * spk_t + (1.0 - wk) * spz_t
        gate_t = t["common_ok_kpl"].to_numpy(bool) & t["purifier_ok_kpl"].to_numpy(bool) & t["pass_l3_kpl"].to_numpy(bool) & t["pass_nd_kpl"].to_numpy(bool)
        mt1_t = gate_t & t["o_ok"].to_numpy(bool) & (spm_t >= 45.0) & (scm_t >= thr_t)
        mmon_t = gate_t & t["is_monday"].to_numpy(bool) & t["open_pct"].between(0.015, 0.090).to_numpy(bool) & (spm_t >= 38.0) & (scm_t >= thr_t)
        mt = mt1_t | mmon_t | (pk_t & (~t["passed_v18_kpl"].to_numpy(bool)))
        return mh, np.where(pre_h, sk_h, scm_h), np.where(pre_h, lk_h, wk * lk_h + (1.0 - wk) * lz_h), mt, scm_t, wk * lk_t + (1.0 - wk) * lz_t

    w70 = _w_masks(0.70)
    w50 = _w_masks(0.50)
    w100 = _w_masks(1.00)

    or_ab_h = np.where(pre_h, pk_h, pk_h | (pz_h & np.isin(zr_h, ["A_MainResonance", "B_PureCoreNonHot"])))
    or_ab_t = pk_t | (pz_t & np.isin(zr_t, ["A_MainResonance", "B_PureCoreNonHot"]))
    or_all_h = np.where(pre_h, pk_h, pk_h | pz_h)
    or_all_t = pk_t | pz_t

    and_d_h = np.where(pre_h, pk_h, pk_h & (~((sk_h < thr_h + 15.0) & (sz_h < thr_h) & (zr_h == "D_Scattered"))))
    and_d_t = pk_t & (~((sk_t < thr_t + 15.0) & (sz_t < thr_t) & (zr_t == "D_Scattered")))
    and_cd_h = np.where(pre_h, pk_h, pk_h & (~((sk_h < thr_h + 15.0) & (sz_h < thr_h) & np.isin(zr_h, ["D_Scattered", "C_SideConceptHype"]))))
    and_cd_t = pk_t & (~((sk_t < thr_t + 15.0) & (sz_t < thr_t) & np.isin(zr_t, ["D_Scattered", "C_SideConceptHype"])))

    role_bon_h = np.where(pre_h, 0.0, np.where(np.isin(zr_h, ["A_MainResonance", "B_PureCoreNonHot"]), 100.0, 0.0))
    role_bon_t = np.where(np.isin(zr_t, ["A_MainResonance", "B_PureCoreNonHot"]), 100.0, 0.0)

    specs = [
        ("M0_KPL_Base", pk_h, sk_h, svo_k_h, plk_h, sk_h, lk_h, pk_t, sk_t, svo_k_t, plk_t, sk_t, lk_t),
        ("M0_Check_W100", w100[0], w100[1], svo_k_h, plk_h, w100[1], w100[2], w100[3], w100[4], svo_k_t, plk_t, w100[4], w100[5]),
        ("M1_ZSXQ_Replace", pz_h, sz_h, svo_z_h, plz_h, sz_h, lz_h, pz_t, sz_t, svo_z_t, plz_t, sz_t, lz_t),
        ("F1a_Weighted_70_30", w70[0], w70[1], svo_k_h, plk_h, w70[1], w70[2], w70[3], w70[4], svo_k_t, plk_t, w70[4], w70[5]),
        ("F1b_Weighted_50_50", w50[0], w50[1], svo_k_h, plk_h, w50[1], w50[2], w50[3], w50[4], svo_k_t, plk_t, w50[4], w50[5]),
        ("F2a_OR_Union_AB", or_ab_h, np.where(pk_h, sk_h, sz_h), np.where(pk_h, svo_k_h, svo_z_h), np.where(pk_h, plk_h, plz_h), np.where(pk_h, sk_h, sz_h), np.where(pk_h, lk_h, lz_h),
         or_ab_t, np.where(pk_t, sk_t, sz_t), np.where(pk_t, svo_k_t, svo_z_t), np.where(pk_t, plk_t, plz_t), np.where(pk_t, sk_t, sz_t), np.where(pk_t, lk_t, lz_t)),
        ("F2b_OR_Union_All", or_all_h, np.where(pk_h, sk_h, sz_h), np.where(pk_h, svo_k_h, svo_z_h), np.where(pk_h, plk_h, plz_h), np.where(pk_h, sk_h, sz_h), np.where(pk_h, lk_h, lz_h),
         or_all_t, np.where(pk_t, sk_t, sz_t), np.where(pk_t, svo_k_t, svo_z_t), np.where(pk_t, plk_t, plz_t), np.where(pk_t, sk_t, sz_t), np.where(pk_t, lk_t, lz_t)),
        ("F3a_AND_Confirm_D", and_d_h, sk_h, svo_k_h, plk_h, sk_h, lk_h, and_d_t, sk_t, svo_k_t, plk_t, sk_t, lk_t),
        ("F3b_AND_Confirm_CD", and_cd_h, sk_h, svo_k_h, plk_h, sk_h, lk_h, and_cd_t, sk_t, svo_k_t, plk_t, sk_t, lk_t),
        ("F4a_Dual_Tiebreak_70_30", pk_h, np.where(pre_h, sk_h, sk_h + 0.3 * sz_h), svo_k_h, plk_h, sk_h, lk_h, pk_t, sk_t + 0.3 * sz_t, svo_k_t, plk_t, sk_t, lk_t),
        ("F4b_Dual_Tiebreak_RoleAB", pk_h, sk_h + role_bon_h, svo_k_h, plk_h, sk_h, lk_h, pk_t, sk_t + role_bon_t, svo_k_t, plk_t, sk_t, lk_t),
    ]
    out = []
    for nm, mh, sch, svh, plh, simh, ldh, mt, sct, svt, plt, simt, ldt in specs:
        r = s9.eval_1to2_dual(b, mh, sch, svh, plh, simh, mt, sct, svt, plt, simt, h_lead=ldh, t_lead=ldt)
        out.append({"strategy": "1to2", "variant": nm, "metrics": _fmt_ev(r["ev"])})
    return out


def run_2to3_variants(b: dict[str, Any]) -> list[dict[str, Any]]:
    d23 = b["d23"]
    oh, nh, ot, nt = d23["old_h"], d23["new_h"], d23["old_t"], d23["new_t"]
    pre_h = (d23["pref_meta"]["buy_date"] < CUTOFF).to_numpy(bool)
    bm_h = d23["hist_bmask"]
    sko_h = d23["hist_base_o"] + d23["hist_ml_d"]
    szn_h = sko_h - oh["ppts"] + nh["ppts"]
    pko_h, pzn_h = oh["psz"], nh["psz"]

    sko_t = np.array([x["raw_sc"] for x in d23["tf_cands"]], float)
    szn_t = sko_t - ot["ppts"] + nt["ppts"]
    rpass_t = np.array([x["raw_passed"] for x in d23["tf_cands"]], bool)
    npsz_t = np.array([x["nonpsz_ok"] for x in d23["tf_cands"]], bool)
    pko_t = np.array([x["raw_psz"] for x in d23["tf_cands"]], int)
    pzn_t = nt["psz"]
    plo_t = np.array([x["raw_plate"] for x in d23["tf_cands"]])

    pass_k_h = bm_h & (pko_h < 15) & (sko_h >= 90.0)
    pass_z_h = bm_h & (pzn_h < 15) & (szn_h >= 90.0)
    pass_k_t = rpass_t & (sko_t >= 90.0)
    pass_z_t = npsz_t & (pzn_t < 15) & (szn_t >= 90.0)

    def _decrowd(use_p21: str):
        ep_h, ep_t = np.minimum(pko_h, pzn_h), np.minimum(pko_t, pzn_t)
        e24_h, e24_t = np.maximum(oh["p2_4"], nh["p2_4"]), np.maximum(ot["p2_4"], nt["p2_4"])
        if use_p21 == "none":
            e21_h, e21_t = oh["p2_1"], ot["p2_1"]
        elif use_p21 == "max":
            e21_h, e21_t = np.maximum(oh["p2_1"], nh["p2_1"]), np.maximum(ot["p2_1"], nt["p2_1"])
        else:
            e21_h = np.where((oh["p2_1"] == -10.0) & (nh["p2_1"] > -10.0), 0.0, oh["p2_1"])
            e21_t = np.where((ot["p2_1"] == -10.0) & (nt["p2_1"] > -10.0), 0.0, ot["p2_1"])
        sh = np.where(pre_h, sko_h, sko_h - oh["p2_4"] + e24_h - oh["p2_1"] + e21_h)
        st = sko_t - ot["p2_4"] + e24_t - ot["p2_1"] + e21_t
        mh = np.where(pre_h, pass_k_h, bm_h & (ep_h < 15) & (sh >= 90.0))
        mt = npsz_t & (ep_t < 15) & (st >= 90.0)
        return mh, sh, np.where(pre_h, pko_h, ep_h), mt, st, ep_t

    f2a, f2b, f2c = _decrowd("none"), _decrowd("max"), _decrowd("nohot")
    minpz_h, minpz_t = np.minimum(pko_h, pzn_h), np.minimum(pko_t, pzn_t)
    w50_h, w50_t = np.where(pre_h, sko_h, 0.5 * sko_h + 0.5 * szn_h), 0.5 * sko_t + 0.5 * szn_t
    w70_h, w70_t = np.where(pre_h, sko_h, 0.7 * sko_h + 0.3 * szn_h), 0.7 * sko_t + 0.3 * szn_t

    or84_h = np.where(pre_h, pass_k_h, pass_k_h | (pass_z_h & (sko_h >= 84.0)))
    or84_t = pass_k_t | (pass_z_t & (sko_t >= 84.0))
    or_all_h = np.where(pre_h, pass_k_h, pass_k_h | pass_z_h)
    or_all_t = pass_k_t | pass_z_t

    specs = [
        ("M0_KPL_Base", pass_k_h, sko_h, pko_h, oh["plate"], pass_k_t, sko_t, pko_t, plo_t),
        ("M1_ZSXQ_Replace", pass_z_h, szn_h, pzn_h, nh["plate"], pass_z_t, szn_t, pzn_t, nt["plate"]),
        ("F1a_Weighted_50_50", bm_h & (pko_h < 15) & (w50_h >= 90.0), w50_h, pko_h, oh["plate"], rpass_t & (w50_t >= 90.0), w50_t, pko_t, plo_t),
        ("F1b_Weighted_70_30", bm_h & (pko_h < 15) & (w70_h >= 90.0), w70_h, pko_h, oh["plate"], rpass_t & (w70_t >= 90.0), w70_t, pko_t, plo_t),
        ("F1c_Weighted_50_50_minpsz", bm_h & (minpz_h < 15) & (w50_h >= 90.0), w50_h, minpz_h, oh["plate"], npsz_t & (minpz_t < 15) & (w50_t >= 90.0), w50_t, minpz_t, plo_t),
        ("F2a_Decrowd_psz_p24", f2a[0], f2a[1], f2a[2], oh["plate"], f2a[3], f2a[4], f2a[5], plo_t),
        ("F2b_Surgical_Decrowd_Only", f2b[0], f2b[1], f2b[2], oh["plate"], f2b[3], f2b[4], f2b[5], plo_t),
        ("F2c_Decrowd_nohot_p24", f2c[0], f2c[1], f2c[2], oh["plate"], f2c[3], f2c[4], f2c[5], plo_t),
        ("F3a_OR_Union_Strict84", or84_h, np.where(pass_k_h, sko_h, szn_h), np.where(pass_k_h, pko_h, pzn_h), np.where(pass_k_h, oh["plate"], nh["plate"]),
         or84_t, np.where(pass_k_t, sko_t, szn_t), np.where(pass_k_t, pko_t, pzn_t), np.where(pass_k_t, plo_t, nt["plate"])),
        ("F3b_OR_Union_All", or_all_h, np.where(pass_k_h, sko_h, szn_h), np.where(pass_k_h, pko_h, pzn_h), np.where(pass_k_h, oh["plate"], nh["plate"]),
         or_all_t, np.where(pass_k_t, sko_t, szn_t), np.where(pass_k_t, pko_t, pzn_t), np.where(pass_k_t, plo_t, nt["plate"])),
        ("F4_Dual_Tiebreak", pass_k_h, np.where(pre_h, sko_h, sko_h + szn_h), pko_h, oh["plate"], pass_k_t, sko_t + szn_t, pko_t, plo_t),
    ]
    out = []
    for nm, mh, sh, pzh, plh, mt, st, pzt, plt in specs:
        r = s9.eval_2to3_dual(b, mh, sh, pzh, plh, mt, st, pzt, plt)
        out.append({"strategy": "2to3", "variant": nm, "metrics": _fmt_ev(r["ev"])})
    return out


def run_3to4_variants(b: dict[str, Any]) -> list[dict[str, Any]]:
    d34 = b["d34"]
    h, t = d34["df_h"], d34["df_tf"]
    pre_h = (h["dt"] < CUTOFF).to_numpy(bool)
    sk, sz = h["sc_kpl"].to_numpy(float), h["sc_zsxq"].to_numpy(float)
    ek, ez = h["p_elo_kpl"].to_numpy(float), h["p_elo_zsxq"].to_numpy(float)
    pk, pz = h["plate_kpl"].to_numpy(), h["plate_zsxq"].to_numpy()
    zr = h["z_role"].to_numpy()
    base_no_elo = sk - np.where(ek >= 115.0, 3.0, 0.0)
    sc_emax = np.where(pre_h, sk, base_no_elo + np.where(np.maximum(ek, ez) >= 115.0, 3.0, 0.0))
    sc_emin = np.where(pre_h, sk, base_no_elo + np.where(np.minimum(ek, ez) >= 115.0, 3.0, 0.0))
    sc_eavg = np.where(pre_h, sk, base_no_elo + np.where(0.5 * (ek + ez) >= 115.0, 3.0, 0.0))
    sc_w50 = np.where(pre_h, sk, 0.5 * sk + 0.5 * sz)
    sc_w70 = np.where(pre_h, sk, 0.7 * sk + 0.3 * sz)
    ce_bon = np.where(pre_h, 0.0, np.where(np.isin(zr, ["C_SideConceptHype", "E_ZeroZSXQ"]), 4.0, np.where(zr == "A_MainResonance", -4.0, 0.0)))
    tie_bon = np.where(pre_h, 0.0, np.where(np.isin(zr, ["C_SideConceptHype", "E_ZeroZSXQ"]), 50.0, np.where(zr == "A_MainResonance", -50.0, 0.0)))

    # Check TF safety (none >= 90 under any 3to4 variant)
    if not t.empty:
        t_sk, t_sz = t["sc_kpl"].to_numpy(float), t["sc_zsxq"].to_numpy(float)
        t_zr = t["z_role"].to_numpy()
        t_ce = np.where(np.isin(t_zr, ["C_SideConceptHype", "E_ZeroZSXQ"]), 4.0, np.where(t_zr == "A_MainResonance", -4.0, 0.0))
        t_ok = t["passed_skeleton"].to_numpy(bool)
        assert not np.any(t_ok & (np.maximum.reduce([t_sk, t_sz, t_sk + t_ce]) >= 90.0)), "3to4 TF candidate reached >= 90!"

    specs = [
        ("M0_KPL_Base", sk >= 90.0, sk, pk, "kpl"),
        ("M1_ZSXQ_Replace", sz >= 90.0, sz, pz, "zsxq"),
        ("F1a_Weighted_50_50", sc_w50 >= 90.0, sc_w50, pk, "avg"),
        ("F1b_Weighted_70_30", sc_w70 >= 90.0, sc_w70, pk, "avg"),
        ("F2a_Dual_Elo_Max", sc_emax >= 90.0, sc_emax, pk, "max"),
        ("F2b_Dual_Elo_Min", sc_emin >= 90.0, sc_emin, pk, "min"),
        ("F2c_Dual_Elo_Avg", sc_eavg >= 90.0, sc_eavg, pk, "avg"),
        ("F2d_Exit_ZSXQ_Only", sk >= 90.0, sk, pk, "zsxq"),
        ("F2e_Exit_Max_Only", sk >= 90.0, sk, pk, "max"),
        ("F3a_Role_Tiebreak_CE", sk >= 90.0, sk + tie_bon, pk, "kpl"),
        ("F3b_Role_Drop_A", (sk >= 90.0) & (pre_h | (zr != "A_MainResonance")), sk, pk, "kpl"),
        ("F3c_Role_Bonus_CE_4", (sk + ce_bon) >= 90.0, sk + ce_bon, pk, "kpl"),
        ("F4_OR_Union", (sk >= 90.0) | (sz >= 90.0), np.maximum(sk, sz), pk, "avg"),
    ]
    return [{"strategy": "3to4", "variant": nm, "metrics": _fmt_ev(s9.eval_3to4_dual(b, mk, sc, pl, em)["ev"])} for nm, mk, sc, pl, em in specs]


def run_4to5_variants(b: dict[str, Any]) -> list[dict[str, Any]]:
    d45 = b["d45"]
    h, t = d45["df_h"], d45["df_tf"]
    pre_h = (h["dt"] < CUTOFF).to_numpy(bool)
    sk_h, sz_h = h["sc_kpl"].to_numpy(float), h["sc_zsxq"].to_numpy(float)
    b_h, zr_h = h["base_sc_no_p3b"].to_numpy(float), h["z_role"].to_numpy()
    p3k_h, p3z_h = h["p3b_kpl"].to_numpy(int), h["p3b_zsxq"].to_numpy(int)

    sk_t, sz_t = t["sc_kpl"].to_numpy(float), t["sc_zsxq"].to_numpy(float)
    gt_t, zr_t = t["gate_ok"].to_numpy(bool), t["z_role"].to_numpy()
    b_t = sk_t - t["pen_kpl"].to_numpy(float)
    p3k_t, p3z_t = t["p3b_kpl"].to_numpy(int), t["p3b_zsxq"].to_numpy(int)

    p3min_h = np.where(pre_h, sk_h, b_h + np.where(np.minimum(p3k_h, p3z_h) >= 1, -6.0, 0.0))
    p3max_h = np.where(pre_h, sk_h, b_h + np.where(np.maximum(p3k_h, p3z_h) >= 1, -6.0, 0.0))
    p3min_t = b_t + np.where(np.minimum(p3k_t, p3z_t) >= 1, -6.0, 0.0)
    p3max_t = b_t + np.where(np.maximum(p3k_t, p3z_t) >= 1, -6.0, 0.0)

    w50_h, w50_t = np.where(pre_h, sk_h, 0.5 * sk_h + 0.5 * sz_h), 0.5 * sk_t + 0.5 * sz_t
    w70_h, w70_t = np.where(pre_h, sk_h, 0.7 * sk_h + 0.3 * sz_h), 0.7 * sk_t + 0.3 * sz_t
    ce_h = np.where(pre_h, 0.0, np.where(np.isin(zr_h, ["C_SideConceptHype", "E_ZeroZSXQ"]), 4.0, np.where(zr_h == "A_MainResonance", -4.0, 0.0)))
    ce_t = np.where(np.isin(zr_t, ["C_SideConceptHype", "E_ZeroZSXQ"]), 4.0, np.where(zr_t == "A_MainResonance", -4.0, 0.0))
    tie_h = np.where(pre_h, 0.0, np.where(np.isin(zr_h, ["C_SideConceptHype", "E_ZeroZSXQ"]), 50.0, np.where(zr_h == "A_MainResonance", -50.0, 0.0)))
    tie_t = np.where(np.isin(zr_t, ["C_SideConceptHype", "E_ZeroZSXQ"]), 50.0, np.where(zr_t == "A_MainResonance", -50.0, 0.0))

    specs = [
        ("M0_KPL_Base", sk_h >= 114.0, sk_h, gt_t & (sk_t >= 114.0), sk_t),
        ("M1_ZSXQ_Replace", sz_h >= 114.0, sz_h, gt_t & (sz_t >= 114.0), sz_t),
        ("F1a_Weighted_50_50", w50_h >= 114.0, w50_h, gt_t & (w50_t >= 114.0), w50_t),
        ("F1b_Weighted_70_30", w70_h >= 114.0, w70_h, gt_t & (w70_t >= 114.0), w70_t),
        ("F2a_Dual_p3b_Min", p3min_h >= 114.0, p3min_h, gt_t & (p3min_t >= 114.0), p3min_t),
        ("F2b_Dual_p3b_Max", p3max_h >= 114.0, p3max_h, gt_t & (p3max_t >= 114.0), p3max_t),
        ("F3a_Role_Tiebreak_CE", sk_h >= 114.0, sk_h + tie_h, gt_t & (sk_t >= 114.0), sk_t + tie_t),
        ("F3b_Role_Drop_A", (sk_h >= 114.0) & (pre_h | (zr_h != "A_MainResonance")), sk_h, gt_t & (sk_t >= 114.0) & (zr_t != "A_MainResonance"), sk_t),
        ("F3c_Role_Bonus_CE_4", (sk_h + ce_h) >= 114.0, sk_h + ce_h, gt_t & ((sk_t + ce_t) >= 114.0), sk_t + ce_t),
        ("F4_OR_Union", (sk_h >= 114.0) | (sz_h >= 114.0), np.maximum(sk_h, sz_h), gt_t & ((sk_t >= 114.0) | (sz_t >= 114.0)), np.maximum(sk_t, sz_t)),
    ]
    return [{"strategy": "4to5", "variant": nm, "metrics": _fmt_ev(s9.eval_4to5_dual(b, mh, sh, mt, st)["ev"])} for nm, mh, sh, mt, st in specs]


def run_all_stage1(b: dict[str, Any]) -> list[dict[str, Any]]:
    return run_1to2_variants(b) + run_2to3_variants(b) + run_3to4_variants(b) + run_4to5_variants(b)


if __name__ == "__main__":
    bundle = s9.build_or_load_dual_cache(force=False)
    res = run_all_stage1(bundle)
    m0_by_s = {r["strategy"]: r["metrics"] for r in res if r["variant"] == "M0_KPL_Base"}
    for st in ("1to2", "2to3", "3to4", "4to5"):
        print(f"\n=== {st} ===")
        m0 = m0_by_s[st]
        for r in res:
            if r["strategy"] != st:
                continue
            m = r["metrics"]
            assert m["pre_cutoff"] == m0["pre_cutoff"], f"Pre-cutoff drift on {st} {r['variant']}"
            d25, d26, d2y, d5y = m["y2025_2y"], m["y2026"], m["last_2y"], m["full_5y"]
            dual_pos = (d25["nav_80"] > m0["y2025_2y"]["nav_80"] + 1e-6) and (d26["nav_80"] > m0["y2026"]["nav_80"] + 1e-6)
            tag = " [DUAL-POS]" if dual_pos else ""
            print(
                f"  {r['variant']:26s} | 25: {d25['n']:2d}t WR{d25['wr_pct']:5.1f}% {d25['nav_80']:6.2f}x | "
                f"26: {d26['n']:2d}t WR{d26['wr_pct']:5.1f}% {d26['nav_80']:6.2f}x | "
                f"2Y: {d2y['n']:2d}t {d2y['nav_80']:6.2f}x | 5Y: {d5y['n']:3d}t {d5y['nav_30']:6.2f}x/{d5y['nav_80']:6.2f}x{tag}"
            )
