#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_r9_freeze.py — R9 Final IS+VAL (<=2025-06-30) Ablations, Monotonicity & Architecture Lock.

ZERO VAULT PEEK: loads strictly w7c_iv_* caches (<= 2025-06-30).
Freezes all finalist architectures into _cache/r9_frozen_architectures.json before R10.
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from w7c_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO,
    compute_6bin_mono, gcol, pwl, rss_mb,
)
from w7c_engine import build_ent_queue_from_df, run_w7c_sim
from step2b_diagnose_and_refine_iv import load_iv_lean, eval_fast
from step1_factor_atlas_200plus import _compute_fwd_ao_ret
import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    hub, siphon, slim_ctx, tags, dfs, w6b, cm20, erbo, w6a = load_iv_lean()
    specs = r89.get_wave5_term_specs()

    is20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(float)
    lhasa10 = pwl(gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_l20"] = dfs["S2"]["sc_2b"] + np.where(is20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    s1_dm_t = specs["S1_DM_Sp2Reg"]["terms"]
    s2_soft_t = specs["S2_L20_DM_Soft"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    w6b_pol_strict = w6b_b_ok & (gcol(w6b, "pol_any_amp") > 0.5)
    cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5) & (gcol(cm20,"mr_max_b08_2d")>=1.0)
    eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)

    q_cache: dict[tuple[float, int, int, int, float], dict] = {}
    def _get_q(pol_w: float, atom_s2: int, s1_dm: int, fb_pol_only: int, wm: float) -> dict:
        k = (pol_w, atom_s2, s1_dm, fb_pol_only, wm)
        if k in q_cache:
            return q_cache[k]
        s1_sc = sim_e.apply_pure_demine(dfs["S1"], "sc_orig", s1_dm_t, wm) if s1_dm else gcol(dfs["S1"], "sc_orig")
        s2_sc = sim_e.apply_pure_demine(dfs["S2"], "sc_l20", s2_soft_t, wm)
        if atom_s2:
            s2_sc = s2_sc + wm * (
                pwl(gcol(dfs["S2"], "d2_hr30_t", 1.3), [0.85, 1.30, 1.75], [-0.25, 0.0, 0.25])
                - pwl(gcol(dfs["S2"], "thm_m1x_lb3_1d", 0.0), [1.5, 3.5], [0.0, 0.35])
            )
        s2_sc = s2_sc + wm * (pol_w * 1.5 * gcol(dfs["S2"], "pol_sw2_amp"))
        s3_sc = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm) + wm * (pol_w * 3.0 * gcol(dfs["S3"], "pol_sw2_amp"))
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm)
        w6b_sc = gcol(w6b, "sc_w6b_B") + wm * (pol_w * 5.0 * gcol(w6b, "pol_any_amp"))
        cm_sc = gcol(cm20, "sc_w4b_cm20_h4_c5") + wm * (pol_w * 1.5 * gcol(cm20, "pol_any_amp"))
        eb_sc = gcol(erbo, "sc_w4b_erbo_base") + wm * (pol_w * 1.5 * gcol(erbo, "pol_any_amp"))

        dfs["S1"]["_u"] = 90.0 + (s1_sc - 125.0) * 1.2
        dfs["S4"]["_u"] = 84.0 + (s4_sc - 118.0) * 1.0
        dfs["S3"]["_u"] = 76.0 + (s3_sc - 118.0) * 1.5
        dfs["S2"]["_u"] = 68.0 + (s2_sc - 91.0) * 1.8
        w6b["_u"] = 66.0 + (w6b_sc - 75.0) * 1.1

        dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
        w6b["_sc"], cm20["_sc"], erbo["_sc"] = w6b_sc, cm_sc, eb_sc
        fb_m = w6b_pol_strict if fb_pol_only else w6b_b_ok
        q = {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "_sc", 120.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc", 88.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_sc", 68.0, "sig_date", 2, extra_filter=fb_m, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_sc", 83.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, end_cutoff=VAL_HI),
            "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "_sc", 87.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, end_cutoff=VAL_HI),
        }
        q_cache[k] = q
        return q

    def _bld_p1():
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "sc_2b", 88.0, "date", 1, "tie_orig", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "sc_orig", 115.0, "date", 1, tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "sc_2b", 115.0, "date", 1, is_s4=True, tags=tags, end_cutoff=VAL_HI),
        }

    harv = {"mode": "W5_T2_HARV_ONLY"}

    # 1. Arch E Pure Component Ablation (IS+VAL) + Arch C Hold Matrix
    print("=== ARCH E ABLATION (IS+VAL) ===")
    abl_specs = [
        ("E0_PureDualCore_FB_S3_Only", (0.0,0,0,0), ("S3","W6B"), {"S3":10,"W6B":6}, {"S3":118.0,"W6B":74.0}, "PRIO", ("S3","W6B"), (), 0, {"mode":"W5_T2_HARV_ONLY"}, 0, ()),
        ("E2a_PureDualCore_PolAmp_NoS1", (1.0,0,0,1), ("S3","W6B"), {"S3":10,"W6B":5}, {"S3":118.0,"W6B":76.0}, "PRIO", ("S3","W6B"), (), 0, {"mode":"W5_T2_HARV_ONLY"}, 3, ("S3","W6B")),
        ("E2b_DualCore_S4_PolAmp_NoS1", (1.0,0,0,1), ("S3","W6B","S4"), {"S3":10,"W6B":5,"S4":20}, {"S3":118.0,"W6B":76.0,"S4":118.0}, "PRIO", ("S3","W6B","S4"), (), 0, {"mode":"W5_T2_HARV_ONLY"}, 3, ("S3","W6B")),
        ("E_RepS2_S1_S3_FB_S4", (1.0,0,0,1), ("S1","S3","W6B","S4"), {"S1":15,"S3":10,"W6B":5,"S4":20}, {"S1":125.0,"S3":118.0,"W6B":76.0,"S4":118.0}, "PRIO", ("S1","S3","W6B","S4"), (), 0, {"mode":"W5_T2_HARV_ONLY"}, 3, ("S1","S3","W6B")),
    ]
    abl_out = {}
    for nm, qk, fams, holds, thrs, arb, prio, idl, fl, ecfg, pe, zte in abl_specs:
        r = eval_fast(hub, siphon, slim_ctx, lambda wm, _qk=qk: _get_q(*_qk, wm), fams, holds, thrs, arb, prio, idl, fl, ecfg, pe, zte, True)
        abl_out[nm] = {k: v for k, v in r.items() if k != "res0"}
        print(f"  {nm:32s} | IS={r['is']:5.2f} VAL={r['val']:5.2f} IV={r['iv']:6.2f} | med15={r['med15']:6.2f} min15={r['min15']:5.2f} | mdd={r['mdd']:6.2f}% | {r['counts']}")

    print("\n=== ARCH C HOLD-PERIOD MATRIX (IS+VAL, W5_T2_HARV_ONLY + ZTE) ===")
    hold_matrix = []
    q_c0 = _get_q(0.0, 0, 0, 0, 1.0)
    for h1, h2, h3, h4 in [(15,10,10,20),(15,10,10,15),(15,10,10,12),(15,10,10,10),(15,8,10,20),(15,8,8,15),(12,8,8,15),(10,10,10,20)]:
        r = run_w7c_sim(hub, siphon, q_c0, ("S1","S3","S2","S4"), IS_LO, VAL_HI, 30.0, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, {"S1":h1,"S3":h3,"S2":h2,"S4":h4}, "PRIO", ("S1","S3","S2","S4"), (), 0, harv, slim_ctx, 0, ("S1","S2","S3","S4"))
        mi, mv, miv = w3e.slice_7metrics(r, IS_LO, IS_HI), w3e.slice_7metrics(r, VAL_LO, VAL_HI, exclude_924=True), w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=True)
        row = {"holds": f"{h1}/{h2}/{h3}/{h4}", "is": mi["mult"], "val": mv["mult"], "iv": round(mi["mult"]*mv["mult"], 4), "mdd": miv["mdd_pct"], "n": miv["n"]}
        hold_matrix.append(row)
        print(f"  H(S1/S2/S3/S4)={row['holds']:11s} | IS={row['is']:5.2f} VAL={row['val']:5.2f} IV={row['iv']:6.2f} | mdd={row['mdd']:6.2f}% n={row['n']}")

    # 2. Freeze Locked Finalist Roster for R10 Blind Unboxing
    print("\n=== LOCKING R9 FINALIST ROSTER ===")
    roster_defs = [
        {"name": "P1_V34_Base", "arch": "BASE_P1", "mode": "P1", "qk": None, "fams": ["S1","S2","S3","S4"], "holds": {"S1":15,"S2":10,"S3":10,"S4":20}, "thrs": {"S1":125.0,"S2":91.0,"S3":118.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": {"mode":"FIXED"}, "pe": 0, "zte": []},
        {"name": "W5_C2d_Ref", "arch": "REF_W5", "mode": "Q", "qk": [0.0,0,0,0], "fams": ["S1","S3","S2","S4"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": harv, "pe": 0, "zte": []},
        {"name": "ArchA_Unified3Core_U", "arch": "Arch_A", "mode": "Q", "qk": [1.0,0,0,1], "fams": ["S1","S4","S3","S2","W6B"], "holds": {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":4}, "thrs": {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":78.0}, "arb": "UNIFIED_U", "prio": ["S1","S4","S3","S2","W6B"], "idl": [], "fl": 0, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","W6B"]},
        {"name": "ArchB_DualFreq_CM87_H3Fl4", "arch": "Arch_B", "mode": "Q", "qk": [0.0,0,0,0], "fams": ["S1","S3","S2","S4","CM20"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","CM20"], "idl": ["CM20"], "fl": 4, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4"]},
        {"name": "ArchB_CM87_S4H15", "arch": "Arch_B", "mode": "Q", "qk": [0.0,0,0,0], "fams": ["S1","S3","S2","S4","CM20"], "holds": {"S1":15,"S3":10,"S2":10,"S4":15,"CM20":3}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","CM20"], "idl": ["CM20"], "fl": 4, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4"]},
        {"name": "ArchB_DualFreq_EB91_H3Fl4", "arch": "Arch_B", "mode": "Q", "qk": [0.0,0,0,0], "fams": ["S1","S3","S2","S4","ERBO"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20,"ERBO":3}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"ERBO":91.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","ERBO"], "idl": ["ERBO"], "fl": 4, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4"]},
        {"name": "ArchC_HarvOnly_AllZTE", "arch": "Arch_C", "mode": "Q", "qk": [0.0,0,0,0], "fams": ["S1","S3","S2","S4"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4"]},
        {"name": "ArchC_S4H15_HarvZTE", "arch": "Arch_C", "mode": "Q", "qk": [0.0,0,0,0], "fams": ["S1","S3","S2","S4"], "holds": {"S1":15,"S3":10,"S2":10,"S4":15}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4"]},
        {"name": "ArchC_PolExt3_HarvZTE", "arch": "Arch_C", "mode": "Q", "qk": [0.0,0,0,0], "fams": ["S1","S3","S2","S4"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": harv, "pe": 3, "zte": ["S1","S2","S3","S4"]},
        {"name": "ArchD_AtomFusion_HR30_S1DM", "arch": "Arch_D", "mode": "Q", "qk": [0.0,1,1,0], "fams": ["S1","S3","S2","S4"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4"]},
        {"name": "ArchE1_PolAmp_FB78_H3Fl5", "arch": "Arch_E1", "mode": "Q", "qk": [1.0,0,0,1], "fams": ["S1","S3","S2","S4","W6B"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W6B"], "idl": ["W6B"], "fl": 5, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4","W6B"]},
        {"name": "ArchE_RepS2_NoS2_FB78", "arch": "Arch_E_RepS2", "mode": "Q", "qk": [1.0,0,0,1], "fams": ["S1","S3","W6B","S4"], "holds": {"S1":15,"S3":10,"W6B":5,"S4":20}, "thrs": {"S1":125.0,"S3":118.0,"W6B":78.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","W6B","S4"], "idl": [], "fl": 0, "ecfg": harv, "pe": 3, "zte": ["S1","S3","W6B"]},
        {"name": "ArchE2_PureAmp_NoS1_Abl", "arch": "Arch_E2", "mode": "Q", "qk": [1.0,0,0,1], "fams": ["S3","S2","S4","W6B"], "holds": {"S3":10,"S2":10,"S4":20,"W6B":5}, "thrs": {"S3":118.0,"S2":91.0,"S4":118.0,"W6B":76.0}, "arb": "PRIO", "prio": ["S3","W6B","S2","S4"], "idl": [], "fl": 0, "ecfg": harv, "pe": 3, "zte": ["S2","S3","W6B"]},
        {"name": "ArchE3_Hybrid_S1_127_FB78_CM87", "arch": "Arch_E3", "mode": "Q", "qk": [1.0,0,0,1], "fams": ["S1","S3","S2","S4","W6B","CM20"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3,"CM20":3}, "thrs": {"S1":127.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0,"CM20":87.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W6B","CM20"], "idl": ["W6B","CM20"], "fl": 4, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4","W6B"]},
        {"name": "ArchE_Syn_PolFB78_CM87_H3Fl4", "arch": "Arch_E_Syn", "mode": "Q", "qk": [1.0,0,0,1], "fams": ["S1","S3","S2","S4","W6B","CM20"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3,"CM20":3}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0,"CM20":87.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W6B","CM20"], "idl": ["W6B","CM20"], "fl": 4, "ecfg": harv, "pe": 0, "zte": ["S1","S2","S3","S4","W6B"]},
        {"name": "ArchE_Syn_PolExt3_FB78_CM87", "arch": "Arch_E_Rob", "mode": "Q", "qk": [1.0,0,0,1], "fams": ["S1","S3","S2","S4","W6B","CM20"], "holds": {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3,"CM20":3}, "thrs": {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0,"CM20":87.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W6B","CM20"], "idl": ["W6B","CM20"], "fl": 4, "ecfg": harv, "pe": 3, "zte": ["S1","S2","S3","S4","W6B"]},
    ]

    iv_records = []
    for d in roster_defs:
        bld = (lambda wm, _d=d: _bld_p1()) if d["mode"] == "P1" else (lambda wm, _d=d: _get_q(*_d["qk"], wm))
        r = eval_fast(hub, siphon, slim_ctx, bld, tuple(d["fams"]), d["holds"], d["thrs"], d["arb"], tuple(d["prio"]), tuple(d["idl"]), d["fl"], d["ecfg"], d["pe"], tuple(d["zte"]), d["mode"] != "P1")
        rec = {**d, **{k: v for k, v in r.items() if k != "res0"}}
        iv_records.append(rec)
        print(f"  {d['name']:32s} | IS={r['is']:5.2f} VAL={r['val']:5.2f} IV={r['iv']:6.2f} | med15={r['med15']:6.2f} min15={r['min15']:5.2f} | mdd={r['mdd']:6.2f}% | {r['counts']}")

    # 3. IS & VAL 6-Bin Monotonicity on Finalist Scorecards
    _get_q(1.0, 0, 0, 1, 1.0)
    mono = {}
    for fam, df_x, dcol, eoff, hd, mask in [
        ("S1", dfs["S1"], "date", 1, 15, np.ones(len(dfs["S1"]), bool)),
        ("S2_L20_DM_Soft", dfs["S2"], "date", 1, 10, np.ones(len(dfs["S2"]), bool)),
        ("S3_PS4_Pol", dfs["S3"], "date", 1, 10, np.ones(len(dfs["S3"]), bool)),
        ("S4_DM", dfs["S4"], "date", 1, 20, np.ones(len(dfs["S4"]), bool)),
        ("W6B_PolAmp", w6b, "sig_date", 2, 5, w6b_b_ok),
        ("CM20_DM", cm20, "sig_date", 1, 3, cm_g),
        ("ERBO_DM", erbo, "sig_date", 1, 3, eb_g),
    ]:
        sc_arr = gcol(df_x, "_sc")
        ret_arr = _compute_fwd_ao_ret(df_x, hub, dcol, "ticker", eoff, hd)
        dt_s = df_x[dcol].astype(str).str[:10]
        m_is = mask & (dt_s <= IS_HI) & np.isfinite(sc_arr) & np.isfinite(ret_arr)
        m_val = mask & (dt_s >= VAL_LO) & (dt_s <= VAL_HI) & (~((dt_s >= "2024-09-24") & (dt_s <= "2024-10-10"))) & np.isfinite(sc_arr) & np.isfinite(ret_arr)
        mono[fam] = {
            "is": compute_6bin_mono(sc_arr[m_is], ret_arr[m_is]),
            "val_ex924": compute_6bin_mono(sc_arr[m_val], ret_arr[m_val]),
        }

    out = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "iv_cutoff": VAL_HI, "ablation_arch_e": abl_out, "hold_matrix_arch_c": hold_matrix, "roster": iv_records, "monotonic": mono}
    with open(CACHE_DIR / "r9_frozen_architectures.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[R9 Frozen OK] -> {CACHE_DIR / 'r9_frozen_architectures.json'} | RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
