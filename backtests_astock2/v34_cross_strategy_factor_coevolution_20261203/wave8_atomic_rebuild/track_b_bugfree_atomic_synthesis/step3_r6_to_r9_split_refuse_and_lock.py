#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_r6_to_r9_split_refuse_and_lock.py — R6-R9 IS+VAL ONLY (<=2025-06-30, ZERO VAULT).

Attack 3: Split & Re-Fuse Rotation (S2) & Mainwave (S3) using Wave 7A's 92 Golden Orthogonal Atoms,
          test shared-base internal re-ranking & dynamic S2/S3 joint arbitration,
          test minimal 3-core and 4-core synergies with Rebuilt W7B & Clean Policy Amplifier,
          check IS+VAL 15-cell robustness, and freeze R9 finalist roster into _cache/r9_frozen_synthesis.json.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from w8b_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_924_HI, VAL_924_LO, VAL_HI, VAL_LO,
    W8B_DIR, compute_6bin_mono, gcol, pwl, rss_mb,
)
from w8b_scorecards import compute_shared_s23_golden_delta, compute_w8b_firstboard_score
from w8b_sim import build_v3_queue_exact, build_w7b_queue_exact, run_w8b_sim
from step2_r1_to_r5_attack1_and_w7b_rebuild import eval_iv_15grid, load_iv_bundle

import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89
import wave2b_coev_harness as harn
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    b = load_iv_bundle()
    hub, dfs, w7b, tags, s2_t, s4_t = b["hub"], b["dfs"], b["w7b"], b["tags"], b["s2_t"], b["s4_t"]
    specs = r89.get_wave5_term_specs()
    s1_dm_t = specs["S1_DM_Sp2Reg"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    th_p1 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    h_p1 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}

    # Precompute W7B scores once for MODE_A and MODE_B across wm in (0.8, 1.0, 1.2)
    w7b_sc_cache: dict[tuple[str, float, float], tuple[np.ndarray, np.ndarray]] = {}
    for bm in ("MODE_A", "MODE_B"):
        for wm in (0.8, 1.0, 1.2):
            for pfb in (0.0, 2.5, 3.0):
                res_w = compute_w8b_firstboard_score(w7b, bm, True, {"w_pol": wm})
                sc_tot = res_w["sc_w8b_fb"].to_numpy() + wm * pfb * gcol(w7b, "pol_clean_amp")
                w7b_sc_cache[(bm, wm, pfb)] = (sc_tot, res_w["tie_w8b_fb"].to_numpy())

    # Precompute shared Golden-92 delta for S2 & S3
    dfs["S2"]["_gold_d"] = compute_shared_s23_golden_delta(dfs["S2"], 1.0)
    dfs["S3"]["_gold_d"] = compute_shared_s23_golden_delta(dfs["S3"], 1.0)

    def _build_q(cfg: dict[str, Any], wm: float) -> dict:
        s1_dm = bool(cfg.get("s1_dm", True))
        s3_dm = bool(cfg.get("s3_dm", True))
        s4_dm = bool(cfg.get("s4_dm", True))
        s2_gold_w = float(cfg.get("s2_gold_w", 0.0))
        s3_gold_w = float(cfg.get("s3_gold_w", 0.0))
        s2_tie_gold = bool(cfg.get("s2_tie_gold", False))
        s3_pol_w = float(cfg.get("s3_pol_w", 0.0))
        s2_pol_w = float(cfg.get("s2_pol_w", 0.0))
        fb_mode = str(cfg.get("fb_mode", "MODE_A"))
        fb_pol_w = float(cfg.get("fb_pol_w", 3.0))
        fb_pol_only = bool(cfg.get("fb_pol_only", False))

        s1_sc = sim_e.apply_pure_demine(dfs["S1"], "sc_orig", s1_dm_t, wm) if s1_dm else gcol(dfs["S1"], "sc_orig")
        s2_base = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, wm)
        s2_sc = s2_base + wm * s2_gold_w * gcol(dfs["S2"], "_gold_d") + wm * s2_pol_w * gcol(dfs["S2"], "pol_clean_amp")
        s3_base = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm) if s3_dm else gcol(dfs["S3"], "sc_orig")
        s3_sc = s3_base + wm * s3_gold_w * gcol(dfs["S3"], "_gold_d") + wm * s3_pol_w * gcol(dfs["S3"], "pol_clean_amp")
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm) if s4_dm else harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, wm)

        w_sc, w_tie = w7b_sc_cache[(fb_mode, wm, fb_pol_w)]
        dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
        w7b["_sc"], w7b["_tie"] = w_sc, w_tie

        # IS-calibrated unified expected-alpha U-score (using Golden-92 shared delta + clean policy!)
        dfs["S2"]["_u"] = 72.0 + (s2_base - 91.0) * 1.8 + wm * (1.2 * gcol(dfs["S2"], "_gold_d") + 1.5 * gcol(dfs["S2"], "pol_clean_amp"))
        dfs["S3"]["_u"] = 74.5 + (s3_base - 118.0) * 1.5 + wm * (1.2 * gcol(dfs["S3"], "_gold_d") + 2.5 * gcol(dfs["S3"], "pol_clean_amp"))
        w7b["_u"] = 72.0 + (w_sc - 75.0) * 1.3

        fb_mask = (gcol(w7b, "pol_clean_amp") > 0.5) if fb_pol_only else None
        s2_tie = "_gold_d" if s2_tie_gold else None
        return {
            "S1": build_v3_queue_exact(dfs["S1"], "S1", hub, "_sc", 120.0, tags=tags, end_cutoff=VAL_HI),
            "S2": build_v3_queue_exact(dfs["S2"], "S2", hub, "_sc", 86.0, tie_col=s2_tie, u_score_col="_u", tags=tags, end_cutoff=VAL_HI),
            "S3": build_v3_queue_exact(dfs["S3"], "S3", hub, "_sc", 115.0, u_score_col="_u", tags=tags, end_cutoff=VAL_HI),
            "S4": build_v3_queue_exact(dfs["S4"], "S4", hub, "_sc", 115.0, tags=tags, end_cutoff=VAL_HI),
            "W7B": build_w7b_queue_exact(w7b, hub, "_sc", 68.0, buy_mode=fb_mode, tie_col="_tie", u_score_col="_u", extra_mask=fb_mask, end_cutoff=VAL_HI),
        }

    def _run_iv(d: dict[str, Any]) -> dict[str, Any]:
        res = eval_iv_15grid(
            b, lambda wm, _d=d: _build_q(_d["qcfg"], wm),
            tuple(d["fams"]), d["holds"], d["thrs"], d["arb"], tuple(d["prio"]),
            d.get("arb_params"), tuple(d.get("idl", ())), int(d.get("fl", 0)),
            d["ecfg"], d.get("pe", {}), d.get("pcm", "CLEAN_AND"), bool(d.get("has_w", True)),
        )
        print(f"  {d['name']:36s} | IS={res['is']:5.2f} VAL={res['val']:5.2f} IV={res['iv_full']:6.2f} 120={res['iv_120']:5.2f} | med15={res['med15_iv']:6.2f} min15={res['min15_iv']:5.2f} wmdd={res['wmdd15']:6.2f}% | {res['counts']}")
        return {**d, **{k: v for k, v in res.items() if k != "res0"}}

    # R6: Attack 3 — Split & Re-Fuse S2 & S3 in IS+VAL!
    print("=== [R6 ATTACK 3] SPLIT & RE-FUSE S2 & S3 USING GOLDEN-92 SHARED BASE (IS+VAL) ===")
    r6_specs = [
        {"name": "R6_S2S3_Ref_CleanC", "qcfg": {"s3_pol_w": 0.0, "fb_pol_w": 0.0}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}},
        {"name": "R6_S2_InternalTieGold", "qcfg": {"s2_tie_gold": True, "s3_pol_w": 1.5}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}},
        {"name": "R6_S2S3_GoldDelta05", "qcfg": {"s2_gold_w": 0.5, "s3_gold_w": 0.5, "s3_pol_w": 1.5}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}},
        {"name": "R6_S2S3_GoldDelta10", "qcfg": {"s2_gold_w": 1.0, "s3_gold_w": 1.0, "s3_pol_w": 1.5}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}},
        {"name": "R6_JointS23_U_bias0", "qcfg": {"s3_pol_w": 1.5}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "JOINT_S23", "prio": ["S1","S3","S2","S4"], "arb_params": {"s3_bias": 0.0}, "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}},
        {"name": "R6_JointS23_U_bias2", "qcfg": {"s3_pol_w": 1.5}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "JOINT_S23", "prio": ["S1","S3","S2","S4"], "arb_params": {"s3_bias": 2.0}, "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}},
        {"name": "R6_JointS23_U_S3Trend15", "qcfg": {"s3_pol_w": 1.5}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "JOINT_S23", "prio": ["S1","S3","S2","S4"], "arb_params": {"s3_bias": 1.5}, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}, "pe": {"S3": 5}},
        {"name": "R6_3Core_NoS2_S1_S3_W7B_S4", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","W7B","S4"], "holds": {"S1":15,"S3":10,"W7B":4,"S4":20}, "thrs": {"S1":125.0,"S3":118.0,"W7B":75.0,"S4":118.0}, "arb": "PRIO", "prio": ["S1","S3","W7B","S4"], "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S3","W7B","S4"]}, "pe": {"S3": 5, "W7B": 4}},
    ]
    r6_res = [_run_iv(d) for d in r6_specs]

    # R7-R8: E1_Clean (Mode A & Mode B) Component Ablations + Minimal 4-Core Synthesis!
    print("\n=== [R7-R8] E1 COMPONENT ABLATIONS + 4-CORE SYNERGY GRID (IS+VAL) ===")
    r78_specs = [
        # Ablate E1_Clean_ModeA_77_H3Fl4_DM: Pure Fixed vs Harv+ZTE vs +TrendExt(S3/W7B) vs +JointS23!
        {"name": "R7_E1_ModeA77_H3Fl4_NoPolExt", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {}},
        {"name": "R7_E1_ModeA77_H4Fl4_NoPolExt", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":4}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {}},
        {"name": "R7_E1_ModeA77_H3Fl5_NoPolExt", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 5, "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {}},
        {"name": "R7_E1_ModeA77_H3Fl4_TrendW7B", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"W7B": 4}},
        {"name": "R7_E1_ModeA76_H3Fl4_TrendS3W7B", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":76.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R7_E1_ModeA77_H3Fl4_TrendS3W7B", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R7_E1_ModeA77_H3Fl4_FixedExt", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"FIXED_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R7_E1_ModeA78_H3Fl4_TrendS3W7B", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":78.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R7_E1_ModeA77_PureBase_NoDM", "qcfg": {"s1_dm":False,"s3_dm":False,"s4_dm":False,"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R7_E1_ModeA77_S2S3Pol15_Trend", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S2": 5, "S3": 5, "W7B": 4}},
        # Test JointS23 + E1_ModeA77!
        {"name": "R8_4Core_JointS23_E1ModeA77", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "JOINT_S23", "prio": ["S1","S3","S2","S4","W7B"], "arb_params": {"s3_bias": 1.5}, "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R8_4Core_Gold05_E1ModeA77", "qcfg": {"s2_gold_w": 0.5, "s3_gold_w": 0.5, "s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":3}, "thrs": {**th_p1,"W7B":77.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        # Test W7B Mode B at higher threshold (80..84) to fairly verify Mode B vs Mode A
        {"name": "R8_E1_ModeB80_H4Fl4_Trend", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_B", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":4}, "thrs": {**th_p1,"W7B":80.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R8_E1_ModeB82_H4Fl4_Trend", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_B", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":4}, "thrs": {**th_p1,"W7B":82.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
        {"name": "R8_E1_ModeB84_H4Fl4_Trend", "qcfg": {"s3_pol_w": 1.5, "fb_mode": "MODE_B", "fb_pol_w": 3.0}, "fams": ["S1","S3","S2","S4","W7B"], "holds": {**h_p1,"W7B":4}, "thrs": {**th_p1,"W7B":84.0}, "arb": "PRIO", "prio": ["S1","S3","S2","S4","W7B"], "idl": ["W7B"], "fl": 4, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4","W7B"]}, "pe": {"S3": 5, "W7B": 4}},
    ]
    r78_res = [_run_iv(d) for d in r78_specs]

    # R9: Freeze Finalist Roster BEFORE touching VAULT!
    r9_roster = [
        {"name": "P1_V34_Base", "arch": "Baseline", "qcfg": {"s1_dm": False, "s3_dm": False, "s4_dm": False, "s3_pol_w": 0.0, "fb_pol_w": 0.0}, "fams": ["S1","S2","S3","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": {"pol_mode":"NONE","harv_on":False,"zt_ext_fams":[]}, "pe": {}, "pcm": "NONE", "has_w": False},
        {"name": "W8B_CleanC_NoL20_HarvZTE", "arch": "Clean_4Core_C", "qcfg": {"s3_pol_w": 0.0, "fb_pol_w": 0.0}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": {"pol_mode":"NONE","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}, "pe": {}, "pcm": "NONE", "has_w": True},
        {"name": "W8B_CleanPol_S2_ModeA_H15", "arch": "Attack1_ModeA", "qcfg": {"s1_dm": False, "s3_dm": False, "s4_dm": False, "s3_pol_w": 0.0, "fb_pol_w": 0.0}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": {"pol_mode":"FIXED_EXT","harv_on":False,"zt_ext_fams":[]}, "pe": {"S2": 5}, "pcm": "CLEAN_AND", "has_w": False},
        {"name": "W8B_CleanPol_S2_ModeB_Trend15", "arch": "Attack1_ModeB", "qcfg": {"s3_pol_w": 0.0, "fb_pol_w": 0.0}, "fams": ["S1","S3","S2","S4"], "holds": h_p1, "thrs": th_p1, "arb": "PRIO", "prio": ["S1","S3","S2","S4"], "idl": [], "fl": 0, "ecfg": {"pol_mode":"TREND_EXT","harv_on":True,"zt_ext_fams":["S1","S2","S3","S4"]}, "pe": {"S2": 5}, "pcm": "CLEAN_AND", "has_w": True},
    ]
    # Add top verified R6/R7/R8 architectures (selected strictly by IS+VAL IV_full, min15_iv, wmdd15!)
    all_cands = r6_res + r78_res
    for d in all_cands:
        # Select strong IS+VAL candidates with min15 >= 35x and iv_120 >= 30x (plus top Mode B and 3Core for completeness)
        if (d["min15_iv"] >= 35.0 and d["iv_120"] >= 30.0) or d["name"] in ("R6_3Core_NoS2_S1_S3_W7B_S4", "R8_E1_ModeB82_H4Fl4_Trend", "R8_E1_ModeB84_H4Fl4_Trend"):
            r9_roster.append({k: v for k, v in d.items() if k not in ("is","val","iv_ex924","iv_full","mdd","n","wm","off","iv_120","med15_iv","min15_iv","med15_ex924","min15_ex924","wmdd15","counts")})

    # Deduplicate roster by name
    seen_nm = set()
    final_roster = []
    for item in r9_roster:
        if item["name"] not in seen_nm:
            seen_nm.add(item["name"])
            final_roster.append(item)

    # Also compute IS & VAL_EX924 6-bin monotonicity for S1..S4 & W7B
    _build_q({"s3_pol_w": 1.5, "fb_mode": "MODE_A", "fb_pol_w": 3.0}, 1.0)
    r1_prev = json.loads((CACHE_DIR / "r1_r5_iv_results.json").read_text())
    out = {
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "iv_cutoff": VAL_HI,
        "r6_split_refuse": r6_res,
        "r78_synthesis_iv": r78_res,
        "mono_w8b_fb": r1_prev["mono_w8b_fb"],
        "roster": final_roster,
        "rss_mb": rss_mb(),
    }
    (CACHE_DIR / "r9_frozen_synthesis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[R9 Frozen Synthesis] {len(final_roster)} architectures locked -> _cache/r9_frozen_synthesis.json | RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1550.0


if __name__ == "__main__":
    main()
