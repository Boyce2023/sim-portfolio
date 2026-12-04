#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2c_deep_opt_iv.py — Fast (<25s, <1250MB RSS) IS+VAL Optimization of Architectures A, B, C, D, E.

Strictly <= 2025-06-30 (ZERO VAULT PEEK).
Tests:
  - Arch A: Unified 3-Core (Exogenous Policy+US + Unified Domestic Super-Pool on IS-calibrated U-Score)
  - Arch B: Dual-Freq Zero-Jam (Core Mid-Wave + 3-4d Ultra-Short Spark ERBO/W6B_hi/CM20)
  - Arch C: Global Hold-Period & Exit Co-Optimization (S1 Wait vs Direct, S4 15/18/20d, S2/S3 ZT-Ext, HarvOnly/Sip/Fat)
  - Arch D: Atomic 3-4 Pillar Fusion (S1 + S4_DM + S3_PS4 + S2_L20_DM + W6A/ERBO/W6B verified atoms)
  - Arch E (Buwen Headline): Dual-Core (First-Board + Mainwave) with Policy Super-Amplifier (E1/E2/E3 + S4/S2 fusion)
"""
from __future__ import annotations

import gc
import time
import sys
from typing import Any

import numpy as np
import pandas as pd

from w7c_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, gcol, pwl, rss_mb
from w7c_engine import build_ent_queue_from_df, run_w7c_sim
from step2b_diagnose_and_refine_iv import load_iv_lean, eval_fast
import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89
import readout_s1_policy as rs1p
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    hub, siphon, slim_ctx, tags, dfs, w6b, cm20, erbo, w6a = load_iv_lean()
    specs = r89.get_wave5_term_specs()

    is20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(float)
    lhasa10 = pwl(gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_l20"] = dfs["S2"]["sc_2b"] + np.where(is20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    # Atomic De-mining + Factor Atlas additions
    s1_dm_t = specs["S1_DM_Sp2Reg"]["terms"]
    s2_soft_t = specs["S2_L20_DM_Soft"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s3_zc_t = specs["S3_DM_ZeroCliff"]["terms"]
    s3_sm_t = specs["S3_DM_SmoothLo"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)
    cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5) & (gcol(cm20,"mr_max_b08_2d")>=1.0)
    w6a_g = (gcol(w6a,"sub_is_q1")>0.5) | (gcol(w6a,"sub_is_q2")>0.5) & (gcol(w6a,"sub_brk")<0.5)

    # Pre-cache queues per wm for ultra-fast grid sweeps!
    q_cache: dict[tuple[str, float], dict] = {}

    def _get_q(mode_tag: str, wm: float) -> dict:
        k = (mode_tag, wm)
        if k in q_cache:
            return q_cache[k]
        if mode_tag == "P1":
            q = {
                "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", tags=tags, end_cutoff=VAL_HI),
                "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "sc_2b", 88.0, "date", 1, "tie_orig", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
                "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "sc_orig", 115.0, "date", 1, tags=tags, end_cutoff=VAL_HI),
                "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "sc_2b", 115.0, "date", 1, is_s4=True, tags=tags, end_cutoff=VAL_HI),
            }
        elif mode_tag in ("BASE_DM", "BASE_WAIT", "BASE_SM"):
            s3_t = s3_sm_t if mode_tag == "BASE_SM" else s3_ps4_t
            s1_sc = gcol(dfs["S1"], "sc_orig")
            s2_sc = sim_e.apply_pure_demine(dfs["S2"], "sc_l20", s2_soft_t, wm)
            s3_sc = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_t, wm)
            s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm)

            # Policy Super-Amplification boost on S3 & S2 & W6B!
            s3_amp = s3_sc + wm * (3.5 * gcol(dfs["S3"], "pol_sw2_amp") + 1.0 * gcol(dfs["S3"], "pol_mkt_amp"))
            s2_amp = s2_sc + wm * (1.8 * gcol(dfs["S2"], "pol_sw2_amp"))
            # Add Factor Atlas S2 gentle hr30 headroom bonus (0..+0.4) & avoid extreme lb3
            w6b_amp = gcol(w6b, "sc_w6b_B") + wm * (6.0 * gcol(w6b, "pol_any_amp"))
            eb_amp = gcol(erbo, "sc_w4b_erbo_base") + wm * (1.5 * gcol(erbo, "pol_any_amp"))
            cm_amp = gcol(cm20, "sc_w4b_cm20_h4_c5") + wm * (1.5 * gcol(cm20, "pol_any_amp"))

            # Unified IS-calibrated U-score! (Notice S2_91=72, S2_94=77, S3_118=76, W6B_78=75, S1=90, S4=84)
            dfs["S1"]["_sc"], dfs["S1"]["_u"] = s1_sc, 90.0 + (s1_sc - 125.0) * 1.2
            dfs["S4"]["_sc"], dfs["S4"]["_u"] = s4_sc, 84.0 + (s4_sc - 118.0) * 1.0
            dfs["S3"]["_sc"], dfs["S3"]["_u"] = s3_amp, 76.0 + (s3_amp - 118.0) * 1.5
            dfs["S2"]["_sc"], dfs["S2"]["_u"] = s2_amp, 72.0 + (s2_amp - 91.0) * 1.8
            w6b["_sc"], w6b["_u"] = w6b_amp, 67.0 + (w6b_amp - 74.0) * 1.2
            erbo["_sc"], erbo["_u"] = eb_amp, 69.0 + (eb_amp - 89.5) * 1.5
            cm20["_sc"], cm20["_u"] = cm_amp, 68.0 + (cm_amp - 84.5) * 1.5

            if mode_tag == "BASE_WAIT":
                # Wait up to 10d for Q1/Q2/Spiral in S1! (Built by rs1p, shifted to ent_t = tw+1)
                q_s1_ts = rs1p.build_s1_queue_with_wait(dfs["S1"].assign(sc_eval=s1_sc), hub, slim_ctx, "sc_eval", 120.0, VAL_HI, "Q1Q2_OR_SP15", 10)
                q_s1 = {}
                for tw, lst in q_s1_ts.items():
                    et = tw + 1
                    if et >= hub["T"] - 1: continue
                    ol = []
                    for c in lst[:3]:
                        m = c["m"]
                        if not c["buyable_next"] or tags.get((tw, m), False): continue
                        ol.append({"m": m, "sig_t": tw, "ent_t": et, "score": c["score"], "u_score": 90.0+(c["score"]-125)*1.2, "tie": c["score"], "rank": c["rank"], "p_in": float(hub["ao"][et, m]), "gap_pct": c["gap_pct"], "buy_mode": "OPEN", "name": c["name"], "sw2": c["sw2"], "hold_override": None, "pol_amp": 1.0})
                    if ol: q_s1[et] = ol
            else:
                q_s1 = build_ent_queue_from_df(dfs["S1"], hub, "S1", "_sc", 120.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI)

            q = {
                "S1": q_s1,
                "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
                "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
                "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc", 88.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
                "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_sc", 71.0, "sig_date", 2, extra_filter=w6b_b_ok, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
                "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "_sc", 87.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
                "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_sc", 82.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            }
        q_cache[k] = q
        return q

    cands = []
    def _t(nm, mtag, fams, holds, thrs, arb="PRIO", prio=("S1","S3","S2","S4","W6B","ERBO","CM20"), idl=(), fl=0, ecfg=None, pe=0, zte=(), has_w=True):
        r = eval_fast(hub, siphon, slim_ctx, lambda wm: _get_q(mtag, wm), fams, holds, thrs, arb, prio, idl, fl, ecfg, pe, zte, has_w)
        print(f"  {nm:36s} | IS={r['is']:5.2f} VAL={r['val']:5.2f} IV={r['iv']:6.2f} | med15={r['med15']:6.2f} min15={r['min15']:5.2f} | mdd={r['mdd']:6.2f}% wmdd={r['wmdd']:6.2f}% | {r['counts']}")
        cands.append({"name": nm, **{k: v for k, v in r.items() if k != "res0"}})

    print("=== ROUND 3-8 IS+VAL SYSTEMATIC OPTIMIZATION ACROSS ARCH A..E ===")
    _t("P1_V34_Base", "P1", ("S1","S2","S3","S4"), {"S1":15,"S2":10,"S3":10,"S4":20}, {"S1":125.0,"S2":91.0,"S3":118.0,"S4":118.0}, has_w=False)

    # Arch C: Exit & Hold Optimization (HarvOnly, HarvSip, FatLock, ZT-Ext, S1_Wait)
    harv_only = {"mode": "W5_T2_HARV_ONLY"}
    harv_sip36 = {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}
    hyb_hs = {"mode": "W5_HYBRID_HARV_SIP", "w3b_cfg": harv_sip36}
    _t("C1_DM_HarvOnly_ZTE", "BASE_DM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg=harv_only, zte=("S1","S2","S3","S4"))
    _t("C2_DM_HybHarvSip_ZTE", "BASE_DM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg=hyb_hs, zte=("S1","S2","S3","S4"))
    _t("C3_DM_S1Wait_Harv_ZTE", "BASE_WAIT", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg=harv_only, zte=("S1","S2","S3","S4"))
    _t("C4_DM_S2H9_S4H18_HarvZTE", "BASE_DM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":9,"S4":18}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg=harv_only, zte=("S1","S2","S3","S4"))
    _t("C5_DM_PolExt3_HarvZTE", "BASE_DM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg=harv_only, pe=3, zte=("S1","S2","S3","S4"))

    # Arch A: Unified Domestic Super-Pool (`UNIFIED_U` competition across S3/S2/W6B_hi/ERBO)
    _t("A1_Unified_U_FB78_HarvZTE", "BASE_DM", ("S1","S4","S3","S2","W6B"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":6}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":78.0}, arb="UNIFIED_U", ecfg=harv_only, pe=2, zte=("S1","S2","S3","W6B"))
    _t("A2_Unified_U_FB76_EB91", "BASE_DM", ("S1","S4","S3","S2","W6B","ERBO"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":5,"ERBO":3}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":78.0,"ERBO":91.5}, arb="UNIFIED_U", ecfg=harv_only, pe=2, zte=("S1","S2","S3","W6B"))

    # Arch B: Dual-Freq (Core Mid-Wave + Surgical 3-5d Short Spark in Cash Gaps)
    _t("B1_DualFreq_EB91_H3_Fl4", "BASE_DM", ("S1","S3","S2","S4","ERBO"), {"S1":15,"S3":10,"S2":10,"S4":20,"ERBO":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"ERBO":91.0}, idl=("ERBO",), fl=4, ecfg=harv_only, zte=("S1","S2","S3"))
    _t("B2_DualFreq_FB78_H4_Fl3", "BASE_DM", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":4}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, idl=("W6B",), fl=3, ecfg=harv_only, pe=2, zte=("S1","S2","S3","W6B"))
    _t("B3_DualFreq_CM87_H3_Fl4", "BASE_DM", ("S1","S3","S2","S4","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, idl=("CM20",), fl=4, ecfg=harv_only, zte=("S1","S2","S3"))

    # Arch D: Atomic 4-Pillar Fusion (SmoothLo S3 + L20_DM S2 + S4_DM + S1 + HybHarvSip/HarvOnly)
    _t("D1_Atomic_S3Smooth_HarvZTE", "BASE_SM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg=harv_only, zte=("S1","S2","S3","S4"))
    _t("D2_Atomic_S3Sm_HybHS_ZTE", "BASE_SM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg=hyb_hs, zte=("S1","S2","S3","S4"))

    # Arch E (Buwen Headline): Dual-Core (First-Board W6B + Mainwave S3/S2) + Policy Super-Amplifier!
    # E1a: Policy Standalone + Dual-Core + Surgical Pol-Amplified W6B (78+, H=5d+ZT+PolExt3)
    _t("E1_PolSA_DualCore_FB78_H5", "BASE_DM", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":5}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, prio=("S1","S3","S2","S4","W6B"), idl=("W6B",), fl=2, ecfg=harv_only, pe=3, zte=("S1","S2","S3","W6B"))
    _t("E1b_PolSA_DualCore_FB78_Prio", "BASE_DM", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":6}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, prio=("S1","S3","W6B","S2","S4"), ecfg=harv_only, pe=3, zte=("S1","S2","S3","W6B"))
    _t("E1c_PolWait_DualCore_FB78_H5", "BASE_WAIT", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":5}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, prio=("S1","S3","S2","S4","W6B"), idl=("W6B",), fl=2, ecfg=harv_only, pe=3, zte=("S1","S2","S3","W6B"))
    # E3: Policy Hybrid (S1>=127 + Dual-Core + PolAmp + FB77)
    _t("E3_Hybrid_S1_127_FB77_H5", "BASE_DM", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":5}, {"S1":127.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":77.0}, prio=("S1","S3","S2","S4","W6B"), idl=("W6B",), fl=2, ecfg=harv_only, pe=3, zte=("S1","S2","S3","W6B"))
    # E2: Policy PURE Amplifier (No standalone S1 trades — clean honest ablation test!)
    _t("E2_PureAmp_NoS1_FB78_H5", "BASE_DM", ("S3","S2","S4","W6B"), {"S3":10,"S2":10,"S4":20,"W6B":5}, {"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, prio=("S3","W6B","S2","S4"), ecfg=harv_only, pe=3, zte=("S2","S3","W6B"))

    print(f"[Step 2C Done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
