#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2e_refine_all5_iv.py — Final IS+VAL (<=2025-06-30) Sweep Across Arch A, B, C, D, E Before R9 Lock."""
from __future__ import annotations

import time
import sys
import numpy as np
import pandas as pd

from w7c_common import IS_HI, IS_LO, VAL_HI, VAL_LO, gcol, pwl, rss_mb
from w7c_engine import build_ent_queue_from_df
from step2b_diagnose_and_refine_iv import load_iv_lean, eval_fast
import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89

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

    # Verified Factor Atlas S2 atomic blend: hr30 headroom + soft turn cap (ZERO bull-kill!)
    s2_atom_t = s2_soft_t + [
        {"col": "d2_hr30_t", "kind": "ramp_pos", "lo": 0.90, "hi": 1.65, "w": 0.25, "fill": 1.30},
        {"col": "thm_m1x_lb3_1d", "kind": "ramp_neg", "lo": 1.5, "hi": 3.5, "w": 0.35, "fill": 0.0},
    ]

    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    w6b_pol_ok = w6b_b_ok & ((gcol(w6b, "pol_any_amp") > 0.5) | (gcol(w6b, "sc_w6b_B") >= 80.0))
    cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5) & (gcol(cm20,"mr_max_b08_2d")>=1.0)
    eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)

    q_cache = {}
    def _get_q(tag: str, wm: float) -> dict:
        k = (tag, wm)
        if k in q_cache:
            return q_cache[k]
        s1_sc = sim_e.apply_pure_demine(dfs["S1"], "sc_orig", s1_dm_t, wm) if "S1DM" in tag else gcol(dfs["S1"], "sc_orig")
        s2_base = sim_e.apply_pure_demine(dfs["S2"], "sc_l20", s2_soft_t, wm)
        if "ATOM" in tag:
            s2_base = s2_base + wm * (
                pwl(gcol(dfs["S2"], "d2_hr30_t", 1.3), [0.85, 1.30, 1.75], [-0.25, 0.0, 0.25])
                - pwl(gcol(dfs["S2"], "thm_m1x_lb3_1d", 0.0), [1.5, 3.5], [0.0, 0.35])
            )
        s3_base = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm)
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm)

        # Policy amplification weights (0 for pure C/D baseline, mild for E/A)
        p3, p2, pfb = (3.0, 1.5, 5.0) if "POL" in tag else (0.0, 0.0, 0.0)
        s3_sc = s3_base + wm * (p3 * gcol(dfs["S3"], "pol_sw2_amp"))
        s2_sc = s2_base + wm * (p2 * gcol(dfs["S2"], "pol_sw2_amp"))
        w6b_sc = gcol(w6b, "sc_w6b_B") + wm * (pfb * gcol(w6b, "pol_any_amp"))
        cm_sc = gcol(cm20, "sc_w4b_cm20_h4_c5") + wm * (1.5 * gcol(cm20, "pol_any_amp"))
        eb_sc = gcol(erbo, "sc_w4b_erbo_base") + wm * (1.5 * gcol(erbo, "pol_any_amp"))

        # IS-calibrated unified expected-alpha score (calibrated so S2_91=72, S3_118=76, W6B_79=75, S1=90, S4=84)
        dfs["S1"]["_u"] = 90.0 + (s1_sc - 125.0) * 1.2
        dfs["S4"]["_u"] = 84.0 + (s4_sc - 118.0) * 1.0
        dfs["S3"]["_u"] = 76.0 + (s3_sc - 118.0) * 1.5
        dfs["S2"]["_u"] = 72.0 + (s2_sc - 91.0) * 1.8
        w6b["_u"] = 68.0 + (w6b_sc - 75.0) * 1.2

        dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
        w6b["_sc"], cm20["_sc"], erbo["_sc"] = w6b_sc, cm_sc, eb_sc

        fb_filt = w6b_pol_ok if "POLFB" in tag else w6b_b_ok
        q = {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "_sc", 120.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc", 88.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_sc", 70.0, "sig_date", 2, extra_filter=fb_filt, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_sc", 83.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, end_cutoff=VAL_HI),
            "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "_sc", 87.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, end_cutoff=VAL_HI),
        }
        q_cache[k] = q
        return q

    harv = {"mode": "W5_T2_HARV_ONLY"}
    def _t(nm, tag, fams, holds, thrs, arb="PRIO", prio=("S1","S3","S2","S4","W6B","CM20","ERBO"), idl=(), fl=0, pe=0, zte=()):
        r = eval_fast(hub, siphon, slim_ctx, lambda wm: _get_q(tag, wm), fams, holds, thrs, arb, prio, idl, fl, harv, pe, zte, True)
        print(f"  {nm:36s} | IS={r['is']:5.2f} VAL={r['val']:5.2f} IV={r['iv']:6.2f} | med15={r['med15']:6.2f} min15={r['min15']:5.2f} | mdd={r['mdd']:6.2f}% wmdd={r['wmdd']:6.2f}% | {r['counts']}")

    print("=== ARCH A: Unified 3-Core (U-Score Domestic Super-Pool + Exogenous S1/S4) ===")
    _t("A1_Unif_PolFB79_H6", "POL_POLFB", ("S1","S4","S3","S2","W6B"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":6}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":79.0}, arb="UNIFIED_U", pe=0, zte=("S1","S2","S3","W6B"))
    _t("A2_Unif_PolFB80_CM87", "POL_POLFB", ("S1","S4","S3","S2","W6B","CM20"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":6,"CM20":3}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":80.0,"CM20":87.0}, arb="UNIFIED_U", idl=("CM20",), fl=4, pe=0, zte=("S1","S2","S3","W6B"))

    print("\n=== ARCH B: Dual-Freq Zero-Jam (Core + 3d Short CM20/ERBO/W6B in >=4d Cash Gaps) ===")
    _t("B1_DualFreq_CM87_H3_Fl4", "BASE", ("S1","S3","S2","S4","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, idl=("CM20",), fl=4, zte=("S1","S2","S3","S4"))
    _t("B2_DualFreq_CM86_H3_Fl5", "BASE", ("S1","S3","S2","S4","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":86.0}, idl=("CM20",), fl=5, zte=("S1","S2","S3","S4"))
    _t("B3_DualFreq_EB91_H3_Fl4", "BASE", ("S1","S3","S2","S4","ERBO"), {"S1":15,"S3":10,"S2":10,"S4":20,"ERBO":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"ERBO":91.0}, idl=("ERBO",), fl=4, zte=("S1","S2","S3","S4"))

    print("\n=== ARCH C: Global Hold + Policy Hold Ext (pe=0 vs pe=3) + ZT Ext ===")
    _t("C1_HarvOnly_AllZTE", "BASE", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, pe=0, zte=("S1","S2","S3","S4"))
    _t("C2_PolExt3_HarvZTE", "BASE", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, pe=3, zte=("S1","S2","S3","S4"))

    print("\n=== ARCH D: Atomic 4-Pillar Fusion (Atlas-Verified Atoms + S1DM) ===")
    _t("D1_Atom_S2HR30_HarvZTE", "ATOM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, pe=0, zte=("S1","S2","S3","S4"))
    _t("D2_Atom_S1DM_HarvZTE", "ATOM_S1DM", ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, pe=0, zte=("S1","S2","S3","S4"))

    print("\n=== ARCH E: Buwen Dual-Core (First-Board + Mainwave) + Policy Super-Amplifier ===")
    _t("E1_PolAmp_FB80_H4Fl4_pe0", "POL_POLFB", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":4}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":80.0}, idl=("W6B",), fl=4, pe=0, zte=("S1","S2","S3","S4","W6B"))
    _t("E1b_PolAmp_FB80_H4Fl4_pe3", "POL_POLFB", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":4}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":80.0}, idl=("W6B",), fl=4, pe=3, zte=("S1","S2","S3","S4","W6B"))
    _t("E1c_PolAmp_FB78_H5Fl5_pe0", "POL_POLFB", ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":5}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, idl=("W6B",), fl=5, pe=0, zte=("S1","S2","S3","S4","W6B"))
    _t("E_Syn_Pol_Atom_FB80_CM87", "POL_POLFB_ATOM", ("S1","S3","S2","S4","W6B","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":4,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":80.0,"CM20":87.0}, idl=("W6B","CM20"), fl=4, pe=0, zte=("S1","S2","S3","S4","W6B"))
    _t("E_Syn_PolExt3_CM87_H3Fl4", "POL_POLFB_ATOM", ("S1","S3","S2","S4","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, idl=("CM20",), fl=4, pe=3, zte=("S1","S2","S3","S4"))
    _t("E3_Hybrid_S1_127_FB80_CM87", "POL_POLFB_ATOM", ("S1","S3","S2","S4","W6B","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":4,"CM20":3}, {"S1":127.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":80.0,"CM20":87.0}, idl=("W6B","CM20"), fl=4, pe=0, zte=("S1","S2","S3","S4","W6B"))

    print(f"[Step 2E Done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
