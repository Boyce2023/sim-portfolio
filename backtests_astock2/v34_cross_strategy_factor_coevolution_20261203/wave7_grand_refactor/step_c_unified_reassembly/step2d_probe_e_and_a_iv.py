#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2d_probe_e_and_a_iv.py — Fine IS+VAL (<=2025-06-30) Calibration of Arch A, D, E & Synthesis."""
from __future__ import annotations

import time
import sys
import numpy as np
import pandas as pd

from w7c_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, gcol, pwl, rss_mb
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

    # Verified S2 atomic boost from Factor Atlas: gentle hr30 headroom + soft de-mining
    s2_soft_t = specs["S2_L20_DM_Soft"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    # Policy-Amplified First-Board mask (ONLY enters when backed by S1 Policy theme/sector OR >= 80 elite)
    w6b_pol_ok = w6b_b_ok & ((gcol(w6b, "pol_any_amp") > 0.5) | (gcol(w6b, "sc_w6b_B") >= 80.0))
    cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5) & (gcol(cm20,"mr_max_b08_2d")>=1.0)
    eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)

    q_cache = {}
    def _get_q(pol_w3: float, pol_w2: float, pol_wfb: float, wm: float) -> dict:
        k = (pol_w3, pol_w2, pol_wfb, wm)
        if k in q_cache:
            return q_cache[k]
        s1_sc = gcol(dfs["S1"], "sc_orig")
        s2_sc = sim_e.apply_pure_demine(dfs["S2"], "sc_l20", s2_soft_t, wm) + wm * (pol_w2 * gcol(dfs["S2"], "pol_sw2_amp"))
        s3_sc = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm) + wm * (pol_w3 * gcol(dfs["S3"], "pol_sw2_amp"))
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm)
        w6b_sc = gcol(w6b, "sc_w6b_B") + wm * (pol_wfb * gcol(w6b, "pol_any_amp"))
        cm_sc = gcol(cm20, "sc_w4b_cm20_h4_c5") + wm * (1.5 * gcol(cm20, "pol_any_amp"))
        eb_sc = gcol(erbo, "sc_w4b_erbo_base") + wm * (1.5 * gcol(erbo, "pol_any_amp"))

        # Unified IS-calibrated U-score (S2_91=74.0, S3_118=76.0, W6B_75=75.0)
        dfs["S1"]["_u"] = 90.0 + (s1_sc - 125.0) * 1.2
        dfs["S4"]["_u"] = 84.0 + (s4_sc - 118.0) * 1.0
        dfs["S3"]["_u"] = 76.0 + (s3_sc - 118.0) * 1.5
        dfs["S2"]["_u"] = 74.0 + (s2_sc - 91.0) * 1.8
        w6b["_u"] = 73.0 + (w6b_sc - 75.0) * 1.2

        dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
        w6b["_sc"], cm20["_sc"], erbo["_sc"] = w6b_sc, cm_sc, eb_sc
        q = {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "_sc", 120.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc", 88.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_sc", 70.0, "sig_date", 2, extra_filter=w6b_pol_ok, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_sc", 83.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, end_cutoff=VAL_HI),
            "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "_sc", 87.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, end_cutoff=VAL_HI),
        }
        q_cache[k] = q
        return q

    harv_only = {"mode": "W5_T2_HARV_ONLY"}

    def _t(nm, p3, p2, pfb, fams, holds, thrs, arb="PRIO", prio=("S1","S3","S2","S4","W6B","CM20","ERBO"), idl=(), fl=0, pe=0, zte=()):
        r = eval_fast(hub, siphon, slim_ctx, lambda wm: _get_q(p3, p2, pfb, wm), fams, holds, thrs, arb, prio, idl, fl, harv_only, pe, zte, True)
        print(f"  {nm:36s} | IS={r['is']:5.2f} VAL={r['val']:5.2f} IV={r['iv']:6.2f} | med15={r['med15']:6.2f} min15={r['min15']:5.2f} | mdd={r['mdd']:6.2f}% wmdd={r['wmdd']:6.2f}% | {r['counts']}")

    # Arch A refined (Unified U_Score with Pol-gated W6B!)
    _t("A_UnifU_PolW6B76_H4", 2.0, 1.0, 5.0, ("S1","S4","S3","S2","W6B"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":4}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":76.0}, arb="UNIFIED_U", pe=1, zte=("S1","S2","S3","W6B"))
    _t("A_UnifU_PolW6B79_H4", 2.0, 1.0, 4.0, ("S1","S4","S3","S2","W6B"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":4}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":79.0}, arb="UNIFIED_U", pe=1, zte=("S1","S2","S3","W6B"))

    # Arch E refined (Policy Super-Amplifier + Dual-Core with Surgical Pol-Gated W6B!)
    for thr_fb in (74.0, 76.0, 79.0):
        for h_fb in (3, 4):
            for fl_fb in (3, 4):
                _t(f"E1_PolAmp_FB{int(thr_fb)}_H{h_fb}_Fl{fl_fb}", 2.0, 1.0, 5.0, ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":h_fb}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":thr_fb}, idl=("W6B",), fl=fl_fb, pe=1, zte=("S1","S2","S3","W6B"))

    # Arch E + CM20 surgical hybrid (Best of E + B!)
    _t("E_Syn_PolExt1_CM87_H3Fl4", 2.0, 1.0, 5.0, ("S1","S3","S2","S4","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, idl=("CM20",), fl=4, pe=1, zte=("S1","S2","S3"))
    _t("E_Syn_PolExt2_CM87_H3Fl4", 2.0, 1.0, 5.0, ("S1","S3","S2","S4","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, idl=("CM20",), fl=4, pe=2, zte=("S1","S2","S3"))
    _t("E_Syn_PolFB79_CM87_H3Fl4", 2.0, 1.0, 5.0, ("S1","S3","S2","S4","W6B","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":79.0,"CM20":87.0}, idl=("W6B","CM20"), fl=4, pe=1, zte=("S1","S2","S3","W6B"))

    # Also test Arch C: PolExt 1 vs 2 vs 3
    for pe in (0, 1, 2):
        _t(f"C_PolExt{pe}_HarvZTE", 2.0, 1.0, 5.0, ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, pe=pe, zte=("S1","S2","S3","S4"))

    print(f"[Step 2D Done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
