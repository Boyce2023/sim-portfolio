#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2f_check_lock_iv.py — Final 10s IS+VAL Lock Check for Arch A..E before R9 Freeze."""
from __future__ import annotations

import json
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

    s2_soft_t = specs["S2_L20_DM_Soft"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    # Strictly Policy-ignited First-Board (`pol_any_amp > 0.5`) for E-family!
    w6b_pol_strict = w6b_b_ok & (gcol(w6b, "pol_any_amp") > 0.5)
    cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5) & (gcol(cm20,"mr_max_b08_2d")>=1.0)
    eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)

    q_cache = {}
    def _get_q(pol_w: float, wm: float) -> dict:
        k = (pol_w, wm)
        if k in q_cache:
            return q_cache[k]
        s1_sc = gcol(dfs["S1"], "sc_orig")
        s2_sc = sim_e.apply_pure_demine(dfs["S2"], "sc_l20", s2_soft_t, wm) + wm * (pol_w * 1.5 * gcol(dfs["S2"], "pol_sw2_amp"))
        s3_sc = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm) + wm * (pol_w * 3.0 * gcol(dfs["S3"], "pol_sw2_amp"))
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm)
        w6b_sc = gcol(w6b, "sc_w6b_B") + wm * (pol_w * 5.0 * gcol(w6b, "pol_any_amp"))
        cm_sc = gcol(cm20, "sc_w4b_cm20_h4_c5") + wm * (pol_w * 1.5 * gcol(cm20, "pol_any_amp"))
        eb_sc = gcol(erbo, "sc_w4b_erbo_base") + wm * (pol_w * 1.5 * gcol(erbo, "pol_any_amp"))

        # IS-calibrated unified expected-alpha score (S3=76 > S2_91=68, S2_96=77, W6B_78_pol=74)
        dfs["S1"]["_u"] = 90.0 + (s1_sc - 125.0) * 1.2
        dfs["S4"]["_u"] = 84.0 + (s4_sc - 118.0) * 1.0
        dfs["S3"]["_u"] = 76.0 + (s3_sc - 118.0) * 1.5
        dfs["S2"]["_u"] = 68.0 + (s2_sc - 91.0) * 1.8
        w6b["_u"] = 66.0 + (w6b_sc - 75.0) * 1.1

        dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
        w6b["_sc"], cm20["_sc"], erbo["_sc"] = w6b_sc, cm_sc, eb_sc
        q = {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "_sc", 120.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc", 88.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_sc", 68.0, "sig_date", 2, extra_filter=w6b_pol_strict, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_sc", 83.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, end_cutoff=VAL_HI),
            "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "_sc", 87.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, end_cutoff=VAL_HI),
        }
        q_cache[k] = q
        return q

    harv = {"mode": "W5_T2_HARV_ONLY"}
    def _t(nm, pw, fams, holds, thrs, arb="PRIO", prio=("S1","S3","S2","S4","W6B","CM20","ERBO"), idl=(), fl=0, pe=0, zte=()):
        r = eval_fast(hub, siphon, slim_ctx, lambda wm: _get_q(pw, wm), fams, holds, thrs, arb, prio, idl, fl, harv, pe, zte, True)
        print(f"  {nm:36s} | IS={r['is']:5.2f} VAL={r['val']:5.2f} IV={r['iv']:6.2f} | med15={r['med15']:6.2f} min15={r['min15']:5.2f} | mdd={r['mdd']:6.2f}% wmdd={r['wmdd']:6.2f}% | {r['counts']}")

    _t("A_Unif3Core_S376_S268", 1.0, ("S1","S4","S3","S2","W6B"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":4}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.0,"W6B":78.0}, arb="UNIFIED_U", pe=0, zte=("S1","S2","S3","W6B"))
    _t("B1_CM87_H3Fl4_PolExt3", 0.0, ("S1","S3","S2","S4","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"CM20":87.0}, idl=("CM20",), fl=4, pe=3, zte=("S1","S2","S3","S4"))
    _t("E1_PolStrictFB78_H3Fl5_pe0", 1.0, ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, idl=("W6B",), fl=5, pe=0, zte=("S1","S2","S3","S4","W6B"))
    _t("E1_PolStrictFB78_H3Fl5_pe3", 1.0, ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0}, idl=("W6B",), fl=5, pe=3, zte=("S1","S2","S3","S4","W6B"))
    _t("E_Syn_Pol_FB78_CM87_H3Fl4", 1.0, ("S1","S3","S2","S4","W6B","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0,"CM20":87.0}, idl=("W6B","CM20"), fl=4, pe=0, zte=("S1","S2","S3","S4","W6B"))
    _t("E_Syn_PolExt3_FB78_CM87", 1.0, ("S1","S3","S2","S4","W6B","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3,"CM20":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0,"CM20":87.0}, idl=("W6B","CM20"), fl=5, pe=3, zte=("S1","S2","S3","S4","W6B"))
    _t("E3_Hybrid_S1_127_FB78_CM87", 1.0, ("S1","S3","S2","S4","W6B","CM20"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":3,"CM20":3}, {"S1":127.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":78.0,"CM20":87.0}, idl=("W6B","CM20"), fl=5, pe=0, zte=("S1","S2","S3","S4","W6B"))

    print(f"[Step 2F Done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
