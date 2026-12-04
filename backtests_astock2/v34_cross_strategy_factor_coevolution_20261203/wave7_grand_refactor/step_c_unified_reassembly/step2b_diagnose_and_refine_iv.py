#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_diagnose_and_refine_iv.py — Lean-RSS (<1100MB) Fast IS+VAL Deep Diagnosis & Refinement for Arch A..E."""
from __future__ import annotations

import gc
import gzip
import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from w7c_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO,
    annotate_policy_flags, build_policy_amp_context, gcol, pwl, rss_mb,
)
from w7c_engine import build_ent_queue_from_df, extend_hub_for_tickers_lean, run_w7c_sim
import w3b_engine as eng
import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89
import wave2b_coev_harness as harn
import run_s2_wave2b_10rounds as rs2
import run_s4_wave2b_10rounds as rs4
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def load_iv_lean():
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(CACHE_DIR / "w7c_iv_slim_t2.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)

    dfs = {f: pd.read_parquet(CACHE_DIR / f"w7c_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    w6b_cols = [
        "sig_date", "t1_date", "t2_date", "code6", "ticker", "name", "best_sub_id",
        "t1_eod_ok", "t1_buyable_open", "t2_buyable_open", "t2_op_ret", "amt_yi", "is_20cm",
        "sc_w6b_B", "sc_w6b_A", "pit_sub_mask", "pit_sw2",
        "dist_ma60", "prev_pos_60d_box", "ret_20d", "t2_bcn_rel_net_mkt_bps_max", "top50_pm_cnt",
        "t2_q1q2_nobrk", "t2_dual_trans_12_brk", "lhb_lasa_5d_max", "t1_cl_ret",
    ]
    w6b = pd.read_parquet(CACHE_DIR / "w7c_iv_w6b.parquet", columns=w6b_cols)
    w6b = w6b[(w6b["sc_w6b_B"] >= 54.0) | (w6b["sc_w6b_A"] >= 54.0)].reset_index(drop=True)

    cm_cols = ["sig_date", "code", "code6", "ticker", "f_dt_1", "t1_p_in", "t1_buyable_open", "t1o_gap_pct", "pit_name", "best_theme", "sc_inst_t1o", "sc_w4b_cm20_h4_c5", "tie_thermo", "_gate", "mr_any_q1", "mr_any_q2", "mr_any_brk", "mr_max_b08_2d", "pit_sub_mask", "pit_sw2"]
    cm20 = pd.read_parquet(CACHE_DIR / "w7c_iv_cm20.parquet", columns=[c for c in cm_cols if c != "f_dt_1"])
    cm20 = cm20[cm20["sc_inst_t1o"] >= 82.0].reset_index(drop=True)

    eb_cols = ["sig_date", "code", "code6", "ticker", "t1_p_in", "t1_buyable_open", "t1o_gap_pct", "pit_name", "best_theme", "sc_w4b_erbo_base", "sc_inst_t1o", "tie_thermo", "_gate", "mr_any_q1", "mr_any_q2", "mr_any_brk", "sfc_dist_ma20", "pit_sub_mask", "pit_sw2"]
    erbo = pd.read_parquet(CACHE_DIR / "w7c_iv_erbo.parquet", columns=eb_cols)
    erbo = erbo[erbo["sc_w4b_erbo_base"] >= 84.0].reset_index(drop=True)

    w6a_cols = ["date", "code6", "ticker", "sc_w6a_r5", "stk_turn_ratio_20d", "t1_open_gap", "pit_sub_mask", "pit_sw2", "sub_is_q1", "sub_is_q2", "sub_brk", "stk_dist_ma60", "stk_ret60"]
    w6a = pd.read_parquet(CACHE_DIR / "w7c_iv_w6a.parquet", columns=w6a_cols)
    w6a = w6a[w6a["sc_w6a_r5"] >= 80.0].reset_index(drop=True)

    req_tks = sorted(set(w6b["ticker"].astype(str)) | set(w6a["ticker"].astype(str)))
    hub = extend_hub_for_tickers_lean(hub, req_tks)
    tags = eng.load_mapped_tags(hub, dfs)
    d2i = hub["d2i"]

    pol_ctx = build_policy_amp_context(dfs["S1"], hub["dates"], d2i, thr_pol=120.0, win_days=10)
    for f in ("S1", "S2", "S3", "S4"):
        dfs[f] = annotate_policy_flags(dfs[f], pol_ctx, d2i, "date", "pit_sw2")
    w6b = annotate_policy_flags(w6b, pol_ctx, d2i, "sig_date", "pit_sw2")
    cm20 = annotate_policy_flags(cm20, pol_ctx, d2i, "sig_date", "pit_sw2")
    erbo = annotate_policy_flags(erbo, pol_ctx, d2i, "sig_date", "pit_sw2")
    w6a = annotate_policy_flags(w6a, pol_ctx, d2i, "date", "pit_sw2")

    s2_t, s4_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"], rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_orig"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_orig_raw"] = gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)
    gc.collect()
    return hub, siphon, slim_ctx, tags, dfs, w6b, cm20, erbo, w6a


def eval_fast(hub, siphon, slim_ctx, builder, fams, holds, thrs, arb="PRIO", prio=("S1","S3","S2","S4","W6B","ERBO","CM20","W6A"), idl=(), fl=0, ecfg=None, pol_ext=0, zte=(), has_w=True):
    wms = (0.8, 1.0, 1.2) if has_w else (1.0,)
    grid = []
    res0 = None
    for wm in wms:
        q_wm = builder(wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = {k: v + off for k, v in thrs.items()}
            r = run_w7c_sim(hub, siphon, q_wm, fams, IS_LO, VAL_HI, 30.0, th, holds, arb, prio, idl, fl, ecfg or {"mode":"FIXED"}, slim_ctx, pol_ext, zte)
            mi = w3e.slice_7metrics(r, IS_LO, IS_HI)
            mv = w3e.slice_7metrics(r, VAL_LO, VAL_HI, exclude_924=True)
            miv = w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=True)
            grid.append({"wm": wm, "off": off, "is": mi["mult"], "val": mv["mult"], "iv": round(mi["mult"]*mv["mult"], 4), "mdd": miv["mdd_pct"], "n": miv["n"]})
            if abs(wm - 1.0) < 1e-6 and off == 0.0:
                res0 = r
    c0 = [g for g in grid if abs(g["wm"] - 1.0) < 1e-6 and g["off"] == 0.0][0]
    return {
        **c0, "med15": round(float(np.median([g["iv"] for g in grid])), 4),
        "min15": round(min(g["iv"] for g in grid), 4),
        "is_min": round(min(g["is"] for g in grid), 4),
        "val_min": round(min(g["val"] for g in grid), 4),
        "wmdd": round(min(g["mdd"] for g in grid), 2),
        "counts": res0["trades"]["strat"].value_counts().to_dict() if (res0 and not res0["trades"].empty) else {},
        "res0": res0,
    }


def main():
    t0 = time.time()
    hub, siphon, slim_ctx, tags, dfs, w6b, cm20, erbo, w6a = load_iv_lean()
    print(f"[Lean Load Done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    specs = r89.get_wave5_term_specs()

    # Compare S2_2b vs S2_L20 vs S2_DM in ArchA1! Why did ArchA1 get VAL=2.29x while P1 got VAL=5.39x?
    # Let's isolate: was it S2_DM, W6B, or HarvOnly?
    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    is20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300","301","688","689")).to_numpy(float)
    lhasa10 = pwl(gcol(dfs["S2"],"d3_lhasa_max_10d",0.0), [0.10,0.22,0.35], [0.0,-0.5,-1.3])
    dfs["S2"]["sc_l20"] = dfs["S2"]["sc_2b"] + np.where(is20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    # Clean S2 atomic de-mining (ONLY proven non-killer features: severe dev headroom + avoid 3-board sector climax)
    s2_soft_dm = specs["S2_L20_DM_Soft"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    def _run(nm, bld, fams, holds, thrs, arb="PRIO", prio=("S1","S3","S2","S4","W6B","ERBO","CM20","W6A"), idl=(), fl=0, ecfg=None, pol_ext=0, zte=(), has_w=True):
        r = eval_fast(hub, siphon, slim_ctx, bld, fams, holds, thrs, arb, prio, idl, fl, ecfg, pol_ext, zte, has_w)
        print(f"  {nm:35s} | IS={r['is']:5.2f}x VAL={r['val']:5.2f}x IV={r['iv']:6.2f}x | med15={r['med15']:6.2f}x min15={r['min15']:5.2f}x | mdd={r['mdd']:6.2f}% wmdd={r['wmdd']:6.2f}% | {r['counts']}")
        return r

    # 1. P1 Baseline & C2_HarvOnly reference
    def _bld_p1(wm):
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "sc_2b", 88.0, "date", 1, "tie_orig", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "sc_orig", 115.0, "date", 1, tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "sc_2b", 115.0, "date", 1, is_s4=True, tags=tags, end_cutoff=VAL_HI),
        }
    _run("Ref_P1_V34_Base", _bld_p1, ("S1","S2","S3","S4"), {"S1":15,"S2":10,"S3":10,"S4":20}, {"S1":125.0,"S2":91.0,"S3":118.0,"S4":118.0}, has_w=False)

    # 2. Refined Unified / Atomic Fusion (NO killer S2_real_turn penalty that might kill Zhengdan/Kexiang!)
    # Notice: use S2_2b + S2_L20_DM_Soft, S3_PS4, S4_DM_Poison, + surgical Policy-Amplified W6B / ERBO / W6A / CM20!
    def _bld_unified(wm, w6b_pol_w=8.0, s3_pol_w=3.0, s2_pol_w=2.0, s2_base="sc_l20"):
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm)
        s3_sc = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm) + wm * (s3_pol_w * gcol(dfs["S3"], "pol_sw2_amp"))
        s2_sc = sim_e.apply_pure_demine(dfs["S2"], s2_base, s2_soft_dm, wm) + wm * (s2_pol_w * gcol(dfs["S2"], "pol_sw2_amp"))
        w6b_sc = gcol(w6b, "sc_w6b_B") + wm * (w6b_pol_w * gcol(w6b, "pol_any_amp"))
        eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)
        eb_sc = gcol(erbo, "sc_w4b_erbo_base") + wm * (2.5 * gcol(erbo, "pol_any_amp"))
        cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5) & (gcol(cm20,"mr_max_b08_2d")>=1.0)
        cm_sc = gcol(cm20, "sc_w4b_cm20_h4_c5") + wm * (2.5 * gcol(cm20, "pol_any_amp"))

        # Common IS-calibrated U-score scale!
        dfs["S1"]["_u"] = 88.0 + (gcol(dfs["S1"], "sc_orig") - 125.0) * 1.2
        dfs["S4"]["_u"] = 83.0 + (s4_sc - 118.0) * 1.0
        dfs["S3"]["_u"] = 75.0 + (s3_sc - 118.0) * 1.6
        dfs["S2"]["_u"] = 70.0 + (s2_sc - 91.0) * 1.8
        w6b["_u"] = 60.0 + (w6b_sc - 65.0) * 0.9
        erbo["_u"] = 64.0 + (eb_sc - 89.5) * 1.5
        cm20["_u"] = 64.0 + (cm_sc - 84.5) * 1.5

        dfs["S4"]["_sc"], dfs["S3"]["_sc"], dfs["S2"]["_sc"] = s4_sc, s3_sc, s2_sc
        w6b["_sc"], erbo["_sc"], cm20["_sc"] = w6b_sc, eb_sc, cm_sc
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc", 88.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_sc", 64.0, "sig_date", 2, extra_filter=w6b_b_ok, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "_sc", 87.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_sc", 81.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
        }

    # Test Arch C / D: S1+S3+S2+S4 clean with ZT ext and W5_T2_HARV_ONLY!
    _run("C_D_L20DM_PS4_S4DM_Harv", lambda wm: _bld_unified(wm, 6.0, 0.0, 0.0), ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg={"mode":"W5_T2_HARV_ONLY"})
    _run("C_D_ZTExt_Harv", lambda wm: _bld_unified(wm, 6.0, 0.0, 0.0), ("S1","S3","S2","S4"), {"S1":15,"S3":10,"S2":10,"S4":20}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0}, ecfg={"mode":"W5_T2_HARV_ONLY"}, zte=("S2","S3"))

    # Test Arch A: Unified Domestic Super-Pool (U_Score threshold 73..76, NO low-tier S2/W6B!)
    # Notice: in UNIFIED_U mode, S2_91 has _u=70.0, S2_92.5 has _u=72.7, S3_118 has _u=75.0, W6B_75 has _u=69, W6B_75+pol has _u=76!
    _run("A_Unified_Clean_Prio", lambda wm: _bld_unified(wm, 8.0, 3.0, 2.0), ("S1","S4","S3","S2","W6B"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":8}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.5,"W6B":74.0}, arb="UNIFIED_U", ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=2, zte=("W6B","S2","S3"))
    _run("A_Unified_WithEB", lambda wm: _bld_unified(wm, 8.0, 3.0, 2.0), ("S1","S4","S3","S2","W6B","ERBO"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":8,"ERBO":3}, {"S1":125.0,"S4":118.0,"S3":118.0,"S2":91.5,"W6B":74.0,"ERBO":91.0}, arb="UNIFIED_U", ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=2, zte=("W6B",))

    # Test Arch B: Dual-Freq (Core + 3d Short Spark in Idle >= 3 or 4)
    _run("B_DualFreq_EB91_H3_Fl4", lambda wm: _bld_unified(wm, 6.0, 2.0, 1.5), ("S1","S3","S2","S4","ERBO"), {"S1":15,"S3":10,"S2":10,"S4":20,"ERBO":3}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"ERBO":91.0}, idl=("ERBO",), fl=4, ecfg={"mode":"W5_T2_HARV_ONLY"})
    _run("B_DualFreq_W6B76_H5_Fl4", lambda wm: _bld_unified(wm, 8.0, 2.0, 1.5), ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":5}, {"S1":125.0,"S3":118.0,"S2":91.0,"S4":118.0,"W6B":76.0}, idl=("W6B",), fl=4, ecfg={"mode":"W5_T2_HARV_ONLY"}, zte=("W6B",))

    # Test Arch E (Buwen Dual-Core + Policy Super-Amplifier — CLEANLY calibrated!)
    # E1: Policy Standalone + Dual-Core (S3 Mainwave + S2 Leader + High-Bar Pol-Amplified First-Board W6B) + S4
    _run("E1_DualCore_PolSA_FB74", lambda wm: _bld_unified(wm, 7.0, 3.0, 2.0), ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":8}, {"S1":125.0,"S3":118.0,"S2":91.5,"S4":118.0,"W6B":74.0}, prio=("S1","S3","S2","S4","W6B"), idl=("W6B",), fl=2, ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=3, zte=("W6B",))
    _run("E1_DualCore_PolSA_FB74_NoIdl", lambda wm: _bld_unified(wm, 7.0, 3.0, 2.0), ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":8}, {"S1":125.0,"S3":118.0,"S2":91.5,"S4":118.0,"W6B":74.0}, prio=("S1","S3","S2","S4","W6B"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=3, zte=("W6B",))
    # E3: Policy Hybrid (S1>=129 + Policy-Amplified First-Board/Mainwave + S2_elite>=92 + S4)
    _run("E3_Hybrid_S1_129_FB74", lambda wm: _bld_unified(wm, 8.0, 3.5, 2.5), ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":8}, {"S1":129.0,"S3":118.0,"S2":92.0,"S4":118.0,"W6B":74.0}, prio=("S1","S3","W6B","S2","S4"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=4, zte=("W6B",))
    # E2: Pure Amplifier (No S1) with high-bar First-Board (>=74) + S3 + S2 + S4
    _run("E2_PureAmp_NoS1_FB74", lambda wm: _bld_unified(wm, 8.0, 3.5, 2.5), ("S3","S2","S4","W6B"), {"S3":10,"S2":10,"S4":20,"W6B":8}, {"S3":118.0,"S2":91.5,"S4":118.0,"W6B":74.0}, prio=("S3","W6B","S2","S4"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=4, zte=("W6B",))

    print(f"[Step 2B Done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
