#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2a_is_calibration_probe.py — Strictly IS+VAL (<=2025-06-30) Calibration & Architecture Prototyping.

ZERO VAULT PEEK (>2025-06-30 excluded). Evaluates Architectures A, B, C, D, E (E1/E2/E3)
on IS, VAL_EX924, IV_Comb (IS * VAL_EX924), and 15-cell all-strategy smoothness.
"""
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


def eval_iv_grid(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    slim_ctx: dict[str, Any],
    build_q_fn,
    active_fams: tuple[str, ...],
    holds: dict[str, int],
    thrs: dict[str, float],
    arb_mode: str = "PRIO",
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "W6B", "ERBO", "CM20", "W6A"),
    idle_fill_fams: tuple[str, ...] = (),
    min_flat_days: int = 0,
    exit_cfg: dict[str, Any] | None = None,
    pol_ext_days: int = 0,
    zt_ext_fams: tuple[str, ...] = (),
    has_w: bool = True,
) -> dict[str, Any]:
    wms = (0.8, 1.0, 1.2) if has_w else (1.0,)
    grid = []
    res0 = None
    for wm in wms:
        q_wm = build_q_fn(wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = {k: v + off for k, v in thrs.items()}
            r = run_w7c_sim(
                hub, siphon, q_wm, active_fams, IS_LO, VAL_HI, 30.0,
                th, holds, arb_mode, prio_order, idle_fill_fams, min_flat_days,
                exit_cfg or {"mode": "FIXED"}, slim_ctx, pol_ext_days, zt_ext_fams,
            )
            mi = w3e.slice_7metrics(r, IS_LO, IS_HI)
            mv = w3e.slice_7metrics(r, VAL_LO, VAL_HI, exclude_924=True)
            miv = w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=True)
            grid.append({
                "wm": wm, "off": off, "is": mi["mult"], "val": mv["mult"],
                "iv_prod": round(mi["mult"] * mv["mult"], 4),
                "iv_cont": miv["mult"], "mdd": miv["mdd_pct"], "n": miv["n"],
            })
            if abs(wm - 1.0) < 1e-6 and off == 0.0:
                res0 = r
    c0 = [g for g in grid if abs(g["wm"] - 1.0) < 1e-6 and g["off"] == 0.0][0]
    return {
        "is": c0["is"], "val": c0["val"], "iv_prod": c0["iv_prod"],
        "iv_cont": c0["iv_cont"], "mdd": c0["mdd"], "n": c0["n"],
        "is_min": round(min(g["is"] for g in grid), 4),
        "val_min": round(min(g["val"] for g in grid), 4),
        "prod_med": round(float(np.median([g["iv_prod"] for g in grid])), 4),
        "prod_min": round(min(g["iv_prod"] for g in grid), 4),
        "cont_med": round(float(np.median([g["iv_cont"] for g in grid])), 4),
        "cont_min": round(min(g["iv_cont"] for g in grid), 4),
        "worst_mdd": round(min(g["mdd"] for g in grid), 2),
        "counts": res0["trades"]["strat"].value_counts().to_dict() if (res0 and not res0["trades"].empty) else {},
    }


def main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(CACHE_DIR / "w7c_iv_slim_t2.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)

    dfs = {f: pd.read_parquet(CACHE_DIR / f"w7c_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    w6b = pd.read_parquet(CACHE_DIR / "w7c_iv_w6b.parquet")
    cm20 = pd.read_parquet(CACHE_DIR / "w7c_iv_cm20.parquet")
    erbo = pd.read_parquet(CACHE_DIR / "w7c_iv_erbo.parquet")
    req_tks = sorted(set(w6b["ticker"].astype(str)))
    hub = extend_hub_for_tickers_lean(hub, req_tks)
    tags = eng.load_mapped_tags(hub, dfs)
    d2i = hub["d2i"]

    pol_ctx = build_policy_amp_context(dfs["S1"], hub["dates"], d2i, thr_pol=120.0, win_days=10)
    for f in ("S1", "S2", "S3", "S4"):
        dfs[f] = annotate_policy_flags(dfs[f], pol_ctx, d2i, "date", "pit_sw2")
    w6b = annotate_policy_flags(w6b, pol_ctx, d2i, "sig_date", "pit_sw2")
    cm20 = annotate_policy_flags(cm20, pol_ctx, d2i, "sig_date", "pit_sw2")
    erbo = annotate_policy_flags(erbo, pol_ctx, d2i, "sig_date", "pit_sw2")

    s2_t, s4_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"], rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    specs = r89.get_wave5_term_specs()
    dfs["S1"]["sc_orig"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_orig_raw"] = gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    # Atomic De-Mining Signals on S2, S3, S4, W6B verified by Factor Atlas (Step 1)
    # 1) S3 PureSafe4 + Mild Smooth Anti-Flash De-mining
    s3_ps4 = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", specs["S3_DM_PureSafe4"]["terms"], 1.0)
    dfs["S3"]["sc_s3_ps4"] = s3_ps4
    # 2) S4 Pure De-mining (W5 S4_DM_Poison + d1_pos180 extreme check)
    dfs["S4"]["sc_s4_dm"] = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", specs["S4_DM_Poison"]["terms"], 1.0)
    # 3) S2 De-mined (W5 L20_DM_Soft + penalize extreme turn/lhasa/climax)
    is20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(float)
    lhasa10 = pwl(gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_s2_l20"] = dfs["S2"]["sc_2b"] + np.where(is20_s2 > 0.5, lhasa10, 0.3 * lhasa10)
    s2_dm_terms = specs["S2_L20_DM_Soft"]["terms"] + [
        {"col": "d1_real_turn", "kind": "ramp_neg", "lo": 20.0, "hi": 35.0, "w": 1.2, "fill": 8.0},
        {"col": "thm_m1x_lb3_1d", "kind": "ramp_neg", "lo": 1.0, "hi": 3.0, "w": 0.9, "fill": 0.0},
    ]
    dfs["S2"]["sc_s2_dm"] = sim_e.apply_pure_demine(dfs["S2"], "sc_s2_l20", s2_dm_terms, 1.0)

    # W6B clean de-mined score & Policy-amplified score (Mode B and Mode A)
    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    w6b_a_ok = w6b["t1_buyable_open"].to_numpy(bool)

    print(f"[Setup Ready] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    results = []

    def _run_probe(name: str, builder, fams, holds, thrs, arb="PRIO", prio=("S1","S3","S2","S4","W6B","W6B_A","CM20","ERBO"), idl=(), fl=0, ecfg=None, pol_ext=0, zte=(), has_w=True):
        r = eval_iv_grid(hub, siphon, slim_ctx, builder, fams, holds, thrs, arb, prio, idl, fl, ecfg, pol_ext, zte, has_w)
        print(f"  {name:34s} | IS={r['is']:5.2f}x VAL={r['val']:5.2f}x IV={r['iv_prod']:6.2f}x | med15={r['prod_med']:6.2f}x min15={r['prod_min']:5.2f}x | mdd={r['mdd']:6.2f}% n={r['n']:2d} | {r['counts']}")
        results.append({"name": name, **r})

    # 0. P1 Baseline
    def _b_p1(wm):
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "sc_2b", 88.0, "date", 1, "tie_orig", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "sc_orig", 115.0, "date", 1, tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "sc_2b", 115.0, "date", 1, is_s4=True, tags=tags, end_cutoff=VAL_HI),
        }
    _run_probe("P1_V34_Base", _b_p1, ("S1","S2","S3","S4"), {"S1":15,"S2":10,"S3":10,"S4":20}, {"S1":125.0,"S2":91.0,"S3":118.0,"S4":118.0}, has_w=False)

    # 1. Arch C: P1 + De-Mining (S3_PS4, S4_DM, S2_DM) + HarvOnly + Hold tweaks
    def _b_c_dm(wm):
        dfs["S3"]["_sc3"] = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", specs["S3_DM_PureSafe4"]["terms"], wm)
        dfs["S4"]["_sc4"] = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", specs["S4_DM_Poison"]["terms"], wm)
        dfs["S2"]["_sc2"] = sim_e.apply_pure_demine(dfs["S2"], "sc_s2_l20", s2_dm_terms, wm)
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc2", 88.0, "date", 1, "tie_orig", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc3", 115.0, "date", 1, tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc4", 115.0, "date", 1, is_s4=True, tags=tags, end_cutoff=VAL_HI),
        }
    _run_probe("ArchC1_DM_S2S3S4_HarvOnly", _b_c_dm, ("S1","S2","S3","S4"), {"S1":15,"S2":10,"S3":10,"S4":20}, {"S1":125.0,"S2":91.5,"S3":118.0,"S4":118.0}, ecfg={"mode":"W5_T2_HARV_ONLY"})
    _run_probe("ArchC2_DM_S2Thr925_Harv", _b_c_dm, ("S1","S2","S3","S4"), {"S1":15,"S2":10,"S3":10,"S4":20}, {"S1":125.0,"S2":92.5,"S3":118.0,"S4":118.0}, ecfg={"mode":"W5_T2_HARV_ONLY"})
    _run_probe("ArchC3_DM_S2H8_S4H15_Harv", _b_c_dm, ("S1","S2","S3","S4"), {"S1":15,"S2":8,"S3":10,"S4":15}, {"S1":125.0,"S2":92.0,"S3":118.0,"S4":118.0}, ecfg={"mode":"W5_T2_HARV_ONLY"})

    # 2. Arch A: Unified Domestic Mainline Super-Pool (IS-calibrated U-Score scale 0..100!)
    # Calibrate U_Score purely from IS expected return & Sharpe-adjusted alpha:
    # S1: base 88 + (sc-125)*1.2; S4: base 82 + (sc-118)*1.0; S3: base 74 + (sc-118)*1.5 + pol_any*12
    # S2: base 66 + (sc-91)*2.2 + pol_any*8; W6B: base 55 + (sc-55)*0.85 + pol_any*14
    def _b_arch_a(wm):
        s1_u = 88.0 + (gcol(dfs["S1"], "sc_orig") - 125.0) * 1.2
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", specs["S4_DM_Poison"]["terms"], wm)
        s4_u = 82.0 + (s4_sc - 118.0) * 1.0
        s3_sc = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", specs["S3_DM_PureSafe4"]["terms"], wm)
        s3_u = 75.0 + (s3_sc - 118.0) * 1.6 + wm * (10.0 * gcol(dfs["S3"], "pol_sw2_amp") + 4.0 * gcol(dfs["S3"], "pol_mkt_amp"))
        s2_sc = sim_e.apply_pure_demine(dfs["S2"], "sc_s2_l20", s2_dm_terms, wm)
        s2_u = 66.0 + (s2_sc - 91.0) * 2.1 + wm * (7.0 * gcol(dfs["S2"], "pol_sw2_amp"))
        w6b_u = 52.0 + (gcol(w6b, "sc_w6b_B") - 55.0) * 0.85 + wm * (14.0 * gcol(w6b, "pol_any_amp") + 3.0 * gcol(w6b, "pol_mkt_amp"))
        cm_u = 60.0 + (gcol(cm20, "sc_inst_t1o") - 84.0) * 1.8 + wm * (5.0 * gcol(cm20, "pol_any_amp"))
        dfs["S1"]["_u"], dfs["S4"]["_sc4"], dfs["S4"]["_u"] = s1_u, s4_sc, s4_u
        dfs["S3"]["_sc3"], dfs["S3"]["_u"] = s3_sc, s3_u
        dfs["S2"]["_sc2"], dfs["S2"]["_u"] = s2_sc, s2_u
        w6b["_u"], cm20["_u"] = w6b_u, cm_u
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "_u", 75.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_u", 75.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_u", 70.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_u", 65.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_u", 65.0, "sig_date", 2, extra_filter=w6b_b_ok, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_u", 65.0, "sig_date", 1, "tie_thermo", extra_filter=cm20["_gate"].to_numpy(bool), u_score_col="_u", pol_col="pol_any_amp", end_cutoff=VAL_HI),
        }
    _run_probe("ArchA1_Unified3Core_U74", _b_arch_a, ("S1","S4","S3","S2","W6B"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":8}, {"S1":88.0,"S4":82.0,"S3":74.0,"S2":74.0,"W6B":74.0}, arb="UNIFIED_U", ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=2, zte=("W6B",))
    _run_probe("ArchA2_Unified_AllDom_U76", _b_arch_a, ("S1","S4","S3","S2","W6B","CM20"), {"S1":15,"S4":20,"S3":10,"S2":10,"W6B":8,"CM20":4}, {"S1":88.0,"S4":82.0,"S3":75.0,"S2":76.0,"W6B":76.0,"CM20":76.0}, arb="UNIFIED_U", ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=2, zte=("W6B",))

    # 3. Arch B: Dual-Freq (Mid-Wave + Ultra-Short Spark 3-4d zero-jamming!)
    def _b_arch_b(wm):
        dfs["S3"]["_sc3"] = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", specs["S3_DM_PureSafe4"]["terms"], wm)
        dfs["S4"]["_sc4"] = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", specs["S4_DM_Poison"]["terms"], wm)
        dfs["S2"]["_sc2"] = sim_e.apply_pure_demine(dfs["S2"], "sc_s2_l20", s2_dm_terms, wm)
        cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5)
        eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc2", 89.0, "date", 1, "tie_orig", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc3", 115.0, "date", 1, tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc4", 115.0, "date", 1, is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "sc_inst_t1o", 85.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, end_cutoff=VAL_HI),
            "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "sc_w4b_erbo_base", 88.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, end_cutoff=VAL_HI),
        }
    _run_probe("ArchB1_DualFreq_CM89_H3_Fl3", _b_arch_b, ("S1","S3","S2","S4","CM20"), {"S1":15,"S2":10,"S3":10,"S4":20,"CM20":3}, {"S1":125.0,"S2":92.0,"S3":118.0,"S4":118.0,"CM20":89.0}, idl=("CM20",), fl=3, ecfg={"mode":"W5_T2_HARV_ONLY"})
    _run_probe("ArchB2_DualFreq_EB91_H3_Fl3", _b_arch_b, ("S1","S3","S2","S4","ERBO"), {"S1":15,"S2":10,"S3":10,"S4":20,"ERBO":3}, {"S1":125.0,"S2":92.0,"S3":118.0,"S4":118.0,"ERBO":91.0}, idl=("ERBO",), fl=3, ecfg={"mode":"W5_T2_HARV_ONLY"})

    # 4. Arch E (HEADLINE: Buwen Dual-Core First-Board + Mainwave, Policy as Super-Amplifier!)
    # Test E1 (Policy Standalone), E2 (Policy PURE Amplifier - 0 S1 trades!), E3 (Policy Amplifier + Ultra-High Trigger)
    # Also test fusing S2_elite into Mainwave & W6B (Mode B & Mode A) + S4 US Mapping complement!
    def _b_arch_e(wm):
        # First-Board (W6B Mode B) boosted by Policy Amplification
        w6b_e = gcol(w6b, "sc_w6b_B") + wm * (12.0 * gcol(w6b, "pol_any_amp") + 4.0 * gcol(w6b, "pol_mkt_amp"))
        w6b_a_e = gcol(w6b, "sc_w6b_A") + wm * (14.0 * gcol(w6b, "pol_any_amp") + 4.0 * gcol(w6b, "pol_mkt_amp"))
        # Mainwave (S3 PureSafe4 + Policy Boost)
        s3_e = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", specs["S3_DM_PureSafe4"]["terms"], wm) + wm * (4.0 * gcol(dfs["S3"], "pol_sw2_amp") + 1.5 * gcol(dfs["S3"], "pol_mkt_amp"))
        # Rotation (S2 De-mined + Policy Boost)
        s2_e = sim_e.apply_pure_demine(dfs["S2"], "sc_s2_l20", s2_dm_terms, wm) + wm * (3.0 * gcol(dfs["S2"], "pol_sw2_amp"))
        # S4 US Mapping De-mined
        s4_e = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", specs["S4_DM_Poison"]["terms"], wm)
        w6b["_eb"], w6b["_ea"] = w6b_e, w6b_a_e
        dfs["S3"]["_se3"], dfs["S2"]["_se2"], dfs["S4"]["_se4"] = s3_e, s2_e, s4_e
        return {
            "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "sc_orig", 120.0, "date", 1, "pol_sc", pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_se3", 115.0, "date", 1, pol_col="pol_any_amp", tags=tags, end_cutoff=VAL_HI),
            "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_se2", 89.0, "date", 1, "tie_orig", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=VAL_HI),
            "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_se4", 115.0, "date", 1, pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=VAL_HI),
            "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_eb", 60.0, "sig_date", 2, extra_filter=w6b_b_ok, pol_col="pol_any_amp", end_cutoff=VAL_HI),
            "W6B_A": build_ent_queue_from_df(w6b, hub, "W6B_A", "_ea", 60.0, "sig_date", 1, extra_filter=w6b_a_ok, pol_col="pol_any_amp", end_cutoff=VAL_HI),
        }

    # E1: Policy Standalone + Dual-Core (First-Board + Mainwave/S2) + S4
    _run_probe("ArchE1a_DualCore_W6B70_PolSA", _b_arch_e, ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":8}, {"S1":125.0,"S3":118.0,"S2":92.0,"S4":118.0,"W6B":70.0}, prio=("S1","S3","S2","S4","W6B"), idl=("W6B",), fl=2, ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=3, zte=("W6B",))
    _run_probe("ArchE1b_DualCore_W6B68_NoIdl", _b_arch_e, ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":8}, {"S1":125.0,"S3":118.0,"S2":92.5,"S4":118.0,"W6B":72.0}, prio=("S1","S3","W6B","S2","S4"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=4, zte=("W6B",))

    # E2: Policy PURE Super-Amplifier (ZERO standalone S1 trades!)
    _run_probe("ArchE2a_PureAmp_NoS1_W6B68", _b_arch_e, ("S3","S2","S4","W6B"), {"S3":10,"S2":10,"S4":20,"W6B":8}, {"S3":118.0,"S2":92.0,"S4":118.0,"W6B":68.0}, prio=("S3","W6B","S2","S4"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=5, zte=("W6B",))
    _run_probe("ArchE2b_PureAmp_NoS1_FB_ModeA", _b_arch_e, ("S3","S2","S4","W6B_A"), {"S3":10,"S2":10,"S4":20,"W6B_A":8}, {"S3":118.0,"S2":92.0,"S4":118.0,"W6B_A":68.0}, prio=("S3","W6B_A","S2","S4"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=5, zte=("W6B_A",))
    _run_probe("ArchE2c_PureAmp_PureFB_MW_NoS2", _b_arch_e, ("S3","S4","W6B"), {"S3":10,"S4":20,"W6B":8}, {"S3":118.0,"S4":118.0,"W6B":68.0}, prio=("S3","W6B","S4"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=5, zte=("W6B",))

    # E3: Policy Hybrid (Super-Amplifier + Ultra-High-Conviction S1 >= 132)
    _run_probe("ArchE3_Hybrid_Pol132_W6B68", _b_arch_e, ("S1","S3","S2","S4","W6B"), {"S1":15,"S3":10,"S2":10,"S4":20,"W6B":8}, {"S1":132.0,"S3":118.0,"S2":92.5,"S4":118.0,"W6B":70.0}, prio=("S1","S3","W6B","S2","S4"), ecfg={"mode":"W5_T2_HARV_ONLY"}, pol_ext=5, zte=("W6B",))

    print(f"[Step 2A Done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
