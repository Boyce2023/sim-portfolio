#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_cross_graft_and_hypotheses.py — Strictly IS+VAL_EX924 discovery for Hypothesis A/B & 12 Cross-Grafts (ZERO VAULT)."""
from __future__ import annotations

import gc
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import CACHE_DIR, IS_LO, VAL_HI, W4B_DIR, load_unified_hub, rss_mb
from _w7a_graft_lib import (
    build_pol_amp_delta_and_holds,
    compute_base_scores,
    graft_delta,
    load_w7a_tags,
    patch_w7a_exit,
)
from _w7a_step3_helpers import eval_erbo_iv_grafts, run_iv_case

TH_BASE = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "W6B": 59.0}
H_BASE = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W6B": 10}


def main() -> None:
    t0 = time.time()
    cal_df = pd.read_parquet(W4B_DIR.parent / "wave2_astock_thermometer/track_20cm_thermo/_cache/market_cal.parquet")
    erbo_rows = eval_erbo_iv_grafts(cal_df)
    del cal_df; gc.collect()
    print(f"[Step 3A ERBO Done] RSS={rss_mb()} MB", flush=True)
    for r in erbo_rows:
        print(f"  {r['exp_id']:26s} | IS={r['is_mult']:.4f}x({r['is_n']}) VAL={r['val_ex924']:.4f}x({r['val_n']}) IV={r['iv_mult']:.4f}x MDD={r['iv_mdd']}%")

    patch_w7a_exit(ext_zt_w6b=True)
    hub, siphon = load_unified_hub("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_iv_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    base_sc = compute_base_scores(dfs, hub)

    results: list[dict[str, Any]] = list(erbo_rows)
    def _run(eid, grp, blbl, sc_over=None, af=("S1","S2","S3","S4"), th=None, hl=None, pr=("S1","S3","S2","S4"), idl=(), psh=None):
        scm = {**base_sc, **(sc_over or {})}
        r = run_iv_case(eid, grp, blbl, hub, siphon, tags, dfs, scm, af, th or TH_BASE, hl or H_BASE, pr, idl, psh)
        results.append(r)
        print(f"  {eid:30s} | IS={r['is_mult']:6.3f}x({r['is_n']:2d}) VAL={r['val_ex924']:6.3f}x({r['val_n']:2d}) IV={r['iv_mult']:7.3f}x MDD={r['iv_mdd']:6.2f}% Cal={r['iv_calmar']:4.2f}", flush=True)
        return r

    print("\n=== [0] Baselines (IS+VAL_EX924 <= 2025-06-30) ===")
    _run("Base_P1_V34", "Baseline", "P1_V34")
    _run("Base_W6B_Standalone", "Baseline", "W6B", af=("W6B",), pr=("W6B",))
    _run("Base_S2_Standalone", "Baseline", "S2", af=("S2",), pr=("S2",))
    _run("Base_S3_Standalone", "Baseline", "S3", af=("S3",), pr=("S3",))
    _run("Base_S4_Standalone", "Baseline", "S4", af=("S4",), pr=("S4",))

    print("\n=== [1] Hypothesis A: Policy Super-Amplifier vs Standalone S1 ===")
    _run("HA0_P1_Minus_S1", "HypA_Policy", "P1", af=("S2","S3","S4"), pr=("S3","S2","S4"))
    _run("HA1_S1_Standalone_H15", "HypA_Policy", "S1", af=("S1",), pr=("S1",))

    pa_w6b_sc, pa_w6b_h = build_pol_amp_delta_and_holds(dfs["w6b"], hub, "W6B", scale=1.20, date_col="sig_date", amp_h=15)
    pa_s3_sc, pa_s3_h = build_pol_amp_delta_and_holds(dfs["s3"], hub, "S3", scale=0.80, date_col="date", amp_h=15)
    pa_s2_sc, pa_s2_h = build_pol_amp_delta_and_holds(dfs["s2"], hub, "S2", scale=0.50, date_col="date", amp_h=15)

    _run("HA2_W6B_PolAmp_Score", "HypA_Policy", "W6B", {"w6b": base_sc["w6b"] + pa_w6b_sc}, af=("W6B",), pr=("W6B",))
    _run("HA3a_W6B_PolAmp_Hold15", "HypA_Policy", "W6B", af=("W6B",), pr=("W6B",), psh=pa_w6b_h)
    _run("HA3b_W6B_PolAmp_Both", "HypA_Policy", "W6B", {"w6b": base_sc["w6b"] + pa_w6b_sc}, af=("W6B",), pr=("W6B",), psh=pa_w6b_h)
    _run("HA4a_S3_PolAmp_Score", "HypA_Policy", "S3", {"s3": base_sc["s3"] + pa_s3_sc}, af=("S3",), pr=("S3",))
    _run("HA4b_S3_PolAmp_Both", "HypA_Policy", "S3", {"s3": base_sc["s3"] + pa_s3_sc}, af=("S3",), pr=("S3",), psh=pa_s3_h)
    _run("HA5a_S2_PolAmp_Score", "HypA_Policy", "S2", {"s2": base_sc["s2"] + pa_s2_sc}, af=("S2",), pr=("S2",))
    _run("HA5b_S2_PolAmp_Both", "HypA_Policy", "S2", {"s2": base_sc["s2"] + pa_s2_sc}, af=("S2",), pr=("S2",), psh=pa_s2_h)

    _run("HA6_Core2_W6B_S3_Raw", "HypB_Backbone", "W6B+S3", af=("W6B","S3"), pr=("S3","W6B"))
    _run("HA6_Core2_W6B_S3_PlusS1", "HypB_Backbone", "W6B+S3+S1", af=("S1","S3","W6B"), pr=("S1","S3","W6B"))
    _run("HA6_Core2_PolAmp_NoS1", "HypA_Policy", "W6B+S3+PolAmp",
         {"w6b": base_sc["w6b"] + pa_w6b_sc, "s3": base_sc["s3"] + pa_s3_sc},
         af=("W6B","S3"), pr=("S3","W6B"), psh={**pa_w6b_h, **pa_s3_h})
    _run("HA6c_P1_MinusS1_PolAmp", "HypA_Policy", "P1_noS1_PolAmp",
         {"s2": base_sc["s2"] + pa_s2_sc, "s3": base_sc["s3"] + pa_s3_sc},
         af=("S2","S3","S4"), pr=("S3","S2","S4"), psh={**pa_s2_h, **pa_s3_h})

    print("\n=== [2] 12 Cross-Strategy Atomic Grafts (IS+VAL_EX924) ===")
    graft_specs = [
        ("G1_ERBO_into_S2", "s2", ("S2",), ("S2",), "erbo_atom", 0.50),
        ("G2_ERBO_into_S3", "s3", ("S3",), ("S3",), "erbo_atom", 0.90),
        ("G3_ERBO_into_W6B", "w6b", ("W6B",), ("W6B",), "erbo_atom", 1.20),
        ("G4_CM20_into_S2", "s2", ("S2",), ("S2",), "cm20_atom", 0.45),
        ("G5_CM20_into_W6B", "w6b", ("W6B",), ("W6B",), "cm20_atom", 1.00),
        ("G6_W6A_Base_into_S2", "s2", ("S2",), ("S2",), "w6a_base", 0.45),
        ("G7_W6A_Base_into_W6B", "w6b", ("W6B",), ("W6B",), "w6a_base", 1.00),
        ("G9_S3_Lead_into_S2", "s2", ("S2",), ("S2",), "s3_lead", 0.45),
        ("G10_S4_USCat_into_W6B", "w6b", ("W6B",), ("W6B",), "s4_us", 1.00),
        ("G11_S4_USCat_into_S2", "s2", ("S2",), ("S2",), "s4_us", 0.50),
        ("G12_W6B_CoiledDemine_into_S2", "s2", ("S2",), ("S2",), "w6b_coiled", 0.50),
    ]
    for eid, fk, af, pr, gk, sc_g in graft_specs:
        dlt = graft_delta(dfs[fk], gk, scale=sc_g)
        _run(eid, "Cross_Graft", fk.upper(), {fk: base_sc[fk] + dlt}, af=af, pr=pr)

    # Also test P1 priority / W6B+P1 synergy baselines in IS+VAL
    print("\n=== [3] Backbone Co-Evolution Exploration (IS+VAL_EX924) ===")
    _run("BB0_Core2_W6B_PrioOverS3", "HypB_Backbone", "W6B>S3", af=("W6B","S3"), pr=("W6B","S3"))
    _run("BB1_P1_Plus_W6B_Idle", "HypB_Backbone", "P1+W6B_Idle", af=("S1","S2","S3","S4","W6B"), pr=("S1","S3","S2","S4","W6B"), idl=("W6B",))
    _run("BB2_P1_Plus_W6B_Prio", "HypB_Backbone", "P1+W6B_Prio", af=("S1","S2","S3","S4","W6B"), pr=("S1","S3","W6B","S2","S4"))

    (CACHE_DIR / "step3_phase_a_iv.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 3 Phase A Done in {time.time()-t0:.1f}s] RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
