#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_r10_blind_vault_and_trunc.py — Single-shot blind VAULT R10 unboxing, 15-cell, raw-price & 2024-trunc audit."""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import CACHE_DIR, IS_LO, VLT_HI, W4B_DIR, WORK_DIR, load_unified_hub, pwl, rss_mb, slice_d15_metrics
from _w7a_graft_lib import build_pol_amp_delta_and_holds, compute_base_scores, graft_delta, load_w7a_tags, patch_w7a_exit
from _w7a_step4_audits import compute_paired_horizon_full, compute_w6b_6bin_all_regimes, verify_trunc_2024_sim
from _w7a_step4_helpers import audit_vault_raw_prices, eval_erbo_full_grafts, run_full_case

TH0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "W6B": 59.0}
H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W6B": 10}


def _mk_pol_hold(dfs: dict[str, pd.DataFrame], hub: dict[str, Any], fam: str, hval: int) -> dict[tuple[str, int, int], int]:
    df = dfs[fam.lower()]
    m_pol = (df["pol_amp_super_score"] >= 3.0) | (df["pol_amp_tech_match"] > 0.0)
    d2i, t2m = hub["d2i"], hub["t2m"]
    dc = "sig_date" if fam == "W6B" else "date"
    hm = {}
    for i in np.flatnonzero(m_pol):
        st = d2i.get(str(df[dc].iloc[i])[:10], -1)
        m = t2m.get(str(df["ticker"].iloc[i]), -1)
        if st >= 0 and m >= 0:
            hm[(fam, st, m)] = hval
    return hm


def run_main_r10() -> None:
    t0 = time.time()
    cal_df = pd.read_parquet(W4B_DIR.parent / "wave2_astock_thermometer/track_20cm_thermo/_cache/market_cal.parquet")
    rows = eval_erbo_full_grafts(cal_df)
    del cal_df; gc.collect()
    print(f"[R10 ERBO Done] RSS={rss_mb()} MB", flush=True)

    patch_w7a_exit(True)
    hub, siphon = load_unified_hub("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_full_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    bsc = compute_base_scores(dfs, hub)

    d_w6b_g7 = graft_delta(dfs["w6b"], "w6a_base", 1.00)
    d_w6b_pt = pwl(dfs["w6b"]["pol_amp_tech_match"], [0.0, 1.5, 4.0], [0.0, 1.5, 2.5])
    d_s3_g2 = graft_delta(dfs["s3"], "erbo_atom", 0.90)
    d_s3_ps = pwl(dfs["s3"]["pol_amp_super_score"], [0.0, 2.0, 5.0, 8.0], [0.0, 1.0, 2.0, 2.8])
    pa_w6b_sc, _ = build_pol_amp_delta_and_holds(dfs["w6b"], hub, "W6B", scale=1.20, date_col="sig_date", amp_h=15)
    pa_s3_sc, _ = build_pol_amp_delta_and_holds(dfs["s3"], hub, "S3", scale=0.80, date_col="date", amp_h=15)
    h_s2_15 = _mk_pol_hold(dfs, hub, "S2", 15)
    h_s2_20 = _mk_pol_hold(dfs, hub, "S2", 20)
    h_s3_15 = _mk_pol_hold(dfs, hub, "S3", 15)
    h_s3_20 = _mk_pol_hold(dfs, hub, "S3", 20)

    specs = [
        ("Base_P1_V34", "Baseline", "P1_V34", bsc, ("S1", "S2", "S3", "S4"), ("S1", "S3", "S2", "S4"), (), {}, True),
        ("Base_W6B_Standalone", "Baseline", "W6B", bsc, ("W6B",), ("W6B",), (), {}, False),
        ("Base_S2_Standalone", "Baseline", "S2", bsc, ("S2",), ("S2",), (), {}, False),
        ("Base_S3_Standalone", "Baseline", "S3", bsc, ("S3",), ("S3",), (), {}, False),
        ("Base_S4_Standalone", "Baseline", "S4", bsc, ("S4",), ("S4",), (), {}, False),
        ("HA0_P1_Minus_S1", "HypA_Policy", "P1", bsc, ("S2", "S3", "S4"), ("S3", "S2", "S4"), (), {}, False),
        ("HA1_S1_Standalone_H15", "HypA_Policy", "S1", bsc, ("S1",), ("S1",), (), {}, False),
        ("HA2_W6B_PolAmp_Score", "HypA_Policy", "W6B", {**bsc, "w6b": bsc["w6b"] + pa_w6b_sc}, ("W6B",), ("W6B",), (), {}, False),
        ("HA2b_W6B_Pol_OnlyTech_Sc", "HypA_Policy", "W6B", {**bsc, "w6b": bsc["w6b"] + d_w6b_pt}, ("W6B",), ("W6B",), (), {}, False),
        ("HA3_S2_Pol_Hold20", "HypA_Policy", "S2", bsc, ("S2",), ("S2",), (), h_s2_20, False),
        ("HA4a_S3_PolAmp_Score", "HypA_Policy", "S3", {**bsc, "s3": bsc["s3"] + pa_s3_sc}, ("S3",), ("S3",), (), {}, False),
        ("HA4c_S3_Pol_Hold20", "HypA_Policy", "S3", bsc, ("S3",), ("S3",), (), h_s3_20, False),
        ("HA6c_P1_PolH15_S2Only", "HypA_Policy", "P1_PolH15", bsc, ("S1", "S2", "S3", "S4"), ("S1", "S3", "S2", "S4"), (), h_s2_15, True),
        ("HA6d_P1_PolH15_S2S3", "HypA_Policy", "P1_PolH15_S2S3", bsc, ("S1", "S2", "S3", "S4"), ("S1", "S3", "S2", "S4"), (), {**h_s2_15, **h_s3_15}, True),
        ("HA6e_NoS1_P1_PolH15_S2S3", "HypA_Policy", "NoS1_PolH15", bsc, ("S2", "S3", "S4"), ("S3", "S2", "S4"), (), {**h_s2_15, **h_s3_15}, False),
        ("G1_ERBO_into_S2", "Cross_Graft", "S2", {**bsc, "s2": bsc["s2"] + graft_delta(dfs["s2"], "erbo_atom", 0.50)}, ("S2",), ("S2",), (), {}, False),
        ("G2_ERBO_into_S3", "Cross_Graft", "S3", {**bsc, "s3": bsc["s3"] + d_s3_g2}, ("S3",), ("S3",), (), {}, False),
        ("G3_ERBO_into_W6B", "Cross_Graft", "W6B", {**bsc, "w6b": bsc["w6b"] + graft_delta(dfs["w6b"], "erbo_atom", 1.20)}, ("W6B",), ("W6B",), (), {}, False),
        ("G4_CM20_into_S2", "Cross_Graft", "S2", {**bsc, "s2": bsc["s2"] + graft_delta(dfs["s2"], "cm20_atom", 0.45)}, ("S2",), ("S2",), (), {}, False),
        ("G5_CM20_into_W6B", "Cross_Graft", "W6B", {**bsc, "w6b": bsc["w6b"] + graft_delta(dfs["w6b"], "cm20_atom", 1.00)}, ("W6B",), ("W6B",), (), {}, False),
        ("G6_W6A_Base_into_S2", "Cross_Graft", "S2", {**bsc, "s2": bsc["s2"] + graft_delta(dfs["s2"], "w6a_base", 0.45)}, ("S2",), ("S2",), (), {}, False),
        ("G7_W6A_Base_into_W6B", "Cross_Graft", "W6B", {**bsc, "w6b": bsc["w6b"] + d_w6b_g7}, ("W6B",), ("W6B",), (), {}, False),
        ("G9_S3_Lead_into_S2", "Cross_Graft", "S2", {**bsc, "s2": bsc["s2"] + graft_delta(dfs["s2"], "s3_lead", 0.45)}, ("S2",), ("S2",), (), {}, False),
        ("G10_S4_USCat_into_W6B", "Cross_Graft", "W6B", {**bsc, "w6b": bsc["w6b"] + graft_delta(dfs["w6b"], "s4_us", 1.00)}, ("W6B",), ("W6B",), (), {}, False),
        ("G11_S4_USCat_into_S2", "Cross_Graft", "S2", {**bsc, "s2": bsc["s2"] + graft_delta(dfs["s2"], "s4_us", 0.50)}, ("S2",), ("S2",), (), {}, False),
        ("G12_W6B_CoiledDemine_into_S2", "Cross_Graft", "S2", {**bsc, "s2": bsc["s2"] + graft_delta(dfs["s2"], "w6b_coiled", 0.50)}, ("S2",), ("S2",), (), {}, False),
        ("Arch_B1_Core2_W6B_S3_Raw", "HypB_Backbone", "Core2_Raw", bsc, ("W6B", "S3"), ("S3", "W6B"), (), {}, False),
        ("Arch_B2_Core2_Grafted_Pol", "HypB_Backbone", "Core2_Graft", {**bsc, "w6b": bsc["w6b"] + d_w6b_g7 + d_w6b_pt, "s3": bsc["s3"] + d_s3_g2 + d_s3_ps}, ("W6B", "S3"), ("S3", "W6B"), (), {}, True),
        ("Arch_B3_W6B_G7_Plus_PolTech", "HypB_Backbone", "W6B_G7Pol", {**bsc, "w6b": bsc["w6b"] + d_w6b_g7 + d_w6b_pt}, ("W6B",), ("W6B",), (), {}, True),
        ("Arch_B4_ReplS2_S1_W6B_S4_Raw", "HypB_Backbone", "S1+W6B+S4", bsc, ("S1", "W6B", "S4"), ("S1", "W6B", "S4"), (), {}, True),
        ("Arch_B5_ReplS2_S1_W6BG7Pol_S4", "HypB_Backbone", "S1+W6BG7P+S4", {**bsc, "w6b": bsc["w6b"] + d_w6b_g7 + d_w6b_pt}, ("S1", "W6B", "S4"), ("S1", "W6B", "S4"), (), {}, True),
        ("Arch_B7_P1_Grafted_S3G2Pol_PolH15", "HypB_Backbone", "P1_Graft", {**bsc, "s3": bsc["s3"] + d_s3_g2 + d_s3_ps}, ("S1", "S2", "S3", "S4"), ("S1", "S3", "S2", "S4"), (), {**h_s2_15, **h_s3_15}, False),
        ("Arch_B8_5Way_P1_Plus_W6B_Idle", "HypB_Backbone", "5Way_Idle", {**bsc, "w6b": bsc["w6b"] + d_w6b_g7 + d_w6b_pt}, ("S1", "S2", "S3", "S4", "W6B"), ("S1", "S3", "S2", "S4", "W6B"), ("W6B",), {}, False),
    ]

    anchors, trades_keep, ref_curves = {}, {}, {}
    for eid, grp, blbl, scm, af, pr, idl, psh, r_anc in specs:
        row, tr, anc, r30 = run_full_case(eid, grp, blbl, hub, siphon, tags, dfs, scm, af, TH0, H0, pr, idl, psh, run_anchors=r_anc)
        rows.append(row)
        if r_anc:
            anchors[eid] = anc
            trades_keep[eid] = tr
        if eid in ("HA6c_P1_PolH15_S2Only", "Arch_B3_W6B_G7_Plus_PolTech"):
            ref_curves[eid if eid == "HA6c_P1_PolH15_S2Only" else "W6B_G7_PolTech"] = (r30["dates"], r30["daily_ret"])
        print(f"  {eid:32s} | IS={row['is_mult']:6.2f}x VAL={row['val_ex924']:5.2f}x VLT={row['vault_cont']:5.2f}x({row['vault_n']:2d},ex3={row['vault_ex3']:.2f}x) Y26={row['y2026']:5.2f}x FULL={row['full_mult']:7.2f}x(ex3={row['full_ex3']:.2f}x,120={row['mult_120bps']:.2f}x) MDD={row['full_mdd']:6.2f}%", flush=True)

    pd.DataFrame(rows).to_csv(WORK_DIR / "cross_graft_experiments.csv", index=False)
    best_tr = trades_keep["HA6c_P1_PolH15_S2Only"]
    best_tr.to_csv(WORK_DIR / "trades_best.csv", index=False)
    trades_keep["Arch_B3_W6B_G7_Plus_PolTech"].to_csv(CACHE_DIR / "trades_w6b_grafted.csv", index=False)
    trades_keep["Arch_B2_Core2_Grafted_Pol"].to_csv(CACHE_DIR / "trades_core2_grafted.csv", index=False)

    # 15-cell smoothness in FULL & VAULT for key champions
    grids = {}
    for gnm, fn_sc, af, pr, hfn in [
        ("W6B_Base", lambda w: bsc, ("W6B",), ("W6B",), None),
        ("Arch_B3_W6B_G7_Plus_PolTech", lambda w: {**bsc, "w6b": bsc["w6b"] + w * (d_w6b_g7 + d_w6b_pt)}, ("W6B",), ("W6B",), None),
        ("Arch_B2_Core2_Grafted_Pol", lambda w: {**bsc, "w6b": bsc["w6b"] + w * (d_w6b_g7 + d_w6b_pt), "s3": bsc["s3"] + w * (d_s3_g2 + d_s3_ps)}, ("W6B", "S3"), ("S3", "W6B"), None),
        ("HA6c_P1_PolH15_S2Only", lambda w: bsc, ("S1", "S2", "S3", "S4"), ("S1", "S3", "S2", "S4"), lambda w: _mk_pol_hold(dfs, hub, "S2", int(round(10 + 5 * w)))),
        ("Arch_B5_ReplS2_S1_W6BG7Pol_S4", lambda w: {**bsc, "w6b": bsc["w6b"] + w * (d_w6b_g7 + d_w6b_pt)}, ("S1", "W6B", "S4"), ("S1", "W6B", "S4"), None),
    ]:
        cells = []
        for wm in (0.8, 1.0, 1.2):
            scm = fn_sc(wm)
            psh = hfn(wm) if hfn else {}
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th = {k: v + off for k, v in TH0.items()}
                rw, _, _, _ = run_full_case(f"{gnm}_{wm}_{off}", "G15", gnm, hub, siphon, tags, dfs, scm, af, th, H0, pr, (), psh)
                cells.append({"wm": wm, "off": off, "full": rw["full_mult"], "vault": rw["vault_cont"], "val": rw["val_ex924"]})
        grids[gnm] = {
            "full_min": min(c["full"] for c in cells), "full_med": round(float(np.median([c["full"] for c in cells])), 4), "full_max": max(c["full"] for c in cells),
            "vault_min": min(c["vault"] for c in cells), "vault_med": round(float(np.median([c["vault"] for c in cells])), 4),
            "val_min": min(c["val"] for c in cells), "val_med": round(float(np.median([c["val"] for c in cells])), 4),
        }
        print(f"  [Grid15 {gnm}] FULL={grids[gnm]['full_min']:.2f}..{grids[gnm]['full_med']:.2f}..{grids[gnm]['full_max']:.2f}x | VLT={grids[gnm]['vault_min']:.2f}..{grids[gnm]['vault_med']:.2f}x", flush=True)

    mono = compute_w6b_6bin_all_regimes(dfs["w6b"], hub, bsc["w6b"], bsc["w6b"] + d_w6b_g7 + d_w6b_pt)
    paired_h = compute_paired_horizon_full(hub, siphon, tags, dfs, bsc)
    raw_audit = {k: audit_vault_raw_prices(tr) for k, tr in trades_keep.items()}
    np.savez(CACHE_DIR / "r10_ref_curves.npz",
             p1_dates=ref_curves["HA6c_P1_PolH15_S2Only"][0], p1_ret=ref_curves["HA6c_P1_PolH15_S2Only"][1],
             w6_dates=ref_curves["W6B_G7_PolTech"][0], w6_ret=ref_curves["W6B_G7_PolTech"][1])
    del hub, siphon, dfs, tags, bsc; gc.collect()

    trunc_p = subprocess.run([sys.executable, __file__, "--part", "trunc"], capture_output=True, text=True, check=True)
    trunc_res = json.loads(trunc_p.stdout.strip().splitlines()[-1])

    s1_sum = json.loads((CACHE_DIR / "step1_synergy_summary.json").read_text())
    s2_sum = json.loads((CACHE_DIR / "step2_factor_summary.json").read_text())
    summary = {
        "as_of_date": VLT_HI,
        "rounds": ["R0_Task1_Strategy_Smash", "R1_R2_Task2_2000_PIT_Purge", "R3_R9_Task3_ISVAL_CrossGraft_HypAB", "R10_Blind_VAULT_And_2024_Trunc"],
        "scorecard_definitions": {
            "sc_w6b_grafted": "sc_w6b_base + sc_w6a_dual_scis (t2_scis_t4, t2_scis_amt_surge, t2_scis_waves10, t2_dual_sp2, -ex10) + sc_pol_tech_match",
            "sc_s3_grafted": "S3_score + sc_erbo_atom (bias_ma20, vol_compress, q1_streak, -q1_decay) + sc_pol_super_score",
            "sc_pol_hold_amp": "10d -> 15d (S2) / 20d (S2/S3) when pol_amp_super_score >= 3.0 or pol_amp_tech_match > 0",
        },
        "monotonicity_6bin": mono,
        "oos_vault_summary": {r["exp_id"]: {"vault": r["vault_cont"], "vault_ex3": r["vault_ex3"], "full": r["full_mult"], "full_ex3": r["full_ex3"]} for r in rows},
        "anchors": anchors,
        "grid15": grids,
        "locked_entry_paired_horizon": paired_h,
        "raw_price_audit": raw_audit,
        "trunc_20241231_audit": trunc_res,
        "task1_synergy": s1_sum,
        "task2_factor_sweep": s2_sum,
        "elapsed_s": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
    }
    (WORK_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 4 R10 Done in {summary['elapsed_s']}s] Peak RSS={summary['peak_rss_mb']} MB | trunc={trunc_res}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="main", choices=["main", "trunc"])
    args = ap.parse_args()
    if args.part == "trunc":
        z = np.load(CACHE_DIR / "r10_ref_curves.npz", allow_pickle=False)
        res = verify_trunc_2024_sim({"HA6c_P1_PolH15_S2Only": (z["p1_dates"], z["p1_ret"]), "W6B_G7_PolTech": (z["w6_dates"], z["w6_ret"])})
        print(json.dumps(res, ensure_ascii=False))
    else:
        run_main_r10()
