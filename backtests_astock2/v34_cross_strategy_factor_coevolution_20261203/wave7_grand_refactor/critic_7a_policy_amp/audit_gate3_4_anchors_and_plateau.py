#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit Gates 3 & 4: All 12 Monthly 2025 Anchors, Hold Duration Plateau, All-4 Threshold Perturbation & Yearly Breakdown."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W7A_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_a_smash_and_prune")
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/critic_7a_policy_amp")
sys.path.insert(0, str(W7A_DIR))

from _w7a_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, load_unified_hub, rss_mb, slice_d15_metrics
from _w7a_graft_lib import compute_base_scores, load_w7a_tags, patch_w7a_exit
import w5_sim_engine as sim_e

assert "yfinance" not in sys.modules

TH0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
ANCHORS_12 = [f"2025-{m:02d}-01" for m in range(1, 13)]


def ex_n_mult(tr: pd.DataFrame, n: int) -> float:
    if tr.empty or len(tr) <= n:
        return 1.0
    sr = np.sort(1.0 + tr["ret"].to_numpy(float))
    return round(float(np.prod(sr[:-n])), 4)


def main() -> None:
    patch_w7a_exit(True)
    hub, siphon = load_unified_hub("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_full_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    bsc = compute_base_scores(dfs, hub)
    del dfs["w6b"]; gc.collect()

    d2i, t2m = hub["d2i"], hub["t2m"]
    m_s2 = ((dfs["s2"]["pol_amp_super_score"] >= 3.0) | (dfs["s2"]["pol_amp_tech_match"] > 0.0)).to_numpy()
    m_s3 = ((dfs["s3"]["pol_amp_super_score"] >= 3.0) | (dfs["s3"]["pol_amp_tech_match"] > 0.0)).to_numpy()

    def mk_hold_idx(fam: str, mask: np.ndarray):
        df = dfs[fam.lower()]
        keys = []
        for i in np.flatnonzero(mask):
            st = d2i.get(str(df["date"].iloc[i])[:10], -1)
            m = t2m.get(str(df["ticker"].iloc[i]), -1)
            if st >= 0 and m >= 0:
                keys.append((fam, st, m))
        return keys

    s2_keys = mk_hold_idx("S2", m_s2)
    s3_keys = mk_hold_idx("S3", m_s3)

    def mk_psh(use_s2: bool, use_s3: bool, h: int, mask_s2=None, mask_s3=None):
        psh = {}
        k2 = s2_keys if mask_s2 is None else mk_hold_idx("S2", mask_s2)
        k3 = s3_keys if mask_s3 is None else mk_hold_idx("S3", mask_s3)
        if use_s2:
            for k in k2:
                psh[k] = h
        if use_s3:
            for k in k3:
                psh[k] = h
        return psh

    q_v3_0 = {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", TH0[f], end_cutoff=VLT_HI) for f in ("S1", "S2", "S3", "S4")}

    def run_sim(q_v3, th, psh, start=IS_LO, end=VLT_HI, bps=30.0):
        return sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, ("S1", "S2", "S3", "S4"), start, end, bps, "fusion", th, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": psh}, None, prio_order=("S1", "S3", "S2", "S4"))

    # =========================================================================
    # GATE 3: All 12 Monthly 2025 Reset Anchors (clean_no_yield)
    # =========================================================================
    print("=== GATE 3: 12 Monthly 2025 Anchors ===")
    anchor_cfgs = [
        ("P1_Base", {}),
        ("P1_S2Pol_15d", mk_psh(True, False, 15)),
        ("P1_S2Pol_20d", mk_psh(True, False, 20)),
        ("P1_S2S3Pol_15d", mk_psh(True, True, 15)),
        ("P1_S2S3Pol_20d", mk_psh(True, True, 20)),
    ]
    anc_table = {c[0]: {} for c in anchor_cfgs}
    for ad in ANCHORS_12:
        line = [f"{ad}"]
        for nm, psh in anchor_cfgs:
            ra = run_sim(q_v3_0, TH0, psh, start=ad, end=VLT_HI, bps=30.0)
            m = slice_d15_metrics(ra, ad, VLT_HI)
            anc_table[nm][ad] = {
                "mult": m["mult"], "ex3": m["ex3_mult"], "mdd": m["mdd_pct"],
                "calmar": m["calmar"], "n": m["n"], "wr": m["wr_pct"],
                "start_actual": str(ra["dates"][0]),
            }
            line.append(f"{nm}={m['mult']:.2f}x(ex3={m['ex3_mult']:.2f}x,mdd={m['mdd_pct']:.1f}%,n={m['n']})")
        print("  " + " | ".join(line))

    # Win/Tie/Loss vs P1_Base
    anc_summary = {}
    for nm, _ in anchor_cfgs:
        vals = [anc_table[nm][ad]["mult"] for ad in ANCHORS_12]
        ex3s = [anc_table[nm][ad]["ex3"] for ad in ANCHORS_12]
        mdds = [anc_table[nm][ad]["mdd"] for ad in ANCHORS_12]
        bvals = [anc_table["P1_Base"][ad]["mult"] for ad in ANCHORS_12]
        w = sum(v > bv + 1e-6 for v, bv in zip(vals, bvals))
        t = sum(abs(v - bv) <= 1e-6 for v, bv in zip(vals, bvals))
        l = sum(v < bv - 1e-6 for v, bv in zip(vals, bvals))
        anc_summary[nm] = {
            "wtl_vs_p1": f"{w}/{t}/{l}",
            "min_mult": round(min(vals), 4), "med_mult": round(float(np.median(vals)), 4), "max_mult": round(max(vals), 4),
            "min_ex3": round(min(ex3s), 4), "med_ex3": round(float(np.median(ex3s)), 4),
            "worst_mdd": round(min(mdds), 2), "med_mdd": round(float(np.median(mdds)), 2),
        }
        print(f"  Summary {nm:16s} | W/T/L={w}/{t}/{l} | min/med/max={min(vals):.2f}/{np.median(vals):.2f}/{max(vals):.2f}x | ex3 min/med={min(ex3s):.2f}/{np.median(ex3s):.2f}x | worst_mdd={min(mdds):.2f}%")

    # =========================================================================
    # GATE 4A: Hold Duration Plateau (10, 12, 14, 15, 16, 18, 20, 25)
    # =========================================================================
    print("\n=== GATE 4A: Policy Hold Duration Plateau ===")
    plateau = {"S2Only": [], "S2S3": []}
    for grp, use_s3 in [("S2Only", False), ("S2S3", True)]:
        print(f"  --- {grp} ---")
        for h in (10, 12, 14, 15, 16, 18, 20, 25):
            psh = {} if h == 10 else mk_psh(True, use_s3, h)
            r30 = run_sim(q_v3_0, TH0, psh, bps=30.0)
            r120 = run_sim(q_v3_0, TH0, psh, bps=120.0)
            mf = slice_d15_metrics(r30, IS_LO, VLT_HI)
            mi = slice_d15_metrics(r30, IS_LO, IS_HI)
            mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
            mv_all = slice_d15_metrics(r30, VAL_LO, VAL_HI, exclude_924=False)
            mvlt = slice_d15_metrics(r30, VLT_LO, VLT_HI)
            m120 = slice_d15_metrics(r120, IS_LO, VLT_HI)
            ex5_full = ex_n_mult(r30["trades"], 5)
            # Yearly mults
            yrs = {}
            for y in range(2021, 2027):
                ylo, yhi = f"{y}-01-01", (VLT_HI if y == 2026 else f"{y}-12-31")
                yrs[str(y)] = slice_d15_metrics(r30, ylo, yhi)["mult"]
            row = {
                "h": h, "full": mf["mult"], "full_ex3": mf["ex3_mult"], "full_ex5": ex5_full,
                "m120": m120["mult"], "is": mi["mult"], "val_ex924": mv["mult"], "val_incl924": mv_all["mult"],
                "vault": mvlt["mult"], "vault_ex3": mvlt["ex3_mult"], "vault_n": mvlt["n"],
                "mdd": mf["mdd_pct"], "calmar": mf["calmar"], "n": mf["n"], "wr": mf["wr_pct"], "yearly": yrs,
            }
            plateau[grp].append(row)
            print(f"    H={h:2d}d | FULL={mf['mult']:7.2f}x (ex3={mf['ex3_mult']:6.2f}x, ex5={ex5_full:5.2f}x, 120={m120['mult']:6.2f}x) | IS={mi['mult']:5.2f}x VALex={mv['mult']:5.2f}x VLT={mvlt['mult']:5.2f}x(ex3={mvlt['ex3_mult']:.2f}x) | MDD={mf['mdd_pct']:.2f}% Cal={mf['calmar']:.2f} | yrs={yrs}")

    # =========================================================================
    # GATE 4B: All-4 Simultaneous Threshold Offset (-2..+2) x Policy Param Grid
    # =========================================================================
    print("\n=== GATE 4B: All-4 Threshold Perturbation (-2..+2) & Policy Grid ===")
    # First: pure all4 threshold offsets (-2,-1,0,+1,+2) with fixed policy hold or Base_P1
    all4_grids = {}
    q_by_off = {}
    for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
        th = {k: v + off for k, v in TH0.items()}
        q_by_off[off] = (th, {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", th[f], end_cutoff=VLT_HI) for f in ("S1", "S2", "S3", "S4")})

    # Also test weight/hold multipliers (0.8, 1.0, 1.2) x all4 off (-2..+2) = 15 cells, PLUS pol_sup_thr (2.0, 2.5, 3.0, 3.5, 4.0)
    for nm, spec_fn in [
        ("Base_P1_All4Off", lambda off, wm: ({}, {})),
        ("S2Pol_HoldGrid14_15_16_x_All4", lambda off, wm: (mk_psh(True, False, int(round(10 + 5 * wm))), {})),
        ("S2Pol_HoldGrid12_15_20_x_All4", lambda off, wm: (mk_psh(True, False, {0.8: 12, 1.0: 15, 1.2: 20}[wm]), {})),
        ("S2Pol20_x_All4", lambda off, wm: (mk_psh(True, False, {0.8: 16, 1.0: 20, 1.2: 24}[wm]), {})),
        ("S2S3Pol_HoldGrid14_15_16_x_All4", lambda off, wm: (mk_psh(True, True, int(round(10 + 5 * wm))), {})),
        ("S2S3Pol_HoldGrid12_15_20_x_All4", lambda off, wm: (mk_psh(True, True, {0.8: 12, 1.0: 15, 1.2: 20}[wm]), {})),
    ]:
        cells = []
        wms = (1.0,) if nm == "Base_P1_All4Off" else (0.8, 1.0, 1.2)
        for wm in wms:
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th, qv = q_by_off[off]
                psh, _ = spec_fn(off, wm)
                r = run_sim(qv, th, psh, bps=30.0)
                mf = slice_d15_metrics(r, IS_LO, VLT_HI)
                mvlt = slice_d15_metrics(r, VLT_LO, VLT_HI)
                mv = slice_d15_metrics(r, VAL_LO, VAL_HI, exclude_924=True)
                cells.append({
                    "wm": wm, "off": off, "full": mf["mult"], "full_ex3": mf["ex3_mult"],
                    "vault": mvlt["mult"], "val_ex924": mv["mult"], "mdd": mf["mdd_pct"], "calmar": mf["calmar"],
                })
        all4_grids[nm] = {
            "n_cells": len(cells),
            "full_min": round(min(c["full"] for c in cells), 4),
            "full_med": round(float(np.median([c["full"] for c in cells])), 4),
            "full_max": round(max(c["full"] for c in cells), 4),
            "vault_min": round(min(c["vault"] for c in cells), 4),
            "vault_med": round(float(np.median([c["vault"] for c in cells])), 4),
            "val_min": round(min(c["val_ex924"] for c in cells), 4),
            "val_med": round(float(np.median([c["val_ex924"] for c in cells])), 4),
            "worst_mdd": round(min(c["mdd"] for c in cells), 2),
            "med_mdd": round(float(np.median([c["mdd"] for c in cells])), 2),
            "cells": cells,
        }
        g = all4_grids[nm]
        print(f"  {nm:32s} | FULL min/med/max={g['full_min']:.2f}/{g['full_med']:.2f}/{g['full_max']:.2f}x | VLT min/med={g['vault_min']:.2f}/{g['vault_med']:.2f}x | VAL min/med={g['val_min']:.2f}/{g['val_med']:.2f}x | worstMDD={g['worst_mdd']:.2f}%")

    # Also test Base_P1 with H_base +/- 20% (to verify where 80.37x / 27.90x came from)
    p1_15 = []
    for hm in (0.8, 1.0, 1.2):
        hc_m = {"mode": "FIXED", "holds": {k: int(round(v * hm)) for k, v in H0.items()}}
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th, qv = q_by_off[off]
            r = sim_e.run_w5_sim(hub, siphon, qv, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", th, hc_m, {"mode": "FIXED"}, None, prio_order=("S1", "S3", "S2", "S4"))
            mf = slice_d15_metrics(r, IS_LO, VLT_HI)
            mvlt = slice_d15_metrics(r, VLT_LO, VLT_HI)
            p1_15.append({"hm": hm, "off": off, "full": mf["mult"], "vault": mvlt["mult"], "mdd": mf["mdd_pct"]})
    print(f"  Base_P1_15cell(H*0.8/1/1.2 x off-2..2)| FULL min/med/max={min(c['full'] for c in p1_15):.2f}/{np.median([c['full'] for c in p1_15]):.2f}/{max(c['full'] for c in p1_15):.2f}x | VLT min/med={min(c['vault'] for c in p1_15):.2f}/{np.median([c['vault'] for c in p1_15]):.2f}x | worstMDD={min(c['mdd'] for c in p1_15):.2f}%")

    # Policy score threshold neighborhood (sup >= 2.0..4.0) x hold (14,15,16)
    print("\n=== GATE 4C: Policy Score Threshold (sup >= 2.0..4.0) x Hold (14,15,16) ===")
    pol_thr_grid = {}
    for nm, use_s3 in [("S2Only", False), ("S2S3", True)]:
        pcells = []
        for sthr in (2.0, 2.5, 3.0, 3.5, 4.0):
            ms2 = ((dfs["s2"]["pol_amp_super_score"] >= sthr) | (dfs["s2"]["pol_amp_tech_match"] > 0.0)).to_numpy()
            ms3 = ((dfs["s3"]["pol_amp_super_score"] >= sthr) | (dfs["s3"]["pol_amp_tech_match"] > 0.0)).to_numpy()
            for h in (14, 15, 16):
                psh = mk_psh(True, use_s3, h, mask_s2=ms2, mask_s3=ms3)
                r = run_sim(q_v3_0, TH0, psh, bps=30.0)
                mf = slice_d15_metrics(r, IS_LO, VLT_HI)
                mvlt = slice_d15_metrics(r, VLT_LO, VLT_HI)
                pcells.append({"sup_thr": sthr, "h": h, "full": mf["mult"], "vault": mvlt["mult"], "mdd": mf["mdd_pct"]})
        pol_thr_grid[nm] = pcells
        print(f"  {nm:8s} (15 cells) | FULL min/med/max={min(c['full'] for c in pcells):.2f}/{np.median([c['full'] for c in pcells]):.2f}/{max(c['full'] for c in pcells):.2f}x | VLT min/med={min(c['vault'] for c in pcells):.2f}/{np.median([c['vault'] for c in pcells]):.2f}x | worstMDD={min(c['mdd'] for c in pcells):.2f}%")

    out = {
        "gate3_anchors_12": anc_table,
        "gate3_summary": anc_summary,
        "gate4_plateau": plateau,
        "gate4_all4_grids": all4_grids,
        "gate4_p1_15cell_ref": p1_15,
        "gate4_pol_thr_grid": pol_thr_grid,
        "peak_rss_mb": rss_mb(),
    }
    (OUT_DIR / "audit_gate3_4.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nDone Gate 3+4. Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
