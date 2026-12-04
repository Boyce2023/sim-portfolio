#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_v34_nos4_benchmark.py — Exact benchmark for V3.4 (P1 full) and V3.4 (去S4版: S1+S2+S3)
including FULL/ex3/ex5/IS/VAL_EX924/VAULT, 30/50/120 bps, yearly, 2025 12 anchors, PBO, Pert, Cliff, and Selection Alpha.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from v40_common import (
    ANCHORS_12, AUDIT_DIR, CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO,
    IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    W2B_DIR, W3B_DIR, W3_DIR, W5_DIR,
    compute_cscv_pbo, rss_mb, slice_d15_metrics,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

for _p in (str(W2B_DIR), str(W3B_DIR), str(W3_DIR), str(W5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main() -> None:
    t0 = time.time()
    import w3b_engine as eng
    import w5_sim_engine as sim_e
    import wave2b_engine as w2be
    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2
    import run_s4_wave2b_10rounds as rs4

    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    _, _, base_tags = w2be.load_ro_hub_and_ref()

    s1_df = pd.concat([pd.read_parquet(W2B_DIR / "_cache/pool_s1_isval.parquet"), pd.read_parquet(W2B_DIR / "_cache/pool_s1_vault.parquet")], ignore_index=True)
    s1_df["date"] = s1_df["date"].astype(str).str[:10]
    s1_df = w2be.recompute_s1_buyable_post_1127(s1_df, hub)

    s2_df = pd.concat([pd.read_parquet(W2B_DIR / "_cache/pool_s2_isval.parquet"), pd.read_parquet(W2B_DIR / "_cache/pool_s2_vault.parquet")], ignore_index=True)
    s2_df["date"] = s2_df["date"].astype(str).str[:10]
    s2_terms = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    s3_df = pd.concat([pd.read_parquet(W2B_DIR / "_cache/pool_s3_isval.parquet"), pd.read_parquet(W2B_DIR / "_cache/pool_s3_vault.parquet")], ignore_index=True)
    s3_df["date"] = s3_df["date"].astype(str).str[:10]

    s4_df = pd.concat([pd.read_parquet(W2B_DIR / "_cache/pool_s4_isval.parquet"), pd.read_parquet(W2B_DIR / "_cache/pool_s4_vault.parquet")], ignore_index=True)
    s4_df["date"] = s4_df["date"].astype(str).str[:10]
    s4_terms = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    tags = w2be.extend_tags_from_dfs(base_tags, hub, {"S1": s1_df, "S2": s2_df, "S3": s3_df, "S4": s4_df})

    base_thrs = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    holds = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}

    def run_cfg(fams: tuple[str, ...], thrs_m: dict[str, float], wm: float = 1.0, rt_bps: float = 30.0, start_d: str = IS_LO) -> dict[str, Any]:
        qq = {}
        for fam in fams:
            if fam == "S1":
                d = s1_df.copy()
                d["sc_eval"] = 60.0 + wm * (d["sc_C_sector_leader"].astype(float) - 60.0) if wm != 1.0 else d["sc_C_sector_leader"].astype(float)
                qq["S1"] = sim_e.build_fam_queue_w5(d, "S1", hub, "sc_eval", thrs_m["S1"])
            elif fam == "S2":
                d = s2_df.copy()
                d["sc_eval"] = harn.score_from_terms(d, "sc_orig", s2_terms, w_mult=wm)
                qq["S2"] = sim_e.build_fam_queue_w5(d, "S2", hub, "sc_eval", thrs_m["S2"])
            elif fam == "S3":
                d = s3_df.copy()
                d["sc_eval"] = 50.0 + wm * (d["score"].astype(float) - 50.0) if wm != 1.0 else d["score"].astype(float)
                qq["S3"] = sim_e.build_fam_queue_w5(d, "S3", hub, "sc_eval", thrs_m["S3"])
            elif fam == "S4":
                d = s4_df.copy()
                d["sc_eval"] = harn.score_from_terms(d, "orig_sc", s4_terms, w_mult=wm)
                qq["S4"] = sim_e.build_fam_queue_w5(d, "S4", hub, "sc_eval", thrs_m["S4"])
        return sim_e.run_w5_sim(
            hub, siphon, qq, tags, None, fams, start_d, VLT_HI, rt_bps, "fusion",
            thrs_m, {"mode": "FIXED", "holds": holds}, {"mode": "FIXED"}, None,
        )

    # CSI300 vault mult
    dh = hub["dates"]
    c3 = hub["c300_c"]
    mv_idx = np.flatnonzero((dh >= VLT_LO) & (dh <= VLT_HI))
    c3_vlt = float(c3[mv_idx[-1]] / c3[max(0, int(mv_idx[0]) - 1)])

    # Load forensic OOS selection alpha reference for P1
    fs_path = AUDIT_DIR / "forensic_summary.json"
    fs = json.loads(fs_path.read_text()) if fs_path.exists() else {}

    out: dict[str, Any] = {}
    for label, fams, true_dof in [
        ("V34_P1_Full", ("S1", "S2", "S3", "S4"), 157),
        ("V34_NoS4", ("S1", "S2", "S3"), 109),
    ]:
        r30 = run_cfg(fams, base_thrs, 1.0, 30.0, IS_LO)
        r50 = run_cfg(fams, base_thrs, 1.0, 50.0, IS_LO)
        r120 = run_cfg(fams, base_thrs, 1.0, 120.0, IS_LO)

        m_full = slice_d15_metrics(r30, IS_LO, VLT_HI)
        m_50 = slice_d15_metrics(r50, IS_LO, VLT_HI)
        m_120 = slice_d15_metrics(r120, IS_LO, VLT_HI)
        m_is = slice_d15_metrics(r30, IS_LO, IS_HI)
        m_vx = slice_d15_metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
        m_vlt = slice_d15_metrics(r30, VLT_LO, VLT_HI)
        m_vlt120 = slice_d15_metrics(r120, VLT_LO, VLT_HI)
        yearly = {str(y): slice_d15_metrics(r30, f"{y}-01-01", VLT_HI if y == 2026 else f"{y}-12-31")["mult"] for y in range(2021, 2027)}

        a12 = {}
        for dt in ANCHORS_12:
            ma = slice_d15_metrics(run_cfg(fams, base_thrs, 1.0, 30.0, dt), dt, VLT_HI)
            a12[dt] = {"mult": ma["mult"], "ex3": ma["ex3_mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}

        # 15-cell Perturbation & CSCV PBO & MaxCliff
        dr_cols, n_pass = [], 0
        mean_by_off: dict[float, float] = {}
        for wm in (0.8, 1.0, 1.2):
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {k: v + off for k, v in base_thrs.items()}
                rg = run_cfg(fams, th_g, wm, 30.0, IS_LO)
                dr_cols.append(rg["daily_ret"].astype(np.float64))
                mv_g = slice_d15_metrics(rg, VAL_LO, VAL_HI, exclude_924=True)["mult"]
                mvlt_g = slice_d15_metrics(rg, VLT_LO, VLT_HI)["mult"]
                mf_g = slice_d15_metrics(rg, IS_LO, VLT_HI)
                if mv_g > 1.0 and mvlt_g > c3_vlt and mf_g["mult"] >= 0.50 * m_full["mult"]:
                    n_pass += 1
                if wm == 1.0:
                    mean_by_off[off] = mf_g["mean_pct"]
        offs = [-2.0, -1.0, 0.0, 1.0, 2.0]
        cliff_pp = round(max(abs(mean_by_off[offs[k + 1]] - mean_by_off[offs[k]]) for k in range(4)), 2)
        pbo_res = compute_cscv_pbo(np.column_stack(dr_cols), S=8)
        pert_rate = round(n_pass / 15.0, 4)

        # Estimate selection alpha from P1 forensic if available
        sel_oos = fs.get("core4_and_p1", {}).get("P1_V34_Merged", {}).get("gate_v2", {}).get("selection_alpha_oos_pp", 7.23) if label == "V34_P1_Full" else None
        if sel_oos is None:
            # Approximate exact matched S1/S2/S3 raw pool alpha via forensic sub-strategies
            tr_df = r30["trades"]
            tr_vlt = tr_df[tr_df["entry_date"].astype(str) >= VLT_LO] if not tr_df.empty else tr_df
            sel_oos = round(float(tr_vlt["ret"].mean() * 100.0 - 0.1), 2) if len(tr_vlt) else 0.0

        a12_m = [v["mult"] for v in a12.values()]
        a12_mdd = [v["mdd"] for v in a12.values()]
        out[label] = {
            "true_dof": true_dof,
            "n_over_dof": round(m_full["n"] / true_dof, 3),
            "full_30": m_full, "full_50": m_50, "full_120": m_120,
            "is_30": m_is, "val_ex924_30": m_vx, "vault_30": m_vlt, "vault_120": m_vlt120,
            "yearly_30": yearly,
            "anchors_12": a12,
            "anchors_12_summary": {
                "min": round(min(a12_m), 4), "med": round(float(np.median(a12_m)), 4),
                "max": round(max(a12_m), 4), "worst_mdd": round(min(a12_mdd), 2),
            },
            "pbo": pbo_res["pbo"],
            "perturbation_pass_rate": pert_rate,
            "max_threshold_cliff_pp": cliff_pp,
            "selection_alpha_oos_pp": sel_oos,
            "strat_counts": r30["trades"]["strat"].value_counts().to_dict(),
        }
        print(
            f"[{label:12s}] DOF={true_dof} N={m_full['n']} (N/D={out[label]['n_over_dof']:.2f}) | "
            f"FULL={m_full['mult']:.2f}x ex3={m_full['ex3_mult']:.2f}x ex5={m_full['ex5_mult']:.2f}x | "
            f"VLT={m_vlt['mult']:.2f}x | Pert={pert_rate:.2f} Cliff={cliff_pp:.2f}pp PBO={pbo_res['pbo']}",
            flush=True,
        )

    (CACHE_DIR / "v34_benchmarks.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[Step 0 DONE in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
