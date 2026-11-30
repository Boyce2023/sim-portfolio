#!/usr/bin/env python3
"""Master reproducible CLI orchestrator & deliverable writer for Stage 4A S1 x S2 Factor Meeting."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

from meeting_common import OUT_DIR, save_json


def _run_py(script: str) -> None:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run([sys.executable, str(OUT_DIR / script)], check=True, env=env)


def finalize_deliverables() -> dict:
    """Merge Exp1/Exp2/Exp3 artifacts into unified ablation CSV, verdict JSON, and report MD."""
    exp1 = json.loads((OUT_DIR / "_exp1_results.json").read_text())
    exp2 = json.loads((OUT_DIR / "_exp2_results.json").read_text())
    trunc = json.loads((OUT_DIR / "trunc_20241231_proof_s1_x_s2.json").read_text())

    da1 = json.loads((OUT_DIR / "_exp1_double_audit.json").read_text()) if (OUT_DIR / "_exp1_double_audit.json").exists() else None
    da2 = json.loads((OUT_DIR / "_exp2_double_audit.json").read_text()) if (OUT_DIR / "_exp2_double_audit.json").exists() else None

    # Cold-blooded audit enforcement: if trunc != PASS or double audit has BLOCK, revert to FALSIFIED_PRUNE_KEEP_SEALED
    v1 = exp1["verdict"]
    app1 = exp1.get("approved_id")
    if v1 == "UPGRADE_APPROVED":
        if trunc["exp1_s2_to_s1"]["status"] != "PASS" or not da1 or da1["overall_verdict"] == "BLOCK" or da1.get("block_reasons"):
            v1 = "FALSIFIED_PRUNE_KEEP_SEALED"
            app1 = None
            for p in (OUT_DIR / "s1_upgraded_trades_10y.csv", OUT_DIR / "s1_upgraded_daily_nav.parquet"):
                p.unlink(missing_ok=True)

    v2 = exp2["verdict"]
    app2 = exp2.get("approved_id")
    if v2 == "UPGRADE_APPROVED":
        if trunc["exp2_s1_to_s2"]["status"] != "PASS" or not da2 or da2["overall_verdict"] == "BLOCK" or da2.get("block_reasons"):
            v2 = "FALSIFIED_PRUNE_KEEP_SEALED"
            app2 = None
            for p in (OUT_DIR / "s2_upgraded_trades_10y.csv", OUT_DIR / "s2_upgraded_daily_nav.parquet"):
                p.unlink(missing_ok=True)

    # Merge unified ablation table CSV
    df1 = pd.read_csv(OUT_DIR / "_exp1_ablation.csv")
    df2 = pd.read_csv(OUT_DIR / "_exp2_ablation.csv")
    df1["target"] = "S1_Burst_Stage2"
    df_all = pd.concat([df1, df2], ignore_index=True, sort=False)
    df_all.to_csv(OUT_DIR / "s1_x_s2_ablation_table.csv", index=False)

    max_rss_seen = max(
        float(exp1.get("peak_rss_mb", 0.0)),
        float(exp2.get("peak_rss_mb", 0.0)),
        float(trunc["exp1_s2_to_s1"].get("peak_rss_mb", 0.0)),
        float(trunc["exp2_s1_to_s2"].get("peak_rss_mb", 0.0)),
        float(da1.get("peak_rss_mb", 0.0)) if da1 else 0.0,
        float(da2.get("peak_rss_mb", 0.0)) if da2 else 0.0,
    )

    verdict_obj = {
        "schema_version": "stage4a_s1_x_s2_verdict_v1",
        "exp1_s2_to_s1": {
            "verdict": v1,
            "approved_id": app1 if v1 == "UPGRADE_APPROVED" else "KEEP_ORIGINAL_SEALED",
            "sealed_baseline": "S1_V41_W1_KS",
            "pain_diagnostic_summary": {
                "stage2_cd4_top5_sw2_overlap_pct": exp1["pain_diagnostic"]["stage2_cd4_all"]["top5_sw2_overlap_pct"],
                "burst_all_top5_sw2_overlap_pct": exp1["pain_diagnostic"]["burst_all"]["top5_sw2_overlap_pct"],
                "stage2_cd4_r20_pct": exp1["pain_diagnostic"]["stage2_cd4_all"]["s1_r20_pct"],
                "top5_best_dr1_r20_pct": exp1["pain_diagnostic"]["stage2_cd4_all"]["top5_dr1_best_r20_pct"],
                "top5_ew5_dr1_r20_pct": exp1["pain_diagnostic"]["stage2_cd4_all"]["top5_dr1_ew5_r20_pct"],
            },
            "sealed_metrics": exp1["baseline_gk30"],
            "upgraded_metrics": [r for r in exp1["ablation_rows"] if r["config_id"] == app1][0] if app1 else None,
            "plateau": exp1["plateau"].get(app1 or exp1["top_is_challenger"]),
            "walk_forward": exp1["walk_forward"].get(app1 or exp1["top_is_challenger"]),
            "double_audit_verdict": da1["overall_verdict"] if da1 else None,
            "double_audit_blocks": da1["block_reasons"] if da1 else [],
            "double_audit_warns": da1["warn_reasons"] if da1 else [],
            "peak_rss_mb": exp1["peak_rss_mb"],
        },
        "exp2_s1_to_s2": {
            "verdict": v2,
            "approved_id": app2 if v2 == "UPGRADE_APPROVED" else "KEEP_ORIGINAL_SEALED",
            "sealed_baseline": "S2_V4_FINAL_SEALED",
            "sealed_metrics": exp2["baseline_st30"],
            "upgraded_metrics": [r for r in exp2["ablation_rows"] if r["config_id"] == app2][0] if app2 else None,
            "plateau": exp2["plateau"].get(app2 or exp2["top_is_challenger"]),
            "walk_forward": exp2["walk_forward"].get(app2 or exp2["top_is_challenger"]),
            "double_audit_verdict": da2["overall_verdict"] if da2 else None,
            "double_audit_blocks": da2["block_reasons"] if da2 else [],
            "double_audit_warns": da2["warn_reasons"] if da2 else [],
            "peak_rss_mb": exp2["peak_rss_mb"],
        },
        "truncation_proof_20241231": {
            "status": trunc["status"],
            "max_abs_diff": trunc["max_abs_diff"],
            "trade_mismatches": trunc["trade_mismatches"],
        },
        "hardware_max_rss_mb": max_rss_seen,
    }
    save_json(OUT_DIR / "s1_x_s2_verdict.json", verdict_obj)

    from meeting_report_builder import write_meeting_report
    write_meeting_report(exp1, exp2, trunc, verdict_obj, df_all)
    return verdict_obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4A S1 x S2 Factor Meeting Orchestrator")
    parser.add_argument("--phase", choices=("exp1", "exp2", "trunc_audit", "finalize", "all"), default="all")
    args = parser.parse_args()

    if args.phase in ("exp1", "all"):
        _run_py("meeting_exp1_s2_to_s1.py")
    if args.phase in ("exp2", "all"):
        _run_py("meeting_exp2_s1_to_s2.py")
    if args.phase in ("trunc_audit", "all"):
        _run_py("meeting_exp3_trunc_audit.py")
    if args.phase in ("finalize", "all"):
        v = finalize_deliverables()
        print(f"[DONE] Exp1={v['exp1_s2_to_s1']['verdict']} ({v['exp1_s2_to_s1']['approved_id']}) | "
              f"Exp2={v['exp2_s1_to_s2']['verdict']} ({v['exp2_s1_to_s2']['approved_id']}) | "
              f"MaxRSS={v['hardware_max_rss_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
