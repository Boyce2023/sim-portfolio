#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_l45.py — Code compliance audit, trade-diff summary & summary.json builder."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd

L45 = Path(__file__).resolve().parent
L45_CACHE = L45 / "_cache"


def audit_source_files() -> dict[str, int]:
    """AST-scan all .py files in l45_unified_synthesis_20261204 for forbidden imports/columns."""
    counts = {"yfinance": 0, "fwd_col": 0, "fund_cnt_qoq": 0}
    for p in sorted(L45.glob("*.py")):
        if p.name == "step3_deliverables_l45.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if "yfinance" in al.name:
                        counts["yfinance"] += 1
            elif isinstance(node, ast.ImportFrom) and node.module and "yfinance" in node.module:
                counts["yfinance"] += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"fwd_[a-zA-Z0-9_]+", node.value):
                    counts["fwd_col"] += 1
                if "fund_cnt_qoq" in node.value:
                    counts["fund_cnt_qoq"] += 1
    return counts


def main() -> None:
    frozen = json.loads((L45_CACHE / "l45_frozen_specs.json").read_text())
    unbox = json.loads((L45_CACHE / "l45_unbox_results.json").read_text())
    ablat = json.loads((L45_CACHE / "l45_ablation_results.json").read_text())

    aud = audit_source_files()
    assert all(v == 0 for v in aud.values()), f"Forbidden token found: {aud}"
    assert all(v["exact_match"] and v["max_ret_diff"] == 0.0 for v in ablat["trunc_parity"].values())

    summary = {
        "recommended_eid": "S3_C2_Rot",
        "recommended_name": "L4.5 (M1 + A1c + ROT_AvoidDead, A1c First)",
        "frozen_at_cutoff": frozen["frozen_at_cutoff"],
        "in_sample_overfit_prob": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": unbox["csi300_vlt_mult"],
        "recommended_spec": frozen["specs"]["S3_C2_Rot"],
        "source_audit": aud,
        "trunc_parity": ablat["trunc_parity"],
        "iv_summary": frozen["iv_summary"],
        "unbox_results": unbox["results"],
        "mc_50": unbox["mc_50"],
        "ablation_and_sensitivity": ablat["rows"],
        "mc_loo": ablat["mc_loo"],
    }
    (L45 / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Print exact full-period diffs of S3_C2_Rot vs C2 and vs E0 for report citation
    t_e0 = pd.read_csv(L45_CACHE / "trades_E0.csv", dtype={"code": str})
    t_c2 = pd.read_csv(L45_CACHE / "trades_C2.csv", dtype={"code": str})
    t_s3 = pd.read_csv(L45_CACHE / "trades_S3_C2_Rot.csv", dtype={"code": str})

    for lbl, t_ref in [("E0", t_e0), ("C2", t_c2)]:
        mr = {(r.entry_date, r.code.zfill(6)): (r.name, r.strat, r.sw2, r.ret_pct, r.hold_days) for r in t_ref.itertuples()}
        ms = {(r.entry_date, r.code.zfill(6)): (r.name, r.strat, r.sw2, r.ret_pct, r.hold_days) for r in t_s3.itertuples()}
        print(f"\n=== Full-Period Trade Diff: {lbl} -> L4.5 (S3_C2_Rot) ===")
        for k in sorted(set(mr) ^ set(ms)):
            side = f"-{lbl}" if k in mr else "+L4.5"
            v = mr[k] if k in mr else ms[k]
            print(f"  {side:6s} {k[0]} {k[1]} {v[0]:6s} ({v[1]:3s}, {v[2]:6s}) ret={v[3]:+6.2f}% hd={v[4]}")

    print(f"\n[SUMMARY WRITTEN] {L45 / 'summary.json'} | source_audit={aud}")


if __name__ == "__main__":
    main()
