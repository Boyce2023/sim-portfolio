#!/usr/bin/env python3
"""Exp 3 orchestrator: physical 2024-12-31 truncation proof + double audit on UPGRADE_APPROVED."""
from __future__ import annotations

import json
import subprocess
import sys

from meeting_common import OUT_DIR, save_json


def main() -> dict:
    py = sys.executable
    subprocess.run([py, str(OUT_DIR / "exp3_trunc_workers.py"), "exp1"], check=True)
    subprocess.run([py, str(OUT_DIR / "exp3_trunc_workers.py"), "exp2"], check=True)

    t1 = json.loads((OUT_DIR / "_trunc_exp1.json").read_text())
    t2 = json.loads((OUT_DIR / "_trunc_exp2.json").read_text())
    combined_trunc = {
        "cutoff_date": "2024-12-31",
        "max_abs_diff": max(float(t1["max_abs_diff"]), float(t2["max_abs_diff"])),
        "trade_mismatches": int(t1["trade_mismatches"]) + int(t2["trade_mismatches"]),
        "status": "PASS" if (t1["status"] == "PASS" and t2["status"] == "PASS") else "FAIL",
        "exp1_s2_to_s1": t1,
        "exp2_s1_to_s2": t2,
    }
    save_json(OUT_DIR / "trunc_20241231_proof_s1_x_s2.json", combined_trunc)
    print(f"[Exp3 Trunc] status={combined_trunc['status']} max_abs_diff={combined_trunc['max_abs_diff']} mismatches={combined_trunc['trade_mismatches']}", flush=True)

    exp1 = json.loads((OUT_DIR / "_exp1_results.json").read_text())
    exp2 = json.loads((OUT_DIR / "_exp2_results.json").read_text())

    audits = {}
    if exp1.get("verdict") == "UPGRADE_APPROVED":
        subprocess.run([py, str(OUT_DIR / "exp3_double_audit_worker.py"), "s1"], check=True)
        audits["exp1_s1_upgrade"] = json.loads((OUT_DIR / "_exp1_double_audit.json").read_text())
    if exp2.get("verdict") == "UPGRADE_APPROVED":
        subprocess.run([py, str(OUT_DIR / "exp3_double_audit_worker.py"), "s2"], check=True)
        audits["exp2_s2_upgrade"] = json.loads((OUT_DIR / "_exp2_double_audit.json").read_text())

    return {"truncation_proof": combined_trunc, "double_audits": audits}


if __name__ == "__main__":
    main()
