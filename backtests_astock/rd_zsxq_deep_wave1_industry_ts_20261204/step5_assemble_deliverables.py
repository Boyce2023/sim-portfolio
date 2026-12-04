#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_assemble_deliverables.py — Assemble summary.json and report.md from verified Step 1..4 outputs."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204")
CACHE_DIR = OUT_DIR / "_cache"


def _pick(d: dict[str, Any], layer: str, pool: str, reg: str) -> dict[str, Any]:
    return (d.get(layer, {}).get(pool, {}).get(reg) or {})


def main() -> None:
    s2 = json.loads((CACHE_DIR / "step2_industry_results.json").read_text(encoding="utf-8"))
    s3 = json.loads((CACHE_DIR / "step3_macro_results.json").read_text(encoding="utf-8"))
    s4 = json.loads((CACHE_DIR / "step4_audit_results.json").read_text(encoding="utf-8"))

    ind_pq = CACHE_DIR / "zsxq_industry_ts_pit.parquet"
    mac_pq = CACHE_DIR / "zsxq_macro_ts_pit.parquet"
    ind_df = pd.read_parquet(ind_pq, columns=["dt", "layer", "industry"])
    mac_df = pd.read_parquet(mac_pq, columns=["dt"])

    summary = {
        "program": "ZSXQ 1.8y PIT Deep Wave 1 / Agent 2 (Continuous Industry & Macro TS)",
        "split": {"DEV": "2025-02-13..2025-12-31", "BLIND_OOS": "2026-01-01..2026-12-03"},
        "artifacts": {
            "industry_ts_parquet": str(ind_pq),
            "industry_ts_rows": int(len(ind_df)),
            "industry_sw2_count": int(ind_df[ind_df["layer"] == "SW2"]["industry"].nunique()),
            "industry_kpl_count": int(ind_df[ind_df["layer"] == "KPL_THEME"]["industry"].nunique()),
            "macro_ts_parquet": str(mac_pq),
            "macro_ts_rows": int(len(mac_df)),
        },
        "truncation_drift_20251231": s4["truncation_drift"],
        "perturbation_50x": s4["perturbation_50x"],
        "key_industry_comparisons": {
            "KPL_20cm_deepopen": {
                "ALL_BASELINE": _pick(s2, "KPL_THEME", "20cm_deepopen", "ALL_BASELINE"),
                "Solid_Accepted": _pick(s2, "KPL_THEME", "20cm_deepopen", "Solid_Accepted"),
                "Flaky_PureNoise": _pick(s2, "KPL_THEME", "20cm_deepopen", "Flaky_PureNoise"),
            },
            "KPL_20cm_1to2": {
                "ALL_BASELINE": _pick(s2, "KPL_THEME", "20cm_1to2", "ALL_BASELINE"),
                "Solid_Accepted": _pick(s2, "KPL_THEME", "20cm_1to2", "Solid_Accepted"),
                "MoneyAcc_Pos10d": _pick(s2, "KPL_THEME", "20cm_1to2", "MoneyAcc_Pos10d"),
                "MoneyAcc_Neg10d": _pick(s2, "KPL_THEME", "20cm_1to2", "MoneyAcc_Neg10d"),
                "Flaky_Unaccepted": _pick(s2, "KPL_THEME", "20cm_1to2", "Flaky_Unaccepted"),
            },
            "KPL_10cm_1to2": {
                "ALL_BASELINE": _pick(s2, "KPL_THEME", "10cm_1to2", "ALL_BASELINE"),
                "Solid_Accepted": _pick(s2, "KPL_THEME", "10cm_1to2", "Solid_Accepted"),
                "Solid_T1_Acc": _pick(s2, "KPL_THEME", "10cm_1to2", "Solid_T1_Acc"),
                "Flaky_Unaccepted": _pick(s2, "KPL_THEME", "10cm_1to2", "Flaky_Unaccepted"),
            },
            "KPL_10cm_2to3": {
                "ALL_BASELINE": _pick(s2, "KPL_THEME", "10cm_2to3", "ALL_BASELINE"),
                "Solid_T1_Acc": _pick(s2, "KPL_THEME", "10cm_2to3", "Solid_T1_Acc"),
                "Solid_Accepted": _pick(s2, "KPL_THEME", "10cm_2to3", "Solid_Accepted"),
                "Flaky_Unaccepted": _pick(s2, "KPL_THEME", "10cm_2to3", "Flaky_Unaccepted"),
            },
            "KPL_10cm_3to4": {
                "ALL_BASELINE": _pick(s2, "KPL_THEME", "10cm_3to4", "ALL_BASELINE"),
                "Solid_Accepted": _pick(s2, "KPL_THEME", "10cm_3to4", "Solid_Accepted"),
                "Flaky_Unaccepted": _pick(s2, "KPL_THEME", "10cm_3to4", "Flaky_Unaccepted"),
            },
            "SW2_10cm_1to2": {
                "ALL_BASELINE": _pick(s2, "SW2", "10cm_1to2", "ALL_BASELINE"),
                "Solid_T1_Acc": _pick(s2, "SW2", "10cm_1to2", "Solid_T1_Acc"),
                "Flaky_PureNoise": _pick(s2, "SW2", "10cm_1to2", "Flaky_PureNoise"),
            },
            "SW2_10cm_1to2_flow_FAILED": {
                "Solid_Accepted": _pick(s2, "SW2", "10cm_1to2_flow", "Solid_Accepted"),
                "Flaky_Unaccepted": _pick(s2, "SW2", "10cm_1to2_flow", "Flaky_Unaccepted"),
            },
        },
        "macro_consistent_hits": s3["consistent_hits"],
        "v25_complement_vetoes": s3["v25_complement"]["portfolio_vetoes"],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[step5] Wrote summary.json")


if __name__ == "__main__":
    main()
