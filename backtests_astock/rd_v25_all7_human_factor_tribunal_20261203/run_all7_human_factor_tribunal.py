#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_all7_human_factor_tribunal.py — Master End-to-End Orchestrator for All-7-Strategy
Human Capital-Flow Factor Forensic Tribunal (`V25.0`).

Pipeline:
  1. Loads verified zero-lookahead datasets (`full` & `trunc2024`) across all 7 strategies.
  2. Step 2: Audits all 155 human capital-flow / microstructure rules (Daily-EW & Trade spreads,
     IS/Y22/Y23/Y24/OOS, Cold vs Warm, exact LOO Ablation, strict IS 3-Bucket classification)
     -> writes `factor_tribunal_all7.csv`.
  3. Step 3A: Three-way Showdown (`Orig` vs `Purged_NoToxic` vs `Slim_EqualWt` + benchmarks)
     with IS CSCV PBO, cliffs, Spearman, perturbation, truncation_drift == 0.0, CSI 300 excess,
     and 20,000-Draw Monte Carlo (`Monkey Control`, `Block-3 Bootstrap`, `Shuffle`).
  4. Step 3B: Merged 7-Strategy `V25.0` Single-Slot Portfolio Comparison + Composite 20k MC.
  5. Writes zero-NaN/inf `summary.json` and crisp forensic tables.

Zero yfinance (D12). Read-only (?mode=ro SQLite). Zero edits outside rd_v25_all7_human_factor_tribunal_20261203/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

TRIB_DIR = Path(__file__).resolve().parent
TEN_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk")
for _p in (TRIB_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import tribunal_adapters_b as tb  # noqa: E402
import tribunal_engine as te  # noqa: E402
import tribunal_merged as tm  # noqa: E402
import tribunal_showdown as ts  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def _assert_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_inf(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {path}: {obj}")


def main() -> None:
    t0 = time.time()
    print("[Tribunal] Loading all 7 strategy bundles & zero-lookahead caches...", flush=True)
    ctx = tb.load_all_context_and_bundles()

    print("[Step 2] Running 155-Factor Forensic Tribunal (IS/Y22/Y23/Y24/OOS + LOO + 3-Bucket)...", flush=True)
    df_trib = te.run_step2_factor_tribunal(ctx)

    print("[Step 3A] Running Three-Way Showdown + CSCV PBO + 20,000-Draw Monte Carlo...", flush=True)
    show_res = ts.run_step3_three_way_showdown(ctx, df_trib, mc_draws=20000)

    print("[Step 3B] Running Merged 7-Strategy V25.0 Single-Slot Showdown + Composite 20k MC...", flush=True)
    merged_res = tm.run_step3b_merged_v25(ctx, show_res, df_trib)

    # Assert zero truncation drift everywhere & zero yfinance
    for sk, pack in show_res.items():
        for vn, vr in pack.items():
            if isinstance(vr, dict) and "truncation_drift" in vr:
                assert vr["truncation_drift"] == 0.0, f"Trunc drift on {sk}.{vn}: {vr['truncation_drift']}"
    for pn, mp in merged_res.items():
        assert mp["truncation_drift"] == 0.0, f"Merged trunc drift on {pn}: {mp['truncation_drift']}"
    assert "yfinance" not in sys.modules

    # Assemble clean JSON summary
    bucket_counts = (
        df_trib.groupby(["strategy", "bucket_strict_is"]).size().unstack(fill_value=0).to_dict("index")
    )
    summary_raw = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "iron_laws": {"yfinance_loaded": False, "sqlite_mode": "ro", "strict_is_cutoff": "2024-12-31", "oos_window": "2025-01-01..2026-11-16", "true_future": "2026-11-12..2026-12-03", "mc_draws": 20000},
        "total_factors_audited": int(len(df_trib)),
        "bucket_totals": df_trib["bucket_strict_is"].value_counts().to_dict(),
        "bucket_by_strategy": bucket_counts,
        "per_strategy_showdown": _strip_private(show_res),
        "merged_v25_showdown": _strip_private(merged_res),
    }
    summary_clean = met.sanitize_json(summary_raw)
    _assert_no_nan_inf(summary_clean)

    out_json = TRIB_DIR / "summary.json"
    out_json.write_text(json.dumps(summary_clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE in {time.time() - t0:.1f}s] Saved summary.json ({out_json.stat().st_size / 1e3:.1f} KB), factor_tribunal_all7.csv, zero NaN/inf, truncation_drift == 0.0!", flush=True)


if __name__ == "__main__":
    main()
