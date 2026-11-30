#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
audit_posthoc_v51_s2.py
Separate post-hoc universal double audit runner for V5.1-S2-NOFIN.
Kept strictly separate from the production trading engine so the production script
maintains 0 banned financial-module references.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
SHARED_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/shared_audit_engine"
sys.path.insert(0, str(SHARED_DIR))

import v4_universal_double_audit as uda  # noqa: E402


def main() -> None:
    trades_df = pd.read_csv(OUT_DIR / "v51_s2_trades_full.csv")
    daily_nav_df = pd.read_parquet(OUT_DIR / "v51_s2_daily_nav.parquet")
    param_grid_df = pd.read_csv(OUT_DIR / "_v51_s2_plateau_grid.csv")
    valve_ablation_navs = json.loads((OUT_DIR / "_v51_s2_valve_ablation_navs.json").read_text(encoding="utf-8"))
    wf_raw = json.loads((OUT_DIR / "_v51_s2_wf_result.json").read_text(encoding="utf-8"))
    wf_by_year = {int(r["year"]): r for r in wf_raw["yearly"]}

    def _fit_fn(train_end_year: int, ctx: dict | None = None) -> dict:
        yr = int(train_end_year) + 1
        row = wf_by_year[yr]
        return {"mu_star": float(row["locked_thr"]), "train_cutoff": f"{train_end_year}-12-31"}

    def _eval_fn(test_year: int, locked_params: dict, ctx: dict | None = None) -> dict:
        row = wf_by_year[int(test_year)]
        return {
            "daily_ret": np.array(row["daily_ret"], dtype=np.float64),
            "csi300_ret": np.array(row["csi300_ret"], dtype=np.float64),
            "n_trades": int(row["n_trades"]),
            "wr_pct": float(row["wr_pct"]),
            "mu_star": float(locked_params["mu_star"]),
        }

    wf_spec = {
        "years": [int(y) for y in wf_raw["years"]],
        "fit_fn": _fit_fn,
        "eval_fn": _eval_fn,
    }

    verdict = uda.run_double_audit(
        trades_df=trades_df,
        config_id="V51_S2_NOFIN_A2_K3M3_H2_S4P",
        daily_nav_df=daily_nav_df,
        param_grid_df=param_grid_df,
        valve_ablation_navs=valve_ablation_navs,
        wf_spec=wf_spec,
        trunc_proof_json=OUT_DIR / "trunc_20241231_proof_v51_s2.json",
        base_bps=30,
        strategy_scope="S2",
        run_kill_switch_check=False,
        out_json=OUT_DIR / "v51_s2_audit_verdict.json",
        out_md=None,
    )
    rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    print(f"[posthoc_audit] overall={verdict.get('overall_verdict')} | blocks={verdict.get('block_reasons')} | warns={verdict.get('warn_reasons')} | RSS={rss} MB")


if __name__ == "__main__":
    main()
