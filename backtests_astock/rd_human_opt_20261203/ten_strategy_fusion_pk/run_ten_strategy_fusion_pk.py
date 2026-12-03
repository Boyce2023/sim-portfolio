#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_ten_strategy_fusion_pk.py — Master Orchestrator for the 10-Strategy
Forward Mirror, Pairwise Collision PK & Ranking, 4-Architecture Fusion,
and Full Hard Verification Suite.

Usage:
  /opt/homebrew/bin/python3.13 run_ten_strategy_fusion_pk.py             # Full run (Steps 0..4)
  /opt/homebrew/bin/python3.13 run_ten_strategy_fusion_pk.py --skip-step0 # Fast rerun using _cache/
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

HERE = Path(__file__).resolve().parent


def _run_step(script_name: str) -> None:
    path = HERE / script_name
    print(f"\n{'=' * 72}\n>>> RUNNING {script_name}\n{'=' * 72}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, str(path)], cwd=str(HERE), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{script_name} exited with code {proc.returncode}")
    print(f"<<< FINISHED {script_name} in {time.time() - t0:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-Strategy Fusion PK & Verification Suite")
    parser.add_argument("--skip-step0", action="store_true", help="Reuse existing _cache/ assets from Step 0")
    args = parser.parse_args()

    t_all = time.time()
    steps = [
        "step1_standalone_mirrors.py",
        "step2_pairwise_pk_and_insertion.py",
        "step3_four_architectures_mirror.py",
        "step4_full_verification.py",
    ]
    if not args.skip_step0:
        steps.insert(0, "step0_prepare_ten_strategy_assets.py")
    else:
        req = [
            HERE / "_cache/px_compact_full.pkl",
            HERE / "_cache/v23_pools_full.pkl",
            HERE / "_cache/e3_cand_full.parquet",
            HERE / "_cache/e2_cand_full.parquet",
            HERE / "_cache/px_compact_trunc2024.pkl",
            HERE / "_cache/v23_pools_trunc2024.pkl",
            HERE / "_cache/e3_cand_trunc2024.parquet",
            HERE / "_cache/e2_cand_trunc2024.parquet",
        ]
        missing = [str(p.name) for p in req if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing _cache/ files for --skip-step0: {missing}")

    for sc in steps:
        _run_step(sc)

    print(f"\n[ALL STEPS COMPLETE in {time.time() - t_all:.2f}s] Outputs in: {HERE}", flush=True)


if __name__ == "__main__":
    main()
