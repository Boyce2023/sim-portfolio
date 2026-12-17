#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_global_gates_tox_a14_13t.py — Run global tox_90d, A1..A4 (A4 sensitivity), and 1.3T audits."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w5_s61 as s61  # noqa: E402
import _w5_global_tox as gtox  # noqa: E402
import _w5_global_a14 as ga14  # noqa: E402
import _w5_global_13t as g13t  # noqa: E402


def main() -> None:
    t0 = time.time()
    ctx = s61.load_s61_ctx()

    print("[1/3] Running global tox_90d dissection...", flush=True)
    df_tox, s61_tox = gtox.run_global_tox_audit(ctx)
    df_tox.to_csv(OUT_DIR / "global_tox_90d_dissection.csv", index=False)

    print("[2/3] Running global A1..A4 & A4 threshold sensitivity...", flush=True)
    df_a14_m = ga14.eval_a14_mother_pools()
    df_a14_s, s61_a14 = ga14.eval_a14_strategies_and_s61(ctx)
    pd.concat([df_a14_m, df_a14_s], ignore_index=True).to_csv(OUT_DIR / "global_a14_sensitivity.csv", index=False)

    print("[3/3] Running global T-1 >= 1.3T cross-strategy audit...", flush=True)
    df_13t, s61_13t = g13t.run_global_13t_audit(ctx)
    df_13t.to_csv(OUT_DIR / "global_13t_cross_audit.csv", index=False)

    pd.DataFrame(s61_tox + s61_a14 + s61_13t).to_csv(OUT_DIR / "global_gates_s61.csv", index=False)
    print(f"[STEP3 DONE] tox={len(df_tox)} a14={len(df_a14_m)+len(df_a14_s)} t13={len(df_13t)} s61={len(s61_tox)+len(s61_a14)+len(s61_13t)} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
