#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_verify_trunc_20241231.py — Physical Truncation Verification (`end_cutoff="2024-12-31"`, `use_cache=False`).
Runs in an isolated process to guarantee Peak RSS < 1800 MB. Compares deterministic shared+inst factors
recomputed from scratch up to 2024-12-31 against full-run cached IS+VAL rows <= 2024-12-31.
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

LIB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB_DIR))

from _zflib_core import rss_mb  # noqa: E402
from shared_zero_fin_factor_lib import build_shared_env, enrich_candidates  # noqa: E402


def verify_track_truncation(track: str, sample_dates: list[str] | None = None) -> dict:
    sample_dates = sample_dates or ["2021-06-15", "2022-05-10", "2023-08-22", "2024-03-18", "2024-12-20"]
    cache_p = LIB_DIR / f"track_{track}_coev/_cache/{track}_is_val.parquet"
    df_sub = pd.read_parquet(cache_p, filters=[("sig_date", "in", sample_dates)]).sort_values(["sig_date", "code"]).reset_index(drop=True)
    import gc
    gc.collect()

    env = build_shared_env(start_slice="2020-01-02", end_cutoff="2024-12-31", include_bj=True)
    df_in = df_sub[["sig_date", "code", "ticker"]].rename(columns={"sig_date": "date"}).copy()
    enr_tr, _ = enrich_candidates(df_in, env, mode="general", include_inst_holdings=True)

    shared_cols = [c for c in enr_tr.columns if c.startswith(("d1_", "d2_", "d3_", "d4_", "d5_", "d6_", "d7_", "d8_", "d9_", "d10_", "d11_")) and c in df_sub.columns]
    max_diff = 0.0
    nz_cols = {}
    for c in shared_cols:
        a = pd.to_numeric(df_sub[c], errors="coerce").to_numpy(np.float64)
        b = pd.to_numeric(enr_tr[c], errors="coerce").to_numpy(np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.where(both_nan, 0.0, np.abs(np.nan_to_num(a, nan=0.0) - np.nan_to_num(b, nan=0.0)))
        mx = float(np.max(d)) if len(d) else 0.0
        max_diff = max(max_diff, mx)
        if mx > 1e-6:
            nz_cols[c] = round(mx, 8)
    out = {
        "track": track,
        "cutoff": "2024-12-31",
        "use_cache": False,
        "n_sample_rows": int(len(df_sub)),
        "n_checked_cols": int(len(shared_cols)),
        "max_abs_diff": round(max_diff, 10),
        "n_nonzero_diff_cols": len(nz_cols),
        "nonzero_diffs": nz_cols,
        "rss_mb": rss_mb(),
        "status": "PASS" if len(nz_cols) == 0 else "FAIL",
    }
    return out


if __name__ == "__main__":
    trk = sys.argv[1] if len(sys.argv) > 1 else "e3"
    res = verify_track_truncation(trk)
    print(json.dumps(res, ensure_ascii=False, indent=2))
