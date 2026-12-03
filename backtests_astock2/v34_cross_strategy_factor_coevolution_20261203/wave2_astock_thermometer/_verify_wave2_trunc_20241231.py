#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_verify_wave2_trunc_20241231.py — Isolated subprocess 2024-12-31 physical truncation check.
Recomputes Wave 1A + InstHold + Thermometer features strictly with end_cutoff='2024-12-31'
and compares every column against full-cutoff (`2026-12-02`) *_is_val.parquet. Zero yfinance (D12).
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W2_DIR = Path(__file__).resolve().parent
COEV_DIR = W2_DIR.parent
for _p in (str(W2_DIR), str(COEV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_zero_fin_factor_lib import build_shared_env  # noqa: E402
from build_e3_pool import add_e3_specific_factors  # noqa: E402
from build_e2_pool import add_e2_specific_factors  # noqa: E402
from _wave2_pool_helpers import attach_whitelisted_inst, enrich_chunked_pure  # noqa: E402
from astock_theme_thermometer_bridge import attach_thermometer_features, build_thermometer_context  # noqa: E402


def verify_one_track(track_name: str, prefix: str, mode: str, spec_fn: Any, env: dict[str, Any], thm_ctx: dict[str, Any]) -> dict[str, Any]:
    out_dir = W2_DIR / track_name
    iv = pd.read_parquet(out_dir / "_cache" / f"{prefix}_is_val.parquet")
    sample_dates = ["2021-06-15", "2022-05-10", "2023-08-22", "2024-03-18", "2024-12-20", "2024-12-30", "2024-12-31"]
    samp_full = iv[iv["sig_date"].isin(sample_dates)].sort_values(["sig_date", "code"]).reset_index(drop=True)
    del iv
    gc.collect()

    raw_cols = [c for c in ["sig_date", "date", "code", "ticker"] if c in samp_full.columns]
    # Keep raw signal-builder base columns needed by add_*_specific_factors
    keep_raw = sorted(set(raw_cols + [c for c in samp_full.columns if c.startswith(("e2_", "e3_", "raw_", "w1_"))]))
    cand_in = samp_full[keep_raw].copy()
    if "date" not in cand_in.columns:
        cand_in["date"] = cand_in["sig_date"]

    enr, cat = enrich_chunked_pure(cand_in, env, mode=mode, chunk_size=500)
    enr, _ = spec_fn(enr, env, cat)
    enr, _ = attach_thermometer_features(enr, thm_ctx, env=env, include_flash_dedup=True, allow_inst_holdings=True)
    enr, _ = attach_whitelisted_inst(enr, end_cutoff="2024-12-31")

    check_cols = [c for c in enr.columns if c.startswith(("d1_", "d2_", "d3_", "d4_", "d5_", "d6_", "d7_", "d8_", "d9_", "d10_", "d11_", "e2_", "e3_", "thm_", "t1o_")) and c in samp_full.columns]
    eod_cols = [c for c in check_cols if not c.startswith("t1o_")]
    t1o_cols = [c for c in check_cols if c.startswith("t1o_")]

    max_eod, bad_eod = 0.0, {}
    for c in eod_cols:
        a = pd.to_numeric(samp_full[c], errors="coerce").fillna(0.0).to_numpy(float)
        b = pd.to_numeric(enr[c], errors="coerce").fillna(0.0).to_numpy(float)
        d = float(np.max(np.abs(a - b)))
        max_eod = max(max_eod, d)
        if d > 1e-6:
            bad_eod[c] = round(d, 8)

    m_pre30 = (samp_full["sig_date"] <= "2024-12-30").to_numpy(bool)
    max_t1o, bad_t1o = 0.0, {}
    if m_pre30.any():
        for c in t1o_cols:
            a = pd.to_numeric(samp_full.loc[m_pre30, c], errors="coerce").fillna(0.0).to_numpy(float)
            b = pd.to_numeric(enr.loc[m_pre30, c], errors="coerce").fillna(0.0).to_numpy(float)
            d = float(np.max(np.abs(a - b)))
            max_t1o = max(max_t1o, d)
            if d > 1e-6:
                bad_t1o[c] = round(d, 8)

    res = {
        "track": track_name,
        "status": "PASS" if (not bad_eod and not bad_t1o) else "FAIL",
        "cutoff": "2024-12-31",
        "n_rows_checked": int(len(samp_full)),
        "n_cols_checked": int(len(check_cols)),
        "max_eod_diff": round(max_eod, 10),
        "max_t1o_diff_le_20241230": round(max_t1o, 10),
        "bad_eod": bad_eod,
        "bad_t1o": bad_t1o,
    }
    (out_dir / "trunc_20241231.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Trunc-20241231] {track_name}: {res['status']} | cols={len(check_cols)} eod_diff={res['max_eod_diff']} t1o_diff={res['max_t1o_diff_le_20241230']}", flush=True)
    return res


def main() -> None:
    env = build_shared_env(start_slice="2020-01-02", end_cutoff="2024-12-31", include_bj=True)
    thm_ctx = build_thermometer_context(end_cutoff="2024-12-31", env=env, include_flash_dedup=True)
    verify_one_track("track_20cm_thermo", "w2_20cm", "e3", add_e3_specific_factors, env, thm_ctx)
    verify_one_track("track_erbo_thermo", "w2_erbo", "e2", add_e2_specific_factors, env, thm_ctx)


if __name__ == "__main__":
    main()
