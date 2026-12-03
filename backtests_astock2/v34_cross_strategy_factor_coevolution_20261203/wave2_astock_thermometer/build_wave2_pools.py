#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_wave2_pools.py — Build Wave 2A enriched lockbox pools for:
  - track_20cm_thermo (20cm 补涨)
  - track_erbo_thermo (缩量二波)
Combines Wave 1A 290 zero-fin factors + Wave 2A ~150 astock Thermometer & Short-Term factors,
plus frozen Wave 1A baseline scorecards for exact before/after ablation.
Zero yfinance (D12).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W2_DIR = Path(__file__).resolve().parent
COEV_DIR = W2_DIR.parent
for _p in (str(W2_DIR), str(COEV_DIR), str(COEV_DIR / "track_e3_coev"), str(COEV_DIR / "track_e2_coev")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _zflib_core import assert_zero_fin_compliance, rss_mb  # noqa: E402
from shared_zero_fin_factor_lib import build_shared_env  # noqa: E402
from _pool_utils import (  # noqa: E402
    attach_causal_fwd_paths, export_market_calendar, save_split_lockbox,
)
from _wave2_pool_helpers import (  # noqa: E402
    attach_whitelisted_inst, compute_is_factor_atlas_w2, enrich_chunked_pure,
)
from build_e3_pool import add_e3_specific_factors, build_raw_e3_candidates  # noqa: E402
from build_e2_pool import add_e2_specific_factors, build_raw_e2_candidates  # noqa: E402
from scorecards_e3 import compute_e3_scorecards  # noqa: E402
from scorecards_e2 import compute_e2_scorecards  # noqa: E402
from astock_theme_thermometer_bridge import (  # noqa: E402
    attach_thermometer_features, build_thermometer_context,
)


def _merge_meta(base_meta: list[dict[str, Any]], inst_meta: list[dict[str, Any]], thm_cat: pd.DataFrame) -> list[dict[str, Any]]:
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for row in base_meta + inst_meta:
        f = str(row["factor"])
        if f not in seen:
            seen.add(f)
            merged.append(dict(row))
    for r in thm_cat.itertuples(index=False):
        f = str(r.factor)
        if f not in seen:
            seen.add(f)
            merged.append({
                "factor": f,
                "dimension": str(r.dimension),
                "description": str(r.description),
                "t1o_only": int(r.t1o_only),
            })
    return merged


def _build_one_track(
    name: str,
    prefix: str,
    mode: str,
    raw_fn: Any,
    spec_fn: Any,
    w1a_sc_fn: Any,
    w1a_prefix: str,
    env: dict[str, Any],
    thm_ctx: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = W2_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    export_market_calendar(env, out_dir)

    raw = raw_fn(env)
    enr, cat = enrich_chunked_pure(raw, env, mode=mode, chunk_size=3500)
    del raw
    gc.collect()

    enr, base_meta = spec_fn(enr, env, cat)
    enr, thm_cat = attach_thermometer_features(
        enr, thm_ctx, env=env, include_flash_dedup=True, allow_inst_holdings=True,
    )
    enr, inst_meta = attach_whitelisted_inst(enr, end_cutoff="2026-12-02")
    assert_zero_fin_compliance(enr, allow_inst_holdings=True)

    full = attach_causal_fwd_paths(enr, env)
    del enr
    gc.collect()

    p0 = full["t0_p_in"].to_numpy(float)
    p1 = full["t1_p_in"].to_numpy(float)
    p5 = full["f_ac_5"].to_numpy(float)
    full["is_5d_eod_ret"] = np.where((p0 > 0) & np.isfinite(p5) & (full["f_ht_5"] == 1), p5 / np.maximum(p0, 1e-6) - 1.0, np.nan)
    full["is_5d_t1o_ret"] = np.where((p1 > 0) & np.isfinite(p5) & (full["f_ht_5"] == 1) & (full["t1_buyable_open"] == 1), p5 / np.maximum(p1, 1e-6) - 1.0, np.nan)

    w1a_df = w1a_sc_fn(full)
    full["w1a_sc_final"] = w1a_df[f"{w1a_prefix}_final"].to_numpy(np.float32)
    full["w1a_sc_t1o"] = w1a_df[f"{w1a_prefix}_t1o_final"].to_numpy(np.float32)
    full["w1a_sc_inst"] = w1a_df[f"{w1a_prefix}_inst_final"].to_numpy(np.float32)
    full["w1a_sc_inst_t1o"] = w1a_df[f"{w1a_prefix}_inst_t1o_final"].to_numpy(np.float32)
    full["w1a_tie_coev"] = w1a_df["tie_coev"].to_numpy(np.float32)
    del w1a_df

    p_iv, p_vt = save_split_lockbox(full, out_dir, prefix)
    n_total = len(full)
    n_is = int((full["sig_date"] <= "2023-12-31").sum())
    n_val = int(((full["sig_date"] >= "2024-01-01") & (full["sig_date"] <= "2025-06-30")).sum())
    n_vault = int((full["sig_date"] >= "2025-07-01").sum())
    del full
    gc.collect()

    merged_meta = _merge_meta(base_meta, inst_meta, thm_cat)
    iv_df = pd.read_parquet(p_iv)
    atlas_eod = compute_is_factor_atlas_w2(iv_df, merged_meta, out_dir / "factor_atlas_200plus.csv", target_col="is_5d_eod_ret")
    atlas_t1o = compute_is_factor_atlas_w2(iv_df, merged_meta, out_dir / "factor_atlas_t1o_is.csv", target_col="is_5d_t1o_ret")
    del iv_df
    gc.collect()

    info = {
        "track": name, "prefix": prefix,
        "n_total": n_total, "n_is": n_is, "n_val": n_val, "n_vault": n_vault,
        "n_factors": len(merged_meta),
        "n_thm_factors": int(thm_cat["factor"].nunique()),
        "n_atlas_eod": int(len(atlas_eod)),
        "n_atlas_t1o": int(len(atlas_t1o)),
        "elapsed_sec": round(time.time() - t0, 1),
        "rss_mb": rss_mb(),
    }
    (out_dir / "pool_build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build_wave2_pools] {name} DONE: {json.dumps(info, ensure_ascii=False)}", flush=True)
    return info


def main() -> None:
    t0 = time.time()
    env = build_shared_env(start_slice="2020-01-02", end_cutoff="2026-12-02", include_bj=True)
    thm_ctx = build_thermometer_context(end_cutoff="2026-12-02", env=env, include_flash_dedup=True)
    r_20 = _build_one_track(
        "track_20cm_thermo", "w2_20cm", "e3",
        build_raw_e3_candidates, add_e3_specific_factors, compute_e3_scorecards, "sc_e3",
        env, thm_ctx,
    )
    r_eb = _build_one_track(
        "track_erbo_thermo", "w2_erbo", "e2",
        build_raw_e2_candidates, add_e2_specific_factors, compute_e2_scorecards, "sc_e2",
        env, thm_ctx,
    )
    print(f"[build_wave2_pools] ALL DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
