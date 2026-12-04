#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l45_common.py — Read-only adapter & strictly causal feature builder for L4.5 synthesis."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L45_DIR = Path(__file__).resolve().parent
L45_CACHE = L45_DIR / "_cache"
L45_CACHE.mkdir(parents=True, exist_ok=True)

BASE2 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2")
L44A_DIR = BASE2 / "l44_mainline_0925_fusion_20261204"
L44B_DIR = BASE2 / "l44b_reflexivity_decomposition_20261204"
L44E_DIR = BASE2 / "l44e_greeks_and_vol_screen_20261204"
L43_DIR = BASE2 / "l43_resonance_climax_and_clock_switches_20261204"
L41_DIR = BASE2 / "l41_spiral_resonance_sorting_exits_20261203"
W10_DIR = BASE2 / "v40_a1_plus_nested_rotation_20261203"
W8_DIR = BASE2 / "v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"

for _p in (str(L44A_DIR), str(L44B_DIR), str(L44E_DIR), str(L43_DIR), str(L41_DIR), str(W10_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l43_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, FORBIDDEN_FWD_COLS,
    FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l43_ctx, compute_cscv_pbo, compute_daily_max_nonclx_sc,
    compute_row_sw2_flags, load_gap_pct_only, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, rss_mb, score_l41_scheme,
    slice_d15_metrics,
)
from l44_common import build_l44_ctx, compute_best_comp_rk, extract_row_0925_feats  # noqa: E402
from l44b_common import build_t2_theme_mats  # noqa: E402
from l44b_project import project_t2_atoms_to_df  # noqa: E402
from l43_sim_engine import (  # noqa: E402
    build_l41_queue, eval_paired_diff_l43, prepare_ma5, run_l43_sim,
)
from run_greeks_probe import compute_row_greeks  # noqa: E402
from w10_audit_helpers import branch_breakdown, verify_raw_trades  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def extract_row_greeks_aligned(
    px: dict[str, Any], df: pd.DataFrame, elig_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal (<= sig_t) Greeks aligned to all rows of `df`."""
    n = len(df)
    out = {
        "amp20": np.full(n, 0.04, dtype=np.float32),
        "vol20": np.full(n, 0.03, dtype=np.float32),
        "beta": np.full(n, 1.0, dtype=np.float32),
        "alpha": np.zeros(n, dtype=np.float32),
        "gamma": np.zeros(n, dtype=np.float32),
        "vega": np.full(n, 1.0, dtype=np.float32),
    }
    gf = compute_row_greeks(px, df, elig_mask)
    if gf.empty:
        return out
    idx = gf["row_i"].to_numpy(np.int32)
    out["amp20"][idx] = gf["amp20"].to_numpy(np.float32)
    out["vol20"][idx] = gf["vol20"].to_numpy(np.float32)
    out["beta"][idx] = gf["beta_20d"].to_numpy(np.float32)
    out["alpha"][idx] = gf["alpha_20d"].to_numpy(np.float32)
    out["gamma"][idx] = gf["gamma_conv"].to_numpy(np.float32)
    out["vega"][idx] = gf["vega_exp"].to_numpy(np.float32)
    return out


def build_l45_bundle(cutoff: str, pool_mode: str) -> dict[str, Any]:
    """Load strictly causal price/pool/T2/09:25/Greeks context up to `cutoff`."""
    px = load_px_hub(cutoff)
    df = load_l41_pool(pool_mode)
    assert str(df["date"].max()) <= cutoff, f"Leakage: {df['date'].max()} > {cutoff}"
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(df.columns))
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df.columns))
    gap = load_gap_pct_only(pool_mode) if pool_mode != "trunc" else np.zeros(len(df), dtype=np.float64)
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
    ma5 = prepare_ma5(px)
    ctx43 = build_l43_ctx(px, cutoff)
    flags43 = compute_row_sw2_flags(df, ctx43)
    max_sc = compute_daily_max_nonclx_sc(df, sc0, flags43["is_climax"], ctx43["T"], B1_SPEC["thr"])
    ctx44 = build_l44_ctx(px, ctx43, cutoff)
    rf = extract_row_0925_feats(df, ctx44)
    def_rk = compute_best_comp_rk(ctx44, rf)
    tctx = build_t2_theme_mats(px, cutoff)
    proj = project_t2_atoms_to_df(df, tctx)
    greeks = extract_row_greeks_aligned(px, df, sc0 >= 95.0)
    return {
        "cutoff": cutoff, "px": px, "df": df, "gap": gap,
        "feat": feat, "extras": extras,
        "sc0": sc0, "hd0": hd0, "br0": br0, "rc0": rc0, "tr0": tr0,
        "ma5": ma5, "ctx43": ctx43, "max_sc": max_sc,
        "ctx44": ctx44, "rf": rf, "def_rk": def_rk,
        "proj": proj, "greeks": greeks,
    }
