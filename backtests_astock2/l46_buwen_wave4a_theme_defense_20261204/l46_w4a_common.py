#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w4a_common.py — Read-only adapter to L4.5, W1 & W2 for L4.6 Wave 4A."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

L46_W4A_DIR = Path(__file__).resolve().parent
L46_W4A_CACHE = L46_W4A_DIR / "_cache"
L46_W4A_CACHE.mkdir(parents=True, exist_ok=True)
(L46_W4A_CACHE / "diag_scripts").mkdir(parents=True, exist_ok=True)

BASE2 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2")
L45_DIR = BASE2 / "l45_unified_synthesis_20261204"
L46_W1_DIR = BASE2 / "l46_buwen_wave1_20261204"
L46_W2_DIR = BASE2 / "l46_buwen_wave2_regime_20261204"
L43_DIR = BASE2 / "l43_resonance_climax_and_clock_switches_20261204"
L44B_DIR = BASE2 / "l44b_reflexivity_decomposition_20261204"
W8_DIR = BASE2 / "v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"

for _p in (str(L45_DIR), str(L46_W1_DIR), str(L46_W2_DIR), str(L43_DIR), str(L44B_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l45_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, FORBIDDEN_FWD_COLS,
    FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l45_bundle, compute_cscv_pbo, rss_mb, score_l41_scheme, slice_d15_metrics,
)
from l43_common import MAINLINE_PQ, RES_CACHE, calc_fee_rates  # noqa: E402
from w10_common import pwl  # noqa: E402
from l45_schemes import apply_l45_scheme, compute_branch_greek_flags  # noqa: E402
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l45_audit_utils import perturb_l45_spec  # noqa: E402
from l43_sim_engine import eval_paired_diff_l43, eval_single_signal_l43, run_l43_sim  # noqa: E402
from step1b_probe_rot_clean import build_causal_indices, gt_ma, hyst  # noqa: E402
from l44_common import compute_best_comp_rk  # noqa: E402
from l46_w1_features import build_wave1_features  # noqa: E402
from l46_w2_features import build_wave2_features, compute_core_leader_thermometer  # noqa: E402
from l46_w2_schemes import FROZEN_W2_SPECS, apply_w2_scheme, perturb_w2_spec  # noqa: E402
from w10_audit_helpers import branch_breakdown, verify_raw_trades  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
E0_EXIT: dict[str, Any] = {"exit_mode": "e0", **EX_C6}
