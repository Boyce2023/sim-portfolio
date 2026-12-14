#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_rp_common.py — Shared S5 loaders, bundle definitions, and D15/universality helpers."""
from __future__ import annotations

import os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
TIER3 = S5_DIR / "tier3"
GATE5 = S5_DIR / "gate5_s5"
TRANS = S5_DIR / "transient_26h2"
OUT_DIR = S5_DIR / "regime_prio"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (TIER3, GATE5):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _g5_helper as gh  # noqa: E402
import _s5_common as s5c  # noqa: E402
import _s5_metrics as s5m  # noqa: E402
import _s5_portfolio as s5p  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402

BUCKETS = [
    ("ALL_AMT", -1e9, 1e9),
    ("B1_lt1.3T", -1e9, 1.3),
    ("B2_1.3_1.7T", 1.3, 1.7),
    ("B3_1.7_2.0T", 1.7, 2.0),
    ("B4_ge2.0T", 2.0, 1e9),
]

S45_PRIO_DEFAULT = {
    "s_5ban": 0.1, "s_duli_20cm": 0.2,
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0,
    "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}
S45_SUB_DEFAULT = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}


def get_bundle_defs(specs_map: dict[str, dict[str, Any]]) -> dict[str, tuple[list[dict[str, Any]], str]]:
    def _cl(cid: str, trk: str | None = None) -> dict[str, Any]:
        d = dict(specs_map[cid])
        if trk is not None:
            d["track"] = trk
        return d

    return {
        "00_BASE": ([], "ALL_TIME"),
        "BND4_Lean3_Ortho": (
            [_cl("G1_ANC_2to3_auth_nf_p10"), _cl("G1_E02_L4_mainop_r8"), _cl("G2_1to2_S1c_exit0935")],
            "T3_PROG_05_10_15",
        ),
        "BND1_TIERED_HYBRID": (
            [
                _cl("G2_1to2_S1c_exit0935", "ALL_TIME"),
                _cl("G2_2to3_reopen0_p10", "ALL_TIME"),
                _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"),
                _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"),
                _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15"),
            ],
            "TIERED_CUSTOM",
        ),
        "BND2_TIERED_HYBRID": (
            [
                _cl("G2_1to2_S1c_exit0935", "ALL_TIME"),
                _cl("G2_2to3_reopen0_p10", "ALL_TIME"),
                _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"),
                _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"),
                _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"),
                _cl("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"),
                _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15"),
            ],
            "TIERED_CUSTOM",
        ),
    }


def get_filtered_pools(env: dict[str, Any], bundle_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    st, hub = env["st"], env["hub"]
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    specs, trk = get_bundle_defs(env["specs_map"])[bundle_name]
    if not specs:
        return st["b2_rk1"].copy(), st["b3_rk1"].copy()
    v2 = s5p._filter_nopromote_pool(
        st["b2_rk1"], specs, hub, rp["mkt_amt_t"], base["prev_all"], st["thr_1to2"], trk, env["tox_lu"], env["ov_maps"], env["sfc_map"]
    )
    v3 = s5p._filter_nopromote_pool(
        st["b3_rk1"], specs, hub, rp["mkt_amt_t"], base["prev_all"], st["thr_1to2"], trk, env["tox_lu"], env["ov_maps"], env["sfc_map"]
    )
    return v2, v3
