#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_20cm_r1_to_r9.py — Execute 100% score-only R1-R9 co-evolution for 20cm 补涨 + Thermometer."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

TRACK_DIR = Path(__file__).resolve().parent
W2_DIR = TRACK_DIR.parent
COEV_DIR = W2_DIR.parent
for _p in (str(TRACK_DIR), str(W2_DIR), str(COEV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _w2_r1_to_r9_common import run_w2_r1_to_r9  # noqa: E402
from scorecards_20cm_thermo import compute_20cm_thermo_scorecards  # noqa: E402

E3_EXITS: dict[str, dict[str, Any]] = {
    "X16_BASE": dict(tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP25_T15_60": dict(tp_intra=0.25, sl_close=-0.08, trail_arm=0.15, trail_keep=0.60, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP30_STALL3": dict(tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True, stall_day=3, stall_min_cum=-0.025),
    "TP32_T18_65": dict(tp_intra=0.32, sl_close=-0.08, trail_arm=0.18, trail_keep=0.65, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP28_T14_H6": dict(tp_intra=0.28, sl_close=-0.08, trail_arm=0.14, trail_keep=0.60, base_h=6, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP35_T20_ZT13": dict(tp_intra=0.35, sl_close=-0.08, trail_arm=0.20, trail_keep=0.65, base_h=5, ext_h=9, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
}


def gate_20cm(df: pd.DataFrame, amt_min: float, fmv_max: float) -> np.ndarray:
    a = pd.to_numeric(df["d1_amt_yi"], errors="coerce").fillna(0.0).to_numpy(float)
    f = pd.to_numeric(df["d1_fmv_yi"], errors="coerce").fillna(999.0).to_numpy(float)
    return (a >= amt_min) & (f <= fmv_max) & (a > 0)


def main() -> None:
    run_w2_r1_to_r9(
        out_dir=TRACK_DIR,
        prefix="w2_20cm",
        exits=E3_EXITS,
        base_ek="TP32_T18_65",
        sc_fn=compute_20cm_thermo_scorecards,
        k_default=0.85,
        gate_fn=gate_20cm,
        base_amt=0.35,
        base_fmv=150.0,
        base_thr=82.0,
        thr_grid=[80.0, 81.0, 82.0, 83.0, 84.0],
        cd_grid=[0, 3],
        primary_mode="EOD",
    )


if __name__ == "__main__":
    main()
