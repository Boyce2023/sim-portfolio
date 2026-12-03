#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_erbo_r1_to_r9.py — Execute 100% score-only R1-R9 co-evolution for 缩量二波 + Thermometer."""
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
from scorecards_erbo_thermo import compute_erbo_thermo_scorecards  # noqa: E402

E2_EXITS: dict[str, dict[str, Any]] = {
    "BASE": dict(tp_intra=0.16, sl_close=-0.08, trail_arm=0.10, trail_keep=0.60, base_h=7, ext_h=10, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP16_F8_D7": dict(tp_intra=0.16, sl_close=-0.08, trail_arm=None, trail_keep=0.60, base_h=7, ext_h=10, ext_min_cum=0.02, zt_cap_h=12, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "TP20_F8_D7": dict(tp_intra=0.20, sl_close=-0.08, trail_arm=None, trail_keep=0.60, base_h=7, ext_h=10, ext_min_cum=0.02, zt_cap_h=12, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "P12_TRAIL_F8": dict(tp_intra=0.35, sl_close=-0.08, trail_arm=0.12, trail_keep=0.60, base_h=8, ext_h=11, ext_min_cum=0.02, zt_cap_h=14, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "TP18_F8_D8": dict(tp_intra=0.18, sl_close=-0.08, trail_arm=0.12, trail_keep=0.60, base_h=8, ext_h=11, ext_min_cum=0.02, zt_cap_h=12, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "ZTU20_T14": dict(tp_intra=0.28, sl_close=-0.08, trail_arm=0.14, trail_keep=0.65, base_h=7, ext_h=10, ext_min_cum=0.02, zt_cap_h=14, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
}


def gate_erbo(df: pd.DataFrame, amt_min: float, _fmv_max: float) -> np.ndarray:
    return pd.to_numeric(df["d1_amt_yi"], errors="coerce").fillna(0.0).to_numpy(float) >= amt_min


def main() -> None:
    run_w2_r1_to_r9(
        out_dir=TRACK_DIR,
        prefix="w2_erbo",
        exits=E2_EXITS,
        base_ek="BASE",
        sc_fn=compute_erbo_thermo_scorecards,
        k_default=0.80,
        gate_fn=gate_erbo,
        base_amt=0.50,
        base_fmv=1e9,
        base_thr=86.0,
        thr_grid=[85.0, 86.0, 87.0, 88.0],
        cd_grid=[3],
        primary_mode="OPEN",
    )


if __name__ == "__main__":
    main()
