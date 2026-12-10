#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""factor_test_kit.py — Public facade for S4.4 standardized new-factor backtesting (Gates 0 to 6)."""
from __future__ import annotations

import sys
from pathlib import Path

_LAB = Path(__file__).resolve().parent
if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))

from _kit_core import (  # noqa: E402,F401
    FEE_RT,
    LAB_DIR,
    REG_JSONL,
    REG_MD,
    SFC_PQ,
    SIM,
    d15_eval,
    load_csi300,
    load_sfc,
    rebuild_registry_md,
    register_factor,
    run_gate0_pit_audit,
)
from _kit_gate1 import (  # noqa: E402,F401
    build_unbiased_board_transitions,
    run_gate1_fullmarket,
)
from _kit_gate234 import (  # noqa: E402,F401
    judge_ladder_gate23,
    run_gate23_10cm,
    run_gate23_20cm,
    run_gate4_orthogonality,
)
from _kit_gate5 import run_gate5_full_portfolio  # noqa: E402,F401
