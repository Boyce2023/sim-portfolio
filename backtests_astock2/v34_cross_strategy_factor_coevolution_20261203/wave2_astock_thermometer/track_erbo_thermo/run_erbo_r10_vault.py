#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_erbo_r10_vault.py — Round 10 VAULT one-shot unsealing & D15 certification for 缩量二波."""
from __future__ import annotations

import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"

TRACK_DIR = Path(__file__).resolve().parent
W2_DIR = TRACK_DIR.parent
for _p in (str(TRACK_DIR), str(W2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _w2_r10_common import run_w2_r10_vault  # noqa: E402
from run_erbo_r1_to_r9 import gate_erbo  # noqa: E402
from scorecards_erbo_thermo import SCORECARD_DEFS_ERBO, compute_erbo_thermo_scorecards  # noqa: E402


def main() -> None:
    run_w2_r10_vault(
        out_dir=TRACK_DIR,
        prefix="w2_erbo",
        title_cn="缩量二波",
        sc_fn=compute_erbo_thermo_scorecards,
        sc_defs=SCORECARD_DEFS_ERBO,
        gate_fn=gate_erbo,
        w1a_ref_dir="track_e2_coev",
    )


if __name__ == "__main__":
    main()
