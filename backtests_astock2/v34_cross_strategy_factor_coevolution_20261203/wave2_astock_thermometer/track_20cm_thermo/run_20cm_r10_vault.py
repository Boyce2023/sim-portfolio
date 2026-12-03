#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_20cm_r10_vault.py — Round 10 VAULT one-shot unsealing & D15 certification for 20cm 补涨."""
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
from run_20cm_r1_to_r9 import gate_20cm  # noqa: E402
from scorecards_20cm_thermo import SCORECARD_DEFS_20CM, compute_20cm_thermo_scorecards  # noqa: E402


def main() -> None:
    run_w2_r10_vault(
        out_dir=TRACK_DIR,
        prefix="w2_20cm",
        title_cn="20cm 补涨",
        sc_fn=compute_20cm_thermo_scorecards,
        sc_defs=SCORECARD_DEFS_20CM,
        gate_fn=gate_20cm,
        w1a_ref_dir="track_e3_coev",
    )


if __name__ == "__main__":
    main()
