#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_r10_vault_and_merge.py — Single Blind R10 VAULT Orchestrator (Isolated Subprocesses for Peak RSS <= 1400 MB)."""
from __future__ import annotations

import os
import subprocess
import sys

from _w7b_common import W7B_DIR

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for sc in ("step5a_r10_track1_standalone.py", "step5b_r10_track2_merge.py"):
        p = subprocess.run([sys.executable, str(W7B_DIR / sc)], cwd=str(W7B_DIR), env=env, check=False)
        if p.returncode != 0:
            raise SystemExit(p.returncode)


if __name__ == "__main__":
    main()
