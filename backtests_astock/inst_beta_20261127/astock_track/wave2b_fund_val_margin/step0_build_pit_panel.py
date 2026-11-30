#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_pit_panel.py: Orchestrates 4 subprocess-isolated passes (Peak RSS < 1.7 GB each)."""
from __future__ import annotations
import os, sys, subprocess, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MMAP = f"{HERE}/_mmap"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", default=DEFAULT_MMAP)
    args = ap.parse_args()
    raw_dir = f"{args.mmap_dir}/raw"
    os.makedirs(raw_dir, exist_ok=True)
    for sc, extra in [
        ("step0_p1_prices.py", ["--cutoff", args.cutoff, "--raw-dir", raw_dir]),
        ("step0_p2a_val.py", ["--cutoff", args.cutoff, "--raw-dir", raw_dir]),
        ("step0_p2b_masks.py", ["--raw-dir", raw_dir]),
        ("step0_p3_sw_regimes.py", ["--cutoff", args.cutoff, "--mmap-dir", args.mmap_dir]),
    ]:
        subprocess.run([sys.executable, f"{HERE}/{sc}"] + extra, check=True)

if __name__ == "__main__":
    main()
