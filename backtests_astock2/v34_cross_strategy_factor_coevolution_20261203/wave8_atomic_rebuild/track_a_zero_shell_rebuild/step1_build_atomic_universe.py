#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_atomic_universe.py — Subprocess-isolated Step 1 builder (`--mode iv|trunc|full`)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

W8_DIR = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["iv", "trunc", "full"])
    args = ap.parse_args()
    py = sys.executable
    for script in ("_w8_sub1a_mkt_tech.py", "_w8_sub1b_cat_theme.py"):
        print(f"=== Running {script} --mode {args.mode} ===", flush=True)
        subprocess.run([py, str(W8_DIR / script), "--mode", args.mode], check=True)

    # Hard row-alignment & <45 MB shard size verification
    from w8_common import CACHE_DIR, load_parquet_sharded
    a = load_parquet_sharded(CACHE_DIR / f"w8_feat_1a_{args.mode}.parquet", columns=["date", "code6"])
    b = load_parquet_sharded(CACHE_DIR / f"w8_feat_1b_{args.mode}.parquet", columns=["date", "code6"])
    f = pd.read_parquet(CACHE_DIR / f"w8_fwd_{args.mode}.parquet", columns=["date", "code6"])
    assert len(a) == len(b) == len(f), f"Row count mismatch: {len(a)}/{len(b)}/{len(f)}"
    assert (a["date"].astype(str).to_numpy() == b["date"].astype(str).to_numpy()).all(), "1a/1b date mismatch!"
    assert (a["code6"].astype(str).to_numpy() == b["code6"].astype(str).to_numpy()).all(), "1a/1b code mismatch!"
    assert (a["date"].astype(str).to_numpy() == f["date"].astype(str).to_numpy()).all(), "1a/fwd date mismatch!"
    assert (a["code6"].astype(str).to_numpy() == f["code6"].astype(str).to_numpy()).all(), "1a/fwd code mismatch!"
    for p in CACHE_DIR.glob(f"w8_*_{args.mode}*.parquet"):
        mb = p.stat().st_size / (1024 * 1024)
        assert mb < 45.0, f"{p.name} >= 45 MB ({mb:.1f} MB)!"
    print(f"[Verify {args.mode}] {len(a):,} rows 100% aligned across 1a/1b/fwd, all files <45 MB.")


if __name__ == "__main__":
    main()
