#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""load_s62_backtest_ssot.py — Single clean loader for S6.2 5Y backtest SSOT (zero legacy pool links)."""
from __future__ import annotations
import hashlib, json, pickle
from pathlib import Path
from typing import Any

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SSOT_DIR = SIM / "data/backtest_ssot"
SSOT_PKL = SSOT_DIR / "s62_5y_portfolio_ssot.pkl"
SSOT_MANIFEST = SSOT_DIR / "s62_ssot_manifest.json"
SSOT_TRADES_CSV = SSOT_DIR / "s62_5y_full_trades_120bps.csv"


def load_s62_ssot(verify_sha: bool = True) -> dict[str, Any]:
    """Load verified S6.2 5Y portfolio SSOT. Fails closed if version/SHA drifts."""
    if not SSOT_MANIFEST.exists() or not SSOT_PKL.exists():
        raise FileNotFoundError(f"Missing S6.2 backtest SSOT under {SSOT_DIR}")
    meta = json.loads(SSOT_MANIFEST.read_text(encoding="utf-8"))
    if verify_sha:
        sha = hashlib.sha256(SSOT_PKL.read_bytes()).hexdigest()
        if sha != meta.get("pkl_sha256"):
            raise ValueError(f"SSOT SHA mismatch: actual={sha[:12]} != manifest={str(meta.get('pkl_sha256'))[:12]}")
    pkg = pickle.load(open(SSOT_PKL, "rb"))
    pkg["manifest"] = meta
    return pkg
