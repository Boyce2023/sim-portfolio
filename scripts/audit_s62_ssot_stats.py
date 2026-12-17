#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_s62_ssot_stats.py — Standalone S6.2 5Y SSOT summary & ledger integrity printer."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_s62_backtest_ssot import SSOT_TRADES_CSV, load_s62_ssot


def main() -> None:
    d = load_s62_ssot(verify_sha=True)
    m = d["manifest"]
    full = pd.read_csv(SSOT_TRADES_CSV)
    full["yr"] = full["buy_date"].astype(str).str[:4]
    print(f"SSOT {m['version']} | range={m['date_range']} | sha={m['pkl_sha256'][:12]} | integrity={m['integrity']}")
    for yr, g in full.groupby("yr"):
        r = g["net_ret_120%"].to_numpy(float)
        print(f"  {yr}: n={len(g):3d} wr={(r>0).mean()*100:5.1f}% avg={r.mean():+6.2f}% min={r.min():+6.2f}% max={r.max():+6.2f}%")


if __name__ == "__main__":
    main()
