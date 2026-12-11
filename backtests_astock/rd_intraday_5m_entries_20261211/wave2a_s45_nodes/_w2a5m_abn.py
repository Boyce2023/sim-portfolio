#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2a5m_abn.py — Fast PIT A1..A4 lookup for intraday candidate pools."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent.parent
W1C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
W5B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
for _p in (W1C_DIR, W5B_DIR, S42_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _fm_pit_audit as pa  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402


def compute_abn_map(pairs: list[tuple[str, str]], zd_df: pd.DataFrame) -> tuple[dict[tuple[str, str], tuple[float, float, int, int]], Any]:
    """Return {(sig_date, code6): (sp10, sp30, reg10, zd_flag)} and strict zdjk_fn."""
    u_pairs = sorted({(str(sd)[:10], str(c6).zfill(6)) for sd, c6 in pairs if sd and len(str(sd)) >= 10})
    abn_df = wlib.compute_pit_abn_for_pairs(u_pairs) if u_pairs else pd.DataFrame()
    zdjk_fn = pa.make_strict_zdjk_checker(zd_df)
    abn_map: dict[tuple[str, str], tuple[float, float, int, int]] = {}
    if not abn_df.empty:
        for r in abn_df.itertuples(index=False):
            zf = int(bool(r.zdjk_active) or bool(r.zdjk_json_same_dt))
            abn_map[(str(r.sig_date)[:10], str(r.code6).zfill(6))] = (
                float(r.space_10d100_t1), float(r.space_30d200_t1), int(r.reg_letter_10d), zf
            )
    return abn_map, zdjk_fn
