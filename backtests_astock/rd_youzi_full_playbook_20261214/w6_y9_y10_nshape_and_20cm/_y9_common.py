#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_y9_common.py — Shared strict-PIT paths, Y9/Y10 overlap sets, simulator & D15 evaluator for Round 4B."""
from __future__ import annotations

import pickle, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

W6_DIR = Path(__file__).resolve().parent
W3R_DIR = W6_DIR.parent / "w3_c4_refine_and_zhongjun"
for _p in (W3R_DIR,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _y_common as yc  # noqa: E402
import _w2c_common as w2c  # noqa: E402


def load_y9_y10_overlaps() -> dict[str, set[tuple[str, str]]]:
    ov = yc.load_full_overlaps()
    with open(yc.RD1_W3 / "s5_p13_baseline_cache.pkl", "rb") as f:
        s5 = pickle.load(f)
    s5_all = pd.concat([s5["v2_p13"], s5["v3_clean"]], ignore_index=True)
    s5_all["buy_date"] = s5_all["buy_date"].astype(str).str[:10]
    s5_all["code6"] = s5_all["code6"].astype(str).str.zfill(6)
    s12 = s5_all[s5_all["sid"] == "s_1to2"]
    ov["s_1to2"] = set(zip(s12["buy_date"], s12["code6"]))
    s20 = s5_all[s5_all["sid"].str.startswith("s_20cm")]
    ov["s_20cm"] = set(zip(s20["buy_date"], s20["code6"]))
    u_led = pd.read_parquet(yc.W3OPT_DIR / "subacct_unified_ledger.parquet", columns=["subacct_id", "buy_date", "code6"])
    rc1 = u_led[u_led["subacct_id"] == "R_C1_DeepDip_GE13T"]
    ov["R_C1_DeepDip"] = set(zip(rc1["buy_date"].astype(str).str[:10], rc1["code6"].astype(str).str.zfill(6)))
    y5_tr = pd.read_parquet(W3R_DIR / "y5_y6_trades.parquet", columns=["family", "buy_date", "code6"])
    y5_sub = y5_tr[y5_tr["family"] == "Y5"]
    ov["Y5"] = set(zip(y5_sub["buy_date"].astype(str).str[:10], y5_sub["code6"].astype(str).str.zfill(6)))
    return ov
