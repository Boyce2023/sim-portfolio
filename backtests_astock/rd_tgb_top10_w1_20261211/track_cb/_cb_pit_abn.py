#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_cb_pit_abn.py — Exact causal A1 (ZDJK), A3/A4 abnormal spaces & Q2/Q4 YoY fund delta."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _cb_common import FUND_PQ, SIM


def load_zdjk_checker():
    sys.path.insert(0, str(SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"))
    import _fm_pit_audit as pa  # noqa: E402
    return pa.make_strict_zdjk_checker(pa.load_zdjk_records())


def compute_abn_series_for_stock(
    dts: list[str], ac: list[float], ld: list[float], mi: list[int], imap_arr: list[float],
) -> tuple[dict[str, float], dict[str, float]]:
    n = len(dts)
    sp10_map, sp30_map = {dts[0]: 100.0} if dts else {}, {dts[0]: 200.0} if dts else {}
    if n < 2:
        return sp10_map, sp30_map
    chain = [1.0] * n
    for t in range(1, n):
        vc, vp = imap_arr[mi[t]], imap_arr[mi[t] - 1]
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]

    f10 = f30 = 0
    for t in range(1, n):
        at = ac[t]
        if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
            f10 = f30 = t
            sp10_map[dts[t]], sp30_map[dts[t]] = 100.0, 200.0
            continue
        if mi[t] - mi[t - 1] > 1:
            if t - 1 > f10: f10 = t - 1
            if t - 1 > f30: f30 = t - 1
        ct = chain[t]

        lo10 = f10 if f10 > t - 10 else t - 10
        sp10, trig10 = 100.0, False
        if lo10 <= t - 1:
            if at >= 1.45 * min(ac[lo10:t]):
                v10 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    trig10, sp10 = True, 100.0 - v10
            if not trig10:
                ln10 = f10 if f10 > t - 9 else t - 9
                sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
        if trig10:
            f10 = t

        lo30 = f30 if f30 > t - 30 else t - 30
        sp30, trig30 = 200.0, False
        if lo30 <= t - 1:
            if at >= 2.25 * min(ac[lo30:t]):
                v30 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    trig30, sp30 = True, 200.0 - v30
            if not trig30:
                ln30 = f30 if f30 > t - 29 else t - 29
                sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
        if trig30:
            f30 = t

        sp10_map[dts[t]] = round(float(sp10), 2)
        sp30_map[dts[t]] = round(float(sp30), 2)
    return sp10_map, sp30_map


def load_fund_yoy_pit() -> dict[str, list[tuple[str, float]]]:
    fh = pq.read_table(FUND_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt_yoy"]).to_pandas()
    fh["q"] = fh["report_date"].astype(str).str[5:10]
    fh = fh[fh["q"].isin(["06-30", "12-31"])].copy()
    fh["c6"] = fh["code"].astype(str).str.zfill(6)
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh = fh.sort_values(["c6", "av", "report_date"])
    out: dict[str, list[tuple[str, float]]] = {}
    for c6, av, yoy in zip(fh["c6"], fh["av"], fh["fund_cnt_yoy"]):
        if pd.notna(yoy):
            out.setdefault(c6, []).append((av, float(yoy)))
    return out


def lookup_fund_yoy(c6: str, t1_dt: str, mp: dict[str, list[tuple[str, float]]]) -> float:
    val = np.nan
    for av, yoy in mp.get(c6, ()):
        if av <= t1_dt:
            val = yoy
        else:
            break
    return val
