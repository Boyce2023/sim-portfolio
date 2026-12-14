#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_abn_pit.py — Exact PIT T-1 10d100% and 30d200% abnormal fluctuation space calculator."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

SFC_PQ = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = "sim-portfolio/scripts/s44_index_klines_cache.json"


def compute_abn_space_map(codes_needed: list[str], target_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Compute exact PIT (space_10d100, space_30d200, min_abn_space) for (code6, t1_date) pairs."""
    idx_raw = json.loads(open(IDX_JSON, "r", encoding="utf-8").read())
    bench_map = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
    imap = {
        p2: {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw[sym].items()}
        for p2, sym in bench_map.items()
    }
    sfc_sub = pd.read_parquet(
        SFC_PQ, columns=["date", "code6", "adj_close", "listed_days"],
        filters=[("code6", "in", sorted(set(codes_needed))), ("date", ">=", "2021-01-01")],
    ).sort_values(["code6", "date"]).reset_index(drop=True)

    all_dts = sorted(sfc_sub["date"].unique().tolist())
    dt_to_mi = {d: i for i, d in enumerate(all_dts)}
    chains = {}
    for p2, mp in imap.items():
        arr = [mp.get(d, 0.0) for d in all_dts]
        ch = [1.0] * len(all_dts)
        for i in range(1, len(all_dts)):
            ch[i] = ch[i - 1] * (arr[i] / arr[i - 1]) if (arr[i] > 0 and arr[i - 1] > 0) else ch[i - 1]
        chains[p2] = ch

    res_map: dict[tuple[str, str], tuple[float, float, float]] = {}
    for c6, g in sfc_sub.groupby("code6", sort=False):
        p2 = c6[:2] if c6[:2] in ("60", "00", "30", "68") else "00"
        ch = chains[p2]
        dts = g["date"].tolist()
        ac = g["adj_close"].to_numpy(float)
        ld = g["listed_days"].fillna(0).to_numpy(float)
        mis = [dt_to_mi[d] for d in dts]
        f10 = f30 = 0
        for t in range(1, len(dts)):
            at = ac[t]
            if ld[t] <= 5.0 or at <= 0 or ac[t - 1] <= 0:
                f10 = f30 = t
                continue
            if mis[t] - mis[t - 1] > 1:
                if t - 1 > f10:
                    f10 = t - 1
                if t - 1 > f30:
                    f30 = t - 1
            ct = ch[mis[t]]
            lo10 = max(f10, t - 10)
            sp10 = 100.0
            if lo10 <= t - 1 and at >= 1.45 * ac[lo10:t].min():
                v10 = max((at / ac[b] - ct / ch[mis[b]]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    sp10 = 100.0 - v10
                    f10 = t
            if (c6, dts[t]) in target_pairs and sp10 == 100.0:
                ln10 = max(f10, t - 9)
                sp10 = min((ac[b] / at * (1.0 + ct / ch[mis[b]]) - 1.0) * 100.0 for b in range(ln10, t + 1))

            lo30 = max(f30, t - 30)
            sp30 = 200.0
            if lo30 <= t - 1 and at >= 2.25 * ac[lo30:t].min():
                v30 = max((at / ac[b] - ct / ch[mis[b]]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    sp30 = 200.0 - v30
                    f30 = t
            if (c6, dts[t]) in target_pairs and sp30 == 200.0:
                ln30 = max(f30, t - 29)
                sp30 = min((ac[b] / at * (2.0 + ct / ch[mis[b]]) - 1.0) * 100.0 for b in range(ln30, t + 1))

            if (c6, dts[t]) in target_pairs:
                res_map[(c6, dts[t])] = (round(float(sp10), 2), round(float(sp30), 2), round(float(min(sp10, sp30)), 2))
    return res_map
