#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rd076_eval.py — Full 2Y daily pure-T+1-open evaluator (3 params + 3 disjoint tiers)."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np


def _three_params(recs: list[tuple[float, int]]) -> dict[str, Any]:
    if not recs:
        return {"n": 0, "mean": None, "med": None, "day_mean": None, "day_med": None}
    gs = [r[0] for r in recs]
    ds = [r[1] for r in recs]
    return {
        "n": len(recs),
        "mean": round(statistics.mean(gs), 2),
        "med": round(statistics.median(gs), 2),
        "day_mean": round(statistics.mean(ds), 1),
        "day_med": round(statistics.median(ds), 1),
    }


def summarize_with_tiers(recs: list[tuple[float, int]]) -> dict[str, Any]:
    n = len(recs)
    tiers = {}
    for k, fn in (
        ("lt5", lambda x: x[0] < 5.0),
        ("b5_10", lambda x: 5.0 <= x[0] < 10.0),
        ("ge10", lambda x: x[0] >= 10.0),
    ):
        sub = [r for r in recs if fn(r)]
        st = _three_params(sub)
        st["pct"] = round(len(sub) / n * 100.0, 1) if n else 0.0
        tiers[k] = st
    return {"all": _three_params(recs), "tiers": tiers}


def eval_pool_peak(store: Any, ti: int, k: int, H: int) -> tuple[float, int, float]:
    em = store.eval_mats
    js = store.pool_js[k]
    b_js = js[em["buyable"][ti + 1, js]]
    if len(b_js) == 0:
        return 0.0, 1, 0.0
    gap = round(float(np.mean(em["open_ret"][ti + 1, b_js])) * 100.0, 2)
    nav = np.empty((H, len(b_js)), dtype=np.float64)
    nav[0, :] = 1.0 + em["intra_ret"][ti + 1, b_js].astype(np.float64)
    for h in range(1, H):
        r_s = np.where(np.isfinite(em["ret"][ti + 1 + h, b_js]), em["ret"][ti + 1 + h, b_js].astype(np.float64), 0.0)
        nav[h, :] = nav[h - 1, :] * (1.0 + r_s)
    cum = (nav.mean(axis=1) - 1.0) * 100.0
    return round(float(np.max(cum)), 2), int(np.argmax(cum)) + 1, gap


def _continuity_buckets(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    b: dict[str, list[tuple[float, int]]] = {
        "d1_first": [], "d2_all": [], "d2_2to1": [], "d2_1to1": [],
        "d2_1to2": [], "d2_2to2": [], "d3_plus": [], "cnt4_ge3": [], "any_2to1": [],
    }
    for i, cur in enumerate(rows):
        if cur["avail_days"] < 15 or len(cur["bullish"]) < 2:
            continue
        top2 = cur["bullish"][:2]
        prev_t2 = rows[i - 1]["bullish"][:2] if i >= 1 else []
        prev2_t2 = rows[i - 2]["bullish"][:2] if i >= 2 else []
        for rank_idx, item in enumerate(top2, 1):
            val = item[key]
            rec = (item["open_max15"], item["peak_day15"])
            # 4-day count (needs i >= 3)
            if i >= 3:
                c4 = sum(1 for j in range(i - 3, i + 1) if any(x[key] == val for x in rows[j]["bullish"][:2]))
                if c4 >= 3:
                    b["cnt4_ge3"].append(rec)
            # Streak length back from i
            st = 1
            j = i - 1
            while j >= 0 and any(x[key] == val for x in rows[j]["bullish"][:2]):
                st += 1
                j -= 1
            # Check yesterday rank (highest rank if same-L1 appears twice)
            p_ranks = [r_i for r_i, x in enumerate(prev_t2, 1) if x[key] == val]
            p_rank = min(p_ranks) if p_ranks else None
            if p_rank == 2 and rank_idx == 1:
                b["any_2to1"].append(rec)
            if i >= 1 and st == 1:
                b["d1_first"].append(rec)
            elif i >= 2 and st == 2:
                b["d2_all"].append(rec)
                if p_rank == 2 and rank_idx == 1:
                    b["d2_2to1"].append(rec)
                elif p_rank == 1 and rank_idx == 1:
                    b["d2_1to1"].append(rec)
                elif p_rank == 1 and rank_idx == 2:
                    b["d2_1to2"].append(rec)
                elif p_rank == 2 and rank_idx == 2:
                    b["d2_2to2"].append(rec)
            elif st >= 3:
                b["d3_plus"].append(rec)
    return {k: summarize_with_tiers(v) for k, v in b.items()}
