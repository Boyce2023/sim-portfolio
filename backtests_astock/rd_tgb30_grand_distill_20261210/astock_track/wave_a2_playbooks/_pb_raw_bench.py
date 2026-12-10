#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pb_raw_bench.py — Same-board raw pool & active-pool benchmarks (vectorized per stock)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from _pb_data import ERAS


def compute_raw_board_benchmarks(packed: dict[str, dict[str, Any]], cal_all: list[str]) -> pd.DataFrame:
    """Compute D2/D3/ZTRide daily_ew & raw stats for 10cm/20cm/ALL and active(zt20>=1) pools."""
    # Accumulators: pool_key -> horizon -> date -> [sum_r80, cnt, win_cnt, bl7_cnt, sum_pos, cnt_pos, sum_neg, cnt_neg]
    # To compute exact mean/WR/PLR/bl7% and daily_ew across eras with minimal memory:
    # Store daily [sum_r80, n, n_win, n_bl7, sum_pos, n_pos, sum_neg, n_neg] per (pool, horizon, dt)
    pools = ["RAW_10cm", "RAW_20cm", "RAW_ALL", "ACT20_10cm", "ACT20_20cm"]
    acc: dict[tuple[str, str], dict[str, list[float]]] = {
        (p, h): defaultdict(lambda: [0.0, 0, 0, 0, 0.0, 0, 0.0, 0])
        for p in pools for h in ("d2", "d3", "zt")
    }

    for c6, d in packed.items():
        dts = d["dts"]
        n = len(dts)
        if n < 5:
            continue
        is_20 = bool(d["is_20"])
        op_lim = 0.195 if is_20 else 0.095
        is_st, ldays = d["is_st"], d["ldays"]
        op, cl, ao, ac, amt, op_r = d["op"], d["cl"], d["ao"], d["ac"], d["amt"], d["op_r"]
        is_zt, is_yz, is_dt, zt20 = d["is_zt"], d["is_yz"], d["is_dt"], d["zt20"]

        # Precompute next non-yizi-DT index for each k in 0..n-1
        next_open_idx = np.full(n, n - 1, dtype=int)
        last_ok = n - 1
        for k in range(n - 1, -1, -1):
            next_open_idx[k] = last_ok
            if not (bool(is_yz[k]) and bool(is_dt[k])):
                last_ok = k

        # Precompute first non-ZT index >= k
        first_non_zt = np.full(n, n - 1, dtype=int)
        nxt_nz = n - 1
        for k in range(n - 1, -1, -1):
            if not bool(is_zt[k]):
                nxt_nz = k
            first_non_zt[k] = nxt_nz

        # Eligible buy indices i in 1..n-3
        dt_arr = np.array(dts)
        elig = (
            (dt_arr >= "2021-02-01") & (dt_arr <= "2026-12-03")
            & (~np.roll(is_st, 1)) & (~is_st) & (np.roll(ldays, 1) > 20)
            & (op > 0) & (cl > 0) & (amt > 0) & (ao > 0)
            & (~(is_yz & is_zt)) & (op_r < op_lim) & (~(is_yz & is_dt))
        )
        elig[0] = False
        elig[-1] = False
        idxs = np.flatnonzero(elig)
        if len(idxs) == 0:
            continue

        for i in idxs:
            bd = dts[i]
            ao_i = float(ao[i])
            act = int(zt20[i - 1]) >= 1
            t_pools = ["RAW_20cm" if is_20 else "RAW_10cm", "RAW_ALL"]
            if act:
                t_pools.append("ACT20_20cm" if is_20 else "ACT20_10cm")

            # Compute 3 horizons
            ep_d2 = min(i + 1, n - 1)
            ep_d3 = min(i + 2, n - 1)
            ep_zt = int(first_non_zt[i + 1]) if bool(is_zt[i]) else min(i + 1, n - 1)

            for h, ep0 in (("d2", ep_d2), ("d3", ep_d3), ("zt", ep_zt)):
                if bool(is_dt[ep0]) and ep0 < n - 1:
                    kd = int(next_open_idx[ep0])
                    e_adj = float(ao[kd]) if ao[kd] > 0 else float(ac[kd])
                else:
                    e_adj = float(ac[ep0])
                r80 = (e_adj / ao_i) * (1.0 - 0.0080) - 1.0
                if not np.isfinite(r80):
                    continue
                is_w = 1 if r80 > 0 else 0
                is_bl = 1 if r80 <= -0.07 else 0
                for pk in t_pools:
                    st = acc[(pk, h)][bd]
                    st[0] += r80; st[1] += 1; st[2] += is_w; st[3] += is_bl
                    if r80 > 0:
                        st[4] += r80; st[5] += 1
                    else:
                        st[6] += r80; st[7] += 1

    out_rows = []
    for pk in pools:
        for h in ("d2", "d3", "zt"):
            dmap = acc[(pk, h)]
            for era, lo, hi in ERAS:
                sub_items = [v for dt, v in dmap.items() if lo <= dt <= hi and v[1] > 0]
                if not sub_items:
                    continue
                n_raw = sum(v[1] for v in sub_items)
                sum_r = sum(v[0] for v in sub_items)
                n_win = sum(v[2] for v in sub_items)
                n_bl7 = sum(v[3] for v in sub_items)
                sum_p, n_p = sum(v[4] for v in sub_items), sum(v[5] for v in sub_items)
                sum_n, n_n = sum(v[6] for v in sub_items), sum(v[7] for v in sub_items)
                dews = np.array([v[0] / v[1] * 100.0 for v in sub_items], dtype=float)
                plr = (sum_p / n_p) / abs(sum_n / n_n) if (n_p > 0 and n_n > 0 and abs(sum_n) > 1e-12) else 0.0
                out_rows.append({
                    "pool": pk, "horizon": h, "era": era, "n_raw": n_raw, "days": len(sub_items),
                    "wr%": round(n_win / n_raw * 100.0, 1),
                    "raw_avg%": round(sum_r / n_raw * 100.0, 2),
                    "dew_avg%": round(float(dews.mean()), 2),
                    "dew_wr%": round(float((dews > 0).mean() * 100.0), 1),
                    "plr": round(plr, 2),
                    "bl7%": round(n_bl7 / n_raw * 100.0, 1),
                })
    return pd.DataFrame(out_rows)
