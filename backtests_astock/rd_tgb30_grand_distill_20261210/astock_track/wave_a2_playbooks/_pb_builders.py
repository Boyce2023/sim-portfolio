#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pb_builders.py — Pure-skeleton signal builders for P01..P05."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from _pb_eval import sim_trade_exits


def build_p01_p02_p05(packed: dict[str, dict[str, Any]]) -> dict[str, pd.DataFrame]:
    """Scan all 10cm/20cm stocks once and emit raw candidate frames for P01, P02, P05."""
    rows_p01, rows_p02, rows_p05a, rows_p05b = [], [], [], []
    for c6, d in packed.items():
        dts, n = d["dts"], len(d["dts"])
        if n < 25:
            continue
        is_20 = bool(d["is_20"])
        is_st, ldays = d["is_st"], d["ldays"]
        amt, amt20, pre_ma20 = d["amt"], d["amt20"], d["pre_ma20"]
        ret, op_r = d["ret"], d["op_r"]
        dd20, dma20 = d["dd20"], d["dma20"]
        ac, max_ac20, max_ac60, pah59 = d["ac"], d["max_ac20"], d["max_ac60"], d["prior_ah59"]
        is_zt, is_yz, is_dt = d["is_zt"], d["is_yz"], d["is_dt"]
        stk, zt20 = d["stk"], d["zt20"]
        max_stk20, max_stk_p19 = d["max_stk20"], d["max_stk_p19"]
        ds_last, ds_prior = d["ds_last"], d["ds_prior"]

        for i in range(21, n - 1):
            bd = dts[i]
            if bd < "2021-02-01" or bd > "2026-12-03":
                continue
            s = i - 1
            if is_st[s] or is_st[i] or ldays[s] <= 20:
                continue

            # P01: amt[T-1]>=10, zt20>=1, stk<=1, breakout 20d/60d high, open_ret in [-3%,+5%] (also store all buyable)
            if amt[s] >= 10.0 and zt20[s] >= 1 and stk[s] <= 1:
                c_dd0 = dd20[s] >= -1e-6
                c_c20 = np.isfinite(max_ac20[s]) and (ac[s] >= max_ac20[s] - 1e-9)
                c_c60 = (ldays[s] > 60) and np.isfinite(max_ac60[s]) and (ac[s] >= max_ac60[s] - 1e-9)
                c_h60 = (ldays[s] > 60) and np.isfinite(pah59[s]) and (ac[s] > pah59[s])
                if c_dd0 or c_c20 or c_c60 or c_h60:
                    tr = sim_trade_exits(d, i)
                    if tr is not None:
                        tr.update({"c_dd0": int(c_dd0), "c_c20": int(c_c20), "c_c60": int(c_c60), "c_h60": int(c_h60)})
                        rows_p01.append(tr)

            # P02: 10cm only, dma20 >= 0, (a) reseal ZT after 3..15d off from >=3B or (b) 2d heavy vol >=1.5*ma20 & ret>3%
            if (not is_20) and dma20[s] >= 0.0:
                p2a = bool(is_zt[s]) and (stk[s] == 1) and (max_stk_p19[s] >= 3) and (3 <= ds_prior[s] <= 15)
                m20_pre = pre_ma20[s]
                m20_cur = amt20[s]
                p2b_pre = (
                    (not is_zt[s]) and (max_stk20[s] >= 3) and (3 <= ds_last[s] <= 15)
                    and np.isfinite(m20_pre) and (m20_pre > 0.05)
                    and (amt[s - 1] >= 1.5 * m20_pre) and (amt[s] >= 1.5 * m20_pre) and (ret[s] > 0.03)
                )
                p2b_cur = (
                    (not is_zt[s]) and (max_stk20[s] >= 3) and (3 <= ds_last[s] <= 15)
                    and (m20_cur > 0.05)
                    and (amt[s - 1] >= 1.5 * m20_cur) and (amt[s] >= 1.5 * m20_cur) and (ret[s] > 0.03)
                )
                if p2a or p2b_pre or p2b_cur:
                    tr = sim_trade_exits(d, i)
                    if tr is not None:
                        tr.update({"p2a": int(p2a), "p2b_pre": int(p2b_pre), "p2b_cur": int(p2b_cur)})
                        rows_p02.append(tr)

            # P05a: 10cm, T-2 is_zt & stk>=2, T-1 first break-board ret<=-7% & not yz_dt
            if (not is_20) and is_zt[s - 1] and (stk[s - 1] >= 2) and (not is_zt[s]) and (ret[s] <= -0.07):
                if not (is_yz[s] and is_dt[s]):
                    if -0.05 <= op_r[i] < 0.095:
                        tr = sim_trade_exits(d, i)
                        if tr is not None:
                            tr.update({"t2_stk": int(stk[s - 1]), "t1_dma20": float(dma20[s])})
                            rows_p05a.append(tr)

            # P05b: 20cm, zt20>=2, ~is_zt[T-1], ds_last in [1,5], T0 open_ret in [-7%, +3%]
            if is_20 and (zt20[s] >= 2) and (not is_zt[s]) and (1 <= ds_last[s] <= 5):
                if -0.07 <= op_r[i] <= 0.03:
                    tr = sim_trade_exits(d, i)
                    if tr is not None:
                        tr.update({"ds_last": int(ds_last[s]), "t1_zt20": int(zt20[s]), "t1_dma20": float(dma20[s])})
                        rows_p05b.append(tr)

    return {
        "p01": pd.DataFrame(rows_p01),
        "p02": pd.DataFrame(rows_p02),
        "p05a": pd.DataFrame(rows_p05a),
        "p05b": pd.DataFrame(rows_p05b),
    }


def build_p03_p04(
    packed: dict[str, dict[str, Any]],
    kpl_sigs: dict[str, Any],
    cal_sfc: list[str],
) -> dict[str, pd.DataFrame]:
    """Build causal trade tables for P03 (A:10cm trend, B:20cm elastic) and P04 (twin PK)."""
    prev_map = kpl_sigs["prev_map"]
    p03_by_sig = kpl_sigs["p03_by_sig"]
    p04_by_sig = kpl_sigs["p04_by_sig"]

    # Invert p03_by_sig by (c6, buy_date) for fast lookup
    rows_p03a, rows_p03b = [], []
    for bd in cal_sfc:
        if bd < "2021-02-01" or bd > "2026-12-03":
            continue
        sd = prev_map.get(bd, "")
        sig = p03_by_sig.get(sd)
        if not sig:
            continue
        s20, s60, sall = sig["w20"], sig["w60"], sig["all"]
        for c6 in sall:
            d = packed.get(c6)
            if d is None or bd not in d["d2i"]:
                continue
            i = d["d2i"][bd]
            if i <= 0:
                continue
            s = i - 1
            if d["is_st"][s] or d["is_st"][i] or d["ldays"][s] <= 20:
                continue
            in20, in60 = int(c6 in s20), int(c6 in s60)
            # Variant A: 10cm big-turnover trend mid-cap
            if (not d["is_20"]) and d["amt"][s] >= 10.0 and d["stk"][s] == 0 and (-0.05 <= d["ret"][s] <= 0.05):
                tr = sim_trade_exits(d, i)
                if tr is not None:
                    tr.update({"in_w20": in20, "in_w60": in60, "in_all": 1, "t1_dma20": float(d["dma20"][s])})
                    rows_p03a.append(tr)
            # Variant B: 20cm 1-board or active follower
            if d["is_20"] and d["amt"][s] >= 3.0 and d["stk"][s] <= 1 and (-0.05 <= d["op_r"][i] <= 0.03):
                tr = sim_trade_exits(d, i)
                if tr is not None:
                    tr.update({
                        "in_w20": in20, "in_w60": in60, "in_all": 1,
                        "t1_stk": int(d["stk"][s]), "t1_zt20": int(d["zt20"][s]), "t1_dma20": float(d["dma20"][s]),
                    })
                    rows_p03b.append(tr)

    # P04: Same theme, same streak >= 2 on T-1; rival opens <= -3%, target opens >= +2% highest in pair & buyable
    best_p04: dict[tuple[str, str], dict[str, Any]] = {}
    for bd in cal_sfc:
        if bd < "2021-02-01" or bd > "2026-12-03":
            continue
        sd = prev_map.get(bd, "")
        groups = p04_by_sig.get(sd, [])
        if not groups:
            continue
        for th, stk_h, peers in groups:
            peer_opens: dict[str, tuple[int, float, bool]] = {}
            for c6 in peers:
                d = packed.get(c6)
                if d is None or bd not in d["d2i"]:
                    continue
                idx = d["d2i"][bd]
                if d["is_st"][idx] or d["op"][idx] <= 0:
                    continue
                peer_opens[c6] = (idx, float(d["op_r"][idx]), bool(d["is_yz"][idx]))
            if len(peer_opens) < 2:
                continue
            max_op = max(v[1] for v in peer_opens.values())
            for c6, (idx, op_r_c, is_yz_c) in peer_opens.items():
                others = [v[1] for p, v in peer_opens.items() if p != c6]
                if not others:
                    continue
                min_other = min(others)
                max_other = max(others)
                if min_other <= -0.03 and op_r_c >= 0.02 and (not is_yz_c) and (op_r_c > max_other + 1e-9):
                    d = packed[c6]
                    tr = sim_trade_exits(d, idx)
                    if tr is None:
                        continue
                    tr.update({
                        "theme": th, "t1_stk": int(stk_h),
                        "min_peer_op": float(min_other), "spread_op": float(op_r_c - min_other),
                    })
                    key = (bd, c6)
                    if key not in best_p04 or tr["spread_op"] > best_p04[key]["spread_op"]:
                        best_p04[key] = tr

    return {
        "p03a": pd.DataFrame(rows_p03a),
        "p03b": pd.DataFrame(rows_p03b),
        "p04": pd.DataFrame(list(best_p04.values())),
    }
