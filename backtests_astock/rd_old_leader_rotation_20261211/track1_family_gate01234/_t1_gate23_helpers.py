#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_gate23_helpers.py — Shared marginal drop/add stats, 120bps MTM, Gate 2+3 judge, and Gate 4 ortho."""
from __future__ import annotations

import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd


def calc_120bps_from_10cm_ev(ev: dict[str, Any], cal: list[str]) -> dict[str, float]:
    """Compute exact 120bps compound NAVs across 21-24, 25, 26_OOS, 5Y from 10cm _picked & _dr80."""
    dr80 = ev["_dr80"]
    tdf = ev["_picked"]
    cal_arr = np.array(cal, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal)}
    m120 = 1.0 + dr80.copy()
    scale = 0.988 / 0.992
    if tdf is not None and not tdf.empty:
        for pairs in tdf["mtm_pairs_030"]:
            vp = [d2i[str(ds)[:10]] for ds, _ in pairs if str(ds)[:10] in d2i]
            if vp:
                m120[vp[-1]] *= scale
    out = {}
    for ep, lo, hi in [
        ("21_24_nav120", "2021-11-16", "2024-12-31"),
        ("25_nav120", "2025-01-01", "2025-12-31"),
        ("26_nav120", "2026-01-01", "2026-12-03"),
        ("5Y_nav120", "2021-11-16", "2026-12-03"),
    ]:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        out[ep] = round(float(np.prod(m120[m])) if m.any() else 1.0, 4)
    return out


def calc_marginal_trade_stats(
    base_tdf: pd.DataFrame | None,
    var_tdf: pd.DataFrame | None,
    dt_col: str = "dt",
    c6_col: str = "c6",
    ret_col: str = "net_ret_080",
) -> dict[str, Any]:
    """Compute exact drop_n & add_n marginal trade stats across 21-24, 25, 26_OOS, and all."""
    bmap: dict[tuple[str, str], float] = {}
    if base_tdf is not None and not base_tdf.empty:
        for r in base_tdf[[dt_col, c6_col, ret_col]].itertuples(index=False):
            bmap[(str(r[0])[:10], str(r[1]).zfill(6))] = float(r[2])
    vmap: dict[tuple[str, str], float] = {}
    if var_tdf is not None and not var_tdf.empty:
        for r in var_tdf[[dt_col, c6_col, ret_col]].itertuples(index=False):
            vmap[(str(r[0])[:10], str(r[1]).zfill(6))] = float(r[2])

    drops = [(k[0], bmap[k]) for k in (set(bmap) - set(vmap))]
    adds = [(k[0], vmap[k]) for k in (set(vmap) - set(bmap))]

    def _agg(lst: list[tuple[str, float]], pfx: str) -> dict[str, Any]:
        res: dict[str, Any] = {}
        epochs = [
            ("", lambda d: True),
            ("21_24_", lambda d: d <= "2024-12-31"),
            ("25_", lambda d: "2025-01-01" <= d <= "2025-12-31"),
            ("26_", lambda d: d >= "2026-01-01"),
        ]
        for ep, fn in epochs:
            arr = np.array([v for d, v in lst if fn(d)], dtype=float)
            res[f"{pfx}_{ep}n"] = int(len(arr))
            res[f"{pfx}_{ep}avg%"] = round(float(np.mean(arr) * 100.0), 2) if len(arr) else np.nan
            res[f"{pfx}_{ep}wr%"] = round(float(np.mean(arr > 0) * 100.0), 1) if len(arr) else np.nan
        return res

    out = {}
    out.update(_agg(drops, "drop"))
    out.update(_agg(adds, "add"))
    return out


def judge_ladder_gate23(
    df_strat: pd.DataFrame,
    c21: str, c25: str, c26: str, c5y: str, cmdd: str,
    cdrop: str = "drop_n", cadd: str = "add_n",
) -> dict[str, Any]:
    """Automatic Gate 2+3 judge matching SOP: 3-era non-degradation + plateau>=2 + anti-bidirectional/foldback."""
    base = df_strat.iloc[0]
    b21, b25, b26, b5y, bmdd = float(base[c21]), float(base[c25]), float(base[c26]), float(base[c5y]), float(base[cmdd])
    pass_rows, pos_wins, rev_wins = [], [], []
    step_oos: dict[str, list[tuple[str, float, bool]]] = {"POS": [], "REV": []}

    for rd in df_strat.iloc[1:].to_dict("records"):
        vname = str(rd.get("variant") or rd.get("scheme") or "")
        side = "REV" if vname.startswith("REV_") else ("POS" if vname.startswith("POS_") else "ALT")
        v21, v25, v26, v5y, vmdd = float(rd[c21]), float(rd[c25]), float(rd[c26]), float(rd[c5y]), float(rd[cmdd])
        n_chg = int(rd.get(cdrop, 0) or 0) + int(rd.get(cadd, 0) or 0)
        era3_ok = (v21 >= b21 * 0.98) and (v25 >= b25 * 0.98) and (v26 >= b26 * 0.98)
        gain_ok = (v5y >= b5y * 1.08) or ((abs(vmdd) <= abs(bmdd) - 1.5) and (v5y >= b5y * 0.98))
        active_ok = (n_chg >= 5) or (v26 > b26 * 1.02)
        ok = era3_ok and gain_ok and active_ok
        if side in step_oos:
            step_oos[side].append((vname, v26, ok))
        if ok:
            pass_rows.append(vname)
            (pos_wins if side == "POS" else rev_wins).append(vname)

    flags: list[str] = []
    if pos_wins and rev_wins:
        flags.append("双向同涨疑似单槽运气噪音(POS与REV均触发提升)")
    for side, seq in step_oos.items():
        if any(x[2] for x in seq):
            first_pass_i = next(i for i, x in enumerate(seq) if x[2])
            if any(seq[j][1] < b26 * 0.97 for j in range(first_pass_i)):
                flags.append(f"{side}阶梯存在折返(轻档2026 OOS下跌>3%而重档反弹)")
            if sum(1 for x in seq if x[2]) < 2:
                flags.append(f"{side}高原宽度不足2档(孤点风险)")
    passed = (len(pass_rows) >= 2) and (len(flags) == 0)
    return {
        "pass": passed,
        "passing_variants": pass_rows,
        "flags": flags,
        "base": {"21_24": round(b21, 3), "25": round(b25, 3), "26_oos": round(b26, 3), "5Y": round(b5y, 3), "mdd": round(bmdd, 2)},
    }
