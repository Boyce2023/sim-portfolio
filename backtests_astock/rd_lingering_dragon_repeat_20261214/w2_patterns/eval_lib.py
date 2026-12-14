#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""00_eval_lib.py — Shared D15 4-window + DEW + 1-slot FIFO + HS300 excess + exTop1/3 + MDD evaluator."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

WINDOWS = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1_21_24", "2021-11-01", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
]


def pick_1slot_fifo(df: pd.DataFrame, score_col: str = "_rank_score", asc: bool = False) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    sub = df.sort_values(["date", score_col, "t1_amt_yi", "code6"], ascending=[True, asc, False, True], kind="mergesort")
    picked = []
    cur_ed = ""
    for r in sub.to_dict("records"):
        bd = str(r["date"])[:10]
        ed = str(r["_exit_date"])[:10]
        if (not cur_ed) or (bd > cur_ed):
            picked.append(r)
            cur_ed = ed
    return pd.DataFrame(picked)


def _calc_mdd_from_trades(p1: pd.DataFrame, cal_dates: list[str], ret_col: str) -> float:
    if p1.empty or not cal_dates:
        return 0.0
    d2i = {d: i for i, d in enumerate(cal_dates)}
    dm = np.ones(len(cal_dates), dtype=np.float64)
    for ed_v, bd_v, rv in zip(p1["_exit_date"], p1["date"], p1[ret_col]):
        ed = str(ed_v)[:10]
        bd = str(bd_v)[:10]
        idx = d2i.get(ed, d2i.get(bd))
        if idx is not None:
            dm[idx] *= max(0.01, 1.0 + float(rv))
    eq = np.cumprod(dm)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(np.min(eq / pk - 1.0) * 100.0)


def eval_window(
    df: pd.DataFrame,
    cal_all: list[str],
    c3_ret: dict[str, float],
    d_start: str,
    d_end: str,
    gross_col: str = "g_t1c",
    exit_col: str = "ed_t1c",
    hs_col: str = "hs_t1c",
    score_col: str = "_rank_score",
) -> dict[str, Any]:
    cal_w = [d for d in cal_all if d_start <= d <= d_end]
    c300_x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    sub = df[(df["date"] >= d_start) & (df["date"] <= d_end)].copy()
    sub = sub[sub[gross_col].notna() & np.isfinite(sub[gross_col].astype(float))].copy()
    if sub.empty:
        return {"n": 0, "days": 0, "c300_x": round(c300_x, 4), "s1_nav80x": 1.0, "s1_nav120x": 1.0}

    sub["_exit_date"] = sub[exit_col].astype(str).str[:10]
    sub["r080"] = sub[gross_col].astype(float) - 0.0080
    sub["r120"] = sub[gross_col].astype(float) - 0.0120
    sub["r150"] = sub[gross_col].astype(float) - 0.0150

    r80 = sub["r080"].to_numpy(float)
    r120 = sub["r120"].to_numpy(float)
    w, l = r80[r80 > 0], r80[r80 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)

    # DEW (Daily Equal Weight)
    g_day = sub.groupby("date")[["r080", "r120"]].mean()
    dew80_avg = float(g_day["r080"].mean() * 100.0)
    dew80_nav = float(np.prod(1.0 + np.clip(g_day["r080"].to_numpy(), -0.95, 5.0)))
    dew120_nav = float(np.prod(1.0 + np.clip(g_day["r120"].to_numpy(), -0.95, 5.0)))
    hold_ex_pp = float((r80 - sub[hs_col].fillna(0.0).to_numpy(float)).mean() * 100.0) if hs_col in sub.columns else 0.0

    # 1-slot FIFO
    p1 = pick_1slot_fifo(sub, score_col=score_col)
    r1_80 = p1["r080"].to_numpy(float) if not p1.empty else np.zeros(0)
    r1_120 = p1["r120"].to_numpy(float) if not p1.empty else np.zeros(0)
    r1_150 = p1["r150"].to_numpy(float) if not p1.empty else np.zeros(0)
    w1, l1 = r1_80[r1_80 > 0], r1_80[r1_80 <= 0]
    plr1 = float(w1.mean() / abs(l1.mean())) if len(w1) and len(l1) and l1.mean() < 0 else (99.0 if len(w1) else 0.0)
    nav80 = float(np.prod(1.0 + np.clip(r1_80, -0.95, 5.0))) if len(r1_80) else 1.0
    nav120 = float(np.prod(1.0 + np.clip(r1_120, -0.95, 5.0))) if len(r1_120) else 1.0
    nav150 = float(np.prod(1.0 + np.clip(r1_150, -0.95, 5.0))) if len(r1_150) else 1.0

    sr1 = np.sort(r1_80)
    st1 = float(np.prod(1.0 + sr1[:-1])) if len(sr1) > 1 else 1.0
    st3 = float(np.prod(1.0 + sr1[:-3])) if len(sr1) > 3 else 1.0

    # Strip single top-contributing stock symbol in 1-slot
    top_stk, ex_stk_nav80 = "", nav80
    if not p1.empty:
        p1_log = p1.assign(_lp=np.log1p(np.clip(p1["r080"].to_numpy(float), -0.95, 5.0)))
        by_c = p1_log.groupby("code6")["_lp"].sum().sort_values(ascending=False)
        if not by_c.empty and by_c.iloc[0] > 0:
            top_stk = str(by_c.index[0])
            r_ex = p1.loc[p1["code6"] != top_stk, "r080"].to_numpy(float)
            ex_stk_nav80 = float(np.prod(1.0 + np.clip(r_ex, -0.95, 5.0))) if len(r_ex) else 1.0

    mdd80 = _calc_mdd_from_trades(p1, cal_w, "r080")
    s1_hold_ex_pp = float((r1_80 - p1[hs_col].fillna(0.0).to_numpy(float)).mean() * 100.0) if (not p1.empty and hs_col in p1.columns) else 0.0

    return {
        "n": int(len(sub)), "days": int(len(g_day)),
        "wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2),
        "med80%": round(float(np.median(r80) * 100.0), 2),
        "plr80": round(plr, 2),
        "dew_avg80%": round(dew80_avg, 2),
        "dew_nav80x": round(dew80_nav, 3),
        "dew_nav120x": round(dew120_nav, 3),
        "hold_ex300_pp": round(hold_ex_pp, 2),
        "s1_n": int(len(r1_80)),
        "s1_wr%": round(float((r1_80 > 0).mean() * 100.0), 1) if len(r1_80) else 0.0,
        "s1_avg80%": round(float(r1_80.mean() * 100.0), 2) if len(r1_80) else 0.0,
        "s1_med80%": round(float(np.median(r1_80) * 100.0), 2) if len(r1_80) else 0.0,
        "s1_plr": round(plr1, 2) if len(r1_80) else 0.0,
        "s1_nav80x": round(nav80, 3),
        "s1_nav120x": round(nav120, 3),
        "s1_nav150x": round(nav150, 3),
        "s1_st1_nav80x": round(st1, 3),
        "s1_st3_nav80x": round(st3, 3),
        "s1_top_stock": top_stk,
        "s1_ex_top_stock_nav80x": round(ex_stk_nav80, 3),
        "s1_mdd80%": round(mdd80, 2),
        "s1_hold_ex300_pp": round(s1_hold_ex_pp, 2),
        "c300_x": round(c300_x, 4),
        "s1_geo_ex300_x": round(nav80 / max(c300_x, 1e-9), 3),
        "s1_ex300_pp": round((nav80 - c300_x) * 100.0, 1),
    }


def eval_all_windows(
    df: pd.DataFrame,
    cal_all: list[str],
    c3_ret: dict[str, float],
    gross_col: str = "g_t1c",
    exit_col: str = "ed_t1c",
    hs_col: str = "hs_t1c",
    score_col: str = "_rank_score",
    windows: list[tuple[str, str, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    ws = windows or WINDOWS
    return {
        wname: eval_window(df, cal_all, c3_ret, ds, de, gross_col, exit_col, hs_col, score_col)
        for wname, ds, de in ws
    }
