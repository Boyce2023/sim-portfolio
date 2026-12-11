#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_cb_metrics.py — Full D15 split metrics, stripTop1, crowding strip & paired exit deltas."""
from __future__ import annotations

import math
import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SPLITS = [
    ("IS_21_23", "2021-01-04", "2023-12-31"),
    ("VAL_24_25", "2024-01-01", "2025-12-31"),
    ("OOS_26", "2026-01-01", "2026-12-03"),
    ("M2_21_24", "2021-01-04", "2024-12-31"),
    ("Y25", "2025-01-01", "2025-12-31"),
    ("ALL_5Y", "2021-01-04", "2026-12-03"),
]


def _slot_select(df: pd.DataFrame, rank_col: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    srt = df.sort_values(["buy_date", rank_col, "code6"], ascending=[True, False, True], kind="mergesort")
    taken, cur_ed, cur_eh = [], "", 0
    for r in srt.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and 925 > cur_eh):
            taken.append(r)
            cur_ed, cur_eh = str(r.exit_date)[:10], int(r.exit_hhmm)
    return pd.DataFrame(taken)


def _nav_mdd_c300(tdf: pd.DataFrame, cal: list[str], c300: dict[str, float], prev_m: dict[str, str], lo: str, hi: str) -> dict[str, Any]:
    cs = [d for d in cal if lo <= d <= hi]
    if not cs:
        return {"nav": 1.0, "mdd": 0.0, "c300": 1.0, "ex300": 1.0}
    d2i = {d: i for i, d in enumerate(cs)}
    dm = np.ones(len(cs), dtype=np.float64)
    if not tdf.empty:
        for mtm in tdf["mtm"]:
            for ds, m in mtm:
                i = d2i.get(str(ds)[:10])
                if i is not None:
                    dm[i] *= float(m)
    eq = np.cumprod(dm)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    nav = float(eq[-1])
    p0 = prev_m.get(cs[0], cs[0])
    c3 = (c300[cs[-1]] / c300[p0]) if (p0 in c300 and cs[-1] in c300 and c300[p0] > 0) else 1.0
    return {"nav": nav, "mdd": mdd, "c300": c3, "ex300": nav / max(c3, 1e-9)}


def eval_d15_split(df: pd.DataFrame, cal: list[str], c300: dict[str, float], prev_m: dict[str, str], lo: str, hi: str, rank_col: str, ret_col: str = "net_ret") -> dict[str, Any]:
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    if sub.empty:
        return {"n_raw": 0, "days": 0, "dew%": 0.0, "n_slot": 0, "nav_x": 1.0, "mdd%": 0.0, "c300_x": 1.0, "ex300_x": 1.0, "net_ex_pp": 0.0}
    sub["net_ret_use"] = sub[ret_col].astype(float)
    g_day = sub.groupby("buy_date")["net_ret_use"].mean() * 100.0
    day_cnt = sub.groupby("buy_date")["code6"].count()
    top5_cr_dts = set(day_cnt.nlargest(min(5, len(day_cnt))).index) if len(day_cnt) > 5 else set()
    sub_ncr = sub[~sub["buy_date"].isin(top5_cr_dts)] if top5_cr_dts else sub
    dew_ncr = float((sub_ncr.groupby("buy_date")["net_ret_use"].mean() * 100.0).mean()) if not sub_ncr.empty else 0.0
    tdf = _slot_select(sub, rank_col)
    rs = tdf["net_ret_use"].to_numpy(float) if not tdf.empty else np.zeros(0)
    w, l = rs[rs > 0], rs[rs <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.0 if len(w) else 0.0)
    st = _nav_mdd_c300(tdf, cal, c300, prev_m, lo, hi)
    top1_r = float(np.max(rs)) if len(rs) else 0.0
    st1 = st["nav"] / (1.0 + max(0.0, top1_r))
    tdf_ncr = _slot_select(sub_ncr, rank_col)
    st_ncr = _nav_mdd_c300(tdf_ncr, cal, c300, prev_m, lo, hi)
    return {
        "n_raw": int(len(sub)), "days": int(len(g_day)), "dew%": round(float(g_day.mean()), 3),
        "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1), "cr5_dew%": round(dew_ncr, 3),
        "n_slot": int(len(tdf)), "slot_wr%": round(float((rs > 0).mean() * 100.0), 1) if len(rs) else 0.0,
        "slot_avg%": round(float(rs.mean() * 100.0), 2) if len(rs) else 0.0,
        "plr": round(plr, 2), "bl7%": round(float((rs < -0.07).mean() * 100.0), 1) if len(rs) else 0.0,
        "nav_x": round(st["nav"], 3), "mdd%": round(st["mdd"], 2),
        "c300_x": round(st["c300"], 4), "ex300_x": round(st["ex300"], 3),
        "net_ex_pp": round((st["nav"] - st["c300"]) * 100.0, 1),
        "stripTop1_x": round(st1, 3), "cr5_nav_x": round(st_ncr["nav"], 3),
    }


def eval_all_splits(df: pd.DataFrame, cal: list[str], c300: dict[str, float], prev_m: dict[str, str], rank_col: str) -> dict[str, dict[str, Any]]:
    return {sp: eval_d15_split(df, cal, c300, prev_m, lo, hi, rank_col) for sp, lo, hi in SPLITS}


def paired_exit_delta(r_a: np.ndarray, r_b: np.ndarray) -> dict[str, Any]:
    d = np.asarray(r_b, float) - np.asarray(r_a, float)
    n = len(d)
    if n == 0:
        return {"n": 0, "mean_bps": 0.0, "t_stat": 0.0}
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    t = float(np.mean(d) / (sd / math.sqrt(n))) if sd > 1e-12 else 0.0
    return {
        "n": int(n), "mean_bps": round(float(np.mean(d) * 10000.0), 1),
        "med_bps": round(float(np.median(d) * 10000.0), 1),
        "imp%": round(float((d > 1e-6).mean() * 100.0), 1),
        "hurt%": round(float((d < -1e-6).mean() * 100.0), 1), "t_stat": round(t, 2),
    }
