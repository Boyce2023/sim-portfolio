#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2c_eval.py — D15 5-regime evaluator, 200x random sort, strip top 1/3/5/stock & exact overlaps for Track 2C."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))
import _w2c_common as w2c  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402


def eval_window_2c(
    df_trades: pd.DataFrame, cal: list[str], c3_ret: dict[str, float],
    lo: str, hi: str, n_slots: int = 1, run_rand: bool = False,
    sort_cols: list[str] | None = None, asc: list[bool] | None = None,
) -> dict[str, Any]:
    cal_w = [d for d in cal if lo <= d <= hi]
    c300_x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    sub = df_trades[(df_trades["buy_date"] >= lo) & (df_trades["buy_date"] <= hi)].copy()
    if sub.empty:
        return {
            "window": f"{lo}..{hi}", "n_slots": n_slots, "pool_n": 0, "exec_n": 0,
            "wr%": 0.0, "dew80%": 0.0, "avg80%": 0.0, "med80%": 0.0, "plr": 0.0,
            "nav_80x": 1.0, "nav_120x": 1.0, "nav_150x": 1.0, "nav_200x": 1.0,
            "c300_x": round(c300_x, 4), "ex300_120x": round(1.0 / max(c300_x, 1e-9), 4),
            "mdd_80%": 0.0, "mdd_120%": 0.0,
            "exTop1_80x": 1.0, "exTop3_80x": 1.0, "exTop5_80x": 1.0, "exTopStk_80x": 1.0,
            "top_stock": "", "pos_months": "0/0", "rand200_120_p10": 1.0, "rand200_120_p50": 1.0, "rand200_win%": 0.0,
        }

    sub["net_ret_080"] = sub["net_ret_080"].astype(float)
    dew80 = float(sub.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0)
    picked = w3s.pick_nslot_fifo(
        sub, n_slots=n_slots, lock_same_stock=True,
        sort_cols=sort_cols or ["buy_date", "buy_hhmm", "code6"],
        asc=asc or [True, True, True],
    )
    r = picked["net_ret_080"].to_numpy(float) if not picked.empty else np.zeros(0)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)

    n80, m80, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 80.0)
    n120, m120, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 120.0)
    n150, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 150.0)
    n200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)

    if len(picked) > 1:
        idx_desc = np.argsort(-r)
        st1, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[0]]), cal_w, n_slots, 80.0)
        st3, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[:min(3, len(picked))]]), cal_w, n_slots, 80.0)
        st5, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[:min(5, len(picked))]]), cal_w, n_slots, 80.0)
        by_stk = picked.groupby("code6")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s.to_numpy(float))))
        top_c6 = str(by_stk.idxmax())
        st_stk, _, _ = w3s._daily_mtm_nav_mdd(picked[picked["code6"] != top_c6], cal_w, n_slots, 80.0)
    else:
        st1 = st3 = st5 = st_stk = 1.0
        top_c6 = str(picked.iloc[0]["code6"]) if len(picked) else ""

    if not picked.empty:
        picked["ym"] = picked["buy_date"].astype(str).str[:7]
        mr = picked.groupby("ym")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s / n_slots) - 1.0))
        pos_m = f"{int((mr > 0).sum())}/{len(mr)}"
    else:
        pos_m = "0/0"

    r_p10, r_p50, r_win = round(n120, 4), round(n120, 4), (100.0 if n120 > 1.0 else 0.0)
    if run_rand and len(sub) > 0:
        rng = np.random.default_rng(42)
        arr = []
        for _ in range(200):
            sub["_rnd"] = rng.random(len(sub))
            pk = w3s.pick_nslot_fifo(sub, n_slots=n_slots, lock_same_stock=True, sort_cols=["buy_date", "buy_hhmm", "_rnd", "code6"], asc=[True, True, True, True])
            nv, _, _ = w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 120.0)
            arr.append(nv)
        a = np.array(arr)
        r_p10 = round(float(np.percentile(a, 10)), 4)
        r_p50 = round(float(np.percentile(a, 50)), 4)
        r_win = round(float((a > 1.0).mean() * 100.0), 1)

    return {
        "n_slots": n_slots, "pool_n": int(len(sub)), "exec_n": int(len(picked)),
        "wr%": round(float((r > 0).mean() * 100.0), 1) if len(r) else 0.0,
        "dew80%": round(dew80, 2),
        "avg80%": round(float(r.mean() * 100.0), 2) if len(r) else 0.0,
        "med80%": round(float(np.median(r) * 100.0), 2) if len(r) else 0.0,
        "plr": round(plr, 2),
        "nav_80x": round(n80, 4), "nav_120x": round(n120, 4),
        "nav_150x": round(n150, 4), "nav_200x": round(n200, 4),
        "c300_x": round(c300_x, 4), "ex300_120x": round(n120 / max(c300_x, 1e-9), 4),
        "mdd_80%": round(m80, 2), "mdd_120%": round(m120, 2),
        "exTop1_80x": round(st1, 4), "exTop3_80x": round(st3, 4),
        "exTop5_80x": round(st5, 4), "exTopStk_80x": round(st_stk, 4),
        "top_stock": top_c6, "pos_months": pos_m,
        "rand200_120_p10": r_p10, "rand200_120_p50": r_p50, "rand200_win%": r_win,
    }
