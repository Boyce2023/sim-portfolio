#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w1_eval.py — Strict-PIT daily simulator (limit-down/halt deferral) & D15 5-regime evaluator."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

W1_DIR = Path(__file__).resolve().parent
if str(W1_DIR) not in sys.path:
    sys.path.insert(0, str(W1_DIR))
import _w1_common as w1c  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402


def _defer_open(stk: dict[str, Any], k_start: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    kd = min(k_start, n - 1)
    while kd < n - 1:
        halt = (stk["open"][kd] <= 0) or (stk["close"][kd] <= 0)
        locked_dt = stk["open_at_dt"][kd] and (stk["high"][kd] <= stk["open"][kd] + 1e-4)
        if (not halt) and (not locked_dt):
            return kd, float(stk["open"][kd]), 925, ("DT_Defer_Open" if kd > k_start else "Open")
        kd += 1
    return kd, float(stk["close"][kd]), 1500, "Defer_Last"


def _defer_close(stk: dict[str, Any], k_start: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    k = min(k_start, n - 1)
    halt = (stk["open"][k] <= 0) or (stk["close"][k] <= 0)
    if (not stk["close_at_dt"][k]) and (not halt):
        return k, float(stk["close"][k]), 1500, "Close"
    if k >= n - 1:
        return k, float(stk["close"][k]), 1500, "Close_Last"
    return _defer_open(stk, k + 1)


def sim_trade_daily_w1(
    stk: dict[str, Any], buy_date: str, buy_px: float, exit_mode: str, fee_rt: float = 0.0080,
) -> dict[str, Any]:
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n or buy_px <= 0.0 or not np.isfinite(buy_px):
        return {"ok": False}
    qf0 = float(stk["qfs"][b0]) if float(stk["qfs"][b0]) > 0 else 1.0
    buy_adj = buy_px / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"ok": False}

    if exit_mode == "E1_ZT":
        if stk["is_zt"][b0]:
            k = b0 + 1
            while k < n - 1 and (k - b0) < 8 and stk["is_zt"][k] and (not stk["close_at_dt"][k]):
                k += 1
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        else:
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, b0 + 1)
    elif exit_mode == "E1b_ZT_T1O":
        if stk["is_zt"][b0]:
            k = b0 + 1
            while k < n - 1 and (k - b0) < 8 and stk["is_zt"][k] and (not stk["close_at_dt"][k]):
                k += 1
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        else:
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, b0 + 1)
    elif exit_mode == "T1C":
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, b0 + 1)
    elif exit_mode == "T2C":
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + 2, n - 1))
    elif exit_mode == "T3C":
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + 3, n - 1))
    else:
        raise ValueError(exit_mode)

    qfe = float(stk["qfs"][ex_k]) if float(stk["qfs"][ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    nr80 = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = c26.build_daily_mtm_segs(stk["dates"], stk["adj_c"], b0, ex_k, buy_adj, ex_adj, fee_rt)
    return {
        "ok": True, "buy_px": float(buy_px), "sell_px": float(ex_px),
        "exit_date": stk["dates"][ex_k], "exit_hhmm": int(ex_hh), "exit_reason": rsn,
        "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs),
    }


def eval_window_w1(
    df_trades: pd.DataFrame, cal: list[str], hs_ret: dict[str, float],
    lo: str, hi: str, n_slots: int = 1, run_rand: bool = False,
    sort_cols: list[str] | None = None, asc: list[bool] | None = None,
) -> dict[str, Any]:
    cal_w = [d for d in cal if lo <= d <= hi]
    c300_x = float(np.prod([1.0 + hs_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    sub = df_trades[(df_trades["buy_date"] >= lo) & (df_trades["buy_date"] <= hi)].copy()
    if sub.empty:
        return {
            "n_slots": n_slots, "pool_n": 0, "exec_n": 0, "wr%": 0.0, "dew80%": 0.0,
            "avg80%": 0.0, "avg120%": 0.0, "plr": 0.0,
            "nav_80x": 1.0, "nav_120x": 1.0, "nav_150x": 1.0, "nav_200x": 1.0,
            "c300_x": round(c300_x, 4), "ex300_120x": round(1.0 / max(c300_x, 1e-9), 4),
            "mdd_80%": 0.0, "mdd_120%": 0.0,
            "exTop1_120x": 1.0, "exTop3_120x": 1.0, "exTop5_120x": 1.0, "exTopStk_120x": 1.0,
            "top_stock": "", "pos_months": "0/0",
            "rand200_120_p10": 1.0, "rand200_120_p50": 1.0, "rand200_120_win%": 0.0,
        }

    sub["gross_ret"] = sub["gross_ret"].astype(float)
    sub["net_ret_080"] = (1.0 + sub["gross_ret"]) * (1.0 - 0.0080) - 1.0
    sub["net_ret_120"] = (1.0 + sub["gross_ret"]) * (1.0 - 0.0120) - 1.0
    dew80 = float(sub.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0)

    picked = w3s.pick_nslot_fifo(
        sub, n_slots=n_slots, lock_same_stock=True,
        sort_cols=sort_cols or ["buy_date", "buy_hhmm", "score", "code6"],
        asc=asc or [True, True, False, True],
    )
    r80 = picked["net_ret_080"].to_numpy(float) if not picked.empty else np.zeros(0)
    r120 = picked["net_ret_120"].to_numpy(float) if not picked.empty else np.zeros(0)
    w, l = r120[r120 > 0], r120[r120 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)

    n80, m80, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 80.0)
    n120, m120, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 120.0)
    n150, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 150.0)
    n200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)

    if len(picked) > 1:
        idx_desc = np.argsort(-r120)
        st1, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[0]]), cal_w, n_slots, 120.0)
        st3, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[:min(3, len(picked))]]), cal_w, n_slots, 120.0)
        st5, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[:min(5, len(picked))]]), cal_w, n_slots, 120.0)
        by_stk = picked.groupby("code6")["net_ret_120"].apply(lambda s: float(np.prod(1.0 + s.to_numpy(float))))
        top_c6 = str(by_stk.idxmax())
        st_stk, _, _ = w3s._daily_mtm_nav_mdd(picked[picked["code6"] != top_c6], cal_w, n_slots, 120.0)
    else:
        st1 = st3 = st5 = st_stk = 1.0
        top_c6 = str(picked.iloc[0]["code6"]) if len(picked) else ""

    if not picked.empty:
        picked["ym"] = picked["buy_date"].astype(str).str[:7]
        mr = picked.groupby("ym")["net_ret_120"].apply(lambda s: float(np.prod(1.0 + s / n_slots) - 1.0))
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
        "wr%": round(float((r120 > 0).mean() * 100.0), 1) if len(r120) else 0.0,
        "dew80%": round(dew80, 2),
        "avg80%": round(float(r80.mean() * 100.0), 2) if len(r80) else 0.0,
        "avg120%": round(float(r120.mean() * 100.0), 2) if len(r120) else 0.0,
        "plr": round(plr, 2),
        "nav_80x": round(n80, 4), "nav_120x": round(n120, 4),
        "nav_150x": round(n150, 4), "nav_200x": round(n200, 4),
        "c300_x": round(c300_x, 4), "ex300_120x": round(n120 / max(c300_x, 1e-9), 4),
        "mdd_80%": round(m80, 2), "mdd_120%": round(m120, 2),
        "exTop1_120x": round(st1, 4), "exTop3_120x": round(st3, 4),
        "exTop5_120x": round(st5, 4), "exTopStk_120x": round(st_stk, 4),
        "top_stock": top_c6, "pos_months": pos_m,
        "rand200_120_p10": r_p10, "rand200_120_p50": r_p50, "rand200_120_win%": r_win,
    }


def overlap_stats(df_trades: pd.DataFrame, ov_sets: dict[str, set[tuple[str, str]]]) -> dict[str, float]:
    if df_trades.empty:
        return {f"ov_{k}%": 0.0 for k in ov_sets}
    pairs = list(zip(df_trades["buy_date"].astype(str).str[:10], df_trades["code6"].astype(str).str.zfill(6)))
    n = len(pairs)
    return {f"ov_{k}%": round(sum(1 for p in pairs if p in s) / n * 100.0, 1) for k, s in ov_sets.items()}
