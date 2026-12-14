#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_eval_v3.py — D15 evaluator, FIFO slot picker, 200x random order, and summary helpers."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def pick_nslot_fifo(
    df: pd.DataFrame,
    n_slots: int = 1,
    sort_cols: list[str] | None = None,
    asc: list[bool] | None = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    sc = sort_cols or ["buy_date", "buy_hhmm", "score", "code6"]
    ac = asc or [True, True, False, True]
    sub = df.sort_values(sc, ascending=ac, kind="mergesort")
    slots: list[tuple[str, int, str]] = []
    picked: list[dict[str, Any]] = []
    for r in sub.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        c6 = str(r["code6"]).zfill(6)
        slots = [(ed, eh, sc_c) for ed, eh, sc_c in slots if (ed > bd) or (ed == bd and eh >= bh)]
        if len(slots) >= n_slots or any(sc_c == c6 for _, _, sc_c in slots):
            continue
        picked.append(r)
        slots.append((str(r["exit_date"])[:10], int(r.get("exit_hhmm", 1500)), c6))
    return pd.DataFrame(picked)


def mtm_nav_mdd(p_df: pd.DataFrame, cal_w: list[str], n_slots: int, bps: float) -> tuple[float, float]:
    if not cal_w or p_df is None or p_df.empty:
        return 1.0, 0.0
    d2i = {d: i for i, d in enumerate(cal_w)}
    dr = np.zeros(len(cal_w), dtype=np.float64)
    w, f = 1.0 / float(n_slots), bps / 10000.0
    for row in p_df.itertuples(index=False):
        r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f) - 1.0
        segs = json.loads(row.mtm_pairs_json) if isinstance(row.mtm_pairs_json, str) else row.mtm_pairs_json
        if segs:
            pr = float(np.prod([float(m) for _, m in segs]))
            sc = (1.0 + r_adj) / max(pr, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    dr[i_d] += w * (float(m) * (sc if idx_s == len(segs) - 1 else 1.0) - 1.0)
        else:
            i_d = d2i.get(str(row.buy_date)[:10])
            if i_d is not None:
                dr[i_d] += w * r_adj
    eq = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(eq[-1]), float(np.min(eq / pk - 1.0) * 100.0)


def eval_window_d15(
    df_cand: pd.DataFrame,
    cal_all: list[str],
    c3_ret: dict[str, float],
    lo: str,
    hi: str,
    n_slots: int = 1,
    run_rand: bool = False,
    sort_cols: list[str] | None = None,
    asc: list[bool] | None = None,
) -> dict[str, Any]:
    cal_w = [d for d in cal_all if lo <= d <= hi]
    c300_x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    sub = df_cand[(df_cand["buy_date"] >= lo) & (df_cand["buy_date"] <= hi)].copy() if df_cand is not None and not df_cand.empty else pd.DataFrame()
    if sub.empty:
        return {
            "pool_n": 0, "exec_n": 0, "wr%": 0.0, "dew80%": 0.0, "avg80%": 0.0, "med80%": 0.0,
            "avg120%": 0.0, "med120%": 0.0, "plr": 0.0, "nav80": 1.0, "nav120": 1.0, "nav150": 1.0,
            "nav200": 1.0, "c300": round(c300_x, 4), "ex300_120": round(1.0 / max(c300_x, 1e-9), 4),
            "ex300_pp": round((1.0 - c300_x) * 100.0, 2), "mdd80%": 0.0, "mdd120%": 0.0,
            "exTop1_120": 1.0, "exTop3_120": 1.0, "exTop5_120": 1.0, "exTop3_150": 1.0,
            "exTopStk_120": 1.0, "pos_m": "0/0", "rand150_p10": 1.0, "rand150_win%": 0.0,
        }
    dew80 = float(sub.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0)
    picked = pick_nslot_fifo(sub, n_slots=n_slots, sort_cols=sort_cols, asc=asc)
    gr_a = picked["gross_ret"].to_numpy(float) if not picked.empty else np.zeros(0)
    r80 = (1.0 + gr_a) * 0.992 - 1.0
    r120 = (1.0 + gr_a) * 0.988 - 1.0
    w, l = r120[r120 > 0], r120[r120 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
    n80, m80 = mtm_nav_mdd(picked, cal_w, n_slots, 80.0)
    n120, m120 = mtm_nav_mdd(picked, cal_w, n_slots, 120.0)
    n150, _ = mtm_nav_mdd(picked, cal_w, n_slots, 150.0)
    n200, _ = mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
    st1 = st3 = st5 = st3_150 = st_stk = 1.0
    if len(picked) > 1:
        od = np.argsort(-r120)
        st1, _ = mtm_nav_mdd(picked.drop(picked.index[od[0]]), cal_w, n_slots, 120.0)
        st3, _ = mtm_nav_mdd(picked.drop(picked.index[od[:min(3, len(picked))]]), cal_w, n_slots, 120.0)
        st5, _ = mtm_nav_mdd(picked.drop(picked.index[od[:min(5, len(picked))]]), cal_w, n_slots, 120.0)
        st3_150, _ = mtm_nav_mdd(picked.drop(picked.index[od[:min(3, len(picked))]]), cal_w, n_slots, 150.0)
        by_s = picked.groupby("code6")["gross_ret"].apply(lambda s: float(np.prod(1.0 + (1.0 + s.to_numpy(float)) * 0.988 - 1.0)))
        st_stk, _ = mtm_nav_mdd(picked[picked["code6"] != str(by_s.idxmax())], cal_w, n_slots, 120.0)
    ym = picked["buy_date"].astype(str).str[:7]
    mr = picked.assign(ym=ym).groupby("ym")["gross_ret"].apply(lambda s: float(np.prod(1.0 + ((1.0 + s.to_numpy(float)) * 0.988 - 1.0) / n_slots) - 1.0)) if not picked.empty else pd.Series(dtype=float)
    pos_m = f"{int((mr > 0).sum())}/{len(mr)}"
    p10_150, w_150 = round(n150, 4), (100.0 if n150 > 1.0 else 0.0)
    if run_rand and len(sub) > 0:
        rng = np.random.default_rng(42)
        arr = []
        for _ in range(200):
            sub["_rnd"] = rng.random(len(sub))
            pk = pick_nslot_fifo(sub, n_slots=n_slots, sort_cols=["buy_date", "buy_hhmm", "_rnd", "code6"], asc=[True, True, True, True])
            arr.append(mtm_nav_mdd(pk, cal_w, n_slots, 150.0)[0])
        a = np.array(arr)
        p10_150, w_150 = round(float(np.percentile(a, 10)), 4), round(float((a > 1.0).mean() * 100.0), 1)
    return {
        "pool_n": int(len(sub)), "exec_n": int(len(picked)),
        "wr%": round(float((r120 > 0).mean() * 100.0), 1) if len(r120) else 0.0,
        "dew80%": round(dew80, 2),
        "avg80%": round(float(r80.mean() * 100.0), 2) if len(r80) else 0.0,
        "med80%": round(float(np.median(r80) * 100.0), 2) if len(r80) else 0.0,
        "avg120%": round(float(r120.mean() * 100.0), 2) if len(r120) else 0.0,
        "med120%": round(float(np.median(r120) * 100.0), 2) if len(r120) else 0.0,
        "plr": round(plr, 2), "nav80": round(n80, 4), "nav120": round(n120, 4),
        "nav150": round(n150, 4), "nav200": round(n200, 4),
        "c300": round(c300_x, 4), "ex300_120": round(n120 / max(c300_x, 1e-9), 4),
        "ex300_pp": round((n120 - c300_x) * 100.0, 2),
        "mdd80%": round(m80, 2), "mdd120%": round(m120, 2),
        "exTop1_120": round(st1, 4), "exTop3_120": round(st3, 4), "exTop5_120": round(st5, 4),
        "exTop3_150": round(st3_150, 4), "exTopStk_120": round(st_stk, 4),
        "pos_m": pos_m, "rand150_p10": p10_150, "rand150_win%": w_150,
    }
