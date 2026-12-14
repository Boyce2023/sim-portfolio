#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_eval_d15.py — D15 evaluator across P1a/P1b/P2/P3/P4/E25_26/ALL_5Y, 1/2 slots, 80-200bps, and overlaps."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

S5_CAL_PQ = "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"
IDX_JSON = "sim-portfolio/scripts/s44_index_klines_cache.json"

WINDOWS_5P = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]


def load_cal_and_c300() -> tuple[list[str], dict[str, float]]:
    s5 = pd.read_parquet(S5_CAL_PQ, columns=["date", "hs300_ret"])
    cal = s5["date"].astype(str).tolist()
    c3 = dict(zip(cal, s5["hs300_ret"].fillna(0.0).to_numpy(float)))
    return cal, c3


def pick_nslot_fifo(df: pd.DataFrame, n_slots: int = 1, lock_same: bool = True) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    sub = df.sort_values(["buy_date", "buy_hhmm", "score", "code6"], ascending=[True, True, False, True], kind="mergesort")
    slots: list[tuple[str, int, str]] = []
    picked: list[dict[str, Any]] = []
    for r in sub.to_dict("records"):
        bd, bh, c6 = str(r["buy_date"])[:10], int(r["buy_hhmm"]), str(r["code6"]).zfill(6)
        slots = [(ed, eh, sc) for ed, eh, sc in slots if (ed > bd) or (ed == bd and eh >= bh)]
        if len(slots) >= n_slots:
            continue
        if lock_same and any(sc == c6 for _, _, sc in slots):
            continue
        picked.append(r)
        slots.append((str(r["exit_date"])[:10], int(r["exit_hhmm"]), c6))
    return pd.DataFrame(picked)


def _mtm_nav_mdd(p_df: pd.DataFrame, cal_w: list[str], n_slots: int, bps: float) -> tuple[float, float]:
    if not cal_w or p_df is None or p_df.empty:
        return 1.0, 0.0
    d2i = {d: i for i, d in enumerate(cal_w)}
    dr = np.zeros(len(cal_w), dtype=np.float64)
    w, f = 1.0 / float(n_slots), bps / 10000.0
    for row in p_df.itertuples(index=False):
        r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f) - 1.0
        segs = json.loads(row.mtm_pairs_json) if isinstance(row.mtm_pairs_json, str) else row.mtm_pairs_json
        if segs:
            prod_raw = float(np.prod([float(m) for _, m in segs]))
            scale = (1.0 + r_adj) / max(prod_raw, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    dr[i_d] += w * (float(m) * (scale if idx_s == len(segs) - 1 else 1.0) - 1.0)
        else:
            i_d = d2i.get(str(row.buy_date)[:10])
            if i_d is not None:
                dr[i_d] += w * r_adj
    eq = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(eq[-1]), float(np.min(eq / pk - 1.0) * 100.0)


def eval_window(df_cand: pd.DataFrame, cal_all: list[str], c3_ret: dict[str, float], lo: str, hi: str, n_slots: int = 1) -> dict[str, Any]:
    cal_w = [d for d in cal_all if lo <= d <= hi]
    c300_x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    sub = df_cand[(df_cand["buy_date"] >= lo) & (df_cand["buy_date"] <= hi)].copy() if df_cand is not None and not df_cand.empty else pd.DataFrame()
    if sub.empty:
        return {"pool_n": 0, "exec_n": 0, "wr%": 0.0, "dew80%": 0.0, "avg80%": 0.0, "med80%": 0.0, "plr": 0.0,
                "nav80": 1.0, "nav120": 1.0, "nav150": 1.0, "nav200": 1.0, "c300": round(c300_x, 4),
                "ex300_80": round(1.0 / max(c300_x, 1e-9), 4), "ex300_120": round(1.0 / max(c300_x, 1e-9), 4),
                "mdd80%": 0.0, "exTop1": 1.0, "exTop3": 1.0, "exTopStk": 1.0, "top1_stk": ""}
    dew = float(sub.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0)
    picked = pick_nslot_fifo(sub, n_slots=n_slots)
    r = picked["net_ret_080"].to_numpy(float) if not picked.empty else np.zeros(0)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
    n80, m80 = _mtm_nav_mdd(picked, cal_w, n_slots, 80.0)
    n120, _ = _mtm_nav_mdd(picked, cal_w, n_slots, 120.0)
    n150, _ = _mtm_nav_mdd(picked, cal_w, n_slots, 150.0)
    n200, _ = _mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
    if len(picked) > 1:
        idx_d = np.argsort(-r)
        st1, _ = _mtm_nav_mdd(picked.drop(picked.index[idx_d[0]]), cal_w, n_slots, 80.0)
        st3, _ = _mtm_nav_mdd(picked.drop(picked.index[idx_d[:min(3, len(picked))]]), cal_w, n_slots, 80.0)
        top_c6 = str(picked.groupby("code6")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s.to_numpy()))).idxmax())
        st_stk, _ = _mtm_nav_mdd(picked[picked["code6"] != top_c6], cal_w, n_slots, 80.0)
    else:
        st1 = st3 = st_stk = 1.0
        top_c6 = str(picked.iloc[0]["code6"]) if len(picked) else ""
    return {
        "pool_n": len(sub), "exec_n": len(r), "wr%": round(float((r > 0).mean() * 100.0), 1) if len(r) else 0.0,
        "dew80%": round(dew, 2), "avg80%": round(float(r.mean() * 100.0), 2) if len(r) else 0.0,
        "med80%": round(float(np.median(r) * 100.0), 2) if len(r) else 0.0, "plr": round(plr, 2),
        "nav80": round(n80, 4), "nav120": round(n120, 4), "nav150": round(n150, 4), "nav200": round(n200, 4),
        "c300": round(c300_x, 4), "ex300_80": round(n80 / max(c300_x, 1e-9), 4), "ex300_120": round(n120 / max(c300_x, 1e-9), 4),
        "mdd80%": round(m80, 2), "exTop1": round(st1, 4), "exTop3": round(st3, 4), "exTopStk": round(st_stk, 4), "top1_stk": top_c6,
    }
