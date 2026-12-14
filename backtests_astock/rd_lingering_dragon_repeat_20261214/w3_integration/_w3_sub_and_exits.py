#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_sub_and_exits.py — Track 2 (1/2-slot subaccount, overlap, D15/150bps) & Track 3 exit helpers."""
from __future__ import annotations

import json, math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def scale_ret_bps(r80: np.ndarray, target_bps: float) -> np.ndarray:
    """Rescale 80bps net returns to 120bps or 150bps exact round-trip friction."""
    f = target_bps / 10000.0
    return (1.0 + r80) / (1.0 - 0.0080) * (1.0 - f) - 1.0


def pick_nslot_fifo(
    df: pd.DataFrame, n_slots: int = 1, lock_same_stock: bool = True,
    sort_cols: list[str] | None = None, asc: list[bool] | None = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
    sc = sort_cols or ["buy_date", "buy_hhmm", "score", "code6"]
    ac = asc or [True, True, False, True]
    sub = df.sort_values(sc, ascending=ac, kind="mergesort")
    # active slots: list of (exit_date, exit_hhmm, code6)
    slots: list[tuple[str, int, str]] = []
    picked: list[dict[str, Any]] = []
    for r in sub.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        c6 = str(r["code6"]).zfill(6)
        # Release finished slots (note: if exiting at 0925 on bd, cannot reuse at 0925)
        still_busy = [
            (ed, eh, sc6) for ed, eh, sc6 in slots
            if (ed > bd) or (ed == bd and eh >= bh)
        ]
        slots = still_busy
        if len(slots) >= n_slots:
            continue
        if lock_same_stock and any(sc6 == c6 for _, _, sc6 in slots):
            continue
        picked.append(r)
        slots.append((str(r["exit_date"])[:10], int(r.get("exit_hhmm", 1500)), c6))
    return pd.DataFrame(picked)


def _daily_mtm_nav_mdd(
    p_df: pd.DataFrame, cal_w: list[str], n_slots: int, fee_bps: float = 80.0,
) -> tuple[float, float, np.ndarray]:
    T = len(cal_w)
    if T == 0:
        return 1.0, 0.0, np.zeros(0)
    d2i = {d: i for i, d in enumerate(cal_w)}
    dr = np.zeros(T, dtype=np.float64)
    if p_df is None or p_df.empty:
        return 1.0, 0.0, dr
    w = 1.0 / float(n_slots)
    f_target = fee_bps / 10000.0
    for row in p_df.itertuples(index=False):
        r80 = float(getattr(row, "net_ret_080", getattr(row, "net_ret", 0.0)))
        r_adj = (1.0 + r80) / 0.992 * (1.0 - f_target) - 1.0
        mtm_raw = getattr(row, "mtm_pairs_json", None)
        if mtm_raw:
            segs = json.loads(mtm_raw) if isinstance(mtm_raw, str) else mtm_raw
            if segs:
                prod_raw = float(np.prod([float(m) for _, m in segs]))
                scale = (1.0 + r_adj) / max(prod_raw, 1e-12)
                for idx_s, (ds, m) in enumerate(segs):
                    i_d = d2i.get(str(ds)[:10])
                    if i_d is not None:
                        m_use = float(m) * (scale if idx_s == len(segs) - 1 else 1.0)
                        dr[i_d] += w * (m_use - 1.0)
                continue
        i_d = d2i.get(str(row.buy_date)[:10])
        if i_d is not None:
            dr[i_d] += w * r_adj
    eq = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    return float(eq[-1]), mdd, dr


def compute_sub_window_metrics(
    df_cand: pd.DataFrame, cal_all: list[str], c3_ret: dict[str, float],
    lo: str, hi: str, n_slots: int = 1, lock_same_stock: bool = True,
) -> dict[str, Any]:
    cal_w = [d for d in cal_all if lo <= d <= hi]
    c300_x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    if df_cand is None or df_cand.empty:
        return {
            "lo": lo, "hi": hi, "n_slots": n_slots, "pool_n": 0, "exec_n": 0,
            "wr%": 0.0, "dew_avg80%": 0.0, "avg80%": 0.0, "med80%": 0.0, "plr": 0.0,
            "nav_80x": 1.0, "nav_120x": 1.0, "nav_150x": 1.0,
            "c300_x": round(c300_x, 4), "ex300_80x": round(1.0 / max(c300_x, 1e-9), 4),
            "ex300_120x": round(1.0 / max(c300_x, 1e-9), 4),
            "mdd_80%": 0.0, "mdd_120%": 0.0,
            "exTop1_80x": 1.0, "exTop3_80x": 1.0, "exTop1_stock_80x": 1.0, "top1_stock": "",
        }
    sub = df_cand[(df_cand["buy_date"] >= lo) & (df_cand["buy_date"] <= hi)].copy()
    if sub.empty:
        return compute_sub_window_metrics(sub.iloc[0:0], cal_all, c3_ret, lo, hi, n_slots, lock_same_stock)

    ret_col = "net_ret_080" if "net_ret_080" in sub.columns else "net_ret"
    if "gross_ret" in sub.columns:
        sub = sub[sub["gross_ret"].notna() & np.isfinite(sub["gross_ret"].astype(float))].copy()
        sub["net_ret_080"] = (1.0 + sub["gross_ret"].astype(float)) * 0.992 - 1.0
    else:
        sub = sub[sub[ret_col].notna() & np.isfinite(sub[ret_col].astype(float))].copy()
        sub["net_ret_080"] = sub[ret_col].astype(float)
    r_pool = sub["net_ret_080"].to_numpy(float)
    dew_avg = float(sub.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0) if len(sub) else 0.0

    picked = pick_nslot_fifo(sub, n_slots=n_slots, lock_same_stock=lock_same_stock)
    r = picked["net_ret_080"].to_numpy(float) if not picked.empty else np.zeros(0)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)

    nav80, mdd80, _ = _daily_mtm_nav_mdd(picked, cal_w, n_slots, 80.0)
    nav120, mdd120, _ = _daily_mtm_nav_mdd(picked, cal_w, n_slots, 120.0)
    nav150, _, _ = _daily_mtm_nav_mdd(picked, cal_w, n_slots, 150.0)

    # Strip Top 1 & Top 3 single trades, and strip Top 1 contributing stock
    if len(picked) > 1:
        idx_desc = np.argsort(-r)
        st1, _, _ = _daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[0]]), cal_w, n_slots, 80.0)
        st3, _, _ = _daily_mtm_nav_mdd(picked.drop(picked.index[idx_desc[:min(3, len(picked))]]), cal_w, n_slots, 80.0)
        by_stk = picked.groupby("code6")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s.to_numpy(float))))
        top_c6 = str(by_stk.idxmax())
        st_stk, _, _ = _daily_mtm_nav_mdd(picked[picked["code6"].astype(str).str.zfill(6) != top_c6], cal_w, n_slots, 80.0)
    else:
        st1, st3, st_stk, top_c6 = 1.0, 1.0, 1.0, (str(picked.iloc[0]["code6"]).zfill(6) if len(picked) else "")

    return {
        "lo": lo, "hi": hi, "n_slots": n_slots,
        "pool_n": int(len(r_pool)), "exec_n": int(len(r)),
        "wr%": round(float((r > 0).mean() * 100.0), 1) if len(r) else 0.0,
        "dew_avg80%": round(dew_avg, 2),
        "avg80%": round(float(r.mean() * 100.0), 2) if len(r) else 0.0,
        "med80%": round(float(np.median(r) * 100.0), 2) if len(r) else 0.0,
        "plr": round(plr, 2),
        "nav_80x": round(nav80, 4), "nav_120x": round(nav120, 4), "nav_150x": round(nav150, 4),
        "c300_x": round(c300_x, 4),
        "ex300_80x": round(nav80 / max(c300_x, 1e-9), 4),
        "ex300_120x": round(nav120 / max(c300_x, 1e-9), 4),
        "mdd_80%": round(mdd80, 2), "mdd_120%": round(mdd120, 2),
        "exTop1_80x": round(st1, 4), "exTop3_80x": round(st3, 4),
        "exTop1_stock_80x": round(st_stk, 4), "top1_stock": top_c6,
    }


def compute_overlap_stats(
    cand_df: pd.DataFrame, s5_cal: pd.DataFrame, ref_ledgers: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Compute exact (buy_date, code6) & buy_date overlap vs s_high, s_abn12, s_duli_4b, Core30, s_5ban, S5 main."""
    if cand_df is None or cand_df.empty:
        return {"n_cand": 0}
    c_pairs = set(zip(cand_df["buy_date"].astype(str).str[:10], cand_df["code6"].astype(str).str.zfill(6)))
    c_dates = set(cand_df["buy_date"].astype(str).str[:10])
    n_c = max(len(c_pairs), 1)
    out: dict[str, Any] = {"n_cand": len(c_pairs), "n_days": len(c_dates)}
    for rname, rdf in ref_ledgers.items():
        if rdf is None or rdf.empty:
            out[f"ov_{rname}_pair_n"] = 0
            out[f"ov_{rname}_pair_pct"] = 0.0
            continue
        rpairs = set(zip(rdf["buy_date"].astype(str).str[:10], rdf["code6"].astype(str).str.zfill(6)))
        rdates = set(rdf["buy_date"].astype(str).str[:10])
        ov_p = len(c_pairs & rpairs)
        ov_d = len(c_dates & rdates)
        out[f"ov_{rname}_pair_n"] = ov_p
        out[f"ov_{rname}_pair_pct"] = round(100.0 * ov_p / n_c, 1)
        out[f"ov_{rname}_day_n"] = ov_d
    # S5 main idle vs busy overlap
    idle_dts = set(s5_cal.loc[s5_cal["s5_is_idle_0925"], "date"].astype(str))
    cal_dts = set(s5_cal.loc[s5_cal["in_s5_cal"], "date"].astype(str))
    in_cal = [r for r in c_pairs if r[0] in cal_dts]
    in_idle = [r for r in in_cal if r[0] in idle_dts]
    out["in_s5_cal_n"] = len(in_cal)
    out["in_s5_idle_n"] = len(in_idle)
    out["in_s5_idle_pct"] = round(100.0 * len(in_idle) / max(len(in_cal), 1), 1)
    return out


