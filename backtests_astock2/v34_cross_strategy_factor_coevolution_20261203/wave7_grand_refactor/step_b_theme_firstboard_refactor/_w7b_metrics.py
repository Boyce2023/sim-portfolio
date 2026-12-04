#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_metrics.py — D15 metrics, 6-bin monotonicity, collinearity pruning & structure slicing."""
from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _w7b_common import VAL_924_HI, VAL_924_LO

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def compute_metrics_slice(res: dict[str, Any], lo: str | None = None, hi: str | None = None, exclude_924: bool = False) -> dict[str, Any]:
    dates = res["dates"]
    if len(dates) == 0:
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "csi300_ex_pp": 0.0, "avg_hold_days": 0.0, "util_pct": 0.0}
    lo = lo or str(dates[0])
    hi = hi or str(dates[-1])
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= VAL_924_LO) & (dates <= VAL_924_HI))
    if not m.any():
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "csi300_ex_pp": 0.0, "avg_hold_days": 0.0, "util_pct": 0.0}

    dr = res["daily_ret"][m]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
    mdd = float(np.min(nav / pk - 1.0)) * 100.0
    n_days = int(len(dr))
    yrs = max(n_days / 242.0, 1e-6)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = (cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    vol = float(np.std(dr, ddof=1) * math.sqrt(242.0)) if n_days > 2 else 0.0
    sharpe = (float(np.mean(dr) * 242.0) / vol) if vol > 1e-9 else 0.0

    c3 = res["c300"]
    c3_r = np.zeros(len(dates), dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-9) - 1.0
    c3_sub = c3_r[m].copy()
    if lo == str(dates[0]) and len(c3_sub) > 0:
        c3_sub[0] = 0.0
    c3_mult = float(np.prod(1.0 + c3_sub))
    csi_ex = (mult - 1.0) * 100.0 - (c3_mult - 1.0) * 100.0

    tr = res["trades"]
    if not tr.empty:
        tm = (tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)
        if exclude_924:
            tm &= ~((tr["entry_date"] >= VAL_924_LO) & (tr["entry_date"] <= VAL_924_HI))
        sub = tr.loc[tm]
    else:
        sub = tr
    n_tr = int(len(sub))
    if n_tr > 0:
        ra = sub["ret"].to_numpy(float)
        wins, losses = ra[ra > 0], ra[ra <= 0]
        wr = float((ra > 0).mean() * 100.0)
        mean_r = float(ra.mean() * 100.0)
        med_r = float(np.median(ra) * 100.0)
        plr = (float(wins.mean()) / abs(float(losses.mean()))) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else (99.0 if len(wins) else 0.0)
        sr = np.sort(ra)
        ex3 = mult
        for rt in sr[-min(3, len(sr)):]:
            if rt > 0:
                ex3 /= max(0.05, 1.0 + float(rt))
        hd = float(sub["hold_days"].mean())
    else:
        wr = mean_r = med_r = plr = hd = 0.0
        ex3 = mult
    return {
        "n": n_tr, "wr_pct": round(wr, 2), "mean_pct": round(mean_r, 3), "med_pct": round(med_r, 3),
        "plr": round(plr, 2), "mult": round(mult, 4), "ex3_mult": round(ex3, 4),
        "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2), "sharpe": round(sharpe, 2),
        "csi300_ex_pp": round(csi_ex, 2), "avg_hold_days": round(hd, 2),
        "util_pct": round(float(res["held_frac"][m].mean() * 100.0), 1),
    }


def compute_6bin_monotonicity(scores: np.ndarray, rets: np.ndarray) -> dict[str, Any]:
    bins = [("<50", -1e9, 50.0), ("50-60", 50.0, 60.0), ("60-70", 60.0, 70.0), ("70-80", 70.0, 80.0), ("80-90", 80.0, 90.0), (">=90", 90.0, 1e9)]
    ok = np.isfinite(scores) & np.isfinite(rets)
    sc, rt = scores[ok], rets[ok]
    out_b = {}
    means = []
    for lbl, lo, hi in bins:
        m = (sc >= lo) & (sc < hi)
        cnt = int(m.sum())
        mr = float(rt[m].mean() * 100.0) if cnt > 0 else np.nan
        wr = float((rt[m] > 0).mean() * 100.0) if cnt > 0 else np.nan
        out_b[lbl] = {"n": cnt, "mean_pct": round(mr, 3) if np.isfinite(mr) else None, "wr_pct": round(wr, 2) if np.isfinite(wr) else None}
        if cnt > 0:
            means.append(mr)
    sp = float(spearmanr(np.arange(len(means)), means).statistic) if len(means) >= 3 else 0.0
    row_sp = float(spearmanr(sc, rt).statistic) if len(sc) >= 30 and np.std(sc) > 1e-9 else 0.0
    return {"spearman": round(sp, 4), "row_spearman": round(row_sp, 4), "bins": out_b}


def greedy_ortho_prune(atlas_df: pd.DataFrame, is_df: pd.DataFrame, max_corr: float = 0.65, max_keep: int = 90) -> tuple[list[str], pd.DataFrame]:
    ranked = atlas_df.reindex(atlas_df["is_ic"].abs().sort_values(ascending=False).index)
    kept: list[str] = []
    kept_vecs: list[np.ndarray] = []
    logs = []
    for r in ranked.itertuples(index=False):
        col = str(r.factor)
        if col not in is_df.columns:
            continue
        v = pd.to_numeric(is_df[col], errors="coerce").fillna(0.0).to_numpy(float)
        if np.std(v) < 1e-12:
            continue
        rk_v = pd.Series(v).rank().to_numpy(float)
        rk_v = (rk_v - rk_v.mean()) / max(rk_v.std(), 1e-9)
        max_r = 0.0
        hit_with = ""
        for kf, kv in zip(kept, kept_vecs):
            c_val = abs(float(np.dot(rk_v, kv) / len(rk_v)))
            if c_val > max_r:
                max_r = c_val
                hit_with = kf
        if max_r <= max_corr and len(kept) < max_keep:
            kept.append(col)
            kept_vecs.append(rk_v)
            logs.append({"factor": col, "is_ic": r.is_ic, "status": "KEPT", "max_abs_r": round(max_r, 3), "pruned_by": ""})
        else:
            logs.append({"factor": col, "is_ic": r.is_ic, "status": "PRUNED", "max_abs_r": round(max_r, 3), "pruned_by": hit_with})
    return kept, pd.DataFrame(logs)
