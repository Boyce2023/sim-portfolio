#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared single-slot, multi-day collision, and bucket evaluation utilities (no OOS peeking)."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


def eval_trades(df: pd.DataFrame, ret_col: str = "net_ret_030") -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "plr": 0.0, "mult": 1.0, "mdd": 0.0, "nuke": 0.0}
    r = df[ret_col].to_numpy(float)
    r = r[np.isfinite(r)]
    if not len(r):
        return {"n": 0, "wr": 0.0, "mean": 0.0, "plr": 0.0, "mult": 1.0, "mdd": 0.0, "nuke": 0.0}
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    mdd = float(np.max((pk - eq) / pk) * 100.0)
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "mean": round(float(r.mean() * 100.0), 2),
        "plr": round(plr, 2),
        "mult": round(float(eq[-1]), 3),
        "mdd": round(mdd, 1),
        "nuke": round(float((r <= -0.05).mean() * 100.0), 1),
    }


def sim_1slot_generic(
    df: pd.DataFrame,
    rank_col: str,
    strict_gt: bool = True,
    tie_cols: list[str] | None = None,
    use_hhmm: bool = False,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    tcols = tie_cols or ["c6"]
    srt = df.sort_values(["buy_date", rank_col] + tcols, ascending=[True, False] + [True] * len(tcols), kind="mergesort")
    kept, fdt, fhh = [], "", 0
    for r in srt.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        bhh = int(getattr(r, "buy_hhmm", 925) or 925) if use_hhmm else 925
        if fdt:
            if strict_gt:
                if bd <= fdt:
                    continue
            else:
                if bd < fdt or (bd == fdt and bhh <= fhh):
                    continue
        kept.append(r)
        fdt = str(r.exit_date)[:10]
        fhh = int(getattr(r, "exit_hhmm", 1500) or 1500) if use_hhmm else 1500
    return pd.DataFrame(kept) if kept else df.iloc[:0].copy()


def eval_collision_flip(
    df: pd.DataFrame,
    base_col: str,
    new_col: str,
    ret_col: str = "net_ret_030",
    tie_cols: list[str] | None = None,
) -> dict[str, Any]:
    vc = df["buy_date"].value_counts()
    mdts = sorted(vc[vc >= 2].index)
    if not mdts:
        return {"n_days": 0, "diffs": 0}
    sub = df[df["buy_date"].isin(mdts)].copy()
    tcols = tie_cols or ["c6"]
    b_top = sub.sort_values(["buy_date", base_col] + tcols, ascending=[True, False] + [True] * len(tcols), kind="mergesort").groupby("buy_date").head(1)
    n_top = sub.sort_values(["buy_date", new_col] + tcols, ascending=[True, False] + [True] * len(tcols), kind="mergesort").groupby("buy_date").head(1)
    bm, nm = b_top.set_index("buy_date"), n_top.set_index("buy_date")
    diffs = int((bm["c6"].to_numpy() != nm["c6"].to_numpy()).sum())
    b_ew = eval_trades(b_top, ret_col)
    n_ew = eval_trades(n_top, ret_col)
    win_flips = sum(1 for d in mdts if str(bm.loc[d, "c6"]) != str(nm.loc[d, "c6"]) and float(nm.loc[d, ret_col]) > float(bm.loc[d, ret_col]))
    return {"n_days": len(mdts), "diffs": diffs, "win_flips": win_flips, "base": b_ew, "new": n_ew}


def close_gap_flip_rank(
    df: pd.DataFrame,
    base_col: str,
    ml_col: str,
    gap_max: float = 5.0,
    ml_diff_min: float = 8.0,
    require_brk_clean: bool = False,
    tie_cols: list[str] | None = None,
) -> pd.Series:
    """
    Create a deterministic per-day sort key where the day's base top1 can only be flipped
    by a candidate within `gap_max` static points that beats top1 by >= `ml_diff_min` on `ml_col`
    (or optionally wins on `bs_brk == 0 vs 1`).
    """
    tcols = tie_cols or ["c6"]
    out = df[base_col].astype(float).copy()
    srt = df.sort_values(["buy_date", base_col] + tcols, ascending=[True, False] + [True] * len(tcols), kind="mergesort")
    for bdt, grp in srt.groupby("buy_date", sort=False):
        if len(grp) < 2:
            continue
        top_idx = grp.index[0]
        top_sc = float(grp.loc[top_idx, base_col])
        top_ml = float(grp.loc[top_idx, ml_col])
        top_brk = int(grp.loc[top_idx, "bs_brk"])
        best_cand_idx, best_cand_ml = None, -1e9
        for idx in grp.index[1:]:
            gap = top_sc - float(grp.loc[idx, base_col])
            if gap > gap_max:
                break
            c_ml = float(grp.loc[idx, ml_col])
            c_brk = int(grp.loc[idx, "bs_brk"])
            brk_ok = (c_brk == 0) if require_brk_clean else True
            cond_brk_win = (top_brk == 1 and c_brk == 0 and c_ml >= top_ml)
            cond_ml_win = brk_ok and ((c_ml - top_ml) >= ml_diff_min)
            if (cond_brk_win or cond_ml_win) and c_ml > best_cand_ml:
                best_cand_idx, best_cand_ml = idx, c_ml
        if best_cand_idx is not None:
            out.loc[best_cand_idx] = top_sc + 100.0
    return out
