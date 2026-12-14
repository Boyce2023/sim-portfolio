#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_rp_atlas_lib.py — Helper functions to extract PIT-clean pools, idle collisions & H2H stats."""
from __future__ import annotations

from collections import defaultdict
from typing import Any
import numpy as np
import pandas as pd

import _rp_common as rpc


def filter_pit_gates(df: pd.DataFrame, base: dict[str, Any], is_live: bool) -> pd.DataFrame:
    """Apply exact run_daybyday_forward_mirror M3 zdjk & 5ban<2.2T gates to candidate pool."""
    if df.empty:
        return df.copy()
    prev_all = base["prev_all"]
    mkt_amt_t = base["raw_pit"]["mkt_amt_t"]
    zdjk_fn = base["zdjk_fn"]
    keep = np.ones(len(df), dtype=bool)
    for idx, r in enumerate(df.itertuples(index=False)):
        bd = str(r.buy_date)[:10]
        prev_td = prev_all.get(bd, "")
        bh = int(r.buy_hhmm)
        sd_raw = getattr(r, "sig_date", None)
        sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
        zd_sig = sd if bh < 1450 else (prev_td if prev_td else sd)
        if is_live and zdjk_fn is not None and zdjk_fn(zd_sig, bd, str(r.code6)):
            keep[idx] = False
            continue
        if is_live and str(r.sid) == "s_5ban" and mkt_amt_t.get(sd, 0.0) >= 2.2:
            keep[idx] = False
            continue
    out = df.loc[keep].copy().reset_index(drop=True)
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["amt_t1_T"] = [mkt_amt_t.get(prev_all.get(d, ""), np.nan) for d in out["buy_date"]]
    return out


def get_idle_elig_keys(
    base: dict[str, Any], vdf: pd.DataFrame, rk: Any, cal: list[str], is_live: bool,
) -> set[tuple[str, str]]:
    """Run forward-mirror and return (buy_date, sid) pairs that appear in `elig` on idle/yieldable days."""
    rp = base["raw_pit"]
    res = rpc.fe.run_daybyday_forward_mirror(
        base["assets"], vdf, rk, cal, base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=is_live, apply_u6_5ban_amt=is_live,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    taken_by_dt = defaultdict(list)
    for r in res["tdf"].itertuples(index=False):
        taken_by_dt[str(r.buy_date)[:10]].append(r)
    wait_by_dt = {str(w["buy_date"])[:10] for w in res["waits"]}
    busy_0925: set[str] = set()
    for r in res["tdf"].itertuples(index=False):
        bd, ed, eh = str(r.buy_date)[:10], str(r.exit_date)[:10], int(r.exit_hhmm)
        for d in cal:
            if (bd < d < ed) or (d == ed and eh > 925):
                busy_0925.add(d)
    elig_keys: set[tuple[str, str]] = set()
    for r in vdf.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        if bd not in busy_0925 or bd in taken_by_dt or bd in wait_by_dt:
            elig_keys.add((bd, str(r.sid)))
    return elig_keys


def calc_pair_h2h(sub_a: np.ndarray, sub_b: np.ndarray) -> dict[str, Any]:
    n = int(len(sub_a))
    if n == 0:
        return {"n": 0}
    diff = sub_a - sub_b

    def _s(arr: np.ndarray) -> tuple[float, float, float, float, float]:
        w, l = arr[arr > 0], arr[arr <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)
        ex1 = float(np.delete(arr, int(np.argmax(arr))).mean() * 100.0) if (len(arr) > 1 and np.max(arr) > 0) else float(arr.mean() * 100.0)
        return (
            round(float((arr > 0).mean() * 100.0), 1),
            round(float(arr.mean() * 100.0), 2),
            round(float(np.median(arr) * 100.0), 2),
            round(plr, 2),
            round(ex1, 2),
        )

    awr, am, amd, aplr, aex1 = _s(sub_a)
    bwr, bm, bmd, bplr, bex1 = _s(sub_b)
    return {
        "n": n, "thin_lt5": n < 5,
        "a_h2h_wins": int((sub_a > sub_b).sum()),
        "a_h2h_wr%": round(float((sub_a > sub_b).mean() * 100.0), 1),
        "diff_mean%": round(float(diff.mean() * 100.0), 2),
        "diff_med%": round(float(np.median(diff) * 100.0), 2),
        "a_wr%": awr, "a_mean%": am, "a_med%": amd, "a_plr": aplr, "a_ex1_mean%": aex1,
        "b_wr%": bwr, "b_mean%": bm, "b_med%": bmd, "b_plr": bplr, "b_ex1_mean%": bex1,
    }
