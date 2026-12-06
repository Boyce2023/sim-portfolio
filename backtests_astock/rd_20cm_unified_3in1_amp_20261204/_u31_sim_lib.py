#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_u31_sim_lib.py — Unified MTM 1/2/3-slot simulator, D15 metrics, S4 combiner, and anti-overfitting tools."""
from __future__ import annotations

import itertools
import json
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _u31_data_lib import DAILY_TRUTH_PQ  # noqa: E402


def load_adjc_and_dates() -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float], dict[tuple[str, str], float], list[str]]:
    mp = pd.read_parquet(
        DAILY_TRUTH_PQ,
        columns=["dt", "c6", "is_20cm", "adj_c", "adj_open", "adjf"],
        filters=[("dt", ">=", "2025-02-10"), ("dt", "<=", "2026-12-03")],
    )
    t20 = mp[mp["is_20cm"].eq(True)].copy()
    adjc = {(r.c6, r.dt): float(r.adj_c) for r in t20.itertuples(index=False)}
    adjo = {(r.c6, r.dt): float(r.adj_open) for r in t20.itertuples(index=False)}
    adjf = {(r.c6, r.dt): float(r.adjf) for r in t20.itertuples(index=False)}
    all_dts = sorted([d for d in mp["dt"].unique() if "2025-02-13" <= d <= "2026-12-03"])
    return adjc, adjo, adjf, all_dts


def _idx_nav(idx_map: dict[str, float], cal: list[str]) -> float:
    vals = [idx_map[d] for d in cal if d in idx_map]
    if len(vals) < 2 or vals[0] <= 0:
        return 1.0
    return float(vals[-1] / vals[0])


def simulate_unified_slots(
    df_in: pd.DataFrame,
    cal_dates: list[str],
    adjc: dict[tuple[str, str], float],
    csi300: dict[str, float],
    csi1000: dict[str, float],
    n_slots: int = 2,
    fee_bps: float = 30.0,
    mode: str = "fifo",
) -> dict[str, Any]:
    """
    Simulate n_slots equal-capital (1/n_slots each) daily MTM portfolio.
    Required columns in df_in: dt, exit_dt, hhmm, c6, ret_gross, score, tie_bps, buy_ao, leg.
    Zero code6 tie-breaking: breaks ties deterministically by (dt, hhmm/score, tie_bps, buy_ao).
    """
    if df_in.empty or not cal_dates:
        return {
            "n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "ex3_pct": 0.0, "pf": 0.0,
            "nav": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0,
            "csi300_excess_pp": 0.0, "csi1000_excess_pp": 0.0,
            "daily_rets": np.zeros(len(cal_dates)), "picked_df": pd.DataFrame(), "leg_counts": {},
        }

    if mode == "fifo":
        df = df_in.sort_values(
            ["dt", "hhmm", "score", "tie_bps", "buy_ao"],
            ascending=[True, True, False, False, True],
            kind="mergesort",
        )
    else:
        df = df_in.sort_values(
            ["dt", "score", "hhmm", "tie_bps", "buy_ao"],
            ascending=[True, False, True, False, True],
            kind="mergesort",
        )

    fee_adj = (1.0 - fee_bps / 10000.0)
    d2i = {d: i for i, d in enumerate(cal_dates)}
    slot_busy = [""] * n_slots
    slot_c6 = [""] * n_slots
    picked = []

    for r in df.itertuples(index=False):
        if not np.isfinite(r.ret_gross) or r.dt not in d2i or r.exit_dt not in d2i:
            continue
        held_now = {slot_c6[s] for s in range(n_slots) if r.dt <= slot_busy[s]}
        if r.c6 in held_now:
            continue
        chosen = -1
        for s in range(n_slots):
            if r.dt > slot_busy[s]:
                chosen = s
                break
        if chosen < 0:
            continue
        slot_busy[chosen] = r.exit_dt
        slot_c6[chosen] = r.c6
        net_r = (1.0 + float(r.ret_gross)) * fee_adj - 1.0
        picked.append({
            "dt": r.dt, "exit_dt": r.exit_dt, "hhmm": int(r.hhmm), "c6": r.c6,
            "name": getattr(r, "name", r.c6), "slot": chosen, "leg": r.leg,
            "score": float(r.score), "buy_ao": float(r.buy_ao),
            "gross_ret": float(r.ret_gross), "net_ret": float(net_r),
        })

    if not picked:
        return {
            "n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "ex3_pct": 0.0, "pf": 0.0,
            "nav": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0,
            "csi300_excess_pp": 0.0, "csi1000_excess_pp": 0.0,
            "daily_rets": np.zeros(len(cal_dates)), "picked_df": pd.DataFrame(), "leg_counts": {},
        }

    slot_dr = np.zeros((len(cal_dates), n_slots), dtype=np.float64)
    for pr in picked:
        i0 = d2i[pr["dt"]]
        i1 = d2i[pr["exit_dt"]]
        s = pr["slot"]
        c6 = pr["c6"]
        target_mult = 1.0 + pr["net_ret"]
        if i0 == i1:
            slot_dr[i0, s] = pr["net_ret"]
        else:
            prev_px = pr["buy_ao"] if (np.isfinite(pr["buy_ao"]) and pr["buy_ao"] > 0) else adjc.get((c6, pr["dt"]), 1.0)
            cum = 1.0
            for idx in range(i0, i1):
                cur_px = adjc.get((c6, cal_dates[idx]), prev_px)
                dr = (cur_px / prev_px - 1.0) if prev_px > 0 else 0.0
                slot_dr[idx, s] = dr
                cum *= (1.0 + dr)
                prev_px = cur_px
            slot_dr[i1, s] = target_mult / max(cum, 1e-8) - 1.0

    port_dr = np.mean(slot_dr, axis=1)
    nav_curve = np.cumprod(1.0 + port_dr)
    full_seq = np.concatenate([[1.0], nav_curve])
    peak = np.maximum.accumulate(full_seq)
    mdd_pct = float(-np.min(full_seq / peak - 1.0) * 100.0)
    final_nav = float(nav_curve[-1])
    cagr_pct = float((final_nav ** (242.0 / max(len(cal_dates), 1)) - 1.0) * 100.0) if final_nav > 0 else -100.0
    calmar = round(cagr_pct / max(mdd_pct, 1e-4), 2)

    nav300 = _idx_nav(csi300, cal_dates)
    nav1000 = _idx_nav(csi1000, cal_dates)
    rets = np.array([p["net_ret"] for p in picked], dtype=np.float64)
    sr = np.sort(rets)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(sr) * 100.0)
    wins, losses = rets[rets > 0], rets[rets <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 1e-9 else 99.0

    pdf = pd.DataFrame(picked)
    return {
        "n": int(len(rets)),
        "mean_pct": round(float(np.mean(rets) * 100.0), 3),
        "wr_pct": round(float(np.mean(rets > 0) * 100.0), 2),
        "ex3_pct": round(ex3, 3),
        "pf": round(pf, 2),
        "nav": round(final_nav, 4),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "calmar": calmar,
        "csi300_excess_pp": round((final_nav - nav300) * 100.0, 2),
        "csi1000_excess_pp": round((final_nav - nav1000) * 100.0, 2),
        "daily_rets": port_dr,
        "picked_df": pdf,
        "leg_counts": pdf["leg"].value_counts().to_dict(),
    }


def calc_daily_ew_stats(df_in: pd.DataFrame, fee_bps: float = 30.0) -> dict[str, Any]:
    if df_in.empty:
        return {"n": 0, "days": 0, "mean_pct": 0.0, "ex3_pct": 0.0, "wr_pct": 0.0}
    fee_adj = (1.0 - fee_bps / 10000.0)
    d = df_in[np.isfinite(df_in["ret_gross"])].copy()
    d["_nr"] = (1.0 + d["ret_gross"].to_numpy(float)) * fee_adj - 1.0
    dm = d.groupby("dt")["_nr"].mean().to_numpy(float)
    sr = np.sort(dm)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(sr) * 100.0)
    return {
        "n": int(len(d)),
        "days": int(len(dm)),
        "mean_pct": round(float(np.mean(dm) * 100.0), 3),
        "ex3_pct": round(ex3, 3),
        "wr_pct": round(float(np.mean(dm > 0) * 100.0), 2),
    }


def eval_cscv_pbo(mat_T_by_M: np.ndarray, S: int = 8) -> float:
    """8-block CSCV PBO across M candidate variants."""
    T, M = mat_T_by_M.shape
    if T < S * 4 or M < 2:
        return 0.0
    blocks = np.array_split(mat_T_by_M, S, axis=0)
    half = S // 2
    logits = []
    for is_idx in itertools.combinations(range(S), half):
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_m = np.vstack([blocks[i] for i in is_idx])
        oos_m = np.vstack([blocks[i] for i in oos_idx])
        is_s = np.mean(is_m, axis=0) / (np.std(is_m, axis=0) + 1e-8)
        oos_s = np.mean(oos_m, axis=0) / (np.std(oos_m, axis=0) + 1e-8)
        best_j = int(np.argmax(is_s))
        rk = float(np.sum(oos_s <= oos_s[best_j])) / float(M + 1)
        logits.append(rk)
    return round(float(np.mean(np.array(logits) < 0.5)), 4)
