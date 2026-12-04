#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_eval_helpers.py — Quintiles, monthly/weekly comparison, S4 overlap, and robustness checks."""
from __future__ import annotations

import pickle
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from _lib import S4_STEP2_PKL, load_index_series, pwl
from step4_portfolio_lib import calc_daily_ew, simulate_mtm_slots


def spearman_q1_q5(means: list[float]) -> float:
    x = np.arange(1, len(means) + 1, dtype=np.float64)
    y = np.asarray(means, dtype=np.float64)
    if np.std(y) <= 1e-12:
        return 0.0
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def eval_quintiles(df: pd.DataFrame, score_col: str, ret_col: str, fee_bps: float = 30.0) -> dict[str, Any]:
    sub = df[np.isfinite(df[score_col]) & np.isfinite(df[ret_col])].copy()
    if len(sub) < 25:
        return {"n": len(sub), "quintiles": [], "spearman": 0.0, "q5_minus_q1_pp": 0.0}
    sub["_q"] = pd.qcut(sub[score_col].rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    fee = fee_bps / 10000.0
    q_list, means = [], []
    for ql in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        gq = sub[sub["_q"] == ql]
        net = gq[ret_col].to_numpy(np.float64) - fee
        ew = calc_daily_ew(gq, ret_col, fee_bps)
        q_list.append({
            "q": ql, "n": int(len(gq)),
            "trade_mean_pct": round(float(np.mean(net) * 100.0), 3),
            "daily_ew_pct": ew["mean_pct"],
            "wr_pct": round(float(np.mean(net > 0) * 100.0), 2),
        })
        means.append(ew["mean_pct"])
    return {
        "n": int(len(sub)),
        "quintiles": q_list,
        "spearman": round(spearman_q1_q5(means), 4),
        "q5_minus_q1_pp": round(means[-1] - means[0], 3),
    }


def eval_s4_overlap_and_monthly(
    picked_df: pd.DataFrame,
    daily_rets: np.ndarray,
    cal_dates: list[str],
    all_pool_df: pd.DataFrame,
    top_df: pd.DataFrame,
    ret_col: str,
) -> dict[str, Any]:
    """Compare standalone 20cm strategy vs active S4 (M0_S4_Baseline) on date overlap and monthly/weekly NAV."""
    with open(S4_STEP2_PKL, "rb") as f:
        s4_res = pickle.load(f)
    m0 = s4_res["sim_packs"]["M0_S4_Baseline"]
    m0_t = m0["tdf_30"].copy()
    s4_cal = list(m0["cal_arr"])
    s4_dr_map = {d: float(r) for d, r in zip(s4_cal, m0["dr_30"])}
    s4_dr_aligned = np.array([s4_dr_map.get(d, 0.0) for d in cal_dates], dtype=np.float64)

    # Active holding date sets (from buy_date to exit_date inclusive or buy-day collision)
    s4_buy_dates = set(m0_t["buy_date"].astype(str))
    s4_hold_dates: set[str] = set()
    d2i = {d: i for i, d in enumerate(cal_dates)}
    for r in m0_t.itertuples(index=False):
        i0 = d2i.get(str(r.buy_date))
        i1 = d2i.get(str(r.exit_date))
        if i0 is not None and i1 is not None:
            for k in range(i0, i1 + 1):
                s4_hold_dates.add(cal_dates[k])

    p_buy_dates = set(picked_df["dt"].astype(str)) if not picked_df.empty else set()
    p_hold_dates: set[str] = set()
    if not picked_df.empty:
        for r in picked_df.itertuples(index=False):
            i0 = d2i.get(str(r.dt))
            i1 = d2i.get(str(r.exit_dt))
            if i0 is not None and i1 is not None:
                for k in range(i0, i1 + 1):
                    p_hold_dates.add(cal_dates[k])

    # Buy-day collisions & holding-day collisions
    buy_overlap = len(p_buy_dates & s4_buy_dates)
    buy_on_s4_busy = sum(1 for d in p_buy_dates if d in s4_hold_dates)
    hold_overlap = len(p_hold_dates & s4_hold_dates)

    # Monthly table across 2025-02..2026-12
    _, r300 = load_index_series(cal_dates, "sh000300")
    _, r1000 = load_index_series(cal_dates, "sh000852")
    ddf = pd.DataFrame({
        "dt": cal_dates,
        "month": [d[:7] for d in cal_dates],
        "week": pd.to_datetime(cal_dates).strftime("%G-W%V"),
        "strat_dr": daily_rets,
        "s4_dr": s4_dr_aligned,
        "csi300_dr": r300,
        "csi1000_dr": r1000,
    })
    # 50/50 independent blend reference
    ddf["blend_50_50_dr"] = 0.5 * ddf["strat_dr"] + 0.5 * ddf["s4_dr"]

    monthly_rows = []
    for mo, gm in ddf.groupby("month", sort=True):
        s_ret = float(np.prod(1.0 + gm["strat_dr"]) - 1.0) * 100.0
        s4_ret = float(np.prod(1.0 + gm["s4_dr"]) - 1.0) * 100.0
        c3_ret = float(np.prod(1.0 + gm["csi300_dr"]) - 1.0) * 100.0
        c1k_ret = float(np.prod(1.0 + gm["csi1000_dr"]) - 1.0) * 100.0
        b_ret = float(np.prod(1.0 + gm["blend_50_50_dr"]) - 1.0) * 100.0
        p_mo = picked_df[picked_df["dt"].str.slice(0, 7) == mo] if not picked_df.empty else pd.DataFrame()
        t_mo = top_df[top_df["dt"].str.slice(0, 7) == mo]
        ew_mo = calc_daily_ew(t_mo, ret_col, 30.0)
        pool_mo = calc_daily_ew(all_pool_df[all_pool_df["dt"].str.slice(0, 7) == mo], ret_col, 30.0)
        monthly_rows.append({
            "month": mo,
            "n_pool": pool_mo["n"], "pool_ew_pct": pool_mo["mean_pct"],
            "n_signals": int(len(t_mo)), "sig_ew_pct": ew_mo["mean_pct"], "sig_wr_pct": ew_mo["wr_pct"],
            "n_slot_trades": int(len(p_mo)),
            "slot_wr_pct": round(float((p_mo["net_ret"] > 0).mean() * 100.0), 1) if len(p_mo) > 0 else 0.0,
            "strat_nav_ret_pct": round(s_ret, 2),
            "s4_nav_ret_pct": round(s4_ret, 2),
            "blend_50_50_pct": round(b_ret, 2),
            "csi300_pct": round(c3_ret, 2),
            "csi1000_pct": round(c1k_ret, 2),
        })

    # Weekly stats (trade weeks + calendar weeks with trades)
    w_rows = []
    for wk, gw in ddf.groupby("week", sort=True):
        s_w = float(np.prod(1.0 + gw["strat_dr"]) - 1.0) * 100.0
        c3_w = float(np.prod(1.0 + gw["csi300_dr"]) - 1.0) * 100.0
        n_tr = int((picked_df["dt"].apply(lambda d: pd.Timestamp(d).strftime("%G-W%V")) == wk).sum()) if not picked_df.empty else 0
        if n_tr > 0:
            w_rows.append({"week": wk, "n_trades": n_tr, "ret_pct": round(s_w, 2), "csi300_pct": round(c3_w, 2)})
    wdf = pd.DataFrame(w_rows)
    blend_nav = float(np.prod(1.0 + ddf["blend_50_50_dr"]))
    blend_oos = float(np.prod(1.0 + ddf.loc[ddf["dt"] >= "2026-01-01", "blend_50_50_dr"]))
    s4_oos_nav = float(np.prod(1.0 + ddf.loc[ddf["dt"] >= "2026-01-01", "s4_dr"]))
    s4_dd = float(-np.min(np.concatenate([[1.0], np.cumprod(1.0 + ddf.loc[ddf["dt"] >= "2026-01-01", "s4_dr"])]) / np.maximum.accumulate(np.concatenate([[1.0], np.cumprod(1.0 + ddf.loc[ddf["dt"] >= "2026-01-01", "s4_dr"])])) - 1.0) * 100.0)
    bl_dd = float(-np.min(np.concatenate([[1.0], np.cumprod(1.0 + ddf.loc[ddf["dt"] >= "2026-01-01", "blend_50_50_dr"])]) / np.maximum.accumulate(np.concatenate([[1.0], np.cumprod(1.0 + ddf.loc[ddf["dt"] >= "2026-01-01", "blend_50_50_dr"])])) - 1.0) * 100.0)

    return {
        "s4_total_trades": int(len(m0_t)),
        "s4_hold_days": int(len(s4_hold_dates)),
        "strat_total_trades": int(len(picked_df)),
        "strat_hold_days": int(len(p_hold_dates)),
        "buy_day_overlap": int(buy_overlap),
        "buy_on_s4_busy_days": int(buy_on_s4_busy),
        "buy_on_s4_busy_pct": round(buy_on_s4_busy / max(len(p_buy_dates), 1) * 100.0, 1),
        "hold_day_overlap": int(hold_overlap),
        "hold_day_overlap_pct_of_strat": round(hold_overlap / max(len(p_hold_dates), 1) * 100.0, 1),
        "daily_ret_corr_all": round(float(np.corrcoef(daily_rets, s4_dr_aligned)[0, 1]), 4),
        "monthly": monthly_rows,
        "n_pos_months": int(sum(1 for m in monthly_rows if m["n_slot_trades"] > 0 and m["strat_nav_ret_pct"] > 0)),
        "n_active_months": int(sum(1 for m in monthly_rows if m["n_slot_trades"] > 0)),
        "n_total_months": int(len(monthly_rows)),
        "n_pos_weeks": int((wdf["ret_pct"] > 0).sum()) if not wdf.empty else 0,
        "n_active_weeks": int(len(wdf)),
        "weekly_wr_pct": round(float((wdf["ret_pct"] > 0).mean() * 100.0), 1) if not wdf.empty else 0.0,
        "s4_oos_nav": round(s4_oos_nav, 2), "s4_oos_mdd_pct": round(s4_dd, 2),
        "blend_50_50_oos_nav": round(blend_oos, 2), "blend_50_50_oos_mdd_pct": round(bl_dd, 2),
        "blend_50_50_full_nav": round(blend_nav, 2),
    }


def run_cscv_pbo(df: pd.DataFrame, dev_df: pd.DataFrame, ret_col: str) -> float:
    blocks = np.array_split(df.sort_values("dt").index.to_numpy(), 8)
    variants = [float(dev_df["score_amp"].quantile(q)) for q in (0.70, 0.75, 0.80, 0.85, 0.90)]
    mat = np.zeros((8, len(variants)), dtype=np.float64)
    for bi, b_idx in enumerate(blocks):
        bdf = df.loc[b_idx]
        for vi, tval in enumerate(variants):
            sub_v = bdf[bdf["score_amp"] >= tval]
            mat[bi, vi] = float((sub_v[ret_col].mean() - 0.003) * 100.0) if len(sub_v) > 0 else -1.0
    n_over = 0
    combos = list(combinations(range(8), 4))
    for is_idx in combos:
        oos_idx = [j for j in range(8) if j not in is_idx]
        best_v = int(np.argmax(mat[list(is_idx)].mean(axis=0)))
        oos_m = mat[oos_idx].mean(axis=0)
        if float(np.sum(oos_m <= oos_m[best_v])) / len(variants) < 0.5:
            n_over += 1
    return round(n_over / len(combos), 4)
