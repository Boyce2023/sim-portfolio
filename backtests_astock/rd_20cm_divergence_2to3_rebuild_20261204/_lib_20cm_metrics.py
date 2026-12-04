#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_20cm_metrics.py — V3.0 D15 dual-accounting (daily_ew & slot), CSCV PBO & perturbation evaluator."""
from __future__ import annotations

import itertools
import json
import math
from typing import Any

import numpy as np
import pandas as pd

EPOCHS = [
    ("FULL", "2021-01-01", "2026-12-03"),
    ("IS_21_23", "2021-01-01", "2023-12-31"),
    ("VAL_2024", "2024-01-01", "2024-12-31"),
    ("IS_21_24", "2021-01-01", "2024-12-31"),
    ("VAULT_25_26", "2025-01-01", "2026-12-03"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("Y2026", "2026-01-01", "2026-12-03"),
    ("Q4_2026", "2026-10-01", "2026-12-03"),
]


def select_single_slot(df: pd.DataFrame, sort_col: str, exit_col: str = "simp_exit_date", hhmm_col: str = "simp_exit_hhmm", buy_hhmm_col: str | None = None) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    asc_cols = ["dt", sort_col, "c6"]
    asc_flags = [True, False, True]
    if buy_hhmm_col and buy_hhmm_col in df.columns:
        asc_cols = ["dt", sort_col, buy_hhmm_col, "c6"]
        asc_flags = [True, False, True, True]
    srt = df.sort_values(asc_cols, ascending=asc_flags, kind="mergesort")
    taken = []
    cur_ed, cur_eh = "", 0
    for r in srt.to_dict("records"):
        bd = str(r["dt"])[:10]
        bh = int(r[buy_hhmm_col]) if (buy_hhmm_col and buy_hhmm_col in r) else 925
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            taken.append(r)
            cur_ed = str(r[exit_col])[:10]
            cur_eh = int(r[hhmm_col])
    return pd.DataFrame(taken)


def _nav_stats(ds: np.ndarray, c3: np.ndarray) -> dict[str, Any]:
    if len(ds) == 0:
        return {"nav": 1.0, "csi_nav": 1.0, "excess_pp": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0}
    nav = float(np.prod(1.0 + ds))
    csi_nav = float(np.prod(1.0 + c3))
    cv = np.cumprod(1.0 + ds)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0)
    sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0
    sharpe = float(np.mean(ds) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
    cagr = (nav ** (242.0 / len(ds)) - 1.0) * 100.0 if nav > 0 else -100.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)
    return {
        "nav": round(nav, 4),
        "csi_nav": round(csi_nav, 4),
        "excess_pp": round((nav - csi_nav) * 100.0, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
    }


def _trade_vec_stats(rets: np.ndarray) -> dict[str, Any]:
    n = int(len(rets))
    if n == 0:
        return {"n": 0, "wr_pct": None, "mean_pct": None, "med_pct": None, "plr": None, "ex3_mean_pct": None, "ex3_mult": None}
    wr = float((rets > 0).mean() * 100.0)
    mn = float(rets.mean() * 100.0)
    md = float(np.median(rets) * 100.0)
    w, l = rets[rets > 0], rets[rets <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    sr = np.sort(rets)
    ex3_arr = sr[:-3] if n > 5 else (sr[:-1] if n > 2 else sr)
    return {
        "n": n, "wr_pct": round(wr, 2), "mean_pct": round(mn, 2), "med_pct": round(md, 2),
        "plr": round(plr, 2),
        "ex3_mean_pct": round(float(ex3_arr.mean() * 100.0), 2) if len(ex3_arr) else None,
        "ex3_mult": round(float(np.prod(1.0 + ex3_arr)), 4) if len(ex3_arr) else None,
    }


def _build_slot_dr(slot_df: pd.DataFrame, cal_dates: list[str], mtm_col: str, ret_col: str) -> np.ndarray:
    d2i = {d: i for i, d in enumerate(cal_dates)}
    day_mult = np.ones(len(cal_dates), dtype=np.float64)
    if not slot_df.empty:
        for r in slot_df.itertuples(index=False):
            raw_m = getattr(r, mtm_col, None)
            pairs = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
            if pairs:
                for dt_s, m in pairs:
                    ti = d2i.get(str(dt_s)[:10])
                    if ti is not None:
                        day_mult[ti] *= float(m)
            else:
                ei = d2i.get(str(getattr(r, "simp_exit_date", getattr(r, "dt")))[:10])
                if ei is not None:
                    day_mult[ei] *= (1.0 + float(getattr(r, ret_col)))
    return day_mult - 1.0


def _build_ew_dr(pool_df: pd.DataFrame, cal_dates: list[str], mtm_col: str, ret_col: str) -> tuple[np.ndarray, pd.Series]:
    """Daily equal-weight return curve: allocate 1/K across same-day signals (using buy_date grouping for daily_ew)."""
    d2i = {d: i for i, d in enumerate(cal_dates)}
    dr = np.zeros(len(cal_dates), dtype=np.float64)
    if pool_df.empty:
        return dr, pd.Series(dtype=float)
    by_day = pool_df.groupby("dt", sort=True)[ret_col].mean()
    # Note: for multi-day ZT chains, daily EW compounding across buy_dates (assuming sequential wave/daily rebalance)
    # Wait: if holding overlaps across consecutive buy_dates, average active signals by buy_date gives standard daily_ew
    for dt_s, val in by_day.items():
        ti = d2i.get(str(dt_s)[:10])
        if ti is not None:
            dr[ti] = float(val)
    return dr, by_day


def eval_dual_epochs(
    pool_df: pd.DataFrame,
    slot_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    cal_dates: list[str],
    c300_ret: np.ndarray,
    ret_col: str = "simp_ret_030",
    mtm_col: str = "simp_mtm_030",
    o2t1_col: str = "o2t1c_ret_030",
) -> dict[str, Any]:
    cal_arr = np.array(cal_dates, dtype="<U10")
    dr_slot = _build_slot_dr(slot_df, cal_dates, mtm_col, ret_col)
    dr_ew, ew_day_series = _build_ew_dr(pool_df, cal_dates, mtm_col, ret_col)

    raw_ew_by_day = raw_df.groupby("dt")[o2t1_col].mean() if not raw_df.empty else pd.Series(dtype=float)
    raw_simp_by_day = raw_df.groupby("dt")[ret_col].mean() if (not raw_df.empty and ret_col in raw_df.columns) else pd.Series(dtype=float)

    out = {"slot": {}, "daily_ew": {}, "pool_row": {}}
    for ep_name, lo, hi in EPOCHS:
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        if not mw.any():
            continue
        c3_ep = c300_ret[mw]

        # 1. Slot
        s_sub = slot_df[(slot_df["dt"] >= lo) & (slot_df["dt"] <= hi)] if not slot_df.empty else slot_df
        s_rets = s_sub[ret_col].dropna().to_numpy(float)
        s_o2 = s_sub[o2t1_col].dropna().to_numpy(float) if o2t1_col in s_sub.columns else np.array([])
        ns_slot = _nav_stats(dr_slot[mw], c3_ep)
        ts_slot = _trade_vec_stats(s_rets)

        # 2. Daily EW (active buy-days equal weight!)
        ew_sub = ew_day_series[(ew_day_series.index >= lo) & (ew_day_series.index <= hi)] if not ew_day_series.empty else ew_day_series
        ew_rets = ew_sub.dropna().to_numpy(float)
        ns_ew = _nav_stats(dr_ew[mw], c3_ep)
        ts_ew = _trade_vec_stats(ew_rets)

        # 3. Raw matched base pool reference
        r_sub = raw_df[(raw_df["dt"] >= lo) & (raw_df["dt"] <= hi)] if not raw_df.empty else raw_df
        r_o2 = r_sub[o2t1_col].dropna().to_numpy(float) if (not r_sub.empty and o2t1_col in r_sub.columns) else np.array([])
        r_simp = r_sub[ret_col].dropna().to_numpy(float) if (not r_sub.empty and ret_col in r_sub.columns) else np.array([])
        raw_o2_m = float(r_o2.mean() * 100.0) if len(r_o2) else None
        raw_simp_m = float(r_simp.mean() * 100.0) if len(r_simp) else None

        r_ew_sub = raw_ew_by_day[(raw_ew_by_day.index >= lo) & (raw_ew_by_day.index <= hi)] if not raw_ew_by_day.empty else raw_ew_by_day
        raw_ew_o2_m = float(r_ew_sub.mean() * 100.0) if len(r_ew_sub) else None
        r_ew_s_sub = raw_simp_by_day[(raw_simp_by_day.index >= lo) & (raw_simp_by_day.index <= hi)] if not raw_simp_by_day.empty else raw_simp_by_day
        raw_ew_simp_m = float(r_ew_s_sub.mean() * 100.0) if len(r_ew_s_sub) else None

        # Pool row level
        p_sub = pool_df[(pool_df["dt"] >= lo) & (pool_df["dt"] <= hi)] if not pool_df.empty else pool_df
        p_rets = p_sub[ret_col].dropna().to_numpy(float)
        p_o2 = p_sub[o2t1_col].dropna().to_numpy(float) if o2t1_col in p_sub.columns else np.array([])

        sel_slot_o2 = round(float(s_o2.mean() * 100.0) - raw_o2_m, 2) if (len(s_o2) and raw_o2_m is not None) else None
        sel_slot_simp = round(float(s_rets.mean() * 100.0) - raw_simp_m, 2) if (len(s_rets) and raw_simp_m is not None) else None
        sel_ew_simp = round(float(ew_rets.mean() * 100.0) - raw_ew_simp_m, 2) if (len(ew_rets) and raw_ew_simp_m is not None) else None

        out["slot"][ep_name] = {
            **ts_slot, **ns_slot,
            "o2t1c_mean_pct": round(float(s_o2.mean() * 100.0), 2) if len(s_o2) else None,
            "raw_o2t1c_mean_pct": round(raw_o2_m, 2) if raw_o2_m is not None else None,
            "raw_simp_mean_pct": round(raw_simp_m, 2) if raw_simp_m is not None else None,
            "sel_alpha_o2_pp": sel_slot_o2,
            "sel_alpha_simp_pp": sel_slot_simp,
        }
        out["daily_ew"][ep_name] = {
            **ts_ew, **ns_ew,
            "n_trades": int(len(p_rets)),
            "raw_ew_o2_pct": round(raw_ew_o2_m, 2) if raw_ew_o2_m is not None else None,
            "raw_ew_simp_pct": round(raw_ew_simp_m, 2) if raw_ew_simp_m is not None else None,
            "sel_alpha_ew_pp": sel_ew_simp,
        }
        out["pool_row"][ep_name] = {
            **_trade_vec_stats(p_rets),
            "o2t1c_mean_pct": round(float(p_o2.mean() * 100.0), 2) if len(p_o2) else None,
            "sel_alpha_o2_pp": round(float(p_o2.mean() * 100.0) - raw_o2_m, 2) if (len(p_o2) and raw_o2_m is not None) else None,
            "sel_alpha_simp_pp": round(float(p_rets.mean() * 100.0) - raw_simp_m, 2) if (len(p_rets) and raw_simp_m is not None) else None,
        }
    return out


def compute_cscv_pbo_is(
    df_is: pd.DataFrame,
    cal_is: list[str],
    candidate_masks: list[tuple[str, np.ndarray]],
    ret_col: str = "simp_ret_030",
    exit_col: str = "simp_exit_date",
    n_groups: int = 8,
) -> dict[str, Any]:
    """Purged & 5d-embargoed Combinatorial Symmetric Cross-Validation (CSCV) PBO inside IS/VAL (<=2024-12-31)."""
    d2i = {d: i for i, d in enumerate(cal_is)}
    b_idx = np.array([d2i.get(str(d)[:10], 0) for d in df_is["dt"]], dtype=int)
    e_idx = np.array([d2i.get(str(d)[:10], b_idx[k] + 2) for k, d in enumerate(df_is[exit_col])], dtype=int)
    e_idx = np.maximum(e_idx, b_idx + 1)
    rt = df_is[ret_col].to_numpy(float)

    uniq_b = np.sort(np.unique(b_idx))
    groups = np.array_split(uniq_b, n_groups)
    g_bounds = [(int(g[0]), int(g[-1])) for g in groups if len(g) > 0]
    ng = len(g_bounds)

    def _sharpe(r_arr: np.ndarray) -> float:
        if len(r_arr) < 5:
            return -999.0
        sd = float(np.std(r_arr, ddof=1))
        return float(np.mean(r_arr) / sd) if sd > 1e-9 else 0.0

    ranks, logits = [], []
    for test_gs in itertools.combinations(range(ng), ng // 2):
        val_m = np.zeros(len(df_is), dtype=bool)
        excl_m = np.zeros(len(df_is), dtype=bool)
        for gi in test_gs:
            lo, hi = g_bounds[gi]
            val_m |= (b_idx >= lo) & (b_idx <= hi)
            excl_m |= ((b_idx <= hi) & (e_idx >= lo)) | ((b_idx > hi) & (b_idx <= hi + 5))
        trn_m = ~excl_m
        if trn_m.sum() < 15 or val_m.sum() < 15:
            continue
        is_sh, oos_sh = [], []
        for _, m_vec in candidate_masks:
            is_sh.append(_sharpe(rt[trn_m & m_vec]))
            oos_sh.append(_sharpe(rt[val_m & m_vec]))
        best_is = int(np.argmax(is_sh))
        order_oos = np.argsort(oos_sh)[::-1].tolist()
        rk_frac = order_oos.index(best_is) / max(1, len(candidate_masks) - 1)
        ranks.append(rk_frac)
        w_rel = min(max(1.0 - rk_frac, 1e-4), 1.0 - 1e-4)
        logits.append(math.log(w_rel / (1.0 - w_rel)))

    pbo = float(np.mean(np.array(ranks) > 0.5)) if ranks else 1.0
    return {
        "n_splits": len(ranks),
        "n_configs": len(candidate_masks),
        "pbo": round(pbo, 4),
        "median_logit": round(float(np.median(logits)), 3) if logits else 0.0,
    }


def eval_threshold_cliff(
    df: pd.DataFrame,
    feat_col: str,
    cuts: list[float],
    prod_cut: float,
    ret_col: str = "simp_ret_030",
) -> dict[str, Any]:
    v = df[feat_col].to_numpy(float)
    r = df[ret_col].to_numpy(float)
    ok = np.isfinite(v) & np.isfinite(r)
    v, r = v[ok], r[ok]
    cum = []
    for c in cuts:
        m = v >= c
        sub = r[m]
        cum.append({
            "cutoff": float(c),
            "is_prod": bool(abs(c - prod_cut) < 1e-6),
            "n": int(len(sub)),
            "wr_pct": round(float((sub > 0).mean() * 100.0), 2) if len(sub) else None,
            "mean_pct": round(float(sub.mean() * 100.0), 2) if len(sub) else None,
        })
    max_cum_cliff = 0.0
    for i in range(1, len(cum)):
        if cum[i]["mean_pct"] is not None and cum[i - 1]["mean_pct"] is not None:
            max_cum_cliff = max(max_cum_cliff, abs(cum[i]["mean_pct"] - cum[i - 1]["mean_pct"]))
    corr = float(pd.Series(v).corr(pd.Series(r), method="spearman")) if len(v) >= 10 else None
    return {
        "cumulative": cum,
        "max_cum_step_pp": round(max_cum_cliff, 2),
        "spearman": round(corr, 4) if (corr is not None and np.isfinite(corr)) else None,
    }
