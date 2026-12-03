#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_eval_utils.py
Strictly causal exit simulator, IS-only factor scanner (IC, quantiles, BH-FDR, collinearity),
and D15 multi-period evaluation engine for Fangong-2 (T+1 09:25 low-open rebound).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse.csgraph import connected_components

PERIODS_10Y: dict[str, tuple[str, str, bool]] = {
    "ALL_10Y": ("2016-01-01", "2026-11-30", False),
    "PRE_16_20": ("2016-01-01", "2020-12-31", False),
    "IS_21_23": ("2021-01-01", "2023-12-31", False),
    "OOS_FULL": ("2024-01-01", "2026-11-30", False),
    "OOS_ex924": ("2024-01-01", "2026-11-30", True),
    "REC_25_26": ("2025-01-01", "2026-11-30", False),
}

PERIODS_5Y_KPL: dict[str, tuple[str, str, bool]] = {
    "ALL_KPL_18_26": ("2018-04-03", "2026-11-30", False),
    "PRE_18_20": ("2018-04-03", "2020-12-31", False),
    "IS_21_23": ("2021-01-01", "2023-12-31", False),
    "OOS_FULL": ("2024-01-01", "2026-11-30", False),
    "OOS_ex924": ("2024-01-01", "2026-11-30", True),
    "REC_25_26": ("2025-01-01", "2026-11-30", False),
}

PERIODS_5Y_STRICT: dict[str, tuple[str, str, bool]] = {
    "ALL_5Y_21_26": ("2021-01-01", "2026-11-30", False),
    "IS_21_23": ("2021-01-01", "2023-12-31", False),
    "OOS_FULL": ("2024-01-01", "2026-11-30", False),
    "OOS_ex924": ("2024-01-01", "2026-11-30", True),
    "REC_25_26": ("2025-01-01", "2026-11-30", False),
}


def in_period_mask(dates_arr: np.ndarray, spec: tuple[str, str, bool]) -> np.ndarray:
    s_dt, e_dt, ex924 = spec
    m = (dates_arr >= s_dt) & (dates_arr <= e_dt)
    if ex924:
        m &= ~((dates_arr >= "2024-09-24") & (dates_arr <= "2024-11-15"))
    return m


def csi300_period_mult(
    dates: np.ndarray, csi300_c: np.ndarray, spec: tuple[str, str, bool]
) -> tuple[float, float]:
    m = in_period_mask(dates, spec)
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    sel = d_ret[m]
    if len(sel) < 2:
        return 1.0, 1.0
    return float(np.prod(1.0 + sel)), len(sel) / 242.0


def simulate_t1_lowopen_exits(
    ti_arr: np.ndarray, j_arr: np.ndarray, d: dict[str, Any]
) -> dict[str, np.ndarray]:
    """
    Buy at T+1 09:25 (adj_open[T+1, j]).
    Earliest legal sell in A-share T+1 is T+2 09:25!
    Strict limit-down lock deferral and +0.30% TP penetration buffer.
    """
    T = d["T"]
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    oraw, dt_px = d["open_raw"], d["dt_px"]
    ht, is_zt, is_locked_dt = d["has_trade"], d["is_zt"], d["is_locked_dt"]
    sellable_close = ht & (~is_locked_dt)
    sellable_open = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (oraw > dt_px + 0.005)

    n = len(ti_arr)
    out = {
        "t1_intra": np.full(n, np.nan, dtype=np.float64),
        "e1_t2o": np.full(n, np.nan, dtype=np.float64),
        "ex_t2o": np.full(n, -1, dtype=np.int32),
        "e2_t2c": np.full(n, np.nan, dtype=np.float64),
        "ex_t2c": np.full(n, -1, dtype=np.int32),
        "e3_tp5_ztr": np.full(n, np.nan, dtype=np.float64),
        "ex_tp5_ztr": np.full(n, -1, dtype=np.int32),
        "e3_tp7_ztr": np.full(n, np.nan, dtype=np.float64),
        "ex_tp7_ztr": np.full(n, -1, dtype=np.int32),
        "e3_tp10_ztr": np.full(n, np.nan, dtype=np.float64),
        "ex_tp10_ztr": np.full(n, -1, dtype=np.int32),
        "e4_t3c": np.full(n, np.nan, dtype=np.float64),
        "ex_t3c": np.full(n, -1, dtype=np.int32),
        "e4_t4c": np.full(n, np.nan, dtype=np.float64),
        "ex_t4c": np.full(n, -1, dtype=np.int32),
        "e5_t1ztr_t2c": np.full(n, np.nan, dtype=np.float64),
        "ex_t1ztr_t2c": np.full(n, -1, dtype=np.int32),
    }

    for idx in range(n):
        ti, j = int(ti_arr[idx]), int(j_arr[idx])
        t1 = ti + 1
        if t1 >= T:
            continue
        p_in = float(ao[t1, j])
        if not (p_in > 0 and np.isfinite(p_in)):
            continue
        if ht[t1, j] and np.isfinite(ac[t1, j]) and ac[t1, j] > 0:
            out["t1_intra"][idx] = float(ac[t1, j] / p_in - 1.0)

        if ti + 2 >= T:
            continue

        # E1: T+2 open
        for r in range(2, 20):
            tr = ti + r
            if tr >= T:
                break
            if sellable_open[tr, j]:
                out["e1_t2o"][idx] = float(ao[tr, j] / p_in - 1.0)
                out["ex_t2o"][idx] = tr
                break

        # E2: T+2 close
        e2_val, e2_ex = np.nan, -1
        for r in range(2, 20):
            tr = ti + r
            if tr >= T:
                break
            if sellable_close[tr, j]:
                e2_val = float(ac[tr, j] / p_in - 1.0)
                e2_ex = tr
                break
        out["e2_t2c"][idx] = e2_val
        out["ex_t2c"][idx] = e2_ex

        # T+1 ZT ride helper (if ZT on T+1 or T+2, ride until first non-ZT sellable close >= T+2)
        t1_is_zt = bool(ht[t1, j] and is_zt[t1, j])
        ztr_val, ztr_ex = e2_val, e2_ex
        if t1_is_zt:
            for r in range(2, 20):
                tr = ti + r
                if tr >= T:
                    break
                if ht[tr, j] and (not is_zt[tr, j]) and sellable_close[tr, j]:
                    ztr_val = float(ac[tr, j] / p_in - 1.0)
                    ztr_ex = tr
                    break
        out["e5_t1ztr_t2c"][idx] = ztr_val
        out["ex_t1ztr_t2c"][idx] = ztr_ex

        # E3: T+2 intraday TP (5%, 7%, 10%) + ZT ride if T+1 or T+2 is ZT
        t2 = ti + 2
        for tp, key_g, key_ex in (
            (0.05, "e3_tp5_ztr", "ex_tp5_ztr"),
            (0.07, "e3_tp7_ztr", "ex_tp7_ztr"),
            (0.10, "e3_tp10_ztr", "ex_tp10_ztr"),
        ):
            tgt = p_in * (1.0 + tp)
            if t1_is_zt or (ht[t2, j] and is_zt[t2, j]):
                val_r, ex_r = e2_val, e2_ex
                for r in range(2, 20):
                    tr = ti + r
                    if tr >= T:
                        break
                    if ht[tr, j] and (not is_zt[tr, j]) and sellable_close[tr, j]:
                        val_r = float(ac[tr, j] / p_in - 1.0)
                        ex_r = tr
                        break
                out[key_g][idx] = val_r
                out[key_ex][idx] = ex_r
            elif ht[t2, j] and np.isfinite(ao[t2, j]) and ao[t2, j] >= tgt * 1.003:
                out[key_g][idx] = float(ao[t2, j] / p_in - 1.0)
                out[key_ex][idx] = t2
            elif ht[t2, j] and np.isfinite(ah[t2, j]) and ah[t2, j] >= tgt * 1.003:
                out[key_g][idx] = tp
                out[key_ex][idx] = t2
            else:
                out[key_g][idx] = e2_val
                out[key_ex][idx] = e2_ex

        # E4: T+3 close & T+4 close (with ZT ride if ZT on target close day)
        for min_r, key_g, key_ex in ((3, "e4_t3c", "ex_t3c"), (4, "e4_t4c", "ex_t4c")):
            for r in range(min_r, 20):
                tr = ti + r
                if tr >= T:
                    break
                if ht[tr, j] and (not is_zt[tr, j]) and sellable_close[tr, j]:
                    out[key_g][idx] = float(ac[tr, j] / p_in - 1.0)
                    out[key_ex][idx] = tr
                    break
            if np.isnan(out[key_g][idx]):
                for r in range(min_r, 20):
                    tr = ti + r
                    if tr >= T:
                        break
                    if sellable_close[tr, j]:
                        out[key_g][idx] = float(ac[tr, j] / p_in - 1.0)
                        out[key_ex][idx] = tr
                        break

    return out


def _nav_stats(rets: np.ndarray, years: float) -> tuple[float, float, float, float]:
    if len(rets) == 0:
        return 1.0, 0.0, 0.0, 0.0
    r = np.clip(rets, -0.99, 10.0)
    eq = np.cumprod(1.0 + r)
    mult = float(eq[-1])
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(-np.min(eq / peak - 1.0))
    cagr = float(mult ** (1.0 / max(years, 0.1)) - 1.0) if mult > 0 else -1.0
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sharpe = float((np.mean(r) / sd) * math.sqrt(len(r) / max(years, 0.1))) if sd > 1e-12 else 0.0
    return mult, cagr, mdd, sharpe


def _trade_stats(rets: np.ndarray) -> tuple[float, float, float]:
    if len(rets) == 0:
        return 0.0, 0.0, 0.0
    w = rets > 0
    wr = float(w.mean())
    aw = float(rets[w].mean()) if w.any() else 0.0
    al = float(-rets[~w].mean()) if (~w).any() else 0.0
    plr = float(aw / al) if al > 1e-9 else (99.0 if aw > 0 else 0.0)
    return float(rets.mean()), wr, plr


def compute_d15_metrics(
    df_sub: pd.DataFrame,
    ret_col: str,
    ex_col: str,
    score_col: str,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    periods_dict: dict[str, tuple[str, str, bool]],
    topk: int = 3,
    min_score: float | None = None,
    costs_bps: tuple[int, ...] = (30, 50, 80, 100, 120),
) -> dict[str, Any]:
    """
    Compute full D15 evaluation across periods & friction levels for Top-K Date-EW,
    Top-K Sequential 1-Slot Basket, and Top-1 Sequential Single-Slot.
    Buy date is T+1 (ti+1), exit date is ex_idx. Next buy allowed when (ti+1) >= free_t1.
    """
    sub = df_sub.dropna(subset=[ret_col, score_col]).copy()
    sub = sub[sub[ex_col] >= 0]
    if min_score is not None:
        sub = sub[sub[score_col] >= min_score]

    by_day: dict[int, list[tuple[float, float, int, str]]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        ti = int(r.ti)
        rk = float(getattr(r, score_col))
        # deterministic tiebreak via tiny amt_ratio20 or code if needed (score_col already includes tiebreak or we use amt_ma20_ratio)
        g = float(getattr(r, ret_col))
        ex = int(getattr(r, ex_col))
        tie = float(getattr(r, "amt_ma20_ratio", 0.0) or 0.0)
        by_day[ti].append((rk + 1e-6 * min(tie, 20.0), g, ex, str(r.code)))

    for ti in by_day:
        by_day[ti].sort(key=lambda x: (x[0], x[3]), reverse=True)

    out: dict[str, Any] = {}
    for pname, spec in periods_dict.items():
        pm = in_period_mask(dates, spec)
        csi_m, yrs = csi300_period_mult(dates, csi300_c, spec)

        # Collect daily Top-K trades & sequential slot trades
        day_keys = [ti for ti in sorted(by_day.keys()) if pm[ti]]
        if not day_keys:
            out[pname] = {"days": 0, "trades": 0, "csi300_mult": round(csi_m, 4)}
            continue

        ew_gross, ew_trades_g = [], []
        seq_b_gross, seq_s1_gross = [], []
        free_b, free_s1 = -1, -1

        for ti in day_keys:
            cands = by_day[ti][:topk]
            g_list = [x[1] for x in cands]
            ew_gross.append(float(np.mean(g_list)))
            ew_trades_g.extend(g_list)
            buy_ti = ti + 1
            if buy_ti >= free_b:
                seq_b_gross.append(float(np.mean(g_list)))
                free_b = max(x[2] for x in cands) + 1
            if buy_ti >= free_s1:
                seq_s1_gross.append(float(cands[0][1]))
                free_s1 = cands[0][2] + 1

        ew_g_arr = np.array(ew_gross, dtype=np.float64)
        tr_g_arr = np.array(ew_trades_g, dtype=np.float64)
        sb_g_arr = np.array(seq_b_gross, dtype=np.float64)
        s1_g_arr = np.array(seq_s1_gross, dtype=np.float64)

        g_mean, g_wr, g_plr = _trade_stats(tr_g_arr)
        ew_g_mean, ew_g_wr, ew_g_plr = _trade_stats(ew_g_arr)
        ew_g_mult, _, ew_g_mdd, _ = _nav_stats(ew_g_arr, yrs)

        cost_tbl = {}
        for bps in costs_bps:
            c = bps / 10000.0
            ew_n = (1.0 + ew_g_arr) * (1.0 - c) - 1.0
            tr_n = (1.0 + tr_g_arr) * (1.0 - c) - 1.0
            sb_n = (1.0 + sb_g_arr) * (1.0 - c) - 1.0
            s1_n = (1.0 + s1_g_arr) * (1.0 - c) - 1.0

            tr_nm, tr_nwr, tr_nplr = _trade_stats(tr_n)
            ew_m, _, ew_mdd, ew_sh = _nav_stats(ew_n, yrs)
            sb_m, _, sb_mdd, _ = _nav_stats(sb_n, yrs)
            s1_m, _, s1_mdd, _ = _nav_stats(s1_n, yrs)
            s1_nm, s1_nwr, s1_nplr = _trade_stats(s1_n)

            ex3_ew = (
                float(np.prod(1.0 + np.clip(np.sort(ew_n)[:-3], -0.99, 10.0)))
                if len(ew_n) > 3
                else 1.0
            )
            ex3_sb = (
                float(np.prod(1.0 + np.clip(np.sort(sb_n)[:-3], -0.99, 10.0)))
                if len(sb_n) > 3
                else 1.0
            )
            ex3_s1 = (
                float(np.prod(1.0 + np.clip(np.sort(s1_n)[:-3], -0.99, 10.0)))
                if len(s1_n) > 3
                else 1.0
            )
            cost_tbl[f"{bps}bps"] = {
                "ew_day_mean_pct": round(float(ew_n.mean()) * 100, 3),
                "ew_day_wr_pct": round(float((ew_n > 0).mean()) * 100, 2),
                "ew_mult": round(ew_m, 4),
                "ew_mdd_pct": round(ew_mdd * 100, 2),
                "ew_ex3_mult": round(ex3_ew, 4),
                "ew_excess_pp": round((ew_m - csi_m) * 100, 2),
                "seq_basket_n": int(len(sb_n)),
                "seq_basket_mean_pct": round(float(sb_n.mean()) * 100, 3) if len(sb_n) else 0.0,
                "seq_basket_mult": round(sb_m, 4),
                "seq_basket_mdd_pct": round(sb_mdd * 100, 2),
                "seq_basket_ex3_mult": round(ex3_sb, 4),
                "seq_basket_excess_pp": round((sb_m - csi_m) * 100, 2),
                "seq_top1_n": int(len(s1_n)),
                "seq_top1_mean_pct": round(s1_nm * 100, 3),
                "seq_top1_wr_pct": round(s1_nwr * 100, 2),
                "seq_top1_plr": round(s1_nplr, 3),
                "seq_top1_mult": round(s1_m, 4),
                "seq_top1_mdd_pct": round(s1_mdd * 100, 2),
                "seq_top1_ex3_mult": round(ex3_s1, 4),
                "seq_top1_excess_pp": round((s1_m - csi_m) * 100, 2),
                "trade_net_mean_pct": round(tr_nm * 100, 3),
                "trade_net_wr_pct": round(tr_nwr * 100, 2),
                "trade_net_plr": round(tr_nplr, 3),
            }

        out[pname] = {
            "days": int(len(day_keys)),
            "trades": int(len(tr_g_arr)),
            "gross_trade_mean_pct": round(g_mean * 100, 3),
            "gross_trade_wr_pct": round(g_wr * 100, 2),
            "gross_trade_plr": round(g_plr, 3),
            "gross_ew_mean_pct": round(ew_g_mean * 100, 3),
            "gross_ew_wr_pct": round(ew_g_wr * 100, 2),
            "gross_ew_mult": round(ew_g_mult, 4),
            "gross_ew_mdd_pct": round(ew_g_mdd * 100, 2),
            "csi300_mult": round(csi_m, 4),
            "costs": cost_tbl,
        }
    return out


def scan_factors_is_only(
    df_is: pd.DataFrame,
    factor_specs: list[tuple[str, str, str]],
    target_col: str = "e2_t2c",
) -> dict[str, Any]:
    """
    Strictly IS-only (2021-2023) factor atlas scan:
    - Spearman rank IC (pooled & daily cross-sectional mean IC + t-stat)
    - Quantile Q1..Q4 / Binary 0 vs 1 / Bucket means & Top-3 vs Bot-3 daily EW spread
    - BH-FDR correction
    - Collinearity clusters (|Spearman corr| > 0.70)
    """
    sub = df_is.dropna(subset=[target_col]).copy()
    results = []
    valid_cols = []

    for fname, axis, ftype in factor_specs:
        if fname not in sub.columns:
            continue
        s = pd.to_numeric(sub[fname], errors="coerce")
        m = s.notna() & np.isfinite(s)
        if m.sum() < 40:
            continue
        s_v = s[m]
        y_v = sub.loc[m, target_col]
        d_v = sub.loc[m, "date"]
        if s_v.nunique() < 2:
            continue
        valid_cols.append(fname)

        # Pooled Spearman IC
        ic_pool, p_pool = stats.spearmanr(s_v, y_v)
        # Daily cross-sectional Spearman IC
        day_ics = []
        top3_vals, bot3_vals = [], []
        for _, grp in sub.loc[m].groupby("date"):
            if len(grp) < 6 or grp[fname].nunique() < 2:
                continue
            r_ic, _ = stats.spearmanr(grp[fname], grp[target_col])
            if np.isfinite(r_ic):
                day_ics.append(float(r_ic))
            gs = grp.sort_values(fname, ascending=False)
            top3_vals.append(float(gs[target_col].iloc[: min(3, len(gs))].mean()))
            bot3_vals.append(float(gs[target_col].iloc[-min(3, len(gs)) :].mean()))

        mean_day_ic = float(np.mean(day_ics)) if day_ics else 0.0
        t_day_ic = (
            float(mean_day_ic / (np.std(day_ics, ddof=1) / math.sqrt(len(day_ics))))
            if len(day_ics) > 2 and np.std(day_ics, ddof=1) > 1e-12
            else 0.0
        )

        # Quantiles or binary split
        bins_summary = {}
        if ftype == "binary" or s_v.nunique() <= 4:
            for val, g in sub.loc[m].groupby(fname):
                bins_summary[str(val)] = {
                    "n": int(len(g)),
                    "mean_pct": round(float(g[target_col].mean()) * 100, 3),
                    "wr_pct": round(float((g[target_col] > 0).mean()) * 100, 1),
                }
            vals_sorted = sorted(bins_summary.keys(), key=lambda x: float(x))
            spread_qb = (
                bins_summary[vals_sorted[-1]]["mean_pct"] - bins_summary[vals_sorted[0]]["mean_pct"]
                if len(vals_sorted) >= 2
                else 0.0
            )
            best_bin_mean = max(v["mean_pct"] for v in bins_summary.values())
            best_bin_key = max(bins_summary.keys(), key=lambda k: bins_summary[k]["mean_pct"])
        else:
            try:
                q_labels = pd.qcut(s_v, q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
            except Exception:
                q_labels = pd.cut(s_v.rank(pct=True), bins=[0, 0.25, 0.5, 0.75, 1.0], labels=["Q1", "Q2", "Q3", "Q4"], include_lowest=True)
            for ql, g in sub.loc[m].groupby(q_labels, observed=False):
                if len(g) == 0:
                    continue
                bins_summary[str(ql)] = {
                    "n": int(len(g)),
                    "mean_pct": round(float(g[target_col].mean()) * 100, 3),
                    "wr_pct": round(float((g[target_col] > 0).mean()) * 100, 1),
                    "min": round(float(g[fname].min()), 4),
                    "max": round(float(g[fname].max()), 4),
                }
            q_keys = list(bins_summary.keys())
            spread_qb = (
                bins_summary[q_keys[-1]]["mean_pct"] - bins_summary[q_keys[0]]["mean_pct"]
                if len(q_keys) >= 2
                else 0.0
            )
            best_bin_mean = max(v["mean_pct"] for v in bins_summary.values()) if bins_summary else 0.0
            best_bin_key = max(bins_summary.keys(), key=lambda k: bins_summary[k]["mean_pct"]) if bins_summary else ""

        top3_m = float(np.mean(top3_vals)) * 100 if top3_vals else np.nan
        bot3_m = float(np.mean(bot3_vals)) * 100 if bot3_vals else np.nan
        t3_b3 = top3_m - bot3_m if np.isfinite(top3_m) and np.isfinite(bot3_m) else np.nan

        results.append({
            "factor": fname,
            "axis": axis,
            "ftype": ftype,
            "n_valid": int(m.sum()),
            "miss_pct": round(float((~m).mean()) * 100, 2),
            "ic_pool": round(float(ic_pool), 4) if np.isfinite(ic_pool) else 0.0,
            "p_pool": float(p_pool) if np.isfinite(p_pool) else 1.0,
            "ic_day_mean": round(mean_day_ic, 4),
            "ic_day_t": round(t_day_ic, 2),
            "top3_mean_pct": round(top3_m, 3) if np.isfinite(top3_m) else None,
            "bot3_mean_pct": round(bot3_m, 3) if np.isfinite(bot3_m) else None,
            "top3_minus_bot3_pp": round(t3_b3, 3) if np.isfinite(t3_b3) else None,
            "q_top_minus_bot_pp": round(spread_qb, 3),
            "best_bin": best_bin_key,
            "best_bin_mean_pct": round(best_bin_mean, 3),
            "bins": bins_summary,
        })

    # BH-FDR
    m_tests = len(results)
    if m_tests > 0:
        order = np.argsort([r["p_pool"] for r in results])
        q_vals = np.ones(m_tests, dtype=np.float64)
        prev_q = 1.0
        for rank_rev in range(m_tests - 1, -1, -1):
            idx = order[rank_rev]
            raw_q = results[idx]["p_pool"] * m_tests / (rank_rev + 1)
            prev_q = min(prev_q, raw_q)
            q_vals[idx] = prev_q
        for i in range(m_tests):
            results[i]["bh_fdr_q"] = round(float(q_vals[i]), 5)

    # Collinearity clusters (|Spearman| > 0.70)
    clusters = []
    if len(valid_cols) >= 2:
        corr_mat = sub[valid_cols].corr(method="spearman").fillna(0.0).to_numpy()
        adj = (np.abs(corr_mat) > 0.70).astype(int)
        np.fill_diagonal(adj, 0)
        n_comp, labels = connected_components(adj, directed=False)
        comp_groups = defaultdict(list)
        for col_i, lab in enumerate(labels):
            comp_groups[int(lab)].append(valid_cols[col_i])
        for lab, members in comp_groups.items():
            if len(members) > 1:
                clusters.append(members)

    results.sort(key=lambda x: abs(x["ic_pool"]), reverse=True)
    return {
        "n_is_rows": int(len(sub)),
        "n_is_days": int(sub["date"].nunique()),
        "target_col": target_col,
        "factors": results,
        "collinear_clusters_gt070": clusters,
    }
