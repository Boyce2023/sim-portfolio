#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3r10_eval.py
Strict 3-way split evaluation library for 10-round 20cm Catchup Marathon:
- IS (2020-08-24 .. 2023-12-31): ONLY split visible during Rounds 1-9 tuning (+ per-year 2020..2023)
- VAL (2024-01-01 .. 2025-06-30 ex 2024-09-24..2024-10-10): Generalization checkpoint at Rounds 3/6/9
- VAULT (2025-07-01 .. 2026-12-01): Strictly locked until Round 10 one-shot unboxing!
- MODERN_5Y (2021-01-01 .. 2026-12-01) & FULL_MODERN (2020-08-24 .. 2026-12-01)
Zero yfinance (D12).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EX924_LO = "2024-09-24"
EX924_HI = "2024-10-10"
EX924_WIDE_HI = "2024-11-15"

SPLIT_IS = ("IS_20_23", "2020-08-24", "2023-12-31", False)
SPLIT_VAL = ("VAL_24_25H1", "2024-01-01", "2025-06-30", True)
SPLIT_VAL_ALL = ("VAL_ALL", "2024-01-01", "2025-06-30", False)
SPLIT_VAULT = ("VAULT_25H2_26", "2025-07-01", "2026-12-01", False)
SPLIT_OOS_ALL = ("OOS_ALL_24_26", "2024-01-01", "2026-12-01", True)
SPLIT_OOS_RAW = ("OOS_ALL_RAW", "2024-01-01", "2026-12-01", False)
SPLIT_MOD5Y = ("MODERN_5Y", "2021-01-01", "2026-12-01", False)
SPLIT_FULL = ("FULL_MODERN", "2020-08-24", "2026-12-01", False)

ALL_PERIODS = [SPLIT_IS, SPLIT_VAL, SPLIT_VAL_ALL, SPLIT_VAULT, SPLIT_OOS_ALL, SPLIT_OOS_RAW, SPLIT_MOD5Y, SPLIT_FULL]
IS_VAL_PERIODS = [SPLIT_IS, SPLIT_VAL, SPLIT_VAL_ALL]
IS_ONLY_PERIODS = [SPLIT_IS]


def calc_mdd(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    r = np.clip(rets, -0.99, 10.0)
    cv = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    return float(np.max((pk - cv) / pk) * 100.0)


def calc_plr(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    w = rets > 0
    aw = float(rets[w].mean()) if w.any() else 0.0
    al = float(-rets[~w].mean()) if (~w).any() else 0.0
    if al > 1e-9:
        return round(aw / al, 2)
    return 99.0 if aw > 0 else 0.0


def idx_period_mult(dates: np.ndarray, idx_c: np.ndarray, lo: str, hi: str, ex924: bool) -> float:
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = idx_c[1:] / np.maximum(idx_c[:-1], 1e-9) - 1.0
    pm = (dates >= lo) & (dates <= hi)
    if ex924:
        pm &= ~((dates >= EX924_LO) & (dates <= EX924_HI))
    if not pm.any():
        return 1.0
    return float(np.prod(1.0 + d_ret[pm]))


def build_daily_mtm_s1(
    trades: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    bps: int,
    lo: str,
    hi: str,
    ex924: bool = False,
) -> tuple[np.ndarray, float]:
    """Build exact daily mark-to-market return series over trading days in [lo, hi] for S1 sequential trades."""
    dates = d["dates"]
    mask = (dates >= lo) & (dates <= hi)
    if ex924:
        mask &= ~((dates >= EX924_LO) & (dates <= EX924_HI))
    cal_idx = np.flatnonzero(mask)
    if len(cal_idx) == 0:
        return np.array([], dtype=np.float64), 0.0
    ti_to_pos = {int(ti): pos for pos, ti in enumerate(cal_idx)}
    dr = np.zeros(len(cal_idx), dtype=np.float64)

    if trades.empty:
        return dr, 0.0

    c_buy_mult = 1.0 - (bps / 20000.0)
    c_sell_mult = (1.0 - bps / 10000.0) / c_buy_mult
    ac, ht = d["adj_close"], d["has_trade"]
    ao = d["adj_open"]
    active_days = 0

    for r in trades.itertuples(index=False):
        bti = int(r.buy_ti)
        eti = int(getattr(r, ex_col))
        jj = int(r.j)
        bm = str(getattr(r, "buy_mode", "EOD"))
        p_in = float(ac[bti, jj] if bm == "EOD" else ao[bti, jj])
        if not (np.isfinite(p_in) and p_in > 0):
            continue
        g_ret = float(getattr(r, ret_col))
        p_ex = p_in * (1.0 + g_ret)

        if bm == "EOD":
            if bti in ti_to_pos:
                dr[ti_to_pos[bti]] = (1.0 + dr[ti_to_pos[bti]]) * c_buy_mult - 1.0
            prev_px = p_in
            for tc in range(bti + 1, eti + 1):
                cur_px = p_ex if tc == eti else (float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else prev_px)
                step_m = (cur_px / prev_px) * (c_sell_mult if tc == eti else 1.0)
                if tc in ti_to_pos:
                    pos = ti_to_pos[tc]
                    dr[pos] = (1.0 + dr[pos]) * step_m - 1.0
                    active_days += 1
                prev_px = cur_px
        else:
            prev_px = p_in
            for tc in range(bti, eti + 1):
                cur_px = p_ex if tc == eti else (float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else prev_px)
                step_m = (cur_px / prev_px) * (c_buy_mult if tc == bti else 1.0) * (c_sell_mult if tc == eti else 1.0)
                if tc in ti_to_pos:
                    pos = ti_to_pos[tc]
                    dr[pos] = (1.0 + dr[pos]) * step_m - 1.0
                    active_days += 1
                prev_px = cur_px

    util_pct = round(active_days / max(1, len(cal_idx)) * 100.0, 2)
    return dr, util_pct


def select_s1_trades(
    df: pd.DataFrame,
    ret_col: str,
    ex_col: str,
    rk_col: str = "score",
    bps: int = 50,
    lo: str = "2020-08-24",
    hi: str = "2026-12-01",
    ex924: bool = False,
) -> pd.DataFrame:
    """Strictly causal non-overlapping S1 Top-1 sequential rotation: next buy_ti >= prev ex_ti + 1."""
    if df.empty:
        return pd.DataFrame()
    sub = df[
        np.isfinite(df[ret_col])
        & (df[ex_col] > df["buy_ti"])
        & (df["buy_date"] >= lo)
        & (df["buy_date"] <= hi)
    ].copy()
    if ex924:
        sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
    if sub.empty:
        return pd.DataFrame()
    if rk_col not in sub.columns:
        sub[rk_col] = -sub["cand_amt_wan"].fillna(5000.0) * 1e-5
    sub = sub.sort_values(["buy_ti", rk_col], ascending=[True, False]).groupby("buy_ti", sort=True).head(1)
    cost = bps / 10000.0
    kept = []
    free_ti = -1
    for r in sub.itertuples(index=False):
        bti = int(r.buy_ti)
        if bti < free_ti:
            continue
        kept.append(r._asdict())
        free_ti = int(getattr(r, ex_col)) + 1
    out = pd.DataFrame(kept)
    if not out.empty:
        out["net"] = (1.0 + out[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
        out["hold_days"] = out[ex_col].astype(int) - out["buy_ti"].astype(int)
    return out


def eval_split_d15(
    df: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rk_col: str = "score",
    bps_list: tuple[int, ...] = (50, 80),
    periods: list[tuple[str, str, str, bool]] = IS_ONLY_PERIODS,
) -> dict[str, Any]:
    """Compute full D15 metrics (S1 sequential, Date-EW, daily MTM Sharpe/Calmar/MDD, excess vs CSI300/CSI1000, ex3, ex5)."""
    dates, csi300_c, csi1000_c = d["dates"], d["csi300_c"], d["csi1000_c"]
    if df.empty:
        return {"empty": True}
    work = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"])].copy()
    if work.empty:
        return {"empty": True}
    if rk_col not in work.columns:
        work[rk_col] = -work["cand_amt_wan"].fillna(5000.0) * 1e-5

    out: dict[str, Any] = {
        "n_raw": int(len(work)),
        "med_amt_wan": round(float(work["cand_amt_wan"].median()), 1) if "cand_amt_wan" in work else 0.0,
        "med_fmv_yi": round(float(work["float_mv_yi"].median()), 1) if "float_mv_yi" in work else 0.0,
    }
    for bps in bps_list:
        cost = bps / 10000.0
        bkey = f"{bps}bps"
        out[bkey] = {}
        for pn, lo, hi, ex924 in periods:
            csi300_m = idx_period_mult(dates, csi300_c, lo, hi, ex924)
            csi1000_m = idx_period_mult(dates, csi1000_c, lo, hi, ex924)
            sub = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)].copy()
            if ex924:
                sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
            if sub.empty:
                out[bkey][pn] = {"n_cand": 0, "ew_days": 0, "s1_n": 0, "s1_mult": 1.0}
                continue
            sub["net"] = (1.0 + sub[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
            sub = sub.sort_values(["buy_ti", rk_col], ascending=[True, False])
            top1 = sub.groupby("buy_ti", sort=True).head(1)
            ew_n = top1["net"].to_numpy(float)
            ew_mult = float(np.prod(1.0 + ew_n))
            ew_ex3 = float(np.prod(1.0 + np.sort(ew_n)[:-3])) if len(ew_n) > 3 else 1.0

            s1_df = select_s1_trades(sub, ret_col, ex_col, rk_col=rk_col, bps=bps, lo=lo, hi=hi, ex924=ex924)
            s1_na = s1_df["net"].to_numpy(float) if not s1_df.empty else np.array([], dtype=float)
            s1_mult = float(np.prod(1.0 + s1_na)) if len(s1_na) else 1.0
            s1_ex3 = float(np.prod(1.0 + np.sort(s1_na)[:-3])) if len(s1_na) > 3 else 1.0
            s1_ex5 = float(np.prod(1.0 + np.sort(s1_na)[:-5])) if len(s1_na) > 5 else 1.0

            dr_mtm, util_pct = build_daily_mtm_s1(s1_df, d, ret_col, ex_col, bps, lo, hi, ex924=ex924)
            n_td = max(1, len(dr_mtm))
            mtm_nav = float(np.prod(1.0 + dr_mtm)) if len(dr_mtm) else 1.0
            mtm_mdd = calc_mdd(dr_mtm)
            ann_pct = (mtm_nav ** (242.0 / n_td) - 1.0) * 100.0 if mtm_nav > 0 else -99.0
            sd = float(np.std(dr_mtm, ddof=1)) if len(dr_mtm) > 1 else 0.0
            sharpe = float(np.mean(dr_mtm) / sd * np.sqrt(242.0)) if sd > 1e-12 else 0.0
            calmar = ann_pct / max(mtm_mdd, 1e-6)

            out[bkey][pn] = {
                "n_cand": int(len(sub)),
                "ew_days": int(len(ew_n)),
                "ew_net_mean_pct": round(float(ew_n.mean()) * 100.0, 2),
                "ew_wr_pct": round(float((ew_n > 0).mean()) * 100.0, 1),
                "ew_plr": calc_plr(ew_n),
                "ew_mult": round(ew_mult, 4),
                "ew_ex3_mult": round(ew_ex3, 4),
                "s1_n": int(len(s1_na)),
                "s1_net_mean_pct": round(float(s1_na.mean()) * 100.0, 2) if len(s1_na) else 0.0,
                "s1_med_pct": round(float(np.median(s1_na)) * 100.0, 2) if len(s1_na) else 0.0,
                "s1_wr_pct": round(float((s1_na > 0).mean()) * 100.0, 1) if len(s1_na) else 0.0,
                "s1_plr": calc_plr(s1_na),
                "s1_mult": round(s1_mult, 4),
                "s1_ex3_mult": round(s1_ex3, 4),
                "s1_ex5_mult": round(s1_ex5, 4),
                "s1_trade_mdd_pct": round(calc_mdd(s1_na), 2),
                "s1_mtm_mdd_pct": round(mtm_mdd, 2),
                "s1_ann_pct": round(ann_pct, 2),
                "s1_sharpe": round(sharpe, 3),
                "s1_calmar": round(calmar, 2),
                "s1_avg_hold": round(float(s1_df["hold_days"].mean()), 2) if not s1_df.empty else 0.0,
                "util_pct": util_pct,
                "excess_csi300_pp": round((s1_mult - csi300_m) * 100.0, 2),
                "excess_csi1000_pp": round((s1_mult - csi1000_m) * 100.0, 2),
                "csi300_pct": round((csi300_m - 1.0) * 100.0, 2),
                "csi1000_pct": round((csi1000_m - 1.0) * 100.0, 2),
                "med_amt_wan": round(float(s1_df["cand_amt_wan"].median()), 1) if (not s1_df.empty and "cand_amt_wan" in s1_df) else 0.0,
            }
    return out
