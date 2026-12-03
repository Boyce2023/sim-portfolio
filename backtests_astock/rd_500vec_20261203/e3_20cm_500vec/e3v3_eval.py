#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v3_eval.py — Strict 3-way split & D15 portfolio evaluation library for E3 20cm 500+ Vectors.
Splits:
  - IS: 2020-08-24 .. 2023-12-31
  - VAL: 2024-01-01 .. 2025-06-30 (ex 2024-09-24..2024-10-10)
  - VAULT: 2025-07-01 .. 2026-12-01 (LOCKED until final one-shot unboxing!)
Zero yfinance (D12).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EX924_LO = "2024-09-24"
EX924_HI = "2024-10-10"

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
    trades: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str,
    bps: int, lo: str, hi: str, ex924: bool = False,
) -> tuple[np.ndarray, float]:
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
    active_days = 0
    for r in trades.itertuples(index=False):
        bti, eti, jj = int(r.buy_ti), int(getattr(r, ex_col)), int(r.j)
        p_in = float(ac[bti, jj])
        if not (np.isfinite(p_in) and p_in > 0):
            continue
        p_ex = p_in * (1.0 + float(getattr(r, ret_col)))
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
    return dr, round(active_days / max(1, len(cal_idx)) * 100.0, 2)


def select_s1_trades(
    df: pd.DataFrame, ret_col: str, ex_col: str, rk_col: str = "score",
    bps: int = 50, lo: str = "2020-08-24", hi: str = "2026-12-01", ex924: bool = False,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    sub = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"]) & (df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    if ex924:
        sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
    if sub.empty:
        return pd.DataFrame()
    if rk_col not in sub.columns:
        sub[rk_col] = -sub["cand_amt_wan"].fillna(5000.0) * 1e-5
    sub = sub.sort_values(["buy_ti", rk_col], ascending=[True, False]).groupby("buy_ti", sort=True).head(1)
    cost = bps / 10000.0
    kept, free_ti = [], -1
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
    df: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str,
    rk_col: str = "score", bps_list: tuple[int, ...] = (50, 80),
    periods: list[tuple[str, str, str, bool]] = ALL_PERIODS,
) -> dict[str, Any]:
    dates, csi300_c, csi1000_c = d["dates"], d["csi300_c"], d["csi1000_c"]
    out: dict[str, Any] = {}
    for bps in bps_list:
        cost = bps / 10000.0
        b_res: dict[str, Any] = {}
        for pname, lo, hi, ex924 in periods:
            csi300_m = idx_period_mult(dates, csi300_c, lo, hi, ex924)
            csi1000_m = idx_period_mult(dates, csi1000_c, lo, hi, ex924)
            sub = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"]) & (df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
            if ex924:
                sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
            if sub.empty:
                b_res[pname] = {
                    "n_cand": 0, "n_ew_days": 0, "ew_mult": 1.0, "ew_mean_pct": 0.0, "ew_wr_pct": 0.0,
                    "n_s1": 0, "s1_mult": 1.0, "s1_ex3_mult": 1.0, "s1_ex5_mult": 1.0,
                    "s1_mean_pct": 0.0, "s1_med_pct": 0.0, "s1_wr_pct": 0.0, "s1_plr": 0.0,
                    "s1_avg_hold": 0.0, "mtm_mdd_pct": 0.0, "mtm_ann_pct": 0.0, "mtm_sharpe": 0.0,
                    "mtm_calmar": 0.0, "util_pct": 0.0, "csi300_mult": round(csi300_m, 4),
                    "csi1000_mult": round(csi1000_m, 4),
                    "s1_excess_csi300_pp": round((1.0 - csi300_m) * 100.0, 2),
                    "s1_excess_csi1000_pp": round((1.0 - csi1000_m) * 100.0, 2),
                }
                continue

            sub["net_tmp"] = (1.0 + sub[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
            ew_day = sub.groupby("buy_ti")["net_tmp"].mean().to_numpy(dtype=float)
            ew_mult = float(np.prod(1.0 + ew_day))

            tr_s1 = select_s1_trades(sub, ret_col, ex_col, rk_col=rk_col, bps=bps, lo=lo, hi=hi, ex924=ex924)
            nets = tr_s1["net"].to_numpy(dtype=float) if not tr_s1.empty else np.array([], dtype=float)
            s1_mult = float(np.prod(1.0 + nets)) if len(nets) else 1.0
            ex3 = s1_mult / float(np.prod(1.0 + np.maximum(np.sort(nets)[-3:], 0.0))) if len(nets) > 3 else 1.0
            ex5 = s1_mult / float(np.prod(1.0 + np.maximum(np.sort(nets)[-5:], 0.0))) if len(nets) > 5 else 1.0
            dr, util = build_daily_mtm_s1(tr_s1, d, ret_col, ex_col, bps=bps, lo=lo, hi=hi, ex924=ex924)
            mdd = calc_mdd(dr)
            n_cal = max(1, len(dr))
            ann = (s1_mult ** (242.0 / n_cal) - 1.0) * 100.0 if s1_mult > 0 else -100.0
            sh = float(np.mean(dr) / max(np.std(dr, ddof=1), 1e-12) * np.sqrt(242.0)) if len(dr) > 5 else 0.0

            b_res[pname] = {
                "n_cand": int(len(sub)), "n_ew_days": int(len(ew_day)),
                "ew_mult": round(ew_mult, 4), "ew_mean_pct": round(float(ew_day.mean() * 100.0), 2),
                "ew_wr_pct": round(float((ew_day > 0).mean() * 100.0), 1),
                "n_s1": int(len(nets)), "s1_mult": round(s1_mult, 4), "s1_ex3_mult": round(ex3, 4),
                "s1_ex5_mult": round(ex5, 4), "s1_mean_pct": round(float(nets.mean() * 100.0), 2) if len(nets) else 0.0,
                "s1_med_pct": round(float(np.median(nets) * 100.0), 2) if len(nets) else 0.0,
                "s1_wr_pct": round(float((nets > 0).mean() * 100.0), 1) if len(nets) else 0.0,
                "s1_plr": calc_plr(nets),
                "s1_avg_hold": round(float(tr_s1["hold_days"].mean()), 2) if not tr_s1.empty else 0.0,
                "mtm_mdd_pct": round(mdd, 2), "mtm_ann_pct": round(ann, 2),
                "mtm_sharpe": round(sh, 3), "mtm_calmar": round(ann / max(mdd, 1e-6), 2),
                "util_pct": util, "csi300_mult": round(csi300_m, 4), "csi1000_mult": round(csi1000_m, 4),
                "s1_excess_csi300_pp": round((s1_mult - csi300_m) * 100.0, 2),
                "s1_excess_csi1000_pp": round((s1_mult - csi1000_m) * 100.0, 2),
            }
        out[f"{bps}bps"] = b_res
    return out


def eval_kslot_mtm(
    df: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str, rk_col: str,
    bps: int = 50, k_slots: int = 2, periods: list[tuple[str, str, str, bool]] = ALL_PERIODS,
) -> dict[str, Any]:
    dates, ac, ht = d["dates"], d["adj_close"], d["has_trade"]
    csi300_c, csi1000_c = d["csi300_c"], d["csi1000_c"]
    work = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"])].sort_values(["buy_ti", rk_col], ascending=[True, False]).copy()
    cost = bps / 10000.0
    c_buy = 1.0 - (bps / 20000.0)
    c_sell = (1.0 - cost) / c_buy
    wt = 1.0 / float(k_slots)
    out: dict[str, Any] = {}

    for pn, lo, hi, ex924 in periods:
        csi300_m = idx_period_mult(dates, csi300_c, lo, hi, ex924)
        csi1000_m = idx_period_mult(dates, csi1000_c, lo, hi, ex924)
        sub = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)].copy()
        if ex924:
            sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
        mask = (dates >= lo) & (dates <= hi)
        if ex924:
            mask &= ~((dates >= EX924_LO) & (dates <= EX924_HI))
        cal_idx = np.flatnonzero(mask)
        if sub.empty or len(cal_idx) == 0:
            out[pn] = {"n": 0, "mult": 1.0}
            continue
        ti_to_pos = {int(ti): pos for pos, ti in enumerate(cal_idx)}
        lo_ti, hi_ti = int(cal_idx[0]), int(cal_idx[-1])
        by_ti = {int(k): v for k, v in sub.groupby("buy_ti", sort=True)}
        slot_free = [-1] * k_slots
        slot_pos: list[dict[str, Any] | None] = [None] * k_slots
        dr = np.zeros(len(cal_idx), dtype=float)
        tr_nets: list[float] = []
        for ti_i in range(lo_ti, hi_ti + 1):
            in_cal = ti_i in ti_to_pos
            step_ret = 0.0
            for si in range(k_slots):
                sp = slot_pos[si]
                if sp is not None:
                    jj = sp["j"]
                    if ti_i == sp["ex_ti"]:
                        step_ret += wt * ((sp["p_ex"] / sp["last_px"]) * c_sell - 1.0)
                        tr_nets.append((sp["p_ex"] / sp["p_in"]) * (1.0 - cost) - 1.0)
                        slot_pos[si] = None
                    else:
                        px = float(ac[ti_i, jj]) if (ht[ti_i, jj] and np.isfinite(ac[ti_i, jj])) else sp["last_px"]
                        step_ret += wt * (px / sp["last_px"] - 1.0)
                        sp["last_px"] = px
            if in_cal and ti_i in by_ti:
                grp = by_ti[ti_i]
                row_idx = 0
                for si in range(k_slots):
                    if slot_pos[si] is None and ti_i >= slot_free[si] and row_idx < len(grp):
                        r0 = grp.iloc[row_idx]
                        row_idx += 1
                        jj, ex_i, g = int(r0["j"]), int(r0[ex_col]), float(r0[ret_col])
                        p_in = float(ac[ti_i, jj])
                        if np.isfinite(g) and ex_i > ti_i and np.isfinite(p_in) and p_in > 0:
                            slot_pos[si] = {"buy_ti": ti_i, "ex_ti": ex_i, "j": jj, "p_in": p_in, "p_ex": p_in * (1.0 + g), "last_px": p_in}
                            slot_free[si] = ex_i + 1
                            step_ret += wt * (c_buy - 1.0)
            if in_cal:
                dr[ti_to_pos[ti_i]] = step_ret
        nav_m = float(np.prod(1.0 + dr))
        mdd_m = calc_mdd(dr)
        ann_m = (nav_m ** (242.0 / max(1, len(dr))) - 1.0) * 100.0
        sh_m = float(np.mean(dr) / max(np.std(dr, ddof=1), 1e-12) * np.sqrt(242.0))
        arr = np.asarray(tr_nets, float)
        ex3_m = nav_m / float(np.prod(1.0 + wt * np.maximum(np.sort(arr)[-3:], 0.0))) if len(arr) > 3 else 1.0
        out[pn] = {
            "n": int(len(arr)), "wr_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
            "mean_pct": round(float(arr.mean() * 100.0), 2) if len(arr) else 0.0,
            "med_pct": round(float(np.median(arr) * 100.0), 2) if len(arr) else 0.0,
            "plr": calc_plr(arr), "mult": round(nav_m, 4), "ex3_mult": round(ex3_m, 4),
            "mdd_pct": round(mdd_m, 2), "ann_pct": round(ann_m, 2),
            "sharpe": round(sh_m, 3), "calmar": round(ann_m / max(mdd_m, 1e-6), 2),
            "excess_csi300_pp": round((nav_m - csi300_m) * 100.0, 2),
            "excess_csi1000_pp": round((nav_m - csi1000_m) * 100.0, 2),
        }
    return out

