#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Performance, CSI 300 excess, daily return efficiency, and concentration robustness metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (
    ("IS", "2021-01-04", "2024-12-31"),
    ("OOS", "2025-01-01", "2026-11-27"),
    ("5Y", "2022-01-01", "2026-11-27"),
)


def compute_window_metrics(
    dates: np.ndarray,
    c3c: np.ndarray,
    daily_ret: np.ndarray,
    held_frac: np.ndarray,
    trades_df: pd.DataFrame,
    d_lo: str,
    d_hi: str,
    is_dual: bool = False,
) -> dict:
    c3_ret = np.zeros(len(dates), dtype=np.float64)
    c3_ret[1:] = c3c[1:] / c3c[:-1] - 1.0

    mask = (dates >= d_lo) & (dates <= d_hi)
    p = daily_ret[mask]
    c = c3_ret[mask].copy()
    if d_lo == "2021-01-04" and len(c) > 0:
        c[0] = 0.0
    h = held_frac[mask]

    nav = np.cumprod(1.0 + p)
    cnav = np.cumprod(1.0 + c)
    mult = float(nav[-1])
    cmult = float(cnav[-1])
    ret_pct = (mult - 1.0) * 100.0
    c3_pct = (cmult - 1.0) * 100.0
    excess_pct = ret_pct - c3_pct

    yrs = max(len(p) / 242.0, 1e-6)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    c3_cagr = (cmult ** (1.0 / yrs) - 1.0) * 100.0 if cmult > 0 else -100.0

    pk = np.maximum.accumulate(np.r_[1.0, nav])
    mdd = float(np.min(np.r_[1.0, nav] / np.maximum(pk, 1e-12) - 1.0)) * 100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-6 else (99.0 if cagr > 0 else 0.0)
    sd = float(np.std(p))
    sharpe = (float(np.mean(p)) / sd) * np.sqrt(242.0) if sd > 1e-9 else 0.0

    skip0 = 1 if d_lo == "2021-01-04" else 0
    h_eff = h[skip0:]
    util_pct = float(np.mean(h_eff) * 100.0) if len(h_eff) else 0.0
    active_cap_days = float(np.sum(h_eff))
    port_bps_per_active_day = ((mult ** (1.0 / active_cap_days) - 1.0) * 10000.0) if (active_cap_days > 0 and mult > 0) else 0.0

    sub = trades_df[(trades_df["signal_date"] >= d_lo) & (trades_df["signal_date"] <= d_hi)] if not trades_df.empty else trades_df
    n_tr = int(len(sub))
    if n_tr > 0:
        ra = sub["ret"].to_numpy(dtype=np.float64)
        hd = sub["hold_days"].to_numpy(dtype=np.float64)
        wr = float(np.mean(ra > 0) * 100.0)
        mean_r = float(np.mean(ra) * 100.0)
        med_r = float(np.median(ra) * 100.0)
        avg_h = float(np.mean(hd))
        sum_h = float(np.sum(hd))
        trade_bps_day = float(np.sum(ra) / max(sum_h, 1.0) * 10000.0)
        sr = np.sort(ra)
        w_slot = 0.5 if is_dual else 1.0
        ex1_mult = mult / max(0.05, 1.0 + w_slot * float(sr[-1])) if n_tr >= 1 else mult
        ex2_mult = ex1_mult / max(0.05, 1.0 + w_slot * float(sr[-2])) if n_tr >= 2 else ex1_mult
        top1_ret_pct = float(sr[-1] * 100.0)
        if not is_dual and mult > 1.0 and n_tr > 0:
            tot_log = float(np.sum(np.log1p(np.maximum(ra, -0.999))))
            top1_log_share = float(np.log1p(max(sr[-1], -0.999)) / tot_log * 100.0) if tot_log > 1e-6 else 0.0
        else:
            top1_log_share = None
        cur_l, max_l = 0, 0
        for v in ra:
            if v <= 0:
                cur_l += 1
                max_l = max(max_l, cur_l)
            else:
                cur_l = 0
        orig_s = sub["orig_strat"].astype(str)
        n_s1 = int((orig_s == "S1").sum())
        n_s2 = int((orig_s == "S2").sum())
        n_s3 = int((orig_s == "S3").sum())
        s1_mr = float(sub[orig_s == "S1"]["ret"].mean() * 100.0) if n_s1 > 0 else None
        s2_mr = float(sub[orig_s == "S2"]["ret"].mean() * 100.0) if n_s2 > 0 else None
        s3_mr = float(sub[orig_s == "S3"]["ret"].mean() * 100.0) if n_s3 > 0 else None
    else:
        wr = mean_r = med_r = avg_h = trade_bps_day = top1_ret_pct = None
        ex1_mult = ex2_mult = 1.0
        top1_log_share = None
        max_l = 0
        n_s1 = n_s2 = n_s3 = 0
        s1_mr = s2_mr = s3_mr = None

    return {
        "n_trades": n_tr, "n_s1": n_s1, "n_s2": n_s2, "n_s3": n_s3,
        "s1_mean_ret_pct": round(s1_mr, 2) if s1_mr is not None else None,
        "s2_mean_ret_pct": round(s2_mr, 2) if s2_mr is not None else None,
        "s3_mean_ret_pct": round(s3_mr, 2) if s3_mr is not None else None,
        "win_rate_pct": round(wr, 1) if wr is not None else None,
        "mean_ret_pct": round(mean_r, 2) if mean_r is not None else None,
        "med_ret_pct": round(med_r, 2) if med_r is not None else None,
        "avg_hold_days": round(avg_h, 1) if avg_h is not None else None,
        "trade_bps_per_day": round(trade_bps_day, 1) if trade_bps_day is not None else None,
        "port_bps_per_active_day": round(port_bps_per_active_day, 1),
        "mult": round(mult, 3),
        "ret_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "csi300_ret_pct": round(c3_pct, 2),
        "excess_csi300_pct": round(excess_pct, 2),
        "excess_cagr_pct": round(cagr - c3_cagr, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "util_pct": round(util_pct, 1),
        "max_consec_losses": int(max_l),
        "top1_trade_ret_pct": round(top1_ret_pct, 2) if top1_ret_pct is not None else None,
        "ex_top1_mult": round(ex1_mult, 3),
        "ex_top2_mult": round(ex2_mult, 3),
        "top1_log_share_pct": round(top1_log_share, 1) if top1_log_share is not None else None,
    }


def eval_all_windows(env, res: dict, is_dual: bool = False) -> dict:
    out = {}
    for wname, lo, hi in WINDOWS:
        out[wname] = compute_window_metrics(
            env.dates, env.c3c, res["daily_ret"], res["held_frac"], res["trades"], lo, hi, is_dual=is_dual,
        )
    out["full_util_pct"] = res["util_pct"]
    if is_dual and "daily_ret_norebal" in res:
        for wname, lo, hi in WINDOWS:
            nr = compute_window_metrics(
                env.dates, env.c3c, res["daily_ret_norebal"], res["held_frac"], res["trades"], lo, hi, is_dual=True,
            )
            out[f"{wname}_norebal_mult"] = nr["mult"]
            out[f"{wname}_norebal_mdd"] = nr["mdd_pct"]
            out[f"{wname}_norebal_calmar"] = nr["calmar"]
    return out
