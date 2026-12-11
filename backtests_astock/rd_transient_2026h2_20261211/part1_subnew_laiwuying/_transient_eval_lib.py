#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_transient_eval_lib.py — Strict 2026H2 transient strategy evaluator & PASS gate."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

H2_LO, H2_HI = "2026-07-01", "2026-12-10"
MONTHS_2026H2 = [
    ("2026-07", "2026-07-01", "2026-07-31"),
    ("2026-08", "2026-08-01", "2026-08-31"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-31"),
    ("2026-11", "2026-11-01", "2026-11-30"),
    ("2026-12", "2026-12-01", "2026-12-10"),
]
REGIME_EPOCHS = [
    ("2026H2", "2026-07-01", "2026-12-10"),
    ("R2M", "2026-10-10", "2026-12-10"),
    ("R1M", "2026-11-10", "2026-12-10"),
    ("2026H1", "2026-01-01", "2026-06-30"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("Y21_24", "2021-01-04", "2024-12-31"),
]


def calc_hs300_mult(hs300_map: dict[str, float], cal_ep: list[str], is_ret_map: bool = False) -> float:
    if not cal_ep:
        return 1.0
    if is_ret_map:
        return float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal_ep]))
    ks = sorted(hs300_map.keys())
    prev = {ks[i]: ks[i - 1] for i in range(1, len(ks))}
    arr = [hs300_map[d] / hs300_map[prev[d]] - 1.0 if prev.get(d) in hs300_map and d in hs300_map and hs300_map[prev[d]] > 0 else 0.0 for d in cal_ep]
    return float(np.prod(1.0 + np.array(arr, dtype=np.float64)))


def pick_1slot_fifo(df: pd.DataFrame, cal_ep: list[str]) -> pd.DataFrame:
    if df.empty or not cal_ep:
        return df.iloc[0:0].copy()
    cal_set = set(cal_ep)
    sub = df[df["buy_date"].isin(cal_set) & df["exit_date"].isin(cal_set)].copy()
    if sub.empty:
        return sub
    if "tie_amt" not in sub.columns:
        sub["tie_amt"] = 0.0
    if "tie_score" not in sub.columns:
        sub["tie_score"] = 0.0
    sub = sub.sort_values(
        ["buy_date", "buy_hhmm", "tie_score", "tie_amt", "fill_px"],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    )
    picked = []
    cur_ed, cur_eh = "", 0
    for r in sub.to_dict("records"):
        bd, bh = str(r["buy_date"]), int(r["buy_hhmm"])
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            picked.append(r)
            cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
    return pd.DataFrame(picked)


def build_1slot_mtm_series(
    picked: pd.DataFrame, cal_ep: list[str], daily_idx: dict[str, dict[str, Any]], fee_bps: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    f_day = np.ones(len(cal_ep), dtype=np.float64)
    if picked.empty or not cal_ep:
        return f_day - 1.0, picked.copy()
    d2i_cal = {d: i for i, d in enumerate(cal_ep)}
    fee_mult = 1.0 - fee_bps / 10000.0
    p_df = picked.copy()
    p_df["net_ret"] = (1.0 + p_df["gross_ret"].to_numpy(np.float64)) * fee_mult - 1.0

    for r in p_df.itertuples(index=False):
        i0, i1 = d2i_cal[str(r.buy_date)], d2i_cal[str(r.exit_date)]
        net_mult = 1.0 + float(r.net_ret)
        if i0 == i1:
            f_day[i0] *= net_mult
            continue
        dc = daily_idx[str(r.code6)]
        b0 = dc["d2i"][str(r.buy_date)]
        buy_adj = float(r.fill_px) / float(dc["qfq"][b0])
        ac0 = float(dc["ac"][b0])
        m0 = ac0 / buy_adj if buy_adj > 0 else 1.0
        f_day[i0] *= m0
        cum, prev_ac = m0, ac0
        for idx in range(i0 + 1, i1):
            di = dc["d2i"].get(cal_ep[idx], -1)
            cur_ac = float(dc["ac"][di]) if di >= 0 and dc["ac"][di] > 0 else prev_ac
            step_m = cur_ac / prev_ac if prev_ac > 0 else 1.0
            f_day[idx] *= step_m
            cum *= step_m
            prev_ac = cur_ac
        f_day[i1] *= (net_mult / max(cum, 1e-12))
    return f_day - 1.0, p_df


def _slice_stats(p80: pd.DataFrame, sub_all: pd.DataFrame, dr80: np.ndarray, cal_ep: list[str], lo: str, hi: str) -> dict[str, Any]:
    idx_m = [i for i, d in enumerate(cal_ep) if lo <= d <= hi]
    mtm_nav = float(np.prod(1.0 + dr80[idx_m])) if idx_m else 1.0
    tr = p80[(p80["buy_date"] >= lo) & (p80["buy_date"] <= hi)] if not p80.empty else p80
    sa = sub_all[(sub_all["buy_date"] >= lo) & (sub_all["buy_date"] <= hi)] if not sub_all.empty else sub_all
    n_s1 = int(len(tr))
    r_s1 = tr["net_ret"].to_numpy(np.float64) if n_s1 else np.zeros(0)
    dew_n = int(len(sa))
    if dew_n:
        g_nr = (1.0 + sa["gross_ret"].to_numpy(np.float64)) * (1.0 - 0.0080) - 1.0
        sa_t = sa.assign(_nr80=g_nr).groupby("buy_date")["_nr80"].mean()
        dew_mean = float(sa_t.mean() * 100.0)
        dew_prod = float(np.prod(1.0 + sa_t.to_numpy(np.float64)))
        dew_wr = float((g_nr > 0).mean() * 100.0)
    else:
        dew_mean, dew_prod, dew_wr = np.nan, 1.0, np.nan
    return {
        "mtm_nav80x": round(mtm_nav, 4),
        "s1_n": n_s1,
        "s1_wr%": round(float((r_s1 > 0).mean() * 100.0), 1) if n_s1 else np.nan,
        "s1_avg80%": round(float(r_s1.mean() * 100.0), 2) if n_s1 else np.nan,
        "s1_tr_prod80x": round(float(np.prod(1.0 + r_s1)), 4) if n_s1 else 1.0,
        "dew_n": dew_n,
        "dew_wr%": round(dew_wr, 1) if np.isfinite(dew_wr) else np.nan,
        "dew_mean80%": round(dew_mean, 2) if np.isfinite(dew_mean) else np.nan,
        "dew_prod80x": round(dew_prod, 4),
    }


def eval_single_window(
    cands: pd.DataFrame, cal_full: list[str], hs300_map: dict[str, float],
    daily_idx: dict[str, dict[str, Any]], lo: str, hi: str, is_ret_map: bool = False,
) -> dict[str, Any]:
    cal_ep = [d for d in cal_full if lo <= d <= hi]
    if not cal_ep:
        return {"s1_n": 0, "s1_nav80x": 1.0, "s1_nav120x": 1.0, "c300_x": 1.0}
    c300_x = calc_hs300_mult(hs300_map, cal_ep, is_ret_map=is_ret_map)
    sub = cands[(cands["buy_date"] >= lo) & (cands["buy_date"] <= hi)].copy() if not cands.empty else pd.DataFrame()
    if sub.empty:
        return {
            "dew_n": 0, "dew_days": 0, "dew80_mean%": np.nan, "dew80_x": 1.0,
            "s1_n": 0, "s1_wr%": np.nan, "s1_avg80%": np.nan, "s1_plr": 0.0, "s1_bl7%": np.nan,
            "s1_nav80x": 1.0, "s1_mdd80%": 0.0, "s1_nav120x": 1.0, "s1_avg120%": np.nan,
            "c300_x": round(c300_x, 4), "s1_geo_ex300_x": round(1.0 / max(c300_x, 1e-9), 3),
            "stripTop1_tr_80x": 1.0, "stripTop3_tr_80x": 1.0,
            "stripTop1_ipo_80x": 1.0, "stripTop3_ipo_80x": 1.0, "top1_code": "",
        }
    g_raw = sub["gross_ret"].to_numpy(np.float64)
    sub["_nr80"] = (1.0 + g_raw) * (1.0 - 0.0080) - 1.0
    dg = sub.groupby("buy_date")["_nr80"].mean()
    picked = pick_1slot_fifo(sub, cal_ep)
    if picked.empty:
        return {
            "dew_n": int(len(sub)), "dew_days": int(len(dg)),
            "dew80_mean%": round(float(dg.mean() * 100.0), 2), "dew80_x": round(float(np.prod(1.0 + dg.to_numpy(float))), 4),
            "s1_n": 0, "s1_wr%": np.nan, "s1_avg80%": np.nan, "s1_plr": 0.0, "s1_bl7%": np.nan,
            "s1_nav80x": 1.0, "s1_mdd80%": 0.0, "s1_nav120x": 1.0, "s1_avg120%": np.nan,
            "c300_x": round(c300_x, 4), "s1_geo_ex300_x": round(1.0 / max(c300_x, 1e-9), 3),
            "stripTop1_tr_80x": 1.0, "stripTop3_tr_80x": 1.0,
            "stripTop1_ipo_80x": 1.0, "stripTop3_ipo_80x": 1.0, "top1_code": "",
        }
    dr80, p80 = build_1slot_mtm_series(picked, cal_ep, daily_idx, 80.0)
    nav_c = np.cumprod(1.0 + dr80)
    nav80_x = float(nav_c[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav_c]))[1:]
    mdd80 = float(np.min(nav_c / pk - 1.0) * 100.0)
    r80 = p80["net_ret"].to_numpy(np.float64)
    r120 = (1.0 + p80["gross_ret"].to_numpy(np.float64)) * (1.0 - 0.0120) - 1.0
    w, l = r80[r80 > 0], r80[r80 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
    sr = np.sort(r80)
    st1_tr = float(np.prod(1.0 + sr[:-1])) if len(sr) > 1 else 1.0
    st3_tr = float(np.prod(1.0 + sr[:-3])) if len(sr) > 3 else 1.0
    ic = p80.groupby("code6")["net_ret"].apply(lambda s: float(np.prod(1.0 + s) - 1.0)).sort_values(ascending=False)
    t1_c = ic.index[0] if len(ic) >= 1 else ""
    t3_c = set(ic.index[:3])
    st1_ip = float(np.prod(1.0 + p80.loc[p80["code6"] != t1_c, "net_ret"].to_numpy(float))) if len(ic) > 1 else 1.0
    st3_ip = float(np.prod(1.0 + p80.loc[~p80["code6"].isin(t3_c), "net_ret"].to_numpy(float))) if len(ic) > 3 else 1.0
    return {
        "dew_n": int(len(sub)), "dew_days": int(len(dg)),
        "dew80_mean%": round(float(dg.mean() * 100.0), 2), "dew80_x": round(float(np.prod(1.0 + dg.to_numpy(float))), 4),
        "s1_n": int(len(r80)), "s1_wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "s1_avg80%": round(float(r80.mean() * 100.0), 2), "s1_plr": round(plr, 2),
        "s1_bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "s1_nav80x": round(nav80_x, 4), "s1_mdd80%": round(mdd80, 2),
        "s1_nav120x": round(float(np.prod(1.0 + r120)), 4), "s1_avg120%": round(float(r120.mean() * 100.0), 2),
        "c300_x": round(c300_x, 4), "s1_geo_ex300_x": round(nav80_x / max(c300_x, 1e-9), 3),
        "stripTop1_tr_80x": round(st1_tr, 4), "stripTop3_tr_80x": round(st3_tr, 4),
        "stripTop1_ipo_80x": round(st1_ip, 4), "stripTop3_ipo_80x": round(st3_ip, 4),
        "top1_code": f"{t1_c}({ic.iloc[0]*100:+.1f}%)" if t1_c else "",
    }


def _check_subwin_pass(w: dict[str, Any], min_s1_n: int, min_dew_n: int, min_80: float, min_120: float, min_st1: float) -> bool:
    if not ((w["dew_n"] >= min_dew_n) or (w["s1_n"] >= min_s1_n)):
        return False
    if w["s1_nav80x"] < min_80 or w["s1_nav120x"] < min_120 or w["s1_nav80x"] <= w["c300_x"]:
        return False
    return (
        w["stripTop1_tr_80x"] >= min_st1 and w["stripTop3_tr_80x"] > 1.00
        and w["stripTop1_ipo_80x"] >= min_st1 and w["stripTop3_ipo_80x"] > 1.00
    )


def evaluate_transient_candidate(
    cands: pd.DataFrame, cal_full: list[str], hs300_map: dict[str, float],
    daily_idx: dict[str, dict[str, Any]], is_ret_map: bool = False,
) -> dict[str, Any]:
    h2 = eval_single_window(cands, cal_full, hs300_map, daily_idx, H2_LO, H2_HI, is_ret_map=is_ret_map)
    s09 = eval_single_window(cands, cal_full, hs300_map, daily_idx, "2026-09-01", H2_HI, is_ret_map=is_ret_map)
    s10 = eval_single_window(cands, cal_full, hs300_map, daily_idx, "2026-10-01", H2_HI, is_ret_map=is_ret_map)
    s11 = eval_single_window(cands, cal_full, hs300_map, daily_idx, "2026-11-01", H2_HI, is_ret_map=is_ret_map)
    h1 = eval_single_window(cands, cal_full, hs300_map, daily_idx, "2026-01-01", "2026-06-30", is_ret_map=is_ret_map)
    y25 = eval_single_window(cands, cal_full, hs300_map, daily_idx, "2025-01-01", "2025-12-31", is_ret_map=is_ret_map)
    y21_24 = eval_single_window(cands, cal_full, hs300_map, daily_idx, "2021-01-04", "2024-12-31", is_ret_map=is_ret_map)

    cal_h2 = [d for d in cal_full if H2_LO <= d <= H2_HI]
    sub_h2 = cands[(cands["buy_date"] >= H2_LO) & (cands["buy_date"] <= H2_HI)].copy() if not cands.empty else pd.DataFrame()
    picked_h2 = pick_1slot_fifo(sub_h2, cal_h2)
    dr80, p80 = build_1slot_mtm_series(picked_h2, cal_h2, daily_idx, 80.0)

    monthly: dict[str, dict[str, Any]] = {}
    win_months_mtm, win_months_dew = 0, 0
    for ym, mlo, mhi in MONTHS_2026H2:
        ms = _slice_stats(p80, sub_h2, dr80, cal_h2, mlo, mhi)
        monthly[ym] = ms
        if ms["mtm_nav80x"] > 1.0001:
            win_months_mtm += 1
        if np.isfinite(ms["dew_mean80%"]) and ms["dew_mean80%"] > 0.0:
            win_months_dew += 1

    r2m = _slice_stats(p80, sub_h2, dr80, cal_h2, "2026-10-10", "2026-12-10")
    r1m = _slice_stats(p80, sub_h2, dr80, cal_h2, "2026-11-10", "2026-12-10")

    r2m_alive = (r2m["s1_n"] > 0 and r2m["s1_avg80%"] > 0.0) or (r2m["dew_n"] > 0 and r2m["dew_mean80%"] > 0.0)
    r1m_alive = (r1m["s1_n"] > 0 and r1m["s1_avg80%"] > 0.0) or (r1m["dew_n"] > 0 and r1m["dew_mean80%"] > 0.0)
    pass_h2 = _check_subwin_pass(h2, 12, 15, 1.50, 1.35, 1.30) and (win_months_mtm >= 4) and r2m_alive and r1m_alive
    pass_s09 = _check_subwin_pass(s09, 10, 12, 1.30, 1.20, 1.15) and r1m_alive and (monthly["2026-09"]["mtm_nav80x"] > 1.0 or s09["s1_n"] >= 10)
    pass_s10 = _check_subwin_pass(s10, 8, 10, 1.25, 1.18, 1.10) and r1m_alive
    pass_s11 = _check_subwin_pass(s11, 5, 6, 1.15, 1.10, 1.02) and r1m_alive

    any_pre_pass = pass_h2 or pass_s09 or pass_s10 or pass_s11
    near_pass = (
        any_pre_pass
        or (h2["s1_nav80x"] >= 1.25 and h2["s1_n"] >= 8)
        or (s09["s1_nav80x"] >= 1.20 and s09["s1_n"] >= 8)
        or (s10["s1_nav80x"] >= 1.18 and s10["s1_n"] >= 6)
        or (s11["s1_nav80x"] >= 1.12 and s11["s1_n"] >= 4)
    )

    return {
        "h2": h2, "s09": s09, "s10": s10, "s11": s11,
        "r2m": r2m, "r1m": r1m, "monthly": monthly,
        "h1": h1, "y25": y25, "y21_24": y21_24,
        "win_months_mtm": win_months_mtm, "win_months_dew": win_months_dew,
        "gates": {
            "pass_h2": pass_h2, "pass_s09": pass_s09, "pass_s10": pass_s10, "pass_s11": pass_s11,
            "r2m_alive": r2m_alive, "r1m_alive": r1m_alive,
            "pre_pass": any_pre_pass, "near_pass": near_pass,
        },
        "picked_h2": p80,
    }


def eval_transient_fast_h2(
    cands: pd.DataFrame, cal_full: list[str], hs300_map: dict[str, float],
    daily_idx: dict[str, dict[str, Any]], is_ret_map: bool = False,
) -> dict[str, Any]:
    sub26 = cands[cands["buy_date"] >= H2_LO] if not cands.empty else cands
    h2 = eval_single_window(sub26, cal_full, hs300_map, daily_idx, H2_LO, H2_HI, is_ret_map=is_ret_map)
    s09 = eval_single_window(sub26, cal_full, hs300_map, daily_idx, "2026-09-01", H2_HI, is_ret_map=is_ret_map)
    s10 = eval_single_window(sub26, cal_full, hs300_map, daily_idx, "2026-10-01", H2_HI, is_ret_map=is_ret_map)
    s11 = eval_single_window(sub26, cal_full, hs300_map, daily_idx, "2026-11-01", H2_HI, is_ret_map=is_ret_map)
    cal_h2 = [d for d in cal_full if H2_LO <= d <= H2_HI]
    picked_h2 = pick_1slot_fifo(sub26, cal_h2)
    dr80, p80 = build_1slot_mtm_series(picked_h2, cal_h2, daily_idx, 80.0)
    monthly = {}
    win_m_mtm, win_m_dew = 0, 0
    for ym, mlo, mhi in MONTHS_2026H2:
        ms = _slice_stats(p80, sub26, dr80, cal_h2, mlo, mhi)
        monthly[ym] = ms
        if ms["mtm_nav80x"] > 1.0001:
            win_m_mtm += 1
        if np.isfinite(ms["dew_mean80%"]) and ms["dew_mean80%"] > 0.0:
            win_m_dew += 1
    r2m = _slice_stats(p80, sub26, dr80, cal_h2, "2026-10-10", "2026-12-10")
    r1m = _slice_stats(p80, sub26, dr80, cal_h2, "2026-11-10", "2026-12-10")
    r2m_alive = (r2m["s1_n"] > 0 and r2m["s1_avg80%"] > 0.0) or (r2m["dew_n"] > 0 and r2m["dew_mean80%"] > 0.0)
    r1m_alive = (r1m["s1_n"] > 0 and r1m["s1_avg80%"] > 0.0) or (r1m["dew_n"] > 0 and r1m["dew_mean80%"] > 0.0)
    pass_h2 = _check_subwin_pass(h2, 12, 15, 1.50, 1.35, 1.30) and (win_m_mtm >= 4) and r2m_alive and r1m_alive
    pass_s09 = _check_subwin_pass(s09, 10, 12, 1.30, 1.20, 1.15) and r1m_alive and (monthly["2026-09"]["mtm_nav80x"] > 1.0 or s09["s1_n"] >= 10)
    pass_s10 = _check_subwin_pass(s10, 8, 10, 1.25, 1.18, 1.10) and r1m_alive
    pass_s11 = _check_subwin_pass(s11, 5, 6, 1.15, 1.10, 1.02) and r1m_alive
    any_p = pass_h2 or pass_s09 or pass_s10 or pass_s11
    near_p = any_p or (h2["s1_nav80x"] >= 1.25 and h2["s1_n"] >= 8) or (s09["s1_nav80x"] >= 1.20 and s09["s1_n"] >= 8) or (s10["s1_nav80x"] >= 1.18 and s10["s1_n"] >= 6) or (s11["s1_nav80x"] >= 1.12 and s11["s1_n"] >= 4)
    return {
        "h2": h2, "s09": s09, "s10": s10, "s11": s11, "r2m": r2m, "r1m": r1m, "monthly": monthly,
        "win_months_mtm": win_m_mtm, "win_months_dew": win_m_dew,
        "gates": {"pass_h2": pass_h2, "pass_s09": pass_s09, "pass_s10": pass_s10, "pass_s11": pass_s11, "r2m_alive": r2m_alive, "r1m_alive": r1m_alive, "pre_pass": any_p, "near_pass": near_p},
    }
