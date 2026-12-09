#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l50_referee.py — Schedule-Invariant Evaluation Referee for L5.0 Strategy Discovery."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from l50_px_builder import calc_fee_rates, load_l50_px  # noqa: E402

CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
LANDMARK_12 = [
    "2024-09-26", "2025-01-02", "2025-04-11", "2025-06-25",
    "2025-09-05", "2026-01-27", "2026-09-18", "2026-10-26",
    "2026-11-11", "2026-11-18", "2026-11-25", "2026-11-26",
]


def _slice_metrics(dates: np.ndarray, daily_ret: np.ndarray, held: np.ndarray, c300: np.ndarray, trades_df: pd.DataFrame, lo: str, hi: str) -> dict[str, Any]:
    m = (dates >= lo) & (dates <= hi) & ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {"mult": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0, "wr_pct": 0.0, "pnl_ratio": 0.0, "ex300_pct": 0.0, "ex3_mult": 1.0, "n": 0}
    dr = daily_ret[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)
    if not trades_df.empty:
        ed = trades_df["entry_date"].astype(str)
        sub = trades_df[(ed >= lo) & (ed <= hi) & ~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI))]
    else:
        sub = trades_df
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        pos_r, neg_r = rets[rets > 0], rets[rets < 0]
        pnl_r = float(np.mean(pos_r) / abs(np.mean(neg_r))) if (len(pos_r) and len(neg_r)) else (9.99 if len(pos_r) else 0.0)
        ex3 = float(np.prod(np.sort(1.0 + rets)[:-3])) if n > 3 else 1.0
    else:
        wr, pnl_r, ex3 = 0.0, 0.0, 1.0
    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9)) if len(c300) else 1.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0
    return {
        "mult": round(mult, 2), "cagr_pct": round(cagr, 2), "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2), "wr_pct": round(wr, 1), "pnl_ratio": round(pnl_r, 2),
        "ex300_pct": round(ex300, 1), "ex3_mult": round(ex3, 2), "n": n,
    }

def _trace_trade_px(
    px: dict[str, Any], m: int, ent_t: int, i1: int, hb: int, px_in: float, c_buy: float, c_sell: float,
    exit_ret_override: float | None = None, exit_days_override: int | None = None,
) -> tuple[int, np.ndarray, float]:
    """Simulate exact daily MTM returns [ent_t..ex_t] and trade net return for one Top-1 pick."""
    ht, ao, ac_ff, is_zt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["sellable_open"]
    if exit_ret_override is not None and exit_days_override is not None and exit_days_override > 0 and ent_t + exit_days_override <= i1:
        ex_t = ent_t + int(exit_days_override)
        dur = ex_t - ent_t + 1
        d_rets = np.zeros(dur, dtype=np.float64)
        last_ac, prev_eq = px_in, 1.0
        for s in range(dur):
            d = ent_t + s
            if d == ex_t:
                d_rets[s] = (1.0 + float(exit_ret_override)) / prev_eq - 1.0
                break
            cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
            last_ac = cur_ac
            end_eq = cur_ac / (px_in * (1.0 + c_buy))
            d_rets[s] = end_eq / prev_eq - 1.0
            prev_eq = end_eq
        return ex_t, d_rets, float(exit_ret_override)

    ac_roll = ac_ff[max(0, ent_t - 4) : i1 + 1, m]
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1, px_in
    for d in range(ent_t, i1 + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        if d == i1:
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = i1
            break
        if not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + 3):
                win = ac_ff[max(0, d - 4) : d + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                if (not zt_d and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and cur_ac < m5 * 0.998) or (age >= hb):
                    pending = True
    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def _replay_single_slot(traces: dict[int, tuple[int, np.ndarray, float, int]], dates: np.ndarray, c300: np.ndarray, i0: int, i1: int, start_offset: int = 0) -> dict[str, Any]:
    """Replay causal single-slot compounding from `i0 + start_offset` to `i1`."""
    t_start = min(i0 + start_offset, i1 - 1)
    T_w = i1 - t_start + 1
    dr = np.zeros(T_w, dtype=np.float64)
    hf = np.zeros(T_w, dtype=np.float64)
    tr_recs: list[dict[str, Any]] = []
    t = t_start
    while t < i1:
        tr = traces.get(t)
        if tr is None or tr[3] < t_start:
            t += 1
            continue
        ex_t, d_rets, net_r, sig_t = tr
        dur = min(len(d_rets), i1 - t + 1)
        dr[t - t_start : t - t_start + dur] = d_rets[:dur]
        hf[t - t_start : t - t_start + dur] = 1.0
        tr_recs.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i1)]), "ret": float(net_r)})
        t = ex_t + 1
    tr_df = pd.DataFrame(tr_recs)
    return _slice_metrics(dates[t_start : i1 + 1], dr, hf, c300[t_start : i1 + 1], tr_df, str(dates[t_start]), str(dates[i1]))
_PX_CACHE: dict[str, dict[str, Any]] = {}


def _get_px(end_date: str) -> dict[str, Any]:
    if end_date not in _PX_CACHE:
        _PX_CACHE[end_date] = load_l50_px(end_date)
    return _PX_CACHE[end_date]


def _pick_and_sort_pool(
    df: pd.DataFrame, score_vec: np.ndarray, hold_vec: np.ndarray,
    exit_ret_vec: np.ndarray | None, exit_days_vec: np.ndarray | None,
    sweet_lo: float, sweet_hi: float, thr: float,
    tier_vec: np.ndarray | None, tie_vec: np.ndarray | None, veto_mask: np.ndarray | None, i1_cut: int,
) -> tuple[dict[int, int], dict[int, list[int]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select buyable+sweet+passed rows, lexsort per entry date, return Top1 & day lists."""
    sc = np.asarray(score_vec, dtype=np.float64)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    ds = df["date"].astype(str).to_numpy()
    m_924 = (ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)
    m_ok = np.isfinite(sc) & (sc >= float(thr)) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= sweet_lo) & (gap <= sweet_hi)
    idxs = np.flatnonzero(m_ok)
    if not len(idxs):
        return {}, {}, sig_ti, ent_ti, sc, np.zeros(len(sc), dtype=np.int16), np.zeros(len(sc), dtype=np.int32)
    tr_v = np.zeros(len(sc), dtype=np.int32) if tier_vec is None else np.asarray(tier_vec, dtype=np.int32)
    tie_v = np.zeros(len(sc), dtype=np.float64) if tie_vec is None else np.nan_to_num(np.asarray(tie_vec, dtype=np.float64), nan=0.0)
    c6_v = df["code6"].astype(str).to_numpy()
    order = np.lexsort((c6_v[idxs], -tie_v[idxs], -sc[idxs], -tr_v[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])

    top1_by_ent: dict[int, int] = {}
    pool_by_ent: dict[int, list[int]] = {}
    veto = np.zeros(len(sc), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)
    hd = np.asarray(hold_vec, dtype=np.int16)
    jj = df["j"].to_numpy(np.int32)
    for s, e in zip(starts, ends):
        et = int(et_s[s])
        row_ids = idxs_s[s:e].tolist()
        pool_by_ent[et] = row_ids
        if not veto[row_ids[0]]:
            top1_by_ent[et] = row_ids[0]
    return top1_by_ent, pool_by_ent, sig_ti, ent_ti, sc, hd, jj


def _eval_ew_and_rank_grad(
    px: dict[str, Any], df: pd.DataFrame, top1_by_ent: dict[int, int], pool_by_ent: dict[int, list[int]],
    sig_ti: np.ndarray, jj: np.ndarray, hd: np.ndarray, exit_ret_vec: np.ndarray | None, exit_days_vec: np.ndarray | None,
    i1_cut: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[int, tuple[int, np.ndarray, float, int]]]:
    """Compute EW_Top1 (30bps & 120bps), Top3 ranking gradient, and cache 30bps SingleSlot traces."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    T_w = len(dates)
    c_b30, c_s30 = calc_fee_rates(30.0)
    c_b120, c_s120 = calc_fee_rates(120.0)
    f_120 = ((1.0 - c_s120) / (1.0 - c_s30)) * ((1.0 + c_b30) / (1.0 + c_b120))

    day_r30: list[list[float]] = [[] for _ in range(T_w)]
    day_r120: list[list[float]] = [[] for _ in range(T_w)]
    ew_trades: list[dict[str, Any]] = []
    traces_30: dict[int, tuple[int, np.ndarray, float, int]] = {}
    rk_stats: dict[str, list[float]] = {"r1": [], "r2": [], "r3": [], "pm": [], "sp": []}
    if exit_ret_vec is not None:
        ref_ret = np.asarray(exit_ret_vec, dtype=np.float64)
    else:
        hd_arr = np.asarray(hd, dtype=np.int16)
        ref_ret = np.select(
            [hd_arr == 8, hd_arr == 15, hd_arr == 20],
            [df["fwd_l41exit_8d_net30"].to_numpy(np.float64),
             df["fwd_l41exit_15d_net30"].to_numpy(np.float64),
             df["fwd_l41exit_20d_net30"].to_numpy(np.float64)],
            default=df["fwd_l41exit_10d_net30"].to_numpy(np.float64),
        )

    for et in sorted(pool_by_ent):
        if CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI:
            continue
        rids = pool_by_ent[et]
        vals = [float(ref_ret[r]) for r in rids if np.isfinite(ref_ret[r])]
        if vals:
            rk_stats["r1"].append(vals[0] * 100.0)
            if len(vals) >= 2:
                rk_stats["r2"].append(vals[1] * 100.0)
            if len(vals) >= 3:
                rk_stats["r3"].append(vals[2] * 100.0)
            rk_stats["pm"].append(float(np.mean(vals)) * 100.0)
            rk_stats["sp"].append((vals[0] - float(np.mean(vals))) * 100.0)
        if et not in top1_by_ent:
            continue
        r0 = top1_by_ent[et]
        m = int(jj[r0])
        px_in = float(px["ao"][et, m])
        er = float(exit_ret_vec[r0]) if (exit_ret_vec is not None and np.isfinite(exit_ret_vec[r0])) else None
        ed = int(exit_days_vec[r0]) if (exit_days_vec is not None and exit_days_vec[r0] > 0) else None
        ex_t, dr30, net30 = _trace_trade_px(px, m, et, i1_cut, int(hd[r0]), px_in, c_b30, c_s30, er, ed)
        traces_30[et] = (ex_t, dr30, net30, int(sig_ti[r0]))
        if er is not None:
            net120 = (1.0 + net30) * f_120 - 1.0
            _, dr120, _ = _trace_trade_px(px, m, et, i1_cut, int(hd[r0]), px_in, c_b120, c_s120, net120, ed)
        else:
            _, dr120, net120 = _trace_trade_px(px, m, et, i1_cut, int(hd[r0]), px_in, c_b120, c_s120, None, None)
        for s_i, rv in enumerate(dr30):
            if et + s_i < T_w:
                day_r30[et + s_i].append(float(rv))
                day_r120[et + s_i].append(float(dr120[s_i]))
        ew_trades.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": net30, "ret120": net120})

    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r30], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r120], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r30], dtype=np.float64)
    ew_df = pd.DataFrame(ew_trades)
    ew_df120 = ew_df.assign(ret=ew_df["ret120"]) if not ew_df.empty else ew_df
    ew_m: dict[str, Any] = {"n_signal_days": len(ew_trades)}
    for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                       ("OOS26", "2026-01-01", str(dates[-1])), ("VLT", "2025-05-15", str(dates[-1])),
                       ("VLT_C2", "2025-07-01", str(dates[-1])), ("FULL", "2021-01-04", str(dates[-1]))]:
        ew_m[f"{nm}_30"] = _slice_metrics(dates, p30, hf, c300, ew_df, lo, hi)
        ew_m[f"{nm}_120"] = _slice_metrics(dates, p120, hf, c300, ew_df120, lo, hi)
    grad = {
        "n_days": len(rk_stats["r1"]),
        "top1_mean_pct": round(float(np.mean(rk_stats["r1"])), 3) if rk_stats["r1"] else 0.0,
        "top2_mean_pct": round(float(np.mean(rk_stats["r2"])), 3) if rk_stats["r2"] else 0.0,
        "top3_mean_pct": round(float(np.mean(rk_stats["r3"])), 3) if rk_stats["r3"] else 0.0,
        "pool_mean_pct": round(float(np.mean(rk_stats["pm"])), 3) if rk_stats["pm"] else 0.0,
        "top1_minus_pool_pct": round(float(np.mean(rk_stats["sp"])), 3) if rk_stats["sp"] else 0.0,
    }
    return ew_m, grad, traces_30

def _mc50_window(
    traces_30: dict[int, tuple[int, np.ndarray, float, int]], dates: np.ndarray, c300: np.ndarray,
    i0: int, i1: int, offsets: np.ndarray, ref_mults: list[float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """Run 50 staggered SingleSlot offsets and report Med/P10/P90/Mean_MDD/Actual_Start0/Beat_L48_Pct."""
    res_list = [_replay_single_slot(traces_30, dates, c300, i0, i1, int(off)) for off in offsets]
    mults = np.array([r["mult"] for r in res_list], dtype=np.float64)
    mdds = np.array([r["mdd_pct"] for r in res_list], dtype=np.float64)
    act0 = _replay_single_slot(traces_30, dates, c300, i0, i1, 0)
    beat_pct = float(np.mean(mults > np.asarray(ref_mults, dtype=np.float64)) * 100.0) if ref_mults is not None else 0.0
    summary = {
        "MC50_Med": round(float(np.median(mults)), 2),
        "MC50_P10": round(float(np.percentile(mults, 10)), 2),
        "MC50_P90": round(float(np.percentile(mults, 90)), 2),
        "MC50_Mean_MDD": round(float(np.mean(mdds)), 2),
        "Actual_Start0": act0["mult"],
        "Actual_Start0_Ex3": act0["ex3_mult"],
        "Actual_Start0_MDD": act0["mdd_pct"],
        "Actual_Start0_Calmar": act0["calmar"],
        "Actual_Start0_WR": act0["wr_pct"],
        "Actual_Start0_PnLR": act0["pnl_ratio"],
        "Actual_Start0_Ex300": act0["ex300_pct"],
        "Actual_Start0_N": act0["n"],
        "Beat_L48_Pct": round(beat_pct, 1),
    }
    return summary, [round(float(x), 4) for x in mults]


def sanity_landmark_audit(
    df: pd.DataFrame, score_vec: np.ndarray, thr: float = 95.0,
    tier_vec: np.ndarray | None = None, tie_vec: np.ndarray | None = None,
    dates_list: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return #1, #2, #3 candidates (code, name, sw2, amt_yi, score) on landmark dates."""
    sc = np.asarray(score_vec, dtype=np.float64)
    ds = df["date"].astype(str).to_numpy()
    target_ds = dates_list or LANDMARK_12
    tr = np.zeros(len(sc), dtype=np.int32) if tier_vec is None else np.asarray(tier_vec, dtype=np.int32)
    tie = np.zeros(len(sc), dtype=np.float64) if tie_vec is None else np.nan_to_num(np.asarray(tie_vec, dtype=np.float64), nan=0.0)
    out: dict[str, list[dict[str, Any]]] = {}
    for d in target_ds:
        m = (ds == d) & np.isfinite(sc) & (sc >= float(thr))
        idxs = np.flatnonzero(m)
        if not len(idxs):
            out[d] = []
            continue
        c6 = df["code6"].astype(str).to_numpy()[idxs]
        order = np.lexsort((c6, -tie[idxs], -sc[idxs], -tr[idxs]))[:3]
        top_rows = []
        for r in idxs[order]:
            top_rows.append({
                "code": str(df["code6"].iat[r]), "name": str(df["name"].iat[r]),
                "sw2": str(df["sw2"].iat[r]), "amt_yi": round(float(df["amt_yi"].iat[r]), 2),
                "score": round(float(sc[r]), 2), "buyable": int(df["buyable_t1o"].iat[r]),
                "gap_pct": round(float(df["t1_open_gap_pct"].iat[r]), 2),
            })
        out[d] = top_rows
    return out

def evaluate_strategy(
    df: pd.DataFrame, score_vec: np.ndarray, hold_vec: np.ndarray,
    exit_ret_vec: np.ndarray | None = None, exit_days_vec: np.ndarray | None = None,
    sweet_lo: float = -2.0, sweet_hi: float = 4.5, thr: float = 95.0,
    tier_vec: np.ndarray | None = None, tie_vec: np.ndarray | None = None,
    veto_mask: np.ndarray | None = None, px: dict[str, Any] | None = None,
    l48_mc_ref: dict[str, list[float]] | None = None, end_date: str = "2026-12-02",
) -> dict[str, Any]:
    """Schedule-invariant full evaluation (<2s): EW_Top1, Top3/Pool grad, MC50 SingleSlot, Ex3, Landmarks."""
    t0 = time.time()
    px_h = _get_px(end_date) if px is None else px
    dates, c300 = px_h["dates"], px_h["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1

    top1_by_ent, pool_by_ent, sig_ti, _, sc, hd, jj = _pick_and_sort_pool(
        df, score_vec, hold_vec, exit_ret_vec, exit_days_vec,
        sweet_lo, sweet_hi, thr, tier_vec, tie_vec, veto_mask, i1_cut,
    )
    ew_m, grad, traces_30 = _eval_ew_and_rank_grad(
        px_h, df, top1_by_ent, pool_by_ent, sig_ti, jj, hd, exit_ret_vec, exit_days_vec, i1_cut,
    )

    if l48_mc_ref is None and (OUT_DIR / "stage1_baseline_l48_referee.json").exists():
        try:
            l48_mc_ref = json.loads((OUT_DIR / "stage1_baseline_l48_referee.json").read_text(encoding="utf-8")).get("mc50_raw_mults")
        except Exception:
            l48_mc_ref = None

    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i0_val = int(np.searchsorted(dates, "2024-01-01", side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    off_full = np.linspace(0, 99, 50, dtype=int)
    off_val = np.arange(50, dtype=int)
    off_o26 = np.arange(50, dtype=int)

    mc_full, m_full_raw = _mc50_window(traces_30, dates, c300, i0_full, i1_cut, off_full, l48_mc_ref.get("FULL") if l48_mc_ref else None)
    mc_val, m_val_raw = _mc50_window(traces_30, dates, c300, i0_val, i1_cut, off_val, l48_mc_ref.get("VAL_OOS") if l48_mc_ref else None)
    mc_o26, m_o26_raw = _mc50_window(traces_30, dates, c300, i0_o26, i1_cut, off_o26, l48_mc_ref.get("OOS26") if l48_mc_ref else None)

    landmarks = sanity_landmark_audit(df, sc, thr=thr, tier_vec=tier_vec, tie_vec=tie_vec)
    return {
        "eval_sec": round(time.time() - t0, 3),
        "EW_Top1": ew_m,
        "Ranking_Gradient": grad,
        "MC50_SingleSlot": {"FULL": mc_full, "VAL_OOS": mc_val, "OOS26": mc_o26},
        "Ex3_Mult": {
            "SingleSlot_FULL": mc_full["Actual_Start0_Ex3"],
            "SingleSlot_VAL_OOS": mc_val["Actual_Start0_Ex3"],
            "EW_FULL": ew_m["FULL_30"]["ex3_mult"],
        },
        "Sanity_Landmark_Audit": landmarks,
        "mc50_raw_mults": {"FULL": m_full_raw, "VAL_OOS": m_val_raw, "OOS26": m_o26_raw},
    }


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    veto = (df["br_l48"].to_numpy() == "ROT") & (df["rot_cons_veto_l48"].to_numpy(np.int8) == 1)
    res = evaluate_strategy(
        df, df["sc_l48"].to_numpy(np.float64), df["hd_l48"].to_numpy(np.int16),
        tier_vec=df["tr_l48"].to_numpy(np.int32), tie_vec=df["tie_l48"].to_numpy(np.float64), veto_mask=veto,
    )
    san = pd.read_parquet(OUT_DIR / "l50_sanity_20261208.parquet", columns=["date", "code6", "name", "sw2", "amt_yi", "abps", "ret1"])
    san08 = san[(san["date"] == "2026-12-08") & san["code6"].isin(["300394", "688041"])].to_dict("records")
    res["sanity_20261208_big_tech_present"] = san08
    (OUT_DIR / "stage1_baseline_l48_referee.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    ss = res["MC50_SingleSlot"]["FULL"]
    ew = res["EW_Top1"]["FULL_30"]
    print(f"[L4.8_BASE Referee] eval={res['eval_sec']}s | Actual_Start0={ss['Actual_Start0']}x (Ex3={ss['Actual_Start0_Ex3']}x, N={ss['Actual_Start0_N']}) | EW_FULL={ew['mult']}x (N={ew['n']}) | MC50_Med={ss['MC50_Med']}x P10={ss['MC50_P10']}x P90={ss['MC50_P90']}x")


if __name__ == "__main__":
    main()
