#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l50_referee_ext.py — Anti-Coalescence & Multi-Slot Referee Extension (imports l50_referee.py)."""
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

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l50_ground_up_20261209")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

SANITY_DATES_10 = [
    "2026-12-08", "2026-11-26", "2026-11-25", "2026-11-18", "2026-11-11",
    "2026-10-26", "2026-09-18", "2026-01-27", "2025-04-11", "2024-09-26",
]


def _replay_single_slot_perturbed(
    traces: dict[int, tuple[int, np.ndarray, float, int]],
    dates: np.ndarray, c300: np.ndarray, i0: int, i1: int,
    p_drop: float, seed: int,
) -> dict[str, Any]:
    """Replay causal single-slot compounding where each free entry day drops with prob `p_drop`."""
    rng = np.random.default_rng(seed)
    T_w = i1 - i0 + 1
    dr = np.zeros(T_w, dtype=np.float64)
    hf = np.zeros(T_w, dtype=np.float64)
    tr_recs: list[dict[str, Any]] = []
    t = i0
    while t < i1:
        tr = traces.get(t)
        if tr is None or tr[3] < i0:
            t += 1
            continue
        if p_drop > 0.0 and rng.random() < p_drop:
            t += 1
            continue
        ex_t, d_rets, net_r, _ = tr
        dur = min(len(d_rets), i1 - t + 1)
        dr[t - i0 : t - i0 + dur] = d_rets[:dur]
        hf[t - i0 : t - i0 + dur] = 1.0
        tr_recs.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i1)]), "ret": float(net_r)})
        t = ex_t + 1
    tr_df = pd.DataFrame(tr_recs)
    return ref._slice_metrics(dates[i0 : i1 + 1], dr, hf, c300[i0 : i1 + 1], tr_df, str(dates[i0]), str(dates[i1]))


def eval_mc50_perturb5_window(
    traces: dict[int, tuple[int, np.ndarray, float, int]],
    dates: np.ndarray, c300: np.ndarray, i0: int, i1: int,
    p_drop: float = 0.05, n_seeds: int = 50, seed0: int = 42,
    ref_mults: list[float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """Run 50 seeded schedule-perturbation simulations breaking coalescence."""
    if i0 >= len(dates) or i0 >= i1:
        empty = {
            "Perturb5_Med": 1.0, "Perturb5_P10": 1.0, "Perturb5_P90": 1.0, "Perturb5_Ratio": 1.0,
            "Perturb5_Mean_MDD": 0.0, "Actual_Start0": 1.0, "Actual_Start0_Ex3": 1.0,
            "Actual_Start0_MDD": 0.0, "Actual_Start0_Calmar": 0.0, "Actual_Start0_WR": 0.0,
            "Actual_Start0_PnLR": 0.0, "Actual_Start0_Ex300": 0.0, "Actual_Start0_N": 0, "Beat_L48_Pct": 0.0,
        }
        return empty, [1.0] * n_seeds
    act = ref._replay_single_slot(traces, dates, c300, i0, i1, 0)
    runs = [_replay_single_slot_perturbed(traces, dates, c300, i0, i1, p_drop, seed0 + s) for s in range(n_seeds)]
    mults = np.array([r["mult"] for r in runs], dtype=np.float64)
    mdds = np.array([r["mdd_pct"] for r in runs], dtype=np.float64)
    med = float(np.median(mults))
    p10 = float(np.percentile(mults, 10))
    p90 = float(np.percentile(mults, 90))
    ratio = p10 / max(float(act["mult"]), 1e-9)
    beat_pct = float(np.mean(mults > np.asarray(ref_mults, dtype=np.float64)) * 100.0) if ref_mults is not None else 0.0
    summary = {
        "Perturb5_Med": round(med, 2),
        "Perturb5_P10": round(p10, 2),
        "Perturb5_P90": round(p90, 2),
        "Perturb5_Ratio": round(ratio, 3),
        "Perturb5_Mean_MDD": round(float(np.mean(mdds)), 2),
        "Actual_Start0": act["mult"],
        "Actual_Start0_Ex3": act["ex3_mult"],
        "Actual_Start0_MDD": act["mdd_pct"],
        "Actual_Start0_Calmar": act["calmar"],
        "Actual_Start0_WR": act["wr_pct"],
        "Actual_Start0_PnLR": act["pnl_ratio"],
        "Actual_Start0_Ex300": act["ex300_pct"],
        "Actual_Start0_N": act["n"],
        "Beat_L48_Pct": round(beat_pct, 1),
    }
    return summary, [round(float(x), 4) for x in mults]


def _build_ew_and_traces(
    px: dict[str, Any], df: pd.DataFrame, top1_by_ent: dict[int, int], pool_by_ent: dict[int, list[int]],
    sig_ti: np.ndarray, jj: np.ndarray, hd: np.ndarray, exit_ret_vec: np.ndarray | None,
    exit_days_vec: np.ndarray | None, i1_cut: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[int, tuple[int, np.ndarray, float, int]], dict[int, tuple[int, np.ndarray, float, int]], np.ndarray, list[str]]:
    """Compute EW_Top1 (30bps & 120bps), Top3 gradient, daily p30 vector, and both 30/120bps SingleSlot traces."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    T_w = len(dates)
    c_b30, c_s30 = calc_fee_rates(30.0)
    c_b120, c_s120 = calc_fee_rates(120.0)
    f_120 = ((1.0 - c_s120) / (1.0 - c_s30)) * ((1.0 + c_b30) / (1.0 + c_b120))

    day_r30: list[list[float]] = [[] for _ in range(T_w)]
    day_r120: list[list[float]] = [[] for _ in range(T_w)]
    ew_trades: list[dict[str, Any]] = []
    traces_30: dict[int, tuple[int, np.ndarray, float, int]] = {}
    traces_120: dict[int, tuple[int, np.ndarray, float, int]] = {}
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

    sig_entry_dates: list[str] = []
    for et in sorted(pool_by_ent):
        if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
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
        ex_t, dr30, net30 = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), px_in, c_b30, c_s30, er, ed)
        traces_30[et] = (ex_t, dr30, net30, int(sig_ti[r0]))
        if er is not None:
            net120 = (1.0 + net30) * f_120 - 1.0
            ex_t120, dr120, _ = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), px_in, c_b120, c_s120, net120, ed)
        else:
            ex_t120, dr120, net120 = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), px_in, c_b120, c_s120, None, None)
        traces_120[et] = (ex_t120, dr120, net120, int(sig_ti[r0]))
        for s_i, rv in enumerate(dr30):
            if et + s_i < T_w:
                day_r30[et + s_i].append(float(rv))
                day_r120[et + s_i].append(float(dr120[s_i]))
        ed_str = str(dates[et])
        sig_entry_dates.append(ed_str)
        ew_trades.append({"entry_date": ed_str, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": net30, "ret120": net120})

    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r30], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r120], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r30], dtype=np.float64)
    ew_df = pd.DataFrame(ew_trades)
    ew_df120 = ew_df.assign(ret=ew_df["ret120"]) if not ew_df.empty else ew_df
    ew_m: dict[str, Any] = {"n_signal_days": len(ew_trades)}
    for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                       ("OOS26", "2026-01-01", str(dates[-1])), ("VLT", "2025-05-15", str(dates[-1])),
                       ("VLT_C2", "2025-07-01", str(dates[-1])), ("FULL", "2021-01-04", str(dates[-1]))]:
        ew_m[f"{nm}_30"] = ref._slice_metrics(dates, p30, hf, c300, ew_df, lo, hi)
        ew_m[f"{nm}_120"] = ref._slice_metrics(dates, p120, hf, c300, ew_df120, lo, hi)
    grad = {
        "n_days": len(rk_stats["r1"]),
        "top1_mean_pct": round(float(np.mean(rk_stats["r1"])), 3) if rk_stats["r1"] else 0.0,
        "top2_mean_pct": round(float(np.mean(rk_stats["r2"])), 3) if rk_stats["r2"] else 0.0,
        "top3_mean_pct": round(float(np.mean(rk_stats["r3"])), 3) if rk_stats["r3"] else 0.0,
        "pool_mean_pct": round(float(np.mean(rk_stats["pm"])), 3) if rk_stats["pm"] else 0.0,
        "top1_minus_pool_pct": round(float(np.mean(rk_stats["sp"])), 3) if rk_stats["sp"] else 0.0,
    }
    return ew_m, grad, traces_30, traces_120, p30, sig_entry_dates


def eval_k_slot_portfolio(
    px: dict[str, Any], df: pd.DataFrame, pool_by_ent: dict[int, list[int]],
    sig_ti: np.ndarray, jj: np.ndarray, hd: np.ndarray,
    exit_ret_vec: np.ndarray | None, exit_days_vec: np.ndarray | None,
    veto_mask: np.ndarray | None, i0: int, i1_cut: int, K: int = 2, rt_bps: float = 30.0,
    trace_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] | None = None,
) -> dict[str, Any]:
    """Causal K-slot equal-weight rolling portfolio (1/K capital per slot; cash earns 0%)."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    c_buy, c_sell = calc_fee_rates(rt_bps)
    c_b30, c_s30 = calc_fee_rates(30.0)
    f_fee = ((1.0 - c_sell) / (1.0 - c_s30)) * ((1.0 + c_b30) / (1.0 + c_buy)) if abs(rt_bps - 30.0) > 1e-6 else 1.0
    T_w = i1_cut - i0 + 1
    slot_dr = np.zeros((K, T_w), dtype=np.float64)
    slot_active = np.zeros((K, T_w), dtype=bool)
    slot_busy_until = [-1] * K
    slot_held_j = [-1] * K
    trades: list[dict[str, Any]] = []
    cache = trace_cache if trace_cache is not None else {}

    for t in range(i0, i1_cut):
        ds_t = str(dates[t])
        if ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI:
            continue
        free_slots = [k for k in range(K) if t > slot_busy_until[k]]
        if not free_slots or t not in pool_by_ent:
            continue
        held_j = {slot_held_j[k] for k in range(K) if slot_busy_until[k] >= t and slot_held_j[k] >= 0}
        chosen_r = -1
        for rid in pool_by_ent[t]:
            if veto_mask is not None and bool(veto_mask[rid]):
                continue
            if int(sig_ti[rid]) < i0:
                continue
            if int(jj[rid]) not in held_j:
                chosen_r = int(rid)
                break
        if chosen_r < 0:
            continue
        key = (t, chosen_r, float(rt_bps))
        if key not in cache:
            m = int(jj[chosen_r])
            px_in = float(px["ao"][t, m])
            er = float(exit_ret_vec[chosen_r]) if (exit_ret_vec is not None and np.isfinite(exit_ret_vec[chosen_r])) else None
            ed = int(exit_days_vec[chosen_r]) if (exit_days_vec is not None and exit_days_vec[chosen_r] > 0) else None
            if er is not None and abs(rt_bps - 30.0) > 1e-6:
                er = (1.0 + er) * f_fee - 1.0
            cache[key] = ref._trace_trade_px(px, m, t, i1_cut, int(hd[chosen_r]), px_in, c_buy, c_sell, er, ed)
        ex_t, d_rets, net_r = cache[key]
        k0 = free_slots[0]
        dur = min(len(d_rets), i1_cut - t + 1)
        slot_dr[k0, t - i0 : t - i0 + dur] = d_rets[:dur]
        slot_active[k0, t - i0 : t - i0 + dur] = True
        slot_busy_until[k0] = int(ex_t)
        slot_held_j[k0] = int(jj[chosen_r])
        trades.append({"entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r)})

    port_dr = np.mean(slot_dr, axis=0)
    port_hf = np.any(slot_active, axis=0).astype(np.float64)
    tr_df = pd.DataFrame(trades)
    d_sub, c_sub = dates[i0 : i1_cut + 1], c300[i0 : i1_cut + 1]
    out: dict[str, Any] = {}
    for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                       ("OOS26", "2026-01-01", str(dates[i1_cut])), ("VLT", "2025-05-15", str(dates[i1_cut])),
                       ("FULL", "2021-01-04", str(dates[i1_cut]))]:
        out[nm] = ref._slice_metrics(d_sub, port_dr, port_hf, c_sub, tr_df, lo, hi)
    return out


def sanity_audit_ext(
    df_master: pd.DataFrame, df_sanity: pd.DataFrame | None,
    score_master: np.ndarray, score_sanity: np.ndarray | None,
    thr: float = 95.0, tier_master: np.ndarray | None = None, tier_sanity: np.ndarray | None = None,
    tie_master: np.ndarray | None = None, tie_sanity: np.ndarray | None = None,
    dates_list: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return Top-3 picks (code6, name, sw1, sw2, amt_yi, ret1_pct, score, buyable, gap_pct) on audit dates."""
    target_ds = dates_list or SANITY_DATES_10
    out: dict[str, list[dict[str, Any]]] = {}
    sources: list[tuple[pd.DataFrame, np.ndarray, np.ndarray | None, np.ndarray | None]] = [
        (df_master, np.asarray(score_master, dtype=np.float64), tier_master, tie_master)
    ]
    if df_sanity is not None and score_sanity is not None:
        sources.append((df_sanity, np.asarray(score_sanity, dtype=np.float64), tier_sanity, tie_sanity))

    for d in target_ds:
        picks: list[dict[str, Any]] = []
        for sub_df, sc_v, tr_v, tie_v in sources:
            ds_arr = sub_df["date"].astype(str).to_numpy()
            m = (ds_arr == d) & np.isfinite(sc_v) & (sc_v >= float(thr))
            idxs = np.flatnonzero(m)
            if not len(idxs):
                continue
            tr_arr = np.zeros(len(sc_v), dtype=np.int32) if tr_v is None else np.asarray(tr_v, dtype=np.int32)
            tie_arr = np.zeros(len(sc_v), dtype=np.float64) if tie_v is None else np.nan_to_num(np.asarray(tie_v, dtype=np.float64), nan=0.0)
            c6_arr = sub_df["code6"].astype(str).to_numpy()[idxs]
            order = np.lexsort((c6_arr, -tie_arr[idxs], -sc_v[idxs], -tr_arr[idxs]))[:3]
            for r in idxs[order]:
                picks.append({
                    "code6": str(sub_df["code6"].iat[r]),
                    "name": str(sub_df["name"].iat[r]),
                    "sw1": str(sub_df["sw1"].iat[r]),
                    "sw2": str(sub_df["sw2"].iat[r]),
                    "amt_yi": round(float(sub_df["amt_yi"].iat[r]), 2),
                    "ret1_pct": round(float(sub_df["ret1"].iat[r]) * 100.0, 2),
                    "score": round(float(sc_v[r]), 2),
                    "buyable": int(sub_df["buyable_t1o"].iat[r]),
                    "gap_pct": round(float(sub_df["t1_open_gap_pct"].iat[r]), 2),
                })
            break
        out[d] = picks
    return out


def evaluate_strategy_ext(
    df: pd.DataFrame, score_vec: np.ndarray, hold_vec: np.ndarray,
    exit_ret_vec: np.ndarray | None = None, exit_days_vec: np.ndarray | None = None,
    sweet_lo: float = -2.0, sweet_hi: float = 4.5, thr: float = 95.0,
    tier_vec: np.ndarray | None = None, tie_vec: np.ndarray | None = None,
    veto_mask: np.ndarray | None = None, px: dict[str, Any] | None = None,
    l48_p5_ref: dict[str, list[float]] | None = None, end_date: str = "2026-12-02",
    df_sanity: pd.DataFrame | None = None, score_sanity: np.ndarray | None = None,
    tier_sanity: np.ndarray | None = None, tie_sanity: np.ndarray | None = None,
    return_vectors: bool = False,
) -> dict[str, Any]:
    """Full schedule-invariant evaluation: EW_Top1, MC50_Perturb5 (30/120), 2Slot/3Slot (30/120), Sanity_Audit."""
    t0 = time.time()
    px_h = ref._get_px(end_date) if px is None else px
    dates, c300 = px_h["dates"], px_h["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1

    top1_by_ent, pool_by_ent, sig_ti, _, sc, hd, jj = ref._pick_and_sort_pool(
        df, score_vec, hold_vec, exit_ret_vec, exit_days_vec,
        sweet_lo, sweet_hi, thr, tier_vec, tie_vec, veto_mask, i1_cut,
    )
    ew_m, grad, tr30, tr120, p30, sig_entry_dates = _build_ew_and_traces(
        px_h, df, top1_by_ent, pool_by_ent, sig_ti, jj, hd, exit_ret_vec, exit_days_vec, i1_cut,
    )

    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i0_val = int(np.searchsorted(dates, "2024-01-01", side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))

    p5_full, r_full = eval_mc50_perturb5_window(tr30, dates, c300, i0_full, i1_cut, 0.05, 50, 42, l48_p5_ref.get("FULL") if l48_p5_ref else None)
    p5_val, r_val = eval_mc50_perturb5_window(tr30, dates, c300, i0_val, i1_cut, 0.05, 50, 42, l48_p5_ref.get("VAL_OOS") if l48_p5_ref else None)
    p5_o26, r_o26 = eval_mc50_perturb5_window(tr30, dates, c300, i0_o26, i1_cut, 0.05, 50, 42, l48_p5_ref.get("OOS26") if l48_p5_ref else None)
    p5_full120, _ = eval_mc50_perturb5_window(tr120, dates, c300, i0_full, i1_cut, 0.05, 50, 42, None)
    p5_val120, _ = eval_mc50_perturb5_window(tr120, dates, c300, i0_val, i1_cut, 0.05, 50, 42, None)

    t_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
    slot2_30 = eval_k_slot_portfolio(px_h, df, pool_by_ent, sig_ti, jj, hd, exit_ret_vec, exit_days_vec, veto_mask, i0_full, i1_cut, K=2, rt_bps=30.0, trace_cache=t_cache)
    slot2_120 = eval_k_slot_portfolio(px_h, df, pool_by_ent, sig_ti, jj, hd, exit_ret_vec, exit_days_vec, veto_mask, i0_full, i1_cut, K=2, rt_bps=120.0, trace_cache=t_cache)
    slot3_30 = eval_k_slot_portfolio(px_h, df, pool_by_ent, sig_ti, jj, hd, exit_ret_vec, exit_days_vec, veto_mask, i0_full, i1_cut, K=3, rt_bps=30.0, trace_cache=t_cache)
    slot3_120 = eval_k_slot_portfolio(px_h, df, pool_by_ent, sig_ti, jj, hd, exit_ret_vec, exit_days_vec, veto_mask, i0_full, i1_cut, K=3, rt_bps=120.0, trace_cache=t_cache)

    san_audit = sanity_audit_ext(df, df_sanity, sc, score_sanity, thr=thr, tier_master=tier_vec, tier_sanity=tier_sanity, tie_master=tie_vec, tie_sanity=tie_sanity)

    res: dict[str, Any] = {
        "eval_sec": round(time.time() - t0, 3),
        "EW_Top1": ew_m,
        "Ranking_Gradient": grad,
        "MC50_Perturb5": {"FULL": p5_full, "VAL_OOS": p5_val, "OOS26": p5_o26, "FULL_120": p5_full120, "VAL_OOS_120": p5_val120},
        "TwoSlot": {"30bps": slot2_30, "120bps": slot2_120},
        "ThreeSlot": {"30bps": slot3_30, "120bps": slot3_120},
        "Sanity_Audit": san_audit,
        "perturb5_raw_mults": {"FULL": r_full, "VAL_OOS": r_val, "OOS26": r_o26},
    }
    if return_vectors:
        res["_ew_p30"] = p30
        res["_sig_entry_dates"] = sig_entry_dates
    return res


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    df_san = pd.read_parquet(OUT_DIR / "l50_sanity_20261208.parquet")
    veto = (df["br_l48"].to_numpy() == "ROT") & (df["rot_cons_veto_l48"].to_numpy(np.int8) == 1)
    res = evaluate_strategy_ext(
        df, df["sc_l48"].to_numpy(np.float64), df["hd_l48"].to_numpy(np.int16),
        tier_vec=df["tr_l48"].to_numpy(np.int32), tie_vec=df["tie_l48"].to_numpy(np.float64),
        veto_mask=veto, df_sanity=df_san, score_sanity=df_san["sc_l48"].to_numpy(np.float64),
        tier_sanity=df_san["tr_l48"].to_numpy(np.int32), tie_sanity=df_san["tie_l48"].to_numpy(np.float64),
    )
    p5 = res["MC50_Perturb5"]["FULL"]
    p5v = res["MC50_Perturb5"]["VAL_OOS"]
    s2 = res["TwoSlot"]["30bps"]
    s3 = res["ThreeSlot"]["30bps"]
    ew = res["EW_Top1"]
    print(
        f"[L4.8_BASE Ext] eval={res['eval_sec']}s | "
        f"EW_FULL={ew['FULL_30']['mult']}x (VAL={ew['VAL_30']['mult']}x OOS26={ew['OOS26_30']['mult']}x N={ew['n_signal_days']}) | "
        f"Perturb5_FULL: Med={p5['Perturb5_Med']}x P10={p5['Perturb5_P10']}x P90={p5['Perturb5_P90']}x Ratio={p5['Perturb5_Ratio']} Act={p5['Actual_Start0']}x | "
        f"Perturb5_VAL: Med={p5v['Perturb5_Med']}x P10={p5v['Perturb5_P10']}x | "
        f"2Slot: FULL={s2['FULL']['mult']}x VAL={s2['VAL']['mult']}x OOS26={s2['OOS26']['mult']}x MDD={s2['FULL']['mdd_pct']}% Calmar={s2['FULL']['calmar']} | "
        f"3Slot: FULL={s3['FULL']['mult']}x OOS26={s3['OOS26']['mult']}x"
    )


if __name__ == "__main__":
    main()
