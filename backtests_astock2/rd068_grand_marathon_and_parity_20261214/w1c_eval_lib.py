#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w1c_eval_lib.py — Unified V3.0 Evaluator, Direct ExTop3/5, Yielding Filler & Paired Exit Tree."""
from __future__ import annotations

import os
import sys

for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

IS_LO = "2021-01-04"
DEV_END = "2025-12-31"
OOS_LO = "2026-01-01"
H2_EXJ_LO = "2026-08-01"
FULL_END = "2026-12-08"
TRUNC_CUT = "2024-12-31"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
FEE_TIERS = (80.0, 120.0, 150.0, 200.0)

WINDOWS = [
    ("DEV25", IS_LO, DEV_END),
    ("OOS26", OOS_LO, FULL_END),
    ("26H2_exJul", H2_EXJ_LO, FULL_END),
    ("FULL", IS_LO, FULL_END),
]
TO_TIERS = [
    ("LT13T", 0.0, 13000.0),
    ("13_17T", 13000.0, 17000.0),
    ("17_20T", 17000.0, 20000.0),
    ("GE20T", 20000.0, 1e12),
    ("GE17T", 17000.0, 1e12),
    ("13_20T", 13000.0, 20000.0),
]


def trace_trade_unified(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int,
    exit_mode: str, cb: float, cs: float,
    d_ma5: np.ndarray | None = None, d_ma10: np.ndarray | None = None,
) -> tuple[int, np.ndarray, float]:
    """Causal T+1 open trade tracer supporting all candidate exit modes on unified l50_px."""
    px_in = float(px["ao"][ent_t, m])
    if not (np.isfinite(px_in) and px_in > 0):
        return ent_t, np.zeros(1, dtype=np.float64), 0.0
    if exit_mode == "l52_trail":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, cb, cs)

    ht, ao, ac_ff = px["ht"], px["ao"], px["ac_ff"]
    is_zt, is_dt, sell_o = px["is_zt"], px["is_dt"], px["sellable_open"]
    target_ex = min(ent_t + hb - 1, i1_cut)
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in
    is_fix_open = exit_mode.startswith("fix_open_")
    fix_h = int(exit_mode.split("_")[-1][:-1]) if is_fix_open else hb

    for d in range(ent_t, i1_cut + 1):
        need_open = pending or (is_fix_open and (d - ent_t) >= fix_h) or (exit_mode == "open_n" and d >= target_ex and d > ent_t)
        if need_open and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        can_close = ht[d, m] and (not bool(is_dt[d, m]))
        if d == i1_cut or (exit_mode == "close_n" and d >= target_ex and can_close):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
        if not pending and not is_fix_open:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if exit_mode == "fast_trail":
                if not (zt_d and age < hb + 2):
                    if (not zt_d and age >= 2 and pk >= 0.12 and cr < pk - 0.06) or (age >= hb):
                        pending = True
            elif exit_mode == "fast_trail_sp":
                if not (zt_d and age < hb + 2):
                    if (not zt_d and age >= 2 and pk >= 0.10 and cr < pk - 0.05) or (age >= hb):
                        pending = True
            elif exit_mode == "thick_20_10_h30":
                if not (zt_d and age < hb + 5):
                    win = ac_ff[max(0, d - 4) : d + 1, m]
                    fin = np.isfinite(win) & (win > 0)
                    m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                    if (not zt_d and age >= 4 and pk >= 0.20 and cr < pk - 0.10 and cur_ac < m5 * 0.998) or (age >= hb):
                        pending = True
            elif exit_mode == "wave_ma10_h25":
                if not (zt_d and age < hb + 5):
                    win10 = ac_ff[max(0, d - 9) : d + 1, m]
                    fin10 = np.isfinite(win10) & (win10 > 0)
                    m10 = float(np.mean(win10[fin10])) if fin10.sum() >= 5 else cur_ac
                    if (not zt_d and age >= 4 and pk >= 0.15 and cr < pk - 0.12 and cur_ac < m10 * 0.998) or (age >= hb):
                        pending = True
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def _direct_ex_top_k(rets: np.ndarray, k: int) -> tuple[float, float]:
    """Direct ExTopK without mask-and-rerun substitution."""
    if len(rets) <= k:
        return 1.0, 0.0
    s = np.sort(rets)[:-k]
    return round(float(np.prod(1.0 + s)), 2), round(float(np.mean(s) * 100.0), 2)


def _ew_direct_ex_k(
    tr_1s: dict[int, tuple[int, np.ndarray, float, int]], tdf: pd.DataFrame,
    dates: np.ndarray, hf: np.ndarray, c300: np.ndarray, lo: str, hi: str, k: int,
) -> float:
    """Direct EW ExTopK stripping top-k trades in [lo, hi] without unlocking substitutes."""
    if tdf.empty:
        return 1.0
    sub = tdf[(tdf["entry_date"] >= lo) & (tdf["entry_date"] <= hi)]
    if len(sub) <= k:
        return 1.0
    drop_ets = set(sub.sort_values("ret", ascending=False)["et"].head(k).tolist())
    Tw = len(dates)
    d_ex: list[list[float]] = [[] for _ in range(Tw)]
    for et, (_, dr_t, _, _) in tr_1s.items():
        if et in drop_ets:
            continue
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                d_ex[et + si].append(float(rv))
    p_ex = np.array([float(np.mean(x)) if x else 0.0 for x in d_ex], dtype=np.float64)
    return ref._slice_metrics(dates, p_ex, hf, c300, pd.DataFrame(), lo, hi)["mult"]


def _eval_k_slot_cand(
    px: dict[str, Any], pool_by_ent: dict[int, list[tuple[int, int, int, str]]],
    i0: int, i1_cut: int, K: int, rt_bps: float,
    tcache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    dates = px["dates"]
    cb, cs = calc_fee_rates(rt_bps)
    Tw = i1_cut - i0 + 1
    slot_dr = np.zeros((K, Tw), dtype=np.float64)
    slot_act = np.zeros((K, Tw), dtype=bool)
    busy, held_j = [-1] * K, [-1] * K
    trades: list[dict[str, Any]] = []
    for t in range(i0, i1_cut):
        ds_t = str(dates[t])
        if CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI:
            continue
        cands = pool_by_ent.get(t)
        if not cands:
            continue
        free_s = [k for k in range(K) if t > busy[k]]
        if not free_s:
            continue
        held_set = {held_j[k] for k in range(K) if busy[k] >= t and held_j[k] >= 0}
        picked = next(((sti, mj, hb_i, exm) for sti, mj, hb_i, exm in cands if sti >= i0 and mj not in held_set), None)
        if picked is None:
            continue
        k0 = free_s[0]
        sti, mj, hb_i, exm = picked
        key = (mj, t, hb_i, exm, float(rt_bps))
        if key not in tcache:
            tcache[key] = trace_trade_unified(px, mj, t, i1_cut, hb_i, exm, cb, cs)
        ex_t, dr_t, net_r = tcache[key]
        dur = min(len(dr_t), i1_cut - t + 1)
        slot_dr[k0, t - i0 : t - i0 + dur] = dr_t[:dur]
        slot_act[k0, t - i0 : t - i0 + dur] = True
        busy[k0], held_j[k0] = int(ex_t), mj
        trades.append({"et": t, "entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r), "j": mj})
    return np.mean(slot_dr, axis=0), np.any(slot_act, axis=0).astype(np.float64), pd.DataFrame(trades)


def _cand_df_to_pool(cands_df: pd.DataFrame, px: dict[str, Any], end_date: str) -> pd.DataFrame:
    """Ensure cands_df is remapped cleanly to unified l50_px indices <= end_date."""
    if cands_df.empty:
        return cands_df
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    d = cands_df.copy()
    d["sig_date"] = d["sig_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["sig_ti"] = d["sig_date"].map(px["d2i"]).fillna(-1).astype(np.int32)
    d["ent_ti"] = d["sig_ti"] + 1
    d["j"] = d["code6"].map(px["c2m"]).fillna(-1).astype(np.int32)
    d = d[(d["sig_date"] <= end_date) & (d["sig_ti"] >= 0) & (d["ent_ti"] < i1_cut) & (d["j"] >= 0)].copy()
    if d.empty:
        return d
    et_a = d["ent_ti"].to_numpy(np.int32)
    jj_a = d["j"].to_numpy(np.int32)
    d["ent_date"] = dates[et_a]
    d = d[~((d["ent_date"] >= CUTOFF_924_LO) & (d["ent_date"] <= CUTOFF_924_HI))].copy()
    if d.empty:
        return d
    if "buyable_t1o" in d.columns:
        d = d[d["buyable_t1o"] == 1]
    else:
        et_b = d["ent_ti"].to_numpy(np.int32)
        jj_b = d["j"].to_numpy(np.int32)
        d = d[px["buyable_open"][et_b, jj_b] & (~px["is_st"][et_b, jj_b]) & (~px["is_yizi"][et_b, jj_b])]
    if d.empty:
        return d
    if "tie" not in d.columns:
        d["tie"] = 0.0
    return d.sort_values(["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True]).drop_duplicates(["ent_ti", "code6"], keep="first").reset_index(drop=True)


def evaluate_candidate_v3(
    cands_df: pd.DataFrame, px: dict[str, Any], l53_ctx: dict[str, Any],
    name: str, family: str, end_date: str = FULL_END,
) -> tuple[dict[str, Any], pd.DataFrame, dict[int, tuple[int, np.ndarray, float, int]]]:
    """Full V3.0 evaluation: EW/2Slot/Act_1S, 80/120/150/200bps, direct ExTop3/5, CSI300 excess, L5.3 overlap."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    Tw = i1_cut + 1
    d_cut, c_cut = dates[:Tw], c300[:Tw]
    sub = _cand_df_to_pool(cands_df, px, end_date)

    row: dict[str, Any] = {"Family": family, "Spec": name, "nDays": int(sub["ent_ti"].nunique()) if not sub.empty else 0}
    if sub.empty:
        return row, pd.DataFrame(), {}

    fees = {b: calc_fee_rates(b) for b in FEE_TIERS}
    tcache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]] = {}
    pool_by_ent: dict[int, list[tuple[int, int, int, str]]] = {}
    day_r = {b: [[] for _ in range(Tw)] for b in FEE_TIERS}
    tr_1s = {b: {} for b in FEE_TIERS}
    ew_recs: list[dict[str, Any]] = []

    for et, grp in sub.groupby("ent_ti", sort=True):
        et_i = int(et)
        pool_by_ent[et_i] = [(int(r.sig_ti), int(r.j), int(r.hold_d), str(r.exit_mode)) for r in grp.itertuples(index=False)]
        r0 = grp.iloc[0]
        sti, mj, hb_i, exm = int(r0["sig_ti"]), int(r0["j"]), int(r0["hold_d"]), str(r0["exit_mode"])
        for b in FEE_TIERS:
            cb, cs = fees[b]
            k = (mj, et_i, hb_i, exm, float(b))
            if k not in tcache:
                tcache[k] = trace_trade_unified(px, mj, et_i, i1_cut, hb_i, exm, cb, cs)
            ex_t, dr_t, net_t = tcache[k]
            tr_1s[b][et_i] = (ex_t, dr_t, net_t, sti)
            for si, rv in enumerate(dr_t):
                if et_i + si <= i1_cut:
                    day_r[b][et_i + si].append(float(rv))
            if b == 80.0:
                ew_recs.append({
                    "et": et_i, "sig_date": str(r0["sig_date"]), "entry_date": str(r0["ent_date"]),
                    "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(r0["code6"]),
                    "ret": float(net_t), "mkt_yi": float(r0.get("mkt_yi", 10000.0)), "j": mj,
                })
    tdf = pd.DataFrame(ew_recs)
    hf = np.array([1.0 if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p_ew = {b: np.array([float(np.mean(x)) if x else 0.0 for x in day_r[b]], dtype=np.float64) for b in FEE_TIERS}
    tdf_by_b = {}
    for b in FEE_TIERS:
        tdf_by_b[b] = pd.DataFrame([
            {"et": et, "entry_date": str(d_cut[et]), "exit_date": str(d_cut[min(v[0], i1_cut)]), "ret": float(v[2])}
            for et, v in tr_1s[b].items()
        ])

    for wn, lo, hi in WINDOWS:
        hi_c = min(hi, end_date)
        i0_w = int(np.searchsorted(d_cut, lo, side="left"))
        i1_w = int(np.searchsorted(d_cut, hi_c, side="right")) - 1
        for b in FEE_TIERS:
            bi = int(b)
            ew_m = ref._slice_metrics(d_cut, p_ew[b], hf, c_cut, tdf_by_b[b], lo, hi_c)
            row[f"{wn}_EW{bi}"] = ew_m["mult"]
            if i0_w < i1_w:
                s2_dr, s2_hf, s2_df = _eval_k_slot_cand(px, pool_by_ent, i0_w, i1_w, 2, b, tcache)
                s2_m = ref._slice_metrics(d_cut[i0_w : i1_w + 1], s2_dr, s2_hf, c_cut[i0_w : i1_w + 1], s2_df, lo, hi_c)
                a1_m = ref._replay_single_slot(tr_1s[b], d_cut, c_cut, i0_w, i1_w, 0)
            else:
                s2_m = {"mult": 1.0, "ex300_pct": 0.0, "mdd_pct": 0.0, "wr_pct": 0.0, "n": 0}
                a1_m = {"mult": 1.0, "ex300_pct": 0.0, "mdd_pct": 0.0, "wr_pct": 0.0, "n": 0}
                s2_df = pd.DataFrame()
            row[f"{wn}_2S{bi}"] = s2_m["mult"]
            row[f"{wn}_1S{bi}"] = a1_m["mult"]
            if bi == 80:
                sub_t = tdf[(tdf["entry_date"] >= lo) & (tdf["entry_date"] <= hi_c)] if not tdf.empty else tdf
                rets80 = sub_t["ret"].to_numpy(np.float64) if len(sub_t) else np.array([], dtype=np.float64)
                row[f"{wn}_n"] = int(len(sub_t))
                row[f"{wn}_EW80_Ex300"] = ew_m["ex300_pct"]
                row[f"{wn}_EW80_MDD"] = ew_m["mdd_pct"]
                row[f"{wn}_EW80_WR"] = ew_m["wr_pct"]
                row[f"{wn}_EW80_Mean"] = round(float(np.mean(rets80) * 100.0), 2) if len(rets80) else 0.0
                row[f"{wn}_EW80_Med"] = round(float(np.median(rets80) * 100.0), 2) if len(rets80) else 0.0
                row[f"{wn}_EW80_Ex3"] = _ew_direct_ex_k(tr_1s[80.0], tdf, d_cut, hf, c_cut, lo, hi_c, 3)
                row[f"{wn}_EW80_Ex5"] = _ew_direct_ex_k(tr_1s[80.0], tdf, d_cut, hf, c_cut, lo, hi_c, 5)
                row[f"{wn}_2S80_Ex300"] = s2_m["ex300_pct"]
                row[f"{wn}_2S80_MDD"] = s2_m["mdd_pct"]
                row[f"{wn}_1S80_n"] = a1_m["n"]
                row[f"{wn}_1S80_WR"] = a1_m["wr_pct"]
                row[f"{wn}_1S80_MDD"] = a1_m["mdd_pct"]
                row[f"{wn}_1S80_Ex300"] = a1_m["ex300_pct"]
                # Direct Act_1S ExTop3 & ExTop5 on realized Act_1S trades
                _, a1_tdf = _replay_1s_trades(tr_1s[80.0], d_cut, i0_w, i1_w) if i0_w < i1_w else (None, pd.DataFrame())
                a1_rets = a1_tdf["ret"].to_numpy(np.float64) if not a1_tdf.empty else np.array([], dtype=np.float64)
                row[f"{wn}_1S80_Mean"] = round(float(np.mean(a1_rets) * 100.0), 2) if len(a1_rets) else 0.0
                row[f"{wn}_1S80_Ex3"], _ = _direct_ex_top_k(a1_rets, 3)
                row[f"{wn}_1S80_Ex5"], _ = _direct_ex_top_k(a1_rets, 5)
            elif bi == 120:
                row[f"{wn}_EW120_Ex300"] = ew_m["ex300_pct"]
                row[f"{wn}_1S120_Ex300"] = a1_m["ex300_pct"]

    # Turnover tier stats (80bps EW_Top1)
    if not tdf.empty:
        for tn, lo_y, hi_y in TO_TIERS:
            sub_to = tdf[(tdf["mkt_yi"] >= lo_y) & (tdf["mkt_yi"] < hi_y)]
            r_to = sub_to["ret"].to_numpy(np.float64) * 100.0
            row[f"TO_{tn}_N"] = int(len(r_to))
            row[f"TO_{tn}_WR"] = round(float((r_to > 0).mean() * 100.0), 1) if len(r_to) else 0.0
            row[f"TO_{tn}_Mean80"] = round(float(np.mean(r_to)), 2) if len(r_to) else 0.0

    # Overlap & Empty-day coverage vs L5.3
    c_ets = set(pool_by_ent.keys())
    l53_ets = l53_ctx["ent_set"]
    l53_empty_ets = l53_ctx["empty_ent_set"]
    l53_idle_ets = l53_ctx["idle_1s_ent_set"]
    row["L53_Date_Overlap_Pct"] = round(len(c_ets & l53_ets) / max(len(c_ets), 1) * 100.0, 1)
    row["L53_Empty_Cov_Pct"] = round(len((c_ets - l53_ets) & l53_empty_ets) / max(len(l53_empty_ets), 1) * 100.0, 1)
    row["L53_1S_Idle_Cov_Pct"] = round(len(c_ets & l53_idle_ets) / max(len(l53_idle_ets), 1) * 100.0, 1)
    return row, tdf, tr_1s[80.0]


def _replay_1s_trades(
    traces: dict[int, tuple[int, np.ndarray, float, int]], dates: np.ndarray, i0: int, i1: int,
) -> tuple[set[int], pd.DataFrame]:
    held_ets: set[int] = set()
    recs: list[dict[str, Any]] = []
    t = i0
    while t < i1:
        tr = traces.get(t)
        if tr is None or tr[3] < i0:
            t += 1
            continue
        ex_t, _, net_r, _ = tr
        for d in range(t, min(ex_t, i1) + 1):
            held_ets.add(d)
        recs.append({"et": t, "entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i1)]), "ret": float(net_r)})
        t = ex_t + 1
    return held_ets, pd.DataFrame(recs)
def _sim_1s_l53_filler(
    px: dict[str, Any], l53_pool: dict[int, tuple[int, int, int, str]],
    fill_pool: dict[int, tuple[int, int, int, str]],
    i0: int, i1_cut: int, rt_bps: float, yield_to_l53: bool,
    tcache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, int]]:
    """Causal 100% single-slot simulator: L5.3 priority + filler on empty days (+ optional next-day yield)."""
    dates, ht, ao, ac_ff, is_zt, is_dt, sell_o = (
        px["dates"], px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["is_dt"], px["sellable_open"]
    )
    cb, cs = calc_fee_rates(rt_bps)
    Tw = i1_cut - i0 + 1
    dr = np.zeros(Tw, dtype=np.float64)
    hf = np.zeros(Tw, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    stats = {"n_l53": 0, "n_fill": 0, "n_yields": 0, "n_yield_blocked": 0, "n_l53_missed": 0}

    # Pre-check which days have L5.3 signal (whose entry is t+1, i.e., sig_ti == t)
    l53_by_sig: dict[int, int] = {et - 1: et for et in l53_pool if et > 0}
    cash = 1.0
    pos: dict[str, Any] | None = None
    last_ex = -999

    for wt, t in enumerate(range(i0, i1_cut + 1)):
        ds_t = str(dates[t])
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else pos["sh"] * pos["last_ac"])
        is_924 = CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI

        # 1. Check pending exit or yield exit at today's open t
        if pos is not None and (pos["pending"] or pos["yield_exit"]):
            m = pos["m"]
            if ht[t, m] and sell_o[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - cs)
                trades.append({
                    "et": pos["ent_t"], "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": ds_t, "ret": proc / pos["cb_val"] - 1.0, "src": pos["src"],
                })
                cash = proc
                was_yield = pos["yield_exit"]
                pos = None
                last_ex = t - 1 if was_yield else t
            elif pos["yield_exit"]:
                pos["yield_exit"] = False
                stats["n_yield_blocked"] += 1

        # 2. Entry at t open if pos is None
        if t < i1_cut and not is_924:
            if pos is None and (t - last_ex >= 1):
                picked = None
                src = ""
                if t in l53_pool and l53_pool[t][0] >= i0:
                    picked, src = l53_pool[t], "L53"
                elif t in fill_pool and fill_pool[t][0] >= i0:
                    picked, src = fill_pool[t], "FILL"
                if picked is not None:
                    _, m, hb_i, exm = picked
                    px_e = float(ao[t, m])
                    if np.isfinite(px_e) and px_e > 0:
                        pos = {
                            "m": m, "ent_t": t, "px_in": px_e, "cb_val": cash,
                            "sh": (cash / (1.0 + cb)) / px_e, "last_ac": px_e, "pk": 0.0,
                            "pending": False, "yield_exit": False, "hb": hb_i, "exm": exm, "src": src,
                        }
                        cash = 0.0
                        stats["n_l53" if src == "L53" else "n_fill"] += 1
            elif pos is not None and pos["src"] == "FILL" and t in l53_pool:
                stats["n_l53_missed"] += 1
        # 3. End-of-day MTM and exit / next-day yield checks
        if pos is not None:
            m = pos["m"]
            hf[wt] = 1.0
            cur_ac = float(ac_ff[t, m]) if (ht[t, m] and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = pos["sh"] * cur_ac
            can_close = ht[t, m] and (not bool(is_dt[t, m]))
            age = t - pos["ent_t"] + 1
            if t == i1_cut or (pos["exm"] == "close_n" and age >= pos["hb"] and can_close and not pos["pending"]):
                proc = end_eq * (1.0 - cs)
                trades.append({
                    "et": pos["ent_t"], "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": ds_t, "ret": proc / pos["cb_val"] - 1.0, "src": pos["src"],
                })
                cash, pos, last_ex, end_eq = proc, None, t, proc
            elif not pos["pending"]:
                cr = cur_ac / pos["px_in"] - 1.0
                pos["pk"] = max(pos["pk"], cr)
                zt_d = bool(is_zt[t, m])
                exm, hb = pos["exm"], pos["hb"]
                if exm == "l52_trail":
                    if not (zt_d and age < hb + 3):
                        win = ac_ff[max(0, t - 4) : t + 1, m]
                        fin = np.isfinite(win) & (win > 0)
                        m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                        if (not zt_d and age >= 4 and pos["pk"] >= 0.20 and cr < pos["pk"] - 0.09 and cur_ac < m5 * 0.998) or (age >= hb):
                            pos["pending"] = True
                elif exm == "fast_trail":
                    if not (zt_d and age < hb + 2):
                        if (not zt_d and age >= 2 and pos["pk"] >= 0.12 and cr < pos["pk"] - 0.06) or (age >= hb):
                            pos["pending"] = True
                elif exm == "fast_trail_sp":
                    if not (zt_d and age < hb + 2):
                        if (not zt_d and age >= 2 and pos["pk"] >= 0.10 and cr < pos["pk"] - 0.05) or (age >= hb):
                            pos["pending"] = True
                if yield_to_l53 and pos["src"] == "FILL" and (t in l53_by_sig) and (not pos["pending"]):
                    pos["yield_exit"] = True
                    stats["n_yields"] += 1
        else:
            end_eq = cash
        dr[wt] = end_eq / max(prev_eq, 1e-12) - 1.0
    return dr, hf, pd.DataFrame(trades), stats


def eval_l53_plus_filler(
    px: dict[str, Any], l53_df: pd.DataFrame, fill_df: pd.DataFrame,
    name: str, family: str, yield_to_l53: bool, end_date: str = FULL_END,
) -> dict[str, Any]:
    """Evaluate L5.3 + Empty-Day Filler across EW / 2Slot / Act_1S & 80/120/150/200bps."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    Tw = i1_cut + 1
    d_cut, c_cut = dates[:Tw], c300[:Tw]

    l53_s = _cand_df_to_pool(l53_df, px, end_date)
    fill_s = _cand_df_to_pool(fill_df, px, end_date)
    l53_ets = set(l53_s["ent_ti"].tolist()) if not l53_s.empty else set()
    fill_empty = fill_s[~fill_s["ent_ti"].isin(l53_ets)].copy() if not fill_s.empty else pd.DataFrame()
    comb_s = pd.concat([l53_s, fill_empty], ignore_index=True) if not fill_empty.empty else l53_s.copy()

    l53_top1_map = {
        int(et): (int(g.iloc[0]["sig_ti"]), int(g.iloc[0]["j"]), int(g.iloc[0]["hold_d"]), str(g.iloc[0]["exit_mode"]))
        for et, g in l53_s.groupby("ent_ti", sort=True)
    } if not l53_s.empty else {}
    fill_top1_map = {
        int(et): (int(g.iloc[0]["sig_ti"]), int(g.iloc[0]["j"]), int(g.iloc[0]["hold_d"]), str(g.iloc[0]["exit_mode"]))
        for et, g in fill_empty.groupby("ent_ti", sort=True)
    } if not fill_empty.empty else {}

    tcache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]] = {}
    pool_comb: dict[int, list[tuple[int, int, int, str]]] = {}
    for et, g in comb_s.groupby("ent_ti", sort=True):
        pool_comb[int(et)] = [(int(r.sig_ti), int(r.j), int(r.hold_d), str(r.exit_mode)) for r in g.itertuples(index=False)]

    fees = {b: calc_fee_rates(b) for b in FEE_TIERS}
    day_ew = {b: [[] for _ in range(Tw)] for b in FEE_TIERS}
    ew_recs80: list[dict[str, Any]] = []
    for et, cands in sorted(pool_comb.items()):
        sti, mj, hb_i, exm = cands[0]
        for b in FEE_TIERS:
            cb, cs = fees[b]
            k = (mj, et, hb_i, exm, float(b))
            if k not in tcache:
                tcache[k] = trace_trade_unified(px, mj, et, i1_cut, hb_i, exm, cb, cs)
            ex_t, dr_t, net_t = tcache[k]
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    day_ew[b][et + si].append(float(rv))
            if b == 80.0:
                ew_recs80.append({"et": et, "entry_date": str(d_cut[et]), "exit_date": str(d_cut[min(ex_t, i1_cut)]), "ret": float(net_t)})
    hf_ew = np.array([1.0 if x else 0.0 for x in day_ew[80.0]], dtype=np.float64)
    p_ew = {b: np.array([float(np.mean(x)) if x else 0.0 for x in day_ew[b]], dtype=np.float64) for b in FEE_TIERS}
    ew_df80 = pd.DataFrame(ew_recs80)
    ew_traces80: dict[int, tuple[int, np.ndarray, float, int]] = {}
    for et, cands in sorted(pool_comb.items()):
        sti, mj, hb_i, exm = cands[0]
        ex_t, dr_t, net_t = tcache[(mj, et, hb_i, exm, 80.0)]
        ew_traces80[et] = (ex_t, dr_t, net_t, sti)

    row: dict[str, Any] = {
        "Family": family, "Spec": name, "nDays": len(pool_comb),
        "L53_Date_Overlap_Pct": 0.0, "L53_Empty_Cov_Pct": 0.0, "L53_1S_Idle_Cov_Pct": 0.0,
    }
    for wn, lo, hi in WINDOWS:
        hi_c = min(hi, end_date)
        i0_w = int(np.searchsorted(d_cut, lo, side="left"))
        i1_w = int(np.searchsorted(d_cut, hi_c, side="right")) - 1
        for b in FEE_TIERS:
            bi = int(b)
            ew_m = ref._slice_metrics(d_cut, p_ew[b], hf_ew, c_cut, ew_df80 if bi == 80 else pd.DataFrame(), lo, hi_c)
            row[f"{wn}_EW{bi}"] = ew_m["mult"]
            if i0_w < i1_w:
                s2_dr, s2_hf, s2_df = _eval_k_slot_cand(px, pool_comb, i0_w, i1_w, 2, b, tcache)
                s2_m = ref._slice_metrics(d_cut[i0_w : i1_w + 1], s2_dr, s2_hf, c_cut[i0_w : i1_w + 1], s2_df, lo, hi_c)
                a1_dr, a1_hf, a1_df, a1_st = _sim_1s_l53_filler(px, l53_top1_map, fill_top1_map, i0_w, i1_w, b, yield_to_l53, tcache)
                a1_m = ref._slice_metrics(d_cut[i0_w : i1_w + 1], a1_dr, a1_hf, c_cut[i0_w : i1_w + 1], a1_df, lo, hi_c)
            else:
                s2_m = {"mult": 1.0, "ex300_pct": 0.0, "mdd_pct": 0.0}
                a1_m = {"mult": 1.0, "ex300_pct": 0.0, "mdd_pct": 0.0, "wr_pct": 0.0, "n": 0}
                a1_df, a1_st = pd.DataFrame(), {"n_l53": 0, "n_fill": 0, "n_yields": 0, "n_l53_missed": 0}
            row[f"{wn}_2S{bi}"] = s2_m["mult"]
            row[f"{wn}_1S{bi}"] = a1_m["mult"]
            if bi == 80:
                sub_ew = ew_df80[(ew_df80["entry_date"] >= lo) & (ew_df80["entry_date"] <= hi_c)] if not ew_df80.empty else ew_df80
                r_ew = sub_ew["ret"].to_numpy(np.float64) if len(sub_ew) else np.array([], dtype=np.float64)
                r_a1 = a1_df["ret"].to_numpy(np.float64) if not a1_df.empty else np.array([], dtype=np.float64)
                row[f"{wn}_n"] = int(len(sub_ew))
                row[f"{wn}_EW80_Ex300"] = ew_m["ex300_pct"]
                row[f"{wn}_EW80_MDD"] = ew_m["mdd_pct"]
                row[f"{wn}_EW80_WR"] = ew_m["wr_pct"]
                row[f"{wn}_EW80_Mean"] = round(float(np.mean(r_ew) * 100.0), 2) if len(r_ew) else 0.0
                row[f"{wn}_EW80_Med"] = round(float(np.median(r_ew) * 100.0), 2) if len(r_ew) else 0.0
                row[f"{wn}_EW80_Ex3"] = _ew_direct_ex_k(ew_traces80, ew_df80, d_cut, hf_ew, c_cut, lo, hi_c, 3)
                row[f"{wn}_EW80_Ex5"] = _ew_direct_ex_k(ew_traces80, ew_df80, d_cut, hf_ew, c_cut, lo, hi_c, 5)
                row[f"{wn}_2S80_Ex300"] = s2_m["ex300_pct"]
                row[f"{wn}_2S80_MDD"] = s2_m["mdd_pct"]
                row[f"{wn}_1S80_n"] = a1_m["n"]
                row[f"{wn}_1S80_WR"] = a1_m["wr_pct"]
                row[f"{wn}_1S80_MDD"] = a1_m["mdd_pct"]
                row[f"{wn}_1S80_Ex300"] = a1_m["ex300_pct"]
                row[f"{wn}_1S80_Mean"] = round(float(np.mean(r_a1) * 100.0), 2) if len(r_a1) else 0.0
                row[f"{wn}_1S80_Ex3"], _ = _direct_ex_top_k(r_a1, 3)
                row[f"{wn}_1S80_Ex5"], _ = _direct_ex_top_k(r_a1, 5)
                if wn == "FULL":
                    row["Comb_Fill_N"] = int(a1_st["n_fill"])
                    row["Comb_Yield_N"] = int(a1_st["n_yields"])
                    row["Comb_L53_Missed"] = int(a1_st["n_l53_missed"])
            elif bi == 120:
                row[f"{wn}_EW120_Ex300"] = ew_m["ex300_pct"]
                row[f"{wn}_1S120_Ex300"] = a1_m["ex300_pct"]
    return row


def eval_paired_exit_tree(
    cands_df: pd.DataFrame, px: dict[str, Any], name: str,
    base_exit: tuple[int, str], alt_exits: list[tuple[int, str]],
    end_date: str = FULL_END, rt_bps: float = 80.0,
) -> list[dict[str, Any]]:
    """Fixed-Buy Paired Exit Mirror (Delta r_i = r_alt(i) - r_base(i)) across DEV25 and OOS26."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    sub = _cand_df_to_pool(cands_df, px, end_date)
    if sub.empty:
        return []
    top1 = sub.drop_duplicates("ent_ti", keep="first").reset_index(drop=True)
    cb, cs = calc_fee_rates(rt_bps)

    def _run_ex(hb: int, exm: str) -> np.ndarray:
        out = np.zeros(len(top1), dtype=np.float64)
        for i, r in enumerate(top1.itertuples(index=False)):
            _, _, net_r = trace_trade_unified(px, int(r.j), int(r.ent_ti), i1_cut, hb, exm, cb, cs)
            out[i] = net_r
        return out

    base_r = _run_ex(*base_exit)
    ed = top1["ent_date"].astype(str).to_numpy()
    rows: list[dict[str, Any]] = []
    for hb, exm in [base_exit] + alt_exits:
        alt_r = base_r if (hb, exm) == base_exit else _run_ex(hb, exm)
        dr = (alt_r - base_r) * 100.0
        for wn, lo, hi in [("DEV25", IS_LO, DEV_END), ("OOS26", OOS_LO, end_date), ("FULL", IS_LO, end_date)]:
            m = (ed >= lo) & (ed <= hi)
            if not m.any():
                continue
            dr_w, ar_w = dr[m], alt_r[m] * 100.0
            ex1_dr = float(np.mean(np.sort(dr_w)[:-1])) if len(dr_w) > 1 else float(np.mean(dr_w))
            rows.append({
                "Candidate": name, "BaseExit": f"{base_exit[1]}_{base_exit[0]}d",
                "Exit": f"{exm}_{hb}d", "Window": wn, "N": int(m.sum()),
                "Mean_Ret80_pct": round(float(np.mean(ar_w)), 2),
                "WR_pct": round(float((ar_w > 0).mean() * 100.0), 1),
                "Delta_Mean_pp": round(float(np.mean(dr_w)), 3),
                "Delta_ExTop1_pp": round(ex1_dr, 3),
                "Delta_WR_pct": round(float((dr_w > 0).mean() * 100.0), 1) if (hb, exm) != base_exit else 0.0,
            })
    return rows
