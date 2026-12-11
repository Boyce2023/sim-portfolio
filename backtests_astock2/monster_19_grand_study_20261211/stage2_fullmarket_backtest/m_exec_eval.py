#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m_exec_eval.py — Causal execution simulator, D15 metrics, and paired exit mirrors."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from typing import Any
import numpy as np
import pandas as pd

from m_px_hub import calc_fee_rates

CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"


def trace_trade(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int,
    exit_mode: str, c_buy: float = 0.00125, c_sell: float = 0.00175,
) -> tuple[int, np.ndarray, float, str]:
    """Causal daily MTM & open-exit trade tracer with strict limit-down/halt deferral."""
    ht, ao, ac_ff = px["ht"], px["ao"], px["ac_ff"]
    is_zt, sell_o = px["is_zt"], px["sellable_open"]
    d_ma5 = px["tech"]["dist_ma5"]
    d_ma10 = px["tech"]["dist_ma10"]
    px_in = float(ao[ent_t, m])
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px, reason = i1_cut, px_in, "END_CUT"

    is_fix = exit_mode.startswith("FIX_")
    fix_h = int(exit_mode.split("_")[1][:-1]) if is_fix else 0
    hb_map = {
        "MA5_BRK": 60, "MA10_BRK": 60, "NON_ZT": 40, "ZT_MA5": 60,
        "THICK_20_10_H20": 20, "THICK_20_10_H30": 30, "THICK_20_10_H40": 40,
        "L41_E0_15D": 15, "L41_E0_20D": 20, "WAVE_MA10_H25": 25,
    }
    hb = hb_map.get(exit_mode, 20)

    for d in range(ent_t, i1_cut + 1):
        # 1. Fixed-day open exit or pending exit from prior close
        need_open_exit = pending or (is_fix and (d - ent_t) >= fix_h)
        if need_open_exit and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            reason = f"{exit_mode}_OPEN" if not pending else reason
            break

        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq

        if d == i1_cut:
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t, reason = i1_cut, "END_CUT"
            break

        if not is_fix and not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            dm5 = float(d_ma5[d, m]) if np.isfinite(d_ma5[d, m]) else 0.0
            dm10 = float(d_ma10[d, m]) if np.isfinite(d_ma10[d, m]) else 0.0
            if exit_mode == "NON_ZT":
                if (not zt_d and ht[d, m]) or age >= hb:
                    pending, reason = True, ("NON_ZT" if not zt_d else "MAX_HB")
            elif exit_mode == "MA5_BRK":
                if (not zt_d and ht[d, m] and age >= 2 and dm5 < -0.002) or age >= hb:
                    pending, reason = True, ("MA5_BRK" if age < hb else "MAX_HB")
            elif exit_mode == "MA10_BRK":
                if (not zt_d and ht[d, m] and age >= 2 and dm10 < -0.002) or age >= hb:
                    pending, reason = True, ("MA10_BRK" if age < hb else "MAX_HB")
            elif exit_mode == "ZT_MA5":
                if not (zt_d and age < hb):
                    if (not zt_d and ht[d, m] and age >= 2 and dm5 < -0.002) or age >= hb:
                        pending, reason = True, ("ZT_MA5_BRK" if age < hb else "MAX_HB")
            elif exit_mode.startswith("THICK_20_10_"):
                if not (zt_d and age < hb + 5):
                    if (not zt_d and age >= 4 and pk >= 0.20 and cr < pk - 0.10 and dm5 < -0.002) or age >= hb:
                        pending, reason = True, ("THICK_TRAIL" if age < hb else "MAX_HB")
            elif exit_mode.startswith("L41_E0_"):
                if not (zt_d and age < hb + 3):
                    win = ac_ff[max(0, d - 4) : d + 1, m]
                    fin = np.isfinite(win) & (win > 0)
                    m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                    if (not zt_d and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and cur_ac < m5 * 0.998) or age >= hb:
                        pending, reason = True, ("L41_HARV" if age < hb else "MAX_HB")
            elif exit_mode == "WAVE_MA10_H25":
                if not (zt_d and age < hb + 5):
                    if (not zt_d and age >= 4 and pk >= 0.15 and cr < pk - 0.12 and dm10 < -0.002) or age >= hb:
                        pending, reason = True, ("WAVE_TRAIL" if age < hb else "MAX_HB")

    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r, reason


def slice_metrics(
    dates: np.ndarray, daily_ret: np.ndarray, held: np.ndarray, c300: np.ndarray,
    trades_df: pd.DataFrame, lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    """Compute D15 metrics over [lo, hi], optionally excluding 2024-09-24..2024-10-10."""
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m = m & (~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI)))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {
            "mult": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0,
            "wr_pct": 0.0, "pnl_ratio": 0.0, "mean_ret_pct": 0.0,
            "c300_pct": 0.0, "ex300_pct": 0.0, "ex3_mult": 1.0, "ex5_mult": 1.0,
            "n": 0, "in_mkt_pct": 0.0,
        }
    dr = daily_ret[idx]
    hf = held[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)

    if not trades_df.empty:
        ed = trades_df["entry_date"].astype(str)
        mt = (ed >= lo) & (ed <= hi)
        if excl_924:
            mt = mt & (~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI)))
        sub = trades_df[mt]
    else:
        sub = trades_df
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        mean_r = float(np.mean(rets) * 100.0)
        pos_r, neg_r = rets[rets > 0], rets[rets < 0]
        pnl_r = float(np.mean(pos_r) / abs(np.mean(neg_r))) if (len(pos_r) and len(neg_r)) else (9.99 if len(pos_r) else 0.0)
        s1p = np.sort(1.0 + rets)
        ex3 = float(np.prod(s1p[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(s1p[:-5])) if n > 5 else 1.0
    else:
        wr, mean_r, pnl_r, ex3, ex5 = 0.0, 0.0, 0.0, 1.0, 1.0

    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9)) if len(c300) else 1.0
    c300_pct = (cm - 1.0) * 100.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0
    return {
        "mult": round(mult, 4), "cagr_pct": round(cagr, 2), "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2), "wr_pct": round(wr, 1), "pnl_ratio": round(pnl_r, 2),
        "mean_ret_pct": round(mean_r, 3), "c300_pct": round(c300_pct, 1),
        "ex300_pct": round(ex300, 1), "ex3_mult": round(ex3, 4), "ex5_mult": round(ex5, 4),
        "n": n, "in_mkt_pct": round(float((hf > 0).mean() * 100.0), 1),
    }


def build_pool_by_ent(
    df: pd.DataFrame, mask: np.ndarray, score: np.ndarray, tie: np.ndarray, i1_cut: int,
) -> dict[int, list[int]]:
    """Build ordered candidate row indices per entry day ent_ti = sig_ti + 1 (ZERO code6 tie-break!)."""
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    m = mask & buy_ok & (ent_ti >= 1) & (ent_ti < i1_cut) & np.isfinite(score) & np.isfinite(tie)
    idxs = np.flatnonzero(m)
    if not len(idxs):
        return {}
    order = np.lexsort((-tie[idxs], -score[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])
    return {int(et_s[s]): idxs_s[s:e].tolist() for s, e in zip(starts, ends)}


def eval_ew_pool(
    px: dict[str, Any], df: pd.DataFrame, pool_by_ent: dict[int, list[int]],
    exit_mode: str, rt_bps: float, i1_cut: int, max_per_day: int = 999,
    excl_924: bool = True, cache: dict[tuple[int, int, str, float], tuple[int, np.ndarray, float, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Daily equal-weight portfolio across passing picks per entry day."""
    dates = px["dates"][: i1_cut + 1]
    T_w = len(dates)
    c_b, c_s = calc_fee_rates(rt_bps)
    jj = df["j"].to_numpy(np.int32)
    day_r: list[list[float]] = [[] for _ in range(T_w)]
    trades: list[dict[str, Any]] = []
    tr_cache = cache if cache is not None else {}

    for et, rids in sorted(pool_by_ent.items()):
        ds_e = str(dates[et])
        if excl_924 and CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI:
            continue
        chosen = rids[:max_per_day]
        cohort_d: list[np.ndarray] = []
        max_len = 0
        for r in chosen:
            m = int(jj[r])
            key = (et, m, exit_mode, float(rt_bps))
            if key not in tr_cache:
                tr_cache[key] = trace_trade(px, m, et, i1_cut, exit_mode, c_b, c_s)
            ex_t, d_rets, net_r, rsn = tr_cache[key]
            cohort_d.append(d_rets)
            max_len = max(max_len, len(d_rets))
            trades.append({
                "entry_date": ds_e, "sig_date": str(df["date"].iat[r]),
                "exit_date": str(dates[min(ex_t, i1_cut)]),
                "code6": str(df["code6"].iat[r]), "name": str(df["name"].iat[r]),
                "ret": float(net_r), "days": int(ex_t - et), "reason": rsn,
                "ent_t": int(et), "ex_t": int(ex_t), "m": m,
            })
        for s_i in range(max_len):
            if et + s_i >= T_w:
                break
            vals = [dr[s_i] for dr in cohort_d if s_i < len(dr)]
            if vals:
                day_r[et + s_i].append(float(np.mean(vals)))

    p_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r], dtype=np.float64)
    return p_dr, hf, pd.DataFrame(trades)


def eval_k_slot(
    px: dict[str, Any], df: pd.DataFrame, pool_by_ent: dict[int, list[int]],
    exit_mode: str, rt_bps: float, K: int, i0: int, i1_cut: int, excl_924: bool = True,
    cache: dict[tuple[int, int, str, float], tuple[int, np.ndarray, float, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Causal K-slot rolling portfolio (1/K capital per slot; cash earns 0%)."""
    dates = px["dates"][: i1_cut + 1]
    c_b, c_s = calc_fee_rates(rt_bps)
    jj = df["j"].to_numpy(np.int32)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    T_w = i1_cut - i0 + 1
    slot_dr = np.zeros((K, T_w), dtype=np.float64)
    slot_act = np.zeros((K, T_w), dtype=bool)
    busy, held_j = [-1] * K, [-1] * K
    trades: list[dict[str, Any]] = []
    tr_cache = cache if cache is not None else {}

    for t in range(i0, i1_cut):
        ds_t = str(dates[t])
        if excl_924 and CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI:
            continue
        free_s = [k for k in range(K) if t > busy[k]]
        if not free_s or t not in pool_by_ent:
            continue
        hj = {held_j[k] for k in range(K) if busy[k] >= t and held_j[k] >= 0}
        chosen_r = next((rid for rid in pool_by_ent[t] if int(sig_ti[rid]) >= i0 and int(jj[rid]) not in hj), -1)
        if chosen_r < 0:
            continue
        m = int(jj[chosen_r])
        key = (t, m, exit_mode, float(rt_bps))
        if key not in tr_cache:
            tr_cache[key] = trace_trade(px, m, t, i1_cut, exit_mode, c_b, c_s)
        ex_t, d_rets, net_r, rsn = tr_cache[key]
        k0 = free_s[0]
        dur = min(len(d_rets), i1_cut - t + 1)
        slot_dr[k0, t - i0 : t - i0 + dur] = d_rets[:dur]
        slot_act[k0, t - i0 : t - i0 + dur] = True
        busy[k0], held_j[k0] = int(ex_t), m
        trades.append({
            "slot": k0 + 1, "entry_date": ds_t, "sig_date": str(df["date"].iat[chosen_r]),
            "exit_date": str(dates[min(ex_t, i1_cut)]),
            "code6": str(df["code6"].iat[chosen_r]), "name": str(df["name"].iat[chosen_r]),
            "ret": float(net_r), "days": int(ex_t - t), "reason": rsn,
            "ent_t": int(t), "ex_t": int(ex_t), "m": m,
        })
    return np.mean(slot_dr, axis=0), np.any(slot_act, axis=0).astype(np.float64), pd.DataFrame(trades)


def eval_paired_exits(
    nm: str, df: pd.DataFrame, pool_by_ent: dict[int, list[int]], px: dict[str, Any],
    i1_cut: int, exit_modes: list[str], base_mode: str = "FIX_10D",
    top1_only: bool = True, windows_override: list[tuple[str, str, str]] | None = None,
) -> pd.DataFrame:
    """Fixed-buy paired exit difference mirror across exit modes vs `base_mode`."""
    dates = px["dates"][: i1_cut + 1]
    jj = df["j"].to_numpy(np.int32)
    entries: list[tuple[int, int, str]] = []
    for et, rids in sorted(pool_by_ent.items()):
        ds_e = str(dates[et])
        if (CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI) or et >= i1_cut - 1:
            continue
        for r in (rids[:1] if top1_only else rids):
            entries.append((et, int(jj[r]), ds_e))
    if not entries:
        return pd.DataFrame()
    ed_arr = np.array([e[2] for e in entries])
    wins = windows_override or [
        ("IS_21_23", "2021-01-04", "2023-12-31"),
        ("VAL_24_25", "2024-01-01", "2025-12-31"),
        ("OOS_26", "2026-01-01", str(dates[i1_cut])),
    ]
    rows: list[dict[str, Any]] = []
    for bps in (80, 120):
        cb, cs = calc_fee_rates(float(bps))
        rets_by_m: dict[str, np.ndarray] = {}
        for em in exit_modes:
            arr = np.empty(len(entries), dtype=np.float64)
            for i, (et, mj, _) in enumerate(entries):
                _, _, nr, _ = trace_trade(px, mj, et, i1_cut, em, cb, cs)
                arr[i] = nr
            rets_by_m[em] = arr
        for em in exit_modes:
            diff = (rets_by_m[em] - rets_by_m[base_mode]) * 100.0
            for wnm, lo, hi in wins:
                wm = (ed_arr >= lo) & (ed_arr <= hi)
                if not wm.any():
                    continue
                dv, rv = diff[wm], rets_by_m[em][wm] * 100.0
                nz = dv[np.abs(dv) > 1e-9]
                ex1_dv = np.delete(dv, int(np.argmax(dv))) if len(dv) > 1 else dv
                rows.append({
                    "Track": nm, "bps": bps, "Exit": em, "Base": base_mode, "Win": wnm,
                    "N": int(wm.sum()), "Mean_r%": round(float(rv.mean()), 3),
                    "WR%": round(float((rv > 0).mean() * 100.0), 1),
                    "Delta_Mean_pp": round(float(dv.mean()), 3),
                    "Delta_Med_pp": round(float(np.median(dv)), 3),
                    "Delta_ExTop1_pp": round(float(ex1_dv.mean()), 3),
                    "Chg_N": int(len(nz)), "Chg_WR%": round(float((nz > 0).mean() * 100.0), 1) if len(nz) else 0.0,
                })
    return pd.DataFrame(rows)


def eval_full_d15(
    nm: str, df: pd.DataFrame, pool_by_ent: dict[int, list[int]], exit_mode: str,
    px: dict[str, Any], i1_cut: int, include_oos: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute complete D15 metrics across IS/VAL/(optional OOS26/FULL) at 30/80/120bps."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    windows = [
        ("IS_21_23", "2021-01-04", "2023-12-31", True),
        ("VAL_24_25_EX924", "2024-01-01", "2025-12-31", True),
        ("VAL_24_25_FULL", "2024-01-01", "2025-12-31", False),
    ]
    if include_oos:
        windows.extend([
            ("OOS_26_1202", "2026-01-01", "2026-12-02", True),
            ("OOS_26_FULL", "2026-01-01", str(dates[i1_cut]), True),
            ("FULL_21_26_EX924", "2021-01-04", str(dates[i1_cut]), True),
            ("FULL_21_26_ALL", "2021-01-04", str(dates[i1_cut]), False),
        ])
    else:
        windows.append(("DEV_21_25_EX924", "2021-01-04", "2025-12-31", True))

    rows: list[dict[str, Any]] = []
    cache: dict[tuple[int, int, str, float], tuple[int, np.ndarray, float, str]] = {}
    out_vecs: dict[str, Any] = {}
    for bps in (30, 80, 120):
        dr_p_ex, hf_p_ex, tr_p_ex = eval_ew_pool(px, df, pool_by_ent, exit_mode, float(bps), i1_cut, 999, True, cache)
        dr_1_ex, hf_1_ex, tr_1_ex = eval_ew_pool(px, df, pool_by_ent, exit_mode, float(bps), i1_cut, 1, True, cache)
        dr_2s, hf_2s, tr_2s = eval_k_slot(px, df, pool_by_ent, exit_mode, float(bps), 2, 0, i1_cut, True, cache)
        dr_1s, hf_1s, tr_1s = eval_k_slot(px, df, pool_by_ent, exit_mode, float(bps), 1, 0, i1_cut, True, cache)
        dr_p_al, hf_p_al, tr_p_al = eval_ew_pool(px, df, pool_by_ent, exit_mode, float(bps), i1_cut, 999, False, cache)
        dr_1_al, hf_1_al, tr_1_al = eval_ew_pool(px, df, pool_by_ent, exit_mode, float(bps), i1_cut, 1, False, cache)
        dr_2s_al, hf_2s_al, tr_2s_al = eval_k_slot(px, df, pool_by_ent, exit_mode, float(bps), 2, 0, i1_cut, False, cache)
        dr_1s_al, hf_1s_al, tr_1s_al = eval_k_slot(px, df, pool_by_ent, exit_mode, float(bps), 1, 0, i1_cut, False, cache)
        if bps in (30, 80):
            out_vecs[f"ew1_dr_{bps}"] = dr_1_ex
            out_vecs[f"tr_1s_{bps}"] = tr_1s
            out_vecs[f"tr_ew1_{bps}"] = tr_1_ex
            out_vecs[f"tr_2s_{bps}"] = tr_2s
            out_vecs[f"tr_pool_{bps}"] = tr_p_ex

        for wnm, lo, hi, ex924 in windows:
            src_list = [
                ("EW_Pool", dr_p_ex, hf_p_ex, tr_p_ex) if ex924 else ("EW_Pool", dr_p_al, hf_p_al, tr_p_al),
                ("EW_Top1", dr_1_ex, hf_1_ex, tr_1_ex) if ex924 else ("EW_Top1", dr_1_al, hf_1_al, tr_1_al),
                ("2Slot", dr_2s, hf_2s, tr_2s) if ex924 else ("2Slot", dr_2s_al, hf_2s_al, tr_2s_al),
                ("Act_1S", dr_1s, hf_1s, tr_1s) if ex924 else ("Act_1S", dr_1s_al, hf_1s_al, tr_1s_al),
            ]
            for port_nm, dr_v, hf_v, tr_v in src_list:
                if wnm.startswith(("OOS_26", "VAL_")) and port_nm in ("2Slot", "Act_1S"):
                    i0_w = int(np.searchsorted(dates, lo, side="left"))
                    k_s = 2 if port_nm == "2Slot" else 1
                    dr_o, hf_o, tr_o = eval_k_slot(px, df, pool_by_ent, exit_mode, float(bps), k_s, i0_w, i1_cut, ex924, cache)
                    met = slice_metrics(dates[i0_w : i1_cut + 1], dr_o, hf_o, c300[i0_w : i1_cut + 1], tr_o, lo, hi, ex924)
                else:
                    met = slice_metrics(dates, dr_v, hf_v, c300, tr_v, lo, hi, ex924)
                rows.append({"Track": nm, "Exit": exit_mode, "bps": bps, "Window": wnm, "Port": port_nm, **met})
    return rows, out_vecs
