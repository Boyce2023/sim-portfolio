#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w2a_eval_lib.py — Causal 5m Execution, Paired Delta-r Mirror & D15 Referee Library."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

HHMM_LIST = [
    935, 940, 945, 950, 955, 1000, 1005, 1010, 1015, 1020, 1025, 1030,
    1035, 1040, 1045, 1050, 1055, 1100, 1105, 1110, 1115, 1120, 1125, 1130,
    1305, 1310, 1315, 1320, 1325, 1330, 1335, 1340, 1345, 1350, 1355, 1400,
    1405, 1410, 1415, 1420, 1425, 1430, 1435, 1440, 1445, 1450, 1455, 1500,
]
HHMM_TO_IDX = {h: i for i, h in enumerate(HHMM_LIST)}


def causal_fill_at_next_bar(
    bar: dict[str, np.ndarray],
    trig_idx: int,
    limit_up_raw: float,
    qr_px: float,
) -> tuple[bool, float, float, str]:
    """Check bar `trig_idx + 1` open for causal fill & unbuyable sealed limit-up."""
    fill_idx = trig_idx + 1
    if fill_idx < 0 or fill_idx >= 48:
        return False, np.nan, np.nan, "OOB_BAR"
    op_next = float(bar["open"][fill_idx])
    lo_next = float(bar["low"][fill_idx])
    vol_next = float(bar["volume"][fill_idx])
    if not np.isfinite(op_next) or op_next <= 0 or vol_next <= 0:
        return False, np.nan, np.nan, "NO_TRADE"
    if op_next >= limit_up_raw - 0.01 and lo_next >= limit_up_raw - 0.01:
        return False, np.nan, np.nan, "SEALED_LIMIT_UP"
    p_qfq = op_next * qr_px
    tag = "TOUCH_BOARD" if op_next >= limit_up_raw - 0.01 else "FILLED"
    return True, op_next, p_qfq, tag


def slice_metrics_opt(
    dates: np.ndarray, daily_ret: np.ndarray, held: np.ndarray,
    c300: np.ndarray, trades_df: pd.DataFrame, lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m = m & ~((dates >= ref.CUTOFF_924_LO) & (dates <= ref.CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {"mult": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0,
                "wr_pct": 0.0, "pnl_ratio": 0.0, "ex300_pct": 0.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "n": 0}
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
        ms = (ed >= lo) & (ed <= hi)
        if excl_924:
            ms = ms & ~((ed >= ref.CUTOFF_924_LO) & (ed <= ref.CUTOFF_924_HI))
        sub = trades_df[ms]
    else:
        sub = trades_df
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        pos_r, neg_r = rets[rets > 0], rets[rets < 0]
        pnl_r = float(np.mean(pos_r) / abs(np.mean(neg_r))) if (len(pos_r) and len(neg_r)) else (9.99 if len(pos_r) else 0.0)
        ex3 = float(np.prod(np.sort(1.0 + rets)[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(np.sort(1.0 + rets)[:-5])) if n > 5 else 1.0
    else:
        wr, pnl_r, ex3, ex5 = 0.0, 0.0, 1.0, 1.0
    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9)) if len(c300) else 1.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0
    return {
        "mult": round(mult, 2), "cagr_pct": round(cagr, 2), "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2), "wr_pct": round(wr, 1), "pnl_ratio": round(pnl_r, 2),
        "ex300_pct": round(ex300, 1), "ex3_mult": round(ex3, 2), "ex5_mult": round(ex5, 2), "n": n,
    }


def evaluate_pick_dict(
    px: dict[str, Any],
    day_pools: dict[int, list[dict[str, Any]]],
    select_fn: Callable[[int, list[dict[str, Any]]], dict[str, Any] | None],
    max_date: str,
    i0_start_date: str = "2021-01-04",
    p5_ref: dict[str, list[float]] | None = None,
    excl_924: bool = True,
    use_base_exit_for_slot: bool = False,
) -> dict[str, Any]:
    """Evaluate EW_Top1, Act_1S, 2Slot (30/80/120bps) and MC50_Perturb5 using exact referee logic."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, max_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, i0_start_date, side="left"))
    i0_val = int(np.searchsorted(dates, "2024-01-01", side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    T_w = i1_cut + 1

    fee_map = {bps: calc_fee_rates(float(bps)) for bps in (30, 80, 120)}
    traces: dict[int, dict[int, tuple[int, np.ndarray, float, int]]] = {30: {}, 80: {}, 120: {}}
    day_r: dict[int, list[list[float]]] = {bps: [[] for _ in range(T_w)] for bps in (30, 80, 120)}
    ew_rows: dict[int, list[dict[str, Any]]] = {bps: [] for bps in (30, 80, 120)}
    top1_records: list[dict[str, Any]] = []

    for et in sorted(day_pools):
        if et >= i1_cut or et < i0_full:
            continue
        ds_e = str(dates[et])
        if excl_924 and (ref.CUTOFF_924_LO <= ds_e <= ref.CUTOFF_924_HI):
            continue
        cands = day_pools[et]
        if excl_924:
            cands = [c for c in cands if not c["in_924"]]
        if not cands:
            continue
        pick = select_fn(et, cands)
        if pick is None:
            continue
        if excl_924 and pick.get("in_924", False):
            continue
        m = int(pick["j"])
        hb = int(pick["hd"])
        sig_ti = int(pick["sig_ti"])
        px_in = float(pick["p_fill_qfq"])
        if not np.isfinite(px_in) or px_in <= 0:
            continue
        top1_records.append(pick)

        for bps, (cb, cs) in fee_map.items():
            ex_t, dr, net_r = ref._trace_trade_px(px, m, et, i1_cut, hb, px_in, cb, cs)
            traces[bps][et] = (ex_t, dr, net_r, sig_ti)
            for si, rv in enumerate(dr):
                if et + si < T_w:
                    day_r[bps][et + si].append(float(rv))
            ew_rows[bps].append({"entry_date": ds_e, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r)})

    # Build windows based on max_date
    win_defs = [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"), ("FULL", "2021-01-04", str(dates[i1_cut]))]
    if max_date >= "2026-01-01":
        win_defs.append(("OOS26", "2026-01-01", str(dates[i1_cut])))

    ew_out: dict[str, Any] = {"n_trades": len(top1_records)}
    act1s_out: dict[str, Any] = {}
    for bps in (30, 80, 120):
        p_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[bps]], dtype=np.float64)
        hf = np.array([1.0 if x else 0.0 for x in day_r[bps]], dtype=np.float64)
        ew_df = pd.DataFrame(ew_rows[bps])
        ew_out[bps] = {wn: slice_metrics_opt(dates[:T_w], p_dr, hf, c300[:T_w], ew_df, lo, hi, excl_924=excl_924) for wn, lo, hi in win_defs}

        # 1-Slot replay
        act1s_out[bps] = {}
        for wn, lo, hi in win_defs:
            i_lo = int(np.searchsorted(dates[:T_w], lo, side="left"))
            i_hi = int(np.searchsorted(dates[:T_w], hi, side="right")) - 1
            if i_lo >= i_hi:
                continue
            t_arr = traces[bps]
            # Exact _replay_single_slot with optional excl_924
            T_sub = i_hi - i_lo + 1
            dr_s = np.zeros(T_sub, dtype=np.float64)
            hf_s = np.zeros(T_sub, dtype=np.float64)
            tr_s: list[dict[str, Any]] = []
            t = i_lo
            while t < i_hi:
                tr_x = t_arr.get(t)
                if tr_x is None or tr_x[3] < i_lo:
                    t += 1
                    continue
                ex_t, d_rets, net_r, _ = tr_x
                dur = min(len(d_rets), i_hi - t + 1)
                dr_s[t - i_lo : t - i_lo + dur] = d_rets[:dur]
                hf_s[t - i_lo : t - i_lo + dur] = 1.0
                tr_s.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i_hi)]), "ret": float(net_r)})
                t = ex_t + 1
            act1s_out[bps][wn] = slice_metrics_opt(dates[i_lo : i_hi + 1], dr_s, hf_s, c300[i_lo : i_hi + 1], pd.DataFrame(tr_s), lo, hi, excl_924=excl_924)

    # 2-Slot portfolio (30/80/120bps)
    slot2_out: dict[int, dict[str, Any]] = {}
    for bps, (cb, cs) in fee_map.items():
        T_s = i1_cut - i0_full + 1
        slot_dr = np.zeros((2, T_s), dtype=np.float64)
        slot_act = np.zeros((2, T_s), dtype=bool)
        busy = [-1, -1]
        held_j = [-1, -1]
        tr2: list[dict[str, Any]] = []
        for t in range(i0_full, i1_cut):
            ds_t = str(dates[t])
            if excl_924 and (ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI):
                continue
            free = [k for k in (0, 1) if t > busy[k]]
            if not free or t not in day_pools:
                continue
            hj = {held_j[k] for k in (0, 1) if busy[k] >= t and held_j[k] >= 0}
            cands = [c for c in day_pools[t] if (c["j"] not in hj) and (not (excl_924 and c["in_924"])) and c["sig_ti"] >= i0_full]
            if not cands:
                continue
            pick = select_fn(t, cands)
            if pick is None:
                continue
            m_p = int(pick["j"])
            ex_t, d_rets, net_r = ref._trace_trade_px(px, m_p, t, i1_cut, int(pick["hd"]), float(pick["p_fill_qfq"]), cb, cs)
            k0 = free[0]
            dur = min(len(d_rets), i1_cut - t + 1)
            slot_dr[k0, t - i0_full : t - i0_full + dur] = d_rets[:dur]
            slot_act[k0, t - i0_full : t - i0_full + dur] = True
            busy[k0], held_j[k0] = int(ex_t), m_p
            tr2.append({"entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r)})
        p_dr2 = np.mean(slot_dr, axis=0)
        p_hf2 = np.any(slot_act, axis=0).astype(np.float64)
        tr2_df = pd.DataFrame(tr2)
        d_sub, c_sub = dates[i0_full : i1_cut + 1], c300[i0_full : i1_cut + 1]
        slot2_out[bps] = {wn: slice_metrics_opt(d_sub, p_dr2, p_hf2, c_sub, tr2_df, lo, hi, excl_924=excl_924) for wn, lo, hi in win_defs}

    # MC50_Perturb5 on 30bps traces
    p5_full, r_full = rext.eval_mc50_perturb5_window(traces[30], dates[:T_w], c300[:T_w], i0_full, i1_cut, 0.05, 50, 42, p5_ref.get("FULL") if p5_ref else None)
    p5_val, r_val = rext.eval_mc50_perturb5_window(traces[30], dates[:T_w], c300[:T_w], i0_val, i1_cut, 0.05, 50, 42, p5_ref.get("VAL_OOS") if p5_ref else None)
    p5_o26, r_o26 = (
        rext.eval_mc50_perturb5_window(traces[30], dates[:T_w], c300[:T_w], i0_o26, i1_cut, 0.05, 50, 42, p5_ref.get("OOS26") if p5_ref else None)
        if max_date >= "2026-01-01" else ({}, [])
    )

    return {
        "EW": ew_out,
        "Act_1S": act1s_out,
        "TwoSlot": slot2_out,
        "MC50_Perturb5": {"FULL": p5_full, "VAL": p5_val, "OOS26": p5_o26},
        "perturb5_raw_mults": {"FULL": r_full, "VAL_OOS": r_val, "OOS26": r_o26},
        "top1_records": top1_records,
        "traces_30": traces[30],
    }


def paired_delta_stats(
    base_records: list[dict[str, Any]],
    new_records: list[dict[str, Any]],
    px: dict[str, Any],
    i1_cut: int,
    lo_date: str,
    hi_date: str,
    excl_924: bool = True,
) -> dict[str, Any]:
    """Fixed-signal paired delta_r_i = r_new - r_base on baseline Top1 days within [lo_date, hi_date]."""
    b_map = {r["ent_date"]: r for r in base_records if lo_date <= r["ent_date"] <= hi_date and (not excl_924 or not r["in_924"])}
    n_map = {r["ent_date"]: r for r in new_records if lo_date <= r["ent_date"] <= hi_date and (not excl_924 or not r["in_924"])}
    all_dates = sorted(set(b_map.keys()) | set(n_map.keys()))

    out: dict[str, Any] = {}
    for bps in (30, 80, 120):
        cb, cs = calc_fee_rates(float(bps))
        deltas_all, deltas_changed, deltas_matched = [], [], []
        base_r_all, new_r_all = [], []
        n_filled, n_skipped, n_diff_price, n_diff_stock = 0, 0, 0, 0
        missed_win_rets, skipped_rets = [], []
        for ed in all_dates:
            rb = b_map.get(ed)
            rn = n_map.get(ed)
            if rb is not None:
                _, _, r_b = ref._trace_trade_px(px, int(rb["j"]), int(rb["ent_ti"]), i1_cut, int(rb["hd"]), float(rb["p_fill_qfq"]), cb, cs)
            else:
                r_b = 0.0
            if rn is not None:
                _, _, r_n = ref._trace_trade_px(px, int(rn["j"]), int(rn["ent_ti"]), i1_cut, int(rn["hd"]), float(rn["p_fill_qfq"]), cb, cs)
                n_filled += 1
            else:
                r_n = 0.0
                n_skipped += 1
                if rb is not None:
                    skipped_rets.append(r_b * 100.0)
                    if r_b > 0:
                        missed_win_rets.append(r_b * 100.0)
            dr = (r_n - r_b) * 100.0
            deltas_all.append(dr)
            base_r_all.append(r_b * 100.0)
            new_r_all.append(r_n * 100.0)
            if rb is not None and rn is not None and rb["code6"] == rn["code6"]:
                deltas_matched.append(dr)
            if abs(dr) > 1e-7 or (rb is None) != (rn is None) or (rb and rn and rb["code6"] != rn["code6"]):
                deltas_changed.append(dr)
                if rb and rn and rb["code6"] != rn["code6"]:
                    n_diff_stock += 1
                elif rb and rn:
                    n_diff_price += 1

        d_arr = np.array(deltas_all, dtype=np.float64)
        c_arr = np.array(deltas_changed, dtype=np.float64)
        ex1_all = float(np.sort(d_arr)[:-1].mean()) if len(d_arr) > 1 else np.nan
        ex1_chg = float(np.sort(c_arr)[:-1].mean()) if len(c_arr) > 1 else np.nan
        out[bps] = {
            "n_days": len(all_dates),
            "n_filled": n_filled,
            "n_skipped": n_skipped,
            "fill_rate_pct": round(100.0 * n_filled / max(len(all_dates), 1), 1),
            "n_changed": len(c_arr),
            "n_diff_stock": n_diff_stock,
            "n_diff_price": n_diff_price,
            "base_mean_pct": round(float(np.mean(base_r_all)), 3) if base_r_all else 0.0,
            "new_mean_pct": round(float(np.mean(new_r_all)), 3) if new_r_all else 0.0,
            "delta_all_mean_pp": round(float(d_arr.mean()), 3) if len(d_arr) else 0.0,
            "delta_all_med_pp": round(float(np.median(d_arr)), 3) if len(d_arr) else 0.0,
            "delta_all_exTop1_pp": round(ex1_all, 3) if np.isfinite(ex1_all) else np.nan,
            "delta_chg_mean_pp": round(float(c_arr.mean()), 3) if len(c_arr) else 0.0,
            "delta_chg_med_pp": round(float(np.median(c_arr)), 3) if len(c_arr) else 0.0,
            "delta_chg_exTop1_pp": round(ex1_chg, 3) if np.isfinite(ex1_chg) else np.nan,
            "chg_win_rate_pct": round(float((c_arr > 0).mean() * 100.0), 1) if len(c_arr) else np.nan,
            "skipped_base_mean_pct": round(float(np.mean(skipped_rets)), 2) if skipped_rets else np.nan,
            "skipped_base_wr_pct": round(float((np.array(skipped_rets) > 0).mean() * 100.0), 1) if skipped_rets else np.nan,
            "n_missed_winners": len(missed_win_rets),
        }
    return out
