#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w1a_pol_us_lib.py — RD068 Wave 1A Unified Evaluator, Exit Tree & 5m Helper."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(RD068_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR), str(RD067_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2024-12-31"
VAL_LO, VAL_HI = "2025-01-01", "2025-12-31"
DEV_LO, DEV_HI = "2021-01-04", "2025-12-31"
OOS26_LO, OOS26_HI = "2026-01-01", "2026-12-08"
H2_EXJUL_LO, H2_EXJUL_HI = "2026-08-01", "2026-12-08"
FULL_LO, FULL_HI = "2021-01-04", "2026-12-08"
CUTOFF_924_LO, CUTOFF_924_HI = ref.CUTOFF_924_LO, ref.CUTOFF_924_HI

WINDOWS_ALL = [
    ("IS", IS_LO, IS_HI),
    ("VAL", VAL_LO, VAL_HI),
    ("DEV25", DEV_LO, DEV_HI),
    ("OOS26", OOS26_LO, OOS26_HI),
    ("26H2_exJul", H2_EXJUL_LO, H2_EXJUL_HI),
    ("FULL", FULL_LO, FULL_HI),
]
FRICTIONS = (80.0, 120.0, 150.0, 200.0)


def compute_avm20_matrix(px: dict[str, Any]) -> np.ndarray:
    """Strictly causal 20-day volume-amount ratio matrix [T, N] from px."""
    T, N = int(px["T"]), int(px["N"])
    ht = px["ht"]
    amt = np.where(ht, px["amt_yi"], 0.0).astype(np.float64)
    avm = np.ones((T, N), dtype=np.float32)
    cs_a = np.zeros((T + 1, N), dtype=np.float64)
    cs_c = np.zeros((T + 1, N), dtype=np.int32)
    cs_a[1:] = np.cumsum(amt, axis=0)
    cs_c[1:] = np.cumsum(ht.astype(np.int32), axis=0)
    for t in range(T):
        lo = max(0, t - 19)
        c_w = cs_c[t + 1] - cs_c[lo]
        s_w = cs_a[t + 1] - cs_a[lo]
        ma = np.where(c_w > 0, s_w / np.maximum(c_w, 1), 0.0)
        avm[t] = np.where(ht[t] & (ma > 0.05), amt[t] / np.maximum(ma, 0.05), 1.0)
    return avm


def trace_exit_rule(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int,
    c_buy: float, c_sell: float, cfg: dict[str, Any] | None = None,
    avm20_mat: np.ndarray | None = None,
) -> tuple[int, np.ndarray, float]:
    """Causal T+1 open execution trace supporting E0_BASE and exit tree variants."""
    px_in = float(px["ao"][ent_t, m])
    if cfg is None or cfg.get("mode", "base") == "base":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, c_buy, c_sell)

    ht, ao, ah, al, ac_ff, pac = px["ht"], px["ao"], px["ah"], px["al"], px["ac_ff"], px["pac"]
    is_zt, is_dt, sell_o = px["is_zt"], px["is_dt"], px["sellable_open"]
    mode = str(cfg.get("mode", "trail"))
    zt_ride = int(cfg.get("zt_ride", 3))
    pk_thr = float(cfg.get("pk_thr", 0.20))
    dd_thr = float(cfg.get("dd_thr", 0.09))
    min_age = int(cfg.get("min_age", 4))
    m5_fac = float(cfg.get("m5_fac", 0.998))
    use_m5 = bool(cfg.get("use_m5", True))
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in

    for d in range(ent_t, i1_cut + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        if mode == "open_n" and d >= min(ent_t + hb - 1, i1_cut) and d > ent_t and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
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

        if d == i1_cut or (mode == "close_n" and d >= min(ent_t + hb - 1, i1_cut) and ht[d, m] and (not bool(is_dt[d, m]))):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break

        if not pending and mode not in ("open_n", "close_n"):
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + zt_ride):
                win = ac_ff[max(0, d - 4) : d + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                trig_trail = (not zt_d) and (age >= min_age) and (pk >= pk_thr) and (cr < pk - dd_thr) and ((not use_m5) or (cur_ac < m5 * m5_fac))
                trig_hb = age >= hb
                trig_extra = False
                if not zt_d:
                    if cfg.get("vspike") == "22_r5" and avm20_mat is not None:
                        p_ac = float(pac[d, m]) if np.isfinite(pac[d, m]) and pac[d, m] > 0 else cur_ac
                        r1_d = cur_ac / p_ac - 1.0
                        trig_extra = (age >= 2) and (float(avm20_mat[d, m]) >= 2.2) and (r1_d >= 0.05) and (cr >= 0.12)
                    elif cfg.get("vspike") == "25_clv" and avm20_mat is not None:
                        hi_d, lo_d = float(ah[d, m]), float(al[d, m])
                        clv_d = (cur_ac - lo_d) / max(hi_d - lo_d, 1e-6) if np.isfinite(hi_d) and np.isfinite(lo_d) else 0.5
                        trig_extra = (age >= 2) and (float(avm20_mat[d, m]) >= 2.5) and (clv_d <= 0.40) and (cr >= 0.10)
                    elif cfg.get("vspike") == "20_cr15" and avm20_mat is not None:
                        p_ac = float(pac[d, m]) if np.isfinite(pac[d, m]) and pac[d, m] > 0 else cur_ac
                        r1_d = cur_ac / p_ac - 1.0
                        trig_extra = (age >= 2) and (float(avm20_mat[d, m]) >= 2.0) and (r1_d >= 0.04) and (cr >= 0.15)
                    elif cfg.get("weak") == "d3_m5":
                        trig_extra = (age >= 3) and (cr <= -0.05) and (cur_ac < m5 * 0.99)
                    elif cfg.get("weak") == "d5_m5":
                        trig_extra = (age >= 5) and (cr <= -0.03) and (cur_ac < m5 * 0.99)
                    elif cfg.get("weak") == "d5_neg6":
                        trig_extra = (age >= 5) and (cr <= -0.06)
                    elif cfg.get("weak") == "d1_drop5":
                        trig_extra = (age == 1) and (cr <= -0.05)
                if trig_trail or trig_hb or trig_extra:
                    pending = True

    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def slice_metrics_full(
    dates: np.ndarray, daily_ret: np.ndarray, c300: np.ndarray,
    trades_df: pd.DataFrame, lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    """Slice metrics with optional 924 exclusion, CSI300 net excess, and direct ExTop3/ExTop5."""
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m = m & ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {
            "mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "ex300_pct": 0.0,
            "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0,
            "ex3_mult": 1.0, "ex5_mult": 1.0, "n": 0,
        }
    dr = daily_ret[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)
    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9)) if len(c300) else 1.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0

    if not trades_df.empty:
        ed = trades_df["entry_date"].astype(str)
        mt = (ed >= lo) & (ed <= hi)
        if excl_924:
            mt = mt & ~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI))
        sub = trades_df[mt]
    else:
        sub = trades_df
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        mean_p = float(np.mean(rets) * 100.0)
        med_p = float(np.median(rets) * 100.0)
        s_f = np.sort(1.0 + rets)
        ex3 = float(np.prod(s_f[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(s_f[:-5])) if n > 5 else 1.0
    else:
        wr, mean_p, med_p, ex3, ex5 = 0.0, 0.0, 0.0, 1.0, 1.0
    return {
        "mult": round(mult, 2), "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2),
        "ex300_pct": round(ex300, 1), "wr_pct": round(wr, 1),
        "mean_pct": round(mean_p, 2), "med_pct": round(med_p, 2),
        "ex3_mult": round(ex3, 2), "ex5_mult": round(ex5, 2), "n": n,
    }


def _strip_ew_top_k(
    traces: dict[int, tuple[int, np.ndarray, float, int]],
    dates: np.ndarray, c300: np.ndarray, lo: str, hi: str,
    k_strip: int, excl_924: bool = True,
) -> float:
    """Direct ExTopK on EW without unlocking substitute trades."""
    in_w = [
        (et, tr[2], tr[1]) for et, tr in traces.items()
        if (lo <= str(dates[et]) <= hi) and (not excl_924 or not (CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI))
    ]
    if len(in_w) <= k_strip:
        return 1.0
    in_w.sort(key=lambda x: x[1], reverse=True)
    drop_ets = {x[0] for x in in_w[:k_strip]}
    Tw = len(dates)
    d_r = [[] for _ in range(Tw)]
    for et, (_, dr_t, _, _) in traces.items():
        if et in drop_ets:
            continue
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                d_r[et + si].append(float(rv))
    p_ex = np.array([float(np.mean(x)) if x else 0.0 for x in d_r], dtype=np.float64)
    return slice_metrics_full(dates, p_ex, c300, pd.DataFrame(), lo, hi, excl_924=excl_924)["mult"]


def _eval_2slot_direct(
    pool_by_ent: dict[int, list[tuple[int, int, int]]],
    px: dict[str, Any], dates: np.ndarray, c300: np.ndarray,
    i0: int, i1: int, cb: float, cs: float,
    exit_cfg: dict[str, Any] | None, avm20_mat: np.ndarray | None,
    tcache: dict[tuple[int, int, int, float, float], tuple[int, np.ndarray, float]],
    excl_924: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, list[tuple[int, int, np.ndarray, float]]]:
    """Causal 2-slot replay returning (daily_ret_full_len, trades_df, raw_slot_trades)."""
    Tw = i1 + 1
    slot_dr = np.zeros((2, Tw), dtype=np.float64)
    slots_free, slots_code = [i0, i0], [-1, -1]
    tr_recs: list[dict[str, Any]] = []
    raw_slots: list[tuple[int, int, np.ndarray, float]] = []
    for t in range(i0, i1):
        ds_t = str(dates[t])
        if excl_924 and (CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI):
            continue
        free_s = [s for s in (0, 1) if t >= slots_free[s]]
        cands = pool_by_ent.get(t)
        if not free_s or not cands:
            continue
        held_m = {slots_code[s] for s in (0, 1) if t < slots_free[s]}
        picked = next(((sti, mj, hb_i) for sti, mj, hb_i in cands if sti >= i0 and mj not in held_m), None)
        if picked is None:
            continue
        s = free_s[0]
        sti, mj, hb_i = picked
        ck = (t, mj, hb_i, cb, cs)
        if ck not in tcache:
            tcache[ck] = trace_exit_rule(px, mj, t, i1, hb_i, cb, cs, exit_cfg, avm20_mat)
        ex_t, dr_t, net_r = tcache[ck]
        dur = min(len(dr_t), Tw - t)
        slot_dr[s, t : t + dur] = dr_t[:dur]
        slots_free[s], slots_code[s] = int(ex_t) + 1, mj
        tr_recs.append({"entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1)]), "ret": float(net_r)})
        raw_slots.append((s, t, dr_t[:dur], float(net_r)))
    return 0.5 * slot_dr[0] + 0.5 * slot_dr[1], pd.DataFrame(tr_recs), raw_slots


def _strip_2slot_top_k(
    raw_slots: list[tuple[int, int, np.ndarray, float]],
    dates: np.ndarray, c300: np.ndarray, lo: str, hi: str,
    k_strip: int, excl_924: bool = True,
) -> float:
    """Direct ExTopK on 2Slot realized trades without unlocking substitutes."""
    in_w = [
        (idx, x[3]) for idx, x in enumerate(raw_slots)
        if (lo <= str(dates[x[1]]) <= hi) and (not excl_924 or not (CUTOFF_924_LO <= str(dates[x[1]]) <= CUTOFF_924_HI))
    ]
    if len(in_w) <= k_strip:
        return 1.0
    in_w.sort(key=lambda z: z[1], reverse=True)
    drop_idx = {z[0] for z in in_w[:k_strip]}
    Tw = len(dates)
    sdr = np.zeros((2, Tw), dtype=np.float64)
    for idx, (s, t, dr_seg, _) in enumerate(raw_slots):
        if idx not in drop_idx:
            sdr[s, t : t + len(dr_seg)] = dr_seg
    return slice_metrics_full(dates, 0.5 * sdr[0] + 0.5 * sdr[1], c300, pd.DataFrame(), lo, hi, excl_924=excl_924)["mult"]


def evaluate_unified_from_arrays(
    df: pd.DataFrame, score_vec: np.ndarray, hold_vec: np.ndarray,
    tier_vec: np.ndarray, tie_vec: np.ndarray, veto_mask: np.ndarray | None,
    px: dict[str, Any], label: str, group: str,
    sweet_lo: float = -2.0, sweet_hi: float = 4.5, thr: float = 95.0,
    end_date: str = FULL_HI, exit_cfg: dict[str, Any] | None = None,
    avm20_mat: np.ndarray | None = None, excl_924: bool = True,
    frictions: tuple[float, ...] = FRICTIONS,
) -> tuple[dict[str, Any], pd.DataFrame, dict[int, tuple[int, np.ndarray, float, int]]]:
    """Unified RD068 evaluator across EW / 2Slot / Act_1S and 80/120/150/200 bps."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, FULL_LO, side="left"))
    Tw = i1_cut + 1

    sc = np.asarray(score_vec, dtype=np.float64)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    ds = df["date"].astype(str).to_numpy()
    m_924 = (ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI) if excl_924 else np.zeros(len(df), dtype=bool)
    m_ok = np.isfinite(sc) & (sc >= thr) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= sweet_lo) & (gap <= sweet_hi) & (ds <= end_date)
    idxs = np.flatnonzero(m_ok)

    row: dict[str, Any] = {"Spec": label, "Group": group, "Excl924": excl_924, "nDays": 0}
    if not len(idxs):
        return row, pd.DataFrame(), {}

    tr_v = np.asarray(tier_vec, dtype=np.int32)
    tie_v = np.nan_to_num(np.asarray(tie_vec, dtype=np.float64), nan=0.0)
    c6_v = df["code6"].astype(str).to_numpy()
    order = np.lexsort((c6_v[idxs], -tie_v[idxs], -sc[idxs], -tr_v[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])

    veto = np.zeros(len(sc), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)
    hd = np.asarray(hold_vec, dtype=np.int16)
    jj = df["j"].to_numpy(np.int32)

    top1_by_ent: dict[int, int] = {}
    pool_by_ent: dict[int, list[tuple[int, int, int]]] = {}
    for s, e in zip(starts, ends):
        et = int(et_s[s])
        if excl_924 and (CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI):
            continue
        rids = idxs_s[s:e]
        if not veto[rids[0]]:
            top1_by_ent[et] = int(rids[0])
            pool_by_ent[et] = [(int(sig_ti[r]), int(jj[r]), int(hd[r])) for r in rids if not veto[r]]

    if not top1_by_ent:
        return row, pd.DataFrame(), {}

    tcache: dict[tuple[int, int, int, float, float], tuple[int, np.ndarray, float]] = {}
    ew_trades_80: list[dict[str, Any]] = []
    traces_by_bps: dict[float, dict[int, tuple[int, np.ndarray, float, int]]] = {}

    for bps in frictions:
        cb, cs = calc_fee_rates(bps)
        day_r: list[list[float]] = [[] for _ in range(Tw)]
        tr_b: dict[int, tuple[int, np.ndarray, float, int]] = {}
        ew_recs: list[dict[str, Any]] = []
        for et, r0 in sorted(top1_by_ent.items()):
            m_j, hb_i, sti = int(jj[r0]), int(hd[r0]), int(sig_ti[r0])
            ck = (et, m_j, hb_i, cb, cs)
            if ck not in tcache:
                tcache[ck] = trace_exit_rule(px, m_j, et, i1_cut, hb_i, cb, cs, exit_cfg, avm20_mat)
            ex_t, dr_t, net_r = tcache[ck]
            tr_b[et] = (ex_t, dr_t, net_r, sti)
            for si, rv in enumerate(dr_t):
                if et + si < Tw:
                    day_r[et + si].append(float(rv))
            rec = {"et": et, "sig_date": str(dates[sti]), "entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(c6_v[r0]), "name": str(df["name"].iat[r0]), "ret": float(net_r)}
            ew_recs.append(rec)
            if bps == 80.0:
                ew_trades_80.append({**rec, "ex_t": int(ex_t), "hold_days_act": int(ex_t - et), "j": m_j})
        traces_by_bps[bps] = tr_b
        p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
        ew_df = pd.DataFrame(ew_recs)
        s2_dr, s2_df, s2_raw = _eval_2slot_direct(pool_by_ent, px, dates, c300, i0_full, i1_cut, cb, cs, exit_cfg, avm20_mat, tcache, excl_924=excl_924)

        b_tag = f"{int(bps)}"
        if bps == 80.0:
            row["nDays"] = len(ew_recs)
        for wn, lo, hi in WINDOWS_ALL:
            if lo > end_date:
                continue
            hi_c = min(hi, end_date)
            i0_w = int(np.searchsorted(dates, lo, side="left"))
            i1_w = int(np.searchsorted(dates, hi_c, side="right")) - 1
            m_ew = slice_metrics_full(dates[:Tw], p_ew, c300[:Tw], ew_df, lo, hi_c, excl_924=excl_924)
            m_2s = slice_metrics_full(dates[:Tw], s2_dr, c300[:Tw], s2_df, lo, hi_c, excl_924=excl_924)
            # Act_1S replay in window
            T_w = max(i1_w - i0_w + 1, 1)
            dr1 = np.zeros(T_w, dtype=np.float64)
            tr1_recs: list[dict[str, Any]] = []
            t = i0_w
            while t < i1_w:
                if excl_924 and (CUTOFF_924_LO <= str(dates[t]) <= CUTOFF_924_HI):
                    t += 1
                    continue
                tri = tr_b.get(t)
                if tri is None or tri[3] < i0_w:
                    t += 1
                    continue
                dur = min(len(tri[1]), i1_w - t + 1)
                dr1[t - i0_w : t - i0_w + dur] = tri[1][:dur]
                tr1_recs.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(tri[0], i1_w)]), "ret": float(tri[2])})
                t = tri[0] + 1
            m_1s = slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], pd.DataFrame(tr1_recs), lo, hi_c, excl_924=excl_924) if i0_w < i1_w else slice_metrics_full(dates[:1], np.zeros(1), c300[:1], pd.DataFrame(), lo, hi_c)

            for pfx, mm in [(f"{wn}_EW{b_tag}", m_ew), (f"{wn}_2S{b_tag}", m_2s), (f"{wn}_1S{b_tag}", m_1s)]:
                row[f"{pfx}_mult"] = mm["mult"]
                row[f"{pfx}_ex300"] = mm["ex300_pct"]
                row[f"{pfx}_mdd"] = mm["mdd_pct"]
                row[f"{pfx}_cal"] = mm["calmar"]
                row[f"{pfx}_wr"] = mm["wr_pct"]
                row[f"{pfx}_mean"] = mm["mean_pct"]
                row[f"{pfx}_med"] = mm["med_pct"]
                row[f"{pfx}_n"] = mm["n"]
            if wn in ("DEV25", "OOS26", "FULL"):
                row[f"{wn}_EW{b_tag}_Ex3"] = _strip_ew_top_k(tr_b, dates[:Tw], c300[:Tw], lo, hi_c, 3, excl_924=excl_924)
                row[f"{wn}_EW{b_tag}_Ex5"] = _strip_ew_top_k(tr_b, dates[:Tw], c300[:Tw], lo, hi_c, 5, excl_924=excl_924)
                row[f"{wn}_2S{b_tag}_Ex3"] = _strip_2slot_top_k(s2_raw, dates[:Tw], c300[:Tw], lo, hi_c, 3, excl_924=excl_924)
                row[f"{wn}_2S{b_tag}_Ex5"] = _strip_2slot_top_k(s2_raw, dates[:Tw], c300[:Tw], lo, hi_c, 5, excl_924=excl_924)
                row[f"{wn}_1S{b_tag}_Ex3"] = m_1s["ex3_mult"]
                row[f"{wn}_1S{b_tag}_Ex5"] = m_1s["ex5_mult"]

    return row, pd.DataFrame(ew_trades_80), traces_by_bps.get(80.0, {})


def compute_paired_delta(
    base_tdf: pd.DataFrame, new_tdf: pd.DataFrame, label: str,
) -> dict[str, Any]:
    """Fixed-buy paired Delta-r mirror (Δr_i = r_new - r_base in pp) across windows."""
    if base_tdf.empty or new_tdf.empty:
        return {"Spec": label, "n_paired": 0}
    m = base_tdf[["entry_date", "code6", "ret", "hold_days_act"]].merge(
        new_tdf[["entry_date", "code6", "ret", "hold_days_act"]],
        on=["entry_date", "code6"], suffixes=("_b", "_n"), how="inner",
    )
    m["dr_pp"] = (m["ret_n"] - m["ret_b"]) * 100.0
    out: dict[str, Any] = {"Spec": label, "n_paired": int(len(m))}
    for wn, lo, hi in [("DEV25", DEV_LO, DEV_HI), ("OOS26", OOS26_LO, OOS26_HI), ("26H2", H2_EXJUL_LO, H2_EXJUL_HI), ("FULL", FULL_LO, FULL_HI)]:
        sub = m[(m["entry_date"] >= lo) & (m["entry_date"] <= hi)]
        chg = sub[np.abs(sub["dr_pp"]) > 1e-6]
        out[f"{wn}_n"] = int(len(sub))
        out[f"{wn}_n_chg"] = int(len(chg))
        out[f"{wn}_all_pp"] = round(float(sub["dr_pp"].mean()), 3) if len(sub) else 0.0
        out[f"{wn}_chg_pp"] = round(float(chg["dr_pp"].mean()), 3) if len(chg) else 0.0
        out[f"{wn}_chg_wr"] = round(float((chg["dr_pp"] > 0).mean() * 100.0), 1) if len(chg) else 0.0
        if len(chg) > 1:
            ex1 = np.sort(chg["dr_pp"].to_numpy())[:-1]
            out[f"{wn}_chg_ex1_pp"] = round(float(ex1.mean()), 3)
        else:
            out[f"{wn}_chg_ex1_pp"] = 0.0
    return out


def load_5m_union_for_pairs(need_dates: set[str], need_c6: set[str]) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Load wave2_astock2_5m_pit ∪ all_strategies_5m_complete_pit for target (date, code6) pairs."""
    b1 = pd.read_parquet(DATA_DIR / "wave2_astock2_5m_pit.parquet", columns=["date", "c6", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    b2 = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=["date", "c6", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    bars = pd.concat([b1, b2], ignore_index=True)
    del b1, b2
    bars["c6"] = bars["c6"].astype(str).str.zfill(6)
    bars["date"] = bars["date"].astype(str).str[:10]
    bars = bars[bars["date"].isin(need_dates) & bars["c6"].isin(need_c6)].copy()
    bars = bars.drop_duplicates(["date", "c6", "hhmm_int"], keep="first")
    bars = bars.sort_values(["date", "c6", "hhmm_int"], kind="mergesort").reset_index(drop=True)
    hhmm_exp = np.array([
        935, 940, 945, 950, 955, 1000, 1005, 1010, 1015, 1020, 1025, 1030,
        1035, 1040, 1045, 1050, 1055, 1100, 1105, 1110, 1115, 1120, 1125, 1130,
        1305, 1310, 1315, 1320, 1325, 1330, 1335, 1340, 1345, 1350, 1355, 1400,
        1405, 1410, 1415, 1420, 1425, 1430, 1435, 1440, 1445, 1450, 1455, 1500,
    ], dtype=np.int32)
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (dk, ck), grp in bars.groupby(["date", "c6"], sort=False):
        hh = grp["hhmm_int"].to_numpy(np.int32)
        if len(hh) != 48 or not np.array_equal(hh, hhmm_exp):
            continue
        cl = grp["close"].to_numpy(np.float64)
        vl = grp["volume"].to_numpy(np.float64)
        am = grp["amount"].to_numpy(np.float64)
        ca, cv = np.cumsum(am), np.cumsum(vl)
        vwap = np.where(cv > 0, ca / np.maximum(cv, 1e-9), cl)
        out[(str(dk), str(ck))] = {
            "open": grp["open"].to_numpy(np.float64),
            "high": grp["high"].to_numpy(np.float64),
            "low": grp["low"].to_numpy(np.float64),
            "close": cl, "volume": vl, "amount": am, "vwap": vwap,
        }
    return out
