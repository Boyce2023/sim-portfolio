#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""v40_sim_engine.py — Clean Causal 100% Single-Slot Simulator for V4.0.

Supports:
  - Unified T+1 09:25 direct entry (EXO, ENDO, S2, UNIFIED) AND Mode-B T+2 09:25 entry (W6B: sig_t=t0+1 -> ent_t=t0+2)
  - 100% single-slot compounding, zero same-day 09:25 switch (ent_t > prev ex_t)
  - Exact 30 / 50 / 120 bps round-trip fees (12.5 / 17.5 bps split at 30 bps)
  - Clean fixed priority arbitration (and optional idle-only filler mode)
  - Zero yfinance, zero legacy shells, zero fwd_* leakage
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from v40_common import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _compute_mae(px: dict[str, Any], ent_t: int, ex_t: int, m: int, px_in: float) -> tuple[float, float]:
    hi = min(ex_t - 1, int(px["T"]) - 1)
    if hi < ent_t:
        lo_v = float(px["al"][ent_t, m]) if px["ht"][ent_t, m] else px_in
        cl_v = float(px["ac_ff"][ent_t, m])
        return round((lo_v / px_in - 1.0) * 100.0, 2), round((cl_v / px_in - 1.0) * 100.0, 2)
    sl_ht = px["ht"][ent_t : hi + 1, m]
    al_s = px["al"][ent_t : hi + 1, m][sl_ht]
    ac_s = px["ac_ff"][ent_t : hi + 1, m][sl_ht]
    min_l = float(np.nanmin(al_s)) if len(al_s) and np.isfinite(al_s).any() else px_in
    min_c = float(np.nanmin(ac_s)) if len(ac_s) and np.isfinite(ac_s).any() else px_in
    return round((min_l / px_in - 1.0) * 100.0, 2), round((min_c / px_in - 1.0) * 100.0, 2)


def build_core_queue(
    df_meta: pd.DataFrame,
    px: dict[str, Any],
    scores: np.ndarray,
    tie_vals: np.ndarray,
    hold_days: int | np.ndarray,
    core_name: str,
    min_thr: float,
    mask: np.ndarray | None = None,
    sig_offset: int = 0,
    end_cutoff: str | None = None,
    top_k: int = 4,
    min_gap_pct: float | None = None,
    max_gap_pct: float | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Build deterministic causal candidate queue keyed by `ent_t = sig_t + 1`.
    If `sig_offset == 1` (Mode B: T0 first-board -> T0+1 close confirm -> T0+2 open buy),
    `sig_t = t0 + 1` (the causal confirmation day) and `ent_t = t0 + 2 = sig_t + 1`.
    """
    d2i, c2m, T = px["d2i"], px["c2m"], int(px["T"])
    dates_arr = px["dates"]
    sc = np.asarray(scores, dtype=np.float64)
    m_ok = np.isfinite(sc) & (sc >= float(min_thr))
    if mask is not None:
        m_ok &= np.asarray(mask, dtype=bool)
    if not m_ok.any():
        return {}

    idx_ok = np.flatnonzero(m_ok)
    ds_raw = df_meta["date"].astype(str).to_numpy()[idx_ok]
    c6_raw = df_meta["code6"].astype(str).str.zfill(6).to_numpy()[idx_ok]
    nm_raw = df_meta["name"].astype(str).to_numpy()[idx_ok] if "name" in df_meta.columns else c6_raw
    sw_raw = df_meta["sw2"].astype(str).to_numpy()[idx_ok] if "sw2" in df_meta.columns else np.full(len(idx_ok), "未知", dtype=object)
    sc_v = sc[idx_ok]
    tie_v = np.asarray(tie_vals, dtype=np.float64)[idx_ok]
    if np.ndim(hold_days) == 0:
        hd_v = np.full(len(idx_ok), int(hold_days), dtype=np.int16)
    else:
        hd_v = np.asarray(hold_days, dtype=np.int16)[idx_ok]

    ao, ht, bo, pac = px["ao"], px["ht"], px["buyable_open"], px["pac"]
    rows_by_ent: dict[int, list[tuple[float, float, str, dict[str, Any]]]] = {}

    for k in range(len(idx_ok)):
        t0 = d2i.get(ds_raw[k], -1)
        sig_t = t0 + sig_offset
        ent_t = sig_t + 1
        if t0 < 0 or sig_t >= T - 1 or ent_t >= T - 1:
            continue
        if end_cutoff is not None and str(dates_arr[sig_t]) > end_cutoff:
            continue
        c6 = c6_raw[k]
        m = c2m.get(c6, -1)
        if m < 0:
            continue
        if not (bool(ht[ent_t, m]) and bool(bo[ent_t, m])):
            continue
        p_in = float(ao[ent_t, m])
        if not np.isfinite(p_in) or p_in <= 0:
            continue
        p_prev = float(pac[ent_t, m])
        gap_pct = round((p_in / p_prev - 1.0) * 100.0, 2) if (np.isfinite(p_prev) and p_prev > 0) else 0.0
        if min_gap_pct is not None and gap_pct < min_gap_pct:
            continue
        if max_gap_pct is not None and gap_pct > max_gap_pct:
            continue

        item = {
            "m": int(m), "code": c6, "sig_t": int(sig_t), "t0": int(t0), "ent_t": int(ent_t),
            "core": core_name, "score": round(float(sc_v[k]), 4), "tie": float(tie_v[k]),
            "p_in": p_in, "gap_pct": gap_pct, "hold_days": int(hd_v[k]),
            "name": str(nm_raw[k]), "sw2": str(sw_raw[k]),
        }
        rows_by_ent.setdefault(ent_t, []).append((float(sc_v[k]), float(tie_v[k]), c6, item))

    q: dict[int, list[dict[str, Any]]] = {}
    for ent_t, items in rows_by_ent.items():
        # Deterministic sort: highest score, highest tie, lowest code string
        items.sort(key=lambda x: (-x[0], -x[1], x[2]))
        lst = []
        for rk, (_, _, _, it) in enumerate(items[:top_k], 1):
            it["rank"] = rk
            lst.append(it)
        if lst:
            q[ent_t] = lst
    return q


def _eval_exit(pos: dict[str, Any], t: int, px: dict[str, Any], exit_cfg: dict[str, Any]) -> tuple[bool, str]:
    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb = pos["H_base"]
    ht_t = bool(px["ht"][t, m])
    cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
    cr = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cr)
    pk = pos["peak_close"]
    is_zt = bool(px["is_zt"][t, m])

    zt_ext = int(exit_cfg.get("zt_ext_max", 3))
    if zt_ext > 0 and is_zt and age < hb + zt_ext:
        return False, ""

    if exit_cfg.get("ma5_harv", False) and (not is_zt) and age >= int(exit_cfg.get("harv_min_age", 4)):
        t0_5 = max(0, t - 4)
        ac5 = px["ac_ff"][t0_5 : t + 1, m]
        ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
        if pk >= float(exit_cfg.get("harv_pk", 0.16)) and cr < pk - float(exit_cfg.get("harv_dd", 0.06)) and cur_ac < ma5 * 0.998:
            return True, "MA5_HARVEST"

    hard_sl = exit_cfg.get("hard_sl", None)
    if hard_sl is not None and (not is_zt) and age >= 2 and cr <= -abs(float(hard_sl)):
        return True, "HARD_SL"

    if age >= hb:
        return True, f"TIME_EXIT_{hb}D"
    return False, ""


def run_v40_sim(
    px: dict[str, Any],
    queues: dict[str, dict[int, list[dict[str, Any]]]],
    active_cores: tuple[str, ...],
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    thrs: dict[str, float] | None = None,
    prio_order: tuple[str, ...] = ("EXO", "ENDO", "S2", "W6B"),
    idle_only_cores: tuple[str, ...] = (),
    min_flat_days: int = 0,
    exit_cfg: dict[str, Any] | None = None,
    core_exit_cfgs: dict[str, dict[str, Any]] | None = None,
    exclude_924: bool = False,
    core_cooldowns: dict[str, int] | None = None,
    hold_override: dict[str, int] | None = None,
    hold_mult: float = 1.0,
) -> dict[str, Any]:
    """Run strictly causal single-slot backtest over `px` hub."""
    thrs = thrs or {}
    exit_cfg = exit_cfg or {"zt_ext_max": 3}
    core_exit_cfgs = core_exit_cfgs or {}
    core_cooldowns = core_cooldowns or {}
    hold_override = hold_override or {}
    prio_rk = {c: -k for k, c in enumerate(prio_order)}

    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    last_core_sig: dict[str, int] = {}
    flat_days = 0
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    owner_vec = np.empty(T_w, dtype=object)
    owner_vec[:] = "CASH"
    trades: list[dict[str, Any]] = []

    def _pick(t: int) -> tuple[str, dict[str, Any]] | None:
        if exclude_924 and (CUTOFF_924_LO <= str(dates[t]) <= CUTOFF_924_HI):
            return None
        cands: dict[str, dict[str, Any]] = {}
        for cr in active_cores:
            if cr in idle_only_cores and flat_days < min_flat_days:
                continue
            thr_c = float(thrs.get(cr, -999.0))
            cd = int(core_cooldowns.get(cr, 0))
            for cand in queues.get(cr, {}).get(t, []):
                if cand["sig_t"] < i0 or cand["t0"] < i0:
                    continue
                if exclude_924 and (CUTOFF_924_LO <= str(dates[cand["sig_t"]]) <= CUTOFF_924_HI):
                    continue
                if cd > 0 and (cand["sig_t"] - last_core_sig.get(cr, -999) < cd):
                    continue
                if cand["score"] >= thr_c:
                    cands[cr] = cand
                    break
        if not cands:
            return None
        primary = {k: v for k, v in cands.items() if k not in idle_only_cores}
        pool = primary if primary else cands
        wc = max(pool.keys(), key=lambda c: prio_rk.get(c, -99))
        return wc, pool[wc]

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        exited_today = False
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                mae_l, mae_c = _compute_mae(px, pos["ent_t"], t, m, pos["px_in"])
                trades.append({
                    "strat": pos["core"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "t0_date": str(dates[pos["t0"]]),
                    "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
                    "exit_date": str(dates[t]), "exit_hhmm": 925,
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]),
                    "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
                    "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                })
                cash = proc
                pos = None
                last_exit_t = t
                exited_today = True
                flat_days = 0

        if pos is None and not exited_today:
            flat_days += 1

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            picked = _pick(t)
            if picked is not None:
                wc, c = picked
                last_core_sig[wc] = int(c["sig_t"])
                hb_raw = int(hold_override.get(wc, c["hold_days"]))
                hb = max(2, int(round(hb_raw * hold_mult)))
                px_e = float(c["p_in"])
                pos = {
                    "core": wc, "m": int(c["m"]), "sig_t": int(c["sig_t"]), "t0": int(c["t0"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
                    "sc": float(c["score"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": hb,
                }
                cash = 0.0
                flat_days = 0

        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            owner_vec[wt] = pos["core"]
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                ec = core_exit_cfgs.get(pos["core"], exit_cfg)
                trig, rsn = _eval_exit(pos, t, px, ec)
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(px, pos["ent_t"], i1, m, pos["px_in"])
        trades.append({
            "strat": pos["core"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "t0_date": str(dates[pos["t0"]]),
            "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[i1]), "exit_hhmm": 1500,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]),
            "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
            "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec, "owner": owner_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1],
    }
