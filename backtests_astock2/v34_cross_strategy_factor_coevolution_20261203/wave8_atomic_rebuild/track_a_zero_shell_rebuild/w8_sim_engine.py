#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w8_sim_engine.py — Zero-Shell Pure-Atomic Causal Single-Slot Simulator.

Strictly enforces:
  - Zero yfinance (D12).
  - 100% single-slot all-in allocation.
  - Zero same-day 09:25 switch (ent_t > prev ex_t).
  - Exact 30/50/120 bps round-trip fees (12.5/17.5 bps split at 30 bps).
  - Strictly causal <= T close exit evaluation -> T+1 09:25 open exit (LDT deferred).
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from w8_common import calc_fee_rates

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _compute_mae(px: dict[str, Any], ent_t: int, ex_t: int, m: int, px_in: float) -> tuple[float, float]:
    hi = min(ex_t - 1, px["T"] - 1)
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


def build_atomic_queue(
    df: pd.DataFrame,
    px: dict[str, Any],
    sc_col: str,
    thr: float,
    core_col: str | None = None,
    hold_col: str | None = None,
    u_score_col: str | None = None,
    tie_col: str | None = None,
    extra_mask: np.ndarray | None = None,
    end_cutoff: str | None = None,
    top_k: int = 5,
) -> dict[int, list[dict[str, Any]]]:
    """Build deterministic causal candidate queue keyed by `ent_t = sig_t + 1`.
    Tie-breaks strictly by ticker string (zero array-index truncation drift!).
    """
    d2i, c2m, T = px["d2i"], px["c2m"], int(px["T"])
    sc = pd.to_numeric(df[sc_col], errors="coerce").to_numpy(np.float64)
    m_ok = np.isfinite(sc) & (sc >= float(thr))
    if extra_mask is not None:
        m_ok &= np.asarray(extra_mask, dtype=bool)
    if end_cutoff is not None:
        m_ok &= df["date"].astype(str).to_numpy() <= end_cutoff
    if not m_ok.any():
        return {}

    sub = df.loc[m_ok].copy()
    sub["w8_sc"] = sc[m_ok]
    sub["w8_usc"] = pd.to_numeric(sub[u_score_col], errors="coerce").fillna(-999.0).to_numpy(np.float64) if (u_score_col and u_score_col in sub.columns) else sub["w8_sc"]
    sub["w8_tie"] = pd.to_numeric(sub[tie_col], errors="coerce").fillna(0.0).to_numpy(np.float64) if (tie_col and tie_col in sub.columns) else sub["w8_sc"]
    sub["w8_core"] = sub[core_col].astype(str) if (core_col and core_col in sub.columns) else "UNIFIED"
    sub["w8_hold"] = pd.to_numeric(sub[hold_col], errors="coerce").fillna(10).astype(np.int16) if (hold_col and hold_col in sub.columns) else np.int16(10)
    sub = sub.sort_values(["date", "w8_sc", "w8_tie", "code6"], ascending=[True, False, False, True], kind="mergesort")

    ao, ht, bo = px["ao"], px["ht"], px["buyable_open"]
    pac = px["pac"]
    has_nm = "name" in sub.columns
    has_sw2 = "sw2" in sub.columns
    has_pol = "pol_aligned_score" in sub.columns
    has_brk = "t2_any_brk" in sub.columns
    q: dict[int, list[dict[str, Any]]] = {}

    for ds, grp in sub.groupby("date", sort=False):
        sig_t = d2i.get(str(ds), -1)
        ent_t = sig_t + 1
        if sig_t < 0 or ent_t >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        for rk, r in enumerate(grp.head(top_k).itertuples(index=False), 1):
            c6 = str(r.code6).zfill(6)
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
            lst.append({
                "m": int(m), "code": c6, "sig_t": int(sig_t), "ent_t": int(ent_t),
                "core": str(r.w8_core), "score": float(r.w8_sc), "u_score": float(r.w8_usc),
                "tie": float(r.w8_tie), "rank": rk, "p_in": p_in, "gap_pct": gap_pct,
                "hold_days": int(r.w8_hold),
                "name": str(r.name) if has_nm else c6,
                "sw2": str(r.sw2) if has_sw2 else "未知",
                "pol_sig": float(r.pol_aligned_score) if has_pol else 0.0,
                "sig_brk": float(r.t2_any_brk) if has_brk else 0.0,
            })
        if lst:
            q[int(ent_t)] = lst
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

    # ZT continuation shield: if limit-up on scheduled exit day, extend up to zt_ext_max days
    zt_ext = int(exit_cfg.get("zt_ext_max", 0))
    if zt_ext > 0 and is_zt and age < hb + zt_ext:
        return False, ""

    # Fat-tail trailing profit protection (ONLY armed above high peak threshold)
    fat_arm = exit_cfg.get("fat_arm", None)
    if fat_arm is not None and (not is_zt) and pk >= float(fat_arm):
        fat_keep = float(exit_cfg.get("fat_keep", 0.72))
        if cr <= pk * fat_keep:
            return True, "FAT_TRAIL"

    # Spiral-break / MA5 harvest exit (purely causal, never cuts ZT)
    if exit_cfg.get("ma5_harv", False) and (not is_zt) and age >= int(exit_cfg.get("harv_min_age", 4)):
        t0_5 = max(0, t - 4)
        ac5 = px["ac_ff"][t0_5 : t + 1, m]
        ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
        if pk >= float(exit_cfg.get("harv_pk", 0.16)) and cr < pk - float(exit_cfg.get("harv_dd", 0.06)) and cur_ac < ma5 * 0.998:
            return True, "MA5_HARVEST"

    # Hard stop-loss if configured (optional; default None = time/harvest only)
    hard_sl = exit_cfg.get("hard_sl", None)
    if hard_sl is not None and (not is_zt) and age >= 2 and cr <= -abs(float(hard_sl)):
        return True, "HARD_SL"

    # Dead-money early release if stagnant below MA5 after half hold
    dead_age = exit_cfg.get("dead_age", None)
    if dead_age is not None and (not is_zt) and age >= int(dead_age) and cr < float(exit_cfg.get("dead_max_ret", -0.02)):
        t0_5 = max(0, t - 4)
        ac5 = px["ac_ff"][t0_5 : t + 1, m]
        ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
        if cur_ac < ma5 * 0.995:
            return True, "DEAD_RELEASE"

    if age >= hb:
        return True, f"TIME_EXIT_{hb}D"
    return False, ""


def run_w8_sim(
    px: dict[str, Any],
    queues: dict[str, dict[int, list[dict[str, Any]]]],
    active_cores: tuple[str, ...],
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    thrs: dict[str, float] | None = None,
    arb_mode: str = "U_SCORE",
    prio_order: tuple[str, ...] = ("EXO_EVENT", "ENDO_MAIN", "ENDO_FB", "UNIFIED"),
    idle_only_cores: tuple[str, ...] = (),
    min_flat_days: int = 0,
    exit_cfg: dict[str, Any] | None = None,
    exclude_924: bool = False,
    core_cooldowns: dict[str, int] | None = None,
    max_gap_pct: float | None = None,
    min_gap_pct: float | None = None,
) -> dict[str, Any]:
    """Run strictly causal single-slot backtest over `px` hub."""
    thrs = thrs or {}
    exit_cfg = exit_cfg or {}
    core_cooldowns = core_cooldowns or {}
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
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        cands: dict[str, dict[str, Any]] = {}
        for cr in active_cores:
            if cr in idle_only_cores and flat_days < min_flat_days:
                continue
            thr_c = float(thrs.get(cr, -999.0))
            cd = int(core_cooldowns.get(cr, 0))
            for cand in queues.get(cr, {}).get(t, []):
                if cand["sig_t"] < i0:
                    continue
                if exclude_924 and ("2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10"):
                    continue
                if cd > 0 and (cand["sig_t"] - last_core_sig.get(cr, -999) < cd):
                    continue
                if max_gap_pct is not None and cand["gap_pct"] > max_gap_pct:
                    continue
                if min_gap_pct is not None and cand["gap_pct"] < min_gap_pct:
                    continue
                if cand["score"] >= thr_c:
                    cands[cr] = cand
                    break
        if not cands:
            return None
        primary = {k: v for k, v in cands.items() if k not in idle_only_cores}
        pool = primary if primary else cands
        if arb_mode == "U_SCORE":
            wc = max(pool.keys(), key=lambda c: (round(float(pool[c]["u_score"]), 4), prio_rk.get(c, -99)))
            return wc, pool[wc]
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
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
                    "exit_date": str(dates[t]), "exit_hhmm": 925,
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]), "u_score": float(pos["u_sc"]),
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
                hb = int(c["hold_days"])
                px_e = float(c["p_in"])
                pos = {
                    "core": wc, "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
                    "sc": float(c["score"]), "u_sc": float(c["u_score"]), "rank": int(c["rank"]),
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
                trig, rsn = _eval_exit(pos, t, px, exit_cfg)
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
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[i1]), "exit_hhmm": 1500,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]), "u_score": float(pos["u_sc"]),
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
