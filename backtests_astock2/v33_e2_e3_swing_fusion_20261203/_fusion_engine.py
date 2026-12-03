#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_fusion_engine.py — Unified, Strictly Causal Single-Slot 100% Simulator & D15 Evaluator
Supporting V3.3 (Mode B mechanical closed loop & Mode A peak-in-window), E3, E2,
14:55 EOD vs T+1 09:25 Open execution, Arch A/B/C/D fusion, 30/50/120 bps friction,
zero T+0 violation, and exact daily MTM NAV & CSI 300 excess calculations.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def calc_fee_rates(rt_bps: int) -> tuple[float, float]:
    """Match V3.3 exact buy/sell fee split: at 30 bps -> 12.5 bps buy, 17.5 bps sell."""
    c_buy = 0.00125 if rt_bps == 30 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if rt_bps == 30 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def _compute_mae(hub: dict, ent_t: int, ex_t: int, m: int, px_in: float, inc_ex: bool = False) -> tuple[float, float]:
    hi = min(ex_t, hub["T"] - 1) if inc_ex else min(ex_t - 1, hub["T"] - 1)
    if hi < ent_t:
        lo_v = float(hub["al"][ent_t, m]) if hub["ht"][ent_t, m] else px_in
        cl_v = float(hub["ac_ff"][ent_t, m])
        return round((lo_v / px_in - 1.0) * 100.0, 2), round((cl_v / px_in - 1.0) * 100.0, 2)
    sl_ht = hub["ht"][ent_t : hi + 1, m]
    al_s = hub["al"][ent_t : hi + 1, m][sl_ht]
    ac_s = hub["ac_ff"][ent_t : hi + 1, m][sl_ht]
    min_l = float(np.nanmin(al_s)) if len(al_s) and np.isfinite(al_s).any() else px_in
    min_c = float(np.nanmin(ac_s)) if len(ac_s) and np.isfinite(ac_s).any() else px_in
    return round((min_l / px_in - 1.0) * 100.0, 2), round((min_c / px_in - 1.0) * 100.0, 2)


def build_swing_queues(
    df: pd.DataFrame,
    hub: dict,
    strat_name: str,
    score_col: str,
    thr: float,
    tie_col: str,
    buy_mode: str = "EOD",
    max_gap_t1o: float | None = None,
) -> dict[int, list[dict]]:
    """
    Build deterministic daily swing candidate queue keyed by execution day `ent_t`.
    - buy_mode='EOD': ent_t = sig_t (14:55 close on signal day).
    - buy_mode='OPEN': ent_t = sig_t + 1 (T+1 09:25 auction open), checking open buyability & veto.
    """
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    sub = df[df[score_col] >= thr].copy()
    if sub.empty:
        return {}
    sub["sig_t"] = sub["sig_date"].astype(str).map(d2i).fillna(-1).astype(np.int32)
    sub["m"] = sub["ticker"].astype(str).map(t2m).fillna(-1).astype(np.int32)
    sub = sub[(sub["sig_t"] >= 0) & (sub["m"] >= 0)].copy()
    sub["ent_t"] = sub["sig_t"] if buy_mode == "EOD" else (sub["sig_t"] + 1)
    sub = sub[sub["ent_t"] < T - 1].copy()

    if buy_mode == "EOD":
        if "can_eod" in sub.columns:
            sub = sub[sub["can_eod"] == 1].copy()
        else:
            ok_eod = [
                bool(hub["ht"][int(r.ent_t), int(r.m)] and not hub["is_st"][int(r.ent_t), int(r.m)])
                for r in sub.itertuples(index=False)
            ]
            sub = sub[ok_eod].copy()
    else:
        ok_open = []
        gaps = []
        for r in sub.itertuples(index=False):
            et, m_i = int(r.ent_t), int(r.m)
            if "can_t1o" in sub.columns and int(r.can_t1o) != 1:
                ok_open.append(False); gaps.append(np.nan); continue
            if "true_veto_t1" in sub.columns and int(r.true_veto_t1) != 0:
                ok_open.append(False); gaps.append(np.nan); continue
            if "t1o_tox_blocked" in sub.columns and bool(r.t1o_tox_blocked):
                ok_open.append(False); gaps.append(np.nan); continue
            if not bool(hub["buyable_open_e"][et, m_i]):
                ok_open.append(False); gaps.append(np.nan); continue
            pac_v = float(hub["pac"][et, m_i])
            ao_v = float(hub["ao"][et, m_i])
            gp = (ao_v / pac_v - 1.0) if (np.isfinite(pac_v) and pac_v > 0 and np.isfinite(ao_v) and ao_v > 0) else np.nan
            if not np.isfinite(gp):
                ok_open.append(False); gaps.append(np.nan); continue
            if max_gap_t1o is not None and gp > max_gap_t1o:
                ok_open.append(False); gaps.append(gp); continue
            ok_open.append(True); gaps.append(gp)
        sub = sub[ok_open].copy()
        sub["open_gap_calc"] = [round(g * 100.0, 2) for g, k in zip(gaps, ok_open) if k]

    if sub.empty:
        return {}
    sub = sub.sort_values(
        by=["ent_t", score_col, tie_col, "code6"],
        ascending=[True, False, False, (strat_name == "E3")],
        kind="mergesort",
    )
    q: dict[int, list[dict]] = {}
    for et_v, grp in sub.groupby("ent_t", sort=False):
        lst = []
        for rk, r in enumerate(grp.itertuples(index=False), 1):
            m_i = int(r.m)
            lst.append({
                "m": m_i, "code6": str(r.code6), "sig_t": int(r.sig_t), "ent_t": int(et_v),
                "score": float(getattr(r, score_col)), "tie": float(getattr(r, tie_col)),
                "rank": rk, "name": str(r.name), "buy_mode": buy_mode,
                "gap_pct": float(getattr(r, "open_gap_calc", 0.0)),
                "sw2": str(getattr(r, "theme", strat_name)),
            })
        if lst:
            q[int(et_v)] = lst
    return q


def _check_swing_exit_step(hub: dict, pos: dict, tc: int) -> tuple[bool, float, int, str]:
    """
    Evaluate 1 day (tc > pos['ent_t']) of causal OHLC 4-step exit tree for E3 or E2.
    Returns (exited, exit_px, exit_hhmm, reason).
    """
    m = pos["m"]
    rule = pos["exit_rule"]
    if not bool(hub["ht"][tc, m]):
        return False, np.nan, 0, ""

    px_in = pos["px_in"]
    ao_v = float(hub["ao"][tc, m]) if np.isfinite(hub["ao"][tc, m]) else np.nan
    ah_v = float(hub["ah"][tc, m]) if np.isfinite(hub["ah"][tc, m]) else np.nan
    al_v = float(hub["al"][tc, m]) if np.isfinite(hub["al"][tc, m]) else np.nan
    ac_v = float(hub["ac_ff"][tc, m]) if np.isfinite(hub["ac_ff"][tc, m]) else np.nan
    is_zt = bool(hub["is_zt"][tc, m])
    so = bool(hub["sellable_open_e"][tc, m])
    age = tc - pos["ent_t"]

    if rule == "E3_X16":
        sc = bool(hub["sellable_close_nonldt"][tc, m])
        sl_close, tp_intra = -0.08, 0.30
        base_h, ext_h, ext_min_cum, zt_cap_h = 5, 8, 0.02, 13
        trail_arm, trail_keep = 0.16, 0.60

        if pos.get("defer_rsn"):
            if sc and np.isfinite(ac_v) and ac_v > 0:
                return True, ac_v, 1500, pos["defer_rsn"]
            return False, np.nan, 0, ""

        if sc and np.isfinite(ac_v) and ac_v <= px_in * (1.0 + sl_close):
            return True, ac_v, 1500, "SL_CLOSE"
        if pos["riding_zt"]:
            if is_zt:
                if age >= zt_cap_h and sc:
                    return True, ac_v, 1500, "ZT_CAP"
                if np.isfinite(ac_v):
                    pos["prev_pk_c"] = max(pos["prev_pk_c"], ac_v / px_in - 1.0)
                return False, np.nan, 0, ""
            if sc:
                return True, ac_v, 1500, "ZT_BREAK"
            return False, np.nan, 0, ""
        if is_zt:
            pos["riding_zt"] = True
            if age >= zt_cap_h and sc:
                return True, ac_v, 1500, "ZT_CAP"
            if np.isfinite(ac_v):
                pos["prev_pk_c"] = max(pos["prev_pk_c"], ac_v / px_in - 1.0)
            return False, np.nan, 0, ""
        if np.isfinite(ah_v):
            tp_px = px_in * (1.0 + tp_intra)
            if ah_v >= tp_px:
                if np.isfinite(ao_v) and ao_v >= tp_px and so:
                    return True, ao_v, 925, "TP_OPEN"
                if sc:
                    return True, tp_px, 1430, "TP_HIT"
        if sc and np.isfinite(ac_v):
            cum = ac_v / px_in - 1.0
            if pos["prev_pk_c"] >= trail_arm and cum < pos["prev_pk_c"] * trail_keep:
                return True, ac_v, 1500, "TRAIL_CLOSE"
            if age >= base_h and (age >= ext_h or cum < ext_min_cum):
                return True, ac_v, 1500, ("EXT_CLOSE" if age > base_h else "H5_CLOSE")
        elif age >= ext_h:
            pos["defer_rsn"] = "DEFER_LDT"
        if np.isfinite(ac_v):
            pos["prev_pk_c"] = max(pos["prev_pk_c"], ac_v / px_in - 1.0)
        return False, np.nan, 0, ""

    # E2_TP16_F8_D7 (or UNIFIED_4STEP with configurable tp/stall/maxh/trail)
    sc = bool(hub["sellable_close_strict"][tc, m])
    tp = float(pos.get("u_tp", 0.16))
    hard_stop = float(pos.get("u_sl", 0.08))
    stall_day = int(pos.get("u_stall", 7))
    max_hold = int(pos.get("u_maxh", 10))
    trail_arm = pos.get("u_trail_arm", None)
    trail_keep = float(pos.get("u_trail_keep", 0.60))

    if pos.get("defer_rsn"):
        if sc and np.isfinite(ac_v) and ac_v > 0:
            return True, ac_v, 1500, pos["defer_rsn"]
        return False, np.nan, 0, ""

    # Step 1: Prior-day-armed trailing stop (if enabled in Unified tree)
    if trail_arm is not None and pos.get("armed", False):
        fl_pct = max(0.04, pos["prev_pk_c"] * trail_keep)
        fl_px = px_in * (1.0 + fl_pct)
        if np.isfinite(ao_v) and ao_v <= fl_px and so:
            return True, ao_v, 925, "TRAIL_OPEN"
        if np.isfinite(al_v) and al_v <= fl_px and sc:
            return True, fl_px, 1430, "TRAIL_HIT"

    # Step 2: Limit-up protection
    if is_zt:
        pos["had_zt"] = True
        if np.isfinite(ah_v):
            pos["prev_pk_h"] = max(pos["prev_pk_h"], ah_v / px_in - 1.0)
        if np.isfinite(ac_v):
            pos["prev_pk_c"] = max(pos["prev_pk_c"], ac_v / px_in - 1.0)
        if trail_arm is not None and pos["prev_pk_h"] >= float(trail_arm):
            pos["armed"] = True
        if age >= max_hold and sc:
            return True, ac_v, 1500, "ZT_CAP"
        return False, np.nan, 0, ""

    # Step 3: Intraday TP check (identical to _try_tp in _exits_500vec.py)
    tgt = px_in * (1.0 + tp)
    zt_v = float(hub["zt_px_adj"][tc, m])
    if so and np.isfinite(ao_v) and ao_v >= tgt:
        return True, ao_v, 925, "TP_OPEN"
    if np.isfinite(zt_v) and tgt <= zt_v + 1e-6 and np.isfinite(ah_v) and ah_v >= tgt * 1.003:
        return True, tgt, 1430, "TP_HIT"

    # Step 4: EOD stop / trail / stall / max hold
    rsn = ""
    if np.isfinite(ac_v):
        cum = ac_v / px_in - 1.0
        if ac_v < px_in * (1.0 - hard_stop):
            rsn = "STOP_FIX"
        elif trail_arm is not None and pos.get("armed", False) and cum < pos["prev_pk_c"] * trail_keep:
            rsn = "TRAIL_CLOSE"
        elif (not pos.get("had_zt", False)) and (not pos.get("armed", False)) and stall_day > 0 and age >= stall_day and ac_v < px_in * 1.02:
            rsn = f"STALL_{stall_day}D"
        elif age >= max_hold:
            rsn = f"MAX_{max_hold}D"
    if rsn:
        if sc and np.isfinite(ac_v):
            return True, ac_v, 1500, rsn
        pos["defer_rsn"] = rsn + "_DEF"
        return False, np.nan, 0, ""

    if np.isfinite(ah_v):
        pos["prev_pk_h"] = max(pos["prev_pk_h"], ah_v / px_in - 1.0)
    if np.isfinite(ac_v):
        pos["prev_pk_c"] = max(pos["prev_pk_c"], ac_v / px_in - 1.0)
    if trail_arm is not None and (pos["prev_pk_h"] >= float(trail_arm) or pos["prev_pk_c"] >= float(trail_arm)):
        pos["armed"] = True
    return False, np.nan, 0, ""


def run_single_slot_sim(
    hub: dict,
    v3_sigs: dict[str, dict[int, list[dict]]],
    v3_tags: dict[tuple[int, int], bool],
    start_date: str = "2021-01-04",
    end_date: str = "2026-11-27",
    v3_mode: str = "PURE_TIME_NO_SL",
    v3_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    rt_bps: int = 30,
    e3_q: dict[int, list[dict]] | None = None,
    e2_q: dict[int, list[dict]] | None = None,
    swing_exit_override: dict | None = None,
    arch: str = "BASELINE",
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "E3", "E2"),
    yield_swing_to: tuple[str, ...] = (),
    e2_cooldown_days: int = 20,
    allow_same_day_0925_to_1455: bool = False,
    eod_v3_guard: str = "NONE",
) -> dict[str, Any]:
    """
    Strictly causal 100% single-slot simulator over [start_date, end_date].
    arch:
      'BASELINE'   : pure V3.3 (or subset v3_fams)
      'SWING_ONLY' : standalone E3 / E2 / E3+E2
      'ARCH_A'     : E3/E2 only fill when V3.3 is flat & no buyable V3.3 trigger for today (EOD) or at open (T1O)
      'ARCH_B'     : E3/E2 fill empty slot, and yield at T+1 09:25 open if `yield_swing_to` (e.g. S1/S3) triggers
      'ARCH_C'     : Priority arbitration at 09:25 open (requires T1O swing) or morning > EOD
    """
    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    v3_holds = {"S1": 40, "S2": 10, "S3": 10, "S4": 20}
    v3_thrs = {"S1": 125, "S2": 91, "S3": 118, "S4": 118}
    v3_pri_rk = {st: -k for k, st in enumerate(("S1", "S3", "S2", "S4"))}

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_v3_exit_t = -999
    last_close_exit_t = -999
    last_open_exit_t = -999
    last_s1_sig = -999
    e2_cd_until: dict[str, int] = {}
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    owner_vec = np.empty(T_w, dtype=object)
    owner_vec[:] = "CASH"
    trades: list[dict] = []
    preempt_swaps: list[dict] = []

    def _try_v3(t: int, fam: str) -> tuple | None:
        if fam not in v3_fams:
            return None
        ts = t - 1
        if ts < i0:
            return None
        if fam == "S1" and (ts - last_s1_sig < 8):
            return None
        raw = v3_sigs.get(fam, {}).get(ts, [])
        if not raw:
            return None
        thr = v3_thrs[fam]
        if fam in ("S1", "S2", "S3"):
            cands = [c for c in raw if int(c["score"]) >= thr and not v3_tags.get((ts, c["m"]), False)]
        else:
            cands = [c for c in raw if int(c["score"]) >= thr]
        if not cands:
            return None
        if fam == "S2":
            bc = [c for c in cands if bool(hub["ht"][t, c["m"]] and hub["buyable_v3"][t, c["m"]] and np.isfinite(hub["ao"][t, c["m"]]) and hub["ao"][t, c["m"]] > 0)]
            for rk_i, c in enumerate(bc[:3], 1):
                if c["buyable_next"]:
                    return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
        return None

    def _try_swing(t: int, fam: str) -> dict | None:
        q_map = e3_q if fam == "E3" else e2_q
        if not q_map:
            return None
        cands = q_map.get(t, [])
        for c in cands:
            if fam == "E2" and e2_cooldown_days > 0 and t <= e2_cd_until.get(c["code6"], -9999):
                continue
            return c
        return None

    def _rec(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str, eh: int, inc_ex: bool = False) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(hub, p["ent_t"], ex_t, p["m"], p["px_in"], inc_ex=inc_ex)
        trades.append({
            "strat": p["strat"], "ticker": str(hub["tickers"][p["m"]]), "code": str(hub["codes"][p["m"]]),
            "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]), "entry_hhmm": int(p["buy_hhmm"]),
            "exit_date": str(dates[ex_t]), "exit_hhmm": int(eh),
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(ex_t),
            "hold_days": int(ex_t - p["ent_t"]), "score": float(p["sc"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]), "exit_adj_px": float(ex_px),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": rsn,
        })

    def _open_v3(fam: str, pk: tuple, cb_amt: float, t_ent: int) -> dict:
        nonlocal last_s1_sig
        c, px_e, gap_v, rk_i, ts, eff_thr = pk
        m, H = int(c["m"]), v3_holds[fam]
        sh = (cb_amt / (1.0 + c_buy)) / px_e
        if fam == "S1":
            last_s1_sig = ts
        j_last = int(hub["last_idx"][m]) if hub["last_idx"][m] >= 0 else i1
        w_hi = min(t_ent + H - 1, j_last, i1)
        t_peak = -1
        if v3_mode == "PEAK_IN_WINDOW" and (t_ent + 1) <= w_hi:
            best_ah = -1.0
            for k in range(t_ent + 1, w_hi + 1):
                if hub["ht"][k, m] and hub["sellable_open_v3"][k, m]:
                    ah_k = float(hub["ah"][k, m])
                    if np.isfinite(ah_k) and ah_k > best_ah:
                        best_ah = ah_k; t_peak = k
        return {
            "kind": "V3", "strat": fam, "m": m, "sig_t": ts, "ent_t": t_ent, "buy_hhmm": 925,
            "px_in": px_e, "cb": cb_amt, "sh": sh, "last_ac": px_e, "peak_h": 0.0,
            "pending": False, "reason": "", "sc": int(c["score"]), "rank": rk_i,
            "gap": gap_v, "name": c["name"], "sw2": c["sw2"], "H": H, "t_peak": t_peak, "w_hi": w_hi,
        }

    def _open_swing(fam: str, c: dict, cb_amt: float, t_ent: int) -> dict:
        m = c["m"]
        bm = c["buy_mode"]
        px_e = float(hub["ac_ff"][t_ent, m] if bm == "EOD" else hub["ao"][t_ent, m])
        sh = (cb_amt / (1.0 + c_buy)) / px_e
        if swing_exit_override:
            ex_r = "UNIFIED_4STEP"
            extra = dict(swing_exit_override)
        else:
            ex_r = "E3_X16" if fam == "E3" else "E2_TP16_F8_D7"
            extra = {}
        return {
            "kind": "SWING", "strat": fam, "m": m, "sig_t": c["sig_t"], "ent_t": t_ent,
            "buy_hhmm": (1455 if bm == "EOD" else 925),
            "px_in": px_e, "cb": cb_amt, "sh": sh, "last_ac": float(hub["ac_ff"][t_ent, m]),
            "peak_h": 0.0, "sc": c["score"], "rank": c["rank"], "gap": c["gap_pct"],
            "name": c["name"], "sw2": c["sw2"], "exit_rule": ex_r,
            "riding_zt": False, "had_zt": False, "prev_pk_c": 0.0, "prev_pk_h": 0.0, "armed": False,
            "defer_rsn": "", **extra,
        }

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        day_owner = pos["strat"] if pos is not None else "CASH"
        preempt_pick = None

        # Step 1: Morning 09:25 cross-strategy yields (V3 S4 R2 yield, or Arch B/C swing yield)
        if pos is not None and t > pos["ent_t"]:
            if pos["kind"] == "V3" and pos["strat"] == "S4" and not pos["pending"]:
                v3_p = {f: _try_v3(t, f) for f in ("S1", "S2", "S3")}
                v3_p = {k: v for k, v in v3_p.items() if v is not None}
                if v3_p and t < i1:
                    wst = max(v3_p.keys(), key=lambda s: v3_pri_rk[s])
                    pos["pending"] = True
                    pos["reason"] = f"YIELD_R2_TO_{wst}"
                    preempt_pick = ("V3", wst, v3_p[wst])
            elif pos["kind"] == "SWING" and yield_swing_to:
                v3_p = {f: _try_v3(t, f) for f in yield_swing_to}
                v3_p = {k: v for k, v in v3_p.items() if v is not None}
                if v3_p and t < i1:
                    wst = next(s for s in ("S1", "S3", "S2") if s in v3_p)
                    if hub["ht"][t, pos["m"]] and hub["sellable_open_e"][t, pos["m"]] and np.isfinite(hub["ao"][t, pos["m"]]) and hub["ao"][t, pos["m"]] > 0:
                        ex_px = float(hub["ao"][t, pos["m"]])
                        proc = pos["sh"] * ex_px * (1.0 - c_sell)
                        net_r = float(proc / pos["cb"] - 1.0)
                        _rec(pos, t, ex_px, proc, f"YIELD_0925_TO_{wst}", 925, inc_ex=False)
                        if pos["strat"] == "E2" and e2_cooldown_days > 0 and net_r <= -0.05:
                            e2_cd_until[hub["codes"][pos["m"]]] = max(e2_cd_until.get(hub["codes"][pos["m"]], -9999), t + e2_cooldown_days)
                        preempt_swaps.append({
                            "date": str(dates[t]), "sold_strat": pos["strat"], "sold_code": str(hub["codes"][pos["m"]]),
                            "sold_ret_pct": round(net_r * 100.0, 2), "to_strat": wst, "to_code": str(hub["codes"][v3_p[wst][0]["m"]]),
                        })
                        cash = proc
                        pos = _open_v3(wst, v3_p[wst], cash, t)
                        cash = 0.0
                        day_owner = wst

        # Step 2: Execute pending V3 09:25 exit (with optional S4 R2 swap)
        exited_0925_today = False
        if pos is not None and pos["kind"] == "V3" and pos["pending"]:
            m = pos["m"]
            if hub["ht"][t, m] and hub["sellable_open_v3"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, pos["reason"], 925, inc_ex=False)
                cash = proc
                pos = None
                last_v3_exit_t = t
                exited_0925_today = True
                if preempt_pick is not None:
                    _, wst, pk = preempt_pick
                    pos = _open_v3(wst, pk, cash, t)
                    cash = 0.0
                    day_owner = wst
                    exited_0925_today = False
            elif preempt_pick is not None:
                pos["pending"] = False
                pos["reason"] = ""

        # Step 3: 09:25 Morning Open Entry (V3.3 and/or T+1 09:25 Open swing)
        if t < i1 and pos is None:
            if arch == "SWING_ONLY":
                # Enter any OPEN swing candidate at 09:25 open
                sw_cands = {f: _try_swing(t, f) for f in ("E3", "E2") if _try_swing(t, f) is not None and _try_swing(t, f)["buy_mode"] == "OPEN"}
                if sw_cands and t > last_close_exit_t and t > last_open_exit_t:
                    wf = next(f for f in prio_order if f in sw_cands)
                    pos = _open_swing(wf, sw_cands[wf], cash, t)
                    cash = 0.0
                    day_owner = wf
            elif (t - last_v3_exit_t >= 1) and (t > last_close_exit_t) and (t > last_open_exit_t):
                v3_p = {f: _try_v3(t, f) for f in v3_fams}
                v3_p = {k: v for k, v in v3_p.items() if v is not None}
                sw_open_p = {}
                if arch in ("ARCH_A", "ARCH_B", "ARCH_C"):
                    for f in ("E3", "E2"):
                        c = _try_swing(t, f)
                        if c is not None and c["buy_mode"] == "OPEN":
                            sw_open_p[f] = c
                if arch == "ARCH_C":
                    comb = {}
                    for k, v in v3_p.items(): comb[k] = ("V3", v)
                    for k, v in sw_open_p.items(): comb[k] = ("SWING", v)
                    if comb:
                        wf = next(s for s in prio_order if s in comb)
                        k_typ, obj = comb[wf]
                        pos = _open_v3(wf, obj, cash, t) if k_typ == "V3" else _open_swing(wf, obj, cash, t)
                        cash = 0.0
                        day_owner = wf
                else:
                    if v3_p:
                        wst = max(v3_p.keys(), key=lambda s: v3_pri_rk[s])
                        pos = _open_v3(wst, v3_p[wst], cash, t)
                        cash = 0.0
                        day_owner = wst
                    elif sw_open_p:
                        wf = next(f for f in prio_order if f in sw_open_p)
                        pos = _open_swing(wf, sw_open_p[wf], cash, t)
                        cash = 0.0
                        day_owner = wf

        # Step 4: Intraday & Close MTM + Exit Checks
        exited_close_today = False
        if pos is not None and pos["kind"] == "V3":
            m = pos["m"]
            held_vec[wt] = 1.0
            owner_vec[wt] = pos["strat"]
            if v3_mode == "PEAK_IN_WINDOW" and t == pos["t_peak"]:
                ex_px = float(hub["ah"][t, m])
                pos["peak_h"] = max(pos["peak_h"], ex_px / pos["px_in"] - 1.0)
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, f"PEAK_IN_{pos['H']}D", 1430, inc_ex=False)
                cash = proc; pos = None; last_v3_exit_t = t; last_close_exit_t = t; exited_close_today = True
                end_eq = cash
            else:
                ht_t = bool(hub["ht"][t, m])
                cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
                cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
                pos["last_ac"] = cur_ac
                pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                end_eq = pos["sh"] * cur_ac
                if not pos["pending"]:
                    if v3_mode == "PURE_TIME_NO_SL" and (t - pos["ent_t"] + 1) >= pos["H"]:
                        pos["pending"] = True; pos["reason"] = f"TIME_EXIT_{pos['H']}D"
                    elif v3_mode == "PEAK_IN_WINDOW" and pos["t_peak"] == -1 and t >= pos["w_hi"]:
                        pos["pending"] = True; pos["reason"] = f"PEAK_FALLBACK_{pos['H']}D"
        elif pos is not None and pos["kind"] == "SWING":
            m = pos["m"]
            held_vec[wt] = 1.0
            owner_vec[wt] = pos["strat"]
            if t > pos["ent_t"]:
                ht_t = bool(hub["ht"][t, m])
                cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else pos["last_ac"]
                pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                exited, ex_px, eh, rsn = _check_swing_exit_step(hub, pos, t)
                if exited:
                    proc = pos["sh"] * ex_px * (1.0 - c_sell)
                    net_r = float(proc / pos["cb"] - 1.0)
                    _rec(pos, t, ex_px, proc, rsn, eh, inc_ex=(eh == 1500))
                    if pos["strat"] == "E2" and e2_cooldown_days > 0 and rsn.startswith(("STOP", "STALL")):
                        e2_cd_until[hub["codes"][m]] = max(e2_cd_until.get(hub["codes"][m], -9999), t + e2_cooldown_days)
                    cash = proc; pos = None
                    if eh > 925:
                        last_close_exit_t = t
                        exited_close_today = True
                    else:
                        last_open_exit_t = t
                        exited_0925_today = True
                    end_eq = cash
                else:
                    cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
                    pos["last_ac"] = cur_ac
                    end_eq = pos["sh"] * cur_ac
            else:
                # Day of entry (T+1 09:25 Open bought this morning; mark to close, cannot sell T+0!)
                cur_ac = float(hub["ac_ff"][t, m]) if np.isfinite(hub["ac_ff"][t, m]) else pos["px_in"]
                cur_ah = float(hub["ah"][t, m]) if np.isfinite(hub["ah"][t, m]) else cur_ac
                pos["last_ac"] = cur_ac
                pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                end_eq = pos["sh"] * cur_ac
        else:
            end_eq = cash

        # Step 5: 14:55 EOD Swing Entry (strictly when flat & ZERO close-exit T+0 violation!)
        if pos is None and t < i1 and (not exited_close_today) and (t > last_close_exit_t):
            if allow_same_day_0925_to_1455 or (not exited_0925_today):
                sw_eod_p = {}
                for f in ("E3", "E2"):
                    c = _try_swing(t, f)
                    if c is not None and c["buy_mode"] == "EOD":
                        sw_eod_p[f] = c
                if sw_eod_p:
                    # For ARCH_A EOD: strictly zero t+1 open-gap peek!
                    # eod_v3_guard="NONE": pure causal 14:55 blind fill; "SCORE_T": 14:55 approx V3 close-score check (no t+1 gap).
                    v3_fires_eod = False
                    if arch == "ARCH_A" and eod_v3_guard == "SCORE_T":
                        for f in v3_fams:
                            if f == "S1" and (t - last_s1_sig < 8):
                                continue
                            raw_t = v3_sigs.get(f, {}).get(t, [])
                            if any(
                                int(c["score"]) >= v3_thrs[f]
                                and (f == "S4" or not v3_tags.get((t, c["m"]), False))
                                for c in raw_t
                            ):
                                v3_fires_eod = True
                                break
                    if not v3_fires_eod:
                        wf = next(f for f in prio_order if f in sw_eod_p)
                        pos = _open_swing(wf, sw_eod_p[wf], cash, t)
                        cash = 0.0
                        end_eq = pos["sh"] * pos["last_ac"]
                        # Note: held_vec[wt] stays 0 for 14:55 buy day, or count ownership starting next bar (same MTM nav)
                        if owner_vec[wt] == "CASH":
                            owner_vec[wt] = f"{wf}_EOD_IN"

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    # Mark open position to end_date close if still held
    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _rec(pos, i1, ex_px, proc, "HOLDING_OPEN_EOD", 1500, inc_ex=True)

    return {
        "dates": dates_w,
        "daily_ret": pret,
        "held_frac": held_vec,
        "owner": owner_vec,
        "trades": pd.DataFrame(trades),
        "preempt_swaps": preempt_swaps,
        "c300": hub["c300_c"][i0 : i1 + 1],
    }


def compute_7metrics(res: dict, lo: str, hi: str) -> dict[str, Any]:
    """Compute exact D15 7+ metrics over [lo, hi] with CSI 300 net excess & bps/day."""
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if not m.any():
        return {"n": 0, "mult": 1.0}
    dr = res["daily_ret"][m].copy()
    if dr.size > 0 and lo == str(dates[0]):
        pass
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
    dd = nav / pk - 1.0
    mdd = float(np.min(dd)) * 100.0
    n_days = int(len(dr))
    yrs = max(n_days / 242.0, 1e-6)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = (cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    ann_vol = float(np.std(dr, ddof=1) * math.sqrt(242.0)) if n_days > 2 else 0.0
    sharpe = (float(np.mean(dr) * 242.0) / ann_vol) if ann_vol > 1e-9 else 0.0

    # CSI 300 return over exact same trading days
    c3 = res["c300"]
    c3_r = np.zeros(len(dates), dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-9) - 1.0
    c3_sub = c3_r[m].copy()
    if lo == str(dates[0]) and len(c3_sub) > 0:
        c3_sub[0] = 0.0
    c3_mult = float(np.prod(1.0 + c3_sub))
    c3_ret_pct = (c3_mult - 1.0) * 100.0
    ret_pct = (mult - 1.0) * 100.0
    excess_csi300_pp = ret_pct - c3_ret_pct
    bps_per_day = float(np.mean(dr) * 10000.0)

    tr = res["trades"]
    sub = tr[(tr["signal_date"] >= lo) & (tr["signal_date"] <= hi)] if not tr.empty else tr
    n_tr = int(len(sub))
    if n_tr > 0:
        ra = sub["ret"].to_numpy(np.float64)
        wins = ra[ra > 0]; losses = ra[ra <= 0]
        wr = float((ra > 0).mean() * 100.0)
        mean_r = float(ra.mean() * 100.0)
        med_r = float(np.median(ra) * 100.0)
        hd = float(sub["hold_days"].mean())
        plr = (float(wins.mean()) / abs(float(losses.mean()))) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else (99.0 if len(wins) else 0.0)
        sr = np.sort(ra)
        ex3 = mult
        for rt in sr[-min(3, len(sr)):]:
            if rt > 0:
                ex3 /= max(0.05, 1.0 + float(rt))
        by_s = sub["strat"].value_counts().to_dict()
        mean_by_s = {k: round(float(g["ret"].mean() * 100.0), 2) for k, g in sub.groupby("strat")}
    else:
        wr = mean_r = med_r = hd = plr = 0.0
        ex3 = mult
        by_s, mean_by_s = {}, {}

    hf = res["held_frac"][m]
    util_pct = float(hf.mean() * 100.0)
    cash_days = int((hf < 0.5).sum())

    return {
        "n": n_tr, "wr_pct": round(wr, 1), "mean_pct": round(mean_r, 2), "med_pct": round(med_r, 2),
        "mult": round(mult, 3), "ret_pct": round(ret_pct, 2), "ex3_mult": round(ex3, 3),
        "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2), "sharpe": round(sharpe, 2),
        "bps_per_day": round(bps_per_day, 2), "avg_hold_days": round(hd, 2), "plr": round(plr, 2),
        "csi300_ret_pct": round(c3_ret_pct, 2), "excess_csi300_pp": round(excess_csi300_pp, 2),
        "util_pct": round(util_pct, 1), "cash_days": cash_days, "n_days": n_days,
        "by_strat": by_s, "mean_by_strat": mean_by_s,
    }
