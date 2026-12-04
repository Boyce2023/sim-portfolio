#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44d_sim.py — Exact run_l41_sim parity simulator supporting constructive exit variants."""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_exact_sim(
    px: dict, vm: dict, queue: dict, start_date: str, end_date: str,
    exit_mode: str = "E0", rt_bps: float = 30.0, exclude_924: bool = True,
) -> dict:
    """Exact parity with l41_sim_engine.run_l41_sim (E0 == 115.49x, C2 == 171.15x)."""
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    c_buy, c_sell = rt_bps * 0.5e-4, rt_bps * 0.5e-4
    ac, ao, ht, is_zt, sell_ok = px["ac_ff"], px["ao"], px["ht"], px["is_zt"], px["sellable_open"]
    amp20_m, ampz_m = vm["amp20"], vm["amp_z"]

    cash = 1.0
    pos = None
    last_exit_t = -999
    T_w = i1 - i0 + 1
    pret = np.zeros(T_w, dtype=np.float64)
    trades = []

    def _pick(t: int):
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        for c in queue.get(t, []):
            if int(c["sig_t"]) < i0:
                continue
            if exclude_924 and ("2024-09-24" <= str(dates[int(c["sig_t"])]) <= "2024-10-10"):
                continue
            if -2.0 <= float(c["gap_pct"]) <= 4.5:
                return c
        return None

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (cash + pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        # Execute pending partial split or full exit at open
        if pos is not None and pos["pending_half"] and not pos["pending"]:
            m = pos["m"]
            if ht[t, m] and sell_ok[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                sh_sell = pos["sh"] * 0.5
                cash += sh_sell * float(ao[t, m]) * (1.0 - c_sell)
                pos["sh"] -= sh_sell
                pos["half_done"] = True
                pos["pending_half"] = False

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if ht[t, m] and sell_ok[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m])
                cash += pos["sh"] * ex_px * (1.0 - c_sell)
                ret = cash / pos["eq_in"] - 1.0
                trades.append({
                    "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]),
                    "code": pos["code"], "name": pos["name"], "branch": pos["branch"],
                    "ret_pct": ret * 100.0, "hold_days": t - pos["ent_t"], "reason": pos["reason"],
                })
                pos = None
                last_exit_t = t

        # Entry if flat and not sold today
        if pos is None and t > last_exit_t:
            c = _pick(t)
            if c is not None:
                m = int(c["m"])
                px_in = float(ao[t, m])
                t_prev = max(0, t - 1)
                a20_in = float(amp20_m[t_prev, m]) if np.isfinite(amp20_m[t_prev, m]) else 0.05
                a20_in = float(np.clip(a20_in, 0.02, 0.14))
                eq_in = cash
                sh = cash / (px_in * (1.0 + c_buy))
                cash = 0.0
                pos = {
                    "m": m, "code": c["code"], "name": c["name"], "branch": c["branch"],
                    "ent_t": t, "hb": int(c["hold_days"]), "px_in": px_in, "last_ac": px_in,
                    "sh": sh, "eq_in": eq_in, "pk": 0.0, "a20_in": a20_in,
                    "pending": False, "pending_half": False, "half_done": False, "reason": "",
                }

        # Mark to close and check EOD exit signals
        if pos is not None:
            m = pos["m"]
            if ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0:
                pos["last_ac"] = float(ac[t, m])
            cur_ac = pos["last_ac"]
            cr = cur_ac / pos["px_in"] - 1.0
            pos["pk"] = max(pos["pk"], cr)
            age = t - pos["ent_t"] + 1
            zt = bool(is_zt[t, m])
            ac5 = ac[max(0, t - 4) : t + 1, m]
            ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
            below_ma5 = cur_ac < ma5 * 0.998
            is_red = ht[t, m] and np.isfinite(ao[t, m]) and cur_ac < float(ao[t, m]) * 0.995
            az = float(ampz_m[t, m])
            a20 = float(np.clip(amp20_m[t, m], 0.02, 0.14)) if np.isfinite(amp20_m[t, m]) else pos["a20_in"]

            if not pos["pending"]:
                # Partial split ONLY on weakness + vol-of-vol spike while profitable
                if exit_mode in ("X1_WeakSplit", "X3_WeakSplit_VolStop") and (not pos["half_done"]) and (not zt) and age >= 3:
                    if cr >= max(0.12, 2.5 * a20) and ((az >= 2.0 and is_red) or (pos["pk"] >= 0.18 and below_ma5)):
                        pos["pending_half"] = True
                # Volatility-adaptive stop-loss on abnormal breakdown
                if exit_mode in ("X2_VolStop", "X3_WeakSplit_VolStop") and (not zt) and age >= 3:
                    stop_th = -float(np.clip(2.4 * pos["a20_in"], 0.08, 0.14))
                    if cr <= stop_th and below_ma5:
                        pos["pending"], pos["reason"] = True, "VOL_STOP"
                # Standard E0 harvest + ZT-ride + time exit
                if not pos["pending"]:
                    if zt and age < pos["hb"] + 3:
                        pass
                    elif (not zt) and age >= 4 and pos["pk"] >= 0.20 and cr < pos["pk"] - 0.09 and below_ma5:
                        pos["pending"], pos["reason"] = True, "MA5_HARVEST"
                    elif age >= pos["hb"]:
                        pos["pending"], pos["reason"] = True, f"TIME_EXIT_{pos['hb']}D"

        cur_eq = cash if pos is None else (cash + pos["sh"] * pos["last_ac"])
        raw_r = cur_eq / prev_eq - 1.0 if prev_eq > 0 else 0.0
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            raw_r = 0.0
        pret[wt] = raw_r

    eq_curve = np.cumprod(1.0 + pret)
    pk_curve = np.maximum.accumulate(eq_curve)
    mdd = float(np.min(eq_curve / pk_curve - 1.0)) * 100.0
    def _sl_mult(a: str, b: str) -> float:
        m_w = (dates[i0 : i1 + 1] >= a) & (dates[i0 : i1 + 1] <= b)
        return float(np.prod(1.0 + pret[m_w])) if m_w.any() else 1.0
    df_t = pd.DataFrame(trades)
    vlt_t = df_t[df_t["entry_date"] >= "2025-07-01"] if not df_t.empty else pd.DataFrame()
    yrs = max((pd.Timestamp(end_date) - pd.Timestamp(start_date)).days / 365.25, 0.5)
    cal = (float(eq_curve[-1]) ** (1.0 / yrs) - 1.0) / max(abs(mdd) / 100.0, 1e-4)
    return {
        "full": round(float(eq_curve[-1]), 2), "is": round(_sl_mult("2021-01-04", "2023-12-31"), 2),
        "val": round(_sl_mult("2024-01-01", "2025-06-30"), 2), "vlt": round(_sl_mult("2025-07-01", "2026-12-02"), 2),
        "mdd": round(mdd, 2), "cal": round(cal, 2), "n": len(df_t),
        "wr": round(float((df_t["ret_pct"] > 0).mean() * 100), 1) if not df_t.empty else 0.0,
        "vlt_wr": round(float((vlt_t["ret_pct"] > 0).mean() * 100), 1) if not vlt_t.empty else 0.0,
        "trades": df_t,
    }
