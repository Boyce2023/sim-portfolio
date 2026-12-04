#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44c_sim.py — Volatility / Vol-of-Vol / Anomaly tiered-exit simulator (full & tranche)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sim_single_trade(
    px: dict, vm: dict, ent_t: int, m: int, hb: int, mode: str, rt_bps: float = 30.0,
) -> dict:
    """Simulate one trade from entry open (ent_t) under specified exit mode. Zero lookahead."""
    T = int(px["T"])
    ac, ao, ht, is_zt, sell_ok = px["ac_ff"], px["ao"], px["ht"], px["is_zt"], px["sellable_open"]
    amp20_m, std20_m, ampz_m = vm["amp20"], vm["amp20_std"], vm["amp_z"]
    dev10_m, dev30_m = vm["dev10"], vm["dev30"]

    px_in = float(ao[ent_t, m])
    last_ac = px_in
    pk = 0.0
    rem = 1.0
    realized = 0.0
    tier1_done = False
    tier2_done = False
    c_buy, c_sell = rt_bps * 0.5e-4, rt_bps * 0.5e-4

    # Entry-day causal baseline volatility (strictly ent_t - 1)
    t_prev = max(0, ent_t - 1)
    a20_in = float(amp20_m[t_prev, m]) if np.isfinite(amp20_m[t_prev, m]) else 0.05
    s20_in = float(std20_m[t_prev, m]) if np.isfinite(std20_m[t_prev, m]) else 0.02
    a20_in = float(np.clip(a20_in, 0.02, 0.14))
    cv_in = s20_in / max(a20_in, 0.01)

    ex_t = min(T - 1, ent_t + hb)
    reason = f"TIME_EXIT_{hb}D"
    tranche_hits = 0

    for t in range(ent_t, T - 1):
        age = t - ent_t + 1
        if ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0:
            last_ac = float(ac[t, m])
        cr = last_ac / px_in - 1.0
        pk = max(pk, cr)
        zt = bool(is_zt[t, m])
        ac5 = ac[max(0, t - 4) : t + 1, m]
        ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else last_ac
        below_ma5 = last_ac < ma5 * 0.998

        a20 = float(amp20_m[t, m]) if np.isfinite(amp20_m[t, m]) else a20_in
        a20 = float(np.clip(a20, 0.02, 0.14))
        az = float(ampz_m[t, m])
        d10 = float(dev10_m[t, m])
        d30 = float(dev30_m[t, m])
        near_anom = (d10 >= 0.72) or (d30 >= 1.50)

        # Next-day open sell price helper
        def _exec_sell(t_sig: int) -> tuple[int, float]:
            ts = t_sig + 1
            while ts < T - 1 and not (ht[ts, m] and sell_ok[ts, m] and np.isfinite(ao[ts, m]) and ao[ts, m] > 0):
                ts += 1
            p_out = float(ao[ts, m]) if (np.isfinite(ao[ts, m]) and ao[ts, m] > 0) else last_ac
            return ts, (p_out * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0

        # Tranche split mode: sell 1/3 at tier1, 1/3 at tier2, rest at E0
        if mode == "V5_Split_Tranche" and (not zt) and age >= 2:
            if (not tier1_done) and cr >= max(0.10, 2.5 * a20_in):
                _, r_part = _exec_sell(t)
                realized += (1.0 / 3.0) * r_part
                rem -= 1.0 / 3.0
                tier1_done = True; tranche_hits += 1
            elif tier1_done and (not tier2_done) and cr >= max(0.20, 4.5 * a20_in):
                _, r_part = _exec_sell(t)
                realized += (1.0 / 3.0) * r_part
                rem -= 1.0 / 3.0
                tier2_done = True; tranche_hits += 1

        # Decide full exit of remaining position
        do_exit = False
        if zt and age < hb + 3:
            do_exit = False
        elif mode in ("E0", "V5_Split_Tranche"):
            if (not zt) and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and below_ma5:
                do_exit, reason = True, "MA5_HARVEST"
        elif mode == "V1_VolAdaptive":
            pk_th = float(np.clip(3.5 * a20, 0.12, 0.30))
            dd_th = float(np.clip(1.6 * a20, 0.055, 0.13))
            if (not zt) and age >= 4 and pk >= pk_th and cr < pk - dd_th and below_ma5:
                do_exit, reason = True, "VOL_ADAPT_HARV"
        elif mode == "V2_VolVarTighten":
            pk_th = float(np.clip(3.5 * a20, 0.12, 0.30))
            dd_th = float(np.clip(1.6 * a20, 0.055, 0.13))
            # Vol-of-vol spike: calm stock suddenly erupts (>2 std amp spike) while profitable -> tighten dd by half
            if az >= 2.0 and cr >= 0.08:
                dd_th *= 0.50
            if (not zt) and age >= 3 and pk >= pk_th and cr < pk - dd_th and below_ma5:
                do_exit, reason = True, "VOLVAR_HARV"
            elif (not zt) and age >= 3 and az >= 2.5 and cr >= 0.15 and last_ac < float(ao[t, m]):
                do_exit, reason = True, "VOLVAR_SPIKE_EXIT"
        elif mode == "V3_AnomalyGuard":
            if (not zt) and near_anom and cr >= 0.12 and (below_ma5 or cr < pk - 0.05):
                do_exit, reason = True, "ANOMALY_GUARD"
            elif (not zt) and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and below_ma5:
                do_exit, reason = True, "MA5_HARVEST"
        elif mode == "V4_GraduatedTier_Full":
            # Volatility-normalized graduated drawdown tightening + vol-of-vol & anomaly tighten
            mult_pk = pk / max(a20, 0.025)
            if mult_pk >= 7.0 or (near_anom and pk >= 0.15):
                dd_th = 0.9 * a20
            elif mult_pk >= 4.5:
                dd_th = 1.3 * a20
            elif mult_pk >= 2.8:
                dd_th = 1.8 * a20
            else:
                dd_th = 9.9
            if az >= 2.0 and cv_in < 0.45 and pk >= 0.10:
                dd_th = min(dd_th, 1.0 * a20)
            if (not zt) and age >= 3 and dd_th < 1.0 and cr < pk - dd_th and below_ma5:
                do_exit, reason = True, "GRAD_TIER_HARV"
        elif mode == "V6_VolVar_GradSplit":
            # Graduated split ONLY when vol-of-vol spikes or anomaly nears, else E0
            if (not zt) and (not tier1_done) and age >= 3 and ((az >= 2.0 and cr >= 0.12) or (near_anom and cr >= 0.15)):
                _, r_part = _exec_sell(t)
                realized += 0.50 * r_part
                rem -= 0.50
                tier1_done = True; tranche_hits += 1
            if (not zt) and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and below_ma5:
                do_exit, reason = True, "MA5_HARVEST"

        if not do_exit and age >= hb and not (zt and age < hb + 3):
            do_exit, reason = True, f"TIME_EXIT_{hb}D"

        if do_exit:
            ex_t, r_rem = _exec_sell(t)
            realized += rem * r_rem
            return {
                "ex_t": ex_t, "hold_days": ex_t - ent_t, "ret": realized,
                "pk_close": pk, "reason": reason, "tranches": tranche_hits,
                "a20_in": a20_in, "cv_in": cv_in, "max_az": az,
            }

    ex_t = T - 1
    p_out = float(ao[ex_t, m]) if (np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0) else last_ac
    realized += rem * ((p_out * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return {
        "ex_t": ex_t, "hold_days": ex_t - ent_t, "ret": realized,
        "pk_close": pk, "reason": "EOD_FORCE", "tranches": tranche_hits,
        "a20_in": a20_in, "cv_in": cv_in, "max_az": 0.0,
    }
