#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Pure-tape exit trees and causal simulation engine for S1 Policy Card V2.1."""
from __future__ import annotations

import numpy as np
import pandas as pd

EXIT_NAMES = (
    "X0_V2_BASE",
    "X1_SOFT_CLIMAX_H20",
    "X2_H15_OR_TREND_EXT",
    "X3_H20_STRONG_RUNNER_TO_35",
    "X4_LATE_PEAK_TURN_H20",
    "X5_PURE_20D_NO_CLIMAX",
)


def make_exit_fn(exit_name: str, scale: float = 1.0):
    """Return a strictly causal daily exit decision function using <= cur data."""
    def fn(**k) -> str | None:
        st = k["state"]
        hd = k["hd"]
        if exit_name == "X5_PURE_20D_NO_CLIMAX":
            return None
        if exit_name in ("X0_V2_BASE", "X4_LATE_PEAK_TURN_H20"):
            pk_t = 0.20 * scale
            xs_t = 2.5 * scale
            rp_t = min(0.95, 0.85 * scale)
            g1_t = 6.0 * scale
            aspk_t = 2.5 * scale
            ush_t = 0.04 * scale
            if hd >= 3 and k["peak_gc"] >= pk_t and (
                (k["xs"] >= xs_t and k["x5"] >= 3)
                or (np.isfinite(k["rp_c"]) and k["rp_c"] >= rp_t and k["r1_c"] < 0.0)
                or (k["g1"] >= g1_t and k["ge"] >= 0.45 and k["r1_c"] <= -0.02)
                or (np.isfinite(k["aspk_c"]) and k["aspk_c"] >= aspk_t and np.isfinite(k["ush_c"]) and k["ush_c"] >= ush_t and k["r1_c"] < 0.0)
            ):
                return "EXIT_CLIMAX_CIRCUIT"
            if exit_name == "X4_LATE_PEAK_TURN_H20" and hd >= 10 and k["peak_gh"] >= 0.25 and st["below_ma10_streak"] >= 2 and k["dd_h"] <= -0.12:
                return "EXIT_X4_LATE_TURN"
            return None

        # Relaxed climax rules shared by X1, X2, X3
        def _soft_climax() -> str | None:
            if hd >= 3 and k["peak_gc"] >= 0.20:
                if (k["xs"] >= 2.0 and k["x5"] >= 3) or (np.isfinite(k["rp_c"]) and k["rp_c"] >= 0.85 and k["r1_c"] < 0.0) or (k["g1"] >= 4.0 and k["ge"] >= 0.40 and k["r1_c"] <= -0.01):
                    return "EXIT_X1_EUPHORIA"
                if np.isfinite(k["aspk_c"]) and k["aspk_c"] >= 1.8 and (k["r1_c"] <= -0.03 or (np.isfinite(k["ush_c"]) and k["ush_c"] >= 0.04 and k["r1_c"] < 0.0)):
                    return "EXIT_X1_VOL_DIST"
                if st["below_ma5_streak"] >= 2 and k["dd_c"] <= -0.10:
                    return "EXIT_X1_MA5_TURN"
            return None

        if exit_name == "X1_SOFT_CLIMAX_H20":
            return _soft_climax()
        if exit_name == "X2_H15_OR_TREND_EXT":
            r = _soft_climax()
            if r is not None:
                return r
            if hd == 14:
                if k["g_ret"] < 0.15 or not (np.isfinite(k["m10"]) and k["cur_c"] >= k["m10"]):
                    return "EXIT_X2_D15_TRIM"
                st["max_hold"] = 25
                st["extended"] = True
            return None
        if exit_name == "X3_H20_STRONG_RUNNER_TO_35":
            r = _soft_climax()
            if r is not None:
                return r
            if not st["extended"]:
                if hd == 19 and k["g_ret"] >= 0.35 and np.isfinite(k["m10"]) and k["cur_c"] >= k["m10"] and np.isfinite(k["m20_slp"]) and k["m20_slp"] > 0:
                    st["max_hold"] = 35
                    st["extended"] = True
            elif st["below_ma10_streak"] >= 2:
                return "EXIT_X3_EXT_MA10"
            return None
        raise ValueError(f"Unknown exit_name: {exit_name}")
    return fn


def run_single_trade(env, t_cur: int, cand: dict, ent_px: float, t_end: int, cost_buy: float, cost_sell: float, exit_fn, max_hold: int = 20):
    best_j = cand["j"]
    ent_t = t_cur + 1
    cl_ent = float(env.mm["adj_c_ff"][ent_t, best_j])
    prev_val = cl_ent
    peak_c = max(ent_px, cl_ent)
    hi_0 = float(env.mm["adj_high"][ent_t, best_j])
    peak_h = max(ent_px, hi_0 if np.isfinite(hi_0) else cl_ent)
    j_last = int(env.last_idx[best_j]) if env.last_idx[best_j] >= 0 else t_end
    state = {"below_ma5_streak": 0, "below_ma10_streak": 0, "max_hold": max_hold, "extended": False}
    cur = ent_t
    ex_t = None
    reason = None
    daily_rets = [(ent_t, (cl_ent / ent_px) * (1.0 - cost_buy) - 1.0)]

    limit_t = min(ent_t + state["max_hold"], t_end, j_last)
    while cur < limit_t:
        hd = cur - ent_t
        cur_c = float(env.mm["adj_c_ff"][cur, best_j])
        cur_h = float(env.mm["adj_high"][cur, best_j])
        if not np.isfinite(cur_h):
            cur_h = cur_c
        peak_c = max(peak_c, cur_c)
        peak_h = max(peak_h, cur_h)
        g_ret = cur_c / ent_px - 1.0
        peak_gc = peak_c / ent_px - 1.0
        peak_gh = peak_h / ent_px - 1.0
        dd_c = cur_c / peak_c - 1.0
        dd_h = cur_c / peak_h - 1.0
        r1_c = float(env.mm["ret_1d"][cur, best_j])
        m5 = float(env.mm["ma5"][cur, best_j])
        m10 = float(env.mm["ma10"][cur, best_j])
        m20_slp = float(env.mm["ma20_slope_5d"][cur, best_j])
        state["below_ma5_streak"] = (state["below_ma5_streak"] + 1) if (np.isfinite(m5) and cur_c < m5) else 0
        state["below_ma10_streak"] = (state["below_ma10_streak"] + 1) if (np.isfinite(m10) and cur_c < m10) else 0
        s2_c = int(env.mm["sw_l2"][cur, best_j])

        if env.is_gov_blocked(cur, best_j, 0):
            trig = "NOFIN_GOV_EXIT"
        else:
            trig = exit_fn(
                hd=hd, cur_c=cur_c, g_ret=g_ret, peak_gc=peak_gc, peak_gh=peak_gh, dd_c=dd_c, dd_h=dd_h,
                r1_c=r1_c, m5=m5, m10=m10, m20_slp=m20_slp,
                xs=float(env.mm["xq_surge_5v60"][cur, best_j]), x5=int(env.mm["xq_cnt_5d"][cur, best_j]),
                g1=float(env.mm["gb_surge_1v60"][cur, best_j]), ge=float(env.mm["gb_euph_ratio_5d"][cur, best_j]),
                aspk_c=float(env.mm["amt_spk"][cur, best_j]), ush_c=float(env.mm["upper_shadow_pct"][cur, best_j]),
                rp_c=float(env.mm["sw2_ret_pct_t1"][cur, s2_c]), state=state,
            )
        limit_t = min(ent_t + state["max_hold"], t_end, j_last)
        if trig is not None:
            et = cur + 1
            while et < min(t_end, j_last) and not bool(env.mm["sellable_open"][et, best_j]):
                cx = float(env.mm["adj_c_ff"][et, best_j])
                daily_rets.append((et, cx / prev_val - 1.0))
                prev_val = cx
                et += 1
            ex_t = min(et, t_end)
            ex_px = float(env.mm["adj_open"][ex_t, best_j]) if bool(env.mm["sellable_open"][ex_t, best_j]) else float(env.mm["adj_c_ff"][ex_t, best_j])
            daily_rets.append((ex_t, (ex_px / prev_val) * (1.0 - cost_sell) - 1.0))
            reason = trig
            break
        nxt = cur + 1
        if nxt < limit_t:
            cn = float(env.mm["adj_c_ff"][nxt, best_j])
            daily_rets.append((nxt, cn / prev_val - 1.0))
            prev_val = cn
        cur = nxt

    if ex_t is None:
        et = limit_t
        while et < min(t_end, j_last) and not bool(env.mm["sellable_open"][et, best_j]):
            cx = float(env.mm["adj_c_ff"][et, best_j])
            daily_rets.append((et, cx / prev_val - 1.0))
            prev_val = cx
            et += 1
        ex_t = min(et, t_end)
        ex_px = float(env.mm["adj_open"][ex_t, best_j]) if bool(env.mm["sellable_open"][ex_t, best_j]) else float(env.mm["adj_c_ff"][ex_t, best_j])
        daily_rets.append((ex_t, (ex_px / prev_val) * (1.0 - cost_sell) - 1.0))
        reason = f"EXIT_PRY_{state['max_hold']}D_WIN" + ("_EXT" if state["extended"] else "")

    net_r = (ex_px / ent_px) * (1.0 - cost_buy) * (1.0 - cost_sell) - 1.0
    return ex_t, ex_px, net_r, reason, peak_gc, peak_gh, daily_rets
