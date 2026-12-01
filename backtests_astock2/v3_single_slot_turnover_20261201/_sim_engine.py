#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Causal single-slot and dual-slot simulation engine with turnover, delay, exit, and preemption controls."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

P6_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout")
if str(P6_DIR) not in sys.path:
    sys.path.insert(0, str(P6_DIR))

import _p6_merge_sim as ms  # noqa: E402


def sim_portfolio_flex(
    env: ms.SlimSimEnv,
    sig_dicts: dict[str, dict[int, list[dict]]],
    thr_map: dict[str, int],
    allow_strats: tuple[str, ...] = ("S1", "S2", "S3"),
    arbiter_mode: str = "A3b",
    priority: tuple[str, ...] = ("S1", "S3", "S2"),
    s1_max_hold: int = 20,
    s2_max_hold: int = 60,
    s2_delay: int = 0,
    s2_exit_mode: str = "tech_cap",
    s3_max_hold: int = 150,
    s3_exit_mode: str = "orig",
    preempt_mode: str = "none",
    reenter_same_day: bool = False,
) -> dict:
    """Strictly causal 100% single-slot simulator with configurable hold caps, S2 delay, exit modes, and S2 preemption."""
    dates, T = env.dates, env.T
    c_buy, c_sell = ms.cost_pair(30)
    cash = 1.0
    pos = None
    last_exit = -99
    last_s1_sig = -999
    held_vec = np.zeros(T, dtype=np.float64)
    pret = np.zeros(T, dtype=np.float64)
    trades: list[dict] = []

    if arbiter_mode == "P_S1_S3_S2":
        eff_pri, use_a3b = ("S1", "S3", "S2"), False
    elif arbiter_mode == "P_S3_S1_S2":
        eff_pri, use_a3b = ("S3", "S1", "S2"), False
    elif arbiter_mode == "P_S3_S2_S1":
        eff_pri, use_a3b = ("S3", "S2", "S1"), False
    elif arbiter_mode == "A3b":
        eff_pri, use_a3b = ("S1", "S3", "S2"), True
    else:
        eff_pri, use_a3b = priority, False

    def try_pick(t: int, strat: str):
        if strat not in allow_strats:
            return None
        ts = (t - 1 - s2_delay) if strat == "S2" else (t - 1)
        if ts < 0:
            return None
        if strat == "S1" and (ts - last_s1_sig < 8):
            return None
        cands = sig_dicts[strat].get(ts)
        if not cands:
            return None
        if strat == "S2":
            buy_cands = [
                c for c in cands
                if bool(env.ht[t, c["m"]] and env.buy_d[t, c["m"]] and np.isfinite(env.ao[t, c["m"]]) and env.ao[t, c["m"]] > 0)
            ]
            for rk_i, c in enumerate(buy_cands[:3], 1):
                if s2_delay == 0:
                    if c["buyable_next"]:
                        return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts
                else:
                    m = int(c["m"])
                    px_e = float(env.ao[t, m])
                    ref_px = float(env.pac[t, m])
                    if np.isfinite(ref_px) and ref_px > 0:
                        gap = px_e / ref_px - 1.0
                        r20v = float(env.r20[t - 1, m]) if np.isfinite(env.r20[t - 1, m]) else 0.0
                        if not (gap > 0.08 or (r20v > 0.0 and gap > 0.05)):
                            return c, px_e, round(gap * 100.0, 2), rk_i, ts
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts
        return None

    def pick_winner(picks: dict) -> str:
        if use_a3b:
            pri_rk = {st: -i for i, st in enumerate(eff_pri)}
            return max(picks.keys(), key=lambda st: (picks[st][0]["score"] - thr_map[st], pri_rk.get(st, -9)))
        return next(st for st in eff_pri if st in picks)

    def open_pos(t: int, win_st: str, pk_tuple, cb: float) -> dict:
        nonlocal last_s1_sig
        c, px_e, gap_v, rk_i, ts = pk_tuple
        m = int(c["m"])
        sh = (cb / (1.0 + c_buy)) / px_e
        if win_st == "S1":
            last_s1_sig = ts
        ref_t = t - 1
        ent_b = bool(np.isfinite(env.ma20[ref_t, m]) and env.ac_ff[ref_t, m] < env.ma20[ref_t, m])
        j_last = int(env.last_idx[m]) if env.last_idx[m] >= 0 else (T - 1)
        return {
            "strat": win_st, "orig_strat": win_st, "m": m, "sig_t": ts, "ent_t": t,
            "px_in": px_e, "cb": cb, "sh": sh, "last_ac": px_e, "peak_c": px_e,
            "peak_h": 0.0, "pending": False, "reason": "", "recl": not ent_b,
            "sc": int(c["score"]), "thr": int(thr_map[win_st]), "gap": gap_v, "rank": rk_i,
            "name": c["name"], "sw2": c["sw2"], "s1_limit_t": min(t + s1_max_hold, j_last),
            "just_entered": True,
        }

    def rec_trade(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        trades.append({
            "orig_strat": p["orig_strat"], "ticker": str(env.tickers[p["m"]]),
            "code": str(env.codes[p["m"]]), "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]),
            "exit_date": str(dates[ex_t]), "hold_days": int(ex_t - p["ent_t"]),
            "score": int(p["sc"]), "thr": int(p["thr"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px), "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2), "exit_reason": rsn,
        })

    for t in range(1, T):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        just_preempted = False

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if pos["strat"] == "S1":
                sell_ok = bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0
            else:
                sell_ok = bool(env.ht[t, m]) and bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0
            if sell_ok:
                ex_px = float(env.ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, pos["reason"])
                cash = proc
                pos = None
                last_exit = t

        if t < T - 1 and pos is not None and (not pos["pending"]) and pos["orig_strat"] == "S2" and preempt_mode != "none":
            hd_pre = t - pos["ent_t"]
            pk_prev = pos["peak_c"] / pos["px_in"] - 1.0
            cur_prev = pos["last_ac"] / pos["px_in"] - 1.0
            do_check = (hd_pre >= 15) if preempt_mode == "s2_15d" else ((hd_pre >= 15) or (hd_pre >= 5 and pk_prev < 0.05 and cur_prev <= 0.02))
            m_old = pos["m"]
            if do_check and bool(env.ht[t, m_old]) and bool(env.sell_d[t, m_old]) and np.isfinite(env.ao[t, m_old]) and env.ao[t, m_old] > 0:
                picks = {}
                for st in ("S1", "S3"):
                    if st in allow_strats:
                        pk = try_pick(t, st)
                        if pk is not None and int(pk[0]["m"]) != m_old:
                            picks[st] = pk
                if picks:
                    win_st = pick_winner(picks)
                    ex_px = float(env.ao[t, m_old])
                    proc = pos["sh"] * ex_px * (1.0 - c_sell)
                    rec_trade(pos, t, ex_px, proc, f"PREEMPT_TO_{win_st}")
                    pos = open_pos(t, win_st, picks[win_st], proc)
                    just_preempted = True

        min_cd = 0 if reenter_same_day else 1
        if t < T - 1 and (not just_preempted) and pos is None and (t - last_exit >= min_cd):
            picks = {}
            for st in allow_strats:
                pk = try_pick(t, st)
                if pk is not None:
                    picks[st] = pk
            if picks:
                win_st = pick_winner(picks)
                pos = open_pos(t, win_st, picks[win_st], cash)
                cash = 0.0

        if pos is not None:
            held_vec[t] = 1.0
            m = pos["m"]
            ht_t = bool(env.ht[t, m])
            cur_ac = float(env.ac_ff[t, m]) if (ht_t and np.isfinite(env.ac_ff[t, m]) and env.ac_ff[t, m] > 0) else pos["last_ac"]
            cur_ah = float(env.ah[t, m]) if (ht_t and np.isfinite(env.ah[t, m]) and env.ah[t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_c"] = max(pos["peak_c"], cur_ac)
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            if pos["just_entered"]:
                pos["peak_h"] = max(pos["peak_h"], cur_ac / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if np.isfinite(env.ma20[t, m]) and cur_ac >= float(env.ma20[t, m]):
                pos["recl"] = True

            if not pos["pending"]:
                st_cur = pos["strat"]
                cur_ret = cur_ac / pos["px_in"] - 1.0
                peak_gc = pos["peak_c"] / pos["px_in"] - 1.0
                trig, rsn = False, ""

                if st_cur == "S1":
                    hd = t - pos["ent_t"]
                    if env.s1_gov[t, m]:
                        trig, rsn = True, "NOFIN_GOV_EXIT"
                    elif hd >= 3 and peak_gc >= 0.20 and env.s1_climax[t, m]:
                        trig, rsn = True, "EXIT_CLIMAX_CIRCUIT"
                    elif t + 1 >= pos["s1_limit_t"]:
                        trig, rsn = True, f"EXIT_PRY_{s1_max_hold}D_WIN"

                elif st_cur == "S2":
                    held = t - pos["ent_t"] + 1
                    if bool(env.gov[t, m]):
                        trig, rsn = True, "EXIT_GOV_VETO"
                    elif s2_exit_mode == "tech_cap":
                        if peak_gc >= 0.17 and cur_ret <= 0.005:
                            trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
                        elif peak_gc >= 0.30:
                            rl_v, xq_v = float(env.ret_lag[t, m]), float(env.xq_5v60[t, m])
                            r20_v, ar_v, up1_v, r1_v = float(env.r20[t, m]), float(env.amtr20[t, m]), float(env.upsh1[t, m]), float(env.r1[t, m])
                            if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0):
                                trig, rsn = True, "EXIT_CLIMAX_CROWD"
                        if not trig:
                            m20_v, m20s_v = float(env.ma20[t, m]), float(env.ma20_sl5[t, m])
                            if held >= 5 and pos["recl"] and np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                                trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                            elif (not pos["recl"]) and held >= 15 and np.isfinite(m20_v) and cur_ac < m20_v:
                                trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
                            elif held >= s2_max_hold:
                                trig, rsn = True, f"EXIT_MAX_{s2_max_hold}D"
                    else:
                        crash_thr = -0.10 if s2_exit_mode == "time_crash10" else (-0.12 if s2_exit_mode == "time_crash12" else -9.0)
                        if cur_ret <= crash_thr:
                            trig, rsn = True, f"EXIT_CRASH_{int(abs(crash_thr) * 100)}"
                        elif held >= s2_max_hold:
                            trig, rsn = True, f"EXIT_MAX_{s2_max_hold}D"

                elif st_cur == "S3":
                    if not pos["just_entered"]:
                        if bool(env.gov[t, m]):
                            trig, rsn = True, "NOFIN_GOV_EXIT"
                        elif ht_t:
                            hd = t - pos["ent_t"]
                            held_s3 = hd + 1
                            m_v, sl_v = float(env.ma20[t, m]), float(env.ma20_sl5[t, m])
                            if not bool(env.g1b[t]):
                                trig, rsn = True, "BEAR_GATE_OFF"
                            elif s3_exit_mode == "time_g1b":
                                if held_s3 >= s3_max_hold:
                                    trig, rsn = True, f"MAX_HOLD_{s3_max_hold}"
                            elif s3_exit_mode == "time_g1b_sl12":
                                if cur_ret <= -0.12:
                                    trig, rsn = True, "CRASH_SL12"
                                elif held_s3 >= s3_max_hold:
                                    trig, rsn = True, f"MAX_HOLD_{s3_max_hold}"
                            else:
                                be_min = 10 if s3_exit_mode == "relax10_nobe" else 1
                                ma_min = 10 if s3_exit_mode in ("relax10", "relax10_nobe") else 5
                                if hd >= be_min and pos["peak_h"] >= 0.15 and cur_ret <= 0.0:
                                    trig, rsn = True, "BREAKEVEN_GUARD"
                                elif hd >= ma_min and np.isfinite(m_v) and np.isfinite(sl_v) and cur_ac < m_v and sl_v < 0.0:
                                    trig, rsn = True, "MA20_SLOPE_NEG"
                                elif peak_gc >= 0.40 and hd >= 5:
                                    rl_v = float(env.ret_lag[t, m]) if np.isfinite(env.ret_lag[t, m]) else 0.0
                                    xq_v = float(env.s3_xq_surge[t, m]) if np.isfinite(env.s3_xq_surge[t, m]) else 0.0
                                    x5_v = float(env.s3_xq_cnt5[t, m]) if np.isfinite(env.s3_xq_cnt5[t, m]) else 0.0
                                    am_v = float(env.amtr20[t, m]) if np.isfinite(env.amtr20[t, m]) else 0.0
                                    up_v = float(env.upsh1[t, m]) if np.isfinite(env.upsh1[t, m]) else 0.0
                                    r1_v = float(env.r1[t, m]) if np.isfinite(env.r1[t, m]) else 0.0
                                    if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                                        trig, rsn = True, "CLIMAX_CIRCUIT"
                                if not trig:
                                    lim = (hd >= 150) if s3_max_hold == 150 else (held_s3 >= s3_max_hold)
                                    if lim:
                                        trig, rsn = True, f"MAX_HOLD_{s3_max_hold}"
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
            pos["just_entered"] = False
        else:
            end_eq = cash
        pret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        rec_trade(pos, T - 1, ex_px, proc, "HOLDING_OPEN_EOD")

    return {
        "trades": pd.DataFrame(trades),
        "daily_ret": pret,
        "held_frac": held_vec,
        "util_pct": round(float(held_vec[1:].sum()) / max(T - 1, 1) * 100.0, 1),
    }


def sim_dual_slot_flex(
    env: ms.SlimSimEnv,
    sig_dicts: dict[str, dict[int, list[dict]]],
    thr_map: dict[str, int],
    slot1_arbiter: str = "A3b",
    s1_max_hold: int = 20,
    s2_max_hold: int = 60,
    s2_delay: int = 0,
    s2_exit_mode: str = "tech_cap",
    s3_max_hold: int = 150,
    s3_exit_mode: str = "orig",
) -> dict:
    """Dual-Slot 50/50 simulator: Slot 1 = S1 + S2, Slot 2 = S3."""
    r1 = sim_portfolio_flex(
        env, sig_dicts, thr_map, allow_strats=("S1", "S2"),
        arbiter_mode=slot1_arbiter, priority=("S1", "S2"),
        s1_max_hold=s1_max_hold, s2_max_hold=s2_max_hold, s2_delay=s2_delay, s2_exit_mode=s2_exit_mode,
    )
    r2 = sim_portfolio_flex(
        env, sig_dicts, thr_map, allow_strats=("S3",),
        arbiter_mode="priority", priority=("S3",),
        s3_max_hold=s3_max_hold, s3_exit_mode=s3_exit_mode,
    )
    t1 = r1["trades"].copy()
    if not t1.empty:
        t1["slot"] = "SLOT1_S1_S2"
    t2 = r2["trades"].copy()
    if not t2.empty:
        t2["slot"] = "SLOT2_S3"
    comb = pd.concat([t1, t2], ignore_index=True)
    if not comb.empty:
        comb = comb.sort_values(["entry_date", "orig_strat"]).reset_index(drop=True)

    keep_rows, seen = [], {}
    for idx, r in comb.iterrows():
        tk, ed, xd = str(r["ticker"]), str(r["entry_date"]), str(r["exit_date"])
        if any(not (xd <= s_ed or ed >= s_xd) for s_ed, s_xd in seen.get(tk, [])):
            continue
        keep_rows.append(idx)
        seen.setdefault(tk, []).append((ed, xd))
    uniq = comb.loc[keep_rows].reset_index(drop=True) if keep_rows else comb.iloc[0:0].copy()

    nav1 = np.cumprod(1.0 + r1["daily_ret"])
    nav2 = np.cumprod(1.0 + r2["daily_ret"])
    nr_nav = 0.5 * (nav1 + nav2)
    nr_ret = np.zeros_like(nr_nav)
    nr_ret[1:] = nr_nav[1:] / nr_nav[:-1] - 1.0

    return {
        "trades": uniq,
        "comb": comb,
        "daily_ret": 0.5 * (r1["daily_ret"] + r2["daily_ret"]),
        "daily_ret_norebal": nr_ret,
        "held_frac": 0.5 * (r1["held_frac"] + r2["held_frac"]),
        "util_pct": round(0.5 * (r1["util_pct"] + r2["util_pct"]), 1),
        "slot1_util_pct": r1["util_pct"],
        "slot2_util_pct": r2["util_pct"],
        "n_same_ticker_overlap": int(len(comb) - len(uniq)),
    }
