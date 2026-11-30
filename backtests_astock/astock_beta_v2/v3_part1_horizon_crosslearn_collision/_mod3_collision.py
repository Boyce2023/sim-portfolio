#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 3 Worker: Collision & Overlap Arbiter (Group A Same-Day Priority, Group B Mid-Trade Preemption & Dual-Slot,
Group C Cross-Learned V2.2 Combo) strictly locked on 2021-2024 -> zero-peek 2025-2026 blind.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common_v3p1 as cm  # noqa: E402

GRAND_DIR = cm.V2_ROOT / "grand_portfolio_v2"
COMMON_DIR = cm.SIM / "backtests_astock/astock_beta_v1/common"
for _p in (str(GRAND_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grand_signals as gs  # noqa: E402
import run_grand_portfolio_v2 as gp  # noqa: E402


def _load_sw2_inst_lead3(dates: np.ndarray, sw2_names: list[str], cutoff: str) -> np.ndarray:
    d2i = {str(d): i for i, d in enumerate(dates)}
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}
    mat = np.full((len(dates), len(sw2_names)), np.nan, dtype=np.float32)
    ih = pd.read_parquet(
        cm.HEAT_PARQ,
        columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"],
    )
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= str(dates[0])) & (ih["d"] <= cutoff)]
    for r in ih.itertuples(index=False):
        ti = d2i.get(str(r.d), -1)
        ki = s2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
            mat[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
    return mat


def _sim_collision(
    env: gp.SharedSimEnv,
    k2_inst3: np.ndarray,
    s1_sigs: dict,
    s2_sigs: dict,
    s3_sigs: dict,
    priority: tuple[str, ...] = ("S1", "S3", "S2"),
    allow_strats: tuple[str, ...] = ("S1", "S2", "S3"),
    same_day_mode: str = "priority",
    preempt_rule: str = "none",
    s2_max_h: int = 60,
    s2_use_be: bool = True,
    s2_dyn_split30: bool = False,
    s1_upgrade_s3: bool = False,
) -> dict:
    """Strictly causal 100% single-slot simulator supporting A1-A5 priority & B0-B3 preemption rules."""
    dates, T = env.dates, env.T
    c_buy, c_sell = gp.cost_pair(30)
    cash = 1.0
    pos = None
    last_exit = -99
    last_s1_sig = -999
    days_held = 0
    trades = []

    sigs_by_st = {"S1": s1_sigs, "S2": s2_sigs, "S3": s3_sigs}
    thr_map = {"S1": 133.0, "S2": 95.0, "S3": 100.0}
    span_map = {"S1": 40.0, "S2": 35.0, "S3": 50.0}

    def try_pick(ts: int, t: int, strat: str):
        if strat not in allow_strats:
            return None
        if strat == "S1" and (ts - last_s1_sig < 8):
            return None
        cands = sigs_by_st[strat].get(ts)
        if not cands:
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            j = int(c["j"])
            if not (bool(env.ht[t, j]) and bool(env.buy_d[t, j]) and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0):
                continue
            px_e = float(env.ao[t, j])
            ref_px = float(env.ac_ff[ts, j]) if strat in ("S1", "S3") else float(env.pac[t, j])
            if not (np.isfinite(ref_px) and ref_px > 0):
                continue
            gap = px_e / ref_px - 1.0
            r20v = float(c["r20"])
            if gap > 0.08 or (r20v > 0.0 and gap > 0.05):
                continue
            return c, px_e, gap, rk_i
        return None

    def choose_entry(ts: int, t: int):
        if same_day_mode == "priority":
            for st in priority:
                pk = try_pick(ts, t, st)
                if pk is not None:
                    return (st, *pk)
            return None

        picks = {st: try_pick(ts, t, st) for st in allow_strats}
        avail = [(st, pk) for st, pk in picks.items() if pk is not None]
        if not avail:
            return None

        if same_day_mode in ("score_diff_s1_first", "score_rel_s1_first") and ("S1" in dict(avail)):
            pk1 = dict(avail)["S1"]
            return ("S1", *pk1)

        if same_day_mode in ("score_diff_s1_first", "score_diff_all_raw"):
            # tie-break by priority order if exact tie
            pri_rk = {st: -i for i, st in enumerate(priority)}
            best = max(avail, key=lambda x: (float(x[1][0]["score"]) - thr_map[x[0]], pri_rk.get(x[0], -9)))
            return (best[0], *best[1])

        if same_day_mode in ("score_rel_s1_first", "score_rel_all"):
            pri_rk = {st: -i for i, st in enumerate(priority)}
            best = max(avail, key=lambda x: ((float(x[1][0]["score"]) - thr_map[x[0]]) / span_map[x[0]], pri_rk.get(x[0], -9)))
            return (best[0], *best[1])

        if same_day_mode == "inst_lead3_highest":
            pri_rk = {st: -i for i, st in enumerate(priority)}
            def _inst_key(item):
                st, pk = item
                j = int(pk[0]["j"])
                k2 = int(env.sw2[ts, j])
                iv = float(k2_inst3[ts, k2]) if (0 <= k2 < len(env.sw2_names)) else np.nan
                return (float(iv) if np.isfinite(iv) else -999.0, pri_rk.get(st, -9))
            best = max(avail, key=_inst_key)
            return (best[0], *best[1])

        raise ValueError(same_day_mode)

    def _should_preempt(pos_cur: dict, ts: int, t: int) -> str | None:
        if preempt_rule == "none":
            return None
        st_cur = pos_cur["orig_strat"]
        hd_m = t - pos_cur["ent_t"]
        cur_ret_m = pos_cur["last_ac"] / pos_cur["px_in"] - 1.0
        pk_m = pos_cur["peak_h"]

        if preempt_rule == "B1a_weak_hd10_lt5":
            # Weak if held >= 10d and ret < 5% (includes below cost); yield only to higher priority
            if not (hd_m >= 10 and cur_ret_m < 0.05):
                return None
            cands_hi = ("S1",) if st_cur == "S3" else (("S1", "S3") if st_cur == "S2" else ())
        elif preempt_rule == "B1b_weak_sub0_hd5_or_hd10_lt5":
            if not ((hd_m >= 10 and cur_ret_m < 0.05) or (hd_m >= 5 and cur_ret_m < 0.0)):
                return None
            cands_hi = ("S1",) if st_cur == "S3" else (("S1", "S3") if st_cur == "S2" else ())
        elif preempt_rule == "B1c_weak_yield_any":
            if not (hd_m >= 10 and cur_ret_m < 0.05):
                return None
            cands_hi = tuple(st for st in priority if st != st_cur)
        elif preempt_rule == "B2a_decay_hd15":
            if st_cur not in ("S1", "S2") or hd_m < 15:
                return None
            cands_hi = ("S1", "S3")
        elif preempt_rule == "B2b_decay_hd20":
            if st_cur != "S2" or hd_m < 20:
                return None
            cands_hi = ("S1", "S3")
        elif preempt_rule == "B3a_s3_to_s1_always_s2_cond":
            if st_cur == "S3":
                cands_hi = ("S1",)
            elif st_cur == "S2" and (hd_m >= 15 or (hd_m >= 10 and cur_ret_m < 0.05)):
                cands_hi = ("S1", "S3")
            else:
                return None
        elif preempt_rule == "B3b_s3_to_s1_weak_s2_cond":
            if st_cur == "S3" and ((hd_m >= 10 and cur_ret_m < 0.05) or pk_m < 0.15):
                cands_hi = ("S1",)
            elif st_cur == "S2" and (hd_m >= 15 or (hd_m >= 10 and cur_ret_m < 0.05)):
                cands_hi = ("S1", "S3")
            else:
                return None
        else:
            raise ValueError(preempt_rule)

        for st_new in cands_hi:
            pk = try_pick(ts, t, st_new)
            if pk is not None and int(pk[0]["j"]) != pos_cur["j"]:
                return st_new
        return None

    def _rec(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        trades.append({
            "orig_strat": p["orig_strat"],
            "ticker": str(env.tickers[p["j"]]),
            "j": int(p["j"]),
            "signal_date": str(dates[p["sig_t"]]),
            "entry_date": str(dates[p["ent_t"]]),
            "exit_date": str(dates[ex_t]),
            "hold_days": int(ex_t - p["ent_t"]),
            "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px),
            "ret_pct": round((proc / p["cb"] - 1.0) * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "exit_reason": rsn,
            "score": int(p["sc"]),
        })

    for t in range(1, T):
        sold_for_preempt = False

        if pos is not None and pos["pending"]:
            j = pos["j"]
            if pos["strat"] == "S1":
                sell_ok = bool(env.sell_d[t, j]) and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0
            else:
                sell_ok = bool(env.ht[t, j]) and bool(env.sell_d[t, j]) and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0
            if sell_ok:
                ex_px = float(env.ao[t, j])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, pos["reason"])
                cash = proc; pos = None; last_exit = t

        if pos is not None and (not pos["pending"]) and preempt_rule != "none":
            ts = t - 1
            st_target = _should_preempt(pos, ts, t)
            if st_target is not None:
                j_old = pos["j"]
                sell_ok = bool(env.ht[t, j_old]) and bool(env.sell_d[t, j_old]) and np.isfinite(env.ao[t, j_old]) and env.ao[t, j_old] > 0
                if sell_ok:
                    ex_px = float(env.ao[t, j_old])
                    proc = pos["sh"] * ex_px * (1.0 - c_sell)
                    _rec(pos, t, ex_px, proc, f"PREEMPT_BY_{st_target}")
                    cash = proc; pos = None; last_exit = t
                    sold_for_preempt = True
                    # Enter target immediately at same day t open
                    pk_t = try_pick(ts, t, st_target)
                    if pk_t is not None and t < T - 1:
                        c, px_e, _, _ = pk_t
                        j = int(c["j"])
                        cb = cash; sh = (cb / (1.0 + c_buy)) / px_e; cash = 0.0
                        if st_target == "S1":
                            last_s1_sig = ts
                        ent_b = bool(np.isfinite(env.ma20[ts, j]) and env.ac_ff[ts, j] < env.ma20[ts, j])
                        j_last = int(env.last_idx[j]) if env.last_idx[j] >= 0 else (T - 1)
                        pos = {
                            "strat": st_target, "orig_strat": st_target, "upgraded": False,
                            "j": j, "sig_t": ts, "ent_t": t, "px_in": px_e, "cb": cb, "sh": sh,
                            "last_ac": px_e, "peak_c": px_e, "peak_h": 0.0, "pending": False, "reason": "",
                            "recl": not ent_b, "sc": int(c["score"]),
                            "s1_limit_t": min(t + 20, j_last), "just_entered": True,
                        }

        if pos is None and ((t - last_exit >= 1) or sold_for_preempt) and t < T - 1:
            ts = t - 1
            chosen = choose_entry(ts, t)
            if chosen is not None:
                st_new, c, px_e, _, _ = chosen
                j = int(c["j"])
                cb = cash; sh = (cb / (1.0 + c_buy)) / px_e; cash = 0.0
                if st_new == "S1":
                    last_s1_sig = ts
                ent_b = bool(np.isfinite(env.ma20[ts, j]) and env.ac_ff[ts, j] < env.ma20[ts, j])
                j_last = int(env.last_idx[j]) if env.last_idx[j] >= 0 else (T - 1)
                pos = {
                    "strat": st_new, "orig_strat": st_new, "upgraded": False,
                    "j": j, "sig_t": ts, "ent_t": t, "px_in": px_e, "cb": cb, "sh": sh,
                    "last_ac": px_e, "peak_c": px_e, "peak_h": 0.0, "pending": False, "reason": "",
                    "recl": not ent_b, "sc": int(c["score"]),
                    "s1_limit_t": min(t + 20, j_last), "just_entered": True,
                }

        if pos is not None:
            days_held += 1
            j = pos["j"]
            cur_ac = float(env.ac_ff[t, j]) if (bool(env.ht[t, j]) and np.isfinite(env.ac_ff[t, j]) and env.ac_ff[t, j] > 0) else pos["last_ac"]
            cur_ah = float(env.ah[t, j]) if (bool(env.ht[t, j]) and np.isfinite(env.ah[t, j]) and env.ah[t, j] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_c"] = max(pos["peak_c"], cur_ac)
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            if pos["just_entered"]:
                pos["peak_h"] = max(pos["peak_h"], cur_ac / pos["px_in"] - 1.0)
            if np.isfinite(env.ma20[t, j]) and cur_ac >= float(env.ma20[t, j]):
                pos["recl"] = True

            if not pos["pending"]:
                st_cur = pos["strat"]
                cur_ret = cur_ac / pos["px_in"] - 1.0
                peak_gc = pos["peak_c"] / pos["px_in"] - 1.0
                trig, rsn = False, ""

                if st_cur == "S1":
                    hd = t - pos["ent_t"]
                    if s1_upgrade_s3 and (not pos["upgraded"]) and (14 <= hd <= 19):
                        m20v, sl5v = float(env.ma20[t, j]), float(env.ma20_sl5[t, j])
                        if pos["peak_h"] >= 0.25 and np.isfinite(m20v) and cur_ac >= m20v and np.isfinite(sl5v) and sl5v > 0:
                            pos["strat"] = "S3_EXT"
                            pos["upgraded"] = True
                            st_cur = "S3_EXT"
                    if st_cur == "S1":
                        col1 = env.s1_tk_to_col.get(str(env.tickers[j]), -1)
                        gov_s1 = bool(env.s1_gov_mat[t, col1]) if col1 >= 0 else bool(env.gov[t, j])
                        clim_s1 = bool(env.s1_climax_cond[t, col1]) if col1 >= 0 else False
                        if gov_s1:
                            trig, rsn = True, "NOFIN_GOV_EXIT"
                        elif hd >= 3 and peak_gc >= 0.20 and clim_s1:
                            trig, rsn = True, "EXIT_CLIMAX_CIRCUIT"
                        elif t + 1 >= pos["s1_limit_t"]:
                            trig, rsn = True, "EXIT_PRY_20D_WIN"

                if st_cur == "S3_EXT":
                    hd = t - pos["ent_t"]
                    m_v, sl_v = float(env.ma20[t, j]), float(env.ma20_sl5[t, j])
                    if bool(env.gov[t, j]):
                        trig, rsn = True, "NOFIN_GOV_EXIT"
                    elif hd >= 1 and pos["peak_h"] >= 0.15 and cur_ret <= 0.0:
                        trig, rsn = True, "BREAKEVEN_GUARD_S3"
                    elif np.isfinite(m_v) and np.isfinite(sl_v) and cur_ac < m_v and sl_v < 0.0:
                        trig, rsn = True, "MA20_SLOPE_NEG_S3"
                    elif hd >= 60:
                        trig, rsn = True, "EXIT_S3_MAX_60D"

                elif st_cur == "S2":
                    held = t - pos["ent_t"] + 1
                    if bool(env.gov[t, j]):
                        trig, rsn = True, "EXIT_GOV_VETO"
                    elif s2_use_be and peak_gc >= 0.17 and cur_ret <= 0.005:
                        trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
                    elif peak_gc >= 0.30:
                        rl_v, xq_v = float(env.ret_lag[t, j]), float(env.xq_5v60[t, j])
                        r20_v, ar_v, up1_v, r1_v = float(env.r20[t, j]), float(env.amtr20[t, j]), float(env.upsh1[t, j]), float(env.r1[t, j])
                        if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0):
                            trig, rsn = True, "EXIT_CLIMAX_CROWD"
                    if not trig:
                        m20_v, m20s_v = float(env.ma20[t, j]), float(env.ma20_sl5[t, j])
                        if held >= 5 and pos["recl"] and np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                            trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                        elif (not pos["recl"]) and held >= 15 and np.isfinite(m20_v) and cur_ac < m20_v:
                            trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
                        elif s2_dyn_split30 and held == 30 and pos["peak_h"] < 0.40:
                            trig, rsn = True, "EXIT_DYN30_SPLIT_LT40"
                        elif held >= s2_max_h:
                            trig, rsn = True, f"EXIT_MAX_{s2_max_h}D"

                elif st_cur == "S3":
                    if not pos["just_entered"]:
                        hd = t - pos["ent_t"]
                        m_v, sl_v = float(env.ma20[t, j]), float(env.ma20_sl5[t, j])
                        if bool(env.gov[t, j]):
                            trig, rsn = True, "NOFIN_GOV_EXIT"
                        elif not bool(env.g1b[t]):
                            trig, rsn = True, "BEAR_GATE_OFF"
                        elif hd >= 1 and pos["peak_h"] >= 0.15 and cur_ret <= 0.0:
                            trig, rsn = True, "BREAKEVEN_GUARD"
                        elif hd >= 5 and np.isfinite(m_v) and np.isfinite(sl_v) and cur_ac < m_v and sl_v < 0.0:
                            trig, rsn = True, "MA20_SLOPE_NEG"
                        elif peak_gc >= 0.40 and hd >= 5:
                            rl_v = float(env.ret_lag[t, j]) if np.isfinite(env.ret_lag[t, j]) else 0.0
                            xq_v = float(env.s3_xq_surge[t, j]) if np.isfinite(env.s3_xq_surge[t, j]) else 0.0
                            x5_v = float(env.s3_xq_cnt5[t, j]) if np.isfinite(env.s3_xq_cnt5[t, j]) else 0.0
                            am_v = float(env.amtr20[t, j]) if np.isfinite(env.amtr20[t, j]) else 0.0
                            up_v = float(env.upsh1[t, j]) if np.isfinite(env.upsh1[t, j]) else 0.0
                            r1_v = float(env.r1[t, j]) if np.isfinite(env.r1[t, j]) else 0.0
                            if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                                trig, rsn = True, "CLIMAX_CIRCUIT"
                        elif hd >= 150:
                            trig, rsn = True, "MAX_HOLD_150"

                if trig:
                    pos["pending"] = True; pos["reason"] = rsn
            pos["just_entered"] = False

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _rec(pos, T - 1, ex_px, proc, "HOLDING_OPEN_EOD")

    tr_df = cm.attach_mfe_from_cache(pd.DataFrame(trades))
    return {"trades": tr_df, "util_pct": round(days_held / max(T - 1, 1) * 100.0, 1)}


def _dual_slot_eval(
    env: gp.SharedSimEnv,
    k2_inst3: np.ndarray,
    s1_sigs: dict,
    s2_sigs: dict,
    s3_sigs: dict,
    s2_use_be: bool = True,
    s2_dyn_split30: bool = False,
    s1_upgrade_s3: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run 50% Slot1 (S1>S2) + 50% Slot2 (S3) and produce raw combined + deduplicated unique trade sets."""
    r_slot1 = _sim_collision(
        env, k2_inst3, s1_sigs, s2_sigs, s3_sigs,
        priority=("S1", "S2"), allow_strats=("S1", "S2"),
        s2_use_be=s2_use_be, s2_dyn_split30=s2_dyn_split30, s1_upgrade_s3=s1_upgrade_s3,
    )
    r_slot2 = _sim_collision(
        env, k2_inst3, s1_sigs, s2_sigs, s3_sigs,
        priority=("S3",), allow_strats=("S3",),
    )
    t1 = r_slot1["trades"].copy(); t1["slot"] = "SLOT1_S1_S2"
    t2 = r_slot2["trades"].copy(); t2["slot"] = "SLOT2_S3"
    comb = pd.concat([t1, t2], ignore_index=True).sort_values(["entry_date", "orig_strat"]).reset_index(drop=True)

    # Deduplicate overlapping identical ticker positions between Slot 1 and Slot 2 (same ticker overlapping in time)
    keep_rows = []
    seen_intervals: dict[str, list[tuple[str, str]]] = {}
    n_overlap_same = 0
    for idx, r in comb.iterrows():
        tk = str(r["ticker"])
        ed, xd = str(r["entry_date"]), str(r["exit_date"])
        overlapped = False
        for s_ed, s_xd in seen_intervals.get(tk, []):
            if not (xd <= s_ed or ed >= s_xd):
                overlapped = True
                break
        if overlapped:
            n_overlap_same += 1
        else:
            keep_rows.append(idx)
            seen_intervals.setdefault(tk, []).append((ed, xd))

    uniq = comb.loc[keep_rows].reset_index(drop=True)
    meta = {
        "slot1_util_pct": r_slot1["util_pct"],
        "slot2_util_pct": r_slot2["util_pct"],
        "n_raw": int(len(comb)),
        "n_unique": int(len(uniq)),
        "n_same_ticker_overlap": int(n_overlap_same),
    }
    return comb, uniq, meta


def _row_from_sim(group: str, vid: str, desc: str, is_b: bool, tr_df: pd.DataFrame, dates: np.ndarray, extra_meta: dict | None = None) -> dict:
    meta = {
        "group": group, "variant_id": vid, "description": desc, "is_v21_baseline": is_b,
        "n_s1_all": int((tr_df["orig_strat"] == "S1").sum()) if len(tr_df) else 0,
        "n_s2_all": int((tr_df["orig_strat"] == "S2").sum()) if len(tr_df) else 0,
        "n_s3_all": int((tr_df["orig_strat"] == "S3").sum()) if len(tr_df) else 0,
        "n_preempted_all": int(tr_df["exit_reason"].astype(str).str.startswith("PREEMPT_").sum()) if len(tr_df) else 0,
    }
    if extra_meta:
        meta.update(extra_meta)
    return cm.make_comparison_row(meta, tr_df, dates)


def run_mod3(out_json: Path, best_info_json: Path | None = None) -> None:
    t0 = time.time()
    env = gp.SharedSimEnv(gs.CACHE_NF_FULL, cm.SHOOTOUT_SIGS, cm.CUTOFF_DATE)
    dates = env.dates.copy()
    k2_inst3 = _load_sw2_inst_lead3(dates, env.sw2_names, cm.CUTOFF_DATE)

    # Parity check on M1 (A1_S1_S3_S2 + B0_NO_PREEMPT)
    r_m1 = _sim_collision(env, k2_inst3, env.s1_sigs, env.s2_sigs, env.s3_sigs)
    st_m1 = cm.north_star_metrics(r_m1["trades"], dates, cm.TUNE_START, cm.TUNE_END)
    assert st_m1["n_trades"] == 31 and st_m1["mfe60_ge40_pct"] == 41.94, f"Mod3 M1 parity fail: {st_m1}"

    rows = []

    # Group A: Same-day flat collision resolution
    a_specs = [
        ("A1_S1_S3_S2", "A1(锁定M1): 政策 > 主升浪 > 轮动", True, dict(priority=("S1", "S3", "S2"), same_day_mode="priority")),
        ("A2_S1_S2_S3", "A2(M2): 政策 > 轮动 > 主升浪", False, dict(priority=("S1", "S2", "S3"), same_day_mode="priority")),
        ("A3a_SCORE_DIFF_S1_FIRST", "A3a: 政策优先, 轮动vs主升浪按(score-thr)裸分差动态优选", False, dict(priority=("S1", "S3", "S2"), same_day_mode="score_diff_s1_first")),
        ("A3b_SCORE_DIFF_ALL_RAW", "A3b: 三策略同台按(score-thr)裸分差动态优选", False, dict(priority=("S1", "S3", "S2"), same_day_mode="score_diff_all_raw")),
        ("A3c_SCORE_DIFF_ALL_REL", "A3c: 三策略同台按(score-thr)/span相对分差动态优选", False, dict(priority=("S1", "S3", "S2"), same_day_mode="score_rel_all")),
        ("A4_INST_LEAD3_HIGHEST", "A4: 同天空仓撞车选SW2三层机构先导t1更高者", False, dict(priority=("S1", "S3", "S2"), same_day_mode="inst_lead3_highest")),
        ("A5a_S1_S2CAP20_S3", "A5a: 政策 > 轮动(前20d爆发封顶) > 主升浪", False, dict(priority=("S1", "S2", "S3"), same_day_mode="priority", s2_max_h=20)),
        ("A5b_S1_S2SPLIT30_S3", "A5b: 政策 > 轮动(30日<40%分流) > 主升浪", False, dict(priority=("S1", "S2", "S3"), same_day_mode="priority", s2_dyn_split30=True)),
        ("A5c_S1_S3_S2CAP20", "A5c: 政策 > 主升浪 > 轮动(前20d爆发封顶)", False, dict(priority=("S1", "S3", "S2"), same_day_mode="priority", s2_max_h=20)),
    ]
    a_rows = []
    for vid, desc, is_b, kw in a_specs:
        res = r_m1 if is_b else _sim_collision(env, k2_inst3, env.s1_sigs, env.s2_sigs, env.s3_sigs, **kw)
        row = _row_from_sim("A_SAME_DAY_COLLISION", vid, desc, is_b, res["trades"], dates, {"util_pct": res["util_pct"]})
        rows.append(row)
        a_rows.append((row, kw))

    # Group B: Mid-trade preemption & Dual-slot control
    b_specs = [
        ("B0_NO_PREEMPT", "B0(原M1): 持仓绝不中途让步", True, dict(preempt_rule="none")),
        ("B1a_WEAK_HD10_LT5", "B1a: 弱势让步(满10日涨幅<+5%或低于成本->让高优先级)", False, dict(preempt_rule="B1a_weak_hd10_lt5")),
        ("B1b_WEAK_NEG_HD5_OR_HD10_LT5", "B1b: 弱势让步(满5日亏或满10日<+5%->让高优先级)", False, dict(preempt_rule="B1b_weak_sub0_hd5_or_hd10_lt5")),
        ("B1c_WEAK_YIELD_ANY", "B1c: 弱势全让步(满10日<+5%让给任意新信号)", False, dict(preempt_rule="B1c_weak_yield_any")),
        ("B2a_DECAY_HD15", "B2a: 衰减期让步(政策/轮动满15日让步给新主升浪/政策)", False, dict(preempt_rule="B2a_decay_hd15")),
        ("B2b_DECAY_HD20", "B2b: 衰减期让步(轮动满20日让步给新主升浪/政策)", False, dict(preempt_rule="B2b_decay_hd20")),
        ("B3a_S3_TO_S1_ALWAYS_S2_COND", "B3a: S3无条件让S1, S2满15日或弱势让S1/S3", False, dict(preempt_rule="B3a_s3_to_s1_always_s2_cond")),
        ("B3b_S3_TO_S1_WEAK_S2_COND", "B3b: S3仅弱势让S1, S2满15日或弱势让S1/S3", False, dict(preempt_rule="B3b_s3_to_s1_weak_s2_cond")),
    ]
    b_rows = []
    for vid, desc, is_b, kw in b_specs:
        res = r_m1 if is_b else _sim_collision(env, k2_inst3, env.s1_sigs, env.s2_sigs, env.s3_sigs, **kw)
        row = _row_from_sim("B_MID_TRADE_YIELD", vid, desc, is_b, res["trades"], dates, {"util_pct": res["util_pct"]})
        rows.append(row)
        b_rows.append((row, kw))

    # B4 Dual-Slot (50% S1+S2 + 50% S3)
    comb_b4, uniq_b4, m_b4 = _dual_slot_eval(env, k2_inst3, env.s1_sigs, env.s2_sigs, env.s3_sigs)
    rows.append(_row_from_sim(
        "B_DUAL_SLOT", "B4_DUAL_SLOT_50_50_RAW",
        f"B4双槽分仓对照(50%政策+轮动 / 50%主升浪, 原始合计, 撞股{m_b4['n_same_ticker_overlap']}笔)",
        False, comb_b4, dates, {"util_pct": round(0.5 * (m_b4["slot1_util_pct"] + m_b4["slot2_util_pct"]), 1), "overlap_same_ticker": m_b4["n_same_ticker_overlap"]},
    ))
    rows.append(_row_from_sim(
        "B_DUAL_SLOT", "B4_DUAL_SLOT_50_50_UNIQUE",
        f"B4双槽分仓对照(50%政策+轮动 / 50%主升浪, 同股去重唯一笔数)",
        False, uniq_b4, dates, {"util_pct": round(0.5 * (m_b4["slot1_util_pct"] + m_b4["slot2_util_pct"]), 1), "overlap_same_ticker": m_b4["n_same_ticker_overlap"]},
    ))

    # Group C: Cross-learned V2.2 signals + collision resolution
    if best_info_json is not None and best_info_json.exists():
        b_info = json.loads(best_info_json.read_text(encoding="utf-8"))
        d2i_env = {str(d): i for i, d in enumerate(dates)}
        tk2j_env = {str(tk): j for j, tk in enumerate(env.tickers)}

        def _load_s(p_str: str | None, fallback: dict) -> dict:
            if p_str and Path(p_str).exists():
                raw_d = json.loads(Path(p_str).read_text(encoding="utf-8"))
                by_d = raw_d.get("sigs_by_date", {})
                out_d: dict[int, list[dict]] = {}
                for ds, clist in by_d.items():
                    ti = d2i_env.get(str(ds), -1)
                    if ti < 0:
                        continue
                    rows_c = []
                    for c in clist:
                        jn = tk2j_env.get(str(c["ticker"]), -1)
                        if jn >= 0:
                            nc = dict(c)
                            nc["j"] = int(jn)
                            rows_c.append(nc)
                    if rows_c:
                        out_d[ti] = rows_c
                return out_d
            return fallback

        s1_best = _load_s(b_info.get("s1_sig_path"), env.s1_sigs)
        s2_best = _load_s(b_info.get("s2_sig_path"), env.s2_sigs)
        s3_best = _load_s(b_info.get("s3_sig_path"), env.s3_sigs)
        s2_cfg = b_info.get("s2_cfg", {})
        s1_cfg = b_info.get("s1_cfg", {})
        s2_be = bool(s2_cfg.get("use_be", True))
        s2_sp = bool(s2_cfg.get("dyn_30d_split", False))
        s1_up = str(s1_cfg.get("upgrade_mode", "none")) != "none"

        best_a_row, best_a_kw = max(
            a_rows,
            key=lambda x: (
                x[0]["is_21_24_mfe60_ge40_pct"] or 0.0,
                x[0]["is_21_24_annual_dragons_60d40"] or 0.0,
                x[0]["is_21_24_mean_mfe60_pct"] or 0.0,
            ),
        )
        best_b_row, best_b_kw = max(
            b_rows,
            key=lambda x: (
                x[0]["is_21_24_mfe60_ge40_pct"] or 0.0,
                x[0]["is_21_24_annual_dragons_60d40"] or 0.0,
                x[0]["is_21_24_mean_mfe60_pct"] or 0.0,
            ),
        )
        r_c1 = _sim_collision(env, k2_inst3, s1_best, s2_best, s3_best, s2_use_be=s2_be, s2_dyn_split30=s2_sp, s1_upgrade_s3=s1_up)
        rows.append(_row_from_sim("C_CROSS_LEARNED", "C1_XLEARN_M1_B0", "交叉学习V2.2组合 + M1(S1>S3>S2, B0不抢跑)", False, r_c1["trades"], dates, {"util_pct": r_c1["util_pct"]}))

        comb_kw = {**best_a_kw, **best_b_kw}
        if best_a_row["variant_id"] != "A1_S1_S3_S2" or best_b_row["variant_id"] != "B0_NO_PREEMPT":
            r_c2 = _sim_collision(env, k2_inst3, s1_best, s2_best, s3_best, s2_use_be=s2_be, s2_dyn_split30=s2_sp, s1_upgrade_s3=s1_up, **comb_kw)
            rows.append(_row_from_sim(
                "C_CROSS_LEARNED", f"C2_XLEARN_{best_a_row['variant_id']}_{best_b_row['variant_id']}",
                f"交叉学习V2.2组合 + 21-24最优碰撞({best_a_row['variant_id']}+{best_b_row['variant_id']})",
                False, r_c2["trades"], dates, {"util_pct": r_c2["util_pct"]},
            ))

        comb_c3, uniq_c3, m_c3 = _dual_slot_eval(env, k2_inst3, s1_best, s2_best, s3_best, s2_use_be=s2_be, s2_dyn_split30=s2_sp, s1_upgrade_s3=s1_up)
        rows.append(_row_from_sim("C_CROSS_LEARNED", "C3_XLEARN_DUAL_SLOT_UNIQUE", f"交叉学习V2.2组合 + B4双槽去重(撞股{m_c3['n_same_ticker_overlap']}笔)", False, uniq_c3, dates, {"util_pct": round(0.5 * (m_c3["slot1_util_pct"] + m_c3["slot2_util_pct"]), 1)}))

    env.close()
    gc.collect()
    out_json.write_text(json.dumps({
        "rows": rows, "b4_dual_meta": m_b4,
        "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    info_p = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    run_mod3(Path(sys.argv[1]), info_p)
