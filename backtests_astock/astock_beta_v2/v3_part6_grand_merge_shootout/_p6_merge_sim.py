#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_p6_merge_sim.py
Ultra-lightweight (< 350 MB RSS) causal single-slot and dual-slot merge simulator
for AstockBeta V3 Part 6 Grand Merge Shootout.
Reads ONLY sim_bundle.npz + exported signal parquets.
Verifies standalone parity vs Part 1/4/5, runs 9 combos x 3 arbiters + Dual-Slot 50/50,
runs S2_ROT2 threshold sensitivity (T100/T101/T102), S1_V21 vs S1_V3 controls,
and logs every same-day collision & holding-period mutex event.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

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

import _p6_common as p6  # noqa: E402


def cost_pair(rt_bps: int = 30) -> tuple[float, float]:
    if rt_bps == 30:
        return 0.00125, 0.00175
    half = rt_bps / 20000.0
    return half - 0.00025, half + 0.00025


class SlimSimEnv:
    """Memory-lean read-only environment loaded strictly from sim_bundle.npz (< 80 MB)."""

    def __init__(self, bundle_dir: Path):
        self.bundle_dir = bundle_dir
        z = np.load(bundle_dir / "sim_bundle.npz", allow_pickle=False)
        self.dates = np.array(z["dates"], dtype="<U10")
        self.T = len(self.dates)
        self.tickers = np.array(z["tickers"], dtype=str)
        self.codes = np.array(z["codes"], dtype=str)
        self.M = len(self.tickers)
        self.last_idx = np.array(z["last_idx"], dtype=np.int32)

        self.ht = np.array(z["ht"], dtype=bool)
        self.buy_d = np.array(z["buy_d"], dtype=bool)
        self.sell_d = np.array(z["sell_d"], dtype=bool)
        self.gov = np.array(z["gov"], dtype=bool)
        self.ao = np.array(z["ao"], dtype=np.float32)
        self.ac_ff = np.array(z["ac_ff"], dtype=np.float32)
        self.ah = np.array(z["ah"], dtype=np.float32)
        self.pac = np.array(z["pac"], dtype=np.float32)
        self.amt_y = np.array(z["amt_y"], dtype=np.float32)
        self.a20 = np.array(z["a20"], dtype=np.float32)
        self.ma20 = np.array(z["ma20"], dtype=np.float32)
        self.ma20_sl5 = np.array(z["ma20_sl5"], dtype=np.float32)
        self.r1 = np.array(z["r1"], dtype=np.float32)
        self.r20 = np.array(z["r20"], dtype=np.float32)
        self.amtr20 = np.array(z["amtr20"], dtype=np.float32)
        self.upsh1 = np.array(z["upsh1"], dtype=np.float32)
        self.ret_lag = np.array(z["ret_lag"], dtype=np.float32)
        self.xq_5v60 = np.array(z["xq_5v60"], dtype=np.float32)

        self.s1_climax = np.array(z["s1_climax"], dtype=bool)
        self.s1_gov = np.array(z["s1_gov"], dtype=bool)
        self.g1b = np.array(z["g1b"], dtype=bool)
        self.s3_xq_surge = np.array(z["s3_xq_surge"], dtype=np.float32)
        self.s3_xq_cnt5 = np.array(z["s3_xq_cnt5"], dtype=np.float32)
        self.g1c = np.array(z["g1c"], dtype=bool)
        self.rebound_ok = np.array(z["rebound_ok"], dtype=bool)
        self.c3o = np.array(z["c3o"], dtype=np.float64)
        self.c3c = np.array(z["c3c"], dtype=np.float64)
        z.close()
        gc.collect()

    def load_sig_dict(self, fn: str, thr_override: int | None = None) -> tuple[dict[int, list[dict]], int]:
        df = pd.read_parquet(self.bundle_dir / fn)
        if df.empty:
            return {}, (thr_override or 0)
        eff_thr = int(thr_override) if thr_override is not None else int(df["thr"].iloc[0])
        df = df[df["score"] >= eff_thr].sort_values(["ts", "rank"]).reset_index(drop=True)
        out: dict[int, list[dict]] = {}
        for r in df.itertuples(index=False):
            c = {
                "m": int(r.m_idx),
                "ticker": str(r.ticker),
                "code": str(r.code),
                "name": str(r.name),
                "sw2": str(r.sw2),
                "score": int(r.score),
                "thr": eff_thr,
                "rank": int(r.rank),
                "r20": float(r.r20),
                "buyable_next": bool(r.buyable_next),
                "entry_px": float(r.entry_px) if pd.notna(r.entry_px) else np.nan,
                "gap_pct": float(r.gap_pct) if pd.notna(r.gap_pct) else np.nan,
                "mfe20": float(r.mfe20) if pd.notna(r.mfe20) else np.nan,
                "mfe30": float(r.mfe30) if pd.notna(r.mfe30) else np.nan,
                "mfe40": float(r.mfe40) if pd.notna(r.mfe40) else np.nan,
                "mfe60": float(r.mfe60) if pd.notna(r.mfe60) else np.nan,
                "vx60": float(r.vx60) if pd.notna(r.vx60) else np.nan,
            }
            out.setdefault(int(r.ts), []).append(c)
        return out, eff_thr


def _mfe_for_pos(env: SlimSimEnv, sig_t: int, ent_t: int, m: int, px_in: float) -> dict:
    pre_amt = float(env.a20[sig_t, m]) * 1e8
    res = {}
    for h in (20, 30, 40, 60):
        hi_t = min(env.T, ent_t + h)
        h_seg = np.where(env.ht[ent_t:hi_t, m] & np.isfinite(env.ah[ent_t:hi_t, m]) & (env.ah[ent_t:hi_t, m] > 0), env.ah[ent_t:hi_t, m], env.ac_ff[ent_t:hi_t, m])
        pk = (float(np.nanmax(h_seg)) / px_in - 1.0) * 100.0 if np.isfinite(h_seg).any() else np.nan
        res[f"mfe_h_{h}"] = round(pk, 2)
    hi60 = min(env.T, ent_t + 60)
    a_seg = env.amt_y[ent_t:hi60, m]
    vx = float(np.nanmax(a_seg)) / max(pre_amt, 1.0) if (np.isfinite(a_seg).any() and pre_amt > 0) else np.nan
    res["vol_x_60"] = round(vx, 2)
    return res


def simulate_portfolio(
    env: SlimSimEnv,
    sig_dicts: dict[str, dict[int, list[dict]]],
    thr_map: dict[str, int],
    allow_strats: tuple[str, ...] = ("S1", "S2", "S3"),
    arbiter_mode: str = "A3b",
    priority: tuple[str, ...] = ("S1", "S3", "S2"),
    s2_buy_first: bool = True,
    s3_strict_ht_exit: bool = True,
    record_collisions: bool = False,
) -> dict:
    """
    Strictly causal 100% single-slot simulator.
    arbiter_mode: 'A3b' (max(score - thr), tie S1>S3>S2), 'P_S1_S3_S2', 'P_S3_S2_S1', 'priority'
    """
    dates, T = env.dates, env.T
    c_buy, c_sell = cost_pair(30)
    cash = 1.0
    pos = None
    last_exit = -99
    last_s1_sig = -999
    days_held = 0
    pret = np.zeros(T, dtype=np.float64)
    trades: list[dict] = []
    collisions: list[dict] = []

    if arbiter_mode == "P_S1_S3_S2":
        eff_pri = ("S1", "S3", "S2")
        use_a3b = False
    elif arbiter_mode == "P_S3_S2_S1":
        eff_pri = ("S3", "S2", "S1")
        use_a3b = False
    elif arbiter_mode == "A3b":
        eff_pri = ("S1", "S3", "S2")
        use_a3b = True
    else:
        eff_pri = priority
        use_a3b = False

    def try_pick(ts: int, t: int, strat: str):
        if strat not in allow_strats:
            return None
        if strat == "S1" and (ts - last_s1_sig < 8):
            return None
        cands = sig_dicts[strat].get(ts)
        if not cands:
            return None
        if strat == "S2" and s2_buy_first:
            # Match Part 5 simulate_s2_fast: filter buyable_day & ao>0 first, then top 3, then gap check
            buy_cands = [c for c in cands if bool(env.ht[t, c["m"]] and env.buy_d[t, c["m"]] and np.isfinite(env.ao[t, c["m"]]) and env.ao[t, c["m"]] > 0)]
            for rk_i, c in enumerate(buy_cands[:3], 1):
                if c["buyable_next"]:
                    return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i
        return None

    def _rec(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        mfe_d = _mfe_for_pos(env, p["sig_t"], p["ent_t"], p["m"], p["px_in"])
        net_r = float(proc / p["cb"] - 1.0)
        trades.append({
            "orig_strat": p["orig_strat"],
            "ticker": str(env.tickers[p["m"]]),
            "code": str(env.codes[p["m"]]),
            "name": p["name"],
            "sw2": p["sw2"],
            "m_idx": int(p["m"]),
            "signal_date": str(dates[p["sig_t"]]),
            "entry_date": str(dates[p["ent_t"]]),
            "exit_date": str(dates[ex_t]),
            "hold_days": int(ex_t - p["ent_t"]),
            "score": int(p["sc"]),
            "thr": int(p["thr"]),
            "excess_score": int(p["sc"] - p["thr"]),
            "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]),
            "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px),
            "ret": net_r,
            "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "exit_reason": rsn,
            **mfe_d,
        })

    for t in range(1, T):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if pos["strat"] == "S1":
                sell_ok = bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0
            else:
                sell_ok = bool(env.ht[t, m]) and bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0
            if sell_ok:
                ex_px = float(env.ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, pos["reason"])
                cash = proc
                pos = None
                last_exit = t

        if t < T - 1:
            ts = t - 1
            if pos is None and (t - last_exit >= 1):
                picks = {}
                for st in allow_strats:
                    pk = try_pick(ts, t, st)
                    if pk is not None:
                        picks[st] = pk
                if picks:
                    if use_a3b:
                        pri_rk = {st: -i for i, st in enumerate(eff_pri)}
                        win_st = max(
                            picks.keys(),
                            key=lambda st: (picks[st][0]["score"] - thr_map[st], pri_rk.get(st, -9)),
                        )
                    else:
                        win_st = next(st for st in eff_pri if st in picks)

                    if record_collisions and len(picks) >= 2:
                        wc, _, _, _ = picks[win_st]
                        for lst in sorted(picks.keys()):
                            if lst == win_st:
                                continue
                            lc, _, _, _ = picks[lst]
                            collisions.append({
                                "collision_type": "SAME_DAY_FLAT",
                                "signal_date": str(dates[ts]),
                                "entry_date": str(dates[t]),
                                "period": "21_24" if str(dates[ts]) <= p6.TUNE_END else "25_26",
                                "winner_strat": win_st,
                                "winner_ticker": wc["ticker"],
                                "winner_name": wc["name"],
                                "winner_score": wc["score"],
                                "winner_thr": thr_map[win_st],
                                "winner_excess": wc["score"] - thr_map[win_st],
                                "winner_mfe60": wc["mfe60"],
                                "winner_vx60": wc["vx60"],
                                "winner_td2x": int(wc["mfe60"] >= 40.0 and wc["vx60"] >= 2.0),
                                "winner_flop20": int(wc["mfe20"] < 5.0),
                                "loser_strat": lst,
                                "loser_ticker": lc["ticker"],
                                "loser_name": lc["name"],
                                "loser_score": lc["score"],
                                "loser_thr": thr_map[lst],
                                "loser_excess": lc["score"] - thr_map[lst],
                                "loser_mfe60": lc["mfe60"],
                                "loser_vx60": lc["vx60"],
                                "loser_td2x": int(lc["mfe60"] >= 40.0 and lc["vx60"] >= 2.0),
                                "loser_flop20": int(lc["mfe20"] < 5.0),
                                "same_ticker": int(wc["ticker"] == lc["ticker"]),
                                "mfe60_diff": round(float(wc["mfe60"] - lc["mfe60"]), 2),
                            })

                    c, px_e, gap_v, rk_i = picks[win_st]
                    m = int(c["m"])
                    cb = cash
                    sh = (cb / (1.0 + c_buy)) / px_e
                    cash = 0.0
                    if win_st == "S1":
                        last_s1_sig = ts
                    ent_b = bool(np.isfinite(env.ma20[ts, m]) and env.ac_ff[ts, m] < env.ma20[ts, m])
                    j_last = int(env.last_idx[m]) if env.last_idx[m] >= 0 else (T - 1)
                    pos = {
                        "strat": win_st, "orig_strat": win_st, "m": m, "sig_t": ts, "ent_t": t,
                        "px_in": px_e, "cb": cb, "sh": sh, "last_ac": px_e, "peak_c": px_e,
                        "peak_h": 0.0, "pending": False, "reason": "", "recl": not ent_b,
                        "sc": int(c["score"]), "thr": int(thr_map[win_st]), "gap": gap_v, "rank": rk_i,
                        "name": c["name"], "sw2": c["sw2"], "s1_limit_t": min(t + 20, j_last),
                        "just_entered": True, "mfe60_sig": c["mfe60"], "vx60_sig": c["vx60"], "mfe20_sig": c["mfe20"],
                    }
            elif record_collisions and pos is not None:
                # Holding-period mutex: check cross-strategy signals that were blocked while holding pos
                for lst in allow_strats:
                    if lst == pos["orig_strat"]:
                        continue
                    pk = try_pick(ts, t, lst)
                    if pk is not None:
                        lc, _, _, _ = pk
                        collisions.append({
                            "collision_type": "HOLDING_MUTEX",
                            "signal_date": str(dates[ts]),
                            "entry_date": str(dates[t]),
                            "period": "21_24" if str(dates[ts]) <= p6.TUNE_END else "25_26",
                            "winner_strat": pos["orig_strat"],
                            "winner_ticker": str(env.tickers[pos["m"]]),
                            "winner_name": pos["name"],
                            "winner_score": pos["sc"],
                            "winner_thr": pos["thr"],
                            "winner_excess": pos["sc"] - pos["thr"],
                            "winner_mfe60": pos["mfe60_sig"],
                            "winner_vx60": pos["vx60_sig"],
                            "winner_td2x": int(pos["mfe60_sig"] >= 40.0 and pos["vx60_sig"] >= 2.0),
                            "winner_flop20": int(pos["mfe20_sig"] < 5.0),
                            "loser_strat": lst,
                            "loser_ticker": lc["ticker"],
                            "loser_name": lc["name"],
                            "loser_score": lc["score"],
                            "loser_thr": thr_map[lst],
                            "loser_excess": lc["score"] - thr_map[lst],
                            "loser_mfe60": lc["mfe60"],
                            "loser_vx60": lc["vx60"],
                            "loser_td2x": int(lc["mfe60"] >= 40.0 and lc["vx60"] >= 2.0),
                            "loser_flop20": int(lc["mfe20"] < 5.0),
                            "same_ticker": int(str(env.tickers[pos["m"]]) == lc["ticker"]),
                            "mfe60_diff": round(float(pos["mfe60_sig"] - lc["mfe60"]), 2),
                        })

        if pos is not None:
            days_held += 1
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
                        trig, rsn = True, "EXIT_PRY_20D_WIN"

                elif st_cur == "S2":
                    held = t - pos["ent_t"] + 1
                    if bool(env.gov[t, m]):
                        trig, rsn = True, "EXIT_GOV_VETO"
                    elif peak_gc >= 0.17 and cur_ret <= 0.005:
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
                        elif held >= 60:
                            trig, rsn = True, "EXIT_MAX_60D"

                elif st_cur == "S3":
                    if not pos["just_entered"]:
                        if bool(env.gov[t, m]):
                            trig, rsn = True, "NOFIN_GOV_EXIT"
                        elif ht_t or (not s3_strict_ht_exit):
                            hd = t - pos["ent_t"]
                            m_v, sl_v = float(env.ma20[t, m]), float(env.ma20_sl5[t, m])
                            if not bool(env.g1b[t]):
                                trig, rsn = True, "BEAR_GATE_OFF"
                            elif hd >= 1 and pos["peak_h"] >= 0.15 and cur_ret <= 0.0:
                                trig, rsn = True, "BREAKEVEN_GUARD"
                            elif hd >= 5 and np.isfinite(m_v) and np.isfinite(sl_v) and cur_ac < m_v and sl_v < 0.0:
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
                            elif hd >= 150:
                                trig, rsn = True, "MAX_HOLD_150"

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
        _rec(pos, T - 1, ex_px, proc, "HOLDING_OPEN_EOD")

    return {
        "trades": pd.DataFrame(trades),
        "daily_ret": pret,
        "util_pct": round(days_held / max(T - 1, 1) * 100.0, 1),
        "collisions": pd.DataFrame(collisions),
    }


def simulate_dual_slot(
    env: SlimSimEnv,
    sig_dicts: dict[str, dict[int, list[dict]]],
    thr_map: dict[str, int],
    slot1_arbiter: str = "priority",
    s2_buy_first: bool = True,
    s3_strict_ht_exit: bool = True,
) -> dict:
    """Dual-Slot 50/50 mode: Slot 1 = S1 + S2, Slot 2 = S3."""
    r_slot1 = simulate_portfolio(
        env, sig_dicts, thr_map, allow_strats=("S1", "S2"),
        arbiter_mode=slot1_arbiter, priority=("S1", "S2"),
        s2_buy_first=s2_buy_first, s3_strict_ht_exit=s3_strict_ht_exit,
        record_collisions=True,
    )
    r_slot2 = simulate_portfolio(
        env, sig_dicts, thr_map, allow_strats=("S3",),
        arbiter_mode="priority", priority=("S3",),
        s2_buy_first=s2_buy_first, s3_strict_ht_exit=s3_strict_ht_exit,
        record_collisions=False,
    )
    t1 = r_slot1["trades"].copy()
    if not t1.empty:
        t1["slot"] = "SLOT1_S1_S2"
    t2 = r_slot2["trades"].copy()
    if not t2.empty:
        t2["slot"] = "SLOT2_S3"

    comb = pd.concat([t1, t2], ignore_index=True)
    if not comb.empty:
        comb = comb.sort_values(["entry_date", "orig_strat"]).reset_index(drop=True)

    keep_rows = []
    seen_intervals: dict[str, list[tuple[str, str]]] = {}
    overlap_pairs = []
    for idx, r in comb.iterrows():
        tk = str(r["ticker"])
        ed, xd = str(r["entry_date"]), str(r["exit_date"])
        overlapped = False
        for s_ed, s_xd in seen_intervals.get(tk, []):
            if not (xd <= s_ed or ed >= s_xd):
                overlapped = True
                break
        if overlapped:
            overlap_pairs.append({
                "ticker": tk, "name": str(r["name"]), "signal_date": str(r["signal_date"]),
                "entry_date": ed, "exit_date": xd, "orig_strat": str(r["orig_strat"]),
            })
        else:
            keep_rows.append(idx)
            seen_intervals.setdefault(tk, []).append((ed, xd))

    uniq = comb.loc[keep_rows].reset_index(drop=True) if keep_rows else comb.iloc[0:0].copy()

    # Exact cross-slot same-day signal alignment count
    s12_ent_dates = set(t1["signal_date"].astype(str)) if not t1.empty else set()
    s3_ent_dates = set(t2["signal_date"].astype(str)) if not t2.empty else set()
    same_day_both_slots = len(s12_ent_dates & s3_ent_dates)

    c_s12 = r_slot1["collisions"]
    n_s12_same_day = int((c_s12["collision_type"] == "SAME_DAY_FLAT").sum()) if not c_s12.empty else 0
    n_s12_mutex = int((c_s12["collision_type"] == "HOLDING_MUTEX").sum()) if not c_s12.empty else 0

    return {
        "comb": comb,
        "uniq": uniq,
        "daily_ret": 0.5 * (r_slot1["daily_ret"] + r_slot2["daily_ret"]),
        "slot1_util_pct": r_slot1["util_pct"],
        "slot2_util_pct": r_slot2["util_pct"],
        "util_pct": round(0.5 * (r_slot1["util_pct"] + r_slot2["util_pct"]), 1),
        "n_raw": int(len(comb)),
        "n_unique": int(len(uniq)),
        "n_same_ticker_overlap": int(len(overlap_pairs)),
        "overlap_details": overlap_pairs,
        "n_slot1_same_day_collisions": n_s12_same_day,
        "n_slot1_holding_mutex": n_s12_mutex,
        "n_cross_slot_same_day": int(same_day_both_slots),
    }


def verify_standalone_parity(env: SlimSimEnv, sigs: dict, thrs: dict) -> dict:
    """Assert 100% trade-count & North-Star parity against Part 1, Part 4, Part 5, and Grand V2.1."""
    checks = [
        ("S1_V3", ("S1",), "S1_V3", None, (9, 44.44), (4, 25.00), (12, 41.67)),
        ("S1_V21", ("S1",), "S1_V21", None, (9, 44.44), (3, 0.00), (11, 36.36)),
        ("S2_ROT2", ("S2",), "S2_ROT2", 101, (18, 38.89), (9, 55.56), (19, 47.37)),
        ("S2_ROT1", ("S2",), "S2_ROT1", 91, (21, 38.10), (9, 55.56), (21, 47.62)),
        ("S2_V21", ("S2",), "S2_V21", 95, (22, 45.45), (9, 33.33), (24, 37.50)),
        ("S3_B", ("S3",), "S3_B", 116, (20, 45.00), (12, 50.00), (23, 52.17)),
        ("S3_A", ("S3",), "S3_A", 114, (20, 55.00), (13, 38.46), (24, 54.17)),
        ("S3_C", ("S3",), "S3_C", 118, (17, 41.18), (9, 66.67), (19, 57.89)),
        ("S3_V21", ("S3",), "S3_V21", 100, (19, 31.58), (13, 38.46), (25, 44.00)),
    ]
    out = {}
    for label, allow_st, key_nm, thr_ovr, exp_is, exp_oos, exp_5y in checks:
        st_fam = allow_st[0]
        sd = {st_fam: sigs[key_nm]}
        tm = {st_fam: thr_ovr if thr_ovr is not None else thrs[key_nm]}
        res = simulate_portfolio(env, sd, tm, allow_strats=allow_st, arbiter_mode="priority", priority=allow_st)
        tr = res["trades"]
        ns_is = p6.north_star_metrics(tr, env.dates, p6.TUNE_START, p6.TUNE_END)
        ns_oos = p6.north_star_metrics(tr, env.dates, p6.BLIND_START, p6.CUTOFF_DATE)
        ns_5y = p6.north_star_metrics(tr, env.dates, p6.FIVE_Y_START, p6.CUTOFF_DATE)
        got = {
            "IS": (ns_is["n_trades"], ns_is["mfe60_ge40_vol2x_pct"], ns_is["mfe60_ge40_pct"]),
            "OOS": (ns_oos["n_trades"], ns_oos["mfe60_ge40_vol2x_pct"], ns_oos["mfe60_ge40_pct"]),
            "5Y": (ns_5y["n_trades"], ns_5y["mfe60_ge40_vol2x_pct"], ns_5y["mfe60_ge40_pct"]),
        }
        print(f"[Parity] {label:10s} | IS={got['IS']} (exp {exp_is}) | OOS={got['OOS']} (exp {exp_oos}) | 5Y={got['5Y']} (exp {exp_5y})")
        assert got["IS"][0] == exp_is[0] and abs(got["IS"][1] - exp_is[1]) < 0.05, f"{label} IS mismatch: {got['IS']} vs {exp_is}"
        assert got["OOS"][0] == exp_oos[0] and abs(got["OOS"][1] - exp_oos[1]) < 0.05, f"{label} OOS mismatch: {got['OOS']} vs {exp_oos}"
        assert got["5Y"][0] == exp_5y[0] and abs(got["5Y"][1] - exp_5y[1]) < 0.05, f"{label} 5Y mismatch: {got['5Y']} vs {exp_5y}"
        out[label] = {"IS": ns_is, "OOS": ns_oos, "5Y": ns_5y}
    return out


if __name__ == "__main__":
    sig_dir = Path(sys.argv[1])
    env = SlimSimEnv(sig_dir)
    sigs, thrs = {}, {}
    for k, fn in [
        ("S1_V3", "s1_v3_sigs.parquet"), ("S1_V21", "s1_v21_sigs.parquet"),
        ("S2_ROT2", "s2_rot2_sigs.parquet"), ("S2_ROT1", "s2_rot1_sigs.parquet"), ("S2_V21", "s2_v21_sigs.parquet"),
        ("S3_B", "s3_b_sigs.parquet"), ("S3_A", "s3_a_sigs.parquet"), ("S3_C", "s3_c_sigs.parquet"), ("S3_V21", "s3_v21_sigs.parquet"),
    ]:
        s_d, t_v = env.load_sig_dict(fn)
        sigs[k], thrs[k] = s_d, t_v
    sigs["S2_ROT2_T101"], thrs["S2_ROT2_T101"] = env.load_sig_dict("s2_rot2_sigs.parquet", thr_override=101)
    sigs["S2_ROT2"] = sigs["S2_ROT2_T101"]
    thrs["S2_ROT2"] = 101
    verify_standalone_parity(env, sigs, thrs)
    print(f"[SlimSim Parity PASS] RSS={p6.rss_mb()} MB")
