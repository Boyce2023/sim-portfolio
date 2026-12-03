#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_exits_and_cooldown_r2.py — Round 2 Strictly Causal Anti-Quant Exit Trees,
20-Trading-Day Same-Stock Cooldown Simulator, and Full Portfolio Evaluator.
Zero lookahead:
  - Trailing floors arm strictly from prior trading days (`tc - 1`), never same-bar path.
  - Limit-up days (`is_zt`) never force-sell; ride uncapped up to `hard_cap_ti`.
  - Cooldown blocks re-entry of `code` for `cooldown_days` trading days after STOP/STALL exit.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

OLD500 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_500vec_20261203/e2_monster_500vec")
if str(OLD500) not in sys.path:
    sys.path.insert(0, str(OLD500))
from _exits_500vec import _defer_close, _nav_stats, _trade_stats, _try_tp, csi300_period_mult, in_period_mask


R2_EXIT_SPECS: dict[str, dict[str, Any]] = {
    "TP16_D7_3DLOW": dict(tp=0.16, hard_stop=0.10, use_3dlow=True, stall_day=7, max_hold=10, zt_mode="none", arm_h=None, trail_dd=None),
    "TP16_F8_D7": dict(tp=0.16, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP16_F9_D7": dict(tp=0.16, hard_stop=0.09, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP20_F8_D7": dict(tp=0.20, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=12, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP20_F9_D8": dict(tp=0.20, hard_stop=0.09, use_3dlow=False, stall_day=8, max_hold=12, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP25_F9_D8": dict(tp=0.25, hard_stop=0.09, use_3dlow=False, stall_day=8, max_hold=14, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "ZTU16_NOCAP_F8": dict(tp=0.16, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=12, hard_cap=16, zt_mode="uncap_ma5", arm_h=None, trail_dd=0.07),
    "ZTU16_28_F8": dict(tp=0.16, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=12, hard_cap=14, zt_mode="unlock_tp", zt_tp=0.28, arm_h=None, trail_dd=None),
    "ZTU16_30_F9": dict(tp=0.16, hard_stop=0.09, use_3dlow=False, stall_day=7, max_hold=12, hard_cap=15, zt_mode="unlock_tp", zt_tp=0.30, arm_h=None, trail_dd=None),
    "P12_TRAIL_F8": dict(tp=None, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=12, hard_cap=16, zt_mode="uncap_trail", arm_h=0.12, trail_floor=0.05, trail_dd=0.06),
    "P14_TRAIL_F9": dict(tp=None, hard_stop=0.09, use_3dlow=False, stall_day=7, max_hold=14, hard_cap=18, zt_mode="uncap_trail", arm_h=0.14, trail_floor=0.06, trail_dd=0.06),
    "P15_ZTR_F8": dict(tp=0.32, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=12, hard_cap=16, zt_mode="uncap_trail", arm_h=0.15, trail_floor=0.07, trail_dd=0.06),
}


def simulate_r2_exits(sh: dict[str, Any], df_sub: pd.DataFrame, rules: list[str]) -> pd.DataFrame:
    """Simulate one or more R2 exit specs strictly causally at EOD 14:55/15:00."""
    out = df_sub.copy().reset_index(drop=True)
    T = sh["T"]
    ht, ao, ah, al, ac, ma5, is_zt, sc, so = (
        sh["ht"], sh["ao"], sh["ah"], sh["al"], sh["ac"], sh["ma5"], sh["is_zt"], sh["sellable_close"], sh["sellable_open"]
    )
    buy_col = "buy_ti_hub" if "buy_ti_hub" in out.columns else "ti_hub"
    ti_arr = out[buy_col].to_numpy(np.int32)
    j_arr = out["j_hub"].to_numpy(np.int32)
    n = len(out)

    for rule in rules:
        cfg = R2_EXIT_SPECS[rule]
        tp = cfg.get("tp")
        hard_stop = float(cfg["hard_stop"])
        use_3dlow = bool(cfg["use_3dlow"])
        stall_day = int(cfg["stall_day"])
        max_hold = int(cfg["max_hold"])
        hard_cap = int(cfg.get("hard_cap", max_hold))
        zt_mode = str(cfg["zt_mode"])
        zt_tp = cfg.get("zt_tp")
        arm_h = cfg.get("arm_h")
        trail_floor = float(cfg.get("trail_floor") or 0.05)
        trail_dd = cfg.get("trail_dd")

        rets = np.full(n, np.nan, dtype=np.float64)
        exs = np.full(n, -1, dtype=np.int32)
        rsns = [""] * n

        for i in range(n):
            bti = int(ti_arr[i])
            j = int(j_arr[i])
            if bti + 1 >= T or j < 0:
                continue
            p_in = float(ac[bti, j])
            if not (np.isfinite(p_in) and p_in > 0):
                continue

            if use_3dlow:
                lows = al[max(0, bti - 2) : bti + 1, j]
                fin = lows[np.isfinite(lows)]
                stop_px = max(p_in * (1.0 - hard_stop), float(np.min(fin)) if len(fin) else p_in * (1.0 - hard_stop))
            else:
                stop_px = p_in * (1.0 - hard_stop)

            max_tr = min(bti + max_hold, T - 1)
            cap_tr = min(bti + hard_cap, T - 1)
            had_zt = False
            armed = False
            prev_pk_h = 0.0
            prev_pk_c = 0.0
            done = False

            for tc in range(bti + 1, cap_tr + 1):
                if not ht[tc, j]:
                    continue
                ov = float(ao[tc, j]) if np.isfinite(ao[tc, j]) else np.nan
                hv = float(ah[tc, j]) if np.isfinite(ah[tc, j]) else np.nan
                lv = float(al[tc, j]) if np.isfinite(al[tc, j]) else np.nan
                cv = float(ac[tc, j])

                # 1. Trailing floor armed strictly from PRIOR day (tc - 1)
                if armed and arm_h is not None:
                    fl_pct = max(trail_floor, prev_pk_c - float(trail_dd or 0.06))
                    fl_px = p_in * (1.0 + fl_pct)
                    if np.isfinite(ov) and ov <= fl_px and so[tc, j]:
                        exs[i], rets[i], rsns[i] = tc, float(ov / p_in - 1.0), "TRAIL_OPEN"
                        done = True
                        break
                    if np.isfinite(lv) and lv <= fl_px and sc[tc, j]:
                        exs[i], rets[i], rsns[i] = tc, float(fl_pct), "TRAIL_HIT"
                        done = True
                        break

                # 2. If ZT at close: never sell into limit-up (unless hard cap reached)
                if is_zt[tc, j]:
                    had_zt = True
                    if np.isfinite(hv):
                        prev_pk_h = max(prev_pk_h, hv / p_in - 1.0)
                    prev_pk_c = max(prev_pk_c, cv / p_in - 1.0)
                    if arm_h is not None and prev_pk_h >= float(arm_h):
                        armed = True
                    if zt_mode == "none" or tc >= cap_tr:
                        if tc >= cap_tr and sc[tc, j]:
                            exs[i], rets[i], rsns[i] = tc, float(cv / p_in - 1.0), "ZT_CAP"
                            done = True
                            break
                        if zt_mode == "none" and tp is not None:
                            hit, px_h = _try_tp(sh, tc, j, p_in * (1.0 + float(tp)))
                            if hit:
                                exs[i], rets[i], rsns[i] = tc, float(px_h / p_in - 1.0), "TP"
                                done = True
                                break
                    continue

                # 3. Intraday TP check (if active)
                cur_tp = None
                if zt_mode == "unlock_tp":
                    cur_tp = float(zt_tp) if had_zt else float(tp)
                elif zt_mode in ("ride_pass", "none"):
                    cur_tp = float(tp) if tp is not None else None
                elif zt_mode == "uncap_ma5":
                    cur_tp = None if had_zt else float(tp)
                elif zt_mode == "uncap_trail":
                    cur_tp = float(tp) if tp is not None else None

                if cur_tp is not None:
                    hit, px_h = _try_tp(sh, tc, j, p_in * (1.0 + cur_tp))
                    if hit:
                        exs[i], rets[i], rsns[i] = tc, float(px_h / p_in - 1.0), "TP_ZT" if (had_zt and zt_mode == "unlock_tp") else "TP"
                        done = True
                        break

                # 4. EOD Checks
                age = tc - bti
                m5v = float(ma5[tc, j]) if np.isfinite(ma5[tc, j]) else cv
                rsn = ""
                if cv < stop_px:
                    rsn = "STOP_3DLOW" if use_3dlow else "STOP_FIX"
                elif had_zt and zt_mode == "uncap_ma5" and ((np.isfinite(ma5[tc, j]) and cv < m5v and cv > p_in * 1.02) or (prev_pk_c > 0.08 and (cv / p_in - 1.0) <= prev_pk_c - float(trail_dd or 0.07))):
                    rsn = "ZT_TRAIL"
                elif armed and (cv / p_in - 1.0) < max(trail_floor, prev_pk_c - float(trail_dd or 0.06)):
                    rsn = "TRAIL_EOD"
                elif (not had_zt) and (not armed) and stall_day > 0 and age >= stall_day and cv < p_in * 1.02:
                    rsn = f"STALL_{stall_day}D"
                elif tc >= max_tr and not (had_zt and zt_mode in ("uncap_ma5", "uncap_trail") and cv > p_in * 1.05 and tc < cap_tr):
                    rsn = f"MAX_{max_hold}D"
                elif tc >= cap_tr:
                    rsn = f"CAP_{hard_cap}D"

                if rsn:
                    if sc[tc, j]:
                        exs[i], rets[i], rsns[i] = tc, float(cv / p_in - 1.0), rsn
                    else:
                        ex_i, ex_p = _defer_close(sh, tc + 1, j, T)
                        exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), rsn + "_DEF"
                    done = True
                    break

                if np.isfinite(hv):
                    prev_pk_h = max(prev_pk_h, hv / p_in - 1.0)
                prev_pk_c = max(prev_pk_c, cv / p_in - 1.0)
                if arm_h is not None and (prev_pk_h >= float(arm_h) or prev_pk_c >= float(arm_h)):
                    armed = True

            if not done:
                ex_i, ex_p = _defer_close(sh, cap_tr, j, T)
                exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), "END"

        out[f"{rule}_ex"] = exs
        out[f"{rule}_ret"] = rets
        out[f"{rule}_rsn"] = rsns
    return out


def _is_cooldown_trigger(rsn: str, g_ret: float, mode: str) -> bool:
    if mode == "stop_or_stall":
        return rsn.startswith("STOP") or rsn.startswith("STALL")
    if mode == "any_non_pos":
        return g_ret <= 0.0 or rsn.startswith("STOP") or rsn.startswith("STALL")
    return False


def simulate_k_slots_cd(
    trades_sorted: list[tuple[int, int, float, str, float, str]],
    k_slots: int,
    rt_bps: float,
    period_mask: np.ndarray,
    cooldown_days: int = 20,
    cooldown_mode: str = "stop_or_stall",
) -> tuple[dict[str, Any], list[tuple[int, int, float, str, float, str]]]:
    """Strictly causal K-slot simulation with per-stock cooldown lock after STOP/STALL exits."""
    idxs = np.flatnonzero(period_mask)
    empty_res = {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "avg_hold": 0.0}
    if len(idxs) < 2 or not trades_sorted:
        return empty_res, []

    by_buy: dict[int, list[tuple[int, int, float, str, float, str]]] = defaultdict(list)
    for item in trades_sorted:
        if period_mask[item[0]]:
            by_buy[item[0]].append(item)

    c = rt_bps / 10000.0
    slot_free = [-1] * k_slots
    slot_eq = np.ones(k_slots, dtype=np.float64) / k_slots
    cd_until: dict[str, int] = {}
    taken: list[tuple[int, int, float, str, float, str]] = []
    nav_pts = [1.0]
    net_list: list[float] = []

    for b_ti in sorted(by_buy.keys()):
        held_codes = set()
        for b_i, ex_i, g_ret, c_str, sc_v, rsn in by_buy[b_ti]:
            if c_str in held_codes:
                continue
            if cooldown_days > 0 and b_i <= cd_until.get(c_str, -9999):
                continue
            placed = False
            for s in range(k_slots):
                if b_i >= slot_free[s]:
                    slot_free[s] = ex_i + 1
                    nr = (1.0 + g_ret) * (1.0 - c) - 1.0
                    slot_eq[s] *= (1.0 + nr)
                    nav_pts.append(float(np.sum(slot_eq)))
                    net_list.append(nr)
                    taken.append((b_i, ex_i, g_ret, c_str, sc_v, rsn))
                    held_codes.add(c_str)
                    if cooldown_days > 0 and _is_cooldown_trigger(rsn, g_ret, cooldown_mode):
                        cd_until[c_str] = max(cd_until.get(c_str, -9999), ex_i + cooldown_days)
                    placed = True
                    break
            if not placed:
                break

    if not taken:
        return empty_res, []

    net_rets = np.array(net_list, dtype=np.float64)
    holds = np.array([x[1] - x[0] for x in taken], dtype=np.float64)
    mult = float(np.sum(slot_eq))
    eq_arr = np.array(nav_pts, dtype=np.float64)
    pk = np.maximum.accumulate(eq_arr)
    mdd = float(-np.min(eq_arr / pk - 1.0))

    if k_slots == 1:
        sr = np.sort(net_rets)
        ex3 = float(np.prod(1.0 + np.clip(sr[:-3], -0.99, 10.0))) if len(net_rets) > 3 else 1.0
        ex5 = float(np.prod(1.0 + np.clip(sr[:-5], -0.99, 10.0))) if len(net_rets) > 5 else 1.0
    else:
        top3 = set(np.argsort(net_rets)[-min(3, len(net_rets)):].tolist())
        top5 = set(np.argsort(net_rets)[-min(5, len(net_rets)):].tolist())
        sq3 = np.ones(k_slots) / k_slots
        sq5 = np.ones(k_slots) / k_slots
        sf = [-1] * k_slots
        for idx_t, (b_i, ex_i, _, _, _, _) in enumerate(taken):
            for s in range(k_slots):
                if b_i >= sf[s]:
                    sf[s] = ex_i + 1
                    if idx_t not in top3:
                        sq3[s] *= (1.0 + net_rets[idx_t])
                    if idx_t not in top5:
                        sq5[s] *= (1.0 + net_rets[idx_t])
                    break
        ex3, ex5 = float(np.sum(sq3)), float(np.sum(sq5))

    mean_r, med_r, wr, plr = _trade_stats(net_rets)
    return {
        "n": int(len(net_rets)),
        "mean_pct": round(mean_r * 100, 3),
        "med_pct": round(med_r * 100, 3),
        "wr_pct": round(wr * 100, 2),
        "plr": round(plr, 3),
        "mult": round(mult, 4),
        "ex3_mult": round(ex3, 4),
        "ex5_mult": round(ex5, 4),
        "mdd_pct": round(mdd * 100, 2),
        "avg_hold": round(float(np.mean(holds)), 2),
    }, taken


def eval_d15_r2(
    df_sub: pd.DataFrame,
    ret_col: str,
    ex_col: str,
    rsn_col: str,
    rank_col: str,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    periods: dict[str, tuple[str, str, str | None]],
    costs_bps: tuple[int, ...] = (30, 50, 80, 100, 120),
    tie_col: str = "amt_t_yi",
    cooldown_days: int = 20,
    cooldown_mode: str = "stop_or_stall",
) -> dict[str, Any]:
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]
    buy_col = "buy_ti_hub" if "buy_ti_hub" in sub.columns else "ti_hub"

    by_day: dict[int, list[tuple[float, float, int, str, float, str]]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        b_ti = int(getattr(r, buy_col))
        rk = float(getattr(r, rank_col))
        g = float(getattr(r, ret_col))
        ex = int(getattr(r, ex_col))
        rsn = str(getattr(r, rsn_col))
        tv = float(getattr(r, tie_col, 0.0) or 0.0)
        by_day[b_ti].append((rk + 1e-6 * min(max(tv, 0.0), 1000.0), g, ex, str(r.code), rk, rsn))

    for b_ti in by_day:
        by_day[b_ti].sort(key=lambda x: (x[0], x[3]), reverse=True)

    out: dict[str, Any] = {}
    for pname, spec in periods.items():
        pm = in_period_mask(dates, spec)
        csi_m, yrs = csi300_period_mult(dates, csi300_c, spec)
        day_keys = [b_ti for b_ti in sorted(by_day.keys()) if pm[b_ti]]
        if not day_keys:
            out[pname] = {"days": 0, "csi300_mult": round(csi_m, 4)}
            continue
        ew_g = np.array([float(np.mean([x[1] for x in by_day[b_ti]])) for b_ti in day_keys], dtype=np.float64)
        trades_flat = [(b_ti, ex, g, c_str, rk, rsn) for b_ti in day_keys for _, g, ex, c_str, rk, rsn in by_day[b_ti]]
        cost_tbl = {}
        for bps in costs_bps:
            c = bps / 10000.0
            ew_n = (1.0 + ew_g) * (1.0 - c) - 1.0
            ew_mean, ew_med, ew_wr, ew_plr = _trade_stats(ew_n)
            ew_m, _, ew_mdd, _ = _nav_stats(ew_n, yrs)
            s1_res, _ = simulate_k_slots_cd(trades_flat, 1, bps, pm, cooldown_days, cooldown_mode)
            s2_res, _ = simulate_k_slots_cd(trades_flat, 2, bps, pm, cooldown_days, cooldown_mode)
            cost_tbl[f"{bps}bps"] = {
                "ew_days": int(len(ew_n)),
                "ew_mean_pct": round(ew_mean * 100, 3),
                "ew_wr_pct": round(ew_wr * 100, 2),
                "ew_mult": round(ew_m, 4),
                "s1": {**s1_res, "excess_pp": round((s1_res["mult"] - csi_m) * 100, 2)},
                "s2": {**s2_res, "excess_pp": round((s2_res["mult"] - csi_m) * 100, 2)},
            }
        out[pname] = {"days": int(len(ew_g)), "n_cand": int(len(trades_flat)), "csi300_mult": round(csi_m, 4), "costs": cost_tbl}
    return out


def simulate_mtm_daily_cd(
    df_sub: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rsn_col: str,
    rank_col: str,
    tie_col: str = "amt_t_yi",
    rt_bps: float = 30.0,
    cal_dates: np.ndarray | None = None,
    cooldown_days: int = 20,
    cooldown_mode: str = "stop_or_stall",
) -> tuple[np.ndarray, pd.DataFrame]:
    """Exact daily MTM equity curve & trade ledger with 20-day STOP/STALL cooldown lock."""
    if cal_dates is None:
        cal_dates = d["dates"]
    d2i_cal = {str(dt): i for i, dt in enumerate(cal_dates)}
    T_cal = len(cal_dates)
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]
    sub = sub[sub["date"].isin(d2i_cal)].copy()

    by_buy: dict[int, list[Any]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        b_idx = d2i_cal.get(str(r.date))
        if b_idx is not None:
            by_buy[b_idx].append(r)
    for b_idx in by_buy:
        by_buy[b_idx].sort(key=lambda r: (float(getattr(r, rank_col)), float(getattr(r, tie_col)), str(r.code)), reverse=True)

    c_half = rt_bps / 20000.0
    ac, ht = d["adj_close"], d["has_trade"]
    cash = 1.0
    pos: dict[str, Any] | None = None
    dr = np.zeros(T_cal, dtype=float)
    cd_until: dict[str, int] = {}
    ledger = []

    for c_i in range(T_cal):
        dt_s = str(cal_dates[c_i])
        nf_t = int(d["d2i"][dt_s])
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_px"])

        exited_today = False
        if pos is not None:
            j = pos["j"]
            if nf_t == pos["ex_nf"]:
                proc = pos["sh"] * pos["tgt_px"] * (1.0 - c_half)
                net_r = float(proc / pos["cb"] - 1.0)
                if cooldown_days > 0 and _is_cooldown_trigger(pos["rsn"], pos["gross_ret"], cooldown_mode):
                    cd_until[pos["code"]] = max(cd_until.get(pos["code"], -9999), nf_t + cooldown_days)
                ledger.append({
                    "entry_date": pos["entry_date"], "exit_date": dt_s, "code": pos["code"],
                    "pit_name": pos["pit_name"], "score": pos["score"], "hold_days": int(nf_t - pos["ent_nf"]),
                    "exit_rsn": pos["rsn"], "gross_ret_pct": round(pos["gross_ret"] * 100, 3),
                    "net_ret_pct": round(net_r * 100, 3), "amt_t_yi": pos["amt_t_yi"],
                    "real_turn": pos["real_turn"], "vpk": pos["vpk"], "dd_pct": pos["dd_pct"],
                    "buy_ti_hub": pos["ent_nf"], "ex_ti_hub": pos["ex_nf"], "j_hub": pos["j"],
                })
                cash, pos, exited_today = proc, None, True
            else:
                cur_px = float(ac[nf_t, j]) if (ht[nf_t, j] and np.isfinite(ac[nf_t, j]) and ac[nf_t, j] > 0) else pos["last_px"]
                pos["last_px"] = cur_px

        if pos is None and (not exited_today) and c_i < T_cal - 1:
            for r in by_buy.get(c_i, []):
                c_str = str(r.code)
                if cooldown_days > 0 and nf_t <= cd_until.get(c_str, -9999):
                    continue
                j = int(r.j_hub)
                p_in = float(ac[nf_t, j])
                ex_nf = int(getattr(r, ex_col))
                g_ret = float(getattr(r, ret_col))
                if np.isfinite(p_in) and p_in > 0 and ex_nf > nf_t:
                    sh_qty = (cash / (1.0 + c_half)) / p_in
                    nm_v = getattr(r, "pit_name", "") or getattr(r, "name", "")
                    dd_v = getattr(r, "dd_t", getattr(r, "d2_dd_pk_t", 0.0))
                    vpk_v = getattr(r, "vpk", getattr(r, "d2_vol_ratio_pk", 0.0))
                    pos = {
                        "j": j, "sh": sh_qty, "cb": cash, "p_in": p_in, "last_px": p_in,
                        "ent_nf": nf_t, "ex_nf": ex_nf, "tgt_px": p_in * (1.0 + g_ret),
                        "gross_ret": g_ret, "rsn": str(getattr(r, rsn_col)), "entry_date": dt_s, "code": c_str,
                        "pit_name": str(nm_v), "score": round(float(getattr(r, rank_col)), 2),
                        "amt_t_yi": round(float(r.amt_t_yi), 2), "real_turn": round(float(r.cs_real_turn), 2),
                        "vpk": round(float(vpk_v), 3), "dd_pct": round(float(dd_v) * 100, 2),
                    }
                    cash = 0.0
                    break

        end_eq = cash if pos is None else (pos["sh"] * pos["last_px"])
        dr[c_i] = end_eq / max(prev_eq, 1e-12) - 1.0

    return dr, pd.DataFrame(ledger)
