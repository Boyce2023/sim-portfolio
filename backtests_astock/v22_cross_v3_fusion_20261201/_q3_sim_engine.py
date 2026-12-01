#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Core daily event-driven T+1 simulator, split/dynamic architectures, and D15 metrics."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from _q3_sim_lib import Q3Env, TRD_DAYS_YEAR, C_BUY, C_SELL, WINDOWS


def calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    """Compute largest and second-largest daily MTM drawdown episodes (%)."""
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / pk
    eps = []
    i = 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return round(eps[0], 2) if eps else 0.0, round(eps[1], 2) if len(eps) > 1 else 0.0


def eval_d15_windows(env: Q3Env, dr: np.ndarray, base_metrics: dict | None = None) -> dict:
    """Evaluate D15 metrics across FULL_5Y, IS, OOS, LAST_3Y, Y2025_2026, and yearly."""
    out = {}
    dates = env.cal
    for wn, sdt, edt in WINDOWS:
        mask = np.array([sdt <= d <= edt for d in dates], dtype=bool)
        ds = dr[mask]
        cs = env.csi300_ret[mask]
        tw = int(mask.sum())
        if tw == 0:
            continue
        nav = float(np.prod(1.0 + ds))
        cum_pct = (nav - 1.0) * 100.0
        mdd, dd2 = calc_top2_dd(ds)
        sd = float(np.std(ds, ddof=1)) if tw > 1 else 0.0
        sh = float(np.mean(ds) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
        cagr = (nav ** (TRD_DAYS_YEAR / tw) - 1.0) * 100.0 if nav > 0 else -100.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        csi_nav = float(np.prod(1.0 + cs))
        csi_pct = (csi_nav - 1.0) * 100.0
        csi_cagr = (csi_nav ** (TRD_DAYS_YEAR / tw) - 1.0) * 100.0
        rec = {
            "n_days": tw,
            "nav": round(nav, 4),
            "cum_ret_pct": round(cum_pct, 2),
            "cagr_pct": round(cagr, 2),
            "mdd_pct": mdd,
            "second_mdd_pct": dd2,
            "daily_sharpe": round(sh, 3),
            "calmar": round(calmar, 2),
            "csi300_ret_pct": round(csi_pct, 2),
            "excess_csi300_pp": round(cum_pct - csi_pct, 2),
            "excess_cagr_pp": round(cagr - csi_cagr, 2),
        }
        if base_metrics is not None and wn in base_metrics:
            bm = base_metrics[wn]
            rec["nav_ratio_vs_v22"] = round(nav / max(bm["nav"], 1e-12), 4)
            rec["delta_mdd_pp"] = round(bm["mdd_pct"] - mdd, 2)  # + means MDD reduced
            rec["delta_sharpe"] = round(rec["daily_sharpe"] - bm["daily_sharpe"], 3)
            rec["delta_calmar"] = round(rec["calmar"] - bm["calmar"], 2)
        out[wn] = rec
    return out


def _pick_v3_candidates(env: Q3Env, t: int, v3_mode: str, entry_mode: str) -> dict[int, dict]:
    """Return {slot_idx: (cand_info, target_frac)} for active V3 candidates on morning t."""
    allow_mid = (entry_mode == "MIDHOLD_JOIN")

    def _valid(info: dict | None) -> dict | None:
        if info is None:
            return None
        if (not allow_mid) and (not info["is_fresh_entry"]):
            return None
        m = info["m"]
        if not (env.buy_ok[t, m] and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0):
            return None
        return info

    if v3_mode in ("POLICY", "ROTATION", "MAINTREND", "SLOT1"):
        c = _valid(env.v3_sched[v3_mode].get(t))
        return {0: (c, 1.0)} if c is not None else {}
    if v3_mode == "DUAL_50_50":
        out = {}
        c0 = _valid(env.v3_sched["SLOT1"].get(t))
        c1 = _valid(env.v3_sched["MAINTREND"].get(t))
        if c0 is not None:
            out[0] = (c0, 0.5)
        if c1 is not None:
            out[1] = (c1, 0.5)
        return out
    if v3_mode == "COMB_PRIORITY":
        for src in ("POLICY", "MAINTREND", "ROTATION"):
            c = _valid(env.v3_sched[src].get(t))
            if c is not None:
                return {0: (c, 1.0)}
        return {}
    return {}


def simulate_borrow(
    env: Q3Env,
    v3_mode: str = "NONE",
    trigger_mask: np.ndarray | None = None,
    entry_mode: str = "STRICT_ENTRY",
    preempt_mode: str = "SAME_OPEN",
    max_hold_days: int | None = None,
    enable_v22: bool = True,
) -> dict:
    """Strictly causal daily event-driven T+1 simulator (09:25 open -> 09:35+ intraday -> EOD MTM)."""
    T = env.T
    if trigger_mask is None:
        trigger_mask = np.ones(T, dtype=bool)

    cash = 1.0
    v22_pos = None
    v22_eq = 0.0
    v3_slots: dict[int, dict] = {}
    daily_ret = np.zeros(T, dtype=np.float64)
    v3_trades_log = []
    v22_taken_ids = []
    missed_v22 = []
    v3_held_days = 0
    v22_held_days = 0

    for t in range(T):
        # Start-of-day equity
        prev_eq = v22_eq if v22_pos is not None else (cash + sum(p["sh"] * p["last_ac"] for p in v3_slots.values()))
        exited_v3_morning = False
        exited_v22_today = False

        # 1. 09:25 Open: Process V3 natural exits, max-hold exits, and pending preemption exits (T+1: entry_idx < t)
        for s in list(v3_slots.keys()):
            pos = v3_slots[s]
            if pos["entry_idx"] < t:
                want_exit = (
                    pos["pending_preempt"]
                    or t >= pos["v3_exit_idx"]
                    or (max_hold_days is not None and (t - pos["entry_idx"]) >= max_hold_days)
                )
                if want_exit:
                    m = pos["m"]
                    if env.sell_ok[t, m] and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0:
                        px_out = float(env.ao[t, m])
                        proc = pos["sh"] * px_out * (1.0 - C_SELL)
                        cash += proc
                        if pos["pending_preempt"]:
                            rsn = pos["preempt_reason"]
                        elif t >= pos["v3_exit_idx"]:
                            rsn = "V3_NATURAL_EXIT"
                        else:
                            rsn = f"MAX_HOLD_{max_hold_days}D"
                        v3_trades_log.append({
                            "slot": s, "strat": pos["strat"], "code6": pos["code6"], "name": pos["name"],
                            "entry_date": env.cal[pos["entry_idx"]], "exit_date": env.cal[t],
                            "hold_days": t - pos["entry_idx"], "is_midhold_join": pos["is_midhold_join"],
                            "ret_pct": round((proc / pos["cb"] - 1.0) * 100.0, 2), "reason": rsn,
                        })
                        del v3_slots[s]
                        exited_v3_morning = True

        # 2. Handle active overnight V22 position (if any)
        if v22_pos is not None:
            v22_eq *= (1.0 + v22_pos["steps"][t])
            v22_held_days += 1
            if t == v22_pos["ei"]:
                cash = v22_eq
                v22_taken_ids.append(v22_pos["tid"])
                v22_pos = None
                v22_eq = 0.0
                exited_v22_today = True
                # Same-day V22 exit->reentry (5 cases where exit_hhmm=925 and next buy_hhmm>=935)
                tr_next = env.v22_by_buy.get(t) if enable_v22 else None
                if tr_next is not None:
                    v22_eq = cash * (1.0 + tr_next["steps"][t])
                    if t == tr_next["ei"]:
                        cash = v22_eq
                        v22_taken_ids.append(tr_next["tid"])
                        v22_eq = 0.0
                    else:
                        v22_pos = tr_next
                        cash = 0.0
                    exited_v22_today = False

        # 3. 09:25 Open: V22 925 auction signals vs V3 entries (strictly chronological!)
        tr_v22 = env.v22_by_buy.get(t) if (enable_v22 and v22_pos is None and not exited_v22_today) else None
        v22_handled_today = False

        def _handle_v22_trigger(tr: dict, at_925: bool):
            nonlocal cash, v22_eq, v22_pos, v22_handled_today
            v22_handled_today = True
            if len(v3_slots) == 0:
                if preempt_mode == "NEXT_OPEN" and exited_v3_morning and at_925:
                    missed_v22.append({**tr, "miss_reason": "SAME_AUCTION_925_AFTER_V3_EXIT"})
                    return 0
                v22_eq = cash * (1.0 + tr["steps"][t])
                v22_held_days_inc = 1
                if t == tr["ei"]:
                    cash = v22_eq
                    v22_taken_ids.append(tr["tid"])
                    v22_eq = 0.0
                else:
                    v22_pos = tr
                    cash = 0.0
                return v22_held_days_inc
            # V3 is held -> Preemption or Hold
            if preempt_mode == "HOLD_TO_EXIT":
                missed_v22.append({**tr, "miss_reason": "HOLD_TO_EXIT_LOCK"})
                return 0
            if preempt_mode == "SAME_OPEN":
                can_all = all(
                    (p["entry_idx"] < t and env.sell_ok[t, p["m"]] and np.isfinite(env.ao[t, p["m"]]) and env.ao[t, p["m"]] > 0)
                    for p in v3_slots.values()
                )
                if can_all:
                    for s_k in list(v3_slots.keys()):
                        p = v3_slots.pop(s_k)
                        px_out = float(env.ao[t, p["m"]])
                        proc = p["sh"] * px_out * (1.0 - C_SELL)
                        cash += proc
                        v3_trades_log.append({
                            "slot": s_k, "strat": p["strat"], "code6": p["code6"], "name": p["name"],
                            "entry_date": env.cal[pos_e := p["entry_idx"]], "exit_date": env.cal[t],
                            "hold_days": t - pos_e, "is_midhold_join": p["is_midhold_join"],
                            "ret_pct": round((proc / p["cb"] - 1.0) * 100.0, 2), "reason": "PREEMPT_SAME_OPEN",
                        })
                    v22_eq = cash * (1.0 + tr["steps"][t])
                    if t == tr["ei"]:
                        cash = v22_eq
                        v22_taken_ids.append(tr["tid"])
                        v22_eq = 0.0
                    else:
                        v22_pos = tr
                        cash = 0.0
                    return 1
                else:
                    any_t1 = any(p["entry_idx"] == t for p in v3_slots.values())
                    missed_v22.append({**tr, "miss_reason": "T1_LOCK_SAME_DAY_0935" if any_t1 else "UNSELLABLE_LOCK"})
                    for p in v3_slots.values():
                        p["pending_preempt"] = True
                        p["preempt_reason"] = "PREEMPT_T1_NEXT_OPEN" if any_t1 else "PREEMPT_UNSELLABLE_DEFER"
                    return 0
            # NEXT_OPEN conservative: miss today's V22 and queue exit for t+1 open
            any_t1 = any(p["entry_idx"] == t for p in v3_slots.values())
            missed_v22.append({**tr, "miss_reason": "T1_LOCK_SAME_DAY_0935" if any_t1 else "NEXT_OPEN_PREEMPT_DELAY"})
            for p in v3_slots.values():
                p["pending_preempt"] = True
                p["preempt_reason"] = "PREEMPT_NEXT_OPEN"
            return 0

        # 3a. 09:25 V22 auction fires BEFORE V3 open buys (known at 09:25)
        if tr_v22 is not None and tr_v22["buy_hhmm"] <= 925.0:
            v22_held_days += _handle_v22_trigger(tr_v22, at_925=True)

        # 3b. 09:25 V3 borrow entry (ONLY if V22 didn't fire at 925 and not flat-after-exit day)
        if (
            v3_mode != "NONE"
            and v22_pos is None
            and not exited_v22_today
            and not v22_handled_today
            and not any(p["pending_preempt"] for p in v3_slots.values())
            and trigger_mask[t]
        ):
            cands = _pick_v3_candidates(env, t, v3_mode, entry_mode)
            if cands:
                cur_tot_eq = cash + sum(p["sh"] * p["last_ac"] for p in v3_slots.values())
                for s_idx, (info, frac) in cands.items():
                    if s_idx in v3_slots or cash <= 1e-9:
                        continue
                    # Prevent duplicate ticker across Dual slots
                    if any(p["code6"] == info["code6"] for p in v3_slots.values()):
                        continue
                    alloc = min(cash, cur_tot_eq * frac) if frac < 0.999 else cash
                    if alloc <= 1e-9:
                        continue
                    m = info["m"]
                    px_in = float(env.ao[t, m])
                    sh = (alloc / (1.0 + C_BUY)) / px_in
                    cash -= alloc
                    v3_slots[s_idx] = {
                        "strat": info["strat"], "code6": info["code6"], "name": info["name"],
                        "m": m, "entry_idx": t, "v3_exit_idx": info["exit_idx"],
                        "cb": alloc, "sh": sh, "last_ac": px_in,
                        "pending_preempt": False, "preempt_reason": "",
                        "is_midhold_join": (not info["is_fresh_entry"]),
                    }

        # 3c. 09:35+ Intraday V22 signals fire AFTER 09:25 V3 buys (zero lookahead -> real T+1 lock if V3 entered today!)
        if tr_v22 is not None and tr_v22["buy_hhmm"] > 925.0:
            v22_held_days += _handle_v22_trigger(tr_v22, at_925=False)

        # 4. EOD MTM valuation
        if v3_slots:
            v3_held_days += 1
            for p in v3_slots.values():
                m = p["m"]
                if np.isfinite(env.ac[t, m]) and env.ac[t, m] > 0:
                    p["last_ac"] = float(env.ac[t, m])
        end_eq = v22_eq if v22_pos is not None else (cash + sum(p["sh"] * p["last_ac"] for p in v3_slots.values()))
        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    # Close any open EOD position in trade log for accounting completeness
    for s_k, p in v3_slots.items():
        proc = p["sh"] * p["last_ac"] * (1.0 - C_SELL)
        v3_trades_log.append({
            "slot": s_k, "strat": p["strat"], "code6": p["code6"], "name": p["name"],
            "entry_date": env.cal[p["entry_idx"]], "exit_date": env.cal[T - 1],
            "hold_days": (T - 1) - p["entry_idx"], "is_midhold_join": p["is_midhold_join"],
            "ret_pct": round((proc / p["cb"] - 1.0) * 100.0, 2), "reason": "OPEN_EOD",
        })

    # Compute Opportunity Cost summary
    missed_rets = np.array([m["net_ret"] for m in missed_v22], dtype=np.float64) if missed_v22 else np.array([], dtype=np.float64)
    v3_rets = np.array([tr["ret_pct"] / 100.0 for tr in v3_trades_log], dtype=np.float64) if v3_trades_log else np.array([], dtype=np.float64)
    top_missed = sorted(missed_v22, key=lambda x: -x["net_ret"])[:5]

    return {
        "daily_ret": daily_ret,
        "v22_taken": len(v22_taken_ids),
        "v22_missed": len(missed_v22),
        "v22_held_days": v22_held_days,
        "v3_held_days": v3_held_days,
        "n_v3_trades": len(v3_trades_log),
        "v3_win_rate_pct": round(float((v3_rets > 0).mean() * 100.0), 2) if len(v3_rets) else 0.0,
        "v3_mean_ret_pct": round(float(v3_rets.mean() * 100.0), 2) if len(v3_rets) else 0.0,
        "v3_compound_mult": round(float(np.prod(1.0 + v3_rets)), 4) if len(v3_rets) else 1.0,
        "missed_v22_compound_mult": round(float(np.prod(1.0 + missed_rets)), 4) if len(missed_rets) else 1.0,
        "missed_v22_mean_pct": round(float(missed_rets.mean() * 100.0), 2) if len(missed_rets) else 0.0,
        "missed_v22_ge20_cnt": int((missed_rets >= 0.20).sum()) if len(missed_rets) else 0,
        "miss_reason_counts": pd.Series([m["miss_reason"] for m in missed_v22]).value_counts().to_dict() if missed_v22 else {},
        "top_missed_v22": [
            {"buy_date": m["buy_date"], "code": m["code6"], "name": m["name"], "strategy": m["strategy"],
             "net_ret_pct": round(m["net_ret"] * 100.0, 2), "miss_reason": m["miss_reason"]}
            for m in top_missed
        ],
        "v3_trades_log": v3_trades_log,
    }


def make_rebalanced_split(dr_a: np.ndarray, dr_b: np.ndarray, w_a: float, cal: list[str], mode: str) -> np.ndarray:
    """Combine two daily return streams under Daily, Monthly, Quarterly, or NoRebal split."""
    T = len(cal)
    w_b = 1.0 - w_a
    if mode == "Daily":
        return w_a * dr_a + w_b * dr_b
    out = np.zeros(T, dtype=np.float64)
    va, vb = w_a, w_b
    prev_tot = 1.0
    if mode == "Monthly":
        tags = [d[:7] for d in cal]
    elif mode == "Quarterly":
        tags = [f"{d[:4]}-Q{(int(d[5:7]) - 1) // 3 + 1}" for d in cal]
    else:
        tags = ["NONE"] * T
    for i in range(T):
        va *= (1.0 + dr_a[i])
        vb *= (1.0 + dr_b[i])
        tot = va + vb
        out[i] = tot / prev_tot - 1.0
        if mode != "NoRebal" and i + 1 < T and tags[i + 1] != tags[i]:
            va, vb = w_a * tot, w_b * tot
        prev_tot = tot
    return out
