#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""missed_and_slot_lib.py — Part A: Missed-while-holding audit & 1-Slot vs 2-Slot sim."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

UPG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207")
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
for _p in (str(UPG_DIR), str(US_SPLIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
from l43_sim_engine import _eval_exit_l43  # noqa: E402
from w10_sim_engine import _compute_mae  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def eval_standalone_signal_exact(
    ctx: dict[str, Any], cand: dict[str, Any], i1: int, rt_bps: float = 30.0,
) -> dict[str, Any]:
    """Run exact L4.7 E0_EXIT standalone simulation from cand['ent_t'] open up to i1."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    c_buy, c_sell = p2c.calc_fee_rates(rt_bps)
    m = int(cand["m"])
    ent_t = int(cand["ent_t"])
    px_in = float(cand["p_in"])
    cb = 1.0
    sh = (cb / (1.0 + c_buy)) / px_in
    pos: dict[str, Any] = {
        "branch": cand["branch"], "m": m, "sig_t": int(cand["sig_t"]), "ent_t": ent_t,
        "px_in": px_in, "cb": cb, "sh": sh, "last_ac": px_in,
        "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
        "sc": float(cand["score"]), "res_cnt": int(cand["res_cnt"]), "rank": int(cand["rank"]),
        "gap": float(cand["gap_pct"]), "name": cand["name"], "sw2": cand["sw2"],
        "H_base": int(cand["hold_days"]),
    }

    ex_t = i1
    ex_px = px_in
    rsn = "HOLDING_OPEN_EOD"
    for t in range(ent_t, i1 + 1):
        if t > ent_t and pos["pending"]:
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                ex_t = t
                rsn = pos["reason"]
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / cb - 1.0)
                mae_l, mae_c = _compute_mae(px, ent_t, ex_t, m, px_in)
                return {
                    "exit_date": str(dates[ex_t]), "ex_t": ex_t, "hold_days": int(ex_t - ent_t),
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": rsn,
                }
        ht_t = bool(px["ht"][t, m])
        cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
        cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
        pos["last_ac"] = cur_ac
        pos["peak_h"] = max(pos["peak_h"], cur_ah / px_in - 1.0)
        if t == i1:
            break
        if not pos["pending"]:
            trig, r_t = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, p2c.E0_EXIT)
            if trig:
                pos["pending"] = True
                pos["reason"] = r_t

    ex_px = float(pos["last_ac"])
    proc = pos["sh"] * ex_px * (1.0 - c_sell)
    net_r = float(proc / cb - 1.0)
    mae_l, mae_c = _compute_mae(px, ent_t, i1, m, px_in)
    return {
        "exit_date": str(dates[i1]), "ex_t": i1, "hold_days": int(i1 - ent_t),
        "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
        "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
        "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
    }


def collect_missed_signals(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    start_date: str, end_date: str, veto_fn: Callable[[dict[str, Any]], bool] | None,
    bought_trades: pd.DataFrame,
) -> pd.DataFrame:
    """Replay single-slot L4.7 and evaluate every missed #1 passing signal standalone."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    c_buy, c_sell = p2c.calc_fee_rates(30.0)

    # Map (entry_date, code) -> final bought trade metrics for held-position outcome join
    tr_lut = {
        (str(r.entry_date), str(r.code).zfill(6)): {
            "held_exit_date": str(r.exit_date),
            "held_final_ret_pct": float(r.ret_pct),
            "held_ended_winner": bool(float(r.ret) > 0.0),
            "held_exit_reason": str(r.exit_reason),
        }
        for r in bought_trades.itertuples(index=False)
    }

    def _pick(t: int) -> dict[str, Any] | None:
        if "2024-09-24" <= str(dates[t]) <= "2024-10-10":
            return None
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < 95.0:
                continue
            if "2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10":
                continue
            if cand["gap_pct"] > 4.5 or cand["gap_pct"] < -2.0:
                continue
            if veto_fn is not None and veto_fn(cand):
                return None
            return cand
        return None

    cash, pos, last_exit_t, last_tr_info = 1.0, None, -999, None
    rows: list[dict[str, Any]] = []
    last_kept_t: dict[str, int] = {}

    for t in range(i0, i1 + 1):
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                last_tr_info = {
                    "m": m, "code": str(px["codes"][m]).zfill(6), "name": pos["name"],
                    "branch": pos["branch"], "entry_date": str(dates[pos["ent_t"]]),
                    "ent_t": int(pos["ent_t"]), "unr_pct": round((ex_px / pos["px_in"] - 1.0) * 100.0, 2),
                }
                cash = proc; pos = None; last_exit_t = t

        if t < i1:
            if pos is None and (t - last_exit_t >= 1):
                c = _pick(t)
                if c is not None:
                    px_e = float(c["p_in"])
                    pos = {
                        "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                        "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                        "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                        "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                        "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
                    }
                    cash = 0.0
            else:
                c = _pick(t)
                if c is not None:
                    r30 = eval_standalone_signal_exact(ctx, c, i1, 30.0)
                    r120 = eval_standalone_signal_exact(ctx, c, i1, 120.0)
                    c6 = str(c["code"]).zfill(6)
                    is_dedup = (c6 not in last_kept_t) or ((t - last_kept_t[c6]) > 5)
                    if is_dedup:
                        last_kept_t[c6] = t
                    if pos is not None:
                        hc = str(px["codes"][pos["m"]]).zfill(6)
                        he = str(dates[pos["ent_t"]])
                        h_meta = tr_lut.get((he, hc), {})
                        blk = "HOLDING_PENDING_EXIT" if pos["pending"] else "HOLDING"
                        h_unr = round((pos["last_ac"] / pos["px_in"] - 1.0) * 100.0, 2)
                        h_info = {
                            "block_reason": blk, "same_as_held": int(c["m"]) == int(pos["m"]),
                            "held_code": hc, "held_name": pos["name"], "held_branch": pos["branch"],
                            "held_entry_date": he, "held_age_days": int(t - pos["ent_t"]),
                            "held_unrealized_ret_pct": h_unr, **h_meta,
                        }
                    else:
                        h_meta = tr_lut.get((last_tr_info["entry_date"], last_tr_info["code"]), {})
                        h_info = {
                            "block_reason": "COOLDOWN_1D", "same_as_held": int(c["m"]) == int(last_tr_info["m"]),
                            "held_code": last_tr_info["code"], "held_name": last_tr_info["name"],
                            "held_branch": last_tr_info["branch"], "held_entry_date": last_tr_info["entry_date"],
                            "held_age_days": int(t - last_tr_info["ent_t"]),
                            "held_unrealized_ret_pct": last_tr_info["unr_pct"], **h_meta,
                        }
                    rows.append({
                        "signal_date": str(dates[c["sig_t"]]), "entry_date": str(dates[t]),
                        "sig_t": int(c["sig_t"]), "ent_t": int(t),
                        "code": c6, "name": str(c["name"]), "sw2": str(c["sw2"]),
                        "strat": str(c["branch"]), "score": round(float(c["score"]), 2),
                        "tier": int(c.get("tier", 0)), "pick_rank": int(c["rank"]),
                        "open_gap_pct": float(c["gap_pct"]), "entry_adj_px": float(c["p_in"]),
                        "hold_days": r30["hold_days"], "exit_date": r30["exit_date"],
                        "exit_reason": r30["exit_reason"], "ret_pct": r30["ret_pct"],
                        "ret_30bps": round(r30["ret"], 6), "ret_120bps": round(r120["ret"], 6),
                        "ret_120bps_pct": r120["ret_pct"], "peak_held_pct": r30["peak_held_pct"],
                        "mae_low_pct": r30["mae_low_pct"], "dedup_5d": bool(is_dedup), **h_info,
                    })

        if pos is not None:
            m = pos["m"]
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            if not pos["pending"]:
                trig, rsn = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, p2c.E0_EXIT)
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn

    return pd.DataFrame(rows)


def _calc_group_stats(df: pd.DataFrame, tag: str, grp_type: str, grp_val: str) -> dict[str, Any]:
    if df.empty:
        return {
            "cohort": tag, "group_type": grp_type, "group": grp_val, "n": 0,
            "wr_30bps_pct": np.nan, "mean_30bps_pct": np.nan, "median_30bps_pct": np.nan,
            "pnl_ratio_30bps": np.nan, "wr_120bps_pct": np.nan, "mean_120bps_pct": np.nan,
            "mean_hold_days": np.nan, "mean_peak_pct": np.nan, "mean_mae_pct": np.nan,
        }
    r30 = df["ret_30bps"].to_numpy(np.float64) * 100.0
    r120 = df["ret_120bps"].to_numpy(np.float64) * 100.0
    pos = r30[r30 > 0]
    neg = r30[r30 < 0]
    pnl_r = float(np.mean(pos) / abs(np.mean(neg))) if (len(pos) and len(neg)) else (9.99 if len(pos) else 0.0)
    return {
        "cohort": tag, "group_type": grp_type, "group": grp_val, "n": int(len(df)),
        "wr_30bps_pct": round(float((r30 > 0).mean() * 100.0), 1),
        "mean_30bps_pct": round(float(np.mean(r30)), 2),
        "median_30bps_pct": round(float(np.median(r30)), 2),
        "pnl_ratio_30bps": round(pnl_r, 2),
        "wr_120bps_pct": round(float((r120 > 0).mean() * 100.0), 1),
        "mean_120bps_pct": round(float(np.mean(r120)), 2),
        "mean_hold_days": round(float(df["hold_days"].mean()), 1),
        "mean_peak_pct": round(float(df["peak_held_pct"].mean()), 2),
        "mean_mae_pct": round(float(df["mae_low_pct"].mean()), 2),
    }


def summarize_bought_vs_missed(bought_30: pd.DataFrame, bought_120: pd.DataFrame, missed_df: pd.DataFrame) -> pd.DataFrame:
    """Compare Bought vs Missed (Raw) vs Missed (Dedup 5d) across windows, branches, and holding state."""
    b = bought_30.copy()
    b["ret_30bps"] = b["ret"].astype(float)
    b["ret_120bps"] = bought_120["ret"].astype(float).to_numpy()
    m_raw = missed_df.copy()
    m_ded = missed_df[missed_df["dedup_5d"]].copy()

    rows: list[dict[str, Any]] = []
    cohorts = [("BOUGHT_82", b), ("MISSED_RAW", m_raw), ("MISSED_DEDUP5D", m_ded)]
    if not m_raw.empty:
        cohorts.extend([
            ("MISSED_RAW_EX_SAME", m_raw[~m_raw["same_as_held"]]),
            ("MISSED_DEDUP5D_EX_SAME", m_ded[~m_ded["same_as_held"]]),
        ])

    for cname, cdf in cohorts:
        for wname, lo in [("FULL_5Y", "2021-01-01"), ("RECENT_3Y", "2024-01-01"), ("OOS_15Y", "2025-07-01")]:
            rows.append(_calc_group_stats(cdf[cdf["entry_date"] >= lo], cname, "WINDOW", wname))
        for br in ["POL", "SG", "PB", "US", "ROT"]:
            rows.append(_calc_group_stats(cdf[cdf["strat"] == br], cname, "BRANCH", br))

    # Split missed signals by what we were holding at the time
    for cname, cdf in [("MISSED_RAW", m_raw), ("MISSED_DEDUP5D", m_ded)]:
        if cdf.empty:
            continue
        is_hold = cdf["block_reason"] != "COOLDOWN_1D"
        h_df = cdf[is_hold]
        rows.append(_calc_group_stats(h_df[h_df["held_branch"] == "ROT"], cname, "HELD_BRANCH", "HOLDING_ROT"))
        rows.append(_calc_group_stats(h_df[h_df["held_branch"] != "ROT"], cname, "HELD_BRANCH", "HOLDING_NON_ROT"))
        rows.append(_calc_group_stats(cdf[~is_hold], cname, "HELD_BRANCH", "COOLDOWN_1D"))
        rows.append(_calc_group_stats(h_df[h_df["held_ended_winner"] == True], cname, "HELD_OUTCOME", "HELD_ENDED_WINNER"))
        rows.append(_calc_group_stats(h_df[h_df["held_ended_winner"] == False], cname, "HELD_OUTCOME", "HELD_ENDED_LOSER"))
    return pd.DataFrame(rows)


def run_multi_slot_sim(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    start_date: str, end_date: str, rt_bps: float = 30.0, n_slots: int = 2,
    no_same_stock: bool = False, no_same_skip_to_next: bool = True,
    same_day_max_entries: int = 1, alloc_mode: str = "eq_cap",
    veto_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Causal 1-slot / 2-slot simulator with zero same-day 09:25 cash reuse."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = p2c.calc_fee_rates(rt_bps)

    slots: list[dict[str, Any] | None] = [None] * n_slots
    last_exit_t = [-999] * n_slots
    slot_cash = [1.0 / n_slots] * n_slots
    cash = 1.0
    held_vec = np.zeros(T_w, dtype=np.float64)
    slot_occ_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []

    def _pick_list(t: int, held_ms: set[int], k_max: int) -> list[dict[str, Any]]:
        if "2024-09-24" <= str(dates[t]) <= "2024-10-10":
            return []
        picked: list[dict[str, Any]] = []
        used_ms = set(held_ms)
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < 95.0:
                continue
            if "2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10":
                continue
            if cand["gap_pct"] > 4.5 or cand["gap_pct"] < -2.0:
                continue
            if veto_fn is not None and veto_fn(cand):
                if not picked:
                    return []
                continue
            cm = int(cand["m"])
            if no_same_stock and cm in used_ms:
                if not picked and not no_same_skip_to_next:
                    return []
                continue
            picked.append(cand)
            used_ms.add(cm)
            if len(picked) >= k_max:
                break
        return picked

    for wt, t in enumerate(range(i0, i1 + 1)):
        if alloc_mode == "ind_sub":
            prev_eq = 1.0 if wt == 0 else sum(
                (slot_cash[s] if slots[s] is None else slots[s]["sh"] * slots[s]["last_ac"])
                for s in range(n_slots)
            )
        else:
            prev_eq = 1.0 if wt == 0 else (cash + sum(
                p["sh"] * p["last_ac"] for p in slots if p is not None
            ))

        cash_before_sell = cash
        for s in range(n_slots):
            pos = slots[s]
            if pos is not None and pos["pending"]:
                m = pos["m"]
                if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                    ex_px = float(px["ao"][t, m])
                    proc = pos["sh"] * ex_px * (1.0 - c_sell)
                    net_r = float(proc / pos["cb"] - 1.0)
                    mae_l, mae_c = _compute_mae(px, pos["ent_t"], t, m, pos["px_in"])
                    trades.append({
                        "slot": s, "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
                        "name": pos["name"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                        "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]),
                        "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                        "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]),
                        "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                        "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                        "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                    })
                    if alloc_mode == "ind_sub":
                        slot_cash[s] = proc
                    else:
                        cash += proc
                    slots[s] = None
                    last_exit_t[s] = t

        if t < i1:
            free_slots = [s for s in range(n_slots) if slots[s] is None and (t - last_exit_t[s] >= 1)]
            if free_slots:
                held_ms = {int(p["m"]) for p in slots if p is not None}
                k_lim = min(len(free_slots), same_day_max_entries)
                cands = _pick_list(t, held_ms, k_lim)
                for s, c in zip(free_slots, cands):
                    if alloc_mode == "ind_sub":
                        alloc = slot_cash[s]
                        if alloc <= 1e-9:
                            continue
                        slot_cash[s] = 0.0
                    else:
                        alloc = min(cash_before_sell, prev_eq / n_slots)
                        if alloc <= 1e-9:
                            continue
                        cash_before_sell -= alloc
                        cash -= alloc
                    px_e = float(c["p_in"])
                    slots[s] = {
                        "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                        "px_in": px_e, "cb": alloc, "sh": (alloc / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                        "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                        "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                        "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
                    }

        pos_mv = 0.0
        n_occ = 0
        for s in range(n_slots):
            pos = slots[s]
            if pos is None:
                continue
            n_occ += 1
            m = pos["m"]
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            pos_mv += pos["sh"] * cur_ac
            if not pos["pending"]:
                trig, rsn = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, p2c.E0_EXIT)
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn

        cash_eq = sum(slot_cash[s] for s in range(n_slots) if slots[s] is None) if alloc_mode == "ind_sub" else cash
        end_eq = cash_eq + pos_mv
        held_vec[wt] = pos_mv / max(end_eq, 1e-12)
        slot_occ_vec[wt] = n_occ / float(n_slots)
        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    for s in range(n_slots):
        pos = slots[s]
        if pos is None:
            continue
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(px, pos["ent_t"], i1, m, pos["px_in"])
        trades.append({
            "slot": s, "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
            "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[i1]),
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    tr_df = pd.DataFrame(trades).sort_values(["entry_date", "slot"]).reset_index(drop=True) if trades else pd.DataFrame()
    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec, "slot_occ": slot_occ_vec,
        "trades": tr_df, "c300": px["c300_c"][i0 : i1 + 1],
    }


def eval_slot_variant(
    vid: str, ctx_f: dict[str, Any], qd_f: dict[int, list[dict[str, Any]]],
    ctx_t: dict[str, Any], qd_t: dict[int, list[dict[str, Any]]],
    veto_fn: Callable[[dict[str, Any]], bool], full_cut: str, trunc_cut: str, **sim_kw: Any,
) -> dict[str, Any]:
    r0 = run_multi_slot_sim(ctx_f, qd_f, c2.IS_LO, full_cut, rt_bps=30.0 * 0.0, veto_fn=veto_fn, **sim_kw)
    r30 = run_multi_slot_sim(ctx_f, qd_f, c2.IS_LO, full_cut, rt_bps=30.0, veto_fn=veto_fn, **sim_kw)
    r120 = run_multi_slot_sim(ctx_f, qd_f, c2.IS_LO, full_cut, rt_bps=120.0, veto_fn=veto_fn, **sim_kw)
    rt30 = run_multi_slot_sim(ctx_t, qd_t, c2.IS_LO, trunc_cut, rt_bps=30.0, veto_fn=veto_fn, **sim_kw)

    tf = r30["trades"][r30["trades"]["entry_date"] <= trunc_cut].reset_index(drop=True)
    tt = rt30["trades"].reset_index(drop=True)
    trunc_ok = (len(tf) == len(tt)) and all(
        (a.code == b.code and a.entry_date == b.entry_date and a.slot == b.slot and (
            (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
            or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
        ))
        for a, b in zip(tf.itertuples(index=False), tt.itertuples(index=False))
    )

    m5_0 = p2c.slice_d15_metrics(r0, c2.IS_LO, full_cut, True)
    m5_30 = p2c.slice_d15_metrics(r30, c2.IS_LO, full_cut, True)
    m5_120 = p2c.slice_d15_metrics(r120, c2.IS_LO, full_cut, True)
    m4_30 = p2c.slice_d15_metrics(r30, "2022-01-01", full_cut, True)
    m3_30 = p2c.slice_d15_metrics(r30, "2024-01-01", full_cut, True)
    mo_30 = p2c.slice_d15_metrics(r30, c2.VLT_LO, full_cut, True)
    mo_120 = p2c.slice_d15_metrics(r120, c2.VLT_LO, full_cut, True)
    return {
        "id": vid, "5Y_0bps": round(m5_0["mult"], 2), "5Y_30bps": round(m5_30["mult"], 2),
        "5Y_120bps": round(m5_120["mult"], 2), "4Y_30bps": round(m4_30["mult"], 2),
        "3Y_30bps": round(m3_30["mult"], 2), "OOS_30bps": round(mo_30["mult"], 2),
        "OOS_120bps": round(mo_120["mult"], 2), "OOS_MDD_pct": round(mo_30["mdd_pct"], 2),
        "OOS_Calmar": round(mo_30["calmar"], 2), "OOS_WR_pct": round(mo_30["wr_pct"], 1),
        "OOS_n": int(mo_30["n"]), "MDD_pct": round(m5_30["mdd_pct"], 2),
        "Calmar": round(m5_30["calmar"], 2), "WR_pct": round(m5_30["wr_pct"], 1),
        "n_trades": int(m5_30["n"]), "avg_cap_util_pct": round(m5_30["util_pct"], 1),
        "avg_slot_occ_pct": round(float(np.mean(r30["slot_occ"]) * 100.0), 1),
        "5Y_ex3": round(m5_30["ex3_mult"], 2), "5Y_ex300": round(m5_30["csi300_excess_pct"], 1),
        "trunc_ok": bool(trunc_ok),
    }
