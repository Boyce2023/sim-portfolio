#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rot_sim_engine.py — Causal scoring & single-slot simulator for L4.6 T10_Lean4_Spread ROT experiments."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FINAL_DIR = THIS_DIR.parent / "l46_final_synthesis_audit_20261204"
if str(FINAL_DIR) not in sys.path:
    sys.path.insert(0, str(FINAL_DIR))

from l46_final_common import (  # noqa: E402
    B1_SPEC, IS_LO, VLT_HI, build_l45_queue, calc_fee_rates, score_l41_scheme,
)
from l46_final_schemes import FROZEN_FINAL_SPECS, apply_final_scheme  # noqa: E402
from w10_sim_engine import _compute_mae, _eval_exit  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

NON_ROT_BRANCHES = frozenset({"SG", "US", "PB", "POL"})
BASE_T10_SPEC = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]


def get_rot_variants() -> dict[str, dict[str, Any]]:
    """Pre-registered L4.6 T10_Lean4_Spread ROT shorten/gate/yield variants."""
    return {
        "E0_BASE": {"label": "Frozen L4.6 T10_Lean4_Spread (ROT 8d)", "mode": "base"},
        "R1_ROT_Hold4d": {"label": "ROT base hold 4d (others untouched)", "mode": "hold", "rot_hold": 4},
        "R2_ROT_Hold5d": {"label": "ROT base hold 5d (others untouched)", "mode": "hold", "rot_hold": 5},
        "R3_ROT_Hold6d": {"label": "ROT base hold 6d (others untouched)", "mode": "hold", "rot_hold": 6},
        "R4_ROT_Drop": {"label": "Drop ROT branch completely", "mode": "drop_all"},
        "R5_ROT_NoBull": {"label": "Disable ROT when reg_dual == True", "mode": "drop_bull"},
        "R6_ROT_StagCut4d": {
            "label": "ROT max 8d, cut at age>=4 if cur_ret<=+2% (not ZT)",
            "mode": "stag_cut", "stag_age": 4, "stag_ret": 0.02,
        },
        "R7a_ROT_YieldNextDay_95": {
            "label": "Strict T+1 sell/T+2 buy: ROT(age>=2,ret<5%,!ZT) yields to SG/US/PB/POL>=95",
            "mode": "yield_next", "yield_min_age": 2, "yield_max_ret": 0.05, "yield_thr": 95.0,
        },
        "R7a_ROT_YieldNextDay_100": {
            "label": "Strict T+1 sell/T+2 buy: ROT(age>=2,ret<5%,!ZT) yields to SG/US/PB/POL>=100",
            "mode": "yield_next", "yield_min_age": 2, "yield_max_ret": 0.05, "yield_thr": 100.0,
        },
        "R7b_ROT_YieldSameDay_95": {
            "label": "Same-day 09:25 swap sensitivity (2x cost): ROT yields to SG/US/PB/POL>=95",
            "mode": "yield_same", "yield_min_age": 2, "yield_max_ret": 0.05, "yield_thr": 95.0,
        },
        "R7b_ROT_YieldSameDay_100": {
            "label": "Same-day 09:25 swap sensitivity (2x cost): ROT yields to SG/US/PB/POL>=100",
            "mode": "yield_same", "yield_min_age": 2, "yield_max_ret": 0.05, "yield_thr": 100.0,
        },
        "R8a_ROT_Thr100": {"label": "Raise ROT entry threshold 95 -> 100", "mode": "rot_thr", "rot_thr": 100.0},
        "R8b_ROT_Thr105": {"label": "Raise ROT entry threshold 95 -> 105", "mode": "rot_thr", "rot_thr": 105.0},
    }


def compute_nonrot_day_flags(
    ti: np.ndarray, sc: np.ndarray, br: np.ndarray, T: int, thr: float,
) -> np.ndarray:
    """Strictly causal day-t EOD flag: True if any SG/US/PB/POL row has score >= thr."""
    out = np.zeros(T, dtype=bool)
    is_np = (br == "SG") | (br == "US") | (br == "PB") | (br == "POL")
    m = np.isfinite(sc) & (sc >= float(thr)) & is_np & (ti >= 0) & (ti < T)
    if m.any():
        out[ti[m]] = True
    return out


def apply_rot_variant(
    ctx: dict[str, Any], sp_t10: dict[str, Any], vspec: dict[str, Any],
    base_applied: tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray] | None = None,
    thr_base: float = 95.0, dt: float = 0.0,
) -> dict[str, Any]:
    """Prepare score, tier, branch, hold arrays and causal non-ROT yield flags for one variant."""
    if base_applied is None:
        sc0, tier0, tk, br0, hd0 = apply_final_scheme(ctx, sp_t10)
    else:
        sc0, tier0, tk, br0, hd0 = base_applied

    sc = sc0.astype(np.float64, copy=True)
    tier = tier0.copy()
    br = br0.copy()
    hd = hd0.copy()
    mode = str(vspec["mode"])
    w2 = ctx["w2"]
    ti = w2["ti"]
    T = int(ctx["b"]["px"]["T"])

    if mode == "hold":
        rh = int(vspec["rot_hold"])
        hd = np.where(br == "ROT", np.int16(rh), hd)
    elif mode == "drop_all":
        sc = np.where(br == "ROT", np.float64(-1e9), sc)
    elif mode == "drop_bull":
        sc = np.where((br == "ROT") & w2["reg_dual"][ti], np.float64(-1e9), sc)
    elif mode == "rot_thr":
        r_thr = float(vspec["rot_thr"]) + float(dt)
        sc = np.where((br == "ROT") & (sc < r_thr), np.float64(-1e9), sc)

    yield_thr = float(vspec.get("yield_thr", 95.0)) + float(dt)
    np_flag = compute_nonrot_day_flags(ti, sc, br, T, yield_thr)
    return {
        "sc": sc, "tier": tier, "top_k": tk, "br": br, "hd": hd,
        "np_flag": np_flag, "thr_base": float(thr_base), "yield_thr": yield_thr,
    }


def run_rot_variant_sim(
    px: dict[str, Any],
    qd: dict[int, list[dict[str, Any]]],
    vspec: dict[str, Any],
    np_flag: np.ndarray,
    exit_cfg: dict[str, Any],
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    thr: float = 95.0,
    yield_thr: float = 95.0,
    exclude_924: bool = True,
    min_gap_pct: float = -2.0,
    max_gap_pct: float = 4.5,
) -> dict[str, Any]:
    """Causal single-slot simulator supporting ROT shorten, stag-cut, next-day yield & same-day swap."""
    mode = str(vspec["mode"])
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    stag_age = int(vspec.get("stag_age", 4))
    stag_ret = float(vspec.get("stag_ret", 0.02))
    y_age = int(vspec.get("yield_min_age", 2))
    y_ret = float(vspec.get("yield_max_ret", 0.05))

    cash, pos, last_exit_t = 1.0, None, -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    def _in_924(d_str: str) -> bool:
        return exclude_924 and ("2024-09-24" <= d_str <= "2024-10-10")

    def _pick(t: int, nonrot_only: bool = False, min_sc: float | None = None) -> dict[str, Any] | None:
        if _in_924(str(dates[t])):
            return None
        sc_floor = float(thr if min_sc is None else min_sc)
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < sc_floor:
                continue
            if _in_924(str(dates[cand["sig_t"]])):
                continue
            if cand["gap_pct"] > max_gap_pct or cand["gap_pct"] < min_gap_pct:
                continue
            if nonrot_only and cand["branch"] not in NON_ROT_BRANCHES:
                continue
            return cand
        return None

    def _close_trade(p: dict[str, Any], t_ex: int, ex_px: float, proc: float, rsn: str) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(px, p["ent_t"], t_ex, p["m"], p["px_in"])
        trades.append({
            "strat": p["branch"], "ticker": str(px["tickers"][p["m"]]), "code": str(px["codes"][p["m"]]),
            "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[t_ex]), "exit_hhmm": 925,
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(t_ex),
            "hold_days": int(t_ex - p["ent_t"]), "score": float(p["sc"]),
            "res_cnt": int(p["res_cnt"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": rsn,
        })

    def _open_pos(c: dict[str, Any], t_ent: int, cap: float) -> dict[str, Any]:
        nonlocal n_code6_ties
        if c.get("tied_code6", False):
            n_code6_ties += 1
        px_e = float(c["p_in"])
        return {
            "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t_ent,
            "px_in": px_e, "cb": cap, "sh": (cap / (1.0 + c_buy)) / px_e, "last_ac": px_e,
            "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
            "swap_pending": False, "swap_reason": "",
            "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
            "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
        }

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else (pos["sh"] * pos["last_ac"]))

        # 1. Execute unconditional pending exit at t open (strict T+1 sell; no same-day buy)
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _close_trade(pos, t, ex_px, proc, pos["reason"])
                cash = proc; pos = None; last_exit_t = t

        # 2. R7b ONLY: conditional same-day 09:25 swap if ROT sellable AND candidate in sweet spot [-2%, +4.5%]
        elif pos is not None and pos.get("swap_pending", False):
            m = pos["m"]
            if t < i1 and px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                cand_sw = _pick(t, nonrot_only=True, min_sc=yield_thr)
                if cand_sw is not None:
                    ex_px = float(px["ao"][t, m])
                    proc = pos["sh"] * ex_px * (1.0 - c_sell)
                    _close_trade(pos, t, ex_px, proc, pos["swap_reason"])
                    pos = _open_pos(cand_sw, t, proc)
                    cash = 0.0
                else:
                    pos["swap_pending"] = False
                    pos["swap_reason"] = ""
            else:
                pos["swap_pending"] = False
                pos["swap_reason"] = ""

        # 3. Standard flat entry on t open (requires t - last_exit_t >= 1 -> zero same-day swap)
        if t < i1 and pos is None and (t - last_exit_t >= 1):
            c = _pick(t)
            if c is not None:
                pos = _open_pos(c, t, cash)
                cash = 0.0

        # 4. Mark-to-market EOD & evaluate exit / ROT rules
        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac

            if not pos["pending"]:
                trig, rsn = _eval_exit(pos, t, px, exit_cfg)
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
                elif pos["branch"] == "ROT":
                    age = t - pos["ent_t"] + 1
                    cr = cur_ac / pos["px_in"] - 1.0
                    is_zt = bool(px["is_zt"][t, m])
                    if mode == "stag_cut":
                        if (not is_zt) and age >= stag_age and cr <= stag_ret:
                            pos["pending"] = True
                            pos["reason"] = "ROT_STAG_CUT_4D"
                    elif mode == "yield_next":
                        if (not is_zt) and age >= y_age and cr < y_ret and (not _in_924(str(dates[t]))) and bool(np_flag[t]):
                            pos["pending"] = True
                            pos["reason"] = f"ROT_YIELD_NEXT_{int(round(float(vspec['yield_thr'])))}"
                    elif mode == "yield_same":
                        if (not is_zt) and age >= y_age and cr < y_ret and (not _in_924(str(dates[t]))) and bool(np_flag[t]):
                            pos["swap_pending"] = True
                            pos["swap_reason"] = f"ROT_YIELD_SAME_{int(round(float(vspec['yield_thr'])))}"
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _close_trade(pos, i1, ex_px, proc, "HOLDING_OPEN_EOD")
        trades[-1]["exit_hhmm"] = 1500

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1],
        "n_code6_ties": n_code6_ties,
    }
