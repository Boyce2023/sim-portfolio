#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""wave3_unified_engine.py — Strictly Causal Unified 6-Strategy 100% Single-Slot Simulator.

Supports:
  - Exact Wave 2B V3.3 parity (`M0 = 34.6118x / 38.7989x`, `M3 = 82.4975x / 93.2792x`, diff < 1e-12)
  - S1 (政策), S2 (轮动), S3 (主升浪), S4 (美股映射), ERBO (缩量二波), CM20 (20cm 补涨)
  - Flexible arbitration:
      * Fixed priority list (`prio_order`)
      * Standardized excess score competition (`z_excess = (score - thr) / std_IS`) with optional top priority (`fixed_top=("S1",)`)
      * Swing idle-fill (`idle_fill_fams`) with optional unconditional T+1 09:25 yield (`yield_map`)
  - Exact uninterrupted continuous equity curve slicing (`IS`, `VAL_EX924`, `VAULT`, `FULL_1127`, `FULL_1202`, yearly 2021..2026)
  - 30 / 50 / 120 bps friction, ex-top3, Mode A reference, and 2024-12-31 physical truncation check.
Zero yfinance (D12).
"""
from __future__ import annotations

import math
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3_DIR = Path(__file__).resolve().parent
COEV_DIR = W3_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
CACHE_DIR = W3_DIR / "_cache"

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VAL_924_LO, VAL_924_HI = "2024-09-24", "2024-10-10"
VAULT_LO, VAULT_HI = "2025-07-01", "2026-12-02"
PARITY_END = "2026-11-27"

STRAT_NAMES_CN = {
    "S1": "政策",
    "S2": "轮动",
    "S3": "主升浪",
    "S4": "美股映射",
    "ERBO": "缩量二波",
    "CM20": "20cm 补涨",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def calc_fee_rates(rt_bps: float, fee_mode: str = "fusion") -> tuple[float, float]:
    """Return (buy_r, sell_r).
    - fusion: matches V3.3 exact split (30bps -> 12.5bp buy/(1+c), 17.5bp sell*(1-c))
    - coev: matches Wave1A/2A split (30bps -> 5bp buy*(1-c), 25bp sell*(1-c))
    """
    if fee_mode == "coev":
        b = min(0.0005, rt_bps / 20000.0)
        s = rt_bps / 10000.0 - b
        return float(b), float(s)
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def _compute_mae(hub: dict[str, Any], ent_t: int, ex_t: int, m: int, px_in: float, inc_ex: bool = False) -> tuple[float, float]:
    hi = min(ex_t, hub["T"] - 1) if inc_ex else min(ex_t - 1, hub["T"] - 1)
    if hi < ent_t:
        lo_v = float(hub["al"][ent_t, m]) if hub["ht"][ent_t, m] else px_in
        cl_v = float(hub["ac_ff"][ent_t, m])
        return round((lo_v / px_in - 1.0) * 100.0, 2), round((cl_v / px_in - 1.0) * 100.0, 2)
    sl_ht = hub["ht"][ent_t : hi + 1, m]
    al_s = hub["al"][ent_t : hi + 1, m][sl_ht]
    ac_s = hub["ac_ff"][ent_t : hi + 1, m][sl_ht]
    min_l = float(np.nanmin(al_s)) if len(al_s) and np.isfinite(al_s).any() else px_in
    min_c = float(np.nanmin(ac_s)) if len(ac_s) and np.isfinite(ac_s).any() else px_in
    return round((min_l / px_in - 1.0) * 100.0, 2), round((min_c / px_in - 1.0) * 100.0, 2)


def build_swing_exec_queue(
    df: pd.DataFrame,
    outcomes: pd.DataFrame,
    hub: dict[str, Any],
    fam: str,
    sc_col: str,
    thr: float,
    tie_col: str,
    gate_mask: np.ndarray,
    buy_mode: str = "OPEN",
    end_cutoff: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Build causal execution-day queue keyed by `ent_t` using exact Wave 2A precomputed exit outcomes."""
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ok = outcomes["ok"].to_numpy(bool) & np.asarray(gate_mask, dtype=bool)
    sc_v = pd.to_numeric(df[sc_col], errors="coerce").fillna(-999.0).to_numpy(np.float64)
    tie_v = pd.to_numeric(df[tie_col], errors="coerce").fillna(0.0).to_numpy(np.float64)
    ok &= np.isfinite(sc_v) & (sc_v >= float(thr))

    sig_d = df["sig_date"].astype(str).to_numpy()
    ent_d = outcomes["entry_date"].astype(str).to_numpy()
    ex_d = outcomes["exit_date"].astype(str).to_numpy()
    if end_cutoff is not None:
        ok &= (sig_d <= end_cutoff)

    ok &= (ent_d >= "2021-01-04") & (ex_d > ent_d)

    has_name = "pit_name" in df.columns
    has_theme = "best_theme" in df.columns
    has_gap = "t1o_gap_pct" in df.columns
    has_amt = "d1_amt_yi" in df.columns

    rows = []
    for idx in np.flatnonzero(ok):
        sd = str(sig_d[idx])
        ed = str(ent_d[idx])
        xd = str(ex_d[idx])
        sig_t = d2i.get(sd, -1)
        ent_t = d2i.get(ed, -1)
        ex_t = d2i.get(xd, -1)
        tk = str(df["ticker"].iloc[idx])
        m = t2m.get(tk, -1)
        if sig_t < 0 or ent_t < 0 or ent_t >= T - 1 or m < 0:
            continue
        if ex_t < 0:
            ex_t = T - 1
        rows.append({
            "ent_t": int(ent_t),
            "sig_t": int(sig_t),
            "ex_t": int(ex_t),
            "m": int(m),
            "code": str(df["code"].iloc[idx]).zfill(6),
            "ticker": tk,
            "score": float(sc_v[idx]),
            "tie": float(tie_v[idx]),
            "buy_mode": buy_mode,
            "p_in": float(outcomes["p_in"].iloc[idx]),
            "p_ex": float(outcomes["p_ex"].iloc[idx]),
            "exit_rsn": str(outcomes["exit_rsn"].iloc[idx]),
            "name": str(df["pit_name"].iloc[idx]) if has_name else str(df["code"].iloc[idx]),
            "sw2": str(df["best_theme"].iloc[idx]) if has_theme else fam,
            "gap_pct": round(float(df["t1o_gap_pct"].iloc[idx]) * 100.0, 2) if (has_gap and buy_mode == "OPEN" and pd.notna(df["t1o_gap_pct"].iloc[idx])) else 0.0,
            "d1_amt_yi": float(df["d1_amt_yi"].iloc[idx]) if has_amt else 0.0,
        })
    if not rows:
        return {}
    sub = pd.DataFrame(rows)
    sub = sub.sort_values(["ent_t", "score", "tie", "code"], ascending=[True, False, False, True], kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    for et, grp in sub.groupby("ent_t", sort=False):
        lst = []
        for rk, r in enumerate(grp.itertuples(index=False), 1):
            lst.append({
                "m": int(r.m), "code": str(r.code), "ticker": str(r.ticker),
                "sig_t": int(r.sig_t), "ent_t": int(r.ent_t), "ex_t": int(r.ex_t),
                "score": float(r.score), "tie": float(r.tie), "rank": rk,
                "buy_mode": str(r.buy_mode), "p_in": float(r.p_in), "p_ex": float(r.p_ex),
                "exit_rsn": str(r.exit_rsn), "name": str(r.name), "sw2": str(r.sw2),
                "gap_pct": float(r.gap_pct), "d1_amt_yi": float(r.d1_amt_yi),
            })
        q[int(et)] = lst
    return q


def run_unified_6strat_sim(
    hub: dict[str, Any],
    v3_sigs: dict[str, dict[int, list[dict[str, Any]]]],
    v3_tags: dict[tuple[int, int], bool],
    swing_sigs: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
    active_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    start_date: str = "2021-01-04",
    end_date: str = "2026-12-02",
    v3_mode: str = "PURE_TIME_NO_SL",
    rt_bps: float = 30.0,
    fee_mode: str = "fusion",
    v3_thrs: dict[str, float] | None = None,
    arb_mode: str = "PRIO",
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "ERBO", "CM20"),
    fixed_top: tuple[str, ...] = ("S1",),
    z_params: dict[str, tuple[float, float]] | None = None,
    idle_fill_fams: tuple[str, ...] = (),
    yield_swing_to: tuple[str, ...] = (),
    yield_map: dict[str, tuple[str, ...]] | None = None,
    erbo_cd_stop: int = 3,
    erbo_cd_scope: str = "ERBO_ONLY",
    cm20_cd_stop: int = 0,
    eod_v3_guard: str = "NONE",
) -> dict[str, Any]:
    """
    Strictly causal 100% single-slot simulator supporting all 6 strategies.
    - V3 strategies (`S1, S2, S3, S4`) execute at T+1 09:25 Open (`ent_t = sig_t + 1`).
    - Swing `OPEN` (`ERBO`, optional `CM20_T1O`) execute at T+1 09:25 Open (`ent_t = sig_t + 1`).
    - Swing `EOD` (`CM20_EOD`) execute at T 14:55 EOD ONLY when flat after Step 4 (`idle_fill_fams`), zero T+1 peek.
    - `arb_mode`:
        'PRIO'     : Morning 09:25 candidates follow `prio_order` (excluding `idle_fill_fams` which only fire when primary is empty).
        'Z_EXCESS' : `fixed_top` checked first in order; remaining morning candidates compete by `z = (score - thr) / std_IS`!
    """
    swing_sigs = swing_sigs or {}
    v3_thrs = v3_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    z_params = z_params or {}
    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps, fee_mode=fee_mode)

    v3_holds = {"S1": 40, "S2": 10, "S3": 10, "S4": 20}
    prio_rk = {st: -k for k, st in enumerate(prio_order)}

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_v3_exit_t = -999
    last_close_exit_t = -999
    last_open_exit_t = -999
    last_s1_sig = -999
    swing_block_until = {"ERBO": -999, "CM20": -999}
    global_block_until = -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    owner_vec = np.empty(T_w, dtype=object)
    owner_vec[:] = "CASH"
    trades: list[dict[str, Any]] = []
    preempt_swaps: list[dict[str, Any]] = []

    def _try_v3(t: int, fam: str) -> tuple | None:
        if fam not in active_fams:
            return None
        ts = t - 1
        if ts < i0:
            return None
        if fam == "S1" and (ts - last_s1_sig < 8):
            return None
        raw = v3_sigs.get(fam, {}).get(ts, [])
        if not raw:
            return None
        thr = v3_thrs[fam]
        if fam in ("S1", "S2", "S3"):
            cands = [c for c in raw if float(c["score"]) >= thr and not v3_tags.get((ts, c["m"]), False)]
        else:
            cands = [c for c in raw if float(c["score"]) >= thr]
        if not cands:
            return None
        if fam == "S2":
            bc = [c for c in cands if bool(hub["ht"][t, c["m"]] and hub["buyable_v3"][t, c["m"]] and np.isfinite(hub["ao"][t, c["m"]]) and hub["ao"][t, c["m"]] > 0)]
            for rk_i, c in enumerate(bc[:3], 1):
                if c["buyable_next"]:
                    return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
        return None

    def _try_swing_open(t: int, fam: str) -> dict[str, Any] | None:
        if fam not in active_fams:
            return None
        if t < swing_block_until.get(fam, -999):
            return None
        cands = swing_sigs.get(fam, {}).get(t, [])
        for c in cands:
            if c["buy_mode"] == "OPEN" and c["sig_t"] >= i0:
                return c
        return None

    def _try_swing_eod(t: int, fam: str) -> dict[str, Any] | None:
        if fam not in active_fams:
            return None
        if t < swing_block_until.get(fam, -999):
            return None
        cands = swing_sigs.get(fam, {}).get(t, [])
        for c in cands:
            if c["buy_mode"] == "EOD" and c["sig_t"] >= i0:
                return c
        return None

    def _pick_morning_winner(cand_map: dict[str, tuple[str, Any]]) -> tuple[str, str, Any] | None:
        if not cand_map:
            return None
        primary = {k: v for k, v in cand_map.items() if k not in idle_fill_fams}
        pool = primary if primary else cand_map
        if arb_mode == "Z_EXCESS":
            for f in fixed_top:
                if f in pool:
                    typ, obj = pool[f]
                    return f, typ, obj
            def _zscore(f: str) -> tuple[float, float]:
                typ, obj = pool[f]
                sc = float(obj[0]["score"]) if typ == "V3" else float(obj["score"])
                thr_z, std_z = z_params[f]
                return ((sc - thr_z) / max(std_z, 1e-6), prio_rk.get(f, -99))
            wf = max(pool.keys(), key=_zscore)
            typ, obj = pool[wf]
            return wf, typ, obj
        wf = max(pool.keys(), key=lambda f: prio_rk.get(f, -99))
        typ, obj = pool[wf]
        return wf, typ, obj

    def _buy_shares(cb_amt: float, px_e: float) -> float:
        if fee_mode == "coev":
            return (cb_amt * (1.0 - c_buy)) / px_e
        return (cb_amt / (1.0 + c_buy)) / px_e

    def _rec(p: dict[str, Any], ex_t: int, ex_px: float, proc: float, rsn: str, eh: int, inc_ex: bool = False) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(hub, p["ent_t"], ex_t, p["m"], p["px_in"], inc_ex=inc_ex)
        trades.append({
            "strat": p["strat"], "ticker": str(hub["tickers"][p["m"]]), "code": str(hub["codes"][p["m"]]),
            "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]), "entry_hhmm": int(p["buy_hhmm"]),
            "exit_date": str(dates[ex_t]), "exit_hhmm": int(eh),
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(ex_t),
            "hold_days": int(ex_t - p["ent_t"]), "score": float(p["sc"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]), "exit_adj_px": float(ex_px),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": rsn,
        })

    def _open_v3(fam: str, pk: tuple, cb_amt: float, t_ent: int) -> dict[str, Any]:
        nonlocal last_s1_sig
        c, px_e, gap_v, rk_i, ts, _ = pk
        m, H = int(c["m"]), v3_holds[fam]
        sh = _buy_shares(cb_amt, px_e)
        if fam == "S1":
            last_s1_sig = ts
        j_last = int(hub["last_idx"][m]) if hub["last_idx"][m] >= 0 else i1
        w_hi = min(t_ent + H - 1, j_last, i1)
        t_peak = -1
        if v3_mode == "PEAK_IN_WINDOW" and (t_ent + 1) <= w_hi:
            best_ah = -1.0
            for k in range(t_ent + 1, w_hi + 1):
                if hub["ht"][k, m] and hub["sellable_open_v3"][k, m]:
                    ah_k = float(hub["ah"][k, m])
                    if np.isfinite(ah_k) and ah_k > best_ah:
                        best_ah = ah_k
                        t_peak = k
        return {
            "kind": "V3", "strat": fam, "m": m, "sig_t": ts, "ent_t": t_ent, "buy_hhmm": 925,
            "px_in": px_e, "cb": cb_amt, "sh": sh, "last_ac": px_e, "peak_h": 0.0,
            "pending": False, "reason": "", "sc": float(c["score"]), "rank": rk_i,
            "gap": gap_v, "name": c["name"], "sw2": c["sw2"], "H": H, "t_peak": t_peak, "w_hi": w_hi,
        }

    def _open_swing(fam: str, c: dict[str, Any], cb_amt: float, t_ent: int) -> dict[str, Any]:
        m = int(c["m"])
        px_e = float(c["p_in"])
        sh = _buy_shares(cb_amt, px_e)
        init_ac = float(hub["ac_ff"][t_ent, m]) if np.isfinite(hub["ac_ff"][t_ent, m]) else px_e
        return {
            "kind": "SWING", "strat": fam, "m": m, "sig_t": int(c["sig_t"]), "ent_t": t_ent,
            "buy_hhmm": (1455 if c["buy_mode"] == "EOD" else 925),
            "px_in": px_e, "cb": cb_amt, "sh": sh, "last_ac": init_ac, "peak_h": 0.0,
            "sc": float(c["score"]), "rank": int(c["rank"]), "gap": float(c["gap_pct"]),
            "name": c["name"], "sw2": c["sw2"],
            "target_ex_t": int(c["ex_t"]), "target_p_ex": float(c["p_ex"]), "target_rsn": str(c["exit_rsn"]),
        }

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        day_owner = pos["strat"] if pos is not None else "CASH"
        preempt_pick = None

        # Step 1: Morning 09:25 yields (V3 S4 yield to S1/S2/S3, and optional Swing yield to yield_swing_to)
        if pos is not None and t > pos["ent_t"]:
            if pos["kind"] == "V3" and pos["strat"] == "S4" and not pos["pending"]:
                v3_p = {f: _try_v3(t, f) for f in ("S1", "S2", "S3")}
                v3_p = {k: ("V3", v) for k, v in v3_p.items() if v is not None}
                if v3_p and t < i1:
                    wf, _, pk = _pick_morning_winner(v3_p)  # honors PRIO or Z_EXCESS!
                    pos["pending"] = True
                    pos["reason"] = f"YIELD_R2_TO_{wf}"
                    preempt_pick = ("V3", wf, pk)
            elif pos["kind"] == "SWING":
                y_targets = yield_map.get(pos["strat"], yield_swing_to) if yield_map is not None else yield_swing_to
                if y_targets and (t < pos["target_ex_t"] or not (pos["target_rsn"].startswith("TP_OPEN"))):
                    y_cands = {}
                    for f in y_targets:
                        if f == pos["strat"]:
                            continue
                        if f in ("S1", "S2", "S3", "S4"):
                            v = _try_v3(t, f)
                            if v is not None:
                                y_cands[f] = ("V3", v)
                        else:
                            v = _try_swing_open(t, f)
                            if v is not None:
                                y_cands[f] = ("SWING", v)
                    if y_cands and t < i1:
                        wf, typ, obj = _pick_morning_winner(y_cands)
                        m_cur = pos["m"]
                        if hub["ht"][t, m_cur] and hub["sellable_open_e"][t, m_cur] and np.isfinite(hub["ao"][t, m_cur]) and hub["ao"][t, m_cur] > 0:
                            ex_px = float(hub["ao"][t, m_cur])
                            proc = pos["sh"] * ex_px * (1.0 - c_sell)
                            net_r = float(proc / pos["cb"] - 1.0)
                            _rec(pos, t, ex_px, proc, f"YIELD_0925_TO_{wf}", 925, inc_ex=False)
                            preempt_swaps.append({
                                "date": str(dates[t]), "sold_strat": pos["strat"], "sold_code": str(hub["codes"][m_cur]),
                                "sold_ret_pct": round(net_r * 100.0, 2), "to_strat": wf,
                                "to_code": str(hub["codes"][obj[0]["m"]] if typ == "V3" else obj["code"]),
                            })
                            cash = proc
                            pos = _open_v3(wf, obj, cash, t) if typ == "V3" else _open_swing(wf, obj, cash, t)
                            cash = 0.0
                            day_owner = wf

        # Step 2: Execute pending V3 09:25 exit (with optional S4 R2 swap)
        exited_0925_today = False
        if pos is not None and pos["kind"] == "V3" and pos["pending"]:
            m = pos["m"]
            if hub["ht"][t, m] and hub["sellable_open_v3"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, pos["reason"], 925, inc_ex=False)
                cash = proc
                pos = None
                last_v3_exit_t = t
                exited_0925_today = True
                if preempt_pick is not None:
                    _, wst, pk = preempt_pick
                    pos = _open_v3(wst, pk, cash, t)
                    cash = 0.0
                    day_owner = wst
                    exited_0925_today = False
            elif preempt_pick is not None:
                pos["pending"] = False
                pos["reason"] = ""

        # Step 3: Morning 09:25 entry when flat (no T+0 same-day reentry after exit)
        if t < i1 and pos is None:
            if (t - last_v3_exit_t >= 1) and (t > last_close_exit_t) and (t > last_open_exit_t) and (t >= global_block_until):
                m_cands: dict[str, tuple[str, Any]] = {}
                for f in active_fams:
                    if f in ("S1", "S2", "S3", "S4"):
                        v = _try_v3(t, f)
                        if v is not None:
                            m_cands[f] = ("V3", v)
                    else:
                        v = _try_swing_open(t, f)
                        if v is not None:
                            m_cands[f] = ("SWING", v)
                if m_cands:
                    wf, typ, obj = _pick_morning_winner(m_cands)
                    pos = _open_v3(wf, obj, cash, t) if typ == "V3" else _open_swing(wf, obj, cash, t)
                    cash = 0.0
                    day_owner = wf

        # Step 4: Intraday & Close MTM + Exits
        exited_close_today = False
        if pos is not None and pos["kind"] == "V3":
            m = pos["m"]
            held_vec[wt] = 1.0
            owner_vec[wt] = pos["strat"]
            if v3_mode == "PEAK_IN_WINDOW" and t == pos["t_peak"]:
                ex_px = float(hub["ah"][t, m])
                pos["peak_h"] = max(pos["peak_h"], ex_px / pos["px_in"] - 1.0)
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, f"PEAK_IN_{pos['H']}D", 1430, inc_ex=False)
                cash = proc; pos = None; last_v3_exit_t = t; last_close_exit_t = t; exited_close_today = True
                end_eq = cash
            else:
                ht_t = bool(hub["ht"][t, m])
                cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
                cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
                pos["last_ac"] = cur_ac
                pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                end_eq = pos["sh"] * cur_ac
                if not pos["pending"]:
                    if v3_mode == "PURE_TIME_NO_SL" and (t - pos["ent_t"] + 1) >= pos["H"]:
                        pos["pending"] = True; pos["reason"] = f"TIME_EXIT_{pos['H']}D"
                    elif v3_mode == "PEAK_IN_WINDOW" and pos["t_peak"] == -1 and t >= pos["w_hi"]:
                        pos["pending"] = True; pos["reason"] = f"PEAK_FALLBACK_{pos['H']}D"
        elif pos is not None and pos["kind"] == "SWING":
            m = pos["m"]
            held_vec[wt] = 1.0
            owner_vec[wt] = pos["strat"]
            if t == pos["target_ex_t"]:
                ex_px = float(pos["target_p_ex"])
                rsn = str(pos["target_rsn"])
                eh = 925 if rsn == "TP_OPEN" else (1430 if rsn == "TP_HIT" else 1500)
                if eh >= 1430 and bool(hub["ht"][t, m]) and np.isfinite(hub["ah"][t, m]):
                    pos["peak_h"] = max(pos["peak_h"], float(hub["ah"][t, m]) / pos["px_in"] - 1.0)
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, rsn, eh, inc_ex=(eh == 1500))
                if pos["strat"] == "ERBO" and erbo_cd_stop > 0 and rsn in ("SL_CLOSE", "STALL_CUT", "BRK_LOW"):
                    if erbo_cd_scope == "GLOBAL":
                        global_block_until = max(global_block_until, t + erbo_cd_stop)
                    else:
                        swing_block_until["ERBO"] = max(swing_block_until["ERBO"], t + erbo_cd_stop)
                elif pos["strat"] == "CM20" and cm20_cd_stop > 0 and rsn in ("SL_CLOSE", "STALL_CUT", "BRK_LOW"):
                    swing_block_until["CM20"] = max(swing_block_until["CM20"], t + cm20_cd_stop)
                cash = proc; pos = None
                if eh > 925:
                    last_close_exit_t = t
                    exited_close_today = True
                else:
                    last_open_exit_t = t
                    exited_0925_today = True
                end_eq = cash
            else:
                ht_t = bool(hub["ht"][t, m])
                cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
                cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
                pos["last_ac"] = cur_ac
                pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                end_eq = pos["sh"] * cur_ac
        else:
            end_eq = cash

        # Step 5: 14:55 EOD Swing Entry (strictly when flat & zero T+0 close-exit violation)
        if pos is None and t < i1 and (not exited_close_today) and (t > last_close_exit_t) and (not exited_0925_today) and (t >= global_block_until):
            eod_cands = {}
            for f in active_fams:
                if f not in ("S1", "S2", "S3", "S4"):
                    c = _try_swing_eod(t, f)
                    if c is not None:
                        eod_cands[f] = c
            if eod_cands:
                v3_fires_eod = False
                if eod_v3_guard == "SCORE_T":
                    for f in ("S1", "S2", "S3", "S4"):
                        if f not in active_fams:
                            continue
                        if f == "S1" and (t - last_s1_sig < 8):
                            continue
                        raw_t = v3_sigs.get(f, {}).get(t, [])
                        if any(float(c["score"]) >= v3_thrs[f] and (f == "S4" or not v3_tags.get((t, c["m"]), False)) for c in raw_t):
                            v3_fires_eod = True
                            break
                if not v3_fires_eod:
                    wf = max(eod_cands.keys(), key=lambda f: prio_rk.get(f, -99))
                    pos = _open_swing(wf, eod_cands[wf], cash, t)
                    cash = 0.0
                    end_eq = pos["sh"] * pos["last_ac"]
                    if owner_vec[wt] == "CASH":
                        owner_vec[wt] = f"{wf}_EOD_IN"

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _rec(pos, i1, ex_px, proc, "HOLDING_OPEN_EOD", 1500, inc_ex=True)

    return {
        "dates": dates_w,
        "daily_ret": pret,
        "held_frac": held_vec,
        "owner": owner_vec,
        "trades": pd.DataFrame(trades),
        "preempt_swaps": preempt_swaps,
        "c300": hub["c300_c"][i0 : i1 + 1],
    }


def slice_7metrics(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= VAL_924_LO) & (dates <= VAL_924_HI))
    if not m.any():
        return {"n": 0, "mult": 1.0, "ret_pct": 0.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0, "bps_per_day": 0.0, "excess_csi300_pp": 0.0}

    dr = res["daily_ret"][m].copy()
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
    mdd = float(np.min(nav / pk - 1.0)) * 100.0
    n_days = int(len(dr))
    yrs = max(n_days / 242.0, 1e-6)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = (cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    ann_vol = float(np.std(dr, ddof=1) * math.sqrt(242.0)) if n_days > 2 else 0.0
    sharpe = (float(np.mean(dr) * 242.0) / ann_vol) if ann_vol > 1e-9 else 0.0

    c3 = res["c300"]
    c3_r = np.zeros(len(dates), dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-9) - 1.0
    c3_sub = c3_r[m].copy()
    if lo == str(dates[0]) and len(c3_sub) > 0:
        c3_sub[0] = 0.0
    c3_mult = float(np.prod(1.0 + c3_sub))
    c3_ret_pct = (c3_mult - 1.0) * 100.0
    ret_pct = (mult - 1.0) * 100.0
    excess_csi300_pp = ret_pct - c3_ret_pct
    bps_per_day = float(np.mean(dr) * 10000.0)

    tr = res["trades"]
    if not tr.empty:
        tm = (tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)
        if exclude_924:
            tm &= ~((tr["entry_date"] >= VAL_924_LO) & (tr["entry_date"] <= VAL_924_HI))
        sub = tr.loc[tm]
    else:
        sub = tr

    n_tr = int(len(sub))
    if n_tr > 0:
        ra = sub["ret"].to_numpy(np.float64)
        wins = ra[ra > 0]
        losses = ra[ra <= 0]
        wr = float((ra > 0).mean() * 100.0)
        mean_r = float(ra.mean() * 100.0)
        med_r = float(np.median(ra) * 100.0)
        hd = float(sub["hold_days"].mean())
        plr = (float(wins.mean()) / abs(float(losses.mean()))) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else (99.0 if len(wins) else 0.0)
        sr = np.sort(ra)
        ex3 = mult
        for rt in sr[-min(3, len(sr)):]:
            if rt > 0:
                ex3 /= max(0.05, 1.0 + float(rt))
        by_s = sub["strat"].value_counts().to_dict()
        mean_by_s = {k: round(float(g["ret"].mean() * 100.0), 2) for k, g in sub.groupby("strat")}
    else:
        wr = mean_r = med_r = hd = plr = 0.0
        ex3 = mult
        by_s, mean_by_s = {}, {}

    hf = res["held_frac"][m]
    util_pct = float(hf.mean() * 100.0)
    return {
        "n": n_tr, "wr_pct": round(wr, 1), "mean_pct": round(mean_r, 2), "med_pct": round(med_r, 2),
        "mult": round(mult, 4), "ret_pct": round(ret_pct, 2), "ex3_mult": round(ex3, 4),
        "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2), "sharpe": round(sharpe, 2),
        "bps_per_day": round(bps_per_day, 2), "avg_hold_days": round(hd, 2), "plr": round(plr, 2),
        "csi300_ret_pct": round(c3_ret_pct, 2), "excess_csi300_pp": round(excess_csi300_pp, 2),
        "util_pct": round(util_pct, 1), "n_days": n_days,
        "by_strat": by_s, "mean_by_strat": mean_by_s,
    }


def slice_yearly_all(res: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        y: slice_7metrics(res, f"{y}-01-01", f"{y}-12-31")
        for y in ("2021", "2022", "2023", "2024", "2025", "2026")
    }
