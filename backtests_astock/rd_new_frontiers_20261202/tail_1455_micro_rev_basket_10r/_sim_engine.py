#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strictly causal daily MTM multi-stock basket simulator (staggered tranches, rank buffers, asymmetric exits, deferred DT)."""
from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

PERIOD_SPECS: dict[str, tuple[str, str, str | None]] = {
    "IS_20_23": ("2020-08-24", "2023-12-31", None),
    "IS_21_23": ("2021-01-01", "2023-12-31", None),
    "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
    "VAL_ALL": ("2024-01-01", "2025-06-30", None),
    "VAULT": ("2025-07-01", "2026-12-01", None),
    "MODERN_5Y": ("2021-01-01", "2026-12-01", None),
    "MODERN_5Y_EX924": ("2021-01-01", "2026-12-01", "short"),
    "FULL_MODERN": ("2020-08-24", "2026-12-01", None),
    "FULL_MODERN_EX924": ("2020-08-24", "2026-12-01", "short"),
    "Y2020H2": ("2020-08-24", "2020-12-31", None),
    "Y2021": ("2021-01-01", "2021-12-31", None),
    "Y2022": ("2022-01-01", "2022-12-31", None),
    "Y2023": ("2023-01-01", "2023-12-31", None),
    "Y2024_EX924": ("2024-01-01", "2024-12-31", "short"),
    "Y2024_ALL": ("2024-01-01", "2024-12-31", None),
    "Y2025H1": ("2025-01-01", "2025-06-30", None),
    "Y2025": ("2025-01-01", "2025-12-31", None),
    "Y2026": ("2026-01-01", "2026-12-01", None),
}


def in_period_mask(dates: np.ndarray, spec: tuple[str, str, str | None]) -> np.ndarray:
    s_dt, e_dt, ex = spec
    m = (dates >= s_dt) & (dates <= e_dt)
    if ex == "short":
        m &= ~((dates >= "2024-09-24") & (dates <= "2024-10-10"))
    return m


def build_sell_masks(d: dict[str, Any]) -> dict[str, np.ndarray]:
    ht = d["has_trade"]
    ao, ah, al, ac = d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    oraw, dt_px, zt_px, qfq = d["open_raw"], d["dt_px"], d["zt_px"], d["qfq"]
    sell_open = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (oraw > dt_px + 0.005)
    sell_close = ht & (~d["is_dt"]) & np.isfinite(ac) & (ac > 0)
    zt_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)
    return {"sell_open": sell_open, "sell_close": sell_close, "zt_adj": zt_adj}


def simulate_basket_mtm(
    d: dict[str, Any],
    sm: dict[str, np.ndarray],
    score_mat: np.ndarray,
    elig_mat: np.ndarray,
    start_ti: int,
    end_ti: int,
    k_per_rebal: int = 8,
    hold_days: int = 2,
    rt_bps: float = 25.0,
    allow_buy: np.ndarray | None = None,
    force_exit: np.ndarray | None = None,
    tp_pct: float | None = None,
    sl_pct: float | None = None,
    ride_zt: bool = False,
    buffer_rank: int = 0,
    min_score: float = -1e9,
    min_hold_buf: int = 1,
    max_hold_buf: int = 5,
    mode: str = "tranche",  # "tranche" or "buffer"
    record_trades: bool = False,
) -> dict[str, Any]:
    """
    Strictly causal daily MTM simulator:
    - Entry at close(t) [14:55 proxy], only if elig_mat[t, j] & score[t, j] >= min_score.
    - Tranche mode: staggered `hold_days` tranches (`k_per_rebal` stocks per tranche, `k_per_rebal * hold_days` concurrent max).
      Wait: if `mode == 'buffer'`, total portfolio holds `k_per_rebal` slots total, rotating out any slot whose
      rank drops outside `buffer_rank` or `age >= max_hold_buf` or `tp/sl` hit, paying fee ONLY on net traded notional!
    - Cannot sell on entry day (T+1). Cannot sell at close if `~sell_close[t, j]` (deferred to first non-DT trading day).
    """
    ac, ao, ah, al, ht = d["adj_close"], d["adj_open"], d["adj_high"], d["adj_low"], d["has_trade"]
    sc, so, zt_a, is_zt = sm["sell_close"], sm["sell_open"], sm["zt_adj"], d["is_zt"]
    dates = d["dates"]
    c_half = rt_bps / 20000.0
    n_days = end_ti - start_ti + 1
    dr = np.zeros(n_days, dtype=np.float64)
    daily_to = np.zeros(n_days, dtype=np.float64)
    n_pos_daily = np.zeros(n_days, dtype=np.int32)

    # Pre-extract top candidates per day to keep simulation blazingly fast (<0.1s per full run!)
    top_n_keep = max(k_per_rebal * 3, buffer_rank + 10, 60)
    day_ranks: dict[int, dict[int, int]] = {}
    day_cands: dict[int, list[tuple[int, float]]] = {}
    for t in range(start_ti, end_ti + 1):
        if allow_buy is not None and not allow_buy[t]:
            day_cands[t] = []
            day_ranks[t] = {}
            continue
        idx = np.flatnonzero(elig_mat[t] & np.isfinite(score_mat[t]) & (score_mat[t] >= min_score))
        if len(idx) == 0:
            day_cands[t] = []
            day_ranks[t] = {}
            continue
        scs = score_mat[t, idx]
        # Deterministic tie-breaker: higher amount then lower j
        tie = np.where(np.isfinite(d["amt"][t, idx]), d["amt"][t, idx], 0.0) * 1e-16
        order = np.argsort(-(scs + tie), kind="mergesort")
        ordered = idx[order]
        day_cands[t] = [(int(j), float(score_mat[t, j])) for j in ordered[:top_n_keep]]
        if buffer_rank > 0:
            day_ranks[t] = {int(j): rk + 1 for rk, j in enumerate(ordered[: max(buffer_rank + 20, 80)])}
        else:
            day_ranks[t] = {}

    # Positions list: dict(j, sh, p_in, last_px, ent_ti, tgt_ex_ti, tranche, cb, sc_in)
    cash = 1.0
    positions: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    tot_slots = k_per_rebal * hold_days if mode == "tranche" else k_per_rebal

    for step, t in enumerate(range(start_ti, end_ti + 1)):
        prev_eq = cash + sum(p["sh"] * p["last_px"] for p in positions)
        traded_notional = 0.0

        # 1. Update prices & evaluate exits for positions with age >= 1
        kept: list[dict[str, Any]] = []
        ranks_t = day_ranks[t]
        f_exit = bool(force_exit[t]) if force_exit is not None else False
        for p in positions:
            j = p["j"]
            age = t - p["ent_ti"]
            cur_ac = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else p["last_px"]
            sold = False
            px_out = cur_ac
            rsn = ""

            if age >= 1:
                # Intraday TP check first (strictly causal)
                if tp_pct is not None and ht[t, j]:
                    tgt = p["p_in"] * (1.0 + tp_pct)
                    ao_v, ah_v, zt_v = float(ao[t, j]), float(ah[t, j]), float(zt_a[t, j])
                    if so[t, j] and np.isfinite(ao_v) and ao_v >= tgt:
                        sold, px_out, rsn = True, ao_v, "TP_OPEN"
                    elif np.isfinite(zt_v) and tgt <= zt_v + 1e-6 and np.isfinite(ah_v) and ah_v >= tgt * 1.003:
                        sold, px_out, rsn = True, tgt, "TP_INTRA"
                # Stop loss check at close
                if (not sold) and sl_pct is not None and cur_ac <= p["p_in"] * (1.0 - sl_pct) and sc[t, j]:
                    sold, px_out, rsn = True, cur_ac, "SL_CLOSE"
                # Force exit or time/buffer exit
                if not sold:
                    want_exit = f_exit
                    if not want_exit:
                        if mode == "tranche":
                            want_exit = t >= p["tgt_ex_ti"]
                        else:
                            rk = ranks_t.get(j, 999999)
                            want_exit = (age >= max_hold_buf) or (age >= min_hold_buf and rk > buffer_rank)
                    if want_exit:
                        if ride_zt and (not f_exit) and ht[t, j] and is_zt[t, j] and t < end_ti:
                            sold = False
                        elif sc[t, j]:
                            sold, px_out = True, cur_ac
                            rsn = "REGIME_EXIT" if f_exit else ("TIME_EXIT" if mode == "tranche" else ("MAX_HOLD" if age >= max_hold_buf else "BUF_OUT"))

            if sold:
                gross_val = p["sh"] * px_out
                proc = gross_val * (1.0 - c_half)
                cash += proc
                traded_notional += gross_val
                if record_trades:
                    trades.append({
                        "entry_date": str(dates[p["ent_ti"]]), "exit_date": str(dates[t]),
                        "code": str(d["codes"][j]), "j": int(j), "ent_ti": int(p["ent_ti"]), "ex_ti": int(t),
                        "hold_days": int(age), "score": float(p["sc_in"]), "exit_rsn": rsn,
                        "p_in_adj": float(p["p_in"]), "p_out_adj": float(px_out),
                        "gross_ret": float(px_out / p["p_in"] - 1.0),
                        "net_ret": float(proc / p["cb"] - 1.0),
                    })
            else:
                p["last_px"] = cur_ac
                kept.append(p)
        positions = kept

        # 2. Entry at t close (14:55 proxy) if t < end_ti and allowed
        if t < end_ti and (allow_buy is None or allow_buy[t]) and not f_exit:
            held_j = {p["j"] for p in positions}
            cands = [(j, sc_v) for (j, sc_v) in day_cands[t] if j not in held_j]
            cur_eq = cash + sum(p["sh"] * p["last_px"] for p in positions)
            if mode == "tranche":
                tr_id = t % hold_days
                tr_busy = sum(1 for p in positions if p["tranche"] == tr_id)
                n_need = max(0, k_per_rebal - tr_busy)
                picks = cands[:n_need]
                if picks and cash > 1e-9:
                    slot_budget = min(cash / len(picks), cur_eq / max(tot_slots, 1))
                    # Actually allocate available cash cleanly up to tranche share; if extra slots locked in DT, divide remaining slots conservatively
                    slot_budget = min(cash / max(n_need, 1), (cur_eq / hold_days) / k_per_rebal)
                    slot_budget = min(slot_budget, cash / len(picks))
                    for j, sc_v in picks:
                        p_in = float(ac[t, j])
                        if np.isfinite(p_in) and p_in > 0:
                            sh = (slot_budget / (1.0 + c_half)) / p_in
                            cash -= slot_budget
                            traded_notional += sh * p_in
                            positions.append({
                                "j": j, "sh": sh, "p_in": p_in, "last_px": p_in,
                                "ent_ti": t, "tgt_ex_ti": min(t + hold_days, end_ti),
                                "tranche": tr_id, "cb": slot_budget, "sc_in": sc_v,
                            })
            else:
                n_need = max(0, k_per_rebal - len(positions))
                picks = cands[:n_need]
                if picks and cash > 1e-9:
                    slot_budget = min(cash / max(n_need, 1), cur_eq / max(k_per_rebal, 1))
                    slot_budget = min(slot_budget, cash / len(picks))
                    for j, sc_v in picks:
                        p_in = float(ac[t, j])
                        if np.isfinite(p_in) and p_in > 0:
                            sh = (slot_budget / (1.0 + c_half)) / p_in
                            cash -= slot_budget
                            traded_notional += sh * p_in
                            positions.append({
                                "j": j, "sh": sh, "p_in": p_in, "last_px": p_in,
                                "ent_ti": t, "tgt_ex_ti": min(t + max_hold_buf, end_ti),
                                "tranche": 0, "cb": slot_budget, "sc_in": sc_v,
                            })

        end_eq = cash + sum(p["sh"] * p["last_px"] for p in positions)
        dr[step] = end_eq / max(prev_eq, 1e-12) - 1.0
        daily_to[step] = traded_notional / max(prev_eq, 1e-12) * 0.5  # one-way turnover ratio
        n_pos_daily[step] = len(positions)

    return {
        "dates": dates[start_ti : end_ti + 1],
        "dr": dr,
        "daily_to": daily_to,
        "n_pos_daily": n_pos_daily,
        "trades_df": pd.DataFrame(trades) if record_trades else pd.DataFrame(),
    }


def summarize_daily_returns(
    dates: np.ndarray,
    dr: np.ndarray,
    csi300_c: np.ndarray,
    period_names: tuple[str, ...],
    daily_to: np.ndarray | None = None,
    trades_df: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    csi_r = np.zeros(len(dates), dtype=np.float64)
    csi_r[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    out: dict[str, dict[str, Any]] = {}
    for pname in period_names:
        spec = PERIOD_SPECS[pname]
        m = in_period_mask(dates, spec)
        r = np.clip(dr[m], -0.99, 10.0)
        rc = csi_r[m]
        if len(r) < 2:
            out[pname] = {"days": 0}
            continue
        eq = np.cumprod(1.0 + r)
        mult = float(eq[-1])
        csi_mult = float(np.prod(1.0 + rc))
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        mdd = float(-np.min(eq / pk - 1.0))
        yrs = max(len(r) / 242.0, 0.05)
        cagr = float(mult ** (1.0 / yrs) - 1.0) if mult > 0 else -1.0
        csi_cagr = float(csi_mult ** (1.0 / yrs) - 1.0) if csi_mult > 0 else -1.0
        sd = float(np.std(r, ddof=1))
        sharpe = float((np.mean(r) / sd) * math.sqrt(242.0)) if sd > 1e-12 else 0.0
        calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)
        r_sorted = np.sort(r)
        ex3_mult = float(np.prod(1.0 + np.maximum(r_sorted[:-3], -0.99))) if len(r) > 3 else mult
        ex5_mult = float(np.prod(1.0 + np.maximum(r_sorted[:-5], -0.99))) if len(r) > 5 else mult
        ex3_cagr = float(ex3_mult ** (1.0 / yrs) - 1.0) if ex3_mult > 0 else -1.0
        d_wr = float((r > 0).mean() * 100.0)
        aw = float(r[r > 0].mean()) if (r > 0).any() else 0.0
        al = float(-r[r <= 0].mean()) if (r <= 0).any() else 0.0
        rec: dict[str, Any] = {
            "days": int(len(r)),
            "mult": round(mult, 4),
            "cagr_pct": round(cagr * 100.0, 2),
            "mdd_pct": round(mdd * 100.0, 2),
            "sharpe": round(sharpe, 3),
            "calmar": round(calmar, 2),
            "day_wr_pct": round(d_wr, 2),
            "day_plr": round(aw / al, 3) if al > 1e-9 else 99.0,
            "csi300_mult": round(csi_mult, 4),
            "csi300_cagr_pct": round(csi_cagr * 100.0, 2),
            "excess_cagr_pp": round((cagr - csi_cagr) * 100.0, 2),
            "excess_mult_pp": round((mult - csi_mult) * 100.0, 2),
            "ex3_mult": round(ex3_mult, 4),
            "ex3_cagr_pct": round(ex3_cagr * 100.0, 2),
            "ex5_mult": round(ex5_mult, 4),
        }
        if daily_to is not None:
            rec["avg_1w_to_pct"] = round(float(np.mean(daily_to[m]) * 100.0), 2)
        if trades_df is not None and not trades_df.empty:
            sub_t = trades_df[in_period_mask(trades_df["entry_date"].to_numpy(dtype=str), spec)]
            if len(sub_t) > 0:
                nr = sub_t["net_ret"].to_numpy(float)
                rec["n_trades"] = int(len(nr))
                rec["tr_wr_pct"] = round(float((nr > 0).mean() * 100.0), 2)
                rec["tr_mean_bps"] = round(float(nr.mean() * 10000.0), 1)
        out[pname] = rec
    return out
