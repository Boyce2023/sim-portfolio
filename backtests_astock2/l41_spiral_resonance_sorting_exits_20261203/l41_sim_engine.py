#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l41_sim_engine.py — Branch-aware causal single-slot simulator & Paired-Diff exit mirror for L4.1.

Zero yfinance (D12). Zero code6 lottery (explicitly asserted == 0).
Zero same-day 09:25 switch. Supports per-branch hold days and per-branch ThickTrail / ZT-Ride configs.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L41_DIR = Path(__file__).resolve().parent
if str(L41_DIR) not in sys.path:
    sys.path.insert(0, str(L41_DIR))

from l41_common import calc_fee_rates  # noqa: E402
from w10_sim_engine import _compute_mae, _eval_exit, build_w10_queue  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_l41_queue(
    df: pd.DataFrame,
    px: dict[str, Any],
    sc_arr: np.ndarray,
    thr: float,
    hold_arr: np.ndarray,
    branch_arr: np.ndarray,
    tie_arr: np.ndarray,
    res_cnt_arr: np.ndarray,
    tier_arr: np.ndarray | None = None,
    end_cutoff: str | None = None,
    top_k: int = 8,
    use_code6_tie: bool = False,
) -> dict[int, list[dict[str, Any]]]:
    """Causal candidate queue supporting optional discrete super-resonance tier sorting before score."""
    d2i, c2m, T = px["d2i"], px["c2m"], int(px["T"])
    sc = np.asarray(sc_arr, dtype=np.float64)
    m_ok = np.isfinite(sc) & (sc >= float(thr))
    if end_cutoff is not None:
        m_ok &= df["date"].astype(str).to_numpy() <= end_cutoff
    if not m_ok.any():
        return {}

    tier_v = np.asarray(tier_arr, dtype=np.int32)[m_ok] if tier_arr is not None else np.zeros(int(m_ok.sum()), dtype=np.int32)
    sub = pd.DataFrame({
        "date": df["date"].astype(str).to_numpy()[m_ok],
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy()[m_ok],
        "name": df["name"].astype(str).to_numpy()[m_ok] if "name" in df.columns else df["code6"].astype(str).to_numpy()[m_ok],
        "sw2": df["sw2"].astype(str).to_numpy()[m_ok] if "sw2" in df.columns else "未知",
        "w10_tier": tier_v,
        "w10_sc": sc[m_ok],
        "w10_tie": np.nan_to_num(np.asarray(tie_arr, dtype=np.float64)[m_ok], nan=0.0),
        "w10_hold": np.asarray(hold_arr, dtype=np.int16)[m_ok],
        "w10_br": np.asarray(branch_arr, dtype=object)[m_ok],
        "w10_res": np.asarray(res_cnt_arr, dtype=np.int16)[m_ok],
    })

    if use_code6_tie:
        sub = sub.sort_values(["date", "w10_sc", "code6"], ascending=[True, False, True], kind="mergesort")
    else:
        sub = sub.sort_values(
            ["date", "w10_tier", "w10_sc", "w10_tie", "code6"],
            ascending=[True, False, False, False, True],
            kind="mergesort",
        )

    ao, ht, bo, pac = px["ao"], px["ht"], px["buyable_open"], px["pac"]
    q: dict[int, list[dict[str, Any]]] = {}
    for ds, grp in sub.groupby("date", sort=False):
        sig_t = d2i.get(str(ds), -1)
        ent_t = sig_t + 1
        if sig_t < 0 or ent_t >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        top_g = grp.head(top_k)
        tiers_g = top_g["w10_tier"].to_numpy(np.int32)
        scs_g = top_g["w10_sc"].to_numpy(np.float64)
        ties_g = top_g["w10_tie"].to_numpy(np.float64)
        for rk, r in enumerate(top_g.itertuples(index=False), 1):
            c6 = str(r.code6).zfill(6)
            m = c2m.get(c6, -1)
            if m < 0 or not (bool(ht[ent_t, m]) and bool(bo[ent_t, m])):
                continue
            p_in = float(ao[ent_t, m])
            if not np.isfinite(p_in) or p_in <= 0:
                continue
            p_prev = float(pac[ent_t, m])
            gap_pct = round((p_in / p_prev - 1.0) * 100.0, 2) if (np.isfinite(p_prev) and p_prev > 0) else 0.0
            tied_code6 = False
            if rk < len(scs_g):
                if (
                    tiers_g[rk - 1] == tiers_g[rk]
                    and abs(scs_g[rk - 1] - scs_g[rk]) <= 1e-9
                    and (use_code6_tie or abs(ties_g[rk - 1] - ties_g[rk]) <= 1e-9)
                ):
                    tied_code6 = True
            lst.append({
                "m": int(m), "code": c6, "sig_t": int(sig_t), "ent_t": int(ent_t),
                "branch": str(r.w10_br), "score": float(r.w10_sc), "tie": float(r.w10_tie),
                "tier": int(r.w10_tier), "res_cnt": int(r.w10_res), "rank": rk,
                "p_in": p_in, "gap_pct": gap_pct, "hold_days": int(r.w10_hold),
                "name": str(r.name), "sw2": str(r.sw2), "tied_code6": tied_code6,
            })
        if lst:
            q[int(ent_t)] = lst
    return q


def run_l41_sim(
    px: dict[str, Any],
    queue: dict[int, list[dict[str, Any]]],
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    thr: float = -1e9,
    exit_cfg: dict[str, Any] | None = None,
    branch_exits: dict[str, dict[str, Any]] | None = None,
    exclude_924: bool = False,
    min_gap_pct: float | None = -2.0,
    max_gap_pct: float | None = 4.5,
    branch_gaps: dict[str, tuple[float | None, float | None]] | None = None,
    hold_mult: float = 1.0,
) -> dict[str, Any]:
    """Causal single-slot 100% simulator supporting per-branch exit configs."""
    exit_cfg = exit_cfg or {}
    branch_exits = branch_exits or {}
    branch_gaps = branch_gaps or {}
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    def _pick(t: int) -> dict[str, Any] | None:
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        for cand in queue.get(t, []):
            if cand["sig_t"] < i0:
                continue
            if exclude_924 and ("2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10"):
                continue
            if cand["score"] < float(thr):
                continue
            br = cand["branch"]
            mg_lo, mg_hi = branch_gaps.get(br, (min_gap_pct, max_gap_pct))
            if mg_hi is not None and cand["gap_pct"] > mg_hi:
                continue
            if mg_lo is not None and cand["gap_pct"] < mg_lo:
                continue
            return cand
        return None

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                mae_l, mae_c = _compute_mae(px, pos["ent_t"], t, m, pos["px_in"])
                trades.append({
                    "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
                    "exit_date": str(dates[t]), "exit_hhmm": 925,
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]),
                    "res_cnt": int(pos["res_cnt"]), "pick_rank": int(pos["rank"]),
                    "open_gap_pct": float(pos["gap"]),
                    "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                })
                cash = proc
                pos = None
                last_exit_t = t

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            c = _pick(t)
            if c is not None:
                if c.get("tied_code6", False):
                    n_code6_ties += 1
                br = c["branch"]
                bcfg = branch_exits.get(br, {})
                h_raw = int(bcfg.get("hold_days", c["hold_days"]))
                hb = max(2, int(round(h_raw * hold_mult)))
                px_e = float(c["p_in"])
                pos = {
                    "branch": br, "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": hb,
                    "ecfg": {**exit_cfg, **bcfg},
                }
                cash = 0.0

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
                trig, rsn = _eval_exit(pos, t, px, pos["ecfg"])
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(px, pos["ent_t"], i1, m, pos["px_in"])
        trades.append({
            "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[i1]), "exit_hhmm": 1500,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]),
            "res_cnt": int(pos["res_cnt"]), "pick_rank": int(pos["rank"]),
            "open_gap_pct": float(pos["gap"]),
            "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1],
        "n_code6_ties": n_code6_ties,
    }


def eval_paired_diff_subset(
    px: dict[str, Any], dates_s: np.ndarray, ent_ti: np.ndarray, jj: np.ndarray,
    h_old: np.ndarray, cfg_old: dict[str, Any],
    h_new: np.ndarray, cfg_new: dict[str, Any],
) -> dict[str, Any]:
    """Paired-difference audit returning IS, VAL_EX924, IV, ex1, chg_wr, and q05 shift."""
    from w10_sim_engine import eval_single_signal_exit
    r_old, rsn_old = eval_single_signal_exit(px, ent_ti, jj, h_old, cfg_old)
    r_new, rsn_new = eval_single_signal_exit(px, ent_ti, jj, h_new, cfg_new)
    ok = np.isfinite(r_old) & np.isfinite(r_new)
    ds = dates_s[ok]; ro = r_old[ok]; rn = r_new[ok]
    diff = rn - ro

    def _stats(msk: np.ndarray) -> dict[str, Any]:
        if not msk.any():
            return {"n": 0, "n_chg": 0, "better": 0, "worse": 0, "chg_wr_pct": 0.0, "d_mean_pp": 0.0, "d_ex1_pp": 0.0, "q05_old_pct": 0.0, "q05_new_pct": 0.0}
        d_s = diff[msk]; o_s = ro[msk]; n_s = rn[msk]
        chg = np.abs(d_s) > 1e-6
        n_chg = int(chg.sum())
        better = int((d_s[chg] > 0).sum()) if n_chg else 0
        worse = int((d_s[chg] < 0).sum()) if n_chg else 0
        ex1 = float(np.mean(np.sort(d_s)[:-1])) if len(d_s) > 1 else float(np.mean(d_s))
        return {
            "n": int(msk.sum()), "n_chg": n_chg, "better": better, "worse": worse,
            "chg_wr_pct": round(better / max(n_chg, 1) * 100.0, 2),
            "d_mean_pp": round(float(np.mean(d_s) * 100.0), 3),
            "d_ex1_pp": round(ex1 * 100.0, 3),
            "q05_old_pct": round(float(np.quantile(o_s, 0.05) * 100.0), 2),
            "q05_new_pct": round(float(np.quantile(n_s, 0.05) * 100.0), 2),
        }

    m_is = (ds >= "2021-01-04") & (ds <= "2023-12-31")
    m_val = (ds >= "2024-01-01") & (ds <= "2025-06-30") & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))
    m_iv = m_is | m_val
    m_vlt = (ds >= "2025-07-01") & (ds <= "2026-12-02")
    return {
        "is": _stats(m_is), "val_ex924": _stats(m_val), "iv": _stats(m_iv), "vault": _stats(m_vlt),
        "new_reasons_vlt": pd.Series(rsn_new[ok][m_vlt]).value_counts().to_dict() if m_vlt.any() else {},
    }
