#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w10_sim_engine.py — Causal Single-Slot Simulator & Paired-Difference Exit Mirror for Wave 10.

Zero yfinance (D12). Zero code6 tiebreaks (explicitly counted & asserted == 0 for W10 models).
Zero same-day 09:25 switch (ent_t > prev ex_t). Supports branch-aware entry gaps, base holds,
and physical exits (ZT-Ride, Early-Cut, Thick-Trail, Climax-Exit), plus per-signal paired diff.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from w10_common import calc_fee_rates

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _compute_mae(px: dict[str, Any], ent_t: int, ex_t: int, m: int, px_in: float) -> tuple[float, float]:
    hi = min(ex_t - 1, px["T"] - 1)
    if hi < ent_t:
        lo_v = float(px["al"][ent_t, m]) if px["ht"][ent_t, m] else px_in
        cl_v = float(px["ac_ff"][ent_t, m])
        return round((lo_v / px_in - 1.0) * 100.0, 2), round((cl_v / px_in - 1.0) * 100.0, 2)
    sl_ht = px["ht"][ent_t : hi + 1, m]
    al_s = px["al"][ent_t : hi + 1, m][sl_ht]
    ac_s = px["ac_ff"][ent_t : hi + 1, m][sl_ht]
    min_l = float(np.nanmin(al_s)) if len(al_s) and np.isfinite(al_s).any() else px_in
    min_c = float(np.nanmin(ac_s)) if len(ac_s) and np.isfinite(ac_s).any() else px_in
    return round((min_l / px_in - 1.0) * 100.0, 2), round((min_c / px_in - 1.0) * 100.0, 2)


def _eval_exit(pos: dict[str, Any], t: int, px: dict[str, Any], exit_cfg: dict[str, Any]) -> tuple[bool, str]:
    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb = pos["H_base"]
    ht_t = bool(px["ht"][t, m])
    cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
    cr = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cr)
    pk = pos["peak_close"]
    is_zt = bool(px["is_zt"][t, m])

    # 1) ZT-Ride: limit-up continuation shield
    zt_ext = int(exit_cfg.get("zt_ext_max", 0))
    if zt_ext > 0 and is_zt and age < hb + zt_ext:
        return False, ""

    # 2) Early-Cut: early failed breakout cut in first 1-2 days
    ec_days = int(exit_cfg.get("early_cut_days", 0))
    ec_ret = float(exit_cfg.get("early_cut_ret", -0.06))
    if ec_days > 0 and (not is_zt) and age <= ec_days and cr <= -abs(ec_ret):
        # Require weak close (below open or near intraday low) if requested
        if exit_cfg.get("early_cut_weak", True):
            ao_t = float(px["ao"][t, m]) if (ht_t and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0) else cur_ac
            if cur_ac < ao_t * 0.995:
                return True, "EARLY_CUT"
        else:
            return True, "EARLY_CUT"

    # 3) Climax-Exit: high-volume distribution bar after rally (age >= 2)
    clx_mult = float(exit_cfg.get("climax_vol_mult", 0.0))
    if clx_mult > 0.0 and (not is_zt) and age >= int(exit_cfg.get("climax_min_age", 2)) and ht_t:
        t0_20 = max(0, t - 20)
        amt_prev = px["amt_yi"][t0_20:t, m]
        amt20 = float(np.nanmean(amt_prev)) if len(amt_prev) >= 5 else 0.0
        amt_t = float(px["amt_yi"][t, m])
        ah_t = float(px["ah"][t, m]) if np.isfinite(px["ah"][t, m]) else cur_ac
        al_t = float(px["al"][t, m]) if np.isfinite(px["al"][t, m]) else cur_ac
        ao_t = float(px["ao"][t, m]) if np.isfinite(px["ao"][t, m]) else cur_ac
        clv = (cur_ac - al_t) / max(ah_t - al_t, 1e-6) if ah_t > al_t + 1e-6 else 0.5
        if amt20 > 0.05 and amt_t >= clx_mult * amt20 and cur_ac < ao_t and clv < float(exit_cfg.get("climax_clv", 0.30)):
            return True, "CLIMAX_EXIT"

    # 4) Thick-Trail: dynamic trailing lock ONLY after thick unrealized profit
    fat_arm = exit_cfg.get("fat_arm", None)
    if fat_arm is not None and (not is_zt) and pk >= float(fat_arm):
        fat_keep = float(exit_cfg.get("fat_keep", 0.72))
        if cr <= pk * fat_keep:
            return True, "FAT_TRAIL"

    if exit_cfg.get("ma5_harv", False) and (not is_zt) and age >= int(exit_cfg.get("harv_min_age", 4)):
        t0_5 = max(0, t - 4)
        ac5 = px["ac_ff"][t0_5 : t + 1, m]
        ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
        harv_dd = float(exit_cfg.get("harv_dd", 0.06))
        if pk >= float(exit_cfg.get("harv_pk", 0.16)) and cr < pk - harv_dd and cur_ac < ma5 * 0.998:
            return True, "MA5_HARVEST"

    # Optional dead-money early release
    dead_age = exit_cfg.get("dead_age", None)
    if dead_age is not None and (not is_zt) and age >= int(dead_age) and cr < float(exit_cfg.get("dead_max_ret", -0.02)):
        t0_5 = max(0, t - 4)
        ac5 = px["ac_ff"][t0_5 : t + 1, m]
        ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
        if cur_ac < ma5 * 0.995:
            return True, "DEAD_RELEASE"

    if age >= hb:
        return True, f"TIME_EXIT_{hb}D"
    return False, ""


def build_w10_queue(
    df: pd.DataFrame,
    px: dict[str, Any],
    sc_arr: np.ndarray,
    thr: float,
    hold_arr: np.ndarray,
    branch_arr: np.ndarray,
    tie_arr: np.ndarray | None = None,
    res_cnt_arr: np.ndarray | None = None,
    end_cutoff: str | None = None,
    top_k: int = 8,
    use_code6_tie: bool = False,
) -> dict[int, list[dict[str, Any]]]:
    """Build deterministic causal candidate queue keyed by `ent_t = sig_t + 1`."""
    d2i, c2m, T = px["d2i"], px["c2m"], int(px["T"])
    sc = np.asarray(sc_arr, dtype=np.float64)
    m_ok = np.isfinite(sc) & (sc >= float(thr))
    if end_cutoff is not None:
        m_ok &= df["date"].astype(str).to_numpy() <= end_cutoff
    if not m_ok.any():
        return {}

    sub = pd.DataFrame({
        "date": df["date"].astype(str).to_numpy()[m_ok],
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy()[m_ok],
        "name": df["name"].astype(str).to_numpy()[m_ok] if "name" in df.columns else df["code6"].astype(str).to_numpy()[m_ok],
        "sw2": df["sw2"].astype(str).to_numpy()[m_ok] if "sw2" in df.columns else "未知",
        "w10_sc": sc[m_ok],
        "w10_tie": np.nan_to_num(np.asarray(tie_arr, dtype=np.float64)[m_ok], nan=0.0) if tie_arr is not None else sc[m_ok],
        "w10_hold": np.asarray(hold_arr, dtype=np.int16)[m_ok],
        "w10_br": np.asarray(branch_arr, dtype=object)[m_ok],
        "w10_res": np.asarray(res_cnt_arr, dtype=np.int16)[m_ok] if res_cnt_arr is not None else np.ones(int(m_ok.sum()), dtype=np.int16),
    })

    if use_code6_tie:
        sub = sub.sort_values(["date", "w10_sc", "code6"], ascending=[True, False, True], kind="mergesort")
    else:
        sub = sub.sort_values(["date", "w10_sc", "w10_tie", "code6"], ascending=[True, False, False, True], kind="mergesort")

    ao, ht, bo, pac = px["ao"], px["ht"], px["buyable_open"], px["pac"]
    q: dict[int, list[dict[str, Any]]] = {}

    for ds, grp in sub.groupby("date", sort=False):
        sig_t = d2i.get(str(ds), -1)
        ent_t = sig_t + 1
        if sig_t < 0 or ent_t >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        top_g = grp.head(top_k)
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
            # Check if candidate at rank rk tied with next candidate on BOTH score & tie
            tied_code6 = False
            if rk < len(scs_g):
                if abs(scs_g[rk - 1] - scs_g[rk]) <= 1e-9 and (use_code6_tie or abs(ties_g[rk - 1] - ties_g[rk]) <= 1e-9):
                    tied_code6 = True
            lst.append({
                "m": int(m), "code": c6, "sig_t": int(sig_t), "ent_t": int(ent_t),
                "branch": str(r.w10_br), "score": float(r.w10_sc), "tie": float(r.w10_tie),
                "res_cnt": int(r.w10_res), "rank": rk, "p_in": p_in, "gap_pct": gap_pct,
                "hold_days": int(r.w10_hold), "name": str(r.name), "sw2": str(r.sw2),
                "tied_code6": tied_code6,
            })
        if lst:
            q[int(ent_t)] = lst
    return q


def run_w10_sim(
    px: dict[str, Any],
    queue: dict[int, list[dict[str, Any]]],
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    thr: float = -1e9,
    exit_cfg: dict[str, Any] | None = None,
    exclude_924: bool = False,
    min_gap_pct: float | None = -2.0,
    max_gap_pct: float | None = 4.5,
    branch_gaps: dict[str, tuple[float | None, float | None]] | None = None,
    hold_mult: float = 1.0,
) -> dict[str, Any]:
    """Run strictly causal single-slot 100% backtest with branch-level gap & hold support."""
    exit_cfg = exit_cfg or {}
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
                hb = max(2, int(round(c["hold_days"] * hold_mult)))
                px_e = float(c["p_in"])
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": hb,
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
                trig, rsn = _eval_exit(pos, t, px, exit_cfg)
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


def eval_single_signal_exit(
    px: dict[str, Any], ent_ti: np.ndarray, jj: np.ndarray, h_base: np.ndarray,
    exit_cfg: dict[str, Any], rt_bps: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact causal exit return & trigger reason independently for every signal."""
    T = int(px["T"])
    c_buy, c_sell = calc_fee_rates(rt_bps)
    rets = np.full(len(ent_ti), np.nan, dtype=np.float64)
    reasons = np.empty(len(ent_ti), dtype=object)
    reasons[:] = ""
    ht, ao, ac_ff, so = px["ht"], px["ao"], px["ac_ff"], px["sellable_open"]
    for i in range(len(ent_ti)):
        et = int(ent_ti[i]); m = int(jj[i]); hb = int(h_base[i])
        if et >= T - 1 or not ht[et, m]:
            continue
        p_in = float(ao[et, m])
        if not np.isfinite(p_in) or p_in <= 0:
            continue
        pos = {"m": m, "ent_t": et, "px_in": p_in, "last_ac": p_in, "peak_close": 0.0, "H_base": hb}
        pending = False
        rsn = ""
        ex_px = np.nan
        for t in range(et, T):
            if pending:
                if ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                    ex_px = float(ao[t, m])
                    break
            ht_t = bool(ht[t, m])
            cur_ac = float(ac_ff[t, m]) if (ht_t and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            if not pending:
                trig, rsn_t = _eval_exit(pos, t, px, exit_cfg)
                if trig:
                    pending = True
                    rsn = rsn_t
        if not np.isfinite(ex_px):
            ex_px = float(pos["last_ac"])
            rsn = rsn or "EOD"
        rets[i] = (ex_px * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
        reasons[i] = rsn
    return rets, reasons


def eval_exit_paired_diff(
    px: dict[str, Any], dates_s: np.ndarray, ent_ti: np.ndarray, jj: np.ndarray,
    h_old: np.ndarray, cfg_old: dict[str, Any],
    h_new: np.ndarray, cfg_new: dict[str, Any],
) -> dict[str, Any]:
    """Paired-difference audit: Delta_i = r_new - r_old on IDENTICAL entry signal set."""
    r_old, rsn_old = eval_single_signal_exit(px, ent_ti, jj, h_old, cfg_old)
    r_new, rsn_new = eval_single_signal_exit(px, ent_ti, jj, h_new, cfg_new)
    ok = np.isfinite(r_old) & np.isfinite(r_new)
    ds = dates_s[ok]; ro = r_old[ok]; rn = r_new[ok]
    diff = rn - ro

    def _slice_stats(msk: np.ndarray) -> dict[str, Any]:
        if not msk.any():
            return {"n": 0, "n_chg": 0, "d_mean_pp": 0.0, "chg_wr_pct": 0.0}
        d_s = diff[msk]; o_s = ro[msk]; n_s = rn[msk]
        chg = np.abs(d_s) > 1e-6
        n_chg = int(chg.sum())
        better = int((d_s[chg] > 0).sum()) if n_chg else 0
        worse = int((d_s[chg] < 0).sum()) if n_chg else 0
        # Daily Equal Weight delta
        ew_o = pd.Series(o_s).groupby(ds[msk]).mean().mean() * 100.0
        ew_n = pd.Series(n_s).groupby(ds[msk]).mean().mean() * 100.0
        return {
            "n": int(msk.sum()), "n_chg": n_chg, "better": better, "worse": worse,
            "chg_wr_pct": round(better / max(n_chg, 1) * 100.0, 2),
            "d_mean_pp": round(float(np.mean(d_s) * 100.0), 3),
            "d_daily_ew_pp": round(float(ew_n - ew_o), 3),
            "q05_old_pct": round(float(np.quantile(o_s, 0.05) * 100.0), 2),
            "q05_new_pct": round(float(np.quantile(n_s, 0.05) * 100.0), 2),
            "min_old_pct": round(float(np.min(o_s) * 100.0), 2),
            "min_new_pct": round(float(np.min(n_s) * 100.0), 2),
        }

    m_is = (ds >= "2021-01-04") & (ds <= "2023-12-31")
    m_val = (ds >= "2024-01-01") & (ds <= "2025-06-30") & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))
    m_vlt = (ds >= "2025-07-01") & (ds <= "2026-12-02")
    return {
        "all": _slice_stats(np.ones(len(ds), dtype=bool)),
        "is": _slice_stats(m_is),
        "val_ex924": _slice_stats(m_val),
        "vault": _slice_stats(m_vlt),
        "new_reasons_vlt": pd.Series(rsn_new[ok][m_vlt]).value_counts().to_dict() if m_vlt.any() else {},
    }
