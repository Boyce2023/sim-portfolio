#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l43_sim_engine.py — Causal L4.3 simulator (A/B/C/D) & Entry+Exit Paired-Diff mirror.

Zero yfinance (D12). Zero code6 lottery. Zero same-day 09:25 switch (ent_t > prev_ex_t).
Zero fwd_* columns touched.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L43_DIR = Path(__file__).resolve().parent
if str(L43_DIR) not in sys.path:
    sys.path.insert(0, str(L43_DIR))

from l43_common import calc_fee_rates  # noqa: E402
from l41_sim_engine import build_l41_queue  # noqa: E402
from w10_sim_engine import _compute_mae, _eval_exit as _eval_exit_e0  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def prepare_ma5(px: dict[str, Any]) -> np.ndarray:
    """Precompute strictly causal trading-day MA5 on adjusted closes."""
    T, N = int(px["T"]), int(px["N"])
    ht, ac = px["ht"], px["ac_ff"]
    ma5 = np.full((T, N), np.nan, dtype=np.float32)
    for m in range(N):
        idx = np.flatnonzero(ht[:, m])
        if not len(idx):
            continue
        a = np.where(np.isfinite(ac[idx, m]) & (ac[idx, m] > 0), ac[idx, m], 0.0).astype(np.float64)
        cs = np.concatenate([[0.0], np.cumsum(a)])
        hi = np.arange(1, len(a) + 1)
        lo = np.maximum(0, hi - 5)
        ma5[idx, m] = ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)
    return ma5


def _eval_exit_l43(
    pos: dict[str, Any], t: int, px: dict[str, Any], ma5_arr: np.ndarray,
    ctx: dict[str, Any], max_sc_nonclx: np.ndarray, cfg: dict[str, Any],
) -> tuple[bool, str]:
    exit_mode = str(cfg.get("exit_mode", "e0"))
    if exit_mode == "e0":
        return _eval_exit_e0(pos, t, px, cfg)

    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb = pos["H_base"]
    ht_t = bool(px["ht"][t, m])
    cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
    cr = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cr)
    pk = pos["peak_close"]
    is_zt = bool(px["is_zt"][t, m])
    zt_ext = int(cfg.get("zt_ext_max", 3))

    use_b1 = bool(cfg.get("use_b1", False)) or exit_mode in ("b1_harvest", "b3_combo")
    use_b2 = bool(cfg.get("use_b2", False)) or exit_mode in ("b2_extend", "b3_combo")

    def _thick_trail() -> tuple[bool, str]:
        if cfg.get("ma5_harv", True) and (not is_zt) and age >= int(cfg.get("harv_min_age", 4)):
            ac5 = px["ac_ff"][max(0, t - 4) : t + 1, m]
            ma5_e0 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
            if pk >= float(cfg.get("harv_pk", 0.20)) and cr < pk - float(cfg.get("harv_dd", 0.09)) and cur_ac < ma5_e0 * 0.998:
                return True, "MA5_HARVEST"
        return False, ""

    def _b1_harvest() -> tuple[bool, str]:
        if not use_b1 or is_zt or age < int(cfg.get("b1_min_age", 4)) or cr < float(cfg.get("b1_min_ret", 0.08)):
            return False, ""
        sk = int(ctx["stock_sw2"][t, m])
        if sk < 0 or sk == ctx["unk_k"]:
            return False, ""
        clx = (float(ctx["ex10"][t, sk]) >= float(cfg.get("b1_ex10", 0.10))) and (float(ctx["amts"][t, sk]) >= float(cfg.get("b1_amts", 2.2)))
        inf_brk = (
            float(ctx["t1_info"][t, sk]) >= float(cfg.get("b1_t1i", 55.0))
            and float(ctx["bcn"][t, sk]) < 0.0
            and float(ctx["brk"][t, sk]) == 1.0
        )
        if clx or inf_brk:
            return True, "B1_CLIMAX_HARVEST"
        return False, ""

    def _c_switch() -> tuple[bool, str]:
        sw_sc = float(cfg.get("switch_sc", 0.0))
        if sw_sc <= 0.0 or is_zt or age < int(cfg.get("stag_min_age", 5)):
            return False, ""
        mr = float(cfg.get("stag_max_ret", 0.02))
        is_stag = (cr < mr) if bool(cfg.get("stag_strict_lt", True)) else (cr <= mr)
        if is_stag and float(max_sc_nonclx[t]) >= sw_sc:
            return True, "STAGNANT_SWITCH"
        return False, ""

    if not use_b2:
        if zt_ext > 0 and is_zt and age < hb + zt_ext:
            return False, ""
        for fn in (_thick_trail, _b1_harvest, _c_switch):
            hit, rsn = fn()
            if hit:
                return True, rsn
        if age >= hb:
            return True, f"TIME_EXIT_{hb}D"
        return False, ""

    # Health-extension mode (B2 / B3) preserving E0 clock unless healthy at H_base
    if not pos.get("b2_ext", False):
        if age < hb:
            if zt_ext > 0 and is_zt:
                return False, ""
            for fn in (_thick_trail, _b1_harvest, _c_switch):
                hit, rsn = fn()
                if hit:
                    return True, rsn
            return False, ""
        if age == hb:
            if not is_zt:
                for fn in (_thick_trail, _b1_harvest, _c_switch):
                    hit, rsn = fn()
                    if hit:
                        return True, rsn
            sk = int(ctx["stock_sw2"][t, m])
            healthy = (
                (sk >= 0 and sk != ctx["unk_k"])
                and (cr >= float(cfg.get("b2_min_ret", 0.05)))
                and (float(ctx["t4"][t, sk]) >= float(cfg.get("b2_t4", 65.0)))
                and (float(ctx["t2"][t, sk]) >= float(cfg.get("b2_t2", 60.0)))
                and (float(ctx["amts"][t, sk]) < float(cfg.get("b2_max_amts", 2.0)))
                and (float(ctx["bcn"][t, sk]) >= 0.0)
            )
            if healthy:
                pos["b2_ext"] = True
                return False, ""
            if zt_ext > 0 and is_zt and age < hb + zt_ext:
                return False, ""
            return True, f"TIME_EXIT_{hb}D"
        # age > hb via ZT-Ride without b2_ext
        for fn in (_thick_trail, _b1_harvest, _c_switch):
            hit, rsn = fn()
            if hit:
                return True, rsn
        if zt_ext > 0 and is_zt and age < hb + zt_ext:
            return False, ""
        return True, f"TIME_EXIT_{hb}D"

    # Inside active B2 extension (hb < age <= hb + max_ext)
    max_ext = int(cfg.get("b2_max_ext", 5))
    if age >= hb + max_ext:
        return True, f"B2_MAX_EXT_{max_ext}D"
    if is_zt:
        return False, ""
    for fn in (_thick_trail, _b1_harvest, _c_switch):
        hit, rsn = fn()
        if hit:
            return True, rsn
    sk = int(ctx["stock_sw2"][t, m])
    if sk >= 0 and sk != ctx["unk_k"]:
        if float(ctx["amts"][t, sk]) >= float(cfg.get("b2_stop_amts", 2.2)):
            return True, "B2_EXT_VOL_SURGE"
        if float(ctx["bcn"][t, sk]) < 0.0:
            return True, "B2_EXT_CORE_NEG"
    ma5_stk = float(ma5_arr[t, m]) if np.isfinite(ma5_arr[t, m]) else cur_ac
    if ht_t and cur_ac < ma5_stk:
        return True, "B2_EXT_MA5_BREAK"
    return False, ""


def run_l43_sim(
    px: dict[str, Any], queue: dict[int, list[dict[str, Any]]],
    ma5_arr: np.ndarray, ctx: dict[str, Any], max_sc_nonclx: np.ndarray,
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    exit_cfg: dict[str, Any] | None = None, exclude_924: bool = False,
    min_gap_pct: float | None = -2.0, max_gap_pct: float | None = 4.5,
) -> dict[str, Any]:
    """Causal single-slot 100% simulator with zero same-day 09:25 swaps."""
    exit_cfg = exit_cfg or {"exit_mode": "e0", "zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    cash, pos, last_exit_t = 1.0, None, -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    def _pick(t: int) -> dict[str, Any] | None:
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        for cand in queue.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < float(thr):
                continue
            if exclude_924 and ("2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10"):
                continue
            if max_gap_pct is not None and cand["gap_pct"] > max_gap_pct:
                continue
            if min_gap_pct is not None and cand["gap_pct"] < min_gap_pct:
                continue
            return cand
        return None

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else (pos["sh"] * pos["last_ac"]))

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
                    "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                })
                cash = proc; pos = None; last_exit_t = t

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            c = _pick(t)
            if c is not None:
                if c.get("tied_code6", False):
                    n_code6_ties += 1
                px_e = float(c["p_in"])
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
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
                trig, rsn = _eval_exit_l43(pos, t, px, ma5_arr, ctx, max_sc_nonclx, exit_cfg)
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn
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
            "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1],
        "n_code6_ties": n_code6_ties,
    }


def eval_single_signal_l43(
    px: dict[str, Any], ma5_arr: np.ndarray, ctx: dict[str, Any], max_sc_nonclx: np.ndarray,
    ent_ti: np.ndarray, jj: np.ndarray, h_base: np.ndarray, cfg: dict[str, Any], rt_bps: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = int(px["T"])
    c_buy, c_sell = calc_fee_rates(rt_bps)
    rets = np.full(len(ent_ti), np.nan, dtype=np.float64)
    holds = np.zeros(len(ent_ti), dtype=np.int32)
    reasons = np.empty(len(ent_ti), dtype=object)
    reasons[:] = ""
    ht, ao, ac_ff, so = px["ht"], px["ao"], px["ac_ff"], px["sellable_open"]
    for i in range(len(ent_ti)):
        et, m, hb = int(ent_ti[i]), int(jj[i]), int(h_base[i])
        if m < 0:
            rets[i] = 0.0; holds[i] = 0; reasons[i] = "ENTRY_VETO_CASH"
            continue
        if et >= T - 1 or not ht[et, m]:
            continue
        p_in = float(ao[et, m])
        if not np.isfinite(p_in) or p_in <= 0:
            continue
        pos = {"m": m, "ent_t": et, "px_in": p_in, "last_ac": p_in, "peak_close": 0.0, "b2_ext": False, "H_base": hb}
        pending, rsn, ex_px, ex_t = False, "", np.nan, T - 1
        for t in range(et, T):
            if pending and ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m]); ex_t = t; break
            ht_t = bool(ht[t, m])
            pos["last_ac"] = float(ac_ff[t, m]) if (ht_t and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            if not pending:
                trig, rsn_t = _eval_exit_l43(pos, t, px, ma5_arr, ctx, max_sc_nonclx, cfg)
                if trig:
                    pending = True; rsn = rsn_t
        if not np.isfinite(ex_px):
            ex_px = float(pos["last_ac"]); rsn = rsn or "EOD"; ex_t = T - 1
        rets[i] = (ex_px * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
        holds[i] = ex_t - et
        reasons[i] = rsn
    return rets, holds, reasons


def eval_paired_diff_l43(
    px: dict[str, Any], ma5_arr: np.ndarray, ctx: dict[str, Any],
    dates_s: np.ndarray, ent_old: np.ndarray, jj_old: np.ndarray, h_old: np.ndarray,
    ent_new: np.ndarray, jj_new: np.ndarray, h_new: np.ndarray,
    max_sc_old: np.ndarray, max_sc_new: np.ndarray,
    cfg_old: dict[str, Any], cfg_new: dict[str, Any], include_vault: bool = False,
) -> dict[str, Any]:
    r_old, hd_old, _ = eval_single_signal_l43(px, ma5_arr, ctx, max_sc_old, ent_old, jj_old, h_old, cfg_old)
    r_new, hd_new, rsn_new = eval_single_signal_l43(px, ma5_arr, ctx, max_sc_new, ent_new, jj_new, h_new, cfg_new)
    ok = np.isfinite(r_old) & np.isfinite(r_new)
    ds = dates_s[ok]; ro = r_old[ok]; rn = r_new[ok]
    ho = hd_old[ok]; hn = hd_new[ok]; diff = rn - ro

    def _stats(msk: np.ndarray) -> dict[str, Any]:
        if not msk.any():
            return {"n": 0, "n_chg": 0, "better": 0, "worse": 0, "chg_wr_pct": 0.0, "d_mean_pp": 0.0, "d_ex1_pp": 0.0, "p90_old_pct": 0.0, "p90_new_pct": 0.0, "q05_old_pct": 0.0, "q05_new_pct": 0.0, "hold_old": 0.0, "hold_new": 0.0}
        d_s = diff[msk]; o_s = ro[msk]; n_s = rn[msk]
        chg = np.abs(d_s) > 1e-6; n_chg = int(chg.sum())
        better = int((d_s[chg] > 0).sum()) if n_chg else 0
        worse = int((d_s[chg] < 0).sum()) if n_chg else 0
        ex1 = float(np.mean(np.sort(d_s)[:-1])) if len(d_s) > 1 else float(np.mean(d_s))
        return {
            "n": int(msk.sum()), "n_chg": n_chg, "better": better, "worse": worse,
            "chg_wr_pct": round(better / max(n_chg, 1) * 100.0, 2),
            "d_mean_pp": round(float(np.mean(d_s) * 100.0), 3),
            "d_ex1_pp": round(ex1 * 100.0, 3),
            "p90_old_pct": round(float(np.quantile(o_s, 0.90) * 100.0), 2),
            "p90_new_pct": round(float(np.quantile(n_s, 0.90) * 100.0), 2),
            "q05_old_pct": round(float(np.quantile(o_s, 0.05) * 100.0), 2),
            "q05_new_pct": round(float(np.quantile(n_s, 0.05) * 100.0), 2),
            "hold_old": round(float(np.mean(ho[msk])), 2),
            "hold_new": round(float(np.mean(hn[msk])), 2),
        }

    m_is = (ds >= "2021-01-04") & (ds <= "2023-12-31")
    m_val = (ds >= "2024-01-01") & (ds <= "2025-06-30") & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))
    res = {"is": _stats(m_is), "val_ex924": _stats(m_val), "iv": _stats(m_is | m_val)}
    if include_vault:
        m_vlt = (ds >= "2025-07-01") & (ds <= "2026-12-02")
        res["vault"] = _stats(m_vlt)
        res["new_reasons_vlt"] = pd.Series(rsn_new[ok][m_vlt]).value_counts().to_dict() if m_vlt.any() else {}
    res["new_reasons_iv"] = pd.Series(rsn_new[ok][m_is | m_val]).value_counts().to_dict()
    return res
