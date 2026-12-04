#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l42_sim_engine.py — Strictly causal L4.2 exit simulator & Paired-Diff mirror.

Supports E0 (L4.1 B1 baseline), E1..E4 (MA/Divergence/Tiered/Sector trend exits),
Buwen physical breaks (E_SuddenCrash, E_NewMainline, E_Buwen_DualBreak), and E5 switch.
Zero yfinance (D12). Zero code6 tiebreaks. Zero same-day 09:25 switch (ent_t > prev_ex_t).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L42_DIR = Path(__file__).resolve().parent
if str(L42_DIR) not in sys.path:
    sys.path.insert(0, str(L42_DIR))

from l42_common import calc_fee_rates  # noqa: E402
from l41_sim_engine import build_l41_queue  # noqa: E402
from w10_sim_engine import _compute_mae, _eval_exit as _eval_exit_e0  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _roll_mean_1d(a: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(a, dtype=np.float64)])
    hi = np.arange(1, len(a) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def prepare_px_tech(px: dict[str, Any]) -> dict[str, np.ndarray]:
    """Precompute strictly causal trading-day MA5/MA10/MA20, ret_1d/ret_2d, amt_ma20."""
    T, N = int(px["T"]), int(px["N"])
    ht, ac, pac, amt = px["ht"], px["ac_ff"], px["pac"], px["amt_yi"]
    ma5 = np.full((T, N), np.nan, dtype=np.float32)
    ma10 = np.full((T, N), np.nan, dtype=np.float32)
    ma20 = np.full((T, N), np.nan, dtype=np.float32)
    ret1 = np.zeros((T, N), dtype=np.float32)
    ret2 = np.zeros((T, N), dtype=np.float32)
    amt20 = np.full((T, N), 0.1, dtype=np.float32)

    for m in range(N):
        idx = np.flatnonzero(ht[:, m])
        if not len(idx):
            continue
        a = np.where(np.isfinite(ac[idx, m]) & (ac[idx, m] > 0), ac[idx, m], 0.0).astype(np.float64)
        am = np.where(np.isfinite(amt[idx, m]) & (amt[idx, m] > 0), amt[idx, m], 0.0).astype(np.float64)
        ma5[idx, m] = _roll_mean_1d(a, 5)
        ma10[idx, m] = _roll_mean_1d(a, 10)
        ma20[idx, m] = _roll_mean_1d(a, 20)
        # Prior-20-day mean volume (shifted by 1 so today's spike doesn't inflate baseline)
        am_m = _roll_mean_1d(am, 20)
        amt20[idx[1:], m] = np.maximum(am_m[:-1], 0.05).astype(np.float32)
        p0 = np.where(np.isfinite(pac[idx, m]) & (pac[idx, m] > 0), pac[idx, m], np.nan)
        r1 = np.where(np.isfinite(p0), a / np.maximum(p0, 1e-9) - 1.0, 0.0)
        if len(a) > 1:
            r1[1:] = np.where(a[:-1] > 0, a[1:] / np.maximum(a[:-1], 1e-9) - 1.0, r1[1:])
        ret1[idx, m] = r1.astype(np.float32)
        if len(a) > 2:
            r2 = np.zeros_like(a)
            r2[1] = r1[1]
            r2[2:] = np.where(a[:-2] > 0, a[2:] / np.maximum(a[:-2], 1e-9) - 1.0, 0.0)
            ret2[idx, m] = r2.astype(np.float32)
    return {"ma5": ma5, "ma10": ma10, "ma20": ma20, "ret1": ret1, "ret2": ret2, "amt20": amt20}


def prepare_ext_siphon(ctx: dict[str, Any], df: pd.DataFrame | None = None, sc: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Precompute O(1) causal daily top-2 external SW2 and sorted SUB_THEME rankings."""
    T, K2, K_sub = ctx["T"], ctx["K2"], ctx["K_sub"]
    vk = np.flatnonzero(ctx["valid_k2"])
    sw2_t4 = ctx["sw2_t4"]
    top2_k = np.full((T, 2), -1, dtype=np.int16)
    top2_t4 = np.zeros((T, 2), dtype=np.float32)
    for t in range(T):
        vals = sw2_t4[t, vk]
        ord2 = vk[np.argsort(vals)[::-1][:2]]
        top2_k[t, : len(ord2)] = ord2
        top2_t4[t, : len(ord2)] = sw2_t4[t, ord2]

    sub_t4 = ctx["sub_t4"]
    sub_ord = np.argsort(sub_t4, axis=1)[:, ::-1][:, :12].astype(np.int16)

    b1_top_sc = np.zeros((T, 2), dtype=np.float32)
    b1_top_sw2 = np.full((T, 2), -1, dtype=np.int16)
    if df is not None and sc is not None:
        m_ok = np.isfinite(sc) & (sc >= 95.0)
        ti_a = df["sig_ti"].to_numpy(np.int32)[m_ok]
        jj_a = df["j"].to_numpy(np.int32)[m_ok]
        sc_a = sc[m_ok]
        by_t: dict[int, dict[int, float]] = {}
        for ti_v, j_v, s_v in zip(ti_a, jj_a, sc_a):
            if ti_v >= T:
                continue
            sk = int(ctx["stock_sw2"][ti_v, j_v])
            d_t = by_t.setdefault(int(ti_v), {})
            if s_v > d_t.get(sk, -1e9):
                d_t[sk] = float(s_v)
        for t, d_t in by_t.items():
            items = sorted(d_t.items(), key=lambda x: x[1], reverse=True)[:2]
            for r_i, (sk, s_v) in enumerate(items):
                b1_top_sw2[t, r_i] = sk
                b1_top_sc[t, r_i] = s_v
    return {
        "top2_k": top2_k, "top2_t4": top2_t4, "sub_ord": sub_ord,
        "b1_top_sc": b1_top_sc, "b1_top_sw2": b1_top_sw2,
    }


def _ext_mainline_vals(t: int, m: int, ctx: dict[str, Any], siph: dict[str, np.ndarray]) -> tuple[float, float, float, float]:
    sw_k = int(ctx["stock_sw2"][t, m])
    own_t4 = float(ctx["sw2_t4"][t, sw_k]) if sw_k >= 0 else 0.0
    ext_sw_t4 = float(siph["top2_t4"][t, 1] if siph["top2_k"][t, 0] == sw_k else siph["top2_t4"][t, 0])
    sm = ctx["sub_mask"][t, m]
    bms = ctx["sub_bit_masks"]
    ext_sb_t4 = 0.0
    for s_i in siph["sub_ord"][t]:
        if (sm & bms[s_i]) == 0:
            ext_sb_t4 = float(ctx["sub_t4"][t, s_i])
            break
    ext_b1 = float(siph["b1_top_sc"][t, 1] if siph["b1_top_sw2"][t, 0] == sw_k else siph["b1_top_sc"][t, 0])
    return own_t4, ext_sw_t4, ext_sb_t4, ext_b1


def _eval_exit_l42(
    pos: dict[str, Any], t: int, px: dict[str, Any],
    tech: dict[str, np.ndarray], ctx: dict[str, Any], siph: dict[str, np.ndarray], cfg: dict[str, Any],
) -> tuple[bool, str]:
    mode = str(cfg.get("mode", "e0"))
    if mode == "e0":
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

    ma5 = float(tech["ma5"][t, m]) if np.isfinite(tech["ma5"][t, m]) else cur_ac
    ma10 = float(tech["ma10"][t, m]) if np.isfinite(tech["ma10"][t, m]) else cur_ac
    ma20 = float(tech["ma20"][t, m]) if np.isfinite(tech["ma20"][t, m]) else cur_ac
    r1 = float(tech["ret1"][t, m]) if ht_t else 0.0
    r2 = float(tech["ret2"][t, m]) if ht_t else 0.0
    amt_r = float(px["amt_yi"][t, m] / max(float(tech["amt20"][t, m]), 0.05)) if ht_t else 1.0

    if ht_t:
        pos["consec_b10"] = (pos.get("consec_b10", 0) + 1) if (cur_ac < ma10) else 0

    obs_raw = int(cfg.get("obs_days", 0))
    obs_d = hb if obs_raw <= 0 else obs_raw
    launch_thr = float(cfg.get("launch_thr", 0.08))
    launch_ref = pk if cfg.get("launch_by_pk", True) else cr
    if age >= obs_d and not pos.get("obs_checked", False):
        pos["obs_checked"] = True
        pos["launched_at_obs"] = bool((launch_ref >= launch_thr and cr >= float(cfg.get("flat_cr", 0.03))) or (is_zt and cr > 0.0))

    def _no_launch() -> bool:
        return age >= obs_d and (not pos.get("launched_at_obs", False))

    max_hold = int(cfg.get("max_hold", 60))
    if age >= max_hold and not is_zt:
        return True, f"CAP_EXIT_{max_hold}D"
    if is_zt:
        return False, ""

    def _check_switch() -> tuple[bool, str]:
        sw_sc = float(cfg.get("stagnant_switch_sc", 0.0))
        if sw_sc > 0.0 and ht_t and age >= int(cfg.get("stag_min_age", 5)) and cr < float(cfg.get("stag_max_ret", 0.02)):
            _, _, _, ext_b1 = _ext_mainline_vals(t, m, ctx, siph)
            if ext_b1 >= sw_sc:
                return True, "STAGNANT_SWITCH"
        return False, ""

    if mode == "e1_ma":
        if _no_launch():
            return True, "FLAT_NO_LAUNCH"
        if age >= obs_d:
            mk = str(cfg.get("ma_key", "ma10"))
            cd = int(cfg.get("confirm_days", 1))
            if mk == "ma20" and ht_t and cur_ac < ma20:
                return True, "MA20_BREAK"
            if mk == "ma10" and ht_t and ((cd <= 1 and cur_ac < ma10) or (cd >= 2 and pos["consec_b10"] >= cd)):
                return True, f"MA10_{cd}D_BREAK"
        return _check_switch()

    if mode == "e2_div":
        if ht_t and age >= int(cfg.get("early_days", 5)) and cr <= float(cfg.get("early_max_ret", -0.05)) and cur_ac < ma10:
            return True, "WEAK_START_EXIT"
        if _no_launch():
            return True, "FLAT_NO_LAUNCH"
        if age >= obs_d:
            if ht_t and cur_ac < ma10:
                if (r1 <= float(cfg.get("sharp_r1", -0.05)) and amt_r >= float(cfg.get("vol_mult", 1.0))) or (cur_ac < ma10 * 0.96):
                    return True, "CONFIRMED_VOL_BREAK"
                if pos["consec_b10"] >= int(cfg.get("confirm_days", 2)):
                    return True, "MA10_2D_BREAK"
        return _check_switch()

    if mode == "e3_tiered":
        if _no_launch():
            return True, "FLAT_NO_LAUNCH"
        tier2_pk = float(cfg.get("tier2_pk", 0.25))
        if ht_t and pk >= tier2_pk and age >= int(cfg.get("tier2_min_age", 4)):
            if cur_ac < ma5 * 0.998 and cr < pk - float(cfg.get("tier2_dd", 0.04)):
                return True, "TIER2_MA5_BREAK"
        if ht_t and age >= obs_d and pk < tier2_pk and pos["consec_b10"] >= int(cfg.get("confirm_days", 1)):
            return True, "TIER1_MA10_BREAK"
        return _check_switch()

    if mode == "e4_sector":
        if _no_launch():
            return True, "FLAT_NO_LAUNCH"
        if age >= obs_d:
            sw_k = int(ctx["stock_sw2"][t, m])
            sec_ok = bool(ctx["sw2_above_ma10"][t, sw_k]) if sw_k >= 0 else True
            if ht_t and (not sec_ok) and cur_ac < ma5 * 0.998:
                return True, "SEC_WEAK_MA5_BREAK"
            if ht_t and sec_ok and pos["consec_b10"] >= int(cfg.get("confirm_days", 1)):
                return True, "SEC_OK_MA10_BREAK"
        return _check_switch()

    # Buwen capital-flow & crash modes (ZERO MAs!)
    use_crash = mode in ("buwen_crash", "buwen_dual")
    use_ml = mode in ("buwen_mainline", "buwen_dual")

    if use_crash and ht_t and age >= int(cfg.get("crash_min_age", 1)):
        c_r1 = float(cfg.get("crash_r1", -0.075))
        c_r2 = float(cfg.get("crash_r2", -0.115))
        cliff_dd = cfg.get("cliff_dd", None)
        if r1 <= c_r1 or r2 <= c_r2:
            return True, "SUDDEN_CRASH"
        if cliff_dd is not None and pk >= 0.15 and r1 <= -0.05 and cr <= pk - float(cliff_dd):
            return True, "CLIFF_CRASH"

    if use_ml and ht_t and age >= int(cfg.get("ml_min_age", 3)) and r1 < float(cfg.get("own_protect_r1", 0.03)):
        own_t4, ext_sw_t4, ext_sb_t4, ext_b1 = _ext_mainline_vals(t, m, ctx, siph)
        own_fade = float(cfg.get("own_fade_t4", 30.0))
        sw_hit = (ext_sw_t4 >= float(cfg.get("ext_t4_thr", 75.0))) and ((ext_sw_t4 - own_t4) >= float(cfg.get("t4_gap", 45.0))) and (own_t4 <= own_fade)
        sb_hit = (ext_sb_t4 >= float(cfg.get("ext_sb_thr", 999.0))) and (own_t4 <= own_fade)
        b1_hit = (ext_b1 >= float(cfg.get("ext_b1_thr", 999.0))) and (own_t4 <= own_fade)
        if sw_hit or sb_hit or b1_hit:
            return True, "NEW_MAINLINE_SIPHON"

    if bool(cfg.get("use_base_flat", True)) and _no_launch():
        return True, "FLAT_NO_LAUNCH"

    return _check_switch()


def run_l42_sim(
    px: dict[str, Any], queue: dict[int, list[dict[str, Any]]],
    tech: dict[str, np.ndarray], ctx: dict[str, Any], siph: dict[str, np.ndarray],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    exit_cfg: dict[str, Any] | None = None, exclude_924: bool = False,
    min_gap_pct: float | None = -2.0, max_gap_pct: float | None = 4.5,
) -> dict[str, Any]:
    """Causal single-slot 100% simulator supporting L4.2 trend/Buwen exit configs."""
    exit_cfg = exit_cfg or {"mode": "e0"}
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
                    "peak_h": 0.0, "peak_close": 0.0, "consec_b10": 0, "pending": False, "reason": "",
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
                trig, rsn = _eval_exit_l42(pos, t, px, tech, ctx, siph, exit_cfg)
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


def eval_single_signal_l42(
    px: dict[str, Any], tech: dict[str, np.ndarray], ctx: dict[str, Any], siph: dict[str, np.ndarray],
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
        et = int(ent_ti[i]); m = int(jj[i]); hb = int(h_base[i])
        if et >= T - 1 or not ht[et, m]:
            continue
        p_in = float(ao[et, m])
        if not np.isfinite(p_in) or p_in <= 0:
            continue
        pos = {"m": m, "ent_t": et, "px_in": p_in, "last_ac": p_in, "peak_close": 0.0, "consec_b10": 0, "H_base": hb}
        pending = False; rsn = ""; ex_px = np.nan; ex_t = T - 1
        for t in range(et, T):
            if pending and ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m]); ex_t = t; break
            ht_t = bool(ht[t, m])
            pos["last_ac"] = float(ac_ff[t, m]) if (ht_t and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            if not pending:
                trig, rsn_t = _eval_exit_l42(pos, t, px, tech, ctx, siph, cfg)
                if trig:
                    pending = True; rsn = rsn_t
        if not np.isfinite(ex_px):
            ex_px = float(pos["last_ac"]); rsn = rsn or "EOD"; ex_t = T - 1
        rets[i] = (ex_px * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
        holds[i] = ex_t - et
        reasons[i] = rsn
    return rets, holds, reasons


def eval_l42_paired_diff(
    px: dict[str, Any], tech: dict[str, np.ndarray], ctx: dict[str, Any], siph: dict[str, np.ndarray],
    dates_s: np.ndarray, ent_ti: np.ndarray, jj: np.ndarray, h_base: np.ndarray,
    cfg_old: dict[str, Any], cfg_new: dict[str, Any], include_vault: bool = False,
) -> dict[str, Any]:
    r_old, hd_old, _ = eval_single_signal_l42(px, tech, ctx, siph, ent_ti, jj, h_base, cfg_old)
    r_new, hd_new, rsn_new = eval_single_signal_l42(px, tech, ctx, siph, ent_ti, jj, h_base, cfg_new)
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
