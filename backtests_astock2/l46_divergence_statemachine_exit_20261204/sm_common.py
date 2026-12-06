#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""sm_common.py — Causal state-machine exit simulator, paired delta & MC50 engine."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FINAL_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204")
AUDIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_youzi_crash_exit_and_pol_audit_20261204")
for _p in (str(THIS_DIR), str(FINAL_DIR), str(AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l46_final_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, DATA_DIR, E0_EXIT,
    IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, build_final_context,
    build_l45_queue, calc_fee_rates, rss_mb, score_l41_scheme, slice_d15_metrics,
)
from audit_features import build_youzi_and_div_ctx  # noqa: E402
from audit_sim import _cnt_ex  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def compute_mae_span(px: dict[str, Any], ent_t: int, ex_t: int, m: int, px_in: float, at_close: bool) -> tuple[float, float]:
    hi = min(ex_t if at_close else ex_t - 1, px["T"] - 1)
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


def _div_flags(
    t: int, m: int, px: dict[str, Any], yctx: dict[str, Any], ex_cfg: dict[str, Any],
) -> tuple[bool, bool, bool, bool, float, float, float]:
    sw2_unk, sw2_idx = yctx["sw2_unk"], yctx["sw2_idx"]
    sk = int(sw2_idx[t, m])
    valid_sk = (sk >= 0) and (sk != sw2_unk)

    mkt_c2d = (
        ((float(yctx["mkt_prev5_adv"][t]) >= 0.52) or (float(yctx["mkt_prev5_ret"][t]) >= 0.015))
        and (float(yctx["mkt_amt_r20"][t]) >= float(ex_cfg.get("c2d_mkt_amt", 1.05)))
        and (float(yctx["mkt_adv"][t]) < float(ex_cfg.get("c2d_mkt_adv", 0.32)))
        and (
            (float(yctx["mkt_nuke_frac"][t]) >= float(ex_cfg.get("c2d_mkt_nuke", 0.10)))
            or (float(yctx["mkt_brk_rate"][t]) >= float(ex_cfg.get("c2d_mkt_brk", 0.35)))
        )
    )
    sec_c2d = False
    sec_rk5, sec_amt_r, sec_med = 0.5, 1.0, 0.0
    if valid_sk:
        sec_amt_r = float(yctx["sw2_amt_r20"][t, sk])
        sec_med = float(yctx["sw2_med_ret"][t, sk])
        sec_rk5 = float(yctx["sw2_rk5"][t, sk])
        sec_p5 = float(yctx["sw2_prev5_ret"][t, sk])
        sec_wash = float(yctx["sw2_wash_frac"][t, sk])
        sec_c2d = (
            (sec_p5 >= float(ex_cfg.get("c2d_sec_p5", 0.03)))
            and (sec_amt_r >= float(ex_cfg.get("c2d_sec_amt", 1.25)))
            and (sec_wash >= float(ex_cfg.get("c2d_sec_wash", 0.25)))
            and (sec_med <= float(ex_cfg.get("c2d_sec_med", -0.005)))
        )
    c_xc1 = _cnt_ex(yctx["cnt_sw2_xc1"], yctx["flag_xc1"], sw2_idx, sw2_unk, t, m)
    return mkt_c2d, sec_c2d, (c_xc1 > 0), valid_sk, sec_med, sec_rk5, sec_amt_r


def eval_sm_exit(
    pos: dict[str, Any], t: int, px: dict[str, Any], reg_dual: np.ndarray,
    yctx: dict[str, Any], ex_cfg: dict[str, Any],
) -> tuple[bool, str, str]:
    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb = pos["H_base"]
    br = pos.get("branch", "")
    h_eff = max(hb, int(ex_cfg.get("dyn_cap", 0))) if int(ex_cfg.get("dyn_cap", 0)) > 0 else hb
    if bool(ex_cfg.get("regime_cap20", False)) and br in ("SG", "US", "PB") and bool(reg_dual[pos["sig_t"]]):
        h_eff = max(hb, 20)

    ht_t = bool(px["ht"][t, m])
    cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
    ao_m = float(px["ao"][t, m]) if (ht_t and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0) else cur_ac
    cr = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cr)
    pk = pos["peak_close"]
    is_zt = bool(px["is_zt"][t, m])
    zt_ext = int(ex_cfg.get("zt_ext_max", 3))

    # ZT-Ride continuation shield (also clears pending div repair & arms climax if ZT post-div)
    if zt_ext > 0 and is_zt and age < h_eff + zt_ext:
        pos["div_pending"] = False
        pos["prev_div_day"] = False
        if bool(ex_cfg.get("use_climax", False)) and pos.get("saw_1st_div", False) and t > pos.get("first_div_t", 10**9):
            if cr >= float(ex_cfg.get("clx_min_cr", 0.05)):
                pos["clx_zt_armed"] = True
        return False, "", ""

    # E0 ThickTrail (disabled when ma5_harv=False for Buwen no-drawdown tests)
    if ex_cfg.get("ma5_harv", True) and (not is_zt) and age >= int(ex_cfg.get("harv_min_age", 4)):
        ac5 = px["ac_ff"][max(0, t - 4) : t + 1, m]
        ma5_e0 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
        if pk >= float(ex_cfg.get("harv_pk", 0.20)) and cr < pk - float(ex_cfg.get("harv_dd", 0.09)) and cur_ac < ma5_e0 * 0.998:
            return True, "open", "MA5_HARVEST"

    mkt_c2d, sec_c2d, has_xc1, valid_sk, sec_med, sec_rk5, sec_amt_r = _div_flags(t, m, px, yctx, ex_cfg)
    dsrc = str(ex_cfg.get("div_src", "comb"))
    raw_div = mkt_c2d if dsrc == "mkt" else (has_xc1 if dsrc == "xc1" else (mkt_c2d or sec_c2d or has_xc1))
    div_today = raw_div and (not is_zt) and (age >= 2)
    new_ep = div_today and (not pos.get("prev_div_day", False))

    # 1) Check yesterday's pending divergence repair at today's close
    if pos.get("div_pending", False) and age >= 2:
        pos["div_pending"] = False
        mkt_rep = float(yctx["mkt_med_ret"][t]) > 0.0
        sec_rep = valid_sk and (sec_med > 0.0)
        stk_rep = (cur_ac > float(pos["div_ac"])) or ((not bool(ex_cfg.get("strict_stk_rep", False))) and (cur_ac > ao_m))
        if not (is_zt or mkt_rep or sec_rep or stk_rep):
            timing = "open" if bool(ex_cfg.get("repair_exit_open", False)) else "close"
            return True, timing, f"DIV_FAIL_REPAIR_EP{pos.get('div_ep_cnt', 1)}"

    # 2) Post-1st-divergence Climax Harvest (sell into strength, not panic)
    if bool(ex_cfg.get("use_climax", False)) and (not is_zt) and age >= 2 and pos.get("saw_1st_div", False) and t > pos.get("first_div_t", 10**9):
        c_timing = "open" if bool(ex_cfg.get("clx_exit_open", False)) else "close"
        if pos.get("clx_zt_armed", False):
            return True, c_timing, "SM_CLIMAX_ZT_UNSEAL"
        amt_prev = px["amt_yi"][max(0, t - 20) : t, m]
        amt20 = float(np.nanmean(amt_prev)) if np.isfinite(amt_prev).any() else 0.0
        avm20 = float(px["amt_yi"][t, m]) / max(amt20, 1e-4) if (ht_t and amt20 > 1e-4) else 1.0
        ret_m = float(yctx["ret"][t, m]) if np.isfinite(yctx["ret"][t, m]) else 0.0
        clx_avm = float(ex_cfg.get("clx_avm_th", 1.50))
        hit_stk = (ret_m >= float(ex_cfg.get("clx_ret_th", 0.08))) and (avm20 >= clx_avm)
        hit_sec = (ret_m >= float(ex_cfg.get("clx_sec_ret", 0.06))) and (avm20 >= clx_avm) and (sec_rk5 >= 0.90) and (sec_amt_r >= 1.30)
        if (cr >= float(ex_cfg.get("clx_min_cr", 0.05))) and (hit_stk or hit_sec):
            return True, c_timing, "SM_CLIMAX_HARVEST"

    # 3) Record new divergence episode & arm exit if skip threshold exceeded
    if new_ep:
        pos["div_ep_cnt"] = pos.get("div_ep_cnt", 0) + 1
        ep = pos["div_ep_cnt"]
        if not pos.get("saw_1st_div", False):
            pos["saw_1st_div"] = True
            pos["first_div_t"] = t
        if bool(ex_cfg.get("regime_aware", False)):
            skip_n = int(ex_cfg.get("pol_skip", 0)) if br == "POL" else (int(ex_cfg.get("rot_skip", 1)) if br == "ROT" else int(ex_cfg.get("bull_skip", 2)))
        else:
            skip_n = int(ex_cfg.get("skip_first_n", 0))
        ex_div_mode = str(ex_cfg.get("exit_on_div_mode", "none"))
        if ep > skip_n:
            if ex_div_mode == "naive_open":
                pos["prev_div_day"] = div_today
                return True, "open", str(ex_cfg.get("naive_rsn", f"NAIVE_DIV_EP{ep}"))
            if ex_div_mode == "repair_check":
                pos["div_pending"] = True
                pos["div_ac"] = cur_ac

    pos["prev_div_day"] = div_today
    if age >= h_eff:
        return True, "open", f"TIME_EXIT_{h_eff}D"
    return False, "", ""


def run_sm_sim(
    px: dict[str, Any], queue: dict[int, list[dict[str, Any]]],
    reg_dual: np.ndarray, yctx: dict[str, Any],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    ex_cfg: dict[str, Any] | None = None, exclude_924: bool = True,
    min_gap_pct: float = -2.0, max_gap_pct: float = 4.5,
) -> dict[str, Any]:
    ex_cfg = ex_cfg or {"mode": "e0_base", **E0_EXIT}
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
            if cand["gap_pct"] > max_gap_pct or cand["gap_pct"] < min_gap_pct:
                continue
            return cand
        return None

    def _close_trade(t: int, ex_px: float, hhmm: int, rsn: str) -> float:
        nonlocal pos, cash, last_exit_t
        m = pos["m"]
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = compute_mae_span(px, pos["ent_t"], t, m, pos["px_in"], at_close=(hhmm == 1500))
        trades.append({
            "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[t]), "exit_hhmm": hhmm,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
            "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]),
            "res_cnt": int(pos["res_cnt"]), "pick_rank": int(pos["rank"]),
            "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": rsn,
        })
        cash = proc; pos = None; last_exit_t = t
        return proc

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else (pos["sh"] * pos["last_ac"]))

        if pos is not None and (pos["pending_open"] or pos["pending_close"]):
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                _close_trade(t, float(px["ao"][t, m]), 925, pos["reason"])

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            c = _pick(t)
            if c is not None:
                if c.get("tied_code6", False):
                    n_code6_ties += 1
                px_e = float(c["p_in"])
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending_open": False, "pending_close": False, "reason": "",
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

            if pos["pending_close"]:
                if (t > pos["ent_t"]) and ht_t and (not bool(px["is_dt"][t, m])) and np.isfinite(cur_ac) and cur_ac > 0:
                    end_eq = _close_trade(t, cur_ac, 1500, pos["reason"])
            elif not pos["pending_open"]:
                trig, timing, rsn = eval_sm_exit(pos, t, px, reg_dual, yctx, ex_cfg)
                if trig:
                    if timing == "close":
                        if (t > pos["ent_t"]) and ht_t and (not bool(px["is_dt"][t, m])) and np.isfinite(cur_ac) and cur_ac > 0:
                            end_eq = _close_trade(t, cur_ac, 1500, rsn)
                        else:
                            pos["pending_close"] = True; pos["reason"] = rsn
                    else:
                        pos["pending_open"] = True; pos["reason"] = rsn
        else:
            end_eq = cash
        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        _close_trade(i1, float(pos["last_ac"]), 1500, "HOLDING_OPEN_EOD")

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1], "n_code6_ties": n_code6_ties,
    }


def eval_single_trade_sm(
    px: dict[str, Any], reg_dual: np.ndarray, yctx: dict[str, Any],
    sig_t: int, ent_t: int, m: int, hb: int, branch: str, ex_cfg: dict[str, Any], rt_bps: float = 30.0,
) -> tuple[float, int, int, str]:
    T = int(px["T"])
    c_buy, c_sell = calc_fee_rates(rt_bps)
    ht, ao, ac_ff, so = px["ht"], px["ao"], px["ac_ff"], px["sellable_open"]
    if ent_t >= T - 1 or not ht[ent_t, m]:
        return np.nan, 0, 925, "INVALID"
    p_in = float(ao[ent_t, m])
    if not np.isfinite(p_in) or p_in <= 0:
        return np.nan, 0, 925, "INVALID"
    pos = {
        "m": m, "sig_t": sig_t, "ent_t": ent_t, "px_in": p_in, "last_ac": p_in,
        "peak_close": 0.0, "H_base": hb, "branch": branch,
    }
    pend_open, pend_close, rsn, ex_px, ex_t, ex_hhmm = False, False, "", np.nan, T - 1, 1500
    for t in range(ent_t, T):
        if (pend_open or pend_close) and ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
            ex_px = float(ao[t, m]); ex_t = t; ex_hhmm = 925; break
        ht_t = bool(ht[t, m])
        cur_ac = float(ac_ff[t, m]) if (ht_t and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
        pos["last_ac"] = cur_ac
        if pend_close:
            if (t > ent_t) and ht_t and (not bool(px["is_dt"][t, m])) and np.isfinite(cur_ac) and cur_ac > 0:
                ex_px = cur_ac; ex_t = t; ex_hhmm = 1500; break
        elif not pend_open:
            trig, timing, rsn_t = eval_sm_exit(pos, t, px, reg_dual, yctx, ex_cfg)
            if trig:
                rsn = rsn_t
                if timing == "close":
                    if (t > ent_t) and ht_t and (not bool(px["is_dt"][t, m])) and np.isfinite(cur_ac) and cur_ac > 0:
                        ex_px = cur_ac; ex_t = t; ex_hhmm = 1500; break
                    pend_close = True
                else:
                    pend_open = True
    if not np.isfinite(ex_px):
        ex_px = float(pos["last_ac"]); rsn = rsn or "HOLDING_OPEN_EOD"; ex_t = T - 1; ex_hhmm = 1500
    net_r = (ex_px * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
    return float(net_r), int(ex_t - ent_t), ex_hhmm, rsn


def eval_paired_sm_exit_only(
    px: dict[str, Any], reg_dual: np.ndarray, yctx: dict[str, Any],
    base_trades: pd.DataFrame, qd: dict[int, list[dict[str, Any]]], ex_cfg: dict[str, Any], rt_bps: float = 30.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare exit variant on IDENTICAL L4.6 E0 entry points (zero single-slot domino luck)."""
    hb_map = {"POL": 15, "US": 20, "SG": 10, "PB": 10, "ROT": 8}
    e0_cfg = {"mode": "e0_base", **E0_EXIT}
    rows = []
    for r in base_trades.itertuples(index=False):
        m = int(px["c2m"][str(r.code).zfill(6)])
        ent_t, sig_t = int(r.ent_t), int(r.sig_t)
        hb = next((int(c["hold_days"]) for c in qd.get(ent_t, []) if int(c["m"]) == m), hb_map.get(str(r.strat), 10))
        rb, hb_d, hh_b, rsn_b = eval_single_trade_sm(px, reg_dual, yctx, sig_t, ent_t, m, hb, str(r.strat), e0_cfg, rt_bps)
        rn, hn_d, hh_n, rsn_n = eval_single_trade_sm(px, reg_dual, yctx, sig_t, ent_t, m, hb, str(r.strat), ex_cfg, rt_bps)
        trig = (hn_d != hb_d) or (hh_n != hh_b) or (abs(rn - rb) > 1e-6)
        rows.append({
            "strat": str(r.strat), "code": str(r.code).zfill(6), "name": str(r.name), "sw2": str(r.sw2),
            "signal_date": str(r.signal_date), "entry_date": str(r.entry_date),
            "base_exit_date": str(px["dates"][min(ent_t + hb_d, px["T"] - 1)]),
            "new_exit_date": str(px["dates"][min(ent_t + hn_d, px["T"] - 1)]),
            "base_hold": hb_d, "new_hold": hn_d, "new_hhmm": hh_n,
            "base_ret_pct": round(rb * 100.0, 2), "new_ret_pct": round(rn * 100.0, 2),
            "delta_pp": round((rn - rb) * 100.0, 2),
            "triggered": bool(trig), "base_reason": rsn_b, "new_reason": rsn_n,
        })
    dfp = pd.DataFrame(rows)
    ed = dfp["entry_date"].to_numpy()

    def _sl(msk: np.ndarray) -> dict[str, Any]:
        sub = dfp.loc[msk]
        if sub.empty:
            return {"n": 0, "n_trig": 0, "trig_wr_pct": 0.0, "trig_mean_pp": 0.0, "all_mean_pp": 0.0}
        tr_s = sub[sub["triggered"]]
        n_tr = int(len(tr_s))
        wr = float((tr_s["delta_pp"] > 0).mean() * 100.0) if n_tr else 0.0
        tm = float(tr_s["delta_pp"].mean()) if n_tr else 0.0
        am = float(sub["delta_pp"].mean())
        return {"n": int(len(sub)), "n_trig": n_tr, "trig_wr_pct": round(wr, 1), "trig_mean_pp": round(tm, 2), "all_mean_pp": round(am, 2)}

    m_is = (ed >= IS_LO) & (ed <= IS_HI)
    m_val = (ed >= VAL_LO) & (ed <= VAL_HI) & (~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI)))
    m_vlt = (ed >= VLT_LO) & (ed <= VLT_HI)
    return {"full": _sl(np.ones(len(dfp), dtype=bool)), "is": _sl(m_is), "val": _sl(m_val), "vault": _sl(m_vlt)}, dfp


def eval_daily_ew_sm(
    px: dict[str, Any], reg_dual: np.ndarray, yctx: dict[str, Any],
    qd: dict[int, list[dict[str, Any]]], ex_cfg: dict[str, Any], rt_bps: float = 30.0,
) -> dict[str, Any]:
    dates = px["dates"]
    rows = []
    for ent_t in sorted(qd.keys()):
        ed = str(dates[ent_t])
        if CUTOFF_924_LO <= ed <= CUTOFF_924_HI:
            continue
        picked = None
        for c in qd[ent_t]:
            if float(c["score"]) >= 95.0 and -2.0 <= float(c["gap_pct"]) <= 4.5:
                sd = str(dates[int(c["sig_t"])])
                if not (CUTOFF_924_LO <= sd <= CUTOFF_924_HI):
                    picked = c; break
        if picked is None:
            continue
        rn, hn, _, _ = eval_single_trade_sm(
            px, reg_dual, yctx, int(picked["sig_t"]), ent_t, int(picked["m"]),
            int(picked["hold_days"]), str(picked["branch"]), ex_cfg, rt_bps,
        )
        if np.isfinite(rn):
            rows.append({"entry_date": ed, "ret": rn, "hold": hn})
    dfd = pd.DataFrame(rows)
    if dfd.empty:
        return {"full_n": 0, "full_mean_pct": 0.0, "is_mean_pct": 0.0, "val_mean_pct": 0.0, "vlt_mean_pct": 0.0}
    ed = dfd["entry_date"].to_numpy()
    def _m(lo: str, hi: str) -> float:
        s = dfd.loc[(ed >= lo) & (ed <= hi), "ret"]
        return round(float(s.mean() * 100.0), 3) if len(s) else 0.0
    return {
        "full_n": int(len(dfd)), "full_mean_pct": round(float(dfd["ret"].mean() * 100.0), 3),
        "is_mean_pct": _m(IS_LO, IS_HI), "val_mean_pct": _m(VAL_LO, VAL_HI), "vlt_mean_pct": _m(VLT_LO, VLT_HI),
    }


SM_PERTURB_KEYS = (
    "c2d_mkt_amt", "c2d_mkt_adv", "c2d_mkt_nuke", "c2d_mkt_brk",
    "c2d_sec_p5", "c2d_sec_amt", "c2d_sec_wash", "c2d_sec_med",
    "clx_ret_th", "clx_sec_ret", "clx_avm_th", "clx_min_cr",
)


def sample_sm_mults(rng: np.random.Generator) -> dict[str, float]:
    return {k: float(rng.uniform(0.9, 1.1)) for k in SM_PERTURB_KEYS}


def perturb_sm_cfg(ex_cfg: dict[str, Any], world: dict[str, Any], sm_mults: dict[str, float]) -> dict[str, Any]:
    out = dict(ex_cfg)
    mults = world["param_mults"]
    out["harv_pk"] = float(out.get("harv_pk", 0.20)) * mults["harv_pk"]
    out["harv_dd"] = float(out.get("harv_dd", 0.09)) * mults["harv_dd"]
    for k in SM_PERTURB_KEYS:
        if k in out:
            out[k] = float(out[k]) * sm_mults[k]
    return out
