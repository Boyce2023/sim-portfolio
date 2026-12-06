#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_sim.py — Causal exit simulator, paired exit-only delta, daily-EW & MC50 engine."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FINAL_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204")
for _p in (str(THIS_DIR), str(FINAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l46_final_common import (  # noqa: E402
    CUTOFF_924_HI, CUTOFF_924_LO, E0_EXIT, IS_HI, IS_LO, VAL_HI, VAL_LO,
    VLT_HI, VLT_LO, calc_fee_rates,
)
from w10_sim_engine import _compute_mae  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _cnt_ex(cnt_mat: np.ndarray, flag_mat: np.ndarray, idx_mat: np.ndarray, unk_k: int, t: int, m: int) -> int:
    k = int(idx_mat[t, m])
    if k < 0 or k == unk_k:
        return 0
    return max(0, int(cnt_mat[t, k]) - (1 if bool(flag_mat[t, m]) else 0))


def eval_group_a_exit(
    pos: dict[str, Any], t: int, px: dict[str, Any], ma5_arr: np.ndarray,
    ctx43: dict[str, Any], yctx: dict[str, Any], ex_cfg: dict[str, Any],
) -> tuple[bool, str]:
    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb = pos["H_base"]
    br = pos.get("branch", "")
    ht_t = bool(px["ht"][t, m])
    cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
    cr = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cr)
    pk = pos["peak_close"]
    is_zt = bool(px["is_zt"][t, m])
    zt_ext = int(ex_cfg.get("zt_ext_max", 3))

    # ZT-Ride continuation shield
    if zt_ext > 0 and is_zt and age < hb + zt_ext:
        return False, ""

    mode = str(ex_cfg.get("mode", "e0_base"))
    ac5 = px["ac_ff"][max(0, t - 4) : t + 1, m]
    ma5_e0 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
    ma5_stk = float(ma5_arr[t, m]) if np.isfinite(ma5_arr[t, m]) else ma5_e0
    ret_m = float(yctx["ret"][t, m]) if np.isfinite(yctx["ret"][t, m]) else 0.0
    ao_m = float(px["ao"][t, m]) if (ht_t and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0) else cur_ac
    own_weak = (cur_ac < ma5_stk) or (ret_m <= float(ex_cfg.get("own_ret_th", -0.02)))
    own_weak_open = own_weak or (cur_ac < ao_m)

    # ThickTrail (optionally tightened if XB5 armed)
    harv_pk = float(ex_cfg.get("harv_pk", 0.20))
    harv_dd = float(ex_cfg.get("harv_dd", 0.09))
    harv_min_age = int(ex_cfg.get("harv_min_age", 4))
    tight_arm = False

    sw2_unk = yctx["sw2_unk"]
    sw2_idx, ft_idx = yctx["sw2_idx"], yctx["ft_idx"]
    sk = int(sw2_idx[t, m])
    valid_sk = (sk >= 0) and (sk != sw2_unk)

    c_hard2 = _cnt_ex(yctx["cnt_sw2_hard2"], yctx["flag_hard2"], sw2_idx, sw2_unk, t, m)
    c_hard3 = _cnt_ex(yctx["cnt_sw2_hard3"], yctx["flag_hard3"], sw2_idx, sw2_unk, t, m)
    c_ft_hard2 = _cnt_ex(yctx["cnt_ft_hard2"], yctx["flag_hard2"], ft_idx, -1, t, m)
    c_ech2 = _cnt_ex(yctx["cnt_sw2_ech2"], yctx["flag_ech2"], sw2_idx, sw2_unk, t, m)
    c_xc1 = _cnt_ex(yctx["cnt_sw2_xc1"], yctx["flag_xc1"], sw2_idx, sw2_unk, t, m)
    c_ft_xc1 = _cnt_ex(yctx["cnt_ft_xc1"], yctx["flag_xc1"], ft_idx, -1, t, m)
    c_xc2_all = _cnt_ex(yctx["cnt_sw2_xc2"], yctx["flag_xc2"], sw2_idx, sw2_unk, t, m)
    sw2_zt = int(yctx["sw2_zt_cnt"][t, sk]) if valid_sk else 0
    sw2_zt_p2 = int(yctx["sw2_max_zt_prev2"][t, sk]) if valid_sk else 0
    xc2_hit = (c_xc2_all > 0) and (sw2_zt_p2 >= 3) and (sw2_zt <= 1)
    c_xc3 = _cnt_ex(yctx["cnt_sw2_xc3"], yctx["flag_xc3"], sw2_idx, sw2_unk, t, m)

    # Market & sector divergence flags
    mkt_big_div = (
        (float(yctx["mkt_amt_r20"][t]) >= float(ex_cfg.get("mkt_amt_th", 1.20)))
        and (float(yctx["mkt_adv"][t]) < float(ex_cfg.get("mkt_adv_th", 0.35)))
        and (
            (float(yctx["mkt_brk_rate"][t]) >= float(ex_cfg.get("mkt_brk_th", 0.35)))
            or (float(yctx["prev_zt_nuke_rate"][t]) >= float(ex_cfg.get("pzt_nuke_th", 0.20)))
            or (float(yctx["mkt_nuke_frac"][t]) >= float(ex_cfg.get("mkt_nuke_th", 0.15)))
        )
    )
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
    sec_big_div = False
    sw2_wave_age = 0
    sw2_rk5 = 0.5
    if valid_sk:
        sw2_wave_age = int(yctx["sw2_wave_age"][t, sk])
        sw2_rk5 = float(yctx["sw2_rk5"][t, sk])
        s_amt_r = float(yctx["sw2_amt_r20"][t, sk])
        s_med = float(yctx["sw2_med_ret"][t, sk])
        s_p5 = float(yctx["sw2_prev5_ret"][t, sk])
        s_wash = float(yctx["sw2_wash_frac"][t, sk])
        s_brk = int(yctx["sw2_brk_cnt"][t, sk])
        sec_big_div = (s_amt_r >= float(ex_cfg.get("sec_amt_th", 1.35))) and (s_med < 0.0) and ((s_brk >= 1) or (c_hard2 > 0) or mkt_big_div)
        sec_c2d = (s_p5 >= float(ex_cfg.get("c2d_sec_p5", 0.03))) and (s_amt_r >= float(ex_cfg.get("c2d_sec_amt", 1.25))) and (s_wash >= float(ex_cfg.get("c2d_sec_wash", 0.25))) and (s_med <= -0.005)

    # Standard E0 ThickTrail (or tightened by XB5)
    if mode == "xb5_tighttrail" and c_hard2 > 0:
        pos["tight_until_t"] = max(int(pos.get("tight_until_t", -1)), t + 2)
    if mode == "xb5_tighttrail" and t <= int(pos.get("tight_until_t", -1)):
        harv_pk = float(ex_cfg.get("tight_pk", 0.10))
        harv_dd = float(ex_cfg.get("tight_dd", 0.05))
        harv_min_age = 2

    if ex_cfg.get("ma5_harv", True) and (not is_zt) and age >= harv_min_age:
        if pk >= harv_pk and cr < pk - harv_dd and cur_ac < ma5_e0 * 0.998:
            return True, "MA5_HARVEST_TIGHT" if (mode == "xb5_tighttrail" and t <= int(pos.get("tight_until_t", -1))) else "MA5_HARVEST"

    # Mode-specific early exit checks (never sell on ZT; age >= 2 unless specified)
    if not is_zt:
        if mode == "xa1_naked" and age >= 2 and c_hard2 > 0:
            return True, "XA1_CRASH_2B"
        if mode == "xa2_naked3b" and age >= 2 and c_hard3 > 0:
            return True, "XA2_CRASH_3B"
        if mode == "xa3_finetheme" and age >= 2 and c_ft_hard2 > 0:
            return True, "XA3_FT_CRASH"
        if mode == "xb1_ownweak" and age >= 2 and c_hard2 > 0 and own_weak:
            return True, "XB1_OWN_WEAK"
        if mode == "xb2_profitlock" and age >= 3 and c_hard2 > 0 and ((cr >= float(ex_cfg.get("pl_ret", 0.06))) or (pk >= float(ex_cfg.get("pl_pk", 0.12)) and pk - cr >= float(ex_cfg.get("pl_dd", 0.05)))):
            return True, "XB2_PROFIT_LOCK"
        if mode == "xb3_echelon" and age >= 2 and ((c_ech2 >= 2) or (float(yctx["prev_zt_nuke_rate"][t]) >= float(ex_cfg.get("pzt_nuke_th", 0.20)) and c_hard2 > 0)):
            return True, "XB3_ECHELON"
        if mode == "xb4_domonly" and br != "US" and age >= 2 and c_hard2 > 0 and own_weak:
            return True, "XB4_DOM_WEAK"
        if mode == "xb6_shortclock" and age >= int(ex_cfg.get("xb6_age", 4)) and c_hard2 > 0 and cr <= float(ex_cfg.get("xb6_ret", 0.02)) and cur_ac < ma5_stk:
            return True, "XB6_SHORT_CLOCK"
        if mode == "xc1_true3b_yincrash" and age >= 2 and c_xc1 > 0:
            return True, "XC1_3B_YINCRASH"
        if mode == "xc1_ft_true3b" and age >= 2 and c_ft_xc1 > 0:
            return True, "XC1_FT_3B"
        if mode == "xc2_spiralbreak_2d" and age >= 2 and xc2_hit:
            return True, "XC2_SPIRAL_2D"
        if mode == "xc3_brknuke_neg" and age >= 2 and c_xc3 > 0:
            return True, "XC3_BRK_NUKE"
        if mode == "xc4_res_ownweak" and age >= 2 and (c_xc1 > 0 or xc2_hit) and own_weak:
            return True, "XC4_RES_WEAK"
        if mode == "xc5_dom_res_trap2" and br != "US" and age >= 2 and (c_xc1 > 0 or xc2_hit) and own_weak and sw2_zt < 2:
            return True, "XC5_DOM_TRAP2"
        if mode in ("xm1a_decay_cut", "xm1b_decay_extend") and age >= int(ex_cfg.get("xm1_min_age", 4)):
            r3_m = float(yctx["r3_stk"][t, m])
            if r3_m <= 0.0 and cr <= float(ex_cfg.get("xm1_max_ret", 0.01)) and cur_ac < ma5_stk and (sw2_rk5 < float(ex_cfg.get("xm1_rk5", 0.50)) or sw2_zt == 0):
                return True, "XM1_DECAY_CUT"
        if mode == "xm2a_wave_end" and age >= 2:
            if (sw2_wave_age >= int(ex_cfg.get("wm_age", 5)) and sec_big_div and own_weak) or (mkt_big_div and age >= 3 and cur_ac < ma5_stk and ret_m <= float(ex_cfg.get("own_ret_th", -0.02))):
                return True, "XM2_WAVE_END"
        if mode == "xm2b_mkt_bigdiv" and age >= 2 and mkt_big_div and cur_ac < ma5_stk and ret_m <= float(ex_cfg.get("own_ret_th", -0.02)):
            return True, "XM2_MKT_BIGDIV"
        if mode == "xd1_sec_constodiv" and age >= 2 and sec_c2d:
            return True, "XD1_SEC_C2D"
        if mode == "xd2_mkt_constodiv" and age >= 2 and mkt_c2d:
            return True, "XD2_MKT_C2D"
        if mode == "xd2b_mkt_constodiv_weak" and age >= 2 and mkt_c2d and own_weak_open:
            return True, "XD2B_MKT_C2D_WK"
        if mode == "xd3a_combined_pure" and age >= 2 and (sec_c2d or mkt_c2d or xc2_hit):
            return True, "XD3A_PURE_DIV"
        if mode == "xd3b_combined_weak" and age >= 2 and (sec_c2d or mkt_c2d or c_xc1 > 0 or xc2_hit) and own_weak:
            return True, "XD3B_DIV_WEAK"
        if mode == "xd3c_dom_only" and br != "US" and age >= 2 and (sec_c2d or mkt_c2d or c_xc1 > 0 or xc2_hit) and own_weak:
            return True, "XD3C_DOM_DIV"

    # Optional XM1 hold extension beyond H_base when 5d momentum & sector breadth strong
    if mode in ("xm1b_decay_extend", "xm1c_extend_only"):
        r5_m = float(yctx["r5_stk"][t, m])
        max_ext = int(ex_cfg.get("xm1_max_ext", 5))
        if pos.get("xm1_ext", False):
            if age >= hb + max_ext:
                return True, f"XM1_EXT_MAX_{hb+max_ext}D"
            if (not is_zt) and cur_ac < ma5_stk:
                return True, "XM1_EXT_MA5"
            return False, ""
        if age == hb and ((r5_m > float(ex_cfg.get("xm1_ext_r5", 0.05))) and (cur_ac >= ma5_stk) and (sw2_rk5 >= 0.70) and (sw2_zt >= 1)):
            pos["xm1_ext"] = True
            return False, ""

    if age >= hb:
        return True, f"TIME_EXIT_{hb}D"
    return False, ""


def run_group_a_sim(
    px: dict[str, Any], queue: dict[int, list[dict[str, Any]]],
    ma5_arr: np.ndarray, ctx43: dict[str, Any], yctx: dict[str, Any],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    ex_cfg: dict[str, Any] | None = None, exclude_924: bool = True,
    min_gap_pct: float = -2.0, max_gap_pct: float = 4.5,
) -> dict[str, Any]:
    """Causal single-slot 100% simulator reusing exact L4.6 queue & entry filter with custom Group A exit."""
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
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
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
                trig, rsn = eval_group_a_exit(pos, t, px, ma5_arr, ctx43, yctx, ex_cfg)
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
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1], "n_code6_ties": n_code6_ties,
    }


def eval_single_trade_ga(
    px: dict[str, Any], ma5_arr: np.ndarray, ctx43: dict[str, Any], yctx: dict[str, Any],
    ent_t: int, m: int, hb: int, branch: str, ex_cfg: dict[str, Any], rt_bps: float = 30.0,
) -> tuple[float, int, str]:
    T = int(px["T"])
    c_buy, c_sell = calc_fee_rates(rt_bps)
    ht, ao, ac_ff, so = px["ht"], px["ao"], px["ac_ff"], px["sellable_open"]
    if ent_t >= T - 1 or not ht[ent_t, m]:
        return np.nan, 0, "INVALID"
    p_in = float(ao[ent_t, m])
    if not np.isfinite(p_in) or p_in <= 0:
        return np.nan, 0, "INVALID"
    pos = {
        "m": m, "ent_t": ent_t, "px_in": p_in, "last_ac": p_in,
        "peak_close": 0.0, "H_base": hb, "branch": branch,
    }
    pending, rsn, ex_px, ex_t = False, "", np.nan, T - 1
    for t in range(ent_t, T):
        if pending and ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
            ex_px = float(ao[t, m]); ex_t = t; break
        ht_t = bool(ht[t, m])
        pos["last_ac"] = float(ac_ff[t, m]) if (ht_t and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
        if not pending:
            trig, rsn_t = eval_group_a_exit(pos, t, px, ma5_arr, ctx43, yctx, ex_cfg)
            if trig:
                pending = True; rsn = rsn_t
    if not np.isfinite(ex_px):
        ex_px = float(pos["last_ac"]); rsn = rsn or "HOLDING_OPEN_EOD"; ex_t = T - 1
    net_r = (ex_px * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
    return float(net_r), int(ex_t - ent_t), rsn


def eval_paired_exit_only(
    px: dict[str, Any], ma5_arr: np.ndarray, ctx43: dict[str, Any], yctx: dict[str, Any],
    base_trades: pd.DataFrame, qd: dict[int, list[dict[str, Any]]], ex_cfg: dict[str, Any], rt_bps: float = 30.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare exit variant on IDENTICAL L4.6 E0 entry points (zero slot-domino contamination)."""
    hb_map = {"POL": 15, "US": 20, "SG": 10, "PB": 10, "ROT": 8}
    rows = []
    for r in base_trades.itertuples(index=False):
        m = int(px["c2m"][str(r.code).zfill(6)])
        ent_t = int(r.ent_t)
        hb = next((int(c["hold_days"]) for c in qd.get(ent_t, []) if int(c["m"]) == m), hb_map.get(str(r.strat), 10))
        r_b, h_b, rsn_b = eval_single_trade_ga(px, ma5_arr, ctx43, yctx, ent_t, m, hb, str(r.strat), {"mode": "e0_base", **E0_EXIT}, rt_bps)
        r_n, h_n, rsn_n = eval_single_trade_ga(px, ma5_arr, ctx43, yctx, ent_t, m, hb, str(r.strat), ex_cfg, rt_bps)
        trig = (h_n != h_b) or (abs(r_n - r_b) > 1e-6)
        rows.append({
            "strat": str(r.strat), "code": str(r.code).zfill(6), "name": str(r.name), "sw2": str(r.sw2),
            "signal_date": str(r.signal_date), "entry_date": str(r.entry_date),
            "base_exit_date": str(px["dates"][min(ent_t + h_b, px["T"] - 1)]),
            "new_exit_date": str(px["dates"][min(ent_t + h_n, px["T"] - 1)]),
            "base_hold": h_b, "new_hold": h_n,
            "base_ret_pct": round(r_b * 100.0, 2), "new_ret_pct": round(r_n * 100.0, 2),
            "delta_pp": round((r_n - r_b) * 100.0, 2),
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
    stats = {"full": _sl(np.ones(len(dfp), dtype=bool)), "is": _sl(m_is), "val": _sl(m_val), "vault": _sl(m_vlt)}
    return stats, dfp


def eval_daily_ew_signals(
    px: dict[str, Any], ma5_arr: np.ndarray, ctx43: dict[str, Any], yctx: dict[str, Any],
    qd: dict[int, list[dict[str, Any]]], ex_cfg: dict[str, Any], rt_bps: float = 30.0,
) -> dict[str, Any]:
    """Equal-weight all eligible L4.6 Top1 signal days (removes single-slot occupancy luck)."""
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
                    picked = c
                    break
        if picked is None:
            continue
        rn, hn, _ = eval_single_trade_ga(px, ma5_arr, ctx43, yctx, ent_t, int(picked["m"]), int(picked["hold_days"]), str(picked["branch"]), ex_cfg, rt_bps)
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
        "full_wr_pct": round(float((dfd["ret"] > 0).mean() * 100.0), 1),
        "is_mean_pct": _m(IS_LO, IS_HI), "val_mean_pct": _m(VAL_LO, VAL_HI), "vlt_mean_pct": _m(VLT_LO, VLT_HI),
    }


EX_PERTURB_KEYS = (
    "own_ret_th", "pl_ret", "pl_pk", "pl_dd", "pzt_nuke_th", "tight_pk", "tight_dd",
    "xb6_ret", "xm1_max_ret", "xm1_rk5", "xm1_ext_r5",
    "mkt_amt_th", "mkt_adv_th", "mkt_brk_th", "mkt_nuke_th", "sec_amt_th",
    "c2d_mkt_amt", "c2d_mkt_adv", "c2d_mkt_nuke", "c2d_mkt_brk",
    "c2d_sec_p5", "c2d_sec_amt", "c2d_sec_wash",
)


def sample_ex_mults(rng: np.random.Generator) -> dict[str, float]:
    return {k: float(rng.uniform(0.9, 1.1)) for k in EX_PERTURB_KEYS}


def perturb_ex_cfg(ex_cfg: dict[str, Any], world: dict[str, Any], ex_mults: dict[str, float]) -> dict[str, Any]:
    """Perturb both E0 exit thresholds (from shared world) and new exit params by +-10% using CRN."""
    out = dict(ex_cfg)
    mults = world["param_mults"]
    out["harv_pk"] = float(out.get("harv_pk", 0.20)) * mults["harv_pk"]
    out["harv_dd"] = float(out.get("harv_dd", 0.09)) * mults["harv_dd"]
    for k in EX_PERTURB_KEYS:
        if k in out:
            out[k] = float(out[k]) * ex_mults[k]
    return out
