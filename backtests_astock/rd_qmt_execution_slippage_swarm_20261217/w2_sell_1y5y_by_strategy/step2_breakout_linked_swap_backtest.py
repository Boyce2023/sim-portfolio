#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_breakout_linked_swap_backtest.py — Empirical S6.1 comparison of Scheme 0, Scheme A, and Scheme B (conditional linked swap) for BREAKOUT signals."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for _p in (
    CUR,
    SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217",
    SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215",
    SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic",
    SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2_data_lib as lib  # noqa: E402
from _t2_yield_data import (  # noqa: E402
    dt_px_half_up,
    is_sellable_0925_universal,
    load_universal_stk_map,
    recompute_tier2_yield_0925,
    rescale_native_mtm,
)
from s5_tier2_uncond_yield_engine import make_tier2_aware_rank_fn, prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import (  # noqa: E402
    RANGLU_SIDS,
    T1_S_SET,
    compute_d15_window,
    is_20cm_sellable_sfc,
    recompute_20cm_yield_0925_sfc,
    recompute_fangong_preempt_sfc,
    should_keep_strong_20cm_sfc,
)
import _fm_pit_audit as pa  # noqa: E402
from step3_portfolio_ablation import make_rank_fn  # noqa: E402

BREAKOUT_SIDS = {"s_1to2", "s_3to4", "s_high"}


def _is_breakout_cand(c: dict[str, Any]) -> bool:
    return int(c.get("buy_hhmm", 925)) > 925 or bool(c.get("is_untrig", False))


def _calc_bo_trigger(c: dict[str, Any], sr: dict[str, Any]) -> tuple[float, int]:
    sid = str(c["sid"])
    op, pc, zt = sr["open"], sr["pre_close"], sr["zt_px"]
    if sid == "s_1to2":
        return min(zt, max(lib.round2_half_up(op * 1.012), lib.round2_half_up(pc * 1.065))), 1130
    if sid == "s_3to4":
        return min(zt, max(op, lib.round2_half_up(pc * 1.065))), 1030
    return min(zt, lib.round2_half_up(op * 1.015)), 1130


def _eval_intraday_bo_swap(
    bo_c: dict[str, Any],
    held_rec: dict[str, Any],
    buy_d: str,
    scheme: dict[str, Any],
    sfc_map: dict[tuple[str, str], dict[str, Any]],
    m5_map: dict[tuple[str, str], dict[int, dict[str, float]]],
) -> dict[str, Any]:
    """Simulate Scheme 0 / A / B on (held_rec, bo_c) at buy_d using exact 5m bars."""
    bo_c6 = str(bo_c["code6"]).zfill(6)
    bo_sr = sfc_map.get((bo_c6, buy_d))
    bo_bars = m5_map.get((bo_c6, buy_d), {})
    held_c6 = str(held_rec["code6"]).zfill(6)
    mode = scheme["mode"]

    # Determine BO trigger price & cancel_hhmm
    trig_px, cancel_h = _calc_bo_trigger(bo_c, bo_sr) if bo_sr else (0.0, 1130)
    bo_actual_trig = not bool(bo_c.get("is_untrig", False))

    # Find first 5m bar hitting warn threshold & hitting trigger
    warn_d = float(scheme.get("warn_dist", 0.0))
    req_above_open = bool(scheme.get("req_above_open", False))
    t_warn = None
    t_trig = None
    trig_bar_sealed_zt = False

    if bo_sr and bo_bars and trig_px > 0:
        op_b, zt_b = bo_sr["open"], bo_sr["zt_px"]
        warn_px = trig_px * (1.0 - warn_d)
        for h in sorted(bo_bars.keys()):
            if h > cancel_h:
                break
            b = bo_bars[h]
            if t_warn is None and b["high"] >= warn_px - 1e-6:
                if (not req_above_open) or (b["high"] >= op_b * 1.003 - 1e-6):
                    t_warn = h
            if t_trig is None and b["high"] >= trig_px - 1e-6:
                t_trig = h
                if b["close"] >= zt_b - 0.005:
                    trig_bar_sealed_zt = True

    if mode in ("scheme_0_m120", "scheme_0_30bps", "scheme_a_mild"):
        sell_hhmm = 925 if mode != "scheme_a_mild" else 935
        return {
            "do_sell_held": True, "sell_hhmm": sell_hhmm,
            "do_buy_bo": bo_actual_trig, "bo_chase_bps": 0.0,
            "wasted_sell": (not bo_actual_trig), "missed_zt": False,
            "t_warn": t_warn, "t_trig": t_trig, "trig_px": trig_px,
        }

    # Scheme B: conditional linked swap
    if t_warn is None:
        # Never even approached threshold -> DO NOT sell old position!
        return {
            "do_sell_held": False, "sell_hhmm": 0,
            "do_buy_bo": False, "bo_chase_bps": 0.0,
            "wasted_sell": False, "missed_zt": False,
            "t_warn": None, "t_trig": t_trig, "trig_px": trig_px,
        }

    # Check if held stock is sellable at t_warn
    if "|" not in held_c6:
        h_sr = sfc_map.get((held_c6, buy_d))
        h_bars = m5_map.get((held_c6, buy_d), {})
        if h_sr and h_bars and t_warn in h_bars:
            hb = h_bars[t_warn]
            if hb["high"] <= h_sr["dt_px"] + 1e-6 and hb["close"] <= h_sr["dt_px"] + 1e-6:
                return {
                    "do_sell_held": False, "sell_hhmm": 0,
                    "do_buy_bo": False, "bo_chase_bps": 0.0,
                    "wasted_sell": False, "missed_zt": False,
                    "blocked_dt": True, "t_warn": t_warn, "t_trig": t_trig, "trig_px": trig_px,
                }

    if not bo_actual_trig:
        # False alarm: approached warn_px, sold held stock at t_warn, but BO never triggered!
        return {
            "do_sell_held": True, "sell_hhmm": int(t_warn),
            "do_buy_bo": False, "bo_chase_bps": 0.0,
            "wasted_sell": True, "missed_zt": False,
            "t_warn": t_warn, "t_trig": t_trig, "trig_px": trig_px,
        }

    # Triggered! Was cash already freed before trigger bar?
    same_bar = (t_trig is None) or (t_warn >= t_trig)
    if scheme.get("zt_miss", False) and same_bar and trig_bar_sealed_zt:
        # Sold held at t_warn, missed ZT seal on BO
        return {
            "do_sell_held": True, "sell_hhmm": int(t_warn),
            "do_buy_bo": False, "bo_chase_bps": 0.0,
            "wasted_sell": True, "missed_zt": True,
            "t_warn": t_warn, "t_trig": t_trig, "trig_px": trig_px,
        }

    chase_bps = float(scheme.get("chase_bps", 30.0)) if same_bar else 0.0
    return {
        "do_sell_held": True, "sell_hhmm": int(t_warn),
        "do_buy_bo": True, "bo_chase_bps": chase_bps,
        "wasted_sell": False, "missed_zt": False,
        "t_warn": t_warn, "t_trig": t_trig, "trig_px": trig_px,
    }


def _recompute_held_custom_sell(
    stk_map: dict[str, dict[str, Any]],
    sfc_map: dict[tuple[str, str], dict[str, Any]],
    m5_map: dict[tuple[str, str], dict[int, dict[str, float]]],
    rec: dict[str, Any],
    sell_dt: str,
    sell_hhmm: int,
    scheme: dict[str, Any],
    fee_bps: float,
    d2i_cal: dict[str, int],
    cal: list[str],
) -> tuple[bool, float, list[tuple[int, float]], float]:
    """Recompute held stock exit at sell_dt & sell_hhmm using real 5m bar prices."""
    sid = str(rec["sid"])
    c6 = str(rec["code6"]).zfill(6)
    fee_rt = float(fee_bps) / 10000.0
    mode = scheme["mode"]

    def _sell_ratio_vs_open(code: str, dt: str) -> tuple[bool, float]:
        sr = sfc_map.get((code, dt))
        bars = m5_map.get((code, dt), {})
        if not sr or sr["open"] <= 0:
            return False, 1.0
        op0, dt_px = sr["open"], sr["dt_px"]
        if op0 <= dt_px + 1e-6 and sell_hhmm <= 930:
            return False, 1.0
        if mode == "scheme_0_30bps":
            return True, 1.0 - 0.0030
        if mode == "scheme_0_m120":
            b935 = bars.get(935)
            if b935 and b935["low"] <= op0 * 0.988 + 1e-6:
                px = max(dt_px, op0 * 0.988)
            else:
                px = max(dt_px, op0 * 0.997)
            return True, px / op0
        if mode == "scheme_a_mild":
            b935 = bars.get(935)
            if b935 and b935["close"] > 0:
                px = max(dt_px, b935["close"] * 0.9985)
                return True, px / op0
            return True, 1.0 - 0.0015
        # Scheme B intraday bar sell
        b = bars.get(sell_hhmm)
        if b and b["close"] > 0:
            if b["high"] <= dt_px + 1e-6 and b["close"] <= dt_px + 1e-6:
                return False, 1.0
            px = max(dt_px, b["close"] * (1.0 - float(scheme.get("sell_slip_bps", 15.0)) / 10000.0))
            return True, px / op0
        return True, 1.0 - float(scheme.get("sell_slip_bps", 15.0)) / 10000.0

    if sid == "s_fangong":
        # Check open legs sellable at sell_hhmm
        ok_fg, n_ret, n_segs = recompute_fangong_preempt_sfc(stk_map, rec, sell_dt, max(925, sell_hhmm), fee_rt, float(scheme.get("sell_slip_bps", 30.0)), cal)
        return ok_fg, n_ret, n_segs, 0.0

    stk = stk_map.get(c6)
    if stk is None or sell_dt not in stk["d2i"]:
        return False, 0.0, [], 0.0
    ok_s, ratio = _sell_ratio_vs_open(c6, sell_dt)
    if not ok_s:
        return False, 0.0, [], 0.0

    # Compute base MTM up to open of sell_dt with 0 extra preempt, then scale last segment by ratio
    if bool(rec.get("is_tier2", False)):
        nr, segs = recompute_tier2_yield_0925(stk, rec, sell_dt, fee_bps, 0.0, d2i_cal)
    else:
        nr, segs = recompute_20cm_yield_0925_sfc(stk, rec, sell_dt, fee_rt, 0.0, d2i_cal)
    if not segs:
        return False, 0.0, [], 0.0
    last_i, last_m = segs[-1]
    segs[-1] = (last_i, float(last_m * ratio))
    new_nr = float((1.0 + nr) * ratio - 1.0)
    return True, new_nr, segs, (ratio - 1.0) * 10000.0


def _apply_bo_chase_slip(
    rec: dict[str, Any],
    chase_bps: float,
    sfc_map: dict[tuple[str, str], dict[str, Any]],
) -> None:
    if chase_bps <= 0 or not rec.get("mtm_segs"):
        return
    bd = str(rec["buy_date"])[:10]
    c6 = str(rec["code6"]).zfill(6)
    sr = sfc_map.get((c6, bd))
    if not sr:
        return
    trig_px, _ = _calc_bo_trigger(rec, sr)
    if trig_px <= 0:
        return
    buy_px = min(sr["zt_px"], trig_px * (1.0 + chase_bps / 10000.0))
    sc = trig_px / buy_px
    i0, m0 = rec["mtm_segs"][0]
    rec["mtm_segs"][0] = (i0, float(m0 * sc))
    rec["net_ret"] = float((1.0 + rec["net_ret"]) * sc - 1.0)


def run_breakout_scheme_mirror(
    df_s5: pd.DataFrame,
    df_tier2: pd.DataFrame | None,
    stk_map: dict[str, dict[str, Any]],
    sfc_map: dict[tuple[str, str], dict[str, Any]],
    m5_map: dict[tuple[str, str], dict[int, dict[str, float]]],
    base_rank_fn: Callable,
    cal: list[str],
    prev_map: dict[str, str],
    hs300_map: dict[str, float],
    scheme: dict[str, Any],
    rule_scope: str = "Live_QMT_All",
    fee_bps: float = 120.0,
    zdjk_fn: Callable | None = None,
    apply_u1_zdjk: bool = False,
    mkt_amt_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run S6.1 1-slot forward mirror comparing BREAKOUT swap schemes."""
    lo_dt, hi_dt = cal[0], cal[-1]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    rank_fn = make_tier2_aware_rank_fn(base_rank_fn)
    s5_fee_rt = float(fee_bps) / 10000.0

    s5_sub = df_s5[(df_s5["buy_date"] >= lo_dt) & (df_s5["buy_date"] <= hi_dt)].copy()
    s5_sub["is_tier2"] = False
    if df_tier2 is not None and not df_tier2.empty:
        t2_sub = df_tier2[(df_tier2["buy_date"] >= lo_dt) & (df_tier2["buy_date"] <= hi_dt)].copy()
        t2_sub["is_tier2"] = True
        comb = pd.concat([s5_sub, t2_sub], ignore_index=True)
    else:
        comb = s5_sub

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in comb.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, coll_logs = [], []
    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0
    wasted_sells, missed_zt, blocked_dt = 0, 0, 0

    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        cands_raw: list[dict[str, Any]] = []
        for r in by_dt.get(buy_d, []):
            bh = int(r["buy_hhmm"])
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            zd_sig = sd if bh < 1450 else (prev_td if prev_td else sd)
            if apply_u1_zdjk and zdjk_fn is not None and zdjk_fn(zd_sig, buy_d, str(r["code6"])):
                continue
            if str(r["sid"]) == "s_5ban" and mkt_amt_map is not None and float(mkt_amt_map.get(sd, 0.0)) >= 2.2:
                continue
            cands_raw.append(r)

        if cur_hold is not None and cur_ed < buy_d:
            cur_hold = None

        forced_no_buy_bo = False
        bo_chase_override = 0.0
        force_bo_cand: dict[str, Any] | None = None

        if cur_hold is not None and buy_d > cur_hold["buy_date"]:
            held_c6 = str(cur_hold["code6"]).zfill(6)
            held_sid = str(cur_hold["sid"])
            is_t2 = bool(cur_hold.get("is_tier2", False))
            is_fg = held_sid == "s_fangong"
            is_20 = (not is_t2) and (held_sid in RANGLU_SIDS)

            if is_t2 or is_fg or is_20:
                if cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925):
                    cur_hold = None
                else:
                    # Find higher-priority S5 candidates
                    if is_t2:
                        high_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6]
                    elif is_fg:
                        held_codes = set(str(cur_hold["code6"]).split("|"))
                        high_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and c["sid"] not in ({"s_fangong"} | RANGLU_SIDS) and str(c["code6"]) not in held_codes]
                    else:
                        rk_cur = base_rank_fn(cur_hold, buy_d, None)
                        high_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and c["sid"] not in RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6 and base_rank_fn(c, buy_d, None)[:3] < rk_cur[:3]]
                        if rule_scope == "W4D_Rule":
                            high_cands = [c for c in high_cands if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET]

                    if high_cands:
                        high_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                        top_c = high_cands[0]
                        is_bo = _is_breakout_cand(top_c) and (str(top_c["sid"]) in BREAKOUT_SIDS)

                        # Check 20cm KeepZT
                        keep_zt_block = False
                        if is_20:
                            stk_h = stk_map.get(held_c6)
                            if (not is_20cm_sellable_sfc(stk_h, buy_d)) or should_keep_strong_20cm_sfc(stk_h, buy_d):
                                keep_zt_block = True

                        if not keep_zt_block:
                            if not is_bo:
                                # Regular OPEN_DIRECT swap (always sell at 09:25 unless no_bo_yield)
                                if not bool(top_c.get("is_untrig", False)):
                                    ok_s, nr, nsegs, _ = _recompute_held_custom_sell(stk_map, sfc_map, m5_map, cur_hold, buy_d, 925, {"mode": "scheme_0_30bps"}, fee_bps, d2i_cal, cal)
                                    if ok_s:
                                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(nr), nsegs
                                        cur_hold["exit_date"], cur_hold["exit_hhmm"], cur_hold["was_yielded"] = buy_d, 925, True
                                        cur_hold, cur_ed, cur_eh = None, buy_d, 924
                            else:
                                # BREAKOUT collision!
                                if scheme["mode"] == "no_bo_yield":
                                    forced_no_buy_bo = True
                                else:
                                    ev = _eval_intraday_bo_swap(top_c, cur_hold, buy_d, scheme, sfc_map, m5_map)
                                    if ev.get("blocked_dt"):
                                        blocked_dt += 1
                                        forced_no_buy_bo = True
                                    elif not ev["do_sell_held"]:
                                        # Scheme B never hit warn threshold -> keep holding!
                                        forced_no_buy_bo = True
                                        coll_logs.append({
                                            "buy_date": buy_d, "held_sid": held_sid, "held_c6": held_c6,
                                            "bo_sid": top_c["sid"], "bo_c6": str(top_c["code6"]).zfill(6),
                                            "bo_trig": not bool(top_c.get("is_untrig", False)),
                                            "action": "KEEP_HELD_NO_TRIG", "wasted": 0, "missed_zt": 0,
                                        })
                                    else:
                                        ok_s, nr, nsegs, sell_vs_op_bps = _recompute_held_custom_sell(
                                            stk_map, sfc_map, m5_map, cur_hold, buy_d, ev["sell_hhmm"], scheme, fee_bps, d2i_cal, cal,
                                        )
                                        if not ok_s:
                                            blocked_dt += 1
                                            forced_no_buy_bo = True
                                        else:
                                            old_nr = float(cur_hold["net_ret"])
                                            cur_hold["net_ret"], cur_hold["mtm_segs"] = float(nr), nsegs
                                            cur_hold["exit_date"], cur_hold["exit_hhmm"], cur_hold["was_yielded"] = buy_d, int(ev["sell_hhmm"]), True
                                            cur_hold, cur_ed, cur_eh = None, buy_d, int(ev["sell_hhmm"]) - 1
                                            if ev["wasted_sell"]:
                                                wasted_sells += 1
                                            if ev["missed_zt"]:
                                                missed_zt += 1
                                            if not ev["do_buy_bo"]:
                                                forced_no_buy_bo = True
                                            else:
                                                bo_chase_override = float(ev["bo_chase_bps"])
                                                force_bo_cand = top_c
                                            coll_logs.append({
                                                "buy_date": buy_d, "held_sid": held_sid, "held_c6": held_c6,
                                                "bo_sid": top_c["sid"], "bo_c6": str(top_c["code6"]).zfill(6),
                                                "bo_trig": not bool(top_c.get("is_untrig", False)),
                                                "action": "SWAP_OK" if ev["do_buy_bo"] else ("MISSED_ZT" if ev["missed_zt"] else "WASTED_SELL"),
                                                "sell_hhmm": ev["sell_hhmm"], "sell_vs_op_bps": round(sell_vs_op_bps, 1),
                                                "held_ret_yield_pct": round(nr * 100, 2), "held_ret_native_pct": round(old_nr * 100, 2),
                                                "bo_chase_bps": bo_chase_override,
                                                "wasted": int(ev["wasted_sell"]), "missed_zt": int(ev["missed_zt"]),
                                            })
            elif cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925):
                cur_hold = None

        if cur_hold is not None and (cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925)):
            cur_hold = None

        if not forced_no_buy_bo:
            cands_sorted = sorted(cands_raw, key=lambda r: rank_fn(r, buy_d, None))
            elig = [r for r in cands_sorted if (not cur_ed) or (buy_d > cur_ed) or (buy_d == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if elig:
                ch = elig[0]
                if bool(ch.get("is_untrig", False)):
                    cur_hold, cur_ed, cur_eh = None, str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                else:
                    rec = dict(ch)
                    rec["was_yielded"] = False
                    nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                    rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                    if force_bo_cand is not None and str(rec["code6"]).zfill(6) == str(force_bo_cand["code6"]).zfill(6) and bo_chase_override > 0:
                        _apply_bo_chase_slip(rec, bo_chase_override, sfc_map)
                    taken.append(rec)
                    cur_hold, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])

    day_mult = np.ones(T, dtype=np.float64)
    for rec in taken:
        for i_t, m in rec["mtm_segs"]:
            if 0 <= i_t < T:
                day_mult[i_t] *= float(m)
    dr = day_mult - 1.0
    tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
    c300 = np.zeros(T, dtype=np.float64)
    for idx_t in range(T):
        p_dt, c_dt = prev_map.get(cal[idx_t], ""), cal[idx_t]
        if p_dt in hs300_map and c_dt in hs300_map and hs300_map[p_dt] > 0:
            c300[idx_t] = hs300_map[c_dt] / hs300_map[p_dt] - 1.0
    return {
        "cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf,
        "coll_logs": coll_logs, "wasted_sells": wasted_sells, "missed_zt": missed_zt, "blocked_dt": blocked_dt,
    }


def main() -> None:
    t0 = time.time()
    caches = lib.load_calendar_and_caches()
    w4d, s5, s6 = caches["w4d"], caches["s5"], caches["s6"]
    prev_all, mkt_amt_t = caches["prev_all"], caches["mkt_amt_t"]
    ice_3d_max, hs300_map = caches["ice_3d_max"], caches["hs300_map"]
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    rk_fn = make_rank_fn()

    abn_raw = _norm_tr(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, s6["t2_d4b"]], ignore_index=True)

    v2_base, v3_base, v3_ext = w4d["v2_plus_a"], w4d["v3_plus_a"], s6["v3_ext"]
    all_codes = (
        set(v2_base["code6"].astype(str).str.zfill(6))
        | set(v3_base["code6"].astype(str).str.zfill(6))
        | set(v3_ext["code6"].astype(str).str.zfill(6))
        | set(t2_ext["code6"].astype(str).str.zfill(6))
    )
    for lj in pd.concat([v2_base["legs_json"], v3_base["legs_json"], v3_ext["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")

    # Preload SFC and 5m bars for all candidate dates (all code6, buy_date + held days)
    all_pairs: set[tuple[str, str]] = set()
    for df in (v2_base, v3_base, v3_ext, t2_ext):
        for r in df.itertuples(index=False):
            c6 = str(r.code6).zfill(6)
            bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
            if "|" not in c6:
                all_pairs.add((c6, bd))
                all_pairs.add((c6, ed))
    # Also load all dates in cal_full for held codes that might yield mid-trade
    cal_full = caches["cal_full"]
    d2i_f = caches["d2i_cal"]
    for df in (v2_base, v3_base, v3_ext, t2_ext):
        for r in df.itertuples(index=False):
            c6 = str(r.code6).zfill(6)
            if "|" in c6:
                continue
            bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
            ib, ie = d2i_f.get(bd), d2i_f.get(ed)
            if ib is not None and ie is not None:
                for k in range(ib, min(ie + 1, len(cal_full))):
                    all_pairs.add((c6, cal_full[k]))

    sfc_map = lib.load_sfc_daily(all_codes, min_date="2021-01-01")
    m5_map = lib.load_5m_bars_for_pairs(all_pairs)
    print(f"Loaded sfc={len(sfc_map)} m5={len(m5_map)} pairs in {time.time()-t0:.1f}s", flush=True)

    schemes = [
        {"id": "0_Scheme0_M120", "mode": "scheme_0_m120", "desc": "现行09:26盲卖老仓(-1.2%预埋砸首秒)"},
        {"id": "0b_Scheme0_30bps", "mode": "scheme_0_30bps", "desc": "W4D基准09:25盲卖老仓(固定30bps滑点)"},
        {"id": "1_SchemeA_0930Mild", "mode": "scheme_a_mild", "desc": "09:30:10+温和限价提前清老仓(避首秒仍盲卖)"},
        {"id": "2_SchemeB_d20", "mode": "scheme_b", "warn_dist": 0.020, "chase_bps": 30.0, "sell_slip_bps": 15.0, "desc": "联动换仓: 距触发价<=2.0%"},
        {"id": "3_SchemeB_d15", "mode": "scheme_b", "warn_dist": 0.015, "chase_bps": 30.0, "sell_slip_bps": 15.0, "desc": "联动换仓: 距触发价<=1.5%"},
        {"id": "4_SchemeB_d10", "mode": "scheme_b", "warn_dist": 0.010, "chase_bps": 30.0, "sell_slip_bps": 15.0, "desc": "联动换仓: 距触发价<=1.0%"},
        {"id": "4b_SchemeB_d10_OpenUp", "mode": "scheme_b", "warn_dist": 0.010, "req_above_open": True, "chase_bps": 30.0, "sell_slip_bps": 15.0, "desc": "联动换仓: <=1.0%且现价>开盘+0.3%"},
        {"id": "5_SchemeB_d00_30bps", "mode": "scheme_b", "warn_dist": 0.0, "chase_bps": 30.0, "sell_slip_bps": 15.0, "desc": "联动换仓: 触发瞬间+30bps买追/15bps卖"},
        {"id": "6_SchemeB_d00_50bps", "mode": "scheme_b", "warn_dist": 0.0, "chase_bps": 50.0, "sell_slip_bps": 15.0, "desc": "联动换仓压力: 触发瞬间+50bps买追/15bps卖"},
        {"id": "7_SchemeB_d00_80bps", "mode": "scheme_b", "warn_dist": 0.0, "chase_bps": 80.0, "sell_slip_bps": 15.0, "desc": "联动换仓极端: 触发瞬间+80bps买追/15bps卖"},
        {"id": "8_SchemeB_d00_ZTMiss", "mode": "scheme_b", "warn_dist": 0.0, "chase_bps": 30.0, "sell_slip_bps": 15.0, "zt_miss": True, "desc": "联动换仓极端: 触发瞬间封板则踏空+30bps"},
        {"id": "9_Ref_NoBO_Yield", "mode": "no_bo_yield", "desc": "对照: 持老仓不让位给BREAKOUT"},
    ]

    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    cal_26 = [str(d) for d in s6["cal_2026"]]
    matrix_rows, all_colls = [], []

    for scope in ("Live_QMT_All", "W4D_Rule"):
        for sc in schemes:
            r2 = run_breakout_scheme_mirror(v2_base, t2_abn, stk_map, sfc_map, m5_map, rk_fn, cal_h, prev_all, hs300_map, sc, scope, 120.0)
            r3 = run_breakout_scheme_mirror(v3_base, t2_abn, stk_map, sfc_map, m5_map, rk_fn, cal_l, prev_all, hs300_map, sc, scope, 120.0, zdjk_fn, True, mkt_amt_t)
            re = run_breakout_scheme_mirror(v3_ext, t2_ext, stk_map, sfc_map, m5_map, rk_fn, cal_26, prev_all, hs300_map, sc, scope, 120.0, zdjk_fn, True, mkt_amt_t)

            # Combined 5Y
            cal5 = np.concatenate([r2["cal"], r3["cal"]])
            dr5 = np.concatenate([r2["dr"], r3["dr"]])
            c35 = np.concatenate([r2["c300"], r3["c300"]])
            tdf5 = pd.concat([r2["tdf"], r3["tdf"]], ignore_index=True)
            res5 = {"cal": cal5, "dr": dr5, "c300": c35, "tdf": tdf5}

            for wname, r_obj, lo, hi, ws, mz, bdt, cl in [
                ("M2_21_24", r2, "2021-11-16", "2024-12-31", r2["wasted_sells"], r2["missed_zt"], r2["blocked_dt"], r2["coll_logs"]),
                ("M3_25_26", r3, "2025-02-13", str(cal_l[-1]), r3["wasted_sells"], r3["missed_zt"], r3["blocked_dt"], r3["coll_logs"]),
                ("5Y_21_26", res5, "2021-11-16", str(cal_l[-1]), r2["wasted_sells"] + r3["wasted_sells"], r2["missed_zt"] + r3["missed_zt"], r2["blocked_dt"] + r3["blocked_dt"], r2["coll_logs"] + r3["coll_logs"]),
                ("Ext26_1214", re, "2026-01-05", str(cal_26[-1]), re["wasted_sells"], re["missed_zt"], re["blocked_dt"], re["coll_logs"]),
            ]:
                p = compute_d15_window(r_obj, lo, hi)
                matrix_rows.append({
                    "rule_scope": scope, "scheme_id": sc["id"], "desc": sc["desc"], "window": wname,
                    "n_trades": p["n"], "nav_120x": p["nav"], "mdd%": p["mdd%"], "wr%": p["wr%"],
                    "plr": p["plr"], "sharpe": p["sharpe"], "calmar": p["calmar"], "ex300_pp": p["ex300_pp"],
                    "m_wr%": p["m_wr%"], "n_bo_collisions": len(cl), "n_wasted_sells": ws, "n_missed_zt": mz, "n_blocked_dt": bdt,
                })
            for row_c in (r2["coll_logs"] + r3["coll_logs"]):
                all_colls.append({"rule_scope": scope, "scheme_id": sc["id"], **row_c})

        # Print M3 + 5Y summary for quick look
        m3_df = pd.DataFrame([x for x in matrix_rows if x["rule_scope"] == scope and x["window"] == "M3_25_26"])
        print(f"\n=== {scope} M3_25_26 ===", flush=True)
        print(m3_df[["scheme_id", "nav_120x", "mdd%", "wr%", "n_bo_collisions", "n_wasted_sells", "n_missed_zt"]].to_string(index=False), flush=True)

    pd.DataFrame(matrix_rows).to_csv(CUR / "w2_breakout_scheme_portfolio_matrix.csv", index=False)
    pd.DataFrame(all_colls).to_csv(CUR / "w2_breakout_collision_days.csv", index=False)
    print(f"\n[Step 2 DONE in {time.time()-t0:.1f}s] matrix={len(matrix_rows)} colls={len(all_colls)}")


if __name__ == "__main__":
    main()
