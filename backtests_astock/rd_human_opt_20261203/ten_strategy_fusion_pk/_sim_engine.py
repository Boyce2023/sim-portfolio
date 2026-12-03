#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_sim_engine.py — Strictly Causal 10-Strategy Single-Slot, Pairwise PK,
Dual-Track Parallel Sleeve, and Zero-Leverage 2-Slot Synergy Simulators.
Zero yfinance (D12). Zero lookahead. Zero T+0 violations.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

V23_STRATS = ["3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi"]
ALL10_STRATS = V23_STRATS + ["E3", "E2"]
S2C_MAP = {
    "3to4_S(>=102)": 1, "3to4_A(90-101)": 1,
    "high_S(>=96)": 2, "high_A(88-95)": 2,
    "pry_S(>=175)": 3, "pry_A(165-174)": 3,
    "2to3_S(>=96)": 4, "2to3_A(90-95)": 4,
    "1to2_S(>=340)": 5, "1to2_A(304.8-339.9)": 5, "1to2_FB(295-304.7)": 5,
    "20cm_S(>=82)": 6, "20cm_A(76-81)": 999,
}


def build_eod_trade_segments(
    px: dict[str, Any],
    code6: str,
    buy_date: str,
    exit_date: str,
    gross_ret: float,
    fee_rt: float,
    cal_target: list[str],
    fee_style: str = "mult",
    exit_px_override: float | None = None,
    exit_at_open: bool = False,
) -> tuple[float, list[tuple[int, float]]]:
    """Compute exact daily MTM multiplier segments for a single EOD (14:55) trade."""
    d2i_px = px["d2i"]
    bi_px = d2i_px[buy_date]
    j = px["c2j"][code6]
    p_in = float(px["ac"][bi_px, j])
    if not (np.isfinite(p_in) and p_in > 0):
        return 0.0, []

    if fee_style == "half_split":
        c_half = fee_rt / 2.0
        c_buy_m = 1.0 / (1.0 + c_half)
        c_sell_m = 1.0 - c_half
    else:
        c_buy_m = 1.0 - fee_rt / 2.0
        c_sell_m = (1.0 - fee_rt) / c_buy_m

    d2i_cal = {d: i for i, d in enumerate(cal_target)}
    cal_last = cal_target[-1]
    actual_exit = min(exit_date, cal_last)
    ei_px = d2i_px[actual_exit]
    truncated = exit_date > cal_last

    if exit_px_override is not None:
        p_ex = float(exit_px_override)
    elif truncated:
        p_ex = float(px["ac_ff"][ei_px, j])
    else:
        p_ex = p_in * (1.0 + float(gross_ret))

    segs: list[tuple[int, float]] = []
    if bi_px == ei_px:
        # Same-day (only if window ends on buy_date)
        mult = (p_ex / p_in) * c_buy_m * c_sell_m
        if buy_date in d2i_cal:
            segs.append((d2i_cal[buy_date], float(mult)))
        return float(mult - 1.0), segs

    if buy_date in d2i_cal:
        segs.append((d2i_cal[buy_date], float(c_buy_m)))
    prev_p = p_in
    for t_px in range(bi_px + 1, ei_px + 1):
        dt_s = px["cal"][t_px]
        if t_px < ei_px:
            cur_p = float(px["ac_ff"][t_px, j]) if (np.isfinite(px["ac_ff"][t_px, j]) and px["ac_ff"][t_px, j] > 0) else prev_p
            m = cur_p / prev_p
        else:
            cur_p = p_ex
            m = (cur_p / prev_p) * c_sell_m
        if dt_s in d2i_cal:
            segs.append((d2i_cal[dt_s], float(m)))
        prev_p = cur_p

    net_r = (p_ex / p_in) * c_buy_m * c_sell_m - 1.0
    return float(net_r), segs


def _recompute_jiushi_preempt(
    px: dict[str, Any],
    rec: dict[str, Any],
    preempt_dt: str,
    preempt_hhmm: int,
    fee_rt: float,
    preempt_extra_bps: float,
    cal_target: list[str],
    require_open_sellable: bool = True,
) -> tuple[bool, float, list[tuple[int, float]]]:
    """Check if all open legs of a Fangong (jiushi) basket can sell at `preempt_dt` and recompute MTM."""
    legs = json.loads(rec["legs_json"])
    t_px = px["d2i"].get(preempt_dt)
    bi_px = px["d2i"].get(rec["buy_date"])
    if t_px is None or bi_px is None:
        return False, 0.0, []

    is_0925 = preempt_hhmm <= 925
    open_legs = [lg for lg in legs if (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)]
    if require_open_sellable:
        for lg in open_legs:
            j = px["c2j"][lg["code6"]]
            if not bool(px["sell_open"][t_px, j]):
                return False, 0.0, []

    fr_m = 1.0 - preempt_extra_bps / 10000.0
    d2i_cal = {d: i for i, d in enumerate(cal_target)}
    k = len(legs)
    leg_curves: list[dict[str, float]] = []
    max_ei_px = bi_px

    for lg in legs:
        j = px["c2j"][lg["code6"]]
        b_px = float(px["ao"][bi_px, j])
        is_open_leg = (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)
        ei_lg = t_px if is_open_leg else px["d2i"][lg["exit_date"]]
        max_ei_px = max(max_ei_px, ei_lg)

        v_cur = 1.0 / k
        prev_p = b_px
        curve: dict[str, float] = {}
        for t in range(bi_px, ei_lg + 1):
            dt_s = px["cal"][t]
            if t < ei_lg:
                c_p = float(px["ac_ff"][t, j]) if (np.isfinite(px["ac_ff"][t, j]) and px["ac_ff"][t, j] > 0) else prev_p
                v_cur *= (c_p / prev_p)
                prev_p = c_p
            else:
                if is_open_leg:
                    op_p = float(px["ao"][t, j])
                    cl_p = float(px["ac_ff"][t, j]) if (np.isfinite(px["ac_ff"][t, j]) and px["ac_ff"][t, j] > 0) else op_p
                    e_p = (op_p if is_0925 else min(op_p, cl_p)) * fr_m
                else:
                    e_p = float(px["ac_ff"][t, j])
                v_cur *= (e_p / prev_p) * (1.0 - fee_rt)
            curve[dt_s] = v_cur
        leg_curves.append((ei_lg, curve, v_cur))

    p_prev = 1.0
    segs: list[tuple[int, float]] = []
    for t in range(bi_px, max_ei_px + 1):
        dt_s = px["cal"][t]
        p_cur = sum((cv[dt_s] if t <= ei_lg else v_end) for ei_lg, cv, v_end in leg_curves)
        if dt_s in d2i_cal:
            segs.append((d2i_cal[dt_s], float(p_cur / p_prev)))
        p_prev = p_cur
    return True, float(p_prev - 1.0), segs


def _prep_v23_queues(
    v23_pools: dict[str, Any],
    fee_mode: str = "030",
    allowed_strats: set[str] | None = None,
    strat_rank_map: dict[str, int] | None = None,
    use_v23_native_order: bool = True,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict[str, list[dict]]]:
    """Prepare morning candidate queues matching V23.0 exact causality (or custom rank order)."""
    blk = v23_pools["pools_by_fee"][fee_mode]
    pool6 = blk["pool6"].copy()
    ut_df = blk["ut_df"].copy()
    ep45 = blk["ep45"].copy()
    fg_df = blk["fangong"].copy()

    if allowed_strats is not None:
        pool6 = pool6[pool6["strategy"].isin(allowed_strats)].copy()
        ut_df = ut_df[ut_df["strategy"].isin(allowed_strats)].copy()
        ep45 = ep45[ep45["strategy"].isin(allowed_strats)].copy()
        fg_df = fg_df[fg_df["strategy"].isin(allowed_strats)].copy()

    base_df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
    if not base_df.empty:
        base_df["prio"] = base_df["tier"].map(S2C_MAP).fillna(999).astype(float)
        base_df = base_df[base_df["prio"] < 999].copy()
        if strat_rank_map is not None and not use_v23_native_order:
            base_df["rank_val"] = base_df["strategy"].map(strat_rank_map).astype(float)
            base_df["phase"] = 0
            sort_cols = ["buy_date", "rank_val", "buy_hhmm", "score", "code6"]
            sort_asc = [True, True, True, False, True]
        else:
            is_s = base_df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
            base_df["phase"] = np.where((base_df["buy_hhmm"] == 925) | is_s, 0, 1)
            base_df["rank_val"] = base_df["strategy"].map(strat_rank_map) if strat_rank_map else base_df["prio"]
            sort_cols = ["buy_date", "phase", "prio", "score", "buy_hhmm", "code6"]
            sort_asc = [True, True, True, False, True, True]
        base_df = base_df.sort_values(sort_cols, ascending=sort_asc, kind="mergesort")
        by_dt_b = {dt: grp.to_dict("records") for dt, grp in base_df.groupby("buy_date", sort=False)}
    else:
        by_dt_b = {}

    if not ep45.empty:
        ep45["rank_val"] = ep45["strategy"].map(strat_rank_map) if strat_rank_map else 7.0
        ep45 = ep45.sort_values(["buy_date", "score", "buy_hhmm", "code6"], ascending=[True, False, True, True], kind="mergesort")
        by_dt_e = {dt: grp.to_dict("records") for dt, grp in ep45.groupby("buy_date", sort=False)}
    else:
        by_dt_e = {}

    if not fg_df.empty:
        fg_df["rank_val"] = fg_df["strategy"].map(strat_rank_map) if strat_rank_map else 8.0
        fg_df["is_untrig"] = False
        by_dt_j = {dt: grp.to_dict("records") for dt, grp in fg_df.groupby("buy_date", sort=False)}
    else:
        by_dt_j = {}

    return by_dt_b, by_dt_e, by_dt_j


def run_ten_strategy_single_slot(
    cal: list[str],
    px: dict[str, Any],
    v23_pools: dict[str, Any],
    e3_cand: pd.DataFrame | None = None,
    e2_cand: pd.DataFrame | None = None,
    strat_ranks: dict[str, int] | None = None,
    allowed_v23: set[str] | None = None,
    v23_fee_mode: str = "030",
    e3_fee_bps: float = 50.0,
    e2_fee_bps: float = 30.0,
    e2_cooldown_days: int = 20,
    preempt_trigger_mode: str = "CONFIRMED_0925",
    preempt_extra_bps: float = 0.0,
    allow_eod_preempt_e2_e3: bool = False,
    use_v23_native_order: bool = True,
) -> dict[str, Any]:
    """
    Strictly causal 10-strategy 100%-capital single-slot simulator.
    - Morning V23 strategies enter at 09:25..11:30 when slot is open (or preempt lower-rank E3/E2/jiushi).
    - E3 and E2 enter at 14:55 close when slot is cash-free at 14:55.
    - Never uses future knowledge; checks sell_open at 09:25 before any preemption swap.
    """
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    ranks = strat_ranks or {
        "3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "jiushi": 8,
        "E3": 9, "E2": 10,
    }

    by_dt_b, by_dt_e, by_dt_j = _prep_v23_queues(
        v23_pools, fee_mode=v23_fee_mode, allowed_strats=allowed_v23,
        strat_rank_map=ranks, use_v23_native_order=use_v23_native_order,
    )

    eod_by_dt: dict[str, list[dict]] = {}
    if e3_cand is not None and not e3_cand.empty:
        sub3 = e3_cand[e3_cand["buy_date"].isin(d2i_cal)].sort_values(["buy_date", "score", "code6"], ascending=[True, False, True])
        for dt, grp in sub3.groupby("buy_date", sort=False):
            eod_by_dt.setdefault(dt, []).extend(grp.to_dict("records"))
    if e2_cand is not None and not e2_cand.empty:
        sub2 = e2_cand[e2_cand["buy_date"].isin(d2i_cal)].sort_values(["buy_date", "score", "tie_val", "code6"], ascending=[True, False, False, False])
        for dt, grp in sub2.groupby("buy_date", sort=False):
            eod_by_dt.setdefault(dt, []).extend(grp.to_dict("records"))

    for dt in eod_by_dt:
        eod_by_dt[dt].sort(key=lambda r: (ranks[r["strategy"]], -float(r["score"]), -float(r.get("tie_val", 0.0)), str(r["code6"])))

    taken: list[dict[str, Any]] = []
    waits: list[dict[str, Any]] = []
    swaps: list[dict[str, Any]] = []
    limitdown_blocked: list[dict[str, Any]] = []

    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0
    cd_until_e2: dict[str, int] = {}

    def _enter_v23(r: dict[str, Any]) -> None:
        nonlocal cur_hold, cur_ed, cur_eh
        segs_raw = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else r["mtm_pairs_json"]
        rec = dict(r)
        rec["mtm_segs"] = [(d2i_cal[str(d_s)[:10]], float(m)) for d_s, m in segs_raw if str(d_s)[:10] in d2i_cal]
        # Truncate safely if exit_date > cal[-1]
        if rec["exit_date"] > cal[-1]:
            rec["exit_date"] = cal[-1]
            rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
        rec["preempted_by"] = None
        taken.append(rec)
        cur_hold = rec
        cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])

    for ti, dt in enumerate(cal):
        grp_b = by_dt_b.get(dt, [])
        grp_e = by_dt_e.get(dt, [])
        grp_j = by_dt_j.get(dt, [])

        # Clear cur_hold flag if it already exited before today (or will exit today naturally without morning preemption)
        if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
            cur_hold = None

        # Step 1: Morning preemption check if holding jiushi / E3 / E2 overnight
        if cur_hold is not None and cur_hold["strategy"] in ("jiushi", "E3", "E2") and dt > cur_hold["buy_date"]:
            hold_strat = cur_hold["strategy"]
            hold_rank = ranks[hold_strat]
            held_codes = set(str(cur_hold["code6"]).split("|"))

            # Build ordered morning queue for day dt
            morn_cands = grp_b + grp_e + ([] if hold_strat == "jiushi" else grp_j)
            preempt_cand = None
            for cand in morn_cands:
                c_rank = ranks[cand["strategy"]]
                if c_rank >= hold_rank:
                    continue
                if str(cand["code6"]) in held_codes:
                    continue
                is_ut = bool(cand.get("is_untrig", False))
                bh = int(cand["buy_hhmm"])
                tier_s = str(cand.get("tier", ""))
                if hold_strat == "jiushi":
                    # Match exact V23 jiushi preemption rule
                    ok = (not is_ut) or (tier_s in {"3to4_S(>=102)", "high_S(>=96)"})
                else:
                    if preempt_trigger_mode == "CONFIRMED_0925":
                        ok = (not is_ut) and (bh <= 925)
                    elif preempt_trigger_mode == "V23_ALL_HIGH_RANK":
                        ok = (not is_ut) or (tier_s in {"3to4_S(>=102)", "high_S(>=96)"})
                    else:
                        ok = (not is_ut) and (bh <= 925)
                if ok:
                    preempt_cand = cand
                    break

            if preempt_cand is not None:
                bh_new = int(preempt_cand["buy_hhmm"])
                tier_new = str(preempt_cand.get("tier", ""))
                is_0925_known = (bh_new <= 925) or (tier_new in {"3to4_S(>=102)", "high_S(>=96)"})
                eh_ex = 925 if is_0925_known else bh_new

                if hold_strat == "jiushi":
                    ok_sell, new_ret, new_segs = _recompute_jiushi_preempt(
                        px, cur_hold, dt, eh_ex,
                        fee_rt=float(v23_fee_mode) / 10000.0,
                        preempt_extra_bps=preempt_extra_bps,
                        cal_target=cal,
                        require_open_sellable=True,
                    )
                else:
                    t_px = px["d2i"][dt]
                    j_h = px["c2j"][cur_hold["code6"]]
                    ok_sell = bool(px["sell_open"][t_px, j_h])
                    if ok_sell:
                        op_p = float(px["ao"][t_px, j_h])
                        cl_p = float(px["ac_ff"][t_px, j_h]) if np.isfinite(px["ac_ff"][t_px, j_h]) else op_p
                        ex_px = (op_p if is_0925_known else min(op_p, cl_p)) * (1.0 - preempt_extra_bps / 10000.0)
                        fee_use = (e3_fee_bps if hold_strat == "E3" else e2_fee_bps) / 10000.0
                        f_style = "half_split" if hold_strat == "E2" else "mult"
                        new_ret, new_segs = build_eod_trade_segments(
                            px, cur_hold["code6"], cur_hold["buy_date"], dt, 0.0, fee_use,
                            cal, fee_style=f_style, exit_px_override=ex_px, exit_at_open=True,
                        )
                    else:
                        new_ret, new_segs = 0.0, []

                if ok_sell:
                    orig_ret = float(cur_hold["net_ret"])
                    orig_ex = str(cur_hold["exit_date"])
                    cur_hold["net_ret"] = float(new_ret)
                    cur_hold["mtm_segs"] = new_segs
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = int(eh_ex)
                    cur_hold["exit_rsn"] = f"PREEMPT_{preempt_cand['strategy']}_{eh_ex}"
                    cur_hold["preempted_by"] = f"{preempt_cand['strategy']}:{preempt_cand['code6']}"
                    if hold_strat == "E2" and e2_cooldown_days > 0 and new_ret <= -0.05:
                        cd_until_e2[cur_hold["code6"]] = max(cd_until_e2.get(cur_hold["code6"], -9999), px["d2i"][dt] + e2_cooldown_days)
                    swaps.append({
                        "swap_date": dt, "sold_strat": hold_strat, "sold_code": cur_hold["code6"],
                        "sold_name": cur_hold.get("name", ""), "sold_buy_date": cur_hold["buy_date"],
                        "sold_orig_exit": orig_ex, "sold_orig_ret_pct": round(orig_ret * 100.0, 2),
                        "sold_preempt_ret_pct": round(float(new_ret) * 100.0, 2),
                        "preempt_by_strat": preempt_cand["strategy"], "preempt_by_code": preempt_cand["code6"],
                        "preempt_is_untrig": bool(preempt_cand.get("is_untrig", False)),
                    })
                    cur_hold = None
                    cur_ed = dt
                    cur_eh = 924 if is_0925_known else (bh_new - 1)
                else:
                    limitdown_blocked.append({
                        "date": dt, "held_strat": hold_strat, "held_code": cur_hold["code6"],
                        "blocked_strat": preempt_cand["strategy"], "blocked_code": preempt_cand["code6"],
                    })

        # Step 2: Normal V23 Morning Entries (by_dt_b -> by_dt_e -> by_dt_j)
        picked_morn = False
        for r in grp_b:
            if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh):
                if bool(r.get("is_untrig", False)):
                    waits.append({"buy_date": dt, "strategy": r["strategy"], "tier": r["tier"], "code6": r["code6"]})
                    cur_hold = None
                    cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
                else:
                    _enter_v23(r)
                picked_morn = True
                break

        if not picked_morn:
            for r in grp_e:
                if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh):
                    _enter_v23(r)
                    picked_morn = True
                    break

        if not picked_morn:
            for r in grp_j:
                if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh):
                    _enter_v23(r)
                    picked_morn = True
                    break

        # Step 3: EOD (14:55) check for E3 / E2 when slot is cash-free at 14:55
        if allow_eod_preempt_e2_e3 and cur_hold is not None and cur_hold["strategy"] in ("E3", "E2") and dt > cur_hold["buy_date"] and dt in eod_by_dt:
            # Optional EOD preempt between E3 and E2
            for cand in eod_by_dt[dt]:
                if ranks[cand["strategy"]] < ranks[cur_hold["strategy"]]:
                    if cand["strategy"] == "E2" and e2_cooldown_days > 0 and px["d2i"][dt] <= cd_until_e2.get(cand["code6"], -9999):
                        continue
                    t_px = px["d2i"][dt]
                    j_h = px["c2j"][cur_hold["code6"]]
                    if bool(px["sell_close"][t_px, j_h]):
                        ex_px = float(px["ac_ff"][t_px, j_h]) * (1.0 - preempt_extra_bps / 10000.0)
                        fee_use = (e3_fee_bps if cur_hold["strategy"] == "E3" else e2_fee_bps) / 10000.0
                        f_style = "half_split" if cur_hold["strategy"] == "E2" else "mult"
                        new_ret, new_segs = build_eod_trade_segments(
                            px, cur_hold["code6"], cur_hold["buy_date"], dt, 0.0, fee_use,
                            cal, fee_style=f_style, exit_px_override=ex_px,
                        )
                        cur_hold["net_ret"] = float(new_ret)
                        cur_hold["mtm_segs"] = new_segs
                        cur_hold["exit_date"] = dt
                        cur_hold["exit_hhmm"] = 1454
                        cur_hold["exit_rsn"] = f"PREEMPT_{cand['strategy']}_1455"
                        cur_hold["preempted_by"] = f"{cand['strategy']}:{cand['code6']}"
                        cur_hold = None
                        cur_ed, cur_eh = dt, 1454
                    break

        if ((not cur_ed) or (dt > cur_ed) or (dt == cur_ed and 1455 > cur_eh)) and (ti < T - 1) and (dt in eod_by_dt):
            t_px = px["d2i"][dt]
            for cand in eod_by_dt[dt]:
                st = cand["strategy"]
                if st == "E2" and e2_cooldown_days > 0 and t_px <= cd_until_e2.get(cand["code6"], -9999):
                    continue
                fee_use = (e3_fee_bps if st == "E3" else e2_fee_bps) / 10000.0
                f_style = "half_split" if st == "E2" else "mult"
                net_r, segs = build_eod_trade_segments(
                    px, cand["code6"], dt, str(cand["exit_date"]), float(cand["gross_ret"]),
                    fee_use, cal, fee_style=f_style,
                )
                if not segs:
                    continue
                act_ex = min(str(cand["exit_date"]), cal[-1])
                rec = {
                    "buy_date": dt, "buy_hhmm": 1455, "exit_date": act_ex,
                    "exit_hhmm": 1500,
                    "code6": cand["code6"], "name": cand.get("name", ""),
                    "strategy": st, "tier": st, "score": float(cand["score"]),
                    "net_ret": float(net_r), "is_untrig": False, "mtm_segs": segs,
                    "exit_rsn": str(cand.get("exit_rsn", "")) if act_ex == str(cand["exit_date"]) else "HOLDING_OPEN_EOD",
                    "preempted_by": None,
                }
                taken.append(rec)
                cur_hold = rec
                cur_ed, cur_eh = act_ex, int(rec["exit_hhmm"])
                if st == "E2" and e2_cooldown_days > 0 and act_ex == str(cand["exit_date"]):
                    rsn = str(cand.get("exit_rsn", ""))
                    if rsn.startswith(("STOP", "STALL")):
                        cd_until_e2[cand["code6"]] = max(cd_until_e2.get(cand["code6"], -9999), px["d2i"][act_ex] + e2_cooldown_days)
                break

    # Build exact daily MTM returns & verify invariants
    day_mult = np.ones(T, dtype=np.float64)
    hold_mask = np.zeros(T, dtype=bool)
    for rec in taken:
        for i_t, m in rec["mtm_segs"]:
            if 0 <= i_t < T:
                day_mult[i_t] *= float(m)
                hold_mask[i_t] = True
    dr = day_mult - 1.0

    tr_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json")} for r in taken])
    if not tr_df.empty:
        tr_df["hold_days"] = [d2i_cal[r.exit_date] - d2i_cal[r.buy_date] for r in tr_df.itertuples(index=False)]
        assert (tr_df["exit_date"] > tr_df["buy_date"]).all(), "T+0 VIOLATION"
        for idx_i in range(1, len(tr_df)):
            p, c = tr_df.iloc[idx_i - 1], tr_df.iloc[idx_i]
            if pd.notna(p.get("preempted_by")) and p["exit_date"] == c["buy_date"]:
                assert int(c["buy_hhmm"]) >= int(p["exit_hhmm"]), f"Preempt overlap at {idx_i}"
            else:
                assert (c["buy_date"], int(c["buy_hhmm"])) > (p["exit_date"], int(p["exit_hhmm"])), f"Slot overlap at {idx_i}"

    nav_dr = float(np.prod(1.0 + dr))
    nav_tr = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float))) if not tr_df.empty else 1.0
    mtm_rel_err = abs(nav_dr - nav_tr) / max(1.0, nav_tr)
    assert mtm_rel_err < 1e-8, f"MTM tie-out mismatch: dr={nav_dr} vs tr={nav_tr}"

    return {
        "trades_df": tr_df,
        "trade_segs": [list(r["mtm_segs"]) for r in taken],
        "dr": dr,
        "hold_mask": hold_mask,
        "waits": waits,
        "swaps": swaps,
        "limitdown_blocked": limitdown_blocked,
        "mtm_rel_err": float(mtm_rel_err),
    }


def simulate_dual_track_rebal(
    dr_a: np.ndarray,
    dr_b: np.ndarray,
    w_a: float,
    w_b: float,
    cal: list[str],
    rebal_mode: str = "DAILY",
    rebal_fee_bps: float = 30.0,
    dr_c: np.ndarray | None = None,
    w_c: float = 0.0,
) -> dict[str, Any]:
    """
    Simulate independent parallel sleeves under Daily Rebalance, Quarterly Rebalance,
    or Buy-and-Hold (No Rebalance Drift). Strictly zero leverage (w_a + w_b + w_c == 1.0).
    """
    assert abs((w_a + w_b + w_c) - 1.0) < 1e-9
    T = len(cal)
    w_hist = np.zeros((T, 3), dtype=np.float64)
    w_hist[:, 0] = w_a
    w_hist[:, 1] = w_b
    w_hist[:, 2] = w_c
    if rebal_mode == "DAILY":
        dr = w_a * dr_a + w_b * dr_b + (w_c * dr_c if dr_c is not None else 0.0)
        return {"dr": dr, "rebal_events": T - 1, "tot_rebal_turnover": 0.0, "w_hist": w_hist}

    eq_a, eq_b, eq_c = float(w_a), float(w_b), float(w_c)
    dr = np.zeros(T, dtype=np.float64)
    prev_q = f"{cal[0][:4]}Q{(int(cal[0][5:7]) - 1) // 3 + 1}"
    rebal_events = 0
    tot_to = 0.0
    fee = rebal_fee_bps / 10000.0

    for t in range(T):
        prev_tot = eq_a + eq_b + eq_c
        cur_q = f"{cal[t][:4]}Q{(int(cal[t][5:7]) - 1) // 3 + 1}"
        if rebal_mode == "QUARTERLY" and cur_q != prev_q:
            tgt_a, tgt_b, tgt_c = w_a * prev_tot, w_b * prev_tot, w_c * prev_tot
            turnover = 0.5 * (abs(tgt_a - eq_a) + abs(tgt_b - eq_b) + abs(tgt_c - eq_c))
            cost = turnover * fee
            net_tot = prev_tot - cost
            eq_a, eq_b, eq_c = w_a * net_tot, w_b * net_tot, w_c * net_tot
            tot_to += turnover / max(prev_tot, 1e-12)
            rebal_events += 1
        prev_q = cur_q

        cur_tot_pre = max(eq_a + eq_b + eq_c, 1e-12)
        w_hist[t, 0] = eq_a / cur_tot_pre
        w_hist[t, 1] = eq_b / cur_tot_pre
        w_hist[t, 2] = eq_c / cur_tot_pre

        eq_a *= (1.0 + float(dr_a[t]))
        eq_b *= (1.0 + float(dr_b[t]))
        if dr_c is not None:
            eq_c *= (1.0 + float(dr_c[t]))
        end_tot = eq_a + eq_b + eq_c
        dr[t] = end_tot / max(prev_tot, 1e-12) - 1.0

    return {"dr": dr, "rebal_events": rebal_events, "tot_rebal_turnover": round(tot_to, 3), "w_hist": w_hist}


def simulate_two_slot_synergy(
    cal: list[str],
    px: dict[str, Any],
    v23_pools: dict[str, Any],
    e3_cand: pd.DataFrame | None,
    e2_cand: pd.DataFrame | None,
    mode: str = "DYNAMIC_CASH_SHARE",
    swing_cap: float = 0.50,
    v23_cap: float = 1.00,
    swing_order: tuple[str, ...] = ("E3", "E2"),
    v23_idle_min_days: int = 0,
    v23_fee_mode: str = "030",
    e3_fee_bps: float = 50.0,
    e2_fee_bps: float = 30.0,
    e2_cooldown_days: int = 20,
) -> dict[str, Any]:
    """
    Strictly <=100% zero-leverage 2-slot account:
      - Slot 1 (V23 morning strategies) never gets interrupted or misses a signal.
      - Slot 2 (E3 > E2 close 14:55 swing) never gets preempted prematurely by V23.
      - mode='DEDICATED_50_50': V23 capped at 50% equity, Swing capped at 50% equity (shared cash pool).
      - mode='DYNAMIC_CASH_SHARE': V23 uses up to min(cash, v23_cap * equity), Swing uses up to min(cash_after_reserve, swing_cap * equity),
        always keeping at least (1 - swing_cap) of equity ready for V23 when Swing is active.
    """
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    by_dt_b, by_dt_e, by_dt_j = _prep_v23_queues(v23_pools, fee_mode=v23_fee_mode, use_v23_native_order=True)

    sw_rank = {s: idx for idx, s in enumerate(swing_order)}
    eod_by_dt: dict[str, list[dict]] = {}
    if e3_cand is not None and not e3_cand.empty and "E3" in sw_rank:
        for dt, grp in e3_cand[e3_cand["buy_date"].isin(d2i_cal)].groupby("buy_date", sort=False):
            eod_by_dt.setdefault(dt, []).extend(grp.to_dict("records"))
    if e2_cand is not None and not e2_cand.empty and "E2" in sw_rank:
        for dt, grp in e2_cand[e2_cand["buy_date"].isin(d2i_cal)].groupby("buy_date", sort=False):
            eod_by_dt.setdefault(dt, []).extend(grp.to_dict("records"))
    for dt in eod_by_dt:
        eod_by_dt[dt].sort(key=lambda r: (sw_rank[r["strategy"]], -float(r["score"]), -float(r.get("tie_val", 0.0)), str(r["code6"])))

    cash = 1.0
    v23_pos: dict[str, Any] | None = None
    sw_pos: dict[str, Any] | None = None
    v23_ed, v23_eh = "", 0
    sw_ed, sw_eh = "", 0
    v23_idle_streak = 0
    cd_until_e2: dict[str, int] = {}

    dr = np.zeros(T, dtype=np.float64)
    exp_daily = np.zeros(T, dtype=np.float64)
    active_mask = np.zeros(T, dtype=bool)
    taken_v23: list[dict[str, Any]] = []
    taken_sw: list[dict[str, Any]] = []

    def _cur_equity() -> float:
        return cash + (v23_pos["val"] if v23_pos is not None else 0.0) + (sw_pos["val"] if sw_pos is not None else 0.0)

    for ti, dt in enumerate(cal):
        prev_eq = _cur_equity()
        day_port_contrib = 0.0

        # 1) Morning jiushi preemption inside V23 slot itself (strictly matches V23 internal rule)
        grp_b = by_dt_b.get(dt, [])
        grp_e = by_dt_e.get(dt, [])
        grp_j = by_dt_j.get(dt, [])

        if v23_pos is not None and v23_pos["rec"]["strategy"] == "jiushi" and dt > v23_pos["rec"]["buy_date"] and (v23_ed > dt or (v23_ed == dt and v23_eh > 925)):
            morn_c = grp_b + grp_e
            pc = None
            for cand in morn_c:
                if (not bool(cand.get("is_untrig", False))) or (str(cand.get("tier", "")) in {"3to4_S(>=102)", "high_S(>=96)"}):
                    if str(cand["code6"]) not in set(str(v23_pos["rec"]["code6"]).split("|")):
                        pc = cand
                        break
            if pc is not None:
                is_0925 = (int(pc["buy_hhmm"]) <= 925) or (str(pc.get("tier", "")) in {"3to4_S(>=102)", "high_S(>=96)"})
                eh_ex = 925 if is_0925 else int(pc["buy_hhmm"])
                ok_s, nr_j, segs_j = _recompute_jiushi_preempt(
                    px, v23_pos["rec"], dt, eh_ex, fee_rt=float(v23_fee_mode) / 10000.0,
                    preempt_extra_bps=0.0, cal_target=cal, require_open_sellable=True,
                )
                if ok_s:
                    # Apply exit day segment of preempted jiushi to v23_pos["val"]
                    seg_mp = dict(segs_j)
                    old_val = v23_pos["val"]
                    m_j = seg_mp.get(ti, 1.0)
                    v23_pos["val"] *= m_j
                    d_r = float(old_val * (m_j - 1.0) / max(prev_eq, 1e-12))
                    v23_pos["rec"]["_port_segs"].append((ti, d_r))
                    day_port_contrib += d_r
                    active_mask[ti] = True
                    cash += v23_pos["val"]
                    v23_pos["rec"]["net_ret"] = float(nr_j)
                    v23_pos["rec"]["exit_date"] = dt
                    v23_pos["rec"]["exit_hhmm"] = int(eh_ex)
                    v23_pos = None
                    v23_ed = dt
                    v23_eh = 924 if is_0925 else (int(pc["buy_hhmm"]) - 1)

        # 1b) Settle V23 position that naturally exits at 09:25 BEFORE morning >09:25 entries
        settled_v23_0925_today = False
        if v23_pos is not None and ti >= v23_pos["ex_ti"] and int(v23_pos["rec"]["exit_hhmm"]) <= 925:
            old_val = v23_pos["val"]
            m_v = v23_pos["seg_mp"].get(ti, 1.0)
            v23_pos["val"] *= m_v
            d_r = float(old_val * (m_v - 1.0) / max(prev_eq, 1e-12))
            v23_pos["rec"]["_port_segs"].append((ti, d_r))
            day_port_contrib += d_r
            active_mask[ti] = True
            cash += v23_pos["val"]
            v23_pos = None
            settled_v23_0925_today = True

        # 2) V23 Morning entry
        if v23_pos is None:
            picked = False
            for src_grp in (grp_b, grp_e, grp_j):
                if picked:
                    break
                for r in src_grp:
                    if (not v23_ed) or (dt > v23_ed) or (dt == v23_ed and int(r["buy_hhmm"]) > v23_eh):
                        if bool(r.get("is_untrig", False)):
                            v23_ed, v23_eh = str(r["exit_date"]), int(r["exit_hhmm"])
                        else:
                            eq_now = _cur_equity()
                            alloc = min(cash, v23_cap * eq_now)
                            if alloc > 1e-9:
                                cash -= alloc
                                segs_raw = json.loads(r["mtm_pairs_json"])
                                seg_mp = {d2i_cal[str(d_s)[:10]]: float(m) for d_s, m in segs_raw if str(d_s)[:10] in d2i_cal}
                                act_ex = min(str(r["exit_date"]), cal[-1])
                                rec = {k: v for k, v in r.items() if k != "mtm_pairs_json"}
                                rec["exit_date"] = act_ex
                                rec["slot"] = "V23_SLOT"
                                rec["alloc_w"] = round(alloc / max(eq_now, 1e-12), 4)
                                rec["_port_segs"] = []
                                v23_pos = {"rec": rec, "val": alloc, "seg_mp": seg_mp, "ex_ti": d2i_cal[act_ex]}
                                taken_v23.append(rec)
                                v23_ed, v23_eh = act_ex, int(r["exit_hhmm"])
                        picked = True
                        break

        # 3) Advance V23 position MTM for day ti & settle if exiting today (>09:25)
        locked_1500_cash = 0.0
        if v23_pos is not None:
            old_val = v23_pos["val"]
            m_v = v23_pos["seg_mp"].get(ti, 1.0)
            v23_pos["val"] *= m_v
            d_r = float(old_val * (m_v - 1.0) / max(prev_eq, 1e-12))
            v23_pos["rec"]["_port_segs"].append((ti, d_r))
            day_port_contrib += d_r
            active_mask[ti] = True
            v23_idle_streak = 0
            if ti >= v23_pos["ex_ti"]:
                if int(v23_pos["rec"]["exit_hhmm"]) > 1455:
                    locked_1500_cash = v23_pos["val"]
                cash += v23_pos["val"]
                v23_pos = None
        elif not settled_v23_0925_today:
            v23_idle_streak += 1
        else:
            v23_idle_streak = 0

        # 4) Advance Swing (E3/E2) position MTM for day ti (if held from prior day) & settle if exiting today
        if sw_pos is not None and ti > sw_pos["ent_ti"]:
            old_val = sw_pos["val"]
            m_s = sw_pos["seg_mp"].get(ti, 1.0)
            sw_pos["val"] *= m_s
            d_r = float(old_val * (m_s - 1.0) / max(prev_eq, 1e-12))
            sw_pos["rec"]["_port_segs"].append((ti, d_r))
            day_port_contrib += d_r
            active_mask[ti] = True
            if ti >= sw_pos["ex_ti"]:
                if int(sw_pos["rec"]["exit_hhmm"]) > 1455:
                    locked_1500_cash += sw_pos["val"]
                cash += sw_pos["val"]
                sw_pos = None

        # 5) 14:55 Swing Entry (when Swing slot is idle and cash >= threshold)
        cash_at_1455 = cash - locked_1500_cash
        can_sw_enter = (sw_pos is None) and ((not sw_ed) or (dt > sw_ed) or (dt == sw_ed and 1455 > sw_eh)) and (ti < T - 1)
        if swing_cap > 1e-6 and can_sw_enter and (v23_idle_streak >= v23_idle_min_days) and (dt in eod_by_dt):
            t_px = px["d2i"][dt]
            for cand in eod_by_dt[dt]:
                st = cand["strategy"]
                if st == "E2" and e2_cooldown_days > 0 and t_px <= cd_until_e2.get(cand["code6"], -9999):
                    continue
                eq_now = _cur_equity()
                avail_for_sw = min(cash_at_1455, swing_cap * eq_now)
                if avail_for_sw <= 0.05 * eq_now:
                    break
                fee_use = (e3_fee_bps if st == "E3" else e2_fee_bps) / 10000.0
                f_style = "half_split" if st == "E2" else "mult"
                net_r, segs = build_eod_trade_segments(
                    px, cand["code6"], dt, str(cand["exit_date"]), float(cand["gross_ret"]),
                    fee_use, cal, fee_style=f_style,
                )
                if not segs:
                    continue
                seg_mp = dict(segs)
                act_ex = min(str(cand["exit_date"]), cal[-1])
                cash -= avail_for_sw
                m_eod = seg_mp.get(ti, 1.0)
                val_eod = avail_for_sw * m_eod
                d_r = float(avail_for_sw * (m_eod - 1.0) / max(prev_eq, 1e-12))
                day_port_contrib += d_r
                active_mask[ti] = True
                rec = {
                    "buy_date": dt, "buy_hhmm": 1455, "exit_date": act_ex,
                    "exit_hhmm": 1500,
                    "code6": cand["code6"], "name": cand.get("name", ""),
                    "strategy": st, "tier": st, "score": float(cand["score"]),
                    "net_ret": float(net_r), "slot": "SWING_SLOT",
                    "alloc_w": round(avail_for_sw / max(eq_now, 1e-12), 4),
                    "exit_rsn": str(cand.get("exit_rsn", "")) if act_ex == str(cand["exit_date"]) else "HOLDING_OPEN_EOD",
                    "_port_segs": [(ti, d_r)],
                }
                sw_pos = {"rec": rec, "val": val_eod, "seg_mp": seg_mp, "ent_ti": ti, "ex_ti": d2i_cal[act_ex]}
                taken_sw.append(rec)
                sw_ed, sw_eh = act_ex, int(rec["exit_hhmm"])
                if st == "E2" and e2_cooldown_days > 0 and act_ex == str(cand["exit_date"]):
                    if str(cand.get("exit_rsn", "")).startswith(("STOP", "STALL")):
                        cd_until_e2[cand["code6"]] = max(cd_until_e2.get(cand["code6"], -9999), px["d2i"][act_ex] + e2_cooldown_days)
                break

        end_eq = _cur_equity()
        assert cash >= -1e-9, f"Negative cash violation: {cash}"
        inv_w = (end_eq - cash) / max(end_eq, 1e-12)
        assert inv_w <= 1.000001, f"Leverage violation: {inv_w}"
        exp_daily[ti] = inv_w
        dr[ti] = end_eq / max(prev_eq, 1e-12) - 1.0
        assert abs(day_port_contrib - dr[ti]) < 1e-11, f"Port delta mismatch at {dt}: {day_port_contrib} vs {dr[ti]}"

    all_tr = taken_v23 + taken_sw
    all_tr.sort(key=lambda r: (str(r["buy_date"]), int(r["buy_hhmm"]), str(r.get("slot", ""))))
    trade_port_segs = [list(r.pop("_port_segs")) for r in all_tr]
    tr_df = pd.DataFrame(all_tr).reset_index(drop=True) if all_tr else pd.DataFrame()
    if not tr_df.empty:
        tr_df["hold_days"] = [d2i_cal[r.exit_date] - d2i_cal[r.buy_date] for r in tr_df.itertuples(index=False)]
        assert (tr_df["exit_date"] > tr_df["buy_date"]).all(), "T+0 VIOLATION"

    return {
        "trades_df": tr_df,
        "trade_port_segs": trade_port_segs,
        "dr": dr,
        "exp_daily": exp_daily,
        "hold_mask": active_mask,
        "n_v23": len(taken_v23),
        "n_swing": len(taken_sw),
    }
