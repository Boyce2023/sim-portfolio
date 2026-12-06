#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_yf_sim_engine.py — Exact S4 single-slot simulator with 09:25 20cm bridge yield & real limit-down lock."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _sim_engine as sim  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import stage2_sorting_experiments as s2_v25  # noqa: E402

PRIO_MAP_BASE = {
    "3to4": 1.0, "high": 2.0, "pry": 3.0, "2to3": 4.0,
    "1to2": 5.0, "20cm": 6.0, "4to5": 7.0, "jiushi": 8.0, "20cm_tail": 9.0,
}


def make_rank_key(
    use_zero_code6: bool = True,
    l2_mid_prio: float | None = None,
) -> Callable[[dict[str, Any], str, Any], tuple]:
    """Build deterministic S4 rank key. If l2_mid_prio is set, 20cm_l2_mid ranks at (0, 0, l2_mid_prio, ...)."""
    def _key(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        st = r["strategy"]
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", st))
        tie_last = -float(r.get("tie_amt_bps", 0.0)) if use_zero_code6 else str(r["code6"])
        if st == "20cm_l2_mid" and l2_mid_prio is not None:
            return (0, 0, float(l2_mid_prio), -sc, bh, tie_last)
        if st == "4to5":
            return (1, 7.0, 0.0, bh, tie_last)
        if st == "jiushi":
            return (2, 8.0, 0.0, bh, tie_last)
        if st == "20cm_tail":
            return (3, 9.0, -sc, bh, tie_last)
        is_s = tier in ("3to4_S(>=102)", "high_S(>=96)")
        phase = 0 if (bh == 925 or is_s) else 1
        prio = PRIO_MAP_BASE.get(st, 9.0)
        return (0, phase, prio, -sc, bh, tie_last)
    return _key


def _should_keep_strong_20cm(
    policy: str,
    cur_hold: dict[str, Any],
    dc: dict[str, Any],
    dt: str,
) -> bool:
    """Strictly causal 09:25 check whether held 20cm has already turned strong and should NOT yield."""
    if policy == "none":
        return True
    if policy in ("always", "always_925only"):
        return False
    k = dc["d2i"].get(dt)
    if k is None or k <= 0:
        return False
    prev_is_zt = bool(dc["is_zt"][k - 1])
    prev_c = float(dc["close"][k - 1])
    op_r = (float(dc["open"][k]) / prev_c - 1.0) if prev_c > 0 else 0.0
    if policy == "keep_zt":
        return prev_is_zt
    if policy == "keep_gap3":
        return prev_is_zt or (op_r >= 0.03)
    if policy == "keep_gap5":
        return prev_is_zt or (op_r >= 0.05)
    if policy == "keep_b2_or_gap3":
        return prev_is_zt or bool(cur_hold.get("is_b2_multiday", False)) or (op_r >= 0.03)
    if policy == "keep_zt_or_b2":
        return prev_is_zt or bool(cur_hold.get("is_b2_multiday", False))
    return False


def _recompute_20cm_yield_0925(
    dc: dict[str, Any],
    rec: dict[str, Any],
    yield_dt: str,
    fee_rt: float,
    preempt_extra_bps: float,
    d2i_cal: dict[str, int],
) -> tuple[float, list[tuple[int, float]]]:
    """Recompute exact MTM segments and net_ret when selling held 20cm at `yield_dt` 09:25 open."""
    bd = str(rec["buy_date"])[:10]
    b0 = dc["d2i"][bd]
    k_ex = dc["d2i"][yield_dt]
    b_px = float(dc["ao"][b0])
    fr_m = 1.0 - preempt_extra_bps / 10000.0
    sell_adj = float(dc["ao"][k_ex]) * fr_m

    segs: list[tuple[int, float]] = []
    prev_adj = b_px
    for tk in range(b0, k_ex + 1):
        dt_s = dc["dates"][tk]
        ti = d2i_cal.get(dt_s)
        if tk < k_ex:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (sell_adj * (1.0 - fee_rt)) / prev_adj
        if ti is not None:
            segs.append((ti, float(m)))
    net_ret = (sell_adj / b_px) * (1.0 - fee_rt) - 1.0
    return float(net_ret), segs


def _recompute_jiushi_tf_preempt(
    cur_hold: dict[str, Any],
    dt: str,
    eh_ex: int,
    tf_data: dict[str, Any],
    fee_rt: float,
    preempt_extra_bps: float,
    d2i_cal: dict[str, int],
) -> tuple[bool, float, list[tuple[int, float]]]:
    """Recompute jiushi preemption inside True Future (>= 2026-11-12)."""
    if "leg_details" not in cur_hold:
        return False, 0.0, []
    daily_by_code = tf_data["daily_by_code"]
    b_any = tf_data["b5m"]
    fr_m = 1.0 - preempt_extra_bps / 10000.0
    leg_rets = []
    for lg in cur_hold["leg_details"]:
        c6_l = lg["code6"]
        dc_l = daily_by_code[c6_l]
        k_ex = dc_l["d2i"][dt]
        px_ex = float(dc_l["open_raw"][k_ex])
        if eh_ex > 925 and (c6_l, dt) in b_any:
            arr_l = b_any[(c6_l, dt)]
            mb = arr_l[arr_l[:, 0] >= eh_ex]
            if len(mb):
                px_ex = float(mb[0, 1])
        nr_l = (px_ex * float(dc_l["adjf"][k_ex]) * fr_m / lg["p_in"]) * (1.0 - fee_rt) - 1.0
        leg_rets.append(nr_l)
    new_ret = float(np.mean(leg_rets))
    pairs_old = json.loads(cur_hold["mtm_pairs_json"])
    kept_p = [(d2i_cal[str(d_p)[:10]], float(m_p)) for d_p, m_p in pairs_old if str(d_p)[:10] < dt and str(d_p)[:10] in d2i_cal]
    mult_so_far = float(np.prod([m_p for _, m_p in kept_p])) if kept_p else 1.0
    if dt in d2i_cal:
        kept_p.append((d2i_cal[dt], float((1.0 + new_ret) / mult_so_far)))
    return True, new_ret, kept_p


def run_unified_s4_yield_sim(
    assets: dict[str, Any],
    fee_mode: str = "030",
    extra_20cm_recs: list[dict[str, Any]] | None = None,
    preempt_policy: str = "always",  # "none"|"always"|"always_925only"|"keep_zt"|"keep_gap3"|"keep_gap5"|"keep_b2_or_gap3"|"keep_zt_or_b2"
    yield_trigger_scope: str = "any_s4",  # "any_s4" (0925 watchlist, zero peek at is_untrig) | "925_only"
    use_zero_code6: bool = True,
    l2_mid_prio: float | None = None,
    max_dt: str = ydl.OOS_HI,
) -> dict[str, Any]:
    """Run unified single-slot simulator over 2025-02-13..max_dt with exact 09:25 20cm bridge yield."""
    ra_full = assets["ra_full"]
    P = assets["P"]
    d20 = assets["d20"]
    bps_lu = assets["bps_lu"]
    cal = [d for d in assets["cal_full"] if d <= max_dt]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    fee_rt = 0.0030 if fee_mode == "030" else 0.0080
    preempt_extra_bps = 0.0 if fee_mode == "030" else 30.0
    rank_fn = make_rank_key(use_zero_code6=use_zero_code6, l2_mid_prio=l2_mid_prio)

    # 1) Assemble S4 base candidates: <= 2026-11-11 from vp_v232, >= 2026-11-12 from tf_base
    active7 = {"3to4", "high", "2to3", "1to2", "20cm", "4to5", "jiushi"}
    blk = ra_full["vp_v232"]["pools_by_fee"][fee_mode]
    p6 = blk["pool6"][(blk["pool6"]["buy_date"] >= ydl.DEV_LO) & (blk["pool6"]["buy_date"] <= min("2026-11-11", max_dt)) & blk["pool6"]["strategy"].isin(active7)].copy()
    ut = blk["ut_df"][(blk["ut_df"]["buy_date"] >= ydl.DEV_LO) & (blk["ut_df"]["buy_date"] <= min("2026-11-11", max_dt)) & blk["ut_df"]["strategy"].isin(active7)].copy()
    ep = blk["ep45"][(blk["ep45"]["buy_date"] >= ydl.DEV_LO) & (blk["ep45"]["buy_date"] <= min("2026-11-11", max_dt))].copy()
    fg = blk["fangong"][(blk["fangong"]["buy_date"] >= ydl.DEV_LO) & (blk["fangong"]["buy_date"] <= min("2026-11-11", max_dt))].copy()
    fg["is_untrig"] = False

    base_df = pd.concat([p6, ut], ignore_index=True) if not ut.empty else p6.copy()
    base_df["prio"] = base_df["tier"].map(sim.S2C_MAP).fillna(999).astype(float)
    base_df = base_df[base_df["prio"] < 999].copy()
    all_df = pd.concat([base_df, ep, fg], ignore_index=True)
    all_df["is_untrig"] = all_df["is_untrig"].fillna(False).astype(bool)
    all_df["tie_amt_bps"] = [bps_lu.get((str(bd)[:10], str(c6).zfill(6)), 0.0) for bd, c6 in zip(all_df["buy_date"], all_df["code6"])]
    all_recs = all_df.to_dict("records")

    if max_dt >= "2026-11-12":
        tb_d = assets["tf_base_030"] if fee_mode == "030" else assets["tf_base_080"]
        for sk in ("3to4", "high", "2to3", "1to2", "20cm", "4to5", "jiushi"):
            for r in tb_d.get(sk, []):
                bd_s = str(r["buy_date"])[:10]
                if "2026-11-12" <= bd_s <= max_dt:
                    rc = dict(r)
                    rc["tie_amt_bps"] = bps_lu.get((bd_s, str(rc["code6"]).zfill(6)), 0.0)
                    all_recs.append(rc)

    if extra_20cm_recs:
        for r in extra_20cm_recs:
            if ydl.DEV_LO <= str(r["buy_date"])[:10] <= max_dt:
                all_recs.append(dict(r))

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_recs:
        by_dt[str(r["buy_date"])[:10]].append(r)

    t1_s_set = {"3to4_S(>=102)", "high_S(>=96)"}
    taken: list[dict[str, Any]] = []
    waits: list[dict[str, Any]] = []
    yield_events: list[dict[str, Any]] = []
    kept_strong_events: list[dict[str, Any]] = []
    limitdown_blocked: list[dict[str, Any]] = []

    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0

    for dt in cal:
        cands_raw = by_dt.get(dt, [])
        if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
            cur_hold = None

        # Step 1a: Morning preemption for jiushi (exact M0 behavior)
        if cur_hold is not None and cur_hold["strategy"] == "jiushi" and dt > str(cur_hold["buy_date"])[:10]:
            held_codes = set(str(cur_hold["code6"]).split("|"))
            pre_pool = [
                c for c in cands_raw
                if c["strategy"] not in ("jiushi", "20cm_tail", "20cm_l2_mid")
                and str(c["code6"]) not in held_codes
                and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in t1_s_set))
            ]
            if pre_pool:
                pre_pool.sort(key=lambda r: rank_fn(r, dt, None))
                pc = pre_pool[0]
                bh_new = int(pc["buy_hhmm"])
                is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in t1_s_set)
                eh_ex = 925 if is_0925_k else bh_new
                if dt <= "2026-11-11":
                    ok_sell, new_ret, new_segs = sim._recompute_jiushi_preempt(
                        ra_full["c_assets_aug"]["px"], cur_hold, dt, eh_ex,
                        fee_rt=fee_rt, preempt_extra_bps=preempt_extra_bps,
                        cal_target=cal, require_open_sellable=True,
                    )
                else:
                    ok_sell, new_ret, new_segs = _recompute_jiushi_tf_preempt(
                        cur_hold, dt, eh_ex, P["tf_data_full"], fee_rt, preempt_extra_bps, d2i_cal,
                    )
                if ok_sell:
                    cur_hold["net_ret"] = float(new_ret)
                    cur_hold["mtm_segs"] = new_segs
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = int(eh_ex)
                    cur_hold["preempted_by"] = f"{pc['strategy']}:{pc['code6']}"
                    cur_hold = None
                    cur_ed, cur_eh = dt, (924 if is_0925_k else bh_new - 1)

        # Step 1b: Morning 09:25 yield preemption for held 20cm bridge position
        if (
            cur_hold is not None
            and cur_hold["strategy"] in ("20cm_tail", "20cm_l2_mid")
            and preempt_policy != "none"
            and dt > str(cur_hold["buy_date"])[:10]
        ):
            cur_rank_g = rank_fn(cur_hold, dt, None)[0]
            cur_rank_p = rank_fn(cur_hold, dt, None)[2]
            held_c6 = str(cur_hold["code6"]).zfill(6)
            # Strictly causal: do NOT peek at is_untrig on intraday candidates
            s4_cands = []
            for c in cands_raw:
                if c["strategy"] in ("20cm_tail", "20cm_l2_mid"):
                    continue
                if str(c["code6"]).zfill(6) == held_c6:
                    continue
                rk = rank_fn(c, dt, None)
                if (rk[0] < cur_rank_g) or (rk[0] == cur_rank_g and rk[2] < cur_rank_p):
                    if yield_trigger_scope == "925_only":
                        if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set:
                            s4_cands.append(c)
                    else:
                        s4_cands.append(c)
            if s4_cands:
                s4_cands.sort(key=lambda r: rank_fn(r, dt, None))
                pc = s4_cands[0]
                dc = d20.get(held_c6)
                sellable = ydl.is_20cm_sellable_0925(dc, dt)
                keep_strong = _should_keep_strong_20cm(preempt_policy, cur_hold, dc, dt) if dc is not None else False
                if not sellable:
                    limitdown_blocked.append({
                        "dt": dt, "held_c6": held_c6, "held_buy_dt": cur_hold["buy_date"],
                        "blocked_s4_strat": pc["strategy"], "blocked_s4_c6": pc["code6"],
                    })
                elif keep_strong:
                    k_now = dc["d2i"][dt]
                    op_r = float(dc["open"][k_now]) / float(dc["close"][k_now - 1]) - 1.0 if k_now > 0 else 0.0
                    kept_strong_events.append({
                        "dt": dt, "held_c6": held_c6, "held_name": cur_hold["name"],
                        "held_buy_dt": cur_hold["buy_date"], "held_leg": cur_hold.get("leg", ""),
                        "prev_is_zt": bool(dc["is_zt"][k_now - 1]) if k_now > 0 else False,
                        "open_ret_dt": round(op_r * 100.0, 2),
                        "held_orig_ret_pct": round(float(cur_hold["orig_net_ret"]) * 100.0, 2),
                        "skipped_s4_strat": pc["strategy"], "skipped_s4_c6": pc["code6"],
                        "skipped_s4_ret_pct": round(float(pc["net_ret"]) * 100.0, 2) if not pc.get("is_untrig") else 0.0,
                    })
                else:
                    new_ret, new_segs = _recompute_20cm_yield_0925(
                        dc, cur_hold, dt, fee_rt, preempt_extra_bps, d2i_cal,
                    )
                    ev_rec = {
                        "yield_date": dt, "epoch": "DEV_2025" if dt <= ydl.DEV_HI else "OOS_2026",
                        "held_buy_date": str(cur_hold["buy_date"])[:10],
                        "held_code6": held_c6, "held_name": cur_hold["name"],
                        "held_leg": cur_hold.get("leg", ""), "v11_branch": cur_hold.get("v11_branch", ""),
                        "orig_exit_date": str(cur_hold["orig_exit_date"])[:10],
                        "orig_exit_hhmm": int(cur_hold["orig_exit_hhmm"]),
                        "orig_net_ret": float(cur_hold["orig_net_ret"]),
                        "yield_net_ret": float(new_ret),
                        "incoming_s4_strat": pc["strategy"], "incoming_s4_code6": str(pc["code6"]),
                        "incoming_s4_name": str(pc.get("name", "")),
                        "incoming_s4_is_untrig": bool(pc.get("is_untrig", False)),
                        "incoming_s4_bh": int(pc["buy_hhmm"]),
                        "incoming_s4_ret": 0.0 if pc.get("is_untrig", False) else float(pc["net_ret"]),
                    }
                    yield_events.append(ev_rec)
                    cur_hold["net_ret"] = float(new_ret)
                    cur_hold["mtm_segs"] = new_segs
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = 925
                    cur_hold["preempted_by"] = f"{pc['strategy']}:{pc['code6']}"
                    cur_hold = None
                    cur_ed, cur_eh = dt, 924

        # Step 2: Eligible entries
        elig = [r for r in cands_raw if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        if elig:
            elig.sort(key=lambda r: rank_fn(r, dt, None))
            chosen = elig[0]
            if bool(chosen.get("is_untrig", False)):
                waits.append({"buy_date": dt, "strategy": chosen["strategy"], "code6": chosen["code6"]})
                cur_hold = None
                cur_ed, cur_eh = str(chosen["exit_date"])[:10], int(chosen["exit_hhmm"])
            else:
                segs_raw = json.loads(chosen["mtm_pairs_json"]) if isinstance(chosen["mtm_pairs_json"], str) else chosen["mtm_pairs_json"]
                rec = dict(chosen)
                rec["orig_exit_date"] = str(rec["exit_date"])[:10]
                rec["orig_exit_hhmm"] = int(rec["exit_hhmm"])
                rec["orig_net_ret"] = float(rec["net_ret"])
                rec["mtm_segs"] = [(d2i_cal[str(d_s)[:10]], float(m)) for d_s, m in segs_raw if str(d_s)[:10] in d2i_cal]
                if str(rec["exit_date"])[:10] > cal[-1]:
                    rec["exit_date"] = cal[-1]
                    rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
                rec["preempted_by"] = None
                taken.append(rec)
                cur_hold = rec
                cur_ed, cur_eh = str(rec["exit_date"])[:10], int(rec["exit_hhmm"])

    day_mult = np.ones(T, dtype=np.float64)
    hold_mask = np.zeros(T, dtype=bool)
    for rec in taken:
        for i_t, m in rec["mtm_segs"]:
            if 0 <= i_t < T:
                day_mult[i_t] *= float(m)
                hold_mask[i_t] = True
    dr = day_mult - 1.0
    tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
    if not tdf.empty:
        nav_dr = float(np.prod(1.0 + dr))
        nav_tr = float(np.prod(1.0 + tdf["net_ret"].to_numpy(float)))
        assert abs(nav_dr - nav_tr) / max(1.0, nav_tr) < 1e-6, f"MTM drift: {nav_dr} vs {nav_tr}"

    # Benchmark series on cal
    c300_map, c1000_map, _ = ydl.pdl.load_benchmarks(max_dt)
    c300 = np.zeros(T, dtype=np.float64)
    c1k = np.zeros(T, dtype=np.float64)
    off_cal = ra_full["cal_5y"].index(ydl.DEV_LO)
    n_pre = cal.index("2026-11-11") + 1 if "2026-11-11" in cal else len(cal)
    c300[:n_pre] = ra_full["c300_ret"][off_cal:off_cal + n_pre]
    c1k[:n_pre] = ra_full["c1k_ret"][off_cal:off_cal + n_pre]
    for idx_t in range(n_pre, T):
        p_dt, c_dt = cal[idx_t - 1], cal[idx_t]
        if p_dt in c300_map and c_dt in c300_map and c300_map[p_dt] > 0:
            c300[idx_t] = c300_map[c_dt] / c300_map[p_dt] - 1.0
        if p_dt in c1000_map and c_dt in c1000_map and c1000_map[p_dt] > 0:
            c1k[idx_t] = c1000_map[c_dt] / c1000_map[p_dt] - 1.0

    return {
        "cal": np.array(cal, dtype="<U10"),
        "dr": dr, "c300": c300, "c1k": c1k,
        "tdf": tdf, "hold_mask": hold_mask,
        "waits": waits, "yield_events": yield_events,
        "kept_strong_events": kept_strong_events,
        "limitdown_blocked": limitdown_blocked,
    }
