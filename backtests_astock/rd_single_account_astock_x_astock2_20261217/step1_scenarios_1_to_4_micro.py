#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_scenarios_1_to_4_micro.py — Comprehensive Empirical Audit of Scenarios 1, 2, 3, and 4."""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _saa_data_lib as lib
import _saa_sim_engine as eng

OUT = lib.OUT_DIR


def _build_a2_daily_snapshots(ctx: dict[str, Any], a2_kind: str, cal: list[str], fee_bps: float = 120.0) -> dict[str, dict[str, Any]]:
    """Simulate pure M1 astock2 over `cal` and record day-by-day holding state & remaining opportunity return."""
    from _saa_sim_engine import Astock2Provider, SLIP_V253_URGENT_SELL_BPS
    prov = Astock2Provider(a2_kind, ctx, cal, fee_bps=fee_bps)
    cur = None
    snaps: dict[str, dict[str, Any]] = {}
    for dt in cal:
        if cur is not None and prov.check_natural_exit(cur, dt):
            cur = None
        if cur is not None:
            ok_s, why = prov.is_sellable_morning(cur, dt)
            st = prov.get_morning_state(cur, dt)
            rem_wave_ret = prov.measure_remaining_wave_ret(cur, dt, 925, SLIP_V253_URGENT_SELL_BPS) if ok_s else 0.0
            snaps[dt] = {
                "pos": {**cur, "stocks": {k: dict(v) for k, v in cur["stocks"].items()}},
                "sellable": ok_s, "why": why, **st, "rem_wave_ret": rem_wave_ret,
            }
            prov.mark_to_market_day(cur, dt)
        else:
            pos_new, _ = prov.try_enter(dt, 925)
            if pos_new is not None:
                cur = pos_new
    return snaps


def _measure_same_window_a2_ret(
    prov: eng.Astock2Provider,
    pos: dict[str, Any],
    start_dt: str,
    end_dt: str,
    slip_bps_today: float,
) -> float:
    """Measure counterfactual astock2 return strictly from (start_dt, 09:25) to min(end_dt_exit, natural_exit)."""
    idx0 = prov.d2i.get(start_dt)
    idx_end = prov.d2i.get(end_dt)
    if idx0 is None:
        return 0.0
    if idx_end is None:
        idx_end = len(prov.cal) - 1
    sim_pos = {
        "kind": pos["kind"], "tid": pos["tid"], "planned_exit_date": pos["planned_exit_date"],
        "hold_days": pos["hold_days"], "cum_net": 1.0, "peak_net": 1.0,
        "stocks": {c: dict(v) for c, v in pos["stocks"].items()},
        "entry_date": pos["entry_date"], "rep_code": pos["rep_code"],
    }
    for c, info in sim_pos["stocks"].items():
        sr = prov.sfc_map.get((c, start_dt))
        if sr and sr["ao"] > 0:
            dt_adj = float(sr["dt_px"]) / float(sr["qfq_factor"]) if sr["qfq_factor"] > 0 else float(sr["dt_px"])
            info["prev_px"] = max(dt_adj, float(sr["ao"]) * (1.0 - slip_bps_today / 10000.0))
    if idx_end <= idx0:
        nav = prov.mark_to_market_day(sim_pos, start_dt)
        return float(nav - 1.0)
    nav = prov.mark_to_market_day(sim_pos, start_dt)
    for k in range(idx0 + 1, min(idx_end + 1, len(prov.cal))):
        dk = prov.cal[k]
        if prov.check_natural_exit(sim_pos, dk) or k == idx_end:
            ok_s, dm, _ = prov.execute_sell(sim_pos, dk, 925, 0.0)
            if ok_s:
                nav *= dm
            else:
                nav *= prov.mark_to_market_day(sim_pos, dk)
            break
        nav *= prov.mark_to_market_day(sim_pos, dk)
    return float(nav / (1.0 - prov.half_fee) - 1.0)


def run_scenario_1(ctx: dict[str, Any]) -> pd.DataFrame:
    """Scenario 1: All 13 main S6.1 strategies (+ s_duli_20cm) OPEN_DIRECT vs held astock2, stratified by state."""
    from _t2_yield_data import rescale_native_mtm
    cal_2y = ctx["cal_2y"]
    cal_5y = ctx["cal_5y"]
    d2i_2y = {d: i for i, d in enumerate(cal_2y)}
    d2i_5y = {d: i for i, d in enumerate(cal_5y)}

    # Prepare full S6.1 triggered candidates (all 13+1 strategies) in 2Y + 5Y-Perm
    s5_2y = ctx["s5_2y"][~ctx["s5_2y"]["is_untrig"].astype(bool)].copy()
    t2_2y = ctx["t2_2y"].copy()
    t2_2y["sid"] = t2_2y["strategy"].map({"Abn_1s": "s_abn12", "Duli4b": "s_duli_4b"}).fillna(t2_2y["strategy"])
    d20_2y = ctx["d20_act"].copy()
    comb_2y = pd.concat([
        s5_2y[["buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "sid", "code6", "name", "net_ret", "mtm_pairs_json", "legs_json"] if "legs_json" in s5_2y.columns else ["buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "sid", "code6", "name", "net_ret", "mtm_pairs_json"]],
        t2_2y[["buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "sid", "code6", "name", "net_ret", "mtm_pairs_json"]],
        d20_2y[["buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "sid", "code6", "name", "net_ret", "mtm_pairs_json"]],
    ], ignore_index=True)

    # Filter strictly OPEN_DIRECT (buy_hhmm <= 925) — plus record s_duli_4b separately as TAIL_DIRECT
    od_2y = comb_2y[comb_2y["buy_hhmm"].astype(int) <= 925].copy()

    # Also build 5Y-Perm OPEN_DIRECT for RD068_L54 long-horizon confirmation
    s5_5y = pd.concat([ctx["v2_perm"], ctx["v3_perm"]], ignore_index=True)
    s5_5y = s5_5y[(~s5_5y["is_untrig"].astype(bool)) & (s5_5y["buy_hhmm"].astype(int) <= 925)].copy()
    t2_5y = ctx["t2_abn_all"].copy()
    t2_5y["sid"] = "s_abn12"
    od_5y = pd.concat([
        s5_5y[["buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "sid", "code6", "name", "net_ret", "mtm_pairs_json"]],
        t2_5y[["buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "sid", "code6", "name", "net_ret", "mtm_pairs_json"]],
    ], ignore_index=True)

    swap_cost_v252 = (eng.SLIP_V252_OPEN_SELL_BPS + eng.SLIP_V252_OPEN_BUY_DELAY_BPS) / 10000.0
    swap_cost_v253 = (eng.SLIP_V253_URGENT_SELL_BPS + eng.SLIP_V253_URGENT_BUY_DELAY_BPS) / 10000.0

    rows: list[dict[str, Any]] = []
    # Run across 3 astock2 representations (2Y RD076_TrackPool, 2Y RD076_LeaderStock, 5Y RD068_L54_Strict)
    configs = [
        ("2Y_RD076_TrackPool", "RD076_TrackPool", cal_2y, d2i_2y, od_2y),
        ("2Y_RD076_LeaderStock", "RD076_LeaderStock", cal_2y, d2i_2y, od_2y),
        ("2Y_RD068_L54", "RD068_L54_Strict", cal_2y, d2i_2y, od_2y),
        ("5Y_Perm_RD068_L54", "RD068_L54_Strict", cal_5y, d2i_5y, od_5y),
    ]
    all_open_sids = [
        "s_5ban", "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5",
        "s_1to2", "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
        "s_abn12", "s_duli_20cm",
    ]
    for cfg_name, a2_kind, cal_u, d2i_u, df_od in configs:
        snaps = _build_a2_daily_snapshots(ctx, a2_kind, cal_u, fee_bps=120.0)
        prov = eng.Astock2Provider(a2_kind, ctx, cal_u, fee_bps=120.0)
        # De-duplicate to best candidate per (sid, buy_date)
        df_sub = df_od[(df_od["buy_date"].astype(str).str[:10] >= cal_u[0]) & (df_od["buy_date"].astype(str).str[:10] <= cal_u[-1])].copy()
        df_sub["bd"] = df_sub["buy_date"].astype(str).str[:10]
        df_sub = df_sub.sort_values(["sid", "bd", "net_ret"], ascending=[True, True, False]).drop_duplicates(["sid", "bd"], keep="first")

        for sid in all_open_sids:
            if cfg_name.startswith("5Y_Perm") and sid in lib.TRANSIENT_START:
                continue
            sdf = df_sub[df_sub["sid"] == sid]
            coll_recs = []
            for r in sdf.itertuples(index=False):
                bd = r.bd
                snap = snaps.get(bd)
                if not snap or not snap["sellable"]:
                    continue
                rec = r._asdict()
                nr80, _, _ = rescale_native_mtm(rec, d2i_u, 80.0, cal_u[-1])
                nr120, _, _ = rescale_native_mtm(rec, d2i_u, 120.0, cal_u[-1])
                r_a2_same = _measure_same_window_a2_ret(prov, snap["pos"], bd, str(r.exit_date)[:10], eng.SLIP_V253_URGENT_SELL_BPS)
                r_a2_wave = float(snap["rem_wave_ret"])
                edge120_v253_match = nr120 - swap_cost_v253 - r_a2_same
                edge120_v253_wave = nr120 - swap_cost_v253 - r_a2_wave
                edge120_v252_match = nr120 - swap_cost_v252 - r_a2_same
                coll_recs.append({
                    "bd": bd, "strong": snap["strong_fresh"], "sub_tier": snap["sub_tier"],
                    "nr80": nr80, "nr120": nr120, "r_a2_same": r_a2_same, "r_a2_wave": r_a2_wave,
                    "edge_v253_m": edge120_v253_match, "edge_v253_w": edge120_v253_wave,
                    "edge_v252_m": edge120_v252_match,
                })
            for st_lbl, filt in [
                ("ALL", lambda x: True),
                ("Strong_Fresh(D1-2/ZT)", lambda x: x["strong"]),
                ("Mature_D3p_FlatLoss", lambda x: not x["strong"]),
            ]:
                sub_c = [x for x in coll_recs if filt(x)]
                n = len(sub_c)
                if n == 0:
                    rows.append({"backend": cfg_name, "sid": sid, "a2_state": st_lbl, "N": 0, "small_n": "*"})
                    continue
                rows.append({
                    "backend": cfg_name, "sid": sid, "a2_state": st_lbl,
                    "N": n, "small_n": "*" if n < 15 else "",
                    "s61_ret80%": round(float(np.mean([x["nr80"] for x in sub_c]) * 100), 2),
                    "s61_ret120%": round(float(np.mean([x["nr120"] for x in sub_c]) * 100), 2),
                    "a2_match%": round(float(np.mean([x["r_a2_same"] for x in sub_c]) * 100), 2),
                    "a2_wave%": round(float(np.mean([x["r_a2_wave"] for x in sub_c]) * 100), 2),
                    "net_edge_v253_match%": round(float(np.mean([x["edge_v253_m"] for x in sub_c]) * 100), 2),
                    "net_edge_v253_wave%": round(float(np.mean([x["edge_v253_w"] for x in sub_c]) * 100), 2),
                    "net_edge_v252_match%": round(float(np.mean([x["edge_v252_m"] for x in sub_c]) * 100), 2),
                    "swap_win_rate%": round(float(np.mean([x["edge_v253_m"] > 0 for x in sub_c]) * 100), 1),
                })

    # Also run Joint-Account Leave-One-Out / Single-Strategy Yield Ablation on RD076_TrackPool & RD068_L54_Combo (2Y, 120bps)
    ablation_rows = []
    for a2k in ("RD076_TrackPool", "RD068_L54_Combo"):
        base_m3 = eng.run_joint_simulation(ctx, "M3", a2k, cal=cal_2y, use_perm_only=False, fee_bps=120.0)
        # No-open-yield baseline (astock2 NEVER yields to OPEN_DIRECT)
        noy_pol = {"allow_open_sids": set(), "bo_rule_by_sid": {s: "no_yield" for s in lib.BREAKOUT_SIDS}, "use_d4b_traffic_light": False, "use_d4b_1454_swap": False}
        r_none = eng.run_joint_simulation(ctx, "M4", a2k, cal=cal_2y, use_perm_only=False, fee_bps=120.0, policy=noy_pol)
        ablation_rows.append({"backend": a2k, "test": "00_M3_AllowAll", "nav120x": base_m3["stats"]["nav"], "mdd%": base_m3["stats"]["mdd%"], "calmar": base_m3["stats"]["calmar"]})
        ablation_rows.append({"backend": a2k, "test": "01_NoYield_AtAll", "nav120x": r_none["stats"]["nav"], "mdd%": r_none["stats"]["mdd%"], "calmar": r_none["stats"]["calmar"]})
        for sid in [s for s in all_open_sids if s != "s_duli_20cm"]:
            # Add ONLY `sid` to allow_open_sids (vs NoYield) AND Drop ONLY `sid` from AllowAll (vs M3)
            r_add = eng.run_joint_simulation(ctx, "M4", a2k, cal=cal_2y, use_perm_only=False, fee_bps=120.0, policy={**noy_pol, "allow_open_sids": {sid}})
            r_drop = eng.run_joint_simulation(ctx, "M4", a2k, cal=cal_2y, use_perm_only=False, fee_bps=120.0, policy={
                "allow_open_sids": set(all_open_sids) - {sid},
                "bo_rule_by_sid": {s: "linked_10" for s in lib.BREAKOUT_SIDS},
                "use_d4b_traffic_light": False, "use_d4b_1454_swap": False,
            })
            ablation_rows.append({
                "backend": a2k, "test": f"SID_{sid}",
                "add_only_nav120x": r_add["stats"]["nav"],
                "add_lift_vs_none%": round((r_add["stats"]["nav"] / max(r_none["stats"]["nav"], 1e-9) - 1.0) * 100, 2),
                "drop_only_nav120x": r_drop["stats"]["nav"],
                "drop_impact_vs_m3%": round((r_drop["stats"]["nav"] / max(base_m3["stats"]["nav"], 1e-9) - 1.0) * 100, 2),
            })

    df_s1 = pd.DataFrame(rows)
    df_s1_abl = pd.DataFrame(ablation_rows)
    df_s1.to_csv(OUT / "scenario1_open_direct_vs_astock2.csv", index=False)
    df_s1_abl.to_csv(OUT / "scenario1_joint_ablation.csv", index=False)
    return df_s1


def run_scenario_2(ctx: dict[str, Any]) -> pd.DataFrame:
    """Scenario 2: BREAKOUT (s_3to4 / s_high / s_1to2) vs held astock2 across 5 modes."""
    from _t2_yield_data import rescale_native_mtm
    cal_2y = ctx["cal_2y"]
    cal_5y = ctx["cal_5y"]
    d2i_2y = {d: i for i, d in enumerate(cal_2y)}
    d2i_5y = {d: i for i, d in enumerate(cal_5y)}

    s5_2y = ctx["s5_2y"]
    bo_2y = s5_2y[s5_2y["sid"].isin(lib.BREAKOUT_SIDS) & ((s5_2y["buy_hhmm"].astype(int) > 925) | s5_2y["is_untrig"].astype(bool))].copy()
    s5_5y = pd.concat([ctx["v2_perm"], ctx["v3_perm"]], ignore_index=True)
    bo_5y = s5_5y[s5_5y["sid"].isin(lib.BREAKOUT_SIDS) & ((s5_5y["buy_hhmm"].astype(int) > 925) | s5_5y["is_untrig"].astype(bool))].copy()

    # 2A) Event-level 5m audit across each BO strategy
    ev_rows: list[dict[str, Any]] = []
    for cfg_name, a2_kind, cal_u, d2i_u, df_bo in [
        ("2Y_RD076_TrackPool", "RD076_TrackPool", cal_2y, d2i_2y, bo_2y),
        ("2Y_RD068_L54", "RD068_L54_Strict", cal_2y, d2i_2y, bo_2y),
        ("5Y_Perm_RD068_L54", "RD068_L54_Strict", cal_5y, d2i_5y, bo_5y),
    ]:
        snaps = _build_a2_daily_snapshots(ctx, a2_kind, cal_u, fee_bps=120.0)
        prov = eng.Astock2Provider(a2_kind, ctx, cal_u, fee_bps=120.0)
        df_sub = df_bo[(df_bo["buy_date"].astype(str).str[:10] >= cal_u[0]) & (df_bo["buy_date"].astype(str).str[:10] <= cal_u[-1])].copy()
        df_sub["bd"] = df_sub["buy_date"].astype(str).str[:10]
        df_sub = df_sub.sort_values(["sid", "bd", "score"], ascending=[True, True, False]).drop_duplicates(["sid", "bd"], keep="first")

        for r in df_sub.itertuples(index=False):
            bd = r.bd
            snap = snaps.get(bd)
            if not snap or not snap["sellable"]:
                continue
            rec = r._asdict()
            trig_ok = not bool(rec["is_untrig"])
            nr120 = rescale_native_mtm(rec, d2i_u, 120.0, cal_u[-1])[0] if trig_ok else 0.0
            r_a2_match = _measure_same_window_a2_ret(prov, snap["pos"], bd, str(rec["exit_date"])[:10], eng.SLIP_V253_BO_LINKED_SELL_BPS)
            r_a2_wave = float(snap["rem_wave_ret"])
            ev10 = eng._eval_s61_bo_linked(rec, bd, 0.010, True, ctx["sfc_map"], ctx["m5_map"])
            ev05 = eng._eval_s61_bo_linked(rec, bd, 0.005, True, ctx["sfc_map"], ctx["m5_map"])
            ev00 = eng._eval_s61_bo_linked(rec, bd, 0.000, False, ctx["sfc_map"], ctx["m5_map"])

            # Blind V25.2 net edge vs keeping a2:
            blind_slip = (eng.SLIP_V252_OPEN_SELL_BPS + eng.SLIP_V252_OPEN_BUY_DELAY_BPS) / 10000.0
            edge_blind = (nr120 - blind_slip - r_a2_match) if trig_ok else (-eng.SLIP_V252_OPEN_SELL_BPS / 10000.0 - r_a2_wave)

            def _ev_edge(ev: dict[str, Any]) -> tuple[float, int, int]:
                if not ev["do_sell"]:
                    return 0.0, 0, 0  # kept astock2 cleanly!
                s_slip = eng.SLIP_V253_BO_LINKED_SELL_BPS / 10000.0
                if not ev["do_buy"]:
                    return (-s_slip - r_a2_wave), 1, 1
                b_slip = (eng.SLIP_V253_BO_SAMEBAR_CHASE_BPS / 10000.0) if ev["same_bar"] else 0.0
                return (nr120 - s_slip - b_slip - r_a2_match), 1, 0

            e10, s10, w10 = _ev_edge(ev10)
            e05, s05, w05 = _ev_edge(ev05)
            e00, s00, w00 = _ev_edge(ev00)
            ev_rows.append({
                "backend": cfg_name, "sid": rec["sid"], "buy_date": bd, "code6": str(rec["code6"]).zfill(6),
                "triggered": int(trig_ok), "s61_ret120%": round(nr120 * 100, 2), "a2_wave%": round(r_a2_wave * 100, 2),
                "edge_blind%": round(edge_blind * 100, 2),
                "edge_d10%": round(e10 * 100, 2), "sell_d10": s10, "waste_d10": w10,
                "edge_d05%": round(e05 * 100, 2), "sell_d05": s05, "waste_d05": w05,
                "edge_d00%": round(e00 * 100, 2), "sell_d00": s00, "waste_d00": w00,
            })

    df_ev = pd.DataFrame(ev_rows)
    df_ev.to_csv(OUT / "scenario2_bo_events_detail.csv", index=False)

    # 2B) Portfolio simulation across all 5 modes per BO strategy (2Y RD076_TrackPool, 2Y RD068_L54_Combo, 5Y-Perm RD068_L54_Combo)
    port_rows: list[dict[str, Any]] = []
    base_open_all = set(lib.S61_PRIO.keys()) | {"s_abn12"}
    for cfg_lbl, a2_kind, cal_u, perm_only in [
        ("2Y_RD076_TrackPool", "RD076_TrackPool", cal_2y, False),
        ("2Y_RD068_L54_Combo", "RD068_L54_Combo", cal_2y, False),
        ("5Y_Perm_RD068_L54_Combo", "RD068_L54_Combo", cal_5y, True),
    ]:
        for target_sid in ["ALL_BO", "s_3to4", "s_high", "s_1to2"]:
            for bmode_tag, brule in [
                ("1_Blind_0926", "blind"),
                ("2_Linked_1.0pct", "linked_10"),
                ("3_Linked_0.5pct", "linked_05"),
                ("4_Linked_0.0pct_30bps", "linked_00"),
                ("5_No_BO_Interrupt", "no_yield"),
            ]:
                if target_sid == "ALL_BO":
                    bo_map = {s: brule for s in lib.BREAKOUT_SIDS}
                else:
                    bo_map = {s: (brule if s == target_sid else "linked_10") for s in lib.BREAKOUT_SIDS}
                sim_mode = "M2" if (target_sid == "ALL_BO" and brule == "blind") else "M4"
                pol = {
                    "allow_open_sids": base_open_all,
                    "bo_rule_by_sid": bo_map,
                    "use_d4b_traffic_light": False,
                    "use_d4b_1454_swap": False,
                }
                if sim_mode == "M2":
                    res = eng.run_joint_simulation(ctx, "M2", a2_kind, cal=cal_u, use_perm_only=perm_only, fee_bps=120.0)
                else:
                    res = eng.run_joint_simulation(ctx, "M4", a2_kind, cal=cal_u, use_perm_only=perm_only, fee_bps=120.0, policy=pol)
                bo_colls = [c for c in res["collision_logs"] if c["type"].startswith("BO") and (target_sid == "ALL_BO" or c["sid"] == target_sid)]
                st = res["stats"]
                port_rows.append({
                    "backend": cfg_lbl, "target_sid": target_sid, "scheme": bmode_tag,
                    "nav120x": st["nav"], "mdd%": st["mdd%"], "calmar": st["calmar"],
                    "ex300_pp": st["ex300_pp"], "n_bo_colls": len(bo_colls),
                    "n_wasted": sum(c["wasted"] for c in bo_colls),
                })

    df_port = pd.DataFrame(port_rows)
    df_port.to_csv(OUT / "scenario2_breakout_vs_astock2.csv", index=False)
    return df_port


def run_scenario_3(ctx: dict[str, Any]) -> dict[str, Any]:
    """Scenario 3: Intraday cash release (10:30 / 13:45 / 14:30) -> immediate astock2 vs wait 14:55 s_duli_4b (locked 2026-10+)."""
    cal_2y = ctx["cal_2y"]
    cal_2610 = [d for d in cal_2y if d >= "2026-10-01"]
    d4b_pre = ctx["d4b_precand"]
    sfc_map = ctx["sfc_map"]
    m5_map = ctx["m5_map"]

    # 3A) Full 2Y intraday timing audit: buying RD076_TrackPool / RD076_LeaderStock at t_sell vs 14:55
    r_m0_2y = eng.run_joint_simulation(ctx, "M0", None, cal=cal_2y, use_perm_only=False, fee_bps=120.0)
    intraday_timing_rows = []
    for rec in r_m0_2y["s6_taken"]:
        ed = str(rec["exit_date"])[:10]
        eh = int(rec["exit_hhmm"])
        if not (930 < eh < 1455) or ed not in ctx["prev_all"]:
            continue
        prev_d = ctx["prev_all"][ed]
        row76 = ctx["rd076_by_dt"].get(prev_d) or {}
        if not row76.get("bullish"):
            continue
        tid = row76["bullish"][0]["tid"]
        codes = ctx["tid_to_codes"].get(tid, [])
        deltas = []
        for c in codes:
            sr = sfc_map.get((c, ed))
            if not sr or sr["is_st"] or sr["ao"] <= 0:
                continue
            p_now = eng._5m_bar_px(m5_map, sfc_map, c, ed, eh)
            p_1455 = eng._5m_bar_px(m5_map, sfc_map, c, ed, 1455)
            if p_now and p_1455 and p_now > 0:
                deltas.append((p_1455 / p_now - 1.0) * 100.0)
        if deltas:
            intraday_timing_rows.append({
                "date": ed, "exit_hhmm": eh, "s6_sid": rec["sid"],
                "bucket": "10:30" if eh <= 1100 else ("13:45" if eh <= 1400 else "14:30"),
                "a2_1455_vs_tsell_pct": float(np.mean(deltas)),
            })

    # 3B) Strictly 2026-10-01+ intraday exit days + s_duli_4b pre-candidate & trigger rate
    intraday_2610 = [x for x in intraday_timing_rows if x["date"] >= "2026-10-01"]
    all_t2_d4b_dts = {str(r.buy_date)[:10]: float(r.net_ret) for r in ctx["t2_d4b_2610"].itertuples(index=False)}
    s3_events = []
    for ev in intraday_2610:
        dt = ev["date"]
        eh = ev["exit_hhmm"]
        d4_list = d4b_pre.get(dt, [])
        has_macro_pre = any(x["macro_ok"] and x["a24_ok"] for x in d4_list)
        alive_pre = eng._is_d4b_precand_alive(d4_list, dt, eh, m5_map, sfc_map)
        trig_d4b = dt in all_t2_d4b_dts
        s3_events.append({
            **ev, "has_macro_precand": has_macro_pre, "alive_precand_at_tsell": alive_pre,
            "d4b_triggered_1455": trig_d4b, "d4b_net_ret_pct": round(all_t2_d4b_dts.get(dt, 0.0) * 100, 2) if trig_d4b else None,
        })

    # Also compute overall 2026-10+ d4b conversion on all 48 trading days (for statistical completeness alongside intraday subset)
    macro_days_2610 = [d for d in cal_2610 if any(x["macro_ok"] and x["a24_ok"] for x in d4b_pre.get(d, []))]
    alive_1345_2610 = [d for d in cal_2610 if eng._is_d4b_precand_alive(d4b_pre.get(d, []), d, 1345, m5_map, sfc_map)]

    # 3C) Portfolio comparison on 2026-10-01..2026-12-14: 3A (Immediate astock2) vs 3B (Traffic-light gate for d4b)
    port_3_rows = []
    for a2_kind in ("RD076_TrackPool", "RD076_LeaderStock", "RD068_L54_Combo"):
        pol_3a = {"allow_open_sids": set(lib.S61_PRIO.keys()) | {"s_abn12"}, "bo_rule_by_sid": {s: "linked_10" for s in lib.BREAKOUT_SIDS}, "use_d4b_traffic_light": False, "use_d4b_morning_gate": False, "use_d4b_1454_swap": False}
        pol_3b = {**pol_3a, "use_d4b_traffic_light": True, "use_d4b_morning_gate": False, "use_d4b_1454_swap": False}
        pol_3b_full = {**pol_3a, "use_d4b_traffic_light": True, "use_d4b_morning_gate": True, "use_d4b_1454_swap": True}
        r_3a = eng.run_joint_simulation(ctx, "M4", a2_kind, cal=cal_2610, use_perm_only=False, fee_bps=120.0, policy=pol_3a)
        r_3b = eng.run_joint_simulation(ctx, "M4", a2_kind, cal=cal_2610, use_perm_only=False, fee_bps=120.0, policy=pol_3b)
        r_3bf = eng.run_joint_simulation(ctx, "M4", a2_kind, cal=cal_2610, use_perm_only=False, fee_bps=120.0, policy=pol_3b_full)
        for tag, r in [("3A_Immediate_A2", r_3a), ("3B_TrafficLight_WaitD4b", r_3b), ("3B_Plus_MornGate_1454Swap", r_3bf)]:
            port_3_rows.append({
                "backend": a2_kind, "scheme": tag, "window": "2026-10-01..2026-12-14",
                "nav120x": r["stats"]["nav"], "mdd%": r["stats"]["mdd%"], "ex300_pp": r["stats"]["ex300_pp"],
                "d4b_taken_n": sum(1 for t in r["s6_taken"] if eng.canon_sid(t) == "s_duli_4b"),
                "wait_logs": len(r["d4b_wait_logs"]),
            })

    pd.DataFrame(intraday_timing_rows).to_csv(OUT / "scenario3_2y_intraday_timing.csv", index=False)
    pd.DataFrame(s3_events).to_csv(OUT / "scenario3_2610_intraday_d4b_events.csv", index=False)
    pd.DataFrame(port_3_rows).to_csv(OUT / "scenario3_portfolio_2610.csv", index=False)

    summary_3 = {
        "n_2y_intraday_sells": len(intraday_timing_rows),
        "2y_a2_1455_vs_tsell_mean_pct": round(float(np.mean([x["a2_1455_vs_tsell_pct"] for x in intraday_timing_rows])), 3) if intraday_timing_rows else 0.0,
        "2610_total_days": len(cal_2610),
        "2610_d4b_macro_precand_days": len(macro_days_2610),
        "2610_d4b_alive_1345_days": len(alive_1345_2610),
        "2610_d4b_triggered_days": len(all_t2_d4b_dts),
        "2610_intraday_sell_events": s3_events,
        "2610_portfolio": port_3_rows,
    }
    return summary_3


def run_scenario_4(ctx: dict[str, Any]) -> pd.DataFrame:
    """Scenario 4: Empty morning + sellable astock2 (can_use>0) + 14:55 s_duli_4b (locked 2026-10+)."""
    cal_2y = ctx["cal_2y"]
    cal_2610 = [d for d in cal_2y if d >= "2026-10-01"]
    d4b_events = ctx["t2_d4b_2610"].copy()
    d2i_2610 = {d: i for i, d in enumerate(cal_2610)}
    from _t2_yield_data import rescale_native_mtm

    rows: list[dict[str, Any]] = []
    for a2_kind in ("RD076_TrackPool", "RD076_LeaderStock", "RD068_L54_Combo"):
        pol_no = {"allow_open_sids": set(lib.S61_PRIO.keys()) | {"s_abn12"}, "bo_rule_by_sid": {s: "linked_10" for s in lib.BREAKOUT_SIDS}, "use_d4b_traffic_light": True, "use_d4b_1454_swap": False}
        pol_sw = {**pol_no, "use_d4b_1454_swap": True}
        r_no = eng.run_joint_simulation(ctx, "M4", a2_kind, cal=cal_2610, use_perm_only=False, fee_bps=120.0, policy=pol_no)
        r_sw = eng.run_joint_simulation(ctx, "M4", a2_kind, cal=cal_2610, use_perm_only=False, fee_bps=120.0, policy=pol_sw)

        # Also evaluate pure event-level 14:54:50 swap across all 6 duli4b triggers if holding a2 (can_use>0)
        snaps = _build_a2_daily_snapshots(ctx, a2_kind, cal_2610, fee_bps=120.0)
        prov = eng.Astock2Provider(a2_kind, ctx, cal_2610, fee_bps=120.0)
        ev_swaps = []
        for r in d4b_events.itertuples(index=False):
            dt = str(r.buy_date)[:10]
            snap = snaps.get(dt)
            if not snap or not snap["sellable"]:
                continue
            d4_nr120 = rescale_native_mtm(r._asdict(), d2i_2610, 120.0, cal_2610[-1])[0]
            d4_after_slip = (1.0 + d4_nr120) / (1.0 + eng.SLIP_V253_TAIL_BUY_BPS / 10000.0) - 1.0
            a2_rem = prov.measure_remaining_wave_ret(snap["pos"], dt, 1455, eng.SLIP_V253_TAIL_SELL_BPS)
            net_edge = d4_after_slip - (eng.SLIP_V253_TAIL_SELL_BPS / 10000.0) - a2_rem
            ev_swaps.append({"dt": dt, "code6": r.code6, "name": r.name, "d4b_net%": round(d4_after_slip * 100, 2), "a2_rem%": round(a2_rem * 100, 2), "edge%": round(net_edge * 100, 2)})

        rows.append({
            "backend": a2_kind,
            "hold_a2_nav120x": r_no["stats"]["nav"],
            "swap_1454_nav120x": r_sw["stats"]["nav"],
            "lift_pct": round((r_sw["stats"]["nav"] / max(r_no["stats"]["nav"], 1e-9) - 1.0) * 100, 2),
            "hold_a2_mdd%": r_no["stats"]["mdd%"],
            "swap_1454_mdd%": r_sw["stats"]["mdd%"],
            "event_n": len(ev_swaps),
            "event_mean_edge%": round(float(np.mean([x["edge%"] for x in ev_swaps])), 2) if ev_swaps else 0.0,
            "events_json": json.dumps(ev_swaps, ensure_ascii=False),
        })

    df_s4 = pd.DataFrame(rows)
    df_s4.to_csv(OUT / "scenario4_1454_d4b_swap.csv", index=False)
    return df_s4


def main() -> None:
    t0 = time.time()
    ctx = lib.load_all_context()
    df_s1 = run_scenario_1(ctx)
    df_s2 = run_scenario_2(ctx)
    sum_s3 = run_scenario_3(ctx)
    df_s4 = run_scenario_4(ctx)
    (OUT / "scenario3_summary.json").write_text(json.dumps(sum_s3, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== SCENARIO 1 (2Y RD076_TrackPool ALL) ===")
    s1_p = df_s1[(df_s1["backend"] == "2Y_RD076_TrackPool") & (df_s1["a2_state"] == "ALL")]
    print(s1_p[["sid", "N", "small_n", "s61_ret120%", "a2_match%", "net_edge_v253_match%", "swap_win_rate%"]].to_string(index=False))

    print("\n=== SCENARIO 2 (2Y RD076_TrackPool & 5Y RD068_L54_Combo) ===")
    print(df_s2[df_s2["backend"].isin(["2Y_RD076_TrackPool", "5Y_Perm_RD068_L54_Combo"])].to_string(index=False))

    print("\n=== SCENARIO 3 SUMMARY ===")
    print("2Y intraday timing N=", sum_s3["n_2y_intraday_sells"], "1455_vs_tsell_pct=", sum_s3["2y_a2_1455_vs_tsell_mean_pct"])
    print("2610+ d4b macro precand days=", sum_s3["2610_d4b_macro_precand_days"], "alive_1345=", sum_s3["2610_d4b_alive_1345_days"], "triggered=", sum_s3["2610_d4b_triggered_days"])
    print(pd.DataFrame(sum_s3["2610_portfolio"]).to_string(index=False))

    print("\n=== SCENARIO 4 (2026-10+ 14:54:50 SWAP) ===")
    print(df_s4.drop(columns=["events_json"]).to_string(index=False))
    print(f"\n[Step 1 Micro Scenarios DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
