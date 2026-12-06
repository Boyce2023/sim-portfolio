#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s41_refill_lib.py — Pure S4.1 causal single-slot simulator with intraday/tail empty-slot refill & 09:25 KeepZT yield."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
I5M_DIR = SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204"
Z5M_DIR = SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204"

for _p in (YF_DIR, U31_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _yf_data_lib as ydl  # noqa: E402
import _sim_engine as sim  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402
import _u31_scorers as sc31  # noqa: E402


def load_pure_s41_assets() -> dict[str, Any]:
    """Load PIT assets and strip retired old '20cm' so Pure S4.1 baseline matches 113.70x / 153.54x."""
    assets = ydl.load_all_assets()
    for fm in ("030", "080"):
        blk = assets["ra_full"]["vp_v232"]["pools_by_fee"][fm]
        blk["pool6"] = blk["pool6"][blk["pool6"]["strategy"] != "20cm"].copy()
        blk["ut_df"] = blk["ut_df"][blk["ut_df"]["strategy"] != "20cm"].copy()
        assets[f"tf_base_{fm}"]["20cm"] = []
    return assets


def _build_mtm_from_buy_ao(
    dc: dict[str, Any],
    bd: str,
    ed: str,
    buy_ao: float,
    fee: float,
) -> tuple[float, list[list[Any]]]:
    """Build exact daily MTM pairs starting from intraday buy_ao -> ac[bd] -> ... -> ac[ed]*(1-fee)."""
    if dc is None or bd not in dc["d2i"] or ed not in dc["d2i"]:
        return np.nan, []
    b0, ek = dc["d2i"][bd], dc["d2i"][ed]
    if ek <= b0 or not np.isfinite(buy_ao) or buy_ao <= 0:
        return np.nan, []
    pairs: list[list[Any]] = []
    prev_adj = float(buy_ao)
    for tk in range(b0, ek + 1):
        dt_s = dc["dates"][tk]
        ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
        if tk < ek:
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((ac_t * (1.0 - fee)) / prev_adj)])
    net_ret = (float(dc["ac"][ek]) / float(buy_ao)) * (1.0 - fee) - 1.0
    return float(net_ret), pairs


def _recompute_20cm_yield_0925_exact(
    dc: dict[str, Any],
    rec: dict[str, Any],
    yield_dt: str,
    fee_rt: float,
    preempt_extra_bps: float,
    d2i_cal: dict[str, int],
) -> tuple[float, list[tuple[int, float]]]:
    """Exact 09:25 yield MTM supporting BOTH morning open (925) and intraday buy_ao (>925)."""
    bd = str(rec["buy_date"])[:10]
    b0 = dc["d2i"][bd]
    k_ex = dc["d2i"][yield_dt]
    b_px = float(rec["buy_ao"]) if (int(rec["buy_hhmm"]) > 925 and rec.get("buy_ao", 0) > 0) else float(dc["ao"][b0])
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


def run_s41_causal_sim(
    assets: dict[str, Any],
    fee_mode: str = "030",
    morning_20cm_recs: list[dict[str, Any]] | None = None,
    refill_recs: list[dict[str, Any]] | None = None,
    preempt_policy: str = "keep_zt",
    refill_yield_policy: str = "keep_zt",  # "keep_zt" | "always" | "none"
    refill_yield_to_morn20: bool = False,
    refill_yield_to_cond: bool = False,
    max_dt: str = ydl.OOS_HI,
) -> dict[str, Any]:
    """Run Pure S4.1 single-slot engine with STRICT causal intraday refill (refill_hhmm > exit/expire_hhmm)."""
    ra_full = assets["ra_full"]
    P = assets["P"]
    d20 = assets["d20"]
    bps_lu = assets["bps_lu"]
    cal = [d for d in assets["cal_full"] if d <= max_dt]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    fee_rt = 0.0030 if fee_mode == "030" else 0.0080
    preempt_extra_bps = 0.0 if fee_mode == "030" else 30.0
    base_rank_fn = yse.make_rank_key(use_zero_code6=True, l2_mid_prio=None)

    def _rank_key(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        if r["strategy"] == "20cm_refill":
            # Strictly AFTER all Pure S4.1 morning strategies & morning L1/L2/L4 (which are group 0..3)
            # Earlier batch (1125 before 1400 before 1445), then higher score, then higher tie_amt_bps
            bh = int(r["buy_hhmm"])
            batch = 1125 if bh <= 1125 else (1400 if bh <= 1405 else 1445)
            return (4, float(r.get("refill_prio", 10.0)), batch, -float(r["score"]), -float(r.get("tie_amt_bps", 0.0)))
        return base_rank_fn(r, dt, m)

    # Pure S4.1 active6 (retired "20cm" stripped)
    active6 = {"3to4", "high", "2to3", "1to2", "4to5", "jiushi"}
    blk = ra_full["vp_v232"]["pools_by_fee"][fee_mode]
    p6 = blk["pool6"][(blk["pool6"]["buy_date"] >= ydl.DEV_LO) & (blk["pool6"]["buy_date"] <= min("2026-11-11", max_dt)) & blk["pool6"]["strategy"].isin(active6)].copy()
    ut = blk["ut_df"][(blk["ut_df"]["buy_date"] >= ydl.DEV_LO) & (blk["ut_df"]["buy_date"] <= min("2026-11-11", max_dt)) & blk["ut_df"]["strategy"].isin(active6)].copy()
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
        for sk in active6:
            for r in tb_d.get(sk, []):
                bd_s = str(r["buy_date"])[:10]
                if "2026-11-12" <= bd_s <= max_dt:
                    rc = dict(r)
                    rc["tie_amt_bps"] = bps_lu.get((bd_s, str(rc["code6"]).zfill(6)), 0.0)
                    all_recs.append(rc)

    if morning_20cm_recs:
        for r in morning_20cm_recs:
            if ydl.DEV_LO <= str(r["buy_date"])[:10] <= max_dt:
                all_recs.append(dict(r))
    if refill_recs:
        for r in refill_recs:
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

        # Step 1a: Morning preemption for jiushi
        if cur_hold is not None and cur_hold["strategy"] == "jiushi" and dt > str(cur_hold["buy_date"])[:10]:
            held_codes = set(str(cur_hold["code6"]).split("|"))
            pre_pool = [
                c for c in cands_raw
                if c["strategy"] not in ("jiushi", "20cm_tail", "20cm_l2_mid", "20cm_refill")
                and str(c["code6"]) not in held_codes
                and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in t1_s_set))
            ]
            if pre_pool:
                pre_pool.sort(key=lambda r: _rank_key(r, dt, None))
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
                    ok_sell, new_ret, new_segs = yse._recompute_jiushi_tf_preempt(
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

        # Step 1b: Morning 09:25 yield preemption for held 20cm (morning bridge OR intraday refill)
        if (
            cur_hold is not None
            and cur_hold["strategy"] in ("20cm_tail", "20cm_l2_mid", "20cm_refill")
            and dt > str(cur_hold["buy_date"])[:10]
        ):
            is_ref = (cur_hold["strategy"] == "20cm_refill")
            pol_use = preempt_policy if not is_ref else refill_yield_policy
            if pol_use != "none":
                held_c6 = str(cur_hold["code6"]).zfill(6)
                s4_cands = []
                for c in cands_raw:
                    if c["strategy"] == "20cm_refill":
                        continue
                    if (not is_ref or not refill_yield_to_morn20) and c["strategy"] in ("20cm_tail", "20cm_l2_mid"):
                        continue
                    if str(c["code6"]).zfill(6) == held_c6:
                        continue
                    if (is_ref and refill_yield_to_cond) or int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set:
                        s4_cands.append(c)
                if s4_cands:
                    s4_cands.sort(key=lambda r: _rank_key(r, dt, None))
                    pc = s4_cands[0]
                    dc = d20.get(held_c6)
                    sellable = ydl.is_20cm_sellable_0925(dc, dt)
                    keep_strong = yse._should_keep_strong_20cm(pol_use, cur_hold, dc, dt) if dc is not None else False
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
                        new_ret, new_segs = _recompute_20cm_yield_0925_exact(
                            dc, cur_hold, dt, fee_rt, preempt_extra_bps, d2i_cal,
                        )
                        yield_events.append({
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
                        })
                        cur_hold["net_ret"] = float(new_ret)
                        cur_hold["mtm_segs"] = new_segs
                        cur_hold["exit_date"] = dt
                        cur_hold["exit_hhmm"] = 925
                        cur_hold["preempted_by"] = f"{pc['strategy']}:{pc['code6']}"
                        cur_hold = None
                        cur_ed, cur_eh = dt, 924

        # Step 2: Eligible entries on day dt (after Step 1a/1b, if cur_hold exits before 15:00 on dt, slot opens > cur_eh)
        if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh < 1500)):
            cur_hold = None
        for _pass in range(2):
            if cur_hold is not None:
                break
            elig = [r for r in cands_raw if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if not elig:
                break
            elig.sort(key=lambda r: _rank_key(r, dt, None))
            chosen = elig[0]
            if bool(chosen.get("is_untrig", False)):
                waits.append({"buy_date": dt, "strategy": chosen["strategy"], "code6": chosen["code6"], "expire_hhmm": int(chosen["exit_hhmm"])})
                cur_hold = None
                cur_ed, cur_eh = str(chosen["exit_date"])[:10], int(chosen["exit_hhmm"])
                # Pass 2 will check ONLY candidates with buy_hhmm > cur_eh (strictly causal after cond expiry!)
                continue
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
            break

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
