#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_9strat_swap_sim.py — Exact S4.1 9-permanent single-slot priority swap simulator (zero old 20cm)."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (CUR, YF_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402
import step2_part1_9strat_collision as s2p1  # noqa: E402


def make_custom_rank_key(
    prio_map: dict[str, float],
    phase_mode: str = "s4_default",  # "s4_default" (0925/S phase=0, cond phase=1) | "strat_first"
    ranglu_sub_prio: dict[str, float] | None = None,
) -> Callable[[dict[str, Any], str, Any], tuple]:
    t1_s = {"3to4_S(>=102)", "high_S(>=96)"}
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}

    def _key(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0))
        p_val = float(prio_map[sid])
        grp = 0.0 if p_val < 10.0 else p_val
        if sid in ranglu_sids:
            sub_p = float(ranglu_sub_prio[sid]) if ranglu_sub_prio else 0.0
            return (grp, 0, p_val if p_val < 10.0 else sub_p, -sc, bh, tie_last)
        if sid in ("s_4to5", "s_fangong"):
            return (grp, 0, p_val, -sc, bh, tie_last)
        is_s = tier in t1_s
        phase = 0 if (bh == 925 or is_s) else 1
        if phase_mode == "strat_first":
            return (p_val, phase, 0.0, -sc, bh, tie_last)
        return (grp, phase, p_val, -sc, bh, tie_last)

    return _key


def run_9strat_slot_sim(
    assets: dict[str, Any],
    df30_9: pd.DataFrame,
    df80_9: pd.DataFrame,
    rank_fn: Callable[[dict[str, Any], str, Any], tuple],
    lo_dt: str = ydl.DEV_LO,
    hi_dt: str = ydl.OOS_HI,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run exact F2c_KeepZT single-slot simulator on the 9 permanent strategies only."""
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    cal = [d for d in assets["cal_full"] if lo_dt <= d <= hi_dt]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    t1_s_set = {"3to4_S(>=102)", "high_S(>=96)"}
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}

    def _sim_one(df_src: pd.DataFrame, fee_mode: str) -> dict[str, Any]:
        fee_rt = 0.0030 if fee_mode == "030" else 0.0080
        preempt_extra_bps = 0.0 if fee_mode == "030" else 30.0
        sub = df_src[(df_src["buy_date"] >= lo_dt) & (df_src["buy_date"] <= hi_dt)].copy()
        by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sub.to_dict("records"):
            by_dt[str(r["buy_date"])[:10]].append(r)

        taken, waits, yield_evs = [], [], []
        cur_hold: dict[str, Any] | None = None
        cur_ed, cur_eh = "", 0
        for dt in cal:
            cands_raw = by_dt.get(dt, [])
            if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
                cur_hold = None

            if cur_hold is not None and cur_hold["sid"] == "s_fangong" and dt > cur_hold["buy_date"]:
                held_codes = set(str(cur_hold["code6"]).split("|"))
                pre_pool = [
                    c for c in cands_raw
                    if c["sid"] not in ({"s_fangong"} | ranglu_sids)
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
                        ok_s, n_ret, n_segs = yse.sim._recompute_jiushi_preempt(
                            ra_full["c_assets_aug"]["px"], cur_hold, dt, eh_ex,
                            fee_rt=fee_rt, preempt_extra_bps=preempt_extra_bps,
                            cal_target=cal, require_open_sellable=True,
                        )
                    else:
                        ok_s, n_ret, n_segs = yse._recompute_jiushi_tf_preempt(
                            cur_hold, dt, eh_ex, P["tf_data_full"], fee_rt, preempt_extra_bps, d2i_cal,
                        )
                    if ok_s:
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, int(eh_ex)
                        cur_hold = None
                        cur_ed, cur_eh = dt, (924 if is_0925_k else bh_new - 1)

            if cur_hold is not None and cur_hold["sid"] in ranglu_sids and dt > cur_hold["buy_date"]:
                rk_cur = rank_fn(cur_hold, dt, None)
                held_c6 = str(cur_hold["code6"]).zfill(6)
                s4_cands = []
                for c in cands_raw:
                    if c["sid"] in ranglu_sids or str(c["code6"]).zfill(6) == held_c6:
                        continue
                    if rank_fn(c, dt, None)[:3] < rk_cur[:3]:
                        if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set:
                            s4_cands.append(c)
                if s4_cands:
                    s4_cands.sort(key=lambda r: rank_fn(r, dt, None))
                    pc = s4_cands[0]
                    dc = d20.get(held_c6)
                    if dc is not None and ydl.is_20cm_sellable_0925(dc, dt):
                        if not yse._should_keep_strong_20cm("keep_zt", cur_hold, dc, dt):
                            n_ret, n_segs = yse._recompute_20cm_yield_0925(dc, cur_hold, dt, fee_rt, preempt_extra_bps, d2i_cal)
                            yield_evs.append({"dt": dt, "from": cur_hold["sid"], "to": pc["sid"]})
                            cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                            cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, 925
                            cur_hold = None
                            cur_ed, cur_eh = dt, 924

            elig = [r for r in cands_raw if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if elig:
                elig.sort(key=lambda r: rank_fn(r, dt, None))
                ch = elig[0]
                if bool(ch.get("is_untrig", False)):
                    waits.append({"buy_date": dt, "sid": ch["sid"], "code6": ch["code6"]})
                    cur_hold = None
                    cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                else:
                    segs_raw = json.loads(ch["mtm_pairs_json"]) if isinstance(ch["mtm_pairs_json"], str) else ch["mtm_pairs_json"]
                    rec = dict(ch)
                    rec["mtm_segs"] = [(d2i_cal[str(ds)[:10]], float(m)) for ds, m in segs_raw if str(ds)[:10] in d2i_cal]
                    if str(rec["exit_date"])[:10] > cal[-1]:
                        rec["exit_date"] = cal[-1]
                        rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
                    taken.append(rec)
                    cur_hold = rec
                    cur_ed, cur_eh = str(rec["exit_date"])[:10], int(rec["exit_hhmm"])

        day_mult = np.ones(T, dtype=np.float64)
        for rec in taken:
            for i_t, m in rec["mtm_segs"]:
                if 0 <= i_t < T:
                    day_mult[i_t] *= float(m)
        dr = day_mult - 1.0
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
        if not tdf.empty:
            assert abs(np.prod(1.0 + dr) - np.prod(1.0 + tdf["net_ret"].to_numpy(float))) < 1e-5
        c300_map, c1000_map, _ = ydl.pdl.load_benchmarks(hi_dt)
        c300, c1k = np.zeros(T), np.zeros(T)
        off_cal = ra_full["cal_5y"].index(lo_dt)
        n_pre = cal.index("2026-11-11") + 1 if "2026-11-11" in cal else len(cal)
        c300[:n_pre] = ra_full["c300_ret"][off_cal:off_cal + n_pre]
        c1k[:n_pre] = ra_full["c1k_ret"][off_cal:off_cal + n_pre]
        for idx_t in range(n_pre, T):
            p_dt, c_dt = cal[idx_t - 1], cal[idx_t]
            if p_dt in c300_map and c_dt in c300_map and c300_map[p_dt] > 0:
                c300[idx_t] = c300_map[c_dt] / c300_map[p_dt] - 1.0
            if p_dt in c1000_map and c_dt in c1000_map and c1000_map[p_dt] > 0:
                c1k[idx_t] = c1000_map[c_dt] / c1000_map[p_dt] - 1.0
        return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "c1k": c1k, "tdf": tdf,
                "waits": waits, "yield_events": yield_evs, "kept_strong_events": [], "limitdown_blocked": []}

    return _sim_one(df30_9, "030"), _sim_one(df80_9, "080")
