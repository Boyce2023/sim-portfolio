#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s6_collision_2026.py — Task 2: S6.0 (to 2026-12-14) 4-Placement Collision & Subaccount Evaluation."""
from __future__ import annotations

import json, os, sys, time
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
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_transient as lt  # noqa: E402
from _t2_yield_data import is_sellable_0925_universal, recompute_tier2_yield_0925, rescale_native_mtm  # noqa: E402
from s5_tier2_uncond_yield_engine import make_tier2_aware_rank_fn  # noqa: E402
from _gate5_engine_helper import (  # noqa: E402
    T1_S_SET, RANGLU_SIDS, is_20cm_sellable_sfc, should_keep_strong_20cm_sfc,
    recompute_20cm_yield_0925_sfc, recompute_fangong_preempt_sfc,
    compute_d15_window, run_s6_forward_mirror, strip_luck_vs_ref,
)
from _w4d_eval_engine import compute_perf_stats, eval_subaccount_dr  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _v3_redteam_lib import sim_unmasked_portfolio  # noqa: E402


def run_s6_sel_noyield(
    df_s5: pd.DataFrame, df_tier2: pd.DataFrame, stk_map: dict, base_rank_fn: Callable,
    cal: list[str], prev_map: dict[str, str], hs300_map: dict[str, float],
    fee_bps: float, zdjk_fn: Callable, mkt_amt_map: dict[str, float],
    noyield_strats: set[str],
) -> dict[str, Any]:
    """Exact run_s6_forward_mirror clone allowing selective no-yield on specified Tier-2 strategies."""
    lo_dt, hi_dt = cal[0], cal[-1]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    rank_fn = make_tier2_aware_rank_fn(base_rank_fn)
    s5_fee_rt = float(fee_bps) / 10000.0
    s5_sub = df_s5[(df_s5["buy_date"] >= lo_dt) & (df_s5["buy_date"] <= hi_dt)].copy()
    s5_sub["is_tier2"] = False
    t2_sub = df_tier2[(df_tier2["buy_date"] >= lo_dt) & (df_tier2["buy_date"] <= hi_dt)].copy()
    t2_sub["is_tier2"] = True
    comb = pd.concat([s5_sub, t2_sub], ignore_index=True)

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in comb.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, yield_evs = [], []
    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0
    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        cands_raw = []
        for r in by_dt.get(buy_d, []):
            bh = int(r["buy_hhmm"])
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            zd_sig = sd if bh < 1450 else (prev_td if prev_td else sd)
            if zdjk_fn(zd_sig, buy_d, str(r["code6"])):
                continue
            cands_raw.append(r)
        if cur_hold is not None and cur_ed < buy_d:
            cur_hold = None
        if cur_hold is not None and buy_d > cur_hold["buy_date"]:
            held_c6 = str(cur_hold["code6"]).zfill(6)
            if bool(cur_hold.get("is_tier2", False)) and str(cur_hold.get("strategy", "")) not in noyield_strats:
                s5_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6]
                if s5_cands:
                    s5_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                    ok_s, _ = is_sellable_0925_universal(stk_map.get(held_c6), buy_d)
                    if ok_s:
                        nr, nsegs = recompute_tier2_yield_0925(stk_map[held_c6], cur_hold, buy_d, fee_bps, 30.0, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "to": s5_cands[0]["sid"]})
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(nr), nsegs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"], cur_hold["was_yielded"] = buy_d, 925, True
                        cur_hold, cur_ed, cur_eh = None, buy_d, 924
            elif cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925):
                cur_hold = None
            elif cur_hold["sid"] == "s_fangong":
                held_codes = set(str(cur_hold["code6"]).split("|"))
                pre_pool = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and c["sid"] not in ({"s_fangong"} | RANGLU_SIDS) and str(c["code6"]) not in held_codes and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in T1_S_SET))]
                if pre_pool:
                    pre_pool.sort(key=lambda r: rank_fn(r, buy_d, None))
                    pc = pre_pool[0]
                    bh_new = int(pc["buy_hhmm"])
                    is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in T1_S_SET)
                    eh_ex = 925 if is_0925_k else bh_new
                    ok_s, n_ret, n_segs = recompute_fangong_preempt_sfc(stk_map, cur_hold, buy_d, eh_ex, s5_fee_rt, 30.0, cal)
                    if ok_s:
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, int(eh_ex)
                        cur_hold, cur_ed, cur_eh = None, buy_d, (924 if is_0925_k else bh_new - 1)
            elif (not bool(cur_hold.get("is_tier2", False))) and cur_hold["sid"] in RANGLU_SIDS:
                rk_cur = base_rank_fn(cur_hold, buy_d, None)
                s4_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and c["sid"] not in RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6 and base_rank_fn(c, buy_d, None)[:3] < rk_cur[:3] and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET)]
                if s4_cands:
                    s4_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                    stk = stk_map.get(held_c6)
                    if is_20cm_sellable_sfc(stk, buy_d) and (not should_keep_strong_20cm_sfc(stk, buy_d)):
                        n_ret, n_segs = recompute_20cm_yield_0925_sfc(stk, cur_hold, buy_d, s5_fee_rt, 30.0, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["sid"], "code6": held_c6, "to": s4_cands[0]["sid"]})
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, 925
                        cur_hold, cur_ed, cur_eh = None, buy_d, 924
        if cur_hold is not None and (cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925)):
            cur_hold = None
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
    return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf, "yield_events": yield_evs, "blocked_events": []}


def _to_tier1(df: pd.DataFrame, prev_all: dict, ice_3d_max: dict, sid: str = "s_duli_abn", min_mkt_t: float | None = 1.3, max_mkt_t: float | None = None) -> pd.DataFrame:
    rows = []
    for r in df.to_dict("records"):
        mt = float(r.get("mkt_t", 0.0))
        if min_mkt_t is not None and mt < min_mkt_t: continue
        if max_mkt_t is not None and mt >= max_mkt_t: continue
        bd, bh = str(r["buy_date"])[:10], int(r["buy_hhmm"])
        prev_td = prev_all.get(bd, "")
        sd = str(r["orig_sig_date"])[:10] if bh < 1450 else prev_td
        zd_k = prev_td if bh >= 1450 else sd
        rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": bh,
            "exit_date": str(r["exit_date"])[:10], "exit_hhmm": int(r["exit_hhmm"]),
            "code6": str(r["code6"]).zfill(6), "name": str(r["name"]),
            "sid": sid, "strategy": sid, "tier": sid,
            "score": float(r.get("t_amt_yi", 0.0)), "gross_ret": float(r["gross_ret"]),
            "net_ret": float(r["net_ret_080"]), "is_untrig": False,
            "mtm_pairs_json": str(r["mtm_pairs_json"]), "tie_amt_bps": float(r.get("t_amt_yi", 0.0)),
            "is_wide": False, "mkt_ice_3d_max": int(ice_3d_max.get(zd_k, 0)),
        })
    return pd.DataFrame(rows)


def _to_t2(df: pd.DataFrame, tag: str, prev_all: dict, mkt_amt_t: dict, ice_3d_max: dict, sub_prio: float) -> pd.DataFrame:
    d = df.copy()
    d["sig_date"] = d["orig_sig_date"].astype(str).str[:10]
    d["score"] = d["t_amt_yi"].astype(float)
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["exit_date"] = d["exit_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    return lt.prepare_tier2_candidates(d, tag, prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=sub_prio)


def main() -> None:
    t0 = time.time()
    pkg = lt.load_or_build_2026_s6_ext(force=False)
    cal_26, prev_all, mkt_amt_t, hs300_map = pkg["cal_2026"], pkg["prev_all"], pkg["mkt_amt_t"], pkg["hs300_map"]
    ice_3d_max, v3_ext, v3_yz2, t2_abn, t2_d4b = pkg["ice_3d_max"], pkg["v3_ext"], pkg["v3_ext_yz2"], pkg["t2_abn"], pkg["t2_d4b"]
    stk_map, zdjk_fn = pkg["stk_map"], pkg["zdjk_fn"]
    amt_t1 = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in cal_26}

    # Load pre-built 2026 trades from step1
    from step1_2026_sensitivity_and_trades import _build_trades_2026
    import _lib_prewave as lp, _lib_sim as ls
    bms, _, c3_ret, _ = lp.load_indices()
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in pkg["cal_full"]], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lt.PREV_PW / "_cache/prewave_mother_pool.parquet")
    pool_26 = pool[pool["t1_date"] >= "2026-01-01"].copy().reset_index(drop=True)
    oh = pd.read_parquet(lt.PREV_PW / "_cache/prewave_cand_ohlc.parquet")
    stk_pw = ls.build_stk_dict(oh[oh["date"] >= "2025-12-01"].copy().reset_index(drop=True), pkg["cal_full"])
    a14 = pool_26["a14_t_ok"] & (pool_26["sp10_t"] > 0.0) & (pool_26["wave_class"] == "PreWave_1_8d") & (pool_26["mkt_t"] >= 1.3)
    pw_dfs = {
        "RA_Wide": _build_trades_2026(pool_26, stk_pw, imaps, False, {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}, a14 & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0)),
        "RA_Core": _build_trades_2026(pool_26, stk_pw, imaps, False, {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}, a14 & pool_26["pre_stk"].isin([1, 2]) & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0)),
        "RA_Wide_Abn95": _build_trades_2026(pool_26, stk_pw, imaps, False, {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.95, "weak_open_cut": -0.05}, a14 & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0)),
        "RA_Wide_T3": _build_trades_2026(pool_26, stk_pw, imaps, False, {"hold_cap": 3, "zt_ride": False, "weak_open_cut": -0.05}, a14 & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0)),
        "RA_3_6B_sp15": _build_trades_2026(pool_26, stk_pw, imaps, False, {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}, a14 & pool_26["streak"].between(3, 6) & (pool_26["sp10_t"] <= 15.0)),
        "RB_Core": _build_trades_2026(pool_26, stk_pw, imaps, True, {"hold_cap": 2, "zt_ride": True}, a14 & pool_26["pre_stk"].isin([1, 2]) & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0) & pool_26["t1_c_gt_o"]),
        "RB_Wide_All": _build_trades_2026(pool_26, stk_pw, imaps, True, {"hold_cap": 2, "zt_ride": True}, a14 & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0)),
        "RB_3_6B_sp15": _build_trades_2026(pool_26, stk_pw, imaps, True, {"hold_cap": 2, "zt_ride": True}, a14 & pool_26["streak"].between(3, 6) & (pool_26["sp10_t"] <= 15.0)),
    }

    rk_def = lt.rpe.make_regime_rank_fn(amt_t1, lt.rpc.S45_PRIO_DEFAULT, lt.rpc.S45_SUB_DEFAULT, [], True)
    rk_p015 = lt.rpe.make_regime_rank_fn(amt_t1, {**lt.rpc.S45_PRIO_DEFAULT, "s_duli_abn": 0.15}, lt.rpc.S45_SUB_DEFAULT, [], True)
    rk_p005 = lt.rpe.make_regime_rank_fn(amt_t1, {**lt.rpc.S45_PRIO_DEFAULT, "s_duli_abn": 0.05}, lt.rpc.S45_SUB_DEFAULT, [], True)
    t2_12 = pd.concat([t2_abn, t2_d4b], ignore_index=True)

    # Reference baselines (S6.0 12-leg Active with D4b + 11-leg NoD4b)
    ref12_80 = run_s6_forward_mirror(v3_ext, t2_12, stk_map, rk_def, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    ref12_120 = run_s6_forward_mirror(v3_ext, t2_12, stk_map, rk_def, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    ref11_80 = run_s6_forward_mirror(v3_ext, t2_abn, stk_map, rk_def, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    ref11_120 = run_s6_forward_mirror(v3_ext, t2_abn, stk_map, rk_def, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

    def _t1(nm: str, max_m: float | None = None) -> pd.DataFrame:
        return pd.concat([v3_ext, _to_tier1(pw_dfs[nm], prev_all, ice_3d_max, max_mkt_t=max_m)], ignore_index=True)

    # Specs: (id, desc, base_is_12leg, df_s5, df_t2, rk, mode, noyield_set)
    specs = [
        ("00_S6_12Leg_Active", "现役S6.0(12席含独立四板)", True, v3_ext, t2_12, rk_def, "plan_A", set()),
        ("01_S6_11Leg_NoD4b", "对照S6.0(11席不含独立四板)", False, v3_ext, t2_abn, rk_def, "plan_A", set()),
        ("02_S6_12Leg_Yizi2Sens", "对照S6.0(独立五板一字<=2)", True, v3_yz2, t2_12, rk_def, "plan_A", set()),
        # (A) 主钱袋高顺位抢槽
        ("A1_T1_RA_Wide_p015", "(A)高顺位:早盘全波段(排五板后p0.15)", True, _t1("RA_Wide"), t2_12, rk_p015, "plan_A", set()),
        ("A2_T1_RA_Wide_p005", "(A)高顺位:早盘全波段(排五板前p0.05)", True, _t1("RA_Wide"), t2_12, rk_p005, "plan_A", set()),
        ("A3_T1_RA_Wide_13_22T", "(A)高顺位:早盘全波段[1.3,2.2T)p0.15", True, _t1("RA_Wide", 2.2), t2_12, rk_p015, "plan_A", set()),
        ("A4_T1_RA_Core_p015", "(A)高顺位:早盘1至2B(排五板后p0.15)", True, _t1("RA_Core"), t2_12, rk_p015, "plan_A", set()),
        ("A5_T1_RA_Abn95_p015", "(A)高顺位:早盘全波段+95%异动线(p0.15)", True, _t1("RA_Wide_Abn95"), t2_12, rk_p015, "plan_A", set()),
        ("A6_T1_RA_3_6B_sp15", "(A)高顺位:早盘3至6B贴线15%(p0.15)", True, _t1("RA_3_6B_sp15"), t2_12, rk_p015, "plan_A", set()),
        ("A7_T1_RA_Abn95_13_22T_p015", "(A)高顺位:早盘[1.3,2.2T)+95%止盈(p0.15)", True, _t1("RA_Wide_Abn95", 2.2), t2_12, rk_p015, "plan_A", set()),
        ("A8_T1_RA_Abn95_13_22T_p005", "(A)高顺位:早盘[1.3,2.2T)+95%止盈(p0.05)", True, _t1("RA_Wide_Abn95", 2.2), t2_12, rk_p005, "plan_A", set()),
        # (B) 主钱袋第2层早盘空仓让路 vs 持满不让路
        ("B1_T2_RA_Wide_Yield0925", "(B)第2层早盘全波段:次日09:25让路(排控异动后)", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RA_Wide"], "PW_RA_Wide", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "plan_A", set()),
        ("B2_T2_RA_Wide_PreAbn_Yield", "(B)第2层早盘全波段:09:25让路(排控异动前)", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RA_Wide"], "PW_RA_Wide", prev_all, mkt_amt_t, ice_3d_max, -0.1)], ignore_index=True), rk_def, "plan_A", set()),
        ("B3_T2_RA_Wide_NoYield_T2", "(B)第2层早盘全波段:持满T+2(信号后T+3)不让路", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RA_Wide"], "PW_RA_Wide", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "sel_noyield", {"PW_RA_Wide"}),
        ("B4_T2_RA_Wide_NoYield_T3", "(B)第2层早盘全波段:持满T+3(信号后T+4)不让路", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RA_Wide_T3"], "PW_RA_Wide_T3", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "sel_noyield", {"PW_RA_Wide_T3"}),
        ("B5_T2_RA_Core_Yield0925", "(B)第2层早盘1至2B:次日09:25让路", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RA_Core"], "PW_RA_Core", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "plan_A", set()),
        ("B6_T2_RA_Core_NoYield_T2", "(B)第2层早盘1至2B:持满不让路", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RA_Core"], "PW_RA_Core", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "sel_noyield", {"PW_RA_Core"}),
        ("B7_T2_RA_13_22T_Yield", "(B)第2层早盘[1.3,2.2T):次日09:25让路", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RA_Wide"][pw_dfs["RA_Wide"]["mkt_t"] < 2.2], "PW_RA_13_22", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "plan_A", set()),
        # (C) 主钱袋尾盘空仓让路 vs 独立四板
        ("C1_T2_RB_Core_WithD4b", "(C)第2层尾盘1至2B:排独立四板后", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RB_Core"], "PW_RB_Core", prev_all, mkt_amt_t, ice_3d_max, 0.6)], ignore_index=True), rk_def, "plan_A", set()),
        ("C2_T2_RB_Core_BeforeD4b", "(C)第2层尾盘1至2B:排独立四板前", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RB_Core"], "PW_RB_Core", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "plan_A", set()),
        ("C3_T2_RB_Core_NoD4b", "(C)第2层尾盘1至2B:替代独立四板(无四板)", False, v3_ext, pd.concat([t2_abn, _to_t2(pw_dfs["RB_Core"], "PW_RB_Core", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "plan_A", set()),
        ("C4_T2_RB_Wide_WithD4b", "(C)第2层尾盘全波段:排独立四板前", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RB_Wide_All"], "PW_RB_Wide", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "plan_A", set()),
        ("C5_T2_RB_3_6B_sp15", "(C)第2层尾盘3至6B宽:排独立四板前", True, v3_ext, pd.concat([t2_12, _to_t2(pw_dfs["RB_3_6B_sp15"], "PW_RB_36B", prev_all, mkt_amt_t, ice_3d_max, 0.2)], ignore_index=True), rk_def, "plan_A", set()),
    ]

    s6_rows, diff_rows = [], []
    for sid_tag, desc, is12, d_s5, d_t2, rk_u, mode, ny_set in specs:
        if mode == "sel_noyield":
            r80 = run_s6_sel_noyield(d_s5, d_t2, stk_map, rk_u, cal_26, prev_all, hs300_map, 80.0, zdjk_fn, mkt_amt_t, ny_set)
            r120 = run_s6_sel_noyield(d_s5, d_t2, stk_map, rk_u, cal_26, prev_all, hs300_map, 120.0, zdjk_fn, mkt_amt_t, ny_set)
        else:
            r80 = run_s6_forward_mirror(d_s5, d_t2, stk_map, rk_u, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            r120 = run_s6_forward_mirror(d_s5, d_t2, stk_map, rk_u, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        ref_t2 = t2_12 if is12 else t2_abn
        ref_r80 = ref12_80 if is12 else ref11_80
        ref_r120 = ref12_120 if is12 else ref11_120
        sl80 = None if (sid_tag.startswith("0") or mode == "sel_noyield") else strip_luck_vs_ref(v3_ext, ref_r80["tdf"], d_s5, d_t2, r80, stk_map, rk_u, cal_26, prev_all, hs300_map, 80.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=ref_t2)
        sl120 = None if (sid_tag.startswith("0") or mode == "sel_noyield") else strip_luck_vs_ref(v3_ext, ref_r120["tdf"], d_s5, d_t2, r120, stk_map, rk_u, cal_26, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=ref_t2)

        t3 = r80["tdf"]
        pw_exec = t3[t3["strategy"].astype(str).str.startswith("PW_") | (t3["sid"].astype(str) == "s_duli_abn")] if not t3.empty else pd.DataFrame()
        pw_h2 = pw_exec[pw_exec["buy_date"] >= "2026-07-01"] if not pw_exec.empty else pw_exec

        for wn, lo, hi in lt.WINDOWS_2026:
            w80 = compute_d15_window(r80, lo, hi)
            w120 = compute_d15_window(r120, lo, hi)
            sc80 = compute_d15_window(sl80["res_casc"], lo, hi)["nav"] if sl80 else w80["nav"]
            sc120 = compute_d15_window(sl120["res_casc"], lo, hi)["nav"] if sl120 else w120["nav"]
            s6_rows.append({
                "spec": sid_tag, "desc": desc, "window": wn,
                "pw_n": int((pw_exec["buy_date"] >= lo).sum()) if not pw_exec.empty else 0,
                "pw_wr%": round(float((pw_exec.loc[pw_exec["buy_date"] >= lo, "net_ret"] > 0).mean() * 100.0), 1) if (not pw_exec.empty and (pw_exec["buy_date"] >= lo).any()) else 0.0,
                "yield_n": int(sum(1 for e in r80["yield_events"] if e["dt"] >= lo and str(e["from"]).startswith("PW_"))),
                "n_tr": w80["n"], "wr%": w80["wr%"], "nav80x": w80["nav"], "stripCasc80x": sc80, "mdd80%": w80["mdd%"],
                "nav120x": w120["nav"], "stripCasc120x": sc120, "mdd120%": w120["mdd%"],
                "c300x": w80["c300_x"], "ex300_80_pp": w80["ex300_pp"], "ex300_120_pp": w120["ex300_pp"],
            })

        # Detailed 2026-07+ diff ledger vs S6.0_12Leg_Active (or 11Leg for C3)
        b_tdf = ref_r80["tdf"]
        v_tdf = r80["tdf"]
        b_h2 = {(str(r.buy_date)[:10], str(r.sid), str(r.code6)): (str(r.name), str(r.strategy), str(r.exit_date)[:10], float(r.net_ret)) for r in b_tdf[b_tdf["buy_date"] >= "2026-07-01"].itertuples(index=False)} if not b_tdf.empty else {}
        v_h2 = {(str(r.buy_date)[:10], str(r.sid), str(r.code6)): (str(r.name), str(r.strategy), str(r.exit_date)[:10], float(r.net_ret)) for r in v_tdf[v_tdf["buy_date"] >= "2026-07-01"].itertuples(index=False)} if not v_tdf.empty else {}
        for k in sorted(set(b_h2) - set(v_h2)):
            nm, stg, ed, nr = b_h2[k]
            diff_rows.append({"spec": sid_tag, "diff_type": "CROWDED_OUT", "buy_date": k[0], "exit_date": ed, "code6": k[2], "name": nm, "strategy": stg, "net_ret_080": round(nr * 100, 2)})
        for k in sorted(set(v_h2) - set(b_h2)):
            nm, stg, ed, nr = v_h2[k]
            diff_rows.append({"spec": sid_tag, "diff_type": "ADDED_OR_SWAPPED_IN", "buy_date": k[0], "exit_date": ed, "code6": k[2], "name": nm, "strategy": stg, "net_ret_080": round(nr * 100, 2)})
        for k in sorted(set(v_h2) & set(b_h2)):
            if abs(v_h2[k][3] - b_h2[k][3]) > 1e-5:
                diff_rows.append({"spec": sid_tag, "diff_type": f"MODIFIED_EXIT(was {b_h2[k][2]} {b_h2[k][3]*100:+.2f}%)", "buy_date": k[0], "exit_date": v_h2[k][2], "code6": k[2], "name": v_h2[k][0], "strategy": v_h2[k][1], "net_ret_080": round(v_h2[k][3] * 100, 2)})

    df_s6 = pd.DataFrame(s6_rows)
    df_diff = pd.DataFrame(diff_rows)
    df_s6.to_csv(CUR / "step2_s6_placements_2026.csv", index=False)
    df_diff.to_csv(CUR / "step2_s6_collisions_2026h2.csv", index=False)

    # (D) Subaccount V3 5-core + duli20cm evaluation in 2026 windows
    legs = {
        "Abn_1s": (_norm_tr(lt.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet"), 1),
        "Y5_2s": (_norm_tr(lt.RD_V3 / "track1_y4a_y5/y5/opt_trades.parquet"), 2),
        "Y4a_1s": (_norm_tr(lt.RD_V3 / "track1_y4a_y5/y4a/opt_trades.parquet"), 1),
        "M5b_1s": (_norm_tr(lt.RD_V3 / "track2_abn_m5b/m5b/opt_trades.parquet"), 1),
        "C1_2s": (_norm_tr(lt.RD_V3 / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"), 2),
        "Duli20_1s": (_norm_tr(lt.RD_V3 / "track3_20cm_4b/duli20cm/opt_trades.parquet"), 1),
        "PW_RA_Wide_1s": (_to_t2(pw_dfs["RA_Wide"], "PW_RA_Wide", prev_all, mkt_amt_t, ice_3d_max, 0.0), 1),
        "PW_RA_Core_1s": (_to_t2(pw_dfs["RA_Core"], "PW_RA_Core", prev_all, mkt_amt_t, ice_3d_max, 0.0), 1),
        "PW_RA_Abn95_1s": (_to_t2(pw_dfs["RA_Wide_Abn95"], "PW_RA_Abn95", prev_all, mkt_amt_t, ice_3d_max, 0.0), 1),
        "PW_RB_Wide_1s": (_to_t2(pw_dfs["RB_Wide_All"], "PW_RB_Wide", prev_all, mkt_amt_t, ice_3d_max, 0.0), 1),
    }
    sub5 = [("Abn_1s", 0.25), ("Y5_2s", 0.20), ("Y4a_1s", 0.20), ("M5b_1s", 0.15), ("C1_2s", 0.20)]
    sub6_d20 = [(k, w * 0.95) for k, w in sub5] + [("Duli20_1s", 0.05)]
    sub_ports = {
        "D0_Sub5_Base": sub5,
        "D1_Sub5_Plus10_RA_Wide": [(k, w * 0.90) for k, w in sub5] + [("PW_RA_Wide_1s", 0.10)],
        "D2_Sub5_Plus15_RA_Wide": [(k, w * 0.85) for k, w in sub5] + [("PW_RA_Wide_1s", 0.15)],
        "D3_Sub5_Plus10_RA_Abn95": [(k, w * 0.90) for k, w in sub5] + [("PW_RA_Abn95_1s", 0.10)],
        "D4_Sub5_Plus10_RA_Core": [(k, w * 0.90) for k, w in sub5] + [("PW_RA_Core_1s", 0.10)],
        "D5_Sub5_Plus5D20_Base": sub6_d20,
        "D6_Sub5_Plus5D20_Plus10_RA_Wide": [(k, w * 0.90) for k, w in sub6_d20] + [("PW_RA_Wide_1s", 0.10)],
        "D7_PW_RA_Wide_1s_Only": [("PW_RA_Wide_1s", 1.0)],
        "D8_PW_RA_Abn95_1s_Only": [("PW_RA_Abn95_1s", 1.0)],
    }
    sub_rows = []
    for wn, lo, hi in lt.WINDOWS_2026:
        for pn, wts in sub_ports.items():
            r = sim_unmasked_portfolio(legs, wts, cal_26, c3_ret, lo=lo, hi=hi, fees=(80.0, 120.0))
            f80, f120 = r["by_fee"][80], r["by_fee"][120]
            sub_rows.append({
                "window": wn, "portfolio": pn,
                "nav80": f80["nav"], "mdd80%": f80["mdd%"], "ex300_80": f80["ex300"],
                "nav120": f120["nav"], "mdd120%": f120["mdd%"], "sharpe120": f120["sharpe"], "ex300_120": f120["ex300"],
            })
    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(CUR / "step2_subaccount_2026.csv", index=False)

    # Check overlaps & daily correlation in 2026
    dr_map = {k: eval_subaccount_dr(legs, [(k, 1.0)], cal_26, 120.0) for k in ("Abn_1s", "Y5_2s", "Y4a_1s", "M5b_1s", "C1_2s", "Duli20_1s", "PW_RA_Wide_1s", "PW_RA_Abn95_1s")}
    dr_map["S6_12Leg"] = ref12_120["dr"]
    cm = pd.DataFrame(dr_map).corr().round(4)
    cm.to_csv(CUR / "step2_corr120_2026.csv")

    pw_keys = set(zip(pw_dfs["RA_Wide"]["buy_date"].astype(str), pw_dfs["RA_Wide"]["code6"].astype(str)))
    ov = {k: len(pw_keys & set(zip(legs[k][0]["buy_date"].astype(str), legs[k][0]["code6"].astype(str)))) for k in ("Abn_1s", "Y5_2s", "Y4a_1s", "M5b_1s", "C1_2s", "Duli20_1s")}
    ov["S6_12Leg_Active"] = len(pw_keys & set(zip(ref12_80["tdf"]["buy_date"].astype(str), ref12_80["tdf"]["code6"].astype(str))))
    (CUR / "step2_overlaps_2026.json").write_text(json.dumps(ov, indent=2), encoding="utf-8")

    print(f"[step2 DONE in {time.time()-t0:.1f}s]")
    for wn in ("W1_2610_Plus", "W2_2607_Plus", "W3_2026_Full"):
        print(f"\n=== S6.0 Placements [{wn}] ===")
        print(df_s6[df_s6["window"] == wn][["spec","pw_n","yield_n","nav80x","stripCasc80x","mdd80%","nav120x","stripCasc120x","ex300_80_pp"]].to_string(index=False))
    print("\n=== 2026-07+ Collision Diff Events (vs Reference) ===")
    print(df_diff.to_string(index=False))
    print("\n=== 2号副仓 2026 Comparison ===")
    print(df_sub[["window","portfolio","nav80","mdd80%","nav120","mdd120%","ex300_80","ex300_120"]].to_string(index=False))
    print("\n=== 2026 Trade Overlaps (buy_date, code6) & 120bps Corr ===")
    print("Overlaps:", ov)
    print(cm[["PW_RA_Wide_1s", "PW_RA_Abn95_1s"]])


if __name__ == "__main__":
    main()
