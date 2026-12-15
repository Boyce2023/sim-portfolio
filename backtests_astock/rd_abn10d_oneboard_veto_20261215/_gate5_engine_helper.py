#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_gate5_engine_helper.py — Self-contained SFC_PQ-backed S6.0 forward mirror & D15/stripCasc evaluator."""
from __future__ import annotations

import json, math, os, sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
T4_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
for _p in (T4_DIR, W3_DIR, S5_DIR / "regime_prio", S5_DIR / "tier3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _t2_yield_data import (  # noqa: E402
    dt_px_half_up,
    is_sellable_0925_universal,
    load_universal_stk_map,
    recompute_tier2_yield_0925,
    rescale_native_mtm,
)
from s5_tier2_uncond_yield_engine import make_tier2_aware_rank_fn  # noqa: E402

T1_S_SET = {"3to4_S(>=102)", "high_S(>=96)"}
RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}


def is_20cm_sellable_sfc(stk: dict[str, Any] | None, dt: str) -> bool:
    """Exact replica of ydl.is_20cm_sellable_0925 using SFC_PQ stk_map."""
    if stk is None or dt not in stk["d2i"]:
        return False
    k = stk["d2i"][dt]
    if bool(stk["is_yizi"][k]) and bool(stk["is_dt"][k]):
        return False
    op = float(stk["open"][k])
    ao = float(stk["ao"][k])
    if not (np.isfinite(op) and op > 0 and np.isfinite(ao) and ao > 0):
        return False
    if k > 0:
        prev_c = float(stk["close"][k - 1])
        dt_px = round(prev_c * 0.80, 2)
        if op <= dt_px + 1e-6:
            return False
    return True


def should_keep_strong_20cm_sfc(stk: dict[str, Any] | None, dt: str) -> bool:
    """Exact replica of yse._should_keep_strong_20cm('keep_zt', ...) using SFC_PQ."""
    if stk is None or dt not in stk["d2i"]:
        return False
    k = stk["d2i"][dt]
    return bool(stk["is_zt"][k - 1]) if k > 0 else False


def recompute_20cm_yield_0925_sfc(
    stk: dict[str, Any], rec: dict[str, Any], yield_dt: str,
    fee_rt: float, preempt_bps: float, d2i_cal: dict[str, int],
) -> tuple[float, list[tuple[int, float]]]:
    """Exact replica of yse._recompute_20cm_yield_0925 using SFC_PQ stk_map."""
    bd = str(rec["buy_date"])[:10]
    b0 = stk["d2i"][bd]
    k_ex = stk["d2i"][yield_dt]
    b_px = float(stk["ao"][b0])
    fr_m = 1.0 - preempt_bps / 10000.0
    sell_adj = float(stk["ao"][k_ex]) * fr_m
    segs: list[tuple[int, float]] = []
    prev_adj = b_px
    for tk in range(b0, k_ex + 1):
        dt_s = stk["dates"][tk]
        ti = d2i_cal.get(dt_s)
        if tk < k_ex:
            ac_t = float(stk["ac"][tk]) if (np.isfinite(stk["ac"][tk]) and stk["ac"][tk] > 0) else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (sell_adj * (1.0 - fee_rt)) / prev_adj
        if ti is not None:
            segs.append((ti, float(m)))
    net_ret = (sell_adj / b_px) * (1.0 - fee_rt) - 1.0
    return float(net_ret), segs


def recompute_fangong_preempt_sfc(
    stk_map: dict[str, dict[str, Any]], rec: dict[str, Any], preempt_dt: str,
    preempt_hhmm: int, fee_rt: float, preempt_bps: float, cal_target: list[str],
) -> tuple[bool, float, list[tuple[int, float]]]:
    """Exact replica of _recompute_jiushi_preempt (+ safe 20cm fallback) using SFC_PQ."""
    legs = json.loads(rec["legs_json"])
    bd_r = str(rec["buy_date"])[:10]
    is_0925 = preempt_hhmm <= 925
    open_legs = [
        lg for lg in legs
        if (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)
    ]
    for lg in open_legs:
        stk = stk_map.get(str(lg["code6"]).zfill(6))
        if stk is None or preempt_dt not in stk["d2i"] or bd_r not in stk["d2i"]:
            return False, 0.0, []
        ok_s, _ = is_sellable_0925_universal(stk, preempt_dt)
        if not ok_s:
            return False, 0.0, []

    fr_m = 1.0 - preempt_bps / 10000.0
    d2i_cal = {d: i for i, d in enumerate(cal_target)}
    k_n = len(legs)
    max_ed = max([preempt_dt] + [str(lg["exit_date"])[:10] for lg in legs])
    cal_sub = [d for d in cal_target if bd_r <= d <= max_ed]
    if preempt_dt not in cal_sub or bd_r not in cal_sub:
        return False, 0.0, []

    leg_curves = []
    for lg in legs:
        c6 = str(lg["code6"]).zfill(6)
        stk = stk_map.get(c6)
        if stk is None:
            return False, 0.0, []
        is_open = (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)
        ex_d = preempt_dt if is_open else str(lg["exit_date"])[:10]
        i_b = stk["d2i"].get(bd_r)
        if i_b is None:
            return False, 0.0, []
        b_px = float(stk["ao"][i_b])
        v_cur, prev_p, curve = 1.0 / k_n, b_px, {}
        for ds in cal_sub:
            if ds > ex_d:
                break
            idx_k = stk["d2i"].get(ds)
            ao_t = float(stk["ao"][idx_k]) if idx_k is not None else np.nan
            ac_t = float(stk["ac"][idx_k]) if idx_k is not None else np.nan
            if ds < ex_d:
                c_p = ac_t if (np.isfinite(ac_t) and ac_t > 0) else prev_p
                v_cur *= (c_p / prev_p)
                prev_p = c_p
            else:
                if is_open:
                    op_p = ao_t
                    cl_p = ac_t if (np.isfinite(ac_t) and ac_t > 0) else op_p
                    e_p = (op_p if is_0925 else min(op_p, cl_p)) * fr_m
                else:
                    e_p = ac_t if (np.isfinite(ac_t) and ac_t > 0) else prev_p
                v_cur *= (e_p / prev_p) * (1.0 - fee_rt)
            curve[ds] = v_cur
        leg_curves.append((ex_d, curve, v_cur))

    p_prev = 1.0
    segs: list[tuple[int, float]] = []
    for ds in cal_sub:
        p_cur = sum((cv[ds] if ds <= ex_d else v_end) for ex_d, cv, v_end in leg_curves)
        if ds in d2i_cal:
            segs.append((d2i_cal[ds], float(p_cur / p_prev)))
        p_prev = p_cur
    return True, float(p_prev - 1.0), segs


def make_rand_rank_fn(seed: int) -> Callable[[dict[str, Any], str, Any], tuple]:
    rng = np.random.default_rng(seed)
    cache_k: dict[tuple[str, str, str], float] = {}

    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        key = (str(r.get("buy_date", ""))[:10], str(r.get("sid", "")), str(r.get("code6", "")))
        val = cache_k.get(key)
        if val is None:
            val = float(rng.random())
            cache_k[key] = val
        return (val, key[2])
    return _rk


def run_s6_forward_mirror(
    df_s5: pd.DataFrame,
    df_tier2: pd.DataFrame | None,
    stk_map: dict[str, dict[str, Any]],
    base_rank_fn: Callable[[dict[str, Any], str, Any], tuple],
    cal: list[str],
    prev_map: dict[str, str],
    hs300_map: dict[str, float],
    fee_bps: float = 80.0,
    preempt_bps: float = 30.0,
    yield_mode: str = "plan_A",
    rand_seed: int | None = None,
    zdjk_fn: Callable[[str, str, str], bool] | None = None,
    apply_u1_zdjk: bool = False,
    apply_u6_5ban_amt: bool = False,
    mkt_amt_map: dict[str, float] | None = None,
    blocked_keys: set[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    """Self-contained exact clone of _w4d_eval_engine.run_unified_forward_mirror (1-slot)."""
    lo_dt, hi_dt = cal[0], cal[-1]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    rank_fn = make_rand_rank_fn(rand_seed) if rand_seed is not None else make_tier2_aware_rank_fn(base_rank_fn)
    s5_fee_rt = float(fee_bps) / 10000.0

    s5_sub = df_s5[(df_s5["buy_date"] >= lo_dt) & (df_s5["buy_date"] <= hi_dt)].copy()
    s5_sub["is_tier2"] = False
    if df_tier2 is not None and not df_tier2.empty:
        t2_sub = df_tier2[(df_tier2["buy_date"] >= lo_dt) & (df_tier2["buy_date"] <= hi_dt)].copy()
        t2_sub["is_tier2"] = True
        comb = pd.concat([s5_sub, t2_sub], ignore_index=True)
    else:
        comb = s5_sub

    if blocked_keys:
        k_ser = pd.Series(list(zip(comb["buy_date"].astype(str).str[:10], comb["sid"].astype(str), comb["code6"].astype(str).str.zfill(6))), index=comb.index)
        comb = comb[~k_ser.isin(blocked_keys)].copy()

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in comb.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, waits, yield_evs, blk_evs = [], [], [], []
    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0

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
            if apply_u6_5ban_amt and str(r["sid"]) == "s_5ban" and mkt_amt_map is not None:
                if float(mkt_amt_map.get(sd, 0.0)) >= 2.2:
                    continue
            cands_raw.append(r)

        if cur_hold is not None and cur_ed < buy_d:
            cur_hold = None

        if cur_hold is not None and buy_d > cur_hold["buy_date"]:
            held_c6 = str(cur_hold["code6"]).zfill(6)
            if bool(cur_hold.get("is_tier2", False)) and yield_mode != "no_yield":
                s5_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6]
                trig = s5_cands if yield_mode == "plan_A" else [c for c in s5_cands if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET]
                if trig:
                    trig.sort(key=lambda r: rank_fn(r, buy_d, None))
                    ok_s, why = is_sellable_0925_universal(stk_map.get(held_c6), buy_d)
                    if ok_s:
                        nr, nsegs = recompute_tier2_yield_0925(stk_map[held_c6], cur_hold, buy_d, fee_bps, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "to": trig[0]["sid"]})
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(nr), nsegs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"], cur_hold["was_yielded"] = buy_d, 925, True
                        cur_hold, cur_ed, cur_eh = None, buy_d, 924
                    else:
                        blk_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "reason": why})
            elif cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925):
                cur_hold = None
            elif cur_hold["sid"] == "s_fangong":
                held_codes = set(str(cur_hold["code6"]).split("|"))
                pre_pool = [
                    c for c in cands_raw
                    if (not bool(c.get("is_tier2", False))) and c["sid"] not in ({"s_fangong"} | RANGLU_SIDS)
                    and str(c["code6"]) not in held_codes
                    and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in T1_S_SET))
                ]
                if pre_pool:
                    pre_pool.sort(key=lambda r: rank_fn(r, buy_d, None))
                    pc = pre_pool[0]
                    bh_new = int(pc["buy_hhmm"])
                    is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in T1_S_SET)
                    eh_ex = 925 if is_0925_k else bh_new
                    ok_s, n_ret, n_segs = recompute_fangong_preempt_sfc(stk_map, cur_hold, buy_d, eh_ex, s5_fee_rt, preempt_bps, cal)
                    if ok_s:
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, int(eh_ex)
                        cur_hold, cur_ed, cur_eh = None, buy_d, (924 if is_0925_k else bh_new - 1)
            elif (not bool(cur_hold.get("is_tier2", False))) and cur_hold["sid"] in RANGLU_SIDS:
                rk_cur = base_rank_fn(cur_hold, buy_d, None) if rand_seed is None else (1.0,)
                s4_cands = [
                    c for c in cands_raw
                    if (not bool(c.get("is_tier2", False))) and c["sid"] not in RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6
                    and (rand_seed is not None or base_rank_fn(c, buy_d, None)[:3] < rk_cur[:3])
                    and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET)
                ]
                if s4_cands:
                    s4_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                    stk = stk_map.get(held_c6)
                    if is_20cm_sellable_sfc(stk, buy_d) and (not should_keep_strong_20cm_sfc(stk, buy_d)):
                        n_ret, n_segs = recompute_20cm_yield_0925_sfc(stk, cur_hold, buy_d, s5_fee_rt, preempt_bps, d2i_cal)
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
                waits.append({"buy_date": buy_d, "sid": ch["sid"], "code6": ch["code6"]})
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
    return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf, "yield_events": yield_evs, "blocked_events": blk_evs}


def compute_d15_window(res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    cal_l = [str(d) for d in res["cal"]]
    idx = [i for i, d in enumerate(cal_l) if lo <= d <= hi]
    if not idx:
        return {"days": 0, "n": 0, "nav": 1.0, "mdd%": 0.0, "wr%": 0.0, "plr": 0.0, "avg_ret%": 0.0, "dew_day%": 0.0, "bl7%": 0.0, "c300_x": 1.0, "geo_ex300_x": 1.0, "ex300_pp": 0.0, "sharpe": 0.0, "calmar": 0.0, "m_wr%": "0/0"}
    dw = np.asarray(res["dr"], dtype=np.float64)[idx]
    cw = np.asarray(res["c300"], dtype=np.float64)[idx]
    eq = np.cumprod(1.0 + dw)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1])
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    c3x = float(np.prod(1.0 + cw))
    sd = float(np.std(dw, ddof=1)) if len(dw) > 1 else 0.0
    shp = float(np.mean(dw) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
    yrs = max(len(idx) / 242.0, 1e-6)
    cagr = (nav ** (1.0 / yrs) - 1.0) * 100.0 if nav > 0 else -100.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else (99.0 if cagr > 0 else 0.0)
    ym = np.array([cal_l[i][:7] for i in idx])
    mr = pd.DataFrame({"ym": ym, "r": dw}).groupby("ym", sort=True)["r"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    pos_m, tot_m = int((mr > 0).sum()), int(len(mr))

    tdf = res["tdf"]
    ts = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if (tdf is not None and not tdf.empty) else pd.DataFrame()
    if not ts.empty:
        r_arr = ts["net_ret"].to_numpy(float)
        w_arr, l_arr = r_arr[r_arr > 0], r_arr[r_arr <= 0]
        plr = float(w_arr.mean() / abs(l_arr.mean())) if len(w_arr) and len(l_arr) and abs(l_arr.mean()) > 1e-12 else 99.99
        wr = float((r_arr > 0).mean() * 100.0)
        avg_r = float(r_arr.mean() * 100.0)
        bl7 = float((r_arr <= -0.07).mean() * 100.0)
        n_tr = int(len(r_arr))
    else:
        plr, wr, avg_r, bl7, n_tr = 0.0, 0.0, 0.0, 0.0, 0
    return {
        "days": len(idx), "n": n_tr, "nav": round(nav, 4), "mdd%": round(mdd, 2),
        "wr%": round(wr, 1), "plr": round(plr, 2), "avg_ret%": round(avg_r, 2),
        "dew_day%": round(float(np.mean(dw) * 100.0), 4), "bl7%": round(bl7, 1),
        "c300_x": round(c3x, 4), "geo_ex300_x": round(nav / max(c3x, 1e-9), 4),
        "ex300_pp": round((nav - c3x) * 100.0, 2),
        "sharpe": round(shp, 2), "calmar": round(calmar, 2),
        "m_wr%": f"{pos_m}/{tot_m}({pos_m/max(tot_m,1)*100:.1f}%)",
    }


def strip_luck_vs_ref(
    ref_df: pd.DataFrame, ref_tdf: pd.DataFrame,
    var_df: pd.DataFrame, var_t2_df: pd.DataFrame | None, var_res: dict[str, Any],
    stk_map: dict[str, dict[str, Any]], base_rank_fn: Callable,
    cal: list[str], prev_map: dict[str, str], hs300_map: dict[str, float],
    fee_bps: float, yield_mode: str = "plan_A",
    zdjk_fn: Callable | None = None, apply_u1_zdjk: bool = False,
    apply_u6_5ban_amt: bool = False, mkt_amt_map: dict[str, float] | None = None,
    ref_t2_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    var_tdf = var_res["tdf"]
    b_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): (str(getattr(r, "name", "")), float(r.net_ret)) for r in ref_tdf.itertuples(index=False)} if not ref_tdf.empty else {}
    v_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): (str(getattr(r, "name", "")), float(r.net_ret)) for r in var_tdf.itertuples(index=False)} if not var_tdf.empty else {}
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in ref_df[~ref_df["is_untrig"].fillna(False)].itertuples(index=False)} if not ref_df.empty else set()
    if ref_t2_df is not None and not ref_t2_df.empty:
        b_pool |= {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in ref_t2_df.itertuples(index=False)}

    dr = sorted(set(b_keys) - set(v_keys))
    ad = sorted(set(v_keys) - set(b_keys))
    dr_dts = {k[0] for k in dr}
    swaps, unlocks, cascs = [], [], []
    for k in ad:
        if k[0] in dr_dts:
            swaps.append(k)
        elif k not in b_pool:
            unlocks.append(k)
        else:
            cascs.append(k)

    def _run_blk(blk: list[tuple[str, str, str]]) -> dict[str, Any]:
        if not blk:
            return var_res
        return run_s6_forward_mirror(
            var_df, var_t2_df, stk_map, base_rank_fn, cal, prev_map, hs300_map,
            fee_bps=fee_bps, preempt_bps=30.0, yield_mode=yield_mode,
            zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_u1_zdjk, apply_u6_5ban_amt=apply_u6_5ban_amt,
            mkt_amt_map=mkt_amt_map, blocked_keys=set(blk),
        )

    pos_adds = [k for k in sorted(ad, key=lambda x: v_keys[x][1], reverse=True) if v_keys[k][1] > 0]
    res_casc = _run_blk(cascs)
    res_add1 = _run_blk(pos_adds[:1])
    return {
        "drop_n": len(dr), "add_n": len(ad), "swap_n": len(swaps), "unlock_n": len(unlocks), "casc_n": len(cascs),
        "dr": dr, "ad": ad, "swaps": swaps, "unlocks": unlocks, "cascs": cascs,
        "b_keys": b_keys, "v_keys": v_keys, "res_casc": res_casc, "res_add1": res_add1,
    }
