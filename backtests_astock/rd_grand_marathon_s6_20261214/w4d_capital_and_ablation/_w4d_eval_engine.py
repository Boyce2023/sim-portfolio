#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4d_eval_engine.py — Unified 1-Slot/2-Slot Forward Mirror, Luck Stripper, 200x Shuffle & Split-Account Evaluator."""
from __future__ import annotations

import json, os, sys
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
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
T4_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
S4_YF = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for _p in (CUR, T4_DIR, W3_DIR, S4_YF):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _t2_yield_data import is_sellable_0925_universal, recompute_tier2_yield_0925, rescale_native_mtm  # noqa: E402
from s5_tier2_uncond_yield_engine import make_tier2_aware_rank_fn  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402

T1_S_SET = {"3to4_S(>=102)", "high_S(>=96)"}
RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}


def compute_perf_stats(cal: list[str] | np.ndarray, dr: np.ndarray, c300: np.ndarray, lo: str, hi: str) -> dict[str, Any]:
    """Compute NAV, daily MTM MDD%, Sharpe, Calmar, monthly win rate, and HS300 excess on [lo, hi]."""
    cal_l = [str(d) for d in cal]
    idx = [i for i, d in enumerate(cal_l) if lo <= d <= hi]
    if not idx:
        return {"days": 0, "nav": 1.0, "mdd%": 0.0, "sharpe": 0.0, "calmar": 0.0,
                "pos_m": 0, "tot_m": 0, "m_wr%": 0.0, "c300_x": 1.0, "ex300_x": 1.0, "ex300_pp": 0.0}
    dw = np.asarray(dr, dtype=np.float64)[idx]
    cw = np.asarray(c300, dtype=np.float64)[idx]
    eq = np.cumprod(1.0 + dw)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1])
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    sd = float(np.std(dw, ddof=1)) if len(dw) > 1 else 0.0
    shp = float(np.mean(dw) / sd * np.sqrt(242.0)) if sd > 0 else 0.0
    yrs = max(len(idx) / 242.0, 1e-6)
    cagr = (nav ** (1.0 / yrs) - 1.0) * 100.0 if nav > 0 else -100.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else (99.0 if cagr > 0 else 0.0)
    ym = np.array([cal_l[i][:7] for i in idx])
    mr = pd.DataFrame({"ym": ym, "r": dw}).groupby("ym", sort=True)["r"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    pos_m, tot_m = int((mr > 0).sum()), int(len(mr))
    c3x = float(np.prod(1.0 + cw))
    return {
        "days": len(idx), "nav": round(nav, 4), "mdd%": round(mdd, 2),
        "sharpe": round(shp, 2), "calmar": round(calmar, 2),
        "pos_m": pos_m, "tot_m": tot_m, "m_wr%": round(pos_m / max(tot_m, 1) * 100.0, 1),
        "c300_x": round(c3x, 4), "ex300_x": round(nav / max(c3x, 1e-9), 4),
        "ex300_pp": round((nav - c3x) * 100.0, 2),
    }


def _make_rand_rank_fn(seed: int) -> Callable[[dict[str, Any], str, Any], tuple]:
    """Deterministic per-day random priority rank_fn for 200x MC shuffle."""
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


def run_unified_forward_mirror(
    assets: dict[str, Any],
    df_s5: pd.DataFrame,
    df_tier2: pd.DataFrame | None,
    stk_map: dict[str, dict[str, Any]],
    base_rank_fn: Callable[[dict[str, Any], str, Any], tuple],
    cal: list[str],
    prev_map: dict[str, str],
    hs300_map: dict[str, float],
    fee_bps: float = 120.0,
    preempt_bps: float = 30.0,
    yield_mode: str = "plan_A",
    n_slots: int = 1,
    rand_seed: int | None = None,
    zdjk_fn: Callable[[str, str, str], bool] | None = None,
    apply_u1_zdjk: bool = False,
    apply_u6_5ban_amt: bool = False,
    mkt_amt_map: dict[str, float] | None = None,
    blocked_keys: set[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    """Strict 1-slot or 2-slot day-by-day forward mirror with Tier-2 yield, strip-luck mask, and 200x MC."""
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    lo_dt, hi_dt = cal[0], cal[-1]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    rank_fn = _make_rand_rank_fn(rand_seed) if rand_seed is not None else make_tier2_aware_rank_fn(base_rank_fn)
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
    # Slot state: list of dicts {"slot_id": int, "hold": dict|None, "ed": str, "eh": int}
    slots: list[dict[str, Any]] = [{"slot_id": k, "hold": None, "ed": "", "eh": 0} for k in range(n_slots)]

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

        for sl in slots:
            if sl["hold"] is not None and sl["ed"] < buy_d:
                sl["hold"] = None

        # Preemption / Yield checks (when all slots full or single-slot semantics)
        free_cnt = sum(1 for sl in slots if sl["ed"] < buy_d or (sl["ed"] == buy_d and sl["eh"] <= 924))
        for sl in slots:
            ch = sl["hold"]
            if ch is None or buy_d <= ch["buy_date"]:
                continue
            held_c6 = str(ch["code6"]).zfill(6)
            if bool(ch.get("is_tier2", False)) and yield_mode != "no_yield":
                s5_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6]
                trig = s5_cands if yield_mode == "plan_A" else [c for c in s5_cands if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET]
                if len(trig) > free_cnt:
                    trig.sort(key=lambda r: rank_fn(r, buy_d, None))
                    ok_s, why = is_sellable_0925_universal(stk_map.get(held_c6), buy_d)
                    if ok_s:
                        nr, nsegs = recompute_tier2_yield_0925(stk_map[held_c6], ch, buy_d, fee_bps, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": ch["strategy"], "code6": held_c6, "to": trig[free_cnt]["sid"]})
                        ch["net_ret"], ch["mtm_segs"], ch["exit_date"], ch["exit_hhmm"], ch["was_yielded"] = float(nr), nsegs, buy_d, 925, True
                        sl["hold"], sl["ed"], sl["eh"] = None, buy_d, 924
                        free_cnt += 1
                    else:
                        blk_evs.append({"dt": buy_d, "from": ch["strategy"], "code6": held_c6, "reason": why})
            elif sl["ed"] < buy_d or (sl["ed"] == buy_d and sl["eh"] <= 925):
                sl["hold"] = None
            elif ch["sid"] == "s_fangong":
                held_codes = set(str(ch["code6"]).split("|"))
                pre_pool = [
                    c for c in cands_raw
                    if (not bool(c.get("is_tier2", False))) and c["sid"] not in ({"s_fangong"} | RANGLU_SIDS)
                    and str(c["code6"]) not in held_codes
                    and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in T1_S_SET))
                ]
                if len(pre_pool) > free_cnt:
                    pre_pool.sort(key=lambda r: rank_fn(r, buy_d, None))
                    pc = pre_pool[free_cnt]
                    bh_new = int(pc["buy_hhmm"])
                    is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in T1_S_SET)
                    eh_ex = 925 if is_0925_k else bh_new
                    if buy_d <= "2026-11-11":
                        ok_s, n_ret, n_segs = yse.sim._recompute_jiushi_preempt(ra_full["c_assets_aug"]["px"], ch, buy_d, eh_ex, fee_rt=s5_fee_rt, preempt_extra_bps=preempt_bps, cal_target=cal, require_open_sellable=True)
                    else:
                        ok_s, n_ret, n_segs = yse._recompute_jiushi_tf_preempt(ch, buy_d, eh_ex, P["tf_data_full"], s5_fee_rt, preempt_bps, d2i_cal)
                    if ok_s:
                        ch["net_ret"], ch["mtm_segs"], ch["exit_date"], ch["exit_hhmm"] = float(n_ret), n_segs, buy_d, int(eh_ex)
                        sl["hold"], sl["ed"], sl["eh"] = None, buy_d, (924 if is_0925_k else bh_new - 1)
                        free_cnt += 1
            elif (not bool(ch.get("is_tier2", False))) and ch["sid"] in RANGLU_SIDS:
                rk_cur = base_rank_fn(ch, buy_d, None) if rand_seed is None else (1.0,)
                s4_cands = [
                    c for c in cands_raw
                    if (not bool(c.get("is_tier2", False))) and c["sid"] not in RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6
                    and (rand_seed is not None or base_rank_fn(c, buy_d, None)[:3] < rk_cur[:3])
                    and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET)
                ]
                if len(s4_cands) > free_cnt:
                    s4_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                    dc = d20.get(held_c6)
                    if dc is not None and ydl.is_20cm_sellable_0925(dc, buy_d) and (not yse._should_keep_strong_20cm("keep_zt", ch, dc, buy_d)):
                        n_ret, n_segs = yse._recompute_20cm_yield_0925(dc, ch, buy_d, s5_fee_rt, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": ch["sid"], "code6": held_c6, "to": s4_cands[free_cnt]["sid"]})
                        ch["net_ret"], ch["mtm_segs"], ch["exit_date"], ch["exit_hhmm"] = float(n_ret), n_segs, buy_d, 925
                        sl["hold"], sl["ed"], sl["eh"] = None, buy_d, 924
                        free_cnt += 1

        for sl in slots:
            if sl["hold"] is not None and (sl["ed"] < buy_d or (sl["ed"] == buy_d and sl["eh"] <= 925)):
                sl["hold"] = None

        cands_sorted = sorted(cands_raw, key=lambda r: rank_fn(r, buy_d, None))
        for sl in slots:
            held_now = {str(s["hold"]["code6"]).zfill(6) for s in slots if s["hold"] is not None}
            elig = [
                r for r in cands_sorted
                if str(r["code6"]).zfill(6) not in held_now
                and ((not sl["ed"]) or (buy_d > sl["ed"]) or (buy_d == sl["ed"] and int(r["buy_hhmm"]) > sl["eh"]))
            ]
            if not elig:
                continue
            ch = elig[0]
            cands_sorted = [r for r in cands_sorted if r is not ch]
            if bool(ch.get("is_untrig", False)):
                waits.append({"buy_date": buy_d, "sid": ch["sid"], "code6": ch["code6"]})
                sl["hold"], sl["ed"], sl["eh"] = None, str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            else:
                rec = dict(ch)
                rec["was_yielded"] = False
                rec["slot_id"] = sl["slot_id"]
                nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                taken.append(rec)
                sl["hold"], sl["ed"], sl["eh"] = rec, ed_use, int(rec["exit_hhmm"])

    slot_mult = np.ones((n_slots, T), dtype=np.float64)
    for rec in taken:
        sid_x = int(rec["slot_id"])
        for i_t, m in rec["mtm_segs"]:
            if 0 <= i_t < T:
                slot_mult[sid_x, i_t] *= float(m)
    dr = np.mean(slot_mult - 1.0, axis=0)
    tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
    c300 = np.zeros(T, dtype=np.float64)
    for idx_t in range(T):
        p_dt, c_dt = prev_map.get(cal[idx_t], ""), cal[idx_t]
        if p_dt in hs300_map and c_dt in hs300_map and hs300_map[p_dt] > 0:
            c300[idx_t] = hs300_map[c_dt] / hs300_map[p_dt] - 1.0
    return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf, "yield_events": yield_evs, "blocked_events": blk_evs}


def strip_luck_vs_base(
    assets: dict[str, Any],
    base_df: pd.DataFrame,
    base_tdf: pd.DataFrame,
    var_df: pd.DataFrame,
    var_t2_df: pd.DataFrame | None,
    var_res: dict[str, Any],
    stk_map: dict[str, dict[str, Any]],
    base_rank_fn: Callable,
    cal: list[str],
    prev_map: dict[str, str],
    hs300_map: dict[str, float],
    fee_bps: float = 120.0,
    yield_mode: str = "plan_A",
    n_slots: int = 1,
    zdjk_fn: Callable | None = None,
    apply_u1_zdjk: bool = False,
    mkt_amt_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact stripCasc_120x, stripAddTop1_120x, stripAddTop3_120x vs Arch0_S5_Base, plus portfolio exTop1/exTop3."""
    var_tdf = var_res["tdf"]
    lo, hi = cal[0], cal[-1]
    raw_perf = compute_perf_stats(cal, var_res["dr"], var_res["c300"], lo, hi)
    raw_nav = raw_perf["nav"]

    b_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): float(r.net_ret) for r in base_tdf.itertuples(index=False)} if not base_tdf.empty else {}
    v_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): float(r.net_ret) for r in var_tdf.itertuples(index=False)} if not var_tdf.empty else {}
    b_pool = {
        (str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6))
        for r in base_df[~base_df["is_untrig"].fillna(False)].itertuples(index=False)
    }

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

    pos_adds = [k for k in sorted(ad, key=lambda x: v_keys[x], reverse=True) if v_keys[k] > 0]
    pos_all = [k for k in sorted(v_keys.keys(), key=lambda x: v_keys[x], reverse=True) if v_keys[k] > 0]

    def _rerun_masked(blk_list: list[tuple[str, str, str]]) -> dict[str, Any]:
        if not blk_list:
            return {"nav": raw_nav, "mdd%": raw_perf["mdd%"], "dr": var_res["dr"]}
        r_m = run_unified_forward_mirror(
            assets, var_df, var_t2_df, stk_map, base_rank_fn, cal, prev_map, hs300_map,
            fee_bps=fee_bps, preempt_bps=30.0, yield_mode=yield_mode, n_slots=n_slots,
            zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_u1_zdjk, mkt_amt_map=mkt_amt_map, blocked_keys=set(blk_list),
        )
        p_m = compute_perf_stats(cal, r_m["dr"], r_m["c300"], lo, hi)
        return {"nav": p_m["nav"], "mdd%": p_m["mdd%"], "dr": r_m["dr"]}

    st_casc = _rerun_masked(cascs)
    st_add1 = _rerun_masked(pos_adds[:1])
    st_add3 = _rerun_masked(pos_adds[:3])
    st_port1 = _rerun_masked(pos_all[:1])
    st_port3 = _rerun_masked(pos_all[:3])

    return {
        "drop_n": len(dr), "add_n": len(ad), "swap_n": len(swaps), "unlock_n": len(unlocks), "casc_n": len(cascs),
        "stripCasc_120x": st_casc["nav"], "stripCasc_mdd%": st_casc["mdd%"], "stripCasc_dr": st_casc["dr"],
        "stripAddTop1_120x": st_add1["nav"], "stripAddTop3_120x": st_add3["nav"],
        "port_exTop1_120x": st_port1["nav"], "port_exTop3_120x": st_port3["nav"],
        "stripAddTop1_dr": st_add1["dr"], "stripAddTop3_dr": st_add3["dr"],
        "port_exTop1_dr": st_port1["dr"], "port_exTop3_dr": st_port3["dr"],
    }


def eval_subaccount_dr(
    legs: dict[str, tuple[pd.DataFrame, int]],
    weights: list[tuple[str, float]],
    cal: list[str],
    fee_bps: float,
    rand_seed: int | None = None,
) -> np.ndarray:
    """Compute unmasked multi-leg subaccount daily return vector on exact calendar `cal`."""
    from _audit_core import sim_portfolio_mtm
    lo, hi = cal[0], cal[-1]
    d2i = {d: i for i, d in enumerate(cal)}
    dr_tot = np.zeros(len(cal), dtype=np.float64)
    f = float(fee_bps) / 10000.0
    for k, wt in weights:
        df_src, ns = legs[k]
        sub = df_src[(df_src["buy_date"] >= lo) & (df_src["buy_date"] <= hi)].copy()
        if "score" not in sub.columns:
            sub["score"] = 0.0
        if "buy_hhmm" not in sub.columns:
            sub["buy_hhmm"] = 925
        if "exit_hhmm" not in sub.columns:
            sub["exit_hhmm"] = 1500
        pk = sim_portfolio_mtm(sub, cal, ns, fee_bps, pick_fifo=True, rand_seed=rand_seed).get("picked", pd.DataFrame())
        ldr = np.zeros(len(cal), dtype=np.float64)
        w = 1.0 / float(ns)
        for row in pk.itertuples(index=False):
            r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f) - 1.0
            segs = json.loads(row.mtm_pairs_json) if isinstance(row.mtm_pairs_json, str) else row.mtm_pairs_json
            pr = float(np.prod([float(m) for _, m in segs]))
            sc = (1.0 + r_adj) / max(pr, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    ldr[i_d] += w * (float(m) * (sc if idx_s == len(segs) - 1 else 1.0) - 1.0)
        dr_tot += float(wt) * ldr
    return dr_tot
