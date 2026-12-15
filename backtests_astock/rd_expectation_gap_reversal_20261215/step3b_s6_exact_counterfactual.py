#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_s6_exact_counterfactual.py — Standalone S6_A2 counterfactual test for 09:25 cut & entry veto."""
from __future__ import annotations

import gc
import json
import os
import pickle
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
SIM = Path("/Users/huaichuaibeimeng/claude-projects") / "sim-portfolio"
T4 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
W4D = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
W5 = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w5_redteam_final"
for _p in (CUR, T4, W3, W4D, W5, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common_lib import CACHE_DIR, OUT_DIR  # noqa: E402
from _t2_yield_data import is_sellable_0925_universal, load_universal_stk_map, recompute_tier2_yield_0925, rescale_native_mtm  # noqa: E402
from _w5a_helpers import load_s5_variant_pools  # noqa: E402
from s5_tier2_uncond_yield_engine import make_tier2_aware_rank_fn, prepare_tier2_candidates  # noqa: E402
from _w4d_eval_engine import compute_perf_stats  # noqa: E402
import s44_rules_engine as eng  # noqa: E402

T1_S_SET = {"3to4_S(>=102)", "high_S(>=96)"}
RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
S45_PRIO = {
    "s_5ban": 0.1, "s_duli_20cm": 0.2,
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}
S45_SUB = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}


def make_s6_rank_fn() -> Callable[[dict[str, Any], str, Any], tuple]:
    def _fn(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        p_val = float(S45_PRIO[sid])
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        grp = 0.0 if p_val < 10.0 else p_val
        if sid in RANGLU_SIDS:
            return (is_w, grp, 0, float(S45_SUB[sid]), -sc, bh, tie_last)
        if sid in ("s_4to5", "s_fangong"):
            return (is_w, grp, 0, p_val, -sc, bh, tie_last)
        phase = 0 if (bh == 925 or tier in T1_S_SET) else 1
        return (is_w, grp, phase, p_val, -sc, bh, tie_last)
    return _fn


def make_zdjk_cached() -> Callable[[str, str, str], bool]:
    cache: dict[tuple[str, str], set[str]] = {}
    def _fn(sd: str, bd: str, c6: str) -> bool:
        k = (sd, bd)
        if k not in cache:
            cache[k] = set(eng.load_zdjk_pit(sd, bd).keys())
        return str(c6).zfill(6) in cache[k]
    return _fn


def run_s6_mirror(
    df_s5: pd.DataFrame, df_t2: pd.DataFrame | None, stk_map: dict[str, dict[str, Any]],
    base_rank_fn: Callable, cal: list[str], prev_map: dict[str, str], hs300_map: dict[str, float],
    fee_bps: float, preempt_bps: float = 30.0, zdjk_fn: Callable | None = None,
    apply_u1_zdjk: bool = False, blocked_keys: set[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    lo_dt, hi_dt = cal[0], cal[-1]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    rank_fn = make_tier2_aware_rank_fn(base_rank_fn)
    s5_fee_rt = float(fee_bps) / 10000.0

    s5_sub = df_s5[(df_s5["buy_date"] >= lo_dt) & (df_s5["buy_date"] <= hi_dt)].copy()
    s5_sub["is_tier2"] = False
    if df_t2 is not None and not df_t2.empty:
        t2_sub = df_t2[(df_t2["buy_date"] >= lo_dt) & (df_t2["buy_date"] <= hi_dt)].copy()
        t2_sub["is_tier2"] = True
        comb = pd.concat([s5_sub, t2_sub], ignore_index=True)
    else:
        comb = s5_sub

    if blocked_keys:
        ks = pd.Series(list(zip(comb["buy_date"].astype(str).str[:10], comb["sid"].astype(str), comb["code6"].astype(str).str.zfill(6))), index=comb.index)
        comb = comb[~ks.isin(blocked_keys)].copy()

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in comb.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, yield_evs = [], []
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
            cands_raw.append(r)

        if cur_hold is not None and cur_ed < buy_d:
            cur_hold = None

        if cur_hold is not None and buy_d > cur_hold["buy_date"]:
            held_c6 = str(cur_hold["code6"]).zfill(6)
            if bool(cur_hold.get("is_tier2", False)):
                s5_c = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6]
                if s5_c:
                    s5_c.sort(key=lambda r: rank_fn(r, buy_d, None))
                    ok_s, _ = is_sellable_0925_universal(stk_map.get(held_c6), buy_d)
                    if ok_s:
                        nr, nsegs = recompute_tier2_yield_0925(stk_map[held_c6], cur_hold, buy_d, fee_bps, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "to": s5_c[0]["sid"]})
                        cur_hold["net_ret"], cur_hold["mtm_segs"], cur_hold["exit_date"], cur_hold["exit_hhmm"], cur_hold["was_yielded"] = float(nr), nsegs, buy_d, 925, True
                        cur_hold, cur_ed, cur_eh = None, buy_d, 924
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
                    legs = json.loads(cur_hold["legs_json"]) if isinstance(cur_hold.get("legs_json"), str) else []
                    if legs and all(is_sellable_0925_universal(stk_map.get(str(lg["code6"]).zfill(6)), buy_d)[0] for lg in legs):
                        bd_fg = str(cur_hold["buy_date"])[:10]
                        leg_rets, leg_segs_list = [], []
                        for lg in legs:
                            lc = str(lg["code6"]).zfill(6)
                            stk_l = stk_map[lc]
                            b0_l, ex_l = stk_l["d2i"][bd_fg], stk_l["d2i"][buy_d]
                            p_in = float(stk_l["ao"][b0_l])
                            p_out = float(stk_l["ao"][ex_l]) if is_0925_k else float(stk_l["ac"][ex_l])
                            tot_f = (float(fee_bps) + float(preempt_bps)) / 10000.0
                            leg_rets.append((p_out / p_in) * (1.0 - tot_f) - 1.0)
                            # build daily equity curve for this leg
                            prev_a = p_in
                            l_seg = []
                            for tk in range(b0_l, ex_l + 1):
                                ti = d2i_cal.get(stk_l["dates"][tk])
                                if tk < ex_l:
                                    ac_t = float(stk_l["ac"][tk])
                                    m_l = ac_t / prev_a
                                    prev_a = ac_t
                                else:
                                    m_l = (p_out * (1.0 - tot_f)) / prev_a
                                if ti is not None:
                                    l_seg.append((ti, m_l))
                            leg_segs_list.append(l_seg)
                        # combine equal-weight basket daily returns
                        n_lg = len(leg_segs_list)
                        ti_list = [ti for ti, _ in leg_segs_list[0]]
                        cum_prev = 1.0
                        fg_segs = []
                        cum_legs = [1.0] * n_lg
                        for idx_ti, ti in enumerate(ti_list):
                            for li in range(n_lg):
                                cum_legs[li] *= leg_segs_list[li][idx_ti][1]
                            cum_now = float(np.mean(cum_legs))
                            fg_segs.append((ti, cum_now / cum_prev))
                            cum_prev = cum_now
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(np.mean(leg_rets)), fg_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, int(eh_ex)
                        cur_hold, cur_ed, cur_eh = None, buy_d, (924 if is_0925_k else bh_new - 1)
            elif (not bool(cur_hold.get("is_tier2", False))) and cur_hold["sid"] in RANGLU_SIDS:
                rk_cur = base_rank_fn(cur_hold, buy_d, None)
                s4_c = [
                    c for c in cands_raw
                    if (not bool(c.get("is_tier2", False))) and c["sid"] not in RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6
                    and base_rank_fn(c, buy_d, None)[:3] < rk_cur[:3]
                    and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET)
                ]
                if s4_c:
                    stk_h = stk_map.get(held_c6)
                    ok_s, _ = is_sellable_0925_universal(stk_h, buy_d)
                    if ok_s and stk_h is not None and buy_d in stk_h["d2i"]:
                        k_h = stk_h["d2i"][buy_d]
                        keep_zt = (k_h > 0 and bool(stk_h["is_zt"][k_h - 1]))
                        if not keep_zt:
                            nr, nsegs = recompute_tier2_yield_0925(stk_h, cur_hold, buy_d, fee_bps, preempt_bps, d2i_cal)
                            s4_c.sort(key=lambda r: rank_fn(r, buy_d, None))
                            yield_evs.append({"dt": buy_d, "from": cur_hold["sid"], "code6": held_c6, "to": s4_c[0]["sid"]})
                            cur_hold["net_ret"], cur_hold["mtm_segs"], cur_hold["exit_date"], cur_hold["exit_hhmm"] = float(nr), nsegs, buy_d, 925
                            cur_hold, cur_ed, cur_eh = None, buy_d, 924

        if cur_hold is not None and (cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925)):
            cur_hold = None

        elig = [r for r in cands_raw if (not cur_ed) or (buy_d > cur_ed) or (buy_d == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        if elig:
            elig.sort(key=lambda r: rank_fn(r, buy_d, None))
            ch = elig[0]
            if bool(ch.get("is_untrig", False)):
                cur_hold, cur_ed, cur_eh = None, str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            else:
                rec = dict(ch)
                rec["was_yielded"] = False
                nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                taken.append(rec)
                cur_hold, cur_ed, cur_eh = rec, str(rec["exit_date"])[:10], int(rec["exit_hhmm"])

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
    return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf, "yield_events": yield_evs}


def build_t1_zt_lookup() -> dict[tuple[str, str], dict[str, Any]]:
    d1 = pd.read_parquet(CACHE_DIR / "dir1_10cm.parquet", columns=[
        "t1_date", "code6", "t1_is_yizi", "t1_open_ret", "t1_turn_pct",
        "t1_first_seal_hhmm", "t1_seal_ratio", "t1_reopen_cnt", "t1_streak",
    ])
    d20 = pd.read_parquet(CACHE_DIR / "dir1_20cm.parquet", columns=[
        "t1_date", "code6", "t1_is_yizi", "t1_open_ret", "t1_turn_pct",
        "t1_first_seal_hhmm", "t1_seal_ratio", "t1_reopen_cnt", "t1_streak",
    ])
    both = pd.concat([d1, d20], ignore_index=True).drop_duplicates(["t1_date", "code6"])
    lu: dict[tuple[str, str], dict[str, Any]] = {}
    for r in both.itertuples(index=False):
        c_yz = bool(r.t1_is_yizi)
        c_op = float(r.t1_open_ret or 0.0) >= 0.095
        c_t3 = float(r.t1_turn_pct if pd.notna(r.t1_turn_pct) else 99.0) <= 3.0
        t1_tight = c_yz or (c_op and c_t3)
        hh = int(r.t1_first_seal_hhmm)
        sr = float(r.t1_seal_ratio) if pd.notna(r.t1_seal_ratio) else 0.0
        re_c = int(r.t1_reopen_cnt)
        t2_early = (not t1_tight) and (0 < hh <= 1000) and (sr >= 0.20) and (re_c == 0)
        lu[(str(r.t1_date)[:10], str(r.code6).zfill(6))] = {
            "t1_tight": t1_tight, "t2_early": t2_early, "t1_stk": int(r.t1_streak),
        }
    return lu


def apply_hold_zt_cut(
    df: pd.DataFrame, stk_map: dict[str, dict[str, Any]], zt_lu: dict[tuple[str, str], dict[str, Any]],
    scope: str, thr: float, cal_set: set[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    recs, mods = [], []
    for r in df.to_dict("records"):
        if str(r.get("sid", "")) == "s_fangong" or bool(r.get("is_untrig", False)):
            recs.append(r)
            continue
        c6 = str(r["code6"]).zfill(6)
        bd, ed_nat, eh_nat = str(r["buy_date"])[:10], str(r["exit_date"])[:10], int(r["exit_hhmm"])
        segs = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else list(r["mtm_pairs_json"])
        stk = stk_map.get(c6)
        if not stk or bd not in stk["d2i"] or ed_nat not in stk["d2i"] or not segs:
            recs.append(r)
            continue
        b0, e_nat = stk["d2i"][bd], stk["d2i"][ed_nat]
        if e_nat <= b0:
            recs.append(r)
            continue
        buy_adj = float(stk["ao"][b0]) if int(r["buy_hhmm"]) <= 925 else float(stk["ac"][b0]) / float(segs[0][1])
        mod_row = None
        for k in range(b0 + 1, e_nat + 1):
            if k == e_nat and eh_nat <= 925:
                break
            if not bool(stk["is_zt"][k - 1]):
                continue
            dt_prev = stk["dates"][k - 1]
            info = zt_lu.get((dt_prev, c6), {"t1_tight": bool(stk["is_yizi"][k - 1]), "t2_early": False, "t1_stk": 1})
            if scope == "T1_TIGHT" and not info["t1_tight"]:
                continue
            if scope == "T1_OR_T2" and not (info["t1_tight"] or info["t2_early"]):
                continue
            ac_prev = float(stk["ac"][k - 1])
            ao_k = float(stk["ao"][k])
            op_r = (ao_k / ac_prev - 1.0) if ac_prev > 0 else 0.0
            ok_s, _ = is_sellable_0925_universal(stk, stk["dates"][k])
            if op_r < thr and ok_s:
                nr = (ao_k / buy_adj) * 0.992 - 1.0
                pairs, prev_adj = [], buy_adj
                for tk in range(b0, k + 1):
                    ds_s = stk["dates"][tk]
                    if tk < k:
                        ac_t = float(stk["ac"][tk]) if float(stk["ac"][tk]) > 0 else prev_adj
                        m = ac_t / prev_adj
                        prev_adj = ac_t
                    else:
                        m = (ao_k * 0.992) / prev_adj
                    if ds_s in cal_set:
                        pairs.append([ds_s, float(m)])
                mods.append({
                    "sid": r["sid"], "strategy": r.get("strategy", ""), "code6": c6, "name": r.get("name", ""),
                    "buy_date": bd, "cut_date": stk["dates"][k], "open_ret%": round(op_r * 100, 2),
                    "old_ed": ed_nat, "old_ret80%": round(float(r["net_ret"]) * 100, 2),
                    "new_ret80%": round(nr * 100, 2), "delta_pp": round((nr - float(r["net_ret"])) * 100, 2),
                    "is_t1_tight": info["t1_tight"], "is_t2_early": info["t2_early"],
                })
                mod_row = {**r, "exit_date": stk["dates"][k], "exit_hhmm": 925, "net_ret": float(nr), "gross_ret": float(ao_k / buy_adj - 1.0), "mtm_pairs_json": json.dumps(pairs)}
                break
        recs.append(mod_row if mod_row is not None else r)
    return pd.DataFrame(recs), mods


def apply_entry_veto_t1_weak(
    df: pd.DataFrame, stk_map: dict[str, dict[str, Any]], zt_lu: dict[tuple[str, str], dict[str, Any]],
    scope: str, thr: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    keep_rows, dropped = [], []
    for r in df.to_dict("records"):
        if str(r.get("sid", "")) == "s_fangong" or bool(r.get("is_untrig", False)):
            keep_rows.append(r)
            continue
        c6, bd = str(r["code6"]).zfill(6), str(r["buy_date"])[:10]
        stk = stk_map.get(c6)
        drop_flag = False
        if stk and bd in stk["d2i"]:
            b0 = stk["d2i"][bd]
            if b0 >= 1 and bool(stk["is_zt"][b0 - 1]):
                dt_prev = stk["dates"][b0 - 1]
                info = zt_lu.get((dt_prev, c6), {"t1_tight": bool(stk["is_yizi"][b0 - 1]), "t2_early": False})
                hit_sc = info["t1_tight"] if scope == "T1_TIGHT" else (info["t1_tight"] or info["t2_early"])
                ac_prev = float(stk["ac"][b0 - 1])
                op_r = (float(stk["ao"][b0]) / ac_prev - 1.0) if ac_prev > 0 else 0.0
                if hit_sc and op_r < thr:
                    drop_flag = True
                    dropped.append({
                        "sid": r["sid"], "strategy": r.get("strategy", ""), "code6": c6, "name": r.get("name", ""),
                        "buy_date": bd, "cut_date": bd, "open_ret%": round(op_r * 100, 2),
                        "old_ed": str(r["exit_date"])[:10], "old_ret80%": round(float(r["net_ret"]) * 100, 2),
                        "new_ret80%": 0.0, "delta_pp": round(-float(r["net_ret"]) * 100, 2),
                        "is_t1_tight": info["t1_tight"], "is_t2_early": info["t2_early"],
                    })
        if not drop_flag:
            keep_rows.append(r)
    return pd.DataFrame(keep_rows), dropped


def strip_casc_nav(
    base_df: pd.DataFrame, base_tdf: pd.DataFrame, var_df: pd.DataFrame, var_t2: pd.DataFrame | None,
    var_res: dict[str, Any], stk_map: dict, rk_fn: Callable, cal: list[str], prev_all: dict,
    hs300_map: dict, fee_bps: float, zdjk_fn: Callable | None, apply_u1: bool,
) -> tuple[float, int]:
    b_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in base_tdf.itertuples(index=False)}
    v_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in var_res["tdf"].itertuples(index=False)}
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in base_df[~base_df["is_untrig"].fillna(False)].itertuples(index=False)}
    dr_dts = {k[0] for k in (b_keys - v_keys)}
    cascs = {k for k in (v_keys - b_keys) if (k[0] not in dr_dts) and (k in b_pool)}
    if not cascs:
        return compute_perf_stats(cal, var_res["dr"], var_res["c300"], cal[0], cal[-1])["nav"], 0
    rm = run_s6_mirror(var_df, var_t2, stk_map, rk_fn, cal, prev_all, hs300_map, fee_bps, 30.0, zdjk_fn, apply_u1, cascs)
    return compute_perf_stats(cal, rm["dr"], rm["c300"], cal[0], cal[-1])["nav"], len(cascs)


def main() -> None:
    t0 = time.time()
    p13 = pickle.load(open(W3 / "s5_p13_baseline_cache.pkl", "rb"))
    cal_h, cal_l, prev_all, mkt_amt_t, hs300_map = p13["cal_h"], p13["cal_l"], p13["prev_all"], p13["mkt_amt_t"], p13["hs300_map"]
    hi_l = str(cal_l[-1])

    s5_pools = load_s5_variant_pools()
    v2_base, v3_base = s5_pools["v2_plus_a"], s5_pools["v3_plus_a"]
    abn_raw = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_base = prepare_tier2_candidates(abn_raw, "Abn_V3", prev_all, mkt_amt_t, p13["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)

    need_codes = set(v2_base["code6"].astype(str).str.zfill(6)) | set(v3_base["code6"].astype(str).str.zfill(6)) | set(t2_base["code6"].astype(str).str.zfill(6))
    for df_x in (v2_base, v3_base):
        for lj in df_x.loc[df_x["sid"] == "s_fangong", "legs_json"]:
            if isinstance(lj, str) and lj:
                for lg in json.loads(lj):
                    need_codes.add(str(lg["code6"]).zfill(6))
    need_codes = {c for c in need_codes if c.isdigit()}
    stk_map = load_universal_stk_map(need_codes)
    cal_set = set(cal_h) | set(cal_l) | set(stk_map.get("000001", {}).get("dates", []))
    zt_lu = build_t1_zt_lookup()
    rk_fn = make_s6_rank_fn()
    zdjk_fn = make_zdjk_cached()

    def _run_pair(v2_x, v3_x, t2_x, fee_bps: float):
        r2 = run_s6_mirror(v2_x, t2_x, stk_map, rk_fn, cal_h, prev_all, hs300_map, fee_bps, 30.0, None, False)
        r3 = run_s6_mirror(v3_x, t2_x, stk_map, rk_fn, cal_l, prev_all, hs300_map, fee_bps, 30.0, zdjk_fn, True)
        return r2, r3

    b_r2_80, b_r3_80 = _run_pair(v2_base, v3_base, t2_base, 80.0)
    b_r2_120, b_r3_120 = _run_pair(v2_base, v3_base, t2_base, 120.0)
    m2_chk = compute_perf_stats(cal_h, b_r2_120["dr"], b_r2_120["c300"], "2021-11-16", "2024-12-31")["nav"]
    m3_chk = compute_perf_stats(cal_l, b_r3_120["dr"], b_r3_120["c300"], "2025-02-13", hi_l)["nav"]
    print(f"Parity S6_A2: M2_120={m2_chk} (ref=22766.68) | M3_120={m3_chk} (ref=92804.89)")

    variants = [
        ("A2_BASE", "BASE", "BASE", 0.0),
        ("HOLD_T1_CUT_0", "HOLD", "T1_TIGHT", 0.0),
        ("HOLD_T1_CUT_1", "HOLD", "T1_TIGHT", 0.01),
        ("HOLD_T1_CUT_2", "HOLD", "T1_TIGHT", 0.02),
        ("HOLD_T1_CUT_3", "HOLD", "T1_TIGHT", 0.03),
        ("HOLD_T12_CUT_0", "HOLD", "T1_OR_T2", 0.0),
        ("HOLD_T12_CUT_1", "HOLD", "T1_OR_T2", 0.01),
        ("HOLD_T12_CUT_2", "HOLD", "T1_OR_T2", 0.02),
        ("HOLD_T12_CUT_3", "HOLD", "T1_OR_T2", 0.03),
        ("HOLD_ANYZT_CUT_0", "HOLD", "ANY_ZT", 0.0),
        ("HOLD_ANYZT_CUT_1", "HOLD", "ANY_ZT", 0.01),
        ("HOLD_ANYZT_CUT_2", "HOLD", "ANY_ZT", 0.02),
        ("HOLD_ANYZT_CUT_3", "HOLD", "ANY_ZT", 0.03),
        ("VETO_T1_LT2", "VETO", "T1_TIGHT", 0.02),
        ("VETO_T1_LT3", "VETO", "T1_TIGHT", 0.03),
        ("VETO_T12_LT2", "VETO", "T1_OR_T2", 0.02),
    ]

    summary_rows, mod_logs = [], []
    base_exec2 = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in b_r2_80["tdf"].itertuples(index=False)}
    base_exec3 = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in b_r3_80["tdf"].itertuples(index=False)}

    for tag, kind, scope, thr in variants:
        if kind == "BASE":
            v2_x, v3_x, t2_x = v2_base, v3_base, t2_base
            m2_mods, m3_mods, mt2_mods = [], [], []
        elif kind == "HOLD":
            v2_x, m2_mods = apply_hold_zt_cut(v2_base, stk_map, zt_lu, scope, thr, cal_set)
            v3_x, m3_mods = apply_hold_zt_cut(v3_base, stk_map, zt_lu, scope, thr, cal_set)
            t2_x, mt2_mods = apply_hold_zt_cut(t2_base, stk_map, zt_lu, scope, thr, cal_set)
        else:
            v2_x, m2_mods = apply_entry_veto_t1_weak(v2_base, stk_map, zt_lu, scope, thr)
            v3_x, m3_mods = apply_entry_veto_t1_weak(v3_base, stk_map, zt_lu, scope, thr)
            t2_x, mt2_mods = apply_entry_veto_t1_weak(t2_base, stk_map, zt_lu, scope, thr)

        r2_80, r3_80 = _run_pair(v2_x, v3_x, t2_x, 80.0)
        r2_120, r3_120 = _run_pair(v2_x, v3_x, t2_x, 120.0)
        st_m2, casc_m2 = strip_casc_nav(v2_base, b_r2_120["tdf"], v2_x, t2_x, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, None, False)
        st_m3, casc_m3 = strip_casc_nav(v3_base, b_r3_120["tdf"], v3_x, t2_x, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, zdjk_fn, True)

        ex_mods_2 = [m for m in (m2_mods + mt2_mods) if (m["buy_date"], m["sid"], m["code6"]) in base_exec2]
        ex_mods_3 = [m for m in (m3_mods + mt2_mods) if (m["buy_date"], m["sid"], m["code6"]) in base_exec3]
        for m in ex_mods_2:
            mod_logs.append({**m, "tag": tag, "ep": "M2"})
        for m in ex_mods_3:
            mod_logs.append({**m, "tag": tag, "ep": "M3"})

        p_m2_80 = compute_perf_stats(cal_h, r2_80["dr"], r2_80["c300"], "2021-11-16", "2024-12-31")
        p_m2_120 = compute_perf_stats(cal_h, r2_120["dr"], r2_120["c300"], "2021-11-16", "2024-12-31")
        p_p2_80 = compute_perf_stats(cal_l, r3_80["dr"], r3_80["c300"], "2025-02-13", "2025-12-31")
        p_p3_80 = compute_perf_stats(cal_l, r3_80["dr"], r3_80["c300"], "2026-01-01", hi_l)
        p_p4_80 = compute_perf_stats(cal_l, r3_80["dr"], r3_80["c300"], "2026-07-01", hi_l)
        p_m3_80 = compute_perf_stats(cal_l, r3_80["dr"], r3_80["c300"], "2025-02-13", hi_l)
        p_m3_120 = compute_perf_stats(cal_l, r3_120["dr"], r3_120["c300"], "2025-02-13", hi_l)
        summary_rows.append({
            "tag": tag, "pool_mod_2": len(m2_mods), "pool_mod_3": len(m3_mods),
            "exec_mod_M2": len(ex_mods_2), "exec_mod_M3": len(ex_mods_3),
            "M2_80x": p_m2_80["nav"], "M2_120x": p_m2_120["nav"], "M2_stC120": st_m2, "M2_casc": casc_m2,
            "P2_80x": p_p2_80["nav"], "P3_26_80x": p_p3_80["nav"], "P4_26H2_80x": p_p4_80["nav"],
            "M3_80x": p_m3_80["nav"], "M3_120x": p_m3_120["nav"], "M3_mdd80%": p_m3_80["mdd%"],
            "M3_ex300_80x": p_m3_80["ex300_x"], "M3_stC120": st_m3, "M3_casc": casc_m3,
        })

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUT_DIR / "s6_counterfactual_summary.csv", index=False)
    mdf = pd.DataFrame(mod_logs)
    mdf.to_csv(OUT_DIR / "s6_counterfactual_mod_trades.csv", index=False)
    print(f"\n[STEP3B DONE in {time.time()-t0:.1f}s]")
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
