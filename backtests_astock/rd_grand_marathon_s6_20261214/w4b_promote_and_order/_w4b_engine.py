#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4b_engine.py — Generalized Wave 4B forward mirror supporting Tier-1 promotion, Tier-2 order, conditional 09:25 yield, and stripCasc."""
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

T4 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic")
W3_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration")
S5_RP = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio")
for _p in (T4, W3_DIR, S5_RP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _rp_common as rpc  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402
from _t2_yield_data import is_sellable_0925_universal, recompute_tier2_yield_0925, rescale_native_mtm  # noqa: E402

T1_S_SET = {"3to4_S(>=102)", "high_S(>=96)"}
RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}


def make_w4b_rank_fn(
    pm: dict[str, float] | None = None,
    sp: dict[str, float] | None = None,
    tier2_before_20cm: bool = False,
    tier2_p_val: float = 12.5,
) -> Callable[[dict[str, Any], str, Any], tuple]:
    """Uniform 9-tuple rank key supporting Tier-1 promotion, S5 priority overrides, and Tier-2 ordering."""
    pm_use = pm or rpc.S45_PRIO_DEFAULT
    sp_use = sp or rpc.S45_SUB_DEFAULT

    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sc = float(r.get("score", 0.0) or 0.0)
        bh = int(r.get("buy_hhmm", 925))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        sub_p = float(r.get("t2_sub_prio", 0.0) or 0.0)
        if bool(r.get("is_tier2", False)):
            if tier2_before_20cm:
                return (0, 0, float(tier2_p_val), 0, float(tier2_p_val), sub_p, -sc, bh, tie_last)
            return (10, 0, 14.0, 0, 14.0, sub_p, -sc, bh, tie_last)
        if bool(r.get("is_inj", False)):
            pv = float(r.get("promo_prio", 14.0))
            grp = 0.0 if pv < 10.0 else pv
            ph = 0 if bh <= 925 else 1
            return (0, is_w, grp, ph, pv, sub_p, -sc, bh, tie_last)
        sid = str(r["sid"])
        pv = float(pm_use[sid])
        grp = 0.0 if pv < 10.0 else pv
        tier = str(r.get("tier", sid))
        if sid in RANGLU_SIDS:
            ph = 0
            sub_v = float(sp_use.get(sid, 0.0)) if pv >= 10.0 else 0.0
            base_mid = pv if pv < 10.0 else 0.0
        elif sid in ("s_4to5", "s_fangong"):
            ph = 0
            sub_v = 0.0
            base_mid = pv
        else:
            ph = 0 if (bh == 925 or tier in T1_S_SET) else 1
            sub_v = 0.0
            base_mid = pv
        return (0, is_w, grp, ph, base_mid, sub_v, -sc, bh, tie_last)

    return _rk


def _check_t2_yield_rule(stk: dict[str, Any], cur_hold: dict[str, Any], buy_d: str) -> bool:
    """Strictly causal 09:25 conditional yield filter using <=T0 close and T+1 09:25 open."""
    rule = str(cur_hold.get("t2_yield_rule", "uncond"))
    if rule == "uncond":
        return True
    thr = float(cur_hold.get("t2_yield_thr", 0.0))
    b0 = stk["d2i"][str(cur_hold["buy_date"])[:10]]
    k_ex = stk["d2i"][buy_d]
    pc = float(stk["pre_close"][k_ex])
    op = float(stk["open"][k_ex])
    open_gap = (op / pc - 1.0) if pc > 0 else 0.0
    d0_zt = bool(stk["is_zt"][b0])
    d0_ty = bool(stk["close"][b0] > stk["open"][b0] and stk["close"][b0] > stk["pre_close"][b0])
    if rule == "only_high_open":
        return open_gap >= thr
    if rule == "only_weak_open":
        return open_gap < thr
    if rule == "keep_zt":
        return not d0_zt
    if rule == "keep_zt_ty1":
        return (not d0_zt) and (not d0_ty)
    if rule == "keep_zt_or_strong_open":
        return (not d0_zt) and (open_gap < thr)
    return True


def run_w4b_forward_mirror(
    assets: dict[str, Any],
    df_s5: pd.DataFrame,
    df_inj: pd.DataFrame | None,
    stk_map: dict[str, dict[str, Any]],
    rank_fn: Callable[[dict[str, Any], str, Any], tuple],
    cal: list[str],
    prev_map: dict[str, str],
    hs300_map: dict[str, float],
    fee_bps: float = 120.0,
    preempt_bps: float = 30.0,
    yield_mode: str = "plan_A",
    zdjk_fn: Callable[[str, str, str], bool] | None = None,
    apply_u1_zdjk: bool = False,
    mkt_amt_map: dict[str, float] | None = None,
    ice_3d_map: dict[str, int] | None = None,
    apply_u6_5ban_amt: bool = False,
) -> dict[str, Any]:
    """Day-by-day forward mirror for Wave 4B (Tier-1 promotion + Tier-2 ordering + conditional 09:25 yield)."""
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    lo_dt, hi_dt, T = cal[0], cal[-1], len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    s5_fee_rt = float(fee_bps) / 10000.0

    s5_sub = df_s5[(df_s5["buy_date"] >= lo_dt) & (df_s5["buy_date"] <= hi_dt)].copy()
    s5_sub["is_tier2"] = False
    s5_sub["is_inj"] = False
    if df_inj is not None and not df_inj.empty:
        inj_sub = df_inj[(df_inj["buy_date"] >= lo_dt) & (df_inj["buy_date"] <= hi_dt)].copy()
        comb = pd.concat([s5_sub, inj_sub], ignore_index=True)
    else:
        comb = s5_sub

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in comb.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, waits, yield_evs, blk_evs = [], [], [], []
    pit = {"sig_lt_buy": 0, "zdjk_vetoed": 0, "t2_yield_ok": 0, "t2_yield_blk": 0, "t2_yield_untrig": 0, "t2_cond_kept": 0}
    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0

    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        cands_raw: list[dict[str, Any]] = []
        for r in by_dt.get(buy_d, []):
            bh = int(r["buy_hhmm"])
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            if bh < 1450:
                assert sd and sd < buy_d and (not prev_td or sd <= prev_td), f"PIT LEAK: {r.get('sid')} {r.get('code6')} {sd} vs {buy_d}"
                pit["sig_lt_buy"] += 1
                zd_sig = sd
            else:
                assert sd <= buy_d, f"PIT LEAK tail: {sd} vs {buy_d}"
                zd_sig = prev_td if prev_td else sd
            if apply_u1_zdjk and zdjk_fn is not None and zdjk_fn(zd_sig, buy_d, str(r["code6"])):
                pit["zdjk_vetoed"] += 1
                continue
            if apply_u6_5ban_amt and str(r["sid"]) == "s_5ban" and mkt_amt_map is not None:
                if float(mkt_amt_map.get(sd, 0.0)) >= 2.2:
                    continue
            cands_raw.append(r)

        if cur_hold is not None and cur_ed < buy_d:
            cur_hold = None

        # Tier-2 09:25 Yield (unconditional or causal conditional)
        if cur_hold is not None and bool(cur_hold.get("is_tier2", False)) and buy_d > cur_hold["buy_date"] and yield_mode != "no_yield":
            held_c6 = str(cur_hold["code6"]).zfill(6)
            rk_cur = rank_fn(cur_hold, buy_d, None)
            scope = str(cur_hold.get("t2_yield_scope", "all_t1"))
            s5_cands = [
                c for c in cands_raw
                if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6
                and (scope != "higher_only" or rank_fn(c, buy_d, None) < rk_cur)
            ]
            trig_cands = s5_cands if yield_mode == "plan_A" else [
                c for c in s5_cands if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET
            ]
            if trig_cands:
                trig_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = trig_cands[0]
                ok_s, why = is_sellable_0925_universal(stk_map.get(held_c6), buy_d)
                if ok_s:
                    if _check_t2_yield_rule(stk_map[held_c6], cur_hold, buy_d):
                        n_ret, n_segs = recompute_tier2_yield_0925(stk_map[held_c6], cur_hold, buy_d, fee_bps, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "to": pc["sid"], "to_untrig": bool(pc.get("is_untrig", False))})
                        pit["t2_yield_ok"] += 1
                        if bool(pc.get("is_untrig", False)):
                            pit["t2_yield_untrig"] += 1
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, 925
                        cur_hold["was_yielded"] = True
                        cur_hold = None
                        cur_ed, cur_eh = buy_d, 924
                    else:
                        pit["t2_cond_kept"] += 1
                else:
                    pit["t2_yield_blk"] += 1
                    blk_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "to": pc["sid"], "reason": why})

        if cur_hold is not None and (cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925)):
            cur_hold = None

        # Canonical S5.0 s_fangong preemption (only to strictly higher-ranked non-Tier2 non-ranglu cands)
        if cur_hold is not None and cur_hold["sid"] == "s_fangong" and buy_d > cur_hold["buy_date"]:
            held_codes = set(str(cur_hold["code6"]).split("|"))
            rk_fg = rank_fn(cur_hold, buy_d, None)
            pre_pool = [
                c for c in cands_raw
                if (not bool(c.get("is_tier2", False))) and c["sid"] not in ({"s_fangong"} | RANGLU_SIDS)
                and str(c["code6"]) not in held_codes and rank_fn(c, buy_d, None) < rk_fg
                and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in T1_S_SET))
            ]
            if pre_pool:
                pre_pool.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = pre_pool[0]
                bh_new = int(pc["buy_hhmm"])
                is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in T1_S_SET)
                eh_ex = 925 if is_0925_k else bh_new
                if buy_d <= "2026-11-11":
                    ok_s, n_ret, n_segs = yse.sim._recompute_jiushi_preempt(
                        ra_full["c_assets_aug"]["px"], cur_hold, buy_d, eh_ex,
                        fee_rt=s5_fee_rt, preempt_extra_bps=preempt_bps, cal_target=cal, require_open_sellable=True,
                    )
                else:
                    ok_s, n_ret, n_segs = yse._recompute_jiushi_tf_preempt(
                        cur_hold, buy_d, eh_ex, P["tf_data_full"], s5_fee_rt, preempt_bps, d2i_cal,
                    )
                if ok_s:
                    cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                    cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, int(eh_ex)
                    cur_hold = None
                    cur_ed, cur_eh = buy_d, (924 if is_0925_k else bh_new - 1)

        # Canonical S5.0 20cm ranglu_sids KeepZT yield
        if cur_hold is not None and (not bool(cur_hold.get("is_tier2", False))) and cur_hold["sid"] in RANGLU_SIDS and buy_d > cur_hold["buy_date"]:
            rk_cur = rank_fn(cur_hold, buy_d, None)
            held_c6 = str(cur_hold["code6"]).zfill(6)
            s4_cands = [
                c for c in cands_raw
                if (not bool(c.get("is_tier2", False))) and c["sid"] not in RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6
                and rank_fn(c, buy_d, None)[:4] < rk_cur[:4]
                and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET)
            ]
            if s4_cands:
                s4_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = s4_cands[0]
                dc = d20.get(held_c6)
                if dc is not None and ydl.is_20cm_sellable_0925(dc, buy_d):
                    if not yse._should_keep_strong_20cm("keep_zt", cur_hold, dc, buy_d):
                        n_ret, n_segs = yse._recompute_20cm_yield_0925(dc, cur_hold, buy_d, s5_fee_rt, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["sid"], "code6": held_c6, "to": pc["sid"], "to_untrig": False})
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, 925
                        cur_hold = None
                        cur_ed, cur_eh = buy_d, 924

        elig = [r for r in cands_raw if (not cur_ed) or (buy_d > cur_ed) or (buy_d == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        if elig:
            elig.sort(key=lambda r: rank_fn(r, buy_d, None))
            ch = elig[0]
            if bool(ch.get("is_untrig", False)):
                waits.append({"buy_date": buy_d, "sid": ch["sid"], "code6": ch["code6"]})
                cur_hold = None
                cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            else:
                rec = dict(ch)
                rec["was_yielded"] = False
                nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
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
        nav_dr, nav_tr = float(np.prod(1.0 + dr)), float(np.prod(1.0 + tdf["net_ret"].to_numpy(float)))
        assert abs(nav_dr - nav_tr) / max(nav_dr, 1.0) < 1e-5, f"NAV tie-out failed: {nav_dr} vs {nav_tr}"
    c300 = np.array([
        (hs300_map[cal[i]] / hs300_map[prev_map[cal[i]]] - 1.0)
        if (prev_map.get(cal[i], "") in hs300_map and cal[i] in hs300_map and hs300_map[prev_map[cal[i]]] > 0)
        else 0.0 for i in range(T)
    ], dtype=np.float64)
    return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf, "yield_events": yield_evs, "blocked_events": blk_evs, "pit_checks": pit}
