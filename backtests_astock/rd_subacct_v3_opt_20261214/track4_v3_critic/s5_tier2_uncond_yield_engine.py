#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s5_tier2_uncond_yield_engine.py — Zero-bug S5.0 + Tier-2 (10cm+20cm) 09:25 Unconditional Yield Engine."""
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
S4_YF = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for _p in (CUR, W3_DIR, S4_YF):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _t2_yield_data import (  # noqa: E402
    is_sellable_0925_universal,
    load_universal_stk_map,
    recompute_tier2_yield_0925,
    rescale_native_mtm,
)
import _yf_data_lib as ydl  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402

T1_S_SET = {"3to4_S(>=102)", "high_S(>=96)"}
RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}


def prepare_tier2_candidates(
    df: pd.DataFrame,
    t2_name: str,
    prev_all: dict[str, str],
    mkt_amt_t: dict[str, float],
    ice_3d_max: dict[str, int],
    min_amt_t: float | None = None,
    sub_prio: float = 0.0,
) -> pd.DataFrame:
    """Standardize any strategy trade ledger into causal Tier-2 candidate rows (prio=14.0+sub_prio)."""
    if df is None or df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for r in df.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        prev_td = prev_all.get(bd, "")
        sd_raw = r.get("sig_date", r.get("signal_date", ""))
        sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
        if bh < 1450 and prev_td and (not sd or sd >= bd):
            sd = prev_td
        if min_amt_t is not None:
            amt_t1 = float(mkt_amt_t.get(prev_td, np.nan))
            if not (np.isfinite(amt_t1) and amt_t1 >= float(min_amt_t)):
                continue
        mpj = r.get("mtm_pairs_json")
        if not mpj or (isinstance(mpj, float) and np.isnan(mpj)):
            continue
        segs = json.loads(mpj) if isinstance(mpj, str) else mpj
        if not segs:
            continue
        gr = r.get("gross_ret", np.nan)
        nr80 = r.get("net_ret_080", r.get("net_ret", np.nan))
        if pd.isna(gr) and pd.notna(nr80):
            gr = (1.0 + float(nr80)) / 0.992 - 1.0
        if pd.isna(gr) or not np.isfinite(float(gr)):
            continue
        zd_k = prev_td if bh >= 1450 else sd
        rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": bh,
            "exit_date": str(r["exit_date"])[:10], "exit_hhmm": int(r.get("exit_hhmm", 1500)),
            "code6": str(r["code6"]).zfill(6), "name": str(r.get("name", "")),
            "sid": "tier2_fill", "strategy": t2_name, "tier": f"t2_{t2_name}",
            "score": float(r.get("score", 0.0) if pd.notna(r.get("score", 0.0)) else 0.0),
            "gross_ret": float(gr),
            "net_ret": float((1.0 + float(gr)) * 0.992 - 1.0),
            "is_untrig": False, "mtm_pairs_json": json.dumps(segs),
            "tie_amt_bps": float(r.get("tie_amt_bps", 0.0) or 0.0),
            "is_wide": False, "is_tier2": True, "t2_sub_prio": float(sub_prio),
            "mkt_ice_3d_max": int(ice_3d_max.get(zd_k, 0)),
        })
    return pd.DataFrame(rows)


def make_tier2_aware_rank_fn(base_rank_fn: Callable[[dict[str, Any], str, Any], tuple]) -> Callable[[dict[str, Any], str, Any], tuple]:
    """Wrap canonical S5.0 rank_fn so Tier-2 ALWAYS ranks strictly below ALL Tier-1 candidates."""
    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        if bool(r.get("is_tier2", False)) or str(r.get("sid", "")) == "tier2_fill":
            return (10, float(r.get("t2_sub_prio", 0.0)), int(r.get("buy_hhmm", 925)), -float(r.get("score", 0.0)), str(r["code6"]))
        return (0,) + tuple(base_rank_fn(r, dt, m))
    return _rk


def run_s5_tier2_forward_mirror(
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
    yield_mode: str = "plan_A",  # "plan_A" (preclear for ANY S5 cand) | "plan_B" (09:25/S-tier only) | "no_yield"
    zdjk_fn: Callable[[str, str, str], bool] | None = None,
    apply_u1_zdjk: bool = False,
    apply_u6_5ban_amt: bool = False,
    mkt_amt_map: dict[str, float] | None = None,
    ice_3d_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Strict day-by-day forward mirror for S5.0 Tier-1 + Universal 10cm/20cm Tier-2 09:25 yield."""
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    lo_dt, hi_dt = cal[0], cal[-1]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    rank_fn = make_tier2_aware_rank_fn(base_rank_fn)
    s5_fee_rt = float(fee_bps) / 10000.0

    s5_sub = df_s5[(df_s5["buy_date"] >= lo_dt) & (df_s5["buy_date"] <= hi_dt)].copy()
    s5_sub["is_tier2"] = False
    if df_tier2 is not None and not df_tier2.empty:
        t2_sub = df_tier2[(df_tier2["buy_date"] >= lo_dt) & (df_tier2["buy_date"] <= hi_dt)].copy()
        t2_sub["is_tier2"] = True
        comb = pd.concat([s5_sub, t2_sub], ignore_index=True)
    else:
        comb = s5_sub

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in comb.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, waits, yield_evs, blk_evs = [], [], [], []
    pit_checks = {"sig_lt_buy": 0, "zdjk_vetoed": 0, "u6_vetoed": 0, "t2_yield_ok": 0, "t2_yield_blk": 0, "t2_yield_untrig": 0}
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
                pit_checks["sig_lt_buy"] += 1
                zd_sig = sd
            else:
                assert sd <= buy_d, f"PIT LEAK tail: {sd} vs {buy_d}"
                zd_sig = prev_td if prev_td else sd
            if apply_u1_zdjk and zdjk_fn is not None and zdjk_fn(zd_sig, buy_d, str(r["code6"])):
                pit_checks["zdjk_vetoed"] += 1
                continue
            if apply_u6_5ban_amt and str(r["sid"]) == "s_5ban" and mkt_amt_map is not None:
                if float(mkt_amt_map.get(sd, 0.0)) >= 2.2:
                    pit_checks["u6_vetoed"] += 1
                    continue
            cands_raw.append(r)

        if cur_hold is not None and cur_ed < buy_d:
            cur_hold = None

        # Tier-2 Universal 10cm+20cm 09:25 Unconditional Yield (Zero Lookahead)
        if cur_hold is not None and bool(cur_hold.get("is_tier2", False)) and buy_d > cur_hold["buy_date"] and yield_mode != "no_yield":
            held_c6 = str(cur_hold["code6"]).zfill(6)
            s5_cands = [
                c for c in cands_raw
                if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6
            ]
            if yield_mode == "plan_A":
                trig_cands = s5_cands
            else:  # plan_B: ONLY 09:25 confirmed or S-tier lock; intraday normal cond orders do NOT pre-clear
                trig_cands = [c for c in s5_cands if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET]
            if trig_cands:
                trig_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = trig_cands[0]
                ok_s, why = is_sellable_0925_universal(stk_map.get(held_c6), buy_d)
                if ok_s:
                    n_ret, n_segs = recompute_tier2_yield_0925(stk_map[held_c6], cur_hold, buy_d, fee_bps, preempt_bps, d2i_cal)
                    yield_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "to": pc["sid"], "to_untrig": bool(pc.get("is_untrig", False))})
                    pit_checks["t2_yield_ok"] += 1
                    if bool(pc.get("is_untrig", False)):
                        pit_checks["t2_yield_untrig"] += 1
                    cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                    cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, 925
                    cur_hold["was_yielded"] = True
                    cur_hold = None
                    cur_ed, cur_eh = buy_d, 924
                else:
                    pit_checks["t2_yield_blk"] += 1
                    blk_evs.append({"dt": buy_d, "from": cur_hold["strategy"], "code6": held_c6, "to": pc["sid"], "reason": why})

        if cur_hold is not None and (cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925)):
            cur_hold = None

        # Canonical S5.0 s_fangong preemption (Tier-1 only)
        if cur_hold is not None and cur_hold["sid"] == "s_fangong" and buy_d > cur_hold["buy_date"]:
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

        # Canonical S5.0 20cm ranglu_sids KeepZT yield (Tier-1 only)
        if cur_hold is not None and (not bool(cur_hold.get("is_tier2", False))) and cur_hold["sid"] in RANGLU_SIDS and buy_d > cur_hold["buy_date"]:
            rk_cur = base_rank_fn(cur_hold, buy_d, None)
            held_c6 = str(cur_hold["code6"]).zfill(6)
            s4_cands = [
                c for c in cands_raw
                if (not bool(c.get("is_tier2", False))) and c["sid"] not in RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6
                and base_rank_fn(c, buy_d, None)[:3] < rk_cur[:3]
                and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in T1_S_SET)
            ]
            if s4_cands:
                s4_cands.sort(key=lambda r: base_rank_fn(r, buy_d, None))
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
        nav_dr = float(np.prod(1.0 + dr))
        nav_tr = float(np.prod(1.0 + tdf["net_ret"].to_numpy(float)))
        assert abs(nav_dr - nav_tr) / max(nav_dr, 1.0) < 1e-5, f"NAV tie-out failed: {nav_dr} vs {nav_tr}"
        assert (tdf["buy_date"] <= tdf["exit_date"]).all(), "Invalid trade buy_date > exit_date"

    c300 = np.zeros(T, dtype=np.float64)
    for idx_t in range(T):
        p_dt = prev_map.get(cal[idx_t], "")
        c_dt = cal[idx_t]
        if p_dt in hs300_map and c_dt in hs300_map and hs300_map[p_dt] > 0:
            c300[idx_t] = hs300_map[c_dt] / hs300_map[p_dt] - 1.0

    return {
        "cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300,
        "tdf": tdf, "taken_raw": taken, "waits": waits,
        "yield_events": yield_evs, "blocked_events": blk_evs, "pit_checks": pit_checks,
    }


def compute_window_metrics(res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    """Compute exact MTM NAV, MDD%, HS300 excess, Tier-2 stats, and Tier-2 exTop1/exTop3 NAV."""
    cal = [str(d) for d in res["cal"]]
    dr = np.asarray(res["dr"], dtype=np.float64)
    c300 = np.asarray(res["c300"], dtype=np.float64)
    idx = [i for i, d in enumerate(cal) if lo <= d <= hi]
    if not idx:
        return {"nav": 1.0, "mdd%": 0.0, "c300_x": 1.0, "ex300_x": 1.0, "n_tot": 0, "n_t2": 0, "t2_wr%": 0.0, "t2_yield_n": 0, "nav_exTop1": 1.0, "nav_exTop3": 1.0}
    dr_w = dr[idx]
    c3_w = c300[idx]
    eq = np.cumprod(1.0 + dr_w)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1])
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    c3x = float(np.prod(1.0 + c3_w))
    tdf = res["tdf"]
    tw = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
    t2 = tw[tw["is_tier2"].fillna(False)] if (not tw.empty and "is_tier2" in tw.columns) else pd.DataFrame()
    t2_rets = np.sort(t2["net_ret"].to_numpy(float))[::-1] if not t2.empty else np.array([], dtype=float)
    nav_ex1 = nav / float(1.0 + t2_rets[0]) if len(t2_rets) >= 1 and t2_rets[0] > 0 else nav
    top3_pos = [r for r in t2_rets[:3] if r > 0]
    nav_ex3 = nav / float(np.prod([1.0 + r for r in top3_pos])) if top3_pos else nav
    t2_wr = float((t2["net_ret"] > 0).mean() * 100.0) if not t2.empty else 0.0
    t2_yn = int(t2["was_yielded"].fillna(False).sum()) if (not t2.empty and "was_yielded" in t2.columns) else 0
    return {
        "nav": round(nav, 4), "mdd%": round(mdd, 2), "c300_x": round(c3x, 4),
        "ex300_x": round(nav / max(c3x, 1e-9), 4),
        "n_tot": int(len(tw)), "n_t2": int(len(t2)), "t2_wr%": round(t2_wr, 1),
        "t2_yield_n": t2_yn, "nav_exTop1": round(nav_ex1, 4), "nav_exTop3": round(nav_ex3, 4),
    }


def count_s5_drops(base_tdf: pd.DataFrame, aug_tdf: pd.DataFrame) -> tuple[int, int]:
    """Count exact (dropped_s5_trades, added_s5_cascade_trades) vs canonical S5.0 baseline."""
    b_keys = set(zip(base_tdf["buy_date"].astype(str), base_tdf["code6"].astype(str).str.zfill(6))) if not base_tdf.empty else set()
    a_s5 = aug_tdf[~aug_tdf["is_tier2"].fillna(False)] if (not aug_tdf.empty and "is_tier2" in aug_tdf.columns) else aug_tdf
    a_keys = set(zip(a_s5["buy_date"].astype(str), a_s5["code6"].astype(str).str.zfill(6))) if not a_s5.empty else set()
    return len(b_keys - a_keys), len(a_keys - b_keys)


def eval_tier2_config(
    ctx: dict[str, Any],
    base_res: dict[str, dict[str, Any]],
    t2_df: pd.DataFrame | None,
    stk_map: dict[str, dict[str, Any]],
    tag: str,
    yield_mode: str = "plan_A",
    fee_list: tuple[float, ...] = (120.0, 150.0),
    preempt_bps: float = 30.0,
) -> dict[str, Any]:
    """Run full M2 + M3 evaluation for a Tier-2 candidate pool under given yield_mode & friction levels."""
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    hi_l = cache["cal_l"][-1]
    out: dict[str, Any] = {"tag": tag, "yield_mode": yield_mode, "by_fee": {}}
    for fb in fee_list:
        r2 = run_s5_tier2_forward_mirror(
            base["assets"], cache["v2_p13"], t2_df, stk_map, ctx["rk_h"], cache["cal_h"],
            prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=preempt_bps, yield_mode=yield_mode,
            ice_3d_map=rp["ice_3d_max"],
        )
        r3 = run_s5_tier2_forward_mirror(
            base["assets"], cache["v3_clean"], t2_df, stk_map, ctx["rk_l"], cache["cal_l"],
            prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=preempt_bps, yield_mode=yield_mode,
            zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False,
            mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
        )
        d2, c2 = count_s5_drops(base_res[fb]["r2"]["tdf"], r2["tdf"])
        d3, c3 = count_s5_drops(base_res[fb]["r3"]["tdf"], r3["tdf"])
        out["by_fee"][int(fb)] = {
            "M2": compute_window_metrics(r2, "2021-11-16", "2024-12-31"),
            "P1a": compute_window_metrics(r2, "2021-11-16", "2024-09-23"),
            "P1b": compute_window_metrics(r2, "2024-09-24", "2024-12-31"),
            "M3": compute_window_metrics(r3, "2025-02-13", hi_l),
            "P2_2025": compute_window_metrics(r3, "2025-02-13", "2025-12-31"),
            "P3_2026": compute_window_metrics(r3, "2026-01-01", hi_l),
            "26H2": compute_window_metrics(r3, "2026-07-01", hi_l),
            "drop_s5_M2": d2, "casc_s5_M2": c2, "blk_M2": len(r2["blocked_events"]), "untrig_y_M2": r2["pit_checks"]["t2_yield_untrig"],
            "drop_s5_M3": d3, "casc_s5_M3": c3, "blk_M3": len(r3["blocked_events"]), "untrig_y_M3": r3["pit_checks"]["t2_yield_untrig"],
            "blk_evs_M2": r2["blocked_events"], "blk_evs_M3": r3["blocked_events"],
        }
    return out
