#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_fm_daybyday_engine.py — Strict Day-by-Day Forward-Mirror Simulator & Full D15 Metrics."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _q32_helpers as qh  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


def build_2124_20cm_rows_full(
    pack: dict[str, Any], assets: dict[str, Any], drop_l2_abear: bool, fee: float, lo_dt: str = "2021-01-04",
) -> pd.DataFrame:
    """Build 2021-01-04..2024-12-31 live-aligned 20cm rows (L4 w/ B1+C1K, L2 seesaw, L1)."""
    d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    l4 = pack["l4"][pack["l4"]["dt"] < "2025-01-01"].copy()
    l2_all = qh.attach_l2_seesaw_5y(pack["l2"])
    l2 = l2_all[l2_all["dt"] < "2025-01-01"].copy()
    l1 = pack["l1"][pack["l1"]["dt"] < "2025-01-01"].copy()

    sc4 = l4["old_score_uni"].to_numpy(float) - l4["b1_pen"].fillna(0.0).to_numpy(float)
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    sc2_raw, _, km2 = qh.compute_l2_live_5y(l2, w_us_bear=0.0 if drop_l2_abear else 6.0, use_seesaw=True)
    sc2 = qh.apply_l2_c2_yield(l2, sc2_raw)
    sc1 = l1["old_score_uni"].to_numpy(float)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool)

    def _mk(df_s: pd.DataFrame, sc_a: np.ndarray, km_a: np.ndarray, sid: str, tier: str, em: str) -> pd.DataFrame:
        dt_s = df_s["dt"].astype(str).str[:10]
        m = km_a & (sc_a >= 70.0) & (dt_s >= lo_dt) & (dt_s <= "2024-12-31")
        sub = df_s.loc[m].copy().reset_index(drop=True)
        if sub.empty:
            return pd.DataFrame()
        sub["score_new"] = sc_a[m]
        recs = []
        for r in sub.itertuples(index=False):
            bd, c6 = str(r.dt)[:10], str(r.c6).zfill(6)
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            if em == "v11_4b":
                ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
                br, is_b2 = ex["branch"], ex["is_b2"]
            elif em == "simp_exit":
                pc = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
                opr = float(dc["open"][b0]) / pc - 1.0 if pc > 0 else 0.0
                if -0.10 <= opr <= -0.03:
                    ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
                    br, is_b2 = ex["branch"], ex["is_b2"]
                else:
                    ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                    br, is_b2 = "Simple2", False
            else:
                ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                br, is_b2 = "Simple2", False
            if not np.isfinite(ex["net_ret"]):
                continue
            recs.append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
                "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
                "sid": sid, "strategy": sid.replace("s_", ""), "tier": tier, "leg": tier,
                "score": float(r.score_new), "net_ret": float(ex["net_ret"]), "is_untrig": False,
                "mtm_pairs_json": json.dumps(ex["mtm"]), "tie_amt_bps": float(getattr(r, "tie_bps", 0.0) or 0.0),
                "v11_branch": br, "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
                "sig_date": str(r.sig_date)[:10], "sw2_max_stk": getattr(r, "sw2_max_stk", np.nan),
                "space_10d100_t1": getattr(r, "space_10d100_t1", np.nan), "space_30d200_t1": getattr(r, "space_30d200_t1", np.nan),
                "reg_letter_10d": getattr(r, "reg_letter_10d", 0.0), "zdjk_active": False,
                "mkt_ice_3d_max": getattr(r, "mkt_ice_3d_max", 0),
                "l2_c2_yield_elig": False, "c2_yield_pen": 0.0, "l2_tiebreak_bonus": 0.0,
            })
        return pd.DataFrame(recs)

    return pd.concat([
        _mk(l4, sc4, km4, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b"),
        _mk(l2, sc2, km2, "s_20cm_l2_inst", "L2_Inst", "simple2"),
        _mk(l1, sc1, km1, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit"),
    ], ignore_index=True)


def run_daybyday_forward_mirror(
    assets: dict[str, Any],
    df_cand: pd.DataFrame,
    rank_fn: Callable[[dict[str, Any], str, Any], tuple],
    cal: list[str],
    prev_map: dict[str, str],
    hs300_map: dict[str, float],
    fee_mode: str,
    zdjk_fn: Callable[[str, str, str], bool] | None = None,
    apply_u1_zdjk: bool = False,
    apply_u6_5ban_amt: bool = False,
    mkt_amt_map: dict[str, float] | None = None,
    ice_3d_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Strict Day-by-Day Forward-Mirror loop (`for buy_d in cal:`) with zero-leakage assertions."""
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    lo_dt, hi_dt = cal[0], cal[-1]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    fee_rt = 0.0030 if fee_mode == "030" else 0.0080
    preempt_bps = 0.0 if fee_mode == "030" else 30.0
    t1_s_set = {"3to4_S(>=102)", "high_S(>=96)"}
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}

    sub = df_cand[(df_cand["buy_date"] >= lo_dt) & (df_cand["buy_date"] <= hi_dt)].copy()
    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, waits, yield_evs = [], [], []
    pit_checks = {"sig_lt_buy": 0, "zdjk_checked": 0, "zdjk_vetoed": 0, "u6_5ban_vetoed": 0, "ice_verified": 0}
    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0

    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        raw_cands = by_dt.get(buy_d, [])

        # Strict Day-by-Day PIT Gatekeeper: filter & assert every candidate uses ONLY <= prev_td info
        cands_raw: list[dict[str, Any]] = []
        for r in raw_cands:
            bh = int(r["buy_hhmm"])
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            if bh < 1450:
                assert sd and sd < buy_d and (not prev_td or sd <= prev_td), f"PIT LEAK: {r.get('sid')} {r.get('code6')} sig={sd} buy={buy_d}"
                pit_checks["sig_lt_buy"] += 1
                zd_sig = sd
            else:
                assert sd <= buy_d, f"PIT LEAK tail: sig={sd} buy={buy_d}"
                zd_sig = prev_td if prev_td else sd

            if ice_3d_map is not None and zd_sig in ice_3d_map and pd.notna(r.get("mkt_ice_3d_max")):
                assert int(r["mkt_ice_3d_max"]) == int(ice_3d_map[zd_sig]), f"ICE mismatch {zd_sig}: {r['mkt_ice_3d_max']} vs {ice_3d_map[zd_sig]}"
                pit_checks["ice_verified"] += 1

            if apply_u1_zdjk and zdjk_fn is not None:
                pit_checks["zdjk_checked"] += 1
                if zdjk_fn(zd_sig, buy_d, str(r["code6"])):
                    pit_checks["zdjk_vetoed"] += 1
                    continue

            if apply_u6_5ban_amt and str(r["sid"]) == "s_5ban" and mkt_amt_map is not None:
                amt_t1 = mkt_amt_map.get(sd, 0.0)
                if amt_t1 >= 2.2:
                    pit_checks["u6_5ban_vetoed"] += 1
                    continue

            cands_raw.append(r)

        if cur_hold is not None and (cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925)):
            cur_hold = None

        if cur_hold is not None and cur_hold["sid"] == "s_fangong" and buy_d > cur_hold["buy_date"]:
            held_codes = set(str(cur_hold["code6"]).split("|"))
            pre_pool = [
                c for c in cands_raw
                if c["sid"] not in ({"s_fangong"} | ranglu_sids)
                and str(c["code6"]) not in held_codes
                and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in t1_s_set))
            ]
            if pre_pool:
                pre_pool.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = pre_pool[0]
                bh_new = int(pc["buy_hhmm"])
                is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in t1_s_set)
                eh_ex = 925 if is_0925_k else bh_new
                if buy_d <= "2026-11-11":
                    ok_s, n_ret, n_segs = yse.sim._recompute_jiushi_preempt(
                        ra_full["c_assets_aug"]["px"], cur_hold, buy_d, eh_ex,
                        fee_rt=fee_rt, preempt_extra_bps=preempt_bps,
                        cal_target=cal, require_open_sellable=True,
                    )
                else:
                    ok_s, n_ret, n_segs = yse._recompute_jiushi_tf_preempt(
                        cur_hold, buy_d, eh_ex, P["tf_data_full"], fee_rt, preempt_bps, d2i_cal,
                    )
                if ok_s:
                    cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                    cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, int(eh_ex)
                    cur_hold = None
                    cur_ed, cur_eh = buy_d, (924 if is_0925_k else bh_new - 1)

        if cur_hold is not None and cur_hold["sid"] in ranglu_sids and buy_d > cur_hold["buy_date"]:
            rk_cur = rank_fn(cur_hold, buy_d, None)
            held_c6 = str(cur_hold["code6"]).zfill(6)
            s4_cands = [
                c for c in cands_raw
                if c["sid"] not in ranglu_sids and str(c["code6"]).zfill(6) != held_c6
                and rank_fn(c, buy_d, None)[:3] < rk_cur[:3]
                and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set)
            ]
            if s4_cands:
                s4_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = s4_cands[0]
                dc = d20.get(held_c6)
                if dc is not None and ydl.is_20cm_sellable_0925(dc, buy_d):
                    if not yse._should_keep_strong_20cm("keep_zt", cur_hold, dc, buy_d):
                        n_ret, n_segs = yse._recompute_20cm_yield_0925(dc, cur_hold, buy_d, fee_rt, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["sid"], "to": pc["sid"]})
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
        nav_dr = float(np.prod(1.0 + dr))
        nav_tr = float(np.prod(1.0 + tdf["net_ret"].to_numpy(float)))
        assert abs(nav_dr - nav_tr) < 1e-5, f"NAV tie-out failed: {nav_dr} vs {nav_tr}"
        assert (tdf["buy_date"] <= tdf["exit_date"]).all(), "Invalid trade buy_date > exit_date"

    hs300_prev = dict(prev_map)
    if cal and cal[0] == "2021-01-04" and "2020-12-31" in hs300_map:
        hs300_prev["2021-01-04"] = "2020-12-31"
    c300 = np.zeros(T, dtype=np.float64)
    for idx_t in range(T):
        p_dt = hs300_prev.get(cal[idx_t], "")
        c_dt = cal[idx_t]
        if p_dt in hs300_map and c_dt in hs300_map and hs300_map[p_dt] > 0:
            c300[idx_t] = hs300_map[c_dt] / hs300_map[p_dt] - 1.0

    return {
        "cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300,
        "tdf": tdf, "taken_raw": taken, "waits": waits, "yield_events": yield_evs, "pit_checks": pit_checks,
    }


def run_m4_buyflat_cap100(
    assets: dict[str, Any],
    rm30: dict[str, Any], rm80: dict[str, Any],
    sub30: pd.DataFrame, sub80: pd.DataFrame,
    cal: list[str], prev_map: dict[str, str], hs300_map: dict[str, float],
    zdjk_fn: Callable[[str, str, str], bool],
    w_s: float = 0.25,
) -> dict[str, Any]:
    """Run M4 (100% M3 + 25% BuyFlat Cap100) under BOTH Wave4A daily-cap and strict position-locked cap."""
    sub_pm = {"s_abn12": 1.0, "s_duli_4b": 2.0}
    rk_sub = s2b.make_custom_rank_key(sub_pm, "s4_default", None)
    rs30_all = run_daybyday_forward_mirror(assets, sub30, rk_sub, cal, prev_map, hs300_map, "030", zdjk_fn, True)
    rs80_all = run_daybyday_forward_mirror(assets, sub80, rk_sub, cal, prev_map, hs300_map, "080", zdjk_fn, True)

    d2i = {d: i for i, d in enumerate(cal)}
    T = len(cal)
    m_busy = np.zeros(T, dtype=bool)
    for r in rm80["tdf"].itertuples(index=False):
        i0, i1 = d2i[r.buy_date], d2i[r.exit_date]
        end = i1 if int(r.exit_hhmm) > 925 else max(i0, i1 - 1)
        m_busy[i0 : end + 1] = True

    kset = {(r.buy_date, r.code6) for r in rs80_all["tdf"].itertuples(index=False) if not m_busy[d2i[r.buy_date]]}
    m3 = pd.Series(list(zip(sub30["buy_date"].astype(str), sub30["code6"].astype(str)))).isin(kset).to_numpy(bool)
    m8 = pd.Series(list(zip(sub80["buy_date"].astype(str), sub80["code6"].astype(str)))).isin(kset).to_numpy(bool)
    rf30 = run_daybyday_forward_mirror(assets, sub30[m3], rk_sub, cal, prev_map, hs300_map, "030", zdjk_fn, True)
    rf80 = run_daybyday_forward_mirror(assets, sub80[m8], rk_sub, cal, prev_map, hs300_map, "080", zdjk_fn, True)

    m_sub = np.zeros(T, dtype=bool)
    for r in rf80["tdf"].itertuples(index=False):
        m_sub[d2i[r.buy_date] : d2i[r.exit_date] + 1] = True
    ov = m_sub & m_busy
    dr30_daily = np.where(ov, (1.0 - w_s) * rm30["dr"] + w_s * rf30["dr"], rm30["dr"] + w_s * rf30["dr"])
    dr80_daily = np.where(ov, (1.0 - w_s) * rm80["dr"] + w_s * rf80["dr"], rm80["dr"] + w_s * rf80["dr"])

    # Strict position-locked Cap100: if M3 enters on day i0 while sub holds overnight (m_sub_hold[i0]), lock that M3 trade at 1-w_s
    m_sub_hold_open = np.zeros(T, dtype=bool)
    for r in rf80["tdf"].itertuples(index=False):
        i0, i1 = d2i[r.buy_date], d2i[r.exit_date]
        # Sub holds past 09:25 if buy_hhmm > 925 or exit after i0 09:25; on day > i0, held at 09:25 if exit > 0925 or exit_date > day
        for k in range(i0 + 1, i1 + 1):
            if k < i1 or int(r.exit_hhmm) > 925:
                m_sub_hold_open[k] = True

    def _pos_lock_dr(rm_res: dict[str, Any], rf_res: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
        eq = np.ones(T, dtype=np.float64)
        cash = 1.0
        m_by_bd = defaultdict(list)
        s_by_bd = defaultdict(list)
        for rec in rm_res["taken_raw"]:
            m_by_bd[rec["buy_date"]].append(rec)
        for rec in rf_res["taken_raw"]:
            s_by_bd[rec["buy_date"]].append(rec)
        active: list[dict[str, Any]] = []
        t_rows = []
        for ti, dt in enumerate(cal):
            # 09:25 exits
            keep_a = []
            for p in active:
                if p["exit_date"] == dt and p["exit_hhmm"] <= 925:
                    p["val"] *= p["segs"].get(ti, 1.0)
                    cash += p["val"]
                else:
                    keep_a.append(p)
            active = keep_a
            # Entries at dt (if main enters at 09:25 while sub active, cap main at 1 - w_s; sub enters at w_s)
            for rec in s_by_bd.get(dt, []):
                eq_now = cash + sum(p["val"] for p in active)
                alloc = min(cash, w_s * eq_now)
                cash -= alloc
                active.append({"val": alloc, "segs": dict(rec["mtm_segs"]), "exit_date": rec["exit_date"], "exit_hhmm": int(rec["exit_hhmm"])})
                t_rows.append({**{k: v for k, v in rec.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")}, "port_w": w_s})
            for rec in m_by_bd.get(dt, []):
                eq_now = cash + sum(p["val"] for p in active)
                max_w = (1.0 - w_s) if (active or m_sub_hold_open[ti]) else 1.0
                alloc = min(cash, max_w * eq_now)
                cash -= alloc
                active.append({"val": alloc, "segs": dict(rec["mtm_segs"]), "exit_date": rec["exit_date"], "exit_hhmm": int(rec["exit_hhmm"])})
                t_rows.append({**{k: v for k, v in rec.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")}, "port_w": alloc / max(eq_now, 1e-12)})
            # EOD mark & EOD exits (>925)
            keep_eod = []
            for p in active:
                p["val"] *= p["segs"].get(ti, 1.0)
                if p["exit_date"] == dt:
                    cash += p["val"]
                else:
                    keep_eod.append(p)
            active = keep_eod
            eq[ti] = cash + sum(p["val"] for p in active)
        dr = np.empty(T, dtype=np.float64)
        dr[0] = eq[0] - 1.0
        dr[1:] = eq[1:] / np.maximum(eq[:-1], 1e-12) - 1.0
        return dr, pd.DataFrame(t_rows)

    dr30_pl, _ = _pos_lock_dr(rm30, rf30)
    dr80_pl, tdf_pl = _pos_lock_dr(rm80, rf80)

    # Zero-intraday-lookahead Strict 09:25 PosLock: block sub ONLY when main already holds at 09:25 or enters <=09:25
    m_busy_0925 = np.zeros(T, dtype=bool)
    for r in rm80["tdf"].itertuples(index=False):
        i0, i1 = d2i[r.buy_date], d2i[r.exit_date]
        s_k = i0 if int(r.buy_hhmm) <= 925 else i0 + 1
        e_k = i1 if int(r.exit_hhmm) > 925 else max(i0, i1 - 1)
        if s_k <= e_k:
            m_busy_0925[s_k : e_k + 1] = True
    k_s0925 = {(r.buy_date, r.code6) for r in rs80_all["tdf"].itertuples(index=False) if not m_busy_0925[d2i[r.buy_date]]}
    m3_s = pd.Series(list(zip(sub30["buy_date"].astype(str), sub30["code6"].astype(str)))).isin(k_s0925).to_numpy(bool)
    m8_s = pd.Series(list(zip(sub80["buy_date"].astype(str), sub80["code6"].astype(str)))).isin(k_s0925).to_numpy(bool)
    rf30_s = run_daybyday_forward_mirror(assets, sub30[m3_s], rk_sub, cal, prev_map, hs300_map, "030", zdjk_fn, True)
    rf80_s = run_daybyday_forward_mirror(assets, sub80[m8_s], rk_sub, cal, prev_map, hs300_map, "080", zdjk_fn, True)

    def _strict_poslock(rm_res: dict[str, Any], rf_res: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
        eq = np.ones(T, dtype=np.float64)
        cash, active, t_rows = 1.0, [], []
        bm, bs = defaultdict(list), defaultdict(list)
        for rec in rm_res["taken_raw"]:
            bm[rec["buy_date"]].append(rec)
        for rec in rf_res["taken_raw"]:
            bs[rec["buy_date"]].append(rec)
        for ti, dt in enumerate(cal):
            keep_a = []
            for p in active:
                if p["exit_date"] == dt and p["exit_hhmm"] <= 925:
                    p["val"] *= p["segs"].get(ti, 1.0)
                    cash += p["val"]
                else:
                    keep_a.append(p)
            active = keep_a
            evs = [(int(r["buy_hhmm"]), 0, r) for r in bm.get(dt, [])] + [(int(r["buy_hhmm"]), 1, r) for r in bs.get(dt, [])]
            evs.sort(key=lambda x: (x[0], x[1]))
            for _, is_sub, rec in evs:
                eq_now = cash + sum(p["val"] for p in active)
                alloc = (min(cash, w_s * eq_now) if not active else 0.0) if is_sub else min(cash, ((1.0 - w_s) if active else 1.0) * eq_now)
                if alloc > 1e-12:
                    cash -= alloc
                    active.append({"val": alloc, "segs": dict(rec["mtm_segs"]), "exit_date": rec["exit_date"], "exit_hhmm": int(rec["exit_hhmm"])})
                    t_rows.append({**{k: v for k, v in rec.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")}, "port_w": alloc / eq_now})
            keep_eod = []
            for p in active:
                p["val"] *= p["segs"].get(ti, 1.0)
                if p["exit_date"] == dt:
                    cash += p["val"]
                else:
                    keep_eod.append(p)
            active = keep_eod
            eq[ti] = cash + sum(p["val"] for p in active)
        dr = np.empty(T, dtype=np.float64)
        dr[0] = eq[0] - 1.0
        dr[1:] = eq[1:] / np.maximum(eq[:-1], 1e-12) - 1.0
        return dr, pd.DataFrame(t_rows)

    dr30_st, _ = _strict_poslock(rm30, rf30_s)
    dr80_st, tdf_st = _strict_poslock(rm80, rf80_s)
    t_all = pd.concat([rm80["tdf"].assign(port_w=1.0), rf80["tdf"].assign(port_w=w_s)], ignore_index=True)

    return {
        "cal": rm80["cal"], "c300": rm80["c300"],
        "daily_30": dr30_daily, "daily_80": dr80_daily, "daily_tdf": t_all,
        "poslock_30": dr30_pl, "poslock_80": dr80_pl, "poslock_tdf": tdf_pl,
        "strict0925_30": dr30_st, "strict0925_80": dr80_st, "strict0925_tdf": tdf_st,
        "sub_solo_30": rs30_all, "sub_solo_80": rs80_all, "sub_taken_80": rf80,
    }


def calc_full_d15_metrics(
    dr30: np.ndarray, dr80: np.ndarray, c300: np.ndarray, tdf: pd.DataFrame, cal: np.ndarray, lo: str, hi: str,
) -> dict[str, Any]:
    """Compute complete D15 metrics: Geo & Arith Excess, MDD dates, Calmar, Sharpe, Sortino, PLR, BigLoss, UW days."""
    m = (cal >= lo) & (cal <= hi)
    d3, d8, c3, cs = dr30[m], dr80[m], c300[m], cal[m]
    if len(d8) == 0:
        return {"n": 0, "nav_80x": 1.0, "nav_30x": 1.0, "c300_x": 1.0}
    nav8 = np.cumprod(1.0 + d8)
    nav3 = np.cumprod(1.0 + d3)
    n8_x, n3_x = float(nav8[-1]), float(nav3[-1])
    c3_x = float(np.prod(1.0 + c3))

    pk_arr = np.maximum.accumulate(np.concatenate([[1.0], nav8]))
    dd_arr = nav8 / pk_arr[1:] - 1.0
    ti_trough = int(np.argmin(dd_arr))
    mdd = float(dd_arr[ti_trough] * 100.0)
    trough_dt = str(cs[ti_trough])
    pk_val = float(pk_arr[ti_trough + 1])
    pk_idx = int(np.argmax(nav8[: ti_trough + 1])) if pk_val > 1.0 + 1e-12 else 0
    peak_dt = str(cs[pk_idx]) if pk_val > 1.0 + 1e-12 else str(cs[0])
    rec_cands = np.flatnonzero(nav8[ti_trough + 1 :] >= pk_val - 1e-12)
    recov_dt = str(cs[ti_trough + 1 + int(rec_cands[0])]) if len(rec_cands) else "UNRECOVERED"

    # Longest underwater period in trading days
    max_uw, cur_uw, run_pk = 0, 0, 1.0
    for v in nav8:
        if v >= run_pk - 1e-12:
            run_pk = float(v)
            cur_uw = 0
        else:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw

    yrs = max(len(d8) / 242.0, 0.1)
    cagr = (n8_x ** (1.0 / yrs) - 1.0) * 100.0 if n8_x > 0 else -100.0
    calmar = cagr / max(abs(mdd), 1.0)
    sd_d = float(np.std(d8, ddof=1)) if len(d8) > 1 else 0.0
    sharpe = (float(np.mean(d8)) / sd_d * math.sqrt(242.0)) if sd_d > 1e-12 else 0.0
    dn = d8[d8 < 0]
    dn_sd = float(np.sqrt(np.mean(dn ** 2))) if len(dn) > 0 else 0.0
    sortino = (float(np.mean(d8)) / dn_sd * math.sqrt(242.0)) if dn_sd > 1e-12 else 0.0

    ts = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if (tdf is not None and not tdf.empty) else pd.DataFrame()
    if not ts.empty:
        r_raw = ts["net_ret"].to_numpy(float)
        r_eff = r_raw * ts["port_w"].to_numpy(float) if "port_w" in ts.columns else r_raw
        ex3_x = float(n8_x / max(float(np.prod(1.0 + np.sort(r_eff)[-3:])), 1e-9)) if len(r_eff) > 3 else 1.0
        w_arr, l_arr = r_raw[r_raw > 0], r_raw[r_raw <= 0]
        plr = float(w_arr.mean() / abs(l_arr.mean())) if len(w_arr) and len(l_arr) and abs(l_arr.mean()) > 1e-12 else 99.99
        wr = float((r_raw > 0).mean() * 100.0)
        avg_r = float(r_raw.mean() * 100.0)
        big_l = float((r_raw < -0.07).mean() * 100.0)
        max_cl, cur_cl = 0, 0
        for rv in r_raw:
            cur_cl = (cur_cl + 1) if rv <= 0 else 0
            max_cl = max(max_cl, cur_cl)
        n_tr = int(len(r_raw))
    else:
        ex3_x, plr, wr, avg_r, big_l, max_cl, n_tr = 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0

    return {
        "n": n_tr,
        "nav_80x": round(n8_x, 2),
        "nav_30x": round(n3_x, 2),
        "c300_x": round(c3_x, 4),
        "geo_ex300_x": round(n8_x / max(c3_x, 1e-9), 2),
        "arith_ex300_x": round(n8_x - c3_x, 2),
        "arith_ex300_pp": round((n8_x - c3_x) * 100.0, 1),
        "exTop3_x": round(ex3_x, 2),
        "mdd%": round(mdd, 2),
        "mdd_peak_dt": peak_dt,
        "mdd_trough_dt": trough_dt,
        "mdd_recov_dt": recov_dt,
        "max_uw_days": int(max_uw),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "wr%": round(wr, 1),
        "avg_ret%": round(avg_r, 2),
        "plr": round(plr, 2),
        "big_loss_lt7%": round(big_l, 1),
        "max_consec_loss": int(max_cl),
    }
