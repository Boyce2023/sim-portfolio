#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4a_sim.py — Extended D15 metrics, 2-Slot 50/50 simulator, monthly NAV & chain-luck tools."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Callable

import numpy as np
import pandas as pd

import _wave1c_lib as w1c
import _yf_data_lib as ydl
import _yf_sim_engine as yse
import step2b_9strat_swap_sim as s2b

WINS_2526 = [
    ("25", "2025-01-02", "2025-12-31"),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26Q3", "2026-07-01", "2026-09-30"),
    ("26Q4", "2026-10-01", "2026-12-03"),
    ("26b", "2026-10-15", "2026-12-03"),
    ("26", "2026-01-01", "2026-12-03"),
    ("2Y", "2025-01-02", "2026-12-03"),
]


def eval_d15_full(
    r30: dict[str, Any], r80: dict[str, Any], track: str, scheme: str,
    wins: list[tuple[str, str, str]] = WINS_2526, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {"track": track, "scheme": scheme, **(extra or {})}
    for wn, lo, hi in wins:
        m80 = w1c.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        m30 = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], lo, hi)
        row[f"{wn}_n"] = m80["n"]
        row[f"{wn}_80x"] = m80["nav_x"]
        row[f"{wn}_30x"] = m30["nav_x"]
        row[f"{wn}_c300x"] = m80["c300_x"]
        row[f"{wn}_ex300x"] = m80["ex300_x"]
        row[f"{wn}_ex3x"] = m80["ex3_x"]
        row[f"{wn}_mdd"] = m80["mdd%"]
        row[f"{wn}_cal"] = m80["calmar"]
        row[f"{wn}_wr"] = m80["wr%"]
    return row


def run_slot1_curve(
    comp: dict[str, Any], d30: pd.DataFrame, d80: pd.DataFrame,
    pmap: dict[str, float], sub_p: dict[str, float] | None,
    lo_dt: str, hi_dt: str,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    assets = comp["assets"]
    if lo_dt < "2025-01-01":
        cal_sub = [str(d)[:10] for d in assets["ra_full"]["cal_5y"] if lo_dt <= str(d)[:10] <= hi_dt]
        assets_use = {**assets, "cal_full": cal_sub}
    else:
        assets_use = assets
    rk = s2b.make_custom_rank_key(pmap, "s4_default", sub_p)
    r30, r80 = s2b.run_9strat_slot_sim(assets_use, d30, d80, rk, lo_dt=lo_dt, hi_dt=hi_dt)
    return r30, r80, rk


def calc_monthly_nav(r80_base: dict[str, Any], r80_final: dict[str, Any]) -> pd.DataFrame:
    cal = pd.Series(r80_base["cal"])
    months = sorted(cal.str[:7].unique())
    rows = []
    nav_b_cum, nav_f_cum, nav_c_cum = 1.0, 1.0, 1.0
    for ym in months:
        m = (cal.str[:7] == ym).to_numpy(bool)
        rb = float(np.prod(1.0 + r80_base["dr"][m]))
        rf = float(np.prod(1.0 + r80_final["dr"][m]))
        rc = float(np.prod(1.0 + r80_base["c300"][m]))
        nav_b_cum *= rb
        nav_f_cum *= rf
        nav_c_cum *= rc
        tb = r80_base["tdf"]
        tf = r80_final["tdf"]
        nb = int((tb["buy_date"].str[:7] == ym).sum()) if not tb.empty else 0
        nf = int((tf["buy_date"].str[:7] == ym).sum()) if not tf.empty else 0
        rows.append({
            "month": ym,
            "s0_n": nb, "s0_m_x": round(rb, 4), "s0_m%": round((rb - 1.0) * 100, 2), "s0_cum_x": round(nav_b_cum, 2),
            "final_n": nf, "final_m_x": round(rf, 4), "final_m%": round((rf - 1.0) * 100, 2), "final_cum_x": round(nav_f_cum, 2),
            "csi300_m%": round((rc - 1.0) * 100, 2), "csi300_cum_x": round(nav_c_cum, 4),
            "final_ex300_m_pp": round((rf - rc) * 100, 2),
            "final_vs_s0_pp": round((rf - rb) * 100, 2),
        })
    return pd.DataFrame(rows)


def classify_and_strip_diffs(
    assets: dict[str, Any],
    base_df80: pd.DataFrame, base_tdf: pd.DataFrame,
    var_df30: pd.DataFrame, var_df80: pd.DataFrame, var_tdf: pd.DataFrame,
    pmap_v: dict[str, float], sub_p_v: dict[str, float] | None,
    lo_dt: str, hi_dt: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full DROP/ADD classification (Direct vs Cascade Bridge) + conservative re-simulated stripped NAV."""
    b_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in base_tdf.itertuples(index=False)}
    v_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in var_tdf.itertuples(index=False)}
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6))
              for r in base_df80[~base_df80["is_untrig"].fillna(False)].itertuples(index=False)}

    dr = sorted(set(b_keys) - set(v_keys))
    ad = sorted(set(v_keys) - set(b_keys))
    dr_dts = {k[0] for k in dr}

    diff_rows = []
    for k in dr:
        diff_rows.append({
            "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2],
            "name": b_keys[k][0], "ret80%": round(b_keys[k][1] * 100.0, 2),
            "diff_type": "DIRECT_DROP_OR_REPLACED" if k[0] in {x[0] for x in ad} else "DIRECT_VETO_OR_SHIFT",
            "in_base_pool": True,
        })
    cascade_keys, non_same_dt_keys = [], []
    for k in ad:
        same_dt = k[0] in dr_dts
        in_bp = k in b_pool
        if same_dt:
            dtype = "DIRECT_SAME_DAY_SWAP"
        elif k[1] == "s_abn12" or (not in_bp):
            dtype = "DIRECT_NEW_SIGNAL_UNLOCK"
        else:
            dtype = "CASCADE_BRIDGE"
            cascade_keys.append(k)
        if not same_dt and k[1] != "s_abn12":
            non_same_dt_keys.append(k)
        diff_rows.append({
            "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2],
            "name": v_keys[k][0], "ret80%": round(v_keys[k][1] * 100.0, 2),
            "diff_type": dtype, "in_base_pool": in_bp,
        })

    assets_use = assets
    if lo_dt < "2025-01-01":
        cal_sub = [str(d)[:10] for d in assets["ra_full"]["cal_5y"] if lo_dt <= str(d)[:10] <= hi_dt]
        assets_use = {**assets, "cal_full": cal_sub}
    rk_v = s2b.make_custom_rank_key(pmap_v, "s4_default", sub_p_v)

    raw_nav = float(np.prod(1.0 + var_tdf["net_ret"].to_numpy(float))) if not var_tdf.empty else 1.0
    stats: dict[str, Any] = {
        "drop_n": len(dr), "add_n": len(ad),
        "same_dt_add_n": sum(1 for r in diff_rows if r["act"] == "ADD" and r["diff_type"] == "DIRECT_SAME_DAY_SWAP"),
        "direct_unlock_n": sum(1 for r in diff_rows if r["act"] == "ADD" and r["diff_type"] == "DIRECT_NEW_SIGNAL_UNLOCK"),
        "cascade_bridge_n": len(cascade_keys),
        "raw_nav80x": round(raw_nav, 2),
    }
    pos_adds = [k for k in sorted(ad, key=lambda x: v_keys[x][1], reverse=True) if v_keys[k][1] > 0]
    for tag, blk in [("stripTop1", pos_adds[:1]), ("stripCascade", cascade_keys), ("stripAllNonSameDt", non_same_dt_keys)]:
        if not blk:
            stats[f"{tag}_resim80x"] = round(raw_nav, 2)
            stats[f"{tag}_math80x"] = round(raw_nav, 2)
            continue
        bset = set(blk)
        m3 = pd.Series(list(zip(var_df30["buy_date"].astype(str), var_df30["sid"].astype(str), var_df30["code6"].astype(str)))).isin(bset).to_numpy(bool)
        m8 = pd.Series(list(zip(var_df80["buy_date"].astype(str), var_df80["sid"].astype(str), var_df80["code6"].astype(str)))).isin(bset).to_numpy(bool)
        _, rs80 = s2b.run_9strat_slot_sim(assets_use, var_df30[~m3], var_df80[~m8], rk_v, lo_dt=lo_dt, hi_dt=hi_dt)
        stats[f"{tag}_resim80x"] = w1c.calc_nav_metrics(rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], lo_dt, hi_dt)["nav_x"]
        stats[f"{tag}_math80x"] = round(raw_nav / float(np.prod([1.0 + v_keys[k][1] for k in blk])), 2)
    return pd.DataFrame(diff_rows), stats


def run_2slot_50_50_sim(
    assets: dict[str, Any], df30: pd.DataFrame, df80: pd.DataFrame,
    pmap: dict[str, float], sub_p: dict[str, float] | None,
    lo_dt: str = ydl.DEV_LO, hi_dt: str = ydl.OOS_HI,
) -> dict[str, dict[str, Any]]:
    """2-Slot 50/50 simulator returning both Rebalanced-50/50 and CashPool-50/50 at 30bps & 80bps."""
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    cal = [d for d in assets["cal_full"] if lo_dt <= d <= hi_dt]
    T, d2i_cal = len(cal), {d: i for i, d in enumerate(cal)}
    t1_s_set = {"3to4_S(>=102)", "high_S(>=96)"}
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
    rank_fn = s2b.make_custom_rank_key(pmap, "s4_default", sub_p)

    c300_map, _, _ = ydl.pdl.load_benchmarks(hi_dt)
    c300 = np.zeros(T, dtype=np.float64)
    off_cal = ra_full["cal_5y"].index(lo_dt)
    n_pre = cal.index("2026-11-11") + 1 if "2026-11-11" in cal else len(cal)
    c300[:n_pre] = ra_full["c300_ret"][off_cal:off_cal + n_pre]
    for idx_t in range(n_pre, T):
        p_dt, c_dt = cal[idx_t - 1], cal[idx_t]
        if p_dt in c300_map and c_dt in c300_map and c300_map[p_dt] > 0:
            c300[idx_t] = c300_map[c_dt] / c300_map[p_dt] - 1.0

    def _sim(df_src: pd.DataFrame, fee_mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
        fee_rt = 0.0030 if fee_mode == "030" else 0.0080
        preempt_bps = 0.0 if fee_mode == "030" else 30.0
        sub = df_src[(df_src["buy_date"] >= lo_dt) & (df_src["buy_date"] <= hi_dt)].copy()
        by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sub.to_dict("records"):
            by_dt[str(r["buy_date"])[:10]].append(r)

        taken: list[dict[str, Any]] = []
        holds: list[dict[str, Any] | None] = [None, None]
        eds, ehs = ["", ""], [0, 0]
        cash, pos_val = 1.0, [0.0, 0.0]
        pos_segs: list[dict[int, float]] = [{}, {}]
        eq_hist = np.ones(T, dtype=np.float64)
        slot_mult = np.ones((T, 2), dtype=np.float64)

        for ti, dt in enumerate(cal):
            cands_raw = by_dt.get(dt, [])
            # 1) Release slots finished before dt or at 09:25 today
            for s in (0, 1):
                if eds[s] and (eds[s] < dt or (eds[s] == dt and ehs[s] <= 925)):
                    if holds[s] is not None:
                        if eds[s] == dt:
                            cash += pos_val[s] * pos_segs[s].get(ti, 1.0)
                        else:
                            cash += pos_val[s]
                        pos_val[s], pos_segs[s] = 0.0, {}
                        holds[s] = None

            # 2) If BOTH slots are held overnight, allow s_fangong/s_20cm morning preemption
            if all(holds[s] is not None for s in (0, 1)):
                held_c6s = {str(c).zfill(6) for h in holds if h for c in str(h["code6"]).split("|")}
                for s in (0, 1):
                    h = holds[s]
                    if h is None or dt <= str(h["buy_date"])[:10]:
                        continue
                    ok_pre = False
                    if h["sid"] == "s_fangong":
                        pool = [c for c in cands_raw if c["sid"] not in ({"s_fangong"} | ranglu_sids)
                                and str(c["code6"]).zfill(6) not in held_c6s
                                and ((not bool(c.get("is_untrig", False))) or str(c.get("tier", "")) in t1_s_set)]
                        if pool:
                            pool.sort(key=lambda r: rank_fn(r, dt, None))
                            pc = pool[0]; bh_new = int(pc["buy_hhmm"])
                            is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in t1_s_set)
                            eh_ex = 925 if is_0925_k else bh_new
                            if dt <= "2026-11-11":
                                ok_pre, nr, nsegs = yse.sim._recompute_jiushi_preempt(ra_full["c_assets_aug"]["px"], h, dt, eh_ex, fee_rt=fee_rt, preempt_extra_bps=preempt_bps, cal_target=cal, require_open_sellable=True)
                            else:
                                ok_pre, nr, nsegs = yse._recompute_jiushi_tf_preempt(h, dt, eh_ex, P["tf_data_full"], fee_rt, preempt_bps, d2i_cal)
                            if ok_pre:
                                h["net_ret"], h["mtm_segs"], h["exit_date"], h["exit_hhmm"] = float(nr), nsegs, dt, int(eh_ex)
                                cash += pos_val[s] * dict(nsegs).get(ti, 1.0)
                                pos_val[s], pos_segs[s], holds[s] = 0.0, {}, None
                                eds[s], ehs[s] = dt, (924 if is_0925_k else bh_new - 1)
                                break
                    elif h["sid"] in ranglu_sids:
                        rk_cur = rank_fn(h, dt, None); hc6 = str(h["code6"]).zfill(6)
                        s4c = [c for c in cands_raw if c["sid"] not in ranglu_sids and str(c["code6"]).zfill(6) not in held_c6s
                               and rank_fn(c, dt, None)[:3] < rk_cur[:3] and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set)]
                        if s4c:
                            dc = d20.get(hc6)
                            if dc is not None and ydl.is_20cm_sellable_0925(dc, dt) and not yse._should_keep_strong_20cm("keep_zt", h, dc, dt):
                                nr, nsegs = yse._recompute_20cm_yield_0925(dc, h, dt, fee_rt, preempt_bps, d2i_cal)
                                h["net_ret"], h["mtm_segs"], h["exit_date"], h["exit_hhmm"] = float(nr), nsegs, dt, 925
                                cash += pos_val[s] * dict(nsegs).get(ti, 1.0)
                                pos_val[s], pos_segs[s], holds[s] = 0.0, {}, None
                                eds[s], ehs[s] = dt, 924
                                break

            # 3) Fill open slots (never hold duplicate code6 across slots or same day)
            used_c6 = {str(h["code6"]).zfill(6) for h in holds if h is not None}
            for s in (0, 1):
                if holds[s] is not None:
                    continue
                elig = [r for r in cands_raw if ((not eds[s]) or (dt > eds[s]) or (dt == eds[s] and int(r["buy_hhmm"]) > ehs[s])) and str(r["code6"]).zfill(6) not in used_c6]
                if not elig:
                    continue
                elig.sort(key=lambda r: rank_fn(r, dt, None))
                ch = elig[0]
                used_c6.add(str(ch["code6"]).zfill(6))
                if bool(ch.get("is_untrig", False)):
                    eds[s], ehs[s] = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                else:
                    segs_raw = json.loads(ch["mtm_pairs_json"]) if isinstance(ch["mtm_pairs_json"], str) else ch["mtm_pairs_json"]
                    rec = dict(ch)
                    rec["slot"] = s
                    rec["mtm_segs"] = [(d2i_cal[str(ds)[:10]], float(m)) for ds, m in segs_raw if str(ds)[:10] in d2i_cal]
                    if str(rec["exit_date"])[:10] > cal[-1]:
                        rec["exit_date"] = cal[-1]
                        rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
                    eq_now = cash + pos_val[0] + pos_val[1]
                    alloc = min(cash, 0.5 * eq_now)
                    cash -= alloc
                    pos_val[s] = alloc
                    pos_segs[s] = dict(rec["mtm_segs"])
                    taken.append(rec)
                    holds[s] = rec
                    eds[s], ehs[s] = str(rec["exit_date"])[:10], int(rec["exit_hhmm"])

            # 4) End-of-day mark-to-market & close-of-day exits (eh > 925)
            for s in (0, 1):
                if holds[s] is not None:
                    pos_val[s] *= pos_segs[s].get(ti, 1.0)
                    if eds[s] == dt:
                        cash += pos_val[s]
                        pos_val[s], pos_segs[s], holds[s] = 0.0, {}, None
            eq_hist[ti] = cash + pos_val[0] + pos_val[1]

        for rec in taken:
            s = rec["slot"]
            for i_t, m in rec["mtm_segs"]:
                if 0 <= i_t < T:
                    slot_mult[i_t, s] *= float(m)
        dr_rebal = 0.5 * (slot_mult[:, 0] - 1.0) + 0.5 * (slot_mult[:, 1] - 1.0)
        dr_cash = np.empty(T, dtype=np.float64)
        dr_cash[0] = eq_hist[0] - 1.0
        dr_cash[1:] = eq_hist[1:] / np.maximum(eq_hist[:-1], 1e-12) - 1.0
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
        return (
            {"cal": np.array(cal, dtype="<U10"), "dr": dr_rebal, "c300": c300, "tdf": tdf},
            {"cal": np.array(cal, dtype="<U10"), "dr": dr_cash, "c300": c300, "tdf": tdf},
        )

    reb30, cp30 = _sim(df30, "030")
    reb80, cp80 = _sim(df80, "080")
    return {"rebal": (reb30, reb80), "cashpool": (cp30, cp80)}
