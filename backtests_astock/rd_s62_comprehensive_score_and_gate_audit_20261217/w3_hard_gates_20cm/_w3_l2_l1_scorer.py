#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_l2_l1_scorer.py — Fast 5Y strict-PIT scorer for L2 (incl. inst<0.80) and L1 missing candidates."""
from __future__ import annotations

import bisect
import datetime
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w3_gate_lib import SD_L1, SD_L2, SIM, THR_L1, pwl
from _w3_universe_builder import BROK_PQ, HN_PQ, ZSXQ_STK_PQ, query_kpl_act5_mon5
import fast_20cm_ranglu_today as f20


def build_l2_l1_aux_stores(st: dict[str, Any]) -> dict[str, Any]:
    """Preload 5Y ZSXQ stock, C2 (fund_same_chg/hn/brok), wave250, mcap_pct, 10cm CB, and seesaw-lead."""
    sf = st["sf"]
    all_dts = st["all_dts"]
    d2i = {d: i for i, d in enumerate(all_dts)}

    # 1. Pre-compute 20cm wave250, mcap_pct_20cm, ret3, amt20
    s20 = sf[sf["mkt"] == "20cm"].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    s20["mcap_pct_20cm"] = s20.groupby("date")["real_free_mcap_yi"].rank(pct=True).fillna(0.5)
    g20 = s20.groupby("code6", sort=False)
    s20["ret3"] = s20["close"] / g20["close"].shift(3) - 1.0
    s20["amt20"] = g20["amt_yi"].rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    s20["hi250"] = g20["close"].rolling(250, min_periods=1).max().reset_index(level=0, drop=True)
    s20["lo250"] = g20["close"].rolling(250, min_periods=1).min().reset_index(level=0, drop=True)
    s20["wave250"] = np.where(s20["lo250"] > 0, s20["hi250"] / s20["lo250"] - 1.0, 0.0)
    s20_lu = {
        (r.date, r.code6): (float(r.mcap_pct_20cm), float(r.ret3) if pd.notna(r.ret3) else 0.0, float(r.amt20 or 1.0), float(r.wave250 or 0.0))
        for r in s20[["date", "code6", "mcap_pct_20cm", "ret3", "amt20", "wave250"]].itertuples(index=False)
    }

    # 2. 10cm cross-board & 20cm plate rank per sig_date
    ns = sf[~sf["is_st"].eq(True)].copy()
    ns["kpl_plate"] = [st["kpl_dt_stk"].get(d, {}).get(c, "") for d, c in zip(ns["date"], ns["code6"])]
    cb10: dict[tuple[str, str], tuple[float, float, float]] = {}
    ns10_kp = ns[(ns["mkt"] != "20cm") & (ns["kpl_plate"] != "") & ns["is_zt"].eq(True)]
    for (dt_s, pn), grp in ns10_kp.groupby(["date", "kpl_plate"], sort=False):
        c2p = float((grp["streak"].fillna(0) >= 2).sum())
        sm = float(grp["seal_ratio"].fillna(0.0).mean())
        mx_st = float(grp["streak"].fillna(0).max())
        cb10[(dt_s, pn)] = (c2p, sm, mx_st)

    # 20cm plate zt count & amt rank
    ns20_kp = ns[(ns["mkt"] == "20cm") & (ns["kpl_plate"] != "")].copy()
    p_zt_cnt: dict[tuple[str, str], float] = {}
    p_amt_rk: dict[tuple[str, str, str], int] = {}
    for (dt_s, pn), grp in ns20_kp.groupby(["date", "kpl_plate"], sort=False):
        p_zt_cnt[(dt_s, pn)] = float(grp["is_zt"].eq(True).sum())
        items = sorted(zip((-grp["amt_yi"].fillna(0.0)).tolist(), grp["code6"].tolist()))
        for rk_i, (_, c6_i) in enumerate(items, 1):
            p_amt_rk[(dt_s, pn, c6_i)] = rk_i

    # 3. Seesaw-Lead 5Y: Top50 share Q70 + HS300 ret + SW2 4d leaders
    tot_amt = ns.groupby("date")["amt_yi"].sum()
    top50_amt = ns.sort_values(["date", "amt_yi"], ascending=[True, False]).groupby("date").head(50).groupby("date")["amt_yi"].sum()
    t50_sh = (top50_amt / tot_amt.replace(0.0, np.nan)).reindex(all_dts)
    q70 = t50_sh.rolling(120, min_periods=30).quantile(0.70)
    c3_map = st["c3_map"]
    c3_dts = sorted(c3_map.keys())
    c3_ret = {c3_dts[i]: c3_map[c3_dts[i]] / c3_map[c3_dts[i - 1]] - 1.0 for i in range(1, len(c3_dts)) if c3_map[c3_dts[i - 1]] > 0}
    quad1_map = {d: bool(pd.notna(t50_sh.loc[d]) and pd.notna(q70.loc[d]) and (t50_sh.loc[d] >= q70.loc[d]) and (c3_ret.get(d, 0.0) > 0.0)) for d in all_dts}

    sf_s = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sf_s["di"] = sf_s["date"].map(d2i)
    gs = sf_s.groupby("code6", sort=False)
    sf_s["di3"] = sf_s["di"] - gs["di"].shift(3)
    sf_s["amt4"] = gs["amt_yi"].rolling(4).mean().reset_index(level=0, drop=True)
    sf_s["log1p"] = np.log1p(sf_s["ret"].clip(lower=-0.99))
    sf_s["ret4"] = np.expm1(gs["log1p"].rolling(4).sum().reset_index(level=0, drop=True))
    sf_s["min_r"] = gs["ret"].rolling(4).min().reset_index(level=0, drop=True)
    sf_s["max_stk"] = gs["streak"].rolling(4).max().reset_index(level=0, drop=True)
    sf_s["yang4"] = (sf_s["close"] > sf_s["open"]).astype(np.int8).groupby(sf_s["code6"]).rolling(4).sum().reset_index(level=0, drop=True)
    v4 = sf_s[sf_s["di3"] == 3].copy()
    v4["med4"] = v4.groupby("date")["ret4"].transform("median")
    v4["is_lead"] = (
        (~v4["is_st"].eq(True)) & (v4["float_mv_yi"] >= 60.0) & (v4["amt4"] >= 4.0)
        & (v4["ret4"] >= 0.06) & ((v4["ret4"] - v4["med4"]) >= 0.06)
        & (v4["min_r"] > -0.055) & (v4["max_stk"] <= 2) & (v4["yang4"] >= 3)
    )
    v4["sw2"] = v4["code6"].map(st["sw2_static"])
    sw_leads = v4.dropna(subset=["sw2"]).groupby(["date", "sw2"])["is_lead"].sum().astype(int).to_dict()

    # 4. ZSXQ stock 60d solid + C2 tables
    zs = pq.read_table(ZSXQ_STK_PQ, columns=["trade_date", "code6", "eod_indep_cnt", "eod_repeat_ratio"]).to_pandas()
    zs["dt"] = zs["trade_date"].astype(str).str[:10]
    zs["c6"] = zs["code6"].astype(str).str.zfill(6)
    zs["sol"] = ((zs["eod_indep_cnt"].fillna(0) >= 1) & (zs["eod_repeat_ratio"].fillna(1.0) <= 0.5)).astype(int)
    zs = zs[zs["sol"] > 0].sort_values(["c6", "dt"])
    zs_by_c6 = {c6: g["dt"].tolist() for c6, g in zs.groupby("c6", sort=False)}
    col_set = f20._load_zsxq_collision_set()

    hn = pd.read_parquet(HN_PQ, columns=["code6", "pit_avail_date", "end_date", "holder_num_chg_pct"])
    hn["c6"] = hn["code6"].astype(str).str[-6:].str.zfill(6)
    hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
    hn["ed"] = hn["end_date"].astype(str).str[:10]
    hn_by_c6 = {c6: g.sort_values(["ed", "av"]) for c6, g in hn.groupby("c6", sort=False)}

    br = pd.read_parquet(BROK_PQ, columns=["publish_date", "code", "org_name"])
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str[-6:].str.zfill(6)
    br["pd"] = br["publish_date"].astype(str).str[:10]
    br_by_c6 = {c6: (g["pd"].to_numpy(), g["org_name"].astype(str).to_numpy()) for c6, g in br.groupby("c6", sort=False)}

    return {
        "s20_lu": s20_lu, "cb10": cb10, "p_zt_cnt": p_zt_cnt, "p_amt_rk": p_amt_rk,
        "quad1_map": quad1_map, "sw_leads": sw_leads, "zs_by_c6": zs_by_c6, "col_set": col_set,
        "hn_by_c6": hn_by_c6, "br_by_c6": br_by_c6,
    }


def score_l2_row(st: dict[str, Any], aux: dict[str, Any], r: Any) -> dict[str, Any]:
    """Compute exact live L2 score (with S4.5 rk_slope and T9a w_us_bear=0) + C2 fields."""
    sd, bd, c6 = str(r.sig_date), str(r.buy_date), str(r.code6).zfill(6)
    op = float(r.open_ret)
    inst = float(r.inst_net_yi)
    _z60 = getattr(r, "p_zt_cnt_60d", getattr(r, "p_zt60", 0.0))
    zt60 = 0.0 if _z60 is None or pd.isna(_z60) else float(_z60)
    m_pct, _, _, w250 = aux["s20_lu"].get((sd, c6), (0.5, 0.0, 1.0, 0.0))
    pn, act5, mon5, spb, msg20 = query_kpl_act5_mon5(st, sd, c6)
    p_zt = aux["p_zt_cnt"].get((sd, pn), 0.0) if pn else 0.0
    amt_rk = aux["p_amt_rk"].get((sd, pn, c6), 99) if pn else 99
    rk_wt = 1.0 if amt_rk == 1 else (0.6 if amt_rk == 2 else 0.3)

    # ZSXQ 60d solid (strict <= sd, >=2025-02-13 live)
    zr60 = 0.0
    if bd >= "2025-02-13" and c6 not in aux["col_set"]:
        dts_z = aux["zs_by_c6"].get(c6, [])
        if dts_z:
            lo95 = (datetime.date.fromisoformat(sd) - datetime.timedelta(days=95)).isoformat()
            zr60 = float(bisect.bisect_right(dts_z, sd) - bisect.bisect_left(dts_z, lo95))

    has_z = (bd >= "2025-02-13") and bool(pn)
    sc_b = (5.0 * float(pwl(mon5, [-0.025, 0.0, 0.015], [-1.0, -0.1, 0.85])) - (2.0 if spb else 0.0)) if has_z else 0.0
    if has_z and msg20 <= 1.0 and op > 0.01:
        sc_b -= 2.0
    sc_c = -3.5 * float(pwl(m_pct, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0])) + float(pwl(op, [-0.06, -0.02, 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5]))
    sc_d = (
        2.5 * (0.6 * float(pwl(zt60, [0.0, 1.0, 3.0], [0.0, 0.4, 1.0])) + 0.4 * float(pwl(w250, [0.15, 0.45, 1.0], [0.0, 0.5, 1.0])))
        + 3.0 * float(pwl(p_zt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0])) * rk_wt
        + 2.0 * float(pwl(inst, [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0]))
        + (3.5 * float(pwl(zr60, [0.0, 3.0, 10.0], [0.0, 0.5, 1.0])) * float(pwl(m_pct, [0.0, 0.25, 0.60, 0.90], [0.0, 0.5, 1.0, 1.1])) if bd >= "2025-02-13" else 0.0)
    )
    score_l2 = sc_b + sc_c + sc_d
    base_sc = 70.0 + (score_l2 - 4.5) / SD_L2 * 10.0 + 0.5
    s_rel = float(pwl(act5, [0.0, 1.0, 2.5, 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0]))
    s_flw = float(pwl(mon5, [-0.02, 0.0, 0.015], [-0.8, 0.0, 1.0]))
    d_p1 = 2.2 * (0.65 * s_rel + 0.35 * s_flw)
    c2p, sm, _ = aux["cb10"].get((sd, pn), (0.0, 0.0, 0.0)) if pn else (0.0, 0.0, 0.0)
    d_p2 = 2.2 * (0.7 * float(pwl(c2p, [0.0, 1.0, 3.0, 6.0], [-0.6, 0.6, 1.0, 1.2])) + 0.3 * float(pwl(sm, [0.0, 0.15, 0.40], [-0.2, 0.5, 1.0])))

    # Fund 4Y & Top50 PM
    yr4 = f"{int(bd[:4]) - 4}{bd[4:]}"
    f4, pm4 = 0.0, 0.0
    gf = st["fh_by_c6"].get(c6)
    if gf is not None and not gf.empty:
        sub = gf[(gf["av"] < bd) & (gf["rpt"] >= yr4)]
        if not sub.empty:
            f4 = float((sub.drop_duplicates("rpt", keep="last")["fund_cnt"].fillna(0) >= 2).sum())
    gt = st["t50_by_c6"].get(c6)
    if gt is not None and not gt.empty:
        sub = gt[(gt["av"] < bd) & (gt["rpt"] >= yr4)]
        if not sub.empty:
            pm4 = float((sub.drop_duplicates("rpt", keep="last")["n_top_pm_hold"].fillna(0) >= 1).sum())
    d_p3a = 2.5 * (0.7 * float(pwl(pm4, [0.0, 1.0, 2.0, 5.0, 10.0], [-0.8, -0.3, 0.8, 1.2, 1.4])) + 0.3 * float(pwl(f4, [0.0, 2.0, 6.0, 12.0], [-1.2, 0.0, 0.5, 0.8]))) * float(pwl(zr60, [0.0, 3.0, 10.0], [0.4, 0.9, 1.2])) * (0.6 + 0.6 * m_pct)

    d_q1 = 6.0 if aux["quad1_map"].get(sd, False) else 0.0
    sw2_c = st["sw2_static"].get(c6, "")
    sl_cnt = aux["sw_leads"].get((sd, sw2_c), 0) if sw2_c else -1
    d_nl = -6.0 if sl_cnt == 0 else 0.0
    sc_pre = round(base_sc + d_p1 + d_p2 + d_p3a + d_q1 + d_nl, 4)

    # C2 metrics (strictly av <= sd)
    f_same = 0.0
    if gf is not None and not gf.empty:
        sub = gf[gf["av"] <= sd]
        if not sub.empty:
            lat = sub.iloc[-1]
            prev = sub[(sub["is_full"] == lat["is_full"]) & (sub["rpt"] < lat["rpt"])]
            if not prev.empty and pd.notna(lat["fund_cnt"]) and pd.notna(prev.iloc[-1]["fund_cnt"]):
                f_same = float(lat["fund_cnt"]) - float(prev.iloc[-1]["fund_cnt"])
    hn_chg = 0.0
    gh = aux["hn_by_c6"].get(c6)
    if gh is not None and not gh.empty:
        sub = gh[gh["av"] <= sd]
        if not sub.empty and pd.notna(sub.iloc[-1]["holder_num_chg_pct"]):
            hn_chg = float(sub.iloc[-1]["holder_num_chg_pct"])
    brok90 = 0
    gb = aux["br_by_c6"].get(c6)
    if gb is not None:
        pds, orgs = gb
        lo90 = (datetime.date.fromisoformat(sd) - datetime.timedelta(days=90)).isoformat()
        m = (pds >= lo90) & (pds <= sd)
        if m.any():
            brok90 = int(len(set(orgs[m])))

    c2_el = (hn_chg >= 10.0) or (brok90 >= 2)
    sc_out = round(max(70.01, sc_pre - 5.0), 4) if (sc_pre >= 70.0 and c2_el) else sc_pre
    return {
        "score_pre_c2": sc_pre,
        "score": sc_out,
        "fund_same_chg": f_same,
        "hn_chg_pct": hn_chg,
        "brok_orgs90": brok90,
        "l2_c2_yield_elig": bool(c2_el),
        "c2_yield_pen": -5.0 if (sc_pre >= 70.0 and c2_el) else 0.0,
        "l2_tiebreak_bonus": 0.0,
    }
