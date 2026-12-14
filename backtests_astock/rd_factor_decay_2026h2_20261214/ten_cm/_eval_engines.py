#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_eval_engines.py — Exact S4.5 standalone single-slot evaluators for all 5 10cm strategies."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _decay_common as dc  # noqa: E402
import _w2a_common as wc  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402


def _slot_and_mtm(rows: list[dict], strat: str, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    if strat == "1to2":
        rows.sort(key=lambda r: (r["dt"], -(r["_sc_use"] + r.get("sv_off", 0.0)), r["c6"]))
    elif strat == "2to3":
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], -float(r["open_pct"]), -float(r["plate_sz"]), r["c6"]))
    elif strat == "3to4":
        rows.sort(key=lambda r: (r["dt"], int(r["buy_hhmm"]), -(r["_sc_use"] * 10.0 + float(r.get("prio_tie", 0.0)) * 0.1), r["c6"]))
    elif strat == "shigh":
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), r["c6"]))
    else:
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["c6"]))

    taken, fdt, fhh, fop = [], "", 0, False
    for r in rows:
        bd, bh = r["dt"], int(r["buy_hhmm"])
        if strat == "1to2":
            can = (not fdt) or (bd > fdt) or (bd == fdt and fop)
        elif strat in ("2to3", "3to4"):
            can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh)
        else:
            can = (not fdt) or (bd > fdt)
        if not can:
            continue
        if bool(r.get("is_untrig", False)):
            fdt, fhh, fop = r["exit_dt"], int(r["exit_hhmm"]), False
            continue
        taken.append(r)
        fdt, fhh, fop = r["exit_dt"], int(r["exit_hhmm"]), bool(r.get("exit_at_open", False))

    m80 = np.ones(T, dtype=np.float64)
    for r in taken:
        pairs = r["mtm_pairs_030"]
        if isinstance(pairs, str):
            pairs = json.loads(pairs)
        r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
        rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
        vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for ki, (ti, mv) in enumerate(vp):
            m80[ti] *= (mv * rat if ki == len(vp) - 1 else mv)
    tdf = pd.DataFrame(taken) if taken else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use"])
    dr80 = m80 - 1.0
    ev = dc.eval_windows_from_daily(tdf, dr80, cal, c300)
    ev["_picked"] = tdf
    ev["_dr80"] = dr80
    return ev


def eval_1to2(
    d12: dict[str, Any], s42: dict, p_trib: dict, cal: list[str], c300: np.ndarray,
    sc_h: np.ndarray, sp_h: np.ndarray, nt3_h: np.ndarray,
    sc_t: np.ndarray, sp_t: np.ndarray, nt3_t: np.ndarray,
    flags: dict | None = None, thr_off: float = 0.0,
) -> dict[str, Any]:
    flags = flags or {}
    hf, tf = d12["df_h"], d12["df_tf"]
    wk = (hf["gap_days"] >= 3).to_numpy(bool)
    c_ok = hf["common_ok"].to_numpy(bool)
    o_win = hf["open_in_win"].to_numpy(bool)
    p_tight = np.ones(len(hf), dtype=bool) if flags.get("no_tight") else (hf["d1_seal_tightness"] >= 37.0).to_numpy(bool)
    l1 = np.ones(len(hf), dtype=bool) if flags.get("no_l1") else hf["pass_l1"].to_numpy(bool)
    l2 = np.ones(len(hf), dtype=bool) if flags.get("no_l2") else hf["pass_l2"].to_numpy(bool)
    l3 = np.ones(len(hf), dtype=bool) if flags.get("no_l3") else hf["pass_l3"].to_numpy(bool)
    nd = np.ones(len(hf), dtype=bool) if flags.get("no_nd") else hf["pass_nd"].to_numpy(bool)
    ac = hf["pass_ac"].to_numpy(bool)
    w1 = np.ones(len(hf), dtype=bool) if flags.get("no_w1") else (~hf["w1_veto_a18"].to_numpy(bool))
    thr = hf["thr_vec"].to_numpy(float) + thr_off

    m_t1 = c_ok & o_win & (sp_h >= 45.0) & (sc_h >= thr) & l1 & l2 & l3 & nd & ac & p_tight & w1
    m_t2 = np.zeros(len(hf), dtype=bool) if flags.get("no_t2") else (
        c_ok & (hf["p_sz"].to_numpy() == 1)
        & (hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"] | hf["notice_hard"] | hf["is_ma"]).to_numpy(bool)
        & hf["d2_o_pct"].between(0.035, 0.078).to_numpy(bool) & (hf["buyable_mkt_open_rk"].to_numpy() <= 3)
        & (hf["d1_seal_tightness"].to_numpy() >= 15.0) & ((hf["f_dd20_d0"].to_numpy() <= 0.88) | (hf["clean_brk60"].to_numpy() == 1))
        & l2 & p_tight & w1
    )
    mmon = np.zeros(len(hf), dtype=bool) if flags.get("no_mon") else (
        c_ok & wk & hf["d2_o_pct"].between(0.015, 0.090).to_numpy(bool) & (sp_h >= 38.0) & (sc_h >= thr)
        & l1 & l2 & l3 & nd & ac & p_tight & w1
    )
    cat_ok = (hf["notice_hard"] | hf["is_ma"] | hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy(bool)
    fb_dom = np.zeros(len(hf), dtype=bool) if flags.get("no_fbdom") else (
        c_ok & o_win & l1 & l2 & l3 & nd & ac & p_tight & w1
        & np.isin(hf["rk_theme"].fillna(99).to_numpy(), [2, 3]) & (hf["f_auc_rk_bon"].to_numpy() == 35.0)
        & (hf["xq_pre_d2"].to_numpy() < 4) & (hf["f_pos20_d0"].fillna(0.5).to_numpy() <= 0.40) & cat_ok
        & (hf["lhb_lh_cnt_d1"].to_numpy() == 0) & (hf["surf_yz_d1"].to_numpy() != 1) & (nt3_h >= 295.0)
    )
    tot_v18 = m_t1 | m_t2 | (mmon & (~(m_t1 | m_t2)))
    tot_v19 = tot_v18 | fb_dom
    sv = np.where(m_t1 | m_t2, sc_h + 1000.0, np.where(mmon, sc_h, sc_h + 500.0))

    if flags.get("no_struct"):
        pass_h = tot_v19
    else:
        if "_struct_static" not in d12:
            vp = hf[(hf["plate"] != "其他") & hf["pass_l1"]]
            pg = vp.groupby(["d2_dt", "plate"], as_index=False).agg(p_sz_max=("p_sz", "max"), p_theme_med=("s_prior_dual", "median"))
            pg_m = pg[pg["p_sz_max"] >= 2].copy()
            pg_m["rk_theme"] = pg_m.groupby("d2_dt")["p_theme_med"].rank(ascending=False, method="min")
            dt1 = pg_m[pg_m["rk_theme"] == 1].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
            dt2 = pg_m[pg_m["rk_theme"] == 2].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
            dt3 = pg_m[pg_m["rk_theme"] == 3].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
            dom_p, mel_d = {}, set()
            for dd in sorted(dt1.index):
                r1 = dt1.loc[dd]; r2 = dt2.loc[dd] if dd in dt2.index else None; r3 = dt3.loc[dd] if dd in dt3.index else None
                m1, m2 = float(r1["p_theme_med"]), float(r2["p_theme_med"]) if r2 is not None else 0.0
                s1, s2 = int(r1["p_sz_max"]), int(r2["p_sz_max"]) if r2 is not None else 1
                if ((m1 - m2) >= 20.0) or ((s1 >= 6) and (s1 / max(1, s2) >= 2.0)):
                    dom_p[dd] = str(r1["plate"])
                if r1 is not None and r2 is not None and r3 is not None and (m1 - float(r3["p_theme_med"])) <= 15.0 and max(s1, s2, int(r3["p_sz_max"])) <= 5 and min(s1, s2, int(r3["p_sz_max"])) >= 2:
                    mel_d.add(dd)
            d12["_struct_static"] = (dom_p, mel_d)
        dom_p, mel_d = d12["_struct_static"]
        v18_pl = hf.loc[tot_v18].groupby("d2_dt")["plate"].apply(set).to_dict()
        dom_nd = {dd for dd, dp in dom_p.items() if dp not in v18_pl.get(dd, ())}
        tmp = hf.loc[tot_v19, ["d2_dt", "rk_theme"]].copy(); tmp["_sv"] = sv[tot_v19]
        bad_dts = {d for d, g in tmp.groupby("d2_dt") if (g["rk_theme"] == 1).any() and pd.notna(g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"]) and g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] >= 4}
        dom_blk = hf["d2_dt"].isin(dom_nd).to_numpy() & (hf["rk_theme"].to_numpy() == 3)
        mel_blk = hf["d2_dt"].isin(mel_d).to_numpy() & (~((hf["buyable_mkt_open_rk"].to_numpy() <= 2) | hf["notice_hard"].to_numpy() | hf["is_ma"].to_numpy()))
        pass_h = tot_v19 & (~hf["d2_dt"].isin(bad_dts)).to_numpy() & (~dom_blk) & (~mel_blk)

    sub_h = hf.loc[pass_h].copy()
    sub_h["plate_out"] = sub_h["plate"]; sub_h["sc_out"] = sc_h[pass_h]; sub_h["sc_sim"] = sc_h[pass_h]; sub_h["sv_off"] = sv[pass_h] - sc_h[pass_h]
    df_hs = s9b._sim_1to2_hist_rows(sub_h, d12["inv12"], s42, d12["h_cache"])

    c_ok_t, o_ok_t, is_m_t = tf["common_ok"].to_numpy(bool), tf["o_ok"].to_numpy(bool), tf["is_monday"].to_numpy(bool)
    pt_t = np.ones(len(tf), dtype=bool) if flags.get("no_tight") else tf["p_tight"].to_numpy(bool)
    l1_t = np.ones(len(tf), dtype=bool) if flags.get("no_l1") else tf["pass_l1"].to_numpy(bool)
    l2_t = np.ones(len(tf), dtype=bool) if flags.get("no_l2") else tf["pass_l2"].to_numpy(bool)
    l3_t = np.ones(len(tf), dtype=bool) if flags.get("no_l3") else tf["pass_l3"].to_numpy(bool)
    nd_t = np.ones(len(tf), dtype=bool) if flags.get("no_nd") else tf["pass_nd"].to_numpy(bool)
    w1_t = np.ones(len(tf), dtype=bool) if flags.get("no_w1") else (~tf["w1_veto_a18"].to_numpy(bool))
    pur_t = c_ok_t & l1_t & l2_t & tf["pass_ac"].to_numpy(bool) & pt_t & w1_t
    thr_t = tf["thr_vec"].to_numpy(float) + thr_off
    mt1_t = pur_t & o_ok_t & l3_t & nd_t & (sp_t >= 45.0) & (sc_t >= thr_t)
    cat_t = (tf["notice_hard"] | tf["is_ma"] | tf["is_pioneer_word"] | tf["has_new_term"] | tf["own_new"]).to_numpy(bool)
    mt2_t = c_ok_t & (tf["p_sz"] == 1).to_numpy(bool) & cat_t & tf["open_pct"].between(0.035, 0.078).to_numpy(bool) & (tf["mkt_open_rk"] <= 3).to_numpy(bool) & l2_t & pt_t & w1_t & ((tf["dd20_d0"] <= 0.88) | tf["clean_brk60"]).to_numpy(bool)
    mm_t = mt1_t | (np.zeros(len(tf), dtype=bool) if flags.get("no_t2") else mt2_t)
    mmon_t = np.zeros(len(tf), dtype=bool) if flags.get("no_mon") else (pur_t & is_m_t & tf["open_pct"].between(0.015, 0.090).to_numpy(bool) & l3_t & nd_t & (sp_t >= 38.0) & (sc_t >= thr_t))
    v18_t = mm_t | mmon_t
    fb_t = np.zeros(len(tf), dtype=bool) if flags.get("no_fbdom") else (
        (~v18_t) & pur_t & o_ok_t & l3_t & nd_t & tf["rk_theme"].isin([2, 3]).to_numpy(bool) & (tf["true_buy_rk"] == 1).to_numpy(bool)
        & (tf["xq_pre"] < 4) & (tf["pos20_d0"] <= 0.40) & cat_t & (~tf["lhb_bad_seat"].to_numpy(bool)) & (nt3_t >= 295.0)
    )
    tot_t = v18_t | fb_t
    sv_t = np.where(mm_t, sc_t + 1000.0, np.where(v18_t, sc_t, sc_t - 500.0))
    if not flags.get("no_struct") and tot_t.any():
        st_s = tf.loc[tot_t, ["dt", "rk_theme", "plate", "ts_dom_t1", "ts_dom_plate", "ts_melee", "mkt_open_rk", "notice_hard", "is_ma"]].copy()
        st_s["_sv"] = sv_t[tot_t]
        bad_t = {d for d, g in st_s.groupby("dt") if (g["rk_theme"] == 1).any() and 4 <= g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] < 99}
        tot_t &= (~tf["dt"].isin(bad_t)).to_numpy()
        for d_u, grp in tf[tot_t].groupby("dt"):
            if bool(grp["ts_dom_t1"].iloc[0]) and not (tf.loc[tot_t & (tf["dt"] == d_u) & v18_t, "plate"] == str(grp["ts_dom_plate"].iloc[0])).any():
                tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["rk_theme"] == 3).to_numpy())
            if bool(grp["ts_melee"].iloc[0]):
                tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["mkt_open_rk"].to_numpy() > 2) & (~tf["notice_hard"].to_numpy()) & (~tf["is_ma"].to_numpy()))

    sub_t = tf.loc[tot_t].copy()
    sub_t["plate_out"] = sub_t["plate"]; sub_t["sc_out"] = sc_t[tot_t]; sub_t["sc_sim"] = sc_t[tot_t]
    sub_t["sv_off"] = sv_t[tot_t] - sc_t[tot_t]; sub_t["open_lead_kpl"] = sub_t["open_lead"]
    csim = spl._build_tf_sim_context(p_trib, set(sub_t["c6"])) if not sub_t.empty else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    df_ts = s9b._sim_1to2_tf_rows(sub_t, p_trib, d12["tf30_12"], d12["tf80_12"], csim, d12["tf_cache"])
    df_all = pd.concat([df_hs, df_ts], ignore_index=True) if (not df_hs.empty or not df_ts.empty) else pd.DataFrame()
    rows = df_all.to_dict("records") if not df_all.empty else []
    return _slot_and_mtm(rows, "1to2", cal, c300)


def eval_2to3(
    p23: dict[str, Any], cal: list[str], c300: np.ndarray,
    sc_h: np.ndarray, sc_t: np.ndarray,
    open_lo: float = -0.065, open_hi: float = 0.025, psz_max: int = 15, sv_max: int = 20,
    thr: float = 90.0, use_w1: bool = True,
) -> dict[str, Any]:
    parts = []
    for is_tf, df, sc_v in [(False, p23["df_h"], sc_h), (True, p23["df_tf"], sc_t)]:
        m = (
            df["open_pct"].between(open_lo, open_hi).to_numpy(bool)
            & (df["plate_sz"].to_numpy(int) < psz_max)
            & (sc_v >= thr) & df["net_ret_080"].notna().to_numpy(bool)
        )
        if use_w1:
            m &= (~df["w1_veto_a18"].to_numpy(bool))
        if is_tf:
            m &= df["core_gate"].fillna(False).to_numpy(bool)
        if sv_max < 999:
            m &= ~((df["dt"].astype(str).to_numpy() >= "2025-01-01") & (df["sv_org_60d"].fillna(0).to_numpy(int) >= sv_max))
        if m.any():
            sub = df.loc[m, ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "open_pct", "plate_sz", "net_ret_030", "net_ret_080", "mtm_pairs_030"]].copy()
            sub["_sc_use"] = sc_v[m]
            sub["exit_at_open"] = False
            parts.append(sub)
    df_all = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    rows = df_all.to_dict("records") if not df_all.empty else []
    return _slot_and_mtm(rows, "2to3", cal, c300)


def eval_3to4(
    p34: dict[str, Any], cal: list[str], c300: np.ndarray, sc: np.ndarray,
    thr: float = 90.0, use_bmask: bool = True, use_w1: bool = True,
) -> dict[str, Any]:
    df = p34["df_all"]
    m = df["can_buy"].to_numpy(bool) & (sc >= thr)
    if use_bmask:
        m &= df["bmask"].to_numpy(bool)
    if use_w1:
        m &= (~df["w1_veto_a18"].to_numpy(bool))
    sub = df.loc[m, ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "prio_tie", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open"]].copy()
    sub["_sc_use"] = sc[m]
    rows = sub.to_dict("records") if not sub.empty else []
    return _slot_and_mtm(rows, "3to4", cal, c300)


def eval_4to5(
    p45: dict[str, Any], cal: list[str], c300: np.ndarray, sc: np.ndarray,
    thr: float = 114.0, use_base_pool: bool = True, use_w1: bool = True,
) -> dict[str, Any]:
    df = p45["df_all"]
    m = df["can_buy"].to_numpy(bool) & (sc >= thr)
    if use_base_pool:
        m &= df["in_base_pool"].fillna(False).to_numpy(bool)
    if use_w1:
        m &= (~df["w1_veto_a18"].to_numpy(bool))
    sub = df.loc[m, ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open"]].copy()
    sub["_sc_use"] = sc[m]
    rows = sub.to_dict("records") if not sub.empty else []
    return _slot_and_mtm(rows, "4to5", cal, c300)


def eval_shigh(
    psh: dict[str, Any], cal: list[str], c300: np.ndarray, sc_pre: np.ndarray,
    flags: dict | None = None, thr: float = 88.0,
) -> dict[str, Any]:
    flags = flags or {}
    d = psh["df_all"]
    sc = sc_pre.copy()
    if not flags.get("no_sweet"):
        sc = np.where((sc >= thr) & d["in_pion_sweet"].fillna(False).to_numpy(bool), sc + 6.0, sc)
    op2 = d["op2"].to_numpy(float)
    veto = (~d["sim_ok"].fillna(False).to_numpy(bool)) | (op2 > 0.045) | (op2 < -0.065)
    if not flags.get("no_sreg"):
        veto |= d["s_reg"].fillna(False).to_numpy(bool)
    if not flags.get("no_tox"):
        veto |= d["tox"].fillna(False).to_numpy(bool)
    if not flags.get("no_exreg5"):
        veto |= d["ex_reg5"].fillna(0).to_numpy(float) >= 2
    if not flags.get("no_lh1"):
        veto |= d["lh1"].fillna(0).to_numpy(float) >= 3
    if not flags.get("no_us"):
        veto |= d["us_drop_veto"].fillna(False).to_numpy(bool)
    if not flags.get("no_early"):
        veto |= d["early_launch_veto"].fillna(False).to_numpy(bool)
    if not flags.get("no_d1to"):
        veto |= d["d1_to"].fillna(0).to_numpy(float) > 35.0
    if flags.get("pre_w1", True):
        # CB_thresh5_preW1: track CB on pre-W1 signal stream, then apply W1_A18
        sel = d.loc[(~veto) & (sc >= thr)].copy()
        sel["_sc_use"] = sc[(~veto) & (sc >= thr)]
    else:
        veto |= d["w1_veto_a18"].to_numpy(bool)
        sel = d.loc[(~veto) & (sc >= thr)].copy()
        sel["_sc_use"] = sc[(~veto) & (sc >= thr)]

    sel = sel.sort_values(["buy_date", "_sc_use", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    kept, cur_ed, cur_eh, cl, sk = [], "", 0, 0, False
    use_cb = not flags.get("no_cb")
    for r in sel.to_dict("records"):
        bd, bh = str(r["buy_date"])[:10], int(r["buy_hhmm"])
        if cur_ed and ((bd < cur_ed) or (bd == cur_ed and bh <= cur_eh)):
            continue
        if bool(r.get("is_untrig", False)):
            if flags.get("no_w1") or (not bool(r["w1_veto_a18"])):
                kept.append({"dt": bd, "exit_dt": str(r["exit_date"])[:10], "buy_hhmm": bh, "exit_hhmm": int(r["exit_hhmm"]),
                             "c6": str(r["code6"]).zfill(6), "name": str(r["name"]), "_sc_use": float(r["_sc_use"]),
                             "tie_amt_bps": float(r.get("tie_amt_bps", 0.0)), "is_untrig": True,
                             "net_ret_030": 0.0, "net_ret_080": 0.0, "mtm_pairs_030": [], "exit_at_open": False})
            cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
            continue
        nr = float(r["net_ret_080"])
        if use_cb and sk:
            cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
            if nr > 0.0:
                sk, cl = False, 0
            continue
        cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
        if use_cb:
            if nr < -0.05:
                cl += 1
                if cl >= 2:
                    sk = True
            elif nr > 0.0:
                cl = 0
        if flags.get("no_w1") or (not bool(r["w1_veto_a18"])):
            kept.append({"dt": bd, "exit_dt": str(r["exit_date"])[:10], "buy_hhmm": bh, "exit_hhmm": int(r["exit_hhmm"]),
                         "c6": str(r["code6"]).zfill(6), "name": str(r["name"]), "_sc_use": float(r["_sc_use"]),
                         "tie_amt_bps": float(r.get("tie_amt_bps", 0.0)), "is_untrig": False,
                         "net_ret_030": float(r["net_ret_030"]), "net_ret_080": nr, "mtm_pairs_030": r["mtm_030"], "exit_at_open": False})
    return _slot_and_mtm(kept, "shigh", cal, c300)
