#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_lo_factor_ablation.py — Exhaustive Leave-One-Factor-Out ablation across all 4 10cm ladders."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import _w2a_common as wc  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, AUDIT_DIR, load_daily_ashare  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402


def _flatten_ev(strat: str, factor: str, ev: dict[str, Any], base_tdf: pd.DataFrame | None = None) -> dict[str, Any]:
    row = {"strategy": strat, "variant": factor}
    for ep, _, _ in wc.EPOCHS:
        m = ev[ep]
        short = {"P1_21_24": "21_24", "P2_2025": "25", "P3_26_01_09": "26a", "P4_26_1015": "26b", "P5_26_ALL": "26", "P6_5Y": "5Y"}[ep]
        for k in ("n", "wr80", "avg80", "nav80", "nav30", "ex300_80", "ex300_pp", "ex3_avg80", "ex3_x80", "mdd80", "cal80", "plr80", "top1_n", "top1_x80"):
            if short in ("21_24", "25", "26a", "26b") and k in ("nav30", "ex300_80", "cal80", "plr80", "top1_n", "top1_x80", "ex3_avg80"):
                continue
            row[f"{short}_{k}"] = m[k]
    if base_tdf is not None:
        bk = set(zip(base_tdf["dt"], base_tdf["c6"])) if not base_tdf.empty else set()
        pk = ev["_picked"]
        vk = set(zip(pk["dt"], pk["c6"])) if not pk.empty else set()
        row["drop_n"] = len(bk - vk)
        row["add_n"] = len(vk - bk)
    else:
        row["drop_n"] = 0
        row["add_n"] = 0
    return row


def eval_1to2_variant(
    d12: dict, s42: dict, p_trib: dict, tf30: dict, tf80: dict,
    sc_h: np.ndarray, sp_h: np.ndarray, nt3_h: np.ndarray,
    sc_t: np.ndarray, sp_t: np.ndarray, nt3_t: np.ndarray,
    flags: dict | None = None,
) -> dict[str, Any]:
    """Re-evaluate 1to2 selection across full 5Y+TF candidate universe and simulate any new hits."""
    flags = flags or {}
    hf, tf = d12["df_h"], d12["df_tf"]
    wk = (hf["gap_days"] >= 3).to_numpy()
    c_ok = hf["common_ok"].to_numpy()
    o_win = hf["open_in_win"].to_numpy()
    p_tight = np.ones(len(hf), dtype=bool) if flags.get("no_tight") else (hf["d1_seal_tightness"] >= 37.0).to_numpy()
    l1 = np.ones(len(hf), dtype=bool) if flags.get("no_l1") else hf["pass_l1"].to_numpy()
    l2 = np.ones(len(hf), dtype=bool) if flags.get("no_l2") else hf["pass_l2"].to_numpy()
    l3 = np.ones(len(hf), dtype=bool) if flags.get("no_l3") else hf["pass_l3"].to_numpy()
    nd = np.ones(len(hf), dtype=bool) if flags.get("no_nd") else hf["pass_nd"].to_numpy()
    ac = hf["pass_ac"].to_numpy()
    thr = hf["thr_vec"].to_numpy()

    m_t1 = c_ok & o_win & (sp_h >= 45.0) & (sc_h >= thr) & l1 & l2 & l3 & nd & ac & p_tight
    m_t2_raw = (
        c_ok & (hf["p_sz"].to_numpy() == 1)
        & (hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"] | hf["notice_hard"] | hf["is_ma"]).to_numpy()
        & hf["d2_o_pct"].between(0.035, 0.078).to_numpy()
        & (hf["buyable_mkt_open_rk"].to_numpy() <= 3)
        & (hf["d1_seal_tightness"].to_numpy() >= 15.0)
        & ((hf["f_dd20_d0"].to_numpy() <= 0.88) | (hf["clean_brk60"].to_numpy() == 1))
    )
    m_t2 = m_t2_raw & l2 & p_tight
    if flags.get("no_t2"):
        m_t2 = np.zeros(len(hf), dtype=bool)
    mmon = np.zeros(len(hf), dtype=bool) if flags.get("no_mon") else (
        c_ok & wk & hf["d2_o_pct"].between(0.015, 0.090).to_numpy() & (sp_h >= 38.0) & (sc_h >= thr) & l1 & l2 & l3 & nd & ac & p_tight
    )
    cat_ok = (hf["notice_hard"] | hf["is_ma"] | hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy()
    fb_dom = np.zeros(len(hf), dtype=bool) if flags.get("no_fbdom") else (
        c_ok & o_win & l1 & l2 & l3 & nd & ac & p_tight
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
            dom_cand_plate, melee_dts = {}, set()
            for dd in sorted(dt1.index):
                r1 = dt1.loc[dd]; r2 = dt2.loc[dd] if dd in dt2.index else None; r3 = dt3.loc[dd] if dd in dt3.index else None
                m1, m2 = float(r1["p_theme_med"]), float(r2["p_theme_med"]) if r2 is not None else 0.0
                s1, s2 = int(r1["p_sz_max"]), int(r2["p_sz_max"]) if r2 is not None else 1
                if ((m1 - m2) >= 20.0) or ((s1 >= 6) and (s1 / max(1, s2) >= 2.0)):
                    dom_cand_plate[dd] = str(r1["plate"])
                if r1 is not None and r2 is not None and r3 is not None:
                    if (m1 - float(r3["p_theme_med"])) <= 15.0 and max(s1, s2, int(r3["p_sz_max"])) <= 5 and min(s1, s2, int(r3["p_sz_max"])) >= 2:
                        melee_dts.add(dd)
            d12["_struct_static"] = (dom_cand_plate, melee_dts)
        dom_cand_plate, melee_dts = d12["_struct_static"]
        v18_plates_by_dt = hf.loc[tot_v18].groupby("d2_dt")["plate"].apply(set).to_dict()
        dom_nd = {dd for dd, dp in dom_cand_plate.items() if dp not in v18_plates_by_dt.get(dd, ())}
        tmp = hf.loc[tot_v19, ["d2_dt", "rk_theme"]].copy()
        tmp["_sv"] = sv[tot_v19]
        bad_dts = {d for d, g in tmp.groupby("d2_dt") if (g["rk_theme"] == 1).any() and pd.notna(g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"]) and g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] >= 4}
        dom_blk = hf["d2_dt"].isin(dom_nd).to_numpy() & (hf["rk_theme"].to_numpy() == 3)
        mel_blk = hf["d2_dt"].isin(melee_dts).to_numpy() & (~((hf["buyable_mkt_open_rk"].to_numpy() <= 2) | hf["notice_hard"].to_numpy() | hf["is_ma"].to_numpy()))
        pass_h = tot_v19 & (~hf["d2_dt"].isin(bad_dts)).to_numpy() & (~dom_blk) & (~mel_blk)

    sub_h = hf.loc[pass_h].copy()
    sub_h["plate_out"] = sub_h["plate"]
    sub_h["sc_out"] = sc_h[pass_h]
    sub_h["sc_sim"] = sc_h[pass_h]
    sub_h["sv_off"] = sv[pass_h] - sc_h[pass_h]
    df_hs = s9b._sim_1to2_hist_rows(sub_h, d12["inv12"], s42, d12["h_cache"])

    # TF side
    c_ok_t = tf["common_ok"].to_numpy()
    o_ok_t = tf["o_ok"].to_numpy()
    is_m_t = tf["is_monday"].to_numpy()
    pt_t = np.ones(len(tf), dtype=bool) if flags.get("no_tight") else tf["p_tight"].to_numpy()
    l1_t = np.ones(len(tf), dtype=bool) if flags.get("no_l1") else tf["pass_l1"].to_numpy()
    l2_t = np.ones(len(tf), dtype=bool) if flags.get("no_l2") else tf["pass_l2"].to_numpy()
    l3_t = np.ones(len(tf), dtype=bool) if flags.get("no_l3") else tf["pass_l3"].to_numpy()
    nd_t = np.ones(len(tf), dtype=bool) if flags.get("no_nd") else tf["pass_nd"].to_numpy()
    ac_t = tf["pass_ac"].to_numpy()
    pur_t = c_ok_t & l1_t & l2_t & ac_t & pt_t
    thr_t = tf["thr_vec"].to_numpy()
    mt1_t = pur_t & o_ok_t & l3_t & nd_t & (sp_t >= 45.0) & (sc_t >= thr_t)
    cat_t = (tf["notice_hard"] | tf["is_ma"] | tf["is_pioneer_word"] | tf["has_new_term"] | tf["own_new"]).to_numpy()
    mt2_t = c_ok_t & (tf["p_sz"] == 1).to_numpy() & cat_t & tf["open_pct"].between(0.035, 0.078).to_numpy() & (tf["mkt_open_rk"] <= 3).to_numpy() & l2_t & pt_t & ((tf["dd20_d0"] <= 0.88) | tf["clean_brk60"]).to_numpy()
    mm_t = mt1_t | (np.zeros(len(tf), dtype=bool) if flags.get("no_t2") else mt2_t)
    mmon_t = np.zeros(len(tf), dtype=bool) if flags.get("no_mon") else (pur_t & is_m_t & tf["open_pct"].between(0.015, 0.090).to_numpy() & l3_t & nd_t & (sp_t >= 38.0) & (sc_t >= thr_t))
    v18_t = mm_t | mmon_t
    fb_t = np.zeros(len(tf), dtype=bool) if flags.get("no_fbdom") else (
        (~v18_t) & pur_t & o_ok_t & l3_t & nd_t & tf["rk_theme"].isin([2, 3]).to_numpy() & (tf["true_buy_rk"] == 1).to_numpy()
        & (tf["xq_pre"] < 4) & (tf["pos20_d0"] <= 0.40) & cat_t & (~tf["lhb_bad_seat"].to_numpy()) & (nt3_t >= 295.0)
    )
    tot_t = v18_t | fb_t
    sv_t = np.where(mm_t, sc_t + 1000.0, np.where(v18_t, sc_t, sc_t - 500.0))
    if not flags.get("no_struct") and tot_t.any():
        st_sub = tf.loc[tot_t, ["dt", "rk_theme", "plate", "ts_dom_t1", "ts_dom_plate", "ts_melee", "mkt_open_rk", "notice_hard", "is_ma"]].copy()
        st_sub["_sv"] = sv_t[tot_t]
        bad_t_dts = {d for d, g in st_sub.groupby("dt") if (g["rk_theme"] == 1).any() and g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] >= 4 and g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] < 99}
        tot_t &= (~tf["dt"].isin(bad_t_dts)).to_numpy()
        # Melee & dom_t1 filter
        for d_u, grp in tf[tot_t].groupby("dt"):
            if bool(grp["ts_dom_t1"].iloc[0]):
                dp = str(grp["ts_dom_plate"].iloc[0])
                t1_has = (tf.loc[tot_t & (tf["dt"] == d_u) & v18_t, "plate"] == dp).any()
                if not t1_has:
                    tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["rk_theme"] == 3).to_numpy())
            if bool(grp["ts_melee"].iloc[0]):
                tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["mkt_open_rk"].to_numpy() > 2) & (~tf["notice_hard"].to_numpy()) & (~tf["is_ma"].to_numpy()))

    sub_t = tf.loc[tot_t].copy()
    sub_t["plate_out"] = sub_t["plate"]
    sub_t["sc_out"] = sc_t[tot_t]
    sub_t["sc_sim"] = sc_t[tot_t]
    sub_t["sv_off"] = sv_t[tot_t] - sc_t[tot_t]
    sub_t["open_lead_kpl"] = sub_t["open_lead"]
    csim = spl._build_tf_sim_context(p_trib, set(sub_t["c6"])) if not sub_t.empty else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    df_ts = s9b._sim_1to2_tf_rows(sub_t, p_trib, tf30, tf80, csim, d12["tf_cache"])
    df_all = pd.concat([df_hs, df_ts], ignore_index=True) if (not df_hs.empty or not df_ts.empty) else pd.DataFrame()
    return wc.eval_single_slot_d15(df_all, "1to2", s42["cal"], s42["c300"])


def eval_2to3_variant(
    d23: dict, s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame,
    sc_h: np.ndarray, sc_t: np.ndarray, psz_max: int = 15, extra_mask_h: np.ndarray | None = None,
    extra_mask_t: np.ndarray | None = None,
) -> dict[str, Any]:
    df_h, df_tf = d23["df_h"], d23["df_tf"]
    mh = df_h["bmask"].to_numpy(bool) & (df_h["plate_sz"].to_numpy(int) < psz_max) & (sc_h >= 90.0)
    if extra_mask_h is not None:
        mh &= extra_mask_h
    mt = df_tf["nonpsz_ok"].to_numpy(bool) & (df_tf["plate_sz"].to_numpy(int) < psz_max) & (sc_t >= 90.0)
    if extra_mask_t is not None:
        mt &= extra_mask_t

    hist_lu, sim_hc = d23["hist_lu"], d23["hist_sim_cache"]
    need_h_idx = [i for i in np.flatnonzero(mh) if (df_h.at[i, "dt"], df_h.at[i, "c6"]) not in hist_lu and (df_h.at[i, "dt"], df_h.at[i, "c6"]) not in sim_hc]
    if need_h_idx:
        if "_pref_raw" not in d23:
            d23["_pref_raw"] = e23.load_2to3_prefilter_hist(df_d18, "2026-11-11")
        nd = d23["_pref_raw"].iloc[need_h_idx].copy()
        nd["sim_sc"] = sc_h[need_h_idx]
        ctx_tmp = {"ra_full": ra_full, "df_d18": df_d18, "s42": s42}
        s8._fill_missing_daily_by_code(ctx_tmp, set(nd["code"].astype(str).str.zfill(6)))
        sim_hc.update(e23._sim_new_hist_2to3_rows(nd, ra_full, s42["pools"]["1to2"]["cal_5y_v22"]))

    rows = []
    for i in np.flatnonzero(mh):
        bd, c6 = df_h.at[i, "dt"], df_h.at[i, "c6"]
        sc_v = float(sc_h[i])
        if (bd, c6) in hist_lu:
            r = hist_lu[(bd, c6)]
            getf = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
            rows.append({"dt": bd, "exit_dt": getf("exit_dt"), "buy_hhmm": int(getf("buy_hhmm")), "exit_hhmm": int(getf("exit_hhmm")),
                         "c6": c6, "name": getf("name"), "score": sc_v, "_sc_use": sc_v, "net_ret_030": float(getf("net_ret_030")),
                         "net_ret_080": float(getf("net_ret_080")), "mtm_pairs_030": getf("mtm_pairs_030"),
                         "sort_key_extra": (-float(df_h.at[i, "open_pct"]), -float(df_h.at[i, "plate_sz"])),
                         "exit_at_open": bool(getf("exit_at_open"))})
        elif (bd, c6) in sim_hc:
            sm = sim_hc[(bd, c6)]
            rows.append({"dt": bd, "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
                         "c6": c6, "name": df_h.at[i, "name"], "score": sc_v, "_sc_use": sc_v,
                         "net_ret_030": sm["net_ret_030"], "net_ret_080": sm["net_ret_080"], "mtm_pairs_030": sm["mtm_pairs_030"],
                         "sort_key_extra": (-float(df_h.at[i, "open_pct"]), -float(df_h.at[i, "plate_sz"])), "exit_at_open": False})

    tf30, tf80, tf_sc = d23["tf30_23"], d23["tf80_23"], d23["tf_sim_cache"]
    need_t_idx = [i for i in np.flatnonzero(mt) if (df_tf.at[i, "dt"], df_tf.at[i, "c6"]) not in tf30 and (df_tf.at[i, "dt"], df_tf.at[i, "c6"]) not in tf_sc]
    if need_t_idx:
        csim = spl._build_tf_sim_context(p_trib, set(df_tf.loc[need_t_idx, "c6"]))
        cal_set = set(p_trib["tf_data_full"]["cal_w"])
        for i in need_t_idx:
            r = df_tf.loc[i]
            s30, s80 = spl._sim_tf_one("2to3", r["dt"], r["c6"], r["name"], float(sc_t[i]), float(r["open_pct"]) * 100.0, 925, float(r["buy_px"]), 0.0, csim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            tf_sc[(r["dt"], r["c6"])] = {"exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
                                         "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30}
    for i in np.flatnonzero(mt):
        bd, c6, sc_v = df_tf.at[i, "dt"], df_tf.at[i, "c6"], float(sc_t[i])
        if (bd, c6) in tf30:
            t3 = tf30[(bd, c6)]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80.get((bd, c6), (1.0 + r30) / 0.997 * 0.992 - 1.0)
            rows.append({"dt": bd, "exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]),
                         "c6": c6, "name": df_tf.at[i, "name"], "score": sc_v, "_sc_use": sc_v,
                         "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30,
                         "sort_key_extra": (-float(df_tf.at[i, "open_pct"]), -float(df_tf.at[i, "plate_sz"])), "exit_at_open": False})
        elif (bd, c6) in tf_sc:
            sm = tf_sc[(bd, c6)]
            rows.append({"dt": bd, "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
                         "c6": c6, "name": df_tf.at[i, "name"], "score": sc_v, "_sc_use": sc_v, **sm,
                         "sort_key_extra": (-float(df_tf.at[i, "open_pct"]), -float(df_tf.at[i, "plate_sz"])), "exit_at_open": False})
    df_all = pd.DataFrame(rows)
    return wc.eval_single_slot_d15(df_all, "2to3", s42["cal"], s42["c300"])


def eval_3to4_variant(d34: dict, s42: dict, sc: np.ndarray, thr: float = 90.0, use_bmask: bool = True) -> dict[str, Any]:
    df = d34["df_all"]
    m = df["can_buy"].to_numpy(bool) & (sc >= thr)
    if use_bmask:
        m &= df["bmask"].to_numpy(bool)
    sub = df.loc[m].copy()
    sub["_sc_use"] = sc[m]
    sub["sort_key_extra"] = [(-int(bh), float(pt)) for bh, pt in zip(sub["buy_hhmm"], sub["prio_tie"])]
    return wc.eval_single_slot_d15(sub, "3to4", s42["cal"], s42["c300"])


def eval_4to5_variant(d45: dict, s42: dict, sc: np.ndarray, thr: float = 114.0) -> dict[str, Any]:
    df = d45["df_all"]
    m = df["can_buy"].to_numpy(bool) & (sc >= thr)
    sub = df.loc[m].copy()
    sub["_sc_use"] = sc[m]
    sub["sort_key_extra"] = [(0.0, 0.0)] * len(sub)
    return wc.eval_single_slot_d15(sub, "4to5", s42["cal"], s42["c300"])


def _run_1to2_loo(d12: dict, s42: dict, p_trib: dict, tf30: dict, tf80: dict) -> pd.DataFrame:
    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)

    ev_b = eval_1to2_variant(d12, s42, p_trib, tf30, tf80, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    b_tdf = ev_b["_picked"]
    rows = [_flatten_ev("1to2", "00_BASE", ev_b)]

    for col in d12["atom_cols"]:
        vh, vt = hf[col].to_numpy(float), tf[col].to_numpy(float)
        sc_h, sc_t = sc_h0 - vh, sc_t0 - vt
        sp_h = sp_h0 - (vh if col.startswith("f_sp_") else (0.5 * vh if col == "f_yizi_gran" else 0.0))
        sp_t = sp_t0 - (vt if col.startswith("f_sp_") else (0.5 * vt if col == "f_yizi_gran" else 0.0))
        nt3_h = sc_h if col == "f_v18_t3" else (sc_h - hf["f_v18_t3"].to_numpy(float))
        nt3_t = sc_t if col == "f_v18_t3" else (sc_t - tf["f_v18_t3"].to_numpy(float))
        ev = eval_1to2_variant(d12, s42, p_trib, tf30, tf80, sc_h, sp_h, nt3_h, sc_t, sp_t, nt3_t)
        rows.append(_flatten_ev("1to2", f"DROP_{col}", ev, b_tdf))

    for g_name, fl in [("GATE_no_tight", {"no_tight": True}), ("GATE_no_l1", {"no_l1": True}),
                       ("GATE_no_l2", {"no_l2": True}), ("GATE_no_l3", {"no_l3": True}),
                       ("GATE_no_nd", {"no_nd": True}), ("GATE_no_mon", {"no_mon": True}),
                       ("GATE_no_fbdom", {"no_fbdom": True}), ("GATE_no_t2", {"no_t2": True}),
                       ("GATE_no_struct", {"no_struct": True})]:
        ev = eval_1to2_variant(d12, s42, p_trib, tf30, tf80, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0, flags=fl)
        rows.append(_flatten_ev("1to2", g_name, ev, b_tdf))
    return pd.DataFrame(rows)


def _run_2to3_loo(d23: dict, s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame) -> pd.DataFrame:
    df_h, df_tf = d23["df_h"], d23["df_tf"]
    sc_h0, sc_t0 = df_h["base_sc"].to_numpy(float), df_tf["base_sc"].to_numpy(float)
    ev_b = eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, sc_h0, sc_t0, 15)
    b_tdf = ev_b["_picked"]
    rows = [_flatten_ev("2to3", "00_BASE", ev_b)]

    for col in d23["atom_cols"]:
        sc_h, sc_t = sc_h0 - df_h[col].to_numpy(float), sc_t0 - df_tf[col].to_numpy(float)
        ev = eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, sc_h, sc_t, 15)
        rows.append(_flatten_ev("2to3", f"DROP_{col}", ev, b_tdf))

    for pmax in (20, 30, 999):
        ev = eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, sc_h0, sc_t0, psz_max=pmax)
        rows.append(_flatten_ev("2to3", f"GATE_psz_lt_{pmax}", ev, b_tdf))
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    # 1. 1to2
    d12 = pickle.load(open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "rb"))
    res12 = _run_1to2_loo(d12, s42, p_trib, tf30_12, tf80_12)
    res12.to_csv(wc.OUT_DIR / "lo_ablation_1to2.csv", index=False)
    pickle.dump(d12, open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "wb"))
    print(f"[1to2 LOO DONE] rows={len(res12)}, 5Y_base_n={res12.iloc[0]['5Y_n']} 5Y_80x={res12.iloc[0]['5Y_nav80']}", flush=True)

    # 2. 2to3
    d23 = pickle.load(open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "rb"))
    res23 = _run_2to3_loo(d23, s42, ra_full, p_trib, df_d18)
    d23.pop("_pref_raw", None)
    res23.to_csv(wc.OUT_DIR / "lo_ablation_2to3.csv", index=False)
    pickle.dump(d23, open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "wb"))
    print(f"[2to3 LOO DONE] rows={len(res23)}, 5Y_base_n={res23.iloc[0]['5Y_n']} 5Y_80x={res23.iloc[0]['5Y_nav80']}", flush=True)

    # 3. 3to4
    d34 = pickle.load(open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
    df34 = d34["df_all"]
    sc34_0 = df34["base_sc"].to_numpy(float)
    ev34_b = eval_3to4_variant(d34, s42, sc34_0, 90.0, True)
    r34 = [_flatten_ev("3to4", "00_BASE", ev34_b)]
    for col in d34["atom_cols"]:
        ev = eval_3to4_variant(d34, s42, sc34_0 - df34[col].to_numpy(float), 90.0, True)
        r34.append(_flatten_ev("3to4", f"DROP_{col}", ev, ev34_b["_picked"]))
    r34.append(_flatten_ev("3to4", "GATE_no_bmask", eval_3to4_variant(d34, s42, sc34_0, 90.0, False), ev34_b["_picked"]))
    pd.DataFrame(r34).to_csv(wc.OUT_DIR / "lo_ablation_3to4.csv", index=False)
    print(f"[3to4 LOO DONE] rows={len(r34)}, 5Y_base_n={r34[0]['5Y_n']} 5Y_80x={r34[0]['5Y_nav80']}", flush=True)

    # 4. 4to5
    d45 = pickle.load(open(wc.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))
    df45 = d45["df_all"]
    sc45_0 = df45["base_sc"].to_numpy(float)
    ev45_b = eval_4to5_variant(d45, s42, sc45_0, 114.0)
    r45 = [_flatten_ev("4to5", "00_BASE", ev45_b)]
    for col in d45["atom_cols"]:
        ev = eval_4to5_variant(d45, s42, sc45_0 - df45[col].to_numpy(float), 114.0)
        r45.append(_flatten_ev("4to5", f"DROP_{col}", ev, ev45_b["_picked"]))
    r45.append(_flatten_ev("4to5", "THR_110", eval_4to5_variant(d45, s42, sc45_0, 110.0), ev45_b["_picked"]))
    pd.DataFrame(r45).to_csv(wc.OUT_DIR / "lo_ablation_4to5.csv", index=False)
    print(f"[4to5 LOO DONE] rows={len(r45)}, 5Y_base_n={r45[0]['5Y_n']} 5Y_80x={r45[0]['5Y_nav80']}", flush=True)
    print(f"[step1 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
