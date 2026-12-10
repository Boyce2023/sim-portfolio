#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_patcher_1to2.py — Differential exact Wave 5B override builder for s_1to2 using d12_lite."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _t1_patchers as pat  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402


def _recompute_hist_tbrk_delta(hf: pd.DataFrame, open_lo: float, open_hi: float, mon_lo: float, mon_hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Recompute in_std_buy_win -> true_buy_rk & f_auc_rk_bon delta when widening open window."""
    wk = (hf["gap_days"] >= 3).to_numpy(bool)
    in_w = hf["is_buyable_open"].to_numpy(bool) & np.where(wk, hf["d2_o_pct"].between(mon_lo, mon_hi).to_numpy(bool), hf["d2_o_pct"].between(open_lo, open_hi).to_numpy(bool))
    tmp = pd.DataFrame({
        "dt": hf["d2_dt"], "plate": hf["plate"], "r_short": hf["r_short"],
        "o": np.where(in_w, hf["d2_o_pct"], -9.99),
        "bo": np.where(hf["is_buyable_open"].to_numpy(bool), hf["d2_o_pct"], -9.99),
    })
    new_rk = tmp.groupby(["dt", "plate"])["o"].rank(ascending=False, method="min").to_numpy()
    sub_rk = tmp.groupby(["dt", "plate", "r_short"])["bo"].rank(ascending=False, method="min").to_numpy()
    has_sub = ((hf["p_sz"] >= 8) & (hf["r_short"] != hf["plate"]) & (hf["r_short"] != "其他") & (hf["r_short"] != "")).to_numpy(bool)
    new_bon = np.where(new_rk == 1, 35.0, np.where(has_sub & (sub_rk == 1), 24.0, np.where(new_rk == 2, 8.0, -25.0)))
    return new_rk, new_bon - hf["f_auc_rk_bon"].to_numpy(float)


def _eval_1to2_raw(
    d12: dict,
    thr_off: float = 0.0, sp_norm: float = 45.0, sp_mon: float = 38.0, fb_thr: float = 295.0,
    mon_dir_thr: float = 310.0, mon_dir_lead: float = 0.025, tight_thr: float = 37.0,
    open_lo: float = 0.022, open_hi: float = 0.078, mon_lo: float = 0.020, mon_hi: float = 0.088,
    mmon_lo: float = 0.015, mmon_hi: float = 0.090,
    sc_h_delta: np.ndarray | None = None, sc_t_delta: np.ndarray | None = None,
    sp_h_delta: np.ndarray | None = None, sp_t_delta: np.ndarray | None = None,
    recompute_tbrk: bool = False, extra_h: np.ndarray | None = None, extra_t: np.ndarray | None = None,
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], tuple]]:
    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h = hf["score_active"].to_numpy(float) + (0.0 if sc_h_delta is None else sc_h_delta)
    sp_h = hf["sp_v"].to_numpy(float) + (0.0 if sp_h_delta is None else sp_h_delta)
    sc_t = tf["sc_kpl"].to_numpy(float) + (0.0 if sc_t_delta is None else sc_t_delta)
    sp_t = tf["sp_kpl"].to_numpy(float) + (0.0 if sp_t_delta is None else sp_t_delta)
    tbrk1_h = (hf["f_auc_rk_bon"].to_numpy(float) == 35.0)
    if recompute_tbrk:
        new_rk, d_bon = _recompute_hist_tbrk_delta(hf, open_lo, open_hi, mon_lo, mon_hi)
        sc_h = sc_h + d_bon
        tbrk1_h = (new_rk == 1)
    nt3_h, nt3_t = sc_h - hf["f_v18_t3"].to_numpy(float), sc_t - tf["f_v18_t3"].to_numpy(float)

    wk = (hf["gap_days"] >= 3).to_numpy(bool)
    if (open_lo, open_hi, mon_lo, mon_hi) == (0.022, 0.078, 0.020, 0.088):
        o_win = hf["open_in_win"].to_numpy(bool)
    else:
        o_win = np.where(wk, hf["d2_o_pct"].between(mon_lo, mon_hi).to_numpy(bool), hf["d2_o_pct"].between(open_lo, open_hi).to_numpy(bool))
    c_ok = hf["common_ok"].to_numpy(bool)
    l1, l2, l3, nd, ac = hf["pass_l1"].to_numpy(bool), hf["pass_l2"].to_numpy(bool), hf["pass_l3"].to_numpy(bool), hf["pass_nd"].to_numpy(bool), hf["pass_ac"].to_numpy(bool)
    pt = (hf["d1_seal_tightness"].to_numpy(float) >= tight_thr)
    thr_h = hf["thr_vec"].to_numpy(float) + thr_off

    m_t1 = c_ok & o_win & (sp_h >= sp_norm) & (sc_h >= thr_h) & l1 & l2 & l3 & nd & ac & pt
    m_t2 = hf["m_t2_flag"].to_numpy(bool)
    m_mon = c_ok & wk & hf["d2_o_pct"].between(mmon_lo, mmon_hi).to_numpy(bool) & (sp_h >= sp_mon) & (sc_h >= thr_h) & l1 & l2 & l3 & nd & ac & pt
    cat_h = (hf["notice_hard"] | hf["is_ma"] | hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy(bool)
    fb_h = (
        c_ok & o_win & l1 & l2 & l3 & nd & ac & pt
        & np.isin(hf["rk_theme"].fillna(99).to_numpy(), [2, 3]) & tbrk1_h
        & (hf["xq_pre_d2"].to_numpy() < 4) & (hf["f_pos20_d0"].fillna(0.5).to_numpy() <= 0.40) & cat_h
        & (hf["lhb_lh_cnt_d1"].to_numpy() == 0) & (hf["surf_yz_d1"].to_numpy() != 1) & (nt3_h >= fb_thr)
    )
    if extra_h is not None:
        m_t1 &= extra_h; m_t2 &= extra_h; m_mon &= extra_h; fb_h &= extra_h
    tot_v18 = m_t1 | m_t2 | (m_mon & (~(m_t1 | m_t2)))
    tot_v19 = tot_v18 | fb_h
    sv_h = np.where(m_t1 | m_t2, sc_h + 1000.0, np.where(m_mon, sc_h, sc_h + 500.0))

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
    v18_pl = hf.loc[tot_v18].groupby("d2_dt")["plate"].apply(set).to_dict() if tot_v18.any() else {}
    dom_nd = {dd for dd, dp in dom_p.items() if dp not in v18_pl.get(dd, ())}
    if tot_v19.any():
        tmp_h = hf.loc[tot_v19, ["d2_dt", "rk_theme"]].copy(); tmp_h["_sv"] = sv_h[tot_v19]
        bad_dts = {d for d, g in tmp_h.groupby("d2_dt") if (g["rk_theme"] == 1).any() and pd.notna(g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"]) and g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] >= 4}
        pass_h = tot_v19 & (~hf["d2_dt"].isin(bad_dts)).to_numpy() & (~(hf["d2_dt"].isin(dom_nd).to_numpy() & (hf["rk_theme"].to_numpy() == 3))) & (~(hf["d2_dt"].isin(mel_d).to_numpy() & (~((hf["buyable_mkt_open_rk"].to_numpy() <= 2) | hf["notice_hard"].to_numpy() | hf["is_ma"].to_numpy()))))
    else:
        pass_h = tot_v19

    # TF side
    is_mt = tf["is_monday"].to_numpy(bool)
    o_ok_t = tf["o_ok"].to_numpy(bool) if (open_lo, open_hi, mon_lo, mon_hi) == (0.022, 0.078, 0.020, 0.088) else np.where(is_mt, tf["open_pct"].between(mon_lo, mon_hi).to_numpy(bool), tf["open_pct"].between(open_lo, open_hi).to_numpy(bool))
    tbrk1_t = (tf["true_buy_rk"].to_numpy() == 1)
    if recompute_tbrk:
        in_wt = tf["common_ok"].to_numpy(bool) & o_ok_t
        tmp_t = pd.DataFrame({"dt": tf["dt"], "plate": tf["plate"], "r_short": tf["r_short"], "o": np.where(in_wt, tf["open_pct"], -9.99), "bo": np.where(tf["common_ok"].to_numpy(bool), tf["open_pct"], -9.99)})
        rk_t = tmp_t.groupby(["dt", "plate"])["o"].rank(ascending=False, method="min").to_numpy()
        srk_t = tmp_t.groupby(["dt", "plate", "r_short"])["bo"].rank(ascending=False, method="min").to_numpy()
        hsub_t = ((tf["p_sz"] >= 8) & (tf["r_short"] != tf["plate"]) & (tf["r_short"] != "其他") & (tf["r_short"] != "")).to_numpy(bool)
        bon_t = np.where(rk_t == 1, 35.0, np.where(hsub_t & (srk_t == 1), 24.0, np.where(rk_t == 2, 8.0, -25.0)))
        sc_t = sc_t + (bon_t - tf["f_auc_rk_bon"].to_numpy(float))
        nt3_t = sc_t - tf["f_v18_t3"].to_numpy(float)
        tbrk1_t = (rk_t == 1)
    pt_t = (tf["d1_seal_tightness"].fillna(0.0).to_numpy(float) >= tight_thr) if tight_thr != 37.0 else tf["p_tight"].to_numpy(bool)
    pur_t = tf["common_ok"].to_numpy(bool) & tf["pass_l1"].to_numpy(bool) & tf["pass_l2"].to_numpy(bool) & tf["pass_ac"].to_numpy(bool) & pt_t
    thr_t = tf["thr_vec"].to_numpy(float) + thr_off
    cat_t = (tf["notice_hard"] | tf["is_ma"] | tf["is_pioneer_word"] | tf["has_new_term"] | tf["own_new"]).to_numpy(bool)
    mt1_t = pur_t & o_ok_t & tf["pass_l3"].to_numpy(bool) & tf["pass_nd"].to_numpy(bool) & (sp_t >= sp_norm) & (sc_t >= thr_t)
    mt2_t = tf["common_ok"].to_numpy(bool) & (tf["p_sz"] == 1).to_numpy(bool) & cat_t & tf["open_pct"].between(0.035, 0.078).to_numpy(bool) & (tf["mkt_open_rk"] <= 3).to_numpy(bool) & tf["pass_l2"].to_numpy(bool) & pt_t & ((tf["dd20_d0"] <= 0.88) | tf["clean_brk60"]).to_numpy(bool)
    mm_t = mt1_t | mt2_t
    mmon_t = pur_t & is_mt & tf["open_pct"].between(mmon_lo, mmon_hi).to_numpy(bool) & tf["pass_l3"].to_numpy(bool) & tf["pass_nd"].to_numpy(bool) & (sp_t >= sp_mon) & (sc_t >= thr_t)
    v18_t = mm_t | mmon_t
    fb_t = (~v18_t) & pur_t & o_ok_t & tf["pass_l3"].to_numpy(bool) & tf["pass_nd"].to_numpy(bool) & tf["rk_theme"].isin([2, 3]).to_numpy(bool) & tbrk1_t & (tf["xq_pre"] < 4).to_numpy(bool) & (tf["pos20_d0"] <= 0.40).to_numpy(bool) & cat_t & (~tf["lhb_bad_seat"].to_numpy(bool)) & (nt3_t >= fb_thr)
    if extra_t is not None:
        mm_t &= extra_t; v18_t &= extra_t; fb_t &= extra_t
    tot_t = v18_t | fb_t
    sv_t = np.where(mm_t, sc_t + 1000.0, np.where(v18_t, sc_t, sc_t - 500.0))
    if tot_t.any():
        st_s = tf.loc[tot_t, ["dt", "rk_theme", "plate", "ts_dom_t1", "ts_dom_plate", "ts_melee", "mkt_open_rk", "notice_hard", "is_ma"]].copy()
        st_s["_sv"] = sv_t[tot_t]
        bad_td = {d for d, g in st_s.groupby("dt") if (g["rk_theme"] == 1).any() and 4 <= g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] < 99}
        tot_t &= (~tf["dt"].isin(bad_td)).to_numpy()
        for d_u, grp in tf[tot_t].groupby("dt"):
            if bool(grp["ts_dom_t1"].iloc[0]) and not (tf.loc[tot_t & (tf["dt"] == d_u) & v18_t, "plate"] == str(grp["ts_dom_plate"].iloc[0])).any():
                tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["rk_theme"] == 3).to_numpy())
            if bool(grp["ts_melee"].iloc[0]):
                tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["mkt_open_rk"].to_numpy() > 2) & (~tf["notice_hard"].to_numpy()) & (~tf["is_ma"].to_numpy()))

    hc, tcm, tf30, tf80 = d12["h_cache"], d12["tf_cache"], d12["tf30_12"], d12["tf80_12"]
    cand_rows, ut_map = [], {}
    for idx in np.flatnonzero(pass_h):
        r = hf.iloc[idx]
        bd, c6, sc_v = str(r["d2_dt"])[:10], str(r["c6"]).zfill(6), float(sc_h[idx])
        do_dir = bool(int(r["gap_days"]) >= 3 and sc_v >= mon_dir_thr and float(r["buy_open_lead"]) >= mon_dir_lead)
        sm = hc.get((bd, c6, do_dir))
        sv_off = float(sv_h[idx] - sc_v)
        if sm is None:
            ut_map[(bd, c6)] = (bd, c6, str(r["name"]), sc_v, float(r["d2_o_pct"]), 935, 1130)
        else:
            cand_rows.append({"dt": bd, "c6": c6, "name": str(r["name"]), "_sc": sc_v, "_sv_off": sv_off, "open_pct": float(r["d2_o_pct"]), **sm})
    for idx in np.flatnonzero(tot_t):
        r = tf.iloc[idx]
        bd, c6, sc_v = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(sc_t[idx])
        do_dir = bool(bool(r["is_monday"]) and sc_v >= mon_dir_thr and float(r["open_lead"]) >= mon_dir_lead)
        sv_off = float(sv_t[idx] - sc_v)
        key = (bd, c6)
        if key in tf30 and do_dir == bool(r["is_direct_o"]):
            t3 = tf30[key]
            if bool(t3.get("is_untrig", False)):
                ut_map[key] = (bd, c6, str(r["name"]), sc_v, float(r["open_pct"]), int(t3.get("buy_hhmm", 935)), int(t3.get("exit_hhmm", 1130)))
            else:
                p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
                r30 = float(t3["net_ret"]); r80 = tf80.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
                cand_rows.append({"dt": bd, "c6": c6, "name": str(r["name"]), "_sc": sc_v, "_sv_off": sv_off, "open_pct": float(r["open_pct"]),
                                  "exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]),
                                  "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30, "exit_at_open": False})
        else:
            sm = tcm.get((bd, c6, do_dir))
            if sm is None:
                ut_map[key] = (bd, c6, str(r["name"]), sc_v, float(r["open_pct"]), 935, 1130)
            else:
                cand_rows.append({"dt": bd, "c6": c6, "name": str(r["name"]), "_sc": sc_v, "_sv_off": sv_off, "open_pct": float(r["open_pct"]), **sm})

    cand_rows.sort(key=lambda r: (str(r["dt"])[:10], -(float(r["_sc"]) + float(r["_sv_off"])), str(r["c6"]).zfill(6)))
    pk_map, fdt12, fop12 = {}, "", False
    for r in cand_rows:
        bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
        if (not fdt12) or (bd > fdt12) or (bd == fdt12 and fop12):
            pk_map[(bd, c6)] = r
            fdt12, fop12 = str(r["exit_dt"])[:10], bool(r.get("exit_at_open", False))
    ut_clean = {k: v for k, v in ut_map.items() if k not in pk_map}
    return pk_map, ut_clean


def build_1to2_override(ctx: w5e.Wave5BContext, d12: dict, **kw: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "_base_eval" not in d12:
        d12["_base_eval"] = _eval_1to2_raw(d12)
    base_pk, base_ut = d12["_base_eval"]
    var_pk, var_ut = _eval_1to2_raw(d12, **kw) if kw else (base_pk, base_ut)

    changed_pk = {k for k in (set(base_pk) & set(var_pk))
                  if abs(var_pk[k]["net_ret_080"] - base_pk[k]["net_ret_080"]) > 1e-8 or var_pk[k]["buy_hhmm"] != base_pk[k]["buy_hhmm"]}
    pk_drops = (set(base_pk) - set(var_pk)) | changed_pk
    pk_adds = {k: var_pk[k] for k in ((set(var_pk) - set(base_pk)) | changed_pk)}
    ut_drops = set(base_ut) - set(var_ut)
    ut_adds = {k: var_ut[k] for k in (set(var_ut) - set(base_ut))}

    bps_lu = ctx.assets["bps_lu"]
    def _patch_df(pack_df: pd.DataFrame) -> pd.DataFrame:
        sub = pack_df[pack_df["sid"] == "s_1to2"]
        kept = []
        kept_pk_keys = set()
        for rec in sub.to_dict("records"):
            k = (str(rec["buy_date"])[:10], str(rec["code6"]).zfill(6))
            is_ut = bool(rec.get("is_untrig", False))
            if (not is_ut and k in pk_drops) or (is_ut and k in ut_drops):
                continue
            if not is_ut:
                kept_pk_keys.add(k)
                if k in var_pk:
                    sc_v = float(var_pk[k]["_sc"])
                    rec = {**rec, "score": sc_v, "tier": sh2a.assign_tier("1to2", sc_v)}
            elif k in var_ut:
                sc_v = float(var_ut[k][3])
                rec = {**rec, "score": sc_v, "tier": sh2a.assign_tier("1to2", sc_v)}
            kept.append(rec)
        new_rows = []
        fm_idx = 0 if pack_df is ctx.comp["pack"]["d30_9"] else 1
        for k, r in sorted(pk_adds.items()):
            if k in kept_pk_keys:
                continue
            sc_v = float(r["_sc"])
            r30, r80 = pat._from_ref_or_new(ctx.ref30, ctx.ref80, bps_lu, "s_1to2", "1to2", k[0], k[1], r["name"], sc_v, sh2a.assign_tier("1to2", sc_v), r, False)
            new_rows.append(r30 if fm_idx == 0 else r80)
        for k, (bd, c6, nm, sc_v, op, bhh, ehh) in sorted(ut_adds.items()):
            if k in kept_pk_keys:
                continue
            stub = type("Stub", (), {"buy_hhmm": bhh, "exit_hhmm": ehh, "open_pct": op, "sv_org_60d": 0})()
            r30, r80 = pat._from_ref_or_new(ctx.ref30, ctx.ref80, bps_lu, "s_1to2", "1to2", bd, c6, nm, sc_v, sh2a.assign_tier("1to2", sc_v), stub, True)
            new_rows.append(r30 if fm_idx == 0 else r80)
        if new_rows:
            sh2a._enrich_new_rows(new_rows, ctx.prev_all, ctx.comp["dm"], ctx.abn_cache)
            return pd.DataFrame(kept + new_rows)
        return pd.DataFrame(kept)

    return _patch_df(ctx.comp["pack"]["d30_9"]), _patch_df(ctx.comp["pack"]["d80_9"])
