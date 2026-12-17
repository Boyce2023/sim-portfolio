#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_1to2_lib.py — Clean LOO hard-gate evaluator for s_1to2 (standalone + S6.1 parity)."""
from __future__ import annotations

import os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
CACHE_DIR = OUT_DIR / "_cache"

for _p in (
    SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm",
    SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207",
    SIM / "backtests_astock/rd_cross_ladder_relay_20261214/gate5_critic",
    str(OUT_DIR),
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _decay_common as dc  # noqa: E402
import _eval_engines as ee  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _relay_exit_builder as reb  # noqa: E402
import _w5_common as w5c  # noqa: E402


def load_1to2_env(mkt_amt_t: dict[str, float]) -> dict[str, Any]:
    meta = pickle.load(open(dc.CACHE_DIR / "meta_cal.pkl", "rb"))
    s42 = pickle.load(open(SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl", "rb"))
    p_trib = pickle.load(open(QUAR / "rd_v25_all7_human_factor_tribunal_20261203/_cache/tribunal_precomp.pkl", "rb"))
    p12 = pickle.load(open(QUAR / "rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl", "rb"))
    mc = pickle.load(open(CACHE_DIR / "w5_1to2_meta_cache.pkl", "rb"))
    pkg = pickle.load(open(QUAR / "rd_cross_ladder_relay_20261214/_cache/relay_master.pkl", "rb"))
    ov_s1c = reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": reb.make_strict_truedef_fn(reb.load_strict_tox_lookup())})

    hf, tf = p12["df_h"], p12["df_tf"]
    # Pre-merge notice subtype masks onto hf & tf aligned index
    ch = hf[["d2_dt", "c6"]].merge(mc["cls_h"], on=["d2_dt", "c6"], how="left")
    ct = tf[["dt", "c6"]].rename(columns={"dt": "d2_dt"}).merge(mc["cls_t"], on=["d2_dt", "c6"], how="left")

    # Precompute struct static (dom_p, mel_d) once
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

    return {
        "p12": p12, "s42": s42, "p_trib": p_trib, "mc": mc, "ov_s1c": ov_s1c,
        "cal": meta["cal_5y"], "c300": meta["c300"], "mkt_amt_t": mkt_amt_t,
        "ch": ch, "ct": ct, "dom_p": dom_p, "mel_d": mel_d,
    }


def _compute_masks_h(env: dict[str, Any], spec: dict[str, Any]):
    hf, mc, ch = env["p12"]["df_h"], env["mc"], env["ch"]
    n = len(hf)
    st_name = hf["name"].astype(str).str.contains("ST", na=False).to_numpy(bool)
    phys_ok = mc["d2_buyable_px"] & (~mc["d2_is_st"]) & (~mc["d1_is_st"]) & (~mc["d2_is_yizi"]) & (~st_name)
    nh = hf["d2_dt"].isin(mc["nh_dts"]).to_numpy(bool)
    pf = hf["d2_dt"].isin(mc["pf_dts"]).to_numpy(bool)
    if spec.get("no_nuclear_halt"):
        nh = np.zeros(n, dtype=bool)
    if spec.get("no_promo_freeze"):
        pf = np.zeros(n, dtype=bool)
    nh_pf_blk = nh | pf

    mcap_lo = np.ones(n, dtype=bool) if spec.get("no_mcap_lo") else (hf["mcap"].to_numpy(float) >= 18.0)
    mcap_hi = np.ones(n, dtype=bool) if spec.get("no_mcap_hi") else (hf["mcap"].to_numpy(float) <= 220.0)
    close_ok = np.ones(n, dtype=bool) if spec.get("no_close60") else (hf["close"].to_numpy(float) <= 60.0)
    to_ok = np.ones(n, dtype=bool) if spec.get("no_to20") else (hf["to"].to_numpy(float) <= 20.0)

    # notice_bad handling
    nb_raw = (hf["f_sp_nbad"].to_numpy(float) < 0)
    nb_mode = spec.get("nbad_mode", "base")
    if nb_mode == "off":
        nb_blk = np.zeros(n, dtype=bool)
    elif nb_mode == "release_acct":
        rel = ch["tox_only_accounting"].astype("boolean").fillna(False).to_numpy(bool)
        nb_blk = nb_raw & (~rel)
    elif nb_mode == "true_evil_only":
        evil = ch["tox_true_evil"].astype("boolean").fillna(False).to_numpy(bool)
        nb_blk = nb_raw & evil
    else:
        nb_blk = nb_raw

    # Base is_buyable_open plus strictly-gated unlocks
    bo_base = hf["is_buyable_open"].to_numpy(bool)
    need_unlock = any(spec.get(k) for k in ("no_mcap_lo", "no_mcap_hi", "no_close60", "no_to20")) or (nb_mode != "base")
    if need_unlock:
        zt20_ok = ~((mc["d1_zt20"] >= 4) & (hf["f_pos20_d0"].to_numpy(float) > 0.38))
        bo = bo_base | (phys_ok & mcap_lo & mcap_hi & close_ok & to_ok & (~nb_blk) & zt20_ok)
    else:
        bo = bo_base
    c_ok = bo & (~nh_pf_blk)

    wk = (hf["gap_days"] >= 3).to_numpy(bool)
    op = hf["d2_o_pct"].to_numpy(float)
    lo_std = np.where(wk, 0.020, 0.022)
    hi_std = np.where(wk, 0.088, 0.078)
    omode = spec.get("open_mode", "base")
    if omode == "lo_0":
        o_win = (op > 0.0) & (op <= hi_std)
    elif omode == "lo_free":
        o_win = (op > -0.095) & (op <= hi_std)
    elif omode == "hi_95":
        o_win = (op >= lo_std) & (op <= 0.095)
    elif omode == "hi_free":
        o_win = (op >= lo_std) & (~mc["d2_is_yizi"]) & mc["d2_buyable_px"]
    else:
        o_win = hf["open_in_win"].to_numpy(bool)

    sc = hf["score_active"].to_numpy(float).copy()
    sp = hf["sp_v"].to_numpy(float).copy()
    if nb_mode != "base":
        rel_nb = nb_raw & (~nb_blk)
        adj = np.where(rel_nb, -hf["f_sp_nbad"].to_numpy(float), 0.0)
        sc += adj; sp += adj
    if spec.get("no_v20_fb20"):
        sc -= hf["f_v20_fb20"].to_numpy(float)
    if spec.get("no_cap90"):
        sc -= hf["f_v18_cap"].to_numpy(float)
    if spec.get("no_outsider20"):
        adj_out = hf["f_sp_outsider"].to_numpy(float)
        sc -= adj_out; sp -= adj_out
    nt3 = sc - hf["f_v18_t3"].to_numpy(float)

    p_tight = np.ones(n, dtype=bool) if spec.get("no_tight37") else (hf["d1_seal_tightness"].to_numpy(float) >= 37.0)
    l1 = np.ones(n, dtype=bool) if spec.get("no_l1") else hf["pass_l1"].to_numpy(bool)
    l2 = np.ones(n, dtype=bool) if spec.get("no_l2") else hf["pass_l2"].to_numpy(bool)
    l3 = np.ones(n, dtype=bool) if spec.get("no_l3") else hf["pass_l3"].to_numpy(bool)
    nd = np.ones(n, dtype=bool) if spec.get("no_nd") else hf["pass_nd"].to_numpy(bool)
    ac = hf["pass_ac"].to_numpy(bool) | (nb_raw & (~nb_blk))
    w1 = np.ones(n, dtype=bool) if spec.get("no_w1_a18") else (~hf["w1_veto_a18"].to_numpy(bool))
    thr = hf["thr_vec"].to_numpy(float)

    m_t1 = c_ok & o_win & (sp >= 45.0) & (sc >= thr) & l1 & l2 & l3 & nd & ac & p_tight & w1
    m_t2 = np.zeros(n, dtype=bool) if spec.get("no_t2") else (
        c_ok & (hf["p_sz"].to_numpy() == 1)
        & (hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"] | hf["notice_hard"] | hf["is_ma"]).to_numpy(bool)
        & hf["d2_o_pct"].between(0.035, 0.078).to_numpy(bool) & (hf["buyable_mkt_open_rk"].to_numpy() <= 3)
        & (hf["d1_seal_tightness"].to_numpy() >= 15.0) & ((hf["f_dd20_d0"].to_numpy() <= 0.88) | (hf["clean_brk60"].to_numpy() == 1))
        & l2 & p_tight & w1
    )
    mmon = np.zeros(n, dtype=bool) if spec.get("no_mon") else (
        c_ok & wk & hf["d2_o_pct"].between(0.015, 0.090).to_numpy(bool) & (sp >= 38.0) & (sc >= thr)
        & l1 & l2 & l3 & nd & ac & p_tight & w1
    )
    cat_ok = (hf["notice_hard"] | hf["is_ma"] | hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy(bool)
    fb_dom = np.zeros(n, dtype=bool) if spec.get("no_fbdom") else (
        c_ok & o_win & l1 & l2 & l3 & nd & ac & p_tight & w1
        & np.isin(hf["rk_theme"].fillna(99).to_numpy(), [2, 3]) & (hf["f_auc_rk_bon"].to_numpy() == 35.0)
        & (hf["xq_pre_d2"].to_numpy() < 4) & (hf["f_pos20_d0"].fillna(0.5).to_numpy() <= 0.40) & cat_ok
        & (hf["lhb_lh_cnt_d1"].to_numpy() == 0) & (hf["surf_yz_d1"].to_numpy() != 1) & (nt3 >= 295.0)
    )
    tot_v18 = m_t1 | m_t2 | (mmon & (~(m_t1 | m_t2)))
    tot_v19 = tot_v18 | fb_dom
    sv = np.where(m_t1 | m_t2, sc + 1000.0, np.where(mmon, sc, sc + 500.0))
    if spec.get("no_struct"):
        pass_h = tot_v19
    else:
        v18_pl = hf.loc[tot_v18].groupby("d2_dt")["plate"].apply(set).to_dict()
        dom_nd = {dd for dd, dp in env["dom_p"].items() if dp not in v18_pl.get(dd, ())}
        tmp = hf.loc[tot_v19, ["d2_dt", "rk_theme"]].copy(); tmp["_sv"] = sv[tot_v19]
        bad_dts = {d for d, g in tmp.groupby("d2_dt") if (g["rk_theme"] == 1).any() and pd.notna(g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"]) and g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] >= 4}
        dom_blk = hf["d2_dt"].isin(dom_nd).to_numpy() & (hf["rk_theme"].to_numpy() == 3)
        mel_blk = hf["d2_dt"].isin(env["mel_d"]).to_numpy() & (~((hf["buyable_mkt_open_rk"].to_numpy() <= 2) | hf["notice_hard"].to_numpy() | hf["is_ma"].to_numpy()))
        pass_h = tot_v19 & (~hf["d2_dt"].isin(bad_dts)).to_numpy() & (~dom_blk) & (~mel_blk)
    return pass_h, sc, sv


def _compute_masks_t(env: dict[str, Any], spec: dict[str, Any]):
    tf, mc, ct = env["p12"]["df_tf"], env["mc"], env["ct"]
    n = len(tf)
    c_ok_b = tf["common_ok"].to_numpy(bool)
    nb_raw = (tf["f_sp_nbad"].to_numpy(float) < 0)
    nb_mode = spec.get("nbad_mode", "base")
    if nb_mode == "off":
        nb_blk = np.zeros(n, dtype=bool)
    elif nb_mode == "release_acct":
        nb_blk = nb_raw & (~ct["tox_only_accounting"].astype("boolean").fillna(False).to_numpy(bool))
    elif nb_mode == "true_evil_only":
        nb_blk = nb_raw & ct["tox_true_evil"].astype("boolean").fillna(False).to_numpy(bool)
    else:
        nb_blk = nb_raw

    mcap_lo = np.ones(n, dtype=bool) if spec.get("no_mcap_lo") else (tf["mcap"].to_numpy(float) >= 18.0)
    mcap_hi = np.ones(n, dtype=bool) if spec.get("no_mcap_hi") else (tf["mcap"].to_numpy(float) <= 220.0)
    to_ok = np.ones(n, dtype=bool) if spec.get("no_to20") else (tf["to"].to_numpy(float) <= 20.0)
    phys_t = mc["d2_buyable_px_tf"] & (~mc["d2_is_st_tf"]) & (~mc["d2_is_yizi_tf"])
    need_u = any(spec.get(k) for k in ("no_mcap_lo", "no_mcap_hi", "no_to20")) or (nb_mode != "base")
    c_ok = (c_ok_b | (phys_t & mcap_lo & mcap_hi & to_ok & (~nb_blk))) if need_u else c_ok_b

    is_m = tf["is_monday"].to_numpy(bool)
    op = tf["open_pct"].to_numpy(float)
    lo_s = np.where(is_m, 0.020, 0.022); hi_s = np.where(is_m, 0.088, 0.078)
    omode = spec.get("open_mode", "base")
    if omode == "lo_0":
        o_ok = (op > 0.0) & (op <= hi_s)
    elif omode == "lo_free":
        o_ok = (op > -0.095) & (op <= hi_s)
    elif omode == "hi_95":
        o_ok = (op >= lo_s) & (op <= 0.095)
    elif omode == "hi_free":
        o_ok = (op >= lo_s) & (~mc["d2_is_yizi_tf"]) & mc["d2_buyable_px_tf"]
    else:
        o_ok = tf["o_ok"].to_numpy(bool)

    sc = tf["sc_kpl"].to_numpy(float).copy()
    sp = tf["sp_kpl"].to_numpy(float).copy()
    if nb_mode != "base":
        adj = np.where(nb_raw & (~nb_blk), -tf["f_sp_nbad"].to_numpy(float), 0.0)
        sc += adj; sp += adj
    if spec.get("no_v20_fb20"):
        sc -= tf["f_v20_fb20"].to_numpy(float)
    if spec.get("no_cap90"):
        sc -= tf["f_v18_cap"].to_numpy(float)
    if spec.get("no_outsider20"):
        ao = tf["f_sp_outsider"].to_numpy(float)
        sc -= ao; sp -= ao
    nt3 = sc - tf["f_v18_t3"].to_numpy(float)

    pt = np.ones(n, dtype=bool) if spec.get("no_tight37") else tf["p_tight"].to_numpy(bool)
    l1 = np.ones(n, dtype=bool) if spec.get("no_l1") else tf["pass_l1"].to_numpy(bool)
    l2 = np.ones(n, dtype=bool) if spec.get("no_l2") else tf["pass_l2"].to_numpy(bool)
    l3 = np.ones(n, dtype=bool) if spec.get("no_l3") else tf["pass_l3"].to_numpy(bool)
    nd = np.ones(n, dtype=bool) if spec.get("no_nd") else tf["pass_nd"].to_numpy(bool)
    ac = tf["pass_ac"].to_numpy(bool) | (nb_raw & (~nb_blk))
    w1 = np.ones(n, dtype=bool) if spec.get("no_w1_a18") else (~tf["w1_veto_a18"].to_numpy(bool))

    pur = c_ok & l1 & l2 & ac & pt & w1
    thr = tf["thr_vec"].to_numpy(float)
    mt1 = pur & o_ok & l3 & nd & (sp >= 45.0) & (sc >= thr)
    cat = (tf["notice_hard"] | tf["is_ma"] | tf["is_pioneer_word"] | tf["has_new_term"] | tf["own_new"]).to_numpy(bool)
    mt2 = np.zeros(n, dtype=bool) if spec.get("no_t2") else (
        c_ok & (tf["p_sz"] == 1).to_numpy() & cat & tf["open_pct"].between(0.035, 0.078).to_numpy()
        & (tf["mkt_open_rk"] <= 3).to_numpy() & l2 & pt & w1 & ((tf["dd20_d0"] <= 0.88) | tf["clean_brk60"]).to_numpy()
    )
    mm = mt1 | mt2
    mmon = np.zeros(n, dtype=bool) if spec.get("no_mon") else (pur & is_m & tf["open_pct"].between(0.015, 0.090).to_numpy() & l3 & nd & (sp >= 38.0) & (sc >= thr))
    v18 = mm | mmon
    fb = np.zeros(n, dtype=bool) if spec.get("no_fbdom") else (
        (~v18) & pur & o_ok & l3 & nd & tf["rk_theme"].isin([2, 3]).to_numpy() & (tf["true_buy_rk"] == 1).to_numpy()
        & (tf["xq_pre"] < 4) & (tf["pos20_d0"] <= 0.40) & cat & (~tf["lhb_bad_seat"].to_numpy()) & (nt3 >= 295.0)
    )
    tot = v18 | fb
    sv = np.where(mm, sc + 1000.0, np.where(v18, sc, sc - 500.0))
    if not spec.get("no_struct") and tot.any():
        st_s = tf.loc[tot, ["dt", "rk_theme", "plate", "ts_dom_t1", "ts_dom_plate", "ts_melee", "mkt_open_rk", "notice_hard", "is_ma"]].copy()
        st_s["_sv"] = sv[tot]
        bad_t = {d for d, g in st_s.groupby("dt") if (g["rk_theme"] == 1).any() and 4 <= g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] < 99}
        tot &= (~tf["dt"].isin(bad_t)).to_numpy()
        for d_u, grp in tf[tot].groupby("dt"):
            if bool(grp["ts_dom_t1"].iloc[0]) and not (tf.loc[tot & (tf["dt"] == d_u) & v18, "plate"] == str(grp["ts_dom_plate"].iloc[0])).any():
                tot &= ~((tf["dt"] == d_u).to_numpy() & (tf["rk_theme"] == 3).to_numpy())
            if bool(grp["ts_melee"].iloc[0]):
                tot &= ~((tf["dt"] == d_u).to_numpy() & (tf["mkt_open_rk"].to_numpy() > 2) & (~tf["notice_hard"].to_numpy()) & (~tf["is_ma"].to_numpy()))
    return tot, sc, sv


def eval_1to2_gate_variant(env: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any]:
    spec = spec or {}
    p12, s42, p_trib = env["p12"], env["s42"], env["p_trib"]
    hf, tf = p12["df_h"], p12["df_tf"]

    pass_h, sc_h, sv_h = _compute_masks_h(env, spec)
    sub_h = hf.loc[pass_h].copy()
    sub_h["plate_out"] = sub_h["plate"]
    sub_h["sc_out"] = sc_h[pass_h]; sub_h["sc_sim"] = sc_h[pass_h]
    sub_h["sv_off"] = sv_h[pass_h] - sc_h[pass_h]
    df_hs = s9b._sim_1to2_hist_rows(sub_h, p12["inv12"], s42, p12["h_cache"])
    if not df_hs.empty:
        ex_h = hf.loc[pass_h, ["d2_dt", "c6", "t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"]].drop_duplicates(["d2_dt", "c6"])
        df_hs = df_hs.merge(ex_h, left_on=["dt", "c6"], right_on=["d2_dt", "c6"], how="left").drop(columns=["d2_dt"], errors="ignore")

    pass_t, sc_t, sv_t = _compute_masks_t(env, spec)
    sub_t = tf.loc[pass_t].copy()
    sub_t["plate_out"] = sub_t["plate"]
    sub_t["sc_out"] = sc_t[pass_t]; sub_t["sc_sim"] = sc_t[pass_t]
    sub_t["sv_off"] = sv_t[pass_t] - sc_t[pass_t]
    sub_t["open_lead_kpl"] = sub_t["open_lead"]
    csim = ee.spl._build_tf_sim_context(p_trib, set(sub_t["c6"])) if not sub_t.empty else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    df_ts = s9b._sim_1to2_tf_rows(sub_t, p_trib, p12["tf30_12"], p12["tf80_12"], csim, p12["tf_cache"])
    if not df_ts.empty:
        ex_t = tf.loc[pass_t, ["dt", "c6", "t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"]].drop_duplicates(["dt", "c6"])
        df_ts = df_ts.merge(ex_t, on=["dt", "c6"], how="left")

    df_all = pd.concat([df_hs, df_ts], ignore_index=True) if (not df_hs.empty or not df_ts.empty) else pd.DataFrame()

    # Apply G2_1to2_S1c exit overrides according to s1c_mode
    s1c_mode = spec.get("s1c_mode", "base")
    ov = env["ov_s1c"]
    amt_map = env["mkt_amt_t"]
    if not df_all.empty and s1c_mode != "off":
        for idx, r in df_all.iterrows():
            dt = str(r["dt"])[:10]; c6 = str(r["c6"]).zfill(6)
            k = ("s_1to2", dt, c6)
            if k not in ov:
                continue
            apply = (dt >= "2025-01-01" and amt_map.get(dt, 0.0) >= 1.3) if s1c_mode == "base" else (
                (amt_map.get(dt, 0.0) >= 1.3) if s1c_mode == "all5y_13t" else True
            )
            if apply:
                r80_new = float(ov[k]["var_ret80"])
                old_r30 = float(df_all.at[idx, "net_ret_030"])
                df_all.at[idx, "net_ret_080"] = r80_new
                r30_new = (1.0 + r80_new) / 0.992 * 0.997 - 1.0
                df_all.at[idx, "net_ret_030"] = r30_new
                df_all.at[idx, "exit_dt"] = str(ov[k]["exit_date"])
                df_all.at[idx, "exit_hhmm"] = int(ov[k]["exit_hhmm"])
                pairs = df_all.at[idx, "mtm_pairs_030"]
                if pairs and abs(1.0 + old_r30) > 1e-8:
                    rat = (1.0 + r30_new) / (1.0 + old_r30)
                    new_p = [list(x) for x in pairs]
                    new_p[-1][1] = float(new_p[-1][1]) * rat
                    df_all.at[idx, "mtm_pairs_030"] = new_p

    # Build S6.1 exact ledger: daily top-1 from pass_h+pass_t (incl untrig), single-slot busy_until on triggered
    sim_map = {}
    if not df_all.empty:
        for _, r in df_all.iterrows():
            sim_map[(str(r["dt"])[:10], str(r["c6"]).zfill(6))] = r.to_dict()
    cand_h = sub_h[["d2_dt", "c6", "name", "t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"]].copy()
    cand_h["dt"] = cand_h["d2_dt"].astype(str).str[:10]
    cand_h["sc"] = sc_h[pass_h]; cand_h["sv"] = sv_h[pass_h]
    cand_t = sub_t[["dt", "c6", "name", "t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"]].copy()
    cand_t["dt"] = cand_t["dt"].astype(str).str[:10]
    cand_t["sc"] = sc_t[pass_t]; cand_t["sv"] = sv_t[pass_t]
    cols_c = ["dt", "c6", "name", "sc", "sv", "t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"]
    cand = pd.concat([cand_h[cols_c], cand_t[cols_c]], ignore_index=True)
    cand = cand.sort_values(["dt", "sv", "c6"], ascending=[True, False, True]).drop_duplicates("dt", keep="first")

    s61_rows, busy_until, busy_hhmm = [], "", 0
    for _, cr in cand.iterrows():
        dt, c6 = str(cr["dt"])[:10], str(cr["c6"]).zfill(6)
        sr = sim_map.get((dt, c6))
        if sr is not None and not bool(sr.get("is_untrig", False)):
            if dt < busy_until or (dt == busy_until and busy_hhmm > 925):
                continue
            busy_until = str(sr["exit_dt"])[:10]
            busy_hhmm = int(sr["exit_hhmm"])
            s61_rows.append(sr)
        else:
            s61_rows.append({
                "dt": dt, "exit_dt": dt, "buy_hhmm": 925, "exit_hhmm": 1130,
                "c6": c6, "name": str(cr["name"]), "score": float(cr["sc"]),
                "_sc_use": float(cr["sv"]), "net_ret_080": 0.0, "net_ret_030": 0.0,
                "mtm_pairs_030": None, "is_untrig": True,
                "t1_max_dt": cr["t1_max_dt"], "t1_dt_cnt": cr["t1_dt_cnt"],
                "t1_wave1_dt": cr["t1_wave1_dt"], "t1_wave2_dt": cr["t1_wave2_dt"],
            })
    s61_df = pd.DataFrame(s61_rows)
    top1 = pd.DataFrame()
    if not df_all.empty:
        df_all = df_all.sort_values(["dt", "_sc_use", "sort_key_extra", "c6"], ascending=[True, False, False, True])
        top1 = df_all.drop_duplicates("dt", keep="first").reset_index(drop=True)
    perf = w5c.eval_single_slot_periods_df(df_all, env["cal"], env["c300"])
    return {"df_all": df_all, "top1": top1, "s61_df": s61_df, "perf": perf, "pass_h_n": int(pass_h.sum()), "pass_t_n": int(pass_t.sum())}
