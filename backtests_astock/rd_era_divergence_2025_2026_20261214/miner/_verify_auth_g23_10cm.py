#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_auth_g23_10cm.py — 5-period + turnover-regime verification for mined AUTH_G23 10cm/shigh clues."""
from __future__ import annotations

import json
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _miner_common import SIM
from _verify_auth_g23_helpers import eval_picked_5seg

G14_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
HD_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
for _p in (G14_DIR, W2A_DIR, W2C_DIR, HD_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _g23_10cm_a import _attach_mat  # noqa: E402
from _g23_helpers import make_variant_specs  # noqa: E402
from _g23_shigh import _eval_shigh  # noqa: E402
import _hd_common as hdc  # noqa: E402
import _w2c_lib as w2c  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402


def verify_auth_10cm_shigh(
    clues: list[dict[str, Any]], lu: dict, f_cols: list[str], f_meta: dict, strong_lu: dict, amt_map: dict[str, float]
) -> list[dict[str, Any]]:
    fidx = {c: i for i, c in enumerate(f_cols)}
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    cal_all = [str(d)[:10] for d in s42["cal"]]
    prev_map = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    by_s: dict[str, list[dict[str, Any]]] = {}
    for c in clues:
        by_s.setdefault(c["strategy"], []).append(c)
    out: list[dict[str, Any]] = []

    if "2to3" in by_s:
        ra_full = pickle.load(open(REBUILD_PKL, "rb"))
        p_trib = pickle.load(open(TRIB_PKL, "rb"))
        df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
        d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
        h2, t2 = d23["df_h"], d23["df_tf"]
        m2h, s2mh = _attach_mat(h2, "dt", "c6", lu, len(f_cols), strong_lu, "sig_date")
        m2t, s2mt = _attach_mat(t2, "dt", "c6", lu, len(f_cols), strong_lu, "sig_date")
        s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
        ev_b = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0, s2t0)
        for c in by_s["2to3"]:
            fi = fidx[c["factor"]]
            ib, ineg, irk = f_meta[c["factor"]]
            sh_m = {nm: (d_, mk_) for nm, d_, mk_ in make_variant_specs(m2h[:, fi], ib, ineg, s2mh, False, irk)}
            st_m = {nm: (d_, mk_) for nm, d_, mk_ in make_variant_specs(m2t[:, fi], ib, ineg, s2mt, False, irk)}
            dh, mkh = sh_m[c["variant"]]
            dt_, mkt = st_m[c["variant"]]
            vh = dh - (0.0 if mkh is None else np.where(mkh, 0.0, 9999.0))
            vt = dt_ - (0.0 if mkt is None else np.where(mkt, 0.0, 9999.0))
            ev_v = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 + vh, s2t0 + vt)
            out.append({**c, "g23_5seg": eval_picked_5seg(ev_b["_picked"], ev_v["_picked"], amt_map)})

    for snm, pkl_n, sc_fn, ev_fn in [
        ("3to4_S45", "w2a_3to4_data.pkl", lambda d: (d["base_sc"] - d["f_T17_to_out"] - d["f_U01_pos20"] + np.where(d["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float), s1.eval_3to4_variant),
        ("4to5_S45", "w2a_4to5_data.pkl", lambda d: (d["base_sc"] - (d["f45_lhb_lh3"] + d["f45_left_obc_turn"] + 0.5 * d["f45_lhb_quant_sell"])).to_numpy(float), s1.eval_4to5_variant),
    ]:
        if snm not in by_s:
            continue
        pack = pickle.load(open(W2A_DIR / f"_cache/{pkl_n}", "rb"))
        df = pack["df_all"]
        m, sm = _attach_mat(df, "dt", "c6", lu, len(f_cols), strong_lu, "sig_date" if snm == "3to4_S45" else None, None if snm == "3to4_S45" else prev_map)
        sc0 = sc_fn(df)
        ev_b = ev_fn(pack, s42, sc0)
        for c in by_s[snm]:
            fi = fidx[c["factor"]]
            ib, ineg, irk = f_meta[c["factor"]]
            sp_m = {nm: (d_, mk_) for nm, d_, mk_ in make_variant_specs(m[:, fi], ib, ineg, sm, False, irk)}
            dlt, mk = sp_m[c["variant"]]
            v = dlt - (0.0 if mk is None else np.where(mk, 0.0, 9999.0))
            ev_v = ev_fn(pack, s42, sc0 + v)
            out.append({**c, "g23_5seg": eval_picked_5seg(ev_b["_picked"], ev_v["_picked"], amt_map)})

    if "s_high_S45" in by_s:
        hv = pickle.load(open(W2C_DIR / "_cache/shigh_119_sim.pkl", "rb")).copy()
        hv["sig_date"] = hv["sig_date" if "sig_date" in hv.columns else "d1"].astype(str).str[:10]
        hv["buy_date"] = hv["buy_date"].astype(str).str[:10]
        hv["code6"] = hv["code6" if "code6" in hv.columns else "code"].astype(str).str.zfill(6)
        hv_ok = hv[hv["sim_ok"].astype(bool)].copy().reset_index(drop=True)
        px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
        cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
        hs_map, _, _ = hdc.load_hs300_nav()
        veto0 = (
            (hv_ok["op2"] > 0.045) | (hv_ok["op2"] < -0.065) | hv_ok["s_reg"].fillna(False).astype(bool) | hv_ok["tox"].fillna(False).astype(bool)
            | (hv_ok["ex_reg5"].fillna(0) >= 2) | (hv_ok["lh1"].fillna(0) >= 3) | hv_ok["us_drop_veto"].fillna(False).astype(bool)
            | hv_ok["early_launch_veto"].fillna(False).astype(bool) | (hv_ok["d1_to"].fillna(0.0) > 35.0)
            | hv_ok["zdjk_active"].fillna(False).astype(bool) | (hv_ok["reg_letter_10d"].fillna(0) > 0)
            | (hv_ok["space_10d100_t1"].fillna(100.0) <= 0.0) | (hv_ok["space_30d200_t1"].fillna(200.0) <= 18.0)
        ).to_numpy(bool)
        sc0 = hv_ok["base_v51"].to_numpy(float)
        mat, sm = _attach_mat(hv_ok, "buy_date", "code6", lu, len(f_cols), strong_lu, "sig_date")
        _, b_pk = _eval_shigh(hv_ok, sc0, veto0, cal_5y, hs_map, "BASE", "00_BASE", None)
        for c in by_s["s_high_S45"]:
            fi = fidx[c["factor"]]
            ib, ineg, irk = f_meta[c["factor"]]
            sp_m = {nm: (d_, mk_) for nm, d_, mk_ in make_variant_specs(mat[:, fi], ib, ineg, sm, False, irk)}
            dlt, mk = sp_m[c["variant"]]
            vt = veto0 if mk is None else (veto0 | (~mk))
            _, v_pk = _eval_shigh(hv_ok, sc0 + dlt, vt, cal_5y, hs_map, c["factor"], c["variant"], b_pk)
            out.append({**c, "g23_5seg": eval_picked_5seg(b_pk, v_pk, amt_map, "buy_date", "code6", "net_ret")})
    return out
