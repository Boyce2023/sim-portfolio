#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g23_10cm_a.py — Gate 2+3 true score-table injection on S4.5 1to2 and 2to3."""
from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

from _g_common import W2A_DIR, is_binary_series
from _g23_helpers import calc_marginal_trade_stats, extract_marginal_rows, judge_ladder_gate23, make_variant_specs
from _t1_gate23_helpers import calc_120bps_from_10cm_ev
import step1_lo_factor_ablation as s1  # noqa: E402


def _attach_mat(df: pd.DataFrame, dt_col: str, c6_col: str, lu: dict, n_f: int, strong_lu: dict, sd_col: str | None = None, prev_map: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    dts = df[dt_col].astype(str).str[:10].tolist()
    c6s = df[c6_col].astype(str).str.zfill(6).tolist()
    if sd_col and sd_col in df.columns:
        sds = df[sd_col].astype(str).str[:10].tolist()
    elif prev_map is not None:
        sds = [prev_map.get(d, "") for d in dts]
    else:
        sds = dts
    z = np.full(n_f, np.nan, dtype=np.float32)
    mat = np.vstack([lu.get((d, c), z) for d, c in zip(dts, c6s)]) if dts else np.zeros((0, n_f), dtype=np.float32)
    sm = np.array([strong_lu.get((sd, c), False) for sd, c in zip(sds, c6s)], dtype=bool)
    return mat, sm


def _pack(strat: str, factor: str, var: str, ev: dict, base_pk: pd.DataFrame | None, cal: list[str]) -> dict[str, Any]:
    row = s1._flatten_ev(strat, var, ev, base_pk)
    row["factor"] = factor
    for ep, sh in [("P1_21_24", "21_24"), ("P2_2025", "25"), ("P5_26_ALL", "26"), ("P6_5Y", "5Y")]:
        row[f"{sh}_wr80"] = ev[ep]["wr80"]
        row[f"{sh}_plr80"] = ev[ep]["plr80"]
    row.update(calc_120bps_from_10cm_ev(ev, cal))
    row.update(calc_marginal_trade_stats(base_pk, ev["_picked"], "dt", "c6", "net_ret_080"))
    return row


def run_1to2_2to3(
    lu: dict, f_cols: list[str], f_meta: dict[str, tuple[bool, bool]], strong_lu: dict,
    s42: dict, ra_full: dict, p_trib: dict, tf30_12: dict, tf80_12: dict, df_d18: pd.DataFrame, key_on: str = "buy_date",
) -> tuple[list[dict], list[dict], list[dict]]:
    cal = s42["cal"]
    rows, verdicts, mtrades = [], [], []
    dt_12h, dt_12t = ("d2_dt", "dt") if key_on == "buy_date" else ("dt_str", "sig_date")
    dt_23 = "dt" if key_on == "buy_date" else "sig_date"

    # 1. 1to2
    d12 = pickle.load(open(W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    mh, smh = _attach_mat(hf, dt_12h, "c6", lu, len(f_cols), strong_lu, "dt_str")
    mt, smt = _attach_mat(tf, dt_12t, "c6", lu, len(f_cols), strong_lu, "sig_date")
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)
    ev0 = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    b0_pk = ev0["_picked"]
    b12 = _pack("1to2", "BASE", "00_BASE", ev0, None, cal)
    rows.append(b12)
    cache12: dict[tuple[bytes, bytes], dict[str, Any]] = {(np.zeros_like(sc_h0).tobytes(), np.zeros_like(sc_t0).tobytes()): ev0}
    for fi, fn in enumerate(f_cols):
        ib, ineg, irk = f_meta[fn]
        sp_h_list = make_variant_specs(mh[:, fi], ib, ineg, smh, False, irk)
        sp_t_map = {nm: (dt_, mk_) for nm, dt_, mk_ in make_variant_specs(mt[:, fi], ib, ineg, smt, False, irk)}
        f_rows = [b12]
        for nm, dh, mkh in sp_h_list:
            dt_, mkt = sp_t_map[nm]
            vh = dh - (0.0 if mkh is None else np.where(mkh, 0.0, 9999.0))
            vt = dt_ - (0.0 if mkt is None else np.where(mkt, 0.0, 9999.0))
            ck = (np.round(vh, 5).tobytes(), np.round(vt, 5).tobytes())
            ev = cache12.get(ck)
            if ev is None:
                ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + vh, sp_h0, nt3_h0 + vh, sc_t0 + vt, sp_t0, nt3_t0 + vt)
                cache12[ck] = ev
            r = _pack("1to2", fn, nm, ev, b0_pk, cal)
            f_rows.append(r)
            if r["drop_n"] + r["add_n"] > 0 and nm in ("POS_+15", "REV_-15", "ALT_PEN_FAKE_-10", "ALT_VETO_FAKE", "ALT_STRONG_VETO"):
                mtrades.extend(extract_marginal_rows("1to2", fn, nm, b0_pk, ev["_picked"]))
        rows.extend(f_rows[1:])
        verdicts.append({"strategy": "1to2", "factor": fn, **judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")})
    del d12

    # 2. 2to3
    d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
    h2, t2 = d23["df_h"], d23["df_tf"]
    m2h, s2mh = _attach_mat(h2, dt_23, "c6", lu, len(f_cols), strong_lu, "sig_date")
    m2t, s2mt = _attach_mat(t2, dt_23, "c6", lu, len(f_cols), strong_lu, "sig_date")
    s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
    ev20 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0, s2t0)
    b20_pk = ev20["_picked"]
    b23 = _pack("2to3", "BASE", "00_BASE", ev20, None, cal)
    rows.append(b23)
    for fi, fn in enumerate(f_cols):
        ib, ineg, irk = f_meta[fn]
        sp_h_list = make_variant_specs(m2h[:, fi], ib, ineg, s2mh, False, irk)
        sp_t_map = {nm: (dt_, mk_) for nm, dt_, mk_ in make_variant_specs(m2t[:, fi], ib, ineg, s2mt, False, irk)}
        f_rows = [b23]
        for nm, dh, mkh in sp_h_list:
            dt_, mkt = sp_t_map[nm]
            vh = dh - (0.0 if mkh is None else np.where(mkh, 0.0, 9999.0))
            vt = dt_ - (0.0 if mkt is None else np.where(mkt, 0.0, 9999.0))
            ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 + vh, s2t0 + vt)
            r = _pack("2to3", fn, nm, ev, b20_pk, cal)
            f_rows.append(r)
            if r["drop_n"] + r["add_n"] > 0 and nm in ("POS_+15", "REV_-15", "ALT_PEN_FAKE_-10", "ALT_VETO_FAKE", "ALT_STRONG_VETO"):
                mtrades.extend(extract_marginal_rows("2to3", fn, nm, b20_pk, ev["_picked"]))
        rows.extend(f_rows[1:])
        verdicts.append({"strategy": "2to3", "factor": fn, **judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")})
    del d23
    return rows, verdicts, mtrades
