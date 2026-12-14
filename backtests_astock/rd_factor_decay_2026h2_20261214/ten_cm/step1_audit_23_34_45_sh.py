#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_audit_23_34_45_sh.py — Dimension A & Dimension B LOO audit for 2to3, 3to4, 4to5, and s_high."""
from __future__ import annotations

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

import _audit_runner as ar  # noqa: E402
import _decay_common as dc  # noqa: E402
import _eval_engines as ee  # noqa: E402


def audit_2to3(cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    p23 = pickle.load(open(dc.CACHE_DIR / "pool_2to3.pkl", "rb"))
    dh, dt = p23["df_h"], p23["df_tf"]
    atoms = list(p23["atom_cols"])
    mh = dh["open_pct"].between(-0.065, 0.025) & (dh["plate_sz"] < 15) & (~dh["w1_veto_a18"]) & dh["net_ret_080"].notna()
    mt = dt["open_pct"].between(-0.065, 0.025) & (dt["plate_sz"] < 15) & dt["core_gate"].fillna(False) & (~dt["w1_veto_a18"]) & dt["net_ret_080"].notna()
    pool_df = pd.concat([dh.loc[mh, ["dt", "net_ret_080", "sv_org_60d", "plate_sz"] + atoms],
                         dt.loc[mt, ["dt", "net_ret_080", "sv_org_60d", "plate_sz"] + atoms]], ignore_index=True)

    # Gate checks in Dim A
    pool_25 = pool_df[pool_df["dt"] >= "2025-01-01"].copy()
    sv_good = pool_25["sv_org_60d"].fillna(0).to_numpy(int) < 20
    extra_g = [("GATE_sv20_25p", pool_25, sv_good, ~sv_good, "sv_org_60d<20 (25+)", "dt")]
    dim_a = ar.run_dim_a_for_strategy("s_2to3", pool_df, atoms, "dt", "net_ret_080", extra_g)

    sch0, sct0 = dh["base_sc"].to_numpy(float), dt["base_sc"].to_numpy(float)
    ev_b = ee.eval_2to3(p23, cal, c300, sch0, sct0)
    n_b = ev_b["P0_5Y"]["n"]
    dim_b: dict[str, Any] = {}
    for col in atoms:
        sch, sct = sch0 - dh[col].to_numpy(float), sct0 - dt[col].to_numpy(float)
        ev_v = ee.eval_2to3(p23, cal, c300, sch, sct)
        ev_eq, off = ar.calibrate_equal_n(n_b, ev_v["P0_5Y"]["n"], lambda o: ee.eval_2to3(p23, cal, c300, sch, sct, thr=90.0 + o))
        dim_b[f"DROP_{col}"] = {"kind": "atom", "factor": col, "periods": ar.summarize_dim_b_pair(ev_b, ev_v, ev_eq, off)}

    for gname, kw in [
        ("GATE_no_sv20", {"sv_max": 999}),
        ("GATE_psz_lt20", {"psz_max": 20}),
        ("GATE_psz_lt999", {"psz_max": 999}),
        ("GATE_no_w1_a18", {"use_w1": False}),
    ]:
        ev_v = ee.eval_2to3(p23, cal, c300, sch0, sct0, **kw)
        dim_b[gname] = {"kind": "gate", "factor": gname, "periods": ar.summarize_dim_b_pair(ev_b, ev_v)}
    return {"baseline": ev_b, "dim_a": dim_a, "dim_b": dim_b, "mother_n": len(pool_df)}


def audit_3to4(cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    p34 = pickle.load(open(dc.CACHE_DIR / "pool_3to4.pkl", "rb"))
    df34 = p34["df_all"]
    atoms = list(p34["atom_cols"])
    m_pool = df34["can_buy"].to_numpy(bool) & df34["bmask"].to_numpy(bool) & (~df34["w1_veto_a18"].to_numpy(bool))
    m_cb_w1 = df34["can_buy"].to_numpy(bool) & (~df34["w1_veto_a18"].to_numpy(bool))
    m_cb_bm = df34["can_buy"].to_numpy(bool) & df34["bmask"].to_numpy(bool)
    extra_g = [
        ("GATE_bmask", df34.loc[m_cb_w1], df34.loc[m_cb_w1, "bmask"].to_numpy(bool), ~df34.loc[m_cb_w1, "bmask"].to_numpy(bool), "bmask==True", "dt"),
        ("GATE_w1_a18", df34.loc[m_cb_bm], ~df34.loc[m_cb_bm, "w1_veto_a18"].to_numpy(bool), df34.loc[m_cb_bm, "w1_veto_a18"].to_numpy(bool), "~w1_veto_a18", "dt"),
    ]
    dim_a = ar.run_dim_a_for_strategy("s_3to4", df34.loc[m_pool], atoms + ["f_T17_to_out"], "dt", "net_ret_080", extra_g)

    sc0 = df34["sc_s45"].to_numpy(float)
    ev_b = ee.eval_3to4(p34, cal, c300, sc0)
    n_b = ev_b["P0_5Y"]["n"]
    dim_b: dict[str, Any] = {}
    for col in atoms:
        sc = sc0 - df34[col].to_numpy(float)
        ev_v = ee.eval_3to4(p34, cal, c300, sc)
        ev_eq, off = ar.calibrate_equal_n(n_b, ev_v["P0_5Y"]["n"], lambda o: ee.eval_3to4(p34, cal, c300, sc, thr=90.0 + o))
        dim_b[f"DROP_{col}"] = {"kind": "atom", "factor": col, "periods": ar.summarize_dim_b_pair(ev_b, ev_v, ev_eq, off)}
    for gname, kw in [("GATE_no_bmask", {"use_bmask": False}), ("GATE_no_w1_a18", {"use_w1": False})]:
        ev_v = ee.eval_3to4(p34, cal, c300, sc0, **kw)
        dim_b[gname] = {"kind": "gate", "factor": gname, "periods": ar.summarize_dim_b_pair(ev_b, ev_v)}
    return {"baseline": ev_b, "dim_a": dim_a, "dim_b": dim_b, "mother_n": int(m_pool.sum())}


def audit_4to5(cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    p45 = pickle.load(open(dc.CACHE_DIR / "pool_4to5.pkl", "rb"))
    df45 = p45["df_all"]
    atoms = list(p45["atom_cols"])
    ibp = df45["in_base_pool"].fillna(False).to_numpy(bool)
    cb = df45["can_buy"].to_numpy(bool)
    nw1 = ~df45["w1_veto_a18"].to_numpy(bool)
    m_pool = cb & ibp & nw1
    extra_g = [
        ("GATE_in_base_pool", df45.loc[cb & nw1], ibp[cb & nw1], ~ibp[cb & nw1], "in_base_pool==True", "dt"),
        ("GATE_w1_a18", df45.loc[cb & ibp], nw1[cb & ibp], ~nw1[cb & ibp], "~w1_veto_a18", "dt"),
    ]
    dim_a = ar.run_dim_a_for_strategy("s_4to5", df45.loc[m_pool], atoms + ["f45_lhb_lh3", "f45_left_obc_turn"], "dt", "net_ret_080", extra_g)

    sc0 = df45["sc_s45"].to_numpy(float)
    ev_b = ee.eval_4to5(p45, cal, c300, sc0)
    n_b = ev_b["P0_5Y"]["n"]
    dim_b: dict[str, Any] = {}
    for col in atoms:
        sc = sc0 - df45[col].to_numpy(float)
        ev_v = ee.eval_4to5(p45, cal, c300, sc)
        ev_eq, off = ar.calibrate_equal_n(n_b, ev_v["P0_5Y"]["n"], lambda o: ee.eval_4to5(p45, cal, c300, sc, thr=114.0 + o))
        dim_b[f"DROP_{col}"] = {"kind": "atom", "factor": col, "periods": ar.summarize_dim_b_pair(ev_b, ev_v, ev_eq, off)}
    for gname, kw in [("GATE_no_base_pool", {"use_base_pool": False}), ("GATE_no_w1_a18", {"use_w1": False})]:
        ev_v = ee.eval_4to5(p45, cal, c300, sc0, **kw)
        dim_b[gname] = {"kind": "gate", "factor": gname, "periods": ar.summarize_dim_b_pair(ev_b, ev_v)}
    return {"baseline": ev_b, "dim_a": dim_a, "dim_b": dim_b, "mother_n": int(m_pool.sum())}


def audit_shigh(cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    psh = pickle.load(open(dc.CACHE_DIR / "pool_shigh.pkl", "rb"))
    hv = psh["df_all"]
    atoms = list(psh["atom_cols"])
    sok = hv["sim_ok"].fillna(False).to_numpy(bool)
    nw1 = ~hv["w1_veto_a18"].to_numpy(bool)
    pool = hv.loc[sok & nw1].copy()
    pool_all = hv.loc[sok].copy()
    extra_g = [
        ("GATE_sweet_bonus", pool, pool["in_pion_sweet"].fillna(False).to_numpy(bool), ~pool["in_pion_sweet"].fillna(False).to_numpy(bool), "in_pion_sweet", "buy_date"),
        ("GATE_us_drop", pool, ~pool["us_drop_veto"].fillna(False).to_numpy(bool), pool["us_drop_veto"].fillna(False).to_numpy(bool), "~us_drop_veto", "buy_date"),
        ("GATE_early_launch", pool, ~pool["early_launch_veto"].fillna(False).to_numpy(bool), pool["early_launch_veto"].fillna(False).to_numpy(bool), "~early_launch_veto", "buy_date"),
        ("GATE_d1_to_le35", pool, pool["d1_to"].fillna(0).to_numpy(float) <= 35.0, pool["d1_to"].fillna(0).to_numpy(float) > 35.0, "d1_to<=35", "buy_date"),
        ("GATE_w1_a18", pool_all, ~pool_all["w1_veto_a18"].to_numpy(bool), pool_all["w1_veto_a18"].to_numpy(bool), "~w1_veto_a18", "buy_date"),
    ]
    dim_a = ar.run_dim_a_for_strategy("s_high", pool, atoms, "buy_date", "net_ret_080", extra_g)

    sc0 = hv["base_v51"].to_numpy(float)
    ev_b = ee.eval_shigh(psh, cal, c300, sc0)
    n_b = ev_b["P0_5Y"]["n"]
    dim_b: dict[str, Any] = {}
    for col in atoms:
        sc = sc0 - hv[col].to_numpy(float)
        ev_v = ee.eval_shigh(psh, cal, c300, sc)
        ev_eq, off = ar.calibrate_equal_n(n_b, ev_v["P0_5Y"]["n"], lambda o: ee.eval_shigh(psh, cal, c300, sc, thr=88.0 + o))
        dim_b[f"DROP_{col}"] = {"kind": "atom", "factor": col, "periods": ar.summarize_dim_b_pair(ev_b, ev_v, ev_eq, off)}
    for gname, fl in [
        ("GATE_no_sweet", {"no_sweet": True}), ("GATE_no_us", {"no_us": True}),
        ("GATE_no_early", {"no_early": True}), ("GATE_no_sreg", {"no_sreg": True}),
        ("GATE_no_tox", {"no_tox": True}), ("GATE_no_exreg5", {"no_exreg5": True}),
        ("GATE_no_lh1", {"no_lh1": True}), ("GATE_no_d1to", {"no_d1to": True}),
        ("GATE_no_cb", {"no_cb": True}), ("GATE_no_w1_a18", {"no_w1": True}),
    ]:
        ev_v = ee.eval_shigh(psh, cal, c300, sc0, flags=fl)
        dim_b[gname] = {"kind": "gate", "factor": gname, "periods": ar.summarize_dim_b_pair(ev_b, ev_v)}
    return {"baseline": ev_b, "dim_a": dim_a, "dim_b": dim_b, "mother_n": len(pool)}


def main() -> None:
    t0 = time.time()
    meta = pickle.load(open(dc.CACHE_DIR / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]
    res = {
        "s_2to3": audit_2to3(cal, c300),
        "s_3to4": audit_3to4(cal, c300),
        "s_4to5": audit_4to5(cal, c300),
        "s_high": audit_shigh(cal, c300),
    }
    pickle.dump(res, open(dc.CACHE_DIR / "part1_results.pkl", "wb"))
    for k, v in res.items():
        print(f"[{k}] mother_n={v['mother_n']} dim_a={len(v['dim_a'])} dim_b={len(v['dim_b'])}", flush=True)
    print(f"[step1 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
