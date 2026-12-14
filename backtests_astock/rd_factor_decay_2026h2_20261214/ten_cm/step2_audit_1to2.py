#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_audit_1to2.py — Dimension A & Dimension B LOO audit for s_1to2 (36 atoms + 10 gates)."""
from __future__ import annotations

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

import _audit_runner as ar  # noqa: E402
import _decay_common as dc  # noqa: E402
import _eval_engines as ee  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL  # noqa: E402


def build_1to2_dim_a_df(p12: dict[str, Any]) -> pd.DataFrame:
    hf, tf = p12["df_h"], p12["df_tf"]
    atoms = list(p12["atom_cols"])
    hc, tcm = p12["h_cache"], p12["tf_cache"]
    tf30, tf80 = p12["tf30_12"], p12["tf80_12"]
    rows = []
    mh = p12["m_h"] & (~hf["w1_veto_a18"].to_numpy(bool))
    for i in np.flatnonzero(mh):
        r = hf.iloc[i]
        dt, c6 = str(r["d2_dt"])[:10], str(r["c6"]).zfill(6)
        sm = hc.get((dt, c6, False)) or hc.get((dt, c6, True))
        if sm is not None:
            rows.append({"dt": dt, "net_ret_080": float(sm["net_ret_080"]), **{c: float(r[c]) for c in atoms}})
    mt = p12["m_t"] & (~tf["w1_veto_a18"].to_numpy(bool))
    for i in np.flatnonzero(mt):
        r = tf.iloc[i]
        dt, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
        k = (dt, c6)
        if k in tf30 and not bool(tf30[k].get("is_untrig", False)):
            r30 = float(tf30[k]["net_ret"])
            r80 = float(tf80.get(k, (1.0 + r30) / 0.997 * 0.992 - 1.0))
            rows.append({"dt": dt, "net_ret_080": r80, **{c: float(r[c]) for c in atoms}})
        else:
            sm = tcm.get((dt, c6, False)) or tcm.get((dt, c6, True))
            if sm is not None:
                r80 = float(sm.get("r80", sm.get("net_ret_080")))
                rows.append({"dt": dt, "net_ret_080": r80, **{c: float(r[c]) for c in atoms}})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    meta = pickle.load(open(dc.CACHE_DIR / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    p12 = pickle.load(open(dc.CACHE_DIR / "pool_1to2.pkl", "rb"))

    pool_df = build_1to2_dim_a_df(p12)
    atoms = list(p12["atom_cols"])
    dim_a = ar.run_dim_a_for_strategy("s_1to2", pool_df, atoms, "dt", "net_ret_080")

    hf, tf = p12["df_h"], p12["df_tf"]
    sch0, sph0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3h0 = sch0 - hf["f_v18_t3"].to_numpy(float)
    sct0, spt0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3t0 = sct0 - tf["f_v18_t3"].to_numpy(float)

    ev_b = ee.eval_1to2(p12, s42, p_trib, cal, c300, sch0, sph0, nt3h0, sct0, spt0, nt3t0)
    n_b = ev_b["P0_5Y"]["n"]
    dim_b: dict[str, Any] = {}
    for col in atoms:
        vh, vt = hf[col].to_numpy(float), tf[col].to_numpy(float)
        sch, sct = sch0 - vh, sct0 - vt
        sph = sph0 - (vh if col.startswith("f_sp_") else (0.5 * vh if col == "f_yizi_gran" else 0.0))
        spt = spt0 - (vt if col.startswith("f_sp_") else (0.5 * vt if col == "f_yizi_gran" else 0.0))
        nt3h = sch if col == "f_v18_t3" else (sch - hf["f_v18_t3"].to_numpy(float))
        nt3t = sct if col == "f_v18_t3" else (sct - tf["f_v18_t3"].to_numpy(float))
        ev_v = ee.eval_1to2(p12, s42, p_trib, cal, c300, sch, sph, nt3h, sct, spt, nt3t)
        ev_eq, off = ar.calibrate_equal_n(n_b, ev_v["P0_5Y"]["n"],
                                          lambda o: ee.eval_1to2(p12, s42, p_trib, cal, c300, sch, sph, nt3h, sct, spt, nt3t, thr_off=o))
        dim_b[f"DROP_{col}"] = {"kind": "atom", "factor": col, "periods": ar.summarize_dim_b_pair(ev_b, ev_v, ev_eq, off)}

    for gname, fl in [
        ("GATE_no_tight", {"no_tight": True}), ("GATE_no_l1", {"no_l1": True}),
        ("GATE_no_l2", {"no_l2": True}), ("GATE_no_l3", {"no_l3": True}),
        ("GATE_no_nd", {"no_nd": True}), ("GATE_no_mon", {"no_mon": True}),
        ("GATE_no_fbdom", {"no_fbdom": True}), ("GATE_no_t2", {"no_t2": True}),
        ("GATE_no_struct", {"no_struct": True}), ("GATE_no_w1_a18", {"no_w1": True}),
    ]:
        ev_v = ee.eval_1to2(p12, s42, p_trib, cal, c300, sch0, sph0, nt3h0, sct0, spt0, nt3t0, flags=fl)
        dim_b[gname] = {"kind": "gate", "factor": gname, "periods": ar.summarize_dim_b_pair(ev_b, ev_v)}

    res = {"s_1to2": {"baseline": ev_b, "dim_a": dim_a, "dim_b": dim_b, "mother_n": len(pool_df)}}
    pickle.dump(res, open(dc.CACHE_DIR / "part2_1to2_results.pkl", "wb"))
    print(f"[step2 1to2 DONE] mother_n={len(pool_df)} dim_a={len(dim_a)} dim_b={len(dim_b)} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
