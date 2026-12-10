#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_verify_and_cache.py — Precompute expanded Track 1 caches & assert exact Wave 5B 00_BASE_S44 parity."""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _t1_2to3_pool as p23l  # noqa: E402
import _t1_34_45_12_pool as p34l  # noqa: E402
import _t1_4to5_pool as p45l  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402
import _w2a_common as wc  # noqa: E402
from _s7b_common import REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402


def main() -> None:
    t0 = time.time()
    print("[Step0] Loading Wave5BContext & S42/TRIB/REBUILD assets...", flush=True)
    ctx = w5e.Wave5BContext()
    p0 = ctx.eval_override("00_BASE_S44_PASS", "s_2to3", ctx.comp["pack"]["d30_9"][ctx.comp["pack"]["d30_9"]["sid"] == "s_2to3"], ctx.comp["pack"]["d80_9"][ctx.comp["pack"]["d80_9"]["sid"] == "s_2to3"])
    print(f"[Parity 00_BASE_S44] M2={p0['m2_80x']} MDD={p0['m2_mdd%']} | M3={p0['m3_80x']} MDD={p0['m3_mdd%']} | 26OOS={p0['oos26_80x']} WR={p0['oos26_wr%']}", flush=True)
    assert abs(p0["m2_80x"] - 21120.31) < 0.05 and abs(p0["m3_80x"] - 92951.44) < 0.05 and abs(p0["oos26_80x"] - 381.61) < 0.05

    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
    sfc, _ = wc.load_sfc_wave_features()

    p23_p = tc.CACHE_DIR / "p23_exp.pkl"
    if p23_p.exists() and "--force" not in __import__("sys").argv and "--force23" not in __import__("sys").argv:
        p23_exp = pickle.load(open(p23_p, "rb"))
        print("[Step0] Reusing cached p23_exp.pkl", flush=True)
    else:
        d23_orig = pickle.load(open(tc.W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
        p23_exp = p23l.build_expanded_2to3_pool(s42, ra_full, p_trib, df_d18, d23_orig, ctx.zdjk_fn, ctx.raw_pit["ice_3d_max"])
        pickle.dump(p23_exp, open(p23_p, "wb"))

    # Verify s_2to3 BASE parity through patcher
    o23_30, o23_80 = pat.build_2to3_override(ctx, p23_exp)
    r23 = ctx.eval_override("2to3_BASE_CHK", "s_2to3", o23_30, o23_80)
    print(f"[Parity 2to3] M2 drop/add={r23['m2_drop']}/{r23['m2_add']} 80x={r23['m2_80x']} | M3 drop/add={r23['m3_drop']}/{r23['m3_add']} 80x={r23['m3_80x']}", flush=True)
    assert r23["m2_drop"] == 0 and r23["m2_add"] == 0 and r23["m3_drop"] == 0 and r23["m3_add"] == 0

    p34_p = tc.CACHE_DIR / "p34_exp.pkl"
    if p34_p.exists() and "--force" not in __import__("sys").argv:
        p34_obj = pickle.load(open(p34_p, "rb"))
        trig_cache, pe34_fake_ut = p34_obj["trig_cache"], p34_obj["pe34_fake_ut"]
        print("[Step0] Reusing cached p34_exp.pkl", flush=True)
    else:
        d34 = pickle.load(open(tc.W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
        df34_all, df34_low = p34l.enrich_3to4_and_build_lowopen(d34, s42, ra_full)
        d34_enr = {**d34, "df_all": df34_all}
        trig_cache = p34l.build_3to4_trig_cache(d34_enr, s42, ra_full, p_trib)
        pe34_fake_ut = {(str(r.dt)[:10], str(r.c6).zfill(6)) for r in df34_all[(df34_all["sim_src"] == "pe34") & (~df34_all["can_buy"])].itertuples(index=False)}
        pickle.dump({"trig_cache": trig_cache, "df34_low": df34_low, "pe34_fake_ut": pe34_fake_ut}, open(p34_p, "wb"))

    o34_30, o34_80 = pat.build_3to4_override(ctx, trig_cache[0.065], pe34_fake_ut)
    r34 = ctx.eval_override("3to4_BASE_CHK", "s_3to4", o34_30, o34_80)
    print(f"[Parity 3to4] M2 drop/add={r34['m2_drop']}/{r34['m2_add']} 80x={r34['m2_80x']} | M3 drop/add={r34['m3_drop']}/{r34['m3_add']} 80x={r34['m3_80x']}", flush=True)
    assert r34["m2_drop"] == 0 and r34["m2_add"] == 0 and r34["m3_drop"] == 0 and r34["m3_add"] == 0

    p45_p = tc.CACHE_DIR / "p45_exp.pkl"
    if p45_p.exists() and "--force" not in __import__("sys").argv:
        df45_exp = pickle.load(open(p45_p, "rb"))
        print("[Step0] Reusing cached p45_exp.pkl", flush=True)
    else:
        d45 = pickle.load(open(tc.W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))
        df45_exp = p45l.build_4to5_exp_pool(d45, s42, ra_full, p_trib, sfc)
        pickle.dump(df45_exp, open(p45_p, "wb"))

    m_45_base = df45_exp["in_base_pool"].to_numpy(bool)
    o45_30, o45_80 = pat.build_4to5_override(ctx, df45_exp, thr=114.0, extra_mask=m_45_base)
    r45 = ctx.eval_override("4to5_BASE_CHK", "s_4to5", o45_30, o45_80)
    print(f"[Parity 4to5] M2 drop/add={r45['m2_drop']}/{r45['m2_add']} 80x={r45['m2_80x']} | M3 drop/add={r45['m3_drop']}/{r45['m3_add']} 80x={r45['m3_80x']}", flush=True)
    assert r45["m2_drop"] == 0 and r45["m2_add"] == 0 and r45["m3_drop"] == 0 and r45["m3_add"] == 0

    d12_p = tc.CACHE_DIR / "d12_lite.pkl"
    if d12_p.exists() and "--force" not in __import__("sys").argv:
        d12_lite = pickle.load(open(d12_p, "rb"))
        print("[Step0] Reusing cached d12_lite.pkl", flush=True)
    else:
        d12 = pickle.load(open(tc.W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
        tf30_12 = dict(d12["tf30_12"])
        tf80_12 = dict(d12["tf80_12"])
        hc, tc_m = p34l.build_1to2_exp_sim_cache(d12, s42, p_trib, tf30_12, tf80_12)
        df12_tf = p34l.attach_1to2_tf_tightness(d12["df_tf"])
        d12_lite = {
            "df_h": d12["df_h"], "df_tf": df12_tf, "atom_cols": d12["atom_cols"],
            "h_cache": hc, "tf_cache": tc_m, "tf30_12": tf30_12, "tf80_12": tf80_12,
        }
        pickle.dump(d12_lite, open(d12_p, "wb"))

    o12_30, o12_80 = pat12.build_1to2_override(ctx, d12_lite)
    r12 = ctx.eval_override("1to2_BASE_CHK", "s_1to2", o12_30, o12_80)
    print(f"[Parity 1to2] M2 drop/add={r12['m2_drop']}/{r12['m2_add']} 80x={r12['m2_80x']} | M3 drop/add={r12['m3_drop']}/{r12['m3_add']} 80x={r12['m3_80x']}", flush=True)
    assert r12["m2_drop"] == 0 and r12["m2_add"] == 0 and r12["m3_drop"] == 0 and r12["m3_add"] == 0
    print(f"[Step0 COMPLETE in {time.time()-t0:.1f}s] All 4 caches built & verified 0-diff parity!", flush=True)


if __name__ == "__main__":
    main()
