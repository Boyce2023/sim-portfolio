#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_joint_cache.py — Build unified 5Y Wave B2 joint cache & verify exact Wave 5B BASE parity."""
from __future__ import annotations

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _t2_common as t2  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import part1_shigh_boundary_slope as p1s  # noqa: E402
import part2_fangong_boundary_slope as p2f  # noqa: E402
import part4_s5ban_abn12_boundary_slope as p4s  # noqa: E402
import run_wave5b_audit as w5b  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


def main() -> None:
    t0 = time.time()
    print("[Step0] Loading Track 3 cache & Wave 5B context...", flush=True)
    t3 = pickle.load(open(jwc.T3_DIR / "_cache_track3.pkl", "rb"))
    ctx = t2.load_w5b_context()
    comp, assets = ctx["comp"], ctx["assets"]
    raw_pit, prev_all = ctx["raw_pit"], ctx["prev_all"]

    # Build pre-A3/A4 non20 baseline pools (keep A1_zdjk & A2_letter_all)
    cfg_m2 = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cfg_m3 = wb.cfg_full(s6_u5_abn12_p14=False)
    orig_w1 = list(wb.W1_RULES)
    try:
        wb.W1_RULES = ["A1_zdjk", "A2_letter_all"]
        d80_2_pre, pm_h, sp_h = w5b._build_2124_df(comp, cfg_m2, "080", "2021-11-16")
        d80_3_pre, pm_l, sp_l = wb.build_step_dfs(comp, cfg_m3, "TrackB_Tier0_SZ", "080")
    finally:
        wb.W1_RULES = orig_w1

    non20_m2 = d80_2_pre[~d80_2_pre["sid"].isin(wb.RANGLU_SIDS)].copy()
    non20_m3 = d80_3_pre[~d80_3_pre["sid"].isin(wb.RANGLU_SIDS)].copy()
    non20_all = pd.concat([non20_m2, non20_m3], ignore_index=True)

    # Track 1 caches
    p23 = pickle.load(open(jwc.T1_DIR / "_cache/p23_exp.pkl", "rb"))
    p34 = pickle.load(open(jwc.T1_DIR / "_cache/p34_exp.pkl", "rb"))
    p45 = pickle.load(open(jwc.T1_DIR / "_cache/p45_exp.pkl", "rb"))
    d12 = pickle.load(open(jwc.T1_DIR / "_cache/d12_lite.pkl", "rb"))
    d12.pop("_base_eval", None)

    # Track 2: s_high 119 unbounded + s_fangong rebuilt + precomputed wide waves + s_abn12
    print("[Step0] Preparing s_high unbounded & s_fangong 5Y tables...", flush=True)
    px_b = pickle.load(open(jwc.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    lu_5m = p1s.w2c.load_5m_lookup()
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    sh_hv = p1s.prepare_shigh_unbounded(px_b, lu_5m, cal_5y)

    mkt, c20, px20 = p2f.build_fangong_5y_tables()
    tf_dbc = assets["P"]["tf_data_full"]["daily_by_code"]
    fg_variants: dict[tuple[bool, bool, bool], pd.DataFrame] = {}
    for dd5 in (False, True):
        for cy325 in (False, True):
            for cd7 in (False, True):
                _, f80, _ = p2f.build_fangong_baskets(
                    mkt, c20,
                    cy_thr=0.0325 if cy325 else 0.035,
                    dd_thr=-0.05 if dd5 else -0.06,
                    cool_days=7 if cd7 else 8,
                    tf_daily_by_code=tf_dbc,
                )
                if not f80.empty:
                    f80["mkt_ice_3d_max"] = f80["sig_date"].map(raw_pit["ice_3d_max"]).fillna(0).astype(int)
                fg_variants[(dd5, cy325, cd7)] = f80

    print("[Step0] Building reset-fixed s_abn12 unbounded pool...", flush=True)
    abn12_m80 = p4s.build_abn12_unbounded_with_reset_fix(ctx)

    import _t1_wave5b_eval as w5e  # noqa: E402
    ref30 = w5e.sh2a.build_ref_lookups(comp["pack"]["d30_9"])
    ref80 = w5e.sh2a.build_ref_lookups(comp["pack"]["d80_9"])

    base_pkg: dict[str, Any] = {
        "raw_pit": raw_pit,
        "zd_df": ctx["zd_df"],
        "cal_all": ctx["cal_all"],
        "prev_all": prev_all,
        "cal_h": t3["cal_h"],
        "cal_l": t3["cal_l"],
        "b_h80": t3["b_h80"],
        "b_l80": t3["b_l80"],
        "rb_h80": t3["rb_h80"],
        "rb_l80": t3["rb_l80"],
        "pm_h": pm_h,
        "sp_h": sp_h,
        "pm_l": pm_l,
        "sp_l": sp_l,
        "ref30": ref30,
        "ref80": ref80,
        "dm": comp["dm"],
        "abn_cache": {},
        "d21_80": t3["d21"]["sim80"],
        "d25_80": t3["d25_80"],
        "pack_1to2_80": non20_all[non20_all["sid"] == "s_1to2"].copy(),
        "pack_2to3_80": non20_all[non20_all["sid"] == "s_2to3"].copy(),
        "pack_3to4_80": non20_all[non20_all["sid"] == "s_3to4"].copy(),
        "pack_4to5_80": non20_all[non20_all["sid"] == "s_4to5"].copy(),
        "pack_sh80": non20_all[non20_all["sid"] == "s_high"].copy(),
        "pack_fg80": non20_all[non20_all["sid"] == "s_fangong"].copy(),
        "pack_other_m2": non20_m2[~non20_m2["sid"].isin({"s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong"})].copy(),
        "pack_other_m3": non20_m3[~non20_m3["sid"].isin({"s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong"})].copy(),
        "d12": d12,
        "p23": p23,
        "p34": p34,
        "p45": p45,
        "sh_hv": sh_hv,
        "fg_variants": fg_variants,
        "px20": px20,
        "abn12_m80": abn12_m80,
        "d4_30": comp["d4_oct"][0],
        "d4_80": comp["d4_oct"][1],
    }

    # Verify exact Wave 5B baseline parity via _jw_assembler
    import _jw_assembler as jwa  # noqa: E402
    base_pkg["assets"] = assets
    base_pkg["zdjk_fn"] = ctx["zdjk_fn"]
    v80_m2, v80_m3 = jwa.assemble_joint_dfs(base_pkg)
    row_chk, _, _ = jwe.eval_joint_portfolio("00_BASE_PARITY", base_pkg, assets, v80_m2, v80_m3, "arch_a")
    print(f"[Step0 Parity] M2={row_chk['m2_80x']} (mdd {row_chk['m2_mdd%']}%), M3={row_chk['m3_80x']} (26OOS {row_chk['oos26_80x']}, mdd {row_chk['m3_mdd%']}%)")
    assert abs(row_chk["m2_80x"] - 21120.31) < 0.05, f"M2 mismatch: {row_chk}"
    assert abs(row_chk["m3_80x"] - 92951.44) < 0.05, f"M3 mismatch: {row_chk}"
    assert abs(row_chk["oos26_80x"] - 381.61) < 0.05, f"26 OOS mismatch: {row_chk}"

    # Strip unpicklable / redundant runtime objects before dumping
    base_pkg.pop("assets", None)
    base_pkg.pop("zdjk_fn", None)
    base_pkg["d12"].pop("_base_eval", None)
    base_pkg.pop("_s12_eval_cache", None)
    out_p = jwc.CACHE_DIR / "_cache_joint.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(base_pkg, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step0 DONE in {time.time()-t0:.1f}s] Saved {out_p.name} ({out_p.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
