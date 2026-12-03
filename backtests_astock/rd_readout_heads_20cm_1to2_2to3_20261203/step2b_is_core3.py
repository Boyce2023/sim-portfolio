#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_is_core3.py
STRICTLY IN-SAMPLE (<= 2024-12-31) deep readout-head discovery for 20cm, 1to2, 2to3.
Zero 2025-2026 data is read or inspected!
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
RD036_P2 = SIM / "backtests_astock2/rd036_highorder_3way_4way_20261126/part2_other5"
for _p in (OUT_DIR, RD036_P2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_rd036 as cm  # noqa: E402
from is_sim_utils import close_gap_flip_rank, eval_collision_flip, eval_trades, sim_1slot_generic  # noqa: E402

IS_CUT = "2024-12-31"


def test_20cm_is(d20: pd.DataFrame) -> dict[str, Any]:
    d = d20.copy()
    d["sc_base"] = d["sc_v23"]
    d["sc_sum"] = d["sc_v23"] + d["delta_thm"]
    d["sc_v231_rk"] = np.where(d["elig_v231"], d["sc_base"], -999.0)

    # 1. Edge slice audit [76, 80) (or < thr_v231) vs Elig >= 80
    print("\n=== [IS 20cm] EDGE [76, thr) & TOXIC >= thr SUB-SLICES ===", flush=True)
    edge = d[(d["sc_base"] >= 76.0) & (d["sc_base"] < d["thr_v231"])].copy()
    for nm, m in [
        ("Edge[76,thr)_All", np.ones(len(edge), dtype=bool)),
        ("Edge_Q12_NoBrk", (edge["any_q12"] == 1) & (edge["bs_brk"] == 0)),
        ("Edge_Q1_NoBrk_Sp>=1.5", (edge["any_q1"] == 1) & (edge["bs_brk"] == 0) & (edge["bs_sp"] >= 1.5)),
        ("Edge_AnyBcn08", edge["any_bcn08"] == 1),
        ("Edge_AnyBcn05", edge["any_bcn05"] == 1),
        ("Edge_RkRot>=0.8", edge["bs_rk_rot"] >= 0.80),
        ("Edge_DualT4>=55_NoBrk", (edge["dual_t4"] >= 55.0) & (edge["bs_brk"] == 0)),
        ("Edge_NoOthYz_RkRot>=0.7", (edge["bs_oth_yz_sh"] <= 0.00025) & (edge["bs_rk_rot"] >= 0.70)),
    ]:
        ev = eval_trades(edge[m])
        print(f"  {nm:26s} | n={ev['n']:3d} wr={ev['wr']:4.1f}% mean={ev['mean']:+5.2f}% nk={ev['nuke']:4.1f}%")

    el = d[d["elig_v231"]].copy()
    print("\n--- [IS 20cm] Elig V23.1 (n=153) Toxic Veto & Bonus Tests ---", flush=True)
    b_s1 = eval_trades(sim_1slot_generic(el, "sc_base", strict_gt=True))
    b_ew = eval_trades(el.sort_values(["buy_date", "sc_base", "c6"], ascending=[True, False, True]).groupby("buy_date").head(1))
    print(f"  Base_V231_Elig             | 1S: n={b_s1['n']:3d} wr={b_s1['wr']:4.1f}% mean={b_s1['mean']:+5.2f}% mult={b_s1['mult']:6.2f}x mdd={b_s1['mdd']:4.1f}% | Top1EW={b_ew['mult']:7.2f}x")

    tests = [
        ("Drop_BsBrk", el[el["bs_brk"] == 0], "sc_base"),
        ("Drop_AnyBrk", el[el["any_brk"] == 0], "sc_base"),
        ("Drop_Q4Bleed", el[el["any_q4"] == 0], "sc_base"),
        ("Drop_BsQ4", el[el["bs_is_q4"] == 0], "sc_base"),
        ("Drop_OthYz>=0.0003", el[el["bs_oth_yz_sh"] < 0.0003], "sc_base"),
        ("Drop_OthYz>=0.00035", el[el["bs_oth_yz_sh"] < 0.00035], "sc_base"),
        ("Drop_ExtYz>=0.0005", el[el["bs_ext_yz_sh"] < 0.0005], "sc_base"),
        ("Drop_Cw>=4", el[el["bs_cw"] < 4], "sc_base"),
        ("Drop_Cw>=4_And_OthYz>=3e-4", el[~((el["bs_cw"] >= 4) & (el["bs_oth_yz_sh"] >= 0.0003))], "sc_base"),
    ]
    for nm, sub, rkc in tests:
        s1 = eval_trades(sim_1slot_generic(sub, rkc, strict_gt=True))
        ew = eval_trades(sub.sort_values(["buy_date", rkc, "c6"], ascending=[True, False, True]).groupby("buy_date").head(1))
        print(f"  {nm:26s} | 1S: n={s1['n']:3d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:6.2f}x mdd={s1['mdd']:4.1f}% | Top1EW={ew['mult']:7.2f}x")

    # 2. Multi-stock collision tie-breakers & close-gap flips on Elig V23.1 AND Base80
    print("\n--- [IS 20cm] Multi-Stock Collision & Close-Gap Flip Tests (V23.1 Elig) ---", flush=True)
    el["rk_cg_g5_d8"] = close_gap_flip_rank(el, "sc_base", "dual_t4", gap_max=5.0, ml_diff_min=8.0, require_brk_clean=True)
    el["rk_cg_g5_d6_nb"] = close_gap_flip_rank(el, "sc_base", "dual_t4_nb", gap_max=5.0, ml_diff_min=6.0, require_brk_clean=True)
    el["rk_cg_g4_d6"] = close_gap_flip_rank(el, "sc_base", "dual_t4", gap_max=4.0, ml_diff_min=6.0, require_brk_clean=True)
    el["rk_cg_g6_d10"] = close_gap_flip_rank(el, "sc_base", "dual_t4", gap_max=6.0, ml_diff_min=10.0, require_brk_clean=True)
    el["rk_cg_g5_bcn"] = np.where((el["any_bcn08"] == 1), el["sc_base"] + 4.5, el["sc_base"])
    el["rk_rot_p3"] = el["sc_base"] + np.where(el["bs_rk_rot"] >= 0.80, 3.0, 0.0) - np.where(el["bs_oth_yz_sh"] >= 0.0003, 3.0, 0.0)
    el["rk_yz_pen4"] = el["sc_base"] - np.where(el["bs_oth_yz_sh"] >= 0.0003, 4.0, 0.0) - np.where(el["bs_brk"] == 1, 3.0, 0.0)
    el["rk_sp1d_p3"] = el["sc_base"] + np.where(el["bs_sp_1d"] >= 0.35, 3.0, 0.0)
    el["rk_t4_k15"] = el["sc_base"] + 0.15 * (el["dual_t4"] - 50.0)
    for rkc in ["rk_cg_g5_d8", "rk_cg_g5_d6_nb", "rk_cg_g4_d6", "rk_cg_g6_d10", "rk_cg_g5_bcn", "rk_rot_p3", "rk_yz_pen4", "rk_sp1d_p3", "rk_t4_k15"]:
        md = eval_collision_flip(el, "sc_base", rkc)
        s1 = eval_trades(sim_1slot_generic(el, rkc, strict_gt=True))
        print(f"  {rkc:16s} | Coll({md['n_days']}d): diff={md['diffs']:2d} win={md['win_flips']:2d} {md['base']['mult']:.3f}x->{md['new']['mult']:.3f}x | 1S: {b_s1['mult']:.2f}x->{s1['mult']:.2f}x (mdd {s1['mdd']:.1f}%)")

    # Also check scorecard adjustments on >=76 pool (promote clean / penalize toxic)
    print("\n--- [IS 20cm] >=76 Scorecard Adjustment (Promote Clean + Demote Toxic) ---", flush=True)
    p76 = d[d["sc_base"] >= 76.0].copy()
    p76["ml_d1"] = np.where((p76["bs_rk_rot"] >= 0.80) & (p76["bs_brk"] == 0), 3, 0) - np.where(p76["bs_oth_yz_sh"] >= 0.0003, 4, 0) - np.where(p76["bs_brk"] == 1, 4, 0)
    p76["ml_d2"] = 3 * p76["any_bcn08"] + np.where(p76["bs_rk_rot"] >= 0.85, 3, 0) - np.where(p76["bs_oth_yz_sh"] >= 0.0003, 5, 0) - np.where(p76["bs_cw"] >= 4, 3, 0)
    for nm, col_d in [("Add_to_V231_d1", "ml_d1"), ("Add_to_V231_d2", "ml_d2")]:
        sub = p76[(p76["sc_sum"] + p76[col_d]) >= p76["thr_v231"]].copy()
        s1 = eval_trades(sim_1slot_generic(sub, "sc_base", strict_gt=True))
        sub["rk_s"] = sub["sc_base"] + sub[col_d]
        s1_rk = eval_trades(sim_1slot_generic(sub, "rk_s", strict_gt=True))
        print(f"  {nm:18s} | n_pool={len(sub):3d} | 1S_PureSort={s1['mult']:6.2f}x (n={s1['n']}, mdd={s1['mdd']:.1f}%) | 1S_NewSort={s1_rk['mult']:6.2f}x (mdd={s1_rk['mdd']:.1f}%)")
    return {"base_s1": b_s1}


def test_1to2_is(d12: pd.DataFrame) -> dict[str, Any]:
    print("\n=== [IS 1to2] V20 CAUSAL SIM + EDGE & VETO TESTS ===", flush=True)
    df = d12.copy()
    # Run exact cm.sim_strategy("1to2") on IS
    df["net_ret"] = df["net_ret_030"].astype(float)
    p_base, s_base = cm.sim_strategy("1to2", df, df["sc_v20"].to_numpy(float), wf_only=False)
    ev_b = eval_trades(s_base, "net_ret_030")
    ev_bp = eval_trades(p_base.sort_values(["buy_date", "_sv", "code"], ascending=[True, False, True]).groupby("buy_date").head(1), "net_ret_030")
    print(f"  Base_V20_Exact   | pass={len(p_base):3d} | 1S: n={ev_b['n']:2d} wr={ev_b['wr']:4.1f}% mean={ev_b['mean']:+5.2f}% mult={ev_b['mult']:5.2f}x mdd={ev_b['mdd']:4.1f}% | Top1EW={ev_bp['mult']:5.2f}x")

    # Test single-factor gates / penalties on V20 passing pool
    gates = [
        ("Drop_Sw2Spiral>0", df["sw2_sp"] <= 0),
        ("Drop_BsSpiral>=2.5", df["bs_sp"] < 2.5),
        ("Drop_DualT4>=60", df["dual_t4"] < 60.0),
        ("Drop_ExtYzCnt>=6", df["mkt_ext_yizi_cnt"] < 6),
        ("Drop_ExtYzCnt>=5", df["mkt_ext_yizi_cnt"] < 5),
        ("Drop_OthZtSh>=0.018", df["bs_oth_zt_sh"] < 0.018),
        ("Drop_BsBrk", df["bs_brk"] == 0),
        ("Drop_AnyBrk", df["any_brk"] == 0),
        ("Drop_Q4Bleed", df["any_q4"] == 0),
        ("Drop_Q3Noise", df["all_q3"] == 0),
        ("Keep_Q1_or_Q2", df["any_q12"] == 1),
        ("Keep_AmtSh2>0", df["bs_amt_sh2"] > 0),
        ("Keep_RkRot>=0.5", df["bs_rk_rot"] >= 0.5),
        ("Keep_BsRk>=3_NonCrowded", df["bs_rk_t4"] >= 3),
    ]
    for nm, gm in gates:
        _, sl = cm.sim_strategy("1to2", df, df["sc_v20"].to_numpy(float), mask=gm.to_numpy(bool), wf_only=False)
        ev = eval_trades(sl, "net_ret_030")
        print(f"  Mask {nm:24s} | 1S: n={ev['n']:2d} wr={ev['wr']:4.1f}% mean={ev['mean']:+5.2f}% mult={ev['mult']:5.2f}x mdd={ev['mdd']:4.1f}%")

    # Test penalty/bonus scorecard modifications inside exact cm.sim_strategy("1to2")
    pen_cfgs = [
        ("Pen_Sw2Sp_ExtYz_15", -15.0 * (df["sw2_sp"] > 0).astype(float) - 15.0 * (df["mkt_ext_yizi_cnt"] >= 6).astype(float)),
        ("Pen_Sw2Sp_ExtYz_25", -25.0 * (df["sw2_sp"] > 0).astype(float) - 20.0 * (df["mkt_ext_yizi_cnt"] >= 6).astype(float)),
        ("Pen_Sw2Sp_OthZt_20", -20.0 * (df["sw2_sp"] > 0).astype(float) - 15.0 * (df["bs_oth_zt_sh"] >= 0.018).astype(float)),
        ("Bonus_LowCrowded_15", 15.0 * (df["bs_rk_t4"] >= 5).astype(float) - 15.0 * (df["sw2_sp"] > 0).astype(float)),
        ("Bonus_Q2Stealth_15", 15.0 * (df["any_q2"] == 1).astype(float) - 15.0 * (df["mkt_ext_yizi_cnt"] >= 6).astype(float)),
    ]
    for nm, delta in pen_cfgs:
        p_m, sl_m = cm.sim_strategy("1to2", df, df["sc_v20"].to_numpy(float) + delta.to_numpy(float), wf_only=False)
        ev = eval_trades(sl_m, "net_ret_030")
        print(f"  Score {nm:23s} | pass={len(p_m):3d} | 1S: n={ev['n']:2d} wr={ev['wr']:4.1f}% mean={ev['mean']:+5.2f}% mult={ev['mult']:5.2f}x mdd={ev['mdd']:4.1f}%")
    return {"base_s1": ev_b}


def test_2to3_is(d23: pd.DataFrame) -> dict[str, Any]:
    print("\n=== [IS 2to3] M2_PAIR FULL POOL (n=1046) & COLLISION TESTS ===", flush=True)
    df = d23.copy()
    tie = ["open_pct", "plate_sz", "c6"]
    el = df[df["sc_m2"] >= 90.0].copy()
    b_s1 = eval_trades(sim_1slot_generic(el, "sc_m2", strict_gt=False, tie_cols=tie, use_hhmm=True))
    b_ew = eval_trades(el.sort_values(["buy_date", "sc_m2"] + tie, ascending=[True, False, True, True, True]).groupby("buy_date").head(1))
    print(f"  Base_M2>=90              | pool={len(el):3d} | 1S: n={b_s1['n']:2d} wr={b_s1['wr']:4.1f}% mean={b_s1['mean']:+5.2f}% mult={b_s1['mult']:5.2f}x mdd={b_s1['mdd']:4.1f}% | Top1EW={b_ew['mult']:5.2f}x")

    # Edge [82, 90) sub-slices
    edge = df[(df["sc_m2"] >= 82.0) & (df["sc_m2"] < 90.0)].copy()
    for nm, m in [
        ("Edge[82,90)_All", np.ones(len(edge), dtype=bool)),
        ("Edge_Sp>=2_NoBrk", (edge["bs_sp"] >= 2.0) & (edge["bs_brk"] == 0)),
        ("Edge_AnyBcn08", edge["any_bcn08"] == 1),
        ("Edge_BigUp2d>=4_NoBrk", (edge["bs_big_up2d"] >= 4) & (edge["bs_brk"] == 0)),
        ("Edge_Q12_NoBrk_Sp>=1.5", (edge["any_q12"] == 1) & (edge["bs_brk"] == 0) & (edge["bs_sp"] >= 1.5)),
        ("Edge_Q4", edge["any_q4"] == 1),
    ]:
        ev = eval_trades(edge[m])
        print(f"  {nm:24s} | n={ev['n']:3d} wr={ev['wr']:4.1f}% mean={ev['mean']:+5.2f}% nk={ev['nuke']:4.1f}%")

    # Gates on M2 >= 90
    for nm, m in [
        ("Drop_AnyQ1", el["any_q1"] == 0),
        ("Drop_BsIrZ>=0.5", el["bs_ir_z"] < 0.5),
        ("Drop_BigUp2d>=6", el["bs_big_up2d"] < 6),
        ("Drop_AnyBrk", el["any_brk"] == 0),
        ("Drop_BsBrk", el["bs_brk"] == 0),
        ("Drop_Q4", el["any_q4"] == 0),
        ("Drop_AllQ3", el["all_q3"] == 0),
        ("Keep_Bcn08_or_Sp>=2", (el["any_bcn08"] == 1) | (el["bs_sp"] >= 2.0)),
    ]:
        sub = el[m]
        s1 = eval_trades(sim_1slot_generic(sub, "sc_m2", strict_gt=False, tie_cols=tie, use_hhmm=True))
        print(f"  Gate {nm:20s} | pool={len(sub):3d} | 1S: n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x mdd={s1['mdd']:4.1f}%")

    # Multi-stock collision & close-gap flip on >= 90
    el["rk_bcn08_4"] = el["sc_m2"] + 4.0 * el["any_bcn08"]
    el["rk_q4_4"] = el["sc_m2"] + 4.0 * el["any_q4"] - 4.0 * el["any_q1"]
    el["rk_cg_g4_d8"] = close_gap_flip_rank(el, "sc_m2", "dual_t4", gap_max=4.0, ml_diff_min=8.0, require_brk_clean=True, tie_cols=tie)
    el["rk_ir_pen"] = el["sc_m2"] - np.where(el["bs_ir_z"] >= 0.8, 4.0, 0.0)
    for rkc in ["rk_bcn08_4", "rk_q4_4", "rk_cg_g4_d8", "rk_ir_pen"]:
        md = eval_collision_flip(el, "sc_m2", rkc, tie_cols=tie)
        s1 = eval_trades(sim_1slot_generic(el, rkc, strict_gt=False, tie_cols=tie, use_hhmm=True))
        print(f"  Coll {rkc:14s} | ({md['n_days']}d) diff={md['diffs']:2d} win={md['win_flips']:2d} {md['base']['mult']:.3f}x->{md['new']['mult']:.3f}x | 1S: {b_s1['mult']:.2f}x->{s1['mult']:.2f}x")
    return {"base_s1": b_s1}


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full.pkl", "rb"))
    is_p = {k: v[v["buy_date"] <= IS_CUT].copy().reset_index(drop=True) for k, v in pools.items()}
    del pools
    test_20cm_is(is_p["20cm"])
    test_1to2_is(is_p["1to2"])
    test_2to3_is(is_p["2to3"])


if __name__ == "__main__":
    main()
