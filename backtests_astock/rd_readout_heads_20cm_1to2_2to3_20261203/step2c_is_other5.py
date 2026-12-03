#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2c_is_other5.py
STRICTLY IN-SAMPLE (<= 2024-12-31) deep readout-head discovery for 3to4, high, pry, 4to5, fangong.
Zero 2025-2026 data is read or inspected!
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
sys.path.insert(0, str(OUT_DIR))

from is_sim_utils import close_gap_flip_rank, eval_collision_flip, eval_trades, sim_1slot_generic  # noqa: E402

IS_CUT = "2024-12-31"


def test_3to4_is(d34: pd.DataFrame) -> None:
    print("\n=== [IS 3to4] M4_4WAY FULL POOL (n=193) & ELIG (n=62) ===", flush=True)
    df = d34.copy()
    tie = ["c6"]
    df["_prio"] = df["sc_m4"] * 10.0 + pd.to_numeric(df["prio_tie"], errors="coerce").fillna(0.0) * 0.1
    el = df[df["elig_v231"]].copy()
    b_s1 = eval_trades(sim_1slot_generic(el, "_prio", strict_gt=False, use_hhmm=True))
    print(f"  Base_M4>=90              | pool={len(el):3d} | 1S: n={b_s1['n']:2d} wr={b_s1['wr']:4.1f}% mean={b_s1['mean']:+5.2f}% mult={b_s1['mult']:5.2f}x mdd={b_s1['mdd']:4.1f}%")

    for nm, m in [
        ("Drop_AnyQ4", el["any_q4"] == 0),
        ("Drop_AnyBrk", el["any_brk"] == 0),
        ("Drop_BsNbBrk", el["bs_nb_brk"] == 0),
        ("Drop_AnyQ3", el["any_q3"] == 0),
        ("Drop_Q4_Or_Brk", (el["any_q4"] == 0) & (el["bs_nb_brk"] == 0)),
        ("Drop_Q4_Or_AnyBrk", (el["any_q4"] == 0) & (el["any_brk"] == 0)),
        ("Drop_LhbNet>=0.3", el["bs_lhb_net"] < 0.3),
        ("Keep_DualT4>=40", el["dual_t4"] >= 40.0),
    ]:
        s1 = eval_trades(sim_1slot_generic(el[m], "_prio", strict_gt=False, use_hhmm=True))
        print(f"  Gate {nm:20s} | pool={int(m.sum()):3d} | 1S: n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x mdd={s1['mdd']:4.1f}%")

    # Edge [82, 90) promotion tests
    edge = df[df["m4_mask"] & (df["sc_m4"] >= 82.0) & (df["sc_m4"] < 90.0)].copy()
    for nm, m in [
        ("Edge[82,90)_All", np.ones(len(edge), dtype=bool)),
        ("Edge_Top1T4>=72_NoQ4", (edge["mkt_top1_t4"] >= 72.0) & (edge["any_q4"] == 0)),
        ("Edge_Q12_DualT4>=60_NoBrk", (edge["any_q12"] == 1) & (edge["dual_t4"] >= 60.0) & (edge["any_brk"] == 0)),
    ]:
        ev = eval_trades(edge[m])
        print(f"  {nm:28s} | n={ev['n']:3d} wr={ev['wr']:4.1f}% mean={ev['mean']:+5.2f}%")


def test_high_is(dhi: pd.DataFrame, v5: pd.DataFrame) -> None:
    print("\n=== [IS high] ELIG (n=17) & V5_119 (n=61) ===", flush=True)
    el = dhi[dhi["elig_v231"]].copy()
    b_s1 = eval_trades(sim_1slot_generic(el, "sc_v231", strict_gt=False, use_hhmm=True))
    print(f"  High_Elig_Base           | pool={len(el):2d} | 1S: n={b_s1['n']:2d} wr={b_s1['wr']:4.1f}% mean={b_s1['mean']:+5.2f}% mult={b_s1['mult']:5.2f}x")
    for nm, m in [
        ("Drop_DualT2<45", el["dual_t2"] >= 45.0),
        ("Drop_Sw2BigUp==0", el["sw2_big_up2d"] >= 1),
        ("Drop_AnyBrk", el["any_brk"] == 0),
        ("Drop_Q4", el["any_q4"] == 0),
    ]:
        s1 = eval_trades(sim_1slot_generic(el[m], "sc_v231", strict_gt=False, use_hhmm=True))
        print(f"  Elig {nm:20s} | pool={int(m.sum()):2d} | 1S: n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x")
    ev_v5 = eval_trades(v5[v5["sc4"] >= 88])
    print(f"  V5_sc4>=88 (n={ev_v5['n']}) | wr={ev_v5['wr']}% mean={ev_v5['mean']:+.2f}% mult={ev_v5['mult']:.2f}x")
    for nm, m in [("MaxCw>=4", v5["max_cw"] >= 4), ("AnyBcn05", v5["any_bcn05"] == 1), ("NoBrk", v5["bs_brk"] == 0)]:
        ev = eval_trades(v5[(v5["sc4"] >= 88) & m])
        print(f"  V5_88+{nm:15s} | n={ev['n']:2d} wr={ev['wr']}% mean={ev['mean']:+.2f}% mult={ev['mult']:.2f}x")


def test_pry_is(dpr: pd.DataFrame) -> None:
    print("\n=== [IS pry] M1_SKIP_COLD50 (n=374 elig) ===", flush=True)
    el = dpr[dpr["elig_v231"]].copy()
    tie = ["bias10", "c6"] if "bias10" in el.columns else ["c6"]
    b_s1 = eval_trades(sim_1slot_generic(el, "sc_m1", strict_gt=True, tie_cols=tie))
    print(f"  Pry_Elig_Base            | pool={len(el):3d} | 1S: n={b_s1['n']:2d} wr={b_s1['wr']:4.1f}% mean={b_s1['mean']:+5.2f}% mult={b_s1['mult']:5.2f}x mdd={b_s1['mdd']:4.1f}%")
    for nm, m in [
        ("Keep_MktExtYz>=2", el["mkt_ext_yizi_cnt"] >= 2),
        ("Keep_MktTop1>=58", el["mkt_top1_t4"] >= 58.0),
        ("Keep_MktNQ1>=4", el["mkt_n_q1"] >= 4),
        ("Keep_Sp2d>=-0.05", el["bs_sp_2d"] >= -0.05),
    ]:
        s1 = eval_trades(sim_1slot_generic(el[m], "sc_m1", strict_gt=True, tie_cols=tie))
        print(f"  Gate {nm:20s} | pool={int(m.sum()):3d} | 1S: n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x mdd={s1['mdd']:4.1f}%")
    # Also test collision sort boost on mkt/theme strength
    el["rk_mkt"] = el["sc_m1"] + 5.0 * (el["bs_sp_2d"] >= 0.10).astype(float) + 5.0 * (el["bs_oth_yz_sh"] >= 0.00015).astype(float)
    s1_r = eval_trades(sim_1slot_generic(el, "rk_mkt", strict_gt=True, tie_cols=tie))
    print(f"  Sort rk_mkt              | 1S: n={s1_r['n']:2d} wr={s1_r['wr']:4.1f}% mean={s1_r['mean']:+5.2f}% mult={s1_r['mult']:5.2f}x mdd={s1_r['mdd']:4.1f}%")


def test_4to5_is(w45: pd.DataFrame, e45: pd.DataFrame) -> None:
    print("\n=== [IS 4to5] SJ114 ELIG (n=15) & WIDE >=108 ===", flush=True)
    b_s1 = eval_trades(sim_1slot_generic(e45, "score", strict_gt=False, use_hhmm=True))
    print(f"  4to5_Elig_Base           | pool={len(e45):2d} | 1S: n={b_s1['n']:2d} wr={b_s1['wr']:4.1f}% mean={b_s1['mean']:+5.2f}% mult={b_s1['mult']:5.2f}x")
    for nm, m in [("NoAnyQ3", e45["any_q3"] == 0), ("NoQ4", e45["any_q4"] == 0), ("NoBrk", e45["any_brk"] == 0)]:
        s1 = eval_trades(sim_1slot_generic(e45[m], "score", strict_gt=False, use_hhmm=True))
        print(f"  Elig {nm:20s} | pool={int(m.sum()):2d} | 1S: n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x")
    w108 = w45[w45["sc_v20_45"] >= 108.0].copy()
    ev108 = eval_trades(w108)
    print(f"  Wide>=108 (n={ev108['n']})       | wr={ev108['wr']}% mean={ev108['mean']:+.2f}% | NoQ3 n={int((w108['any_q3']==0).sum())} mean={eval_trades(w108[w108['any_q3']==0])['mean']:+.2f}%")


def test_fangong_is(fg: pd.DataFrame) -> None:
    print("\n=== [IS fangong] TAPE17 & UNION22 TOP3 WAVES ===", flush=True)
    for cname, cmask in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        sub = fg[cmask].copy()
        for nm, rk_expr in [
            ("Base_M4+V231", sub["sc_v231"]),
            ("Plus_IrZ_OthPen_k2", sub["sc_v231"] + 2.0 * np.clip(sub["bs_ir_z"], -1.0, 2.0) - 2.0 * (sub["bs_oth_top1_r1"] >= 0.08).astype(float)),
            ("Plus_Cw_OthPen_k2", sub["sc_v231"] + 1.5 * (sub["max_cw"] >= 4).astype(float) - 2.5 * (sub["bs_oth_top1_r1"] >= 0.08).astype(float)),
            ("Plus_DualT4_k05", sub["sc_v231"] + 0.05 * (sub["dual_t4"] - 50.0)),
            ("Plus_NoOthSurge", sub["sc_v231"] - 3.0 * (sub["bs_oth_top1_r1"] >= 0.08).astype(float)),
        ]:
            sub["_rk"] = rk_expr
            top3 = sub.sort_values(["t0_date", "_rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w = top3.groupby("t0_date")["ret_h5"].mean()
            print(f"  {cname:7s} {nm:20s} | waves={len(w):2d} wr={(w>0).mean()*100:4.1f}% mean={w.mean()*100:+5.2f}% mult={np.prod(1+w):.3f}x")


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full.pkl", "rb"))
    is_p = {k: v[v["buy_date"] <= IS_CUT].copy().reset_index(drop=True) for k, v in pools.items()}
    del pools
    test_3to4_is(is_p["3to4"])
    test_high_is(is_p["high"], is_p["high_v5"])
    test_pry_is(is_p["pry"])
    test_4to5_is(is_p["4to5_wide"], is_p["4to5_elig"])
    test_fangong_is(is_p["fangong"])


if __name__ == "__main__":
    main()
