#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1g_branch_exit_atlas_iv.py — Comprehensive single-lever & combo Paired_Diff per branch on IS+VAL_EX924."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L41 = Path(__file__).resolve().parent
sys.path.insert(0, str(L41))

from l41_common import CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO, load_l41_fwd, load_l41_pool, load_px_hub, slice_d15_metrics  # noqa: E402
from l41_sim_engine import build_l41_queue, eval_paired_diff_subset, run_l41_sim  # noqa: E402
from step1f_branch_exits_iv import EX_C6, build_b3_arrays  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    fwd = load_l41_fwd("iv")
    feat = prepare_w10_features(df, px)
    ds = feat["ds"]
    gap = fwd["gap_pct"].to_numpy(float)

    sc, hd, br, rcnt, tie, tier = build_b3_arrays(df, feat)
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    sig_all = (sc >= 97.0) & (gap >= -2.0) & (gap <= 4.5) & (m_is | m_val)

    def_holds = {"SG": 10, "POL": 15, "ROT": 8, "PB": 10, "US": 20}

    # Candidate exit levers per branch (comparing against EX_C6 + def_hold)
    levers: dict[str, list[tuple[str, int, dict[str, Any]]]] = {}
    for b_nm, hd0 in def_holds.items():
        lst: list[tuple[str, int, dict[str, Any]]] = []
        # 1) Hold period variants
        h_cands = {"SG": [8, 12], "POL": [12, 18], "ROT": [6, 10], "PB": [8, 12], "US": [15, 25]}[b_nm]
        for hv in h_cands:
            lst.append((f"hold_{hv}d", hv, dict(EX_C6)))
        # 2) ThickTrail variants (both ma5_harv tighter/looser AND pure fat_trail)
        for pk in (0.14, 0.16, 0.25):
            for dd in (0.06, 0.08, 0.11):
                lst.append((f"ma5_pk{int(pk*100)}_dd{int(dd*100)}", hd0, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 3, "harv_pk": pk, "harv_dd": dd}))
        for fa in (0.15, 0.20, 0.25):
            for fk in (0.65, 0.72, 0.78):
                lst.append((f"fat_arm{int(fa*100)}_keep{int(fk*100)}", hd0, {**EX_C6, "fat_arm": fa, "fat_keep": fk}))
        # 3) ZT-Ride variants
        for zt in (0, 2, 5):
            lst.append((f"zt_ext_{zt}", hd0, {**EX_C6, "zt_ext_max": zt}))
        # 4) Dead-money early release
        for da in (4, 5, 6):
            for dr in (-0.02, -0.04):
                lst.append((f"dead_{da}d_lt{int(dr*100)}%", hd0, {**EX_C6, "dead_age": da, "dead_max_ret": dr}))
        # 5) Climax exit
        lst.append(("climax_3x", hd0, {**EX_C6, "climax_vol_mult": 3.0, "climax_clv": 0.30}))
        levers[b_nm] = lst

    accepted: dict[str, tuple[str, int, dict[str, Any]]] = {}
    for b_nm, hd0 in def_holds.items():
        mb = sig_all & (br == b_nm)
        ent_ti = df["sig_ti"].to_numpy(np.int32)[mb] + 1
        jj_s = df["j"].to_numpy(np.int32)[mb]
        ds_s = ds[mb]
        h_old = np.full(int(mb.sum()), hd0, dtype=np.int16)
        print(f"\n=== Branch [{b_nm}] (n={mb.sum()}, IS={(mb&m_is).sum()}, VAL={(mb&m_val).sum()}) ===")
        rows = []
        for lnm, h_v, cfg_n in levers[b_nm]:
            h_new = np.full(int(mb.sum()), h_v, dtype=np.int16)
            rpd = eval_paired_diff_subset(px, ds_s, ent_ti, jj_s, h_old, EX_C6, h_new, cfg_n)
            ri, rv, riv = rpd["is"], rpd["val_ex924"], rpd["iv"]
            strict_ok = (
                ri["d_mean_pp"] > 0.0 and rv["d_mean_pp"] > 0.0
                and riv["d_ex1_pp"] > 0.0
                and riv["chg_wr_pct"] >= 55.0
                and ri["chg_wr_pct"] >= 50.0 and rv["chg_wr_pct"] >= 50.0
                and riv["n_chg"] >= 4
                and riv["q05_new_pct"] >= riv["q05_old_pct"] - 1.5
            )
            rows.append((strict_ok, riv["d_ex1_pp"], lnm, h_v, cfg_n, rpd))
        rows.sort(key=lambda x: (int(x[0]), x[1], x[5]["iv"]["d_mean_pp"]), reverse=True)
        n_pass = sum(1 for r in rows if r[0])
        print(f"  Strictly passing levers: {n_pass} / {len(rows)}")
        for ok_f, _, lnm, _, _, rpd in rows[:6]:
            ri, rv, riv = rpd["is"], rpd["val_ex924"], rpd["iv"]
            print(f"    [{'PASS' if ok_f else 'FAIL'}] {lnm:20s} | IS:{ri['d_mean_pp']:+.3f}pp(chg={ri['n_chg']},wr={ri['chg_wr_pct']}%) | VAL:{rv['d_mean_pp']:+.3f}pp(chg={rv['n_chg']},wr={rv['chg_wr_pct']}%) | IV:{riv['d_mean_pp']:+.3f}pp(ex1={riv['d_ex1_pp']:+.3f}pp,chg={riv['n_chg']},wr={riv['chg_wr_pct']}%,q05:{riv['q05_old_pct']}->{riv['q05_new_pct']})")
        if n_pass > 0:
            accepted[b_nm] = (rows[0][2], rows[0][3], rows[0][4])

    # Test single-slot impact of each accepted lever individually and combined
    print("\n=== [Single-Slot Impact of Accepted Branch Exits on IS+VAL_EX924] ===")
    qd = build_l41_queue(df, px, sc, 97.0, hd, br, tie, rcnt, tier_arr=tier, end_cutoff=VAL_HI)
    def _eval_bex(lbl: str, bex: dict[str, dict[str, Any]]) -> None:
        r0 = run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, 97.0, EX_C6, bex, True, -2.0, 4.5)
        mi, mv, ma = slice_d15_metrics(r0, IS_LO, IS_HI, False), slice_d15_metrics(r0, VAL_LO, VAL_HI, True), slice_d15_metrics(r0, IS_LO, VAL_HI, True)
        gm = [slice_d15_metrics(run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, 97.0 + dt, EX_C6, bex, True, -2.0, 4.5, hold_mult=hm), IS_LO, VAL_HI, True)["mult"] for hm in (0.8, 1.0, 1.2) for dt in (-1.0, 0.0, 1.0)]
        print(f"  {lbl:28s}: IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,cal={ma['calmar']:4.2f},n={ma['n']}) 9g={np.median(gm):5.2f}x(min={np.min(gm):4.2f}x)")

    _eval_bex("B3 (All Default)", {})
    bex_comb: dict[str, dict[str, Any]] = {}
    for b_nm, (lnm, hv, cfg_n) in accepted.items():
        bex_1 = {b_nm: {"hold_days": hv, **cfg_n}}
        _eval_bex(f"+ {b_nm} ({lnm})", bex_1)
        bex_comb[b_nm] = {"hold_days": hv, **cfg_n}
    if len(bex_comb) >= 2:
        _eval_bex("+ ALL Accepted Combined", bex_comb)


if __name__ == "__main__":
    main()
