#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1h_inspect_exit_details_iv.py — Inspect specific exit levers per branch & test POL pk25_dd11 in slot."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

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

    checks: dict[str, tuple[int, list[tuple[str, int, dict[str, Any]]]]] = {
        "SG": (10, [
            ("hold_8d", 8, EX_C6), ("hold_12d", 12, EX_C6),
            ("ma5_pk15_dd7", 10, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 3, "harv_pk": 0.15, "harv_dd": 0.07}),
            ("ma5_pk25_dd11", 10, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.25, "harv_dd": 0.11}),
            ("fat_arm20_keep75", 10, {**EX_C6, "fat_arm": 0.20, "fat_keep": 0.75}),
            ("zt_ext_5", 10, {**EX_C6, "zt_ext_max": 5}),
            ("dead_5d_lt2%", 10, {**EX_C6, "dead_age": 5, "dead_max_ret": -0.02}),
        ]),
        "POL": (15, [
            ("hold_12d", 12, EX_C6), ("hold_18d", 18, EX_C6),
            ("ma5_pk15_dd7", 15, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.15, "harv_dd": 0.07}),
            ("ma5_pk25_dd11", 15, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.25, "harv_dd": 0.11}),
            ("zt_ext_0", 15, {**EX_C6, "zt_ext_max": 0}),
            ("zt_ext_5", 15, {**EX_C6, "zt_ext_max": 5}),
            ("dead_5d_lt3%", 15, {**EX_C6, "dead_age": 5, "dead_max_ret": -0.03}),
        ]),
        "ROT": (8, [
            ("hold_6d", 6, EX_C6), ("hold_10d", 10, EX_C6),
            ("ma5_pk10_dd5", 8, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 3, "harv_pk": 0.10, "harv_dd": 0.05}),
            ("ma5_pk12_dd6", 8, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 3, "harv_pk": 0.12, "harv_dd": 0.06}),
            ("fat_arm12_keep75", 8, {**EX_C6, "fat_arm": 0.12, "fat_keep": 0.75}),
            ("zt_ext_2", 8, {**EX_C6, "zt_ext_max": 2}),
            ("dead_4d_lt2%", 8, {**EX_C6, "dead_age": 4, "dead_max_ret": -0.02}),
            ("dead_5d_lt2%", 8, {**EX_C6, "dead_age": 5, "dead_max_ret": -0.02}),
        ]),
        "PB": (10, [
            ("hold_8d", 8, EX_C6), ("hold_12d", 12, EX_C6),
            ("ma5_pk15_dd7", 10, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 3, "harv_pk": 0.15, "harv_dd": 0.07}),
            ("ma5_pk25_dd11", 10, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.25, "harv_dd": 0.11}),
            ("fat_arm15_keep75", 10, {**EX_C6, "fat_arm": 0.15, "fat_keep": 0.75}),
            ("dead_5d_lt2%", 10, {**EX_C6, "dead_age": 5, "dead_max_ret": -0.02}),
        ]),
        "US": (20, [
            ("hold_15d", 15, EX_C6), ("hold_25d", 25, EX_C6),
            ("ma5_pk25_dd11", 20, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.25, "harv_dd": 0.11}),
            ("fat_arm20_keep78", 20, {**EX_C6, "fat_arm": 0.20, "fat_keep": 0.78}),
            ("dead_6d_lt3%", 20, {**EX_C6, "dead_age": 6, "dead_max_ret": -0.03}),
        ]),
    }

    for b_nm, (hd0, lst) in checks.items():
        mb = sig_all & (br == b_nm)
        ent_ti = df["sig_ti"].to_numpy(np.int32)[mb] + 1
        jj_s = df["j"].to_numpy(np.int32)[mb]
        ds_s = ds[mb]
        h_old = np.full(int(mb.sum()), hd0, dtype=np.int16)
        print(f"\n=== [{b_nm}] n={mb.sum()} (IS={(mb&m_is).sum()}, VAL={(mb&m_val).sum()}) ===")
        for lnm, hv, cfg_n in lst:
            h_new = np.full(int(mb.sum()), hv, dtype=np.int16)
            rpd = eval_paired_diff_subset(px, ds_s, ent_ti, jj_s, h_old, EX_C6, h_new, cfg_n)
            ri, rv, riv = rpd["is"], rpd["val_ex924"], rpd["iv"]
            print(f"  {lnm:18s} | IS:{ri['d_mean_pp']:+.3f}pp({ri['n_chg']},{ri['chg_wr_pct']}%) | VAL:{rv['d_mean_pp']:+.3f}pp({rv['n_chg']},{rv['chg_wr_pct']}%) | IV:{riv['d_mean_pp']:+.3f}pp(ex1={riv['d_ex1_pp']:+.3f}pp,chg={riv['n_chg']},W{riv['better']}/L{riv['worse']},wr={riv['chg_wr_pct']}%,q05:{riv['q05_old_pct']}->{riv['q05_new_pct']})")

    print("\n=== [Slot Check: B3 vs B5 (POL pk25_dd11 & zt0 / hold15)] ===")
    qd = build_l41_queue(df, px, sc, 97.0, hd, br, tie, rcnt, tier_arr=tier, end_cutoff=VAL_HI)
    for lbl, bex in [
        ("B3 (Default EX_C6)", {}),
        ("B5a (POL pk25_dd11)", {"POL": {"hold_days": 15, "zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.25, "harv_dd": 0.11}}),
        ("B5b (POL pk25_dd11+zt0)", {"POL": {"hold_days": 15, "zt_ext_max": 0, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.25, "harv_dd": 0.11}}),
    ]:
        r0 = run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, 97.0, EX_C6, bex, True, -2.0, 4.5)
        mi, mv, ma = slice_d15_metrics(r0, IS_LO, IS_HI, False), slice_d15_metrics(r0, VAL_LO, VAL_HI, True), slice_d15_metrics(r0, IS_LO, VAL_HI, True)
        gm = [slice_d15_metrics(run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, 97.0 + dt, EX_C6, bex, True, -2.0, 4.5, hold_mult=hm), IS_LO, VAL_HI, True)["mult"] for hm in (0.8, 1.0, 1.2) for dt in (-1.0, 0.0, 1.0)]
        print(f"  {lbl:26s}: IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,cal={ma['calmar']:4.2f},n={ma['n']}) 9g={np.median(gm):5.2f}x(min={np.min(gm):4.2f}x)")


if __name__ == "__main__":
    main()
