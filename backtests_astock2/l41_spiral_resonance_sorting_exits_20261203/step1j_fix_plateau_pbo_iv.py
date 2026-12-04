#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1j_fix_plateau_pbo_iv.py — Diagnose & find wide MC plateau (>=75% ret) + low PBO strictly on IS+VAL_EX924."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

L41 = Path(__file__).resolve().parent
sys.path.insert(0, str(L41))

from l41_common import (  # noqa: E402
    CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO,
    compute_cscv_pbo, load_l41_fwd, load_l41_mkt_ew, load_l41_pool, load_px_hub,
    slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, run_l41_sim  # noqa: E402
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402
from step1i_mc_and_freeze_iv import EX_C6, FROZEN_SPECS, prepare_l41_extras, score_l41_scheme  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    fwd = load_l41_fwd("iv")
    mkt_df = load_l41_mkt_ew("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    ds = feat["ds"]
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    m_iv = m_is | m_val
    gap = fwd["gap_pct"].to_numpy(float)
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}

    # 1. Scan wide plateau configs on thr in [95.0, 95.5, 96.0], rot_off in [-3.0, -2.0], w_rot_spiral in [0.5, 0.8], res_gate in [91.0, 92.0]
    print("=== [1. Wide-Plateau Scan on IS+VAL (Checking Nominal, thr±1.5, & 20x MC Retention)] ===")
    rng = np.random.default_rng(20261203)
    draws = []
    for _ in range(20):
        draws.append((
            {
                "f_pol": float(rng.uniform(0.9, 1.1)), "f_us": float(rng.uniform(0.9, 1.1)),
                "f_pb": float(rng.uniform(0.9, 1.1)), "f_ign": float(rng.uniform(0.9, 1.1)),
                "f_rot": float(rng.uniform(0.9, 1.1)), "f_res": float(rng.uniform(0.9, 1.1)),
                "f_rot_sp": float(rng.uniform(0.9, 1.1)),
            },
            float(rng.uniform(-2.0, 2.0)),
            float(rng.uniform(0.9, 1.1)),
            float(rng.uniform(0.9, 1.1)),
            float(rng.uniform(0.9, 1.1)),
        ))

    # Also compute B0 and B1 daily returns for PBO check
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, FROZEN_SPECS["B0"])
    r0 = run_l41_sim(px, build_l41_queue(df, px, sc0, 95.0, hd0, br0, feat["tie_ortho"], rc0, tier_arr=tr0, end_cutoff=VAL_HI), IS_LO, VAL_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
    sc1, hd1, br1, rc1, tr1 = score_l41_scheme(feat, extras, FROZEN_SPECS["B1"])
    r1 = run_l41_sim(px, build_l41_queue(df, px, sc1, 95.0, hd1, br1, feat["tie_ortho"], rc1, tier_arr=tr1, end_cutoff=VAL_HI), IS_LO, VAL_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)

    cands = [
        (0.5, -3.0, 92.0, 95.0, "base"),
        (0.5, -3.0, 92.0, 95.0, "res_tier4"),
        (0.5, -3.0, 92.0, 96.0, "res_tier4"),
        (0.5, -2.0, 92.0, 95.5, "res_tier4"),
        (0.8, -3.0, 91.0, 95.0, "res_tier4"),
        (0.8, -3.0, 92.0, 95.5, "res_tier4"),
        (0.8, -2.0, 92.0, 95.0, "base"),
        (0.8, -2.0, 92.0, 95.0, "res_tier4"),
        (0.8, -2.0, 92.0, 96.0, "base"),
        (0.8, -2.0, 92.0, 96.0, "res_tier4"),
        (0.8, -3.0, 92.0, 96.0, "res_tier4"),
        (0.8, -4.0, 92.0, 96.0, "res_tier4"),
        (0.5, -4.0, 92.0, 96.0, "res_tier4"),
    ]

    for wsp, roff, rg, th, sm in cands:
        sp = {
            **FROZEN_SPECS["B3"],
            "w_rot_spiral": wsp, "rot_off": roff, "res_gate": rg, "thr": th, "sort_mode": sm,
        }
        sc, hd, br, rc, tr = score_l41_scheme(feat, extras, sp)
        qd = build_l41_queue(df, px, sc, th, hd, br, feat["tie_ortho"], rc, tier_arr=tr, end_cutoff=VAL_HI)
        rn = run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, th, EX_C6, {}, True, -2.0, 4.5)
        mi, mv, ma = slice_d15_metrics(rn, IS_LO, IS_HI, False), slice_d15_metrics(rn, VAL_LO, VAL_HI, True), slice_d15_metrics(rn, IS_LO, VAL_HI, True)
        t1 = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, th, -2.0, 4.5, m_iv, tier_arr=tr)

        mc_v = []
        for mc, dt, g_sc, pk_sc, dd_sc in draws:
            scm, hdm, brm, rcm, trm = score_l41_scheme(feat, extras, sp, mc)
            thm = th + dt
            ecm = {**EX_C6, "harv_pk": EX_C6["harv_pk"] * pk_sc, "harv_dd": EX_C6["harv_dd"] * dd_sc}
            qm = build_l41_queue(df, px, scm, thm, hdm, brm, feat["tie_ortho"], rcm, tier_arr=trm, end_cutoff=VAL_HI)
            rm = run_l41_sim(px, qm, IS_LO, VAL_HI, 30.0, thm, ecm, {}, True, -2.0, 4.5 * g_sc)
            mc_v.append(slice_d15_metrics(rm, IS_LO, VAL_HI, True)["mult"])
        med = float(np.median(mc_v))
        ret = med / max(ma["mult"], 1e-6) * 100.0
        pbo_3 = compute_cscv_pbo(np.column_stack([r0["daily_ret"], r1["daily_ret"], rn["daily_ret"]]), S=8)
        print(f"  w={wsp:.1f} r{roff:+.0f} g{rg:.0f} t{th:4.1f} {sm:9s} | Top1={t1['mean']:+.2f}%(a={t1['alpha']:+.2f}%) | IS={mi['mult']:5.2f} VAL={mv['mult']:4.2f} IV={ma['mult']:5.2f}(mdd={ma['mdd_pct']:5.1f}%,n={ma['n']}) | MC20={med:5.2f}x({ret:5.1f}%) | PBO3={pbo_3:.3f}")


if __name__ == "__main__":
    main()
