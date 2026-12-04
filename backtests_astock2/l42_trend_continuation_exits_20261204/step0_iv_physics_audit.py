#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_iv_physics_audit.py — Pure IS+VAL (<= 2025-06-30) physical anatomy of B1 trades."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

L42 = Path(__file__).resolve().parent
sys.path.insert(0, str(L42))

from l42_common import (  # noqa: E402
    B1_SPEC, EX_C6, IS_LO, VAL_HI, build_exit_ctx, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, score_l41_scheme, slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, run_l41_sim  # noqa: E402


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, B1_SPEC)
    qd = build_l41_queue(df, px, sc, B1_SPEC["thr"], hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VAL_HI)
    riv = run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, B1_SPEC["thr"], B1_SPEC["exit_cfg"], B1_SPEC["branch_exits"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"], B1_SPEC["branch_gaps"])
    ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
    print(f"B1 IS+VAL check: mult={ma['mult']:.2f}x mdd={ma['mdd_pct']:.1f}% n={ma['n']} wr={ma['wr_pct']:.1f}%")

    ctx = build_exit_ctx(px, VAL_HI)
    tr = riv["trades"]
    ac, pac, ht, is_zt = px["ac_ff"], px["pac"], px["ht"], px["is_zt"]
    T = int(px["T"])

    # Build day-level B1 max score by SW2
    ds = df["date"].astype(str).to_numpy()
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    m_b1 = sc >= 95.0
    b1_by_day: dict[int, list[tuple[float, int]]] = {}
    for s_val, t_i, m_i in zip(sc[m_b1], sig_ti[m_b1], jj[m_b1]):
        b1_by_day.setdefault(int(t_i), []).append((float(s_val), int(ctx["stock_sw2"][int(t_i), int(m_i)])))

    print("\n=== B1 Winners (ret >= +10%) & Post-Exit Continuation in IS+VAL ===")
    for r in tr.itertuples(index=False):
        ent_t, ex_t, m = int(r.ent_t), int(r.ex_t), px["c2m"][str(r.code).zfill(6)]
        p_in = float(r.entry_adj_px)
        # Future max close gain within 20 trading days after entry vs actual exit
        hi_20 = min(T - 1, ent_t + 25)
        fut_max = float(np.nanmax(ac[ent_t : hi_20 + 1, m]) / p_in - 1.0) * 100.0
        post_max = float(np.nanmax(ac[ex_t : min(T - 1, ex_t + 15) + 1, m]) / float(r.exit_adj_px) - 1.0) * 100.0
        # Min 1d ret during hold
        r1s = []
        for t in range(ent_t, ex_t):
            if ht[t, m] and pac[t, m] > 0:
                r1s.append((ac[t, m] / pac[t, m] - 1.0) * 100.0)
        min_r1 = min(r1s) if r1s else 0.0
        if r.ret_pct >= 12.0 or r.ret_pct <= -8.0:
            print(f"  {r.entry_date} {r.code} {r.name:6s} [{r.strat:3s}] hd={r.hold_days:2d} ret={r.ret_pct:+6.2f}% pk={r.peak_held_pct:6.2f}% min_1d={min_r1:+5.2f}% post15_max={post_max:+6.2f}% rsn={r.exit_reason}")


if __name__ == "__main__":
    main()
