#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_extra_edges.py — Fine edge & non-dynrk soft-slope verification for 1to2 and 2to3."""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402


def main() -> None:
    ctx = w5e.Wave5BContext()
    p23 = pickle.load(open(tc.CACHE_DIR / "p23_exp.pkl", "rb"))
    d12 = pickle.load(open(tc.CACHE_DIR / "d12_lite.pkl", "rb"))
    df_h, df_tf = p23["df_h"], p23["df_tf"]
    sc_h0, sc_t0 = df_h["base_sc"].to_numpy(float), df_tf["base_sc"].to_numpy(float)
    op_h, op_t = df_h["open_pct"].to_numpy(float), df_tf["open_pct"].to_numpy(float)

    rows = []
    # 2to3 fine edges around 2.0%-2.6% & -6.2%..-6.8% & slope -7/-9/-10
    for up in (0.023, 0.024, 0.0255):
        o30, o80 = pat.build_2to3_override(ctx, p23, open_hi=up)
        rows.append(ctx.eval_override(f"23_ohi_{up*100:.2f}%", "s_2to3", o30, o80))
    for lo in (-0.068, -0.062):
        o30, o80 = pat.build_2to3_override(ctx, p23, open_lo=lo)
        rows.append(ctx.eval_override(f"23_olo_{lo*100:.1f}%", "s_2to3", o30, o80))
    for cap, pen in [(0.035, 7.0), (0.035, 9.0), (0.035, 10.0), (0.025, 4.0)]:
        cut = 0.020 if cap == 0.025 else 0.025
        nm = f"23_ohi25_from20_pen-{int(pen)}" if cap == 0.025 else f"23_slope35_pen-{int(pen)}"
        o30, o80 = pat.build_2to3_override(ctx, p23, open_hi=cap, sc_h=sc_h0 - np.where(op_h > cut, pen, 0.0), sc_t=sc_t0 - np.where(op_t > cut, pen, 0.0))
        rows.append(ctx.eval_override(nm, "s_2to3", o30, o80))

    # 1to2 fine edges: open_hi 7.9/8.0/8.1, slope_hi8.5 w/o dynrk, to_hi 17/19/22, tight 36
    hf, tf = d12["df_h"], d12["df_tf"]
    oh12, ot12 = hf["d2_o_pct"].to_numpy(float), tf["open_pct"].to_numpy(float)
    for hi in (0.079, 0.080, 0.081):
        o30, o80 = pat12.build_1to2_override(ctx, d12, open_hi=hi, recompute_tbrk=False)
        rows.append(ctx.eval_override(f"12_ohi_{hi*100:.1f}%", "s_1to2", o30, o80))
    for pen in (4.0, 6.0, 8.0, 10.0):
        sh = np.where((hf["gap_days"].to_numpy() < 3) & (oh12 > 0.078), -pen, 0.0)
        st = np.where((~tf["is_monday"].to_numpy()) & (ot12 > 0.078), -pen, 0.0)
        o30, o80 = pat12.build_1to2_override(ctx, d12, open_hi=0.085, recompute_tbrk=False, sc_h_delta=sh, sc_t_delta=st)
        rows.append(ctx.eval_override(f"12_slope85_nodyn_pen-{int(pen)}", "s_1to2", o30, o80))
    for to_hi in (17.0, 19.0, 22.0):
        th = hf["to"].fillna(8.0).to_numpy(float)
        tt = tf["to"].fillna(8.0).to_numpy(float)
        dh = np.where(th <= 9.0, 15.0, np.where(th <= 15.0, 8.0, np.where(th > to_hi, -25.0, 0.0))) - hf["f_sq_to"].to_numpy(float)
        dt = np.where(tt <= 9.0, 15.0, np.where(tt <= 15.0, 8.0, np.where(tt > to_hi, -25.0, 0.0))) - tf["f_sq_to"].to_numpy(float)
        o30, o80 = pat12.build_1to2_override(ctx, d12, sc_h_delta=dh, sc_t_delta=dt)
        rows.append(ctx.eval_override(f"12_to_hi_{int(to_hi)}", "s_1to2", o30, o80))
    o30, o80 = pat12.build_1to2_override(ctx, d12, tight_thr=36.0)
    rows.append(ctx.eval_override("12_tight_36", "s_1to2", o30, o80))

    # Also check 1to2 pass_l1/l2/l3/nd/ac and 2to3 df_tf 26_OOS close trades
    out = pd.DataFrame(rows)
    out.to_csv(tc.OUT_DIR / "wave5b_extra_edges.csv", index=False)
    cols = ["sid", "tag", "m2_80x", "m2_mdd%", "m2_stCasc_80x", "m3_80x", "y25_80x", "oos26_n", "oos26_80x", "m3_mdd%", "m3_stCasc_80x", "m2_add", "m3_add", "m2_diffs", "m3_diffs"]
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
