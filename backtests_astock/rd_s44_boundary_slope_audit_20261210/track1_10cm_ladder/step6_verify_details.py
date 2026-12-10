#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step6_verify_details.py — Inspect exact edge rows & run clean combined Wave 5B checks."""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402


def main() -> None:
    p23 = pickle.load(open(tc.CACHE_DIR / "p23_exp.pkl", "rb"))
    p34 = pickle.load(open(tc.CACHE_DIR / "p34_exp.pkl", "rb"))
    d12 = pickle.load(open(tc.CACHE_DIR / "d12_lite.pkl", "rb"))

    print("=== [A] 1to2 edge trades (国投中鲁 26-01-12, 中远海科 23-01-19, 成飞集成 23-01-31, 恒润股份 25-04-10) ===")
    hf = d12["df_h"]
    for dt, nm in [("2026-01-12", "国投中鲁"), ("2023-01-19", "中远海科"), ("2023-01-31", "成飞集成"), ("2025-04-10", "恒润股份"), ("2026-11-05", "中利集团")]:
        sub = hf[(hf["d2_dt"] == dt) & (hf["name"] == nm)]
        print(sub[["d2_dt", "c6", "name", "d2_o_pct", "to", "d1_seal_tightness", "score_active", "thr_vec", "f_sq_to"]].to_string(index=False))

    print("\n=== [B] 3to4 px_d3 in (20,25] & pos20 in (0.40,0.50] (sc44 in [82,90)) ===")
    df34 = p34["trig_cache"][0.065].copy()
    df34["sc44"] = df34["base_sc"] - df34["f_T17_to_out"]
    m_base = df34["bmask"].astype(bool) & df34["can_buy"].astype(bool)
    print("-- px_d3 in (20,25] & sc44 in [82,90):")
    print(df34.loc[m_base & df34["px_d3"].between(20.001, 25.0) & df34["sc44"].between(82.0, 89.99), ["dt", "name", "px_d3", "sc44", "net_ret_080"]].to_string(index=False))
    print("-- pos20 in (0.40,0.50] & sc44 in [85,90):")
    print(df34.loc[m_base & df34["pos20_d0"].between(0.40001, 0.50) & df34["sc44"].between(85.0, 89.99), ["dt", "name", "pos20_d0", "sc44", "net_ret_080"]].to_string(index=False))

    print("\n=== [C] 2to3 d2_low_pct in (-2.0%, -1.0%] (sc>=84) ===")
    df23 = p23["df_h"]
    m23 = df23["open_pct"].between(-0.065, 0.025) & (df23["plate_sz"] < 15) & (~df23["w1_veto"]) & df23["d2_low_pct"].between(-0.02, -0.01, inclusive="right") & (df23["base_sc"] >= 84)
    print(df23.loc[m23, ["dt", "name", "d2_low_pct", "base_sc", "net_ret_080"]].to_string(index=False))

    ctx = w5e.Wave5BContext()
    rows = []
    # Combined clean test on 3to4: px_le25 + pos20_le0.50
    sc34 = df34["base_sc"].to_numpy(float) - df34["f_T17_to_out"].to_numpy(float)
    sc34_c = (sc34 - df34["f_T01_px20"].to_numpy(float) + np.where(df34["px_d3"].to_numpy(float) <= 25.0, 8.0, 0.0)
              - df34["f_U01_pos20"].to_numpy(float) + np.where(df34["pos20_d0"].to_numpy(float) <= 0.50, 5.0, 0.0))
    o30, o80 = pat.build_3to4_override(ctx, df34, p34["pe34_fake_ut"], sc_vec=sc34_c)
    rows.append(ctx.eval_override("34_combo_px25_pos50", "s_3to4", o30, o80))

    # Combined clean test on 1to2: slope_hi8.5_nodyn_pen-6 + to_hi20
    oh12, ot12 = hf["d2_o_pct"].to_numpy(float), d12["df_tf"]["open_pct"].to_numpy(float)
    th, tt = hf["to"].fillna(8.0).to_numpy(float), d12["df_tf"]["to"].fillna(8.0).to_numpy(float)
    dh = np.where((hf["gap_days"].to_numpy() < 3) & (oh12 > 0.078), -6.0, 0.0) + np.where(th <= 9, 15, np.where(th <= 15, 8, np.where(th > 20, -25, 0))) - hf["f_sq_to"].to_numpy(float)
    dt_v = np.where((~d12["df_tf"]["is_monday"].to_numpy()) & (ot12 > 0.078), -6.0, 0.0) + np.where(tt <= 9, 15, np.where(tt <= 15, 8, np.where(tt > 20, -25, 0))) - d12["df_tf"]["f_sq_to"].to_numpy(float)
    o30_12, o80_12 = pat12.build_1to2_override(ctx, d12, open_hi=0.085, recompute_tbrk=False, sc_h_delta=dh, sc_t_delta=dt_v)
    rows.append(ctx.eval_override("12_combo_hi85pen6_to20", "s_1to2", o30_12, o80_12))

    # 2to3: open_hi=3.5% flat-8 + d2_low<=-1.5% test
    sc_h0, sc_t0 = p23["df_h"]["base_sc"].to_numpy(float), p23["df_tf"]["base_sc"].to_numpy(float)
    sh23 = sc_h0 - np.where(p23["df_h"]["open_pct"].to_numpy(float) > 0.025, 8.0, 0.0)
    st23 = sc_t0 - np.where(p23["df_tf"]["open_pct"].to_numpy(float) > 0.025, 8.0, 0.0)
    o30_23, o80_23 = pat.build_2to3_override(ctx, p23, open_hi=0.035, sc_h=sh23, sc_t=st23)
    rows.append(ctx.eval_override("23_slope35_pen-8_chk", "s_2to3", o30_23, o80_23))

    out = pd.DataFrame(rows)
    out.to_csv(tc.OUT_DIR / "wave5b_combos_check.csv", index=False)
    print("\n=== [D] Clean Combined Checks ===")
    print(out[["sid", "tag", "m2_80x", "m2_mdd%", "m2_stCasc_80x", "m3_80x", "y25_80x", "oos26_n", "oos26_80x", "m3_stCasc_80x", "m3_stCasc_26x", "m2_diffs", "m3_diffs"]].to_string(index=False))


if __name__ == "__main__":
    main()
