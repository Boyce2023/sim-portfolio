#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_2to3_extra_diag.py — Inspect 2to3 p21/sv/open_pct interactions & Wave 5B response."""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402


def main() -> None:
    p23 = pickle.load(open(tc.CACHE_DIR / "p23_exp.pkl", "rb"))
    df_h, df_tf = p23["df_h"], p23["df_tf"]

    print("=== [1] 2to3 sv_org_60d >= 10 in 2025+ (df_tf & df_h_25) passing core/w1/open ===")
    for tag, df, is_tf in [("df_h", df_h, False), ("df_tf", df_tf, True)]:
        m = (df["dt"].astype(str) >= "2025-01-01") & (df["sv_org_60d"] >= 10) & (~df["w1_veto"]) & (df["base_sc"] >= 86)
        if is_tf:
            m &= df["core_gate"].to_numpy(bool)
        sub = df.loc[m, ["dt", "c6", "name", "open_pct", "plate_sz", "sv_org_60d", "base_sc", "net_ret_080"]]
        print(f"  {tag} n={len(sub)}")
        if len(sub):
            print(sub.to_string(index=False))

    print("\n=== [2] 2to3 plate_sz >= 12 (pre_p21 >= 86, w1=0, open in [-6.5%,2.5%]) ===")
    for tag, df, is_tf in [("df_h", df_h, False), ("df_tf", df_tf, True)]:
        pre = df["base_sc"] + np.where(df["plate_sz"] >= 12, 10.0, 0.0)
        m = (df["plate_sz"] >= 12) & (~df["w1_veto"]) & df["open_pct"].between(-0.065, 0.025) & (pre >= 86)
        if is_tf:
            m &= df["core_gate"].to_numpy(bool)
        sub = df.loc[m, ["dt", "c6", "name", "plate_sz", "base_sc", "net_ret_080"]].copy()
        sub["pre_p21"] = pre.loc[m]
        print(f"  {tag} n={len(sub)}")
        if len(sub):
            print(sub.to_string(index=False))

    print("\n=== [3] 2to3 open_pct in (2.5%, 5.0%] (base_sc >= 86, w1=0, psz<15, sv<20) ===")
    for tag, df, is_tf in [("df_h", df_h, False), ("df_tf", df_tf, True)]:
        m = df["open_pct"].between(0.025001, 0.050) & (~df["w1_veto"]) & (df["plate_sz"] < 15) & (df["base_sc"] >= 86)
        m &= ~((df["dt"].astype(str) >= "2025-01-01") & (df["sv_org_60d"] >= 20))
        if is_tf:
            m &= df["core_gate"].to_numpy(bool)
        sub = df.loc[m, ["dt", "c6", "name", "open_pct", "plate_sz", "base_sc", "net_ret_080"]]
        print(f"  {tag} n={len(sub)}")
        if len(sub):
            print(sub.to_string(index=False))

    ctx = w5e.Wave5BContext()
    sc_h0, sc_t0 = df_h["base_sc"].to_numpy(float), df_tf["base_sc"].to_numpy(float)
    pz_h, pz_t = df_h["plate_sz"].to_numpy(float), df_tf["plate_sz"].to_numpy(float)
    pre_h, pre_t = sc_h0 + np.where(pz_h >= 12, 10.0, 0.0), sc_t0 + np.where(pz_t >= 12, 10.0, 0.0)
    rows = []
    for tag, cap, p12, p15 in [
        ("p21_off_psz15", 15, 0.0, 0.0),
        ("p21_off_psz18", 18, 0.0, 0.0),
        ("p21_off_psz999", 999, 0.0, 0.0),
        ("p21_pen-5_psz15", 15, -5.0, -5.0),
        ("p21_pen-10_ge15_psz18", 18, 0.0, -10.0),
        ("p21_soft_-5_-10_psz18", 18, -5.0, -10.0),
        ("p21_off_psz15_sv30_25p", 15, 0.0, 0.0),
    ]:
        sh = pre_h + np.where(pz_h >= 15, p15, np.where(pz_h >= 12, p12, 0.0))
        st = pre_t + np.where(pz_t >= 15, p15, np.where(pz_t >= 12, p12, 0.0))
        sv_m = 30 if "sv30" in tag else 20
        o30, o80 = pat.build_2to3_override(ctx, p23, psz_max=cap, sv_max=sv_m, sc_h=sh, sc_t=st)
        rows.append(ctx.eval_override(tag, "s_2to3", o30, o80))
    # Also test loosening sv_max + thr 89 combo or psz15+p21_off
    out = pd.DataFrame(rows)
    out.to_csv(tc.OUT_DIR / "wave5b_2to3_p21_diag.csv", index=False)
    print("\n=== [4] Wave 5B p21 + plate_sz ablation ===")
    cols = ["tag", "m2_80x", "m2_mdd%", "m2_stCasc_80x", "m3_80x", "y25_80x", "oos26_n", "oos26_80x", "m3_mdd%", "m3_stCasc_80x", "m2_add", "m3_add", "m2_diffs", "m3_diffs"]
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
