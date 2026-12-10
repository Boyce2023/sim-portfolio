#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_focused_combos.py — Pool-level L1 diagnostics, 300215 sensitivity & round-2 Wave 5B combos."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

import _t3_common as tc  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402
import _t3_slope_specs as sp1  # noqa: E402
import _t3_slope_specs_l4l2 as sp42  # noqa: E402
import _t3_wave5b_lib as w5b  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402

pwl = tc.pwl


def _diag_pool_and_300215(cache: dict[str, Any]) -> None:
    d21_l1 = cache["d21"]["l1"]
    d25_l1 = cache["d25_80"][cache["d25_80"]["sid"] == "s_20cm_l1_lowopen"]
    print("=== Pool-Level L1 Guards (Why 0 Wave5B diffs on C1K_OV & SW2_ge4) ===")
    for lbl, df, dt_col, ret_col in [("21-24", d21_l1, "dt", "ret_use"), ("25-26", d25_l1, "buy_date", "net_ret")]:
        w1 = tbl.w1_ok_mask(df)
        sc = df["score"].to_numpy(float)
        sw = df["sw2_max_stk"].fillna(0.0).to_numpy(float)
        ov = df["is_ov_veto"].fillna(False).to_numpy(bool)
        if ret_col == "ret_use":
            r80 = (1.0 + df[ret_col].to_numpy(float)) / 0.997 * 0.992 - 1.0
        else:
            r80 = df[ret_col].to_numpy(float)
        m_sw4 = w1 & (sc >= 70.0) & (~ov) & (sw >= 4.0)
        m_ov = w1 & (sc >= 70.0) & (sw < 4.0) & ov
        m_69 = w1 & (sw < 4.0) & (~ov) & (sc >= 69.0) & (sc < 70.0)
        for tag, m in [("sw2>=4_at70", m_sw4), ("ov_veto_at70", m_ov), ("score_69..70", m_69)]:
            sub = df.loc[m]
            for idx, rr in zip(sub.index, r80[m]):
                print(f"  [{lbl} {tag}] {sub.at[idx, dt_col]} {sub.at[idx, 'c6' if 'c6' in sub else 'code6']} {sub.at[idx, 'name']} sc={sub.at[idx, 'score']:.2f} sw2={sub.at[idx, 'sw2_max_stk']} c1k={sub.at[idx, 'c1k_dist_ma20']*100:+.2f}% r80={rr*100:+.2f}%")

    # 300215 sensitivity check under all tested L4 slopes
    print("\n=== 300215 电科院 (2026-12-10) Score Under L4 Variants ===")
    base_v11 = 78.0; p1_d = 0.2145; b1_pen = 4.0; age = 215.0; SD4 = 6.324420882616706
    dist3 = 0.07031828; zt60 = 1.0; m10 = 49.0; inst = -0.134065
    variants = [
        ("S4.4_BASE", base_v11, b1_pen),
        ("L4_SLOPE_f_dist3 (0.05..0.15)", base_v11 + pwl(dist3, [0.05, 0.10, 0.15], [0, 2.5, 4.0]), b1_pen),
        ("L4_SLOPE_f_dist3_03_08_12", base_v11 + pwl(dist3, [0.03, 0.08, 0.12], [0, 2.5, 4.0]), b1_pen),
        ("L4_SLOPE_f_zt60 (1->+2.0)", base_v11 + 2.0, b1_pen),
        ("L4_SLOPE_f_zt60 (1->+1.0)", base_v11 + 1.0, b1_pen),
        ("L4_SLOPE_f_m10 (40..55..70)", base_v11 + pwl(m10, [40.0, 55.0, 70.0, 85.0], [0, 2.5, 5.5, 7.0]), b1_pen),
        ("L4_SLOPE_f_inst (-0.15..0..0.25)", base_v11 + pwl(inst, [-0.15, 0.0, 0.25], [0, 2.0, 5.0]), b1_pen),
        ("L4_B1_180d (age=215->0)", base_v11, 0.0),
        ("L4_B1_DecayLin (age=215->0.56)", base_v11, 0.56),
        ("L4_B1_age180_half (-2.0)", base_v11, 2.0),
        ("L4_SLOPE_AllV11 (keep B1=-4)", base_v11 + pwl(dist3, [0.05, 0.10, 0.15], [0, 2.5, 4.0]) + 2.0 + pwl(m10, [40, 55, 70, 85], [0, 2.5, 5.5, 7]) + pwl(inst, [-0.15, 0, 0.25], [0, 2, 5]), b1_pen),
    ]
    for nm, vsc, bp in variants:
        su = 70.0 + (vsc - 76.0) / SD4 * 10.0 + p1_d - bp
        print(f"  {nm:35s} => v11={vsc:5.2f}  b1_pen={bp:.2f}  score_uni={su:6.2f}  pass70={su >= 70.0}")


def main() -> None:
    t0 = time.time()
    cache = pickle.load(open(tc.T3_DIR / "_cache_track3.pkl", "rb"))
    _diag_pool_and_300215(cache)
    assets = ydl.load_all_assets()
    zdjk_fn = pa.make_strict_zdjk_checker(cache["zd_df"])
    rows: list[dict[str, Any]] = []
    diffs: list[dict[str, Any]] = []

    def _run(tag: str, **kw: Any) -> None:
        rows.extend(w5b.eval_variant(tag, cache, assets, zdjk_fn, diff_out=diffs, **kw))

    l1_69 = lambda d: ((d["score"].to_numpy(float) >= 69.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~d["is_ov_veto"].to_numpy(bool) if sp1._is25(d) else np.ones(len(d), bool)), d["score"].to_numpy(float))
    l1_69_ov = lambda d: ((d["score"].to_numpy(float) >= 69.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~d["is_ov_veto"].to_numpy(bool)), d["score"].to_numpy(float))
    l2_685_rk = lambda d: sp42._l2_recalc(d, thr=68.5, rk_new=np.where(d["amt_rk"] == 1, 1.0, np.where(d["amt_rk"] == 2, 0.6, 0.3)))
    l4_yz = lambda d: sp42._l4_recalc(d, rep={"f_yz20": np.where(d["yz20"].to_numpy(float) == 1.0, -3.0, np.where(d["yz20"].to_numpy(float) >= 2.0, -5.0, 0.0))})
    l4_yz_ds = lambda d: sp42._l4_recalc(d, rep={"f_yz20": np.where(d["yz20"].to_numpy(float) == 1.0, -3.0, np.where(d["yz20"].to_numpy(float) >= 2.0, -5.0, 0.0)), "f_dist3": pwl(d["dist3"].to_numpy(float), [0.05, 0.10, 0.15], [0.0, 2.5, 4.0])})

    _run("L1_SLOPE_zt60_1toP1", fn_l1=lambda d: sp1._l1_recalc(d, a_zt_new=pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 4.0], [-4.0, 1.0, 4.0, 6.0])))
    _run("L1_SLOPE_zt60_1toM2", fn_l1=lambda d: sp1._l1_recalc(d, a_zt_new=pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 4.0], [-4.0, -2.0, 4.0, 6.0])))
    _run("L1_SW2_PROG_4_-5_5veto", fn_l1=lambda d: ((d["score"].to_numpy(float) - np.where(d["sw2_max_stk"].fillna(0).to_numpy(float) == 4, 5.0, np.where(d["sw2_max_stk"].fillna(0).to_numpy(float) >= 5, 999.0, 0.0)) >= 70.0) & (~d["is_ov_veto"].to_numpy(bool) if sp1._is25(d) else True), d["score"].to_numpy(float)))
    _run("L4_SLOPE_f_zt60_1to1", fn_l4=lambda d: sp42._l4_recalc(d, rep={"f_zt60": pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 5.0, 5.5])}))
    _run("L4_SLOPE_f_sr_08_12", fn_l4=lambda d: sp42._l4_recalc(d, rep={"f_sr": pwl(d["sr"].to_numpy(float), [0.08, 0.12], [0.0, -5.0])}))
    _run("L4_SLOPE_f_sr_10_15", fn_l4=lambda d: sp42._l4_recalc(d, rep={"f_sr": pwl(d["sr"].to_numpy(float), [0.099, 0.10, 0.15], [0.0, -2.5, -5.0])}))
    def _b1_half(d: pd.DataFrame) -> np.ndarray:
        b1_old = d["b1_250"].fillna(0.0).to_numpy(float)
        b1_180 = d["b1_180"].fillna(0.0).to_numpy(float)
        b1_gt = np.maximum(0.0, b1_old - b1_180)
        return np.minimum(8.0, 4.0 * b1_180 + 2.0 * b1_gt)
    _run("L4_B1_age180_half", fn_l4=lambda d: sp42._l4_recalc(d, b1_new=_b1_half(d)))
    _run("L4_ICE_PROG_3_-10_4veto", fn_l4=lambda d: sp42._l4_recalc(d, ice_thr=999, ice_pen_fn=lambda ic: np.where(ic == 3, 10.0, np.where(ic >= 4, 999.0, 0.0))))
    _run("L4_ICE_SOFT_ge3_-15", fn_l4=lambda d: sp42._l4_recalc(d, ice_thr=999, ice_pen_fn=lambda ic: np.where(ic >= 3, 15.0, 0.0)))
    _run("L4_SW2_PROG_4_-4_5veto", fn_l4=lambda d: sp42._l4_recalc(d, sw_thr=999.0, sw_pen_fn=lambda sw: np.where(sw == 4.0, 4.0, np.where(sw >= 5.0, 999.0, 0.0))))
    _run("COMBO_SAFE_WIDE_V1", fn_l1=l1_69, fn_l2=l2_685_rk, fn_l4=l4_yz, l2_thr_floor=68.5)
    _run("COMBO_SAFE_WIDE_V2_dist3", fn_l1=l1_69, fn_l2=l2_685_rk, fn_l4=l4_yz_ds, l2_thr_floor=68.5)
    _run("COMBO_SAFE_WIDE_V3_ov21", fn_l1=l1_69_ov, fn_l2=l2_685_rk, fn_l4=l4_yz, apply_l1_ov_2124=True, l2_thr_floor=68.5)

    df_r = pd.DataFrame(rows)
    df_r.to_csv(tc.T3_DIR / "track3_wave5b_combos.csv", index=False)
    print("\n=== Round-2 Focused Wave 5B Results ===")
    cols = ["tag", "epoch", "n", "wr%", "nav80x", "mdd%", "y25_80x", "oos26_n", "oos26_80x", "oos26_mdd%", "drop_n", "add_n", "stripCasc_80x", "stripCasc_26x", "stripTop1_80x"]
    print(df_r[cols].to_string(index=False))
    print(f"[Step2b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
