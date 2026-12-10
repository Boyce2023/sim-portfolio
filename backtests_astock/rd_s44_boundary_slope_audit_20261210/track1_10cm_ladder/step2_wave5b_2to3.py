#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_wave5b_2to3.py — Exhaustive Wave 5B boundary & soft-slope audit for s_2to3."""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402


def _delta_low_pct(df: pd.DataFrame, thr: float, soft_hi: float | None = None, soft_pts: float = 3.0) -> np.ndarray:
    lp = df["d2_low_pct"].fillna(0.0).to_numpy(float)
    old = np.where(lp <= -0.02, 6.0, 0.0)
    new = np.where(lp <= thr, 6.0, 0.0)
    if soft_hi is not None:
        new = np.where((lp > thr) & (lp <= soft_hi), soft_pts, new)
    return new - old


def _delta_rturn(df: pd.DataFrame, lo: float = 15.0, mid: float = 25.0, hi: float = 65.0, soft: bool = False) -> np.ndarray:
    rt = df["d2_real_turn"].to_numpy(float)
    lk = df["lock_top10"].fillna(0.0).to_numpy(float)
    r_lt = np.where(np.isnan(rt), 30.0, rt)
    r_v = np.where(np.isnan(rt), 0.0, rt)
    old = np.where(r_lt < 15.0, -8.0, np.where((lk >= 50.0) & (r_v >= 25.0) & (r_v <= 65.0), 8.0, np.where((lk >= 50.0) & (r_v >= 15.0) & (r_v < 25.0), 5.0, 0.0)))
    if not soft:
        new = np.where(r_lt < lo, -8.0, np.where((lk >= 50.0) & (r_v >= mid) & (r_v <= hi), 8.0, np.where((lk >= 50.0) & (r_v >= lo) & (r_v < mid), 5.0, 0.0)))
    else:
        new = np.where(r_lt < 12.0, -8.0, np.where(r_lt < 15.0, -4.0, np.where((lk >= 50.0) & (r_v >= 25.0) & (r_v <= 65.0), 8.0, np.where((lk >= 50.0) & (r_v >= 15.0) & (r_v < 25.0), 5.0, np.where((lk >= 50.0) & (r_v > 65.0) & (r_v <= 75.0), 4.0, 0.0)))))
    return new - old


def _delta_sar(df: pd.DataFrame, thr: float = 0.25, soft: bool = False) -> np.ndarray:
    sar = df["d2_seal_amt_ratio"].fillna(0.0).to_numpy(float)
    oc = df["d2_open_cnt_tape"].fillna(-1).to_numpy(int)
    sec = df["d2_seal_sec_causal"].to_numpy(float)
    sec_fz = np.where(np.isnan(sec), 99999.0, sec)
    sec_wk = np.where(np.isnan(sec), 0.0, sec)
    sar_wk = df["d2_seal_amt_ratio"].fillna(1.0).to_numpy(float)
    d2_fz = (oc == 0) & (sec_fz <= 300.0)
    d2_wk = (oc >= 1) & ((sec_wk >= 1800.0) | (sar_wk < 0.05))
    fb = np.where(d2_fz, -8.0, np.where(d2_wk, 6.0, 0.0))
    old = np.where(sar >= 0.25, -16.0, fb)
    if not soft:
        new = np.where(sar >= thr, -16.0, fb)
    else:
        new = np.where(sar >= 0.30, -16.0, np.where(sar >= 0.20, -8.0, fb))
    return new - old


def _run_case(ctx: w5e.Wave5BContext, p23: dict, group: str, tag: str, **kw) -> dict:
    o30, o80 = pat.build_2to3_override(ctx, p23, **kw)
    res = ctx.eval_override(tag, "s_2to3", o30, o80)
    return {"group": group, **res}


def main() -> None:
    t0 = time.time()
    ctx = w5e.Wave5BContext()
    p23 = pickle.load(open(tc.CACHE_DIR / "p23_exp.pkl", "rb"))
    df_h, df_tf = p23["df_h"], p23["df_tf"]
    sc_h0, sc_t0 = df_h["base_sc"].to_numpy(float), df_tf["base_sc"].to_numpy(float)
    op_h, op_t = df_h["open_pct"].to_numpy(float), df_tf["open_pct"].to_numpy(float)
    pz_h, pz_t = df_h["plate_sz"].to_numpy(float), df_tf["plate_sz"].to_numpy(float)
    sv_h, sv_t = df_h["sv_org_60d"].to_numpy(float), df_tf["sv_org_60d"].to_numpy(float)

    rows = [_run_case(ctx, p23, "BASE", "00_BASE_S44")]

    # 1. open_pct upper hard scan
    for up in (0.020, 0.022, 0.025, 0.026, 0.027, 0.028, 0.030, 0.035, 0.040, 0.050):
        if abs(up - 0.025) < 1e-9:
            continue
        rows.append(_run_case(ctx, p23, "open_hi_hard", f"open_hi_{up*100:.1f}%", open_hi=up))

    # 2. open_pct upper soft slope penalties
    for cap, lbl_c in [(0.035, "3.5"), (0.040, "4.0"), (0.050, "5.0")]:
        for pen in (4.0, 5.0, 6.0, 8.0):
            if cap > 0.035 and pen in (4.0, 5.0):
                continue
            sh = sc_h0 - np.where(op_h > 0.025, pen, 0.0)
            st = sc_t0 - np.where(op_t > 0.025, pen, 0.0)
            rows.append(_run_case(ctx, p23, "open_hi_slope", f"slope_{lbl_c}_flat-{int(pen)}", open_hi=cap, sc_h=sh, sc_t=st))
        # -3 per +0.5% step & linear
        for rate, rn in [(3.0, "3per05"), (4.0, "4per05")]:
            sh_s = sc_h0 - np.where(op_h > 0.025, np.ceil((op_h - 0.025) / 0.005) * rate, 0.0)
            st_s = sc_t0 - np.where(op_t > 0.025, np.ceil((op_t - 0.025) / 0.005) * rate, 0.0)
            rows.append(_run_case(ctx, p23, "open_hi_slope", f"slope_{lbl_c}_step-{rn}", open_hi=cap, sc_h=sh_s, sc_t=st_s))
            if cap == 0.035 and rate == 3.0:
                sh_l = sc_h0 - np.where(op_h > 0.025, ((op_h - 0.025) / 0.005) * rate, 0.0)
                st_l = sc_t0 - np.where(op_t > 0.025, ((op_t - 0.025) / 0.005) * rate, 0.0)
                rows.append(_run_case(ctx, p23, "open_hi_slope", "slope_3.5_lin-3per05", open_hi=cap, sc_h=sh_l, sc_t=st_l))

    # 3. Score cutoff scan
    for th in (86, 87, 88, 89, 91, 92, 93, 94, 96):
        rows.append(_run_case(ctx, p23, "score_thr", f"thr_{th}", thr=float(th)))

    # 4. open_pct lower hard + soft slope
    for lo in (-0.080, -0.075, -0.070, -0.060, -0.055, -0.050, -0.040):
        rows.append(_run_case(ctx, p23, "open_lo_hard", f"open_lo_{lo*100:.1f}%", open_lo=lo))
    for pen in (4.0, 6.0):
        sh = sc_h0 - np.where(op_h < -0.065, pen, 0.0)
        st = sc_t0 - np.where(op_t < -0.065, pen, 0.0)
        rows.append(_run_case(ctx, p23, "open_lo_slope", f"open_lo_-8.0_pen-{int(pen)}", open_lo=-0.080, sc_h=sh, sc_t=st))

    # 5. plate_sz upper hard + soft slope
    for pz in (10, 12, 13, 14, 16, 17, 18, 20, 999):
        rows.append(_run_case(ctx, p23, "plate_sz", f"psz_lt{pz}", psz_max=pz))
    for cap, pen in [(18, 4.0), (18, 6.0), (18, 8.0), (20, 6.0)]:
        sh = sc_h0 - np.where(pz_h >= 15, pen, 0.0)
        st = sc_t0 - np.where(pz_t >= 15, pen, 0.0)
        rows.append(_run_case(ctx, p23, "plate_sz_slope", f"psz_lt{cap}_pen-{int(pen)}", psz_max=cap, sc_h=sh, sc_t=st))

    # 6. sv_org_60d upper hard + soft slope
    for sv in (10, 12, 15, 18, 22, 25, 28, 30, 999):
        rows.append(_run_case(ctx, p23, "sv_org_60d", f"sv25_lt{sv}", sv_max=sv))
    rows.append(_run_case(ctx, p23, "sv_org_60d", "svAllY_lt20", sv_max=20, sv_all_years=True))
    for cap, pen in [(30, 4.0), (30, 6.0), (30, 8.0)]:
        sh = sc_h0 - np.where((df_h["dt"].astype(str).to_numpy() >= "2025-01-01") & (sv_h >= 20), pen, 0.0)
        st = sc_t0 - np.where((df_tf["dt"].astype(str).to_numpy() >= "2025-01-01") & (sv_t >= 20), pen, 0.0)
        rows.append(_run_case(ctx, p23, "sv_slope", f"sv_lt{cap}_pen-{int(pen)}", sv_max=cap, sc_h=sh, sc_t=st))

    # 7. Core stepped factor breakpoints
    for lp in (-0.030, -0.025, -0.015, -0.010, 0.000, -9.99):
        lbl = "off" if lp < -5 else f"{lp*100:.1f}%"
        rows.append(_run_case(ctx, p23, "d2_low_pct", f"low_{lbl}", sc_h=sc_h0 + _delta_low_pct(df_h, lp), sc_t=sc_t0 + _delta_low_pct(df_tf, lp)))
    rows.append(_run_case(ctx, p23, "d2_low_pct", "low_soft_-2to-1_+3", sc_h=sc_h0 + _delta_low_pct(df_h, -0.02, -0.01, 3.0), sc_t=sc_t0 + _delta_low_pct(df_tf, -0.02, -0.01, 3.0)))

    for lo, mid, hi, lbl in [
        (10, 25, 65, "rt_lo10"), (12, 25, 65, "rt_lo12"), (18, 25, 65, "rt_lo18"),
        (15, 20, 65, "rt_mid20"), (15, 30, 65, "rt_mid30"),
        (15, 25, 55, "rt_hi55"), (15, 25, 70, "rt_hi70"), (15, 25, 75, "rt_hi75"), (15, 25, 999, "rt_hi999"),
    ]:
        rows.append(_run_case(ctx, p23, "d2_real_turn", lbl, sc_h=sc_h0 + _delta_rturn(df_h, lo, mid, hi), sc_t=sc_t0 + _delta_rturn(df_tf, lo, mid, hi)))
    rows.append(_run_case(ctx, p23, "d2_real_turn", "rt_soft", sc_h=sc_h0 + _delta_rturn(df_h, soft=True), sc_t=sc_t0 + _delta_rturn(df_tf, soft=True)))

    for sar, lbl in [(0.15, "sar_15"), (0.20, "sar_20"), (0.30, "sar_30"), (0.35, "sar_35"), (0.40, "sar_40"), (999.0, "sar_off")]:
        rows.append(_run_case(ctx, p23, "d2_seal_amt_ratio", lbl, sc_h=sc_h0 + _delta_sar(df_h, sar), sc_t=sc_t0 + _delta_sar(df_tf, sar)))
    rows.append(_run_case(ctx, p23, "d2_seal_amt_ratio", "sar_soft_20_30", sc_h=sc_h0 + _delta_sar(df_h, soft=True), sc_t=sc_t0 + _delta_sar(df_tf, soft=True)))

    out = pd.DataFrame(rows)
    out.to_csv(tc.OUT_DIR / "wave5b_2to3_audit.csv", index=False)
    print(f"[Step2 2to3 DONE in {time.time()-t0:.1f}s] {len(out)} variants -> wave5b_2to3_audit.csv", flush=True)
    cols = ["group", "tag", "m2_80x", "m2_mdd%", "m2_stCasc_80x", "m3_80x", "y25_80x", "oos26_n", "oos26_80x", "m3_mdd%", "m3_stCasc_80x", "m3_stCasc_26x", "m2_add", "m3_add", "m3_casc"]
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
