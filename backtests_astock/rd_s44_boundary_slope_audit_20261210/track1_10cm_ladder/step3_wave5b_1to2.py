#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_wave5b_1to2.py — Exhaustive Wave 5B boundary & soft-slope audit for s_1to2."""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402


def _delta_amt(df: pd.DataFrame, is_tf: bool, lo: float = 1.8, mid: float = 2.2, hi: float = 15.0, soft: bool = False) -> np.ndarray:
    amt = (df["amount_yi"] if is_tf else df["t1_amt_yi"]).fillna(2.0).to_numpy(float)
    old = df["f_sq_amt"].to_numpy(float)
    if not soft:
        new = np.where((amt >= mid) & (amt <= hi), 18.0, np.where(amt < lo, -25.0, -10.0))
    else:
        new = np.where((amt >= 2.2) & (amt <= 15.0), 18.0, np.where((amt > 15.0) & (amt <= 20.0), 6.0, np.where(amt < 1.5, -25.0, np.where(amt < 1.8, -12.0, -10.0))))
    return new - old


def _delta_to(df: pd.DataFrame, lo: float = 9.0, mid: float = 15.0, hi: float = 18.0, soft: bool = False) -> np.ndarray:
    to = df["to"].fillna(8.0).to_numpy(float)
    old = df["f_sq_to"].to_numpy(float)
    if not soft:
        new = np.where(to <= lo, 15.0, np.where(to <= mid, 8.0, np.where(to > hi, -25.0, 0.0)))
    else:
        new = np.where(to <= 9.0, 15.0, np.where(to <= 15.0, 8.0, np.where(to > 18.0, -15.0, np.where(to > 16.0, -10.0, 0.0))))
    return new - old


def _delta_lead(df: pd.DataFrame, is_tf: bool, l1: float = 0.010, l2: float = 0.020, linear: bool = False) -> np.ndarray:
    ld = (df["open_lead"] if is_tf else df["buy_open_lead"]).fillna(0.0).to_numpy(float)
    old = df["f_auc_lead"].to_numpy(float)
    if linear:
        new = np.clip(ld / 0.020 * 22.0, 0.0, 22.0)
    else:
        new = np.where(ld >= l2, 22.0, np.where(ld >= l1, 12.0, 0.0))
    return new - old


def _delta_mcap(df: pd.DataFrame, lo_pen: float = 35.0, hi_sweet: float = 155.0, yz_cap: float = 90.0) -> np.ndarray:
    mc = df["mcap"].fillna(50.0).to_numpy(float)
    old_m = np.where((mc >= 60.0) & (mc <= 155.0), 28.0, np.where((mc >= 40.0) & (mc < 60.0), 10.0, np.where(mc < 35.0, -20.0, 0.0)))
    new_m = np.where((mc >= 60.0) & (mc <= hi_sweet), 28.0, np.where((mc >= 40.0) & (mc < 60.0), 10.0, np.where(mc < lo_pen, -20.0, 0.0)))
    has_yz = (df["f_auc_plate_yz"].to_numpy(float) > 0.0)
    old_c = df["f_v18_cap"].to_numpy(float)
    new_c = np.where(has_yz & (mc > yz_cap), -25.0, 0.0)
    return (new_m - old_m) + (new_c - old_c)


def _run_case(ctx: w5e.Wave5BContext, d12: dict, group: str, tag: str, **kw) -> dict:
    o30, o80 = pat12.build_1to2_override(ctx, d12, **kw)
    res = ctx.eval_override(tag, "s_1to2", o30, o80)
    return {"group": group, **res}


def main() -> None:
    t0 = time.time()
    ctx = w5e.Wave5BContext()
    d12 = pickle.load(open(tc.CACHE_DIR / "d12_lite.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    op_h, op_t = hf["d2_o_pct"].to_numpy(float), tf["open_pct"].to_numpy(float)
    tg_h, tg_t = hf["d1_seal_tightness"].fillna(0.0).to_numpy(float), tf["d1_seal_tightness"].fillna(0.0).to_numpy(float)

    rows = [_run_case(ctx, d12, "BASE", "00_BASE_S44")]

    # 1. Score thresholds
    for off in (-15.0, -10.0, -8.0, -5.0, -3.0, 3.0, 5.0, 8.0, 10.0, 15.0):
        rows.append(_run_case(ctx, d12, "thr_off", f"thr_off_{off:+.0f}", thr_off=off))
    for md in (300.0, 305.0, 315.0, 320.0):
        rows.append(_run_case(ctx, d12, "mon_dir_thr", f"mon_dir_{int(md)}", mon_dir_thr=md))
    for fb in (285.0, 290.0, 300.0, 305.0):
        rows.append(_run_case(ctx, d12, "fb_dom_thr", f"fb_thr_{int(fb)}", fb_thr=fb))
    for spn in (38.0, 40.0, 42.0, 48.0, 50.0):
        rows.append(_run_case(ctx, d12, "sp_norm", f"sp_norm_{int(spn)}", sp_norm=spn))

    # 2. Open window lower/upper + recompute_tbrk + soft slopes
    for lo in (0.015, 0.018, 0.020, 0.025, 0.028, 0.030):
        rows.append(_run_case(ctx, d12, "open_lo", f"open_lo_{lo*100:.1f}%", open_lo=lo, recompute_tbrk=False))
        if lo in (0.015, 0.018, 0.020, 0.025):
            rows.append(_run_case(ctx, d12, "open_lo_dynrk", f"open_lo_{lo*100:.1f}%_dynrk", open_lo=lo, recompute_tbrk=True))
    for hi in (0.070, 0.074, 0.082, 0.085, 0.090, 0.095):
        rows.append(_run_case(ctx, d12, "open_hi", f"open_hi_{hi*100:.1f}%", open_hi=hi, recompute_tbrk=False))
        if hi in (0.082, 0.085):
            rows.append(_run_case(ctx, d12, "open_hi_dynrk", f"open_hi_{hi*100:.1f}%_dynrk", open_hi=hi, recompute_tbrk=True))
    for pen in (6.0, 10.0, 15.0):
        sh_lo = np.where((hf["gap_days"].to_numpy() < 3) & (op_h < 0.022), -pen, 0.0)
        st_lo = np.where((~tf["is_monday"].to_numpy()) & (op_t < 0.022), -pen, 0.0)
        rows.append(_run_case(ctx, d12, "open_slope", f"slope_lo1.5_pen-{int(pen)}", open_lo=0.015, recompute_tbrk=True, sc_h_delta=sh_lo, sc_t_delta=st_lo))
        sh_hi = np.where((hf["gap_days"].to_numpy() < 3) & (op_h > 0.078), -pen, 0.0)
        st_hi = np.where((~tf["is_monday"].to_numpy()) & (op_t > 0.078), -pen, 0.0)
        rows.append(_run_case(ctx, d12, "open_slope", f"slope_hi8.5_pen-{int(pen)}", open_hi=0.085, recompute_tbrk=True, sc_h_delta=sh_hi, sc_t_delta=st_hi))

    # 3. d1_seal_tightness
    for tg in (30.0, 32.0, 34.0, 35.0, 38.0, 40.0, 42.0):
        rows.append(_run_case(ctx, d12, "tightness", f"tight_{int(tg)}", tight_thr=tg))
    for pen in (8.0, 12.0):
        rows.append(_run_case(ctx, d12, "tight_slope", f"tight32_pen-{int(pen)}", tight_thr=32.0,
                              sc_h_delta=np.where(tg_h < 37.0, -pen, 0.0), sc_t_delta=np.where(tg_t < 37.0, -pen, 0.0)))

    # 4. Continuous scoring factor breakpoints
    for lo, mid, hi, soft, lbl in [
        (1.5, 2.2, 15.0, False, "amt_lo1.5"), (1.8, 2.2, 12.0, False, "amt_hi12"), (1.8, 2.2, 20.0, False, "amt_hi20"),
        (1.8, 2.2, 999.0, False, "amt_hi_off"), (1.8, 2.2, 15.0, True, "amt_soft"),
    ]:
        rows.append(_run_case(ctx, d12, "amount", lbl, sc_h_delta=_delta_amt(hf, False, lo, mid, hi, soft), sc_t_delta=_delta_amt(tf, True, lo, mid, hi, soft)))
    for lo, mid, hi, soft, lbl in [
        (9.0, 15.0, 16.0, False, "to_hi16"), (9.0, 15.0, 20.0, False, "to_hi20"), (9.0, 15.0, 18.0, True, "to_soft"),
    ]:
        rows.append(_run_case(ctx, d12, "turnover", lbl, sc_h_delta=_delta_to(hf, lo, mid, hi, soft), sc_t_delta=_delta_to(tf, lo, mid, hi, soft)))
    for ml in (0.015, 0.020, 0.030, 0.035):
        rows.append(_run_case(ctx, d12, "mon_lead", f"mon_lead_{ml*100:.1f}%", mon_dir_lead=ml))
    for l1, l2, lin, lbl in [(0.005, 0.015, False, "lead_05_15"), (0.015, 0.025, False, "lead_15_25"), (0.010, 0.020, True, "lead_linear")]:
        rows.append(_run_case(ctx, d12, "auc_lead", lbl, sc_h_delta=_delta_lead(hf, False, l1, l2, lin), sc_t_delta=_delta_lead(tf, True, l1, l2, lin)))
    for lop, his, yzc, lbl in [(30.0, 155.0, 90.0, "mcap_lo30"), (40.0, 155.0, 90.0, "mcap_lo40"), (35.0, 120.0, 90.0, "mcap_hi120"), (35.0, 180.0, 90.0, "mcap_hi180"), (35.0, 155.0, 120.0, "yzcap_120"), (35.0, 155.0, 999.0, "yzcap_off")]:
        rows.append(_run_case(ctx, d12, "mcap", lbl, sc_h_delta=_delta_mcap(hf, lop, his, yzc), sc_t_delta=_delta_mcap(tf, lop, his, yzc)))
    rows.append(_run_case(ctx, d12, "dd20", "drop_d_ov", sc_h_delta=-hf["f_d_ov"].to_numpy(float), sc_t_delta=-tf["f_d_ov"].to_numpy(float)))
    rows.append(_run_case(ctx, d12, "dd20", "dd20_gt92_-40",
                          sc_h_delta=np.where((hf["clean_brk60"].to_numpy() == 0) & hf["f_dd20_d0"].between(0.92, 0.95, inclusive="right").to_numpy(), -40.0, 0.0),
                          sc_t_delta=np.where((~tf["clean_brk60"].to_numpy()) & tf["dd20_d0"].between(0.92, 0.95, inclusive="right").to_numpy(), -40.0, 0.0)))

    out = pd.DataFrame(rows)
    out.to_csv(tc.OUT_DIR / "wave5b_1to2_audit.csv", index=False)
    print(f"[Step3 1to2 DONE in {time.time()-t0:.1f}s] {len(out)} variants -> wave5b_1to2_audit.csv", flush=True)
    cols = ["group", "tag", "m2_80x", "m2_mdd%", "m2_stCasc_80x", "m3_80x", "y25_80x", "oos26_n", "oos26_80x", "m3_mdd%", "m3_stCasc_80x", "m3_stCasc_26x", "m2_add", "m3_add", "m3_casc"]
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
