#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_wave5b_34_45.py — Exhaustive Wave 5B boundary & soft-slope audit for s_3to4 and s_4to5."""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _t1_wave5b_eval as w5e  # noqa: E402


def _eval_3to4_suite(ctx: w5e.Wave5BContext, p34: dict) -> pd.DataFrame:
    tc_map, df_low, fake_ut = p34["trig_cache"], p34["df34_low"], p34["pe34_fake_ut"]
    df = tc_map[0.065]
    sc0 = (df["base_sc"] - df["f_T17_to_out"]).to_numpy(float)
    rows = []

    def _run(grp: str, tag: str, df_use: pd.DataFrame = df, sc_v: np.ndarray | None = None, thr: float = 90.0, mask: np.ndarray | None = None):
        o30, o80 = pat.build_3to4_override(ctx, df_use, fake_ut, sc_vec=sc0 if sc_v is None else sc_v, thr=thr, extra_mask=mask)
        rows.append({"group": grp, **ctx.eval_override(tag, "s_3to4", o30, o80)})

    _run("BASE", "00_BASE_S44")
    # 1. Trigger sweep 5.0%..8.0%
    for tp in (0.050, 0.055, 0.060, 0.070, 0.075, 0.080):
        du = tc_map[tp]
        _run("trig_pct", f"trig_{tp*100:.1f}%", df_use=du, sc_v=(du["base_sc"] - du["f_T17_to_out"]).to_numpy(float))

    # 2. Score cutoff 84..96
    for th in (84, 86, 87, 88, 89, 91, 92, 94, 96):
        _run("score_thr", f"thr_{th}", thr=float(th))

    # 3. open_pct lower (incl <3.0% via df_low) & upper [3.0%, 9.2%]
    df_with_low = pd.concat([df, df_low], ignore_index=True)
    sc_wl = (df_with_low["base_sc"] - df_with_low["f_T17_to_out"]).to_numpy(float)
    op_wl = df_with_low["open_pct"].to_numpy(float)
    for lo in (0.010, 0.020, 0.025):
        _run("open_lo", f"open_lo_{lo*100:.1f}%", df_use=df_with_low, sc_v=sc_wl, mask=(op_wl >= lo))
    for pen in (4.0, 6.0):
        _run("open_lo_slope", f"open_lo2_pen-{int(pen)}", df_use=df_with_low, sc_v=sc_wl - np.where(op_wl < 0.030, pen, 0.0), mask=(op_wl >= 0.020))
    op = df["open_pct"].to_numpy(float)
    for lo in (0.035, 0.040):
        _run("open_lo", f"open_lo_{lo*100:.1f}%", mask=(op >= lo))
    for hi in (0.075, 0.080, 0.085):
        _run("open_hi", f"open_hi_{hi*100:.1f}%", mask=(op <= hi))

    # 4. px_d3 (<=20 +8), chip (>=45 else -10), prev_to ([9.5,28] +3), pos20 (<=0.40 +5), mkt_zt_prev ([35,85] +5), fst, amt
    px = df["px_d3"].to_numpy(float)
    for cut in (15.0, 18.0, 22.0, 25.0):
        _run("px_d3", f"px_le{int(cut)}", sc_v=sc0 - df["f_T01_px20"].to_numpy(float) + np.where(px <= cut, 8.0, 0.0))
    _run("px_d3", "px_soft_20_25_+4", sc_v=sc0 - df["f_T01_px20"].to_numpy(float) + np.where(px <= 20.0, 8.0, np.where(px <= 25.0, 4.0, 0.0)))

    chp = np.maximum(df["lock_top10"].fillna(0.0).to_numpy(float), df["real_free_mcap"].fillna(0.0).to_numpy(float))
    for cut in (40.0, 42.0, 48.0, 50.0):
        _run("chip", f"chip_ge{int(cut)}", sc_v=sc0 - df["f_T16_lock_bad"].to_numpy(float) + np.where(chp >= cut, 0.0, -10.0))
    _run("chip", "chip_soft_40_45_-5", sc_v=sc0 - df["f_T16_lock_bad"].to_numpy(float) + np.where(chp >= 45.0, 0.0, np.where(chp >= 40.0, -5.0, -10.0)))

    pto = df["prev_to"].to_numpy(float)
    for lo, hi in [(8.0, 28.0), (9.5, 25.0), (9.5, 32.0), (12.0, 25.0)]:
        _run("prev_to", f"to_{lo}_{hi}", sc_v=sc0 - df["f_T08_to_gold"].to_numpy(float) + np.where((pto >= lo) & (pto <= hi), 3.0, 0.0))
    _run("prev_to", "to_gt28_pen-5", sc_v=sc0 - np.where(pto > 28.0, 5.0, 0.0))

    p20 = df["pos20_d0"].to_numpy(float)
    for cut in (0.35, 0.45, 0.50):
        _run("pos20", f"pos20_le{cut:.2f}", sc_v=sc0 - df["f_U01_pos20"].to_numpy(float) + np.where(p20 <= cut, 5.0, 0.0))
    _run("pos20", "pos20_soft_40_45_+2.5", sc_v=sc0 - df["f_U01_pos20"].to_numpy(float) + np.where(p20 <= 0.40, 5.0, np.where(p20 <= 0.45, 2.5, 0.0)))

    mzt = df["mkt_zt_prev"].to_numpy(float)
    for lo, hi in [(30, 85), (35, 90), (40, 80)]:
        _run("mkt_zt", f"mzt_{lo}_{hi}", sc_v=sc0 - df["f_T03_zt35_85"].to_numpy(float) + np.where((mzt >= lo) & (mzt <= hi), 5.0, 0.0))

    fs = pd.to_numeric(df["first_seal_time"].astype(str).str.replace(":", "").str[:4], errors="coerce").fillna(9999).to_numpy()
    for hi_t in (1000, 1100):
        _run("seal_time", f"fst_936_{hi_t}", sc_v=sc0 - df["f_T09_seal_early"].to_numpy(float) + np.where((fs >= 936) & (fs <= hi_t), 3.0, 0.0))

    amt_y = (df["prev_amt"] / 1e8).fillna(5.0).to_numpy(float)
    sar = df["seal_amt_ratio"].fillna(0.10).to_numpy(float)
    _run("amt_sar", "amt_lt2_pen-5", sc_v=sc0 - np.where(amt_y < 2.0, 5.0, 0.0))
    _run("amt_sar", "sar_ge25_pen-5", sc_v=sc0 - np.where(sar >= 0.25, 5.0, 0.0))
    return pd.DataFrame(rows)


def _eval_4to5_suite(ctx: w5e.Wave5BContext, df45: pd.DataFrame) -> pd.DataFrame:
    sc0 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
    base_m = df45["in_base_pool"].to_numpy(bool)
    op = df45["open_pct"].to_numpy(float)
    hr = df45["hr_pit"].fillna(0.15).to_numpy(float)
    px = df45["px_d4"].fillna(15.0).to_numpy(float)
    lk = df45["lock_top10"].fillna(40.0).to_numpy(float)
    rm = df45["real_free_mcap"].fillna(25.0).to_numpy(float)
    rows = []

    def _run(grp: str, tag: str, sc_v: np.ndarray = sc0, thr: float = 114.0, mask: np.ndarray = base_m):
        o30, o80 = pat.build_4to5_override(ctx, df45, sc_vec=sc_v, thr=thr, extra_mask=mask)
        rows.append({"group": grp, **ctx.eval_override(tag, "s_4to5", o30, o80)})

    _run("BASE", "00_BASE_S44")
    # 1. Score cutoff 108..120
    for th in (108, 110, 112, 113, 115, 116, 118, 120):
        _run("score_thr", f"thr_{th}", thr=float(th))

    # 2. hr_pit gate (12% BASE) + F58 (22%/25%) + soft slopes
    in_std = ((op >= 0.020) & (op <= 0.075)) & (hr >= 0.12)
    elig_ext = base_m | (~in_std)
    m_op_std = (op >= 0.020) & (op <= 0.075)
    for hcut in (0.00, 0.08, 0.10, 0.15, 0.18, 0.22):
        hm = base_m if hcut >= 0.12 else elig_ext
        _run("hr_pit_gate", f"hr_ge{int(hcut*100)}%", mask=hm & m_op_std & (hr >= hcut))
    for pen in (4.0, 6.0, 8.0):
        _run("hr_pit_slope", f"hr8to12_pen-{int(pen)}", sc_v=sc0 - np.where(hr < 0.12, pen, 0.0), mask=elig_ext & m_op_std & (hr >= 0.08))
    for c1, c2, lbl in [(0.18, 0.22, "f58_18_22"), (0.20, 0.24, "f58_20_24"), (0.24, 0.28, "f58_24_28")]:
        _run("f58_hr", lbl, sc_v=sc0 - df45["f45_f58_headroom"].to_numpy(float) + np.where(hr >= c2, 6.0, np.where(hr >= c1, 4.0, 0.0)))

    # 3. open_pct [2.0%, 7.5%] lower & upper + soft slopes
    m_hr_std = (hr >= 0.12)
    for lo in (0.000, 0.010, 0.015, 0.025, 0.030):
        om = base_m if lo >= 0.020 else elig_ext
        _run("open_lo", f"open_lo_{lo*100:.1f}%", mask=om & m_hr_std & (op >= lo) & (op <= 0.075))
    for hi in (0.065, 0.070, 0.080, 0.085):
        om = base_m if hi <= 0.075 else elig_ext
        _run("open_hi", f"open_hi_{hi*100:.1f}%", mask=om & m_hr_std & (op >= 0.020) & (op <= hi))
    for pen in (4.0, 6.0, 8.0):
        _run("open_slope", f"open_lo0_pen-{int(pen)}", sc_v=sc0 - np.where(op < 0.020, pen, 0.0), mask=elig_ext & m_hr_std & (op >= 0.000) & (op <= 0.075))
        _run("open_slope", f"open_hi8.5_pen-{int(pen)}", sc_v=sc0 - np.where(op > 0.075, pen, 0.0), mask=elig_ext & m_hr_std & (op >= 0.020) & (op <= 0.085))

    # 4. px_d4 (20 yuan -6) & F49 chip
    for cut in (15.0, 18.0, 22.0, 25.0):
        _run("px_d4", f"px_gt{int(cut)}_-6", sc_v=sc0 - df45["f45_env_px_gt20"].to_numpy(float) + np.where(px > cut, -6.0, 0.0))
    _run("px_d4", "px_soft_20_24_-3", sc_v=sc0 - df45["f45_env_px_gt20"].to_numpy(float) + np.where(px > 24.0, -6.0, np.where(px > 20.0, -3.0, 0.0)))

    for c_bad, lbl in [(40.0, "chip_bad40"), (50.0, "chip_bad50")]:
        new_f49 = np.where((lk >= 50.0) & (rm >= 12.0) & (rm <= 35.0), 8.0, np.where((lk >= c_bad) | (rm >= c_bad), 3.0, -8.0))
        _run("f49_chip", lbl, sc_v=sc0 - df45["f45_f49_chip"].to_numpy(float) + new_f49)
    soft_f49 = np.where((lk >= 50.0) & (rm >= 12.0) & (rm <= 35.0), 8.0, np.where((lk >= 45.0) | (rm >= 45.0), 3.0, np.where((lk >= 40.0) | (rm >= 40.0), -4.0, -8.0)))
    _run("f49_chip", "chip_soft_40_45_-4", sc_v=sc0 - df45["f45_f49_chip"].to_numpy(float) + soft_f49)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    ctx = w5e.Wave5BContext()
    p34 = pickle.load(open(tc.CACHE_DIR / "p34_exp.pkl", "rb"))
    df45 = pickle.load(open(tc.CACHE_DIR / "p45_exp.pkl", "rb"))

    out34 = _eval_3to4_suite(ctx, p34)
    out34.to_csv(tc.OUT_DIR / "wave5b_3to4_audit.csv", index=False)
    out45 = _eval_4to5_suite(ctx, df45)
    out45.to_csv(tc.OUT_DIR / "wave5b_4to5_audit.csv", index=False)
    print(f"[Step4 3to4+4to5 DONE in {time.time()-t0:.1f}s] 3to4={len(out34)}, 4to5={len(out45)}", flush=True)
    cols = ["group", "tag", "m2_80x", "m2_mdd%", "m2_stCasc_80x", "m3_80x", "y25_80x", "oos26_n", "oos26_80x", "m3_mdd%", "m3_stCasc_80x", "m3_stCasc_26x", "m2_add", "m3_add", "m3_casc"]
    print("\n=== 3to4 ===")
    print(out34[cols].to_string(index=False))
    print("\n=== 4to5 ===")
    print(out45[cols].to_string(index=False))


if __name__ == "__main__":
    main()
