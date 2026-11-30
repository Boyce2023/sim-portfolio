#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_diag_2124.py
Profile RSS per step and test clean minimalist soft-score variants + tie-breakers strictly in 2021-2024.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _part5_common as p5  # noqa: E402
import _part2_common as cm  # noqa: E402
import s2_v21_cache as c21  # noqa: E402


def eval_plat(env, day_dfs, pit_names, name, builder_fn, use_rot_gate=True, be_peak=0.17, thr_lo=75, thr_hi=135):
    p = {"use_rot_gate": use_rot_gate, "builder": builder_fn}
    pre = {ts: p5.score_and_filter_day(df_d, bool(env["rebound_ok"][ts]), "F7_CUSTOM", p) for ts, df_d in day_dfs.items() if not df_d.empty}
    res_map = {}
    best_k, best_th = None, -1
    for th in range(thr_lo, thr_hi + 1):
        rt = p5.simulate_s2_fast(env, day_dfs, pit_names, cm.TUNE_START, cm.TUNE_END, th, "F7_CUSTOM", p, be_peak, None, pre)
        ns = cm.summarize_north_star(rt["trades"], cm.TUNE_START, cm.TUNE_END)
        res_map[th] = ns
        nt = ns["n_trades"]
        if 18 <= nt <= 28:
            # Plateau-aware selection: average of [th-1, th, th+1] or raw + plateau tie-break
            key = (ns["mfe60_ge40_vol2x_pct"], ns["mfe30_ge30_pct"], -ns["flop20_lt5_pct"], ns["med_mfe60_pct"], -abs(nt - 22))
            if best_k is None or key > best_k:
                best_k, best_th = key, th
    if best_th < 0:
        print(f"  {name:38s} | NO valid thr in [18..28]")
        return
    # Also compute plateau center across valid thresholds with n in [18..28]
    plat_td = [res_map[t]["mfe60_ge40_vol2x_pct"] for t in range(best_th - 1, best_th + 2) if t in res_map and res_map[t]["n_trades"] > 0]
    plat_m30 = [res_map[t]["mfe30_ge30_pct"] for t in range(best_th - 1, best_th + 2) if t in res_map and res_map[t]["n_trades"] > 0]
    plat_fl = [res_map[t]["flop20_lt5_pct"] for t in range(best_th - 1, best_th + 2) if t in res_map and res_map[t]["n_trades"] > 0]
    b = res_map[best_th]
    print(
        f"  {name:38s} | T{best_th:3d} n={b['n_trades']:2d} | td2x={b['mfe60_ge40_vol2x_pct']:5.2f}% (p3={np.mean(plat_td):5.2f}%) "
        f"| m40_20={b['mfe40_ge20_pct']:5.2f}% m30_30={b['mfe30_ge30_pct']:5.2f}% (p3={np.mean(plat_m30):5.2f}%) med60={b['med_mfe60_pct']:5.2f}% flp20={b['flop20_lt5_pct']:5.2f}% (p3={np.mean(plat_fl):5.2f}%)",
        flush=True,
    )


def main():
    t0 = time.time()
    tmp_ex = Path("/tmp/s2_p5_trunc_diag")
    if tmp_ex.exists():
        shutil.rmtree(tmp_ex)
    c21.build_v21_trunc_caches(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    print(f"[RSS after build_trunc] {cm.rss_mb()} MB")
    env = p5.load_s2_part5_env(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    print(f"[RSS after load_env] {cm.rss_mb()} MB")
    pit_names = cm.load_pit_names(cm.TUNE_END)
    masks = p5.build_hard_masks(env)
    print(f"[RSS after masks] {cm.rss_mb()} MB")
    day_dfs = p5.extract_elig_day_dfs(env, masks, include_all_g1c=True)
    del masks
    gc.collect()
    print(f"[RSS after extract_day_dfs] {cm.rss_mb()} MB (elapsed {round(time.time()-t0,1)}s)")

    # Test clean minimalist scoring architectures with tie = rk_wave vs tie_v21 vs k2_t5_r20
    def mk(stock_fn, sec_fn, tie_mode="wave", rot_pen=0):
        def _b(df: pd.DataFrame, rebound_on: bool, p: dict):
            sc = stock_fn(df) + sec_fn(df)
            if rot_pen and not rebound_on:
                sc = sc - rot_pen
            if tie_mode == "v21":
                tie = df["tie_v21"].to_numpy(np.float32)
            elif tie_mode == "wave":
                tie = (np.nan_to_num(df["rk_wave"].to_numpy(np.float32), nan=0.0) + 0.2 * np.nan_to_num(df["sw2_el"].to_numpy(np.float32), nan=0.5)).astype(np.float32)
            elif tie_mode == "t5wave":
                tie = (np.nan_to_num(df["rk_wave"].to_numpy(np.float32), nan=0.0) + 0.5 * np.nan_to_num(df["k2_t5_r20"].to_numpy(np.float32), nan=0.0)).astype(np.float32)
            return sc, tie, np.ones(len(df), dtype=bool)
        return _b

    def stk_min4_v1(df):
        # 5 rules: R2 + R3 + R5 + wave/20cm + R12 + climax
        rkw = df["rk_wave"].to_numpy(np.float32); rk20 = df["rk_20cm"].to_numpy(np.float32)
        p180 = df["pos180"].to_numpy(np.float32)
        clx = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0)
        r7 = np.where(rkw >= 0.90, 6, np.where(rk20 >= 0.90, 5, 0))
        return 60 + df["R2_brk_vol"].to_numpy(np.int32) + df["R3_ignite"].to_numpy(np.int32) + df["R5_fund"].to_numpy(np.int32) + r7 + df["R12_pm_crowd"].to_numpy(np.int32) + clx

    def stk_wave_strong(df):
        # Wave-centric minimalist (6 stock rules):
        # 1) Wave persistence (day_r60 +0.166): >=0.75 +5, >=0.90 +10; else 20cm >=0.90 +5
        # 2) R2 brk + amt20v60 (+3/+6/+4)
        # 3) R3 ignite (+3/+6/+10)
        # 4) R5 fund (+2/+6/+10/+4)
        # 5) Crowd penalty (fh>=120 or pm>=2 -5, fh>=220 or pm>=3 -10) (day_r60 +0.105)
        # 6) Climax -12
        rkw = df["rk_wave"].to_numpy(np.float32); rk20 = df["rk_20cm"].to_numpy(np.float32)
        p180 = df["pos180"].to_numpy(np.float32)
        fh = df["fh_cnt"].to_numpy(np.float32); pm = df["pm_prev4q"].to_numpy(np.float32)
        w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
        crd = np.where((pm >= 3) | (fh >= 220), -10, np.where((pm >= 2) | (fh >= 120), -5, 0))
        clx = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0)
        return 60 + w_pts + df["R2_brk_vol"].to_numpy(np.int32) + df["R3_ignite"].to_numpy(np.int32) + df["R5_fund"].to_numpy(np.int32) + crd + clx

    def stk_wave_nor5(df):
        # Pure price/volume/crowd (5 stock rules, zero R5):
        rkw = df["rk_wave"].to_numpy(np.float32); rk20 = df["rk_20cm"].to_numpy(np.float32)
        p180 = df["pos180"].to_numpy(np.float32)
        fh = df["fh_cnt"].to_numpy(np.float32); pm = df["pm_prev4q"].to_numpy(np.float32)
        w_pts = np.where(rkw >= 0.90, 12, np.where(rkw >= 0.75, 6, np.where(rk20 >= 0.90, 6, 0)))
        crd = np.where((pm >= 3) | (fh >= 220), -10, np.where((pm >= 2) | (fh >= 120), -5, 0))
        clx = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0)
        return 60 + w_pts + df["R2_brk_vol"].to_numpy(np.int32) + df["R3_ignite"].to_numpy(np.int32) + crd + clx

    def sec_f3(df):
        rk = df["k2_rk_native"].to_numpy(np.int16)
        return np.where(rk <= 8, 10, np.where(rk <= 20, 4, np.where(rk > 40, -8, 0))).astype(np.int32)

    def sec_f4(df):
        rk = df["k2_rk_t5_r20"].to_numpy(np.int16)
        return np.where(rk <= 8, 10, np.where(rk <= 20, 4, np.where(rk > 40, -8, 0))).astype(np.int32)

    def sec_f4_antistrk(df):
        rk = df["k2_rk_t5_r20"].to_numpy(np.int16)
        stk = df["sw2_streak"].to_numpy(np.float32)
        return np.where(rk <= 8, 10, np.where(rk <= 20, 4, np.where(rk > 40, -8, 0))).astype(np.int32) - np.where(stk >= 3, 6, 0)

    def sec_f4_zt(df):
        rk = df["k2_rk_t5_r20"].to_numpy(np.int16)
        zt5 = df["sw2_zt5"].to_numpy(np.float32)
        stk = df["sw2_streak"].to_numpy(np.float32)
        return np.where(rk <= 8, 10, np.where(rk <= 20, 4, np.where(rk > 40, -8, 0))).astype(np.int32) + np.where(np.isfinite(zt5) & (zt5 >= 0.03), 5, 0) - np.where(stk >= 3, 6, 0)

    def sec_f4_shr(df):
        rk = df["k2_rk_t5_r20"].to_numpy(np.int16)
        shr = df["k2_sh_ratio"].to_numpy(np.float32)
        return np.where(rk <= 8, 10, np.where(rk <= 20, 4, np.where(rk > 40, -8, 0))).astype(np.int32) + np.where(np.isfinite(shr) & (shr >= 1.10), 4, 0)

    def sec_f5_rev(df):
        rk_nat = df["k2_rk_native"].to_numpy(np.int16)
        stk = df["sw2_streak"].to_numpy(np.float32)
        k_r20 = df["k2_ew_r20"].to_numpy(np.float32); k_r5 = df["k2_ew_r5"].to_numpy(np.float32)
        k_dd40 = df["k2_dd40_min10"].to_numpy(np.float32); hl = df["h_lead"].to_numpy(np.float32)
        low_pb = (np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))
        fresh = (np.isfinite(k_r5) & (k_r5 >= 0.015))
        not_hot = (stk < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15)))
        overhot = (stk >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18))
        return np.where(low_pb & fresh & np.isfinite(hl) & (hl >= 0) & not_hot, 10, np.where(overhot, -10, 0)).astype(np.int32)

    print("\n=== TIE-BREAKER & WAVE-STRONG GRID (2021-2024 ONLY) ===")
    for tie_m in ["v21", "wave", "t5wave"]:
        print(f"-- tie={tie_m} --")
        for s_lbl, s_fn in [("MIN4_V1", stk_min4_v1), ("WAVE_STR", stk_wave_strong), ("WAVE_NOR5", stk_wave_nor5)]:
            for sec_lbl, sec_fn in [("F3", sec_f3), ("F4", sec_f4), ("F4_AS", sec_f4_antistrk), ("F4_ZT", sec_f4_zt), ("F4_SHR", sec_f4_shr), ("F5_REV", sec_f5_rev)]:
                eval_plat(env, day_dfs, pit_names, f"{s_lbl}+{sec_lbl}", mk(s_fn, sec_fn, tie_m), use_rot_gate=True, be_peak=0.17)

    c21.close_s2_v21_env(env)
    shutil.rmtree(tmp_ex, ignore_errors=True)
    print(f"\n[Done Diag 21-24] {round(time.time()-t0,1)}s RSS={cm.rss_mb()} MB")


if __name__ == "__main__":
    main()
