#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_refine_2124.py
Strictly 2021-2024 ONLY (CACHE_NF_TRUNC <= 2024-12-31) plateau & minimalist soft-score refinement.
Tests clean rule sets, sector directionality (F3 vs F4 vs F5 vs F6), BE=None, and soft rot_gate.
Zero peeking at 2025-2026.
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


def eval_plateau(env: dict, day_dfs: dict[int, pd.DataFrame], pit_names: dict, name: str, builder_fn,
                 use_rot_gate: bool = True, be_peak: float | None = 0.17, thr_lo: int = 75, thr_hi: int = 128) -> None:
    p = {"use_rot_gate": use_rot_gate, "builder": builder_fn}
    pre_sorted = {
        ts: p5.score_and_filter_day(df_d, bool(env["rebound_ok"][ts]), "F7_CUSTOM", p)
        for ts, df_d in day_dfs.items() if not df_d.empty
    }
    res_map = {}
    best_k, best_th = None, -1
    for th in range(thr_lo, thr_hi + 1):
        res_t = p5.simulate_s2_fast(env, day_dfs, pit_names, cm.TUNE_START, cm.TUNE_END, th, "F7_CUSTOM", p, be_peak, None, pre_sorted)
        ns_t = cm.summarize_north_star(res_t["trades"], cm.TUNE_START, cm.TUNE_END)
        res_map[th] = ns_t
        nt = ns_t["n_trades"]
        if 18 <= nt <= 28:
            # Objective prioritizing true dragon rate, 30d>=30%, low flop20, and plateau stability
            key = (ns_t["mfe60_ge40_vol2x_pct"], ns_t["mfe30_ge30_pct"], -ns_t["flop20_lt5_pct"], ns_t["med_mfe60_pct"], -abs(nt - 22))
            if best_k is None or key > best_k:
                best_k, best_th = key, th
    if best_th < 0:
        print(f"  {name:36s} | NO valid thr in n=[18..28]")
        return
    # Check 3-point plateau [best_th-1, best_th, best_th+1]
    plat_td = [res_map[t]["mfe60_ge40_vol2x_pct"] for t in range(best_th - 1, best_th + 2) if t in res_map and res_map[t]["n_trades"] > 0]
    plat_fl = [res_map[t]["flop20_lt5_pct"] for t in range(best_th - 1, best_th + 2) if t in res_map and res_map[t]["n_trades"] > 0]
    b = res_map[best_th]
    print(
        f"  {name:36s} | T{best_th:3d} n={b['n_trades']:2d} | td2x={b['mfe60_ge40_vol2x_pct']:5.2f}% (plat {np.mean(plat_td):5.2f}%) "
        f"| m40_20={b['mfe40_ge20_pct']:5.2f}% m30_30={b['mfe30_ge30_pct']:5.2f}% med60={b['med_mfe60_pct']:5.2f}% mean60={b['mean_mfe60_pct']:5.2f}% flp20={b['flop20_lt5_pct']:5.2f}% (plat {np.mean(plat_fl):5.2f}%)",
        flush=True,
    )


def main() -> None:
    t0 = time.time()
    tmp_ex = Path("/tmp/s2_p5_trunc_ref")
    if tmp_ex.exists():
        shutil.rmtree(tmp_ex)
    c21.build_v21_trunc_caches(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    env = p5.load_s2_part5_env(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    pit_names = cm.load_pit_names(cm.TUNE_END)
    masks = p5.build_hard_masks(env)
    day_dfs = p5.extract_elig_day_dfs(env, masks, include_all_g1c=True)
    del masks
    gc.collect()

    def _stock_core(df: pd.DataFrame, smode: str) -> tuple[np.ndarray, np.ndarray]:
        n = len(df)
        sc = np.full(n, 60, dtype=np.int32)
        r2 = df["R2_brk_vol"].to_numpy(np.int32)
        r3 = df["R3_ignite"].to_numpy(np.int32)
        r5 = df["R5_fund"].to_numpy(np.int32)
        r12 = df["R12_pm_crowd"].to_numpy(np.int32)
        rkw = df["rk_wave"].to_numpy(np.float32)
        rk20 = df["rk_20cm"].to_numpy(np.float32)
        p180 = df["pos180"].to_numpy(np.float32)
        ab20 = df["ac_gt_ma20"].to_numpy(bool)
        climax = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0).astype(np.int32)

        if smode == "MIN5_V1":
            # 6-rule stock core: R2 + R3 + R5 + wave/20cm(6/5) + R12 + climax
            mw = rkw >= 0.90
            r7_m = np.where(mw, 6, np.where(rk20 >= 0.90, 5, 0)).astype(np.int32)
            sc = sc + r2 + r3 + r5 + r7_m + r12 + climax
        elif smode == "MIN5_WAVE_BOOST":
            # 2-tier rk_wave (+6/+12) + rk_20cm (+5) + R2 + R3 + R5 + R12 + climax
            r7_w = np.where(rkw >= 0.92, 12, np.where(rkw >= 0.80, 6, 0)).astype(np.int32)
            r7_e = np.where((rkw < 0.92) & (rk20 >= 0.88), 5, 0).astype(np.int32)
            sc = sc + r2 + r3 + r5 + r7_w + r7_e + r12 + climax
        elif smode == "MIN5_WAVE_SOFT_TREND":
            # Also light trend soft score (ab20 & 0.45<=p180<=0.90 +4, ~ab20 -4)
            r7_w = np.where(rkw >= 0.92, 12, np.where(rkw >= 0.80, 6, 0)).astype(np.int32)
            r7_e = np.where((rkw < 0.92) & (rk20 >= 0.88), 5, 0).astype(np.int32)
            tr_s = np.where(ab20 & (p180 >= 0.45) & (p180 <= 0.90), 4, np.where(~ab20, -4, 0)).astype(np.int32)
            sc = sc + r2 + r3 + r5 + r7_w + r7_e + r12 + climax + tr_s
        elif smode == "MIN4_NO_R5":
            # Ultra-pure price-volume-crowding (drop R5 fund & h_lead): R2 + R3 + wave/20cm(12/6/5) + R12 + climax
            r7_w = np.where(rkw >= 0.92, 12, np.where(rkw >= 0.80, 6, 0)).astype(np.int32)
            r7_e = np.where((rkw < 0.92) & (rk20 >= 0.88), 5, 0).astype(np.int32)
            sc = sc + r2 + r3 + r7_w + r7_e + r12 + climax

        tie = (np.nan_to_num(df["k2_t5_r20"].to_numpy(np.float32), nan=0.0) + 0.05 * np.nan_to_num(rkw, nan=0.0)).astype(np.float32)
        return sc, tie

    def _mk(smode: str, sec_mode: str, rot_pen: int = 0):
        def _b(df: pd.DataFrame, rebound_on: bool, p: dict):
            sc, tie = _stock_core(df, smode)
            rk_t5 = df["k2_rk_t5_r20"].to_numpy(np.int16)
            rk_nat = df["k2_rk_native"].to_numpy(np.int16)
            stk = df["sw2_streak"].to_numpy(np.float32)
            zt5 = df["sw2_zt5"].to_numpy(np.float32)
            shr = df["k2_sh_ratio"].to_numpy(np.float32)
            k_r20 = df["k2_ew_r20"].to_numpy(np.float32)
            k_r5 = df["k2_ew_r5"].to_numpy(np.float32)
            k_r3 = df["k2_ew_r3"].to_numpy(np.float32)
            k_dd40 = df["k2_dd40_min10"].to_numpy(np.float32)
            hl = df["h_lead"].to_numpy(np.float32)
            hl_pos = np.isfinite(hl) & (hl >= 0.0)

            if sec_mode == "F3_NATIVE":
                sc = sc + np.where(rk_nat <= 8, 10, np.where(rk_nat <= 20, 4, np.where(rk_nat > 40, -8, 0))).astype(np.int32)
            elif sec_mode == "F4_TOP5":
                sc = sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32)
            elif sec_mode == "F4_TOP5_ANTI_STRK":
                sc = sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32) - np.where(stk >= 3, 6, 0).astype(np.int32)
            elif sec_mode == "F4_TOP5_SHR_ZT":
                # S3 big-cap top5 + zt5 pulse (+4) + sh_ratio >= 1.1 (+4) - streak>=3 (-6)
                sc = (
                    sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32)
                    + np.where(np.isfinite(zt5) & (zt5 >= 0.03), 4, 0).astype(np.int32)
                    + np.where(np.isfinite(shr) & (shr >= 1.10), 4, 0).astype(np.int32)
                    - np.where(stk >= 3, 6, 0).astype(np.int32)
                )
            elif sec_mode == "F4_TOP5_SHR_ONLY":
                sc = (
                    sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32)
                    + np.where(np.isfinite(shr) & (shr >= 1.10), 4, 0).astype(np.int32)
                )
            elif sec_mode == "F4_TOP5_ZT_ANTI_STRK":
                sc = (
                    sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32)
                    + np.where(np.isfinite(zt5) & (zt5 >= 0.03), 5, 0).astype(np.int32)
                    - np.where(stk >= 3, 6, 0).astype(np.int32)
                )
            elif sec_mode == "F5_REV":
                low_pb = (np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))
                fresh_up = (np.isfinite(k_r5) & (k_r5 >= 0.015)) | (np.isfinite(k_r3) & (k_r3 >= 0.008))
                not_hot = (stk < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15)))
                rot_sw = low_pb & fresh_up & hl_pos & not_hot
                overhot = (stk >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18))
                sc = sc + np.where(rot_sw, 10, np.where(overhot, -10, 0)).astype(np.int32)

            if rot_pen != 0 and not rebound_on:
                sc = sc - rot_pen
            return sc, tie, np.ones(len(df), dtype=bool)
        return _b

    print("=== 2021-2024 PLATEAU REFINEMENT (ZERO PEEK!) ===")
    for sm in ["MIN5_V1", "MIN5_WAVE_BOOST", "MIN5_WAVE_SOFT_TREND", "MIN4_NO_R5"]:
        for secm in ["F3_NATIVE", "F4_TOP5", "F4_TOP5_ANTI_STRK", "F4_TOP5_SHR_ONLY", "F4_TOP5_ZT_ANTI_STRK", "F4_TOP5_SHR_ZT", "F5_REV"]:
            eval_plateau(env, day_dfs, pit_names, f"{sm} + {secm}", _mk(sm, secm), use_rot_gate=True, be_peak=0.17)

    print("\n=== TEST BE=None & SOFT ROT_GATE ON BEST 21-24 ===")
    for sm, secm in [("MIN5_V1", "F4_TOP5_ANTI_STRK"), ("MIN5_WAVE_BOOST", "F4_TOP5_ANTI_STRK"), ("MIN5_WAVE_BOOST", "F4_TOP5_ZT_ANTI_STRK"), ("MIN5_WAVE_BOOST", "F4_TOP5_SHR_ZT")]:
        eval_plateau(env, day_dfs, pit_names, f"{sm}+{secm} BE=None", _mk(sm, secm, 0), use_rot_gate=True, be_peak=None)
        eval_plateau(env, day_dfs, pit_names, f"{sm}+{secm} rotSoft-6", _mk(sm, secm, 6), use_rot_gate=False, be_peak=0.17)
        eval_plateau(env, day_dfs, pit_names, f"{sm}+{secm} BE=None+rotS6", _mk(sm, secm, 6), use_rot_gate=False, be_peak=None)

    c21.close_s2_v21_env(env)
    shutil.rmtree(tmp_ex, ignore_errors=True)
    print(f"\n[Refine 21-24 Done] {round(time.time() - t0, 1)}s RSS={cm.rss_mb()} MB")


if __name__ == "__main__":
    main()
