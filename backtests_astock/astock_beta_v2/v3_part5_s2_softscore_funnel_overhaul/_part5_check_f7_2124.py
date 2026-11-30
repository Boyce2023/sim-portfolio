#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_check_f7_2124.py
Inspect threshold plateaus in 2021-2024 for F0..F7 candidates (strictly CACHE_NF_TRUNC <= 2024-12-31).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _part5_common as p5  # noqa: E402
import _part2_common as cm  # noqa: E402
import s2_v21_cache as c21  # noqa: E402


def main():
    tmp_ex = Path("/tmp/s2_p5_trunc_chk")
    if tmp_ex.exists():
        shutil.rmtree(tmp_ex)
    c21.build_v21_trunc_caches(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    env = p5.load_s2_part5_env(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    pit_names = cm.load_pit_names(cm.TUNE_END)
    masks = p5.build_hard_masks(env)
    day_dfs = p5.extract_elig_day_dfs(env, masks, include_all_g1c=True)
    del masks; gc.collect()

    def build_wave_f4(df, rebound_on, p):
        rkw = df["rk_wave"].to_numpy(np.float32); rk20 = df["rk_20cm"].to_numpy(np.float32)
        p180 = df["pos180"].to_numpy(np.float32)
        fh = df["fh_cnt"].to_numpy(np.float32); pm = df["pm_prev4q"].to_numpy(np.float32)
        w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
        crd = np.where((pm >= 3) | (fh >= 220), -10, np.where((pm >= 2) | (fh >= 120), -5, 0))
        clx = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0)
        sc = 60 + w_pts + df["R2_brk_vol"].to_numpy(np.int32) + df["R3_ignite"].to_numpy(np.int32) + df["R5_fund"].to_numpy(np.int32) + crd + clx
        rk = df["k2_rk_t5_r20"].to_numpy(np.int16)
        stk = df["sw2_streak"].to_numpy(np.float32)
        sc = sc + np.where(rk <= 8, 10, np.where(rk <= 20, 4, np.where(rk > 40, -8, 0)))
        if p.get("anti_streak", True):
            sc = sc - np.where(stk >= 3, 6, 0)
        rot_pen = int(p.get("rot_pen", 0))
        if rot_pen != 0 and not rebound_on:
            sc = sc - rot_pen
        tie = (np.nan_to_num(rkw, nan=0.0) + 0.2 * np.nan_to_num(df["sw2_el"].to_numpy(np.float32), nan=0.5)).astype(np.float32)
        return sc, tie, np.ones(len(df), dtype=bool)

    for label, p_cfg, bep in [
        ("F7a WAVE_F4_AS (BE17, rotHard)", {"use_rot_gate": True, "anti_streak": True, "rot_pen": 0}, 0.17),
        ("F7b WAVE_F4_AS (BE=None, rotHard)", {"use_rot_gate": True, "anti_streak": True, "rot_pen": 0}, None),
        ("F7c WAVE_F4_AS (BE17, rotSoft-6)", {"use_rot_gate": False, "anti_streak": True, "rot_pen": 6}, 0.17),
        ("F7d WAVE_F4_AS (BE=None, rotSoft-6)", {"use_rot_gate": False, "anti_streak": True, "rot_pen": 6}, None),
        ("F7e WAVE_F4_AS (BE17, rotSoft-10)", {"use_rot_gate": False, "anti_streak": True, "rot_pen": 10}, 0.17),
        ("F7f WAVE_F4_AS (BE17, rotOff)", {"use_rot_gate": False, "anti_streak": True, "rot_pen": 0}, 0.17),
    ]:
        p = dict(p_cfg); p["builder"] = build_wave_f4
        pre = {ts: p5.score_and_filter_day(df_d, bool(env["rebound_ok"][ts]), "F7_CUSTOM", p) for ts, df_d in day_dfs.items() if not df_d.empty}
        print(f"\n=== {label} ===")
        for th in range(98, 113):
            rt = p5.simulate_s2_fast(env, day_dfs, pit_names, cm.TUNE_START, cm.TUNE_END, th, "F7_CUSTOM", p, bep, None, pre)
            ns = cm.summarize_north_star(rt["trades"], cm.TUNE_START, cm.TUNE_END)
            if ns["n_trades"] >= 14:
                print(f"  T{th:3d}: n={ns['n_trades']:2d} td2x={ns['mfe60_ge40_vol2x_pct']:5.2f}% td={ns['mfe60_ge40_pct']:5.2f}% m40_20={ns['mfe40_ge20_pct']:5.2f}% m30_30={ns['mfe30_ge30_pct']:5.2f}% med60={ns['med_mfe60_pct']:5.2f}% mean60={ns['mean_mfe60_pct']:5.2f}% flp20={ns['flop20_lt5_pct']:5.2f}%")

    c21.close_s2_v21_env(env)
    shutil.rmtree(tmp_ex, ignore_errors=True)


if __name__ == "__main__":
    main()
