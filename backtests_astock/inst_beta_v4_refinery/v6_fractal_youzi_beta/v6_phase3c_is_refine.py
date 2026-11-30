#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v6_phase3c_is_refine.py
Strictly IS (2016-2023) refinement of:
1. Pure Scaled Youzi 10x Pry plateau (bias20 threshold x sw2_ex10 x pry_max_hold)
2. Capacity-gated T5 (SW1>=5% -> SW2>=1.5%) + V6 clean wave / anti-chase / no-tight-trail
3. Dual Scaled Youzi Engine (Panic 10x Pry + Bull Capacity 20x Dragon)
Strictly ZERO OOS peeking, ZERO accounting/valuation/low-vol, RSS < 1.5 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
OUT_ROOT = Path(__file__).resolve().parent
if str(OUT_ROOT) not in sys.path:
    sys.path.insert(0, str(OUT_ROOT))

from v6_sim_lib import SimConfig, build_sim_env, simulate_single_slot, summarize_window  # noqa: E402
from v6_phase3_lab import (  # noqa: E402
    _rank_1d_mask,
    check_rss,
    lag_mat,
    load_clean,
    load_crowd,
    load_sparse_track,
    map_sw_to_stocks,
    roll_max,
    roll_mean,
    roll_min,
    save_sparse_track,
    sw_ret_mat,
)


def stage_build(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    tr_dir.mkdir(parents=True, exist_ok=True)
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    ac = load_clean(cache_dir / "adj_close.npy", ht, fill_nan=True)
    ah = load_clean(cache_dir / "adj_high.npy", ht, fill_nan=False, ac_fallback=ac)
    al = load_clean(cache_dir / "adj_low.npy", ht, fill_nan=False, ac_fallback=ac)
    ao = load_clean(cache_dir / "adj_open.npy", ht, fill_nan=False, ac_fallback=ac)
    T, N = ac.shape

    is_yang = (ac > ao)
    clv_d = (ac - al) / np.maximum(ah - al, 1e-6)
    uwick_d = (ah - np.maximum(ao, ac)) / np.maximum(ah - al, 1e-6)
    del ao, ah, al
    gc.collect()

    r1 = ac / lag_mat(ac, 1) - 1.0
    r10 = ac / lag_mat(ac, 10) - 1.0
    r15 = ac / lag_mat(ac, 15) - 1.0
    up_d = (r1 > 0).astype(np.float32)
    del r1
    ma20 = roll_mean(ac, 20, 15)
    bias20 = ac / np.maximum(ma20, 1e-6) - 1.0
    del ac, ma20
    gc.collect()

    wave_tight10 = (roll_mean(clv_d, 10, 5) + roll_mean(up_d, 10, 5) - roll_mean(uwick_d, 10, 5)) * np.clip(r10 + 0.25, 0.05, 0.70)
    del up_d, uwick_d
    turn = np.load(cache_dir / "turn.npy", allow_pickle=False)
    m_trn15 = roll_mean(turn, 15, 7)
    del turn
    turn_forged15 = np.exp(-((m_trn15 - 6.0) ** 2) / (2.0 * 4.5 ** 2)) * np.clip(r15 + 0.10, 0.0, 0.80)
    del m_trn15, r15

    amt_yi = (np.load(cache_dir / "amount_yuan.npy", allow_pickle=False) * np.float32(1e-8)).astype(np.float32)
    amt20_yi = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False)
    amt_surge = np.clip(amt_yi / np.maximum(amt20_yi, 1e-4), 1.0, 4.0)
    amt12 = amt_yi >= (1.2 * amt20_yi)
    amt13 = amt_yi >= (1.3 * amt20_yi)
    del amt_yi, amt20_yi, ht
    gc.collect()

    xq_surge, lh10 = load_crowd(cache_dir, T, N)
    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw3_id = np.load(cache_dir / "sw3_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw3_r1 = np.load(cache_dir / "sw3_ew_r1.npy", allow_pickle=False)
    sw2_ex10 = r10 - map_sw_to_stocks(sw_ret_mat(sw2_r1, 10), sw2_id)
    sw3_ex10 = r10 - map_sw_to_stocks(sw_ret_mat(sw3_r1, 10), sw3_id)
    del sw2_id, sw3_id, sw2_r1, sw3_r1, r10

    sweet_bias20 = np.exp(-((bias20 + 0.16) ** 2) / (2.0 * 0.06 ** 2))
    sc_pry = (
        0.35 * np.clip(sw2_ex10 * 5.0 + 0.5, 0.0, 1.5)
        + 0.20 * np.clip(sw3_ex10 * 5.0 + 0.5, 0.0, 1.5)
        + 0.25 * np.clip(turn_forged15 * 4.0, 0.0, 1.5)
        + 0.20 * np.clip(wave_tight10 * 2.0, 0.0, 1.5)
        + 0.25 * sweet_bias20
        + 0.10 * np.log1p(amt_surge - 1.0)
        - 0.15 * np.clip(np.log1p(xq_surge) - 1.0, 0.0, 1.0)
    ).astype(np.float32)

    base = elig & is_yang & (clv_d >= 0.55) & (lh10 < 0.20) & (xq_surge < 4.0) & (bias20 >= -0.32)
    configs = {
        "P_B14_EXM05": base & amt13 & (bias20 <= -0.14) & (sw2_ex10 > -0.05),
        "P_B14_EX00":  base & amt13 & (bias20 <= -0.14) & (sw2_ex10 > 0.00),
        "P_B12_EX00":  base & amt12 & (bias20 <= -0.12) & (sw2_ex10 > 0.00),
        "P_B12_EXM02": base & amt12 & (bias20 <= -0.12) & (sw2_ex10 > -0.02),
        "P_B11_EX01":  base & amt12 & (bias20 <= -0.11) & (sw2_ex10 > 0.01),
        "P_B10_EX02":  base & amt12 & (bias20 <= -0.10) & (sw2_ex10 > 0.02),
    }
    for nm, msk in configs.items():
        d_n = save_sparse_track(tr_dir, nm, sc_pry, msk)
        # Also save hybrid with T5_CAP_SW1_SW2_DRAGON
        sc_t5, m_t5 = load_sparse_track(tr_dir, "T5_CAP_SW1_SW2_DRAGON", (T, N))
        save_sparse_track(tr_dir, f"H_{nm}", np.where(msk, sc_pry + 2.0, sc_t5).astype(np.float32), msk | m_t5)
        del sc_t5, m_t5
        print(f"  built {nm}: active_days={d_n}")

    rss = check_rss("stage_build_refine")
    print(f"[build_refine] RSS={rss} MB ({time.time()-t0:.1f}s)")


def stage_eval(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    sim_env = build_sim_env(cache_dir)
    shape = sim_env["ac"].shape

    rows = []
    pry_tracks = ["P_B14_EXM05", "P_B14_EX00", "P_B12_EX00", "P_B12_EXM02", "P_B11_EX01", "P_B10_EX02"]
    for tn in pry_tracks:
        sc_m, msk_m = load_sparse_track(tr_dir, tn, shape)
        for pmh in (6, 8, 10, 12, 15):
            cfg = SimConfig(config_id=f"{tn}__H{pmh}", one_way_bps=30.0, score_min=0.0, exit_mode="PRY_HORIZON", min_hold_days=5, pry_max_hold=pmh, trail_unlock_gain=9.0, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=False)
            tr, nav = simulate_single_slot(cache_dir, sc_m, msk_m, cfg, start_date="2016-01-04", env=sim_env)
            is_s = summarize_window(nav, tr, "2016-01-04", "2023-12-29")
            rows.append({"kind": "PRY_PURE", "track": tn, "exit": f"PRY_H{pmh}", **{f"is_{k}": v for k, v in is_s.items()}})
        del sc_m, msk_m
        gc.collect()

    for tn in [f"H_{p}" for p in pry_tracks]:
        sc_m, msk_m = load_sparse_track(tr_dir, tn, shape)
        for pmh in (8, 10):
            for reg_flag in (False, True):
                cfg = SimConfig(config_id=f"{tn}__DUAL_H{pmh}_REG{int(reg_flag)}", one_way_bps=30.0, score_min=0.0, exit_mode="DUAL_FRACTAL", min_hold_days=5, pry_max_hold=pmh, trail_unlock_gain=9.0, enable_rotten_exit=False, enable_climax_exit=False, enable_sector_collapse=False, enable_reg_exit=reg_flag, max_hold_days=90)
                tr, nav = simulate_single_slot(cache_dir, sc_m, msk_m, cfg, start_date="2016-01-04", env=sim_env)
                is_s = summarize_window(nav, tr, "2016-01-04", "2023-12-29")
                rows.append({"kind": "DUAL", "track": tn, "exit": f"DUAL_H{pmh}_REG{int(reg_flag)}", **{f"is_{k}": v for k, v in is_s.items()}})
        del sc_m, msk_m
        gc.collect()

    df = pd.DataFrame(rows).sort_values("is_calmar", ascending=False)
    df.to_csv(OUT_ROOT / "v6_is_refine_grid.csv", index=False)
    print("\n=== TOP 12 PURE PRY (IS 2016-2023) ===")
    print(df[df["kind"] == "PRY_PURE"].head(12)[["track", "exit", "is_n_trades", "is_wr_pct", "is_pl_ratio", "is_ret_pct", "is_excess_pct", "is_mdd_pct", "is_calmar", "is_exposure_pct"]].to_string(index=False))
    print("\n=== TOP 12 DUAL ENGINE (IS 2016-2023) ===")
    print(df[df["kind"] == "DUAL"].head(12)[["track", "exit", "is_n_trades", "is_wr_pct", "is_pl_ratio", "is_ret_pct", "is_excess_pct", "is_mdd_pct", "is_calmar", "is_exposure_pct"]].to_string(index=False))
    rss = check_rss("stage_eval_refine")
    print(f"[eval_refine] RSS={rss} MB ({time.time()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "build", "eval"])
    args = ap.parse_args()
    cache_dir = OUT_ROOT / "_cache_v6"
    tr_dir = OUT_ROOT / "_cache_v6_tracks"
    if args.stage == "all":
        for st in ("build", "eval"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "build":
        stage_build(cache_dir, tr_dir)
    elif args.stage == "eval":
        stage_eval(cache_dir, tr_dir)


if __name__ == "__main__":
    main()
