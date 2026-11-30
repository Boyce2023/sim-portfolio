#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v6_phase4_seal.py
Multi-subprocess (< 1.65 GB RSS each) Final Seal, Plateau, K-line Audit, Gap Benchmark,
and 2024-12-31 Physical Hard Truncation Verification for V6 Fractal Youzi Beta.
Strictly ZERO accounting, valuation, or volatility-targeting items; ZERO -12% hard stops.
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

from v6_sim_lib import (  # noqa: E402
    SimConfig,
    build_sim_env,
    compute_gap_benchmark,
    simulate_single_slot,
    summarize_window,
    verify_kline_trades,
)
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
    save_sparse_track,
    sw_ret_mat,
)


PRIMARY_CFG_KW = dict(
    score_min=0.0,
    exit_mode="PRY_HORIZON",
    min_hold_days=5,
    pry_max_hold=10,
    trail_unlock_gain=9.0,
    trail_dd_pct=0.25,
    enable_rotten_exit=False,
    enable_climax_exit=False,
    enable_sector_collapse=False,
    enable_reg_exit=False,
    max_hold_days=90,
)

DUAL_CFG_KW = dict(
    score_min=0.0,
    exit_mode="DUAL_YOUZI_EX5",
    min_hold_days=5,
    pry_max_hold=10,
    trail_unlock_gain=0.35,
    trail_dd_pct=0.16,
    enable_rotten_exit=True,
    enable_climax_exit=True,
    enable_sector_collapse=True,
    enable_reg_exit=True,
    max_hold_days=90,
)


def _annual_table(tr30: pd.DataFrame, nav30: pd.DataFrame, tr80: pd.DataFrame, nav80: pd.DataFrame) -> pd.DataFrame:
    windows = [
        ("2022", "2022-01-01", "2022-12-31"),
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", "2026-12-31"),
        ("Near_5Y", "2022-01-04", "2026-11-27"),
        ("IS_16_23", "2016-01-04", "2023-12-29"),
        ("OOS_24_26", "2024-01-02", "2026-11-27"),
        ("Full_10Y", "2016-01-04", "2026-11-27"),
    ]
    rows = []
    for p, a, b in windows:
        s30 = summarize_window(nav30, tr30, a, b)
        s80 = summarize_window(nav80, tr80, a, b)
        rows.append({
            "period": p,
            "n_trades": s30.get("n_trades", 0),
            "wr_pct": s30.get("wr_pct"),
            "pl_ratio": s30.get("pl_ratio"),
            "mean_trade_pct": s30.get("mean_trade_pct"),
            "ret_30bps_pct": s30.get("ret_pct"),
            "cagr_30bps_pct": s30.get("cagr_pct"),
            "csi300_pct": s30.get("csi300_pct"),
            "excess_30bps_pct": s30.get("excess_pct"),
            "ex_top2_30bps_pct": s30.get("ex_top2_pct"),
            "mdd_30bps_pct": s30.get("mdd_pct"),
            "calmar_30bps": s30.get("calmar"),
            "sharpe_30bps": s30.get("sharpe"),
            "exposure_pct": s30.get("exposure_pct"),
            "ret_80bps_pct": s80.get("ret_pct"),
            "excess_80bps_pct": s80.get("excess_pct"),
        })
    return pd.DataFrame(rows)


def stage_seal_sim(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    env = build_sim_env(cache_dir)
    shape = env["ac"].shape

    sc_p, m_p = load_sparse_track(tr_dir, "P_B14_EX00", shape)
    tr_p30, nav_p30 = simulate_single_slot(cache_dir, sc_p, m_p, SimConfig(config_id="V6_PRY_SNIPER_10X", one_way_bps=30.0, **PRIMARY_CFG_KW), start_date="2016-01-04", env=env)
    tr_p80, nav_p80 = simulate_single_slot(cache_dir, sc_p, m_p, SimConfig(config_id="V6_PRY_SNIPER_10X_80BPS", one_way_bps=80.0, **PRIMARY_CFG_KW), start_date="2016-01-04", env=env)
    del sc_p, m_p

    ann_p = _annual_table(tr_p30, nav_p30, tr_p80, nav_p80)
    ann_p.to_csv(OUT_ROOT / "v6_single_slot_annual_5y.csv", index=False)
    tr_p30.to_csv(OUT_ROOT / "v6_single_slot_trades_full.csv", index=False)
    tr_p5 = tr_p30[tr_p30["entry_date"] >= "2022-01-04"].copy()
    tr_p5.to_csv(OUT_ROOT / "v6_single_slot_trades_5y.csv", index=False)
    del tr_p30, nav_p30, tr_p80, nav_p80, tr_p5

    sc_d, m_d = load_sparse_track(tr_dir, "H_P_B14_EX00", shape)
    tr_d30, nav_d30 = simulate_single_slot(cache_dir, sc_d, m_d, SimConfig(config_id="V6_DUAL_FRACTAL", one_way_bps=30.0, **DUAL_CFG_KW), start_date="2016-01-04", env=env)
    tr_d80, nav_d80 = simulate_single_slot(cache_dir, sc_d, m_d, SimConfig(config_id="V6_DUAL_FRACTAL_80BPS", one_way_bps=80.0, **DUAL_CFG_KW), start_date="2016-01-04", env=env)
    del sc_d, m_d, env
    gc.collect()

    ann_d = _annual_table(tr_d30, nav_d30, tr_d80, nav_d80)
    ann_d.to_csv(OUT_ROOT / "v6_dual_fractal_annual_5y.csv", index=False)
    tr_d30.to_csv(OUT_ROOT / "v6_dual_fractal_trades_full.csv", index=False)
    tr_d5 = tr_d30[tr_d30["entry_date"] >= "2022-01-04"].copy()
    tr_d5.to_csv(OUT_ROOT / "v6_dual_fractal_trades_5y.csv", index=False)

    print("[Primary Annual]")
    print(ann_p.to_string(index=False))
    print("[Dual Annual]")
    print(ann_d.to_string(index=False))
    rss = check_rss("stage_seal_sim")
    print(f"[stage_seal_sim] RSS={rss} MB ({time.time()-t0:.1f}s)")


def stage_seal_kline_gap(cache_dir: Path) -> None:
    t0 = time.time()
    tr_p30 = pd.read_csv(OUT_ROOT / "v6_single_slot_trades_full.csv")
    tr_p5 = pd.read_csv(OUT_ROOT / "v6_single_slot_trades_5y.csv")
    tr_d30 = pd.read_csv(OUT_ROOT / "v6_dual_fractal_trades_full.csv")
    tr_d5 = pd.read_csv(OUT_ROOT / "v6_dual_fractal_trades_5y.csv")

    kl_p = verify_kline_trades(tr_p30, 30.0)
    kl_d = verify_kline_trades(tr_d30, 30.0)
    assert kl_p["pass"] and kl_d["pass"], f"K-line audit failed: {kl_p}, {kl_d}"

    enr_p, gap_p = compute_gap_benchmark(tr_p5, 30.0, cache_dir=cache_dir)
    enr_p.to_csv(OUT_ROOT / "v6_gap_benchmark_5y.csv", index=False)
    enr_d, gap_d = compute_gap_benchmark(tr_d5, 30.0, cache_dir=cache_dir)
    enr_d.to_csv(OUT_ROOT / "v6_dual_gap_benchmark_5y.csv", index=False)

    seal_meta = {
        "primary_kline_audit": kl_p,
        "dual_kline_audit": kl_d,
        "primary_gap_5y": gap_p,
        "dual_gap_5y": gap_d,
    }
    (OUT_ROOT / "_seal_audit_meta.json").write_text(json.dumps(seal_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[K-line & Gap]", json.dumps(seal_meta, ensure_ascii=False))
    rss = check_rss("stage_seal_kline_gap")
    print(f"[stage_seal_kline_gap] RSS={rss} MB ({time.time()-t0:.1f}s)")


def stage_plateau_build(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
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
    r1 = ac / lag_mat(ac, 1) - 1.0
    r10 = ac / lag_mat(ac, 10) - 1.0
    r15 = ac / lag_mat(ac, 15) - 1.0
    up_d = (r1 > 0).astype(np.float32)
    del r1
    ma20 = roll_mean(ac, 20, 15)
    bias20 = ac / np.maximum(ma20, 1e-6) - 1.0
    del ac, ma20
    wave_tight10 = (roll_mean(clv_d, 10, 5) + roll_mean(up_d, 10, 5) - roll_mean(uwick_d, 10, 5)) * np.clip(r10 + 0.25, 0.05, 0.70)
    del up_d, uwick_d
    turn = np.load(cache_dir / "turn.npy", allow_pickle=False)
    m_trn15 = roll_mean(turn, 15, 7)
    del turn
    turn_forged15 = np.exp(-((m_trn15 - 6.0) ** 2) / (2.0 * 4.5 ** 2)) * np.clip(r15 + 0.10, 0.0, 0.80)
    del m_trn15, r15

    amt_yi = (np.load(cache_dir / "amount_yuan.npy", allow_pickle=False) * np.float32(1e-8)).astype(np.float32)
    amt20_yi = np.load(cache_dir / "amt20_yi.npy", allow_pickle=False)
    amt_r = amt_yi / np.maximum(amt20_yi, 1e-4)
    amt_surge = np.clip(amt_r, 1.0, 4.0)
    del amt_yi, amt20_yi, ht
    xq_surge, lh10 = load_crowd(cache_dir, T, N)
    sw2_id = np.load(cache_dir / "sw2_id.npy", allow_pickle=False)
    sw3_id = np.load(cache_dir / "sw3_id.npy", allow_pickle=False)
    sw2_r1 = np.load(cache_dir / "sw2_ew_r1.npy", allow_pickle=False)
    sw3_r1 = np.load(cache_dir / "sw3_ew_r1.npy", allow_pickle=False)
    sw2_ex10 = r10 - map_sw_to_stocks(sw_ret_mat(sw2_r1, 10), sw2_id)
    sw3_ex10 = r10 - map_sw_to_stocks(sw_ret_mat(sw3_r1, 10), sw3_id)
    del sw2_id, sw3_id, sw2_r1, sw3_r1, r10

    sweet_bias20 = np.exp(-((bias20 + 0.16) ** 2) / (2.0 * 0.06 ** 2))
    sc_eval = (
        0.35 * np.clip(sw2_ex10 * 5.0 + 0.5, 0.0, 1.5)
        + 0.20 * np.clip(sw3_ex10 * 5.0 + 0.5, 0.0, 1.5)
        + 0.25 * np.clip(turn_forged15 * 4.0, 0.0, 1.5)
        + 0.20 * np.clip(wave_tight10 * 2.0, 0.0, 1.5)
        + 0.25 * sweet_bias20
        + 0.10 * np.log1p(amt_surge - 1.0)
        - 0.15 * np.clip(np.log1p(xq_surge) - 1.0, 0.0, 1.0)
    ).astype(np.float32)

    pts = [
        ("BASE_B14_EX00_H10", -0.14, 0.00, 1.30, 0.55, 5, 10),
        ("H_MINUS_20PCT_8D",  -0.14, 0.00, 1.30, 0.55, 5, 8),
        ("H_MINUS_10PCT_9D",  -0.14, 0.00, 1.30, 0.55, 5, 9),
        ("H_PLUS_10PCT_11D",  -0.14, 0.00, 1.30, 0.55, 5, 11),
        ("H_PLUS_20PCT_12D",  -0.14, 0.00, 1.30, 0.55, 5, 12),
        ("MINHOLD_4D",        -0.14, 0.00, 1.30, 0.55, 4, 10),
        ("MINHOLD_6D",        -0.14, 0.00, 1.30, 0.55, 6, 10),
        ("BIAS_LOOSE_12",     -0.12, 0.00, 1.30, 0.55, 5, 10),
        ("BIAS_LOOSE_13",     -0.13, 0.00, 1.30, 0.55, 5, 10),
        ("BIAS_TIGHT_15",     -0.15, 0.00, 1.30, 0.55, 5, 10),
        ("BIAS_TIGHT_16",     -0.16, 0.00, 1.30, 0.55, 5, 10),
        ("EX10_LOOSE_M02",    -0.14, -0.02, 1.30, 0.55, 5, 10),
        ("EX10_TIGHT_P02",    -0.14, 0.02, 1.30, 0.55, 5, 10),
        ("AMT_LOOSE_115",     -0.14, 0.00, 1.15, 0.55, 5, 10),
        ("AMT_TIGHT_145",     -0.14, 0.00, 1.45, 0.55, 5, 10),
        ("CLV_LOOSE_45",      -0.14, 0.00, 1.30, 0.45, 5, 10),
        ("CLV_TIGHT_65",      -0.14, 0.00, 1.30, 0.65, 5, 10),
    ]
    tmp_p = tr_dir / "_plateau_tmp"
    tmp_p.mkdir(parents=True, exist_ok=True)
    common = elig & is_yang & (lh10 < 0.20) & (xq_surge < 4.0) & (bias20 >= -0.32)
    for pid, b20, ex0, amtr, clvc, mh, ph in pts:
        m = common & (bias20 <= b20) & (sw2_ex10 > ex0) & (amt_r >= amtr) & (clv_d >= clvc)
        save_sparse_track(tmp_p, pid, sc_eval, m)
    (tmp_p / "_pts.json").write_text(json.dumps(pts), encoding="utf-8")
    rss = check_rss("stage_plateau_build")
    print(f"[stage_plateau_build] RSS={rss} MB ({time.time()-t0:.1f}s)")


def stage_plateau_eval(cache_dir: Path, tr_dir: Path) -> None:
    t0 = time.time()
    tmp_p = tr_dir / "_plateau_tmp"
    pts = json.loads((tmp_p / "_pts.json").read_text(encoding="utf-8"))
    env = build_sim_env(cache_dir)
    T, N = env["ac"].shape
    rows = []
    for pid, b20, ex0, amtr, clvc, mh, ph in pts:
        sc_m, m_m = load_sparse_track(tmp_p, pid, (T, N))
        kw = dict(PRIMARY_CFG_KW)
        kw["min_hold_days"] = mh
        kw["pry_max_hold"] = ph
        tr, nav = simulate_single_slot(cache_dir, sc_m, m_m, SimConfig(config_id=pid, one_way_bps=30.0, **kw), start_date="2016-01-04", env=env)
        is_s = summarize_window(nav, tr, "2016-01-04", "2023-12-29")
        y5_s = summarize_window(nav, tr, "2022-01-04", "2026-11-27")
        f10_s = summarize_window(nav, tr, "2016-01-04", "2026-11-27")
        rows.append({
            "point_id": pid,
            "is_n": is_s.get("n_trades", 0), "is_wr": is_s.get("wr_pct"), "is_ret": is_s.get("ret_pct"), "is_ex": is_s.get("excess_pct"),
            "y5_n": y5_s.get("n_trades", 0), "y5_wr": y5_s.get("wr_pct"), "y5_ret": y5_s.get("ret_pct"), "y5_ex": y5_s.get("excess_pct"), "y5_mdd": y5_s.get("mdd_pct"),
            "f10_n": f10_s.get("n_trades", 0), "f10_wr": f10_s.get("wr_pct"), "f10_ret": f10_s.get("ret_pct"), "f10_ex": f10_s.get("excess_pct"),
            "pass_pos_ex": bool((f10_s.get("excess_pct") or -999) > 0 and (y5_s.get("excess_pct") or -999) > 0),
        })
        del sc_m, m_m

    pdf = pd.DataFrame(rows)
    pdf.to_csv(OUT_ROOT / "v6_plateau_grid.csv", index=False)
    print("\n=== 17-POINT PLATEAU GRID ===")
    print(pdf.to_string(index=False))
    rss = check_rss("stage_plateau_eval")
    print(f"[stage_plateau_eval] RSS={rss} MB ({time.time()-t0:.1f}s)")


def _build_tracks_for_cache(cache_dir: Path, tr_dir: Path, which: str) -> None:
    tr_dir.mkdir(parents=True, exist_ok=True)
    ht = np.load(cache_dir / "has_trade.npy", allow_pickle=False)
    elig = np.load(cache_dir / "eligible_sig.npy", allow_pickle=False)
    ac = load_clean(cache_dir / "adj_close.npy", ht, fill_nan=True)
    ah = load_clean(cache_dir / "adj_high.npy", ht, fill_nan=False, ac_fallback=ac)
    al = load_clean(cache_dir / "adj_low.npy", ht, fill_nan=False, ac_fallback=ac)
    T, N = ac.shape

    if which == "pry":
        ao = load_clean(cache_dir / "adj_open.npy", ht, fill_nan=False, ac_fallback=ac)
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
        amt13 = amt_yi >= (1.3 * amt20_yi)
        del amt_yi, amt20_yi, ht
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
        m_t2 = elig & (bias20 <= -0.14) & (bias20 >= -0.32) & is_yang & (clv_d >= 0.55) & amt13 & (lh10 < 0.20) & (xq_surge < 4.0) & (sw2_ex10 > -0.05)
        m_ex00 = m_t2 & (sw2_ex10 > 0.00)
        save_sparse_track(tr_dir, "T2_PRY_STRICT", sc_pry, m_t2)
        save_sparse_track(tr_dir, "P_B14_EX00", sc_pry, m_ex00)
        check_rss("trunc_build_pry")
    elif which == "cap":
        from v6_phase3_lab import stage_build_cap
        stage_build_cap(cache_dir, tr_dir)
        sc_p, m_p = load_sparse_track(tr_dir, "P_B14_EX00", (T, N))
        sc_t5, m_t5 = load_sparse_track(tr_dir, "T5_CAP_SW1_SW2_DRAGON", (T, N))
        save_sparse_track(tr_dir, "H_P_B14_EX00", np.where(m_p, sc_p + 2.0, sc_t5).astype(np.float32), m_p | m_t5)
        check_rss("trunc_build_cap")


def stage_trunc_snap() -> None:
    full_c = OUT_ROOT / "_cache_v6"
    full_t = OUT_ROOT / "_cache_v6_tracks"
    cut_t = OUT_ROOT / "_cache_v6_tracks_cutoff_20241231"
    cut_t.mkdir(parents=True, exist_ok=True)
    env_full = build_sim_env(full_c)
    for label, tn, kw in [
        ("V6_PRY_SNIPER_10X", "P_B14_EX00", PRIMARY_CFG_KW),
        ("V6_DUAL_FRACTAL", "H_P_B14_EX00", DUAL_CFG_KW),
    ]:
        sc_f, m_f = load_sparse_track(full_t, tn, env_full["ac"].shape)
        tr_f, nav_f = simulate_single_slot(full_c, sc_f, m_f, SimConfig(config_id=f"{label}_FULL", one_way_bps=30.0, **kw), start_date="2016-01-04", env=env_full)
        del sc_f, m_f
        nav_f[nav_f["date"] <= "2024-12-31"].reset_index(drop=True).to_parquet(cut_t / f"_full_nav_{label}.parquet", index=False)
        tr_f[tr_f["entry_date"] <= "2024-12-31"].reset_index(drop=True).to_parquet(cut_t / f"_full_tr_{label}.parquet", index=False)
    rss = check_rss("stage_trunc_snap")
    print(f"[stage_trunc_snap] RSS={rss} MB")


def stage_trunc_verify() -> None:
    t0 = time.time()
    cut_c = OUT_ROOT / "_cache_v6_cutoff_20241231"
    cut_t = OUT_ROOT / "_cache_v6_tracks_cutoff_20241231"
    env_cut = build_sim_env(cut_c)

    results = {}
    for label, tn, kw in [
        ("V6_PRY_SNIPER_10X", "P_B14_EX00", PRIMARY_CFG_KW),
        ("V6_DUAL_FRACTAL", "H_P_B14_EX00", DUAL_CFG_KW),
    ]:
        nav_f_cut = pd.read_parquet(cut_t / f"_full_nav_{label}.parquet")
        tr_f_ent = pd.read_parquet(cut_t / f"_full_tr_{label}.parquet")
        tr_f_closed = tr_f_ent[(tr_f_ent["exit_date"] <= "2024-12-31") & (tr_f_ent["reason"] != "EOD_OPEN")].reset_index(drop=True)

        sc_c, m_c = load_sparse_track(cut_t, tn, env_cut["ac"].shape)
        tr_c, nav_c = simulate_single_slot(cut_c, sc_c, m_c, SimConfig(config_id=f"{label}_CUT", one_way_bps=30.0, **kw), start_date="2016-01-04", env=env_cut)
        del sc_c, m_c

        assert len(nav_f_cut) == len(nav_c) and (nav_f_cut["date"].to_numpy() == nav_c["date"].to_numpy()).all(), "Date alignment mismatch"
        max_abs_diff = float(np.max(np.abs(nav_f_cut["nav"].to_numpy() - nav_c["nav"].to_numpy())))
        tr_c_closed = tr_c[(tr_c["reason"] != "EOD_OPEN")].reset_index(drop=True)

        mismatches = 0
        if len(tr_f_ent) != len(tr_c):
            mismatches += abs(len(tr_f_ent) - len(tr_c)) + 1
        for i in range(min(len(tr_f_ent), len(tr_c))):
            r1, r2 = tr_f_ent.iloc[i], tr_c.iloc[i]
            if (r1["signal_date"] != r2["signal_date"]) or (r1["entry_date"] != r2["entry_date"]) or (r1["ticker"] != r2["ticker"]):
                mismatches += 1
        if len(tr_f_closed) != len(tr_c_closed):
            mismatches += abs(len(tr_f_closed) - len(tr_c_closed)) + 1
        for i in range(min(len(tr_f_closed), len(tr_c_closed))):
            rc1, rc2 = tr_f_closed.iloc[i], tr_c_closed.iloc[i]
            if (rc1["exit_date"] != rc2["exit_date"]) or abs(float(rc1["ret"]) - float(rc2["ret"])) > 1e-12:
                mismatches += 1

        results[label] = {
            "cutoff_date": "2024-12-31",
            "n_nav_days": int(len(nav_c)),
            "n_entries_up_to_cutoff": int(len(tr_c)),
            "n_closed_up_to_cutoff": int(len(tr_c_closed)),
            "max_abs_diff": max_abs_diff,
            "trade_mismatches": int(mismatches),
            "pass": bool(max_abs_diff == 0.0 and mismatches == 0),
        }
        assert results[label]["pass"], f"TRUNCATION AUDIT FAILED for {label}: {results[label]}"

    (OUT_ROOT / "v6_trunc_20241231_proof.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[2024-12-31 Truncation Proof]", json.dumps(results, ensure_ascii=False, indent=2))
    rss = check_rss("stage_trunc_verify")
    print(f"[stage_trunc_verify] RSS={rss} MB ({time.time()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "seal_sim", "seal_kline_gap", "plateau_build", "plateau_eval", "trunc_cache", "trunc_pry", "trunc_cap", "trunc_snap", "trunc_verify"])
    args = ap.parse_args()
    cache_dir = OUT_ROOT / "_cache_v6"
    tr_dir = OUT_ROOT / "_cache_v6_tracks"
    cut_c = OUT_ROOT / "_cache_v6_cutoff_20241231"
    cut_t = OUT_ROOT / "_cache_v6_tracks_cutoff_20241231"

    if args.stage == "all":
        for st in ("seal_sim", "seal_kline_gap", "plateau_build", "plateau_eval", "trunc_cache", "trunc_pry", "trunc_cap", "trunc_snap", "trunc_verify"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "seal_sim":
        stage_seal_sim(cache_dir, tr_dir)
    elif args.stage == "seal_kline_gap":
        stage_seal_kline_gap(cache_dir)
    elif args.stage == "plateau_build":
        stage_plateau_build(cache_dir, tr_dir)
    elif args.stage == "plateau_eval":
        stage_plateau_eval(cache_dir, tr_dir)
    elif args.stage == "trunc_cache":
        subprocess.run([sys.executable, str(OUT_ROOT / "v6_phase1_cache.py"), "--cutoff-date", "2024-12-31", "--out-dir", str(cut_c)], check=True)
    elif args.stage == "trunc_pry":
        _build_tracks_for_cache(cut_c, cut_t, "pry")
    elif args.stage == "trunc_cap":
        _build_tracks_for_cache(cut_c, cut_t, "cap")
    elif args.stage == "trunc_snap":
        stage_trunc_snap()
    elif args.stage == "trunc_verify":
        stage_trunc_verify()


if __name__ == "__main__":
    main()
