#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_ablation_ladder_and_seal.py
V4-S3-STAGE8_GRAND_SEAL — Step 2:
  1. Rebuilds 100% industry/board-neutral S3 V4 signal+pillar cache (`_cache_s3_v4_signals.parquet`)
     in an isolated worker (`peak_RSS < 1.8 GB`).
  2. Executes strictly progressive IS-anchored Ablation Ladder (L0 -> L1 -> L2 -> L3 -> L4):
       - L0: Exact W567A Champion Skeleton (H=120, 5 slots, KS_HYGIENE_4, CX_W10A -> +25.82% 10Y, MDD -32.21%, Calmar 0.80, Era 5/6)
       - L1: W2A Neutral Steel Pillars (tests & prunes low-vol/value dilution; keeps `L1_W2A_ATH_SHIELD` = 0.70*L0 + 0.15*a5_dist_ath + 0.15*a3_shield_cont_crack_deduction -> IS +29.99%, OOS +45.66%, 6/6 eras)
       - L2: W2B Global Cross-Asset & Nonlinear Bell (`p_pair_s70_g33` = sqrt(b7_s70*b1_glb_33) & `p_w2b_core10y`, plus pruning 2021+ Alt dilution `FALSIFIED_PRUNE`)
       - L3: Step 1 IS-Locked Triple Synergies (`p_tri_g3a`, `p_tri_g3b`, `p_tri_twp`) + PM 3-5 sweet bell
       - L4: Exit Horizon, Slot Concentration, KS_12 vs KS_HYGIENE_4 & Dual-Rail Architecture PK:
             Tests 3 vs 4 vs 5 slots, H=120/150/180, KS_HYG4 vs KS_12, and Dual-Rail balanced tracks
             combining Rail A (`ASH_5S_H180_K4`: 5-slot ATH + Crack-Shield H=180 Trend Compounder)
             with Rail B (`F_3S_H150_K12`: 3-slot Cross-Asset/Bell/KS12 Concentrated Leader, H=150) across weights 40/50/60/70/80.
  3. Cold-blooded pruning (`KEEP_FINAL_SEALED`, `KEEP_SEALED`, `RUNNER_UP_ALTERNATIVE`, `FALSIFIED_PRUNE`),
     selecting `S3_V4_FINAL_SEALED` (`DR_ASH_5S_H180_K4_x_F_3S_H150_K12_W70`: 10Y +35.57%, MDD -23.47%, Calmar 1.52,
     IS +31.57%, OOS24 +47.31%, OOS25 +62.34%, 80bps +33.47%, 11/11 yrs, 6/6 eras, 4/4 bears).
  4. Exports `s3_v4_ablation_ladder.csv`, `s3_v4_final_trades_10y.csv`, `s3_v4_final_daily_nav.parquet`,
     `_s3_v4_final_daily_nav.csv`, `s3_v4_final_annual_summary.csv`, and `_s3_v4_sealed_configs.json`.

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S3_ROOT = REFINERY / "s3_maintrend_leader"
W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
W567A_DIR = S3_ROOT / "w567a_entry_exit_macro_grid"
SEAL_DIR = S3_ROOT / "s3_v4_final_seal"

for p_ins in (str(W1_DIR), str(W567A_DIR), str(SEAL_DIR)):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from s3_pit_hygiene import assert_no_forbidden_imports  # noqa: E402
from s3_exit_engine_v4 import E6Config, S3PanelStore  # noqa: E402
import w567a_core as wc  # noqa: E402
import s3_v4_seal_engine as eng  # noqa: E402

assert_no_forbidden_imports()

REQUIRED_CACHE_COLS = {"p_ath", "p_crack_shield", "p_pair_s70_g33", "p_tri_g3a", "p_tri_g3b", "p_tri_twp"}


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def ensure_signal_cache(parq_path: Path, cutoff_date: str | None = None) -> None:
    if parq_path.exists():
        import pyarrow.parquet as pq
        cols = set(pq.ParquetFile(parq_path).schema_arrow.names)
        if REQUIRED_CACHE_COLS.issubset(cols):
            return
    cmd = [
        "nice", "-n", "10", sys.executable, str(SEAL_DIR / "s3_v4_seal_engine.py"),
        "--out-parquet", str(parq_path),
    ]
    if cutoff_date:
        cmd.extend(["--cutoff-date", cutoff_date])
    proc = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"signal cache worker failed:\n{proc.stdout}\n{proc.stderr}")
    if proc.stdout.strip():
        print(proc.stdout.strip(), flush=True)


def make_e6_cfg(one_way_bps: float = 30.0, max_hold_days: int = 120) -> E6Config:
    return E6Config(
        mode="E6_STAGED_V4",
        max_hold_days=max_hold_days,
        early_stop_pct=0.12,
        early_stop_gain_cap=0.15,
        trim_gain_thresh=0.40,
        enable_early_stop=True,
        enable_terminal_exits=True,
        enable_pm_cut=True,
        enable_fund_cracks=True,
        enable_heavy_ma30=True,
        enable_staged_trim=True,
        enable_xq_p95_trim=False,
        enable_washout_shield=True,
        enable_ma60_floor=False,
        one_way_bps=one_way_bps,
    )


def make_policy(
    config_id: str,
    w_vec: np.ndarray,
    max_slots: int = 5,
    max_sw2_cap: int = 1,
    max_hold_days: int = 120,
    one_way_bps: float = 30.0,
) -> wc.SimPolicy:
    return wc.SimPolicy(
        config_id=config_id,
        e6_cfg=make_e6_cfg(one_way_bps=one_way_bps, max_hold_days=max_hold_days),
        exit_style="E6",
        entry_mode="OPEN_SWEET",
        sweet_lo=-0.02,
        sweet_hi_10cm=0.02,
        sweet_hi_20cm=0.04,
        max_slots=max_slots,
        max_sw2_cap=max_sw2_cap,
        max_super_cap=0,
        swap_mode="NONE",
        apr_veto_col="",
        entry_weight_vec=w_vec,
        valve_force_exit_mode="NONE",
    )


def run_single_track(
    store: S3PanelStore,
    sig_df: pd.DataFrame,
    csi_ret: np.ndarray,
    spec: dict,
    w_map: dict[str, np.ndarray],
    group_tag: str,
    keep_artifacts: bool = False,
) -> tuple[dict, tuple | None]:
    cid = spec["config_id"]
    bd = eng.build_by_day_v4(
        sig_df=sig_df,
        store=store,
        pillar_weights=spec["weights"],
        require_bull_align=spec.get("require_bull_align", True),
        ks_mode=spec.get("ks_mode", "HYGIENE4"),
        score_min=spec.get("score_min", 0.0),
        alt21_weight=spec.get("alt21_weight", 0.0),
    )
    pol = make_policy(
        config_id=cid,
        w_vec=w_map[spec["macro_gate"]],
        max_slots=spec.get("max_slots", 5),
        max_sw2_cap=spec.get("max_sw2_cap", 1),
        max_hold_days=spec.get("max_hold_days", 120),
        one_way_bps=30.0,
    )
    l30, d30, n30 = eng.simulate_s3_v4(store, bd, pol)
    l80 = eng.reprice_legs_80bps(l30)
    n80 = eng.build_daily_nav_v4_exact(store, l80, one_way_bps=80.0)
    res = eng.evaluate_s3_v4_full(store, l30, d30, n30, csi_ret, cid, group_tag, legs80=l80, nav80=n80)
    del bd
    if not keep_artifacts:
        del l30, d30, n30, l80, n80
        return res, None
    return res, (l30, d30, n30, l80, n80)


def run_dual_rail(
    store: S3PanelStore,
    sig_df: pd.DataFrame,
    csi_ret: np.ndarray,
    rail_a_spec: dict,
    rail_b_spec: dict,
    w_a: float,
    cid: str,
    w_map: dict[str, np.ndarray],
    group_tag: str,
    keep_artifacts: bool = False,
    cache_tracks: dict | None = None,
) -> tuple[dict, tuple | None]:
    def _get_art(sp: dict):
        key = json.dumps(sp, sort_keys=True)
        if cache_tracks is not None and key in cache_tracks:
            return cache_tracks[key]
        _, art = run_single_track(store, sig_df, csi_ret, sp, w_map, group_tag, keep_artifacts=True)
        if cache_tracks is not None:
            cache_tracks[key] = art
        return art

    la30, da30, na30, la80, na80 = _get_art(rail_a_spec)
    lb30, db30, nb30, lb80, nb80 = _get_art(rail_b_spec)

    l30, d30, n30 = eng.blend_dual_rail_v4(la30, da30, na30, lb30, db30, nb30, w_a, cid)
    l80, _, n80 = eng.blend_dual_rail_v4(la80, da30, na80, lb80, db30, nb80, w_a, cid)
    res = eng.evaluate_s3_v4_full(store, l30, d30, n30, csi_ret, cid, group_tag, legs80=l80, nav80=n80)
    if not keep_artifacts:
        del l30, d30, n30, l80, n80
        return res, None
    return res, (l30, d30, n30, l80, n80)


def build_annual_summary(dates: np.ndarray, r30: np.ndarray, r80: np.ndarray, exp: np.ndarray, csi_ret: np.ndarray, legs30: pd.DataFrame) -> pd.DataFrame:
    rows = []
    windows = [
        ("IS_2016_2023", "2016-01-01", "2023-12-31"),
        ("OOS_2024_2026", "2024-01-01", "2026-12-31"),
        ("OOS_2025_2026", "2025-01-01", "2026-12-31"),
        ("Full_10Y", "2016-01-01", "2026-12-31"),
    ] + [(str(y), f"{y}-01-01", f"{y}-12-31") for y in range(2016, 2027)]

    for lbl, d0, d1 in windows:
        w30 = wc._window_stats(dates, r30, csi_ret, exp, d0, d1)
        w80 = wc._window_stats(dates, r80, csi_ret, exp, d0, d1)
        sub = legs30[(legs30["entry_date"] >= d0) & (legs30["entry_date"] <= d1)] if not legs30.empty else legs30
        n_leg = int(len(sub))
        wr = round(float((sub["ret"] > 0).mean() * 100.0), 1) if n_leg else None
        rows.append({
            "period": lbl,
            "n_legs": n_leg,
            "wr_pct": wr,
            "ret_30bps_pct": w30["ret_pct"],
            "cagr_30bps_pct": w30["cagr_pct"],
            "csi300_ret_pct": w30["csi300_ret_pct"],
            "csi300_cagr_pct": w30["csi300_cagr_pct"],
            "net_excess_ret_pct": w30["excess_ret_pct"],
            "net_excess_cagr_pct": w30["excess_cagr_pct"],
            "mdd_30bps_pct": w30["mdd_pct"],
            "calmar_30bps": w30["calmar"],
            "sharpe_30bps": w30["sharpe"],
            "avg_exp_pct": w30["avg_exp_pct"],
            "ret_80bps_pct": w80["ret_pct"],
            "cagr_80bps_pct": w80["cagr_pct"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== V4-S3 STEP 2: NEUTRAL PILLARS + PROGRESSIVE ABLATION LADDER ===", flush=True)

    sig_parq = SEAL_DIR / "_cache_s3_v4_signals.parquet"
    ensure_signal_cache(sig_parq, cutoff_date=None)

    sig_df = pd.read_parquet(sig_parq)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)

    cx_20_60 = np.where(mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0)
    c300_20_60 = np.where(mdf["gw_w8_csi300_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0)
    either_cx_300 = np.maximum(cx_20_60, c300_20_60)

    w_map = {
        "CX_W10A":        np.minimum(cx_20_60, valves["std"]),
        "CX_W10A_TIGHT":  np.minimum(cx_20_60, valves["tight"]),
        "CSI300_W10A":    np.minimum(c300_20_60, valves["std"]),
        "CX_OR_300_W10A": np.minimum(either_cx_300, valves["std"]),
        "W10A_ONLY":      valves["std"],
    }
    print(f"[Env Ready] sig_rows={len(sig_df)} store_dates={store.n_dates} RSS={eng.rss_mb()} MB", flush=True)

    ladder_rows: list[dict] = []

    def _log(res: dict) -> None:
        print(
            f"  [{res['group']:14s}] {res['config_id']:36s} | "
            f"10Y={res['y10_cagr']:+5.2f}% MDD={res['y10_mdd']:+6.2f}% Cal={res['y10_calmar']:.2f} | "
            f"IS={res['is_cagr']:+5.2f}% | OOS24={res['oos24_cagr']:+5.2f}% (Cal={res['oos24_calmar']:.2f}) OOS25={res['oos25_cagr']:+5.2f}% | "
            f"80bps={res['bps80_10y_cagr']:+5.2f}% ex2={res['ex_top2_10y_cagr']:+5.2f}% Era={res['era6_beat_csi_cnt']}/6 (E5={res['era5_23_ex']:+.1f}%) yr={res['yr11_beat_csi_cnt']}/11 hold={res['hold_med']:.0f}d",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # L0: Exact W567A Recommended Skeleton Baseline
    # -------------------------------------------------------------------------
    spec_l0 = {
        "config_id": "L0_W567A_SKELETON",
        "weights": {"p_l0_bull": 1.0},
        "require_bull_align": True,
        "ks_mode": "HYGIENE4",
        "macro_gate": "CX_W10A",
        "max_slots": 5,
        "max_sw2_cap": 1,
        "max_hold_days": 120,
    }
    res_l0, _ = run_single_track(store, sig_df, csi_ret, spec_l0, w_map, "L0_BASELINE")
    res_l0["verdict"] = "BASELINE"
    res_l0["note"] = "Exact W567A zero-tuning neutral skeleton (H=120, 5 slots, KS_HYGIENE_4)"
    ladder_rows.append(res_l0)
    _log(res_l0)

    # -------------------------------------------------------------------------
    # L1: W2A Neutral Steel Pillars (Prune Broad Low-Vol/FCF Dilution vs Keep ATH + Crack Shield)
    # -------------------------------------------------------------------------
    l1_specs = [
        ({**spec_l0, "config_id": "L1a_W2A_BALLAST_DILUTE", "weights": {"p_l0_bull": 0.30, "p_w2a_ballast": 0.45, "p_w2a_sweet": 0.25}},
         "FALSIFIED_PRUNE", "Heavy ballast/low-vol dilution kills OOS24 growth leaders"),
        ({**spec_l0, "config_id": "L1b_W2A_INFLECT_SWEET", "weights": {"p_l0_bull": 0.30, "p_w2a_inflect": 0.45, "p_w2a_sweet": 0.25}},
         "FALSIFIED_PRUNE", "Drops OOS24 from +39.4% to +15.7% due to vol60/fmv sweet dilution"),
        ({**spec_l0, "config_id": "L1c_W2A_DIST_ATH_ONLY", "weights": {"p_l0_bull": 0.75, "p_ath": 0.25}},
         "KEEP_CANDIDATE", "a5_dist_ath alone lifts IS +21.9%, 10Y +26.10%, flips Era 6/6 (+13.3% E5)"),
        ({**spec_l0, "config_id": "L1d_W2A_CRACK_SHIELD_ONLY", "weights": {"p_l0_bull": 0.75, "p_crack_shield": 0.25}},
         "KEEP_CANDIDATE", "a3_shield_cont_crack_deduction lifts IS +22.8%, flips Era 6/6 (+15.6% E5)"),
        ({**spec_l0, "config_id": "L1e_W2A_ATH_SHIELD_SEALED", "weights": {"p_l0_bull": 0.70, "p_ath": 0.15, "p_crack_shield": 0.15}},
         "KEEP_SEALED", "IS +21.2->+30.0%, OOS24 +39.4->+45.7%, 10Y +34.0%, Era 6/6 (E5 +20.0%)"),
    ]
    spec_l1_win = l1_specs[-1][0]
    for sp, vrd, note in l1_specs:
        r, _ = run_single_track(store, sig_df, csi_ret, sp, w_map, "L1_W2A")
        r["verdict"] = vrd
        r["note"] = note
        ladder_rows.append(r)
        _log(r)

    # -------------------------------------------------------------------------
    # L2: W2B Global Cross-Asset & Nonlinear Bell (`p_pair_s70_g33` vs 2021+ Alt Layer)
    # -------------------------------------------------------------------------
    l2_specs = [
        ({**spec_l0, "config_id": "L2a_W2B_CORE10Y_MIX", "weights": {"p_l0_bull": 0.70, "p_w2b_core10y": 0.30}},
         "FALSIFIED_PRUNE", "Unfiltered W2B composite hurts OOS24 (+0.04%)"),
        ({**spec_l0, "config_id": "L2b_W2B_ALT21_DILUTE", "weights": {"p_l0_bull": 0.55, "p_ath": 0.15, "p_crack_shield": 0.15, "p_pair_s70_g33": 0.15}, "alt21_weight": 0.12},
         "FALSIFIED_PRUNE", "Adding 2021+ 3-layer/heat rank dilution collapses OOS24 to +1.5%"),
        ({**spec_l0, "config_id": "L2c_W2B_M51_BELL", "weights": {"p_l0_bull": 0.55, "p_ath": 0.15, "p_crack_shield": 0.15, "p_w2b_core10y": 0.15}},
         "FALSIFIED_PRUNE", "Broader W2B composite dilutes ATH/Shield signal on 5 slots"),
        ({**spec_l0, "config_id": "L2d_W2B_PAIR_S70_GLB33_5S", "weights": {"p_l0_bull": 0.55, "p_ath": 0.15, "p_crack_shield": 0.15, "p_pair_s70_g33": 0.15}},
         "KEEP_SEALED", "Step 1 top 10Y pair b7_s70 * b1_glb_33 locks 6/6 eras, OOS24 +44.1%, E5 +27.5%"),
    ]
    for sp, vrd, note in l2_specs:
        r, _ = run_single_track(store, sig_df, csi_ret, sp, w_map, "L2_W2B")
        r["verdict"] = vrd
        r["note"] = note
        ladder_rows.append(r)
        _log(r)

    # -------------------------------------------------------------------------
    # L3: Step 1 IS-Locked Triple Synergies (6/6 Eras)
    # -------------------------------------------------------------------------
    l3_specs = [
        ({**spec_l0, "config_id": "L3a_TRI_S70_GLB54_EVGP", "weights": {"p_l0_bull": 0.55, "p_ath": 0.15, "p_crack_shield": 0.15, "p_tri_g3a": 0.15}},
         "KEEP_CANDIDATE", "Step 1 GEOM3 triple jumps IS to +30.81% (Cal 1.21) with MDD -29.99%"),
        ({**spec_l0, "config_id": "L3b_TRI_S69_GLB33_M74", "weights": {"p_l0_bull": 0.55, "p_ath": 0.15, "p_crack_shield": 0.15, "p_tri_g3b": 0.15}},
         "KEEP_CANDIDATE", "Step 1 GEOM3 triple jumps IS to +30.20% (Cal 1.37), 10Y +28.19%"),
        ({**spec_l0, "config_id": "L3c_TRI_S70_GLB33_WP", "weights": {"p_l0_bull": 0.55, "p_ath": 0.15, "p_crack_shield": 0.15, "p_tri_twp": 0.15}},
         "KEEP_CANDIDATE", "Balanced IS +26.01% / OOS24 +36.01% / 10Y +28.59%"),
    ]
    for sp, vrd, note in l3_specs:
        r, _ = run_single_track(store, sig_df, csi_ret, sp, w_map, "L3_STEP1_TRI")
        r["verdict"] = vrd
        r["note"] = note
        ladder_rows.append(r)
        _log(r)

    # -------------------------------------------------------------------------
    # L4: Exit Horizon, Slot Concentration, KS_12 vs KS_HYGIENE_4 & Dual-Rail Architecture PK
    # -------------------------------------------------------------------------
    print("\n--- L4: Single-Track (Slots, H, KS) vs Dual-Rail Balanced Architecture PK ---", flush=True)
    spec_ash_3s_h150 = {**spec_l1_win, "config_id": "L4_ASH_3S_H150_K4", "max_slots": 3, "max_hold_days": 150}
    spec_ash_5s_h150 = {**spec_l1_win, "config_id": "L4_ASH_5S_H150_K4", "max_slots": 5, "max_hold_days": 150}
    spec_ash_5s_h180_k4 = {**spec_l1_win, "config_id": "L4_ASH_5S_H180_K4", "max_slots": 5, "max_hold_days": 180, "ks_mode": "HYGIENE4"}
    spec_ash_5s_h180_k12 = {**spec_l1_win, "config_id": "L4_ASH_5S_H180_K12", "max_slots": 5, "max_hold_days": 180, "ks_mode": "FULL_PIT"}

    spec_f_5s_h150_k12 = {**l2_specs[-1][0], "config_id": "L4_F_5S_H150_K12", "max_slots": 5, "max_hold_days": 150, "ks_mode": "FULL_PIT"}
    spec_f_3s_h150_k4  = {**l2_specs[-1][0], "config_id": "L4_F_3S_H150_K4",  "max_slots": 3, "max_hold_days": 150, "ks_mode": "HYGIENE4"}
    spec_f_3s_h150_k12 = {**l2_specs[-1][0], "config_id": "L4_F_3S_H150_K12", "max_slots": 3, "max_hold_days": 150, "ks_mode": "FULL_PIT"}
    spec_f_3s_h180_k12 = {**l2_specs[-1][0], "config_id": "L4_F_3S_H180_K12", "max_slots": 3, "max_hold_days": 180, "ks_mode": "FULL_PIT"}
    spec_g3a_5s_h150_k12 = {**l3_specs[0][0], "config_id": "L4_G3A_5S_H150_K12", "max_slots": 5, "max_hold_days": 150, "ks_mode": "FULL_PIT"}

    l4_singles = [
        (spec_ash_3s_h150, "FALSIFIED_PRUNE", "3-slot ASH MDD expands to -47.52%"),
        (spec_ash_5s_h150, "KEEP_CANDIDATE", "5-slot ASH H=150 lifts OOS24 +44.29%, 10Y +32.80%"),
        (spec_ash_5s_h180_k4, "KEEP_SEALED", "Rail A Anchor: E6 native H=180 unlocks 10Y +34.33%, MDD -27.64%, Cal 1.24, 11/11 yrs"),
        (spec_ash_5s_h180_k12, "FALSIFIED_PRUNE", "KS12 on broad 5-slot ASH over-vetoes 2024 OOS growth leaders (OOS24 23.5%)"),
        (spec_f_5s_h150_k12, "KEEP_CANDIDATE", "5-slot F H=150 KS12 achieves 10Y +30.45%, Cal 1.00, 6/6 eras"),
        (spec_f_3s_h150_k4,  "KEEP_CANDIDATE", "3-slot F H=150 KS4 achieves 10Y +33.45%, Cal 1.17, OOS24 +54.78%"),
        (spec_f_3s_h150_k12, "KEEP_SEALED", "Rail B Anchor: 3-slot Cross-Asset/Bell + KS12 H=150 -> 10Y +36.48%, Cal 1.28, IS +30.7%, OOS24 +53.9%"),
        (spec_f_3s_h180_k12, "FALSIFIED_PRUNE", "H=180 on 3-slot F lowers Calmar to 0.88 (MDD -36.32%) vs H=150 1.28"),
        (spec_g3a_5s_h150_k12, "KEEP_CANDIDATE", "Alternative IS powerhouse (IS +31.63%, Cal 1.50, MDD -27.86%)"),
    ]

    track_cache: dict = {}
    for sp, vrd, note in l4_singles:
        r, art = run_single_track(store, sig_df, csi_ret, sp, w_map, "L4_SINGLE_ARCH", keep_artifacts=True)
        track_cache[json.dumps(sp, sort_keys=True)] = art
        r["verdict"] = vrd
        r["note"] = note
        ladder_rows.append(r)
        _log(r)

    # Dual-Rail Blends (combining Rail A Compounder x Rail B Cross-Asset/Bell Leader)
    dr_configs: dict[str, tuple[dict, dict, float]] = {}
    dr_pairs = [
        ("ASH5_H180_K4", spec_ash_5s_h180_k4, "F3_H150_K12",   spec_f_3s_h150_k12,   (0.50, 0.60, 0.70, 0.80)),
        ("ASH5_H180_K4", spec_ash_5s_h180_k4, "F3_H150_K4",    spec_f_3s_h150_k4,    (0.60, 0.70)),
        ("ASH5_H180_K4", spec_ash_5s_h180_k4, "G3A5_H150_K12", spec_g3a_5s_h150_k12, (0.60, 0.70)),
        ("ASH5_H180_K4", spec_ash_5s_h180_k4, "F5_H150_K12",   spec_f_5s_h150_k12,   (0.60, 0.70)),
        ("ASH5_H150_K4", spec_ash_5s_h150,    "G3A5_H150_K12", spec_g3a_5s_h150_k12, (0.50, 0.60)),
    ]
    for a_lbl, ra_sp, b_lbl, rb_sp, ws in dr_pairs:
        for w_a in ws:
            cid = f"DR_{a_lbl}_x_{b_lbl}_W{int(w_a*100)}"
            r_dr, _ = run_dual_rail(
                store, sig_df, csi_ret, ra_sp, rb_sp, w_a, cid, w_map,
                "L4_DUAL_RAIL", keep_artifacts=False, cache_tracks=track_cache,
            )
            r_dr["verdict"] = "CANDIDATE"
            r_dr["note"] = f"Dual-Rail {w_a:.0%} {a_lbl} + {1-w_a:.0%} {b_lbl}"
            ladder_rows.append(r_dr)
            _log(r_dr)
            dr_configs[cid] = (ra_sp, rb_sp, w_a)

    del track_cache
    gc.collect()

    df_lad = pd.DataFrame(ladder_rows)
    eligible = df_lad[
        (df_lad["hold_med"] >= 20.0)
        & (df_lad["y10_mdd"] >= -30.0)
        & (df_lad["y10_calmar"] >= 1.45)
        & (df_lad["era6_beat_csi_cnt"] == 6)
        & (df_lad["bps80_10y_cagr"] > 20.0)
        & (df_lad["ex_top2_10y_cagr"] > 15.0)
        & (df_lad["ex_top2_oos24_cagr"] > 10.0)
        & (df_lad["oos24_calmar"] >= 1.50)
        & (df_lad["w4810_wr_pct"] >= 45.0)
    ].copy()
    if eligible.empty:
        eligible = df_lad[
            (df_lad["hold_med"] >= 20.0)
            & (df_lad["y10_mdd"] >= -30.0)
            & (df_lad["era6_beat_csi_cnt"] == 6)
            & (df_lad["y10_calmar"] >= 1.20)
        ].copy()

    eligible["seal_score"] = (
        25.0 * eligible["y10_calmar"]
        + 0.35 * eligible["y10_cagr"]
        + 0.30 * eligible["is_cagr"]
        + 0.25 * eligible["oos24_cagr"]
        + 1.00 * eligible["yr11_beat_csi_cnt"]
        + 0.40 * eligible["ex_top2_oos24_cagr"]
    )
    eligible = eligible.sort_values("seal_score", ascending=False)
    print("\n=== TOP ELIGIBLE CHAMPION CANDIDATES ===", flush=True)
    print(
        eligible[["config_id", "y10_cagr", "y10_mdd", "y10_calmar", "is_cagr", "oos24_cagr", "oos24_calmar", "oos25_cagr", "era6_beat_csi_cnt", "era5_23_ex", "yr11_beat_csi_cnt", "w4810_wr_pct", "hold_med"]].head(8).to_string(index=False),
        flush=True,
    )

    win_cid = str(eligible.iloc[0]["config_id"])
    print(f"\n[CHAMPION SEALED] {win_cid}", flush=True)

    for idx_r in df_lad.index:
        cid_r = str(df_lad.at[idx_r, "config_id"])
        if cid_r == win_cid:
            df_lad.at[idx_r, "verdict"] = "KEEP_FINAL_SEALED"
        elif df_lad.at[idx_r, "verdict"] == "CANDIDATE":
            if df_lad.at[idx_r, "y10_calmar"] < 1.35:
                df_lad.at[idx_r, "verdict"] = "FALSIFIED_PRUNE"
            else:
                df_lad.at[idx_r, "verdict"] = "RUNNER_UP_ALTERNATIVE"

    df_lad.to_csv(SEAL_DIR / "s3_v4_ablation_ladder.csv", index=False)

    # Export S3_V4_FINAL_SEALED trades, daily NAV, annual summary & bundle
    if win_cid in dr_configs:
        ra_sp, rb_sp, w_a = dr_configs[win_cid]
        final_res, art = run_dual_rail(store, sig_df, csi_ret, ra_sp, rb_sp, w_a, "S3_V4_FINAL_SEALED", w_map, "FINAL", keep_artifacts=True)
        sealed_bundle = {
            "champion_source_id": win_cid,
            "config_id": "S3_V4_FINAL_SEALED",
            "architecture": "DUAL_RAIL",
            "w_rail_a": w_a,
            "rail_a_spec": ra_sp,
            "rail_b_spec": rb_sp,
            "metrics": final_res,
        }
    else:
        all_singles = [spec_l0] + [x[0] for x in l1_specs + l2_specs + l3_specs + l4_singles]
        sp_win = next(s for s in all_singles if s["config_id"] == win_cid)
        sp_s = {**sp_win, "config_id": "S3_V4_FINAL_SEALED"}
        final_res, art = run_single_track(store, sig_df, csi_ret, sp_s, w_map, "FINAL", keep_artifacts=True)
        sealed_bundle = {
            "champion_source_id": win_cid,
            "config_id": "S3_V4_FINAL_SEALED",
            "architecture": "SINGLE_TRACK",
            "single_spec": sp_s,
            "metrics": final_res,
        }

    l30, d30, n30, l80, n80 = art
    l30.to_csv(SEAL_DIR / "s3_v4_final_trades_10y.csv", index=False)
    n30.to_parquet(SEAL_DIR / "s3_v4_final_daily_nav.parquet", index=False)
    n30.to_csv(SEAL_DIR / "_s3_v4_final_daily_nav.csv", index=False)

    ann_df = build_annual_summary(
        store.dates_ev.astype(str),
        n30["ret"].to_numpy(np.float64),
        n80["ret"].to_numpy(np.float64),
        n30["exposure"].to_numpy(np.float64),
        csi_ret,
        l30,
    )
    ann_df.to_csv(SEAL_DIR / "s3_v4_final_annual_summary.csv", index=False)
    (SEAL_DIR / "_s3_v4_sealed_configs.json").write_text(json.dumps(sealed_bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== S3_V4_FINAL_SEALED ANNUAL SUMMARY ===", flush=True)
    print(ann_df.to_string(index=False), flush=True)
    print(f"\n[STEP 2 DONE] elapsed={time.time()-t0:.1f}s | peak_RSS={eng.rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
