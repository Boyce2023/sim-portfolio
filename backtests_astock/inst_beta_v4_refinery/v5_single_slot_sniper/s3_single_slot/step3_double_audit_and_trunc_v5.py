#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_double_audit_and_trunc_v5.py
InstBeta V5 Strategy 3 (Single-Slot 100% Full-Position Sniper · NO Tight Mechanical Stop):
  - Locks Champion V5_S3_SINGLE_SLOT_SNIPER (calibrated strictly IS <= 2023 + causal WF).
  - Phase `build`: Writes canonical 10Y/5Y trade ledgers, daily NAV, and 5Y annual table.
  - Phase `trunc_sig` + `trunc`: Physical 2024-12-31 truncation proof (`max_abs_diff == 0.0`, `trade_mismatches == 0`).
  - Phase `wf_plateau`: 18-point +-20% parameter plateau + strictly causal 2022->2026 Walk-Forward + KS/Valve ablation.
  - Phase `audit`: Runs s3_final_redteam_gatekeeper (9 gates) + v4_universal_double_audit (6 modules).

ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB in every subprocess.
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

import argparse
import gc
import io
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_s3_engine as v5  # noqa: E402
import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import S3PanelStore  # noqa: E402
from s3_pit_hygiene import assert_no_forbidden_imports, assert_rss_budget  # noqa: E402

assert_no_forbidden_imports()

V5_DIR = v5.V5_DIR
CHAMPION_ID = "V5_S3_SINGLE_SLOT_SNIPER"

CHAMPION_SPEC = {
    "config_id": CHAMPION_ID,
    "max_slots": 1,
    "alloc_frac": 1.0,
    "enable_early_stop": False,
    "core_weights": {
        "sf_a4_lowvol_fcf": 0.50,
        "sf_a4_sfcf33": 0.50,
        "r_amt20_tiebreak": 1e-6,
    },
    "ks_mode": "KS_12_FULL_PIT",
    "score_min": 0.9600,
    "macro_gate": "AB60_1_V06",
    "macro_desc": "(dmp_n_idx_ab60 >= 1) AND (W10A_std >= 0.6)",
    "entry_mode": "OPEN_SWEET",
    "sweet_lo": -0.02,
    "sweet_hi_10cm": 0.02,
    "sweet_hi_20cm": 0.04,
    "cooldown_days": 0,
    "max_hold_days": 95,
    "hv_ma30_unlock_peak_gain": 0.35,
    "trail_dd_unlock_peak_gain": 0.40,
    "trail_dd_pct": 0.20,
    "crowd_gain_thresh": 0.40,
    "gm_crack_thresh": -0.04,
    "inv_crack_thresh": 0.20,
    "preann_decel_min_pp": 15.0,
    "one_way_bps": 30.0,
}


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def _load_sig_and_run_data(cutoff_date: str | None = None, sig_path: Path | None = None):
    sp = sig_path or (V5_DIR / "_cache_v5_s3_signals.parquet")
    cols_sig = [
        "date", "ticker", "is_bull_align_20_60_120", "ks_hard_full", "ks_hygiene_4",
        "sf_a4_lowvol_fcf", "sf_a4_sfcf33", "p_w2a_ballast", "r_amt20",
    ]
    sig = pd.read_parquet(sp, columns=cols_sig)
    if cutoff_date:
        sig = sig[sig["date"] <= cutoff_date]
    sig = sig[sig["is_bull_align_20_60_120"].astype(bool)].sort_values(["date", "ticker"]).reset_index(drop=True)
    store = S3PanelStore.from_parquet(cols_override=v5.V5_PANEL_COLS, cutoff_date=cutoff_date)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=cutoff_date)
    return sig, store, mdf, csi_ret, valves


def _champion_cfg(entry_w: np.ndarray, **overrides) -> v5.V5Config:
    kw = dict(
        config_id=overrides.pop("config_id", CHAMPION_ID),
        entry_mode="OPEN_SWEET",
        sweet_lo=float(overrides.pop("sweet_lo", CHAMPION_SPEC["sweet_lo"])),
        sweet_hi_10cm=float(overrides.pop("sweet_hi_10cm", CHAMPION_SPEC["sweet_hi_10cm"])),
        sweet_hi_20cm=float(overrides.pop("sweet_hi_20cm", CHAMPION_SPEC["sweet_hi_20cm"])),
        cooldown_days=int(overrides.pop("cooldown_days", CHAMPION_SPEC["cooldown_days"])),
        enable_early_stop=False,
        crowding_exit_mode="FULL_EXIT",
        crowd_gain_thresh=float(overrides.pop("crowd_gain_thresh", CHAMPION_SPEC["crowd_gain_thresh"])),
        gm_crack_thresh=float(overrides.pop("gm_crack_thresh", CHAMPION_SPEC["gm_crack_thresh"])),
        inv_crack_thresh=CHAMPION_SPEC["inv_crack_thresh"],
        preann_decel_min_pp=CHAMPION_SPEC["preann_decel_min_pp"],
        hv_ma30_unlock_peak_gain=float(overrides.pop("hv_ma30_unlock_peak_gain", CHAMPION_SPEC["hv_ma30_unlock_peak_gain"])),
        trail_dd_unlock_peak_gain=float(overrides.pop("trail_dd_unlock_peak_gain", CHAMPION_SPEC["trail_dd_unlock_peak_gain"])),
        trail_dd_pct=float(overrides.pop("trail_dd_pct", CHAMPION_SPEC["trail_dd_pct"])),
        max_hold_days=int(overrides.pop("max_hold_days", CHAMPION_SPEC["max_hold_days"])),
        one_way_bps=CHAMPION_SPEC["one_way_bps"],
        entry_weight_vec=entry_w,
    )
    return v5.V5Config(**kw)


def phase_build() -> None:
    t0 = time.time()
    sig, store, mdf, csi_ret, valves = _load_sig_and_run_data(cutoff_date=None)
    ab60_1 = (mdf["dmp_n_idx_ab60"].fillna(0) >= 1).to_numpy()
    wv = np.where(ab60_1 & (valves["std"] >= 0.6), 1.0, 0.0)

    c2 = 0.50 * sig["sf_a4_lowvol_fcf"].to_numpy(np.float64) + 0.50 * sig["sf_a4_sfcf33"].to_numpy(np.float64) + 1e-6 * sig["r_amt20"].to_numpy(np.float64)
    m_ks12 = ~sig["ks_hard_full"].to_numpy(bool)
    bd = v5.build_by_day_from_scores(sig, store, m_ks12, c2, score_min=CHAMPION_SPEC["score_min"])
    cfg = _champion_cfg(wv)
    l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg)
    sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, CHAMPION_ID)

    # Save canonical full 10Y + Near-5Y trade ledgers and NAV
    l30.to_csv(V5_DIR / "v5_s3_trades_full.csv", index=False)
    l30[l30["entry_date"] >= "2022-01-01"].reset_index(drop=True).to_csv(V5_DIR / "v5_s3_trades_5y.csv", index=False)
    d30.to_csv(V5_DIR / "v5_s3_diags_full.csv", index=False)
    d30[d30["entry_date"] >= "2022-01-01"].reset_index(drop=True).to_csv(V5_DIR / "v5_s3_diags_5y.csv", index=False)
    n30.to_parquet(V5_DIR / "v5_s3_daily_nav.parquet", index=False)
    n30.to_csv(V5_DIR / "_v5_s3_daily_nav.csv", index=False)

    # Annual + Span Table focused on Near-5Y (2022..2026) + Near_5Y, IS_16_23, OOS_24_26, Full_10Y
    ann_rows = []
    for k in ["2022", "2023", "2024", "2025", "2026", "Near_5Y", "IS_16_23", "OOS_24_26", "Full_10Y"]:
        d = sm["years"][k] if k.isdigit() else sm[k]
        ann_rows.append({"period": k, **d})
    df_ann = pd.DataFrame(ann_rows)
    df_ann.to_csv(V5_DIR / "v5_s3_annual_5y.csv", index=False)

    # Also compute W10A_GE06 L25 Runner-Up (3.0 trades/yr exact, 80.0% 5Y WR, -18.7% MDD) for transparent comparison
    wv_ru = np.where(valves["std"] >= 0.6, 1.0, 0.0)
    cfg_ru = _champion_cfg(
        wv_ru, config_id="V5_S3_RUNNER_UP_W10A06_L25",
        hv_ma30_unlock_peak_gain=0.25, trail_dd_unlock_peak_gain=0.30, trail_dd_pct=0.15, crowd_gain_thresh=0.35,
    )
    lru, dru, nru = v5.simulate_v5_single_slot(store, bd, cfg_ru)
    sm_ru = v5.evaluate_v5_summary(store, lru, dru, nru, csi_ret, cfg_ru.config_id)
    (V5_DIR / "_v5_s3_runner_up_summary.json").write_text(json.dumps(sm_ru, indent=2), encoding="utf-8")

    rss = assert_rss_budget(tag="v5_build")
    f5, f10, foo = sm["Near_5Y"], sm["Full_10Y"], sm["OOS_24_26"]
    print(f"[Phase Build] {CHAMPION_ID}: 5Y n={f5['n_trades']} WR={f5['wr_pct']}% Ret={f5['ret_30bps_pct']}% (80bps={f5['ret_80bps_pct']}%) MDD={f5['mdd_30bps_pct']}% | OOS WR={foo['wr_pct']}% CAGR={foo['cagr_30bps_pct']}% | 10Y n={f10['n_trades']} WR={f10['wr_pct']}% CAGR={f10['cagr_30bps_pct']}% | RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def phase_trunc_sig() -> None:
    tmp_parq = V5_DIR / "_tmp_v5_sig_20241231.parquet"
    if tmp_parq.exists():
        tmp_parq.unlink()
    v5.build_v5_signal_cache(tmp_parq, cutoff_date="2024-12-31")


def phase_trunc() -> None:
    t0 = time.time()
    tmp_parq = V5_DIR / "_tmp_v5_sig_20241231.parquet"
    full_parq = V5_DIR / "_cache_v5_s3_signals.parquet"
    if (not tmp_parq.exists()) or (tmp_parq.stat().st_mtime < full_parq.stat().st_mtime):
        subprocess.run(["nice", "-n", "10", sys.executable, __file__, "--phase", "trunc_sig"], env=_sub_env(), check=True)

    chk_cols = ["ks_hard_full", "ks_hygiene_4", "r_amt20", "sf_a4_lowvol_fcf", "sf_a4_sfcf33", "p_w2a_ballast", "vol_60d", "peTTM_pit"]
    s_full = pd.read_parquet(full_parq, columns=["date", "ticker", "is_bull_align_20_60_120"] + chk_cols)
    s_full = s_full[s_full["date"] <= "2024-12-31"].sort_values(["date", "ticker"]).reset_index(drop=True)
    s_24 = pd.read_parquet(tmp_parq, columns=["date", "ticker", "is_bull_align_20_60_120"] + chk_cols).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert len(s_full) == len(s_24), f"Row mismatch {len(s_full)} vs {len(s_24)}"
    assert (s_full["date"] == s_24["date"]).all() and (s_full["ticker"] == s_24["ticker"]).all()

    sig_max_diff = 0.0
    for c in ["is_bull_align_20_60_120"] + chk_cols:
        a = np.nan_to_num(s_full[c].to_numpy(np.float64), nan=-999.0)
        b = np.nan_to_num(s_24[c].to_numpy(np.float64), nan=-999.0)
        sig_max_diff = max(sig_max_diff, float(np.max(np.abs(a - b))))
    assert sig_max_diff == 0.0, f"Signal trunc diff={sig_max_diff}"
    del s_full, s_24
    gc.collect()

    sig24, store24, mdf24, _, valves24 = _load_sig_and_run_data(cutoff_date="2024-12-31", sig_path=tmp_parq)
    ab60_1_24 = (mdf24["dmp_n_idx_ab60"].fillna(0) >= 1).to_numpy()
    wv24 = np.where(ab60_1_24 & (valves24["std"] >= 0.6), 1.0, 0.0)
    c2_24 = 0.50 * sig24["sf_a4_lowvol_fcf"].to_numpy(np.float64) + 0.50 * sig24["sf_a4_sfcf33"].to_numpy(np.float64) + 1e-6 * sig24["r_amt20"].to_numpy(np.float64)
    bd24 = v5.build_by_day_from_scores(sig24, store24, ~sig24["ks_hard_full"].to_numpy(bool), c2_24, score_min=CHAMPION_SPEC["score_min"])
    l24, _, n24 = v5.simulate_v5_single_slot(store24, bd24, _champion_cfg(wv24))

    tr_full = pd.read_csv(V5_DIR / "v5_s3_trades_full.csv")
    l24_csv = pd.read_csv(io.StringIO(l24.to_csv(index=False)))
    f_sub = tr_full[tr_full["entry_date"] < "2024-12-31"].sort_values(["entry_date", "ticker", "leg_type"]).reset_index(drop=True)
    t_sub = l24_csv[l24_csv["entry_date"] < "2024-12-31"].sort_values(["entry_date", "ticker", "leg_type"]).reset_index(drop=True)
    t_raw = l24[l24["entry_date"] < "2024-12-31"].sort_values(["entry_date", "ticker", "leg_type"]).reset_index(drop=True)
    assert len(f_sub) == len(t_sub), f"Trade count mismatch {len(f_sub)} vs {len(t_sub)}"

    mis = int(
        (f_sub["signal_date"].astype(str) != t_sub["signal_date"].astype(str)).sum()
        + (f_sub["entry_date"].astype(str) != t_sub["entry_date"].astype(str)).sum()
        + (f_sub["ticker"].astype(str) != t_sub["ticker"].astype(str)).sum()
    )
    sc_diff = float(np.max(np.abs(f_sub["score"].to_numpy(np.float64) - t_sub["score"].to_numpy(np.float64))))
    px_diff = float(np.max(np.abs(f_sub["entry_px"].to_numpy(np.float64) - t_sub["entry_px"].to_numpy(np.float64))))
    raw_px_ulp = float(np.max(np.abs(f_sub["entry_px"].to_numpy(np.float64) - t_raw["entry_px"].to_numpy(np.float64))))

    fc = f_sub[f_sub["exit_date"] <= "2024-12-30"].reset_index(drop=True)
    tc = t_sub[t_sub["exit_date"] <= "2024-12-30"].reset_index(drop=True)
    assert len(fc) == len(tc)
    mis += int((fc["exit_date"].astype(str) != tc["exit_date"].astype(str)).sum())
    ret_diff = float(np.max(np.abs(fc["ret"].to_numpy(np.float64) - tc["ret"].to_numpy(np.float64)))) if len(fc) else 0.0

    nav_full = pd.read_parquet(V5_DIR / "v5_s3_daily_nav.parquet")
    nf = nav_full[nav_full["date"] <= "2024-12-30"].reset_index(drop=True)
    nt = n24[n24["date"] <= "2024-12-30"].reset_index(drop=True)
    assert len(nf) == len(nt)
    nav_diff = float(np.max(np.abs(nf["nav"].to_numpy(np.float64) - nt["nav"].to_numpy(np.float64))))
    raw_dret_ulp = float(np.max(np.abs(nf["ret"].to_numpy(np.float64) - nt["ret"].to_numpy(np.float64))))
    assert raw_px_ulp < 1e-11 and raw_dret_ulp < 1e-12

    max_abs_diff = max(sig_max_diff, sc_diff, px_diff, ret_diff, nav_diff)
    assert max_abs_diff == 0.0 and mis == 0, f"Trunc failed diff={max_abs_diff} mis={mis}"

    if tmp_parq.exists():
        tmp_parq.unlink()
    rss = assert_rss_budget(tag="v5_trunc")
    proof = {
        "cutoff_date": "2024-12-31",
        "trunc_dates": int(store24.n_dates),
        "sig_max_abs_diff": sig_max_diff,
        "trades_pre_20241231_checked": int(len(t_sub)),
        "closed_legs_checked": int(len(tc)),
        "score_max_abs_diff": sc_diff,
        "entry_px_csv_canonical_max_abs_diff": px_diff,
        "closed_ret_csv_canonical_max_abs_diff": ret_diff,
        "nav_parquet_pre_1230_max_abs_diff": nav_diff,
        "raw_csv_entry_px_ulp_diff": raw_px_ulp,
        "raw_parquet_daily_ret_ulp_diff": raw_dret_ulp,
        "trunc_max_abs_diff": max_abs_diff,
        "max_abs_nav_diff": nav_diff,
        "max_abs_diff": max_abs_diff,
        "trade_mismatches": mis,
        "status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss,
    }
    (V5_DIR / "trunc_20241231_proof_v5_s3.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"[Trunc Proof PASS] trades={len(t_sub)} closed={len(tc)} max_abs_diff={max_abs_diff} mis={mis} RSS={rss} MB", flush=True)


def phase_wf_plateau() -> None:
    t0 = time.time()
    sig, store, mdf, csi_ret, valves = _load_sig_and_run_data(cutoff_date=None)
    dates = store.dates_ev.astype(str)
    d_idx_arr = sig["date"].astype(str).map(store.date_to_idx).fillna(-1).to_numpy(dtype=np.int32)

    a_lv = sig["sf_a4_lowvol_fcf"].to_numpy(np.float64)
    a_33 = sig["sf_a4_sfcf33"].to_numpy(np.float64)
    p_bal = sig["p_w2a_ballast"].to_numpy(np.float64)
    r_amt = sig["r_amt20"].to_numpy(np.float64)
    c2 = 0.50 * a_lv + 0.50 * a_33 + 1e-6 * r_amt
    m_ks12 = ~sig["ks_hard_full"].to_numpy(bool)
    m_hyg4 = ~sig["ks_hygiene_4"].to_numpy(bool)
    m_noks = np.ones(len(sig), dtype=bool)

    ab60_1 = (mdf["dmp_n_idx_ab60"].fillna(0) >= 1).to_numpy()
    w_base = np.where(ab60_1 & (valves["std"] >= 0.6), 1.0, 0.0)
    w_tight = np.where(ab60_1 & (valves["tight"] >= 0.6), 1.0, 0.0)
    w_loose = np.where(ab60_1 & (valves["loose"] >= 0.6), 1.0, 0.0)
    w_ab_only = np.where(ab60_1, 1.0, 0.0)
    w_open = np.ones(store.n_dates, dtype=np.float64)

    bd_base = v5.build_by_day_from_scores(sig, store, m_ks12, c2, score_min=CHAMPION_SPEC["score_min"])

    # 1. 18-point +-20% Parameter Plateau around CHAMPION_ID
    perturbs = [
        ("H_m20_76",        w_base, m_ks12, c2, 0.9600, dict(max_hold_days=76)),
        ("H_m10_86",        w_base, m_ks12, c2, 0.9600, dict(max_hold_days=86)),
        ("H_p10_104",       w_base, m_ks12, c2, 0.9600, dict(max_hold_days=104)),
        ("H_p20_114",       w_base, m_ks12, c2, 0.9600, dict(max_hold_days=114)),
        ("unlock_m20",      w_base, m_ks12, c2, 0.9600, dict(hv_ma30_unlock_peak_gain=0.28, trail_dd_unlock_peak_gain=0.32)),
        ("unlock_p20",      w_base, m_ks12, c2, 0.9600, dict(hv_ma30_unlock_peak_gain=0.42, trail_dd_unlock_peak_gain=0.48)),
        ("trail_dd_m20",    w_base, m_ks12, c2, 0.9600, dict(trail_dd_pct=0.16)),
        ("trail_dd_p20",    w_base, m_ks12, c2, 0.9600, dict(trail_dd_pct=0.24)),
        ("gm_crack_m20",    w_base, m_ks12, c2, 0.9600, dict(gm_crack_thresh=-0.032)),
        ("gm_crack_p20",    w_base, m_ks12, c2, 0.9600, dict(gm_crack_thresh=-0.048)),
        ("sweet_gap_m20",   w_base, m_ks12, c2, 0.9600, dict(sweet_lo=-0.016, sweet_hi_10cm=0.016, sweet_hi_20cm=0.032)),
        ("sweet_gap_p20",   w_base, m_ks12, c2, 0.9600, dict(sweet_lo=-0.024, sweet_hi_10cm=0.024, sweet_hi_20cm=0.048)),
        ("w10a_tight",      w_tight, m_ks12, c2, 0.9600, {}),
        ("w10a_loose",      w_loose, m_ks12, c2, 0.9600, {}),
        ("score_min_0.95",  w_base, m_ks12, c2, 0.9500, {}),
        ("score_min_0.97",  w_base, m_ks12, c2, 0.9700, {}),
        ("weights_60_40",   w_base, m_ks12, 0.60 * a_lv + 0.40 * a_33 + 1e-6 * r_amt, 0.9600, {}),
        ("weights_40_60",   w_base, m_ks12, 0.40 * a_lv + 0.60 * a_33 + 1e-6 * r_amt, 0.9600, {}),
        ("cooldown_5d",     w_base, m_ks12, c2, 0.9600, dict(cooldown_days=5)),
        ("core_plus_bal15", w_base, m_ks12, 0.425 * a_lv + 0.425 * a_33 + 0.15 * p_bal + 1e-6 * r_amt, 0.9600, {}),
    ]

    plat_rows = []
    for pname, wv, gm, sc_p, smin_p, ov in perturbs:
        bd_p = bd_base if (gm is m_ks12 and sc_p is c2 and smin_p == 0.9600) else v5.build_by_day_from_scores(sig, store, gm, sc_p, score_min=smin_p)
        cfg_p = _champion_cfg(wv, config_id=pname, **ov)
        lp, dp, npd = v5.simulate_v5_single_slot(store, bd_p, cfg_p)
        smp = v5.evaluate_v5_summary(store, lp, dp, npd, csi_ret, pname)
        f10, f5, foo = smp["Full_10Y"], smp["Near_5Y"], smp["OOS_24_26"]
        ok_p = bool(f10["ret_30bps_pct"] > 0.0 and (f10["wr_pct"] or 0.0) >= 55.0 and f5["ret_30bps_pct"] > 50.0)
        plat_rows.append({
            "param_name": pname,
            "ret_pct": f10["ret_30bps_pct"],
            "wr_pct": f10["wr_pct"],
            "cagr_pct": f10["cagr_30bps_pct"],
            "mdd_pct": f10["mdd_30bps_pct"],
            "calmar": f10["calmar_30bps"],
            "n_10y": f10["n_trades"],
            "n_5y": f5["n_trades"],
            "wr_5y": f5["wr_pct"],
            "ret_5y": f5["ret_30bps_pct"],
            "mdd_5y": f5["mdd_30bps_pct"],
            "oos_excess": foo["excess_30bps_pct"],
            "pass": ok_p,
        })
    df_plat = pd.DataFrame(plat_rows)
    df_plat.to_csv(V5_DIR / "_v5_s3_plateau_grid.csv", index=False)
    print(f"[Plateau] pass={int(df_plat['pass'].sum())}/{len(df_plat)} min_ret10={df_plat['ret_pct'].min():.1f}% med_ret10={df_plat['ret_pct'].median():.1f}%", flush=True)

    # 2. KS & Macro/Valve Ablation
    ks_rows = []
    for nm, gm, wv in [
        ("CHAMP_KS12_AB601V06", m_ks12, w_base),
        ("ABL_HYG4_AB601V06",   m_hyg4, w_base),
        ("ABL_NOKS_AB601V06",   m_noks, w_base),
        ("ABL_KS12_NO_W10A",    m_ks12, w_ab_only),
        ("ABL_KS12_OPEN_MACRO", m_ks12, w_open),
    ]:
        bd_k = bd_base if gm is m_ks12 else v5.build_by_day_from_scores(sig, store, gm, c2, score_min=CHAMPION_SPEC["score_min"])
        lk, dk, nk = v5.simulate_v5_single_slot(store, bd_k, _champion_cfg(wv, config_id=nm))
        smk = v5.evaluate_v5_summary(store, lk, dk, nk, csi_ret, nm)
        f10, fis, foo, f5 = smk["Full_10Y"], smk["IS_16_23"], smk["OOS_24_26"], smk["Near_5Y"]
        ks_rows.append({
            "variant": nm, "n_10y": f10["n_trades"], "wr_10y": f10["wr_pct"], "cagr_10y": f10["cagr_30bps_pct"], "mdd_10y": f10["mdd_30bps_pct"],
            "cal_10y": f10["calmar_30bps"], "wr_is": fis["wr_pct"], "wr_oos": foo["wr_pct"], "cagr_oos": foo["cagr_30bps_pct"],
            "n_5y": f5["n_trades"], "wr_5y": f5["wr_pct"], "ret_5y": f5["ret_30bps_pct"], "mdd_5y": f5["mdd_30bps_pct"], "pos_ex_5y": smk["pos_excess_years_5y"],
        })
        if nm == "CHAMP_KS12_AB601V06":
            nav_with = nk
        elif nm == "ABL_KS12_OPEN_MACRO":
            nav_no = nk
    pd.DataFrame(ks_rows).to_csv(V5_DIR / "_v5_s3_ks_valve_ablation.csv", index=False)
    valve_abl = {
        "with_valve": nav_with[["date", "ret", "nav"]].to_dict("records"),
        "no_valve": nav_no[["date", "ret", "nav"]].to_dict("records"),
    }
    (V5_DIR / "_v5_s3_valve_ablation.json").write_text(json.dumps(valve_abl), encoding="utf-8")
    del nav_with, nav_no, valve_abl
    gc.collect()

    # 3. Strictly Causal Rolling Walk-Forward 2022 -> 2026 (fit <= (Y-1)-12-31, blind eval Y)
    wf_years = [2022, 2023, 2024, 2025, 2026]
    wf_cache = {"years": wf_years, "fit_records": {}, "eval_records": {}}
    for y in wf_years:
        cut_d = f"{y - 1}-12-31"
        t_cut = int(np.searchsorted(dates, cut_d, side="right"))
        m_tr = m_ks12 & (d_idx_arr < t_cut) & (d_idx_arr >= 0)
        dmax_tr = pd.DataFrame({"d": d_idx_arr[m_tr], "s": c2[m_tr]}).groupby("d")["s"].max().to_numpy()
        best_obj, best_p = -1e9, None
        for q in (0.05, 0.10, 0.15):
            smin = round(float(np.quantile(dmax_tr, q)), 4)
            bd_tr = v5.build_by_day_from_scores(sig, store, m_ks12, c2, score_min=smin)
            for hd in (75, 85, 95, 105):
                ltr, dtr, ntr = v5.simulate_v5_single_slot(store, bd_tr, _champion_cfg(w_base, config_id="wf_tr", max_hold_days=hd), max_t=t_cut)
                smtr = v5.evaluate_v5_summary(store, ltr, dtr, ntr, csi_ret, "wf_tr", max_t=t_cut)
                st = smtr["Full_10Y"]
                wr_tr = st["wr_pct"] or 0.0
                obj = (wr_tr - 65.0) * 1.5 + st["cagr_30bps_pct"] * 0.8 + st["calmar_30bps"] * 12.0 + (0.0 if st["n_trades"] >= (y - 2016) * 2.4 else -12.0)
                if obj > best_obj:
                    best_obj = obj
                    best_p = {"h_star": hd, "smin_star": smin, "q_star": q, "train_wr": wr_tr, "train_cagr": st["cagr_30bps_pct"], "train_n": st["n_trades"]}
        wf_cache["fit_records"][str(y - 1)] = best_p

        y_cut_d = f"{y}-12-31"
        t_y0 = int(np.searchsorted(dates, f"{y}-01-01", side="left"))
        t_y1 = int(np.searchsorted(dates, y_cut_d, side="right"))
        bd_y = v5.build_by_day_from_scores(sig, store, m_ks12, c2, score_min=best_p["smin_star"])
        ly, dy, ny = v5.simulate_v5_single_slot(store, bd_y, _champion_cfg(w_base, config_id=f"wf_{y}", max_hold_days=best_p["h_star"]), max_t=t_y1)
        pr_yr = ny["ret"].to_numpy(np.float64)[t_y0:t_y1]
        cr_yr = csi_ret[t_y0:t_y1]
        sub_dy = dy[(dy["entry_date"] >= f"{y}-01-01") & (dy["entry_date"] <= y_cut_d)] if not dy.empty else pd.DataFrame()
        n_y = int(len(sub_dy))
        wr_y = round(float((sub_dy["blended_ret"] > 0).mean() * 100.0), 1) if n_y > 0 else None
        wf_cache["eval_records"][str(y)] = {
            "daily_ret": [round(float(x), 8) for x in pr_yr],
            "csi300_ret": [round(float(x), 8) for x in cr_yr],
            "n_trades": n_y,
            "wr_pct": wr_y,
        }
        print(f"  [WF {y}] fit<={y-1}: H*={best_p['h_star']} S*={best_p['smin_star']} -> OOS {y}: n={n_y} WR={wr_y}% Ret={(np.prod(1+pr_yr)-1)*100:+.2f}% vs CSI={(np.prod(1+cr_yr)-1)*100:+.2f}%", flush=True)

    rss = assert_rss_budget(tag="v5_wf_plateau")
    wf_cache["peak_rss_mb"] = rss
    wf_cache["elapsed_sec"] = round(time.time() - t0, 2)
    (V5_DIR / "_v5_s3_wf_cache.json").write_text(json.dumps(wf_cache), encoding="utf-8")
    print(f"[WF+Plateau Done] RSS={rss} MB ({wf_cache['elapsed_sec']}s)", flush=True)


def phase_audit() -> None:
    t0 = time.time()
    import v4_universal_double_audit as uda

    # 1. Layer 1 Red-Team Gatekeeper (G1..G9)
    subprocess.run([
        "nice", "-n", "10", sys.executable,
        str(v5.W1_DIR / "s3_final_redteam_gatekeeper.py"),
        "--trades-csv", str(V5_DIR / "v5_s3_trades_full.csv"),
        "--nav-csv", str(V5_DIR / "_v5_s3_daily_nav.csv"),
        "--out-dir", str(V5_DIR),
        "--config-id", CHAMPION_ID,
        "--trunc-proof", str(V5_DIR / "trunc_20241231_proof_v5_s3.json"),
        "--base-bps", "30",
    ], env=_sub_env(), check=True)
    gk_res = json.loads((V5_DIR / f"{CHAMPION_ID}_redteam_gatekeeper.json").read_text(encoding="utf-8"))

    # 2. Layer 2 Universal Double Audit (All 6 modules incl. real 2022->2026 WF + 20-pt plateau + Valve + Trunc)
    wf_cache = json.loads((V5_DIR / "_v5_s3_wf_cache.json").read_text(encoding="utf-8"))

    def _wf_fit(train_end_year: int, ctx: dict) -> dict:
        return dict(wf_cache["fit_records"][str(train_end_year)])

    def _wf_eval(yr: int, params: dict, ctx: dict) -> dict:
        assert params["h_star"] == wf_cache["fit_records"][str(yr - 1)]["h_star"]
        return dict(wf_cache["eval_records"][str(yr)])

    uda_res = uda.run_double_audit(
        trades_df=V5_DIR / "v5_s3_trades_full.csv",
        config_id=CHAMPION_ID,
        daily_nav_df=V5_DIR / "_v5_s3_daily_nav.csv",
        param_grid_df=V5_DIR / "_v5_s3_plateau_grid.csv",
        valve_ablation_navs=V5_DIR / "_v5_s3_valve_ablation.json",
        wf_spec={"years": wf_cache["years"], "fit_fn": _wf_fit, "eval_fn": _wf_eval},
        trunc_proof_json=V5_DIR / "trunc_20241231_proof_v5_s3.json",
        base_bps=30,
        strategy_scope="s3",
        run_kill_switch_check=True,
        out_json=V5_DIR / "_v5_s3_universal_audit.json",
        out_md=V5_DIR / "_v5_s3_universal_audit_report.md",
    )

    gk_g1_g8 = all(gk_res["gates"][g]["passed"] for g in gk_res["gates"] if not g.startswith("G9"))
    g9 = gk_res["gates"].get("G9_V4_UNIVERSAL_DOUBLE_AUDIT", {})
    gk_g9_clean = bool(g9.get("infra_clean")) and (g9.get("truncation_status") == "PASS") and (len(g9.get("block_reasons", [])) == 0)
    gk_eff = bool(gk_g1_g8 and gk_g9_clean)
    overall = "BLOCK" if ((not gk_eff) or uda_res["overall_verdict"] == "BLOCK") else ("WARN" if uda_res["overall_verdict"] == "WARN" else "PASS")

    rss = assert_rss_budget(tag="v5_audit")
    combined = {
        "schema_version": "v5_s3_double_audit_verdict_v1",
        "config_id": CHAMPION_ID,
        "overall_verdict": overall,
        "gatekeeper_layer1_passed": f"{gk_res.get('n_gates_passed')}/{gk_res.get('n_gates_total')}",
        "gatekeeper_layer1_effective_pass": gk_eff,
        "gatekeeper_g1_g8_all_pass": gk_g1_g8,
        "gatekeeper_g9_infra_and_trunc_clean": gk_g9_clean,
        "gatekeeper_layer1": gk_res,
        "universal_double_audit_layer2": uda_res,
        "truncation_proof": json.loads((V5_DIR / "trunc_20241231_proof_v5_s3.json").read_text(encoding="utf-8")),
        "audit_peak_rss_mb": max(rss, float(gk_res.get("peak_rss_mb", 0.0)), float(wf_cache.get("peak_rss_mb", 0.0))),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (V5_DIR / "_v5_s3_double_audit_verdict.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"[V5 S3 DOUBLE AUDIT COMPLETE] OVERALL={overall} | GK1={combined['gatekeeper_layer1_passed']} (G1-G8={gk_g1_g8}, G9_infra_trunc={gk_g9_clean}) | UDA2={uda_res['overall_verdict']}")
    for mk, mv in uda_res["modules"].items():
        print(f"  Module {mk:24s} -> {mv.get('status')}")
    print(f"  Blocks: {uda_res['block_reasons']} | Warns: {uda_res['warn_reasons']}")
    print(f"  Max Peak RSS: {combined['audit_peak_rss_mb']} MB")
    print("=" * 78, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "build", "trunc_sig", "trunc", "wf_plateau", "audit"])
    args = ap.parse_args()
    if args.phase == "build":
        phase_build()
    elif args.phase == "trunc_sig":
        phase_trunc_sig()
    elif args.phase == "trunc":
        phase_trunc()
    elif args.phase == "wf_plateau":
        phase_wf_plateau()
    elif args.phase == "audit":
        phase_audit()
    else:
        for ph in ("build", "trunc", "wf_plateau", "audit"):
            subprocess.run([sys.executable, __file__, "--phase", ph], env=_sub_env(), check=True)


if __name__ == "__main__":
    main()
