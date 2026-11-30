#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""InstBeta V4 S3_MainTrendLeader W567A Ablation, Skeleton Assembly, 2024-12-31 Proof & Gatekeeper.

Zero akshare, zero yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS strictly < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import pickle
import subprocess
import sys
import tempfile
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import E6Config, S3PanelStore, run_s3_portfolio_with_e6  # noqa: E402
from s3_pit_hygiene import W1_OUT_DIR, assert_no_forbidden_imports, assert_rss_budget  # noqa: E402

assert_no_forbidden_imports()

POOL_KEEP_COLS = [
    "date", "ticker", "sw1_name", "sw2_name", "score",
    "ks_hard_full", "ks_hard_fund", "ks_hard_rules",
    "apr_trap_std", "apr_trap_tight", "apr_trap_loose", "may_placebo_trap",
    "oct_trap_std", "oct_trap_tight", "oct_trap_loose",
]
KS_HYGIENE_4 = {"KS_00_IS_ST_PIT", "KS_00_AUDIT_NON_STD", "KS_00_PREANN_NR_TEXT", "KS_11"}
TRUNC_CUTOFF = "2024-12-31"


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def _run_sub_pool(cache_dir: Path, cutoff_date: str | None = None) -> tuple[pd.DataFrame, set[tuple[str, str]], dict]:
    """Run Step 1 Pool + KillSwitch in an isolated subprocess so ru_maxrss never stacks with S3PanelStore."""
    pool_pq = cache_dir / "w567a_pool_cache.parquet"
    apr_pkl = cache_dir / "w567a_apr_exit_set.pkl"
    meta_js = cache_dir / "w567a_pool_meta.json"
    if not (pool_pq.exists() and apr_pkl.exists() and meta_js.exists()):
        cmd = [
            "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
            "--pool-worker", "--cache-dir", str(cache_dir),
        ]
        if cutoff_date:
            cmd.extend(["--cutoff-date", cutoff_date])
        proc = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"pool-worker failed:\n{proc.stdout}\n{proc.stderr}")
        if proc.stdout.strip():
            print(proc.stdout.strip())
    sig_df = pd.read_parquet(pool_pq, columns=POOL_KEEP_COLS)
    sig_df["ks_hygiene_4"] = sig_df["ks_hard_rules"].apply(
        lambda s: any(r in KS_HYGIENE_4 for r in str(s).split(",") if r)
    )
    sig_df.drop(columns=["ks_hard_rules"], inplace=True)
    with open(apr_pkl, "rb") as f:
        apr_set = pickle.load(f)
    meta = json.loads(meta_js.read_text(encoding="utf-8"))
    return sig_df, apr_set, meta


def _pool_worker_main(cache_dir: Path, cutoff_date: str | None) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig, apr_set, meta = wc.build_base_pool_and_ks(cutoff_date=cutoff_date)
    sig[POOL_KEEP_COLS].to_parquet(cache_dir / "w567a_pool_cache.parquet", index=False)
    with open(cache_dir / "w567a_apr_exit_set.pkl", "wb") as f:
        pickle.dump(apr_set, f)
    meta["pool_worker_peak_rss_mb"] = round(assert_rss_budget(tag="pool_worker_done"), 1)
    (cache_dir / "w567a_pool_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PoolWorker] cutoff={cutoff_date or 'FULL'} | rows={meta['n_pool_rows']} | ks_full={meta['ks_hard_full_cnt']} | RSS={meta['pool_worker_peak_rss_mb']} MB")


def _tag_macro_verdict(row: dict, base: dict, neigh_rows: list[dict] | None = None) -> tuple[str, float]:
    """Cold-blooded IS-locked + OOS24 blind + 80bps + ex_top2 + +/-20% plateau retention judgement."""
    if row["config_id"] == base["config_id"]:
        return "BASELINE", 100.0
    if "PLACEBO" in row["config_id"]:
        beats_base = (
            row["oos24_calmar"] > base["oos24_calmar"]
            and row["oos24_ex_cagr"] > base["oos24_ex_cagr"]
            and row["ex_top2_oos24_cagr"] > 0.0
        )
        return ("PLACEBO_WARN_BEAT" if beats_base else "PLACEBO_NULL_CONFIRMED"), 0.0

    is_ok = (row["is_calmar"] >= base["is_calmar"] + 0.05) and (row["is_mdd"] >= base["is_mdd"] - 2.0)
    oos_ok = (
        (row["oos24_calmar"] > base["oos24_calmar"])
        and (row["oos24_ex_cagr"] > base["oos24_ex_cagr"])
        and (row["bps80_oos24_ex"] > base["bps80_oos24_ex"])
        and (row["ex_top2_10y_cagr"] > base["ex_top2_10y_cagr"])
        and (row["ex_top2_oos24_cagr"] > 0.0)
    )
    bear_mdd_base = np.mean([base["b18_mdd"], base["b22_mdd"], base["b23_24_mdd"], base["b26q4_mdd"]])
    bear_mdd_row = np.mean([row["b18_mdd"], row["b22_mdd"], row["b23_24_mdd"], row["b26q4_mdd"]])
    bear_improved = bear_mdd_row > bear_mdd_base + 1.0

    ret_pct = 100.0
    plateau_ok = True
    if neigh_rows:
        base_c = max(row["oos24_calmar"], 1e-4)
        rets = [max(0.0, nr["oos24_calmar"] / base_c * 100.0) for nr in neigh_rows]
        ret_pct = round(float(min(rets)), 1)
        plateau_ok = all(
            (nr["oos24_calmar"] > base["oos24_calmar"])
            and (nr["y10_calmar"] > base["y10_calmar"])
            and (nr["oos24_calmar"] >= 0.45 * row["oos24_calmar"])
            for nr in neigh_rows
        )

    if is_ok and oos_ok and plateau_ok and (row["y10_calmar"] > base["y10_calmar"] or bear_improved):
        return "KEEP_SKELETON", ret_pct
    return "FALSIFIED_PRUNE", ret_pct


def _build_recommended_policy(
    store: S3PanelStore,
    mdf: pd.DataFrame,
    valves: dict[str, np.ndarray],
    sig_df: pd.DataFrame,
) -> tuple[wc.SimPolicy, dict[int, tuple[np.ndarray, np.ndarray]], dict]:
    """Build the locked IS->OOS->Plateau S3_W567A_RECOMMENDED_SKELETON policy."""
    chx_20_60 = np.where(mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0)
    w_combo = np.minimum(chx_20_60, valves["std"])
    ec = E6Config(
        mode="E6_STAGED_V4",
        max_hold_days=120,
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
        enable_ma60_floor=False,  # FALSIFIED_PRUNE -> PRUNE_LEG
        one_way_bps=30.0,
    )
    pol = wc.SimPolicy(
        config_id="S3_W567A_RECOMMENDED_SKELETON",
        e6_cfg=ec,
        exit_style="E6",
        entry_mode="OPEN_SWEET",
        sweet_lo=-0.02,
        sweet_hi_10cm=0.02,
        sweet_hi_20cm=0.04,
        max_slots=5,
        max_sw2_cap=1,
        max_super_cap=0,  # FALSIFIED_PRUNE on standalone S3
        swap_mode="NONE",  # NoSwap_While_Healthy (and >=+25% lock / +30pt barrier)
        apr_veto_col="ks_hygiene_4",
        entry_weight_vec=w_combo,
        valve_force_exit_mode="NONE",  # TIER0 force liquidation pruned
    )
    bd = wc._build_by_day_candidates(sig_df, store, apr_veto_col="ks_hygiene_4")
    spec = {
        "schema_version": "inst_beta_v4_s3_w567a_recommended_skeleton_v1",
        "strategy": "S3_MainTrendLeader",
        "generated_at": "2026-11-28",
        "zero_tuning_base_pool_locked": {
            "filter": "is_liq_2yi & is_non_st & is_listed_60d & has_trade & is_s3_trend_pool & is_bull_align_20_60_120",
            "equal_weight_cross_sectional_rank": [
                "trend_proximity = 0.5*rank_pct(dist_high_250d) + 0.5*rank_pct(dist_high_120d)",
                "wave8_inflection = 0.5*rank_pct(neg_inv_scissors, fill=0.5) + 0.5*rank_pct(gm_q_qoq, fill=0.5)",
                "pm_moderate_fresh = rank_pct((1<=top50_pm_cnt<=10) + (is_fresh_face_pit>0.5))",
            ],
        },
        "keep_skeleton_modules": {
            "macro_gate": {
                "primary": "ChiNext > MA20 AND ChiNext > MA60 (gw_w8_chinext_gt20_gt60 == 1, strictly <= T-1)",
                "secondary_guardrail": "Wave 10A 3-Tier Cooling Valve entry-only scaling (1.0 / 0.5 / 0.0, strictly <= T-1, NO forced liquidation)",
                "combined_entry_weight": "min(chinext_gt20_gt60, wave10a_cooling_valve_t1)",
            },
            "exit_engine": {
                "mode": "E6_STAGED_V4",
                "max_hold_days": 120,
                "enable_early_stop": True,
                "early_stop_pct": 0.12,
                "early_stop_gain_cap": 0.15,
                "enable_staged_trim": True,
                "trim_gain_thresh": 0.40,
                "enable_fund_cracks": True,
                "enable_heavy_ma30": True,
                "enable_washout_shield": True,
                "enable_pm_cut": True,
                "enable_ma60_floor": False,
            },
            "entry_microstructure": {
                "mode": "OPEN_SWEET_0925",
                "sweet_lo": -0.02,
                "sweet_hi_10cm": 0.02,
                "sweet_hi_20cm": 0.04,
                "fallback_if_outside_sweet": "Skip and backfill next ranked candidate at 09:25",
                "optional_20cm_mode_c_note": "Mode C 20cm dip <= T0*1.01 gives +1.5pp 10Y CAGR but requires intraday limit fills outside G2 open reconciliation; keep 09:25 sweet-spot open as default clean skeleton",
            },
            "slots_and_diversification": {
                "max_slots": 5,
                "slot_alloc_base": 0.20,
                "max_sw2_cap": 1,
                "max_super_cap": 0,
            },
            "anti_churning": {
                "mode": "NoSwap_While_Healthy",
                "relay_swap_rule_when_manual": "Weekly +30pt barrier below +25% gain; >= +25% unrealized gain permanently locked",
            },
            "kill_switch": {
                "mode": "KS_HYGIENE_4",
                "active_rules": sorted(KS_HYGIENE_4),
                "backfill": True,
            },
        },
        "falsified_prune_modules": {
            "macro_falsified": [
                "M1a_RESCUE_21_60D_FILTER (OOS24 -7.97% CAGR, Calmar -0.181, +/-20% cliff & inverse placebo beats)",
                "M3a_AMT250_30_70_FILTER (upper cap >70%/85% kills bull-market leaders, OOS24 -0.91%, +/-20% cliff)",
                "M4a_WP10D_PCT3Y_GE50 (0.0% +/-20% plateau retention; OOS24 80bps -2.02% excess)",
                "M4e_RD029_DYN_EXIT_FILTER (IS -2.69%, ex_top2 OOS24 -2.73% excess)",
                "M5b_M5c_VALVE_TIER0_FORCE_EXIT (when paired with ChiNext gate, cuts hold_med to 4d and collapses 10Y CAGR to 4.99%)",
                "M6_WAVE9_APRIL_OCT_ANCHORS (April/Oct veto worsens IS -8.78% and 2018 bear -48.56% on Wave8-ranked S3 pool)",
            ],
            "exit_legs_pruned": [
                "E6_TRAIL_MA60_FLOOR (PRUNE_LEG: lagging panic stop at bottom of shakeouts; pruning lifts IS Calmar +0.44, OOS24 Calmar +0.46, 10Y Calmar +0.40)",
                "PURE_MA20_EXIT / PURE_MA30_EXIT / PURE_MA60_EXIT (huge churn or negative 10Y CAGR)",
            ],
            "execution_and_ks_pruned": [
                "SuperSector <= 2 cap on standalone 5-slot S3 (bans 3rd distinct SW2 leader in dominant rally theme, collapses 10Y to -11.77%)",
                "Daily/Weekly zero-barrier voluntary swap (destroys 80bps 10Y via friction)",
                "14:50 close Mode B (lags 09:25 sweet spot by 1.3-3.3 pp/yr)",
                "KS 8 ratio/accounting rules (KS_01_SEVERE/03/04/05/06/08/12/15 over-veto capex/growth S3 leaders, dragging OOS24 Calmar from 1.67 to 1.39)",
            ],
        },
    }
    return pol, bd, spec


def run_all_and_finalize(cache_dir: Path, out_dir: Path, cutoff_date: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sig_df, apr_exit_set, pool_meta = _run_sub_pool(cache_dir, cutoff_date=cutoff_date)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=cutoff_date)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=cutoff_date)
    rss_store = assert_rss_budget(tag="store_loaded")
    print(f"[W567A] Store & Macro loaded | pool_rows={len(sig_df)} | RSS={rss_store:.1f} MB")

    by_day_raw = wc._build_by_day_candidates(sig_df, store)
    ref_cfg = E6Config(mode="E6_STAGED_V4", max_hold_days=120, one_way_bps=30.0)

    # Parity check against w1 reference
    l_ref, n_ref, _ = run_s3_portfolio_with_e6(
        store, sig_df[["date", "ticker", "score"]],
        cfg=E6Config(mode="E6_STAGED_V4", max_hold_days=180, one_way_bps=30.0),
        max_slots=5, max_sw2_cap=2, config_id="PARITY_CHK",
    )
    l_sim, _, n_sim = wc.simulate_s3_portfolio(
        store, by_day_raw,
        wc.SimPolicy(config_id="PARITY_CHK", e6_cfg=E6Config(mode="E6_STAGED_V4", max_hold_days=180, one_way_bps=30.0), max_slots=5, max_sw2_cap=2),
    )
    parity_diff = float(np.max(np.abs(n_ref["nav"].to_numpy() - n_sim["nav"].to_numpy())))
    assert parity_diff < 1e-12 and len(l_ref) == len(l_sim), f"Parity check failed: {parity_diff}"
    print(f"[W567A] Parity check PASS (nav_max_diff={parity_diff:.2e}, legs={len(l_sim)})")
    del l_ref, n_ref, l_sim, n_sim

    def _run_eval(policy: wc.SimPolicy, group_tag: str, bd=None) -> dict:
        use_bd = by_day_raw if bd is None else bd
        legs, diags, nav = wc.simulate_s3_portfolio(store, use_bd, policy)
        special = policy.entry_mode in ("MODE_C_ALL", "MODE_C_20CM", "MODE_B_CLOSE", "MODE_B_GENTLE")
        return wc.evaluate_ledger(store, legs, diags, nav, csi_ret, policy.config_id, group_tag, has_special_entries=special)

    def _w_vec(mask_bool: np.ndarray, off_val: float = 0.0) -> np.ndarray:
        return np.where(mask_bool, 1.0, off_val).astype(np.float64)

    # =========================================================================
    # ABLATION 1: Macro Golden Window & Bear Valves
    # =========================================================================
    print("[W567A] Running Ablation 1 (Macro & Cooling Valves)...")
    base_pol_kw = dict(e6_cfg=ref_cfg, max_slots=5, max_sw2_cap=1)
    days_res = mdf["gw__days_since_hard_rescue"].fillna(999.0).to_numpy()
    amt250 = mdf["dmp_amt_pct_250d"].fillna(0.5).to_numpy()
    wp3y = mdf["wp10d__net_waterpool_trading_pct_mcap_pct_3y"].fillna(0.5).to_numpy()

    # Exact +/-20% ChiNext MA period neighbors & placebo from causal dmp__chinext_close
    m_chx_full = pd.read_parquet(wc.W1_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet", columns=["date", "dmp__chinext_close"])
    if cutoff_date:
        m_chx_full = m_chx_full[m_chx_full["date"] <= cutoff_date]
    chx_c = m_chx_full.set_index("date").reindex(store.dates_ev)["dmp__chinext_close"].astype(np.float64)
    chx_16_48 = ((chx_c > chx_c.rolling(16, min_periods=12).mean()) & (chx_c > chx_c.rolling(48, min_periods=36).mean())).to_numpy(np.float64)
    chx_24_72 = ((chx_c > chx_c.rolling(24, min_periods=18).mean()) & (chx_c > chx_c.rolling(72, min_periods=54).mean())).to_numpy(np.float64)
    chx_20_60 = _w_vec(mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 0.0)
    chx_placebo = np.roll(chx_20_60, 317)
    del m_chx_full, chx_c

    macro_specs = [
        ("M0_BASELINE", None, "NONE", None, "", ""),
        ("M1a_RESCUE_21_60D_FILTER", _w_vec(mdf["gw__rescue_21_60d"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M1b_RESCUE_21_60D_WEIGHT50", _w_vec(mdf["gw__rescue_21_60d"].fillna(0) > 0.5, 0.5), "NONE", None, "", ""),
        ("M1c_RESCUE_0_60D_FILTER", _w_vec(mdf["gw__rescue_0_60d"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M1d_RESCUE_10_60D_FILTER", _w_vec(mdf["gw__rescue_10_60d"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M1e_RESCUE_17_48D_M20", _w_vec((days_res >= 17) & (days_res <= 48), 0.0), "NONE", None, "", ""),
        ("M1f_RESCUE_25_72D_P20", _w_vec((days_res >= 25) & (days_res <= 72), 0.0), "NONE", None, "", ""),
        ("M1g_RESCUE_21_60D_PLACEBO_INV", _w_vec(mdf["gw__rescue_21_60d"].fillna(0) <= 0.5, 0.0), "NONE", None, "", ""),
        ("M2a_CHINEXT_GT20_GT60_FILTER", chx_20_60, "NONE", None, "", ""),
        ("M2a_CHINEXT_16_48_M20", chx_16_48, "NONE", None, "", ""),
        ("M2a_CHINEXT_24_72_P20", chx_24_72, "NONE", None, "", ""),
        ("M2a_CHINEXT_PLACEBO", chx_placebo, "NONE", None, "", ""),
        ("M2b_CHINEXT_GT20_GT60_SOFT50", _w_vec(mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 0.5), "NONE", None, "", ""),
        ("M2c_CHINEXT_AB60_FILTER", _w_vec(mdf["dmp_chinext_ab60"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M2d_CHINEXT_AB20_FILTER", _w_vec(mdf["dmp_chinext_ab20"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M2e_CSI300_GT20_GT60_FILTER", _w_vec(mdf["gw_w8_csi300_gt20_gt60"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M2f_CSI300_AB60_FILTER", _w_vec(mdf["dmp_csi300_ab60"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M2g_CSI1000_GT20_GT60_FILTER", _w_vec(mdf["gw_w8_csi1000_gt20_gt60"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M2h_CSI1000_AB60_FILTER", _w_vec(mdf["dmp_csi1000_ab60"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M2i_ANY2IDX_AB60_SOFT50", _w_vec(mdf["dmp_n_idx_ab60"].fillna(0) >= 2.0, 0.5), "NONE", None, "", ""),
        ("M3a_AMT250_30_70_FILTER", _w_vec(mdf["gw__amt250_sweet_30_70"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M3b_AMT250_30_70_SOFT50", _w_vec(mdf["gw__amt250_sweet_30_70"].fillna(0) > 0.5, 0.5), "NONE", None, "", ""),
        ("M3c_AMT250_24_84_WIDE_M20", _w_vec((amt250 >= 0.24) & (amt250 <= 0.84), 0.0), "NONE", None, "", ""),
        ("M3d_AMT250_36_56_NARROW_P20", _w_vec((amt250 >= 0.36) & (amt250 <= 0.56), 0.0), "NONE", None, "", ""),
        ("M3e_AMT250_30_85_FILTER", _w_vec(mdf["gw__amt250_sweet_30_85"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M3f_AMT250_GE25_COLD_CUT", _w_vec(amt250 >= 0.25, 0.0), "NONE", None, "", ""),
        ("M3g_AMT250_LE85_HOT_CUT", _w_vec(amt250 <= 0.85, 0.0), "NONE", None, "", ""),
        ("M3h_AMT750_30_70_FILTER", _w_vec(mdf["gw__amt750_sweet_30_70"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M4a_WP10D_PCT3Y_GE50", _w_vec(wp3y >= 0.50, 0.0), "NONE", None, "", ""),
        ("M4b_WP10D_PCT3Y_GE40_M20", _w_vec(wp3y >= 0.40, 0.0), "NONE", None, "", ""),
        ("M4c_WP10D_PCT3Y_GE60_P20", _w_vec(wp3y >= 0.60, 0.0), "NONE", None, "", ""),
        ("M4d_WP10D_PCT3Y_SOFT50", _w_vec(wp3y >= 0.50, 0.5), "NONE", None, "", ""),
        ("M4e_RD029_DYN_EXIT_FILTER", _w_vec(mdf["rd029__S2_4Gate_DynExit_w"].fillna(0) >= 0.5, 0.0), "NONE", None, "", ""),
        ("M4f_RD029_S3A_ESC_FILTER", _w_vec(mdf["rd029__S3a_HoldETF_PolicyEscape_w"].fillna(0) >= 0.5, 0.0), "NONE", None, "", ""),
        ("M4g_W8_GOLDEN_WINDOW", _w_vec(mdf["gw_w8_golden_window"].fillna(0) > 0.5, 0.0), "NONE", None, "", ""),
        ("M5a_W10A_VALVE_ENTRY_ONLY", valves["std"], "NONE", None, "", ""),
        ("M5b_W10A_VALVE_FORCE_EXIT_ALL", valves["std"], "TIER0_ALL", None, "", ""),
        ("M5c_W10A_VALVE_FORCE_WEAK25", valves["std"], "TIER0_NONLOCKED_25", None, "", ""),
        ("M5d_W10A_VALVE_TIGHT_P20", valves["tight"], "NONE", None, "", ""),
        ("M5e_W10A_VALVE_LOOSE_M20", valves["loose"], "NONE", None, "", ""),
        ("M5f_W10A_VALVE_WEAK25_TIGHT_P20", valves["tight"], "TIER0_NONLOCKED_25", None, "", ""),
        ("M5g_W10A_VALVE_WEAK25_LOOSE_M20", valves["loose"], "TIER0_NONLOCKED_25", None, "", ""),
        ("M5h_W10A_VALVE_PLACEBO", valves["placebo"], "NONE", None, "", ""),
        ("M5i_W10A_VALVE_PLACEBO_WEAK25", valves["placebo"], "TIER0_NONLOCKED_25", None, "", ""),
        ("M6a_APR_GUILLOTINE_VETO", None, "NONE", None, "apr_trap_std", ""),
        ("M6b_APR_VETO_AND_FORCE_EXIT", None, "NONE", apr_exit_set, "apr_trap_std", ""),
        ("M6c_APR_VETO_TIGHT_M20", None, "NONE", None, "apr_trap_tight", ""),
        ("M6d_APR_VETO_LOOSE_P20", None, "NONE", None, "apr_trap_loose", ""),
        ("M6e_OCT_ANCHOR_VETO", None, "NONE", None, "", "oct_trap_std"),
        ("M6f_APR_PLUS_OCT_VETO", None, "NONE", None, "apr_trap_std", "oct_trap_std"),
        ("M6g_APR_OCT_HALVE_50", _w_vec(~pd.Series(store.dates_ev.astype(str)).str.slice(5, 10).apply(lambda s: ("03-25" <= s <= "04-30") or ("10-10" <= s <= "11-10")).to_numpy(), 0.5), "NONE", None, "", ""),
        ("M6h_MAY_PLACEBO_VETO", None, "NONE", None, "may_placebo_trap", ""),
    ]

    m_rows: list[dict] = []
    bd_cache: dict[tuple[str, str], dict] = {("", ""): by_day_raw}
    for cid, wvec, vf_mode, apr_s, av_col, ov_col in macro_specs:
        key = (av_col, ov_col)
        if key not in bd_cache:
            bd_cache[key] = wc._build_by_day_candidates(sig_df, store, apr_veto_col=av_col, oct_veto_col=ov_col)
        pol = wc.SimPolicy(
            config_id=cid, entry_weight_vec=wvec, valve_force_exit_mode=vf_mode,
            apr_force_exit_set=apr_s, **base_pol_kw,
        )
        m_rows.append(_run_eval(pol, "AB1_MACRO", bd=bd_cache[key]))
    bd_cache.clear()
    gc.collect()

    m_by_id = {r["config_id"]: r for r in m_rows}
    m_base = m_by_id["M0_BASELINE"]
    neigh_map = {
        "M1a_RESCUE_21_60D_FILTER": ["M1e_RESCUE_17_48D_M20", "M1f_RESCUE_25_72D_P20"],
        "M2a_CHINEXT_GT20_GT60_FILTER": ["M2a_CHINEXT_16_48_M20", "M2a_CHINEXT_24_72_P20"],
        "M3a_AMT250_30_70_FILTER": ["M3c_AMT250_24_84_WIDE_M20", "M3d_AMT250_36_56_NARROW_P20"],
        "M4a_WP10D_PCT3Y_GE50": ["M4b_WP10D_PCT3Y_GE40_M20", "M4c_WP10D_PCT3Y_GE60_P20"],
        "M5a_W10A_VALVE_ENTRY_ONLY": ["M5d_W10A_VALVE_TIGHT_P20", "M5e_W10A_VALVE_LOOSE_M20"],
        "M5c_W10A_VALVE_FORCE_WEAK25": ["M5f_W10A_VALVE_WEAK25_TIGHT_P20", "M5g_W10A_VALVE_WEAK25_LOOSE_M20"],
        "M6a_APR_GUILLOTINE_VETO": ["M6c_APR_VETO_TIGHT_M20", "M6d_APR_VETO_LOOSE_P20"],
    }
    for r in m_rows:
        nids = neigh_map.get(r["config_id"], [])
        nrows = [m_by_id[k] for k in nids if k in m_by_id]
        verd, ret_p = _tag_macro_verdict(r, m_base, nrows)
        r["plateau_ret_pct"] = ret_p
        r["verdict"] = verd
    pd.DataFrame(m_rows).to_csv(out_dir / "w567a_macro_ablation.csv", index=False)

    # =========================================================================
    # ABLATION 2: Exit Grid + E6 LOO (Unconditional AND inside ChiNext M2a Gate)
    # =========================================================================
    print("[W567A] Running Ablation 2 (Exit Grid & E6 LOO)...")
    e_rows: list[dict] = []
    for h in (40, 60, 90, 120):
        e_rows.append(_run_eval(wc.SimPolicy(config_id=f"E0_FIXED_H{h}", exit_style="E0", e6_cfg=E6Config(mode="E0_FIXED_HOLD", max_hold_days=h), max_slots=5, max_sw2_cap=1), "AB2_HORIZON"))
    for ma_st in ("PURE_MA20", "PURE_MA30", "PURE_MA60"):
        e_rows.append(_run_eval(wc.SimPolicy(config_id=f"{ma_st}_H180", exit_style=ma_st, e6_cfg=E6Config(mode="E6_STAGED_V4", max_hold_days=180), max_slots=5, max_sw2_cap=1), "AB2_MA_CTRL"))
    for h in (40, 60, 90, 120, 180):
        e_rows.append(_run_eval(wc.SimPolicy(config_id=f"E6_FULL_H{h}", exit_style="E6", e6_cfg=E6Config(mode="E6_STAGED_V4", max_hold_days=h), max_slots=5, max_sw2_cap=1), "AB2_HORIZON"))

    loo_specs = [
        ("E6_LOO_NO_EARLY_STOP", E6Config(max_hold_days=120, enable_early_stop=False), False, False),
        ("E6_ES_10PCT_M20", E6Config(max_hold_days=120, early_stop_pct=0.10), False, False),
        ("E6_ES_15PCT_P20", E6Config(max_hold_days=120, early_stop_pct=0.15), False, False),
        ("E6_LOO_NO_STAGED_TRIM", E6Config(max_hold_days=120, enable_staged_trim=False), False, False),
        ("E6_TRIM_32PCT_M20", E6Config(max_hold_days=120, trim_gain_thresh=0.32), False, False),
        ("E6_TRIM_48PCT_P20", E6Config(max_hold_days=120, trim_gain_thresh=0.48), False, False),
        ("E6_TRIM_WITH_XQP95", E6Config(max_hold_days=120, enable_xq_p95_trim=True), False, False),
        ("E6_LOO_NO_MA60_FLOOR", E6Config(max_hold_days=120, enable_ma60_floor=False), False, False),
        ("E6_LOO_NO_HEAVY_MA30", E6Config(max_hold_days=120, enable_heavy_ma30=False), False, False),
        ("E6_LOO_NO_SHIELD_ENGINE", E6Config(max_hold_days=120, enable_washout_shield=False), False, False),
        ("E6_LOO_NO_SHIELD_MA30", E6Config(max_hold_days=120, enable_washout_shield=False), True, False),
        ("E6_LOO_NO_SHIELD_MA20", E6Config(max_hold_days=120, enable_washout_shield=False), False, True),
        ("E6_LOO_NO_FUND_CRACKS", E6Config(max_hold_days=120, enable_fund_cracks=False), False, False),
        ("E6_LOO_NO_PM_CUT", E6Config(max_hold_days=120, enable_pm_cut=False), False, False),
        ("E6_LOO_NO_TERMINAL_ALL", E6Config(max_hold_days=120, enable_terminal_exits=False), False, False),
    ]
    for cid, ec, ex_m30, ex_m20 in loo_specs:
        e_rows.append(_run_eval(wc.SimPolicy(config_id=cid, exit_style="E6", e6_cfg=ec, exit_on_any_ma30=ex_m30, exit_on_any_ma20=ex_m20, max_slots=5, max_sw2_cap=1), "AB2_E6_LOO"))

    # Also test E6_NOMA60 Horizon Grid & LOO inside M2a ChiNext gate
    m2a_ctx_specs = [
        ("M2a_E6_FULL_H120_SWEET", E6Config(max_hold_days=120), "OPEN_SWEET"),
        ("M2a_NOMA60_H60_SWEET", E6Config(max_hold_days=60, enable_ma60_floor=False), "OPEN_SWEET"),
        ("M2a_NOMA60_H90_SWEET", E6Config(max_hold_days=90, enable_ma60_floor=False), "OPEN_SWEET"),
        ("M2a_NOMA60_H120_SWEET", E6Config(max_hold_days=120, enable_ma60_floor=False), "OPEN_SWEET"),
        ("M2a_NOMA60_H180_SWEET", E6Config(max_hold_days=180, enable_ma60_floor=False), "OPEN_SWEET"),
        ("M2a_NOMA60_LOO_NO_EARLY_STOP", E6Config(max_hold_days=120, enable_ma60_floor=False, enable_early_stop=False), "OPEN_SWEET"),
        ("M2a_NOMA60_LOO_NO_STAGED_TRIM", E6Config(max_hold_days=120, enable_ma60_floor=False, enable_staged_trim=False), "OPEN_SWEET"),
        ("M2a_NOMA60_LOO_NO_FUND_CRACKS", E6Config(max_hold_days=120, enable_ma60_floor=False, enable_fund_cracks=False), "OPEN_SWEET"),
        ("M2a_NOMA60_LOO_NO_HEAVY_MA30", E6Config(max_hold_days=120, enable_ma60_floor=False, enable_heavy_ma30=False), "OPEN_SWEET"),
    ]
    for cid, ec, em in m2a_ctx_specs:
        e_rows.append(_run_eval(wc.SimPolicy(config_id=cid, exit_style="E6", e6_cfg=ec, entry_mode=em, entry_weight_vec=chx_20_60, max_slots=5, max_sw2_cap=1), "AB2_M2A_LOO"))

    e_by_id = {r["config_id"]: r for r in e_rows}
    e_full = e_by_id["E6_FULL_H120"]
    e_m2a_ref = e_by_id["M2a_NOMA60_H120_SWEET"]
    for r in e_rows:
        ref = e_m2a_ref if r["group"] == "AB2_M2A_LOO" else e_full
        r["delta_oos_calmar_vs_full"] = round(r["oos24_calmar"] - ref["oos24_calmar"], 3)
        r["delta_sell_fly_pp"] = round(r["sell_fly_60d_pct"] - ref["sell_fly_60d_pct"], 2)
        if r["group"] == "AB2_E6_LOO" and r["config_id"].startswith("E6_LOO_"):
            drop_helps_oos = (r["oos24_calmar"] > e_full["oos24_calmar"] + 0.01) and (r["bps80_oos24_ex"] > e_full["bps80_oos24_ex"])
            drop_hurts_is = (r["is_calmar"] < e_full["is_calmar"] - 0.01)
            r["verdict"] = "PRUNE_LEG" if (drop_helps_oos and not drop_hurts_is) else "KEEP_LEG"
        elif r["group"] == "AB2_M2A_LOO" and "_LOO_" in r["config_id"]:
            r["verdict"] = "PRUNE_LEG" if (r["oos24_calmar"] > e_m2a_ref["oos24_calmar"] + 0.01 and r["is_calmar"] >= e_m2a_ref["is_calmar"] - 0.01) else "KEEP_LEG"
        else:
            r["verdict"] = "PRUNE_LEG" if r["config_id"] == "M2a_E6_FULL_H120_SWEET" else "REFERENCE"

    pd.DataFrame(e_rows).to_csv(out_dir / "w567a_exit_loo_grid.csv", index=False)

    # =========================================================================
    # ABLATION 3: Entry Microstructure + Slots/Caps/Anti-Churning + KillSwitch
    # =========================================================================
    print("[W567A] Running Ablation 3 (Entry Microstructure, Slots/Caps/Swaps & KillSwitch)...")
    a3_rows: list[dict] = []

    entry_specs = [
        ("ENT_0_OPEN_RAW", "OPEN_RAW", -0.02, 0.02, 0.04, 0.01),
        ("ENT_1_SWEET_W10B_2_4", "OPEN_SWEET", -0.02, 0.02, 0.04, 0.01),
        ("ENT_2_SWEET_W1_3_4", "OPEN_SWEET", -0.02, 0.03, 0.04, 0.01),
        ("ENT_3_SWEET_TIGHT_M20", "OPEN_SWEET", -0.016, 0.016, 0.032, 0.01),
        ("ENT_4_SWEET_LOOSE_P20", "OPEN_SWEET", -0.024, 0.024, 0.048, 0.01),
        ("ENT_5_MODE_C_ALL_Y1", "MODE_C_ALL", -0.02, 0.02, 0.04, 0.01),
        ("ENT_6_MODE_C_ALL_Y2", "MODE_C_ALL", -0.02, 0.02, 0.04, 0.02),
        ("ENT_7_MODE_C_20CM_Y1", "MODE_C_20CM", -0.02, 0.02, 0.04, 0.01),
        ("ENT_8_MODE_B_CLOSE", "MODE_B_CLOSE", -0.02, 0.02, 0.04, 0.01),
        ("ENT_9_MODE_B_GENTLE", "MODE_B_GENTLE", -0.02, 0.02, 0.04, 0.01),
    ]
    for cid, em, slo, sh10, sh20, mcy in entry_specs:
        a3_rows.append(_run_eval(wc.SimPolicy(
            config_id=cid, e6_cfg=ref_cfg, max_slots=5, max_sw2_cap=1,
            entry_mode=em, sweet_lo=slo, sweet_hi_10cm=sh10, sweet_hi_20cm=sh20, mode_c_dip_y=mcy,
        ), "AB3_ENTRY"))

    slot_cap_specs = [
        ("SLOT_1_UNCAPPED", 1, 0, 0),
        ("SLOT_2_UNCAPPED", 2, 0, 0),
        ("SLOT_3_UNCAPPED", 3, 0, 0),
        ("SLOT_3_SW2_1_SS_2", 3, 1, 2),
        ("SLOT_5_UNCAPPED", 5, 0, 0),
        ("SLOT_5_SW2_2", 5, 2, 0),
        ("SLOT_5_SW2_1", 5, 1, 0),
        ("SLOT_5_SW2_1_SS_2", 5, 1, 2),
    ]
    for cid, ns, sw2c, supc in slot_cap_specs:
        a3_rows.append(_run_eval(wc.SimPolicy(
            config_id=cid, e6_cfg=ref_cfg, max_slots=ns, max_sw2_cap=sw2c, max_super_cap=supc,
        ), "AB3_SLOTS_CAPS"))

    swap_specs = [
        ("SWAP_NONE_LOCK_ALL", "NONE", 0.0, 999.0),
        ("SWAP_DAILY_ZERO", "DAILY", 0.0, 999.0),
        ("SWAP_WEEKLY_ZERO", "WEEKLY", 0.0, 999.0),
        ("SWAP_WEEKLY_B30_NOLOCK", "WEEKLY", 0.30, 999.0),
        ("SWAP_WEEKLY_B30_LOCK25", "WEEKLY", 0.30, 0.25),
        ("SWAP_WEEKLY_B30_LOCK20_M20", "WEEKLY", 0.30, 0.20),
        ("SWAP_WEEKLY_B30_LOCK30_P20", "WEEKLY", 0.30, 0.30),
    ]
    for cid, sm, sb, slg in swap_specs:
        a3_rows.append(_run_eval(wc.SimPolicy(
            config_id=cid, e6_cfg=ref_cfg, max_slots=5, max_sw2_cap=1,
            swap_mode=sm, swap_barrier_pts=sb, swap_lock_gain=slg,
        ), "AB3_ANTI_CHURN"))

    bd_ks_full = wc._build_by_day_candidates(sig_df, store, ks_mode="FULL_PIT")
    bd_ks_hyg = wc._build_by_day_candidates(sig_df, store, apr_veto_col="ks_hygiene_4")
    ec_nm = E6Config(max_hold_days=120, enable_ma60_floor=False)
    for cid, bd_use, ec_u, wv, em, sw2c, supc, slo, s10, s20, swm in [
        ("KS_OFF_SW2_1", by_day_raw, ref_cfg, None, "OPEN_RAW", 1, 0, -0.02, 0.02, 0.04, "NONE"),
        ("KS_ON_FULL_PIT_SW2_1", bd_ks_full, ref_cfg, None, "OPEN_RAW", 1, 0, -0.02, 0.02, 0.04, "NONE"),
        ("KS_ON_HYGIENE4_SW2_1", bd_ks_hyg, ref_cfg, None, "OPEN_RAW", 1, 0, -0.02, 0.02, 0.04, "NONE"),
        ("KS_OFF_SW2_2", by_day_raw, ref_cfg, None, "OPEN_RAW", 2, 0, -0.02, 0.02, 0.04, "NONE"),
        ("KS_ON_FULL_PIT_SW2_2", bd_ks_full, ref_cfg, None, "OPEN_RAW", 2, 0, -0.02, 0.02, 0.04, "NONE"),
        # Inside M2a_NOMA60_H120 context
        ("M2a_NOMA60_SWEET_KS0", by_day_raw, ec_nm, chx_20_60, "OPEN_SWEET", 1, 0, -0.02, 0.02, 0.04, "NONE"),
        ("M2a_NOMA60_SWEET_KS12", bd_ks_full, ec_nm, chx_20_60, "OPEN_SWEET", 1, 0, -0.02, 0.02, 0.04, "NONE"),
        ("M2a_NOMA60_SWEET_KSHYG4", bd_ks_hyg, ec_nm, chx_20_60, "OPEN_SWEET", 1, 0, -0.02, 0.02, 0.04, "NONE"),
        ("M2a_NOMA60_SWEET_M20_TIGHT", by_day_raw, ec_nm, chx_20_60, "OPEN_SWEET", 1, 0, -0.016, 0.016, 0.032, "NONE"),
        ("M2a_NOMA60_SWEET_P20_LOOSE", by_day_raw, ec_nm, chx_20_60, "OPEN_SWEET", 1, 0, -0.024, 0.024, 0.048, "NONE"),
        ("M2a_NOMA60_SWEET_MODEC20", by_day_raw, ec_nm, chx_20_60, "MODE_C_20CM", 1, 0, -0.02, 0.02, 0.04, "NONE"),
        ("M2a_NOMA60_SWEET_SWAP_D0", by_day_raw, ec_nm, chx_20_60, "OPEN_SWEET", 1, 0, -0.02, 0.02, 0.04, "DAILY"),
        ("M2a_NOMA60_SWEET_SWAP_W0", by_day_raw, ec_nm, chx_20_60, "OPEN_SWEET", 1, 0, -0.02, 0.02, 0.04, "WEEKLY"),
        ("M2a_NOMA60_SWEET_SS2_CAP", by_day_raw, ec_nm, chx_20_60, "OPEN_SWEET", 1, 2, -0.02, 0.02, 0.04, "NONE"),
    ]:
        a3_rows.append(_run_eval(wc.SimPolicy(
            config_id=cid, e6_cfg=ec_u, entry_weight_vec=wv, entry_mode=em,
            max_slots=5, max_sw2_cap=sw2c, max_super_cap=supc,
            sweet_lo=slo, sweet_hi_10cm=s10, sweet_hi_20cm=s20, swap_mode=swm,
        ), "AB3_INTERACTION" if cid.startswith("M2a_") else "AB3_KILLSWITCH", bd=bd_use))

    del bd_ks_full, bd_ks_hyg
    gc.collect()
    bd_ks_fund = wc._build_by_day_candidates(sig_df, store, ks_mode="FUND_ONLY")
    a3_rows.append(_run_eval(wc.SimPolicy(
        config_id="KS_ON_FUND_ONLY_SW2_1", e6_cfg=ref_cfg, max_slots=5, max_sw2_cap=1,
    ), "AB3_KILLSWITCH", bd=bd_ks_fund))
    del bd_ks_fund
    gc.collect()

    pd.DataFrame(a3_rows).to_csv(out_dir / "w567a_entry_slot_ks_ablation.csv", index=False)

    # =========================================================================
    # STEP 7: Build & Export Recommended Skeleton + Baseline Ledgers
    # =========================================================================
    print("[W567A] Running & Exporting S3_W567A_RECOMMENDED_SKELETON vs Baseline...")
    pol_rec, bd_rec, rec_spec = _build_recommended_policy(store, mdf, valves, sig_df)
    l_rec, d_rec, n_rec = wc.simulate_s3_portfolio(store, bd_rec, pol_rec)
    rec_metrics = wc.evaluate_ledger(store, l_rec, d_rec, n_rec, csi_ret, pol_rec.config_id, "FINAL")

    pol_base = wc.SimPolicy(config_id="S3_W567A_BASE_E6_H120", e6_cfg=ref_cfg, max_slots=5, max_sw2_cap=1)
    l_base, d_base, n_base = wc.simulate_s3_portfolio(store, by_day_raw, pol_base)
    base_metrics = wc.evaluate_ledger(store, l_base, d_base, n_base, csi_ret, pol_base.config_id, "FINAL")

    rec_trades_csv = out_dir / "s3_w567a_recommended_trades.csv"
    rec_nav_csv = out_dir / "s3_w567a_recommended_nav.csv"
    base_trades_csv = out_dir / "s3_w567a_baseline_trades.csv"
    base_nav_csv = out_dir / "s3_w567a_baseline_nav.csv"
    l_rec.to_csv(rec_trades_csv, index=False)
    n_rec.to_csv(rec_nav_csv, index=False)
    l_base.to_csv(base_trades_csv, index=False)
    n_base.to_csv(base_nav_csv, index=False)

    rec_spec["baseline_metrics"] = base_metrics
    rec_spec["recommended_metrics"] = rec_metrics
    (out_dir / "w567a_recommended_skeleton.json").write_text(json.dumps(rec_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    rss_main_peak = assert_rss_budget(tag="main_sim_done")
    print(
        f"[W567A] Skeleton Built | BASE 10Y={base_metrics['y10_cagr']}% OOS24={base_metrics['oos24_cagr']}% | "
        f"REC 10Y={rec_metrics['y10_cagr']}% IS={rec_metrics['is_cagr']}% (Calmar {rec_metrics['is_calmar']}) "
        f"OOS24={rec_metrics['oos24_cagr']}% (Calmar {rec_metrics['oos24_calmar']}) | Main RSS={rss_main_peak:.1f} MB"
    )

    # Free ALL big arrays before isolated subprocess checks
    del store, sig_df, mdf, by_day_raw, bd_rec, l_rec, d_rec, n_rec, l_base, d_base, n_base
    pa.default_memory_pool().release_unused()
    gc.collect()

    # =========================================================================
    # STEP 8: Isolated 2024-12-31 Physical Hard Truncation Proof
    # =========================================================================
    print(f"[W567A] Launching isolated 2024-12-31 hard-truncation proof...")
    with tempfile.TemporaryDirectory(prefix="s3_w567a_trunc_") as tmp_s:
        tmp_dir = Path(tmp_s)
        t_cmd = [
            "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
            "--trunc-worker", "--cutoff-date", TRUNC_CUTOFF, "--out-dir", str(tmp_dir),
        ]
        t_proc = subprocess.run(t_cmd, env=_sub_env(), capture_output=True, text=True)
        if t_proc.returncode != 0:
            raise RuntimeError(f"trunc-worker failed:\n{t_proc.stdout}\n{t_proc.stderr}")
        if t_proc.stdout.strip():
            print(t_proc.stdout.strip())

        tf = pd.read_csv(rec_trades_csv)
        tc = pd.read_csv(tmp_dir / "trunc_recommended_trades.csv")
        nf = pd.read_csv(rec_nav_csv)
        nc = pd.read_csv(tmp_dir / "trunc_recommended_nav.csv")
        t_meta = json.loads((tmp_dir / "trunc_worker_meta.json").read_text(encoding="utf-8"))

    nf_pre = nf[nf["date"] < TRUNC_CUTOFF].sort_values("date").reset_index(drop=True)
    nc_pre = nc[nc["date"] < TRUNC_CUTOFF].sort_values("date").reset_index(drop=True)
    assert list(nf_pre["date"]) == list(nc_pre["date"]), "Trunc NAV date mismatch"
    nav_diff = float(np.max(np.abs(nf_pre["nav"].to_numpy(np.float64) - nc_pre["nav"].to_numpy(np.float64))))
    ret_diff = float(np.max(np.abs(nf_pre["ret"].to_numpy(np.float64) - nc_pre["ret"].to_numpy(np.float64))))

    tf_comp = tf[tf["exit_date"] < TRUNC_CUTOFF].sort_values(["entry_date", "ticker", "leg_type", "exit_date"]).reset_index(drop=True)
    tc_comp = tc[tc["exit_date"] < TRUNC_CUTOFF].sort_values(["entry_date", "ticker", "leg_type", "exit_date"]).reset_index(drop=True)
    trade_mm = 0
    if len(tf_comp) != len(tc_comp):
        trade_mm += abs(len(tf_comp) - len(tc_comp))
    else:
        for col in ["signal_date", "entry_date", "exit_date", "ticker", "leg_type", "reason"]:
            trade_mm += int((tf_comp[col].astype(str) != tc_comp[col].astype(str)).sum())
        for col in ["alloc_frac", "ret", "entry_px", "exit_px"]:
            d = np.abs(tf_comp[col].to_numpy(np.float64) - tc_comp[col].to_numpy(np.float64))
            trade_mm += int((d > 1e-12).sum())

    tf_ent = tf[tf["entry_date"] <= TRUNC_CUTOFF][["signal_date", "entry_date", "ticker", "leg_type"]].drop_duplicates(["signal_date", "entry_date", "ticker"]).sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    tc_ent = tc[tc["entry_date"] <= TRUNC_CUTOFF][["signal_date", "entry_date", "ticker", "leg_type"]].drop_duplicates(["signal_date", "entry_date", "ticker"]).sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    entry_mm = 0 if tf_ent.equals(tc_ent) else 1
    max_abs_diff = max(nav_diff, ret_diff)
    zero_leak = (max_abs_diff == 0.0) and (trade_mm == 0) and (entry_mm == 0)

    trunc_proof = {
        "cutoff_date": TRUNC_CUTOFF,
        "config_id": pol_rec.config_id,
        "status": "PASS_ZERO_LEAKAGE" if zero_leak else "FAIL_LEAKAGE_DETECTED",
        "max_abs_diff": max_abs_diff,
        "nav_max_abs_diff": nav_diff,
        "ret_max_abs_diff": ret_diff,
        "trade_mismatches": int(trade_mm),
        "entry_mismatches": int(entry_mm),
        "completed_legs_compared": int(len(tc_comp)),
        "entries_compared": int(len(tc_ent)),
        "trunc_worker_peak_rss_mb": t_meta.get("trunc_worker_peak_rss_mb"),
        "trunc_pool_worker_peak_rss_mb": t_meta.get("pool_worker_peak_rss_mb"),
    }
    trunc_json_path = out_dir / "trunc_20241231_proof_s3_w567a.json"
    trunc_json_path.write_text(json.dumps(trunc_proof, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TruncProof] status={trunc_proof['status']} | max_abs_diff={max_abs_diff} | trade_mm={trade_mm} | entry_mm={entry_mm}")
    assert zero_leak, f"2024-12-31 zero leakage proof failed: {trunc_proof}"

    # =========================================================================
    # STEP 9: 9-Gate Red-Team Gatekeeper on Recommended Skeleton & Baseline
    # =========================================================================
    rt_dir = out_dir / "redteam_audit"
    rt_dir.mkdir(parents=True, exist_ok=True)
    gk_script = W1_OUT_DIR / "s3_final_redteam_gatekeeper.py"
    gk_reports = {}
    for cid, t_csv, n_csv, t_prf in [
        ("S3_W567A_RECOMMENDED_SKELETON", rec_trades_csv, rec_nav_csv, trunc_json_path),
        ("S3_W567A_BASE_E6_H120", base_trades_csv, base_nav_csv, None),
    ]:
        g_cmd = [
            "nice", "-n", "10", sys.executable, str(gk_script),
            "--trades-csv", str(t_csv),
            "--nav-csv", str(n_csv),
            "--out-dir", str(rt_dir),
            "--config-id", cid,
        ]
        if t_prf is not None:
            g_cmd.extend(["--trunc-proof", str(t_prf)])
        g_proc = subprocess.run(g_cmd, cwd=str(W1_OUT_DIR), env=_sub_env(), capture_output=True, text=True)
        if g_proc.returncode != 0:
            raise RuntimeError(f"Gatekeeper failed for {cid}:\n{g_proc.stdout}\n{g_proc.stderr}")
        if g_proc.stdout.strip():
            print(g_proc.stdout.strip())
        gk_reports[cid] = json.loads((rt_dir / f"{cid}_redteam_gatekeeper.json").read_text(encoding="utf-8"))

    run_summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "pool_worker_peak_rss_mb": pool_meta.get("pool_worker_peak_rss_mb"),
        "main_peak_rss_mb": round(rss_main_peak, 1),
        "trunc_worker_peak_rss_mb": trunc_proof.get("trunc_worker_peak_rss_mb"),
        "gatekeeper_rec_peak_rss_mb": gk_reports["S3_W567A_RECOMMENDED_SKELETON"].get("peak_rss_mb"),
        "max_peak_rss_mb": max(
            float(pool_meta.get("pool_worker_peak_rss_mb", 0.0)),
            float(rss_main_peak),
            float(trunc_proof.get("trunc_worker_peak_rss_mb") or 0.0),
            float(gk_reports["S3_W567A_RECOMMENDED_SKELETON"].get("peak_rss_mb") or 0.0),
        ),
        "parity_nav_max_diff": parity_diff,
        "trunc_20241231_proof": trunc_proof,
        "gatekeeper_summary": {
            cid: {
                "n_gates_passed": rep["n_gates_passed"],
                "all_infra_gates_passed": rep["all_infra_gates_passed"],
                "all_strategy_gates_passed": rep["all_strategy_gates_passed"],
                "g9_verdict": rep["gates"]["G9_V4_UNIVERSAL_DOUBLE_AUDIT"]["overall_verdict"],
            }
            for cid, rep in gk_reports.items()
        },
    }
    (out_dir / "w567a_run_summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[W567A] ALL COMPLETE in {run_summary['elapsed_sec']}s | Max RSS across all processes={run_summary['max_peak_rss_mb']} MB")
    return run_summary


def _trunc_worker_main(cutoff_date: str, out_dir: Path) -> None:
    """Isolated subprocess re-running pool+KS+macro+recommended skeleton strictly <= cutoff_date."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_t = out_dir / "_cache_trunc"
    sig_df, _, pool_meta = _run_sub_pool(cache_t, cutoff_date=cutoff_date)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=cutoff_date)
    mdf, _, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=cutoff_date)
    pol_rec, bd_rec, _ = _build_recommended_policy(store, mdf, valves, sig_df)
    l_rec, _, n_rec = wc.simulate_s3_portfolio(store, bd_rec, pol_rec)
    l_rec.to_csv(out_dir / "trunc_recommended_trades.csv", index=False)
    n_rec.to_csv(out_dir / "trunc_recommended_nav.csv", index=False)
    rss = assert_rss_budget(tag="trunc_worker_done")
    (out_dir / "trunc_worker_meta.json").write_text(json.dumps({
        "cutoff_date": cutoff_date,
        "trunc_worker_peak_rss_mb": round(rss, 1),
        "pool_worker_peak_rss_mb": pool_meta.get("pool_worker_peak_rss_mb"),
        "n_legs": int(len(l_rec)),
    }, indent=2), encoding="utf-8")
    print(f"[TruncWorker] cutoff={cutoff_date} | legs={len(l_rec)} | RSS={rss:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description="InstBeta V4 S3 W567A Grid & Skeleton Validation")
    ap.add_argument("--phase", choices=["all"], default="all")
    ap.add_argument("--pool-worker", action="store_true")
    ap.add_argument("--trunc-worker", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=wc.W567A_DIR / "_cache")
    ap.add_argument("--out-dir", type=Path, default=wc.W567A_DIR)
    ap.add_argument("--cutoff-date", type=str, default=None)
    args = ap.parse_args()

    if args.pool_worker:
        _pool_worker_main(args.cache_dir, args.cutoff_date)
    elif args.trunc_worker:
        assert args.cutoff_date, "--cutoff-date required for --trunc-worker"
        _trunc_worker_main(args.cutoff_date, args.out_dir)
    else:
        run_all_and_finalize(args.cache_dir, args.out_dir, cutoff_date=args.cutoff_date)


if __name__ == "__main__":
    main()
