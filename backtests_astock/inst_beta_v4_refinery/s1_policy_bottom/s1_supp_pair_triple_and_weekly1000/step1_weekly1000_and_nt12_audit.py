#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_weekly1000_and_nt12_audit.py
InstBeta V4 S1 Supplement — Workstream 1:
  1. Exhaustive audit of `master_weekly_1000factors_pit.parquet` (1,116 x 1,136 cols):
     - Explicitly purges all `tgt_*`, `fwd_*`, `y_*` future label cols (zero leakage!).
     - Strictly aligns weekly values using `entry_date.notna() & (entry_date <= T)` onto daily S1 dates.
     - Evaluates ALL 1,107 legal PIT columns separately in:
         (a) Macro/Weekly IS (2005-2023) vs OOS (2024-2026) fwd_20d / fwd_60d IC & stress-week trap filter;
         (b) S1 Strategy 1 signal dates (IS 2016-2023 vs OOS 2024-2026): ability to separate True Policy Bottoms
             from 2026 Oct-Nov continuous fake-bottom traps (`2026-10-09`, `2026-11-04`, `2026-11-19`)!
     -> Outputs `weekly1000_policy_audit.csv`.
  2. Full coverage & signal audit of `nt_12_pure_ledger.csv` (F145..F156 reconstructed from `etf_national_team_daily.parquet`
     + `etf21_to_20261124.parquet` + `daily_market_panel_v2_latest.parquet` + `nt_official_events.json` + Pillar 5 casebook)
     vs `Ladder_S1_F616` (`S1_EOD_ge60_causal | F6_16`) + `ClusterRelay_Win5`.
  3. Polymarket 4-track (`polymarket_4track_backtest_audit.json` + V2 tool3) OOS verification summary.
     -> Outputs `nt12_and_polymarket_audit.json`.

ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"
OUT_DIR = S1_DIR / "s1_supp_pair_triple_and_weekly1000"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
WEEKLY_CAT = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/factor_catalog.json"
NT12_CSV = ROOT / "output/csrc_policy_100factors_20261114/national_team/nt_12_pure_ledger.csv"
NT_DAILY_PARQ = ROOT / "output/csrc_policy_100factors_20261114/national_team/etf_national_team_daily.parquet"
NT_ETF21_PARQ = ROOT / "output/csrc_policy_100factors_20261114/national_team/v3_cache/etf21_to_20261124.parquet"
NT_OFF_JSON = ROOT / "output/csrc_policy_100factors_20261114/national_team/nt_official_events.json"
PILLAR5_JSON = ROOT / "output/china_policy_macro_rd027_20261125/data_pillars/pillar5_25_inflections_casebook.json"
PM_DP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
PM_AUDIT_JSON = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/polymarket_4track_backtest_audit.json"
PM_V2_AUDIT = ROOT / "output/china_policy_macro_rd027_20261125/wave2_practical/tool3_polymarket_v2_audit.json"
PM_LIVE_JSON = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/live_predictions_ledger.json"

sys.path.insert(0, str(SEAL_DIR))
sys.path.insert(0, str(S1_DIR / "a2_crossdomain_master"))
sys.path.insert(0, str(S1_DIR / "a2_wave2_burst"))
sys.path.insert(0, str(S1_DIR / "w567a_entry_exit_hold_grid"))

from s1_grand_seal_engine import GrandSealEnv


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def safe_spearman(x: np.ndarray, y: np.ndarray, min_n: int = 12) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < min_n:
        return np.nan
    xv, yv = x[ok], y[ok]
    if np.nanstd(xv) < 1e-12 or np.nanstd(yv) < 1e-12:
        return np.nan
    r, _ = spearmanr(xv, yv)
    return float(r) if np.isfinite(r) else np.nan


def roc_auc_pos(scores: np.ndarray, y_bin: np.ndarray) -> float:
    """Fast Mann-Whitney U AUC for y_bin in {0, 1}."""
    ok = np.isfinite(scores)
    s, y = scores[ok], y_bin[ok]
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    all_v = np.concatenate([pos, neg])
    rk = rankdata(all_v, method="average")
    n1, n0 = float(len(pos)), float(len(neg))
    u = float(np.sum(rk[: len(pos)])) - n1 * (n1 + 1.0) / 2.0
    return float(u / (n1 * n0))


def build_s1_pool_fwd_series(env: GrandSealEnv) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For every day t in env (0..T-1), compute strictly causal forward open-to-open
    net 30bps 10d and 20d returns + CSI300 20d open-to-open return on S1 clean
    oversold pool (amt20 >= 2.0yi, buyable at t+1 open, gap in [-2.5%, +5.5%]).
    """
    T, N = env.T, env.N
    pool_r10 = np.full(T, np.nan, dtype=np.float64)
    pool_r20 = np.full(T, np.nan, dtype=np.float64)
    csi_r20 = np.full(T, np.nan, dtype=np.float64)

    adj_o = env.adj_open
    buy_op = env.buy_open
    sell_op = env.sell_open
    last_idx = env.last_idx
    bc, sc = 0.00125, 0.00175

    for t in range(T - 22):
        # CSI300 20d open-to-open from t+1 open to t+21 open
        c0 = float(env.csi300_open[t + 1])
        c1 = float(env.csi300_open[t + 21])
        if np.isfinite(c0) and c0 > 0 and np.isfinite(c1) and c1 > 0:
            csi_r20[t] = c1 / c0 - 1.0

        # Check if t is near any Ladder_S1_F616 or F6_01/V3Pol date (avoid scanning unused non-event days if slow, though 2647 is tiny!)
        m = env._get_eod_liq2yi(t)
        dd60 = np.nan_to_num(env.dd60[t], nan=0.0)
        dd120 = np.nan_to_num(env.dd120[t], nan=0.0)
        r1 = np.nan_to_num(env.ret_1d[t], nan=0.0)
        as_ = np.nan_to_num(env.amt_spk[t], nan=1.0)
        is_20_s = env.is_kcb | (env.is_cyb if t >= env.i20_idx else False)
        is_20_b = is_20_s if t >= env.i20_idx else (env.is_kcb | env.is_cyb | (np.nan_to_num(env.mr40[t], nan=0.0) >= 0.25))
        cand_m = m & is_20_b & ((dd60 <= -0.15) | (dd120 <= -0.22)) & (r1 >= 0.03) & (as_ >= 1.05) & (env.preann_neg[t] == 0) & (env.reg_tox_90d[t] == 0)
        js = np.flatnonzero(cand_m & buy_op[t])
        if len(js) == 0:
            continue
        r10_l, r20_l = [], []
        for j in js:
            op1 = float(adj_o[t + 1, j])
            pc = float(env.adj_c_ff[t, j])
            if not (np.isfinite(op1) and op1 > 0 and np.isfinite(pc) and pc > 0):
                continue
            gap = op1 / pc - 1.0
            if gap < -0.025 or gap > 0.055:
                continue
            epx = op1 * (1.0 + bc)
            # 10d exit open (defer if limit-down)
            tx10 = min(t + 11, T - 1)
            while tx10 < min(t + 16, T - 1) and not bool(sell_op[tx10, j]) and tx10 < int(last_idx[j]):
                tx10 += 1
            x10 = float(adj_o[tx10, j]) if (np.isfinite(adj_o[tx10, j]) and adj_o[tx10, j] > 0) else float(env.adj_c_ff[tx10, j])
            r10_l.append(x10 * (1.0 - sc) / epx - 1.0)

            tx20 = min(t + 21, T - 1)
            while tx20 < min(t + 26, T - 1) and not bool(sell_op[tx20, j]) and tx20 < int(last_idx[j]):
                tx20 += 1
            x20 = float(adj_o[tx20, j]) if (np.isfinite(adj_o[tx20, j]) and adj_o[tx20, j] > 0) else float(env.adj_c_ff[tx20, j])
            r20_l.append(x20 * (1.0 - sc) / epx - 1.0)
        if r10_l:
            pool_r10[t] = float(np.mean(r10_l))
            pool_r20[t] = float(np.mean(r20_l))
    return pool_r10, pool_r20, csi_r20


def audit_weekly1000(env: GrandSealEnv, pool_r10: np.ndarray, pool_r20: np.ndarray, csi_r20: np.ndarray) -> tuple[pd.DataFrame, dict]:
    print("[WS1-A] Loading & auditing master_weekly_1000factors_pit.parquet...", flush=True)
    df_w = pd.read_parquet(WEEKLY_PARQ)
    cat = json.loads(WEEKLY_CAT.read_text(encoding="utf-8"))
    fam_map = {}
    if isinstance(cat.get("factors"), dict):
        for fn, info in cat["factors"].items():
            fam_map[fn] = info.get("family", "")
    elif isinstance(cat.get("factors"), list):
        for info in cat["factors"]:
            if isinstance(info, dict) and "factor" in info:
                fam_map[info["factor"]] = info.get("family", "")

    meta_cols = {"date", "date_str", "t_idx", "t_entry_idx", "entry_date"}
    leak_cols = [c for c in df_w.columns if c.startswith(("tgt_", "fwd_", "y_"))]
    legal_cols = [c for c in df_w.columns if c not in meta_cols and not c.startswith(("tgt_", "fwd_", "y_"))]
    assert len(leak_cols) == 24 and len(legal_cols) == 1107, f"Unexpected col counts: leak={len(leak_cols)}, legal={len(legal_cols)}"

    # Keep only rows with valid entry_date (strict zero lookahead!)
    df_w["ds"] = df_w["date"].astype(str).str.slice(0, 10)
    df_w["ed"] = df_w["entry_date"].where(df_w["entry_date"].notna(), None)
    df_legal = df_w[df_w["ed"].notna()].sort_values("ed").reset_index(drop=True)
    ed_arr = df_legal["ed"].astype(str).str.slice(0, 10).to_numpy("<U10")
    w_ds_arr = df_legal["ds"].to_numpy("<U10")

    # Also build macro stress-week mask (using strictly PIT backward breadth/drawdown cols inside weekly table)
    is_w_2005_23 = w_ds_arr <= "2023-12-31"
    oos_w_24_26 = w_ds_arr >= "2024-01-01"
    # Macro stress weeks where CSI300 dd60 <= -0.05 or dt_ratio elevated (purely backward f2 cols)
    dd_col = "f2_csi300_dd60" if "f2_csi300_dd60" in df_legal.columns else None
    w_stress = np.ones(len(df_legal), dtype=bool)
    if dd_col is not None:
        w_stress = df_legal[dd_col].fillna(0.0).to_numpy(np.float64) <= -0.05

    w_fwd20_ew = df_legal["tgt_ew_all_fwd_20d"].to_numpy(np.float64)
    w_fwd20_300 = df_legal["tgt_csi300_fwd_20d"].to_numpy(np.float64)
    w_fwd60_300 = df_legal["tgt_csi300_fwd_60d"].to_numpy(np.float64)

    # Align weekly legal rows onto daily env.dates strictly via entry_date <= T (searchsorted side='right' - 1)
    daily_idx = np.searchsorted(ed_arr, env.dates, side="right") - 1
    assert np.all(ed_arr[np.maximum(daily_idx, 0)] <= env.dates) or np.any(daily_idx < 0)
    # Double verify alignment on every valid day:
    for ti in range(env.T):
        wi = int(daily_idx[ti])
        assert wi >= 0 and ed_arr[wi] <= env.dates[ti], f"Lookahead violation at {env.dates[ti]}: ed={ed_arr[wi]}"

    # Construct S1 event & DUAL_RAIL trade signal-date evaluation masks
    tr_v4 = pd.read_csv(SEAL_DIR / "s1_v4_final_trades_10y.csv")
    tr_dr = tr_v4[tr_v4["config_id"] == "DUAL_RAIL_25_75_V4_FINAL"].copy()
    sig_ret_by_t = tr_dr.groupby("signal_t")["ret"].mean().to_dict()
    sig_ts = np.array(sorted(sig_ret_by_t.keys()), dtype=np.int32)
    sig_rets = np.array([sig_ret_by_t[int(t)] for t in sig_ts], dtype=np.float64)
    sig_dates = env.dates[sig_ts]
    sig_win = (sig_rets > 0.0).astype(np.int32)

    # Specifically contrast OOS true-bottom wins vs 2026 Oct-Nov continuous fake-bottom traps
    # Exact 2026 Oct-Nov losing entries in DUAL_RAIL_25_75_V4_FINAL: 2026-10-08/09, 2026-11-04, 2026-11-18/19
    ladder_ts = np.flatnonzero(env.triggers["Ladder_S1_F616"] & (np.arange(env.T) < env.T - 22))
    lad_dates = env.dates[ladder_ts]
    lad_r20 = pool_r20[ladder_ts]
    lad_r10 = pool_r10[ladder_ts]
    lad_csi20 = csi_r20[ladder_ts]

    # Define Ladder true bottom vs trap in IS (2016-2023) and OOS (2024-2026)
    lad_is = lad_dates <= "2023-12-31"
    lad_oos = lad_dates >= "2024-01-01"
    # Landmark check indices on exact DUAL_RAIL signal_dates
    landmarks = [
        ("WIN_2022_04_26", "2022-04-26"),
        ("WIN_2024_02_06", "2024-02-06"),
        ("WIN_2024_09_20", "2024-09-20"),
        ("WIN_2025_04_07", "2025-04-07"),
        ("WIN_2026_04_07", "2026-04-07"),
        ("TRAP_2026_10_08", "2026-10-08"),
        ("TRAP_2026_11_03", "2026-11-03"),
        ("TRAP_2026_11_18", "2026-11-18"),
    ]
    lm_wi = {}
    for lbl, ds in landmarks:
        ti = int(np.searchsorted(env.dates, ds, side="left"))
        ti = min(ti, env.T - 1)
        lm_wi[lbl] = int(daily_idx[ti])

    # Also build exact DUAL_RAIL OOS signal dates excluding unfinished tail if needed, and 2026-10..11 trap flag
    dr_is = sig_dates <= "2023-12-31"
    dr_oos = sig_dates >= "2024-01-01"
    dr_trap_26on = (sig_dates >= "2026-10-01") & (sig_rets < 0.0)
    dr_win_oos = dr_oos & (~dr_trap_26on) & (sig_rets > 0.0)

    sig_wi = daily_idx[sig_ts]
    lad_wi = daily_idx[ladder_ts]

    # Convert legal columns into matrix once (~1115 x 1107 float64 = 9.8 MB!)
    mat_w = df_legal[legal_cols].to_numpy(dtype=np.float64)

    rows = []
    for ci, col in enumerate(legal_cols):
        v_w = mat_w[:, ci]
        # 1) Weekly Macro Stress IC (IS 2005-2023 vs OOS 2024-2026)
        ic_w_is_300 = safe_spearman(v_w[is_w_2005_23], w_fwd20_300[is_w_2005_23], 50)
        ic_w_oos_300 = safe_spearman(v_w[oos_w_24_26], w_fwd20_300[oos_w_24_26], 20)
        ic_w_is_str_ew = safe_spearman(v_w[is_w_2005_23 & w_stress], w_fwd20_ew[is_w_2005_23 & w_stress], 30)
        ic_w_oos_str_ew = safe_spearman(v_w[oos_w_24_26 & w_stress], w_fwd20_ew[oos_w_24_26 & w_stress], 10)
        ic_w_is_60d = safe_spearman(v_w[is_w_2005_23], w_fwd60_300[is_w_2005_23], 50)
        ic_w_oos_60d = safe_spearman(v_w[oos_w_24_26], w_fwd60_300[oos_w_24_26], 20)

        # 2) Ladder_S1_F616 (60 event days, 2016-2026) S1 clean pool 10d/20d returns
        v_lad = v_w[lad_wi]
        ic_lad_is_20d = safe_spearman(v_lad[lad_is], lad_r20[lad_is], 10)
        ic_lad_oos_20d = safe_spearman(v_lad[lad_oos], lad_r20[lad_oos], 10)
        ic_lad_is_10d = safe_spearman(v_lad[lad_is], lad_r10[lad_is], 10)
        ic_lad_oos_10d = safe_spearman(v_lad[lad_oos], lad_r10[lad_oos], 10)
        ic_lad_all_20d = safe_spearman(v_lad, lad_r20, 20)
        ic_lad_csi_is = safe_spearman(v_lad[lad_is], lad_csi20[lad_is], 10)
        ic_lad_csi_oos = safe_spearman(v_lad[lad_oos], lad_csi20[lad_oos], 10)

        # 3) DUAL_RAIL_25_75_V4_FINAL exact signal dates (IS 16-23 vs OOS 24-26 + 2026 Oct-Nov separation!)
        v_sig = v_w[sig_wi]
        ic_dr_is = safe_spearman(v_sig[dr_is], sig_rets[dr_is], 10)
        ic_dr_oos = safe_spearman(v_sig[dr_oos], sig_rets[dr_oos], 10)
        ic_dr_all = safe_spearman(v_sig, sig_rets, 20)

        # Bidirectional AUC: max(AUC, 1-AUC) tells how cleanly factor separates true bottoms vs 2026 Oct-Nov traps
        sub_mask = dr_win_oos | dr_trap_26on
        auc_oos_26trap_raw = roc_auc_pos(v_sig[sub_mask], dr_win_oos[sub_mask].astype(np.int32))
        # Also IS separation on Ladder bad vs good (lad_r20 > 0 vs < -0.02)
        lad_is_bad = lad_is & (lad_r20 < -0.01)
        lad_is_good = lad_is & (lad_r20 > 0.03)
        lad_sub = lad_is_bad | lad_is_good
        auc_lad_is_raw = roc_auc_pos(v_lad[lad_sub], lad_is_good[lad_sub].astype(np.int32))

        # Separation z-score between OOS wins vs 2026 Oct-Nov traps (signed so IS IC direction matches!)
        dir_sign = 1.0 if (np.isfinite(ic_w_is_str_ew) and ic_w_is_str_ew >= 0) else -1.0
        # Also check Ladder IS sign
        lad_sign = 1.0 if (np.isfinite(ic_lad_is_20d) and ic_lad_is_20d >= 0) else -1.0
        v_win_mu = float(np.nanmean(v_sig[dr_win_oos])) if np.any(np.isfinite(v_sig[dr_win_oos])) else np.nan
        v_trap_mu = float(np.nanmean(v_sig[dr_trap_26on])) if np.any(np.isfinite(v_sig[dr_trap_26on])) else np.nan
        v_oos_sd = float(np.nanstd(v_sig[dr_oos])) if np.any(np.isfinite(v_sig[dr_oos])) else np.nan
        sep_26trap_sd = float((v_win_mu - v_trap_mu) / v_oos_sd) if (np.isfinite(v_win_mu) and np.isfinite(v_trap_mu) and np.isfinite(v_oos_sd) and v_oos_sd > 1e-12) else np.nan

        # IS-consistent score: only reward when IS stress IC & Ladder IS IC agree in sign with OOS separation!
        is_s1_consistent = (
            np.isfinite(ic_lad_is_20d)
            and np.isfinite(ic_lad_oos_20d)
            and (ic_lad_is_20d * ic_lad_oos_20d > 0)
            and np.isfinite(ic_w_is_str_ew)
            and (ic_w_is_str_ew * ic_lad_is_20d > 0)
        )
        auc_signed_26trap = auc_oos_26trap_raw if (np.isfinite(auc_oos_26trap_raw) and dir_sign > 0) else (1.0 - auc_oos_26trap_raw if np.isfinite(auc_oos_26trap_raw) else np.nan)

        rec = {
            "factor": col,
            "family": fam_map.get(col, "gate" if col.startswith("gate_") else "other"),
            "cov_weekly_pct": round(float(np.mean(np.isfinite(v_w)) * 100.0), 1),
            "cov_lad_pct": round(float(np.mean(np.isfinite(v_lad)) * 100.0), 1),
            "ic_w_is_300_20d": round(ic_w_is_300, 4) if np.isfinite(ic_w_is_300) else np.nan,
            "ic_w_oos_300_20d": round(ic_w_oos_300, 4) if np.isfinite(ic_w_oos_300) else np.nan,
            "ic_w_is_str_ew20d": round(ic_w_is_str_ew, 4) if np.isfinite(ic_w_is_str_ew) else np.nan,
            "ic_w_oos_str_ew20d": round(ic_w_oos_str_ew, 4) if np.isfinite(ic_w_oos_str_ew) else np.nan,
            "ic_w_is_60d": round(ic_w_is_60d, 4) if np.isfinite(ic_w_is_60d) else np.nan,
            "ic_w_oos_60d": round(ic_w_oos_60d, 4) if np.isfinite(ic_w_oos_60d) else np.nan,
            "ic_lad_is_10d": round(ic_lad_is_10d, 4) if np.isfinite(ic_lad_is_10d) else np.nan,
            "ic_lad_oos_10d": round(ic_lad_oos_10d, 4) if np.isfinite(ic_lad_oos_10d) else np.nan,
            "ic_lad_is_20d": round(ic_lad_is_20d, 4) if np.isfinite(ic_lad_is_20d) else np.nan,
            "ic_lad_oos_20d": round(ic_lad_oos_20d, 4) if np.isfinite(ic_lad_oos_20d) else np.nan,
            "ic_lad_all_20d": round(ic_lad_all_20d, 4) if np.isfinite(ic_lad_all_20d) else np.nan,
            "ic_lad_csi_is": round(ic_lad_csi_is, 4) if np.isfinite(ic_lad_csi_is) else np.nan,
            "ic_lad_csi_oos": round(ic_lad_csi_oos, 4) if np.isfinite(ic_lad_csi_oos) else np.nan,
            "ic_dr_is": round(ic_dr_is, 4) if np.isfinite(ic_dr_is) else np.nan,
            "ic_dr_oos": round(ic_dr_oos, 4) if np.isfinite(ic_dr_oos) else np.nan,
            "ic_dr_all": round(ic_dr_all, 4) if np.isfinite(ic_dr_all) else np.nan,
            "auc_lad_is": round(auc_lad_is_raw, 4) if np.isfinite(auc_lad_is_raw) else np.nan,
            "auc_oos_26trap_dir": round(auc_signed_26trap, 4) if np.isfinite(auc_signed_26trap) else np.nan,
            "auc_oos_26trap_abs": round(max(auc_oos_26trap_raw, 1.0 - auc_oos_26trap_raw), 4) if np.isfinite(auc_oos_26trap_raw) else np.nan,
            "sep_26trap_sd": round(sep_26trap_sd, 3) if np.isfinite(sep_26trap_sd) else np.nan,
            "is_s1_consistent": bool(is_s1_consistent),
            "oos_win_mean": round(v_win_mu, 4) if np.isfinite(v_win_mu) else np.nan,
            "oos_26trap_mean": round(v_trap_mu, 4) if np.isfinite(v_trap_mu) else np.nan,
        }
        for lbl in landmarks:
            val_lm = v_w[lm_wi[lbl[0]]]
            rec[lbl[0]] = round(float(val_lm), 4) if np.isfinite(val_lm) else np.nan
        rows.append(rec)

    df_out = pd.DataFrame(rows)
    # Sort primarily by IS consistency + S1 OOS trap separation + IS stress IC magnitude
    df_out["score_composite"] = (
        df_out["is_s1_consistent"].astype(float) * 2.0
        + df_out["ic_lad_is_20d"].abs().fillna(0.0) * 1.5
        + df_out["ic_w_is_str_ew20d"].abs().fillna(0.0) * 2.0
        + (df_out["auc_oos_26trap_abs"].fillna(0.5) - 0.5) * 1.5
    )
    df_out = df_out.sort_values("score_composite", ascending=False).reset_index(drop=True)
    df_out.to_csv(OUT_DIR / "weekly1000_policy_audit.csv", index=False, encoding="utf-8-sig")

    # Summary stats
    consistent_df = df_out[df_out["is_s1_consistent"]]
    top_is_shield = df_out[df_out["is_s1_consistent"] & (df_out["auc_oos_26trap_dir"] >= 0.70)].head(15)
    summary = {
        "n_rows_weekly": int(len(df_w)),
        "n_valid_entry_rows": int(len(df_legal)),
        "purged_future_cols_count": len(leak_cols),
        "legal_pit_cols_audited": len(legal_cols),
        "alignment_rule": "strictly entry_date.notna() & (entry_date <= T_signal)",
        "is_consistent_count": int(len(consistent_df)),
        "top_is_consistent_anti26trap_count": int(np.sum(df_out["is_s1_consistent"] & (df_out["auc_oos_26trap_dir"] >= 0.70))),
        "top15_is_consistent_shields": top_is_shield[
            ["factor", "family", "ic_w_is_str_ew20d", "ic_w_oos_str_ew20d", "ic_lad_is_20d", "ic_lad_oos_20d", "ic_dr_is", "ic_dr_oos", "auc_oos_26trap_dir", "WIN_2022_04_26", "WIN_2024_02_06", "WIN_2024_09_20", "WIN_2025_04_07", "WIN_2026_04_07", "TRAP_2026_10_08", "TRAP_2026_11_03", "TRAP_2026_11_18"]
        ].to_dict(orient="records"),
    }
    del df_w, df_legal, mat_w
    gc.collect()
    return df_out, summary


def audit_nt12_and_polymarket(env: GrandSealEnv, pool_r10: np.ndarray, pool_r20: np.ndarray, csi_r20: np.ndarray) -> dict:
    print("[WS1-B] Reconstructing F145..F156 + auditing NT12 coverage & Polymarket...", flush=True)
    # 1. Build unified daily NT ETF flow panel (2016-01-04 .. 2026-11-24)
    nt_d = pd.read_parquet(NT_DAILY_PARQ)
    nt_d["ds"] = nt_d["date"].astype(str).str.slice(0, 10)
    nt_d = nt_d.sort_values("ds").drop_duplicates("ds", keep="last")

    # Extend 2026-11-18..2026-11-24 from etf21_to_20261124.parquet & daily_market_panel_v2_latest.parquet
    e21 = pd.read_parquet(NT_ETF21_PARQ)
    e21["ds"] = e21["date"].astype(str).str.slice(0, 10)
    pm_dp = pd.read_parquet(PM_DP_PARQ, columns=["date", "csi300_open", "csi300_high", "csi300_low", "csi300_close", "csi300_cc_ret"])
    pm_dp["ds"] = pm_dp["date"].astype(str).str.slice(0, 10)
    pm_dp = pm_dp.sort_values("ds").drop_duplicates("ds", keep="last").reset_index(drop=True)
    pm_dp["csi300_hi60"] = pm_dp["csi300_close"].rolling(60, min_periods=20).max()
    pm_dp["csi300_dd60"] = pm_dp["csi300_close"] / np.maximum(pm_dp["csi300_hi60"], 1e-6) - 1.0
    pm_dp["csi300_r20"] = pm_dp["csi300_close"] / np.maximum(pm_dp["csi300_close"].shift(20), 1e-6) - 1.0
    pm_dp["csi300_lower_sh_pct"] = (np.minimum(pm_dp["csi300_open"], pm_dp["csi300_close"]) - pm_dp["csi300_low"]) / np.maximum(pm_dp["csi300_close"].shift(1), 1e-6) * 100.0
    pm_dp["csi300_down_or_lsh1"] = (pm_dp["csi300_cc_ret"] < 0) | (pm_dp["csi300_lower_sh_pct"] >= 1.0)

    # Compute 21-ETF median volume/amount spike from etf21_to_20261124.parquet
    e21_piv = e21.pivot(index="ds", columns="code", values="amount").sort_index()
    e21_med20_pre = e21_piv.rolling(20, min_periods=10).median().shift(1)
    e21_spk_mat = e21_piv / np.maximum(e21_med20_pre, 1e4)
    e21_med_spk = e21_spk_mat.median(axis=1)
    e21_max_spk = e21_spk_mat.max(axis=1)

    # Align onto env.dates
    df_ev = pd.DataFrame({"ds": env.dates})
    df_ev = df_ev.merge(nt_d[["ds", "etf_net_flow_yi", "etf_nt_weighted_flow_yi", "etf_t1_flow_yi", "etf_t2_flow_yi", "etf510300_net_flow_yi", "etf510300_amt_spike", "etf_nt_weighted_flow_5d_yi", "etf_amt_spike_20d", "nt_tapering_stop"]], on="ds", how="left")
    df_ev = df_ev.merge(pm_dp[["ds", "csi300_dd60", "csi300_r20", "csi300_down_or_lsh1"]], on="ds", how="left")
    df_ev["etf21_med_spk"] = df_ev["ds"].map(e21_med_spk.to_dict())

    # Check overlapping calibration of etf21 tail post 2026-11-17 using amt spikes from e21 if needed (shares updates sit in sse/szse caches, flow in nt_daily stops 2026-11-17)
    d_arr = env.dates
    ladder_mask = env.triggers["Ladder_S1_F616"].copy()
    # Active ClusterRelay_Win5 + TwoStage_Relay window
    from s1_grand_seal_engine import build_gs_entry_schedule
    act_cr, _, _ = build_gs_entry_schedule(env, "Ladder_S1_F616", entry_mode="ClusterRelay_Win5", slot_mode="Slots_1")
    act_2s, _, _ = build_gs_entry_schedule(env, "Ladder_S1_F616", entry_mode="TwoStage_Relay", slot_mode="DynSlot_1_2")
    act_union = act_cr | act_2s

    def _check_cov(raw_mask: np.ndarray, dedup_gap: int = 10) -> dict:
        ts_raw = np.flatnonzero(raw_mask)
        # Cluster/dedup by dedup_gap trading days to get distinct episodes
        eps = []
        last = -999
        for ti in ts_raw:
            if ti - last >= dedup_gap:
                eps.append(int(ti))
                last = int(ti)
        cov_same = 0
        cov_5d = 0
        cov_act = 0
        missed = []
        for ti in eps:
            lo = max(0, ti - 5)
            hi = min(env.T, ti + 6)
            hit_same = bool(ladder_mask[ti])
            hit_5 = bool(np.any(ladder_mask[lo:hi]))
            hit_act = bool(np.any(act_union[max(0, ti - 2) : min(env.T, ti + 3)]))
            cov_same += int(hit_same)
            cov_5d += int(hit_5)
            cov_act += int(hit_act)
            if not hit_5:
                missed.append({
                    "date": str(d_arr[ti]),
                    "csi300_20d_pct": round(float(csi_r20[ti] * 100.0), 2) if np.isfinite(csi_r20[ti]) else None,
                    "s1_pool_20d_pct": round(float(pool_r20[ti] * 100.0), 2) if np.isfinite(pool_r20[ti]) else None,
                    "s1_pool_10d_pct": round(float(pool_r10[ti] * 100.0), 2) if np.isfinite(pool_r10[ti]) else None,
                    "in_active_entry": hit_act,
                })
        return {
            "raw_days": int(len(ts_raw)),
            "episodes_dedup": int(len(eps)),
            "covered_same_day": cov_same,
            "covered_pm5d_ladder": cov_5d,
            "covered_pct_pm5d": round(100.0 * cov_5d / max(1, len(eps)), 1),
            "covered_in_active_window": cov_act,
            "missed_pm5d_episodes": missed,
        }

    # Reconstruct F145..F156 boolean masks strictly matching nt_12_pure_ledger.csv names
    nt_off = json.loads(NT_OFF_JSON.read_text(encoding="utf-8"))
    off_dates = sorted({e["event_date"] for e in nt_off if e["event_date"] >= "2016-01-01"})
    off_idx = np.zeros(env.T, dtype=bool)
    for ds in off_dates:
        pos = int(np.searchsorted(d_arr, ds, side="left"))
        if pos < env.T:
            off_idx[pos] = True

    f_masks = {
        "F145_raw_netflow_ge100": (df_ev["etf_net_flow_yi"].fillna(0) >= 100.0).to_numpy(bool),
        "F146_purity_wflow_ge90": (df_ev["etf_nt_weighted_flow_yi"].fillna(0) >= 90.0).to_numpy(bool),
        "F147_510300_ge35_or_spk23": ((df_ev["etf510300_net_flow_yi"].fillna(0) >= 35.0) | (df_ev["etf510300_amt_spike"].fillna(0) >= 2.3)).to_numpy(bool),
        "F148_golden_wflow80_dd8": ((df_ev["etf_nt_weighted_flow_yi"].fillna(0) >= 80.0) & (df_ev["csi300_dd60"].fillna(0) <= -0.08)).to_numpy(bool),
        "F149_etf21_medspk22_dn_lsh": ((df_ev["etf21_med_spk"].fillna(0) >= 2.2) & df_ev["csi300_down_or_lsh1"].fillna(False)).to_numpy(bool),
        "F150_official_12plus_ann": off_idx,
        "F151_t1_ge75_t2_lt15": ((df_ev["etf_t1_flow_yi"].fillna(0) >= 75.0) & (df_ev["etf_t2_flow_yi"].fillna(0) < 15.0)).to_numpy(bool),
        "F152_t1_ge50_t2_ge25_sync": ((df_ev["etf_t1_flow_yi"].fillna(0) >= 50.0) & (df_ev["etf_t2_flow_yi"].fillna(0) >= 25.0)).to_numpy(bool),
        "F153_tapering_stop": (df_ev["nt_tapering_stop"].fillna(0) >= 1.0).to_numpy(bool),
        "F154_purity_outflow_le_m80": (df_ev["etf_nt_weighted_flow_yi"].fillna(0) <= -80.0).to_numpy(bool),
        "F155_510300_outflow_le_m30": (df_ev["etf510300_net_flow_yi"].fillna(0) <= -30.0).to_numpy(bool),
        "F156_5d_outflow_le_m250_hi": ((df_ev["etf_nt_weighted_flow_5d_yi"].fillna(0) <= -250.0) & ((df_ev["csi300_r20"].fillna(0) >= 0.05) | (df_ev["etf_amt_spike_20d"].fillna(0) >= 1.5))).to_numpy(bool),
    }

    nt12_df = pd.read_csv(NT12_CSV)
    nt12_cov = {}
    for k, m in f_masks.items():
        cov = _check_cov(m, dedup_gap=10)
        fid = k.split("_")[0]
        row_csv = nt12_df[nt12_df["factor_id"] == fid].iloc[0]
        cov["nt12_csv_verdict"] = str(row_csv["verdict"])
        cov["nt12_csv_main_win_pct"] = round(float(row_csv["main_win_pct"]), 1) if pd.notna(row_csv["main_win_pct"]) else None
        cov["nt12_csv_main_mean_pct"] = round(float(row_csv["main_mean_pct"]), 2) if pd.notna(row_csv["main_mean_pct"]) else None
        cov["nt12_csv_oos_win_pct"] = round(float(row_csv["oos_win_pct"]), 1) if pd.notna(row_csv["oos_win_pct"]) else None
        nt12_cov[k] = cov

    # Detailed per-event audit of the 12 modern official NT events (NT_010..NT_021) + Pillar 5 (CASE_06..CASE_10)
    off_detail = []
    for e in nt_off:
        if e["event_date"] < "2016-01-01":
            continue
        ti = min(int(np.searchsorted(d_arr, e["event_date"], side="left")), env.T - 1)
        lo, hi = max(0, ti - 5), min(env.T, ti + 6)
        hit_dates = [str(d_arr[k]) for k in np.flatnonzero(ladder_mask[lo:hi]) + lo]
        off_detail.append({
            "event_id": e["event_id"],
            "event_date": e["event_date"],
            "title": e["title"],
            "covered_pm5d_by_Ladder": bool(len(hit_dates) > 0),
            "nearest_ladder_dates": hit_dates,
            "in_active_entry_pm2d": bool(np.any(act_union[max(0, ti - 2) : min(env.T, ti + 3)])),
            "csi300_20d_pct": round(float(csi_r20[ti] * 100.0), 2) if np.isfinite(csi_r20[ti]) else None,
            "s1_pool_20d_pct": round(float(pool_r20[ti] * 100.0), 2) if np.isfinite(pool_r20[ti]) else None,
        })

    p5 = json.loads(PILLAR5_JSON.read_text(encoding="utf-8"))
    p5_cases = p5.get("cases", []) if isinstance(p5, dict) else p5
    p5_detail = []
    for c in p5_cases:
        dt = str(c.get("date", c.get("event_date", "")))[:10]
        if dt < "2016-01-01":
            continue
        ti = min(int(np.searchsorted(d_arr, dt, side="left")), env.T - 1)
        lo, hi = max(0, ti - 5), min(env.T, ti + 6)
        hit_dates = [str(d_arr[k]) for k in np.flatnonzero(ladder_mask[lo:hi]) + lo]
        p5_detail.append({
            "case_id": c.get("case_id"),
            "date": dt,
            "label": c.get("regime_type", c.get("label", "")),
            "name": c.get("name", c.get("title", "")),
            "covered_pm5d_by_Ladder": bool(len(hit_dates) > 0),
            "nearest_ladder_dates": hit_dates,
            "in_active_entry_pm2d": bool(np.any(act_union[max(0, ti - 2) : min(env.T, ti + 3)])),
            "csi300_20d_pct": round(float(csi_r20[ti] * 100.0), 2) if np.isfinite(csi_r20[ti]) else None,
        })

    # Check F154/F155/F156 right before DUAL_RAIL 2026 trades & all historical trades!
    tr_v4 = pd.read_csv(SEAL_DIR / "s1_v4_final_trades_10y.csv")
    tr_dr = tr_v4[tr_v4["config_id"] == "DUAL_RAIL_25_75_V4_FINAL"].copy()
    f154_m = f_masks["F154_purity_outflow_le_m80"]
    f154_5d = pd.Series(f154_m.astype(int)).rolling(5, min_periods=1).max().to_numpy() > 0
    f154_10d = pd.Series(f154_m.astype(int)).rolling(10, min_periods=1).max().to_numpy() > 0
    f154_trade_audit = []
    for _, r in tr_dr.iterrows():
        st = int(r["signal_t"])
        wf1 = float(df_ev.loc[st, "etf_nt_weighted_flow_yi"]) if pd.notna(df_ev.loc[st, "etf_nt_weighted_flow_yi"]) else None
        wf5 = float(df_ev.loc[st, "etf_nt_weighted_flow_5d_yi"]) if pd.notna(df_ev.loc[st, "etf_nt_weighted_flow_5d_yi"]) else None
        if bool(f154_10d[st]) or str(r["year"]) == "2026":
            f154_trade_audit.append({
                "signal_date": str(r["signal_date"]),
                "entry_date": str(r["entry_date"]),
                "ticker": str(r["ticker"]),
                "name": str(r["name"]),
                "ret_pct": round(float(r["ret"] * 100.0), 2),
                "f154_5d_flag": bool(f154_5d[st]),
                "f154_10d_flag": bool(f154_10d[st]),
                "nt_wflow_1d_yi": round(wf1, 1) if wf1 is not None else None,
                "nt_wflow_5d_yi": round(wf5, 1) if wf5 is not None else None,
            })

    # 2. Polymarket 4-track + V2 verification summary
    pm_v1 = json.loads(PM_AUDIT_JSON.read_text(encoding="utf-8"))
    pm_v2 = json.loads(PM_V2_AUDIT.read_text(encoding="utf-8"))
    pm_live = json.loads(PM_LIVE_JSON.read_text(encoding="utf-8"))
    pm_tracks_summary = {}
    for tk in ("track1", "track2", "track3", "track4"):
        for ck, cv in pm_v1[tk]["contracts"].items():
            oos_key = next((k for k in cv.keys() if k.startswith("oos_") and isinstance(cv[k], dict)), None)
            is_key = next((k for k in cv.keys() if k.startswith("is_") and isinstance(cv[k], dict)), None)
            pm_tracks_summary[ck] = {
                "is_key": is_key,
                "is_bss": cv[is_key].get("bss") if is_key else None,
                "is_auc": cv[is_key].get("roc_auc") if is_key else None,
                "oos_key": oos_key,
                "oos_bss": cv[oos_key].get("bss") if oos_key else None,
                "oos_auc": cv[oos_key].get("roc_auc") if oos_key else None,
                "verdict": cv.get("verdict"),
            }

    payload = {
        "ladder_s1_f616_total_days": int(np.sum(ladder_mask)),
        "active_cr_plus_2s_total_days": int(np.sum(act_union)),
        "nt12_coverage_vs_ladder": nt12_cov,
        "nt_official_2016plus_events": off_detail,
        "pillar5_2016plus_cases": p5_detail,
        "f154_exit_vs_dualrail_trades": f154_trade_audit,
        "polymarket_v1_4track_audit": pm_tracks_summary,
        "polymarket_v2_adoption_table": pm_v2.get("track_ablation_table", []),
        "polymarket_live_contracts_count": pm_live.get("total_contracts"),
    }
    return payload


def main() -> None:
    t0 = time.time()
    env = GrandSealEnv()
    pool_r10, pool_r20, csi_r20 = build_s1_pool_fwd_series(env)
    df_w, w_summary = audit_weekly1000(env, pool_r10, pool_r20, csi_r20)
    nt_pm_payload = audit_nt12_and_polymarket(env, pool_r10, pool_r20, csi_r20)

    out_json = {"weekly1000_summary": w_summary, **nt_pm_payload, "elapsed_sec": round(time.time() - t0, 2), "peak_rss_mb": rss_mb()}
    (OUT_DIR / "nt12_and_polymarket_audit.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[WS1 DONE] {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    print(f"  Weekly1000: {w_summary['legal_pit_cols_audited']} legal PIT cols ({w_summary['purged_future_cols_count']} tgt_* purged), {w_summary['is_consistent_count']} IS/OOS consistent, {w_summary['top_is_consistent_anti26trap_count']} >=0.70 AUC vs 2026 Oct-Nov traps", flush=True)
    print("  Top 10 IS-consistent anti-trap weekly factors:", flush=True)
    for r in w_summary["top15_is_consistent_shields"][:10]:
        print(
            f"    {r['factor']:45s} | IS_str={r['ic_w_is_str_ew20d']} OOS_str={r['ic_w_oos_str_ew20d']} "
            f"| LadIS={r['ic_lad_is_20d']} LadOOS={r['ic_lad_oos_20d']} "
            f"| DR_IS={r['ic_dr_is']} DR_OOS={r['ic_dr_oos']} AUC26={r['auc_oos_26trap_dir']} "
            f"| 24Sep={r['WIN_2024_09_20']} 26Apr={r['WIN_2026_04_07']} vs 26Nov18={r['TRAP_2026_11_18']}",
            flush=True,
        )
    print("\n  NT12 coverage vs Ladder_S1_F616:", flush=True)
    for k, v in nt_pm_payload["nt12_coverage_vs_ladder"].items():
        print(f"    {k:32s} | eps={v['episodes_dedup']:2d} | pm5d={v['covered_pm5d_ladder']:2d} ({v['covered_pct_pm5d']}%) | active={v['covered_in_active_window']:2d} | {v['nt12_csv_verdict']}", flush=True)


if __name__ == "__main__":
    main()
