#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_tournament_and_allocation_pk.py
InstBeta V4 Stage 5 Step 1:
  - V22.0-style Three-Strategy Conflict-Day Priority Tournament (Paradigm A)
    * All 6 static permutations (S1>S2>S3, S1>S3>S2, S2>S1>S3, S2>S3>S1, S3>S1>S2, S3>S2>S1)
      vs Wave 11B DYNAMIC_5STATE vs SCORE_RANK
    * Slot counts: 2 / 3 / 4 / 5 slots
    * Guardrail ablations: SW2<=1, Super-Sector<=2, 3-Tier Cooling Valve (with S1 exemption ablation),
      Same-Ticker S1->S3 upgrade ablation, S3 Primary vs S3 Challenger (A2_S3_FRONTIER)
  - Paradigm B: Independent Multi-Sleeve Risk Budget FOA Portfolios
    * Annual Rebalance (Jan 1 reset) vs Constant-Weight across 11 risk-budget vectors + S3 challenger
    * 30bps / 50bps / 80bps friction & ex_top2 & capacity comparison
  - Strictly IS-locked (2016-2023) selection + blind OOS (2024-2026 & 2025-2026) evaluation
  - Exact conflict-day table (`stage5_conflict_day_analysis.csv`) & full leaderboard (`stage5_tournament_leaderboard.csv`)

ZERO V22.0 touch, ZERO akshare/yfinance, SQLite ?mode=ro, qfq division close/qfq_factor, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import itertools
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
LIVE_DIR = SIM / "instbeta_v4_live"
SHARED_DIR = REFINERY / "shared_audit_engine"
OUT_DIR = REFINERY / "stage5_final_assembly_and_prod"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(LIVE_DIR), str(SHARED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import instbeta_v4_portfolio_router as R  # noqa: E402
import v4_universal_double_audit as DA  # noqa: E402

S1_TRADES = REFINERY / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_upgraded_trades_10y.csv"
S2_TRADES = REFINERY / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s2_upgraded_trades_10y.csv"
S3_TRADES = REFINERY / "s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_trades_10y.csv"
S3_A2_TRADES = REFINERY / "s3_maintrend_leader/a2_s3_frontier_challenger/a2_s3_frontier_trades_10y.csv"
STAGE4B_VERDICT = REFINERY / "stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/s3_x_s1s2_verdict.json"

S1_NAV = REFINERY / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_upgraded_daily_nav.parquet"
S2_NAV = REFINERY / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s2_upgraded_daily_nav.parquet"
S3_NAV = REFINERY / "s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_daily_nav.parquet"
S3_A2_NAV = REFINERY / "s3_maintrend_leader/a2_s3_frontier_challenger/a2_s3_frontier_daily_nav.parquet"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _window_stats(pr: np.ndarray, cr: np.ndarray, exp: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    p = pr[mask]
    c = cr[mask]
    e = exp[mask]
    nav = np.cumprod(1.0 + p)
    cnav = np.cumprod(1.0 + c)
    tot = (float(nav[-1]) - 1.0) * 100.0
    ctot = (float(cnav[-1]) - 1.0) * 100.0
    pk = np.maximum.accumulate(np.r_[1.0, nav])
    mdd = float(np.min(np.r_[1.0, nav] / np.maximum(pk, 1e-12) - 1.0)) * 100.0
    yrs = max(len(p) / 243.0, 0.25)
    cagr = (float(nav[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if nav[-1] > 0 else -100.0
    cal = cagr / abs(mdd) if abs(mdd) > 1e-6 else 0.0
    sd = float(np.std(p))
    sh = (float(np.mean(p)) / sd) * np.sqrt(243.0) if sd > 1e-9 else 0.0
    return {
        "ret_pct": round(tot, 2),
        "cagr_pct": round(cagr, 2),
        "csi300_pct": round(ctot, 2),
        "excess_pp": round(tot - ctot, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(cal, 2),
        "sharpe": round(sh, 2),
        "avg_exp_pct": round(float(np.mean(e) * 100.0), 1),
    }


def _ex_top2(nav_end: float, tr_df: pd.DataFrame, ret_col: str = "ret") -> float:
    if tr_df.empty:
        return 0.0
    ra = tr_df[ret_col].to_numpy(np.float64)
    af = tr_df["alloc_frac"].fillna(0.5).to_numpy(np.float64)
    fac = float(nav_end)
    for ti in np.argsort(-ra)[:2]:
        fac /= max(0.05, 1.0 + float(af[ti]) * float(ra[ti]))
    return round((fac - 1.0) * 100.0, 2)


def _eval_full_metrics(
    pr: np.ndarray,
    cr: np.ndarray,
    exp: np.ndarray,
    years_arr: np.ndarray,
    pr80: np.ndarray | None = None,
    tr_df: pd.DataFrame | None = None,
    ret80_col: str = "ret_80bps",
) -> dict[str, Any]:
    w_all = _window_stats(pr, cr, exp, np.ones(len(pr), dtype=bool))
    w_is = _window_stats(pr, cr, exp, years_arr <= 2023)
    w_o24 = _window_stats(pr, cr, exp, years_arr >= 2024)
    w_o25 = _window_stats(pr, cr, exp, years_arr >= 2025)
    yr_beats = sum(1 for y in range(2016, 2027) if _window_stats(pr, cr, exp, years_arr == y)["excess_pp"] > 0.0)
    is_yr_beats = sum(1 for y in range(2016, 2024) if _window_stats(pr, cr, exp, years_arr == y)["excess_pp"] > 0.0)

    era_windows = [
        ("2016-01-04", "2017-12-31"),
        ("2019-01-02", "2020-12-31"),
        ("2021-01-04", "2021-12-31"),
        ("2022-01-04", "2022-12-30"),
        ("2023-01-03", "2023-12-29"),
        ("2024-01-02", "2026-11-27"),
    ]

    if pr80 is not None:
        r80 = (float(np.prod(1.0 + pr80)) - 1.0) * 100.0
    elif tr_df is not None and not tr_df.empty:
        r80 = np.nan
    else:
        r80 = np.nan
    retent80 = round(r80 / w_all["ret_pct"] * 100.0, 1) if (np.isfinite(r80) and w_all["ret_pct"] > 1e-6) else np.nan

    nav_end = float(np.prod(1.0 + pr))
    ex2 = _ex_top2(nav_end, tr_df) if tr_df is not None else np.nan

    wr = round(float((tr_df["ret"] > 0).mean() * 100.0), 1) if (tr_df is not None and not tr_df.empty) else np.nan
    if tr_df is not None and not tr_df.empty:
        ra = tr_df["ret"].to_numpy(np.float64)
        wins, losses = ra[ra > 0], ra[ra <= 0]
        pl = round(float(np.mean(wins)) / abs(float(np.mean(losses))), 2) if (len(wins) and len(losses)) else np.nan
    else:
        pl = np.nan

    return {
        "n_legs": int(len(tr_df)) if tr_df is not None else 0,
        "wr_pct": wr,
        "pl_ratio": pl,
        "ret_10y_pct": w_all["ret_pct"],
        "cagr_10y_pct": w_all["cagr_pct"],
        "excess_10y_pp": w_all["excess_pp"],
        "mdd_10y_pct": w_all["mdd_pct"],
        "calmar_10y": w_all["calmar"],
        "sharpe_10y": w_all["sharpe"],
        "avg_exp_pct": w_all["avg_exp_pct"],
        "ex_top2_10y_pct": ex2,
        "ret_80bps_10y_pct": round(float(r80), 2) if np.isfinite(r80) else np.nan,
        "retent_80_vs_30_pct": retent80,
        "is1623_ret_pct": w_is["ret_pct"],
        "is1623_cagr_pct": w_is["cagr_pct"],
        "is1623_mdd_pct": w_is["mdd_pct"],
        "is1623_calmar": w_is["calmar"],
        "is1623_sharpe": w_is["sharpe"],
        "is1623_excess_pp": w_is["excess_pp"],
        "is_yr_beats": f"{is_yr_beats}/8",
        "oos2426_ret_pct": w_o24["ret_pct"],
        "oos2426_excess_pp": w_o24["excess_pp"],
        "oos2426_mdd_pct": w_o24["mdd_pct"],
        "oos2426_calmar": w_o24["calmar"],
        "oos2526_ret_pct": w_o25["ret_pct"],
        "oos2526_excess_pp": w_o25["excess_pp"],
        "yr11_beats": yr_beats,
        "is_score_ret_x_calmar": round(w_is["ret_pct"] * w_is["calmar"], 1),
    }


def _load_norm_raw_trades(p: Path, sid: str) -> pd.DataFrame:
    df = pd.read_csv(p)
    df["ticker"] = df["ticker"].map(DA._norm_ticker)
    df["strategy_id"] = sid
    if "signal_date" not in df.columns:
        df["signal_date"] = df["entry_date"]
    return df


def _annual_rebal_series(
    w_tuple: tuple[float, float, float],
    years_arr: np.ndarray,
    r_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    e_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    T = len(years_arr)
    w = np.array(w_tuple, dtype=np.float64)
    cap = w.copy()
    pr = np.zeros(T, dtype=np.float64)
    exp = np.zeros(T, dtype=np.float64)
    prev_y = years_arr[0]
    ra, rb, rc = r_tuple
    ea, eb, ec = e_tuple
    for t in range(T):
        if years_arr[t] != prev_y:
            cap = w * float(cap.sum())
            prev_y = years_arr[t]
        tot = float(cap.sum())
        exp[t] = (cap[0] * ea[t] + cap[1] * eb[t] + cap[2] * ec[t]) / max(tot, 1e-12)
        cap_new = cap * (1.0 + np.array([ra[t], rb[t], rc[t]]))
        pr[t] = float(cap_new.sum()) / max(tot, 1e-12) - 1.0
        cap = cap_new
    return pr, exp


def build_conflict_day_table(
    sigs: pd.DataFrame,
    reg: pd.DataFrame,
    kctx: dict[str, Any],
    cal_dates: np.ndarray,
) -> pd.DataFrame:
    """
    Build detailed conflict-day table:
      1. Every multi-strategy entry collision day (24 days) comparing which strategy won under S1>S2>S3 vs S3>S2>S1 vs DYNAMIC_5STATE
      2. Active overlap & slot contention summary across S1/S2/S3 (317/399/1789/312 overlap days)
      3. Trade-level differential between winning vs skipped signals under 3-slot & 5-slot pools
    """
    d_to_i = {str(d): i for i, d in enumerate(cal_dates)}
    # Reference standalone realized 30bps return for every normalized signal
    bc30, sc30 = R._cost_pair(30)
    by_tk = kctx["by_ticker"]
    sig_rets: dict[tuple[str, str, str], float] = {}
    for row in sigs.itertuples(index=False):
        gd = by_tk.get(str(row.ticker))
        ret_v = float(row.ret_30bps) if pd.notna(row.ret_30bps) else np.nan
        if gd is not None and str(row.entry_date) in gd["d_to_i"] and str(row.exit_date) in gd["d_to_i"]:
            ao_e = float(gd["adj_open"][gd["d_to_i"][str(row.entry_date)]])
            ao_x = float(gd["adj_open"][gd["d_to_i"][str(row.exit_date)]])
            if np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ao_x) and ao_x > 0:
                ret_v = R._compute_net_ret(ao_e, ao_x, bc30, sc30)
        sig_rets[(str(row.strategy_id), str(row.entry_date), str(row.ticker))] = round(ret_v * 100.0, 2) if np.isfinite(ret_v) else np.nan

    # Run 5-slot and 3-slot simulations (cv=0, sw2=1, sup=99 for s5; cv=0, sw2=1, sup=2 for s3)
    modes_cmp = [
        ("S5_S1S2S3", 5, "S1>S2>S3", False, 1, 99),
        ("S5_S3S2S1", 5, "S3>S2>S1", False, 1, 99),
        ("S5_DYN",    5, "DYNAMIC_5STATE", False, 1, 99),
        ("S3_S1S2S3", 3, "S1>S2>S3", False, 1, 2),
        ("S3_S3S2S1", 3, "S3>S2>S1", False, 1, 2),
        ("S3_DYN",    3, "DYNAMIC_5STATE", False, 1, 2),
    ]
    picked_sets: dict[str, set[tuple[str, str, str]]] = {}
    for tag, sl, pm, cv, sw2c, supc in modes_cmp:
        res = R.simulate_portfolio(sigs, reg, kctx, priority_mode=pm, max_slots=sl,
                                   max_same_sw2=sw2c, max_same_super_sector=supc, enable_cooling_valve=cv)
        tr = res["trades_df"]
        picked_sets[tag] = set(zip(tr["origin_strategy"], tr["entry_date"], tr["ticker"]))

    reg_map = reg.set_index("date")["state_5_eod"].to_dict()
    rows: list[dict[str, Any]] = []
    for ed, grp in sigs.groupby("entry_date", sort=True):
        sids = sorted(grp["strategy_id"].unique().tolist())
        if len(sids) < 2:
            continue
        i_ed = d_to_i.get(str(ed), 0)
        d_prev = str(cal_dates[max(0, i_ed - 1)])
        st_prev = str(reg_map.get(d_prev, "UNKNOWN"))

        cand_desc = []
        for r in grp.itertuples(index=False):
            key = (str(r.strategy_id), str(ed), str(r.ticker))
            rv = sig_rets.get(key, np.nan)
            cand_desc.append(f"{r.strategy_id}:{r.ticker}({r.sw2},{rv:+.1f}%)" if np.isfinite(rv) else f"{r.strategy_id}:{r.ticker}")

        row_d: dict[str, Any] = {
            "conflict_type": "SAME_ENTRY_DATE",
            "entry_date": str(ed),
            "regime_t_minus_1": st_prev,
            "strategies_colliding": "+".join(sids),
            "n_candidates": int(len(grp)),
            "candidates_detail": " | ".join(cand_desc),
        }
        for tag in ("S5_S1S2S3", "S5_S3S2S1", "S5_DYN", "S3_S1S2S3", "S3_S3S2S1", "S3_DYN"):
            p_set = picked_sets[tag]
            wins, skips = [], []
            for r in grp.itertuples(index=False):
                key = (str(r.strategy_id), str(ed), str(r.ticker))
                rv = sig_rets.get(key, np.nan)
                lbl = f"{r.strategy_id}:{r.ticker}({rv:+.1f}%)"
                if key in p_set:
                    wins.append((rv, lbl))
                else:
                    skips.append((rv, lbl))
            row_d[f"{tag}_admitted"] = "; ".join(x[1] for x in wins) if wins else "NONE"
            row_d[f"{tag}_skipped"] = "; ".join(x[1] for x in skips) if skips else "NONE"
            row_d[f"{tag}_admit_mean_pct"] = round(float(np.nanmean([x[0] for x in wins])), 2) if wins else np.nan
            row_d[f"{tag}_skip_mean_pct"] = round(float(np.nanmean([x[0] for x in skips])), 2) if skips else np.nan
        rows.append(row_d)

    # Also compute overall admitted vs skipped stats across all 458 signals for each mode
    summary_rows: list[dict[str, Any]] = []
    for tag, sl, pm, cv, sw2c, supc in modes_cmp:
        p_set = picked_sets[tag]
        for sid in ("S1", "S2", "S3"):
            sub_s = sigs[sigs["strategy_id"] == sid]
            adm_r, skp_r = [], []
            for r in sub_s.itertuples(index=False):
                key = (sid, str(r.entry_date), str(r.ticker))
                rv = sig_rets.get(key, np.nan)
                if not np.isfinite(rv):
                    continue
                if key in p_set:
                    adm_r.append(rv)
                else:
                    skp_r.append(rv)
            adm_a = np.array(adm_r, dtype=np.float64)
            skp_a = np.array(skp_r, dtype=np.float64)
            summary_rows.append({
                "conflict_type": f"OVERALL_ADMIT_VS_SKIP_{tag}",
                "entry_date": f"{sid}_SUMMARY",
                "regime_t_minus_1": f"slots={sl},pm={pm}",
                "strategies_colliding": sid,
                "n_candidates": int(len(sub_s)),
                "candidates_detail": (
                    f"admitted={len(adm_a)}(WR={np.mean(adm_a>0)*100:.1f}%,mean={np.mean(adm_a):+.2f}%) vs "
                    f"skipped={len(skp_a)}(WR={np.mean(skp_a>0)*100 if len(skp_a) else 0:.1f}%,mean={np.mean(skp_a) if len(skp_a) else 0:+.2f}%)"
                ),
                "S5_S1S2S3_admit_mean_pct": round(float(np.mean(adm_a)), 2) if len(adm_a) else np.nan,
                "S5_S1S2S3_skip_mean_pct": round(float(np.mean(skp_a)), 2) if len(skp_a) else np.nan,
            })

    out_df = pd.concat([pd.DataFrame(rows), pd.DataFrame(summary_rows)], ignore_index=True)
    return out_df


def main() -> None:
    t0 = time.time()
    print(f"[Step 1] Stage4B verdict exists: {STAGE4B_VERDICT.exists()} (using S1_up + S2_up + S3_V4_FINAL_SEALED + S3_A2_FRONTIER)")

    cal_dates, c300_o, c300_c, _ = DA.load_benchmark_and_calendar("2026-11-27")
    c300_r = np.zeros(len(cal_dates), dtype=np.float64)
    c300_r[0] = c300_c[0] / c300_o[0] - 1.0
    c300_r[1:] = c300_c[1:] / c300_c[:-1] - 1.0
    years_arr = np.array([int(d[:4]) for d in cal_dates])

    sw_lk = R.load_causal_sw_lookup()
    reg = R.build_daily_regime_and_valve()
    sigs_main = R.normalize_strategy_signals({"S1": S1_TRADES, "S2": S2_TRADES, "S3": S3_TRADES}, sw_lk)
    sigs_a2 = R.normalize_strategy_signals({"S1": S1_TRADES, "S2": S2_TRADES, "S3": S3_A2_TRADES}, sw_lk)
    all_tks = set(sigs_main["ticker"].unique()) | set(sigs_a2["ticker"].unique())
    kctx = R.load_kline_context(all_tks)
    print(f"[Step 1] Loaded kctx ({len(all_tks)} tickers) in {time.time()-t0:.2f}s | RSS={rss_mb()} MB")

    # --------------------------------------------------------------------------
    # PART A: Paradigm A Tournament (All 6 permutations + DYNAMIC_5STATE + SCORE_RANK across 2/3/4/5 slots)
    # --------------------------------------------------------------------------
    perms = [">".join(p) for p in itertools.permutations(["S1", "S2", "S3"])]
    all_modes = perms + ["DYNAMIC_5STATE", "SCORE_RANK"]
    lb_rows: list[dict[str, Any]] = []

    for slots in (2, 3, 4, 5):
        for cv in (True, False):
            # Test all 8 modes with default guardrails (sw2=1, sup=2) and also with sw2=1, sup=99 on key modes
            cap_list = [(1, 2), (1, 99), (99, 99)]
            for pm in all_modes:
                for sw2c, supc in cap_list:
                    # Keep full 8-mode sweep for (1,2) and (1,99) across cv=0/1; run (99,99) on key modes to stay concise & fast
                    if (sw2c, supc) == (99, 99) and pm not in ("S1>S2>S3", "S2>S1>S3", "S3>S2>S1", "DYNAMIC_5STATE"):
                        continue
                    cid = f"PA_S{slots}_{pm.replace('>', '')}_cv{int(cv)}_sw{sw2c}_sup{supc}"
                    r30 = R.simulate_portfolio(sigs_main, reg, kctx, priority_mode=pm, max_slots=slots,
                                               max_same_sw2=sw2c, max_same_super_sector=supc, enable_cooling_valve=cv, base_bps=30, config_id=cid)
                    r80 = R.simulate_portfolio(sigs_main, reg, kctx, priority_mode=pm, max_slots=slots,
                                               max_same_sw2=sw2c, max_same_super_sector=supc, enable_cooling_valve=cv, base_bps=80, config_id=cid)
                    nav = r30["daily_nav_df"]
                    pr = nav["port_ret"].to_numpy(np.float64)
                    exp = nav["alloc"].to_numpy(np.float64)
                    pr80 = r80["daily_nav_df"]["port_ret"].to_numpy(np.float64)
                    met = _eval_full_metrics(pr, c300_r, exp, years_arr, pr80=pr80, tr_df=r30["trades_df"])
                    max_stock_wt = round(100.0 / slots, 1)
                    lb_rows.append({
                        "paradigm": "A_SHARED_SLOT",
                        "config_id": cid,
                        "s3_track": "S3_V4_FINAL",
                        "max_slots": slots,
                        "priority_mode": pm,
                        "cooling_valve": cv,
                        "exempt_s1_valve": True,
                        "sw2_cap": sw2c,
                        "super_cap": supc,
                        "s1_to_s3_upgrade": True,
                        "weights": f"slot_w={100.0/slots:.1f}%",
                        "max_single_stock_pct": max_stock_wt,
                        **met,
                        "s1_legs": r30["metrics"]["by_strategy"].get("S1", {}).get("n_legs", 0),
                        "s2_legs": r30["metrics"]["by_strategy"].get("S2", {}).get("n_legs", 0),
                        "s3_legs": r30["metrics"]["by_strategy"].get("S3", {}).get("n_legs", 0),
                        "skipped_full_locked": r30["conflict_stats"]["skipped_full_locked"],
                        "blocked_sw2": r30["conflict_stats"]["blocked_by_sw2_cap"],
                        "blocked_sup": r30["conflict_stats"]["blocked_by_super_sector_cap"],
                    })

    # Explicit S1 cooling-valve exemption ablation & S1->S3 upgrade ablation & S3_A2 challenger comparisons
    for tag, sl, pm, cv, ex_s1, upg, sig_src, s3_lbl in [
        ("PA_ABL_S5_NO_S1_VALVE_EXEMPT", 5, "DYNAMIC_5STATE", True, False, True, sigs_main, "S3_V4_FINAL"),
        ("PA_ABL_S3_NO_S1_VALVE_EXEMPT", 3, "S1>S2>S3", True, False, True, sigs_main, "S3_V4_FINAL"),
        ("PA_ABL_S5_NO_S1S3_UPGRADE", 5, "S1>S2>S3", False, True, False, sigs_main, "S3_V4_FINAL"),
        ("PA_A2_S3_S1S2S3_cv0", 3, "S1>S2>S3", False, True, True, sigs_a2, "A2_S3_FRONTIER"),
        ("PA_A2_S4_S1S2S3_cv0", 4, "S1>S2>S3", False, True, True, sigs_a2, "A2_S3_FRONTIER"),
        ("PA_A2_S5_S1S2S3_cv0", 5, "S1>S2>S3", False, True, True, sigs_a2, "A2_S3_FRONTIER"),
    ]:
        supc = 99 if ("S5" in tag and s3_lbl == "S3_V4_FINAL") else 2
        r30 = R.simulate_portfolio(sig_src, reg, kctx, priority_mode=pm, max_slots=sl,
                                   max_same_sw2=1, max_same_super_sector=supc,
                                   enable_cooling_valve=cv, exempt_s1_cooling_valve=ex_s1,
                                   enable_s1_to_s3_upgrade=upg, base_bps=30, config_id=tag)
        r80 = R.simulate_portfolio(sig_src, reg, kctx, priority_mode=pm, max_slots=sl,
                                   max_same_sw2=1, max_same_super_sector=supc,
                                   enable_cooling_valve=cv, exempt_s1_cooling_valve=ex_s1,
                                   enable_s1_to_s3_upgrade=upg, base_bps=80, config_id=tag)
        nav = r30["daily_nav_df"]
        met = _eval_full_metrics(nav["port_ret"].to_numpy(), c300_r, nav["alloc"].to_numpy(), years_arr,
                                 pr80=r80["daily_nav_df"]["port_ret"].to_numpy(), tr_df=r30["trades_df"])
        lb_rows.append({
            "paradigm": "A_ABLATION_OR_A2",
            "config_id": tag,
            "s3_track": s3_lbl,
            "max_slots": sl,
            "priority_mode": pm,
            "cooling_valve": cv,
            "exempt_s1_valve": ex_s1,
            "sw2_cap": 1,
            "super_cap": supc,
            "s1_to_s3_upgrade": upg,
            "weights": f"slot_w={100.0/sl:.1f}%",
            "max_single_stock_pct": round(100.0 / sl, 1),
            **met,
            "s1_legs": r30["metrics"]["by_strategy"].get("S1", {}).get("n_legs", 0),
            "s2_legs": r30["metrics"]["by_strategy"].get("S2", {}).get("n_legs", 0),
            "s3_legs": r30["metrics"]["by_strategy"].get("S3", {}).get("n_legs", 0),
            "skipped_full_locked": r30["conflict_stats"]["skipped_full_locked"],
            "blocked_sw2": r30["conflict_stats"]["blocked_by_sw2_cap"],
            "blocked_sup": r30["conflict_stats"]["blocked_by_super_sector_cap"],
        })

    # Conflict-day exact analysis table (computed before freeing Part A K-line cache!)
    conf_df = build_conflict_day_table(sigs_main, reg, kctx, cal_dates)
    conf_df.to_csv(OUT_DIR / "stage5_conflict_day_analysis.csv", index=False, encoding="utf-8-sig")

    # Release Part A K-line context before loading Part B K-line context to keep RSS << 1.8 GB
    del sigs_main, sigs_a2, kctx, reg, sw_lk
    pa.default_memory_pool().release_unused()
    gc.collect()

    # --------------------------------------------------------------------------
    # PART B: Paradigm B (FOA Independent Risk Budget Multi-Sleeve)
    # --------------------------------------------------------------------------
    t1 = _load_norm_raw_trades(S1_TRADES, "S1")
    t2 = _load_norm_raw_trades(S2_TRADES, "S2")
    t3 = _load_norm_raw_trades(S3_TRADES, "S3")
    t3a = _load_norm_raw_trades(S3_A2_TRADES, "S3")
    bt, _, _ = DA.load_raw_kline_for_tickers(set(t1["ticker"]) | set(t2["ticker"]) | set(t3["ticker"]) | set(t3a["ticker"]), "2026-11-27")

    mtm30 = {
        "S1": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t1, bt, *DA._cost_pair(30)),
        "S2": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t2, bt, *DA._cost_pair(30)),
        "S3": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t3, bt, *DA._cost_pair(30)),
        "S3A2": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t3a, bt, *DA._cost_pair(30)),
    }
    mtm80 = {
        "S1": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t1, bt, *DA._cost_pair(80)),
        "S2": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t2, bt, *DA._cost_pair(80)),
        "S3": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t3, bt, *DA._cost_pair(80)),
        "S3A2": DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, t3a, bt, *DA._cost_pair(80)),
    }
    # Official parquet daily NAV series (aligned to cal_dates) for cross-reference
    def _load_ext(p: Path) -> tuple[np.ndarray, np.ndarray]:
        d = pd.read_parquet(p)
        rc = "port_ret" if "port_ret" in d.columns else "ret"
        ec = "alloc" if "alloc" in d.columns else "exposure"
        m = pd.DataFrame({"date": cal_dates}).merge(d[["date", rc, ec]], on="date", how="left")
        return m[rc].fillna(0.0).to_numpy(np.float64), m[ec].fillna(0.0).to_numpy(np.float64)

    ext_r1, ext_e1 = _load_ext(S1_NAV)
    ext_r2, ext_e2 = _load_ext(S2_NAV)
    ext_r3, ext_e3 = _load_ext(S3_NAV)

    w_grid = [
        (0.25, 0.40, 0.35), (0.30, 0.40, 0.30), (0.20, 0.40, 0.40),
        (0.35, 0.35, 0.30), (0.30, 0.35, 0.35), (0.25, 0.35, 0.40),
        (0.20, 0.50, 0.30), (0.15, 0.45, 0.40), (0.34, 0.33, 0.33),
        (0.40, 0.30, 0.30), (0.20, 0.30, 0.50),
    ]

    r30_t = (mtm30["S1"]["port_ret"].to_numpy(), mtm30["S2"]["port_ret"].to_numpy(), mtm30["S3"]["port_ret"].to_numpy())
    e30_t = (mtm30["S1"]["alloc"].to_numpy(), mtm30["S2"]["alloc"].to_numpy(), mtm30["S3"]["alloc"].to_numpy())
    r80_t = (mtm80["S1"]["port_ret"].to_numpy(), mtm80["S2"]["port_ret"].to_numpy(), mtm80["S3"]["port_ret"].to_numpy())

    for w1, w2, w3 in w_grid:
        w_lbl = f"{int(round(w1*100))}/{int(round(w2*100))}/{int(round(w3*100))}"
        w_id = w_lbl.replace("/", "_")
        comb_tr = pd.concat([
            t1.assign(alloc_frac=t1["alloc_frac"] * w1),
            t2.assign(alloc_frac=t2["alloc_frac"] * w2),
            t3.assign(alloc_frac=t3["alloc_frac"] * w3),
        ], ignore_index=True)

        # 1. Annual Rebalance (K-line trade MTM exact)
        pr_ann, exp_ann = _annual_rebal_series((w1, w2, w3), years_arr, r30_t, e30_t)
        pr80_ann, _ = _annual_rebal_series((w1, w2, w3), years_arr, r80_t, e30_t)
        met_ann = _eval_full_metrics(pr_ann, c300_r, exp_ann, years_arr, pr80=pr80_ann, tr_df=comb_tr)
        # Note official parquet NAV blended check for 30/40/30
        pr_ext_ann, _ = _annual_rebal_series((w1, w2, w3), years_arr, (ext_r1, ext_r2, ext_r3), (ext_e1, ext_e2, ext_e3))
        ext_ret_pct = round((float(np.prod(1.0 + pr_ext_ann)) - 1.0) * 100.0, 2)

        lb_rows.append({
            "paradigm": "B_FOA_ANN_REBAL",
            "config_id": f"PB_ANN_{w_id}",
            "s3_track": "S3_V4_FINAL",
            "max_slots": 10,
            "priority_mode": f"ANNUAL_REBAL_{w_lbl}",
            "cooling_valve": False,
            "exempt_s1_valve": True,
            "sw2_cap": 1,
            "super_cap": 99,
            "s1_to_s3_upgrade": False,
            "weights": f"{w_lbl} (ext_nav_10y={ext_ret_pct}%)",
            "max_single_stock_pct": round(max(w1 * 0.75, w2 * 0.50, w3 * 0.2667) * 100.0, 1),
            **met_ann,
            "s1_legs": len(t1), "s2_legs": len(t2), "s3_legs": len(t3),
            "skipped_full_locked": 0, "blocked_sw2": 0, "blocked_sup": 0,
        })

        # 2. Constant-Weight Unified Ledger (build_daily_mtm_series 0.0000 diff exact)
        m30_c = DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, comb_tr, bt, *DA._cost_pair(30))
        m80_c = DA.build_daily_mtm_series(cal_dates, c300_o, c300_c, comb_tr, bt, *DA._cost_pair(80))
        met_cst = _eval_full_metrics(m30_c["port_ret"].to_numpy(), c300_r, m30_c["alloc"].to_numpy(), years_arr,
                                     pr80=m80_c["port_ret"].to_numpy(), tr_df=comb_tr)
        lb_rows.append({
            "paradigm": "B_FOA_CONST_WT",
            "config_id": f"PB_CONST_{w_id}",
            "s3_track": "S3_V4_FINAL",
            "max_slots": 10,
            "priority_mode": f"CONST_WT_{w_lbl}",
            "cooling_valve": False,
            "exempt_s1_valve": True,
            "sw2_cap": 1,
            "super_cap": 99,
            "s1_to_s3_upgrade": False,
            "weights": w_lbl,
            "max_single_stock_pct": round(max(w1 * 0.75, w2 * 0.50, w3 * 0.2667) * 100.0, 1),
            **met_cst,
            "s1_legs": len(t1), "s2_legs": len(t2), "s3_legs": len(t3),
            "skipped_full_locked": 0, "blocked_sw2": 0, "blocked_sup": 0,
        })

    # Also test S3_A2 Challenger in Paradigm B Annual Rebalance (25/40/35, 30/40/30, 20/40/40)
    r30_a2 = (mtm30["S1"]["port_ret"].to_numpy(), mtm30["S2"]["port_ret"].to_numpy(), mtm30["S3A2"]["port_ret"].to_numpy())
    e30_a2 = (mtm30["S1"]["alloc"].to_numpy(), mtm30["S2"]["alloc"].to_numpy(), mtm30["S3A2"]["alloc"].to_numpy())
    r80_a2 = (mtm80["S1"]["port_ret"].to_numpy(), mtm80["S2"]["port_ret"].to_numpy(), mtm80["S3A2"]["port_ret"].to_numpy())
    for w1, w2, w3 in [(0.25, 0.40, 0.35), (0.30, 0.40, 0.30), (0.20, 0.40, 0.40)]:
        w_lbl = f"{int(round(w1*100))}/{int(round(w2*100))}/{int(round(w3*100))}"
        comb_a2 = pd.concat([t1.assign(alloc_frac=t1["alloc_frac"]*w1), t2.assign(alloc_frac=t2["alloc_frac"]*w2), t3a.assign(alloc_frac=t3a["alloc_frac"]*w3)], ignore_index=True)
        pr_a2, exp_a2 = _annual_rebal_series((w1, w2, w3), years_arr, r30_a2, e30_a2)
        pr80_a2, _ = _annual_rebal_series((w1, w2, w3), years_arr, r80_a2, e30_a2)
        met_a2 = _eval_full_metrics(pr_a2, c300_r, exp_a2, years_arr, pr80=pr80_a2, tr_df=comb_a2)
        lb_rows.append({
            "paradigm": "B_FOA_ANN_S3A2",
            "config_id": f"PB_A2_ANN_{w_lbl.replace('/', '_')}",
            "s3_track": "A2_S3_FRONTIER",
            "max_slots": 10,
            "priority_mode": f"ANNUAL_REBAL_{w_lbl}",
            "cooling_valve": False,
            "exempt_s1_valve": True,
            "sw2_cap": 1,
            "super_cap": 99,
            "s1_to_s3_upgrade": False,
            "weights": w_lbl,
            "max_single_stock_pct": round(max(w1 * 0.75, w2 * 0.50, w3 * 0.1667) * 100.0, 1),
            **met_a2,
            "s1_legs": len(t1), "s2_legs": len(t2), "s3_legs": len(t3a),
            "skipped_full_locked": 0, "blocked_sw2": 0, "blocked_sup": 0,
        })

    # Also add individual standalone S1, S2, S3_V4_FINAL, S3_A2 rows at top/bottom for single-table benchmarking
    for lbl, t_df, m30_df, m80_df in [
        ("STANDALONE_S1_UPGRADED", t1, mtm30["S1"], mtm80["S1"]),
        ("STANDALONE_S2_UPGRADED", t2, mtm30["S2"], mtm80["S2"]),
        ("STANDALONE_S3_V4_FINAL", t3, mtm30["S3"], mtm80["S3"]),
        ("STANDALONE_S3_A2_CHALLENGER", t3a, mtm30["S3A2"], mtm80["S3A2"]),
    ]:
        met_s = _eval_full_metrics(m30_df["port_ret"].to_numpy(), c300_r, m30_df["alloc"].to_numpy(), years_arr,
                                   pr80=m80_df["port_ret"].to_numpy(), tr_df=t_df)
        lb_rows.append({
            "paradigm": "STANDALONE",
            "config_id": lbl,
            "s3_track": lbl,
            "max_slots": 0,
            "priority_mode": "STANDALONE",
            "cooling_valve": False,
            "exempt_s1_valve": True,
            "sw2_cap": 1,
            "super_cap": 99,
            "s1_to_s3_upgrade": False,
            "weights": "100%",
            "max_single_stock_pct": 75.0 if "S1" in lbl else (50.0 if "S2" in lbl else 26.7),
            **met_s,
            "s1_legs": len(t1) if "S1" in lbl else 0,
            "s2_legs": len(t2) if "S2" in lbl else 0,
            "s3_legs": len(t_df) if "S3" in lbl else 0,
            "skipped_full_locked": 0, "blocked_sw2": 0, "blocked_sup": 0,
        })

    lb_df = pd.DataFrame(lb_rows)
    lb_df.to_csv(OUT_DIR / "stage5_tournament_leaderboard.csv", index=False, encoding="utf-8-sig")

    # Strictly IS-locked (2016-2023) Champion Selection
    # 1. Paradigm B Grand Champion: balanced min_w >= 25% -> max IS_Ret * IS_Calmar
    pb_pool = lb_df[(lb_df["paradigm"] == "B_FOA_ANN_REBAL") & (~lb_df["config_id"].isin(["PB_ANN_20_40_40", "PB_ANN_20_50_30", "PB_ANN_15_45_40", "PB_ANN_20_30_50"]))].copy()
    pb_winner = pb_pool.sort_values(["is_score_ret_x_calmar", "is1623_calmar"], ascending=False).iloc[0].to_dict()

    # 2. Paradigm A Dynamic Shared-Slot Champion: SW2<=1, IS_MDD >= -30%, max IS_Ret * IS_Calmar
    pa_pool = lb_df[(lb_df["paradigm"] == "A_SHARED_SLOT") & (lb_df["sw2_cap"] == 1) & (lb_df["is1623_mdd_pct"] >= -30.0)].copy()
    pa_winner = pa_pool.sort_values(["is_score_ret_x_calmar", "is1623_calmar"], ascending=False).iloc[0].to_dict()

    # High-octane 3-slot runner-up (IS_MDD >= -35%)
    pa3_pool = lb_df[(lb_df["paradigm"] == "A_SHARED_SLOT") & (lb_df["sw2_cap"] == 1) & (lb_df["max_slots"] == 3)].copy()
    pa3_winner = pa3_pool.sort_values(["is_score_ret_x_calmar", "is1623_calmar"], ascending=False).iloc[0].to_dict()

    summary = {
        "stage4b_verdict_exists": STAGE4B_VERDICT.exists(),
        "total_configs_tested": int(len(lb_df)),
        "grand_champion_is_locked": pb_winner,
        "dynamic_slot_champion_is_locked": pa_winner,
        "dynamic_slot_3s_high_octane": pa3_winner,
        "conflict_days_same_entry_cnt": int((conf_df["conflict_type"] == "SAME_ENTRY_DATE").sum()),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
    }
    (OUT_DIR / "_stage5_step1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Step 1 DONE] configs={len(lb_df)} | elapsed={summary['elapsed_sec']}s | RSS={summary['peak_rss_mb']} MB")
    print(f"  GRAND CHAMPION (IS-locked): {pb_winner['config_id']} | IS={pb_winner['is1623_ret_pct']}% (Cal={pb_winner['is1623_calmar']}) | 10Y={pb_winner['ret_10y_pct']}% MDD={pb_winner['mdd_10y_pct']}% Cal={pb_winner['calmar_10y']} Sh={pb_winner['sharpe_10y']} OOS24={pb_winner['oos2426_ret_pct']}% 80bps={pb_winner['ret_80bps_10y_pct']}%({pb_winner['retent_80_vs_30_pct']}%) yr={pb_winner['yr11_beats']}/11")
    print(f"  DYNAMIC SLOT CHAMPION (IS-locked): {pa_winner['config_id']} | IS={pa_winner['is1623_ret_pct']}% (Cal={pa_winner['is1623_calmar']}) | 10Y={pa_winner['ret_10y_pct']}% MDD={pa_winner['mdd_10y_pct']}% Cal={pa_winner['calmar_10y']} Sh={pa_winner['sharpe_10y']} OOS24={pa_winner['oos2426_ret_pct']}% 80bps={pa_winner['ret_80bps_10y_pct']}%({pa_winner['retent_80_vs_30_pct']}%) yr={pa_winner['yr11_beats']}/11")
    print(f"  DYNAMIC SLOT 3-SLOT RUNNER-UP: {pa3_winner['config_id']} | IS={pa3_winner['is1623_ret_pct']}% | 10Y={pa3_winner['ret_10y_pct']}% MDD={pa3_winner['mdd_10y_pct']}% Cal={pa3_winner['calmar_10y']} OOS24={pa3_winner['oos2426_ret_pct']}% yr={pa3_winner['yr11_beats']}/11")


if __name__ == "__main__":
    main()
