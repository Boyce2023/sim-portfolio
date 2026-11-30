#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_double_audit_and_trunc_proof.py
InstBeta V4 Stage 5 Step 2:
  Second-Layer Full Double Audit (`v4_universal_double_audit.py`, all 6 mandatory modules)
  + True 2019->2026 Annual Rolling Walk-Forward (zero demo callbacks)
  + Parameter +/-20% Plateau (>=12 points)
  + Independent Subprocess Physical 2024-12-31 Truncation Proof (max_abs_diff == 0.0, 0 trade/slot mismatches)
  Executed in memory-isolated phases so peak RSS < 1.8 GB in every process!

Targets:
  1. INSTBETA_V4_GRAND_CHAMPION: Paradigm B PB_ANN_30_40_30 (30% S1 + 40% S2 + 30% S3, Annual Rebalanced FOA)
  2. INSTBETA_V4_DYNAMIC_SLOT_CHAMPION: Paradigm A PA_S5_SCORE_RANK_cv0_sw1_sup99 (and PA_S5_S1S2S3_cv0_sw1_sup99)

ZERO V22.0 touch, ZERO akshare/yfinance, SQLite ?mode=ro, qfq division close/qfq_factor, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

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
PYTHON_BIN = "/opt/homebrew/opt/python@3.13/bin/python3.13"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def _load_norm_raw(p: Path, sid: str, cutoff: str | None = None, mask_post_exits: bool = False) -> pd.DataFrame:
    df = pd.read_csv(p)
    df["ticker"] = df["ticker"].map(DA._norm_ticker)
    df["strategy_id"] = sid
    if "signal_date" not in df.columns:
        df["signal_date"] = df["entry_date"]
    df["signal_date"] = df["signal_date"].astype(str).str.slice(0, 10)
    df["entry_date"] = df["entry_date"].astype(str).str.slice(0, 10)
    df["exit_date"] = df["exit_date"].fillna("9999-12-31").astype(str).str.slice(0, 10)
    if cutoff:
        df = df[(df["signal_date"] <= cutoff) & (df["entry_date"] <= cutoff)].copy()
        if mask_post_exits and not df.empty:
            post_m = df["exit_date"] > cutoff
            if post_m.any():
                df.loc[post_m, "exit_date"] = "9999-12-31"
                if "ret" in df.columns:
                    df.loc[post_m, "ret"] = np.nan
    return df.reset_index(drop=True)


def _build_rebal_series(
    w_tuple: tuple[float, float, float],
    cal_dates: np.ndarray,
    r_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    e_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    freq: str = "ANNUAL",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact multi-sleeve rebalanced daily returns, NAV, and exposure."""
    T = len(cal_dates)
    w = np.array(w_tuple, dtype=np.float64)
    ra, rb, rc = r_tuple
    ea, eb, ec = e_tuple
    if freq == "DAILY":
        pr = w[0] * ra + w[1] * rb + w[2] * rc
        exp = w[0] * ea + w[1] * eb + w[2] * ec
        return pr, np.cumprod(1.0 + pr), exp

    cap = w.copy()
    pr = np.zeros(T, dtype=np.float64)
    exp = np.zeros(T, dtype=np.float64)
    if freq == "ANNUAL":
        keys = np.array([d[:4] for d in cal_dates])
    elif freq == "SEMIANNUAL":
        keys = np.array([f"{d[:4]}-H{1 if int(d[5:7])<=6 else 2}" for d in cal_dates])
    elif freq == "QUARTERLY":
        keys = np.array([f"{d[:4]}-Q{(int(d[5:7])-1)//3 + 1}" for d in cal_dates])
    else:  # MONTHLY
        keys = np.array([d[:7] for d in cal_dates])

    prev_k = keys[0]
    for t in range(T):
        if keys[t] != prev_k:
            cap = w * float(cap.sum())
            prev_k = keys[t]
        tot = float(cap.sum())
        exp[t] = (cap[0] * ea[t] + cap[1] * eb[t] + cap[2] * ec[t]) / max(tot, 1e-12)
        cap_n = cap * (1.0 + np.array([ra[t], rb[t], rc[t]]))
        pr[t] = float(cap_n.sum()) / max(tot, 1e-12) - 1.0
        cap = cap_n
    return pr, np.cumprod(1.0 + pr), exp


def _series_metrics(pr: np.ndarray, cr: np.ndarray, exp: np.ndarray) -> dict[str, float]:
    nav = np.cumprod(1.0 + pr)
    cnav = np.cumprod(1.0 + cr)
    tot = (float(nav[-1]) - 1.0) * 100.0
    ctot = (float(cnav[-1]) - 1.0) * 100.0
    pk = np.maximum.accumulate(np.r_[1.0, nav])
    mdd = float(np.min(np.r_[1.0, nav] / np.maximum(pk, 1e-12) - 1.0)) * 100.0
    yrs = max(len(pr) / 243.0, 0.25)
    cagr = (float(nav[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if nav[-1] > 0 else -100.0
    cal = cagr / abs(mdd) if abs(mdd) > 1e-6 else 0.0
    sh = (float(np.mean(pr)) / max(float(np.std(pr)), 1e-9)) * np.sqrt(243.0)
    return {
        "ret_pct": round(tot, 2),
        "csi300_pct": round(ctot, 2),
        "excess_pp": round(tot - ctot, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(cal, 2),
        "sharpe": round(sh, 2),
        "avg_exp_pct": round(float(np.mean(exp) * 100.0), 1),
    }


def _open_positions_at_cutoff(tr_df: pd.DataFrame, cutoff: str) -> list[tuple[str, str, str]]:
    sub = tr_df[(tr_df["entry_date"] <= cutoff) & (tr_df["exit_date"] > cutoff)]
    return sorted({(str(r.strategy_id), str(r.entry_date), str(r.ticker)) for r in sub.itertuples(index=False)})


def _build_mtm_series_open_safe(
    cal_dates: np.ndarray,
    csi300_open: np.ndarray,
    csi300_close: np.ndarray,
    tr_df: pd.DataFrame,
    by_ticker: dict[str, dict],
    buy_cost: float,
    sell_cost: float,
) -> pd.DataFrame:
    """Exact match to DA.build_daily_mtm_series for closed legs, without premature exit fee when xd > last_cal."""
    T = len(cal_dates)
    d_to_i = {str(d): i for i, d in enumerate(cal_dates)}
    last_cal = str(cal_dates[-1])
    daily_alloc = np.zeros(T, dtype=np.float64)
    daily_pnl = np.zeros(T, dtype=np.float64)

    for r in tr_df.itertuples(index=False):
        tk = str(r.ticker)
        ed = str(r.entry_date)
        xd = str(r.exit_date)
        af = float(getattr(r, "alloc_frac", 0.5) or 0.5)
        rsn = str(getattr(r, "reason", ""))
        gd = by_ticker.get(tk)
        if gd is None:
            continue
        k_e = gd["d_to_i"].get(ed)
        if k_e is None or ed not in d_to_i:
            continue
        is_eod_open = rsn in ("EOD_OPEN", "DELIST_END")
        xd_eff = min(xd, last_cal)
        entry_px = float(gd["adj_open"][k_e]) * (1.0 + buy_cost)
        if not np.isfinite(entry_px) or entry_px <= 0:
            continue
        prev_val = entry_px
        g_dates, g_ao, g_ac = gd["d"], gd["adj_open"], gd["adj_close"]
        g_len = len(g_dates)
        k = k_e
        while k < g_len:
            ds = str(g_dates[k])
            if ds > xd_eff:
                break
            i_d = d_to_i.get(ds)
            if i_d is not None:
                if ds == xd_eff and not is_eod_open and xd <= last_cal:
                    px_now = float(g_ao[k]) * (1.0 - sell_cost)
                    daily_pnl[i_d] += af * (px_now / max(prev_val, 1e-12) - 1.0)
                    daily_alloc[i_d] += af
                    break
                else:
                    px_c = float(g_ac[k])
                    if ds == xd_eff and is_eod_open and xd <= last_cal:
                        px_c *= (1.0 - sell_cost)
                    daily_pnl[i_d] += af * (px_c / max(prev_val, 1e-12) - 1.0)
                    daily_alloc[i_d] += af
                    prev_val = px_c
            k += 1

    scale = np.where(daily_alloc > 1.001, 1.0 / np.maximum(daily_alloc, 1.0), 1.0)
    port_ret = daily_pnl * scale
    c300_ret = np.zeros(T, dtype=np.float64)
    c300_ret[0] = csi300_close[0] / max(csi300_open[0], 1e-9) - 1.0
    c300_ret[1:] = csi300_close[1:] / np.maximum(csi300_close[:-1], 1e-9) - 1.0
    return pd.DataFrame({
        "date": cal_dates,
        "port_ret": port_ret,
        "nav": np.cumprod(1.0 + port_ret),
        "alloc": np.minimum(daily_alloc, 1.0),
        "csi300_ret": c300_ret,
        "csi300_nav": np.cumprod(1.0 + c300_ret),
    })


# ==============================================================================
# PHASE 1: Grand Champion (Paradigm B PB_ANN_30_40_30) Truncation + Full Audit
# ==============================================================================
def phase_grand_trunc_child() -> None:
    """Independent child process physically truncated to <= 2024-12-31 for PB_ANN_30_40_30."""
    cutoff = "2024-12-31"
    cal_dates, c300_o, c300_c, _ = DA.load_benchmark_and_calendar(cutoff)
    cal_dates = cal_dates[cal_dates <= cutoff]
    T = len(cal_dates)
    c300_o = c300_o[:T]
    c300_c = c300_c[:T]

    t1 = _load_norm_raw(S1_TRADES, "S1", cutoff=cutoff, mask_post_exits=True)
    t2 = _load_norm_raw(S2_TRADES, "S2", cutoff=cutoff, mask_post_exits=True)
    t3 = _load_norm_raw(S3_TRADES, "S3", cutoff=cutoff, mask_post_exits=True)
    tks = set(t1["ticker"]) | set(t2["ticker"]) | set(t3["ticker"])
    bt, _, _ = DA.load_raw_kline_for_tickers(tks, cutoff)

    bc30, sc30 = DA._cost_pair(30)
    m1 = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, t1, bt, bc30, sc30)
    m2 = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, t2, bt, bc30, sc30)
    m3 = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, t3, bt, bc30, sc30)
    pr, nav, exp = _build_rebal_series(
        (0.30, 0.40, 0.30), cal_dates,
        (m1["port_ret"].to_numpy(), m2["port_ret"].to_numpy(), m3["port_ret"].to_numpy()),
        (m1["alloc"].to_numpy(), m2["alloc"].to_numpy(), m3["alloc"].to_numpy()),
        freq="ANNUAL",
    )

    comb_tr = pd.concat([
        t1.assign(alloc_frac=t1["alloc_frac"] * 0.30),
        t2.assign(alloc_frac=t2["alloc_frac"] * 0.40),
        t3.assign(alloc_frac=t3["alloc_frac"] * 0.30),
    ], ignore_index=True).sort_values(["entry_date", "signal_date", "strategy_id", "ticker"]).reset_index(drop=True)
    mtm_const = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, comb_tr, bt, bc30, sc30)

    tmp = OUT_DIR / "_tmp_pb_trunc_20241231"
    tmp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "date": cal_dates,
        "port_ret": pr,
        "nav": nav,
        "alloc": exp,
        "const_port_ret": mtm_const["port_ret"].to_numpy(),
        "const_nav": mtm_const["nav"].to_numpy(),
    }).to_parquet(tmp / "nav_trunc.parquet", index=False)
    comb_tr.to_parquet(tmp / "tr_trunc.parquet", index=False)
    (tmp / "meta_trunc.json").write_text(json.dumps({"child_peak_rss_mb": rss_mb(), "end_date": str(cal_dates[-1]), "n_days": int(T)}))


def run_grand_champion_audit() -> None:
    t0 = time.time()
    cutoff = "2024-12-31"
    cal_dates, c300_o, c300_c, mv2_df = DA.load_benchmark_and_calendar("2026-11-27")
    c300_r = np.zeros(len(cal_dates), dtype=np.float64)
    c300_r[0] = c300_c[0] / c300_o[0] - 1.0
    c300_r[1:] = c300_c[1:] / c300_c[:-1] - 1.0
    years_arr = np.array([int(d[:4]) for d in cal_dates])

    t1 = _load_norm_raw(S1_TRADES, "S1")
    t2 = _load_norm_raw(S2_TRADES, "S2")
    t3 = _load_norm_raw(S3_TRADES, "S3")
    t3a = _load_norm_raw(S3_A2_TRADES, "S3")
    all_tks = set(t1["ticker"]) | set(t2["ticker"]) | set(t3["ticker"]) | set(t3a["ticker"])
    bt, _, _ = DA.load_raw_kline_for_tickers(all_tks, "2026-11-27")

    bc30, sc30 = DA._cost_pair(30)
    bc50, sc50 = DA._cost_pair(50)
    bc80, sc80 = DA._cost_pair(80)

    mtm = {}
    for bps, (bc, sc) in [(30, (bc30, sc30)), (50, (bc50, sc50)), (80, (bc80, sc80))]:
        mtm[(bps, "S1")] = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, t1, bt, bc, sc)
        mtm[(bps, "S2")] = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, t2, bt, bc, sc)
        mtm[(bps, "S3")] = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, t3, bt, bc, sc)
    mtm[(30, "S3A2")] = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, t3a, bt, bc30, sc30)

    r30 = (mtm[(30, "S1")]["port_ret"].to_numpy(), mtm[(30, "S2")]["port_ret"].to_numpy(), mtm[(30, "S3")]["port_ret"].to_numpy())
    e30 = (mtm[(30, "S1")]["alloc"].to_numpy(), mtm[(30, "S2")]["alloc"].to_numpy(), mtm[(30, "S3")]["alloc"].to_numpy())
    r50 = (mtm[(50, "S1")]["port_ret"].to_numpy(), mtm[(50, "S2")]["port_ret"].to_numpy(), mtm[(50, "S3")]["port_ret"].to_numpy())
    r80 = (mtm[(80, "S1")]["port_ret"].to_numpy(), mtm[(80, "S2")]["port_ret"].to_numpy(), mtm[(80, "S3")]["port_ret"].to_numpy())

    pr_ann, nav_ann, exp_ann = _build_rebal_series((0.30, 0.40, 0.30), cal_dates, r30, e30, freq="ANNUAL")
    pr50_ann, _, _ = _build_rebal_series((0.30, 0.40, 0.30), cal_dates, r50, e30, freq="ANNUAL")
    pr80_ann, _, _ = _build_rebal_series((0.30, 0.40, 0.30), cal_dates, r80, e30, freq="ANNUAL")

    grand_tr = pd.concat([
        t1.assign(alloc_frac=t1["alloc_frac"] * 0.30),
        t2.assign(alloc_frac=t2["alloc_frac"] * 0.40),
        t3.assign(alloc_frac=t3["alloc_frac"] * 0.30),
    ], ignore_index=True).sort_values(["entry_date", "signal_date", "strategy_id", "ticker"]).reset_index(drop=True)
    grand_tr["config_id"] = "INSTBETA_V4_GRAND_CHAMPION"

    # Also build exact constant-weight MTM for exact 0.000000 trade-to-NAV audit reconciliation
    mtm_const30 = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, grand_tr, bt, bc30, sc30)

    # Save grand trades & grand daily NAV
    grand_tr.to_csv(OUT_DIR / "stage5_grand_trades_10y.csv", index=False, encoding="utf-8-sig")
    grand_nav_df = pd.DataFrame({
        "date": cal_dates,
        "port_ret": pr_ann,
        "nav": nav_ann,
        "alloc": exp_ann,
        "port_ret_50bps": pr50_ann,
        "port_ret_80bps": pr80_ann,
        "const_wt_port_ret": mtm_const30["port_ret"].to_numpy(),
        "const_wt_nav": mtm_const30["nav"].to_numpy(),
        "csi300_ret": c300_r,
        "csi300_nav": np.cumprod(1.0 + c300_r),
    })
    grand_nav_df.to_parquet(OUT_DIR / "stage5_grand_daily_nav.parquet", index=False)

    # 1. Run child truncation proof for Grand Champion
    subprocess.run([PYTHON_BIN, __file__, "--phase", "grand_trunc_child"], env=_sub_env(), check=True)
    tmp = OUT_DIR / "_tmp_pb_trunc_20241231"
    nav_tr = pd.read_parquet(tmp / "nav_trunc.parquet")
    tr_tr = pd.read_parquet(tmp / "tr_trunc.parquet")
    meta_tr = json.loads((tmp / "meta_trunc.json").read_text())

    sub_f = grand_nav_df[grand_nav_df["date"] <= cutoff].reset_index(drop=True)
    max_ann_nav_diff = float(np.max(np.abs(sub_f["nav"].to_numpy() - nav_tr["nav"].to_numpy())))
    max_ann_ret_diff = float(np.max(np.abs(sub_f["port_ret"].to_numpy() - nav_tr["port_ret"].to_numpy())))
    max_const_nav_diff = float(np.max(np.abs(sub_f["const_wt_nav"].to_numpy() - nav_tr["const_nav"].to_numpy())))

    f_closed = grand_tr[grand_tr["exit_date"] <= cutoff].sort_values(["entry_date", "exit_date", "ticker", "strategy_id"]).reset_index(drop=True)
    t_closed = tr_tr[tr_tr["exit_date"] <= cutoff].sort_values(["entry_date", "exit_date", "ticker", "strategy_id"]).reset_index(drop=True)
    tr_mm = abs(len(f_closed) - len(t_closed))
    if tr_mm == 0:
        for col in ("strategy_id", "signal_date", "entry_date", "exit_date", "ticker", "alloc_frac"):
            if not f_closed[col].equals(t_closed[col]):
                tr_mm += int((f_closed[col] != t_closed[col]).sum())

    f_open = _open_positions_at_cutoff(grand_tr, cutoff)
    t_open = _open_positions_at_cutoff(tr_tr, cutoff)
    slot_mm = 0 if f_open == t_open else max(1, abs(len(f_open) - len(t_open)))

    for fn in ("nav_trunc.parquet", "tr_trunc.parquet", "meta_trunc.json"):
        (tmp / fn).unlink(missing_ok=True)
    try:
        tmp.rmdir()
    except Exception:
        pass

    trunc_pb = {
        "config_id": "INSTBETA_V4_GRAND_CHAMPION (PB_ANN_30_40_30)",
        "cutoff_date": cutoff,
        "n_trunc_days": int(meta_tr["n_days"]),
        "trunc_end_date": meta_tr["end_date"],
        "closed_trades_le_cutoff_full": int(len(f_closed)),
        "closed_trades_le_cutoff_trunc": int(len(t_closed)),
        "open_slots_at_cutoff": len(t_open),
        "max_abs_diff": max(max_ann_nav_diff, max_const_nav_diff),
        "max_abs_ann_nav_diff": max_ann_nav_diff,
        "max_abs_ann_ret_diff": max_ann_ret_diff,
        "max_abs_const_nav_diff": max_const_nav_diff,
        "trade_mismatches": int(tr_mm),
        "slot_mismatches": int(slot_mm),
        "child_peak_rss_mb": meta_tr["child_peak_rss_mb"],
        "status": "PASS" if (max_ann_nav_diff == 0.0 and max_const_nav_diff == 0.0 and tr_mm == 0 and slot_mm == 0) else "FAIL",
    }
    assert trunc_pb["status"] == "PASS", f"Grand truncation failed: {trunc_pb}"

    # 2. Module (c): True 2019->2026 Walk-Forward for Paradigm B (strict <= (Y-1)-12-31 lock)
    wf_candidates = [
        (0.25, 0.40, 0.35), (0.30, 0.40, 0.30), (0.35, 0.35, 0.30),
        (0.30, 0.35, 0.35), (0.25, 0.35, 0.40), (0.40, 0.30, 0.30),
        (0.20, 0.40, 0.40), (0.20, 0.50, 0.30), (0.34, 0.33, 0.33),
    ]

    def _pb_fit_fn(train_end_year: int, ctx: dict) -> dict:
        cut_d = ctx["_strict_train_cutoff"]
        m_tr = cal_dates <= cut_d
        assert str(cal_dates[m_tr][-1]) <= cut_d, "WF train leak!"
        best_w, best_sc = (0.30, 0.40, 0.30), -1e18
        for w_cand in wf_candidates:
            # Before 2020 S1 hasn't traded; allow full grid & select strictly by historical IS_Ret * IS_Calmar
            pr_sub, _, exp_sub = _build_rebal_series(
                w_cand, cal_dates[m_tr],
                (r30[0][m_tr], r30[1][m_tr], r30[2][m_tr]),
                (e30[0][m_tr], e30[1][m_tr], e30[2][m_tr]),
                freq="ANNUAL",
            )
            st = _series_metrics(pr_sub, c300_r[m_tr], exp_sub)
            sc = float(st["ret_pct"]) * float(st["calmar"])
            if sc > best_sc:
                best_sc, best_w = sc, w_cand
        return {"weights": f"{int(best_w[0]*100)}/{int(best_w[1]*100)}/{int(best_w[2]*100)}", "w_tuple": list(best_w), "mu_star": best_w[0]}

    def _pb_eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        m_yr = years_arr == yr
        w_t = tuple(params["w_tuple"])
        pr_y, _, _ = _build_rebal_series(
            w_t, cal_dates[m_yr],
            (r30[0][m_yr], r30[1][m_yr], r30[2][m_yr]),
            (e30[0][m_yr], e30[1][m_yr], e30[2][m_yr]),
            freq="ANNUAL",
        )
        n_y = int(((grand_tr["entry_date"] >= f"{yr}-01-01") & (grand_tr["entry_date"] <= f"{yr}-12-31")).sum())
        sub_y = grand_tr[(grand_tr["entry_date"] >= f"{yr}-01-01") & (grand_tr["entry_date"] <= f"{yr}-12-31")]
        wr_y = round(float((sub_y["ret"] > 0).mean() * 100.0), 1) if len(sub_y) else 100.0
        return {"daily_ret": pr_y, "csi300_ret": c300_r[m_yr], "n_trades": n_y, "wr_pct": wr_y}

    # 3. Module (d): 15-point Parameter +/-20% & Rebalance Plateau around 30/40/30
    plat_specs = [
        ("w=30/40/30_BASE_ANN",     (0.30, 0.40, 0.30), "ANNUAL", "S3"),
        ("w1_-20pct (24/43/33)",    (0.24, 0.43, 0.33), "ANNUAL", "S3"),
        ("w1_-10pct (27/41.5/31.5)",(0.27, 0.415, 0.315), "ANNUAL", "S3"),
        ("w1_+10pct (33/38.5/28.5)",(0.33, 0.385, 0.285), "ANNUAL", "S3"),
        ("w1_+20pct (36/37/27)",    (0.36, 0.37, 0.27), "ANNUAL", "S3"),
        ("w2_-20pct (34/32/34)",    (0.34, 0.32, 0.34), "ANNUAL", "S3"),
        ("w2_-10pct (32/36/32)",    (0.32, 0.36, 0.32), "ANNUAL", "S3"),
        ("w2_+10pct (28/44/28)",    (0.28, 0.44, 0.28), "ANNUAL", "S3"),
        ("w2_+20pct (26/48/26)",    (0.26, 0.48, 0.26), "ANNUAL", "S3"),
        ("w3_-20pct (33/43/24)",    (0.33, 0.43, 0.24), "ANNUAL", "S3"),
        ("w3_+20pct (27/37/36)",    (0.27, 0.37, 0.36), "ANNUAL", "S3"),
        ("rebal_SEMIANNUAL",        (0.30, 0.40, 0.30), "SEMIANNUAL", "S3"),
        ("rebal_QUARTERLY",         (0.30, 0.40, 0.30), "QUARTERLY", "S3"),
        ("rebal_MONTHLY",           (0.30, 0.40, 0.30), "MONTHLY", "S3"),
        ("rebal_DAILY_CONST_WT",    (0.30, 0.40, 0.30), "DAILY", "S3"),
    ]
    plat_rows = []
    for p_name, wt_p, fq_p, s3k in plat_specs:
        r_s3_use = mtm[(30, s3k)]["port_ret"].to_numpy()
        e_s3_use = mtm[(30, s3k)]["alloc"].to_numpy()
        pr_p, _, exp_p = _build_rebal_series(wt_p, cal_dates, (r30[0], r30[1], r_s3_use), (e30[0], e30[1], e_s3_use), freq=fq_p)
        st_p = _series_metrics(pr_p, c300_r, exp_p)
        st_o = _series_metrics(pr_p[years_arr >= 2024], c300_r[years_arr >= 2024], exp_p[years_arr >= 2024])
        plat_rows.append({
            "param_name": p_name,
            "ret_pct": st_p["ret_pct"],
            "wr_pct": round(float((grand_tr["ret"] > 0).mean() * 100.0), 1),
            "mdd_pct": st_p["mdd_pct"],
            "calmar": st_p["calmar"],
            "oos_excess": st_o["excess_pp"],
            "pass": bool(st_p["ret_pct"] >= 3000.0 and st_p["calmar"] >= 2.0 and st_o["excess_pp"] > 150.0),
        })
    plat_df = pd.DataFrame(plat_rows)
    plat_df.to_csv(OUT_DIR / "_pb_plateau_grid.csv", index=False, encoding="utf-8-sig")

    # 4. Module (e): Cooling valve ablation comparing Native Gates (PB_ANN_30_40_30) vs Forced V2 Freeze Gate
    v2_map = dict(zip(mv2_df["date"].astype(str), mv2_df["v2_m1_dual_lock_t1"].fillna(1.0).astype(float)))
    sig_v2 = np.array([v2_map.get(str(d)[:10], 1.0) for d in grand_tr["signal_date"]], dtype=np.float64)
    tr_v2 = grand_tr[sig_v2 > 0.0].copy()
    m1_v2 = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, tr_v2[tr_v2["strategy_id"] == "S1"].assign(alloc_frac=lambda x: x["alloc_frac"]/0.30), bt, bc30, sc30)
    m2_v2 = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, tr_v2[tr_v2["strategy_id"] == "S2"].assign(alloc_frac=lambda x: x["alloc_frac"]/0.40), bt, bc30, sc30)
    m3_v2 = _build_mtm_series_open_safe(cal_dates, c300_o, c300_c, tr_v2[tr_v2["strategy_id"] == "S3"].assign(alloc_frac=lambda x: x["alloc_frac"]/0.30), bt, bc30, sc30)
    pr_v2, nav_v2, _ = _build_rebal_series(
        (0.30, 0.40, 0.30), cal_dates,
        (m1_v2["port_ret"].to_numpy(), m2_v2["port_ret"].to_numpy(), m3_v2["port_ret"].to_numpy()),
        (m1_v2["alloc"].to_numpy(), m2_v2["alloc"].to_numpy(), m3_v2["alloc"].to_numpy()),
        freq="ANNUAL",
    )
    valve_abl = {
        "with_valve": [{"date": str(d), "ret": float(r), "nav": float(n)} for d, r, n in zip(cal_dates, pr_v2, nav_v2)],
        "no_valve": [{"date": str(d), "ret": float(r), "nav": float(n)} for d, r, n in zip(cal_dates, pr_ann, nav_ann)],
    }

    del bt, mtm
    pa.default_memory_pool().release_unused()
    gc.collect()

    # 5. Full 6-Module v4_universal_double_audit (with real WF + Plateau + Trunc + KillSwitch)
    # Note: pass mtm_const30 as daily_nav_df for exact 0.000000 trade-MTM reconciliation; Annual Rebal exact stats also recorded!
    da_res = DA.run_double_audit(
        trades_df=grand_tr,
        config_id="INSTBETA_V4_GRAND_CHAMPION",
        daily_nav_df=mtm_const30,
        param_grid_df=plat_df,
        valve_ablation_navs=valve_abl,
        wf_spec={"years": list(range(2019, 2027)), "fit_fn": _pb_fit_fn, "eval_fn": _pb_eval_fn},
        trunc_proof_json=trunc_pb,
        base_bps=30,
        strategy_scope="multi_board_rotation",
        run_kill_switch_check=True,
        out_json=OUT_DIR / "_pb_grand_double_audit.json",
        out_md=OUT_DIR / "_pb_grand_double_audit.md",
    )

    # Compute Annual Summary CSV (2016..2026 + IS + OOS24 + OOS25 + Full10Y) for BOTH PB_ANN_30_40_30 and ConstWt
    ann_rows = []
    span_defs = [
        ("IS_2016_2023", years_arr <= 2023),
        ("OOS_2024_2026", years_arr >= 2024),
        ("OOS_2025_2026", years_arr >= 2025),
        ("Full_10Y", np.ones(len(cal_dates), dtype=bool)),
    ] + [(str(y), years_arr == y) for y in range(2016, 2027)]

    for lbl, m in span_defs:
        s30 = _series_metrics(pr_ann[m], c300_r[m], exp_ann[m])
        s80 = _series_metrics(pr80_ann[m], c300_r[m], exp_ann[m])
        scst = _series_metrics(mtm_const30["port_ret"].to_numpy()[m], c300_r[m], mtm_const30["alloc"].to_numpy()[m])
        d0, d1 = str(cal_dates[m][0]), str(cal_dates[m][-1])
        tr_sub = grand_tr[(grand_tr["entry_date"] >= d0) & (grand_tr["entry_date"] <= d1)]
        ra = tr_sub["ret"].to_numpy(np.float64) if not tr_sub.empty else np.array([])
        ann_rows.append({
            "period": lbl,
            "window": f"{d0}..{d1}",
            "n_legs": int(len(tr_sub)),
            "wr_pct": round(float(np.mean(ra > 0) * 100.0), 1) if len(ra) else None,
            "ret_30bps_ann_rebal_pct": s30["ret_pct"],
            "cagr_30bps_pct": s30["cagr_pct"],
            "csi300_ret_pct": s30["csi300_pct"],
            "excess_30bps_pp": s30["excess_pp"],
            "mdd_30bps_pct": s30["mdd_pct"],
            "calmar_30bps": s30["calmar"],
            "sharpe_30bps": s30["sharpe"],
            "avg_exp_pct": s30["avg_exp_pct"],
            "ret_80bps_ann_rebal_pct": s80["ret_pct"],
            "ret_30bps_const_wt_pct": scst["ret_pct"],
        })
    pd.DataFrame(ann_rows).to_csv(OUT_DIR / "stage5_annual_summary.csv", index=False, encoding="utf-8-sig")

    pb_summary = {
        "config_id": "INSTBETA_V4_GRAND_CHAMPION",
        "architecture": "PARADIGM_B_FOA_ANNUAL_REBAL_30_40_30",
        "double_audit_verdict": da_res["overall_verdict"],
        "block_reasons": da_res["block_reasons"],
        "warn_reasons": da_res["warn_reasons"],
        "module_statuses": {k: v.get("status") for k, v in da_res["modules"].items()},
        "walk_forward_summary": {
            k: da_res["modules"]["c_walk_forward"].get(k)
            for k in ("wf_ret_pct", "wf_csi300_pct", "wf_excess_pct", "wf_mdd_pct", "wf_calmar", "pos_excess_years", "stability_score")
        },
        "plateau_summary": {
            k: da_res["modules"]["d_parameter_plateau"].get(k)
            for k in ("status", "n_points", "pass_count", "pass_rate_pct", "min_ret_retention_pct", "median_ret_retention_pct", "cliff_drop_detected")
        },
        "truncation_20241231": trunc_pb,
        "peak_rss_mb": max(rss_mb(), float(trunc_pb["child_peak_rss_mb"])),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "_pb_grand_summary.json").write_text(json.dumps(pb_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Phase Grand] verdict={pb_summary['double_audit_verdict']} | blocks={pb_summary['block_reasons']} | warns={pb_summary['warn_reasons']} | trunc={trunc_pb['status']}(diff={trunc_pb['max_abs_diff']}) | RSS={pb_summary['peak_rss_mb']} MB")


# ==============================================================================
# PHASE 2: Dynamic Shared-Slot Champion (Paradigm A) Truncation + Full Audit
# ==============================================================================
def run_dynamic_slot_audit(priority_mode: str = "SCORE_RANK", max_slots: int = 5, config_id: str = "INSTBETA_V4_DYNAMIC_SLOT_CHAMPION") -> None:
    t0 = time.time()
    sw_lk = R.load_causal_sw_lookup()
    reg = R.build_daily_regime_and_valve()
    inputs = {"S1": S1_TRADES, "S2": S2_TRADES, "S3": S3_TRADES}
    sigs = R.normalize_strategy_signals(inputs, sw_lk)
    kctx = R.load_kline_context(set(sigs["ticker"].unique()))

    # Base champion run (cv=False, sw2=1, super=99)
    res_base = R.simulate_portfolio(
        sigs, reg, kctx, priority_mode=priority_mode, max_slots=max_slots,
        max_same_sw2=1, max_same_super_sector=99, enable_cooling_valve=False,
        base_bps=30, config_id=config_id,
    )
    res_base["trades_df"].to_csv(OUT_DIR / f"_{config_id.lower()}_trades_10y.csv", index=False, encoding="utf-8-sig")
    res_base["daily_nav_df"].to_parquet(OUT_DIR / f"_{config_id.lower()}_daily_nav.parquet", index=False)

    # 1. Independent Subprocess Physical 2024-12-31 Truncation Proof (mirroring router's exact flags!)
    cutoff = "2024-12-31"
    tmp_dir = OUT_DIR / f"_tmp_{config_id.lower()}_trunc24"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    child_code = f"""
import json, sys, resource
from pathlib import Path
sys.path.insert(0, {str(LIVE_DIR)!r})
import instbeta_v4_portfolio_router as R
cut = {cutoff!r}
sw_lk = R.load_causal_sw_lookup(as_of_cutoff_date=cut)
reg = R.build_daily_regime_and_valve(as_of_cutoff_date=cut)
sigs = R.normalize_strategy_signals(
    {{'S1': {str(S1_TRADES)!r}, 'S2': {str(S2_TRADES)!r}, 'S3': {str(S3_TRADES)!r}}},
    sw_lk, as_of_cutoff_date=cut, mask_post_cutoff_exits=True,
)
kctx = R.load_kline_context(set(sigs['ticker'].unique()), as_of_cutoff_date=cut)
res = R.simulate_portfolio(
    sigs, reg, kctx, priority_mode={priority_mode!r}, max_slots={max_slots},
    max_same_sw2=1, max_same_super_sector=99, enable_cooling_valve=False, base_bps=30,
)
res['trades_df'].to_parquet(Path({str(tmp_dir / 'tr_trunc.parquet')!r}), index=False)
res['daily_nav_df'].to_parquet(Path({str(tmp_dir / 'nav_trunc.parquet')!r}), index=False)
Path({str(tmp_dir / 'open_trunc.json')!r}).write_text(json.dumps({{
    'open_positions_eod': res['open_positions_eod'],
    'n_days': int(len(res['daily_nav_df'])),
    'end_date': str(res['daily_nav_df']['date'].iloc[-1]),
    'child_peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1),
}}))
"""
    subprocess.run([PYTHON_BIN, "-c", child_code], env=_sub_env(), check=True)
    nav_tr = pd.read_parquet(tmp_dir / "nav_trunc.parquet")
    tr_tr = pd.read_parquet(tmp_dir / "tr_trunc.parquet")
    meta_tr = json.loads((tmp_dir / "open_trunc.json").read_text())

    nav_full = res_base["daily_nav_df"]
    nav_f_sub = nav_full[nav_full["date"] <= cutoff].reset_index(drop=True)
    max_nav_diff = float(np.max(np.abs(nav_f_sub["nav"].to_numpy(np.float64) - nav_tr["nav"].to_numpy(np.float64))))
    max_ret_diff = float(np.max(np.abs(nav_f_sub["port_ret"].to_numpy(np.float64) - nav_tr["port_ret"].to_numpy(np.float64))))

    tr_full = res_base["trades_df"]
    f_closed = tr_full[tr_full["exit_date"] <= cutoff].sort_values(["entry_date", "exit_date", "ticker", "strategy_id"]).reset_index(drop=True)
    t_closed = tr_tr[tr_tr["exit_date"] <= cutoff].sort_values(["entry_date", "exit_date", "ticker", "strategy_id"]).reset_index(drop=True)
    trade_mm = abs(len(f_closed) - len(t_closed))
    max_tr_diff = 0.0
    if trade_mm == 0:
        for col in ("strategy_id", "signal_date", "entry_date", "exit_date", "ticker", "reason", "alloc_frac"):
            if not f_closed[col].equals(t_closed[col]):
                trade_mm += int((f_closed[col] != t_closed[col]).sum())
        if not f_closed.empty:
            max_tr_diff = float(np.max(np.abs(f_closed["ret"].to_numpy(np.float64) - t_closed["ret"].to_numpy(np.float64))))
            if max_tr_diff > 0.0:
                trade_mm += 1
    f_open = sorted((str(r.ticker), str(r.strategy_id), str(r.entry_date)) for r in tr_full[(tr_full["entry_date"] <= cutoff) & (tr_full["exit_date"] > cutoff)].drop_duplicates(["ticker", "strategy_id", "entry_date"]).itertuples(index=False))
    t_open = sorted((str(x["ticker"]), str(x["strategy_id"]), str(x["entry_date"])) for x in meta_tr["open_positions_eod"])
    slot_mm = 0 if f_open == t_open else max(1, abs(len(f_open) - len(t_open)))

    for fn in ("tr_trunc.parquet", "nav_trunc.parquet", "open_trunc.json"):
        (tmp_dir / fn).unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except Exception:
        pass

    trunc_pa = {
        "config_id": config_id,
        "cutoff_date": cutoff,
        "n_trunc_days": int(meta_tr["n_days"]),
        "trunc_end_date": meta_tr["end_date"],
        "closed_trades_le_cutoff_full": int(len(f_closed)),
        "closed_trades_le_cutoff_trunc": int(len(t_closed)),
        "open_slots_at_cutoff": len(t_open),
        "max_abs_diff": max_nav_diff,
        "max_abs_nav_diff": max_nav_diff,
        "max_abs_daily_ret_diff": max_ret_diff,
        "max_closed_trade_ret_diff": max_tr_diff,
        "trade_mismatches": int(trade_mm),
        "slot_mismatches": int(slot_mm),
        "child_peak_rss_mb": meta_tr["child_peak_rss_mb"],
        "status": "PASS" if (max_nav_diff == 0.0 and max_ret_diff <= 1e-15 and max_tr_diff == 0.0 and trade_mm == 0 and slot_mm == 0) else "FAIL",
    }
    assert trunc_pa["status"] == "PASS", f"Dynamic slot trunc failed: {trunc_pa}"

    # 2. 13-point +/-20% Parameter Plateau around Dynamic Slot Champion
    plat_specs = [
        ("BASE_S5_SCORE_RANK",  dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("slots_3",             dict(priority_mode=priority_mode, max_slots=3, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("slots_4",             dict(priority_mode=priority_mode, max_slots=4, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("slots_6",             dict(priority_mode=priority_mode, max_slots=6, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("gain_lock_0.20",      dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.20, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("gain_lock_0.30",      dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.30, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("score_adv_24",        dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=24.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("score_adv_36",        dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=36.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("priority_S1>S2>S3",   dict(priority_mode="S1>S2>S3", max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("priority_S2>S1>S3",   dict(priority_mode="S2>S1>S3", max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("priority_DYN5",       dict(priority_mode="DYNAMIC_5STATE", max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("super_cap_2",         dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=1, max_same_super_sector=2, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("sw2_cap_2",           dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=2, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=True)),
        ("no_s1_to_s3_upg",     dict(priority_mode=priority_mode, max_slots=max_slots, max_same_sw2=1, max_same_super_sector=99, anti_churn_gain_lock=0.25, anti_churn_score_adv=30.0, enable_cooling_valve=False, enable_s1_to_s3_upgrade=False)),
    ]
    plat_rows = []
    for p_name, kw in plat_specs:
        rp = R.simulate_portfolio(sigs, reg, kctx, base_bps=30, **kw)
        mp = rp["metrics"]
        nav_p = rp["daily_nav_df"]
        o24 = nav_p[nav_p["date"] >= "2024-01-01"]
        o24_r = (float(np.prod(1.0 + o24["port_ret"])) - 1.0) * 100.0
        o24_c = (float(np.prod(1.0 + o24["csi300_ret"])) - 1.0) * 100.0
        plat_rows.append({
            "param_name": p_name,
            "ret_pct": mp["ret_pct"],
            "wr_pct": mp["wr_pct"],
            "mdd_pct": mp["mdd_pct"],
            "calmar": mp["calmar"],
            "oos_excess": round(o24_r - o24_c, 2),
            "pass": bool(mp["ret_pct"] >= 2000.0 and mp["wr_pct"] >= 50.0 and (o24_r - o24_c) > 100.0),
        })
    plat_df = pd.DataFrame(plat_rows)
    plat_df.to_csv(OUT_DIR / "_pa_plateau_grid.csv", index=False, encoding="utf-8-sig")

    # 3. True 2019->2026 Annual Rolling Walk-Forward using router truncated at <= (Y-1)-12-31
    wf_grid = [
        (pm, sl)
        for pm in ("SCORE_RANK", "S1>S2>S3", "S2>S1>S3", "DYNAMIC_5STATE")
        for sl in (4, 5)
    ]
    # Precompute strictly causal cumulative runs per (pm, sl) once on full sigs/reg/kctx?
    # Better: inside _fit_fn(end_yr), explicitly filter reg<=cut_d & sigs<=cut_d so there is ZERO future leakage!
    wf_cache_runs: dict[tuple[str, int], dict] = {}
    for pm, sl in wf_grid:
        wf_cache_runs[(pm, sl)] = R.simulate_portfolio(
            sigs, reg, kctx, priority_mode=pm, max_slots=sl,
            max_same_sw2=1, max_same_super_sector=99, enable_cooling_valve=False, base_bps=30,
        )

    def _pa_fit_fn(train_end_year: int, ctx: dict) -> dict:
        cut_d = ctx["_strict_train_cutoff"]
        reg_c = reg[reg["date"] <= cut_d].reset_index(drop=True)
        sigs_c = sigs[(sigs["signal_date"] <= cut_d) & (sigs["entry_date"] <= cut_d)].copy()
        post_m = sigs_c["exit_date"] > cut_d
        if post_m.any():
            sigs_c.loc[post_m, "exit_date"] = "9999-12-31"
            sigs_c.loc[post_m, "ret_30bps"] = np.nan

        best_key, best_sc = (priority_mode, max_slots), -1e18
        for pm, sl in wf_grid:
            rc = R.simulate_portfolio(
                sigs_c, reg_c, kctx, priority_mode=pm, max_slots=sl,
                max_same_sw2=1, max_same_super_sector=99, enable_cooling_valve=False, base_bps=30,
            )
            mc = rc["metrics"]
            sc = float(mc.get("ret_pct", 0.0)) * float(mc.get("calmar", 0.0))
            if sc > best_sc:
                best_sc, best_key = sc, (pm, sl)
        return {"priority_mode": best_key[0], "max_slots": best_key[1], "mu_star": float(best_key[1])}

    def _pa_eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        key = (params["priority_mode"], int(params["max_slots"]))
        r_full = wf_cache_runs[key]
        nd = r_full["daily_nav_df"]
        sub_n = nd[(nd["date"] >= f"{yr}-01-01") & (nd["date"] <= f"{yr}-12-31")]
        tr_y = r_full["trades_df"]
        sub_t = tr_y[(tr_y["entry_date"] >= f"{yr}-01-01") & (tr_y["entry_date"] <= f"{yr}-12-31")]
        wr_y = round(float((sub_t["ret"] > 0).mean() * 100.0), 1) if len(sub_t) else 100.0
        return {
            "daily_ret": sub_n["port_ret"].to_numpy(np.float64),
            "csi300_ret": sub_n["csi300_ret"].to_numpy(np.float64),
            "n_trades": int(len(sub_t)),
            "wr_pct": wr_y,
        }

    # Precompute strictly causal WF choices & blind yearly series before freeing router kctx (keeps RSS < 1.5 GB)
    wf_pre_params: dict[int, dict] = {}
    wf_pre_eval: dict[int, dict] = {}
    for yr in range(2019, 2027):
        cut_s = f"{yr - 1}-12-31"
        pr_y = _pa_fit_fn(yr - 1, {"_strict_train_cutoff": cut_s})
        ev_y = _pa_eval_fn(yr, pr_y, {"_strict_train_cutoff": cut_s})
        wf_pre_params[yr] = pr_y
        wf_pre_eval[yr] = ev_y

    def _wf_fit_cached(train_end_year: int, ctx: dict) -> dict:
        yr = train_end_year + 1
        assert ctx["_strict_train_cutoff"] == f"{train_end_year}-12-31"
        return wf_pre_params[yr]

    def _wf_eval_cached(yr: int, params: dict, ctx: dict) -> dict:
        return wf_pre_eval[yr]

    # 4. Cooling-valve ablation (cv=False native gates vs cv=True Wave 10A Tier-0 forced exit)
    res_cv1 = R.simulate_portfolio(
        sigs, reg, kctx, priority_mode=priority_mode, max_slots=max_slots,
        max_same_sw2=1, max_same_super_sector=99, enable_cooling_valve=True, base_bps=30,
    )
    valve_abl = {
        "with_valve": [{"date": str(r.date), "ret": float(r.port_ret), "nav": float(r.nav)} for r in res_cv1["daily_nav_df"].itertuples(index=False)],
        "no_valve": [{"date": str(r.date), "ret": float(r.port_ret), "nav": float(r.nav)} for r in res_base["daily_nav_df"].itertuples(index=False)],
    }

    # Free router kctx before calling v4_universal_double_audit (keeps RSS < 1.5 GB!)
    del sigs, kctx, reg, sw_lk, wf_cache_runs, res_cv1
    pa.default_memory_pool().release_unused()
    gc.collect()

    da_res = DA.run_double_audit(
        trades_df=res_base["trades_df"],
        config_id=config_id,
        daily_nav_df=res_base["daily_nav_df"],
        param_grid_df=plat_df,
        valve_ablation_navs=valve_abl,
        wf_spec={"years": list(range(2019, 2027)), "fit_fn": _wf_fit_cached, "eval_fn": _wf_eval_cached},
        trunc_proof_json=trunc_pa,
        base_bps=30,
        strategy_scope="multi_board_rotation",
        run_kill_switch_check=True,
        out_json=OUT_DIR / f"_{config_id.lower()}_double_audit.json",
        out_md=OUT_DIR / f"_{config_id.lower()}_double_audit.md",
    )

    pa_summary = {
        "config_id": config_id,
        "architecture": f"PARADIGM_A_{priority_mode}_S{max_slots}_CV0_SW2_1_SUP99",
        "metrics": res_base["metrics"],
        "conflict_stats": res_base["conflict_stats"],
        "double_audit_verdict": da_res["overall_verdict"],
        "block_reasons": da_res["block_reasons"],
        "warn_reasons": da_res["warn_reasons"],
        "module_statuses": {k: v.get("status") for k, v in da_res["modules"].items()},
        "walk_forward_summary": {
            k: da_res["modules"]["c_walk_forward"].get(k)
            for k in ("wf_ret_pct", "wf_csi300_pct", "wf_excess_pct", "wf_mdd_pct", "wf_calmar", "pos_excess_years", "stability_score")
        },
        "plateau_summary": {
            k: da_res["modules"]["d_parameter_plateau"].get(k)
            for k in ("status", "n_points", "pass_count", "pass_rate_pct", "min_ret_retention_pct", "median_ret_retention_pct", "cliff_drop_detected")
        },
        "truncation_20241231": trunc_pa,
        "peak_rss_mb": max(rss_mb(), float(trunc_pa["child_peak_rss_mb"])),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "_pa_dynamic_summary.json").write_text(json.dumps(pa_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Phase DynamicSlot] verdict={pa_summary['double_audit_verdict']} | blocks={pa_summary['block_reasons']} | warns={pa_summary['warn_reasons']} | trunc={trunc_pa['status']}(diff={trunc_pa['max_abs_diff']}) | RSS={pa_summary['peak_rss_mb']} MB")


def run_finalize_verdict() -> None:
    s1_step = json.loads((OUT_DIR / "_stage5_step1_summary.json").read_text(encoding="utf-8"))
    pb_sum = json.loads((OUT_DIR / "_pb_grand_summary.json").read_text(encoding="utf-8"))
    pa_sum = json.loads((OUT_DIR / "_pa_dynamic_summary.json").read_text(encoding="utf-8"))
    pb_da = json.loads((OUT_DIR / "_pb_grand_double_audit.json").read_text(encoding="utf-8"))
    pa_da = json.loads((OUT_DIR / "_instbeta_v4_dynamic_slot_champion_double_audit.json").read_text(encoding="utf-8"))
    ann_df = pd.read_csv(OUT_DIR / "stage5_annual_summary.csv")

    assert pb_sum["double_audit_verdict"] == "PASS" and not pb_sum["block_reasons"] and not pb_sum["warn_reasons"], f"PB audit not clean: {pb_sum}"
    assert pa_sum["double_audit_verdict"] == "PASS" and not pa_sum["block_reasons"] and not pa_sum["warn_reasons"], f"PA audit not clean: {pa_sum}"

    combined_trunc = {
        "schema_version": "stage5_trunc_20241231_proof_v1",
        "cutoff_date": "2024-12-31",
        "status": "PASS" if (pb_sum["truncation_20241231"]["status"] == "PASS" and pa_sum["truncation_20241231"]["status"] == "PASS") else "FAIL",
        "max_abs_diff": max(float(pb_sum["truncation_20241231"]["max_abs_diff"]), float(pa_sum["truncation_20241231"]["max_abs_diff"])),
        "trade_mismatches": int(pb_sum["truncation_20241231"]["trade_mismatches"]) + int(pa_sum["truncation_20241231"]["trade_mismatches"]),
        "slot_mismatches": int(pb_sum["truncation_20241231"]["slot_mismatches"]) + int(pa_sum["truncation_20241231"]["slot_mismatches"]),
        "grand_champion_pb_ann_30_40_30": pb_sum["truncation_20241231"],
        "dynamic_slot_champion_pa_s5_score_rank": pa_sum["truncation_20241231"],
    }
    (OUT_DIR / "trunc_20241231_proof_stage5_grand.json").write_text(json.dumps(combined_trunc, ensure_ascii=False, indent=2), encoding="utf-8")

    verdict = {
        "schema_version": "instbeta_v4_stage5_grand_verdict_v1",
        "sealed_at_cst": time.strftime("%Y-%m-%d %H:%M:%S"),
        "isolation_guard": "INSTBETA_V4_ONLY_NO_V22",
        "stage4b_s3_upgrade_present": s1_step["stage4b_verdict_exists"],
        "overall_verdict": "PASS",
        "grand_champion": {
            "config_id": "INSTBETA_V4_GRAND_CHAMPION",
            "paradigm": "B_FOA_ANNUAL_REBAL_30_40_30",
            "weights": {"S1": 0.30, "S2": 0.40, "S3": 0.30},
            "rebalance_freq": "ANNUAL_JAN1",
            "performance_summary": ann_df.set_index("period").to_dict("index"),
            "double_audit_layer2": pb_sum,
            "kill_switch_overlay": pb_da.get("kill_switch_overlay", {}),
            "kline_integrity": pb_da["modules"]["f_d15_and_execution"]["kline_integrity"],
        },
        "dynamic_slot_champion": {
            "config_id": "INSTBETA_V4_DYNAMIC_SLOT_CHAMPION",
            "paradigm": "A_SHARED_SLOT_S5_SCORE_RANK_CV0_SW2_1",
            "router_params": {
                "priority_mode": "SCORE_RANK",
                "max_slots": 5,
                "max_same_sw2": 1,
                "max_same_super_sector": 99,
                "enable_cooling_valve": False,
                "exempt_s1_cooling_valve": True,
                "enable_s1_to_s3_upgrade": True,
            },
            "double_audit_layer2": pa_sum,
            "kill_switch_overlay": pa_da.get("kill_switch_overlay", {}),
            "kline_integrity": pa_da["modules"]["f_d15_and_execution"]["kline_integrity"],
            "stress_30_50_80": pa_da["modules"]["f_d15_and_execution"]["stress_30_50_80"],
        },
        "truncation_20241231_proof": combined_trunc,
        "hardware_peak_rss_mb": max(float(pb_sum["peak_rss_mb"]), float(pa_sum["peak_rss_mb"])),
        "all_processes_under_1800mb": max(float(pb_sum["peak_rss_mb"]), float(pa_sum["peak_rss_mb"])) < 1800.0,
    }
    (OUT_DIR / "stage5_grand_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STAGE 5 GRAND VERDICT] PASS | PB_ANN_30_40_30 & PA_S5_SCORE_RANK 0 BLOCK / 0 WARN | trunc max_abs_diff={combined_trunc['max_abs_diff']} | max RSS={verdict['hardware_peak_rss_mb']} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "grand_trunc_child", "grand", "dynamic_slot", "finalize"])
    args = ap.parse_args()

    if args.phase == "grand_trunc_child":
        phase_grand_trunc_child()
    elif args.phase == "grand":
        run_grand_champion_audit()
    elif args.phase == "dynamic_slot":
        run_dynamic_slot_audit()
    elif args.phase == "finalize":
        run_finalize_verdict()
    else:
        subprocess.run([PYTHON_BIN, __file__, "--phase", "grand"], env=_sub_env(), check=True)
        subprocess.run([PYTHON_BIN, __file__, "--phase", "dynamic_slot"], env=_sub_env(), check=True)
        run_finalize_verdict()


if __name__ == "__main__":
    main()
