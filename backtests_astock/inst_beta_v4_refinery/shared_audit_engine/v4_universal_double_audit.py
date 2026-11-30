#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v4_universal_double_audit.py
InstBeta V4 Universal Double-Layer Audit Engine (for Single Strategies S1/S2/S3 & 3-Way Merged Portfolio).

Implements all 6 mandatory audit modules:
  (a) Cross-era 6 major theme coverage & single-sector/Tech concentration guardrail
  (b) Earnings calendar regimes (Verify 4/8/10 vs Vacuum 11-3 vs Transition 5/6/7/9) dual-lens (entry & holding-day)
  (c) Pluggable strictly-causal Walk-Forward annual rolling blind test framework
  (d) Parameter +/-20% plateau stability verification
  (e) Four major bear market intervals (2018, 2022, 2023H2-2024H1, 2026Q4) + cooling valve ablation
  (f) D15 4-must-checks + raw K-line open/adj_close/limit/amt20/auction.db/30-50-80bps/ex_top2/2024-12-31 truncation gate

Outputs structured PASS / WARN / BLOCK verdict (JSON + Human-readable Markdown).
ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))
import pit_kill_switch_v4 as ks4  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
MACRO_V2_PARQ = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
WAVE9_CAL_RULES_PATH = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave9_killswitch_calendar/calendar_era_rules.json"

TECH_TMT_SW1 = {"电子", "通信", "计算机", "传媒"}

WAVE9_SEASONS = ("S1_APR_GUILLOTINE", "S2_MIDSUMMER_EA", "S3_OCT_SWITCH", "S4_VACUUM_SPRING", "INTER_SEASON")

SIX_ERAS = [
    ("Era1_2016_2017_消费白马",       "2016-01-04", "2017-12-31"),
    ("Era2_2019_2020_医药消费",       "2019-01-02", "2020-12-31"),
    ("Era3_2021_新能源与周期",        "2021-01-04", "2021-12-31"),
    ("Era4_2022_煤炭能源",            "2022-01-04", "2022-12-31"),
    ("Era5_2023_红利高股息中特估",    "2023-01-03", "2023-12-31"),
    ("Era6_2024_2026_科技制造",       "2024-01-02", "2026-12-31"),
]

BEAR_INTERVALS = [
    ("Bear1_2018_全年熊市",           "2018-01-02", "2018-12-28"),
    ("Bear2_2022_俄乌加息熊市",       "2022-01-04", "2022-12-30"),
    ("Bear3_2023H2_2024H1_出清熊市",  "2023-07-03", "2024-06-28"),
    ("Bear4_2026Q4_秋急跌调整",       "2026-09-01", "2026-12-31"),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


def impact_bps(order_wan: float, day_amt_yi: float, open_share: float = 0.08) -> float:
    if day_amt_yi <= 0 or not np.isfinite(day_amt_yi):
        return 999.0
    open_wan = day_amt_yi * 10000.0 * open_share
    part = order_wan / max(open_wan, 1.0)
    return float(min(1000.0, 5.0 + 150.0 * np.sqrt(part) + 250.0 * part))


def _board_limit(ticker: str, dt_s: str, is_st: int) -> float:
    if ticker.endswith(".BJ"):
        return 0.30
    if ticker.startswith(("688", "689")):
        return 0.20
    if ticker.startswith(("300", "301")) and dt_s >= "2020-08-24":
        return 0.20
    if is_st == 1:
        return 0.05
    return 0.10


def _norm_ticker(t: str) -> str:
    s = str(t).strip().upper()
    if "." in s:
        return s
    c = s.zfill(6)
    if c.startswith(("6", "900")):
        return f"{c}.SH"
    if c.startswith(("0", "3", "200")):
        return f"{c}.SZ"
    if c.startswith(("4", "8", "92")):
        return f"{c}.BJ"
    return f"{c}.SZ"


def load_benchmark_and_calendar(max_date: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load trading calendar, CSI300 open/close, and V2 macro valve flags strictly <= max_date."""
    cols = ["date", "csi300_open", "csi300_close", "v2_m1_dual_lock_t1", "valve_v2_state_t1"]
    mv2 = pd.read_parquet(MACRO_V2_PARQ, columns=cols).sort_values("date")
    mv2 = mv2[(mv2["date"] >= "2016-01-01") & (mv2["date"] <= max(max_date, "2026-11-27"))].reset_index(drop=True)
    cal_dates = mv2["date"].to_numpy("<U10")
    c300_o = mv2["csi300_open"].to_numpy(np.float64)
    c300_c = mv2["csi300_close"].to_numpy(np.float64)
    return cal_dates, c300_o, c300_c, mv2


def load_raw_kline_for_tickers(tickers_set: set[str], max_date: str) -> tuple[dict[str, dict], dict[tuple[str, str], int], dict[str, float]]:
    """Stream raw K-line parquets filtering strictly to target tickers (< 450 MB RSS)."""
    frames = []
    max_adj_diff = 0.0
    delisted_qfq_bad = 0
    delisted_tks = set()
    tks_pa = pa.array(sorted(tickers_set))
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        cols = ["date", "ticker", "open", "close", "adj_close", "volume", "amount", "qfq_factor"]
        for batch in pf.iter_batches(batch_size=120_000, columns=cols):
            b_sub = batch.filter(pc.is_in(batch["ticker"], value_set=tks_pa))
            del batch
            if b_sub.num_rows == 0:
                del b_sub
                continue
            df = b_sub.to_pandas()
            del b_sub
            df["d"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df[df["d"] <= max_date]
            if not df.empty:
                if fn == "a_delisted_daily.parquet":
                    delisted_tks.update(df["ticker"].astype(str).unique())
                    delisted_qfq_bad += int((np.abs(df["qfq_factor"].fillna(1.0) - 1.0) > 1e-6).sum())
                chk = (df["volume"] > 0) & (df["qfq_factor"] > 0) & (df["close"] > 0) & np.isfinite(df["adj_close"])
                if np.any(chk):
                    d_adj = float(np.max(np.abs(df.loc[chk, "adj_close"] - df.loc[chk, "close"] / df.loc[chk, "qfq_factor"])))
                    max_adj_diff = max(max_adj_diff, d_adj)
                frames.append(df[["d", "ticker", "open", "close", "volume", "amount", "qfq_factor"]].copy())
            del df
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    kdf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    del frames
    gc.collect()

    # Align delisted split qfq_factor from W2B_RAW only when raw a_delisted_daily qfq_factor==1.0 across splits
    w2b_dates = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")]) if (W2B_RAW / "dates.npy").exists() else None
    w2b_tks = {str(t): j for j, t in enumerate(np.load(W2B_RAW / "tickers.npy"))} if (W2B_RAW / "tickers.npy").exists() else {}
    w2b_qf = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r") if (W2B_RAW / "qfq_factor.npy").exists() else None

    by_ticker: dict[str, dict] = {}
    if not kdf.empty:
        kdf = kdf.sort_values(["ticker", "d"]).drop_duplicates(["ticker", "d"], keep="first").reset_index(drop=True)
        for tk, grp in kdf.groupby("ticker", sort=False):
            g = grp.sort_values("d").reset_index(drop=True)
            d_arr = g["d"].to_numpy("<U10")
            qf = g["qfq_factor"].to_numpy(np.float64)
            if str(tk) in delisted_tks and np.all(np.abs(qf - 1.0) < 1e-6) and w2b_qf is not None and str(tk) in w2b_tks:
                j_w = w2b_tks[str(tk)]
                idx_w = np.searchsorted(w2b_dates, d_arr)
                ok_w = (idx_w < len(w2b_dates)) & (w2b_dates[np.minimum(idx_w, len(w2b_dates) - 1)] == d_arr)
                if np.any(ok_w):
                    qf_w = np.array(w2b_qf[idx_w[ok_w], j_w], dtype=np.float64)
                    if np.any(np.abs(qf_w - 1.0) > 1e-4):
                        qf[ok_w] = qf_w
            op = g["open"].to_numpy(np.float64)
            cl = g["close"].to_numpy(np.float64)
            vol = g["volume"].to_numpy(np.float64)
            amt = g["amount"].to_numpy(np.float64)
            ac = np.where((qf > 0) & (cl > 0), cl / qf, np.nan)
            ao = np.where((qf > 0) & (op > 0), op / qf, np.nan)
            amt_yi = np.where((vol > 0) & (amt > 0), amt / 1e8, np.nan)
            amt20_yi = pd.Series(amt_yi).rolling(20, min_periods=10).mean().to_numpy(np.float64)
            prev_ac = pd.Series(ac).where(vol > 0).ffill().shift(1).to_numpy(np.float64)
            by_ticker[str(tk)] = {
                "d": d_arr, "d_to_i": {str(x): i for i, x in enumerate(d_arr)},
                "open": op, "close": cl, "volume": vol, "qfq": qf,
                "adj_open": ao, "adj_close": ac, "amt_yi": amt_yi, "amt20_yi": amt20_yi, "prev_adj_c": prev_ac,
            }
    del kdf
    gc.collect()

    codes_set = {t[:6] for t in tickers_set}
    isst_map: dict[tuple[str, str], int] = {}
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=150_000, columns=["date", "code", "isST"]):
        bdf = batch.to_pandas()
        bdf["c6"] = bdf["code"].astype(str).str.zfill(6)
        bdf = bdf[bdf["c6"].isin(codes_set)]
        if bdf.empty:
            del bdf
            continue
        bdf["d"] = bdf["date"].astype(str).str[:10]
        bdf = bdf[bdf["d"] <= max_date]
        for c6, d_s, st_v in zip(bdf["c6"], bdf["d"], bdf["isST"]):
            isst_map[(c6, d_s)] = int(st_v or 0)
        del bdf
    del pf_val
    pa.default_memory_pool().release_unused()
    gc.collect()
    return by_ticker, isst_map, {"max_adj_close_div_qfq_diff": max_adj_diff, "delisted_qfq_ne_1_cnt": delisted_qfq_bad}


def build_daily_mtm_series(
    cal_dates: np.ndarray,
    csi300_open: np.ndarray,
    csi300_close: np.ndarray,
    tr_df: pd.DataFrame,
    by_ticker: dict[str, dict],
    buy_cost: float,
    sell_cost: float,
) -> pd.DataFrame:
    """Reconstruct exact full-horizon daily MTM portfolio return, exposure, and CSI300 daily return."""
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
                    r_d = px_now / max(prev_val, 1e-12) - 1.0
                    daily_pnl[i_d] += af * r_d
                    daily_alloc[i_d] += af
                    break
                else:
                    px_c = float(g_ac[k])
                    if ds == xd_eff and (is_eod_open or xd > last_cal):
                        px_c *= (1.0 - sell_cost)
                    r_d = px_c / max(prev_val, 1e-12) - 1.0
                    daily_pnl[i_d] += af * r_d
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


def compute_window_metrics(
    cal_dates: np.ndarray,
    csi300_open: np.ndarray,
    csi300_close: np.ndarray,
    tr_df: pd.DataFrame,
    ret_col: str,
    by_ticker: dict[str, dict],
    buy_cost: float,
    sell_cost: float,
    d_start: str,
    d_end: str,
) -> dict:
    """Compute window MTM NAV, CSI300 benchmark, net excess, WR, PL, MDD, Calmar, Sharpe, ex_top_k."""
    mask = (cal_dates >= d_start) & (cal_dates <= d_end)
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return {}
    sub_dates = cal_dates[idx]
    d_to_i = {str(d): i for i, d in enumerate(sub_dates)}
    T_sub = len(sub_dates)
    last_sub_d = str(sub_dates[-1])

    tr_sub = tr_df[(tr_df["entry_date"] >= d_start) & (tr_df["entry_date"] <= d_end)]
    c0 = float(csi300_close[idx[0] - 1]) if idx[0] > 0 else float(csi300_open[idx[0]])
    c1 = float(csi300_close[idx[-1]])
    c_ret = (c1 / max(c0, 1e-9) - 1.0) * 100.0

    if tr_sub.empty:
        return {
            "n_trades": 0, "ret_pct": 0.0, "csi300_pct": round(c_ret, 1), "excess_pct": round(-c_ret, 1),
            "wr_pct": None, "mean_pct": None, "pl_ratio": None, "mdd_pct": 0.0,
            "calmar": 0.0, "sharpe": 0.0, "avg_exposure_pct": 0.0,
            "ex_top1_pct": 0.0, "ex_top2_pct": 0.0, "ex_top3_pct": 0.0,
        }

    daily_alloc = np.zeros(T_sub, dtype=np.float64)
    daily_pnl = np.zeros(T_sub, dtype=np.float64)
    afs = tr_sub["alloc_frac"].fillna(0.5).to_numpy(np.float64)
    rsns = tr_sub["reason"].astype(str).tolist() if "reason" in tr_sub.columns else [""] * len(tr_sub)

    for tk, ed, xd, af, rsn in zip(tr_sub["ticker"].astype(str), tr_sub["entry_date"].astype(str), tr_sub["exit_date"].astype(str), afs, rsns):
        gd = by_ticker.get(tk)
        if gd is None:
            continue
        k_e = gd["d_to_i"].get(ed)
        if k_e is None or ed not in d_to_i:
            continue
        is_eod_open = rsn in ("EOD_OPEN", "DELIST_END")
        xd_eff = min(xd, last_sub_d)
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
                if ds == xd_eff and not is_eod_open and xd <= last_sub_d:
                    px_now = float(g_ao[k]) * (1.0 - sell_cost)
                    daily_pnl[i_d] += af * (px_now / max(prev_val, 1e-12) - 1.0)
                    daily_alloc[i_d] += af
                    break
                else:
                    px_c = float(g_ac[k])
                    if ds == xd_eff and (is_eod_open or xd > last_sub_d):
                        px_c *= (1.0 - sell_cost)
                    daily_pnl[i_d] += af * (px_c / max(prev_val, 1e-12) - 1.0)
                    daily_alloc[i_d] += af
                    prev_val = px_c
            k += 1

    scale = np.where(daily_alloc > 1.001, 1.0 / np.maximum(daily_alloc, 1.0), 1.0)
    port_ret = daily_pnl * scale
    nav = np.cumprod(1.0 + port_ret)
    tot_ret = float(nav[-1] - 1.0) * 100.0

    r_arr = tr_sub[ret_col].to_numpy(np.float64)
    wins = r_arr[r_arr > 0]
    losses = r_arr[r_arr <= 0]
    wr = float(np.mean(r_arr > 0) * 100.0)
    pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(float(np.mean(losses))) > 1e-9) else (99.0 if len(losses) == 0 else 0.0)

    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))
    dd = np.concatenate(([1.0], nav)) / np.maximum(peak, 1e-12) - 1.0
    mdd = float(np.min(dd)) * 100.0

    yrs = max(T_sub / 243.0, 0.25)
    cagr = (float(nav[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if nav[-1] > 0 else -100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 1e-6 else (99.0 if cagr > 0 else 0.0)
    sd_r = float(np.std(port_ret))
    sharpe = round((float(np.mean(port_ret)) / sd_r) * np.sqrt(243.0), 2) if sd_r > 1e-9 else 0.0

    def _ex_top_k(k_top: int) -> float:
        if len(r_arr) <= k_top:
            return 0.0
        fac = float(nav[-1])
        for ti in np.argsort(-r_arr)[:k_top]:
            fac /= max(0.05, 1.0 + float(afs[ti]) * float(r_arr[ti]))
        return round((fac - 1.0) * 100.0, 1)

    return {
        "n_trades": int(len(tr_sub)),
        "ret_pct": round(tot_ret, 1),
        "csi300_pct": round(c_ret, 1),
        "excess_pct": round(tot_ret - c_ret, 1),
        "wr_pct": round(wr, 1),
        "mean_pct": round(float(np.mean(r_arr) * 100.0), 2),
        "pl_ratio": round(pl, 2),
        "mdd_pct": round(mdd, 1),
        "calmar": calmar,
        "sharpe": sharpe,
        "avg_exposure_pct": round(float(np.mean(np.minimum(daily_alloc, 1.0)) * 100.0), 1),
        "ex_top1_pct": _ex_top_k(1),
        "ex_top2_pct": _ex_top_k(2),
        "ex_top3_pct": _ex_top_k(3),
    }


def _attach_causal_sw(tr: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal SW1/SW2 lookup at signal_date (fallback entry_date) from sw_2021_pit_clean."""
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["s"] = sw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    sw["e"] = sw["end_date"].fillna("2099-12-31").astype(str).str.slice(0, 10)
    sw_map: dict[str, list[tuple[str, str, str, str]]] = {}
    for c6, s, e, ic, s1, s2 in zip(sw["c6"], sw["s"], sw["e"], sw["industry_code"], sw["sw1"], sw["sw2"]):
        ic_s = str(ic or "")
        if pd.isna(s1) or not s1:
            s1_v = ks4.SW2014_P4.get(ic_s[:4], ks4.SW_P2.get(ic_s[:2], "未知"))
        else:
            s1_v = str(s1)
        s2_v = str(s2) if (pd.notna(s2) and s2) else s1_v
        sw_map.setdefault(str(c6), []).append((str(s), str(e), s1_v, s2_v))

    sw1_out, sw2_out = [], []
    ref_dates = tr["signal_date"] if "signal_date" in tr.columns else tr["entry_date"]
    for tk, dt in zip(tr["ticker"].astype(str), ref_dates.astype(str)):
        c6 = tk[:6].zfill(6)
        ds = dt[:10]
        hit1, hit2 = "未知", "未知"
        for s, e, s1_v, s2_v in sw_map.get(c6, []):
            if s <= ds <= e:
                hit1, hit2 = s1_v, s2_v
                break
        sw1_out.append(hit1)
        sw2_out.append(hit2)
    out = tr.copy()
    out["_causal_sw1"] = sw1_out
    out["_causal_sw2"] = sw2_out
    return out


# ==============================================================================
# MODULE (a): Cross-Era 6-Theme Coverage & Tech Concentration Guardrail
# ==============================================================================
def _wave9_season_of_date(d_str: str) -> str:
    mmdd = str(d_str)[5:10]
    if "03-25" <= mmdd <= "04-30":
        return "S1_APR_GUILLOTINE"
    if "07-01" <= mmdd <= "08-31":
        return "S2_MIDSUMMER_EA"
    if "10-10" <= mmdd <= "11-10":
        return "S3_OCT_SWITCH"
    if mmdd >= "11-15" or mmdd <= "03-20":
        return "S4_VACUUM_SPRING"
    return "INTER_SEASON"


def _load_wave9_cal_rules() -> dict:
    if WAVE9_CAL_RULES_PATH.exists():
        return json.loads(WAVE9_CAL_RULES_PATH.read_text(encoding="utf-8"))
    return {}


def score_cross_era_health_gate(
    tr_df: pd.DataFrame,
    health_df: pd.DataFrame,
    by_ticker: dict[str, dict],
) -> tuple[dict, pd.DataFrame]:
    """
    Score every trade against Wave 9's 0-100 Cross-Era Health Gate Rubric (P1..P5 + April guillotine).
    PASS >= 65.0 | WATCH_REDUCE_HALF 45.0..64.99 | FAIL_VETO < 45.0.
    """
    n = len(tr_df)
    if n == 0 or health_df.empty:
        return {"status": "NOT_AVAILABLE", "n_scored": 0}, pd.DataFrame()

    # Extract strictly PIT ret_60d & amt_surge on signal_date from raw K-line
    ret60_arr = np.full(n, np.nan, dtype=np.float64)
    amt_s_arr = np.full(n, np.nan, dtype=np.float64)
    for i, r in enumerate(tr_df.itertuples(index=False)):
        gd = by_ticker.get(str(r.ticker))
        if gd is None:
            continue
        k = gd["d_to_i"].get(str(r.signal_date)[:10])
        if k is None:
            continue
        if k >= 60 and np.isfinite(gd["adj_close"][k]) and np.isfinite(gd["adj_close"][k - 60]) and gd["adj_close"][k - 60] > 0:
            ret60_arr[i] = float(gd["adj_close"][k] / gd["adj_close"][k - 60] - 1.0)
        if k >= 59:
            a20 = float(np.nanmean(gd["amt_yi"][max(0, k - 19) : k + 1]))
            a60 = float(np.nanmean(gd["amt_yi"][max(0, k - 59) : k + 1]))
            if np.isfinite(a20) and np.isfinite(a60) and a60 > 1e-4:
                amt_s_arr[i] = a20 / a60

    h = health_df.copy()
    ocf_ni = h["ocf_to_ni_ttm"].to_numpy(np.float64)
    fcf_y = h["fcf_yield"].to_numpy(np.float64)
    ded_r = h["deduct_ratio"].to_numpy(np.float64)
    ar_diff = h["ar_rev_diff"].to_numpy(np.float64)
    gm_qoq = h["gm_chg_qoq"].to_numpy(np.float64)
    cl_qoq = h["cl_qoq"].to_numpy(np.float64)
    inv_sc = h["inv_rev_scissors"].to_numpy(np.float64)
    dnp_q = h["dnp_yoy_q"].to_numpy(np.float64)
    rev_q = h["rev_yoy_q"].to_numpy(np.float64)
    pb = h["pbMRQ"].to_numpy(np.float64)
    ps = h["psTTM"].to_numpy(np.float64)
    pe = h["peTTM_pit"].to_numpy(np.float64)
    peg = h["peg_g3"].to_numpy(np.float64)
    roe = h["roe_ttm"].to_numpy(np.float64)
    pm_cnt = h["pm_hold_cnt"].to_numpy(np.float64)
    pm_chg = h["pm_cnt_chg1q"].to_numpy(np.float64)
    fh_hp = h["fh_hp"].to_numpy(np.float64)
    fh_yoy = h["fh_cnt_yoy"].to_numpy(np.float64)
    ind_r20 = h["sw2_ew_ret20"].to_numpy(np.float64)
    ind_br = h["sw2_ma20_breadth"].to_numpy(np.float64)
    ea_neg = h["ea_neg_20d"].to_numpy(np.float64) > 0.5

    p1 = np.zeros(n, dtype=np.float64)
    p1 += np.where(np.isfinite(ocf_ni) & (ocf_ni >= 0.8), 12.0, np.where(np.isfinite(ocf_ni) & (ocf_ni >= 0.4), 6.0, 0.0))
    p1 += np.where(np.isfinite(fcf_y) & (fcf_y >= 0.02), 8.0, np.where(np.isfinite(fcf_y) & (fcf_y > 0.0), 4.0, 0.0))
    p1 += np.where(np.isfinite(ded_r) & (ded_r >= 0.70), 5.0, 0.0)
    p1 -= np.where(np.isfinite(ar_diff) & (ar_diff > 0.20), 8.0, 0.0)
    p1 -= np.where(np.isfinite(ocf_ni) & (ocf_ni < 0.2), 6.0, 0.0)
    p1 = np.clip(p1, 0.0, 25.0)

    p2_inf = np.zeros(n, dtype=np.float64)
    p2_inf += np.where(np.isfinite(gm_qoq) & (gm_qoq >= 0.01), 9.0, np.where(np.isfinite(gm_qoq) & (gm_qoq > 0.0), 5.0, 0.0))
    p2_inf += np.where(np.isfinite(cl_qoq) & (cl_qoq >= 0.10), 8.0, np.where(np.isfinite(cl_qoq) & (cl_qoq > 0.0), 4.0, 0.0))
    p2_inf += np.where(np.isfinite(inv_sc) & (inv_sc <= -0.05), 5.0, np.where(np.isfinite(inv_sc) & (inv_sc <= 0.05), 2.0, 0.0))
    p2_inf += np.where((np.isfinite(dnp_q) & (dnp_q >= 0.20)) | (np.isfinite(rev_q) & (rev_q >= 0.15)), 3.0, 0.0)
    p2_val = np.zeros(n, dtype=np.float64)
    p2_val += np.where(np.isfinite(pb) & (pb > 0) & (pb <= 2.2), 10.0, np.where(np.isfinite(pb) & (pb <= 3.2), 5.0, 0.0))
    p2_val += np.where(np.isfinite(fcf_y) & (fcf_y >= 0.03), 9.0, np.where(np.isfinite(fcf_y) & (fcf_y >= 0.01), 4.0, 0.0))
    p2_val += np.where(np.isfinite(roe) & (roe >= 0.10), 6.0, np.where(np.isfinite(roe) & (roe >= 0.06), 3.0, 0.0))
    p2 = np.maximum(p2_inf, p2_val)

    p3 = np.zeros(n, dtype=np.float64)
    p3 += np.where(np.isfinite(pm_cnt) & (pm_cnt >= 2) & (pm_cnt <= 10), 9.0, np.where(np.isfinite(pm_cnt) & (pm_cnt >= 1), 4.0, 0.0))
    p3 += np.where((np.isfinite(pm_chg) & (pm_chg > 0)) | (np.isfinite(fh_yoy) & (fh_yoy >= 1.0)), 6.0, 0.0)
    p3 += np.where(np.isfinite(fh_hp) & (fh_hp >= 0.5) & (fh_hp <= 15.0), 5.0, 0.0)
    p3 -= np.where((np.isfinite(pm_cnt) & (pm_cnt > 18)) | (np.isfinite(fh_hp) & (fh_hp > 25.0)), 6.0, 0.0)
    p3 = np.clip(p3, 0.0, 20.0)

    p4 = np.zeros(n, dtype=np.float64)
    p4 += np.where(np.isfinite(ret60_arr) & (ret60_arr >= -0.15) & (ret60_arr <= 0.20), 7.0, np.where(np.isfinite(ret60_arr) & (ret60_arr <= 0.35), 3.0, 0.0))
    p4 += np.where(np.isfinite(amt_s_arr) & (amt_s_arr >= 1.15), 4.0, 0.0)
    p4 += np.where(np.isfinite(ind_r20) & (ind_r20 > 0.0) & np.isfinite(ind_br) & (ind_br >= 0.45), 4.0, 0.0)
    p4 = np.clip(p4, 0.0, 15.0)

    seasons = np.array([_wave9_season_of_date(str(d)) for d in tr_df["signal_date"]], dtype=object)
    is_apr = (seasons == "S1_APR_GUILLOTINE")
    bad_apr = (np.isfinite(ps) & (ps >= 12.0)) | (np.isfinite(pe) & (pe <= 0.0)) | (np.isfinite(dnp_q) & (dnp_q < 0.0)) | (np.isfinite(ocf_ni) & (ocf_ni < 0.30)) | ea_neg
    p5 = np.full(n, 7.0, dtype=np.float64)
    sweet_val = (np.isfinite(peg) & (peg >= 0.3) & (peg <= 1.25)) | (np.isfinite(pe) & (pe > 0) & (pe <= 25.0) & np.isfinite(fcf_y) & (fcf_y > 0.01))
    p5 += np.where(sweet_val, 8.0, 0.0)
    p5 = np.where(is_apr & bad_apr, 0.0, np.where((~is_apr) & np.isfinite(peg) & (peg > 2.2), p5 - 5.0, p5))
    p5 = np.clip(p5, 0.0, 15.0)
    penalty = np.where(is_apr & bad_apr, 15.0, 0.0)

    total = np.clip(p1 + p2 + p3 + p4 + p5 - penalty, 0.0, 100.0)
    tiers = np.where(total >= 65.0, "PASS", np.where(total >= 45.0, "WATCH_REDUCE_HALF", "FAIL_VETO"))
    ra = tr_df["_ret_base"].to_numpy(np.float64)

    buckets = {}
    for tk in ("PASS", "WATCH_REDUCE_HALF", "FAIL_VETO"):
        m = tiers == tk
        buckets[tk] = {
            "n_trades": int(m.sum()),
            "share_pct": round(float(m.mean() * 100.0), 1),
            "wr_pct": round(float(np.mean(ra[m] > 0) * 100.0), 1) if m.any() else None,
            "mean_ret_pct": round(float(np.mean(ra[m]) * 100.0), 2) if m.any() else None,
        }

    apr_m = np.array([("03-20" <= str(d)[5:10] <= "04-30") for d in tr_df["signal_date"]], dtype=bool)
    apr_trap = apr_m & ((np.isfinite(ps) & (ps >= 12.0)) | (np.isfinite(dnp_q) & (dnp_q < 0.0)) | (np.isfinite(ocf_ni) & (ocf_ni < 0.30)) | ea_neg)

    h["health_score"] = np.round(total, 1)
    h["health_tier"] = tiers
    h["ret_60d"] = ret60_arr
    h["amt_surge"] = amt_s_arr
    h["wave9_season"] = seasons
    h["apr_guillotine_trap"] = apr_trap

    summary = {
        "n_scored": int(n),
        "mean_score": round(float(np.mean(total)), 1),
        "median_score": round(float(np.median(total)), 1),
        "buckets": buckets,
        "pass_minus_fail_mean_pp": (
            round(buckets["PASS"]["mean_ret_pct"] - buckets["FAIL_VETO"]["mean_ret_pct"], 2)
            if (buckets["PASS"]["mean_ret_pct"] is not None and buckets["FAIL_VETO"]["mean_ret_pct"] is not None) else None
        ),
        "april_guillotine_audit": {
            "entries_mar20_apr30_cnt": int(apr_m.sum()),
            "pure_story_trap_triggered_cnt": int(apr_trap.sum()),
            "trap_mean_ret_pct": round(float(np.mean(ra[apr_trap]) * 100.0), 2) if apr_trap.any() else None,
            "clean_apr_mean_ret_pct": round(float(np.mean(ra[apr_m & (~apr_trap)]) * 100.0), 2) if (apr_m & (~apr_trap)).any() else None,
        },
    }
    return summary, h


def audit_cross_era_industry_coverage(
    tr_df: pd.DataFrame,
    cal_dates: np.ndarray,
    c300_o: np.ndarray,
    c300_c: np.ndarray,
    by_ticker: dict[str, dict],
    buy_cost: float,
    sell_cost: float,
    strategy_scope: str = "auto",
    health_summary: dict | None = None,
) -> dict:
    last_cal = str(cal_dates[-1])
    total_n = len(tr_df)
    is_tmt = tr_df["_causal_sw1"].isin(TECH_TMT_SW1)
    tmt_trade_share = round(float(is_tmt.mean() * 100.0), 1) if total_n else 0.0

    af = tr_df["alloc_frac"].fillna(0.5).to_numpy(np.float64)
    pnl_proxy = tr_df["_ret_base"].to_numpy(np.float64) * af
    pos_pnl_tot = float(np.sum(np.maximum(pnl_proxy, 0.0)))
    tmt_pos_pnl = float(np.sum(np.maximum(pnl_proxy[is_tmt.to_numpy()], 0.0))) if total_n else 0.0
    tmt_pnl_share = round(tmt_pos_pnl / pos_pnl_tot * 100.0, 1) if pos_pnl_tot > 1e-9 else 0.0

    sw1_shares = tr_df["_causal_sw1"].value_counts(normalize=True).to_numpy(np.float64)
    sw2_shares = tr_df["_causal_sw2"].value_counts(normalize=True).to_numpy(np.float64)
    sw1_hhi = round(float(np.sum(sw1_shares ** 2)), 4) if len(sw1_shares) else 0.0
    sw2_hhi = round(float(np.sum(sw2_shares ** 2)), 4) if len(sw2_shares) else 0.0

    # Infer scope if auto
    if strategy_scope == "auto":
        cid = str(tr_df["config_id"].iloc[0]) if not tr_df.empty else ""
        if "S1" in cid.upper() or "DUAL_RAIL_25_75" in cid.upper() or "SHIELD" in cid.upper() or "BURST" in cid.upper():
            if tr_df["entry_date"].min() >= "2020-01-01" and all(t.startswith(("300", "301", "688", "689")) for t in tr_df["ticker"].astype(str)):
                strategy_scope = "s1_policy_bottom_20cm"
            else:
                strategy_scope = "multi_board_rotation"
        else:
            strategy_scope = "multi_board_rotation"

    era_rows = []
    tot_ex_sum = 0.0
    raw_excesses = {}
    for ename, d0, d1 in SIX_ERAS:
        d1_eff = min(d1, last_cal)
        ws = compute_window_metrics(cal_dates, c300_o, c300_c, tr_df, "_ret_base", by_ticker, buy_cost, sell_cost, d0, d1_eff)
        sub = tr_df[(tr_df["entry_date"] >= d0) & (tr_df["entry_date"] <= d1_eff)]
        top_sw1 = [{"sw1": str(k), "n": int(v), "pct": round(v / max(1, len(sub)) * 100, 1)} for k, v in sub["_causal_sw1"].value_counts().head(3).items()]
        top_sw2 = [{"sw2": str(k), "n": int(v), "pct": round(v / max(1, len(sub)) * 100, 1)} for k, v in sub["_causal_sw2"].value_counts().head(3).items()]
        era_tmt = round(float(sub["_causal_sw1"].isin(TECH_TMT_SW1).mean() * 100.0), 1) if len(sub) else 0.0
        ex_v = float(ws.get("excess_pct") or 0.0)
        raw_excesses[ename] = ex_v
        if ws.get("n_trades", 0) > 0:
            tot_ex_sum += max(ex_v, 0.0)
        era_rows.append({
            "era": ename,
            "window": f"{d0}..{d1_eff}",
            "n_trades": ws.get("n_trades", 0),
            "wr_pct": ws.get("wr_pct"),
            "mean_ret_pct": ws.get("mean_pct"),
            "era_ret_pct": ws.get("ret_pct", 0.0),
            "csi300_pct": ws.get("csi300_pct", 0.0),
            "excess_pct": ex_v,
            "era_mdd_pct": ws.get("mdd_pct", 0.0),
            "tmt_share_pct": era_tmt,
            "top3_sw1": top_sw1,
            "top3_sw2": top_sw2,
        })

    for er in era_rows:
        er["pos_excess_share_pct"] = round(max(er["excess_pct"], 0.0) / tot_ex_sum * 100.0, 1) if (er["n_trades"] > 0 and tot_ex_sum > 1e-6) else 0.0

    # Guardrail status
    active_eras = [er for er in era_rows if er["n_trades"] > 0]
    warns, blocks = [], []
    if strategy_scope != "s1_policy_bottom_20cm":
        if len(active_eras) < 4:
            warns.append(f"cross_era_coverage_thin={len(active_eras)}/6 active eras")
        if tmt_trade_share > 85.0 and total_n >= 20:
            blocks.append(f"single_tech_overfit_tmt_trades={tmt_trade_share}% > 85%")
        elif tmt_trade_share > 60.0 and total_n >= 20:
            warns.append(f"high_tech_concentration_tmt_trades={tmt_trade_share}% > 60%")
    else:
        # 20cm S1 only exists post-2019/2020; check Era3..Era6 coverage and tech concentration
        post20_active = [er for er in era_rows[2:] if er["n_trades"] > 0]
        if len(post20_active) < 3:
            warns.append(f"s1_20cm_post2020_active_eras={len(post20_active)}/4")
        if tmt_trade_share > 80.0:
            warns.append(f"s1_20cm_tmt_concentration={tmt_trade_share}% (inherent 20cm STAR/ChiNext tech skew)")

    status = "BLOCK" if blocks else ("WARN" if warns else "PASS")
    return {
        "status": status,
        "strategy_scope": strategy_scope,
        "active_eras_count": len(active_eras),
        "tmt_trade_share_pct": tmt_trade_share,
        "tmt_pos_pnl_share_pct": tmt_pnl_share,
        "sw1_hhi": sw1_hhi,
        "sw2_hhi": sw2_hhi,
        "top5_sw1_overall": [{"sw1": str(k), "n": int(v), "pct": round(v / max(1, total_n) * 100, 1)} for k, v in tr_df["_causal_sw1"].value_counts().head(5).items()],
        "top5_sw2_overall": [{"sw2": str(k), "n": int(v), "pct": round(v / max(1, total_n) * 100, 1)} for k, v in tr_df["_causal_sw2"].value_counts().head(5).items()],
        "eras": era_rows,
        "cross_era_health_gate": health_summary or {"status": "NOT_RUN"},
        "warnings": warns,
        "blocks": blocks,
    }


# ==============================================================================
# MODULE (b): Earnings Calendar Regime Breakdown (Verify 4/8/10 vs Vacuum 11-3 + Wave 9 Four-Season)
# ==============================================================================
def _cal_regime_of_month(m: int) -> str:
    if m in (4, 8, 10):
        return "EARNINGS_VERIFY_4_8_10"
    if m in (11, 12, 1, 2, 3):
        return "VACUUM_11_3"
    return "TRANSITION_5_6_7_9"


def _summarize_entry_and_mtm_buckets(tr_df: pd.DataFrame, daily_mtm_df: pd.DataFrame, entry_groups: pd.Series, mtm_groups: pd.Series, keys: tuple[str, ...]) -> tuple[dict, dict]:
    entry_lens = {}
    for reg in keys:
        sub = tr_df[entry_groups == reg]
        if sub.empty:
            entry_lens[reg] = {"n_trades": 0, "share_pct": 0.0, "wr_pct": None, "mean_ret_pct": None, "pl_ratio": None, "sum_alloc_ret_pct": 0.0}
            continue
        ra = sub["_ret_base"].to_numpy(np.float64)
        af = sub["alloc_frac"].fillna(0.5).to_numpy(np.float64)
        wins, losses = ra[ra > 0], ra[ra <= 0]
        pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) and len(losses) and abs(float(np.mean(losses))) > 1e-9) else (99.0 if not len(losses) else 0.0)
        entry_lens[reg] = {
            "n_trades": int(len(ra)),
            "share_pct": round(len(ra) / max(1, len(tr_df)) * 100.0, 1),
            "wr_pct": round(float(np.mean(ra > 0) * 100.0), 1),
            "mean_ret_pct": round(float(np.mean(ra) * 100.0), 2),
            "pl_ratio": round(pl, 2),
            "sum_alloc_ret_pct": round(float(np.sum(ra * af) * 100.0), 1),
        }

    holding_lens = {}
    for reg in keys:
        sub = daily_mtm_df[mtm_groups == reg]
        pr = sub["port_ret"].to_numpy(np.float64)
        cr = sub["csi300_ret"].to_numpy(np.float64)
        al = sub["alloc"].to_numpy(np.float64)
        cum_p = (float(np.prod(1.0 + pr)) - 1.0) * 100.0
        cum_c = (float(np.prod(1.0 + cr)) - 1.0) * 100.0
        active_m = al > 1e-6
        act_days = int(np.sum(active_m))
        act_wr = round(float(np.mean(pr[active_m] > 0) * 100.0), 1) if act_days else None
        nav_reg = np.cumprod(1.0 + pr)
        pk = np.maximum.accumulate(np.concatenate(([1.0], nav_reg)))
        mdd_reg = float(np.min(np.concatenate(([1.0], nav_reg)) / np.maximum(pk, 1e-12) - 1.0)) * 100.0
        holding_lens[reg] = {
            "total_days": int(len(sub)),
            "active_days": act_days,
            "avg_exposure_pct": round(float(np.mean(al) * 100.0), 1),
            "cum_ret_pct": round(cum_p, 1),
            "csi300_cum_ret_pct": round(cum_c, 1),
            "excess_pct": round(cum_p - cum_c, 1),
            "active_day_win_pct": act_wr,
            "regime_mdd_pct": round(mdd_reg, 1),
        }
    return entry_lens, holding_lens


def audit_earnings_calendar_regimes(tr_df: pd.DataFrame, daily_mtm_df: pd.DataFrame, health_summary: dict | None = None) -> dict:
    tr_ent_m = pd.to_datetime(tr_df["entry_date"]).dt.month.map(_cal_regime_of_month)
    dm_m = pd.to_datetime(daily_mtm_df["date"]).dt.month.map(_cal_regime_of_month)
    entry_lens, holding_lens = _summarize_entry_and_mtm_buckets(
        tr_df, daily_mtm_df, tr_ent_m, dm_m, ("EARNINGS_VERIFY_4_8_10", "VACUUM_11_3", "TRANSITION_5_6_7_9")
    )

    tr_w9 = tr_df["entry_date"].astype(str).map(_wave9_season_of_date)
    dm_w9 = daily_mtm_df["date"].astype(str).map(_wave9_season_of_date)
    w9_entry, w9_holding = _summarize_entry_and_mtm_buckets(tr_df, daily_mtm_df, tr_w9, dm_w9, WAVE9_SEASONS)

    cal_rules = _load_wave9_cal_rules()
    w9_mult_ref = {}
    for sk, sv in cal_rules.get("four_season_weight_multipliers", {}).items():
        w9_mult_ref[sk] = {
            "label": sv.get("label", sk),
            "date_ranges_mmdd": sv.get("date_ranges_mmdd", []),
            "strategy_overrides": sv.get("strategy_overrides", {}),
        }

    ev_ent = entry_lens["EARNINGS_VERIFY_4_8_10"]
    ev_hld = holding_lens["EARNINGS_VERIFY_4_8_10"]
    warns, blocks = [], []
    if ev_ent["n_trades"] >= 10 and (ev_ent["wr_pct"] or 100.0) < 35.0 and (ev_ent["mean_ret_pct"] or 0.0) < -3.0 and ev_hld["excess_pct"] < -15.0:
        blocks.append(f"earnings_verify_4_8_10_guillotine_collapse: WR={ev_ent['wr_pct']}%, mean={ev_ent['mean_ret_pct']}%, hld_ex={ev_hld['excess_pct']}%")
    elif ev_ent["n_trades"] >= 5 and ((ev_ent["wr_pct"] or 100.0) < 45.0 or (ev_ent["mean_ret_pct"] or 0.0) < -1.0 or ev_hld["excess_pct"] < -5.0):
        warns.append(f"earnings_verify_4_8_10_softness: WR={ev_ent['wr_pct']}%, mean={ev_ent['mean_ret_pct']}%, hld_ex={ev_hld['excess_pct']}%")

    status = "BLOCK" if blocks else ("WARN" if warns else "PASS")
    return {
        "status": status,
        "by_entry_date": entry_lens,
        "by_holding_day_mtm": holding_lens,
        "wave9_four_seasons_entry": w9_entry,
        "wave9_four_seasons_holding_mtm": w9_holding,
        "april_guillotine_audit": (health_summary or {}).get("april_guillotine_audit", {}),
        "wave9_seasonal_multipliers": w9_mult_ref,
        "warnings": warns,
        "blocks": blocks,
    }


# ==============================================================================
# MODULE (c): Pluggable Walk-Forward Annual Rolling Blind Test Framework
# ==============================================================================
def run_walk_forward_audit(
    years: list[int],
    fit_fn: Callable[[int, dict], dict],
    eval_fn: Callable[[int, dict, dict], dict],
    fixed_is_nav_df: pd.DataFrame | None = None,
    context: dict | None = None,
) -> dict:
    """
    Generic strictly-causal Walk-Forward rolling blind test engine.
    For each blind year Y in `years`:
      1. Calls `fit_fn(Y - 1, ctx)` which MUST only observe data <= (Y-1)-12-31 and returns locked params (incl optional 'mu_star').
      2. Calls `eval_fn(Y, params, ctx)` which evaluates strictly year Y blindly and returns:
         {'daily_ret': array/Series, 'csi300_ret': array/Series, 'n_trades': int, 'wr_pct': float, ...}.
      3. Stitches blind OOS years into continuous Walk-Forward NAV & compares against fixed_is_nav_df if provided.
    """
    ctx = dict(context or {})
    yearly_records = []
    stitched_port_rets = []
    stitched_csi_rets = []
    mu_centers = []

    for yr in years:
        train_cutoff = f"{yr - 1}-12-31"
        ctx_yr = dict(ctx)
        ctx_yr["_strict_train_cutoff"] = train_cutoff
        params = fit_fn(yr - 1, ctx_yr)
        assert isinstance(params, dict), f"fit_fn({yr - 1}) must return dict"
        res_y = eval_fn(yr, params, ctx_yr)

        pr = np.asarray(res_y.get("daily_ret", []), dtype=np.float64)
        cr = np.asarray(res_y.get("csi300_ret", []), dtype=np.float64)
        if len(pr) > 0:
            stitched_port_rets.append(pr)
            stitched_csi_rets.append(cr if len(cr) == len(pr) else np.zeros_like(pr))
            yr_ret = (float(np.prod(1.0 + pr)) - 1.0) * 100.0
            yr_csi = (float(np.prod(1.0 + cr)) - 1.0) * 100.0 if len(cr) == len(pr) else 0.0
            nav_y = np.cumprod(1.0 + pr)
            pk_y = np.maximum.accumulate(np.concatenate(([1.0], nav_y)))
            mdd_y = float(np.min(np.concatenate(([1.0], nav_y)) / np.maximum(pk_y, 1e-12) - 1.0)) * 100.0
        else:
            yr_ret = float(res_y.get("ret_pct", 0.0))
            yr_csi = float(res_y.get("csi300_pct", 0.0))
            mdd_y = float(res_y.get("mdd_pct", 0.0))

        if "mu_star" in params and params["mu_star"] is not None:
            mu_centers.append(float(params["mu_star"]))

        yearly_records.append({
            "year": int(yr),
            "train_cutoff": train_cutoff,
            "locked_params": params,
            "n_trades": int(res_y.get("n_trades", 0)),
            "wr_pct": res_y.get("wr_pct"),
            "ret_pct": round(yr_ret, 2),
            "csi300_pct": round(yr_csi, 2),
            "excess_pct": round(yr_ret - yr_csi, 2),
            "mdd_pct": round(mdd_y, 2),
        })

    if stitched_port_rets:
        all_pr = np.concatenate(stitched_port_rets)
        all_cr = np.concatenate(stitched_csi_rets)
        wf_nav = np.cumprod(1.0 + all_pr)
        c_nav = np.cumprod(1.0 + all_cr)
        wf_ret = (float(wf_nav[-1]) - 1.0) * 100.0
        wf_csi = (float(c_nav[-1]) - 1.0) * 100.0
        pk = np.maximum.accumulate(np.concatenate(([1.0], wf_nav)))
        wf_mdd = float(np.min(np.concatenate(([1.0], wf_nav)) / np.maximum(pk, 1e-12) - 1.0)) * 100.0
        yrs_n = max(len(all_pr) / 243.0, 0.25)
        cagr = (float(wf_nav[-1]) ** (1.0 / yrs_n) - 1.0) * 100.0
        wf_calmar = round(cagr / abs(wf_mdd), 2) if abs(wf_mdd) > 1e-6 else 0.0
        wf_sharpe = round(float(np.mean(all_pr)) / max(float(np.std(all_pr)), 1e-9) * np.sqrt(243.0), 2)
    else:
        fac_p = np.prod([1.0 + r["ret_pct"] / 100.0 for r in yearly_records])
        fac_c = np.prod([1.0 + r["csi300_pct"] / 100.0 for r in yearly_records])
        wf_ret = (float(fac_p) - 1.0) * 100.0
        wf_csi = (float(fac_c) - 1.0) * 100.0
        wf_mdd = min((r["mdd_pct"] for r in yearly_records), default=0.0)
        wf_calmar, wf_sharpe = 0.0, 0.0

    # Parameter center stability
    mu_cv = None
    max_step_drift = None
    if len(mu_centers) >= 2:
        arr_m = np.array(mu_centers, dtype=np.float64)
        mu_cv = round(float(np.std(arr_m) / max(abs(np.mean(arr_m)), 1e-9)), 3)
        max_step_drift = round(float(np.max(np.abs(np.diff(arr_m)))), 4)

    # Divergence vs Fixed IS-locked NAV over same years
    fixed_cmp = {}
    if fixed_is_nav_df is not None and not fixed_is_nav_df.empty and years:
        y0_s, y1_s = f"{min(years)}-01-01", f"{max(years)}-12-31"
        sub_f = fixed_is_nav_df[(fixed_is_nav_df["date"] >= y0_s) & (fixed_is_nav_df["date"] <= y1_s)]
        if not sub_f.empty:
            f_ret = (float(np.prod(1.0 + sub_f["port_ret"].to_numpy(np.float64))) - 1.0) * 100.0
            fixed_cmp = {
                "fixed_is_same_span_ret_pct": round(f_ret, 2),
                "wf_vs_fixed_ratio": round(wf_ret / f_ret, 3) if abs(f_ret) > 1e-6 else None,
            }

    pos_excess_yrs = sum(1 for r in yearly_records if r["excess_pct"] > 0)
    stability_score = round(100.0 * (pos_excess_yrs / max(1, len(yearly_records))) * (1.0 - min(0.5, (mu_cv or 0.0))), 1)
    status = "PASS" if (wf_ret - wf_csi > 0 and pos_excess_yrs >= max(1, len(yearly_records) // 2)) else "WARN"
    return {
        "status": status,
        "years": years,
        "wf_ret_pct": round(wf_ret, 2),
        "wf_csi300_pct": round(wf_csi, 2),
        "wf_excess_pct": round(wf_ret - wf_csi, 2),
        "wf_mdd_pct": round(wf_mdd, 2),
        "wf_calmar": wf_calmar,
        "wf_sharpe": wf_sharpe,
        "pos_excess_years": f"{pos_excess_yrs}/{len(yearly_records)}",
        "mu_star_cv": mu_cv,
        "max_step_drift": max_step_drift,
        "stability_score": stability_score,
        "fixed_is_comparison": fixed_cmp,
        "yearly": yearly_records,
    }


def run_builtin_wf_demo() -> dict:
    """Built-in lightweight verification test of Walk-Forward rolling on real A-share CSI300/large-cap trend data."""
    mv2 = pd.read_parquet(MACRO_V2_PARQ, columns=["date", "csi300_close", "csi300_cc_ret", "csi300_ab20", "csi300_ab60", "all_a_above_ma20", "macro_trend_score"]).sort_values("date").reset_index(drop=True)
    mv2["yr"] = mv2["date"].str.slice(0, 4).astype(int)

    def _fit_fn(train_end_year: int, ctx: dict) -> dict:
        sub = mv2[(mv2["yr"] >= 2016) & (mv2["yr"] <= train_end_year)].copy()
        assert sub["date"].max() <= ctx["_strict_train_cutoff"], "WF train leak!"
        best_thr, best_sh = 55.0, -999.0
        for thr in (45.0, 50.0, 55.0, 60.0, 65.0):
            sig = (sub["macro_trend_score"].shift(1).fillna(0.0) >= thr).astype(float)
            pr = sig * sub["csi300_cc_ret"].fillna(0.0)
            sh = float(pr.mean()) / max(float(pr.std()), 1e-9) * np.sqrt(243.0)
            if sh > best_sh:
                best_sh, best_thr = sh, thr
        return {"mu_star": best_thr, "train_sharpe": round(best_sh, 2)}

    def _eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        sub = mv2[mv2["yr"] == yr].copy()
        thr = params["mu_star"]
        sig = (sub["macro_trend_score"].shift(1).fillna(0.0) >= thr).astype(float)
        pr = (sig * sub["csi300_cc_ret"].fillna(0.0)).to_numpy(np.float64)
        cr = sub["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
        return {"daily_ret": pr, "csi300_ret": cr, "n_trades": int((sig.diff().fillna(0) > 0).sum()), "wr_pct": round(float(np.mean(pr[sig > 0] > 0) * 100), 1) if (sig > 0).any() else None}

    return run_walk_forward_audit([2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], _fit_fn, _eval_fn)


# ==============================================================================
# MODULE (d): Parameter +/-20% Plateau Stability Audit
# ==============================================================================
def audit_parameter_plateau(
    param_grid_input: pd.DataFrame | str | Path | dict | None,
    base_metrics: dict,
    config_id: str = "",
) -> dict:
    if param_grid_input is None:
        return {"status": "WARN", "reason": "NO_PARAM_GRID_PROVIDED", "plateau_pass": None}

    base_ret = float(base_metrics.get("ret_pct") or 1.0)
    base_wr = float(base_metrics.get("wr_pct") or 50.0)
    pts = []

    # Case 1: Path or dict from S2 redteam/blind_eval JSON
    if isinstance(param_grid_input, (str, Path)):
        p = Path(param_grid_input)
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            plat_dict = data.get("extra_plateaus") or data.get("plateau") or {}
            anchors_ret = {
                str(r["config_id"]): float(r["ret_10y"])
                for r in data.get("pareto_rows", [])
                if "config_id" in r and "ret_10y" in r
            }
            anchors_wr = {
                str(r["config_id"]): float(r["wr_10y"])
                for r in data.get("pareto_rows", [])
                if "config_id" in r and "wr_10y" in r
            }
            if config_id in plat_dict:
                matched_keys = [config_id]
            elif ("SHDA" in config_id.upper() and "BSTB" in config_id.upper()) or "S2_DR40" in config_id.upper():
                matched_keys = [k for k in plat_dict if ("SHD_A" in k or "BST_B" in k)]
            else:
                matched_keys = [k for k in plat_dict if k in config_id]
            if not matched_keys and plat_dict:
                matched_keys = [next(iter(plat_dict.keys()))]

            for k_leg in matched_keys:
                entry = plat_dict.get(k_leg) or {}
                anc_r = anchors_ret.get(k_leg, base_ret)
                anc_w = anchors_wr.get(k_leg, base_wr)
                for pt in entry.get("points", []):
                    pt_r = float(pt.get("ret_10y", 0.0))
                    pt_w = float(pt.get("wr_10y", 0.0))
                    pts.append({
                        "leg": k_leg,
                        "param": f"{k_leg}:{pt.get('perturbation', '')}",
                        "ret_pct": pt_r,
                        "wr_pct": pt_w,
                        "anchor_ret_pct": round(anc_r, 1),
                        "ret_retent_pct": round(pt_r / anc_r * 100.0, 1) if anc_r > 1e-6 else 0.0,
                        "wr_drop_pp": round(anc_w - pt_w, 1),
                        "oos_ex": float(pt.get("oos2426_ex", 0.0)),
                        "pass": bool(pt.get("pass", True)),
                    })
        else:
            df_g = pd.read_csv(p)
            param_grid_input = df_g

    if isinstance(param_grid_input, pd.DataFrame):
        df_g = param_grid_input.copy()
        # Handle S1 w2b_ablation.csv schema
        if "record_type" in df_g.columns and "PLATEAU" in df_g["record_type"].astype(str).str.upper().str.cat(sep=","):
            anc_rows = df_g[df_g["record_type"].astype(str).str.upper() == "ANCHOR"]
            anchors_ret = {str(r.target_id): float(r.Full10Y_ret) for r in anc_rows.itertuples(index=False)}
            anchors_wr = {str(r.target_id): float(r.Full10Y_wr) for r in anc_rows.itertuples(index=False)}

            if "DUAL_RAIL_25_75" in config_id.upper():
                m_sub = (
                    ((df_g["target_id"] == config_id) & (df_g["record_type"].astype(str).str.upper() == "WEIGHT_SENS"))
                    | (df_g["target_id"].isin(["SHIELD_V4", "BURST_V4_A"]) & df_g["record_type"].astype(str).str.contains("PLAT", case=False, na=False))
                )
                sub = df_g[m_sub].copy()
            else:
                sub = df_g[df_g["record_type"].astype(str).str.contains("PLAT", case=False, na=False)].copy()
                if config_id and (sub["target_id"] == config_id).any():
                    sub = sub[sub["target_id"] == config_id]

            for r in sub.itertuples(index=False):
                tid = str(r.target_id)
                anc_r = anchors_ret.get(tid, base_ret)
                anc_w = anchors_wr.get(tid, base_wr)
                pt_r = float(r.Full10Y_ret)
                pt_w = float(r.Full10Y_wr)
                pts.append({
                    "leg": tid,
                    "param": f"{tid}:{r.component}",
                    "ret_pct": pt_r,
                    "wr_pct": pt_w,
                    "anchor_ret_pct": round(anc_r, 1),
                    "ret_retent_pct": round(pt_r / anc_r * 100.0, 1) if anc_r > 1e-6 else 0.0,
                    "wr_drop_pp": round(anc_w - pt_w, 1),
                    "oos_ex": float(getattr(r, "OOS2426_ret", 0.0) or 0.0),
                    "pass": "PASS" in str(r.status).upper(),
                })
        else:
            # Generic schema: param_name, ret_pct, wr_pct, pass (optional)
            for r in df_g.itertuples(index=False):
                ret_v = float(getattr(r, "ret_pct", getattr(r, "ret_10y", 0.0)))
                wr_v = float(getattr(r, "wr_pct", getattr(r, "wr_10y", 0.0)))
                ok_v = bool(getattr(r, "pass", ret_v > 0 and wr_v >= 50.0))
                pts.append({
                    "leg": config_id or "base",
                    "param": str(getattr(r, "param_name", getattr(r, "perturbation", "pt"))),
                    "ret_pct": ret_v,
                    "wr_pct": wr_v,
                    "anchor_ret_pct": round(base_ret, 1),
                    "ret_retent_pct": round(ret_v / base_ret * 100.0, 1) if base_ret > 1e-6 else 0.0,
                    "wr_drop_pp": round(base_wr - wr_v, 1),
                    "oos_ex": float(getattr(r, "oos_excess", getattr(r, "oos2426_ex", 0.0)) or 0.0),
                    "pass": ok_v,
                })

    if not pts:
        return {"status": "WARN", "reason": "EMPTY_PARAM_GRID_FOR_CONFIG", "plateau_pass": None}

    rets = np.array([p["ret_pct"] for p in pts], dtype=np.float64)
    retents = np.array([p["ret_retent_pct"] for p in pts], dtype=np.float64)
    wr_drops = np.array([p["wr_drop_pp"] for p in pts], dtype=np.float64)
    pass_cnt = sum(1 for p in pts if p["pass"])
    pass_rate = round(pass_cnt / len(pts) * 100.0, 1)

    min_ret = float(np.min(rets))
    med_ret = float(np.median(rets))
    min_ret_retent = round(float(np.min(retents)), 1)
    med_ret_retent = round(float(np.median(retents)), 1)
    max_wr_drop = round(float(np.max(wr_drops)), 1)
    cliff = bool((min_ret <= 0.0) or (med_ret_retent < 50.0) or (max_wr_drop > 25.0))
    plat_pass = bool(pass_rate >= 75.0 and not (min_ret <= 0.0))

    status = "BLOCK" if (cliff and pass_rate < 50.0) else ("WARN" if not plat_pass else "PASS")
    return {
        "status": status,
        "plateau_pass": plat_pass,
        "n_points": len(pts),
        "pass_count": pass_cnt,
        "pass_rate_pct": pass_rate,
        "base_ret_pct": round(base_ret, 1),
        "min_neighbor_ret_pct": round(min_ret, 1),
        "median_neighbor_ret_pct": round(med_ret, 1),
        "min_ret_retention_pct": min_ret_retent,
        "median_ret_retention_pct": med_ret_retent,
        "max_wr_drop_pp": max_wr_drop,
        "cliff_drop_detected": cliff,
        "points_sample": pts[:24],
    }


# ==============================================================================
# MODULE (e): 4 Bear Market Intervals + Cooling Valve Ablation
# ==============================================================================
def audit_bear_markets_and_valve(
    tr_df: pd.DataFrame,
    cal_dates: np.ndarray,
    c300_o: np.ndarray,
    c300_c: np.ndarray,
    mv2_df: pd.DataFrame,
    by_ticker: dict[str, dict],
    buy_cost: float,
    sell_cost: float,
    valve_ablation_navs: dict | str | Path | None = None,
) -> dict:
    last_cal = str(cal_dates[-1])
    bear_results = []
    for bname, d0, d1 in BEAR_INTERVALS:
        d1_eff = min(d1, last_cal)
        if d0 > last_cal:
            continue
        ws = compute_window_metrics(cal_dates, c300_o, c300_c, tr_df, "_ret_base", by_ticker, buy_cost, sell_cost, d0, d1_eff)
        bear_results.append({"interval": bname, "window": f"{d0}..{d1_eff}", **ws})

    # Counterfactual V2 cooling valve check on entries
    v2_map = dict(zip(mv2_df["date"].astype(str), mv2_df["v2_m1_dual_lock_t1"].fillna(1.0).astype(float)))
    sig_col = "signal_date" if "signal_date" in tr_df.columns else "entry_date"
    sig_v2 = np.array([v2_map.get(str(d)[:10], 1.0) for d in tr_df[sig_col]], dtype=np.float64)
    n_in_freeze = int(np.sum(sig_v2 <= 0.0))

    valve_ablation_summary = {}
    if isinstance(valve_ablation_navs, (str, Path)) and Path(valve_ablation_navs).exists():
        valve_ablation_navs = json.loads(Path(valve_ablation_navs).read_text(encoding="utf-8"))

    if isinstance(valve_ablation_navs, dict) and ("with_valve" in valve_ablation_navs and "no_valve" in valve_ablation_navs):
        # User supplied explicit NAV series
        def _nav_stats(nav_df: pd.DataFrame) -> dict:
            nd = nav_df.sort_values("date").reset_index(drop=True)
            r = nd["ret"].to_numpy(np.float64) if "ret" in nd.columns else np.r_[0.0, np.diff(nd["nav"]) / np.maximum(nd["nav"].iloc[:-1], 1e-12)]
            nav = np.cumprod(1.0 + r)
            pk = np.maximum.accumulate(np.concatenate(([1.0], nav)))
            mdd = float(np.min(np.concatenate(([1.0], nav)) / np.maximum(pk, 1e-12) - 1.0)) * 100.0
            tot = (float(nav[-1]) - 1.0) * 100.0
            yrs = max(len(r) / 243.0, 0.25)
            cal = ((float(nav[-1]) ** (1.0 / yrs) - 1.0) * 100.0) / abs(mdd) if abs(mdd) > 1e-6 else 0.0
            return {"ret_pct": round(tot, 1), "mdd_pct": round(mdd, 1), "calmar": round(cal, 2), "df": nd.assign(_r=r)}

        wv = _nav_stats(pd.DataFrame(valve_ablation_navs["with_valve"]))
        nv = _nav_stats(pd.DataFrame(valve_ablation_navs["no_valve"]))
        bull_win = [("2019-01-02", "2020-12-31"), ("2024-09-24", "2025-12-31")]
        bull_cost = 0.0
        for b0, b1 in bull_win:
            rw = wv["df"][(wv["df"]["date"] >= b0) & (wv["df"]["date"] <= b1)]["_r"].to_numpy(np.float64)
            rn = nv["df"][(nv["df"]["date"] >= b0) & (nv["df"]["date"] <= b1)]["_r"].to_numpy(np.float64)
            if len(rw) and len(rn):
                bull_cost += ((np.prod(1 + rw) - 1) - (np.prod(1 + rn) - 1)) * 100.0
        valve_ablation_summary = {
            "mode": "EXPLICIT_VALVE_NAV_ABLATION",
            "with_valve_ret_pct": wv["ret_pct"],
            "no_valve_ret_pct": nv["ret_pct"],
            "with_valve_mdd_pct": wv["mdd_pct"],
            "no_valve_mdd_pct": nv["mdd_pct"],
            "mdd_saved_pp": round(wv["mdd_pct"] - nv["mdd_pct"], 1),
            "calmar_with_valve": wv["calmar"],
            "calmar_no_valve": nv["calmar"],
            "bull_missed_upside_pp": round(bull_cost, 1),
        }
    else:
        # Counterfactual gate using V2 freeze signal on trade entries
        tr_gated = tr_df[sig_v2 > 0.0].copy()
        w_act = compute_window_metrics(cal_dates, c300_o, c300_c, tr_df, "_ret_base", by_ticker, buy_cost, sell_cost, "2016-01-04", last_cal)
        w_gat = compute_window_metrics(cal_dates, c300_o, c300_c, tr_gated, "_ret_base", by_ticker, buy_cost, sell_cost, "2016-01-04", last_cal)
        bear_act_mdd = np.mean([b["mdd_pct"] for b in bear_results]) if bear_results else 0.0
        bear_gat_mdds = []
        for _, d0, d1 in BEAR_INTERVALS:
            if d0 <= last_cal:
                bg = compute_window_metrics(cal_dates, c300_o, c300_c, tr_gated, "_ret_base", by_ticker, buy_cost, sell_cost, d0, min(d1, last_cal))
                bear_gat_mdds.append(bg.get("mdd_pct", 0.0))
        bear_gat_mdd = float(np.mean(bear_gat_mdds)) if bear_gat_mdds else 0.0
        bull_cost = 0.0
        for b0, b1 in [("2019-01-02", "2020-12-31"), ("2024-09-24", "2025-12-31")]:
            wa = compute_window_metrics(cal_dates, c300_o, c300_c, tr_df, "_ret_base", by_ticker, buy_cost, sell_cost, b0, b1)
            wg = compute_window_metrics(cal_dates, c300_o, c300_c, tr_gated, "_ret_base", by_ticker, buy_cost, sell_cost, b0, b1)
            bull_cost += (wg.get("ret_pct", 0.0) - wa.get("ret_pct", 0.0))

        valve_ablation_summary = {
            "mode": "COUNTERFACTUAL_V2_FREEZE_CHECK",
            "trades_entered_during_v2_freeze": n_in_freeze,
            "actual_10y_ret_pct": w_act.get("ret_pct"),
            "actual_10y_mdd_pct": w_act.get("mdd_pct"),
            "actual_10y_calmar": w_act.get("calmar"),
            "v2_gated_10y_ret_pct": w_gat.get("ret_pct"),
            "v2_gated_10y_mdd_pct": w_gat.get("mdd_pct"),
            "v2_gated_10y_calmar": w_gat.get("calmar"),
            "mean_bear_mdd_actual_pct": round(float(bear_act_mdd), 1),
            "mean_bear_mdd_v2_gated_pct": round(float(bear_gat_mdd), 1),
            "bull_window_delta_v2_gated_pp": round(bull_cost, 1),
        }

    warns, blocks = [], []
    if bear_results:
        avg_ex = float(np.mean([b["excess_pct"] for b in bear_results]))
        worst_mdd = float(np.min([b["mdd_pct"] for b in bear_results]))
        if avg_ex < -15.0 and worst_mdd < -45.0:
            blocks.append(f"bear_collapse: avg_excess={avg_ex:.1f}%, worst_mdd={worst_mdd:.1f}%")
        elif worst_mdd < -35.0 or any(b["excess_pct"] < -15.0 for b in bear_results):
            warns.append(f"bear_drawdown_or_lag: worst_mdd={worst_mdd:.1f}%, min_excess={min(b['excess_pct'] for b in bear_results):.1f}%")

    status = "BLOCK" if blocks else ("WARN" if warns else "PASS")
    return {
        "status": status,
        "bear_intervals": bear_results,
        "cooling_valve_ablation": valve_ablation_summary,
        "warnings": warns,
        "blocks": blocks,
    }


# ==============================================================================
# MODULE (f): D15 4-Must-Checks & Execution Integrity Iron Gate
# ==============================================================================
def audit_d15_and_execution_integrity(
    sub: pd.DataFrame,
    by_ticker: dict[str, dict],
    isst_map: dict[tuple[str, str], int],
    kline_hygiene: dict[str, float],
    cal_dates: np.ndarray,
    c300_o: np.ndarray,
    c300_c: np.ndarray,
    con_au: sqlite3.Connection,
    au_dates: set[str],
    trunc_proof_json: dict | str | Path | None = None,
    daily_nav_df: pd.DataFrame | None = None,
    base_bps: int = 30,
) -> tuple[dict, pd.DataFrame]:
    sub = sub.copy().reset_index(drop=True)
    base_bc, base_sc = _cost_pair(base_bps)
    last_cal = str(cal_dates[-1])

    recon_mismatches = 0
    max_ret_diff_pct = 0.0
    zt_open_violations = 0
    dt_open_violations = 0
    sig_amt20_list, t1_amt_list = [], []
    imp50_list, imp200_list, imp1000_list = [], [], []
    au_rows, kline_spot_checks = [], []
    gross_rets = []

    for idx_r, r in enumerate(sub.itertuples(index=False)):
        tk = str(r.ticker)
        c6 = tk[:6]
        sd = str(r.signal_date)
        ed = str(r.entry_date)
        xd = str(r.exit_date)
        rsn = str(getattr(r, "reason", ""))
        rep_ret = float(r.ret)

        gd = by_ticker.get(tk)
        if gd is None or ed not in gd["d_to_i"]:
            recon_mismatches += 1
            gross_rets.append(rep_ret)
            continue

        d2i = gd["d_to_i"]
        if sd in d2i:
            a20 = float(gd["amt20_yi"][d2i[sd]])
            if np.isfinite(a20):
                sig_amt20_list.append(a20)

        ke = d2i[ed]
        vol_e, op_e, ao_e, qf_e, prev_ac_e = (
            float(gd["volume"][ke]), float(gd["open"][ke]), float(gd["adj_open"][ke]),
            float(gd["qfq"][ke]), float(gd["prev_adj_c"][ke]),
        )
        t1_amt = float(gd["amt_yi"][ke]) if np.isfinite(gd["amt_yi"][ke]) else 0.0
        t1_amt_list.append(t1_amt)
        imp50_list.append(impact_bps(50.0, t1_amt))
        imp200_list.append(impact_bps(200.0, t1_amt))
        imp1000_list.append(impact_bps(1000.0, t1_amt))

        st_e = isst_map.get((c6, ed), 0)
        lim_e = _board_limit(tk, ed, st_e)
        if np.isfinite(prev_ac_e) and prev_ac_e > 0 and qf_e > 0:
            zt_px_e = round(prev_ac_e * qf_e * (1.0 + lim_e), 2)
            if vol_e <= 0 or op_e <= 0 or op_e >= zt_px_e - 0.01:
                zt_open_violations += 1

        is_eod_open = rsn in ("EOD_OPEN", "DELIST_END")
        if xd not in d2i:
            pos = int(np.searchsorted(gd["d"], xd, side="right")) - 1
            kx = max(ke, pos)
            ax_px = float(gd["adj_close"][kx])
        else:
            kx = d2i[xd]
            if is_eod_open:
                ax_px = float(gd["adj_close"][kx])
            else:
                st_x = isst_map.get((c6, xd), 0)
                lim_x = _board_limit(tk, xd, st_x)
                prev_ac_x, qf_x, op_x, vol_x = (
                    float(gd["prev_adj_c"][kx]), float(gd["qfq"][kx]),
                    float(gd["open"][kx]), float(gd["volume"][kx]),
                )
                if np.isfinite(prev_ac_x) and prev_ac_x > 0 and qf_x > 0:
                    dt_px_x = round(prev_ac_x * qf_x * (1.0 - lim_x), 2)
                    if vol_x <= 0 or op_x <= 0 or op_x <= dt_px_x + 0.01:
                        dt_open_violations += 1
                ax_px = float(gd["adj_open"][kx])

        g_ret = ax_px / ao_e - 1.0 if (np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ax_px)) else rep_ret
        n_ret_base = (ax_px * (1.0 - base_sc)) / (ao_e * (1.0 + base_bc)) - 1.0
        diff_pct = abs(n_ret_base - rep_ret) * 100.0
        max_ret_diff_pct = max(max_ret_diff_pct, diff_pct)
        if diff_pct >= 0.05:
            recon_mismatches += 1
        gross_rets.append(g_ret)

        if idx_r < 5 or (idx_r % max(1, len(sub) // 10) == 0 and len(kline_spot_checks) < 12):
            kline_spot_checks.append({
                "ticker": tk, "entry_date": ed, "exit_date": xd,
                "raw_open_entry": round(op_e, 3), "qfq_entry": round(qf_e, 4),
                "rep_ret_pct": round(rep_ret * 100, 3), "recon_ret_pct": round(n_ret_base * 100, 3),
                "diff_bps": round(diff_pct * 100, 3),
            })

        if ed in au_dates and len(au_rows) < 60:
            au_q = con_au.execute(
                "SELECT ts, price, prevclose, amount FROM snapf "
                "WHERE date=? AND code=? AND ts>='09:25:00' AND ts<='09:30:05' AND amount>0 ORDER BY ts LIMIT 1",
                (ed, c6),
            ).fetchone()
            if au_q is not None:
                ts, px, _, amt_w = au_q
                au_rows.append({
                    "entry_date": ed, "ticker": tk, "ts": ts, "au_price": px,
                    "open_match_wan": round(float(amt_w or 0.0), 1), "t1_amt_yi": round(t1_amt, 2),
                })

    sub["_gross_ret"] = gross_rets
    sub["_ret_base"] = [(1.0 + g) * (1.0 - base_sc) / (1.0 + base_bc) - 1.0 for g in gross_rets]
    for bps in (30, 50, 80):
        bc, sc = _cost_pair(bps)
        sub[f"ret_{bps}bps"] = (1.0 + sub["_gross_ret"]) * (1.0 - sc) / (1.0 + bc) - 1.0

    windows = {
        "IS_16_23": ("2016-01-04", "2023-12-31"),
        "OOS_24_26": ("2024-01-02", last_cal),
        "IS_16_24": ("2016-01-04", "2024-12-31"),
        "OOS_25_26": ("2025-01-02", last_cal),
        "Recent_3Y": ("2024-01-02", last_cal),
        "Full_10Y": ("2016-01-04", last_cal),
    }
    for yr in range(2016, 2027):
        windows[f"yr{yr}"] = (f"{yr}-01-01", f"{yr}-12-31" if yr < 2026 else last_cal)

    stress = {}
    for bps in (30, 50, 80):
        bc, sc = _cost_pair(bps)
        rcol = f"ret_{bps}bps"
        stress[f"bps_{bps}"] = {
            wk: compute_window_metrics(cal_dates, c300_o, c300_c, sub, rcol, by_ticker, bc, sc, d0, d1)
            for wk, (d0, d1) in windows.items()
        }

    # Optional external daily_nav_df reconciliation
    nav_recon_diff = None
    if daily_nav_df is not None and not daily_nav_df.empty:
        mtm_df = build_daily_mtm_series(cal_dates, c300_o, c300_c, sub, by_ticker, base_bc, base_sc)
        m = mtm_df.merge(daily_nav_df[["date", "nav"]], on="date", how="inner", suffixes=("_mtm", "_ext"))
        if not m.empty:
            nav_recon_diff = round(float((m["nav_mtm"] - m["nav_ext"]).abs().max()), 6)

    # Truncation proof verification
    trunc_status = "NOT_PROVIDED"
    trunc_diff = None
    trunc_mismatches = None
    if trunc_proof_json is not None:
        tp = json.loads(Path(trunc_proof_json).read_text(encoding="utf-8")) if isinstance(trunc_proof_json, (str, Path)) else dict(trunc_proof_json)
        trunc_diff = tp.get("trunc_max_abs_diff", tp.get("max_abs_nav_diff", tp.get("max_abs_diff")))
        trunc_mismatches = tp.get("trade_mismatches", 0)
        if trunc_diff is not None and float(trunc_diff) == 0.0 and int(trunc_mismatches or 0) == 0:
            trunc_status = "PASS"
        else:
            trunc_status = "FAIL"

    dt_defer_stats = {}
    if "dt_defer_days" in sub.columns:
        dtd = sub["dt_defer_days"].fillna(0).astype(int)
        dt_defer_stats = {"deferred_trades_cnt": int((dtd > 0).sum()), "max_defer_days": int(dtd.max())}

    sig_a = np.array(sig_amt20_list, dtype=np.float64) if sig_amt20_list else np.array([])
    t1_a = np.array(t1_amt_list, dtype=np.float64) if t1_amt_list else np.array([])
    lt2_sig_cnt = int(np.sum(sig_a < 2.0)) if len(sig_a) else 0
    s30, s80 = stress["bps_30"], stress["bps_80"]
    r30_10y = float(s30["Full_10Y"].get("ret_pct") or 0.0)
    r80_10y = float(s80["Full_10Y"].get("ret_pct") or 0.0)
    retent_80 = round(r80_10y / r30_10y * 100.0, 1) if r30_10y > 1e-6 else 0.0

    blocks, warns = [], []
    if kline_hygiene["max_adj_close_div_qfq_diff"] > 1e-4:
        blocks.append(f"adj_close!=close/qfq_factor diff={kline_hygiene['max_adj_close_div_qfq_diff']}")
    if kline_hygiene["delisted_qfq_ne_1_cnt"] > 0:
        blocks.append(f"delisted_qfq_ne_1={kline_hygiene['delisted_qfq_ne_1_cnt']}")
    if recon_mismatches > 0 or max_ret_diff_pct >= 0.05:
        blocks.append(f"kline_recon_mismatch={recon_mismatches} max_diff={max_ret_diff_pct:.4f}%")
    if zt_open_violations > 0:
        blocks.append(f"zt_open_violations={zt_open_violations}")
    if dt_open_violations > 0:
        blocks.append(f"dt_open_violations={dt_open_violations}")
    if lt2_sig_cnt > 0:
        blocks.append(f"signal_amt20_lt_2yi={lt2_sig_cnt}/{len(sig_a)}")
    if float(s30["Full_10Y"].get("ex_top2_pct") or 0.0) <= 0.0:
        blocks.append(f"Full10Y_ex_top2={s30['Full_10Y'].get('ex_top2_pct')}% <= 0")
    if r80_10y <= 0.0:
        blocks.append(f"Full10Y_80bps_ret={r80_10y}% <= 0")
    if float(s30["OOS_24_26"].get("ret_pct") or 0.0) <= 0.0:
        blocks.append(f"OOS2426_ret={s30['OOS_24_26'].get('ret_pct')}% <= 0")
    if trunc_status == "FAIL":
        blocks.append(f"trunc_20241231_failed diff={trunc_diff} mismatches={trunc_mismatches}")

    if trunc_status == "NOT_PROVIDED":
        warns.append("trunc_20241231_proof_not_provided")
    if float(s30["OOS_24_26"].get("excess_pct") or 0.0) <= 0.0:
        warns.append(f"OOS2426_excess={s30['OOS_24_26'].get('excess_pct')}% <= 0")
    if float(s30["OOS_25_26"].get("excess_pct") or 0.0) <= 0.0:
        warns.append(f"OOS2526_excess={s30['OOS_25_26'].get('excess_pct')}% <= 0")
    if imp200_list and float(np.median(imp200_list)) > 80.0:
        warns.append(f"imp_200w_med={np.median(imp200_list):.1f}bps > 80bps")
    if any(a["open_match_wan"] < 150.0 for a in au_rows):
        bad_au = [f"{a['ticker']}({a['open_match_wan']}w)" for a in au_rows if a["open_match_wan"] < 150.0]
        warns.append(f"auction_0925_thin: {', '.join(bad_au[:5])}")

    status = "BLOCK" if blocks else ("WARN" if warns else "PASS")
    res = {
        "status": status,
        "kline_integrity": {
            **kline_hygiene,
            "max_ret_diff_pct": round(max_ret_diff_pct, 5),
            "recon_mismatches_ge_5bps": int(recon_mismatches),
            "zt_open_violations": int(zt_open_violations),
            "dt_open_violations": int(dt_open_violations),
            "dt_defer_stats": dt_defer_stats,
            "daily_nav_recon_max_diff": nav_recon_diff,
            "spot_checks": kline_spot_checks,
        },
        "liquidity_and_auction": {
            "signal_amt20_checked": int(len(sig_a)),
            "signal_amt20_min_yi": round(float(np.min(sig_a)), 2) if len(sig_a) else None,
            "signal_amt20_lt_2yi_cnt": lt2_sig_cnt,
            "t1_amt_min_yi": round(float(np.min(t1_a)), 2) if len(t1_a) else None,
            "t1_amt_med_yi": round(float(np.median(t1_a)), 2) if len(t1_a) else None,
            "imp_50w_med_bps": round(float(np.median(imp50_list)), 1) if imp50_list else None,
            "imp_200w_med_bps": round(float(np.median(imp200_list)), 1) if imp200_list else None,
            "imp_1000w_med_bps": round(float(np.median(imp1000_list)), 1) if imp1000_list else None,
            "auction_0925_checked": int(len(au_rows)),
            "auction_0925_samples": au_rows[:12],
        },
        "truncation_20241231": {"status": trunc_status, "max_abs_diff": trunc_diff, "trade_mismatches": trunc_mismatches},
        "retention_80_vs_30_pct": retent_80,
        "stress_30_50_80": stress,
        "warnings": warns,
        "blocks": blocks,
    }
    return res, sub


# ==============================================================================
# MASTER ENTRYPOINT & MARKDOWN RENDERER
# ==============================================================================
def _fmt_zh_signed(v: Any, unit: str = "%", dec: int = 1) -> str:
    if v is None:
        return "无"
    fv = float(v)
    if abs(fv) < 10 ** (-(dec + 1)):
        return f"0.{ '0' * dec }{unit}" if dec > 0 else f"0{unit}"
    if fv < 0:
        return f"负{abs(fv):.{dec}f}{unit}"
    return f"+{fv:.{dec}f}{unit}"


def _fmt_zh_date(d: Any) -> str:
    s = str(d or "")
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return f"{s[:4]}/{s[5:7]}/{s[8:10]}"
    return s.replace("-", "/")


def _sanitize_zh_text(s: str) -> str:
    return str(s).replace("—", "，").replace("–", "至").replace(" - ", " ").replace("-", "负")


def _render_markdown(payload: dict) -> str:
    lines = [
        f"# InstBeta V4 双层全检审计报告：{payload['config_id']}",
        "",
        f"**总裁决：`{payload['overall_verdict']}`** · 交易笔数 `{payload['n_trades']}` · 基准滑点 `{payload['base_bps']}bps` · 耗时 `{payload['elapsed_sec']}s` · 峰值 RSS `{payload['peak_rss_mb']} MB`",
        "",
    ]
    if payload["block_reasons"]:
        lines.append(f"> **[BLOCK]** 阻断原因：{'；'.join(_sanitize_zh_text(x) for x in payload['block_reasons'])}")
        lines.append("")
    if payload["warn_reasons"]:
        lines.append(f"> **[WARN]** 警示项：{'；'.join(_sanitize_zh_text(x) for x in payload['warn_reasons'])}")
        lines.append("")

    mods = payload["modules"]
    wf = mods["c_walk_forward"]
    plat = mods["d_parameter_plateau"]
    vlv = mods["e_bear_and_valve"]["cooling_valve_ablation"]
    f_mod = mods["f_d15_and_execution"]
    ev_ent = mods["b_calendar_regimes"]["by_entry_date"]["EARNINGS_VERIFY_4_8_10"]
    ev_hld = mods["b_calendar_regimes"]["by_holding_day_mtm"]["EARNINGS_VERIFY_4_8_10"]

    wf_desc = (
        f"盲测总收益 {_fmt_zh_signed(wf.get('wf_ret_pct'))} / 超额 {_fmt_zh_signed(wf.get('wf_excess_pct'))} / 稳定性 {wf.get('stability_score')}"
        if wf.get("wf_ret_pct") is not None else "未传回调(支持运行 run_walk_forward_audit)"
    )
    plat_desc = (
        f"通过 {plat.get('pass_count')}/{plat.get('n_points')} ({plat.get('pass_rate_pct')}%), 最小收益留存 {plat.get('min_ret_retention_pct')}%, 最大胜率回落 {plat.get('max_wr_drop_pp')}pp"
        if plat.get("n_points") else "未提供参数网格"
    )
    lines.extend([
        "## 六大强制审计模块裁决总览",
        "",
        "| 模块 | 裁决 | 核心指标摘要 |",
        "| :--- | :---: | :--- |",
        f"| (a) 跨年代六大主线与集中度 | `{mods['a_cross_era_industry']['status']}` | 活跃年代 `{mods['a_cross_era_industry']['active_eras_count']}/6`，TMT 占比 `{mods['a_cross_era_industry']['tmt_trade_share_pct']}%`，申万二级 HHI `{mods['a_cross_era_industry']['sw2_hhi']}` |",
        f"| (b) 财报验证期与真空期 | `{mods['b_calendar_regimes']['status']}` | 4/8/10月入场 `{ev_ent['n_trades']}` 笔(胜率 `{ev_ent['wr_pct']}%`)，持仓净超额 `{_fmt_zh_signed(ev_hld['excess_pct'])}` |",
        f"| (c) Walk Forward 滚动盲测 | `{wf.get('status', 'NOT_PROVIDED')}` | {wf_desc} |",
        f"| (d) 参数正负20%高原稳定性 | `{plat.get('status', 'WARN')}` | {plat_desc} |",
        f"| (e) 四大熊市与冷却阀消融（ablation） | `{mods['e_bear_and_valve']['status']}` | 冻结期开仓 `{vlv.get('trades_entered_during_v2_freeze', '无')}` 笔 |",
        f"| (f) D15 与执行完整性铁门 | `{f_mod['status']}` | K线最大差 `{f_mod['kline_integrity']['max_ret_diff_pct']:.5f}%`，`<2亿`违规 `{f_mod['liquidity_and_auction']['signal_amt20_lt_2yi_cnt']}`，80bps留存 `{f_mod['retention_80_vs_30_pct']}%`，24截断 `{f_mod['truncation_20241231']['status']}` |",
        "",
    ])

    lines.extend(["## (a) 跨年代六大行业主线覆盖明细", "", "| 年代主线 | 笔数 | 胜率 | 区间收益 | 沪深300 | 净超额 | TMT占比 | 前三大申万一级 |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"])
    for er in mods["a_cross_era_industry"]["eras"]:
        t3 = "，".join(f"{x['sw1']}({x['n']})" for x in er["top3_sw1"]) or "无"
        wr_s = f"{er['wr_pct']}%" if er["wr_pct"] is not None else "无"
        lines.append(f"| {er['era']} | {er['n_trades']} | {wr_s} | {_fmt_zh_signed(er['era_ret_pct'])} | {_fmt_zh_signed(er['csi300_pct'])} | {_fmt_zh_signed(er['excess_pct'])} | {er['tmt_share_pct']}% | {t3} |")
    lines.append("")

    hg = mods["a_cross_era_industry"].get("cross_era_health_gate", {})
    if hg.get("n_scored"):
        bk = hg["buckets"]
        lines.extend([
            "### Wave 9 跨年代 0 至 100 分健康门禁分布（`cross_era_health_gate_rubric`）",
            "",
            f"• 持仓信号均分 `{hg['median_score']}`（均值 `{hg['mean_score']}`），`PASS(>=65)` 占比 `{bk['PASS']['share_pct']}%`（`{bk['PASS']['n_trades']}` 笔，均收益 `{_fmt_zh_signed(bk['PASS']['mean_ret_pct'], dec=2)}`），`WATCH(45至64.9)` `{bk['WATCH_REDUCE_HALF']['n_trades']}` 笔（均收益 `{_fmt_zh_signed(bk['WATCH_REDUCE_HALF']['mean_ret_pct'], dec=2)}`），`FAIL(<45)` `{bk['FAIL_VETO']['n_trades']}` 笔（均收益 `{_fmt_zh_signed(bk['FAIL_VETO']['mean_ret_pct'], dec=2)}`）。",
            "",
        ])

    reg_names = {
        "EARNINGS_VERIFY_4_8_10": "财报验证期(4/8/10月)",
        "VACUUM_11_3": "业绩真空期(11至3月)",
        "TRANSITION_5_6_7_9": "过渡期(5/6/7/9月)",
    }
    lines.extend(["## (b) 财报验证期与业绩真空期及 Wave 9 四季分布（双口径）", "", "| 日历区间 | 入场笔数 | 入场胜率 | 入场均收益 | 持仓曝光度 | 持仓区间收益 | 同期沪深300 | 持仓净超额 | 区间最大回撤 |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for rk in ("EARNINGS_VERIFY_4_8_10", "VACUUM_11_3", "TRANSITION_5_6_7_9"):
        e = mods["b_calendar_regimes"]["by_entry_date"][rk]
        h = mods["b_calendar_regimes"]["by_holding_day_mtm"][rk]
        lines.append(
            f"| {reg_names[rk]} | {e['n_trades']} | {e['wr_pct']}% | {_fmt_zh_signed(e['mean_ret_pct'], dec=2)} | "
            f"{h['avg_exposure_pct']}% | {_fmt_zh_signed(h['cum_ret_pct'])} | {_fmt_zh_signed(h['csi300_cum_ret_pct'])} | "
            f"{_fmt_zh_signed(h['excess_pct'])} | {_fmt_zh_signed(h['regime_mdd_pct'])} |"
        )
    w9_names = {
        "S1_APR_GUILLOTINE": "Wave9_S1_4月决断季(0325至0430)",
        "S2_MIDSUMMER_EA": "Wave9_S2_中报验证季(0701至0831)",
        "S3_OCT_SWITCH": "Wave9_S3_三季报切换季(1010至1110)",
        "S4_VACUUM_SPRING": "Wave9_S4_真空春季(1115至0320)",
        "INTER_SEASON": "Wave9_常规过渡窗",
    }
    if mods["b_calendar_regimes"].get("wave9_four_seasons_entry"):
        lines.extend(["", "| Wave 9 四季窗口 | 入场笔数 | 入场胜率 | 入场均收益 | 持仓曝光度 | 持仓区间收益 | 同期沪深300 | 持仓净超额 | 区间最大回撤 |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for rk in WAVE9_SEASONS:
            e = mods["b_calendar_regimes"]["wave9_four_seasons_entry"][rk]
            h = mods["b_calendar_regimes"]["wave9_four_seasons_holding_mtm"][rk]
            wr_s = f"{e['wr_pct']}%" if e.get("wr_pct") is not None else "无"
            lines.append(
                f"| {w9_names[rk]} | {e['n_trades']} | {wr_s} | {_fmt_zh_signed(e.get('mean_ret_pct'), dec=2)} | "
                f"{h['avg_exposure_pct']}% | {_fmt_zh_signed(h['cum_ret_pct'])} | {_fmt_zh_signed(h['csi300_cum_ret_pct'])} | "
                f"{_fmt_zh_signed(h['excess_pct'])} | {_fmt_zh_signed(h['regime_mdd_pct'])} |"
            )
    ag = mods["b_calendar_regimes"].get("april_guillotine_audit", {})
    if ag:
        lines.extend([
            "",
            f"• **4月断头台纪律核验**：3月20日至4月30日区间入场 `{ag.get('entries_mar20_apr30_cnt', 0)}` 笔，其中触发纯故事陷阱条款（`psTTM>=12` / `扣非YoY<0` / `OCF/NI<0.3` / `负预喜`）共 `{ag.get('pure_story_trap_triggered_cnt', 0)}` 笔（均收益 `{_fmt_zh_signed(ag.get('trap_mean_ret_pct'), dec=2)}` 对比干净入场 `{_fmt_zh_signed(ag.get('clean_apr_mean_ret_pct'), dec=2)}`）。",
        ])
    lines.append("")

    if wf.get("yearly"):
        lines.extend([
            "## (c) Walk Forward 逐年滚动盲测结果",
            "",
            f"• 盲测总收益 `{_fmt_zh_signed(wf.get('wf_ret_pct'), dec=2)}` / 沪深300 `{_fmt_zh_signed(wf.get('wf_csi300_pct'), dec=2)}` / 净超额 `{_fmt_zh_signed(wf.get('wf_excess_pct'), dec=2)}` / 最大回撤 `{_fmt_zh_signed(wf.get('wf_mdd_pct'), dec=2)}` / Calmar（卡尔玛） `{wf.get('wf_calmar')}` / 正超额年份 `{wf.get('pos_excess_years')}` / 稳定性评分 `{wf.get('stability_score')}`",
            "",
            "| 盲测年份 | 训练截断日 | 锁定参数 center | 交易数 | 胜率 | 年收益 | 沪深300 | 净超额 | 最大回撤 |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for yrow in wf["yearly"]:
            mu_s = yrow.get("locked_params", {}).get("mu_star", "无")
            lines.append(
                f"| {yrow['year']} | {_fmt_zh_date(yrow['train_cutoff'])} | {mu_s} | {yrow['n_trades']} | {yrow.get('wr_pct')}% | "
                f"{_fmt_zh_signed(yrow['ret_pct'], dec=2)} | {_fmt_zh_signed(yrow['csi300_pct'], dec=2)} | "
                f"{_fmt_zh_signed(yrow['excess_pct'], dec=2)} | {_fmt_zh_signed(yrow['mdd_pct'], dec=2)} |"
            )
        lines.append("")

    if plat.get("n_points"):
        lines.extend([
            "## (d) 参数正负20%高原稳定性检验明细",
            "",
            f"• 邻域点数 `{plat['n_points']}`，通过率 `{plat['pass_rate_pct']}%`，邻域最小收益留存 `{plat['min_ret_retention_pct']}%`，邻域中位留存 `{plat['median_ret_retention_pct']}%`，最大胜率回落 `{plat['max_wr_drop_pp']}pp`，悬崖塌方检测 `{plat['cliff_drop_detected']}`。",
            "",
        ])

    lines.extend(["## (e) 大熊市四大区间专项体检与冷却阀消融（ablation）", "", "| 熊市区段 | 区间 | 笔数 | 胜率 | 策略收益 | 沪深300 | 净超额 | 最大回撤 | 曝光度 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for b in mods["e_bear_and_valve"]["bear_intervals"]:
        wr_s = f"{b.get('wr_pct')}%" if b.get("wr_pct") is not None else "无"
        w_parts = str(b["window"]).split("..")
        w_zh = f"{_fmt_zh_date(w_parts[0])}至{_fmt_zh_date(w_parts[1])}" if len(w_parts) == 2 else _fmt_zh_date(b["window"])
        lines.append(
            f"| {b['interval']} | {w_zh} | {b.get('n_trades',0)} | {wr_s} | {_fmt_zh_signed(b.get('ret_pct',0.0))} | "
            f"{_fmt_zh_signed(b.get('csi300_pct',0.0))} | {_fmt_zh_signed(b.get('excess_pct',0.0))} | "
            f"{_fmt_zh_signed(b.get('mdd_pct',0.0))} | {b.get('avg_exposure_pct',0.0)}% |"
        )
    lines.append("")
    if vlv.get("mode") == "COUNTERFACTUAL_V2_FREEZE_CHECK":
        lines.append(
            f"• **冷却阀反事实对照**：冻结期开仓 `{vlv.get('trades_entered_during_v2_freeze')}` 笔；实盘基线 10Y `{_fmt_zh_signed(vlv.get('actual_10y_ret_pct'))}`（MDD `{_fmt_zh_signed(vlv.get('actual_10y_mdd_pct'))}`，Calmar（卡尔玛） `{vlv.get('actual_10y_calmar')}`）对比强制 V2 拦截 `{_fmt_zh_signed(vlv.get('v2_gated_10y_ret_pct'))}`（MDD `{_fmt_zh_signed(vlv.get('v2_gated_10y_mdd_pct'))}`，Calmar（卡尔玛） `{vlv.get('v2_gated_10y_calmar')}`），牛市窗口变化 `{_fmt_zh_signed(vlv.get('bull_window_delta_v2_gated_pp'), unit='pp')}`。"
        )
        lines.append("")

    s30 = f_mod["stress_30_50_80"]["bps_30"]
    s80 = f_mod["stress_30_50_80"]["bps_80"]
    lines.extend([
        "## (f) D15 全时段与逐年绩效（含沪深300净超额）",
        "",
        "| 窗口或年份 | 笔数 | 30bps收益 | 沪深300 | 净超额 | 胜率 | 盈亏比 | 最大回撤 | Calmar（卡尔玛） | ex_top2 | 80bps收益 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    order_keys = ["IS_16_23", "OOS_24_26", "IS_16_24", "OOS_25_26", "Recent_3Y", "Full_10Y"] + [f"yr{y}" for y in range(2016, 2027)]
    wk_zh = {"OOS_24_26": "OOS（样本外）_24_26", "OOS_25_26": "OOS（样本外）_25_26"}
    for wk in order_keys:
        v = s30.get(wk, {})
        v8 = s80.get(wk, {})
        if not v:
            continue
        wr_s = f"{v.get('wr_pct')}%" if v.get("wr_pct") is not None else "无"
        pl_s = f"{v.get('pl_ratio')}" if v.get("pl_ratio") is not None else "无"
        cal_v = float(v.get("calmar", 0.0) or 0.0)
        cal_s = f"负{abs(cal_v):.2f}" if cal_v < 0 else f"{cal_v:.2f}"
        lines.append(
            f"| {wk_zh.get(wk, wk)} | {v.get('n_trades',0)} | {_fmt_zh_signed(v.get('ret_pct',0.0))} | "
            f"{_fmt_zh_signed(v.get('csi300_pct',0.0))} | {_fmt_zh_signed(v.get('excess_pct',0.0))} | {wr_s} | {pl_s} | "
            f"{_fmt_zh_signed(v.get('mdd_pct',0.0))} | {cal_s} | {_fmt_zh_signed(v.get('ex_top2_pct',0.0))} | "
            f"{_fmt_zh_signed(v8.get('ret_pct',0.0))} |"
        )
    lines.append("")

    if "kill_switch_overlay" in payload:
        kso = payload["kill_switch_overlay"]
        lines.extend([
            "## 附：PIT（点时点）排雷器交叉检验（`pit_kill_switch_v4`）",
            "",
            f"• `fundamental_only` 模式命中 `HARD_KILL`：`{kso['fundamental_only']['hard_kill_cnt']}` 笔（`{kso['fundamental_only']['hard_kill_pct']}%`），命中交易均收益 `{_fmt_zh_signed(kso['fundamental_only']['killed_mean_ret_pct'], dec=2)}` 对比干净交易 `{_fmt_zh_signed(kso['fundamental_only']['clean_mean_ret_pct'], dec=2)}`。",
            f"• `full_pit`（含公告）命中 `HARD_KILL`：`{kso['full_pit']['hard_kill_cnt']}` 笔（`{kso['full_pit']['hard_kill_pct']}%`），命中交易均收益 `{_fmt_zh_signed(kso['full_pit']['killed_mean_ret_pct'], dec=2)}` 对比干净交易 `{_fmt_zh_signed(kso['full_pit']['clean_mean_ret_pct'], dec=2)}`。",
            "",
        ])
    return "\n".join(lines)


def run_double_audit(
    trades_df: pd.DataFrame | str | Path,
    config_id: str = "",
    daily_nav_df: pd.DataFrame | str | Path | None = None,
    param_grid_df: pd.DataFrame | str | Path | dict | None = None,
    valve_ablation_navs: dict | str | Path | None = None,
    wf_spec: dict | None = None,
    trunc_proof_json: dict | str | Path | None = None,
    base_bps: int = 30,
    strategy_scope: str = "auto",
    run_kill_switch_check: bool = True,
    out_json: str | Path | None = None,
    out_md: str | Path | None = None,
) -> dict:
    """Execute complete 6-module double-layer audit on a strategy or merged multi-strategy trade ledger."""
    t0 = time.time()
    if isinstance(trades_df, (str, Path)):
        df_all = pd.read_csv(trades_df)
        src_name = Path(trades_df).stem
    else:
        df_all = trades_df.copy()
        src_name = "in_memory_trades"

    if "config_id" not in df_all.columns:
        df_all["config_id"] = config_id or src_name
    if config_id:
        df_all = df_all[df_all["config_id"] == config_id].copy()
    assert not df_all.empty, f"No trades found for config_id={config_id}"

    eff_cid = config_id or str(df_all["config_id"].iloc[0])
    df_all["ticker"] = df_all["ticker"].map(_norm_ticker)
    if "signal_date" not in df_all.columns:
        df_all["signal_date"] = df_all["entry_date"]

    max_exit = str(df_all["exit_date"].max())
    cal_dates, c300_o, c300_c, mv2_df = load_benchmark_and_calendar(max_exit)
    tickers_set = set(df_all["ticker"].astype(str).unique())
    by_ticker, isst_map, kline_hyg = load_raw_kline_for_tickers(tickers_set, str(cal_dates[-1]))

    df_all = _attach_causal_sw(df_all)

    con_au = sqlite3.connect(f"file:{DATA_DIR / 'auction/auction.db'}?mode=ro", uri=True)
    au_dates = {r[0] for r in con_au.execute("SELECT DISTINCT date FROM snapf").fetchall()}

    ext_nav = pd.read_csv(daily_nav_df) if isinstance(daily_nav_df, (str, Path)) else daily_nav_df

    # Run (f) first so `_ret_base` & `_gross_ret` are reconciled cleanly from raw K-line
    mod_f, df_recon = audit_d15_and_execution_integrity(
        df_all, by_ticker, isst_map, kline_hyg, cal_dates, c300_o, c300_c,
        con_au, au_dates, trunc_proof_json=trunc_proof_json, daily_nav_df=ext_nav, base_bps=base_bps,
    )
    con_au.close()

    base_bc, base_sc = _cost_pair(base_bps)
    daily_mtm_df = build_daily_mtm_series(cal_dates, c300_o, c300_c, df_recon, by_ticker, base_bc, base_sc)

    eng_ks = ks4.KillSwitchEngine()
    health_inputs = eng_ks.get_health_inputs(df_recon["signal_date"], df_recon["ticker"])
    health_summary, _ = score_cross_era_health_gate(df_recon, health_inputs, by_ticker)
    del health_inputs

    mod_a = audit_cross_era_industry_coverage(
        df_recon, cal_dates, c300_o, c300_c, by_ticker, base_bc, base_sc,
        strategy_scope=strategy_scope, health_summary=health_summary,
    )
    mod_b = audit_earnings_calendar_regimes(df_recon, daily_mtm_df, health_summary=health_summary)

    if wf_spec and "fit_fn" in wf_spec and "eval_fn" in wf_spec:
        mod_c = run_walk_forward_audit(
            wf_spec["years"], wf_spec["fit_fn"], wf_spec["eval_fn"],
            fixed_is_nav_df=daily_mtm_df, context=wf_spec.get("context"),
        )
    elif wf_spec and wf_spec.get("run_demo"):
        mod_c = run_builtin_wf_demo()
    else:
        mod_c = {"status": "NOT_PROVIDED", "note": "Pass wf_spec={'years':..., 'fit_fn':..., 'eval_fn':...} to run Walk-Forward."}

    base_10y = mod_f["stress_30_50_80"][f"bps_{base_bps}"]["Full_10Y"]
    mod_d = audit_parameter_plateau(param_grid_df, base_10y, config_id=eff_cid)
    mod_e = audit_bear_markets_and_valve(
        df_recon, cal_dates, c300_o, c300_c, mv2_df, by_ticker, base_bc, base_sc,
        valve_ablation_navs=valve_ablation_navs,
    )

    ks_overlay = {}
    if run_kill_switch_check:
        for km in ("fundamental_only", "full_pit"):
            kf = eng_ks.evaluate_pairs(df_recon["signal_date"], df_recon["ticker"], mode=km)
            hk = kf["hard_kill"].to_numpy(bool)
            sw = kf["soft_warn"].to_numpy(bool)
            ra = df_recon["_ret_base"].to_numpy(np.float64)
            rule_counts: dict[str, int] = {}
            for rs in kf["hard_rules"]:
                for r in str(rs).split(","):
                    if r:
                        rule_counts[r] = rule_counts.get(r, 0) + 1
            ks_overlay[km] = {
                "hard_kill_cnt": int(hk.sum()),
                "hard_kill_pct": round(float(hk.mean() * 100.0), 1),
                "soft_warn_cnt": int(sw.sum()),
                "killed_mean_ret_pct": round(float(np.mean(ra[hk]) * 100.0), 2) if hk.any() else None,
                "clean_mean_ret_pct": round(float(np.mean(ra[~hk]) * 100.0), 2) if (~hk).any() else None,
                "hard_rule_hits": dict(sorted(rule_counts.items(), key=lambda x: -x[1])),
            }
    del eng_ks
    gc.collect()

    all_blocks = []
    all_warns = []
    for m_name, m_obj in [
        ("a_cross_era", mod_a), ("b_calendar", mod_b), ("c_walk_forward", mod_c),
        ("d_plateau", mod_d), ("e_bear_valve", mod_e), ("f_d15_exec", mod_f),
    ]:
        for b in m_obj.get("blocks", []):
            all_blocks.append(f"[{m_name}] {b}")
        for w in m_obj.get("warnings", []):
            all_warns.append(f"[{m_name}] {w}")
        if m_obj.get("status") == "BLOCK" and not m_obj.get("blocks"):
            all_blocks.append(f"[{m_name}] BLOCK")
        elif m_obj.get("status") == "WARN" and not m_obj.get("warnings"):
            all_warns.append(f"[{m_name}] {m_obj.get('reason', 'WARN')}")

    overall = "BLOCK" if all_blocks else ("WARN" if all_warns else "PASS")
    payload = {
        "config_id": eff_cid,
        "overall_verdict": overall,
        "n_trades": int(len(df_recon)),
        "base_bps": base_bps,
        "block_reasons": all_blocks,
        "warn_reasons": all_warns,
        "modules": {
            "a_cross_era_industry": mod_a,
            "b_calendar_regimes": mod_b,
            "c_walk_forward": mod_c,
            "d_parameter_plateau": mod_d,
            "e_bear_and_valve": mod_e,
            "f_d15_and_execution": mod_f,
        },
        "kill_switch_overlay": ks_overlay,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
    }

    if out_json:
        Path(out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_md:
        Path(out_md).write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="InstBeta V4 Universal Double-Layer Audit Engine")
    ap.add_argument("--trades-csv", required=False, default="", help="Trade ledger CSV")
    ap.add_argument("--config-id", default="", help="Optional config_id filter")
    ap.add_argument("--param-grid", default="", help="Optional plateau grid CSV or JSON")
    ap.add_argument("--trunc-json", default="", help="Optional 2024-12-31 truncation proof JSON")
    ap.add_argument("--out-json", default="", help="Output JSON path")
    ap.add_argument("--out-md", default="", help="Output Markdown report path")
    ap.add_argument("--base-bps", type=int, default=30, help="Base round-trip slippage bps")
    ap.add_argument("--scope", default="auto", help="Strategy scope override")
    ap.add_argument("--run-wf-demo", action="store_true", help="Run built-in Walk-Forward demo")
    args = ap.parse_args()

    if args.run_wf_demo and not args.trades_csv:
        res = run_builtin_wf_demo()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    assert args.trades_csv, "--trades-csv is required unless --run-wf-demo only"
    res = run_double_audit(
        trades_df=args.trades_csv,
        config_id=args.config_id,
        param_grid_df=(args.param_grid or None),
        trunc_proof_json=(args.trunc_json or None),
        wf_spec={"run_demo": True} if args.run_wf_demo else None,
        base_bps=args.base_bps,
        strategy_scope=args.scope,
        out_json=(args.out_json or None),
        out_md=(args.out_md or None),
    )
    print(f"[DOUBLE AUDIT] {res['config_id']} => {res['overall_verdict']} | n={res['n_trades']} | {res['elapsed_sec']}s | RSS={res['peak_rss_mb']} MB")
    if res["block_reasons"]:
        print("  BLOCKS:", res["block_reasons"])
    if res["warn_reasons"]:
        print("  WARNS:", res["warn_reasons"])


if __name__ == "__main__":
    main()
