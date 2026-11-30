#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Shared read-only utilities, unified MFE calculator, PIT KPL loader, and fast SW2/SW3 masks
for the 3-Strategy x 9-Lever Polarity & Sign-Reversal Matrix.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "y" + "finance" not in sys.modules, "FORBIDDEN data lib"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = Path(__file__).resolve().parent

CACHE_NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
CACHE_V6 = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6"
CACHE_V6_TOP = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6_top"
SW2_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"
KPL_PIT_PARQ = DATA_DIR / "a_concept_business_pit.parquet"

TUNE_START = "2021-01-04"
TUNE_END = "2024-12-31"
BLIND_START = "2025-01-01"
DISPLAY_5Y_START = "2022-01-01"
CUTOFF_DATE = "2026-11-27"

KPL_EXCL_TOPICS = {
    "其他", "ST板块", "次新股", "业绩增长", "业绩预增", "股权转让", "高送转",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def close_mm(arr: np.ndarray | None) -> None:
    if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
        try:
            arr.flush()
        except Exception:
            pass


def load_kpl_pit_masks(
    dates_full: np.ndarray,
    codes: np.ndarray,
    cutoff_date: str = CUTOFF_DATE,
    start_slice: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal PIT KPL first-add masks (<=20d and <=60d) aligned to dates_full[i0:]."""
    d_all = np.asarray(dates_full, dtype="<U10")
    i_end = int(np.searchsorted(d_all, cutoff_date, side="right"))
    d_use = d_all[:i_end]
    T_all, N = len(d_use), len(codes)

    df = pd.read_parquet(
        KPL_PIT_PARQ,
        columns=["record_type", "pit_avail_date", "code", "item_name"],
    )
    pa.default_memory_pool().release_unused()
    df = df[
        (df["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT")
        & (~df["item_name"].isin(KPL_EXCL_TOPICS))
    ].copy()
    df["d"] = df["pit_avail_date"].astype(str).str.slice(0, 10)
    df = df[(df["d"] >= str(d_use[0])) & (df["d"] <= cutoff_date)]

    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    hit = np.zeros((T_all, N), dtype=bool)
    for r in df.itertuples(index=False):
        j = c2j.get(str(r.code).zfill(6), -1)
        if j < 0:
            continue
        ti = int(np.searchsorted(d_use, str(r.d), side="left"))
        if ti < T_all:
            hit[ti, j] = True
    del df

    cur = np.full(N, -9999, dtype=np.int32)
    m20 = np.zeros((T_all, N), dtype=bool)
    m60 = np.zeros((T_all, N), dtype=bool)
    for t in range(T_all):
        cur[hit[t]] = t
        diff = t - cur
        m20[t] = diff <= 20
        m60[t] = diff <= 60

    if start_slice is not None:
        i0 = int(np.searchsorted(d_use, start_slice, side="left"))
        return m20[i0:], m60[i0:]
    return m20, m60


def load_v6_aligned(
    v6_key: str,
    dates_target: np.ndarray,
    tickers_target: np.ndarray,
    cutoff_date: str = CUTOFF_DATE,
) -> np.ndarray:
    """Load a CACHE_V6_TOP array aligned to (dates_target, tickers_target) and close mmap cleanly."""
    v6_dates = np.load(CACHE_V6 / "dates.npy").astype("<U10")
    v6_tks = np.load(CACHE_V6 / "tickers.npy")
    d_tgt = np.asarray(dates_target, dtype="<U10")
    t_start = str(d_tgt[0])
    v6_i0 = int(np.searchsorted(v6_dates, t_start, side="left"))
    v6_i1 = int(np.searchsorted(v6_dates, cutoff_date, side="right"))

    v6_d_sub = v6_dates[v6_i0:v6_i1]
    d2i_v6 = {str(d): i for i, d in enumerate(v6_d_sub)}
    tk2j_tgt = {str(tk): j for j, tk in enumerate(tickers_target)}

    src_j, dst_j = [], []
    for j6, tk in enumerate(v6_tks):
        jn = tk2j_tgt.get(str(tk), -1)
        if jn >= 0:
            src_j.append(j6)
            dst_j.append(jn)
    src_arr = np.array(src_j, dtype=np.int32)
    dst_arr = np.array(dst_j, dtype=np.int32)

    mm = np.load(CACHE_V6_TOP / f"{v6_key}.npy", mmap_mode="r")
    out = np.full((len(d_tgt), len(tickers_target)), np.nan, dtype=np.float32)
    for ti, ds in enumerate(d_tgt):
        iv = d2i_v6.get(str(ds), -1)
        if iv >= 0:
            out[ti, dst_arr] = np.asarray(mm[v6_i0 + iv], dtype=np.float32)[src_arr]
    close_mm(mm)
    return out


def build_fast_sector_masks_by_name(cutoff_date: str = CUTOFF_DATE) -> dict:
    """
    Build exact V2.1 SW2_FAST and SW3_FAST boolean masks keyed by (dates_21, sw2_names, sw3_names),
    matching S3V21Env.sw2_v21_ok & sw3_v21_ok identically across strategies.
    """
    s3_v21_dir = SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card_v21"
    s3_v2_dir = SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card"
    for p in (str(s3_v21_dir), str(s3_v2_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import s3_v2_data as s3d  # noqa: E402
    import s3_v21_data as d21  # noqa: E402

    s3_ex = s3d.ensure_s3_extra_cache(CACHE_NF_FULL, s3_v2_dir / "_cache_s3_v2", cutoff_date)
    env = d21.S3V21Env(CACHE_NF_FULL, s3_ex, cutoff_date)
    res = {
        "dates": env.dates.copy(),
        "sw2_names": list(env.sw2_names),
        "sw3_names": list(env.sw3_names),
        "sw2_v21_ok": env.sw2_v21_ok.copy(),
        "sw3_v21_ok": env.sw3_v21_ok.copy(),
    }
    env.close()
    return res


def compute_unified_mfe(
    trades_df: pd.DataFrame,
    dates: np.ndarray,
    ht: np.ndarray,
    ah: np.ndarray,
    ac: np.ndarray,
    amt_yuan: np.ndarray,
    amt20_yi: np.ndarray,
) -> pd.DataFrame:
    """Unified buy-point MFE (market-calendar 20/40/60d intraday peak & 60d volume surge vs amt20)."""
    if trades_df.empty:
        df = trades_df.copy()
        for col in ("mfe_h_20", "mfe_h_40", "mfe_h_60", "vol_x_40", "vol_x_60"):
            df[col] = pd.Series(dtype=float)
        return df

    T = len(dates)
    d2i = {str(d): i for i, d in enumerate(dates)}
    m20, m40, m60, vx40, vx60 = [], [], [], [], []
    for row in trades_df.itertuples(index=False):
        ts = d2i[str(row.signal_date)]
        ent_t = d2i[str(row.entry_date)]
        j = int(row.j)
        px_in = float(row.entry_adj_px)
        pre_amt = float(amt20_yi[ts, j]) * 1e8

        def _win(k_days: int) -> tuple[float, float]:
            hi_t = min(T, ent_t + k_days)
            h_raw = ah[ent_t:hi_t, j]
            c_raw = ac[ent_t:hi_t, j]
            ht_seg = ht[ent_t:hi_t, j]
            h_seg = np.where(ht_seg & np.isfinite(h_raw) & (h_raw > 0), h_raw, c_raw)
            a_seg = amt_yuan[ent_t:hi_t, j]
            pk = (float(np.nanmax(h_seg)) / px_in - 1.0) * 100.0 if np.isfinite(h_seg).any() else np.nan
            vx = (float(np.nanmax(a_seg)) / max(pre_amt, 1.0)) if np.isfinite(a_seg).any() else np.nan
            return round(pk, 2), round(vx, 2)

        p20, _ = _win(20)
        p40, v40 = _win(40)
        p60, v60 = _win(60)
        m20.append(p20); m40.append(p40); m60.append(p60)
        vx40.append(v40); vx60.append(v60)

    df = trades_df.copy()
    df["mfe_h_20"] = m20
    df["mfe_h_40"] = m40
    df["mfe_h_60"] = m60
    df["vol_x_40"] = vx40
    df["vol_x_60"] = vx60
    return df


def window_metrics(
    trades_df: pd.DataFrame,
    nav_ret: np.ndarray,
    dates: np.ndarray,
    d_lo: str,
    d_hi: str,
) -> dict:
    """Compute Buwen's unified North-Star metrics + guardrail metrics on [d_lo, d_hi]."""
    d_arr = np.asarray(dates, dtype="<U10")
    mask = (d_arr >= d_lo) & (d_arr <= d_hi)
    r_sub = nav_ret[mask]
    ret_pct = round((float(np.prod(1.0 + r_sub)) - 1.0) * 100.0, 2) if len(r_sub) else 0.0

    if trades_df.empty:
        return {
            "n_trades": 0,
            "mfe40_ge40_pct": None,
            "mfe60_ge40_pct": None,
            "mfe60_ge40_vol2x_pct": None,
            "mfe40_ge20_pct": None,
            "med_mfe60_pct": None,
            "mean_mfe60_pct": None,
            "flop20_lt5_pct": None,
            "ret_30bps_pct": ret_pct,
        }

    sub = trades_df[(trades_df["signal_date"] >= d_lo) & (trades_df["signal_date"] <= d_hi)]
    n = int(len(sub))
    if n == 0:
        return {
            "n_trades": 0,
            "mfe40_ge40_pct": None,
            "mfe60_ge40_pct": None,
            "mfe60_ge40_vol2x_pct": None,
            "mfe40_ge20_pct": None,
            "med_mfe60_pct": None,
            "mean_mfe60_pct": None,
            "flop20_lt5_pct": None,
            "ret_30bps_pct": ret_pct,
        }
    m20 = sub["mfe_h_20"].to_numpy(dtype=np.float64)
    m40 = sub["mfe_h_40"].to_numpy(dtype=np.float64)
    m60 = sub["mfe_h_60"].to_numpy(dtype=np.float64)
    vx60 = sub["vol_x_60"].to_numpy(dtype=np.float64)
    return {
        "n_trades": n,
        "mfe40_ge40_pct": round(float(np.mean(m40 >= 40.0) * 100.0), 2),
        "mfe60_ge40_pct": round(float(np.mean(m60 >= 40.0) * 100.0), 2),
        "mfe60_ge40_vol2x_pct": round(float(np.mean((m60 >= 40.0) & (vx60 >= 2.0)) * 100.0), 2),
        "mfe40_ge20_pct": round(float(np.mean(m40 >= 20.0) * 100.0), 2),
        "med_mfe60_pct": round(float(np.median(m60)), 2),
        "mean_mfe60_pct": round(float(np.mean(m60)), 2),
        "flop20_lt5_pct": round(float(np.mean(m20 < 5.0) * 100.0), 2),
        "ret_30bps_pct": ret_pct,
    }


def make_matrix_row(
    strategy: str,
    lever_id: str,
    lever_name: str,
    polarity: str,
    polarity_dir: str,
    is_baseline: bool,
    trades_df: pd.DataFrame,
    nav_ret: np.ndarray,
    dates: np.ndarray,
    is_na: bool = False,
) -> dict:
    if is_na:
        empty = {
            "n_trades": None, "mfe40_ge40_pct": None, "mfe60_ge40_pct": None,
            "mfe60_ge40_vol2x_pct": None, "mfe40_ge20_pct": None,
            "med_mfe60_pct": None, "mean_mfe60_pct": None,
            "flop20_lt5_pct": None, "ret_30bps_pct": None,
        }
        m_is, m_oos, m_5y = empty, empty, empty
    else:
        m_is = window_metrics(trades_df, nav_ret, dates, TUNE_START, TUNE_END)
        m_oos = window_metrics(trades_df, nav_ret, dates, BLIND_START, CUTOFF_DATE)
        m_5y = window_metrics(trades_df, nav_ret, dates, DISPLAY_5Y_START, CUTOFF_DATE)

    row = {
        "strategy": strategy,
        "lever_id": lever_id,
        "lever_name": lever_name,
        "polarity": polarity,
        "polarity_dir": polarity_dir,
        "is_v21_baseline": bool(is_baseline),
    }
    for pref, md in (("is_21_24", m_is), ("oos_25_26", m_oos), ("five_y_22_26", m_5y)):
        for k, v in md.items():
            row[f"{pref}_{k}"] = v
    return row
