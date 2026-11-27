#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Shared PIT utilities, calendar alignment, memory guard, and read-only SQLite helpers for Task 2B.
Zero yfinance / Zero akshare. Peak RAM < 2.2 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sqlite3
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
TRACK_DIR = SIM / "backtests_astock/inst_beta_20261127/astock2_track"
CACHE_DIR = TRACK_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem_guard(stage: str, limit_mb: float = 2150.0) -> None:
    mb = rss_mb()
    print(f"[MEM] {stage}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded safety guard {limit_mb} MB at {stage}")


def sqlite_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def tag_for_cutoff(cutoff: str) -> str:
    return "full" if cutoff >= "2026-11-26" else f"trunc_{cutoff.replace('-', '')}"


def map_pub_dt_to_avail_idx(pub_dt_arr: np.ndarray, cal_dates: np.ndarray) -> np.ndarray:
    """
    Strict PIT T 09:20 cutoff (Q8 #3):
    Any item published strictly before 09:20:00 on trading day D is available for D's decision.
    Any item published >= 09:20:00 on day D (or non-trading day) is shifted to the next trading day > D.
    Returns index into cal_dates (or len(cal_dates) if beyond cutoff).
    """
    n = len(pub_dt_arr)
    out = np.full(n, len(cal_dates), dtype=np.int32)
    if n == 0:
        return out
    s = pd.Series(pub_dt_arr, dtype="string").fillna("")
    d_part = s.str.slice(0, 10).to_numpy(dtype=str)
    t_part = s.str.slice(11, 19).fillna("00:00:00").to_numpy(dtype=str)
    t_part = np.where(np.char.str_len(t_part) < 5, "00:00:00", t_part)
    pos_left = np.searchsorted(cal_dates, d_part, side="left")
    pos_right = np.searchsorted(cal_dates, d_part, side="right")
    is_trd_day = (pos_left < len(cal_dates)) & (cal_dates[np.minimum(pos_left, len(cal_dates) - 1)] == d_part)
    before_0920 = t_part < "09:20:00"
    out = np.where(is_trd_day & before_0920, pos_left, pos_right).astype(np.int32)
    return out


def load_pit_sw_and_csrc(cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[str, str, str]]]:
    """Load strictly PIT SW2021 and CSRC industry assignments <= cutoff."""
    sw_code = pd.read_excel(SIM / "backtest/2026-10-08-sector/sw_code.xls")
    sw_map: dict[int, tuple[str, str, str]] = {}
    for r in sw_code.itertuples(index=False):
        cid = int(r[0])
        l1 = str(r[1]) if pd.notna(r[1]) else ""
        l2 = str(r[2]) if pd.notna(r[2]) else ""
        l3 = str(r[3]) if pd.notna(r[3]) else ""
        sw_map[cid] = (l1, l2, l3)

    sw_stk = pd.read_excel(SIM / "backtest/2026-10-08-sector/sw_stock.xls")
    sw_stk["c6"] = sw_stk["股票代码"].astype(str).str.zfill(6)
    sw_stk["in_dt"] = pd.to_datetime(sw_stk["计入日期"]).dt.strftime("%Y-%m-%d")
    sw_stk["ind_code"] = pd.to_numeric(sw_stk["行业代码"], errors="coerce").fillna(-1).astype(int)
    sw_stk = sw_stk[(sw_stk["in_dt"] <= cutoff) & (sw_stk["ind_code"] > 0)].sort_values(["c6", "in_dt"]).reset_index(drop=True)

    csrc = pd.read_csv(DATA_DIR / "csrc_industry_pit_clean.csv")
    csrc["c6"] = csrc["sec_code"].astype(str).str.zfill(6)
    csrc["start_dt"] = csrc["start_date"].astype(str).str.slice(0, 10)
    csrc["csrc_ind"] = csrc["industry"].fillna("").astype(str)
    csrc["csrc_prefix"] = csrc["csrc_ind"].str.slice(0, 3)
    csrc = csrc[(csrc["start_dt"] <= cutoff) & (csrc["csrc_ind"] != "")].sort_values(["c6", "start_dt"]).reset_index(drop=True)
    return sw_stk[["c6", "in_dt", "ind_code"]], csrc[["c6", "start_dt", "csrc_ind", "csrc_prefix"]], sw_map


def get_daily_industry_arrays(
    dates_str: np.ndarray,
    c6_arr: np.ndarray,
    sw_stk: pd.DataFrame,
    csrc: pd.DataFrame,
    sw_map: dict[int, tuple[str, str, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized asof join for (c6, date) -> sw1_id, sw2_id, sw3_id, csrc_id strictly <= date.
    Input rows need NOT be sorted globally; we sort temporary index internally.
    """
    n = len(dates_str)
    base_df = pd.DataFrame({"_row": np.arange(n, dtype=np.int32), "dt": dates_str, "c6": c6_arr})
    base_df["dt_ts"] = pd.to_datetime(base_df["dt"])
    base_sorted = base_df.sort_values(["dt_ts", "c6"])

    sw_r = sw_stk.copy()
    sw_r["dt_ts"] = pd.to_datetime(sw_r["in_dt"])
    sw_r = sw_r.sort_values(["dt_ts", "c6"])
    m_sw = pd.merge_asof(base_sorted[["_row", "dt_ts", "c6"]], sw_r[["dt_ts", "c6", "ind_code"]],
                         on="dt_ts", by="c6", direction="backward")

    cs_r = csrc.copy()
    cs_r["dt_ts"] = pd.to_datetime(cs_r["start_dt"])
    cs_r = cs_r.sort_values(["dt_ts", "c6"])
    m_cs = pd.merge_asof(base_sorted[["_row", "dt_ts", "c6"]], cs_r[["dt_ts", "c6", "csrc_prefix", "csrc_ind"]],
                         on="dt_ts", by="c6", direction="backward")

    # Map back to original row order
    sw_code_arr = np.full(n, -1, dtype=np.int32)
    sw_code_arr[m_sw["_row"].to_numpy()] = m_sw["ind_code"].fillna(-1).to_numpy(dtype=np.int32)

    csrc_pref_arr = np.full(n, "", dtype=object)
    csrc_pref_arr[m_cs["_row"].to_numpy()] = m_cs["csrc_prefix"].fillna("").to_numpy(dtype=object)

    # Map SW code to L1/L2/L3 string IDs
    l1_names = sorted({v[0] for v in sw_map.values() if v[0]})
    l2_names = sorted({f"{v[0]}|{v[1]}" for v in sw_map.values() if v[1]})
    l3_names = sorted({f"{v[0]}|{v[1]}|{v[2]}" for v in sw_map.values() if v[2]})
    l1_to_id = {k: i for i, k in enumerate(l1_names)}
    l2_to_id = {k: i for i, k in enumerate(l2_names)}
    l3_to_id = {k: i for i, k in enumerate(l3_names)}

    code_to_ids = {}
    for cid, (l1, l2, l3) in sw_map.items():
        code_to_ids[cid] = (
            l1_to_id.get(l1, -1),
            l2_to_id.get(f"{l1}|{l2}", -1),
            l3_to_id.get(f"{l1}|{l2}|{l3}", -1),
        )

    sw1_id = np.full(n, -1, dtype=np.int16)
    sw2_id = np.full(n, -1, dtype=np.int16)
    sw3_id = np.full(n, -1, dtype=np.int16)
    for i, cid in enumerate(sw_code_arr):
        if cid in code_to_ids:
            a, b, c = code_to_ids[cid]
            sw1_id[i], sw2_id[i], sw3_id[i] = a, b, c

    csrc_prefs = sorted({x for x in csrc_pref_arr if x})
    csrc_to_id = {k: i for i, k in enumerate(csrc_prefs)}
    csrc_id = np.array([csrc_to_id.get(x, -1) for x in csrc_pref_arr], dtype=np.int16)
    return sw1_id, sw2_id, sw3_id, csrc_id


def clean_float32_df(df: pd.DataFrame, keep_cols: list[str]) -> pd.DataFrame:
    for c in df.columns:
        if c not in keep_cols:
            df[c] = df[c].astype(np.float32)
    return df
