#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w10_common.py — Shared constants, low-RSS loaders, D15 & Daily-EW metrics for Wave 10 (A1_Plus)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import itertools
import math
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import spearmanr

try:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"
W8_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"
W8_CACHE = W8_DIR / "_cache"
W10_DIR = Path(__file__).resolve().parent
CACHE_DIR = W10_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
MAINLINE_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
FUND_HOLD_PQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
TOP50_PM_PQ = DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
RES_CACHE = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
ANCHORS_12 = [f"2025-{m:02d}-01" for m in range(1, 13)]

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})
FORBIDDEN_OLD_SHELLS = frozenset({
    "sc_orig", "score_s1_v3", "score_s3_c", "orig_sc",
    "sc_C_sector_leader", "sc_w6b_base", "v33_score", "pool_s1", "pool_s2",
})


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)
    return float(res) if np.ndim(x) == 0 else res


def calc_fee_rates(rt_bps: float = 30.0) -> tuple[float, float]:
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def load_px_hub(cutoff: str = "2026-12-02") -> dict[str, Any]:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    mt = np.load(W8_CACHE / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    dates_all = mt["dates"].astype("<U10")
    T_cut = int(np.sum(dates_all <= cutoff))
    dates = dates_all[:T_cut]
    ao = np.load(W8_CACHE / f"w8_px_ao_{tag}.npz", allow_pickle=False)["ao"][:T_cut]
    ah = np.load(W8_CACHE / f"w8_px_ah_{tag}.npz", allow_pickle=False)["ah"][:T_cut]
    al = np.load(W8_CACHE / f"w8_px_al_{tag}.npz", allow_pickle=False)["al"][:T_cut]
    ac_ff = np.load(W8_CACHE / f"w8_px_ac_{tag}.npz", allow_pickle=False)["ac_ff"][:T_cut]
    pac = np.load(W8_CACHE / f"w8_px_pac_{tag}.npz", allow_pickle=False)["pac"][:T_cut]
    amt_f = np.load(W8_CACHE / f"w8_px_amt_{tag}.npz", allow_pickle=False)
    codes = mt["codes"].astype("<U6")
    tickers = mt["tickers"].astype("<U9")
    hub = {
        "dates": dates, "T": len(dates), "N": len(codes),
        "d2i": {str(d): i for i, d in enumerate(dates)},
        "c2m": {str(c): i for i, c in enumerate(codes)},
        "t2m": {str(t): i for i, t in enumerate(tickers)},
        "tickers": tickers, "codes": codes, "board_id": mt["board_id"],
        "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac,
        "amt_yi": amt_f["amt_yi"][:T_cut], "c300_c": amt_f["c300_c"][:T_cut],
        "ht": mt["ht"][:T_cut], "is_st": mt["is_st"][:T_cut], "is_zt": mt["is_zt"][:T_cut],
        "is_yizi": mt["is_yizi"][:T_cut], "is_dt": mt["is_dt"][:T_cut],
        "is_locked_dt": mt["is_locked_dt"][:T_cut],
        "buyable_open": mt["buyable_open"][:T_cut], "sellable_open": mt["sellable_open"][:T_cut],
    }
    amt_f.close(); mt.close()
    return hub


def load_parquet_sharded(base_path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if base_path.exists():
        return pd.read_parquet(base_path, columns=columns)
    parts = sorted(base_path.parent.glob(f"{base_path.stem}_part*.parquet"))
    if not parts:
        raise FileNotFoundError(f"Missing {base_path} and shards")
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)


def save_cols_parquet_sharded(
    cols: dict[str, Any], base_path: Path, n_rows: int, chunk_rows: int = 80_000,
) -> list[Path]:
    base_path.unlink(missing_ok=True)
    for old_p in base_path.parent.glob(f"{base_path.stem}_part*.parquet"):
        old_p.unlink(missing_ok=True)
    keys = list(cols.keys())
    out_paths: list[Path] = []
    n_chunks = max(1, math.ceil(n_rows / chunk_rows))
    for i in range(n_chunks):
        lo, hi = i * chunk_rows, min(n_rows, (i + 1) * chunk_rows)
        if lo >= hi:
            continue
        sub = pd.DataFrame({k: cols[k][lo:hi] for k in keys})
        p = base_path.parent / f"{base_path.stem}_part{i:03d}.parquet"
        sub.to_parquet(p, index=False, compression="zstd")
        del sub
        pa.default_memory_pool().release_unused()
        gc.collect()
        assert p.stat().st_size / (1024 * 1024) < 45.0, f"Shard {p.name} >= 45MB!"
        out_paths.append(p)
    return out_paths


def slice_d15_metrics(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return {
            "mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0,
            "cagr_pct": 0.0, "n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "pnl_ratio": 0.0,
            "util_pct": 0.0, "csi300_mult": 1.0, "csi300_excess_pct": 0.0,
        }
    dr = res["daily_ret"][idx]
    hf = res["held_frac"][idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)

    tr = res["trades"]
    if not tr.empty:
        ed = tr["entry_date"].astype(str)
        mt = (ed >= lo) & (ed <= hi)
        if exclude_924:
            mt &= ~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI))
        sub = tr.loc[mt]
    else:
        sub = tr
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        mean_p = float(np.mean(rets) * 100.0)
        pos_r, neg_r = rets[rets > 0], rets[rets < 0]
        pnl_r = float(np.mean(pos_r) / abs(np.mean(neg_r))) if (len(pos_r) and len(neg_r)) else (9.99 if len(pos_r) else 0.0)
        sr = np.sort(1.0 + rets)
        ex3 = float(np.prod(sr[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(sr[:-5])) if n > 5 else 1.0
    else:
        wr, mean_p, pnl_r, ex3, ex5 = 0.0, 0.0, 0.0, 1.0, 1.0

    c3 = res["c300"]
    i0 = max(0, int(idx[0]) - 1)
    cm = float(c3[idx[-1]] / max(c3[i0], 1e-9)) if len(c3) else 1.0
    exc = ((mult - 1.0) - (cm - 1.0)) * 100.0
    return {
        "mult": round(mult, 4), "ex3_mult": round(ex3, 4), "ex5_mult": round(ex5, 4),
        "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2), "cagr_pct": round(cagr, 2),
        "n": n, "wr_pct": round(wr, 2), "mean_pct": round(mean_p, 3), "pnl_ratio": round(pnl_r, 2),
        "util_pct": round(float(np.mean(hf) * 100.0), 2), "csi300_mult": round(cm, 4),
        "csi300_excess_pct": round(exc, 2),
    }


def compute_quantile_mono(scores: np.ndarray, rets: np.ndarray, n_bins: int = 5) -> dict[str, Any]:
    sc = np.asarray(scores, dtype=np.float64)
    rt = np.asarray(rets, dtype=np.float64)
    ok = np.isfinite(sc) & np.isfinite(rt) & (sc > -1e8)
    sc, rt = sc[ok], rt[ok]
    if len(sc) < 20 or np.std(sc) < 1e-12:
        return {"n": int(len(sc)), "bin_spearman": None, "row_spearman": None, "bins": []}
    row_sp = float(spearmanr(sc, rt).statistic)
    nb = n_bins if len(sc) >= 50 else max(2, len(sc) // 8)
    q_idx = pd.qcut(pd.Series(sc).rank(method="first"), nb, labels=False)
    bins, br, bm = [], [], []
    for b in sorted(np.unique(q_idx)):
        msk = (q_idx == b).to_numpy()
        mn = float(np.mean(rt[msk]) * 100.0)
        bins.append({
            "bin": int(b + 1), "n": int(msk.sum()),
            "sc_min": round(float(np.min(sc[msk])), 2), "sc_max": round(float(np.max(sc[msk])), 2),
            "mean_pct": round(mn, 3), "wr_pct": round(float(np.mean(rt[msk] > 0) * 100.0), 2),
        })
        br.append(int(b + 1))
        bm.append(mn)
    bsp = float(spearmanr(br, bm).statistic) if len(bm) >= 3 else None
    return {
        "n": int(len(sc)),
        "bin_spearman": round(bsp, 4) if (bsp is not None and np.isfinite(bsp)) else None,
        "row_spearman": round(row_sp, 4) if np.isfinite(row_sp) else None,
        "bins": bins,
    }


def compute_cscv_pbo(daily_ret_matrix: np.ndarray, S: int = 8) -> float:
    T, K = daily_ret_matrix.shape
    if K < 3 or T < S * 5:
        return 0.0
    bl = T // S
    blocks = [daily_ret_matrix[i * bl : (i + 1) * bl] for i in range(S)]
    bs = np.array([np.sum(b, axis=0) for b in blocks])
    bq = np.array([np.sum(b * b, axis=0) for b in blocks])
    blg = np.array([np.sum(np.log1p(np.clip(b, -0.95, 5.0)), axis=0) for b in blocks])
    bn = np.array([len(b) for b in blocks], dtype=float)
    n_lt = 0
    combos = list(itertools.combinations(range(S), S // 2))
    for is_i in combos:
        oo_i = [i for i in range(S) if i not in is_i]
        isn, oon = bn[list(is_i)].sum(), bn[oo_i].sum()
        imu = bs[list(is_i)].sum(0) / isn
        ish = imu / np.sqrt(np.maximum(bq[list(is_i)].sum(0) / isn - imu ** 2, 1e-12))
        omu = bs[oo_i].sum(0) / oon
        osh = omu / np.sqrt(np.maximum(bq[oo_i].sum(0) / oon - omu ** 2, 1e-12))
        ns = int(np.argmax(ish + 1e-9 * blg[list(is_i)].sum(0)))
        rk = float(np.flatnonzero(np.argsort(osh, kind="mergesort") == ns)[0] + 1)
        if rk / float(K + 1) <= 0.5:
            n_lt += 1
    return round(float(n_lt / len(combos)), 4)
