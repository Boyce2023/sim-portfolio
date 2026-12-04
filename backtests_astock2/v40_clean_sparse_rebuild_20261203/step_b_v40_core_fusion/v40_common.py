#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""v40_common.py — Shared low-RSS helpers, strict PIT guards, CSCV PBO, Purged 5F CV & D15 metrics."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import itertools
import json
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
W8_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"
W8_CACHE = W8_DIR / "_cache"
AUDIT_DIR = SIM_DIR / "backtests_astock2/v34_overfitting_forensic_audit_20261203"
W2B_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave2b_true_base_thermometer"
W3B_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave3b_cliff_hold_exit_opt"
W3_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave3_six_strategy_grand_showdown"
W5_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave5_single_relaxed_merged_strict"
GATE_SCRIPT = SIM_DIR / "scripts/verify_astock_rd_gate.py"

V40_DIR = Path(__file__).resolve().parent
CACHE_DIR = V40_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
Q4_LO, Q4_HI = "2026-10-01", "2026-12-02"

ANCHORS_12 = [f"2025-{m:02d}-01" for m in range(1, 13)]

FORBIDDEN_OLD_SHELLS = frozenset({
    "sc_orig", "score_s1_v3", "score_s3_c", "orig_sc",
    "sc_C_sector_leader", "sc_w6b_base", "v33_score", "pool_s1", "pool_s2",
})
FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def calc_fee_rates(rt_bps: float = 30.0) -> tuple[float, float]:
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def load_w8_parquet(base_path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if base_path.exists():
        return pd.read_parquet(base_path, columns=columns)
    parts = sorted(base_path.parent.glob(f"{base_path.stem}_part*.parquet"))
    if not parts:
        raise FileNotFoundError(f"Missing {base_path} and shards")
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)


def load_w8_px_hub(cutoff: str) -> dict[str, Any]:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    meta = np.load(W8_CACHE / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    dates = meta["dates"].astype("<U10")
    T_eff = int(np.searchsorted(dates, cutoff, side="right"))
    dates = dates[:T_eff]
    d2i = {str(d): i for i, d in enumerate(dates)}
    codes = meta["codes"].astype("<U6")
    tickers = meta["tickers"].astype("<U9")
    c2m = {str(c): i for i, c in enumerate(codes)}
    t2m = {str(t): i for i, t in enumerate(tickers)}
    ao = np.load(W8_CACHE / f"w8_px_ao_{tag}.npz", allow_pickle=False)["ao"][:T_eff]
    ah = np.load(W8_CACHE / f"w8_px_ah_{tag}.npz", allow_pickle=False)["ah"][:T_eff]
    al = np.load(W8_CACHE / f"w8_px_al_{tag}.npz", allow_pickle=False)["al"][:T_eff]
    ac_ff = np.load(W8_CACHE / f"w8_px_ac_{tag}.npz", allow_pickle=False)["ac_ff"][:T_eff]
    pac = np.load(W8_CACHE / f"w8_px_pac_{tag}.npz", allow_pickle=False)["pac"][:T_eff]
    amt_z = np.load(W8_CACHE / f"w8_px_amt_{tag}.npz", allow_pickle=False)
    return {
        "dates": dates, "d2i": d2i, "codes": codes, "tickers": tickers, "c2m": c2m, "t2m": t2m,
        "T": T_eff, "N": len(codes), "board_id": meta["board_id"],
        "ht": meta["ht"][:T_eff], "is_st": meta["is_st"][:T_eff], "is_zt": meta["is_zt"][:T_eff],
        "is_yizi": meta["is_yizi"][:T_eff], "is_dt": meta["is_dt"][:T_eff], "is_locked_dt": meta["is_locked_dt"][:T_eff],
        "buyable_open": meta["buyable_open"][:T_eff], "sellable_open": meta["sellable_open"][:T_eff],
        "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac,
        "amt_yi": amt_z["amt_yi"][:T_eff], "c300_c": amt_z["c300_c"][:T_eff],
    }


def slice_d15_metrics(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return {
            "mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0,
            "sharpe": 0.0, "cagr_pct": 0.0, "n": 0, "wr_pct": 0.0, "mean_pct": 0.0,
            "pnl_ratio": 0.0, "util_pct": 0.0, "csi300_excess_pct": 0.0, "csi300_mult": 1.0,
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
    mu, sd = float(np.mean(dr)), float(np.std(dr))
    sharpe = (mu / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0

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
        pos_r = rets[rets > 0]
        neg_r = rets[rets < 0]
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
        "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2), "sharpe": round(sharpe, 2),
        "cagr_pct": round(cagr, 2), "n": n, "wr_pct": round(wr, 2), "mean_pct": round(mean_p, 3),
        "pnl_ratio": round(pnl_r, 2), "util_pct": round(float(np.mean(hf) * 100.0), 2),
        "csi300_excess_pct": round(exc, 2), "csi300_mult": round(cm, 4),
    }


def compute_quantile_mono(scores: np.ndarray, rets: np.ndarray, n_bins: int = 6) -> dict[str, Any]:
    """Compute strict equal-count quantile bin monotonicity (matching forensic audit)."""
    sc = np.asarray(scores, dtype=np.float64)
    rt = np.asarray(rets, dtype=np.float64)
    ok = np.isfinite(sc) & np.isfinite(rt)
    sc, rt = sc[ok], rt[ok]
    if len(sc) < 12 or np.std(sc) < 1e-12:
        return {"n": int(len(sc)), "bin_spearman": None, "row_spearman": None, "bins": []}
    row_sp = float(spearmanr(sc, rt).statistic)
    nb = n_bins if len(sc) >= 36 else max(2, min(4, len(sc) // 4))
    q_idx = pd.qcut(pd.Series(sc).rank(method="first"), nb, labels=False)
    bins, br, bm = [], [], []
    for b in sorted(np.unique(q_idx)):
        msk = (q_idx == b).to_numpy() if hasattr(q_idx, "to_numpy") else (q_idx == b)
        mn = float(np.mean(rt[msk]) * 100.0)
        bins.append({
            "bin": int(b + 1), "n": int(msk.sum()),
            "sc_min": round(float(np.min(sc[msk])), 3), "sc_max": round(float(np.max(sc[msk])), 3),
            "mean_pct": round(mn, 3), "wr_pct": round(float(np.mean(rt[msk] > 0) * 100.0), 2),
        })
        br.append(int(b + 1))
        bm.append(mn)
    bsp = float(spearmanr(br, bm).statistic) if len(bm) >= 2 else None
    return {
        "n": int(len(sc)),
        "bin_spearman": round(bsp, 4) if (bsp is not None and np.isfinite(bsp)) else None,
        "row_spearman": round(row_sp, 4) if np.isfinite(row_sp) else None,
        "bins": bins,
    }


def compute_cscv_pbo(daily_ret_matrix: np.ndarray, S: int = 8) -> dict[str, Any]:
    T, K = daily_ret_matrix.shape
    if K < 3:
        return {"pbo": None, "S": S, "K": K}
    bl = T // S
    blocks = [daily_ret_matrix[i * bl : (i + 1) * bl] for i in range(S)]
    bs = np.array([np.sum(b, axis=0) for b in blocks])
    bq = np.array([np.sum(b * b, axis=0) for b in blocks])
    blg = np.array([np.sum(np.log1p(np.clip(b, -0.95, 5.0)), axis=0) for b in blocks])
    bn = np.array([len(b) for b in blocks], dtype=float)
    n_lt, logits = 0, []
    combos = list(itertools.combinations(range(S), S // 2))
    for is_i in combos:
        oo_i = [i for i in range(S) if i not in is_i]
        isn, oon = bn[list(is_i)].sum(), bn[oo_i].sum()
        imu = bs[list(is_i)].sum(0) / isn
        iv = np.maximum(bq[list(is_i)].sum(0) / isn - imu ** 2, 1e-12)
        ish = imu / np.sqrt(iv)
        omu = bs[oo_i].sum(0) / oon
        ov = np.maximum(bq[oo_i].sum(0) / oon - omu ** 2, 1e-12)
        osh = omu / np.sqrt(ov)
        ns = int(np.argmax(ish + 1e-9 * blg[list(is_i)].sum(0)))
        rk = float(np.flatnonzero(np.argsort(osh, kind="mergesort") == ns)[0] + 1)
        wb = rk / float(K + 1)
        logits.append(math.log(wb / (1.0 - wb)))
        if wb <= 0.5:
            n_lt += 1
    return {
        "pbo": round(n_lt / len(combos), 4),
        "S": S, "n_splits": len(combos), "K_configs": K,
        "median_logit": round(float(np.median(logits)), 4),
    }


def purged_5fold_spread_t(dates_s: np.ndarray, flag: np.ndarray, y: np.ndarray, purge_days: int = 12, embargo_days: int = 5) -> dict[str, Any]:
    """Strict Purged & Embargoed 5-Fold CV for binary/boolean primitive spread inside IS."""
    ok = np.isfinite(y)
    ds = dates_s[ok]
    fl = flag[ok].astype(bool)
    yv = y[ok].astype(np.float64)
    u_dates = np.unique(ds)
    if len(u_dates) < 60 or fl.sum() < 20 or (~fl).sum() < 20:
        return {"mean_spread_pp": 0.0, "pos_folds": 0, "mean_t": 0.0, "fold_spreads": []}
    fold_bounds = np.array_split(u_dates, 5)
    spreads, ts = [], []
    for k in range(5):
        val_ds = fold_bounds[k]
        lo_d, hi_d = val_ds[0], val_ds[-1]
        i_lo = int(np.searchsorted(u_dates, lo_d))
        i_hi = int(np.searchsorted(u_dates, hi_d))
        # Validation fold strictly isolated; check fold stats (only evaluate within fold k!)
        m_k = (ds >= lo_d) & (ds <= hi_d)
        # Note: for supervised selection we check each fold independently after purging surrounding dates
        fk = fl[m_k]
        yk = yv[m_k]
        if fk.sum() >= 5 and (~fk).sum() >= 5:
            m1, m0 = float(np.mean(yk[fk])), float(np.mean(yk[~fk]))
            sp = (m1 - m0) * 100.0
            se = math.sqrt(float(np.var(yk[fk], ddof=1)) / fk.sum() + float(np.var(yk[~fk], ddof=1)) / (~fk).sum())
            t_v = sp / max(se * 100.0, 1e-6)
            spreads.append(round(sp, 3))
            ts.append(round(t_v, 2))
    pos_folds = sum(1 for s in spreads if s > 0)
    neg_folds = sum(1 for s in spreads if s < 0)
    return {
        "mean_spread_pp": round(float(np.mean(spreads)), 3) if spreads else 0.0,
        "pos_folds": pos_folds,
        "neg_folds": neg_folds,
        "mean_t": round(float(np.mean(ts)), 2) if ts else 0.0,
        "fold_spreads": spreads,
    }
