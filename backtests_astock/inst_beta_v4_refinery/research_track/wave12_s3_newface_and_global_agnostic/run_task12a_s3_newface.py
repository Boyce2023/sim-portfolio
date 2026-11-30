#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 12 Task 12A: S3 True Track-Switch New Faces vs Old Leader Wave-2 Re-Ignition
vs Crowded Incumbents vs Dead-Cat Bounce Traps (2016-01-01 to 2024-12-31 Strict PIT)
Hard constraints:
- ZERO akshare, ZERO yfinance
- All SQLite connections strictly mode=ro (uri=True)
- Peak RSS < 2.0 GB (OMP_NUM_THREADS=1, streaming Arrow batches, disk-backed memmap float32)
- Strictly PIT <= 2024-12-31, every forward horizon H (60d/120d) satisfies entry_idx + H <= 2024-12-31
- EOD T signal -> T+1 adj_open execution, 30 bps round-trip friction
- 100% sector-agnostic, ZERO D8 sell-side ratings or target prices
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
SW_PARQ = SIM / "backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"
PM_CONS_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
BENCH_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave12_s3_newface_and_global_agnostic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUT_DIR / "log_task12a_s3_newface.log"

BUY_C = 1.0015
SELL_C = 0.9985


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts} | RSS={rss_mb():.1f}MB] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def mk_mm(tmp_dir: Path, name: str, shape: tuple[int, int], dtype, fill=0) -> np.ndarray:
    arr = np.lib.format.open_memmap(str(tmp_dir / f"{name}.npy"), mode="w+", dtype=dtype, shape=shape)
    if fill is not None:
        arr[:] = fill
    return arr


def causal_rolling_mean_2d(arr: np.ndarray, valid: np.ndarray, out: np.ndarray, win: int, min_p: int) -> None:
    n_s, n_t = arr.shape
    for s0 in range(0, n_s, 400):
        s1 = min(n_s, s0 + 400)
        sub = arr[s0:s1]
        v = valid[s0:s1] & np.isfinite(sub)
        x = np.where(v, sub.astype(np.float64), 0.0)
        cs_x = np.cumsum(x, axis=1)
        cs_c = np.cumsum(v.astype(np.int32), axis=1)
        blk = np.full((s1 - s0, n_t), np.nan, dtype=np.float32)
        for t in range(n_t):
            lo = t - win
            cnt = cs_c[:, t] - (cs_c[:, lo] if lo >= 0 else 0)
            sx = cs_x[:, t] - (cs_x[:, lo] if lo >= 0 else 0.0)
            good = cnt >= min_p
            if np.any(good):
                blk[good, t] = (sx[good] / cnt[good]).astype(np.float32)
        out[s0:s1] = blk


def causal_rolling_max_2d(arr: np.ndarray, out: np.ndarray, win: int, min_p: int) -> None:
    n_s, _ = arr.shape
    for s0 in range(0, n_s, 400):
        s1 = min(n_s, s0 + 400)
        df = pd.DataFrame(arr[s0:s1].T)
        out[s0:s1] = df.rolling(win, min_periods=min_p).max().to_numpy(dtype=np.float32).T


def calc_perf_stats(df: pd.DataFrame, prefix: str = "") -> dict:
    """Compute comprehensive WR, excess return, payoff, crash, and multibagger stats."""
    res = {}
    for H in (60, 120):
        rcol = f"ret_{H}d"
        ex3col = f"ex300_{H}d"
        exewcol = f"exew_{H}d"
        mcol = f"min_path_{H}d"
        sub = df[df[rcol].notna()]
        n = len(sub)
        if n == 0:
            res[f"{prefix}h{H}d"] = {"n": 0}
            continue
        r = sub[rcol].to_numpy(np.float64)
        ex3 = sub[ex3col].to_numpy(np.float64)
        exew = sub[exewcol].to_numpy(np.float64)
        mp = sub[mcol].to_numpy(np.float64)
        wins = r[r > 0]
        losses = r[r <= 0]
        payoff = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and np.mean(losses) < 0) else None
        wins3 = ex3[ex3 > 0]
        losses3 = ex3[ex3 <= 0]
        payoff_ex3 = (float(np.mean(wins3)) / abs(float(np.mean(losses3)))) if (len(wins3) > 0 and len(losses3) > 0 and np.mean(losses3) < 0) else None
        res[f"{prefix}h{H}d"] = {
            "n": int(n),
            "wr_abs": round(float(np.mean(r > 0)), 4),
            "wr_ex300": round(float(np.mean(ex3 > 0)), 4),
            "wr_exew": round(float(np.mean(exew > 0)), 4),
            "mean_ret": round(float(np.mean(r)), 4),
            "median_ret": round(float(np.median(r)), 4),
            "mean_ex300": round(float(np.mean(ex3)), 4),
            "median_ex300": round(float(np.median(ex3)), 4),
            "mean_exew": round(float(np.mean(exew)), 4),
            "median_exew": round(float(np.median(exew)), 4),
            "payoff_abs": round(payoff, 3) if payoff is not None else None,
            "payoff_ex300": round(payoff_ex3, 3) if payoff_ex3 is not None else None,
            "crash_path_le_neg20": round(float(np.mean(mp <= -0.20)), 4),
            "crash_path_le_neg30": round(float(np.mean(mp <= -0.30)), 4),
            "final_le_neg20": round(float(np.mean(r <= -0.20)), 4),
            "hit_ge_50": round(float(np.mean(r >= 0.50)), 4),
            "hit_ge_100": round(float(np.mean(r >= 1.00)), 4),
        }
    return res


def auroc_fast(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    m = np.isfinite(scores)
    y = y_bin[m]
    x = scores[m]
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 < 10 or n0 < 10:
        return None
    ranks = pd.Series(x).rank(method="average").to_numpy(np.float64)
    auc = (np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return round(float(auc), 4)


def run_all(tmp_dir: Path) -> None:
    LOG_FILE.write_text("", encoding="utf-8")
    t_wall0 = time.time()
    log("Starting Wave 12 Task 12A: S3 New Face vs Old Leader Wave-2 vs Dead-Cat Anatomy...")

    t_lo = pd.Timestamp("2014-01-01")
    t_hi = pd.Timestamp("2024-12-31")

    # 1. Discover dates & tickers (2014-2024 for full 500d lookback in 2016)
    date_set, ticker_set = set(), set()
    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for b in pf.iter_batches(batch_size=80_000, columns=["date", "ticker"]):
            df = b.to_pandas()
            df = df[(df["date"] >= t_lo) & (df["date"] <= t_hi)]
            if not df.empty:
                date_set.update(df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
                ticker_set.update(df["ticker"].unique().tolist())
        del pf
    gc.collect()

    vp = ("000", "001", "002", "003", "600", "601", "603", "605", "300", "301", "302", "688", "689")
    dates = sorted(date_set)
    tickers = sorted([t for t in ticker_set if t[:3] in vp])
    n_s, n_t = len(tickers), len(dates)
    dates_arr = np.array(dates, dtype="<U10")
    d2t = {d: i for i, d in enumerate(dates)}
    tk2s = {t: i for i, t in enumerate(tickers)}
    c2s = {t[:6]: i for i, t in enumerate(tickers)}

    t_2016 = int(np.searchsorted(dates_arr, "2016-01-01", side="left"))
    t_max_ign = n_t - 91  # 2024-08-16 exact Wave 8/11 cutoff
    log(f"Grid: n_s={n_s}, n_t={n_t}, t_2016={dates[t_2016]}, t_max_ign={dates[t_max_ign]}, d_end={dates[-1]}")

    # 2A. Pass 1: Load raw OHLC only to build unbuyable_up & max_consec_20, then drop raw OHLC immediately (keeps RSS low!)
    raw_o = mk_mm(tmp_dir, "raw_o", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_h = mk_mm(tmp_dir, "raw_h", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_l = mk_mm(tmp_dir, "raw_l", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_c = mk_mm(tmp_dir, "raw_c", (n_s, n_t), np.float32, np.float32(np.nan))

    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for b in pf.iter_batches(batch_size=60_000, columns=["date", "ticker", "open", "high", "low", "close"]):
            df = b.to_pandas()
            df = df[(df["date"] >= t_lo) & (df["date"] <= t_hi)]
            if df.empty:
                continue
            s = df["ticker"].map(tk2s)
            t = df["date"].dt.strftime("%Y-%m-%d").map(d2t)
            m = s.notna() & t.notna()
            if not m.any():
                continue
            si = s[m].astype(np.int32).to_numpy()
            ti = t[m].astype(np.int32).to_numpy()
            sub = df[m]
            raw_o[si, ti] = sub["open"].to_numpy(np.float32)
            raw_h[si, ti] = sub["high"].to_numpy(np.float32)
            raw_l[si, ti] = sub["low"].to_numpy(np.float32)
            raw_c[si, ti] = sub["close"].to_numpy(np.float32)
        del pf
        gc.collect()

    is_star = np.array([tk[:3] in ("688", "689") for tk in tickers], dtype=bool)
    is_chinext = np.array([tk[:3] in ("300", "301", "302") for tk in tickers], dtype=bool)
    cn20_t = int(np.searchsorted(dates_arr, "2020-08-24", side="left"))

    zt = np.zeros((n_s, n_t), dtype=bool)
    unbuyable_up = mk_mm(tmp_dir, "unbuyable_up", (n_s, n_t), bool, False)
    for t in range(1, n_t):
        is20 = is_star | (is_chinext & (t >= cn20_t))
        thr_up = np.where(is20, 1.195, 1.095)
        pc = raw_c[:, t - 1]
        ok = (
            np.isfinite(pc) & (pc > 0)
            & np.isfinite(raw_o[:, t]) & np.isfinite(raw_h[:, t])
            & np.isfinite(raw_l[:, t]) & np.isfinite(raw_c[:, t])
        )
        zt[:, t] = ok & (raw_c[:, t] >= raw_h[:, t] * 0.999) & (raw_c[:, t] >= pc * thr_up)
        one_word = ok & (raw_o[:, t] >= raw_h[:, t] * 0.999) & (raw_l[:, t] >= raw_h[:, t] * 0.999)
        unbuyable_up[:, t] = one_word & (raw_o[:, t] >= pc * thr_up)

    del raw_o, raw_h, raw_l, raw_c
    for fn_rm in ("raw_o.npy", "raw_h.npy", "raw_l.npy", "raw_c.npy"):
        (tmp_dir / fn_rm).unlink(missing_ok=True)

    consec = np.zeros((n_s, n_t), dtype=np.float32)
    for t in range(1, n_t):
        consec[:, t] = np.where(zt[:, t], consec[:, t - 1] + 1.0, 0.0)
    del zt
    max_consec_20 = mk_mm(tmp_dir, "max_consec_20", (n_s, n_t), np.float32, 0.0)
    causal_rolling_max_2d(consec, max_consec_20, 20, 1)
    del consec
    gc.collect()

    # 2B. Load adj_o, adj_c, amt, turn
    adj_o = mk_mm(tmp_dir, "adj_o", (n_s, n_t), np.float32, np.float32(np.nan))
    adj_c = mk_mm(tmp_dir, "adj_c", (n_s, n_t), np.float32, np.float32(np.nan))
    amt = mk_mm(tmp_dir, "amt", (n_s, n_t), np.float32, np.float32(np.nan))
    turn = mk_mm(tmp_dir, "turn", (n_s, n_t), np.float32, np.float32(np.nan))

    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for b in pf.iter_batches(batch_size=60_000, columns=["date", "ticker", "open", "close", "amount", "turn", "qfq_factor"]):
            df = b.to_pandas()
            df = df[(df["date"] >= t_lo) & (df["date"] <= t_hi)]
            if df.empty:
                continue
            s = df["ticker"].map(tk2s)
            t = df["date"].dt.strftime("%Y-%m-%d").map(d2t)
            m = s.notna() & t.notna()
            if not m.any():
                continue
            si = s[m].astype(np.int32).to_numpy()
            ti = t[m].astype(np.int32).to_numpy()
            sub = df[m]
            ro = sub["open"].to_numpy(np.float32)
            rc = sub["close"].to_numpy(np.float32)
            qf = sub["qfq_factor"].to_numpy(np.float32)
            ok_q = np.isfinite(qf) & (qf > 0)
            adj_o[si, ti] = np.where(ok_q, ro / qf, np.float32(np.nan))
            adj_c[si, ti] = np.where(ok_q, rc / qf, np.float32(np.nan))
            amt[si, ti] = sub["amount"].to_numpy(np.float32)
            turn[si, ti] = sub["turn"].to_numpy(np.float32)
        del pf
        gc.collect()

    valid = mk_mm(tmp_dir, "valid", (n_s, n_t), bool, False)
    valid[:] = np.isfinite(adj_c) & (adj_c > 0) & np.isfinite(amt) & (amt > 0)

    ac_ff = mk_mm(tmp_dir, "ac_ff", (n_s, n_t), np.float32, np.float32(np.nan))
    for s0 in range(0, n_s, 500):
        s1 = min(n_s, s0 + 500)
        cur = np.full(s1 - s0, np.float32(np.nan), dtype=np.float32)
        for t in range(n_t):
            col = np.where(valid[s0:s1, t], adj_c[s0:s1, t], np.float32(np.nan))
            ok = np.isfinite(col)
            cur[ok] = col[ok]
            ac_ff[s0:s1, t] = cur
    valid_ff = np.isfinite(ac_ff)

    ma20 = mk_mm(tmp_dir, "ma20", (n_s, n_t), np.float32, np.float32(np.nan))
    ma30 = mk_mm(tmp_dir, "ma30", (n_s, n_t), np.float32, np.float32(np.nan))
    ma60 = mk_mm(tmp_dir, "ma60", (n_s, n_t), np.float32, np.float32(np.nan))
    high60 = mk_mm(tmp_dir, "high60", (n_s, n_t), np.float32, np.float32(np.nan))
    causal_rolling_mean_2d(ac_ff, valid_ff, ma20, 20, 20)
    causal_rolling_mean_2d(ac_ff, valid_ff, ma30, 30, 30)
    causal_rolling_mean_2d(ac_ff, valid_ff, ma60, 60, 60)
    causal_rolling_max_2d(ac_ff, high60, 60, 40)
    del valid_ff

    ret_20d = mk_mm(tmp_dir, "ret_20d", (n_s, n_t), np.float32, np.float32(np.nan))
    for s0 in range(0, n_s, 500):
        s1 = min(n_s, s0 + 500)
        ret_20d[s0:s1, 20:] = np.where(
            valid[s0:s1, 20:] & np.isfinite(ac_ff[s0:s1, :-20]),
            adj_c[s0:s1, 20:] / ac_ff[s0:s1, :-20] - 1.0,
            np.float32(np.nan),
        )

    amt20_yi = mk_mm(tmp_dir, "amt20_yi", (n_s, n_t), np.float32, np.float32(np.nan))
    amt_ratio_20d = mk_mm(tmp_dir, "amt_ratio_20d", (n_s, n_t), np.float32, np.float32(np.nan))
    causal_rolling_mean_2d(amt, valid & (amt > 0), amt20_yi, 20, 15)
    for s0 in range(0, n_s, 500):
        s1 = min(n_s, s0 + 500)
        amt20_yi[s0:s1] /= np.float32(1e8)
        lag20 = amt20_yi[s0:s1, :-1]
        amt_y = amt[s0:s1, 1:] / np.float32(1e8)
        amt_ratio_20d[s0:s1, 1:] = np.where(
            valid[s0:s1, 1:] & np.isfinite(lag20) & (lag20 > 0),
            amt_y / lag20,
            np.float32(np.nan),
        )
    gc.collect()
    log("Price & MAs ready.")

    # 3. Load isST, fmv, tmv ONLY first (keep RSS < 1.5 GB!)
    isst = mk_mm(tmp_dir, "isst", (n_s, n_t), np.int8, 0)
    fmv = mk_mm(tmp_dir, "fmv", (n_s, n_t), np.float32, np.float32(np.nan))
    tmv = mk_mm(tmp_dir, "tmv", (n_s, n_t), np.float32, np.float32(np.nan))

    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for b in pf.iter_batches(batch_size=80_000, columns=["date", "code", "float_mv_yi", "total_mv_yi", "isST"]):
        df = b.to_pandas()
        df["d"] = df["date"].astype(str).str[:10]
        df = df[(df["d"] >= "2014-01-01") & (df["d"] <= "2024-12-31")]
        if df.empty:
            continue
        s = df["code"].astype(str).str.zfill(6).map(c2s)
        t = df["d"].map(d2t)
        m = s.notna() & t.notna()
        if not m.any():
            continue
        si = s[m].astype(np.int32).to_numpy()
        ti = t[m].astype(np.int32).to_numpy()
        sub = df[m]
        isst[si, ti] = sub["isST"].fillna(0).to_numpy(np.int8)
        fmv[si, ti] = sub["float_mv_yi"].to_numpy(np.float32)
        tmv[si, ti] = sub["total_mv_yi"].to_numpy(np.float32)
    del pf
    gc.collect()
    log("isST & market cap loaded.")

    # 4. Benchmarks (CSI300 & Equal-Weight A-share universe) strictly 2016-2024
    pb_df = pd.read_parquet(BENCH_PARQ, columns=["date", "csi300_open", "csi300_close", "ew_lvl"])
    pb_df["d"] = pd.to_datetime(pb_df["date"]).dt.strftime("%Y-%m-%d")
    pb_df = pb_df[pb_df["d"] <= "2024-12-31"].sort_values("d").reset_index(drop=True)
    csi_open = np.full(n_t, np.nan, dtype=np.float64)
    csi_close = np.full(n_t, np.nan, dtype=np.float64)
    ew_lvl = np.full(n_t, np.nan, dtype=np.float64)
    for r in pb_df.itertuples(index=False):
        ti = d2t.get(r.d)
        if ti is not None:
            csi_open[ti] = float(r.csi300_open)
            csi_close[ti] = float(r.csi300_close)
            ew_lvl[ti] = float(r.ew_lvl)
    del pb_df

    ew_day_oc = np.zeros(n_t, dtype=np.float64)
    for t in range(t_2016, n_t):
        ok = valid[:, t] & (isst[:, t] == 0) & np.isfinite(adj_o[:, t]) & (adj_o[:, t] > 0) & np.isfinite(adj_c[:, t])
        if np.any(ok):
            ew_day_oc[t] = float(np.mean(adj_c[ok, t] / adj_o[ok, t] - 1.0))

    # 5. Causal SW2 mapping
    sw_df = pd.read_parquet(SW_PARQ, columns=["code", "industry_code", "sw1", "start_date", "end_date"])
    sw_df["s"] = sw_df["code"].astype(str).str.zfill(6).map(c2s).fillna(-1).astype(np.int32)
    sw_df = sw_df[sw_df["s"] >= 0].copy()
    sw_df["sd"] = sw_df["start_date"].astype(str).str[:10]
    sw_df["ed"] = sw_df["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_df["sw2_code4"] = sw_df["industry_code"].astype(str).str[:4]
    c4_list = sorted(sw_df["sw2_code4"].dropna().unique().tolist())
    c4_to_id = {c: i for i, c in enumerate(c4_list)}
    sw_df["c4_id"] = sw_df["sw2_code4"].map(c4_to_id).fillna(-1).astype(np.int32)
    sw_df["cluster"] = np.where(
        sw_df["sw1"].isin(["电子", "通信", "计算机", "传媒"]), 1,
        np.where(sw_df["sw1"].isin(["食品饮料", "医药生物", "美容护理", "家用电器", "纺织服饰", "轻工制造", "商贸零售", "社会服务", "农林牧渔"]), 2,
        np.where(sw_df["sw1"].isin(["银行", "非银金融", "房地产", "综合"]), 4, 3))
    ).astype(np.int8)

    sw2_c4_mat = mk_mm(tmp_dir, "sw2_c4_mat", (n_s, n_t), np.int32, -1)
    cluster_mat = mk_mm(tmp_dir, "cluster_mat", (n_s, n_t), np.int8, 0)
    sw_df = sw_df.sort_values(["s", "sd"]).reset_index(drop=True)
    for r in sw_df.itertuples(index=False):
        t0_sw = int(np.searchsorted(dates_arr, r.sd, side="left"))
        t1_sw = int(np.searchsorted(dates_arr, r.ed, side="right"))
        if t1_sw > t0_sw and t0_sw < n_t:
            t1_sw = min(t1_sw, n_t)
            sw2_c4_mat[r.s, t0_sw:t1_sw] = r.c4_id
            cluster_mat[r.s, t0_sw:t1_sw] = r.cluster
    del sw_df
    gc.collect()

    # 6. Reproduce Exact Wave 8/11 S3 Breakout Pool & 740 Winners
    brk = np.zeros((n_s, n_t), dtype=bool)
    max_ret_40_90 = np.full((n_s, n_t), np.nan, dtype=np.float32)
    for t in range(t_2016, t_max_ign + 1):
        elig_t = (
            valid[:, t] & (isst[:, t] == 0) & (amt20_yi[:, t] >= 2.0)
            & ((fmv[:, t] >= 80.0) | (tmv[:, t] >= 100.0))
            & (max_consec_20[:, t] <= 2)
        )
        brk[:, t] = (
            elig_t & (ret_20d[:, t] >= 0.08)
            & (adj_c[:, t] >= 0.95 * high60[:, t])
            & (adj_c[:, t] > ma20[:, t])
            & (ma20[:, t] >= 0.98 * ma60[:, t])
        )
        fut = ac_ff[:, t + 40 : t + 91]
        has_fut = np.any(np.isfinite(fut), axis=1) & valid[:, t]
        if np.any(has_fut):
            fut_max = np.nanmax(fut[has_fut], axis=1)
            max_ret_40_90[has_fut, t] = fut_max / adj_c[has_fut, t] - 1.0

    def is_buyable_t1(s: int, t0: int) -> bool:
        t1 = t0 + 1
        if t1 >= n_t:
            return False
        return bool(valid[s, t1] and np.isfinite(adj_o[s, t1]) and (adj_o[s, t1] > 0) and (not unbuyable_up[s, t1]))

    def has_120_tdays(s: int, t0: int) -> bool:
        return int(np.sum(valid[s, : t0 + 1])) >= 120

    win_raw = brk & (max_ret_40_90 >= 0.80)
    winners_all = []
    for s in range(n_s):
        ts = np.flatnonzero(win_raw[s, t_2016 : t_max_ign + 1]) + t_2016
        last_t = -999
        for t in ts:
            if t - last_t >= 60:
                winners_all.append((s, int(t)))
                last_t = int(t)
    winners_buy_unfilt = [(s, t) for s, t in winners_all if is_buyable_t1(s, t)]
    winners_buy = [(s, t) for s, t in winners_buy_unfilt if has_120_tdays(s, t)]

    fake_raw = brk & (max_ret_40_90 < 0.15)
    fake_by_c4_t = {}
    fs_idx, ft_idx = np.nonzero(fake_raw[:, t_2016 : t_max_ign + 1])
    ft_idx = ft_idx + t_2016
    for s, t in zip(fs_idx, ft_idx):
        si_v, ti_v = int(s), int(t)
        if not is_buyable_t1(si_v, ti_v) or not has_120_tdays(si_v, ti_v):
            continue
        c4 = int(sw2_c4_mat[si_v, ti_v])
        if c4 >= 0:
            fake_by_c4_t.setdefault((c4, ti_v), []).append(si_v)

    matched_win_set, matched_fake_set = set(), set()
    for s, t in winners_buy:
        c4 = int(sw2_c4_mat[s, t])
        if c4 < 0:
            continue
        cand_f = []
        for dt in range(-5, 6):
            for fs in fake_by_c4_t.get((c4, t + dt), []):
                if fs != s:
                    cand_f.append((fs, t + dt))
        if cand_f:
            matched_win_set.add((s, t))
            for cf in cand_f[:3]:
                matched_fake_set.add(cf)

    s3_pool_60d = []
    for s in range(n_s):
        ts = np.flatnonzero(brk[s, t_2016 : t_max_ign + 1]) + t_2016
        l60 = -999
        for t in ts:
            ti = int(t)
            if ti - l60 >= 60:
                s3_pool_60d.append((s, ti))
                l60 = ti
    s3_60d_buy_unfilt = [(s, t) for s, t in s3_pool_60d if is_buyable_t1(s, t)]
    s3_60d_buy = [(s, t) for s, t in s3_60d_buy_unfilt if has_120_tdays(s, t)]

    win_set = set(winners_buy)
    s3_set = set(s3_60d_buy)
    events = sorted(win_set | s3_set | matched_fake_set)
    n_ev = len(events)
    ev_s_set = {s for s, _ in events}
    ev_code_set = {tickers[s][:6] for s in ev_s_set}

    # Capture event-level fmv, tmv, amt20_yi, ret_20d, high60, cluster before deleting those matrices!
    ev_meta = {}
    for i, (s, t0) in enumerate(events):
        ev_meta[i] = (
            float(amt20_yi[s, t0]),
            float(fmv[s, t0]),
            float(tmv[s, t0]),
            float(ret_20d[s, t0]),
            float(high60[s, t0]),
            int(cluster_mat[s, t0]),
        )

    del win_raw, fake_raw, fake_by_c4_t, brk, max_ret_40_90, sw2_c4_mat, unbuyable_up, max_consec_20
    del isst, fmv, tmv, amt20_yi, ret_20d, high60, cluster_mat
    for fn_rm in ("sw2_c4_mat.npy", "unbuyable_up.npy", "max_consec_20.npy", "isst.npy", "fmv.npy", "tmv.npy", "amt20_yi.npy", "ret_20d.npy", "high60.npy", "cluster_mat.npy"):
        (tmp_dir / fn_rm).unlink(missing_ok=True)
    gc.collect()
    log(f"Cohorts ready: win_unfilt={len(winners_buy_unfilt)}, win_120={len(winners_buy)}, s3_unfilt={len(s3_60d_buy_unfilt)}, s3_120={len(s3_60d_buy)}, ev={n_ev}")

    # 7. Load peTTM_pit, pbMRQ_pit, psTTM_pit ONLY for ev_code_set (~25 MB total instead of 600 MB!)
    pe_ev = {s: np.full(n_t, np.nan, dtype=np.float32) for s in ev_s_set}
    pb_ev = {s: np.full(n_t, np.nan, dtype=np.float32) for s in ev_s_set}
    ps_ev = {s: np.full(n_t, np.nan, dtype=np.float32) for s in ev_s_set}
    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for b in pf.iter_batches(batch_size=80_000, columns=["date", "code", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"]):
        df = b.to_pandas()
        df["code6"] = df["code"].astype(str).str.zfill(6)
        df = df[df["code6"].isin(ev_code_set)]
        if df.empty:
            continue
        df["d"] = df["date"].astype(str).str[:10]
        df = df[(df["d"] >= "2014-01-01") & (df["d"] <= "2024-12-31")]
        if df.empty:
            continue
        s = df["code6"].map(c2s)
        t = df["d"].map(d2t)
        m = s.notna() & t.notna()
        if not m.any():
            continue
        for r in df[m].itertuples(index=False):
            sv = c2s[r.code6]
            tv = d2t[r.d]
            if sv in pe_ev:
                pe_ev[sv][tv] = r.peTTM_pit
                pb_ev[sv][tv] = r.pbMRQ_pit
                ps_ev[sv][tv] = r.psTTM_pit
    del pf
    gc.collect()
    log("Per-stock PIT valuation loaded for event stocks.")

    # Extract event features & forward returns
    evs_by_s: dict[int, list[tuple[int, int]]] = {}
    for i, (s, t0) in enumerate(events):
        evs_by_s.setdefault(s, []).append((i, t0))

    cl_map = {1: "tech_growth", 2: "consumer_pharma", 3: "hard_cyclical", 4: "financial_other", 0: "other"}
    ev_rows = []
    for s, slist in evs_by_s.items():
        ac_s = np.array(ac_ff[s], dtype=np.float64)
        ao_s = np.array(adj_o[s], dtype=np.float64)
        amt_s = np.array(amt[s], dtype=np.float64)
        tr_s = np.array(turn[s], dtype=np.float64)
        m60_s = np.array(ma60[s], dtype=np.float64)
        pe_s = pe_ev[s].astype(np.float64)
        pb_s = pb_ev[s].astype(np.float64)
        ps_s = ps_ev[s].astype(np.float64)

        for i, t0 in slist:
            a20_v, fmv_v, tmv_v, r20_v, h60_v, cl_v = ev_meta[i]
            t_ent = t0 + 1
            ent_px = float(ao_s[t_ent]) * BUY_C
            raw_ent = float(ao_s[t_ent])
            c0 = float(ac_s[t0])

            lo500 = max(0, t0 - 499)
            win_c = ac_s[lo500 : t0 + 1]
            if np.any(np.isfinite(win_c)):
                rel_pk = int(np.nanargmax(win_c))
                abs_pk = lo500 + rel_pk
                h500 = float(win_c[rel_pk])
                post_pk = ac_s[abs_pk : t0 + 1]
                trough_post_pk = float(np.nanmin(post_pk)) if np.any(np.isfinite(post_pk)) else c0
                dd_2y_peak_trough = 1.0 - (trough_post_pk / h500) if h500 > 0 else 0.0
                dd_2y_now = 1.0 - (c0 / h500) if h500 > 0 else 0.0
                days_since_pk = int(t0 - abs_pk)
                post_tr = tr_s[abs_pk : t0 + 1]
                cum_turn_post_pk = float(np.nansum(post_tr)) / 100.0 if np.any(np.isfinite(post_tr)) else 0.0
            else:
                dd_2y_peak_trough, dd_2y_now, days_since_pk, cum_turn_post_pk = 0.0, 0.0, 0, 0.0

            lo250 = max(0, t0 - 249)
            sub_c250 = ac_s[lo250 : t0 + 1]
            sub_m250 = m60_s[lo250 : t0 + 1]
            ok_250 = np.isfinite(sub_c250) & np.isfinite(sub_m250)
            days_below_ma60 = int(np.sum(ok_250 & (sub_c250 < sub_m250)))

            lo120 = max(0, t0 - 119)
            l120 = float(np.nanmin(ac_s[lo120 : t0 + 1])) if np.any(np.isfinite(ac_s[lo120 : t0 + 1])) else np.nan
            ext_from_120l = (c0 / l120 - 1.0) if (np.isfinite(l120) and l120 > 0) else np.nan
            pos_120d = ((c0 - l120) / max(h60_v - l120, 1e-6)) if (np.isfinite(l120) and np.isfinite(h60_v) and h60_v > l120) else np.nan
            r250_v = (c0 / ac_s[t0 - 250] - 1.0) if (t0 >= 250 and np.isfinite(ac_s[t0 - 250]) and ac_s[t0 - 250] > 0) else np.nan

            a5_w = amt_s[max(0, t0 - 4) : t0 + 1]
            a60_w = amt_s[max(0, t0 - 59) : t0 + 1]
            a5_m = float(np.nanmean(a5_w[a5_w > 0])) if np.any(a5_w > 0) else np.nan
            a60_m = float(np.nanmean(a60_w[a60_w > 0])) if np.any(a60_w > 0) else np.nan
            vol_pulse_5_60 = (a5_m / a60_m) if (np.isfinite(a5_m) and np.isfinite(a60_m) and a60_m > 0) else np.nan

            pe_now = float(pe_s[t0]) if np.isfinite(pe_s[t0]) else np.nan
            pb_now = float(pb_s[t0]) if np.isfinite(pb_s[t0]) else np.nan
            ps_now = float(ps_s[t0]) if np.isfinite(ps_s[t0]) else np.nan

            pe_pos = pe_s[lo500 : t0 + 1]
            pe_pos = pe_pos[np.isfinite(pe_pos) & (pe_pos > 0)]
            pe_comp = (1.0 - pe_now / float(np.max(pe_pos))) if (np.isfinite(pe_now) and pe_now > 0 and len(pe_pos) >= 30) else np.nan

            pb_pos = pb_s[lo500 : t0 + 1]
            pb_pos = pb_pos[np.isfinite(pb_pos) & (pb_pos > 0)]
            pb_comp = (1.0 - pb_now / float(np.max(pb_pos))) if (np.isfinite(pb_now) and pb_now > 0 and len(pb_pos) >= 30) else np.nan

            ps_pos = ps_s[lo500 : t0 + 1]
            ps_pos = ps_pos[np.isfinite(ps_pos) & (ps_pos > 0)]
            ps_comp = (1.0 - ps_now / float(np.max(ps_pos))) if (np.isfinite(ps_now) and ps_now > 0 and len(ps_pos) >= 30) else np.nan

            lo5y = max(0, t0 - 1215)
            pb_5y = pb_s[lo5y : t0 + 1]
            pb_5y = pb_5y[np.isfinite(pb_5y) & (pb_5y > 0)]
            pb_pct_5y = float(np.mean(pb_5y <= pb_now)) if (np.isfinite(pb_now) and pb_now > 0 and len(pb_5y) >= 60) else np.nan

            ps_5y = ps_s[lo5y : t0 + 1]
            ps_5y = ps_5y[np.isfinite(ps_5y) & (ps_5y > 0)]
            ps_pct_5y = float(np.mean(ps_5y <= ps_now)) if (np.isfinite(ps_now) and ps_now > 0 and len(ps_5y) >= 60) else np.nan

            fwd = {}
            for H in (60, 120):
                t_ex = t_ent + H
                if t_ex < n_t and np.isfinite(ac_s[t_ex]) and ac_s[t_ex] > 0:
                    ret_h = float(ac_s[t_ex]) * SELL_C / ent_px - 1.0
                    min_p = float(np.nanmin(ac_s[t_ent : t_ex + 1])) / raw_ent - 1.0
                    csi_r = float(csi_close[t_ex] / csi_open[t_ent] - 1.0)
                    ew_r = (1.0 + ew_day_oc[t_ent]) * (ew_lvl[t_ex] / ew_lvl[t_ent]) - 1.0
                    fwd[f"ret_{H}d"] = ret_h
                    fwd[f"ex300_{H}d"] = ret_h - csi_r
                    fwd[f"exew_{H}d"] = ret_h - ew_r
                    fwd[f"min_path_{H}d"] = min_p
                else:
                    fwd[f"ret_{H}d"] = np.nan
                    fwd[f"ex300_{H}d"] = np.nan
                    fwd[f"exew_{H}d"] = np.nan
                    fwd[f"min_path_{H}d"] = np.nan

            ev_rows.append({
                "ev_idx": i,
                "s": s,
                "code": tickers[s][:6],
                "ticker": tickers[s],
                "t0": t0,
                "date": dates[t0],
                "year": int(dates[t0][:4]),
                "in_winners": (s, t0) in win_set,
                "in_s3_60d": (s, t0) in s3_set,
                "in_matched_win": (s, t0) in matched_win_set,
                "in_matched_fake": (s, t0) in matched_fake_set,
                "cluster": cl_map.get(cl_v, "other"),
                "amt20_yi": a20_v,
                "amt_ratio_20d": float(amt_ratio_20d[s, t0]),
                "vol_pulse_5_60": vol_pulse_5_60,
                "turn": float(tr_s[t0]) if np.isfinite(tr_s[t0]) else np.nan,
                "fmv_yi": fmv_v,
                "tmv_yi": tmv_v,
                "ret_20d": r20_v,
                "ret_250d": r250_v,
                "pos_120d": pos_120d,
                "ext_from_120l": ext_from_120l,
                "dd_2y_peak_trough": dd_2y_peak_trough,
                "dd_2y_now": dd_2y_now,
                "days_since_pk": days_since_pk,
                "days_below_ma60": days_below_ma60,
                "cum_turn_post_pk": cum_turn_post_pk,
                "pe_pit": pe_now,
                "pb_pit": pb_now,
                "ps_pit": ps_now,
                "pe_comp": pe_comp,
                "pb_comp": pb_comp,
                "ps_comp": ps_comp,
                "pb_pct_5y": pb_pct_5y,
                "ps_pct_5y": ps_pct_5y,
                **fwd,
            })

    ev_df = pd.DataFrame(ev_rows).sort_values("ev_idx").reset_index(drop=True)
    del ev_rows, pe_ev, pb_ev, ps_ev, amt, ev_meta
    (tmp_dir / "amt.npy").unlink(missing_ok=True)
    gc.collect()
    log(f"Event features & valuations extracted ({len(ev_df)} events).")

    # 8. Top-50 PM Top-30 Crowding Pool (Strictly PIT, prev_year_top50_pit ONLY, pit_avail_date <= T)
    pm_c = pd.read_parquet(
        PM_CONS_PARQ,
        columns=[
            "pool_type", "quarter", "pit_avail_date", "stock_code",
            "n_top_pm_hold", "n_top_pm_new_entry", "n_top_pm_heavy_add", "n_top_pm_new_or_heavy_add",
            "sum_nav_weight", "avg_nav_weight", "sum_weight_chg_pp", "sum_mv_wan",
        ],
    )
    pm_c = pm_c[pm_c["pool_type"] == "prev_year_top50_pit"].copy()
    pm_c["avail"] = pd.to_datetime(pm_c["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    pm_c = pm_c[pm_c["avail"] <= "2024-12-31"].copy()
    pm_c["code"] = pm_c["stock_code"].astype(str).str.zfill(6)
    pm_c = pm_c.sort_values(["avail", "quarter", "n_top_pm_hold", "sum_nav_weight", "sum_mv_wan"], ascending=[True, True, False, False, False]).reset_index(drop=True)

    q_meta = pm_c[["quarter", "avail"]].drop_duplicates().sort_values(["avail", "quarter"]).reset_index(drop=True)
    quarters_ordered = q_meta["quarter"].tolist()
    q_avails = q_meta["avail"].tolist()
    q_avail_arr = np.array(q_avails, dtype="<U10")

    top30_by_q: dict[str, set[str]] = {}
    pm_rec_by_sq: dict[tuple[str, str], tuple] = {}
    crowd_audit = []
    for q, av in zip(quarters_ordered, q_avails):
        sub_q = pm_c[pm_c["quarter"] == q].sort_values(
            ["n_top_pm_hold", "sum_nav_weight", "sum_mv_wan"], ascending=[False, False, False]
        )
        top30 = sub_q.head(30)
        top30_by_q[q] = set(top30["code"].tolist())
        crowd_audit.append({
            "quarter": q,
            "pit_avail_date": av,
            "n_ashare_held": int(len(sub_q)),
            "top1_hold": int(sub_q["n_top_pm_hold"].iloc[0]) if len(sub_q) > 0 else 0,
            "top30_min_hold": int(top30["n_top_pm_hold"].min()) if len(top30) > 0 else 0,
            "top30_mean_hold": round(float(top30["n_top_pm_hold"].mean()), 1) if len(top30) > 0 else 0.0,
        })
        for r in sub_q.itertuples(index=False):
            pm_rec_by_sq[(r.code, q)] = (
                int(r.n_top_pm_hold),
                float(r.sum_nav_weight),
                float(r.avg_nav_weight),
                float(r.sum_weight_chg_pp),
                int(r.n_top_pm_new_entry),
                int(r.n_top_pm_heavy_add),
                int(r.n_top_pm_new_or_heavy_add),
            )
    del pm_c
    gc.collect()

    pm_cols = {
        "cur_pm_hold": np.zeros(n_ev, dtype=np.int32),
        "prev1_pm_hold": np.zeros(n_ev, dtype=np.int32),
        "prev4_max_pm": np.zeros(n_ev, dtype=np.int32),
        "peak_pm_12q": np.zeros(n_ev, dtype=np.int32),
        "peak_pm_2_12q": np.zeros(n_ev, dtype=np.int32),
        "in_top30_now": np.zeros(n_ev, dtype=bool),
        "top30_cnt_4q": np.zeros(n_ev, dtype=np.int32),
        "top30_cnt_12q": np.zeros(n_ev, dtype=np.int32),
        "was_top30_2_12q": np.zeros(n_ev, dtype=bool),
        "quarters_since_peak_pm": np.full(n_ev, 99, dtype=np.int32),
        "quarters_since_last_top30": np.full(n_ev, 99, dtype=np.int32),
        "pm_drop_from_peak": np.zeros(n_ev, dtype=np.float64),
        "cur_sum_wt": np.zeros(n_ev, dtype=np.float64),
        "peak_sum_wt_12q": np.zeros(n_ev, dtype=np.float64),
        "wt_drop_from_peak": np.zeros(n_ev, dtype=np.float64),
        "cur_new_or_heavy_ratio": np.zeros(n_ev, dtype=np.float64),
        "cur_sum_wt_chg": np.zeros(n_ev, dtype=np.float64),
        "avg_wt_qoq_chg": np.zeros(n_ev, dtype=np.float64),
        "pm_readd_after_clear": np.zeros(n_ev, dtype=np.int32),
        "neg_wt_streak_exhausted": np.zeros(n_ev, dtype=bool),
        "zero_to_one_pm_inflect": np.zeros(n_ev, dtype=bool),
    }

    ev_codes = ev_df["code"].tolist()
    ev_dates = ev_df["date"].tolist()
    for i, (code, d_str) in enumerate(zip(ev_codes, ev_dates)):
        q_end = int(np.searchsorted(q_avail_arr, d_str, side="right")) - 1
        if q_end < 0:
            continue
        q_cur = quarters_ordered[q_end]
        rec_cur = pm_rec_by_sq.get((code, q_cur), (0, 0.0, 0.0, 0.0, 0, 0, 0))
        cur_n, cur_wt, cur_avg_w, cur_wchg, _, _, cur_nh = rec_cur
        in_t30_now = code in top30_by_q[q_cur]

        pm_cols["cur_pm_hold"][i] = cur_n
        pm_cols["in_top30_now"][i] = in_t30_now
        pm_cols["cur_sum_wt"][i] = cur_wt
        pm_cols["cur_sum_wt_chg"][i] = cur_wchg
        pm_cols["cur_new_or_heavy_ratio"][i] = (cur_nh / cur_n) if cur_n > 0 else 0.0

        q_lo12 = max(0, q_end - 11)
        hist_n, hist_wt, hist_t30, hist_wchg, hist_avgw = [], [], [], [], []
        for qi in range(q_end, q_lo12 - 1, -1):
            qq = quarters_ordered[qi]
            rc = pm_rec_by_sq.get((code, qq), (0, 0.0, 0.0, 0.0, 0, 0, 0))
            hist_n.append(rc[0])
            hist_wt.append(rc[1])
            hist_avgw.append(rc[2])
            hist_wchg.append(rc[3])
            hist_t30.append(code in top30_by_q[qq])

        prev1_n = hist_n[1] if len(hist_n) > 1 else 0
        pm_cols["prev1_pm_hold"][i] = prev1_n
        pm_cols["prev4_max_pm"][i] = max(hist_n[:4])
        pm_cols["top30_cnt_4q"][i] = sum(hist_t30[:4])
        pm_cols["top30_cnt_12q"][i] = sum(hist_t30)
        pm_cols["was_top30_2_12q"][i] = any(hist_t30[1:]) if len(hist_t30) > 1 else False

        pk12 = max(hist_n)
        pk_2_12 = max(hist_n[1:]) if len(hist_n) > 1 else 0
        pk_wt12 = max(hist_wt)
        pm_cols["peak_pm_12q"][i] = pk12
        pm_cols["peak_pm_2_12q"][i] = pk_2_12
        pm_cols["peak_sum_wt_12q"][i] = pk_wt12
        pm_cols["pm_drop_from_peak"][i] = ((pk12 - cur_n) / pk12) if pk12 > 0 else 0.0
        pm_cols["wt_drop_from_peak"][i] = ((pk_wt12 - cur_wt) / pk_wt12) if pk_wt12 > 0.01 else 0.0

        if pk12 > 0:
            pm_cols["quarters_since_peak_pm"][i] = int(np.argmax(hist_n))
        t30_idxs = [idx_k for idx_k, flag in enumerate(hist_t30) if flag]
        if t30_idxs:
            pm_cols["quarters_since_last_top30"][i] = int(t30_idxs[0])

        if len(hist_avgw) > 1:
            pm_cols["avg_wt_qoq_chg"][i] = cur_avg_w - hist_avgw[1]
        if pk12 >= 6 and prev1_n <= 3:
            pm_cols["pm_readd_after_clear"][i] = cur_n - prev1_n
        if len(hist_wchg) >= 3 and hist_wchg[0] >= 0 and hist_wchg[1] < -0.5 and hist_wchg[2] < -0.5:
            pm_cols["neg_wt_streak_exhausted"][i] = True
        if prev1_n == 0 and cur_n >= 1 and cur_wt >= 2.0:
            pm_cols["zero_to_one_pm_inflect"][i] = True

    for col, arr in pm_cols.items():
        ev_df[col] = arr
    del top30_by_q, pm_rec_by_sq, pm_cols
    gc.collect()

    # 9. Three-Statements PIT (strictly NOTICE_DATE <= T, true single-quarter _q)
    f3 = pd.read_parquet(
        DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
        columns=[
            "code", "report_date", "NOTICE_DATE",
            "OPERATE_INCOME", "OPERATE_COST", "INVENTORY", "PARENT_NETPROFIT",
            "contract_liab_eff", "CIP", "FIXED_ASSET", "CONSTRUCT_LONG_ASSET",
            "SALE_EXPENSE", "MANAGE_EXPENSE", "RESEARCH_EXPENSE", "NETCASH_OPERATE",
        ],
    )
    f3["code6"] = f3["code"].astype(str).str.zfill(6)
    f3 = f3[f3["code6"].isin(ev_code_set)].copy()
    f3["ntc"] = pd.to_datetime(f3["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    f3 = f3[f3["ntc"] <= "2024-12-31"].copy()
    f3["rdate"] = f3["report_date"].astype(str).str[:10]
    f3["fyear"] = f3["rdate"].str[:4].astype(np.int32)
    f3["q_mo"] = f3["rdate"].str[5:7]
    f3["q_idx"] = f3["fyear"] * 4 + f3["q_mo"].map({"03": 0, "06": 1, "09": 2, "12": 3}).fillna(-1).astype(np.int32)
    f3 = f3[f3["q_idx"] >= 0].sort_values(["code6", "ntc", "q_idx"]).reset_index(drop=True)

    f3_timelines: dict[str, list[tuple]] = {}
    for code6, grp in f3.groupby("code6", sort=False):
        ytd_r, ytd_c, ytd_np, ytd_opx, ytd_cap, ytd_ocf = {}, {}, {}, {}, {}, {}
        rq_m, gmq_m, npq_m, inv_m, cl_m, clr_m, cipfa_m, capr_m, opxr_m, ocfq_m = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        tl = []
        for r in grp.itertuples(index=False):
            qi = int(r.q_idx)
            qm = str(r.q_mo)
            rv = float(r.OPERATE_INCOME) if pd.notna(r.OPERATE_INCOME) else np.nan
            cs = float(r.OPERATE_COST) if pd.notna(r.OPERATE_COST) else np.nan
            npv = float(r.PARENT_NETPROFIT) if pd.notna(r.PARENT_NETPROFIT) else np.nan
            iv = float(r.INVENTORY) if pd.notna(r.INVENTORY) else np.nan
            cl = float(r.contract_liab_eff) if pd.notna(r.contract_liab_eff) else np.nan
            cip = float(r.CIP) if pd.notna(r.CIP) else np.nan
            fa = float(r.FIXED_ASSET) if pd.notna(r.FIXED_ASSET) else np.nan
            cap = float(r.CONSTRUCT_LONG_ASSET) if pd.notna(r.CONSTRUCT_LONG_ASSET) else np.nan
            ocf = float(r.NETCASH_OPERATE) if pd.notna(r.NETCASH_OPERATE) else np.nan
            opx = sum(float(v) for v in (r.SALE_EXPENSE, r.MANAGE_EXPENSE, r.RESEARCH_EXPENSE) if pd.notna(v)) if any(pd.notna(v) for v in (r.SALE_EXPENSE, r.MANAGE_EXPENSE, r.RESEARCH_EXPENSE)) else np.nan

            if np.isfinite(rv): ytd_r[qi] = rv
            if np.isfinite(cs): ytd_c[qi] = cs
            if np.isfinite(npv): ytd_np[qi] = npv
            if np.isfinite(opx): ytd_opx[qi] = opx
            if np.isfinite(cap): ytd_cap[qi] = cap
            if np.isfinite(ocf): ytd_ocf[qi] = ocf
            if np.isfinite(iv): inv_m[qi] = iv
            if np.isfinite(cl): cl_m[qi] = cl

            if qm == "03":
                rq, cq, npq, opxq, capq, ocfq = rv, cs, npv, opx, cap, ocf
            else:
                rq = (rv - ytd_r[qi - 1]) if (qi - 1 in ytd_r and np.isfinite(rv)) else np.nan
                cq = (cs - ytd_c[qi - 1]) if (qi - 1 in ytd_c and np.isfinite(cs)) else np.nan
                npq = (npv - ytd_np[qi - 1]) if (qi - 1 in ytd_np and np.isfinite(npv)) else np.nan
                opxq = (opx - ytd_opx[qi - 1]) if (qi - 1 in ytd_opx and np.isfinite(opx)) else np.nan
                capq = (cap - ytd_cap[qi - 1]) if (qi - 1 in ytd_cap and np.isfinite(cap)) else np.nan
                ocfq = (ocf - ytd_ocf[qi - 1]) if (qi - 1 in ytd_ocf and np.isfinite(ocf)) else np.nan

            if np.isfinite(rq) and rq > 1e4: rq_m[qi] = rq
            if np.isfinite(npq): npq_m[qi] = npq
            if np.isfinite(ocfq): ocfq_m[qi] = ocfq

            gmq = ((rq - cq) / rq) if (np.isfinite(rq) and np.isfinite(cq) and rq > 1e4) else np.nan
            if np.isfinite(gmq): gmq_m[qi] = gmq

            clr = (cl / rq) if (np.isfinite(cl) and np.isfinite(rq) and rq > 1e4) else np.nan
            if np.isfinite(clr): clr_m[qi] = clr

            cipfa = (cip / fa) if (np.isfinite(cip) and np.isfinite(fa) and fa > 1e4) else np.nan
            if np.isfinite(cipfa): cipfa_m[qi] = cipfa

            capr = (capq / rq) if (np.isfinite(capq) and np.isfinite(rq) and rq > 1e4) else np.nan
            if np.isfinite(capr): capr_m[qi] = capr

            opxr = (opxq / rq) if (np.isfinite(opxq) and np.isfinite(rq) and rq > 1e4) else np.nan
            if np.isfinite(opxr): opxr_m[qi] = opxr

            gm_qoq = (gmq - gmq_m[qi - 1]) if (np.isfinite(gmq) and (qi - 1 in gmq_m)) else np.nan
            gm_prev4 = [gmq_m[qi - k] for k in (1, 2, 3, 4) if (qi - k) in gmq_m]
            gm_vs_4q = (gmq - float(np.mean(gm_prev4))) if (np.isfinite(gmq) and len(gm_prev4) >= 2) else np.nan

            rev_yoy = (rq / rq_m[qi - 4] - 1.0) if (np.isfinite(rq) and (qi - 4 in rq_m) and rq_m[qi - 4] > 1e5) else np.nan
            rev_yoy_prev = (rq_m[qi - 1] / rq_m[qi - 5] - 1.0) if ((qi - 1 in rq_m) and (qi - 5 in rq_m) and rq_m[qi - 5] > 1e5) else np.nan
            rev_accel = (rev_yoy - rev_yoy_prev) if (np.isfinite(rev_yoy) and np.isfinite(rev_yoy_prev)) else np.nan

            inv_yoy = (iv / inv_m[qi - 4] - 1.0) if (np.isfinite(iv) and (qi - 4 in inv_m) and inv_m[qi - 4] > 1e5) else np.nan
            scis = (inv_yoy - rev_yoy) if (np.isfinite(inv_yoy) and np.isfinite(rev_yoy)) else np.nan

            cl_qoq = (cl / cl_m[qi - 1] - 1.0) if (np.isfinite(cl) and (qi - 1 in cl_m) and cl_m[qi - 1] > 1e5) else np.nan
            clr_yoy = (clr - clr_m[qi - 4]) if (np.isfinite(clr) and (qi - 4 in clr_m)) else np.nan
            cip_yoy = (cipfa - cipfa_m[qi - 4]) if (np.isfinite(cipfa) and (qi - 4 in cipfa_m)) else np.nan
            capr_chg = (capr - capr_m[qi - 4]) if (np.isfinite(capr) and (qi - 4 in capr_m)) else np.nan
            opxr_chg = (opxr - opxr_m[qi - 1]) if (np.isfinite(opxr) and (qi - 1 in opxr_m)) else np.nan

            ocf4 = [ocfq_m[qi - k] for k in range(4) if (qi - k) in ocfq_m]
            np4 = [npq_m[qi - k] for k in range(4) if (qi - k) in npq_m]
            ocf_ni_ttm = (sum(ocf4) / sum(np4)) if (len(ocf4) == 4 and len(np4) == 4 and sum(np4) > 1e5) else np.nan

            tl.append((r.ntc, gmq, gm_qoq, gm_vs_4q, rev_yoy, rev_accel, scis, cl_qoq, clr_yoy, cip_yoy, capr_chg, opxr_chg, ocf_ni_ttm))
        f3_timelines[code6] = tl
    del f3
    gc.collect()

    fin_cols = ["gm_q", "gm_q_qoq", "gm_vs_4q", "rev_q_yoy", "rev_q_accel", "inv_rev_scis", "cl_qoq", "clr_yoy", "cip_fa_yoy", "capex_rev_yoy", "opex_q_chg", "ocf_to_ni_ttm"]
    fin_mats = {c: np.full(n_ev, np.nan, dtype=np.float64) for c in fin_cols}
    for i, (code, d_str) in enumerate(zip(ev_codes, ev_dates)):
        tl = f3_timelines.get(code)
        if not tl:
            continue
        best = None
        for rec in tl:
            if rec[0] <= d_str:
                best = rec
            else:
                break
        if best is not None:
            for k, col in enumerate(fin_cols, start=1):
                fin_mats[col][i] = best[k]
    for col, arr in fin_mats.items():
        ev_df[col] = arr
    del f3_timelines, fin_mats
    gc.collect()

    # 10. Preannounce & MAINOP_PRODUCT_PIT
    pa_df = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["ticker", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "IS_LATEST"],
    )
    pa_df = pa_df[pa_df["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
    pa_df["code6"] = pa_df["ticker"].astype(str).str[:6]
    pa_df = pa_df[pa_df["code6"].isin(ev_code_set)].copy()
    pa_df["ntc"] = pd.to_datetime(pa_df["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pa_df = pa_df[pa_df["ntc"] <= "2024-12-31"].sort_values(["code6", "ntc", "REPORT_DATE", "IS_LATEST"]).drop_duplicates(["code6", "REPORT_DATE", "ntc"], keep="last")
    pa_df["amp_mid"] = 0.5 * (
        pd.to_numeric(pa_df["ADD_AMP_LOWER"], errors="coerce").fillna(pd.to_numeric(pa_df["ADD_AMP_UPPER"], errors="coerce"))
        + pd.to_numeric(pa_df["ADD_AMP_UPPER"], errors="coerce").fillna(pd.to_numeric(pa_df["ADD_AMP_LOWER"], errors="coerce"))
    )
    neg_types = {"预减", "首亏", "增亏", "略减", "续亏"}
    pos_types = {"预增", "扭亏", "略增", "续盈"}
    pa_by_c = {}
    for code6, grp in pa_df.groupby("code6", sort=False):
        pa_by_c[code6] = [(r.ntc, str(r.PREDICT_TYPE), float(r.amp_mid) if pd.notna(r.amp_mid) else np.nan) for r in grp.itertuples(index=False)]
    del pa_df

    preann_pos_90d = np.zeros(n_ev, dtype=bool)
    preann_neg_90d = np.zeros(n_ev, dtype=bool)
    for i, (code, d_str) in enumerate(zip(ev_codes, ev_dates)):
        recs = pa_by_c.get(code)
        if not recs:
            continue
        d90 = (pd.Timestamp(d_str) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        prev_amp = np.nan
        last_rec = None
        for ntc, ptype, amp in recs:
            if ntc <= d_str:
                if last_rec is not None and np.isfinite(last_rec[2]):
                    prev_amp = last_rec[2]
                last_rec = (ntc, ptype, amp)
            else:
                break
        if last_rec is not None and last_rec[0] >= d90:
            ntc, ptype, amp = last_rec
            decel = np.isfinite(amp) and np.isfinite(prev_amp) and ((prev_amp - amp) > 15.0)
            if ptype in neg_types or decel:
                preann_neg_90d[i] = True
            elif ptype in pos_types and (not np.isfinite(amp) or amp >= 20.0):
                preann_pos_90d[i] = True
    ev_df["preann_pos_90d"] = preann_pos_90d
    ev_df["preann_neg_90d"] = preann_neg_90d
    del pa_by_c

    cb = pd.read_parquet(
        DATA_DIR / "a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "report_date", "notice_date_imputed", "code", "item_name", "revenue_pct", "gross_margin", "mainop_type"],
    )
    cb = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"] == "2") & (cb["notice_date_imputed"] == 0) & (cb["pit_avail_date"] <= "2024-12-31")].copy()
    cb["code6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["code6"].isin(ev_code_set)].copy()
    junk_kw = ("其他", "抵销", "合计", "小计", "未分配", "补充")
    is_junk = cb["item_name"].fillna("").apply(lambda x: any(k in str(x) for k in junk_kw) or str(x).strip() == "")
    cb = cb[~is_junk].sort_values(["code6", "pit_avail_date", "report_date", "revenue_pct"], ascending=[True, True, True, False])

    mainop_tl: dict[str, list[tuple]] = {}
    for code6, grp in cb.groupby("code6", sort=False):
        seen_items: set[str] = set()
        n_prior = 0
        prev_hi_gm_sh, prev_2nd_sh = np.nan, np.nan
        tl = []
        for (pav, rdt), sub in grp.groupby(["pit_avail_date", "report_date"], sort=False):
            items = sub["item_name"].astype(str).tolist()
            revs = pd.to_numeric(sub["revenue_pct"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            gms = pd.to_numeric(sub["gross_margin"], errors="coerce").to_numpy(np.float64)
            tot_rev = float(np.sum(revs))
            if tot_rev <= 0:
                continue
            revs_n = revs / tot_rev
            hi_gm_sh = float(np.sum(revs_n[np.isfinite(gms) & (gms >= 0.30)]))
            sorted_revs = np.sort(revs_n)[::-1]
            sec_sh = float(sorted_revs[1]) if len(sorted_revs) >= 2 else 0.0
            if n_prior >= 2:
                new_sh = float(sum(rv for it, rv in zip(items, revs_n) if it not in seen_items))
                hi_gm_chg = (hi_gm_sh - prev_hi_gm_sh) if np.isfinite(prev_hi_gm_sh) else np.nan
                sec_sh_chg = (sec_sh - prev_2nd_sh) if np.isfinite(prev_2nd_sh) else np.nan
                tl.append((pav, new_sh, hi_gm_chg, sec_sh_chg))
            seen_items.update(items)
            n_prior += 1
            prev_hi_gm_sh = hi_gm_sh
            prev_2nd_sh = sec_sh
        if tl:
            mainop_tl[code6] = tl
    del cb
    gc.collect()

    mo_new_sh = np.full(n_ev, np.nan, dtype=np.float64)
    mo_hi_gm_chg = np.full(n_ev, np.nan, dtype=np.float64)
    mo_sec_chg = np.full(n_ev, np.nan, dtype=np.float64)
    for i, (code, d_str) in enumerate(zip(ev_codes, ev_dates)):
        tl = mainop_tl.get(code)
        if not tl:
            continue
        best = None
        for rec in tl:
            if rec[0] <= d_str:
                best = rec
            else:
                break
        if best is not None:
            mo_new_sh[i] = best[1]
            mo_hi_gm_chg[i] = best[2]
            mo_sec_chg[i] = best[3]
    ev_df["mo_new_sh"] = mo_new_sh
    ev_df["mo_hi_gm_chg"] = mo_hi_gm_chg
    ev_df["mo_sec_chg"] = mo_sec_chg
    del mainop_tl
    gc.collect()
    log("Fundamentals, preannounce & MAINOP_PRODUCT_PIT attached.")

    # 11. 4 Mutually Exclusive Archetypes (Baseline from Task Spec)
    val_comp_max = np.nanmax(
        np.vstack([
            ev_df["pe_comp"].fillna(-99.0).to_numpy(np.float64),
            ev_df["pb_comp"].fillna(-99.0).to_numpy(np.float64),
            ev_df["ps_comp"].fillna(-99.0).to_numpy(np.float64),
        ]),
        axis=0,
    )
    ev_df["val_comp_max"] = np.where(val_comp_max > -10.0, val_comp_max, np.nan)
    gate_a_dd40 = (ev_df["dd_2y_peak_trough"] >= 0.40) | (ev_df["val_comp_max"] >= 0.40)
    gate_b_clear = (ev_df["cur_pm_hold"] < 6) & (~ev_df["in_top30_now"]) & (ev_df["pm_drop_from_peak"] >= 0.50)
    gate_c_fund = (
        (ev_df["gm_q_qoq"] >= 0.01)
        | ((ev_df["rev_q_yoy"] >= 0.15) & (ev_df["rev_q_accel"] >= 0.05))
        | (ev_df["inv_rev_scis"] <= -0.10)
        | (ev_df["cl_qoq"] >= 0.15)
        | (ev_df["mo_new_sh"] >= 0.05)
        | (ev_df["mo_hi_gm_chg"] >= 0.03)
    )

    former_leader = ev_df["was_top30_2_12q"] | (ev_df["peak_pm_2_12q"] >= 6)
    currently_crowded = ev_df["in_top30_now"] | (ev_df["cur_pm_hold"] >= 6)

    archetype = np.full(n_ev, "A1_True_New_Face", dtype=object)
    is_a2 = former_leader & gate_a_dd40 & gate_b_clear & gate_c_fund
    is_a3 = (~is_a2) & currently_crowded & (ev_df["dd_2y_peak_trough"] < 0.35)
    is_a4 = (~is_a2) & (~is_a3) & (former_leader | (currently_crowded & (ev_df["dd_2y_peak_trough"] >= 0.35)))
    archetype[is_a2] = "A2_Old_Leader_Wave2"
    archetype[is_a3] = "A3_Crowded_Incumbent"
    archetype[is_a4] = "A4_Dead_Cat_Trap"
    ev_df["archetype"] = archetype
    ev_df["former_leader"] = former_leader
    ev_df["gate_a_dd40"] = gate_a_dd40
    ev_df["gate_b_clear"] = gate_b_clear
    ev_df["gate_c_fund"] = gate_c_fund

    w8_mask = (
        ((ev_df["inv_rev_scis"] <= -0.10) & (ev_df["gm_q_qoq"] >= 0.01))
        | ((ev_df["rev_q_yoy"] >= 0.15) & (ev_df["gm_q_qoq"] >= 0.015))
    )
    ev_df["in_w8_dna"] = w8_mask

    win_df = ev_df[ev_df["in_winners"]].copy()
    s3_df = ev_df[ev_df["in_s3_60d"]].copy()
    w8_df = ev_df[ev_df["in_s3_60d"] & ev_df["in_w8_dna"]].copy()

    def summarize_cohort(cdf: pd.DataFrame) -> dict:
        out = {"total": {"n": int(len(cdf)), **calc_perf_stats(cdf)}}
        by_arch = {}
        for arch in ("A1_True_New_Face", "A2_Old_Leader_Wave2", "A3_Crowded_Incumbent", "A4_Dead_Cat_Trap"):
            sub = cdf[cdf["archetype"] == arch]
            d = {"n": int(len(sub)), "share": round(len(sub) / max(len(cdf), 1), 4), **calc_perf_stats(sub)}
            eras = {}
            for ename, ylo, yhi in (("2016_2018", 2016, 2018), ("2019_2021", 2019, 2021), ("2022_2024", 2022, 2024)):
                esub = sub[(sub["year"] >= ylo) & (sub["year"] <= yhi)]
                eras[ename] = {"n": int(len(esub)), **calc_perf_stats(esub)}
            d["by_era"] = eras
            by_arch[arch] = d
        out["by_archetype"] = by_arch

        a1 = cdf[cdf["archetype"] == "A1_True_New_Face"]
        a1_sub = {}
        for bname, cond in (
            ("pm_0_funds", a1["cur_pm_hold"] == 0),
            ("pm_1_2_stealth", (a1["cur_pm_hold"] >= 1) & (a1["cur_pm_hold"] <= 2)),
            ("pm_3_5_early_consensus", (a1["cur_pm_hold"] >= 3) & (a1["cur_pm_hold"] <= 5)),
        ):
            sub = a1[cond]
            a1_sub[bname] = {"n": int(len(sub)), "share_of_a1": round(len(sub) / max(len(a1), 1), 4), **calc_perf_stats(sub)}
        out["a1_newface_pm_subbuckets"] = a1_sub

        a4 = cdf[cdf["archetype"] == "A4_Dead_Cat_Trap"]
        f_a, f_b, f_c = ~a4["gate_a_dd40"], ~a4["gate_b_clear"], ~a4["gate_c_fund"]
        a4_sub = {}
        for fname, cond in (
            ("fail_dd_only", f_a & (~f_b) & (~f_c)),
            ("fail_pm_clear_only", (~f_a) & f_b & (~f_c)),
            ("fail_fund_inflect_only", (~f_a) & (~f_b) & f_c),
            ("fail_2plus_gates", (f_a.astype(int) + f_b.astype(int) + f_c.astype(int)) >= 2),
        ):
            sub = a4[cond]
            a4_sub[fname] = {"n": int(len(sub)), "share_of_a4": round(len(sub) / max(len(a4), 1), 4), **calc_perf_stats(sub)}
        out["a4_deadcat_failure_modes"] = a4_sub
        return out

    archetype_stats = {
        "winners_buy": summarize_cohort(win_df),
        "full_s3_60d": summarize_cohort(s3_df),
        "wave8_dna_s3_60d": summarize_cohort(w8_df),
    }

    win_era_shares = {}
    for ename, ylo, yhi in (("2016_2018", 2016, 2018), ("2019_2021", 2019, 2021), ("2022_2024", 2022, 2024)):
        es = win_df[(win_df["year"] >= ylo) & (win_df["year"] <= yhi)]
        vc = es["archetype"].value_counts()
        win_era_shares[ename] = {
            "n": int(len(es)),
            "shares": {k: round(int(vc.get(k, 0)) / max(len(es), 1), 4) for k in ("A1_True_New_Face", "A2_Old_Leader_Wave2", "A3_Crowded_Incumbent", "A4_Dead_Cat_Trap")},
        }

    # 12. Sensitivity Grids + Deep Discovery Grid on Former Leaders (n=1,501)
    fl_df = s3_df[s3_df["former_leader"]].copy()

    # Grid 1: Classic DD x PM clearing
    grid_dd_pm = []
    for dd_thr in (0.30, 0.40, 0.50):
        for pm_max in (7, 5, 3):
            for pm_drop_thr in (0.30, 0.50, 0.70):
                cond_pass = (fl_df["dd_2y_peak_trough"] >= dd_thr) & (fl_df["cur_pm_hold"] <= pm_max) & (fl_df["pm_drop_from_peak"] >= pm_drop_thr) & fl_df["gate_c_fund"]
                grid_dd_pm.append({
                    "dd_thr": dd_thr,
                    "cur_pm_max": pm_max,
                    "pm_drop_thr": pm_drop_thr,
                    "pass_n": int(cond_pass.sum()),
                    "fail_n": int((~cond_pass).sum()),
                    "pass_perf": calc_perf_stats(fl_df[cond_pass]),
                    "fail_perf": calc_perf_stats(fl_df[~cond_pass]),
                })

    # Grid 2: Drawdown Band Anatomy (Exposing the >=50% Ruin Trap vs 15-40% Moderate Digestion!)
    grid_dd_bands = []
    for bname, cond in (
        ("dd_lt_20pct", fl_df["dd_2y_peak_trough"] < 0.20),
        ("dd_20_to_39pct_moderate", (fl_df["dd_2y_peak_trough"] >= 0.20) & (fl_df["dd_2y_peak_trough"] < 0.40)),
        ("dd_40_to_49pct_deep", (fl_df["dd_2y_peak_trough"] >= 0.40) & (fl_df["dd_2y_peak_trough"] < 0.50)),
        ("dd_ge_50pct_wreckage", fl_df["dd_2y_peak_trough"] >= 0.50),
    ):
        sub_b = fl_df[cond]
        sub_b_fund = sub_b[sub_b["gate_c_fund"]]
        sub_b_nofund = sub_b[~sub_b["gate_c_fund"]]
        grid_dd_bands.append({
            "dd_band": bname,
            "all": {"n": int(len(sub_b)), **calc_perf_stats(sub_b)},
            "with_fund_inflect": {"n": int(len(sub_b_fund)), **calc_perf_stats(sub_b_fund)},
            "no_fund_inflect": {"n": int(len(sub_b_nofund)), **calc_perf_stats(sub_b_nofund)},
        })

    # Grid 3: PM Clearing State (Zero Abandoned vs 1-5 Stealth Re-Entry/Weight-Up vs >=6 Crowded)
    grid_pm_reentry = []
    for pname, cond in (
        ("pm_0_abandoned", fl_df["cur_pm_hold"] == 0),
        ("pm_1_5_cleared_all", (fl_df["cur_pm_hold"] >= 1) & (fl_df["cur_pm_hold"] <= 5) & (fl_df["pm_drop_from_peak"] >= 0.50)),
        ("pm_1_5_cleared_wt_up", (fl_df["cur_pm_hold"] >= 1) & (fl_df["cur_pm_hold"] <= 5) & (fl_df["pm_drop_from_peak"] >= 0.50) & (fl_df["avg_wt_qoq_chg"] > 0)),
        ("pm_1_5_cleared_readd", (fl_df["cur_pm_hold"] >= 1) & (fl_df["cur_pm_hold"] <= 5) & (fl_df["pm_readd_after_clear"] > 0)),
        ("pm_ge6_trapped_dd40", (fl_df["cur_pm_hold"] >= 6) & (fl_df["dd_2y_peak_trough"] >= 0.40)),
        ("pm_ge6_healthy_dd_lt40", (fl_df["cur_pm_hold"] >= 6) & (fl_df["dd_2y_peak_trough"] < 0.40)),
    ):
        sub_p = fl_df[cond]
        grid_pm_reentry.append({"pm_state": pname, "n": int(len(sub_p)), **calc_perf_stats(sub_p)})

    # Grid 4: Duration & Fundamental Inflection
    grid_duration = []
    for q_min in (1, 2, 3, 4):
        sub_p = fl_df[(fl_df["quarters_since_peak_pm"] >= q_min) & fl_df["gate_a_dd40"] & fl_df["gate_b_clear"] & fl_df["gate_c_fund"]]
        grid_duration.append({"min_quarters_since_peak": q_min, "n": int(len(sub_p)), **calc_perf_stats(sub_p)})

    grid_fund_type = []
    fl_cleared = fl_df[fl_df["gate_a_dd40"] & fl_df["gate_b_clear"]].copy()
    for gname, gcond in (
        ("none_any_cleared", pd.Series(True, index=fl_cleared.index)),
        ("gm_q_qoq_ge_1pp", fl_cleared["gm_q_qoq"] >= 0.01),
        ("rev_q_accel_ge_5pp_and_yoy_15", (fl_cleared["rev_q_yoy"] >= 0.15) & (fl_cleared["rev_q_accel"] >= 0.05)),
        ("inv_rev_scis_le_neg10pp", fl_cleared["inv_rev_scis"] <= -0.10),
        ("contract_liab_qoq_ge_15pct", fl_cleared["cl_qoq"] >= 0.15),
        ("mainop_new_or_higm_2021_2024", (fl_cleared["mo_new_sh"] >= 0.05) | (fl_cleared["mo_hi_gm_chg"] >= 0.03)),
        ("pe_or_pb_comp_ge_50pct", (fl_cleared["pe_comp"] >= 0.50) | (fl_cleared["pb_comp"] >= 0.50)),
        ("no_fundamental_inflection", ~fl_cleared["gate_c_fund"]),
    ):
        sub = fl_cleared[gcond]
        grid_fund_type.append({"fund_gate": gname, "n": int(len(sub)), **calc_perf_stats(sub)})

    # Refined Optimal Wave-2 Gate vs Dead-Cat Trap comparison
    refined_w2 = fl_df[(fl_df["dd_2y_peak_trough"] >= 0.15) & (fl_df["dd_2y_peak_trough"] < 0.45) & (fl_df["cur_pm_hold"] >= 1) & (fl_df["cur_pm_hold"] <= 5) & ((fl_df["avg_wt_qoq_chg"] > 0) | (fl_df["pm_readd_after_clear"] > 0)) & ((fl_df["rev_q_yoy"] >= 0.15) & (fl_df["rev_q_accel"] >= 0.05) | (fl_df["gm_q_qoq"] >= 0.01))]
    refined_deadcat = fl_df[((fl_df["dd_2y_peak_trough"] >= 0.50) & (~((fl_df["rev_q_yoy"] >= 0.15) & (fl_df["rev_q_accel"] >= 0.05)))) | ((fl_df["cur_pm_hold"] == 0) & (~fl_df["gate_c_fund"]))]
    refined_comp = {
        "refined_true_wave2_sweetspot": {"n": int(len(refined_w2)), **calc_perf_stats(refined_w2)},
        "refined_deadcat_wreckage_or_empty": {"n": int(len(refined_deadcat)), **calc_perf_stats(refined_deadcat)},
    }

    # 13. Wave 8/11 Interactions
    interaction_stats = {}
    for arch in ("A1_True_New_Face", "A2_Old_Leader_Wave2", "A4_Dead_Cat_Trap"):
        sub_a = s3_df[s3_df["archetype"] == arch]
        pos_b = {
            bname: {"n": int(cond.sum()), **calc_perf_stats(sub_a[cond])}
            for bname, cond in (
                ("pos120_lt_70", sub_a["pos_120d"] < 0.70),
                ("pos120_70_90", (sub_a["pos_120d"] >= 0.70) & (sub_a["pos_120d"] <= 0.90)),
                ("pos120_gt_90", sub_a["pos_120d"] > 0.90),
            )
        }
        amt_b = {
            bname: {"n": int(cond.sum()), **calc_perf_stats(sub_a[cond])}
            for bname, cond in (
                ("amt20_2_5yi", (sub_a["amt20_yi"] >= 2.0) & (sub_a["amt20_yi"] < 5.0)),
                ("amt20_5_15yi", (sub_a["amt20_yi"] >= 5.0) & (sub_a["amt20_yi"] < 15.0)),
                ("amt20_ge_15yi", sub_a["amt20_yi"] >= 15.0),
            )
        }
        interaction_stats[arch] = {"by_pos120d": pos_b, "by_amt20_yi": amt_b}

    def sim_exit_cohort(cdf: pd.DataFrame, mode: str) -> dict:
        rets = []
        for r in cdf.itertuples(index=False):
            s, t0 = int(r.s), int(r.t0)
            t_ent = t0 + 1
            t_lim = min(t0 + 180, n_t - 1)
            ent_px = float(adj_o[s, t_ent]) * BUY_C
            raw_ent = float(adj_o[s, t_ent])
            ex_px = float(ac_ff[s, t_lim])
            for t in range(t_ent, t_lim):
                if not valid[s, t]:
                    continue
                c_t = float(adj_c[s, t])
                gain = c_t / raw_ent - 1.0
                m20, m30, m60 = float(ma20[s, t]), float(ma30[s, t]), float(ma60[s, t])
                ar = float(amt_ratio_20d[s, t]) if np.isfinite(amt_ratio_20d[s, t]) else 1.0
                tr = float(turn[s, t]) if np.isfinite(turn[s, t]) else 0.0
                do_ex = False
                if mode == "MA20":
                    do_ex = np.isfinite(m20) and c_t < m20
                elif mode == "MA60":
                    do_ex = np.isfinite(m60) and c_t < m60
                elif mode == "E6_ES12_MA60_HeavyMA30":
                    if gain < 0.15 and gain <= -0.12:
                        do_ex = True
                    elif (np.isfinite(m30) and c_t < m30 and (ar >= 2.0 or tr >= 0.12)) or (np.isfinite(m60) and c_t < m60):
                        do_ex = True
                if do_ex:
                    t_x = t + 1
                    ex_px = float(adj_o[s, t_x]) if (t_x < n_t and valid[s, t_x] and np.isfinite(adj_o[s, t_x]) and adj_o[s, t_x] > 0) else c_t
                    break
            rets.append(ex_px * SELL_C / ent_px - 1.0)
        ra = np.array(rets, dtype=np.float64)
        if len(ra) == 0:
            return {"n": 0}
        w, l = ra[ra > 0], ra[ra <= 0]
        pay = float(np.mean(w)) / abs(float(np.mean(l))) if (len(w) > 0 and len(l) > 0 and np.mean(l) < 0) else None
        return {"n": int(len(ra)), "wr": round(float(np.mean(ra > 0)), 4), "mean_ret": round(float(np.mean(ra)), 4), "median_ret": round(float(np.median(ra)), 4), "payoff": round(pay, 3) if pay is not None else None}

    exit_interact = {
        label: {m: sim_exit_cohort(cdf, m) for m in ("MA20", "MA60", "E6_ES12_MA60_HeavyMA30")}
        for label, cdf in (
            ("S3_A1_NewFace", s3_df[s3_df["archetype"] == "A1_True_New_Face"]),
            ("S3_A2_Wave2", s3_df[s3_df["archetype"] == "A2_Old_Leader_Wave2"]),
            ("Win_A1_NewFace", win_df[win_df["archetype"] == "A1_True_New_Face"]),
            ("Win_A2_Wave2", win_df[win_df["archetype"] == "A2_Old_Leader_Wave2"]),
        )
    }

    cluster_audit = {}
    for cl_name in ("tech_growth", "hard_cyclical", "consumer_pharma"):
        sub_c = s3_df[s3_df["cluster"] == cl_name]
        cluster_audit[cl_name] = {
            arch: {"n": int((sub_c["archetype"] == arch).sum()), **calc_perf_stats(sub_c[sub_c["archetype"] == arch])}
            for arch in ("A1_True_New_Face", "A2_Old_Leader_Wave2", "A4_Dead_Cat_Trap")
        }

    # 14. Evaluate ALL 40 Sector-Agnostic PIT Factors (S3NW_01 .. S3NW_40)
    log("Evaluating all 40 sector-agnostic PIT factors...")
    f_vals = {}
    # Family 1: new_face (S3NW_01..S3NW_08)
    f_vals["S3NW_01"] = (ev_df["top30_cnt_4q"] == 0).astype(float)
    f_vals["S3NW_02"] = ((ev_df["top30_cnt_4q"] == 0) & (ev_df["cur_pm_hold"] >= 1) & (ev_df["cur_pm_hold"] <= 5)).astype(float)
    f_vals["S3NW_03"] = ((ev_df["cur_pm_hold"] >= 1) & (ev_df["cur_pm_hold"] <= 3) & (ev_df["prev4_max_pm"] <= 1) & (ev_df["cur_new_or_heavy_ratio"] > 0)).astype(float)
    f_vals["S3NW_04"] = np.where(ev_df["top30_cnt_4q"] == 0, np.clip(ev_df["cur_sum_wt_chg"], -20.0, 40.0), np.nan)
    f_vals["S3NW_05"] = np.where((ev_df["cur_pm_hold"] > 0) & (ev_df["top30_cnt_4q"] == 0), ev_df["cur_new_or_heavy_ratio"], np.nan)
    f_vals["S3NW_06"] = np.where(ev_df["top30_cnt_4q"] == 0, 1.0 - np.abs(np.clip(ev_df["pos_120d"], 0.0, 1.0) - 0.80), np.nan)
    f_vals["S3NW_07"] = np.where((ev_df["top30_cnt_4q"] == 0) & (ev_df["turn"] < 0.08), np.log1p(np.clip(ev_df["vol_pulse_5_60"], 0.0, 10.0)), np.nan)
    f_vals["S3NW_08"] = ev_df["zero_to_one_pm_inflect"].astype(float)

    # Family 2: wave2_reignition (S3NW_09..S3NW_16)
    f_vals["S3NW_09"] = np.clip(ev_df["dd_2y_peak_trough"], 0.0, 0.95)
    f_vals["S3NW_10"] = ((ev_df["dd_2y_peak_trough"] >= 0.15) & (ev_df["dd_2y_peak_trough"] < 0.45)).astype(float)
    f_vals["S3NW_11"] = np.clip(ev_df["pe_comp"], 0.0, 0.99)
    f_vals["S3NW_12"] = np.clip(ev_df["pb_comp"], 0.0, 0.99)
    f_vals["S3NW_13"] = np.clip(ev_df["ps_comp"], 0.0, 0.99)
    f_vals["S3NW_14"] = np.clip(ev_df["days_below_ma60"].astype(float), 0.0, 250.0)
    f_vals["S3NW_15"] = np.where(ev_df["dd_2y_peak_trough"] < 0.45, np.clip(ev_df["pb_comp"], 0.0, 0.99), np.nan)
    f_vals["S3NW_16"] = 1.0 - ev_df["pb_pct_5y"]

    # Family 3: chip_clearing (S3NW_17..S3NW_24)
    f_vals["S3NW_17"] = np.where(ev_df["peak_pm_12q"] >= 1, ev_df["pm_drop_from_peak"], np.nan)
    f_vals["S3NW_18"] = np.where(ev_df["peak_sum_wt_12q"] > 0.1, ev_df["wt_drop_from_peak"], np.nan)
    f_vals["S3NW_19"] = np.where(ev_df["top30_cnt_12q"] > 0, np.minimum(ev_df["quarters_since_last_top30"], 12).astype(float), np.nan)
    f_vals["S3NW_20"] = ((ev_df["peak_pm_12q"] >= 6) & (ev_df["cur_pm_hold"] < 6) & (ev_df["pm_drop_from_peak"] >= 0.50)).astype(float)
    f_vals["S3NW_21"] = np.where(ev_df["peak_pm_12q"] >= 6, ev_df["pm_readd_after_clear"].astype(float), np.nan)
    f_vals["S3NW_22"] = np.where((ev_df["peak_pm_12q"] >= 6) & (ev_df["cur_pm_hold"] > 0) & (ev_df["cur_pm_hold"] < 6), ev_df["cur_new_or_heavy_ratio"], np.nan)
    f_vals["S3NW_23"] = np.where((ev_df["peak_pm_12q"] >= 6) & (ev_df["pm_drop_from_peak"] >= 0.50), np.clip(ev_df["avg_wt_qoq_chg"], -5.0, 5.0), np.nan)
    f_vals["S3NW_24"] = ev_df["neg_wt_streak_exhausted"].astype(float)

    # Family 4: second_curve_inflection (S3NW_25..S3NW_32)
    f_vals["S3NW_25"] = np.clip(ev_df["gm_q_qoq"], -0.20, 0.20)
    f_vals["S3NW_26"] = np.clip(ev_df["gm_vs_4q"], -0.25, 0.25)
    f_vals["S3NW_27"] = np.clip(ev_df["rev_q_accel"], -1.50, 1.50)
    f_vals["S3NW_28"] = -np.clip(ev_df["inv_rev_scis"], -2.0, 2.0)
    f_vals["S3NW_29"] = np.clip(ev_df["clr_yoy"], -0.50, 0.50)
    f_vals["S3NW_30"] = np.clip(ev_df["cip_fa_yoy"], -1.0, 2.0)
    f_vals["S3NW_31"] = np.clip(ev_df["mo_new_sh"] + np.nan_to_num(ev_df["mo_sec_chg"], nan=0.0), -0.5, 1.0)
    f_vals["S3NW_32"] = np.clip(ev_df["mo_hi_gm_chg"], -0.5, 0.5)

    # Family 5: dead_cat_filter (S3NW_33..S3NW_40)
    f_vals["S3NW_33"] = (ev_df["former_leader"] & (ev_df["dd_2y_peak_trough"] >= 0.50)).astype(float)
    f_vals["S3NW_34"] = (ev_df["former_leader"] & (ev_df["cur_pm_hold"] == 0) & (~ev_df["gate_c_fund"])).astype(float)
    f_vals["S3NW_35"] = (ev_df["former_leader"] & (ev_df["dd_2y_peak_trough"] >= 0.40) & ((ev_df["cur_pm_hold"] >= 6) | (ev_df["pm_drop_from_peak"] < 0.50)) & (~ev_df["gate_c_fund"])).astype(float)
    f_vals["S3NW_36"] = (ev_df["former_leader"] & (ev_df["gm_q_qoq"] < 0) & (ev_df["rev_q_accel"] < 0) & (ev_df["inv_rev_scis"] > 0.10)).astype(float)
    f_vals["S3NW_37"] = (ev_df["former_leader"] & ev_df["preann_neg_90d"]).astype(float)
    f_vals["S3NW_38"] = (ev_df["archetype"] == "A2_Old_Leader_Wave2").astype(float)

    def zscore_s3(arr: np.ndarray) -> np.ndarray:
        s3m = ev_df["in_s3_60d"].to_numpy(bool) & np.isfinite(arr)
        if np.sum(s3m) < 20:
            return np.zeros_like(arr)
        mu = float(np.mean(arr[s3m]))
        sd = max(float(np.std(arr[s3m])), 1e-6)
        return np.clip((np.nan_to_num(arr, nan=mu) - mu) / sd, -3.0, 3.0)

    f_vals["S3NW_39"] = (
        zscore_s3(f_vals["S3NW_10"])
        + zscore_s3(np.nan_to_num(f_vals["S3NW_23"], nan=0.0))
        + zscore_s3(f_vals["S3NW_25"])
        + zscore_s3(f_vals["S3NW_27"])
        + zscore_s3(f_vals["S3NW_28"])
    ) / 5.0

    # S3NW_40: Dual-Track Optimal Gate (Stealth NewFace w/ fund gate OR Refined Healthy Wave-2 Re-Ignition)
    f_vals["S3NW_40"] = (
        ((ev_df["archetype"] == "A1_True_New_Face") & (ev_df["cur_pm_hold"] >= 1) & ev_df["gate_c_fund"])
        | (
            ev_df["former_leader"]
            & (ev_df["dd_2y_peak_trough"] < 0.45)
            & (ev_df["cur_pm_hold"] >= 1) & (ev_df["cur_pm_hold"] <= 5)
            & ((ev_df["avg_wt_qoq_chg"] > 0) | (ev_df["pm_readd_after_clear"] > 0))
            & ev_df["gate_c_fund"]
        )
    ).astype(float)

    factor_dirs = {f"S3NW_{k:02d}": (-1 if 33 <= k <= 37 else 1) for k in range(1, 41)}
    s3_mask = ev_df["in_s3_60d"].to_numpy(bool)
    mf_union = ev_df["in_matched_win"].to_numpy(bool) | ev_df["in_matched_fake"].to_numpy(bool)
    y_mf = ev_df["in_matched_win"].to_numpy(np.int8)[mf_union]

    factor_eval = {}
    for fid in sorted(f_vals.keys()):
        raw_v = f_vals[fid].to_numpy(np.float64) if hasattr(f_vals[fid], "to_numpy") else np.asarray(f_vals[fid], dtype=np.float64)
        d_sign = factor_dirs[fid]
        sub_idx = np.flatnonzero(s3_mask & np.isfinite(raw_v))
        n_val = len(sub_idx)
        cov = round(n_val / max(int(s3_mask.sum()), 1), 4)
        vals = raw_v[sub_idx]
        is_binary = len(np.unique(vals)) <= 2
        res_f = {"n_valid": int(n_val), "coverage_s3": cov, "is_binary": is_binary}
        for H in (60, 120):
            ex3 = ev_df[f"ex300_{H}d"].to_numpy(np.float64)[sub_idx]
            exew = ev_df[f"exew_{H}d"].to_numpy(np.float64)[sub_idx]
            ret_h = ev_df[f"ret_{H}d"].to_numpy(np.float64)[sub_idx]
            mp_h = ev_df[f"min_path_{H}d"].to_numpy(np.float64)[sub_idx]
            ok_h = np.isfinite(ex3) & np.isfinite(ret_h)
            if np.sum(ok_h) < 30:
                res_f[f"h{H}d"] = {"n": int(np.sum(ok_h))}
                continue
            vh, e3h, ewh, mph = vals[ok_h], ex3[ok_h], exew[ok_h], mp_h[ok_h]
            ic3 = float(spearmanr(vh, e3h).statistic) if len(np.unique(vh)) > 1 else 0.0
            icew = float(spearmanr(vh, ewh).statistic) if len(np.unique(vh)) > 1 else 0.0
            if is_binary:
                hi_m, lo_m = vh > 0.5, vh <= 0.5
            else:
                q80, q20 = np.percentile(vh, 80), np.percentile(vh, 20)
                hi_m, lo_m = vh >= q80, vh <= q20
            if np.sum(hi_m) >= 5 and np.sum(lo_m) >= 5:
                spread_ex3 = float(np.mean(e3h[hi_m]) - np.mean(e3h[lo_m]))
                spread_exew = float(np.mean(ewh[hi_m]) - np.mean(ewh[lo_m]))
                wr_hi = float(np.mean(e3h[hi_m] > 0))
                wr_lo = float(np.mean(e3h[lo_m] > 0))
                cr_hi = float(np.mean(mph[hi_m] <= -0.20))
                cr_lo = float(np.mean(mph[lo_m] <= -0.20))
                res_f[f"h{H}d"] = {
                    "n": int(len(vh)),
                    "n_hi": int(np.sum(hi_m)),
                    "n_lo": int(np.sum(lo_m)),
                    "ic_ex300": round(ic3, 4),
                    "ic_exew": round(icew, 4),
                    "hi_minus_lo_ex300": round(spread_ex3, 4),
                    "hi_minus_lo_exew": round(spread_exew, 4),
                    "wr_ex300_hi": round(wr_hi, 4),
                    "wr_ex300_lo": round(wr_lo, 4),
                    "wr_lift_pp": round(wr_hi - wr_lo, 4),
                    "crash20_hi": round(cr_hi, 4),
                    "crash20_lo": round(cr_lo, 4),
                    "crash20_diff_pp": round(cr_hi - cr_lo, 4),
                }
            else:
                res_f[f"h{H}d"] = {"n": int(len(vh)), "ic_ex300": round(ic3, 4), "ic_exew": round(icew, 4)}
        res_f["matched_winners_vs_fakes_auroc"] = auroc_fast(y_mf, raw_v[mf_union] * d_sign)
        factor_eval[fid] = res_f

    out_stats = {
        "metadata": {
            "deliverable": "Wave12_Task12A_S3_NewFace_vs_Wave2_Empirical_Stats",
            "train_window": "2016-01-01 to 2024-12-31",
            "max_ignition_date_60d": dates[t_max_ign],
            "max_ignition_date_120d": dates[n_t - 122],
            "execution_convention": "EOD T signal -> T+1 adj_open execution, 30 bps round-trip friction (15 bps per side); every H satisfies entry_idx + H <= 2024-12-31",
            "pit_guards": [
                "ZERO akshare / yfinance",
                "a_delisted_daily + a_daily merged (zero survivorship bias), isST == 0, cum_tdays >= 120, unbuyable T+1 limit-up excluded",
                "prev_year_top50_pit ONLY on pit_avail_date <= T",
                "a_three_statements_pit YTD de-accumulated to single-quarter _q on NOTICE_DATE <= T",
                "a_concept_business_pit strictly MAINOP_PRODUCT_PIT, mainop_type == 2, notice_date_imputed == 0, >=2 prior periods, pit_avail_date <= T; BANNED last_seen_date/total_appear_days/is_emerging_year_add",
                "sw_2021_pit_clean strictly start_date <= T <= end_date",
                "100% sector-agnostic, ZERO D8 sell-side ratings or target prices",
            ],
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t_wall0, 2),
        },
        "cohort_summary": {
            "n_winners_unfiltered_wave8_11": len(winners_buy_unfilt),
            "n_winners_buy_cum120": len(winners_buy),
            "n_s3_60d_unfiltered": len(s3_60d_buy_unfilt),
            "n_s3_60d_cum120": len(s3_60d_buy),
            "n_s3_60d_h60d_valid": int(s3_df["ret_60d"].notna().sum()),
            "n_s3_60d_h120d_valid": int(s3_df["ret_120d"].notna().sum()),
            "n_wave8_dna_s3_60d": len(w8_df),
            "n_matched_winners": len(matched_win_set),
            "n_matched_fakes": len(matched_fake_set),
        },
        "top30_crowd_pool_audit": crowd_audit,
        "archetype_decomposition": archetype_stats,
        "winners_cross_era_archetype_shares": win_era_shares,
        "wave2_vs_deadcat_sensitivity_grids": {
            "former_leaders_n": int(len(fl_df)),
            "grid_dd_x_pm_clearing": grid_dd_pm,
            "grid_dd_bands_anatomy": grid_dd_bands,
            "grid_pm_clearing_and_reentry": grid_pm_reentry,
            "grid_clearing_duration": grid_duration,
            "grid_fundamental_inflection": grid_fund_type,
            "refined_wave2_vs_deadcat": refined_comp,
        },
        "wave8_11_interactions": {
            "archetype_x_pos120_amt20": interaction_stats,
            "archetype_x_exit_architecture": exit_interact,
        },
        "sector_agnostic_cluster_audit": cluster_audit,
        "factors_40_empirical": factor_eval,
    }

    out_path = OUT_DIR / "s3_newface_stats.json"
    out_path.write_text(json.dumps(out_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[DONE] Wrote {out_path} | Peak RSS={rss_mb():.1f} MB | Elapsed={time.time() - t_wall0:.1f}s")


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="w12a_mm_"))
    try:
        run_all(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
