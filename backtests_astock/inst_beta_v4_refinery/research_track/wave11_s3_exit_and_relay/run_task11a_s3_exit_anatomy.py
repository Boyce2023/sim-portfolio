#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 11 Task 11A: Strategy-3 Exit & Trend-Capture Empirical Simulation (2016-2024 PIT)
Hard constraints:
- ZERO akshare, ZERO yfinance
- All SQLite connections strictly mode=ro (uri=True)
- Peak RSS < 2.0 GB (OMP_NUM_THREADS=1, streaming Arrow batches, disk-backed memmap float32 arrays)
- Strictly PIT <= 2024-12-31, EOD T signal -> T+1 adj_open execution, 30 bps round-trip friction
- ZERO D8 sell-side ratings or target prices
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import re
import resource
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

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
PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave11_s3_exit_and_relay"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUT_DIR / "log_task11a_s3_exit.log"

RX_EUPH = re.compile(
    r"翻倍|起飞|主升|满仓|涨停|发财|暴涨|连板|龙头|十倍|牛市|梭哈|爆发|大肉|吃肉|冲锋|新高|必涨|稳了|加仓|抢筹|妖股|板了|牛股|大涨"
)

EM_TO_SW2 = {
    "电子元件": "元件", "输配电气": "电网设备", "券商信托": "证券Ⅱ", "通讯行业": "通信设备",
    "化纤行业": "化学纤维", "水泥建材": "水泥", "汽车整车": "乘用车", "医药制造": "化学制药",
    "中药": "中药Ⅱ", "证券": "证券Ⅱ", "保险": "保险Ⅱ", "燃气": "燃气Ⅱ",
    "互联网服务": "IT服务Ⅱ", "文化传媒": "数字媒体", "旅游酒店": "旅游及景区", "物流行业": "物流",
    "交运物流": "物流", "商业百货": "一般零售", "电源设备": "其他电源设备Ⅱ", "电力行业": "电力",
    "煤炭行业": "煤炭开采", "石油行业": "炼化及贸易", "工程建设": "基础建设", "家用轻工": "家居用品",
    "医疗行业": "医疗器械", "环保行业": "环境治理", "航天航空": "航空装备Ⅱ", "文教休闲": "文娱用品",
    "珠宝首饰": "饰品", "化工行业": "化学制品", "汽车行业": "汽车零部件", "机械行业": "通用设备",
    "房地产": "房地产开发", "公用事业": "电力", "美容护理": "个护用品", "材料行业": "非金属材料Ⅱ",
    "有色金属": "工业金属", "食品饮料": "食品加工", "玻璃陶瓷": "玻璃玻纤", "船舶制造": "航海装备Ⅱ",
    "钢铁行业": "普钢", "贵金属": "贵金属", "农牧饲渔": "养殖业", "软件服务": "软件开发",
    "装修装饰": "装修装饰Ⅱ", "多元金融": "多元金融", "造纸印刷": "造纸", "纺织服装": "服装家纺",
    "家电行业": "白色家电", "专用设备": "专用设备", "医疗器械": "医疗器械", "酿酒行业": "白酒Ⅱ",
    "安防设备": "计算机设备", "仪器仪表": "通用设备", "银行Ⅱ": "银行",
}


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
    chunk = 500
    for s0 in range(0, n_s, chunk):
        s1 = min(n_s, s0 + chunk)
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
    n_s, n_t = arr.shape
    chunk = 500
    for s0 in range(0, n_s, chunk):
        s1 = min(n_s, s0 + chunk)
        df = pd.DataFrame(arr[s0:s1].T)
        out[s0:s1] = df.rolling(win, min_periods=min_p).max().to_numpy(dtype=np.float32).T


def pct_stats(arr: list[float] | np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 4),
        "p10": round(float(np.percentile(a, 10)), 4),
        "p25": round(float(np.percentile(a, 25)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p75": round(float(np.percentile(a, 75)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
    }


def run_all(tmp_dir: Path) -> None:
    LOG_FILE.write_text("", encoding="utf-8")
    t_wall0 = time.time()
    log("Starting Wave 11 Task 11A: Strategy-3 Exit & Trend-Capture Simulation (2016-2024 PIT)...")

    t_lo = pd.Timestamp("2015-06-01")
    t_hi = pd.Timestamp("2024-12-31")

    # 1. Discover dates & tickers
    date_set, ticker_set = set(), set()
    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for b in pf.iter_batches(batch_size=60_000, columns=["date", "ticker"]):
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
    t_max_ign = n_t - 91
    log(f"Grid: n_s={n_s}, n_t={n_t}, t_2016={dates[t_2016]}, t_max_ign={dates[t_max_ign]}, d_end={dates[-1]}")

    # 2. Memmap-backed Pass A & B
    raw_o = mk_mm(tmp_dir, "raw_o", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_h = mk_mm(tmp_dir, "raw_h", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_l = mk_mm(tmp_dir, "raw_l", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_c = mk_mm(tmp_dir, "raw_c", (n_s, n_t), np.float32, np.float32(np.nan))
    adj_o = mk_mm(tmp_dir, "adj_o", (n_s, n_t), np.float32, np.float32(np.nan))
    adj_c = mk_mm(tmp_dir, "adj_c", (n_s, n_t), np.float32, np.float32(np.nan))
    amt = mk_mm(tmp_dir, "amt", (n_s, n_t), np.float32, np.float32(np.nan))
    turn = mk_mm(tmp_dir, "turn", (n_s, n_t), np.float32, np.float32(np.nan))

    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for b in pf.iter_batches(
            batch_size=50_000,
            columns=["date", "ticker", "open", "high", "low", "close", "amount", "turn", "qfq_factor"],
        ):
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
            raw_o[si, ti] = ro
            raw_h[si, ti] = sub["high"].to_numpy(np.float32)
            raw_l[si, ti] = sub["low"].to_numpy(np.float32)
            raw_c[si, ti] = rc
            ok_q = np.isfinite(qf) & (qf > 0)
            adj_o[si, ti] = np.where(ok_q, ro / qf, np.float32(np.nan))
            adj_c[si, ti] = np.where(ok_q, rc / qf, np.float32(np.nan))
            amt[si, ti] = sub["amount"].to_numpy(np.float32)
            turn[si, ti] = sub["turn"].to_numpy(np.float32)
        del pf
        gc.collect()

    valid = mk_mm(tmp_dir, "valid", (n_s, n_t), bool, False)
    valid[:] = np.isfinite(adj_c) & (adj_c > 0) & np.isfinite(amt) & (amt > 0)

    is_star = np.array([tk[:3] in ("688", "689") for tk in tickers], dtype=bool)
    is_chinext = np.array([tk[:3] in ("300", "301", "302") for tk in tickers], dtype=bool)
    cn20_t = int(np.searchsorted(dates_arr, "2020-08-24", side="left"))

    zt = np.zeros((n_s, n_t), dtype=bool)
    unbuyable_up = mk_mm(tmp_dir, "unbuyable_up", (n_s, n_t), bool, False)
    unbuyable_dn = mk_mm(tmp_dir, "unbuyable_dn", (n_s, n_t), bool, False)
    for t in range(1, n_t):
        is20 = is_star | (is_chinext & (t >= cn20_t))
        thr_up = np.where(is20, 1.195, 1.095)
        thr_dn = np.where(is20, 0.805, 0.905)
        pc = raw_c[:, t - 1]
        ok = (
            np.isfinite(pc) & (pc > 0)
            & np.isfinite(raw_o[:, t]) & np.isfinite(raw_h[:, t])
            & np.isfinite(raw_l[:, t]) & np.isfinite(raw_c[:, t])
        )
        zt[:, t] = ok & (raw_c[:, t] >= raw_h[:, t] * 0.999) & (raw_c[:, t] >= pc * thr_up)
        one_word = ok & (raw_o[:, t] >= raw_h[:, t] * 0.999) & (raw_l[:, t] >= raw_h[:, t] * 0.999)
        unbuyable_up[:, t] = one_word & (raw_o[:, t] >= pc * thr_up)
        unbuyable_dn[:, t] = one_word & (raw_o[:, t] <= pc * thr_dn)

    del raw_o, raw_h, raw_l, raw_c
    for fn_rm in ("raw_o.npy", "raw_h.npy", "raw_l.npy", "raw_c.npy"):
        (tmp_dir / fn_rm).unlink(missing_ok=True)
    gc.collect()

    consec = np.zeros((n_s, n_t), dtype=np.float32)
    for t in range(1, n_t):
        consec[:, t] = np.where(zt[:, t], consec[:, t - 1] + 1.0, 0.0)
    del zt
    max_consec_20 = mk_mm(tmp_dir, "max_consec_20", (n_s, n_t), np.float32, 0.0)
    causal_rolling_max_2d(consec, max_consec_20, 20, 1)
    del consec
    gc.collect()
    log("Price & limit matrices built.")

    # 3. Causal MAs, returns, volume/turnover metrics
    ac_ff = mk_mm(tmp_dir, "ac_ff", (n_s, n_t), np.float32, np.float32(np.nan))
    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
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

    ret_1d = mk_mm(tmp_dir, "ret_1d", (n_s, n_t), np.float32, np.float32(np.nan))
    ret_20d = mk_mm(tmp_dir, "ret_20d", (n_s, n_t), np.float32, np.float32(np.nan))
    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
        v_s = valid[s0:s1]
        ret_1d[s0:s1, 1:] = np.where(
            v_s[:, 1:] & np.isfinite(ac_ff[s0:s1, :-1]),
            adj_c[s0:s1, 1:] / ac_ff[s0:s1, :-1] - 1.0,
            np.float32(np.nan),
        )
        ret_20d[s0:s1, 20:] = np.where(
            v_s[:, 20:] & np.isfinite(ac_ff[s0:s1, :-20]),
            adj_c[s0:s1, 20:] / ac_ff[s0:s1, :-20] - 1.0,
            np.float32(np.nan),
        )

    amt20_yi = mk_mm(tmp_dir, "amt20_yi", (n_s, n_t), np.float32, np.float32(np.nan))
    amt_ratio_20d = mk_mm(tmp_dir, "amt_ratio_20d", (n_s, n_t), np.float32, np.float32(np.nan))
    causal_rolling_mean_2d(amt, valid & (amt > 0), amt20_yi, 20, 15)
    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
        amt20_yi[s0:s1] /= np.float32(1e8)
        lag20 = amt20_yi[s0:s1, :-1]
        amt_y = amt[s0:s1, 1:] / np.float32(1e8)
        amt_ratio_20d[s0:s1, 1:] = np.where(
            valid[s0:s1, 1:] & np.isfinite(lag20) & (lag20 > 0),
            amt_y / lag20,
            np.float32(np.nan),
        )
    del amt
    (tmp_dir / "amt.npy").unlink(missing_ok=True)

    turn_5d = mk_mm(tmp_dir, "turn_5d", (n_s, n_t), np.float32, np.float32(np.nan))
    turn_max20 = mk_mm(tmp_dir, "turn_max20", (n_s, n_t), np.float32, np.float32(np.nan))
    causal_rolling_mean_2d(turn, valid & np.isfinite(turn), turn_5d, 5, 3)
    causal_rolling_max_2d(np.where(valid, turn, np.float32(np.nan)), turn_max20, 20, 5)
    gc.collect()
    log("Technical MAs & volume ratios built.")

    # 4. Valuation & isST
    isst = mk_mm(tmp_dir, "isst", (n_s, n_t), np.int8, 0)
    fmv = mk_mm(tmp_dir, "fmv", (n_s, n_t), np.float32, np.float32(np.nan))
    tmv = mk_mm(tmp_dir, "tmv", (n_s, n_t), np.float32, np.float32(np.nan))
    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for b in pf.iter_batches(batch_size=60_000, columns=["date", "code", "float_mv_yi", "total_mv_yi", "isST"]):
        df = b.to_pandas()
        df["d"] = df["date"].astype(str).str[:10]
        df = df[(df["d"] >= "2015-06-01") & (df["d"] <= "2024-12-31")]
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
    log("Valuation & isST loaded.")

    # 5. Causal SW2 mapping
    sw_df = pd.read_parquet(SW_PARQ, columns=["code", "industry_code", "sw1", "sw2", "start_date", "end_date"])
    sw_df["s"] = sw_df["code"].astype(str).str.zfill(6).map(c2s).fillna(-1).astype(np.int32)
    sw_df = sw_df[sw_df["s"] >= 0].copy()
    sw_df["sd"] = sw_df["start_date"].astype(str).str[:10]
    sw_df["ed"] = sw_df["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_df["sw2_code4"] = sw_df["industry_code"].astype(str).str[:4]
    sw2_names = sorted(sw_df["sw2"].dropna().unique().tolist())
    sw2_to_id = {name: i for i, name in enumerate(sw2_names)}
    sw2_id_mat = mk_mm(tmp_dir, "sw2_id_mat", (n_s, n_t), np.int16, -1)
    sw2_c4_mat = mk_mm(tmp_dir, "sw2_c4_mat", (n_s, n_t), np.int32, -1)
    is_tmt_mat = mk_mm(tmp_dir, "is_tmt_mat", (n_s, n_t), bool, False)
    c4_list = sorted(sw_df["sw2_code4"].dropna().unique().tolist())
    c4_to_id = {c: i for i, c in enumerate(c4_list)}
    sw_df["sw2_id"] = sw_df["sw2"].map(sw2_to_id).fillna(-1).astype(np.int16)
    sw_df["c4_id"] = sw_df["sw2_code4"].map(c4_to_id).fillna(-1).astype(np.int32)
    sw_df["is_tmt"] = sw_df["sw1"].isin(["电子", "通信", "计算机", "传媒"])
    sw_df = sw_df.sort_values(["s", "sd"]).reset_index(drop=True)
    for r in sw_df.itertuples(index=False):
        t0_sw = int(np.searchsorted(dates_arr, r.sd, side="left"))
        t1_sw = int(np.searchsorted(dates_arr, r.ed, side="right"))
        if t1_sw > t0_sw and t0_sw < n_t:
            t1_sw = min(t1_sw, n_t)
            sw2_id_mat[r.s, t0_sw:t1_sw] = r.sw2_id
            sw2_c4_mat[r.s, t0_sw:t1_sw] = r.c4_id
            is_tmt_mat[r.s, t0_sw:t1_sw] = bool(r.is_tmt)
    del sw_df
    gc.collect()
    log(f"Causal SW2 intervals mapped ({len(sw2_names)} SW2 names).")

    # 6. Reconstruct Wave 8 S3 Winner Cohort & Full S3 Breakout Pool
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

    del fmv, tmv, max_consec_20, high60, amt20_yi, ret_20d, isst
    for fn_rm in ("fmv.npy", "tmv.npy", "max_consec_20.npy", "high60.npy", "amt20_yi.npy", "ret_20d.npy", "isst.npy"):
        (tmp_dir / fn_rm).unlink(missing_ok=True)
    gc.collect()

    win_raw = brk & (max_ret_40_90 >= 0.80)
    winners_all = []
    for s in range(n_s):
        ts = np.flatnonzero(win_raw[s, t_2016 : t_max_ign + 1]) + t_2016
        last_t = -999
        for t in ts:
            if t - last_t >= 60:
                winners_all.append((s, int(t)))
                last_t = int(t)

    fake_raw = brk & (max_ret_40_90 < 0.15)
    fake_by_c4_t = {}
    fs_idx, ft_idx = np.nonzero(fake_raw[:, t_2016 : t_max_ign + 1])
    ft_idx = ft_idx + t_2016
    for s, t in zip(fs_idx, ft_idx):
        c4 = int(sw2_c4_mat[s, t])
        if c4 >= 0:
            fake_by_c4_t.setdefault((c4, int(t)), []).append(int(s))
    matched_winners = 0
    matched_fakes = set()
    for s, t in winners_all:
        c4 = int(sw2_c4_mat[s, t])
        if c4 < 0:
            continue
        cand_f = []
        for dt in range(-5, 6):
            for fs in fake_by_c4_t.get((c4, t + dt), []):
                if fs != s:
                    cand_f.append((fs, t + dt))
        if cand_f:
            matched_winners += 1
            for cf in cand_f[:3]:
                matched_fakes.add(cf)

    s3_pool_60d, s3_pool_20d = [], []
    for s in range(n_s):
        ts = np.flatnonzero(brk[s, t_2016 : t_max_ign + 1]) + t_2016
        l60, l20 = -999, -999
        for t in ts:
            ti = int(t)
            if ti - l60 >= 60:
                s3_pool_60d.append((s, ti))
                l60 = ti
            if ti - l20 >= 20:
                s3_pool_20d.append((s, ti))
                l20 = ti

    def is_buyable_t1(s: int, t0: int) -> bool:
        t1 = t0 + 1
        if t1 >= n_t:
            return False
        return bool(valid[s, t1] and np.isfinite(adj_o[s, t1]) and (adj_o[s, t1] > 0) and (not unbuyable_up[s, t1]))

    winners_buy = [(s, t) for s, t in winners_all if is_buyable_t1(s, t)]
    s3_60d_buy = [(s, t) for s, t in s3_pool_60d if is_buyable_t1(s, t)]
    s3_20d_buy = [(s, t) for s, t in s3_pool_20d if is_buyable_t1(s, t)]

    del win_raw, fake_raw, fake_by_c4_t, brk, max_ret_40_90, sw2_c4_mat, unbuyable_up
    (tmp_dir / "sw2_c4_mat.npy").unlink(missing_ok=True)
    (tmp_dir / "unbuyable_up.npy").unlink(missing_ok=True)
    gc.collect()
    log(
        f"Cohort: winners_all={len(winners_all)} (buyable={len(winners_buy)}), "
        f"matched_win={matched_winners}, matched_fakes={len(matched_fakes)}, "
        f"s3_60d={len(s3_pool_60d)} (buy={len(s3_60d_buy)}), s3_20d={len(s3_pool_20d)} (buy={len(s3_20d_buy)})"
    )

    # 7. Auxiliary PIT Signals (memmap-backed)
    log("Loading 3-statements PIT (single-quarter _q on NOTICE_DATE <= T)...")
    inv_rev_scis = mk_mm(tmp_dir, "inv_rev_scis", (n_s, n_t), np.float32, np.float32(np.nan))
    gm_q_qoq = mk_mm(tmp_dir, "gm_q_qoq", (n_s, n_t), np.float32, np.float32(np.nan))
    rev_q_yoy_mat = mk_mm(tmp_dir, "rev_q_yoy_mat", (n_s, n_t), np.float32, np.float32(np.nan))
    np_q_yoy_mat = mk_mm(tmp_dir, "np_q_yoy_mat", (n_s, n_t), np.float32, np.float32(np.nan))
    stmt_new_flag = mk_mm(tmp_dir, "stmt_new_flag", (n_s, n_t), bool, False)

    f3 = pd.read_parquet(
        DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "OPERATE_INCOME", "OPERATE_COST", "INVENTORY", "PARENT_NETPROFIT"],
    )
    f3["ntc"] = pd.to_datetime(f3["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    f3 = f3[f3["ntc"] <= "2024-12-31"].copy()
    f3["s"] = f3["code"].astype(str).str.zfill(6).map(c2s).fillna(-1).astype(np.int32)
    f3 = f3[f3["s"] >= 0].copy()
    f3["rdate"] = f3["report_date"].astype(str).str[:10]
    f3["fyear"] = f3["rdate"].str[:4].astype(np.int32)
    f3["q_mo"] = f3["rdate"].str[5:7]
    f3["q_idx"] = f3["fyear"] * 4 + f3["q_mo"].map({"03": 0, "06": 1, "09": 2, "12": 3}).fillna(-1).astype(np.int32)
    f3 = f3[f3["q_idx"] >= 0].sort_values(["s", "ntc", "q_idx"]).reset_index(drop=True)

    s_arr = f3["s"].to_numpy(np.int32)
    ti_arr = np.searchsorted(dates_arr, f3["ntc"].to_numpy("<U10"), side="left").astype(np.int32)
    qi_arr = f3["q_idx"].to_numpy(np.int32)
    qm_arr = f3["q_mo"].to_numpy("<U2")
    rev_arr = pd.to_numeric(f3["OPERATE_INCOME"], errors="coerce").to_numpy(np.float64)
    cst_arr = pd.to_numeric(f3["OPERATE_COST"], errors="coerce").to_numpy(np.float64)
    inv_arr = pd.to_numeric(f3["INVENTORY"], errors="coerce").to_numpy(np.float64)
    np_arr = pd.to_numeric(f3["PARENT_NETPROFIT"], errors="coerce").to_numpy(np.float64)
    del f3
    gc.collect()

    brk_f3 = np.flatnonzero(s_arr[1:] != s_arr[:-1]) + 1
    starts = np.concatenate(([0], brk_f3))
    ends = np.concatenate((brk_f3, [len(s_arr)]))

    for a, b in zip(starts, ends):
        sv = int(s_arr[a])
        ytd_r, ytd_c, ytd_np = {}, {}, {}
        rq_map, gmq_map, inv_map, npq_map = {}, {}, {}, {}
        ev_list = []
        for p in range(a, b):
            tv = int(ti_arr[p])
            qi = int(qi_arr[p])
            qm = str(qm_arr[p])
            rv, cs, iv, npv = rev_arr[p], cst_arr[p], inv_arr[p], np_arr[p]
            if np.isfinite(rv):
                ytd_r[qi] = rv
            if np.isfinite(cs):
                ytd_c[qi] = cs
            if np.isfinite(npv):
                ytd_np[qi] = npv
            if np.isfinite(iv):
                inv_map[qi] = iv

            if qm == "03":
                rq, cq, npq = rv, cs, npv
            else:
                rq = (rv - ytd_r[qi - 1]) if (qi - 1 in ytd_r and np.isfinite(rv)) else np.nan
                cq = (cs - ytd_c[qi - 1]) if (qi - 1 in ytd_c and np.isfinite(cs)) else np.nan
                npq = (npv - ytd_np[qi - 1]) if (qi - 1 in ytd_np and np.isfinite(npv)) else np.nan

            if np.isfinite(rq) and rq > 1e4:
                rq_map[qi] = rq
            if np.isfinite(npq):
                npq_map[qi] = npq

            gmq = ((rq - cq) / rq) if (np.isfinite(rq) and np.isfinite(cq) and rq > 1e4) else np.nan
            if np.isfinite(gmq):
                gmq_map[qi] = gmq

            gm_qoq_v = (gmq - gmq_map[qi - 1]) if (np.isfinite(gmq) and (qi - 1 in gmq_map)) else np.nan
            rev_yoy_v = (rq / rq_map[qi - 4] - 1.0) if (np.isfinite(rq) and (qi - 4 in rq_map) and rq_map[qi - 4] > 1e5) else np.nan
            inv_yoy_v = (iv / inv_map[qi - 4] - 1.0) if (np.isfinite(iv) and (qi - 4 in inv_map) and inv_map[qi - 4] > 1e5) else np.nan
            scis_v = (inv_yoy_v - rev_yoy_v) if (np.isfinite(inv_yoy_v) and np.isfinite(rev_yoy_v)) else np.nan
            np_yoy_v = (npq / abs(npq_map[qi - 4]) - (1.0 if npq_map[qi - 4] > 0 else -1.0)) if (np.isfinite(npq) and (qi - 4 in npq_map) and abs(npq_map[qi - 4]) > 1e5) else np.nan

            if tv < n_t:
                ev_list.append((tv, scis_v, gm_qoq_v, np_yoy_v, rev_yoy_v))
                stmt_new_flag[sv, tv] = True

        for k, (t_start_k, scv, gmv, npy, rvy) in enumerate(ev_list):
            t_end_k = ev_list[k + 1][0] if (k + 1 < len(ev_list)) else n_t
            if t_end_k > t_start_k:
                if np.isfinite(scv):
                    inv_rev_scis[sv, t_start_k:t_end_k] = np.float32(scv)
                if np.isfinite(gmv):
                    gm_q_qoq[sv, t_start_k:t_end_k] = np.float32(gmv)
                if np.isfinite(npy):
                    np_q_yoy_mat[sv, t_start_k:t_end_k] = np.float32(npy)
                if np.isfinite(rvy):
                    rev_q_yoy_mat[sv, t_start_k:t_end_k] = np.float32(rvy)

    del s_arr, ti_arr, qi_arr, qm_arr, rev_arr, cst_arr, inv_arr, np_arr, brk_f3, starts, ends
    gc.collect()

    log("Loading earnings preannounce PIT...")
    preann_decel_15 = mk_mm(tmp_dir, "preann_decel_15", (n_s, n_t), bool, False)
    pa_df = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["ticker", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "IS_LATEST"],
    )
    pa_df = pa_df[pa_df["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
    pa_df["ntc"] = pd.to_datetime(pa_df["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pa_df = pa_df[pa_df["ntc"] <= "2024-12-31"].copy()
    pa_df["s"] = pa_df["ticker"].astype(str).str[:6].map(c2s).fillna(-1).astype(np.int32)
    pa_df = pa_df[pa_df["s"] >= 0].copy()
    pa_df["amp_mid"] = 0.5 * (
        pd.to_numeric(pa_df["ADD_AMP_LOWER"], errors="coerce").fillna(pd.to_numeric(pa_df["ADD_AMP_UPPER"], errors="coerce"))
        + pd.to_numeric(pa_df["ADD_AMP_UPPER"], errors="coerce").fillna(pd.to_numeric(pa_df["ADD_AMP_LOWER"], errors="coerce"))
    )
    pa_df = pa_df.sort_values(["s", "ntc", "REPORT_DATE", "IS_LATEST"]).drop_duplicates(["s", "REPORT_DATE", "ntc"], keep="last")
    pa_df["ti"] = np.searchsorted(dates_arr, pa_df["ntc"].to_numpy("<U10"), side="left").astype(np.int32)
    neg_types = {"预减", "首亏", "增亏", "略减", "续亏"}
    prev_amp_by_s = {}
    for r in pa_df.itertuples(index=False):
        ti = int(r.ti)
        sv = int(r.s)
        if ti >= n_t:
            continue
        is_neg_t = str(r.PREDICT_TYPE) in neg_types
        amp = float(r.amp_mid) if (r.amp_mid is not None and np.isfinite(r.amp_mid)) else np.nan
        ref_g = prev_amp_by_s.get(sv, np.nan)
        if not np.isfinite(ref_g) and np.isfinite(np_q_yoy_mat[sv, ti]):
            ref_g = float(np_q_yoy_mat[sv, ti]) * 100.0
        decel = (np.isfinite(amp) and np.isfinite(ref_g) and ((ref_g - amp) > 15.0))
        if is_neg_t or decel:
            preann_decel_15[sv, ti : min(n_t, ti + 10)] = True
        if np.isfinite(amp):
            prev_amp_by_s[sv] = amp
    del pa_df, np_q_yoy_mat
    (tmp_dir / "np_q_yoy_mat.npy").unlink(missing_ok=True)
    gc.collect()

    log("Loading Top-50 PM PIT...")
    pm_n_hold = mk_mm(tmp_dir, "pm_n_hold", (n_s, n_t), np.int16, 0)
    pm_wt_chg = mk_mm(tmp_dir, "pm_wt_chg", (n_s, n_t), np.float32, 0.0)
    pm = pd.read_parquet(
        PM_PARQ,
        columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "sum_weight_chg_pp"],
    )
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    pm = pm[pm["avail"] <= "2024-12-31"].copy()
    pm["s"] = pm["stock_code"].astype(str).str.zfill(6).map(c2s).fillna(-1).astype(np.int32)
    pm = pm[pm["s"] >= 0].sort_values(["avail", "quarter"]).reset_index(drop=True)
    av_list = sorted(pm["avail"].unique())
    av_tis = [int(np.searchsorted(dates_arr, av, side="left")) for av in av_list]
    for idx_a, (av, s_i) in enumerate(zip(av_list, av_tis)):
        if s_i >= n_t:
            continue
        e_i = min(av_tis[idx_a + 1] if (idx_a + 1 < len(av_tis)) else n_t, n_t)
        if e_i <= s_i:
            continue
        g = pm[pm["avail"] == av]
        ss = g["s"].to_numpy(np.int32)
        pm_n_hold[ss, s_i:e_i] = g["n_top_pm_hold"].fillna(0).to_numpy(np.int16)[:, None]
        pm_wt_chg[ss, s_i:e_i] = g["sum_weight_chg_pp"].fillna(0.0).to_numpy(np.float32)[:, None]
    del pm
    gc.collect()

    log("Loading Industry Reports PIT (2021-2024)...")
    ind = pd.read_parquet(DATA_DIR / "a_industry_reports_5y_pit.parquet", columns=["publish_date", "org_name", "industry_name"])
    ind = ind[ind["org_name"].fillna("").astype(str).str.strip() != "头豹研究院"].copy()
    ind["pd_s"] = ind["publish_date"].astype(str).str[:10]
    ind = ind[ind["pd_s"] <= "2024-12-31"].copy()
    ind["sw2_norm"] = ind["industry_name"].replace(EM_TO_SW2)
    ind = ind[ind["sw2_norm"].isin(sw2_to_id)].copy()
    ind["ti"] = np.searchsorted(dates_arr, ind["pd_s"].to_numpy("<U10"), side="left").astype(np.int32)
    ind = ind[ind["ti"] < n_t].copy()
    ind["sw2_id"] = ind["sw2_norm"].map(sw2_to_id).astype(np.int16)

    sw2_rep_daily = np.zeros((len(sw2_names), n_t), dtype=np.float32)
    for r in ind.groupby(["sw2_id", "ti"]).size().reset_index(name="cnt").itertuples(index=False):
        sw2_rep_daily[int(r.sw2_id), int(r.ti)] = float(r.cnt)
    del ind
    gc.collect()

    cs_rep = np.cumsum(sw2_rep_daily, axis=1)
    rep_30d = np.zeros_like(sw2_rep_daily)
    for t in range(n_t):
        lo = t - 30
        rep_30d[:, t] = cs_rep[:, t] - (cs_rep[:, lo] if lo >= 0 else 0.0)
    tot_30d = np.sum(rep_30d, axis=0)
    sh_30d = np.where(tot_30d[None, :] >= 30.0, rep_30d / np.maximum(tot_30d[None, :], 1.0), np.nan)
    sw2_p95 = np.zeros((len(sw2_names), n_t), dtype=bool)
    t_2021 = int(np.searchsorted(dates_arr, "2021-01-01", side="left"))
    for t in range(max(t_2021, 60), n_t):
        win = sh_30d[:, max(t_2021, t - 249) : t + 1]
        cur = sh_30d[:, t]
        cnt_hist = np.sum(np.isfinite(win), axis=1)
        ok_k = (cnt_hist >= 60) & np.isfinite(cur) & (rep_30d[:, t] >= 3.0)
        if np.any(ok_k):
            p95_val = np.nanpercentile(win[ok_k], 95, axis=1)
            sw2_p95[ok_k, t] = cur[ok_k] >= p95_val
    del sw2_rep_daily, cs_rep, rep_30d, tot_30d, sh_30d

    indrep_p95 = mk_mm(tmp_dir, "indrep_p95", (n_s, n_t), bool, False)
    for t in range(t_2021, n_t):
        sid_t = sw2_id_mat[:, t]
        has_sw = sid_t >= 0
        if np.any(has_sw):
            indrep_p95[has_sw, t] = sw2_p95[sid_t[has_sw], t]
    del sw2_p95, sw2_id_mat
    (tmp_dir / "sw2_id_mat.npy").unlink(missing_ok=True)
    gc.collect()

    log("Loading Xueqiu & Guba PIT (mode=ro, <= T 15:00:00)...")
    xq_d = mk_mm(tmp_dir, "xq_d", (n_s, n_t), np.float32, 0.0)
    gb_d = mk_mm(tmp_dir, "gb_d", (n_s, n_t), np.float32, 0.0)
    gb_e = mk_mm(tmp_dir, "gb_e", (n_s, n_t), np.float32, 0.0)

    con_xq = sqlite3.connect(f"file:{DATA_DIR / 'xueqiu_guba_5y_pit.db'}?mode=ro", uri=True)
    con_xq.execute("PRAGMA cache_size = -4096")
    cur_x = con_xq.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts "
        "WHERE substr(created_time_str,1,10) >= '2015-06-01' AND substr(created_time_str,1,10) <= '2024-12-31'"
    )
    while True:
        xb = cur_x.fetchmany(20000)
        if not xb:
            break
        dp = np.array([str(r[1] or "")[:10] for r in xb], dtype="<U10")
        hp = np.array([str(r[1] or "")[11:19] for r in xb], dtype="<U8")
        il = np.searchsorted(dates_arr, dp, side="left")
        ir = np.searchsorted(dates_arr, dp, side="right")
        ti_x = np.where(hp > "15:00:00", ir, il)
        sx = np.array([c2s.get(str(r[0] or "").strip().zfill(6), -1) for r in xb], dtype=np.int32)
        ok = (ti_x < n_t) & (sx >= 0)
        if np.any(ok):
            np.add.at(xq_d, (sx[ok], ti_x[ok]), 1.0)

    rx_search = RX_EUPH.search
    cur_g = con_xq.execute(
        "SELECT sec_code, pub_time, title FROM guba_posts "
        "WHERE substr(pub_time,1,10) >= '2015-06-01' AND substr(pub_time,1,10) <= '2024-12-31'"
    )
    while True:
        gb = cur_g.fetchmany(25000)
        if not gb:
            break
        dp = np.array([str(r[1] or "")[:10] for r in gb], dtype="<U10")
        hp = np.array([str(r[1] or "")[11:19] for r in gb], dtype="<U8")
        il = np.searchsorted(dates_arr, dp, side="left")
        ir = np.searchsorted(dates_arr, dp, side="right")
        ti_g = np.where(hp > "15:00:00", ir, il)
        sg = np.array([c2s.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
        eug = np.array([bool(rx_search(str(r[2] or ""))) for r in gb], dtype=bool)
        ok = (ti_g < n_t) & (sg >= 0)
        if np.any(ok):
            np.add.at(gb_d, (sg[ok], ti_g[ok]), 1.0)
            oke = ok & eug
            if np.any(oke):
                np.add.at(gb_e, (sg[oke], ti_g[oke]), 1.0)
    con_xq.close()

    xq_cnt_5d = mk_mm(tmp_dir, "xq_cnt_5d", (n_s, n_t), np.int16, 0)
    gb_euph_5d = mk_mm(tmp_dir, "gb_euph_5d", (n_s, n_t), np.float32, 0.0)
    gb_cnt_5d = mk_mm(tmp_dir, "gb_cnt_5d", (n_s, n_t), np.int16, 0)
    for s0 in range(0, n_s, 800):
        s1 = min(n_s, s0 + 800)
        cs_x = np.cumsum(xq_d[s0:s1], axis=1)
        cs_g = np.cumsum(gb_d[s0:s1], axis=1)
        cs_e = np.cumsum(gb_e[s0:s1], axis=1)
        for t in range(n_t):
            lo = t - 5
            x5 = cs_x[:, t] - (cs_x[:, lo] if lo >= 0 else 0.0)
            g5 = cs_g[:, t] - (cs_g[:, lo] if lo >= 0 else 0.0)
            e5 = cs_e[:, t] - (cs_e[:, lo] if lo >= 0 else 0.0)
            xq_cnt_5d[s0:s1, t] = np.clip(np.round(x5), 0, 32000).astype(np.int16)
            gb_cnt_5d[s0:s1, t] = np.clip(np.round(g5), 0, 32000).astype(np.int16)
            gb_euph_5d[s0:s1, t] = np.where(g5 >= 3.0, e5 / np.maximum(g5, 1.0), 0.0).astype(np.float32)

    del xq_d, gb_d, gb_e
    for fn_rm in ("xq_d.npy", "gb_d.npy", "gb_e.npy"):
        (tmp_dir / fn_rm).unlink(missing_ok=True)
    gc.collect()
    log("All auxiliary PIT signals loaded.")

    # =========================================================================
    # STEP 1A: MID-TREND WASHOUT ANATOMY (ON WINNERS)
    # =========================================================================
    log("Step 1A: Computing Mid-Trend Washout Anatomy on Winners...")
    dd_before_peak = []
    days_to_peak_list = []
    peak_ret_list = []

    ma_break_events = {
        k: {"all": [], "shrunk_085": [], "moderate": [], "heavy_dist": []}
        for k in ("MA20", "MA30", "MA60")
    }
    ma_break_events_early60 = {
        k: {"all": [], "shrunk_085": [], "moderate": [], "heavy_dist": []}
        for k in ("MA20", "MA30", "MA60")
    }
    ma_mats = {"MA20": ma20, "MA30": ma30, "MA60": ma60}

    for s, t0 in winners_buy:
        t_ent = t0 + 1
        t_lim = min(t0 + 180, n_t - 1)
        path_c = np.array(ac_ff[s, t_ent : t_lim + 1], dtype=np.float64)
        ent_px = float(adj_o[s, t_ent])
        if not np.isfinite(ent_px) or ent_px <= 0 or not np.any(np.isfinite(path_c)):
            continue
        rel_peak = int(np.nanargmax(path_c))
        peak_t = t_ent + rel_peak
        peak_px = float(path_c[rel_peak])
        days_to_peak_list.append(rel_peak + 1)
        peak_ret_list.append(peak_px / ent_px - 1.0)

        sub_c = path_c[: rel_peak + 1]
        run_max = np.maximum.accumulate(sub_c)
        dds = sub_c / run_max - 1.0
        dd_before_peak.append(float(np.nanmin(dds)))

        full_run_max = np.maximum.accumulate(path_c)
        for ma_name, ma_mat in ma_mats.items():
            last_brk = -999
            for rel_t in range(len(path_c) - 1):
                t_abs = t_ent + rel_t
                if not valid[s, t_abs]:
                    continue
                if t_abs - last_brk < 10:
                    continue
                ma_val = float(ma_mat[s, t_abs])
                c_val = float(adj_c[s, t_abs])
                if not np.isfinite(ma_val) or c_val >= ma_val:
                    continue
                last_brk = t_abs
                rh = float(full_run_max[rel_t])
                fut_max = float(np.nanmax(path_c[rel_t + 1 :]))
                recovered_new_high = bool(fut_max > rh * 1.0001)
                t_ex = t_abs + 1
                fwd_ret60 = np.nan
                if t_ex + 60 < n_t and np.isfinite(adj_o[s, t_ex]) and adj_o[s, t_ex] > 0:
                    fwd_ret60 = float(ac_ff[s, t_ex + 60] / adj_o[s, t_ex] - 1.0)

                ar = float(amt_ratio_20d[s, t_abs]) if np.isfinite(amt_ratio_20d[s, t_abs]) else np.nan
                tr = float(turn[s, t_abs]) if np.isfinite(turn[s, t_abs]) else np.nan
                rec = (recovered_new_high, fwd_ret60)
                ma_break_events[ma_name]["all"].append(rec)
                is_early60 = (rel_t <= 60)
                if is_early60:
                    ma_break_events_early60[ma_name]["all"].append(rec)
                if (np.isfinite(ar) and ar >= 2.0) or (np.isfinite(tr) and tr >= 0.12):
                    ma_break_events[ma_name]["heavy_dist"].append(rec)
                    if is_early60:
                        ma_break_events_early60[ma_name]["heavy_dist"].append(rec)
                elif np.isfinite(ar) and ar <= 0.85:
                    ma_break_events[ma_name]["shrunk_085"].append(rec)
                    if is_early60:
                        ma_break_events_early60[ma_name]["shrunk_085"].append(rec)
                elif np.isfinite(ar):
                    ma_break_events[ma_name]["moderate"].append(rec)
                    if is_early60:
                        ma_break_events_early60[ma_name]["moderate"].append(rec)

    dd_arr = np.array(dd_before_peak, dtype=np.float64)
    washout_anatomy = {
        "n_winners_traced": int(len(dd_arr)),
        "days_to_peak_dist": pct_stats(days_to_peak_list),
        "peak_return_from_t1open_dist": pct_stats(peak_ret_list),
        "max_midtrend_dd_before_peak_dist": pct_stats(dd_arr),
        "share_experiencing_ge_10pct_shakeout": round(float(np.mean(dd_arr <= -0.10)), 4),
        "share_experiencing_ge_15pct_shakeout": round(float(np.mean(dd_arr <= -0.15)), 4),
        "share_experiencing_ge_20pct_shakeout": round(float(np.mean(dd_arr <= -0.20)), 4),
        "share_experiencing_ge_25pct_shakeout": round(float(np.mean(dd_arr <= -0.25)), 4),
        "ma_break_new_high_recovery": {},
        "ma_break_new_high_recovery_first_60d": {},
    }
    for key_out, src_dict in (
        ("ma_break_new_high_recovery", ma_break_events),
        ("ma_break_new_high_recovery_first_60d", ma_break_events_early60),
    ):
        for ma_name, buckets in src_dict.items():
            washout_anatomy[key_out][ma_name] = {}
            for bname, recs in buckets.items():
                if not recs:
                    washout_anatomy[key_out][ma_name][bname] = {"n": 0}
                    continue
                newh = np.array([r[0] for r in recs], dtype=bool)
                f60 = np.array([r[1] for r in recs], dtype=np.float64)
                f60 = f60[np.isfinite(f60)]
                washout_anatomy[key_out][ma_name][bname] = {
                    "n": int(len(recs)),
                    "new_high_recovery_rate": round(float(np.mean(newh)), 4),
                    "fwd_60d_mean": round(float(np.mean(f60)), 4) if len(f60) > 0 else None,
                }

    # =========================================================================
    # STEP 1B: TERMINAL TOP ESCAPE SIGNAL MATRIX (ON WINNERS)
    # =========================================================================
    log("Step 1B: Evaluating Terminal Top Escape Signal Matrix on Winners...")
    eval_points = []
    for s, t0 in winners_buy:
        t_ent = t0 + 1
        t_full_lim = min(t0 + 180, n_t - 1)
        t_eval_lim = min(t0 + 179, n_t - 62)
        if t_eval_lim < t0 + 5:
            continue
        ent_px = float(adj_o[s, t_ent])
        path_full = np.array(ac_ff[s, t_ent : t_full_lim + 1], dtype=np.float64)
        run_max = np.maximum.accumulate(path_full)
        for t in range(t0 + 5, t_eval_lim + 1):
            if not valid[s, t]:
                continue
            rel = t - t_ent
            if rel + 1 >= len(path_full):
                continue
            t_ex = t + 1
            if not (valid[s, t_ex] and np.isfinite(adj_o[s, t_ex]) and adj_o[s, t_ex] > 0):
                continue
            rh = float(run_max[rel])
            fut_max = float(np.nanmax(path_full[rel + 1 :]))
            made_new_high = fut_max > rh * 1.0001
            ex_px = float(adj_o[s, t_ex])
            fwd60_c = float(ac_ff[s, t_ex + 60])
            fwd60_ret = fwd60_c / ex_px - 1.0
            fwd60_min = float(np.nanmin(ac_ff[s, t_ex : t_ex + 61])) / ex_px - 1.0
            gain_t = float(adj_c[s, t]) / ent_px - 1.0
            eval_points.append((s, t0, t, gain_t, made_new_high, fwd60_ret, fwd60_min))

    log(f"Total winner evaluation stock-days (t+60<=2024-12-31): {len(eval_points)}")

    def eval_signal(name: str, cond_fn, min_gain: float | None = None, min_year: int | None = None) -> dict:
        base_shakeouts, base_tops = 0, 0
        trig_n, trig_tp_top, trig_fp_shake, trig_no_newhigh = 0, 0, 0, 0
        trig_fwd60 = []
        trig_crash15, trig_crash20 = 0, 0
        last_base, last_trig = {}, {}
        for s, t0, t, gain_t, made_nh, f60, fmdd in eval_points:
            if min_year is not None and int(dates[t][:4]) < min_year:
                continue
            if min_gain is not None and gain_t < min_gain:
                continue
            is_shake = made_nh or (f60 >= 0.15)
            is_top = (not made_nh) and ((fmdd <= -0.15) or (f60 <= -0.10))
            key = (s, t0)
            if t - last_base.get(key, -999) >= 10:
                if is_shake:
                    base_shakeouts += 1
                elif is_top:
                    base_tops += 1
                last_base[key] = t

            if cond_fn(s, t, gain_t):
                if t - last_trig.get(key, -999) >= 10:
                    last_trig[key] = t
                    trig_n += 1
                    trig_fwd60.append(f60)
                    if not made_nh:
                        trig_no_newhigh += 1
                    if is_top:
                        trig_tp_top += 1
                    if is_shake:
                        trig_fp_shake += 1
                    if fmdd <= -0.15:
                        trig_crash15 += 1
                    if fmdd <= -0.20:
                        trig_crash20 += 1

        prec_top = round(trig_tp_top / max(trig_tp_top + trig_fp_shake, 1), 4) if (trig_tp_top + trig_fp_shake) > 0 else None
        no_nh_rate = round(trig_no_newhigh / trig_n, 4) if trig_n > 0 else None
        false_sell_of_shake = round(trig_fp_shake / max(base_shakeouts, 1), 4) if base_shakeouts > 0 else None
        false_sell_trigger_rate = round(trig_fp_shake / trig_n, 4) if trig_n > 0 else None
        return {
            "signal": name,
            "n_trigger": trig_n,
            "n_true_top": trig_tp_top,
            "n_false_sell_shakeout": trig_fp_shake,
            "precision_top_vs_shakeout": prec_top,
            "no_new_high_rate": no_nh_rate,
            "false_sell_trigger_pct": false_sell_trigger_rate,
            "false_sell_of_all_shakeouts_pct": false_sell_of_shake,
            "post_exit_60d_mean": round(float(np.mean(trig_fwd60)), 4) if trig_fwd60 else None,
            "post_exit_60d_median": round(float(np.median(trig_fwd60)), 4) if trig_fwd60 else None,
            "crash_15pct_avoided_rate": round(trig_crash15 / trig_n, 4) if trig_n > 0 else None,
            "crash_20pct_avoided_rate": round(trig_crash20 / trig_n, 4) if trig_n > 0 else None,
        }

    top_signals = [
        eval_signal("PV_heavy_vol_big_red_le_neg5", lambda s, t, g: amt_ratio_20d[s, t] >= 2.0 and ret_1d[s, t] <= -0.05),
        eval_signal("PV_turnover_spike_ge_12pct", lambda s, t, g: turn[s, t] >= 0.12),
        eval_signal("PV_turnover_cliff_post_peak_brk_ma20", lambda s, t, g: turn_5d[s, t] < 0.5 * turn_max20[s, t] and adj_c[s, t] < ma20[s, t]),
        eval_signal("PV_heavy_vol_break_ma30", lambda s, t, g: adj_c[s, t] < ma30[s, t] and (amt_ratio_20d[s, t] >= 2.0 or turn[s, t] >= 0.12)),
        eval_signal("PV_shrunk_vol_break_ma30", lambda s, t, g: adj_c[s, t] < ma30[s, t] and amt_ratio_20d[s, t] <= 0.85),
        eval_signal("PV_break_ma20_all", lambda s, t, g: adj_c[s, t] < ma20[s, t]),
        eval_signal("PV_break_ma30_all", lambda s, t, g: adj_c[s, t] < ma30[s, t]),
        eval_signal("PV_break_ma60_all", lambda s, t, g: adj_c[s, t] < ma60[s, t]),
        eval_signal("SENT_xq_cnt_5d_ge_2_all", lambda s, t, g: xq_cnt_5d[s, t] >= 2),
        eval_signal("SENT_xq_cnt_5d_ge_2_gain40", lambda s, t, g: xq_cnt_5d[s, t] >= 2, min_gain=0.40),
        eval_signal("SENT_guba_euph_ge_025_2021_2024", lambda s, t, g: gb_cnt_5d[s, t] >= 3 and gb_euph_5d[s, t] >= 0.25, min_year=2021),
        eval_signal("SENT_guba_euph_ge_025_gain40_2021", lambda s, t, g: gb_cnt_5d[s, t] >= 3 and gb_euph_5d[s, t] >= 0.25, min_gain=0.40, min_year=2021),
        eval_signal("SENT_indrep_30d_p95_2021_2024", lambda s, t, g: bool(indrep_p95[s, t]), min_year=2021),
        eval_signal("SENT_indrep_30d_p95_gain40_2021", lambda s, t, g: bool(indrep_p95[s, t]), min_gain=0.40, min_year=2021),
        eval_signal("SENT_pm_ge_11_cut_1pp", lambda s, t, g: pm_n_hold[s, t] >= 11 and pm_wt_chg[s, t] < -1.0),
        eval_signal("SENT_pm_ge_4_cut_1pp", lambda s, t, g: pm_n_hold[s, t] >= 4 and pm_wt_chg[s, t] < -1.0),
        eval_signal("SENT_pm_ge_1_cut_1pp", lambda s, t, g: pm_n_hold[s, t] >= 1 and pm_wt_chg[s, t] < -1.0),
        eval_signal("FUND_inv_minus_rev_gt_20pp", lambda s, t, g: np.isfinite(inv_rev_scis[s, t]) and inv_rev_scis[s, t] > 0.20),
        eval_signal("FUND_inv_minus_rev_gt_20pp_gain40", lambda s, t, g: np.isfinite(inv_rev_scis[s, t]) and inv_rev_scis[s, t] > 0.20, min_gain=0.40),
        eval_signal("FUND_preannounce_decel_gt_15pp", lambda s, t, g: bool(preann_decel_15[s, t])),
        eval_signal("FUND_gm_qoq_lt_neg2pp_plus_vol_brk", lambda s, t, g: np.isfinite(gm_q_qoq[s, t]) and gm_q_qoq[s, t] < -0.02 and (amt_ratio_20d[s, t] >= 1.5 or turn[s, t] >= 0.10 or adj_c[s, t] < ma20[s, t])),
        eval_signal("FUND_gm_qoq_lt_neg2pp_alone", lambda s, t, g: np.isfinite(gm_q_qoq[s, t]) and gm_q_qoq[s, t] < -0.02),
    ]
    del eval_points
    gc.collect()

    # =========================================================================
    # STEP 1C: HEAD-TO-HEAD SIMULATION OF E1..E6 ON WINNERS & FULL S3 POOL
    # =========================================================================
    log("Step 1C: Running E1-E6 Exit Architecture Simulations (Winners + Full S3 Pool)...")
    BUY_C = 1.0015
    SELL_C = 0.9985

    def find_exec_open(s: int, t_sig: int, t_lim: int) -> tuple[int, float]:
        for t in range(t_sig + 1, t_lim + 1):
            if valid[s, t] and np.isfinite(adj_o[s, t]) and adj_o[s, t] > 0 and (not unbuyable_dn[s, t]):
                return t, float(adj_o[s, t])
        for t in range(t_lim, t_sig, -1):
            if valid[s, t] and np.isfinite(adj_c[s, t]) and adj_c[s, t] > 0:
                return t, float(adj_c[s, t])
        return t_lim, float(ac_ff[s, t_lim])

    def sim_cohort(cohort: list[tuple[int, int]], mode: str, early_stop_pct: float = -0.10) -> dict:
        trades = []
        for s, t0 in cohort:
            t_ent = t0 + 1
            t_lim = min(t0 + 180, n_t - 1)
            ent_px = float(adj_o[s, t_ent]) * BUY_C
            raw_ent_px = float(adj_o[s, t_ent])
            path_c = ac_ff[s, t_ent : t_lim + 1]
            peak_rel = int(np.nanargmax(path_c))
            peak_t = t_ent + peak_rel
            peak_px = float(path_c[peak_rel])
            peak_ret = peak_px / ent_px * SELL_C - 1.0

            inv0 = float(inv_rev_scis[s, t0]) if np.isfinite(inv_rev_scis[s, t0]) else np.nan
            gm0 = float(gm_q_qoq[s, t0]) if np.isfinite(gm_q_qoq[s, t0]) else np.nan

            rem_w = 1.0
            realized_proceeds = 0.0
            trimmed = False
            trim_t = None
            final_exit_t = None
            weighted_exit_px = 0.0

            for t in range(t_ent, t_lim):
                if not valid[s, t]:
                    continue
                c_t = float(adj_c[s, t])
                gain_unr = c_t / raw_ent_px - 1.0
                m20 = float(ma20[s, t])
                m30 = float(ma30[s, t])
                m60 = float(ma60[s, t])
                ar = float(amt_ratio_20d[s, t]) if np.isfinite(amt_ratio_20d[s, t]) else 1.0
                tr = float(turn[s, t]) if np.isfinite(turn[s, t]) else 0.0

                sc_t = float(inv_rev_scis[s, t]) if np.isfinite(inv_rev_scis[s, t]) else np.nan
                gm_t = float(gm_q_qoq[s, t]) if np.isfinite(gm_q_qoq[s, t]) else np.nan
                new_inv_crack = np.isfinite(sc_t) and (sc_t > 0.20) and (not (np.isfinite(inv0) and inv0 > 0.20) or bool(stmt_new_flag[s, t]))
                new_gm_crack = np.isfinite(gm_t) and (gm_t < -0.02) and (ar >= 1.5 or tr >= 0.10 or c_t < m20) and (not (np.isfinite(gm0) and gm0 < -0.02) or bool(stmt_new_flag[s, t]))
                fund_crack = new_inv_crack or new_gm_crack or bool(preann_decel_15[s, t])

                sent_blowoff = (
                    (xq_cnt_5d[s, t] >= 2)
                    or bool(indrep_p95[s, t])
                    or (gb_cnt_5d[s, t] >= 3 and gb_euph_5d[s, t] >= 0.25)
                )
                pm_exit = (pm_n_hold[s, t] >= 11 and pm_wt_chg[s, t] < -1.0) or (pm_n_hold[s, t] >= 4 and pm_wt_chg[s, t] < -1.0 and c_t < m20)

                do_trim50 = False
                do_exit100 = False

                if mode == "E1_MA20":
                    do_exit100 = np.isfinite(m20) and (c_t < m20)
                elif mode == "E2_MA30":
                    do_exit100 = np.isfinite(m30) and (c_t < m30)
                elif mode == "E3_MA60":
                    do_exit100 = np.isfinite(m60) and (c_t < m60)
                elif mode == "E4_OneShot_SentFund_or_MA30":
                    do_exit100 = (
                        (gain_unr >= 0.40 and sent_blowoff)
                        or pm_exit
                        or fund_crack
                        or (np.isfinite(m30) and c_t < m30)
                    )
                elif mode in ("E5_Staged50_MA30Shield", "E6_Hybrid_MA30Shield_ES10", "E6_Hybrid_MA30Shield_ES12"):
                    if mode != "E5_Staged50_MA30Shield":
                        if (gain_unr < 0.15) and (gain_unr <= early_stop_pct):
                            do_exit100 = True
                    if not do_exit100:
                        if (not trimmed) and (gain_unr >= 0.40) and sent_blowoff:
                            do_trim50 = True
                        heavy_ma30_brk = np.isfinite(m30) and (c_t < m30) and ((ar >= 2.0) or (tr >= 0.12))
                        hard_ma60_brk = np.isfinite(m60) and (c_t < m60)
                        non_shrunk_ma30_brk = np.isfinite(m30) and (c_t < m30) and (ar > 0.85)
                        if fund_crack or pm_exit or heavy_ma30_brk or hard_ma60_brk or non_shrunk_ma30_brk:
                            do_exit100 = True
                elif mode in ("E5_Staged50_MA60Wide", "E6_Hybrid_MA60Wide_ES10", "E6_Hybrid_MA60Wide_ES12"):
                    if mode != "E5_Staged50_MA60Wide":
                        if (gain_unr < 0.15) and (gain_unr <= early_stop_pct):
                            do_exit100 = True
                    if not do_exit100:
                        if (not trimmed) and (gain_unr >= 0.40) and sent_blowoff:
                            do_trim50 = True
                        heavy_ma30_brk = np.isfinite(m30) and (c_t < m30) and ((ar >= 2.0) or (tr >= 0.12))
                        hard_ma60_brk = np.isfinite(m60) and (c_t < m60)
                        if fund_crack or pm_exit or heavy_ma30_brk or hard_ma60_brk:
                            do_exit100 = True
                elif mode == "E6_V4_Production":
                    if (gain_unr < 0.15) and (gain_unr <= early_stop_pct):
                        do_exit100 = True
                    if not do_exit100:
                        tmt_t = bool(is_tmt_mat[s, t])
                        ind_trig = bool(indrep_p95[s, t]) and ((not tmt_t) or (tr >= 0.10) or (c_t < m20))
                        sent_v4 = (xq_cnt_5d[s, t] >= 2) or ind_trig or (gb_cnt_5d[s, t] >= 3 and gb_euph_5d[s, t] >= 0.25)
                        if (not trimmed) and (gain_unr >= 0.40) and sent_v4:
                            do_trim50 = True
                        pm_exit_v4 = (pm_n_hold[s, t] >= 11 and pm_wt_chg[s, t] < -1.0)
                        fund_crack_v4 = fund_crack and ((gain_unr >= 0.25) or (c_t < m20))
                        heavy_ma30_brk = np.isfinite(m30) and (c_t < m30) and ((ar >= 2.0) or (tr >= 0.12))
                        hard_ma60_brk = np.isfinite(m60) and (c_t < m60)
                        if fund_crack_v4 or pm_exit_v4 or heavy_ma30_brk or hard_ma60_brk:
                            do_exit100 = True

                if do_trim50 and (not do_exit100) and (not trimmed) and rem_w > 0.51:
                    tx, px = find_exec_open(s, t, t_lim)
                    realized_proceeds += 0.5 * (px * SELL_C / ent_px)
                    weighted_exit_px += 0.5 * px
                    rem_w -= 0.5
                    trimmed = True
                    trim_t = tx

                if do_exit100:
                    tx, px = find_exec_open(s, t, t_lim)
                    realized_proceeds += rem_w * (px * SELL_C / ent_px)
                    weighted_exit_px += rem_w * px
                    rem_w = 0.0
                    final_exit_t = tx
                    break

            if rem_w > 0.0:
                px = float(ac_ff[s, t_lim])
                realized_proceeds += rem_w * (px * SELL_C / ent_px)
                weighted_exit_px += rem_w * px
                final_exit_t = t_lim

            realized_ret = realized_proceeds - 1.0
            capture_ratio = (realized_ret / peak_ret) if peak_ret > 0.05 else np.nan
            giveback_pp = peak_ret - realized_ret
            giveback_from_peak_px = 1.0 - (weighted_exit_px / peak_px) if peak_px > 0 else np.nan
            premature_20 = bool(final_exit_t < peak_t and (peak_px / weighted_exit_px - 1.0) >= 0.20)
            premature_before_peak = bool(final_exit_t < peak_t)

            trades.append({
                "s": s,
                "t0": t0,
                "t_ent": t_ent,
                "t_exit": final_exit_t,
                "trim_t": trim_t,
                "peak_t": peak_t,
                "hold_days": int(final_exit_t - t_ent + 1),
                "ret": realized_ret,
                "peak_ret": peak_ret,
                "capture_ratio": capture_ratio,
                "giveback_pp": giveback_pp,
                "peak_px_dd": giveback_from_peak_px,
                "premature_20": premature_20,
                "premature_before_peak": premature_before_peak,
            })

        rets = np.array([x["ret"] for x in trades], dtype=np.float64)
        peaks = np.array([x["peak_ret"] for x in trades], dtype=np.float64)
        caps = np.array([x["capture_ratio"] for x in trades if np.isfinite(x["capture_ratio"])], dtype=np.float64)
        gb_pp = np.array([x["giveback_pp"] for x in trades], dtype=np.float64)
        gb_px = np.array([x["peak_px_dd"] for x in trades if np.isfinite(x["peak_px_dd"])], dtype=np.float64)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        payoff = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and np.mean(losses) < 0) else np.nan

        return {
            "n_trades": len(trades),
            "mean_ret": round(float(np.mean(rets)), 4),
            "median_ret": round(float(np.median(rets)), 4),
            "win_rate": round(float(np.mean(rets > 0)), 4),
            "payoff_ratio": round(payoff, 3) if np.isfinite(payoff) else None,
            "mean_hold_days": round(float(np.mean([x["hold_days"] for x in trades])), 1),
            "wave_capture_ratio_mean_div_mean": round(float(np.mean(rets) / np.mean(peaks)), 4) if np.mean(peaks) > 0 else None,
            "wave_capture_ratio_median": round(float(np.median(caps)), 4) if len(caps) > 0 else None,
            "peak_to_exit_giveback_px_mean": round(float(np.mean(gb_px)), 4) if len(gb_px) > 0 else None,
            "peak_to_exit_giveback_pp_mean": round(float(np.mean(gb_pp)), 4),
            "premature_sell_ge20pct_rate": round(float(np.mean([x["premature_20"] for x in trades])), 4),
            "premature_before_peak_rate": round(float(np.mean([x["premature_before_peak"] for x in trades])), 4),
            "_trades": trades,
        }

    def portfolio_5slot_metrics(trades: list[dict]) -> dict:
        by_ent = {}
        for tr in trades:
            by_ent.setdefault(tr["t_ent"], []).append(tr)
        n_slots = 5
        cash = 1.0
        active = []
        nav = np.ones(n_t - t_2016, dtype=np.float64)
        for t in range(t_2016 + 1, n_t):
            for pos in active:
                prev_px = pos["last_px"]
                op_px = float(adj_o[pos["s"], t]) if (valid[pos["s"], t] and np.isfinite(adj_o[pos["s"], t]) and adj_o[pos["s"], t] > 0) else prev_px
                pos["val"] *= (op_px / prev_px)
                pos["last_px"] = op_px

            new_active = []
            for pos in active:
                if pos["t_exit"] == t:
                    cash += pos["val"] * SELL_C
                elif pos["trim_t"] == t and (not pos["trimmed_done"]):
                    sell_v = pos["val"] * 0.5
                    cash += sell_v * SELL_C
                    pos["val"] -= sell_v
                    pos["trimmed_done"] = True
                    new_active.append(pos)
                else:
                    new_active.append(pos)
            active = new_active

            held_s = {pos["s"] for pos in active}
            free_slots = n_slots - len(active)
            if free_slots > 0 and t in by_ent:
                tot_nav_now = cash + sum(p["val"] for p in active)
                slot_cap = tot_nav_now / n_slots
                cands = [c for c in by_ent[t] if c["s"] not in held_s]
                for c in cands[:free_slots]:
                    alloc = min(cash / max(n_slots - len(active), 1), slot_cap)
                    if alloc <= 1e-6:
                        break
                    cash -= alloc
                    op_px = float(adj_o[c["s"], t])
                    active.append({
                        "s": c["s"],
                        "val": alloc / BUY_C,
                        "last_px": op_px,
                        "t_exit": c["t_exit"],
                        "trim_t": c["trim_t"],
                        "trimmed_done": False,
                    })
                    held_s.add(c["s"])

            tot_pos = 0.0
            for pos in active:
                cl_px = float(adj_c[pos["s"], t]) if (valid[pos["s"], t] and np.isfinite(adj_c[pos["s"], t]) and adj_c[pos["s"], t] > 0) else pos["last_px"]
                pos["val"] *= (cl_px / pos["last_px"])
                pos["last_px"] = cl_px
                tot_pos += pos["val"]

            nav[t - t_2016] = cash + tot_pos

        years = (n_t - t_2016) / 243.0
        cagr = nav[-1] ** (1.0 / years) - 1.0
        run_pk = np.maximum.accumulate(nav)
        mdd = float(np.min(nav / run_pk - 1.0))
        d_ret = np.diff(nav) / nav[:-1]
        sharpe = float(np.mean(d_ret) / np.std(d_ret) * np.sqrt(243.0)) if np.std(d_ret) > 0 else 0.0
        return {
            "cagr_5slot": round(float(cagr), 4),
            "max_dd_5slot": round(float(mdd), 4),
            "sharpe_5slot": round(float(sharpe), 3),
            "final_nav_5slot": round(float(nav[-1]), 3),
        }

    modes = [
        ("E1_MA20", -0.10),
        ("E2_MA30", -0.10),
        ("E3_MA60", -0.10),
        ("E4_OneShot_SentFund_or_MA30", -0.10),
        ("E5_Staged50_MA30Shield", -0.10),
        ("E5_Staged50_MA60Wide", -0.10),
        ("E6_Hybrid_MA30Shield_ES10", -0.10),
        ("E6_Hybrid_MA30Shield_ES12", -0.12),
        ("E6_Hybrid_MA60Wide_ES10", -0.10),
        ("E6_Hybrid_MA60Wide_ES12", -0.12),
        ("E6_V4_Production", -0.12),
    ]

    # Wave 8 Fundamental-Gated S3 Pool (inv-rev <= -10pp & gm_qoq >= +1pp, OR rev_q_yoy >= 15% & gm_qoq >= +1.5pp)
    s3_60d_w8_dna = [
        (s, t0) for s, t0 in s3_60d_buy
        if (
            (np.isfinite(inv_rev_scis[s, t0]) and inv_rev_scis[s, t0] <= -0.10 and np.isfinite(gm_q_qoq[s, t0]) and gm_q_qoq[s, t0] >= 0.01)
            or (np.isfinite(rev_q_yoy_mat[s, t0]) and rev_q_yoy_mat[s, t0] >= 0.15 and np.isfinite(gm_q_qoq[s, t0]) and gm_q_qoq[s, t0] >= 0.015)
        )
    ]
    log(f"Wave 8 Fundamental-Gated S3 Pool (60d declustered): n={len(s3_60d_w8_dna)}")

    winner_sim_results, s3_60d_sim_results, s3_20d_sim_results, s3_w8_sim_results = {}, {}, {}, {}
    for mname, es_pct in modes:
        rw = sim_cohort(winners_buy, mname, es_pct)
        rw.pop("_trades")
        winner_sim_results[mname] = rw

        r60 = sim_cohort(s3_60d_buy, mname, es_pct)
        p60 = portfolio_5slot_metrics(r60.pop("_trades"))
        r60.update(p60)
        s3_60d_sim_results[mname] = r60

        r20 = sim_cohort(s3_20d_buy, mname, es_pct)
        p20 = portfolio_5slot_metrics(r20.pop("_trades"))
        r20.update(p20)
        s3_20d_sim_results[mname] = r20

        rw8 = sim_cohort(s3_60d_w8_dna, mname, es_pct)
        pw8 = portfolio_5slot_metrics(rw8.pop("_trades"))
        rw8.update(pw8)
        s3_w8_sim_results[mname] = rw8

        log(
            f"  [{mname}] Winners: ret={rw['mean_ret']*100:.2f}% med={rw['median_ret']*100:.2f}% cap={rw['wave_capture_ratio_mean_div_mean']*100:.1f}% prem20={rw['premature_sell_ge20pct_rate']*100:.1f}% | "
            f"S3_60d: WR={r60['win_rate']*100:.1f}% payoff={r60['payoff_ratio']} ret={r60['mean_ret']*100:.2f}% | "
            f"S3_W8: WR={rw8['win_rate']*100:.1f}% ret={rw8['mean_ret']*100:.2f}% CAGR={rw8['cagr_5slot']*100:.2f}% MaxDD={rw8['max_dd_5slot']*100:.2f}%"
        )

    out_stats = {
        "metadata": {
            "deliverable": "Wave11_Task11A_S3_Exit_Empirical_Stats",
            "train_window": "2016-01-01 to 2024-12-31",
            "max_ignition_date": dates[t_max_ign],
            "horizon_cap_trading_days": 180,
            "execution_convention": "EOD T signal -> T+1 adj_open execution, 30 bps round-trip friction (15 bps per side)",
            "pit_guards": [
                "ZERO akshare / yfinance",
                "SQLite strictly mode=ro",
                "a_three_statements_pit true single-quarter _q on NOTICE_DATE <= T",
                "a_earnings_preannounce_pit 归属于上市公司股东的净利润 ONLY",
                "xueqiu/guba strictly created_time_str/pub_time <= T 15:00:00",
                "a_industry_reports_5y_pit exclude 头豹研究院 and publish_date <= T (< T+1)",
                "prev_year_top50_pit ONLY on pit_avail_date <= T",
                "ZERO D8 sell-side ratings or target prices",
            ],
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t_wall0, 2),
        },
        "cohort_counts": {
            "n_winners_all": len(winners_all),
            "n_winners_buyable_t1": len(winners_buy),
            "n_winners_matched_sw2": matched_winners,
            "n_matched_fakes": len(matched_fakes),
            "n_s3_breakout_60d_declustered": len(s3_pool_60d),
            "n_s3_breakout_60d_buyable": len(s3_60d_buy),
            "n_s3_breakout_20d_declustered": len(s3_pool_20d),
            "n_s3_breakout_20d_buyable": len(s3_20d_buy),
            "n_s3_breakout_60d_wave8_dna_gated": len(s3_60d_w8_dna),
        },
        "part1_mid_trend_washout_anatomy": washout_anatomy,
        "part2_terminal_top_escape_signals": top_signals,
        "part3_head_to_head_exit_architectures": {
            "winners_only": winner_sim_results,
            "full_s3_pool_60d_declustered": s3_60d_sim_results,
            "full_s3_pool_20d_declustered": s3_20d_sim_results,
            "wave8_dna_gated_s3_pool_60d": s3_w8_sim_results,
        },
    }

    out_path = OUT_DIR / "s3_exit_empirical_stats.json"
    out_path.write_text(json.dumps(out_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[DONE] Wrote {out_path} | Peak RSS={rss_mb():.1f} MB | Elapsed={time.time() - t_wall0:.1f}s")


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="w11a_mm_"))
    try:
        run_all(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
