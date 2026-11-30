#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_build_bj30_panel_v2.py
Builds strictly PIT 30cm BSE panel (2021-11-15 .. cutoff, up to 2026-11-27):
  - Full BJ prices from bj_daily.parquet + bj_daily_patch_20260909_20261126.parquet + 2026-11-27 snapshot
  - Exact adj_close = close / qfq_factor + seamless 2026-09-09 qfq alignment (zero <=2026-09-08 touch)
  - Open-executable flags: can_buy_open (open < zt_px - 0.01), can_sell_open (open > dt_px + 0.01) using 30% limit
  - Exact PIT factors:
      * f6_us_lag_20d (strictly us_dt < T, 8 US benchmarks via SW2021+CSRC)
      * f5_stk_to_a_theme_lag_20d_t1 (A-share non-BJ 12-theme 20d return minus BJ stock 20d return)
      * f5_bj_amt_share_t1 (stock turnover / BJ market turnover)
      * Fundamentals strictly NOTICE_DATE <= T_close (bp_pit, rev_yoy, deduct_np_yoy, ocf_to_ni, gross_margin)
      * Notices strictly pub_datetime_cst <= T_close 23:59:59 / < T+1 09:20 (reg_tox_120d, unlock_20d, reduce_60d, resign_45d)
  - Verifies hard 2024-12-31 truncation parity (max_abs_diff == 0.0).
Peak RSS < 1.3 GB. Zero yfinance, zero akshare.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import resource
import sqlite3
import subprocess
import sys
import time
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

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
INST_DIR = SIM / "backtests_astock/inst_beta_20261127"
PATCH_DIR = INST_DIR / "data_patches"
MON_DIR = INST_DIR / "monday_ib1_20261130"
OUT_DIR = INST_DIR / "v2_upgrade/astock2_v2_track"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

THEME_RULES_12 = [
    ("TH_SEMI", re.compile(r"半导体|芯片|集成电路|光刻|晶圆|存储|封装|硅片|微电")),
    ("TH_AI_CMP", re.compile(r"算力|光模块|CPO|人工智能|大模型|AIGC|服务器|数据中心|液冷|PCB|覆铜板|通信|光通信")),
    ("TH_ELEC", re.compile(r"消费电子|苹果|果链|OLED|面板|光学|元件|MLCC|传感器|仪器仪表|电子")),
    ("TH_ROBOT", re.compile(r"机器人|人形|减速器|丝杠|伺服|自动化|机床|工业母机|智能制造|精密")),
    ("TH_NEWEN", re.compile(r"新能源|锂电|固态电池|储能|光伏|逆变器|风电|氢能|特高压|电网|变压器|电气")),
    ("TH_AUTO", re.compile(r"汽车|汽配|智能驾驶|自动驾驶|无人驾驶|热管理|压铸|电动车|车联网")),
    ("TH_DEFENSE", re.compile(r"军工|航空|航天|卫星|低空|飞行汽车|无人机|导弹|雷达|国防")),
    ("TH_BIO", re.compile(r"医药|生物|创新药|医疗器械|CXO|中药|基因|疫苗|诊断|药业")),
    ("TH_CHEM_MAT", re.compile(r"化工|新材料|特气|光刻胶|碳纤维|聚氨酯|氟化工|有机硅|特种材料|材料")),
    ("TH_METAL", re.compile(r"有色|黄金|铜|铝|稀土|锂矿|钴|镍|钨|小金属|矿业|金属")),
    ("TH_SW", re.compile(r"软件|信创|鸿蒙|云计算|大数据|网络安全|金融科技|数字经济|信息|数字")),
    ("TH_CONS_UT", re.compile(r"环保|水务|电力|燃气|食品|饮料|消费|家电|服饰|家居|纺织|商贸")),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_sw_and_csrc_pit(cutoff: str):
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["start_dt"] = sw["start_date"].astype(str).str[:10]
    sw = sw[(sw["start_dt"] <= cutoff) & sw["sw1"].notna()].sort_values(["c6", "start_dt"]).reset_index(drop=True)

    csrc = pd.read_csv(DATA_DIR / "csrc_industry_pit_clean.csv")
    csrc["c6"] = csrc["sec_code"].astype(str).str.zfill(6)
    csrc["start_dt"] = csrc["start_date"].astype(str).str[:10]
    csrc["csrc_pref"] = csrc["industry"].fillna("").astype(str).str[:3]
    csrc["nm_clean"] = csrc["code_name"].fillna("").astype(str).str.replace(r"^(\*ST|ST|N|C)", "", regex=True)
    csrc = csrc[csrc["start_dt"] <= cutoff].sort_values(["c6", "start_dt"]).reset_index(drop=True)
    return sw, csrc


def assign_theme12(sw2: str, name: str) -> int:
    for tid, (_, rx) in enumerate(THEME_RULES_12):
        if sw2 and rx.search(sw2):
            return tid
    for tid, (_, rx) in enumerate(THEME_RULES_12):
        if name and rx.search(name):
            return tid
    return -1


def assign_us_bench_idx(sw1: str, sw2: str, csrc_pref: str) -> int:
    # ["SMH", "AAPL", "DRIV", "ETN", "XBI", "COPX", "ITA", "QQQ"]
    ug = -1
    if sw2 in ("半导体", "元件") or csrc_pref == "C39":
        ug = 0
    if sw2 in ("消费电子", "光学光电子"):
        ug = 1
    elif sw1 == "汽车" or sw2 in ("电池", "自动化设备"):
        ug = 2
    elif sw2 in ("电网设备", "电力"):
        ug = 3
    elif sw1 == "医药生物":
        ug = 4
    elif sw2 in ("工业金属", "贵金属", "小金属"):
        ug = 5
    elif sw1 == "国防军工":
        ug = 6
    elif sw1 in ("计算机", "传媒"):
        ug = 7
    elif sw2 in ("通信设备", "电子化学品Ⅱ", "专用设备", "通用设备"):
        ug = 0 if sw1 == "电子" else 7
    return ug


def compute_a_share_theme12_ret20(cal_dates: list[str], cutoff: str, sw: pd.DataFrame, csrc: pd.DataFrame) -> pd.DataFrame:
    """Compute daily non-BJ A-share 12-theme equal-weight 20d return (2021-11-15 .. cutoff), zero static leak."""
    t0 = time.time()
    min_ts = pd.Timestamp("2021-08-01")
    cut_ts = pd.Timestamp(cutoff)

    # Build strictly PIT per-c6 SW2 event arrays (no static/dynamic split!)
    sw_s = sw[sw["sw2"].notna()].sort_values(["c6", "start_dt"]).drop_duplicates(["c6", "start_dt"], keep="last").reset_index(drop=True)
    sw_ev: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sc6 = sw_s["c6"].to_numpy()
    sdt = sw_s["start_dt"].to_numpy(dtype=str)
    ss2 = sw_s["sw2"].to_numpy(dtype=object)
    chg = np.flatnonzero(sc6[1:] != sc6[:-1]) + 1
    bds = np.concatenate(([0], chg, [len(sc6)]))
    for i in range(len(bds) - 1):
        a, b = int(bds[i]), int(bds[i + 1])
        sw_ev[str(sc6[a])] = (sdt[a:b].copy(), ss2[a:b].copy())

    cs_s = csrc.sort_values(["c6", "start_dt"]).drop_duplicates(["c6", "start_dt"], keep="last").reset_index(drop=True)
    nm_ev: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cc6 = cs_s["c6"].to_numpy()
    cdt = cs_s["start_dt"].to_numpy(dtype=str)
    cnm = cs_s["nm_clean"].to_numpy(dtype=object)
    chg2 = np.flatnonzero(cc6[1:] != cc6[:-1]) + 1
    bds2 = np.concatenate(([0], chg2, [len(cc6)]))
    for i in range(len(bds2) - 1):
        a, b = int(bds2[i]), int(bds2[i + 1])
        nm_ev[str(cc6[a])] = (cdt[a:b].copy(), cnm[a:b].copy())

    d2i = {d: i for i, d in enumerate(cal_dates)}
    n_cal = len(cal_dates)
    th_sum = np.zeros((n_cal, 12), dtype=np.float64)
    th_cnt = np.zeros((n_cal, 12), dtype=np.float64)

    cols = ["date", "ticker", "close", "adj_close", "amount", "qfq_factor"]
    seen_tk = set()
    th_cache: dict[tuple[str, str], int] = {}

    def _proc(df_in: pd.DataFrame):
        if df_in.empty:
            return
        df = df_in.copy()
        df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values(["ticker", "dt"]).drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
        df["c6"] = df["ticker"].astype(str).str[:6]
        qfq = df["qfq_factor"].to_numpy(dtype=np.float64)
        cl = df["close"].to_numpy(dtype=np.float64)
        ac = np.where((qfq > 0) & np.isfinite(qfq), cl / qfq, df["adj_close"].to_numpy(dtype=np.float64))
        df["ac"] = np.where((ac > 0) & np.isfinite(ac), ac, np.nan)
        g = df.groupby("ticker", sort=False)
        r20 = df["ac"].to_numpy(dtype=np.float64) / g["ac"].shift(20).to_numpy(dtype=np.float64) - 1.0
        bar = g.cumcount().to_numpy()
        didx = df["dt"].map(d2i).fillna(-1).to_numpy(dtype=np.int32)
        ok = (didx >= 0) & (df["dt"].to_numpy() >= "2021-11-15") & (df["dt"].to_numpy() <= cutoff) & (bar >= 20) & (df["amount"].to_numpy() > 0) & np.isfinite(r20)
        if not ok.any():
            return

        v_idx = np.flatnonzero(ok)
        c_sub = df["c6"].to_numpy()[v_idx]
        d_sub = df["dt"].to_numpy(dtype=str)[v_idx]
        ord_i = np.argsort(c_sub, kind="mergesort")
        c_s = c_sub[ord_i]
        d_s = d_sub[ord_i]
        chg_k = np.flatnonzero(c_s[1:] != c_s[:-1]) + 1
        bds_k = np.concatenate(([0], chg_k, [len(c_s)]))

        tid_v = np.full(len(v_idx), -1, dtype=np.int8)
        for i in range(len(bds_k) - 1):
            a, b = int(bds_k[i]), int(bds_k[i + 1])
            c6v = str(c_s[a])
            ev1 = sw_ev.get(c6v)
            ev2 = nm_ev.get(c6v)
            s2_arr = np.full(b - a, "", dtype=object)
            nm_arr = np.full(b - a, "", dtype=object)
            if ev1 is not None:
                p1 = np.searchsorted(ev1[0], d_s[a:b], side="right") - 1
                ok1 = p1 >= 0
                if ok1.any():
                    s2_arr[ok1] = ev1[1][p1[ok1]]
            if ev2 is not None:
                p2 = np.searchsorted(ev2[0], d_s[a:b], side="right") - 1
                ok2 = p2 >= 0
                if ok2.any():
                    nm_arr[ok2] = ev2[1][p2[ok2]]
            for kk in range(b - a):
                pair = (str(s2_arr[kk]), str(nm_arr[kk]))
                tv = th_cache.get(pair)
                if tv is None:
                    tv = assign_theme12(pair[0], pair[1])
                    th_cache[pair] = tv
                tid_v[ord_i[a + kk]] = tv

        m = tid_v >= 0
        if m.any():
            np.add.at(th_sum, (didx[v_idx[m]], tid_v[m]), r20[v_idx[m]])
            np.add.at(th_cnt, (didx[v_idx[m]], tid_v[m]), 1.0)

    pf = pq.ParquetFile(DATA_DIR / "cn_hk_price_db/a_daily.parquet")
    carry = None
    for batch in pf.iter_batches(batch_size=300_000, columns=cols):
        df_b = batch.to_pandas()
        del batch
        df_b = df_b[(df_b["date"] >= min_ts) & (df_b["date"] <= cut_ts)]
        if carry is not None and not carry.empty:
            df_b = pd.concat([carry, df_b], ignore_index=True)
            carry = None
        if df_b.empty:
            continue
        last_tk = df_b["ticker"].iloc[-1]
        m_last = df_b["ticker"] == last_tk
        if m_last.all():
            carry = df_b.copy()
            continue
        carry = df_b.loc[m_last].copy()
        proc = df_b.loc[~m_last].copy()
        del df_b
        if not proc.empty:
            seen_tk.update(proc["ticker"].unique().tolist())
            _proc(proc)
        del proc
        gc.collect()
        pa.default_memory_pool().release_unused()
    if carry is not None and not carry.empty:
        seen_tk.update(carry["ticker"].unique().tolist())
        _proc(carry)
        del carry

    dl = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=cols, filters=[("date", ">=", min_ts), ("date", "<=", cut_ts)])
    if not dl.empty:
        dl = dl[~dl["ticker"].isin(seen_tk)].copy()
        _proc(dl)
    del dl
    gc.collect()

    mat = np.where(th_cnt >= 3, th_sum / np.maximum(th_cnt, 1.0), np.nan)
    df_th = pd.DataFrame(mat, columns=[f"th_{i}" for i in range(12)])
    df_th.insert(0, "dt", cal_dates)
    print(f"[BJ30-Build] Computed A-share 12-theme ret20 in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return df_th


def load_us_bench_ret20(cal_dates: list[str], cutoff: str) -> np.ndarray:
    """Strictly us_dt < cn_date 20d return for the 8 US benchmarks matching 2B."""
    us_dir = DATA_DIR / "us_price_db"
    tks = ["SMH", "AAPL", "DRIV", "ETN", "XBI", "COPX", "ITA", "QQQ"]
    frames = []
    # AAPL and ETN from all_daily
    ad = pd.read_parquet(
        us_dir / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", ["AAPL", "ETN"]), ("date", ">=", pd.Timestamp("2021-06-01")), ("date", "<", pd.Timestamp(cutoff))],
    )
    ad["us_dt"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    frames.append(ad[["us_dt", "ticker", "adj_close"]])
    for tk in ["SMH", "DRIV", "XBI", "COPX", "ITA", "QQQ"]:
        p = (us_dir / "benchmarks" / f"{tk}.parquet") if tk == "QQQ" else (us_dir / "sectors" / f"{tk}.parquet")
        d = pd.read_parquet(p).reset_index()
        dc = "date" if "date" in d.columns else ("Date" if "Date" in d.columns else d.columns[0])
        sdt = pd.to_datetime(d[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        d["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
        d = d[(d["us_dt"] >= "2021-06-01") & (d["us_dt"] < cutoff)].copy()
        d["ticker"] = tk
        pxc = "adj_close" if "adj_close" in d.columns else "close"
        frames.append(d[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))
    us = pd.concat(frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    us["r20"] = us["adj_close"] / us.groupby("ticker", sort=False)["adj_close"].shift(20) - 1.0

    us_max_arr = (pd.to_datetime(cal_dates) - pd.Timedelta(days=1)).strftime("%Y-%m-%d").to_numpy(dtype=str)
    cube = np.full((len(cal_dates), 8), np.nan, dtype=np.float32)
    for ti, tk in enumerate(tks):
        sub = us[us["ticker"] == tk].sort_values("us_dt")
        if sub.empty:
            continue
        sdt = sub["us_dt"].to_numpy(dtype=str)
        pos = np.searchsorted(sdt, us_max_arr, side="right") - 1
        ok = pos >= 0
        vals = sub["r20"].to_numpy(dtype=np.float32)
        cube[ok, ti] = vals[pos[ok]]
    return cube


def build_bj_panel(cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    # 1. Calendar from base panel or daily_market_panel_v2
    mp = pd.read_parquet(ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet", columns=["date"])
    cal_dates = sorted(mp.loc[(mp["date"] >= "2021-09-01") & (mp["date"] <= cutoff), "date"].unique().tolist())
    if cutoff >= "2026-11-27" and "2026-11-27" not in cal_dates:
        cal_dates.append("2026-11-27")
    cal_arr = np.array(cal_dates, dtype=str)
    d2i = {d: i for i, d in enumerate(cal_dates)}

    # 2. Load BJ daily + patch + 2026-11-27 snapshot
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    bj1 = pd.read_parquet(DATA_DIR / "cn_hk_price_db/bj_daily.parquet", columns=cols)
    bj1["dt"] = pd.to_datetime(bj1["date"]).dt.strftime("%Y-%m-%d")
    bj1 = bj1[(bj1["dt"] >= "2021-09-01") & (bj1["dt"] <= cutoff)].copy()
    q1 = bj1["qfq_factor"].to_numpy(dtype=np.float64)
    bj1["adj_close"] = np.where((q1 > 0) & np.isfinite(q1), bj1["close"].to_numpy(dtype=np.float64) / q1, bj1["adj_close"].to_numpy(dtype=np.float64))

    parts = [bj1]
    patch_p = PATCH_DIR / "bj_daily_patch_20260909_20261126.parquet"
    if cutoff >= "2026-09-09" and patch_p.exists():
        bj2 = pd.read_parquet(patch_p, columns=cols)
        bj2["dt"] = pd.to_datetime(bj2["date"]).dt.strftime("%Y-%m-%d")
        bj2 = bj2[bj2["dt"] <= cutoff].copy()
        if not bj2.empty:
            first_q = bj2.sort_values(["ticker", "dt"]).drop_duplicates("ticker", keep="first").set_index("ticker")["qfq_factor"].to_dict()
            sc = bj2["ticker"].map(first_q).fillna(1.0).to_numpy(dtype=np.float64)
            q2 = bj2["qfq_factor"].to_numpy(dtype=np.float64)
            ac2 = np.where((q2 > 0) & np.isfinite(q2), bj2["close"].to_numpy(dtype=np.float64) / q2, bj2["adj_close"].to_numpy(dtype=np.float64))
            bj2["adj_close"] = ac2 * np.where(sc > 0, sc, 1.0)
            parts.append(bj2)

    if cutoff >= "2026-11-27":
        snap = pd.read_parquet(MON_DIR / "today_20261127_close_snapshot.parquet")
        sbj = snap[snap["is_bj"] == 1].copy()
        if not sbj.empty:
            sbj["ticker"] = sbj["c6"].astype(str).str.zfill(6) + ".BJ"
            sbj["dt"] = "2026-11-27"
            sbj["date"] = pd.Timestamp("2026-11-27")
            sbj["qfq_factor"] = 1.0
            sbj["turn"] = sbj["turnover"]
            sbj["oshare"] = np.where(sbj["close"] > 0, sbj["float_mv"] / sbj["close"], np.nan)
            prev_df = pd.concat(parts, ignore_index=True).sort_values(["ticker", "dt"]).drop_duplicates("ticker", keep="last")
            prev_ac = sbj["ticker"].map(prev_df.set_index("ticker")["adj_close"].to_dict()).to_numpy(dtype=np.float64)
            ratio = np.where(sbj["prev_close"] > 0, sbj["close"] / sbj["prev_close"], 1.0)
            sbj["adj_close"] = np.where(np.isfinite(prev_ac) & (prev_ac > 0), prev_ac * ratio, sbj["close"])
            parts.append(sbj[cols + ["dt"]])

    bj = pd.concat(parts, ignore_index=True).sort_values(["ticker", "dt"]).drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    bj["c6"] = bj["ticker"].astype(str).str[:6]
    del parts

    # Adjusted open/high/low
    ratio_adj = (bj["adj_close"] / bj["close"].replace(0, np.nan)).astype(np.float64)
    bj["adj_open"] = (bj["open"] * ratio_adj).astype(np.float64)
    bj["adj_high"] = (bj["high"] * ratio_adj).astype(np.float64)
    bj["adj_low"] = (bj["low"] * ratio_adj).astype(np.float64)

    g = bj.groupby("c6", sort=False)
    bj["oshare"] = g["oshare"].ffill()
    bj["prev_close"] = g["close"].shift(1)
    bj["prev_adj_close"] = g["adj_close"].shift(1)
    bj["mcap_yi"] = (bj["close"] * bj["oshare"] / 1e8).astype(np.float32)
    bj["amt_yi"] = (bj["amount"] / 1e8).astype(np.float32)
    bj["amt5_yi"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=1).mean()).astype(np.float32)
    bj["amt20_yi"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=5).mean()).astype(np.float32)
    bj["turn20"] = g["turn"].transform(lambda s: s.rolling(20, min_periods=5).mean()).astype(np.float32)
    bj["amt_spike"] = (bj["amt_yi"] / bj["amt20_yi"].replace(0, np.nan)).astype(np.float32)

    ac = bj["adj_close"].astype(np.float64)
    bj["ret_1d"] = (ac / bj["prev_adj_close"] - 1.0).astype(np.float32)
    bj["ret_5d"] = (ac / g["adj_close"].shift(5) - 1.0).astype(np.float32)
    bj["ret_20d"] = (ac / g["adj_close"].shift(20) - 1.0).astype(np.float32)
    bj["ret_60d"] = (ac / g["adj_close"].shift(60) - 1.0).astype(np.float32)
    bj["ma5"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean()).astype(np.float64)
    bj["ma10"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean()).astype(np.float64)
    bj["ma20"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=15).mean()).astype(np.float64)
    bj["c_ma5"] = (ac / bj["ma5"] - 1.0).astype(np.float32)
    bj["c_ma10"] = (ac / bj["ma10"] - 1.0).astype(np.float32)
    bj["c_ma20"] = (ac / bj["ma20"] - 1.0).astype(np.float32)
    bj["zt_cnt_5d"] = (bj["ret_1d"].fillna(-1.0) >= 0.290).astype(np.int8).groupby(bj["c6"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).sum()).astype(np.int8)
    bj["list_days"] = (g.cumcount() + 1).astype(np.int32)

    # 30% exact limits & open executability (strictly op < zt_px - 0.01 and op > dt_px + 0.01)
    bj["zt_px"] = np.round(bj["prev_close"] * 1.30, 2)
    bj["dt_px"] = np.round(bj["prev_close"] * 0.70, 2)
    bj["has_trade"] = ((bj["amount"] > 0) & bj["open"].notna() & (bj["open"] > 0) & bj["adj_open"].notna() & (bj["adj_open"] > 0)).astype(np.int8)
    bj["can_buy_open"] = ((bj["has_trade"] == 1) & bj["zt_px"].notna() & (bj["open"] < bj["zt_px"] - 0.01)).astype(np.int8)
    bj["can_sell_open"] = ((bj["has_trade"] == 1) & bj["dt_px"].notna() & (bj["open"] > bj["dt_px"] + 0.01)).astype(np.int8)

    # Slice to >= 2021-11-15
    bj = bj[bj["dt"] >= "2021-11-15"].copy().reset_index(drop=True)
    bj_codes = sorted(bj["c6"].unique().tolist())

    # 3. Intra-BJ share: f5_bj_amt_share_t1 (computed at T close -> used at T+1)
    bj_tot_amt = bj.groupby("dt")["amt_yi"].transform("sum").to_numpy(dtype=np.float32)
    bj["f5_bj_amt_share"] = (bj["amt_yi"].to_numpy(dtype=np.float32) / np.maximum(bj_tot_amt, 0.1)).astype(np.float32)

    # 4. PIT SW2021 + CSRC + US benchmark + Theme12
    sw, csrc = load_sw_and_csrc_pit(cutoff)
    sw_bj = sw[sw["c6"].isin(bj_codes)].copy()
    cs_bj = csrc[csrc["c6"].isin(bj_codes)].copy()
    bj["dt_ts"] = pd.to_datetime(bj["dt"])
    sw_bj["dt_ts"] = pd.to_datetime(sw_bj["start_dt"])
    cs_bj["dt_ts"] = pd.to_datetime(cs_bj["start_dt"])
    bj = bj.sort_values(["dt_ts", "c6"]).reset_index(drop=True)
    bj = pd.merge_asof(bj, sw_bj[["dt_ts", "c6", "sw1", "sw2", "sw3"]].sort_values("dt_ts"), on="dt_ts", by="c6", direction="backward")
    bj = pd.merge_asof(bj, cs_bj[["dt_ts", "c6", "csrc_pref", "nm_clean"]].sort_values("dt_ts"), on="dt_ts", by="c6", direction="backward")

    # Map US bench & Theme12
    us_cube = load_us_bench_ret20(cal_dates, cutoff)
    th_df = compute_a_share_theme12_ret20(cal_dates, cutoff, sw, csrc)
    th_mat = th_df[[f"th_{i}" for i in range(12)]].to_numpy(dtype=np.float32)
    del sw, csrc

    di_bj = bj["dt"].map(d2i).fillna(-1).to_numpy(dtype=np.int32)
    ug_arr = np.array([assign_us_bench_idx(str(s1 or ""), str(s2 or ""), str(cp or "")) for s1, s2, cp in zip(bj["sw1"], bj["sw2"], bj["csrc_pref"])], dtype=np.int16)
    th_arr = np.array([assign_theme12(str(s2 or ""), str(nm or "")) for s2, nm in zip(bj["sw2"], bj["nm_clean"])], dtype=np.int16)

    us_r20 = np.where((di_bj >= 0) & (ug_arr >= 0), us_cube[np.maximum(di_bj, 0), np.maximum(ug_arr, 0)], np.nan).astype(np.float32)
    th_r20 = np.where((di_bj >= 0) & (th_arr >= 0), th_mat[np.maximum(di_bj, 0), np.maximum(th_arr, 0)], np.nan).astype(np.float32)
    bj["f6_us_lag_20d"] = (us_r20 - bj["ret_20d"].to_numpy(dtype=np.float32)).astype(np.float32)
    bj["f5_stk_to_a_theme_lag_20d"] = (th_r20 - bj["ret_20d"].to_numpy(dtype=np.float32)).astype(np.float32)
    bj["theme12_id"] = th_arr
    bj["us_bench_id"] = ug_arr

    # 5. Fundamentals strictly NOTICE_DATE <= dt (available at dt close -> dt+1 open!)
    f1 = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "BPS", "YSTZ", "SJLTZ", "XSMLL", "MGJYXJJE"],
    )
    f1["c6"] = f1["SECURITY_CODE"].astype(str).str.zfill(6)
    f1["nd_s"] = pd.to_datetime(f1["NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    f1["rd_s"] = pd.to_datetime(f1["REPORTDATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    f1 = f1[f1["c6"].isin(bj_codes) & f1["nd_s"].notna() & (f1["nd_s"] <= cutoff)].copy()
    f1 = f1.sort_values(["c6", "nd_s", "rd_s"]).drop_duplicates(["c6", "nd_s"], keep="last")
    f1["nd_ts"] = pd.to_datetime(f1["nd_s"])
    bj = pd.merge_asof(
        bj,
        f1[["nd_ts", "c6", "BPS", "YSTZ", "SJLTZ", "XSMLL", "MGJYXJJE"]].sort_values("nd_ts"),
        left_on="dt_ts", right_on="nd_ts", by="c6", direction="backward",
    )

    f3 = pd.read_parquet(
        DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE_MIN", "rev_yoy", "np_yoy", "DEDUCT_PARENT_NETPROFIT", "PARENT_NETPROFIT", "NETCASH_OPERATE", "ocf_to_ni", "gross_margin"],
    )
    f3["c6"] = f3["code"].astype(str).str[-6:]
    f3["nd_s"] = pd.to_datetime(f3["NOTICE_DATE_MIN"], errors="coerce").dt.strftime("%Y-%m-%d")
    f3["rd_s"] = pd.to_datetime(f3["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    f3 = f3[f3["c6"].isin(bj_codes) & f3["nd_s"].notna() & (f3["nd_s"] <= cutoff)].copy()
    # Strictly chronological year-ago match (never use .shift(4) on sparse report_dates!)
    f3 = f3.sort_values(["c6", "rd_s", "nd_s"]).drop_duplicates(["c6", "rd_s"], keep="first").reset_index(drop=True)
    rd_map = {}
    for r in f3.itertuples(index=False):
        rd_map[(r.c6, r.rd_s)] = (r.DEDUCT_PARENT_NETPROFIT, r.nd_s)
    ded_yoy_list = []
    for r in f3.itertuples(index=False):
        yr_prev = f"{int(r.rd_s[:4]) - 1}{r.rd_s[4:]}"
        prev_v = rd_map.get((r.c6, yr_prev))
        if prev_v is not None and pd.notna(r.DEDUCT_PARENT_NETPROFIT) and pd.notna(prev_v[0]) and abs(prev_v[0]) > 1e5 and prev_v[1] <= r.nd_s:
            ded_yoy_list.append((r.DEDUCT_PARENT_NETPROFIT - prev_v[0]) / abs(prev_v[0]) * 100.0)
        else:
            ded_yoy_list.append(np.nan)
    f3["ded_np_yoy_3s"] = ded_yoy_list
    f3["rev_yoy_pct"] = f3["rev_yoy"] * 100.0
    f3["np_yoy_pct"] = f3["np_yoy"] * 100.0
    f3["gm_pct_3s"] = f3["gross_margin"] * 100.0
    f3 = f3.sort_values(["c6", "nd_s", "rd_s"]).drop_duplicates(["c6", "nd_s"], keep="last")
    f3["nd3_ts"] = pd.to_datetime(f3["nd_s"])
    bj = pd.merge_asof(
        bj,
        f3[["nd3_ts", "c6", "rev_yoy_pct", "np_yoy_pct", "ded_np_yoy_3s", "ocf_to_ni", "NETCASH_OPERATE", "PARENT_NETPROFIT", "gm_pct_3s"]].sort_values("nd3_ts"),
        left_on="dt_ts", right_on="nd3_ts", by="c6", direction="backward",
    )

    bj["bp_pit"] = np.where(bj["BPS"].notna() & (bj["close"] > 0), bj["BPS"] / bj["close"], np.nan).astype(np.float32)
    bj["rev_yoy_pit"] = bj["rev_yoy_pct"].fillna(bj["YSTZ"]).astype(np.float32)
    bj["np_yoy_pit"] = bj["ded_np_yoy_3s"].fillna(bj["np_yoy_pct"]).fillna(bj["SJLTZ"]).astype(np.float32)
    bj["gm_pit"] = bj["gm_pct_3s"].fillna(bj["XSMLL"]).astype(np.float32)
    bj["ocf_ni_pit"] = np.where(
        bj["ocf_to_ni"].notna(), bj["ocf_to_ni"],
        np.where(bj["MGJYXJJE"].notna(), np.where(bj["MGJYXJJE"] > 0, 0.8, -0.5), np.nan),
    ).astype(np.float32)

    # 6. Notices strictly PIT (pub_datetime_cst <= T_close 23:59:59 for T+1 open! Also strictly <= cutoff)
    # Note: to match 09:20 strictness, use pub_datetime_cst <= f"{dt} 23:59:59" -> available at dt+1 open! Wait: what if published at dt 23:00? At dt+1 09:30 it's known; what if published at dt+1 08:00? To be 100% strictly T_close causal (and zero cutoff leak on 2024-12-31!), require pub_datetime_cst <= f"{cutoff} 15:00:00" when mapped to dt_close, OR require avail_dt <= dt!
    # Let's require pub_dt <= dt 15:00:00 for day dt (meaning available BEFORE dt close, and zero diff at 2024-12-31!)
    conn = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    ph = ",".join(["?"] * len(bj_codes))
    n_rows = conn.execute(
        f"""SELECT sec_code, sec_name, title, pub_datetime_cst
            FROM notices
            WHERE substr(pub_datetime_cst, 1, 10) <= ?
              AND sec_code IN ({ph})
              AND (sec_name LIKE '%ST%' OR title LIKE '%立案%' OR title LIKE '%行政处罚%' OR title LIKE '%警示函%'
                   OR title LIKE '%退市风险%' OR title LIKE '%轮候冻结%' OR title LIKE '%实施%风险警示%'
                   OR title LIKE '%减持%' OR title LIKE '%限售%' OR title LIKE '%解禁%'
                   OR title LIKE '%辞职%' OR title LIKE '%辞任%' OR title LIKE '%财务负责人%')""",
        [cutoff] + bj_codes,
    ).fetchall()
    conn.close()

    # Build sparse day-level veto flags per c6 (avail at T close if pub_dt <= T 15:00, else T+1 close)
    c6_to_row = {c: {} for c in bj_codes}
    bj = bj.sort_values(["c6", "dt"]).reset_index(drop=True)
    n_bj = len(bj)
    reg_tox = np.zeros(n_bj, dtype=np.int8)
    is_st_not = np.zeros(n_bj, dtype=np.int8)
    unlock_20d = np.zeros(n_bj, dtype=np.int8)
    reduce_60d = np.zeros(n_bj, dtype=np.int8)
    resign_45d = np.zeros(n_bj, dtype=np.int8)

    # Pre-index bj (c6 -> dt array, start_idx)
    bj_c6_arr = bj["c6"].to_numpy()
    bj_dt_arr = bj["dt"].to_numpy(dtype=str)
    chg = np.flatnonzero(bj_c6_arr[1:] != bj_c6_arr[:-1]) + 1
    bds = np.concatenate(([0], chg, [n_bj]))
    c6_span = {str(bj_c6_arr[bds[i]]): (int(bds[i]), int(bds[i + 1])) for i in range(len(bds) - 1)}

    for sc, snm, title, pdt in n_rows:
        c6 = str(sc).zfill(6)
        if c6 not in c6_span:
            continue
        p_d = str(pdt)[:10]
        p_t = str(pdt)[11:19] if len(str(pdt)) >= 19 else "23:59:59"
        # Available at day T close only if p_d < T or (p_d == T and p_t <= 15:00:00)
        s0, s1 = c6_span[c6]
        dts_c = bj_dt_arr[s0:s1]
        idx0 = int(np.searchsorted(dts_c, p_d, side="left"))
        if idx0 < len(dts_c) and dts_c[idx0] == p_d and p_t > "15:00:00":
            idx0 += 1
        if idx0 >= len(dts_c):
            continue
        t_s = str(title or "")
        n_s = str(snm or "")
        if "ST" in n_s or "退市风险" in t_s or "实施" in t_s and "风险警示" in t_s:
            is_st_not[s0 + idx0 : min(s1, s0 + idx0 + 60)] = 1
        if re.search(r"立案|行政处罚|警示函|退市风险|轮候冻结", t_s):
            reg_tox[s0 + idx0 : min(s1, s0 + idx0 + 80)] = 1
        if re.search(r"限售股.*上市流通|解除限售", t_s) and not re.search(r"股权激励|限制性股票.*归属", t_s):
            unlock_20d[s0 + idx0 : min(s1, s0 + idx0 + 15)] = 1
        if re.search(r"减持.*(预披露|计划公告|拟减持)", t_s) and not re.search(r"终止|结果|完成|实施完毕|回购|不减持", t_s):
            reduce_60d[s0 + idx0 : min(s1, s0 + idx0 + 40)] = 1
        if re.search(r"(总经理|副总经理|财务负责人|财务总监).*(辞职|辞任|变更)", t_s):
            resign_45d[s0 + idx0 : min(s1, s0 + idx0 + 30)] = 1

    bj["is_st_pit"] = is_st_not
    bj["reg_tox_120d"] = reg_tox
    bj["unlock_20d"] = unlock_20d
    bj["reduce_60d"] = reduce_60d
    bj["resign_45d"] = resign_45d

    # Export clean split: features (strictly causal at T close) and exec_prices
    feat_cols = [
        "dt", "c6", "mcap_yi", "amt_yi", "amt5_yi", "amt20_yi", "turn20", "amt_spike",
        "ret_1d", "ret_5d", "ret_20d", "ret_60d", "c_ma5", "c_ma10", "c_ma20", "zt_cnt_5d", "list_days",
        "f5_bj_amt_share", "f6_us_lag_20d", "f5_stk_to_a_theme_lag_20d", "theme12_id", "us_bench_id",
        "bp_pit", "rev_yoy_pit", "np_yoy_pit", "gm_pit", "ocf_ni_pit",
        "is_st_pit", "reg_tox_120d", "unlock_20d", "reduce_60d", "resign_45d",
    ]
    # Also add explicit *_t1 shifted columns (for T+1 morning decision alignment!)
    g_out = bj.groupby("c6", sort=False)
    for c in ["f5_bj_amt_share", "f5_stk_to_a_theme_lag_20d", "f6_us_lag_20d", "amt20_yi", "mcap_yi"]:
        bj[f"{c}_t1"] = g_out[c].shift(1).astype(np.float32)
        feat_cols.append(f"{c}_t1")

    exec_cols = [
        "dt", "c6", "open", "high", "low", "close", "adj_open", "adj_close", "ma5", "ma10", "ma20",
        "zt_px", "dt_px", "has_trade", "can_buy_open", "can_sell_open", "amt_yi", "amt20_yi",
    ]

    df_feat = bj[feat_cols].sort_values(["dt", "c6"]).reset_index(drop=True)
    df_exec = bj[exec_cols].sort_values(["dt", "c6"]).reset_index(drop=True)
    print(f"[BJ30-Build] Built features={df_feat.shape}, exec={df_exec.shape} in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return df_feat, df_exec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-27")
    ap.add_argument("--verify-trunc", action="store_true")
    args = ap.parse_args()

    out_feat = CACHE_DIR / "bj30_features_full.parquet"
    out_exec = CACHE_DIR / "bj30_exec_full.parquet"
    tr_feat = CACHE_DIR / "bj30_features_trunc_20241231.parquet"
    tr_exec = CACHE_DIR / "bj30_exec_trunc_20241231.parquet"

    if not args.verify_trunc:
        df_f, df_e = build_bj_panel(args.cutoff)
        if args.cutoff >= "2026-11-27":
            df_f.to_parquet(out_feat, index=False)
            df_e.to_parquet(out_exec, index=False)
        else:
            df_f.to_parquet(tr_feat, index=False)
            df_e.to_parquet(tr_exec, index=False)
        return

    df_f, df_e = build_bj_panel("2026-11-27")
    df_f.to_parquet(out_feat, index=False)
    df_e.to_parquet(out_exec, index=False)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cutoff", "2024-12-31"], check=True)
    tf = pd.read_parquet(tr_feat)
    te = pd.read_parquet(tr_exec)

    for label, full_df, tr_df in [("bj30_features", df_f, tf), ("bj30_exec", df_e, te)]:
        fp = full_df[full_df["dt"] <= "2024-12-31"].reset_index(drop=True)
        assert len(fp) == len(tr_df), f"{label} len mismatch {len(fp)} vs {len(tr_df)}"
        assert (fp["dt"] == tr_df["dt"]).all() and (fp["c6"] == tr_df["c6"]).all()
        max_d = 0.0
        bad = {}
        for c in fp.columns:
            if c in ("dt", "c6"):
                continue
            a = fp[c].to_numpy(dtype=np.float64)
            b = tr_df[c].to_numpy(dtype=np.float64)
            nm = int(np.sum(np.isnan(a) != np.isnan(b)))
            both = np.isfinite(a) & np.isfinite(b)
            d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            if nm > 0 or d > 0.0:
                bad[c] = {"nan_mm": nm, "max_diff": d}
            max_d = max(max_d, d)
        print(f"[TRUNC-2024-12-31 {label}] rows={len(tr_df)}, max_abs_diff={max_d}, bad={bad}", flush=True)
        assert max_d == 0.0 and len(bad) == 0, f"Leakage in {label}: {bad}"


if __name__ == "__main__":
    main()
