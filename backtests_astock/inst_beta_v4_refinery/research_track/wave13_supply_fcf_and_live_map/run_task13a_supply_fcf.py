#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 13 Task 13A: Industry Supply-Side Contraction, True FCF Cash Cows,
True Dividends, True Buybacks/Insider Buying, and Bear-Market Ballast (PIT 2016-2026).

Engineering & PIT Iron Laws:
- Single-threaded BLAS/Arrow (OMP/OPENBLAS/MKL=1, pa cpu/io=1), Peak RSS strictly < 2.0 GB
- ZERO akshare, ZERO yfinance; SQLite reads strictly ?mode=ro with uri=True
- Train Window: 2016-01-01 .. 2024-12-31 (2015 warmup; entry_idx + H <= 2024-12-31)
- Blind OOS Window: 2025-01-01 .. 2026-11-27 (entry_idx + H <= 2026-11-27; frozen directions from Train)
- Execution: Signal EOD T -> Entry T+1 adj_open -> Exit T+1+H adj_close, 30 bps round-trip friction
- Universe: a_daily + a_delisted_daily (zero survivorship bias), exclude isST==1, listing_days<120,
  amt20<1.0 yi, and T+1 one-word limit-ups
- 100% sector-agnostic symmetric rules across 5 super-sectors, zero D8 consensus targets/ratings
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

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
sys.dont_write_bytecode = True

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
CN_PRICE_DIR = DATA_DIR / "cn_hk_price_db"
STMT_PARQ = DATA_DIR / "a_three_statements_pit_2015_2026.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
SW_PARQ = SIM / "backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
CSI_WARM_PARQ = SIM / "output/extreme_commodities_3ring_backtest_20261125/data_cache/csi300.parquet"

OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave13_supply_fcf_and_live_map"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUT_DIR / "log_task13a_supply_fcf.log"
STATS_JSON = OUT_DIR / "supply_fcf_stats.json"
FACTORS_JSON = OUT_DIR / "supply_fcf_dividend_factors_40.json"

FRICTION_RT = 0.0030
TRAIN_END = "2024-12-31"
OOS_START = "2025-01-01"
OOS_END = "2026-11-27"
CNINFO_TR_START = "2021-01-04"
CNINFO_TR_END = "2021-06-30"

SUPER_SECTORS = [
    ("Resources_Energy", ["煤炭", "石油石化", "有色金属", "基础化工", "钢铁"]),
    ("Consumer_Staples", ["食品饮料", "家用电器", "农林牧渔", "纺织服饰", "轻工制造", "商贸零售", "社会服务", "美容护理"]),
    ("Financials_Utilities_Div", ["银行", "非银金融", "房地产", "公用事业", "交通运输", "环保", "综合"]),
    ("Industrials_Mfg", ["电力设备", "机械设备", "国防军工", "汽车", "建筑材料", "建筑装饰"]),
    ("Tech_Pharma", ["电子", "计算机", "通信", "传媒", "医药生物"]),
]
SW1_TO_SUPER = {s1: i for i, (_, lst) in enumerate(SUPER_SECTORS) for s1 in lst}

SW2014_P4 = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"), "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"), "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"),
    "2603": ("机械设备", "轨交设备Ⅱ"), "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"), "2801": ("汽车", "乘用车"),
    "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"), "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"),
    "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"), "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"), "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"),
    "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"), "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"), "4101": ("公用事业", "电力"),
    "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"), "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"),
    "4203": ("交通运输", "航空机场"), "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"), "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"), "4601": ("社会服务", "酒店餐饮"),
    "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"), "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"), "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "光伏设备"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"), "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"),
    "7203": ("传媒", "影视院线"), "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}
SW_P2 = {
    "11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子", "28": "汽车", "33": "家用电器",
    "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "45": "商贸零售", "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机", "72": "传媒",
    "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')} | RSS={rss_mb():.1f}MB] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def mk_mm(tmp_dir: Path, name: str, shape: tuple[int, ...], dtype, fill=None) -> np.ndarray:
    arr = np.lib.format.open_memmap(str(tmp_dir / f"{name}.npy"), mode="w+", dtype=dtype, shape=shape)
    if fill is not None:
        arr[:] = fill
    return arr


def close_rm_mm(tmp_dir: Path, arr, name: str) -> None:
    try:
        if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
            arr.flush()
    except Exception:
        pass
    (tmp_dir / f"{name}.npy").unlink(missing_ok=True)


def load_csi300_series(cn_dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    warm = pd.read_parquet(CSI_WARM_PARQ)
    warm["date"] = pd.to_datetime(warm.index).strftime("%Y-%m-%d")
    warm = warm[["date", "csi300_open", "csi300_close"]].copy()
    pb = pd.read_parquet(PB_PARQ, columns=["date", "csi300_open", "csi300_close"]).copy()
    pb["date"] = pb["date"].astype(str).str[:10]
    comb = pd.concat([warm[warm["date"] < "2016-01-01"], pb], ignore_index=True)
    comb = comb.drop_duplicates("date", keep="last").set_index("date").reindex(cn_dates).ffill()
    return comb["csi300_open"].to_numpy(np.float64), comb["csi300_close"].to_numpy(np.float64)


def build_base_and_fwd(tmp_dir: Path) -> dict:
    """
    Ultra-low-RSS (<1.5 GB) streaming loader:
    - Phase 1: Stream price files (no raw_h/raw_l matrices; store 1-byte is_one_word flag) + isST/tsh
    - Phase 2: Compute chunked derived price/dividend/forward-return matrices, then unmap & free ALL scratch!
    - Phase 3: Load pe_pit, pb_pit, mv_yi AFTER scratch is freed (eliminates simultaneous memory overlap)
    - Store 1D benchmark vectors csi_r60/120 & ew_r60/120 instead of 4 redundant 63MB matrices!
    """
    t_lo = pd.Timestamp("2015-01-01")
    t_hi = pd.Timestamp(OOS_END)
    vp = ("000", "001", "002", "003", "600", "601", "603", "605", "300", "301", "302", "688", "689")

    date_set, ticker_set = set(), set()
    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(CN_PRICE_DIR / fn)
        for bi, b in enumerate(pf.iter_batches(batch_size=40_000, columns=["date", "ticker"])):
            df = b.to_pandas()
            df = df[(df["date"] >= t_lo) & (df["date"] <= t_hi)]
            if not df.empty:
                date_set.update(df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
                ticker_set.update(df["ticker"].unique().tolist())
            if bi % 10 == 0:
                pa.default_memory_pool().release_unused()
        del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    dates = sorted(date_set)
    tickers = sorted([t for t in ticker_set if t[:3] in vp])
    n_s, n_t = len(tickers), len(dates)
    dates_arr = np.array(dates, dtype="<U10")
    d2t = {d: i for i, d in enumerate(dates)}
    tk2s = {t: i for i, t in enumerate(tickers)}
    codes = [t[:6] for t in tickers]
    c2s = {c: i for i, c in enumerate(codes)}
    log(f"Base panel universe: n_stocks={n_s}, n_dates={n_t} [{dates[0]}..{dates[-1]}]")

    # Scratch arrays (Phase 1 -> deleted before Phase 3!)
    is_ow = np.zeros((n_s, n_t), dtype=bool)
    raw_o = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_c = np.full((n_s, n_t), np.nan, dtype=np.float32)
    adj_o = np.full((n_s, n_t), np.nan, dtype=np.float32)
    adj_c = np.full((n_s, n_t), np.nan, dtype=np.float32)
    amt = np.full((n_s, n_t), np.nan, dtype=np.float32)
    oshare = np.full((n_s, n_t), np.nan, dtype=np.float32)

    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(CN_PRICE_DIR / fn)
        for bi, b in enumerate(pf.iter_batches(batch_size=30_000, columns=["date", "ticker", "open", "high", "low", "close", "amount", "oshare", "qfq_factor"])):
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
            rh = sub["high"].to_numpy(np.float32)
            rl = sub["low"].to_numpy(np.float32)
            rc = sub["close"].to_numpy(np.float32)
            qf = sub["qfq_factor"].to_numpy(np.float32)
            is_ow[si, ti] = np.isfinite(ro) & np.isfinite(rh) & np.isfinite(rl) & (ro >= rh * 0.999) & (rl >= rh * 0.999)
            raw_o[si, ti] = ro
            raw_c[si, ti] = rc
            ok_q = np.isfinite(qf) & (qf > 0)
            adj_o[si, ti] = np.where(ok_q, ro / np.where(ok_q, qf, 1.0), np.float32(np.nan))
            adj_c[si, ti] = np.where(ok_q, rc / np.where(ok_q, qf, 1.0), np.float32(np.nan))
            amt[si, ti] = (sub["amount"].to_numpy(np.float64) / 1e8).astype(np.float32)
            oshare[si, ti] = (sub["oshare"].to_numpy(np.float64) / 1e8).astype(np.float32)
            if bi % 15 == 0:
                pa.default_memory_pool().release_unused()
        del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Load only isST and total_shares first (pe/pb/mv loaded in Phase 3 after scratch freed!)
    isst = np.zeros((n_s, n_t), dtype=np.int8)
    tsh_yi = np.full((n_s, n_t), np.nan, dtype=np.float32)
    pf = pq.ParquetFile(VAL_PARQ)
    for bi, b in enumerate(pf.iter_batches(batch_size=40_000, columns=["date", "code", "isST", "total_shares"])):
        df = b.to_pandas()
        df["d"] = df["date"].astype(str).str[:10]
        df = df[(df["d"] >= "2015-01-01") & (df["d"] <= OOS_END)]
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
        tsh_yi[si, ti] = (sub["total_shares"].to_numpy(np.float64) / 1e8).astype(np.float32)
        if bi % 15 == 0:
            pa.default_memory_pool().release_unused()
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Load SW2014 + SW2021 PIT industry mapping
    sw = pd.read_parquet(SW_PARQ, columns=["code", "industry_code", "sw1", "sw2", "start_date", "end_date"])
    sw["s"] = sw["code"].astype(str).str.zfill(6).map(c2s).fillna(-1).astype(np.int32)
    sw = sw[sw["s"] >= 0].copy()
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1_l, s2_l, ic_l = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1_l[i]) or not s1_l[i]:
            a, b = SW2014_P4.get(ic_l[i][:4], (SW_P2.get(ic_l[i][:2], "未知"), SW_P2.get(ic_l[i][:2], "未知")))
            s1_l[i], s2_l[i] = a, b
    sw["sw1"], sw["sw2"] = s1_l, s2_l
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw.sort_values(["s", "sd"]).reset_index(drop=True)

    sw2_vocab = sorted(sw["sw2"].dropna().unique().tolist())
    sw2_to_id = {k: i for i, k in enumerate(sw2_vocab)}
    super_id_mat = np.full((n_s, n_t), -1, dtype=np.int8)
    sw2_id_mat = np.full((n_s, n_t), -1, dtype=np.int16)
    for r in sw.itertuples(index=False):
        sup_id = SW1_TO_SUPER.get(r.sw1, -1)
        s2id = sw2_to_id.get(r.sw2, -1)
        t0_sw = int(np.searchsorted(dates_arr, r.sd, side="left"))
        t1_sw = min(int(np.searchsorted(dates_arr, r.ed, side="right")), n_t)
        if t1_sw > t0_sw and t0_sw < n_t:
            if sup_id >= 0:
                super_id_mat[r.s, t0_sw:t1_sw] = sup_id
            if s2id >= 0:
                sw2_id_mat[r.s, t0_sw:t1_sw] = s2id
    del sw
    gc.collect()

    is_star = np.array([c[:3] in ("688", "689") for c in codes], dtype=bool)
    is_chinext = np.array([c[:3] in ("300", "301", "302") for c in codes], dtype=bool)
    cn20_t = int(np.searchsorted(dates_arr, "2020-08-24", side="left"))
    t_eval0 = int(np.searchsorted(dates_arr, "2016-01-01", side="left"))
    t_train_end = int(np.searchsorted(dates_arr, TRAIN_END, side="right")) - 1
    t_oos_start = int(np.searchsorted(dates_arr, OOS_START, side="left"))

    buyable_t = np.zeros((n_s, n_t), dtype=bool)
    elig_base = np.zeros((n_s, n_t), dtype=bool)
    pos_120d = np.full((n_s, n_t), np.nan, dtype=np.float16)
    ret_60d = np.full((n_s, n_t), np.nan, dtype=np.float16)
    vol_60d = np.full((n_s, n_t), np.nan, dtype=np.float16)
    max_dd_120d = np.full((n_s, n_t), np.nan, dtype=np.float16)
    dat12 = np.zeros((n_s, n_t), dtype=np.float32)
    f60 = np.full((n_s, n_t), np.nan, dtype=np.float16)
    f120 = np.full((n_s, n_t), np.nan, dtype=np.float16)
    rc_tsh_mv = np.full((n_s, n_t), np.nan, dtype=np.float32)

    for s0 in range(0, n_s, 500):
        s1 = min(n_s, s0 + 500)
        bs = s1 - s0
        ro_b = raw_o[s0:s1]
        rc_b = raw_c[s0:s1]
        ao_b = adj_o[s0:s1]
        ac_b = adj_c[s0:s1]
        am_b = amt[s0:s1]
        ow_b = is_ow[s0:s1]
        os_b = oshare[s0:s1].astype(np.float64)
        ts_b = tsh_yi[s0:s1].astype(np.float64)

        val_b = np.isfinite(ac_b) & (ac_b > 0) & np.isfinite(am_b) & (am_b > 0)

        uup_b = np.zeros((bs, n_t), dtype=bool)
        udn_b = np.zeros((bs, n_t), dtype=bool)
        star_b, chin_b = is_star[s0:s1], is_chinext[s0:s1]
        for t in range(1, n_t):
            is20 = star_b | (chin_b & (t >= cn20_t))
            tu = np.where(is20, 1.195, 1.095)
            td = np.where(is20, 0.805, 0.905)
            pc = rc_b[:, t - 1]
            ok = np.isfinite(pc) & (pc > 0) & np.isfinite(ro_b[:, t])
            uup_b[:, t] = ow_b[:, t] & ok & (ro_b[:, t] >= pc * tu)
            udn_b[:, t] = ow_b[:, t] & ok & (ro_b[:, t] <= pc * td)

        ac_ff = np.full((bs, n_t), np.nan, dtype=np.float32)
        rc_ff = np.full((bs, n_t), np.nan, dtype=np.float64)
        os_ff = np.full((bs, n_t), np.nan, dtype=np.float64)
        ts_ff = np.full((bs, n_t), np.nan, dtype=np.float64)
        ld_b = np.zeros((bs, n_t), dtype=np.int16)

        c_ac = np.full(bs, np.nan, dtype=np.float32)
        c_rc = np.full(bs, np.nan, dtype=np.float64)
        c_os = np.full(bs, np.nan, dtype=np.float64)
        c_ts = np.full(bs, np.nan, dtype=np.float64)
        cnt = np.zeros(bs, dtype=np.int16)
        for t in range(n_t):
            v = val_b[:, t]
            c_ac[v] = ac_b[v, t]
            c_rc[v] = rc_b[v, t]
            vo = v & np.isfinite(os_b[:, t]) & (os_b[:, t] > 0)
            c_os[vo] = os_b[vo, t]
            vt = np.isfinite(ts_b[:, t]) & (ts_b[:, t] > 0)
            c_ts[vt] = ts_b[vt, t]
            cnt = np.where(v, np.minimum(cnt + 1, 30000), cnt)
            ac_ff[:, t] = c_ac
            rc_ff[:, t] = c_rc
            os_ff[:, t] = c_os
            ts_ff[:, t] = c_ts
            ld_b[:, t] = cnt
            if t > 0:
                m_st = (isst[s0:s1, t] == 0) & (isst[s0:s1, t - 1] == 1) & (~np.isfinite(ts_b[:, t]))
                if np.any(m_st):
                    isst[s0:s1, t][m_st] = 1
        rc_tsh_mv[s0:s1] = (rc_ff * ts_ff).astype(np.float32)

        am_ok = val_b & (am_b > 0)
        cs_ax = np.cumsum(np.where(am_ok, am_b.astype(np.float64), 0.0), axis=1)
        cs_ac = np.cumsum(am_ok.astype(np.int32), axis=1)
        amt20_b = np.full((bs, n_t), np.nan, dtype=np.float32)
        for t in range(n_t):
            lo = t - 20
            c_n = cs_ac[:, t] - (cs_ac[:, lo] if lo >= 0 else 0)
            sx = cs_ax[:, t] - (cs_ax[:, lo] if lo >= 0 else 0.0)
            g = c_n >= 15
            if np.any(g):
                amt20_b[g, t] = (sx[g] / c_n[g]).astype(np.float32)

        eb = val_b & (isst[s0:s1] == 0) & (ld_b >= 120)
        elig_base[s0:s1] = eb
        elig_liq_b = eb & np.isfinite(amt20_b) & (amt20_b >= 1.0)
        for t in range(t_eval0, n_t - 2):
            t_ent = t + 1
            buyable_t[s0:s1, t] = elig_liq_b[:, t] & val_b[:, t_ent] & np.isfinite(ao_b[:, t_ent]) & (ao_b[:, t_ent] > 0) & (~uup_b[:, t_ent]) & (super_id_mat[s0:s1, t] >= 0)

        r1_b = np.full((bs, n_t), np.nan, dtype=np.float32)
        r1_b[:, 1:] = np.where(val_b[:, 1:] & np.isfinite(ac_ff[:, :-1]), ac_b[:, 1:] / np.maximum(ac_ff[:, :-1], 1e-6) - 1.0, np.float32(np.nan))
        r60_b = np.where(val_b[:, 60:] & np.isfinite(ac_ff[:, :-60]), ac_b[:, 60:] / np.maximum(ac_ff[:, :-60], 1e-6) - 1.0, np.float32(np.nan))
        ret_60d[s0:s1, 60:] = np.clip(r60_b, -1.0, 50.0).astype(np.float16)

        df_ac = pd.DataFrame(ac_ff.T)
        hi120 = df_ac.rolling(120, min_periods=40).max().to_numpy(dtype=np.float32).T
        lo120 = df_ac.rolling(120, min_periods=40).min().to_numpy(dtype=np.float32).T
        pos_120d[s0:s1] = np.clip((ac_b - lo120) / np.maximum(hi120 - lo120, np.float32(1e-4)), 0.0, 1.0).astype(np.float16)
        max_dd_120d[s0:s1] = np.clip(np.maximum(0.0, 1.0 - ac_ff / np.maximum(hi120, np.float32(1e-4))), 0.0, 1.0).astype(np.float16)
        vol_60d[s0:s1] = np.clip(pd.DataFrame(r1_b.T).rolling(60, min_periods=30).std().to_numpy(dtype=np.float32).T * np.float32(np.sqrt(252.0)), 0.0, 20.0).astype(np.float16)

        sh_b = np.where(np.isfinite(ts_ff) & (ts_ff > 0), ts_ff, os_ff)
        ratio = np.where((rc_ff > 0) & (ac_ff > 0), ac_ff.astype(np.float64) / np.maximum(rc_ff, 1e-9), np.nan)
        log_r = np.log(ratio)
        d_log = np.zeros_like(log_r)
        d_log[:, 1:] = log_r[:, 1:] - log_r[:, :-1]
        osh_chg5 = np.zeros_like(os_ff)
        tsh_chg5 = np.zeros_like(ts_ff)
        if n_t > 12:
            osh_chg5[:, 5:-5] = np.abs(os_ff[:, 10:] / np.maximum(os_ff[:, :-10], 1e-6) - 1.0)
            tsh_chg5[:, 5:-5] = np.abs(ts_ff[:, 10:] / np.maximum(ts_ff[:, :-10], 1e-6) - 1.0)
        split_flag = (np.nan_to_num(osh_chg5, nan=0.0) > 0.025) | (np.nan_to_num(tsh_chg5, nan=0.0) > 0.025)
        cash_pct = np.where((d_log > 0.0005) & (d_log <= 0.15) & (~split_flag) & val_b, 1.0 - np.exp(-d_log), 0.0)
        prev_rc = np.ones_like(rc_ff)
        prev_sh = np.ones_like(sh_b)
        prev_rc[:, 1:] = rc_ff[:, :-1]
        prev_sh[:, 1:] = sh_b[:, :-1]
        div_yi_day = np.where(cash_pct > 0, cash_pct * prev_rc * prev_sh, 0.0)
        div_yi_day = np.where(np.isfinite(div_yi_day) & (div_yi_day >= 0) & (div_yi_day < 5000.0), div_yi_day, 0.0)

        cs_div = np.cumsum(div_yi_day, axis=1)
        d_y1 = np.zeros_like(cs_div)
        d_y1[:, 252:] = cs_div[:, 252:] - cs_div[:, :-252]
        d_y1[:, :252] = cs_div[:, :252]
        dat12[s0:s1] = d_y1.astype(np.float32)

        for t in range(t_eval0, n_t - 2):
            b_ok = buyable_t[s0:s1, t]
            if not np.any(b_ok):
                continue
            t_ent = t + 1
            is_train = t <= t_train_end
            if (not is_train) and (t < t_oos_start):
                continue
            max_ex = t_train_end if is_train else (n_t - 1)
            ent_px = ao_b[b_ok, t_ent]
            for H, f_r in ((60, f60), (120, f120)):
                t_ex = t_ent + H
                if t_ex > max_ex:
                    continue
                ex_px = np.where(val_b[b_ok, t_ex] & (~udn_b[b_ok, t_ex]), ac_b[b_ok, t_ex], np.nan)
                for k in range(1, 6):
                    need = ~np.isfinite(ex_px)
                    if not np.any(need) or (t_ex + k > max_ex):
                        break
                    tk = t_ex + k
                    cand = np.where(val_b[b_ok, tk] & (~udn_b[b_ok, tk]), ac_b[b_ok, tk], np.nan)
                    ex_px = np.where(need, cand, ex_px)
                still_na = ~np.isfinite(ex_px)
                if np.any(still_na):
                    ex_px = np.where(still_na, ac_ff[b_ok, min(t_ex + 5, max_ex)], ex_px)
                f_r[s0:s1, t][b_ok] = np.clip(ex_px / ent_px - 1.0 - FRICTION_RT, -0.99, 50.0).astype(np.float16)

    # Free ALL Phase 1-2 scratch BEFORE loading pe_pit, pb_pit, mv_yi!
    del is_ow, raw_o, raw_c, adj_o, adj_c, amt, oshare, tsh_yi, isst
    gc.collect()

    pe_pit = np.full((n_s, n_t), np.nan, dtype=np.float16)
    pb_pit = np.full((n_s, n_t), np.nan, dtype=np.float16)
    mv_yi = rc_tsh_mv  # Fallback MV from rc_ff * tsh_ff; overwritten by exact total_mv_yi where available!

    pf = pq.ParquetFile(VAL_PARQ)
    for bi, b in enumerate(pf.iter_batches(batch_size=40_000, columns=["date", "code", "total_mv_yi", "peTTM_pit", "pbMRQ_pit"])):
        df = b.to_pandas()
        df["d"] = df["date"].astype(str).str[:10]
        df = df[(df["d"] >= "2015-01-01") & (df["d"] <= OOS_END)]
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
        pe_pit[si, ti] = np.clip(sub["peTTM_pit"].to_numpy(np.float32), -60000.0, 60000.0).astype(np.float16)
        pb_pit[si, ti] = np.clip(sub["pbMRQ_pit"].to_numpy(np.float32), -60000.0, 60000.0).astype(np.float16)
        mv_val = sub["total_mv_yi"].to_numpy(np.float32)
        ok_mv = np.isfinite(mv_val) & (mv_val > 0)
        mv_yi[si[ok_mv], ti[ok_mv]] = mv_val[ok_mv]
        if bi % 15 == 0:
            pa.default_memory_pool().release_unused()
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Compute 1D daily benchmarks (csi_r60, csi_r120, ew_r60, ew_r120) instead of 4 redundant matrices!
    csi_o, csi_c = load_csi300_series(dates)
    csi_r60 = np.full(n_t, np.nan, dtype=np.float32)
    csi_r120 = np.full(n_t, np.nan, dtype=np.float32)
    ew_r60 = np.full(n_t, np.nan, dtype=np.float32)
    ew_r120 = np.full(n_t, np.nan, dtype=np.float32)
    for t in range(t_eval0, n_t - 2):
        b_ok = buyable_t[:, t]
        if not np.any(b_ok):
            continue
        t_ent = t + 1
        is_train = t <= t_train_end
        if (not is_train) and (t < t_oos_start):
            continue
        max_ex = t_train_end if is_train else (n_t - 1)
        for H, f_r, c_vec, e_vec in ((60, f60, csi_r60, ew_r60), (120, f120, csi_r120, ew_r120)):
            t_ex = t_ent + H
            if t_ex > max_ex:
                continue
            r_col = f_r[b_ok, t]
            fin = np.isfinite(r_col)
            if not np.any(fin):
                continue
            c_vec[t] = float(csi_c[t_ex] / csi_o[t_ent] - 1.0)
            e_vec[t] = float(np.mean(r_col[fin].astype(np.float64)))

    log("Base panel, dividend proxy, and forward returns built (scratch freed).")
    return {
        "dates": dates, "dates_arr": dates_arr, "tickers": tickers, "codes": codes,
        "c2s": c2s, "d2t": d2t, "n_s": n_s, "n_t": n_t,
        "t_eval0": t_eval0, "t_train_end": t_train_end, "t_oos_start": t_oos_start,
        "elig_base": elig_base, "buyable_t": buyable_t,
        "pe_pit": pe_pit, "pb_pit": pb_pit, "mv_yi": mv_yi,
        "pos_120d": pos_120d, "ret_60d": ret_60d, "vol_60d": vol_60d, "max_dd_120d": max_dd_120d,
        "dat12": dat12, "super_id_mat": super_id_mat, "sw2_id_mat": sw2_id_mat, "sw2_vocab": sw2_vocab,
        "f60": f60, "f120": f120, "csi_r60": csi_r60, "csi_r120": csi_r120, "ew_r60": ew_r60, "ew_r120": ew_r120,
    }


def compute_pit_fundamentals_and_sw2(panel: dict) -> dict:
    """
    Compact pointer-based PIT alignment (only ~80 MB total RAM instead of 1.4 GB!):
    - rep_idx_mat (n_s, n_t) int32 stores active report row index (-1 if none) strictly NOTICE_DATE < T
    - val_mat (n_reports, n_fields) float32 stores all 22 derived fundamental fields (~17 MB!)
    """
    n_s, n_t = panel["n_s"], panel["n_t"]
    c2s = panel["c2s"]
    dates_arr = panel["dates_arr"]
    n_sw2 = len(panel["sw2_vocab"])

    cols = [
        "code", "report_date", "NOTICE_DATE", "TOTAL_LIABILITIES",
        "TOTAL_PARENT_EQUITY", "MONETARYFUNDS", "FIXED_ASSET", "CIP", "GOODWILL",
        "SHARE_CAPITAL", "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST",
        "OPERATE_PROFIT", "PARENT_NETPROFIT", "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET",
    ]
    ts = pd.read_parquet(STMT_PARQ, columns=cols)
    pa.default_memory_pool().release_unused()
    ts["code"] = ts["code"].astype(str).str.zfill(6)
    ts = ts[ts["code"].isin(c2s)].copy()
    ts["rd"] = ts["report_date"].astype(str).str[:10]
    ts["nd"] = ts["NOTICE_DATE"].astype(str).str[:10]
    ts["fy"] = ts["rd"].str[:4].astype(np.int32)
    q_map = {"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}
    ts["q"] = ts["rd"].str[5:10].map(q_map).fillna(0).astype(np.int8)
    ts = ts[ts["q"] > 0].copy()
    ts["rev_ytd"] = ts["OPERATE_INCOME"].fillna(ts["TOTAL_OPERATE_INCOME"])
    ts["cost_ytd"] = ts["OPERATE_COST"]
    ts["op_ytd"] = ts["OPERATE_PROFIT"]
    ts["ni_ytd"] = ts["PARENT_NETPROFIT"]
    ts["ocf_ytd"] = ts["NETCASH_OPERATE"]
    ts["capex_ytd"] = ts["CONSTRUCT_LONG_ASSET"].fillna(0.0)
    ts = ts.sort_values(["code", "fy", "q"]).reset_index(drop=True)

    codes_s = ts["code"].to_numpy()
    fys = ts["fy"].to_numpy()
    qs = ts["q"].to_numpy()
    nds = ts["nd"].to_numpy()
    n_r = len(ts)
    key_to_idx = {(codes_s[i], int(fys[i]), int(qs[i])): i for i in range(n_r)}

    for fc in ("rev", "cost", "op", "ni", "ocf", "capex"):
        arr = ts[f"{fc}_ytd"].to_numpy(np.float64)
        q_arr = np.full(n_r, np.nan, dtype=np.float64)
        ttm_arr = np.full(n_r, np.nan, dtype=np.float64)
        for i in range(n_r):
            v = arr[i]
            if not np.isfinite(v):
                continue
            c, fy, q, nd = codes_s[i], int(fys[i]), int(qs[i]), nds[i]
            if q == 1:
                q_arr[i] = v
            else:
                pi = key_to_idx.get((c, fy, q - 1))
                if pi is not None and np.isfinite(arr[pi]) and nds[pi] <= nd:
                    q_arr[i] = v - arr[pi]
            if q == 4:
                ttm_arr[i] = v
            else:
                a1 = key_to_idx.get((c, fy - 1, 4))
                p1 = key_to_idx.get((c, fy - 1, q))
                if a1 is not None and p1 is not None and np.isfinite(arr[a1]) and np.isfinite(arr[p1]) and nds[a1] <= nd and nds[p1] <= nd:
                    ttm_arr[i] = v + arr[a1] - arr[p1]
        ts[f"{fc}_q"] = q_arr
        ts[f"{fc}_ttm"] = ttm_arr

    rev_q = ts["rev_q"].to_numpy(np.float64)
    cost_q = ts["cost_q"].to_numpy(np.float64)
    ocf_q = ts["ocf_q"].to_numpy(np.float64)
    capex_q = ts["capex_q"].to_numpy(np.float64)
    rev_ttm = ts["rev_ttm"].to_numpy(np.float64)
    op_ttm = ts["op_ttm"].to_numpy(np.float64)
    ni_ttm = ts["ni_ttm"].to_numpy(np.float64)
    ocf_ttm = ts["ocf_ttm"].to_numpy(np.float64)
    capex_ttm = ts["capex_ttm"].to_numpy(np.float64)

    fa = ts["FIXED_ASSET"].to_numpy(np.float64)
    cip = ts["CIP"].fillna(0.0).to_numpy(np.float64)
    eq = ts["TOTAL_PARENT_EQUITY"].to_numpy(np.float64)
    liab = ts["TOTAL_LIABILITIES"].fillna(0.0).to_numpy(np.float64)
    cash = ts["MONETARYFUNDS"].fillna(0.0).to_numpy(np.float64)
    gw = ts["GOODWILL"].fillna(0.0).to_numpy(np.float64)
    shcap = ts["SHARE_CAPITAL"].to_numpy(np.float64)

    gm_q = np.divide(rev_q - cost_q, rev_q, out=np.full(n_r, np.nan), where=(np.isfinite(rev_q) & (rev_q > 1e5)))
    fcf_ttm = ocf_ttm - capex_ttm
    fcf_q = ocf_q - capex_q
    debt_net = np.maximum(0.0, liab - cash)
    ic_base = np.where(np.isfinite(eq), eq + debt_net - gw, np.nan)
    roic_ttm = np.full(n_r, np.nan, dtype=np.float64)
    ok_ic = np.isfinite(op_ttm) & np.isfinite(ic_base) & (ic_base > 1e7)
    roic_ttm[ok_ic] = np.clip(op_ttm[ok_ic] * 0.75 / ic_base[ok_ic], -0.5, 1.5)

    capex_to_fa = np.full(n_r, np.nan, dtype=np.float64)
    ok_fa = np.isfinite(fa) & (fa > 1e6) & np.isfinite(capex_ttm)
    capex_to_fa[ok_fa] = np.clip(capex_ttm[ok_fa] / fa[ok_fa], 0.0, 2.0)

    rev_q_yoy = np.full(n_r, np.nan, dtype=np.float64)
    gm_q_yoy = np.full(n_r, np.nan, dtype=np.float64)
    capex_to_fa_yoy_chg = np.full(n_r, np.nan, dtype=np.float64)
    bs_imp_div = np.full(n_r, np.nan, dtype=np.float64)
    fcf_pos_streak = np.zeros(n_r, dtype=np.float32)

    capex_ttm_lag4 = np.full(n_r, np.nan, dtype=np.float64)
    cip_lag4 = np.full(n_r, np.nan, dtype=np.float64)
    cip_lag1 = np.full(n_r, np.nan, dtype=np.float64)
    fa_cip_lag4 = np.full(n_r, np.nan, dtype=np.float64)
    rev_ttm_lag4 = np.full(n_r, np.nan, dtype=np.float64)

    for i in range(n_r):
        c, fy, q, nd = codes_s[i], int(fys[i]), int(qs[i]), nds[i]
        pq = q - 1 if q > 1 else 4
        pfy = fy if q > 1 else fy - 1
        i_prev = key_to_idx.get((c, pfy, pq))
        if i_prev is not None and nds[i_prev] <= nd:
            cip_lag1[i] = cip[i_prev]
            fcf_pos_streak[i] = (fcf_pos_streak[i_prev] + 1.0) if (np.isfinite(fcf_q[i]) and fcf_q[i] > 0) else 0.0
        else:
            fcf_pos_streak[i] = 1.0 if (np.isfinite(fcf_q[i]) and fcf_q[i] > 0) else 0.0

        i4 = key_to_idx.get((c, fy - 1, q))
        if i4 is not None and nds[i4] <= nd:
            if np.isfinite(rev_q[i]) and np.isfinite(rev_q[i4]) and abs(rev_q[i4]) > 1e5:
                rev_q_yoy[i] = np.clip(rev_q[i] / abs(rev_q[i4]) - 1.0, -0.9, 5.0)
            if np.isfinite(gm_q[i]) and np.isfinite(gm_q[i4]):
                gm_q_yoy[i] = np.clip(gm_q[i] - gm_q[i4], -0.5, 0.5)
            if np.isfinite(capex_to_fa[i]) and np.isfinite(capex_to_fa[i4]):
                capex_to_fa_yoy_chg[i] = capex_to_fa[i] - capex_to_fa[i4]
            if np.isfinite(ni_ttm[i]) and np.isfinite(eq[i]) and np.isfinite(eq[i4]) and np.isfinite(shcap[i]) and np.isfinite(shcap[i4]) and shcap[i4] > 0:
                if abs(shcap[i] / shcap[i4] - 1.0) < 0.01:
                    bs_imp_div[i] = max(0.0, ni_ttm[i] - (eq[i] - eq[i4]))
            capex_ttm_lag4[i] = capex_ttm[i4]
            cip_lag4[i] = cip[i4]
            if np.isfinite(fa[i4]):
                fa_cip_lag4[i] = fa[i4] + cip[i4]
            rev_ttm_lag4[i] = rev_ttm[i4]

    ts["fcf_ttm_yi"] = fcf_ttm / 1e8
    ts["ocf_ttm_yi"] = ocf_ttm / 1e8
    ts["capex_ttm_yi"] = capex_ttm / 1e8
    ts["capex_ttm_lag4_yi"] = capex_ttm_lag4 / 1e8
    ts["ni_ttm_yi"] = ni_ttm / 1e8
    ts["rev_ttm_yi"] = rev_ttm / 1e8
    ts["rev_ttm_lag4_yi"] = rev_ttm_lag4 / 1e8
    ts["fa_yi"] = fa / 1e8
    ts["cip_yi"] = cip / 1e8
    ts["cip_lag1_yi"] = cip_lag1 / 1e8
    ts["cip_lag4_yi"] = cip_lag4 / 1e8
    ts["fa_cip_yi"] = (fa + cip) / 1e8
    ts["fa_cip_lag4_yi"] = fa_cip_lag4 / 1e8
    ts["debt_net_yi"] = debt_net / 1e8
    ts["net_cash_yi"] = (cash - liab) / 1e8
    ts["roic_ttm"] = roic_ttm
    ts["rev_q_yoy"] = rev_q_yoy
    ts["gm_q_yoy"] = gm_q_yoy
    ts["capex_to_fa_yoy_chg"] = capex_to_fa_yoy_chg
    ts["bs_imp_div_yi"] = bs_imp_div / 1e8
    ts["fcf_pos_streak"] = fcf_pos_streak

    f_fields = [
        "fcf_ttm_yi", "ocf_ttm_yi", "capex_ttm_yi", "capex_ttm_lag4_yi",
        "ni_ttm_yi", "rev_ttm_yi", "rev_ttm_lag4_yi", "fa_yi", "cip_yi",
        "cip_lag1_yi", "cip_lag4_yi", "fa_cip_yi", "fa_cip_lag4_yi",
        "debt_net_yi", "net_cash_yi", "roic_ttm", "rev_q_yoy", "gm_q_yoy",
        "capex_to_fa_yoy_chg", "bs_imp_div_yi", "fcf_pos_streak",
    ]
    ts_daily = ts[["code", "nd", "rd"] + f_fields].sort_values(["code", "nd", "rd"]).drop_duplicates(["code", "nd"], keep="last").reset_index(drop=True)
    del ts
    gc.collect()
    log(f"3-Statement PIT rows: unique(code,nd)={len(ts_daily)}")
    # Add row 0 as dummy NaN sentinel at index -1 -> actually reserve last row (index = len) as NaN sentinel!
    n_u = len(ts_daily)
    f_idx = {k: i for i, k in enumerate(f_fields)}
    val_mat = np.full((n_u + 1, len(f_fields)), np.nan, dtype=np.float32)
    val_mat[:n_u] = ts_daily[f_fields].to_numpy(np.float32)

    rep_idx_mat = np.full((n_s, n_t), n_u, dtype=np.int32)  # n_u points to NaN sentinel row!
    s_idx = ts_daily["code"].map(c2s).to_numpy(np.int32)
    t_idx = np.searchsorted(dates_arr, ts_daily["nd"].to_numpy(dtype="<U10"), side="right")

    order = np.argsort(s_idx, kind="mergesort")
    s_ord = s_idx[order]
    t_ord = t_idx[order]
    boundaries = np.flatnonzero(np.diff(s_ord)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(s_ord)]))
    for b0, b1 in zip(starts, ends):
        si = int(s_ord[b0])
        ts_arr = t_ord[b0:b1]
        for j in range(len(ts_arr)):
            tj0 = int(ts_arr[j])
            if tj0 >= n_t:
                continue
            tj1 = min(int(ts_arr[j + 1]) if j + 1 < len(ts_arr) else n_t, n_t)
            if tj1 > tj0:
                rep_idx_mat[si, tj0:tj1] = int(order[b0 + j])

    del ts_daily
    gc.collect()

    # Aggregate SW2 industry-level supply contraction causally at each date t
    log("Aggregating causal SW2 industry supply-side contraction metrics...")
    elig_base = panel["elig_base"]
    sw2_mat = panel["sw2_id_mat"]

    sw2_capex_to_fa = np.full((n_sw2, n_t), np.nan, dtype=np.float32)
    sw2_capex_yoy = np.full((n_sw2, n_t), np.nan, dtype=np.float32)
    sw2_cip_yoy = np.full((n_sw2, n_t), np.nan, dtype=np.float32)
    sw2_cip_qoq = np.full((n_sw2, n_t), np.nan, dtype=np.float32)
    sw2_fa_cip_yoy = np.full((n_sw2, n_t), np.nan, dtype=np.float32)
    sw2_rev_ttm = np.full((n_sw2, n_t), np.nan, dtype=np.float32)

    c_fa = f_idx["fa_yi"]
    c_cx = f_idx["capex_ttm_yi"]
    c_cx4 = f_idx["capex_ttm_lag4_yi"]
    c_cp = f_idx["cip_yi"]
    c_cp1 = f_idx["cip_lag1_yi"]
    c_cp4 = f_idx["cip_lag4_yi"]
    c_fc = f_idx["fa_cip_yi"]
    c_fc4 = f_idx["fa_cip_lag4_yi"]
    c_rv = f_idx["rev_ttm_yi"]

    for t in range(n_t):
        s2_t = sw2_mat[:, t]
        m = elig_base[:, t] & (s2_t >= 0)
        if not np.any(m):
            continue
        s2_m = s2_t[m]
        cnts = np.bincount(s2_m, minlength=n_sw2)
        rm = val_mat[rep_idx_mat[m, t]]

        def bsum(val, cond):
            ok = cond & np.isfinite(val)
            if not np.any(ok):
                return np.zeros(n_sw2, dtype=np.float64), np.zeros(n_sw2, dtype=np.int32)
            return np.bincount(s2_m[ok], weights=val[ok].astype(np.float64), minlength=n_sw2), np.bincount(s2_m[ok], minlength=n_sw2)

        fa_t, cx_t, cx4_t = rm[:, c_fa], rm[:, c_cx], rm[:, c_cx4]
        cip_t, cip1_t, cip4_t = rm[:, c_cp], rm[:, c_cp1], rm[:, c_cp4]
        fc_t, fc4_t, rv_t = rm[:, c_fc], rm[:, c_fc4], rm[:, c_rv]

        s_cx_fa, c_cnt = bsum(cx_t, (fa_t > 0) & np.isfinite(cx_t))
        s_fa, _ = bsum(fa_t, (fa_t > 0) & np.isfinite(cx_t))
        ok_ind = (cnts >= 5) & (c_cnt >= 5) & (s_fa > 1.0)
        sw2_capex_to_fa[ok_ind, t] = (s_cx_fa[ok_ind] / s_fa[ok_ind]).astype(np.float32)

        m_cy = np.isfinite(cx_t) & np.isfinite(cx4_t) & (cx4_t > 0)
        s_cx1, c_cy = bsum(cx_t, m_cy)
        s_cx0, _ = bsum(cx4_t, m_cy)
        ok_cy = (cnts >= 5) & (c_cy >= 5) & (s_cx0 > 0.5)
        sw2_capex_yoy[ok_cy, t] = np.clip(s_cx1[ok_cy] / s_cx0[ok_cy] - 1.0, -0.8, 3.0).astype(np.float32)

        m_cp = np.isfinite(cip_t) & np.isfinite(cip4_t) & (cip4_t > 0)
        s_cp1, c_cp_n = bsum(cip_t, m_cp)
        s_cp0, _ = bsum(cip4_t, m_cp)
        ok_cp = (cnts >= 5) & (c_cp_n >= 5) & (s_cp0 > 0.5)
        sw2_cip_yoy[ok_cp, t] = np.clip(s_cp1[ok_cp] / s_cp0[ok_cp] - 1.0, -0.8, 3.0).astype(np.float32)

        m_cq = np.isfinite(cip_t) & np.isfinite(cip1_t) & (cip1_t > 0)
        s_cq1, c_cq_n = bsum(cip_t, m_cq)
        s_cq0, _ = bsum(cip1_t, m_cq)
        ok_cq = (cnts >= 5) & (c_cq_n >= 5) & (s_cq0 > 0.5)
        sw2_cip_qoq[ok_cq, t] = np.clip(s_cq1[ok_cq] / s_cq0[ok_cq] - 1.0, -0.8, 3.0).astype(np.float32)

        m_fc = np.isfinite(fc_t) & np.isfinite(fc4_t) & (fc4_t > 0)
        s_fc1, c_fc_n = bsum(fc_t, m_fc)
        s_fc0, _ = bsum(fc4_t, m_fc)
        ok_fc = (cnts >= 5) & (c_fc_n >= 5) & (s_fc0 > 1.0)
        sw2_fa_cip_yoy[ok_fc, t] = np.clip(s_fc1[ok_fc] / s_fc0[ok_fc] - 1.0, -0.5, 2.0).astype(np.float32)

        s_rv, c_rv_n = bsum(rv_t, np.isfinite(rv_t) & (rv_t > 0))
        ok_rv = (cnts >= 5) & (c_rv_n >= 5) & (s_rv > 1.0)
        sw2_rev_ttm[ok_rv, t] = s_rv[ok_rv].astype(np.float32)

    sw2_capex_pct3y = np.full((n_sw2, n_t), np.nan, dtype=np.float32)
    sw2_cip_down_q = np.zeros((n_sw2, n_t), dtype=np.float32)
    for j in range(n_sw2):
        sw2_capex_pct3y[j] = pd.Series(sw2_capex_to_fa[j]).rolling(756, min_periods=126).rank(pct=True).to_numpy(np.float32)
        cq = sw2_cip_qoq[j]
        for t in range(n_t):
            if not np.isfinite(cq[t]):
                continue
            streak = 0
            for qk in range(10):
                tk = t - qk * 63
                if tk < 0 or not np.isfinite(cq[tk]):
                    break
                if cq[tk] < 0:
                    streak += 1
                else:
                    break
            sw2_cip_down_q[j, t] = float(streak)

    return {
        "val_mat": val_mat, "f_idx": f_idx, "rep_idx_mat": rep_idx_mat,
        "sw2_capex_to_fa": sw2_capex_to_fa, "sw2_capex_yoy": sw2_capex_yoy,
        "sw2_cip_yoy": sw2_cip_yoy, "sw2_fa_cip_yoy": sw2_fa_cip_yoy,
        "sw2_capex_pct3y": sw2_capex_pct3y, "sw2_cip_down_q": sw2_cip_down_q, "sw2_rev_ttm": sw2_rev_ttm,
    }


def load_cninfo_notices_pit(panel: dict) -> dict:
    """
    Strictly PIT read of cninfo_notices_5y_pit.db (?mode=ro):
    Audited active corporate-action coverage windows:
      - 2021-01-04 .. 2021-06-30 (Train window; 2022-2024 has ZERO buyback/insider/div notices in DB!)
      - 2025-01-01 .. 2026-11-27 (Blind OOS window)
    Outside these two active windows, all Pillar 4 signals stay strictly NaN (NEVER false zeros!).
    Stores compact (8, n_s, n_t) uint8 array (~126 MB total) instead of 18 float32 matrices (~900 MB!).
    """
    n_s, n_t = panel["n_s"], panel["n_t"]
    c2s = panel["c2s"]
    dates_arr = panel["dates_arr"]

    t_tr0 = int(np.searchsorted(dates_arr, CNINFO_TR_START, side="left"))
    t_tr1 = int(np.searchsorted(dates_arr, CNINFO_TR_END, side="right")) - 1
    t_oos0 = int(np.searchsorted(dates_arr, OOS_START, side="left"))
    active_cn_t = np.zeros(n_t, dtype=bool)
    active_cn_t[t_tr0:t_tr1 + 1] = True
    active_cn_t[t_oos0:] = True
    act_indices = np.flatnonzero(active_cn_t)
    t_to_cn_col = np.full(n_t, -1, dtype=np.int32)
    t_to_cn_col[act_indices] = np.arange(len(act_indices), dtype=np.int32)

    ev_names = ["bb_cancel", "bb_exec", "bb_plan", "inc_exec", "inc_plan", "reduce", "pledge", "div_impl"]
    ev_to_i = {k: i for i, k in enumerate(ev_names)}
    ev_day = np.zeros((len(ev_names), n_s, len(act_indices)), dtype=np.uint8)

    conn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    cur = conn.cursor()
    mn, mx, cnt_all = cur.execute("SELECT min(trade_date_avail), max(trade_date_avail), count(*) FROM notices").fetchone()
    yr_counts = cur.execute("SELECT substr(trade_date_avail,1,4) yr, count(*) FROM notices GROUP BY yr ORDER BY yr").fetchall()
    log(f"cninfo_notices_5y_pit.db total={cnt_all}, minmax=[{mn}..{mx}], by_year={yr_counts}")

    sql = """
        SELECT sec_code, title, pub_datetime_cst, trade_date_avail
        FROM notices
        WHERE ((trade_date_avail >= '2021-01-04' AND trade_date_avail <= '2021-06-30')
            OR (trade_date_avail >= '2025-01-01' AND trade_date_avail <= '2026-11-27'))
          AND (title LIKE '%回购%' OR title LIKE '%增持%' OR title LIKE '%减持%'
               OR title LIKE '%质押%' OR title LIKE '%权益分派实施%' OR title LIKE '%分红实施%' OR title LIKE '%利润分配实施%')
    """
    re_incentive = re.compile(r"限制性股票|股票期权|股权激励|员工持股|业绩补偿|业绩承诺|对赌|行权|理财|可转债|债券|信托")
    counts = {k: 0 for k in ev_names}
    for sec_code, title, pub_dt, tda in cur.execute(sql):
        si = c2s.get(str(sec_code).zfill(6))
        if si is None or not title:
            continue
        t_pos = int(np.searchsorted(dates_arr, tda, side="left"))
        if pub_dt and len(pub_dt) >= 19 and pub_dt[:10] == tda and pub_dt[11:19] > "15:00:00":
            t_pos += 1
        if t_pos < 0 or t_pos >= n_t or not active_cn_t[t_pos]:
            continue
        cn_col = int(t_to_cn_col[t_pos])

        def add_ev(k: str):
            ei = ev_to_i[k]
            if ev_day[ei, si, cn_col] < 250:
                ev_day[ei, si, cn_col] += 1
            counts[k] += 1

        if "减持" in title:
            add_ev("reduce")
        if "质押" in title:
            add_ev("pledge")
        if ("权益分派实施" in title) or ("分红实施" in title) or ("利润分配实施" in title):
            add_ev("div_impl")
        if "回购" in title and not re_incentive.search(title):
            if "注销" in title:
                add_ev("bb_cancel")
            elif ("完成" in title) or ("实施结果" in title) or ("进展" in title):
                add_ev("bb_exec")
            elif ("回购方案" in title) or ("回购股份方案" in title) or ("拟回购" in title) or ("提议回购" in title) or ("回购计划" in title):
                add_ev("bb_plan")
        if "增持" in title:
            if ("完成" in title) or ("结果" in title) or ("进展" in title) or ("实施" in title):
                add_ev("inc_exec")
            elif ("增持计划" in title) or ("拟增持" in title) or ("倡议" in title):
                add_ev("inc_plan")
    conn.close()
    log(f"cninfo filtered corporate-action counts (active windows): {counts}")

    return {
        "ev_day": ev_day, "ev_to_i": ev_to_i, "active_cn_t": active_cn_t, "t_to_cn_col": t_to_cn_col,
        "audit_counts": counts, "audit_minmax": [mn, mx, cnt_all],
        "audit_by_year": {str(y): int(c) for y, c in yr_counts},
        "active_windows": ["2021-01-04 to 2021-06-30", "2025-01-01 to 2026-11-27"],
        "excluded_gap_note": "2022-2024 in cninfo_notices_5y_pit.db contains periodic/preannouncement filings with zero buyback/insider/div notices -> masked strictly NaN.",
    }


def cs_rank_pct(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float32)
    m = np.isfinite(x)
    n = int(np.sum(m))
    if n < 5:
        return out
    xv = x[m]
    order = np.argsort(xv, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32) / max(n - 1.0, 1.0)
    out[m] = ranks
    return out


def spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(np.sum(m))
    if n < 30:
        return np.nan
    xv, yv = x[m].astype(np.float64), y[m].astype(np.float64)
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return np.nan
    rx = pd.Series(xv).rank().to_numpy(np.float64) if len(np.unique(xv[:min(200, n)])) < 20 else np.argsort(np.argsort(xv, kind="mergesort")).astype(np.float64)
    ry = np.argsort(np.argsort(yv, kind="mergesort")).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    return float(np.sum(rx * ry) / denom) if denom > 1e-12 else np.nan


FACTOR_SPECS = [
    ("SFCF_01", "SW2资本开支强度3年低分位", "行业供给侧物理收缩", "supply_contraction",
     "-pct_rank_3y(sum(CapEx_TTM)/sum(FIXED_ASSET), sw2)", "a_three_statements_pit + sw_2021_pit_clean",
     "NOTICE_DATE<T & start_date<=T<=end_date; matched sw2 peers>=5", "低行业CapEx处扩张高峰且盈利低迷时易遇结构淘汰"),
    ("SFCF_02", "SW2资本开支同比收缩", "行业供给侧物理收缩", "supply_contraction",
     "-matched_yoy(sum(CapEx_TTM), sw2)", "a_three_statements_pit + sw_2021_pit_clean",
     "NOTICE_DATE<T; matched same-ticker 4Q-ago CapEx pairs in sw2", "下游需求永久性萎缩(如旧地产链)导致供给与需求双杀"),
    ("SFCF_03", "SW2在建工程同比收缩", "行业供给侧物理收缩", "supply_contraction",
     "-matched_yoy(sum(CIP), sw2)", "a_three_statements_pit + sw_2021_pit_clean",
     "NOTICE_DATE<T; matched same-ticker 4Q-ago CIP pairs in sw2", "在建工程刚转固投产当季恰逢供给放量冲击"),
    ("SFCF_04", "SW2在建工程连续收缩季度数", "行业供给侧物理收缩", "supply_contraction",
     "consec_quarters(matched_qoq(sum(CIP), sw2) < 0)", "a_three_statements_pit + sw_2021_pit_clean",
     "NOTICE_DATE<T; sampled strictly backwards every 63 trade days", "行业长期零扩产但产品被新技术替代时仍属价值陷阱"),
    ("SFCF_05", "SW2固定资产加在建产能减速", "行业供给侧物理收缩", "supply_contraction",
     "-matched_yoy(sum(FIXED_ASSET+CIP), sw2)", "a_three_statements_pit + sw_2021_pit_clean",
     "NOTICE_DATE<T; matched same-ticker 4Q-ago FA+CIP pairs in sw2", "轻资产行业固定资产占比过低时该指标区分度下降"),
    ("SFCF_06", "行业供给低位叠加个股毛利扩展", "行业供给侧物理收缩", "supply_contraction",
     "(1 - sw2_capex_pct3y) * clip(gm_q_yoy, -0.15, 0.15)", "a_three_statements_pit + sw_2021_pit_clean",
     "De-accumulated single-quarter gm_q YoY strictly NOTICE_DATE<T", "若靠低基数或原料暴跌脉冲抬升毛利，次季易回吐"),
    ("SFCF_07", "行业供给低位叠加龙头市占提升", "行业供给侧物理收缩", "supply_contraction",
     "(1 - sw2_capex_pct3y) * clip(rev_share_yoy, -0.5, 0.5)", "a_three_statements_pit + sw_2021_pit_clean",
     "stock_rev_ttm / sw2_rev_ttm vs 4Q-ago ratio, NOTICE_DATE<T", "抢份额若以价格战牺牲FCF与毛利率换来则失效"),
    ("SFCF_08", "个股CapEx自律加毛利率稳升", "行业供给侧物理收缩", "supply_contraction",
     "0.5*rank(-capex_to_fa_yoy_chg) + 0.5*rank(gm_q_yoy)", "a_three_statements_pit",
     "TTM CapEx / FIXED_ASSET 4Q delta + single-quarter gm_q_yoy", "短期缩减维持性CapEx透支产能会导致中长期市占流失"),

    ("SFCF_09", "企业自由现金流收益率", "真自由现金流现金奶牛", "fcf_cash_cow",
     "(OCF_TTM - CapEx_TTM) / (MV + max(0, TotalLiab - Cash))", "a_three_statements_pit + a_valuation_isst_pit",
     "YTD->TTM strictly NOTICE_DATE<T; MV strictly T", "周期景气顶点盈利与OCF虚高会给出虚假高FCF收益率"),
    ("SFCF_10", "净利润自由现金流转化率", "真自由现金流现金奶牛", "fcf_cash_cow",
     "(OCF_TTM - CapEx_TTM) / max(PARENT_NETPROFIT_TTM, 1e6)", "a_three_statements_pit",
     "Positive NI_TTM clipped [-1,3]; NI_TTM<=0 mapped to -1.0", "单季延后付款制造的临时高OCF次年易反转"),
    ("SFCF_11", "连续正自由现金流季度数", "真自由现金流现金奶牛", "fcf_cash_cow",
     "consec_quarters(OCF_q - CapEx_q > 0)", "a_three_statements_pit",
     "Single-quarter OCF_q - CapEx_q counted sequentially NOTICE_DATE<T", "行业重资产大扩张初期正FCF断档前有1至2季滞后"),
    ("SFCF_12", "经营现金流净利含金量", "真自由现金流现金奶牛", "fcf_cash_cow",
     "OCF_TTM / max(PARENT_NETPROFIT_TTM, 1e6)", "a_three_statements_pit",
     "Positive NI_TTM clipped [-1,3]; NI_TTM<=0 mapped to -1.0", "银行业存款变动计入OCF会导致单年剧烈波动"),
    ("SFCF_13", "CapEx自律留存比率", "真自由现金流现金奶牛", "fcf_cash_cow",
     "1 - clip(CapEx_TTM / max(OCF_TTM, 1e6), 0, 2)", "a_three_statements_pit",
     "TTM OCF>0; measures OCF retained after CapEx", "OCF微正且停止必要设备更新的衰老企业须剔除"),
    ("SFCF_14", "净现金占总市值比率", "真自由现金流现金奶牛", "fcf_cash_cow",
     "(MONETARYFUNDS - TOTAL_LIABILITIES) / MV", "a_three_statements_pit + a_valuation_isst_pit",
     "Balance sheet strictly NOTICE_DATE<T; MV strictly T", "账上现金长期不分红且主业亏损的僵尸账面现金陷阱"),
    ("SFCF_15", "ROIC倒U型甜点区偏离度", "真自由现金流现金奶牛", "fcf_cash_cow",
     "-abs(ROIC_TTM - 0.16)", "a_three_statements_pit",
     "ROIC = OP_TTM*0.75 / (Equity + NetDebt - Goodwill)", "避开ROIC<5%低效资产与>30%周期顶盈利均值回归陷阱"),
    ("SFCF_16", "真现金奶牛防价值陷阱复合分", "真自由现金流现金奶牛", "fcf_cash_cow",
     "0.35*rank(fcf_yield_ev) + 0.25*rank(-abs(roic-0.16)) + 0.20*rank(rev_q_yoy) + 0.20*rank(gm_q_yoy)", "a_three_statements_pit + a_valuation_isst_pit",
     "Cross-sectional rank strictly on eligible liquid universe at T", "营收增速持续<-15%且毛利连跌时不能靠低PE接飞刀"),

    ("SFCF_17", "12个月实付现金股息率", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "sum_252d(cash_div_rmb) / total_mv", "a_daily + a_delisted_daily + a_valuation_isst_pit",
     "Derived from ex-div delta_log(adj_close/close) excluding split days", "一次性特别分红或借债高分红次年不可持续"),
    ("SFCF_18", "三年连续现金分红稳定性", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "count_3y_windows(div_yield_12m_k > 0.2%)", "a_daily + a_delisted_daily + a_valuation_isst_pit",
     "Three non-overlapping causal 252d rolling windows <= T", "仅分红0.3%象征性微利分红无防守垫，须叠加股息率阈值"),
    ("SFCF_19", "自由现金流对现金分红覆盖率", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "clip(FCF_TTM / max(div_amt_ttm, 1e6), -2, 4)", "a_three_statements_pit + ex-div cash payout",
     "Only defined when div_amt_ttm>0; zero otherwise", "覆盖率<0.5倍属借债或吃老本分红陷阱"),
    ("SFCF_20", "FCF覆盖调整真股息率", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "div_yield_12m * clip(FCF_TTM / max(div_amt_ttm, 1e6), 0, 1.5)", "a_three_statements_pit + ex-div cash payout",
     "Caps fake high-yield payers with negative FCF to zero", "周期品大年高分红且下年利润腰斩前仍需看行业供给"),
    ("SFCF_21", "红利加低波动防御压舱分", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "0.5*rank(div_yield_12m) + 0.5*rank(-vol_60d)", "a_daily + a_valuation_isst_pit",
     "60d realized vol strictly causal <= T", "极强科技成长牛市中绝对收益可能跑输高Beta成长"),
    ("SFCF_22", "资产负债表隐含净返还率", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "max(0, NI_TTM - (Eq - Eq_4Q)) / MV", "a_three_statements_pit + a_valuation_isst_pit",
     "Only when |SHARE_CAPITAL_yoy| < 1% to isolate cash return", "会计其他综合收益或优先股/永续债变动会扰动银行净资产差值"),
    ("SFCF_23", "高股息加低PB安全边际", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "0.5*rank(div_yield_12m) + 0.5*rank(-pbMRQ_pit)", "a_daily + a_valuation_isst_pit",
     "pbMRQ_pit strictly causal from a_valuation_isst_pit", "PB<0.8且ROE长期<5%无FCF支撑时易成长期阴跌股"),
    ("SFCF_24", "现金分红金额同比增速", "真红利与分红稳定性", "dividend_roic_sweetspot",
     "(div_amt_12m - div_amt_prev12m) / max(div_amt_prev12m, 0.005*MV)", "a_daily + a_valuation_isst_pit",
     "Causal 252d vs [252..504d] cash dividend RMB payout", "基数极低或一次性特别股息导致增速失真"),

    ("SFCF_25", "真回购注销120日强度", "真回购真增持排忽悠", "buyback_insider",
     "count_120d(buyback_cancel & excl_incentive_M&A) * (FCF_TTM>0) * (reduce_60d==0)", "cninfo_notices_5y_pit.db + a_three_statements_pit",
     "Active windows 2021H1 & 2025-2026 only; pre-2021 & 2022-2024 strictly NaN", "剔除限制性股票与业绩承诺补偿注销"),
    ("SFCF_26", "真回购落地执行90日", "真回购真增持排忽悠", "buyback_insider",
     "count_90d(buyback_exec_or_progress & excl_incentive_M&A) * (FCF_TTM>0) * (reduce_60d==0)", "cninfo_notices_5y_pit.db + a_three_statements_pit",
     "Active windows 2021H1 & 2025-2026 only; pub_datetime_cst<=T 15:00", "无注销且配套转员工持股低价授予的回购股东回报打折"),
    ("SFCF_27", "忽悠式回购预案毒药90日", "真回购真增持排忽悠", "buyback_insider",
     "1 if (bb_plan_90d>0 & (FCF_TTM<=0 or reduce_60d>0 or pos_120d>0.80)) else 0", "cninfo_notices_5y_pit.db + a_three_statements_pit",
     "Active windows 2021H1 & 2025-2026 only; negative trap indicator", "极少数真有大资金接盘的重组题材可能短线脉冲"),
    ("SFCF_28", "真增持低位落地90日", "真回购真增持排忽悠", "buyback_insider",
     "1 if (inc_exec_90d>0 & reduce_60d==0 & pos_120d<=0.60) else 0", "cninfo_notices_5y_pit.db + price_panel",
     "Active windows 2021H1 & 2025-2026 only; pub_datetime_cst<=T 15:00", "只增持几十万元象征性完成需防范基本面恶化"),
    ("SFCF_29", "忽悠式维稳增持计划毒药", "真回购真增持排忽悠", "buyback_insider",
     "1 if (inc_plan_90d>0 & inc_exec_90d==0 & (reduce_60d>0 or pledge_60d>0 or (ret_60d<-0.25 and FCF_TTM<=0))) else 0", "cninfo_notices_5y_pit.db + a_three_statements_pit",
     "Active windows 2021H1 & 2025-2026 only; negative trap indicator", "大股东高质押下口头增持维稳多为防平仓拖延术"),
    ("SFCF_30", "大股东高管90日减持密度", "真回购真增持排忽悠", "buyback_insider",
     "count_90d(reduce_notices)", "cninfo_notices_5y_pit.db",
     "Active windows 2021H1 & 2025-2026 only; pub_datetime_cst<=T 15:00", "财务投资者正常清仓在极强主升景气初期偶有踏空"),
    ("SFCF_31", "股东回报真假行动净分90日", "真回购真增持排忽悠", "buyback_insider",
     "(bb_cancel_true + bb_exec_true + inc_exec_true) - (reduce_90d + hype_bb_trap)", "cninfo_notices_5y_pit.db + a_three_statements_pit",
     "Active windows 2021H1 & 2025-2026 only; pub_datetime_cst<=T 15:00", "公告稀少期间截面区分度集中在事件发生后90日内"),
    ("SFCF_32", "分红实施落地叠加FCF覆盖", "真回购真增持排忽悠", "buyback_insider",
     "1 if (div_impl_60d>0 & FCF_TTM >= div_amt_ttm) else 0", "cninfo_notices_5y_pit.db + a_three_statements_pit",
     "Active windows 2021H1 & 2025-2026 only; pub_datetime_cst<=T 15:00", "除权日前后若基本面周期见顶仍会出现填权失败"),

    ("SFCF_33", "低PE加真FCF收益率双核", "熊市与非科技压舱石", "bear_ballast_composite",
     "0.5*rank(fcf_yield_ev) + 0.5*rank(1/peTTM_pit_pos)", "a_three_statements_pit + a_valuation_isst_pit",
     "Requires peTTM_pit>0 & FCF_TTM>0; causal at T", "周期顶低PE+高FCF仍受供给扩张周期压制"),
    ("SFCF_34", "FCF加股息双重现金回报率", "熊市与非科技压舱石", "bear_ballast_composite",
     "0.5*rank(fcf_yield_ev) + 0.5*rank(div_yield_12m)", "a_three_statements_pit + ex-div cash payout",
     "Full 2016-2026 causal cross-sectional rank", "高回报但营收连跌两位数时需防萎缩型缩水"),
    ("SFCF_35", "行业供给收缩加真FCF现金牛", "熊市与非科技压舱石", "bear_ballast_composite",
     "0.5*rank(-sw2_capex_pct3y) + 0.5*rank(fcf_yield_ev)", "a_three_statements_pit + sw_2021_pit_clean",
     "Industry CapEx trough + firm FCF yield", "若所在行业因技术颠覆永久失宠则供给收缩失效"),
    ("SFCF_36", "红利低波加低回撤防御盾", "熊市与非科技压舱石", "bear_ballast_composite",
     "0.34*rank(-vol_60d) + 0.33*rank(-max_dd_120d) + 0.33*rank(div_yield_12m)", "a_daily + a_valuation_isst_pit",
     "Full 2016-2026 strictly causal price & dividend rank", "风险偏好极度亢奋的成长主升浪中相对跑输小盘成长"),
    ("SFCF_37", "盈利含金量加净现金加ROIC甜点", "熊市与非科技压舱石", "bear_ballast_composite",
     "0.34*rank(ocf_to_ni) + 0.33*rank(net_cash_to_mv) + 0.33*rank(roic_sweet)", "a_three_statements_pit + a_valuation_isst_pit",
     "Full 2016-2026 causal fundamental quality rank", "高净现金公司若管理层长期低效资本配置会持续折价"),
    ("SFCF_38", "反价值陷阱基本面底线复合分", "熊市与非科技压舱石", "bear_ballast_composite",
     "0.35*rank(fcf_yield_ev) + 0.25*rank(gm_q_yoy) + 0.20*rank(rev_q_yoy) + 0.20*rank(fcf_div_cov)", "a_three_statements_pit + ex-div cash payout",
     "Full 2016-2026 strictly causal rank", "金融地产营收毛利口径与制造业不同时按截面统一排序"),
    ("SFCF_39", "行业出清龙头份额与毛利护城河", "熊市与非科技压舱石", "bear_ballast_composite",
     "0.35*rank(rev_share_yoy) + 0.35*rank(gm_q_yoy) + 0.30*rank(-sw2_capex_yoy)", "a_three_statements_pit + sw_2021_pit_clean",
     "Full 2016-2026 strictly causal peer-relative moat", "并购驱动的假性营收份额扩张若伴随商誉高企会打折"),
    ("SFCF_40", "SFCF全天候压舱石总分", "熊市与非科技压舱石", "bear_ballast_composite",
     "mean_rank(P1_supply_clear, P2_fcf_cash_cow_anti_trap, P3_true_fcf_div_lowvol)", "a_three_statements_pit + a_daily + a_valuation_isst_pit + sw2_pit",
     "Uniform 2016-2026 Train-frozen weights (zero OOS tuning)", "2019至2020与2025至2026亢奋成长牛市中相对跑输高Beta成长但显著压降暴跌率"),
]


def evaluate_all(panel: dict, fm: dict, cn: dict) -> tuple[dict, list[dict]]:
    n_s, n_t = panel["n_s"], panel["n_t"]
    dates_arr = panel["dates_arr"]
    buyable = panel["buyable_t"]
    t0 = panel["t_eval0"]
    t_tr_end = panel["t_train_end"]
    t_oos0 = panel["t_oos_start"]

    sup_mat = panel["super_id_mat"]
    sw2_mat = panel["sw2_id_mat"]
    pe_pit = panel["pe_pit"]
    pb_pit = panel["pb_pit"]
    mv_yi = panel["mv_yi"]
    pos_120d = panel["pos_120d"]
    ret_60d = panel["ret_60d"]
    vol_60d = panel["vol_60d"]
    max_dd_120d = panel["max_dd_120d"]
    dat12 = panel["dat12"]

    f60, f120 = panel["f60"], panel["f120"]
    csi_r60, csi_r120 = panel["csi_r60"], panel["csi_r120"]
    ew_r60, ew_r120 = panel["ew_r60"], panel["ew_r120"]

    val_mat = fm["val_mat"]
    fi_map = fm["f_idx"]
    rep_idx_mat = fm["rep_idx_mat"]
    ev_day = cn["ev_day"]
    ev_i = cn["ev_to_i"]
    act_cn = cn["active_cn_t"]
    t_to_cn_col = cn["t_to_cn_col"]

    sub_defs = [
        ("2016_2024", "2016-01-01", "2024-12-31"),
        ("2016_2017", "2016-01-01", "2017-12-31"),
        ("2018", "2018-01-01", "2018-12-31"),
        ("2019_2020", "2019-01-01", "2020-12-31"),
        ("2021_2022", "2021-01-01", "2022-12-31"),
        ("2022_bear", "2022-01-01", "2022-12-31"),
        ("2023_dividend", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("oos_2025_2026", "2025-01-01", "2026-11-27"),
    ]
    sub_ranges = {nm: (max(int(np.searchsorted(dates_arr, ds, side="left")), t0),
                       min(int(np.searchsorted(dates_arr, de, side="right")) - 1, n_t - 1))
                  for nm, ds, de in sub_defs}
    p_names = [s[0] for s in sub_defs]

    n_f = 40
    daily_rec = {fi: {h: {"t": [], "ic": [], "q5r": [], "q1r": [], "q5c": [], "q1c": [], "q5e": [], "q1e": [],
                          "q5w": [], "q1w": [], "q5c10": [], "q1c10": [], "q5c20": [], "q1c20": []}
                      for h in (60, 120)} for fi in range(n_f)}
    sec_acc = {fi: {si: {"tr_q5e": [], "tr_q1e": [], "tr_ic": [], "oo_q5e": [], "oo_q1e": [], "oo_ic": []}
                    for si in range(5)} for fi in range(n_f)}

    def mk_cohort_acc():
        return {"n": 0, "sr": 0.0, "sec": 0.0, "see": 0.0, "swr": 0.0, "sw": 0.0, "nw": 0, "sl": 0.0, "nl": 0, "sc10": 0.0, "sc20": 0.0}

    cohort_keys = [
        "p1_sw2_trough_20", "p1_sw2_peak_80", "p1_sw2_clear_leader", "p1_sw2_boom_chase",
        "p1_sw2_cip_down_4q", "p1_sw2_cip_up",
        "p2_low_pe10_all", "p2_low_pe10_true_cashcow", "p2_low_pe10_value_trap",
        "p2_low_pb1_all", "p2_low_pb1_true_cashcow", "p2_low_pb1_value_trap",
        "p2_roic_neg", "p2_roic_0_5", "p2_roic_5_10", "p2_roic_10_20", "p2_roic_20_30", "p2_roic_gt30",
        "p2_lowpe_roic_lt5", "p2_lowpe_roic_10_25", "p2_lowpe_roic_gt30",
        "p3_dy_0", "p3_dy_0_2", "p3_dy_2_4", "p3_dy_4_6", "p3_dy_ge6",
        "p3_dy4_fcf_covered", "p3_dy4_fcf_uncovered", "p3_dy4_streak3_covered",
        "p4_bb_cancel_true", "p4_bb_exec_true", "p4_bb_plan_hype",
        "p4_inc_exec_true", "p4_inc_plan_hype", "p4_reduce_60d", "p4_div_impl_cov", "p4_div_impl_uncov",
        "p5_sfcf40_q5", "p5_sfcf40_q1", "p5_sfcf40_d10", "p5_sfcf40_d1",
    ]
    anat = {p: {h: {ck: mk_cohort_acc() for ck in cohort_keys} for h in (60, 120)} for p in p_names}

    def upd_acc(acc: dict, r: np.ndarray, ec: np.ndarray, ee: np.ndarray):
        m = np.isfinite(r)
        n = int(np.sum(m))
        if n == 0:
            return
        rv = r[m].astype(np.float64)
        ecv = ec[m & np.isfinite(ec)].astype(np.float64)
        eev = ee[m & np.isfinite(ee)].astype(np.float64)
        acc["n"] += n
        acc["sr"] += float(np.sum(rv))
        acc["sec"] += float(np.sum(ecv))
        acc["see"] += float(np.sum(eev))
        w_m = rv > 0
        acc["swr"] += float(np.sum(w_m))
        nw = int(np.sum(w_m))
        nl = n - nw
        if nw > 0:
            acc["sw"] += float(np.sum(rv[w_m]))
            acc["nw"] += nw
        if nl > 0:
            acc["sl"] += float(np.sum(rv[~w_m]))
            acc["nl"] += nl
        acc["sc10"] += float(np.sum(rv <= -0.10))
        acc["sc20"] += float(np.sum(rv <= -0.20))

    t_period_tags = [[] for _ in range(n_t)]
    for nm, (a, b) in sub_ranges.items():
        for t in range(a, b + 1):
            t_period_tags[t].append(nm)

    # Dividend proxy verification snapshots
    div_audit = {}
    for tk_chk in ("601088", "600519", "601398", "000651", "600036"):
        si = panel["c2s"].get(tk_chk)
        if si is not None:
            snaps = {}
            for d_chk in ("2022-12-30", "2023-12-29", "2024-12-31", "2025-12-31", "2026-11-26"):
                ti = min(int(np.searchsorted(dates_arr, d_chk, side="right")) - 1, n_t - 1)
                ri = rep_idx_mat[si, ti]
                fcf_val = float(val_mat[ri, fi_map["fcf_ttm_yi"]])
                bsd_val = float(val_mat[ri, fi_map["bs_imp_div_yi"]])
                snaps[d_chk] = {
                    "div_yield_12m": round(float(np.clip(dat12[si, ti] / mv_yi[si, ti], 0.0, 0.25)), 4) if (np.isfinite(mv_yi[si, ti]) and mv_yi[si, ti] > 0.1) else None,
                    "div_amt_ttm_yi": round(float(dat12[si, ti]), 2),
                    "fcf_ttm_yi": round(fcf_val, 2) if np.isfinite(fcf_val) else None,
                    "bs_imp_div_yi": round(bsd_val, 2) if np.isfinite(bsd_val) else None,
                }
            div_audit[tk_chk] = snaps

    c_fcf = fi_map["fcf_ttm_yi"]
    c_ocf = fi_map["ocf_ttm_yi"]
    c_cx = fi_map["capex_ttm_yi"]
    c_ni = fi_map["ni_ttm_yi"]
    c_rev = fi_map["rev_ttm_yi"]
    c_rev4 = fi_map["rev_ttm_lag4_yi"]
    c_dnet = fi_map["debt_net_yi"]
    c_nc = fi_map["net_cash_yi"]
    c_roic = fi_map["roic_ttm"]
    c_rqy = fi_map["rev_q_yoy"]
    c_gmq = fi_map["gm_q_yoy"]
    c_cxf = fi_map["capex_to_fa_yoy_chg"]
    c_bsd = fi_map["bs_imp_div_yi"]
    c_fstr = fi_map["fcf_pos_streak"]

    log(f"Running daily cross-sectional evaluation & anatomy t=[{t0}..{n_t-2}]...")
    t_start_loop = time.time()

    for t in range(t0, n_t - 1):
        b_m = buyable[:, t]
        nb = int(np.sum(b_m))
        if nb < 100:
            continue

        sup_v = sup_mat[b_m, t]
        s2_v = sw2_mat[b_m, t]
        s2_ok = s2_v >= 0

        mv_v = mv_yi[b_m, t].astype(np.float64)
        pe_v = pe_pit[b_m, t].astype(np.float64)
        pb_v = pb_pit[b_m, t].astype(np.float64)
        pos120_v = pos_120d[b_m, t].astype(np.float64)
        ret60_v = ret_60d[b_m, t].astype(np.float64)
        vol60_v = vol_60d[b_m, t].astype(np.float64)
        mdd120_v = max_dd_120d[b_m, t].astype(np.float64)
        dat_v = dat12[b_m, t].astype(np.float64)
        dat_lag1 = dat12[b_m, max(0, t - 252)].astype(np.float64) if t >= 252 else np.zeros(nb, dtype=np.float64)
        dat_lag2 = dat12[b_m, max(0, t - 504)].astype(np.float64) if t >= 504 else np.zeros(nb, dtype=np.float64)
        mv_ok = np.isfinite(mv_v) & (mv_v > 0.1)
        dy_v = np.where(mv_ok, np.clip(dat_v / np.where(mv_ok, mv_v, 1.0), 0.0, 0.25), np.nan)
        dyp_v = np.where(mv_ok, np.clip(dat_lag1 / np.where(mv_ok, mv_v, 1.0), 0.0, 0.25), np.nan)
        dy2_v = np.where(mv_ok, np.clip(dat_lag2 / np.where(mv_ok, mv_v, 1.0), 0.0, 0.25), np.nan)
        dstr_v = ((np.nan_to_num(dy_v, nan=0.0) > 0.002).astype(np.float64) +
                  (np.nan_to_num(dyp_v, nan=0.0) > 0.002).astype(np.float64) +
                  (np.nan_to_num(dy2_v, nan=0.0) > 0.002).astype(np.float64))

        rm = val_mat[rep_idx_mat[b_m, t]]
        fcf_v = rm[:, c_fcf].astype(np.float64)
        ocf_v = rm[:, c_ocf].astype(np.float64)
        cx_v = rm[:, c_cx].astype(np.float64)
        ni_v = rm[:, c_ni].astype(np.float64)
        rev_v = rm[:, c_rev].astype(np.float64)
        rev4_v = rm[:, c_rev4].astype(np.float64)
        dnet_v = rm[:, c_dnet].astype(np.float64)
        ncash_v = rm[:, c_nc].astype(np.float64)
        roic_v = rm[:, c_roic].astype(np.float64)
        rqy_v = rm[:, c_rqy].astype(np.float64)
        gmq_v = rm[:, c_gmq].astype(np.float64)
        cx_fa_chg_v = rm[:, c_cxf].astype(np.float64)
        bs_div_v = rm[:, c_bsd].astype(np.float64)
        fcf_str_v = rm[:, c_fstr].astype(np.float64)

        s2_idx_safe = np.maximum(s2_v, 0)
        sw2_pct3y = np.where(s2_ok, fm["sw2_capex_pct3y"][s2_idx_safe, t], np.nan)
        sw2_cx_yoy = np.where(s2_ok, fm["sw2_capex_yoy"][s2_idx_safe, t], np.nan)
        sw2_cp_yoy = np.where(s2_ok, fm["sw2_cip_yoy"][s2_idx_safe, t], np.nan)
        sw2_cp_dnq = np.where(s2_ok, fm["sw2_cip_down_q"][s2_idx_safe, t], np.nan)
        sw2_fc_yoy = np.where(s2_ok, fm["sw2_fa_cip_yoy"][s2_idx_safe, t], np.nan)
        sw2_rv = np.where(s2_ok, fm["sw2_rev_ttm"][s2_idx_safe, t], np.nan)

        t_lag252 = max(0, t - 252)
        sw2_rv_lag = np.where(s2_ok, fm["sw2_rev_ttm"][s2_idx_safe, t_lag252], np.nan)
        sh_now = np.divide(rev_v, sw2_rv, out=np.full(nb, np.nan), where=((rev_v > 0) & (sw2_rv > 1.0)))
        sh_old = np.divide(rev4_v, sw2_rv_lag, out=np.full(nb, np.nan), where=((rev4_v > 0) & (sw2_rv_lag > 1.0)))
        rev_share_yoy = np.where((sh_now > 0) & (sh_old > 0), np.clip(sh_now / np.maximum(sh_old, 1e-9) - 1.0, -0.8, 2.0), np.nan)

        ev_v = np.where(mv_v > 0.1, mv_v + np.where(np.isfinite(dnet_v), dnet_v, 0.0), np.nan)
        fcf_yld = np.divide(fcf_v, ev_v, out=np.full(nb, np.nan), where=(np.isfinite(fcf_v) & np.isfinite(ev_v) & (ev_v > 0.5)))
        fcf_yld = np.clip(fcf_yld, -0.5, 0.5)

        fcf_to_ni = np.full(nb, np.nan, dtype=np.float64)
        ok_ni = np.isfinite(fcf_v) & np.isfinite(ni_v)
        fcf_to_ni[ok_ni] = np.where(ni_v[ok_ni] > 0.01, np.clip(fcf_v[ok_ni] / np.maximum(ni_v[ok_ni], 0.01), -1.0, 3.0), -1.0)

        ocf_to_ni = np.full(nb, np.nan, dtype=np.float64)
        ok_oni = np.isfinite(ocf_v) & np.isfinite(ni_v)
        ocf_to_ni[ok_oni] = np.where(ni_v[ok_oni] > 0.01, np.clip(ocf_v[ok_oni] / np.maximum(ni_v[ok_oni], 0.01), -1.0, 3.0), -1.0)

        capex_disc = np.full(nb, np.nan, dtype=np.float64)
        ok_oc = np.isfinite(ocf_v) & np.isfinite(cx_v)
        capex_disc[ok_oc] = np.where(ocf_v[ok_oc] > 0.01, 1.0 - np.clip(cx_v[ok_oc] / np.maximum(ocf_v[ok_oc], 0.01), 0.0, 2.0), -1.0)

        net_cash_mv = np.divide(ncash_v, mv_v, out=np.full(nb, np.nan), where=((mv_v > 0.1) & np.isfinite(ncash_v)))
        net_cash_mv = np.clip(net_cash_mv, -2.0, 2.0)
        roic_sweet = np.where(np.isfinite(roic_v), -np.abs(roic_v - 0.16), np.nan)
        ep_pos = np.divide(1.0, pe_v, out=np.full(nb, np.nan), where=((pe_v > 0) & (pe_v < 200)))

        fcf_div_cov = np.zeros(nb, dtype=np.float64)
        ok_cov = (dat_v > 0.005) & np.isfinite(fcf_v)
        fcf_div_cov[ok_cov] = np.clip(fcf_v[ok_cov] / np.maximum(dat_v[ok_cov], 0.005), -2.0, 4.0)
        true_div_q = np.where(np.isfinite(dy_v) & np.isfinite(fcf_v), dy_v * np.clip(fcf_div_cov, 0.0, 1.5), np.nan)

        bs_imp_yld = np.divide(bs_div_v, mv_v, out=np.full(nb, np.nan), where=((mv_v > 0.1) & np.isfinite(bs_div_v)))
        bs_imp_yld = np.clip(bs_imp_yld, 0.0, 0.25)
        div_grow = np.where((mv_v > 0.1) & np.isfinite(dy_v) & np.isfinite(dyp_v),
                            np.clip((dy_v - dyp_v) / np.maximum(dyp_v, 0.005), -1.0, 3.0), np.nan)

        F = np.full((n_f, nb), np.nan, dtype=np.float32)
        F[0] = -sw2_pct3y
        F[1] = -sw2_cx_yoy
        F[2] = -sw2_cp_yoy
        F[3] = sw2_cp_dnq
        F[4] = -sw2_fc_yoy
        F[5] = (1.0 - sw2_pct3y) * np.clip(gmq_v, -0.15, 0.15)
        F[6] = (1.0 - sw2_pct3y) * np.clip(rev_share_yoy, -0.5, 0.5)
        F[7] = 0.5 * cs_rank_pct(-cx_fa_chg_v) + 0.5 * cs_rank_pct(gmq_v)

        F[8] = fcf_yld
        F[9] = fcf_to_ni
        F[10] = fcf_str_v
        F[11] = ocf_to_ni
        F[12] = capex_disc
        F[13] = net_cash_mv
        F[14] = roic_sweet
        r_fy = cs_rank_pct(fcf_yld)
        r_rs = cs_rank_pct(roic_sweet)
        r_rq = cs_rank_pct(rqy_v)
        r_gm = cs_rank_pct(gmq_v)
        F[15] = 0.35 * r_fy + 0.25 * r_rs + 0.20 * r_rq + 0.20 * r_gm

        r_dy = cs_rank_pct(dy_v)
        r_vol = cs_rank_pct(-vol60_v)
        r_pb = cs_rank_pct(-np.where(pb_v > 0, pb_v, np.nan))
        F[16] = dy_v
        F[17] = dstr_v
        F[18] = fcf_div_cov
        F[19] = true_div_q
        F[20] = 0.5 * r_dy + 0.5 * r_vol
        F[21] = bs_imp_yld
        F[22] = 0.5 * r_dy + 0.5 * r_pb
        F[23] = div_grow

        is_cn_act = bool(act_cn[t])
        if is_cn_act:
            def wsum(k: str, win: int) -> np.ndarray:
                lo_t = max(0, t - win + 1)
                cols_win = t_to_cn_col[lo_t:t + 1]
                cols_ok = cols_win[cols_win >= 0]
                if len(cols_ok) == 0:
                    return np.zeros(nb, dtype=np.int32)
                return np.sum(ev_day[ev_i[k]][b_m][:, cols_ok], axis=1, dtype=np.int32)

            bbc = wsum("bb_cancel", 120)
            bbe = wsum("bb_exec", 90)
            bbp = wsum("bb_plan", 90)
            ince = wsum("inc_exec", 90)
            incp = wsum("inc_plan", 90)
            red60 = wsum("reduce", 60)
            red90 = wsum("reduce", 90)
            plg60 = wsum("pledge", 60)
            div60 = wsum("div_impl", 60)
            div30 = wsum("div_impl", 30)

            fcf_pos = np.isfinite(fcf_v) & (fcf_v > 0)
            no_red = red60 == 0
            f25 = np.where(fcf_pos & no_red, bbc, 0.0).astype(np.float32)
            f26 = np.where(fcf_pos & no_red, bbe, 0.0).astype(np.float32)
            f27 = np.where((bbp > 0) & ((~fcf_pos) | (red60 > 0) | (pos120_v > 0.80)), 1.0, 0.0).astype(np.float32)
            f28 = np.where((ince > 0) & no_red & (pos120_v <= 0.60), 1.0, 0.0).astype(np.float32)
            f29 = np.where((incp > 0) & (ince == 0) & ((red60 > 0) | (plg60 > 0) | ((ret60_v < -0.25) & (~fcf_pos))), 1.0, 0.0).astype(np.float32)
            f30 = red90.astype(np.float32)
            f31 = (f25 + f26 + f28) - (f30 + f27)
            f32 = np.where((div60 > 0) & np.isfinite(fcf_v) & (fcf_v >= dat_v), 1.0, 0.0).astype(np.float32)
            F[24], F[25], F[26], F[27], F[28], F[29], F[30], F[31] = f25, f26, f27, f28, f29, f30, f31, f32

        r_ep = cs_rank_pct(ep_pos)
        r_mdd = cs_rank_pct(-mdd120_v)
        r_ocf = cs_rank_pct(ocf_to_ni)
        r_nc = cs_rank_pct(net_cash_mv)
        r_fcov = cs_rank_pct(fcf_div_cov)
        r_rsh = cs_rank_pct(rev_share_yoy)
        r_s2y = cs_rank_pct(-sw2_cx_yoy)
        r_s2p = cs_rank_pct(-sw2_pct3y)
        r_tdq = cs_rank_pct(true_div_q)

        F[32] = 0.5 * r_fy + 0.5 * r_ep
        F[33] = 0.5 * r_fy + 0.5 * r_dy
        F[34] = 0.5 * r_s2p + 0.5 * r_fy
        F[35] = 0.34 * r_vol + 0.33 * r_mdd + 0.33 * r_dy
        F[36] = 0.34 * r_ocf + 0.33 * r_nc + 0.33 * r_rs
        F[37] = 0.35 * r_fy + 0.25 * r_gm + 0.20 * r_rq + 0.20 * r_fcov
        F[38] = 0.35 * r_rsh + 0.35 * r_gm + 0.30 * r_s2y

        # Safe nanmean without empty-slice RuntimeWarning
        r_f6 = cs_rank_pct(F[6])
        p1_score = np.where(np.isfinite(r_s2p) & np.isfinite(r_f6), 0.5 * (r_s2p + r_f6),
                            np.where(np.isfinite(r_s2p), r_s2p, r_f6))
        p2_score = F[15]
        p3_score = np.where(np.isfinite(r_tdq) & np.isfinite(r_vol), 0.5 * (r_tdq + r_vol),
                            np.where(np.isfinite(r_tdq), r_tdq, r_vol))
        stack_s = np.vstack([p1_score, p2_score, p3_score])
        cnt_ok = np.sum(np.isfinite(stack_s), axis=0)
        sum_ok = np.sum(np.where(np.isfinite(stack_s), stack_s, 0.0), axis=0)
        sfcf40 = np.divide(sum_ok, cnt_ok, out=np.full(nb, np.nan, dtype=np.float32), where=(cnt_ok > 0))
        F[39] = sfcf40

        p_tags = t_period_tags[t]
        for H, f_r, c_vec, e_vec in ((60, f60, csi_r60, ew_r60), (120, f120, csi_r120, ew_r120)):
            r_v = f_r[b_m, t]
            if not np.any(np.isfinite(r_v)):
                continue
            c_v = r_v - c_vec[t]
            e_v = r_v - e_vec[t]

            if (t % 2 == 0) or is_cn_act:
                for fi in range(n_f):
                    fv = F[fi]
                    m = np.isfinite(fv) & np.isfinite(r_v)
                    nm = int(np.sum(m))
                    if nm < 80:
                        continue
                    x_m = fv[m]
                    y_r, y_c, y_e = r_v[m], c_v[m], e_v[m]
                    uniq_n = len(np.unique(x_m))
                    if uniq_n <= 8:
                        q5_m = x_m > 0
                        q1_m = x_m <= 0
                        if int(np.sum(q5_m)) < 1 or int(np.sum(q1_m)) < 20:
                            continue
                    else:
                        q20, q80 = np.quantile(x_m, 0.20), np.quantile(x_m, 0.80)
                        if q80 <= q20:
                            continue
                        q5_m = x_m >= q80
                        q1_m = x_m <= q20
                    ic = spearman_1d(x_m, y_e)
                    rec = daily_rec[fi][H]
                    rec["t"].append(t)
                    rec["ic"].append(ic)
                    rec["q5r"].append(float(np.mean(y_r[q5_m])))
                    rec["q1r"].append(float(np.mean(y_r[q1_m])))
                    rec["q5c"].append(float(np.nanmean(y_c[q5_m])))
                    rec["q1c"].append(float(np.nanmean(y_c[q1_m])))
                    rec["q5e"].append(float(np.nanmean(y_e[q5_m])))
                    rec["q1e"].append(float(np.nanmean(y_e[q1_m])))
                    rec["q5w"].append(float(np.mean(y_r[q5_m] > 0)))
                    rec["q1w"].append(float(np.mean(y_r[q1_m] > 0)))
                    rec["q5c10"].append(float(np.mean(y_r[q5_m] <= -0.10)))
                    rec["q1c10"].append(float(np.mean(y_r[q1_m] <= -0.10)))
                    rec["q5c20"].append(float(np.mean(y_r[q5_m] <= -0.20)))
                    rec["q1c20"].append(float(np.mean(y_r[q1_m] <= -0.20)))

                    if ((t % 5 == 0) or is_cn_act) and (t <= t_tr_end or t >= t_oos0):
                        sup_m = sup_v[m]
                        is_oos_t = t >= t_oos0
                        for si in range(5):
                            sm = sup_m == si
                            if int(np.sum(sm)) < 25:
                                continue
                            xs, ys = x_m[sm], y_e[sm]
                            if len(np.unique(xs)) <= 8:
                                sq5, sq1 = xs > 0, xs <= 0
                                if int(np.sum(sq5)) < 1 or int(np.sum(sq1)) < 10:
                                    continue
                            else:
                                sq20, sq80 = np.quantile(xs, 0.20), np.quantile(xs, 0.80)
                                if sq80 <= sq20:
                                    continue
                                sq5, sq1 = xs >= sq80, xs <= sq20
                            sic = spearman_1d(xs, ys)
                            sa = sec_acc[fi][si]
                            if is_oos_t:
                                if np.isfinite(sic): sa["oo_ic"].append(sic)
                                sa["oo_q5e"].append(float(np.mean(ys[sq5])))
                                sa["oo_q1e"].append(float(np.mean(ys[sq1])))
                            else:
                                if np.isfinite(sic): sa["tr_ic"].append(sic)
                                sa["tr_q5e"].append(float(np.mean(ys[sq5])))
                                sa["tr_q1e"].append(float(np.mean(ys[sq1])))

            cohorts_t = {
                "p1_sw2_trough_20": np.isfinite(sw2_pct3y) & (sw2_pct3y <= 0.20),
                "p1_sw2_peak_80": np.isfinite(sw2_pct3y) & (sw2_pct3y >= 0.80),
                "p1_sw2_clear_leader": np.isfinite(sw2_pct3y) & (sw2_pct3y <= 0.30) & (rev_share_yoy > 0.02) & (gmq_v >= 0),
                "p1_sw2_boom_chase": np.isfinite(sw2_pct3y) & (sw2_pct3y >= 0.70) & (sw2_cx_yoy >= 0.20),
                "p1_sw2_cip_down_4q": np.isfinite(sw2_cp_dnq) & (sw2_cp_dnq >= 4),
                "p1_sw2_cip_up": np.isfinite(sw2_cp_yoy) & (sw2_cp_yoy >= 0.20),

                "p2_low_pe10_all": (pe_v > 0) & (pe_v < 10.0),
                "p2_low_pe10_true_cashcow": (pe_v > 0) & (pe_v < 10.0) & (fcf_yld >= 0.04) & (roic_v >= 0.08) & (roic_v <= 0.25) & (rqy_v >= 0) & (gmq_v >= -0.01),
                "p2_low_pe10_value_trap": (pe_v > 0) & (pe_v < 10.0) & ((fcf_yld < 0) | (roic_v < 0.05) | (rqy_v < -0.10) | (gmq_v < -0.02)),
                "p2_low_pb1_all": (pb_v > 0) & (pb_v < 1.0),
                "p2_low_pb1_true_cashcow": (pb_v > 0) & (pb_v < 1.0) & (fcf_yld >= 0.04) & (rqy_v >= 0) & (gmq_v >= -0.01),
                "p2_low_pb1_value_trap": (pb_v > 0) & (pb_v < 1.0) & ((fcf_yld < 0) | (rqy_v < -0.10) | (gmq_v < -0.02)),

                "p2_roic_neg": np.isfinite(roic_v) & (roic_v < 0.0),
                "p2_roic_0_5": np.isfinite(roic_v) & (roic_v >= 0.0) & (roic_v < 0.05),
                "p2_roic_5_10": np.isfinite(roic_v) & (roic_v >= 0.05) & (roic_v < 0.10),
                "p2_roic_10_20": np.isfinite(roic_v) & (roic_v >= 0.10) & (roic_v < 0.20),
                "p2_roic_20_30": np.isfinite(roic_v) & (roic_v >= 0.20) & (roic_v < 0.30),
                "p2_roic_gt30": np.isfinite(roic_v) & (roic_v >= 0.30),
                "p2_lowpe_roic_lt5": (pe_v > 0) & (pe_v < 12.0) & np.isfinite(roic_v) & (roic_v < 0.05),
                "p2_lowpe_roic_10_25": (pe_v > 0) & (pe_v < 12.0) & np.isfinite(roic_v) & (roic_v >= 0.10) & (roic_v <= 0.25),
                "p2_lowpe_roic_gt30": (pe_v > 0) & (pe_v < 12.0) & np.isfinite(roic_v) & (roic_v > 0.30),

                "p3_dy_0": np.isfinite(dy_v) & (dy_v < 0.001),
                "p3_dy_0_2": np.isfinite(dy_v) & (dy_v >= 0.001) & (dy_v < 0.02),
                "p3_dy_2_4": np.isfinite(dy_v) & (dy_v >= 0.02) & (dy_v < 0.04),
                "p3_dy_4_6": np.isfinite(dy_v) & (dy_v >= 0.04) & (dy_v < 0.06),
                "p3_dy_ge6": np.isfinite(dy_v) & (dy_v >= 0.06),
                "p3_dy4_fcf_covered": np.isfinite(dy_v) & (dy_v >= 0.04) & np.isfinite(fcf_v) & (fcf_v >= dat_v),
                "p3_dy4_fcf_uncovered": np.isfinite(dy_v) & (dy_v >= 0.04) & np.isfinite(fcf_v) & (fcf_v < dat_v * 0.5),
                "p3_dy4_streak3_covered": np.isfinite(dy_v) & (dy_v >= 0.04) & (dstr_v >= 3.0) & np.isfinite(fcf_v) & (fcf_v >= dat_v),
            }
            if is_cn_act:
                cohorts_t.update({
                    "p4_bb_cancel_true": F[24] > 0,
                    "p4_bb_exec_true": F[25] > 0,
                    "p4_bb_plan_hype": F[26] > 0,
                    "p4_inc_exec_true": F[27] > 0,
                    "p4_inc_plan_hype": F[28] > 0,
                    "p4_reduce_60d": red60 > 0,
                    "p4_div_impl_cov": (div30 > 0) & np.isfinite(fcf_v) & (fcf_v >= dat_v),
                    "p4_div_impl_uncov": (div30 > 0) & np.isfinite(fcf_v) & (fcf_v < dat_v * 0.5),
                })

            if np.any(np.isfinite(sfcf40)):
                sq80, sq20 = np.nanquantile(sfcf40, 0.80), np.nanquantile(sfcf40, 0.20)
                sq90, sq10 = np.nanquantile(sfcf40, 0.90), np.nanquantile(sfcf40, 0.10)
                cohorts_t.update({
                    "p5_sfcf40_q5": np.isfinite(sfcf40) & (sfcf40 >= sq80),
                    "p5_sfcf40_q1": np.isfinite(sfcf40) & (sfcf40 <= sq20),
                    "p5_sfcf40_d10": np.isfinite(sfcf40) & (sfcf40 >= sq90),
                    "p5_sfcf40_d1": np.isfinite(sfcf40) & (sfcf40 <= sq10),
                })

            for ck, cmask in cohorts_t.items():
                if not np.any(cmask):
                    continue
                rc, ecc, eec = r_v[cmask], c_v[cmask], e_v[cmask]
                for p_nm in p_tags:
                    upd_acc(anat[p_nm][H][ck], rc, ecc, eec)

    log(f"Daily evaluation finished in {time.time() - t_start_loop:.1f}s")

    anat_clean = {}
    for p_nm in p_names:
        anat_clean[p_nm] = {}
        for h in (60, 120):
            anat_clean[p_nm][f"{h}d"] = {}
            for ck, acc in anat[p_nm][h].items():
                n = acc["n"]
                if n == 0:
                    anat_clean[p_nm][f"{h}d"][ck] = {"n": 0}
                else:
                    mw = acc["sw"] / acc["nw"] if acc["nw"] > 0 else np.nan
                    ml = acc["sl"] / acc["nl"] if acc["nl"] > 0 else np.nan
                    pay = mw / abs(ml) if (np.isfinite(mw) and np.isfinite(ml) and abs(ml) > 1e-9) else np.nan
                    anat_clean[p_nm][f"{h}d"][ck] = {
                        "n": n,
                        "wr": round(acc["swr"] / n, 4),
                        "mean": round(acc["sr"] / n, 4),
                        "ex_csi300": round(acc["sec"] / n, 4),
                        "ex_ew": round(acc["see"] / n, 4),
                        "payoff": round(pay, 3) if np.isfinite(pay) else None,
                        "crash_10": round(acc["sc10"] / n, 4),
                        "crash_20": round(acc["sc20"] / n, 4),
                    }

    factors_out = []
    for fi, spec in enumerate(FACTOR_SPECS):
        fid, name_zh, cat, pillar, formula, src, pit_rule, guard = spec

        def agg_period(h: int, t_lo: int, t_hi: int, direction: int = 1) -> dict:
            rec = daily_rec[fi][h]
            ts_np = np.array(rec["t"], dtype=np.int32)
            m = (ts_np >= t_lo) & (ts_np <= t_hi)
            if not np.any(m):
                return {"n_days": 0}
            ic_arr = np.array(rec["ic"], dtype=np.float64)[m] * direction
            q5r = np.array(rec["q5r"], dtype=np.float64)[m]
            q1r = np.array(rec["q1r"], dtype=np.float64)[m]
            q5c = np.array(rec["q5c"], dtype=np.float64)[m]
            q1c = np.array(rec["q1c"], dtype=np.float64)[m]
            q5e = np.array(rec["q5e"], dtype=np.float64)[m]
            q1e = np.array(rec["q1e"], dtype=np.float64)[m]
            q5w = np.array(rec["q5w"], dtype=np.float64)[m]
            q1w = np.array(rec["q1w"], dtype=np.float64)[m]
            q5c10 = np.array(rec["q5c10"], dtype=np.float64)[m]
            q1c10 = np.array(rec["q1c10"], dtype=np.float64)[m]
            q5c20 = np.array(rec["q5c20"], dtype=np.float64)[m]
            q1c20 = np.array(rec["q1c20"], dtype=np.float64)[m]
            if direction == -1:
                q5r, q1r = q1r, q5r
                q5c, q1c = q1c, q5c
                q5e, q1e = q1e, q5e
                q5w, q1w = q1w, q5w
                q5c10, q1c10 = q1c10, q5c10
                q5c20, q1c20 = q1c20, q5c20
            ic_fin = ic_arr[np.isfinite(ic_arr)]
            return {
                "n_days": int(np.sum(m)),
                "ic": round(float(np.mean(ic_fin)), 4) if len(ic_fin) > 0 else None,
                "q5_mean": round(float(np.mean(q5r)), 4),
                "q1_mean": round(float(np.mean(q1r)), 4),
                "q5_excsi": round(float(np.mean(q5c)), 4),
                "q5_exew": round(float(np.mean(q5e)), 4),
                "q5_q1_excsi": round(float(np.mean(q5c - q1c)), 4),
                "q5_q1_exew": round(float(np.mean(q5e - q1e)), 4),
                "q5_wr": round(float(np.mean(q5w)), 4),
                "q1_wr": round(float(np.mean(q1w)), 4),
                "q5_crash10": round(float(np.mean(q5c10)), 4),
                "q1_crash10": round(float(np.mean(q1c10)), 4),
                "crash10_chg": round(float(np.mean(q5c10 - q1c10)), 4),
                "crash20_chg": round(float(np.mean(q5c20 - q1c20)), 4),
            }

        tr120_raw = agg_period(120, *sub_ranges["2016_2024"], direction=1)
        tr60_raw = agg_period(60, *sub_ranges["2016_2024"], direction=1)
        score_sign = (tr120_raw.get("q5_q1_exew") or 0.0) + (tr60_raw.get("q5_q1_exew") or 0.0) + 0.5 * ((tr120_raw.get("ic") or 0.0) + (tr60_raw.get("ic") or 0.0))
        direction = 1 if score_sign >= 0 else -1

        tr60 = agg_period(60, *sub_ranges["2016_2024"], direction=direction)
        tr120 = agg_period(120, *sub_ranges["2016_2024"], direction=direction)
        p_1617 = agg_period(120, *sub_ranges["2016_2017"], direction=direction)
        p_2018 = agg_period(120, *sub_ranges["2018"], direction=direction)
        p_1920 = agg_period(120, *sub_ranges["2019_2020"], direction=direction)
        p_22 = agg_period(120, *sub_ranges["2022_bear"], direction=direction)
        p_23 = agg_period(120, *sub_ranges["2023_dividend"], direction=direction)
        oos60 = agg_period(60, *sub_ranges["oos_2025_2026"], direction=direction)
        oos120 = agg_period(120, *sub_ranges["oos_2025_2026"], direction=direction)

        sec_summary = {}
        pos_sec_train = 0
        for si, (sname, _) in enumerate(SUPER_SECTORS):
            sa = sec_acc[fi][si]
            tr_sp = float(np.mean(np.array(sa["tr_q5e"]) - np.array(sa["tr_q1e"])) * direction) if sa["tr_q5e"] else None
            tr_ic = float(np.mean(sa["tr_ic"]) * direction) if sa["tr_ic"] else None
            oo_sp = float(np.mean(np.array(sa["oo_q5e"]) - np.array(sa["oo_q1e"])) * direction) if sa["oo_q5e"] else None
            if tr_sp is not None and tr_sp > 0:
                pos_sec_train += 1
            sec_summary[sname] = {
                "train_ic_120d": round(tr_ic, 4) if tr_ic is not None else None,
                "train_q5_q1_exew_120d": round(tr_sp, 4) if tr_sp is not None else None,
                "oos_q5_q1_exew_120d": round(oo_sp, 4) if oo_sp is not None else None,
            }

        factors_out.append({
            "factor_id": fid,
            "name_zh": name_zh,
            "category": cat,
            "pillar": pillar,
            "formula_spec": formula,
            "data_sources": src,
            "pit_alignment_rule": pit_rule,
            "direction": direction,
            "sector_agnostic": True,
            "empirical_2016_2024": {
                "train_60d": tr60,
                "train_120d": tr120,
                "2016_2017": p_1617,
                "2018_bear": p_2018,
                "2019_2020_bull": p_1920,
                "2022_bear": p_22,
                "2023_stock": p_23,
                "oos_2025_2026_60d": oos60,
                "oos_2025_2026_120d": oos120,
                "positive_super_sectors_train_out_of_5": pos_sec_train,
                "super_sector_breakdown": sec_summary,
            },
            "value_trap_guard": guard,
        })

    stats_out = {
        "metadata": {
            "task": "Wave13_Task13A_Supply_FCF_Dividend_Buyback_Ballast",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "train_window": f"2016-01-01 to {TRAIN_END} (entry_idx + H <= {TRAIN_END})",
            "oos_window": f"{OOS_START} to {OOS_END} (blind OOS, zero tuning)",
            "cninfo_coverage": cn["audit_minmax"],
            "cninfo_by_year": cn["audit_by_year"],
            "cninfo_active_windows": cn["active_windows"],
            "cninfo_gap_note": cn["excluded_gap_note"],
            "cninfo_notice_counts": cn["audit_counts"],
            "dividend_proxy_verification": div_audit,
            "friction_rt": FRICTION_RT,
            "ex_ew_benchmark": "same-day equal-weight mean net return of all eligible liquid buyable stocks (amt20 >= 1.0 yi, non-ST, >=120d listed, non-limit-up, 30 bps RT)",
            "peak_rss_mb": rss_mb(),
        },
        "anatomy_by_era": anat_clean,
        "sfcf40_super_sector_symmetry": factors_out[-1]["empirical_2016_2024"]["super_sector_breakdown"],
    }
    return stats_out, factors_out


def main() -> None:
    if LOG_FILE.exists():
        LOG_FILE.unlink()
    log("Start Wave 13 Task 13A: Low-RSS (<2.0GB) Supply Contraction, True FCF, Dividend & Ballast Run")
    tmp_dir = Path(tempfile.mkdtemp(prefix="task13a_mm_"))
    try:
        panel = build_base_and_fwd(tmp_dir)
        fm = compute_pit_fundamentals_and_sw2(panel)
        panel.pop("elig_base", None)
        gc.collect()
        log("PIT fundamentals + causal SW2 supply aggregates built.")
        cn = load_cninfo_notices_pit(panel)
        log("PIT cninfo buyback/insider/dividend notices loaded.")

        stats_out, factors_out = evaluate_all(panel, fm, cn)

        with open(STATS_JSON, "w", encoding="utf-8") as f:
            json.dump(stats_out, f, ensure_ascii=False, indent=2)
        with open(FACTORS_JSON, "w", encoding="utf-8") as f:
            json.dump(factors_out, f, ensure_ascii=False, indent=2)

        assert len(factors_out) == 40, f"Expected 40 factors, got {len(factors_out)}"
        assert rss_mb() < 2048.0, f"Peak RSS exceeded 2.0 GB: {rss_mb()} MB"
        log(f"Saved {STATS_JSON.name} & {FACTORS_JSON.name} (len={len(factors_out)}). Peak RSS={rss_mb():.1f}MB")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()


if __name__ == "__main__":
    main()
