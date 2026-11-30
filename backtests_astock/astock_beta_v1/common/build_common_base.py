#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_common_base.py
Builds the shared zero-financials A-share Beta V1 common base artifacts:
  1. common/_cache/           : Compact mmap daily cache (2018-01-02 .. 2026-11-27,
                                strictly adj = close / qfq_factor, pre-signal 20d avg turnover,
                                PIT ST flags, real names, no BSE). Peak RSS < 1.0 GB.
  2. common/dragon_calendar_2020_2026.parquet & .csv :
                                Monthly top-5 liquid non-ST non-BSE winners (first-day open
                                to last-day close, adjusted via close/qfq_factor), with PIT
                                Shenwan L1/L2 industries and next_month_in_top5pct tag.

Hard Constraints:
- Zero financial / valuation fields.
- Zero yfinance / akshare imports.
- Zero future data leakage.
- Peak single-process RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
TODAY_FEAT = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
W3_NAMES = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"

COMMON_DIR = Path(__file__).resolve().parent
CACHE_DIR = COMMON_DIR / "_cache"

# Strictly non-financial columns only
ALLOWED_VAL_COLS = ["date", "code", "ticker", "isST"]
ALLOWED_TODAY_COLS = ["c6", "name", "is_st"]

# Legacy SW2014 4-digit fallback for 2020-2021 pre-SW2021 intervals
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


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _is_bse_ticker(tk: str) -> bool:
    return tk.endswith(".BJ") or tk.startswith(("4", "8", "92"))


def _clean_name(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).strip()


def _open_mm(path: Path, shape: tuple[int, ...], dtype) -> np.ndarray:
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)


def _close_mm(mm: np.ndarray | None) -> None:
    if mm is not None and isinstance(mm, np.memmap) and getattr(mm, "mode", "r") != "r":
        try:
            mm.flush()
        except Exception:
            pass


def _load_names_and_csrc_pit() -> tuple[dict[str, str], dict[str, list[tuple[str, str, str]]]]:
    names_fallback: dict[str, str] = {}
    if W3_NAMES.exists():
        raw_nm = json.loads(W3_NAMES.read_text(encoding="utf-8"))
        for kk, vv in raw_nm.items():
            c6 = str(kk).zfill(6)
            nm = _clean_name(vv)
            if nm:
                names_fallback[c6] = nm

    if TODAY_FEAT.exists():
        tf = pd.read_parquet(TODAY_FEAT, columns=ALLOWED_TODAY_COLS)
        for c6, nm in zip(tf["c6"].astype(str).str.zfill(6), tf["name"]):
            if pd.notna(nm):
                cn = _clean_name(nm)
                if cn:
                    names_fallback[c6] = cn

    pit_intervals: dict[str, list[tuple[str, str, str]]] = {}
    if CSRC_PIT.exists():
        csrc = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name", "start_date", "end_date"])
        for c6, nm, sd, ed in zip(
            csrc["sec_code"].astype(str).str.zfill(6),
            csrc["code_name"],
            csrc["start_date"].astype(str).str[:10],
            csrc["end_date"].fillna("2099-12-31").astype(str).str[:10],
        ):
            cn = _clean_name(nm)
            if not cn:
                continue
            names_fallback.setdefault(c6, cn)
            pit_intervals.setdefault(c6, []).append((sd, ed, cn))
    return names_fallback, pit_intervals


def _lookup_pit_name(c6: str, on_date: str, pit_intervals: dict[str, list[tuple[str, str, str]]], fallback: dict[str, str]) -> str:
    for sd, ed, cn in pit_intervals.get(c6, []):
        if sd <= on_date <= ed:
            return cn
    return fallback.get(c6, "")


def _load_sw_pit() -> dict[str, list[tuple[str, str, str, str]]]:
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw["code"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_map: dict[str, list[tuple[str, str, str, str]]] = {}
    for c6, sd, ed, ic, s1, s2 in zip(
        sw["code"], sw["sd"], sw["ed"],
        sw["industry_code"].astype(str).str.strip(),
        sw["sw1"], sw["sw2"],
    ):
        v1 = str(s1).strip() if pd.notna(s1) and str(s1).strip() else ""
        v2 = str(s2).strip() if pd.notna(s2) and str(s2).strip() else ""
        if not v1:
            p4 = SW2014_P4.get(ic[:4])
            if p4:
                v1, v2 = p4[0], (v2 or p4[1])
        if not v1:
            v1 = "未知"
        if not v2:
            v2 = v1 if v1 != "未知" else "未知"
        sw_map.setdefault(c6, []).append((sd, ed, v1, v2))
    return sw_map


def _lookup_sw(c6: str, on_date: str, sw_map: dict[str, list[tuple[str, str, str, str]]]) -> tuple[str, str]:
    rows = sw_map.get(c6, [])
    for sd, ed, v1, v2 in rows:
        if sd <= on_date <= ed:
            return v1, v2
    if rows:
        return rows[-1][2], rows[-1][3]
    return "未知", "未知"


def build_cache(warmup_start: str = "2017-10-01", eval_start: str = "2018-01-02") -> dict:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = CACHE_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ad_dates_set: set[str] = set()
    tk_set: set[str] = set()
    max_adj_diff = 0.0

    price_files = ["a_daily.parquet", "a_delisted_daily.parquet"]
    for fn in price_files:
        fp = PRICE_DIR / fn
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "close", "adj_close", "volume", "qfq_factor"]):
            bdf = batch.to_pandas()
            del batch
            d_s = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = d_s >= warmup_start
            if not m.any():
                del bdf, d_s
                continue
            bdf = bdf[m]
            d_s = d_s[m]
            tks = bdf["ticker"].astype(str)
            non_bj = ~tks.map(_is_bse_ticker).to_numpy()
            if fn == "a_daily.parquet":
                ad_dates_set.update(np.unique(d_s).tolist())
            if non_bj.any():
                tk_set.update(tks[non_bj].unique().tolist())
            chk = (
                non_bj
                & (bdf["volume"].to_numpy() > 0)
                & (bdf["close"].to_numpy() > 0)
                & (bdf["qfq_factor"].to_numpy() > 0)
                & np.isfinite(bdf["adj_close"].to_numpy())
            )
            if chk.any():
                diff = float(np.max(np.abs(bdf.loc[chk, "adj_close"] - bdf.loc[chk, "close"] / bdf.loc[chk, "qfq_factor"])))
                max_adj_diff = max(max_adj_diff, diff)
            del bdf, d_s, tks
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    assert max_adj_diff < 1e-4, f"adj_close != close / qfq_factor diff={max_adj_diff}"

    dates_all = np.array(sorted(ad_dates_set), dtype="<U10")
    i_eval = int(np.searchsorted(dates_all, eval_start, side="left"))
    dates_ev = dates_all[i_eval:]
    T_all, T_ev = len(dates_all), len(dates_ev)
    tickers = np.array(sorted(tk_set), dtype="<U12")
    codes = np.array([t[:6] for t in tickers], dtype="<U6")
    N = len(tickers)
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j: dict[str, list[int]] = {}
    for j, c6 in enumerate(codes):
        c2j.setdefault(str(c6), []).append(j)
    d2i_all = {str(d): i for i, d in enumerate(dates_all)}

    # Allocate temp arrays for full warmup+eval window
    raw_specs = [
        ("ht", bool, False),
        ("ao", np.float32, np.nan),
        ("ac", np.float32, np.nan),
        ("amt", np.float32, np.nan),
        ("isst", bool, False),
    ]
    tmp_mms = {}
    for rn, rdt, rfill in raw_specs:
        mm = _open_mm(tmp_dir / f"{rn}.npy", (T_all, N), rdt)
        mm[:] = rfill
        tmp_mms[rn] = mm

    for fn in price_files:
        fp = PRICE_DIR / fn
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=250_000, columns=["date", "ticker", "open", "close", "volume", "amount", "qfq_factor"]):
            bdf = batch.to_pandas()
            del batch
            d_s = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = (
                (d_s >= warmup_start)
                & (bdf["volume"].to_numpy() > 0)
                & (bdf["open"].to_numpy() > 0)
                & (bdf["close"].to_numpy() > 0)
                & (bdf["qfq_factor"].to_numpy() > 0)
            )
            if not m.any():
                del bdf, d_s
                continue
            bdf = bdf[m]
            d_s = d_s[m]
            ti = np.searchsorted(dates_all, d_s, side="left")
            ok_t = (ti < T_all) & (dates_all[np.minimum(ti, T_all - 1)] == d_s)
            si = bdf["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            ok = ok_t & (si >= 0)
            if ok.any():
                sv, tv = si[ok], ti[ok]
                qf = bdf["qfq_factor"].to_numpy(np.float64)[ok]
                op = bdf["open"].to_numpy(np.float64)[ok]
                cl = bdf["close"].to_numpy(np.float64)[ok]
                tmp_mms["ht"][tv, sv] = True
                tmp_mms["ao"][tv, sv] = (op / qf).astype(np.float32)
                tmp_mms["ac"][tv, sv] = (cl / qf).astype(np.float32)
                tmp_mms["amt"][tv, sv] = bdf["amount"].to_numpy(np.float32)[ok]
            del bdf, d_s
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    # Load PIT isST strictly using non-financial columns
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=300_000, columns=ALLOWED_VAL_COLS):
        bdf = batch.to_pandas()
        del batch
        d_s = bdf["date"].astype(str).str.slice(0, 10)
        m = (d_s >= warmup_start) & (bdf["isST"].fillna(0).to_numpy(np.int8) == 1)
        if not m.any():
            del bdf, d_s
            continue
        bdf = bdf[m]
        d_arr = d_s[m].to_numpy("<U10")
        ti = np.searchsorted(dates_all, d_arr, side="left")
        ok_t = (ti < T_all) & (dates_all[np.minimum(ti, T_all - 1)] == d_arr)
        si = bdf["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
        miss = si < 0
        if miss.any():
            c_ser = bdf.loc[miss, "code"].astype(str).str.zfill(6)
            si[miss] = np.array([c2j[c][0] if c in c2j else -1 for c in c_ser], dtype=np.int32)
        ok = ok_t & (si >= 0)
        if ok.any():
            tmp_mms["isst"][ti[ok], si[ok]] = True
        del bdf, d_s
    del pf_val
    pa.default_memory_pool().release_unused()

    # Patch latest date 2026-11-27 isST from today_20261127_features
    if dates_all[-1] == "2026-11-27" and TODAY_FEAT.exists():
        t27 = d2i_all["2026-11-27"]
        tf = pd.read_parquet(TODAY_FEAT, columns=ALLOWED_TODAY_COLS)
        for c6, stv in zip(tf["c6"].astype(str).str.zfill(6), tf["is_st"]):
            if int(stv or 0) == 1 and c6 in c2j:
                for j in c2j[c6]:
                    tmp_mms["isst"][t27, j] = True
        del tf

    for mm in tmp_mms.values():
        _close_mm(mm)
    del tmp_mms
    gc.collect()

    # Output final eval arrays (2018-01-02 .. 2026-11-27) in column chunks
    out_specs = [
        ("adj_open", np.float32),
        ("adj_close", np.float32),
        ("adj_c_ff", np.float32),
        ("amt20_pre", np.float32),
        ("valid_trade", bool),
        ("is_st", bool),
    ]
    out_mms = {k: _open_mm(CACHE_DIR / f"{k}.npy", (T_ev, N), dt) for k, dt in out_specs}

    chunk = 400
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = np.array(np.load(tmp_dir / "ht.npy", mmap_mode="r")[:, c0:c1], copy=True)
        ao_c = np.array(np.load(tmp_dir / "ao.npy", mmap_mode="r")[:, c0:c1], copy=True)
        ac_c = np.array(np.load(tmp_dir / "ac.npy", mmap_mode="r")[:, c0:c1], copy=True)
        amt_c = np.array(np.load(tmp_dir / "amt.npy", mmap_mode="r")[:, c0:c1], copy=True)
        st_c = np.array(np.load(tmp_dir / "isst.npy", mmap_mode="r")[:, c0:c1], copy=True)

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        # Pre-signal 20 trading-day mean turnover strictly before day t (shift(1), min_periods=10)
        amt20_pre = pd.DataFrame(amt_tr).rolling(20, min_periods=10).mean().shift(1).to_numpy(dtype=np.float32)

        out_mms["valid_trade"][:, c0:c1] = ht_c[i_eval:]
        out_mms["adj_open"][:, c0:c1] = ao_c[i_eval:]
        out_mms["adj_close"][:, c0:c1] = ac_c[i_eval:]
        out_mms["adj_c_ff"][:, c0:c1] = ac_ff[i_eval:]
        out_mms["amt20_pre"][:, c0:c1] = amt20_pre[i_eval:]
        out_mms["is_st"][:, c0:c1] = st_c[i_eval:]

        del ht_c, ao_c, ac_c, amt_c, st_c, ac_ff, amt_tr, amt20_pre
        gc.collect()

    for mm in out_mms.values():
        _close_mm(mm)
    del out_mms

    # Remove tmp dir
    for p in tmp_dir.iterdir():
        p.unlink()
    tmp_dir.rmdir()

    np.save(CACHE_DIR / "dates.npy", dates_ev)
    np.save(CACHE_DIR / "tickers.npy", tickers)

    names_fb, pit_names = _load_names_and_csrc_pit()
    (CACHE_DIR / "names_fallback.json").write_text(json.dumps(names_fb, ensure_ascii=False), encoding="utf-8")

    meta = {
        "date_range": [str(dates_ev[0]), str(dates_ev[-1])],
        "n_dates": int(T_ev),
        "n_tickers": int(N),
        "max_adj_diff_vs_div": max_adj_diff,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
        "sources": ["a_daily.parquet", "a_delisted_daily.parquet", "a_valuation_isst_pit_2015_2026.parquet (isST only)"],
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Cache] built T={T_ev}, N={N}, max_adj_diff={max_adj_diff}, RSS={meta['peak_rss_mb']} MB in {meta['elapsed_sec']}s", flush=True)
    return {"meta": meta, "names_fb": names_fb, "pit_names": pit_names}


def build_dragon_calendar(names_fb: dict[str, str], pit_names: dict[str, list[tuple[str, str, str]]]) -> pd.DataFrame:
    dates = np.load(CACHE_DIR / "dates.npy")
    tickers = np.load(CACHE_DIR / "tickers.npy")
    codes = [str(t)[:6] for t in tickers]

    ao_mm = np.load(CACHE_DIR / "adj_open.npy", mmap_mode="r")
    ac_mm = np.load(CACHE_DIR / "adj_close.npy", mmap_mode="r")
    ac_ff_mm = np.load(CACHE_DIR / "adj_c_ff.npy", mmap_mode="r")
    amt20_mm = np.load(CACHE_DIR / "amt20_pre.npy", mmap_mode="r")
    vt_mm = np.load(CACHE_DIR / "valid_trade.npy", mmap_mode="r")
    st_mm = np.load(CACHE_DIR / "is_st.npy", mmap_mode="r")

    sw_map = _load_sw_pit()

    # Group dates by YYYY-MM for 2020-01 .. latest
    months_all = sorted({str(d)[:7] for d in dates if str(d)[:4] >= "2020"})
    month_pools: dict[str, pd.DataFrame] = {}
    month_top5pct_sets: dict[str, set[int]] = {}

    for ym in months_all:
        idx = np.flatnonzero(np.array([str(d)[:7] == ym for d in dates]))
        t_first, t_last = int(idx[0]), int(idx[-1])
        d_first = str(dates[t_first])

        # Tradable pool on first trading day of month (pre-signal amt20 >= 2e8, non-ST, valid open)
        vt1 = np.array(vt_mm[t_first], dtype=bool)
        st1 = np.array(st_mm[t_first], dtype=bool)
        a20 = np.array(amt20_mm[t_first], dtype=np.float64)
        op1 = np.array(ao_mm[t_first], dtype=np.float64)

        # Require traded on last day of month (or valid close in month if halted at month end? Check both!)
        vt2 = np.array(vt_mm[t_last], dtype=bool)
        cl2 = np.array(ac_mm[t_last], dtype=np.float64)

        pool_mask = vt1 & (~st1) & np.isfinite(a20) & (a20 >= 2e8) & np.isfinite(op1) & (op1 > 0) & vt2 & np.isfinite(cl2) & (cl2 > 0)
        pool_js = np.flatnonzero(pool_mask)
        rets = (cl2[pool_js] / op1[pool_js] - 1.0) * 100.0

        order = np.argsort(-rets)
        sorted_js = pool_js[order]
        sorted_rets = rets[order]

        # Top 5% threshold in this month's tradable pool
        n_pool = len(sorted_js)
        top5pct_n = max(1, int(np.ceil(0.05 * n_pool)))
        cutoff_ret = float(sorted_rets[top5pct_n - 1])
        month_top5pct_sets[ym] = set(int(j) for j, r in zip(sorted_js, sorted_rets) if r >= cutoff_ret)

        top5_rows = []
        for rk in range(min(5, n_pool)):
            j = int(sorted_js[rk])
            tk = str(tickers[j])
            c6 = codes[j]
            nm = _lookup_pit_name(c6, d_first, pit_names, names_fb)
            sw1, sw2 = _lookup_sw(c6, d_first, sw_map)
            top5_rows.append({
                "month": ym,
                "rank": rk + 1,
                "ticker": tk,
                "name": nm,
                "ret_pct": round(float(sorted_rets[rk]), 4),
                "sw1": sw1,
                "sw2": sw2,
                "_j": j,
            })
        month_pools[ym] = pd.DataFrame(top5_rows)

    # Annotate next_month_in_top5pct
    out_frames = []
    for k, ym in enumerate(months_all):
        df_m = month_pools[ym]
        if k + 1 < len(months_all):
            next_set = month_top5pct_sets[months_all[k + 1]]
            df_m["next_month_in_top5pct"] = pd.Series([bool(j in next_set) for j in df_m["_j"]], dtype="boolean")
        else:
            df_m["next_month_in_top5pct"] = pd.Series([pd.NA] * len(df_m), dtype="boolean")
        out_frames.append(df_m.drop(columns=["_j"]))

    cal_df = pd.concat(out_frames, ignore_index=True)
    out_pq = COMMON_DIR / "dragon_calendar_2020_2026.parquet"
    out_csv = COMMON_DIR / "dragon_calendar_2020_2026.csv"
    cal_df.to_parquet(out_pq, index=False, compression="snappy")
    cal_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[Calendar] saved {len(cal_df)} rows ({len(months_all)} months: {months_all[0]}..{months_all[-1]}) to {out_pq.name} & .csv", flush=True)
    return cal_df


def main() -> None:
    res = build_cache()
    cal_df = build_dragon_calendar(res["names_fb"], res["pit_names"])
    for ym in ["2024-02", "2025-04", "2026-08"]:
        print(f"\n=== Sample {ym} ===")
        print(cal_df[cal_df["month"] == ym].to_string(index=False))
    print(f"\n[Done] Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
