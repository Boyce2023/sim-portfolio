#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Zero-Financial Pure Tape & Non-Financial Causal Cache Builder for V5.1-S1-NOFIN.
Strictly uses ONLY allowed non-financial datasets and columns. Peak RSS < 1.2 GB.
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
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
S1_DIR = REFINERY / "s1_policy_bottom"
PB_PARQ = S1_DIR / "w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
FH_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
TODAY_FEAT = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
W3_NAMES = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
US_PARQ = DATA_DIR / "us_price_db/all_daily.parquet"

TOP_CLEAN_BROKERS = {
    "国信证券", "国金证券", "民生证券", "中信证券", "中金公司", "华泰证券",
    "海通证券", "国泰君安", "兴业证券", "广发证券", "招商证券", "长江证券",
    "天风证券", "申万宏源", "中信建投", "东吴证券",
}
KPL_EXCLUDE_RE = re.compile(
    r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他"
)
RX_EUPH = re.compile(
    r"翻倍|起飞|主升|满仓|涨停|发财|暴涨|连板|龙头|十倍|牛市|梭哈|爆发|大肉|吃肉|冲锋|新高|必涨|稳了|加仓|抢筹|妖股|板了|牛股|大涨"
)

US_BASKETS: dict[str, list[str]] = {
    "US_AI_SEMI": ["NVDA", "AVGO", "TSM", "ASML", "AMD", "MU", "AMAT", "KLAC", "LRCX", "MRVL", "ANET", "COHR", "LITE", "FN", "SMCI"],
    "US_CLOUD_SW": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "ORCL", "CRM", "PLTR", "CRWD", "PANW"],
    "US_DC_POWER": ["VRT", "ETN", "PWR", "GE", "CEG", "VST"],
    "US_ENERGY": ["XOM", "CVX", "COP", "SLB", "OXY", "EOG"],
    "US_MAT": ["FCX", "NEM", "AA", "ALB", "SQM"],
    "US_PHARMA": ["LLY", "NVO", "AMGN", "GILD", "REGN", "TMO", "DHR", "ISRG", "ABBV"],
    "US_FIN": ["JPM", "GS", "MS", "BLK", "SCHW", "BAC"],
    "US_IND_DEF": ["LMT", "RTX", "NOC", "BA", "CAT", "DE"],
    "US_ADR": ["BABA", "PDD", "JD", "BIDU", "NIO", "LI", "XPEV", "BILI", "TME"],
    "US_EV": ["TSLA", "ALB", "SQM"],
}
US_BASKETS["US_BROAD"] = sorted({t for k, lst in US_BASKETS.items() if k != "US_ADR" for t in lst})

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


def _open_mm(path: Path, shape: tuple[int, ...], dtype) -> np.ndarray:
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)


def _close_mm(mm: np.ndarray | None) -> None:
    if mm is not None and isinstance(mm, np.memmap) and getattr(mm, "mode", "r") != "r":
        try:
            mm.flush()
        except Exception:
            pass


def _create_empty_npy(path: Path, shape: tuple[int, ...], dtype) -> None:
    mm = _open_mm(path, shape, dtype)
    _close_mm(mm)
    del mm


def _roll_sum_to_file(out_path: Path, src: np.ndarray, win: int, chunk: int = 800) -> None:
    T, N = src.shape
    lo = np.maximum(0, np.arange(T) - win + 1)
    out_mm = _open_mm(out_path, (T, N), np.float32)
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        sub = src[:, c0:c1].astype(np.float64)
        cs = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub, axis=0)])
        out_mm[:, c0:c1] = (cs[1:] - cs[lo]).astype(np.float32)
    _close_mm(out_mm)
    del out_mm


def _causal_cs_pct(val_2d: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    T, N = val_2d.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for ti in range(T):
        m = active_mask[ti] & np.isfinite(val_2d[ti])
        cnt = int(np.sum(m))
        if cnt >= 10:
            out[ti, m] = ((rankdata(val_2d[ti, m], method="average") - 0.5) / float(cnt)).astype(np.float32)
    return out


def build_nofin_cache(out_dir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_cut = cutoff_date or "2026-11-27"

    ad_dates_set: set[str] = set()
    tk_set: set[str] = set()
    pre_dl_cnt: dict[str, int] = {}
    max_adj_diff = 0.0

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=180_000, columns=["date", "ticker", "close", "adj_close", "volume", "qfq_factor"]):
            bdf = batch.to_pandas()
            del batch
            d_s = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m_cut = d_s <= eff_cut
            if not m_cut.any():
                del bdf, d_s
                continue
            bdf = bdf[m_cut]
            d_s = d_s[m_cut]
            m_14 = d_s >= "2014-01-02"
            if fn == "a_daily.parquet" and m_14.any():
                ad_dates_set.update(np.unique(d_s[m_14]).tolist())
            if m_14.any():
                tk_set.update(bdf.loc[m_14, "ticker"].astype(str).unique().tolist())
            m_pre = (d_s < "2014-01-02") & (bdf["volume"].to_numpy() > 0)
            if m_pre.any():
                vc = bdf.loc[m_pre, "ticker"].astype(str).value_counts()
                for tk_k, cnt_v in vc.items():
                    pre_dl_cnt[tk_k] = pre_dl_cnt.get(tk_k, 0) + int(cnt_v)
            chk = m_14 & (bdf["volume"].to_numpy() > 0) & (bdf["qfq_factor"].to_numpy() > 0) & (bdf["close"].to_numpy() > 0) & np.isfinite(bdf["adj_close"].to_numpy())
            if chk.any():
                diff = float(np.max(np.abs(bdf.loc[chk, "adj_close"] - bdf.loc[chk, "close"] / bdf.loc[chk, "qfq_factor"])))
                max_adj_diff = max(max_adj_diff, diff)
            del bdf, d_s
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    assert max_adj_diff < 1e-4, f"adj_close != close/qfq_factor diff={max_adj_diff}"
    dates_all = np.array(sorted(ad_dates_set), dtype="<U10")
    i16 = int(np.searchsorted(dates_all, "2016-01-04", side="left"))
    dates_ev = dates_all[i16:]
    T_all, T_ev = len(dates_all), len(dates_ev)
    tickers = np.array(sorted(tk_set), dtype="<U12")
    codes = np.array([t[:6] for t in tickers], dtype="<U6")
    N = len(tickers)
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    d2i_all = {str(d): i for i, d in enumerate(dates_all)}
    d2i_ev = {str(d): i for i, d in enumerate(dates_ev)}

    bt = np.zeros(N, dtype=np.int8)
    for j, t in enumerate(tickers):
        if t.endswith(".BJ") or t.startswith(("4", "8", "92")):
            bt[j] = 2
        elif t.startswith(("300", "301", "688", "689")):
            bt[j] = 1

    tmp_dir = out_dir / "_tmp_raw"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_specs = [
        ("ht", bool, False), ("op_r", np.float32, np.nan), ("cl_r", np.float32, np.nan),
        ("qf_r", np.float32, np.nan), ("amt_r", np.float32, np.nan),
        ("fmv", np.float32, np.nan), ("isst", bool, False),
    ]
    raw_mms = {}
    for rn, rdt, rfill in raw_specs:
        mm = _open_mm(tmp_dir / f"{rn}.npy", (T_all, N), rdt)
        mm[:] = rfill
        raw_mms[rn] = mm

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        cols = ["date", "ticker", "open", "close", "volume", "amount", "qfq_factor"]
        for batch in pf.iter_batches(batch_size=150_000, columns=cols):
            bdf = batch.to_pandas()
            del batch
            d_s = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = (d_s >= "2014-01-02") & (d_s <= eff_cut) & (bdf["volume"].to_numpy() > 0) & (bdf["close"].to_numpy() > 0) & (bdf["qfq_factor"].to_numpy() > 0)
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
                raw_mms["ht"][tv, sv] = True
                raw_mms["op_r"][tv, sv] = bdf["open"].to_numpy(np.float32)[ok]
                raw_mms["cl_r"][tv, sv] = bdf["close"].to_numpy(np.float32)[ok]
                raw_mms["qf_r"][tv, sv] = bdf["qfq_factor"].to_numpy(np.float32)[ok]
                raw_mms["amt_r"][tv, sv] = bdf["amount"].to_numpy(np.float32)[ok]
            del bdf, d_s
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    ALLOWED_VAL_COLS = ["date", "code", "ticker", "float_mv_yi", "total_mv_yi", "isST"]
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=180_000, columns=ALLOWED_VAL_COLS):
        bdf = batch.to_pandas()
        del batch
        d_s = bdf["date"].astype(str).str.slice(0, 10)
        m = (d_s >= "2015-01-01") & (d_s <= eff_cut)
        if not m.any():
            del bdf, d_s
            continue
        bdf = bdf[m]
        d_s = d_s[m].to_numpy("<U10")
        ti = np.searchsorted(dates_all, d_s, side="left")
        ok_t = (ti < T_all) & (dates_all[np.minimum(ti, T_all - 1)] == d_s)
        si = bdf["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
        miss_s = si < 0
        if miss_s.any():
            si[miss_s] = bdf.loc[miss_s, "code"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
        ok = ok_t & (si >= 0)
        if ok.any():
            sv, tv = si[ok], ti[ok]
            raw_mms["fmv"][tv, sv] = bdf["float_mv_yi"].to_numpy(np.float32)[ok]
            raw_mms["isst"][tv, sv] = bdf["isST"].fillna(0).to_numpy(np.int8)[ok] == 1
        del bdf, d_s
    del pf_val
    pa.default_memory_pool().release_unused()

    names_map: dict[str, str] = {}
    if W3_NAMES.exists():
        raw_nm = json.loads(W3_NAMES.read_text(encoding="utf-8"))
        for kk, vv in raw_nm.items():
            names_map[str(kk).zfill(6)] = str(vv)
    if eff_cut >= "2026-11-27" and "2026-11-27" in d2i_all:
        t27 = d2i_all["2026-11-27"]
        df27_nf = pd.read_parquet(TODAY_FEAT, columns=["c6", "name", "is_st", "float_mv_yi", "total_mv_yi"])
        df27_nf["c6s"] = df27_nf["c6"].astype(str).str.zfill(6)
        for c6s, nmv, stv, fmvv in zip(df27_nf["c6s"], df27_nf["name"], df27_nf["is_st"], df27_nf["float_mv_yi"]):
            if pd.notna(nmv) and str(nmv).strip():
                names_map[c6s] = str(nmv).strip()
            j = c2j.get(c6s)
            if j is not None:
                raw_mms["fmv"][t27, j] = float(fmvv) if np.isfinite(fmvv) else raw_mms["fmv"][t27 - 1, j]
                raw_mms["isst"][t27, j] = bool(int(stv or 0) == 1)
        del df27_nf

    for mm in raw_mms.values():
        _close_mm(mm)
    del raw_mms
    gc.collect()

    ev_names_f32 = [
        "raw_close", "adj_open", "adj_c_ff", "ret_1d", "ret_20d", "ret_40d",
        "ma30", "ma60", "dd60", "dd120", "mr40",
        "amt20_yi", "amt_spk", "amount_yi",
        "float_mv_yi", "beta_c300_120", "beta_dn_star50_120",
    ]
    for k in ev_names_f32:
        _create_empty_npy(out_dir / f"{k}.npy", (T_ev, N), np.float32)
    for k, dt_ in [("buyable_open", bool), ("sellable_open", bool), ("is_st", bool), ("days_listed", np.int32)]:
        _create_empty_npy(out_dir / f"{k}.npy", (T_ev, N), dt_)
    last_idx = np.full(N, -1, dtype=np.int32)

    is_20_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_all = int(np.searchsorted(dates_all, "2020-08-24"))

    pb_df = pd.read_parquet(PB_PARQ, columns=["date", "csi300_cc_ret", "star50_cc_ret"])
    pb_df = pb_df[pb_df["date"] <= eff_cut]
    pb_mrg = pd.DataFrame({"date": dates_all}).merge(pb_df, on="date", how="left")
    r_c300_all = pb_mrg["csi300_cc_ret"].fillna(0.0).to_numpy(np.float32)
    r_star_all = pb_mrg["star50_cc_ret"].to_numpy(np.float32)
    del pb_df, pb_mrg

    chunk = 250
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        W = c1 - c0
        def _rd(rn):
            m = np.load(tmp_dir / f"{rn}.npy", mmap_mode="r")
            arr = np.array(m[:, c0:c1], copy=True)
            _close_mm(m); del m
            return arr
        ht_c = _rd("ht"); op_c = _rd("op_r"); cl_c = _rd("cl_r")
        qf_c = _rd("qf_r"); amt_c = _rd("amt_r"); fmv_c = _rd("fmv"); st_c = _rd("isst")
        ao_c = op_c / qf_c; ac_c = cl_c / qf_c
        bt_c = bt[c0:c1]

        for j_loc in range(W):
            nz = np.flatnonzero(ht_c[i16:, j_loc])
            if len(nz) > 0:
                last_idx[c0 + j_loc] = int(nz[-1])

        pre_arr = np.array([pre_dl_cnt.get(str(tickers[c0 + jl]), 0) for jl in range(W)], dtype=np.int32)
        dl_c = pre_arr[None, :] + np.cumsum(ht_c.astype(np.int32), axis=0)
        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        prev_ac = np.vstack([np.full((1, W), np.nan, dtype=np.float32), ac_ff[:-1]])
        r1_c = np.where(ht_c & (prev_ac > 0), ac_c / np.maximum(prev_ac, 1e-6) - 1.0, np.nan).astype(np.float32)

        df_ac = pd.DataFrame(ac_ff)
        ma30 = df_ac.rolling(30, min_periods=30).mean().to_numpy(dtype=np.float32)
        ma60 = df_ac.rolling(60, min_periods=60).mean().to_numpy(dtype=np.float32)
        hi60 = df_ac.rolling(60, min_periods=20).max().to_numpy(dtype=np.float32)
        hi120 = df_ac.rolling(120, min_periods=40).max().to_numpy(dtype=np.float32)

        def _lag_k(k: int) -> np.ndarray:
            return np.vstack([np.full((k, W), np.nan, dtype=np.float32), ac_ff[:-k]])

        r20_c = np.where(_lag_k(20) > 0, ac_ff / np.maximum(_lag_k(20), 1e-6) - 1.0, np.nan).astype(np.float32)
        r40_c = np.where(_lag_k(40) > 0, ac_ff / np.maximum(_lag_k(40), 1e-6) - 1.0, np.nan).astype(np.float32)
        mr40_p = pd.DataFrame(r40_c).shift(15).rolling(235, min_periods=40).max().to_numpy(dtype=np.float32)

        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        df_amt = pd.DataFrame(amt_tr)
        amt20 = df_amt.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt_med_p = df_amt.rolling(20, min_periods=10).median().shift(1).to_numpy(dtype=np.float32)
        amt_spk = np.where(ht_c & np.isfinite(amt_med_p), amt_c / np.maximum(amt_med_p, 1.0), np.nan).astype(np.float32)

        ok_r = ht_c & np.isfinite(r1_c)
        r1_0 = np.where(ok_r, r1_c, 0.0).astype(np.float32)
        ri_c3 = r_c300_all[:, None]; mc3 = ok_r & np.isfinite(ri_c3)
        cnt3 = pd.DataFrame(mc3.astype(np.float32)).rolling(120, min_periods=30).sum().to_numpy(np.float32)
        rm3 = np.where(mc3, ri_c3, 0.0).astype(np.float32)
        sx3 = pd.DataFrame(rm3).rolling(120, min_periods=30).sum().to_numpy(np.float32)
        sy3 = pd.DataFrame(np.where(mc3, r1_0, 0.0)).rolling(120, min_periods=30).sum().to_numpy(np.float32)
        sxx3 = pd.DataFrame(rm3 * rm3).rolling(120, min_periods=30).sum().to_numpy(np.float32)
        sxy3 = pd.DataFrame(rm3 * r1_0).rolling(120, min_periods=30).sum().to_numpy(np.float32)
        mx3, my3 = sx3 / np.maximum(cnt3, 1.0), sy3 / np.maximum(cnt3, 1.0)
        vx3 = sxx3 / np.maximum(cnt3, 1.0) - mx3 * mx3; cxy3 = sxy3 / np.maximum(cnt3, 1.0) - mx3 * my3
        beta_c3 = np.where((cnt3 >= 30) & (vx3 > 1e-7), cxy3 / np.maximum(vx3, 1e-7), np.nan).astype(np.float32)

        ri_st = r_star_all[:, None]; mcs = ok_r & np.isfinite(ri_st) & (ri_st < 0.0)
        cnts = pd.DataFrame(mcs.astype(np.float32)).rolling(120, min_periods=8).sum().to_numpy(np.float32)
        rms = np.where(mcs, ri_st, 0.0).astype(np.float32)
        sxs = pd.DataFrame(rms).rolling(120, min_periods=8).sum().to_numpy(np.float32)
        sys_ = pd.DataFrame(np.where(mcs, r1_0, 0.0)).rolling(120, min_periods=8).sum().to_numpy(np.float32)
        sxxs = pd.DataFrame(rms * rms).rolling(120, min_periods=8).sum().to_numpy(np.float32)
        sxys = pd.DataFrame(rms * r1_0).rolling(120, min_periods=8).sum().to_numpy(np.float32)
        mxs, mys = sxs / np.maximum(cnts, 1.0), sys_ / np.maximum(cnts, 1.0)
        vxs = sxxs / np.maximum(cnts, 1.0) - mxs * mxs; cxys = sxys / np.maximum(cnts, 1.0) - mxs * mys
        beta_st = np.where((cnts >= 8) & (vxs > 1e-7), cxys / np.maximum(vxs, 1e-7), np.nan).astype(np.float32)

        lim_px = np.full((T_all, W), 0.10, dtype=np.float32)
        lim_px[:, is_20_kcb[c0:c1]] = 0.20
        if i20_all < T_all:
            lim_px[i20_all:, is_cyb[c0:c1]] = 0.20
        lim_px[:, bt_c == 2] = 0.30
        lim_px = np.where((bt_c[None, :] == 0) & st_c, np.float32(0.05), lim_px)
        prev_ref = prev_ac * qf_c
        dt_px = np.round(prev_ref * (1.0 - lim_px), 2)
        zt_px = np.round(prev_ref * (1.0 + lim_px), 2)
        sell_c = ht_c & (op_c > 0) & (~(op_c <= dt_px + 0.01))
        buy_open_t = ht_c & (op_c > 0) & (~(op_c >= zt_px - 0.01))
        b_open_c = np.zeros((T_all, W), dtype=bool)
        b_open_c[:-1] = ht_c[:-1] & buy_open_t[1:]
        fmv_ff = pd.DataFrame(fmv_c).ffill(limit=5).to_numpy(dtype=np.float32)

        chunk_out = {
            "raw_close": cl_c[i16:], "adj_open": ao_c[i16:], "adj_c_ff": ac_ff[i16:],
            "ret_1d": r1_c[i16:], "ret_20d": r20_c[i16:], "ret_40d": r40_c[i16:],
            "ma30": ma30[i16:], "ma60": ma60[i16:],
            "dd60": (ac_ff[i16:] / np.maximum(hi60[i16:], 1e-6) - 1.0).astype(np.float32),
            "dd120": (ac_ff[i16:] / np.maximum(hi120[i16:], 1e-6) - 1.0).astype(np.float32),
            "mr40": mr40_p[i16:], "amt20_yi": (amt20[i16:] / 1e8).astype(np.float32),
            "amt_spk": amt_spk[i16:], "amount_yi": np.where(ht_c[i16:] & (amt_c[i16:] > 0), amt_c[i16:] / 1e8, 0.0).astype(np.float32),
            "float_mv_yi": fmv_ff[i16:], "beta_c300_120": beta_c3[i16:], "beta_dn_star50_120": beta_st[i16:],
            "buyable_open": b_open_c[i16:], "sellable_open": sell_c[i16:],
            "is_st": st_c[i16:], "days_listed": dl_c[i16:],
        }
        for fk, arr_v in chunk_out.items():
            mm = np.lib.format.open_memmap(str(out_dir / f"{fk}.npy"), mode="r+")
            mm[:, c0:c1] = arr_v
            _close_mm(mm); del mm
        del chunk_out, ht_c, op_c, cl_c, qf_c, ao_c, ac_c, amt_c, fmv_c, st_c
        del ac_ff, prev_ac, r1_c, ma30, ma60, hi60, hi120, r20_c, r40_c, mr40_p
        del amt_tr, amt20, amt_med_p, amt_spk
        del ok_r, r1_0, beta_c3, beta_st, lim_px, prev_ref, dt_px, zt_px, sell_c, buy_open_t, b_open_c, fmv_ff, dl_c
        gc.collect()

    np.save(out_dir / "last_trade_idx.npy", last_idx)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    gc.collect()

    # 3. Causal SW2021 SW1 / SW2 / SW3 + SW2 60d return
    sw_raw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw_raw["code"] = sw_raw["code"].astype(str).str.zfill(6)
    sw_raw["start_date"] = sw_raw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    sw_raw["end_date"] = sw_raw["end_date"].fillna("2099-12-31").astype(str).str.slice(0, 10)
    sw_raw = sw_raw[sw_raw["start_date"] <= eff_cut].copy()
    ic_s = sw_raw["industry_code"].astype(str).str.strip().tolist()
    s1_s, s2_s, s3_s = sw_raw["sw1"].tolist(), sw_raw["sw2"].tolist(), sw_raw["sw3"].tolist()
    for ii in range(len(sw_raw)):
        if pd.isna(s1_s[ii]) or not s1_s[ii]:
            mp = SW2014_P4.get(ic_s[ii][:4], (SW_P2.get(ic_s[ii][:2], "未知"), SW_P2.get(ic_s[ii][:2], "未知")))
            s1_s[ii] = mp[0]
            if pd.isna(s2_s[ii]) or not s2_s[ii]:
                s2_s[ii] = mp[1]
        if pd.isna(s3_s[ii]) or not s3_s[ii]:
            s3_s[ii] = s2_s[ii] if pd.notna(s2_s[ii]) and s2_s[ii] else "未知"
    sw1_names = sorted({str(x) for x in s1_s if pd.notna(x) and x} | {"未知"})
    sw2_names = sorted({str(x) for x in s2_s if pd.notna(x) and x} | {"未知"})
    sw3_names = sorted({str(x) for x in s3_s if pd.notna(x) and x} | {"未知"})
    sw1_to_id = {n: i for i, n in enumerate(sw1_names)}
    sw2_to_id = {n: i for i, n in enumerate(sw2_names)}
    sw3_to_id = {n: i for i, n in enumerate(sw3_names)}
    c2js: dict[str, list[int]] = {}
    for idx_m, cd_m in enumerate(codes):
        c2js.setdefault(str(cd_m), []).append(idx_m)

    sw1_ev = np.full((T_ev, N), sw1_to_id["未知"], dtype=np.int16)
    sw2_ev = np.full((T_ev, N), sw2_to_id["未知"], dtype=np.int16)
    sw3_ev = np.full((T_ev, N), sw3_to_id["未知"], dtype=np.int16)
    for c_v, sd_v, ed_v, v1, v2, v3 in zip(sw_raw["code"], sw_raw["start_date"], sw_raw["end_date"], s1_s, s2_s, s3_s):
        js = c2js.get(str(c_v))
        if not js:
            continue
        i0 = int(np.searchsorted(dates_ev, str(sd_v), side="left"))
        i1 = int(np.searchsorted(dates_ev, str(ed_v), side="right"))
        if i1 > i0:
            v1i = sw1_to_id.get(str(v1) if pd.notna(v1) and v1 else "未知", sw1_to_id["未知"])
            v2i = sw2_to_id.get(str(v2) if pd.notna(v2) and v2 else "未知", sw2_to_id["未知"])
            v3i = sw3_to_id.get(str(v3) if pd.notna(v3) and v3 else "未知", sw3_to_id["未知"])
            for j_m in js:
                sw1_ev[i0:i1, j_m] = v1i
                sw2_ev[i0:i1, j_m] = v2i
                sw3_ev[i0:i1, j_m] = v3i
    np.save(out_dir / "sw_l1.npy", sw1_ev)
    np.save(out_dir / "sw_l2.npy", sw2_ev)
    np.save(out_dir / "sw_l3.npy", sw3_ev)
    del sw_raw, sw3_ev

    n_sw2 = len(sw2_names)
    r1_mm = np.load(out_dir / "ret_1d.npy", mmap_mode="r")
    st_mm = np.load(out_dir / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(out_dir / "days_listed.npy", mmap_mode="r")
    sw2_sum = np.zeros((T_ev, n_sw2), dtype=np.float64)
    sw2_cnt = np.zeros((T_ev, n_sw2), dtype=np.int32)
    non_bj = bt != 2
    for ti in range(T_ev):
        r1_t = r1_mm[ti]
        ok_t = non_bj & (~st_mm[ti]) & (dl_mm[ti] >= 60) & np.isfinite(r1_t) & (sw2_ev[ti] >= 0) & (sw2_ev[ti] < n_sw2)
        if np.any(ok_t):
            sw2_sum[ti] = np.bincount(sw2_ev[ti, ok_t], weights=r1_t[ok_t].astype(np.float64), minlength=n_sw2)
            sw2_cnt[ti] = np.bincount(sw2_ev[ti, ok_t], minlength=n_sw2)
    sw2_ret = np.where(sw2_cnt > 0, sw2_sum / np.maximum(sw2_cnt, 1), 0.0).astype(np.float32)
    sw2_idx = np.ones((T_ev, n_sw2), dtype=np.float32) * 100.0
    for ti in range(1, T_ev):
        sw2_idx[ti] = sw2_idx[ti - 1] * (1.0 + sw2_ret[ti])
    sw2_ret60 = np.zeros((T_ev, n_sw2), dtype=np.float32)
    if T_ev > 60:
        sw2_ret60[60:] = (sw2_idx[60:] / np.maximum(sw2_idx[:-60], 1e-6) - 1.0).astype(np.float32)
    np.save(out_dir / "sw2_ret60.npy", sw2_ret60)
    _close_mm(r1_mm); _close_mm(st_mm); _close_mm(dl_mm)
    del r1_mm, st_mm, dl_mm, sw2_sum, sw2_cnt, sw2_ret, sw2_idx, sw2_ret60, sw1_ev, sw2_ev
    gc.collect()

    # 5. W0-3 3-Layer SW2 Heat (_t1 strictly <= eff_cut)
    h_cols = [
        "trade_date", "theme_layer", "theme_name", "flash_avail_flag", "broker_report_avail_flag_t1",
        "inst_lead_minus_retail_lag_3layer_t1", "inst_ind_lead_z_3layer_t1", "inst_lead_pct_rank", "retail_lag_pct_rank",
        "early_inst_golden_flag_t1", "mainline_20d_z120_t1", "broker_first_cov_share_t1", "broker_report_share_z_60d_t1",
    ]
    hdf = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", columns=h_cols)
    hdf = hdf[(hdf["theme_layer"] == "SW2") & (hdf["trade_date"] <= eff_cut) & hdf["trade_date"].isin(d2i_ev)].copy()
    sw2_inst_lead3_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_z3_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_inst_pct_raw = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_ret_pct_raw = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_gold_1d_t1 = np.zeros((T_ev, n_sw2), dtype=np.float32)
    sw2_main_z120_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_br_fc_sh_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_br_z60_t1 = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_flash_avail_raw = np.zeros(T_ev, dtype=np.int8)
    sw2_br_avail_t1 = np.zeros(T_ev, dtype=np.int8)

    ti_arr = hdf["trade_date"].map(d2i_ev).to_numpy(np.int32)
    gi_arr = hdf["theme_name"].map(sw2_to_id).fillna(-1).to_numpy(np.int32)
    ok_h = (gi_arr >= 0) & (gi_arr < n_sw2)
    ti_arr, gi_arr, hdf_ok = ti_arr[ok_h], gi_arr[ok_h], hdf.iloc[ok_h]
    sw2_inst_lead3_t1[ti_arr, gi_arr] = hdf_ok["inst_lead_minus_retail_lag_3layer_t1"].to_numpy(np.float32)
    sw2_inst_z3_t1[ti_arr, gi_arr] = hdf_ok["inst_ind_lead_z_3layer_t1"].to_numpy(np.float32)
    sw2_inst_pct_raw[ti_arr, gi_arr] = hdf_ok["inst_lead_pct_rank"].to_numpy(np.float32)
    sw2_ret_pct_raw[ti_arr, gi_arr] = hdf_ok["retail_lag_pct_rank"].to_numpy(np.float32)
    sw2_gold_1d_t1[ti_arr, gi_arr] = hdf_ok["early_inst_golden_flag_t1"].fillna(0.0).to_numpy(np.float32)
    sw2_main_z120_t1[ti_arr, gi_arr] = hdf_ok["mainline_20d_z120_t1"].to_numpy(np.float32)
    sw2_br_fc_sh_t1[ti_arr, gi_arr] = hdf_ok["broker_first_cov_share_t1"].to_numpy(np.float32)
    sw2_br_z60_t1[ti_arr, gi_arr] = hdf_ok["broker_report_share_z_60d_t1"].to_numpy(np.float32)
    for ti_v, fl_v, br_v in zip(ti_arr, hdf_ok["flash_avail_flag"].fillna(0).to_numpy(np.int8), hdf_ok["broker_report_avail_flag_t1"].fillna(0).to_numpy(np.int8)):
        if fl_v > 0:
            sw2_flash_avail_raw[ti_v] = 1
        if br_v > 0:
            sw2_br_avail_t1[ti_v] = 1
    sw2_inst_pct_t1 = np.vstack([np.full((1, n_sw2), np.nan, dtype=np.float32), sw2_inst_pct_raw[:-1]])
    sw2_ret_pct_t1 = np.vstack([np.full((1, n_sw2), np.nan, dtype=np.float32), sw2_ret_pct_raw[:-1]])
    sw2_flash_avail_t1 = np.concatenate(([np.int8(0)], sw2_flash_avail_raw[:-1]))
    sw2_gold_20d_t1 = pd.DataFrame(sw2_gold_1d_t1).rolling(20, min_periods=1).max().to_numpy(dtype=np.float32)
    for nm, arr in [
        ("sw2_inst_lead3_t1", sw2_inst_lead3_t1), ("sw2_inst_z3_t1", sw2_inst_z3_t1),
        ("sw2_inst_pct_t1", sw2_inst_pct_t1), ("sw2_ret_pct_t1", sw2_ret_pct_t1),
        ("sw2_gold_20d_t1", sw2_gold_20d_t1), ("sw2_main_z120_t1", sw2_main_z120_t1),
        ("sw2_br_fc_sh_t1", sw2_br_fc_sh_t1), ("sw2_br_z60_t1", sw2_br_z60_t1),
        ("sw2_flash_avail_t1", sw2_flash_avail_t1), ("sw2_br_avail_t1", sw2_br_avail_t1),
    ]:
        np.save(out_dir / f"{nm}.npy", arr)
    del hdf, hdf_ok, sw2_inst_lead3_t1, sw2_inst_z3_t1, sw2_inst_pct_raw, sw2_ret_pct_raw
    del sw2_inst_pct_t1, sw2_ret_pct_t1, sw2_gold_1d_t1, sw2_gold_20d_t1, sw2_main_z120_t1
    del sw2_br_fc_sh_t1, sw2_br_z60_t1, sw2_flash_avail_raw, sw2_flash_avail_t1, sw2_br_avail_t1
    gc.collect()

    # 6. Industry Report Overheat (pure report count share, excl 头豹)
    ir = pd.read_parquet(DATA_DIR / "a_industry_reports_5y_pit.parquet", columns=["publish_date", "industry_name", "org_name"])
    ir = ir[ir["org_name"].astype(str) != "头豹研究院"].copy()
    ir["pdate"] = ir["publish_date"].astype(str).str[:10]
    ir = ir[ir["pdate"] < eff_cut].copy()
    ir["gi"] = ir["industry_name"].map(sw2_to_id).fillna(-1).astype(np.int32)
    ir = ir[(ir["gi"] >= 0) & (ir["gi"] < n_sw2)].copy()
    ir["ti"] = np.searchsorted(dates_ev, ir["pdate"].to_numpy("<U10"), side="right")
    ir = ir[ir["ti"] < T_ev].reset_index(drop=True)
    ir_daily = np.zeros((T_ev, n_sw2), dtype=np.float32)
    np.add.at(ir_daily, (ir["ti"].to_numpy(np.int32), ir["gi"].to_numpy(np.int32)), 1.0)
    ir_30 = pd.DataFrame(ir_daily).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_sh_30 = (ir_30 / np.maximum(ir_30.sum(axis=1, keepdims=True), 1.0)).astype(np.float32)
    ind_rep_p95 = np.zeros((T_ev, n_sw2), dtype=np.int8)
    for ti in range(60, T_ev):
        win = ir_sh_30[max(0, ti - 250) : ti]
        if len(win) >= 60:
            q95 = np.percentile(win, 95.0, axis=0)
            ind_rep_p95[ti] = ((ir_30[ti] >= 5.0) & (ir_sh_30[ti] >= q95) & (q95 > 0)).astype(np.int8)
    np.save(out_dir / "ind_rep_p95.npy", ind_rep_p95)
    del ir, ir_daily, ir_30, ir_sh_30, ind_rep_p95

    # 8. Pure Top-50 PM Holding Headcount & Weight + Fund Count
    pm = pd.read_parquet(
        PM_PARQ,
        columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"],
    )
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    pm = pm[pm["avail"] <= eff_cut].copy()
    pm["j"] = pm["stock_code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    pm = pm[pm["j"] >= 0].sort_values(["avail", "quarter", "j"]).reset_index(drop=True)
    q_list = [(av, qtr, g) for (av, qtr), g in pm.groupby(["avail", "quarter"], sort=True)]
    q_h, q_wc, q_na, q_avs = [], [], [], [x[0] for x in q_list]
    for _, _, g in q_list:
        hv = np.zeros(N, dtype=np.float32); wcv = np.zeros(N, dtype=np.float32); nav = np.zeros(N, dtype=np.float32)
        js_g = g["j"].to_numpy(np.int32)
        hv[js_g] = g["n_top_pm_hold"].fillna(0).to_numpy(np.float32)
        wcv[js_g] = g["sum_weight_chg_pp"].fillna(0).to_numpy(np.float32)
        nav[js_g] = g["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)
        q_h.append(hv); q_wc.append(wcv); q_na.append(nav)
    for fn_pm, arr_src in [("pm_n_hold.npy", q_h), ("pm_weight_chg_pp.npy", q_wc), ("pm_new_or_add.npy", q_na)]:
        pm_mm = _open_mm(out_dir / fn_pm, (T_ev, N), np.float32); pm_mm[:] = 0.0
        if q_avs:
            av_idx = np.searchsorted(dates_ev, np.array(q_avs, dtype="<U10"), side="left")
            for qi in range(len(q_avs)):
                s_i = int(av_idx[qi]); e_i = int(av_idx[qi + 1]) if qi + 1 < len(q_avs) else T_ev
                if s_i < T_ev and e_i > s_i:
                    pm_mm[s_i:e_i] = arr_src[qi][None, :]
        _close_mm(pm_mm); del pm_mm
    del pm, q_list, q_h, q_wc, q_na
    gc.collect()

    fh_cnt = _open_mm(out_dir / "fund_cnt.npy", (T_ev, N), np.float32); fh_cnt[:] = 0.0
    fh = pd.read_parquet(FH_PARQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fh = fh[fh["avail"] <= eff_cut].copy()
    fh["j"] = fh["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    fh = fh[fh["j"] >= 0].sort_values(["j", "avail", "report_date"]).reset_index(drop=True)
    for j_v, grp in fh.groupby("j", sort=False):
        idxs = np.searchsorted(dates_ev, grp["avail"].to_numpy("<U10"), side="left")
        fc_v = grp["fund_cnt"].fillna(0).to_numpy(np.float32)
        for k in range(len(idxs)):
            s_i = int(idxs[k]); e_i = int(idxs[k + 1]) if k + 1 < len(idxs) else T_ev
            if s_i < T_ev and e_i > s_i:
                fh_cnt[s_i:e_i, int(j_v)] = fc_v[k]
    _close_mm(fh_cnt); del fh, fh_cnt
    gc.collect()

    # 9. Xueqiu/Guba Euphoria & Mega-Trap
    amt_yi_mm = np.load(out_dir / "amount_yi.npy", mmap_mode="r")
    fmv_ev_mm = np.load(out_dir / "float_mv_yi.npy", mmap_mode="r")
    r1_ev_mm = np.load(out_dir / "ret_1d.npy", mmap_mode="r")
    zt_mega_d = np.zeros((T_ev, N), dtype=bool)
    i20_ev = int(np.searchsorted(dates_ev, "2020-08-24"))
    for ti in range(T_ev):
        lim_t = np.where(is_20_kcb | (is_cyb if ti >= i20_ev else False), 0.195, np.where(bt == 2, 0.292, 0.095))
        zt_mega_d[ti] = (r1_ev_mm[ti] >= lim_t) & ((fmv_ev_mm[ti] >= 150.0) | (amt_yi_mm[ti] >= 50.0))
    _close_mm(amt_yi_mm); _close_mm(fmv_ev_mm); _close_mm(r1_ev_mm)
    del amt_yi_mm, fmv_ev_mm, r1_ev_mm

    xq_d_cnt = np.zeros((T_ev, N), dtype=np.int16)
    gb_d_cnt = np.zeros((T_ev, N), dtype=np.int16)
    gb_d_euph = np.zeros((T_ev, N), dtype=np.int16)
    con_xq = sqlite3.connect(f"file:{DATA_DIR / 'xueqiu_guba_5y_pit.db'}?mode=ro", uri=True)
    cur_x = con_xq.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2016-01-01' AND substr(created_time_str,1,10) <= ?", (eff_cut,))
    while True:
        xb = cur_x.fetchmany(30000)
        if not xb: break
        d_part = np.array([str(r[1] or "")[:10] for r in xb], dtype="<U10")
        h_part = np.array([str(r[1] or "")[11:19] for r in xb], dtype="<U8")
        ti_x = np.where(h_part > "15:00:00", np.searchsorted(dates_ev, d_part, side="right"), np.searchsorted(dates_ev, d_part, side="left"))
        j_x = np.array([c2j.get(str(r[0] or "").strip().zfill(6), -1) for r in xb], dtype=np.int32)
        ok_x = (ti_x < T_ev) & (j_x >= 0)
        if np.any(ok_x): np.add.at(xq_d_cnt, (ti_x[ok_x], j_x[ok_x]), 1)
    rx_eu = RX_EUPH.search
    cur_g = con_xq.execute("SELECT sec_code, pub_time, title FROM guba_posts WHERE pub_time >= '2020-06-01' AND substr(pub_time,1,10) <= ?", (eff_cut,))
    while True:
        gb = cur_g.fetchmany(40000)
        if not gb: break
        d_part = np.array([str(r[1] or "")[:10] for r in gb], dtype="<U10")
        h_part = np.array([str(r[1] or "")[11:19] for r in gb], dtype="<U8")
        ti_g = np.where(h_part > "15:00:00", np.searchsorted(dates_ev, d_part, side="right"), np.searchsorted(dates_ev, d_part, side="left"))
        j_g = np.array([c2j.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
        eu_g = np.array([bool(rx_eu(str(r[2] or ""))) for r in gb], dtype=bool)
        ok_g = (ti_g < T_ev) & (j_g >= 0)
        if np.any(ok_g):
            np.add.at(gb_d_cnt, (ti_g[ok_g], j_g[ok_g]), 1)
            ok_e = ok_g & eu_g
            if np.any(ok_e): np.add.at(gb_d_euph, (ti_g[ok_e], j_g[ok_e]), 1)
    con_xq.close()

    lo5 = np.maximum(0, np.arange(T_ev) - 4); lo60 = np.maximum(0, np.arange(T_ev) - 59)
    for fn_s in ("xq_cnt_5d.npy", "xq_surge_5v60.npy", "zt_150yi_trap_5d.npy", "gb_cnt_5d.npy", "gb_euph_ratio_5d.npy", "gb_surge_1v60.npy"):
        dt_s = np.int16 if "cnt" in fn_s else (np.int8 if "trap" in fn_s else np.float32)
        _create_empty_npy(out_dir / fn_s, (T_ev, N), dt_s)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cs_x = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(xq_d_cnt[:, c0:c1].astype(np.float64), axis=0)])
        x5 = cs_x[1:] - cs_x[lo5]; x60 = cs_x[1:] - cs_x[lo60]
        srg = (x5 / 5.0) / np.maximum(x60 / 60.0, 0.2)
        trap_d = zt_mega_d[:, c0:c1] & (srg >= 1.5)
        cs_t = np.vstack([np.zeros((1, c1 - c0), dtype=np.int32), np.cumsum(trap_d.astype(np.int32), axis=0)])
        sub_g = gb_d_cnt[:, c0:c1].astype(np.float64)
        cs_g = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(sub_g, axis=0)])
        g5 = cs_g[1:] - cs_g[lo5]
        g60_lag = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), (cs_g[1:] - cs_g[lo60])[:-1]])
        cs_e = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(gb_d_euph[:, c0:c1].astype(np.float64), axis=0)])
        e5 = cs_e[1:] - cs_e[lo5]
        for fn_s, arr_v in [
            ("xq_cnt_5d.npy", np.clip(np.round(x5), 0, 32000).astype(np.int16)),
            ("xq_surge_5v60.npy", srg.astype(np.float32)),
            ("zt_150yi_trap_5d.npy", ((cs_t[1:] - cs_t[lo5]) > 0).astype(np.int8)),
            ("gb_cnt_5d.npy", np.clip(np.round(g5), 0, 32000).astype(np.int16)),
            ("gb_euph_ratio_5d.npy", np.where(g5 >= 3.0, e5 / np.maximum(g5, 1.0), 0.0).astype(np.float32)),
            ("gb_surge_1v60.npy", (sub_g / np.maximum(g60_lag / 60.0, 0.20)).astype(np.float32)),
        ]:
            m_s = np.lib.format.open_memmap(str(out_dir / fn_s), mode="r+")
            m_s[:, c0:c1] = arr_v
            _close_mm(m_s); del m_s
    del xq_d_cnt, gb_d_cnt, gb_d_euph, zt_mega_d
    gc.collect()

    meta = {
        "schema_version": "v51_s1_nofin_cache_v2",
        "cutoff_date": eff_cut,
        "T_ev": int(T_ev),
        "N": int(N),
        "dates_ev": dates_ev.tolist(),
        "codes": codes.tolist(),
        "tickers": tickers.tolist(),
        "names": [names_map.get(str(c), "") for c in codes],
        "bt": bt.tolist(),
        "sw1_names": sw1_names,
        "sw2_names": sw2_names,
        "sw3_names": sw3_names,
        "max_adj_close_div_qfq_diff": round(max_adj_diff, 8),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"[NoFin Cache v2] cutoff={eff_cut} shape=({T_ev},{N}) adj_diff={max_adj_diff} RSS={meta['peak_rss_mb']} MB in {meta['elapsed_sec']}s", flush=True)
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REFINERY / "v5_single_slot_sniper/s1_single_slot_nofin/_cache_nofin"))
    ap.add_argument("--cutoff", default=None)
    args = ap.parse_args()
    build_nofin_cache(Path(args.out_dir), cutoff_date=args.cutoff)
