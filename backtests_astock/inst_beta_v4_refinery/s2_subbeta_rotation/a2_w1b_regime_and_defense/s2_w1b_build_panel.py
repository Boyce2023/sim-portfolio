#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w1b_build_panel.py
Builds the 10-year (2016-01-04 .. 2026-11-27) strictly PIT SW2 industry + TMT/Defense daily panel,
seamless W0-3 text heat + 3-layer + industry report overheat fusion, and executes 2024-12-31 truncation check.
ZERO yfinance, ZERO akshare, all SQLite ?mode=ro, .npy mmap_mode='r', OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
MACRO_V2_PARQ = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"
BETA_REG_PARQ = SIM / "backtests_astock/inst_beta_20261127/astock2_track/beta_regimes_2015_2026_pit.parquet"
W03_REG_PARQ = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
W03_HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
IND_REP_PARQ = DATA_DIR / "a_industry_reports_5y_pit.parquet"
MACRO_PAIN_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/macro_pain_daily_2005_20261125.parquet"
DMP_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense"

WARMUP_START = "2015-01-05"
EVAL_START = "2016-01-04"

IND_NAME_ALIAS = {
    "材料行业": "非金属材料Ⅱ",
    "电子元件": "元件",
    "商业百货": "一般零售",
    "输配电气": "电网设备",
    "医药制造": "化学制药",
    "汽车行业": "汽车零部件",
    "化工行业": "化学制品",
    "机械行业": "专用设备",
    "券商信托": "证券Ⅱ",
    "通讯行业": "通信设备",
    "汽车整车": "乘用车",
    "房地产": "房地产开发",
    "家用轻工": "家居用品",
    "互联网服务": "IT服务Ⅱ",
    "化纤行业": "化学纤维",
    "电源设备": "其他电源设备Ⅱ",
    "物流行业": "物流",
    "文化传媒": "广告营销",
    "旅游酒店": "旅游及景区",
    "电力行业": "电力",
    "工程建设": "基础建设",
    "食品饮料": "白酒Ⅱ",
}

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


def load_stock_grid(cutoff: str | None = None) -> dict:
    """Load strictly truncated 2015-01-05 .. cutoff grid (extending to 2026-11-27 when cutoff is None)."""
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    codes_full = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers_full = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt_full = np.load(W2B_RAW / "board_type.npy")

    i_warm = int(np.searchsorted(dates_full, WARMUP_START, side="left"))
    if cutoff is not None:
        t_end = int(np.searchsorted(dates_full, cutoff, side="right"))
        ht_tmp = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")[i_warm:t_end]
        col_keep = np.flatnonzero(ht_tmp.any(axis=0))
        del ht_tmp
        append_27 = False
    else:
        t_end = len(dates_full)
        col_keep = np.arange(len(codes_full), dtype=np.int32)
        append_27 = True

    dates_w = dates_full[i_warm:t_end]
    codes = codes_full[col_keep]
    tickers = tickers_full[col_keep]
    bt = bt_full[col_keep]
    N = len(codes)

    def _slice(name: str, dtype=np.float32) -> np.ndarray:
        mm = np.load(W2B_RAW / f"{name}.npy", mmap_mode="r")
        if len(col_keep) == mm.shape[1]:
            return np.array(mm[i_warm:t_end], dtype=dtype, copy=True)
        return np.array(mm[i_warm:t_end][:, col_keep], dtype=dtype, copy=True)

    ht = _slice("has_trade", bool)
    ac = _slice("adj_close", np.float32)
    amt = _slice("amount", np.float32)
    fmv = _slice("float_mv_yi", np.float32)
    isst = _slice("is_st", bool)
    dl = _slice("days_listed", np.float32)

    if append_27:
        import pyarrow.parquet as pq
        mm_cl = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
        last_cl = np.array(mm_cl[t_end - 1, col_keep], dtype=np.float32) if len(col_keep) < mm_cl.shape[1] else np.array(mm_cl[t_end - 1], dtype=np.float32)
        del mm_cl
        last_d_str = str(dates_w[-1])
        pf_ad = pq.ParquetFile(PRICE_DIR / "a_daily.parquet")
        chunks = []
        for batch in pf_ad.iter_batches(batch_size=300_000, columns=["date", "ticker", "close", "volume", "amount", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["d"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
            bdf = bdf[bdf["d"] > last_d_str]
            if not bdf.empty:
                chunks.append(bdf)
        ad27 = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        del chunks, pf_ad
        if not ad27.empty:
            extra_dates = sorted(ad27["d"].unique())
            tk2j = {str(t): j for j, t in enumerate(tickers)}
            for d_new in extra_dates:
                sub = ad27[ad27["d"] == d_new]
                ht_r = np.zeros((1, N), dtype=bool)
                ac_r = np.full((1, N), np.nan, dtype=np.float32)
                cl_r = np.full((1, N), np.nan, dtype=np.float32)
                amt_r = np.zeros((1, N), dtype=np.float32)
                fmv_r = fmv[-1:].copy()
                isst_r = isst[-1:].copy()
                dl_r = dl[-1:].copy()
                for r in sub.itertuples():
                    j = tk2j.get(str(r.ticker))
                    if j is not None and r.volume > 0 and r.qfq_factor > 0 and r.close > 0:
                        ht_r[0, j] = True
                        ac_r[0, j] = float(r.close) / float(r.qfq_factor)
                        cl_r[0, j] = float(r.close)
                        amt_r[0, j] = float(r.amount)
                        if np.isfinite(last_cl[j]) and last_cl[j] > 0 and np.isfinite(fmv[-1, j]):
                            fmv_r[0, j] = fmv[-1, j] * (float(r.close) / float(last_cl[j]))
                        dl_r[0, j] = dl[-1, j] + 1.0
                last_cl = np.where(np.isfinite(cl_r[0]), cl_r[0], last_cl)
                dates_w = np.concatenate([dates_w, [d_new]])
                ht = np.vstack([ht, ht_r])
                ac = np.vstack([ac, ac_r])
                amt = np.vstack([amt, amt_r])
                fmv = np.vstack([fmv, fmv_r])
                isst = np.vstack([isst, isst_r])
                dl = np.vstack([dl, dl_r])
        del ad27, last_cl

    # Forward-fill ac where suspended
    T_w = len(dates_w)
    ac_ff = np.where(ht, ac, np.nan)
    for t in range(1, T_w):
        m_nan = np.isnan(ac_ff[t])
        if m_nan.any():
            ac_ff[t, m_nan] = ac_ff[t - 1, m_nan]

    # PIT SW1 / SW2 assignment using fixed sw_vocab.json IDs
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sv = json.load(f)
    m1 = {k: i for i, k in enumerate(sv["sw1"])}
    m2 = {k: i for i, k in enumerate(sv["sw2"])}
    unk1, unk2 = sv["unk1"], sv["unk2"]

    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    eff_cut = cutoff or str(dates_w[-1])
    sw = sw[sw["start_date"].astype(str).str.slice(0, 10) <= eff_cut].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1_l, s2_l, ic_l = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1_l[i]) or not s1_l[i]:
            ic = ic_l[i]
            a, b = SW2014_P4.get(ic[:4], (SW_P2.get(ic[:2], "未知"), SW_P2.get(ic[:2], "未知")))
            s1_l[i], s2_l[i] = a, b
    sw["sw1"], sw["sw2"] = s1_l, s2_l
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)

    sw1 = np.full((T_w, N), unk1, dtype=np.int16)
    sw2 = np.full((T_w, N), unk2, dtype=np.int16)
    c6_j = {str(c): j for j, c in enumerate(codes)}
    for c6, g in sw.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None:
            continue
        for r in g.itertuples(index=False):
            pos = int(np.searchsorted(dates_w, str(r.start_date)[:10], side="left"))
            if pos < T_w:
                sw1[pos:, j] = m1.get(r.sw1, unk1)
                sw2[pos:, j] = m2.get(r.sw2, unk2)

    del sw, ac
    gc.collect()
    return {
        "dates": dates_w,
        "codes": codes,
        "tickers": tickers,
        "bt": bt,
        "ht": ht,
        "ac_ff": ac_ff,
        "amt": amt,
        "fmv": fmv,
        "isst": isst,
        "dl": dl,
        "sw1": sw1,
        "sw2": sw2,
        "sv": sv,
        "m1": m1,
        "m2": m2,
    }


def _rolling_mean_mat(arr: np.ndarray, w: int, min_p: int) -> np.ndarray:
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=min_p).mean().to_numpy(np.float32)
    return out


def compute_sw2_and_tmt_features(g: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute EOD T-level SW2 & TMT/Defense features from strictly causal stock matrices, then lag to *_t1."""
    dates = g["dates"]
    T, N = len(dates), len(g["codes"])
    ht = g.pop("ht")
    ac_ff = g.pop("ac_ff")
    amt = g.pop("amt")
    fmv = g.pop("fmv")
    isst = g.pop("isst")
    dl = g.pop("dl")
    bt = g.pop("bt")
    sw1 = g.pop("sw1")
    sw2 = g.pop("sw2")
    sv, m1, m2 = g["sv"], g["m1"], g["m2"]

    ibse = int(np.searchsorted(dates, "2021-11-15"))
    bse_ok = np.ones((T, N), dtype=bool)
    if ibse > 0:
        bse_ok[:min(ibse, T), bt == 2] = False
    trad = ht & (~isst) & (dl >= 60) & bse_ok
    del isst, dl, bse_ok

    amt_yi = np.where(ht & (amt > 0), amt / 1e8, np.nan).astype(np.float32)
    del amt
    amt20_yi = _rolling_mean_mat(amt_yi, 20, 10)
    liq2 = trad & np.isfinite(amt20_yi) & (amt20_yi >= 2.0)
    del amt20_yi

    ma20 = _rolling_mean_mat(ac_ff, 20, 15)
    ma60 = _rolling_mean_mat(ac_ff, 60, 40)
    ab20 = ht & np.isfinite(ma20) & (ac_ff > ma20)
    ab60 = ht & np.isfinite(ma60) & (ac_ff > ma60)
    del ma20, ma60

    ret1 = np.full((T, N), np.nan, dtype=np.float32)
    ret1[1:] = np.where(ht[1:] & (ac_ff[:-1] > 0), ac_ff[1:] / ac_ff[:-1] - 1.0, np.nan)
    ret5 = np.full((T, N), np.nan, dtype=np.float32)
    ret5[5:] = np.where(ht[5:] & (ac_ff[:-5] > 0), ac_ff[5:] / ac_ff[:-5] - 1.0, np.nan)
    ret20 = np.full((T, N), np.nan, dtype=np.float32)
    ret20[20:] = np.where(ht[20:] & (ac_ff[:-20] > 0), ac_ff[20:] / ac_ff[:-20] - 1.0, np.nan)
    del ac_ff
    gc.collect()

    def _row_sum_active(val: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.zeros(T, dtype=np.float64)
        for t in range(T):
            cols = np.flatnonzero(mask[t])
            if len(cols):
                out[t] = float(np.sum(val[t, cols], dtype=np.float64))
        return out

    def _row_mean_active(val: np.ndarray, mask: np.ndarray, min_cnt: int = 3) -> np.ndarray:
        out = np.full(T, np.nan, dtype=np.float64)
        for t in range(T):
            cols = np.flatnonzero(mask[t])
            if len(cols) >= min_cnt:
                out[t] = float(np.mean(val[t, cols], dtype=np.float64))
        return out

    # Market breadth & cap200y breadth & turnover (exact active-column order -> 0.0 trunc diff)
    tot_amt_yi = _row_sum_active(amt_yi, ht & np.isfinite(amt_yi))
    all_a_ab20 = np.sum(trad & ab20, axis=1) / np.maximum(1, np.sum(trad, axis=1))
    all_a_ab60 = np.sum(trad & ab60, axis=1) / np.maximum(1, np.sum(trad, axis=1))
    mkt_up_ratio = np.sum(trad & (ret1 > 0), axis=1) / np.maximum(1, np.sum(trad & np.isfinite(ret1), axis=1))

    cap200 = trad & np.isfinite(fmv) & (fmv >= 200.0)
    cap200_ab20 = np.sum(cap200 & ab20, axis=1) / np.maximum(1, np.sum(cap200, axis=1))
    cap200_ab60 = np.sum(cap200 & ab60, axis=1) / np.maximum(1, np.sum(cap200, axis=1))
    del ab60, cap200, fmv

    s_tot = pd.Series(tot_amt_yi)
    mkt_amt_ratio20 = (s_tot / s_tot.rolling(20, min_periods=10).mean()).to_numpy(np.float64)
    mkt_amt_pct250 = s_tot.rolling(250, min_periods=60).rank(pct=True).to_numpy(np.float64)

    # Aggregate 131 SW2 industries via exact per-day active bincount (exclude unk2)
    sw2_names = sv["sw2"]
    unk2 = sv["unk2"]
    K2 = len(sw2_names)
    sw2_valid_ids = [k for k in range(K2) if k != unk2]

    sw2_amt_1d = np.zeros((T, K2), dtype=np.float64)
    sw2_r1 = np.full((T, K2), np.nan, dtype=np.float64)
    sw2_r5 = np.full((T, K2), np.nan, dtype=np.float64)
    sw2_r20 = np.full((T, K2), np.nan, dtype=np.float64)
    sw2_ab20 = np.full((T, K2), np.nan, dtype=np.float64)
    sw2_liq2_cnt = np.zeros((T, K2), dtype=np.int32)

    amt_clean = np.where(ht & np.isfinite(amt_yi), amt_yi, 0.0)
    del amt_yi
    for t in range(T):
        cols = np.flatnonzero(trad[t])
        if not len(cols):
            continue
        g_id = sw2[t, cols]
        cnt_k = np.bincount(g_id, minlength=K2)
        sw2_amt_1d[t] = np.bincount(g_id, weights=amt_clean[t, cols].astype(np.float64), minlength=K2)
        ab_k = np.bincount(g_id, weights=ab20[t, cols].astype(np.float64), minlength=K2)
        ok_k = cnt_k >= 2
        sw2_ab20[t, ok_k] = ab_k[ok_k] / cnt_k[ok_k]

        cols_liq = np.flatnonzero(liq2[t])
        if len(cols_liq):
            sw2_liq2_cnt[t] = np.bincount(sw2[t, cols_liq], minlength=K2)

        for r_mat, sw2_rmat in ((ret1, sw2_r1), (ret5, sw2_r5), (ret20, sw2_r20)):
            c_ok = cols[np.isfinite(r_mat[t, cols])]
            if len(c_ok):
                gk = sw2[t, c_ok]
                ck = np.bincount(gk, minlength=K2)
                sk = np.bincount(gk, weights=r_mat[t, c_ok].astype(np.float64), minlength=K2)
                m_ok = ok_k & (ck >= 2)
                sw2_rmat[t, m_ok] = sk[m_ok] / ck[m_ok]
    bj_id = m2["白酒Ⅱ"]
    bj_mask = (sw2 == bj_id)
    del ret5, ret20, liq2, sw2
    gc.collect()

    # Restrict calculations to valid SW2 IDs
    V = len(sw2_valid_ids)
    v_idx = np.array(sw2_valid_ids, dtype=np.int32)
    amt_v = sw2_amt_1d[:, v_idx]
    amt_share_1d = amt_v / np.maximum(amt_v.sum(axis=1, keepdims=True), 1e-6)
    amt_5d = pd.DataFrame(amt_v).rolling(5, min_periods=1).sum().to_numpy(np.float64)
    amt_20d = pd.DataFrame(amt_v).rolling(20, min_periods=5).sum().to_numpy(np.float64)
    amt_share_5d = amt_5d / np.maximum(amt_5d.sum(axis=1, keepdims=True), 1e-6)
    amt_share_20d = amt_20d / np.maximum(amt_20d.sum(axis=1, keepdims=True), 1e-6)

    sw2_amt_hhi_1d = np.sum(amt_share_1d ** 2, axis=1)
    sw2_amt_hhi_5d = np.sum(amt_share_5d ** 2, axis=1)
    sw2_amt_hhi_20d = np.sum(amt_share_20d ** 2, axis=1)
    sw2_top3_amt_share_5d = np.sum(np.sort(amt_share_5d, axis=1)[:, -3:], axis=1)
    sw2_top3_amt_share_20d = np.sum(np.sort(amt_share_20d, axis=1)[:, -3:], axis=1)

    r20_v = sw2_r20[:, v_idx]
    r5_v = sw2_r5[:, v_idx]
    ab20_v = sw2_ab20[:, v_idx]
    sw2_ab20_ratio = np.nanmean(ab20_v > 0.50, axis=1)
    sw2_ret20_disp = np.nanstd(r20_v, axis=1)
    sw2_ret5_disp = np.nanstd(r5_v, axis=1)

    # Top3 / Top1 SW2 20d momentum leaders & Jaccard / Streak / Turnover (strictly trailing!)
    top1_id = np.full(T, -1, dtype=np.int32)
    top3_sets: list[set[int]] = [set() for _ in range(T)]
    top5_sets: list[set[int]] = [set() for _ in range(T)]
    top3_list_names: list[str] = [""] * T
    for t in range(T):
        row = r20_v[t]
        ok_m = np.isfinite(row) & (amt_share_20d[t] >= 0.002)
        if np.sum(ok_m) >= 5:
            cand = np.flatnonzero(ok_m)
            ord_c = cand[np.argsort(-row[cand])]
            top1_id[t] = int(v_idx[ord_c[0]])
            t3 = [int(v_idx[x]) for x in ord_c[:3]]
            t5 = [int(v_idx[x]) for x in ord_c[:5]]
            top3_sets[t] = set(t3)
            top5_sets[t] = set(t5)
            top3_list_names[t] = "|".join(sw2_names[x] for x in t3)

    jac_5d = np.full(T, np.nan, dtype=np.float64)
    jac5_5d = np.full(T, np.nan, dtype=np.float64)
    jac_20d_mean = np.full(T, np.nan, dtype=np.float64)
    top1_streak_20d = np.zeros(T, dtype=np.int32)
    top3_max_streak_20d = np.zeros(T, dtype=np.int32)
    n_uniq_top1_20d = np.zeros(T, dtype=np.int32)
    n_uniq_top3_20d = np.zeros(T, dtype=np.int32)
    leader_turnover_20d = np.full(T, np.nan, dtype=np.float64)

    for t in range(T):
        if t >= 5 and top3_sets[t] and top3_sets[t - 5]:
            jac_5d[t] = len(top3_sets[t] & top3_sets[t - 5]) / max(1, len(top3_sets[t] | top3_sets[t - 5]))
            jac5_5d[t] = len(top5_sets[t] & top5_sets[t - 5]) / max(1, len(top5_sets[t] | top5_sets[t - 5]))
        if t >= 20:
            w_s = top3_sets[t - 19 : t + 1]
            # Average Jaccard vs 5d ago over last 20d
            j_vals = []
            for k in range(t - 19, t + 1):
                if top3_sets[k] and top3_sets[k - 5]:
                    j_vals.append(len(top3_sets[k] & top3_sets[k - 5]) / max(1, len(top3_sets[k] | top3_sets[k - 5])))
            if j_vals:
                jac_20d_mean[t] = float(np.mean(j_vals))
            u1 = {top1_id[k] for k in range(t - 19, t + 1) if top1_id[k] >= 0}
            u3 = set().union(*w_s)
            n_uniq_top1_20d[t] = len(u1)
            n_uniq_top3_20d[t] = len(u3)
            # Turnover of top1 across 19 transitions
            flips = sum(1 for k in range(t - 18, t + 1) if top1_id[k] != top1_id[k - 1] and top1_id[k] >= 0)
            leader_turnover_20d[t] = flips / 19.0
            # Current top1 streak in top3
            if top1_id[t] >= 0:
                st = 0
                for k in range(t, max(-1, t - 20), -1):
                    if top1_id[t] in top3_sets[k]:
                        st += 1
                    else:
                        break
                top1_streak_20d[t] = st
            # Max streak of any SW2 in top3 over trailing 20d
            best_st = 0
            for cand_id in top3_sets[t]:
                st = 0
                for k in range(t, max(-1, t - 20), -1):
                    if cand_id in top3_sets[k]:
                        st += 1
                    else:
                        break
                best_st = max(best_st, st)
            top3_max_streak_20d[t] = best_st

    # Build continuous PIT sector indices (equal-weight & amt-share) up to 2026-11-27
    tmt_ids = [m1["电子"], m1["通信"], m1["计算机"], m1["传媒"]]
    ph_id = m1["医药生物"]
    bj_id = m2["白酒Ⅱ"]
    fd_id, ha_id = m1["食品饮料"], m1["家用电器"]
    bk_id = m1["银行"]
    dv_ids = [m1["银行"], m1["煤炭"], m1["公用事业"], m1["石油石化"]]

    def _sector_series(mask_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mk = mask_fn & trad
        ew_r1 = _row_mean_active(ret1, mk & np.isfinite(ret1), min_cnt=3)
        ew_r1 = np.where(np.isfinite(ew_r1), ew_r1, 0.0)
        idx = np.cumprod(1.0 + ew_r1)
        amt_sec = _row_sum_active(amt_clean, mk)
        share = amt_sec / np.maximum(tot_amt_yi, 1e-6)
        ab20_s = np.sum(mk & ab20, axis=1) / np.maximum(1, np.sum(mk, axis=1))
        return ew_r1, idx, share, amt_sec, ab20_s

    tmt_r1, tmt_idx, tmt_share, tmt_amt, tmt_ab20 = _sector_series(np.isin(sw1, tmt_ids))
    ph_r1, ph_idx, ph_share, _, _ = _sector_series(sw1 == ph_id)
    bj_r1, bj_idx, bj_share, _, _ = _sector_series(bj_mask)
    del bj_mask
    cs_r1, cs_idx, cs_share, _, _ = _sector_series(np.isin(sw1, [fd_id, ha_id]))
    bk_r1, bk_idx, _, _, _ = _sector_series(sw1 == bk_id)
    dv_r1, dv_idx, _, _, _ = _sector_series(np.isin(sw1, dv_ids))

    # Top20 liquid TMT stocks reclaim MA20 (DEF_28)
    tmt_mask = np.isin(sw1, tmt_ids) & trad
    tmt_top20_ab20 = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        cols = np.flatnonzero(tmt_mask[t])
        if len(cols) >= 20:
            top20 = cols[np.argsort(-amt_clean[t, cols])[:20]]
            tmt_top20_ab20[t] = float(np.mean(ab20[t, top20]))

    def _idx_rets(idx_arr: np.ndarray) -> dict[str, np.ndarray]:
        s = pd.Series(idx_arr)
        ma5 = s.rolling(5, min_periods=5).mean()
        ma10 = s.rolling(10, min_periods=10).mean()
        ma20 = s.rolling(20, min_periods=20).mean()
        pk20 = s.rolling(20, min_periods=5).max()
        return {
            "r5": (s / s.shift(5) - 1.0).to_numpy(np.float64),
            "r10": (s / s.shift(10) - 1.0).to_numpy(np.float64),
            "r20": (s / s.shift(20) - 1.0).to_numpy(np.float64),
            "r60": (s / s.shift(60) - 1.0).to_numpy(np.float64),
            "below_ma5": (s < ma5).astype(np.int8).to_numpy(),
            "below_ma10": (s < ma10).astype(np.int8).to_numpy(),
            "below_ma20": (s < ma20).astype(np.int8).to_numpy(),
            "dd20": (s / pk20 - 1.0).to_numpy(np.float64),
        }

    tmt_d = _idx_rets(tmt_idx)
    ph_d = _idx_rets(ph_idx)
    bj_d = _idx_rets(bj_idx)
    cs_d = _idx_rets(cs_idx)
    bk_d = _idx_rets(bk_idx)
    dv_d = _idx_rets(dv_idx)

    s_tmt_sh = pd.Series(tmt_share)
    s_tmt_amt = pd.Series(tmt_amt)
    tmt_sh_pct250 = s_tmt_sh.rolling(250, min_periods=60).rank(pct=True).to_numpy(np.float64)
    tmt_sh_pct60 = s_tmt_sh.rolling(60, min_periods=20).rank(pct=True).to_numpy(np.float64)
    tmt_amt_ratio20 = (s_tmt_amt / s_tmt_amt.rolling(20, min_periods=10).mean()).to_numpy(np.float64)
    # 放巨量滞涨: 5d TMT amount elevated >=1.20x 20d avg while 5d return <= 1.0% or (1d drop on >=1.25x vol)
    tmt_vol_stall = (
        ((tmt_amt_ratio20 >= 1.25) & (tmt_r1 <= 0.0))
        | ((pd.Series(tmt_amt_ratio20).rolling(5, min_periods=2).max().to_numpy() >= 1.30) & (tmt_d["r5"] <= 0.015))
    ).astype(np.int8)

    ph_vs_cons_amt_shift5 = (
        (pd.Series(ph_share).rolling(5, min_periods=2).mean() - pd.Series(ph_share).rolling(20, min_periods=5).mean())
        - (pd.Series(cs_share).rolling(5, min_periods=2).mean() - pd.Series(cs_share).rolling(20, min_periods=5).mean())
    ).to_numpy(np.float64)

    # Assemble EOD DataFrame and shift ALL EOD columns to *_t1 strictly!
    eod_df = pd.DataFrame({
        "date": dates,
        "sw2_amt_hhi_1d": sw2_amt_hhi_1d,
        "sw2_amt_hhi_5d": sw2_amt_hhi_5d,
        "sw2_amt_hhi_20d": sw2_amt_hhi_20d,
        "sw2_top3_amt_share_5d": sw2_top3_amt_share_5d,
        "sw2_top3_amt_share_20d": sw2_top3_amt_share_20d,
        "sw2_ret20_top3_jaccard_5d": jac_5d,
        "sw2_ret20_top5_jaccard_5d": jac5_5d,
        "sw2_ret20_top3_jaccard_20d": jac_20d_mean,
        "sw2_top1_streak_20d": top1_streak_20d.astype(np.float64),
        "sw2_top3_max_streak_20d": top3_max_streak_20d.astype(np.float64),
        "sw2_n_unique_top1_20d": n_uniq_top1_20d.astype(np.float64),
        "sw2_n_unique_top3_20d": n_uniq_top3_20d.astype(np.float64),
        "sw2_leader_turnover_20d": leader_turnover_20d,
        "sw2_ret20_disp": sw2_ret20_disp,
        "sw2_ret5_disp": sw2_ret5_disp,
        "sw2_top3_leaders": top3_list_names,
        "sw2_ab20_ratio": sw2_ab20_ratio,
        "all_a_ab20_ratio": all_a_ab20,
        "all_a_ab60_ratio": all_a_ab60,
        "cap200y_ab20_ratio": cap200_ab20,
        "cap200y_ab60_ratio": cap200_ab60,
        "mkt_amt_pct250": mkt_amt_pct250,
        "mkt_amt_ratio20": mkt_amt_ratio20,
        "mkt_up_ratio": mkt_up_ratio,
        "tot_amt_yi": tot_amt_yi,
        "tmt_amt_share": tmt_share,
        "tmt_amt_share_pct250": tmt_sh_pct250,
        "tmt_amt_share_pct60": tmt_sh_pct60,
        "tmt_amt_ratio20": tmt_amt_ratio20,
        "tmt_vol_stall": tmt_vol_stall.astype(np.float64),
        "tmt_ret1": tmt_r1,
        "tmt_ret5": tmt_d["r5"],
        "tmt_ret10": tmt_d["r10"],
        "tmt_ret20": tmt_d["r20"],
        "tmt_ret60": tmt_d["r60"],
        "tmt_dd20_peak": tmt_d["dd20"],
        "tmt_below_ma5": tmt_d["below_ma5"].astype(np.float64),
        "tmt_below_ma10": tmt_d["below_ma10"].astype(np.float64),
        "tmt_below_ma20": tmt_d["below_ma20"].astype(np.float64),
        "tmt_ab20": tmt_ab20,
        "tmt_top20_ab20_chg5": pd.Series(tmt_top20_ab20).diff(5).to_numpy(np.float64),
        "pharma_ret5": ph_d["r5"],
        "pharma_ret10": ph_d["r10"],
        "pharma_ret20": ph_d["r20"],
        "baijiu_ret5": bj_d["r5"],
        "baijiu_ret10": bj_d["r10"],
        "baijiu_ret20": bj_d["r20"],
        "cons_ret5": cs_d["r5"],
        "cons_ret10": cs_d["r10"],
        "cons_ret20": cs_d["r20"],
        "bank_ret5": bk_d["r5"],
        "bank_ret10": bk_d["r10"],
        "bank_ret20": bk_d["r20"],
        "div_ret5": dv_d["r5"],
        "div_ret10": dv_d["r10"],
        "div_ret20": dv_d["r20"],
        "pharma_vs_tmt_ret5": ph_d["r5"] - tmt_d["r5"],
        "pharma_vs_tmt_ret20": ph_d["r20"] - tmt_d["r20"],
        "pharma_vs_baijiu_ret5": ph_d["r5"] - bj_d["r5"],
        "pharma_vs_cons_ret10": ph_d["r10"] - cs_d["r10"],
        "pharma_vs_cons_amt_shift5": ph_vs_cons_amt_shift5,
        "div_vs_pharma_10d": dv_d["r10"] - ph_d["r10"],
    })

    # Also store compact SW2 panel (T x valid_SW2) for fast downstream research/backtesting
    sw2_df_rows = []
    for k in sw2_valid_ids:
        sw2_df_rows.append(pd.DataFrame({
            "date": dates,
            "sw2": sw2_names[k],
            "sw2_id": k,
            "sw2_r1": sw2_r1[:, k],
            "sw2_r5": sw2_r5[:, k],
            "sw2_r20": sw2_r20[:, k],
            "sw2_amt_yi": sw2_amt_1d[:, k],
            "sw2_ab20": sw2_ab20[:, k],
            "sw2_liq2_cnt": sw2_liq2_cnt[:, k],
        }))
    sw2_panel = pd.concat(sw2_df_rows, ignore_index=True)

    return eod_df, sw2_panel


def attach_external_pit_features(eod_df: pd.DataFrame, cutoff: str | None = None) -> pd.DataFrame:
    """Attach strictly causal external indices, W0-3 *_t1 text heat, industry reports (< T), ZT broken rate, macro CPI, and policy/anti-pharma vetoes."""
    dates = eod_df["date"].tolist()
    eff_cut = cutoff or str(dates[-1])
    df = eod_df.copy()

    # 1. Index OHLC from macro_trend_beta_valve_v2_pit.parquet (raw OHLC only, recompute rolling causally!)
    mv2 = pd.read_parquet(
        MACRO_V2_PARQ,
        columns=["date", "csi300_open", "csi300_close", "chinext_open", "chinext_close", "csi1000_close"],
    )
    mv2 = mv2[mv2["date"] <= eff_cut].sort_values("date")
    mv2["csi300_r1_eod"] = mv2["csi300_close"].pct_change()
    mv2["csi300_r20_eod"] = mv2["csi300_close"].pct_change(20)
    mv2["csi300_r60_eod"] = mv2["csi300_close"].pct_change(60)
    mv2["csi300_ab20_eod"] = (mv2["csi300_close"] > mv2["csi300_close"].rolling(20, min_periods=15).mean()).astype(np.float64)
    mv2["csi300_ab60_eod"] = (mv2["csi300_close"] > mv2["csi300_close"].rolling(60, min_periods=40).mean()).astype(np.float64)
    mv2["csi300_dd60_eod"] = mv2["csi300_close"] / mv2["csi300_close"].rolling(60, min_periods=10).max() - 1.0
    mv2["chinext_r20_eod"] = mv2["chinext_close"].pct_change(20)
    mv2["chinext_ab20_eod"] = (mv2["chinext_close"] > mv2["chinext_close"].rolling(20, min_periods=15).mean()).astype(np.float64)
    df = df.merge(mv2, on="date", how="left")

    # 2. Shift ALL EOD price/SW2/index columns strictly by 1 trading day to *_t1
    eod_cols = [c for c in df.columns if c not in ("date", "csi300_open", "csi300_close", "chinext_open", "chinext_close", "csi1000_close")]
    for c in eod_cols:
        base_name = c[:-4] if c.endswith("_eod") else c
        df[f"{base_name}_t1"] = df[c].shift(1)

    # 3. Seamless 2021+ W0-3 regime daily (strictly *_t1 columns!)
    w03r = pd.read_parquet(
        W03_REG_PARQ,
        columns=[
            "trade_date", "flash_avail_flag", "ir_avail_flag", "retail_avail_flag",
            "text_regime_t1", "heat_hhi_5d_t1", "heat_hhi_20d_t1", "surge_hhi_5d_t1",
            "top1_share_20d_t1", "top3_share_20d_t1", "heat_entropy_20d_t1",
            "top3_jaccard_5d_t1", "top3_jaccard_20d_t1", "leader_turnover_20d_t1",
            "top1_streak_days_t1", "top1_20v120_streak_t1",
        ],
    ).rename(columns={"trade_date": "date"})
    w03r = w03r[w03r["date"] <= eff_cut].copy()
    w03r["flash_avail_t1"] = w03r["flash_avail_flag"].shift(1).fillna(0).astype(int)
    w03r["ir_avail_t1"] = w03r["ir_avail_flag"].shift(1).fillna(0).astype(int)
    # Rename to explicit w03_ prefix
    ren_r = {c: f"w03_{c}" for c in w03r.columns if c != "date"}
    w03r = w03r.rename(columns=ren_r)
    df = df.merge(w03r, on="date", how="left")
    df["w03_text_regime_t1"] = df["w03_text_regime_t1"].fillna("PRE_2021_NA")
    df["w03_flash_avail_t1"] = df["w03_flash_avail_t1"].fillna(0).astype(int)
    df["w03_ir_avail_t1"] = df["w03_ir_avail_t1"].fillna(0).astype(int)

    # 4. Seamless 2021+ W0-3 SW2 3-layer heat & broker share (strictly *_t1 columns!)
    w03h = pd.read_parquet(
        W03_HEAT_PARQ,
        columns=[
            "trade_date", "theme_layer", "theme_id",
            "broker_report_avail_flag_t1", "broker_report_share_z_60d_t1",
            "inst_lead_minus_retail_lag_t1", "inst_lead_minus_retail_lag_3layer_t1",
            "early_inst_golden_flag_t1", "retail_lag_z_t1",
        ],
    )
    w03h = w03h[(w03h["theme_layer"] == "SW2") & (w03h["trade_date"] <= eff_cut)].copy()
    w03h["p95_alert"] = (w03h["broker_report_share_z_60d_t1"] >= 1.645).astype(int)
    w03h["golden"] = (w03h["early_inst_golden_flag_t1"] == 1).astype(int)
    agg_h = w03h.groupby("trade_date", as_index=False).agg(
        w03_3layer_avail_t1=("broker_report_avail_flag_t1", "max"),
        w03_sw2_max_3layer_t1=("inst_lead_minus_retail_lag_3layer_t1", "max"),
        w03_sw2_top3_mean_3layer_t1=("inst_lead_minus_retail_lag_3layer_t1", lambda s: s.nlargest(3).mean() if s.notna().any() else np.nan),
        w03_sw2_max_2layer_t1=("inst_lead_minus_retail_lag_t1", "max"),
        w03_sw2_max_broker_z60_t1=("broker_report_share_z_60d_t1", "max"),
        w03_sw2_broker_p95_cnt_t1=("p95_alert", "sum"),
        w03_sw2_golden_cnt_t1=("golden", "sum"),
        w03_sw2_max_retail_z_t1=("retail_lag_z_t1", "max"),
    ).rename(columns={"trade_date": "date"})
    df = df.merge(agg_h, on="date", how="left")
    df["w03_3layer_avail_t1"] = df["w03_3layer_avail_t1"].fillna(0).astype(int)

    # 5. Direct a_industry_reports_5y_pit.parquet (org_name != '头豹研究院', strictly publish_date < T!)
    ind = pd.read_parquet(IND_REP_PARQ, columns=["publish_date", "org_name", "industry_name"])
    ind = ind[ind["org_name"] != "头豹研究院"].copy()
    ind["pub_d"] = ind["publish_date"].astype(str).str[:10]
    ind = ind[ind["pub_d"] < eff_cut].copy()
    ind["sw2_norm"] = ind["industry_name"].replace(IND_NAME_ALIAS)
    dates_arr = np.array(dates, dtype="<U10")
    # Strictly publish_date < T -> first trading day index i where dates_arr[i] > pub_d
    idx_avail = np.searchsorted(dates_arr, ind["pub_d"].to_numpy("<U10"), side="right")
    valid_rep = idx_avail < len(dates_arr)
    ind = ind.loc[valid_rep].copy()
    ind["avail_date"] = dates_arr[idx_avail[valid_rep]]
    # Daily cross-SW2 industry report concentration (strictly available at T open from publish_date < T)
    rep_piv = ind.groupby(["avail_date", "sw2_norm"]).size().unstack(fill_value=0)
    rep_piv = rep_piv.reindex(dates_arr, fill_value=0)
    rep_5d = rep_piv.rolling(5, min_periods=1).sum()
    rep_20d = rep_piv.rolling(20, min_periods=1).sum()
    tot_5d = rep_5d.sum(axis=1).to_numpy(np.float64)
    tot_20d = rep_20d.sum(axis=1).to_numpy(np.float64)
    sh_5d = rep_5d.to_numpy(np.float64) / np.maximum(tot_5d[:, None], 1.0)
    sh_20d = rep_20d.to_numpy(np.float64) / np.maximum(tot_20d[:, None], 1.0)
    indrep_hhi_5d = np.where(tot_5d >= 10, np.sum(sh_5d ** 2, axis=1), np.nan)
    indrep_top3_sh_20d = np.where(tot_20d >= 30, np.sum(np.sort(sh_20d, axis=1)[:, -3:], axis=1), np.nan)
    # Causal 95th percentile overheat per SW2 (trailing 250d quantile ending T)
    sh20_df = pd.DataFrame(sh_20d, index=rep_20d.index, columns=rep_20d.columns)
    q95_causal = sh20_df.rolling(250, min_periods=60).quantile(0.95)
    p95_overheat_cnt = np.where(tot_20d >= 30, (sh20_df > q95_causal).sum(axis=1).to_numpy(np.float64), np.nan)

    df["indrep_cnt_5d_t1"] = tot_5d
    df["indrep_hhi_5d_t1"] = indrep_hhi_5d
    df["indrep_top3_share_20d_t1"] = indrep_top3_sh_20d
    df["indrep_p95_overheat_cnt_t1"] = p95_overheat_cnt

    # 6. ZT Micro Tape broken rate (DEF_06) strictly trade_date <= T-1
    zt_p = DATA_DIR / "zt_micro_tape_5y_pit.db"
    if zt_p.exists():
        con_zt = sqlite3.connect(f"file:{zt_p}?mode=ro", uri=True)
        zt_df = pd.read_sql_query(
            "SELECT trade_date, COUNT(*) AS zt_n, SUM(CASE WHEN open_board_count > 0 THEN 1 ELSE 0 END) AS brk_n "
            "FROM zt_micro_tape WHERE trade_date <= ? GROUP BY trade_date",
            con_zt, params=(eff_cut,),
        )
        con_zt.close()
        zt_df["zt_broken_rate_eod"] = zt_df["brk_n"] / np.maximum(1, zt_df["zt_n"])
        zt_df = zt_df.rename(columns={"trade_date": "date"}).sort_values("date")
        df = df.merge(zt_df[["date", "zt_broken_rate_eod"]], on="date", how="left")
        df["zt_broken_rate_t1"] = df["zt_broken_rate_eod"].shift(1)
        df = df.drop(columns=["zt_broken_rate_eod"])

    # 7. Macro CPI YoY (DEF_22) from macro_pain_daily (NBS lag embedded, ffill across 11/26-11/27, shifted to *_t1)
    mp = pd.read_parquet(MACRO_PAIN_PARQ, columns=["date", "cn_cpi_yoy", "cn_ppi_minus_cpi", "cn_retail_sales_yoy"])
    mp["date"] = pd.to_datetime(mp["date"]).dt.strftime("%Y-%m-%d")
    mp = mp[mp["date"] <= eff_cut].sort_values("date")
    df = df.merge(mp, on="date", how="left")
    for mc in ("cn_cpi_yoy", "cn_ppi_minus_cpi", "cn_retail_sales_yoy"):
        df[mc] = df[mc].ffill()
        df[f"macro_{mc}_t1"] = df[mc].shift(1)
        df = df.drop(columns=[mc])

    # 8. DEF_21 Pharma anti-policy veto & DEF_23 Macro stimulus consumer override (< T 09:20:00 strictly!)
    # Combine flash_news_5y_pit.db + cninfo_notices_5y_pit.db
    t_cut_ts = eff_cut + " 09:20:00"
    fn_p = DATA_DIR / "flash_news_5y_pit.db"
    no_p = DATA_DIR / "cninfo_notices_5y_pit.db"
    ph_anti_ts, cons_stim_ts = [], []
    if fn_p.exists():
        con_fn = sqlite3.connect(f"file:{fn_p}?mode=ro", uri=True)
        for (ts_s,) in con_fn.execute(
            "SELECT pub_datetime_cst FROM flash_news WHERE pub_datetime_cst < ? "
            "AND (content LIKE '%医疗反腐%' OR content LIKE '%医药领域腐败%' OR content LIKE '%集采拟中选降价%' OR title LIKE '%医疗反腐%')",
            (t_cut_ts,),
        ):
            ph_anti_ts.append(str(ts_s))
        for (ts_s,) in con_fn.execute(
            "SELECT pub_datetime_cst FROM flash_news WHERE pub_datetime_cst < ? "
            "AND (content LIKE '%扩大内需%' OR content LIKE '%促进消费%' OR content LIKE '%以旧换新%' OR content LIKE '%提振消费%')",
            (t_cut_ts,),
        ):
            cons_stim_ts.append(str(ts_s))
        con_fn.close()
    if no_p.exists():
        con_no = sqlite3.connect(f"file:{no_p}?mode=ro", uri=True)
        for (ts_s,) in con_no.execute(
            "SELECT pub_datetime_cst FROM notices WHERE pub_datetime_cst < ? "
            "AND (title LIKE '%集采%' OR title LIKE '%医药%腐败%' OR title LIKE '%医疗反腐%')",
            (t_cut_ts,),
        ):
            ph_anti_ts.append(str(ts_s))
        con_no.close()

    def _map_ts_to_avail_cnt(ts_list: list[str]) -> np.ndarray:
        cnt = np.zeros(len(dates_arr), dtype=np.float64)
        avail_cuts = np.array([d + " 09:20:00" for d in dates_arr])
        for ts_s in ts_list:
            pos = int(np.searchsorted(avail_cuts, ts_s, side="right"))
            if pos < len(dates_arr):
                cnt[pos] += 1.0
        return cnt

    ph_anti_1d = pd.Series(_map_ts_to_avail_cnt(ph_anti_ts))
    ph_anti_5d = ph_anti_1d.rolling(5, min_periods=1).sum()
    ph_anti_mu = ph_anti_5d.rolling(180, min_periods=30).mean()
    ph_anti_sd = ph_anti_5d.rolling(180, min_periods=30).std(ddof=1).clip(lower=0.5)
    ph_anti_z = ((ph_anti_5d - ph_anti_mu) / ph_anti_sd).fillna(0.0)
    df["pharma_antipolicy_z_t1"] = ph_anti_z.to_numpy(np.float64)
    df["pharma_antipolicy_veto_t1"] = (ph_anti_z >= 2.5).astype(int).to_numpy()

    cons_stim_1d = pd.Series(_map_ts_to_avail_cnt(cons_stim_ts))
    cons_stim_10d = cons_stim_1d.rolling(10, min_periods=1).sum()
    cons_stim_mu = cons_stim_10d.rolling(250, min_periods=30).mean()
    cons_stim_sd = cons_stim_10d.rolling(250, min_periods=30).std(ddof=1).clip(lower=1.0)
    cons_stim_z = ((cons_stim_10d - cons_stim_mu) / cons_stim_sd).fillna(0.0)
    df["macro_stimulus_cons_10d_t1"] = cons_stim_10d.to_numpy(np.float64)
    df["macro_stimulus_cons_flag_t1"] = ((cons_stim_z >= 2.0) & (cons_stim_10d >= 4.0)).astype(int).to_numpy()

    # 9. Also attach macro_valve_v2 & beta_regimes causal *_t1 reference tags (strictly <= eff_cut)
    mv_ref = pd.read_parquet(MACRO_V2_PARQ, columns=["date", "valve_v2_state_t1", "ch3_bear_freeze_t1", "v2_m1_dual_lock_t1"])
    mv_ref = mv_ref[mv_ref["date"] <= eff_cut]
    df = df.merge(mv_ref, on="date", how="left")

    br_ref = pd.read_parquet(BETA_REG_PARQ, columns=["date", "driver_regime_t1", "pace_regime_t1"])
    br_ref = br_ref[br_ref["date"] <= eff_cut]
    df = df.merge(br_ref, on="date", how="left")

    # 10. Optional cross-check columns from daily_market_panel (available through 2026-11-25, shifted to T-1)
    dmp = pd.read_parquet(
        DMP_PARQ,
        columns=["date", "tmt_info_close", "pharma_close", "baijiu_close", "cons_opt_close", "csi_div_close"],
    )
    dmp["date"] = pd.to_datetime(dmp["date"]).dt.strftime("%Y-%m-%d")
    dmp = dmp[dmp["date"] <= eff_cut].sort_values("date")
    for pfx in ("tmt_info", "pharma", "baijiu", "cons_opt", "csi_div"):
        c = f"{pfx}_close"
        dmp[f"dmp_{pfx}_r5_t1"] = (dmp[c] / dmp[c].shift(5) - 1.0).shift(1)
        dmp[f"dmp_{pfx}_r10_t1"] = (dmp[c] / dmp[c].shift(10) - 1.0).shift(1)
        dmp[f"dmp_{pfx}_r20_t1"] = (dmp[c] / dmp[c].shift(20) - 1.0).shift(1)
        dmp[f"dmp_{pfx}_r60_t1"] = (dmp[c] / dmp[c].shift(60) - 1.0).shift(1)
    keep_dmp = ["date"] + [c for c in dmp.columns if c.startswith("dmp_")]
    df = df.merge(dmp[keep_dmp], on="date", how="left")

    # Filter strictly to EVAL_START .. eff_cut
    df = df[df["date"] >= EVAL_START].sort_values("date").reset_index(drop=True)
    return df


def build_only(cutoff: str | None = None, out_prefix: str = "_tmp") -> dict:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g = load_stock_grid(cutoff=cutoff)
    eod, sw2 = compute_sw2_and_tmt_features(g)
    del g
    gc.collect()
    panel = attach_external_pit_features(eod, cutoff=cutoff)
    sw2 = sw2[sw2["date"] >= EVAL_START].reset_index(drop=True)
    panel.to_parquet(OUT_DIR / f"{out_prefix}_panel_2016_2026_pit.parquet", index=False)
    if cutoff is None:
        sw2.to_parquet(OUT_DIR / f"{out_prefix}_sw2_panel_2016_2026_pit.parquet", index=False)
    info = {
        "cutoff": cutoff or "FULL",
        "rows": len(panel),
        "cols": len(panel.columns),
        "date_min": str(panel["date"].iloc[0]),
        "date_max": str(panel["date"].iloc[-1]),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
    }
    print(f"[BUILD {info['cutoff']}] {json.dumps(info)}", flush=True)
    return info


def build_and_verify(save_outputs: bool = True) -> dict:
    import subprocess
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] Building FULL 2016-2026-11-27 panel (isolated process for <1.8GB RSS)...", flush=True)
    env = os.environ.copy()
    subprocess.run([sys.executable, __file__, "--worker-cutoff", "NONE"], check=True, env=env)

    print("[2/3] Building TRUNCATED <= 2024-12-31 panel in isolated child process...", flush=True)
    subprocess.run([sys.executable, __file__, "--worker-cutoff", "2024-12-31"], check=True, env=env)

    panel_full = pd.read_parquet(OUT_DIR / "_tmp_panel_2016_2026_pit.parquet")
    panel_tr = pd.read_parquet(OUT_DIR / "_tmp_trunc2024_panel_2016_2026_pit.parquet")
    (OUT_DIR / "_tmp_trunc2024_panel_2016_2026_pit.parquet").unlink(missing_ok=True)

    p_f_sub = panel_full[panel_full["date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(p_f_sub) == len(panel_tr), f"Row count mismatch: {len(p_f_sub)} vs {len(panel_tr)}"
    assert (p_f_sub["date"].values == panel_tr["date"].values).all(), "Date mismatch!"

    max_abs_diff = 0.0
    diff_cols = []
    for col in panel_tr.columns:
        if pd.api.types.is_numeric_dtype(panel_tr[col]):
            a = p_f_sub[col].to_numpy(np.float64)
            b = panel_tr[col].to_numpy(np.float64)
            both_nan = np.isnan(a) & np.isnan(b)
            if np.any(np.isnan(a) != np.isnan(b)):
                diff_cols.append((col, "nan_mismatch"))
                max_abs_diff = max(max_abs_diff, 999.0)
                continue
            ok = ~both_nan
            if np.any(ok):
                d = float(np.max(np.abs(a[ok] - b[ok])))
                if d > 0.0:
                    diff_cols.append((col, d))
                    max_abs_diff = max(max_abs_diff, d)
        else:
            sa = p_f_sub[col].fillna("").astype(str).to_numpy()
            sb = panel_tr[col].fillna("").astype(str).to_numpy()
            if not np.array_equal(sa, sb):
                diff_cols.append((col, "str_mismatch"))
                max_abs_diff = max(max_abs_diff, 999.0)

    print(f"[3/3] 2024-12-31 Truncation Check: rows={len(panel_tr)} | max_abs_diff={max_abs_diff} | diff_cols={diff_cols[:5]}", flush=True)
    assert max_abs_diff == 0.0, f"TRUNCATION DRIFT DETECTED: {diff_cols}"

    if not save_outputs:
        (OUT_DIR / "_tmp_panel_2016_2026_pit.parquet").unlink(missing_ok=True)
        (OUT_DIR / "_tmp_sw2_panel_2016_2026_pit.parquet").unlink(missing_ok=True)

    info = {
        "rows_full": len(panel_full),
        "cols_full": len(panel_full.columns),
        "date_min": str(panel_full["date"].iloc[0]),
        "date_max": str(panel_full["date"].iloc[-1]),
        "rows_trunc_2024": len(panel_tr),
        "trunc_max_abs_diff": max_abs_diff,
        "elapsed_sec": round(time.time() - t0, 2),
        "parent_rss_mb": rss_mb(),
    }
    (OUT_DIR / "_trunc_proof_panel.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(info)}", flush=True)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--worker-cutoff", default="")
    args = ap.parse_args()
    if args.worker_cutoff:
        c = None if args.worker_cutoff == "NONE" else args.worker_cutoff
        pref = "_tmp" if c is None else "_tmp_trunc2024"
        build_only(cutoff=c, out_prefix=pref)
    else:
        build_and_verify(save_outputs=not args.no_save)
