#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""v34_stage2b_feed.py — Exact Wave 2B Stage2B_Cross_Thermo_FullPIT builders & US/LHB/KPL-ZT helpers for V3.4 (P1).

Zero yfinance module import (D12). Uses read-only SQLite (?mode=ro) and PIT <= cutoff filtering.
"""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_yf_mod = sys.modules.get("yfinance")
if _yf_mod is not None and getattr(getattr(_yf_mod, "download", None), "__name__", "") != "_patched_download":
    raise AssertionError("D12 VIOLATION: yfinance forbidden")

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
THIS_DIR = Path(__file__).resolve().parent
LIVE_CACHE_DIR = THIS_DIR / "_live_cache"

CLEAN_LHB_PARQ = DATA_DIR / "clean_lhb_5y.parquet"
LHB_BUY_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
LHB_CLEAN_CUTOFF = "2026-11-17"

KPL_MERGED = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CB_PIT = DATA_DIR / "a_concept_business_pit.parquet"
US_ALL_PARQ = DATA_DIR / "us_price_db/all_daily.parquet"
US_THM_DELTA_JSON = LIVE_CACHE_DIR / "us_thm_s4_delta.json"

RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")

GENERIC_NOISE = {
    "", "其他", "ST板块", "ST摘帽", "摘帽", "*ST", "科创板", "创业板", "北交所", "主板",
    "次新股", "核准制次新股", "注册制次新股", "注册制", "新股", "近端次新",
    "业绩增长", "一季报增长", "中报增长", "三季报增长", "年报增长", "业绩预增",
    "年报预增", "中报预增", "一季报预增", "三季报预增", "季报增长",
    "高送转", "填权", "拟减持", "超跌", "股权转让", "ST", "退市整理",
    "公告", "复牌", "回购", "增持", "举牌", "股权激励", "员工持股", "解禁", "定增", "可转债",
}

TAG_ALIASES = {
    "算力概念": "算力", "机器人概念": "机器人", "存储芯片": "存储",
    "CPO/MPO": "CPO", "共封装光学": "CPO", "人工智能概念": "人工智能",
    "新能源汽车概念": "新能源汽车", "新冠药概念": "新冠药", "固态电池概念": "固态电池",
    "低空经济概念": "低空经济", "商业航天概念": "商业航天", "无人机概念": "无人机",
    "无人驾驶概念": "无人驾驶", "光刻机概念": "光刻机", "半导体概念": "半导体",
    "创新药概念": "创新药", "消费电子概念": "消费电子", "华为概念股": "华为概念",
    "VR/AR/MR": "VR/AR",
}

US_SECTOR_BASKETS: dict[str, list[str]] = {
    "AI硬件/光模块": ["NVDA", "AVGO", "MRVL", "COHR", "LITE", "CIEN", "ANET", "VRT", "SMCI", "AAOI", "CRDO", "ALAB", "CLS", "FN"],
    "算力租赁/AI云": ["MSFT", "AMZN", "GOOGL", "META", "ORCL", "PLTR", "SNOW", "NET", "DDOG", "MDB", "CRM", "NOW"],
    "半导体设备芯片": ["TSM", "ASML", "AMAT", "LRCX", "KLAC", "MU", "AMD", "INTC", "TER", "ARM"],
    "机器人/智驾": ["TSLA", "ISRG", "SYM", "ROK", "CGNX", "MBLY", "AUR", "UBER", "RIVN"],
    "商业航天/军工": ["RKLB", "ASTS", "PL", "LMT", "NOC", "RTX", "KTOS", "AVAV", "LHX", "GD"],
    "医药/创新药": ["LLY", "NVO", "AMGN", "GILD", "REGN", "VRTX", "MRNA", "BIIB", "CRSP", "BNTX", "ALNY", "IONS", "TMO", "DHR"],
    "有色黄金": ["NEM", "AEM", "WPM", "RGLD", "KGC", "FNV", "FCX", "SCCO", "AA", "ALB", "SQM"],
    "消费电子/XR": ["AAPL", "QCOM", "SWKS", "QRVO", "GLW"],
    "电力/核电电网": ["CEG", "VST", "CCJ", "OKLO", "ETN", "PWR", "GEV"],
}

US_THEME_KW_RULES: list[tuple[str, list[str]]] = [
    ("AI硬件/光模块", ["光模块", "CPO", "液冷", "铜缆", "高速连接", "印制电路板", "PCB", "服务器", "算力硬件", "光通信", "AI服务器"]),
    ("算力租赁/AI云", ["算力租赁", "算力", "东数西算", "数据中心", "云计算", "ChatGPT", "AIGC", "大模型", "AI应用", "AI语料", "多模态", "AI智能体", "人工智能", "信创", "国产软件", "软件", "大数据", "华为昇腾", "鸿蒙"]),
    ("半导体设备芯片", ["半导体", "芯片", "光刻机", "光刻胶", "存储", "先进封装", "第三代半导体", "集成电路", "晶圆", "PCB设备", "电子特气"]),
    ("机器人/智驾", ["机器人", "减速器", "灵巧手", "电子皮肤", "机器视觉", "传感器", "丝杠", "无人驾驶", "自动驾驶", "智能驾驶", "车路云", "特斯拉", "汽车零部件", "新能源汽车", "新能源车", "汽车整车", "华为汽车"]),
    ("商业航天/军工", ["商业航天", "卫星导航", "卫星互联网", "航天", "低空经济", "飞行汽车", "无人机", "军工", "航空", "航母", "军民融合"]),
    ("医药/创新药", ["创新药", "医药", "中药", "医疗器械", "新冠药", "新冠检测", "病毒防治", "减肥药", "CXO", "CRO", "生物医药", "基因", "合成生物", "眼科", "医美"]),
    ("有色黄金", ["黄金", "有色金属", "稀土", "金属铜", "铜", "金属铝", "铝", "锂矿", "盐湖提锂", "锂电池", "固态电池", "小金属", "钴", "镍", "白银", "钨", "锑"]),
    ("消费电子/XR", ["消费电子", "苹果概念", "VR/AR", "虚拟现实", "MR", "AI眼镜", "端侧AI", "智能穿戴", "折叠屏", "面板", "OLED", "Mini LED", "华为手机", "华为概念"]),
    ("电力/核电电网", ["核电", "可控核聚变", "特高压", "智能电网", "电网", "虚拟电厂", "电力", "绿色电力", "储能", "光伏", "风电", "海缆"]),
]

US_CHAINS_S4_THM: dict[int, list[str]] = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}

# Locked Wave 2B Stage2B parameters (identical to run_s2_wave2b_10rounds.py & run_s4_wave2b_10rounds.py)
S2_STAGE2B_THR = 91.0
S4_STAGE2B_THR = 118.0
S4_EOD_WATCH_THR = 115.0  # Max negative T+1 delta is -2.10, so EOD < 115.0 cannot reach >= 118.0


def eval_pwl_vec(vals: np.ndarray, kx: list[float], ky: list[float], fill: float) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    clean = np.where(np.isfinite(arr), arr, float(fill))
    return np.interp(clean, np.asarray(kx, dtype=np.float64), np.asarray(ky, dtype=np.float64))


def eval_pwl_scalar(val: float, kx: list[float], ky: list[float], fill: float) -> float:
    x = float(val) if np.isfinite(val) else float(fill)
    return float(np.interp(x, kx, ky))


def eval_cs_ramp(vals: np.ndarray, lo_y: float, hi_y: float) -> np.ndarray:
    s = pd.Series(np.asarray(vals, dtype=np.float64))
    rk = s.rank(pct=True, method="average").to_numpy(np.float64)
    rk = np.where(np.isfinite(rk), rk, 0.5)
    return float(lo_y) + (float(hi_y) - float(lo_y)) * rk


def roll_sh5_hz60(fl_cnt: np.ndarray, fl_av: np.ndarray, valid_cols: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact clone of wave2_astock_thermometer/_thm_delta_bridge.py:_roll_sh5_hz60."""
    m_len, k_dim = fl_cnt.shape
    if valid_cols is None:
        v_mask = np.ones(k_dim, dtype=bool)
    else:
        v_mask = np.asarray(valid_cols, dtype=bool)
    cnt_use = np.where(v_mask[None, :], fl_cnt, 0.0)
    cs_v = np.cumsum(fl_av.astype(np.int32))
    cs_c = np.cumsum(np.where(fl_av[:, None], cnt_use, 0.0), axis=0)
    sh5 = np.full((m_len, k_dim), np.nan, dtype=np.float64)
    for di in range(m_len):
        if not fl_av[di]:
            continue
        lo = di - 5
        if int(cs_v[di] - (cs_v[lo] if lo >= 0 else 0)) >= 3:
            rs = cs_c[di] - (cs_c[lo] if lo >= 0 else 0.0)
            tot = max(float(rs.sum()), 1.0)
            sh5[di, v_mask] = rs[v_mask] / tot
    ok = fl_av[:, None] & v_mask[None, :] & np.isfinite(sh5)
    x = np.where(ok, sh5, 0.0)
    cs_k = np.cumsum(ok.astype(np.int32), axis=0)
    cs_x = np.cumsum(x, axis=0)
    cs_x2 = np.cumsum(x * x, axis=0)
    hz60 = np.full((m_len, k_dim), np.nan, dtype=np.float64)
    for di in range(1, m_len):
        if not fl_av[di]:
            continue
        hi, lo = di - 1, di - 61
        cnt = cs_k[hi] - (cs_k[lo] if lo >= 0 else 0)
        en = (cnt >= 20) & ok[di]
        if np.any(en):
            cf = np.maximum(cnt, 1).astype(np.float64)
            mu = (cs_x[hi] - (cs_x[lo] if lo >= 0 else 0.0)) / cf
            var = np.maximum((cs_x2[hi] - (cs_x2[lo] if lo >= 0 else 0.0)) / cf - mu * mu, 0.0)
            hz60[di, en] = (x[di, en] - mu[en]) / np.maximum(np.sqrt(var), 3e-4)[en]
    rk = np.full((m_len, k_dim), np.nan, dtype=np.float64)
    for di in range(m_len):
        if fl_av[di]:
            rk[di, v_mask] = pd.Series(sh5[di, v_mask]).rank(pct=True, method="average").to_numpy(float)
    return rk, hz60


def norm_tag(tag: str) -> str:
    t = str(tag).strip()
    if not t:
        return ""
    t = TAG_ALIASES.get(t, t)
    if t.endswith("概念") and len(t) >= 4 and t not in {"华为概念", "苹果概念", "小米概念", "AMD概念"}:
        tc = t[:-2]
        if tc in {"算力", "机器人", "储能", "氢能源", "物联网", "区块链", "元宇宙", "工业母机", "数字货币", "信创", "光刻胶", "稀土永磁"}:
            t = tc
    return "" if t in GENERIC_NOISE else t


def parse_fine_coarse(coarse_plate: str, primary_tag: str, composite_str: str) -> tuple[list[str], list[str]]:
    fine, coarse = [], []
    cp = norm_tag(coarse_plate)
    if cp:
        coarse.append(cp)
    pt = norm_tag(primary_tag)
    if pt:
        fine.append(pt)
    raw = re.split(r"[；;\n。，：:]", str(composite_str or ""), maxsplit=1)[0].strip()
    if len(raw) <= 45 and not re.search(r"\d{4}年|\d+月\d+日", raw):
        for part in raw.split("+"):
            part = part.strip()
            if not part or len(part) > 18:
                continue
            if "(" in part and part.endswith(")"):
                idx = part.index("(")
                outer = norm_tag(part[:idx])
                inner = norm_tag(part[idx + 1 : -1])
                if outer and outer not in coarse:
                    coarse.append(outer)
                if inner:
                    fine.append(inner)
                elif outer:
                    fine.append(outer)
            else:
                t = norm_tag(part)
                if t:
                    fine.append(t)
    fine = list(dict.fromkeys(fine))
    coarse = list(dict.fromkeys(coarse))
    if not fine and coarse:
        fine = list(coarse)
    return fine, coarse


def map_themes_to_us_sector(fine_themes: list[str], coarse_plates: list[str] | None = None) -> str:
    for pool in (fine_themes, coarse_plates or []):
        for tg in pool:
            for sec, kws in US_THEME_KW_RULES:
                if any(kw in tg for kw in kws):
                    return sec
    return ""


def _rd016_dedup_lhb(buy_df: pd.DataFrame, sell_df: pd.DataFrame, d_lo: str, d_hi: str) -> pd.DataFrame:
    b = buy_df.copy()
    b["side"] = "B"
    s = sell_df.copy()
    s["side"] = "S"
    raw = pd.concat([b, s], ignore_index=True)
    raw["date"] = raw["TRADE_DATE"].astype(str).str[:10]
    raw = raw[(raw["date"] > d_lo) & (raw["date"] <= d_hi)].copy()
    if raw.empty:
        return pd.DataFrame(columns=["date", "stock_code", "OPERATEDEPT_NAME", "BUY", "side"])
    raw["stock_code"] = raw["SECURITY_CODE"].astype(str).str.zfill(6)
    raw["is_three"] = raw["EXPLANATION"].astype(str).str.contains("三个交易日|3个交易日").astype(int)
    raw["dept_code"] = raw["OPERATEDEPT_CODE"].astype(str)
    for col in ("BUY", "SELL", "NET"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0.0)
    canon_tid = raw.groupby(["date", "stock_code", "is_three"], as_index=False)["TRADE_ID"].min()
    raw = raw.merge(canon_tid, on=["date", "stock_code", "is_three", "TRADE_ID"], how="inner")
    non_org = raw[raw["dept_code"] != "0"].drop_duplicates(["date", "stock_code", "is_three", "dept_code", "BUY", "SELL"])
    non_org = non_org.drop_duplicates(["date", "stock_code", "is_three", "dept_code"])
    org = raw[raw["dept_code"] == "0"].drop_duplicates(["date", "stock_code", "is_three", "side", "BUY", "SELL"])
    return pd.concat([non_org, org], ignore_index=True)


def load_lhb_t0_lhasa(dates_win: np.ndarray, codes: np.ndarray, cutoff: str, feed_status: dict) -> np.ndarray:
    """Build exact (T, N) t1o_lhb_t0_lhasa matrix <= cutoff with explicit lag/missing critical alert."""
    t_len, n_stk = len(dates_win), len(codes)
    mat = np.zeros((t_len, n_stk), dtype=np.float32)
    win_start = str(dates_win[0])
    d2i = {str(d): i for i, d in enumerate(dates_win)}
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    clean_max = ""
    live_max = ""
    frames: list[pd.DataFrame] = []

    if CLEAN_LHB_PARQ.exists():
        pf = pq.ParquetFile(CLEAN_LHB_PARQ)
        hi_clean = min(cutoff, LHB_CLEAN_CUTOFF)
        for batch in pf.iter_batches(batch_size=120_000, columns=["date", "stock_code", "OPERATEDEPT_NAME", "BUY"]):
            lb = batch.to_pandas()
            lb["dt"] = lb["date"].astype(str).str[:10]
            if not lb.empty:
                m_c = str(lb["dt"].max())
                if m_c > clean_max and m_c <= cutoff:
                    clean_max = m_c
            lb = lb[(lb["dt"] >= win_start) & (lb["dt"] <= hi_clean)].copy()
            if not lb.empty:
                lb["c6"] = lb["stock_code"].astype(str).str.zfill(6)
                frames.append(lb[["dt", "c6", "OPERATEDEPT_NAME", "BUY"]])
        del pf
        pa.default_memory_pool().release_unused()

    live_cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    if cutoff > LHB_CLEAN_CUTOFF and LHB_BUY_PARQ.exists() and LHB_SELL_PARQ.exists():
        b_chunks: list[pd.DataFrame] = []
        s_chunks: list[pd.DataFrame] = []
        for fp_l, dst_list in ((LHB_BUY_PARQ, b_chunks), (LHB_SELL_PARQ, s_chunks)):
            pf_l = pq.ParquetFile(fp_l)
            for batch in pf_l.iter_batches(batch_size=120_000, columns=live_cols):
                bdf = batch.to_pandas()
                ds_s = bdf["TRADE_DATE"].astype(str).str[:10]
                sub_ds = ds_s[ds_s <= cutoff]
                if not sub_ds.empty:
                    mx = str(sub_ds.max())
                    if mx > live_max:
                        live_max = mx
                bdf = bdf[(ds_s > max(LHB_CLEAN_CUTOFF, win_start)) & (ds_s <= cutoff)]
                if not bdf.empty:
                    dst_list.append(bdf)
            del pf_l
            pa.default_memory_pool().release_unused()
        b_df = pd.concat(b_chunks, ignore_index=True) if b_chunks else pd.DataFrame(columns=live_cols)
        s_df = pd.concat(s_chunks, ignore_index=True) if s_chunks else pd.DataFrame(columns=live_cols)
        ded = _rd016_dedup_lhb(b_df, s_df, max(LHB_CLEAN_CUTOFF, win_start), cutoff)
        del b_chunks, s_chunks, b_df, s_df
        if not ded.empty:
            ded = ded.rename(columns={"date": "dt", "stock_code": "c6"})
            frames.append(ded[["dt", "c6", "OPERATEDEPT_NAME", "BUY"]])

    if frames:
        all_lb = pd.concat(frames, ignore_index=True)
        op = all_lb["OPERATEDEPT_NAME"].astype(str)
        buy_v = pd.to_numeric(all_lb["BUY"], errors="coerce").fillna(0.0)
        all_lb["lhasa_b"] = op.str.contains(RE_LHASA, na=False).astype(np.float64) * buy_v
        all_lb["buy_tot"] = buy_v
        grp = all_lb.groupby(["c6", "dt"], as_index=False).agg(lhasa_b=("lhasa_b", "sum"), buy_tot=("buy_tot", "sum"))
        for r in grp.itertuples(index=False):
            ti = d2i.get(str(r.dt), -1)
            j = c2j.get(str(r.c6), -1)
            if ti >= 0 and j >= 0:
                mat[ti, j] = np.float32(float(r.lhasa_b) / max(float(r.buy_tot), 1.0))
        del all_lb, op, buy_v, grp
    del frames
    import gc as _gc
    _gc.collect()

    max_eff = live_max if cutoff > LHB_CLEAN_CUTOFF else clean_max
    crit = False
    st = "OK"
    if not CLEAN_LHB_PARQ.exists():
        crit = True
        st = "ERR_MISSING_CLEAN_LHB"
    elif cutoff > LHB_CLEAN_CUTOFF:
        if not LHB_BUY_PARQ.exists() or not LHB_SELL_PARQ.exists():
            crit = True
            st = "ERR_MISSING_LIVE_LHB"
        elif not live_max or live_max < cutoff:
            crit = True
            st = f"ERR_LHB_LAGGED (max={live_max}, expected={cutoff})"
    elif not clean_max or clean_max < cutoff:
        crit = True
        st = f"ERR_CLEAN_LHB_LAGGED (max={clean_max}, expected={cutoff})"

    feed_status["lhb_t0_lhasa"] = {
        "status": st,
        "max_date": max_eff,
        "expected": cutoff,
        "critical": crit,
    }
    return mat


def load_s4_kpl_zt_promo2(dates_win: np.ndarray, codes: np.ndarray, cutoff: str, feed_status: dict) -> dict[str, Any]:
    """Load exact KPL + ZT micro-tape context <= cutoff for S4 thm_cs_same_theme_promo2 & us_sec."""
    t_len = len(dates_win)
    d2i = {str(d): i for i, d in enumerate(dates_win)}
    c_set = {str(c).zfill(6) for c in codes}
    win_start = str(dates_win[0])

    kpl_day_fc: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    pre_dts: set[str] = set()
    kpl_max = ""
    if KPL_MERGED.exists():
        with open(KPL_MERGED, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                o = json.loads(ln)
                dt = str(o.get("date", ""))[:10]
                if dt < "2020-06-01" or dt > cutoff:
                    continue
                if dt > kpl_max:
                    kpl_max = dt
                if dt < win_start:
                    pre_dts.add(dt)
                for p in o.get("plates", []):
                    pl = str(p.get("plate", "")).strip()
                    for st in p.get("stocks", []):
                        if not st or not st[0]:
                            continue
                        c6 = str(st[0]).zfill(6)
                        if c6 not in c_set:
                            continue
                        r2 = str(st[2]) if len(st) > 2 else ""
                        r3 = str(st[3]) if len(st) > 3 else ""
                        fn, co = parse_fine_coarse(pl, r2, r3)
                        if fn or co:
                            p_fn, p_co = kpl_day_fc.get((dt, c6), ([], []))
                            kpl_day_fc[(dt, c6)] = (list(dict.fromkeys(p_fn + fn)), list(dict.fromkeys(p_co + co)))

    zt_df = pd.DataFrame()
    zt_max = ""
    if ZT_DB.exists():
        con_zt = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
        zt_df = pd.read_sql_query(
            "SELECT trade_date, sec_code, sec_name, board_count, plate_name, reason_desc "
            "FROM zt_micro_tape WHERE trade_date >= '2020-08-24' AND trade_date <= ?",
            con_zt, params=(cutoff,),
        )
        con_zt.close()
        if not zt_df.empty:
            zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
            zt_df["dt"] = zt_df["trade_date"].astype(str).str[:10]
            zt_max = str(zt_df["dt"].max())
            zt_df = zt_df[zt_df["c6"].isin(c_set)].copy()
            zt_df = zt_df[~zt_df["sec_name"].fillna("").astype(str).str.contains("ST|退", regex=True)].reset_index(drop=True)
            for dt_s in zt_df["dt"].unique():
                if str(dt_s) < win_start:
                    pre_dts.add(str(dt_s))

    pre_sorted = sorted(pre_dts)
    n_pre = len(pre_sorted)
    pre_d2i = {d: i - n_pre for i, d in enumerate(pre_sorted)}  # Strictly < 0 for pre-window dates

    def _ord_ti(dt_s: str) -> int | None:
        if dt_s in d2i:
            return d2i[dt_s]
        return pre_d2i.get(dt_s)

    stock_fc_events: dict[str, list[tuple[int, list[str], list[str]]]] = defaultdict(list)
    seen_fc_day: set[tuple[int, str]] = set()
    theme_promo2: list[Counter[str]] = [Counter() for _ in range(t_len)]

    if not zt_df.empty:
        for r in zt_df.itertuples(index=False):
            ti_ord = _ord_ti(str(r.dt))
            if ti_ord is None:
                continue
            fn, co = kpl_day_fc.get((str(r.dt), str(r.c6)), ([], []))
            if not fn and not co:
                fn, co = parse_fine_coarse(str(r.plate_name or ""), "", str(r.reason_desc or ""))
            bc = 1 if pd.isna(r.board_count) else int(r.board_count)
            if fn or co:
                stock_fc_events[str(r.c6)].append((ti_ord, fn, co))
                seen_fc_day.add((ti_ord, str(r.c6)))
            if ti_ord >= 0 and bc >= 2:
                for f in fn:
                    theme_promo2[ti_ord][f] += 1

    for (dt_s, c6), (fn, co) in kpl_day_fc.items():
        ti_ord = _ord_ti(dt_s)
        if ti_ord is not None and (ti_ord, c6) not in seen_fc_day:
            stock_fc_events[c6].append((ti_ord, fn, co))
    for c6 in stock_fc_events:
        stock_fc_events[c6].sort(key=lambda x: x[0])
    del zt_df, kpl_day_fc, seen_fc_day
    import gc as _gc
    _gc.collect()

    cb_fallback: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if CB_PIT.exists():
        cb = pd.read_parquet(CB_PIT, columns=["record_type", "pit_avail_date", "code", "item_name"])
        cb = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (cb["pit_avail_date"].astype(str).str[:10] <= cutoff)]
        for r in cb.itertuples(index=False):
            c6 = str(r.code).zfill(6)
            it = norm_tag(str(r.item_name or ""))
            if c6 in c_set and it and len(it) <= 18:
                cb_fallback[c6].append((str(r.pit_avail_date)[:10], it))
        for c6 in cb_fallback:
            cb_fallback[c6].sort(key=lambda x: x[0])

    crit = False
    st = "OK"
    if not KPL_MERGED.exists() or not ZT_DB.exists():
        crit = True
        st = "ERR_MISSING_KPL_OR_ZT"
    elif not kpl_max or kpl_max < cutoff or not zt_max or zt_max < cutoff:
        crit = True
        st = f"ERR_KPL_ZT_LAGGED (kpl={kpl_max}, zt={zt_max}, expected={cutoff})"
    feed_status["kpl_zt_theme"] = {
        "status": st,
        "kpl_max": kpl_max,
        "zt_max": zt_max,
        "expected": cutoff,
        "critical": crit,
    }
    return {
        "stock_fc_events": dict(stock_fc_events),
        "cb_fallback": dict(cb_fallback),
        "theme_promo2": theme_promo2,
    }


def resolve_fc_themes(c6: str, t0_idx: int, t0_dt: str, kpl_ctx: dict[str, Any]) -> tuple[list[str], list[str]]:
    evs = kpl_ctx["stock_fc_events"].get(c6, [])
    prior = [x for x in evs if x[0] <= t0_idx]
    if prior:
        rec = [x for x in prior if x[0] >= t0_idx - 20]
        use = rec[-3:] if rec else prior[-2:]
        fn = list(dict.fromkeys(t for x in use for t in x[1]))
        co = list(dict.fromkeys(t for x in use for t in x[2]))
        if fn:
            return fn, co
    cb = [it for dt_s, it in kpl_ctx["cb_fallback"].get(c6, []) if dt_s <= t0_dt]
    return list(dict.fromkeys(cb[-5:])), []


def _fetch_yf_cli_history(ticker: str, period: str = "1mo") -> list[tuple[str, float]]:
    """Fetch US ticker adj_close via CLI `yf history` (never import yfinance in Python, D12)."""
    try:
        res = subprocess.run(["yf", "history", ticker, "--period", period], capture_output=True, text=True, timeout=15)
        if res.returncode != 0 or not res.stdout:
            return []
        pts: list[tuple[str, float]] = []
        for ln in res.stdout.splitlines():
            m = re.match(r"^\s*(\d{4}-\d{2}-\d{2})\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", ln)
            if m:
                pts.append((m.group(1), float(m.group(5))))
        return pts
    except Exception:
        return []


def load_us_s4_thermometer_ctx(
    cutoff: str,
    win_start: str = "2024-01-01",
    allow_live_fetch: bool = False,
) -> dict[str, Any]:
    """Load 9 US sector baskets & 7 S4 US chains (1d return) <= cutoff with optional yf CLI refresh."""
    all_tks = sorted({t for tks in US_SECTOR_BASKETS.values() for t in tks} | {t for tks in US_CHAINS_S4_THM.values() for t in tks})
    min_d = (datetime.strptime(win_start, "%Y-%m-%d") - timedelta(days=45)).strftime("%Y-%m-%d")
    chunks: list[pd.DataFrame] = []
    if US_ALL_PARQ.exists():
        import pyarrow.compute as pc

        pf = pq.ParquetFile(US_ALL_PARQ)
        tk_pa = pa.array(all_tks)
        ts_lo = pa.scalar(pd.Timestamp(min_d), type=pa.timestamp("ns"))
        ts_hi = pa.scalar(pd.Timestamp(cutoff), type=pa.timestamp("ns"))
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close"]):
            sub_b = batch.filter(pc.and_(pc.is_in(batch["ticker"], value_set=tk_pa), pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi))))
            if sub_b.num_rows == 0:
                continue
            bdf = sub_b.to_pandas()
            bdf["dt"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
            chunks.append(bdf[["dt", "ticker", "adj_close"]])
        del pf
        pa.default_memory_pool().release_unused()

    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["dt", "ticker", "adj_close"])
    max_us = str(df["dt"].max()) if not df.empty else ""
    cut_dt = datetime.strptime(cutoff, "%Y-%m-%d")

    if allow_live_fetch and cutoff > "2026-11-27" and (not max_us or max_us < cutoff):
        cached = json.loads(US_THM_DELTA_JSON.read_text(encoding="utf-8")) if US_THM_DELTA_JSON.exists() else {}
        extra_rows: list[dict[str, Any]] = []
        need_min = (cut_dt - timedelta(days=3)).strftime("%Y-%m-%d")
        for tk in all_tks:
            pts = cached.get(tk)
            if not pts or max(d for d, _ in pts) < need_min:
                fetched = _fetch_yf_cli_history(tk, period="1mo")
                if fetched:
                    cached[tk] = fetched
                    pts = fetched
            for ds, cl in (pts or []):
                if min_d <= ds <= cutoff:
                    extra_rows.append({"dt": ds, "ticker": tk, "adj_close": cl})
        if cached:
            LIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            US_THM_DELTA_JSON.write_text(json.dumps(cached), encoding="utf-8")
        if extra_rows:
            df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    df = df.sort_values(["ticker", "dt"]).drop_duplicates(["ticker", "dt"], keep="last").reset_index(drop=True)
    df["r1"] = df.groupby("ticker", sort=False)["adj_close"].pct_change(1)
    us_dates = sorted(df["dt"].astype(str).unique().tolist()) if not df.empty else []

    sec_daily: dict[str, dict[str, float]] = {}
    for sec, tks in US_SECTOR_BASKETS.items():
        grp = df[df["ticker"].isin(tks)].groupby("dt", sort=True)["r1"].mean()
        sec_daily[sec] = {str(d): float(v) for d, v in grp.items() if pd.notna(v)}

    s4_daily: dict[int, dict[str, float]] = {}
    for cid, tks in US_CHAINS_S4_THM.items():
        grp = df[df["ticker"].isin(tks)].groupby("dt", sort=True)["r1"].mean()
        s4_daily[cid] = {str(d): float(v) for d, v in grp.items() if pd.notna(v)}

    return {
        "us_dates": us_dates,
        "sec_daily": sec_daily,
        "s4_daily": s4_daily,
        "max_us_date": us_dates[-1] if us_dates else "",
    }


def query_us_s4_t1o(us_ctx: dict[str, Any], sec_name: str, s4_cid: int, a_date: str) -> tuple[float, float, str, float, float]:
    """Return (v_eff1, drop3, us_dt, sec_1d, s4_1d) strictly for us_date < a_date (<= 5 cal days)."""
    us_dates = us_ctx.get("us_dates") or []
    idx = bisect.bisect_left(us_dates, a_date) - 1
    if idx < 0:
        return np.nan, 0.0, "", np.nan, np.nan
    u_dt = str(us_dates[idx])
    if (pd.Timestamp(a_date) - pd.Timestamp(u_dt)).days > 5:
        return np.nan, 0.0, u_dt, np.nan, np.nan
    v1 = us_ctx["sec_daily"].get(sec_name, {}).get(u_dt, np.nan) if sec_name else np.nan
    c1 = us_ctx["s4_daily"].get(int(s4_cid), {}).get(u_dt, np.nan) if int(s4_cid) >= 0 else np.nan
    v_eff1 = float(v1) if np.isfinite(v1) else (float(c1) if np.isfinite(c1) else 0.0)
    drop3 = float((np.isfinite(v1) and float(v1) < -0.03) or (np.isfinite(c1) and float(c1) < -0.03))
    return v_eff1, drop3, u_dt, float(v1) if np.isfinite(v1) else np.nan, float(c1) if np.isfinite(c1) else np.nan


def score_s4_stage2b_eod_terms(d2_hr30_t: float, d4_sw2_r20: float, thm_promo2: float, thm_news_minus_px: float) -> tuple[float, dict[str, float]]:
    t_hr30 = eval_pwl_scalar(d2_hr30_t, [1.45, 1.72, 1.88], [-1.3, -0.4, 0.4], 1.7)
    t_r20 = eval_pwl_scalar(d4_sw2_r20, [-0.05, 0.06, 0.18], [0.3, 0.0, -1.1], 0.05)
    t_pr2 = eval_pwl_scalar(thm_promo2, [0.0, 1.0], [-0.2, 1.1], 0.0)
    t_nmp = eval_pwl_scalar(thm_news_minus_px, [-0.10, 0.12, 0.35], [0.2, 0.0, -1.0], 0.0)
    return (t_hr30 + t_r20 + t_pr2 + t_nmp), {
        "d2_hr30_t_adj": round(t_hr30, 4),
        "d4_sw2_r20_adj": round(t_r20, 4),
        "thm_cs_same_theme_promo2_adj": round(t_pr2, 4),
        "thm_m2_sw2_news_minus_px_adj": round(t_nmp, 4),
    }


def score_s4_stage2b_t1o_terms(t1o_m4_mkt_yizi: float, t1o_us_drop_x_low_open: float, t1o_us_1d_ret: float) -> tuple[float, dict[str, float]]:
    t_yizi = eval_pwl_scalar(t1o_m4_mkt_yizi, [8.0, 16.0, 24.0], [0.15, -0.5, -1.6], 8.0)
    t_udrp = (1.0 if (np.isfinite(t1o_us_drop_x_low_open) and float(t1o_us_drop_x_low_open) > 0.5) else 0.0) * 1.2
    t_us1 = eval_pwl_scalar(t1o_us_1d_ret, [-0.025, 0.0, 0.03], [-0.5, 0.1, 0.5], 0.0)
    return (t_yizi + t_udrp + t_us1), {
        "t1o_m4_mkt_yizi_adj": round(t_yizi, 4),
        "t1o_us_drop_x_low_open_adj": round(t_udrp, 4),
        "t1o_us_1d_ret_adj": round(t_us1, 4),
    }
