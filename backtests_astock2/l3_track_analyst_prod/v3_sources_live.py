#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Production V3 live metrics loader: strict-PIT flow/chip, US overnight chain, and IR Q&A."""
from __future__ import annotations
import re, sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in __import__("sys").modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
SFC_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
US_PQ = DATA_DIR / "us_price_db/all_daily.parquet"
IR_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"

STALE_FLASH_RE = re.compile(r"(?:美元定存|美联储观察|降息25个基点的概率|加息25个基点的概率|联邦基金利率目标区间)")

US_L1_MAP: dict[str, list[str]] = {
    "海外AI算力与光模块": ["NVDA", "AVGO", "ANET", "COHR", "LITE", "TSM"],
    "国产算力与华为昇腾": ["NVDA", "AMD", "TSM", "SMCI"],
    "半导体设备材料与先进封装": ["ASML", "AMAT", "LRCX", "KLAC", "TSM"],
    "存储芯片与国产IC": ["MU", "WDC", "NVDA", "AMD"],
    "DeepSeek与AI大模型应用": ["MSFT", "GOOGL", "META", "PLTR", "APP"],
    "消费电子果链与AI端侧": ["AAPL", "QCOM", "AVGO"],
    "量子计算与网络安全": ["CRWD", "PANW", "IONQ", "MSFT"],
    "人形机器人与具身智能": ["TSLA", "NVDA", "ISRG"],
    "商业航天与卫星互联网": ["RKLB", "ASTS", "LMT", "RTX"],
    "低空经济与eVTOL": ["JOBY", "ACHR", "TSLA"],
    "固态电池与锂电材料": ["TSLA", "ALB", "SQM"],
    "光伏与风电": ["FSLR", "ENPH", "GEV"],
    "储能与电网出海": ["VRT", "ETN", "GEV", "PWR", "CEG"],
    "可控核聚变与核电": ["CEG", "VST", "CCJ", "OKLO"],
    "创新药与CXO": ["LLY", "NVO", "AMGN", "TMO", "DHR"],
    "AI医疗医疗器械与脑机接口": ["ISRG", "TMO", "DHR", "UNH"],
    "黄金与白银贵金属": ["NEM", "GOLD", "SLV", "GLD"],
    "铜铝工业金属": ["FCX", "SCCO", "AA"],
    "稀土永磁与战略小金属": ["MP", "FCX", "ALB"],
    "煤炭油气与能源开采": ["XOM", "CVX", "COP", "SLB"],
    "军工装备": ["LMT", "RTX", "NOC", "GD"],
    "汽车整车与智能驾驶": ["TSLA", "GM", "F"],
}


def load_us_chain_snapshot(as_of_date: str) -> tuple[dict[str, tuple[float, float]], str]:
    """Return (l1 -> (us_r1_pct, us_r5_pct), summary_line) strictly <= as_of_date."""
    if not US_PQ.exists():
        return {}, ""
    need = sorted({t for ts in US_L1_MAP.values() for t in ts})
    lo = (pd.Timestamp(as_of_date) - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    df = (
        pl.scan_parquet(US_PQ)
        .filter((pl.col("ticker").is_in(need)) & (pl.col("date").cast(pl.String) >= lo) & (pl.col("date").cast(pl.String) <= as_of_date))
        .select(["ticker", "date", "close"]).collect().to_pandas()
    )
    tk_ret: dict[str, tuple[float, float]] = {}
    for tk, g in df.sort_values("date").groupby("ticker"):
        cl = g["close"].to_numpy(dtype=float)
        if len(cl) >= 6 and cl[-2] > 0 and cl[-6] > 0:
            tk_ret[str(tk)] = ((cl[-1] / cl[-2] - 1.0) * 100.0, (cl[-1] / cl[-6] - 1.0) * 100.0)
    l1_ret: dict[str, tuple[float, float]] = {}
    for l1, tks in US_L1_MAP.items():
        vals = [tk_ret[t] for t in tks if t in tk_ret]
        if vals:
            l1_ret[l1] = (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])))
    segs = []
    for lbl, l1_nm in (
        ("AI光模块", "海外AI算力与光模块"), ("半导体", "半导体设备材料与先进封装"),
        ("电网核电", "储能与电网出海"), ("机器人", "人形机器人与具身智能"),
        ("创新药", "创新药与CXO"), ("贵金属", "黄金与白银贵金属"), ("铜铝稀土", "铜铝工业金属"), ("油气", "煤炭油气与能源开采"),
    ):
        if l1_nm in l1_ret:
            r1, r5 = l1_ret[l1_nm]
            segs.append(f"{lbl}(1日{r1:+.1f}%/5日{r5:+.1f}%)")
    return l1_ret, " | ".join(segs)


def load_v3_track_extras(trade_date: str, l3_map: dict[str, dict[str, Any]], code_to_l3: dict[str, list[str]], us_date: str) -> tuple[dict[str, str], str]:
    """Compute live V3 extra columns per L3 ID strictly PIT on trade_date."""
    lo_25 = (pd.Timestamp(trade_date) - pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    mkt = (
        pl.scan_parquet(SFC_PQ).select(["date", "amt_yi"])
        .filter((pl.col("date") >= lo_25) & (pl.col("date") <= trade_date))
        .group_by("date").agg(pl.col("amt_yi").sum().alias("mkt_amt")).sort("date").collect().to_pandas()
    )
    mkt_vr = float(mkt["mkt_amt"].iloc[-1] / max(mkt["mkt_amt"].iloc[-21:-1].mean(), 1.0)) if len(mkt) >= 12 else 1.0
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .filter((pl.col("date") == trade_date) & (~pl.col("is_st")) & (pl.col("mkt") != "30cm") & (pl.col("listed_days") > 5))
        .select(["code6", "ret", "ret_20d", "amt_yi", "amt_20d_mean", "float_mv_yi", "lhb_lasa_buy_pct", "rzjme_yi"])
        .collect().to_pandas().drop_duplicates(subset=["code6"], keep="last").set_index("code6")
    )
    ir_cnt: dict[str, int] = defaultdict(int)
    if IR_DB.exists():
        lo_ir = (pd.Timestamp(trade_date) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
        con = sqlite3.connect(f"file:{IR_DB}?mode=ro", uri=True)
        for sc, in con.execute("SELECT sec_code FROM ir_qa WHERE substr(trade_date_avail,1,10) >= ? AND substr(trade_date_avail,1,10) <= ?", (lo_ir, trade_date)).fetchall():
            for lid in code_to_l3.get(str(sc).zfill(6), []):
                ir_cnt[lid] += 1
        con.close()
    us_l1, us_line = load_us_chain_snapshot(us_date)
    extras: dict[str, str] = {}
    for lid, info in l3_map.items():
        cs = [c for c in info["codes"] if c in sfc.index]
        if not cs:
            continue
        sub = sfc.loc[cs]
        vr = float(sub["amt_yi"].fillna(0.0).sum() / max(float(sub["amt_20d_mean"].fillna(0.0).sum()), 0.1))
        rel_vr = vr / max(mkt_vr, 0.2) if np.isfinite(vr) else 1.0
        t0_std = float(np.std(sub["ret"].fillna(0.0).to_numpy() * 100.0, ddof=0))
        r20 = float(sub["ret_20d"].fillna(0.0).mean() * 100.0)
        fmv = float(sub["float_mv_yi"].fillna(0.0).sum())
        rz_bps = float(sub["rzjme_yi"].fillna(0.0).sum() / max(fmv, 1.0) * 1e4)
        lasa = float(sub["lhb_lasa_buy_pct"].fillna(0.0).mean())
        us5 = float(us_l1.get(info["l1"], (0.0, 0.0))[1])
        rel_vr, t0_std, r20, rz_bps, lasa, us5 = (v if np.isfinite(v) else 0.0 for v in (rel_vr, t0_std, r20, rz_bps, lasa, us5))
        extras[lid] = f"rel_vr={rel_vr:.2f}x|std={t0_std:.1f}|r20={r20:+.0f}%|rz={rz_bps:+.0f}bp|lasa={lasa:.0f}%|us5d={us5:+.1f}%|ir10={ir_cnt.get(lid, 0)}"
    return extras, us_line
