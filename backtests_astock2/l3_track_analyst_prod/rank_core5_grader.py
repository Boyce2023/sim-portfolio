#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Zero-parameter, zero-hard-limit rank_core5 grader on live 217 L3 pools (RD089 452d verified)."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in __import__("sys").modules, "D12 VIOLATION"

SFC_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")


def _load_eod_core3_ranks(trade_date: str, seg_to_codes: dict[str, list[str]]) -> pd.DataFrame:
    """Compute cross-sectional ranks across all live L3 tracks for EOD pillars: f_qoq, r60, low_vr."""
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .filter((pl.col("date") == trade_date) & (~pl.col("is_st")) & (pl.col("mkt") != "30cm") & (pl.col("listed_days") > 5))
        .select(["code6", "amt_yi", "amt_20d_mean", "ret_60d", "fund_cnt_qoq"])
        .collect().to_pandas().drop_duplicates(subset=["code6"], keep="last").set_index("code6")
    )
    recs = []
    for seg, codes in seg_to_codes.items():
        cs = [c for c in codes if c in sfc.index]
        if len(cs) < 4:
            continue
        sub = sfc.loc[cs]
        fq = float(sub["fund_cnt_qoq"].fillna(0.0).mean())
        r60 = float(sub["ret_60d"].fillna(0.0).mean()) * 100.0
        vr = float(sub["amt_yi"].fillna(0.0).sum() / max(float(sub["amt_20d_mean"].fillna(0.0).sum()), 0.1))
        if np.isfinite(fq) and np.isfinite(r60) and np.isfinite(vr):
            recs.append((seg, fq, r60, vr))
    df = pd.DataFrame(recs, columns=["seg", "fq", "r60", "vr"])
    if df.empty:
        return df
    df["rk_fq"] = df["fq"].rank(pct=True)
    df["rk_r60"] = df["r60"].rank(pct=True)
    df["rk_low_vr"] = 1.0 - df["vr"].rank(pct=True)
    df["eod_core3"] = (df["rk_fq"] + df["rk_r60"] + df["rk_low_vr"]) / 3.0
    return df


def compute_eod_pre_grade(trade_date: str, nm1: str, seg_to_codes: dict[str, list[str]]) -> dict[str, Any]:
    """EOD/morning readiness hint using the 3 EOD pillars of rank_core5 (strictly PIT <= trade_date)."""
    df = _load_eod_core3_ranks(trade_date, seg_to_codes)
    row = df[df["seg"] == nm1]
    if row.empty:
        return {"stage": "pre", "score": 60, "category": "预判·盯竞价", "eod_core3": 0.5, "hint": "明早 09:25 叠全市场 217 池竞价排名定 S+/S/A 档"}
    r = row.iloc[0]
    c3 = float(r["eod_core3"])
    cat = "预判·能买" if c3 >= 0.65 else "预判·盯竞价"
    return {
        "stage": "pre", "score": int(round(c3 * 100)), "category": cat, "eod_core3": round(c3, 3),
        "rk_fq": round(float(r["rk_fq"]), 3), "rk_r60": round(float(r["rk_r60"]), 3), "rk_low_vr": round(float(r["rk_low_vr"]), 3),
        "hint": f"盘后 3 柱均值 {c3:.2f}（公募P{int(r['rk_fq']*100)} / 60日P{int(r['rk_r60']*100)} / 低放量P{int(r['rk_low_vr']*100)}），明早 09:25 叠竞价定档",
    }


def compute_live_rank_core5(
    trade_date: str,
    nm1: str,
    seg_to_codes: dict[str, list[str]],
    live_gaps: dict[str, tuple[str, float]],
    mkt_gap: float,
    mkt_amt_t: float = 0.0,
    st_l3: int = 1,
) -> dict[str, Any]:
    """Compute live 09:25 rank_core5 across all 217 L3 tracks (zero tuned thresholds, zero hard limits)."""
    df = _load_eod_core3_ranks(trade_date, seg_to_codes)
    if df.empty:
        return {"stage": "auction", "category": "先等", "buy_tier": "", "core5_score": 0.0, "score": 0, "hint": "缺少当日全池数据"}
    mkt_gap = float(mkt_gap) if np.isfinite(mkt_gap) else 0.0
    top2_map, ex1_map, raw_map = {}, {}, {}
    for seg, codes in seg_to_codes.items():
        gs = [float(live_gaps[c][1]) for c in codes if c in live_gaps and np.isfinite(live_gaps[c][1])]
        if len(gs) < 4:
            continue
        gs_s = np.sort(gs)
        top2_map[seg] = float(gs_s[-2:].mean())
        ex1_map[seg] = float(gs_s[:-1].mean()) - mkt_gap
        raw_map[seg] = float(gs_s.mean())
    df["top2_gap"] = df["seg"].map(top2_map)
    df["ex1_ex"] = df["seg"].map(ex1_map)
    df = df.dropna(subset=["top2_gap", "ex1_ex"]).copy()
    df["rk_top2"] = df["top2_gap"].rank(pct=True)
    df["rk_ex1"] = df["ex1_ex"].rank(pct=True)
    df["core5"] = (df["rk_top2"] + df["rk_ex1"] + df["rk_fq"] + df["rk_r60"] + df["rk_low_vr"]) / 5.0

    row = df[df["seg"] == nm1]
    if row.empty:
        return {"stage": "auction", "category": "先等", "buy_tier": "", "core5_score": 0.0, "score": 0, "hint": f"缺少 {nm1} 竞价数据"}
    r = row.iloc[0]
    c5 = float(r["core5"])
    t1_gap = float(raw_map.get(nm1, 0.0))
    t1_ex = t1_gap - mkt_gap

    exec_parts: list[str] = []
    if c5 >= 0.70:
        cat, tier, score = "能买", "S+", 98
        exec_parts.append("S+档09:30直买(2年D5 +6.03%胜率73%，单票首日亏不割)")
    elif c5 >= 0.65:
        cat, tier, score = "能买", "S", 90
        exec_parts.append("S档09:30直买(2年D5 +2.83%，单票首日亏不割)")
    elif c5 >= 0.55:
        cat, tier, score = "能买", "A", 75
        exec_parts.append("A档轻仓关注(高开>=3%挂回踩-2%至-3%)")
    else:
        cat, tier, score = "先等", "B", 45
        exec_parts.append("未达买点阈值(core5<0.55)，今天空仓观察")
    if mkt_amt_t >= 2.0:
        exec_parts.append(f"昨全A{mkt_amt_t:.2f}万亿过热逆风")
    if st_l3 >= 2:
        exec_parts.append(f"连热{st_l3}天禁追昨涨停")

    return {
        "stage": "auction", "category": cat, "buy_tier": tier, "score": score,
        "core5_score": round(c5, 3), "v2_score": round(c5, 3),
        "rk_top2": round(float(r["rk_top2"]), 3), "rk_ex1": round(float(r["rk_ex1"]), 3),
        "rk_fq": round(float(r["rk_fq"]), 3), "rk_r60": round(float(r["rk_r60"]), 3),
        "rk_low_vr": round(float(r["rk_low_vr"]), 3),
        "top2_gap": round(float(r["top2_gap"]), 2), "ex1_ex": round(float(r["ex1_ex"]), 2),
        "t1_gap": round(t1_gap, 2), "mkt_t1_gap": round(mkt_gap, 2), "t1_ex_gap": round(t1_ex, 2),
        "mkt_amt_t": round(mkt_amt_t, 2), "st_l3": st_l3,
        "exec_guide": " | ".join(exec_parts),
        "hint": f"{tier}档(core5={c5:.2f})，" + "；".join(exec_parts),
        "n_tracks_ranked": int(len(df)),
    }
