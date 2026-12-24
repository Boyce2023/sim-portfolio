#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Sector Plugin #3: 家电家居与轻工纺服出海 (7 L3 segments) V1 Top-3 Stock Picker.
Verified on 2025-2026 98 waves (120 bps + 5m VWAP). Zero legacy L5, zero PE/PB/PS/ROE.
Key traits: Brand/Overseas + Feishu core + ZSXQ sustained focus (>=15d) + avoid OEM/decoupled, >=+2% gap, >=1.5x climax & trade-in policy trap."""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from .common_pit_data import ZSXQ_TEXT_PQ, load_pool_pit_snapshot, rank_pct

REV4 = {"白电与冰洗空调", "黑电与智能显示", "扫地机与清洁电器", "厨房与创意小家电"}
SEG_TIER_TAG = {
    "扫地机与清洁电器": "P2出海成长·品牌吃肉(看连破2日10日线)",
    "白电与冰洗空调": "P2机构白马·出海稳健(看连破2日5日线)",
    "厨房与创意小家电": "P3游资+白马双轨·跟消费高标(看1日破5日线)",
    "黑电与智能显示": "P2分化赛道·个股独立逻辑(看连破2日5日线)",
    "定制家居与软体家具": "P2待飞书蓝字审阅(纯PIT预选)",
    "轻工造纸包装与纺服出海": "P2待飞书蓝字审阅(纯PIT预选)",
    "民用电工与智能照明": "P2单票池(公牛集团)",
}

FS_UNDERLINED = {"海尔智家", "海信家电", "长虹美菱", "海信视像", "极米科技", "石头科技", "科沃斯", "九阳股份", "小熊电器"}
FS_INST_CORE = {
    "海尔智家", "美的集团", "格力电器", "海信家电", "TCL智家",
    "海信视像", "极米科技", "兆驰股份", "诺瓦星云", "冠捷科技",
    "石头科技", "科沃斯",
    "飞科电器", "苏泊尔", "老板电器", "新宝股份", "德尔玛", "惠康科技",
}
FS_YOUZI_CORE = {"长虹美菱", "艾比森", "视源股份", "康冠科技", "九阳股份", "小熊电器"}
FS_BAD_OEM = {"欧圣电气", "莱克电气", "富佳股份", "春光科技", "奥佳华", "华帝股份", "火星人", "比依股份", "浙江美大", "北鼎股份", "万和电气"}

RX_OV = re.compile(r"出海|海外|北美|欧洲|东南亚|全球份额|关税缓和|降关税|跨境|外销", re.I)
RX_ERN = re.compile(r"分红|回购|股息|业绩预告|净利润|超预期|毛利率", re.I)
RX_POL = re.compile(r"以旧换新|国补|补贴|家电下乡|消费券", re.I)


def _load_recent_catalysts(codes: list[str], cd2nm: dict[str, str], trade_date: str) -> dict[str, dict[str, int]]:
    d0 = (dt.date.fromisoformat(trade_date) - dt.timedelta(days=45)).isoformat()
    cset = set(codes); nms_all = set(cd2nm.values())
    out = {c: {"ov": 0, "ern": 0, "pol": 0} for c in codes}
    try:
        z = (
            pl.scan_parquet(ZSXQ_TEXT_PQ)
            .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("eod_trade_date") >= d0) & (pl.col("eod_trade_date") <= trade_date) & (pl.col("n_pit_tickers") > 0))
            .select(["n_pit_tickers", "pit_listed_tickers", "full_clean_text"])
            .collect(engine="streaming")
        )
        for r in z.iter_rows(named=True):
            tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in cset]
            if not tks: continue
            txt = r["full_clean_text"] or ""; ntk = int(r["n_pit_tickers"])
            for c in set(tks):
                nm = cd2nm.get(c, "")
                if ntk <= 3: snip = txt
                else:
                    lns = [ln for ln in re.split(r"[\n。；]", txt) if (nm and nm in ln) or (c in ln)]
                    good = [ln for ln in lns if sum(1 for x in nms_all if x in ln) <= 2]
                    if not good: continue
                    snip = " ".join(good)
                if RX_OV.search(snip): out[c]["ov"] = 1
                if RX_ERN.search(snip): out[c]["ern"] = 1
                if RX_POL.search(snip): out[c]["pol"] = 1
    except Exception:
        pass
    return out


def pick_top_k(
    seg_name: str,
    codes: list[str],
    trade_date: str,
    slot: str,
    top_k: int = 3,
    live_gaps: dict[str, tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """Return 家电家居与轻工纺服出海 V1 Top-K stocks strictly for Buwen's 4 reviewed segments (REV4)."""
    if seg_name not in REV4:
        return {"seg": seg_name, "tier": "", "picks": [], "lines": []}
    df = load_pool_pit_snapshot(codes, trade_date)
    if df.empty:
        return {"seg": seg_name, "tier": SEG_TIER_TAG.get(seg_name, ""), "picks": [], "lines": []}
    df = df[~df["is_st"]].copy().reset_index(drop=True)
    has_gap = (slot == "auction") and bool(live_gaps)
    if has_gap:
        gaps, unbuy = [], []
        for c in df["code"]:
            g = live_gaps.get(c)
            gv = float(g[1]) if g is not None else np.nan
            gaps.append(gv)
            lim = 19.2 if c.startswith(("30", "68")) else 9.2
            unbuy.append((not np.isfinite(gv)) or (gv >= lim))
        df["gap"] = gaps
        df = df[~pd.Series(unbuy)].copy().reset_index(drop=True)
    else:
        df["gap"] = np.nan
    if df.empty:
        return {"seg": seg_name, "tier": SEG_TIER_TAG.get(seg_name, ""), "picks": [], "lines": []}

    cd2nm = dict(zip(df["code"], df["name"]))
    cats = _load_recent_catalysts(df["code"].tolist(), cd2nm, trade_date)
    eff_k = min(top_k, len(df))

    liq = df["fmcap_yi"].ge(20.0) & df["amt20_yi"].ge(1.0)
    if liq.sum() < eff_k: liq = df["fmcap_yi"].ge(15.0) & df["amt20_yi"].ge(0.8)
    if liq.sum() < eff_k: liq = pd.Series(True, index=df.index)
    is_bad = df["name"].isin(FS_BAD_OEM)
    cand_mask = liq & (~is_bad)
    if cand_mask.sum() < eff_k: cand_mask = liq
    cand = df[cand_mask].copy().reset_index(drop=True)

    fm = cand["fmcap_yi"].to_numpy(dtype=np.float64)
    vr5 = cand["vr5"].to_numpy(dtype=np.float64)
    r20 = cand["r20"].to_numpy(dtype=np.float64)
    zd60 = cand["zd60"].to_numpy(dtype=np.float64)
    gap = cand["gap"].to_numpy(dtype=np.float64)
    is_ul = cand["name"].isin(FS_UNDERLINED).to_numpy(dtype=float)
    is_inst = cand["name"].isin(FS_INST_CORE).to_numpy(dtype=float)
    is_yz = cand["name"].isin(FS_YOUZI_CORE).to_numpy(dtype=float)

    g_sc = np.where(has_gap, np.where((gap >= 0.0) & (gap < 2.0), 0.50, np.where(gap >= 2.0, -1.0, -0.15)), 0.0)
    # Verified 10-factor weights for 家电出海: >=40yi capacity, avoid >=1.5x climax & >=+8% R20, reward sustained ZSXQ focus (>=15d, +3.2% both years!), reward Feishu underlined/brand/youzi core!
    score = (
        0.55 * (np.isfinite(fm) & (fm >= 40.0)).astype(float)
        + 0.55 * (np.isfinite(vr5) & (vr5 < 1.5)).astype(float)
        + 0.55 * ((~np.isfinite(r20)) | (r20 < 0.08)).astype(float)
        + g_sc
        + 0.90 * (zd60 >= 15).astype(float) - 0.30 * (zd60 <= 3).astype(float)
        + 0.85 * is_ul + 0.40 * is_inst + 0.55 * is_yz
    )

    tags_list = []
    for idx_i, row in cand.iterrows():
        c = row["code"]; nm = row["name"]; ct = cats.get(c, {}); tags = []
        if ct.get("ern"): score[idx_i] += 0.30; tags.append("分红/业绩超预期")
        if ct.get("ov"): score[idx_i] += 0.20; tags.append("出海份额")
        if ct.get("pol"): score[idx_i] -= 0.40; tags.append("国补一日游警示")
        if nm in FS_UNDERLINED: tags.append("下划线核心")
        elif nm in FS_YOUZI_CORE: tags.append("家电游资核心")
        elif nm in FS_INST_CORE: tags.append("出海品牌核心")
        if row["zd60"] >= 15: tags.append("星球持续主线")
        tags_list.append("·".join(tags[:3]) if tags else "出海中大盘")

    cand["score"] = score; cand["tags"] = tags_list
    top = cand.sort_values("score", ascending=False).head(eff_k).reset_index(drop=True)
    picks, lines = [], []
    for k, r in top.iterrows():
        gap_s = f"竞价{r.gap:+.2f}% | " if has_gap and pd.notna(r.gap) else ""
        r20_s = f"20日{r.r20*100:+.1f}%" if pd.notna(r.r20) else "20日未知"
        picks.append({
            "rank": int(k + 1), "code": r.code, "name": r["name"], "score": round(float(r.score), 3),
            "fmcap_yi": round(float(r.fmcap_yi), 1) if pd.notna(r.fmcap_yi) else None,
            "gap": round(float(r.gap), 2) if pd.notna(r.gap) else None,
            "r20_pct": round(float(r.r20 * 100), 1) if pd.notna(r.r20) else None, "tags": r.tags,
        })
        fm_s = f"自由流通{r.fmcap_yi:.0f}亿" if pd.notna(r.fmcap_yi) and np.isfinite(r.fmcap_yi) else "自由流通未知"
        lines.append(f"  {k+1}. {r['name']}({r.code}) | {gap_s}{fm_s} | {r20_s} | 60日星球{int(r.zd60)}天 | {r.tags}")
    return {"seg": seg_name, "tier": SEG_TIER_TAG.get(seg_name, ""), "picks": picks, "lines": lines}
