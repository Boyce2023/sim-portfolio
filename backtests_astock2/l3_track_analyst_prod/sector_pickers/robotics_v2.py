#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Sector Plugin #1: Robotics (人形机器人与具身智能 8 L3 segments) V2 Top-3 Stock Picker.
Implements SECTOR_STOCK_PICKER_PLAYBOOK.md Chapter 1 (zero legacy L5, zero PE/PB/PS/ROE)."""
from __future__ import annotations

import datetime as dt
import re
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from .common_pit_data import IR_QA_DB, NOTICES_DB, ZSXQ_TEXT_PQ, load_pool_pit_snapshot, rank_pct

TIER_TAG = {
    "灵巧手与腱绳": "第一梯队·共振弹性王",
    "减速器与轴承": "第一梯队·C1同日领涨",
    "电子皮肤与传感器": "第一梯队·前5日急先锋",
    "整机本体与总装": "第一梯队·长周期共振",
    "丝杠与执行器": "第二梯队·独立主升最稳",
    "数采仿真与硬件平台": "第二梯队·新叙事分化",
    "电机与绕线设备": "第三梯队·靠后",
    "轻量化壳体与热管理": "第三梯队·靠后",
}

FEISHU_EXCLUDE_NMS = {
    "襄阳轴承", "均胜电子", "信质集团", "儒竞科技", "科力尔", "祥明智能", "方正电机", "中研股份", "新瀚新材",
    "拓普集团", "三花智控", "绿的谐波", "中大力德", "汇川技术", "柯力传感", "蓝思科技", "银轮股份", "杭叉集团", "北自科技",
}
FEISHU_UNDERLINED_NMS = {
    "五洲新春", "浙江荣泰", "北特科技", "新泉股份", "铁流股份", "双环传动", "精锻科技", "光洋股份", "雷迪克",
    "兆威机电", "征和工业", "维宏股份", "鸣志电器", "峰岹科技", "雷赛智能", "田中精机",
    "福莱新材", "鹿山新材", "安培龙", "奥比中光", "敏芯股份", "凡拓数创", "兆丰股份", "德马科技", "广和通",
    "杭州柯林", "上纬新材", "杰克科技", "拓斯达",
}

RX_OV = re.compile(r"特斯拉|Tesla|Optimus|马斯克|T链|Figure|1X|英伟达|Nvidia|NVIDIA|北美|墨西哥|海外客户|海外链|Gen\s*3|V3", re.I)
RX_DM = re.compile(r"宇树|智元|华为|极目|优必选|赛力斯|众擎|小鹏|银河通用|乐聚|傅利叶|星动纪元|国产链|国产本体|春晚", re.I)
RX_DEEP = re.compile(r"定点|获定点|拿单|大单|批量供货|量产|批产|一供|独供|独家|审厂通过|验厂通过|已供货|正式供货|签约|签单|中标|重大合同", re.I)
RX_MID = re.compile(r"送样|打样|小批量|试制|样品|测试|验证|审厂|验厂|切入|导入|配合开发", re.I)
RX_SHAL = re.compile(r"尚处早期|尚未供货|暂无订单|未形成收入|暂未涉及|无直接合作|辟谣|澄清|尚未量产", re.I)
RX_NEW = re.compile(r"新晋|新进|首次|新增|新切入|新导入|刚送样|刚切入|新进入|新供应商|新入链|首次进入|首次披露|二供", re.I)
RX_RB = re.compile(r"机器人|人形|具身|Optimus|丝杠|减速器|灵巧手|腱绳|电子皮肤|空心杯|无框力矩|六维力|宇树|智元|Figure|执行器|关节", re.I)


def _load_recent_catalysts(codes: list[str], cd2nm: dict[str, str], trade_date: str) -> dict[str, dict[str, Any]]:
    """Zero-pollution 45-calendar-day PIT fundamental catalyst scan (focused ZSXQ + Notices + IR QA)."""
    d0 = (dt.date.fromisoformat(trade_date) - dt.timedelta(days=45)).isoformat()
    cset = set(codes)
    nms_all = set(cd2nm.values())
    out = {c: {"ov": 0, "dm": 0, "mid": 0, "deep": 0, "newc": 0, "not_deal": 0, "ir_yes": 0, "ir_no": 0} for c in codes}
    try:
        z = (
            pl.scan_parquet(ZSXQ_TEXT_PQ)
            .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("eod_trade_date") >= d0) & (pl.col("eod_trade_date") <= trade_date) & (pl.col("n_pit_tickers") > 0))
            .select(["n_pit_tickers", "pit_listed_tickers", "full_clean_text"])
            .collect(engine="streaming")
        )
        for r in z.iter_rows(named=True):
            tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in cset]
            if not tks:
                continue
            txt = r["full_clean_text"] or ""
            ntk = int(r["n_pit_tickers"])
            for c in set(tks):
                nm = cd2nm.get(c, "")
                if ntk <= 3:
                    snip = txt
                else:
                    lines = [ln for ln in re.split(r"[\n。；]", txt) if (nm and nm in ln) or (c in ln)]
                    good = [ln for ln in lines if sum(1 for x in nms_all if x in ln) <= 2]
                    if not good:
                        continue
                    snip = " ".join(good)
                if not RX_RB.search(snip):
                    continue
                if RX_OV.search(snip): out[c]["ov"] = 1
                if RX_DM.search(snip): out[c]["dm"] = 1
                if RX_MID.search(snip): out[c]["mid"] = 1
                if RX_DEEP.search(snip): out[c]["deep"] = 1
                if RX_NEW.search(snip): out[c]["newc"] = 1
    except Exception:
        pass
    ph = ",".join("?" * len(codes))
    try:
        conn = sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True)
        for c, ttl in conn.execute(f"SELECT sec_code, title FROM notices WHERE sec_code IN ({ph}) AND trade_date_avail >= ? AND trade_date_avail <= ?", codes + [d0, trade_date]).fetchall():
            if re.search(r"定点|中标|重大合同|框架协议|供货|并购|收购|合资", ttl or ""):
                out[c]["not_deal"] = 1
        conn.close()
    except Exception:
        pass
    try:
        conn = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
        for c, ttl, ftxt in conn.execute(f"SELECT sec_code, title, full_text FROM ir_qa WHERE sec_code IN ({ph}) AND trade_date_avail >= ? AND trade_date_avail <= ?", codes + [d0, trade_date]).fetchall():
            t = (ttl or "") + " " + (ftxt or "")
            if not RX_RB.search(t):
                continue
            if (RX_DEEP.search(t) or RX_MID.search(t)) and not RX_SHAL.search(t):
                out[c]["ir_yes"] = 1
            elif RX_SHAL.search(t):
                out[c]["ir_no"] = 1
        conn.close()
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
    """Return Robotics V2 Top-K stocks + concise Feishu-ready display lines for a single Robotics L3 segment."""
    df = load_pool_pit_snapshot(codes, trade_date)
    if df.empty:
        return {"seg": seg_name, "tier": TIER_TAG.get(seg_name, ""), "picks": [], "lines": []}
    df = df[~df["is_st"]].copy().reset_index(drop=True)

    # Attach live 09:25 open gap in auction slot & exclude unbuyable limit-up opens
    has_gap = (slot == "auction") and bool(live_gaps)
    if has_gap:
        gaps = []
        unbuy = []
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
        return {"seg": seg_name, "tier": TIER_TAG.get(seg_name, ""), "picks": [], "lines": []}

    cd2nm = dict(zip(df["code"], df["name"]))
    cats = _load_recent_catalysts(df["code"].tolist(), cd2nm, trade_date)

    # Liquidity & hard-exclusion cascade (always preserve >= top_k candidates gracefully)
    liq = df["fmcap_yi"].ge(20.0) & df["amt20_yi"].ge(1.0)
    if liq.sum() < top_k:
        liq = df["fmcap_yi"].ge(15.0) & df["amt20_yi"].ge(0.8)
    if liq.sum() < top_k:
        liq = pd.Series(True, index=df.index)

    is_ex = df["name"].isin(FEISHU_EXCLUDE_NMS)
    not_br7 = df["br120"] < 7
    cand_mask = liq & not_br7 & (~is_ex)
    if cand_mask.sum() < top_k:
        cand_mask = liq & (~is_ex)
    if cand_mask.sum() < top_k:
        cand_mask = liq
    cand = df[cand_mask].copy().reset_index(drop=True)

    r60_arr = cand["r60"].to_numpy(dtype=np.float64)
    q75 = np.nanpercentile(r60_arr, 75) if np.isfinite(r60_arr).sum() >= 4 else 999.0
    not_s60 = ((~np.isfinite(r60_arr)) | (r60_arr <= q75)).astype(float)
    fm = cand["fmcap_yi"].to_numpy(dtype=np.float64)
    vr5 = cand["vr5"].to_numpy(dtype=np.float64)
    br120 = cand["br120"].to_numpy(dtype=np.float64)
    zd60 = cand["zd60"].to_numpy(dtype=np.float64)
    fhold = cand["fhold_pct"].to_numpy(dtype=np.float64)

    score = (
        (1.0 * rank_pct(cand["gap"].to_numpy(dtype=np.float64)) if has_gap else 0.0)
        + 0.6 * rank_pct(vr5)
        + 0.5 * (np.isfinite(fm) & (fm <= 120.0)).astype(float)
        + 0.4 * not_s60
        + 0.3 * (br120 == 0).astype(float)
        - 0.8 * (br120 >= 7).astype(float)
        - 0.4 * (zd60 >= 20).astype(float)
        - 0.3 * (np.isfinite(fhold) & (fhold >= 10.0)).astype(float)
    )

    tags_list = []
    for idx_i, row in cand.iterrows():
        c = row["code"]; nm = row["name"]; ct = cats.get(c, {})
        tags = []
        if nm in FEISHU_UNDERLINED_NMS:
            score[idx_i] += 0.15; tags.append("下划线核心")
        if ct.get("ov") and not ct.get("dm"):
            score[idx_i] += 0.30; tags.append("纯海外链")
        elif ct.get("ov"):
            score[idx_i] += 0.15; tags.append("海外链")
        elif ct.get("dm"):
            score[idx_i] -= 0.25; tags.append("仅国产链")
        if (row["zd60"] <= 5 or ct.get("newc")) and ct.get("mid"):
            score[idx_i] += 0.35; tags.append("新晋送样/验厂")
        if ct.get("not_deal"):
            score[idx_i] += 0.35; tags.append("公告定点/合资")
        if ct.get("ir_yes"):
            score[idx_i] += 0.30; tags.append("互动易实锤")
        elif ct.get("ir_no"):
            score[idx_i] -= 0.30; tags.append("互动易偏早期")
        if row["br120"] == 0:
            tags.append("研报盲区")
        if row["zd60"] >= 20:
            tags.append("星球老熟人")
        tags_list.append("·".join(tags[:3]) if tags else "中盘放量")

    cand["score"] = score
    cand["tags"] = tags_list
    top = cand.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)

    picks, lines = [], []
    for k, r in top.iterrows():
        gap_s = f"竞价{r.gap:+.2f}% | " if has_gap and pd.notna(r.gap) else ""
        vr_s = f"5日量比{r.vr5:.1f}x" if pd.notna(r.vr5) else "量比未知"
        picks.append({
            "rank": int(k + 1), "code": r.code, "name": r["name"], "score": round(float(r.score), 3),
            "fmcap_yi": round(float(r.fmcap_yi), 1) if pd.notna(r.fmcap_yi) else None,
            "gap": round(float(r.gap), 2) if pd.notna(r.gap) else None,
            "vr5": round(float(r.vr5), 2) if pd.notna(r.vr5) else None,
            "zd60": int(r.zd60), "br120": int(r.br120), "tags": r.tags,
        })
        fm_s = f"自由流通{r.fmcap_yi:.0f}亿" if pd.notna(r.fmcap_yi) and np.isfinite(r.fmcap_yi) else "自由流通未知"
        lines.append(
            f"  {k+1}. {r['name']}({r.code}) | {gap_s}{fm_s} | {vr_s} | 60日星球{int(r.zd60)}天/研报{int(r.br120)}篇 | {r.tags}"
        )
    return {"seg": seg_name, "tier": TIER_TAG.get(seg_name, ""), "picks": picks, "lines": lines}
