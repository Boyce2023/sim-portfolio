#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Sector Plugin #2: 大消费新消费与大众食饮 (17 L3 segments) V1 Top-3 Stock Picker.
Uses Archetype P2 (机构白马低位波段型) for 13 F&B/livestock segments & Archetype P3 (游资脉冲高标型) for Agri/HNB/Fishery/IP.
Zero legacy L5, zero PE/PB/PS/ROE."""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from .common_pit_data import ZSXQ_TEXT_PQ, load_pool_pit_snapshot, rank_pct

AGRI_YZ_SEGS = {"农业种业与农林粮油糖", "水产渔业与海洋水产", "谷子潮玩IP与新消费", "新型烟草HNB产业链"}
LOW_PRIORITY_SEGS = {"谷子潮玩IP与新消费", "保健品与银发健康"}

SEG_TIER_TAG = {
    "新型烟草HNB产业链": "P3游资脉冲·2Y弹性前排(故事偏老)",
    "宠物食品用品与动保": "P2机构白马·出海产能强",
    "农业种业与农林粮油糖": "P3游资脉冲·期货催化高标",
    "软饮料与功能饮品": "P2机构白马·只看大票",
    "量贩零食与休闲食品": "P2机构+游资共振·低位优选",
    "高端与次高端白酒": "P2机构白马·防御看大票去库",
    "大众与区域白酒": "P2机构中游·阶段弹性",
    "乳制品": "P2机构白马·大票最强",
    "美妆护肤与个护消费": "P2机构细分·看个案反转",
    "速冻预制与肉制品": "P2机构白马·避1-2板套人",
    "调味品与复合调味料": "P2机构白马·大票最强",
    "畜禽养殖饲料与动保": "P2机构周期·猪周期龙头",
    "啤酒与黄酒": "P2机构+黄酒游资防御",
    "预调酒与烈酒": "P2单票池(百润股份)",
    "保健品与银发健康": "低优先提示·仅汤臣/金达威正统",
    "谷子潮玩IP与新消费": "低优先提示·A股多百搭游资壳",
    "水产渔业与海洋水产": "P3游资脉冲·弹性弱看政策",
}

TIER_A_INST = {
    "贵州茅台", "泸州老窖", "山西汾酒", "洋河股份", "迎驾贡酒", "古井贡酒", "今世缘",
    "青岛啤酒", "燕京啤酒", "妙可蓝多", "伊利股份", "新乳业", "海天味业", "安琪酵母", "天味食品", "中炬高新", "涪陵榨菜", "千禾味业", "恒顺醋业", "宝立食品", "仲景食品", "日辰股份",
    "承德露露", "东鹏饮料", "维维股份", "洽洽食品", "三只松鼠", "万辰集团", "巴比食品", "广州酒家", "双汇发展", "安井食品",
    "若羽臣", "丸美生物", "上海家化", "朗姿股份", "稳健医疗", "瑞普生物", "中宠股份", "乖宝宠物", "天元宠物", "佩蒂股份",
    "牧原股份", "东瑞股份", "温氏股份", "巨星农牧", "生物股份", "海大集团", "唐人神",
    "海南橡胶", "隆平高科", "北大荒", "金龙鱼", "百润股份", "汤臣倍健", "金达威",
}
TIER_B_YOUZI = {
    "金徽酒", "水井坊", "会稽山", "古越龙山", "金枫酒业", "一鸣食品", "阳光乳业", "皇氏集团", "贝因美", "爱婴室",
    "安记食品", "泉阳泉", "欢乐家", "香飘飘", "均瑶健康", "青岛食品", "桂发祥", "黑芝麻", "好想你", "良品铺子", "海欣食品", "福瑞达",
    "罗牛山", "新五丰", "金新农", "天邦食品", "金健米业", "万向德农", "新赛股份", "京粮控股", "福建金森", "亚盛集团", "敦煌种业", "神农种业",
    "好当家", "百洋股份", "中水渔业", "华宝股份", "昆船智能", "恒丰纸业",
}
TIER_D_BAD = {
    "兰州黄河", "永顺泰", "奥瑞金", "宝钢包装", "乐惠国际", "海融科技", "梅花生物", "星湖科技", "雪天盐业", "莲花控股", "佳隆股份",
    "养元饮品", "紫江企业", "佳禾食品", "安德利", "南侨食品", "五芳斋", "克明食品", "味知香", "惠发食品",
    "技源集团", "仙乐健康", "科拓生物", "寿仙谷", "百合股份", "南京新百", "新里程", "悦心健康",
    "中粮科技", "中粮糖业", "新农开发", "新疆冠农", "苏垦农发", "国投丰乐", "农发种业", "登海种业",
    "开创国际", "大湖股份", "獐子岛", "粤海饲料", "亚玛顿", "实丰文化", "万事利", "创源股份", "元隆雅图", "广博股份", "奥飞娱乐",
}
UNDERLINED_17 = {
    "贵州茅台", "泸州老窖", "山西汾酒", "洋河股份", "迎驾贡酒", "古井贡酒", "今世缘", "金徽酒", "水井坊",
    "青岛啤酒", "燕京啤酒", "会稽山", "古越龙山", "妙可蓝多", "伊利股份", "新乳业", "一鸣食品", "阳光乳业",
    "海天味业", "安琪酵母", "天味食品", "安记食品", "承德露露", "东鹏饮料", "泉阳泉", "洽洽食品", "三只松鼠", "万辰集团", "青岛食品",
    "巴比食品", "广州酒家", "双汇发展", "海欣食品", "若羽臣", "丸美生物", "上海家化", "朗姿股份", "福瑞达",
    "瑞普生物", "中宠股份", "牧原股份", "东瑞股份", "巨星农牧", "生物股份", "金新农", "金健米业", "万向德农", "海南橡胶",
    "好当家", "百洋股份", "中水渔业", "百润股份", "华宝股份", "昆船智能", "恒丰纸业",
}

RX_PRC = re.compile(r"提价|涨价|调价|原奶|奶价|成本下降|降本|猪价|能繁母猪|橡胶期货|农产品涨价|出海产能", re.I)
RX_DIV = re.compile(r"分红|回购|股息|业绩预告|净利润|超预期|扭亏|去库|批价", re.I)
RX_POL = re.compile(r"消费券|国补|以旧换新|补贴|促消费|生育|育儿|免税", re.I)


def _load_recent_catalysts(codes: list[str], cd2nm: dict[str, str], trade_date: str) -> dict[str, dict[str, int]]:
    d0 = (dt.date.fromisoformat(trade_date) - dt.timedelta(days=45)).isoformat()
    cset = set(codes); nms_all = set(cd2nm.values())
    out = {c: {"prc": 0, "div": 0, "pol": 0} for c in codes}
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
                if RX_PRC.search(snip): out[c]["prc"] = 1
                if RX_DIV.search(snip): out[c]["div"] = 1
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
    """Return 大消费新消费与大众食饮 V1 Top-K stocks (P2 Institution vs P3 Youzi archetype)."""
    df = load_pool_pit_snapshot(codes, trade_date)
    if df.empty:
        return {"seg": seg_name, "tier": SEG_TIER_TAG.get(seg_name, ""), "picks": [], "lines": []}
    df = df[~df["is_st"]].copy().reset_index(drop=True)
    is_yz = seg_name in AGRI_YZ_SEGS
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
    is_bad = df["name"].isin(TIER_D_BAD)
    cand_mask = liq & (~is_bad)
    if cand_mask.sum() < eff_k: cand_mask = liq
    cand = df[cand_mask].copy().reset_index(drop=True)

    fm = cand["fmcap_yi"].to_numpy(dtype=np.float64)
    vr5 = cand["vr5"].to_numpy(dtype=np.float64)
    r20 = cand["r20"].to_numpy(dtype=np.float64)
    zd60 = cand["zd60"].to_numpy(dtype=np.float64)
    gap = cand["gap"].to_numpy(dtype=np.float64)
    is_ul = cand["name"].isin(UNDERLINED_17).to_numpy(dtype=float)
    is_ta = cand["name"].isin(TIER_A_INST).to_numpy(dtype=float)
    is_tb = cand["name"].isin(TIER_B_YOUZI).to_numpy(dtype=float)

    # Lower R20 (not chasing stretched +8%) scores higher in BOTH P2 & P3 Consumer!
    low_r20 = 1.0 - rank_pct(r20)
    if is_yz:
        g_sc = np.where(has_gap, np.where((gap >= 0.3) & (gap < 3.0), 0.6, np.where(gap >= 3.0, -1.2, 0.0)), 0.0)
        score = 0.9 * low_r20 + g_sc + 0.4 * (zd60 <= 3).astype(float) - 0.8 * (zd60 >= 15).astype(float) + 0.9 * is_tb + 0.35 * is_ul
    else:
        g_sc = np.where(has_gap, np.where((gap >= 0.0) & (gap < 3.0), 0.35, np.where(gap >= 3.0, -1.2, 0.0)), 0.0)
        score = 0.9 * low_r20 + 0.7 * (np.isfinite(vr5) & (vr5 < 1.5)).astype(float) + g_sc + 0.55 * (np.isfinite(fm) & (fm >= 150.0)).astype(float) + 0.85 * is_ul + 0.45 * is_ta

    tags_list = []
    for idx_i, row in cand.iterrows():
        c = row["code"]; nm = row["name"]; ct = cats.get(c, {}); tags = []
        if ct.get("prc"): score[idx_i] += 0.30; tags.append("提价/期货/出海")
        if (not is_yz) and ct.get("div"): score[idx_i] += 0.20; tags.append("去库/分红超预期")
        if ct.get("pol"): score[idx_i] -= 0.35; tags.append("政策一日游警示")
        if nm in UNDERLINED_17: tags.append("下划线核心")
        elif nm in TIER_B_YOUZI: tags.append("飞书强游资")
        elif nm in TIER_A_INST: tags.append("机构核心")
        if pd.notna(row["r20"]) and row["r20"] <= 0.0: tags.append("低位未涨")
        elif pd.notna(row["r20"]) and row["r20"] >= 0.08: tags.append("高位警惕")
        tags_list.append("·".join(tags[:3]) if tags else ("游资脉冲" if is_yz else "机构低位"))

    cand["score"] = score; cand["tags"] = tags_list
    top = cand.sort_values("score", ascending=False).head(eff_k).reset_index(drop=True)
    picks, lines = [], []
    if seg_name in LOW_PRIORITY_SEGS:
        lines.append("  [飞书低优先提醒：该细池多百搭游资壳或正统度偏弱，仅作观察勿重仓]")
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
