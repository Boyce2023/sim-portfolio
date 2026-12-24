#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verified RD072 221-L3 analyst prompt, strict parser, and plain-Chinese Feishu formatter."""
from __future__ import annotations

import json
import re
from typing import Any

RE_ASHARE_CODE = re.compile(r"(?<!\d)(?:00[0123]|30[01]|60[0135]|68[89])\d{3}(?!\d)")
RE_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)
RE_VALUATION_DRIFT = re.compile(
    r"(?:(?<![A-Za-z])(?:PE|PB|PS|PEG)(?![A-Za-z])\s*(?:只有|仅|为|约|达|高|低|在|[:：=])?\s*\d+(?:\.\d+)?\s*倍?"
    r"|市盈率|市净率|低估值|估值最低|估值偏低|主业(?:利润|业绩)兜底|业绩兜底|利润兜底)",
    re.IGNORECASE,
)
RE_VAL_NEGATED = re.compile(r"(禁|不看|不谈|不用|无关|剥离|无估值|零估值)")

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股全行业买方策略分析师，专职研判次日开盘（T+1）可买介入后、未来 5 至 15 个交易日最具主升浪爆发力的极细行业赛道（257 条最新精洗审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话，严禁以 PE/PB/市盈率/低估值/利润兜底等财务估值论据主导判断）。

【核心研判原则与最高红线（基于 RD088/RD089 两年 452 天全量实证，必须严格遵守）】
你的任务是站在「次日 09:10 隔夜前视镜」选出开盘买入后、未来 5 至 15 天最具持续主升弹性的极细赛道：
1. 彻底零行业偏见，平等审阅「独立表 A（科技与电新）」与「独立表 B（非科技独立阵营）」，哪个阵营有真实主线爆发力就选哪个，严禁为了凑行业多样性硬选冷门。
2. 严守 4 条 2 年实证主线结构铁律（防追高潮、防接盘）：
   - 黄金启动放量带：优先选择相对大盘放量倍数 rel_vr 处于 1.1x 至 2.3x 的健康启动赛道；严禁把 rel_vr >= 3.0x 的单日爆量高潮细池或涨停家数 >= 4 只且全员暴涨的极端一致性高潮细池排在第 1 名（历史 2 年 8 个季度全亏）。
   - 内部真龙分化与低拥挤度：优先选择内部收益分化度 t0_std >= 3.5（有清晰领涨龙头而非平均普涨）+ 全A成交占比 < 2.5%（尚未过度拥挤）+ 龙虎榜拉萨散户占比 lasa < 15% + 融资净买 rz > 0（杠杆真金白银流入）的细池；警惕全A占比 >= 3.0% 或 lasa >= 15% 的高拥挤接盘细池。
   - 催化新鲜度与海外映射：结合隔夜至今晨完整快讯、隔夜知识星球、隔夜公告、10 日互动易调研（ir10）与美股 5 日产业链映射（us5d）做交叉确认；若隔夜出现明确反转利空或逻辑证伪，果断降级原主线。
   - 禁止超跌盲赌与财务估值主导：严禁以「跌多了/超跌补涨」或 PE/PB/估值兜底为理由选无资金、无催化、无分化的弱势赛道。
3. 回避池 avoid_tracks 纪律：只回避缩量一字叠雷、或连续走弱（5日弱于大盘 + 缩量 <0.9x + 零涨停 + 零新催化）、或爆量高潮且散户接盘（rel_vr>=3.0x 且 lasa>=15%）的细池。

【输出与格式要求】
- 先抓住当天最核心的一两条真实矛盾，用直白大白话自由、犀利、简短写 150 至 280 字买方笔记，禁用连字符、破折号以及「雷区」「失血」「大面」「排雷」等黑话。
- 最后单独附上一个标准 JSON 代码块（仅此一个 JSON 块，ID 精确复制数据包里的 L3_XXX 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面与隔夜最核心矛盾",
  "bullish_tracks": ["L3_TOP1", "L3_TOP2", "L3_TOP3"],
  "avoid_tracks": ["L3_AVOID1", "L3_AVOID2"],
  "next_day_anchor": "一句话次日开盘最关键观察锚"
}
```
约束：bullish_tracks 选 2 至 3 条（Top 1 放首位）；avoid_tracks 选 2 至 3 条；严禁出现任何个股名称、个股代码或个股买卖点。"""


def parse_l3_response(raw_text: str, valid_ids: set[str], name_to_id: dict[str, str]) -> dict[str, Any] | None:
    txt = str(raw_text or "").strip()
    if not txt or RE_ASHARE_CODE.search(txt):
        return None
    for _cl in re.split(r"[。！？\n;；]", txt):
        if RE_VALUATION_DRIFT.search(_cl) and not RE_VAL_NEGATED.search(_cl):
            return None
    blocks = RE_JSON_BLOCK.findall(txt)
    cand = blocks[-1] if blocks else None
    if cand is None:
        m = re.search(r"(\{[\s\S]*\"bullish_tracks\"[\s\S]*\})", txt)
        cand = m.group(1) if m else None
    if not cand:
        return None
    try:
        obj = json.loads(cand)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    def _clean_ids(lst: Any, max_n: int) -> list[str]:
        out: list[str] = []
        if not isinstance(lst, list):
            return out
        for item in lst:
            raw_s = str(item).strip()
            tok = raw_s.split("|")[0].strip().split()[0].strip(",，、")
            lid = tok if tok in valid_ids else name_to_id.get(raw_s)
            if not lid:
                m_id = re.search(r"(L3_\d{3})", raw_s)
                if m_id and m_id.group(1) in valid_ids:
                    lid = m_id.group(1)
            if lid and lid not in out:
                out.append(lid)
            if len(out) >= max_n:
                break
        return out

    bull = _clean_ids(obj.get("bullish_tracks"), 3)
    avoid = [x for x in _clean_ids(obj.get("avoid_tracks"), 3) if x not in bull]
    if not bull:
        return None
    essay = RE_JSON_BLOCK.sub("", txt).strip()
    return {
        "core_contradiction": str(obj.get("core_contradiction") or "").strip(),
        "bullish_tracks": bull,
        "avoid_tracks": avoid,
        "next_day_anchor": str(obj.get("next_day_anchor") or "").strip(),
        "essay": essay,
    }


def _clean_cn(text: str) -> str:
    return text.replace("——", "，").replace("—", "，").replace(" - ", "，")


def format_feishu_message(
    trade_date: str,
    slot: str,
    parsed: dict[str, Any],
    l3_map: dict[str, dict[str, Any]],
    out_of_pool_highs: list[dict[str, Any]],
    prev_bull: list[str] | None = None,
    pre_grade: dict[str, Any] | None = None,
    dip_ready: list[str] | None = None,
    sell_alerts: list[str] | None = None,
) -> str:
    dt_cn = trade_date.replace("-", "/")
    n_pools = len(l3_map)
    title = f"A股 {n_pools} 细池盘后赛道前视镜（{dt_cn}）" if slot == "eod" else f"A股 {n_pools} 细池早盘隔夜更新（基准 {dt_cn}）"
    bull_names = []
    for i, lid in enumerate(parsed["bullish_tracks"], 1):
        line = f"{i}. {l3_map[lid]['l3']}（{l3_map[lid]['l1']}）"
        if i == 1 and pre_grade and pre_grade.get("category") == "预判·能买":
            line += " [能买]"
        bull_names.append(line)
    avoid_names = [f"{l3_map[lid]['l3']}" for lid in parsed["avoid_tracks"]]
    lines = [
        f"【{title}】",
        f"核心矛盾：{_clean_cn(parsed['core_contradiction'])}",
        "",
        "看多细分赛道（次日 09:25 竞价通过后推「能买」）：",
        *bull_names,
        "",
        f"回避方向：{'、'.join(avoid_names) if avoid_names else '暂无'}",
        f"明早开盘锚：{_clean_cn(parsed['next_day_anchor'])}",
    ]
    lines.extend(["", _clean_cn(parsed["essay"])])
    if dip_ready:
        lines.extend(["", "【前日缓买企稳可接】" + "；".join(dip_ready[:2])])
    if sell_alerts:
        lines.extend(["", "【持仓卖点提醒】" + "；".join(sell_alerts[:2])])
    if out_of_pool_highs:
        oop_parts = [f"{h['streak']}板[{h['plate']}，{'一字' if h['yizi'] else '换手'}]" for h in out_of_pool_highs[:3]]
        lines.extend(["", f"池外异动高标提示（未入 {n_pools} 核心池）：{'；'.join(oop_parts)}"])
    return "\n".join(lines).strip()
