#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verified RD072 221-L3 analyst prompt, strict parser, and plain-Chinese Feishu formatter."""
from __future__ import annotations

import json
import re
from typing import Any

RE_ASHARE_CODE = re.compile(r"(?<!\d)(?:00[0123]|30[01]|60[0135]|68[89])\d{3}(?!\d)")
RE_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股买方策略分析师，专职研判次日开盘（T+1）可买接入后、未来 7 至 15 个交易日最具主升浪爆发力的极细行业赛道（本次赛道库为 32 行业 / 221 条最新精洗审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话）。

【核心研判原则与最高红线（必须严格遵守）】
你的核心任务是站在「前视镜」判断明天开盘买入后、未来 7 至 15 天哪些极细赛道最可能走出或延续强主升浪、上涨弹性最大：
1. 绝对禁止以「超跌/低位/滞涨/没涨过」为主要理由去选冷门弱势细池！没涨过往往是缺乏真实产业催化或大资金不认可，严禁把无催化冷门排在看多前排赌弱势补涨。
2. 绝对禁止仅仅因为「近 5 天或 10 天涨多了（所谓追高）」就把正在主升加速、大资金持续涌入、催化仍在发酵的强主线细池放进回避池！真正的主升强分支往往在换手与分歧中继续走强。
3. 关于超跌、追高、止盈、止损的态度：这些因素在你的研判中只能极简单一带而过，绝不能主导看好或回避决策。
4. 真正的核心判断维度：
   - (a) 催化够不够硬、有没有持续发酵空间：紧盯真实产业景气变化、重大政策会议、知识星球当日突发原帖及细池对应的星球提及(涨价/订单)异动；分辨一日游脉冲与能连续发酵一到两周的真主线大催化。
   - (b) 大资金真金白银有没有在进攻（兼顾容量与换手可买性）：结合成交占比(2日变动)、涨停家数与占比(及一字占比)、核心大票(±2%)净涨跌、以及 2日机构净买(亿)与占板块成交比例(bps)，挑出有硬催化、大资金集中进攻且次日有充分换手承接空间（非全池一字锁死）的极细赛道。
5. 收紧 avoid_tracks 回避纪律（只回避真正存在硬伤的方向，严禁误伤高景气硬科技回调）：
   - 只回避两类存在硬伤的方向：① 缩量一字轻仓虚火且高标叠加减值/立案/问询/监管函/减持公告雷；② 零催化且成交份额与机构持续萎缩退潮的纯弱势或边缘防守方向。
   - 严禁把高催化、高成交的硬科技强主线仅因 1 至 2 天机构短期净卖出放入回避池。

【写作与输出要求】
- 每天市场矛盾不同，严禁套用固定格式或机械八股文，用直白大白话写 150 至 280 字盘后短评，禁用连字符和破折号。
- 必须在回复最后单独附上一个标准 JSON 代码块（ID 精确复制数据包里的 L3_XXX 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面最核心矛盾",
  "bullish_tracks": ["L3_TOP1", "L3_TOP2"],
  "avoid_tracks": ["L3_AVOID1", "L3_AVOID2"],
  "next_day_anchor": "一句话次日开盘最关键观察锚"
}
```
约束：bullish_tracks 选 1 至 3 条（按看好度从高到低）；avoid_tracks 选 2 至 3 条；严禁输出任何个股名称、个股代码或个股买卖点。"""


def parse_l3_response(raw_text: str, valid_ids: set[str], name_to_id: dict[str, str]) -> dict[str, Any] | None:
    txt = str(raw_text or "").strip()
    if not txt or RE_ASHARE_CODE.search(txt):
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
) -> str:
    dt_cn = trade_date.replace("-", "/")
    title = f"A股 221 细池盘后赛道前视镜（{dt_cn}）" if slot == "eod" else f"A股 221 细池早盘隔夜更新（基准 {dt_cn}）"
    bull_names = [f"{i}. {l3_map[lid]['l3']}（{l3_map[lid]['l1']}）" for i, lid in enumerate(parsed["bullish_tracks"], 1)]
    avoid_names = [f"{l3_map[lid]['l3']}" for lid in parsed["avoid_tracks"]]
    lines = [
        f"【{title}】",
        f"核心矛盾：{_clean_cn(parsed['core_contradiction'])}",
        "",
        "看多细分赛道（次日开盘观察，看 7 至 15 日弹性）：",
        *bull_names,
        "",
        f"回避方向：{'、'.join(avoid_names) if avoid_names else '暂无'}",
        f"明早开盘锚：{_clean_cn(parsed['next_day_anchor'])}",
    ]
    if slot == "morning" and prev_bull:
        old_s = "、".join(l3_map[x]["l3"] for x in prev_bull if x in l3_map)
        lines.append(f"较昨晚变动：隔夜有新催化，原前排为 {old_s}")
    lines.extend(["", _clean_cn(parsed["essay"])])
    if out_of_pool_highs:
        oop_parts = [f"{h['streak']}板[{h['plate']}，{'一字' if h['yizi'] else '换手'}]" for h in out_of_pool_highs[:3]]
        lines.extend(["", f"池外异动高标提示（未入 221 核心池）：{'；'.join(oop_parts)}"])
    return "\n".join(lines).strip()
