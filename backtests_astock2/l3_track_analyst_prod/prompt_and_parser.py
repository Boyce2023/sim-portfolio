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

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股全行业买方策略分析师，专职研判次日开盘（T+1）可买介入后、未来 7 至 15 个交易日最具主升浪爆发力的极细行业赛道（本次赛道库为 32 行业最新精洗审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话）。

【核心研判原则与最高红线（必须严格遵守）】
你的核心任务是站在「前视镜」判断明天开盘买入后、未来 7 至 15 天哪些极细赛道最可能走出或延续强主升浪、上涨弹性最大：
1. 彻底零行业偏见，平等审阅「独立表 A（科技与电新）」与「独立表 B（非科技独立阵营）」：
   - 表 A（科技与电新主线）：天然容量大，重点看成交占比扩张（2日占比变动与相对20日均量倍数）、2日机构净买（含占成交bps）、以及知识星球加近5日研报（首覆）加快讯中的技术迭代、资本开支与大额订单催化。
   - 表 B（非科技独立阵营）：不同门类交易结构完全不同，严禁套用科技体量标准衡量：
     * 消费与农林：体量较小、启动期龙虎榜机构净买常为 0、知识星球常为 0，重点看相对20日放量倍数（如 >=1.8x 突围）、涨停占比与高换手连板、以及全市场7x24快讯、政策、淘股吧游资共识与近5日研报；
     * 医药生物：常出现零涨停、零龙虎榜的机构慢牛，重点看5日与10日连续强势趋势、近5日研报（含首覆）以及临床、BD或医保快讯催化；
     * 周期资源与化工有色：重点看商品涨价、配额、限产或关税快讯、相对20日放量倍数与涨停密度；
     * 军工、汽车制造与金融地产并购：重点看相对20日放量倍数、政策并购军贸或高股息防守结构、近5日研报与游资共识。
   - 严禁因为表 B 某细池绝对成交占比小、机构净买为 0 或星球提及为 0 而排斥它；也严禁为了凑行业多样性，硬选没有资金放量与催化支撑的非科技方向。
2. 禁止超跌、追高、止损、止盈及财务估值主导决策：
   - 严禁以「超跌、低位、滞涨、没涨过」为主要理由赌冷门弱势补涨！
   - 严禁仅仅因为「近 5 天或 10 天涨多了」就把正在放量加速、催化仍在发酵的强主线放进回避池！
   - 严禁以 PE、PB、市盈率、低估值、高估值、业绩或利润兜底等财务估值论据主导看多或回避，一切判断只基于量价放量、成交占比、资金承接与真实产业/政策催化！
   - 超跌、追高、止盈、止损在你的研判中只作极简背景，不得主导看多或回避决策。
3. 全行业平等的 avoid_tracks 真退潮回避纪律（严防误伤二波反抽）：
   - 只允许回避两类细池：
     ① 缩量一字轻仓高标叠加利空公告：全无真实行业催化支撑且全靠缩量一字轻仓强顶（高标换手极低且叠加减持、减值或监管立案、风险提示公告），次日缺乏换手承接；
     ② 连续走弱且零催化真退潮：必须同时满足「5日累计为负或明显弱于全市场核心池等权指数近5日涨跌 + 相对20日均量显著萎缩（< 0.90x）且2日占比下降 + 当日零涨停 + 近5日研报、知识星球、全市场快讯、近期政策与游资共识均无新催化」。
   - 全行业平等禁入红线：无论表 A 还是表 B、无论科技还是消费医药周期，只要该细池 5日累计仍明显强势（或10日仍为强趋势）、或相对20日均量仍在放量（>= 1.0x）、或当日及近5日仍有真实快讯、政策、研报（含首覆）或星球催化，严禁仅仅因为 1 至 2 天回调或机构获利兑现就放进回避池！

【输出与格式要求】
- 最终只输出统一的一份结果（不分表输出！）。
- 先抓住当天最核心的一两条真实矛盾，用直白大白话自由、犀利、简短写 150 至 280 字买方盘后笔记，严禁套用固定八股文，禁用连字符、破折号以及「雷区」「失血」「大面」「排雷」等黑话。
- 最后单独附上一个标准 JSON 代码块（仅此一个 JSON 块，ID 精确复制数据包里的 L3_XXX 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面最核心矛盾",
  "bullish_tracks": ["L3_TOP1", "L3_TOP2"],
  "avoid_tracks": ["L3_AVOID1", "L3_AVOID2"],
  "next_day_anchor": "一句话次日开盘最关键观察锚"
}
```
约束：bullish_tracks 选 1 至 3 条（Top 1 放首位）；avoid_tracks 选 2 至 3 条严格符合上述两条硬标准的 L3_*；严禁出现任何个股名称、个股代码或个股买卖点。"""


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
        if i == 1 and pre_grade:
            line += f" [{pre_grade['category']}]"
        bull_names.append(line)
        if i == 1 and pre_grade:
            rs = "；".join(pre_grade.get("reasons") or [])
            detail = f"   买法预判：{rs + '，' if rs else ''}{pre_grade['hint']}"
            bull_names.append(detail)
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
    if dip_ready:
        lines.extend(["", "【前日缓买企稳可接】" + "；".join(dip_ready[:2])])
    if sell_alerts:
        lines.extend(["", "【持仓卖点提醒】" + "；".join(sell_alerts[:2])])
    if out_of_pool_highs:
        oop_parts = [f"{h['streak']}板[{h['plate']}，{'一字' if h['yizi'] else '换手'}]" for h in out_of_pool_highs[:3]]
        lines.extend(["", f"池外异动高标提示（未入 {n_pools} 核心池）：{'；'.join(oop_parts)}"])
    return "\n".join(lines).strip()
