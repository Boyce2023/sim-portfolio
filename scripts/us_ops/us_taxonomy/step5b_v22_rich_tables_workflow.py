#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 5B: Shared Parallel Pro Workflow for Research-Grade 5-Column US/Global Track Tables (1600px spec).
Run with Args={"owner": "pick"} (B04-B07, 7 shards) or Args={"owner": "us"} (B01-B03, 8 shards).
"""
import json
import os

MANIFEST = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/v22_rich_manifest.json"
OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/v22_rich_out"
os.makedirs(OUT_DIR, exist_ok=True)

owner = (args.get("owner") if "args" in dir() and isinstance(args, dict) else None) or "pick"
with open(MANIFEST, encoding="utf-8") as f:
    man = json.load(f)

shards = man["us_shards"] if owner == "us" else man["pick_shards"]
todo = [s for s in shards if not os.path.exists(os.path.join(OUT_DIR, f"{s['shard_id']}.json"))]
log(f"v22_rich owner={owner} total_shards={len(shards)} todo={len(todo)}")

SCHEMA = {
    "type": "object",
    "properties": {
        "shard_id": {"type": "string"},
        "processed": {"type": "integer"},
        "zero_bad_chars": {"type": "boolean"},
    },
    "required": ["shard_id", "processed", "zero_bad_chars"],
}


def build_prompt(sh):
    sid, in_p, cnt = sh["shard_id"], sh["path"], sh["count"]
    out_p = os.path.join(OUT_DIR, f"{sid}.json")
    return f"""你是东方港湾美股与全球多空资深买方研究员。请按 `research` 席位 A 股机器人与消费飞书 5 列 1600px 宽表的深度标杆，完成分片 `{sid}` 全部 {cnt} 只标的的高密度表内文案写作。

输入文件：`{in_p}`（已整合每只标的的本地 SEC XBRL 季报/TTM 财务实数、96 家深研 SSOT 结论、Yahoo 估值与英文一手主业摘要）。

必须严格遵守的 5 列买方写作规格（每只股票产出 4 个文本字段，`col1` 由系统自动拼全名加括号代码与美元市值）：
1. `col2_pos`（对应列 2「赛道卡位与瓶颈」，22 至 48 字）：
   - 开头标明真实定位（`真一供` / `二供对照` / `蹭概念警戒` / `深研证伪`），用 ` · ` 接一句点透产业链卡位与核心壁垒；若 `loo_250d` 非空，末尾加 `｜250日LOO +0.XX`（严格禁止写任何涨跌幅）。
   - 例：`真一供 · 垄断先进制程与CoWoS封装入口｜250日LOO +0.71`
2. `col3_biz`（对应列 3「主业结构、核心产品与客户壁垒」，55 至 110 字，Buwen 最看重的核心列）：
   - 写具体微观拆解：主业构成（仅引用输入摘要或 SSOT 里明确出现的占比或主力业务，严禁编造不存在的百分比）、具体产品型号/技术代际/药物管线/平台名称、核心客户或渠道与定价权/切换成本。用 2 至 3 句直白大白话，绝不写空洞卖方套话。
3. `col4_qual`（对应列 4「盈利质量、关键风险与验证节点」，55 至 105 字，严格禁止写任何股价涨幅或波段）：
   - 先写实数盈利质量（严格取自输入 `xbrl` / `yf_metrics` / `ssot`：GAAP 毛利率、营业利润率、TTM 自由现金流或扣 SBC 现金流、SBC 占收比、现金对比总债，缺哪项就略过绝不编数）；再写最核心的 1 至 2 个真实风险（客户集中、SBC 稀释、并购商誉负债、专利悬崖、烧钱亏损或产能过剩）；最后写下一个可证伪验证节点（含 `next_earnings_date` 若有）。
4. `col5_fin`（对应列 5「经营阶段、财报体量与买方定位」，50 至 95 字）：
   - 先报硬体量（严格取自 `xbrl` / `yf_metrics`：TTM 营收与净利或最新季报 `q_end` 营收同比与净利，单位统一写 B 或 M 美元但不写美元符号，例如 `TTM营收130.5B、净利72.8B`，缺 XBRL 时用 `yf_metrics.rev_b` 与 `pe_ttm` 或明说未披露）；再给一句直白买方定位（凡 `ssot` 非空必须严格对齐其 `f9_tier` T1 至 T4、`verdict` 与 `bear_downside_pct` 四成熊市门结论；无 `ssot` 则结合 `v4_score` 与商业化阶段给直白判断，严禁卖方目标价）。

硬性语言与零伪造红线：
- 所有数字 100% 源于 `{in_p}`，绝不凭记忆乱填营收、毛利率或市占率数字。
- 严禁出现任何股票涨跌幅（如 +35%、近3月大涨等）。
- 严禁连字符 `-`（范围写 `至`，负数写 `负` 或 `亏`，日期写 `2027/02/25`）、破折号 `—`/`——`、感叹号 `!`/`！`、美元符号 `$`、繁体字、以及黑话怪比喻（生态/引擎/底座/底盘/闭环/抓手/赋能/排雷/铁律/铁证/落盘/冒烟/SSOT/D8/D15）。外企一律保留英文原名（如 Nvidia、TSMC、Eli Lilly、Roche）。

输出要求：
将 `{{"shard_id":"{sid}","rows":[{{"ticker":"...","col2_pos":"...","col3_biz":"...","col4_qual":"...","col5_fin":"..."}},...]}}` 写入 `{out_p}`。写入后用 Python 校验：`len(rows)=={cnt}`、所有 ticker 100% 匹配输入、四个字段全部非空、且全局零违禁字符（`-` 若出现在纯中文句中需清掉，允许英文专名如 `S&P` 或 `Co-op` 除外，严禁 `—`/`!`/`$`），校验通过后调用 `finish`。"""


phase(f"V2.2 Rich 5-Col Tables [{owner}] ({len(todo)} shards)")
res = await parallel(
    todo,
    lambda sh: agent(build_prompt(sh), schema=SCHEMA, role=f"Rich5C {sh['shard_id']}", model="pro"),
)
print(json.dumps({"owner": owner, "completed": len(res), "details": res}, ensure_ascii=False))
