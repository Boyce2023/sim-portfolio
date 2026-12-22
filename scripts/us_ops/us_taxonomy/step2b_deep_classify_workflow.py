#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2B: Dynamic run_workflow orchestrating parallel deep per-stock analysts across all shards."""
import json
import os

MANIFEST_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/shards_manifest.json"
OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/shards_out"
BLUEPRINT_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/us_ops/us_taxonomy/taxonomy_blueprint.py"
os.makedirs(OUT_DIR, exist_ok=True)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    manifest = json.load(f)

shards = manifest["shards"]
# Only run shards not yet written cleanly (supports seamless resume)
todo = [s for s in shards if not os.path.exists(os.path.join(OUT_DIR, f"{s['shard_id']}.json"))]
log(f"Total shards={len(shards)} | todo={len(todo)} | total_stocks={manifest['total_analyst_stocks']}")

SCHEMA = {
    "type": "object",
    "properties": {
        "shard_id": {"type": "string"},
        "out_path": {"type": "string"},
        "stocks_processed": {"type": "integer"},
        "promoted_1b_5b_count": {"type": "integer"},
        "reassigned_book_count": {"type": "integer"},
        "notable_findings": {"type": "string"},
    },
    "required": ["shard_id", "out_path", "stocks_processed", "promoted_1b_5b_count"],
}


def build_prompt(sh):
    sid = sh["shard_id"]
    in_path = sh["path"]
    out_path = os.path.join(OUT_DIR, f"{sid}.json")
    return f"""你是东方港湾美股与全球多空资深行业分析师。请完成分片 `{sid}`（共 {sh['count']} 只股票）的逐只深度业务核验与赛道归类。

核心底线（Buwen 亲口要求）：
1. 必须真正读懂每一只股票的一手 `business_summary`、`industry_yf`、财务指标和 `research_bottleneck_summary`，严禁照搬交易所 GICS 标签猜行业（比如 MOD 是数据中心液冷不是汽配，IREN/CIFR 是算力电力不是金融，ASTS/PL 是商业航天不是广电）。
2. 先读取 `{BLUEPRINT_PATH}` 掌握全部 7 本分册（B01至B07）和全部 64 个标准 `pool_id`（区分 `oligopoly` 寡头池与 `ecosystem` 生态池）。如果某只股票的真实主营属于其他分册，请直接改派到它真正所属的 `book_id` 与 `pool_id`，绝不硬塞错池。
3. 再完整读取输入文件 `{in_path}` 中的全部 {sh['count']} 只股票。
4. 逐只输出精准买方思考（不得漏掉任何一只输入股票，不得敷衍套模板）：
   - `ticker`: 原始代码（原样保留）
   - `book_id`: 唯一主分册（B01至B07）
   - `pool_id`: 唯一主细池 ID（必须严格匹配 `taxonomy_blueprint.py` 里的 64 个 `pool_id` 之一；若遇到债券型封闭基金/优先票据/婴儿债/空壳 SPAC 如 BCAT、ECAT、BEPH、BEPI、PDO、AQNB、ENJ 等非经营性股票，一律归入 `UNASSIGNED_PARKING` 且 `tier_tag` 标为 `BASE_1B_5B_MONITOR`，绝不混入实业核心池）
   - `tier_tag`:
     * 若 `input_candidate_type` 是 `GLOBAL_CORE` -> 写 `GLOBAL_CORE_NODE`
     * 若 `mcap_b >= 25` -> 写 `CORE_25B+`
     * 若 `5 <= mcap_b < 25` -> 写 `CORE_5B_25B`
     * 若 `1 <= mcap_b < 5`（`EVAL_1B_5B_PROMOTE`）-> 严格判断是否值得提级进核心层：如果是细分硬瓶颈核心或稀缺纯正标的（如 OKLO/SMR/AAOI/RGTI/QBTS/JOBY/ACHR/LUNR/PL/RDW/NEO/RXRX/CIFR/CLSK/FLNC/UEC/UUUU 等）或增速>=30%具真实产品壁垒，写 `PROMOTED_1B_5B` 并写清提级理由；若是普通地方小公司/无特色二三线，写 `BASE_1B_5B_MONITOR`
   - `secondary_cross_chain`: 跨链关联标签列表（可空数组，绝不重复主归属）
   - `what_it_does_cn`: 25至55字大白话，说清这家公司到底卖什么产品/服务、客户是谁、靠什么赚钱（严禁「领先的解决方案提供商」这类空话，严禁连字符、破折号、感叹号、美元符号和黑话）
   - `bottleneck_or_moat_cn`: 20至45字大白话，说清它的真实供给瓶颈/定价权，或者直白指出它没有壁垒/纯周期/人力外包
   - `key_watch_or_trap_cn`: 15至40字大白话，点出最核心的证伪点、周期顶风险、高SBC或会计注意点
   - `promote_reason_cn`: 仅当 `tier_tag == "PROMOTED_1B_5B"` 时填一句提级理由，否则填 `""`

执行要求：
- 一次性把完整 JSON 数组写成字典 `{{"shard_id": "{sid}", "stocks": [...]}}` 保存到 `{out_path}`（必须是合法 UTF-8 JSON，且 `len(stocks) == {sh['count']}`）。
- 写完后用 Python 一行校验 `json.load` 通过、数量一致、每只股票的 `pool_id` 合法、无空 `what_it_does_cn`、且无违禁符号（`-`/`—`/`！`/`$`）。
- 严禁调用网络爬虫或 `yfinance`，严禁修改输入文件或脚本；全靠读取上述两个本地文件完成深度判断并调用 `finish` 返回精炼统计。"""


# Run in controlled waves of 6 parallel Pro-tier analysts for deep per-stock thinking
WAVE_SIZE = 6
all_results = []
for w_idx in range(0, len(todo), WAVE_SIZE):
    wave = todo[w_idx:w_idx + WAVE_SIZE]
    phase(f"DeepClassify Wave {w_idx // WAVE_SIZE + 1} ({len(wave)} shards)")
    res = await parallel(
        wave,
        lambda sh: agent(
            build_prompt(sh),
            schema=SCHEMA,
            role=f"US Analyst {sh['shard_id']} ({sh['count']}stk)",
            model="pro",
        ),
    )
    all_results.extend(res)
    log(f"Wave {w_idx // WAVE_SIZE + 1} done: {[r['shard_id'] + ':' + str(r['stocks_processed']) for r in res]}")

log(f"ALL WAVES COMPLETED: {len(all_results)} shards processed.")
print(json.dumps({"completed_shards": len(all_results), "total_processed": sum(r["stocks_processed"] for r in all_results), "total_promoted": sum(r["promoted_1b_5b_count"] for r in all_results)}, ensure_ascii=False))
