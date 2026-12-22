#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 Step 2B: Parallel run_workflow for Asymmetric 101-Pool Remap + 0.3B-5B Frontier Small-Cap Curation."""
import json
import os

MANIFEST_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/shards_v2_manifest.json"
OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/shards_v2_out"
BLUEPRINT_V2 = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/us_ops/us_taxonomy/taxonomy_blueprint_v2.py"
os.makedirs(OUT_DIR, exist_ok=True)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    manifest = json.load(f)

todo = [s for s in manifest["shards"] if not os.path.exists(os.path.join(OUT_DIR, f"{s['shard_id']}.json"))]
log(f"V2 total_shards={len(manifest['shards'])} | todo={len(todo)} | smallcap_cands={manifest['smallcap_candidates']}")

SCHEMA = {
    "type": "object",
    "properties": {
        "shard_id": {"type": "string"},
        "mode": {"type": "string"},
        "processed": {"type": "integer"},
        "promoted_count": {"type": "integer"},
        "summary": {"type": "string"},
    },
    "required": ["shard_id", "mode", "processed", "promoted_count"],
}


def build_remap_prompt(sh):
    sid, in_path = sh["shard_id"], sh["path"]
    out_path = os.path.join(OUT_DIR, f"{sid}.json")
    return f"""你是东方港湾美股与全球多空资深行业分析师。请完成 V2 不对称精拆重映射分片 `{sid}`（共 {sh['count']} 只已深读股票）。

任务与标准：
1. 读取 `{BLUEPRINT_V2}` 掌握全部 101 个 V2 标准 `pool_id`（区分 `FRONTIER_FINE` 极细前沿池 与 `MATURE_25B` 成熟 25B+ 对照池）。
2. 完整读取 `{in_path}` 的全部 {sh['count']} 只股票（已附 V1 `what_it_does_cn` 与 `bottleneck_or_moat_cn`）。
3. 将每一只股票精确归入最贴合其真实业务与技术路线的唯一 V2 `pool_id`：
   - 特别注意把隐藏在旧大池里的前沿硬股挖出来：如 AI 数据中心 REITs（EQIX/DLR/IRM）-> `B02_L1B_DCR`；核电/数据中心市场化 IPP（CEG/VST/TLN/NRG）-> `B02_L1A_NUC_IPP`；SMR 反应堆（OKLO/SMR）-> `B02_L1A_SMR`；铀矿浓缩（CCJ/NXE/UEC/UUUU/DNN/LEU）-> `B02_L1A_URAN`；核电监测设备（BWXT/MIR）-> `B02_L1A_NUC_EQ`；机器人（SYM/TER/NOVT/ISRG区分工业vs手术）-> `B02_L1D_ROBO` 或 `B03_L1C_SROB`；自动驾驶激光雷达（TSLA/AUR/OUST/HSAI）-> `B02_L1D_AV`；核药（LNTH）-> `B03_L1A_RAD`；基因编辑 RNA（CRSP/ALNY/IONS）-> `B03_L1A_GENE`；IT 外包咨询（ACN/IBM/INFY/CTSH/WIT）-> `B04_L1E_ITSV`；算力矿场（IREN/WULF/CIFR/CLSK/HUT/RIOT/CORZ/APLD）-> `B04_L1A_MINE`；AI Agent 数据工程（PLTR/INOD/GENI/IOT/GTLB）-> `B04_L1C_AGNT`。
   - 对每只股票输出字段：`ticker`、`pool_id`（必须严格在 `POOL_MAP_V2` 中）、`keep_even_if_below_25b`（仅当该股归入 `MATURE_25B` 池但它是极稀缺高成长全球龙头如 CAVA/ONON/DECK 才标 true，普通 5B 至 25B 传统中盘标 false 让系统自动瘦身退出飞书）。
4. 将 `{{"shard_id": "{sid}", "mode": "remap", "stocks": [...]}}` 写入 `{out_path}`，用 Python 校验 `len == {sh['count']}` 且所有 `pool_id` 合法，完成后调用 `finish`。"""


def build_smallcap_prompt(sh):
    sid, in_path = sh["shard_id"], sh["path"]
    out_path = os.path.join(OUT_DIR, f"{sid}.json")
    return f"""你是东方港湾美股前沿赛道小盘股挖掘分析师。请逐只精读 `{in_path}` 中的全部 {sh['count']} 只 `0.3B 至 5B` 候选股一手 `business_summary`。

核心目标（宁缺毋滥、不漏真前沿）：
1. 读取 `{BLUEPRINT_V2}` 掌握全部 `FRONTIER_FINE` 池（严禁把任何小股塞进 `MATURE_25B` 传统成熟池！）。
2. 逐只判断是否值得提级进美股核心前沿池：
   - **提级标准（写入 `promote=true`）**：属于 AI 算力互连、硅光 CPO、光模块、第三代半导体、量子计算、核电 SMR/铀浓缩/核燃料、固态电池/长时储能、商业航天/卫星、无人机/反无人机、eVTOL、人形/服务机器人、自动驾驶/激光雷达、算力矿场、AI Agent/语音/数据工程、基因编辑/RNA/核药/ADC/液态活检/AI 制药、锂稀土战略金属、稳定币/加密基建等**高变化前沿赛道的纯正上市标的**（例如 NNE、LTBR、ASPI、EOSE、POET、LWLG、SERV、SLDP、ENVX、QS、BEAM、NTLA、MBLY、PATH、SOUN、BBAI、AI、MARA、GLXY、RCAT、UMAC、BKSY、SPIR、ARQQ、LAC、ENPH、RUN、SEDG、STEM 等）。
   - **不提级（`promote=false`）**：普通地方商业、传统制造、普通餐厅零售、无独特技术路线的泛临床一期小药企、房地产、一般地方金融、纯壳股 -> 留在底层监控池，不要污染飞书前沿表。
3. 对**每只 `promote=true` 的股票**必须认真写清买方个股理解（严禁连字符`-`、破折号`—`、感叹号`!`、美元符号`$`和黑话如生态/引擎/底座/赋能/闭环/排雷）：
   - `ticker`, `promote` (true), `pool_id` (必须是 `FRONTIER_FINE` 池之一), `tier_tag` (`PROMOTED_03B_1B` 若 `band=="03B_1B"` 否则 `PROMOTED_1B_5B`)
   - `what_it_does_cn` (25至55字大白话，说清卖什么产品、谁买单、怎么赚钱)
   - `bottleneck_or_moat_cn` (20至45字大白话，说清技术路线或瓶颈位置)
   - `key_watch_or_trap_cn` (15至40字大白话，说清商业化/烧钱/稀释/证伪风险)
   - `promote_reason_cn` (一句提级理由)
   对 `promote=false` 的股票仅需输出 `{{"ticker": "...", "promote": false}}`。
4. 将 `{{"shard_id": "{sid}", "mode": "smallcap", "stocks": [...]}}` 写入 `{out_path}`，Python 校验 `len == {sh['count']}`、全部 `promote=true` 的 `pool_id` 合法且无违禁符号，完成后调用 `finish`。"""


WAVE_SIZE = 8
all_res = []
for i in range(0, len(todo), WAVE_SIZE):
    wave = todo[i:i + WAVE_SIZE]
    phase(f"V2 Asymmetric Wave {i // WAVE_SIZE + 1} ({len(wave)} shards)")
    res = await parallel(
        wave,
        lambda sh: agent(
            build_remap_prompt(sh) if sh["mode"] == "remap" else build_smallcap_prompt(sh),
            schema=SCHEMA,
            role=f"V2 {sh['shard_id']} ({sh['count']}stk)",
            model="pro",
        ),
    )
    all_res.extend(res)
    log(f"Wave {i // WAVE_SIZE + 1} done: {[r['shard_id'] + '(+' + str(r['promoted_count']) + ')' for r in res]}")

print(json.dumps({"completed": len(all_res), "promoted_new_smallcaps": sum(r["promoted_count"] for r in all_res)}, ensure_ascii=False))
