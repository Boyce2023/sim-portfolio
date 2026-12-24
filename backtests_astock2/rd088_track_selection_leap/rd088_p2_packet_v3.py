#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD088 Part 2A: Packet V3 (Injects rel_vr/t0_std/r20/rz_bps/lasa%/us5d/ir10 + US Overnight Chain Snapshot + Clean V2.1 Overnight)."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = Path(__file__).resolve().parent
for _p in (RD086, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PANEL_PQ = RD088 / "rd088_217track_2y_panel.parquet"
PKT_V2_JSON = RD086 / "_cache_rd086_packets_v2.json"

STALE_FLASH_RE = re.compile(r"(?:美元定存|美联储观察|降息25个基点的概率|加息25个基点的概率|联邦基金利率目标区间)")

PROMPT_V3 = """你是一位顶级的 A 股全行业买方策略分析师，专职研判次日开盘（T+1）可买介入后、未来 5 至 15 个交易日最具主升浪爆发力的极细行业赛道（217 条最新精洗审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话）。

【核心研判原则与最高红线（基于 2 年全量实证，必须严格遵守）】
你的任务是站在「次日 09:10 隔夜前视镜」选出开盘买入后、未来 5 至 15 天最具持续主升弹性的极细赛道：
1. **彻底零行业偏见，平等审阅「独立表 A（科技与电新）」与「独立表 B（非科技独立阵营）」**。
2. **严守 4 条 2 年实证主线结构铁律（防追高潮、防接盘）**：
   - **黄金启动放量带**：优先选择**相对大盘放量倍数 `rel_vr` 处于 `1.1x 至 2.3x` 的健康启动赛道**；**严禁把 `rel_vr >= 3.0x` 的单日爆量高潮细池或涨停家数 `>= 4` 只且全员暴涨的极端一致性高潮细池排在第 1 名**（历史 2 年 8 个季度全亏）。
   - **内部真龙分化与低拥挤度**：优先选择**内部收益分化度 `t0_std >= 3.5`（有清晰领涨龙头而非平均普涨）+ 全A成交占比 `< 2.5%`（尚未过度拥挤）+ 龙虎榜拉萨散户占比 `lasa < 15%` + 融资净买 `rz > 0`（杠杆真金白银流入）**的细池；**警惕 `全A占比 >= 3.0%` 或 `lasa >= 15%` 的高拥挤接盘细池**。
   - **催化新鲜度与海外映射**：结合隔夜重磅快讯、隔夜知识星球、隔夜公告、10 日机构调研（`ir`）与美股 5 日产业链映射（`us5d`）做交叉确认；若隔夜出现明确反转利空（如政策/关税/管制松动或美股龙头反抽分流），果断降级原主线。
   - **禁止超跌盲赌**：严禁以「跌多了/超跌补涨」为主要理由去选无资金、无催化、无分化的弱势赛道。
3. **回避池 `avoid_tracks` 纪律**：只回避缩量一字叠雷、或连续走弱（5日弱于大盘 + 缩量 `<0.9x` + 零涨停 + 零新催化）、或爆量高潮且散户接盘（`rel_vr>=3.0x` 且 `lasa>=15%`）的细池。

【输出与格式要求】
- 先抓住当天最核心的一两条真实矛盾，犀利简短写 150 至 280 字买方盘前笔记。
- 最后单独附上一个标准 JSON 代码块（ID 精确复制数据包里的 `L3_XXX` 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面与隔夜最核心矛盾",
  "bullish_tracks": ["L3_TOP1", "L3_TOP2", "L3_TOP3"],
  "avoid_tracks": ["L3_AVOID1", "L3_AVOID2"],
  "next_day_anchor": "一句话开盘最关键观察锚"
}
```
约束：`bullish_tracks` 选 2 至 3 条（Top 1 放首位）；`avoid_tracks` 选 2 至 3 条；严禁出现任何个股名称、个股代码或个股买卖点。"""


def build_v3_packets() -> dict[str, dict[str, Any]]:
    """Upgrade cached V2 packets in-memory with RD088 brand-new strict-PIT columns (zero slow parquet re-scan)."""
    pkts_v2 = json.loads(PKT_V2_JSON.read_text(encoding="utf-8"))
    panel = pd.read_parquet(PANEL_PQ)
    by_dt_lid = {}
    us_by_dt = {}
    for dt, grp in panel.groupby("tdt", sort=False):
        m = {}
        for r in grp.itertuples(index=False):
            m[r.lid] = (
                f"rel_vr={r.rel_vr:.2f}x|std={r.t0_std:.1f}|r20={r.r20:+.0f}%|"
                f"rz={r.rz_bps:+.0f}bp|lasa={r.lasa_pct:.0f}%|us5d={r.us_r5:+.1f}%|ir10={int(r.ir_10d)}"
            )
        by_dt_lid[str(dt)] = m
        # Build compact 1-line US overnight 5d & 1d supply-chain summary
        us_segs = []
        for lbl, l1_nm in (
            ("AI光模块", "海外AI算力与光模块"), ("半导体", "半导体设备材料与先进封装"),
            ("电网核电", "储能与电网出海"), ("机器人", "人形机器人与具身智能"),
            ("创新药", "创新药与CXO"), ("贵金属", "黄金与白银贵金属"), ("铜铝稀土", "铜铝工业金属"), ("油气", "煤炭油气与能源开采"),
        ):
            sub = grp[grp["l1"] == l1_nm]
            if not sub.empty:
                us_segs.append(f"{lbl}(1日{sub['us_r1'].iloc[0]:+.1f}%/5日{sub['us_r5'].iloc[0]:+.1f}%)")
        us_by_dt[str(dt)] = " | ".join(us_segs)

    pkts_v3: dict[str, dict[str, Any]] = {}
    for dt, pkt in pkts_v2.items():
        txt = pkt["packet_text"]
        l_info = by_dt_lid.get(dt, {})
        lines = txt.splitlines()
        new_lines = []
        in_ov_flash = False
        ov_flash_kept = 0
        for ln in lines:
            # 1) Inject US overnight snapshot right after 市场广度
            if ln.startswith("- 风格资金结构：") and dt in us_by_dt and us_by_dt[dt]:
                new_lines.append(ln)
                new_lines.append(f"- 隔夜美股映射（严格截至次日05:00收盘）：{us_by_dt[dt]}")
                continue
            # 2) Enrich Table A & Table B headers and rows with brand-new RD088 columns
            if ln.startswith("ID|L1::L3|"):
                new_lines.append(ln + "|rel_vr|t0_std|r20|rz_bps|lasa%|us5d|ir10")
                continue
            if ln.startswith("L3_") and "|" in ln:
                lid = ln.split("|", 1)[0].strip()
                extra = l_info.get(lid)
                if extra:
                    new_lines.append(ln + "|" + extra)
                else:
                    new_lines.append(ln)
                continue
            # 3) Clean noisy stale Fed-rate/USD-deposit filler in overnight flash and cap at 6 clean lines
            if ln.startswith("- 隔夜至今晨重磅快讯"):
                in_ov_flash = True; ov_flash_kept = 0
                new_lines.append(ln)
                continue
            if in_ov_flash:
                if ln.startswith("- "):
                    in_ov_flash = False
                    new_lines.append(ln)
                else:
                    if STALE_FLASH_RE.search(ln):
                        continue
                    if ov_flash_kept < 6:
                        new_lines.append(ln)
                        ov_flash_kept += 1
                continue
            new_lines.append(ln)
        new_txt = "\n".join(new_lines)
        pkts_v3[dt] = {**pkt, "packet_text": new_txt, "byte_len": len(new_txt.encode("utf-8"))}

    out_p = RD088 / "_cache_rd088_packets_v3.json"
    out_p.write_text(json.dumps(pkts_v3, ensure_ascii=False), encoding="utf-8")
    print(f"Built {len(pkts_v3)} V3 packets -> {out_p.name} (avg bytes={int(np.mean([x['byte_len'] for x in pkts_v3.values()]))})")
    return pkts_v3


if __name__ == "__main__":
    build_v3_packets()
