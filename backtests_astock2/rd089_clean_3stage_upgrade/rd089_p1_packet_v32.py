#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD089 Stage 1-2A: Packet V3.2 (Complete Clean 6-Feed Overnight + Full Objective Facts + ZERO Hardcoded Limits in Prompt)."""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
PANEL_PQ = RD088 / "rd088_217track_2y_panel.parquet"
PKT_V2_JSON = RD086 / "_cache_rd086_packets_v2.json"

STALE_FLASH_RE = re.compile(r"(?:美元定存|美联储观察|降息25个基点的概率|加息25个基点的概率|联邦基金利率目标区间)")

PROMPT_V32 = """你是一位顶级的 A 股全行业买方策略分析师，专职研判次日开盘（T+1）可买介入后、未来 5 至 15 个交易日最具主升浪爆发力的极细行业赛道（217 条最新精洗审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话）。

【核心研判原则（基于完整客观事实做第一性原理买方判断，不套机械死阈值）】
你的任务是站在「次日 09:10 隔夜前视镜」选出开盘买入后、未来 5 至 15 天最具持续主升弹性的极细赛道：
1. 彻底零行业偏见，平等审阅「独立表 A（科技与电新）」与「独立表 B（非科技独立阵营）」，哪个阵营真有主线爆发力就选哪个。
2. 综合盘面与筹码结构做独立判断（数据包已完整提供放量倍数 rel_vr、内部龙头分化度 t0_std、60 日趋势 r60、公募季度增减配 fqoq、成交占比、融资净买 rz、拉萨散户占比 lasa、美股 5 日映射 us5d 与 10 日互动易调研 ir10）：
   - 优先寻找「有新催化或强产业趋势 + 有清晰领涨龙头带队 + 筹码与拥挤度仍在健康承接期、有后续接力空间」的真主线。
   - 警惕已经明显透支高潮、全市场极度拥挤、或散户集中接盘的末端赛道；也不要只因为「跌多了」去硬赌无资金无催化的冷门补涨。
   - 结合隔夜至今晨的完整快讯、知识星球、公告、研报与美股隔夜走势做交叉印证；如果隔夜出现明确逻辑反转或利空证伪，果断降级原主线。
3. 回避池 `avoid_tracks` 纪律：只回避出现明确利空证伪、连续阴跌无资金承接、或明显高位爆量透支接盘的细池。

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


def build_v32_packets() -> dict[str, dict]:
    pkts_v2 = json.loads(PKT_V2_JSON.read_text(encoding="utf-8"))
    panel = pd.read_parquet(PANEL_PQ)
    by_dt_lid, us_by_dt = {}, {}
    for dt, grp in panel.groupby("tdt", sort=False):
        by_dt_lid[str(dt)] = {
            r.lid: (
                f"rel_vr={r.rel_vr:.2f}x|std={r.t0_std:.1f}|r60={r.r60:+.0f}%|"
                f"fqoq={r.f_qoq:+.1f}|rz={r.rz_bps:+.0f}bp|lasa={r.lasa_pct:.0f}%|us5d={r.us_r5:+.1f}%|ir10={int(r.ir_10d)}"
            )
            for r in grp.itertuples(index=False)
        }
        us_segs = []
        for lbl, l1_nm in (
            ("AI光模块", "海外AI算力与光模块"), ("半导体", "半导体设备材料与先进封装"),
            ("电网核电", "储能与电网出海"), ("机器人", "人形机器人与具身智能"),
            ("创新药", "创新药与CXO"), ("贵金属", "黄金与白银贵金属"), ("铜铝", "铜铝工业金属"), ("油气", "煤炭油气与能源开采"),
        ):
            sub = grp[grp["l1"] == l1_nm]
            if not sub.empty:
                us_segs.append(f"{lbl}(1日{sub['us_r1'].iloc[0]:+.1f}%/5日{sub['us_r5'].iloc[0]:+.1f}%)")
        us_by_dt[str(dt)] = " | ".join(us_segs)

    pkts: dict[str, dict] = {}
    for dt, pkt in pkts_v2.items():
        l_info = by_dt_lid.get(dt, {})
        new_lines, in_ov, kept = [], False, 0
        for ln in pkt["packet_text"].splitlines():
            if ln.startswith("- 风格资金结构：") and us_by_dt.get(dt):
                new_lines += [ln, f"- 隔夜美股映射（严格截至次日05:00收盘）：{us_by_dt[dt]}"]
                continue
            if ln.startswith("ID|L1::L3|"):
                new_lines.append(ln + "|rel_vr|t0_std|r60|fqoq|rz_bps|lasa%|us5d|ir10")
                continue
            if ln.startswith("L3_") and "|" in ln:
                extra = l_info.get(ln.split("|", 1)[0].strip())
                new_lines.append(ln + "|" + extra if extra else ln)
                continue
            if ln.startswith("- 隔夜至今晨重磅快讯"):
                in_ov, kept = True, 0; new_lines.append(ln); continue
            if in_ov:
                if ln.startswith("- "):
                    in_ov = False; new_lines.append(ln)
                elif not STALE_FLASH_RE.search(ln) and kept < 6:
                    new_lines.append(ln); kept += 1
                continue
            new_lines.append(ln)
        new_txt = "\n".join(new_lines)
        pkts[dt] = {**pkt, "packet_text": new_txt, "byte_len": len(new_txt.encode("utf-8"))}
    out_p = OUT / "_cache_rd089_packets_v32.json"
    out_p.write_text(json.dumps(pkts, ensure_ascii=False), encoding="utf-8")
    print(f"Built {len(pkts)} V3.2 packets -> {out_p.name} (avg bytes={int(np.mean([x['byte_len'] for x in pkts.values()]))})")
    return pkts


if __name__ == "__main__":
    build_v32_packets()
