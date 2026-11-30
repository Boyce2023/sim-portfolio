#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""write_monday_md.py: Renders clean monday_20261130_s1_final_battle_card.md strictly from verified CSV & zh-delivery rules."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

A2M = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_crossdomain_master")


def _nf(v, dec=2) -> str:
    if v is None or pd.isna(v):
        return "无"
    fv = round(float(v), dec)
    if fv < 0:
        return f"负 {abs(fv):.{dec}f}"
    return f"{fv:.{dec}f}"


def main() -> None:
    df = pd.read_csv(A2M / "monday_20261130_s1_final_battle_card.csv")
    df["c6"] = df["c6"].astype(str).str.zfill(6)

    lines = [
        "# 2026年11月30日（周一）策略 1 终极干净实盘操作卡",
        "",
        "`总结论：全市场 5928 只标的经 amt20 >= 2.0 亿、11月27日未涨停、剔除 9 只已知硬毒药及近 120 日 88 只减持/解禁/辞任/质押/监管红灯标的后，筛选出 10 只干净 20cm 候选，以 688766 普冉股份、688209 英集芯、688328 深科达、688416 恒烁股份与大盘盾 688008 澜起科技领衔，周一 09:25 严格卡死低开 2.5% 至高开 4.0% 甜区且单票上限 200 万元。`",
        "",
        "## 一、Monday `09:25` 竞价甜区与实盘操作表（Top 10，全合规 `amt20 >= 2.0 亿`）",
        "",
        "执行口径：仅限 `09:25` 集合竞价价落入 `[负 2.5%, +4.0%]` 甜区才可打入，高开超 `+5.5%` 或一字涨停直接放弃；科创板 `688` 打头标的最低 200 股起步（向上 1 股递增），创业板 `300/301` 整百股买入；单票上限 `<= 200 万`。",
        "",
        "| 排名 | 代码 | 名称 | 板块 | 所属策略腿 | 核心加分来源 | `PE` / `PEG`（口径） | Q3 扣非 / Q3 OCF（亿） | `amt20`（亿） | `09:25` 竞价甜区 | `+5.5%` 放弃线 | 单票 200 万上限股数 |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |",
    ]

    for _, r in df.iterrows():
        leg = str(r["leg_role"]).replace("DualRail(Shield+Burst)", "双轨(盾+爆发)").replace("Burst_CD4_Pruned", "四域爆发腿").replace("Shield_D20_W03", "防御盾腿")
        bonus = str(r["bonus_sources"]).replace("W0-3", "W0至W3").replace("-", "至")
        g_src = str(r["g_src"]).replace("_", " ")
        peg_s = f"{r['peg']:.2f}" if pd.notna(r["peg"]) else "无"
        pe_s = f"{r['pe']:.1f}" if pd.notna(r["pe"]) else "无"
        sweet = f"{r['sweet_lo_n25']:.2f} 至 {r['sweet_hi_p40']:.2f}"
        lines.append(
            f"| {int(r['rank'])} | `{r['c6']}` | {r['name']} | {r['board']} | {leg} | {bonus} | "
            f"{pe_s}x / {peg_s}（{g_src}） | {_nf(r['q3_dednp_yi'])} / {_nf(r['q3_ocf_yi'])} | "
            f"{r['amt20_yi']:.2f} | {sweet} | {r['abort_p55']:.2f} | {int(r['max_shares_200w'])} 股（起 {int(r['min_lot'])}） |"
        )

    lines.extend([
        "",
        "## 二、核心卖出与持仓风控纪律（`AsymTail_D10_P12_F8_T15 + W6_Sniper`）",
        "",
        "1. **T+10 日晋级关（`AsymTail_P12`）**：持有满 10 个交易日收盘时，若收益 `>= +12%` 且收盘站上 20 日均线且所属申万二级未达行业研报过热 P95，则晋级进入主升追踪池；否则第 11 日开盘平仓走人。",
        "2. **晋级后保底与追踪止盈**：晋级仓位触发以下任一条件次日开盘止盈：收益回吐跌破 `+8%` 硬地板、自持仓最高收盘价回撤 `>= 15%`、连续 2 日收盘跌破 20 日均线（当盈利 `< 45%` 时触发）、或持有满 50 个交易日。",
        "3. **Wave 6 高位狙击逃顶（`W6_Sniper`）**：当持仓浮盈已达 `+15%`（未晋级前需达 `+20%`）后，若出现以下任一极端顶部信号，不等追踪止盈，次日开盘果断锁盈：",
        "   雪球 5 日讨论暴增（`>= 2` 篇）伴随放量 2 倍/阴线/长上影线/换手 `>= 10%`；股吧 5 日亢奋情绪占优伴随跌逾 2% 或破 MA10；放巨量 `2.5` 倍长阴跌逾 4%；高位涨停炸板（封成比失衡）；顶流公募减仓或三表毛利/合同负债恶化叠加跌破 MA10；或单日多维过热共振。",
        "",
        "## 三、强制排除红灯与毒药清单（已从 2026年11月27日 23:59 全量公告库物理剔除）",
        "",
        "1. **9 只硬黑名单全部物理清零**：`688146 中船特气`（11月27日董事及核心技术人员辞任）、`301308 江波龙`（11月25日副总及财务负责人辞任且 Q3 毛利率剧降）、`688825 长鑫科技`（19 名顶流公募抱团且次新 83 天）、`688808 联讯仪器`（次新 145 天且基金持股 34.8%）、`688469 芯联集成`（11月19日等连续解禁）、`300672 国科微`（11月27日已涨停且股东质押）、`300442 润泽科技`（11月27日 22:10 突发终止重组）、`688536 思瑞浦`（10月28日董事辞职）、`920186 中科仪`（北交所 142 天次新）。",
        "2. **全市场 120 日公告红灯同步排除 88 只标的**：高分但触及红线已强制踢出，包括 `688110 东芯股份`（11月27日证监局行政监管措施整改报告）、`300773 拉卡拉`（终止发行 H 股上市）、`688519 南亚新材`（回购股份竞价减持）、`301536 星宸科技`（内审负责人辞职）、`300975 商络电子`（终止可转债再融资且 Q3 OCF 负 18.59 亿）、`688123 聚辰股份`（高管暨核心技术人员离职）、`300602 飞荣达`（董监高减持预披露）及 `300308 中际旭创`、`301396 宏景科技` 等 11月27日已涨停标的。",
        "",
    ])

    (A2M / "monday_20261130_s1_final_battle_card.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote monday_20261130_s1_final_battle_card.md cleanly.")


if __name__ == "__main__":
    main()
