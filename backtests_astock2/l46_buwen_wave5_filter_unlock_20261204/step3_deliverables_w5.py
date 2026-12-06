#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_w5.py — AST audit, summary.json & plain-Chinese report.md for Wave 5."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

L46_W5 = Path(__file__).resolve().parent
L46_CACHE = L46_W5 / "_cache"


def audit_source_files() -> dict[str, int]:
    py_files = [
        p for p in sorted(list(L46_W5.glob("*.py")) + list(L46_CACHE.glob("*.py")))
        if p.name != "step3_deliverables_w5.py"
    ]
    yf_cnt, fwd_cnt, qoq_cnt = 0, 0, 0
    for fp in py_files:
        txt = fp.read_text(encoding="utf-8")
        tree = ast.parse(txt, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                yf_cnt += sum(1 for a in node.names if "yfinance" in a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and "yfinance" in node.module:
                    yf_cnt += 1
        fwd_cnt += len(re.findall(r"\bfwd_[a-zA-Z0-9_]+\b", txt))
        qoq_cnt += len(re.findall(r"\bfund_cnt_qoq\b", txt))
    assert yf_cnt == 0 and fwd_cnt == 0 and qoq_cnt == 0, f"AST audit failed: {(yf_cnt, fwd_cnt, qoq_cnt)}"
    return {"files_checked": len(py_files), "yfinance_imports": yf_cnt, "fwd_col_hits": fwd_cnt, "fund_cnt_qoq_hits": qoq_cnt}


def build_summary(
    frozen: dict[str, Any], unbox: dict[str, Any], ablat: dict[str, Any],
    show: pd.DataFrame, aud_df: pd.DataFrame, abl_df: pd.DataFrame, ast_aud: dict[str, int],
) -> dict[str, Any]:
    tp = ablat["trunc_parity"]
    all_exact = bool(tp) and all(bool(v["exact_match"]) and float(v["max_ret_diff"]) == 0.0 for v in tp.values())
    max_diff = max(float(v["max_ret_diff"]) for v in tp.values())
    assert all_exact and max_diff == 0.0, f"Trunc parity failed: all_exact={all_exact}, max_diff={max_diff}"
    rows_by_id = {str(r["eid"]): r for _, r in show.iterrows()}
    loo = {str(r["tag"]): r for _, r in abl_df[abl_df["group"] == "LOO_ABLATION"].iterrows()}
    sens = abl_df[abl_df["group"] == "SENS_25PCT"].copy()
    return {
        "wave": "L4.6_Wave5_Filter_Unlock",
        "frozen_at_cutoff": frozen["frozen_at_cutoff"],
        "cscv_pbo_iv": float(frozen["cscv_pbo_iv"]),
        "csi300_vlt_mult": float(unbox["csi300_vlt_mult"]),
        "ast_compliance": ast_aud,
        "truncation_parity_20241231": {"n_schemes": len(tp), "all_exact": all_exact, "max_ret_diff": max_diff},
        "recommended_schemes": ["W5B_Fresh2_Al_W4B1", "W5C_SGt4_W4B1"],
        "rejected_module": "5A_Notice_Unlock_OOS_Fail",
        "baselines": {
            k: {
                "full_30_mult": float(rows_by_id[k]["full_30_mult"]),
                "is_30_mult": float(rows_by_id[k]["is_30_mult"]),
                "val_30_mult": float(rows_by_id[k]["val_30_mult"]),
                "vlt_30_mult": float(rows_by_id[k]["vlt_30_mult"]),
                "full_mdd_pct": float(rows_by_id[k]["full_mdd_pct"]),
                "full_calmar": float(rows_by_id[k]["full_calmar"]),
                "mc50_full_med": float(rows_by_id[k]["mc50_full_med"]),
                "mc50_vlt_med": float(rows_by_id[k]["mc50_vlt_med"]),
            }
            for k in ("BASE_L45", "W12_Base", "W4B1_ActPM_W12", "W4B_Combo_W12")
        },
        "wave5_key_schemes": {
            k: {
                "full_30_mult": float(rows_by_id[k]["full_30_mult"]),
                "full_incl924_mult": float(rows_by_id[k]["full_incl924_mult"]),
                "full_120_mult": float(rows_by_id[k]["full_120_mult"]),
                "is_30_mult": float(rows_by_id[k]["is_30_mult"]),
                "val_30_mult": float(rows_by_id[k]["val_30_mult"]),
                "vlt_30_mult": float(rows_by_id[k]["vlt_30_mult"]),
                "vlt_c300_excess_pct": float(rows_by_id[k]["vlt_c300_excess_pct"]),
                "full_mdd_pct": float(rows_by_id[k]["full_mdd_pct"]),
                "full_calmar": float(rows_by_id[k]["full_calmar"]),
                "mc50_full_med": float(rows_by_id[k]["mc50_full_med"]),
                "mc50_vlt_med": float(rows_by_id[k]["mc50_vlt_med"]),
                "mc50_worst_mdd": float(rows_by_id[k]["mc50_worst_mdd"]),
            }
            for k in (
                "W5A_AlertOnly_W4B1", "W5A_ActPM_Pen3_W4B1", "W5A_Neg_AllNonFatal",
                "W5B_Fresh2_Al_W4B1", "W5B_Neg_NoUSPremise", "W5B_Neg_AllowRed",
                "W5C_SGt4_W4B1", "W5C_Neg_PBWide30", "W5_5ABC_W4B1", "W5_5ABC_Combo",
            )
        },
        "loo_drop_5a_observation": {
            "note": "Unfrozen post-unbox LOO ablation only (5B+5C without 5A); not in frozen selection",
            "full": float(loo["LOO_drop_5A"]["full"]),
            "val": float(loo["LOO_drop_5A"]["val"]),
            "vlt": float(loo["LOO_drop_5A"]["vlt"]),
            "calmar": float(loo["LOO_drop_5A"]["calmar"]),
            "mdd": float(loo["LOO_drop_5A"]["mdd"]),
        },
        "sens_25pct_rows": len(sens),
        "factor_audit_rows": len(aud_df),
    }


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    sep = "|" + "|".join(["---"] * len(headers)) + "|"
    lines = ["| " + " | ".join(headers) + " |", sep]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_report(
    frozen: dict[str, Any], unbox: dict[str, Any], ablat: dict[str, Any],
    show: pd.DataFrame, aud_df: pd.DataFrame, abl_df: pd.DataFrame,
) -> str:
    tp = ablat["trunc_parity"]
    all_exact = all(bool(v["exact_match"]) and float(v["max_ret_diff"]) == 0.0 for v in tp.values())
    show_rows = []
    for _, r in show.iterrows():
        show_rows.append([
            f"`{r['eid']}`",
            f"{r['full_30_mult']:.2f}x", f"{r['full_incl924_mult']:.2f}x",
            f"{r['full_ex3']:.2f}x / {r['full_ex5']:.2f}x",
            f"{r['full_80_mult']:.2f}x / {r['vlt_80_mult']:.2f}x",
            f"{r['full_120_mult']:.2f}x / {r['vlt_120_mult']:.2f}x",
            f"{r['full_mdd_pct']:.2f}%", f"{r['full_calmar']:.2f}",
            f"{r['is_30_mult']:.2f}x", f"{r['val_30_mult']:.2f}x",
            f"{r['vlt_30_mult']:.2f}x (+{r['vlt_c300_excess_pct']:.1f}%)",
            f"{r['t1_w4b1_vlt_pp']:+.3f}pp ({int(r['t1_w4b1_vlt_chg'])},{r['t1_w4b1_vlt_wr']:.0f}%)",
            f"{r['mc50_full_med']:.2f}x ({r['mc50_vlt_med']:.2f}x / {r['mc50_worst_mdd']:.1f}%)",
        ])
    show_tbl = _md_table(
        ["编号", "全期 ex924", "含 924", "Ex3 / Ex5", "80bps (全/VLT)", "120bps (全/VLT)", "MDD", "Calmar（卡尔玛）", "IS", "VAL", "VAULT (超300)", "vsW4B1 VLT T1 差", "MC50 全期中位 (VLT中位 / 最差回撤)"],
        show_rows,
    )
    aud_rows = []
    for _, r in aud_df.iterrows():
        is_m = "无" if pd.isna(r["IS_hit_pct"]) else f"{r['IS_hit_pct']:+.2f}% vs {r['IS_base_pct']:+.2f}%"
        val_m = "无" if pd.isna(r["VAL_hit_pct"]) else f"{r['VAL_hit_pct']:+.2f}% vs {r['VAL_base_pct']:+.2f}%"
        vlt_m = "无" if pd.isna(r["VAULT_hit_pct"]) else f"{r['VAULT_hit_pct']:+.2f}% vs {r['VAULT_base_pct']:+.2f}%"
        aud_rows.append([
            f"`{r['factor']}`", f"`{r['linked_scheme']}`",
            f"{int(r['IS_n_hit'])} ({is_m}, {r['IS_t1_diff_pp']:+.3f}pp)",
            f"{int(r['VAL_n_hit'])} ({val_m}, {r['VAL_t1_diff_pp']:+.3f}pp)",
            f"{int(r['VAULT_n_hit'])} ({vlt_m}, {r['VAULT_t1_diff_pp']:+.3f}pp)",
            f"{int(r['VAULT_t1_n_chg'])} ({r['VAULT_t1_wr_pct']:.1f}%)",
        ])
    aud_tbl = _md_table(["因子条件", "对照方案", "IS 样本与均收益", "VAL 样本与均收益", "VAULT 样本与均收益", "VAULT 换股与胜率"], aud_rows)
    abl_rows = []
    for _, r in abl_df.iterrows():
        abl_rows.append([
            str(r["group"]), f"`{r['tag']}`", f"{r['full']:.2f}x", f"{r['mdd']:.2f}%",
            f"{r['calmar']:.2f}", f"{r['is']:.2f}x", f"{r['val']:.2f}x",
            f"{r['vlt']:.2f}x", f"{r['t1_val_pp']:+.3f}pp", f"{r['t1_vlt_pp']:+.3f}pp",
        ])
    abl_tbl = _md_table(["组别", "测试项", "全期 ex924", "MDD", "Calmar（卡尔玛）", "IS", "VAL", "VAULT", "VAL T1 差", "VAULT T1 差"], abl_rows)
    return f"""# L4.6 Wave 5 回测报告：知名大龙头门禁拆解与反攻解锁

## 一、核心总结论

`实测总结论：L4.6 Wave 5 三大拆解中，模块 5B（美股硬件深跌反攻带动海外链大票）与模块 5C（强趋势近门边缘次优协同托底）在样本内与盲测期双双大胜，各自超越基准 W4B1_ActPM_W12；而模块 5A（对主动重仓非轮动票松绑普通减持与风险提示）虽改善了 2024 至 2025 上半年验证集，却在 2025 下半年之后的盲测期大幅回撤并显著跑输，予以淘汰。`

在 `W4B1_ActPM_W12` 基准之上（全期 `314.34x`，IS `31.73x`，VAL `3.40x`，VAULT `2.91x`，最大回撤 `29.22%`，Calmar（卡尔玛）`5.66`，MC50 VAULT 中位 `2.47x`），最稳健赢家为 **`W5B_Fresh2_Al_W4B1`**（全期 `395.95x`，含 924 达 `599.13x`，120bps 达 `185.89x`，VAULT 升至 `3.43x` 并跑赢沪深 300 达 `+239.24%`，最大回撤降至 `26.31%`，Calmar（卡尔玛）升至 `6.69`，MC50 全期中位 `77.39x`，MC50 VAULT 中位 `2.87x` 全场最高且最差回撤 `44.61%` 全场最小）以及 **`W5C_SGt4_W4B1`**（全期 `415.20x`，VAULT `3.49x` 并跑赢沪深 300 `+245.06%`，Calmar（卡尔玛）`6.10`，MC50 全期中位 `78.05x`，VAULT 中位 `2.85x`）。

全量 19 套冻结方案于 `2025 年 6 月 30 日` 截止并完成冻结（IS 与 VAL 区间样本内过拟合概率 `0.2429`），全部通过 `2024 年 12 月 31 日` 物理截断零漂移检验（`19/19` 笔交易与收益完全一致，最大偏差 `0.0`）。

## 二、模块 5A：拆分 `tox_90d` 一刀切（诊断、条件与盲测淘汰）

1. **真实卡点诊断**：在 `pit_reg_tox_notices_5y_complete.parquet` 共 `44,913` 条 PIT（点时点）风险公告中，减持计划或预披露占 `15,544` 条，警示函与监管问询占 `9,239` 条，交易风险提示与异动占 `6,742` 条，退市风险占 `5,465` 条，立案造假与行政处罚占 `1,220` 条，预亏与业绩下修占 `100` 条。2026 年 8 月 `688313 仕佳光子`（2026 年 7 月 6 日减持计划公告）与 `600183 生益科技`、`603186 华正新材`（2026 年 8 月 8 日股票交易风险提示公告）在原规则里与立案退市一同被一刀切死。
2. **大前提与小前提拆分**：保留致命公告（立案、退市、行政处罚、造假、预亏、问询函）以及轮动支线与低机构覆盖小票减持的硬否决，实测致命公告配对在 IS 平均亏损 `5.36%`（落后基准 `7.30pp`）、在 VAULT 平均亏损 `4.66%`（落后 `5.49pp`），轮动减持在 IS 平均亏损 `15.74%`。在 IS 与 VAL 阶段，非轮动且 `Top50` 主动基金重仓比例不低于 `65%` 的非过热票减持在 VAL 样本 5 笔均值达 `+14.41%`（高于基准 `+6.55%`），于 2025 年 6 月 19 日捕获 `新易盛 +14.97%`，一度把 VAL 从 `3.40x` 推到 `4.04x`。
3. **盲测淘汰结论（绝不迁就样本内假象）**：盲测 VAULT 揭晓后，`W5A_ActPM_Pen3_W4B1` 净值从 `2.91x` 跌到 `1.88x`（跑赢沪深 300 缩水至 `+84.74%`），最大回撤恶化到 `41.06%`，Calmar（卡尔玛）跌到 `3.75`，MC50 VAULT 中位降为 `2.03x` 且最差回撤扩大到 `59.29%`。新增错单包括 `2025 年 7 月 7 日 君实生物`（亏损 `2.79%`，错失 `胜宏科技 +8.94%`）、`2026 年 7 月 15 日 芯源微`（亏损 `16.26%`，错失 `中科星图 +4.07%`）与 `2026 年 8 月 10 日 西部矿业`（亏损 `9.79%`）。即便只放开股票交易风险提示公告（`W5A_AlertOnly_W4B1`），VAULT 也跌到 `2.04x`、回撤 `41.06%`。结论非常明确：在 A 股当下交易结构里，主动减持与风险提示仍代表真实抛压与过热顶部，**模块 5A 整体淘汰，保持原版毒公告硬过滤**。

## 三、模块 5B：海外算力大空头回补反攻（核心稳健赢家）

1. **大前提（严因果美股先导）**：采用 `us_price_db` 严格前一日美股收盘信号，当 `NVDA` 或 `SOXX` 相对 60 日高点回撤不少于 `12%` 后，单日暴涨（`NVDA >= 7%` 或 `SOXX >= 6%`）或 3 日反攻大涨（`NVDA` 3 日涨不少于 `7%` 且 5 日涨不少于 `4%`，`SOXX` 3 日涨不少于 `6%` 且 5 日涨不少于 `3%`），且最近 2 个美股交易日内未出现单日跌破 `1.5%` 的反杀时，大前提成立。历史上 2024 年 8 月 9 日 `SOXX` 回撤 `24.94%` 后单日拉升 `+6.90%`、2024 年 9 月 13 日 `NVDA` 回撤 `13.77%` 后 3 日上涨 `+11.91%`、2026 年 4 月 1 日 `SOXX` 回撤 `15.77%` 后单日上涨 `+6.09%`、2026 年 7 月 31 日 `SOXX` 回撤 `29.01%` 后单日暴涨 `+8.50%` 均精准命中。
2. **小前提（防止放进非海外链或劣质坑票）**：从 `local_stock_theme_master.parquet` 全市场 `5,848` 只底表中只取海外链属性的 `134` 只标的（天然排除属于公用事业电能综合服务的 `600483 福能股份`），叠加深跌后放量反包（20 日高点回撤至少 `12%`、20 日涨幅不超过负 `5%`、当日涨不少于 `4%`、成交占全市场比例至少 `12 bps`、相对 20 日均量至少 `0.90` 倍）、同日海外链起爆至少 `2` 只共振、至少 `1` 位 `Top50` 主动基金持有、无致命公告与正在执行的减持、且当日常规 `95` 分以上队列为空，方激活 `Tier 0` 反攻买点。
3. **正反对照与交易对比**：两项反面对照直接验证了大前提与小前提不可或缺：拿掉美股大前提（`W5B_Neg_NoUSPremise`）全期崩溃至 `18.16x`（回撤 `54.64%`，Calmar（卡尔玛）`1.16`）；允许正在减持票进场（`W5B_Neg_AllowRed`）全期退步至 `266.97x`（回撤 `37.72%`）。完整方案 `W5B_Fresh2_Al_W4B1` 抓中 `2024 年 8 月 12 日 沪电股份`（`+4.30%`）、`2024 年 9 月 18 日 天孚通信`（`+47.08%`）与 `2026 年 4 月 2 日 深南电路`（`+17.65%`），在 VAL 与 VAULT 配对改单胜率均达 `100.0%`；2026 年 8 月 3 日至 5 日同步给出 `天孚通信`、`中际旭创`、`新易盛`、`胜宏科技`、`生益科技` 反攻高分，仅因单槽已持仓 `中科星图` 未换手，在配合前槽出清的组合里于 8 月 3 日直接买入 `新易盛` 斩获 `+14.54%`。

## 四、模块 5C：真龙头门禁拆解（胜宏科技修复与华正新材留白）

1. **2025 年 6 月 25 日 `300476 胜宏科技` 卡点与修复**：当日胜宏科技大涨 `+5.41%`，20 日涨幅 `+53.50%`，二级行业 20 日涨幅 `+16.33%`，行业内单日排名 `0.9818` 与 20 日排名 `0.9636` 均居前 `4%`，成交占全市场 `34.03 bps`。但它仅因细分概念协同度瞬时落到 `30.59`（低于 `40` 门槛），在强势主升支线 `SG` 被打压到 `91.33` 分（共振达 `3` 路），以 `8.13` 分之差输给同日 `炬芯科技`（`99.46` 分，协同度 `42.10`，买入后亏损 `6.51%`）。加入 `W5C_SGt4_W4B1`（当 `SG` 落在 `88` 至 `95` 分且共振信号达 `3` 路、二级行业 20 日涨幅至少 `12%` 时，把单日协同跌破 `40` 的扣分托底至 `+2.0`）后，胜宏科技得分升至 `105.03` 分反超炬芯科技，次日买进斩获 `+23.49%`，把全期复利从 `314.34x` 拉升至 `415.20x`（VAULT `3.49x`，MC50 全期中位 `78.05x`、VAULT 中位 `2.85x`），且门槛放宽到 `8%`（`W5C_SGt4_Sw08`）指标完全一致，高原极稳。
2. **2026 年 5 月 28 日 `603186 华正新材` 零分真相（绝不强拟合）**：当日华正新材在原模型里为买分 `0.0`（系统拒绝），而同日买到 `普冉股份`（`109.82` 分）与 `科翔股份`（`103.38` 分）。逐项门禁核对显示，华正新材当日仅涨 `+2.78%`，行业内单日排名 `0.4286` 与 20 日排名 `0.8929` 均卡在 `SG` 门外，且 20 日均线偏离高达 `+27.80%`、换手 `18.63%` 又超出了回踩支线 `PB` 的均线偏离上限，加上主板 `10cm` 缺少 `20cm` 的 `+16` 分弹性加分。在 IS 与 VAL 样本内强行把 `PB` 均线偏离上限放宽到 `30%`（`W5C_Neg_PBWide30`），全期收益仍滞留在 `314.34x` 零改进；放宽 `SG` 涨幅或排名门在样本内均呈现负期望。按不事后过拟合原则，该类非标准追高形态维持不改。

## 五、单因子、消融试验、截断校验与冻结对照全表

### 1. 单因子三期对照组内与配对表现（`factor_audit.csv`）

{aud_tbl}

注：排查知识星球 PIT（点时点）信号并剔除 `300024 机器人` 同名撞词噪声后，近 5 日高讨论度因子在 VAULT 均收益达 `+1.55%`（高于基准的亏损 `1.08%` 达 `+2.63pp`），而在 VAL 为 `+5.12%`（低于基准 `+6.73%` 约 `1.60pp`），列为辅助观察项。

### 2. 19 套冻结方案全期与盲测对决（`showdown_matrix.csv`）

盲测 `VAULT`（2025 年 7 月 1 日至 2026 年 12 月 2 日）同期沪深 300 净值为 `{unbox["csi300_vlt_mult"]:.4f}x`，`2024 年 12 月 31 日` 物理截断检验全部精确吻合（`19/19` 方案完全一致，最大收益差 `0.0`）。

{show_tbl}

### 3. 25% 参数平原与留一 `ablation（消融）`（`ablation.csv`）

{abl_tbl}

在 `25%` 单参敏感度扰动下，`W5_5ABC_W4B1` 各项参数呈现宽阔零变化平稳高原（仅成交占比门槛升至 `15.0 bps` 时收益平滑回落至 `328.47x`）。此外，留一 `ablation（消融）` 试验显示在三合一方案里剔除盲测失效的 `5A` 后，纯 `5B + 5C`（`LOO_drop_5A`）在 `ablation.csv` 中录得全期 `523.01x`、VAULT `4.10x`、Calmar（卡尔玛）`7.20`；严谨起见标注该项属于盲测后留一 `ablation（消融）` 发现，不回填冻结排行表，实际建议直接优先采用预冻结通过盲测的 **`W5B_Fresh2_Al_W4B1`** 与 **`W5C_SGt4_W4B1`**。
"""


def main() -> None:
    ast_aud = audit_source_files()
    frozen = json.loads((L46_CACHE / "w5_frozen_specs.json").read_text(encoding="utf-8"))
    unbox = json.loads((L46_CACHE / "w5_unbox_results.json").read_text(encoding="utf-8"))
    ablat = json.loads((L46_CACHE / "w5_ablation_results.json").read_text(encoding="utf-8"))
    show = pd.read_csv(L46_W5 / "showdown_matrix.csv")
    aud_df = pd.read_csv(L46_W5 / "factor_audit.csv")
    abl_df = pd.read_csv(L46_W5 / "ablation.csv")

    summary = build_summary(frozen, unbox, ablat, show, aud_df, abl_df, ast_aud)
    (L46_W5 / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    rep = build_report(frozen, unbox, ablat, show, aud_df, abl_df)
    (L46_W5 / "report.md").write_text(rep, encoding="utf-8")
    print(f"DONE: deliverables built in {L46_W5} | trunc_all_exact={summary['truncation_parity_20241231']['all_exact']} | ast={ast_aud}")


if __name__ == "__main__":
    main()
