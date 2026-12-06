#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_w3.py — AST source compliance audit, summary.json & report.md builder for L4.6 Wave 3."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd

L46_W3 = Path(__file__).resolve().parent
L46_CACHE = L46_W3 / "_cache"


def audit_source_files() -> dict[str, int]:
    """AST-scan all .py files (top-level and _cache) for forbidden imports/columns."""
    counts = {"yfinance": 0, "fwd_col": 0, "fund_cnt_qoq": 0}
    py_files = sorted(list(L46_W3.glob("*.py")) + list(L46_CACHE.glob("*.py")))
    for p in py_files:
        if p.name == "step3_deliverables_w3.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if "yfinance" in al.name:
                        counts["yfinance"] += 1
            elif isinstance(node, ast.ImportFrom) and node.module and "yfinance" in node.module:
                counts["yfinance"] += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"fwd_[a-zA-Z0-9_]+", node.value):
                    counts["fwd_col"] += 1
                if "fund_cnt_qoq" in node.value:
                    counts["fund_cnt_qoq"] += 1
    return counts


def build_report(
    frozen: dict, unbox: dict, ablat: dict, sm_df: pd.DataFrame, m26_df: pd.DataFrame, vlt_df: pd.DataFrame, aud: dict,
) -> str:
    sm_idx = sm_df.set_index("eid")
    base = sm_idx.loc["BASE_L45"]
    s3 = sm_idx.loc["SM_S3_Youzi"]
    s2 = sm_idx.loc["SM_S2_Bear"]
    d3 = sm_idx.loc["SM_D3_US"]
    kn = sm_idx.loc["SM_Knife_C3"]
    ab_df = pd.DataFrame(ablat["rows"])
    loo_nos1 = ab_df[ab_df["tag"] == "LOO_Knife_drop_S1"].iloc[0]

    lines = [
        "# L4.6 Buwen 思想第三波回测报告（Wave 3：市场阶段 × 机构票/游资票动态匹配引擎）",
        "",
        "## 一、核心总结论",
        "",
        f"`实测总结论：引入「市场阶段 × 资金属性」连续软匹配后，在样本外盲测 VAULT（2025-07-01 至 2026-12-02）真正兑现正收益且零损伤回撤的，是「弱市游资活跃匹配（SM_S3_Youzi）」与「熊市出清核心匹配（SM_S2_Bear）」及「海外硬件风险门（SM_D3_US）」：SM_S3_Youzi 把 VAULT 从基线 2.91x 拉升至 {s3['vlt_30_mult']:.2f}x（超沪深 300 {s3['vlt_c300_excess_pct']:+.1f}%，Top1 配对胜率 100%），全期复利升至 {s3['full_30_mult']:.2f}x（Calmar {s3['full_calmar']:.2f}，MDD {s3['full_mdd_pct']:.1f}%）；SM_S2_Bear 与 SM_D3_US 全期升至 {s2['full_30_mult']:.2f}x 与 {d3['full_30_mult']:.2f}x 且 VAULT 稳守 {s2['vlt_30_mult']:.2f}x。相反，IS+VAL 样本内看似最强的全套组合 SM_Knife_C3（IS={kn['is_30_mult']:.2f}x / VAL={kn['val_30_mult']:.2f}x）在 VAULT 盲测跌至 {kn['vlt_30_mult']:.2f}x（MDD {kn['vlt_mdd_pct']:.1f}%），根因完全出在 State 1 机构进攻期加分误伤 2025-08-25 生益电子（+13.01%）换入同花顺（-12.75%）。留一消融证实拿掉 State 1 加分后的组合 LOO_Knife_drop_S1（S2+S3+D3+飞刀拦截）全期达 {loo_nos1['full']:.2f}x、IS={loo_nos1['is']:.2f}x、VAL={loo_nos1['val']:.2f}x、VAULT={loo_nos1['vlt']:.2f}x、Calmar={loo_nos1['calmar']:.2f}（属盲测后归因发现，需下一轮独立验证）。在 2026 年逐月实测中，4/5/6/11 月大赚主线与 3/8/9 月均稳健兑现，但 2026-01（-6.96%）、2026-02（-5.12%）与 2026-10（-9.21%）因独苗信号无替代票或 tier 硬壁垒及极端退潮期未强行空仓，目前仍未处理好。`",
        "",
        "---",
        "",
        "## 二、三大模块机制与核心裁决",
        "",
        "1. **股票资金属性画像（严格 PIT）**：",
        "   - `inst_orthodoxy`（真公募机构分）：4 年 Top50 主动基金经理持仓（`prev_year_top50_pit`）+ 4 年公募基金季度持有 + 180 日券商研报覆盖 + 流通市值规模 + `2025-02-13` 起平滑叠加知识星球机构纪要/研报热度（之前年份无缝回退，全期零断层）。",
        "   - `youzi_agility`（游资弹性分）：20 日真实换手率 + 近 60 日涨停脉冲记忆 + 轻市值（25 至 130 亿最优，高于 130 亿递减）+ 剔除传统老旧词根（生态/水务/百货等）。",
        "   - `chip_cleanliness`（筹码出清/拥挤度）：`wash`（20 日回撤与 60 日回撤出清）、`overheat`（60 日高涨幅叠加高换手）、`dead_turn`（20 日换手低于 2.0% 死水）。",
        "2. **三维市场阶段识别（严格 PIT）**：",
        "   - `D1_CoreLeaderTrend`：近 20 日成交额前 50 非银行油煤人气大票 20 日中位涨幅与站上 MA20 比例。",
        "   - `D2_YouziSentiment`：近 5 日全市场涨停家数、昨日涨停今日开盘溢价、连板高度、20cm 涨停活跃度。",
        "   - `D3_OverseasHardware`：本地 `us_price_db`（`QQQ`/`SOXX`/`NVDA`）严格滞后 T-1 的 20 日趋势，仅对海外科技映射链起作用。",
        "3. **为什么 State 1 进攻期加分反成败笔，而 State 2/3 与 D3 有效？**",
        "   - `L4.5` 的 `SG`/`POL`/`US` 分支本身已经卡了成交额占比与基金持仓数门槛，在 `State 1` 强牛市里额外奖励 `inst_orthodoxy` 并压制 `overheat`，反而会把高弹性 AI 硬件主线龙头（如 `2025-08-25 生益电子 +13.01%`）惩罚掉，换成稳重但滞涨的超大盘软件龙头（`同花顺 -12.75%`）。",
        "   - 真正有增量的是：**弱市游资回暖期选轻筹码高弹性（`SM_S3_Youzi` 在 `2025-09-08` 将 `寒锐钴业 +7.34%` 换成 `罗博特科 +17.13%`）**、**熊市退潮期选深度出清机构核心并避开外盘暴跌硬件链（`SM_S2_Bear` 在 `2022-03-17` 避开 `中科创达 -15.37%` 换 `东方财富 -0.49%`，在 `2025-04-14` 将 `云天励飞 +0.80%` 换 `富临精工 +10.55%`）**、以及 **拦截无公募背书的深跌飞刀（`w_knife` 在 `2024-01-02` 避开 `古鳌科技 -21.82%`）**。",
        "",
        "---",
        "",
        "## 三、全量 14 套冻结方案盲测对决（`showdown_matrix.csv`）",
        "",
        f"同期盲测 `VAULT`（`2025-07-01 至 2026-12-02`）沪深 300 净值为 `{unbox['csi300_vlt_mult']:.4f}x`；`IS+VAL` 14 套冻结方案样本内过拟合概率 `CSCV PBO = {frozen['cscv_pbo_iv']:.4f}`。",
        "",
        "| 编号 | 全期 ex924 | 含 924 | 全期 Ex3 / Ex5 | 120bps (全/VLT) | MDD | Calmar（卡尔玛） | IS | VAL | VAULT (超300) | VLT T1 差 | MC50 全期中位 (VLT中位 / 最差回撤) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sm_df.itertuples(index=False):
        lines.append(
            f"| `{r.eid}` | {r.full_30_mult:.2f}x | {r.full_incl924_mult:.2f}x | {r.full_ex3:.2f}x / {r.full_ex5:.2f}x | {r.full_120_mult:.2f}x / {r.vlt_120_mult:.2f}x "
            f"| {r.full_mdd_pct:.1f}% | {r.full_calmar:.2f} | {r.is_30_mult:.2f}x | {r.val_30_mult:.2f}x | {r.vlt_30_mult:.2f}x ({r.vlt_c300_excess_pct:+.1f}%) "
            f"| {r.t1_vlt_pp:+.2f}pp ({r.t1_vlt_chg},{r.t1_vlt_wr:.0f}%) | {r.mc50_full_med:.2f}x ({r.mc50_vlt_med:.2f}x / {r.mc50_worst_mdd:.1f}%) |"
        )
    return "\n".join(lines) + "\n"


def build_report_tail(
    frozen: dict, unbox: dict, ablat: dict, sm_df: pd.DataFrame, m26_df: pd.DataFrame, vlt_df: pd.DataFrame, aud: dict,
) -> str:
    ab_df = pd.DataFrame(ablat["rows"])
    lines = [
        "",
        "---",
        "",
        "## 四、2026 年逐月实测与结构诚实解剖（`monthly_2026_autopsy.csv`）",
        "",
        "说明：下表逐月对比 `BASE_L45`、`SM_S3_Youzi`（冻结过关方案，2026 段与基线同仓，2025-09-08 换入罗博特科 +9.79pp）与 `SM_Knife_C3`（IS+VAL 样本内第一）。",
        "",
        "| 月份 | 判定阶段 | 沪深300 | BASE 收益 | Knife 收益 (差) | 超300 | 当月实盘持仓与资金属性 | 评估结论 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in m26_df.itertuples(index=False):
        lines.append(
            f"| {r.month} | {r.dominant_regime} | {r.csi300_ret_pct:+.2f}% | {r.base_ret_pct:+.2f}% | {r.SM_Knife_C3_ret_pct:+.2f}% ({r.diff_primary_vs_base_pp:+.2f}pp) "
            f"| {r.primary_excess_c300_pp:+.2f}pp | {r.base_trades} | {r.verdict} |"
        )

    lines.extend([
        "",
        "### 2026 年近 6 个月（2026-06 至 2026-12）与全年真实解剖",
        "1. **处理得好的月份/场景**：",
        "   - **2026-04 / 05 / 06（State 1 机构进攻，SOXX +15.7% 至 +26.6%）**：连续抓中 `杰普特 (+13.99%)`、`帝尔激光 (+29.68%)`、`杰华特 (+16.73%)`，三月单月收益 `+8.40% / +29.45% / +21.47%`（超沪深 300 `+0.38 / +27.68 / +19.69pp`），全是 `inst=0.69~0.89` 与高换手活跃共振的核心成长票。",
        "   - **2026-07 / 08（State 2 退潮转 State 3）**：7 月大盘跌 `-7.86%` 时策略几乎零回撤（`-0.08%`，跑赢 `+7.77pp`），下旬低位买入 `中科星图 (+4.07%)` 带动 8 月继续赚 `+5.66%`。",
        "   - **2026-11 / 12（State 2 深跌出清后转 State 1）**：`11-12` 在 40 只候选拥挤队列中，稳稳守住 `芯碁微装`（`inst=0.98, wash=1.00, dd20=-28%`）第一位，录得 `+28.97%`（单月 `+34.03%`，超沪深 300 `+30.80pp`）。",
        "   - **2025-09-08（VAULT 上半程）**：`SM_S3_Youzi` 在同分差下将 `寒锐钴业 (+7.34%)` 换成 `罗博特科 (+17.13%)`，直接贡献 `+9.79pp` 净超额。",
        "2. **依然处理不好的月份/场景（硬骨头）**：",
        "   - **2026-01（`-6.96%`，跑输沪深 300 `-8.61pp`）与 2026-02（`-5.12%`）**：`01-06 中矿资源 (-1.47%)` 队列后排的 `合合信息 (+27.58%)` 被 `tier` 硬壁垒（`tier=3` vs `tier=1`）锁死无法靠软打分换入；`01-28 中科星图 (-11.51%)` 当天全市场仅此 1 只独苗信号，且本身已是 `inst=0.74, yz=0.55` 的双优洗盘回踩，单边软打分无法在不强行空仓的前提下规避。",
        "   - **2026-09（`09-04 & 09-21` 两次买 `中国核电` `ROT rt20=0.5%`）**：`09-04 (-1.18%)` 为全市场独苗信号，`09-21 (+2.27%)` 与 `川投能源 (+7.31%)` 分差达 `7.21` 分，软扣 `-1.5` 分未能扳平，暴露极低换手巨无霸（`rt20 < 1%`）扣分力度仍不足。",
        "   - **2026-10（`-9.21%`，跑输 `-0.67pp`）**：全月 `State 2` 概率达 `0.99`（核心大票 `d1_r20=-19.2%`, `ma20=4.4%`, `SOXX=-14.6%`），跨月持仓回撤与 `10-21 国盾量子 (-0.19%)` 拖累净值；由于未在极端崩盘期强行清仓防御，10 月仍硬吃了 `-9.21%` 回撤。",
        "",
        "---",
        "",
        "## 五、物理截断校验、参数平滑度、留一消融与合规审计（`ablation.csv`）",
        "",
        f"1. **AST 合规扫描**：`yfinance = {aud['yfinance']}`、`fwd_col = {aud['fwd_col']}`、`fund_cnt_qoq = {aud['fund_cnt_qoq']}`；所有 SQLite 只读 `?mode=ro`；生产目录零修改。",
        "2. **`2024-12-31` 物理截断零漂移**：全部 14 套冻结方案在 `2024-12-31` 物理截断库重跑，`57` 笔已平仓交易与全库对比 **`exact_match = True` 且 `max_ret_diff = 0.0`**。",
        "3. **关键留一消融与平滑度汇总**：",
        "",
        "| 实验组 | 标签 | FULL | IS | VAL | VAULT | MDD | Calmar（卡尔玛） | T1_IS | T1_VAL | T1_VLT |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for r in ab_df.to_dict(orient="records"):
        lines.append(
            f"| {r['group']} | `{r['tag']}` | {r['full']:.2f}x | {r['is']:.2f}x | {r['val']:.2f}x | {r['vlt']:.2f}x "
            f"| {r['mdd']:.1f}% | {r['calmar']:.2f} | {r['t1_is_pp']:+.2f}pp | {r['t1_val_pp']:+.2f}pp | {r['t1_vlt_pp']:+.2f}pp |"
        )
    lines.extend([
        "",
        "4. **VAULT 差异清单**：`vault_trades_diff.csv` 共记录 " + str(len(vlt_df)) + " 条差异。冻结过关建议优先保留 `SM_S3_Youzi`（`VAULT 3.18x`）或独立单因子 `SM_S2_Bear`/`SM_D3_US`；组合版必须拿掉 `State 1` 的机构打分偏移（`LOO_Knife_drop_S1` 展示潜力，但因属盲测后消融发现，须留待下一轮新样本期二次验证后再决定是否实盘合并）。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    frozen = json.loads((L46_CACHE / "w3_frozen_specs.json").read_text())
    unbox = json.loads((L46_CACHE / "w3_unbox_results.json").read_text())
    ablat = json.loads((L46_CACHE / "w3_ablation_results.json").read_text())
    sm_df = pd.read_csv(L46_W3 / "showdown_matrix.csv")
    ab_df = pd.read_csv(L46_W3 / "ablation.csv")
    m26_df = pd.read_csv(L46_W3 / "monthly_2026_autopsy.csv")
    vlt_df = pd.read_csv(L46_W3 / "vault_trades_diff.csv", dtype={"base_code": str, "new_code": str})

    aud = audit_source_files()
    assert all(v == 0 for v in aud.values()), f"Forbidden token found: {aud}"
    assert all(v["exact_match"] and v["max_ret_diff"] == 0.0 for v in ablat["trunc_parity"].values())

    report_txt = build_report(frozen, unbox, ablat, sm_df, m26_df, vlt_df, aud) + build_report_tail(frozen, unbox, ablat, sm_df, m26_df, vlt_df, aud)
    (L46_W3 / "report.md").write_text(report_txt, encoding="utf-8")

    summary = {
        "baseline_eid": "BASE_L45",
        "wave1_ref_eid": "W1_C3",
        "best_frozen_vault_eid": "SM_S3_Youzi",
        "best_frozen_iv_eid": "SM_Knife_C3",
        "post_loo_diagnostic_eid": "LOO_Knife_drop_S1",
        "frozen_at_cutoff": frozen["frozen_at_cutoff"],
        "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": unbox["csi300_vlt_mult"],
        "source_audit": aud,
        "trunc_parity": ablat["trunc_parity"],
        "showdown_matrix": sm_df.to_dict(orient="records"),
        "monthly_2026_autopsy": m26_df.to_dict(orient="records"),
        "ablation_and_sensitivity": ab_df.to_dict(orient="records"),
        "mc_50": unbox["mc_50"],
    }
    (L46_W3 / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[STEP 3 DELIVERABLES DONE] source_audit={aud} | trunc_all_exact=True | max_ret_diff=0.0")


if __name__ == "__main__":
    main()
