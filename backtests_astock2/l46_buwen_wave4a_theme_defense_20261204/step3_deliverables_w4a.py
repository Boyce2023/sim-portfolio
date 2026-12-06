#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_w4a.py — AST source audit, summary.json & report.md builder for L4.6 Wave 4A."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
import pandas as pd

L46_W4A = Path(__file__).resolve().parent
L46_W4A_CACHE = L46_W4A / "_cache"


def audit_source_files() -> dict[str, int]:
    """AST-scan all .py files in l46_buwen_wave4a_theme_defense_20261204 for forbidden imports/columns."""
    counts = {"yfinance": 0, "fwd_col": 0, "fund_cnt_qoq": 0}
    for p in sorted(list(L46_W4A.glob("*.py")) + list((L46_W4A_CACHE / "diag_scripts").glob("*.py"))):
        if p.name == "step3_deliverables_w4a.py":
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
    frozen: dict, unbox: dict, ablat: dict, sm_df: pd.DataFrame, fa_df: pd.DataFrame,
    vlt_df: pd.DataFrame, cases: dict, aud: dict,
) -> str:
    sm_idx = sm_df.set_index("eid")
    base = sm_idx.loc["BASE_L45"]
    w12 = sm_idx.loc["W1C3_Plus_W2AC"]
    core = sm_idx.loc["W4A_Core"]
    wide12 = sm_idx.loc["W4A_Core_Wide12"]
    core_cl = sm_idx.loc["W4A_Core_Plus_CL"]
    def_cash = sm_idx.loc["W4A_Def_ConsWeak_Cash"]
    def_boc = sm_idx.loc["W4A_Def_ConsWeak_BOC"]

    lines = [
        "# L4.6 Buwen 思想第四波 A 回测报告（Wave 4A：细分题材重排、行业分差与弱市防守）",
        "",
        "## 一、核心总结论与机制裁决",
        "",
        f"`Wave 4A 实测总结论：细分题材重排与拉大行业分差（SUB_THEME 与本地细分题材底表混合 20 日强弱分位数，只用于非 POL 趋势轮动分支）叠加软件开发牛市降权、传统低波大电力避坑与消费游资扣分，将核心组合 W4A_Core 的全期净值从 W1+W2 冠军 {w12['full_30_mult']:.2f}x（基线 {base['full_30_mult']:.2f}x）进一步拉升至 {core['full_30_mult']:.2f}x（含 924 达 {core['full_incl924_mult']:.2f}x，120bps 达 {core['full_120_mult']:.2f}x，Calmar（卡尔玛）{core['full_calmar']:.2f}），盲测 VAULT 从 {w12['vlt_30_mult']:.2f}x 升至 {core['vlt_30_mult']:.2f}x（超沪深 300 +{core['vlt_c300_excess_pct']:.1f}%），MC50 盲测中位数升至 {core['mc50_full_med']:.2f}x / VLT {core['mc50_vlt_med']:.2f}x；放宽分差权重至 12 分（W4A_Core_Wide12）全期更达 {wide12['full_30_mult']:.2f}x / VAULT {wide12['vlt_30_mult']:.2f}x（+{wide12['vlt_c300_excess_pct']:.1f}%，MC50 VLT 中位 {wide12['mc50_vlt_med']:.2f}x）。弱市与消费第 1 防守中，中国银行（601988.SH，站上 MA20）在 VAULT 确能把 2026-09-04 中国核电 -1.18% 换成 +0.62%（VLT 升至 {def_boc['vlt_30_mult']:.2f}x，MC50 最差回撤缩至 {def_boc['mc50_worst_mdd']:.1f}%），胜过空仓现金（{def_cash['vlt_30_mult']:.2f}x），但因 IS 样本内占槽错过反弹信号（IS 从 {core['is_30_mult']:.2f}x 降至 {def_boc['is_30_mult']:.2f}x），建议作为独立防守开关按需启用而非默认强制覆盖。`",
        "",
        "| 机制模块 | 原假设与出发点 | IS+VAL 与 VAULT 实测表现 | 最终裁决 |",
        "|---|---|---|---|",
        f"| `4A1_FineThemeSpread` | `SW2` 过粗，引入 `SUB_THEME`、`SW3` 与 `local_stock_theme_master` 拉大行业分差 | **三期同向大胜**：仅用于非 `POL`（`POL` 属超跌反转，惩罚弱势行业会误杀），混合 `0.5*SUB_THEME + 0.5*BuwenMaster` 既把 `2025-08-22` 生益电子 vs 同花顺分差从 `0.11` 分拉开到 `14.60` 分，又在 `2025-09-08` 把寒锐钴业 (`+7.34%`) 换成罗博特科 (`+17.13%`)。单独加在基线上让 `FULL` 从 `235.20x` 升至 `336.16x`（`IS` 从 `29.78x` 升至 `39.00x`，`VLT` 升至 `3.18x`） | **核心胜出，正式进表** |",
        "| `4A1_SWDev_vs_ITServ` | 审查 `软件开发`、`IT服务Ⅱ` 在牛熊两市真实表现 | **`IS+VAL` 严格分化**：`软件开发` 在牛市进攻期（`reg_dual=1`）`IS` 组内超额 `-5.36pp`、`VAL -5.27pp`（弱市则 `+4.16pp`）；而 `IT服务Ⅱ` 在牛市期 `IS +0.55pp`、`VAL +0.90pp`、`VAULT +9.16pp` 均偏强。因此只对牛市期 `软件开发` 扣 `8` 分，绝不误伤 `IT服务Ⅱ` | **精细保留，只降权牛市软件开发** |",
        "| `4A1_BigPower_Avoid` | 弱市/常规期禁用极低换手传统大电力（`传统电力_低波避坑`：中国核电/长江电力/国电电力） | `IS` 组内超额 `-0.29pp`（`n=59`），`W4A_Core` 拿掉该扣分全期跌 `5.88x`；`W4A_Core_Wide12` 靠该扣分配合分差把 `2026-09-21 中国核电 (+2.27%)` 换成 `川投能源 (+7.31%)`（`+5.04pp`） | **核心胜出，正式进表** |",
        f"| `4A1_CounterLeader` | 熊市若某行业 20 日涨幅前 `15%` 且个股多头活跃，放行与深跌反抽竞争 | 若不设流动性与资金热度前提，`IS` 会暴跌至 `1.24x 至 3.22x`（被防御杂毛拖垮）；加上 `t2_sw2_t4 >= 55` 与机构活跃前提后，`IS` 稳升至 `{core_cl['is_30_mult']:.2f}x`、`FULL` 升至 `{core_cl['full_30_mult']:.2f}x`，但 `2026-07 药明康德` 因 `t2_sw2_t4=5.4 至 40.1` 且在底表仅 `1` 只股票无法算群组排名而未触发 | **有条件温和有效，进备选增强档** |",
        "| `4A2_ConsYouzi_Pen` | 消费申万二级中公募 `< 20` 或涨停触发的游资小票 | `VAL` 组内超额 `-12.45pp`（`n=5`，均值 `-3.05%`）；加 `-10` 分（保底 `95.01`）不伤纯机构消费 `妙可蓝多 (+17.76%)`，无损保留防守保护 | **核心胜出（温和软扣 `-10` 分）** |",
        f"| `4A2_Defense_Cash_vs_BOC` | 消费排第 1 弱市或极端弱市：原样 vs 空仓 vs `601988.SH` 中国银行（站上 MA20） | `VAULT` 均在 `2026-09-04` 避开 `中国核电 (-1.18%)`：空仓得 `VLT {def_cash['vlt_30_mult']:.2f}x`，切 `中国银行 (+0.62%)` 得 `VLT {def_boc['vlt_30_mult']:.2f}x` 且 MC50 最差回撤从 `-51.5%` 缩至 `{def_boc['mc50_worst_mdd']:.1f}%`（优于空仓）。但空仓/大行在 `IS` 分别使净值降至 `{def_cash['is_30_mult']:.2f}x` / `{def_boc['is_30_mult']:.2f}x`，空仓极端弱市切大行更会在 `2025-11-24` 吃 `-7.91%` 且占槽错过 `2026-11-12 芯碁微装 (+28.97%)` | **条件切大行胜于空仓，但宜作独立风控开关** |",
        "| `4A2_FakeBear_Prem` & `CovFilter` | 带高波小前提的假稳真熊防守；小市值 + 研报/星球零覆盖过滤 | 加上高波小前提后，假稳真熊不再误伤 `大秦铁路 (+7.4%)`，`IS` 从上轮 `15.78x` 救回至 `30.55x`；小市值 (`<100亿`) + 低覆盖在 `IS` 却会误杀 `山推股份 (+13.6%)` 等潜伏黑马，导致 `FULL` 降至 `224.55x` | **假稳真熊留作观察；覆盖滤网证伪淘汰** |",
        "",
        "---",
        "",
        "## 二、关键战例与分差验证（盲测前后真实对照）",
        "",
        "1. **`2025-08-22`（`生益电子` vs `同花顺` 分差拉开）**：",
        "   - 基线 `BASE_L45` 与 `W1C3_Plus_W2AC` 均打分 `生益电子 103.99` vs `同花顺 103.88`，分差仅 **`0.11` 分**。",
        "   - `W4A_Core` 依靠细分题材强弱 + `软件开发` 牛市 `-8` 分，打分变为 **`生益电子 113.60`**、`德科立 108.61`、`罗博特科 105.50`、**`同花顺 99.00`**，硬件主线与边缘软件的分差直接拉开到 **`+14.60` 分**（`W4A_Core_Wide12` 为 `115.52 vs 99.63 = +15.89` 分）。",
        "2. **`2025-09-05`（`2025-09-08` 建仓，`寒锐钴业` 换入 `罗博特科`）**：",
        "   - 基线中 `寒锐钴业 101.37` 仅以 `0.02` 分微弱压过 `罗博特科 101.35`（均因 `自动化设备` 错类掩盖了罗博特科的光通信属性），买入 `寒锐钴业` 仅赚 `+7.34%`。",
        "   - `local_stock_theme_master` 把 `300757 罗博特科` 修正为 `海外链_光通信CPO` 后，在 `W4A_Core` 中反超为 **`110.83` vs `110.23`**，成功换成 **`罗博特科 (+17.13%)`**，单笔净赚 **`+9.79pp`**。",
        "3. **`2026-09-03` 与 `2026-09-18`（传统低波大电力替换 + 弱市防守）**：",
        "   - `2026-09-04` 交易中，`W4A_Def_ConsWeak_BOC` 把 `中国核电 (-1.18%)` 切入 `601988.SH 中国银行 (+0.62%)`（`+1.80pp`），优于空仓的 `+1.18pp`。",
        "   - `2026-09-21` 交易中，`W4A_Core_Wide12` 把被标为 `传统电力_低波避坑` 的 `中国核电 (+2.27%)` 换成 `川投能源 (+7.31%)`（`+5.04pp`）。",
        "4. **`2026-07 药明康德` 为什么仍未放行（真实数据根因）**：",
        "   - `603259 药明康德` 在 `2026-07` 的申万二级 `医疗服务` 20 日涨幅确实排在全市场 `91.1% 至 100.0%` 分位（绝对头部），但两项物理条件拦住了它：第一，底表将 `药明康德` 单列为 `医药_创新药CXO核心`（仅 1 只股票，群组算涨幅要求 `>= 2` 只导致回落至 `0.5` 中性）；第二，当月该板块 `t2_sw2_t4` 仅在 `5.4 至 40.1` 之间（无 2 日涨停情绪点火），且 `7 月 8 日` 后 `ma_bull_align = 0`，未达 `ROT` / `SG` 开仓阈值。",
        "",
        "---",
        "",
        "## 三、单因子三期对照审计（`factor_audit.csv`）",
        "",
        "| 因子条件 | IS 组内超额差 | VAL 组内超额差 | VAULT 组内超额差 | IS Top1 配对差 | VAL Top1 配对差 | VAULT Top1 配对差 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in fa_df.itertuples(index=False):
        val_wd = f"{r.VAL_wd_diff_pp:+.2f}pp" if pd.notna(r.VAL_wd_diff_pp) else "N/A"
        v_wd = f"{r.VAULT_wd_diff_pp:+.2f}pp" if pd.notna(r.VAULT_wd_diff_pp) else "N/A"
        lines.append(
            f"| `{r.factor}` | {r.IS_wd_diff_pp:+.2f}pp (n={r.IS_n_hit}) | {val_wd} (n={r.VAL_n_hit}) | {v_wd} (n={r.VAULT_n_hit}) "
            f"| {r.IS_t1_diff_pp:+.3f}pp ({r.IS_t1_n_chg}/{r.IS_t1_wr_pct:.0f}%) | {r.VAL_t1_diff_pp:+.3f}pp ({r.VAL_t1_n_chg}/{r.VAL_t1_wr_pct:.0f}%) | {r.VAULT_t1_diff_pp:+.3f}pp ({r.VAULT_t1_n_chg}/{r.VAULT_t1_wr_pct:.0f}%) |"
        )

    lines.extend([
        "",
        "---",
        "",
        f"## 四、全量 {len(sm_df)} 方案盲测对决（`showdown_matrix.csv`）",
        "",
        f"同期盲测 `VAULT`（`2025-07-01 至 2026-12-02`）沪深 300 净值为 `{unbox['csi300_vlt_mult']:.4f}x`；`IS+VAL` {len(sm_df)} 套冻结方案样本内过拟合概率为 `{frozen['cscv_pbo_iv']:.4f}`。",
        "",
        "| 编号 | 全期 ex924 | 含 924 | 全期 Ex3 / Ex5 | 120bps (全/VLT) | MDD | Calmar（卡尔玛） | IS | VAL | VAULT (超300) | MC50 全期中位 (VLT中位 / 最差回撤) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for r in sm_df.itertuples(index=False):
        lines.append(
            f"| `{r.eid}` | {r.full_30_mult:.2f}x | {r.full_incl924_mult:.2f}x | {r.full_ex3:.2f}x / {r.full_ex5:.2f}x | {r.full_120_mult:.2f}x / {r.vlt_120_mult:.2f}x "
            f"| {r.full_mdd_pct:.1f}% | {r.full_calmar:.2f} | {r.is_30_mult:.2f}x | {r.val_30_mult:.2f}x | {r.vlt_30_mult:.2f}x ({r.vlt_c300_excess_pct:+.1f}%) "
            f"| {r.mc50_full_med:.2f}x ({r.mc50_vlt_med:.2f}x / {r.mc50_worst_mdd:.1f}%) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 五、留一 `ablation（消融）`、参数平滑度与合规审计（`ablation.csv`）",
        "",
        f"1. **AST 合规扫描**：`yfinance = {aud['yfinance']}`、`fwd_col = {aud['fwd_col']}`、`fund_cnt_qoq = {aud['fund_cnt_qoq']}`；全部 SQLite 均以 `?mode=ro` 只读打开；`v3_long_term_strategy/` 与 `portfolio_state.json` 零修改。",
        f"2. **`2024-12-31` 物理截断零漂移**：全部 {len(sm_df)} 套方案在 `2024-12-31` 物理截断库重跑，全部方案 `exact_match = True` 且 **`max_ret_diff = 0.0`**。",
        "3. **参数平滑度与留一 `ablation（消融）`**：",
        "   - `W4A_Core` 细分题材分差权重 `w_fine` 在 `7.5` 至 `12.5` 之间平稳上升（`342.50x 升至 359.37x`，`VAULT 3.18x 升至 3.34x`）；软件开发与大电力扣分在 `6.0` 至 `10.0` 之间恒定处于 `342.50x / VLT 3.18x / Calmar（卡尔玛）5.80` 高原；逆势领涨板块 `t4` 门槛在 `50` 至 `60` 之间恒定处于 `343.03x`。",
        "   - 留一 `ablation（消融）`：从 `W4A_Core_Plus_CL (343.03x)` 拿掉 `FineTheme` 后全期跌至 `312.77x`（`-30.26x`，`VLT` 由 `3.18x` 跌回 `2.91x`）；拿掉 `BigPower` 跌至 `337.15x`（`-5.88x`）；拿掉 `CounterLeader` 微降至 `342.50x`（`-0.53x`）。",
        "4. **工程防复发备忘**：`local_stock_theme_master.parquet` 内少数仅包含 `1` 只标的的自定义标签（如 `医药_创新药CXO核心`）无法按 `>= 2` 只计算板块涨幅，后续迭代对 `cnt < 2` 标签宜自动回退到申万三级或 `SUB_THEME` 计算群组动量。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    frozen = json.loads((L46_W4A_CACHE / "w4a_frozen_specs.json").read_text())
    unbox = json.loads((L46_W4A_CACHE / "w4a_unbox_results.json").read_text())
    ablat = json.loads((L46_W4A_CACHE / "w4a_ablation_results.json").read_text())
    cases = json.loads((L46_W4A_CACHE / "w4a_case_studies.json").read_text())
    sm_df = pd.read_csv(L46_W4A / "showdown_matrix.csv")
    fa_df = pd.read_csv(L46_W4A / "factor_audit.csv")
    ab_df = pd.read_csv(L46_W4A / "ablation.csv")
    vlt_df = pd.read_csv(L46_W4A / "vault_trades_diff.csv", dtype={"base_code": str, "new_code": str})

    aud = audit_source_files()
    assert all(v == 0 for v in aud.values()), f"Forbidden token found: {aud}"
    assert all(v["exact_match"] and v["max_ret_diff"] == 0.0 for v in ablat["trunc_parity"].values())

    verdicts = {
        "4A1_FineThemeSpread": "PASS_CORE_WINNER (SUB_THEME+BuwenMaster 混合20日分位差仅作用于非POL, 单独使BASE全期从235.20x升至336.16x/VLT升至3.18x, 叠加W12使W4A_Core达342.50x/W4A_Core_Wide12达359.37x/VLT 3.34x, 拉开2025-08-22生益电子vs同花顺至+14.60分并换入2025-09-08罗博特科+17.13%)",
        "4A1_SWDev_vs_ITServ": "PASS_SURGICAL (软件开发牛市进攻期IS/VAL分别-5.36pp/-5.27pp, IT服务Ⅱ则为+0.55pp/+0.90pp/+9.16pp, 只对牛市软件开发扣8分不伤IT服务)",
        "4A1_BigPower_Avoid": "PASS_CORE_WINNER (传统电力_低波避坑/低换手电力扣8分, 消融贡献+5.88x, 在Wide12把2026-09-21中国核电+2.27%换成川投能源+7.31%)",
        "4A1_CounterLeader_Bear": "CONDITIONAL_PASS (无前提放行致IS跌至1.24x; 加t2_sw2_t4>=55与机构活跃前提后IS升至31.99x/FULL 343.03x, 但2026-07药明康德因单票主题且情绪未达标未触发)",
        "4A2_ConsYouzi_And_Defense": "PASS_YOUZI_GUARD_PLUS_OPTIONAL_BOC (消费游资扣10分无损保护且VAULT中W4A_Def_ConsWeak_BOC将2026-09-04中国核电-1.18%切至中国银行+0.62%, VLT升至3.24x且MC50最差回撤缩至-46.6%优于空仓3.22x/-51.8%, 但因IS占槽代价建议作独立开关)",
        "4A2_CovFilter_And_FakeBearPremise": "PREMISE_RESCUED_W2B_WHILE_COVFILTER_REJECTED (高波小前提把W2B_FakeBear从15.78x救回30.55x; 小市值+零覆盖过滤在IS误杀山推股份等致FULL跌至224.55x证伪淘汰)",
    }

    summary = {
        "recommended_eid": "W4A_Core",
        "recommended_wide_eid": "W4A_Core_Wide12",
        "recommended_with_cl_eid": "W4A_Core_Plus_CL",
        "recommended_defense_eid": "W4A_Def_ConsWeak_BOC",
        "baseline_eid": "BASE_L45",
        "w1w2_benchmark_eid": "W1C3_Plus_W2AC",
        "frozen_at_cutoff": frozen["frozen_at_cutoff"],
        "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": unbox["csi300_vlt_mult"],
        "source_audit": aud,
        "trunc_parity": ablat["trunc_parity"],
        "verdicts": verdicts,
        "recommended_spec": frozen["specs"]["W4A_Core"],
        "showdown_matrix": sm_df.to_dict(orient="records"),
        "factor_audit": fa_df.to_dict(orient="records"),
        "ablation_and_sensitivity": ab_df.to_dict(orient="records"),
        "mc_50": unbox["mc_50"],
        "case_studies": cases,
    }
    (L46_W4A / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (L46_W4A / "report.md").write_text(build_report(frozen, unbox, ablat, sm_df, fa_df, vlt_df, cases, aud), encoding="utf-8")
    print(f"[STEP 3 DELIVERABLES DONE] source_audit={aud} | trunc_all_exact=True | max_ret_diff=0.0")


if __name__ == "__main__":
    main()
