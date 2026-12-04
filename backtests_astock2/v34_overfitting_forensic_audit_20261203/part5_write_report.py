#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part5_write_report.py — Generate V34_OVERFITTING_FORENSIC_REPORT.md directly from forensic_summary.json
and strategy_v2_gate_matrix.csv, and enforce strict zh-delivery punctuation/terminology hygiene.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

AUDIT_DIR = Path(__file__).resolve().parent


def fmt(v, d=2, suf=""):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "NA"
    return f"{float(v):.{d}f}{suf}"


def fmts(v, d=2, suf=""):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "NA"
    return f"{float(v):+.{d}f}{suf}"


def main() -> None:
    fs = json.loads((AUDIT_DIR / "forensic_summary.json").read_text(encoding="utf-8"))
    mat = pd.read_csv(AUDIT_DIR / "strategy_v2_gate_matrix.csv")
    gates = fs["official_gate_outputs"]

    all_objs = {}
    all_objs.update(fs["core4_and_p1"])
    all_objs.update(fs["swing_tracks"])

    # Helper to extract row
    row_map = {r["strategy"]: r for r in mat.to_dict("records")}

    lines = []
    a = lines.append

    a("# astock2 全线策略 V2.0 红队过拟合体检报告（2026/12/03）")
    a("")
    a("> **核心裁决：`astock2` 现役 `V3.4 (P1)` 全家桶与三大储备线在 `verify_astock_rd_gate.py --mode v2` 实跑中全部 FAIL（`0 / 11` 通过），全线均不满足 `N / DOF >= 3.0` 样本自由度护栏，且存在 `S4` 样本外纯选股超额转负（`-10.06pp`）、`P1` 单阈值悬崖（`-1` 分净值从 `158.43x` 暴跌至 `32.27x`）、`Wave 6B` 针尖阈值（`59.0` 移至 `60.0` 从 `13.20x` 跌至 `4.42x`）以及 `ERBO` 近两月单调性倒挂（`-0.9429`）四大硬伤。现役 `V3.4 (P1)` 不建议原样重仓实盘，必须先砍参数并下线或降级 `S4`、`S1` 与 `CM20`。**")
    a("")
    a("全系体检覆盖 `8` 个核心对象与 `3` 个关键历史或邻域对照组，统一采用 `2021/01/04` 至 `2026/12/02` 全区间、完全隔离的 `IS`（`2021` 至 `2023`）、`VAL_EX924`（`2024/01` 至 `2025/06` 剔除 `924` 行情）、盲测 `VAULT`（`2025/07` 至 `2026/12`）与近两月纯未来 `Q4_2026`（`2026/10` 至 `2026/12`）四段交叉核验。")
    a("")

    a("## 一、V2.0 官方硬闸总检表（红黄绿灯全景）")
    a("")
    a("逐策略封装合规报告与交易台账后，直接调用官方门禁 `verify_astock_rd_gate.py --mode v2` 实跑打分，同时叠加上游分段单调性倒挂核查。")
    a("")
    a("| 序号 | 策略对象 | 层级 | 官方 V2.0 | 触雷门禁 | 全期笔数 / VAULT | 有效 DOF (常量数) | N/DOF | VAULT Spearman | 邻域最大悬崖 | VAULT 纯Alpha | CSCV PBO | 15格通过率 | 12/31截断漂移 | 红绿灯 |")
    a("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    display_names = {
        "P1_V34_Merged": "1. 现役生产 V3.4 (P1) 主仓",
        "S1_Orig_H15": "2a. 政策 V3.4 S1 (15天版)",
        "S1_Orig_H40": "2b. 政策 S1 原版 (40天对照)",
        "S2_Stage2B": "3. 轮动 V3.4 S2 Stage2B",
        "S3_Orig": "4. 主升浪 V3.4 S3 原版",
        "S4_Stage2B": "5. 美股映射 V3.4 S4 Stage2B",
        "ERBO_W4B_Base_895": "6a. 缩量二波 W4B Base 89.5",
        "ERBO_W4B_Base_890": "6b. 缩量二波 W4B 邻域 89.0",
        "ERBO_W2A_Inst_T1O": "6c. 缩量二波 W2A 原版对照",
        "CM20_W4B_H4_C5_840": "7. 20cm补涨 W4B H4 C5 84.0",
        "W6B_MODEB_590": "8. 主线共振首板波段 W6B 59.0",
    }

    for k in [
        "P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B",
        "ERBO_W4B_Base_895", "ERBO_W4B_Base_890", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840", "W6B_MODEB_590",
    ]:
        r = row_map[k]
        tier_cn = "主线" if r["tier"] == "CORE_PRIMARY" else "对照"
        fails_cn = str(r["failed_gates"]).replace("|", ", ")
        sp_v = fmt(r["sp_vault"], 3)
        sa_v = fmts(r["sel_alpha_vault_pp"], 2, "pp")
        pbo_v = fmt(r["pbo"], 3)
        prt_v = f"{float(r['perturbation_pass_rate'])*100:.0f}%"
        tr_v = "0.0" if abs(float(r["truncation_drift"])) < 1e-12 else f"{float(r['truncation_drift']):.8f}"
        light_cn = "红灯" if r["traffic_light"] == "RED" else "黄红灯"
        a(
            f"| {r['order_id']} | {display_names[k]} | {tier_cn} | **{r['v2_gate_verdict']}** | {fails_cn} | "
            f"{int(r['full_n'])} / {int(r['vault_n'])} | {int(r['dof_eff'])} ({int(r['raw_ast_consts'])}) | "
            f"**{float(r['n_over_dof']):.2f}** | {sp_v} | {float(r['max_threshold_cliff_pp']):.2f}pp | "
            f"{sa_v} | {pbo_v} | {prt_v} | {tr_v} | **{light_cn}** |"
        )

    a("")
    a("> 注：所有策略 `ml_blackbox_rules` 均为 `0`，均采用手工规则或分位数分段线性打分卡，不存在树模型或神经网络黑箱。`ERBO_W2A_Inst_T1O` 在 `sc_inst_t1o` 中间列存在 `0.00000763` 的 `float32` 精度微漂移，而 `W4B`、`W6B` 与 `V3.4` 最终执行分数及交易日收益截断漂移均为 `0.0`（通过 `2024/12/31` PIT（点时点）零漂移核查）。")
    a("")

    a("## 二、G7：代码级真实参数自由度（DOF）盘点与稀疏度审判")
    a("")
    a("`G7` 门禁采用最保守的规则计数口径：交易所基础停牌与 ST 排除记为 `0`，仅计算各策略专属的宏观阀门与选股硬切、共享 `s5a_strict` 跌停反抽排雷规则、生效的打分项权重或分段斜率节点、离场与冷却阈值。即使按此下限口径（远低于代码内原始常数总数），全部 `11` 个对象仍无一达标 `N / DOF >= 3.0`。")
    a("")
    a("| 策略对象 | 全期成交 `N` | `VAULT` 成交 `N_oos` | 宏观与硬门 | `s5a_strict` / 基础过滤 | 打分卡规则层 | 阈值持有离场 | 有效 `DOF` 下限 | 原始代码常量 | 全期 `N / DOF` | `VAULT` `N_oos / DOF` |")
    a("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for k in [
        "P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B",
        "ERBO_W4B_Base_895", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840", "W6B_MODEB_590",
    ]:
        o = all_objs[k]
        di = o["dof_inventory"]
        bm = o["base_metrics"]
        g2 = o["gate_v2"]
        if k in ("P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B"):
            m_g = di["macro_and_universe"]
            f_g = di["s5a_strict_shared"]
            s_g = di["scorecards"]
            e_g = di["execution_and_arb"]
        elif k in ("ERBO_W4B_Base_895", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840"):
            m_g = di["gate_and_cooldown"]
            f_g = di.get("layer1_e2_base", di.get("layer1_e3_base"))
            s_g = di["layer2_thermo"] + di["layer3_w4b_readout"]
            e_g = di["exit_and_thr"]
        else:
            m_g = di["gates_and_board_adj"]
            f_g = 0
            s_g = di["active_pwl_terms"]
            e_g = di["exit_and_thr"]
        # Reorganize label cleanly per row
        if k in ("ERBO_W4B_Base_895", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840"):
            m_str = f"门控冷却 {m_g}"
            f_str = f"W1A底层 {f_g}"
            s_str = f"体温计+W4B读出 {s_g}"
        elif k == "W6B_MODEB_590":
            m_str = f"过滤与主板折算 {m_g}"
            f_str = "内置于PWL"
            s_str = f"27条PWL+15权重 {s_g}"
        else:
            m_str = str(m_g)
            f_str = f"{f_g} (共享)"
            s_str = str(s_g)
        a(
            f"| {display_names[k]} | {bm['full_n']} | {bm['vault_n']} | {m_str} | {f_str} | {s_str} | {e_g} | "
            f"**{di['dof_eff']}** | {di['raw_ast_consts']} | **{g2['n_over_dof']:.2f}** | **{g2['vault_n_over_dof']:.2f}** |"
        )

    a("")
    a("1. **极端稀疏样本黑洞（`S1` 与 `S4`）**：`S1` 全期仅 `11` 到 `12` 笔交易（`VAULT` 仅 `2` 笔，其中 `2026/11/27` 触发的 `688205.SH` 截至 `2026/12/02` 仅为 `2` 日未平仓浮盈 `+12.87%`），却压了 `score_s1_v3` 的 `31` 个条件分支（`188` 个常数）与 `13` 个宏观阀门，`N / DOF = 0.20`；`S4` 全期仅 `16` 笔交易（合并主仓仅触发 `10` 笔，`VAULT` 仅 `2` 笔，合并中仅 `1` 笔），却叠加了 `score_s4_v2` 底层与 `Stage2B` 新增 `7` 项 `PWL`（`36` 个常数），`N / DOF = 0.30`。")
    a("2. **四层叠床架屋（`ERBO` 与 `CM20`）**：`ERBO` 与 `CM20` 依次堆叠了 `Wave 1A`（`53` 到 `48` 个特征，`135` 到 `117` 个常数）、`Wave 2A` 体温计（`16` 到 `21` 条二值门槛）、`Wave 4B` 读出头（`4` 到 `12` 条新 `PWL` 曲线）与复杂止盈止损跟踪树，保守有效 `DOF` 高达 `81` 与 `90`，全期 `N / DOF` 仅 `1.07` 与 `1.94`。")
    a("3. **`V3.4 (P1)` 合并仓结构性失衡**：合并虽有 `85` 笔交易，却绑定了 `4` 条彼此独立的选股系统与 `4` 组独立阈值和持有期（去重后 `157` 个有效 `DOF`，`502` 个代码常量），`N / DOF` 仅 `0.54`，样本严重不足以支撑参数稳健性。")
    a("")

    a("## 三、G9 核心照妖镜：相对「同日同类原始基础池」纯选股 Alpha")
    a("")
    a("仅减沪深 300 会将赛道 Beta 或高波题材暴涨错判为选股能力。此处对每笔成交，在完全一致的买入价（`T+1 09:25` 或 `T+2 09:25`）、完全一致的持仓周期与 `30bps` 手续费口径下，对比**同信号日进入该策略原始基础候选池的全体可买股票等权均值**。")
    a("")
    a("| 策略对象 | `IS` 选中 / 基础池 / 纯Alpha | `VAL_EX924` 选中 / 基础池 / 纯Alpha | `VAULT` 选中 / 基础池 / 纯Alpha | `Q4_2026` 选中 / 基础池 / 纯Alpha | 全期门开日平均纯Alpha | 照妖镜核心定性 |")
    a("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    verdict_g9 = {
        "P1_V34_Merged": "组合有真Alpha，但VAULT仅靠前3笔大赚（剔除前3笔净亏 -22.7%）",
        "S1_Orig_H15": "正Alpha依赖H15事后调参，VAULT仅2笔含1笔2日浮盈",
        "S1_Orig_H40": "原版H40在VAULT纯Alpha近乎归零（+0.15pp）",
        "S2_Stage2B": "Core4最真Alpha源（相对sc>=85高分组仍跑赢 +8.72pp）",
        "S3_Orig": "VAULT +12.53pp集中于少数极值，VAL期仅微弱跑赢且单调倒挂",
        "S4_Stage2B": "红灯现形：VAULT OOS（样本外）跑输同源e4基础池 -10.06pp，Stage2B实为负贡献",
        "ERBO_W4B_Base_895": "VAULT有 +2.01pp 真Alpha，但相对W2A增量衰减至 +0.35pp 且Q4熄火",
        "ERBO_W2A_Inst_T1O": "VAL_EX924曾转负（-0.42pp），整体靠特定高分尾部支撑",
        "CM20_W4B_H4_C5_840": "红灯衰退：VAULT仅 +0.30pp、Q4仅 +0.12pp，W4B相比W2A负贡献 -0.37pp",
        "W6B_MODEB_590": "四段纯Alpha均为正（Q4 +5.97pp），但基础池暴跌 -9.64pp 拖累实盘亏损",
    }

    for k in [
        "P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B",
        "ERBO_W4B_Base_895", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840", "W6B_MODEB_590",
    ]:
        sa = all_objs[k]["selection_alpha"]
        def _cell(ep):
            d = sa[ep]
            if not d.get("n_trades"):
                gd = d.get("all_gate_days_in_ep", 0)
                ge = d.get("all_gate_days_raw_ew_pct")
                if gd and ge is not None:
                    return f"0笔 (门开{gd}日池 {ge:+.2f}%)"
                return "0笔 (门关)"
            return f"{d['chosen_mean_pct']:+.2f}% / {d['matched_raw_pool_pct']:+.2f}% / **{d['selection_alpha_pp']:+.2f}pp** ({d['n_trades']}笔)"
        full_a = fmts(sa["FULL"].get("selection_alpha_pp"), 2, "pp")
        a(f"| {display_names[k]} | {_cell('IS')} | {_cell('VAL_EX924')} | {_cell('VAULT')} | {_cell('Q4_2026')} | {full_a} | {verdict_g9[k]} |")

    a("")
    a("### 关键照妖镜拆解：谁在裸泳，谁有真核？")
    a("1. **`S4_Stage2B` 完全证伪（红灯）**：盲测 `VAULT` 仅出手 `2` 笔（`002484.SZ +9.52%` 与 `688775.SH -9.40%`），平均净收益 `+0.06%`，而同信号日 `e4` 原始基础池等权大赚 `+10.12%`，纯选股超额 **`-10.06pp`**；即使对比原有门槛池 `orig_pass_gate`（`+4.14%`），`Stage2B` 也跑输 **`-4.08pp`**。在 `Q4_2026` 门开 `26` 天共 `261` 只 `e4` 候选中，全池等权大跌 `-6.26%`，且分数单调性倒挂为 `-0.60`。")
    a("2. **`CM20_W4B_H4_C5` 样本外 Alpha 归零（红灯）**：`IS` 与 `VAL_EX924` 纯超额分别为 `+1.29pp` 与 `+2.03pp`，但盲测 `VAULT` 断崖衰减至 `+0.30pp`（`35` 笔均益 `+0.29%` vs 基础池 `-0.01%`），`Q4_2026` 进一步萎缩至 `+0.12pp`（`4` 笔）。`Wave 4B` 新增的 `12` 个 `C5` 因子在 `VAULT` 相对 `Wave 2A` 基础卡反而倒亏 **`-0.37pp`**（`Q4` 倒亏 `-1.46pp`），`VAULT` 组合总净值 `1.017x` 跑输沪深 300 `-1.90pp`，去前 3 笔后净值为 `0.676x`。")
    a("3. **`V3.4 (P1)` 合并仓的真伪两面**：合并全期与 `VAULT` 纯选股超额分别达到 `+7.80pp` 与 `+7.23pp`，并非纯大盘 Beta。但拆解子策略后发现：`VAULT` 的 `3.158x` 几乎全靠 `S2`（`+6.18pp`）与 `S3`（`+14.34pp`）中的 `3` 只暴涨牛股（`300903 +85.36%`、`688146 +51.35%`、`300489 +45.68%`），去掉这 `3` 笔后 `VAULT` 净值直接跌至 **`0.7728x`（亏损 `-22.72%`）**；且合并中唯一的 `S4` 交易（`+9.52%`）也跑输同日 `e4` 基础池（`+10.81%`）`-1.29pp`。")
    a("4. **`S2_Stage2B` 与 `W6B` 具备真 Alpha，但 `W6B` 受制于题材首板负 Beta**：`S2` 在 `IS / VAL / VAULT` 相对 `sc_orig >= 85` 子池仍稳健跑赢 `+3.27pp / +13.13pp / +8.72pp`；`W6B` 在四段纯 Alpha 全正且 `Q4_2026` 高达 `+5.97pp`，但主线首板 `T+2` 接力池在 `Q4_2026` 整体均益暴跌 `-9.64%`（即使最高分档 `60.6 到 83.8` 分也亏 `-6.59%`），导致实盘净值 `0.8967x`。")
    a("")

    a("## 四、G8 与 G10：分数单调性倒挂、阈值垂直悬崖与过拟合概率（PBO）")
    a("")
    a("### 4.1 跨四期分数分档单调性（Spearman 秩相关）")
    a("")
    a("| 策略对象 | 评测池样本量 (全期) | `IS` 分档 Spearman | `VAL_EX924` 分档 Spearman | `VAULT` 分档 Spearman | `Q4_2026` 分档 Spearman | `Q4_2026` 最高档 vs 最低档均益 | 单调性诊断 |")
    a("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for k in [
        "P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B",
        "ERBO_W4B_Base_895", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840", "W6B_MODEB_590",
    ]:
        mn = all_objs[k]["monotonicity"]
        q4_bins = mn["Q4_2026"].get("bins", [])
        if q4_bins:
            q4_str = f"{q4_bins[-1]['mean_pct']:+.2f}% vs {q4_bins[0]['mean_pct']:+.2f}%"
        else:
            q4_str = "无门开候选"
        diag_map = {
            "P1_V34_Merged": "混合池受S3拖累，IS(-1.0)与VAL(-0.6)倒挂",
            "S1_Orig_H15": "IS期完全失效(-0.83)，VAL/VAULT转向(+1.0)",
            "S1_Orig_H40": "IS接近随机(0.03)，H40样本过稀",
            "S2_Stage2B": "Stage2B微弱正向，但原始212k底分IS(-0.43)/VAL(-0.83)全倒挂",
            "S3_Orig": "108万全池IS(-1.0)/VAL(-0.83)全面倒挂；1533高分段VAL(-0.03)",
            "S4_Stage2B": "VAL(-0.20)与Q4_2026(-0.60)双双倒挂，高分失去区分度",
            "ERBO_W4B_Base_895": "VAULT以前完美(+1.0/+0.89)，Q4_2026极端反转至 -0.9429",
            "ERBO_W2A_Inst_T1O": "同样在Q4_2026出现 -0.8286 倒挂",
            "CM20_W4B_H4_C5_840": "全期排分顺滑，但尾部信号收益绝对值衰减至微利",
            "W6B_MODEB_590": "四段排分全程为正(+1.0 → +0.54)，排分能力在全线中最佳",
        }
        a(
            f"| {display_names[k]} | {mn['FULL']['n']:,} | {fmt(mn['IS']['bin_spearman'],3)} | "
            f"{fmt(mn['VAL_EX924']['bin_spearman'],3)} | {fmt(mn['VAULT']['bin_spearman'],3)} | "
            f"{fmt(mn['Q4_2026']['bin_spearman'],3)} | {q4_str} | {diag_map[k]} |"
        )

    a("")
    a("1. **最致命的实盘警告：`ERBO` 在 `2026/10` 至 `2026/12` 彻底倒挂**：`ERBO_W4B_Base_895` 在 `Q4_2026` 共 `1,105` 条买方候选中，`0` 到 `1.3` 分最低档平均赚 `+1.35%`，而 `51.0` 到 `92.6` 分最高档平均大亏 **`-3.12%`**（分档 `Spearman = -0.9429`），且高分区间因门槛卡在 `89.5` 导致两个月 `0` 笔成单。")
    a("2. **`S3_Orig` 全市场基础池单调性全面负向**：在 `1,083,237` 条 `elig_s3` 全池记录上，`IS` 与 `VAL_EX924` 的 6 档单调性分别低至 **`-1.00`** 与 **`-0.8286`**，即打分越高全池平均收益越低；即便是缩窄后的 `1,533` 条高分段，其 `VAULT` 行级相关性仍为 **`-0.0155`**，`VAL_EX924` 分档仍为 `-0.0286`。")
    a("")

    a("### 4.2 阈值邻域悬崖（`thr ± 1 / 2 / 3`）与 CSCV 过拟合概率")
    a("")
    a("| 策略对象 | 基准阈值 | `-2` 步净值 (笔数) | `-1` 步净值 (笔数) | `0` 步基准净值 | `+1` 步净值 (笔数) | `+2` 步净值 (笔数) | 单步最大悬崖 (`G8 <= 2.5pp`) | 15格严格通过率 (`>= 70%`) | `CSCV PBO` (`<= 0.25`) |")
    a("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    def _find_cliff(cl_list, key_field, target):
        for r in cl_list:
            if abs(float(r[key_field]) - float(target)) < 1e-6:
                return f"{r['full_mult']:.2f}x ({r['full_n']})"
        return "NA"

    for k in [
        "P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B",
        "ERBO_W4B_Base_895", "ERBO_W4B_Base_890", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840", "W6B_MODEB_590",
    ]:
        o = all_objs[k]
        cl = o["threshold_cliff"]
        g2 = o["gate_v2"]
        if k in ("P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B"):
            kf = "offset"
            b_lbl = {"P1_V34_Merged": "组合基准", "S1_Orig_H15": "125.0", "S1_Orig_H40": "125.0", "S2_Stage2B": "91.0", "S3_Orig": "118.0", "S4_Stage2B": "118.0"}[k]
            step_m = 2.0 if k.startswith("S1") else 1.0
            m2 = _find_cliff(cl, kf, -2.0 if k != "S1_Orig_H15" and k != "S1_Orig_H40" else -4.0)
            m1 = _find_cliff(cl, kf, -1.0 if not k.startswith("S1") else -2.0)
            z0 = _find_cliff(cl, kf, 0.0)
            p1_s = _find_cliff(cl, kf, 1.0 if not k.startswith("S1") else 2.0)
            p2_s = _find_cliff(cl, kf, 2.0 if not k.startswith("S1") else 4.0)
            if k.startswith("S1"):
                b_lbl += " (±2/4)"
        else:
            t0_map = {"ERBO_W4B_Base_895": 89.5, "ERBO_W4B_Base_890": 89.0, "ERBO_W2A_Inst_T1O": 88.0, "CM20_W4B_H4_C5_840": 84.0, "W6B_MODEB_590": 59.0}
            t0 = t0_map[k]
            b_lbl = f"{t0:.1f}"
            m2 = _find_cliff(cl, "thr", t0 - 2.0)
            m1 = _find_cliff(cl, "thr", t0 - 1.0)
            z0 = _find_cliff(cl, "thr", t0)
            p1_s = _find_cliff(cl, "thr", t0 + 1.0)
            p2_s = _find_cliff(cl, "thr", t0 + 2.0)
        a(
            f"| {display_names[k]} | {b_lbl} | {m2} | {m1} | **{z0}** | {p1_s} | {p2_s} | "
            f"**{g2['max_threshold_cliff_pp']:.2f}pp** (CAGR {g2['max_threshold_cliff_cagr_pp']:.1f}pp) | "
            f"**{g2['perturbation_pass_rate']*100:.1f}%** | **{g2['pbo']:.3f}** |"
        )

    a("")
    a("1. **`V3.4 (P1)` 的单阈值针孔效应**：`P1` 合并净值在阈值下移 `1` 分时，全期由 **`158.43x` 断崖跌至 `32.27x`**（`VAULT` 由 `3.16x` 跌至 `1.29x`）；上移 `1` 分飙至 `407.37x`，再上移 `1` 分又塌回 `80.37x`（单步 `CAGR` 跳变达 `65.98pp`，`15` 格严格通过率仅 **`26.7%`**）。单策略扰动中，只要将 `S4` 阈值从 `118` 下放 `1` 分至 `117`，`P1` 全期净值即暴跌 `85%`（`158.43x` 跌至 `24.14x`，`VAULT` 跌至 `1.11x`），证明 `158.43x` 极度依赖单仓卡位时机与少数极端高分边界。")
    a("2. **`W6B` 的 `59.0` 孤岛峰值**：`58.0` 分净值 `7.92x`、`59.0` 分骤升至 `13.20x`、`59.5` 分腰斩至 `6.31x`、`60.0` 分跌至 `4.42x`（且 `VAULT` 从 `1.31x` 转亏至 `0.79x`）。`15` 格邻域严格通过率仅 **`40.0%`**，说明 `59.0` 是典型样本内精确拟合的阈值孤岛。")
    a("3. **`S3_Orig` 的 `116/117/118` 三阶跃迁**：`116` 分仅 `1.96x`（`56` 笔），`117` 分突跳至 `12.59x`（`51` 笔），`118` 分回落至 `5.83x`（`41` 笔），单步单均收益跳变 `9.40pp`（`VAULT`），`15` 格通过率仅 **`13.3%`**。")
    a("4. **`CSCV` 过拟合概率普遍失控**：除因极端路径独占或单调边界形成伪低值外，`S1`（`0.829` 至 `0.957`）、`S2`（`0.843`）、`CM20`（`0.800`）、`S4`（`0.657`）、`ERBO`（`0.386`）与 `W6B`（`0.314`）的样本外排序衰减概率均大幅突破 `<= 0.25` 红线。")
    a("")

    a("## 五、各策略减参瘦身与实盘整改路线图")
    a("")
    a("### 1. 现役生产 `V3.4 (P1)` 实盘安全裁决：`NO GO`（严禁按当前全套参数无监管复利）")
    a("当前 `V3.4 (P1)` 存在四重直接威胁真金白银的硬伤：第一，`VAULT` 剔除前 `3` 笔最大盈利后净值为 **`0.7728x`（实际亏损 `-22.72%`）**；第二，`P1` 单阈值 `-1` 分净值缩水 `80%`、`S4` 降 `1` 分净值缩水 `85%`，对滑点与微观特征波动毫无容错空间；第三，实盘 `2026/10` 至 `2026/12` `S2` 与 `S3` 宏观门持续关闭、`S4` 全池倒挂且零成单，`P1` 两个月仅靠 `S1` 出手 `1` 笔，实盘与回测易发生操作性滑移（如 `2026/11/30` 回测触发 `688205` 而活态记录持仓为 `301306`）；第四，合并系统堆砌 `157` 个有效自由度，却只有 `85` 笔交易，属于典型的参数超载系统。实盘 Calmar（卡尔玛）比率表面虽达 `2.95`，但去尾后脆弱性极高。")
    a("")

    a("### 2. 分策略可落地减参瘦身清单（目标是全部压缩至 `DOF <= 12 到 18`，使 `N / DOF >= 3.0`）")
    a("")
    a("| 策略对象 | 当前 `DOF` / `N/DOF` | 必须剔除的过拟合源与冗余参数 | 减参目标与上线前门禁条件 |")
    a("| :--- | :--- | :--- | :--- |")
    a("| **1. 现役 `V3.4 (P1)` 主仓** | 157 / 0.54 | 砍掉 `S4` 占坑权与 `S1` 复杂条件树；取消子策略各套独立 `Stage2B` 叠加；禁止 `-1` 分导致暴跌的边界规则 | 降维重构为 `S2` 主核 + 极简 `S3` 共振双核（总 `DOF <= 25`），实盘降杠杆观察 |")
    a("| **2a. `S1` 政策 (15天/40天)** | 59 / 0.20 | 废除 `score_s1_v3` 内 `31` 个 `if` 分支与 `188` 个阶梯常数；停用 `f616` + `surge` 多参数双阀门；停止在 `12` 笔上微调 `40d` 改为 `15d` 持有期 | 因全期仅 `11` 到 `12` 笔，任何超 `3` 个参数的打分卡必然过拟合；降级为人工事件观察信号，禁止程序化独立配置 |")
    a("| **3. `S2` 轮动 `Stage2B`** | 50 / 1.54 | `sc_orig` 在 `212k` 全池单调倒挂；砍掉 `score_s2_rot1` 中多阶梯截断及重复拥挤度惩罚，保留 `Stage2B` 最核心的 `2` 个增量项（`d11_pm_hold` + `t1o_lhb_t0_lhasa` 线性版）+ `2` 到 `3` 个底层动量或换手因子 | 压至 `<= 15` 个 `DOF`（`N/DOF = 77 / 15 = 5.13`），取消连续多拐点 `PWL`，改用 3 档单调线性斜率并在 `IS` 验证 `PBO <= 0.25` |")
    a("| **4. `S3` 主升浪 原版** | 36 / 1.14 | 彻底重构底层打分卡：`score_s3_c` 在 `108` 万全池与 `VAL` 期单调倒挂，且 `116/117/118` 存在 `9.40pp` 垂直悬崖 | 删去 `score_s3_c` 碎片化截断惩罚，压缩至 `<= 10` 个单调线性因子（`N/DOF >= 4.0`），重点消除 `117` 分单一悬崖 |")
    a("| **5. `S4` 美股映射 `Stage2B`** | 54 / 0.30 | **立即下线暂停实盘**。`Stage2B` 7 条新 `PWL`（`36` 个常数）在 `VAULT` 倒亏 `-10.06pp`，且 `orig_sc` 的 `11` 块与 `elig_s4` 7 链硬映射自由度远超 `16` 笔样本上限 | 若保留美股映射追踪，彻底砍为仅 `3` 个硬指标（美股对应链 20 日强度 + 个股非过热位置 + 非一字开盘）观察池，严禁打分卡复利上线 |")
    a("| **6. `ERBO` 缩量二波 `W4B`** | 81 / 1.07 | 严禁四层串联堆叠：砍掉 `Wave 1A` 内 `53` 项中相关性重叠因子，移除 `Wave 2A` 二值硬罚与 `Wave 4B` 4 条重参数 `PWL` 的重复叠加；将 `E2_BASE` `8` 个离场参数简化为 `3` 项（硬止损 + 移动保盈 + 最长天数） | 目标压缩至 `<= 20` 个 `DOF`（`N/DOF >= 4.3`），且**必须先解决 `2026/10` 至 `2026/12` `-0.9429` 倒挂根因**（高分缩量股在弱势量化盘失效），未修复前禁止实盘 |")
    a("| **7. `CM20` 20cm补涨 `W4B`** | 90 / 1.94 | **不予立项（维持冻结）**。`Wave 4B` 新增的 `12` 个 `C5` 读出因子（`100+` 常数）导致严重过拟合（`PBO = 0.80`、`VAULT` 跑输大盘且相对 `W2A` 负贡献 `-0.37pp`） | 如需保留 20cm 观察线，全部剥离 `Wave 4B C5` 与 `Wave 2A` 重叠二值规则，回归 `<= 8` 因子的 `T+1` 开盘 + `H4` 极简框架 |")
    a("| **8. `W6B` 主线共振首板** | 52 / 2.13 | `27` 条 `0.1` 分精度 `PWL`（含 `9` 条去雷曲线、`223` 个常数）造就 `59.0` 针尖孤岛；通过特征 ablation（消融）合并同类去雷指标与主线二阶项，删去拐点 `PWL` 改用单调分段线性或 Z 分数等权合成 | 目标压缩至 `<= 14` 个线性因子（`N/DOF = 111 / 14 = 7.93`），并引入大盘或题材首板生态弱势降仓过滤（解决基础池 `-9.64%` 拖累），确认 `57` 到 `61` 阈值带平滑后再行复核 |")
    a("")

    text = "\n".join(lines) + "\n"
    out_md = AUDIT_DIR / "V34_OVERFITTING_FORENSIC_REPORT.md"
    out_md.write_text(text, encoding="utf-8")

    # Strict zh-delivery verification checks
    violations = []
    for ln_no, ln in enumerate(text.splitlines(), 1):
        # Skip pure markdown table delimiter lines
        if re.match(r"^\s*\|[\s:\-|]+\|\s*$", ln):
            continue
        # Check for prohibited dashes/em-dashes/en-dashes
        for ch in ("—", "–", "——"):
            if ch in ln:
                violations.append(f"L{ln_no} forbidden dash '{ch}': {ln[:80]}")
        # Check for prose hyphens (excluding negative numbers like -10.06, script filenames verify_astock_rd_gate.py, --mode, NO GO)
        cleaned = re.sub(r"verify_astock_rd_gate\.py|--mode|(?<![A-Za-z0-9])-\d+(?:\.\d+)?", "", ln)
        if "-" in cleaned:
            violations.append(f"L{ln_no} prose hyphen '-': {cleaned[:100]}")
        # Check process-trace forbidden words
        for bad in ("本次", "这次", "核对结果", "审计发现", "脚本", "重跑", "重建时", "改前", "漏剔", "待改", "待核"):
            if bad in ln:
                violations.append(f"L{ln_no} trace word '{bad}': {ln[:80]}")

    print(f"Wrote {out_md} ({len(text)} bytes, {len(text.splitlines())} lines). Hygiene violations: {len(violations)}")
    for v in violations[:15]:
        print("  VIOL:", v)
    assert len(violations) == 0, f"Hygiene check failed with {len(violations)} violations!"


if __name__ == "__main__":
    main()
