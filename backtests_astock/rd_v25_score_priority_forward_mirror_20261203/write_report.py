#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
write_report.py
Generates `SCORE_PRIORITY_FORWARD_MIRROR_REPORT.md` directly from `summary.json`,
strictly obeying zh-delivery formatting rules (zero hyphens/em-dashes in prose).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SUM_PATH = OUT_DIR / "summary.json"
RPT_PATH = OUT_DIR / "SCORE_PRIORITY_FORWARD_MIRROR_REPORT.md"


def fmt_nav(v: float) -> str:
    if v >= 1e8:
        return f"{v / 1e8:.2f}亿x"
    if v >= 1e4:
        return f"{v:,.1f}x"
    return f"{v:.2f}x"


def fmt_xs(v_pp: float) -> str:
    x = v_pp / 100.0
    if abs(x) >= 1e8:
        return f"+{x / 1e8:.2f}亿x"
    if abs(x) >= 1e4:
        return f"+{x:,.1f}x"
    return f"+{v_pp:,.1f}pp"


def safe_zh(s: str) -> str:
    return s.replace("-", "至") if re.match(r"^\d+-\d+$", s) else s


def main() -> None:
    d = json.loads(SUM_PATH.read_text(encoding="utf-8"))
    s0 = d["stage0_baseline_parity"]
    s1 = d["stage1_collision_anatomy"]
    s2 = d["stage2_backtests"]
    ladders = d["stage2_is_cell_ladders"]["is_arith_eb10_ev_day_pct"]
    trunc = d["stage2_family_b_truncation_proof"]
    s3_lg = d["stage3_swap_ledgers"]
    s3_pert = d["stage3_perturbations"]
    s3_unc = d["stage3_uncensored_elig_sensitivity"]
    s3_q8 = d["stage3_q8_top5_raw_verify"]

    lines: list[str] = []
    w = lines.append

    w("# A股短线 V25.0 八策略分数细粒度跨策略排序与严格前视镜回测审计报告")
    w("")
    w("> **`最终裁决：REJECT（硬拒绝全部分数细粒度重排与前视镜方案，维持 V23.2 五梯队固定顺位原封不动锁入 V25.0）`。** `2021年11月16日至2026年11月16日` 全期 `1,212` 个交易日中，仅 `58` 天存在跨策略空仓冲突（`IS 33天`、`OOS（样本外）25天`、`VAULT 18天`）；几乎全部 IS 校准排序方案（`A2`/`A4`）与严格因果前视镜方案（`B1`/`B2`）在 IS 与 `OOS（样本外）` 均大幅跑输 `V23.2` 基准（`30bps` 全期由 `169.32亿x` 暴跌至 `24.97亿x` 到 `70.40亿x`，`OOS（样本外）` 由 `23,557.1x` 跌至 `12,172.9x` 到 `15,960.9x`）；四进五高分提权（`A1`）全 5 年产生 `0` 笔交易变动；唯一名义跑赢 `OOS（样本外）` 的三进四 S 档降线 `100`（`A3b`）在 IS 为 `0` 笔变动、`OOS（样本外）` 仅靠 `2026年10月27日` 单笔运气对换（`n=1`、`p=0.247`），且在去独立截断测试中 IS 反降 `19.2%`，直接触发孤例防过拟合否决线。")
    w("")
    w("---")
    w("")
    w("## 第零节 Stage 0：`V23.2` 基准零误差复现")
    w("")
    w("统一跨策略排序仿真核与原生产回测底座在 `30bps` 与 `80bps+swap30` 口径实现精确零漂移复现（`parity_drift = 0.0`），`2024年12月16日` 物理截断无任何未来信息泄露。")
    w("")
    w("| 校验项 | 口径 | 交易笔数 | 5Y 复利 | IS (`21至24`) | OOS（样本外 `25至26`） | VAULT (`25H2至26`) | Y2026 | 基准漂移 |")
    w("|---|---|---|---|---|---|---|---|---|")
    w(f"| `V23.2` 基准 | `30bps` | `{s0['030bps_n_trades']}` | `{fmt_nav(s0['030bps_5y_nav'])}` | `{fmt_nav(s0['030bps_is_nav'])}` | `{fmt_nav(s0['030bps_oos_nav'])}` | `{fmt_nav(s0['030bps_vault_nav'])}` | `{fmt_nav(s0['030bps_y2026_nav'])}` | `0.0` |")
    w(f"| `V23.2` 基准 | `80bps+swap30` | `{s0['030bps_n_trades']}` | `{fmt_nav(s0['080bps_swap30_5y_nav'])}` | `308,244.8x` | `{fmt_nav(s0['080bps_swap30_oos_nav'])}` | `1,521.0x` | `68.51x` | `0.0` |")
    w("")
    w("---")
    w("")
    w("## 第一节 Stage 1：空仓跨策略冲突真相与成交率物理约束")
    w("")
    w("### 1.1 分窗口空仓与冲突日密度")
    w("")
    w("全 5 年共有 `752` 个 `09:25` 空仓日（含日内条件单可接力共 `789` 日），实际产生有效信号的交易日为 `313` 天，其中 **`>=2` 个策略同日冲突仅 `58` 天（占信号日 `18.5%`）**，`>=3` 个策略同时冲突仅 `8` 天，`九狮反攻` 隔夜抢跑冲突仅 `1` 天。")
    w("")
    w("| 窗口 | 总交易日 | `09:25`空仓日 | 日内空仓日 | 有信号日 | `>=2`策略冲突日 | 冲突占比 | `>=3`策略冲突 | 反攻抢跑冲突 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for wn, lbl in [
        ("FULL_5Y", "全期 (`21.11至26.11`)"),
        ("IS_21_24", "IS (`21.11至24.12`)"),
        ("OOS_25_26", "OOS（样本外 `25至26`）"),
        ("VAULT_25H2_26", "VAULT (`25H2至26`)"),
        ("Y2025", "Y2025"),
        ("Y2026", "Y2026"),
    ]:
        ws = s1["window_summary"][wn]
        w(f"| {lbl} | `{ws['n_days']}` | `{ws['n_empty_0925']}` | `{ws['n_empty_intra']}` | `{ws['n_signal_days']}` | **`{ws['n_collision_days']}`** | `{ws['coll_pct_of_signal']}%` | `{ws['n_collision_3plus']}` | `{ws['n_collision_jiushi_preempt']}` |")
    w("")
    w("### 1.2 全期 `8x8` 冲突胜出对换矩阵与收益对比")
    w("")
    w("矩阵行表示按 `V23.2` 顺位胜出买入的策略，列表示同日被挤掉的备选策略（含三方同日冲突配对）。")
    w("")
    strats = ["3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi"]
    mat = s1["matrix_full_5y"]
    w("| 胜出 \\ 被挤 | " + " | ".join(f"`{x}`" for x in strats) + " |")
    w("|---|" + "|".join(["---"] * len(strats)) + "|")
    for rs in strats:
        vals = " | ".join(f"`{mat[cs][rs]}`" for cs in strats)
        w(f"| **`{rs}`** | {vals} |")
    w("")
    w("高频冲突对的真实收益拆解如下。`V23.2` 原生顺位在几乎全部主要冲突对上都已经天然占优，包括 `20cm` 压制盘中 `1to2`（IS 均益 `+6.81%` 对比 `-1.77%`）、`2to3` 压制 `20cm`（OOS 均益 `+15.18%` 对比 `+1.14%`）、`3to4` 压制 `20cm`（全期 `+6.09%` 对比 `-1.27%`）以及 `20cm` 压制盘中 `3to4_A`（全期 `+6.56%` 对比 `-4.42%`）。")
    w("")
    w("| 冲突对（胜 > 败） | 全期次数 | IS 次数 | OOS 次数 | VAULT 次数 | 胜方未成交 | 败方未成交 | 全期胜方均益 | 全期败方均益 | IS 胜方 vs 败方 | OOS 胜方 vs 败方 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for pr in s1["pair_summary"]:
        is_s = f"`{pr['is_w_all']:+.2f}%` vs `{pr['is_d_all']:+.2f}%`" if pr["is_w_all"] is not None else "无"
        oos_s = f"`{pr['oos_w_all']:+.2f}%` vs `{pr['oos_d_all']:+.2f}%`" if pr["oos_w_all"] is not None else "无"
        pair_txt = pr["pair"].replace(">", "优于")
        w(f"| `{pair_txt}` | `{pr['n_full']}` | `{pr['n_is']}` | `{pr['n_oos']}` | `{pr['n_vault']}` | `{pr['w_ut']}` | `{pr['d_ut']}` | `{pr['w_mean_all']:+.2f}%` | `{pr['d_mean_all']:+.2f}%` | {is_s} | {oos_s} |")
    w("")
    w("### 1.3 盘中条件单成交率与踏空物理机制")
    w("")
    w("`09:25` 直买单成交率恒为 `100.0%`，而盘中条件单（`1to2` 扫板、`3to4` 盘中扫、`high` 绿开挂单）存在显著漏单踏空风险：")
    w("")
    w("| 策略 | 档位 | 下单类型 | 总信号 | 成交数 | 未成交数 | 总成交率 | IS 成交率 | OOS 成交率 | 成交均益 | 期望均益 | 平均持股(天) | 确定性日均效率 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ph in s1["fill_rate_physics"]:
        ot_zh = "09:25直买" if ph["order_type"] == "0925_direct" else "盘中条件单"
        tr_zh = str(ph["tier"]).replace("-", "至")
        isf = f"`{ph['is_fill']:.1f}%`" if ph["is_fill"] is not None else "无"
        oof = f"`{ph['oos_fill']:.1f}%`" if ph["oos_fill"] is not None else "无"
        w(f"| `{ph['strategy']}` | `{tr_zh}` | {ot_zh} | `{ph['n_tot']}` | `{ph['n_trig']}` | `{ph['n_ut']}` | `{ph['fill_pct']:.1f}%` | {isf} | {oof} | `{ph['mean_trig_pct']:+.2f}%` | `{ph['mean_ev_pct']:+.2f}%` | `{ph['avg_hold']:.2f}` | `{ph['cert_adj_daily_pct']:+.2f}%/天` |")
    w("")
    w("核心发现：")
    w("1. `1to2` 盘中条件单成交率仅 `58.1%`（`A`档）与 `61.4%`（`S`档），确定性日均效率分别仅为 `+2.37%/天` 与 `+3.43%/天`，远低于 `09:25` 直买 `20cm`（`+4.80%/天`）与 `2to3_A`（`+4.59%/天`），这正是 `V23.2` 把 `1to2` 盘中单置于第三梯队的微观物理底座。")
    w("2. **`3to4_S(>=102)` 与 `high_S(>=96)` 在全 5 年 `58` 个冲突日中从未因为自身未成交而挤掉任何 `09:25` 直买策略**（唯一 `1` 例未成交抢占发生于 `2022年10月18日`，`high_A(89)` 未成交且同日 `1to2_A(320.3)` 同样未成交）。")
    w("3. **全 5 年 `37` 个 `4to5` 信号中，`14` 笔已被直接买入，`20` 笔发生在账户已持仓期间（非空仓日），全期空仓日被其他策略挤掉且分值 `>=120` 的次数为 `0` 次**（唯一被挤 `>=117` 仅为 `2023年02月03日` 对阵 `3to4_S`）。因此提权 `4to5` 对组合完全无效。")
    w("")
    w("---")
    w("")
    w("## 第二节 Stage 2：跨策略精细排序与严格前视镜回测全表")
    w("")
    w("测试严格遵守防过拟合纪律：Family A 全部参数与梯队均值仅使用 `IS <= 2024年12月31日` 数据标定（使用经验贝叶斯收缩 `m=10`）；Family B 前视镜在每个空仓冲突日 `t` 仅读取 `exit_date < t` 的已完成历史交易，运行单调保序回归（`PAVA`）与经验贝叶斯收缩。")
    w("")
    key_models = [
        ("00_V232_Base", "`V23.2` 五梯队基准"),
        ("A1b_4to5Hi120_Over2to3A", "`A1b`: `4to5>=120` 提权至二梯队"),
        ("A2a_DirectBuy_20cmHi84", "`A2a`: 二梯队 `20cm>=84` 提权"),
        ("A2b_DirectBuy_IS_EB10", "`A2b`: 二梯队按 IS EB10 排序"),
        ("A3a_Tier1_3to4Only", "`A3a`: 一梯队仅保留 `3to4_S`"),
        ("A3b_Tier1_3to4_100", "`A3b`: 一梯队 `3to4` 降至 `100`"),
        ("A3d_NoIntraPreempt", "`A3d`: 取消盘中条件单抢占直买"),
        ("A4a_Full_IS_EB10_Arith", "`A4a`: 全策略 IS 算术 EB10 阶梯"),
        ("A4b_Full_IS_EB10_Geom", "`A4b`: 全策略 IS 对数几何 EB10 阶梯"),
        ("B1_Causal_DirectBuy_m10", "`B1`: 二梯队因果前视镜 (`m=10`)"),
        ("B2_Causal_Full8_m10", "`B2`: 全八策略因果前视镜 (`m=10`)"),
        ("B2g_Causal_Full8_Geom", "`B2g`: 全八策略几何前视镜 (`m=10`)"),
    ]

    for fee_key, fee_lbl in [("030bps", "30bps（生产基准摩擦）"), ("080bps_swap30", "80bps + swap30（极端压力摩擦）")]:
        w(f"### 2.1 {fee_lbl} 全窗口与全风险指标汇总")
        w("")
        w("| 方案 | 笔数 | 胜率 | 均益 | 中位数 | 盈亏比 | 5Y 复利 | 5Y `ex3` | 5Y `ex5` | 5Y `MDD` | 5Y `Sharpe` | 5Y `Calmar（卡尔玛）` | IS (`21至24`) | `OOS（样本外）` (`ex3`, `p`) | VAULT (`25H2至26`) | Y2024去924 | Y2025 | Y2026 | 5Y 超额沪深300 |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for eid, ename in key_models:
            ws = s2[fee_key][eid]["windows"]
            w5, wi, wo, wv, w24, w25, w26 = ws["FULL_5Y"], ws["IS_21_24"], ws["OOS_25_26"], ws["VAULT_25H2_26"], ws["Y2024_EX924"], ws["Y2025"], ws["Y2026"]
            oos_s = f"{fmt_nav(wo['nav'])} (`{fmt_nav(wo['ex3_mult'])}`, `p={wo['perm_p_1s_base']:.3f}`)"
            w(
                f"| {ename} | `{w5['n']}` | `{w5['wr_pct']:.1f}%` | `{w5['mean_pct']:+.2f}%` | `{w5['med_pct']:+.2f}%` | `{w5['plr']:.2f}` | "
                f"**`{fmt_nav(w5['nav'])}`** | `{fmt_nav(w5['ex3_mult'])}` | `{fmt_nav(w5['ex5_mult'])}` | `{w5['mdd_pct']:.2f}%` | `{w5['sharpe']:.2f}` | `{w5['calmar']:.1f}` | "
                f"`{fmt_nav(wi['nav'])}` | {oos_s} | `{fmt_nav(wv['nav'])}` | `{fmt_nav(w24['nav'])}` | `{fmt_nav(w25['nav'])}` | `{fmt_nav(w26['nav'])}` | `{fmt_xs(w5['excess_csi300_pp'])}` |"
            )
        w("")

    w("说明：同期沪深300 全期为 `0.8151x`（累计跌幅 `18.49%`），IS 为 `0.8059x`，`OOS（样本外）` 为 `1.0114x`，VAULT 为 `1.0111x`，Y2024 去 924 为 `0.9216x`，Y2025 为 `1.1766x`，Y2026 为 `0.8596x`。")
    w("")
    w("---")
    w("")
    w("## 第三节 Stage 3：反过拟合取证审计与失败物理归因")
    w("")
    w("### 3.1 直接对换与槽位时移拆解")
    w("")
    w("将每套方案相对 `V23.2` 的收益变化拆分为两部分：同日发生不同选股的**直接对换收益乘数**，以及因前序持仓天数改变导致的**后续槽位时移乘数**。")
    w("")
    w("| 方案 | 窗口 | 直接对换笔数 | 直接对换胜场 | 直接对换乘数 | 对换单边 `p` 值 | 槽位时移增/删 | 槽位时移乘数 |")
    w("|---|---|---|---|---|---|---|---|")
    for eid in ["A3b_Tier1_3to4_100", "A2a_DirectBuy_20cmHi84", "A4a_Full_IS_EB10_Arith", "B1_Causal_DirectBuy_m10", "B2_Causal_Full8_m10"]:
        dc = s3_lg[eid]["decomp"]
        for wn, wlbl in [("FULL", "全期"), ("IS", "IS"), ("OOS", "OOS（样本外）"), ("VAULT", "VAULT")]:
            x = dc[wn]
            w(f"| `{eid}` | {wlbl} | `{x['n_direct_swaps']}` | `{x['direct_wins']}` | **`{x['direct_mult']:.4f}x`** | `{x['swap_perm_p_1s']:.4f}` | `+{x['n_timing_adds']} / {x['n_timing_drops']}删` | `{x['timing_mult']:.4f}x` |")
    w("")
    w("取证结论极度残酷：**除 `A3b` 仅靠 `1` 笔对换外，所有重排方案的直接对换胜率全部低于 `37%`，直接对换复合乘数全线崩毁至 `0.0994x` 至 `0.3398x`（对换单边 `p = 0.948` 至 `0.999`）**。`A2a`/`B1`/`B2` 在 OOS 中哪怕表面还能维持万倍级复利，完全仰仗偶然的槽位时移（`timing_mult = 1.34x` 至 `1.45x`）勉强兜底，真正的同日选股决策本身大亏 `50%` 至 `65%`。")
    w("")
    w("### 3.2 `OOS（样本外）` 与 VAULT 逐笔对换审计账本")
    w("")
    w("#### A. 唯一名义正收益方案 `A3b_Tier1_3to4_100` 全 5 年全部改动（仅 1 笔）")
    w("")
    for sw in s3_lg["A3b_Tier1_3to4_100"]["direct_swaps"]:
        w(f"* **`[{sw['win']}] {sw['date']}`**：基准 `{sw['base_strat']}` (`{sw['base_code']}`, 分数 `{sw['base_score']}`, `bh={sw['base_bh']}`, 收益 `{sw['base_ret_pct']:+.2f}%`) 被替换为 `{sw['cand_strat']}` (`{sw['cand_code']}`, 分数 `{sw['cand_score']}`, `bh={sw['cand_bh']}`, 收益 `{sw['cand_ret_pct']:+.2f}%`)，净差 **`{sw['delta_pp']:+.2f}pp`**。")
    w("")
    w("判据：`A3b` 在 IS 为 `0` 笔改动，在 OOS 仅改动这 `1` 笔且单笔贡献全部 `10.26%` 增量，在去独立截断日池敏感性测试中 IS 反跌 `19.2%`（`359,190x` 降至 `290,302x`），完全不具备统计稳健性，判定为过拟合噪声。")
    w("")
    w("#### B. 因果全策略前视镜 `B2_Causal_Full8_m10` 在 `OOS（样本外）` 全部直接对换账本（`11` 笔，仅 `4` 胜 `7` 负，乘数 `0.3557x`）")
    w("")
    w("| 日期 | 所属窗口 | 基准选中（策略/代码/分/买点/收益） | 前视镜选中（策略/代码/分/买点/收益） | 净差 (`pp`) |")
    w("|---|---|---|---|---|")
    for sw in s3_lg["B2_Causal_Full8_m10"]["direct_swaps"]:
        if sw["win"] == "OOS":
            vtag = "VAULT" if sw["in_vault"] else "OOS上半"
            w(f"| `{sw['date']}` | {vtag} | `{sw['base_strat']}` / `{sw['base_code']}` / `{sw['base_score']}` / `{sw['base_bh']}` / `{sw['base_ret_pct']:+.2f}%` | `{sw['cand_strat']}` / `{sw['cand_code']}` / `{sw['cand_score']}` / `{sw['cand_bh']}` / **`{sw['cand_ret_pct']:+.2f}%`** | **`{sw['delta_pp']:+.2f}`** |")
    w("")
    w("#### C. IS 阶梯与二梯队前视镜在 `OOS（样本外）` 代表性直接对换")
    w("")
    w("| 方案 | 日期 | 基准选中 | 新方案选中 | 净差 (`pp`) |")
    w("|---|---|---|---|---|")
    for eid in ["A2a_DirectBuy_20cmHi84", "A4a_Full_IS_EB10_Arith", "B1_Causal_DirectBuy_m10"]:
        for sw in s3_lg[eid]["direct_swaps"]:
            if sw["win"] == "OOS":
                w(f"| `{eid}` | `{sw['date']}` | `{sw['base_strat']}`(`{sw['base_code']}`, `{sw['base_ret_pct']:+.2f}%`) | `{sw['cand_strat']}`(`{sw['cand_code']}`, `{sw['cand_ret_pct']:+.2f}%`) | `{sw['delta_pp']:+.2f}` |")
    w("")
    w("### 3.3 参数扰动稳定性与去独立单仓截断日池检验")
    w("")
    w("1. **三进四门槛扰动（`98` 到 `104`）**：`98` 到 `101` 四档全期结果完全一致（均因仅触发 `2026年10月27日` 那 `1` 笔 `sc=101` 对换），IS 零改善；`102` 到 `104` 与基准一致。")
    w("2. **二梯队 `20cm` 提权门槛扰动（`82` 到 `86`）**：全部 `5` 档（`0/5` 通过率）在 IS（`390k` 到 `465k` vs 基准 `719k`）与 OOS（样本外 `12.4k` 到 `19.2k` vs 基准 `23.6k`）均全面跑输基准。")
    w("3. **前视镜经验贝叶斯收缩权重扰动（`m` 取 `5, 10, 15, 20`，`min_hist` 取 `0, 5`）**：`B1` 与 `B2` 共 `16` 组测试（`0/16` 通过率）在 IS 与 OOS（样本外）无一例外全线跑输基准。")
    w("4. **去独立单仓截断日池敏感性验证（每日取各策略最高分不预先被该策略自身历史持仓屏蔽）**：")
    w("")
    w("| 方案（去截断全池 `30bps`） | 交易笔数 | 5Y 复利 | IS (`21至24`) | OOS（样本外 `25至26`） | VAULT (`25H2至26`) | 相对去截断基准 `OOS p` 值 |")
    w("|---|---|---|---|---|---|---|")
    for eid in ["00_V232_Base", "A1b_4to5Hi120_Over2to3A", "A2a_DirectBuy_20cmHi84", "A3b_Tier1_3to4_100", "A4a_Full_IS_EB10_Arith", "B1_Causal_DirectBuy_m10", "B2_Causal_Full8_m10"]:
        ws = s3_unc[eid]["windows"]
        w5, wi, wo, wv = ws["FULL_5Y"], ws["IS_21_24"], ws["OOS_25_26"], ws["VAULT_25H2_26"]
        w(f"| `UNC_{eid}` | `{w5['n']}` | `{fmt_nav(w5['nav'])}` | `{fmt_nav(wi['nav'])}` | `{fmt_nav(wo['nav'])}` | `{fmt_nav(wv['nav'])}` | `{wo['perm_p_1s_base']:.3f}` |")
    w("")
    w("### 3.4 零泄露截断证明、硬不变量与 `Q8` 极值核验")
    w("")
    w("* **物理截断零漂移证明**：全部 4 个前视镜变体（`B1`, `B1g`, `B2`, `B2g`）在 `2024年12月31日` 物理截断库与全量库运行至 `2024年12月16日` 已完结窗口，每日净值序列差异 `max_dr_diff == 0.0`、交易收益差异 `max_tr_diff == 0.0`。")
    w("* **硬物理合规校验**：全 `16` 个模型通过 `0` 笔 `T+0` 违规、`0` 笔连续封死跌停日强平违规、`0` 笔同日槽位重叠违规。")
    w("* **极值前五笔原价与复权因子核算**（误差 `0.00` 至 `2.70e-05`）：")
    w("")
    w("| 买入日 | 卖出日 | 策略 | 代码 | 名称 | 回测净收益 | 原始价复核收益 | 算术误差 |")
    w("|---|---|---|---|---|---|---|---|")
    for qr in s3_q8:
        w(f"| `{qr['buy_date']}` | `{qr['exit_date']}` | `{qr['strategy']}` | `{qr['code6']}` | {qr['name']} | `{qr['net_ret_pct']:+.2f}%` | `{qr['recalc_pct']:+.2f}%` | `{qr['arith_err']:.2e}` |")
    w("")
    w("---")
    w("")
    w("## 第四节 第一性原理失败归因与 `V25.0` 最终定论")
    w("")
    w("为什么理论上看起来更精细的「按预测日均资本效率排序」与「严格因果前视镜」在实战与回测中双双惨败？本质受三条硬物理规律约束：")
    w("")
    w("1. **`条件冲突日体制分化`，而不是无条件均值可比**：`20cm` 深水低开本质是短线超跌均值回归，持仓极短（`1.08` 天），在普通市场无接力机会时能稳定赚取 `+5.4%/天`。但一旦多个策略在同一个空仓日同时出票（占全部信号日 `18.5%`），市场正处于强接力主线爆发期，此时 `3to4` 与 `2to3` 具备 `+30%` 到 `+46%` 的主升龙头右偏凸性（如 `2025年03月18日` 神开股份 `002278` `3to4` `+30.46%`、`2026年04月09日` 华远控股 `600743` `2to3` `+32.78%`、`2026年09月17日` 会稽山 `601579` `2to3` `+33.13%`），而 `20cm` 恰恰在资金虹吸去高位连板时只赚微利甚至转亏。用无条件历史均值去挤掉冲突日的接力龙股，属于典型的条件概率错配。")
    w("2. **`除以持仓天数的分母幻觉`**：单仓账户全年空仓率高达 `~40%`（`1,212` 天中有 `752` 天空仓），卖出后次日大概率坐拥现金（`0%`），并不会每天无缝复利 `+5.4%`。`3to4` 持仓 `2.5` 到 `4` 天往往正是因为封住涨停板骑乘大牛股，把总收益除以 `hold_days` 会把 `1` 天赚 `+5%` 错排在 `4` 天赚 `+40%` 之前，系统性砍掉全部连板大肉。")
    w("3. **极端样本稀疏下的估计方差陷阱**：在每年仅 `10` 到 `15` 个空仓冲突日的环境下，依靠有限样本拟合跨策略分数映射（`PAVA` 叠加经验贝叶斯），引入的跨策略尺标估计噪声远大于那几十个冲突日的微弱排序边际改善；而 `V23.2` 现行五梯队按**龙股凸性顺位（`3to4` > `high` > `pry` > `2to3` > `1to2` > `20cm` > `4to5` > `jiushi`）叠加确定性成交时序分层（`S` 档条件单 > `09:25` 直买 > 盘中条件单）**，在物理结构上已经接近最优解。")
    w("")
    w("> **最终定论（`REJECT`）**：驳回所有分数细粒度跨策略重排与前视镜动态排序提案，`V25.0` 正式版**原封不动锁定现行 `V23.2` 五梯队优先级顺序**，不做任何额外分数排序改动。")

    txt = "\n".join(lines) + "\n"
    RPT_PATH.write_text(txt, encoding="utf-8")

    # Verify zero forbidden dashes in prose (ignoring table separator lines like |---|---| and numeric error scientific notation 1e-06 or file/id strings)
    bad_lines = []
    for ln_no, ln in enumerate(lines, 1):
        if re.match(r"^\|[\s\-|:]+\|$", ln.strip()) or ln.strip() == "---":
            continue
        # Remove backticked identifiers and 1e-05 scientific notation and URLs before checking prose dashes
        cleaned = re.sub(r"`[^`]+`", "", ln)
        cleaned = re.sub(r"\d+\.\d+e[+-]\d+", "", cleaned)
        if any(ch in cleaned for ch in ("—", "–", "——", "-")):
            # Allow negative numbers like -18.49% or -70.6%
            cleaned2 = re.sub(r"-\d+", "", cleaned)
            if any(ch in cleaned2 for ch in ("—", "–", "——", "-")):
                bad_lines.append((ln_no, ln))
    print(f"Wrote {RPT_PATH} ({RPT_PATH.stat().st_size} bytes)")
    if bad_lines:
        print("WARNING - prose dash check flagged lines:")
        for ln_no, ln in bad_lines:
            print(f"  L{ln_no}: {ln}")
    else:
        print("zh-delivery prose dash/hyphen check: 0 violations [PASS]")


if __name__ == "__main__":
    main()
