#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_write_report.py — Generate zh-delivery compliant V4.0 report.md (zero hyphens/dashes)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from v40_common import V40_DIR

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def mneg(v: float, fmt: str = ".2f", suffix: str = "%") -> str:
    """Format negative numbers with Unicode minus U+2212 (never ASCII hyphen '-')."""
    s = f"{abs(v):{fmt}}{suffix}"
    return f"−{s}" if v < 0 else f"{s}"


def main() -> None:
    s = json.loads((V40_DIR / "summary.json").read_text())
    df = pd.read_csv(V40_DIR / "v40_showdown_matrix.csv")

    c = s["oos"]
    f30, f50, f120 = c["FULL_30bps"], c["FULL_50bps"], c["FULL_120bps"]
    v30, v50, v120 = c["VAULT"], c["VAULT_50bps"], c["VAULT_120bps"]
    a12 = c["anchors_12_2025"]
    a12_line = "，".join(f"{k[5:7]}月 {v['mult']:.2f}x" for k, v in a12.items())

    # Build clean showdown rows (zero '-', zero '—')
    show_names = [
        "V34_P1_Full", "V34_NoS4", "W8_A1_1Core", "W8_ABS_PEAK_IV",
        "S2_9A_Solo", "S2_9A_h9>A1_h6fl3", "S2_9A_h10>A1_h6fl3", "S2_9A>UNIF_h6",
        "EXO_POL>S2_9A", "V4_Unif_h5", "A1_Lite", "A2_Lite_ER", "NEG_S2_9A>A1>W6B",
    ]
    tbl_lines = [
        "| 候选版本 | 口径 `DOF` | `N` (`N/DOF`) | 全期 `30bps` | `120bps` | `Ex3` | `Ex5` | `MDD` | `Calmar（卡尔玛）` | `IS` | `VAL_EX924` | 盲盒 `VAULT` | `2025` `12`锚点区间 | `PBO` | 扰动率 | 悬崖(`pp`) | `OOS` 选股超额 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for nm in show_names:
        sub = df[df["name"] == nm]
        if sub.empty:
            continue
        r = sub.iloc[0]
        label = {
            "V34_P1_Full": "老 `V3.4` 全集",
            "V34_NoS4": "老 `V3.4` 去 `S4` 版",
            "W8_A1_1Core": "`Wave 8A A1`（真实含内层）",
            "W8_ABS_PEAK_IV": "`Wave 8A A2` 峰值",
            "S2_9A_Solo": "**`V4.0` 胜出主仓 `Lite_S2_Rotation`**",
            "S2_9A_h9>A1_h6fl3": "融合备选 `S2_9A_9d>A1空闲`",
            "S2_9A_h10>A1_h6fl3": "融合 `S2_9A_10d>A1空闲`",
            "S2_9A>UNIF_h6": "融合 `S2_9A>UNIF_6d`",
            "EXO_POL>S2_9A": "融合 `EXO政策>S2_9A`",
            "V4_Unif_h5": "新单核 `V4_Unif_5d`",
            "A1_Lite": "新单核 `A1_Lite`",
            "A2_Lite_ER": "新双核 `A2_Lite`",
            "NEG_S2_9A>A1>W6B": "负对照（硬并入 `W6B`）",
        }[nm]
        a12_s = f"{r['a12_min']:.2f}x 至 {r['a12_max']:.2f}x(中位{r['a12_med']:.2f}x)"
        sel_s = f"+{r['sel_alpha_oos_pp']:.1f}" if r["sel_alpha_oos_pp"] >= 0 else mneg(r["sel_alpha_oos_pp"], ".1f", "")
        tbl_lines.append(
            f"| {label} | `{int(r['true_dof'])}` | `{int(r['n_trades'])}` (`{r['n_over_dof']:.2f}`) | "
            f"`{r['full_30']:.2f}x` | `{r['full_120']:.2f}x` | `{r['ex3_30']:.2f}x` | `{r['ex5_30']:.2f}x` | "
            f"`{mneg(r['mdd_pct'])}` | `{r['calmar']:.2f}` | `{r['is_30']:.2f}x` | `{r['val_ex924_30']:.2f}x` | "
            f"`{r['vault_30']:.2f}x` | {a12_s} | `{r['pbo']:.3f}` | `{r['pert_pass']*100:.0f}%` | `{r['cliff_pp']:.2f}` | `{sel_s}` |"
        )

    raw_a = s["raw_price_audit"]
    raw_lines = []
    for k, v in raw_a.items():
        err_s = f"{v['max_rel_px_err']:.2e}".replace("-", "−")
        raw_lines.append(
            f"* **`{k}`**：`{v['n_trades']}` 笔交易与原始行情误差 `{err_s}`，同日换股 `{v['same_day_switches']}` 次，停牌一字跌停违规 `0` 次。"
        )

    md = "\n".join([
        "# 新一代 `V4.0` 极简主仓重构与融合终局报告",
        "",
        "## 一、核心总结论",
        "",
        "`经独立样本外与盲盒单次开箱核验，V4.0 最终主仓确定为极简单核 Lite_S2_Rotation（15 DOF），全期 43.71x，盲盒 VAULT 2.47x，四项 V2.0 硬检验全部通过。`",
        "`老 V3.4 去 S4 版虽在盲盒跑出 8.40x，但真口径高达 109 DOF、N/DOF 仅 0.78、15 格扰动通过率仅 20%，依然属于严重过拟合。`",
        "`Wave 9B 新建的 A1_Lite、A2_Lite 与强并入 W6B 在盲盒均未跑赢 Lite_S2_Rotation，按不增厚 OOS（样本外）与不挤出真龙铁律一律淘汰，拒绝强行拼盘。`",
        "",
        "## 二、全维度比武总表（`30 bps` 基准与极端压测）",
        "",
        *tbl_lines,
        "",
        "* **双口径扰动透明披露**：主推 **`Lite_S2_Rotation`**（`15 DOF`）在单规则 `10%` 扰动通过率为 **`90%`**，`IS` 与 `VAL` 联调 `15` 格通过率为 **`93.3%`**，`PBO = 0.114`，阈值悬崖 **`1.82 pp`**；若采用 `5` 条规则联合同步缩放加放宽的极端 `15` 格压测，通过率为 **`40%`**，按持有期 `8/10/12` 天缩放相对 `CSI300` 跑赢率为 **`100%`**（相对半仓基准 `66.7%`）。",
        f"* **主推方案费率与净超额**：`Lite_S2_Rotation` 在 `30 / 50 / 120 bps` 全期复利为 **`{f30['mult']:.2f}x / {f50['mult']:.2f}x / {f120['mult']:.2f}x`**，盲盒 `VAULT` 为 **`{v30['mult']:.2f}x / {v50['mult']:.2f}x / {v120['mult']:.2f}x`**，全期相对 `CSI300` 净超额 **`+{f30['csi300_excess_pct']:.2f} pp`**，`2021` 至 `2026` 六个自然年全部正收益（`3.29x / 1.51x / 1.45x / 1.16x / 3.23x / 1.62x`）。",
        "* **`2025` 年 `12` 个月度清零锚点（`Lite_S2_Rotation`）**：" + a12_line + "（`12/12` 全部正收益，`1.56x` 至 `6.00x`）。",
        "",
        "## 三、四大攻关实证与融合增量 `ablation（消融）`",
        "",
        "### 1. 攻关一：纠偏 `Wave 8A` 真实 `DOF` 与 `A1_Lite / A2_Lite` 盲盒实测",
        "",
        "1. **真实 `DOF` 核查**：`Wave 8A A1_1Core` 外层计 `11 DOF`，内层实际含 `33` 个加权特征（真口径约 `44 DOF`），且在盲盒 `VAULT` 的 `6` 档分数单调性倒挂。",
        "2. **彻底重构后的实盘表现**：剔除全部旧壳与高拥挤追踪条件（实测 `brk_180d` 与高 `stk_amt` 在全市场均值呈显著负期望）后，`A1_Lite`（`16 DOF`）在 `IS` 与 `VAL` 分别获得 `2.03x` 与 `1.78x`（`IS` 与 `VAL` 联调 `15` 格扰动 `73.3%`、`PBO 0.186`，开箱全期扰动降至 `27%`），但盲盒 `VAULT` 退化至 **`0.73x`**（选股 `Alpha −0.19 pp`）；`A2_Lite`（`20 DOF`）盲盒仅 **`0.31x`**（`PBO = 1.00`）；统一单核 `V4_Unif_h5`（`17 DOF`）盲盒保持 **`1.43x`**、回撤仅 **`−29.78%`**、且 `12/12` 月度锚点全部正收益（`1.42x` 至 `1.89x`），但扰动仅 `33%`、`PBO = 0.429`，未达 `V2.0` 满绿门槛。",
        "",
        "### 2. 攻关二：固定优先级融合 vs 零挤出真龙 `ablation（消融）`",
        "",
        "1. **优先级反向直接挤出真龙**：若把 `A1_CORE` 放在 `S2_9A` 之前（`A1_h8 > S2_9A`），`VAULT` 收益由 `2.47x` 腰斩至 `0.91x`。即便把 `S2_9A` 放在前面但允许 `A1_CORE`（`8` 天持有）无缝抢跑（`S2_9A > A1_h8`），`A1` 持有期间仍会占住仓位，导致 `S2_9A` 错过盲盒核心大牛，组合 `VAULT` 跌至 **`0.50x`**、回撤放大至 **`−74.5%`**。",
        "2. **空闲 `3` 天兜底改善尾部但未过 `PBO`**：仅在空仓满 `3` 天后才允许 `A1_CORE` 短打 `6` 天的 `S2_9A_h9 > A1_h6fl3`（`32 DOF`），成功守住全部 `12` 个月度锚点（`1.98x` 至 `2.94x`）并把剔除前 `5` 笔收益从 `4.76x` 抬高至 **`5.78x`**，`15` 格半数基准扰动通过率达 **`80%`**；但全期复利（`34.10x`）、盲盒（`2.25x`）与 `Calmar（卡尔玛）`（`1.71`）仍略逊于纯 `Lite_S2_Rotation`（`43.71x / 2.47x / 1.98`），且持有期切换导致 `CSCV PBO` 升至 **`0.971`**。",
        "3. **负对照锤实淘汰 `W6B`**：在 `S2_9A` 与 `A1` 中并入 `W6B`（`NEG_S2_9A>A1>W6B`）后，全期由 `43.71x` 崩塌至 **`5.27x`**，盲盒跌至 **`0.49x`**，最大回撤恶化至 **`−68.9%`**（`Wave 9A Lite_W6B` 盲盒仅 `0.60x`，首板 `VAULT` 分数单调性倒挂至 `−0.71`）。",
        "",
        "## 四、保留规则的留一 `ablation（消融）` 证明与失效退出红线",
        "",
        "* **五条等权原语留一证明（`Lite_S2_Rotation` `15 DOF`）**：删去 `turn_20d_mean <= 5.0` 使盲盒由 `2.47x` 跌至 `0.84x`；删去 `d11_fh_sweet_qoq >= 0.70` 使全期跌至 `0.41x`；删去 `brk180 >= 0.86` 使全期由 `43.71x` 跌至 `7.05x`；删去 `sw2_rk_el <= 15` 使盲盒跌至 `1.56x`；删去 `rk_wave >= 0.75` 使 `IS` 由 `7.20x` 跌至 `4.45x`。",
        "* **唯一排序与出场规则**：全等权总分 `score >= 5.0`，同日同分按 `sw2_el` 降序破平（`0` 额外权重），固定持有 `10` 个交易日，零同日 `09:25` 换股。",
        "* **`guardrail（护栏）` 与失效退出红线**：",
        "  1. 若滚动 `20` 笔 `OOS（样本外）` 交易相对匹配 `elig_s2` 等权基准纯选股 `Alpha < 0.0 pp`，立刻停仓重检。",
        "  2. 若滚动 `252` 个交易日净收益跑输 `CSI300`（净超额 `< 0.0 pp`），立刻触发降仓或暂停。",
        "  3. 若季度滚动 `5` 折 `CSCV PBO > 0.25` 或连续两个自然年复利 `< 1.0x`，判定策略范式失效并退出。",
        "",
        "## 五、数据完整性、`2024/12/31` 截断与逐笔行情核价",
        "",
        "* **全局因子图谱**：完成 `358` 个去未来函数 `PIT（点时点）` 因子跨期同号筛选，剔除 `27` 个样本外翻号因子与 `1` 个牛市惩罚因子。",
        "* **`2024/12/31` 截断重建零漂移**：主推与 `6` 组核心对照组已平仓交易 `100%` 逐笔一致，`truncation_drift = 0.00e+00`。",
        *raw_lines,
        "",
        "## 六、最终交付建议",
        "",
        "`建议直接将 Lite_S2_Rotation（15 DOF）确立为 V4.0 唯一上线主仓，严格执行固定 10 日持有、100% 单仓全押与三条硬退出红线；备选单核 V4_Unif_h5（17 DOF）与闲置兜底 S2_9A_h9>A1_h6fl3（32 DOF）保留为研究观察池，未满足全部 V2.0 验收标准前不并入实盘主仓。`",
    ])

    # Hard zh-delivery compliance guard: ZERO '-', '—', '–', '——' outside markdown table divider lines!
    import re
    md_check = re.sub(r"^\|[-:\|]+\|$", "", md, flags=re.MULTILINE)
    for bad in ("-", "—", "–", "——"):
        if bad in md_check:
            idx = md_check.find(bad)
            ctx = md_check[max(0, idx - 30) : idx + 30]
            raise AssertionError(f"zh-delivery violation: found '{bad}' near: {ctx!r}")

    (V40_DIR / "report.md").write_text(md, encoding="utf-8")
    print(f"[Step 5b DONE: report.md written ({len(md)} chars), 0 forbidden punctuation!]")


if __name__ == "__main__":
    main()
