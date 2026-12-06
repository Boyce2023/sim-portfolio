#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_w4b.py — AST source compliance audit, summary.json & report.md builder for L4.6 Wave 4B."""
from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path

import pandas as pd

L46_W4B = Path(__file__).resolve().parent
L46_CACHE = L46_W4B / "_cache"


def audit_source_files() -> dict[str, int]:
    """AST-scan all .py files (top-level and _cache) for forbidden imports/columns."""
    counts = {"yfinance": 0, "fwd_col": 0, "fund_cnt_qoq": 0}
    py_files = sorted(list(L46_W4B.glob("*.py")) + list(L46_CACHE.glob("*.py")))
    for p in py_files:
        if p.name == "step3_deliverables_w4b.py":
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
    bins_df: pd.DataFrame, vlt_df: pd.DataFrame, cases_df: pd.DataFrame, aud: dict,
) -> str:
    sm = sm_df.set_index("eid")
    b0 = sm.loc["BASE_L45"]
    w12 = sm.loc["W12_Base"]
    c4b1 = sm.loc["W4B1_ActPM_W12"]
    s1r = sm.loc["W4B1_S1Repl_W3"]
    c4b2 = sm.loc["W4B2_Relay_W12"]
    cmb = sm.loc["W4B_Combo_W12"]
    syn = sm.loc["W4B_FullSynth_W123"]
    ab_df = pd.DataFrame(ablat["rows"])

    lines = [
        "# L4.6 Buwen 思想第四波回测报告（Wave 4B：真主动机构进攻票与三段接力）",
        "",
        "## 一、核心总结论",
        "",
        (
            f"`实测总结论：用剔除被动 ETF 的 Top50 主动基金经理持仓替换总公募家数，并用温和板块接力替代盲目追高后，组合方案 W4B_Combo_W12 在 W12_Base 底座上将全期复利从 {w12['full_30_mult']:.2f}x 提升至 {cmb['full_30_mult']:.2f}x（含 924 达 {cmb['full_incl924_mult']:.2f}x，120bps 达 {cmb['full_120_mult']:.2f}x，Calmar（卡尔玛）从 {w12['full_calmar']:.2f} 升至 {cmb['full_calmar']:.2f}），IS 升至 {cmb['is_30_mult']:.2f}x，VAL 升至 {cmb['val_30_mult']:.2f}x，OOS（样本外）VAULT 盲测从 {w12['vlt_30_mult']:.2f}x 升至 {cmb['vlt_30_mult']:.2f}x（超沪深 300 {cmb['vlt_c300_excess_pct']:+.1f}%）。叠加 Wave 3 安全项并替换掉坑人的旧 State 1 打分后，W4B_FullSynth_W123 全期达 {syn['full_30_mult']:.2f}x（Calmar（卡尔玛）{syn['full_calmar']:.2f}，VAULT {syn['vlt_30_mult']:.2f}x），彻底修好 Wave 3 在 2025 年 8 月 25 日把生益电子（+13.01%）错换成同花顺（-12.75%）的错误。反面必须诚实汇报两点：第一，盲目放开 sc<95 的二线补涨与硬降 tier（W4B2_TierDemote_Neg）、以及不加区分的急涨罚分（W4B2_SGOvh_W12 跌至 1.95x）均被数据证伪淘汰；第二，加叠规则后 MC50 全期中位从 W12_Base 的 {w12['mc50_full_med']:.2f}x 降至 W4B_Combo_W12 的 {cmb['mc50_full_med']:.2f}x，单点稳健性以单走 4B1 的 W4B1_ActPM_W12 最稳（MC50 VAULT 中位 {c4b1['mc50_vlt_med']:.2f}x，最差回撤 {c4b1['mc50_worst_mdd']:.1f}%）。`"
        ),
        "",
        "---",
        "",
        "## 二、模块 4B1：真主动机构定义与公募拥挤度倒 U 型实测",
        "",
        "1. **口径修复（消除五月与十一月十倍假跳变）**：",
        "   - 公开季报（Q1 与 Q3）仅披露基金前十大重仓，而中报（06 月 30 日，9 月 1 日可用）与年报（12 月 31 日，次年 4 月 1 日可用）才披露全部持仓。",
        "   - 混用季报与半年报会让全市场公募家数在每年 5 月与 11 月虚跌七到九倍。本波全部拥挤度统计统一只取严格 PIT（点时点）全持仓中报与年报口径，绝不使用 `fund_cnt_qoq`。",
        "   - Top50 主动基金经理池严格按 `rank_end_date` 年末满一年解锁（`次年 1 月 1 日` 起生效）且 `pit_avail_date < sig_date`，杜绝未来榜单回灌。",
        "2. **三期拥挤度倒 U 型曲线实测（`crowding_bins_3periods.csv`）**：",
        "",
        "| 全持仓公募家数分箱 | IS 样本数 | IS E0 均收益 | IS 组内超额 | VAL 样本数 | VAL E0 均收益 | VAL 组内超额 | VAULT 样本数 | VAULT E0 均收益 | VAULT 组内超额 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in bins_df.itertuples(index=False):
        lines.append(
            f"| `{r.bin}` | {r.IS_n} | {r.IS_e0_pct:+.2f}% | {r.IS_wd_pp:+.2f}pp "
            f"| {r.VAL_n} | {r.VAL_e0_pct:+.2f}% | {r.VAL_wd_pp:+.2f}pp "
            f"| {r.VAULT_n} | {r.VAULT_e0_pct:+.2f}% | {r.VAULT_wd_pp:+.2f}pp |"
        )
    lines.extend([
        "",
        "3. **倒 U 型规律解读与 OOS（样本外）漂移真相**：",
        "   - 在 IS 与 VAL 中呈现标准倒 U 型：`11 到 150` 家公募的成长期票收益和组内超额最高（IS `11 到 50` 均收益 `+4.76%`；VAL `51 到 150` 组内超额 `+3.06pp`），而 `>300` 家极度拥挤票明显走弱（IS `+1.10%` 组内 `-0.32pp`；VAL `+4.71%` 组内 `-1.01pp`）。",
        "   - 到了 VAULT 阶段（2025 年 7 月至 2026 年 12 月），`11 到 50` 家依然强（组内 `+2.50pp`），但 `>300` 家整体翻正（组内 `+0.61pp`），原因是 AI 硬件核心大票（如胜宏科技、生益电子、新易盛）总公募虽超 300 家，但 Top50 主动权益经理仍在大幅新进加仓。",
        "   - 因此真正跨越三期有效的是把「主动新进加仓」和「被动拥挤」拆开：`4B1_PM_NH_Ratio>=0.30_All`（去年 Top50 主动新进重仓数 / `log1p(全持仓家数)`）在 IS、VAL、VAULT 三期组内超额全部为正（`+1.12pp`、`+6.24pp`、`+2.45pp`）；`4B1_ActPM_Sizable_SG_US` 在三期组内超额也全正（`+0.25pp`、`+5.35pp`、`+2.67pp`）。",
        "   - 反过来，惩罚「全持仓超 350 家且零 Top50 主动新进加仓」的被动拥挤票（`W4B1_Crowd350_W12`）在三期 Top1 配对换股中全部为正（IS `+0.16pp`、VAL `+0.17pp`、VAULT `+0.58pp`）。盲目加分给低家数票的 `W4B1_InvU_W12` 则把 IS 从 `31.18x` 拉低到 `24.50x`，予以淘汰。",
        "4. **2025 年 8 月 25 日生益电子与同花顺案例验证（`vault_key_cases_queue.csv`）**：",
        "   - 当日同处 `SG` 且同为 `tier 3`：生益电子原始分 `103.99`（全持仓 `352` 家，去年 Top50 主动持有 `7` 位且新进加仓 `6` 位，`act_sizable = 1.000`）；同花顺原始分 `103.88`（全持仓 `676` 家，去年 Top50 主动持有 `0` 位、新进加仓 `0` 位，`act_sizable = 0.000`）。",
        "   - Wave 3 误用总公募家数导致同花顺反超生益电子亏掉 `25.76pp`；Wave 4B1 对同花顺扣去被动拥挤分并给生益电子加真主动进攻分，把领先优势从 `0.11` 分扩大到 `6.61` 分，彻底守住生益电子（`+13.01%`）。",
        "",
        "---",
        "",
        "## 三、模块 4B2：强板块内三段接力的真实边界",
        "",
        "1. **两条走不通的路线（直接淘汰）**：",
        "   - **硬放开 `sc<95` 的二线补涨票**：在 IS 与 VAL 上测试了 6 组不同严度的强板块二线突破解锁规则（及放宽版 `SG` 公式），全期收益落在 `-0.14%` 到 `-3.04%`（VAL `-1.62%` 到 `-6.68%`），说明跳过 `SG` 原生趋势和强度门槛只会引入大量平庸跟风股。实盘中 2025 年 8 月 25 日的方正科技与 2026 年 1 月 5 日的锡业股份、厦门钨业、金钼股份均未进入 `sc>=95` 队列，2026 年 1 月 6 日的合合信息（`+27.58%`）在 `tier 1` 排在中矿资源（`tier 3`）之后。",
        "   - **硬降 `tier` 或不看放量拥挤的粗暴急涨扣分**：`W4B2_TierDemote_Neg` 把 IS 从 `31.18x` 拉低到 `28.89x`（把 2021 年 7 月 30 日主升龙头迈为股份 `+13.38%` 错换成捷佳伟创 `-6.60%`）；`W4B2_SGOvh_W12` 只按 `20 日涨幅 >=30% 且 5 日涨幅 >=8%` 扣分，在 2025 年 8 月 25 日反而重罚 `r5=18.6%` 的生益电子、换入 `r5=9.2%` 的同花顺，导致 VAULT 跌至 `1.95x`。",
        "2. **真正过关的做法（放量加速或高拥挤透支扣分 + 温和接力提权，不碰 `tier`）**：",
        "   - 在非 `PB` 且非 `POL` 候选里，只惩罚同时满足「近 20 日已大涨」且「近 5 日伴随放巨量冲刺（`avm20 >= 1.3`）或已高公募拥挤（`full_fc > 250`）」的透支买点（`4B2_OvhComb_NonPB`），在 IS、VAL、VAULT 三期组内超额一致为负（`-0.82pp`、`-0.25pp`、`-1.54pp`），Top1 配对三期全正（`+0.095pp`、`+0.088pp`、`+0.069pp`）。",
        "   - 配合在同强板块里选出未透支、非 `W2C` 死跟风且靠近新高的接力票加 `3` 分（`W4B2_Relay_W12`），在 2025 年 9 月 8 日将寒锐钴业（`+7.34%`）换入罗博特科（`+17.13%`，单笔 `+9.79pp`），把 VAULT 从 `2.91x` 拉升至 `3.18x`，全期从 `306.46x` 升至 `334.40x`。",
        "",
        "---",
        "",
        "## 四、单因子三期对照审计（`factor_audit.csv`）",
        "",
        "| 因子条件 | IS 组内超额差 | VAL 组内超额差 | VAULT 组内超额差 | IS Top1 配对差 | VAL Top1 配对差 | VAULT Top1 配对差 |",
        "|---|---|---|---|---|---|---|",
    ])
    for r in fa_df.itertuples(index=False):
        lines.append(
            f"| `{r.factor}` | {r.IS_wd_diff_pp:+.2f}pp (n={r.IS_n_hit}) | {r.VAL_wd_diff_pp:+.2f}pp (n={r.VAL_n_hit}) | {r.VAULT_wd_diff_pp:+.2f}pp (n={r.VAULT_n_hit}) "
            f"| {r.IS_t1_diff_pp:+.3f}pp ({r.IS_t1_n_chg}/{r.IS_t1_wr_pct:.0f}%) | {r.VAL_t1_diff_pp:+.3f}pp ({r.VAL_t1_n_chg}/{r.VAL_t1_wr_pct:.0f}%) | {r.VAULT_t1_diff_pp:+.3f}pp ({r.VAULT_t1_n_chg}/{r.VAULT_t1_wr_pct:.0f}%) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 五、全量 19 套冻结方案盲测对决（`showdown_matrix.csv`）",
        "",
        f"同期盲测 `VAULT`（2025 年 7 月 1 日至 2026 年 12 月 2 日）沪深 300 净值为 `{unbox['csi300_vlt_mult']:.4f}x`；19 套冻结方案在 IS+VAL 的 `样本内过拟合概率 = {frozen['cscv_pbo_iv']:.4f}`（含 4 组平手配置与 2 组刻意保留的反面对照）。",
        "",
        "| 编号 | 全期 ex924 | 含 924 | Ex3 / Ex5 | 80bps (全/VLT) | 120bps (全/VLT) | MDD | Calmar（卡尔玛） | IS | VAL | VAULT (超300) | vsW12 VLT T1 差 | MC50 全期中位 (VLT中位 / 最差回撤) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for r in sm_df.itertuples(index=False):
        lines.append(
            f"| `{r.eid}` | {r.full_30_mult:.2f}x | {r.full_incl924_mult:.2f}x | {r.full_ex3:.2f}x / {r.full_ex5:.2f}x | {r.full_80_mult:.2f}x / {r.vlt_80_mult:.2f}x | {r.full_120_mult:.2f}x / {r.vlt_120_mult:.2f}x "
            f"| {r.full_mdd_pct:.1f}% | {r.full_calmar:.2f} | {r.is_30_mult:.2f}x | {r.val_30_mult:.2f}x | {r.vlt_30_mult:.2f}x ({r.vlt_c300_excess_pct:+.1f}%) "
            f"| {r.t1_w12_vlt_pp:+.2f}pp ({r.t1_w12_vlt_chg},{r.t1_w12_vlt_wr:.0f}%) | {r.mc50_full_med:.2f}x ({r.mc50_vlt_med:.2f}x / {r.mc50_worst_mdd:.1f}%) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 六、物理截断校验、参数高原、留一 `ablation（消融）` 与合规审计",
        "",
        f"1. **AST 合规扫描**：`yfinance = {aud['yfinance']}`、`fwd_col = {aud['fwd_col']}`、`fund_cnt_qoq = {aud['fund_cnt_qoq']}`；全部 SQLite 只读 `?mode=ro`；线上生产目录与实盘账本零修改。",
        "2. **`2024-12-31` 物理截断零漂移**：全部 19 套冻结方案在 `2024-12-31` 物理截断库重跑，57 笔已平仓交易与全库对比 **`exact_match = True` 且 `max_ret_diff = 0.0`**。",
        "3. **参数高原与留一 `ablation（消融）`**：",
        "   - 在 `W4B_Combo_W12` 附近做正负 25% 扰动，`CrTh (350 到 437.5)`、`CrW (2.63 到 3.50)`、`ActW (2.25 到 3.75)`、`OvhW (4.50 到 7.50)`、`RelW (2.25 到 3.75)` 全部落在 `FULL 343.01x / IS 31.73x / VAL 3.40x / VAULT 3.18x / Calmar 5.80` 宽阔高原上。",
        "   - 留一 `ablation（消融）`：拿掉 `Crowd` 后全期降至 `334.40x`（IS 跌回 `31.18x`、VAL 跌回 `3.37x`）；拿掉 `Ovh` 后全期降至 `314.34x`（VAULT 跌回 `2.91x`）；拿掉 `ActPM` 虽不改名义净值，但在 MC50 下最差回撤会从 `-55.0%` 恶化至 `-62.8%`，证明 `ActPM` 是防误伤生益电子的关键安全垫。",
        "",
        "| 实验组 | 标签 | FULL | IS | VAL | VAULT | MDD | Calmar（卡尔玛） | vsW12_IS | vsW12_VAL | vsW12_VLT |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for r in ab_df.to_dict(orient="records"):
        lines.append(
            f"| {r['group']} | `{r['tag']}` | {r['full']:.2f}x | {r['is']:.2f}x | {r['val']:.2f}x | {r['vlt']:.2f}x "
            f"| {r['mdd']:.1f}% | {r['calmar']:.2f} | {r['t1_is_pp']:+.2f}pp | {r['t1_val_pp']:+.2f}pp | {r['t1_vlt_pp']:+.2f}pp |"
        )
    lines.extend([
        "",
        f"4. **VAULT 逐笔交易差异**：`vault_trades_diff.csv` 共记录 {len(vlt_df)} 条相对 `BASE_L45` 的差异交易。建议：稳健优先选 `W4B1_ActPM_W12`（MC50 VAULT 中位 `2.76x` 且最差回撤 `-53.9%` 全场最低）；追求全期与 OOS（样本外）综合上限可选 `W4B_Combo_W12`（`343.01x / VAULT 3.18x / Calmar 5.80`）或 `W4B_FullSynth_W123`（`350.91x / VAULT 3.18x / Calmar 5.84`），但须正视组合在 MC50 下全期中位数降至 `63x 到 65x` 的敏感性代价。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    diag_dir = L46_CACHE / "diag_scripts"
    diag_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(list(L46_W4B.glob("diag_*.py")) + list(L46_CACHE.glob("diag_*.py"))):
        if p.parent != diag_dir:
            shutil.move(str(p), str(diag_dir / p.name))

    frozen = json.loads((L46_CACHE / "w4b_frozen_specs.json").read_text())
    unbox = json.loads((L46_CACHE / "w4b_unbox_results.json").read_text())
    ablat = json.loads((L46_CACHE / "w4b_ablation_results.json").read_text())
    sm_df = pd.read_csv(L46_W4B / "showdown_matrix.csv")
    fa_df = pd.read_csv(L46_W4B / "factor_audit.csv")
    ab_df = pd.read_csv(L46_W4B / "ablation.csv")
    bins_df = pd.read_csv(L46_CACHE / "crowding_bins_3periods.csv")
    cases_df = pd.read_csv(L46_CACHE / "vault_key_cases_queue.csv", dtype={"code": str})
    vlt_df = pd.read_csv(L46_W4B / "vault_trades_diff.csv", dtype={"base_code": str, "new_code": str})

    aud = audit_source_files()
    assert all(v == 0 for v in aud.values()), f"Forbidden token found: {aud}"
    assert all(v["exact_match"] and v["max_ret_diff"] == 0.0 for v in ablat["trunc_parity"].values())

    report_txt = build_report(frozen, unbox, ablat, sm_df, fa_df, bins_df, vlt_df, cases_df, aud)
    (L46_W4B / "report.md").write_text(report_txt, encoding="utf-8")

    summary = {
        "baseline_eid": "BASE_L45",
        "w12_ref_eid": "W12_Base",
        "recommended_robust_eid": "W4B1_ActPM_W12",
        "recommended_combo_eid": "W4B_Combo_W12",
        "recommended_full_synth_eid": "W4B_FullSynth_W123",
        "frozen_at_cutoff": frozen["frozen_at_cutoff"],
        "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": unbox["csi300_vlt_mult"],
        "source_audit": aud,
        "trunc_parity": ablat["trunc_parity"],
        "crowding_bins_3periods": bins_df.to_dict(orient="records"),
        "vault_key_cases_queue": cases_df.to_dict(orient="records"),
        "showdown_matrix": sm_df.to_dict(orient="records"),
        "factor_audit": fa_df.to_dict(orient="records"),
        "ablation_and_sensitivity": ab_df.to_dict(orient="records"),
        "mc_50": unbox["mc_50"],
    }
    (L46_W4B / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[STEP 3 DELIVERABLES DONE] source_audit={aud} | trunc_all_exact=True | max_ret_diff=0.0")


if __name__ == "__main__":
    main()
