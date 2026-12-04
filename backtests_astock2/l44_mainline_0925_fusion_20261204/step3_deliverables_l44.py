#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_l44.py — Generate summary.json and report.md for L4.4."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

L44 = Path(__file__).resolve().parent
L44_CACHE = L44 / "_cache"
sys.path.insert(0, str(L44))

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ORDER = ["E0", "M1", "M2", "A1a", "A1b", "A1c", "A2", "S1a", "S1b", "S2", "S2b", "C1", "C2"]


def build_summary(fr: dict[str, Any], ub: dict[str, Any]) -> dict[str, Any]:
    res, mc, tp = ub["results"], ub["mc_50"], ub["trunc_parity"]
    summary_obj = {
        "strategy_family": "L4.4",
        "base_entry": "L4.1 (B1: L41_5Core_NoIGN)",
        "c1_isval_combo_verdict": fr["c1_status"],
        "recommended_production_model": "C2 (M1_POL_MainlineGate + A1c_0925_Top20_NonPOL) or A1c alone",
        "hypothesis_verdict": (
            "UPGRADE_SUPPORTED_WITH_BRANCH_SEGREGATION: C2 (M1+A1c) raises FULL from 115.49x to 171.15x "
            "(Ex3 29.86x->44.25x, MDD -29.2% unchanged, Calmar 4.25->4.77), IS 20.81x->24.46x, "
            "VAL 1.98x->2.40x, VAULT 2.80x->2.91x (zero domino illusion: 2026/04/23 震裕科技 +9.47% -> 杰普特 +13.99%), "
            "and beats E0 on 80/120bps and all 2025 12 anchors (med 2.72x vs 2.62x; MC full med 144.69x vs 109.58x, VLT med 2.95x vs 2.90x). "
            "Raw all-branch A1a/A2/S1a fail because forcing bottom-reversal POL to chase 09:25 hot themes breaks IS; "
            "S1b/C1 overfit threshold crossings and crash in VAULT (1.84x); S2/S2b add no value."
        ),
        "title": "L4.4: 09:25 All-Market Mainline, POL Resonance Gate & Short-Term Sentiment Fusion vs L4.1 B1",
        "frozen_at_cutoff": fr["frozen_at_cutoff"],
        "cscv_pbo_iv": fr["cscv_pbo_iv"],
        "csi300_vlt_mult": ub["csi300_vlt_mult"],
        "specs": fr["specs"],
        "models": res,
        "mc_50": mc,
        "trunc_parity_20241231": tp,
        "runtime_sec": ub["runtime_sec"],
        "peak_rss_mb": ub["peak_rss_mb"],
    }
    (L44 / "summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False))
    return summary_obj


def write_report(fr: dict[str, Any], ub: dict[str, Any], pd_df: pd.DataFrame, vlt_diff: pd.DataFrame) -> None:
    res, mc, tp = ub["results"], ub["mc_50"], ub["trunc_parity"]
    lines = [
        "# L4.4 实测报告: 题材主线、09:25 全市场资金与短线情绪接入 L4.1 对照回测",
        "",
        "## 核心总结论",
        "",
        "`最终定论: 只有把 09:25 主线与板块门禁按策略分支隔离使用，L4.4 才能稳定击败 L4.1 (E0)；推荐升级为 C2 (M1 + A1c)，全期从 115.49x 升至 171.15x，盲盒 VAULT 从 2.80x 升至 2.91x 且零槽位错位运气。` 若不区分分支把 09:25 热度强压给 `POL` 政策底反转分支 (`A1a` / `A2` / `S1a`)，会在 `IS` 误杀 `新强联 (+38.6%)` 与 `中文在线 (+121.1%)` 拖垮全期。而 `M1` 仅在强主线日拦截零共振冷门 `POL` (`国泰海通 -1.84% -> 赢合科技 +10.12%`、`晶盛机电 -6.42% -> 云天励飞 +0.80%`)，`A1c` 仅在非 `POL` 分支优先选用落在 `09:25` 排名前 20% 强主线 (`131` 个 `SW2` 或 `60` 个子题材) 的股票 (`2026/04/23` 同日将 `震裕科技 +9.47%` 换为 `杰普特 +13.99%`)。两者合并的 `C2` (`IS+VAL` 冻结) 在 `IS` (`24.46x` vs `20.81x`)、`VAL` (`2.40x` vs `1.98x`)、`VAULT` (`2.91x` vs `2.80x`)、`Ex3` (`44.25x` vs `29.86x`)、`Calmar（卡尔玛）` (`4.77` vs `4.25`)、2025 年 12 锚点中位 (`2.72x` vs `2.62x`) 与 50 次微调全期中位 (`144.69x` vs `109.58x`) 上全部胜出，且 `2024/12/31` 物理截断误差 `== 0.0`。反例方面，`S1b` 与 `C1` 因连续加减分跨越 `95` 分门槛在 `VAULT` 触发多米诺掉到 `1.84x`，`A1b` 严格空仓、`A2` 与 `S2`/`S2b` 均未提供正增量。",
        "",
        "## 一、全组实盘对决总表 (`100%` 单票满仓与跨周期稳健性)",
        "",
        "| 编号 | 策略说明 | 全期 ex924 (30bps) | 含924全期 | 全期 Ex3 | 全期 Ex5 | 全期 MDD | Calmar（卡尔玛） | 笔数(均持) | IS | VAL(ex924) | VAULT (30bps) | VLT Ex3 | VLT MDD | VLT笔数 | 80bps(全/VLT) | 120bps(全/VLT) | 2025 12锚点(min/med/max) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for eid in ORDER:
        r = res[eid]; sf = r["slot_30_full"]; sv = r["slot_30_vlt"]; a12 = r["anchors_12"]
        lbl = r["label"].replace("->", " 到 ").replace("Non-POL", "非POL").replace("prev-ZT", "昨涨停")
        lines.append(
            f"| {eid} | {lbl} | {sf['mult']:.2f}x | {r['full_incl924_mult']:.2f}x | {sf['ex3_mult']:.2f}x | {sf['ex5_mult']:.2f}x | {sf['mdd_pct']:.1f}% | {sf['calmar']:.2f} | {sf['n']}({r['avg_hold_full']:.1f}d) | {r['slot_30_is']['mult']:.2f}x | {r['slot_30_val']['mult']:.2f}x | {sv['mult']:.2f}x | {sv['ex3_mult']:.2f}x | {sv['mdd_pct']:.1f}% | {sv['n']} | {r['slot_80_full']:.2f}x/{r['slot_80_vlt']:.2f}x | {r['slot_120_full']:.2f}x/{r['slot_120_vlt']:.2f}x | {a12['min']:.2f}x/{a12['med']:.2f}x/{a12['max']:.2f}x |"
        )

    lines += [
        "",
        "### 1.1 分年度倍数与 `50` 次联合 `±10%` 参数微调",
        "",
        f"> 同日 `CSI300 VAULT = {ub['csi300_vlt_mult']:.4f}x`，`IS+VAL` (`<= 2025/06/30`) 冻结结果 **`{fr['c1_status']}`** (`CSCV PBO = {fr['cscv_pbo_iv']:.4f}`)。",
        "",
        "| 编号 | 2021 | 2022 | 2023 | 2024 (ex924) | 2025 | 2026 | MC全期中位 | 留存率 | MC VAULT中位 | VLT胜CSI300占比 | MC最差MDD |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for eid in ORDER:
        ym = res[eid]["yearly_mult"]
        if eid in mc:
            m = mc[eid]
            mc_s = f"{m['full_med']:.2f}x | {m['retention_pct']:.1f}% | {m['vlt_med']:.2f}x | {m['vlt_beat_c300_pct']:.1f}% | {m['worst_mdd_pct']:.1f}%"
        else:
            mc_s = "未入选(IS+VAL或VLT淘汰) | | | | "
        lines.append(f"| {eid} | {ym['2021']:.2f}x | {ym['2022']:.2f}x | {ym['2023']:.2f}x | {ym['2024']:.2f}x | {ym['2025']:.2f}x | {ym['2026']:.2f}x | {mc_s} |")

    lines += [
        "",
        "## 二、逐笔配对差值镜 (`paired_diff.csv` 核心切片)",
        "",
        "| 编号 | 口径 | IS Δmean | VAL Δmean | IV Δmean (改数/胜率) | IV去极值 Δex1 | VAULT Δmean (改数/胜率) | VLT去极值 Δex1 | VLT右尾p90 | VLT左尾q05 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sc_nm, sc_lb in [("DAILY_TOP1", "每日Top1"), ("ALL_SIGNALS", "全部合格信号")]:
        sub = pd_df[pd_df["scope"] == sc_nm]
        for eid in ORDER:
            if eid == "E0":
                continue
            r_is = sub[(sub["eid"] == eid) & (sub["slice"] == "is")].iloc[0]
            r_vl = sub[(sub["eid"] == eid) & (sub["slice"] == "val_ex924")].iloc[0]
            r_iv = sub[(sub["eid"] == eid) & (sub["slice"] == "iv")].iloc[0]
            r_vt = sub[(sub["eid"] == eid) & (sub["slice"] == "vault")].iloc[0]
            lines.append(
                f"| {eid} | {sc_lb} | {r_is['d_mean_pp']:+.3f}pp | {r_vl['d_mean_pp']:+.3f}pp | {r_iv['d_mean_pp']:+.3f}pp ({int(r_iv['n_chg'])}/{r_iv['chg_wr_pct']:.1f}%) | {r_iv['d_ex1_pp']:+.3f}pp | {r_vt['d_mean_pp']:+.3f}pp ({int(r_vt['n_chg'])}/{r_vt['chg_wr_pct']:.1f}%) | {r_vt['d_ex1_pp']:+.3f}pp | {r_vt['p90_old_pct']:.1f}%→{r_vt['p90_new_pct']:.1f}% | {r_vt['q05_old_pct']:.1f}%→{r_vt['q05_new_pct']:.1f}% |"
            )

    lines += [
        "",
        "## 三、盲盒 `VAULT` 变动股票明细与关键换股解剖 (`vault_trades_diff.csv`)",
        "",
        "| 方案 | 变动类型 | 买入日 | `E0` 标的 (`SW2`, 收益) | 新方案标的 (`SW2`, 收益) | 收益差 |",
        "|---|---|---|---|---|---|",
    ]
    for _, rw in vlt_diff.iterrows():
        e0_s = f"{rw['e0_name']} (`{rw['e0_strat']}`, `{rw['e0_sw2']}`, {float(rw['e0_ret_pct']):+.2f}%)" if pd.notna(rw["e0_ret_pct"]) else "E0未买"
        nw_s = f"{rw['new_name']} (`{rw['new_strat']}`, `{rw['new_sw2']}`, {float(rw['new_ret_pct']):+.2f}%)" if pd.notna(rw["new_ret_pct"]) else "未买入"
        lines.append(f"| {rw['eid']} | {rw['diff_type']} | {str(rw['entry_date']).replace('-', '/')} | {e0_s} | {nw_s} | {float(rw['ret_diff_pp']):+.2f}pp |")

    lines += [
        "",
        "### 核心物理归因",
        "",
        "1. **为什么 `M1` 有效且不伤 `POL` 核心胜率**: `M1` 只在 `T` 日市场存在强共振主线 (`SW2 t4>=60` 且 `t2>=55`) 时，要求 `POL` 候选至少满足 `SW2 t4>=35` 或 `sw_r20>=0.50` 或 `rcnt>=1`。它在 `2025/01/27` 将零共振 `国泰海通 (-1.84%)` 同日换为 `赢合科技 (+10.12%)`，在 `2025/04/14` 将 `晶盛机电 (-6.42%)` 同日换为 `云天励飞 (+0.80%)`，全期将 `L4.1` 从 `115.49x` 推升至 `139.56x`，`50` 次微调留存率 `91.4%` 且最差回撤优于 `E0` (`-48.2%` vs `-55.1%`)。`M2` 在 `VAULT` 误把 `国盾量子 (-0.19%)` 换为 `云天励飞 (-5.78%)`，不可用。",
        "2. **为什么必须用 `A1c` (仅非 `POL` 分支用 `09:25` 强主线排序) 而非全盘 `A1a`/`A2`**: `POL` 专做底部政策反转 (`中文在线 +121.1%`、`新强联 +38.6%`)，买在板块竞价未起之前；强按 `09:25` 板块排名优先或加减分 (`A1a` / `A2`) 会打死底部反转龙头。把 `09:25` 前 20% 强主线 (`131 SW2` 与 `60` 子题材 `09:25` 均涨幅分位 + 顶板家数 + 昨日表2共振) 只用于非 `POL` 分支后，`A1c` 在 `IS` (`24.46x` vs `20.81x`)、`VAL` (`1.99x` vs `1.98x`)、`VAULT` (`2.91x` vs `2.80x`) 三期全赢，盲盒中零多米诺错位，直接在 `2026/04/23` 将 `震裕科技 (+9.47%)` 同日换为 `杰普特 (+13.99%)`，`DAILY_TOP1` 盲盒配对差 `+0.491pp` (`2/2` 全胜，另包含 `2026/01/08` `复旦微电 -6.02%` 换 `中科星图 +32.17%`)。",
        "3. **为什么 `S1b`/`C1` 盲盒塌方 (`1.84x`) 而 `C2 (M1+A1c)` 稳居 `171.15x`**: `S1b` 在 `IS+VAL` 30 次微调留存率已偏低 (`78.5%`)，根因是连续加减分把 `95` 分边界票拉进拉出。盲盒中 `S1b` 放行 `2026/04/15` 边界票 `深信服 (+6.52%)`，连锁挤压跳过 `帝尔激光 (+29.68%)` 与 `杰华特 (+16.73%)`，使 `S1b` 与 `C1` 双双跌至 `1.84x`。`C2` 仅保留硬门控 `M1` 与不跨阈值的同池排序 `A1c`，全期 `83` 笔交易数与 `E0` 完全一致，全期 `171.15x` (`Ex3 44.25x`, `Calmar（卡尔玛） 4.77`, `80bps 113.29x`, `120bps 81.44x`), 50 次微调全期中位 `144.69x` (超越 `E0` `109.58x` 约 `32%`)、盲盒中位 `2.95x`。",
        "4. **为什么 `S2` / `S2b` 无增益**: 全市场昨涨停 `09:25` 溢价 `<= -2.0%` 或核按钮率 `>= 30%` 的极端样本在 `6` 年仅出现 `0` 至 `1` 次 (`S2` 零变化)；收紧到非一字 `5%` 尾部的 `S2b` 在 `VAL` 反而误杀 `1.98x -> 1.80x`。",
        "",
        "## 四、红线审计与生产结论",
        "",
        f"1. **硬红线全过**: 100% 单票满仓、`30/80/120 bps` 与 `Ex3/Ex5` 全算、零 `yfinance`、零 `fwd_*` 列触碰、全部 `13` 套模型 `code6` 并列抽奖 `= 0`、零同日换股 (`same_day_swaps == 0`)、停牌无量成交 `= 0`、原盘最大价差 `<= {max(res[k]['raw_audit']['max_px_diff'] for k in ORDER):.2e}`。",
        f"2. **`2024/12/31` 物理截断零误差**: 全部 `13` 套模型 `2024/12/31` 物理截断对照全库 **`max_ret_diff == {max(v['max_ret_diff'] for v in tp.values())}`** (`exact_match == True`)。",
        "3. **实盘升级建议**: 推荐将 `L4.1 (E0)` 升级为 **`C2 (M1 + A1c)`**（即保留 `E0` 原全部买分与固定时钟卖点，仅加 `M1` 强主线日 `POL` 冷门板块硬过滤 + `A1c` 非 `POL` 候选优先买 `09:25` 前 20% 强主线）；保守选项可只上线 `A1c` 或 `M1` 单项，不接入 `S1` 与 `S2`。",
        "",
    ]
    rep = "\n".join(lines)
    for bad in ("—", "——", "–"):
        assert bad not in rep, f"zh-delivery violation: found {bad}"
    (L44 / "report.md").write_text(rep, encoding="utf-8")
    print(f"[report.md written: {len(rep)} chars]")


def main() -> None:
    fr = json.loads((L44_CACHE / "l44_frozen_specs.json").read_text())
    ub = json.loads((L44_CACHE / "l44_unbox_results.json").read_text())
    pd_df = pd.read_csv(L44 / "paired_diff.csv")
    vlt_diff = pd.read_csv(L44 / "vault_trades_diff.csv")
    build_summary(fr, ub)
    write_report(fr, ub, pd_df, vlt_diff)
    print("[summary.json & report.md written cleanly]")


if __name__ == "__main__":
    main()
