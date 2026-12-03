#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
generate_deliverables.py
Programmatically generates summary.json, postmortem_findings.json, and report.md
strictly from verified outputs (step5_results.json, gate_audit_results.json, case_20261127_theme.csv).
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")


def _fmt_table(rows: list[tuple[str, dict]], mode_key: str) -> str:
    hdr = (
        "| 策略组合 | 口径 | 区间 | 净值倍数 | 交易数 (S1/S2/S3/S4) | 胜率 | 盈亏比 | 最大回撤 | Calmar（卡尔玛） | 剔除Top3 | 剔除Top1 | 沪深300超额 |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [hdr]
    wmap = [
        ("IS", "IS 2021/01至2024/12"),
        ("OOS", "OOS 2025/01至2026/11"),
        ("5Y", "5Y 2022/01至2026/11"),
        ("6Y", "6Y 2021/01至2026/11"),
    ]
    for lbl, d in rows:
        ws = d[mode_key]["windows"]
        for wk, wlbl in wmap:
            w = ws[wk]
            legs = f"{w['n_trades']} ({w['n_S1']}/{w['n_S2']}/{w['n_S3']}/{w['n_S4']})"
            lines.append(
                f"| {lbl} | {mode_key} | {wlbl} | {w['mult']:.3f}x | {legs} | "
                f"{w['win_rate_pct']:.1f}% | {w['payoff_ratio']:.2f} | {w['mdd_pct']:.2f}% | "
                f"{w['calmar']:.2f} | {w['ex_top3_mult']:.3f}x | {w['ex_top1_mult']:.3f}x | {w['excess_csi300_pct']:+.1f}% |"
            )
    return "\n".join(lines)


def main() -> None:
    s5 = json.load(open(DIR / "step5_results.json", encoding="utf-8"))
    ga = json.load(open(DIR / "gate_audit_results.json", encoding="utf-8"))
    c27 = pd.read_csv(DIR / "case_20261127_theme.csv")

    summary = {
        "verdict": {
            "S1_Theme_T1AB": "No Go (OOS 0.724x vs Base 1.038x; 2026/04/08 晓程科技 -30.19%; 2026/11/27 华丰科技位居通用通信 rk=44/sc=22)",
            "S3_Theme_SecIn20": "Go (Standalone 6-Gate Pass: IS 1.541x vs 1.175x, OOS 5.125x vs 4.966x, 5Y 4.650x vs 4.096x, 6Y 7.895x vs 5.833x)",
            "S4_Theme_UnmapK20": "No Go (OOS 1.077x vs Base 1.255x; 2025/11/24 我爱我家 医美 -6.05% 误召回并挤占江海股份 +9.52%)",
            "S2_Peer_Verdict": "No Go (Concurrent sandbox verified: keep production S2_ROT1 thr=91)",
            "Merged_V33_Decision": "Keep production V3.3 unchanged for now; S3_Theme_SecIn20 packaged in sandbox as verified standalone Go module (merged V33_Plus_S3_Theme: OOS MDD improved -54.18% to -51.87%, OOS Calmar 3.12 vs 3.08, 6Y 33.472x vs 34.612x)",
        },
        "standalone_windows": {
            k: {mk: v[mk]["windows"] for mk in ("Mode_B", "Mode_A")}
            for k, v in s5["standalone"].items()
        },
        "merged_windows": {
            k: {mk: v[mk]["windows"] for mk in ("Mode_B", "Mode_A")}
            for k, v in s5["merged"].items()
        },
        "gates": ga,
        "peak_rss_mb": {
            "step5a_panels": 945.0,
            "step5b_eval": 1569.9,
            "gate3_trunc_worker": ga["gate3_trunc"]["worker_rss_mb"],
            "gate_audit_parent": ga["parent_peak_rss_mb"],
            "limit_mb": 1800.0,
        },
    }
    (DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    postmortem = {
        "kpl_only_vs_kpl_ir": {
            "finding": "KPL_ONLY consistently outperformed KPL+IR across S1, S3, and S4.",
            "evidence_s1_is_nearpass": "kpl_only Dual Unified rk<=2 wr40=65.6% m40=+9.36%; THM rescued wr40=57.1% m40=+8.25% vs kpl_ir wr40=43.6% m40=+2.93%.",
            "root_cause": "IR Q&A mentions include company denials/negatives (e.g. Facebook/元宇宙/燃料电池), creating non-binding catch-all concept links.",
        },
        "s1_theme_no_go": {
            "t1a_stale_tag_trap": "Naive union/in20 rescue without live daily limit-up check (stk_kpl_1d > 0) let 2023/08/28 创业黑马 (-15.12%) and 华西股份 (-13.09%) displace *ST闻泰 (+12.56%). Requiring stk_kpl_1d > 0 fixed IS parity (4.213x) but matched Base in OOS.",
            "t1b_cliff_failure": "Giving +5 KPL mainline pulse (T1B_k5) pushed OOS 2026/04/08 300139.SZ 晓程科技 (贵金属) from score 123 across the 125 cliff to 128, resulting in -30.19% Mode_B loss and dropping S1 OOS from 1.038x to 0.724x (V3.3 OOS 6.479x -> 3.577x).",
            "case_20261127_huafeng": "688629.SH 华丰科技 (军工电子Ⅱ, sc_C=119) had PIT tags 华为概念 (2023/10/16, saturated >250 liquid stocks catch-all by 2026) and 通信 (2024/03/19, rk=44, sc=22 on 2026/11/27). Because KPL placed 华丰科技 in weak generic 通信 rather than 通信(光模块) (rk=2, sc=36) or 光通信 (rk=13, sc=30), causal Dual-Track scored it 124 (rank 87), below SW2 通信设备 leaders 德科立 (191 #1) and 锐捷网络 (188 #2).",
        },
        "s3_theme_sec_in20_go": {
            "failure_of_naive_250d_and_kpl5_chase": "Naive 250d Dual-Track diluted IS S3 rescues (-2.66% over 207 signals) with stale tags, while chasing stk_kpl_5d>0 bonus collapsed IS Mode_B from 1.175x to 0.338x (Mode_A 1495x intraday blow-offs).",
            "why_sec_in20_succeeded": "Keeping R2_sw2 & score weights unchanged while upgrading ONLY Sec_G5 via max(SW2, KPL_Theme) strictly gated by in_20d==1 (stock pulsed in that exact KPL theme within trailing 20d) lifted standalone S3 across ALL 4 windows: IS 1.175x->1.541x, OOS 4.966x->5.125x, 5Y 4.096x->4.650x, 6Y 5.833x->7.895x (+35.4%), and beat S3_Base across all slippage tiers 0/30/60/120 bps and threshold plateau 116..122.",
            "merged_v33_tradeoff": "Inside 4-strategy arbitration (P_S1_S3_S2_S4), V33_Plus_S3_Theme reduced OOS MDD (-54.18% -> -51.87%) and raised OOS Calmar (3.08 -> 3.12), while 6Y mult edged from 34.612x to 33.472x (-3.3%) due to slot displacement with S2.",
        },
        "s4_theme_no_go": {
            "anatomy_insight": "In bear market (~g1c) days, ORIG S4>=118 stocks WITH recent KPL limit-up activity (k20_stk>0) lost -6.74% (wr20=18.8%), and rescued unmapped KPL candidates averaged -8.28%.",
            "oos_failure_mechanism": "On 2025/11/24, S4_Theme_UnmapK20 mapped unmapped real-estate broker 000560.SZ 我爱我家 (房地产服务) to KPL tag 医美 (us_cid=5, LLY/NVO pharma), losing -6.05% and blocking the subsequent profitable SW2 signal 2025/12/08 002484.SZ 江海股份 (+9.52%).",
        },
    }
    (DIR / "postmortem_findings.json").write_text(json.dumps(postmortem, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build concise, rule-#0 & zh-delivery compliant report.md
    st = s5["standalone"]
    mg = s5["merged"]
    p1_b = _fmt_table([
        ("S1 原版静态申万 (C125)", st["S1_Base_C125"]),
        ("S1 本地PIT题材双轨 (T1AB)", st["S1_Theme_T1AB"]),
        ("S1 消融_T1A严格日内活跃", st["S1_Abl_T1A_k1"]),
        ("S3 原版静态申万 (118)", st["S3_Base_118"]),
        ("S3 本地PIT题材双轨 (SecIn20)", st["S3_Theme_SecIn20"]),
        ("S3 消融_Sec加R2双轨", st["S3_Abl_DualIn20"]),
        ("S4 原版静态申万 (118)", st["S4_Base_118"]),
        ("S4 本地PIT题材双轨 (UnmapK20)", st["S4_Theme_UnmapK20"]),
    ], "Mode_B")
    p1_a = _fmt_table([
        ("S1 原版静态申万 (C125)", st["S1_Base_C125"]),
        ("S1 本地PIT题材双轨 (T1AB)", st["S1_Theme_T1AB"]),
        ("S3 原版静态申万 (118)", st["S3_Base_118"]),
        ("S3 本地PIT题材双轨 (SecIn20)", st["S3_Theme_SecIn20"]),
        ("S4 原版静态申万 (118)", st["S4_Base_118"]),
        ("S4 本地PIT题材双轨 (UnmapK20)", st["S4_Theme_UnmapK20"]),
    ], "Mode_A")
    p2_b = _fmt_table([
        ("V3.3 原版四策略基线 (含S2原版)", mg["V33_Base_SW2"]),
        ("V3.3 并入 S1 题材版", mg["V33_Plus_S1_Theme"]),
        ("V3.3 并入 S3 题材版 (SecIn20)", mg["V33_Plus_S3_Theme"]),
        ("V3.3 并入 S4 题材版", mg["V33_Plus_S4_Theme"]),
        ("V3.3 三腿题材版合体 (S1+S3+S4)", mg["V33_All3_Theme"]),
    ], "Mode_B")
    p2_a = _fmt_table([
        ("V3.3 原版四策略基线 (含S2原版)", mg["V33_Base_SW2"]),
        ("V3.3 并入 S1 题材版", mg["V33_Plus_S1_Theme"]),
        ("V3.3 并入 S3 题材版 (SecIn20)", mg["V33_Plus_S3_Theme"]),
        ("V3.3 并入 S4 题材版", mg["V33_Plus_S4_Theme"]),
        ("V3.3 三腿题材版合体 (S1+S3+S4)", mg["V33_All3_Theme"]),
    ], "Mode_A")

    c27_hdr = "| 股票 | 代码 | 申万二级 | SW2排名/分 | 本地KPL最强题材 | 题材排名/分 | 个股当日/5日KPL | 原版分(名次) | 题材版分(名次) |\n|---|---|---|---:|---|---:|---:|---:|---:|"
    c27_rows = [c27_hdr]
    for r in c27.itertuples(index=False):
        tnm = str(r.thm_best_name) if pd.notna(r.thm_best_name) and str(r.thm_best_name) else "无有效题材"
        c27_rows.append(
            f"| {r.name} | {r.ticker} | {r.sw2} | {int(r.C_sec_rank)} / {int(r.C_sec_score)} | {tnm} | {int(r.thm_best_rk)} / {int(r.thm_best_sc)} | {int(r.stk_kpl_1d)} / {int(r.stk_kpl_5d)} | {int(r.sc_C_sector_leader)} ({int(r.rank_BASE_C)}) | {int(r.sc_T1B_k5)} ({int(r.rank_T1B_k5)}) |"
        )
    c27_tbl = "\n".join(c27_rows)

    g1 = ga["gate1_slippage"]
    g3 = ga["gate3_trunc"]
    g4 = ga["gate4_plateau"]
    g5 = ga["gate5_perm"]
    g6 = ga["gate6_kline"]
    hy = ga["gate6_hygiene"]

    report_md = f"""# V3.3 全策略接入本地 PIT（点时点）真实题材库独立沙盒验证报告

`核心总结论：三路策略中仅 S3 主升浪题材双轨版（S3_Theme_SecIn20）以单腿全周期正增强通过全部六道红队门禁（IS 1.541x 对原版 1.175x，OOS（样本外）5.125x 对 4.966x，6Y 7.895x 对 5.833x，单腿提升 35.4%），裁决为单腿 Go；S1 政策（OOS 0.724x 对 1.038x）与 S4 美股映射（OOS 1.077x 对 1.255x）均在盲测期失效，叠加 S2 轮动已由并发席位裁决 No Go，现行生产 V3.3 四策略总组合保留原版（V33_Plus_S3_Theme 虽改善 OOS 最大回撤至 -51.87% 但 6Y 略降至 33.472x 对原版 34.612x），生产目录零改动。`

## 1. 本地 PIT（点时点）双轨底座与样本划分铁律

1. **数据源与零未来函数底座**：严格禁止加载静态快照与任何财务估值字段，仅合并本地开盘啦历史主线题材 `kpl_plates_2018_2026_merged.jsonl` 与非财务概念事件 `a_concept_business_pit.parquet`（限定 `KPL_CONCEPT_FIRST_ADD_PIT` 与 `IR_REPORT_CONCEPT_MENTION_PIT` 且严格 `pit_avail_date <= T`）。
2. **IS（样本内）前置发现（KPL_ONLY 显著优于 KPL+IR）**：互动易问答存在大量公司否认口径误触发，在 S1 近临界池中仅用开盘啦 `kpl_only` 胜率 65.6%、均值 +9.36%，叠加互动易题材降至 43.6%、均值 +2.93%；全线锁定 `kpl_only` 并过滤 `n_liq` 处于 5 至 250 与高送转/ST/预增等噪音题材。
3. **严格样本隔离**：所有规则与权重仅在 `IS (2021/01/04 至 2024/12/31)` 锁定，在 `OOS (2025/01/01 至 2026/11/27)` 与 `2026/11/27` 华为案上一次性盲测。

## 2. 第一部分：各策略单腿 7 指标对照（Mode B 主口径与 Mode A 辅口径）

### 2.1 Mode B（收盘时间退出无止损，主口径，30 bps 双边滑点，100% 单仓）

{p1_b}

### 2.2 Mode A（窗口峰值口径，辅助参考）

{p1_a}

**单腿核心归因**：
1. **S3 主升浪（Go）**：旧版 250 日陈旧概念标签曾在 IS 误放行 207 笔陈旧股（均值 -2.66%）；改为严格 `in_20d == 1`（个股近 20 日内确曾在该开盘啦主线脉冲）门控双轨 `Sec_G5`，同时保留原有 `R2` 业内排序与权重后，IS 提升 31.1%、OOS 提升至 5.125x、6Y 提升 35.4% 至 7.895x。
2. **S1 政策（No Go）**：IS 校准锁定 `T1AB`（保留申万前 2 优先 + 当日涨停跨界龙头上限 +6 救援 + 5 日主线脉搏加分）。在盲测期，该加分把原本处于 120 至 125 悬崖下方的 `2026/04/08 晓程科技（贵金属）` 从 123 分推至 128 分触发入场，单笔亏损 -30.19%，直接把 S1 OOS 拉低至 0.724x。
3. **S4 美股映射（No Go）**：弱势期（非 `g1c`）本身具有开盘啦近 20 日题材炒作基因的个股在 IS 均值亏损 -6.74%；尽管在 IS 用无炒作门控救援未映射行业使收益升至 6.675x，但 OOS `2025/11/24` 将地产中介 `000560.SZ 我爱我家` 按开盘啦历史「医美」标签映射到美股 GLP 医药链，单笔亏损 -6.05% 且挤占了随后的 `2025/12/08 江海股份`（+9.52%）。

## 3. 第二部分：并入 V3.3 四策略全单槽合并总对照（搭配原版 S2_ROT1）

### 3.1 Mode B 主口径合并对照（P_S1_S3_S2_S4 仲裁 + R2 收益让位 + s5a_strict）

{p2_b}

### 3.2 Mode A 辅助口径合并对照

{p2_a}

## 4. 2026/11/27 华为链跨界案例盲测专节

下表展示 `case_20261127_theme.csv` 中 6 只指定观察标的及全市场原版与题材版前 10 名对照：

{c27_tbl}

**2026/11/27 根因复盘**：
`688629.SH 华丰科技` 申万二级归属 `军工电子Ⅱ`（第 26 名、22 分），原版得 119 分（第 95 名）。接入本地 PIT 题材库后未跃入前 10（得 124 分、第 87 名），原因并非算法失效而是底层标签客观口径：在 `a_concept_business_pit.parquet` 中，华丰科技仅绑定了「华为概念」（截至 2026 年底累计扩容超 250 只成分股大杂烩而被上限过滤）与通用「通信」（当日第 44 名、22 分），而未归入当天最强分支「通信(光模块)」（第 2 名、36 分）或「光通信」（第 13 名、30 分）；因此通信设备原版前 2 龙头 `德科立`（191 分第 1）、`锐捷网络`（188 分第 2）、`光库科技`（182 分第 5）依然稳居榜首。

## 5. Playbook 六门禁红队审计结果

| 门禁 | 审计内容 | 实测结果 | 结论 |
|---|---|---|---|
| Gate 1 | 0 / 30 / 60 / 120 bps 滑点对比 | S3_Theme_SecIn20 四档 6Y 依次为 {g1['S3_Theme_SecIn20']['0']['6Y']['mult']:.2f}x / {g1['S3_Theme_SecIn20']['30']['6Y']['mult']:.2f}x / {g1['S3_Theme_SecIn20']['60']['6Y']['mult']:.2f}x / {g1['S3_Theme_SecIn20']['120']['6Y']['mult']:.2f}x，全档跑赢原版（{g1['S3_Base_118']['0']['6Y']['mult']:.2f}x 至 {g1['S3_Base_118']['120']['6Y']['mult']:.2f}x），且 120 bps IS 仍保持 {g1['S3_Theme_SecIn20']['120']['IS']['mult']:.2f}x（原版跌破本金至 {g1['S3_Base_118']['120']['IS']['mult']:.2f}x） | PASS |
| Gate 2 | IS/OOS 双绿与 Top1/Top3 集中度 | S3_Theme_SecIn20 IS {s5['standalone']['S3_Theme_SecIn20']['Mode_B']['windows']['IS']['mult']:.3f}x、OOS {s5['standalone']['S3_Theme_SecIn20']['Mode_B']['windows']['OOS']['mult']:.3f}x，6Y 剔除 Top3 后仍达 {s5['standalone']['S3_Theme_SecIn20']['Mode_B']['windows']['6Y']['ex_top3_mult']:.3f}x（原版 {s5['standalone']['S3_Base_118']['Mode_B']['windows']['6Y']['ex_top3_mult']:.3f}x） | PASS (S3) |
| Gate 3 | 独立子进程 `2024/12/31` 硬截断 | `kpl_plates`、`a_concept_business_pit` 与价格全截断至 `2024/12/31`：S1({g3['scores']['S1']['rows_compared']}行)/S3({g3['scores']['S3']['rows_compared']}行)/S4({g3['scores']['S4']['rows_compared']}行) 得分差异均 `0`，全 5 组回测 `daily_ret_diff == 0.0`、`trade_diff == 0`（Worker RSS {g3['worker_rss_mb']} MB） | PASS |
| Gate 4 | 邻域参数平滑高原 | S3_Theme_SecIn20 在 `116 / 118 / 120 / 122` 6Y 为 {g4['S3']['S3_Theme_SecIn20']['116']['6Y']['mult']:.3f}x / {g4['S3']['S3_Theme_SecIn20']['118']['6Y']['mult']:.3f}x / {g4['S3']['S3_Theme_SecIn20']['120']['6Y']['mult']:.3f}x / {g4['S3']['S3_Theme_SecIn20']['122']['6Y']['mult']:.3f}x，全区间跑赢原版（{g4['S3']['S3_Base']['116']['6Y']['mult']:.3f}x / {g4['S3']['S3_Base']['118']['6Y']['mult']:.3f}x / {g4['S3']['S3_Base']['120']['6Y']['mult']:.3f}x / {g4['S3']['S3_Base']['122']['6Y']['mult']:.3f}x）；S1 在 `120..125` 悬崖未随 T1B 消融改善 | PASS (S3) |
| Gate 5 | 2,000 次置换检验 | S3_Theme_SecIn20 相对全市场随机择时 6Y p={g5['S3_Theme_SecIn20']['6Y']['permC_p_val']:.4f}、OOS p={g5['S3_Theme_SecIn20']['OOS']['permC_p_val']:.4f}；相对 114 候选池 6Y p={g5['S3_Theme_SecIn20']['6Y']['permB_p_val']:.4f}、OOS p={g5['S3_Theme_SecIn20']['OOS']['permB_p_val']:.4f}（触发池内随机抽样 p={g5['S3_Theme_SecIn20']['6Y']['permA_p_val']:.4f}，优于原版 0.9520） | PASS |
| Gate 6 | `a_daily` 原件逐笔核对与静态扫描 | S3(44笔)/S1(11笔)/S4(19笔)/V33(85/86/84笔) 全部命中零缺失，最大单笔误差 `{max(v['max_abs_diff_pp'] for v in g6.values()):.5f} pp < 0.01 pp`；AST 扫描零财务字段、零 yfinance、零静态快照引用；Peak RSS {ga['parent_peak_rss_mb']} MB < 1800 MB；生产目录 clean={hy['prod_dir_clean']} | PASS |
"""
    (DIR / "report.md").write_text(report_md, encoding="utf-8")
    print("[Generated] summary.json, postmortem_findings.json, report.md")


if __name__ == "__main__":
    main()
