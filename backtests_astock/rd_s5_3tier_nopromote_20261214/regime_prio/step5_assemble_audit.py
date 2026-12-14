#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_assemble_audit.py — Assemble verified regime_priority_audit.json & compliant regime_priority_report.md."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any
import pandas as pd

CUR = Path(__file__).resolve().parent
TIER3 = CUR.parent / "tier3"
HOOKS = Path("/Users/huaichuaibeimeng/.claude/hooks")
for p in (str(CUR), str(TIER3), str(HOOKS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _s5_report_fmt as fmt  # noqa: E402
import zh_ai_flavor_guard as zhg  # noqa: E402


def _load_inputs() -> dict[str, Any]:
    return {
        "atlas_sum": json.loads((CUR / "_atlas_daily_summary.json").read_text(encoding="utf-8")),
        "atlas_csv": pd.read_csv(CUR / "regime_collision_atlas.csv"),
        "step2_csv": pd.read_csv(CUR / "step2_dynamic_priority_results.csv"),
        "step2_json": json.loads((CUR / "step2_islock_and_diffs.json").read_text(encoding="utf-8")),
        "step2b_csv": pd.read_csv(CUR / "step2b_l4_yield_fixed.csv"),
        "step2b_json": json.loads((CUR / "step2b_l4_diffs.json").read_text(encoding="utf-8")),
        "step3_sa": pd.read_csv(CUR / "step3_tier0_standalone.csv"),
        "step3_jt": pd.read_csv(CUR / "step3_tier0_joint_results.csv"),
        "step3b_csv": pd.read_csv(CUR / "step3b_tier0_ablation.csv"),
        "step3b_json": json.loads((CUR / "step3b_extra_summary.json").read_text(encoding="utf-8")),
        "step4_csv": pd.read_csv(CUR / "step4_duli4b_audit.csv"),
    }


def _build_json(d: dict[str, Any]) -> dict[str, Any]:
    ac = d["atlas_csv"]
    main10 = {"s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2"}
    p_hi = ac[(ac["bundle"] == "BND2_TIERED_HYBRID") & (ac["scope"] == "POOL_TRIG") & (ac["period"] == "ALL_5Y") & (ac["bucket"] == "ALL_AMT")].sort_values("n", ascending=False)
    p_10 = ac[(ac["bundle"] == "BND2_TIERED_HYBRID") & (ac["scope"] == "POOL_TRIG") & (ac["period"].isin(["ALL_5Y", "M3", "26OOS"])) & (ac["sid_a"].isin(main10) & ac["sid_b"].isin(main10))]
    p_bkt = ac[(ac["bundle"] == "BND2_TIERED_HYBRID") & (ac["scope"] == "POOL_TRIG") & (ac["period"] == "ALL_5Y") & (ac["pair"].isin(set(p_hi[p_hi["n"] >= 5]["pair"]))) & (ac["bucket"].isin(["ALL_AMT", "B1_lt1.3T", "B2_1.3_1.7T", "B3_1.7_2.0T", "B4_ge2.0T"]))]

    s2 = d["step2_csv"]
    s2_b2 = s2[s2["bundle"] == "BND2_TIERED_HYBRID"].to_dict(orient="records")
    s2_base = s2[s2["bundle"] == "00_BASE"].to_dict(orient="records")

    return {
        "meta": {
            "active_s45_priority": "s_5ban(0.1) > s_duli_20cm(0.2) > s_3to4(1.0) > s_high(2.0) > s_2to3(4.0) > s_4to5(4.5) > s_1to2(5.0) > s_fangong(12.0) > s_20cm_l4_v11(13.1) > s_20cm_l2_inst(13.2) > s_20cm_l1_lowopen(13.3)",
            "bundles_audited": ["00_BASE", "BND4_Lean3_Ortho", "BND1_TIERED_HYBRID", "BND2_TIERED_HYBRID"],
            "pit_rules": ["no_financial_or_valuation", "strict_t1_mkt_amt", "zero_lookahead", "sqlite_ro", "fee_80bps_and_120bps", "is_lock_2021_2025_to_2026_oos"],
        },
        "test1_collision_atlas": {
            "daily_summary": d["atlas_sum"],
            "bnd2_pool_all5y_top_pairs": p_hi.head(22).to_dict(orient="records"),
            "bnd2_pool_10cm_pairs": p_10.to_dict(orient="records"),
            "bnd2_pool_ge5_by_bucket": p_bkt.to_dict(orient="records"),
            "atlas_deep": d["step3b_json"]["atlas_deep"],
            "verdict": "Among the 5 main 10cm strategies, collisions never reach n>=5 in any single volume bucket (max 5Y total n=5 for 3to4 vs high; all 1to2 vs 2to3 total n<=3). Frequent collisions (n>=5) concentrate in L4 vs L2 (n=27-28), L4 vs L1 (n=21-22, of which ~85% are identical-stock ties), 1to2 vs L2 (n=14), 2to3 vs L4 (n=9-13), 3to4 vs L4 (n=10), 1to2 vs L4 (n=8-9).",
        },
        "test2_main9_dynamic_priority": {
            "bnd2_candidates": s2_b2,
            "base_candidates": s2_base,
            "bnd4_candidates": s2[s2["bundle"] == "BND4_Lean3_Ortho"].to_dict(orient="records"),
            "is_lock_winners": {k: {bk: bv["winner"] for bk, bv in v.items()} for k, v in d["step2_json"]["is_lock"].items()},
            "step2b_l4_yield_fixed": d["step2b_csv"].to_dict(orient="records"),
            "step2b_l4_diffs": d["step2b_json"],
            "verdict": "Keep fixed S4.5 main-9 priority unchanged. All 10cm swaps and intra-20cm reorderings fail 2026 OOS or rely on 1 trade / cascade mirage. Clean L4>1to2 (keeping KeepZT yield and NoPhase) improves <1.3T IS (15.17M->20.99M) and M3 (243.7Kx->276.7Kx, stC=276.7Kx) via 3 swaps in 5Y (only 1 swap in M3, 0 in 2026 OOS because <1.3T vanished), while >=1.3T hurts 2026 OOS (789.2x->732.8x). Sample (n=3 idle swaps) is too thin for a dynamic rule.",
        },
        "test3_tier0_dual_core": {
            "standalone_periods": d["step3_sa"].to_dict(orient="records"),
            "standalone_5buckets": d["step3b_json"]["t0_meta"]["bucket_stats"],
            "t0_h2h_5ban_vs_duli20cm": d["step3b_json"]["t0_meta"]["t0_h2h"],
            "full_m3_joint_initial": d["step3_jt"].to_dict(orient="records"),
            "full_m3_and_s5_26h2_ablation": d["step3b_csv"].to_dict(orient="records"),
            "verdict": "s_5ban MUST enforce [1.3T, 2.2T) floor+cap (eliminates <1.3T 7.7% WR and >=2.2T 30.0% WR; M3 standalone 3.11x/75.9% WR, full M3 BND2 118,607x at p=0.1 or 132,948x at p=12.5 after fangong vs 111,545x T0_OFF). Conversely, s_duli_20cm >=1.7T still fails 2025 (0.715x, 26.7% WR) and 2026H1 exTop1 (0.710x, 18.8% s1_WR), collapsing full M3 from 111,545x to 5,782x (p=0.2) or 7,946x (dual). Its 243,664x boost in S5 came only from 26H2-only backfill plus 1.415T L6b=False Fantuo (+25.47%). Isolate s_duli_20cm to independent 26H2 regime sub-account; do NOT put in main Tier-0 slot. Between 5ban and duli20cm in [1.7T,2.2T), only n=3 clean collisions exist; keep 5ban ahead.",
        },
        "test4_duli4b_audit": {
            "gate_period_matrix": d["step4_csv"].to_dict(orient="records"),
            "four_bucket_matrix": d["step3b_json"]["duli4b_extra"]["b4_matrix"],
            "bnd2_joint_injection": d["step3b_json"]["duli4b_extra"]["joint_bnd2"],
            "verdict": "s_duli_4b <2.0T / [1.3T, 1.7T) outperformance is a thin 2026H2 regime artifact (26H2 [1.3,1.7) 6/6 +13.12% vs >=2.0T 2/6 -3.64%). In IS 21-25, [1.3T, 2.0T) lost badly (n=26, 42.3% WR, 0.516x; ALL 21-26 n=34 0.895x) while >=2.0T actually earned 1.115x (n=9). Even BND2 idle injection in [1.3T, 2.0T) hurts M3 (243.7Kx->177.2Kx). Keep strict isolation as transient 26H2 small sub-account only, never main slot.",
        },
        "final_architecture_recommendation": {
            "main9_priority": "KEEP FIXED S4.5 (s_3to4 > s_high > s_2to3 > s_4to5 > s_1to2 > s_fangong > s_20cm_l4_v11 > s_20cm_l2_inst > s_20cm_l1_lowopen)",
            "tier0_s5ban": "ENABLE with strict [1.3T, 2.2T) gate; recommend testing p=12.5 (after s_fangong, ahead of 20cm_l4) or p=0.1 (within [1.3T, 2.2T)) rather than raw <2.2T",
            "tier0_s_duli_20cm": "REMOVE from main single-slot Tier-0 (never run at p=0.2 in all-weather main pool); keep >=1.7T + L6b ON inside isolated transient 26H2 sub-account",
            "s_duli_4b": "DO NOT enter main slot; keep isolated as transient 26H2 small sub-account with temporary <2.0T overheat pause",
        },
    }


def _build_report_md(d: dict[str, Any]) -> str:
    asum = d["atlas_sum"]
    ac = d["atlas_csv"]
    s2 = d["step2_csv"]
    s2b = d["step2b_csv"]
    s3sa = d["step3_sa"]
    s3jt = d["step3_jt"]
    s3b = d["step3b_csv"]
    e3 = d["step3b_json"]
    s4 = d["step4_csv"]

    def _r(df: pd.DataFrame, **kw: Any) -> pd.Series:
        m = pd.Series(True, index=df.index)
        for k, v in kw.items():
            m = m & (df[k] == v)
        return df[m].iloc[0]

    lines: list[str] = [
        "# S5 主仓分档动态抢槽顺位与零梯队量能门禁实证报告",
        "",
        "`总结论：第一，主仓 9 策略抢槽顺位必须维持 S4.5 固定排序，按成交额分档重排在严格 OOS（样本外）验证下全部失效或仅有 1 到 3 笔样本；第二，零梯队不能把两员放一起无条件抢占主槽，独立五板必须收紧到 1.3 至 2.2T 区间（建议降至反攻之后 p=12.5 或保持 p=0.1），独立 20cm 即使加 >=1.7T 门禁仍在 2025 与 2026H1 拖垮主仓，必须移出全天候主槽；第三，独立四板 <2.0T 优势仅是 2026H2 小样本脉冲，2021 至 2025 年样本内全亏，只可保留在独立 26H2 小副仓而严禁进主槽。`",
        "",
        "全项实证严守 `PIT（点时点）` 口径、零财务与估值参数、零未来函数、剔除一字板并将炸板计入分母，以 `2021/11/16 至 2025/12/31` 锁定排序参数并在 `2026 OOS（样本外）` 与 `26H2` 检验。",
        "",
        "## 一、全量撞单地图：10cm 主线撞单极稀，高频撞单只在 20cm 与跨腿之间",
        "",
        "在全市场 5 年（`1201` 个交易日）中，主仓 9 策略触发同日 2 策略以上撞单的真实频率显著低于直觉。",
        "",
    ]
    t1_rows = []
    for bnm, lbl in [("00_BASE", "00_BASE 基线"), ("BND4_Lean3_Ortho", "BND4 三因子"), ("BND1_TIERED_HYBRID", "BND1 五件套"), ("BND2_TIERED_HYBRID", "BND2 七件套")]:
        p5 = asum[bnm]["POOL_TRIG_9MAIN"]["ALL_5Y"]
        pm3 = asum[bnm]["POOL_TRIG_9MAIN"]["M3"]
        im3 = asum[bnm]["IDLE_TRIG_9MAIN"]["M3"]
        ioos = asum[bnm]["IDLE_TRIG_9MAIN"]["26OOS"]
        bk = p5["by_bkt"]
        t1_rows.append([
            lbl, f"{p5['sig_days']}天", f"{p5['col_ge2_days']}天 ({bk['B1_lt1.3T']}/{bk['B2_1.3_1.7T']}/{bk['B3_1.7_2.0T']}/{bk['B4_ge2.0T']})",
            f"{pm3['col_ge2_days']}天", f"{im3['col_ge2_days']}天 ({im3['by_bkt']['B1_lt1.3T']}/{im3['by_bkt']['B2_1.3_1.7T']}/{im3['by_bkt']['B3_1.7_2.0T']}/{im3['by_bkt']['B4_ge2.0T']})",
            f"{ioos['col_ge2_days']}天",
        ])
    lines.append(fmt.md_table(["组合", "5Y有信号日", "5Y池撞单(四档分布)", "M3池撞单", "M3实空槽撞单(四档)", "26OOS实空槽撞单"], t1_rows, {1, 2, 3, 4, 5}))
    lines += [
        "",
        "1. 10cm 主线 5 策略内部撞单全部属于极薄样本（单档成交额 `n < 5`，严禁拟合）：在 `BND2_TIERED_HYBRID` 的 5 年候选池中，`s_3to4 vs s_high` 共 5 天（`<1.3T` 2 天、`1.3 至 1.7T` 2 天、`>=2.0T` 1 天），`s_3to4 vs s_1to2` 共 4 天（全在 `<1.3T`，M3 为 0 天），`s_high vs s_2to3` 共 4 天（M3 仅 1 天），`s_high vs s_1to2` 共 3 天，`s_3to4 vs s_2to3` 共 3 天（实空槽 2 天），`s_2to3 vs s_1to2` 全期仅 2 天（`00_BASE` 为 3 天，`1.7 至 2.0T` 为 0 天，M3 仅 `2026/06/15` 1 天且 `2to3` 深桑达A `+27.67%` 完胜 `1to2` 招金黄金 `+5.52%`），`s_4to5 vs s_1to2` 共 2 天。",
        "2. 高频撞单（5 年池内 `n >= 5`）全部集中在 20cm 内部与 10cm 对 20cm 之间：",
        "",
    ]
    p_b2 = ac[(ac["bundle"] == "BND2_TIERED_HYBRID") & (ac["scope"] == "POOL_TRIG") & (ac["period"] == "ALL_5Y") & (ac["bucket"] == "ALL_AMT")].sort_values("n", ascending=False)
    hi_rows = []
    for r in p_b2[p_b2["n"] >= 5].to_dict(orient="records"):
        pr = r["pair"]
        note = "M2与M3内18/21为同股重票，异股仅3天" if pr == "s_20cm_l4_v11 vs s_20cm_l1_lowopen" else ("<1.3T L4占7天胜6天" if pr == "s_1to2 vs s_20cm_l4_v11" else "有效频次样本")
        hi_rows.append([pr, str(r["n"]), f"{r['a_h2h_wins']}/{r['n']} ({r['a_h2h_wr%']:.1f}%)", fmt.fp(r["diff_mean%"]), fmt.fp(r["diff_med%"]), f"{r['a_wr%']:.1f}%/{r['a_mean%']:.2f}%", f"{r['b_wr%']:.1f}%/{r['b_mean%']:.2f}%", note])
    lines.append(fmt.md_table(["高频撞单策略对 (BND2 5Y池)", "天数", "A对B胜率", "均收差(A减B)", "中位差", "A胜率/均收", "B胜率/均收", "结构备注"], hi_rows, {1, 2, 3, 4}))
    lines += [
        "",
        "• 四档成交额拆解显示：`L4 vs L2`（`n=27`）在全部 4 档量能都占优（`<1.3T` `9/12` 均收差 `+4.52%`、`1.7 至 2.0T` `3/4` 差 `+2.69%`、`>=2.0T` `6/10` 差 `+3.44%`）；`L4 vs L1`（`n=21`）实际约 `85.7%` 选出同一只股票，`M2+M3` 异股撞单仅 `3` 天（`2023/05/16` 万胜智能胜、`2026/01/23` 深信服胜、`2026/08/05` 光智科技胜）；`1to2 vs L2`（`n=14`）`1to2` 净胜 `11/14`（`+10.92%`）；`1to2 vs L4`（`n=8`）在 `<1.3T` 的 `7` 天里 `L4` 胜 `6` 天（`+13.23%`），而在 `>=2.0T` 仅 `1` 天（`2026/05/19` `1to2` 胜）。",
        "",
        "## 二、主战 9 策略动态顺位实测：固定顺位最优，改顺位无样本外增量",
        "",
        "将 `2021 至 2025` 设为样本内锁定顺位（`IS_Lock`），原封不动送到 `2026 OOS（样本外）` 检验，所有试图改动现役顺位的方案都未通过普遍性与去级联审查。",
        "",
    ]
    def _s2row(df_sub: pd.DataFrame, lbl: str, tg: str, note: str) -> list[str]:
        r = _r(df_sub, bundle="BND2_TIERED_HYBRID", tag=tg)
        return [lbl, f"{r['IS_wr']:.1f}% / {fmt.fm(r['IS_80x'],2,'x')}", f"{r['P3_wr']:.1f}% / {fmt.fm(r['P3_80x'],2,'x')} (stC {fmt.fm(r['P3_stC80x'],2,'x')})", f"{r['M3_wr']:.1f}% / {fmt.fp(r['M3_ex1dew'],3)} / {fmt.fp(r['M3_med'],2)}", f"{fmt.fm(r['M3_80x'],1,'x')} ({fmt.fm(r['M3_120x'],1,'x')})", f"{fmt.fm(r['M3_stC80x'],1,'x')} / {fmt.fm(r['M3_st1marg'],1,'x')}", note]
    def _s2brow(lbl: str, tg: str, note: str) -> list[str]:
        r = _r(s2b, bundle="BND2_TIERED_HYBRID", tag=tg)
        return [lbl, f"{r['IS_wr']:.1f}% / {fmt.fm(r['IS_80x'],2,'x')}", f"{r['P3_wr']:.1f}% / {fmt.fm(r['P3_80x'],2,'x')} (stC {fmt.fm(r['P3_stC'],2,'x')})", f"{r['M3_wr']:.1f}% / {fmt.fp(r['M3_ex1'],3)} / {fmt.fp(r['M3_med'],2)}", f"{fmt.fm(r['M3_80x'],1,'x')} ({fmt.fm(r['M3_120x'],1,'x')})", f"{fmt.fm(r['M3_stC'],1,'x')} / {fmt.fm(r['M3_st1m'],1,'x')}", note]
    s2_rows = [
        _s2row(s2, "基线 P0_S45_Default", "P0_S45_Default", "固定基准，各阶段均衡最优"),
        _s2row(s2, "L4>L1>L2 全天候", "P20_L4_L1_L2_All", "全靠 2025/08/05 北方长龙 1 笔，st1m 不变"),
        _s2row(s2, "L1>L4>L2 全天候", "P20_L1_L4_L2_All", "样本内虚高，26OOS 由 789x 跌至 708x"),
        _s2row(s2, "L2>L4>L1 全天候", "P20_L2_L4_L1_All", "全窗口大跌，26OOS 跌至 548x"),
        _s2row(s2, "高位>3to4 全天候", "SW_SH_gt_S34_All", "IS略增但 26OOS 跌至 618x (stC 599x)"),
        _s2row(s2, "2to3>高位 (>=2.0T)", "SW_S23_gt_SH_ge20T", "H2H 原型单反输 0.97%，纯靠 1 笔级联"),
        _s2row(s2, "1to2>2to3 (平坦)", "SW_S12_gt_S23_Flat_All", "26OOS 跌至 576x，M3 跌至 178Kx"),
        _s2row(s2, "IS锁定合成动态顺位", "IS_LOCK_COMPOSITE", "含未保让路Bug，26OOS 为 0 改动"),
        _s2brow("L4>1to2 全天候(保让路无Phase)", "L4gtS12_All_StrictNoPh", "26OOS 跌至 732.8x (stC 785.8x < 789.2x)"),
        _s2brow("L4>1to2 <1.3T(保让路无Phase)", "L4gtS12_lt13T_StrictNoPh", "IS 20.99M / M3 276.7Kx，但 5年仅3换手、26OOS 0天"),
        _s2brow("L4>1to2 >=1.3T(保让路无Phase)", "L4gtS12_ge13T_StrictNoPh", "26OOS 跌至 732.8x，放量市倒亏"),
    ]
    lines.append(fmt.md_table(["主仓9策略顺位测试(BND2)", "IS(21至25) WR/80x", "2026 OOS WR/80x", "M3 WR/ex1/med", "M3 80x(120x)", "M3 stC/st1m", "验证结论"], s2_rows, {1, 2, 3, 4, 5}))
    lines += [
        "",
        "1. 10cm 内部调序与 20cm 内部调序全数淘汰：`s_1to2 > s_2to3`（含 `1.7 至 2.0T` 与 `>=2.0T`）在 `2026/06/15` 用招金黄金 `+5.52%` 挤掉深桑达A `+27.67%` 导致 M3 跌破 `177.7Kx`；`s_2to3 > s_high (>=2.0T)` 在 H2H 实亏且去级联 `756.7x < 789.2x`；`L4 > L1 > L2` 在 5 年内只改动 `2025/08/05` 1 笔（北方长龙 `+37.76%` 替代海辰药业 `+4.31%`），`M3 st1m = 243,663.9x` 与基线零差异，且 `L1 > L4` 在 `2026 OOS` 反亏 `81x`。",
        "2. 保让路与去 Phase 修正后的 `<1.3T L4 > 1to2` 也不值得写入动态规则：初测把 `L4` 放到 `4.8` 时意外锁死了过夜 `L4` 次日让路给 `s_high` / `s_2to3` 的机制；修复后严格检验 `L4 > 1to2` 在 `<1.3T` 虽把 M3 去级联推高到 `276,735.0x`（`1.2T` / `1.3T` / `1.4T` 门槛完全一致），但 **5 年实空槽只发生 `3` 次换手**（`2022/06/02` 卓易信息 `+29.18%` 换西仪股份 `+6.37%`、`2024/06/13` 英力股份 `+7.53%` 换得润电子 `-3.02%`、`2025/03/27` 奇德新材 `+4.68%` 换微光股份 `-7.83%`），且 2026 年 `<1.3T` 为 `0` 天，无法构成独立样本外证据，而在 `>=1.3T` 强行开启则把 `26OOS` 打低至 `732.8x`。",
        "",
        "## 三、零梯队双核（独立五板与独立 20cm）量能门禁与顺位实测",
        "",
        "独立五板与独立 20cm 的联合评估区分了 **全期 2025 至 2026 真实回测**（消除仅在 26H2 回填的历史盲区）与 **S5 既有 26H2 窗口对照**。",
        "",
    ]
    sa_rows = []
    for r in e3["t0_meta"]["bucket_stats"]:
        if r["period"] in ("2025", "2026H1", "2026H2", "ALL_25_26"):
            sa_rows.append([r["sid"], r["period"], r["bkt"], str(r["n"]), f"{r['wr%']:.1f}%", fmt.fp(r["avg%"]), fmt.fp(r["med%"])])
    lines.append(fmt.md_table(["零梯队策略(独立单跑)", "时段", "前一日成交额档位", "笔数", "WR", "均收(80bps)", "中位数"], sa_rows, {3, 4, 5, 6}))
    lines += [
        "",
        "1. 独立五板必须执行 `[1.3T, 2.2T)` 区间门禁，且推荐放于反攻之后或保持 `0.1` 仅限该区间：`s_5ban` 在 `<1.3T`（`13` 笔 WR `7.7%`，均收 `-13.42%`）与 `>=2.2T`（`2026H1` `10` 笔 WR `30.0%`，均收 `-8.55%`）均剧烈亏损，锁定 `[1.3T, 2.2T)` 后全期 M3 单腿达 `3.11x`（`29` 笔 WR `75.9%`，均收 `+5.55%`，去 Top1 仍有 `2.58x`）。",
        "2. 独立 20cm 在全周期验证下不能进入主槽零梯队：即使同时开启 `L6b` 开关与 `>=1.7T` 门禁，独立 20cm 在 `2025`（`45` 笔 WR `26.7%`，单槽 `0.715x`）仍大亏，在 `2026H1`（`57` 笔，单槽 `1.018x` 但 `s1_WR` 仅 `18.8%`，去 Top1 后 `0.710x`）靠单一极大值撑起；在全期 2025 至 2026 注入 `BND2` 主槽时，`p=0.2` 会直接把 M3 净值由 `111,545.4x` 砸穿至 `5,781.7x`（即使压到 `p=14.0` 仅补绝对空仓日也把 M3 拉低至 `64,260.6x`）。既往 S5 测出的 `243,663.9x` 来自两项特定口径：其一 `pack_other_m3` 只从 `2026/07/01` 起启用零梯队（避开了 2025 与 2026H1 亏损），其二其中包含 1 笔 `1.415T` 且 `L6b=False` 的 `301313 凡拓数创 (+25.47%)`。",
        "",
    ]
    t0_rows = []
    for su, tg, lbl in [
        ("FULL_M3", "T0_OFF", "全期M3 关闭零梯队 (基线)"),
        ("FULL_M3", "T0_5BAN_P01", "全期M3 只留5ban[1.3,2.2) @0.1"),
        ("FULL_M3", "T0_5BAN_P125_aftFG", "全期M3 只留5ban[1.3,2.2) @12.5(反攻后)"),
        ("FULL_M3", "T0_D20_ONLY_GE17", "全期M3 只留d20>=1.7T @0.2"),
        ("FULL_M3", "T0_DUAL_5BAN_FIRST", "全期M3 双核(5ban>d20) @0.1/0.2"),
        ("FULL_M3", "T0_DUAL_D20_FIRST", "全期M3 双核(d20>5ban) @0.1/0.2"),
        ("FULL_M3", "T0_DUAL_P140", "全期M3 双核纯补空槽 @14.0/14.1"),
        ("S5_26H2", "S5_RAW_DEF", "S5既有26H2口径(含1.41T凡拓)"),
        ("S5_26H2", "S5_5BAN_13_22_ONLY", "S5既有26H2 只留5ban[1.3,2.2)"),
        ("S5_26H2", "S5_DUAL_5BAN_FIRST", "S5既有26H2 双核(5ban>d20)"),
        ("S5_26H2", "S5_DUAL_D20_FIRST", "S5既有26H2 双核(d20>5ban)"),
    ]:
        src = s3jt if tg in ("T0_D20_ONLY_GE17", "T0_DUAL_5BAN_FIRST", "T0_DUAL_D20_FIRST") else s3b
        r = _r(src, bundle="BND2_TIERED_HYBRID", tag=tg) if src is s3jt else _r(src, suite=su, bundle="BND2_TIERED_HYBRID", tag=tg)
        n5 = r.get("n5", r.get("n_5ban"))
        n20 = r.get("n20", r.get("n_d20"))
        p3 = r.get("P3_26_80x")
        t0_rows.append([lbl, f"{int(n5)}/{int(n20)}", fmt.fm(r["P2_25_80x"], 2, "x"), fmt.fm(r["H1_26_80x"], 2, "x"), fmt.fm(r["P4_H2_80x"], 2, "x"), fmt.fm(r["O1015_80x"], 2, "x"), f"{r['M3_wr']:.1f}% / {fmt.fp(r['M3_ex1'],3)}", f"{fmt.fm(r['M3_80x'],1,'x')} (stC {fmt.fm(r['M3_stC'],1,'x')})"])
    lines.append(fmt.md_table(["零梯队联合注入测试(BND2)", "5b/d20笔", "2025", "2026H1", "2026H2", "10.15+", "M3 WR/ex1", "M3 80x(stC)"], t0_rows, {1, 2, 3, 4, 5, 6, 7}))
    lines += [
        "",
        "• `[1.7T, 2.2T)` 区间两者撞单统计：2025 至 2026 剔除 `A1..A4` 违规单后，有效同日撞单仅 **3 笔**（`2025/11/17` 三木集团 `-6.57%` 输康芝药业 `+12.01%`、`2025/11/24` 榕基软件 `-19.11%` 输易点天下 `+5.13%`、`2026/12/02` 证通电子 `+15.54%` 胜金沃股份 `-1.70%`），在 `S5_26H2` 中 `5ban>d20` 与 `d20>5ban` 净值完全一致（`215,700.5x`）。门槛高原测试显示：`s_5ban` 下限在 `1.2T` / `1.3T` / `1.4T` 呈现完全平滑高原，上限 `2.1T` / `2.2T` / `2.3T` 亦平滑，而 `s_duli_20cm` 下限若退到 `>=1.6T` 会在 `26H2` 由 `9.65x` 跌到 `7.44x`。结合全周期表现，建议主槽移除 `s_duli_20cm`（归入独立 26H2 暂态副仓），只留 `s_5ban [1.3T, 2.2T)`；且在 `BND2` 全期把 `s_5ban` 降至反攻之后（`p=12.5`，避免 `2025/07/01` 弘业期货 `-21.59%` 与 `2026/11/25` 阻挡中京电子 `+24.96%`），M3 升到 **`132,947.9x`**（`120bps 77,678.8x`，`stC 114,277.2x`，`st1m 127,553.8x`，`MDD -25.78%` 低于 `p=0.1` 的 `-32.39%`）。",
        "",
        "## 四、独立四板 >=2.0T 过热熔断复验：属于 2026H2 小样本脉冲，不可进主槽",
        "",
        "独立四板（`s_duli_4b`，14:55 尾盘）经 `A1..A4` 清洗后 5 年共 `119` 笔（单槽 `0.046x`，MDD `-97.80%`）。按 `IS(21至25)` 与 `2026` 切分，其 `[1.3T, 2.0T)` 优于 `>=2.0T` 的现象在样本内并不成立。",
        "",
    ]
    d4_rows = []
    for g, pdn, note in [
        ("A14_ALL", "IS_21_25", "5年IS基线大亏"),
        ("A14_ALL", "2026_OOS", "仅2026转正"),
        ("A14_1.3_2.0T", "IS_21_25", "核心证伪：IS仍腰斩(-48.4%)"),
        ("A14_1.3_2.0T", "2026H2", "仅靠26H2 7笔拉升"),
        ("A14_1.3_2.0T", "ALL_21_26", "全期仍亏(-10.5%)"),
        ("A14_1.3_1.7T", "IS_21_25", "1.3至1.7T IS同样亏损"),
        ("A14_1.3_1.7T", "2026H2", "26H2 6/6 全胜(+13.12%)"),
        ("A14_ge2.0T", "IS_21_25", "反常识：IS 2.0T+ 反而盈利"),
        ("A14_ge2.0T", "2026H1", "26H1单槽0.92x(7笔DEW+1.33%)"),
        ("A14_ge2.0T", "2026H2", "仅26H2 >=2.0T 跌至33.3%"),
        ("A14_BND2_NoBlkT1_1.3_2.0", "IS_21_25", "BND2真不挡次日早盘：IS仅25%胜率"),
        ("A14_BND2_NoBlkT1_1.3_2.0", "M3_25_26", "近2年仅1.169x，样本仅8笔"),
    ]:
        r = _r(s4, gate=g, period=pdn)
        d4_rows.append([f"{g} ({pdn})", str(int(r["n"])), f"{r['wr%']:.1f}%", fmt.fp(r["dew_avg80%"]), fmt.fp(r["med80%"]), fmt.fm(r["s1_nav80x"], 4, "x"), fmt.fm(r["s1_st1_nav80x"], 4, "x"), note])
    lines.append(fmt.md_table(["独立四板(A1..A4后)", "笔数", "WR", "DEW", "中位数", "单槽80x", "去Top1", "诊断"], d4_rows, {1, 2, 3, 4, 5, 6}))
    lines += [
        "",
        "• 强行将 `[1.3T, 2.0T)` 独立四板注入 `BND2_TIERED_HYBRID`（仅填尾盘空槽 `p=14.0`）：2025 年由 `308.74x` 跌至 `240.92x`，`2026 OOS` 由 `789.21x` 跌至 `735.58x`，M3 由 `243,663.9x` 跌至 `177,216.4x`（`stC 228,320.5x`）。邻域高原检验显示：`[1.3T, 1.9T)` / `[1.3T, 2.0T)` / `[1.3T, 2.1T)` 在 `IS_21_25` 全部亏损（`0.597x` / `0.516x` / `0.544x`）。结论明确：`<2.0T`（尤指 `[1.3T, 1.7T)`）停机门仅可作为 `26H2` 独立小副仓的临时保护开关，绝不具有跨周期普遍性，严禁进入主仓槽位。",
        "",
        "## 五、S5 终版抢槽顺位与量能门禁建议",
        "",
        "1. 主战 9 策略抢槽顺位保持 S4.5 固定版本不动：`s_3to4(1.0) > s_high(2.0) > s_2to3(4.0) > s_4to5(4.5) > s_1to2(5.0) > s_fangong(12.0) > s_20cm_l4_v11(13.1) > s_20cm_l2_inst(13.2) > s_20cm_l1_lowopen(13.3)`。",
        "2. 零梯队主槽纯化为独立五板专席，并强制双边成交额门禁 `[1.3T, 2.2T)`：建议在主仓中实测两档位置二选一（`p=12.5` 反攻之后仅填低风偏空槽时 M3 最稳达 `132,947.9x`，`p=0.1` 保留首顺位但严守 `[1.3T, 2.2T)` 达 `118,606.9x`），彻底删去 `<1.3T` 与 `>=2.2T`。",
        "3. `s_duli_20cm`（`L6b ON` 配 `>=1.7T`）与 `s_duli_4b`（带 `26H2 <2.0T` 临时熔断）全部归入独立 26H2 暂态小副仓轨道运行，不占用全天候主仓单槽顺位。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    d = _load_inputs()
    audit_obj = _build_json(d)
    (CUR / "regime_priority_audit.json").write_text(json.dumps(audit_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = _build_report_md(d)
    (CUR / "regime_priority_report.md").write_text(md_text, encoding="utf-8")

    c_issues = fmt.check_summary_compliance(md_text)
    ai_res = zhg.audit_zh_ai_flavor(md_text, strip_html=False)
    print(f"[STEP5 DONE] json_bytes={(CUR / 'regime_priority_audit.json').stat().st_size} md_bytes={(CUR / 'regime_priority_report.md').stat().st_size}")
    print(f"compliance_issues({len(c_issues)}):", c_issues)
    print("ai_flavor:", json.dumps(ai_res, ensure_ascii=False))


if __name__ == "__main__":
    main()
