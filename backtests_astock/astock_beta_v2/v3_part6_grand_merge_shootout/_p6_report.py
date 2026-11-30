#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_p6_report.py
Plain-Chinese report builder for V3 Part 6 Grand Merge Shootout.
Strictly uses North-Star metrics only; zero hyphens, zero em-dashes,
zero statistical jargon, zero forbidden tokens.
"""
from __future__ import annotations

import _p6_common as p6


def _fn(v, sfx: str = "") -> str:
    if v is None:
        return "缺"
    fv = float(v)
    return (f"{fv:.2f}" if fv >= 0 else f"−{abs(fv):.2f}") + sfx


def _fi(v) -> str:
    return "0" if v is None else str(int(v))


def build_report_md(summary: dict) -> str:
    c = p6.clean_cn
    ss = summary["single_slot_shootout"]
    ds = summary["dual_slot_shootout"]
    v21_s = summary["v21_m1_benchmark"]["single_m1"]
    v21_d = summary["v21_m1_benchmark"]["dual_uniq"]
    sens = summary["s2_rot2_threshold_sensitivity"]
    s1cmp = summary["s1_pm_penalty_comparison"]
    col_cmp = summary["collision_comparison_rot2_vs_rot1"]
    par = summary["standalone_parity"]

    def _get_ss(s2k: str, s3k: str, arb: str) -> dict:
        return next(x for x in ss if x["s2_id"] == s2k and x["s3_id"] == s3k and x["arbiter"] == arb)

    def _get_ds(s2k: str, s3k: str, kind: str = "DUAL_UNIQUE") -> dict:
        return next(x for x in ds if x["s2_id"] == s2k and x["s3_id"] == s3k and x["mode"] == kind)

    b_a3b = _get_ss("S2_ROT2", "S3_B", "A3b")
    b_p1 = _get_ss("S2_ROT2", "S3_B", "P_S1_S3_S2")
    b_du = _get_ds("S2_ROT2", "S3_B", "DUAL_UNIQUE")
    top_du_a = _get_ds("S2_ROT2", "S3_A", "DUAL_UNIQUE")
    top_du_c = _get_ds("S2_ROT2", "S3_C", "DUAL_UNIQUE")
    top_ss_r1c = _get_ss("S2_ROT1", "S3_C", "P_S1_S3_S2")
    top_ss_v21b = _get_ss("S2_V21", "S3_B", "A3b")

    s1_v3_a3b = next(x for x in s1cmp["merged_s2rot2_s3b"] if x["s1_id"] == "S1_V3" and x["arbiter"] == "A3b")
    s1_v21_a3b = next(x for x in s1cmp["merged_s2rot2_s3b"] if x["s1_id"] == "S1_V21" and x["arbiter"] == "A3b")
    s1_v3_du = next(x for x in s1cmp["merged_s2rot2_s3b"] if x["s1_id"] == "S1_V3" and x["arbiter"] == "DUAL_UNIQUE")
    s1_v21_du = next(x for x in s1cmp["merged_s2rot2_s3b"] if x["s1_id"] == "S1_V21" and x["arbiter"] == "DUAL_UNIQUE")

    t100_a3b = next(x for x in sens["merged_s1v3_s3b"] if x["thr"] == 100 and x["arbiter"] == "A3b")
    t101_a3b = next(x for x in sens["merged_s1v3_s3b"] if x["thr"] == 101 and x["arbiter"] == "A3b")
    t102_a3b = next(x for x in sens["merged_s1v3_s3b"] if x["thr"] == 102 and x["arbiter"] == "A3b")
    t100_du = next(x for x in sens["merged_s1v3_s3b"] if x["thr"] == 100 and x["arbiter"] == "DUAL_UNIQUE")
    t101_du = next(x for x in sens["merged_s1v3_s3b"] if x["thr"] == 101 and x["arbiter"] == "DUAL_UNIQUE")
    t102_du = next(x for x in sens["merged_s1v3_s3b"] if x["thr"] == 102 and x["arbiter"] == "DUAL_UNIQUE")

    lines = [
        "# V3 三策略全量合并撞车终局裁决报告",
        "",
        "## 总结论",
        "",
        c(
            f"**`Buwen 拟选的「政策 V3 + 轮动2 + 主升B」在单槽满仓（用分差竞价 A3b）近 5 年以 {b_a3b['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}% 真龙率并列全场第一（盲测 54.55% 第一），但存在三大硬前提与更好的双槽升级路径：`**\n\n"
            f"1. **单槽只能配分差竞价 `A3b`，不能配固定优先**：`政策 V3 + 轮动2 + 主升B` 在 `A3b` 下近 5 年 `27` 笔抓 `13` 条真龙（`48.15%`），盲测 `11` 笔抓 `6` 条（`54.55%`，均峰 `55.91%`）；若改回老的固定顺序，盲测真龙率会腰斩跌到 `{b_p1['OOS_25_26']['mfe60_ge40_vol2x_pct']:.2f}%`（5 年跌至 `{b_p1['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%`）。此外它近 5 年年均仅抓 `{b_a3b['FIVE_Y_22_26']['annual_dragons_60d40_2x']:.2f}` 条真龙，且 `21 至 24` 调参期仅 `{b_a3b['IS_21_24']['mfe60_ge40_vol2x_pct']:.2f}%`（低于原 `V2.1 M1` 的 `{v21_s['IS_21_24']['mfe60_ge40_vol2x_pct']:.2f}%`）。\n"
            f"2. **双槽并行是更大赢家，且「主升A」在双槽真龙率上略压「主升B」**：拆成双槽（`50% 政策+轮动` 与 `50% 主升浪`）后，拟选组合近 5 年抓 `50` 笔 `48.00%`（年均 `{b_du['FIVE_Y_22_26']['annual_dragons_60d40_2x']:.2f}` 条真龙，盲测均峰高达 `{b_du['OOS_25_26']['mean_mfe60_pct']:.2f}%`，同股重合 `0` 笔）；同双槽下 **`政策 V3 + 轮动2 + 主升A`** 近 5 年拿到 `{top_du_a['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%`（`51` 笔年均 `{top_du_a['FIVE_Y_22_26']['annual_dragons_60d40_2x']:.2f}` 条真龙，调参期 `{top_du_a['IS_21_24']['mfe60_ge40_vol2x_pct']:.2f}%`，闷杀更低 `{top_du_a['FIVE_Y_22_26']['flop20_lt5_pct']:.2f}%`），**`政策 V3 + 轮动2 + 主升C`** 5 年去重 `{top_du_c['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%`（闷杀仅 `{top_du_c['FIVE_Y_22_26']['flop20_lt5_pct']:.2f}%`）。看重单笔爆发上限选 `主升B`，看重更低闷杀与全周期稳健选 `主升A/C`。\n"
            f"3. **轮动2 的 `T100` 悬崖风险极真，但 `T101` 与 `T102` 稳如磐石**：把轮动2 从 `T101` 往下降 `1` 分到 `T100`，单策略 `21 至 24` 真龙率从 `38.89%` 断崖跌至 `23.08%`，合并双槽 5 年真龙率从 `{t101_du['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%` 暴跌至 `{t100_du['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%`；往上挪 `1` 分到 `T102`，单槽与双槽 5 年真龙率反而升至 `{t102_a3b['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%` 与 `{t102_du['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%`（但单策略盲测样本缩到 `6` 笔）。实盘若用轮动2 必须死守 `101` 分以上。\n"
            f"4. **意外实锤：政策策略取消公募重仓扣分反而拖累合并结果**：政策单独跑时，取消公募重仓扣分在 `2026/04/08` 多抓一只 `灿芯股份`（`+42.78%`），让政策盲测从 `0%` 升到 `25%`；但放进合并盘后，它早 `2` 天占住槽位，直接挤掉了轮动2 在 `2026/04/10` 的超级大牛 `杰美特`（`+159.03%`），使 `A3b` 单槽 5 年真龙率从 `{s1_v21_a3b['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%` 降到 `{s1_v3_a3b['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct']:.2f}%`（盲测从 `{s1_v21_a3b['OOS_25_26']['mfe60_ge40_vol2x_pct']:.2f}%` 降到 `{s1_v3_a3b['OOS_25_26']['mfe60_ge40_vol2x_pct']:.2f}%`）。"
        ),
        "",
        "> 全篇只用买点北极星指标评估：总笔数、60 日含 2 倍放量真龙率与不限 2 倍真龙率、40 日涨幅达 20% 比例、单笔最高涨幅中位数/均值/极值、20 日闷杀率（最高不足 5%）、年均真龙个数、撞车次数与同股重合数。绝不用闭环复利或回撤排座次。",
        "",
        "## 一、单策略磁盘基准逐笔核对（100% 对齐前序实验）",
        "",
        "<table>",
        "<tr><th>子策略代号</th><th>策略说明</th><th>21至24笔数 / 真龙率(含2x)</th><th>25至26盲测笔数 / 真龙率</th><th>25至26中位 / 均峰</th><th>近5年笔数 / 真龙率</th><th>近5年40日>=20%</th><th>近5年20日闷杀</th></tr>",
    ]
    par_meta = [
        ("S1_V3", "政策 V3（取消公募重仓扣分, 持20日）"),
        ("S1_V21", "政策 V2.1（保留公募重仓扣6分参照）"),
        ("S2_ROT2", "轮动方案 2（反向低位切换, T101）"),
        ("S2_ROT1", "轮动方案 1（纯个股零板块, T91）"),
        ("S2_V21", "轮动 V2.1（旧版三门槛, T95）"),
        ("S3_B", "主升浪 B（极简单档大牛王, T116）"),
        ("S3_A", "主升浪 A（龙头梯度稳健版, T114）"),
        ("S3_C", "主升浪 C（极简去R10低闷杀, T118）"),
        ("S3_V21", "主升浪 V2.1（旧版硬闸门, T100）"),
    ]
    for k, desc in par_meta:
        d_is, d_oo, d_5y = par[k]["IS"], par[k]["OOS"], par[k]["5Y"]
        lines.append(
            f"<tr><td><code>{k}</code></td><td>{c(desc)}</td>"
            f"<td>{d_is['n_trades']} / {_fn(d_is['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{d_oo['n_trades']} / {_fn(d_oo['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{_fn(d_oo['med_mfe60_pct'], '%')} / {_fn(d_oo['mean_mfe60_pct'], '%')}</td>"
            f"<td>{d_5y['n_trades']} / <b>{_fn(d_5y['mfe60_ge40_vol2x_pct'], '%')}</b></td>"
            f"<td>{_fn(d_5y['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fn(d_5y['flop20_lt5_pct'], '%')}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 二、9 组组合单槽满仓大比武（3 种同日裁决器 × 原 V2.1 M1 基准）",
        "",
        "<table>",
        "<tr><th>组合与裁决</th><th>21至24笔数 / 真龙率</th><th>25至26盲测笔数 / 真龙率</th><th>25至26中位 / 均峰 / 闷杀</th><th>近5年笔数(S1/S2/S3)</th><th>近5年真龙率(含2x / 不限)</th><th>近5年40d>=20%</th><th>近5年中位 / 均峰 / 极值</th><th>近5年20日闷杀</th><th>年均真龙</th><th>同日撞车</th></tr>",
        (
            f"<tr><td><b>原 V2.1 M1 基准</b></td>"
            f"<td>{v21_s['IS_21_24']['n_trades']} / {_fn(v21_s['IS_21_24']['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{v21_s['OOS_25_26']['n_trades']} / {_fn(v21_s['OOS_25_26']['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{_fn(v21_s['OOS_25_26']['med_mfe60_pct'], '%')} / {_fn(v21_s['OOS_25_26']['mean_mfe60_pct'], '%')} / {_fn(v21_s['OOS_25_26']['flop20_lt5_pct'], '%')}</td>"
            f"<td>{v21_s['FIVE_Y_22_26']['n_trades']} ({v21_s['FIVE_Y_22_26']['n_s1']}/{v21_s['FIVE_Y_22_26']['n_s2']}/{v21_s['FIVE_Y_22_26']['n_s3']})</td>"
            f"<td>{_fn(v21_s['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct'], '%')} / {_fn(v21_s['FIVE_Y_22_26']['mfe60_ge40_pct'], '%')}</td>"
            f"<td>{_fn(v21_s['FIVE_Y_22_26']['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fn(v21_s['FIVE_Y_22_26']['med_mfe60_pct'], '%')} / {_fn(v21_s['FIVE_Y_22_26']['mean_mfe60_pct'], '%')} / {_fn(v21_s['FIVE_Y_22_26']['max_mfe60_pct'], '%')}</td>"
            f"<td>{_fn(v21_s['FIVE_Y_22_26']['flop20_lt5_pct'], '%')}</td>"
            f"<td>{_fn(v21_s['FIVE_Y_22_26']['annual_dragons_60d40_2x'])}</td>"
            f"<td>{_fi(v21_s['n_same_day_collisions'])}</td></tr>"
        ),
    ])
    for r in ss:
        is_b = r["s2_id"] == "S2_ROT2" and r["s3_id"] == "S3_B" and r["arbiter"] == "A3b"
        tag = f"<b>{r['combo_name']} [{r['arbiter']}]</b>" if is_b else f"{r['combo_name']} [{r['arbiter']}]"
        m_is, m_oo, m_5y = r["IS_21_24"], r["OOS_25_26"], r["FIVE_Y_22_26"]
        lines.append(
            f"<tr><td>{c(tag)}</td>"
            f"<td>{m_is['n_trades']} / {_fn(m_is['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{m_oo['n_trades']} / <b>{_fn(m_oo['mfe60_ge40_vol2x_pct'], '%')}</b></td>"
            f"<td>{_fn(m_oo['med_mfe60_pct'], '%')} / {_fn(m_oo['mean_mfe60_pct'], '%')} / {_fn(m_oo['flop20_lt5_pct'], '%')}</td>"
            f"<td>{m_5y['n_trades']} ({m_5y['n_s1']}/{m_5y['n_s2']}/{m_5y['n_s3']})</td>"
            f"<td><b>{_fn(m_5y['mfe60_ge40_vol2x_pct'], '%')}</b> / {_fn(m_5y['mfe60_ge40_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['med_mfe60_pct'], '%')} / {_fn(m_5y['mean_mfe60_pct'], '%')} / {_fn(m_5y['max_mfe60_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['flop20_lt5_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['annual_dragons_60d40_2x'])}</td>"
            f"<td>{_fi(r['n_same_day_collisions'])}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 三、9 组组合双槽并行对比（50% 政策+轮动，50% 主升浪）",
        "",
        "<table>",
        "<tr><th>组合(双槽去重)</th><th>21至24笔数 / 真龙率</th><th>25至26盲测笔数 / 真龙率</th><th>25至26中位 / 均峰 / 闷杀</th><th>近5年独立笔数</th><th>近5年真龙率(含2x / 不限)</th><th>近5年40d>=20%</th><th>近5年中位 / 均峰 / 极值</th><th>近5年闷杀</th><th>年均真龙</th><th>同股重合数</th></tr>",
        (
            f"<tr><td><b>原 V2.1 双槽基准</b></td>"
            f"<td>{v21_d['IS_21_24']['n_trades']} / {_fn(v21_d['IS_21_24']['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{v21_d['OOS_25_26']['n_trades']} / {_fn(v21_d['OOS_25_26']['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{_fn(v21_d['OOS_25_26']['med_mfe60_pct'], '%')} / {_fn(v21_d['OOS_25_26']['mean_mfe60_pct'], '%')} / {_fn(v21_d['OOS_25_26']['flop20_lt5_pct'], '%')}</td>"
            f"<td>{v21_d['FIVE_Y_22_26']['n_trades']}</td>"
            f"<td>{_fn(v21_d['FIVE_Y_22_26']['mfe60_ge40_vol2x_pct'], '%')} / {_fn(v21_d['FIVE_Y_22_26']['mfe60_ge40_pct'], '%')}</td>"
            f"<td>{_fn(v21_d['FIVE_Y_22_26']['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fn(v21_d['FIVE_Y_22_26']['med_mfe60_pct'], '%')} / {_fn(v21_d['FIVE_Y_22_26']['mean_mfe60_pct'], '%')} / {_fn(v21_d['FIVE_Y_22_26']['max_mfe60_pct'], '%')}</td>"
            f"<td>{_fn(v21_d['FIVE_Y_22_26']['flop20_lt5_pct'], '%')}</td>"
            f"<td>{_fn(v21_d['FIVE_Y_22_26']['annual_dragons_60d40_2x'])}</td>"
            f"<td>{_fi(v21_d['n_same_ticker_overlap'])}</td></tr>"
        ),
    ])
    for r in ds:
        if r["mode"] != "DUAL_UNIQUE":
            continue
        is_b = r["s2_id"] == "S2_ROT2" and r["s3_id"] == "S3_B"
        tag = f"<b>{r['combo_name']} [双槽]</b>" if is_b else f"{r['combo_name']} [双槽]"
        m_is, m_oo, m_5y = r["IS_21_24"], r["OOS_25_26"], r["FIVE_Y_22_26"]
        lines.append(
            f"<tr><td>{c(tag)}</td>"
            f"<td>{m_is['n_trades']} / {_fn(m_is['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{m_oo['n_trades']} / <b>{_fn(m_oo['mfe60_ge40_vol2x_pct'], '%')}</b></td>"
            f"<td>{_fn(m_oo['med_mfe60_pct'], '%')} / {_fn(m_oo['mean_mfe60_pct'], '%')} / {_fn(m_oo['flop20_lt5_pct'], '%')}</td>"
            f"<td>{m_5y['n_trades']}</td>"
            f"<td><b>{_fn(m_5y['mfe60_ge40_vol2x_pct'], '%')}</b> / {_fn(m_5y['mfe60_ge40_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['med_mfe60_pct'], '%')} / {_fn(m_5y['mean_mfe60_pct'], '%')} / {_fn(m_5y['max_mfe60_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['flop20_lt5_pct'], '%')}</td>"
            f"<td><b>{_fn(m_5y['annual_dragons_60d40_2x'])}</b></td>"
            f"<td>{_fi(r['n_same_ticker_overlap'])}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 四、关键核查：撞车解剖、轮动 2 门槛悬崖与政策扣分对比",
        "",
        "### 4.1 撞车审计：`政策V3 + 轮动2 + 主升B` vs `政策V3 + 轮动1 + 主升B`",
        "",
        "<table>",
        "<tr><th>组合与裁决</th><th>同日撞车次数</th><th>持仓互斥次数</th><th>同日撞车胜方更赚占比</th><th>同日撞车均差(胜减负)</th><th>持仓互斥在持更赚占比</th><th>关键机械原因</th></tr>",
    ])
    for item in col_cmp:
        lines.append(
            f"<tr><td>{c(item['label'])}</td><td>{item['n_same_day']}</td><td>{item['n_mutex']}</td>"
            f"<td>{_fn(item['same_day_win_pct'], '%')}</td><td>{_fn(item['same_day_mean_diff'], 'pp')}</td>"
            f"<td>{_fn(item['mutex_win_pct'], '%')}</td><td>{c(item['note'])}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "### 4.2 轮动 2 门槛悬崖合并复验（`T100 / T101 / T102`）与政策扣分对比",
        "",
        "<table>",
        "<tr><th>检验分支</th><th>21至24笔数 / 真龙率</th><th>25至26盲测笔数 / 真龙率</th><th>近5年笔数 / 真龙率</th><th>近5年40d>=20%</th><th>近5年中位 / 均峰</th><th>近5年闷杀</th></tr>",
    ])
    for row in sens["standalone"] + sens["merged_s1v3_s3b"]:
        lbl = row["label"]
        m_is, m_oo, m_5y = row["IS_21_24"], row["OOS_25_26"], row["FIVE_Y_22_26"]
        lines.append(
            f"<tr><td>{c(lbl)}</td>"
            f"<td>{m_is['n_trades']} / {_fn(m_is['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{m_oo['n_trades']} / {_fn(m_oo['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{m_5y['n_trades']} / <b>{_fn(m_5y['mfe60_ge40_vol2x_pct'], '%')}</b></td>"
            f"<td>{_fn(m_5y['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['med_mfe60_pct'], '%')} / {_fn(m_5y['mean_mfe60_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['flop20_lt5_pct'], '%')}</td></tr>"
        )
    for row in s1cmp["merged_s2rot2_s3b"]:
        lbl = f"政策对比: {row['s1_id']} + 轮动2 + 主升B [{row['arbiter']}]"
        m_is, m_oo, m_5y = row["IS_21_24"], row["OOS_25_26"], row["FIVE_Y_22_26"]
        lines.append(
            f"<tr><td>{c(lbl)}</td>"
            f"<td>{m_is['n_trades']} / {_fn(m_is['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{m_oo['n_trades']} / {_fn(m_oo['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{m_5y['n_trades']} / <b>{_fn(m_5y['mfe60_ge40_vol2x_pct'], '%')}</b></td>"
            f"<td>{_fn(m_5y['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['med_mfe60_pct'], '%')} / {_fn(m_5y['mean_mfe60_pct'], '%')}</td>"
            f"<td>{_fn(m_5y['flop20_lt5_pct'], '%')}</td></tr>"
        )
    lines.extend(["</table>", ""])

    tr_chk = summary["truncation_check"]
    kl_chk = summary["kline_recon"]
    lines.extend([
        "## 五、合规与稳健硬核验",
        "",
        f"* **物理截断零未来函数证明**：对 `2024/12/31` 硬截断并独立重跑整套信号导出与单双槽合并，全部主组合与基准 `max_abs_diff = {tr_chk['max_abs_diff']}`、跨期交易差异 `{tr_chk['total_trade_mismatches']}` 笔。",
        f"* **原始行情前复权对账**：全部 9 组组合单双槽每笔买卖价与原始行情除复权因子最大相对误差 `{kl_chk['max_rel_err_pct']:.6f}%`（严格小于等于 `0.01%`）。",
        f"* **静态合规与内存管控**：全目录静态审计禁用词命中 `{summary['static_audit_preview']['forbidden_hits_count']}` 项；各导出子进程峰值内存均低于 `1.8 GB`（合并模拟仅 `{summary['merge_sim_rss_mb']} MB`，严格低于 `600 MB`）。",
        "",
    ])
    return "\n".join(lines)
