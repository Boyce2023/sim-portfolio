#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unified structured Markdown renderer for National Team Rescue Monitor (22 ETFs + 16 HWs + Futures + Redemption + 10d Flow)."""
from __future__ import annotations

import os
from typing import Any
import numpy as np
import pandas as pd

CORE10_SET = {"510300", "510310", "510330", "159919", "510050", "510500", "512100", "159915", "588000", "588080"}
T1_ORDER = ["510300", "510310", "510330", "159919", "510050", "510180", "510230", "159901", "510100"]
T2_ORDER = ["510500", "512100", "159915", "588080", "588000", "560010", "159845", "159629", "512500", "159922", "159952", "588050"]
T3_ORDER = ["560170"]


def _f(v: Any, fmt: str = "+.2f", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "待披露"
    return f"{float(v):{fmt}}{suffix}"


def _build_etf22_rows(per_rows: list[dict], v3: dict, pulses_5m: dict) -> dict[str, dict]:
    by_code = {str(r["code"]): dict(r) for r in per_rows}
    c10_map = {str(r["code"]): r for r in v3.get("dim1_core10", [])}
    s588 = v3.get("dim1_588000_settled", {})
    by_code["588000"] = {
        "code": "588000", "name": "华夏科创50ETF", "team": "T2", "nt_pct": 25.0,
        "pct_chg": s588.get("pct", np.nan), "cur_amt_yi": s588.get("cur_amt_yi", 0.0),
        "proj_spike": s588.get("proj_spike", np.nan),
        "last_flow_yi": s588.get("last_flow_yi", np.nan),
        "flow_5d_yi": s588.get("flow_5d_yi", np.nan),
        "flow_20d_yi": s588.get("flow_20d_yi", np.nan),
    }
    for c, r in by_code.items():
        p5 = pulses_5m.get(c)
        c10 = c10_map.get(c)
        if p5 and p5.get("max_5m_mult", 0) >= 3.0:
            r["pulse_str"] = f"{p5['peak_hhmm']} {p5['max_5m_mult']:.1f}x/{p5['peak_5m_amt_yi']:.2f}亿"
        elif c10 and float(c10.get("peak_5m_mult", 0)) >= 4.0:
            hh = str(c10.get("peak_hhmm", ""))
            hh_s = f"{hh[:2]}:{hh[2:]}" if len(hh) == 4 else hh
            r["pulse_str"] = f"{hh_s} {c10['peak_5m_mult']:.1f}x"
        elif c not in CORE10_SET:
            spk_v = r.get("proj_spike")
            r["pulse_str"] = "冷门壳放量" if (spk_v is not None and not pd.isna(spk_v) and float(spk_v) >= 1.5) else "仅日频池"
        else:
            r["pulse_str"] = "常态"
    return by_code


def _render_team_table(title: str, codes: list[str], by_code: dict[str, dict]) -> list[str]:
    lines = [f"#### {title}", "", "| 代码 | 宽基ETF（★为核心10只） | 国家队纯度 | 今日涨跌 | 实时成交 | 折算全天量比 | 盘中5m脉冲 | 上日净流 | 5日净流 | 20日净流 |", "|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    s_amt = s_f1 = s_f5 = s_f20 = 0.0
    for c in codes:
        r = by_code.get(c)
        if not r:
            continue
        star = "★ " if c in CORE10_SET else ""
        spk = r.get("proj_spike")
        spk_s = f"**{spk:.2f}x**" if (spk is not None and not pd.isna(spk) and float(spk) >= 1.5) else _f(spk, ".2f", "x")
        s_amt += float(r.get("cur_amt_yi") or 0.0)
        s_f1 += float(r.get("last_flow_yi") or 0.0) if pd.notna(r.get("last_flow_yi")) else 0.0
        s_f5 += float(r.get("flow_5d_yi") or 0.0) if pd.notna(r.get("flow_5d_yi")) else 0.0
        s_f20 += float(r.get("flow_20d_yi") or 0.0) if pd.notna(r.get("flow_20d_yi")) else 0.0
        lines.append(
            f"| `{c}` | {star}{r['name']} | {float(r['nt_pct']):.1f}% | {_f(r.get('pct_chg'), '+.2f', '%')} | "
            f"{float(r.get('cur_amt_yi') or 0.0):.2f}亿 | {spk_s} | {r.get('pulse_str','无')} | "
            f"{_f(r.get('last_flow_yi'), '+.1f', '亿')} | {_f(r.get('flow_5d_yi'), '+.1f', '亿')} | {_f(r.get('flow_20d_yi'), '+.1f', '亿')} |"
        )
    lines.append(f"| 小计 | 共 {len(codes)} 只 | | | **{s_amt:.1f}亿** | | | **{s_f1:+.1f}亿** | **{s_f5:+.1f}亿** | **{s_f20:+.1f}亿** |")
    lines.append("")
    return lines

def build_rescue_markdown(
    now_str: str,
    latest_dt: str,
    last_sh_dt: str,
    frac: float,
    quotes: dict,
    per_rows: list[dict],
    pulses_5m: dict,
    v2_sync: dict,
    inst_red: dict,
    v3: dict,
    agg: pd.DataFrame,
    news: list[dict],
) -> str:
    ls, es = v3["live_score"], v3["settled_eod_score"]
    bw = v3["dim1_best_5m_window"]
    c5 = v3["dim5_context"]
    e1 = v3["dim1_eod_summary"]
    by_code = _build_etf22_rows(per_rows, v3, pulses_5m)
    tot22_amt = sum(float(by_code[c].get("cur_amt_yi") or 0.0) for c in T1_ORDER + T2_ORDER + T3_ORDER if c in by_code)
    settled = agg[agg["n_sh"] > 0]
    s5_raw, s5_w = float(settled.tail(5)["tot_flow_yi"].sum()), float(settled.tail(5)["nt_w_flow_yi"].sum())
    s20_raw, s20_w = float(settled.tail(20)["tot_flow_yi"].sum()), float(settled.tail(20)["nt_w_flow_yi"].sum())
    sh_q, c300_q, c1k_q = quotes.get("sh000001", {}), quotes.get("sh000300", {}), quotes.get("sh000852", {})
    sh_reb = ((sh_q.get("now", 0) - sh_q.get("low", 0)) / sh_q["prev"] * 100) if sh_q.get("prev", 0) > 0 else 0.0

    out = [f"### 国家队救市全景实时看板（{now_str} · 交易进度 {frac*100:.0f}%）", ""]
    out += [
        "| 监控维度 | 当前实测数值 | 状态判定 |",
        "|---|---|---|",
        f"| V3.0 今日盘中实时分 | **{ls['score']} / 100**（基分20） | **{ls['tier']}** |",
        f"| V2.0 跨资产 1m 雷达 | 最强5m窗 {bw['window']}：10核5m **{bw['etf_burst_yi']:.1f}亿**（一队{len(bw['t1_hits'])} / 二队{len(bw['t2_hits'])} / 权重{len(bw['hw_hits'])}） | **{v2_sync.get('alert_level','无')}** |",
        f"| V3.0 昨日盘后实锤分（{last_sh_dt}） | **{es['score']} / 100**（净流 {e1['wflow_1d_yi']:+.1f}亿纯净，一队 {e1['t1_1d_yi']:+.1f}亿 / 二队 {e1['t2_1d_yi']:+.1f}亿） | **{es['tier']}** |",
        f"| 22只池实时成交（已按时间进度折算） | 实盘 **{tot22_amt:.1f}亿**（22池/10核折算量比 **{v3['dim1_live_spike']:.2f}x**） | 二队全池>=1.6x：{len(v3.get('dim1_t2_all22_hits',[]))}只({','.join(v3.get('dim1_t2_all22_hits',[])) or '无'}) |",
        f"| 官方连续真金白银（21池已披露） | 5日原始 **{s5_raw:+.1f}亿**（纯净 {s5_w:+.1f}亿） / 20日原始 **{s20_raw:+.1f}亿**（纯净 {s20_w:+.1f}亿） | 沪深300 {c5['c300_now']:.1f}（60日回撤 {c5['dd60_pct']:+.1f}%） |",
        f"| 实时大盘与大权重背离 | 上证 {sh_q.get('now',0):.1f}({sh_q.get('pct',0):+.2f}%，低点拉+{sh_reb:.2f}%) / 1000 {c1k_q.get('pct',0):+.2f}% / 银行石油 {v3['dim2_big4_oil_pct']:+.2f}% | 差值 {v3['dim2_big4_oil_pct']-v3['dim2_csi1000_pct']:+.2f}% |",
        "",
        "#### V3.0 今日实时分逐项拆解（零黑箱）",
        "",
        "| 分值 | 维度 | 触发项 | 实测依据 |",
        "|---:|---|---|---|",
    ]
    for it in ls["items"]:
        out.append(f"| {it['pts']:+d} | {it['dim']} | {it['label']} | {it['detail']} |")
    out.append("")

    if bw["t1_hits"] or bw["t2_hits"] or bw["hw_hits"]:
        out.append(f"最强 5 分钟同步脉冲窗（{bw['window']}）：")
        if bw["t1_hits"]:
            out.append("- 一队爆发(>=4x)：" + " / ".join(f"{n}({m}x, {a}亿)" for n, m, a in bw["t1_hits"]))
        if bw["t2_hits"]:
            out.append("- 二队爆发(>=4x)：" + " / ".join(f"{n}({m}x, {a}亿)" for n, m, a in bw["t2_hits"]))
        if bw["hw_hits"]:
            out.append("- 权重同步(>=2.5x)：" + " / ".join(f"{n}({m}x, {r:+.2f}%)" for n, m, r in bw["hw_hits"][:6]))
        out.append("")

    out.append("### 一、22 只宽基 ETF 全量逐只明细（按一/二/三队分组，全部折算全天量比）")
    out.append("")
    out += _render_team_table("1. 一队 · 大盘蓝筹（9 只，★ 为盘中核心 5 只）", T1_ORDER, by_code)
    out += _render_team_table("2. 二队 · 中小创扩散（12 只，★ 为盘中核心 5 只，含 588000）", T2_ORDER, by_code)
    out += _render_team_table("3. 三队 · 国新与诚通央企专买（1 只）", T3_ORDER, by_code)

    out += ["### 二、16 只国家队权重股（四大方阵全量）", "", "| 方阵 | 标的 | 代码 | 今日涨跌 | 较日低拉起 | 折算全天量比 | 放量同步 |", "|---|---|---|---:|---:|---:|---|"]
    for r in v3["dim2_hw16_rows"]:
        st = "同步放量" if r["is_sync"] else ("护盘偏强" if r["pct"] >= 0.5 else "常态")
        out.append(f"| {r['squad']} | {r['name']} | `{r['code']}` | {r['pct']:+.2f}% | +{r['pullup_pct']:.2f}% | {r['proj_spike']:.2f}x | {st} |")
    out.append("")

    out += ["### 三、股指期货期现联动（防 RD019 恐慌陷阱）", "", "| 合约 | 期货现价 | 期货涨跌 | 贴水基差 | 说明 |", "|---|---:|---:|---:|---|"]
    for k, fv in v3["dim3_futures"].items():
        note = f"IF0预计量比 {v3['dim3_if0_proj_spike']:.2f}x / 基差1d {v3['dim3_if0_basis_chg1']:+.2f}%" if k == "IF0" else ""
        out.append(f"| `{k}` | {_f(fv.get('fut_now'), '.1f')} | {_f(fv.get('fut_pct'), '+.2f', '%')} | {_f(fv.get('basis_pct'), '+.2f', '%')} | {note} |")
    out.append("")

    out += [
        "### 四、机构赎回与对手盘压力三层雷达", "",
        f"总判：**{inst_red['verdict']}**（IOPV 折溢价中位 {inst_red['med_disc_pct']:+.2f}%，深折价 {inst_red['deep_disc_cnt']}/14 只；公募 8 重仓 14:00 后砸盘 {inst_red['dump_hw_cnt']}/8；龙虎榜机构近 5 日净买入 {inst_red['lhb_5d_net_yi']:+.1f}亿）。",
        "",
        "| 上交所行业/主题 ETF | 上日净流 | 近5日净流 | | 实时 IOPV 折价最深 5 只 | 折溢价 | 日内涨跌 |",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    sec_rows = sorted(inst_red.get("sector_etf_flows", []), key=lambda x: x["flow_5d_yi"])
    worst_i = sorted([r for r in inst_red.get("iopv_rows", []) if pd.notna(r.get("disc_pct"))], key=lambda x: x["disc_pct"])[:5]
    for i in range(max(len(sec_rows), len(worst_i))):
        sr = sec_rows[i] if i < len(sec_rows) else None
        ir = worst_i[i] if i < len(worst_i) else None
        left = f"| {sr['name']} | {sr['flow_1d_yi']:+.1f}亿 | {sr['flow_5d_yi']:+.1f}亿 |" if sr else "| | | |"
        right = f" | {ir['name']} | {ir['disc_pct']:+.2f}% | {ir['pct']:+.2f}% |" if ir else " | | | |"
        out.append(left + right)
    if inst_red.get("lhb_org_5d"):
        out.append("")
        out.append("龙虎榜机构专用席位近 5 日：" + " / ".join(f"{r['date'][5:]}({r['net_yi']:+.1f}亿)" for r in inst_red["lhb_org_5d"]))
    out.append("")

    out += ["### 五、近 10 个交易日 21 只官方份额池资金流趋势", "", "| 日期 | 池成交额 | 成交量比 | 原始净流 | 纯净国家队加权 | 一队 | 二队 | 三队 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, row in agg.tail(10).iterrows():
        has_sh = int(row["n_sh"]) > 0
        is_live_row = (str(row["date"]) == latest_dt) and (not has_sh) and frac < 0.99
        spk_val = (float(row["amt_spike"]) / frac) if (is_live_row and pd.notna(row["amt_spike"]) and frac > 0) else row["amt_spike"]
        spk_s = f"{float(spk_val):.2f}x(折算)" if (is_live_row and pd.notna(spk_val)) else _f(spk_val, ".2f", "x")
        out.append(
            f"| {row['date']} | {row['tot_amt_yi']:.1f}亿 | {spk_s} | "
            f"{_f(row['tot_flow_yi'], '+.1f', '亿') if has_sh else '盘中待披露'} | "
            f"{_f(row['nt_w_flow_yi'], '+.1f', '亿') if has_sh else '盘中待披露'} | "
            f"{_f(row['t1_flow'], '+.1f', '亿') if has_sh else ''} | "
            f"{_f(row['t2_flow'], '+.1f', '亿') if has_sh else ''} | "
            f"{_f(row['t3_flow'], '+.1f', '亿') if has_sh else ''} |"
        )
    if news:
        out.append("")
        out.append("近 30 天官方国家队动态：" + "；".join(f"{h['dt']} {h['title']}" for h in news[:5]))
    return "\n".join(out)
