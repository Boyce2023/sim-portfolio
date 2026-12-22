#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native 1600px Feishu builders (Pages 5-8): 高增高利+回购, 芯片/电网/支付, 低PEG+高ROIC, 困境反转与量价龙头雷达."""
from __future__ import annotations

import feishu_wiki as fw  # type: ignore
from pick_feishu_native_core import (
    R, append_h2, append_table_1600, append_texts, clean, enforce_folded,
    fmt_mc, fmt_num, fmt_pct, fmt_ssot, full_disp, rich_runs,
)


def pub_s05a(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    v4_rk = {r["ticker"]: (int(r["rank_v4_25b"]), r["buwen_score_v4"]) for r in m["v4_top30"] if r.get("rank_v4_25b")}
    items = m["s05a"]
    append_texts(doc_id, [
        fw.text(R(clean(f"口径截至 2026年12月21日｜45 法则加净缩股策略（09至26年化 18.23%，样本外 22.32%，回撤 22.2%，Calmar 0.82）｜本期命中 {len(items)} 只"), color=7)),
        fw.text(R("高息筛查结论：", bold=True), R(clean("4.98% 美债利率下优先锁定同时进 V4 前 10 且过四成门的 Lam Research(LRCX)、Applied Materials(AMAT)、Netflix(NFLX)；剔除发债硬回购，Microsoft(MSFT)紧贴四成线、KLA(KLAC)与Teradyne(TER)偏贵、Eli Lilly(LLY)破门、Comfort Systems(FIX)系机电外包。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    append_h2(doc_id, f"一、当下实盘选出的全部 {len(items)} 只标的（1600px 五列宽表，点击可收纳）", folded=False)
    rows = []
    for idx, r in enumerate(items, 1):
        tk = r["ticker"]
        v4s = f"V4第{v4_rk[tk][0]}({v4_rk[tk][1]:.1f})" if tk in v4_rk else "V4未进前30"
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        rows.append([
            [[R(f"{idx}. {full_disp(tk, tax, str(r.get('name') or ''))}", bold=True)], [R(f"市值 {fmt_mc(r.get('mcap_b'))}｜现价 {fmt_num(r.get('px'),2)}", color=7)]],
            [[R(f"PE {fmt_num(r.get('pe'))} / PS {fmt_num(r.get('ps'),2)}")], [R(clean(pool_nm), color=7)]],
            [[R(f"毛利 {fmt_pct(r.get('gm_pct'))} / OPM {fmt_pct(r.get('opm_pct'))}")]],
            [[R(f"45分 {fmt_pct(r.get('rule45'))}｜缩股 {fmt_pct(r.get('pit_dil'),True)}｜{v4s}")]],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
        ])
    append_table_1600(doc_id, ["全名代码与市值", "估值与所属细池", "毛利与营业利润率", "45分、净缩股与V4", "最新深研四成门裁决"], rows, [280, 280, 220, 340, 480], uid="s05")

    h_r = append_h2(doc_id, "二、四道量化门槛与六层压力测试实证（点击展开）", folded=True)
    if h_r: folded_h2s.append(h_r)
    append_texts(doc_id, [
        fw.bullet(R("四道门槛：", bold=True), R(clean("营收增速加营业利润率不低于 45%；近一年稀释股本净缩减（严防高 SBC 稀释）；近五年毛利率标准差低于 6.5%；静态 PE 不超 50 倍。"))),
        fw.bullet(R("实证战绩：", bold=True), R(clean("扣 20 bps 成本后，2009 至 2026 年 24 个月非重叠组合年化 18.23%（跑赢 SPY 3.30pp，t 值 2.47），2019 至 2026 年 OOS(样本外) 22.32%（跑赢 SPY 5.46pp、跑赢 QQQ 0.50pp）。"))),
    ])
    enforce_folded(doc_id, folded_h2s)
    return 1


def pub_sector_sweet(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    append_texts(doc_id, [
        fw.text(R(clean("口径截至 2026年12月21日｜两攻一守行业切刀（06_1半导体 6 只 / 06_2电网机电 2 只 / 06_3支付防守 4 只）"), color=7)),
        fw.text(R("分路线总判：", bold=True), R(clean("6 只半导体中仅 Lam Research(LRCX) 估值合理且过四成门，AMD(AMD)、Marvell(MRVL，已证伪)与 Monolithic Power(MPWR) 严重偏贵；电网机电 EMCOR(EME) 与 Quanta Services(PWR) 属强周期人力施工外包；支付仅作低波避风港。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    append_h2(doc_id, "一、当下实盘选出的全部 12 只标的（1600px 五列宽表）", folded=False)
    rows = []
    for lbl, key in [("06_1半导体", "s06_1"), ("06_2电网机电", "s06_2"), ("06_3支付防守", "s06_3")]:
        for r in m[key]:
            tk = r["ticker"]
            y = yf_spot.get(tk, {})
            fwd = fmt_num(y.get("pe_fwd")) if y.get("pe_fwd") else "无"
            pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
            rows.append([
                [[R(full_disp(tk, tax), bold=True)], [R(f"{lbl}｜{fmt_mc(r.get('mcap_b'))}", color=7)]],
                [[R(f"现价 {fmt_num(r.get('px'),2)}｜PE {fmt_num(r.get('pe'))} / Fwd {fwd}")], [R(f"PS {fmt_num(r.get('ps'),2)}", color=7)]],
                [[R(f"毛利 {fmt_pct(r.get('gm_pct'))} / OPM {fmt_pct(r.get('opm_pct'))}")]],
                [[R(f"单季增 {fmt_pct(r.get('rev_q_yoy'),True)}")], [R(clean(pool_nm), color=7)]],
                [rich_runs(fmt_ssot(ssot.get(tk)))],
            ])
    append_table_1600(doc_id, ["全名代码与路线市值", "现价与估值(PE/Fwd/PS)", "毛利与营业利润率", "单季增速与细池", "最新深研裁决"], rows, [290, 290, 220, 280, 520], uid="sw1")

    h_n = append_h2(doc_id, "二、三条子路线执行边界与实证特点（点击展开）", folded=True)
    if h_n: folded_h2s.append(h_n)
    append_texts(doc_id, [
        fw.bullet(R("06_1 半导体（PS>=8 且毛利 40%至65%）：", bold=True), R(clean("历史年化 29.63%、OOS 48.56%，但最大回撤 52.4% 且 42.8% 空仓。高息期必须叠加四成门：仅 Lam Research(LRCX) 直接可配，KLA(KLAC) 与 Texas Instruments(TXN) 紧贴门线等回调，Marvell(MRVL) 已证伪。"))),
        fw.bullet(R("06_2 电网机电（PS<3 且 OPM<15%）：", bold=True), R(clean("历史年化 18.77%、OOS 26.16%，强依赖 2019 后电网机房周期。EMCOR(EME) 与 Quanta Services(PWR) 底层均为人力施工外包（非牛市胜率 46.9%），严禁当永续复利股硬扛。"))),
        fw.bullet(R("06_3 支付防守（PS 3至8 且 OPM>=30%）：", bold=True), R(clean("近七年 OOS 年化 11.51% 跑输 SPY 5.35pp，仅在科技回调时作防守配置（ICE(ICE)、Corpay(CPAY)、American Express(AXP)、Paychex(PAYX)）。"))),
    ])
    enforce_folded(doc_id, folded_h2s)
    return 1


def pub_f01_peg(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    items = m["f01"]
    append_texts(doc_id, [
        fw.text(R(clean(f"口径截至 2026年12月21日｜回调估值护栏策略（PE 15至45 / PEG(G3)<=1.2 / ROIC>=15%）｜本期命中 {len(items)} 只"), color=7)),
        fw.text(R("护栏核心结论：", bold=True), R(clean("科技回调后 Nvidia(NVDA) 与 Broadcom(AVGO) 新近入池；经四成熊市门复核，真正干净可配集中在 Nvidia(NVDA)、Lam Research(LRCX) 与待深研的 Netflix(NFLX)、AppLovin(APP)、Dell(DELL)，须避开 Cboe(CBOE) 假低 PEG 与 AVGO/LLY/META 破门股。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    append_h2(doc_id, f"一、当下实盘选出的全部 {len(items)} 只标的（1600px 五列宽表）", folded=False)
    rows = []
    for idx, r in enumerate(items, 1):
        tk = r["ticker"]
        y = yf_spot.get(tk, {})
        fwd = f" / Fwd {fmt_num(y.get('pe_fwd'))}" if y.get("pe_fwd") else ""
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        rows.append([
            [[R(f"{idx}. {full_disp(tk, tax, str(r.get('name') or ''))}", bold=True)], [R(f"市值 {fmt_mc(r.get('mcap_b'))}｜现价 {fmt_num(r.get('px'),2)}", color=7)]],
            [[R(f"PE {fmt_num(r.get('pe'))}{fwd}")], [R(clean(pool_nm), color=7)]],
            [[R(f"G3营收增 {fmt_pct(r.get('rev_g3'))}｜PEG {fmt_num(r.get('peg_g3_rev'),2)}", bold=True)]],
            [[R(f"ROIC {fmt_pct(r.get('pit_roic'),True)}")]],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
        ])
    append_table_1600(doc_id, ["全名代码与市值", "静态/前瞻PE与细池", "G3营收增速与PEG", "历史ROIC", "最新深研四成门裁决"], rows, [290, 290, 280, 160, 580], uid="f01")

    h_r = append_h2(doc_id, "二、四个假低 PEG 陷阱与回测边界（点击展开）", folded=True)
    if h_r: folded_h2s.append(h_r)
    append_texts(doc_id, [
        fw.bullet(R("四个假低 PEG 陷阱：", bold=True), R(clean("Cboe(CBOE) 表观 PEG 0.11 属过手清算流水失真；Broadcom(AVGO) 熊市负 53.7% 且新增 157 亿客户贷款；Eli Lilly(LLY) 负 60.0% 与 Meta Platforms(META) 负 46.2% 均破四成门；Comfort Systems(FIX)/EMCOR(EME)/Southern Copper(SCCO) 属周期高点。"))),
        fw.bullet(R("实证提示：", bold=True), R(clean("09至26年化 17.02%（OOS 20.30%，回撤 24.3%，Calmar 0.70），但剔除 AVGO/ANET/NVDA 三只大牛股后超额退回负 0.2%，必须作为回调后配合 V4 与四成门的二次护栏使用。"))),
    ])
    enforce_folded(doc_id, folded_h2s)
    return 1


def pub_new_and_pv(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    append_texts(doc_id, [
        fw.text(R(clean("口径截至 2026年12月21日｜基本面周期低谷反转（B4_6铁通）+ 纯量价风控雷达（DragonPV / DragonV2）"), color=7)),
        fw.text(R("盘面风控警告：", bold=True), R(clean("SPY 收 727.39 仍低于 200 日年线 731.55，纯量价主升开关 DragonPV 当前处于 GATE OFF 关闭态，严禁纯量价追高；当下可跟踪主线为 B4_6 基本面低谷反转中通过四成门的 Applied Materials(AMAT)、Lam Research(LRCX)、Nvidia(NVDA)。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    append_h2(doc_id, "一、基本面周期低谷反转新策略（B4_6 铁通主线与三策共振前 18 只，1600px 宽表）", folded=False)
    ns_rows = []
    for idx, r in enumerate(m["new_strat"][:18], 1):
        tk = r["ticker"]
        y = yf_spot.get(tk, {})
        fwd = f" / Fwd {fmt_num(y.get('pe_fwd'))}" if y.get("pe_fwd") else ""
        hit_s = str(r.get("new_strategies_hit") or "").replace("(IRON_PASS)", "铁通").replace("(SLEEVE)", "辅线")
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        ns_rows.append([
            [[R(f"{idx}. {full_disp(tk, tax)}", bold=True)], [R(f"市值 {fmt_mc(r.get('mcap_b'))}｜现价 {fmt_num(r.get('px'),2)}", color=7)]],
            [[R(f"PE {fmt_num(r.get('pe'))}{fwd}")], [R(clean(pool_nm), color=7)]],
            [[R(f"单季增 {fmt_pct(r.get('rev_q_yoy'),True)}")]],
            [rich_runs(hit_s)],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
        ])
    append_table_1600(doc_id, ["全名代码与市值", "静态/前瞻PE与细池", "单季营收同比", "命中路线", "最新深研四成门裁决"], ns_rows, [280, 290, 170, 320, 540], uid="ns1")

    h_pv = append_h2(doc_id, "二、DragonPV 纯量价备选池（当前 GATE OFF 仅观察，点击展开）", folded=True)
    if h_pv: folded_h2s.append(h_pv)
    pv_rows = []
    for idx, r in enumerate(m["dragon_pv_latest"][:10], 1):
        tk = r["ticker"]
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        pv_rows.append([
            [[R(f"{idx}. {full_disp(tk, tax)}", bold=True)], [R(f"市值 {fmt_mc(r.get('yf_mcap_b'))}｜现价 {fmt_num(r.get('yf_px'),2)}", color=7)]],
            [[R(f"量价分 {fmt_num(r.get('signal_score'),0)}", bold=True)]],
            [[R(clean(pool_nm))]],
            [[R(clean(str(r.get("fund_overlap_detail") or "纯量价独苗")))]],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
        ])
    append_table_1600(doc_id, ["备选全名代码(关门态)", "量价评分", "所属细池", "基本面策略重叠", "最新深研裁决"], pv_rows, [300, 160, 300, 320, 520], uid="pv1")

    h_v2 = append_h2(doc_id, "三、DragonV2 600 因子主升宽池观察前 10 只（点击展开）", folded=True)
    if h_v2: folded_h2s.append(h_v2)
    v2_rows = []
    for idx, r in enumerate(m["dragon_v2_latest"][:10], 1):
        tk = r["ticker"]
        p90 = "达90分线" if r.get("pass_grand_t90") else "未达线观察"
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        v2_rows.append([
            [[R(f"{idx}. {full_disp(tk, tax)}", bold=True)], [R(f"{p90}｜{fmt_mc(r.get('yf_mcap_b'))}", color=7)]],
            [[R(f"总分 {fmt_num(r.get('score_grand'),0)} / 融合 {fmt_num(r.get('score_fused'),0)}", bold=True)]],
            [[R(clean(pool_nm))]],
            [[R(f"4Active:{'是' if r.get('in_fund_4active') else '否'} / B4_6:{'是' if r.get('in_fund_b4_6') else '否'}")]],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
        ])
    append_table_1600(doc_id, ["全名代码与门槛状态", "V2量价得分", "所属细池", "基本面共振", "最新深研裁决"], v2_rows, [300, 220, 280, 260, 540], uid="v21")
    enforce_folded(doc_id, folded_h2s)
    return 3
