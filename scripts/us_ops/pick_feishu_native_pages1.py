#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native 1600px Feishu builders (Pages 1-4): 选股总览, 多策精选股, V4 双层选股, 排雷与参考."""
from __future__ import annotations

import feishu_wiki as fw  # type: ignore
from pick_feishu_native_core import (
    R, append_h2, append_table_1600, append_texts, clean, enforce_folded,
    fmt_mc, fmt_num, fmt_pct, fmt_ssot, full_disp, rich_runs,
)


def pub_overview(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    append_texts(doc_id, [
        fw.text(R(clean("口径截至 2026年12月21日｜美股选股总览（A股原生1600px宽表版）｜美债10Y 4.98%，SPY 727.39 低于年线 731.55，纯量价开关关闭"), color=7)),
        fw.text(R("当下总判：", bold=True), R(clean("高利率压制无现金流长久期资产，主战力锁定 V4 双层主榜与通过四成熊市安全门的半导体供给瓶颈龙头（未持仓首选 Applied Materials(AMAT)、TSMC(TSM)，已持仓 Lam Research(LRCX)、Nvidia(NVDA)，优先补研 Netflix(NFLX)、Intuit(INTU)）。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    append_h2(doc_id, "一、全套现役策略实盘总览（2026年12月21日更新）", folded=False)
    strat_rows = [
        ("V4 双层主榜（旗舰）", "30年年化16.98%(跑赢SPY 6.79pp)；17至26盲测20.35%至21.37%；近5年11.58%持平SPY", "核心复利主战力(含13家外企)", "250亿+ 405只", "Nvidia(NVDA)、Microsoft(MSFT)、ASML(ASML)、Intuit(INTU)、Applied Materials(AMAT)、TSMC(TSM)、Lam Research(LRCX)、Netflix(NFLX)"),
        ("V4 发现雷达（独立层）", "专抓主榜漏掉的盈利拐点、现金积压与38位大佬加码", "高赔率选题线索(不混主榜)", "250亿+ 100只(双桶17只)", "AppLovin(APP)、Natera(NTRA)、Astera Labs(ALAB)、Reddit(RDDT)、Nu Holdings(NU)；Micron(MU)与GE Vernova(GEV)带周期警示"),
        ("高增高利+回购（S05a）", "09至26年化18.23%；19至26样本外22.32%；最大回撤22.2%，Calmar(卡尔玛) 0.82", "高利率下真现金流回购主线", "35只", "Lam Research(LRCX)、Applied Materials(AMAT)、Netflix(NFLX)、Microsoft(MSFT)、KLA(KLAC)、Teradyne(TER)、Analog Devices(ADI)"),
        ("行业分档甜区（06_1/2/3）", "半导体年化29.63%(样本外48.56%)；电网18.77%；支付样本外11.51%降为防守", "两攻一守行业切刀", "半导体6 / 电网2 / 支付4", "Lam Research(LRCX)、KLA(KLAC)、Texas Instruments(TXN)；EMCOR(EME)；ICE(ICE)、Corpay(CPAY)、American Express(AXP)、Paychex(PAYX)"),
        ("低PEG+高ROIC（F01）", "09至26年化17.02%；样本外20.30%；回撤24.3%，Calmar(卡尔玛) 0.70", "回调后估值安全垫筛查", "26只", "Nvidia(NVDA)、Lam Research(LRCX)、Netflix(NFLX)、Teradyne(TER)、Dell(DELL)、AppLovin(APP)、Ubiquiti(UI)"),
        ("周期低谷反转（B4_6新线）", "B4_6铁通样本外年化21.08%(跑赢SPY 6.41pp)，回撤20.8%，Sharpe 0.99", "科技硬件与周期景气拐点", "总38只(B4_6 27只)", "Applied Materials(AMAT)、Lam Research(LRCX)、Broadcom(AVGO)、Analog Devices(ADI)、Dell(DELL)、Nvidia(NVDA)、KLA(KLAC)"),
        ("纯量价与V2龙头雷达", "V2主升1年净大牛率20.04%(高对照组6.13pp)；DragonPV靠SPY年线做风控开关", "SPY低于年线，GATE OFF关闭", "DragonPV关门 / V2达线6只", "等SPY站回731.55再重启；当前盘面偏医药防守(Illumina(ILMN)、Valero(VLO)、Corpay(CPAY))"),
    ]
    rows_p = [[[[R(clean(r[0]), bold=True)]], [rich_runs(r[1])], [rich_runs(r[2])], [[R(clean(r[3]))]], [rich_runs(r[4])]] for r in strat_rows]
    append_table_1600(doc_id, ["策略名称", "实证战绩与弱点（含近5年）", "当下市场定位", "本期命中数", "当下重点关注与警示"], rows_p, [210, 390, 260, 180, 560], uid="ov1")

    h_mac = append_h2(doc_id, "二、当下美股宏观利率与盘面状态（点击展开）", folded=True)
    if h_mac: folded_h2s.append(h_mac)
    append_texts(doc_id, [
        fw.bullet(R("利率环境：", bold=True), R(clean("美联储 12月9日加息至 4.00% 至 4.25%（点阵图指向 4.6%），日本央行 12月18日加息至 1.5%，美债 10Y 报 4.98%、2Y 报 4.79%，美元指数 106.3。高利率显著压缩无现金流长久期股票的估值容错率。"))),
        fw.bullet(R("指数位置：", bold=True), R(clean("SPY 收 727.39（低于 200 日年线 731.55 约 0.6%，距高点回撤 6.3%），QQQ 收 677.90（低于年线 1.2%），SMH 报 470.61（距 52 周高点跌 29.6%），VIX 17.4 至 17.8。因 SPY 未站回年线，纯量价开关 DragonPV 维持关闭。"))),
    ])
    h_pol = append_h2(doc_id, "三、现行统一方针与目录导航（点击展开）", folded=True)
    if h_pol: folded_h2s.append(h_pol)
    append_texts(doc_id, [
        fw.bullet(R("废除永久黑名单：", bold=True), R(clean("改为全量透明入池加侧栏风险标签，并用深度研究四成熊市安全门切分买卖；TSMC(TSM)、ASML(ASML)、Ferrari(RACE)、SAP(SAP)、Nu Holdings(NU)、Novo Nordisk(NVO) 等 13 家外国龙头全部恢复透明入榜。"))),
        fw.bullet(R("估值与退出纪律：", bold=True), R(clean("只认 PEG 与扣 SBC 真自由现金流，增速必标 G1 至 G4 来源，严禁卖方目标价；美股实盘卖出只认基本面三问证伪，不设 200 日均线机械止损。"))),
        fw.bullet(R("目录顺序：", bold=True), R(clean("先看「多策精选股」定行动与回避名单，再看「V4 双层选股」对标全市场与持仓，细策略看 3 至 6 号子页，会计陷阱与但斌持仓在「排雷与参考」，本目录与根目录「赛道分类」物理隔离。"))),
    ])
    enforce_folded(doc_id, folded_h2s)
    return 1


def pub_multi_picks(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    append_texts(doc_id, [
        fw.text(R(clean("口径截至 2026年12月21日｜跨策略共振与四成熊市安全门行动池（接入最新 96 家深研结论与 V2.2 赛道细池）"), color=7)),
        fw.text(R("核心结论：", bold=True), R(clean("打通 V4 主榜、4Active、B4_6 新策略与 96 家深研四成门后，行动核心共 4 只（Applied Materials(AMAT)、TSMC(TSM)、Lam Research(LRCX)、Nvidia(NVDA)），未建模型优先深研 Netflix(NFLX) 与 Intuit(INTU)，过门观察 Danaher(DHR)。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    append_h2(doc_id, "一、跨策略核心行动池与优先待研名单（1600px 五列宽表）", folded=False)
    core_specs = [
        ("AMAT", "未持仓首选", "V4第5(82.1) + S05a + B4_6三策", "G4:22.8% / 27E PEG 0.79x / 熊市负34.8%(底价214)；盯FY26应收大增回款"),
        ("TSM", "未持仓T1核心", "V4第6(81.9，外国龙头恢复)", "G3:21.5% / Fwd PE 15.2x / 熊市负36.2%(底价217)；先进制程与CoWoS独占"),
        ("LRCX", "已持仓·全五策共振", "V4第7(81.1) + 06_1 + S05a + F01 + B4_6三策", "G4:39.3% / Fwd PE 16.2x / 熊市负32.2%(底价134)；防中国区营收占比逾三成"),
        ("NVDA", "已持仓·V4第一", "V4第1(86.7) + F01 + B4_6双策", "G4:18.0% / Fwd PE 8.5x / 熊市负38.6%(底价87，持有不追高)；盯5180亿表外承诺"),
        ("NTRA", "已持仓·T1核心", "V4发现雷达(B1+B3双桶)", "G1:28.0% / 熊市负32.9%(底价210)；实体瘤MRD临床与医保报销真收费站"),
        ("NFLX", "优先深研第1名", "V4第9(80.0) + S05a + F01", "G3:15.9% / PE 17.5x / Fwd 16.4x；脱离AI算力CapEx周期的高毛利现金牛"),
        ("INTU", "优先深研第2名", "V4第4(85.0) + 深研T2观察", "PE 15.6x / Fwd 10.7x；财税合规软件强锁定，待核AI报税冲击与SBC消耗"),
        ("DHR", "过门观察池", "V4发现雷达(B3大佬加码)", "G3:11.5% / 熊市负29.5%(底价162)；单抗下游耗材八成复购且去库尾声"),
    ]
    rows_c = []
    for idx, (tk, role, hits, note) in enumerate(core_specs, 1):
        y = yf_spot.get(tk, {})
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        c1 = [[R(f"{idx}. {full_disp(tk, tax)}", bold=True)], [R(f"{role}｜{fmt_mc(y.get('mcap_b'))}", color=7)]]
        c2 = [rich_runs(f"{hits}｜细池：{pool_nm}" if pool_nm else hits)]
        c3 = [[R(f"现价 {fmt_num(y.get('px'),2)}｜PE {fmt_num(y.get('pe_ttm'))} / Fwd {fmt_num(y.get('pe_fwd'))}")]]
        c4 = [rich_runs(fmt_ssot(ssot.get(tk)))]
        c5 = [rich_runs(note)]
        rows_c.append([c1, c2, c3, c4, c5])
    append_table_1600(doc_id, ["标的与定位市值", "命中策略与所属细池", "现价与估值", "深研四成门裁决", "核心指标与软肋"], rows_c, [240, 320, 220, 260, 560], uid="mp1")

    h_w = append_h2(doc_id, "二、高分或热门但当下不能盲买的透明预警清单（点击展开）", folded=True)
    if h_w: folded_h2s.append(h_w)
    warn_specs = [
        ("ASML(ASML) / Microsoft(MSFT) / Alphabet(GOOG)", "V4第3 / 第2 / 第8", "资产极优但现价贴近或微破四成门", "ASML 26E PEG 1.70x且靠预收撑高ROIC；MSFT熊市负40.1%且Azure三成靠OpenAI；GOOG熊市负40.3%"),
        ("Broadcom(AVGO) / KLA(KLAC) / Teradyne(TER)", "B4_6三策 / 06_1 / S05a+F01", "现价偏贵，全部跌穿四成熊市门", "AVGO涨至391后熊市负53.7%且10K Note14新增157亿客户贷款；KLAC熊市负41.0%；TER熊市负42.4%"),
        ("Eli Lilly(LLY) / Meta Platforms(META) / GE Vernova(GEV)", "S05a+F01 / V4第15 / 发现雷达", "全部深研 T4 破四成安全门", "LLY熊市负60.0%带利润率见顶预警；META熊市负46.2%无公有云收入；GEV熊市负47.0%预收款抬高FCF"),
        ("Micron(MU) / Seagate(STX)", "V4发现雷达(B1+B3)", "存储景气顶峰假低PE警示", "MU前瞻PE仅3.9倍但熊市底价467(负42.1%)，27年HBM全行业供给过剩未消，等深回调"),
        ("Comfort Systems(FIX) / EMCOR(EME)", "S05a+F01 / 06_2+F01", "商业模式不买：强周期人力机电外包", "非牛市十年胜率仅46.9%，订单与毛利处历史施工峰值，景气回落易利润坍塌"),
        ("Marvell(MRVL) / AMD(AMD) / Monolithic Power(MPWR)", "06_1半导体 + B4_6三策", "MRVL 逻辑证伪；AMD与MPWR高估", "MRVL 113倍PE且无条件晶圆承诺暴增至121亿；AMD 112倍PE熊市负56%；MPWR 84倍PE且新授8.16亿SBC"),
        ("Cboe(CBOE) / Southern Copper(SCCO)", "S05a + F01量化双命中", "会计口径失真与强商品周期", "CBOE因过手清算流水致表观PEG失真至0.11倍；SCCO强绑铜价周期而非结构壁垒"),
    ]
    rows_w = [[[[R(clean(r[0]), bold=True)]], [[R(clean(r[1]))]], [rich_runs(r[2])], [rich_runs(r[3])]] for r in warn_specs]
    append_table_1600(doc_id, ["预警标的组合", "量化命中来源", "预警定性", "一手财报软肋与核验事实"], rows_w, [320, 220, 300, 760], uid="mp2")

    h_n = append_h2(doc_id, "三、第一性原理短评：为何当下主线集中在半导体设备与代工（点击展开）", folded=True)
    if h_n: folded_h2s.append(h_n)
    append_texts(doc_id, [
        fw.bullet(R("宏观筛选逻辑：", bold=True), R(clean("在 4.98% 美债收益率下，市场只愿给「物理交期卡死、扣 SBC 真现金流、27年估值低于 17 倍前瞻 PE」的资产付钱，11至12月深跌后前道设备与先进代工率先落入甜区。"))),
        fw.bullet(R("Applied Materials(AMAT)：", bold=True), R(clean("未持仓首选。卡位 GAA 全套材料工程与先进封装 PVD/CMP，27E PEG 0.79 倍，三因子熊市底价 214.11（负 34.78% 稳过门）；软肋是 FY26 末应收账款大增 73.5% 至 90 亿（DSO 78.7 天）。"))),
        fw.bullet(R("TSMC(TSM)：", bold=True), R(clean("深研 T1 核心持有，V4 全市场第 6。垄断 3nm/2nm 与 CoWoS 入口，SBC 占收低于 0.03%，前瞻 PE 15.2 倍，熊市底价 217.49（负 36.18%）。"))),
        fw.bullet(R("Lam Research(LRCX) 与 Nvidia(NVDA)：", bold=True), R(clean("LRCX 五策全满贯、熊市负 32.23%，盯中国区三成占比与跨周期增速回落；NVDA V4 第 1、前瞻 PE 8.5 倍、熊市负 38.57%，盯 5180 亿表外采购与 1180 亿新云担保，持有不追高。"))),
        fw.bullet(R("Netflix(NFLX) 与 Intuit(INTU)：", bold=True), R(clean("脱离 AI 硬件资本开支周期的两只高分现金牛，NFLX PE 17.5 倍、OPM 31.3%，INTU Fwd PE 10.7 倍，列下阶段优先深研。"))),
    ])
    enforce_folded(doc_id, folded_h2s)
    return 2


def pub_v4_doc(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    held = set(m["held_tickers"])
    append_texts(doc_id, [
        fw.text(R(clean("口径截至 2026年12月21日｜V4 双层选股（覆盖 100 亿以上 740 只，250 亿以上 405 只，外国龙头 13 只，22 条平滑曲线零永久黑名单）"), color=7)),
        fw.text(R("主榜前10：", bold=True), R(clean("Nvidia(NVDA)、Microsoft(MSFT)、ASML(ASML)、Intuit(INTU)、Applied Materials(AMAT)、TSMC(TSM)、Lam Research(LRCX)、Alphabet(GOOG)、Netflix(NFLX)、Mastercard(MA)；独立发现雷达另出 17 只 250B+ 双桶共振线索。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    # Section 1: Current 10 Holdings benchmark (Expanded for instant portfolio check!)
    append_h2(doc_id, "一、当前 10 只美股持仓 V4 与最新 96 家深研对标（纯信息对照）", folded=False)
    hold_specs = [
        ("NVDA", "24.3%", "V4第1 (86.74)", "141.22 / 3.39T", "同赛道前三：Nvidia(NVDA) / ASML(ASML) / Applied Materials(AMAT)"),
        ("MSFT", "4.5%", "V4第2 (86.09)", "452.15 / 3.37T", "同赛道前三：Microsoft(MSFT) / Intuit(INTU) / Fair Isaac(FICO)"),
        ("LRCX", "18.7%", "V4第7 (81.12)", "197.18 / 248B", "五策共振核心，同赛道前三：Nvidia(NVDA) / ASML(ASML) / Applied Materials(AMAT)"),
        ("LLY", "14.1%", "V4第20 (77.08)", "1315.00 / 1.18T", "带利润率见顶预警标签，现价高估值未过四成熊市门"),
        ("NTRA", "47.8%", "V4第215 (55.43)", "313.08 / 45.1B", "入发现雷达 B1+B3 双桶；含 SBC 提示但实体瘤 MRD 壁垒稳固"),
        ("NET", "4.7%", "V4第288 (50.54)", "374.83 / 133.9B", "12/14 签 86 亿 AI 算力大单，已入最新深研主库"),
        ("U", "8.6%", "V4 42.79 (10B至25B)", "49.94 / 22.2B", "归属互动游戏与引擎细池，低于 250 亿主榜池"),
        ("GH", "15.1%", "V4 38.31 (10B至25B)", "175.98 / 23.8B", "9M26 实烧 3.46 亿且 Reveal 落后 Natera(NTRA)"),
        ("IAG", "32.7%", "无V4分 (<10B)", "17.04 / 9.8B", "Cote 金矿放量成长股，体量低于 100 亿 V4 池"),
        ("SPCX", "3.6%", "无V4分 (新股)", "154.00 / 2.09T", "SI 算力反超 Starlink 但单季 CapEx 196 亿，已入最新深研主库"),
    ]
    h_rows = []
    for tk, wt, rk, pxmc, note in hold_specs:
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        h_rows.append([
            [[R(full_disp(tk, tax), bold=True)], [R(f"仓位 {wt}", color=7)]],
            [[R(clean(rk))], [R(clean(pool_nm), color=7)]],
            [[R(clean(pxmc))]],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
            [rich_runs(note)],
        ])
    append_table_1600(doc_id, ["持仓与仓位", "V4排名与所属细池", "现价与市值", "最新深研裁决", "同赛道对标与提示"], h_rows, [230, 280, 190, 320, 580], uid="v4h")

    # Section 2: V4 Top 25 (Folded H2 so page stays clean!)
    h_t25 = append_h2(doc_id, "二、V4 Core 250 亿美元以上前 25 名实盘主榜（点击展开）", folded=True)
    if h_t25: folded_h2s.append(h_t25)
    t1_rows = []
    for r in m["v4_top30"][:25]:
        tk = r["ticker"]
        badge = " [持]" if tk in held else (" [外]" if r.get("is_foreign_xbrl") else "")
        wt = r.get("s1_target_weight_25b_pct")
        wt_s = f"{wt:.1f}%" if wt and wt > 0 else "观察"
        p4_s = f"{fmt_num(r.get('P1_v4'),0)}/{fmt_num(r.get('P2_v4'),0)}/{fmt_num(r.get('P3_v4'),0)}/{fmt_num(r.get('P4_v4'),0)}"
        wflag = r.get("side_panel_watch_flags") or "无"
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        c1 = [[R(f"第{int(r['rank_v4_25b'])} {full_disp(tk, tax)}", bold=True), R(badge, bold=True, color=1 if badge == " [持]" else 7)], [R(f"市值 {fmt_mc(r.get('mcap_live_b'))}｜现价 {fmt_num(r.get('close_latest'),2)}", color=7)]]
        t1_rows.append([c1, [[R(f"{r['buwen_score_v4']:.2f}分｜权重 {wt_s}", bold=True)]], [[R(f"四维 {p4_s}")], [R(clean(pool_nm), color=7)]], [rich_runs(fmt_ssot(ssot.get(tk)))], [rich_runs(f"标签：{wflag}")]])
    append_table_1600(doc_id, ["排名、全名与市值", "V4总分与S1权重", "P1至P4与所属细池", "最新深研裁决", "风险与观察标签"], t1_rows, [270, 210, 260, 360, 500], uid="v4t")

    # Section 3: 13 Foreign Leaders (Folded)
    h_fpi = append_h2(doc_id, "三、13 家外国龙头透明入榜全清单（20F / 40F / 6K，点击展开）", folded=True)
    if h_fpi: folded_h2s.append(h_fpi)
    fpi_rows = []
    for r in m["v4_foreign"]:
        tk = r["ticker"]
        rk = f"第{int(r['rank_v4_25b'])}" if r.get("rank_v4_25b") else "未进25B"
        fpi_rows.append([
            [[R(full_disp(tk, tax), bold=True)], [R(f"{rk}｜{fmt_mc(r.get('mcap_live_b'))}", color=7)]],
            [[R(f"{fmt_num(r.get('buwen_score_v4'),2)}分", bold=True)]],
            [[R(f"现价 {fmt_num(r.get('close_latest'),2)}")]],
            [[R(clean(f"{r.get('form') or '无'} 截至 {r.get('end_dt') or '无'}"))]],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
        ])
    append_table_1600(doc_id, ["外国龙头与排名市值", "V4得分", "最新现价", "财报来源与截止日", "最新深研裁决"], fpi_rows, [300, 150, 170, 340, 640], uid="v4f")

    # Section 4: Discovery Radar 17 Dual-Bucket (Folded)
    h_rad = append_h2(doc_id, "四、V4 发现雷达双桶共振线索（250B+ 共 17 只，点击展开）", folded=True)
    if h_rad: folded_h2s.append(h_rad)
    rad_rows = []
    for r in m["v4_radar_25b_top25"]:
        if (r.get("n_buckets") or 0) < 2:
            continue
        tk = r["ticker"]
        pool_nm = (tax.get(tk) or {}).get("pool_name") or ""
        rad_rows.append([
            [[R(full_disp(tk, tax), bold=True)], [R(f"市值 {fmt_mc(r.get('mcap_live_b'))}｜现价 {fmt_num(r.get('close_latest'),2)}", color=7)]],
            [[R(f"V4 {fmt_num(r.get('buwen_score_v4'),1)}分")]],
            [[R(clean(pool_nm))]],
            [[R(clean(str(r.get("radar_buckets") or "")))]],
            [rich_runs(fmt_ssot(ssot.get(tk)))],
        ])
    append_table_1600(doc_id, ["标的与市值", "V4参考分", "所属细池", "双桶命中来源", "最新深研裁决"], rad_rows, [270, 150, 280, 320, 580], uid="v4r")

    # Section 5: 30Y Backtest & Weaknesses (Folded)
    h_bt = append_h2(doc_id, "五、30 年真实回测战绩与近 5 年弱点披露（点击展开）", folded=True)
    if h_bt: folded_h2s.append(h_bt)
    bt_rows = [
        [[[R("头部200池（Causal Top200）", bold=True)]], [[R("年化16.98%(跑赢SPY 6.79pp)")]], [[R("盲测20.35%(跑赢SPY 5.89pp)")]], [[R("近5年11.58%(跑赢0.12pp)")]], [[R("30年最大回撤47.3%，盲测回撤36.4%")]]],
        [[[R("250亿美元池（V2 25B Equiv）", bold=True)]], [[R("年化13.27%(跑赢SPY 3.08pp)")]], [[R("盲测20.74%(跑赢SPY 6.28pp)")]], [[R("近5年10.58%(跑输0.88pp)")]], [[R("盲测Calmar(卡尔玛) 0.56，月胜率67.2%")]]],
        [[[R("100亿美元池（Eq10B）", bold=True)]], [[R("年化15.88%(跑赢SPY 5.68pp)")]], [[R("盲测21.37%(跑赢SPY 6.91pp)")]], [[R("近5年11.59%(跑赢0.14pp)")]], [[R("盲测Sharpe 1.13，15个切分日零漂移")]]],
    ]
    append_table_1600(doc_id, ["市值池口径", "30年全期(1996至2026)", "盲测OOS(2017至2026)", "近5年真实表现", "回撤与稳定性核验"], bt_rows, [270, 310, 310, 290, 420], uid="v4b")
    append_texts(doc_id, [fw.text(R(clean("弱点提示：近 5 年高息估值切换与超大盘抱团期 V4 主榜基本持平标普 500，因此必须叠加深研四成熊市门与发现雷达，绝不机械照单全买。"), color=7))])
    enforce_folded(doc_id, folded_h2s)
    return 5


def pub_antifraud(doc_id: str, m: dict, yf_spot: dict, ssot: dict, tax: dict) -> int:
    assert fw.clear_doc(doc_id)
    append_texts(doc_id, [
        fw.text(R(clean("口径截至 2026年12月21日｜保留下属「财报防伪（121股原表）」与「但斌持仓参考」两篇完整子文档不变"), color=7)),
        fw.text(R("本页新增：", bold=True), R(clean("12 月上线的四行业统一财务清洗口径，以及 2026 Q3/Q4 财报季实盘新暴露的六大高危会计与估值陷阱。"), bold=True, bg=3)),
    ])
    folded_h2s = []
    append_h2(doc_id, "一、12 月最新实盘暴露的六大高危会计与估值陷阱（1600px 宽表）", folded=False)
    traps = [
        ("Broadcom(AVGO)", "客户融资与表外担保放大", "FY26 10K Note 14 在 720 亿残值担保之外，新增 157 亿客户延迟提款贷款承诺与 55 亿 SPE 违约担保；涨至 391 后熊市回撤负 53.7%"),
        ("Micron(MU) / 存储链", "周期顶峰假低 PE 诱饵", "单季营收暴增 366%、前瞻 PE 仅 3.9 倍，但 2027 年 HBM 全行业供给过剩未消，客观熊市底价 467（负 42.1%），严禁线性外推"),
        ("GE Vernova(GEV)", "客户预收款虚高自由现金流", "9M26 表观自由现金流 153 亿中含 195 亿客户预收押金流入，还原真实利润与长交期后现价跌穿四成门（负 47.0%）"),
        ("Cboe Global(CBOE)", "过手清算流水压低表观 PEG", "财报总营收混入清算过手流水，致量化筛出 0.11 倍虚假低 PEG，必须改按净营收与营业利润增速重算"),
        ("Monolithic Power(MPWR) / 科技软件", "高额未摊销 SBC 剪刀差", "MPWR 7 月新授绩效股将未摊销 SBC 推至 8.16 亿，大幅拉大 GAAP 与 Non GAAP 差距；科技股一律全额扣 SBC"),
        ("Tempus AI(TEM) / 烧钱生科", "软件资本化掩盖真实失血", "资本化软件 9 个月暴涨 6.7 倍掩盖经营亏损；AI 制药 5 家烧钱股 3 年合烧 42 亿，选股只认扣 SBC 真自由现金流"),
    ]
    rows_t = [[[[R(clean(r[0]), bold=True)]], [rich_runs(r[1])], [rich_runs(r[2])]] for r in traps]
    append_table_1600(doc_id, ["典型案例", "会计或估值失真类型", "一手财报核验事实与规避原则"], rows_t, [300, 320, 980], uid="af1")

    h_r = append_h2(doc_id, "二、四行业统一财务清洗规则与下属子文档说明（点击展开）", folded=True)
    if h_r: folded_h2s.append(h_r)
    append_texts(doc_id, [
        fw.bullet(R("分行业财务清洗：", bold=True), R(clean("金融地产改走 PB 与 PE 不卡毛利率；非科技并购密集股看剔商誉有形 ROIC；全市场核验现金收款增速、真实 FCF/净利比与 CapEx/折旧比；半导体电力瓶颈加看扣 SBC 所有者盈余收益率。"))),
        fw.bullet(R("下属子文档一（121股原表）：", bold=True), R(clean("保留全池 121 只美股四年年报与季报原数防伪审计明细，用于回查过手流水与股本稀释历史。"))),
        fw.bullet(R("下属子文档二（但斌持仓参考）：", bold=True), R(clean("保留东方港湾海外 13F 逐季持仓与 2021 至 2022 加息期集中度实测，用于校准当前 4.98% 美债利率下的仓位纪律。"))),
    ])
    enforce_folded(doc_id, folded_h2s)
    return 1
