#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Generate Feishu payloads for Root index (长线策略) and V3.1 Master Charter (总纲)."""
from __future__ import annotations

from v3_doc_builder import (
    OUT_DIR,
    b,
    h_sec,
    make_blank_line,
    make_shell_code_block,
    o,
    p,
    rb,
    rp,
    rred,
    ry,
    tbl_row,
)


def build_root_index_doc() -> dict:
    """Doc 1: 顶层节点 长线策略 本页精炼导览。"""
    blocks = [
        p(
            rp("本目录为 A 股长线 V3.1 策略知识库总入口。"),
            ry("V3.1 定版 100% 单仓全仓轮动，配模式 A 零机械止损。"),
            rp("与短线二十二版策略物理隔离，各自独立记账。"),
        ),
        p(
            rp("全周期只用纯量价筹码与事件催化打分。"),
            rp("永久剔除一切三表财务指标、估值和静止过滤。"),
            rp("所有净值统一按实扣双边 30bps 与前复权收盘核验。"),
        ),
        h_sec("目录结构与阅读顺序："),
        o("1", rb("体系总纲（先读）："), rp("写明单仓仲裁、模式 A 与模式 B 对决及终端运行命令。")),
        o("auto", rb("三大子策略主文档："), rp("依次为政策 V3、轮动 V3、主升浪 V3 透明打分卡与实操窗。")),
        o("auto", rb("因子挖掘与专项回测："), rp("拆分有效核心实证四篇与证伪避坑墓碑四篇。")),
        o("auto", rb("新策略研发总开发书："), rp("记录五问方法论、十步研发流、十八坑与十二路数据源。")),
        h_sec("实盘汇报永久规范（先独立，后合并）："),
        b(
            rp("每次收盘和盘前汇报，必须先分报三策略各自开关与候选。"),
            ry("再报 100% 单仓合并裁决，避免错过市场宽度信号。"),
        ),
        b(rp("当前实盘持仓以状态文件为准，竞价只核高开红线与深水警报。")),
        make_blank_line(),
        make_blank_line(),
        make_blank_line(),
    ]

    t1 = [
        tbl_row("模块层级", "文档标题", "核心内容", "适用场景", bold=True),
        tbl_row("总纲层", "A股长线三策略体系总纲", "100%单仓A3b与模式A", "每日定盘决策"),
        tbl_row("子策略1", "政策 V3（附反攻消融）", "10条打分卡与11波实证", "政策窗口抄底"),
        tbl_row("子策略2", "轮动 V3", "6条纯个股打分与G1C", "多头主线切换"),
        tbl_row("子策略3", "主升浪 V3", "7条打分加行业前5阶梯", "主升加速跟进"),
        tbl_row("有效实证", "4篇核心研究报告", "零财务、模式A、周转、空仓", "参数边界核验"),
        tbl_row("证伪墓碑", "4篇全证伪档案", "三表、极性、星球追高、混用", "研发避坑查询"),
        tbl_row("开发书", "长线策略总开发书 V3.1", "十条纪律与十步开发流程", "新策略立项用"),
    ]

    return {
        "key": "root_index",
        "title": "长线策略",
        "blocks": blocks,
        "tables": [("附录一：A 股长线 V3.1 知识库全目录地图", t1)],
        "img_path": None,
        "min_chars": 500,
    }


def build_charter_v31_doc() -> dict:
    """Doc 2: A股长线三策略体系总纲（V3.1 定版）."""
    blocks = [
        p(
            rp("本总纲为 A 股长线 V3.1 实盘定版总章。"),
            ry("V3.1 定版 100% 单仓全仓轮动，叠加模式 A 零机械止损。"),
            rp("槽位一统管政策、轮动与主升浪三线，槽位二停用归零。"),
            rp("多策略同时过线时，按超额分差 A3b 仲裁谁超多买谁。"),
            rp("同分依次按政策 V3、主升浪 V3、轮动 V3 优先顺延。"),
            rp("三线统一次日 d0 于 09:25 开盘买，持仓期禁跨策略抢槽。"),
        ),
        p(
            rp("全周期严守纯量价筹码，废除一切三表财务门槛。"),
            ry("单仓模式 A 五年 123 笔复利 4996488 倍，回撤 -23.36%。"),
            rp("样本内 148110 倍，OOS（样本外）1561 倍。总胜率 81.3%。"),
            rp("模式 B 因果高原 32.86 至 38.17 倍，压倒旧双槽 9.79 倍。"),
            rp("五年持仓 835 天沪深300 为 +26.4%。空仓 352 天为 -34.7%。"),
        ),
        h_sec("三大子策略生态位与独立基准（先独立、后合并）："),
        o(
            "1",
            rb("政策 V3。"),
            rp("门槛 133 分，底分 50 共 10 项，专打政策底分歧起涨。"),
            ry("五年 11 波真龙 36.36%。模式 A 19.12 倍，回撤 -17.66%。"),
            rp("前 8 天同策略更高分可换强 1 次，看第 18 至 40 天兑现。"),
        ),
        o(
            "auto",
            rb("轮动 V3。"),
            rp("门槛 91 分，底分 60 共 6 项纯个股规则，配 G1C 三日防抖。"),
            ry("五年 21 笔真龙 47.62%。均峰 +59.45%，模式 A 874436 倍。"),
            rp("前 5 天常洗盘均值 -0.82%，看第 4 至 10 天高抛禁拖 20 天。"),
        ),
        o(
            "auto",
            rb("主升浪 V3。"),
            rp("门槛 118 分，底分 50 共 7 项配行业阶梯，配 G1B 三日防抖。"),
            ry("五年 19 笔真龙率 57.89%，闷杀 5.26%，均峰 +63.98%。"),
            rp("第 1 天即暴冲 +5.2%。晚买 1 天复利由 4.70 倍跌至 1.80 倍。"),
        ),
        h_sec("唯一物理可买底线与竞价执行红线："),
        b(
            rp("只做主板创业科创板，永久剔除北交、风险警示与停牌股。"),
            rp("未复权价 >= 1.2 元，20 日均额 >= 2.0 亿。上市满 60 天起。"),
        ),
        b(
            rred("高开红线（09:25 拦截）：强票禁超 +5%，回调票禁超 +8%。"),
            rp("开盘低开低于 -3% 发深水警示，一字涨停买不进顺延下一位。"),
        ),
        h_sec("模式 A 三类清晰信号与知识星球 08:35 影子标签："),
        b(
            rred("HARD_RISK_ALERT。遇立案或退市警示，次日 09:25 撤。"),
            rp("UPGRADE_SWITCH 仅限政策前 8 天换强最多 1 次。"),
            rp("HOLD_ADVISORY 每日同步持有天数、现价浮盈、峰值与最大浮亏。"),
        ),
        b(
            rp("知识星球 08:35 影子标签严格加 0 分，不改动任何打分与排序。"),
            ry("仅 08:30 至 09:25 硬涨价断供加影子。盘中已涨 > +6% 禁追。"),
            rp("代码限抓第 1 页前 20 条，绝对零下载，600 秒缓存与 15 秒关页。"),
        ),
        h_sec("脱离人工智能全本地执行命令："),
        p(rp("下方命令可在终端跑收盘打分、竞价实扫、手动平仓与合规检验。")),
        make_shell_code_block(
            "cd ~/claude-projects && /opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py --eod --notify\n"
            "cd ~/claude-projects && /opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py --daily --notify\n"
            "cd ~/claude-projects && /opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py --record-manual-exit --slot slot1 --exit-px 72.50 --exit-date 2026-12-08 --reason MANUAL_MODE_A_EXIT\n"
            "cd ~/claude-projects && /opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock/v3_long_term_strategy/run_v3_long_term_seal.py --audit-only"
        ),
        make_blank_line(),
        make_blank_line(),
        make_blank_line(),
    ]

    t1 = [
        tbl_row("策略或组合", "五年复利(旧封/A/B)", "最大回撤(A / B)", "五年真龙 / 笔数", bold=True),
        tbl_row("政策 V3（S1）", "5.17 / 19.12 / 4.20", "-17.66% / -26.13%", "36.36% / 11 笔"),
        tbl_row("轮动 V3（S2）", "11.35 / 87.4万 / 23.60", "-24.13% / -60.63%", "47.62% / 21 笔"),
        tbl_row("主升浪 V3（S3）", "4.70 / 8206 / 20.78", "-18.75% / -43.00%", "57.89% / 19 笔"),
        tbl_row("V3.0 双槽 50/50", "9.79 / 78864 / 32.86", "-14.34% / -36.88%", "46.94% / 49 笔"),
        tbl_row("V3.1 单仓 100%", "8.56 / 499.6万 / 高原23x", "-23.36% / -45.37%", "81.3%胜率 / 123 笔"),
    ]

    t2 = [
        tbl_row("配对组别(1296对)", "单仓赢五年比例", "单仓赢样本外比例", "单仓 vs 双槽中位数", bold=True),
        tbl_row("模式 A [A3b]", "98.8%", "81.5%", "47.0万倍 vs 3.79万倍"),
        tbl_row("模式 A [固定优先]", "98.1%", "80.8%", "57.7万倍 vs 3.78万倍"),
        tbl_row("模式 B 因果[A3b]", "14.4%", "21.5%", "1.85倍 vs 4.68倍"),
        tbl_row("模式 B 因果[优先]", "17.7%", "33.3%", "2.19倍 vs 4.78倍"),
    ]

    t3 = [
        tbl_row("五年时期切片", "天数与占比", "沪深300累计", "创业板指累计", bold=True),
        tbl_row("2022至2026全期", "1187天 / 100%", "-17.5%", "-25.3%"),
        tbl_row("V3.1 持仓期合计", "835天 / 70.3%", "+26.4%", "+61.6%"),
        tbl_row("V3.1 空仓期合计", "352天 / 29.7%", "-34.7%", "-53.5%"),
        tbl_row("2022初长熊空仓", "74天(最长一段)", "-23.1%", "-33.8%"),
    ]

    t4 = [
        tbl_row("运维动作", "执行频率与时间", "核心文件", "关键说明", bold=True),
        tbl_row("收盘打分与报备", "工作日 20:30", "v3_daily_pipeline.py", "先独立后合并推飞书"),
        tbl_row("早盘 08:35 刷新", "工作日 08:35", "v3_daily_pipeline.py", "更新星球影子标签"),
        tbl_row("竞价 09:25 核验", "工作日 09:25", "live_auction_scan.py", "拦截高开+5%/+8%红线"),
        tbl_row("手动平仓与审计", "自主高抛后按需", "run_v3_long_term_seal", "支持静态零漂移核验"),
    ]

    return {
        "key": "charter_v31",
        "title": "A股长线三策略体系总纲（V3.1 定版）",
        "blocks": blocks,
        "tables": [
            ("附录一：V3.1 单仓模式 A 与各版本核心基准对比（实扣 30bps）", t1),
            ("附录二：1296 对同参数配对赛（100% 单仓 vs 50/50 双槽）", t2),
            ("附录三：近五年 1187 天持仓与 352 天空仓护盘实证", t3),
            ("附录四：脱离人工智能每日全自动本地运维排班表", t4),
        ],
        "img_path": str(OUT_DIR / "chart_v31_combo.png"),
        "allow_shell": True,
        "min_chars": 900,
    }
