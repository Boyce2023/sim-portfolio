#!/opt/homebrew/bin/python3.13
"""Build 2026 active deep non-financial fundamentals DB for Tech & AI cluster.

Output:
  sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/deep_l2_tech_ai_2026.json

Hard rules:
- Zero yfinance; SQLite opened strictly read-only (?mode=ro).
- Zero valuation or financial-ratio commentary (no PE/PS/PB/ROE/gross margin/target price/rating).
- Pure 4 non-financial facts: 2025FY & 2026Q3 scale totals, mainline business/order clues
  (distinguishing periodic report disclosure vs ZSXQ minutes), named customers/suppliers/links
  (ZSXQ + IR QA + TGB KOL), and plain-Chinese physical product & bottleneck description.
- Explicit multi-mainline dual/triple assignments with weights summing to 1.0,
  aligned 100% with mainline_taxonomy_v1.json and buwen_mainline_overrides.json.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"
TAX_PATH = OUT_DIR / "mainline_taxonomy_v1.json"
OV_PATH = ROOT / "sim-portfolio/data/mainline_master/buwen_mainline_overrides.json"
BSK_PATH = ROOT / "sim-portfolio/data/buwen_stock_knowledge.json"
KB_PATH = ROOT / "sim-portfolio/data/stock_subsector_kb.json"
FUND_PATH = ROOT / "sim-portfolio/data/a_fundamentals_pit_2015_2026.parquet"
BIZ_PATH = ROOT / "sim-portfolio/data/a_concept_business_pit.parquet"
ZSXQ_PATH = ROOT / "sim-portfolio/data/zsxq_unified_ssot_pit.parquet"
TGB_PATH = ROOT / "sim-portfolio/data/tgb_kol_structured_views.parquet"
BROK_PATH = ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet"
DAILY_PATH = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
IRQA_DB = ROOT / "sim-portfolio/data/cninfo_ir_qa_5y_pit.db"
OUT_JSON = OUT_DIR / "deep_l2_tech_ai_2026.json"

FORBIDDEN_VAL_PAT = re.compile(
    r"(?<![A-Za-z])(?:PE|PS|PB|ROE|ROA|EPS|TTM|EBIT|EBITDA|EV/EBITDA)(?![A-Za-z0-9])"
    r"|市盈率|市销率|市净率|净资产收益率|毛利率|净利率|目标价|估值|每股收益"
    r"|买入评级|推荐评级|增持评级|强推评级|中性评级|跑赢行业|维持买入|给予买入|首次覆盖评级"
    r"|，买入）|，增持）|，推荐）|，中性）|持续坚定推荐|坚定推荐|强烈推荐"
    r"|给予[^，。；]{0,14}(?:倍|x|X)|给\s*\d+(?:\.\d+)?\s*(?:倍|x|X)"
    r"|(?:对应|仅|按)[^，。；]{0,14}(?:1[0-9]|[2-9]\d|\d{3})\s*(?:x|X|倍)(?![A-Za-z0-9])"
    r"|(?:对应|看|上看|下看|目标|当前|现)[^，。；]{0,18}(?:市值|低估|高估)"
    r"|市值空间|总市值|目标市值|当前市值|明显低估|严重低估|坚定看\s*\d+|按\d{2,4}年(?:业绩|利润|净利)",
    re.IGNORECASE,
)

NOISE_FORECAST_PAT = re.compile(
    r"盈利预期|净收入分别为|净利润分别为|归母净利润分别为|熊市情景|不调整.*预期|下调.*盈利|上调.*盈利|盈利预测|一致预期|维持跑赢|目标市值|投资建议|高于公司历史\+1倍标准差",
    re.IGNORECASE,
)

CLAUSE_SPLIT_RE = re.compile(r"[。！？!\?\n；;]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]+|\[?(?:庆祝|玫瑰|太阳|强|抱拳|火箭|加油|点赞|微笑|偷笑|呲牙|鼓掌)\]")


def is_bj(code6: str) -> bool:
    return (not code6) or len(code6) != 6 or not code6.isdigit() or code6[0] in ("8", "4") or code6.startswith("92")


def scrub_text(s: str) -> str:
    """Clean text and drop any clause containing forbidden valuation/financial-ratio terms."""
    if not s:
        return ""
    s = URL_RE.sub("", str(s))
    s = EMOJI_RE.sub("", s)
    s = s.replace("\r", " ").replace("\t", " ").replace("#", "").replace("＃", "")
    s = re.sub(r"[—–]+", "，", s)
    parts = [p.strip(" ,，、:：|*•·-】】") for p in CLAUSE_SPLIT_RE.split(s)]
    kept = []
    for p in parts:
        if not p or FORBIDDEN_VAL_PAT.search(p):
            continue
        p = re.sub(r"\s+", " ", p).strip(" -—–】】")
        if p:
            kept.append(p)
    out = "；".join(kept)
    out = re.sub(r"；{2,}", "；", out).strip("； ")
    return out


# ---------------------------------------------------------------------------
# Curated 2026 Active Tech & AI Core Roster (6 L1 / 19 L2, ~355 active stocks)
# Format: code6 -> (assignments[(l1_id, l2_id, weight)], exact_part_work_plain_zh)
# Notes: buwen_mainline_overrides.json assignments & exclude_l1 always take top precedence.
# ---------------------------------------------------------------------------
CURATED_ROSTER: dict[str, tuple[list[tuple[str, str, float]], str]] = {
    # === 1. ML_OVERSEAS_AI_COMPUTE :: L2_OAI_OPTICAL_INTERCONNECT ===
    "300308": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做800G与1.6T高速光模块及硅光模块，装在海外AI数据中心GPU机柜与交换机光口上，负责把电信号高速转成光信号完成跨机柜算力互联，解决万卡集群通信带宽与功耗瓶颈；与人形机器人无关。"),
    "300502": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做800G与1.6T高速数通光模块及LPO低功耗模块，装在海外云大厂AI训练集群交换机与服务器光口，解决超大规模GPU集群高速低功耗互联瓶颈。"),
    "300394": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做高速光引擎、FAU光纤阵列、隔离器与陶瓷套管等光器件一站式代工，装在光模块与CPO共封装光学内部，解决1.6T及CPO高密度光路耦合与精密封装瓶颈。"),
    "300570": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做MPO多芯光纤连接器、MT插芯与光分路器无源器件，装在AI数据中心高速光模块和交换机高密度布线接口上，解决万卡机房超高密度光纤插拔与低损耗对接瓶颈。"),
    "300620": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做光纤器件、高速光隔离器及薄膜铌酸锂调制器芯片，装在高速光模块、海底光缆与CPO光路中，解决超高速长距光信号调制与防反射隔离难题。"),
    "688313": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.75), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.25)],
               "做AWG波分复用芯片、CW连续波大功率硅光光源芯片、MTFA阵列与DFB激光器芯片，装在CPO与硅光模块核心光路中，卡位高速光芯片国产替代与海外配套。"),
    "688025": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.85), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.15)],
               "做MPO连接器核心器件、硅光模块精密检测设备及激光器，装在CPO与NPO光通信产线与高速互联链路，解决超高速光模块量产检测与微米级耦合难题。"),
    "688205": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做DCI数据中心间长距光传输子系统、光放大器及OCS全光交换机，装在跨地域AI智算中心主干光网，解决跨机房大模型分布式训练的超低时延光传输与无电交换瓶颈。"),
    "300757": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.8), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.2)],
               "通过收购德国ficonTEC掌握硅光与CPO光芯片纳米级耦合封装与晶圆测试设备，装在光模块与CPO封装厂产线上，卡位高速硅光与CPO自动化量产良率瓶颈。"),
    "603083": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做800G与1.6T高速数通光模块、LPO模块及宽带接入设备，装在海外云厂AI机房与电信网络节点，主打海外大客户高速数通光互联放量。"),
    "688498": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.75), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.25)],
               "做高速EML激光器芯片与CW硅光大功率光源芯片，装在400G/800G/1.6T光模块最核心发光位置，是光模块价值量最高且最卡海外产能的上游光芯片龙头。"),
    "688048": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.7), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.3)],
               "做高功率半导体激光芯片、100G EML与CW硅光光源芯片，装在AI高速光模块发光源和工业激光设备里，切入海内外高速数通光芯片国产替代。"),
    "002281": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.45)],
               "做全系列数通与电信光模块、光芯片及OCS光交换器件，装在国内外云厂商与电信运营商智算网络节点，兼顾国内算力基建与海外数通订单。"),
    "000988": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.65), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.35)],
               "做800G/1.6T硅光模块、LPO光模块及激光加工设备，装在海内外AI算力数据中心网络接口和新能源车/消费电子制造产线。"),
    "300548": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做数据中心有源光缆AOC、高速铜缆AEC、MPO高密度连接器及硅光模块，装在AI服务器机柜内与机柜间短距高速互联链路，解决高密低时延信号传输难题。"),
    "301205": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "专做400G/800G高速数通光模块研发制造，装在海外云厂AI服务器与数据中心交换机光口，承担中短距高速光电转换。"),
    "601869": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做特种光纤光棒及空芯光纤，装在跨数据中心DCI超高速算力互联骨干网，用空气纤芯替代实心玻璃把光传输时延降约三成并降低非线性损耗。"),
    "600487": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.6), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.4)],
               "做特种通信光纤光缆、空芯光纤、400G/800G光模块以及海底高压电力海缆，同时服务AI数据中心骨干互联和海上风电送出工程。"),
    "600522": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.55), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.45)],
               "做特种通信光缆、空芯光纤布局及海底高压海缆与电网导线，同时卡位AI算力骨干通信网和海风/电网基建。"),
    "688143": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.7), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.3)],
               "做保偏特种光纤、空芯光纤及无源内连光器件，装在CPO外置光源保偏传输链路及军用光纤陀螺仪，解决光偏振态稳定保持难题。"),
    "600105": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.55), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.45)],
               "做光芯片DWDM滤光片与光通信器件，同时做第二代高温超导带材，横跨AI数据中心光通信滤波与可控核聚变超导磁体两条硬件主线。"),
    "688808": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.65), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.35)],
               "做高速光通信测试仪表(误码仪/采样示波器)及硅光晶圆与电芯片测试机，装在800G/1.6T光模块与硅光芯片研发和量产测试环节，卡位高端光电测试仪器国产替代。"),
    "688807": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 1.0)],
               "做光通信前端收发电芯片(TIA跨阻放大器与LDD激光驱动芯片)，装在光模块内部把微弱光电流放大并驱动激光器发光，向单波100G/200G高速数通演进。"),
    "301183": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.4)],
               "做光通信滤光片/棱镜组件与手机摄像头光学滤光片，装在高速光模块波分复用光路和消费电子影像模组中，负责精准分光滤波。"),
    "002130": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.75), ("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.25)],
               "子公司乐庭智联做224G高速通信发泡芯线，装在GB200/GB300机柜内部高速背板铜缆与DAC/ACC铜连接线中，解决短距超高频信号衰减与串扰难题。"),
    "300563": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.75), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.25)],
               "做极细射频同轴电缆与AI服务器内部高速铜缆线材，装在数据中心机柜短距互连和手机笔电射频天线链路，解决高频低损耗铜传输需求。"),
    "688668": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.75), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.25)],
               "做112G/224G高速背板连接器壳体(CAGE)与精密I/O连接器组件，装在海外AI服务器交换机与光模块插槽上，配套安费诺等海外大厂解决高频屏蔽与插拔散热。"),
    "688800": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.55), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.45)],
               "做AI服务器AEC/高速背板连接器、换电连接器与新能源车高压连接器，装在智算机柜互连背板和电动车三电系统，解决大电流高频率可靠连接。"),
    "605277": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.35)],
               "做AI服务器内部PCIe5.0/6.0高频高速铜缆芯线与消费电子精密线材，装在服务器主板与GPU/交换板之间的短距铜连接，配合安费诺等大厂放量。"),
    "002428": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.45), ("ML_RAREEARTH_MINOR_METAL", "L2_RE_MINOR_STRAT", 0.55)],
               "拥有上游锗矿并生产磷化铟衬底、砷化镓晶片及光纤级四氯化锗，装在高速光模块EML/CW激光芯片衬底和红外光学镜头，解决光芯片核心化合物半导体衬底供应。"),
    "002384": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.45), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.55)],
               "一边是果链FPC软板与精密金属件大厂，一边通过收购索尔思光电及扩产AI高多层PCB切入海外800G/1.6T光模块与算力板主线。"),
    # === 1. ML_OVERSEAS_AI_COMPUTE :: L2_OAI_PCB_DRILL ===
    "300476": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做AI服务器高阶HDI与高多层加速卡主板PCB，装在海外旗舰GPU计算托盘与交换机板卡里，承载千瓦级供电和超高密度信号布线，是海外AI PCB核心龙头。"),
    "002463": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做AI服务器UBB通用基板、OAM加速模块板及800G/1.6T交换机高多层PCB，装在海外云大厂数据中心机柜核心，解决超高层数高速信号完整性难题。"),
    "688183": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "专做AI服务器高多层板、高阶HDI及高速交换机PCB，装在海外大厂AI训练服务器与高端通信设备内部，专注高难度多层高速印制电路板量产。"),
    "600183": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做M7/M8/M9级超低损耗高速覆铜板CCL及半固化片，是AI服务器PCB最核心绝缘基材，解决112G/224G超高速电信号在主板传输时的介质损耗发热难题。"),
    "002916": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.7), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.3)],
               "做AI服务器高多层PCB、高速交换机主板与半导体IC封装基板，装在算力服务器机柜与高端芯片封装底层，兼顾海外算力PCB和国产载板替代。"),
    "002436": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.55), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.45)],
               "做高速多层PCB样板、半导体测试板以及FCBGA高端封装载板，装在AI算力芯片封装底座与晶圆测试机台，突破大尺寸高端芯片封装基板国产瓶颈。"),
    "600601": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做AI服务器高多层板、高阶HDI及高速光模块用PCB，装在算力服务器与数通交换机内部，承接海内外AI硬件高多层板产能外溢与扩产需求。"),
    "603228": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.3)],
               "做AI服务器高多层PCB、HDI及汽车电子电路板，装在算力服务器主板和智能汽车域控制器里，布局海外AI算力板卡与车用高阶板双轮驱动。"),
    "603186": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做M8/M9级高速高频覆铜板与CBF积层绝缘膜，供货AI服务器PCB与芯片封装载板厂，解决高速高频信号低介电损耗基材的国产替代需求。"),
    "688519": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "专做M7/M8/M9级高速覆铜板CCL及粘结片，装在AI服务器主板和高速交换机PCB底层，卡位海外算力高端覆铜板国产放量周期。"),
    "603256": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做超薄电子级玻璃纤维布及Low-Dk一代/二代、Low-CTE特种低介电电子布，织进M8/M9高速覆铜板与IC载板里，解决高频信号衰减和热膨胀翘曲痛点。"),
    "300395": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.55), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.45)],
               "做M9级超低介电石英纤维布(Q布)以及半导体晶圆刻蚀用高纯石英玻璃耗材，同时卡位下一代AI服务器正交背板超低损耗基材与晶圆厂石英件。"),
    "600176": ([("ML_CHEMICAL_MATERIALS", "L2_CHM_BASIC_FIBER", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.45)],
               "全球玻纤粗纱与电子纱龙头，扩产面向AI服务器高速覆铜板的电子级细纱与低介电玻纤产品，同时受通用玻纤周期与AI高速电子布需求拉动。"),
    "002080": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.5), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.5)],
               "子公司泰山玻纤做Low-Dk低介电与Low-CTE低膨胀特种电子布供货AI高速覆铜板和封装载板，同时主业为风电叶片与锂电隔膜。"),
    "301526": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.55), ("ML_CHEMICAL_MATERIALS", "L2_CHM_BASIC_FIBER", 0.45)],
               "做低介电LDK特种电子级玻璃纤维纱与AI电子布，织进AI服务器高速覆铜板基材，受益2025至2026年海外AI算力对低介电电子布的供需缺口。"),
    "601208": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.65), ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT", 0.35)],
               "做双马来酰亚胺BMI、碳氢树脂与聚苯醚PPO等M8/M9高速覆铜板核心电子树脂，解决AI服务器主板超高频信号低损耗与耐高温粘结瓶颈。"),
    "605589": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.55), ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT", 0.45)],
               "做M8/M9高速覆铜板核心原料聚苯醚PPO树脂与电子级酚醛树脂，解决海外AI算力板卡超高频低介质损耗树脂国产紧缺问题。"),
    "301217": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.7), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.3)],
               "做高频高速PCB用HVLP超低轮廓铜箔与RTF反转铜箔，压合在高速覆铜板表层导电线路，解决超高频电流趋肤效应导致的信号衰减发热难题。"),
    "301511": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.45)],
               "一边做锂电铜箔，一边突破AI服务器用HVLP4超低轮廓高端高频铜箔并批量出货，直接贴合M8/M9高速覆铜板导电层。"),
    "301377": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做AI服务器高多层板与IC载板专用的极小径涂层微钻针和铣刀耗材，装在PCB钻孔机上给超高纵横比M8/M9硬质板材打微米级通孔，板越厚材料越硬断针换针越快。"),
    "000657": ([("ML_RAREEARTH_MINOR_METAL", "L2_RE_MINOR_STRAT", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.45)],
               "既是上游钨矿与硬质合金龙头，旗下金洲精工又是全球领先的AI PCB极小径微钻针耗材巨头，直接受益M8/M9厚板与石英布钻孔耗材用量倍增。"),
    "301200": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "做AI高多层板与高阶HDI专用机械钻孔机、CO2/UV激光钻孔机及检测设备，装在PCB制造工厂核心钻孔工序，解决厚板微盲孔高精度加工瓶颈。"),
    "688630": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.65), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.35)],
               "做激光直接成像LDI曝光设备，一边装在AI高阶HDI与IC载板厂做精细线路曝光，一边向晶圆级先进封装WLP光刻设备延伸。"),
    "603920": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.55), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.45)],
               "做高多层AI服务器PCB与新能源汽车域控/电池管理PCB，同时供货北美头部电动车与AI算力硬件客户。"),
    "002913": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.3)],
               "做数据中心服务器高多层PCB、AI加速板及汽车电子PCB，在泰国与国内扩充AI算力服务器主板产能。"),
    "300814": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.75), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.25)],
               "做AI服务器电源厚铜PCB、埋铜块板与通信电源板，装在数据中心大功率电源模块与光通信板卡中，解决高电流散热与载流难题。"),
    "300903": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.75), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.25)],
               "做多层HDI电路板与通信/算力配套PCB，覆盖算力网络通信、消费终端与汽车电子印制板需求。"),
    "603175": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)],
               "做汽车电子多阶HDI与AI服务器显示/计算高多层PCB，海外工厂配套北美与全球电子客户。"),
    "001359": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.45), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.55)],
               "主业为新能源耐高温云母绝缘防护件，并切入特种低介电玻纤电子布产线，向AI高速覆铜板绝缘基材延伸。"),
    "688700": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.7), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.3)],
               "做AI高多层板与载板专用的垂直连续电镀VCP设备，装在PCB厂核心电镀深孔填铜工序，解决厚板高纵横比微孔均匀镀铜难题。"),
    "688813": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.6), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.4)],
               "做高端电解铜箔核心成套装备(阴极辊/生箔机)及钛电极，装在HVLP高频铜箔与锂电铜箔产线上，卡位高速PCB铜箔扩产核心设备。"),
    # === 1. ML_OVERSEAS_AI_COMPUTE :: L2_OAI_COOLING_POWER ===
    "002837": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.8), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.2)],
               "做AIDC数据中心全链条液冷散热(微通道冷板、CDU冷量分配单元、UQD快接头、Manifold分液器与冷却液)及储能温控，装在超算与海外GPU机柜解决千瓦级芯片风冷散不掉的散热瓶颈。"),
    "301018": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 1.0)],
               "做数据中心液冷CDU、液冷干冷器与工业特种精密空调，装在大型智算中心机房一次侧与二次侧冷源系统，负责把高密GPU机柜废热高效排到室外。"),
    "000811": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.65), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.35)],
               "做数据中心一次侧大冷量磁悬浮冷水机组、液冷换热系统与工业制冷压缩机，给超大规模AIDC园区提供底层冷源保障。"),
    "002536": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.55), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.45)],
               "依托车用电子水泵技术切入AIDC服务器液冷循环电子泵、温控阀与热管理模块，装在液冷CDU管路里驱动冷却液稳定循环防漏液。"),
    "300990": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.65), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.35)],
               "做数据中心液冷温控设备、储能液冷机组与数控机床精密温控设备，为算力机房、储能电站与半导体设备提供高精度液体恒温冷却。"),
    "688662": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.7), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.3)],
               "做半导体热电制冷器件Micro-TEC与温控模组，装在400G/800G/1.6T高速光模块激光芯片底部，靠帕尔贴效应做精准主动控温防止光波长漂移。"),
    "002126": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.55)],
               "主业为汽车热管理换热器，依托液冷冷板与热交换工艺切入AIDC数据中心液冷冷板、CDU换热芯体与储能液冷模块。"),
    "300731": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.3)],
               "做数据中心服务器液冷板、虹吸散热模组与高分子密封件，装在AI服务器GPU发热芯片表面及机柜管路接口实现导热与防漏。"),
    "003018": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.55), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_FURN_TEXTILE", 0.45)],
               "主业为塑料瓶盖包装，2025至2026年通过并购与定增切入AIDC液冷散热板及组件，液冷散热产品已贡献近四成营收。"),
    "301086": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.55)],
               "一边做消费电子精密功能件与散热模组，一边扩产AI服务器液冷散热板与微通道热管理组件。"),
    "300684": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.55)],
               "主业为智能手机与笔电合成石墨导热膜和VC均热板，并向海外AI服务器与光模块导热界面材料及液冷散热模组拓展。"),
    "002851": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.7), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.3)],
               "做海外AI服务器高功率机架式电源PSU、Power Shelf供电柜及BBU备电方案，已进入海外顶级GPU机柜电源供应链，解决单柜百千瓦级超高功率密度供电难题。"),
    "300870": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.75), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.25)],
               "专做AI服务器大功率开关电源PSU(3200W至5500W及以上)及浸没式液冷电源，装在海内外AI服务器电源槽内把高压交流转为板卡稳压直流电。"),
    "002364": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.75), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.25)],
               "做AIDC数据中心高压直流电源HVDC与800V直流供电系统(巴拿马电源)，装在大型智算中心配电室替代传统UPS，降低供电损耗并省去多层交直流变换占地。"),
    "300593": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.55), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.45)],
               "做高可靠特种电源及AI服务器二次/三次板载DC-DC供电模块与PSU电源，装在AI算力加速卡与军工通信设备内部做精准稳压供电。"),
    "002518": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.55), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.45)],
               "做数据中心不间断电源UPS、HVDC配电与储能变流器PCS，为大型智算机房提供主备电切换与防断电保护。"),
    "002335": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.5), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.5)],
               "一边提供数据中心UPS/HVDC高端电源与微模块机房设备，一边自建运营大型AIDC智算机房为大厂提供机柜托管。"),
    "688676": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.5), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.5)],
               "做干式变压器、移相变压器及固态变压器SST方案，直供海外AIDC数据中心配电变电站与新能源电网出海。"),
    "002922": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.55)],
               "做海外AIDC数据中心用移相/干式变压器、高频电感及光伏升压变，直接配套北美数据中心供电扩容与海外电网建设。"),
    "000338": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.65), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.35)],
               "主业为重卡发动机与凯傲物流装备，旗下博杜安大缸径高压共轨柴油发电机组供货AIDC数据中心备用电源，卡位海外大马力柴发紧缺缺口。"),
    "000880": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.55), ("ML_SHIPPING_LOGISTICS_EXPORT", "L2_SHP_SHIP_SEA", 0.45)],
               "主业为船用中高速柴油机，同步生产大功率数据中心备用柴油发电机组，为AIDC算力园区在电网停电瞬间提供兆瓦级保底电力。"),
    "002353": ([("ML_COAL_OIL_GAS", "L2_COG_OIL_GAS", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45)],
               "主业为北美电驱压裂油服装备，依托燃气轮机发电集成能力向北美AIDC算力数据中心自备燃气轮机分布式电源延伸。"),
    "301252": ([("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45)],
               "主业制冷换热零部件，同步切入数据中心液冷散热热交换器与机器人关节温控热管理结构件。"),
    "603112": ([("ML_HUMANOID_ROBOT", "L2_ROB_DATA_TEST_SENSOR", 0.45), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.3), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_HOME_APPL", 0.25)],
               "主业为家电压缩机铸件，拓展AIDC液冷散热精密铸件与机器人力传感器/核心铸造部件。"),
    "301626": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.5)],
               "做智能手机超薄均温板VC、热管以及向AI服务器/通信基站延伸的液冷导热散热组件，解决芯片局部高热流密度均热难题。"),
    "002245": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.6), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.4)],
               "主业为高倍率圆柱锂电池供工具与两轮车，2025至2026年切入海外AI服务器机柜BBU后备电池电芯供应，满足毫秒级掉电瞬时高倍率放电。"),
    # === 1. ML_OVERSEAS_AI_COMPUTE :: L2_OAI_SERVER_TEST ===
    "601138": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.7), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.3)],
               "全球AI服务器整机与GPU计算托盘/液冷整机柜核心代工龙头，在海外AI集群承担GB200/GB300整机柜组装、高速交换机代工，另兼顾果链手机金属中框机构件。"),
    "688661": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.7), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.3)],
               "做海外旗舰AI GPU芯片成品测试FT探针、测试插座Socket及MEMS微机电精微屏蔽罩，装在芯片封测终端检测机台确保大算力芯片出厂零缺陷。"),
    "688809": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.6), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.4)],
               "专做高端半导体晶圆测试用2D/3D MEMS探针卡及晶圆测试板，装在晶圆出厂前CP测试环节接触微米级芯片焊盘，卡位AI算力与存储芯片国产高端探针卡突破。"),
    "301348": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.4), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.6)],
               "做半导体分立器件与集成电路封测及先进封装产线拓展，面向通信电源、消费电子与算力外围芯片提供封装测试代工。"),
    # === 2. ML_DOMESTIC_AI_HUAWEI :: L2_DA_CHIP_ASCEND ===
    "688256": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0)],
               "做国产云端AI训练与推理芯片及加速卡(思元系列)，装在国内互联网大厂与智算中心AI服务器里直接替代海外高端GPU，是国产自主算力芯片总龙头。"),
    "688041": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0)],
               "做x86架构国产服务器CPU与类CUDA生态国产AI加速卡DCU(深算系列)，装在政务金融运营商服务器与国产超节点里，解决国产通用计算与大模型训练推理双替代。"),
    "688795": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0)],
               "做自研MUSA全功能国产GPGPU芯片与夸娥千卡/万卡智算集群板卡，同时支持AI大模型训练推理与图形渲染，是国产全功能GPU科创板核心龙头。"),
    "688801": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0)],
               "做云端AI训练与推理专用加速卡及算力模组，深度适配国内头部互联网大厂大模型推理与训练场景，提供高性价比国产云端AI算力替代。"),
    "688802": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0)],
               "做训推一体国产高性能GPGPU芯片与加速卡(曦云/曦思系列)，兼容主流GPU软件生态，装在国内智算中心服务器中承接大模型训练推理算力国产替代。"),
    "688521": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.35)],
               "做芯片定制一站式设计服务(ASIC)与GPU/NPU/VPU等半导体核心IP授权，帮国内外互联网云厂和端侧AI厂商从架构到流片快速造出专用AI算力芯片。"),
    "688702": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0)],
               "专做国产商用高带宽以太网交换芯片(Arctic等高端系列)，装在国产智算中心高速交换机最核心转发位置，解决万卡集群网络交换芯片被海外大厂垄断的卡脖子问题。"),
    "688629": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.7), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.3)],
               "做112G/224G高速背板连接器与高速线模组，深度配套华为昇腾超节点机柜内部卡间高密高速互联，同时做防务特种连接器。"),
    "688141": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.5), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.5)],
               "做多相控制器与DrMOS大电流服务器供电模拟芯片，装在国产AI算力卡和华为昇腾主板核心芯片旁，解决大算力芯片瞬时几百安培低压大电流精准供电难题。"),
    "603019": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.65), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.35)],
               "既是海光生态核心整机厂商(推出国产超节点与全国产超集群)，旗下曙光数创又领跑浸没式相变液冷散热，卡位国产高端算力整机与液冷机房双主线。"),
    "000977": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.45)],
               "国内AI服务器整机出货龙头，生产多款液冷AI训练推理整机柜，同时承接国内互联网大厂国产芯片服务器与通用算力集群交付。"),
    "000938": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.4)],
               "旗下新华三做国产高速AI交换机、算力服务器与DeepSeek政企智算一体机，装在国内运营商、政务与大企业智算网络和数据中心核心层。"),
    "000063": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.6), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.4)],
               "自研国产交换芯片、DPU与全栈智算服务器及液冷机柜，兼做电信基站与骨干光传输设备，是国内算力网络基础设施双核心巨头。"),
    "000034": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.4)],
               "做华为昇腾与鲲鹏整机服务器(神州鲲泰)及DeepSeek企业私有化一体机，把昇腾算力卡集成进整机并交付运营商、金融和政企客户。"),
    "002261": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.45)],
               "做华为昇腾/鲲鹏兆瀚品牌AI服务器整机，同时旗下开鸿智谷深耕开源鸿蒙行业发行版，是华为昇腾整机加鸿蒙生态双核心伙伴。"),
    "600498": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.45)],
               "旗下长江计算做华为昇腾与鲲鹏AI服务器整机中标运营商大单，同时主业为骨干光传输系统、特种光纤光缆与海洋光通信网络。"),
    "000066": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.45)],
               "参股国产飞腾CPU并生产自主安全信创整机、AI算力服务器及高功率服务器电源，深度服务党政军与央国企自主可控替代。"),
    "300474": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.6), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.4)],
               "做自研景宏/JM系列国产图形显控GPU与推理计算卡，主供军工显控、党政信创图形工作站并向行业AI推理计算卡延伸。"),
    "688047": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.6), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.4)],
               "做完全自主指令集LoongArch架构国产桌面与服务器CPU芯片，装在党政信创电脑与工控服务器中，走最彻底的底层指令集自主路线。"),
    "002290": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_HOME_APPL", 0.45)],
               "主业为家电金属复合材料，通过参股与布局AI算力芯片及系统集成切入国产算力生态映射。"),
    "002180": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.65), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.35)],
               "做自主安全信创打印机(奔图)及极海微国产工业/车规MCU与打印主控芯片，卡位党政信创办公外设自主可控核心。"),
    # === 2. ML_DOMESTIC_AI_HUAWEI :: L2_DA_IDC_LEASING ===
    "301396": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 1.0)],
               "做AI智算集群建设与算力租赁服务，算力服务已占总营收九成以上，直接采购高性能GPU服务器组网并按卡时租给国内头部大模型与互联网大厂。"),
    "300857": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 0.45)],
               "一边做企业级数据存储与服务器再制造，一边大规模采购高性能GPU服务器做AI算力租赁与云端算力运营，是算租加存储双线活跃核心。"),
    "603629": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.75), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_HOME_APPL", 0.25)],
               "主业原为电视精密金属冲压件，通过控股世纪利通在海内外建万卡级AI算力租赁集群，算力服务收入占比已超六成。"),
    "002929": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.7), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.3)],
               "依托全国通信与能源网络运维底座，在广西南宁与全国建设五象云谷等大型AIDC智算中心，面向东盟与国内大厂提供算力租赁与Token推理运维。"),
    "300209": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.7), ("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION", 0.3)],
               "一边运营跨境电商平台，一边切入AI算力服务器销售与算力租赁服务，服务器及算力业务已成为重要增长线。"),
    "001339": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.45)],
               "做AI智算服务器、工控边缘计算终端及算力租赁运维业务，智算业务占总营收超三成，同时推进国产算力与开源鸿蒙工业终端。"),
    "300911": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_HOME_APPL", 0.45)],
               "主业为集成灶厨电，通过子公司甘肃亿算与算力合作项目跨界布局庆阳东数西算节点AI算力租赁业务。"),
    "600162": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_PROP_DEBT", 0.45)],
               "主业为商贸物流园区运营，通过子公司香江科技承建并运营大型算力数据中心机房及配电设备，成为算力租赁与AIDC延伸标的。"),
    "300442": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 1.0)],
               "国内超大规模液冷AIDC数据中心园区龙头，AIDC智算业务占比已超一半，在廊坊、长三角、大湾区直接给头部互联网云厂交付高功率整栋智算机房。"),
    "603881": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 1.0)],
               "纯正批发型大型数据中心IDC与AIDC运营商，深度绑定国内头部云大厂，按大客户定制高功率液冷机柜并提供十余年长约稳定电力制冷托管。"),
    "300383": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 1.0)],
               "在京津冀、长三角等一线枢纽运营大型IDC/AIDC数据中心并运营AWS北京区域云服务，加速向高功率液冷智算中心升级。"),
    "688158": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.65), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.35)],
               "中立第三方公有云与智算中心服务商，在内蒙古乌兰察布与上海青浦建大型AIDC机房提供GPU算力租赁与DeepSeek云端推理API服务。"),
    "300017": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.45)],
               "做全球CDN边缘分发网络、边缘AI推理节点、零信任安全与浸没式液冷方案，承接AI大模型应用爆发后的低时延边缘推理与流量调度需求。"),
    "600589": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 1.0)],
               "通过重组完成向纯数据中心IDC与AIDC算力中心运营商转型，在张北等环京核心节点建设大型高密智算机房并持续爬坡上架。"),
    "605289": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.65), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT", 0.35)],
               "主业原为城市景观照明，2025至2026年通过切入算力基础设施建设与算力服务，算力板块收入已超总营收四成成为第一大业务。"),
    "600673": ([("ML_CHEMICAL_MATERIALS", "L2_CHM_FLUORINE_AGRI", 0.45), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.35), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.2)],
               "主业含电子铝箔与三代制冷剂氟化工，2025至2026年大举加码AIDC数据中心资产、液冷冷板氟化液及超级电容，横跨化工涨价与AI算力液冷。"),
    "300657": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.45)],
               "一边做消费电子柔性线路板FPC，一边通过旗下燧弘华创在庆阳、上海等地部署国产及通用AI算力服务器与算力租赁集群。"),
    "300166": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.45)],
               "做运营商大数据软件平台、工业互联网及内蒙古和林格尔等大型智算数据中心IDC机房与算力租赁业务。"),
    # === 2. ML_DOMESTIC_AI_HUAWEI :: L2_DA_HARMONY_XINCHUANG_DATA ===
    "300339": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.4)],
               "开源鸿蒙OpenHarmony与欧拉openEuler核心共建厂商，做金融与工业鸿蒙发行版操作系统及DeepSeek行业私有化部署。"),
    "301236": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.5), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.5)],
               "并购同方计算机后同时掌握鲲鹏/昇腾智算服务器整机、鸿蒙生态软件开发、欧拉系统与企业AI智能体集成。"),
    "688692": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 1.0)],
               "国产自主原创关系型数据库绝对龙头，装在党政、金融、电力与能源央企核心交易系统中替代Oracle等海外数据库，解决底层数据安全卡脖子问题。"),
    "603138": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 1.0)],
               "基于华为openGauss开源内核做商用国产数据库Vastbase，深度配套华为鲲鹏与昇腾信创生态，主攻央国企与金融数据库替换。"),
    "600536": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 1.0)],
               "中国电子CEC旗下软件国家队，控股麒麟软件(银河麒麟国产操作系统)并参股达梦数据，卡位党政军及关键行业桌面与服务器操作系统替换。"),
    "688111": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.6), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.4)],
               "做WPS办公软件与WPS AI智能办公助手，同时是党政与央国企信创办公软件绝对龙头，直接把大模型写作排版与知识库嵌入亿级办公入口。"),
    "300454": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.5), ("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.5)],
               "做超融合云计算与企业网络安全设备，率先把安全GPT与DeepSeek私有化推理一体机推向政企客户，解决企业本地跑大模型的数据泄露难题。"),
    "002230": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.45)],
               "基于华为昇腾全国产算力底座训练星火大模型，落地AI学习机、智慧教育、医疗与政企办公语音大模型应用。"),
    "688258": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.65), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.35)],
               "一边做AI编程开发工具AI IDE(收入占比已超五成)，一边做国产芯片与华为鲲鹏服务器底层BIOS与BMC核心固件。"),
    "603383": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.5), ("ML_BROKER_INSURANCE_FINTECH", "L2_FIN_FINTECH", 0.5)],
               "做券商新一代全内存高速核心交易系统A5与自研灵动平台，承接金融行业信创底层核心交易系统国产替换。"),
    "300598": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.3)],
               "参股统信软件(统信UOS国产操作系统)并开发鸿蒙与智能汽车座舱软件，覆盖信创桌面替换与车机软件开发。"),
    "002368": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 1.0)],
               "中国电科旗下信创总包与数据库国家队，旗下人大金仓数据库是党政与央国企核心数据库国产替代主力。"),
    "688787": ([("ML_HUMANOID_ROBOT", "L2_ROB_DATA_TEST_SENSOR", 0.7), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.3)],
               "做多模态AI与具身智能物理世界数据采集与清洗加工，为海内外大模型和机器人本体厂提供语音、视觉及Ego第一视角高质量训练数据集。"),
    # === 3. ML_DEEPSEEK_AI_APP :: L2_DS_DEPLOY_ECO ===
    "000818": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.7), ("ML_CHEMICAL_MATERIALS", "L2_CHM_BASIC_FIBER", 0.3)],
               "2025年DeepSeek第一波算力核心龙头，依托子公司超擎数智开展AI算力租赁、GPU集群与高速光模块业务，叠加氯碱化工基本盘；与机器人无关。"),
    "600126": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.7), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.3)],
               "传统主业为钢铁制造，凭借浙江国资背景运营浙江云计算与杭钢云计算大型数据中心，深度对接阿里云算力与DeepSeek本地化部署生态。"),
    "002432": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.55), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.45)],
               "主业为家用血压血糖医疗器械，通过九安香港出资间接投资DeepSeek并参股月之暗面，成为A股稀缺的DeepSeek股权映射核心标的。"),
    "300766": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.75), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.25)],
               "2025年DeepSeek第一波总龙头，主营移动互联网开发者数据智能SDK与可信数据空间，市场围绕其同源幻方背景与DeepSeek数据接入生态交易。"),
    "600410": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.5), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.5)],
               "做政企IT系统集成、DeepSeek大模型私有化部署适配与华为昇腾国产算力整机集成，兼顾DeepSeek应用落地与昇腾生态双主线；无机器人业务。"),
    "002195": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.55), ("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.45)],
               "自研Yan架构非Transformer端侧大模型并推进与智能驾驶及非侵入式脑机接口结合，具备活跃AI大模型与脑机双主题辨识度。"),
    "688228": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.6), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.4)],
               "做政务与媒体AI大模型一体机(开悟大模型)、DeepSeek私有化部署及内容风控审核软件，服务党政机关和大型国企大模型落地。"),
    "300229": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.55), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.45)],
               "拥有海量中文新闻政务开源语料库，做拓天行业大模型、开源情报检索与DeepSeek政务金融知识库落地应用。"),
    "300496": ([("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.4), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.35), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.25)],
               "做智能座舱操作系统、AI PC/AI手机端侧大模型操作系统中间件与滴水OS，帮高通等芯片厂把DeepSeek等大模型装进车机和端侧设备。"),
    # === 3. ML_DEEPSEEK_AI_APP :: L2_DS_AGENT_SAAS ===
    "688777": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.5), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.5)],
               "流程工业DCS控制系统龙头，推出TPT时间序列工业大模型与工业AI Agent，装在化工石化电厂中控室实现全厂工艺自主优化与安全巡检。"),
    "301269": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.45), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.55)],
               "国产芯片设计EDA全流程工具龙头，覆盖模拟/数字/平板/存储电路设计仿真并融入AI辅助布线优化，解决芯片设计软件被海外三巨头卡脖子难题。"),
    "300378": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.55), ("ML_HUMANOID_ROBOT", "L2_ROB_DATA_TEST_SENSOR", 0.45)],
               "做制造业ERP与工业AI Agent(雅典娜平台)，同时借工业场景数据沉淀映射到具身智能训练数据紧缺逻辑。"),
    "300170": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 1.0)],
               "做大企业ERP实施、企业级AI Agent中台(得灵平台)与财务供应链智能体，帮制造与消费大客户把大模型直接接入ERP工作流。"),
    "600756": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.45)],
               "做数字政府政务云、电子政务软件与AI政务大模型应用，具备高辨识度信创与AI软件弹性特征。"),
    "603859": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.6), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.4)],
               "做高端制造业工业研发软件与AI Agent(乐造平台)，深度绑定央企军工与重工客户推动研发设计与工艺仿真智能化。"),
    "603171": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 1.0)],
               "做企业财税SaaS与税务数字化系统，上线财税垂直AI Agent(犀友)自动处理中小微企业记账报税与税务合规风控。"),
    "688507": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.55), ("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.45)],
               "做纯自研物理场CAE工业仿真软件与物理AI仿真引擎，装在航空航天、汽车与机器人研发端替代海外CAE做流体力学结构仿真。"),
    "300840": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.5), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_FURN_TEXTILE", 0.5)],
               "主业为C2M定制服装柔性制造，把多年工厂数字化经验封装为企业级AI智能体平台与开源硬件合作方案向外输出。"),
    "600588": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.6), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.4)],
               "国内大型央国企ERP云平台BIP龙头，推进YonGPT企业大模型与数智员工AI Agent替换海外SAP/Oracle企业管理软件。"),
    "300687": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 1.0)],
               "做智能制造MES软件、企业ERP实施与华为云/盘古工业AI Agent落地，服务泛半导体、PCB与家电制造工厂智能化排产质检。"),
    "300624": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.55), ("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.45)],
               "做出海视频剪辑软件Filmora、绘图工具与天幕音视频多媒体大模型，把AI文生视频与自动剪辑直接卖给全球个人创作者。"),
    "688088": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.5)],
               "做智能手机影像AI视觉算法、AI眼镜端侧视觉防抖识别算法及AI商拍电商视觉生成平台，把计算机视觉大模型装进手机与穿戴硬件。"),
    "002410": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.65), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT", 0.35)],
               "建筑工程造价与施工BIM工业软件龙头，推出建筑行业AI大模型自动识图算量与工程设计辅助。"),
    "300033": ([("ML_BROKER_INSURANCE_FINTECH", "L2_FIN_FINTECH", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.4)],
               "互联网金融行情交易软件与问财AI投顾龙头，自研问财HithinkGPT金融大模型服务数千万个人投资者与机构投研。"),
    # === 3. ML_DEEPSEEK_AI_APP :: L2_DS_MEDIA_GAME_EDU ===
    "300418": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.4)],
               "布局天工大模型、AI音乐、AI短剧、AI搜索与海外浏览器Opera，并控股艾捷科芯切入AI算力芯片，是A股最纯的C端AI多模态应用大票之一。"),
    "300413": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.65), ("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION", 0.35)],
               "芒果TV长视频与自制综艺剧集龙头，上线芒果大模型赋能AI短剧生成、智能剪辑与互动内容，是传媒AI应用机构中军。"),
    "300364": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "拥有海量正版网文IP语料库，一边运营海外头部短剧平台ReelShort与AI漫剧生成，一边向大模型厂商提供合规中文语料授权。"),
    "002517": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "做传奇奇迹等复古品类精品手游与自研形意AI游戏开发大模型，推进AI自动生成游戏地图美术与AI陪伴社交应用。"),
    "301171": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "做出海数字广告智能投放平台，推出KreadoAI与AI Agent自动生成多语种广告视频素材并跨海外大平台程序化投放，承接AI营销出海红利。"),
    "300058": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "国内最大出海与本土营销代理集团，全面推行BlueAI营销大模型自动生成创意文案视频并提升海外大媒体程序化买量效率。"),
    "603533": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "拥有海量数字阅读网文版权，发力国内与海外真人短剧、AI漫剧转化与多模态AI阅读助手。"),
    "002558": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "做征途与太空杀等爆款网络游戏，率先在太空杀等玩法中把大模型AI智能体植入真实玩家对局并推进AI原生存档玩法。"),
    "002602": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.65), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.35)],
               "旗下点点互动凭无尽冬日登顶出海手游收入前列并广泛使用AI降本增效，另布局上海与深圳大型智算数据中心IDC业务。"),
    "300182": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "手握超十万小时影视剧新媒体版权库，既做影视版权分销与微短剧，又通过ChatPV向多模态视频大模型提供高清正版视频训练语料。"),
    "300133": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "国内头部影视剧制作与出海版权龙头，自研有风影视行业大模型覆盖剧本评估、AI生成短剧与影视算力语料变现。"),
    "603444": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "做问道、一念逍遥等长线精品自研手游，探索AI生成游戏美术原画、智能NPC与小游戏出海。"),
    "603598": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "做内容营销、社媒达人投放与AI短视频创意生成，深度对接字节豆包、快手可灵等视频大模型生态服务品牌广告主。"),
    "002624": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "做诛仙、异环等跨端大型游戏及影视制作，运用AI技术做游戏场景资产生成、智能NPC交互与电竞赛事运营。"),
    "601595": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.65), ("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION", 0.35)],
               "手握上美影经典国漫大IP(大闹天宫/葫芦兄弟/黑猫警长)，推进IP商业化谷子衍生品并与AI视频/AI玩具大模型深度结合。"),
    "300781": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "做品牌整合营销并自研InsightGPT营销大模型，支持广告文案、海报与多模态短剧视频自动生成并出海变现。"),
    "301313": ([("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.7), ("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.3)],
               "做3D数字孪生引擎、物理空间仿真资产库与AI文博数字人展示，同时服务具身智能3D虚拟仿真训练与文旅AI应用。"),
    "300949": ([("ML_HUMANOID_ROBOT", "L2_ROB_DATA_TEST_SENSOR", 0.85), ("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.15)],
               "做物理AI稀缺的海外第一视角高质量真机数据采集与3D空间模型奥创引擎，同时具备AI数字创意与文旅主业底盘。"),
    "300253": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.4)],
               "做医院核心HIS信息化系统与WiNGPT医疗大模型，把DeepSeek等大模型嵌入医院病历生成、辅助诊疗与影像质控工作流。"),
    # === 4. ML_SEMI_EQUIP_MAT_PACK :: L2_SEMI_EQUIP ===
    "002371": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国产半导体前道平台设备总龙头，覆盖刻蚀、薄膜沉积PVD/CVD、炉管氧化扩散、清洗与离子注入全线机台，装在晶圆厂无尘室核心制程线。"),
    "688012": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国产半导体介质刻蚀与导体刻蚀设备核心龙头，并拓展LPCVD/ALD薄膜沉积与MOCVD，用等离子体在纳米级硅片上精准雕刻电路沟槽。"),
    "688072": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国产半导体薄膜沉积PECVD/ALD/SACVD及3D晶圆混合键合设备核心龙头，装在先进逻辑与HBM存储晶圆厂给芯片镀微纳米绝缘导电薄膜并做三维堆叠键合。"),
    "688082": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国产半导体单片清洗、电镀ECP、立式炉管及先进封装涂胶显影设备龙头，负责在晶圆每道工艺前后去除微纳米颗粒残留防芯片短路报废。"),
    "688361": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国产半导体前道光学量检测设备总龙头，覆盖无图形/明暗场缺陷检测、套刻精度测量与三维形貌量测，充当晶圆厂良率把关眼睛打破海外垄断。"),
    "688200": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "做模拟/数模混合/SoC半导体自动化测试机ATE(STS8200/8300/8600)，装在芯片封测厂终端对出厂芯片做电性能高速筛选。"),
    "300604": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "做半导体数字/模拟测试机、分选机、探针台与AOI光学检测设备，打通SoC大算力芯片国产高端数字测试机核心突破。"),
    "688037": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国内唯一量产前道涂胶显影机Track(紧挨光刻机联机作业)及单片物理化学清洗设备的龙头，并布局临时键合/解键合先进封装机台。"),
    "688120": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国产半导体化学机械抛光CMP设备绝对龙头，同步拓展晶圆减薄机与离子注入机，把每层镀膜刻蚀后凹凸不平的晶圆表面磨平到原子级平整度。"),
    "688147": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.65), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.35)],
               "专精原子层沉积ALD与CVD薄膜设备，把单原子层厚度精控技术从光伏高效电池延伸至国产先进逻辑与DRAM/3D NAND半导体晶圆厂。"),
    "688729": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "拥有全球领先的干法去胶设备、快速热处理RTP退火设备与干法刻蚀机台，服务全球及国内头部晶圆厂先进制程光刻胶灰化去除与激活退火。"),
    "688596": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.65), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.35)],
               "做晶圆厂高纯工艺介质供应系统(气体化学品超高纯输送管路阀门)、电子特气及半导体设备核心零部件GasBox气柜，保障晶圆车间零污染供气供液。"),
    "603690": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "做半导体单片与槽式湿法清洗设备以及晶圆厂高纯工艺系统集成，服务国产成熟与特色工艺晶圆产线扩建。"),
    "300567": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.35)],
               "一边是OLED面板光学检测设备龙头，一边通过上海精测攻克半导体前道膜厚量测、电子束检测与存储老化测试机。"),
    "688627": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.65), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 0.35)],
               "专攻国产存储芯片DRAM/HBM老化测试、晶圆测试机与探针卡设备，精准卡位长鑫等国产存储扩产核心测试装备瓶颈，同时做新型显示检测。"),
    "301629": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "国内晶圆探针台与晶粒探针台细分龙头，装在晶圆出厂前电性检测环节实现晶圆自动上下料与微米级精准扎针定位。"),
    "688409": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "做半导体刻蚀/薄膜/光刻机内部的超高精密金属工艺腔体、内衬、匀气盘与气路模组，是国内外前道晶圆设备巨头核心精密机械零部件供应商。"),
    "301611": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "做半导体设备腔体内部先进陶瓷加热器、静电卡盘ESC与高纯氧化铝/氮化铝陶瓷结构件，装在薄膜沉积与刻蚀腔内耐受强腐蚀等离子体与精准控温。"),
    "688785": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "专做半导体刻蚀与薄膜沉积设备最卡脖子的国产射频电源与阻抗匹配器，为晶圆工艺腔激发高稳定可控等离子体打破美系垄断。"),
    "688797": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "做半导体刻蚀腔体内部硅电极、石英环、碳化硅零部件等高消耗易损件及熔射涂层翻新服务，随国内晶圆厂稼动率提升持续消耗复购。"),
    "688502": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.75), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.25)],
               "做工业级超高精度光学镜头与棱镜系统，装在国产半导体光刻机曝光照明光学、晶圆前道量检测机台以及高端光通信检测设备核心光路中。"),
    "300820": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.55), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.45)],
               "做精密工业特种电源，把光伏多晶硅电源技术升级为半导体刻蚀/沉积专用射频电源与直流电源，配套国产头部半导体设备厂。"),
    "600641": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.5), ("ML_RAREEARTH_MINOR_METAL", "L2_RE_MINOR_STRAT", 0.5)],
               "控股凯世通做国产低能大束流与高能半导体离子注入机，同时并表全球领先的稀散金属铋材料业务并切入SOFC金属连接体。"),
    "600895": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.6), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_PROP_DEBT", 0.4)],
               "上海张江集成电路产业园运营与创投平台，因参股上海微电子等核心光刻机与芯片独角兽成为光刻机主线高辨识度映射标的。"),
    "301392": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.45)],
               "做PVD真空镀膜专用设备，从消费电子与光学镀膜向半导体先进封装TGV玻璃通孔微孔金属化镀膜设备延伸。"),
    # === 4. ML_SEMI_EQUIP_MAT_PACK :: L2_SEMI_MATERIALS ===
    "688019": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "国产半导体化学机械抛光液CMP浆料与功能性湿电子化学品龙头，装在晶圆厂平坦化抛光工序中，按铜/钨/介质等不同膜层定制纳米磨料配方。"),
    "300054": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.75), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.25)],
               "做国产CMP抛光垫(国内市占领先)、抛光液清洗液、高端KrF/ArF光刻胶、先进封装PSPI光敏聚酰亚胺与OLED柔性PI浆料。"),
    "300346": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "做半导体前驱体MO源、三氟化氮/六氟化硫等电子特气及ArF高端光刻胶，直供国产先进逻辑与存储晶圆厂光刻与薄膜沉积耗材。"),
    "603650": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.65), ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT", 0.35)],
               "通过北京科华做国产半导体KrF/i线/ArF光刻胶与面板光刻胶，并做特种酚醛橡胶助剂，是国产晶圆厂光刻胶核心供应商。"),
    "300655": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.7), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.3)],
               "做半导体G5超高纯双氧水/硫酸/氨水等湿电子化学品与i线/KrF光刻胶，另供锂电粘结剂NMP，服务国产晶圆厂清洗与光刻环节。"),
    "300576": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.6), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.4)],
               "做PCB阻焊与干膜光刻胶、显示光刻胶及半导体光刻胶，同时服务AI高阶PCB曝光和泛半导体微纳图形转移。"),
    "688727": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "专攻12英寸晶圆厂用高端光刻材料(SOC/BARC/KrF/ArF光刻胶)与前驱体材料，卡位国内先进逻辑与存储晶圆厂光刻耗材国产替代。"),
    "688720": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "做半导体先进封装用高纯电镀液及添加剂、光刻胶配套试剂与正性光刻胶，装在Bumping凸块电镀与RDL重布线先进封装工序。"),
    "688545": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "国产电子级磷酸绝对龙头并拓展电子级硫酸、蚀刻液与清洗液，直供中芯、长鑫、台积电等晶圆厂湿法蚀刻与清洗产线。"),
    "603078": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.7), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.3)],
               "做G4/G5级超高纯湿电子化学品(显影液、蚀刻液、剥离液)，用于半导体晶圆与高端OLED面板光刻显影清洗。"),
    "002409": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.7), ("ML_SHIPPING_LOGISTICS_EXPORT", "L2_SHP_SHIP_SEA", 0.3)],
               "做半导体薄膜沉积高K前驱体材料(供货海内外DRAM/HBM巨头)、电子特气、球形硅微粉及LNG船用保温绝热板材。"),
    "300666": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.6), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.4)],
               "国产超高纯金属溅射靶材(钽/铜/铝/钛靶)绝对龙头并放量半导体设备精密零部件，装在PVD镀膜机台给晶圆镀纳米级金属导线。"),
    "688126": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "国产12英寸大硅片(300mm抛光片/外延片)及SOI硅片领军企业，为国内先进逻辑与存储晶圆厂提供最底层的单晶硅晶圆基板。"),
    "688783": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "国内12英寸电子级大硅片核心巨头(月产能向百万片级迈进)，覆盖测试片、抛光片与外延片，直供国内头部晶圆与存储制造大厂。"),
    "688432": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "做刻蚀机台用大直径单晶硅部件原料与8英寸/12英寸半导体硅抛光片，直接配套半导体刻蚀腔体硅环和晶圆制造。"),
    "605358": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.55), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.45)],
               "做6/8/12英寸半导体硅外延片、抛光片、功率肖特基二极管及射频化合物代工，横跨上游硅片材料与功率射频制造。"),
    "688106": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.65), ("ML_CHEMICAL_MATERIALS", "L2_CHM_BASIC_FIBER", 0.35)],
               "做半导体电子大宗气体现场制气与超纯氨、氧化亚氮、硅烷等电子特气，为晶圆厂与面板厂提供高纯气源与管网运营。"),
    "688268": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "做准分子激光光刻气(获ASML等认证)、氟碳类刻蚀气与高纯电子特气，覆盖国内绝大多数12英寸晶圆制造产线。"),
    "688146": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "全球三氟化氮与六氟化钨电子特气龙头，直供海内外逻辑与存储晶圆厂做CVD腔体清洗与钨金属互连沉积。"),
    "688401": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.35)],
               "做高精度石英掩膜版(光罩)，覆盖OLED大世代面板掩膜版并快速向半导体中高端制程及先进封装掩膜版突破。"),
    "688138": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.4)],
               "做平板显示掩膜版及半导体晶圆与先进封装石英掩膜版，充当光刻机曝光时的微米/纳米级电路底片。"),
    "688721": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "专注半导体第三方独立石英掩膜版(光罩)研发制造，推进更高制程节点国产光罩替代，直接服务特色工艺与功率/模拟晶圆厂。"),
    "688300": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.45)],
               "做Low-alpha低放射性球形硅微粉与球形氧化铝，一边填进HBM高带宽存储颗粒塑封料防软错误，一边填进M8/M9高速覆铜板降热膨胀与介电损耗。"),
    "688535": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "做半导体环氧塑封料EMC及面向HBM/CoWoS先进封装的颗粒状环氧塑封料GMC与液态塑封料LMC，保护高端算力与存储芯片防潮抗热冲击。"),
    "688234": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.6), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.4)],
               "国产导电型与半绝缘型8英寸/12英寸碳化硅SiC衬底龙头，既供新能源车SiC主驱功率芯片，又向AR眼镜高折射率SiC光波导镜片与AI散热衬底拓展。"),
    # === 4. ML_SEMI_EQUIP_MAT_PACK :: L2_SEMI_FOUNDRY_PACK ===
    "688981": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "中国内地规模最大、制程最先进的集成电路晶圆代工总龙头，承担国产高端AI算力芯片、手机SoC、CIS与BCD模拟芯片本土制造中军角色。"),
    "688347": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "国产特色工艺晶圆代工龙头，聚焦12英寸与8英寸嵌入式非易失存储、功率器件、模拟电源管理与逻辑射频晶圆代工。"),
    "688469": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.55), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.45)],
               "做车规IGBT/SiC MOSFET、模拟BCD高压芯片与MEMS传感器特色工艺晶圆代工，并向AI服务器电源与机器人传感器芯片代工延伸。"),
    "600584": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "国内最大集成电路封测龙头，布局XDFOI 2.5D/3D Chiplet异构先进封装、汽车电子与收购晟碟切入高端存储封测。"),
    "002156": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "全球领先芯片封测大厂，深度绑定海外大算力CPU/GPU巨头提供大尺寸FCBGA/Chiplet先进封测，同时承接国产AI算力芯片封测。"),
    "002185": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "国内头部半导体封测大厂，具备TSV硅通孔、Fan-Out扇出型、2.5D/3D先进封装与存储芯片封测能力。"),
    "688820": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "国内稀缺的中段硅片加工(Bumping/CP)与2.5D/3D芯粒多芯片集成先进封装龙头(对标台积电CoWoS)，把多颗国产AI算力芯粒与HBM高密互连封装在同一基板。"),
    "688362": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "聚焦高密度中高端先进封装(SiP系统级封装、高密倒装Flip-Chip、Bumping与Fan-Out)，深度切入AIoT、端侧SoC与国产算力芯片封测。"),
    "688403": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.7), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.3)],
               "专注显示驱动芯片DDIC金凸块制造(Gold Bumping)与COG/COF先进封测，并布局适配下一代AI端侧的新型先进封装平台。"),
    "688757": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "充当芯片产业链医院的第三方独立半导体失效分析FA与材料分析MA实验室，用透射电镜等尖端仪器帮先进制程与AI芯片找纳米级良率缺陷根因。"),
    "300480": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.65), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.35)],
               "通过并购海外资产掌握半导体晶圆划片机、减薄机核心空气主轴与刀片耗材，装在先进封装后道切割减薄工序。"),
    "688392": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.45)],
               "一边做锂电极耳超声波焊接设备，一边突破半导体先进封装用超声波端子焊接机、键合机与晶圆超声波扫描显微镜SAT检测设备。"),
    "002077": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "旗下苏州科阳专攻CIS图像传感器与滤波器TSV晶圆级先进封装，另控股上海旻艾做高端集成电路测试。"),
    "688216": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "做集成电路封装测试及高密度QFN/FC先进封装，服务存储、端侧IoT与模拟电源芯片设计厂商。"),
    # === 5. ML_MEMORY_DOMESTIC_IC :: L2_IC_MEMORY ===
    "688825": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "国产通用DRAM内存晶圆制造绝对龙头，量产LPDDR4X/5/5X移动内存与DDR4/5服务器内存并推进4F2新架构及HBM堆叠，扛起国内内存自主供给大旗。"),
    "603986": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 0.7), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.3)],
               "国产NOR Flash闪存、利基DRAM与定制超高带宽端侧存储龙头，同时是国内32位MCU通用微控制器龙头。"),
    "688008": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "全球DDR5服务器内存接口芯片(RCD/MDB)与配套芯片龙头，并推出PCIe Retimer、MRCD与CXL内存扩展控制器MXC，装在每条AI服务器高速内存条核心解决信号衰减。"),
    "001309": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "做自研主控芯片叠加企业级SSD固态硬盘、嵌入式存储与内存条模组，深度卡位AI服务器企业级大容量存储与存储涨价周期高弹性放量。"),
    "688525": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "兼具存储模组研发与先进存储封测一体化能力，为AI手机、AI眼镜超小尺寸ePOP穿戴存储与AI服务器供应SSD和内存模组；非机器人主线。"),
    "301308": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "国内规模领先的半导体存储品牌与企业级存储模组龙头，自研主控芯片并推出企业级eSSD/RDIMM供货国内互联网云厂与运营商AI服务器。"),
    "300475": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "国内核心高端存储芯片分销商(深度代理海外HBM与企业级DRAM/NAND)，同时合资打造海普存储切入国产企业级SSD与DDR5内存条模组。"),
    "688766": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "专注超低功耗NOR Flash与EEPROM非易失存储芯片及MCU，广泛装在AI耳机/眼镜、光模块参数存储与消费电子主板；非机器人主线。"),
    "688123": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "与澜起联合做DDR5内存条必备的SPD集线器芯片，同时是手机摄像头音圈马达驱动与汽车级EEPROM龙头，每根DDR5服务器内存条刚需一颗SPD。"),
    "688110": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 0.75), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.25)],
               "主业做SLC NAND与NOR Flash利基存储芯片，并通过战略投资砺算科技延伸布局国产自研GPU芯片生态。"),
    "300223": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.3)],
               "旗下ISSI做全球领先的车规级SRAM/DRAM与Flash存储芯片，同时做自研低功耗安防与端侧AI视觉计算芯片。"),
    "688449": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "国产SSD固态硬盘主控芯片核心龙头(消费级与企业级PCIe5.0主控)，充当固态硬盘的大脑负责闪存颗粒高速读写调度、纠错与磨损均衡。"),
    "301666": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 1.0)],
               "专注企业级高性能PCIe 5.0 NVMe SSD固态硬盘与自研主控固件，装在AI数据中心训练存储节点解决海量多模态数据高吞吐读写瓶颈。"),
    "688416": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 0.7), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.3)],
               "做NOR Flash存储芯片、MCU及基于NOR Flash的存算一体AI端侧推理芯片，探索低功耗穿戴与语音端侧存内计算。"),
    # === 5. ML_MEMORY_DOMESTIC_IC :: L2_IC_POWER_ANALOG ===
    "605111": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.7), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.3)],
               "做SGT MOSFET、超结MOSFET与车规IGBT功率芯片，广泛装在AI服务器开关电源PSU、新能源车电控与光伏逆变器里承担高频高效电能开关转换。"),
    "688536": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 1.0)],
               "国产高端信号链模拟芯片(放大器/转换器/隔离器)与电源管理PMIC龙头，并购创芯微补齐电池保护芯片，服务通信基站、工业与AI服务器供电监测。"),
    "300661": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 1.0)],
               "国产模拟芯片料号最全的平台型龙头，覆盖数千款信号链与电源管理芯片，装在手机、AI服务器、工业设备与汽车电子里承担精密电压调节与信号调理。"),
    "688052": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)],
               "做车规级数字隔离器、磁传感器、驱动芯片与模拟电源管理芯片，深度装车新能源三电与智驾系统，并拓展光伏储能与服务器隔离驱动。"),
    "600460": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.7), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.3)],
               "国内稀缺的功率半导体与MEMS芯片IDM垂直整合大厂，自建8英寸/12英寸硅基与碳化硅SiC产线生产车规IGBT、SiC主驱模块与IPM智能功率模块。"),
    "688396": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.65), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.35)],
               "央企背景功率半导体IDM与晶圆代工大厂，拥有多座6/8/12英寸晶圆厂生产MOSFET、IGBT、SiC/GaN功率器件及模拟IC代工。"),
    "603290": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)],
               "国产车规IGBT与SiC功率模块龙头，装在新能源车电驱逆变器、风电变流器与工业变频器核心做大功率交直流高效转换。"),
    "300373": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 1.0)],
               "做功率二极管、MOSFET、IGBT及SiC功率器件IDM制造，出海欧美工业与汽车电子供应链稳健，切入AI电源与车规功率器件。"),
    "300623": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 1.0)],
               "国产晶闸管龙头并大规模扩产SGT/沟槽MOSFET与车规功率器件，服务工业电力控制、通信电源与新能源汽车电子。"),
    "688261": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.7), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.3)],
               "专攻高压超级结MOSFET与TGBT高压功率器件，装在AI服务器大功率开关电源PFC级与直流快充桩里降导通损耗。"),
    "688368": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.6), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.4)],
               "从LED驱动电源芯片成功拓展至AI服务器与GPU板卡核心多相控制器与DrMOS大电流供电芯片(BCD工艺)，卡位国产算力板卡供电芯片替代。"),
    "688508": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 1.0)],
               "做高低压集成AC-DC、DC-DC电源管理芯片与大电流DrMOS供电方案，从白色家电功率电源向AI服务器一次/二次电源芯片延伸。"),
    "688798": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.35)],
               "做手机与AI穿戴用音频功放、触觉反馈马达驱动、OIS光学防抖驱动及电源射频模拟芯片，几乎装进主流安卓与AI端侧硬件内部。"),
    "688381": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 1.0)],
               "做高速模拟开关、USB/MIPI信号切换芯片与DC-DC电源管理芯片，装在AI服务器主板高速接口、手机与汽车电子中。"),
    "600745": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.75), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.25)],
               "控股荷兰安世半导体(Nexperia)掌握全球车规级逻辑与分立功率半导体核心产能，装在全球主流汽车与工业服务器底层电路中。"),
    "688209": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.35)],
               "做快充协议芯片、移动电源与TWS耳机/AI眼镜充电仓电源管理SoC，解决端侧便携设备电池高效充放电与低功耗待机管理。"),
    "300671": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 1.0)],
               "做电源管理、LED驱动控制、快充与5G射频模拟芯片，采用自建封测产线服务消费电子与工业显示电源。"),
    # === 5. ML_MEMORY_DOMESTIC_IC :: L2_IC_CIS_RF_MCU ===
    "603501": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.3)],
               "全球前三CMOS图像传感器CIS龙头(豪威OV系列)，装在国产旗舰手机主摄、智能驾驶车载环视前视摄像头与AI眼镜视觉模组充当电子眼睛。"),
    "688213": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.3)],
               "专做高端CMOS图像传感器CIS芯片，在旗舰手机高动态主摄、机器视觉全局快门(含机器人视觉)、安防夜视与车载智驾摄像头快速抢占海外份额。"),
    "688728": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 1.0)],
               "转型Fab-Lite自建12英寸晶圆产线做手机高像素CIS图像传感器与显示驱动芯片DDIC，提升单芯片集成度与供应链自主可控。"),
    "300782": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 1.0)],
               "国产手机射频前端芯片龙头，自建芯卓6英寸/12英寸滤波器晶圆产线量产射频开关、LNA与L-PAMiD高集成模组，解决5G手机通信射频收发国产替代。"),
    "688153": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 1.0)],
               "国产手机4G/5G射频功率放大器PA模组与L-PAMiD高集成射频前端核心厂商，装在智能手机无线通信链路负责把发射信号线性放大。"),
    "688790": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 1.0)],
               "做5G智能手机射频前端芯片(L-PAMiD/PA/开关)与低功耗蓝牙无线连接SoC芯片，服务主流安卓手机品牌与AIoT穿戴终端。"),
    "688512": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 1.0)],
               "专做可重构架构5G射频前端功率放大器PA模组，突破高集成L-PAMiF与车规射频前端产品线。"),
    "688375": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.5), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.5)],
               "国内有源相控阵T/R组件与射频集成电路龙头，同时服务军用相控阵雷达、商业低轨卫星相控阵终端与5G基站氮化镓射频芯片。"),
    "688385": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.65), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.35)],
               "国产亿门级FPGA可编程逻辑芯片与高可靠安全识别MCU龙头，装在通信基站、数据中心硬件加速、星载航天与工业控制电路板。"),
    "002049": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.55), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.45)],
               "旗下国微电子做高可靠特种集成电路(FPGA/DSP/存储)，旗下紫光同芯做车规域控MCU与全球领先的eSIM安全芯片。"),
    "688107": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 1.0)],
               "专注民用与工业级国产FPGA可编程逻辑芯片与FPSoC异构芯片，装在工业视觉、通信设备、AI边缘加速板与LED显控系统。"),
    "688002": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.5), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.5)],
               "做非制冷红外热成像探测器芯片、微波T/R芯片与激光感知模组，覆盖军用精确制导夜视、车载红外智驾夜视与工业测温。"),
    "300456": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.55), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.45)],
               "国内领先的MEMS微机电纯晶圆代工厂，代工BAW射频滤波器、硅光子MEMS微镜(用于OCS全光交换机)、惯性IMU与激光雷达微振镜芯片。"),
    "688252": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.4)],
               "做移动智能终端显示驱动芯片DDIC、电子价签驱动芯片与音圈马达驱动芯片，装在手机、穿戴屏幕和商超电子纸标签里。"),
    "300319": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.45)],
               "做一体成型电感、LTCC/SAW射频滤波器与变压器，装在AI服务器主板供电滤波、5G手机射频前端和新能源车电控。"),
    "688182": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.6), ("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.4)],
               "做5G基站陶瓷介质滤波器与低轨卫星通信高频陶瓷射频元器件，解决微波毫米波无线信号精准选频抗干扰问题。"),
    "002194": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.65), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.35)],
               "做通信基站射频滤波器与双工器核心供应商，深度配套国内主流通信设备巨头基站射频子系统。"),
    # === 6. ML_CONSUMER_ELEC_AI_EDGE :: L2_CE_APPLE_FOLD ===
    "002475": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.6), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.4)],
               "既是北美果链手机/手表/耳机/XR头显核心整机组装与精密模组龙头，又大举供货海外AI服务器高速铜缆连接器、液冷与电源热管理。"),
    "300433": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.25), ("ML_HUMANOID_ROBOT", "L2_ROB_BODY_OEM", 0.2)],
               "做果链旗舰手机前后盖玻璃、超薄折叠屏UTG玻璃、金属中框与整机组装，同时切入AI眼镜整机组装与人形机器人头部面罩和整机总装。"),
    "002600": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.55), ("ML_HUMANOID_ROBOT", "L2_ROB_BODY_OEM", 0.45)],
               "既是果链精密功能件、散热模组与充电器大厂，又定位中立具身智能硬件制造与机器人整机ODM代工厂，批量承接大模型与本体厂整机及零部件代工。"),
    "002938": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.6), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.4)],
               "全球印制电路板FPC与SLP类载板龙头，一边深度供货北美果链手机/折叠屏/AI穿戴高密软板，一边发力海外AI服务器高阶HDI与主板。"),
    "002273": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.45)],
               "做智能手机潜望式长焦微棱镜、红外截止滤光片以及AR/AI眼镜反射光波导镜片与车载AR-HUD光学元件，卡位手机光学升级与AI眼镜光波导。"),
    "300709": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.35)],
               "用金属粉末注射成型MIM工艺做折叠屏手机水滴铰链精密件与散热模组，并把MIM精密小件与传动延伸至具身智能灵巧手与端侧硬件。"),
    "300328": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)],
               "做液态金属非晶合金铰链结构件与镁铝合金精密压铸件，装在折叠屏手机转轴核心解决反复折叠数十万次不变形且超薄高强度难题。"),
    "300976": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.35)],
               "做消费电子精密功能器件、碳纤维轻量化结构件与新能源电池安全结构件，切入折叠屏支撑件、AI手机散热屏蔽与华为生态配件。"),
    "688772": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.7), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.3)],
               "全球笔电与手机钢壳异形锂电池核心供应商，针对AI手机/折叠屏与AI眼镜超高能耗提供高硅负极高能量密度轻薄电芯。"),
    "002831": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_FURN_TEXTILE", 0.35)],
               "全球消费电子高端精品包装与环保纸塑龙头，深度配套苹果等国际消费电子新品换机周期与AI智能硬件包装交付。"),
    "688097": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.35)],
               "做果链旗舰手机与折叠屏自动化组装检测专机产线，同时切入半导体先进封装高精度固晶机设备。"),
    "688686": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.6), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.4)],
               "做工业机器视觉核心光源、工业镜头、智能相机与AI缺陷检测算法，装在果链3C组装线与锂电产线给每颗零件做微米级自动质检。"),
    "002008": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.5), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.5)],
               "一边做果链手机钛合金/玻璃精密激光加工专机，一边控股大族数控做AI服务器PCB高端激光与机械钻孔设备。"),
    "603626": ([("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.45)],
               "做消费电子折叠屏转轴铰链、钛合金中框精密结构件，同时向人形机器人精密金属结构件与压铸壳体延伸。"),
    "300115": ([("ML_HUMANOID_ROBOT", "L2_ROB_DATA_TEST_SENSOR", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.5)],
               "一边做果链与AI穿戴钛合金/金属外观件与精密连接器，一边通过参股天机机器人给海外头部大模型供货力控数采臂及T链结构件。"),
    "688433": ([("ML_CNC_MACHINERY", "L2_ADV_3D_PRINTING", 0.45), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.3), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.25)],
               "做工业级金属与高分子3D打印增材制造设备，装在折叠屏钛合金铰链、机器人轻量化精密件与航空航天复杂件制造产线。"),
    "000158": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.45)],
               "华为纯血鸿蒙应用生态与鲲鹏/昇腾政企算力核心钻石合作伙伴，旗下北明软件承接大型党政金融鸿蒙适配、信创云及昇腾智算集成。"),
    "002642": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.45)],
               "做政企与金融智算基础设施集成、华为昇腾/鲲鹏行业算力交付以及DeepSeek私有化大模型算力底座与生物医疗数据云集成。"),
    "300083": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.5), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.5)],
               "国内3C钻攻机数控机床出货龙头，装在果链与安卓手机中框加工厂专门切削钛合金/铝合金机身与AI端侧硬件金属外壳。"),
    "300545": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.45)],
               "做柔性AMOLED与折叠屏模组组装用邦定机、贴合机及检测设备，装在京东方等面板厂后段模组线实现柔性屏精准弯折贴合。"),
    # === 6. ML_CONSUMER_ELEC_AI_EDGE :: L2_CE_AI_EDGE_XR ===
    "001232": ([("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.5)],
               "机器人与AI端侧硬件从0到1研发迭代的一站式快速打样与小批量零件平台，在线交付电路板PCB、金属CNC、3D打印与标准件，大幅缩短硬件迭代周期。"),
    "000810": ([("ML_HUMANOID_ROBOT", "L2_ROB_DATA_TEST_SENSOR", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.5)],
               "一边做AI机顶盒、XR一体机与端侧AI硬件终端，一边量产出货具身智能第一视角EGO头戴多摄数采与全身动捕采集硬件。"),
    "002241": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.35)],
               "全球VR/MR/AI眼镜整机代工与声学微显示光学模组龙头，把微型扬声器、MEMS麦克风、光学光波导与整机组装打包给海外XR和果链巨头。"),
    "603893": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.7), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.3)],
               "国产旗舰端侧AIoT主控SoC处理器龙头(RK3588/RK3576及算力协处理器)，装在AI机器狗、具身端侧控制板、AI教育硬件与工业智能终端充当本地大脑。"),
    "688608": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 1.0)],
               "全球低功耗蓝牙音频与智能手表/AI眼镜端侧主控SoC芯片龙头(BES2700/2800系列)，装在头部品牌AI眼镜、TWS耳机与智能手表里实现超低功耗语音唤醒与端侧AI运算。"),
    "688099": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 1.0)],
               "做智能机顶盒、智能电视、端侧AIoT与Wi-Fi 6无线连接SoC主控芯片，把端侧NPU算力集成进家庭影音终端和智能硬件。"),
    "688049": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 1.0)],
               "做低功耗无线音频SoC与基于SRAM存内计算架构的端侧AI音频处理器芯片，装在AI耳机、智能音箱与穿戴设备里用极低功耗跑本地降噪和语音模型。"),
    "688332": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 1.0)],
               "做高性价比无线蓝牙耳机、智能穿戴手表、AI玩具与AI眼镜语音主控SoC芯片，快速放量于下沉及白牌AI穿戴与语音交互硬件。"),
    "300458": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.75), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.25)],
               "做多核异构端侧智能应用处理器SoC芯片，覆盖扫地机器人、AI学习机、智能座舱与工业端侧AI设备主控。"),
    "688018": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 1.0)],
               "全球Wi-Fi/蓝牙物联网MCU与端侧AI芯片龙头(ESP32-S3/P4系列)及开源开发者生态，成为AI玩具、智能语音挂件和端侧物联网设备首选连接算力芯片。"),
    "688591": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 1.0)],
               "专做超低功耗多协议物联网无线连接SoC(蓝牙/Matter/Zigbee)并集成端侧AI推理引擎，装在智能家居、穿戴音频与电子价签里。"),
    "603236": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.75), ("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.25)],
               "全球蜂窝通信与高算力端侧AI模组出货龙头，把端侧大模型算力芯片与5G通信封装成标准模块，供AI眼镜、具身机器人和智能网联终端即插即用。"),
    "300638": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.75), ("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.25)],
               "做全球笔电与端侧高算力AI通信模组(集成端侧推理算力)，同时推出面向具身智能机器人和割草机器人的端侧感知决策模组方案。"),
    "002881": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.3)],
               "专攻高算力端侧AI模组(支持本地运行DeepSeek蒸馏大模型)与车载智能座舱模组，直接把端侧AI推理算力装进无人机、机器人和智能汽车。"),
    "688781": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 1.0)],
               "全球领先的硅基OLED微显示屏(Micro-OLED)制造商，把超高分辨率微显示屏幕做在12英寸单晶硅晶圆上，直接装进AI/AR眼镜与XR头显近眼光学系统。"),
    "301101": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.65), ("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION", 0.35)],
               "国内光学树脂镜片龙头，针对AI智能眼镜近视用户推出轻量化贴合与光波导配镜方案，解决AI眼镜日常佩戴视力矫正痛点。"),
    "300622": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.6), ("ML_TRAVEL_DUTYFREE_RETAIL", "L2_TRV_RETAIL_SILVER", 0.4)],
               "全国连锁专业眼镜验配零售渠道龙头，与海内外主流AI智能眼镜厂商深度合作提供线下体验试戴与定制屈光配镜落地服务。"),
    "603341": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.4)],
               "全球头部智能手机、AI PC、平板与AI眼镜智能硬件ODM整机设计制造龙头，承接国际与国内大厂端侧AI硬件研发量产。"),
    "688775": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.75), ("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION", 0.25)],
               "全球全景相机与AI运动相机消费级智能影像硬件龙头(Insta360)，结合端侧AI防抖剪辑与第一视角穿戴拍摄引领智能影像出海。"),
    "603160": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.65), ("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.35)],
               "做屏下超声波指纹识别、健康心率血氧传感、触控与低功耗蓝牙SoC芯片，装在旗舰手机与智能穿戴并向机器人感知交互芯片延伸。"),
    # === 6. ML_CONSUMER_ELEC_AI_EDGE :: L2_CE_PANEL_PASSIVE ===
    "000725": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 1.0)],
               "全球半导体显示面板总龙头，覆盖大尺寸LCD、旗舰手机柔性AMOLED与8.6代IT OLED产线，并布局半导体先进封装玻璃基板技术。"),
    "000100": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.75), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.25)],
               "旗下TCL华星为全球领先大尺寸电视面板、印刷OLED与玻璃基板研发大厂，另控股TCL中环覆盖光伏硅片。"),
    "000050": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.35)],
               "专注中小尺寸显示面板，位居全球车载座舱仪表显示屏与专业工业显示出货前列并拓展手机柔性OLED产线。"),
    "002387": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 1.0)],
               "国内领先柔性AMOLED与折叠屏OLED面板厂商，重点推进无精密金属掩膜版ViP技术并布局8.6代中尺寸OLED产线。"),
    "603773": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.6), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.4)],
               "专攻玻璃基薄化减薄与TGV玻璃通孔精密金属化镀铜加工，一边做Mini-LED玻璃基板，一边发力AI大芯片先进封装玻璃载板(GCS)。"),
    "600552": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.4)],
               "国内稀缺具备折叠屏超薄柔性玻璃UTG一次成型原片与后段减薄加工全链条能力的龙头，同时做高纯合成二氧化硅粉材。"),
    "688150": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.8), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.2)],
               "国产OLED屏幕发光层有机终端材料核心龙头(Red Prime/Green Host直供京东方等面板大厂)，并推进石英电子布等电子新材料延伸。"),
    "688378": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 1.0)],
               "打破海外垄断的8.6代OLED产线核心蒸发源设备与OLED有机发光材料双料龙头，装在柔性OLED蒸镀机里实现纳米级均匀蒸镀。"),
    "003019": ([("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.5)],
               "一边做工业智能交互触控显示一体机与车载触控屏，一边推出面向具身智能机器人的Nexus系列高算力大脑开发板。"),
    "300408": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.6), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.4)],
               "全球电子陶瓷材料平台龙头：一边量产AI服务器与消费电子用高容车规MLCC片式多层陶瓷电容，一边垄断光模块陶瓷插芯套管并布局SOFC燃料电池隔膜片。"),
    "000636": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 1.0)],
               "国内老牌片式多层陶瓷电容MLCC与片式电阻绝对龙头，扩产AI服务器高容高温MLCC与车规电容，承担电子设备滤波储能基础元件国产替代。"),
    "300285": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.65), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.35)],
               "做高端MLCC陶瓷粉体(上游核心配方粉料)、氧化铝/氮化铝陶瓷基板及半导体先进精密陶瓷部件，卡位被动元件与陶瓷封装上游原料。"),
    "603678": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.5), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.5)],
               "做高可靠特种陶瓷电容MLCC与钽电容，装在航空航天军工电子与高端工业服务器稳压滤波电路，另代理国际一线被动元件。"),
    "002484": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45)],
               "国产铝电解电容、薄膜电容与超级电容器龙头，超级电容与高压铝电解电容切入AI服务器电源PSU储能稳压和抗瞬时脉冲电流调峰。"),
    "605376": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 1.0)],
               "做MLCC内电极最核心的纳米级超细球形镍粉(供货全球MLCC巨头)及铜粉银包铜粉，决定高容微型MLCC能否做到几百层极薄堆叠不短路。"),
    "300811": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.4)],
               "专做金属软磁粉芯与AI GPU主板核心大电流芯片电感，直接装在顶级GPU与算力卡供电电路旁承受百安培大电流滤波防饱和发热。"),
    "002138": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.6), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.4)],
               "全球精密叠层电感与一体成型功率电感核心龙头，把微型高频电感与钽电容装进AI服务器供电模组、AI手机与新能源车电控。"),
    "300136": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.5)],
               "做果链手机高频天线、无线充电模组、高精密连接器并扩产高端MLCC被动元件，同时切入低轨商业卫星地面终端连接器。"),
    "002859": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 1.0)],
               "全球MLCC和片式电阻封装载带龙头并放量MLCC离型膜与流延膜，充当被动元件厂高速贴片生产必需的高精度承载与涂布耗材。"),
    "688260": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.7), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.3)],
               "主业原为摄像头音圈马达CMI精密电子件，2025至2026年核心战略逻辑转向高端微型MLCC多层陶瓷电容放量突破。"),
    "600563": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.4)],
               "全球薄膜电容器核心龙头，广泛装在新能源车电控逆变器、光伏储能变流器与工业电源里承担直流支撑稳压，明确不归海外AI PCB。"),
    "300806": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.35)],
               "做消费电子光学OCA胶膜、折叠屏耐弯折保护膜、MLCC离型膜基膜与AI散热功能涂层膜材，替代日美高端功能胶膜。"),
    "688079": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.55), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.45)],
               "做智能手机与车载精密光学半导体滤光片、晶圆级光学元件以及半导体声表面波芯片与微纳光学镀膜加工。"),
    "301013": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.5), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.5)],
               "做消费电子与通信核心设备智能化测试治具、自动化组装检测产线，深度服务国内通信与智能终端头部客户。"),
}


CURATED_ROSTER.update({
    "001267": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.75), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT", 0.25)],
               "主业原为园林工程，通过控股并购武汉钧恒切入400G/800G高速数通光模块与光引擎制造，成为海外光模块赛道高弹性转型核心。"),
    "688195": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.75), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.25)],
               "做光模块核心精密光学元件(滤光片/棱镜/WSS模组/OCS光学组件)及半导体设备紫外光学件，装在高速光模块与全光交换机核心光路里。"),
    "688603": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 1.0)],
               "专做高端AI服务器PCB与IC载板用水平沉铜专用电子化学品及电镀液添加剂，装在PCB厂关键化学镀铜槽中替代海外巨头打破垄断。"),
    "002947": ([("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.45)],
               "一边做果链消费电子精密功能器件，一边给海外AI服务器机柜、液冷算力模组与数通设备供应精密金属结构件与组装件。"),
    "688372": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.65), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.35)],
               "国内独立第三方集成电路测试龙头，扩充高端GPU/AI算力芯片、车规芯片与先进制程晶圆CP与成品FT测试产能。"),
    "688343": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.35)],
               "自研国产神经网络处理器NPU芯片DeepEdge系列并推算力推理卡与端侧AI硬件，兼顾国产云边推理芯片与AI眼镜/端侧模型落地。"),
    "300738": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 1.0)],
               "华南与环京核心第三方大型数据中心IDC与智算AIDC运营商，在廊坊、南沙与天津新建高功率液冷智算机房服务互联网与AI大厂。"),
    "600602": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.4)],
               "上海国资仪电集团旗下核心云计算与智算中心运营平台，承建松江大型智算数据中心并服务上海国资云与大模型算力调度。"),
    "000032": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.55), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.45)],
               "中国电子CEC旗下核心国资云与数据要素平台，同时控股中电二/三/四公司承建全国大半半导体晶圆厂高级别无尘洁净室EPC工程。"),
    "688031": ([("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.4)],
               "国产企业级大数据基础平台、向量数据库与知识库软件龙头，帮金融央企把海量私有非结构化数据洗净接入DeepSeek等大模型。"),
    "300672": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.55), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_MEMORY", 0.45)],
               "做端侧AI视觉安防ISP/NPU处理器芯片、超高清解码芯片与国产自主SSD存储主控芯片，服务鸿蒙生态与国产端侧智能设备。"),
    "301095": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0)],
               "做半导体成品率提升EDA软件与晶圆级电性测试设备WAT，装在先进晶圆厂帮助新工艺节点快速定位电性缺陷并拉升芯片良率。"),
    "300260": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.7), ("ML_CONSUMER_NEW_RETAIL", "L2_CON_BAIJIU_FOOD", 0.3)],
               "做半导体前道设备用超高洁净真空阀门、特气管路接头与金属真空腔体，打破日美对晶圆厂洁净气液输送与真空部件的垄断。"),
    "002222": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.45)],
               "全球非线性光学晶体(LBO/BBO)绝对龙头并做精密激光光学元件，装在半导体光刻/量检测紫外激光器与高速光通信微光学器件核心。"),
    "688548": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "国产半导体电子大宗气体现场制气(超高纯氮气/氦气/氩气)龙头，打破海外气体巨头垄断并常驻12英寸晶圆厂二十年长约供气。"),
    "300236": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0)],
               "做半导体晶圆大马士革铜互连电镀液及添加剂、刻蚀后清洗液、干法ArF/KrF光刻胶与CMP研磨液，深耕晶圆前道四大核心湿法材料。"),
    "603005": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0)],
               "全球传感器领域晶圆级TSV硅通孔先进封装龙头，专门给手机、车载智驾CIS图像传感器芯片做超薄微型化晶圆级封装。"),
    "688172": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.65), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.35)],
               "北京国资背景集成电路IDM与特色工艺晶圆代工大厂，建设12英寸特色工艺产线覆盖高可靠芯片、硅光代工、模拟电源与MEMS制造。"),
    "300776": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.5), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.5)],
               "把精密激光加工技术从光伏电池延伸至半导体先进封装TGV玻璃通孔激光改质微孔加工设备，卡位玻璃基板先进封装前道成孔工序。"),
    "301536": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.75), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.25)],
               "全球安防IPC视觉与端侧AI芯片出货龙头，推出低功耗端侧视觉ISP+NPU芯片装进AI眼镜、家用机器人视觉模块与车载行车记录仪。"),
    "688036": ([("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.65), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.35)],
               "非洲与新兴市场智能手机绝对龙头，加速在海外手机终端部署本地化多语种AI语音助手、AI影像与端侧大模型生态。"),
    "688035": ([("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.55), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.45)],
               "做半导体先进封装用晶圆UV减粘膜、芯片固晶膜DAF与底部填充胶Underfill，同时供货消费电子折叠屏与新能源结构胶。"),
    "688515": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.45)],
               "国产高速有线以太网物理层PHY芯片与车载以太网芯片龙头，装在服务器主板、交换机与智能汽车车载高速网络接口打破博通美满垄断。"),
    "688262": ([("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.6), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.4)],
               "基于自主可控RISC-V与PowerPC架构做车规安全气囊/底盘域控MCU、云安全密码芯片及边缘AI计算芯片。"),
    "300634": ([("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 1.0)],
               "运营商邮箱协同办公与RichAI企业级AI Agent平台核心厂商，面向电信运营商与大型央企提供AI智能体与智算云软件开发。"),
    "002555": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0)],
               "国内头部出海与本土手游发行研发大厂，深度应用自研小七大模型与外部多模态AI做游戏美术管线生成与买量素材自动化。"),
    "300785": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.6), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.4)],
               "运营什么值得买消费内容社区，打造AI购物管家智能体并向国内外大模型开放高质量消费决策评测语料与MCP商品接口。"),
    "603466": ([("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 0.7), ("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.3)],
               "做数字文化展览展示、AIGC互动体验空间与城市级3D空间数字孪生内容建设，结合大模型与机器人交互拓展文旅展馆。"),
})


# Real-world supply-chain counterparties for named customer/supplier/stake extraction
CHAIN_ENTITIES: list[str] = [
    "Nvidia", "英伟达", "Broadcom", "博通", "Google", "谷歌", "Meta", "Amazon", "AWS",
    "亚马逊", "Microsoft", "微软", "Apple", "苹果", "OpenAI", "Tesla", "特斯拉",
    "AMD", "Intel", "英特尔", "高通", "Qualcomm", "台积电", "TSMC", "SK海力士",
    "海力士", "三星", "美光", "Micron", "ASML", "应用材料", "泛林", "Lumentum",
    "Coherent", "Corning", "康宁", "安费诺", "Amphenol", "维谛", "Vertiv",
    "台达", "富士康", "鸿海", "超微", "Supermicro", "戴尔", "DELL", "思科", "Cisco",
    "Arista", "Marvell", "美满", "华为", "昇腾", "海思", "鲲鹏", "鸿蒙", "盘古",
    "字节", "字节跳动", "豆包", "阿里", "阿里云", "平头哥", "腾讯", "百度", "昆仑芯",
    "DeepSeek", "深度求索", "幻方", "月之暗面", "Kimi", "智谱", "MiniMax", "阶跃星辰",
    "中芯国际", "华虹", "长鑫", "长鑫存储", "长江存储", "长存", "中微公司", "北方华创",
    "拓荆科技", "盛合晶微", "寒武纪", "海光", "摩尔线程", "沐曦", "燧原", "壁仞",
    "天数智芯", "超聚变", "浪潮", "新华三", "中科曙光", "神州数码", "中际旭创",
    "新易盛", "天孚通信", "工业富联", "立讯精密", "胜宏科技", "沪电股份", "生益科技",
    "生益电子", "深南电路", "英维克", "润泽科技", "中国移动", "中国电信", "中国联通",
    "小米", "荣耀", "OPPO", "vivo", "比亚迪", "宁德时代", "京东方", "华星光电",
    "宇树", "智元", "蚂蚁集团", "上海微电子", "麒麟软件", "统信软件", "人大金仓",
]
ENTITY_CANON = {e.lower(): e for e in CHAIN_ENTITIES}
ENTITY_RE = re.compile("|".join(re.escape(e) for e in sorted(CHAIN_ENTITIES, key=len, reverse=True)), re.IGNORECASE)
ORDER_CLUE_RE = re.compile(
    r"订单|出货|产能|放量|收入|营收|导入|送样|认证|扩产|签约|中标|排产|量产|交付|渗透|份额|锁单|满产|独供|一供|供货|产能达|突破|增长|投产|中选"
)
LINK_CLUE_RE = re.compile(
    r"客户|供货|供应商|配套|参股|持股|收购|控股|子公司|绑定|合作|联合|战略|导入|一供|二供|独供|代理|代工|认证|审厂|投资|股权|出资"
)


def load_taxonomy_and_overrides():
    with open(TAX_PATH, encoding="utf-8") as f:
        tax = json.load(f)
    l1_names, l2_names, l2_to_l1, tech_l1s = {}, {}, {}, set()
    l2_kws = {}
    for m in tax["mainlines"]:
        l1_id = m["l1_id"]
        l1_names[l1_id] = m["l1_name"]
        if m["cluster"] == "tech_ai":
            tech_l1s.add(l1_id)
        for s in m["subsectors"]:
            l2_id = s["l2_id"]
            l2_names[l2_id] = s["l2_name"]
            l2_to_l1[l2_id] = l1_id
            kws = [k for k in s.get("strict_keywords", []) + s.get("context_keywords", []) if k and not k.startswith("RAW:")]
            l2_kws[l2_id] = kws
    with open(OV_PATH, encoding="utf-8") as f:
        ov_all = json.load(f)["overrides"]
    with open(BSK_PATH, encoding="utf-8") as f:
        bsk_list = json.load(f).get("stocks", [])
    bsk_map = {}
    for item in bsk_list:
        c = str(item.get("code") or item.get("code6") or "").zfill(6)
        if len(c) == 6 and c.isdigit():
            bsk_map[c] = item
    with open(KB_PATH, encoding="utf-8") as f:
        kb_stocks = json.load(f).get("stocks", {})
    return l1_names, l2_names, l2_to_l1, tech_l1s, l2_kws, ov_all, bsk_map, kb_stocks


def load_active_and_fundamentals(target_codes: set[str]):
    """Load active status from a_daily and 2025FY + 2026Q3 scale totals from fundamentals."""
    df_d = pd.read_parquet(DAILY_PATH, columns=["ticker", "date"])
    df_d["code6"] = df_d["ticker"].astype(str).str.slice(0, 6)
    df_d = df_d[~df_d["ticker"].astype(str).str.endswith(".BJ")]
    df_d = df_d[~df_d["code6"].map(is_bj)]
    recent_dts = sorted(df_d["date"].unique())[-60:]
    active_codes = set(df_d[df_d["date"].isin(recent_dts)]["code6"].unique())

    cols = [
        "SECURITY_CODE", "SECURITY_NAME_ABBR", "REPORTDATE",
        "NOTICE_DATE", "UPDATE_DATE", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT",
    ]
    df_f = pd.read_parquet(FUND_PATH, columns=cols)
    df_f["code6"] = df_f["SECURITY_CODE"].astype(str).str.zfill(6)
    df_f = df_f[df_f["code6"].isin(target_codes)].copy()
    df_f["rpt_str"] = pd.to_datetime(df_f["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    df_f = df_f.sort_values(["rpt_str", "UPDATE_DATE", "NOTICE_DATE"])

    names = df_f.groupby("code6")["SECURITY_NAME_ABBR"].last().to_dict()
    scales: dict[str, dict[str, float | None]] = {
        c: {"rev_2025_yi": None, "np_2025_yi": None, "rev_2026q3_yi": None, "np_2026q3_yi": None}
        for c in target_codes
    }
    for rpt, rk, nk in [("2025-12-31", "rev_2025_yi", "np_2025_yi"), ("2026-09-30", "rev_2026q3_yi", "np_2026q3_yi")]:
        sub = df_f[df_f["rpt_str"] == rpt].drop_duplicates(subset=["code6"], keep="last")
        for row in sub.itertuples(index=False):
            rev = row.TOTAL_OPERATE_INCOME
            npv = row.PARENT_NETPROFIT
            scales[row.code6][rk] = round(float(rev) / 1e8, 2) if pd.notna(rev) else None
            scales[row.code6][nk] = round(float(npv) / 1e8, 2) if pd.notna(npv) else None
    return active_codes, names, scales


L2_MAINOP_ROOTS: dict[str, list[str]] = {
    "L2_OAI_OPTICAL_INTERCONNECT": ["光通信", "光模块", "光器件", "光纤", "光缆", "光芯片", "铜缆", "高速连接", "光互联", "光传输", "激光器", "光电"],
    "L2_OAI_PCB_DRILL": ["PCB", "电路板", "印制板", "覆铜板", "粘结片", "电子布", "玻璃纤维", "铜箔", "钻针", "钻孔", "电子树脂", "曝光", "载板"],
    "L2_OAI_COOLING_POWER": ["液冷", "温控", "散热", "导热", "服务器电源", "数据中心电源", "电源", "变压器", "柴发", "柴油机", "冷板", "制冷"],
    "L2_OAI_SERVER_TEST": ["服务器", "探针卡", "探针", "测试座", "测试板", "云计算", "通信及移动网络设备"],
    "L2_DA_CHIP_ASCEND": ["高端处理器", "云端产品", "GPU", "AI加速卡", "芯片", "交换芯片", "服务器", "智算", "算力", "集成电路"],
    "L2_DA_IDC_LEASING": ["算力", "智算", "AIDC", "IDC", "数据中心", "云计算", "服务器业务", "CDN", "边缘计算", "互联网收入"],
    "L2_DA_HARMONY_XINCHUANG_DATA": ["数据库", "操作系统", "办公软件", "软件", "信创", "鸿蒙", "数据服务", "AIIDE", "固件", "云计算"],
    "L2_DS_DEPLOY_ECO": ["算力", "智算", "大模型", "AI", "云计算", "数据服务", "软件"],
    "L2_DS_AGENT_SAAS": ["软件", "SaaS", "ERP", "EDA", "CAE", "AI", "智能体", "大模型", "自动化", "控制系统", "云服务"],
    "L2_DS_MEDIA_GAME_EDU": ["游戏", "短剧", "广告", "营销", "版权", "数字阅读", "影视", "传媒", "动漫", "互联网", "内容"],
    "L2_SEMI_EQUIP": ["半导体设备", "专用设备", "电子工艺装备", "工艺装备", "刻蚀", "薄膜", "清洗", "量测", "检测", "测试机", "探针台", "抛光", "工艺介质", "陶瓷", "射频电源", "光刻", "真空", "光学"],
    "L2_SEMI_MATERIALS": ["光刻", "抛光", "湿电子", "特气", "电子气体", "靶材", "硅片", "外延片", "抛光片", "掩膜版", "前驱体", "塑封", "碳化硅", "硅微粉", "电子化学品"],
    "L2_SEMI_FOUNDRY_PACK": ["晶圆代工", "集成电路", "封装", "封测", "芯片测试", "凸块", "芯粒", "硅片加工", "失效分析", "划片"],
    "L2_IC_MEMORY": ["DDR", "LPDDR", "DRAM", "NAND", "Flash", "存储", "SSD", "内存", "闪存", "主控芯片", "芯片销售"],
    "L2_IC_POWER_ANALOG": ["电源管理", "模拟芯片", "信号链", "功率", "MOSFET", "IGBT", "二极管", "晶闸管", "半导体", "集成电路", "芯片"],
    "L2_IC_CIS_RF_MCU": ["图像传感器", "CIS", "射频", "滤波器", "FPGA", "MCU", "显示驱动", "红外", "MEMS", "微控制器", "半导体", "集成电路", "芯片"],
    "L2_CE_APPLE_FOLD": ["消费电子", "精密结构件", "精密功能件", "FPC", "印制电路板", "光学", "铰链", "液态金属", "锂电池", "个人智能终端", "3C", "包装"],
    "L2_CE_AI_EDGE_XR": ["SoC", "音频", "处理器芯片", "IOT", "无线", "模组", "眼镜", "镜片", "OLED微显", "智能影像", "智能终端", "芯片", "声学", "智能硬件"],
    "L2_CE_PANEL_PASSIVE": ["显示", "面板", "OLED", "玻璃", "MLCC", "电容", "电感", "陶瓷", "镍粉", "软磁", "载带", "电子元件", "被动"],
}

PEER_GROUPS: list[set[str]] = [
    {"中际旭创", "新易盛", "天孚通信", "太辰光", "光库科技", "仕佳光子", "德科立", "剑桥科技", "源杰科技", "长光华芯", "光迅科技", "华工科技"},
    {"胜宏科技", "沪电股份", "生益电子", "生益科技", "深南电路", "鹏鼎控股", "兴森科技", "景旺电子", "华正新材", "南亚新材", "宏和科技", "菲利华"},
    {"寒武纪", "海光", "海光信息", "摩尔线程", "沐曦", "燧原", "壁仞", "天数智芯", "昆仑芯"},
    {"北方华创", "中微公司", "拓荆科技", "盛美上海", "中科飞测", "华峰测控", "芯源微", "华海清科"},
    {"中芯国际", "华虹", "华虹公司", "华虹宏力", "台积电"},
    {"长鑫", "长鑫存储", "长鑫科技", "长江存储", "长存", "海力士", "SK海力士", "三星", "美光", "Micron"},
    {"兆易创新", "澜起科技", "佰维存储", "江波龙", "德明利", "普冉股份", "聚辰股份"},
    {"京东方", "华星光电", "TCL科技", "维信诺", "深天马"},
]


def _peer_set_for(nm: str) -> set[str]:
    out = {nm}
    for grp in PEER_GROUPS:
        if nm in grp or any(nm and g in nm for g in grp):
            out.update(grp)
    return out


def load_mainop_disclosures(target_codes: set[str], l2_kws: dict[str, list[str]], roster_l2s: dict[str, list[str]]):
    """Extract latest MAINOP_PRODUCT_PIT revenue split (zero gross margin)."""
    df_biz = pd.read_parquet(
        BIZ_PATH,
        columns=["record_type", "report_date", "code", "name", "item_name", "revenue_pct", "revenue_amt"],
    )
    df_mp = df_biz[df_biz["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    df_mp["code6"] = df_mp["code"].astype(str).str.zfill(6)
    df_mp = df_mp[df_mp["code6"].isin(target_codes)]
    extra_names = df_mp.sort_values("report_date").groupby("code6")["name"].last().to_dict()
    latest_rpt = df_mp.groupby("code6")["report_date"].max()
    df_mp = df_mp.merge(latest_rpt.rename("max_rpt"), on="code6")
    df_mp = df_mp[df_mp["report_date"] == df_mp["max_rpt"]].copy()
    df_mp["revenue_pct"] = df_mp["revenue_pct"].fillna(0.0)
    df_mp = df_mp.sort_values(["code6", "revenue_pct"], ascending=[True, False])

    mainop_map: dict[str, dict[str, Any]] = {}
    for code6, grp in df_mp.groupby("code6"):
        rpt_date = str(grp["report_date"].iloc[0])
        items_fmt = []
        all_item_txt = []
        for row in grp.itertuples(index=False):
            nm = str(row.item_name or "").strip()
            if not nm or nm in ("其他", "其他(补充)", "其他业务", "补充"):
                continue
            all_item_txt.append(nm)
            if len(items_fmt) < 3:
                amt = row.revenue_amt
                pct = row.revenue_pct
                if pd.notna(amt) and float(amt) > 0:
                    items_fmt.append(f"{nm}{float(amt)/1e8:.2f}亿({float(pct)*100:.1f}%)")
                elif pct and float(pct) > 0:
                    items_fmt.append(f"{nm}({float(pct)*100:.1f}%)")
                else:
                    items_fmt.append(nm)
        joined = " | ".join(all_item_txt).lower()
        # Check if any primary/assigned L2 keyword or financial statement root appears in product line names
        hit_ml = False
        for l2_id in roster_l2s.get(code6, []):
            roots = L2_MAINOP_ROOTS.get(l2_id, []) + l2_kws.get(l2_id, [])
            for kw in roots:
                if kw.lower() in joined:
                    hit_ml = True
                    break
            if hit_ml:
                break
        if items_fmt:
            prefix = f"财报({rpt_date})分产品披露：" if hit_ml else f"财报({rpt_date})未单列该主线收入，主营按"
            suffix = "列示" if not hit_ml else ""
            clue = scrub_text(f"{prefix}{'、'.join(items_fmt)}{suffix}")
        else:
            clue = "财报未单列该主线业务收入"
        mainop_map[code6] = {"clue": clue, "disclosed": hit_ml, "report_date": rpt_date}
    return mainop_map, extra_names


def load_tgb_kol_focus(target_codes: set[str]):
    """Extract 2025-2026 TGB top KOL focus & positioning snippets (zero valuation)."""
    df_t = pd.read_parquet(
        TGB_PATH,
        columns=["code6", "stock_name", "kol", "pub_dt", "stance", "alias_phrase", "evidence_quote"],
    )
    df_t["code6"] = df_t["code6"].astype(str).str.zfill(6)
    df_t = df_t[df_t["code6"].isin(target_codes)].sort_values("pub_dt", ascending=False)
    tgb_map: dict[str, dict[str, Any]] = {}
    for code6, grp in df_t.groupby("code6"):
        n_views = len(grp)
        kols = list(dict.fromkeys(grp["kol"].dropna().astype(str).tolist()))
        latest_dt = str(grp["pub_dt"].iloc[0])[:10]
        aliases = [a for a in grp["alias_phrase"].dropna().astype(str).unique() if a.strip()][:3]
        best_quote = ""
        for q in grp["evidence_quote"].dropna().astype(str):
            cleaned = scrub_text(q)
            if 10 <= len(cleaned) <= 120:
                best_quote = cleaned
                break
        tgb_map[code6] = {
            "n_views": n_views,
            "n_kols": len(kols),
            "top_kols": kols[:4],
            "latest_dt": latest_dt,
            "aliases": aliases,
            "quote": best_quote[:95],
        }
    return tgb_map


def _is_mentioned_only_as_others_customer(cl: str, nm: str) -> bool:
    """Detect when a supplier post mentions our stock only as one of its own customers."""
    if not nm or nm not in cl:
        return False
    idx = cl.find(nm)
    prefix = cl[max(0, idx - 26):idx]
    return bool(re.search(r"(?:客户|覆盖|供货|配套|服务|争夺|导入|供应给|切入|包括|涵盖)[^，。；]{0,22}$", prefix))


def _extract_stock_clauses(txt: str, nm: str, code6: str, n_tickers: int) -> list[str]:
    """Return clean clauses strictly anchored to stock name (anti cross-stock leakage)."""
    if not txt or not nm:
        return []
    head = txt[:160]
    post_focused_on_stock = (n_tickers == 1) and ((nm in head) or (code6 in head))
    out = []
    for line in txt.split("\n"):
        line = line.strip()
        if not line or len(line) < 12:
            continue
        if (not post_focused_on_stock) and (nm not in line):
            continue
        for cl in CLAUSE_SPLIT_RE.split(line):
            cl = cl.strip(" ,，、:：|*#•·[]【】-—–")
            if len(cl) < 14 or len(cl) > 150:
                continue
            if (not post_focused_on_stock) and (nm not in cl):
                continue
            if FORBIDDEN_VAL_PAT.search(cl) or NOISE_FORECAST_PAT.search(cl):
                continue
            if (not post_focused_on_stock) and _is_mentioned_only_as_others_customer(cl, nm):
                continue
            out.append(cl)
            if len(out) >= 12:
                return out
    return out


def extract_zsxq_and_irqa_clues(target_codes: set[str], code_name: dict[str, str]):
    """Mine 2025-2026 ZSXQ minutes & cninfo IR Q&A (read-only) for orders & named links."""
    df_z = pd.read_parquet(
        ZSXQ_PATH,
        columns=[
            "date", "category", "is_empty_or_ad", "is_recap", "is_minutes",
            "is_order_cat", "n_pit_tickers", "pit_listed_tickers", "full_clean_text",
        ],
    )
    df_z = df_z[
        (~df_z["is_empty_or_ad"]) & (~df_z["is_recap"]) & (df_z["date"] >= "2025-01-01")
        & (df_z["n_pit_tickers"] >= 1) & (df_z["n_pit_tickers"] <= 8)
    ].sort_values(["date", "n_pit_tickers"], ascending=[False, True])

    order_hits: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    link_hits: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    entity_counts: dict[str, Counter] = defaultdict(Counter)
    zsxq_post_cnt: Counter = Counter()

    for row in df_z.itertuples(index=False):
        tickers = [t.strip() for t in str(row.pit_listed_tickers or "").split(",") if t.strip() in target_codes]
        if not tickers:
            continue
        txt = str(row.full_clean_text or "")[:4500]
        dt = str(row.date)[:10]
        n_tk = int(row.n_pit_tickers)
        prio = (3 if n_tk == 1 else (2 if n_tk <= 3 else 1)) + (2 if dt >= "2026-01-01" else 0)
        if row.is_minutes or row.is_order_cat:
            prio += 1
        for c in tickers:
            zsxq_post_cnt[c] += 1
            if len(order_hits[c]) >= 25 and len(link_hits[c]) >= 25:
                continue
            nm = code_name.get(c, "")
            peers = _peer_set_for(nm)
            clauses = _extract_stock_clauses(txt, nm, c, n_tk)
            for cl in clauses:
                clean_cl = scrub_text(cl)
                if len(clean_cl) < 14:
                    continue
                ents = [ENTITY_CANON.get(m.group(0).lower(), m.group(0)) for m in ENTITY_RE.finditer(clean_cl)]
                ents = [e for e in ents if e not in peers and (not nm or e not in nm)]
                for e in set(ents):
                    entity_counts[c][e] += (2 if n_tk <= 2 else 1)
                if ORDER_CLUE_RE.search(clean_cl) and len(order_hits[c]) < 25:
                    score = prio + (2 if re.search(r"\d+(?:\.\d+)?(?:亿|万|%|倍|G|T|万片|万只|万台|GW|MW)", clean_cl) else 0)
                    order_hits[c].append((score, dt, clean_cl[:115]))
                if (ents or LINK_CLUE_RE.search(clean_cl)) and len(link_hits[c]) < 25:
                    score = prio + (3 if ents else 0) + (2 if LINK_CLUE_RE.search(clean_cl) else 0)
                    link_hits[c].append((score, dt, clean_cl[:115]))

    # Supplement with 2025-2026 cninfo IR Q&A (strictly read-only SQLite)
    irqa_links: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if IRQA_DB.exists():
        conn = sqlite3.connect(f"file:{IRQA_DB}?mode=ro", uri=True)
        cur = conn.cursor()
        placeholders = ",".join("?" for _ in target_codes)
        sql = (
            f"SELECT sec_code, trade_date_avail, full_text FROM ir_qa "
            f"WHERE sec_code IN ({placeholders}) AND trade_date_avail >= '2025-06-01' "
            f"AND full_text IS NOT NULL AND length(full_text) > 50 "
            f"ORDER BY trade_date_avail DESC"
        )
        seen_ir = Counter()
        for sec_code, dt_avail, full_text in cur.execute(sql, list(target_codes)):
            if seen_ir[sec_code] >= 3:
                continue
            seen_ir[sec_code] += 1
            nm = code_name.get(sec_code, "")
            peers = _peer_set_for(nm)
            for cl in _extract_stock_clauses(f"{nm}：{str(full_text)[:3500]}", nm, sec_code, 1):
                clean_cl = scrub_text(cl)
                if len(clean_cl) < 18 or not (LINK_CLUE_RE.search(clean_cl) or ORDER_CLUE_RE.search(clean_cl)):
                    continue
                ents = [ENTITY_CANON.get(m.group(0).lower(), m.group(0)) for m in ENTITY_RE.finditer(clean_cl)]
                ents = [e for e in ents if e not in peers and (not nm or e not in nm)]
                for e in set(ents):
                    entity_counts[sec_code][e] += 1
                if len(irqa_links[sec_code]) < 2:
                    irqa_links[sec_code].append((str(dt_avail)[:10], clean_cl[:105]))
        conn.close()

    return order_hits, link_hits, entity_counts, zsxq_post_cnt, irqa_links


def _pick_top_clauses(items: list[tuple[int, str, str]], k: int = 2) -> list[tuple[str, str]]:
    """Select top-k diverse clauses sorted by (priority, date)."""
    ranked = sorted(items, key=lambda x: (-x[0], -int(x[1].replace("-", ""))))
    picked: list[tuple[str, str]] = []
    seen_prefix: set[str] = set()
    for _, dt, cl in ranked:
        sig = re.sub(r"[\W_]+", "", cl)[:18]
        if sig in seen_prefix:
            continue
        seen_prefix.add(sig)
        picked.append((dt, cl))
        if len(picked) >= k:
            break
    return picked


def _build_stock_record(
    code6: str,
    name: str,
    l1_names: dict[str, str],
    l2_names: dict[str, str],
    ov_entry: dict[str, Any] | None,
    bsk_entry: dict[str, Any] | None,
    kb_entry: dict[str, Any] | None,
    scale: dict[str, float | None],
    mainop: dict[str, Any] | None,
    order_hits: list[tuple[int, str, str]],
    link_hits: list[tuple[int, str, str]],
    entities: Counter,
    zsxq_cnt: int,
    irqa_list: list[tuple[str, str]],
    tgb: dict[str, Any] | None,
) -> dict[str, Any]:
    sources: list[str] = []
    if any(v is not None for v in scale.values()):
        sources.append("a_fundamentals_pit")

    # 1. Mainline assignments (buwen_mainline_overrides takes top precedence)
    if ov_entry and ov_entry.get("assignments"):
        raw_asgs = [(a["l1_id"], a["l2_id"], float(a["weight"])) for a in ov_entry["assignments"]]
        sources.append("buwen_overrides")
    else:
        raw_asgs = CURATED_ROSTER[code6][0]

    w_sum = sum(w for _, _, w in raw_asgs)
    assignments = []
    for i, (l1_id, l2_id, w) in enumerate(raw_asgs):
        nw = round(w / w_sum, 4) if w_sum > 0 else round(1.0 / len(raw_asgs), 4)
        assignments.append({
            "l1_id": l1_id,
            "l1_name": l1_names[l1_id],
            "l2_id": l2_id,
            "l2_name": l2_names[l2_id],
            "weight": nw,
        })
    drift = round(1.0 - sum(a["weight"] for a in assignments), 4)
    if abs(drift) > 0:
        assignments[0]["weight"] = round(assignments[0]["weight"] + drift, 4)

    nf = (ov_entry or {}).get("non_fin_facts", {}) if ov_entry else {}

    # 2. Mainline business / order clues (strictly separate report disclosure vs ZSXQ minutes)
    if nf.get("revenue_clue"):
        biz_clue = scrub_text(nf["revenue_clue"])
        if mainop:
            sources.append("a_concept_business_pit")
        if zsxq_cnt > 0:
            sources.append("zsxq")
    else:
        parts = []
        if mainop:
            parts.append(mainop["clue"])
            sources.append("a_concept_business_pit")
        else:
            parts.append("财报未单列该主线业务收入")
        top_ord = _pick_top_clauses(order_hits, k=2)
        if top_ord:
            zsxq_str = "；".join(f"[{dt}]{cl}" for dt, cl in top_ord)
            parts.append(f"知识星球纪要线索({zsxq_cnt}篇聚焦)：{zsxq_str}")
            sources.append("zsxq")
        elif zsxq_cnt > 0:
            parts.append(f"知识星球2025至2026共命中{zsxq_cnt}篇聚焦帖，未见单列具体订单金额")
            sources.append("zsxq")
        else:
            parts.append("知识星球2025至2026聚焦纪要未单列具体订单金额")
        biz_clue = scrub_text("；".join(parts))

    # 3. Named customers / suppliers / stakes + TGB KOL focus
    link_parts = []
    if nf.get("customers_links"):
        link_parts.append(scrub_text(nf["customers_links"]))
    else:
        top_ents = [e for e, _ in entities.most_common(6)]
        top_lnk = _pick_top_clauses(link_hits, k=2)
        if top_ents:
            link_parts.append(f"知识星球与调研高频关联方：{'、'.join(top_ents)}")
        if top_lnk:
            link_parts.append("纪要关联线索：" + "；".join(f"[{dt}]{cl}" for dt, cl in top_lnk))
            if "zsxq" not in sources:
                sources.append("zsxq")
        if irqa_list:
            dt_ir, cl_ir = irqa_list[0]
            link_parts.append(f"互动易/调研({dt_ir})：{cl_ir}")
            sources.append("cninfo_ir_qa")
        if not link_parts:
            link_parts.append("公开公告及知识星球2025至2026聚焦纪要未单列具体实名客户与供应商")

    if tgb:
        kol_str = "、".join(tgb["top_kols"][:3])
        q_part = f"，核心表述：{tgb['quote']}" if tgb["quote"] else ""
        link_parts.append(f"淘股吧游资焦点({tgb['n_kols']}位KOL/{tgb['n_views']}条，最新{tgb['latest_dt']}，如{kol_str}{q_part})")
        sources.append("tgb_kol")
    if bsk_entry:
        sources.append("buwen_stock_knowledge")
    if kb_entry and code6 in ("000818", "600126", "002432", "300766", "600410"):
        sources.append("stock_subsector_kb")

    # 4. Exact physical product, chain position & engineering bottleneck (plain Chinese)
    if nf.get("product_physics"):
        part_work = scrub_text(nf["product_physics"])
    else:
        part_work = scrub_text(CURATED_ROSTER[code6][1])
        if ov_entry and ov_entry.get("buwen_note") and code6 in ("000818", "600126", "002432", "300766", "600410"):
            note_clean = scrub_text(ov_entry["buwen_note"])
            if note_clean and note_clean[:12] not in part_work:
                part_work = scrub_text(f"{part_work}；Buwen核验要点：{note_clean}")

    return {
        "code6": code6,
        "name": name,
        "mainline_assignments": assignments,
        "scale_totals": scale,
        "mainline_biz_clue": biz_clue,
        "customers_suppliers_links": scrub_text("；".join(link_parts)),
        "exact_part_work": part_work,
        "evidence_sources": sorted(set(sources)),
    }


def self_audit(payload: dict[str, Any], l1_names: dict[str, str], l2_names: dict[str, str], tech_l1s: set[str], ov_all: dict[str, Any]) -> None:
    """Hard pre-write audit: zero BJ, valid L1/L2, weight==1.0, overrides aligned, zero valuation terms."""
    stocks = payload["stocks"]
    assert 250 <= len(stocks) <= 420, f"Unexpected stock count: {len(stocks)}"
    val_hits = []
    for code6, rec in stocks.items():
        assert not is_bj(code6), f"BJ code leaked: {code6}"
        assert rec["code6"] == code6 and rec["name"], f"Missing code/name: {code6}"
        asgs = rec["mainline_assignments"]
        assert 1 <= len(asgs) <= 3, f"Bad assignments len for {code6}: {len(asgs)}"
        assert any(a["l1_id"] in tech_l1s for a in asgs), f"No tech_ai L1 on {code6}"
        w_sum = sum(float(a["weight"]) for a in asgs)
        assert abs(w_sum - 1.0) < 1e-4, f"Weight sum != 1.0 for {code6}: {w_sum}"
        for a in asgs:
            assert a["l1_id"] in l1_names and a["l2_id"] in l2_names, f"Unknown taxonomy ID in {code6}: {a}"
            assert a["l1_name"] == l1_names[a["l1_id"]] and a["l2_name"] == l2_names[a["l2_id"]]
        for field in ("mainline_biz_clue", "customers_suppliers_links", "exact_part_work"):
            txt = rec[field]
            assert txt and len(txt) >= 10, f"Empty/short {field} on {code6}"
            m = FORBIDDEN_VAL_PAT.search(txt)
            if m:
                val_hits.append((code6, field, m.group(0)))
    assert not val_hits, f"Forbidden valuation terms detected: {val_hits[:10]}"

    # Ensure every tech_ai override is present and exclude_l1 is respected
    for c, ov in ov_all.items():
        if any(a["l1_id"] in tech_l1s for a in ov.get("assignments", [])):
            assert c in stocks, f"Missing tech_ai override {c} {ov.get('name')}"
            excl = set(ov.get("exclude_l1", []))
            got_l1s = {a["l1_id"] for a in stocks[c]["mainline_assignments"]}
            assert not (excl & got_l1s), f"Exclude violation on {c}: {excl & got_l1s}"


def main() -> None:
    t0 = time.time()
    l1_names, l2_names, l2_to_l1, tech_l1s, l2_kws, ov_all, bsk_map, kb_stocks = load_taxonomy_and_overrides()
    target_codes = set(CURATED_ROSTER.keys())
    # Ensure all tech_ai overrides are in target_codes
    for c, ov in ov_all.items():
        if any(a["l1_id"] in tech_l1s for a in ov.get("assignments", [])):
            target_codes.add(c)

    active_codes, fund_names, scales = load_active_and_fundamentals(target_codes)
    # Filter strictly to active non-BJ stocks and ensure override assignments still touch tech_ai
    valid_codes = []
    for c in sorted(target_codes):
        if is_bj(c) or (c not in active_codes and c not in ov_all):
            continue
        if c in ov_all and ov_all[c].get("assignments"):
            if not any(a["l1_id"] in tech_l1s for a in ov_all[c]["assignments"]):
                continue
        valid_codes.append(c)
    dropped = sorted(target_codes - set(valid_codes))
    if dropped:
        print(f"[WARN] Dropped non-active codes: {dropped}")

    roster_l2s = {}
    for c in valid_codes:
        if c in ov_all and ov_all[c].get("assignments"):
            roster_l2s[c] = [a["l2_id"] for a in ov_all[c]["assignments"]]
        else:
            roster_l2s[c] = [a[1] for a in CURATED_ROSTER[c][0]]

    mainop_map, mp_names = load_mainop_disclosures(set(valid_codes), l2_kws, roster_l2s)
    tgb_map = load_tgb_kol_focus(set(valid_codes))

    code_name = {}
    for c in valid_codes:
        code_name[c] = (
            fund_names.get(c)
            or (ov_all[c]["name"] if c in ov_all else None)
            or mp_names.get(c)
            or (bsk_map[c].get("name") if c in bsk_map else None)
            or c
        )

    order_hits, link_hits, entity_counts, zsxq_cnt, irqa_links = extract_zsxq_and_irqa_clues(set(valid_codes), code_name)

    stocks_out: dict[str, dict[str, Any]] = {}
    l1_cov, l2_cov = Counter(), Counter()
    dual_cnt = 0
    for c in valid_codes:
        rec = _build_stock_record(
            code6=c,
            name=code_name[c],
            l1_names=l1_names,
            l2_names=l2_names,
            ov_entry=ov_all.get(c),
            bsk_entry=bsk_map.get(c),
            kb_entry=kb_stocks.get(c),
            scale=scales.get(c, {"rev_2025_yi": None, "np_2025_yi": None, "rev_2026q3_yi": None, "np_2026q3_yi": None}),
            mainop=mainop_map.get(c),
            order_hits=order_hits.get(c, []),
            link_hits=link_hits.get(c, []),
            entities=entity_counts.get(c, Counter()),
            zsxq_cnt=zsxq_cnt.get(c, 0),
            irqa_list=irqa_links.get(c, []),
            tgb=tgb_map.get(c),
        )
        stocks_out[c] = rec
        if len(rec["mainline_assignments"]) >= 2:
            dual_cnt += 1
        seen_l1 = set()
        for a in rec["mainline_assignments"]:
            if a["l1_id"] in tech_l1s:
                if a["l1_id"] not in seen_l1:
                    l1_cov[a["l1_id"]] += 1
                    seen_l1.add(a["l1_id"])
                l2_cov[a["l2_id"]] += 1

    payload = {
        "schema_version": "1.1.0",
        "cluster": "tech_ai",
        "generated_at": "2026-12-14",
        "counts": {
            "total_stocks": len(stocks_out),
            "multi_mainline_stocks": dual_cnt,
            "l1_coverage": dict(sorted(l1_cov.items())),
            "l2_coverage": dict(sorted(l2_cov.items())),
        },
        "stocks": stocks_out,
    }
    self_audit(payload, l1_names, l2_names, tech_l1s, ov_all)

    tmp_path = OUT_JSON.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, OUT_JSON)
    print(f"[PASS] Wrote {OUT_JSON} ({len(stocks_out)} stocks, {dual_cnt} multi-mainline) in {time.time()-t0:.1f}s")
    for l1_id in sorted(tech_l1s):
        print(f"  L1 {l1_id} ({l1_names[l1_id]}): {l1_cov[l1_id]} stocks")
    for l2_id, cnt in sorted(l2_cov.items()):
        print(f"    L2 {l2_id} ({l2_names[l2_id]}): {cnt}")


if __name__ == "__main__":
    main()
