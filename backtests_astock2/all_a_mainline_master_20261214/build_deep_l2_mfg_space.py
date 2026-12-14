#!/opt/homebrew/bin/python3.13
"""Build 2026 active deep non-financial L2 fundamental KB for mfg_space cluster (+ BCI)."""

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
WORK_DIR = ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"
DATA_DIR = ROOT / "sim-portfolio/data"

TAXONOMY_PATH = WORK_DIR / "mainline_taxonomy_v1.json"
OVERRIDES_PATH = DATA_DIR / "mainline_master/buwen_mainline_overrides.json"
ROB_KB_PATH = DATA_DIR / "stock_subsector_kb.json"
ROB_VERDICT_PATH = DATA_DIR / "robotics_2d_core_verdict_20261214.json"
ROB_ROSTER_PATH = DATA_DIR / "robotics_core_roster_20261214.md"

FUND_PATH = DATA_DIR / "a_fundamentals_pit_2015_2026.parquet"
CONCEPT_BIZ_PATH = DATA_DIR / "a_concept_business_pit.parquet"
ZSXQ_PATH = DATA_DIR / "zsxq_unified_ssot_pit.parquet"
TGB_PATH = DATA_DIR / "tgb_kol_structured_views.parquet"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"

OUT_PATH = WORK_DIR / "deep_l2_mfg_space_2026.json"
GENERATED_AT = "2026-12-14"

FIN_BAN_RE = re.compile(
    r"(?:(?<![A-Za-z])(?:PE|PS|PB|ROE|EBITDA)(?![A-Za-z])|毛利率|毛利|净利率|市盈率|市盈|市净率|市净|市销率|市销|目标价|买入评级|增持评级|强烈推荐|继续推荐|重大推荐)",
    re.IGNORECASE,
)
FIN_CLAUSE_RE = re.compile(
    r"[^，。；;\n]*(?:(?<![A-Za-z])(?:PE|PS|PB|ROE|EBITDA)(?![A-Za-z])|毛利率|毛利|净利率|市盈率|市盈|市净率|市净|市销率|市销|目标价|买入评级|增持评级|强烈推荐|继续推荐|重大推荐|估值\d+)[^，。；;\n]*[，。；;]?",
    re.IGNORECASE,
)
ASCII_RE = re.compile(r"^[A-Za-z0-9\-\+\./\s]+$")


def is_valid_code6(code: Any) -> bool:
    s = str(code or "").strip()
    if len(s) != 6 or not s.isdigit():
        return False
    if s[0] in ("8", "4") or s[:2] == "92":
        return False
    return True


def sanitize_text(text: str, max_len: int = 380) -> str:
    if not text:
        return ""
    t = re.sub(r"\s+", " ", str(text)).strip()
    t = FIN_CLAUSE_RE.sub("", t)
    t = FIN_BAN_RE.sub("", t)
    t = re.sub(r"[，,；;]{2,}", "，", t)
    t = re.sub(r"\s+", " ", t).strip(" ，,；;")
    if len(t) > max_len:
        t = t[: max_len - 1].rstrip(" ，,；;") + "。"
    return t


def normalize_assignments(
    raw_items: list[tuple[str, str, float]],
    l1_names: dict[str, str],
    l2_names: dict[str, str],
    l2_parent: dict[str, str],
) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], float] = defaultdict(float)
    for l1_id, l2_id, w in raw_items:
        if l2_id not in l2_names:
            raise ValueError(f"Unknown l2_id: {l2_id}")
        real_l1 = l2_parent[l2_id]
        if l1_id != real_l1:
            l1_id = real_l1
        merged[(l1_id, l2_id)] += max(0.01, float(w))
    ranked = sorted(merged.items(), key=lambda x: -x[1])[:3]
    tot = sum(w for _, w in ranked)
    ws = [round(w / tot, 2) for _, w in ranked]
    diff = round(1.0 - sum(ws), 2)
    ws[0] = round(ws[0] + diff, 2)
    return [
        {
            "l1_id": l1_id,
            "l1_name": l1_names[l1_id],
            "l2_id": l2_id,
            "l2_name": l2_names[l2_id],
            "weight": w,
        }
        for ((l1_id, l2_id), _), w in zip(ranked, ws)
    ]


def map_robotics_l2(sub_std: str, sub_l2: str, exact_work: str) -> str:
    blob = f"{sub_std} {sub_l2} {exact_work[:120]}"
    if any(
        k in blob
        for k in [
            "数采", "训练场", "电子皮肤", "触觉", "力传感", "六维力", "3D视觉",
            "视觉检测", "IMU", "陀螺仪", "编码器", "旋转变压器", "电涡流", "光电",
            "传感器", "数据采集", "遥操", "测试装备", "测试系统", "电子手套",
        ]
    ):
        return "L2_ROB_DATA_TEST_SENSOR"
    if any(
        k in blob
        for k in [
            "端侧大脑", "大脑", "域控", "开发板", "世界模型", "3D仿真", "仿真",
            "具身大模型", "操作系统", "一站式打样", "PCB", "电路板", "线束",
            "连接器", "算力模组", "算力平台", "嵌入式计算", "芯片", "时空大模型",
            "培训", "运动控制平台", "控制P",
        ]
    ):
        return "L2_ROB_BRAIN_SOFTWARE"
    if any(
        k in blob
        for k in [
            "整机本体", "总装代工", "人形机器人本体", "整机ODM", "四足", "机器狗",
            "工业机器人与系统集成", "协作机器人", "体验馆", "特种巡检", "服务人形",
        ]
    ):
        return "L2_ROB_BODY_OEM"
    return "L2_ROB_CORE_HARDWARE"


def infer_robotics_secondary_l2(
    kb_entry: dict[str, Any],
    mainop_str: str,
    board: str,
) -> tuple[str, str] | None:
    sw2 = str(kb_entry.get("sw2") or "")
    zp = str(kb_entry.get("zsxq_primary") or "")
    blob = f"{sw2} {board} {mainop_str[:160]} {zp}"
    if any(k in blob for k in ["汽车零部件", "乘用车", "商用车", "底盘", "转向", "制动", "轮胎", "汽配", "内饰", "座椅", "热管理", "空调压缩机"]):
        if any(k in blob for k in ["智驾", "座舱", "激光雷达", "线控", "车载镜头", "毫米波"]):
            return ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT")
        return ("ML_AUTO_EV_AD", "L2_AUTO_PARTS")
    if any(k in blob for k in ["消费电子", "果链", "手机", "光学", "声学", "面板", "折叠屏"]):
        return ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD")
    if any(k in blob for k in ["光模块", "CPO", "AI服务器", "覆铜板", "液冷", "高速铜缆"]):
        return ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL" if "PCB" in blob or "覆铜板" in blob else "L2_OAI_COOLING_POWER")
    if any(k in blob for k in ["电池", "锂电", "负极", "正极", "电解液", "隔膜", "电芯"]):
        return ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS")
    if any(k in blob for k in ["工程机械", "挖机", "叉车", "液压", "起重机"]):
        return ("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION")
    if any(k in blob for k in ["机床", "数控", "刀具", "工控", "自动化设备", "PLC", "变频器", "伺服"]):
        return ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO")
    if any(k in blob for k in ["商业航天", "卫星", "火箭", "航空航天"]):
        return ("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT")
    if any(k in blob for k in ["PEEK", "改性塑料", "聚氨酯", "化工", "橡胶", "化学制品", "高分子", "膜材料"]):
        return ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT")
    if any(k in blob for k in ["储能", "电网", "变压器", "逆变器", "光伏"]):
        return ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE" if "储能" in blob else "L2_SG_GRID_EXPORT")
    if any(k in blob for k in ["家电", "制冷", "压缩机", "厨电"]):
        return ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_HOME_APPL")
    if any(k in blob for k in ["芯片", "半导体", "MCU", "功率半导体", "CIS", "射频"]):
        return ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG")
    if any(k in blob for k in ["稀土", "永磁", "钕铁硼", "磁性材料"]):
        return ("ML_RAREEARTH_MINOR_METAL", "L2_RE_RAREEARTH_MAG")
    return None


# Curated core stocks: code6 -> ([(l1_id, l2_id, weight), ...], exact_part_work, link_hint)
CURATED_CORE: dict[str, tuple[list[tuple[str, str, float]], str, str]] = {
    # === 1. 商业航天与卫星互联网 (ML_COMMERCIAL_SPACE) ===
    "600118": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 1.0)], "小卫星与微小卫星整星研制总装及星载应用系统核心平台，负责低轨通信与遥感卫星平台制造及组网交付。", "控股股东为中国空间技术研究院(航天五院)，深度绑定国家星网工程与低轨星座研制任务。"),
    "600879": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.7), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.3)], "制造运载火箭及卫星箭载测控通信、惯性导航、机电组件与星载激光通信设备，是火箭与卫星电子配套主力。", "隶属航天科技集团九院，核心配套长征系列运载火箭及低轨卫星组网任务。"),
    "000901": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.6), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.4)], "主营汽车电子仪表与传感器，依托航天科工三院背景承担航天惯性导航、加速度计及卫星配套应用产品。", "实控人为中国航天科工集团(三院体系)，汽车电子配套海外及国内主机厂。"),
    "000547": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.6), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.4)], "布局天目一号商业气象遥感星座运营及电子蓝军、微系统装备，负责低轨商业遥感数据与空天电磁测试。", "隶属航天科工集团体系，下游覆盖气象部门、商业遥感数据用户与军工科研院所。"),
    "688818": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.7), ("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.3)], "专注宇航电源与空间太阳电池阵、星载锂电池及电源控制器，解决卫星与太空算力在轨长期发电与配电瓶颈。", "中国电科体系宇航电源核心平台，深度配套低轨通信星座与各类航天器能源系统。"),
    "301005": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.45), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.3), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.25)], "由汽车高强度紧固件跨界切入商业火箭箭体结构件、壳段、整流罩与燃料贮箱制造，并向人形机器人紧固件延伸。", "面向国内头部民营商业液体火箭厂商批量交付箭体结构件，主业配套汽车零部件客户。"),
    "688102": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.55), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.25), ("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.2)], "生产液体火箭发动机推力室内壁高强高导铜铬锆合金材料，同时供货医疗CT球管与可控核聚变偏滤器铜合金件。", "供货国内主流商业液体火箭发动机厂商推力室内壁材料，解决火箭燃烧室极端高温导热难题。"),
    "002149": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.5), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.25), ("ML_RAREEARTH_MINOR_METAL", "L2_RE_MINOR_STRAT", 0.25)], "主营稀有金属钛合金、铌合金、钽钨制品，为商业火箭发动机喷管、航天耐高温结构及核聚变装置提供特种金属材料。", "隶属西北有色金属研究院体系，配套航空航天、商业火箭与核能装备厂商。"),
    "301232": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.5), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.5)], "主营高强度风电叶片预埋螺套及航空航天高温合金紧固件、火箭发动机精密连接件，解决极端载荷结构紧固问题。", "覆盖风电整机厂并切入商业航天火箭发动机及航空燃机精密紧固件配套。"),
    "603698": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.6), ("ML_CHEMICAL_MATERIALS", "L2_CHM_BASIC_FIBER", 0.4)], "主营航天粉煤加压气化装置，依托航天科技一院流体控制与低温推进技术背景受到商业火箭发射场与推进系统关注。", "控股股东为中国运载火箭技术研究院(航天一院)，主业客户覆盖大型煤化工企业。"),
    "600343": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.65), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.35)], "依托航天科技六院液体火箭发动机流体技术，主营特种泵、电机与液力变矩器，市场聚焦其火箭动力核心院所背景。", "控股股东为航天推进技术研究院(航天六院)，主业覆盖石化、市政及工程机械流体配套。"),
    "300900": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.45), ("ML_DEFENSE_MILITARY", "L2_DEF_AERO_MISSILE", 0.35), ("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.2)], "生产航空航天复合材料结构件、工装模具、无人机机体与商业火箭贮箱/壳体复材部件，降低飞行器结构重量。", "配套航空主机厂、国内商业火箭企业及无人机机体项目。"),
    "301517": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.55), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.45)], "生产宇航级电连接器与高速互连组件，装在卫星与火箭内部各分系统之间，保障太空强辐射高振动环境信号不断连。", "重点配套国家低轨卫星星座及航天航空军工总体单位。"),
    "001270": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.65), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.35)], "研发星载与机载相控阵T/R芯片（功率放大器/移相器/衰减器），是低轨宽带通信卫星相控阵天线的核心射频芯片。", "核心供货低轨卫星通信载荷总体院所及雷达装备厂商。"),
    "688270": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.65), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.35)], "生产星载抗辐照射频收发芯片、高速ADC/DAC与宇航电源管理芯片，支撑低轨卫星通信载荷轻量化与长寿命在轨运行。", "配套国内低轨卫星星座有效载荷与特种通信整机厂。"),
    "688375": ([("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.5), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.5)], "生产有源相控阵T/R组件与射频模块，装在低轨卫星载荷与有源相控阵雷达前端，负责高频波束赋形与收发放大。", "隶属中国电科55所体系，覆盖卫星载荷、军用雷达及通信基站射频客户。"),
    "300762": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.65), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.35)], "研制低轨卫星通信载荷基带、星载路由器与地面信关站核心网设备，解决卫星天地宽带接入与星上路由交换难题。", "深度参与千帆星座(G60)及国内低轨卫星宽带通信载荷与地面站研制。"),
    "688387": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.7), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.3)], "推动5G NTN卫星互联网标准并研制星载基站、地面信关站及手机直连卫星核心网设备，打通地面移动网与低轨卫星融合。", "隶属中国信科集团，深度对接国内低轨卫星运营商与三大电信运营商。"),
    "300136": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.5)], "主营消费电子精密天线与连接器，同时切入海外与国内低轨卫星地面接收终端天线、高频连接器及射频组件供应。", "主业绑定北美消费电子大客户，并进入低轨卫星地面终端与射频连接供应链。"),
    "601698": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 1.0)], "国内高通量通信卫星空间段运营商，运营中星与亚太系列通信卫星资源，提供航空机载、海事与偏远地区卫星宽带服务。", "隶属航天科技集团，掌握稀缺卫星轨位与频谱资源，服务政企、民航及广电客户。"),
    "002465": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.45), ("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.25), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.3)], "生产北斗导航基带射频芯片、手机直连卫星通信芯片模组及低空监视通信终端，覆盖星地通导一体化硬件。", "服务特种通信、消费终端手机厂商及低空空域通导监项目。"),
    "300045": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.7), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.3)], "研发天通卫星通信基带芯片及低轨卫星终端模组，解决智能手机、车载及手持终端无地面信号时的卫星直连通话需求。", "配套国内头部智能手机厂商卫星通信模组及特种卫星终端客户。"),
    "002792": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.65), ("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.35)], "生产卫星地面站相控阵天线、动中通卫星终端天线及5G-A通感一体基站天线，解决卫星与低空高速移动波束跟踪问题。", "下游涵盖国内外电信运营商、卫星通信运营方与低空通感基建客户。"),
    "688418": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.75), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.25)], "研制卫星核心网系统、天通及低轨卫星地面信关站交换设备，承担卫星入网认证、语音数据路由与星地协议转换。", "承建国内多套卫星核心网项目，对接卫星运营商与海外电信客户。"),
    "688568": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.6), ("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.4)], "构建空天大数据数字地球平台与低空空域飞行服务管理系统，把遥感卫星数据与低空三维航路调度可视化落地。", "背靠中科院空天院，服务特种部门、地方政府低空管服平台与商业遥感用户。"),
    "688066": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.8), ("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.2)], "发射并运营女娲星座商业SAR雷达遥感卫星，提供全天候地表形变监测与遥感影像云服务。", "自建商业SAR卫星星座，服务应急管理、水利、自然资源及海外遥感订单。"),
    "605598": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.55), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT", 0.45)], "主营全球岩土工程地基处理，通过控股伏曦炘空切入卫星太阳翼钙钛矿电池与宇航级电源系统，形成太空光伏映射。", "海外岩土基建覆盖东南亚中东，卫星能源子公司对接国内商业卫星整星厂。"),
    "600498": ([("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.45), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.55)], "主营光通信系统、空芯光纤及算力服务器，深度参与低轨卫星星间激光通信与天地光网络承载设备研制。", "隶属中国信科集团，绑定三大电信运营商及国内低轨卫星通信组网项目。"),
    # === 2. 低空经济与eVTOL (ML_LOW_ALTITUDE_EVTOL) ===
    "002085": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.55), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.45)], "主营汽车轻量化铝合金轮毂镁合金件，并拥有钻石飞机通航整机制造与eVTOL电动垂直起降研发产线，具备适航制造底座。", "钻石飞机畅销欧美通航培训市场，汽车轻量化件配套全球主流新能源车企。"),
    "001696": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.6), ("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.4)], "旗下宗申航发量产中小型航空活塞发动机，为中大型工业无人机与轻型通航飞行器提供高功重比动力心脏。", "航发子公司配套彩虹等中大型无人机平台，主业覆盖通机与摩托车动力总成。"),
    "688070": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 1.0)], "专注工业级垂直起降固定翼无人机整机及无人值守机库系统，用于低空巡检、测绘、应急与低空政务飞行作业。", "服务能源管道巡检、应急测绘、地方低空示范区政务飞行采购。"),
    "000099": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 1.0)], "国内最大通用航空直升机运营商，承担海上石油通勤、应急救援与城市低空摆渡，率先卡位eVTOL商业化航线运营。", "隶属中信集团，长期服务中海油等海上油气平台并对接头部eVTOL整机厂试飞合作。"),
    "300681": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.45), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.55)], "主营新能源汽车集成电驱动总成与电源系统，延伸研发高功率密度eVTOL电动航空电机与电控驱动系统。", "新能源汽车电驱配套主流自主车企，并与头部eVTOL厂商合作航空电驱。"),
    "300411": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.55), ("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.45)], "主营地铁隧道通风系统与核电通风设备，与清华大学合作推进eVTOL涵道风扇飞行汽车推进系统研发。", "主业配套轨道交通与核电工程，低空涵道推进系统推进样机试验。"),
    "600212": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.55), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.45)], "主营新能源重卡超充桩与储能设备，并拥有中大型重载工业无人直升机研发制造业务，用于低空物流与应急投送。", "重载无人机对接应急救援与特种物流，充电储能设备配套商用车运营商。"),
    "688631": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.8), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.2)], "国内民航空管自动化系统绝对龙头，开发天牧低空飞行服务管理平台，解决成千上万架低空飞行器航路规划与防撞调度难题。", "隶属中国电科28所，覆盖国内绝大部分民航空管局及多个省市低空飞行服务平台项目。"),
    "000801": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.55), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.45)], "生产空管二次雷达、ADS-B低空监视设备、无人机防撞系统及机载航电，是低空空域监视与防碰撞硬件主力。", "深度配套民航空管系统、通航机场及低空试验区监视基建。"),
    "688522": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.7), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.3)], "专注全极化有源相控阵气象与低空探测雷达，能精准识别低空微小无人机目标与低空风切变气象风险。", "覆盖各地气象局、机场低空监视及低空防务反制采购需求。"),
    "600990": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.55), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.45)], "生产空管一次/二次雷达、低空警戒雷达与反无人机探测系统，承担低空空域安全监测与黑飞拦截感知。", "隶属中国电科38所，配套民航空管与低空安防监管部门。"),
    "301091": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.3)], "承担深圳等核心城市低空空域数字孪生、低空起降场网络规划与智能网联车路云一体化基建设计。", "深圳国资控股，深度绑定深圳及大湾区低空经济基础设施规划与系统建设。"),
    "301505": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.6), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT", 0.4)], "开展城市空间与低空起降基础设施规划、低空航路勘察设计及低空政务应用场景落地服务。", "苏州国资背景，承接长三角地区低空起降点与基础设施前期规划项目。"),
    "600580": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.35), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.35), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.3)], "全球工业电机龙头，同时推进航空电推进系统（eVTOL电机电控）与仿生机器人无框电机/关节模组研发。", "与中国商飞及头部eVTOL厂商合作航空电驱，并向具身机器人及工业自动化客户供货。"),
    "603085": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.45), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.55)], "主营乘用车轻量化座椅与商用航空客舱座椅，凭借轻量化碳纤维航空座椅适航资质切入eVTOL低空飞行器座舱配套。", "航空座椅供货空客/波音/商飞体系，汽车座椅配套上汽及新能源车企。"),
    "000420": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.4), ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT", 0.6)], "主营粘胶长丝并布局大丝束碳纤维复材，为无人机机体、低空飞行器结构件与风电叶片提供低成本轻量化碳纤维原料。", "控股体系具备全国领先碳纤维原丝产能，下游对接无人机、低空结构件与风电叶片厂。"),
    "688297": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.4), ("ML_DEFENSE_MILITARY", "L2_DEF_AERO_MISSILE", 0.6)], "研制翼龙系列大型固定翼长航时无人机系统，同时拓展应急通信、人工增雨与中大型低空货运无人机场景。", "隶属航空工业集团，产品广泛出口海外并服务国内应急救灾与低空物流。"),
    "002389": ([("ML_LOW_ALTITUDE_EVTOL", "L2_LA_EVTOL_DRONE", 0.4), ("ML_DEFENSE_MILITARY", "L2_DEF_AERO_MISSILE", 0.6)], "研制彩虹系列中大型无人机与低空航空物探、森防巡检无人机，兼营光学膜与锂电隔膜材料。", "隶属航天科技集团十一院，无人机覆盖海外防务及国内民用低空作业。"),
}


CURATED_CORE.update({
    # === 3. 固态电池与锂电材料 (ML_SOLID_LITHIUM_BATTERY) ===
    "300750": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.5), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.3), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.2)], "全球动力与储能电芯龙头，量产麒麟/神行超充电池、天恒储能系统并推进全固态硫化物电池与钠离子电池产业化。", "配套全球几乎所有主流新能源车企及海内外大型独立储能电站项目，上下游议价力极强。"),
    "300014": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.45)], "生产大圆柱动力电池、大容量磷酸铁锂储能电芯及消费锂电池，并推进固态电池中试线建设。", "储能电芯全球排名前列，乘用车大圆柱电池对接宝马等海外及国内车企。"),
    "002074": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.45)], "动力与储能电芯厂商，发布金石全固态硫化物电池技术并建中试线，突破高能量密度与针刺热安全瓶颈。", "大众汽车为第一大股东，乘用车与储能电芯配套国内外车企与电网储能。"),
    "300207": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.5), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.3), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.2)], "消费电子锂电池PACK龙头并拓展动力电芯与储能电芯，推进聚合物与硫化物半固态/全固态电芯研发。", "消费电池绑定全球头部手机及AI硬件大厂，动力电芯配套理想、吉利、雷诺等车企。"),
    "300450": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.75), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.25)], "全球锂电整线装备龙头，交付全固态电池干法混料涂布、等静压致密化、叠片及化成分容整线设备，解决固态电芯量产良率瓶颈。", "核心客户覆盖全球头部动力电池厂及海外电池新势力，拿下多条固态电池中试整线订单。"),
    "301662": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.7), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.3)], "专注锂电池粉体物料自动化处理产线与固态电池干法电极前段混料纤维化设备，解决电极粉体均匀分散与防污染输送难题。", "覆盖国内主流锂电池及正负极材料大厂，2025至2026年固态电池干法电极设备订单放量。"),
    "688559": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.65), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.35)], "生产锂电高速激光制片/焊接设备及固态电池锂金属负极辊压、复合集流体激光加工装备，同时布局光伏激光设备。", "绑定全球动力电池厂与固态电池研发团队，斩获海外及国内固态产线设备订单。"),
    "688499": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.7), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.3)], "提供锂电中后段装配及固态电池干法电极、硫化物电解质涂布、高压化成分容与整线自动化装备。", "配套头部动力电池企业及新能源车企自建固态电池中试线。"),
    "688155": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)], "主营动力电池模组PACK自动化产线并携手固态电池初创团队研发干法电极与固态电芯装配设备。", "长期深度服务头部锂电池大厂与德系新能源整车工厂自动化产线。"),
    "688518": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.6), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.4)], "专注动力与储能电池精密激光焊接成套设备，延伸至全固态电池电芯封装与集流体激光焊接工艺。", "核心客户为头部动力及储能电池厂商与新能源汽车电驱结构件企业。"),
    "688006": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.6), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.4)], "锂电后段充放电化成分容检测设备龙头，推出适配固态电池的高温加压化成夹具与检测系统。", "深度绑定日韩欧美及国内一线动力电池厂商后段设备采购。"),
    "300285": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.4), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.35), ("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.25)], "电子陶瓷粉体平台型龙头，生产氧化锆固态电解质粉体、MLCC介质粉、陶瓷封装基板及航天陶瓷功能材料。", "固态电解质粉体送样头部电池厂，MLCC粉体与催化材料覆盖全球主流电子与汽车客户。"),
    "688778": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.45)], "钴酸锂与高镍三元正极龙头，并采用气相法量产硫化锂与卤化物固态电解质关键前驱体，切入全固态电池核心原料环节。", "消费锂电正极供货全球头部手机电池厂，硫化锂与固态正极送样国内外一线动力电池厂。"),
    "603659": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.6), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.4)], "一体化布局人造石墨负极、涂覆隔膜、基膜、涂布机设备及固态电池硅碳负极、复合集流体与干法涂布装备。", "核心绑定全球一线动力及消费锂电池龙头，涂布机与涂覆隔膜市占率居行业前列。"),
    "002812": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.65), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.35)], "全球湿法锂电隔膜龙头，布局高纯硫化锂与硫化物固态电解质膜中试产线，应对液态向固态迭代风险。", "湿法隔膜覆盖全球主要动力与储能电池大厂，固态电解质膜已向下游送样验证。"),
    "002709": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.7), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.3)], "全球锂电电解液与六氟磷酸锂一体化龙头，同时研发硫化物与氧化物固态电解质材料及双氟磺酰亚胺锂添加剂。", "电解液与锂盐深度绑定国内外一线动力及储能电池巨头。"),
    "301358": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 1.0)], "全球磷酸铁锂正极材料出货量第一，量产高压实密度四代磷酸铁锂正极，满足快充动力与长循环大储电芯能量密度要求。", "下游高度绑定头部动力与储能电池龙头，产能与出货规模居全球首位。"),
    "300432": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.25), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.2)], "草酸亚铁工艺高压实磷酸铁锂正极核心供应商，同时生产汽车精密电驱动零件并切入机器人关节减速器与电驱部件。", "高压实磷酸铁锂正极深度配套一线动力电池龙头，汽车及机器人精密件对接头部整机厂。"),
    "300073": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.45)], "高镍三元正极出口龙头，率先批量供货超高镍固态正极与氧化物/硫化物固态电解质材料，用于半固态及全固态电芯。", "正极材料大量出口日韩欧美动力电池厂，固态正极配套国内头部固态电池项目。"),
    "688005": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.65), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.35)], "高镍三元正极、磷酸锰铁锂及钠电正极龙头，同步研发适配全固态电池的高镍正极与硫化物固态电解质。", "深度绑定国内外头部动力电池厂商并在韩国建设海外正极产能。"),
    "300037": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_CHEMICAL_MATERIALS", "L2_CHM_FLUORINE_AGRI", 0.45)], "主营锂电电解液及高端有机氟精细化学品（含半导体及数据中心冷却用全氟聚醚/电子氟化液），双轮驱动。", "电解液供货全球一线车企电池厂，含氟冷却液切入半导体及AIDC液冷供应链。"),
    "300568": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.7), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.3)], "干湿法锂电隔膜核心厂商，海外产能推进快，同步研发固态电解质复合涂覆隔膜。", "隔膜配套LG、三星等海外电池大厂及国内一线动力与储能电池客户。"),
    "301511": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.45)], "主营锂电负极集流体极薄铜箔，并放量供应AI服务器高速覆铜板用HVLP4超低轮廓电子电路铜箔。", "锂电铜箔配套头部电池厂，HVLP高端铜箔切入AI服务器高速CCL覆铜板大厂。"),
    "301217": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.45)], "同时生产锂电铜箔与高频高速PCB用RTF/HVLP电子铜箔，解决锂电池高能量密度集流与AI服务器高频信号损耗难题。", "背靠铜陵有色铜资源，对接国内主流覆铜板厂与动力电池客户。"),
    "688388": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.75), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.25)], "极薄锂电铜箔龙头，同步研发适配固态电池的复合集流体与抗腐蚀特种合金铜箔。", "核心配套全球头部动力及储能电池厂商。"),
    "603200": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.75), ("ML_SOE_MA_ENV_HYDROGEN", "L2_SME_ENV_HYDROGEN", 0.25)], "原水处理环保企业，依托中科院硅酸盐所团队切入LLZO氧化物固态电解质粉体、硅碳负极与介孔碳材料量产。", "氧化物固态电解质粉体向国内多家电池厂及车企送样并建设吨级产线。"),
    "603663": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.65), ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT", 0.35)], "主营电熔氧化锆及海绵锆，凭借上游锆矿化学提纯优势切入氧化锆系与卤化物固态电池电解质原料供应。", "氧化锆原料覆盖陶瓷、耐材及固态电解质初创和电池企业。"),
    "002407": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.45)], "六氟磷酸锂核心大厂，同时布局钠离子电池、电子级氢氟酸与六氟磷酸钠，受益锂盐涨价与钠电储能放量。", "六氟磷酸锂供货海内外头部电解液与电池企业，电子级氢氟酸切入半导体晶圆厂。"),
    "002460": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 0.65), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_SOLID_EQUIP", 0.35)], "全球锂矿与锂盐加工龙头，并向下游延伸金属锂负极与固态电芯制造，掌握固态电池金属锂原料关键卡位。", "在全球拥有澳矿、阿根廷盐湖与非洲锂矿权益，金属锂负极与固态电池配套车企及储能。"),
    "002466": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 1.0)], "控股全球品位最高锂辉石格林布什矿山并参股SQM盐湖，生产电池级碳酸锂与氢氧化锂，是锂资源端低成本标杆。", "掌控澳洲格林布什锂矿核心上游资源，下游供货海内外一线正极与电池厂。"),
    "000792": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 0.65), ("ML_CHEMICAL_MATERIALS", "L2_CHM_FLUORINE_AGRI", 0.35)], "依托青海察尔汗盐湖资源，生产氯化钾化肥与低成本盐湖提锂碳酸锂，具备极低现金提锂成本护城河。", "中国盐湖集团核心上市平台，掌控察尔汗盐湖钾锂资源。"),
    "002240": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 1.0)], "主营锂辉石采选与电池级碳酸锂、氢氧化锂、金属锂生产，四川业隆沟与津巴布韦萨比星锂矿持续放量。", "与全球头部动力电池厂及车企签有长期锂盐承购协议。"),
    "002738": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 0.6), ("ML_RAREEARTH_MINOR_METAL", "L2_RE_MINOR_STRAT", 0.4)], "控股津巴布韦Bikita锂矿并垄断全球主要铯铷矿源，生产电池级锂盐与特种铯铷盐，同时拓展非洲铜锗矿产。", "自有非洲锂矿与加拿大铯矿资源，锂盐供货国内头部正极与电池大厂。"),
    "002756": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 0.7), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.3)], "江西宜春锂云母提锂低成本龙头，兼营不锈钢特种棒线材，自有化山瓷石矿保障云母碳酸锂原料自给。", "自有宜春高品位锂云母矿，向国内主流电池与正极材料厂供货碳酸锂。"),
    "001203": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 0.65), ("ML_COPPER_ALUMINUM", "L2_CA_COPPER_BASE", 0.35)], "原铁矿石采选企业，高调切入湖南鸡脚山与四川加达大型锂矿开发建设，成为新增大型原生锂矿弹性标的。", "自有内蒙铁矿与湖南/四川大型锂矿探采矿权，锂矿采选冶产能推进落地。"),
    "000408": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 0.45), ("ML_COPPER_ALUMINUM", "L2_CA_COPPER_BASE", 0.3), ("ML_CHEMICAL_MATERIALS", "L2_CHM_FLUORINE_AGRI", 0.25)], "主营青海察尔汗盐湖钾肥与低成本盐湖提锂，并参股西藏巨龙铜矿，兼具盐湖锂、钾肥与铜矿三重资源弹性。", "掌控盐湖钾锂并持股巨龙铜矿30.78%，由紫金体系深度赋能资源开发。"),
    "002192": ([("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM", 1.0)], "控股四川甲基卡134号脉高品位锂辉石矿，并配套锂盐冶炼与锂电设备，是国内稀缺高品位自有锂辉石矿标的。", "控股股东与头部新能源整车电池生态渊源深厚，掌控川西核心锂辉石资源。"),
    # === 4. 储能与电网出海 (ML_STORAGE_GRID_EXPORT) ===
    "300274": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.65), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.35)], "全球光伏逆变器与大型构网型储能系统绝对龙头，交付PowerTitan液冷大储整机与高压PCS变流器，解决高比例新能源并网调频与出海交付难题。", "大储与逆变器畅销欧美中东拉美电网级业主，海外订单与品牌渠道壁垒居行业首位。"),
    "688411": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 1.0)], "国内大型电化学储能系统集成龙头，将电芯、BMS电池管理、EMS能量管理与液冷消防集成为电网级储能电站整机并加速出海。", "深度绑定国内五大六小发电央企及海外大型新能源储能开发商。"),
    "605117": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.7), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.3)], "专注户用与工商储混合逆变器、储能电池包及微型逆变器，凭借高性价比离并网技术横扫亚非拉、欧洲与新兴市场缺电刚需。", "海外经销渠道深入巴基斯坦、南非、东南亚、欧洲与拉美户用储能市场。"),
    "688390": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.6), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.4)], "主营户用及工商业光伏并网逆变器、储能逆变器与户用储能电池，解决分布式光伏发储用电能量转换。", "重点覆盖欧洲、澳洲、巴西等全球分布式光储分销市场。"),
    "688717": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.8), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.2)], "专注海外户用与工商业储能逆变器及光储一体机系统，在欧洲高电价与动态电价地区具备成熟渠道与产品口碑。", "核心面向德国、英国、捷克等欧洲户储及工商业储能安装商与分销商。"),
    "300763": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.55), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.45)], "主营组串式光伏逆变器与储能逆变器，配套户用、工商业及地面电站直流转交流并网控制。", "产品行销欧美、拉美、亚太及国内分布式光伏与储能市场。"),
    "300438": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.45)], "主营户用及大型储能磷酸铁锂电芯、消费锂电池并推进固态电池研发，是二线储能电芯弹性代表。", "储能电芯配套国内外大型储能集成商与户储逆变器品牌客户。"),
    "002150": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.75), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.25)], "专注北美及海外商用光伏逆变器与大型储能变流器PCS系统，依托美国本土渠道与技术认证吃透北美大储高景气需求。", "隶属正泰体系，北美商用逆变器与储能PCS市占率领先。"),
    "300827": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.65), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.35)], "生产大功率集中式光伏逆变器与构网型储能变流升压一体机PCS，重点发力中东、北美、印度与国内大型源网侧储能。", "绑定国内央国企发电集团及中东、欧美大型光储电站EPC客户。"),
    "002518": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.5), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.5)], "主营数据中心不间断电源UPS/精密空调及光伏储能逆变器与户储一体机，同时受益AIDC配电与海外光储放量。", "数据中心电源覆盖国内互联网及海外算力机房，户储代工与自有品牌覆盖欧洲及新兴市场。"),
    "300693": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.5), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.3), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.2)], "生产模块化储能变流器PCS、电能质量治理装置、直流超充桩及数据中心高压直流配电设备。", "模块化PCS出口欧美工商储市场，充电模块与电能质量设备对接国内外运营商与数据中心。"),
    "688063": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 1.0)], "专注海外户用与工商业储能电池系统（电芯+BMS+PACK垂直一体），是欧洲户储老牌标杆。", "深度绑定欧洲、澳洲、非洲及北美户用储能分销商与逆变器生态伙伴。"),
    "002028": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.8), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.2)], "民营高压输变电一次/二次设备全能龙头，生产GIS组合电器、高压开关、变压器、SVG无功补偿并加速北美欧洲电网及AIDC变电站出海。", "国内国网南网核心中标方，并突破欧洲、中东、北美电网公司与大型AI数据中心配电采购。"),
    "600312": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "特高压交流/直流GIS组合电器与高压开关核心龙头，装在特高压变电站实现百万伏级超高电压安全开断与绝缘控制。", "隶属中国电气装备集团，是国网特高压主网建设核心供应商并拓展海外高压开关市场。"),
    "000400": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "特高压直流输电换流阀、直流控制保护系统与智能电表龙头，负责直流特高压交直流转换与毫秒级故障保护。", "隶属中国电气装备集团，深度绑定国家电网柔直与常规特高压直流工程。"),
    "600406": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "电网调度自动化、继电保护、柔直换流阀与电网数字化软件绝对龙头，相当于中国大电网的神经中枢与稳定大脑。", "国家电网旗下核心科研产业平台，深度掌控国网调度与变电二次设备采购。"),
    "601179": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "特高压变压器、换流变、GIS开关与电抗器成套央企龙头，承担大基地外送特高压主变与海外大型电力基建交付。", "隶属中国电气装备集团，国网南网特高压主设备核心中标方并持续拓展中东拉美电网出海。"),
    "002270": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "全球电力变压器有载分接开关隐形冠军，装在大型电力变压器内部实现不停电自动调压，国内特高压与海外电网变压器刚需核心件。", "配套全球几乎所有主流变压器整机厂，在欧洲、美国、土耳其布局海外服务与产能。"),
    "688676": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45)], "全球干式变压器与油浸式电力变压器出海龙头，大量供货北美新能源电站、电网扩容及海外AI数据中心配电变压器。", "具备UL/CE认证与墨西哥/美国/欧洲产能，直接切入北美AI数据中心与大型电网客户。"),
    "002922": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45)], "生产光伏升压变压器、高频电感及北美AI数据中心配电移相变压器与固态变压器部件，海外产能覆盖美国墨西哥马来西亚。", "配套阳光电源等光储巨头并直接出海北美电网与海外数据中心配电市场。"),
    "603530": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "全球变电站复合外绝缘子龙头，用高强度硅橡胶复合材料替代传统易爆瓷绝缘子，大幅吃透欧美电网老旧改造与特高压出海需求。", "已进入欧美主流电网公司与ABB/西门子/GE等跨国电气巨头供应链。"),
    "600089": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.5), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.25), ("ML_COAL_OIL_GAS", "L2_COG_COAL", 0.25)], "特高压变压器与电线电缆全球产能龙头，兼营新疆煤炭发电、多晶硅与黄金矿产，电网出海与疆电外送核心受益。", "变压器大量中标国网南网特高压及一带一路海外电力总包工程。"),
    "601126": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.7), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.3)], "专注电力继电保护、变电站自动化、构网型储能控制与AI数据中心固态变压器SST前沿电力电子装备。", "服务国网南网、大型发电集团并积极拓展数据中心绿电直连与固态变压器客户。"),
    "300001": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.65), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.35)], "箱式电力变电站与预制舱模块化变电站龙头，兼营特来电充电网，为新能源电站与AI算力数据中心提供快速部署配电变电站。", "模块箱变覆盖国网、发电集团及国内大型智算数据中心并加速出海。"),
    "300617": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "研发GIL气体绝缘金属封闭输电线路与模块化智慧变电站，解决城市中心地下大功率高压输电走廊受限与数据中心高密度供电难题。", "配套城市电网架空线入地工程、化工园区与大型数据中心高压供电项目。"),
    "002606": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "特高压悬式瓷绝缘子龙头，挂在特高压输电铁塔上承受导线机械拉力与百万伏绝缘隔离，直接随特高压核准开工放量。", "长期保持国网特高压直流线路绝缘子高市占率并出口海外输电线路工程。"),
    "002452": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 1.0)], "生产高压隔离开关、接地开关与GIS组合电器，用于特高压及超高压变电站电路切换与检修安全隔离。", "国家电网与南方电网高压开关核心中标民营龙头。"),
    "301291": ([("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.55), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.45)], "生产海上风电与陆上新能源专用升压箱变、干式变压器与开关柜，并向海外电网与数据中心变压器拓展。", "依托明阳系新能源生态并覆盖国内主要风电光伏业主及海外配电客户。"),
})


CURATED_CORE.update({
    # === 5. 光伏与风电 (ML_SOLAR_WIND) ===
    "300751": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.6), ("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.4)], "HJT异质结光伏整线设备与钙钛矿叠层镀膜设备全球龙头，并切入卫星太空光伏超薄电池及半导体封测装备，解决新一代高效率光伏电池量产难题。", "光伏设备绑定海内外头部HJT与钙钛矿电池厂，太空光伏设备获商业航天客户验证关注。"),
    "002865": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.55), ("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.45)], "N型TOPCon专业光伏电池龙头并海外建厂，同时重点推进钙钛矿/晶硅叠层与低轨卫星太空光伏太阳翼电池研发，成为太空光伏核心弹性标的。", "组件客户覆盖全球一线厂商，太空光伏电池路线受商业航天低轨卫星供电需求催化。"),
    "688516": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.65), ("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.2), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.15)], "光伏串焊机全球市占率龙头，延伸至单晶炉、0BB无主栅焊接、太空柔性电池串焊及半导体铝线键合机/AOI检测设备。", "核心配套国内外几乎全部头部光伏组件大厂，并获海外组件扩产及半导体封测设备订单。"),
    "603806": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.7), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.3)], "全球光伏封装胶膜(POE/EVA)绝对龙头，同时量产AI服务器与高端PCB用电子级感光干膜与FCCL挠性覆铜板。", "光伏胶膜全球市占率领先，电子感光干膜切入一线AI服务器PCB与载板供应链。"),
    "300118": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.55), ("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.45)], "国内率先量产超薄HJT异质结伏曦组件并布局储能，其超薄抗辐照异质结电池路线契合低轨卫星太空光伏轻量化降本需求。", "布局海外地面光伏与大储市场，太空超薄HJT路线在商业航天供电场景获得高关注。"),
    "688503": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.8), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.2)], "光伏电池正面银浆全球龙头，推进少银/银包铜浆料迭代降本，并向半导体封装浆料与高端电子浆料延伸。", "下游绑定通威、爱旭、晶科、隆基等头部电池厂商，核心主导光伏金属化降银技术。"),
    "300842": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.8), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.2)], "N型TOPCon与BC电池导电银浆核心供应商，同步开发半导体芯片封装用导电银胶与烧结银材料。", "深度覆盖头部N型光伏电池大厂，半导体导电胶推进功率器件封装认证。"),
    "688223": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.7), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.3)], "全球N型TOPCon光伏组件出货龙头，具备中东与欧美本土产能布局，并配套大型储能系统协同出海。", "全球渠道覆盖欧美中东拉美大型电站与分布式业主，率先落地沙特大型合资产能。"),
    "600732": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 1.0)], "无银化ABC背接触高效光伏电池组件核心旗手，正面无栅线设计提升转换效率并降低银耗，主打欧洲澳洲等高溢价分布式市场。", "ABC组件重点深耕欧洲、澳洲、日本及国内工商业高价值分布式场景。"),
    "688472": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.45), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.55)], "全球化光伏组件巨头与北美大储系统集成核心龙头，凭借SolBank大型储能系统在北美及欧美电网级储能市场快速放量。", "北美组件产能与海外大储在手订单充沛，客户涵盖北美大型能源开发商与公用事业公司。"),
    "600438": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 1.0)], "全球多晶硅硅料与太阳能电池片双料龙头，并一体化延伸至组件环节，是光伏上游产能出清与供给侧反内卷核心锚定标的。", "上游硅料与电池片供应全球主流组件厂，一体化规模和成本处行业最底部区间。"),
    "601012": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 1.0)], "全球单晶硅片与HPBC二代高效背接触电池组件龙头，坚定押注BC路线并推进铜电镀去银化工艺降本。", "全球一体化光伏品牌巨头，BC二代产品面向海内外大型电站与高端分布式客户。"),
    "688556": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.75), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.25)], "光伏大硅片金刚线切片机与切片代工龙头，并把超硬材料精密线切割工艺延伸至碳化硅半导体晶圆切割与太空超薄硅片切割。", "光伏切片设备覆盖全行业硅片大厂，碳化硅切片设备对接国内SiC衬底厂。"),
    "601865": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 1.0)], "全球光伏压延玻璃双寡头之一，供应组件正面透光盖板玻璃与双玻背板玻璃，拥有海外越南及印尼窑炉基地。", "核心配套全球头部光伏组件大厂，具备大窑炉与自有石英砂矿成本优势。"),
    "688726": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.7), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.3)], "高效光伏电池热制程LPCVD/硼扩散与镀膜核心装备龙头，并延伸至半导体分立器件热制程与碳化硅外延设备。", "深度绑定隆基、晶科等头部N型与BC电池厂核心前道设备采购。"),
    "300724": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.8), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.2)], "光伏电池片整线工艺设备龙头，覆盖TOPCon、HJT、钙钛矿涂布/PVD/RPD设备及半导体清洗刻蚀湿法设备。", "服务全球几乎所有主流光伏电池片大厂，钙钛矿中试线装备出货领先。"),
    "300316": ([("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.5), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.5)], "全球光伏单晶炉设备龙头，同时量产12英寸半导体级长晶炉、碳化硅长晶炉及8英寸碳化硅衬底材料，双主线成型。", "光伏绑定TCL中环等硅片龙头，半导体晶体生长设备配套国内主流大硅片与SiC厂商。"),
    "002487": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 1.0)], "全球海上风电单桩与导管架基础出海龙头，拥有曹妃甸与蓬莱深远海海工自有码头与特种运输船，直接交付欧洲大型海风项目。", "深度打入欧洲北海与波罗的海主流海上风电开发商供应链，海外长协订单能见度高。"),
    "603606": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.7), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.3)], "国内超高压海底电缆绝对龙头，生产500kV超高压交流/柔性直流海缆与脐带缆，把深远海风电电能高可靠送回陆上电网。", "覆盖广东、江苏、浙江、福建等国内重点海风项目并斩获英国、欧洲等海外高压海缆大单。"),
    "002531": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 1.0)], "主营陆上风电塔筒、叶片并全力转型海上风电单桩/导管架制造基地与德国海工产能，聚焦全球深远海风电基础交付。", "布局广东、江苏、德国等多座海工码头基地，对接国内外海上风电开发商。"),
    "601615": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.7), ("ML_COMMERCIAL_SPACE", "L2_SPC_TERM_COMPUTE", 0.3)], "海上大型半直驱风电整机龙头并深耕漂浮式深远海风电，同时布局异质结与钙钛矿高效光伏及太空抗辐照光伏研发。", "海风整机在广东、海南及欧洲英国/意大利海外订单持续突破。"),
    "300850": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 1.0)], "风电大兆瓦主轴轴承、单列圆锥滚子TRB主轴承与齿轮箱轴承国产替代龙头，装在风机轮毂核心承受巨大风载弯矩。", "打破海外轴承垄断，批量配套明阳、远景、金风、运达等主流风电整机厂。"),
    "301155": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 1.0)], "专注海上风电大兆瓦单桩桩基与导管架制造，拥有江苏及沿海深水码头基地，纯度极高的国内海风开工弹性标的。", "核心配套华能、国电投、三峡等央企沿海大型海上风电场基础桩基招标。"),
    "002202": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.85), ("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.15)], "全球风电整机龙头并加速中东、南美、澳洲整机出海，且早期参股民营商业火箭龙头蓝箭航天，兼具风电出海与商业航天股权映射。", "风电整机全球市占率第一，参股蓝箭航天股权在商业火箭IPO周期备受市场关注。"),
    "603092": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 1.0)], "专注大兆瓦陆上与海上风电主齿轮箱研发制造，把叶片低速大扭矩旋转增速传递给发电机，是全球风电齿轮箱一线新锐龙头。", "主齿轮箱营收占99%，核心绑定金风、远景、明阳、三一重能等头部风电整机厂商。"),
    "300904": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 1.0)], "主营风电偏航减速器与变桨减速器并大举投建风电主增速器智慧工厂，负责风机对风转向与叶片迎风角精准调节。", "配套国内主流风电整机厂商并切入海上大兆瓦齿轮箱放量周期。"),
    "300443": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.8), ("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.2)], "全球风电锻造主轴与铸造主轴龙头，同时拓展风电铸件、核电及海洋工程精密自由锻件，保障大兆瓦风机传动轴抗疲劳寿命。", "配套维斯塔斯、西门子歌美飒、GE等海外巨头及国内一线风电整机厂。"),
    "300772": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.8), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.2)], "浙江国资背景陆上与海上风电整机核心厂商，同时拓展共享储能系统集成与绿色能源电站开发。", "陆风招标份额稳居行业前三，海外中亚东南亚与欧洲整机订单持续放量。"),
    "688349": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 1.0)], "三一集团旗下陆上大兆瓦风电整机核心厂商，依托自研叶片发电机与智能制造体系发力大基地陆风与海外市场出海。", "依托三一全球渠道加速出海东南亚、中东、拉美与欧洲风电市场。"),
    "300129": ([("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.65), ("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.35)], "主营陆上与海上风电塔筒及管桩，并依托特种钢结构精密焊接制造能力切入商业航天火箭箭体结构件与贮箱配套。", "广州国资控股，风电塔筒出口海外并对接国内商业航天液体火箭制造配套。"),
    # === 6. 可控核聚变与核电 (ML_NUCLEAR_FUSION) ===
    "600105": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.45)], "旗下东部超导量产二代高温超导带材REBCO，是紧凑型可控核聚变托卡马克强磁场磁体绕制最核心耗材；同时主营光通信光芯片与汽车线束。", "高温超导带材供货国内多家商业聚变堆及科研装置，光通信模块芯片对接算力网络。"),
    "603011": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.7), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.3)], "主营高端液压机与智能分选设备，凭借超大型精密成型与焊接工艺中标BEST等可控核聚变堆真空室扇区及重力支撑等核心大部件。", "深度参与合肥聚变堆主机关键系统(CRAFT/BEST)真空室及核心结构件招标交付。"),
    "600353": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.65), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.35)], "生产大功率电真空开关管、兆瓦级射频发射管与氮化铝陶瓷散热基板，为可控核聚变托卡马克加热系统与脉冲电源提供耐高压核心开关管。", "控股睿控创合等特种电子平台，配套核聚变加热电源、电网开关与航天军工。"),
    "688719": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.6), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.4)], "专注高精度精密测试电源与特种大功率电源，为可控核聚变装置超导磁体供电电源与等离子体辅助加热电源提供高动态响应稳流控制。", "深度配套合肥等离子体所等科研院所聚变电源项目及光储/航空航天精密测试电源。"),
    "002735": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)], "旗下宁波新容生产高端金属化薄膜电容器与脉冲储能电容，用于可控核聚变装置瞬时高能量脉冲放电系统以及新能源车/军工电源。", "宁波新容切入国内核聚变科研装置脉冲电容配套，主业含环保包装与军工电子。"),
    "002430": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.45), ("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.2), ("ML_CHEMICAL_MATERIALS", "L2_CHM_BASIC_FIBER", 0.35)], "国内大型空分设备与工业气体龙头，研发液氦极低温大型制冷系统与超导磁体冷却装置，解决可控核聚变超导线圈与量子计算极低温冷却瓶颈。", "主业工业气体服务化工冶金半导体电子大宗气，极低温液氦制冷对接聚变与大科学装置。"),
    "000969": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.5), ("ML_RAREEARTH_MINOR_METAL", "L2_RE_RAREEARTH_MAG", 0.5)], "全球稀缺可控核聚变偏滤器全钨复合部件与第一壁材料供应商，装在托卡马克堆芯内壁直面亿度等离子体热负荷；兼营钕铁硼永磁与难熔金属。", "隶属中国钢研集团，已批量向ITER国际热核聚变项目及国内EAST/BEST装置供货偏滤器部件。"),
    "688776": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.65), ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS", 0.35)], "研制可控核聚变偏滤器、第一壁屏蔽包层、真空室抽气泵组及涉氚工艺设备，同时主营特种微波真空电子器件。", "深度配套中核西南物理研究院(HL系列)与ITER核聚变工程核心包层及涉氚部件。"),
    "688122": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.5), ("ML_DEFENSE_MILITARY", "L2_DEF_AERO_MISSILE", 0.5)], "国内唯一商业化量产低温超导线材(NbTi/Nb3Sn)及高温超导材料的龙头，直接绕制核聚变超导磁体，同时是航空高端钛合金与高温合金龙头。", "已向ITER及国内BEST/CRAFT聚变堆批量交付超导线材，钛合金配套国内军用航发与主机厂。"),
    "300820": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.45), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 0.35), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.2)], "工业精密特种电源龙头，产品覆盖可控核聚变磁体与加热电源、半导体刻蚀射频电源以及光伏硅料还原炉电源。", "核聚变电源对接国内科研院所装置，射频电源推进国产半导体设备头部厂商替代。"),
    "600577": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.55), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.45)], "全球漆包电磁线与扁平铜线龙头，并战略参股国内高温超导带材龙头上海超导(持股约18%)，形成高温超导核聚变核心股权映射。", "参股上海超导深度卡位核聚变高温超导带材，主业电磁线配套新能源车扁线电机与电网变压器。"),
    "688805": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.5), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.5)], "专注医用MRI无液氦及零挥发超导磁体研发制造，掌握极低温超导线圈绕制与制冷集成工艺，受益医疗超导国产替代与聚变超导技术外溢。", "超导产品占营收76%，深度绑定国内主流高端核磁共振整机厂商并放量无液氦新品。"),
    "688290": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.55), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.45)], "专注核工业特种抗辐照机械臂、乏燃料后处理遥操作机器人与核聚变堆芯遥操作维护设备，代替人工在高辐射密闭堆芯内完成检修。", "核心绑定中核集团乏燃料后处理与核电自动化项目，并布局聚变堆遥操作维护装备。"),
    "001280": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 1.0)], "中核集团旗下全球领先天然铀矿开采与贸易平台，保障国内全部在运在建核电站核燃料铀资源战略供应。", "中核集团控股，天然铀业务占营收88%，掌控海内外大型铀矿权益并长协供应国内核电运营商。"),
    "601985": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.8), ("ML_BANK_HIGH_DIVIDEND", "L2_BK_UTILITY_DIV", 0.2)], "国内核电运营双寡头之一，运营华龙一号等三代及高温气冷堆四代核电机组，并战略参股中国聚变能源有限公司卡位终极核能。", "隶属中核集团，核电在建及核准机组储备充沛，同时为AI高耗电零碳基荷电力核心资产。"),
    "003816": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.8), ("ML_BANK_HIGH_DIVIDEND", "L2_BK_UTILITY_DIV", 0.2)], "国内装机规模最大的核电运营央企，主营大亚湾/阳江/台山/防城港等大型核电站建设运营，具备稳定高基荷零碳发电能力。", "隶属中广核集团，电力直供粤港澳大湾区等负荷中心，持续获取新核准三代核电机组。"),
    "601611": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.75), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.25)], "国内核电站核岛土建与安装施工绝对垄断龙头，承担绝大部分国内三代/四代核电及聚变大科学工程建造任务。", "隶属中核集团，几乎包揽全国核岛建安工程，订单随核电核准节奏稳定释放。"),
    "000922": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.7), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.3)], "生产四代高温气冷堆核主氦风机、三代核电主泵电机及防爆特种电机，是高温气冷堆核岛核心转动设备独家供应商。", "隶属哈电集团，深度绑定华能石岛湾等四代高温气冷堆与华龙一号主泵电机配套。"),
    "000777": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.75), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.25)], "中核集团旗下核级工业阀门核心平台，制造核岛主蒸汽隔离阀、爆破阀与核化工特种阀门，守护核电一回路高压防泄漏安全边界。", "隶属中核集团，直接配套华龙一号、四代堆及铀浓缩核化工产线核心阀门。"),
    "002438": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.7), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.3)], "核电核级蝶阀与核级球阀市占率超90%的细分龙头，同步拓展乏燃料后处理设备与冶金特种节能阀门。", "长期稳定中标国内每一批新核准核电机组核级蝶阀与球阀订单。"),
    "603308": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.4), ("ML_DEFENSE_MILITARY", "L2_DEF_AERO_MISSILE", 0.4), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.2)], "生产核电主泵泵壳、乏燃料中子吸收材料以及航空发动机/重型燃气轮机单晶高温合金热端叶片，同时受益AI数据中心燃机缺口与核电放量。", "两机热端叶片供货GE、西门子能源等海外燃机巨头，核电泵壳配套国内三代四代核电。"),
    "605167": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.55), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.25), ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT", 0.2)], "专注大型工业模块化工厂设计与制造，把化工厂、核电及小型堆SMR模块在工厂预制后运抵现场拼装，显著缩短建设周期。", "服务巴斯夫、林德、英威达等跨国化工能源巨头，并拓展核能模块化建造。"),
    "600875": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.45), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.3), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.25)], "发电设备央企巨头，覆盖核电蒸汽发生器/核主泵/常规岛汽轮机、重型燃气轮机、水电抽蓄与大型海上风电机组。", "央企发电主设备龙头，全面配套国内核电、抽水蓄能、燃机与海风大基地工程。"),
    "601727": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.45), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.3), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.25)], "上海国资能源装备巨头，制造核电核岛主设备(压力容器/堆内构件)、可控核聚变主机部件、燃机火电及大型工业母机。", "核岛主设备国内市占率领先，积极承制聚变堆大型结构部件与核电主机。"),
    "002366": ([("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.8), ("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.2)], "制造核电一回路主管道与大型特种铸锻件，装在核反应堆压力容器与蒸汽发生器之间承受高温高压冷却剂循环。", "国内三代核电主管道核心供应商，随核电核准开工与交付周期释放业绩弹性。"),
    "603169": ([("ML_NUCLEAR_FUSION", "L2_NF_FUSION", 0.5), ("ML_NUCLEAR_FUSION", "L2_NF_NUCLEAR_PWR", 0.5)], "主营炼油化工与核能特种压力容器、微通道换热器(PCHE)及核电/聚变高温高压容器制造，兼营绿氢装备。", "甘肃国资控股，供货中核系四代堆及核化工装备并切入聚变热交换容器。"),
})


CURATED_CORE.update({
    # === 7. 汽车整车、智能驾驶与汽零 (ML_AUTO_EV_AD) ===
    "002594": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.55), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.25), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.2)], "全球新能源汽车销量与刀片电池垂直一体化龙头，普及天神之眼高阶智驾并加速海外巴西泰国欧洲本土建厂出海。", "全自研电池电驱车规IGBT与整车平台，新能源乘用车全球销量第一并加速智驾平权。"),
    "601127": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.35)], "深度绑定华为智选车体系量产问界M5/M7/M8/M9高端智能新能源SUV，是国内华为ADS高阶智驾落地兑现的核心整车旗手。", "与华为深度联合定义问界系列车型并参股引望，稳居高端豪华新能源车销量前列。"),
    "000625": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.3)], "央企乘用车与新能源转型主力，旗下阿维塔、深蓝、启源全面发力增程纯电与华为高阶智驾合作，并加速东南亚欧洲出海。", "与华为引望深度股权及智驾合作，阿维塔与深蓝车型搭载高阶智驾与宁德电池。"),
    "600104": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.8), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.2)], "国内产销规模领先的汽车整车集团，拥有智己、荣威、名爵海外出海矩阵并推进固态电池装车与华为尚界智驾合作。", "名爵品牌欧洲海外销量居中国品牌前列，与华为合作尚界补齐智能化短板。"),
    "601633": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 1.0)], "聚焦坦克硬派越野、魏牌高端智驾SUV、皮卡及海外俄罗斯拉美东盟高溢价整车出口，高单车盈利车型占比领先。", "海外渠道深耕俄语区、澳洲、南美及中东，硬派越野与皮卡产品壁垒鲜明。"),
    "600418": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.35)], "安徽国资整车平台，与华为深度联合打造超豪华智能电动品牌尊界(S800等)超级工厂，承担华为最高端智驾旗舰制造。", "与华为战略合作尊界超豪华新能源整车项目，主业兼营轻卡与乘用车出口。"),
    "600733": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.6), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.4)], "北汽旗下新能源整车平台，与华为鸿蒙智行联合打造享界行政级智能轿车并运营极狐品牌，深度映射华为智驾整车生态。", "深度绑定华为鸿蒙智行享界项目，与宁德时代及小马智行开展电池与Robotaxi合作。"),
    "000951": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 1.0)], "国内重型卡车产销与出口绝对龙头，受益天然气重卡、电动重卡置换及非洲中东拉美一带一路重卡海外放量。", "依托山东重工与潍柴动力黄金动力链，重卡出口市占率连续稳居国内第一。"),
    "000338": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.4), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.35), ("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.25)], "全球重卡发动机与大缸径高速柴油发动机龙头，大缸径柴发机组直接切入国内外AI数据中心备用电源高景气缺口，兼控凯傲叉车。", "控股法国博杜安发力大缸径AI数据中心柴发机组，重卡动力深度配套中国重汽与陕汽。"),
    "600066": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 1.0)], "全球新能源大中型客车绝对龙头，凭借三电系统与全生命周期可靠性大举出口欧洲、中东、拉美及非洲高端公交旅游客车市场。", "海外高端新能源客车订单放量，全球市占率与海外渠道壁垒远超同行。"),
    "600166": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 1.0)], "国内轻卡与商用车规模龙头，发力新能源轻卡、电动重卡与海外商用车出口，并推进商用车自动驾驶编队测试。", "北汽集团控股商用车核心平台，配套康明斯及宁德时代拓展电动商用车。"),
    "603129": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 1.0)], "全球全地形车(ATV/UTV)与中大排量玩乐摩托车出海龙头，同时推出极核高端智能电动两轮车，产品高比例销往欧美高消费市场。", "北美与欧洲拥有数千家全地形车与大排量摩托经销网点，自主品牌出海标杆。"),
    "301345": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.7), ("ML_HUMANOID_ROBOT", "L2_ROB_BODY_OEM", 0.3)], "专注北美市场电动高尔夫球车、全地形车与电动滑板车自主品牌出海，并布局海外生产基地与具身智能移动机器人合作。", "深耕美国本土商超与经销商渠道，电动高尔夫球车市占率快速攀升。"),
    "689009": ([("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.6), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.4)], "智能电动两轮车、电动滑板车、全地形车与无边界割草机器人全球创新龙头，以智能化网联体验横扫国内中高端两轮车及欧美庭院机器人市场。", "无边界割草机器人畅销欧美，智能两轮车国内线下专卖店高速扩张。"),
    "603596": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.75), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.25)], "纯智能驾驶线控底盘核心龙头，自主量产WCBS线控制动、EMB电子机械制动、空气悬架与线控转向，装在底盘执行层让高阶智驾实现毫秒级精准刹停与转向，无机器人杂音。", "深度配套奇瑞、吉利、理想、赛力斯、比亚迪及通用/Stellantis等全球主流车企，纯智驾执行层标杆。"),
    "002703": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.75), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.25)], "国内汽车转向器与智能线控转向核心厂商，量产电动助力转向EPS、循环球转向及面向L3/L4高阶自动驾驶的冗余线控转向系统。", "配套吉利、一汽、奇瑞、理想及国内重卡新能源主机厂转向系统。"),
    "688326": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 1.0)], "本土汽车电子与高阶智驾域控制器、车身域控、AR-HUD及港口/园区L4无人驾驶重卡系统集成核心标的，是纯智驾汽车电子代表。", "绑定一汽、吉利、蔚来、小鹏、小米等主流车企电子控制器并落地唐山/日照港无人集卡。"),
    "601777": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.3)], "原力帆科技更名转型AI智能驾驶平台，引入旷视科技创始团队并深度协同吉利汽车推进AI大模型智驾方案与Robotaxi布局。", "印奇出任董事长并获吉利深度持股赋能，聚焦AI+智驾软硬一体方案。"),
    "002284": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)], "生产汽车基础制动器、电子驻车EPB、IBS线控制动及轮毂电机，为智能驾驶提供底盘制动冗余执行硬件。", "长期配套一汽、长安、吉利、奇瑞、零跑及多家新能源主机厂制动系统。"),
    "603786": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.3)], "全球汽车LED车灯控制器、氛围灯及智能底盘/车身域控制器龙头，单车智能电子控制器配套价值量随高阶智驾持续提升。", "深度进入大众、奥迪、宝马、福特等全球德美系巨头及理想/吉利/小米等新势力供应链。"),
    "603197": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.65), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.35)], "国内空气悬架国产替代龙头并布局胎压监测TPMS、汽车传感器及ADAS毫米波雷达与双目视觉系统。", "空气悬架批量配套蔚来、理想、问界、比亚迪、奇瑞等头部新能源车型。"),
    "002906": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.8), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.2)], "国内智能座舱AR-HUD抬头显示市占率龙头，同步供应座舱域控制器、电子外后视镜CMS与汽车精密压铸件。", "AR-HUD与座舱产品大规模装车长城、长安、蔚来、极氪、赛力斯、小米等主流新能源品牌。"),
    "300496": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.5), ("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.25), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_AI_EDGE_XR", 0.25)], "全球智能汽车操作系统滴水OS与智能座舱软件龙头，同时拓展端侧AI物联网模组及具身机器人端侧大脑软件平台。", "深度合作高通、英伟达及国内外主流整车厂智能座舱与舱驾一体操作系统。"),
    "002405": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.8), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.2)], "提供高阶智驾合规数据闭环云服务、轻量化高精度导航地图、智驾软硬一体方案及旗下杰发科技车规MCU/SoC芯片。", "服务宝马、奔驰、大众、比亚迪等海内外车企智驾数据合规与车规芯片供应。"),
    "002036": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.7), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.3)], "专注车载ADAS光学镜头、模组及激光雷达光学件，装在智驾车身四周充当视觉传感器眼睛，市场核心炒作车载光学智驾放量。", "车载光学镜头直供特斯拉、蔚来、比亚迪及Mobileye/英伟达智驾平台生态。"),
    "601799": ([("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.6), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.4)], "国内汽车智能车灯绝对龙头，量产ADB自适应远光大灯与DLP像素投影交互大灯，随智能电动汽车智能化升级提升单车配套价值。", "绑定问界、理想、蔚来、奇瑞、一汽大众、吉利等头部高端与合资车企。"),
    "600660": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0)], "全球汽车安全玻璃绝对龙头，量产HUD抬头显示前挡风玻璃、调光天幕、镀膜隔热玻璃与铝饰件，海内外扩产强化全球垄断份额。", "全球市占率超34%，直接配套全球几乎所有主流跨国与国内新能源整车厂。"),
    "603179": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.7), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.3)], "国内汽车仪表板、门板等内外饰总成民营龙头，随北美墨西哥与欧洲工厂投产加速配套海外新能源车企并关注机器人轻量化外饰件延伸。", "核心配套特斯拉、吉利、奇瑞、理想、比亚迪及北美新能源整车大客户。"),
    "002126": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.55), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.45)], "汽车热管理换热器与电池液冷板龙头，并将精密液冷换热技术延伸至AI数据中心液冷CDU/冷板及储能液冷模块，形成汽车+AIDC双主线。", "汽车热管理配套特斯拉、比亚迪、北美新能源车企及欧美重卡，数据中心液冷获海外客户订单。"),
    "601058": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0)], "国产轮胎出海与液体黄金轮胎龙头，拥有越南、柬埔寨、墨西哥、印尼海外工厂，凭借高性价比半钢胎/全钢胎及巨胎持续抢占欧美份额。", "产品行销欧美全球替换胎市场并配套国内外主流乘用车与矿卡主机厂。"),
    "002984": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0)], "专注高性能大尺寸半钢子午线轮胎并建成泰国及摩洛哥低关税出海基地，主打欧美高溢价替换胎及航空轮胎赛道。", "依托泰国与摩洛哥智能制造基地规避欧美双反关税，直供欧美轮胎经销商与主机厂。"),
    "603049": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0)], "国内产销规模第一的轮胎龙头(朝阳轮胎)，覆盖半钢胎、全钢胎、工程胎及斜交胎，海内外泰国印尼基地持续扩产出海。", "国内替换胎渠道覆盖最广，配套比亚迪、吉利、长安、重汽等主流车企并加速海外建厂。"),
    "600933": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.75), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.25)], "汽车铝合金精密压铸中小件及新能源三电壳体全球龙头，并在墨西哥、匈牙利建厂出海，同时拓展人形机器人轻量化铝镁压铸结构件。", "深度绑定博世、法雷奥、采埃孚等跨国Tier1及特斯拉、蔚来、理想等新能源车企。"),
    "603997": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0)], "通过整合德国格拉默成为全球商用车座椅与国内乘用车座椅国产替代核心龙头，打破外资长期垄断的乘用车座椅总成赛道。", "乘用车座椅总成已批量配套蔚来、理想、极氪、比亚迪、宝马及奥迪全球项目。"),
    "600741": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0)], "国内规模最大的综合性汽车零部件龙头，产品横跨内外饰、智能座舱、电子转向、热管理及电驱动总成，业务底盘极稳。", "上汽集团控股，除上汽体系外全面配套特斯拉、比亚迪、问界、理想、吉利等主流车企。"),
    "000030": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0)], "一汽体系核心汽车零部件平台，主营汽车智能转向、底盘悬挂、热管理与制动泵阀部件；虽合资成立奥腾博睿试水机器人总装，但2026年底公告尚无规模订单，归属纯汽零慢票。", "核心绑定一汽集团及红旗/一汽大众/解放等主机厂，合资机器人公司间接链接智元生态但未形成实质收入。"),
    "300124": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.7), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.3)], "国内工业自动化变频器、通用伺服、PLC与工业机械臂绝对龙头，兼营新能源汽车电驱电源总成；属传统工控与汽零白马中军，非本轮人形机器人弹性核心。", "工控自动化覆盖全制造业头部设备商，旗下联合动力新能源电驱深度配套理想、广汽、奇瑞、小米等车企。"),
    "300337": ([("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.6), ("ML_CNC_MACHINERY", "L2_ADV_3D_PRINTING", 0.4)], "主营新能源汽车电池水冷板与热交换钎焊铝基复合材料，并参股国内金属3D打印骨干企业飞而康切入航空航天增材制造映射。", "汽车热交换铝材配套主流电池与车企，参股飞而康服务航空航天金属3D打印件。"),
    "300747": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.7), ("ML_CNC_MACHINERY", "L2_ADV_3D_PRINTING", 0.3)], "国产工业高功率连续光纤激光器与超快激光器龙头，作为激光切割焊接机床及金属3D打印SLM设备的核心光源心脏实现国产替代。", "隶属航天科工集团，光纤激光器配套国内主流激光切割设备厂、锂电焊接装备与金属3D打印整机厂。"),
})


CURATED_CORE.update({
    # === 8. 量子计算与网络安全 (ML_QUANTUM_CYBERSEC) ===
    "688027": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 1.0)], "国内量子计算测控系统、稀释制冷机与量子密钥分发QKD保密通信绝对龙头，深度参与祖冲之号超导量子计算机工程化与国家广域量子通信干线。", "中国电信战略入主成为控股股东，背靠中科大潘建伟团队产学研转化体系。"),
    "688828": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.75), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.25)], "专注量子精密测量(自旋共振/金刚石氮空位传感)与高端扫描电子显微镜自主研发，是量子科技上游核心科学仪器卖铲人。", "脱胎于中科大微观磁共振体系，量子自旋共振与电镜覆盖高校院所、半导体与工业检测客户。"),
    "688826": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 1.0)], "专注极窄线宽单频红外/可见光/紫外精密激光器，装在离子阱与中性原子量子计算机及原子钟前端，用于激光冷却与精准操控量子比特。", "直接配套国内量子计算科研团队、光钟与前沿精密光学大科学装置。"),
    "603232": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.55), ("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.45)], "国内PKI公钥基础设施与抗量子后量子密码(PQC)算法迁移龙头，解决未来量子计算破解传统RSA加密体系的国家级密码安全隐患。", "深度服务党政军、金融及大型央国企身份认证与抗量子密码升级改造。"),
    "688489": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.5), ("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.5)], "自主研发商用密码芯片、密码板卡、量子随机数发生器及抗量子密码硬件整机，从底层芯片到整机保障金融政务数据加解密。", "芯片与密码机配套各大商业银行、政务云、电信运营商及车联网安全节点。"),
    "003029": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.6), ("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.4)], "主营商用密码数字身份认证、电子签名与零信任安全，并前瞻布局抗量子密码体系升级与政企密评改造。", "下游广泛覆盖中央部委、军队、国有大行及大型央企信息安全认证体系。"),
    "300520": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.55), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.45)], "主营运营商与能源大数据软件，并战略参股国内量子计算领先企业国仪量子，兼具量子计算核心股权映射与数据要素业务。", "持股国仪量子并深度服务中电信、国网等大型央企数字化平台。"),
    "688337": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.35), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.65)], "国产高端数字示波器与射频微波信号源龙头，其高带宽任意波形发生器与测控仪器广泛用于超导量子比特微波测控与通信研发。", "自研芯片突破13GHz高端示波器，服务高校科研、半导体、量子测控与通信大厂。"),
    "688262": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.45), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.55)], "研发嵌入式CPU、汽车电子安全MCU及量子安全密码芯片与抗量子密码模组，用硬件级加密抵御量子算力攻击。", "车规芯片配套主流车企，量子安全芯片合作中电信及国内量子通信生态伙伴。"),
    "002268": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.6), ("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.4)], "中国电科网安上市平台，国内商用密码设备与抗量子密码标准制定核心国家队，承担关基防护与密评改造任务。", "隶属中国电科集团，深度服务能源、金融、党政军及央企网络与密码安全建设。"),
    "000555": ([("ML_QUANTUM_CYBERSEC", "L2_QC_QUANTUM", 0.4), ("ML_BROKER_INSURANCE_FINTECH", "L2_FIN_FINTECH", 0.6)], "国内银行核心金融科技IT系统龙头，长期参与国家量子保密通信京沪干线及金融行业量子加密网络应用落地。", "深度绑定国有大行与股份制银行核心系统建设，合作国盾量子推进金融量子通信。"),
    "300454": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.7), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.3)], "国内企业级网络安全防火墙、安全GPT大模型与超融合云计算龙头，帮助政企抵御网络攻击并实现AI一体机本地安全部署。", "覆盖国内数万家政企、医疗、教育与金融客户，渠道与产品交付力居网安前列。"),
    "002212": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 1.0)], "国产防火墙连续多年市占率第一的综合性网安龙头，产品覆盖智算云安全、工业互联网安全、数据安全与信创防火墙。", "广泛服务党政、金融、能源、运营商及制造业关键信息基础设施防护。"),
    "300369": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 1.0)], "专注企业级抗DDoS攻击防护、漏洞扫描、威胁情报及大模型安全护栏，是国内老牌硬核攻防网络安全厂商。", "电科体系参股，深耕电信运营商、国有大行及大型央企高并发安全防护。"),
    "002439": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 1.0)], "国内网安国家队龙头，主营入侵检测IDS/IPS、统一威胁管理、数据安全与AI安全运营中心，全面承接运营商与政企安全大单。", "中国移动正式入主成为控股股东，深度协同中移动云网安全与政企渠道。"),
    "688561": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 1.0)], "国内营收规模最大的企业级网络安全龙头，产品矩阵涵盖终端安全EDR、零信任、态势感知与AI安全大模型。", "中国电子集团战略入股，深度服务中央部委、央企、金融与大型关基单位。"),
    "688023": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.75), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.25)], "专注云安全、数据安全治理、重保服务及恒脑安全垂域AI大模型，主打数据要素安全流通与AI驱动自动化安全运维。", "中国电信战略持股，深度服务大型赛事重保、数字政府与数据要素安全基础设施。"),
    "300017": ([("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.45), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.55)], "全球边缘计算CDN与边缘云安全防护龙头，同时拓展液冷节能机房与边缘AI推理加速节点，兼顾网络安全与边缘算力。", "服务海内外头部互联网、出海电商、游戏及AI应用厂商边缘分发与安全防护。"),
    # === 9. 工业母机、3D打印与工程机械轨交 (ML_CNC_MACHINERY) ===
    "300161": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.8), ("ML_HUMANOID_ROBOT", "L2_ROB_BRAIN_SOFTWARE", 0.2)], "国产高端五轴联动数控系统大脑领军企业，打破日本发那科与德国西门子在高端机床数控系统垄断，兼营工业机器人与智能产线。", "国产高端五轴数控系统配套航空航天、军工及国内主流五轴数控机床整机厂。"),
    "688845": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0)], "专注全栈自主可控中大型工业PLC控制器（芯片、操作系统与编程平台自研），替代西门子/罗克韦尔在水利电网石化等关基工控大脑。", "中大型PLC营收占85%，深度切入水利水电、轨道交通、能源电力与国产自主可控工控工程。"),
    "688777": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.7), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.3)], "流程工业DCS集散控制系统国内绝对龙头并出海沙特阿美等中东巨擘，发布工业TPT时序大模型赋能化工石化无人自治工厂。", "流程工业DCS国内市占率第一，覆盖中石化/中石油/万华及沙特阿美等全球化工能源巨头。"),
    "688305": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0)], "国内极少数实现高端五轴联动数控机床、高档数控系统及电主轴/转台全链条自制的高端工业母机龙头，直接用于航发叶盘与精密复杂曲面加工。", "核心客户覆盖国内航空航天主机厂、航发叶轮叶片制造及新能源汽车精密模具企业。"),
    "601882": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0)], "国内高端大型龙门加工中心、卧式加工中心与立式加工中心规模龙头，广泛用于新能源汽车一体化压铸件、风电、航空与模具精密铣削。", "背靠海天集团精益制造体系，海外墨西哥/欧洲/东南亚市场机床出口持续高增。"),
    "688697": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0)], "专注中高端大型数控龙门机床、立加卧加与车铣复合机床，出海欧美亚太比例高，直接服务工程机械、阀门、油气与汽车零部件精密加工。", "依托纽威工业体系深度开拓海外机床渠道，产品出口超40个国家和地区。"),
    "301603": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0)], "国内立式加工中心出货规模领先的新锐数控机床厂商，产品高性价比覆盖3C消费电子外壳、新能源汽车精密铝件与通用机械切削加工。", "立式加工中心占营收86%，广泛服务国内华南华东精密制造与新能源汽零加工厂。"),
    "000837": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.6), ("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.4)], "老牌精密齿轮磨床与螺纹磨床龙头，旗下汉江机床研发行星滚柱丝杠高精度内/外螺纹磨床并布局工业与机器人关节减速器。", "陕西国资控股，精密磨床配套齿轮汽车与机器人丝杠产线设备客户。"),
    "688308": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0)], "硬质合金数控刀片国产替代核心龙头，装在数控机床主轴前端直接切削金属零件，属于工业制造顺周期高频消耗品。", "产品覆盖汽车、模具、通用机械与航空航天切削加工并加速整包刀具出海。"),
    "688059": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0)], "专注高端硬质合金数控铣削/车削/钻削刀片与整体硬质合金刀具研发制造，通过涂层材料创新替代欧美日高端切削刀具。", "直供国内汽车零部件、航天航空与精密模具加工企业并开拓海外经销网络。"),
    "688257": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.5), ("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.5)], "硬质合金矿用牙轮钻头与数控刀片双主业，牙轮钻头直接用于海外铜矿金矿铁矿露天硬岩钻孔，受益全球矿业资本开支景气。", "矿用硬质合金钻头深度出口澳洲、南美及非洲全球大型金属矿山客户。"),
    "002747": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.65), ("ML_HUMANOID_ROBOT", "L2_ROB_BODY_OEM", 0.35)], "国产工业六轴多关节机器人本体出货量第一，同时布局酷卓具身人形机器人并自研伺服驱控系统，服务锂电光伏汽车焊接搬运产线。", "工业机器人配套比亚迪、宁德、光伏组件及汽车焊装线，积极推进具身智能探索。"),
    "002851": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.4), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.6)], "电力电子功率变换平台龙头，覆盖工业电源/变频家电电控，并作为大陆稀缺进入海外AI服务器电源PSU生态链的厂商备受市场聚焦。", "进入英伟达MGX服务器电源生态合作名单，工业电源与变频电控绑定海内外大客户。"),
    "300227": ([("ML_CNC_MACHINERY", "L2_ADV_3D_PRINTING", 0.6), ("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.2), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.2)], "主营电子精密激光模板并拥有航空航天金属3D打印增材制造产线，为航空发动机及商业航天飞行器定制打印轻量化复杂金属构件。", "航空航天3D打印配套国内航空主机厂及商业航天，电子制造服务绑定全球头部消费电子。"),
    "002008": ([("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.4), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.35), ("ML_CNC_MACHINERY", "L2_ADV_3D_PRINTING", 0.25)], "全球激光加工装备巨头，覆盖PCB激光钻孔机(旗下大族数控)、消费电子精密激光加工、锂电激光及金属3D打印激光成型装备。", "控股大族数控服务全球一线AI服务器PCB厂，激光装备覆盖果链与新能源龙头。"),
    "600031": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 1.0)], "全球挖掘机、混凝土机械与起重机工程机械龙头，海外收入占比超六成，依托电动化与全球化渠道吃透印尼非洲拉美中东矿建基建需求。", "海外渠道遍布亚非拉欧美，是工程机械内需筑底回升与全球化出海第一旗手。"),
    "000425": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.8), ("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.2)], "央地混改工程机械全品类巨头，起重机、矿山成套大型挖机矿卡、土方机械与高空作业平台齐头并进，矿山机械出海增量突出。", "混改后海外市场与大型露天矿山成套装备加速放量，对接全球矿业与基建客户。"),
    "000157": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.8), ("ML_HUMANOID_ROBOT", "L2_ROB_BODY_OEM", 0.2)], "工程起重机、混凝土泵车、高空作业机械与大型农机龙头，海外空港布局完善并同步自主研发人形机器人探索工业重载作业场景。", "海外市场覆盖中东、东南亚、拉美与欧洲，土方与高机农机形成多极增长。"),
    "000680": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.75), ("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.25)], "国内推土机绝对龙头并注入山重建机发力大型矿用挖掘机，依靠山东重工黄金动力链在海外矿山大马力推土机/矿挖市场持续突破。", "隶属山东重工集团，大马力推土机与矿山挖机在海外矿区及一带一路市场份额攀升。"),
    "603298": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.8), ("ML_HUMANOID_ROBOT", "L2_ROB_BODY_OEM", 0.2)], "全球锂电叉车与仓储物流搬运设备出海龙头，用锂电叉车替代欧美高耗油内燃叉车并拓展无人驾驶AGV/AMR智能物流机器人。", "欧美及全球海外叉车出口高增长，锂电化与无人仓储物流双轮驱动。"),
    "600761": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.8), ("ML_HUMANOID_ROBOT", "L2_ROB_BODY_OEM", 0.2)], "国内产销规模第一的叉车国企龙头，发力新能源锂电叉车、重装叉车海外出海并与华为等生态合作智能无人仓储物流系统。", "安徽国资控股，海外设多家区域中心，全球叉车市占率持续提升。"),
    "603194": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 1.0)], "全球电动仓储叉车与锂电搬运车出海细分龙头，率先推动铅酸叉车锂电化并在欧美商超物流仓储场景实现高比例出口。", "海外收入占比高，深耕欧美物流分销渠道与具身智能搬运设备升级。"),
    "603338": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 1.0)], "全球臂式与剪叉式高空作业平台出海核心龙头，产品大量出口欧美高端租赁商，具备全电动无油环保臂式高机差异化竞争力。", "绑定欧美大型工程机械租赁巨头并凭借差异化电动新品对冲关税波动。"),
    "000528": ([("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 1.0)], "国内装载机与电动工程机械龙头，混改后全球化运营提效明显，电动装载机与大型矿用设备持续放量出口海外。", "广西国资混改标杆，海外营收占比近半，电动装载机全球市占率领先。"),
    "601766": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.85), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.15)], "全球规模最大的轨道交通装备制造央企，交付复兴号与CR450高速动车组、城轨地铁与高级修维保服务，兼营风电整机零部件。", "核心绑定国铁集团动车组招标与存量五级高级修大周期，并出口海外轨交车辆。"),
    "688187": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.55), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.45)], "高铁动车组牵引变流器绝对龙头，并自建产线成为国内车规级与电网级高压IGBT/SiC功率半导体核心大厂，轨交+功率双核驱动。", "中车集团旗下核心平台，IGBT模块大批量供货国内新能源车企与光伏电网客户。"),
    "688009": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.75), ("ML_LOW_ALTITUDE_EVTOL", "L2_LA_ATC_INFRA", 0.25)], "全球轨道交通列车控制系统与高铁信号系统龙头，把高安全冗余轨道列控技术延伸至低空智能空域管控与城市低空智联网。", "隶属中国通号集团，垄断国内高铁列控核心系统并积极承建多地低空智联示范项目。"),
    "688425": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 1.0)], "国内超大直径盾构机、硬岩掘进机TBM及高原隧道钻爆装备龙头，直接用于高铁穿山隧道、雅鲁藏布江等大型水利与城市地铁地下掘进。", "中国铁建控股，国产超大直径盾构机出口海外并在国家级超级水利与川藏工程中占主力。"),
    "600528": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 1.0)], "国内盾构机/TBM隧道掘进机双寡头之一，兼营高铁高速道岔与特大型钢桥梁结构，受益铁路基建、城市地下管廊与超级水利工程。", "中国中铁控股，中铁装备盾构机产销量连续多年居全球第一。"),
    "300818": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 1.0)], "专注矿山重型选矿渣浆泵及耐磨橡胶备件，相比传统金属备件寿命大幅延长，直接服务南美非洲中亚大型铜矿金矿持续耗材替换。", "深入智利、秘鲁、赞比亚及中亚大型铜金矿山现场，并购海外产能加快选矿备件全球替代。"),
    "002353": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.45), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.35), ("ML_COAL_OIL_GAS", "L2_COG_OIL_GAS", 0.2)], "全球电驱油气压裂成套设备与天然气压缩机龙头，并把大功率移动式燃气轮机发电设备直接打入北美油田及海外AI数据中心离网供电场景。", "北美电驱压裂车与中东油气工程持续交付，燃气轮机发电机组切入北美AI数据中心供电需求。"),
    "601717": ([("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 0.55), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.45)], "全球煤炭综采液压支架绝对龙头并推进煤矿智能化成套改造，同时控股亚新科与索恩格拓展汽车起动机发电机与新能源电驱零部件。", "煤机绑定国内大型煤炭集团，汽车零部件配套全球主流商用车与新能源车企。"),
    # === 10. 协同覆核：脑机接口 BCI (ML_MEDTECH_AI_BCI / L2_MED_BCI_AI) ===
    "002173": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.7), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.3)], "主营民营医院医疗服务，通过参股博灵脑机(持股40%)深度卡位植入式与半侵入式脑机接口运动功能重建研发，是A股BCI核心人气标杆。", "参股博灵脑机推进中风偏瘫患者脑控外骨骼康复临床试验，医院主业位于浙皖地区。"),
    "301363": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.45), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.55)], "主营家用呼吸机精密组件与全球龙头人工耳蜗植入体精密制造，凭借生物相容性超高精密植入体加工壁垒切入海外头部侵入式脑机接口硬件代工。", "深度绑定迈瑞及海外呼吸机与人工耳蜗巨头，知识星球纪要聚焦其海外侵入式BCI植入精密件代工潜力。"),
    "688626": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.6), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.4)], "国内康复医疗器械全品类龙头，推出多款结合非侵入式脑电采集与外骨骼/电刺激的脑机接口主动康复训练系统，加速进入医院临床收费落地。", "覆盖国内数千家公立医院康复科，率先推进脑机接口康复医疗器械取证与医保收费对接。"),
    "300753": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.65), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.35)], "专注围术期无创脑电麻醉深度监测仪、微电流脑刺激与疼痛管理泵，拥有长期临床脑电信号采集与解码算法积累并拓展顽固性失眠及多动症脑机产品。", "控股瑞神安布局植入式迷走神经刺激器，麻醉脑电监测覆盖全国大型三甲医院手术室。"),
    "301293": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.6), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.4)], "国内稀缺以神经外科手术为核心的连锁脑科医院集团，天然掌控高难度脑部疾病患者资源与神经外科医生团队，直接承接国内侵入式脑机接口临床手术验证。", "旗下北京三博脑科等医院深度合作清华与国内多家侵入式/半侵入式BCI团队开展人体临床。"),
    "688273": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.55), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.45)], "专注盆底及产后康复电生理设备与手部运动康复软体机器人，并推出结合非侵入式脑电意念触发的脑机接口手功能康复训练系统。", "面向国内医院康复科与妇幼保健院，推进脑电闭环康复产品商业化落地。"),
    "688580": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.55), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.45)], "国内精神神经康复与经颅磁刺激(TMS)设备龙头，开发非侵入式脑机接口运动想象康复与多通道脑电采集分析系统，用于抑郁症及脑卒中康复。", "服务国内主流三甲医院精神科与康复科，经颅磁刺激与电生理设备市占率领先。"),
    "002195": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.55), ("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.45)], "依托旗下岩思类脑人工智能研究院专注脑电大数据解码大模型与非侵入式/侵入式脑机交互算法，同时推进Yan架构非Transformer大模型与智能驾驶算法。", "岩思类脑研究院联合华山医院等头部神经外科团队推进中文脑电解码与脑控外设验证。"),
    "300003": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.35), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.65)], "心血管介入器械与医疗AI平台巨头，依托AI心电/脑电算法积累与植入式神经调控及医用监护硬件推进脑机接口相关诊断康复应用。", "医疗器械与心血管渠道遍布全国医院，具备多张AI医疗三类器械注册证。"),
    "301033": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.6), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.4)], "专注神经外科高性能植入医疗耗材（人工硬脑膜、颅骨修补固定系统及可吸收止血纱），是侵入式脑机接口开颅手术与颅骨封堵直接配套的神经外科耗材龙头。", "产品覆盖国内及海外神经外科医院，是神经外科植入耗材领域核心国产替代平台。"),
    "600775": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.5), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.5)], "中国电子旗下老牌智能制造与智慧城市企业，承接江苏省级基于脑机接口技术的多模态人机交互系统重点研发项目，是A股BCI高辨识度弹性标的。", "隶属中国电子集团，主业覆盖工业自动化与电子制造，脑机交互项目处研发推进阶段。"),
    "301087": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.4), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.6)], "家用医疗器械与连锁健耳助听器龙头，战略投资纽顿医疗等脑机接口康复初创团队，探索非侵入式脑电监测与居家助听康复场景结合。", "线上线下覆盖数千万家庭健康用户，通过产业投资延伸脑机接口与家用康复生态。"),
    "301367": ([("ML_MEDTECH_AI_BCI", "L2_MED_BCI_AI", 0.35), ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 0.65)], "国产家用呼吸机与通气面罩出海龙头，持续拓展睡眠呼吸监测、脑电睡眠分期算法及居家慢病监测器械生态。", "海外欧美与国内家用呼吸机市场份额领先，具备多通道睡眠脑电监测技术储备。"),
})


def build_trie_regex(words: list[str]) -> str:
    trie: dict[str, Any] = {}
    for w in sorted(set(words), key=len, reverse=True):
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = True

    def dump(node: dict[str, Any]) -> str:
        if "" in node and len(node) == 1:
            return ""
        alts = [re.escape(ch) + dump(sub) for ch, sub in node.items() if ch != ""]
        res = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return f"(?:{res})?" if "" in node else res

    return dump(trie)


def load_fundamentals() -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, float | None]]]:
    df = pd.read_parquet(
        FUND_PATH,
        columns=[
            "SECURITY_CODE",
            "SECURITY_NAME_ABBR",
            "BOARD_NAME",
            "REPORTDATE",
            "TOTAL_OPERATE_INCOME",
            "PARENT_NETPROFIT",
            "is_delisted",
        ],
    )
    df = df[(df["is_delisted"] == 0) & (df["SECURITY_CODE"].map(is_valid_code6))].copy()
    df["rd"] = df["REPORTDATE"].astype(str).str[:10]
    latest = df.sort_values("rd").drop_duplicates("SECURITY_CODE", keep="last")
    code_to_name = latest.set_index("SECURITY_CODE")["SECURITY_NAME_ABBR"].to_dict()
    code_to_board = latest.set_index("SECURITY_CODE")["BOARD_NAME"].fillna("").to_dict()

    sub = df[df["rd"].isin(["2025-12-31", "2026-09-30"])].sort_values("rd")
    scale: dict[str, dict[str, float | None]] = {}
    for code, rd, rev, npv in zip(
        sub["SECURITY_CODE"], sub["rd"], sub["TOTAL_OPERATE_INCOME"], sub["PARENT_NETPROFIT"]
    ):
        rec = scale.setdefault(
            code,
            {"rev_2025_yi": None, "np_2025_yi": None, "rev_2026q3_yi": None, "np_2026q3_yi": None},
        )
        r_val = round(float(rev) / 1e8, 2) if pd.notna(rev) else None
        n_val = round(float(npv) / 1e8, 2) if pd.notna(npv) else None
        if rd == "2025-12-31":
            rec["rev_2025_yi"] = r_val
            rec["np_2025_yi"] = n_val
        elif rd == "2026-09-30":
            rec["rev_2026q3_yi"] = r_val
            rec["np_2026q3_yi"] = n_val
    return code_to_name, code_to_board, scale


def load_mainop_latest() -> dict[str, tuple[str, list[tuple[str, float, float]]]]:
    df = pd.read_parquet(
        CONCEPT_BIZ_PATH,
        columns=["record_type", "report_date", "code", "item_name", "revenue_pct", "revenue_amt"],
    )
    df = df[
        (df["record_type"] == "MAINOP_PRODUCT_PIT")
        & (df["report_date"] >= "2025-01-01")
        & (df["code"].map(is_valid_code6))
    ].copy()
    max_rd = df.groupby("code")["report_date"].transform("max")
    df = df[df["report_date"] == max_rd].sort_values(["code", "revenue_pct"], ascending=[True, False])
    out: dict[str, tuple[str, list[tuple[str, float, float]]]] = {}
    for code, rdt, item, pct, amt in zip(
        df["code"], df["report_date"], df["item_name"], df["revenue_pct"], df["revenue_amt"]
    ):
        nm = re.sub(r"^(?:--+|其中[:：]?)", "", str(item or "").strip()).strip()
        if not nm or nm in ("其他", "其他(补充)", "其他业务", "补充"):
            continue
        p = float(pct) * 100.0 if pd.notna(pct) else 0.0
        a = float(amt) / 1e8 if pd.notna(amt) else 0.0
        if code not in out:
            out[code] = (str(rdt), [])
        if len(out[code][1]) < 4:
            out[code][1].append((nm, round(p, 1), round(a, 2)))
    return out


ORDER_SENT_RE = re.compile(
    r"(?:订单|中标|定点|量产|出货|产能|放量|送样|验证|收入|营收|交付|扩产|签约|在手|试产|供货|框架协议|GW|GWh|万套|万吨|亿元)"
)
CUST_SENT_RE = re.compile(
    r"(?:客户|供应|配套|合作|参股|持股|控股|实控|绑定|供货|送样|链|大厂|巨头|特斯拉|华为|英伟达|宁德|比亚迪|大众|宝马|奔驰|空客|波音|商飞|国网|南网|中核|中广核|航天|中科院|中科大|清华|OpenAI|SpaceX|Starlink|Optimus|Figure|GE|西门子|ABB)"
)
NOISE_SENT_RE = re.compile(
    r"(?:免责声明|风险提示|仅供参考|投资建议|不构成投资|欢迎加入|知识星球|扫码|点击链接|强烈推荐|继续推荐|重大推荐|买入评级|增持评级|目标价|市盈|市净|市销|毛利|净利率|EBITDA|业绩符合预期|业绩超预期|涨停板|连板|打板|炸板|10cm|20cm|30cm|重点标的|关注标的|推荐标的|股价|反弹|回调|跌停|谷份)"
)
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf•·▪]+")


def pick_best_sentence(text: str, stock_name: str, mode: str, require_name: bool = False) -> str:
    if not text:
        return ""
    clean = EMOJI_RE.sub(" ", re.sub(r"[#*_`>|]+", " ", str(text)))
    sents = re.split(r"[。！？!\n；;]+", clean)
    pat = ORDER_SENT_RE if mode == "order" else CUST_SENT_RE
    best = ""
    best_sc = 0
    for s in sents[:60]:
        s = re.sub(r"\s+", " ", s).strip(" ，,：:-")
        if len(s) < 16 or len(s) > 145:
            continue
        if re.match(r"^【[^】]+】.{0,24}$", s):
            continue
        if NOISE_SENT_RE.search(s) or FIN_BAN_RE.search(s):
            continue
        has_nm = bool(stock_name and stock_name in s)
        if require_name and not has_nm:
            continue
        sc = (6 if has_nm else 0) + (4 if pat.search(s) else 0) + (2 if re.search(r"202[56]", s) else 0)
        if sc > best_sc and sc >= (10 if require_name else 4):
            best_sc = sc
            best = s
    return sanitize_text(best, 140)


def scan_zsxq_tgb_ir(
    tax: dict[str, Any],
    target_l1s: set[str],
    code_to_name: dict[str, str],
    code_to_board: dict[str, str],
    seed_codes: set[str],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, str]], dict[str, str], dict[str, str]]:
    broker_ex = {
        c
        for c, b in code_to_board.items()
        if any(x in b for x in ["证券", "银行", "保险", "信托", "多元金融"])
    }
    bad_codes = broker_ex | {"000716", "301299"}

    kw_to_l2: dict[str, set[str]] = defaultdict(set)
    l2_excl: dict[str, list[str]] = {}
    for m in tax["mainlines"]:
        l1_id = m["l1_id"]
        if l1_id not in target_l1s and l1_id != "ML_MEDTECH_AI_BCI":
            continue
        for s in m["subsectors"]:
            l2_id = s["l2_id"]
            if l1_id not in target_l1s and l2_id != "L2_MED_BCI_AI":
                continue
            skws = list(s.get("strict_keywords", []))
            if l2_id == "L2_MED_BCI_AI":
                skws = [k for k in skws if any(x in k for x in ["脑机", "BCI", "脑电", "神经", "植入", "侵入", "Neuralink", "DBS", "经颅磁"])]
            if l2_id == "L2_CNC_MACHINE_AUTO":
                skws = [k for k in skws if k != "激光器"]
            for kw in skws:
                if not kw.startswith("RAW:"):
                    kw_to_l2[kw.lower()].add(l2_id)
            ex = [k.lower() for k in list(m.get("exclude_keywords", [])) + list(s.get("exclude_keywords", [])) if not k.startswith("RAW:")]
            if l2_id == "L2_CNC_MACHINE_AUTO":
                ex += ["光模块", "光芯片", "cpo", "800g", "1.6t"]
            l2_excl[l2_id] = ex

    zh_re = re.compile(build_trie_regex([k for k in kw_to_l2 if not ASCII_RE.match(k)]))
    en_kws = [k for k in kw_to_l2 if ASCII_RE.match(k)]
    en_re = re.compile(r"(?<![A-Za-z0-9])(?:" + build_trie_regex(en_kws) + r")(?![A-Za-z0-9])", re.IGNORECASE)

    df_z = pd.read_parquet(
        ZSXQ_PATH,
        columns=["date", "is_empty_or_ad", "is_recap", "pit_listed_tickers", "n_pit_tickers", "full_clean_text"],
    )
    df_z = df_z[(~df_z["is_empty_or_ad"]) & (~df_z["is_recap"]) & (df_z["n_pit_tickers"] >= 1) & (df_z["n_pit_tickers"] <= 10)]
    df_z = df_z.sort_values("date", ascending=False)

    zsxq_scores: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    zsxq_clues: dict[str, dict[str, str]] = defaultdict(dict)

    for dt, tks, txt in zip(df_z["date"], df_z["pit_listed_tickers"], df_z["full_clean_text"]):
        if not txt or not tks:
            continue
        codes = [c.strip()[:6] for c in tks.split(",") if is_valid_code6(c.strip()[:6]) and c.strip()[:6] not in bad_codes]
        if not codes:
            continue
        t_head = str(txt)[:1600]
        hits: set[str] = set()
        for w in zh_re.findall(t_head):
            hits.update(kw_to_l2[w])
        for w in en_re.findall(t_head):
            hits.update(kw_to_l2[w.lower()])
        if hits:
            w_val = (1.6 if dt >= "2026-01-01" else 0.7) * (1.2 if len(codes) == 1 else (0.9 if len(codes) <= 3 else 0.35))
            t_low = t_head.lower()
            for l2_id in hits:
                if any(e in t_low for e in l2_excl[l2_id]):
                    continue
                for c in codes:
                    zsxq_scores[l2_id][c] += w_val
        if len(codes) <= 4:
            req_nm = len(codes) > 1
            for c in codes:
                if c in seed_codes or (hits and len(codes) <= 2):
                    rec = zsxq_clues[c]
                    if "order" not in rec:
                        s_ord = pick_best_sentence(txt, code_to_name.get(c, ""), "order", require_name=req_nm)
                        if s_ord:
                            rec["order"] = f"知识星球({dt})纪要称：{s_ord}"
                    if "cust" not in rec:
                        s_cus = pick_best_sentence(txt, code_to_name.get(c, ""), "cust", require_name=req_nm)
                        if s_cus:
                            rec["cust"] = f"知识星球({dt})纪要提及：{s_cus}"
                    rec["cnt"] = str(int(rec.get("cnt", "0")) + 1)

    # TGB KOL quotes
    df_t = pd.read_parquet(TGB_PATH, columns=["pub_dt", "code6", "kol", "evidence_quote"])
    df_t = df_t.sort_values("pub_dt", ascending=False)
    tgb_best: dict[str, str] = {}
    for dt, c, kol, q in zip(df_t["pub_dt"], df_t["code6"], df_t["kol"], df_t["evidence_quote"]):
        c = str(c or "").strip()[:6]
        if c not in tgb_best and is_valid_code6(c) and isinstance(q, str) and len(q.strip()) >= 12:
            s_q = sanitize_text(q, 90)
            if s_q:
                tgb_best[c] = f"淘股吧游资({str(dt)[:10]} {kol})聚焦：{s_q}"

    # CNINFO IR QA (?mode=ro)
    con = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    ir_rows = con.execute(
        "SELECT sec_code, trade_date_avail, title, substr(full_text, 1, 1400) FROM ir_qa "
        "WHERE trade_date_avail >= '2025-06-01' ORDER BY trade_date_avail DESC"
    ).fetchall()
    con.close()
    ir_best: dict[str, str] = {}
    for sc, dt, title, txt in ir_rows:
        c = str(sc or "").strip()[:6]
        if c not in ir_best and is_valid_code6(c):
            s_ir = pick_best_sentence(f"{title or ''}。{txt or ''}", code_to_name.get(c, ""), "order")
            if s_ir:
                ir_best[c] = f"公司调研公告({dt})披露：{s_ir}"

    return zsxq_scores, zsxq_clues, tgb_best, ir_best


def format_mainop_clue(mainop_entry: tuple[str, list[tuple[str, float, float]]] | None) -> str:
    if not mainop_entry or not mainop_entry[1]:
        return ""
    rdt, items = mainop_entry
    parts = [f"{nm}{amt:.2f}亿(占{pct:.1f}%)" if amt > 0 else f"{nm}(占{pct:.1f}%)" for nm, pct, amt in items[:3]]
    return f"财报({rdt})主营分产品：" + "、".join(parts)


def build_record(
    code: str,
    name: str,
    assignments: list[dict[str, Any]],
    scale_totals: dict[str, float | None],
    biz_clue: str,
    cust_links: str,
    part_work: str,
    sources: list[str],
) -> dict[str, Any]:
    biz_clean = sanitize_text(biz_clue, 360)
    if not biz_clean:
        biz_clean = "财报未单列该主线业务营收，亦未见明确订单金额披露。"
    cust_clean = sanitize_text(cust_links, 360)
    if not cust_clean:
        cust_clean = "公开公告与2025至2026纪要未实名披露具体大客户或上游供应商。"
    part_clean = sanitize_text(part_work, 360)
    if not part_clean:
        part_clean = f"围绕{assignments[0]['l2_name']}主线提供核心产品与配套服务。"
    return {
        "code6": code,
        "name": name,
        "mainline_assignments": assignments,
        "scale_totals": scale_totals,
        "mainline_biz_clue": biz_clean,
        "customers_suppliers_links": cust_clean,
        "exact_part_work": part_clean,
        "evidence_sources": sorted(set(sources)),
    }


def main() -> None:
    t0 = time.time()
    tax = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    ov_data = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
    overrides: dict[str, dict[str, Any]] = ov_data["overrides"]
    rob_kb: dict[str, dict[str, Any]] = json.loads(ROB_KB_PATH.read_text(encoding="utf-8"))["stocks"]
    rob_roster_md = ROB_ROSTER_PATH.read_text(encoding="utf-8")
    roster_codes = set(re.findall(r"###\s+`(\d{6})\s+", rob_roster_md))

    target_l1s = set(tax["summary"]["clusters"]["mfg_space"])
    l1_names: dict[str, str] = {}
    l2_names: dict[str, str] = {}
    l2_parent: dict[str, str] = {}
    for m in tax["mainlines"]:
        l1_names[m["l1_id"]] = m["l1_name"]
        for s in m["subsectors"]:
            l2_names[s["l2_id"]] = s["l2_name"]
            l2_parent[s["l2_id"]] = m["l1_id"]

    code_to_name, code_to_board, scale_map = load_fundamentals()
    mainop_map = load_mainop_latest()

    seed_codes = set(CURATED_CORE.keys()) | set(overrides.keys()) | set(rob_kb.keys())
    zsxq_scores, zsxq_clues, tgb_best, ir_best = scan_zsxq_tgb_ir(
        tax, target_l1s, code_to_name, code_to_board, seed_codes
    )

    stocks_out: dict[str, dict[str, Any]] = {}
    rob_align_stats: Counter[str] = Counter()

    def get_scale(c: str) -> dict[str, float | None]:
        return scale_map.get(
            c, {"rev_2025_yi": None, "np_2025_yi": None, "rev_2026q3_yi": None, "np_2026q3_yi": None}
        )

    def compose_nonrob_texts(c: str, part_work: str, link_hint: str, extra_src: list[str]) -> tuple[str, str, str, list[str]]:
        srcs = list(extra_src) + ["a_fundamentals_pit"]
        mp_txt = format_mainop_clue(mainop_map.get(c))
        if mp_txt:
            srcs.append("a_concept_business_pit")
        z_rec = zsxq_clues.get(c, {})
        z_ord = z_rec.get("order", "")
        z_cus = z_rec.get("cust", "")
        if z_ord or z_cus:
            srcs.append("zsxq")
        ir_txt = ir_best.get(c, "")
        if ir_txt:
            srcs.append("cninfo_ir_qa")
        tgb_txt = tgb_best.get(c, "")
        if tgb_txt:
            srcs.append("tgb_kol")

        biz_parts = []
        if mp_txt:
            biz_parts.append(mp_txt)
        else:
            biz_parts.append("财报未单列该主线分产品营收")
        if z_ord:
            biz_parts.append(z_ord)
        elif ir_txt:
            biz_parts.append(ir_txt)
        elif not mp_txt:
            biz_parts.append("2025至2026知识星球纪要未披露具体订单金额")
        cust_parts = [p for p in [link_hint, z_cus, tgb_txt] if p]
        return "；".join(biz_parts), "；".join(cust_parts), part_work, srcs


    # --- Priority 1: Buwen Overrides touching mfg_space or L2_MED_BCI_AI ---
    excluded_override_codes: set[str] = set()
    for c, ov in overrides.items():
        if not is_valid_code6(c):
            continue
        asg_raw = ov.get("assignments", [])
        in_scope = any(
            (a["l1_id"] in target_l1s) or (a["l2_id"] == "L2_MED_BCI_AI")
            for a in asg_raw
        )
        if not in_scope:
            excluded_override_codes.add(c)
            continue
        asg = normalize_assignments(
            [(a["l1_id"], a["l2_id"], float(a["weight"])) for a in asg_raw],
            l1_names,
            l2_names,
            l2_parent,
        )
        nf = ov.get("non_fin_facts") or {}
        has_rob = any(a["l1_id"] == "ML_HUMANOID_ROBOT" for a in asg)
        kb_v = rob_kb.get(c, {}) if has_rob else {}
        srcs = ["buwen_overrides", "a_fundamentals_pit"]
        if c in roster_codes:
            srcs.append("robotics_roster")
        if kb_v:
            srcs.append("robotics_kb")

        if not has_rob and c in CURATED_CORE:
            c_part, c_link = CURATED_CORE[c][1], CURATED_CORE[c][2]
            biz, cust, part, s2 = compose_nonrob_texts(c, c_part, c_link, srcs)
            srcs.extend(s2)
        else:
            biz = nf.get("revenue_clue") or kb_v.get("revenue_note") or ""
            cust = nf.get("customers_links") or ""
            if not cust and kb_v:
                cust = "；".join(p for p in [kb_v.get("customers", ""), kb_v.get("suppliers", "")] if p)
            part = nf.get("product_physics") or kb_v.get("exact_part_work") or nf.get("business_role") or ""
            if "未披露具体机器人部件" in part:
                part = ""
            if not biz or not cust or not part:
                c_part, c_link = (CURATED_CORE[c][1], CURATED_CORE[c][2]) if c in CURATED_CORE else (part, cust)
                b2, cu2, p2, s2 = compose_nonrob_texts(c, c_part or part, c_link or cust, srcs)
                biz = biz or b2
                cust = cust or cu2
                part = part or p2
                srcs.extend(s2)
            else:
                if mainop_map.get(c):
                    srcs.append("a_concept_business_pit")
                if zsxq_clues.get(c):
                    srcs.append("zsxq")
                if tgb_best.get(c):
                    srcs.append("tgb_kol")
        name = code_to_name.get(c) or ov.get("name") or kb_v.get("name", "")
        stocks_out[c] = build_record(c, name, asg, get_scale(c), biz, cust, part, srcs)
        if c in rob_kb:
            rob_align_stats["mapped_via_override"] += 1

    # --- Priority 2: Full Robotics KB alignment (all 805 KB entries reconciled!) ---
    for c, kb_v in rob_kb.items():
        if not is_valid_code6(c):
            rob_align_stats["skipped_invalid_or_bj"] += 1
            continue
        if c in stocks_out:
            continue
        if c in excluded_override_codes:
            rob_align_stats["excluded_by_override_other_cluster"] += 1
            continue
        if kb_v.get("theme_l1") != "人形机器人":
            rob_align_stats["other_theme_in_kb_deepseek"] += 1
            continue
        verdict = str(kb_v.get("core_2d_verdict") or "")
        sub_std = str(kb_v.get("sub_link_std") or "")
        if verdict.startswith("D_") or not verdict or sub_std == "无实质机器人业务":
            rob_align_stats["excluded_verdict_D_or_non_robot"] += 1
            continue
        nm = code_to_name.get(c) or str(kb_v.get("name") or "")
        if not nm or "ST" in nm:
            rob_align_stats["skipped_st_or_delisted"] += 1
            continue

        rob_l2 = map_robotics_l2(sub_std, str(kb_v.get("sub_link_l2") or ""), str(kb_v.get("exact_part_work") or ""))
        if c in CURATED_CORE:
            raw_asg = list(CURATED_CORE[c][0])
            if not any(x[0] == "ML_HUMANOID_ROBOT" for x in raw_asg):
                raw_asg.append(("ML_HUMANOID_ROBOT", rob_l2, 0.35))
        else:
            mp_str = format_mainop_clue(mainop_map.get(c))
            sec = infer_robotics_secondary_l2(kb_v, mp_str, code_to_board.get(c, ""))
            if sec and sec[0] != "ML_HUMANOID_ROBOT":
                w_rob = 0.70 if verdict.startswith("T1_") else (0.55 if verdict.startswith("T2_") else 0.35)
                raw_asg = [("ML_HUMANOID_ROBOT", rob_l2, w_rob), (sec[0], sec[1], round(1.0 - w_rob, 2))]
            else:
                raw_asg = [("ML_HUMANOID_ROBOT", rob_l2, 1.0)]
        asg = normalize_assignments(raw_asg, l1_names, l2_names, l2_parent)

        srcs = ["robotics_kb", "robotics_verdict", "a_fundamentals_pit"]
        if c in roster_codes:
            srcs.append("robotics_roster")
        biz = str(kb_v.get("revenue_note") or "")
        if not biz:
            biz = format_mainop_clue(mainop_map.get(c)) or "财报未单列机器人业务营收。"
        if mainop_map.get(c):
            srcs.append("a_concept_business_pit")
        cust = "；".join(p for p in [str(kb_v.get("customers") or ""), str(kb_v.get("suppliers") or "")] if p)
        if zsxq_clues.get(c):
            srcs.append("zsxq")
            if not cust and zsxq_clues[c].get("cust"):
                cust = zsxq_clues[c]["cust"]
        if tgb_best.get(c):
            srcs.append("tgb_kol")
        part = str(kb_v.get("exact_part_work") or "")
        if sub_std and sub_std not in part:
            part = f"细分环节({sub_std})：{part}"
        stocks_out[c] = build_record(c, nm, asg, get_scale(c), biz, cust, part, srcs)
        rob_align_stats[f"mapped_robotics_{verdict[:2]}"] += 1

    # --- Priority 3: Curated Core across all other 9 mfg_space L1 + BCI ---
    for c, (raw_asg, part_work, link_hint) in CURATED_CORE.items():
        if c in stocks_out or c in excluded_override_codes or not is_valid_code6(c):
            continue
        nm = code_to_name.get(c)
        if not nm:
            continue
        asg = normalize_assignments(raw_asg, l1_names, l2_names, l2_parent)
        biz, cust, part, srcs = compose_nonrob_texts(c, part_work, link_hint, [])
        stocks_out[c] = build_record(c, nm, asg, get_scale(c), biz, cust, part, srcs)


    # --- Priority 4: High-confidence 2026 ZSXQ supplement (strict board purity) ---
    l2_allowed_boards: dict[str, tuple[str, ...]] = {
        "L2_SPC_ROCKET_SAT": ("航天", "航空", "军工", "通信", "小金属", "金属", "通用设备", "专用设备"),
        "L2_SPC_TERM_COMPUTE": ("航天", "通信", "军工", "计算机", "软件"),
        "L2_LA_EVTOL_DRONE": ("航空", "航天", "汽车", "通用设备", "专用设备", "电机", "化学纤维"),
        "L2_LA_ATC_INFRA": ("军工", "通信", "软件", "计算机"),
        "L2_BAT_SOLID_EQUIP": ("电池", "自动化", "通用设备", "专用设备", "化学", "塑料"),
        "L2_BAT_CELL_MATERIALS": ("电池", "化学", "塑料", "能源金属", "工业金属"),
        "L2_BAT_LITHIUM_SODIUM": ("能源金属", "小金属", "电池", "农化", "化学"),
        "L2_SG_STORAGE": ("光伏", "电源", "电池", "电网"),
        "L2_SG_GRID_EXPORT": ("电网", "电源", "电机", "电力"),
        "L2_SW_SOLAR_PV": ("光伏", "玻璃", "金属新材料"),
        "L2_SW_WIND_POWER": ("风电", "电网", "塑料", "玻璃"),
        "L2_NF_FUSION": ("电源", "电网", "专用设备", "通用设备", "金属", "特钢", "军工", "通信", "化学"),
        "L2_NF_NUCLEAR_PWR": ("电力", "电源", "专用设备", "通用设备", "电机", "基础建设", "小金属"),
        "L2_AUTO_OEM": ("乘用车", "商用车", "摩托", "汽车"),
        "L2_AUTO_AD_COCKPIT": ("汽车", "软件", "计算机", "光学"),
        "L2_AUTO_PARTS": ("汽车", "橡胶", "塑料", "通用设备", "工业金属"),
        "L2_QC_QUANTUM": ("通信", "软件", "计算机", "半导体", "通用设备", "光学"),
        "L2_QC_CYBERSEC": ("软件", "计算机", "IT服务"),
        "L2_CNC_MACHINE_AUTO": ("通用设备", "自动化", "专用设备", "电机"),
        "L2_ADV_3D_PRINTING": ("通用设备", "专用设备", "金属", "自动化", "小金属"),
        "L2_CNC_CONSTRUCTION": ("工程机械", "通用设备", "专用设备"),
        "L2_CNC_RAIL_MINING": ("轨交", "工程机械", "专用设备", "通用设备", "基础建设"),
    }
    p4_blacklist = {
        "600309", "600941", "601728", "600050", "002827", "301360",
        "002203", "002062", "600893", "600391", "688002", "600345",
        "603135", "001400", "002342", "002544", "300004", "300174",
    }
    for l2_id, allow_kw in l2_allowed_boards.items():
        min_sc = 5.0 if l2_id in ("L2_ADV_3D_PRINTING", "L2_LA_ATC_INFRA", "L2_LA_EVTOL_DRONE", "L2_CNC_RAIL_MINING") else 18.0
        ranked = sorted(zsxq_scores.get(l2_id, {}).items(), key=lambda x: -x[1])
        added = 0
        for c, sc in ranked:
            if added >= 8 or sc < min_sc:
                break
            if c in stocks_out or c in excluded_override_codes or c in p4_blacklist or not is_valid_code6(c):
                continue
            nm = code_to_name.get(c, "")
            bd = code_to_board.get(c, "")
            if not nm or "ST" in nm or not any(k in bd for k in allow_kw):
                continue
            l1_id = l2_parent[l2_id]
            asg = normalize_assignments([(l1_id, l2_id, 1.0)], l1_names, l2_names, l2_parent)
            mp_str = format_mainop_clue(mainop_map.get(c))
            part = f"所属{bd or l2_names[l2_id]}产业链，主营产品聚焦{mp_str.replace('财报(', '').split('主营分产品：')[-1] if '主营分产品：' in mp_str else l2_names[l2_id]}，配套下游{l1_names[l1_id]}核心制造需求。"
            biz, cust, part2, srcs = compose_nonrob_texts(c, part, "", [])
            stocks_out[c] = build_record(c, nm, asg, get_scale(c), biz, cust, part2, srcs)
            added += 1

    # --- Hard Validation Assertions ---
    l1_cov: Counter[str] = Counter()
    l2_cov: Counter[str] = Counter()
    dual_cnt = 0
    for c, rec in stocks_out.items():
        assert is_valid_code6(c), f"Invalid/BJ code6: {c}"
        asg = rec["mainline_assignments"]
        assert 1 <= len(asg) <= 3, f"Bad assignment count for {c}: {len(asg)}"
        w_sum = round(sum(a["weight"] for a in asg), 6)
        assert abs(w_sum - 1.0) < 1e-6, f"Weights not 1.0 for {c}: {w_sum}"
        if len(asg) >= 2:
            dual_cnt += 1
        for a in asg:
            assert a["l1_id"] in l1_names and a["l2_id"] in l2_names
            assert a["l1_name"] == l1_names[a["l1_id"]] and a["l2_name"] == l2_names[a["l2_id"]]
            l1_cov[a["l1_id"]] += 1
            l2_cov[a["l2_id"]] += 1
        for fld in ("mainline_biz_clue", "customers_suppliers_links", "exact_part_work"):
            assert not FIN_BAN_RE.search(rec[fld]), f"Financial valuation leak in {c}.{fld}: {rec[fld]}"

    for must_c in ("300949", "001232", "300258", "003033", "603667", "688787", "002050", "601689", "603305", "603596", "002920", "688333", "688433", "688027", "002173"):
        assert must_c in stocks_out, f"Missing mandatory stock {must_c}"
    for anti_c in ("000030", "300124"):
        assert anti_c in stocks_out and all(a["l1_id"] != "ML_HUMANOID_ROBOT" for a in stocks_out[anti_c]["mainline_assignments"]), f"Anti-robot leak in {anti_c}"
    for excl_c in ("002242", "603486", "300308"):
        assert excl_c not in stocks_out, f"Other-cluster excluded stock leaked: {excl_c}"

    payload = {
        "schema_version": "1.2.0",
        "cluster": "mfg_space",
        "generated_at": GENERATED_AT,
        "summary": {
            "total_stocks": len(stocks_out),
            "multi_mainline_stocks": dual_cnt,
            "l1_coverage": dict(l1_cov.most_common()),
            "l2_coverage": dict(l2_cov.most_common()),
            "robotics_kb_alignment": {
                "source_kb_total": len(rob_kb),
                "source_kb_verified": sum(1 for v in rob_kb.values() if v.get("zsxq_verified_at")),
                "roster_44_covered": sum(1 for c in roster_codes if c in stocks_out),
                "breakdown": dict(rob_align_stats),
            },
        },
        "stocks": dict(sorted(stocks_out.items())),
    }
    tmp_path = OUT_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, OUT_PATH)
    print(f"BUILT {OUT_PATH} in {time.time()-t0:.2f}s | stocks={len(stocks_out)} | multi_ml={dual_cnt}")
    print("L1 coverage:", dict(l1_cov.most_common()))
    print("L2 count:", len(l2_cov), "robotics_kb_alignment:", payload["summary"]["robotics_kb_alignment"])


if __name__ == "__main__":
    main()
