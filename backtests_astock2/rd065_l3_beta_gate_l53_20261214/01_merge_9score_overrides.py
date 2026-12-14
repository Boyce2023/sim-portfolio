import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
"""RD065 Task 1: Vet and apply clean non-financial overrides (effective_date 2026-12-14) & refresh Front-Sight."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
MM_DIR = REPO / "sim-portfolio/data/mainline_master"
RD064_DIR = REPO / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
RD065_DIR = REPO / "sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214"
TAX_PATH = REPO / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/mainline_taxonomy_v1.json"
OPS_PY = REPO / "sim-portfolio/scripts/mainline_master_ops.py"
ROSTER_PY = RD064_DIR / "05_build_frontsight_roster.py"
PIT_PQ = MM_DIR / "all_a_mainline_pit_5y.parquet"
LIVE_JSON = MM_DIR / "all_a_mainline_live_master.json"
OV_JSON = MM_DIR / "buwen_mainline_overrides.json"
EFF_DATE = "2026-12-14"
SRC_TAG = "rd065_9score_live_audit_20261214"

T1 = "T1_双硬核核心"
T2 = "T2_中军与新切活票"
T3 = "T3_弱共振慢票"
T4 = "T4_边缘观察"


def _ov(
    c6: str, name: str, asgns: list[tuple[str, str, float, str]],
    note: str, excl: list[str] | None = None, dem: list[str] | None = None,
    action: str = "pin_mainlines", cat: str = "rehome",
) -> dict[str, Any]:
    return {
        "code6": c6, "name": name, "effective_date": EFF_DATE, "source": f"{SRC_TAG}_{cat}",
        "action": action,
        "assignments": [{"l1_id": l1, "l2_id": l2, "weight": w, "tier_hint": th} for l1, l2, w, th in asgns],
        "exclude_l1": excl or [], "demote_l1": dem or [],
        "non_fin_facts": {"business_role": note}, "buwen_note": note, "_cat": cat,
    }

def build_curated_overrides() -> list[dict[str, Any]]:
    """Build strictly vetted non-financial overrides across Huawei, ZSXQ gaps, and RD064 noise exclusions."""
    items: list[dict[str, Any]] = [
        # --- 1. Severe L1 Misclassifications & Multi-Mainline Re-homes (Huawei + ZSXQ B1/A1) ---
        _ov("002415", "海康威视", [("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.70, T1), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.30, T2)],
            "清理券商错归：智能安防视觉大模型与工业视觉龙头+汽车电子车载视觉", excl=["ML_BROKER_INSURANCE_FINTECH"], cat="rehome"),
        _ov("603019", "中科曙光", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0, T1)],
            "清理机器人错归：国产液冷智算服务器与超算集群总龙头", excl=["ML_HUMANOID_ROBOT"], cat="rehome"),
        _ov("002027", "分众传媒", [("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU", 1.0, T2)],
            "清理白酒错归：楼宇梯媒广告与AI营销投放龙头", excl=["ML_CONSUMER_NEW_RETAIL"], cat="rehome"),
        _ov("300677", "英科医疗", [("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD", 1.0, T2)],
            "清理白酒错归：一次性丁腈手套及医疗防护耗材龙头", excl=["ML_CONSUMER_NEW_RETAIL"], cat="rehome"),
        _ov("300843", "胜蓝股份", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.65, T2), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.35, T2)],
            "清理机器人错归：国产算力高速铜缆连接器+消费电子连接器", excl=["ML_HUMANOID_ROBOT"], cat="rehome"),
        _ov("605333", "沪光股份", [("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0, T2)],
            "清理机器人错归：汽车高压线束占95.8%，配套问界与鸿蒙智行", excl=["ML_HUMANOID_ROBOT"], cat="rehome"),
        _ov("002456", "欧菲光", [("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65, T2), ("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 0.35, T2)],
            "清理机器人错归：智能手机光学模组占71.6%+智驾车载镜头传感器", excl=["ML_HUMANOID_ROBOT"], cat="rehome"),
        _ov("002906", "华阳集团", [("ML_AUTO_EV_AD", "L2_AUTO_AD_COCKPIT", 1.0, T2)],
            "清理机器人错归：汽车电子占73.1%，配套智能座舱与ARHUD", excl=["ML_HUMANOID_ROBOT"], cat="rehome"),
        _ov("002046", "国机精工", [("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT", 0.55, T2), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.45, T2)],
            "清理机器人错归：航天特种轴承占44.3%+超硬材料与金刚石散热", excl=["ML_HUMANOID_ROBOT"], cat="rehome"),
        _ov("301285", "鸿日达", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.60, T2), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.40, T2)],
            "清理晶圆封测错归：高速算力连接器散热件+消费电子精密组件", excl=["ML_SEMI_EQUIP_MAT_PACK"], cat="rehome"),
        _ov("301269", "华大九天", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0, T1)],
            "归位半导体核心工具链：国产全流程EDA软件占76.7%", excl=["ML_MEMORY_DOMESTIC_IC"], cat="rehome"),
        _ov("301165", "锐捷网络", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.65, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.35, T2)],
            "扶正国产算力主线：国产NPO液冷与超节点交换机核心", cat="rehome"),
        _ov("002436", "兴森科技", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.55, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.45, T1)],
            "扶正国产ABF封装载板主线+高端AI服务器PCB", cat="rehome"),
        _ov("600176", "中国巨石", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.60, T1), ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT", 0.40, T2)],
            "重定AI低介电电子布与全球玻纤核心龙头归属", cat="rehome"),
        _ov("002080", "中材科技", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.60, T1), ("ML_SOLAR_WIND", "L2_SW_WIND_POWER", 0.40, T2)],
            "重定AI特种低介电电子布核心+风电叶片主业", cat="rehome"),
        _ov("002353", "杰瑞股份", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.55, T1), ("ML_COAL_OIL_GAS", "L2_COG_OIL_GAS", 0.45, T2)],
            "重定AIDC燃机发电设备核心+油服高端装备", cat="rehome"),
        _ov("000338", "潍柴动力", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.55, T1), ("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.45, T2)],
            "重定AIDC柴发与SOFC电源核心+重卡动力总成", cat="rehome"),
        _ov("603296", "华勤技术", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55, T1), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.45, T2)],
            "重定国产AI超节点服务器ODM核心+消费电子智能硬件", cat="rehome"),
        _ov("002484", "江海股份", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.60, T1), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.40, T2)],
            "重定AIDC超级电容核心+铝电解薄膜电容龙头", cat="rehome"),
        _ov("605589", "圣泉集团", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.60, T1), ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT", 0.40, T2)],
            "重定M9碳氢树脂与高频高速电子树脂核心", cat="rehome"),
        _ov("300285", "国瓷材料", [("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 0.55, T2), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.45, T2)],
            "纠正T4误降级：MLCC电子陶瓷粉体+半导体陶瓷材料龙头", cat="rehome"),
        _ov("002536", "飞龙股份", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.60, T1), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.40, T2)],
            "重定AIDC液冷电子水泵与服务器热管理核心+汽车热管理", cat="rehome"),
        _ov("601126", "四方股份", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.60, T1), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.40, T2)],
            "重定AIDC固态变压器SST与HVDC电源+特高压电网二次设备", cat="rehome"),
        _ov("600172", "黄河旋风", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.60, T2), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.40, T2)],
            "重定8英寸金刚石热沉散热片归属，移除光模块错配", cat="rehome"),
        _ov("002975", "博杰股份", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.60, T2), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.40, T3)],
            "重定AI服务器与光芯片测试自动化设备，清理机器人错归", excl=["ML_HUMANOID_ROBOT"], cat="rehome"),
        _ov("688686", "奥普特", [("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.60, T2), ("ML_HUMANOID_ROBOT", "L2_ROB_DATA_TEST_SENSOR", 0.40, T2)],
            "扶正3C物理AI机器视觉核心主业+具身视觉检测", cat="rehome"),
        _ov("300017", "网宿科技", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING", 0.60, T2), ("ML_QUANTUM_CYBERSEC", "L2_QC_CYBERSEC", 0.40, T2)],
            "补充边缘算力CDN与网络安全双主线归属", cat="rehome"),
        _ov("688031", "星环科技", [("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.60, T2), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.40, T2)],
            "扶正国产AI向量数据库与大模型语料工具主线", cat="rehome"),
        _ov("300925", "法本信息", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 1.0, T2)],
            "归位鸿蒙生态与软件开发+昇腾算力调优", cat="rehome"),
        _ov("002706", "良信股份", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.60, T2), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.40, T2)],
            "重定华为800V直流固态断路器核心配套与AIDC配电", cat="rehome"),
        _ov("300489", "光智科技", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.60, T1), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.40, T2)],
            "重定磷化铟光芯片衬底与红外光学核心材料", cat="rehome"),
        _ov("002384", "东山精密", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.60, T1), ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.40, T2)],
            "扶正AI光通信PCB主升主线优先权重+果链柔性板", cat="rehome"),
    ]
    return items

def build_tier_and_noise_overrides() -> list[dict[str, Any]]:
    """Build undisputed T1 tier upgrades and RD064/ZSXQ noise exclusions."""
    items: list[dict[str, Any]] = [
        # --- 2. Undisputed T1 Core Upgrades (bypassing deep_l2 <=55 chain cap) ---
        _ov("688352", "颀中科技", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.65, T1), ("ML_MEMORY_DOMESTIC_IC", "L2_IC_CIS_RF_MCU", 0.35, T2)],
            "海思驱动先进封测与Bumping/硅电容封测稀缺标的", cat="tier_t1"),
        _ov("688372", "伟测科技", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 0.70, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_SERVER_TEST", 0.30, T2)],
            "国产高端GPU与昇腾芯片晶圆及成品测试核心一供", cat="tier_t1"),
        _ov("688535", "华海诚科", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 1.0, T1)],
            "国产高端芯片环氧塑封料核心龙头，突破海外垄断", cat="tier_t1"),
        _ov("688702", "盛科通信", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 1.0, T1)],
            "国产以太网交换芯片总龙头，配套超节点高速互联", cat="tier_t1"),
        _ov("000034", "神州数码", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.70, T1), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.30, T2)],
            "神州鲲泰昇腾液冷超节点整机核心伙伴", cat="tier_t1"),
        _ov("000938", "紫光股份", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.70, T1), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.30, T2)],
            "新华三国产算力交换机与AI服务器核心总龙头", cat="tier_t1"),
        _ov("600839", "四川长虹", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.55, T2), ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_HOME_APPL", 0.45, T2)],
            "参股华鲲振宇供昇腾鲲鹏整机+黑电与ICT主业", cat="tier_t1"),
        _ov("300339", "润和软件", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.70, T1), ("ML_DEEPSEEK_AI_APP", "L2_DS_DEPLOY_ECO", 0.30, T2)],
            "开源鸿蒙核心共建底座与昇腾CANN算子适配龙头", cat="tier_t1"),
        _ov("301236", "软通动力", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.65, T1), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.35, T1)],
            "鸿蒙开源底座+软通计算机同方昇腾整机核心", cat="tier_t1"),
        _ov("002272", "川润股份", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.60, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.40, T2)],
            "华为超节点冷板与浸没式液冷核心供应商", cat="tier_t1"),
        _ov("688141", "杰华特", [("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG", 0.55, T1), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.45, T1)],
            "国产服务器DrMOS一供与800V高压电源管理芯片核心", cat="tier_t1"),
        _ov("002364", "中恒电气", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.80, T1), ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.20, T3)],
            "800V HVDC高压直流电源龙头，数据中心电源占64%", cat="tier_t1"),
        _ov("300750", "宁德时代", [("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.70, T1), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.30, T2)],
            "全球动力与储能电池绝对总龙头", cat="tier_t1"),
        _ov("002594", "比亚迪", [("ML_AUTO_EV_AD", "L2_AUTO_OEM", 0.75, T1), ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.25, T2)],
            "全球新能源乘用车与智驾整车总龙头", cat="tier_t1"),
        _ov("601100", "恒立液压", [("ML_HUMANOID_ROBOT", "L2_ROB_CORE_HARDWARE", 0.55, T1), ("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION", 0.45, T1)],
            "精密液压总龙头+T链人形机器人线性执行器丝杠核心", cat="tier_t1"),
        _ov("300274", "阳光电源", [("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.70, T1), ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV", 0.30, T2)],
            "全球大储构网型PCS与光伏逆变器绝对总龙头", cat="tier_t1"),
        _ov("300604", "长川科技", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0, T1)],
            "国产半导体测试机与分选机绝对龙头", cat="tier_t1"),
        _ov("688361", "中科飞测", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0, T1)],
            "国产前道量检测设备总龙头", cat="tier_t1"),
        _ov("002156", "通富微电", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_FOUNDRY_PACK", 1.0, T1)],
            "AMD与国产算力Chiplet先进封测核心龙头", cat="tier_t1"),
        _ov("688120", "华海清科", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0, T1)],
            "国产CMP抛光设备唯一总龙头", cat="tier_t1"),
        _ov("688200", "华峰测控", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0, T1)],
            "国产半导体模拟及SoC测试机核心龙头", cat="tier_t1"),
        _ov("688037", "芯源微", [("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_EQUIP", 1.0, T1)],
            "国产前道涂胶显影与清洗设备唯一龙头", cat="tier_t1"),
        _ov("300014", "亿纬锂能", [("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS", 0.60, T1), ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE", 0.40, T2)],
            "动力与储能大圆柱电芯核心龙头", cat="tier_t1"),
        _ov("002028", "思源电气", [("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT", 0.80, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.20, T2)],
            "特高压变压器与电网设备出海总龙头", cat="tier_t1"),
        _ov("600276", "恒瑞医药", [("ML_INNOVATIVE_PHARMA_CXO", "L2_PHM_INNOVATIVE_GLP1", 1.0, T1)],
            "国内创新药与ADC双抗出海绝对龙头", cat="tier_t1"),
        _ov("688111", "金山办公", [("ML_DEEPSEEK_AI_APP", "L2_DS_AGENT_SAAS", 0.70, T1), ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA", 0.30, T2)],
            "国产AI办公软件绝对龙头，非弱共振慢票", cat="tier_t1"),
        _ov("600160", "巨化股份", [("ML_CHEMICAL_MATERIALS", "L2_CHM_FLUORINE_AGRI", 0.75, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_COOLING_POWER", 0.25, T2)],
            "三代制冷剂绝对龙头+浸没式液冷氟化液", cat="tier_t1"),
        _ov("002475", "立讯精密", [("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD", 0.65, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.35, T1)],
            "果链精密制造总龙头+高速铜缆AEC核心", cat="tier_t1"),
        _ov("300395", "菲利华", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.60, T1), ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS", 0.40, T2)],
            "AI石英电子布+半导体光掩膜基板核心", cat="tier_t1"),
        _ov("688668", "鼎通科技", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.80, T1), ("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 0.20, T3)],
            "AI高速背板与IO连接器核心龙头", cat="tier_t1"),
        _ov("002008", "大族激光", [("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_PCB_DRILL", 0.65, T1), ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 0.35, T2)],
            "PCB钻孔曝光设备绝对龙头+智能制造装备", cat="tier_t1"),
        _ov("002897", "意华股份", [("ML_DOMESTIC_AI_HUAWEI", "L2_DA_CHIP_ASCEND", 0.65, T1), ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT", 0.35, T2)],
            "华为高速背板连接器与光模块笼子核心", cat="tier_t1"),
        # --- 3. RD064 (4) + ZSXQ (2) Verified Noise Exclusions ---
        _ov("688485", "九州一轨", [("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING", 1.0, T3)],
            "RD064杂票清理：法定主营为声屏障与轨交减振系统，严禁混入海外AI光模块/CPO",
            excl=["ML_OVERSEAS_AI_COMPUTE", "ML_DOMESTIC_AI_HUAWEI"], cat="noise_excl"),
        _ov("300909", "汇创达", [("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE", 1.0, T3)],
            "RD064杂票清理：主营导光结构件与信号传输元件（27亿小票），严禁混入3D打印核心",
            excl=["ML_CNC_MACHINERY"], cat="noise_excl"),
        _ov("688628", "优利德", [("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO", 1.0, T3)],
            "RD064杂票清理：主营通用测试测量仪器仪表（25亿小票），严禁混入海外AI光模块或3D打印",
            excl=["ML_OVERSEAS_AI_COMPUTE"], cat="noise_excl"),
        _ov("603999", "读者传媒", [("ML_SOE_MA_ENV_HYDROGEN", "L2_SME_SOE_MA", 1.0, T4)],
            "RD064杂票清理：主营教材教辅与一般图书出版（12亿微盘），严禁混入AI算力部署",
            excl=["ML_DEEPSEEK_AI_APP"], cat="noise_excl"),
        _ov("605255", "天普股份", [("ML_AUTO_EV_AD", "L2_AUTO_PARTS", 1.0, T4)],
            "ZSXQ噪声清理：主营汽车发动机软管总成占74%且含风险提示，严禁归入国产算力",
            excl=["ML_DOMESTIC_AI_HUAWEI"], cat="noise_excl"),
        _ov("603031", "安孚科技", [("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION", 1.0, T4)],
            "ZSXQ噪声清理：主营碱性碳性小电池占91%以上，参股题材非光模块或半导体核心",
            excl=["ML_OVERSEAS_AI_COMPUTE", "ML_SEMI_EQUIP_MAT_PACK"], cat="noise_excl"),
    ]
    return items

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RD065_DIR.mkdir(parents=True, exist_ok=True)
    tax = json.loads(TAX_PATH.read_text(encoding="utf-8"))
    l2_to_l1 = {s["l2_id"]: m["l1_id"] for m in tax["mainlines"] for s in m["subsectors"]}
    existing_ovs = json.loads(OV_JSON.read_text(encoding="utf-8")).get("overrides", {})
    live_before = json.loads(LIVE_JSON.read_text(encoding="utf-8")).get("stocks", {})
    fs_before = json.loads((RD064_DIR / "frontsight_live_82tracks_20261214.json").read_text(encoding="utf-8"))

    pit_sha_before = _sha256(PIT_PQ)
    pit_mtime_before = PIT_PQ.stat().st_mtime

    raw_items = build_curated_overrides() + build_tier_and_noise_overrides()
    seen: set[str] = set()
    clean_payload: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}
    for it in raw_items:
        c6 = it["code6"]
        assert c6 not in seen, f"Duplicate code6: {c6}"
        assert not c6.startswith(("4", "8", "92")), f".BJ violation: {c6}"
        assert c6 not in existing_ovs or existing_ovs[c6]["source"].startswith(SRC_TAG), f"Prior override conflict: {c6}"
        seen.add(c6)
        for a in it["assignments"]:
            assert a["l2_id"] in l2_to_l1 and l2_to_l1[a["l2_id"]] == a["l1_id"], f"Invalid taxonomy {c6}: {a}"
        cat = it.pop("_cat")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        clean_payload.append(it)

    tmp_json = Path("/tmp/rd065_overrides_payload.json")
    tmp_json.write_text(json.dumps(clean_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.run(["/opt/homebrew/bin/python3.13", str(OPS_PY), "override", str(tmp_json)], check=True)
    subprocess.run(["/opt/homebrew/bin/python3.13", str(ROSTER_PY)], check=True)

    pit_sha_after = _sha256(PIT_PQ)
    pit_mtime_after = PIT_PQ.stat().st_mtime
    assert pit_sha_before == pit_sha_after and pit_mtime_before == pit_mtime_after, "PIT 5Y parquet modified!"

    live_after = json.loads(LIVE_JSON.read_text(encoding="utf-8")).get("stocks", {})
    fs_after = json.loads((RD064_DIR / "frontsight_live_82tracks_20261214.json").read_text(encoding="utf-8"))
    ov_after = json.loads(OV_JSON.read_text(encoding="utf-8")).get("overrides", {})

    diffs = []
    for it in clean_payload:
        c6 = it["code6"]
        b_rec, a_rec = live_before.get(c6, {}), live_after.get(c6, {})
        diffs.append({
            "code6": c6, "name": it["name"], "source": it["source"],
            "before_l1": b_rec.get("primary_l1_id"), "before_l2": b_rec.get("primary_l2_id"), "before_tier": b_rec.get("primary_core_tier"),
            "after_l1": a_rec.get("primary_l1_id"), "after_l2": a_rec.get("primary_l2_id"), "after_tier": a_rec.get("primary_core_tier"),
            "override_applied": a_rec.get("override_applied"),
        })
        assert a_rec.get("primary_l1_id") == it["assignments"][0]["l1_id"], f"Mismatch after override {c6}"

    def _fs_hits(fs_obj: dict[str, Any], code_set: set[str]) -> list[tuple[str, str, str]]:
        out = []
        for t in fs_obj.get("tracks", []):
            for sec in ("youzi_top5", "whitehorse_top2"):
                for r in t.get(sec, []):
                    if r["code6"] in code_set:
                        out.append((t["l2_id"], sec, r["code6"]))
        return out

    noise_set = {"688485", "300909", "688628", "603999", "605255", "603031"}
    audit = {
        "effective_date": EFF_DATE,
        "pit_5y_untouched": True,
        "pit_5y_sha256": pit_sha_after,
        "overrides_before": len(existing_ovs),
        "overrides_added": len(clean_payload),
        "overrides_after": len(ov_after),
        "category_counts": cat_counts,
        "noise_in_frontsight_before": _fs_hits(fs_before, noise_set),
        "noise_in_frontsight_after": _fs_hits(fs_after, noise_set),
        "diffs": diffs,
    }
    (RD065_DIR / "rd065_task1_override_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TASK1_OK] added={len(clean_payload)} ({cat_counts}) | total_overrides={len(ov_after)} | PIT_untouched=True")
    print(f"  noise_frontsight: {audit['noise_in_frontsight_before']} -> {audit['noise_in_frontsight_after']}")


if __name__ == "__main__":
    main()
