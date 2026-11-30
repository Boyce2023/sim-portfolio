#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2b_factors_part1.py
Strictly PIT factor engine for W2B Domains 1 & 2 (230 factors total):
  - Domain 1 (115 factors, D1_PolicyLLM_820_Routing): Policy LLM 820+1178 cols x SW2/Style/Stock interactions,
    Three-Way Capital Routing Law, 10 Hard Levers, Policy Cluster x Oversold, Pillar2/3, V3/ETF/Crisis Origin.
  - Domain 2 (115 factors, D2_IndustryHeat_InstLead_RetailLag, 2021+): De-drifted SW2 & SUB_THEME shares/surges,
    Inst_Lead_Minus_Retail_Lag golden signals, Unipolar vs Fast-Rotation Regime, Heat x Prev-Leader Resonance.
Supports `--mode slice`, `--mode cache_selected`, and `--cutoff 2024-12-31`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2b_common import (
    DATA_DIR,
    PILLAR_DIR,
    POLY_DIR,
    TMP_SLICE_DIR,
    W1B_DIR,
    W1_DIR,
    W2B_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    causal_z_1d,
    check_mem,
    compute_beta120_eval,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    map_pub_dt_to_idx,
    rolling_max,
    rolling_mean,
    rolling_sum,
    sqlite_ro,
    stream_pit_parquet,
    within_sw_rank_pct,
)

# Fixed prior mapping from SW2 -> primary & secondary institutional SUB_THEMEs (zero future data)
SW2_TO_SUBTHEMES: dict[str, list[str]] = {
    "半导体": ["SUB_SEMI_EQUIP_MAT", "SUB_MEMORY_CHIP", "SUB_AI_CHIP_COMPUTE", "SUB_IC_DESIGN_SIC"],
    "电子化学品Ⅱ": ["SUB_SEMI_EQUIP_MAT"],
    "元件": ["SUB_PCB_CCL", "SUB_MLCC_PASSIVE"],
    "消费电子": ["SUB_CONSUMER_ELEC_APPLE"],
    "光学光电子": ["SUB_CONSUMER_ELEC_APPLE", "SUB_MLCC_PASSIVE"],
    "其他电子Ⅱ": ["SUB_CONSUMER_ELEC_APPLE", "SUB_SEMI_EQUIP_MAT"],
    "通信设备": ["SUB_OPTICAL_CPO", "SUB_HIGHSPEED_CONNECT_COPPER", "SUB_FIBER_LASER_COMM"],
    "通信服务": ["SUB_DATA_ELEMENT_DIGITAL", "SUB_OPTICAL_CPO"],
    "计算机设备": ["SUB_AI_CHIP_COMPUTE", "SUB_CYBERSEC_XINCHUANG"],
    "软件开发": ["SUB_AI_AGENT_SAAS", "SUB_CYBERSEC_XINCHUANG", "SUB_HUAWEI_ECO"],
    "IT服务Ⅱ": ["SUB_DATA_ELEMENT_DIGITAL", "SUB_HUAWEI_ECO", "SUB_AI_AGENT_SAAS"],
    "证券Ⅱ": ["SUB_BROKER_FINTECH"],
    "多元金融": ["SUB_BROKER_FINTECH", "SUB_INSURANCE"],
    "保险Ⅱ": ["SUB_INSURANCE"],
    "国有大型银行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "股份制银行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "城商行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "农商行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "电池": ["SUB_LITHIUM_BATTERY", "SUB_SOLID_STATE_BATTERY"],
    "能源金属": ["SUB_LITHIUM_BATTERY"],
    "光伏设备": ["SUB_SOLAR_PV"],
    "风电设备": ["SUB_WIND_POWER"],
    "电网设备": ["SUB_ENERGY_STORAGE_GRID"],
    "其他电源设备Ⅱ": ["SUB_LIQUID_COOLING_DC_POWER", "SUB_ENERGY_STORAGE_GRID"],
    "电机Ⅱ": ["SUB_HUMANOID_ROBOT"],
    "自动化设备": ["SUB_HUMANOID_ROBOT", "SUB_CNC_AUTOMATION"],
    "通用设备": ["SUB_LIQUID_COOLING_DC_POWER", "SUB_CNC_AUTOMATION"],
    "专用设备": ["SUB_SEMI_EQUIP_MAT", "SUB_CNC_AUTOMATION"],
    "轨交设备Ⅱ": ["SUB_RAIL_MACHINERY"],
    "工程机械": ["SUB_RAIL_MACHINERY"],
    "航天装备Ⅱ": ["SUB_COMMERCIAL_SPACE", "SUB_DEFENSE_AERO"],
    "航空装备Ⅱ": ["SUB_LOW_ALTITUDE_EVTOL", "SUB_DEFENSE_AERO"],
    "航海装备Ⅱ": ["SUB_DEFENSE_AERO"],
    "军工电子Ⅱ": ["SUB_DEFENSE_AERO", "SUB_COMMERCIAL_SPACE"],
    "地面兵装Ⅱ": ["SUB_DEFENSE_AERO"],
    "乘用车": ["SUB_EV_OEM"],
    "商用车": ["SUB_EV_OEM"],
    "汽车零部件": ["SUB_AUTO_PARTS", "SUB_AUTO_DRIVING"],
    "汽车服务": ["SUB_AUTO_DRIVING"],
    "化学制药": ["SUB_INNOVATIVE_PHARMA"],
    "生物制品": ["SUB_INNOVATIVE_PHARMA"],
    "医疗服务": ["SUB_CXO_LIFE_SCI", "SUB_MEDTECH_SERVICE"],
    "医疗器械": ["SUB_MEDTECH_SERVICE"],
    "中药Ⅱ": ["SUB_TCM_PHARMA_RETAIL"],
    "医药商业": ["SUB_TCM_PHARMA_RETAIL"],
    "白酒Ⅱ": ["SUB_BAIJIU"],
    "非白酒": ["SUB_FOOD_BEV_NEWCONSUME"],
    "饮料乳品": ["SUB_FOOD_BEV_NEWCONSUME"],
    "食品加工": ["SUB_FOOD_BEV_NEWCONSUME"],
    "休闲食品": ["SUB_FOOD_BEV_NEWCONSUME"],
    "调味发酵品Ⅱ": ["SUB_FOOD_BEV_NEWCONSUME"],
    "养殖业": ["SUB_AGRI_HOG_SEED"],
    "种植业": ["SUB_AGRI_HOG_SEED"],
    "饲料": ["SUB_AGRI_HOG_SEED"],
    "动物保健Ⅱ": ["SUB_AGRI_HOG_SEED"],
    "农产品加工": ["SUB_AGRI_HOG_SEED"],
    "房地产开发": ["SUB_REAL_ESTATE"],
    "房地产服务": ["SUB_REAL_ESTATE"],
    "基础建设": ["SUB_INFRA_CEMENT", "SUB_SOE_MA"],
    "专业工程": ["SUB_INFRA_CEMENT"],
    "水泥": ["SUB_INFRA_CEMENT"],
    "玻璃玻纤": ["SUB_INFRA_CEMENT"],
    "装修建材": ["SUB_INFRA_CEMENT"],
    "装修装饰Ⅱ": ["SUB_REAL_ESTATE", "SUB_INFRA_CEMENT"],
    "油气开采Ⅱ": ["SUB_OIL_GAS"],
    "油服工程": ["SUB_OIL_GAS"],
    "炼化及贸易": ["SUB_OIL_GAS"],
    "燃气Ⅱ": ["SUB_OIL_GAS"],
    "煤炭开采": ["SUB_COAL_THERMAL"],
    "焦炭Ⅱ": ["SUB_COAL_THERMAL"],
    "电力": ["SUB_COAL_THERMAL", "SUB_NUCLEAR_FUSION"],
    "工业金属": ["SUB_COPPER_ALUMINUM"],
    "贵金属": ["SUB_GOLD_PRECIOUS"],
    "小金属": ["SUB_RAREEARTH_MINOR_METAL"],
    "金属新材料": ["SUB_RAREEARTH_MINOR_METAL", "SUB_SPECIALTY_MATERIALS"],
    "化学制品": ["SUB_CHEMICAL_CYCLICAL"],
    "化学原料": ["SUB_CHEMICAL_CYCLICAL"],
    "农化制品": ["SUB_CHEMICAL_CYCLICAL"],
    "化学纤维": ["SUB_CHEMICAL_CYCLICAL"],
    "塑料": ["SUB_SPECIALTY_MATERIALS"],
    "非金属材料Ⅱ": ["SUB_SPECIALTY_MATERIALS"],
    "游戏Ⅱ": ["SUB_GAMING_MEDIA"],
    "影视院线": ["SUB_GAMING_MEDIA"],
    "广告营销": ["SUB_GAMING_MEDIA", "SUB_AI_AGENT_SAAS"],
    "出版": ["SUB_GAMING_MEDIA", "SUB_EDUCATION"],
    "数字媒体": ["SUB_GAMING_MEDIA"],
    "教育": ["SUB_EDUCATION"],
    "旅游及景区": ["SUB_TRAVEL_AVIATION"],
    "旅游零售Ⅱ": ["SUB_TRAVEL_AVIATION"],
    "航空机场": ["SUB_TRAVEL_AVIATION"],
    "酒店餐饮": ["SUB_TRAVEL_AVIATION"],
    "航运港口": ["SUB_SHIPPING_EXPORT"],
    "物流": ["SUB_EXPRESS_LOGISTICS"],
    "互联网电商": ["SUB_SHIPPING_EXPORT"],
    "白色家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "黑色家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "小家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "厨卫电器": ["SUB_APPAREL_HOME_APPLIANCE"],
    "家电零部件Ⅱ": ["SUB_APPAREL_HOME_APPLIANCE"],
    "家居用品": ["SUB_APPAREL_HOME_APPLIANCE"],
    "服装家纺": ["SUB_APPAREL_HOME_APPLIANCE"],
    "纺织制造": ["SUB_APPAREL_HOME_APPLIANCE"],
    "环境治理": ["SUB_ENV_CARBON"],
    "环保设备Ⅱ": ["SUB_ENV_CARBON"],
    "综合Ⅱ": ["SUB_SOE_MA"],
}

# Explicit static product/concept keywords per SUB_THEME for strict PIT IR/Notice matching
SUBTHEME_KW_PATTERNS: list[tuple[str, str]] = [
    ("SUB_OPTICAL_CPO", r"光模块|CPO|硅光|800G|1\.6T|光芯片|OCS|光引擎"),
    ("SUB_PCB_CCL", r"PCB|印制电路板|覆铜板|HDI|IC载板|M8|电子布"),
    ("SUB_MLCC_PASSIVE", r"MLCC|被动元件|钽电容|薄膜电容|电感"),
    ("SUB_LIQUID_COOLING_DC_POWER", r"液冷|CDU|HVDC|数据中心电源|服务器电源|BBU|柴发"),
    ("SUB_AI_CHIP_COMPUTE", r"AI芯片|算力芯片|GPU|NPU|昇腾|智算|AI服务器|算力租赁"),
    ("SUB_SEMI_EQUIP_MAT", r"光刻机|光刻胶|刻蚀|薄膜沉积|抛光液|电子特气|先进封装|CoWoS|靶材"),
    ("SUB_MEMORY_CHIP", r"存储芯片|HBM|DRAM|NAND|DDR5|闪存|SSD|NOR Flash"),
    ("SUB_IC_DESIGN_SIC", r"模拟芯片|IGBT|碳化硅|SiC|氮化镓|GaN|晶圆代工|MCU"),
    ("SUB_CONSUMER_ELEC_APPLE", r"果链|AI手机|AIPC|折叠屏|AI眼镜|MR|消费电子"),
    ("SUB_HUMANOID_ROBOT", r"人形机器人|具身智能|灵巧手|行星滚柱丝杠|谐波减速器|空心杯电机"),
    ("SUB_AI_AGENT_SAAS", r"大模型|AI应用|AIGC|智能体|AI Agent|DeepSeek|多模态|ERP|工业软件"),
    ("SUB_HIGHSPEED_CONNECT_COPPER", r"高速铜缆|铜连接|AEC|高速连接器|交换机|SerDes"),
    ("SUB_COMMERCIAL_SPACE", r"商业航天|卫星互联网|低轨卫星|火箭|星链|卫星制造|卫星载荷"),
    ("SUB_LOW_ALTITUDE_EVTOL", r"低空经济|eVTOL|飞行汽车|无人机|通用航空"),
    ("SUB_DEFENSE_AERO", r"航空发动机|航发|军工|导弹|雷达|北斗|舰船"),
    ("SUB_EV_OEM", r"新能源汽车|整车|乘用车|电动车|造车新势力|插混"),
    ("SUB_AUTO_DRIVING", r"智能驾驶|自动驾驶|NOA|激光雷达|毫米波雷达|域控制器|线控底盘|智能座舱"),
    ("SUB_LITHIUM_BATTERY", r"动力电池|锂电池|碳酸锂|磷酸铁锂|三元正极|隔膜|电解液|负极材料"),
    ("SUB_SOLID_STATE_BATTERY", r"固态电池|半固态|硫化物电解质|钠离子电池|钠电池"),
    ("SUB_ENERGY_STORAGE_GRID", r"储能|逆变器|PCS|特高压|智能电网|变压器|虚拟电厂"),
    ("SUB_SOLAR_PV", r"光伏|多晶硅|硅片|TOPCon|HJT|BC电池|钙钛矿|光伏胶膜"),
    ("SUB_WIND_POWER", r"风电|海上风电|海缆|塔筒|风电整机|风电叶片"),
    ("SUB_NUCLEAR_FUSION", r"核电|核电机组|SMR|核聚变|托卡马克|超导磁体"),
    ("SUB_HYDROGEN_GREEN_FUEL", r"氢能|绿氢|电解槽|燃料电池|绿氨|绿色甲醇|SAF"),
    ("SUB_OIL_GAS", r"原油|天然气|LNG|页岩油|油服|炼化"),
    ("SUB_COAL_THERMAL", r"动力煤|焦煤|煤电|火电|水电|绿电|容量电价"),
    ("SUB_COPPER_ALUMINUM", r"铜矿|电解铜|电解铝|氧化铝|工业金属"),
    ("SUB_GOLD_PRECIOUS", r"黄金矿|矿产金|金矿|白银|贵金属"),
    ("SUB_RAREEARTH_MINOR_METAL", r"稀土|钕铁硼|永磁|钨|钼|锑|锗|镓|钛"),
    ("SUB_CHEMICAL_CYCLICAL", r"MDI|TDI|纯碱|烧碱|钛白粉|制冷剂|磷化工|钾肥|涤纶|氨纶"),
    ("SUB_SPECIALTY_MATERIALS", r"PEEK|碳纤维|芳纶|聚酰亚胺|石英砂|气凝胶|OLED材料"),
    ("SUB_INNOVATIVE_PHARMA", r"创新药|ADC|双抗|PD-1|GLP-1|减肥药|CAR-T|License-out"),
    ("SUB_CXO_LIFE_SCI", r"CXO|CRO|CDMO|基因测序|合成生物学|培养基"),
    ("SUB_TCM_PHARMA_RETAIL", r"中药|中成药|配方颗粒|连锁药店|医药流通"),
    ("SUB_MEDTECH_SERVICE", r"医疗器械|医学影像|内窥镜|IVD|体外诊断|手术机器人|高值耗材"),
    ("SUB_BAIJIU", r"白酒|酱香|浓香|原浆|茅台"),
    ("SUB_FOOD_BEV_NEWCONSUME", r"乳制品|啤酒|调味品|量贩零食|宠物食品|潮玩|盲盒"),
    ("SUB_AGRI_HOG_SEED", r"生猪养殖|能繁母猪|白羽肉鸡|动物疫苗|转基因|生物育种"),
    ("SUB_BANK_HIGH_DIVIDEND", r"净息差|核心一级资本|高股息|红利|分红率|破净"),
    ("SUB_BROKER_FINTECH", r"证券经纪|两融|投行|互换便利|SFISF|金融科技|跨境支付|数字货币"),
    ("SUB_INSURANCE", r"寿险|财险|NBV|新业务价值|内含价值|险资"),
    ("SUB_REAL_ESTATE", r"房地产|保交楼|城中村|拿地|土拍|物业管理"),
    ("SUB_INFRA_CEMENT", r"基建|水利工程|水泥|玻璃纤维|玻纤|防水材料|管网"),
    ("SUB_SHIPPING_EXPORT", r"航运|集运|油运|散货|港口|跨境电商|海外仓"),
    ("SUB_TRAVEL_AVIATION", r"免税|景区|酒店|民航|航线|机场吞吐"),
    ("SUB_APPAREL_HOME_APPLIANCE", r"空调|冰箱|洗衣机|以旧换新|扫地机器人|定制家居|纺织服装"),
    ("SUB_GAMING_MEDIA", r"游戏版号|手游|短剧|微短剧|电影|院线|AI营销"),
    ("SUB_AUTO_PARTS", r"一体化压铸|热管理|汽车座椅|空气悬架|轮胎|汽配"),
    ("SUB_QUANTUM_BCI", r"量子计算|量子通信|脑机接口|BCI|超导量子"),
    ("SUB_SILVER_ECONOMY", r"银发经济|养老|适老化|辅助生殖|母婴"),
    ("SUB_DATA_ELEMENT_DIGITAL", r"数据要素|数据资产|公共数据|政务IT|数字经济|东数西算"),
    ("SUB_CYBERSEC_XINCHUANG", r"网络安全|商用密码|信创|国产操作系统|国产数据库|鸿蒙PC|自主可控"),
    ("SUB_CNC_AUTOMATION", r"工业母机|数控机床|PLC|伺服|变频器|工控|科学仪器"),
    ("SUB_RAIL_MACHINERY", r"挖掘机|起重机|叉车|盾构机|高铁|轨道交通"),
    ("SUB_ENV_CARBON", r"污水处理|固废|垃圾焚烧|CCER|碳中和|再生资源"),
    ("SUB_HUAWEI_ECO", r"鸿蒙|HarmonyOS|华为海思|昇腾|乾崑|盘古大模型"),
    ("SUB_SOE_MA", r"并购重组|市值管理|一利五率|资产注入|央企改革"),
    ("SUB_EXPRESS_LOGISTICS", r"快递|物流|冷链|即时配送|供应链"),
    ("SUB_EDUCATION", r"职业教育|AI教育|教育信息化|教培"),
    ("SUB_FIBER_LASER_COMM", r"光纤光缆|空芯光纤|激光通信|海底光缆|相干光"),
]


def _load_stock_fundamentals_light(ctx: dict, trad_e: np.ndarray, store: DiskArrayStore) -> None:
    """Load strictly PIT stock fundamentals, 3-stmt, holdings, and margin one-by-one into DiskArrayStore."""
    fn_d = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["WEIGHTAVG_ROE"], max_stale=240)
    store.put("rk_roe", cs_rank_pct(fn_d.pop("WEIGHTAVG_ROE"), trad_e))
    del fn_d; gc.collect()

    tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True)
    tmv_yuan = np.maximum(tmv_e * 1e8, 1e6)
    del tmv_e

    st_d = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", ["MONETARYFUNDS", "TOTAL_LIABILITIES"], max_stale=240)
    cash_mv = np.clip((st_d.pop("MONETARYFUNDS") - 0.3 * np.nan_to_num(st_d.pop("TOTAL_LIABILITIES"), nan=0.0)) / tmv_yuan, -2.0, 2.0).astype(np.float32)
    store.put("rk_cash", cs_rank_pct(cash_mv, trad_e))
    del cash_mv, st_d; gc.collect()

    st_d2 = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", ["rd_to_rev", "contract_liab_yoy"], max_stale=240)
    store.put("rk_rd", cs_rank_pct(st_d2.pop("rd_to_rev"), trad_e))
    store.put("rk_cl", cs_rank_pct(st_d2.pop("contract_liab_yoy"), trad_e))
    del st_d2; gc.collect()

    fh_d = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["fund_cnt"], max_stale=220)
    store.put("rk_fund", cs_rank_pct(np.log1p(np.nan_to_num(fh_d.pop("fund_cnt"), nan=0.0)), trad_e))
    del fh_d; gc.collect()

    mg_d = stream_pit_parquet(ctx, DATA_DIR / "a_margin_pit_2015_2026.parquet", "code", "pit_avail_date", ["rqye"], max_stale=20)
    rq_mv = np.where(np.isfinite(mg_d["rqye"]), np.clip(mg_d["rqye"] / tmv_yuan, 0.0, 0.2), 0.0).astype(np.float32)
    del mg_d, tmv_yuan
    store.put("rk_rq", cs_rank_pct(rq_mv, trad_e))
    del rq_mv

    pb_e = load_raw_slice(ctx, "pbMRQ", eval_only=True)
    pb_inv = np.where(np.isfinite(pb_e) & (pb_e > 0.1), np.clip(1.0 / pb_e, 0.0, 3.0), np.nan).astype(np.float32)
    del pb_e
    store.put("rk_pbinv", cs_rank_pct(pb_inv, trad_e))
    del pb_inv; gc.collect()


def _build_base_stock_panel(ctx: dict, store: DiskArrayStore) -> DiskArrayStore:
    """Compute stock-level PIT anchors and store rank matrices in DiskArrayStore (<1.4 GB peak RSS)."""
    i16 = ctx["i16"]
    fl = compute_trad_and_flags(ctx, need_zt=False)
    ac_ff = fl["ac_ff"]
    ht = fl["ht_all"]
    trad_e = fl["trad_e"]
    store.put_meta("trad_e", trad_e)
    store.put_meta("is_20_e", fl["is_20_e"].astype(np.float32))
    del fl
    gc.collect()

    hi60 = rolling_max(ac_ff, 60, min_p=15)[i16:]
    ac_e = ac_ff[i16:]
    dd60_e = (ac_e / np.maximum(hi60, 1e-6) - 1.0).astype(np.float32)
    store.put("rk_dd60", cs_rank_pct(-dd60_e, trad_e))
    del hi60, dd60_e

    hi120 = rolling_max(ac_ff, 120, min_p=30)[i16:]
    dd120_e = (ac_e / np.maximum(hi120, 1e-6) - 1.0).astype(np.float32)
    store.put("rk_dd120", cs_rank_pct(-dd120_e, trad_e))
    del hi120, ac_e, dd120_e

    lag40 = lag_mat(ac_ff, 40)
    r40_all = np.where(lag40 > 0, ac_ff / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
    del lag40, ac_ff
    mr40_e = rolling_max(lag_mat(r40_all, 15), 235, min_p=30)[i16:]
    store.put("rk_mr40", cs_rank_pct(mr40_e, trad_e))
    del r40_all, mr40_e
    gc.collect()

    amt = load_raw_slice(ctx, "amount")
    amt_tr = np.where(ht & (amt > 0), amt, np.nan).astype(np.float32)
    del ht
    amt20_pre = lag_mat(rolling_mean(amt_tr, 20, min_p=10), 1)[i16:]
    del amt_tr
    amt_spk_e = (amt[i16:] / np.maximum(amt20_pre, 1e5)).astype(np.float32)
    store.put("rk_spk", cs_rank_pct(amt_spk_e, trad_e))
    del amt, amt20_pre, amt_spk_e
    gc.collect()

    _load_stock_fundamentals_light(ctx, trad_e, store)

    pb_c = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=["date", "csi300_cc_ret"])
    pb_c = pb_c[pb_c["date"] <= ctx["cutoff"]].copy()
    r_c3_vec = pd.DataFrame({"date": ctx["dates_all"]}).merge(pb_c, on="date", how="left")["csi300_cc_ret"].fillna(0.0).to_numpy(np.float32)
    del pb_c
    beta120_e = compute_beta120_eval(ctx, r_c3_vec)
    del r_c3_vec
    store.put("rk_beta", cs_rank_pct(beta120_e, trad_e))
    del beta120_e
    gc.collect()

    sw1_e, sw2_e, sw3_e, vocab = build_sw123_pit(ctx)
    store.put_meta("sw1_e", sw1_e)
    store.put_meta("sw2_e", sw2_e)
    store.put_meta("sw3_e", sw3_e)
    store.put_meta("vocab", vocab)

    r1_e = load_raw_slice(ctx, "ret_1d", eval_only=True)
    store.put("rk_r1", cs_rank_pct(r1_e, trad_e))
    store.put("rk_in_sw2", within_sw_rank_pct(r1_e, sw2_e, trad_e, vocab["unk2"], min_peers=3))
    del r1_e

    prev_ldr_score = (
        0.35 * store["rk_mr40"]
        + 0.30 * store["rk_dd120"]
        + 0.20 * store["rk_fund"]
        + 0.15 * np.nan_to_num(store["rk_roe"], nan=0.5)
    ).astype(np.float32)
    store.put("prev_ldr_score", prev_ldr_score)
    del prev_ldr_score
    gc.collect()
    return store


def _sw_mask(names_list: list[str], sw_mat: np.ndarray, targets: set[str]) -> np.ndarray:
    lut = np.array([nm in targets for nm in names_list], dtype=bool)
    return lut[np.clip(sw_mat, 0, len(names_list) - 1)]


def generate_domain1(ctx: dict, st: dict, collector: FactorCollector) -> None:
    """Domain 1: Policy LLM 820+1178 cols x Three-Way Routing x Hard Levers x Pillar2/3 (115 factors)."""
    t0 = time.time()
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    trad_e = st["trad_e"]

    def _m(arr: np.ndarray) -> np.ndarray:
        return np.where(trad_e, arr, np.nan).astype(np.float32)

    import pyarrow.parquet as pq
    need_pb_w1b = {
        "date", "v3_score_eod", "v3_score_live", "v3_eod_max_5d", "v3_live_max_5d", "mkt_amt_ratio20",
        "pos_cluster_causal_10d", "me_t_rescue_weight_5d", "llm_rescue_wt_10d", "days_since_hard_rescue",
        "llm_hl_PBOC_SFISF_10d", "me_t_hl_pboc_sfisf_20d", "llm_hl_HUIJIN_BUY_10d",
        "llm_hl_FISCAL_CAPITAL_INJECT_10d", "me_t_hl_fiscal_inject_20d",
        "llm_hl_MARGIN_BROKERAGE_10d", "llm_hl_STAMP_DUTY_10d", "me_t_hl_margin_brokerage_20d",
        "llm_hl_TECH_BOARD_REFORM_10d", "llm_sc_tech_innovation_support_10d",
        "llm_hl_MA_REFORM_20d", "me_t_hl_ma_reform_20d",
        "llm_hl_DIVIDEND_BUYBACK_10d", "me_t_hl_dividend_buyback_20d",
        "llm_hl_IPO_PAUSE_20d", "me_t_hl_ipo_pause_20d",
        "llm_hl_QUANT_SHORT_RULE_20d", "me_t_hl_quant_short_10d", "me_t_hl_quant_short_20d",
        "llm_hl_REDUCTION_RULE_10d", "llm_hl_DELISTING_CRACKDOWN_10d",
        "me_t_nsec_brokerage_10d", "me_t_nsec_brokerage_20d", "llm_ns_semi_ai_tech_10d",
        "llm_ns_broker_fintech_10d", "me_t_nsec_hardtech_semi_ai_20d", "llm_ns_new_energy_bio_10d",
        "llm_ns_soe_div_bank_10d", "me_t_nsec_broad_div_soe_20d", "llm_ns_ma_restruct_20d",
        "me_t_nsec_ma_restruct_20d", "llm_ns_cons_re_10d", "me_t_nsec_real_estate_20d",
        "llm_ns_micro_neg_10d", "me_t_nsec_micro_neg_20d", "me_t_nsec_chinext_growth_20d",
        "me_t_nsec_bank_ins_20d", "llm_era_wuqing_1d", "llm_distinct_levers_10d",
        "llm_distinct_rescue_auth_10d", "llm_is_hard_action_rescue_10d", "llm_is_verbal_only_10d",
        "pos_cluster_causal_5d", "pos_cluster_causal_20d", "me_t_is_hard_rescue_5d",
        "llm_is_top_auth_rescue_10d", "llm_is_joint_rescue_10d", "me_open_rescue_weight_1d",
        "me_t_rescue_weight_1d", "llm_sc_liquidity_long_term_capital_10d",
        "llm_sc_ipo_supply_tightening_10d", "llm_sc_dividend_buyback_push_10d",
        "llm_sc_brokerage_investment_bank_10d", "p2_equity_upgrade_20d", "p2_surprise_pos_20d",
        "p3_green_active_60d", "p3_red_active_60d", "etf_300_minus_1000_flow_yi", "t1_flow_yi",
        "t2_flow_yi", "if0_basis_pct", "nt_tapering_stop", "ew_dd60", "csi300_dd60",
        "br_margin_chg20d_pct", "dt_cnt_5d_max", "mp_macro_pain_score", "us_vix",
        "mp_usdcny_chg20d", "br_erp_csi300_pct_pct5y", "v3_live_jump_1d", "dmp_big4_vs_1000_ret",
        "wp_ipo_raised_yi", "four_gate_cnt", "fn_data_avail", "fn_ov_policy_pulse_z20",
        "fn_ov_nt_entity_z20", "fn_t_tech_pol_z20", "fn_t_crackdown_z20", "fn_ov_rescue_pz_z20",
    }
    pb_cols = [c for c in pq.ParquetFile(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet").schema_arrow.names if c in need_pb_w1b]
    pb = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=pb_cols)
    w1b_all = pq.ParquetFile(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet").schema_arrow.names
    extra_cols = [c for c in w1b_all if c in need_pb_w1b and c not in pb.columns]
    pan = pd.DataFrame({"date": dates_ev}).merge(pb[pb["date"] <= cutoff], on="date", how="left")
    if extra_cols:
        w1b = pd.read_parquet(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet", columns=["date"] + extra_cols)
        pan = pan.merge(w1b[w1b["date"] <= cutoff], on="date", how="left")
        del w1b
    del pb
    import pyarrow as pa
    pa.default_memory_pool().release_unused()
    gc.collect()

    def col1d(name: str, default: float = 0.0) -> np.ndarray:
        if name not in pan.columns:
            return np.full((T_ev, 1), default, dtype=np.float32)
        return pan[name].fillna(default).to_numpy(np.float32)[:, None]

    # Stock cohort masks (strictly PIT, computed lazily in <=2-slot LRU to save ~380 MB RAM)
    from functools import lru_cache
    vocab = st["vocab"]
    sw1_e, sw2_e, sw3_e = st["sw1_e"], st["sw2_e"], st["sw3_e"]
    sw1_n, sw2_n, sw3_n = vocab["sw1"], vocab["sw2"], vocab["sw3"]

    @lru_cache(maxsize=2)
    def _coh(name: str) -> np.ndarray:
        if name == "brk_fin":
            return _sw_mask(sw2_n, sw2_e, {"证券Ⅱ", "多元金融"}) | _sw_mask(sw3_n, sw3_e, {"金融信息服务", "证券Ⅲ", "其他多元金融"})
        if name == "hardtech":
            return _sw_mask(sw2_n, sw2_e, {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备"})
        if name == "semi_ai":
            return _sw_mask(sw2_n, sw2_e, {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "电子化学品Ⅱ"})
        if name == "ne_bio":
            return _sw_mask(sw2_n, sw2_e, {"电池", "光伏设备", "风电设备", "电网设备", "化学制药", "生物制品", "医疗器械", "医疗服务", "乘用车", "汽车零部件"})
        if name == "bank_ins":
            return _sw_mask(sw2_n, sw2_e, {"国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ", "保险Ⅱ"})
        if name == "soe_div":
            return _coh("bank_ins") | _sw_mask(sw1_n, sw1_e, {"公用事业", "煤炭", "石油石化", "交通运输", "建筑装饰"})
        if name == "re":
            return _sw_mask(sw1_n, sw1_e, {"房地产", "建筑材料", "建筑装饰"})
        if name == "pharma":
            return _sw_mask(sw1_n, sw1_e, {"医药生物"})
        if name == "cons":
            return _sw_mask(sw1_n, sw1_e, {"食品饮料", "家用电器", "美容护理", "社会服务"})
        if name == "defense":
            return _sw_mask(sw1_n, sw1_e, {"国防军工"})
        if name == "cyc":
            return _sw_mask(sw1_n, sw1_e, {"有色金属", "基础化工", "石油石化", "煤炭", "钢铁"})
        if name == "tech_mfg":
            return _coh("hardtech") | _coh("ne_bio")
        raise KeyError(name)

    fmv_e = load_raw_slice(ctx, "float_mv_yi", eval_only=True)
    st.put("rk_fmv", cs_rank_pct(fmv_e, trad_e))
    st.put("is_large", fmv_e >= 100.0)
    del fmv_e; gc.collect()

    tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True)
    st.put("is_midcap", (tmv_e >= 30.0) & (tmv_e <= 200.0))
    st.put("is_micro", tmv_e <= 30.0)
    del tmv_e; gc.collect()

    dl_e = load_raw_slice(ctx, "days_listed", eval_only=True)
    st.put("is_subnew", dl_e <= 365.0)
    del dl_e; gc.collect()

    # 1A. Three-Way Capital Routing Law (24 factors)
    v3_e = col1d("v3_score_eod")
    v3_l = col1d("v3_score_live")
    v3_m5 = np.maximum(col1d("v3_eod_max_5d"), col1d("v3_live_max_5d"))
    amtr20 = col1d("mkt_amt_ratio20", 1.0)
    cl10 = col1d("pos_cluster_causal_10d")
    rwt5 = col1d("me_t_rescue_weight_5d")
    rwt10 = col1d("llm_rescue_wt_10d")
    days_hr = col1d("days_since_hard_rescue", 99.0)

    pboc_10 = col1d("llm_hl_PBOC_SFISF_10d") + col1d("me_t_hl_pboc_sfisf_20d") * np.float32(0.5)
    huijin_10 = col1d("llm_hl_HUIJIN_BUY_10d") + (v3_m5 >= 60.0).astype(np.float32)
    fiscal_10 = col1d("llm_hl_FISCAL_CAPITAL_INJECT_10d") + col1d("me_t_hl_fiscal_inject_20d") * np.float32(0.5)
    margin_10 = col1d("llm_hl_MARGIN_BROKERAGE_10d") + col1d("llm_hl_STAMP_DUTY_10d") + col1d("me_t_hl_margin_brokerage_20d") * np.float32(0.5)
    tech_10 = col1d("llm_hl_TECH_BOARD_REFORM_10d") + col1d("llm_sc_tech_innovation_support_10d") * np.float32(0.25)
    ma_20 = col1d("llm_hl_MA_REFORM_20d") + col1d("me_t_hl_ma_reform_20d") * np.float32(0.5)
    div_10 = col1d("llm_hl_DIVIDEND_BUYBACK_10d") + col1d("me_t_hl_dividend_buyback_20d") * np.float32(0.5)
    ipo_20 = col1d("llm_hl_IPO_PAUSE_20d") + col1d("me_t_hl_ipo_pause_20d") * np.float32(0.5)
    qshort_20 = col1d("llm_hl_QUANT_SHORT_RULE_20d") + col1d("me_t_hl_quant_short_10d" if "me_t_hl_quant_short_10d" in pan.columns else "me_t_hl_quant_short_20d")
    red_10 = col1d("llm_hl_REDUCTION_RULE_10d")
    delist_10 = col1d("llm_hl_DELISTING_CRACKDOWN_10d")

    w_r1 = np.clip((huijin_10 + pboc_10 + fiscal_10 + 0.02 * np.maximum(v3_e - 45.0, 0.0)) / 3.0, 0.05, 2.0).astype(np.float32)
    w_r2 = np.clip((margin_10 * (amtr20 >= 1.15).astype(np.float32) + 0.5 * col1d("me_t_nsec_brokerage_10d" if "me_t_nsec_brokerage_10d" in pan.columns else "me_t_nsec_brokerage_20d")), 0.05, 2.0).astype(np.float32)
    w_r3 = np.clip((tech_10 + 0.5 * ma_20 + 0.5 * col1d("llm_ns_semi_ai_tech_10d")) * np.where((days_hr >= 3.0) & (days_hr <= 20.0), 1.4, 0.7), 0.05, 2.0).astype(np.float32)
    w_sum = w_r1 + w_r2 + w_r3
    rw1, rw2, rw3 = (w_r1 / w_sum).astype(np.float32), (w_r2 / w_sum).astype(np.float32), (w_r3 / w_sum).astype(np.float32)

    s_r1 = (st["prev_ldr_score"] * np.where(st["is_large"], np.float32(1.0), np.float32(0.6))).astype(np.float32)
    s_r2 = (_coh("brk_fin") * (np.float32(0.45) * st["rk_beta"] + np.float32(0.35) * st["rk_r1"] + np.float32(0.20) * st["rk_spk"]) + np.float32(0.15) * st["rk_beta"]).astype(np.float32)
    s_r3 = (_coh("hardtech") * (np.float32(0.35) * st["rk_dd120"] + np.float32(0.30) * st["rk_mr40"] + np.float32(0.20) * st["is_20_e"] + np.float32(0.15) * st["rk_in_sw2"]) + np.float32(0.15) * st["prev_ldr_score"]).astype(np.float32)

    add = lambda nm, mat, desc, gr="continuous", es="10y_full": collector.add(nm, "D1_PolicyLLM_820_Routing", _m(mat), desc, gr, es)

    add("d1_route1_nt_pboc_prevldr", rw1 * s_r1 + np.float32(0.15) * st["prev_ldr_score"], "Route 1 weight x prev_leader score")
    add("d1_route2_margin_brkfin", rw2 * s_r2 + np.float32(0.15) * st["rk_beta"], "Route 2 weight x broker_fintech elastic score")
    add("d1_route3_tech_policy_named", rw3 * s_r3 + np.float32(0.15) * st["rk_dd120"], "Route 3 weight x policy_named hardtech score")
    add("d1_route_3way_composite", rw1 * s_r1 + rw2 * s_r2 + rw3 * s_r3, "Dynamic 3-Way Capital Routing Law composite")
    add("d1_route_3way_x_mr40", (rw1 * s_r1 + rw2 * s_r2 + rw3 * s_r3) * (np.float32(0.5) + st["rk_mr40"]), "3-Way Routing x prev-wave mr40")
    add("d1_route_3way_x_dd120", (rw1 * s_r1 + rw2 * s_r2 + rw3 * s_r3) * (np.float32(0.5) + st["rk_dd120"]), "3-Way Routing x dd120 depth")
    add("d1_route_phase1_day0_3_brk", np.where(days_hr <= 3.0, np.float32(1.0), np.float32(0.3)) * s_r2 + np.float32(0.1) * st["rk_r1"], "Day 0-3 Phase1 broker/fintech router")
    add("d1_route_phase2_day4_15_tech", np.where((days_hr >= 4.0) & (days_hr <= 18.0), np.float32(1.0), np.float32(0.3)) * s_r3 + np.float32(0.1) * st["rk_mr40"], "Day 4-18 Phase2 hardtech handoff router")
    add("d1_route_phase_shift_alpha", np.where(days_hr <= 3.0, s_r2, s_r3) + np.float32(0.1) * st["prev_ldr_score"], "Phase-switching Day0-3 Brk -> Day4+ Tech")
    del s_r1, s_r2, s_r3
    st._lru.clear(); gc.collect()

    # Named sector direct matching from Master Events (15 factors)
    ns_brk = col1d("llm_ns_broker_fintech_10d") + col1d("me_t_nsec_brokerage_20d") * np.float32(0.5)
    ns_semi = col1d("llm_ns_semi_ai_tech_10d") + col1d("me_t_nsec_hardtech_semi_ai_20d") * np.float32(0.5)
    ns_neb = col1d("llm_ns_new_energy_bio_10d")
    ns_soe = col1d("llm_ns_soe_div_bank_10d") + col1d("me_t_nsec_broad_div_soe_20d") * np.float32(0.5)
    ns_ma = col1d("llm_ns_ma_restruct_20d") + col1d("me_t_nsec_ma_restruct_20d") * np.float32(0.5)
    ns_re = col1d("llm_ns_cons_re_10d") + col1d("me_t_nsec_real_estate_20d") * np.float32(0.5)
    ns_mneg = col1d("llm_ns_micro_neg_10d") + col1d("me_t_nsec_micro_neg_20d") * np.float32(0.5)

    ns_match_raw = (
        ns_brk * _coh("brk_fin")
        + ns_semi * _coh("semi_ai")
        + ns_neb * _coh("ne_bio")
        + ns_soe * _coh("soe_div")
        + ns_ma * (st["is_midcap"] & _coh("tech_mfg"))
        + ns_re * _coh("re")
        - np.float32(1.5) * ns_mneg * st["is_micro"]
    ).astype(np.float32)
    add("d1_ns_direct_match_raw", ns_match_raw + np.float32(0.05) * st["rk_in_sw2"], "Policy named-sector direct SW match score")
    add("d1_ns_match_x_mr40", (np.float32(1.0) + np.clip(ns_match_raw, -1.0, 4.0)) * st["rk_mr40"], "Policy named-sector match x prev-wave mr40")
    add("d1_ns_match_x_dd120", (np.float32(1.0) + np.clip(ns_match_raw, -1.0, 4.0)) * st["rk_dd120"], "Policy named-sector match x dd120")
    add("d1_ns_match_x_spk", (np.float32(1.0) + np.clip(ns_match_raw, -1.0, 4.0)) * st["rk_spk"], "Policy named-sector match x T0 vol spike")
    add("d1_ns_match_x_20cm", (np.float32(1.0) + np.clip(ns_match_raw, -1.0, 4.0)) * (np.float32(0.4) + np.float32(0.6) * st["is_20_e"]) * st["rk_r1"], "Policy named-sector match x 20cm T0 return")
    del ns_match_raw
    gc.collect()
    add("d1_ns_semi_x_hardtech_dd", (np.float32(0.2) + np.clip(ns_semi, 0.0, 3.0)) * _coh("semi_ai") * st["rk_dd120"] + np.float32(0.1) * st["rk_dd120"], "Policy Semi/AI named x Semi/AI dd120")
    add("d1_ns_semi_x_20cm_rd", (np.float32(0.2) + np.clip(ns_semi, 0.0, 3.0)) * _coh("semi_ai") * st["is_20_e"] * (np.float32(0.5) + st["rk_rd"]) + np.float32(0.1) * st["rk_rd"], "Policy Semi/AI named x 20cm RD")
    add("d1_ns_brk_x_beta", (np.float32(0.2) + np.clip(ns_brk, 0.0, 3.0)) * _coh("brk_fin") * st["rk_beta"] + np.float32(0.1) * st["rk_beta"], "Policy Brk named x Brk/Fin beta")
    add("d1_ns_neb_x_oversold", (np.float32(0.2) + np.clip(ns_neb, 0.0, 3.0)) * _coh("ne_bio") * st["rk_dd120"] + np.float32(0.1) * st["rk_dd120"], "Policy NE/Bio named x NE/Bio dd120")
    add("d1_ns_soe_x_pbinv", (np.float32(0.2) + np.clip(ns_soe, 0.0, 3.0)) * _coh("soe_div") * st["rk_pbinv"] + np.float32(0.1) * st["rk_pbinv"], "Policy SOE/Div named x 1/PB")
    add("d1_ns_ma_x_midcap", (np.float32(0.2) + np.clip(ns_ma, 0.0, 3.0)) * st["is_midcap"] * st["rk_dd120"] + np.float32(0.1) * st["rk_dd120"], "Policy M&A named x 30-200yi dd120")
    add("d1_ns_re_x_dd60", (np.float32(0.2) + np.clip(ns_re, 0.0, 3.0)) * _coh("re") * st["rk_dd60"] + np.float32(0.05) * st["rk_dd60"], "Policy RealEstate named x RE dd60")
    add("d1_ns_micro_crackdown_pen", -(np.float32(0.2) + np.clip(ns_mneg, 0.0, 3.0)) * st["is_micro"] + np.float32(0.1) * st["rk_fmv"], "Negative micro-speculation crackdown penalty")
    add("d1_ns_chinext_growth_x_20cm", (np.float32(0.2) + col1d("me_t_nsec_chinext_growth_20d")) * st["is_20_e"] * st["rk_mr40"] + np.float32(0.1) * st["rk_mr40"], "ChiNext/Growth named x 20cm mr40")
    add("d1_ns_bank_ins_x_div", (np.float32(0.2) + col1d("me_t_nsec_bank_ins_20d")) * _coh("bank_ins") * st["rk_pbinv"] + np.float32(0.05) * st["rk_pbinv"], "Bank/Ins named x low PB")

    # 1B. 10 Hard Levers x Stock/Sector Interactions (26 factors)
    add("d1_hl_pboc_x_cash_mv", (np.float32(0.2) + pboc_10) * st["rk_cash"] * np.where(st["is_large"], np.float32(1.0), np.float32(0.5)), "PBOC SFISF/Relending x net cash/MV")
    add("d1_hl_pboc_x_prevldr", (np.float32(0.2) + pboc_10) * st["prev_ldr_score"], "PBOC SFISF x prev_leader score")
    add("d1_hl_pboc_x_roe_pbinv", (np.float32(0.2) + pboc_10) * np.float32(0.5) * (st["rk_roe"] + st["rk_pbinv"]), "PBOC SFISF x ROE & 1/PB")
    add("d1_hl_margin_x_brk_r1", (np.float32(0.2) + margin_10) * _coh("brk_fin") * (np.float32(0.5) + st["rk_r1"]) + np.float32(0.1) * st["rk_r1"], "Margin Brokerage lever x Brk/Fin T0 return")
    add("d1_hl_margin_x_beta_spk", (np.float32(0.2) + margin_10) * _coh("brk_fin") * (np.float32(0.5) * st["rk_beta"] + np.float32(0.5) * st["rk_spk"]) + np.float32(0.1) * st["rk_beta"], "Margin Brokerage lever x Brk/Fin beta*vol")
    add("d1_hl_huijin_x_large_dd", (np.float32(0.2) + huijin_10) * st["is_large"] * st["rk_dd60"] + np.float32(0.1) * st["rk_dd60"], "Huijin Buy lever x large-cap dd60")
    add("d1_hl_huijin_x_fund_prev", (np.float32(0.2) + huijin_10) * (np.float32(0.5) * st["rk_fund"] + np.float32(0.5) * st["prev_ldr_score"]), "Huijin Buy lever x institutional prev_leader")
    add("d1_hl_techref_x_semi_20cm", (np.float32(0.2) + tech_10) * _coh("semi_ai") * (np.float32(0.4) + np.float32(0.6) * st["is_20_e"]) * st["rk_mr40"] + np.float32(0.1) * st["rk_mr40"], "Tech Board Reform x Semi/AI 20cm mr40")
    add("d1_hl_techref_x_rd_cl", (np.float32(0.2) + tech_10) * _coh("hardtech") * np.float32(0.5) * (st["rk_rd"] + np.nan_to_num(st["rk_cl"], nan=0.5)) + np.float32(0.1) * st["rk_rd"], "Tech Board Reform x Hardtech RD+Backlog")
    add("d1_hl_techref_x_sw2_ldr", (np.float32(0.2) + tech_10) * _coh("hardtech") * st["rk_in_sw2"] + np.float32(0.1) * st["rk_in_sw2"], "Tech Board Reform x Hardtech intra-SW2 rank")
    add("d1_hl_mareform_x_mid_tech", (np.float32(0.2) + ma_20) * (st["is_midcap"] & _coh("tech_mfg")) * st["rk_dd120"] + np.float32(0.1) * st["rk_dd120"], "M&A Reform x 30-200yi Tech/Mfg dd120")
    add("d1_hl_mareform_x_low_fund", (np.float32(0.2) + ma_20) * st["is_midcap"] * (np.float32(1.0) - st["rk_fund"]) * st["rk_spk"] + np.float32(0.05) * st["rk_spk"], "M&A Reform x midcap low-fund vol spike")
    add("d1_hl_divbuy_x_cash_pbinv", (np.float32(0.2) + div_10) * np.float32(0.5) * (st["rk_cash"] + st["rk_pbinv"]), "Dividend/Buyback lever x net cash + 1/PB")
    add("d1_hl_divbuy_x_roe_large", (np.float32(0.2) + div_10) * st["rk_roe"] * np.where(st["is_large"], np.float32(1.0), np.float32(0.5)), "Dividend/Buyback lever x ROE + large cap")
    add("d1_hl_fiscal_x_soe_bank", (np.float32(0.2) + fiscal_10) * _coh("soe_div") * st["rk_pbinv"] + np.float32(0.1) * st["rk_pbinv"], "Fiscal/SASAC lever x SOE/Bank value")
    add("d1_hl_fiscal_x_ex_micro", (np.float32(0.2) + fiscal_10) * (~st["is_micro"]) * st["prev_ldr_score"], "Fiscal/SASAC lever x ex-micro prev_leader")
    add("d1_hl_ipopause_x_subnew", (np.float32(0.2) + ipo_20) * st["is_subnew"] * st["rk_dd60"] + np.float32(0.1) * st["rk_dd60"], "IPO Tightening x Sub-new oversold")
    add("d1_hl_ipopause_x_growth20", (np.float32(0.2) + ipo_20) * st["is_20_e"] * (~st["is_large"]) * st["rk_spk"] + np.float32(0.1) * st["rk_spk"], "IPO Tightening x small/mid 20cm spike")
    add("d1_hl_qshort_x_rqmv", (np.float32(0.2) + qshort_20) * st["rk_rq"] * st["rk_dd60"] + np.float32(0.05) * st["rk_dd60"], "Quant/Short Rule x short-interest squeeze")
    add("d1_hl_qshort_x_20cm_dd", (np.float32(0.2) + qshort_20) * st["is_20_e"] * st["rk_dd120"] + np.float32(0.1) * st["rk_dd120"], "Quant/Short Rule x 20cm deep drawdown")
    add("d1_hl_stamp_x_brk_amt", (np.float32(0.2) + col1d("llm_hl_STAMP_DUTY_10d")) * (_coh("brk_fin").astype(np.float32) + np.float32(0.3) * st["rk_spk"]), "Stamp Duty lever x Brk/Fin + turnover")
    add("d1_hl_reduction_veto_adj", np.where(red_10 > 0, np.float32(-0.3), np.float32(0.1)) * (np.float32(1.0) - st["rk_roe"]) + st["prev_ldr_score"] * np.float32(0.5), "Reduction Rule standalone caution adj")
    add("d1_hl_delist_wuqing_quality", np.where((delist_10 > 0) | (col1d("llm_era_wuqing_1d") > 0), np.float32(1.0), np.float32(0.3)) * (st["rk_roe"] + st["rk_fmv"]) * np.float32(0.5), "Delisting/Wuqing era quality & cap shield")
    add("d1_hl_hard_cnt_total_x_ldr", (np.float32(1.0) + col1d("llm_distinct_levers_10d")) * st["prev_ldr_score"], "Distinct 10d hard levers x prev_leader")
    add("d1_hl_auth_div_x_ldr", (np.float32(1.0) + col1d("llm_distinct_rescue_auth_10d")) * st["prev_ldr_score"], "Distinct 10d rescue authorities x prev_leader")
    add("d1_hl_hard_minus_verbal_x_dd", (np.float32(1.0) + np.maximum(col1d("llm_is_hard_action_rescue_10d") - np.float32(0.5) * col1d("llm_is_verbal_only_10d"), np.float32(-0.5))) * st["rk_dd120"], "Hard-minus-verbal rescue x dd120")

    # 1C. Policy Cluster x Oversold Depth & Quality (22 factors)
    cl5 = col1d("pos_cluster_causal_5d")
    cl20 = col1d("pos_cluster_causal_20d")
    hr5 = col1d("me_t_is_hard_rescue_5d")
    top10 = col1d("llm_is_top_auth_rescue_10d")
    jnt10 = col1d("llm_is_joint_rescue_10d")
    me_open_rw = col1d("me_open_rescue_weight_1d")
    me_amc_surp = np.maximum(col1d("me_t_rescue_weight_1d") - col1d("me_open_rescue_weight_1d"), 0.0)

    add("d1_cl10_x_dd60", (0.5 + cl10) * st["rk_dd60"], "Causal policy cluster 10d x stock dd60")
    add("d1_cl10_x_dd120", (0.5 + cl10) * st["rk_dd120"], "Causal policy cluster 10d x stock dd120")
    add("d1_cl10_x_mr40", (0.5 + cl10) * st["rk_mr40"], "Causal policy cluster 10d x prev-wave mr40")
    add("d1_cl10_x_prevldr", (0.5 + cl10) * st["prev_ldr_score"], "Causal policy cluster 10d x prev_leader")
    add("d1_cl10_x_20cm_mr40", (0.5 + cl10) * (0.4 + 0.6 * st["is_20_e"]) * st["rk_mr40"], "Causal policy cluster 10d x 20cm mr40")
    add("d1_cl10_x_spk", (0.5 + cl10) * st["rk_spk"], "Causal policy cluster 10d x T0 vol spike")
    add("d1_cl10_x_in_sw2", (0.5 + cl10) * st["rk_in_sw2"], "Causal policy cluster 10d x intra-SW2 leader")
    add("d1_cl5_x_dd120", (0.5 + cl5) * st["rk_dd120"], "Causal policy cluster 5d x stock dd120")
    add("d1_cl20_x_prevldr", (0.5 + 0.2 * cl20) * st["prev_ldr_score"], "Causal policy cluster 20d x prev_leader")
    add("d1_rwt5_x_mr40_dd120", (1.0 + 0.05 * rwt5) * 0.5 * (st["rk_mr40"] + st["rk_dd120"]), "Rescue weight 5d x (mr40+dd120)")
    add("d1_rwt10_x_prevldr", (1.0 + 0.04 * rwt10) * st["prev_ldr_score"], "LLM rescue weight 10d x prev_leader")
    add("d1_hr5_x_20cm_dd", (0.5 + hr5) * st["is_20_e"] * st["rk_dd120"] + 0.1 * st["rk_dd120"], "Hard action rescue 5d x 20cm dd120")
    add("d1_topauth_x_fund", (0.5 + top10) * st["rk_fund"], "Top authority rescue 10d x mutual fund hold")
    add("d1_topauth_x_prevldr", (0.5 + top10) * st["prev_ldr_score"], "Top authority rescue 10d x prev_leader")
    add("d1_joint_x_sw2_ldr", (0.5 + jnt10) * st["rk_in_sw2"], "Joint ministry rescue 10d x intra-SW2 rank")
    add("d1_bmo_open_rw_x_r1", (0.5 + 0.1 * me_open_rw) * st["rk_r1"], "BMO policy rescue weight x T0 return")
    add("d1_intraday_amc_surp_x_spk", (0.5 + 0.1 * me_amc_surp) * st["rk_spk"], "Intraday/AMC policy surprise x T0 spike")
    add("d1_sc_liq_x_large_prev", (np.float32(0.5) + np.float32(0.2) * col1d("llm_sc_liquidity_long_term_capital_10d")) * st["prev_ldr_score"] * np.where(st["is_large"], np.float32(1.0), np.float32(0.5)), "Long-term capital score x large prev_leader")
    add("d1_sc_ipo_x_20cm_mid", (np.float32(0.5) + np.float32(0.2) * col1d("llm_sc_ipo_supply_tightening_10d")) * st["is_20_e"] * st["rk_dd60"], "IPO supply tightening score x 20cm dd60")
    add("d1_sc_div_x_cash", (np.float32(0.5) + np.float32(0.2) * col1d("llm_sc_dividend_buyback_push_10d")) * st["rk_cash"], "Dividend/Buyback score x net cash")
    add("d1_sc_tech_x_rd", (np.float32(0.5) + np.float32(0.2) * col1d("llm_sc_tech_innovation_support_10d")) * st["rk_rd"], "Tech innovation score x R&D intensity")
    add("d1_sc_brk_x_brkfin", (np.float32(0.5) + np.float32(0.2) * col1d("llm_sc_brokerage_investment_bank_10d")) * (_coh("brk_fin").astype(np.float32) + np.float32(0.15) * st["rk_beta"]), "Broker/IB score x Brk/Fin beta")

    # 1D. Pillar2 Top Meetings & Pillar3 Industry Traffic Lights (18 factors)
    p2_raw = pd.read_parquet(PILLAR_DIR / "pillar2_top_meetings_diff.parquet")
    p2_raw = p2_raw[p2_raw["event_date"].astype(str).str.slice(0, 10) <= cutoff].copy()
    p2_raw["ai"] = np.searchsorted(dates_ev, p2_raw["event_date"].astype(str).str.slice(0, 10).to_numpy("<U10"), side="right").astype(np.int32)
    p2_raw = p2_raw[p2_raw["ai"] < T_ev].copy()
    p2_eq_up = np.zeros(T_ev, dtype=np.float32)
    p2_tone_eq = np.zeros(T_ev, dtype=np.float32)
    p2_mf = np.zeros(T_ev, dtype=np.float32)
    p2_off = np.zeros(T_ev, dtype=np.float32)
    p2_new = np.zeros(T_ev, dtype=np.float32)
    for r in p2_raw.itertuples(index=False):
        i0 = int(r.ai)
        hi = min(T_ev, i0 + 20)
        p2_eq_up[i0:hi] = np.maximum(p2_eq_up[i0:hi], float(getattr(r, "equity_strong_upgrade_flag", 0) or 0))
        p2_tone_eq[i0:hi] += float(getattr(r, "tone_equity", 0) or 0)
        p2_mf[i0:hi] += float(getattr(r, "monetary_fiscal_sum", 0) or 0)
        p2_off[i0:hi] = np.maximum(p2_off[i0:hi], float(getattr(r, "off_schedule_flag", 0) or 0))
        p2_new[i0:hi] = np.maximum(p2_new[i0:hi], float(getattr(r, "first_mention_new_theme", 0) or 0))
    del p2_raw

    p2_up20 = col1d("p2_equity_upgrade_20d") + p2_eq_up[:, None]
    p2_surp20 = col1d("p2_surprise_pos_20d") + p2_off[:, None]
    add("d1_p2_eq_upgrade_x_prevldr", (np.float32(0.5) + p2_up20) * st["prev_ldr_score"], "P2 Top-meeting equity upgrade x prev_leader")
    add("d1_p2_eq_upgrade_x_brk", (np.float32(0.5) + p2_up20) * _coh("brk_fin") * st["rk_beta"] + np.float32(0.1) * st["rk_beta"], "P2 equity upgrade x Brk/Fin beta")
    add("d1_p2_surp_x_hardtech", (np.float32(0.5) + p2_surp20) * _coh("hardtech") * st["rk_dd120"] + np.float32(0.1) * st["rk_dd120"], "P2 positive surprise x Hardtech dd120")
    add("d1_p2_tone_eq_x_20cm", (np.float32(0.5) + np.float32(0.2) * np.clip(p2_tone_eq[:, None], 0.0, 5.0)) * st["is_20_e"] * st["rk_mr40"], "P2 tone_equity x 20cm mr40")
    add("d1_p2_mon_fisc_x_soe_cyc", (np.float32(0.5) + np.float32(0.2) * np.clip(p2_mf[:, None], -2.0, 5.0)) * (_coh("soe_div").astype(np.float32) + _coh("cyc").astype(np.float32)) * st["rk_pbinv"] + np.float32(0.05) * st["rk_pbinv"], "P2 monetary+fiscal x SOE/Cyclical 1/PB")
    add("d1_p2_new_theme_x_20cm", (np.float32(0.5) + p2_new[:, None]) * st["is_20_e"] * st["rk_spk"], "P2 first_mention_new_theme x 20cm vol spike")

    # Pillar 3 exact stock-sector traffic light mapping (60d trailing, <= cutoff), 1 sector mask at a time
    p3_raw = pd.read_parquet(PILLAR_DIR / "pillar3_sector_traffic_lights.parquet")
    p3_raw["ed"] = p3_raw["event_date"].astype(str).str.slice(0, 10)
    p3_raw = p3_raw[p3_raw["ed"] <= cutoff].copy()
    p3_raw["ei"] = np.searchsorted(dates_ev, p3_raw["ed"].to_numpy("<U10"), side="left").astype(np.int32)
    sec_names = [
        "SEMI_HARDTECH", "TMT_AI_MEDIA", "NEW_ENERGY", "CENTRAL_SOE_DIV", "BROKERAGE",
        "REAL_ESTATE", "MICRO_SHELL", "EDU_INTERNET", "PHARMA", "SUPPLY_CYCLICAL",
        "BANK", "DEFENSE_AERO", "CONS_OPT", "CONSUMPTION_BAIJIU",
    ]
    sec_idx = {s: i for i, s in enumerate(sec_names)}
    g14 = np.zeros((T_ev, 14), dtype=np.float32)
    r14 = np.zeros((T_ev, 14), dtype=np.float32)
    for r in p3_raw.itertuples(index=False):
        k = sec_idx.get(str(getattr(r, "sector_code", "")))
        if k is None:
            continue
        i0 = int(r.ei)
        if i0 >= T_ev:
            continue
        hi = min(T_ev, i0 + 60)
        pol = float(getattr(r, "signal_polarity", 0) or 0)
        inten = float(getattr(r, "intensity", 1) or 1)
        if pol > 0:
            g14[i0:hi, k] += inten
        elif pol < 0:
            r14[i0:hi, k] += inten
    del p3_raw

    def _get_sec_mask(sc: str) -> np.ndarray:
        if sc == "SEMI_HARDTECH": return _coh("semi_ai")
        if sc == "TMT_AI_MEDIA": return _sw_mask(sw1_n, sw1_e, {"计算机", "通信", "传媒"})
        if sc == "NEW_ENERGY": return _sw_mask(sw2_n, sw2_e, {"电池", "光伏设备", "风电设备", "电网设备", "乘用车", "汽车零部件"})
        if sc == "CENTRAL_SOE_DIV": return _coh("soe_div")
        if sc == "BROKERAGE": return _coh("brk_fin")
        if sc == "REAL_ESTATE": return _coh("re")
        if sc == "MICRO_SHELL": return st["is_micro"]
        if sc == "EDU_INTERNET": return _sw_mask(sw2_n, sw2_e, {"教育", "互联网电商", "数字媒体", "游戏Ⅱ"})
        if sc == "PHARMA": return _coh("pharma")
        if sc == "SUPPLY_CYCLICAL": return _coh("cyc")
        if sc == "BANK": return _coh("bank_ins")
        if sc == "DEFENSE_AERO": return _coh("defense")
        if sc == "CONS_OPT": return _coh("cons")
        return _sw_mask(sw2_n, sw2_e, {"白酒Ⅱ", "饮料乳品", "食品加工"})

    p3_green = np.zeros((T_ev, N), dtype=np.float32)
    p3_red = np.zeros((T_ev, N), dtype=np.float32)
    for k, sc in enumerate(sec_names):
        if g14[:, k].any() or r14[:, k].any():
            sm = _get_sec_mask(sc)
            if g14[:, k].any():
                p3_green += g14[:, k : k + 1] * sm
            if r14[:, k].any():
                p3_red += r14[:, k : k + 1] * sm
            del sm
    del g14, r14
    gc.collect()

    p3_net = (p3_green - np.float32(1.5) * p3_red).astype(np.float32)
    add("d1_p3_sector_green_60d", p3_green + np.float32(0.05) * st["rk_in_sw2"], "Pillar3 sector-exact GREEN intensity 60d")
    add("d1_p3_sector_red_60d_neg", -p3_red + np.float32(0.05) * st["rk_roe"], "Pillar3 sector-exact RED crackdown penalty")
    add("d1_p3_sector_net_60d", p3_net + np.float32(0.05) * st["rk_in_sw2"], "Pillar3 sector-exact Net (Green - 1.5*Red)")
    add("d1_p3_green_x_dd120", (np.float32(0.5) + np.clip(p3_green, 0.0, 5.0)) * st["rk_dd120"], "Pillar3 Green Light x stock dd120")
    add("d1_p3_green_x_mr40", (np.float32(0.5) + np.clip(p3_green, 0.0, 5.0)) * st["rk_mr40"], "Pillar3 Green Light x prev-wave mr40")
    add("d1_p3_green_x_prevldr", (np.float32(0.5) + np.clip(p3_green, 0.0, 5.0)) * st["prev_ldr_score"], "Pillar3 Green Light x prev_leader")
    add("d1_p3_green_x_20cm_spk", (np.float32(0.5) + np.clip(p3_green, 0.0, 5.0)) * st["is_20_e"] * st["rk_spk"], "Pillar3 Green Light x 20cm vol spike")
    add("d1_p3_green_x_cl_yoy", (np.float32(0.5) + np.clip(p3_green, 0.0, 5.0)) * np.nan_to_num(st["rk_cl"], nan=0.5), "Pillar3 Green Light x contract_liab YoY")
    add("d1_p3_net_x_r1", (np.float32(1.0) + np.clip(p3_net, -0.8, 4.0)) * st["rk_r1"], "Pillar3 Net Light x T0 return")
    add("d1_p3_mkt_green_minus_red_x_growth", (np.float32(0.5) + col1d("p3_green_active_60d") - col1d("p3_red_active_60d")) * _coh("hardtech") * st["rk_mr40"] + np.float32(0.1) * st["rk_mr40"], "Market P3 Green-Red x Hardtech mr40")
    add("d1_p3_green_x_no_red_shield", np.where(p3_red == 0, np.float32(1.0) + p3_green, np.float32(0.2)) * st["prev_ldr_score"], "Pillar3 Green without Red x prev_leader")
    add("d1_p3_red_x_overheated", -p3_red * (np.float32(1.0) - st["rk_dd60"]) + np.float32(0.1) * st["rk_dd60"], "Pillar3 Red x non-oversold danger")
    del p3_green, p3_red, p3_net
    gc.collect()

    # 1E. National Team V3 / ETF / Futures / Crisis Origin / 2021+ Flash Z (25 factors)
    etf_diff = col1d("etf_300_minus_1000_flow_yi")
    t1_f = col1d("t1_flow_yi")
    t2_f = col1d("t2_flow_yi")
    if0_b = col1d("if0_basis_pct")
    nt_stop = col1d("nt_tapering_stop")
    ew_vs_300 = col1d("ew_dd60") - col1d("csi300_dd60")
    m_chg20 = col1d("br_margin_chg20d_pct")
    dt_max5 = col1d("dt_cnt_5d_max")
    pain = col1d("mp_macro_pain_score")
    vix = col1d("us_vix", 20.0)
    cny_chg = col1d("mp_usdcny_chg20d")
    erp_p5 = col1d("br_erp_csi300_pct_pct5y", 0.5)

    add("d1_v3_eod_x_prevldr", (np.float32(0.2) + np.float32(0.02) * v3_e) * st["prev_ldr_score"], "V3_eod x prev_leader")
    add("d1_v3_eod_x_dd120", (np.float32(0.2) + np.float32(0.02) * v3_e) * st["rk_dd120"], "V3_eod x dd120")
    add("d1_v3_live_jump_x_r1", (np.float32(0.5) + np.float32(0.03) * np.maximum(col1d("v3_live_jump_1d"), np.float32(-10.0))) * st["rk_r1"], "V3_live jump x T0 return")
    add("d1_v3_t2_expansion_x_mid", (np.float32(0.5) + np.float32(0.02) * np.maximum(t2_f - np.float32(0.5) * t1_f, np.float32(-20.0))) * (~st["is_large"]) * st["rk_mr40"] + np.float32(0.1) * st["rk_mr40"], "T2 small-cap ETF expansion x mid/small mr40")
    add("d1_v3_t1_flow_x_large", (np.float32(0.5) + np.float32(0.01) * np.maximum(t1_f, np.float32(0.0))) * st["is_large"] * st["prev_ldr_score"] + np.float32(0.1) * st["prev_ldr_score"], "T1 large-cap ETF flow x large prev_leader")
    add("d1_v3_300_minus_1000_x_size", (np.float32(0.5) + np.float32(0.01) * np.clip(etf_diff, -50.0, 100.0)) * st["rk_fmv"], "ETF 300-1000 flow diff x float MV")
    add("d1_if0_discount_x_prevldr", (np.float32(0.5) + np.float32(0.2) * np.clip(-if0_b, -2.0, 4.0)) * st["prev_ldr_score"], "IF0 deep discount x prev_leader")
    add("d1_nt_tapering_x_large_pen", np.where(nt_stop > 0, np.float32(-1.0), np.float32(0.2)) * st["is_large"] + st["rk_dd60"] * np.float32(0.3), "NT tapering stop penalty on large weights")
    add("d1_big4_siphon_avoid", np.where(col1d("dmp_big4_vs_1000_ret") >= 0.02, np.float32(-0.5), np.float32(0.5)) * _coh("bank_ins") + st["rk_mr40"] * np.float32(0.5), "Avoid bank siphon crowd on non-surge")
    add("d1_crisis_ew_gap_x_20cm", (np.float32(0.5) + np.clip(-ew_vs_300, -0.1, 0.2) * np.float32(5.0)) * st["is_20_e"] * st["rk_dd120"] + np.float32(0.1) * st["rk_dd120"], "Crisis small-cap forced-sale gap x 20cm dd120")
    add("d1_crisis_margin_stab_x_beta", np.where(m_chg20 > -0.05, np.float32(1.0), np.float32(0.2)) * st["rk_beta"], "Market margin stabilization x beta")
    add("d1_crisis_dt_flush_x_prevldr", (np.float32(0.5) + np.clip(dt_max5 / 100.0, 0.0, 2.0)) * st["prev_ldr_score"], "Post limit-down flush intensity x prev_leader")
    add("d1_crisis_pain_x_quality", (np.float32(0.5) + np.float32(0.25) * pain) * np.float32(0.5) * (st["rk_roe"] + st["rk_fund"]), "Macro pain score x quality institutional floor")
    add("d1_crisis_erp5_x_pbinv", (np.float32(0.3) + erp_p5) * np.float32(0.5) * (st["rk_pbinv"] + st["rk_dd120"]), "CSI300 ERP 5y pct x 1/PB + dd120")
    add("d1_crisis_vix_x_prevldr", (np.float32(0.5) + np.clip((vix - 15.0) / 15.0, 0.0, 2.0)) * st["prev_ldr_score"], "US VIX panic x A-share prev_leader")
    add("d1_crisis_fx_ease_x_growth", (np.float32(0.5) + np.clip(-cny_chg * 50.0, -1.0, 2.0)) * _coh("hardtech") * st["rk_mr40"] + np.float32(0.1) * st["rk_mr40"], "RMB appreciation easing x Hardtech")
    add("d1_wp_valve_shut_x_20cm", np.where(col1d("wp_ipo_raised_yi", 100.0) <= 40.0, np.float32(1.2), np.float32(0.5)) * (np.float32(0.4) + np.float32(0.6) * st["is_20_e"]) * st["rk_mr40"], "Waterpool IPO valve shut x 20cm mr40")
    add("d1_four_gate_x_prevldr", (np.float32(0.5) + np.float32(0.3) * col1d("four_gate_cnt")) * st["prev_ldr_score"], "4-Gate count x prev_leader")
    add("d1_four_gate_x_20cm_spk", (np.float32(0.5) + np.float32(0.3) * col1d("four_gate_cnt")) * st["is_20_e"] * st["rk_spk"], "4-Gate count x 20cm vol spike")

    # 6 Flash-News Policy Z (2021+ ONLY -> NaN pre-2021!)
    fn_avail = col1d("fn_data_avail", 0.0) > 0.5
    def _fn_m(arr: np.ndarray) -> np.ndarray:
        return np.where(fn_avail, arr, np.nan).astype(np.float32)

    fn_ov_z = col1d("fn_ov_policy_pulse_z20")
    fn_nt_z = col1d("fn_ov_nt_entity_z20")
    fn_tech_z = col1d("fn_t_tech_pol_z20")
    fn_crack_z = col1d("fn_t_crackdown_z20")
    fn_res_z = col1d("fn_ov_rescue_pz_z20")

    add("d1_fn_ov_policy_z_x_r1", _fn_m((np.float32(0.5) + np.clip(fn_ov_z, -1.0, 5.0) * np.float32(0.25)) * st["rk_r1"]), "Flash overnight policy Z x T0 return", es="2021_plus_only")
    add("d1_fn_ov_policy_z_x_prevldr", _fn_m((np.float32(0.5) + np.clip(fn_ov_z, -1.0, 5.0) * np.float32(0.25)) * st["prev_ldr_score"]), "Flash overnight policy Z x prev_leader", es="2021_plus_only")
    add("d1_fn_ov_nt_z_x_large", _fn_m((np.float32(0.5) + np.clip(fn_nt_z, -1.0, 5.0) * np.float32(0.25)) * st["is_large"] * st["rk_dd60"] + np.float32(0.1) * st["rk_dd60"]), "Flash overnight NT entity Z x large dd60", es="2021_plus_only")
    add("d1_fn_tech_z_x_hardtech", _fn_m((np.float32(0.5) + np.clip(fn_tech_z, -1.0, 5.0) * np.float32(0.25)) * _coh("hardtech") * st["rk_mr40"] + np.float32(0.1) * st["rk_mr40"]), "Flash tech policy Z x Hardtech mr40", es="2021_plus_only")
    add("d1_fn_res_z_x_dd120", _fn_m((np.float32(0.5) + np.clip(fn_res_z, -1.0, 5.0) * np.float32(0.25)) * st["rk_dd120"]), "Flash overnight rescue Z x dd120", es="2021_plus_only")
    add("d1_fn_crackdown_z_x_micro_pen", _fn_m(-(np.float32(0.2) + np.clip(fn_crack_z, 0.0, 5.0) * np.float32(0.3)) * st["is_micro"] + np.float32(0.2) * st["rk_roe"]), "Flash crackdown Z penalty on micro caps", es="2021_plus_only")

    _coh.cache_clear()
    del pan
    for _dk in ("rk_fmv", "is_large", "is_midcap", "is_micro", "is_subnew"):
        st.pop(_dk, None)
    st._lru.clear()
    gc.collect()
    print(f"[Part1 D1] Done 115 factors in {time.time()-t0:.1f}s | total={len(collector.registry)}", flush=True)


def _build_pit_stock_subtheme_map(ctx: dict, st: dict, sub_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build strictly PIT (T_ev x N) primary & secondary `SUB_THEME` indices (0..59, -1 if none)
    combining static SW2->SUB_THEME priors with causal `cninfo_ir_qa` + `cninfo_notices` + `kpl_plates`
    keyword matches strictly <= cutoff.
    """
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    sw2_e = st["sw2_e"]
    sw2_names = st["vocab"]["sw2"]
    sub_to_id = {sid: idx for idx, sid in enumerate(sub_ids)}

    # Static SW2 prior lookup: primary & secondary sub_theme per SW2 id
    sw2_pri1 = np.full(len(sw2_names) + 5, -1, dtype=np.int16)
    sw2_pri2 = np.full(len(sw2_names) + 5, -1, dtype=np.int16)
    for wid, wname in enumerate(sw2_names):
        subs = SW2_TO_SUBTHEMES.get(wname, [])
        if len(subs) >= 1 and subs[0] in sub_to_id:
            sw2_pri1[wid] = sub_to_id[subs[0]]
        if len(subs) >= 2 and subs[1] in sub_to_id:
            sw2_pri2[wid] = sub_to_id[subs[1]]

    sub1_mat = sw2_pri1[np.clip(sw2_e, 0, len(sw2_names))]
    sub2_mat = sw2_pri2[np.clip(sw2_e, 0, len(sw2_names))]

    # Compile regexes for exact PIT IR Q&A stock-to-subtheme refinement (2021+, <= cutoff)
    compiled = [(sub_to_id[sid], re.compile(pat)) for sid, pat in SUBTHEME_KW_PATTERNS if sid in sub_to_id]
    stock_sub_events: dict[int, list[tuple[int, int]]] = defaultdict(list)

    conn = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur = conn.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
        "WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'",
        (cutoff,),
    )
    rows = cur.fetchmany(2500)
    while rows:
        pdts = np.array([r[1] or "" for r in rows], dtype=object)
        eod_arr = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (c6, _pdt, title, full_text) in enumerate(rows):
            ei = int(eod_arr[i])
            if ei >= T_ev:
                continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None:
                continue
            txt = f"{title or ''}\n{(full_text or '')[:1500]}"
            best_sid, best_hits = -1, 0
            for sid_idx, rx in compiled:
                h = len(rx.findall(txt))
                if h > best_hits:
                    best_hits = h
                    best_sid = sid_idx
            if best_sid >= 0 and best_hits >= 2:
                stock_sub_events[cj].append((ei, best_sid))
        rows = cur.fetchmany(2500)
    conn.close()

    # Apply causal text-confirmed subtheme forward from ei (never overriding if none, keeping SW2 prior in sub2_mat)
    for cj, evs in stock_sub_events.items():
        evs.sort(key=lambda x: x[0])
        for ei, sid_idx in evs:
            if sub1_mat[ei, cj] != sid_idx:
                sub2_mat[ei:, cj] = sub1_mat[ei:, cj]
                sub1_mat[ei:, cj] = sid_idx

    del stock_sub_events
    gc.collect()
    return sub1_mat, sub2_mat


def generate_domain2(ctx: dict, st: dict, collector: FactorCollector) -> None:
    """Domain 2: De-drifted Flash/IR Industry Heat x Inst_Lead_Minus_Retail_Lag x Regime (115 factors, 2021+)."""
    t0 = time.time()
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    trad_e = st["trad_e"]

    import pyarrow as pa
    import pyarrow.parquet as pq
    sw2_cols_keep = [
        "flash_avail_flag", "ir_avail_flag", "retail_avail_flag",
        "flash_share", "flash_share_5d", "flash_share_20d", "flash_share_60d",
        "overnight_share", "overnight_burst", "surge_ratio_5d_vs_60d", "share_surge_5d_vs_120d",
        "heat_z_20d", "heat_z_60d", "flash_1d_z_60d", "share_pct_rank_5d", "surge_pct_rank_60d",
        "top3_streak_days", "top5_days_in_20d", "top5_days_in_60d",
        "ir_share_5d", "ir_share_20d", "ir_share_surge_20v60", "ir_surge_z_60d", "flash_x_ir_resonance",
        "inst_ind_lead_z", "retail_sector_share", "retail_lag_z", "inst_lead_minus_retail_lag",
        "inst_lead_pct_rank", "retail_lag_pct_rank", "early_inst_golden_flag",
        "sw2_ew_ret_1d", "sw2_ew_ret_5d", "sw2_ew_ret_20d",
    ]
    h_pf = pq.ParquetFile(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet")
    h_avail_cols = set(h_pf.schema_arrow.names)
    if "mainline_20d_z120" in h_avail_cols:
        sw2_cols_keep.append("mainline_20d_z120")
    h_read_cols = ["trade_date", "theme_layer", "theme_id"] + [c for c in sw2_cols_keep if c in h_avail_cols]

    reg = pd.read_parquet(DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet")
    reg = reg[reg["trade_date"] <= cutoff].copy()

    d_ev_to_i = ctx["d_ev_to_i"]
    sw2_names = st["vocab"]["sw2"]
    sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    K_sw2 = len(sw2_names) + 1
    sw2_lut = {c: np.full((T_ev, K_sw2), np.nan, dtype=np.float32) for c in sw2_cols_keep if c in h_avail_cols}

    # First lightweight 2-col scan to discover SUB_THEME ids without buffering 150k x 33 float cols in RAM
    sub_id_set = set()
    for b in h_pf.iter_batches(batch_size=150_000, columns=["trade_date", "theme_layer", "theme_id"]):
        bdf = b.to_pandas()
        bdf = bdf[(bdf["theme_layer"] == "SUB_THEME") & (bdf["trade_date"] <= cutoff)]
        if len(bdf):
            sub_id_set.update(bdf["theme_id"].unique().tolist())
    sub_ids = sorted(sub_id_set)
    sub_to_id = {sid: idx for idx, sid in enumerate(sub_ids)}
    K_sub = len(sub_ids) + 1
    sub_cols_keep = [c for c in sw2_cols_keep if not c.startswith("sw2_ew_") and c in h_avail_cols]
    sub_lut = {c: np.full((T_ev, K_sub), np.nan, dtype=np.float32) for c in sub_cols_keep}

    for batch_i, batch in enumerate(h_pf.iter_batches(batch_size=40_000, columns=h_read_cols)):
        bdf = batch.to_pandas()
        bdf = bdf[bdf["trade_date"] <= cutoff]
        if not len(bdf):
            continue
        bdf["di"] = bdf["trade_date"].map(d_ev_to_i).fillna(-1).astype(np.int32)
        bdf = bdf[bdf["di"] >= 0]
        if not len(bdf):
            continue
        m_sw2 = bdf["theme_layer"] == "SW2"
        if m_sw2.any():
            s_df = bdf[m_sw2]
            ki_a = s_df["theme_id"].map(sw2_to_id).fillna(-1).to_numpy(np.int32)
            ok = ki_a >= 0
            if ok.any():
                di_a = s_df["di"].to_numpy(np.int32)[ok]
                ki_ok = ki_a[ok]
                for c, mat in sw2_lut.items():
                    mat[di_a, ki_ok] = s_df[c].to_numpy(np.float32)[ok]
        m_sub = bdf["theme_layer"] == "SUB_THEME"
        if m_sub.any():
            sb_df = bdf[m_sub]
            ki_a = sb_df["theme_id"].map(sub_to_id).fillna(-1).to_numpy(np.int32)
            ok = ki_a >= 0
            if ok.any():
                di_ok = sb_df["di"].to_numpy(np.int32)[ok]
                ki_ok = ki_a[ok]
                for c, mat in sub_lut.items():
                    mat[di_ok, ki_ok] = sb_df[c].to_numpy(np.float32)[ok]
        if (batch_i & 7) == 7:
            pa.default_memory_pool().release_unused()
    del h_pf, sub_id_set
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Map stock SW2 (T_ev, N) -> SW2 heat matrices (keep int16 in-place to save ~380 MB RAM!)
    k_sw2_16 = np.int16(len(sw2_names))
    sw2_idx = np.where((st["sw2_e"] >= 0) & (st["sw2_e"] < k_sw2_16), st["sw2_e"], k_sw2_16).astype(np.int16)
    sub1_c, sub2_c = _build_pit_stock_subtheme_map(ctx, st, sub_ids)
    st._meta.pop("sw2_e", None)
    k_sub_16 = np.int16(len(sub_ids))
    sub1_c[sub1_c < 0] = k_sub_16
    sub2_c[sub2_c < 0] = k_sub_16
    rows_t = np.arange(T_ev, dtype=np.int16)[:, None]
    gc.collect()
    check_mem("w2b_part1_after_d2_scan")

    def _map_sw2(col: str) -> np.ndarray:
        return sw2_lut[col][rows_t, sw2_idx]

    def _map_sub(col: str) -> np.ndarray:
        m = sub_lut[col]
        v1 = m[rows_t, sub1_c]
        v2 = m[rows_t, sub2_c]
        return np.where(np.isfinite(v1) & np.isfinite(v2), 0.7 * v1 + 0.3 * v2, np.where(np.isfinite(v1), v1, v2)).astype(np.float32)

    def _map_sub_max(col: str) -> np.ndarray:
        m = sub_lut[col]
        v1 = m[rows_t, sub1_c]
        v2 = m[rows_t, sub2_c]
        return np.where(np.isfinite(v1) & np.isfinite(v2), np.maximum(v1, v2), np.where(np.isfinite(v1), v1, v2)).astype(np.float32)

    # Regime daily 1D series aligned to T_ev
    reg_df = pd.DataFrame({"trade_date": dates_ev}).merge(reg, on="trade_date", how="left")
    reg_avail = (reg_df["flash_avail_flag"].fillna(0).to_numpy(np.float32) > 0.5)[:, None]
    def _reg1d(col: str, default: float = np.nan) -> np.ndarray:
        arr = reg_df[col].to_numpy(np.float32)[:, None] if col in reg_df.columns else np.full((T_ev, 1), default, dtype=np.float32)
        return np.where(reg_avail, arr, np.nan).astype(np.float32)

    is_unipolar = np.where(reg_avail, (reg_df["text_regime"].fillna("") == "UNIPOLAR_MAINLINE").to_numpy(np.float32)[:, None], np.nan).astype(np.float32)
    hhi_5d = _reg1d("heat_hhi_5d")
    hhi_20d = _reg1d("heat_hhi_20d")
    sw2_hhi_5d = _reg1d("sw2_heat_hhi_5d")
    top1_sh20 = _reg1d("top1_share_20d")
    top3_sh20 = _reg1d("top3_share_20d")
    ent_n20 = _reg1d("heat_entropy_norm_20d")
    jacc5 = _reg1d("top3_jaccard_5d")
    jacc20 = _reg1d("top3_jaccard_20d")
    n_surg = _reg1d("n_surging_themes_z15")

    def _m(arr: np.ndarray) -> np.ndarray:
        return np.where(trad_e, arr, np.nan).astype(np.float32)

    add = lambda nm, mat, desc, gr="continuous": collector.add(nm, "D2_IndustryHeat_InstLead_RetailLag", _m(mat), desc, gr, "2021_plus_only")

    # 2A. SW2 De-Drifted Shares, Surges & IR (30 factors) - stream maps in small groups to keep RSS low
    sw2_fsh1 = _map_sw2("flash_share")
    sw2_fsh5 = _map_sw2("flash_share_5d")
    sw2_fsh20 = _map_sw2("flash_share_20d")
    add("d2_sw2_flash_share_1d", sw2_fsh1, "SW2 daily de-drifted flash share")
    add("d2_sw2_flash_share_5d", sw2_fsh5, "SW2 5d de-drifted flash share")
    add("d2_sw2_flash_share_20d", sw2_fsh20, "SW2 20d de-drifted flash share")
    add("d2_sw2_heat_accel_1d_vs_5d", sw2_fsh1 - sw2_fsh5, "SW2 1d flash share acceleration vs 5d")
    add("d2_sw2_heat_accel_5d_vs_20d", sw2_fsh5 - sw2_fsh20, "SW2 5d flash share acceleration vs 20d")
    del sw2_fsh1, sw2_fsh5, sw2_fsh20
    add("d2_sw2_flash_share_60d", _map_sw2("flash_share_60d"), "SW2 60d de-drifted flash share")
    add("d2_sw2_overnight_share", _map_sw2("overnight_share"), "SW2 overnight pre-0920 flash share")
    sw2_ovb = _map_sw2("overnight_burst")
    add("d2_sw2_overnight_burst", sw2_ovb, "SW2 overnight burst vs 60d baseline")
    add("d2_sw2_ov_burst_x_stk_r1", cs_rank_pct(sw2_ovb, trad_e) * st["rk_r1"], "SW2 overnight burst x stock T0 return")
    st.put("sw2_ovb", sw2_ovb); del sw2_ovb

    add("d2_sw2_surge_5v60", _map_sw2("surge_ratio_5d_vs_60d"), "SW2 flash share 5d/60d surge")
    add("d2_sw2_surge_5v120", _map_sw2("share_surge_5d_vs_120d"), "SW2 flash share 5d/120d surge")
    sw2_hz20 = _map_sw2("heat_z_20d")
    sw2_hz60 = _map_sw2("heat_z_60d")
    add("d2_sw2_heat_z_20d", sw2_hz20, "SW2 heat Z-score 20d")
    add("d2_sw2_heat_z_60d", sw2_hz60, "SW2 heat Z-score 60d")
    add("d2_sw2_heat_z_diff_60_20", sw2_hz20 - sw2_hz60, "SW2 heat Z 20d minus 60d")
    st.put("sw2_hz60_rk", cs_rank_pct(sw2_hz60, trad_e))
    del sw2_hz20, sw2_hz60

    add("d2_sw2_flash_1d_z_60d", _map_sw2("flash_1d_z_60d"), "SW2 1d flash Z-score vs 60d")
    add("d2_sw2_share_pct_rk_5d", _map_sw2("share_pct_rank_5d"), "SW2 5d share cross-sectional pct rank")
    sw2_sg_rk = _map_sw2("surge_pct_rank_60d")
    add("d2_sw2_surge_pct_rk_60d", sw2_sg_rk, "SW2 60d surge cross-sectional pct rank")
    add("d2_sw2_heat_minus_ret_rk", sw2_sg_rk - cs_rank_pct(_map_sw2("sw2_ew_ret_5d"), trad_e), "SW2 heat surge rank minus 5d price return rank (unpriced catalyst)")
    sw2_r20_neg_rk = cs_rank_pct(-_map_sw2("sw2_ew_ret_20d"), trad_e)
    add("d2_sw2_heat_x_oversold_20d", sw2_sg_rk * sw2_r20_neg_rk, "SW2 heat surge x SW2 20d oversold")
    add("d2_sw2_heat_x_stk_in_sw2", sw2_sg_rk * st["rk_in_sw2"], "SW2 heat surge x stock intra-SW2 leader")
    add("d2_sw2_heat_x_stk_amt_spk", sw2_sg_rk * st["rk_spk"], "SW2 heat surge x stock T0 vol spike")
    del sw2_sg_rk

    add("d2_sw2_top3_streak", _map_sw2("top3_streak_days").astype(np.float32), "SW2 consecutive days in Top-3 heat")
    add("d2_sw2_top5_days_20d", _map_sw2("top5_days_in_20d").astype(np.float32), "SW2 days in Top-5 over 20d")
    add("d2_sw2_top5_days_60d", _map_sw2("top5_days_in_60d").astype(np.float32), "SW2 days in Top-5 over 60d")
    add("d2_sw2_ir_share_5d", _map_sw2("ir_share_5d"), "SW2 5d IR Q&A cross-sectional share")
    add("d2_sw2_ir_share_20d", _map_sw2("ir_share_20d"), "SW2 20d IR Q&A cross-sectional share")
    add("d2_sw2_ir_surge_20v60", _map_sw2("ir_share_surge_20v60"), "SW2 IR share 20d/60d surge")
    sw2_irz60 = _map_sw2("ir_surge_z_60d")
    add("d2_sw2_ir_surge_z_60d", sw2_irz60, "SW2 IR Q&A surge Z-score 60d")
    add("d2_sw2_ir_x_oversold_20d", cs_rank_pct(sw2_irz60, trad_e) * sw2_r20_neg_rk, "SW2 IR Q&A surge x SW2 20d oversold")
    del sw2_irz60, sw2_r20_neg_rk
    add("d2_sw2_flash_x_ir_res", _map_sw2("flash_x_ir_resonance"), "SW2 flash x IR positive resonance")
    gc.collect()

    # 2B. Inst_Lead_Minus_Retail_Lag Golden Signals (30 factors) - stream 1-3 mats at a time to keep D2 < 1.7 GB
    sw2_il = _map_sw2("inst_ind_lead_z")
    add("d2_sw2_inst_ind_lead_z", sw2_il, "SW2 institutional/industry lead Z")
    st.put("sw2_il", sw2_il)
    sw2_rl = _map_sw2("retail_lag_z")
    add("d2_sw2_retail_lag_z", sw2_rl, "SW2 retail Xueqiu/Guba lag Z")
    add("d2_sw2_neg_retail_lag_z", -sw2_rl, "SW2 negated retail crowding Z (low retail)")
    add("d2_sw2_inst_vs_retail_ratio", (np.maximum(sw2_il, 0.0) + np.float32(0.5)) / (np.maximum(sw2_rl, 0.0) + np.float32(0.5)), "SW2 inst lead / retail lag ratio")
    del sw2_il, sw2_rl

    sw2_lmr = _map_sw2("inst_lead_minus_retail_lag")
    add("d2_sw2_inst_lead_minus_retail", sw2_lmr, "SW2 Inst_Lead_Minus_Retail_Lag")
    add("d2_sw2_lmr_5d_chg", sw2_lmr - lag_mat(sw2_lmr, 5), "SW2 Inst_Lead_Minus_Retail_Lag 5d change")
    sw2_lmr_rk = cs_rank_pct(sw2_lmr, trad_e)
    del sw2_lmr
    st.put("sw2_lmr_rk", sw2_lmr_rk)
    add("d2_sw2_lmr_x_mr40", sw2_lmr_rk * st["rk_mr40"], "SW2 Inst_Lead_Minus_Retail x mr40")
    add("d2_sw2_lmr_x_dd120", sw2_lmr_rk * st["rk_dd120"], "SW2 Inst_Lead_Minus_Retail x dd120")
    add("d2_sw2_lmr_x_fund", sw2_lmr_rk * st["rk_fund"], "SW2 Inst_Lead_Minus_Retail x mutual fund hold")
    add("d2_sw2_lmr_x_in_sw2", sw2_lmr_rk * st["rk_in_sw2"], "SW2 Inst_Lead_Minus_Retail x intra-SW2 leader")
    add("d2_sw2_lmr_x_spk", sw2_lmr_rk * st["rk_spk"], "SW2 Inst_Lead_Minus_Retail x T0 vol spike")
    del sw2_lmr_rk

    sw2_rl_rk = _map_sw2("retail_lag_pct_rank")
    add("d2_sw2_inst_minus_retail_pcrk", _map_sw2("inst_lead_pct_rank") - sw2_rl_rk, "SW2 inst_lead_pct - retail_lag_pct")
    add("d2_sw2_ir_lead_x_retail_ice", cs_rank_pct(_map_sw2("ir_surge_z_60d"), trad_e) * (np.float32(1.0) - sw2_rl_rk), "SW2 IR institutional surge x retail silence")
    del sw2_rl_rk

    sw2_gold = _map_sw2("early_inst_golden_flag")
    add("d2_sw2_gold_x_mr40", (np.float32(0.2) + sw2_gold) * st["rk_mr40"], "SW2 early_inst_golden x prev-wave mr40")
    add("d2_sw2_gold_x_dd120", (np.float32(0.2) + sw2_gold) * st["rk_dd120"], "SW2 early_inst_golden x dd120")
    add("d2_sw2_gold_x_prevldr", (np.float32(0.2) + sw2_gold) * st["prev_ldr_score"], "SW2 early_inst_golden x prev_leader")
    add("d2_sw2_gold_x_20cm_spk", (np.float32(0.2) + sw2_gold) * st["is_20_e"] * st["rk_spk"], "SW2 early_inst_golden x 20cm vol spike")
    del sw2_gold
    st._lru.clear(); gc.collect()

    sub_il = _map_sub("inst_ind_lead_z")
    add("d2_sub_inst_ind_lead_z", sub_il, "SUB_THEME institutional/industry lead Z")
    st.put("sub_il", sub_il); del sub_il
    add("d2_sub_retail_lag_z", _map_sub("retail_lag_z"), "SUB_THEME retail lag Z")

    sub_lmr = _map_sub("inst_lead_minus_retail_lag")
    add("d2_sub_inst_lead_minus_retail", sub_lmr, "SUB_THEME Inst_Lead_Minus_Retail_Lag")
    add("d2_sub_lmr_5d_chg", sub_lmr - lag_mat(sub_lmr, 5), "SUB_THEME Inst_Lead_Minus_Retail_Lag 5d change")
    sub_lmr_rk = cs_rank_pct(sub_lmr, trad_e)
    del sub_lmr
    add("d2_sub_lmr_x_prevldr", sub_lmr_rk * st["prev_ldr_score"], "SUB_THEME Inst_Lead_Minus_Retail x prev_leader")
    add("d2_sub_lmr_x_20cm_spk", sub_lmr_rk * st["is_20_e"] * st["rk_spk"], "SUB_THEME Inst_Lead_Minus_Retail x 20cm vol spike")
    dual_lmr_rk = (np.float32(0.5) * st["sw2_lmr_rk"] + np.float32(0.5) * sub_lmr_rk).astype(np.float32)
    del sub_lmr_rk
    add("d2_dual_sw2_sub_lmr_avg", dual_lmr_rk, "Blended SW2+SUB Inst_Lead_Minus_Retail rank")
    add("d2_dual_lmr_x_prevldr", dual_lmr_rk * st["prev_ldr_score"], "Blended SW2+SUB LMR x prev_leader")
    del dual_lmr_rk

    sub_rl_rk = _map_sub("retail_lag_pct_rank")
    add("d2_sub_inst_minus_retail_pcrk", _map_sub("inst_lead_pct_rank") - sub_rl_rk, "SUB_THEME inst_lead_pct - retail_lag_pct")
    add("d2_sub_ir_lead_x_retail_ice", cs_rank_pct(_map_sub("ir_surge_z_60d"), trad_e) * (np.float32(1.0) - sub_rl_rk), "SUB_THEME IR surge x retail silence")
    del sub_rl_rk

    sub_gold = _map_sub_max("early_inst_golden_flag")
    add("d2_sub_gold_x_mr40", (np.float32(0.2) + sub_gold) * st["rk_mr40"], "SUB_THEME early_inst_golden x mr40")
    add("d2_sub_gold_x_dd120", (np.float32(0.2) + sub_gold) * st["rk_dd120"], "SUB_THEME early_inst_golden x dd120")
    add("d2_sub_gold_x_prevldr", (np.float32(0.2) + sub_gold) * st["prev_ldr_score"], "SUB_THEME early_inst_golden x prev_leader")
    del sub_gold
    st._lru.clear(); gc.collect()

    # 2C. SUB_THEME 60-Subtheme Direct & Niche Concentration (25 factors)
    sub_hz60_mx = _map_sub_max("heat_z_60d")
    sub_hz60_rk = cs_rank_pct(sub_hz60_mx, trad_e)
    st.put("sub_hz60_rk", sub_hz60_rk)
    st.put("sub_ovb", _map_sub("overnight_burst"))
    st.put("sub_s5_60", _map_sub("surge_ratio_5d_vs_60d"))

    add("d2_sub_flash_share_5d", _map_sub("flash_share_5d"), "SUB_THEME 5d de-drifted flash share")
    add("d2_sub_heat_z_20d", _map_sub("heat_z_20d"), "SUB_THEME heat Z-score 20d")
    add("d2_sub_heat_z_60d", _map_sub("heat_z_60d"), "SUB_THEME heat Z-score 60d")
    add("d2_sub_heat_z_60d_max", sub_hz60_mx, "Max matched SUB_THEME heat Z-score 60d")
    add("d2_sub_surge_5v60", st["sub_s5_60"], "SUB_THEME flash share 5d/60d surge")
    add("d2_sub_overnight_burst", st["sub_ovb"], "SUB_THEME overnight burst")
    sub_irz60 = _map_sub("ir_surge_z_60d")
    add("d2_sub_ir_surge_z_60d", sub_irz60, "SUB_THEME IR Q&A surge Z 60d")
    add("d2_sub_ir_x_dd60", cs_rank_pct(sub_irz60, trad_e) * st["rk_dd60"], "SUB_THEME IR surge Z x stock dd60")
    del sub_irz60
    sub_res = _map_sub("flash_x_ir_resonance")
    add("d2_sub_flash_x_ir_res", sub_res, "SUB_THEME flash x IR resonance")
    add("d2_sub_res_x_prevldr", cs_rank_pct(sub_res, trad_e) * st["prev_ldr_score"], "SUB_THEME flash*IR resonance x prev_leader")
    del sub_res
    sub_t3s = _map_sub("top3_streak_days").astype(np.float32)
    add("d2_sub_top3_streak", sub_t3s, "SUB_THEME consecutive Top-3 days")
    add("d2_sub_t3_x_ldr", (np.float32(1.0) + np.clip(sub_t3s, 0.0, 10.0)) * st["prev_ldr_score"], "SUB_THEME Top3 streak x prev_leader")
    st.put("sub_t3s", sub_t3s); del sub_t3s
    sub_t5_20 = _map_sub("top5_days_in_20d")
    add("d2_sub_top5_days_20d", sub_t5_20.astype(np.float32), "SUB_THEME Top-5 days in 20d")
    add("d2_sub_t5_20_x_mr40", (np.float32(1.0) + np.clip(sub_t5_20, 0.0, 20.0) * np.float32(0.2)) * st["rk_mr40"], "SUB_THEME Top5 days 20d x mr40")
    del sub_t5_20
    sw2_hz60 = _map_sw2("heat_z_60d")
    add("d2_sub_minus_sw2_heat_z60", sub_hz60_mx - sw2_hz60, "SUB_THEME minus SW2 heat Z60 (niche focus inside SW2)")
    add("d2_sub_minus_sw2_inst_lead", st["sub_il"] - st["sw2_il"], "SUB_THEME minus SW2 institutional lead")
    add("d2_max_sub_sw2_heat_z60", np.where(np.isfinite(sub_hz60_mx) & np.isfinite(sw2_hz60), np.maximum(sub_hz60_mx, sw2_hz60), np.where(np.isfinite(sub_hz60_mx), sub_hz60_mx, sw2_hz60)), "Max(SUB_THEME, SW2) heat Z60")
    del sub_hz60_mx, sw2_hz60
    st.pop("sub_il", None); st.pop("sw2_il", None)
    add("d2_sub_heat_x_mr40", sub_hz60_rk * st["rk_mr40"], "SUB_THEME heat Z60 x mr40")
    add("d2_sub_heat_x_dd120", sub_hz60_rk * st["rk_dd120"], "SUB_THEME heat Z60 x dd120")
    add("d2_sub_heat_x_20cm", sub_hz60_rk * (np.float32(0.4) + np.float32(0.6) * st["is_20_e"]) * st["rk_r1"], "SUB_THEME heat Z60 x 20cm T0 return")
    add("d2_sub_heat_x_in_sw2", sub_hz60_rk * st["rk_in_sw2"], "SUB_THEME heat Z60 x intra-SW2 leader")
    add("d2_sub_heat_x_spk", sub_hz60_rk * st["rk_spk"], "SUB_THEME heat Z60 x T0 vol spike")
    add("d2_sub_ov_burst_x_prevldr", cs_rank_pct(st["sub_ovb"], trad_e) * st["prev_ldr_score"], "SUB_THEME overnight burst x prev_leader")
    add("d2_sub_heat_x_rd", sub_hz60_rk * st["rk_rd"], "SUB_THEME heat Z60 x R&D intensity")
    add("d2_sub_heat_x_cl", sub_hz60_rk * np.nan_to_num(st["rk_cl"], nan=0.5), "SUB_THEME heat Z60 x contract liabilities YoY")
    del sub_hz60_rk
    st._lru.clear(); gc.collect()

    # 2D. Unipolar Regime x Leader Position & Heat x Wronged-Leader Resonance (30 factors)
    st._lru.clear(); gc.collect()
    sw2_t3s = _map_sw2("top3_streak_days").astype(np.float32)

    add("d2_reg_unipolar_x_sub_t3", (np.float32(0.3) + is_unipolar) * cs_rank_pct(st["sub_t3s"], trad_e) * st["prev_ldr_score"], "Unipolar regime x SUB_THEME Top3 streak x prev_leader")
    add("d2_reg_unipolar_x_sw2_t5", (np.float32(0.3) + is_unipolar) * cs_rank_pct(_map_sw2("top5_days_in_60d"), trad_e) * st["rk_in_sw2"], "Unipolar regime x SW2 Top5_60d x intra-SW2 rank")
    add("d2_reg_fastrot_x_ov_burst", (np.float32(1.3) - is_unipolar) * cs_rank_pct(st["sw2_ovb"], trad_e) * st["rk_spk"], "Fast-rotation regime x overnight burst x T0 vol spike")
    add("d2_reg_fastrot_x_lmr", (np.float32(1.3) - is_unipolar) * st["sw2_lmr_rk"] * st["rk_dd60"], "Fast-rotation regime x LMR x stock dd60")
    add("d2_reg_hhi20_x_sub_hz60", (np.float32(0.5) + np.float32(20.0) * np.clip(hhi_20d, 0.0, 0.1)) * st["sub_hz60_rk"], "Market heat HHI 20d x SUB_THEME heat")
    add("d2_reg_hhi5_x_sw2_hz60", (np.float32(0.5) + np.float32(20.0) * np.clip(sw2_hhi_5d, 0.0, 0.1)) * st["sw2_hz60_rk"], "SW2 heat HHI 5d x SW2 heat")
    add("d2_reg_low_ent_x_mainline", (np.float32(1.5) - ent_n20) * (np.float32(0.5) * st["sub_hz60_rk"] + np.float32(0.5) * st["sw2_hz60_rk"]) * st["rk_mr40"], "Low heat entropy (concentrated mainline) x heat x mr40")
    add("d2_reg_jacc20_x_streak", (np.float32(0.5) + jacc20) * cs_rank_pct(sw2_t3s + st["sub_t3s"], trad_e) * st["prev_ldr_score"], "Top3 stability Jaccard 20d x streak x prev_leader")
    del sw2_t3s; st.pop("sub_t3s", None)
    add("d2_reg_low_jacc5_x_fresh", (np.float32(1.5) - jacc5) * cs_rank_pct(_map_sw2("flash_1d_z_60d"), trad_e) * st["rk_r1"], "Low Jaccard (theme rotation) x 1d flash surge x T0 return")
    add("d2_reg_top3sh_x_leader", (np.float32(0.5) + top3_sh20) * st["sub_hz60_rk"] * st["rk_in_sw2"], "Top3 share 20d x SUB_THEME heat x intra-SW2 leader")
    add("d2_reg_nsurg_x_20cm_dd", (np.float32(0.5) + np.float32(0.1) * np.clip(n_surg, 0.0, 20.0)) * st["is_20_e"] * st["rk_dd120"], "N surging themes x 20cm dd120")

    # Heat x Wronged-Leader Resonance (19 factors)
    add("d2_res_sw2_hz60_x_prevldr", st["sw2_hz60_rk"] * st["prev_ldr_score"], "SW2 heat Z60 x prev_leader wronged")
    add("d2_res_sub_hz60_x_prevldr", st["sub_hz60_rk"] * st["prev_ldr_score"], "SUB_THEME heat Z60 x prev_leader wronged")
    add("d2_res_sw2_hz60_x_mr40_dd120", st["sw2_hz60_rk"] * np.float32(0.5) * (st["rk_mr40"] + st["rk_dd120"]), "SW2 heat Z60 x (mr40 + dd120)")
    add("d2_res_sub_hz60_x_mr40_dd120", st["sub_hz60_rk"] * np.float32(0.5) * (st["rk_mr40"] + st["rk_dd120"]), "SUB_THEME heat Z60 x (mr40 + dd120)")
    add("d2_res_sw2_hz60_x_fund_dd", st["sw2_hz60_rk"] * st["rk_fund"] * st["rk_dd120"], "SW2 heat Z60 x mutual fund x dd120")
    add("d2_res_sub_hz60_x_roe_dd", st["sub_hz60_rk"] * st["rk_roe"] * st["rk_dd120"], "SUB_THEME heat Z60 x ROE x dd120")
    add("d2_res_sw2_irz_x_prevldr", cs_rank_pct(_map_sw2("ir_surge_z_60d"), trad_e) * st["prev_ldr_score"], "SW2 IR Q&A surge x prev_leader")
    add("d2_res_sw2_flashir_x_prevldr", cs_rank_pct(_map_sw2("flash_x_ir_resonance"), trad_e) * st["prev_ldr_score"], "SW2 flash*IR resonance x prev_leader")
    add("d2_res_sw2_lmr_x_20cm_prevldr", st["sw2_lmr_rk"] * (np.float32(0.4) + np.float32(0.6) * st["is_20_e"]) * st["prev_ldr_score"], "SW2 Inst_Lead_Minus_Retail x 20cm prev_leader")
    add("d2_res_sw2_lmr_x_roe_dd120", st["sw2_lmr_rk"] * np.float32(0.5) * (st["rk_roe"] + st["rk_dd120"]), "SW2 LMR x ROE + dd120")
    add("d2_res_sw2_ovb_x_prevldr", cs_rank_pct(st["sw2_ovb"], trad_e) * st["prev_ldr_score"], "SW2 overnight burst x prev_leader")
    add("d2_res_sub_ovb_x_20cm_dd", cs_rank_pct(st["sub_ovb"], trad_e) * st["is_20_e"] * st["rk_dd120"], "SUB_THEME overnight burst x 20cm dd120")
    add("d2_res_sw2_s5_120_x_prevldr", cs_rank_pct(_map_sw2("share_surge_5d_vs_120d"), trad_e) * st["prev_ldr_score"], "SW2 5v120 share surge x prev_leader")
    add("d2_res_sub_s5_60_x_prevldr", cs_rank_pct(st["sub_s5_60"], trad_e) * st["prev_ldr_score"], "SUB_THEME 5v60 share surge x prev_leader")
    add("d2_res_sw2_heat_x_cash", st["sw2_hz60_rk"] * st["rk_cash"], "SW2 heat Z60 x net cash/MV")
    add("d2_res_sw2_heat_x_beta", st["sw2_hz60_rk"] * st["rk_beta"], "SW2 heat Z60 x 120d beta")
    add("d2_res_sub_heat_x_beta", st["sub_hz60_rk"] * st["rk_beta"], "SUB_THEME heat Z60 x 120d beta")
    add("d2_res_sw2_heat_x_low_pb", st["sw2_hz60_rk"] * st["rk_pbinv"], "SW2 heat Z60 x 1/PB")
    add("d2_res_heat_x_policy_tri", (np.float32(0.5) * st["sw2_hz60_rk"] + np.float32(0.5) * st["sub_hz60_rk"]) * st["prev_ldr_score"] * (np.float32(0.5) + np.float32(0.5) * st["rk_spk"]), "Blended heat x prev_leader x T0 vol spike")

    for _sk in ("sw2_ovb", "sw2_hz60_rk", "sub_hz60_rk", "sw2_lmr_rk", "sub_ovb", "sub_s5_60"):
        st.pop(_sk, None)

    del reg, reg_df, sw2_lut, sub_lut, sw2_idx, sub1_c, sub2_c
    gc.collect()
    print(f"[Part1 D2] Done 115 factors in {time.time()-t0:.1f}s | total={len(collector.registry)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=["slice", "cache_selected"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    cutoff = args.cutoff.strip() or None
    ctx = load_grid_context(cutoff=cutoff)

    if args.mode == "slice":
        base = np.load(W2B_DIR / "w2b_eval_base.npz")
        u_dates = [str(d) for d in base["union_dates"]]
        if cutoff is not None:
            u_dates = [d for d in u_dates if d <= cutoff]
        ev_idxs = np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
        out_dir = Path(args.out_dir) if args.out_dir else TMP_SLICE_DIR
    else:
        ev_idxs = None
        out_dir = Path(args.out_dir)

    keep_names = None
    if args.keep_json:
        keep_names = set(json.load(open(args.keep_json, encoding="utf-8")))

    collector = FactorCollector(mode=args.mode, out_dir=out_dir, eval_ev_indices=ev_idxs, keep_names=keep_names)
    with DiskArrayStore(base_dir=W2B_DIR, max_ram_items=2) as st:
        _build_base_stock_panel(ctx, st)
        st._lru.clear()
        gc.collect()
        check_mem("w2b_part1_after_base")
        generate_domain1(ctx, st, collector)
        st._lru.clear()
        gc.collect()
        check_mem("w2b_part1_after_d1")
        st.pop("sw1_e", None)
        st.pop("sw3_e", None)
        st.pop("rk_rq", None)
        gc.collect()
        generate_domain2(ctx, st, collector)
        st._lru.clear()
        gc.collect()
        check_mem("w2b_part1_done")
    if args.mode == "slice" and cutoff is None:
        with open(W2B_DIR / "_part1_manifest.json", "w", encoding="utf-8") as f:
            json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
