#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""t1_e02_synonyms_5y.py — Blind Spot 1: E02 expanded synonyms + app-label fallback (5Y strict PIT)."""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w1 as cw  # noqa: E402

E02_Q10 = 0.0
E02_Q90 = 0.18644429296255208

_STYLE_NOISE_PLATES = frozenset({
    "其他", "ST板块", "ST摘帽", "超跌", "股权转让", "壳资源", "次新股",
    "次新股(核准制次新股)", "注册制次新股", "新股", "连板", "昨日涨停", "首板",
    "反包", "公告", "回购", "高送转", "分红", "除权", "复牌", "退市", "微盘",
    "业绩增长", "中报增长", "一季报增长", "三季报增长", "年报增长", "季报增长",
    "昨日连板", "昨日首板", "昨日反包", "沪股通", "深股通", "融资融券",
})

# Exact replica of s5_regime_engine._THEME_SYNONYMS (lines 81-100)
THEME_SYNONYMS_V1: dict[str, tuple[str, ...]] = {
    "芯片": ("芯片", "半导体", "集成电路", "晶圆", "光刻", "封测", "存储"),
    "半导体": ("半导体", "芯片", "集成电路", "晶圆", "光刻", "封测"),
    "机器人": ("机器人", "丝杠", "减速器", "伺服", "灵巧手", "传感器", "执行器", "电机"),
    "人工智能": ("人工智能", "算力", "大模型", "智能体", "服务器", "光模块", "AI"),
    "算力": ("算力", "服务器", "液冷", "光模块", "CPO", "数据中心", "交换机", "IDC"),
    "锂电池": ("锂电", "电池", "正极", "负极", "电解液", "隔膜", "锂矿", "碳酸锂"),
    "新能源": ("新能源", "锂电", "储能", "充电桩", "汽车电子", "电机电控"),
    "光伏": ("光伏", "硅料", "硅片", "电池片", "组件", "逆变器", "太阳能"),
    "汽车零部件": ("汽车", "汽配", "底盘", "转向", "制动", "热管理", "轮毂", "内饰"),
    "商业航天": ("航天", "卫星", "火箭", "遥感", "北斗", "宇航"),
    "低空经济": ("低空", "无人机", "通航", "飞行器", "eVTOL", "空管"),
    "军工": ("军工", "航空", "航天", "国防", "雷达", "导弹", "舰船", "航发"),
    "医药": ("医药", "制药", "生物", "医疗", "创新药", "原料药", "器械", "CXO"),
    "消费电子": ("消费电子", "声学", "光学", "模组", "终端", "散热", "连接器"),
    "智能电网": ("电网", "变压器", "开关", "特高压", "配网", "电表", "继电保护"),
    "化工": ("化工", "化学", "新材料", "树脂", "氟化工", "农药", "化肥", "聚氨酯"),
    "有色金属": ("有色", "铜", "铝", "稀土", "钨", "钼", "锡", "黄金", "锂"),
    "通信": ("通信", "光通信", "基站", "光纤", "光缆", "射频", "5G"),
}

# Expanded V2 synonym dictionary covering real KPL sub-plates (ordered specific-first!)
THEME_SYNONYMS_V2: dict[str, tuple[str, ...]] = {
    "光模块": ("光模块", "光通信", "光收发", "光组件", "光器件", "CPO", "光电子", "光纤", "光缆", "光芯片", "无源器件", "有源器件", "高速光"),
    "光通信": ("光通信", "光模块", "光收发", "光组件", "光器件", "CPO", "光电子", "光纤", "光缆", "光芯片", "高速光", "通信设备"),
    "CPO": ("CPO", "光模块", "光通信", "光收发", "光组件", "光器件", "光电子", "光芯片", "交换机"),
    "覆铜板": ("覆铜板", "CCL", "PCB", "印制电路板", "电子材料", "铜箔", "玻纤", "树脂", "基板"),
    "PCB": ("PCB", "印制电路", "电路板", "线路板", "覆铜板", "CCL", "载板", "FPC", "HDI", "铜箔", "电子元件"),
    "铜缆": ("铜缆", "高速连接", "连接器", "线缆", "线束", "电线电缆", "组件"),
    "连接器": ("连接器", "接插件", "铜缆", "高速连接", "线束", "端子", "互连"),
    "液冷": ("液冷", "温控", "散热", "热管理", "精密空调", "冷板", "服务器", "数据中心", "IDC", "制冷"),
    "服务器": ("服务器", "算力", "数据中心", "IDC", "机柜", "液冷", "交换机", "计算机", "云计算", "ICT"),
    "IDC": ("IDC", "数据中心", "云计算", "算力", "机柜", "托管", "服务器", "液冷", "网络设备"),
    "HBM": ("HBM", "存储", "DRAM", "NAND", "Flash", "内存", "半导体", "封测", "晶圆", "电子元器件", "集成电路"),
    "存储": ("存储", "DRAM", "NAND", "Flash", "内存", "固态硬盘", "SSD", "HBM", "半导体", "集成电路", "模组"),
    "光刻机": ("光刻", "半导体设备", "集成电路设备", "光学", "镜头", "精密仪器", "刻蚀", "薄膜", "清洗设备", "量测"),
    "光刻胶": ("光刻胶", "电子化学", "湿电子化学", "光引发剂", "半导体材料", "树脂", "专用化学", "微电子化学", "化工"),
    "半导体设备": ("半导体设备", "集成电路设备", "专用设备", "刻蚀", "薄膜", "光刻", "清洗", "测试机", "分选机", "封装设备", "晶圆"),
    "半导体材料": ("半导体材料", "硅片", "抛光", "CMP", "光刻胶", "特气", "电子气体", "溅射靶材", "靶材", "湿电子", "封装材料", "电子化学"),
    "人形机器人": ("机器人", "丝杠", "减速器", "谐波", "行星", "伺服", "灵巧手", "传感器", "执行器", "电机", "轴承", "关节", "自动化"),
    "丝杠": ("丝杠", "滚珠", "轴承", "精密传动", "齿轮", "减速器", "直线", "电机", "机器人", "汽车部件"),
    "减速器": ("减速器", "齿轮", "传动", "谐波", "精密", "轴承", "丝杠", "机器人", "自动化", "电机"),
    "灵巧手": ("灵巧手", "机器人", "执行器", "电机", "空心杯", "传感器", "减速器", "腱绳", "丝杠"),
    "机器人": ("机器人", "丝杠", "减速器", "谐波", "伺服", "灵巧手", "传感器", "执行器", "电机", "轴承", "自动化", "工业控制", "智能制造", "齿轮"),
    "固态电池": ("固态电池", "锂电", "电池", "电解质", "正极", "负极", "电解液", "隔膜", "锂矿", "碳酸锂", "储能", "硫化锂", "铝塑膜"),
    "钠电池": ("钠电", "钠离子", "电池", "正极", "负极", "电解液", "锂电", "储能"),
    "储能": ("储能", "电池", "锂电", "逆变器", "变流器", "PCS", "电网", "光伏", "热管理", "电源", "BMS", "电力"),
    "商业航天": ("航天", "卫星", "火箭", "遥感", "北斗", "导航", "宇航", "星载", "军工", "雷达", "航空", "通信"),
    "卫星": ("卫星", "北斗", "导航", "遥感", "航天", "通信", "射频", "天线", "雷达", "星载"),
    "低空经济": ("低空", "无人机", "通航", "飞行器", "eVTOL", "空管", "航空", "航电", "导航", "电机", "复合材料", "雷达", "碳纤维"),
    "无人机": ("无人机", "航空", "飞行器", "低空", "导航", "雷达", "光电", "航发", "复合材料", "军工"),
    "国产GPU": ("GPU", "芯片", "集成电路", "半导体", "显卡", "算力", "AI芯片", "处理器", "CPU", "SoC", "IP"),
    "AI应用": ("软件", "信息", "互联网", "云计算", "SaaS", "大模型", "人工智能", "AI", "数据", "数字化", "智能", "传媒", "营销", "广告", "游戏", "教育", "版权", "IT", "平台", "技术服务"),
    "端侧AI": ("智能终端", "芯片", "声学", "光学", "消费电子", "AI", "物联网", "IoT", "模组", "蓝牙", "SoC", "存储器", "耳机", "眼镜", "智能硬件"),
    "大模型": ("大模型", "人工智能", "AI", "软件", "算力", "云计算", "数据", "信息服务", "IT", "互联网", "智能"),
    "智能体": ("智能体", "AI", "人工智能", "软件", "SaaS", "云计算", "信息化", "数据", "IT", "数字化"),
    "算力": ("算力", "服务器", "液冷", "光模块", "光通信", "光收发", "CPO", "数据中心", "交换机", "IDC", "云计算", "网络设备", "通信设备", "PCB", "铜缆", "芯片", "电源", "散热", "温控", "机房", "光纤"),
    "人工智能": ("人工智能", "算力", "大模型", "智能体", "服务器", "光模块", "光通信", "AI", "软件", "算法", "数据", "云计算", "智能", "信息技术", "系统集成", "计算机"),
    "核聚变": ("核聚变", "核电", "超导", "磁体", "真空", "电源", "特种钢", "高温合金", "冷却", "堆内", "核能", "辐射", "电气"),
    "核电": ("核电", "核能", "核岛", "常规岛", "阀门", "泵", "管材", "电缆", "电站", "锅炉", "汽轮机", "电气", "发电", "电力", "特种钢", "仪表"),
    "风电": ("风电", "风机", "叶片", "塔筒", "海缆", "齿轮箱", "轴承", "铸件", "锻件", "法兰", "变流器", "主轴", "新能源", "发电", "电力"),
    "特高压": ("特高压", "变压器", "开关", "GIS", "换流阀", "绝缘子", "铁塔", "导线", "电线电缆", "电力设备", "继电保护", "电网", "输变电", "互感器"),
    "智能电网": ("电网", "变压器", "开关", "特高压", "配网", "电表", "继电保护", "输变电", "电线电缆", "电力设备", "自动化", "电气", "绝缘", "互感器", "电源"),
    "电源": ("电源", "UPS", "开关电源", "逆变器", "变流器", "充电机", "电力电子", "变压器", "电池", "配电"),
    "燃气轮机": ("燃气轮机", "燃机", "汽轮机", "透平", "叶片", "高温合金", "航发", "铸件", "锻件", "电站", "发电", "动力"),
    "黄金": ("黄金", "金矿", "金银", "贵金属", "白银", "矿产", "冶炼", "采矿", "有色", "珠宝", "饰品"),
    "稀土": ("稀土", "永磁", "钕铁硼", "磁材", "磁性材料", "氧化镨", "氧化钕", "钨", "有色", "矿产"),
    "有色金属": ("有色", "铜", "铝", "稀土", "钨", "钼", "锡", "黄金", "白银", "锂", "钴", "镍", "锌", "铅", "钛", "镁", "矿", "冶炼", "金属", "合金", "加工"),
    "铜": ("铜", "铜箔", "铜管", "铜板", "电解铜", "矿", "冶炼", "电缆", "有色", "加工"),
    "铝": ("铝", "电解铝", "氧化铝", "铝型材", "铝箔", "铝板", "有色", "合金"),
    "钨": ("钨", "硬质合金", "仲钨酸铵", "钨粉", "钼", "刀具", "矿", "有色"),
    "钼": ("钼", "钼铁", "钼精矿", "铜", "钨", "矿", "有色"),
    "创新药": ("创新药", "新药", "生物药", "单抗", "多肽", "制剂", "制药", "医药", "药物", "研发", "原料药", "疫苗", "血制品"),
    "CXO": ("CRO", "CDMO", "CMO", "CXO", "研发外包", "定制", "临床", "药物发现", "制药", "医药", "原料药", "中间体", "实验"),
    "医疗器械": ("器械", "耗材", "诊断", "IVD", "影像", "试剂", "设备", "监护", "超声", "内镜", "骨科", "注射", "医疗", "医用", "康复"),
    "医药": ("医药", "制药", "生物", "医疗", "创新药", "原料药", "器械", "CXO", "中药", "中成药", "化学药", "制剂", "药品", "诊断", "疫苗", "医用", "健康", "药店"),
    "水产品": ("水产", "海鲜", "对虾", "罗非鱼", "鱼", "虾", "蟹", "贝", "养殖", "渔业", "冷链", "冷冻", "海洋", "食品"),
    "食品饮料": ("食品", "饮料", "乳品", "牛奶", "调味", "烘焙", "零食", "休闲", "肉制品", "粮油", "酒", "水产", "餐饮", "保健品", "预制菜", "茶叶", "糖", "食用"),
    "家电": ("家电", "空调", "冰箱", "洗衣机", "厨电", "小家电", "吸尘器", "扫地机", "电视", "彩电", "照明", "电机", "压缩机", "电器", "家居", "卫浴", "净水"),
    "酿酒": ("酒", "白酒", "啤酒", "红酒", "葡萄酒", "黄酒", "酒精", "饮料"),
    "服装家纺": ("服装", "服饰", "纺织", "面料", "纱线", "印染", "羽绒", "鞋", "箱包", "家纺", "毛巾", "床上", "棉"),
    "零售": ("零售", "百货", "超市", "商超", "连锁", "电商", "免税", "贸易", "商品销售", "批发", "珠宝", "渠道", "商业"),
    "消费电子": ("消费电子", "声学", "光学", "模组", "终端", "散热", "连接器", "结构件", "精密件", "触控", "显示", "电池", "充电", "玻璃", "功能件", "马达", "FPC", "PCB", "电子元件"),
    "军工电子": ("军工", "雷达", "电子", "元器件", "连接器", "微波", "射频", "集成电路", "芯片", "通信", "惯导", "红外", "光电", "电源", "航电", "国防"),
    "雷达": ("雷达", "探测", "电子", "射频", "微波", "天线", "军工", "导航", "光电"),
    "航发": ("航空发动机", "航发", "叶片", "高温合金", "锻件", "铸件", "航空", "燃气轮机", "机匣", "轴承"),
    "军工": ("军工", "航空", "航天", "国防", "雷达", "导弹", "舰船", "航发", "军品", "防务", "兵器", "船舶", "无人机", "弹药", "光电", "惯导", "卫星", "电子对抗"),
    "量子": ("量子", "密码", "加密", "信息安全", "网络安全", "光通信", "通信", "测控", "科研仪器", "软件"),
    "密码": ("密码", "加密", "认证", "安全", "信创", "网络安全", "信息安全", "软件", "芯片"),
    "信创": ("信创", "国产软件", "操作系统", "数据库", "中间件", "ERP", "OA", "办公软件", "CPU", "服务器", "信息安全", "密码", "软件", "系统集成", "IT"),
    "鸿蒙": ("鸿蒙", "操作系统", "软件", "信息", "IT", "物联网", "开发", "外包", "系统集成", "智能终端", "华为"),
    "华为概念": ("华为", "通信", "ICT", "软件", "终端", "汽车", "芯片", "PCB", "连接器", "光模块", "服务器", "算力", "电子", "物联网", "显示"),
    "芯片": ("芯片", "半导体", "集成电路", "晶圆", "光刻", "封测", "存储", "处理器", "微电子", "电子元器件", "分立器件", "功率器件", "IGBT", "MOS", "射频", "传感器", "模拟", "FPGA", "SoC", "IP", "硅片", "靶材", "特气", "封装", "测试"),
    "半导体": ("半导体", "芯片", "集成电路", "晶圆", "光刻", "封测", "存储", "分立器件", "功率器件", "硅片", "电子元器件", "微电子", "封装", "测试", "刻蚀", "薄膜", "靶材"),
    "元器件": ("元器件", "电容", "电阻", "电感", "PCB", "电路板", "连接器", "传感器", "晶振", "继电器", "开关", "二极管", "三极管", "电子元件", "模组", "芯片", "半导体"),
    "面板": ("面板", "液晶", "LCD", "OLED", "AMOLED", "MiniLED", "显示", "偏光片", "玻璃基板", "背光", "驱动芯片", "光电"),
    "锂电池": ("锂电", "电池", "正极", "负极", "电解液", "隔膜", "锂矿", "碳酸锂", "氢氧化锂", "铜箔", "铝箔", "磷酸铁锂", "三元", "储能", "模组", "PACK", "BMS", "锂"),
    "新能源": ("新能源", "锂电", "电池", "储能", "充电桩", "汽车电子", "电机电控", "光伏", "风电", "氢能", "逆变器", "电力"),
    "光伏": ("光伏", "硅料", "多晶硅", "硅片", "电池片", "组件", "逆变器", "太阳能", "胶膜", "EVA", "POE", "玻璃", "支架", "焊带", "银浆", "背板", "电站", "发电"),
    "汽车零部件": ("汽车", "汽配", "底盘", "转向", "制动", "热管理", "轮毂", "内饰", "外饰", "座椅", "车灯", "变速器", "发动机", "电机", "电控", "车身", "冲压", "压铸", "减震", "密封", "管路", "线束", "轴承", "齿轮", "轮胎", "玻璃", "新能源车", "乘用车", "商用车"),
    "汽车类": ("汽车", "整车", "乘用车", "商用车", "客车", "卡车", "摩托", "汽配", "零部件", "车灯", "底盘", "发动机"),
    "新能源汽车": ("新能源车", "新能源汽车", "电动车", "汽车", "锂电", "电池", "电机", "电控", "充电", "热管理", "底盘", "线束", "压铸"),
    "智能驾驶": ("智驾", "自动驾驶", "ADAS", "雷达", "毫米波", "激光雷达", "摄像头", "车载", "汽车电子", "线控", "制动", "转向", "导航", "高精地图", "域控", "芯片", "车联网"),
    "化工": ("化工", "化学", "新材料", "树脂", "氟化工", "农药", "化肥", "聚氨酯", "涂料", "染料", "颜料", "助剂", "溶剂", "硅", "钛白粉", "氯碱", "MDI", "PVC", "PTA", "橡胶", "塑料", "纤维", "膜", "添加剂", "精细化", "磷化工", "煤化工", "氨纶", "石化", "炼化", "材料"),
    "通信": ("通信", "光通信", "光模块", "光收发", "光组件", "基站", "光纤", "光缆", "射频", "5G", "网络设备", "交换机", "路由器", "天线", "专网", "电信", "无线", "微波", "物联网", "宽带"),
    "5G": ("5G", "通信", "基站", "射频", "天线", "光纤", "光缆", "光模块", "网络设备", "滤波器", "PCB"),
    "数字经济": ("软件", "信息", "数据", "云计算", "IT", "系统集成", "数字化", "互联网", "电子政务", "通信", "网络", "安全", "人工智能", "物联网", "大数据", "区块链", "平台"),
    "国产软件": ("软件", "系统集成", "IT", "信息", "SaaS", "ERP", "数据库", "操作系统", "云计算", "数字化", "技术服务"),
    "文化传媒": ("传媒", "影视", "广告", "营销", "出版", "图书", "游戏", "动漫", "版权", "数字阅读", "综艺", "电影", "电视", "广播", "互联网", "媒体", "文化", "内容", "IP", "广告代理"),
    "游戏": ("游戏", "手游", "网游", "端游", "页游", "互动娱乐", "电竞", "出版", "传媒", "IP"),
    "电力": ("电力", "发电", "火电", "水电", "核电", "风电", "光伏", "售电", "供电", "热电", "供热", "电能", "电量", "电站", "电费", "绿电"),
    "绿色电力": ("发电", "电力", "风电", "光伏", "水电", "新能源", "绿电", "售电", "电站"),
    "房地产": ("房地产", "地产", "商品房", "住宅", "物业", "租赁", "园区", "开发", "建筑", "装修", "土建", "工程"),
    "地产链": ("房地产", "地产", "建筑", "装修", "装饰", "建材", "水泥", "玻璃", "瓷砖", "卫浴", "涂料", "管材", "家居", "家具", "定制", "家电", "物业", "设计", "工程", "园林", "防水"),
    "基础建设": ("工程", "施工", "建筑", "基建", "路桥", "铁路", "公路", "市政", "水利", "水泥", "钢结构", "设计", "勘察", "爆破", "民爆", "机械", "混凝土", "管材"),
    "农业": ("农业", "种子", "种业", "种植", "水稻", "玉米", "小麦", "粮食", "养殖", "生猪", "鸡", "禽", "饲料", "兽药", "疫苗", "农化", "农药", "化肥", "农机", "水产", "糖", "农产品", "果蔬", "林业"),
    "石油石化": ("石油", "原油", "天然气", "石化", "炼化", "成品油", "汽油", "柴油", "油服", "钻井", "油气", "烯烃", "芳烃", "润滑油", "沥青", "燃气", "油田"),
    "天然气": ("天然气", "燃气", "液化气", "LNG", "管道", "城市燃气", "油气", "供气", "煤层气"),
    "煤炭": ("煤炭", "原煤", "动力煤", "焦煤", "焦炭", "煤化工", "洗精煤", "采煤", "矿"),
    "氢能源": ("氢", "燃料电池", "电解槽", "储氢", "加氢", "空压机", "膜电极", "双极板", "气体", "能源"),
    "环保": ("环保", "污水", "水处理", "垃圾", "固废", "危废", "大气", "脱硫", "脱硝", "监测", "环境", "再生", "回收", "资源化", "环卫", "节能", "生态"),
    "航运": ("航运", "海运", "港口", "集装箱", "干散货", "油运", "船舶", "造船", "物流", "货运", "码", "运输"),
    "物流": ("物流", "快递", "仓储", "货运", "供应链", "冷链", "运输", "装卸", "港口", "配送"),
    "钢铁": ("钢", "铁", "螺纹", "板材", "特钢", "合金钢", "管材", "线材", "不锈钢", "冶炼", "铁矿", "轧材"),
    "旅游": ("旅游", "景区", "酒店", "餐饮", "门票", "客运", "索道", "旅行社", "演艺", "免税", "航空", "客房"),
    "教育": ("教育", "培训", "学校", "教学", "教材", "图书", "课程", "留学", "职业教育", "软件", "出版"),
    "证券": ("证券", "经纪", "投行", "自营", "资管", "财富管理", "信用", "金融", "券商"),
    "金融概念": ("金融", "银行", "证券", "保险", "信托", "期货", "租赁", "支付", "软件", "IT", "征信", "金融科技", "担保", "小贷"),
    "互联网金融": ("金融", "软件", "支付", "券商", "证券", "征信", "信息服务", "IT", "互联网", "数据"),
    "脑机接口": ("脑机", "神经", "医疗器械", "康复", "电生理", "传感器", "电极", "芯片", "信号", "医疗", "软件"),
    "充电桩": ("充电", "充电桩", "换电", "电源", "模块", "电缆", "线缆", "配电", "新能源", "储能"),
    "病毒防治": ("病毒", "疫苗", "抗感染", "诊断", "检测", "试剂", "制药", "医药", "中药", "原料药", "防护", "医疗", "口罩", "手套", "消毒"),
    "医美": ("医美", "玻尿酸", "美容", "护肤", "化妆品", "医疗器械", "皮肤", "整形", "原料", "胶原"),
    "轨道交通": ("轨道", "高铁", "铁路", "地铁", "机车", "车辆", "信号", "制动", "轨交", "桥梁", "扣件"),
    "包装印刷": ("包装", "印刷", "纸箱", "纸板", "纸", "塑料", "铝罐", "金属罐", "标签", "彩印", "容器", "瓶"),
    "装饰家具": ("家具", "家居", "装修", "装饰", "橱柜", "衣柜", "木门", "地板", "卫浴", "板材", "软体"),
    "海洋经济": ("海洋", "水产", "海工", "海运", "港口", "船舶", "造船", "渔业", "海风", "海上风电", "海缆", "养殖", "海水"),
}

# Generic application labels (not concrete product descriptions) that trigger prior is_prod==1 fallback
APP_LABEL_RX = re.compile(
    r"^(?:其他|其他业务|其他\(补充\)|其他产品|主营业务|主营产品|商品销售|贸易|销售|"
    r"消费电子|汽车电子|通信|通信行业|工业控制|工业|新能源|信息技术|电子行业|医药行业|"
    r"制造业|化工行业|国防军工|下游应用|应用领域|终端产品|智能终端|一般贸易|境内|境外|"
    r".*(?:行业|领域|应用|市场|客户|终端|业务|服务|补充|分部|地区|抵销))$",
)


def norm_plate(p: str) -> str:
    return str(p or "").split("(")[0].strip()


def get_plate_keywords(plate: str, ver: str) -> tuple[str, ...]:
    p = norm_plate(plate)
    if not p:
        return ()
    syns_map = THEME_SYNONYMS_V1 if ver == "v1" else THEME_SYNONYMS_V2
    if p in syns_map:
        return syns_map[p]
    for k, syns in syns_map.items():
        if k in p:
            return syns
    stem = re.sub(r"(概念|板块|产业链|主题|题材|类)$", "", p).strip()
    if len(stem) >= 2 and stem != p:
        return (p, stem)
    return (p,)


def load_kpl_history() -> tuple[list[str], dict[str, list[tuple[str, str]]]]:
    kpl: dict[str, list[tuple[str, str]]] = {}
    with open(cw.KPL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            dt = str(rec.get("date", ""))[:10]
            if not dt or dt < "2020-01-01":
                continue
            items: list[tuple[str, str]] = []
            seen: set[tuple[str, str]] = set()
            for pl in rec.get("plates", []):
                pn = norm_plate(str(pl.get("plate", "")))
                if not pn or pn in _STYLE_NOISE_PLATES or len(pn) < 2:
                    continue
                for st in pl.get("stocks", []):
                    c6 = str(st[0] if isinstance(st, (list, tuple)) else st).strip()[:6].zfill(6)
                    if c6 and (c6, pn) not in seen:
                        seen.add((c6, pn))
                        items.append((c6, pn))
            if items:
                kpl[dt] = items
    all_dts = sorted(kpl.keys())
    return all_dts, kpl


def build_stock_kpl_events(kpl: dict[str, list[tuple[str, str]]]) -> dict[str, list[tuple[int, str]]]:
    import datetime as dt_mod
    epoch = dt_mod.date(1970, 1, 1).toordinal()
    evs: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for dt_s, items in kpl.items():
        d_ord = dt_mod.date.fromisoformat(dt_s).toordinal() - epoch
        for c6, pn in items:
            evs[c6].append((d_ord, pn))
    for c6 in evs:
        evs[c6].sort()
    return evs


def get_primary_plate_pit(c6: str, sig_date: str, kpl_evs: dict[str, list[tuple[int, str]]], fallback_plate: str = "") -> tuple[str, int, float]:
    """Exact replica of s5_regime_engine._compute_kpl_prim_and_tape 180-cal-day primary plate."""
    import datetime as dt_mod
    epoch = dt_mod.date(1970, 1, 1).toordinal()
    u_sd = dt_mod.date.fromisoformat(sig_date).toordinal() - epoch
    evs = kpl_evs.get(c6, [])
    # Keep strictly <= sig_date (note in s5_regime_engine: u_t is buy_date ~ u_sd + 1, window >= u_t - 180)
    # To avoid off-by-one, use u_sd - 179 .. u_sd
    lo_u = u_sd - 180
    c180: dict[str, int] = defaultdict(int)
    sd_plates: list[str] = []
    last_p = ""
    tot = 0
    for u, pn in evs:
        if u > u_sd:
            break
        if u < lo_u:
            continue
        c180[pn] += 1
        tot += 1
        last_p = pn
        if u == u_sd:
            sd_plates.append(pn)
    if not tot:
        fp = norm_plate(fallback_plate)
        if fp and fp not in _STYLE_NOISE_PLATES:
            return fp, 0, 0.0
        return "", 0, 0.0
    best_p = max(sd_plates, key=lambda p: c180[p]) if sd_plates else last_p
    return best_p, c180[best_p], c180[best_p] / max(tot, 1)


def is_app_label_only(df_rep: pd.DataFrame) -> bool:
    if df_rep.empty:
        return True
    valid = df_rep[~df_rep["item_name"].astype(str).str.contains("其他|抵销|内部", na=False)]
    if valid.empty:
        return True
    n_app = sum(1 for nm in valid["item_name"].astype(str) if APP_LABEL_RX.search(nm.strip()))
    return (n_app / len(valid)) >= 0.80


def load_cb_for_codes(codes: set[str]) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    cb = pq.read_table(
        cw.CB_PQ,
        columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct", "mainop_type"],
        filters=[("code", "in", sorted(codes))],
    ).to_pandas()
    cb["code"] = cb["code"].astype(str).str.zfill(6)
    cb["pdate"] = cb["pit_avail_date"].astype(str).str[:10]
    cb["rdate"] = cb["report_date"].astype(str).str[:10]
    mp = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & cb["item_name"].notna()].copy()
    mp["is_prod"] = (mp["mainop_type"].astype(str) == "2").astype(np.int8)
    mp_by_c = {c: g.sort_values(["pdate", "rdate"]) for c, g in mp.groupby("code")}
    irm = cb[(cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT") & cb["item_name"].notna()].copy()
    ir_by_c = {c: list(zip(g["pdate"], g["item_name"].astype(str))) for c, g in irm.groupby("code")}
    return mp_by_c, ir_by_c


def score_e02(
    c6: str,
    sig_date: str,
    plate: str,
    mp_by_c: dict[str, pd.DataFrame],
    ver: str,
    use_app_fallback: bool,
) -> tuple[float, bool, str, str]:
    """Return (mainop_match_rev_pct, used_fallback, matched_item, report_date_used)."""
    if not plate:
        return 0.0, False, "", ""
    grp = mp_by_c.get(c6)
    if grp is None or grp.empty:
        return 0.0, False, "", ""
    sub = grp[grp["pdate"] <= sig_date]
    if sub.empty:
        return 0.0, False, "", ""
    max_p = sub["pdate"].max()
    g2 = sub[sub["pdate"] == max_p]
    rdate_latest = g2["rdate"].max()
    g3 = g2[g2["rdate"] == rdate_latest]
    if (g3["is_prod"] == 1).any():
        g3 = g3[g3["is_prod"] == 1]

    kws = get_plate_keywords(plate, ver)
    best_pct, best_nm = 0.0, ""
    for r in g3.itertuples(index=False):
        nm = str(r.item_name)
        pct = float(r.revenue_pct) if pd.notna(r.revenue_pct) else 0.0
        if any(kw in nm for kw in kws):
            if pct >= best_pct:
                best_pct, best_nm = pct, nm

    used_fb = False
    rdate_used = rdate_latest
    # Fallback to prior is_prod==1 report if latest report only has application labels (or no match & app-label-only)
    if use_app_fallback and best_pct == 0.0 and is_app_label_only(g3):
        prod_prior = sub[(sub["is_prod"] == 1) & (sub["rdate"] < rdate_latest)]
        if not prod_prior.empty:
            for rd_prev in sorted(prod_prior["rdate"].unique(), reverse=True)[:3]:
                gp = prod_prior[prod_prior["rdate"] == rd_prev]
                if is_app_label_only(gp):
                    continue
                bp2, bn2 = 0.0, ""
                for r in gp.itertuples(index=False):
                    nm = str(r.item_name)
                    pct = float(r.revenue_pct) if pd.notna(r.revenue_pct) else 0.0
                    if any(kw in nm for kw in kws):
                        if pct >= bp2:
                            bp2, bn2 = pct, nm
                used_fb = True
                rdate_used = rd_prev
                if bp2 > 0:
                    best_pct, best_nm = bp2, bn2
                break
    return float(min(1.0, max(0.0, best_pct))), used_fb, best_nm, rdate_used


def main() -> None:
    ssot = cw.load_ssot()
    hs300 = ssot["hs300_map"]
    mkt_amt_t = ssot["mkt_amt_t"]
    all_s = pd.concat([ssot["v2_s62"], ssot["v3_s62"], ssot["t2_m3_s62"]], ignore_index=True)
    all_s["code6"] = all_s["code6"].astype(str).str.zfill(6)
    all_s["sig_date"] = all_s["sig_date"].astype(str).str[:10]
    all_s["buy_date"] = all_s["buy_date"].astype(str).str[:10]
    print(f"Loaded SSOT S6.2 signals: {len(all_s)}")

    # Also load w3 df_l4 full 5Y candidate pool for real NO_PROMOTE replay
    w3_pkl = cw.SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl"
    with open(w3_pkl, "rb") as f:
        w3 = pickle.load(f)
    df_l4 = w3["df_l4"].copy()
    df_l4["code6"] = df_l4["code6"].astype(str).str.zfill(6)
    df_l4["sig_date"] = df_l4["sig_date"].astype(str).str[:10]
    df_l4["buy_date"] = df_l4["buy_date"].astype(str).str[:10]
    print(f"Loaded w3 df_l4 pool: {len(df_l4)} rows")

    print("Loading KPL 5Y plates...")
    _, kpl = load_kpl_history()
    kpl_evs = build_stock_kpl_events(kpl)
    all_codes = set(all_s["code6"]) | set(df_l4["code6"])
    print(f"Loading CB parquet for {len(all_codes)} unique codes...")
    mp_by_c, _ = load_cb_for_codes(all_codes)

    # 1. Score all 839 S6.2 signals
    rows_839 = []
    for r in all_s.itertuples(index=False):
        c6, sd = r.code6, r.sig_date
        fb_p = "" if pd.isna(getattr(r, "plate", None)) else str(getattr(r, "plate", ""))
        prim_p, cnt180, foc180 = get_primary_plate_pit(c6, sd, kpl_evs, fallback_plate=fb_p)
        v1, _, m1, rd1 = score_e02(c6, sd, prim_p, mp_by_c, "v1", False)
        v2s, _, m2s, _ = score_e02(c6, sd, prim_p, mp_by_c, "v2", False)
        v2f, ufb, m2f, rdf = score_e02(c6, sd, prim_p, mp_by_c, "v2", True)
        rows_839.append({
            "buy_date": r.buy_date,
            "exit_date": str(r.exit_date)[:10],
            "sig_date": sd,
            "window": cw.assign_window(r.buy_date),
            "code6": c6,
            "name": str(r.name),
            "strategy": str(r.strategy),
            "score": float(r.score) if pd.notna(r.score) else np.nan,
            "net_ret": float(r.net_ret),
            "kpl_primary_plate": prim_p,
            "kpl_cnt_180d": cnt180,
            "e02_v1": round(v1, 4),
            "e02_v2_syn": round(v2s, 4),
            "e02_v2_fb": round(v2f, 4),
            "used_fallback": int(ufb),
            "chg_0_to_pos_syn": int((v1 == 0.0) and (v2s > 0.0)),
            "chg_0_to_pos_fb": int((v1 == 0.0) and (v2f > 0.0)),
            "chg_any_fb": int(abs(v2f - v1) > 1e-4),
            "matched_v1": m1,
            "matched_v2_fb": m2f,
            "rdate_latest": rd1,
            "rdate_used_fb": rdf,
        })
    df839 = pd.DataFrame(rows_839)
    df839.to_csv(cw.OUT_DIR / "t1_e02_839_signals.csv", index=False)

    print("\n=== 839 S6.2 SIGNALS COVERAGE SHIFT ===")
    print(f"Total: {len(df839)} | Has KPL prim plate: {(df839['kpl_primary_plate']!='').sum()}")
    print(f"v1 >0: {(df839['e02_v1']>0).sum()} ({(df839['e02_v1']>0).mean()*100:.1f}%)")
    print(f"v2_syn >0: {(df839['e02_v2_syn']>0).sum()} ({(df839['e02_v2_syn']>0).mean()*100:.1f}%) | 0->pos: {df839['chg_0_to_pos_syn'].sum()}")
    print(f"v2_fb  >0: {(df839['e02_v2_fb']>0).sum()} ({(df839['e02_v2_fb']>0).mean()*100:.1f}%) | 0->pos: {df839['chg_0_to_pos_fb'].sum()} | fallback_triggered: {df839['used_fallback'].sum()} | any_chg: {df839['chg_any_fb'].sum()}")
    print("\n300308 check:")
    print(df839[df839["code6"] == "300308"][["buy_date", "code6", "name", "strategy", "kpl_primary_plate", "e02_v1", "e02_v2_fb", "matched_v2_fb"]].to_string(index=False))
    print("\nBy strategy 0->pos shifts:")
    print(df839.groupby("strategy").agg(
        n=("code6", "count"),
        v1_pos=("e02_v1", lambda s: (s > 0).sum()),
        v2_syn_pos=("e02_v2_syn", lambda s: (s > 0).sum()),
        v2_fb_pos=("e02_v2_fb", lambda s: (s > 0).sum()),
        chg_0_pos_syn=("chg_0_to_pos_syn", "sum"),
        chg_0_pos_fb=("chg_0_to_pos_fb", "sum"),
    ).to_string())

    # 2. Split evaluation across all key strategies & thresholds
    split_rows = []
    target_strats = ["ALL_839", "20cm_l4_v11", "1to2", "2to3", "3to4", "4to5", "high", "20cm_l2_inst", "20cm_l1_lowopen", "Abn_1s"]
    for st in target_strats:
        sub = df839 if st == "ALL_839" else df839[df839["strategy"] == st]
        if sub.empty:
            continue
        for ver_col in ("e02_v1", "e02_v2_fb"):
            for thr_nm, mask_hi in [
                ("gt0", sub[ver_col] > 0.0),
                ("ge0186", sub[ver_col] >= 0.186),
                ("ge050", sub[ver_col] >= 0.50),
            ]:
                for side_nm, m in [("HIGH", mask_hi), ("LOW", ~mask_hi)]:
                    grp = sub[m]
                    for wn, lo, hi in cw.WINDOWS:
                        met = cw.calc_d15_metrics(grp, hs300, win_lo=lo, win_hi=hi)
                        split_rows.append({
                            "strategy": st, "ver": ver_col, "cut": thr_nm, "side": side_nm, "window": wn, **met,
                        })
        # Also specifically examine the newly flipped 0 -> >0 subset!
        flipped = sub[sub["chg_0_to_pos_fb"] == 1]
        for wn, lo, hi in cw.WINDOWS:
            met = cw.calc_d15_metrics(flipped, hs300, win_lo=lo, win_hi=hi)
            split_rows.append({"strategy": st, "ver": "FLIP_0_TO_POS", "cut": "0->pos", "side": "NEW_HIT", "window": wn, **met})

    df_splits = pd.DataFrame(split_rows)
    df_splits.to_csv(cw.OUT_DIR / "t1_e02_strategy_splits.csv", index=False)

    print("\n=== 20cm_l4_v11 (183 SSOT) E02 V1 vs V2_FB SPLITS (All5Y / Dev1 / Dev2 / OOS) ===")
    l4s = df_splits[(df_splits["strategy"] == "20cm_l4_v11") & (df_splits["cut"].isin(["gt0", "ge0186", "ge050", "0->pos"]))]
    print(l4s[["ver", "cut", "side", "window", "n", "wr_pct", "mean_pct", "med_pct", "ew_dt_mean_pct", "ss_comp_pct", "ss_mdd_pct", "ss_excess_hs300_pct"]].to_string(index=False))

    # 3. Full replay of S5 E02 penalty on w3 df_l4 (2,329 rows) — comparing NO_E02, OLD_E02_V1, NEW_E02_V2_SYN, NEW_E02_V2_FB
    # Check exact gate mask & base_score (score before s5_delta_e02)
    l4 = df_l4.copy()
    e02_v1_arr, e02_v2s_arr, e02_v2f_arr, p_arr, fb_arr = [], [], [], [], []
    for r in l4.itertuples(index=False):
        c6, sd = r.code6, r.sig_date
        fb_p = "" if pd.isna(getattr(r, "plate", None)) else str(getattr(r, "plate", ""))
        prim_p, _, _ = get_primary_plate_pit(c6, sd, kpl_evs, fallback_plate=fb_p)
        v1, _, _, _ = score_e02(c6, sd, prim_p, mp_by_c, "v1", False)
        v2s, _, _, _ = score_e02(c6, sd, prim_p, mp_by_c, "v2", False)
        v2f, ufb, _, _ = score_e02(c6, sd, prim_p, mp_by_c, "v2", True)
        p_arr.append(prim_p)
        e02_v1_arr.append(v1)
        e02_v2s_arr.append(v2s)
        e02_v2f_arr.append(v2f)
        fb_arr.append(int(ufb))

    l4["prim_plate_w1"] = p_arr
    l4["e02_v1_w1"] = e02_v1_arr
    l4["e02_v2_syn_w1"] = e02_v2s_arr
    l4["e02_v2_fb_w1"] = e02_v2f_arr
    l4["used_fb_w1"] = fb_arr
    # Also check correlation between stored s5_e02_val and our replicated e02_v1_w1
    l4["s5_e02_stored"] = pd.to_numeric(l4["s5_e02_val"], errors="coerce").fillna(0.0)
    l4["s5_delta_stored"] = pd.to_numeric(l4["s5_delta_e02"], errors="coerce").fillna(0.0)
    l4["base_sc_pre_e02"] = pd.to_numeric(l4["score"], errors="coerce") - l4["s5_delta_stored"]
    # Compare stored vs replicated V1
    print(f"\nParity check on w3 df_l4 (n={len(l4)}): stored>0={(l4['s5_e02_stored']>0).sum()} vs w1_v1>0={(l4['e02_v1_w1']>0).sum()} | w1_v2_syn>0={(l4['e02_v2_syn_w1']>0).sum()} | w1_v2_fb>0={(l4['e02_v2_fb_w1']>0).sum()} | fb_used={sum(fb_arr)}")

    # Compute w15 turnover weight exactly per s5_regime_engine.get_s5_turnover_regime
    def w15_fn(sd: str) -> float:
        amt = float(mkt_amt_t.get(sd, 0.0))
        if amt < 1.3:
            return 0.0
        if amt < 1.7:
            return 0.5
        if amt < 2.0:
            return 1.0
        return 1.5

    l4["w15"] = l4["sig_date"].map(w15_fn)
    # Non-E02 hard gates in w3 df_l4:
    non_e02_cols = [c for c in ["gate_f061", "gate_halt16", "gate_sw2", "gate_ice3", "gate_ov", "gate_b2", "gate_a1", "gate_a2", "gate_halt10", "gate_a3", "gate_a4", "gate_tox", "gate_open"] if c in l4.columns]
    # Check dtype/meaning of gate cols
    gmask = pd.Series(True, index=l4.index)
    for c in non_e02_cols:
        gmask &= l4[c].fillna(False).astype(bool)
    pool_g = l4[gmask & (l4["base_sc_pre_e02"] >= 70.0)].copy()
    print(f"w3 df_l4 passing all non-E02 gates & base_sc>=70: {len(pool_g)} rows across {pool_g['buy_date'].nunique()} days")

    # Rank-1 per day strictly BEFORE E02 (NO_PROMOTE)
    r1 = pool_g.sort_values(["buy_date", "base_sc_pre_e02", "tie_amt_bps", "code6"], ascending=[True, False, False, True]).drop_duplicates("buy_date").copy()
    # Apply each E02 variant with strict NO_PROMOTE (s5_sc >= 70.0)
    def calc_delta(vals: pd.Series, w15: pd.Series) -> pd.Series:
        s_pos = ((vals - E02_Q10) / (E02_Q90 - E02_Q10)).clip(0.0, 1.0)
        return -8.0 * s_pos * w15

    r1["d_none"] = 0.0
    r1["d_stored"] = r1["s5_delta_stored"]
    r1["d_v1"] = calc_delta(r1["e02_v1_w1"], r1["w15"])
    r1["d_v2_syn"] = calc_delta(r1["e02_v2_syn_w1"], r1["w15"])
    r1["d_v2_fb"] = calc_delta(r1["e02_v2_fb_w1"], r1["w15"])
    # Also test exact flipped sign (bonus +8 to pure-play v2_fb, wait just compare penalty vs no-penalty first, and check pure-play > 0.186!)
    r1["pass_none"] = True
    r1["pass_stored"] = (r1["base_sc_pre_e02"] + r1["d_stored"]) >= 70.0
    r1["pass_v1"] = (r1["base_sc_pre_e02"] + r1["d_v1"]) >= 70.0
    r1["pass_v2_syn"] = (r1["base_sc_pre_e02"] + r1["d_v2_syn"]) >= 70.0
    r1["pass_v2_fb"] = (r1["base_sc_pre_e02"] + r1["d_v2_fb"]) >= 70.0
    # Also check: what if E02 were only applied in S5 live window (2025+) vs all 5Y
    r1["pass_v1_25p"] = np.where(r1["buy_date"] >= "2025-01-01", r1["pass_v1"], True)
    r1["pass_v2fb_25p"] = np.where(r1["buy_date"] >= "2025-01-01", r1["pass_v2_fb"], True)
    r1["pass_stored_25p"] = np.where(r1["buy_date"] >= "2025-01-01", r1["pass_stored"], True)

    replay_rows = []
    for nm, pcol in [
        ("NO_E02", "pass_none"),
        ("STORED_V1_ALL5Y", "pass_stored"),
        ("W1_V1_ALL5Y", "pass_v1"),
        ("W1_V2_SYN_ALL5Y", "pass_v2_syn"),
        ("W1_V2_FB_ALL5Y", "pass_v2_fb"),
        ("STORED_V1_2025p", "pass_stored_25p"),
        ("W1_V2_FB_2025p", "pass_v2fb_25p"),
    ]:
        kept = r1[r1[pcol]].copy()
        for wn, lo, hi in cw.WINDOWS:
            m = cw.calc_d15_metrics(kept, hs300, score_col="base_sc_pre_e02", win_lo=lo, win_hi=hi)
            replay_rows.append({"variant": nm, "window": wn, **m})
    df_rep = pd.DataFrame(replay_rows)
    df_rep.to_csv(cw.OUT_DIR / "t1_e02_l4_replay_d15.csv", index=False)

    print("\n=== w3 df_l4 RANK-1 NO_PROMOTE REPLAY ===")
    print(df_rep[["variant", "window", "n", "wr_pct", "mean_pct", "med_pct", "ss_comp_pct", "ss_mdd_pct", "ss_excess_hs300_pct"]].to_string(index=False))

    # Show exact trades blocked by V2_FB that passed V1 (and vice versa)
    newly_blk = r1[r1["pass_v1"] & (~r1["pass_v2_fb"])].copy()
    newly_res = r1[(~r1["pass_v1"]) & r1["pass_v2_fb"]].copy()
    newly_blk[["buy_date", "code6", "name", "prim_plate_w1", "base_sc_pre_e02", "w15", "e02_v1_w1", "e02_v2_fb_w1", "d_v2_fb", "net_ret"]].to_csv(cw.OUT_DIR / "t1_e02_l4_newly_blocked_by_v2fb.csv", index=False)
    print(f"\nNewly BLOCKED by V2_FB vs V1: {len(newly_blk)} trades | mean={newly_blk['net_ret'].mean()*100 if len(newly_blk) else 0:.2f}%")
    if len(newly_blk):
        print(newly_blk[["buy_date", "code6", "name", "prim_plate_w1", "base_sc_pre_e02", "e02_v1_w1", "e02_v2_fb_w1", "d_v2_fb", "net_ret"]].to_string(index=False))
    print(f"Newly RESCUED by V2_FB vs V1: {len(newly_res)} trades")

    # Also show 0->pos in r1 (even if not killed, did penalty change?)
    r1_pos = r1[(r1["e02_v1_w1"] == 0) & (r1["e02_v2_fb_w1"] > 0)]
    print(f"\nr1 Rank-1 (n={len(r1)}) flipped 0->pos by V2_FB: {len(r1_pos)} | mean={r1_pos['net_ret'].mean()*100 if len(r1_pos) else 0:.2f}% | WR={(r1_pos['net_ret']>0).mean()*100 if len(r1_pos) else 0:.1f}%")
    r1_pos_old = r1[r1["e02_v1_w1"] > 0]
    r1_zero_both = r1[(r1["e02_v1_w1"] == 0) & (r1["e02_v2_fb_w1"] == 0)]
    print(f"r1 old v1>0: n={len(r1_pos_old)} mean={r1_pos_old['net_ret'].mean()*100:.2f}% WR={(r1_pos_old['net_ret']>0).mean()*100:.1f}%")
    print(f"r1 zero in both: n={len(r1_zero_both)} mean={r1_zero_both['net_ret'].mean()*100:.2f}% WR={(r1_zero_both['net_ret']>0).mean()*100:.1f}%")

    # Also inspect r1 in Dev1/Dev2/OOS by v2_fb >0 vs ==0
    print("\nr1 (unfiltered Rank-1) V2_FB >0 vs ==0 by window:")
    for wn, lo, hi in cw.WINDOWS:
        sub_w = r1[(r1["buy_date"] >= lo) & (r1["buy_date"] <= hi)]
        for nm_g, mk in [("V2_FB==0", sub_w["e02_v2_fb_w1"] == 0), ("V2_FB>0", sub_w["e02_v2_fb_w1"] > 0), ("V2_FB>=0.186", sub_w["e02_v2_fb_w1"] >= 0.186), ("V2_FB>=0.50", sub_w["e02_v2_fb_w1"] >= 0.50), ("FLIP_0->pos", (sub_w["e02_v1_w1"] == 0) & (sub_w["e02_v2_fb_w1"] > 0))]:
            g = sub_w[mk]
            if len(g):
                print(f"  {wn:5s} {nm_g:12s}: n={len(g):3d} WR={(g['net_ret']>0).mean()*100:5.1f}% mean={g['net_ret'].mean()*100:+6.2f}% med={g['net_ret'].median()*100:+6.2f}%")


if __name__ == "__main__":
    main()
