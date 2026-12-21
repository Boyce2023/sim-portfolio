#!/opt/homebrew/bin/python3.13
"""Specs, HTML parser, 212-sector/microcap filter, and 5-col Feishu row builder."""
import json, re, subprocess
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ART_DIR = Path("/Users/huaichuaibeimeng/.gemini/antigravity/brain/00d76fd3-465e-4bbc-84c0-4480209999b4")
L3_PATH = REPO / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
DRV_PATH = REPO / "sim-portfolio/data/mainline_master/stock_microcap_vs_sector_driver_latest.parquet"
THM_PATH = REPO / "sim-portfolio/data/local_stock_theme_master.csv"
KB_PATH = REPO / "sim-portfolio/data/stock_subsector_kb.json"
BSE_PFX = ("920", "83", "87", "88", "43")

SPECS = [
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcnSVoirS59EKJBTXQGUln7Rc", "丝杠与执行器", "丝杠与执行器", "robot", [("robotics_parts_tables.html", ["DATA.丝杠"], "r7a"), ("actuator_assembly_final.html", ["CORE", "EXTRA"], "r8")]),
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcn983q4RIrXupnCNAac51Vje", "减速器与轴承", "减速器与轴承", "robot", [("reducer_bearing_final.html", ["DATA.减速器终版", "DATA.轴承终版"], "r7b")]),
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcngZkuzsoizyjglL5NMtiwSg", "灵巧手与腱绳", "灵巧手与腱绳", "robot", [("dexterous_hand_final.html", ["CORE", "EXTRA"], "r8")]),
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcnx6yCyZ1RivWRpAjzodD2Pd", "电机与绕线设备", "电机与绕线设备", "robot", [("motor_winding_final.html", ["CORE"], "r8")]),
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcnoiRIznmOKMjEwrG8dixnPg", "电子皮肤与传感器", "电子皮肤与传感器", "robot", [("electronic_skin_sensors_final.html", ["CORE", "EXTRA"], "r8")]),
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcnLWKGFpg3JCiuNZTbb1Zzuh", "轻量化壳体与热管理", "轻量化壳体与热管理", "robot", [("shell_thermal_final.html", ["T1", "T2", "T3", "EXTRA"], "r8")]),
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcnCcDakJMcc1PcRIitQGNfYg", "数采仿真与硬件平台", "数采仿真与硬件平台", "robot", [("sim_data_platform_final.html", ["T1", "T2", "T3", "EXTRA"], "r8")]),
    ("robot", "SQsHdt21XofLSOxuk0JcI9lonnf", "doxcntg1Vbu9YSXSocd51oQc2Zd", "整机本体与总装", "整机本体与总装", "robot", [("robot_oem_assembly_final.html", ["T1", "T2", "T3", "EXTRA"], "r8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnnVGjMV6BMz45uCL7bscWWh", "高端与次高端白酒", "高端与次高端白酒", "consume", [("baijiu_all_final.html", ["T1", "T2"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnattUBiMAMdYDFsp9VmORde", "大众与区域白酒", "大众与区域白酒", "consume", [("baijiu_all_final.html", ["T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnLCOfeDWc0FbYSj1SiEjpNe", "啤酒和黄酒", "啤酒与黄酒", "consume", [("beer_yellow_wine_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcn3B0wowzWfa2954queysxle", "乳制品", "乳制品", "consume", [("dairy_all_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcndd9vtznukZFuT6CIx89m1d", "调味品与复合调味料", "调味品与复合调味料", "consume", [("condiment_all_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnzGmKnxzOvpngh3iOAZfbsh", "软饮料与功能饮品", "软饮料与功能饮品", "consume", [("soft_drinks_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnFy5UTJsAfdvkroiFuMd7oe", "量贩零食与休闲食品", "量贩零食与休闲食品", "consume", [("snacks_all_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnONTes7bfOtnGN6baKzrXcc", "速冻预制与肉制品", "速冻预制与肉制品", "consume", [("frozen_pure_food_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcn1u7eAebH5pvYv0H9GLqyNh", "美妆护肤与个护消费", "美妆护肤与个护消费", "consume", [("beauty_personal_care_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnYCQx9Jn2WuAWtEnwaQrjac", "谷子潮玩IP与新消费", "谷子潮玩IP与新消费", "consume", [("guzi_ip_toys_final.html", ["T1", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnIUiyWSWeTt3FOSNHzDCpsb", "商超调改与生鲜连锁", "商超调改与生鲜连锁", "consume", [("supermarket_fresh_v2_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnvbBoQv1UN9i9FoOt0yiUPf", "百货购物中心与新零售", "百货购物中心与新零售", "consume", [("dept_store_retail_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
    ("consume", "PO3odwENSoRqqMxqC7xcOCJ3nqg", "doxcnwGi8XfhRN6VVfJKRo0ZChb", "酒店连锁与餐饮服务", "酒店连锁与餐饮服务", "consume", [("hotel_catering_final.html", ["T1", "T2", "T3", "EXTRA"], "c8")]),
]

ALIASES = {
    "斯菱股份": "301550", "斯菱智驱": "301550", "青松股份": "300132", "诺斯贝尔": "300132",
    "ST麦趣": "002719", "*ST麦趣": "002719", "麦趣尔": "002719", "ST美谷": "000615", "*ST美谷": "000615",
    "ST京化": "000821", "锦波生物": "920982", "朗信电气": "920089", "奥迪威": "832491", "丰光精密": "430510",
    "开特股份": "832978", "鼎智科技": "873593", "江苏雷利": "300660", "万辰集团": "300972",
    "ST加加": "002650", "*ST加加": "002650", "ST西发": "000752", "*ST西发": "000752", "ST岩石": "600696",
    "*ST岩石": "600696", "ST皇台": "000995", "*ST皇台": "000995", "ST步步高": "002251", "步步高": "002251",
}

def clean_txt(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", str(s or "")).replace("——", "，").replace("—", "，").replace("→", "转")
    return re.sub(r"\s+", " ", s).strip()

def load_lookups():
    n2c = dict(ALIASES)
    for _, r in pd.read_csv(THM_PATH, dtype=str).iterrows():
        c, nm = str(r.iloc[0]).zfill(6), str(r.iloc[1]).strip()
        if nm and nm != "nan":
            n2c[nm] = n2c[nm.replace(" ", "")] = c
    for c, v in json.loads(KB_PATH.read_text(encoding="utf-8")).get("stocks", {}).items():
        if nm := str(v.get("name", "")).strip():
            n2c[nm] = c
    l3 = json.loads(L3_PATH.read_text(encoding="utf-8"))
    seg_codes, code_segs = {}, {}
    for segs in l3["l1_segments"].values():
        for s in segs:
            seg_codes[s["seg"]] = set(s["codes"])
            for c in s["codes"]:
                code_segs.setdefault(c, []).append(s["seg"])
    drv = pd.read_parquet(DRV_PATH).set_index("code6")
    return n2c, seg_codes, code_segs, drv

def parse_htmls() -> dict:
    files = sorted({fn for s in SPECS for fn, _, _ in s[6]})
    js = r"""const fs=require("fs"),d=process.argv[1],fsL=JSON.parse(process.argv[2]),o={};
for(const f of fsL){
  const h=fs.readFileSync(d+"/"+f,"utf8"),sc=[...h.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).pop()||"";
  const c=sc.replace(/document\.getElementById[\s\S]*$/,"").replace(/const cb\s*=[\s\S]*$/,"").replace(/const mkHdr[\s\S]*$/,"").replace(/function render[\s\S]*$/,"");
  o[f]=new Function(c+"\nreturn {DATA:typeof DATA!=='undefined'?DATA:null,CORE:typeof CORE!=='undefined'?CORE:null,T1:typeof T1!=='undefined'?T1:null,T2:typeof T2!=='undefined'?T2:null,T3:typeof T3!=='undefined'?T3:null,EXTRA:typeof EXTRA!=='undefined'?EXTRA:null};")();
}
process.stdout.write(JSON.stringify(o));"""
    res = subprocess.run(["node", "-e", js, str(ART_DIR), json.dumps(files)], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)

def _flatten(val):
    if isinstance(val, list):
        return val if (val and isinstance(val[0], list)) else []
    if isinstance(val, dict):
        out = []
        for k in ("rows", "core", "CORE", "t1", "t2", "t3", "extra", "EXTRA"):
            if k in val:
                out.extend(_flatten(val[k]))
        return out or [r for v in val.values() for r in _flatten(v)]
    return []

def map_5cols(r: list, fmt: str, disp: str, sub_meta: str, corr_tag: str) -> list[str]:
    c = [clean_txt(x) for x in r] + [""] * 8
    c1 = f"{c[1]}｜{corr_tag}" if corr_tag else c[1]
    if fmt == "r7a":
        return [disp, c1, f"{c[2]}｜客户：{c[5]}", f"{c[4]}｜真营收：{c[6]}", c[3]]
    if fmt == "r7b":
        return [disp, c1, f"{c[2]}｜客户：{c[3]}", f"{c[5]}｜真营收：{c[4]}", c[6]]
    if fmt == "r8":
        return [disp, c1, f"{c[2]}｜客户：{c[3]}", f"{c[6]}｜真营收：{c[5]}", f"{c[7]}｜行情：{c[4]}"]
    return [disp, c1, f"{c[2]}｜渠道：{c[3]}", f"{c[4]}｜{c[5]}", f"{c[6]}｜财报：{c[7]}"]
