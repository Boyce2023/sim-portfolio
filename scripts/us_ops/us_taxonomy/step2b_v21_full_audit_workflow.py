#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.1 Full 7-Book Parallel Pro Audit: Zero Misclassifications + 69 Global Leaders + True Tier-1 vs Hype Tagging."""
import json
import os

MANIFEST = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/v21_audit_manifest.json"
OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_mainline_master/v21_audit_out"
BLUEPRINT = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/us_ops/us_taxonomy/taxonomy_blueprint_v2.py"
os.makedirs(OUT_DIR, exist_ok=True)

RESEARCH_REFS = {
    "P01_B01_TECH_SEMI": "/Users/huaichuaibeimeng/Desktop/Semi Research/00_半导体五板块32家全链交叉对账与利润池终局.md",
    "P02_B02_POWER_NUC": "/Users/huaichuaibeimeng/Desktop/Semi Research/Energy/00_美国电力与天然气全链交叉对账与卖方模型纠偏总表.md",
    "P03_B02_AERO_ROBO_IND": "/Users/huaichuaibeimeng/claude-projects/股票研究 Equity Research/东方港湾/05_物理AI/02_精炼版_供应链定价权地图.html",
    "P05_B03_DIAG_MEDTECH": "/Users/huaichuaibeimeng/Desktop/Semi Research/AI4Bio/00_AI4Bio与NTRA全链交叉对账及行业终局判断.md",
}

HINTS = {
    "P01_B01_TECH_SEMI": "删除重复股SKHY(保留000660.KS)；把OLED移入B01_L1B_MATL；在B01_L1C_OPT池总判中点明A股中际旭创与新易盛全球竞争；严审GPU/ASIC/互连/光模块/CPO/存储/设备/材料全池真一供与二供对照，全部按半导体32家对账与SSOT落地。",
    "P02_B02_POWER_NUC": "把BE/FCEL/PLUG分入B02_L1A_FC；把B02_L1A_BTM聚焦燃气往复机与移动微网；核验核电IPP/SMR/铀矿/核电设备/配电/液冷/DCR/EPC，按电力19家对账把MEP人力总包(EME/FIX/MTZ/MYRG/PRIM)与烧钱燃料电池(BE)如实标明商业模式与风险。",
    "P03_B02_AERO_ROBO_IND": "把CAT移入B02_L1A_TURB、CMI移入B02_L1A_BTM(均走AI数据中心发电)；把VLTO移入B02_L1E_UTIL；把DAL/UAL移入B06_L1B_HOSP；把WM/RSG/WCN/CRH/MLM/VMC/NUE/MT/STLD/DHI/FER移入B02_L1E_MAT_ENV；删除超小盘DPRO(0.09B)；核验AXON(留防务/执法还是移B04_L1C_VERT)；物理AI按定价权地图区分编码器/谐波减速器(6324.T)/丝杠甜蜜区与组装红海。",
    "P04_B03_PHARMA_DRUGS": "彻底拆清医药创新药9大细池：B03_L1A_GLP1(含4519.T)、B03_L1A_ONC_COM(商用肿瘤ONC/GMAB/INCY/EXEL/4568.T/9926.HK/1801.HK)、B03_L1A_ADC(临床肿瘤双抗ADC/RAS/细胞疗法，接纳原GENE里的OBX)、B03_L1A_AUTOIM(纯自免炎症皮肤)、B03_L1A_RARE(高壁垒商用孤儿药罕见病)、B03_L1A_CNS(中枢神经精神)、B03_L1A_RNA(siRNA/ASO/mRNA含PCVX)、B03_L1A_CRISPR(基因编辑体内基因疗法)、B03_L1A_RAD(核药LNTH/TLX/AKTS/NVCR)；眼科药KOD/BLTE/TARS/HROW移入B03_L1C_OPHT。剔除无差异化的早期纯临床小票(SLIM_TO_BASE)。",
    "P05_B03_DIAG_MEDTECH": "彻底拆清医药器械工具13池：原CRO拆B03_L1B_CDMO(LONN.SW/2359.HK/2269.HK/1548.HK/WST/BDX/STE/HALO/ATR/SHC/UFPT)与B03_L1B_CLIN(IQV/MEDP/CRL/ICLR)；原SROB里GEHC/PHG及CGM里BFLY/CBLL连同SHL.DE/7733.T迁入B03_L1C_IMG；原CGM拆纯糖尿病B03_L1C_CGM、眼科B03_L1C_OPHT(EL.PA/ALC/GKOS/COO/BLCO等)与消费医疗B03_L1C_CONSMED(RMD/ALGN/HNGE/HIMS/ESTA)；IDXX移入B03_L1D_BIGP紧邻ZTS；严格按AI4Bio对账标出七大收费站(DHR/TMO/2359.HK/LH/WAT/ILMN/NTRA)与烧钱股(GH/TEM/RXRX/TWST/SDGR)。",
    "P06_B04_CLOUD_SOFT_MEDIA": "拆清科技软件媒体17池：原FINF拆B04_L1C_FINF(财税法律房产商业数据含BSP/ROP)与B04_L1C_VERT(ADP/PAYX/PAYC/PCTY/APPF/TYL/GWRE/CCC/WAY/DSGX/NAVN/BILL/SSNC)；原ADGM拆B04_L1D_AD(AI程序化广告)与B04_L1D_GAME(含0700.HK/7974.T)；B04_L1D_STRM补入NFLX，传统影视有线广告(DIS/SKYD/FOXA等)迁入B04_L1E_MEDIA并瘦身小于25B旧媒体(OMC/WPP/NXST/VSNT/SIRI/PSO/WMG)；TKO移入B06_L1A_LIVE；RSKD移入B07_L1A_PAY；YOU移入B06_L1A_TRVL；删重复股FOX/NWS；瘦身ATEX。",
    "P07_B05_RESOURCES": "全量核查10个资源能源池并补全2899.HK/GLEN.L/ANTO.L/LYC.AX/AI.PA中文买方深读；严格结合SSOT标注LNG/KMI/WMB/EQT资本纪律与少数股权现金漏损风险；区分真稀缺矿山版税(FNV/WPM/FCX/SCCO/2899.HK/LYC.AX)与普通周期开采。",
    "P08_B06_CONSUMER": "彻底拆清消费11池：原ECOM拆B06_L1A_ECOM(全球电商独立站)与B06_L1A_MOBI(外卖网约车二手车垂直撮合含3690.HK)；原TRVL拆B06_L1A_TRVL(纯OTA邮轮)、B06_L1A_LIVE(现场演出体育IP线上博彩)与B06_L1B_HOSP(酒店航司25B+巨头MAR/HLT/IHG，把小于25B区域酒店赌场航司SLIM_TO_BASE)；原FOOD拆B06_L1B_FOOD(餐饮含CAVA)与B06_L1B_APPR(运动服饰含NKE/DECK/ADS.DE/ITX.MC/9983.T)；CTAS移入B02_L1E_MACH；删重复股FWONA/LLYVA/ZG；瘦身TBBB；补全MC.PA/RMS.PA/CFR.SW/OR.PA/9992.HK/6181.HK/NESN.SW等11家全球巨头中文深读。",
    "P09_B07_FINANCE": "彻底拆清金融9池：原CRYP拆B07_L1A_CRYP(纯加密稳定币链上基建COIN/MSTR/CRCL/BMNR/FIGR/GLXY/BLSH/SECZ)与B07_L1A_FINT(互联网券商数字银行消金HOOD/NU/RKT/IBKR/AFRM/SOFI/KSPI/CHYM/FUTU/FRHC/KLAR/XP/SEZL/DAVE)；补全ADYEN.AS/LSEG.L/0388.HK/MUV2.DE/ALV.DE/D05.SI中文深读；标注SPGI/MCO发债周期属性与真清算收费站地位。",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "pack_id": {"type": "string"},
        "kept": {"type": "integer"},
        "reassigned": {"type": "integer"},
        "dropped_or_slimmed": {"type": "integer"},
        "pools_with_verdict": {"type": "integer"},
    },
    "required": ["pack_id", "kept", "reassigned", "dropped_or_slimmed", "pools_with_verdict"],
}

with open(MANIFEST, encoding="utf-8") as f:
    packs = json.load(f)["packs"]

todo = [p for p in packs if not os.path.exists(os.path.join(OUT_DIR, f"{p['pack_id']}.json"))]


def make_prompt(pk):
    pid, in_p, cnt = pk["pack_id"], pk["path"], pk["count"]
    out_p = os.path.join(OUT_DIR, f"{pid}.json")
    ref = RESEARCH_REFS.get(pid)
    ref_line = f"同时必读本地深研对账文件 `{ref}` 提取硬核真一供与证伪结论。" if ref else ""
    return f"""你是东方港湾美股与全球多空资深行业首席分析师。请对分片 `{pid}`（共 {cnt} 只标的）执行 V2.1 零误分全量复核与真一供标定。

强制任务：
1. 读取 `{BLUEPRINT}` 获取全部 118 个合法 `pool_id`；完整读取 `{in_p}` 的全部 {cnt} 只股票（含 `ssot` 与英文主业）。{ref_line}
2. 专项纠偏要求：{HINTS[pid]}
3. 逐只审查全部 {cnt} 只标的，绝不容忍任何跨赛道误分（可跨书移入全库 118 池中任意最准确 `pool_id`；若某票确实暧昧且摘要不清，可用 `search_web` 轻度核验后再定）：
   - `action` 仅限：`KEEP`（留在核心飞书）、`DROP_DUPLICATE`（重复股类或小于0.15B垃圾壳股）、`SLIM_TO_BASE`（落入 MATURE_25B 且市值小于25B的非稀缺传统中盘，或无差异化的早期临床小药企；严禁瘦身 `held=true` 或 `GLOBAL_CORE_NODE`）。
   - 对 `new=true` 的新增全球龙头（以及原描述不准的股票）必须写高质量买方中文：`what_it_does_cn`（25至55字大白话）、`bottleneck_or_moat_cn`（20至45字）、`key_watch_or_trap_cn`（15至40字）；原描述准确的旧股可留空让下游沿用原字段。
   - 对每只 `KEEP` 股票必须给出 `supply_role_tag`（仅限：`真一供`、`二供对照`、`蹭概念警戒`、`深研证伪` 四选一）与简短 `role_reason_cn`（10至24字，凡有 `ssot` 的必须严格对齐深研结论，如 FALSIFIED/NO_BUY_BUSINESS_MODEL 必标 `深研证伪` 或 `蹭概念警戒`）。
4. 对本分片主责的每一个活跃细池，在 `pool_verdicts` 字典写入 `pool_id -> 一句话大白话真一供与蹭概念总判`（45至95字，点名谁是真一供、谁是二供对照、谁是蹭概念或烧钱警戒）。
5. 铁律文本清洗：所有中文严禁连字符`-`、破折号`—`、感叹号`!`、美元符号`$`与黑话（生态/引擎/底座/闭环/赋能/排雷/铁律/铁证/落盘/冒烟/SSOT/D8）。
6. 将 `{{"pack_id":"{pid}","stocks":[{{"ticker":"...","action":"KEEP|SLIM_TO_BASE|DROP_DUPLICATE","pool_id":"...","keep_even_if_below_25b":false,"supply_role_tag":"...","role_reason_cn":"...","what_it_does_cn":"","bottleneck_or_moat_cn":"","key_watch_or_trap_cn":""}},...],"pool_verdicts":{{...}}}}` 写入 `{out_p}`，用 Python 校验 `len(stocks)=={cnt}`、所有 KEEP 的 `pool_id` 均在 `POOL_MAP_V2` 且无违禁字符后调用 `finish`。"""


phase(f"V2.1 Full 9-Domain Parallel Pro Audit ({len(todo)} specialists)")
results = await parallel(
    todo,
    lambda pk: agent(make_prompt(pk), schema=SCHEMA, role=f"V2.1 {pk['pack_id']}", model="pro"),
)
print(json.dumps({"completed_packs": len(results), "details": results}, ensure_ascii=False))
