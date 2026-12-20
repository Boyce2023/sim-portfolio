#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rd074_sources.py — RD074 全行业不偏科三路一手数据源与严格 PIT 脱敏工具."""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
LIVE_CACHE_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/_live_cache"

SFC_BUF_MIN = "2024-09-20"
REP_BUF_MIN = "2024-12-01"
DATE_MIN = "2025-01-01"
DATE_MAX = "2026-12-14"

L3_POOL_JSON = DATA_DIR / "mainline_master/l3_core_pools_latest.json"
SFC_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
ZSXQ_STOCK_PQ = FS_DIR / "zsxq_stock_pit_features.parquet"
ZSXQ_SSOT_PQ = DATA_DIR / "zsxq_unified_ssot_pit.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CB_PQ = DATA_DIR / "a_concept_business_pit.parquet"
SW_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
POLICY_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet"
POLICY_LIVE_JSON = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/live_events_store.json"

FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
FLASH_DELTA_PQ = LIVE_CACHE_DIR / "flash_news_delta.parquet"
BROKER_REP_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
EM_REP_DELTA_PQ = LIVE_CACHE_DIR / "em_reports_delta.parquet"
TGB_PQ = DATA_DIR / "tgb_kol_market_theme_views.parquet"

TECH10_L1 = {
    "海外AI算力与光模块", "国产算力与华为昇腾", "半导体设备材料与先进封装", "存储芯片与国产IC",
    "DeepSeek与AI大模型应用", "消费电子果链与AI端侧", "量子计算与网络安全",
    "人形机器人与具身智能", "商业航天与卫星互联网", "低空经济与eVTOL",
}
EV4_L1 = {"固态电池与锂电材料", "光伏与风电", "储能与电网出海", "可控核聚变与核电"}
TABLE_A_L1 = TECH10_L1 | EV4_L1

CAMPS: dict[str, set[str]] = {
    "科技10行业": TECH10_L1,
    "电新电网": EV4_L1,
    "周期资源": {"煤炭油气与能源开采", "黄金与白银贵金属", "铜铝工业金属", "稀土永磁与战略小金属", "化工涨价与特种新材料", "航运船舶快递物流与出海制造"},
    "医药": {"创新药与CXO", "AI医疗医疗器械与脑机接口"},
    "消费农林": {"大消费新消费与大众食饮", "家电家居与轻工纺服出海", "文旅免税航空酒店与商贸零售"},
    "军工金融制造": {"军工装备", "工业母机工控与工程机械", "汽车整车与智能驾驶", "券商保险与金融科技", "银行与高股息红利防守", "地产链基建与化债", "央国企并购重组与环保氢能"},
}

NOTICE_RISK_RE = re.compile(r"(?:减值|立案|问询|监管工作函|监管函|关注函|风险提示|异常波动|重点监控|减持|退市)")
NOTICE_EXC_RE = re.compile(r"(?:回复|回函|取消|撤销|更正|独立董事|保荐|解除质押)")

RE_FULL_DATE_CN = re.compile(r"20\d{2}年\s*\d{1,2}月\s*\d{1,2}日")
RE_FULL_DATE_ISO = re.compile(r"20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}")
RE_MD_DATE_CN = re.compile(r"\d{1,2}\s*月\s*\d{1,2}\s*日")
RE_MD_BRACKET = re.compile(r"(?<=【)\s*\d{1,2}\.\d{1,2}")
RE_YEAR_CN = re.compile(r"202[4-9]年?")
RE_WEEKDAY = re.compile(r"(?:星期[一二三四五六日天]|周[一二三四五六日天](?![期边转末报全]))")
RE_MMDD_TAG = re.compile(r"(?<![A-Za-z0-9])\d{4}(?=[-‑—_：:\s]*(?:[\u4e00-\u9fff]|早|晚|午|纪要|调研))")
RE_YYMMDD = re.compile(r"(?<!\d)2[456](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)")
RE_YYMM_PDF = re.compile(r"(?<!\d)2[456](?:0[1-9]|1[0-2])(?=\.pdf|\s|\.pd|[-_]|$)")
RE_MMDD_HYPHEN = re.compile(r"(?<=[-—_：:\s#])(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?![0-9A-Za-z])")
RE_YEAR_MM = re.compile(r"当年\s*(?:0[1-9]|1[0-2])(?=\s|[^\d]|$)")
RE_MONTH_CN = re.compile(r"(?<!\d)(?:1[0-2]|[1-9])\s*月(?=(?:\s*(?:份|初|中|底|以来|至今|国内|数据|起|将|或|新)))")
RE_CODE6 = re.compile(r"(?<!\d)[036]\d{5}(?!\d)")
RE_OCR_CHROME = re.compile(r"(?:\d{2}:\d{2}\s+Q\s*鈴\s*X.*?App内打开|wX\.Zsxq\.com[^\s]*|\S+\|星主\s*近期\d{2}:\d{2})")
RE_CORP_PREFIX = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9\*]+?(?:股份有限公司|有限责任公司|集团股份有限公司)")
RE_QUOTE_SHELL = re.compile(r"^(?:[（(]板块引用[:：][^）)]+[）)]|今天\d{1,2}\.\d{1,2}群发[,，]?\s*全文如下)")

ZS_NOISE_HEAD_TERMS = (
    "今日上传文件列表", "复盘", "盘前策略", "盘前热点", "盘中热点",
    "信息总结", "早间信息", "晚间信息", "段子汇总", "收盘综述", "收评观点",
    "一些讨论点", "舆情热点", "舆情热度", "概念股汇总", "概念谷汇总",
    "热点聚焦", "涨停板复盘", "涨停复盘", "条件选股", "韭研公社", "盘面复盘",
)


def is_zs_noise(raw_t: str) -> bool:
    s = " ".join(str(raw_t or "").split())
    if len(s) < 18 or any(b in s[:55] for b in ZS_NOISE_HEAD_TERMS):
        return True
    if any(b in s[:110] for b in ("条件选股", "概念股汇总", "概念谷汇总", "韭研公社", "我的自选", "盘前热点事件", "板块涨停板复盘", "今日段子汇总")):
        return True
    if (s[:35].count("#调研纪要#") + s[:35].count("#国内研报#") + s[:35].count("#财联社VIP#")) >= 1 and (s.count(".pdf") + s.count(".mp3") >= 2):
        return True
    return False


def _zs_dedup_sig(clean_t: str) -> tuple[str, set[str]] | None:
    stripped = RE_QUOTE_SHELL.sub("", clean_t).strip()
    stripped = re.sub(r"^(?:[\u4e00-\u9fffA-Za-z0-9\s，,]{2,24}今天\d{1,2}\.\d{1,2}群发[,，]?\s*全文如下\s*)", "", stripped)
    norm_c = re.sub(r"[\W_]+", "", stripped or clean_t)[:45]
    if len(norm_c) < 12:
        return None
    head_key = re.sub(r"(?:轮值董事长|董事长|总经理|首席执行官|CEO)", "", norm_c)[:5]
    grams = {norm_c[i:i + 2] for i in range(len(norm_c[:28]) - 1)}
    return head_key, grams


def scrub_text_v2(text: str, anonymize: bool = True) -> str:
    s = " ".join(str(text or "").split())
    if not anonymize:
        return s
    for rx, rep in (
        (RE_FULL_DATE_CN, "近期"), (RE_FULL_DATE_ISO, "近期"), (RE_MD_DATE_CN, "近期"),
        (RE_MD_BRACKET, "近期"), (RE_YEAR_CN, "当年"), (RE_WEEKDAY, "当日"),
        (RE_MMDD_TAG, "近期"), (RE_OCR_CHROME, ""), (RE_YYMMDD, "近期"),
        (RE_YYMM_PDF, "近期"), (RE_MMDD_HYPHEN, "近期"), (RE_YEAR_MM, "近期"), (RE_MONTH_CN, "近期"),
    ):
        s = rx.sub(rep, s)
    return " ".join(s.split())


def load_l3_pools() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Load 221 audited L3 core pools with deterministic L3_001..L3_221 IDs."""
    raw = json.loads(L3_POOL_JSON.read_text(encoding="utf-8"))
    pools: list[dict[str, Any]] = []
    l3_map: dict[str, dict[str, Any]] = {}
    code_to_l3: dict[str, list[str]] = defaultdict(list)
    idx = 1
    for l1_name, arr in raw["l1_segments"].items():
        for item in arr:
            lid = f"L3_{idx:03d}"
            codes = list(dict.fromkeys(str(c).zfill(6) for c in item["codes"]))
            entry = {"id": lid, "l1": l1_name, "l3": str(item["seg"]).strip(), "label": f"{l1_name}::{str(item['seg']).strip()}", "codes": codes, "n_pool": len(codes)}
            pools.append(entry)
            l3_map[lid] = entry
            for c in codes:
                code_to_l3[c].append(lid)
            idx += 1
    return pools, l3_map, dict(code_to_l3)


def load_broker_reports_pit(code_to_l3: dict[str, list[str]], date_max: str = "2099-12-31", date_min: str = REP_BUF_MIN) -> dict[str, list[tuple[str, bool]]]:
    """Load merged Eastmoney broker reports indexed by publish_date -> [(code6, is_first_cov)]."""
    import polars as pl
    cols = ["publish_date", "publish_datetime", "code", "is_first_coverage", "info_code"]
    r1 = (
        pl.scan_parquet(BROKER_REP_PQ)
        .select(cols)
        .filter((pl.col("publish_date") >= date_min) & (pl.col("publish_date") <= date_max))
        .collect()
        .to_pandas()
    )
    if EM_REP_DELTA_PQ.exists():
        r2 = (
            pl.scan_parquet(EM_REP_DELTA_PQ)
            .select(cols)
            .filter((pl.col("publish_date") >= date_min) & (pl.col("publish_date") <= date_max))
            .collect()
            .to_pandas()
        )
        rep = pd.concat([r1, r2], ignore_index=True)
    else:
        rep = r1
    rep = rep[rep["code"].fillna("").astype(str).str.strip() != ""].copy()
    rep["c6"] = rep["code"].astype(str).str.strip().str.zfill(6)
    rep = rep[rep["c6"].isin(code_to_l3)]
    rep = rep[rep["publish_datetime"].astype(str).str[:19] <= (rep["publish_date"].astype(str) + " 23:59:59")]
    rep = rep.drop_duplicates(subset=["info_code"])
    by_dt: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for r in rep.itertuples(index=False):
        by_dt[str(r.publish_date)[:10]].append((str(r.c6), bool(r.is_first_coverage)))
    return dict(by_dt)


FLASH_NOISE_RE = re.compile(
    r"(?:分红|派息|质押|解禁|减持|增持|回购|回复函|关注函|问询函|业绩快报|业绩预告|净利润|营收同比|中标|签署|"
    r"股东大会|董事会|聘任|辞职|更正|停牌|复牌|涨停|跌停|连板|封板|涨超|跌超|拉升|跳水|盘初|盘中|早盘|午后|尾盘|"
    r"开盘|收盘|日内涨|日内跌|失守\d|触及\d|震荡走|恒指|科指|日经|韩股|道指|纳指|标普|美元兑|在岸人民币|离岸人民币|"
    r"加密货币|比特币|以太坊|国债期货|逆回购|SHIBOR|前值|地震台网|地震局|北纬\d|东经\d|突发地震|余震|火灾|车祸|"
    r"证券简称|证券代码|变更|筹划重大|拟购买|拟收购|拟设立|拟投资|签署战略|达成战略|未涉及|暂未|无直接关系|不存在|"
    r"不实传闻|澄清|互动平台|调研纪要|路演|龙虎榜|北向资金|南向资金|主力资金|融资余额|融券|QIP|兹罗提|比索|里拉|福林|"
    r"(?:波兰|黎巴嫩|土耳其|墨西哥|新西兰|澳大利亚|捷克|匈牙利|瑞典|挪威|瑞士|巴西|印度尼西亚|印尼|印度|英国|加拿大|俄罗斯|欧元区|法国|德国|沙特|阿联酋|卡塔尔|菲律宾|越南|南非|智利|秘鲁|埃及|巴基斯坦)"
    r"(?:央行|财政|统计|议长|总统|总理|财长|外长|预算|通胀|通缩|失业率|GDP|PMI|选举|国会|议会)|加沙|以军|俄乌|约旦外交|巴林外交)"
)

FLASH_BUCKETS: dict[str, tuple[str, ...]] = {
    "消费农林": ("消费", "零售", "免税", "旅游", "冰雪", "酒店", "餐饮", "白酒", "啤酒", "乳业", "奶粉", "食品", "饮料", "家电", "家居", "以旧换新", "国补", "育儿", "生育", "托育", "生猪", "猪价", "猪肉", "粮食", "种业", "农业", "农机", "糖价", "白糖", "宠物", "烟草", "文旅", "电影", "票房", "免签", "黄金珠宝", "服务消费"),
    "医药": ("医药", "创新药", "医保", "集采", "商保", "药监局", "FDA", "临床", "生物医药", "医疗器械", "脑机接口", "疫苗", "血制品", "中药", "流感", "ADC", "GLP"),
    "周期资源": ("涨价", "提价", "上调价格", "限产", "停产", "检修", "配额", "出口管制", "关税", "反倾销", "反制", "现货黄金", "现货白银", "铜价", "铝价", "氧化铝", "碳酸锂", "多晶硅", "稀土", "钨", "锑", "煤炭", "原油", "油价", "天然气", "航运", "运价", "集运", "波罗的海", "磷矿", "化工", "制冷剂", "钛白粉", "PTA", "MDI"),
    "宏观政策": ("政治局", "国务院", "发改委", "工信部", "商务部", "财政部", "央行", "人民银行", "降准", "降息", "化债", "并购重组", "市值管理", "房地产", "楼市", "首付", "公积金", "特别国债", "专项债", "中央经济工作会议", "政府工作报告", "十五五", "军费", "国防", "军贸", "印花税", "平准基金"),
    "科技电新": ("算力", "大模型", "英伟达", "芯片", "半导体", "光刻机", "存储", "华为", "昇腾", "鸿蒙", "机器人", "人形机器人", "航天", "卫星", "低空", "量子", "电网", "变压器", "特高压", "储能", "固态电池", "光伏", "风电", "核电", "核聚变"),
}

FLASH_SIG_WORDS = (
    "国务院", "政治局", "发改委", "工信部", "商务部", "财政部", "人民银行", "证监会", "医保局", "农业农村部",
    "印发", "工作方案", "指导意见", "行动计划", "补贴", "国补", "以旧换新", "育儿", "出口管制", "配额", "关税",
    "反制", "涨价", "提价", "上调", "断供", "停产", "限产", "获批", "突破", "量产", "招标", "装机", "创新高", "降准", "降息",
)

ORG_SPEAKER_ALLOW = (
    "国务院", "政治局", "发改委", "工信部", "商务部", "财政部", "人民银行", "央行", "证监会", "医保局",
    "农业农村部", "国家统计局", "海关总署", "能源局", "药监局", "文旅部", "住建部", "国资委", "水利部",
    "上海市", "北京市", "深圳市", "浙江省", "江苏省", "广东省", "河南省", "四川省", "花旗", "高盛", "摩根",
    "中信", "中金", "国泰", "华泰", "广发", "招商", "兴业", "国盛", "民生", "天风", "美联储", "OPEC", "FDA",
)


def _text_grams(s: str) -> set[str]:
    norm = re.sub(r"[\W_]+", "", s)[:40]
    return {norm[i:i + 2] for i in range(max(0, len(norm) - 1))}


class FlashNewsExtractor:
    """PIT extractor for 7x24 flash_news (SQLite <=2026-11-11 + parquet delta)."""

    def __init__(
        self,
        stock_names: set[str],
        target_dates: list[str] | None = None,
        date_max: str = "2099-12-31",
        overnight_cutoff_ts: str | None = None,
    ) -> None:
        self.stock_names = stock_names
        self.stock_names_3p = {n for n in stock_names if len(n) >= 3 and not n.startswith("中国")}
        self.stock_rx = re.compile("|".join(map(re.escape, sorted(self.stock_names_3p, key=len, reverse=True)))) if self.stock_names_3p else None
        self.delta_by_dt: dict[str, list[str]] = defaultdict(list)
        hi_ts = overnight_cutoff_ts or f"{date_max} 23:59:59"
        if FLASH_DELTA_PQ.exists():
            import polars as pl
            lf = (
                pl.scan_parquet(FLASH_DELTA_PQ)
                .select(["pub_datetime_cst", "title", "content"])
                .filter((pl.col("pub_datetime_cst") >= "2026-11-11 00:00:00") & (pl.col("pub_datetime_cst") <= hi_ts))
            )
            if target_dates:
                tset = {d for d in target_dates if d >= "2026-11-11"}
                if overnight_cutoff_ts:
                    tset.add(overnight_cutoff_ts[:10])
                if tset:
                    lf = lf.filter(pl.col("pub_datetime_cst").str.slice(0, 10).is_in(sorted(tset)))
            fdf = lf.collect().to_pandas()
            for r in fdf.itertuples(index=False):
                dt_s = str(r.pub_datetime_cst)[:10]
                if overnight_cutoff_ts and dt_s > date_max:
                    dt_s = date_max
                self.delta_by_dt[dt_s].append(str(r.title or r.content or "").strip())

    def _score_and_bucket(self, raw_s: str) -> tuple[int, str] | None:
        s = " ".join(raw_s.split())
        if len(s) < 16 or len(s) > 220 or FLASH_NOISE_RE.search(s):
            return None
        m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9\*]{2,10})[:：]", s)
        if m:
            spk = m.group(1)
            if spk in self.stock_names and not any(spk.startswith(a) for a in ORG_SPEAKER_ALLOW):
                return None
            if any(x in spk for x in ("药业", "生物", "股份", "科技", "新材", "集团", "电子", "控股")) and not any(a in spk for a in ORG_SPEAKER_ALLOW):
                return None
        if self.stock_rx and self.stock_rx.search(s):
            return None
        best_b, best_c = None, 0
        for b, kws in FLASH_BUCKETS.items():
            c = sum(1 for k in kws if k in s)
            if c > best_c:
                best_b, best_c = b, c
        if best_c == 0 or best_b is None:
            return None
        sc = best_c * 2 + sum(3 for w in FLASH_SIG_WORDS if w in s)
        if any(x in s for x in ("我国", "中国", "国内", "国家", "部", "委", "局")):
            sc += 2
        if best_b == "宏观政策" and not any(x in s for x in ("我国", "中国", "国内", "国务院", "发改委", "工信部", "商务部", "财政部", "人民银行", "证监会", "医保局", "美联储")):
            return None
        return sc, best_b

    def extract_day(self, trade_date: str, anonymize: bool = True) -> list[str]:
        raw_texts: list[str] = []
        if trade_date <= "2026-11-11" and FLASH_DB.exists():
            conn = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
            rows = conn.execute(
                "SELECT title, content FROM flash_news WHERE pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                (f"{trade_date} 00:00:00", f"{trade_date} 23:59:59"),
            ).fetchall()
            conn.close()
            raw_texts.extend(str(t or c or "").strip() for t, c in rows)
        if trade_date >= "2026-11-11":
            raw_texts.extend(self.delta_by_dt.get(trade_date, []))

        by_b: dict[str, list[tuple[int, str]]] = {b: [] for b in FLASH_BUCKETS}
        for rt in raw_texts:
            res = self._score_and_bucket(rt)
            if res is None:
                continue
            sc, b = res
            clean_t = scrub_text_v2(rt, anonymize=anonymize)
            if anonymize:
                clean_t = RE_CODE6.sub("[代码]", clean_t)
            by_b[b].append((sc, clean_t[:80]))
        for b in by_b:
            by_b[b].sort(key=lambda x: x[0], reverse=True)

        out: list[str] = []
        seen_gr: list[set[str]] = []
        order = ("消费农林", "医药", "周期资源", "宏观政策", "科技电新")
        ptrs = {b: 0 for b in order}
        while len(out) < 5:
            progressed = False
            for b in order:
                if len(out) >= 5:
                    break
                lst = by_b[b]
                while ptrs[b] < len(lst):
                    _, txt = lst[ptrs[b]]
                    ptrs[b] += 1
                    gr = _text_grams(txt)
                    if gr and any(len(gr & g) / max(len(gr | g), 1) > 0.28 for g in seen_gr):
                        continue
                    seen_gr.append(gr)
                    out.append(f"  - [{b}] {txt}")
                    progressed = True
                    break
            if not progressed:
                break
        return out


TGB_DROP_EXACT = {
    "抱团", "高位抱团", "独立个股抱团", "玄学", "羊字辈", "东方系", "海峡", "海峡两岸",
    "跨年龙", "高位连板", "高位", "连板", "短线情绪", "情绪", "独立个股", "妖股", "高标",
}
TGB_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("消费/零售", ("消费", "零售", "白酒", "食品", "饮料", "乳", "免税", "旅游", "冰雪", "酒店", "餐饮", "家电", "电商", "影视院线")),
    ("农业/养殖", ("农业", "农林", "种业", "生猪", "猪", "养殖", "粮食", "粮油")),
    ("医药/医疗", ("医药", "创新药", "医疗", "脑机", "CXO", "中药", "疫苗")),
    ("机器人", ("机器人", "丝杠", "减速器", "物理AI", "具身")),
    ("算力/AI硬件", ("算力", "PCB", "光通信", "光模块", "CPO", "液冷", "铜缆", "光纤", "AI硬件", "服务器", "玻璃基板", "覆铜板", "电子布")),
    ("华为昇腾/国产算力", ("华为", "昇腾", "国产算力", "国产替代", "鸿蒙")),
    ("半导体/存储", ("芯片", "半导体", "存储", "光刻", "晶圆", "封测", "先进封装")),
    ("AI应用/传媒", ("AI应用", "DeepSeek", "DS", "传媒", "AI视频", "AI营销", "数据要素", "大模型", "人工智能", "游戏", "文化传媒")),
    ("消费电子/端侧", ("消费电子", "果链", "端侧", "AI眼镜", "折叠屏")),
    ("商业航天/卫星", ("商业航天", "航天", "卫星", "火箭")),
    ("低空经济", ("低空", "eVTOL", "无人机")),
    ("量子/网安", ("量子", "网安", "网络安全", "AI安全", "数据安全", "信创", "密码")),
    ("电力/电网/储能", ("电力", "电网", "智能电网", "储能", "变压器", "特高压")),
    ("锂电/固态", ("锂电", "电池", "固态")),
    ("光伏/风电", ("光伏", "风电")),
    ("核电/核聚变", ("核电", "核聚变")),
    ("化工", ("化工", "磷化工", "氟化工")),
    ("有色/稀土/贵金属", ("黄金", "白银", "贵金属", "稀土", "铜", "铝", "有色", "小金属", "钨", "锑")),
    ("煤炭/油气", ("煤炭", "石油", "油气", "能源")),
    ("军工", ("军工", "航发", "导弹", "舰船")),
    ("汽车/智驾", ("汽车", "智驾", "无人驾驶", "汽配", "新能源车")),
    ("大金融", ("金融", "券商", "银行", "保险", "互金", "多元金融")),
    ("地产基建", ("地产", "房地产", "基建", "建材", "水泥")),
    ("并购重组/国企", ("并购", "重组", "央国企", "市值管理", "国企改革")),
    ("航运物流", ("航运", "物流", "造船", "港口", "海工", "海洋")),
]


class TGBExtractor:
    """PIT extractor for TGB KOL theme consensus in [prev_td 15:00, trade_date 23:59]."""

    def __init__(self, stock_names: set[str], max_ts: str = "2099-12-31 23:59") -> None:
        self.stock_names = stock_names
        if TGB_PQ.exists():
            import polars as pl
            df = (
                pl.scan_parquet(TGB_PQ)
                .select(["pub_dt", "theme_views_json"])
                .filter(pl.col("pub_dt").cast(pl.String) <= max_ts)
                .collect(engine="streaming")
                .to_pandas()
            )
            self.rows = list(zip(df["pub_dt"].astype(str), df["theme_views_json"].fillna("[]").astype(str)))
        else:
            self.rows = []

    def _norm_theme(self, raw_name: str) -> str | None:
        s = str(raw_name or "").strip()
        if not s or len(s) > 24 or RE_CODE6.search(s) or s in TGB_DROP_EXACT or s in self.stock_names:
            return None
        if any(b in s for b in ("字辈", "抱团", "玄学", "系")):
            return None
        sl = s.lower()
        for bucket, kws in TGB_RULES:
            if any(k.lower() in sl for k in kws):
                return bucket
        if s in {"科技", "大科技", "科技硬件"}:
            return "大科技(泛)"
        return None

    def extract_line(self, prev_td: str, trade_date: str, hi_ts: str | None = None) -> str:
        lo, hi = f"{prev_td} 15:00", (hi_ts[:16] if hi_ts else f"{trade_date} 23:59")
        stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for pdt, tv_json in self.rows:
            if not (lo <= pdt <= hi):
                continue
            try:
                items = json.loads(tv_json)
            except Exception:
                continue
            seen_post: set[tuple[str, str]] = set()
            for it in items:
                bn = self._norm_theme(str(it.get("theme_name") or ""))
                st = str(it.get("theme_stance") or "")
                idx_s = {"attack_mainline": 0, "defense_transition": 1, "accel_fade": 2}.get(st)
                if bn is None or idx_s is None or (bn, st) in seen_post:
                    continue
                seen_post.add((bn, st))
                stats[bn][idx_s] += 1
        ranked = sorted(stats.items(), key=lambda kv: (sum(kv[1]), kv[1][0]), reverse=True)[:8]
        if not ranked:
            return "当日无游资共识记录"
        return " | ".join(f"{k}(进攻{v[0]}/过渡{v[1]}/退潮{v[2]})" for k, v in ranked)
