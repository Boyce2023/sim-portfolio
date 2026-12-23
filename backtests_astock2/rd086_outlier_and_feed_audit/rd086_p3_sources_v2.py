#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 3A: Upgraded Complete-Overnight 6-Feed Extractors (Strictly PIT <= buy_date 09:10:00)."""
from __future__ import annotations
import json, re, sqlite3, sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import pandas as pd
import polars as pl

PROD_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l3_track_analyst_prod")
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))
from rd074_sources import (
    CNINFO_DB, FLASH_DB, FLASH_DELTA_PQ, RE_CODE6, TGB_PQ, TGB_RULES,
    TGB_DROP_EXACT, _text_grams, scrub_text_v2,
)

# Generic industry words that happen to be A-share stock names (MUST NEVER trigger stock_rx drop/mask!)
SAFE_INDUSTRY_WORDS = {
    "机器人", "半导体", "人工智能", "新能源", "新材料", "大消费", "航天发展", "中国稀土",
    "中国海油", "中国石油", "中国石化", "中国移动", "中国电信", "中国联通", "中国神华",
    "中国平安", "中国人寿", "中国银行", "工商银行", "建设银行", "农业银行", "招商银行",
    "中信证券", "华泰证券", "国泰海通", "招商证券", "广发证券", "兴业证券", "中金公司",
    "银河证券", "天风证券", "民生证券", "方正证券", "长江证券", "申万宏源", "东方证券",
}

FLASH_NOISE_V2 = re.compile(
    r"(?:分红|派息|质押|解禁|减持|增持|回购|回复函|关注函|问询函|股东大会|董事会|聘任|辞职|更正|"
    r"停牌|复牌|涨停|跌停|连板|封板|盘初|盘中|早盘|午后|尾盘|开盘|收盘|失守\d|触及\d|震荡走|"
    r"恒指|科指|日经|韩股|美元兑|在岸人民币|离岸人民币|加密货币|比特币|以太坊|国债期货|逆回购|SHIBOR|前值|"
    r"地震台网|地震局|北纬\d|东经\d|突发地震|余震|火灾|车祸|证券简称|证券代码|变更|未涉及|暂未|无直接关系|"
    r"不存在|不实传闻|澄清|互动平台|调研纪要|路演|龙虎榜|北向资金|南向资金|主力资金|融资余额|融券|"
    r"QIP|兹罗提|比索|里拉|福林|猪肉进口|奥巴马医改|医保补贴|乳制品.*世贸|世贸争端|"
    r"(?:波兰|黎巴嫩|土耳其|墨西哥|新西兰|澳大利亚|捷克|匈牙利|瑞典|挪威|瑞士|巴西|印尼|印度|加拿大|"
    r"南非|智利|秘鲁|埃及|巴基斯坦|菲律宾|越南|爱尔兰|阿根廷|乌克兰|委内瑞拉|伊朗|以色列|叙利亚|也门|苏丹)"
    r"(?:央行|财政|统计|议长|总统|总理|财长|外长|农业部|预算|通胀|通缩|失业率|GDP|PMI|选举|国会|议会)|"
    r"加沙|以军|俄乌|约旦外交|巴林外交|胡塞)"
)

FLASH_BUCKETS_V2: dict[str, tuple[str, ...]] = {
    "中美与海外科技": (
        "特朗普", "白宫", "美国国会", "众议院", "参议院", "出口管制", "芯片法案", "芯片出口", "保留意见",
        "制裁", "反制", "关税", "贸易", "实体清单", "英伟达", "NVIDIA", "AMD", "博通", "美光", "台积电",
        "ASML", "OpenAI", "Anthropic", "马斯克", "SpaceX", "星舰", "火箭回收", "特斯拉", "Optimus", "苹果", "谷歌", "微软", "Meta",
    ),
    "科技电新": (
        "算力", "大模型", "芯片", "半导体", "光刻机", "存储", "HBM", "光模块", "CPO", "华为", "昇腾", "鸿蒙",
        "机器人", "人形机器人", "具身智能", "灵巧手", "航天", "卫星", "低空", "量子", "网安", "AI Agent",
        "电网", "变压器", "特高压", "储能", "固态电池", "光伏", "风电", "核电", "核聚变", "数据中心",
    ),
    "周期资源": (
        "涨价", "提价", "上调价格", "大跌", "暴跌", "暴涨", "限产", "停产", "检修", "配额", "反倾销",
        "现货黄金", "现货白银", "铜价", "铝价", "氧化铝", "碳酸锂", "多晶硅", "稀土", "氧化镨钕", "氧化镝",
        "稀土交易所", "钨", "锑", "煤炭", "原油", "布伦特", "WTI", "油价", "天然气", "航运", "运价", "集运",
        "磷矿", "化工", "制冷剂", "钛白粉", "PTA", "MDI",
    ),
    "消费医药": (
        "内需", "消费", "零售", "免税", "旅游", "冰雪", "酒店", "餐饮", "白酒", "啤酒", "乳业", "食品",
        "家电", "以旧换新", "国补", "育儿", "生育", "生猪", "猪价", "粮食", "种业", "电影", "票房", "免签",
        "医药", "创新药", "医保", "集采", "商保", "药监局", "FDA", "临床", "生物医药", "医疗器械", "脑机接口", "ADC", "GLP",
    ),
    "宏观政策": (
        "政治局", "国务院", "发改委", "工信部", "商务部", "财政部", "央行", "人民银行", "证监会", "美联储",
        "降准", "降息", "加息", "化债", "并购重组", "市值管理", "房地产", "楼市", "特别国债", "专项债",
        "中央经济工作会议", "政府工作报告", "十五五", "军费", "国防", "军贸", "印花税", "平准基金", "CPI", "非农",
    ),
}

FLASH_SIG_V2 = (
    "国务院", "政治局", "发改委", "工信部", "商务部", "财政部", "人民银行", "证监会", "美联储", "特朗普",
    "白宫", "众议院", "参议院", "出口管制", "芯片出口", "保留意见", "反制", "关税", "制裁", "配额",
    "SpaceX", "火箭回收", "星舰", "英伟达", "OpenAI", "Optimus", "印发", "行动计划", "补贴", "国补",
    "以旧换新", "涨价", "提价", "上调", "大跌", "暴跌", "暴涨", "断供", "停产", "限产", "获批", "突破",
    "量产", "创新高", "降准", "降息", "加息", "重大合同", "资产注入", "收购",
)

CN_MAJOR_CAT_RE = re.compile(
    r"(?:重大合同|中标.*亿|签署.*合同|资产注入|发行股份购买|重大资产重组|拟收购|业绩预增|净利润.*预增|扩产|投产|新药.*获批|临床试验批准)"
)
CN_SKIP_RE = re.compile(r"(?:进展|提示性|更正|补充|回复|问询|减持|质押|诉讼|担保|理财|募集资金|董事会|监事会|股东大会)")


class FlashNewsExtractorV2:
    """Complete overnight-first PIT flash extractor: SQLite (<=11/11) + Delta (>=11/11), zero stock_rx false kills."""

    def __init__(self, stock_names: set[str], date_min: str = "2025-01-01", date_max: str = "2026-12-23") -> None:
        mask_names = {n for n in stock_names if len(n) >= 3 and not n.startswith("中国") and n not in SAFE_INDUSTRY_WORDS}
        self.mask_rx = re.compile("|".join(map(re.escape, sorted(mask_names, key=len, reverse=True)))) if mask_names else None
        self.delta_rows: list[tuple[str, str]] = []
        if FLASH_DELTA_PQ.exists():
            fdf = pl.scan_parquet(FLASH_DELTA_PQ).select(["pub_datetime_cst", "title", "content"]).filter(
                (pl.col("pub_datetime_cst") >= "2026-11-11 00:00:00") & (pl.col("pub_datetime_cst") <= f"{date_max} 23:59:59")
            ).collect().to_pandas()
            for r in fdf.itertuples(index=False):
                t, c = str(r.title or "").strip(), str(r.content or "").strip()
                txt = t if len(t) >= 20 else (f"{t} {c[:100]}".strip() if t and c and t not in c[:40] else (c[:140] or t))
                self.delta_rows.append((str(r.pub_datetime_cst)[:19], txt))
            self.delta_rows.sort(key=lambda x: x[0])

    def _query_window(self, lo_ts: str, hi_ts: str) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        if lo_ts <= "2026-11-11 23:59:59" and FLASH_DB.exists():
            con = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
            for pdt, t, c in con.execute(
                "SELECT pub_datetime_cst, title, content FROM flash_news WHERE pub_datetime_cst > ? AND pub_datetime_cst <= ?",
                (lo_ts, min(hi_ts, "2026-11-11 21:49:05")),
            ).fetchall():
                ts, cs = str(t or "").strip(), str(c or "").strip()
                txt = ts if len(ts) >= 20 else (f"{ts} {cs[:100]}".strip() if ts and cs and ts not in cs[:40] else (cs[:140] or ts))
                rows.append((str(pdt)[:19], txt))
            con.close()
        if hi_ts >= "2026-11-11 21:49:05" and self.delta_rows:
            import bisect
            i0 = bisect.bisect_right(self.delta_rows, (lo_ts, "\uffff"))
            i1 = bisect.bisect_right(self.delta_rows, (hi_ts, "\uffff"))
            rows.extend(self.delta_rows[i0:i1])
        return rows

    def _score(self, raw_s: str, is_overnight: bool) -> tuple[int, str] | None:
        s = " ".join(raw_s.split())
        if len(s) < 15 or len(s) > 260 or FLASH_NOISE_V2.search(s):
            return None
        # Filter trivial non-China/non-US local news unless major commodity/tech
        if any(x in s for x in ("菲律宾", "奥巴马", "欧盟乳制品", "爱尔兰", "阿根廷")):
            return None
        best_b, best_c = None, 0
        for b, kws in FLASH_BUCKETS_V2.items():
            c = sum(1 for k in kws if k in s)
            if c > best_c:
                best_b, best_c = b, c
        if best_c == 0 or best_b is None:
            return None
        sc = best_c * 2 + sum(3 for w in FLASH_SIG_V2 if w in s)
        if any(x in s for x in ("我国", "中国", "国内", "国务院", "发改委", "工信部", "商务部", "特朗普", "美联储", "英伟达", "SpaceX", "稀土", "氧化镝", "氧化镨钕")):
            sc += 3
        if best_b == "宏观政策" and not any(x in s for x in ("我国", "中国", "国内", "国务院", "发改委", "工信部", "商务部", "财政部", "人民银行", "证监会", "美联储", "特朗普", "白宫", "美国", "中美")):
            return None
        if best_b == "消费医药" and any(x in s for x in ("美国", "欧洲", "英国", "日本", "韩国")) and not any(x in s for x in ("FDA", "临床", "GLP", "ADC", "创新药", "中国", "免签")):
            return None
        if is_overnight and sc < 5:
            return None
        if (not is_overnight) and sc < 6:
            return None
        return sc, best_b

    def extract_overnight_and_day(self, trade_date: str, hi_ts: str, anonymize: bool = True) -> tuple[list[str], list[str]]:
        day_rows = self._query_window(f"{trade_date} 09:00:00", f"{trade_date} 15:00:00")
        ov_rows = self._query_window(f"{trade_date} 15:00:00", hi_ts)
        seen_gr: list[set[str]] = []

        def _pick(rows: list[tuple[str, str]], is_ov: bool, cap: int) -> list[str]:
            cands = []
            for pdt, rt in rows:
                res = self._score(rt, is_overnight=is_ov)
                if res is None:
                    continue
                sc, b = res
                # Boost late-night/early-morning (00:00..09:10) breaking news by +2
                if is_ov and pdt[:10] > trade_date:
                    sc += 2
                ct = scrub_text_v2(rt, anonymize=anonymize)
                if anonymize:
                    ct = RE_CODE6.sub("[代码]", ct)
                    if self.mask_rx:
                        ct = self.mask_rx.sub("[公司]", ct)
                cands.append((sc, pdt, b, ct[:92]))
            cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            out: list[str] = []
            b_cnt: Counter[str] = Counter()
            for sc, pdt, b, txt in cands:
                if b_cnt[b] >= (3 if is_ov else 2):
                    continue
                gr = _text_grams(txt)
                if gr and any(len(gr & g) / max(len(gr | g), 1) > 0.28 for g in seen_gr):
                    continue
                seen_gr.append(gr)
                b_cnt[b] += 1
                tm_tag = "今晨" if (is_ov and pdt[:10] > trade_date) else ("昨夜" if is_ov else "昨盘")
                out.append(f"  - [{tm_tag}·{b}] {txt}")
                if len(out) >= cap:
                    break
            return out

        ov_lines = _pick(ov_rows, True, cap=8)
        day_lines = _pick(day_rows, False, cap=4)
        return ov_lines, day_lines


TGB_EXTRA_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("算力/AI硬件", ("通信", "海外链", "北美链", "算力链")),
    ("华为昇腾/国产算力", ("国产链", "自主可控", "信创")),
    ("AI应用/传媒", ("AI",)),
    ("消费/零售", ("海南", "自贸港", "平潭", "免税")),
]


def query_overnight_cninfo_sector_summary(
    trade_date: str, hi_ts: str, code_to_l3: dict[str, list[str]], l3_map: dict[str, dict[str, Any]]
) -> list[str]:
    if not CNINFO_DB.exists():
        return []
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT sec_code, title FROM notices WHERE pub_datetime_cst > ? AND pub_datetime_cst <= ?",
        (f"{trade_date} 15:00:00", hi_ts),
    ).fetchall()
    con.close()
    l3_hits: Counter[str] = Counter()
    l3_tags: dict[str, set[str]] = defaultdict(set)
    for sc, ttl in rows:
        t = str(ttl or "")
        if not CN_MAJOR_CAT_RE.search(t) or CN_SKIP_RE.search(t):
            continue
        c6 = str(sc).zfill(6)
        for lid in code_to_l3.get(c6, []):
            l3_hits[lid] += 1
            for kw in ("重大合同", "中标", "签署", "资产注入", "发行股份", "重组", "收购", "预增", "扩产", "投产", "获批", "临床"):
                if kw in t:
                    l3_tags[lid].add(kw)
    out = []
    for lid, cnt in l3_hits.most_common(4):
        tags = "/".join(sorted(l3_tags[lid])[:3]) or "业绩或资产催化"
        out.append(f"  - [隔夜公告·{l3_map[lid]['l3']}({lid})] {cnt}家重大催化({tags})")
    return out
