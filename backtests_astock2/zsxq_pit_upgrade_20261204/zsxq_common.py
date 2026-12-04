#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared constants, PIT calendar, text/ticker cleaners, and classifiers for ZSXQ PIT upgrade."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import html
import re
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
COLD_ZSXQ = DATA_DIR / "cold_data/zsxq_media/zsxq_pit_backtest.parquet"
FS_DIR = DATA_DIR / "feature_store"
TABLE1_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
TABLE2_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
CB_PIT_PQ = DATA_DIR / "a_concept_business_pit.parquet"
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
WORK_DIR = SIM / "backtests_astock2/zsxq_pit_upgrade_20261204"
OUT_THEME_PQ = FS_DIR / "zsxq_theme_pit_features.parquet"
OUT_STOCK_PQ = FS_DIR / "zsxq_stock_pit_features.parquet"

TD_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
L41_DIR = SIM / "backtests_astock/v3_long_term_strategy"
for _p in (str(TD_DIR), str(L41_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HARD_BLACKLIST_CODES: frozenset[str] = frozenset({
    "300024",  # 机器人
    "000591",  # 太阳能
    "000061",  # 农产品
    "601099",  # 太平洋
    "600558",  # 大西洋
    "603883",  # 老百姓
    "603888",  # 新华网
    "603000",  # 人民网
    "300959",  # 线上线下
    "301277",  # 新天地
    "000402",  # 金融街
    "002561",  # 徐家汇
    "600663",  # 陆家嘴
    "600648",  # 外高桥
    "000430",  # 张家界
    "600977",  # 中国电影
    "000931",  # 中关村
    "601008",  # 连云港
    "300005",  # 探路者
})
DATA_VENDOR_CODES: frozenset[str] = frozenset({"300033", "300059", "601519"})  # 同花顺/东方财富/大智慧
MINUTES_AUTHORS: frozenset[str] = frozenset({"纪要小能手", "纪要小助手"})
REPORT_AUTHORS: frozenset[str] = frozenset({"研报小能手", "研报小助手", "研报小助理"})
FLASH_AUTHORS: frozenset[str] = frozenset({"August"})

_RE_HASHTAG = re.compile(r'<e\s+type="hashtag"[^>]*?title="([^"]*)"[^>]*?/?>', re.IGNORECASE)
_RE_TAG = re.compile(r'<e\s+[^>]*?/?>|<[^>]+>', re.IGNORECASE)
_RE_BRACKET_PFX = re.compile(r'【[^】]{1,48}】')
_RE_SQ_BROKER = re.compile(r'\[[^\]]{1,48}(?:证券|策略|研究|团队|纪要|首席)[^\]]{0,24}\]')
_RE_LINE_BROKER = re.compile(
    r'(?m)^[#@\s]*(?:[\u4e00-\u9fa5]{2,6})(?:证券|研究|策略|宏观|电子|通信|计算机|机械|化工|医药|电新|军工|有色|汽车|非银|团队|首席|研究所)[^。\n：:]{0,24}[：:]'
)
_RE_BROKER_CITE = re.compile(
    r'[\u4e00-\u9fa5]{2,6}(?:证券|期货)(?:研究|策略|宏观|电子|通信|计算机|机械|化工|医药|电新|军工|有色|汽车|非银|团队|首席|研究所|分析师|指出|认为|观点|表示|称|测算|预计|发布|研报)'
)
_RE_DATA_SRC = re.compile(r'(?:数据来源|资料来源|图表来源|整理|制图)[：:][^\n]{0,80}')
_RE_NEG_HIKE = re.compile(r'(?:无实质|未见|并没有|不存在|并未|未)(?:产品|明显)?(?:涨价|提价|断供|缺货|紧缺)')

RE_PRICE_HIKE = re.compile(
    r'(?<![无未没不])(?:涨价|提价|调涨|涨价函|发函涨价|宣布涨价|上调报价|报价上调|报价上涨|'
    r'出厂价上调|加工费上调|价格上调|价格大涨|价格飙升|价格上涨|上调售价|上调价格|'
    r'运费大涨|海运涨价|价格创.{0,6}新高|断供|缺货|紧缺|供不应求|产能紧张|停产|限产|减产|'
    r'不可抗力|出口管制|禁运|禁止出口|配额削减|交期拉长|交付延迟|一货难求|库存见底|断货|供应中断)'
)
RE_ORDER_CAT = re.compile(
    r'(?:中标|中选|拟中标|预中标|签署.{0,8}合同|签订.{0,8}合同|获得.{0,6}定点|定点通知|定点项目|'
    r'大单|新签订单|在手订单|订单饱满|订单大增|订单翻倍|订单超预期|扩产|新建产能|产能释放|'
    r'批量交付|批量供货|进入.{0,8}供应链|正式量产|商业化落地|获批上市|NDA获批|业绩预增)'
)
RE_RECAP_HEAD = re.compile(
    r'(?:今日涨停|今日跌停|今日复盘|盘面复盘|涨停复盘|行情复盘|市场复盘|大盘复盘|盘后复盘|'
    r'龙虎榜复盘|收盘点评|连板梯队|炸板率|封板率|昨日涨停|涨停原因|昨日连板|今日连板|'
    r'(?:^|\n)\s*(?:收评|午评|早评)[：:\s|]|今日板块(?:大涨|普涨|领涨))'
)
RE_STOCK_RISK = re.compile(
    r'(?:避雷针|拟减持|计划减持|减持不超过|减持不超|大比例解禁|解禁规模|解禁比例|立案调查|'
    r'收到立案|退市风险|退市整理|实施.*风险警示|警示函|监管函|关注函|问询函|停牌核查|'
    r'业绩预亏|业绩亏损|业绩下修|大幅下修|下调业绩|商誉减值|股权冻结|账户冻结|债务违约|'
    r'涉嫌违纪|涉嫌违法|被调查|行政处罚|终止收购|终止筹划|取消订单|ST风险|暴雷|财务造假)'
)
RE_MACRO_RISK_ONLY = re.compile(r'(?:AIAE指标|美股风险|美联储|非农数据|美国CPI|美债收益率|全球GDP|关税提案)')
RE_AD_SPAM = re.compile(r'(?:扫码进群|加微信|免费领取|点击链接加入|推广广告|免责声明仅供内部)')
RE_FILE_EXT = re.compile(r'\.(?:pdf|docx?|xlsx?|pptx?)\b', re.IGNORECASE)
RE_CODE6_ANY = re.compile(r'(?<!\d)(\d{6})(?!\d)')
RE_NORM_STRIP = re.compile(r'[\s\u2800\u3000\W_]+')


def decode_zsxq_text(raw: str) -> str:
    """Strip ZSXQ XML tags while preserving URL-decoded hashtag text and removing braille blanks."""
    if not raw:
        return ""
    def _rep_ht(m: re.Match) -> str:
        val = urllib.parse.unquote(m.group(1) or "")
        return f" {val} "
    s = _RE_HASHTAG.sub(_rep_ht, raw)
    s = _RE_TAG.sub(" ", s)
    s = html.unescape(s).replace("\u2800", " ").replace("\u3000", " ")
    s = re.sub(r'[ \t]+', ' ', s)
    return s.strip()


def strip_broker_and_sources(text: str) -> str:
    """Remove brokerage header tags, citations, and data-source footers before stock-name checks."""
    s = _RE_BRACKET_PFX.sub(" ", text or "")
    s = _RE_SQ_BROKER.sub(" ", s)
    s = _RE_LINE_BROKER.sub(" ", s)
    s = _RE_BROKER_CITE.sub(" ", s)
    s = _RE_DATA_SRC.sub(" ", s)
    return s


def load_trading_calendar(extra_live_date: str = "2026-12-04") -> list[str]:
    """Load sorted A-share trading dates >= 2025-01-02 from a_daily + confirmed live trading date."""
    tbl = ds.dataset(A_DAILY_PQ).scanner(
        columns=["date"],
        filter=ds.field("date") >= pd.Timestamp("2024-11-01"),
    ).to_table()
    dts = sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for d in tbl.column("date").unique().to_pylist() if d})
    if extra_live_date and extra_live_date not in dts:
        dts.append(extra_live_date)
        dts.sort()
    return dts


def assign_pit_buckets(
    dates: list[str],
    parsed_times: list[str],
    cal_dates: list[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Recompute strict PIT session_bucket, next_open_trade_date, eod_trade_date, preopen_trade_date."""
    cal_set = set(cal_dates)
    n_cal = len(cal_dates)
    sb_out: list[str] = []
    next_open_out: list[str] = []
    eod_out: list[str] = []
    preopen_out: list[str] = []
    for dt_s, pt_s in zip(dates, parsed_times):
        hhmm = pt_s[11:16] if len(pt_s) >= 16 else "00:00"
        pl = bisect.bisect_left(cal_dates, dt_s)
        pr = bisect.bisect_right(cal_dates, dt_s)
        if dt_s in cal_set:
            if hhmm < "09:25":
                sb = "PRE_OPEN"
                n_open = dt_s
                eod_dt = dt_s
                pre_dt = dt_s
            elif hhmm < "15:00":
                sb = "INTRADAY"
                n_open = cal_dates[pr] if pr < n_cal else dt_s
                eod_dt = dt_s
                pre_dt = ""
            else:
                sb = "POST_CLOSE"
                n_open = cal_dates[pr] if pr < n_cal else dt_s
                eod_dt = dt_s
                pre_dt = n_open if n_open > dt_s else ""
        else:
            sb = "NON_TRADE_DAY"
            n_open = cal_dates[pl] if pl < n_cal else cal_dates[-1]
            eod_dt = n_open
            pre_dt = n_open
        sb_out.append(sb)
        next_open_out.append(n_open)
        eod_out.append(eod_dt)
        preopen_out.append(pre_dt)
    return sb_out, next_open_out, eod_out, preopen_out


def load_pit_stock_universe() -> tuple[dict[str, tuple[str, str, str]], set[str]]:
    """Load {code6: (name, first_date, last_date)} and brokerage code set from local PIT tables."""
    import pyarrow.parquet as pq
    t1 = pq.read_table(
        TABLE1_PQ, columns=["date", "code6", "name"], filters=[("date", ">=", "2025-01-01")]
    ).to_pandas()
    grp = t1.sort_values(["code6", "date"]).groupby("code6", sort=False)
    first_dt = grp["date"].first()
    last_dt = grp["date"].last()
    last_nm = grp["name"].last()
    uni = {
        str(c): (str(last_nm[c]), str(first_dt[c]), str(last_dt[c]))
        for c in first_dt.index
    }
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "sw2"])
    broker_codes = {
        str(c).zfill(6)
        for c, s2 in zip(sw["code"], sw["sw2"])
        if str(s2) == "证券Ⅱ"
    }
    return uni, broker_codes


def batch_simhash64(norm_texts: list[str], batch_size: int = 20000) -> list[int]:
    """Compute fast vectorized 64-bit SimHash over stride-2 character 4-grams."""
    import zlib
    n = len(norm_texts)
    out = [0] * n
    w_lut = np.arange(8, dtype=np.uint64)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        m = end - start
        hashes = []
        pidx = []
        for local_i, s in enumerate(norm_texts[start:end]):
            ss = s[:180]
            ln = len(ss)
            if ln < 4:
                if ln > 0:
                    b = ss.encode("utf-8")
                    out[start + local_i] = ((zlib.crc32(b) & 0xFFFFFFFF) << 32) | (zlib.adler32(b) & 0xFFFFFFFF)
                continue
            for j in range(0, ln - 3, 2):
                g = ss[j:j + 4].encode("utf-8")
                hashes.append(((zlib.crc32(g) & 0xFFFFFFFF) << 32) | (zlib.adler32(g) & 0xFFFFFFFF))
                pidx.append(local_i)
        if not hashes:
            continue
        h_u64 = np.array(hashes, dtype=np.uint64)
        u8 = np.frombuffer(h_u64.tobytes(), dtype=np.uint8).reshape(-1, 8)
        bits = np.unpackbits(u8, axis=1).astype(np.int16) * 2 - 1
        acc = np.zeros((m, 64), dtype=np.int32)
        np.add.at(acc, np.array(pidx, dtype=np.int32), bits)
        pos_u8 = np.packbits((acc > 0).astype(np.uint8), axis=1)
        sh_u64 = np.frombuffer(pos_u8.tobytes(), dtype=np.uint64)
        for local_i in range(m):
            if len(norm_texts[start + local_i]) >= 4:
                out[start + local_i] = int(sh_u64[local_i])
    return out
