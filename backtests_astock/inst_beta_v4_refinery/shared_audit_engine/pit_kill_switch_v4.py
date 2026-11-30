#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
pit_kill_switch_v4.py
InstBeta V4 Shared Automated PIT Fundamental + Notice + Crowding Kill-Switch Engine.

Unified integration of:
  - 7 mandatory PIT data hygiene assertions (close / qfq_factor division, YTD -> _q/TTM,
    retaining is_restated == 1, deduplicating preannounce on 归属于上市公司股东的净利润,
    recomputing cninfo avail_trade_date from pub_datetime_cst < 09:20 CST, causal SW2021,
    and Xueqiu > 15:00 CST shift).
  - Wave 9 empirical KS_01 .. KS_15 rules with precise sector exemptions + 4 core PIT
    hygiene vetoes (isST, Non-Std Audit Opinion, Severe Preannounce Cut, Preannounce NR Text).
  - Clean separation of Layer 1 (Fundamental/Valuation/PM/XQ 10Y continuous 2016..2026)
    vs Layer 2 (Notices: auditing the 75x 2022-2024 sparsity vs 2025-2026 dense OOS & 09:25 live).
  - Exposes Health Gate raw PIT feature extraction (`get_health_inputs`) for Wave 9 0-100 rubric.

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import mmap
import re
import resource
import sqlite3
import sys
import time
from datetime import date as _date, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
PM_PATH = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
FH_PATH = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
XQ_DB_PATH = DATA_DIR / "xueqiu_guba_5y_pit.db"
ENGINE_DIR = Path(__file__).resolve().parent

CACHE_SCHEMA_VERSION = "ks_v4_wave9_unified_v1"

SW2014_P4 = {
    "1104": "农林牧渔", "1105": "农林牧渔", "1106": "农林牧渔", "1107": "农林牧渔",
    "2101": "石油石化", "2102": "煤炭", "2103": "钢铁", "2104": "石油石化",
    "2201": "石油石化", "2203": "基础化工", "2204": "基础化工", "2205": "基础化工",
    "2206": "基础化工", "2207": "基础化工", "2301": "钢铁", "2302": "钢铁",
    "2401": "有色金属", "2402": "基础化工", "2405": "有色金属",
    "2501": "建筑材料", "2502": "建筑装饰", "2601": "机械设备", "2602": "机械设备",
    "2603": "机械设备", "2604": "电力设备", "2605": "机械设备",
    "2701": "电子", "2702": "电子", "2705": "电子", "2801": "汽车",
    "2802": "汽车", "2803": "汽车", "3101": "汽车", "3102": "汽车",
    "3103": "国防军工", "3104": "汽车", "3201": "通信", "3202": "计算机",
    "3301": "家用电器", "3401": "食品饮料", "3402": "食品饮料",
    "3403": "食品饮料", "3404": "食品饮料", "3501": "纺织服饰", "3502": "纺织服饰",
    "3601": "轻工制造", "3602": "轻工制造", "3603": "轻工制造", "3604": "社会服务",
    "3701": "医药生物", "3703": "医药生物", "3704": "医药生物",
    "3705": "医药生物", "3706": "医药生物", "4101": "公用事业",
    "4102": "环保", "4104": "环保", "4201": "交通运输", "4202": "交通运输",
    "4203": "交通运输", "4204": "交通运输", "4205": "交通运输", "4206": "交通运输",
    "4207": "交通运输", "4208": "交通运输", "4302": "房地产",
    "4401": "银行", "4402": "非银金融", "4403": "非银金融", "4404": "非银金融",
    "4501": "商贸零售", "4505": "商贸零售", "4601": "社会服务",
    "4602": "社会服务", "4603": "社会服务", "4604": "社会服务", "4605": "社会服务",
    "4701": "通信", "4702": "传媒", "4703": "计算机", "4704": "传媒",
    "4801": "银行", "4903": "非银金融", "6203": "建筑装饰", "6205": "建筑装饰",
    "6302": "电力设备", "6303": "电力设备", "6304": "电力设备",
    "6401": "机械设备", "6402": "机械设备", "6403": "机械设备", "6404": "机械设备",
    "7101": "计算机", "7102": "计算机", "7201": "传媒", "7202": "传媒",
    "7203": "传媒", "7301": "通信", "7302": "通信",
}
SW_P2 = {
    "11": "农林牧渔", "21": "煤炭", "22": "基础化工", "23": "钢铁", "24": "有色金属",
    "25": "建筑材料", "26": "机械设备", "27": "电子", "28": "汽车", "31": "汽车",
    "32": "通信", "33": "家用电器", "34": "食品饮料", "35": "纺织服饰",
    "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "44": "非银金融", "45": "商贸零售", "46": "社会服务",
    "47": "计算机", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工",
    "71": "计算机", "72": "传媒", "73": "通信", "74": "煤炭", "75": "石油石化",
    "76": "环保", "77": "美容护理",
}

SEC_FINANCIALS = {"银行", "非银金融"}
SEC_GM_EXEMPT = {"银行", "非银金融", "房地产", "建筑装饰"}
SEC_LOWBASE_EXEMPT = {"银行", "非银金融", "农林牧渔"}
SEC_RE_DEF_CON = {"房地产", "建筑装饰", "国防军工", "银行", "非银金融"}
SEC_CL_EXEMPT = {
    "银行", "非银金融", "房地产", "美容护理", "纺织服饰", "商贸零售",
    "社会服务", "交通运输", "公用事业", "石油石化", "钢铁", "煤炭",
    "有色金属", "农林牧渔",
}
SEC_SOLV_EXEMPT = {"银行", "非银金融", "公用事业", "建筑装饰", "交通运输", "房地产"}
SEC_RESIGN_SOE_EXEMPT = {"银行", "非银金融", "公用事业", "交通运输"}

# Notice regexes aligned strictly with Wave 9 pit_kill_switch_rules.json
RE_RED_PLAN = re.compile(r"减持.*(计划|预披露|股份)|集中竞价减持|大宗交易减持|拟减持")
RE_RED_CTRL = re.compile(r"控股股东|实际控制人|实控人|第一大股东|持股5%以上|5%以上股东|董事|高管|高级管理人员|董事长|总经理|财务总监|核心技术")
RE_RED_DONE = re.compile(r"减持.*(结果|完成|完毕|届满|期满|提前终止|终止减持|实施完毕|实施情况)")
RE_RED_EXCL = re.compile(r"不减持|承诺不减持|增持|回购|误操作")

RE_RESIGN = re.compile(r"辞职|辞任|离任|不再担任")
RE_RESIGN_EXCL = re.compile(r"独立董事|监事|证券事务代表|职工代表|届满|换届|任期届满|退休|工作调动|独立非执行董事")
RE_RESIGN_CRIT = re.compile(r"财务总监|财务负责人|CFO|核心技术|总工程师|生产总监|技术总监|实际控制人")
RE_RESIGN_EXEC = re.compile(r"财务总监|财务负责人|CFO|核心技术|总工程师|生产总监|技术总监|副总经理|副总裁|总经理|总裁|董事长|高级管理人员|高管|董事|董事会秘书|董秘|首席执行官|CEO")

RE_DETENTION_INV = re.compile(r"被留置|留置调查|留置.*公告|立案调查|立案告知书|中国证监会立案|涉嫌.*违法违规|重大违法强制退市")
RE_DETENTION_CLEAR = re.compile(r"解除留置|立案调查.*(结束|结案|完毕)|不予立案")
RE_DELIST_RISK = re.compile(r"实施退市风险警示|实施其他风险警示|被实施.*风险警示|即将被实施.*风险警示|可能被实施.*风险警示|终止上市风险提示|暂停上市风险提示|退市风险")
RE_DELIST_CLEAR = re.compile(r"撤销.*风险警示|申请撤销|争取撤销")
RE_REG_HARD = re.compile(r"立案调查|立案告知书|中国证监会立案|警示函|监管函|监管工作函|监管关注|实施退市风险警示|退市风险|行政处罚|公开谴责|纪律处分")
RE_REG_INQ = re.compile(r"问询函|关注函")
RE_REG_FIN_INQ = re.compile(r"向特定对象发行|再融资|可转债|发行股份|IPO|首发|创业板|北交所")

RE_IMPAIRMENT = re.compile(r"计提.*减值|资产减值|商誉减值")
RE_LOCKUP = re.compile(r"限售股.*上市流通|首次公开发行.*上市流通|限售股份上市流通")
RE_MA_TERM = re.compile(r"终止.*(重大资产重组|发行股份购买|重组|并购)")
RE_PLEDGE_STRESS = re.compile(r"补充质押|冻结|轮候|平仓|违约|50%|60%|70%|80%")
RE_PLEDGE_REL = re.compile(r"解除质押")

RE_AUDIT_NOTICE = re.compile(r"无法表示意见|否定意见|保留意见")
RE_AUDIT_CLEAR = re.compile(r"消除|已消除")
RE_PREANN_REV_DOWN = re.compile(r"(业绩预告|业绩快报).*修正|修正.*(业绩预告|业绩快报)")
RE_PREANN_REV_NEG = re.compile(r"下修|下调|亏损|由盈转亏|大幅减少|减少|下降")
RE_PREANN_NR_TEXT = re.compile(r"政府补助|财政补贴|资产处置|股权转让|公允价值变动|拆迁|补偿|非经常性损益|营业外收入|火灾|基数较低|同期基数|低基数")

RULE_META = {
    "KS_00_IS_ST_PIT":        ("Hygiene_ST",      "fundamental", "ST/*ST状态(isST==1)"),
    "KS_00_AUDIT_NON_STD":    ("Hygiene_Audit",   "fundamental", "审计非标意见(无法表示/否定/保留意见)"),
    "KS_00_PREANN_LOSS_CUT":  ("Hygiene_PreAnn",  "fundamental", "业绩预告首亏/增亏/续亏/大幅预减<=-50%或下修"),
    "KS_00_PREANN_NR_TEXT":   ("Hygiene_PreAnn",  "fundamental", "业绩预告高增但理由为政府补助/处置/低基数且扣非背离"),
    "KS_01":                  ("Fin_GMCliff",     "fundamental", "单季毛利率环比<=-6pp且同比<=-3pp(豁免金融地产建筑及负转正)"),
    "KS_01_SEVERE":           ("Fin_GMCliff",     "fundamental", "单季毛利率深度悬崖(环比<=-8pp且同比<=-5pp,豁免金融地产建筑)"),
    "KS_02":                  ("Fin_FakeBoom",    "fundamental", "低基数假暴涨(YoY>=200%+低基数+扣非QoQ<-25%+毛利QoQ<-4pp+ret120>=0+非Q1)"),
    "KS_03":                  ("Fin_DeadInv",     "fundamental", "死库存暴增+失血(库存YoY>35%+剪刀差>20pp+缺现金+毛利QoQ<-1.5pp)"),
    "KS_04":                  ("Fin_CashBleed",   "fundamental", "连续两季单季OCF<0且YTD/TTM OCF<0(盈利假现金,豁免金融地产基建军工)"),
    "KS_05":                  ("Fin_OrderCliff",  "fundamental", "预收/合同负债环比<=-35%且同比<=-15%(预收>=2%营收,豁免14类非预收行业)"),
    "KS_06":                  ("Fin_NonRec",      "fundamental", "非经常性损益虚增(扣非TTM<=0或<30%归母+OCF/NI<0.8+无单季拐点)"),
    "KS_07":                  ("Fin_Goodwill",    "hybrid",      "商誉炸弹/资产减值(商誉/净资产>=30%且扣非YoY<=-25%或减值公告+毛利降)"),
    "KS_08":                  ("Fin_Solvency",    "fundamental", "高负债流动性枯竭(资产负债率>=75%+现金<8%+缺现金,豁免金融公用基建交运地产)"),
    "KS_09":                  ("Notice_Gov",      "notice",      "核心高管/CFO/核心技术非换届辞职集群(90d内>=2人或关键技术财务岗,豁免>=500亿国企)"),
    "KS_10":                  ("Notice_Supply",   "notice",      "180d未完成实控人/大股东/高管减持窗口且叠加毛利/破MA20走弱"),
    "KS_11":                  ("Notice_Reg",      "notice",      "被留置/立案调查/警示函/监管函/退市风险/非融资问询叠加基本面走弱(60d)"),
    "KS_12":                  ("Notice_Supply",   "hybrid",      "低流通(<25%)巨额解禁或上市周年悬崖(PE>40/<0或OCF/NI<0.6)"),
    "KS_13":                  ("Notice_Gov",      "notice",      "终止重大重组/高危补充质押冻结危机(60d,豁免常规解除质押)"),
    "KS_14":                  ("Crowd_Trap",      "fundamental", "周期见顶低PE高YoY价值陷阱(PE<20+高YoY+毛利降+Top50减仓或库存恶化)"),
    "KS_15":                  ("Crowd_Poison",    "fundamental", "机构抱团高位踩踏(Top50>=12席且减仓)或涨停散户雪球接盘毒药(5d>=2贴)"),
}

CALIBRATED_CONFIG_NAME = "calibrated_rules_v4.json"
DEFAULT_HARD_KILL_RULES = {
    "KS_00_IS_ST_PIT",
    "KS_00_AUDIT_NON_STD",
    "KS_00_PREANN_NR_TEXT",
    "KS_01_SEVERE",
    "KS_03",
    "KS_04",
    "KS_07",
    "KS_08",
    "KS_09",
    "KS_10",
    "KS_11",
    "KS_12",
    "KS_13",
    "KS_15",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def norm_code(x: str) -> str:
    s = str(x).strip()
    if "." in s:
        s = s.split(".")[0]
    return s.zfill(6)


def _to_ord(d_s: str) -> int:
    try:
        return _date(int(d_s[:4]), int(d_s[5:7]), int(d_s[8:10])).toordinal()
    except Exception:
        return -1


def _default_cache_dir(as_of_cutoff_date: str | None = None) -> Path:
    if as_of_cutoff_date:
        return ENGINE_DIR / f"_cache_killswitch_cutoff_{as_of_cutoff_date.replace('-', '')}"
    return ENGINE_DIR / "_cache_killswitch"


def recompute_avail_trade_date(pub_dt_arr: np.ndarray, cal_dates: np.ndarray) -> np.ndarray:
    """
    Recompute PIT available trading date strictly from `pub_datetime_cst`:
      - If pub_date is a trading day AND pub_time < '09:20:00' -> avail = pub_date (same day open)
      - Else -> avail = first trading day STRICTLY > pub_date.
    """
    n = len(pub_dt_arr)
    out = np.full(n, "", dtype="<U10")
    if n == 0 or len(cal_dates) == 0:
        return out
    pub_s = pd.Series(pub_dt_arr).astype(str).str.strip()
    pub_d = pub_s.str.slice(0, 10).to_numpy("<U10")
    pub_t = pub_s.str.slice(11, 19).to_numpy("<U8")
    pub_t = np.where(np.char.str_len(pub_t) < 5, "00:00:00", pub_t)

    T = len(cal_dates)
    idx_le = np.searchsorted(cal_dates, pub_d, side="left")
    is_trd_day = (idx_le < T) & (cal_dates[np.minimum(idx_le, T - 1)] == pub_d)
    same_day_ok = is_trd_day & (pub_t < "09:20:00")
    idx_gt = np.searchsorted(cal_dates, pub_d, side="right")
    final_idx = np.where(same_day_ok, idx_le, idx_gt)
    valid = (final_idx >= 0) & (final_idx < T)
    out[valid] = cal_dates[final_idx[valid]]
    return out


def _xueqiu_causal_indices(ts_list: list[str], cal_dates: np.ndarray) -> np.ndarray:
    """Shift Xueqiu posts > 15:00:00 CST on trading days to next trading day."""
    if not ts_list:
        return np.array([], dtype=np.int32)
    s = pd.Series(ts_list, dtype=str)
    d_part = s.str.slice(0, 10).to_numpy("<U10")
    t_part = s.str.slice(11, 19).to_numpy("<U8")
    T = len(cal_dates)
    idx = np.searchsorted(cal_dates, d_part, side="left")
    is_trd = (idx < T) & (cal_dates[np.minimum(idx, T - 1)] == d_part)
    after = is_trd & (t_part > "15:00:00")
    idx = idx + after.astype(np.int32)
    return idx.astype(np.int32)


def _classify_notice_row(title: str, ann_type: str) -> tuple[list[str], bool, bool]:
    t = str(title or "")
    at = str(ann_type or "")
    tags: list[str] = []
    is_red_done = False
    is_clearing = False

    if RE_DETENTION_CLEAR.search(t) or RE_DELIST_CLEAR.search(t):
        is_clearing = True
        if RE_DETENTION_CLEAR.search(t):
            tags.append("CLEAR_DETENTION")
        if RE_DELIST_CLEAR.search(t):
            tags.append("CLEAR_DELIST")

    is_det = bool(RE_DETENTION_INV.search(t) and not RE_DETENTION_CLEAR.search(t))
    is_del = bool(RE_DELIST_RISK.search(t) and not RE_DELIST_CLEAR.search(t))
    is_rhard = bool(
        is_det or is_del or RE_REG_HARD.search(t)
        or at in ("警示函公告", "处罚", "深交所股票监管函", "上交所股票监管工作函", "北交所纪律处罚")
    )
    if is_rhard:
        tags.append("REG_HARD")
    elif RE_REG_INQ.search(t):
        tags.append("REG_FIN_INQ" if RE_REG_FIN_INQ.search(t) else "REG_INQ")

    if RE_RESIGN.search(t) and not RE_RESIGN_EXCL.search(t) and RE_RESIGN_EXEC.search(t):
        if RE_RESIGN_CRIT.search(t):
            tags.append("EXEC_RESIGN_CRIT")
        else:
            tags.append("EXEC_RESIGN_EXEC")

    if ("减持" in t or "减持" in at or at == "股东/实际控制人股份减持") and not RE_RED_EXCL.search(t):
        if RE_RED_DONE.search(t):
            is_red_done = True
            tags.append("RED_DONE")
        elif RE_RED_PLAN.search(t) or at in ("股东/实际控制人股份减持", "高管人员持股变动"):
            if RE_RED_CTRL.search(t) or at in ("股东/实际控制人股份减持", "高管人员持股变动"):
                tags.append("RED_PLAN_CTRL")

    if RE_IMPAIRMENT.search(t):
        tags.append("IMPAIRMENT")

    if RE_LOCKUP.search(t) or at == "限售股份上市流通":
        tags.append("LOCKUP_UNLOCK")

    if RE_MA_TERM.search(t):
        tags.append("MA_TERM")

    if ("质押" in t or at == "股份质押、冻结") and not RE_PLEDGE_REL.search(t):
        tags.append("PLEDGE_STRESS" if RE_PLEDGE_STRESS.search(t) else "PLEDGE_GEN")

    if RE_AUDIT_NOTICE.search(t) and not RE_AUDIT_CLEAR.search(t):
        tags.append("AUDIT_NON_STD")

    if RE_PREANN_REV_DOWN.search(t) and RE_PREANN_REV_NEG.search(t):
        tags.append("PREANN_REV_DOWN")

    return tags, is_red_done, is_clearing


def _to_f16(arr: np.ndarray, lo: float = -60000.0, hi: float = 60000.0) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        clipped = np.where(np.isfinite(arr), np.clip(arr, lo, hi), np.nan)
        return clipped.astype(np.float16)


def _build_price_arrays(cdir: Path, as_of_cutoff_date: str | None) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict]:
    date_set: set[str] = set()
    code_set: set[str] = set()
    max_adj_diff_a = 0.0
    max_adj_diff_bj = 0.0
    delist_qfq_bad = 0

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=80_000, columns=["date", "ticker", "close", "adj_close", "volume", "qfq_factor"]):
            bdf = batch.to_pandas()
            del batch
            d_s = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m_cut = (d_s >= "2015-01-01") & ((d_s <= as_of_cutoff_date) if as_of_cutoff_date else True)
            if not m_cut.any():
                del bdf, d_s
                continue
            bdf = bdf[m_cut]
            d_s = d_s[m_cut]
            if fn == "a_daily.parquet":
                date_set.update(np.unique(d_s).tolist())
            code_set.update(bdf["ticker"].astype(str).str.slice(0, 6).str.zfill(6).unique().tolist())
            chk = (bdf["volume"] > 0) & (bdf["qfq_factor"] > 0) & (bdf["close"] > 0) & np.isfinite(bdf["adj_close"])
            if chk.any():
                diff = float(np.max(np.abs(bdf.loc[chk, "adj_close"] - bdf.loc[chk, "close"] / bdf.loc[chk, "qfq_factor"])))
                if fn == "a_daily.parquet":
                    max_adj_diff_a = max(max_adj_diff_a, diff)
                elif fn == "bj_daily.parquet":
                    max_adj_diff_bj = max(max_adj_diff_bj, diff)
            if fn == "a_delisted_daily.parquet":
                delist_qfq_bad += int((np.abs(bdf["qfq_factor"].fillna(1.0) - 1.0) > 1e-6).sum())
            del bdf, d_s
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    assert max_adj_diff_a < 1e-4, f"a_daily adj_close != close/qfq_factor diff={max_adj_diff_a}"
    assert max_adj_diff_bj < 1e-4, f"bj_daily adj_close != close/qfq_factor diff={max_adj_diff_bj}"
    assert delist_qfq_bad == 0, f"a_delisted_daily qfq_factor != 1.0 count={delist_qfq_bad}"

    cal_dates = np.array(sorted(date_set), dtype="<U10")
    all_codes = np.array(sorted(code_set), dtype="<U6")
    code_to_idx = {str(c): i for i, c in enumerate(all_codes)}
    np.save(cdir / "calendar.npy", cal_dates)
    np.save(cdir / "codes.npy", all_codes)

    N, T = len(all_codes), len(cal_dates)
    raw_close = np.full((N, T), np.nan, dtype=np.float32)
    adj_close = np.lib.format.open_memmap(cdir / "_tmp_adj_close.npy", mode="w+", dtype=np.float32, shape=(N, T))
    for s0 in range(0, N, 1000):
        adj_close[s0 : min(N, s0 + 1000)] = np.nan
    eff_cut = as_of_cutoff_date or str(cal_dates[-1])

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=80_000, columns=["date", "ticker", "close", "volume", "qfq_factor"]):
            bdf = batch.to_pandas()
            del batch
            d_s = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = (d_s >= "2015-01-01") & (d_s <= eff_cut) & (bdf["volume"].to_numpy() > 0) & (bdf["close"].to_numpy() > 0) & (bdf["qfq_factor"].to_numpy() > 0)
            if not m.any():
                del bdf, d_s
                continue
            bdf = bdf[m]
            d_s = d_s[m]
            ti = np.searchsorted(cal_dates, d_s, side="left")
            ok_t = (ti < T) & (cal_dates[np.minimum(ti, T - 1)] == d_s)
            si = bdf["ticker"].astype(str).str.slice(0, 6).str.zfill(6).map(code_to_idx).fillna(-1).to_numpy(np.int32)
            ok = ok_t & (si >= 0)
            if ok.any():
                s_v = si[ok]
                t_v = ti[ok]
                rc = bdf["close"].to_numpy(np.float32)[ok]
                qf = bdf["qfq_factor"].to_numpy(np.float32)[ok]
                raw_close[s_v, t_v] = rc
                adj_close[s_v, t_v] = rc / qf
            del bdf, d_s
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    adj_close.flush()
    has_any_px = np.zeros(N, dtype=bool)
    first_tid = np.full(N, T, dtype=np.int16)
    for t in range(T - 1, -1, -1):
        fin_t = np.isfinite(adj_close[:, t])
        first_tid[fin_t] = np.int16(t)
        has_any_px |= fin_t
    np.save(cdir / "first_tid.npy", first_tid)

    # is_limit_up packed first, then immediately FREE raw_close!
    flags = np.lib.format.open_memmap(cdir / "daily_flags.npy", mode="w+", dtype=np.uint8, shape=(N, T))
    for s0 in range(0, N, 1000):
        flags[s0 : min(N, s0 + 1000)] = 0
    is_68 = np.array([c.startswith("68") for c in all_codes], dtype=bool)
    is_30 = np.array([c.startswith("30") for c in all_codes], dtype=bool)
    is_bj = np.array([c.startswith(("8", "4", "92")) for c in all_codes], dtype=bool)
    for t in range(1, T):
        pc = raw_close[:, t - 1]
        d_t = str(cal_dates[t])
        thr = np.where(is_68 | (is_30 & (d_t >= "2020-08-24")), 1.195, np.where(is_bj, 1.295, 1.095))
        lu = np.isfinite(pc) & (pc > 0) & np.isfinite(raw_close[:, t]) & (raw_close[:, t] >= pc * thr)
        flags[lu, t] |= np.uint8(2)
    del raw_close
    gc.collect()

    # Causal SW2 grid (int16 ~ 33 MB)
    sw_raw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw_raw["code"] = sw_raw["code"].astype(str).str.zfill(6)
    sw_raw["start_date"] = sw_raw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    sw_raw["end_date"] = sw_raw["end_date"].fillna("2099-12-31").astype(str).str.slice(0, 10)
    sw_raw = sw_raw[sw_raw["start_date"] <= eff_cut].copy()
    ic_s = sw_raw["industry_code"].astype(str).str.strip().tolist()
    s1_s, s2_s = sw_raw["sw1"].tolist(), sw_raw["sw2"].tolist()
    for ii in range(len(sw_raw)):
        if pd.isna(s1_s[ii]) or not s1_s[ii]:
            mp = SW2014_P4.get(ic_s[ii][:4], SW_P2.get(ic_s[ii][:2], "未知"))
            s1_s[ii] = mp
            if pd.isna(s2_s[ii]) or not s2_s[ii]:
                s2_s[ii] = mp
    sw2_names = sorted({str(x) for x in s2_s if pd.notna(x) and x} | {"未知"})
    sw2_to_id = {n: idx for idx, n in enumerate(sw2_names)}
    sw2_grid = np.full((N, T), sw2_to_id["未知"], dtype=np.int16)
    for c_v, sd_v, ed_v, s2_v in zip(sw_raw["code"], sw_raw["start_date"], sw_raw["end_date"], s2_s):
        sid = code_to_idx.get(str(c_v), -1)
        if sid < 0:
            continue
        i0 = int(np.searchsorted(cal_dates, str(sd_v), side="left"))
        i1 = int(np.searchsorted(cal_dates, str(ed_v), side="right"))
        if i1 > i0:
            sw2_grid[sid, i0:i1] = sw2_to_id.get(str(s2_v) if pd.notna(s2_v) and s2_v else "未知", sw2_to_id["未知"])
    del sw_raw

    # 1D O(N) rolling 20d sum & SW2 breadth (70 KB RAM instead of 335 MB cumsum matrices!)
    n_sw2 = len(sw2_names)
    sw2_ret20 = np.full((n_sw2, T), np.nan, dtype=np.float32)
    sw2_br = np.full((n_sw2, T), np.nan, dtype=np.float32)
    roll_sum = np.zeros(N, dtype=np.float64)
    roll_cnt = np.zeros(N, dtype=np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(T):
            col_t = adj_close[:, t]
            fin_t = np.isfinite(col_t)
            roll_sum[fin_t] += col_t[fin_t]
            roll_cnt[fin_t] += 1
            if t >= 20:
                col_old = adj_close[:, t - 20]
                fin_old = np.isfinite(col_old)
                roll_sum[fin_old] -= col_old[fin_old]
                roll_cnt[fin_old] -= 1
                mv = np.where(roll_cnt >= 15, roll_sum / np.maximum(roll_cnt, 1), np.nan)
                bm = fin_t & np.isfinite(mv) & (col_t < mv)
                flags[bm, t] |= np.uint8(1)
                ab = fin_t & np.isfinite(mv) & (col_t >= mv)

                r20 = np.where(fin_t & fin_old & (col_old > 0), col_t / col_old - 1.0, np.nan)
                ok_r = np.isfinite(r20) & (np.abs(r20) < 5.0)
                ids_t = sw2_grid[:, t]
                if ok_r.any():
                    sr = np.bincount(ids_t[ok_r], weights=r20[ok_r], minlength=n_sw2)
                    cr = np.bincount(ids_t[ok_r], minlength=n_sw2)
                    good_r = cr > 0
                    sw2_ret20[good_r, t] = (sr[good_r] / cr[good_r]).astype(np.float32)
                if fin_t.any():
                    sb = np.bincount(ids_t[fin_t], weights=ab[fin_t].astype(np.float64), minlength=n_sw2)
                    cb = np.bincount(ids_t[fin_t], minlength=n_sw2)
                    good_b = cb > 0
                    sw2_br[good_b, t] = (sb[good_b] / cb[good_b]).astype(np.float32)

    flags.flush()
    del flags, sw2_grid
    gc.collect()

    # Vectorized export of sw2_daily_breadth.parquet (zero Python tuple list)
    r20_sub = np.round(sw2_ret20[:, 20:].T, 5).ravel()
    br_sub = np.round(sw2_br[:, 20:].T, 4).ravel()
    keep_sw = np.isfinite(r20_sub) | np.isfinite(br_sub)
    d_rep = np.repeat(cal_dates[20:], n_sw2)[keep_sw]
    s_rep = np.tile(np.array(sw2_names, dtype=object), T - 20)[keep_sw]
    pd.DataFrame({
        "date": d_rep, "sw2": s_rep,
        "sw2_ew_ret20": r20_sub[keep_sw], "sw2_ma20_breadth": br_sub[keep_sw],
    }).to_parquet(cdir / "sw2_daily_breadth.parquet", index=False)
    del sw2_ret20, sw2_br, r20_sub, br_sub, keep_sw, d_rep, s_rep
    gc.collect()

    ret120 = np.lib.format.open_memmap(cdir / "daily_ret120.npy", mode="w+", dtype=np.float16, shape=(N, T))
    for s0 in range(0, N, 1000):
        ret120[s0 : min(N, s0 + 1000)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(120, T):
            ret120[:, t] = _to_f16(adj_close[:, t] / adj_close[:, t - 120] - 1.0, -0.99, 50.0)
    ret120.flush()
    del ret120, adj_close
    tmp_ac = cdir / "_tmp_adj_close.npy"
    if tmp_ac.exists():
        tmp_ac.unlink()
    gc.collect()

    return cal_dates, all_codes, code_to_idx, {
        "a_daily_adj_close_div_max_diff": round(max_adj_diff_a, 8),
        "bj_daily_adj_close_div_max_diff": round(max_adj_diff_bj, 8),
        "a_delisted_qfq_ne_1_cnt": delist_qfq_bad,
    }


def _build_valuation_and_isst(cdir: Path, cal_dates: np.ndarray, N: int, code_to_idx: dict[str, int], eff_cut: str) -> None:
    T = len(cal_dates)
    pe = np.lib.format.open_memmap(cdir / "daily_pe.npy", mode="w+", dtype=np.float32, shape=(N, T))
    pb = np.lib.format.open_memmap(cdir / "daily_pb.npy", mode="w+", dtype=np.float16, shape=(N, T))
    ps = np.lib.format.open_memmap(cdir / "daily_ps.npy", mode="w+", dtype=np.float16, shape=(N, T))
    fr = np.lib.format.open_memmap(cdir / "daily_float_ratio.npy", mode="w+", dtype=np.float16, shape=(N, T))
    tmv = np.lib.format.open_memmap(cdir / "daily_tot_mv.npy", mode="w+", dtype=np.float16, shape=(N, T))
    for mm in (pe, pb, ps, fr, tmv):
        for s0 in range(0, N, 1000):
            mm[s0 : min(N, s0 + 1000)] = np.nan
    st_frames = []

    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    cols = ["date", "code", "isST", "peTTM_pit", "pbMRQ_pit", "psTTM_pit", "float_mv_yi", "total_mv_yi"]
    for batch in pf_val.iter_batches(batch_size=80_000, columns=cols):
        bdf = batch.to_pandas()
        del batch
        d_s = bdf["date"].astype(str).str.slice(0, 10)
        m = (d_s >= "2015-01-01") & (d_s <= eff_cut)
        bdf = bdf[m].copy()
        d_s = d_s[m]
        if bdf.empty:
            del bdf, d_s
            continue
        bdf["c6"] = bdf["code"].astype(str).str.zfill(6)
        st_sub = bdf[bdf["isST"] == 1]
        if not st_sub.empty:
            st_frames.append(pd.DataFrame({"code": st_sub["c6"].to_numpy(), "date": d_s.loc[st_sub.index].to_numpy()}))

        ti = np.searchsorted(cal_dates, d_s.to_numpy("<U10"), side="left")
        ok_t = (ti < T) & (cal_dates[np.minimum(ti, T - 1)] == d_s.to_numpy("<U10"))
        si = bdf["c6"].map(code_to_idx).fillna(-1).to_numpy(np.int32)
        ok = ok_t & (si >= 0)
        if ok.any():
            sv, tv = si[ok], ti[ok]
            pe_v = bdf["peTTM_pit"].to_numpy(np.float32)[ok]
            pb_v = bdf["pbMRQ_pit"].to_numpy(np.float32)[ok]
            ps_v = bdf["psTTM_pit"].to_numpy(np.float32)[ok]
            fm_v = bdf["float_mv_yi"].to_numpy(np.float32)[ok]
            tm_v = bdf["total_mv_yi"].to_numpy(np.float32)[ok]
            with np.errstate(divide="ignore", invalid="ignore"):
                fr_v = np.where((tm_v > 0) & np.isfinite(fm_v), fm_v / tm_v, np.nan)
            pe[sv, tv] = pe_v
            pb[sv, tv] = _to_f16(pb_v, -500.0, 5000.0)
            ps[sv, tv] = _to_f16(ps_v, -500.0, 5000.0)
            fr[sv, tv] = _to_f16(fr_v, 0.0, 1.5)
            tmv[sv, tv] = _to_f16(tm_v, 0.0, 60000.0)
        del bdf, d_s
    del pf_val
    pa.default_memory_pool().release_unused()
    gc.collect()

    for mm in (pe, pb, ps, fr, tmv):
        mm.flush()
    del pe, pb, ps, fr, tmv

    isst_df = pd.concat(st_frames, ignore_index=True).drop_duplicates().sort_values(["code", "date"]).reset_index(drop=True) if st_frames else pd.DataFrame(columns=["code", "date"])
    isst_df.to_parquet(cdir / "isst_dates.parquet", index=False)
    del st_frames, isst_df
    gc.collect()


def _build_statement_features(cdir: Path, eff_cut: str) -> tuple[int, int]:
    ts_cols = [
        "code", "report_date", "NOTICE_DATE", "is_restated", "ORG_TYPE", "OPINION_TYPE",
        "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_PARENT_EQUITY", "MONETARYFUNDS",
        "INVENTORY", "ACCOUNTS_RECE", "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "contract_liab_eff",
        "GOODWILL", "CONSTRUCT_LONG_ASSET",
        "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST",
        "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE",
    ]
    ts = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=ts_cols)
    ts["code"] = ts["code"].astype(str).str.zfill(6)
    ts["report_date"] = ts["report_date"].astype(str).str.slice(0, 10)
    ts["notice_date"] = ts["NOTICE_DATE"].astype(str).str.slice(0, 10)
    ts = ts[ts["notice_date"] <= eff_cut].copy()
    restated_retained = int((ts["is_restated"] == 1).sum())
    assert restated_retained > 100_000, f"PIT violation: is_restated==1 must not be filtered! got {restated_retained}"

    ts = ts.sort_values(["code", "report_date", "notice_date"]).drop_duplicates(["code", "report_date"], keep="first")
    ts["ryear"] = ts["report_date"].str.slice(0, 4).astype(np.int32)
    ts["q_num"] = ts["report_date"].str.slice(5, 7).map({"03": 1, "06": 2, "09": 3, "12": 4})
    ts = ts[ts["q_num"].notna()].copy()
    ts["q_num"] = ts["q_num"].astype(np.int32)
    ts["q_idx"] = ts["ryear"] * 4 + ts["q_num"]

    ts["rev_ytd"] = ts["OPERATE_INCOME"].where(ts["OPERATE_INCOME"].notna(), ts["TOTAL_OPERATE_INCOME"])
    ts["cost_ytd"] = ts["OPERATE_COST"]
    ts["np_ytd"] = ts["PARENT_NETPROFIT"]
    ts["dnp_ytd"] = ts["DEDUCT_PARENT_NETPROFIT"]
    ts["ocf_ytd"] = ts["NETCASH_OPERATE"]
    ts["capex_ytd"] = ts["CONSTRUCT_LONG_ASSET"].fillna(0.0)
    ts["cl_eff"] = ts["contract_liab_eff"].fillna(ts["CONTRACT_LIAB"].fillna(0.0) + ts["ADVANCE_RECEIVABLES"].fillna(0.0))

    ts = ts.sort_values(["code", "q_idx"]).reset_index(drop=True)
    g = ts.groupby("code", sort=False)
    same_fy_consec = (ts["q_num"] > 1) & (g["ryear"].shift(1) == ts["ryear"]) & (g["q_idx"].shift(1) == ts["q_idx"] - 1) & (g["notice_date"].shift(1) <= ts["notice_date"])

    for c in ("rev", "cost", "np", "dnp", "ocf", "capex"):
        prev_v = g[f"{c}_ytd"].shift(1)
        ts[f"{c}_q"] = np.where(ts["q_num"] == 1, ts[f"{c}_ytd"], np.where(same_fy_consec, ts[f"{c}_ytd"] - prev_v, np.nan)).astype(np.float64)

    consec4 = (ts["q_idx"] - g["q_idx"].shift(3)) == 3
    for c in ("rev", "np", "dnp", "ocf", "capex"):
        s4 = ts[f"{c}_q"] + g[f"{c}_q"].shift(1) + g[f"{c}_q"].shift(2) + g[f"{c}_q"].shift(3)
        ts[f"{c}_ttm"] = np.where(consec4, s4, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        ts["gm_q"] = np.where(ts["rev_q"] > 0, (ts["rev_q"] - ts["cost_q"]) / ts["rev_q"], np.nan)
        consec1 = (ts["q_idx"] - g["q_idx"].shift(1)) == 1
        consec4y = (ts["q_idx"] - g["q_idx"].shift(4)) == 4

        ts["gm_q_prev1"] = np.where(consec1, g["gm_q"].shift(1), np.nan)
        ts["gm_q_chg_qoq"] = ts["gm_q"] - ts["gm_q_prev1"]
        ts["gm_q_chg_yoy"] = ts["gm_q"] - np.where(consec4y, g["gm_q"].shift(4), np.nan)

        rev_p4 = np.where(consec4y, g["rev_q"].shift(4), np.nan)
        ts["rev_q_yoy"] = np.where(rev_p4 > 0, ts["rev_q"] / rev_p4 - 1.0, np.nan)

        np_p4 = np.where(consec4y, g["np_q"].shift(4), np.nan)
        dnp_p4 = np.where(consec4y, g["dnp_q"].shift(4), np.nan)
        ts["np_q_prev4"] = np_p4
        ts["dnp_q_prev4"] = dnp_p4
        ts["np_q_yoy"] = np.where(np.abs(np_p4) > 1e-6, (ts["np_q"] - np_p4) / np.abs(np_p4), np.nan)
        ts["dnp_q_prev1"] = np.where(consec1, g["dnp_q"].shift(1), np.nan)
        ts["dnp_q_qoq"] = np.where(ts["dnp_q_prev1"] > 0, ts["dnp_q"] / ts["dnp_q_prev1"] - 1.0, np.nan)
        ts["dnp_q_yoy"] = np.where(np.abs(dnp_p4) > 1e-6, (ts["dnp_q"] - dnp_p4) / np.abs(dnp_p4), np.nan)
        ts["np_abs_roll4_lag4"] = (g["np_q"].shift(5).abs() + g["np_q"].shift(6).abs() + g["np_q"].shift(7).abs() + g["np_q"].shift(8).abs()) / 4.0

        ts["ocf_q_prev1"] = np.where(consec1, g["ocf_q"].shift(1), np.nan)
        ts["ocf_to_ni_ttm"] = np.where(ts["np_ttm"] > 0, ts["ocf_ttm"] / ts["np_ttm"], np.nan)
        ts["deduct_ratio_ttm"] = np.where(ts["np_ttm"] > 0, ts["dnp_ttm"] / ts["np_ttm"], np.nan)
        ts["fcf_ttm_yuan"] = ts["ocf_ttm"] - ts["capex_ttm"]

        eq_p4 = np.where(consec4y, g["TOTAL_PARENT_EQUITY"].shift(4), np.nan)
        avg_eq = np.where(np.isfinite(eq_p4), 0.5 * (ts["TOTAL_PARENT_EQUITY"] + eq_p4), ts["TOTAL_PARENT_EQUITY"])
        ts["roe_ttm"] = np.where(avg_eq > 1e5, np.clip(ts["np_ttm"] / avg_eq, -1.0, 1.5), np.nan)

        inv_p4 = np.where(consec4y, g["INVENTORY"].shift(4), np.nan)
        ts["inv_yoy"] = np.where(inv_p4 > 0, ts["INVENTORY"] / inv_p4 - 1.0, np.nan)
        ar_p4 = np.where(consec4y, g["ACCOUNTS_RECE"].shift(4), np.nan)
        ar_yoy = np.where(ar_p4 > 1e4, ts["ACCOUNTS_RECE"] / ar_p4 - 1.0, np.nan)
        ts["ar_rev_diff"] = ar_yoy - ts["rev_q_yoy"]

        cl_p1 = np.where(consec1, g["cl_eff"].shift(1), np.nan)
        cl_p4 = np.where(consec4y, g["cl_eff"].shift(4), np.nan)
        rev_p1 = np.where(consec1, g["rev_q"].shift(1), np.nan)
        ts["cl_qoq"] = np.where(cl_p1 > 0, ts["cl_eff"] / cl_p1 - 1.0, np.nan)
        ts["cl_yoy"] = np.where(cl_p4 > 0, ts["cl_eff"] / cl_p4 - 1.0, np.nan)
        ts["cl_to_rev_prev1"] = np.where(rev_p1 > 0, cl_p1 / rev_p1, np.nan)

        ts["debt_to_assets"] = np.where(ts["TOTAL_ASSETS"] > 0, ts["TOTAL_LIABILITIES"] / ts["TOTAL_ASSETS"], np.nan)
        ts["cash_to_assets"] = np.where(ts["TOTAL_ASSETS"] > 0, ts["MONETARYFUNDS"].fillna(0.0) / ts["TOTAL_ASSETS"], np.nan)
        ts["cash_to_liab"] = np.where(ts["TOTAL_LIABILITIES"] > 0, ts["MONETARYFUNDS"].fillna(0.0) / ts["TOTAL_LIABILITIES"], np.nan)
        ts["gw_to_eq"] = np.where(ts["TOTAL_PARENT_EQUITY"] > 0, ts["GOODWILL"].fillna(0.0) / ts["TOTAL_PARENT_EQUITY"], np.nan)

    ts = ts.sort_values(["code", "notice_date", "report_date"]).reset_index(drop=True)
    op_raw = ts["OPINION_TYPE"].fillna("").astype(str).tolist()
    qnums = ts["q_num"].tolist()
    codes_l = ts["code"].tolist()
    nd_l = ts["notice_date"].tolist()
    latest_op = [""] * len(ts)
    latest_op_nd = [""] * len(ts)
    cur_c = cur_op = cur_op_nd = ""
    for i in range(len(ts)):
        if codes_l[i] != cur_c:
            cur_c = codes_l[i]
            cur_op = ""
            cur_op_nd = ""
        if qnums[i] == 4 and op_raw[i]:
            cur_op = op_raw[i]
            cur_op_nd = nd_l[i]
        latest_op[i] = cur_op
        latest_op_nd[i] = cur_op_nd
    ts["latest_opinion"] = latest_op
    ts["latest_opinion_nd"] = latest_op_nd

    keep_cols = [
        "code", "report_date", "notice_date", "ORG_TYPE", "q_num",
        "gm_q", "gm_q_prev1", "gm_q_chg_qoq", "gm_q_chg_yoy",
        "rev_q_yoy", "np_q", "np_q_yoy", "np_q_prev4", "dnp_q", "dnp_q_prev1", "dnp_q_prev4",
        "dnp_q_qoq", "dnp_q_yoy", "np_abs_roll4_lag4",
        "np_ttm", "dnp_ttm", "ocf_ttm", "ocf_ytd", "ocf_q", "ocf_q_prev1", "ocf_to_ni_ttm", "deduct_ratio_ttm",
        "fcf_ttm_yuan", "roe_ttm", "ar_rev_diff", "gw_to_eq",
        "inv_yoy", "cl_qoq", "cl_yoy", "cl_to_rev_prev1",
        "debt_to_assets", "cash_to_assets", "cash_to_liab",
        "latest_opinion", "latest_opinion_nd",
    ]
    ts = ts[keep_cols].copy()
    ts.to_parquet(cdir / "stmt_pit_features.parquet", index=False)
    n_rows = len(ts)
    del ts
    pa.default_memory_pool().release_unused()
    gc.collect()
    return restated_retained, n_rows


def _build_pm_fh_xq(cdir: Path, cal_dates: np.ndarray, N: int, code_to_idx: dict[str, int], eff_cut: str) -> int:
    # 1. Top-50 PM Consensus (strictly prev_year_top50_pit & pit_avail_date <= eff_cut)
    if PM_PATH.exists():
        pm = pd.read_parquet(PM_PATH, columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold", "sum_weight_chg_pp"])
        pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"].astype(str).str.slice(0, 10) <= eff_cut)].copy()
        pm["code"] = pm["stock_code"].astype(str).str.zfill(6)
        pm["pit_avail_date"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
        pm = pm.sort_values(["code", "pit_avail_date"]).drop_duplicates(["code", "pit_avail_date"], keep="last").reset_index(drop=True)
        pm["pm_cnt_chg1q"] = pm["n_top_pm_hold"] - pm.groupby("code")["n_top_pm_hold"].shift(1)
        pm[["code", "pit_avail_date", "n_top_pm_hold", "sum_weight_chg_pp", "pm_cnt_chg1q"]].to_parquet(cdir / "pm_pit.parquet", index=False)
        del pm
    else:
        pd.DataFrame(columns=["code", "pit_avail_date", "n_top_pm_hold", "sum_weight_chg_pp", "pm_cnt_chg1q"]).to_parquet(cdir / "pm_pit.parquet", index=False)

    # 2. All-fund holdings PIT (for Health Gate P3)
    if FH_PATH.exists():
        fh = pd.read_parquet(FH_PATH, columns=["code", "report_date", "pit_avail_date", "hold_pct_float", "fund_cnt_yoy"])
        fh["code"] = fh["code"].astype(str).str.zfill(6)
        fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
        fh = fh[fh["pit_avail_date"] <= eff_cut].sort_values(["code", "pit_avail_date", "report_date"]).drop_duplicates(["code", "pit_avail_date"], keep="last").reset_index(drop=True)
        fh[["code", "pit_avail_date", "hold_pct_float", "fund_cnt_yoy"]].to_parquet(cdir / "fh_pit.parquet", index=False)
        del fh
    else:
        pd.DataFrame(columns=["code", "pit_avail_date", "hold_pct_float", "fund_cnt_yoy"]).to_parquet(cdir / "fh_pit.parquet", index=False)

    # 3. Xueqiu 5-day post counts (strict <= eff_cut and > 15:00 CST shift; SQLite ?mode=ro)
    T = len(cal_dates)
    xq_daily = np.zeros((N, T), dtype=np.int16)
    xq_rows = 0
    if XQ_DB_PATH.exists():
        con = sqlite3.connect(f"file:{XQ_DB_PATH}?mode=ro", uri=True)
        cur = con.execute(
            "SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2016-01-01' AND substr(created_time_str,1,10) <= ?",
            (eff_cut,),
        )
        while True:
            batch = cur.fetchmany(200_000)
            if not batch:
                break
            xq_rows += len(batch)
            syms = [norm_code(r[0]) for r in batch]
            tss = [str(r[1]) for r in batch]
            tidx = _xueqiu_causal_indices(tss, cal_dates)
            sidx = np.array([code_to_idx.get(c, -1) for c in syms], dtype=np.int32)
            ok = (sidx >= 0) & (tidx >= 0) & (tidx < T)
            if ok.any():
                np.add.at(xq_daily, (sidx[ok], tidx[ok]), 1)
        con.close()
    xq_cs = np.cumsum(xq_daily, axis=1, dtype=np.int32)
    del xq_daily
    xq_5d = np.zeros((N, T), dtype=np.int16)
    if T > 5:
        xq_5d[:, 5:] = np.clip(xq_cs[:, 5:] - xq_cs[:, :-5], 0, 32000).astype(np.int16)
    xq_5d[:, :min(5, T)] = np.clip(xq_cs[:, :min(5, T)], 0, 32000).astype(np.int16)
    np.save(cdir / "daily_xq5d.npy", xq_5d)
    del xq_cs, xq_5d
    gc.collect()
    return xq_rows


def build_pit_kill_switch_cache(
    cache_dir: Path | str | None = None,
    as_of_cutoff_date: str | None = None,
    force_rebuild: bool = False,
) -> dict:
    """Build lightweight strictly-PIT Parquet/Mmap-Numpy cache for KS_01..KS_15 + Health Gate (< 1.45 GB RSS)."""
    t0 = time.time()
    cdir = Path(cache_dir) if cache_dir else _default_cache_dir(as_of_cutoff_date)
    cdir.mkdir(parents=True, exist_ok=True)
    meta_path = cdir / "meta.json"
    if meta_path.exists() and not force_rebuild:
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if old_meta.get("schema_version") == CACHE_SCHEMA_VERSION and (cdir / "daily_ret120.npy").exists():
            return old_meta

    early_cut = as_of_cutoff_date or "2099-12-31"

    # 1. Run statement & preannounce & SW2021 FIRST from 0 MB baseline so Arrow pools do not stack on daily matrices
    restated_retained, stmt_rows = _build_statement_features(cdir, early_cut)
    pa.default_memory_pool().release_unused()
    gc.collect()
    print(f"  [BUILD S1 stmt] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)

    pre_total_rows = int(pq.ParquetFile(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet").metadata.num_rows)
    pre = pq.read_table(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=[
            "SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE",
            "PREDICT_AMT_LOWER", "PREDICT_AMT_UPPER", "ADD_AMP_LOWER", "ADD_AMP_UPPER",
            "CHANGE_REASON_EXPLAIN", "PREDICT_CONTENT",
        ],
        filters=[("PREDICT_FINANCE", "==", "归属于上市公司股东的净利润")],
    ).to_pandas()
    pre_dedup_rows = len(pre)
    pre["code"] = pre["SECURITY_CODE"].astype(str).str.zfill(6)
    pre["report_date"] = pre["REPORT_DATE"].astype(str).str.slice(0, 10)
    pre["notice_date"] = pre["NOTICE_DATE"].astype(str).str.slice(0, 10)
    pre = pre[pre["notice_date"] <= early_cut].copy()
    pre = pre.sort_values(["code", "notice_date", "report_date"]).drop_duplicates(["code", "report_date"], keep="last").reset_index(drop=True)
    pre["amp_mid"] = pre[["ADD_AMP_LOWER", "ADD_AMP_UPPER"]].mean(axis=1) / 100.0
    pre["amp_lo"] = pre["ADD_AMP_LOWER"] / 100.0
    pre["amt_hi"] = pre["PREDICT_AMT_UPPER"]
    txt = (pre["CHANGE_REASON_EXPLAIN"].fillna("") + " " + pre["PREDICT_CONTENT"].fillna("")).astype(str)
    pre["nr_text_flag"] = txt.str.contains(RE_PREANN_NR_TEXT.pattern, regex=True).astype(np.int8)
    pre["loss_or_cut_flag"] = (
        pre["PREDICT_TYPE"].isin(["首亏", "增亏", "续亏"])
        | ((pre["PREDICT_TYPE"] == "预减") & (pre["amp_mid"] <= -0.50))
        | (pre["amt_hi"] < 0)
    ).astype(np.int8)
    pre["pos_flag"] = (
        pre["PREDICT_TYPE"].isin(["预增", "扭亏", "略增", "续盈"])
        & (pre["amp_mid"] >= 0.30)
    ).astype(np.int8)
    pre[["code", "report_date", "notice_date", "PREDICT_TYPE", "amp_mid", "amp_lo", "amt_hi", "nr_text_flag", "loss_or_cut_flag", "pos_flag"]].to_parquet(
        cdir / "preannounce_pit.parquet", index=False
    )
    del pre, txt
    pa.default_memory_pool().release_unused()
    gc.collect()
    print(f"  [BUILD S2 preann] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)

    # 3. Calendar + K-line hygiene assertions + price flags/ret120/sw2_breadth
    cal_dates, all_codes, code_to_idx, price_hyg = _build_price_arrays(cdir, as_of_cutoff_date)
    N = len(all_codes)
    eff_cut = as_of_cutoff_date or str(cal_dates[-1])
    print(f"  [BUILD S3 price] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)

    # 4. Causal SW2021 intervals (includes sw1 & sw2)
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw["code"] = sw["code"].astype(str).str.zfill(6)
    sw["start_date"] = sw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    sw["end_date"] = sw["end_date"].fillna("2099-12-31").astype(str).str.slice(0, 10)
    sw = sw[sw["start_date"] <= eff_cut].copy()
    ic = sw["industry_code"].astype(str).str.strip()
    sw1_vals, sw2_vals, ic_vals = sw["sw1"].tolist(), sw["sw2"].tolist(), ic.tolist()
    for i in range(len(sw)):
        if pd.isna(sw1_vals[i]) or not sw1_vals[i]:
            mapped = SW2014_P4.get(ic_vals[i][:4], SW_P2.get(ic_vals[i][:2], "未知"))
            sw1_vals[i] = mapped
            if pd.isna(sw2_vals[i]) or not sw2_vals[i]:
                sw2_vals[i] = mapped
    sw["sw1"], sw["sw2"] = sw1_vals, sw2_vals
    sw = sw[["code", "start_date", "end_date", "sw1", "sw2"]].sort_values(["code", "start_date"]).reset_index(drop=True)
    sw.to_parquet(cdir / "sw1_intervals.parquet", index=False)
    del sw
    gc.collect()

    # 5. Valuation & isST
    _build_valuation_and_isst(cdir, cal_dates, N, code_to_idx, eff_cut)
    print(f"  [BUILD S5 val_isst] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)

    # 6. Notices PIT (cninfo ?mode=ro + reg_tox)
    con = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    cn_density = {str(yr): int(cnt) for yr, cnt in con.execute("SELECT substr(pub_datetime_cst,1,4), COUNT(*) FROM notices GROUP BY 1 ORDER BY 1")}
    cur = con.execute(
        "SELECT sec_code, title, ann_type, pub_datetime_cst, trade_date_avail "
        "FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?",
        (eff_cut,),
    )
    cn_events = []
    bug_ge0920_same_day = bug_mismatch_total = total_scanned = 0
    while True:
        rows = cur.fetchmany(50_000)
        if not rows:
            break
        total_scanned += len(rows)
        pdt_batch = [r[3] or "" for r in rows]
        tda_batch = [r[4] or "" for r in rows]
        av_batch = recompute_avail_trade_date(np.array(pdt_batch, dtype=object), cal_dates)
        for idx_r, r in enumerate(rows):
            pdt, old_av, new_av = pdt_batch[idx_r], tda_batch[idx_r], str(av_batch[idx_r])
            if len(pdt) >= 16 and pdt[11:16] >= "09:20" and pdt[:10] == old_av:
                bug_ge0920_same_day += 1
            if new_av and old_av and new_av != old_av:
                bug_mismatch_total += 1
            if not new_av or new_av > eff_cut:
                continue
            tags, is_rd, is_cl = _classify_notice_row(r[1], r[2])
            if tags:
                cn_events.append((norm_code(r[0]), new_av, pdt, "|".join(tags), int(is_rd), int(is_cl), str(r[1] or "")[:120]))
    con.close()
    gc.collect()

    tox = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst", "title"])
    tox["pdt"] = tox["pub_datetime_cst"].astype(str)
    tox = tox[tox["pdt"].str.slice(0, 10) <= eff_cut].copy()
    tox["avail_date"] = recompute_avail_trade_date(tox["pdt"].to_numpy(object), cal_dates)
    tox = tox[(tox["avail_date"] != "") & (tox["avail_date"] <= eff_cut)].copy()
    tox_density = tox["pdt"].str.slice(0, 4).value_counts().sort_index().to_dict()
    for sc, av_d, pdt, title in zip(tox["sec_code"], tox["avail_date"], tox["pdt"], tox["title"]):
        tags, is_rd, is_cl = _classify_notice_row(title, "")
        if tags:
            cn_events.append((norm_code(sc), str(av_d), str(pdt), "|".join(tags), int(is_rd), int(is_cl), str(title or "")[:120]))
    del tox
    gc.collect()

    ev_df = pd.DataFrame(cn_events, columns=["code", "avail_date", "pub_datetime_cst", "tags", "is_red_done", "is_clearing", "title"])
    if not ev_df.empty:
        ev_df = ev_df.sort_values(["code", "avail_date", "pub_datetime_cst"]).drop_duplicates(["code", "avail_date", "title"], keep="first").reset_index(drop=True)
    ev_df.to_parquet(cdir / "notice_pit_events.parquet", index=False)
    notice_event_rows = len(ev_df)
    del ev_df, cn_events
    gc.collect()

    # 7. PM consensus + Fund Holdings + Xueqiu 5d PIT
    xq_rows = _build_pm_fh_xq(cdir, cal_dates, N, code_to_idx, eff_cut)

    meta = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "built_at_cst": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cache_dir": str(cdir),
        "as_of_cutoff_date": as_of_cutoff_date,
        "eff_cutoff_date": eff_cut,
        "calendar_days": int(len(cal_dates)),
        "codes_count": int(N),
        "calendar_range": [str(cal_dates[0]), str(cal_dates[-1])],
        "pit_assertions": {
            **price_hyg,
            "is_restated_eq_1_retained": restated_retained,
            "stmt_rows": stmt_rows,
            "preannounce_raw_rows": pre_total_rows,
            "preannounce_dedup_netprofit_rows": pre_dedup_rows,
            "cninfo_rows_scanned": total_scanned,
            "cninfo_same_day_ge0920_bug_fixed": bug_ge0920_same_day,
            "cninfo_total_avail_date_recomputed_diff": bug_mismatch_total,
            "notice_risk_events_saved": notice_event_rows,
            "xueqiu_posts_scanned": xq_rows,
        },
        "coverage_audit": {
            "fundamental_layer_range": ["2016-01-01", eff_cut],
            "cninfo_annual_density": cn_density,
            "reg_tox_annual_density": {str(k): int(v) for k, v in tox_density.items()},
            "density_gap_note": "cninfo 2022-2024 ~8.3K-11.8K/yr vs 2025-2026 ~619K/yr (75x gap); reg_tox supplements reduction/regulatory 2021-10+; dense notice OOS begins 2025-01-02.",
        },
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _build_code_slice_index(df: pd.DataFrame, date_col: str) -> dict[str, tuple[np.ndarray, int]]:
    out: dict[str, tuple[np.ndarray, int]] = {}
    if df.empty:
        return out
    c_arr = df["code"].to_numpy()
    d_arr = df[date_col].to_numpy("<U10")
    chg = np.where(c_arr[1:] != c_arr[:-1])[0] + 1
    for s_i, e_i in zip(np.concatenate(([0], chg)), np.concatenate((chg, [len(c_arr)]))):
        out[str(c_arr[s_i])] = (d_arr[s_i:e_i], int(s_i))
    return out


class KillSwitchEngine:
    """Fast memory-mapped read-only query engine over the unified PIT kill-switch cache."""

    def __init__(self, cache_dir: Path | str | None = None, as_of_cutoff_date: str | None = None, hard_kill_rules: set[str] | None = None):
        self.cdir = Path(cache_dir) if cache_dir else _default_cache_dir(as_of_cutoff_date)
        meta_path = self.cdir / "meta.json"
        if not meta_path.exists() or json.loads(meta_path.read_text(encoding="utf-8")).get("schema_version") != CACHE_SCHEMA_VERSION:
            build_pit_kill_switch_cache(self.cdir, as_of_cutoff_date=as_of_cutoff_date, force_rebuild=True)
        self.meta = json.loads((self.cdir / "meta.json").read_text(encoding="utf-8"))
        self.cal_dates = np.load(self.cdir / "calendar.npy")
        self.all_codes = np.load(self.cdir / "codes.npy")
        self._code_to_sid = {str(c): i for i, c in enumerate(self.all_codes)}
        self._first_tid = np.load(self.cdir / "first_tid.npy")

        # Memory-mapped daily compact matrices (< 50 MB baseline RAM)
        self._flags = np.load(self.cdir / "daily_flags.npy", mmap_mode="r")
        self._ret120 = np.load(self.cdir / "daily_ret120.npy", mmap_mode="r")
        self._pe = np.load(self.cdir / "daily_pe.npy", mmap_mode="r")
        self._pb = np.load(self.cdir / "daily_pb.npy", mmap_mode="r")
        self._ps = np.load(self.cdir / "daily_ps.npy", mmap_mode="r")
        self._fr = np.load(self.cdir / "daily_float_ratio.npy", mmap_mode="r")
        self._tmv = np.load(self.cdir / "daily_tot_mv.npy", mmap_mode="r")
        self._xq5d = np.load(self.cdir / "daily_xq5d.npy", mmap_mode="r")

        if hard_kill_rules is not None:
            self.hard_kill_rules = set(hard_kill_rules)
        else:
            cal_path = ENGINE_DIR / CALIBRATED_CONFIG_NAME
            if cal_path.exists():
                cfg = json.loads(cal_path.read_text(encoding="utf-8"))
                self.hard_kill_rules = set(cfg.get("hard_kill_rules", DEFAULT_HARD_KILL_RULES))
            else:
                self.hard_kill_rules = set(DEFAULT_HARD_KILL_RULES)

        sw = pd.read_parquet(self.cdir / "sw1_intervals.parquet")
        self._sw_by_code: dict[str, list[tuple[str, str, str, str]]] = {}
        for c, s, e, s1, s2 in zip(sw["code"], sw["start_date"], sw["end_date"], sw["sw1"], sw["sw2"]):
            self._sw_by_code.setdefault(str(c), []).append((str(s), str(e), str(s1), str(s2)))

        isst = pd.read_parquet(self.cdir / "isst_dates.parquet")
        self._isst_set: set[tuple[str, str]] = set(zip(isst["code"].astype(str), isst["date"].astype(str)))

        stmt = pd.read_parquet(self.cdir / "stmt_pit_features.parquet")
        self._st_rd = stmt["report_date"].to_numpy(object)
        self._st_nd = stmt["notice_date"].to_numpy(object)
        self._st_is_gen = (stmt["ORG_TYPE"] == "通用").to_numpy(bool)
        self._st_qnum = stmt["q_num"].to_numpy(np.int32)
        self._st_gm = stmt["gm_q"].to_numpy(np.float32)
        self._st_gm_p1 = stmt["gm_q_prev1"].to_numpy(np.float32)
        self._st_gm_qoq = stmt["gm_q_chg_qoq"].to_numpy(np.float32)
        self._st_gm_yoy = stmt["gm_q_chg_yoy"].to_numpy(np.float32)
        self._st_rev_yoy = stmt["rev_q_yoy"].to_numpy(np.float32)
        self._st_np_yoy = stmt["np_q_yoy"].to_numpy(np.float32)
        self._st_np_p4 = stmt["np_q_prev4"].to_numpy(np.float32)
        self._st_dnp_q = stmt["dnp_q"].to_numpy(np.float32)
        self._st_dnp_p1 = stmt["dnp_q_prev1"].to_numpy(np.float32)
        self._st_dnp_p4 = stmt["dnp_q_prev4"].to_numpy(np.float32)
        self._st_dnp_qoq = stmt["dnp_q_qoq"].to_numpy(np.float32)
        self._st_dnp_yoy = stmt["dnp_q_yoy"].to_numpy(np.float32)
        self._st_np_l4 = stmt["np_abs_roll4_lag4"].to_numpy(np.float32)
        self._st_np_ttm = stmt["np_ttm"].to_numpy(np.float32)
        self._st_dnp_ttm = stmt["dnp_ttm"].to_numpy(np.float32)
        self._st_ocf_ttm = stmt["ocf_ttm"].to_numpy(np.float32)
        self._st_ocf_ytd = stmt["ocf_ytd"].to_numpy(np.float32)
        self._st_ocf_q = stmt["ocf_q"].to_numpy(np.float32)
        self._st_ocf_q1 = stmt["ocf_q_prev1"].to_numpy(np.float32)
        self._st_ocf_ni = stmt["ocf_to_ni_ttm"].to_numpy(np.float32)
        self._st_ded_rat = stmt["deduct_ratio_ttm"].to_numpy(np.float32)
        self._st_fcf_y = stmt["fcf_ttm_yuan"].to_numpy(np.float32)
        self._st_roe = stmt["roe_ttm"].to_numpy(np.float32)
        self._st_ar_diff = stmt["ar_rev_diff"].to_numpy(np.float32)
        self._st_gw_eq = stmt["gw_to_eq"].to_numpy(np.float32)
        self._st_inv_yoy = stmt["inv_yoy"].to_numpy(np.float32)
        self._st_cl_qoq = stmt["cl_qoq"].to_numpy(np.float32)
        self._st_cl_yoy = stmt["cl_yoy"].to_numpy(np.float32)
        self._st_cl_rev1 = stmt["cl_to_rev_prev1"].to_numpy(np.float32)
        self._st_debt_a = stmt["debt_to_assets"].to_numpy(np.float32)
        self._st_cash_a = stmt["cash_to_assets"].to_numpy(np.float32)
        self._st_cash_l = stmt["cash_to_liab"].to_numpy(np.float32)
        self._st_op = stmt["latest_opinion"].fillna("").to_numpy(object)
        self._st_op_nd = stmt["latest_opinion_nd"].fillna("").to_numpy(object)
        self._st_op_ord = np.array([_to_ord(x) if x else -1 for x in self._st_op_nd], dtype=np.int32)
        self._stmt_by_code = _build_code_slice_index(stmt, "notice_date")
        del stmt

        pre = pd.read_parquet(self.cdir / "preannounce_pit.parquet")
        self._pre_rd = pre["report_date"].to_numpy(object)
        self._pre_nd = pre["notice_date"].to_numpy(object)
        self._pre_ord = np.array([_to_ord(str(x)) for x in self._pre_nd], dtype=np.int32)
        self._pre_type = pre["PREDICT_TYPE"].to_numpy(object)
        self._pre_amp_mid = pre["amp_mid"].to_numpy(np.float64)
        self._pre_amp_lo = pre["amp_lo"].to_numpy(np.float64)
        self._pre_nr = pre["nr_text_flag"].to_numpy(np.int8)
        self._pre_loss = pre["loss_or_cut_flag"].to_numpy(np.int8)
        self._pre_pos = pre["pos_flag"].to_numpy(np.int8) if "pos_flag" in pre.columns else np.zeros(len(pre), dtype=np.int8)
        self._pre_by_code = _build_code_slice_index(pre, "notice_date")
        del pre

        ev = pd.read_parquet(self.cdir / "notice_pit_events.parquet")
        self._ev_av = ev["avail_date"].to_numpy(object)
        self._ev_ord = np.array([_to_ord(str(x)) for x in self._ev_av], dtype=np.int32)
        self._ev_tags = ev["tags"].to_numpy(object)
        self._ev_rd = ev["is_red_done"].to_numpy(np.int8)
        self._ev_cl = ev["is_clearing"].to_numpy(np.int8)
        self._ev_ttl = ev["title"].to_numpy(object)
        self._ev_by_code = _build_code_slice_index(ev, "avail_date")
        del ev

        pm = pd.read_parquet(self.cdir / "pm_pit.parquet")
        self._pm_hold = pm["n_top_pm_hold"].to_numpy(np.float64) if not pm.empty else np.array([])
        self._pm_wchg = pm["sum_weight_chg_pp"].to_numpy(np.float64) if not pm.empty else np.array([])
        self._pm_nchg = pm["pm_cnt_chg1q"].to_numpy(np.float64) if not pm.empty else np.array([])
        self._pm_by_code = _build_code_slice_index(pm, "pit_avail_date")
        del pm

        fh = pd.read_parquet(self.cdir / "fh_pit.parquet")
        self._fh_hp = fh["hold_pct_float"].to_numpy(np.float64) if not fh.empty else np.array([])
        self._fh_yoy = fh["fund_cnt_yoy"].to_numpy(np.float64) if not fh.empty else np.array([])
        self._fh_by_code = _build_code_slice_index(fh, "pit_avail_date")
        del fh
        pa.default_memory_pool().release_unused()
        gc.collect()

    def close(self) -> None:
        """Release memory-mapped pages back to OS before loading another engine."""
        for attr in ("_flags", "_ret120", "_pe", "_pb", "_ps", "_fr", "_tmv", "_xq5d"):
            mm = getattr(self, attr, None)
            if mm is not None:
                try:
                    raw_m = getattr(mm, "_mmap", None)
                    if raw_m is not None:
                        raw_m.madvise(mmap.MADV_DONTNEED)
                except Exception:
                    pass
                setattr(self, attr, None)
        gc.collect()

    def get_sw(self, code: str, date_s: str) -> tuple[str, str]:
        ivs = self._sw_by_code.get(code)
        if not ivs:
            return "未知", "未知"
        for s, e, s1, s2 in ivs:
            if s <= date_s <= e:
                return s1, s2
        return "未知", "未知"

    @staticmethod
    def coverage_tier(date_s: str) -> str:
        if date_s >= "2025-01-01":
            return "DENSE_2025_PLUS"
        if date_s >= "2022-01-01":
            return "SPARSE_2022_2024"
        if date_s >= "2020-09-11":
            return "HISTORICAL_2020_2021"
        return "NO_NOTICE_PRE_2020_09"

    def _get_daily_ctx(self, c6: str, tid: int, extra_xq_add: int = 0) -> dict[str, float]:
        sid = self._code_to_sid.get(c6, -1)
        if sid < 0 or tid < 0 or tid >= len(self.cal_dates):
            return {"ret120": np.nan, "pe": np.nan, "pb": np.nan, "ps": np.nan, "fr": np.nan, "tmv": np.nan, "bm20": 0, "lu": 0, "xq5": extra_xq_add, "ipo_days": 9999, "ftid": 9999}
        fl = int(self._flags[sid, tid])
        ftid = int(self._first_tid[sid])
        return {
            "ret120": float(self._ret120[sid, tid]),
            "pe": float(self._pe[sid, tid]),
            "pb": float(self._pb[sid, tid]),
            "ps": float(self._ps[sid, tid]),
            "fr": float(self._fr[sid, tid]),
            "tmv": float(self._tmv[sid, tid]),
            "bm20": 1 if (fl & 1) else 0,
            "lu": 1 if (fl & 2) else 0,
            "xq5": int(self._xq5d[sid, tid]) + int(extra_xq_add),
            "ipo_days": int(tid - ftid),
            "ftid": ftid,
        }

    def _get_pm_ctx(self, c6: str, td: str) -> tuple[float, float, float]:
        rec = self._pm_by_code.get(c6)
        if rec is None:
            return np.nan, np.nan, np.nan
        d_sl, s_i = rec
        pos = int(np.searchsorted(d_sl, td, side="right")) - 1
        if pos < 0:
            return np.nan, np.nan, np.nan
        k = s_i + pos
        return float(self._pm_hold[k]), float(self._pm_wchg[k]), float(self._pm_nchg[k])

    def _get_fh_ctx(self, c6: str, td: str) -> tuple[float, float]:
        rec = self._fh_by_code.get(c6)
        if rec is None:
            return 0.0, 0.0
        d_sl, s_i = rec
        pos = int(np.searchsorted(d_sl, td, side="right")) - 1
        if pos < 0:
            return 0.0, 0.0
        k = s_i + pos
        hp = self._fh_hp[k]
        yy = self._fh_yoy[k]
        return float(hp) if np.isfinite(hp) else 0.0, float(yy) if np.isfinite(yy) else 0.0

    def _eval_fundamental_rules(
        self, c6: str, td: str, td_ord: int, sw1: str, dctx: dict[str, float],
    ) -> tuple[list[str], list[str], str, str, int, dict[str, float]]:
        hits: list[str] = []
        evids: list[str] = []
        latest_rd = latest_nd = ""
        idx_st = -1
        snap: dict[str, float] = {}

        if (c6, td) in self._isst_set:
            hits.append("KS_00_IS_ST_PIT")
            evids.append("isST=1")

        ret120 = dctx["ret120"]
        pe = dctx["pe"]
        pb = dctx["pb"]
        fr = dctx["fr"]
        lu = dctx["lu"]
        xq5 = dctx["xq5"]
        ipo_days = dctx["ipo_days"]
        ftid = dctx["ftid"]
        pm_hold, pm_wchg, pm_nchg = self._get_pm_ctx(c6, td)

        st_rec = self._stmt_by_code.get(c6)
        gm_qoq = ocf_ni = rev_yoy = debt_a = np.nan
        if st_rec is not None:
            nd_slice, s_i = st_rec
            pos = int(np.searchsorted(nd_slice, td, side="right")) - 1
            if pos >= 0:
                idx_st = s_i + pos
                latest_rd = str(self._st_rd[idx_st])
                latest_nd = str(self._st_nd[idx_st])
                is_gen = bool(self._st_is_gen[idx_st])
                q_num = int(self._st_qnum[idx_st])

                gm = self._st_gm[idx_st]
                gm_p1 = self._st_gm_p1[idx_st]
                gm_qoq = self._st_gm_qoq[idx_st]
                gm_yoy = self._st_gm_yoy[idx_st]
                rev_yoy = self._st_rev_yoy[idx_st]
                np_yoy = self._st_np_yoy[idx_st]
                np_p4 = self._st_np_p4[idx_st]
                dnp_q = self._st_dnp_q[idx_st]
                dnp_p1 = self._st_dnp_p1[idx_st]
                dnp_p4 = self._st_dnp_p4[idx_st]
                dnp_qoq = self._st_dnp_qoq[idx_st]
                dnp_yoy = self._st_dnp_yoy[idx_st]
                np_l4 = self._st_np_l4[idx_st]
                np_ttm = self._st_np_ttm[idx_st]
                dnp_ttm = self._st_dnp_ttm[idx_st]
                ocf_ttm = self._st_ocf_ttm[idx_st]
                ocf_ytd = self._st_ocf_ytd[idx_st]
                ocf_q = self._st_ocf_q[idx_st]
                ocf_q1 = self._st_ocf_q1[idx_st]
                ocf_ni = self._st_ocf_ni[idx_st]
                ded_rat = self._st_ded_rat[idx_st]
                gw_eq = self._st_gw_eq[idx_st]
                inv_yoy = self._st_inv_yoy[idx_st]
                cl_qoq = self._st_cl_qoq[idx_st]
                cl_yoy = self._st_cl_yoy[idx_st]
                cl_rev1 = self._st_cl_rev1[idx_st]
                debt_a = self._st_debt_a[idx_st]
                cash_a = self._st_cash_a[idx_st]
                cash_l = self._st_cash_l[idx_st]

                snap = {
                    "gm_qoq": gm_qoq, "gm_yoy": gm_yoy, "rev_yoy": rev_yoy, "dnp_yoy": dnp_yoy,
                    "ocf_ni": ocf_ni, "ded_rat": ded_rat, "fcf_y": self._st_fcf_y[idx_st],
                    "roe": self._st_roe[idx_st], "ar_diff": self._st_ar_diff[idx_st],
                    "inv_sc": (inv_yoy - rev_yoy) if (np.isfinite(inv_yoy) and np.isfinite(rev_yoy)) else np.nan,
                    "cl_qoq": cl_qoq, "debt_a": debt_a,
                }

                # KS_01 / KS_01_SEVERE: Single-quarter GM cliff (-6pp/-3pp and deep -8pp/-5pp)
                if (
                    is_gen and sw1 not in SEC_GM_EXEMPT
                    and np.isfinite(gm_qoq) and gm_qoq <= -0.06
                    and np.isfinite(gm_yoy) and gm_yoy <= -0.03
                    and np.isfinite(gm_p1) and gm_p1 > 0.0 and np.isfinite(gm) and gm > -0.50
                    and not (np.isfinite(dnp_q) and np.isfinite(dnp_p1) and dnp_q > 0 and dnp_p1 < 0)
                ):
                    hits.append("KS_01")
                    evids.append(f"KS_01(GM_qoq={gm_qoq*100:.1f}pp,YoY={gm_yoy*100:.1f}pp)")
                    if gm_qoq <= -0.08 and gm_yoy <= -0.05:
                        hits.append("KS_01_SEVERE")

                # KS_02: Low-base fake boom (with prior_ret120 >= 0 exemption!)
                low_base = (
                    (np.isfinite(np_p4) and np_p4 <= 0)
                    or (np.isfinite(dnp_p4) and dnp_p4 <= 0)
                    or (np.isfinite(np_p4) and np.isfinite(np_l4) and np_l4 > 0 and abs(np_p4) < 0.15 * np_l4)
                )
                if (
                    is_gen and sw1 not in SEC_LOWBASE_EXEMPT
                    and np.isfinite(np_yoy) and np_yoy >= 2.0 and low_base
                    and np.isfinite(dnp_qoq) and dnp_qoq < -0.25
                    and np.isfinite(gm_qoq) and gm_qoq < -0.04 and q_num != 1
                    and np.isfinite(ret120) and ret120 >= 0.0
                ):
                    hits.append("KS_02")
                    evids.append(f"KS_02(LowBase+GM={gm_qoq*100:.1f}pp)")

                # KS_03: Dead inventory surge + cash burn
                if (
                    sw1 not in SEC_RE_DEF_CON
                    and np.isfinite(inv_yoy) and inv_yoy > 0.35
                    and np.isfinite(rev_yoy) and (inv_yoy - rev_yoy) > 0.20
                    and ((np.isfinite(ocf_ni) and ocf_ni < 0.35) or (np.isfinite(ocf_ttm) and ocf_ttm < 0))
                    and np.isfinite(gm_qoq) and gm_qoq < -0.015
                ):
                    hits.append("KS_03")
                    evids.append(f"KS_03(InvYoy={inv_yoy*100:.0f}%,GM={gm_qoq*100:.1f}pp)")

                # KS_04: Consecutive cash-flow bleeding
                if (
                    is_gen and sw1 not in SEC_RE_DEF_CON
                    and np.isfinite(ocf_q) and ocf_q < 0
                    and np.isfinite(ocf_q1) and ocf_q1 < 0
                    and np.isfinite(ocf_ytd) and ocf_ytd < 0
                    and np.isfinite(ocf_ttm) and ocf_ttm < 0
                    and np.isfinite(np_ttm) and np_ttm > 0
                ):
                    hits.append("KS_04")
                    evids.append(f"KS_04(OCF_2Q&YTD&TTM<0,{latest_rd})")

                # KS_05: Contract liabilities collapse
                if (
                    is_gen and sw1 not in SEC_CL_EXEMPT
                    and np.isfinite(cl_qoq) and cl_qoq <= -0.35
                    and np.isfinite(cl_yoy) and cl_yoy <= -0.15
                    and np.isfinite(cl_rev1) and cl_rev1 >= 0.02
                    and not (np.isfinite(rev_yoy) and rev_yoy >= 0.30 and np.isfinite(gm_qoq) and gm_qoq >= 0.0)
                ):
                    hits.append("KS_05")
                    evids.append(f"KS_05(CL_qoq={cl_qoq*100:.0f}%)")

                # KS_06: Non-recurring profit illusion (with utility/transport OCF>=1.0 & sq turning exemptions)
                if (
                    is_gen and sw1 not in SEC_FINANCIALS
                    and not (sw1 in {"公用事业", "交通运输", "环保"} and np.isfinite(ocf_ni) and ocf_ni >= 1.0)
                    and np.isfinite(np_ttm) and np_ttm > 0
                    and ((np.isfinite(dnp_ttm) and dnp_ttm <= 0) or (np.isfinite(ded_rat) and ded_rat < 0.30))
                    and np.isfinite(ocf_ni) and ocf_ni < 0.80
                    and not (np.isfinite(dnp_q) and dnp_q > 0 and np.isfinite(dnp_qoq) and dnp_qoq > 0.25)
                ):
                    hits.append("KS_06")
                    evids.append(f"KS_06(Ded/NP={ded_rat:.2f})" if np.isfinite(ded_rat) else "KS_06(DedTTM<=0)")

                # KS_07: Balance-sheet Goodwill Bomb part
                gw_exempt = (sw1 in SEC_FINANCIALS) or (sw1 in {"石油石化", "公用事业", "食品饮料", "家用电器"} and np.isfinite(ocf_ni) and ocf_ni >= 1.0)
                if (not gw_exempt) and np.isfinite(gw_eq) and gw_eq >= 0.30 and np.isfinite(dnp_yoy) and dnp_yoy <= -0.25:
                    hits.append("KS_07")
                    evids.append(f"KS_07(GW/Eq={gw_eq*100:.0f}%,dnpYoY={dnp_yoy*100:.0f}%)")

                # KS_08: Debt & liquidity solvency stress
                if (
                    is_gen and sw1 not in SEC_SOLV_EXEMPT
                    and np.isfinite(debt_a) and debt_a >= 0.75
                    and np.isfinite(cash_a) and cash_a < 0.08
                    and ((np.isfinite(ocf_ttm) and ocf_ttm < 0) or (np.isfinite(cash_l) and cash_l < 0.12))
                ):
                    hits.append("KS_08")
                    evids.append(f"KS_08(Debt/A={debt_a*100:.0f}%,Cash={cash_a*100:.1f}%)")

                # KS_00_AUDIT_NON_STD
                op_s = str(self._st_op[idx_st])
                op_ord = int(self._st_op_ord[idx_st])
                if op_s in ("无法表示意见", "否定意见", "保留意见") and op_ord >= 0 and 0 <= (td_ord - op_ord) <= 420:
                    hits.append("KS_00_AUDIT_NON_STD")
                    evids.append(f"Audit={op_s}({self._st_op_nd[idx_st]})")

                # KS_14: Cyclical-peak low-PE high-YoY value trap
                m14_ex = (np.isfinite(gm_yoy) and gm_yoy > 0.02) or (np.isfinite(cl_qoq) and cl_qoq >= 0.15)
                m14_crack = (np.isfinite(inv_yoy) and np.isfinite(rev_yoy) and (inv_yoy - rev_yoy) > 0.15) or (np.isfinite(cl_qoq) and cl_qoq <= -0.15)
                pm_exit = (np.isfinite(pm_wchg) and pm_wchg < 0) or (np.isfinite(pm_nchg) and pm_nchg < 0)
                if (
                    sw1 != "银行"
                    and np.isfinite(pe) and 0 < pe < 20.0
                    and ((np.isfinite(rev_yoy) and rev_yoy > 0.50) or (np.isfinite(np_yoy) and np_yoy > 0.50))
                    and np.isfinite(gm_qoq) and gm_qoq < -0.02
                    and np.isfinite(ret120) and ret120 >= 0.15
                    and (pm_exit or m14_crack)
                    and not (np.isfinite(pb) and pb <= 1.2 and m14_ex)
                    and not m14_ex
                ):
                    hits.append("KS_14")
                    evids.append(f"KS_14(PE={pe:.1f},GM={gm_qoq*100:.1f}pp)")

        # KS_12 IPO 1-year overhang part (fundamental/market structure layer)
        if np.isfinite(fr) and fr < 0.25 and ftid > 10 and 200 <= ipo_days <= 265:
            if (np.isfinite(pe) and (pe > 40.0 or pe < 0.0)) or (np.isfinite(ocf_ni) and ocf_ni < 0.60):
                hits.append("KS_12")
                evids.append(f"KS_12(IPO_day={ipo_days},float={fr*100:.1f}%)")

        # KS_15 Extreme Top50 PM crowding exit OR Retail limit-up Xueqiu spike
        crowd_exit = np.isfinite(pm_hold) and pm_hold >= 12 and np.isfinite(pm_wchg) and pm_wchg < -1.0
        retail_spike = (lu == 1) and (xq5 >= 2)
        low_pos_turn = (
            np.isfinite(ret120) and ret120 < 0.20
            and np.isfinite(gm_qoq) and gm_qoq >= 0.02
            and np.isfinite(ocf_ni) and ocf_ni >= 0.80
            and not (np.isfinite(pm_hold) and pm_hold >= 12)
        )
        if (crowd_exit or retail_spike) and not low_pos_turn:
            hits.append("KS_15")
            evids.append(f"KS_15(PM={pm_hold:.0f}/{pm_wchg:+.1f}pp,LU={lu},XQ5={xq5})")

        # Preannounce PIT checks
        pr_rec = self._pre_by_code.get(c6)
        ea_pos_20 = ea_neg_20 = 0
        ea_amp_mid = np.nan
        if pr_rec is not None:
            pnd_slice, ps_i = pr_rec
            pos = int(np.searchsorted(pnd_slice, td, side="right")) - 1
            if pos >= 0:
                idx_pr = ps_i + pos
                days_ago = td_ord - int(self._pre_ord[idx_pr])
                p_rd = str(self._pre_rd[idx_pr])
                if 0 <= days_ago <= 20:
                    ea_pos_20 = int(self._pre_pos[idx_pr])
                    ea_neg_20 = int(self._pre_loss[idx_pr])
                    ea_amp_mid = float(self._pre_amp_mid[idx_pr])
                if 0 <= days_ago <= 60 and ((not latest_rd) or (p_rd > latest_rd)):
                    p_nd = str(self._pre_nd[idx_pr])
                    if int(self._pre_loss[idx_pr]) == 1:
                        hits.append("KS_00_PREANN_LOSS_CUT")
                        evids.append(f"PreAnn={self._pre_type[idx_pr]}({p_nd})")
                    elif int(self._pre_nr[idx_pr]) == 1 and np.isfinite(self._pre_amp_lo[idx_pr]) and self._pre_amp_lo[idx_pr] >= 0.50:
                        if idx_st >= 0 and (
                            (np.isfinite(self._st_dnp_q[idx_st]) and self._st_dnp_q[idx_st] <= 0)
                            or (np.isfinite(self._st_ded_rat[idx_st]) and self._st_ded_rat[idx_st] < 0.50)
                        ):
                            hits.append("KS_00_PREANN_NR_TEXT")
                            evids.append(f"PreAnnNR({p_nd})")

        snap["ea_pos_20d"] = float(ea_pos_20)
        snap["ea_neg_20d"] = float(ea_neg_20)
        snap["ea_amp_mid"] = ea_amp_mid
        return hits, evids, latest_rd, latest_nd, idx_st, snap

    def _eval_notice_rules(
        self, c6: str, td: str, td_ord: int, sw1: str, dctx: dict[str, float],
        snap: dict[str, float], lookback_days: int = 180, extra_events: list[tuple] | None = None,
    ) -> tuple[list[str], list[str]]:
        hits: list[str] = []
        evids: list[str] = []
        win_days = max(lookback_days, 180)
        lo_dt = _date.fromordinal(td_ord - win_days).strftime("%Y-%m-%d")

        ev_rows: list[tuple[str, int, str, int, int, str]] = []
        rec = self._ev_by_code.get(c6)
        if rec is not None:
            av_slice, es_i = rec
            i0 = int(np.searchsorted(av_slice, lo_dt, side="left"))
            i1 = int(np.searchsorted(av_slice, td, side="right"))
            for k in range(es_i + i0, es_i + i1):
                ev_rows.append((str(self._ev_av[k]), int(self._ev_ord[k]), str(self._ev_tags[k]), int(self._ev_rd[k]), int(self._ev_cl[k]), str(self._ev_ttl[k])))

        if extra_events:
            seen_keys = {(r[0], r[5][:60]) for r in ev_rows}
            for item in extra_events:
                av_d, tags_s, is_rd, is_cl, ttl = item
                if lo_dt <= av_d <= td and (av_d, ttl[:60]) not in seen_keys:
                    ev_rows.append((av_d, _to_ord(av_d), tags_s, is_rd, is_cl, ttl))
                    seen_keys.add((av_d, ttl[:60]))
            ev_rows.sort(key=lambda x: x[0])

        if not ev_rows:
            return hits, evids

        gm_qoq = snap.get("gm_qoq", np.nan)
        rev_yoy = snap.get("rev_yoy", np.nan)
        ocf_ni = snap.get("ocf_ni", np.nan)
        debt_a = snap.get("debt_a", np.nan)
        bm20 = dctx["bm20"]
        fr = dctx["fr"]
        tmv = dctx["tmv"]

        open_red_ctrl = reg_hard_dt = reg_inq_dt = impair_dt = lockup_dt = ""
        ma_term_dt = pledge_stress_dt = audit_notice_dt = pre_rev_dt = ""
        resign_crit_dt = ""
        resign_dts: list[str] = []
        pledge_60_cnt = 0

        for av_d, av_ord, tags_s, is_rd, _, ttl in ev_rows:
            d_ago = td_ord - av_ord
            tags = set(tags_s.split("|"))

            if "RED_DONE" in tags or is_rd == 1:
                open_red_ctrl = ""
            elif "RED_PLAN_CTRL" in tags and d_ago <= lookback_days:
                open_red_ctrl = f"{av_d}:{ttl[:28]}"

            if ("CLEAR_DETENTION" in tags or "CLEAR_DELIST" in tags) and d_ago <= 60:
                reg_hard_dt = ""
            if "REG_HARD" in tags and d_ago <= 60:
                reg_hard_dt = f"{av_d}:{ttl[:28]}"
            if "REG_INQ" in tags and d_ago <= 60:
                reg_inq_dt = f"{av_d}:{ttl[:28]}"

            if "EXEC_RESIGN_CRIT" in tags and d_ago <= 90:
                resign_crit_dt = f"{av_d}:{ttl[:28]}"
            if ("EXEC_RESIGN_CRIT" in tags or "EXEC_RESIGN_EXEC" in tags) and d_ago <= 90:
                resign_dts.append(av_d)

            if "IMPAIRMENT" in tags and d_ago <= 60:
                impair_dt = f"{av_d}:{ttl[:28]}"
            if "LOCKUP_UNLOCK" in tags and d_ago <= 60:
                lockup_dt = f"{av_d}:{ttl[:28]}"
            if "MA_TERM" in tags and d_ago <= 60:
                ma_term_dt = f"{av_d}:{ttl[:28]}"
            if "PLEDGE_STRESS" in tags and d_ago <= 60:
                pledge_stress_dt = f"{av_d}:{ttl[:28]}"
                pledge_60_cnt += 1
            elif "PLEDGE_GEN" in tags and d_ago <= 60:
                pledge_60_cnt += 1
                if pledge_60_cnt >= 2:
                    pledge_stress_dt = f"{av_d}:cnt={pledge_60_cnt}"
            if "AUDIT_NON_STD" in tags and d_ago <= 90:
                audit_notice_dt = f"{av_d}:{ttl[:28]}"
            if "PREANN_REV_DOWN" in tags and d_ago <= 45:
                pre_rev_dt = f"{av_d}:{ttl[:28]}"

        # KS_07 Notice Impairment wing
        gw_exempt = (sw1 in SEC_FINANCIALS) or (sw1 in {"石油石化", "公用事业", "食品饮料", "家用电器"} and np.isfinite(ocf_ni) and ocf_ni >= 1.0)
        if impair_dt and (not gw_exempt) and np.isfinite(gm_qoq) and gm_qoq < 0.0:
            hits.append("KS_07")
            evids.append(f"KS_07_Notice({impair_dt})")

        # KS_09 Core Exec / CFO / Tech Resignation Cluster
        if (resign_crit_dt or len(resign_dts) >= 2) and not (sw1 in SEC_RESIGN_SOE_EXEMPT and np.isfinite(tmv) and tmv >= 500.0):
            hits.append("KS_09")
            evids.append(f"KS_09({resign_crit_dt or f'resign_90d={len(resign_dts)}'})")

        # KS_10 Open 180d Reduction Plan + Weakening (exempt strong acceleration)
        strong_accel = np.isfinite(gm_qoq) and gm_qoq >= 0.02 and np.isfinite(rev_yoy) and rev_yoy >= 0.25
        weak_cond = (np.isfinite(gm_qoq) and gm_qoq < -0.03) or (bm20 == 1 and np.isfinite(gm_qoq) and gm_qoq < -0.015)
        if open_red_ctrl and weak_cond and not strong_accel:
            hits.append("KS_10")
            evids.append(f"KS_10({open_red_ctrl})")

        # KS_11 Regulatory / Delist / Inquiry
        if reg_hard_dt:
            hits.append("KS_11")
            evids.append(f"KS_11({reg_hard_dt})")
        elif reg_inq_dt and ((np.isfinite(ocf_ni) and ocf_ni < 0.80) or (np.isfinite(gm_qoq) and gm_qoq < 0.0)):
            hits.append("KS_11")
            evids.append(f"KS_11_Inq({reg_inq_dt})")

        # KS_12 Notice Lockup wing
        if lockup_dt and np.isfinite(fr) and fr < 0.25:
            hits.append("KS_12")
            evids.append(f"KS_12_Lockup({lockup_dt})")

        # KS_13 Terminated M&A / High Pledge Crisis
        exempt_ma = np.isfinite(tmv) and tmv >= 300.0 and np.isfinite(ocf_ni) and ocf_ni >= 1.0 and np.isfinite(debt_a) and debt_a < 0.50
        if (ma_term_dt and not exempt_ma) or pledge_stress_dt:
            hits.append("KS_13")
            evids.append(f"KS_13({ma_term_dt or pledge_stress_dt})")

        if audit_notice_dt:
            hits.append("KS_00_AUDIT_NON_STD")
            evids.append(f"AuditNotice({audit_notice_dt})")
        if pre_rev_dt:
            hits.append("KS_00_PREANN_LOSS_CUT")
            evids.append(f"PreRevDown({pre_rev_dt})")

        return hits, evids

    def evaluate_pairs(
        self,
        trade_dates: Iterable[str],
        codes: Iterable[str],
        mode: str = "full_pit",
        notice_lookback_days: int = 180,
        extra_events_by_code: dict[str, list[tuple]] | None = None,
        extra_xq_by_code: dict[str, int] | None = None,
    ) -> pd.DataFrame:
        assert mode in ("fundamental_only", "full_pit"), f"Invalid mode: {mode}"
        td_list = [str(d)[:10] for d in trade_dates]
        c_list = [norm_code(c) for c in codes]
        assert len(td_list) == len(c_list), "trade_dates and codes length mismatch"

        T = len(self.cal_dates)
        ord_cache: dict[str, int] = {}
        tid_cache: dict[str, int] = {}
        rows = []
        for td, c6 in zip(td_list, c_list):
            td_ord = ord_cache.get(td)
            if td_ord is None:
                td_ord = _to_ord(td)
                ord_cache[td] = td_ord
            tid = tid_cache.get(td)
            if tid is None:
                pos_t = int(np.searchsorted(self.cal_dates, td, side="right")) - 1
                tid = min(max(pos_t, 0), T - 1) if T > 0 else -1
                tid_cache[td] = tid

            sw1, sw2 = self.get_sw(c6, td)
            ex_xq = int(extra_xq_by_code.get(c6, 0)) if extra_xq_by_code else 0
            dctx = self._get_daily_ctx(c6, tid, extra_xq_add=ex_xq)
            f_hits, f_ev, l_rd, l_nd, _, snap = self._eval_fundamental_rules(c6, td, td_ord, sw1, dctx)

            n_hits, n_ev = ([], [])
            if mode == "full_pit":
                extra = extra_events_by_code.get(c6) if extra_events_by_code else None
                n_hits, n_ev = self._eval_notice_rules(
                    c6, td, td_ord, sw1, dctx, snap, lookback_days=notice_lookback_days, extra_events=extra
                )

            all_rules = sorted(set(f_hits + n_hits))
            hard_hits = [r for r in all_rules if r in self.hard_kill_rules]
            soft_hits = [r for r in all_rules if r not in self.hard_kill_rules]
            verdict = "HARD_KILL" if hard_hits else ("SOFT_WARN" if soft_hits else "CLEAN")
            fund_part = sorted({r for r in all_rules if RULE_META.get(r, ("", "fundamental", ""))[1] != "notice"})
            not_part = sorted({r for r in all_rules if RULE_META.get(r, ("", "fundamental", ""))[1] in ("notice", "hybrid") and r in n_hits})
            rows.append({
                "trade_date": td,
                "code": c6,
                "sw1": sw1,
                "sw2": sw2,
                "verdict": verdict,
                "hard_kill": bool(hard_hits),
                "soft_warn": bool(soft_hits),
                "hard_rules": ",".join(hard_hits),
                "soft_rules": ",".join(soft_hits),
                "all_rules": ",".join(all_rules),
                "fundamental_rules": ",".join(fund_part),
                "notice_rules": ",".join(not_part),
                "notice_coverage_tier": self.coverage_tier(td) if mode == "full_pit" else "FUNDAMENTAL_ONLY",
                "latest_report_date": l_rd,
                "latest_notice_date": l_nd,
                "evidence": "; ".join(f_ev + n_ev),
            })
        return pd.DataFrame(rows)

    def get_health_inputs(self, trade_dates: Iterable[str], codes: Iterable[str]) -> pd.DataFrame:
        """Extract strictly PIT inputs needed by Wave 9 0-100 Cross-Era Health Gate & April Guillotine."""
        td_list = [str(d)[:10] for d in trade_dates]
        c_list = [norm_code(c) for c in codes]
        T = len(self.cal_dates)

        # Lazy filtered load of SW2 breadth strictly for queried trade dates (< 2 MB)
        sw2_bmap: dict[tuple[str, str], tuple[float, float]] = {}
        sw2b_p = self.cdir / "sw2_daily_breadth.parquet"
        if sw2b_p.exists() and td_list:
            q_dates = sorted({self.cal_dates[min(max(int(np.searchsorted(self.cal_dates, td, side="right")) - 1, 0), T - 1)] for td in td_list}) if T > 0 else []
            if q_dates:
                sw2b = pq.read_table(sw2b_p, filters=[("date", "in", q_dates)]).to_pandas()
                sw2_bmap = {
                    (str(d), str(s2)): (float(r20), float(br))
                    for d, s2, r20, br in zip(sw2b["date"], sw2b["sw2"], sw2b["sw2_ew_ret20"], sw2b["sw2_ma20_breadth"])
                }
                del sw2b

        out = []
        for td, c6 in zip(td_list, c_list):
            pos_t = int(np.searchsorted(self.cal_dates, td, side="right")) - 1
            tid = min(max(pos_t, 0), T - 1) if T > 0 else -1
            eff_d = str(self.cal_dates[tid]) if tid >= 0 else td
            td_ord = _to_ord(td)
            sw1, sw2 = self.get_sw(c6, td)
            dctx = self._get_daily_ctx(c6, tid)
            _, _, _, _, idx_st, snap = self._eval_fundamental_rules(c6, td, td_ord, sw1, dctx)
            pm_cnt, _, pm_nchg = self._get_pm_ctx(c6, td)
            fh_hp, fh_yoy = self._get_fh_ctx(c6, td)
            tmv = dctx["tmv"]
            fcf_y = np.nan
            if np.isfinite(snap.get("fcf_y", np.nan)) and np.isfinite(tmv) and tmv > 0:
                fcf_y = float(np.clip(snap["fcf_y"] / (tmv * 1e8), -0.5, 0.5))
            dnp_y = snap.get("dnp_yoy", np.nan)
            g_dnp = float(np.clip(dnp_y * 100.0, 5.0, 200.0)) if (np.isfinite(dnp_y) and dnp_y > 0.05) else np.nan
            pe = dctx["pe"]
            peg = (pe / g_dnp) if (np.isfinite(pe) and pe > 0 and np.isfinite(g_dnp) and g_dnp > 0) else np.nan
            sw2_r20, sw2_br = sw2_bmap.get((eff_d, sw2), (np.nan, np.nan))
            out.append({
                "trade_date": td, "code": c6, "sw1": sw1, "sw2": sw2,
                "ocf_to_ni_ttm": snap.get("ocf_ni", np.nan),
                "fcf_yield": fcf_y,
                "deduct_ratio": snap.get("ded_rat", np.nan),
                "ar_rev_diff": snap.get("ar_diff", np.nan),
                "gm_chg_qoq": snap.get("gm_qoq", np.nan),
                "cl_qoq": snap.get("cl_qoq", np.nan),
                "inv_rev_scissors": snap.get("inv_sc", np.nan),
                "dnp_yoy_q": dnp_y,
                "rev_yoy_q": snap.get("rev_yoy", np.nan),
                "pbMRQ": dctx["pb"],
                "psTTM": dctx["ps"],
                "peTTM_pit": pe,
                "peg_g3": peg,
                "roe_ttm": snap.get("roe", np.nan),
                "pm_hold_cnt": pm_cnt,
                "pm_cnt_chg1q": pm_nchg,
                "fh_hp": fh_hp,
                "fh_cnt_yoy": fh_yoy,
                "sw2_ew_ret20": sw2_r20,
                "sw2_ma20_breadth": sw2_br,
                "ea_pos_20d": snap.get("ea_pos_20d", 0.0),
                "ea_neg_20d": snap.get("ea_neg_20d", 0.0),
                "ea_amp_mid": snap.get("ea_amp_mid", np.nan),
                "has_stmt": 1 if idx_st >= 0 else 0,
            })
        return pd.DataFrame(out)


def get_kill_switch_flags(
    trade_dates: Iterable[str],
    codes: Iterable[str],
    mode: str = "full_pit",
    cache_dir: Path | str | None = None,
    as_of_cutoff_date: str | None = None,
    hard_kill_rules: set[str] | None = None,
    notice_lookback_days: int = 180,
) -> pd.DataFrame:
    """Backtest interface: evaluate strict PIT kill-switch flags for (trade_date, code) pairs."""
    eng = KillSwitchEngine(cache_dir=cache_dir, as_of_cutoff_date=as_of_cutoff_date, hard_kill_rules=hard_kill_rules)
    return eng.evaluate_pairs(trade_dates, codes, mode=mode, notice_lookback_days=notice_lookback_days)


def evaluate_live_candidates(
    as_of_dt_cst: str,
    codes: Iterable[str],
    notice_lookback_days: int = 180,
    mode: str = "full_pit",
    cache_dir: Path | str | None = None,
    hard_kill_rules: set[str] | None = None,
    live_db_refresh: bool = True,
) -> pd.DataFrame:
    """
    09:25 live pre-open gatekeeper interface.
    Enforces `< 09:20` CST availability rule on cninfo_notices_5y_pit.db (?mode=ro) up to `as_of_dt_cst`,
    plus live Xueqiu count refresh up to `as_of_dt_cst`.
    """
    as_of_s = str(as_of_dt_cst).strip()
    as_of_date = as_of_s[:10]
    as_of_time = as_of_s[11:19] if len(as_of_s) >= 16 else "09:25:00"
    eff_dt_bound = f"{as_of_date} 09:19:59" if "09:20:00" <= as_of_time <= "09:30:00" else as_of_s

    c_list = [norm_code(c) for c in codes]
    eng = KillSwitchEngine(cache_dir=cache_dir, hard_kill_rules=hard_kill_rules)
    last_cal = str(eng.cal_dates[-1])

    extra_events: dict[str, list[tuple]] = {}
    extra_xq: dict[str, int] = {}
    if mode == "full_pit" and live_db_refresh and as_of_date > last_cal and c_list:
        if (DATA_DIR / "cninfo_notices_5y_pit.db").exists():
            lo_dt = f"{last_cal} 09:20:00"
            con = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
            ph = ",".join(["?"] * len(c_list))
            rows = con.execute(
                f"SELECT sec_code, title, ann_type, pub_datetime_cst FROM notices "
                f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                (*c_list, lo_dt, eff_dt_bound),
            ).fetchall()
            con.close()
            for sc, title, atype, _ in rows:
                tags, is_rd, is_cl = _classify_notice_row(title, atype)
                if tags:
                    extra_events.setdefault(norm_code(sc), []).append(
                        (as_of_date, "|".join(tags), int(is_rd), int(is_cl), str(title or "")[:120])
                    )
        if XQ_DB_PATH.exists():
            con_x = sqlite3.connect(f"file:{XQ_DB_PATH}?mode=ro", uri=True)
            ph = ",".join(["?"] * len(c_list))
            xq_r = con_x.execute(
                f"SELECT symbol, COUNT(*) FROM xueqiu_posts WHERE (substr(symbol,3,6) IN ({ph}) OR symbol IN ({ph})) "
                f"AND created_time_str > ? AND created_time_str <= ? GROUP BY symbol",
                (*c_list, *c_list, f"{last_cal} 15:00:00", as_of_s),
            ).fetchall()
            con_x.close()
            for sym, cnt in xq_r:
                extra_xq[norm_code(sym)] = extra_xq.get(norm_code(sym), 0) + int(cnt)

    df = eng.evaluate_pairs(
        [as_of_date] * len(c_list),
        c_list,
        mode=mode,
        notice_lookback_days=notice_lookback_days,
        extra_events_by_code=extra_events,
        extra_xq_by_code=extra_xq,
    )
    df.insert(0, "as_of_dt_cst", as_of_s)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="PIT Kill-Switch V4 Cache Builder & Live Evaluator")
    ap.add_argument("--build-cache", action="store_true", help="Build or rebuild cache")
    ap.add_argument("--cutoff", default="", help="Optional hard cutoff date YYYY-MM-DD")
    ap.add_argument("--force", action="store_true", help="Force rebuild cache")
    ap.add_argument("--live-dt", default="", help="Optional live evaluation CST datetime e.g. '2026-11-30 09:25:00'")
    ap.add_argument("--codes", default="", help="Comma-separated codes for live evaluation")
    args = ap.parse_args()

    if args.build_cache:
        meta = build_pit_kill_switch_cache(as_of_cutoff_date=(args.cutoff or None), force_rebuild=args.force)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    if args.live_dt and args.codes:
        df = evaluate_live_candidates(args.live_dt, [c.strip() for c in args.codes.split(",") if c.strip()])
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
