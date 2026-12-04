#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_extract_events.py — Strict PIT per-message structured extraction for ZSXQ (186,744 rows)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
ZSXQ_PQ = ROOT / "sim-portfolio/data/cold_data/zsxq_media/zsxq_pit_backtest.parquet"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RE_HTML_TAG = re.compile(r"<[^>]+>")
RE_DISCLAIMER = re.compile(r"(?:风险提示|免责声明|特别提示|风险因素|投资建议及风险)[:：][\s\S]*$")

RE_ORDER_YI = re.compile(
    r"(?:在手订单|新签订单|中标金额|合同金额|订单金额|签署[^。\n]{0,10}?(?:合同|协议|订单)|中标|大单|拿单|订单|采购|供货)"
    r"[^。\n]{0,14}?(?<!市值)(?<!市场)(?<!空间)(\d+(?:\.\d+)?)\s*(万?亿|千万|百万)"
)
RE_CAPEX_YI = re.compile(
    r"(?:项目总投资|拟投资|计划投资|募投|资本开支|扩产投资|投资建设|拟投)"
    r"[^。\n]{0,16}?(\d+(?:\.\d+)?)\s*(万?亿|千万|百万)"
)
RE_PRICE_PCT = re.compile(
    r"(?:涨价|提价|调价|报价上调|价格上调|售价上调|均价上调|提价幅度|上调幅度|价格上涨|售价上涨)"
    r"[^。\n]{0,14}?(\d+(?:\.\d+)?)\s*%"
)
RE_EARN_PCT = re.compile(
    r"(?:净利润|归母净利|扣非净利|扣非净利润|业绩预告|业绩快报|预增)"
    r"[^。\n]{0,28}?(?:同比|增长|增幅|预增|\+|YoY|yoy)[^。\n]{0,12}?(\d+(?:\.\d+)?)\s*%"
)
RE_GEN_NUM = re.compile(
    r"\d+(?:\.\d+)?\s*(?:亿元|万元|GW|MW|GWh|TWh|万片|万台|万套|万颗|亿美元|万美元|%|倍)"
)

RE_PRICE_KW = re.compile(r"涨价|提价|上调价格|调价函|涨价函|价格上调|报价上调")
RE_PRICE_LETTER = re.compile(r"涨价函|调价函|调价通知|提价通知")
RE_SHORTAGE_KW = re.compile(r"缺货|紧缺|供不应求|一货难求|交期拉长|排单|满产满销")
RE_HALT_KW = re.compile(r"断供|停产|停工|减产")
RE_EARN_KW = re.compile(r"业绩预告|业绩快报|预增|净利润|归母净利|扣非净利")
RE_BEAT_KW = re.compile(r"超预期|大超预期|远超预期|超出预期|高于预期")
RE_TURNAROUND = re.compile(r"扭亏|扭亏为盈")
RE_CAPEX_KW = re.compile(r"翻倍|产能|满产|排单|扩产|资本开支|CapEx|capex")
RE_DOUBLE_CAP = re.compile(r"(?:产能|订单|出货|业绩|需求|排产)[^。\n]{0,15}翻倍|翻倍[^。\n]{0,15}(?:产能|订单|出货|增长)")

RE_TIER1 = re.compile(
    r"英伟达|Nvidia|NVIDIA|NVDA|台积电|TSMC|华为|昇腾|海思|特斯拉|Tesla|TSLA|苹果|Apple|AAPL|"
    r"字节|豆包|阿里|Meta|微软|Microsoft|谷歌|Google|OpenAI|博通|Broadcom|SK海力士|宁德时代|CATL|比亚迪"
)
RE_OFFICIAL = re.compile(r"公告|纪要|调研|涨价函|调价函|业绩预告|业绩快报|官微|官网|签署.*协议|中标")
RE_RUMOR = re.compile(r"据说|传闻|网传|小作文|听说|传言|坊间|市场传|有消息称")
RE_SOFT_HEDGE = re.compile(r"可能|或将|有望|预计将|猜测|或许")

OVERSEAS_PATTERNS = {
    "ov_nvda_aihw": re.compile(r"英伟达|Nvidia|NVIDIA|NVDA|GB200|GB300|Rubin|Blackwell|光模块|CPO|800G|1\.6T|算力|液冷|铜连接|博通|Broadcom"),
    "ov_openai_app": re.compile(r"OpenAI|ChatGPT|Sora|Claude|Anthropic|Gemini|DeepSeek|AI应用|智能体|Agent|大模型"),
    "ov_tesla_robot": re.compile(r"特斯拉|Tesla|TSLA|Optimus|人形机器人|机器人|FSD|智驾|自动驾驶|Robotaxi"),
    "ov_tsmc_semi": re.compile(r"台积电|TSMC|CoWoS|HBM|存储|DRAM|NAND|美光|Micron|SK海力士|半导体设备|光刻机|ASML|半导体材料|晶圆"),
    "ov_apple_chain": re.compile(r"苹果|Apple|AAPL|iPhone|果链|Vision Pro|折叠屏|端侧AI"),
    "ov_macro_comm": re.compile(r"美债|美联储|Fed|降息|加息|CPI|非农|关税|特朗普|Trump|原油|黄金|有色|铜价|铝价|白银|WTI|布伦特"),
}

THEME_PATTERNS = {
    "th_ai_hw": OVERSEAS_PATTERNS["ov_nvda_aihw"],
    "th_ai_app": OVERSEAS_PATTERNS["ov_openai_app"],
    "th_robot": OVERSEAS_PATTERNS["ov_tesla_robot"],
    "th_semi": OVERSEAS_PATTERNS["ov_tsmc_semi"],
    "th_solid_bat": re.compile(r"固态电池|全固态|硫化物|干法电极|半固态"),
    "th_space": re.compile(r"商业航天|卫星互联网|低轨卫星|火箭|星链|Starlink"),
    "th_low_alt": re.compile(r"低空经济|eVTOL|飞行汽车|无人机"),
    "th_fusion": re.compile(r"可控核聚变|核聚变|托卡马克|人造太阳"),
    "th_pharma": re.compile(r"创新药|ADC|GLP-1|双抗|临床试验|CXO|集采"),
    "th_ma": re.compile(r"并购重组|借壳|重组预案|资产注入|并购"),
    "th_price_chem": re.compile(r"涨价|提价|化工|制冷剂|草甘膦|磷化工|TMA|染料|有色|稀土|钨|锑"),
}

# Strict negative regexes (evaluated AFTER stripping boilerplate disclaimer tail!)
RE_NEG_DEBUNK = re.compile(r"辟谣|不实信息|传闻不实|澄清公告|暂无合作|并无合作|无任何合作|未涉及.*合作|不存在.*合作|未签署")
RE_NEG_CUT = re.compile(r"(?<!无)(?<!不)(?<!未)(?:砍单|削减订单|取消订单|下修业绩|业绩下修|不及预期|低于预期|业绩预亏|大幅预减|产能过剩|价格跌|跌价|降价承压)")
RE_NEG_REG = re.compile(r"(?<!终止)(?<!拟不)(?<!完毕)(?:减持计划|拟减持|股东减持|大股东减持|高管减持|问询函|关注函|立案调查|被立案|警示函|监管函|行政处罚|监管措施)")


def _to_yi(val_str: str, unit: str) -> float:
    v = float(val_str)
    if unit == "万亿":
        return v * 10000.0
    if unit == "千万":
        return v * 0.1
    if unit == "百万":
        return v * 0.01
    return v


def _max_yi(pat: re.Pattern[str], text: str) -> float:
    best = np.nan
    for m in pat.finditer(text):
        v = _to_yi(m.group(1), m.group(2))
        if 0.01 <= v <= 50000.0:
            if np.isnan(best) or v > best:
                best = v
    return best


def _max_pct(pat: re.Pattern[str], text: str, hi: float = 2000.0) -> float:
    best = np.nan
    for m in pat.finditer(text):
        v = float(m.group(1))
        if 0.1 <= v <= hi:
            if np.isnan(best) or v > best:
                best = v
    return best


def main() -> None:
    print("Reading zsxq_pit_backtest.parquet...")
    df = pd.read_parquet(ZSXQ_PQ)
    n_rows = len(df)

    pt = df["parsed_time"].fillna("").astype(str)
    ntd = df["next_open_trade_date"].fillna("").astype(str)
    sb = df["session_bucket"].fillna("").astype(str)
    dt_col = df["date"].fillna("").astype(str)
    is_ov = sb.isin(["POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY"])
    is_intra = sb == "INTRADAY"

    pit_ok = (
        (is_ov & (pt < (ntd + " 09:25")) & (ntd <= "2026-12-03"))
        | (is_intra & (dt_col <= "2026-12-03"))
    )
    intra_next_ok = is_intra & (ntd > dt_col) & (ntd <= "2026-12-03") & (pt < (ntd + " 09:25"))

    tk_s = df["tickers"].fillna("").astype(str)
    n_tk = np.array([len([x for x in s.split(",") if x.strip()]) if s else 0 for s in tk_s], dtype=np.int16)

    hhmm = pt.str.slice(11, 16)
    time_win = np.where(
        is_intra & (hhmm < "11:35"), "09:30-11:30",
        np.where(
            is_intra, "13:00-15:00",
            np.where(
                hhmm < "07:30", "00:00-07:30",
                np.where(hhmm < "09:25", "07:30-09:25", "15:00-24:00")
            )
        )
    )

    orig_arr = df["orig_text"].fillna("").astype(str).tolist()
    ocr_arr = df["ocr_text"].fillna("").astype(str).tolist()
    clean_arr = df["clean_text"].fillna("").astype(str).tolist()

    order_yi = np.full(n_rows, np.nan, dtype=np.float32)
    capex_yi = np.full(n_rows, np.nan, dtype=np.float32)
    price_pct = np.full(n_rows, np.nan, dtype=np.float32)
    earn_pct = np.full(n_rows, np.nan, dtype=np.float32)

    flags_cols = [
        "has_price_kw", "has_price_letter", "has_shortage_kw", "has_halt_kw",
        "has_earn_kw", "has_beat_kw", "has_turnaround", "has_capex_kw", "has_double_cap",
        "has_tier1", "has_official", "has_rumor", "has_soft_hedge", "has_gen_num",
        "neg_debunk", "neg_cut", "neg_reg",
    ] + list(OVERSEAS_PATTERNS.keys()) + list(THEME_PATTERNS.keys())
    flags = {k: np.zeros(n_rows, dtype=bool) for k in flags_cols}

    print("Extracting clean regex features (with disclaimer stripping)...")
    for i in range(n_rows):
        t_orig = RE_HTML_TAG.sub(" ", orig_arr[i])
        t_all = t_orig
        if ocr_arr[i]:
            t_all = t_all + "\n" + ocr_arr[i]
        if clean_arr[i]:
            t_all = t_all + "\n" + clean_arr[i]
        t_body = RE_DISCLAIMER.sub("", t_all)

        order_yi[i] = _max_yi(RE_ORDER_YI, t_body)
        capex_yi[i] = _max_yi(RE_CAPEX_YI, t_body)
        price_pct[i] = _max_pct(RE_PRICE_PCT, t_body, hi=500.0)
        ep = _max_pct(RE_EARN_PCT, t_body, hi=5000.0)
        if np.isnan(ep) and RE_EARN_KW.search(t_body) and ("翻倍" in t_body):
            ep = 100.0
        earn_pct[i] = ep

        flags["has_price_kw"][i] = bool(RE_PRICE_KW.search(t_body))
        flags["has_price_letter"][i] = bool(RE_PRICE_LETTER.search(t_body))
        flags["has_shortage_kw"][i] = bool(RE_SHORTAGE_KW.search(t_body))
        flags["has_halt_kw"][i] = bool(RE_HALT_KW.search(t_body))
        flags["has_earn_kw"][i] = bool(RE_EARN_KW.search(t_body))
        flags["has_beat_kw"][i] = bool(RE_BEAT_KW.search(t_body))
        flags["has_turnaround"][i] = bool(RE_TURNAROUND.search(t_body))
        flags["has_capex_kw"][i] = bool(RE_CAPEX_KW.search(t_body))
        flags["has_double_cap"][i] = bool(RE_DOUBLE_CAP.search(t_body))
        flags["has_tier1"][i] = bool(RE_TIER1.search(t_body))
        flags["has_official"][i] = bool(RE_OFFICIAL.search(t_body))
        flags["has_rumor"][i] = bool(RE_RUMOR.search(t_body))
        flags["has_soft_hedge"][i] = bool(RE_SOFT_HEDGE.search(t_body))
        flags["has_gen_num"][i] = bool(RE_GEN_NUM.search(t_body))
        flags["neg_debunk"][i] = bool(RE_NEG_DEBUNK.search(t_body))
        flags["neg_cut"][i] = bool(RE_NEG_CUT.search(t_body))
        flags["neg_reg"][i] = bool(RE_NEG_REG.search(t_body))

        for k, pat in OVERSEAS_PATTERNS.items():
            flags[k][i] = bool(pat.search(t_body))
        for k, pat in THEME_PATTERNS.items():
            flags[k][i] = bool(pat.search(t_body))

    ocr_chars = df["ocr_chars"].fillna(0).to_numpy(np.int32)
    orig_len = df["orig_len"].fillna(0).to_numpy(np.int32)
    is_tr = df["is_text_report"].fillna(False).to_numpy(bool)
    cat = df["category"].fillna("").astype(str)
    has_concrete = (
        np.isfinite(order_yi) | np.isfinite(price_pct) | np.isfinite(earn_pct)
        | np.isfinite(capex_yi) | flags["has_gen_num"]
    )
    solid = (
        (~flags["has_rumor"])
        & has_concrete
        & (flags["has_tier1"] | (ocr_chars > 100) | flags["has_official"] | is_tr)
        & (cat.isin(["涨价缺货", "订单催化", "研报纪要"]).to_numpy() | flags["has_official"])
    )
    flaky = (
        (flags["has_rumor"] & (~flags["has_official"]))
        | ((~has_concrete) & (~flags["has_tier1"]) & (ocr_chars <= 100) & (flags["has_soft_hedge"] | (orig_len < 120)))
    )
    hardness = np.where(solid, "SOLID", np.where(flaky & (~solid), "FLAKY", "MID"))

    out = pd.DataFrame({
        "topic_hash": df["topic_hash"],
        "date": dt_col,
        "parsed_time": pt,
        "session_bucket": sb,
        "time_window": time_win,
        "next_open_trade_date": ntd,
        "pit_ok": pit_ok.to_numpy(bool),
        "intra_next_ok": intra_next_ok.to_numpy(bool),
        "author": df["author"].fillna("").astype(str),
        "category": cat,
        "sentiment": df["sentiment"].fillna("").astype(str),
        "tickers": tk_s,
        "n_tk": n_tk,
        "has_image": df["has_image"].fillna(False).to_numpy(bool),
        "ocr_chars": ocr_chars,
        "orig_len": orig_len,
        "is_text_report": is_tr,
        "order_yi": order_yi,
        "capex_yi": capex_yi,
        "price_pct": price_pct,
        "earn_pct": earn_pct,
        "has_concrete_num": has_concrete,
        "hardness": hardness,
    })
    for k, arr in flags.items():
        out[k] = arr

    out_pq = CACHE_DIR / "zsxq_structured_events_pit.parquet"
    out.to_parquet(out_pq, index=False)
    print(f"Saved {out_pq}: rows={len(out):,}, pit_ok={out['pit_ok'].sum():,}")
    print("Hardness distribution:", out["hardness"].value_counts().to_dict())
    print("Non-NaN counts: order_yi=", np.isfinite(order_yi).sum(),
          "price_pct=", np.isfinite(price_pct).sum(),
          "earn_pct=", np.isfinite(earn_pct).sum(),
          "capex_yi=", np.isfinite(capex_yi).sum())
    for k in ["neg_debunk", "neg_cut", "neg_reg"] + list(OVERSEAS_PATTERNS.keys()):
        print(f"  {k}: {out[k].sum():,}")


if __name__ == "__main__":
    main()
