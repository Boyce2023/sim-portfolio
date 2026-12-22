#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
fast_1to2_today.py — 「一进二生产主策略定版 V20 跨板协同升级版」（含 fb20_cln>=2 跨板抑制扣25分 + PIT 复权卫生修复 · 2026-11-24）

与 upgrade_1to2_pit.py (V19_cand) 100% 对齐：
  1. 【V18 主轨与周一通道 100% 保留】
     - 常规门槛 304.8 分（昨日一进二封板率 > 75% 提至 329.8 分），题材底线 45 分（周一无常规票放宽开盘 1.5%~9.0%、题材 38 分）。
     - 伴生一字大票(>90亿)-25分、百股高潮阶梯扣分、一超两弱T3扣15分、跨年规则 α/β/γ 100% 不变。
  2. 【V19 新增第3顺位候补轨 fb_dom295_dark_lowpos_fallback】
     - 当 V18 主轨与周一通道均无票过线时，若第 2/3 主线板块 (rk_theme in {2, 3}) 可买竞价头名 (true_buy_rk == 1) 满足：
       雪球盘前 < 4 帖 (xq_cnt_pre < 4)、启动前20日箱体低位 (pos20_d0 <= 0.40)、硬催化/重组/先锋新词火花、
       首板零拉萨及一日游席位 (not lhb_bad_seat)，且去主线压制后得分 >= 295.0，作为第 3 顺位候补触发。
  3. 【V19 卖出对偶升级 M1_day3_relay_exempt】
     - 封死二板次日 (D3) 若开盘落入 [-6.5%, +2.5%] 且盘前雪球 < 4 帖、二板封成比 < 25% (或缺失)，
       豁免 10:30 破分时均价线卖出，留至 15:00 未封清仓 (防暗牌接力洗盘震飞)。
  4. 【实证基准】
     - 五年 97 笔胜率 68.04%，盈亏比 2.87，单仓 338.37 倍，日等权 65.74 倍，回撤 15.97%，同期沪深 300 跌 18.49%。

用法：
  1. /opt/homebrew/bin/python3.13 scripts/fast_1to2_today.py --sync-all
     依次同步近期东财公告库 (notices.db)、15:15后同步开盘啦涨停题材 (astock_concept_vocab.py)、
     增量抓取社区新帖与新概念抽取、自动归档当日雪球概念快照与同花顺全量涨停池、
     合并读取 8年全量开盘啦库 + 增量，最后构建 1to2_premarket_cache.json。
  2. /opt/homebrew/bin/python3.13 scripts/fast_1to2_today.py --build-cache
     读取 2017-08 至今全量日线（若 15:05 后 parquet 尚未含今日日线，自动并发拉腾讯实时收盘快照无缝补齐今日日线），
     严格运行 8 年动态题材与破冰新词历史追踪、计算三层净化、先验分 s_prior、筹码双通道静态底分 s_q_base、
     微观盘口/封成比、机构调研、雪球盘前舆情、龙虎榜游资排雷，落盘缓存。
  3. /opt/homebrew/bin/python3.13 scripts/fast_1to2_today.py --premarket
     09:00 / 09:15 前秒读缓存，输出今日题材热度 Top 10 与过门槛候选股盘前预评分排行及 09:25 过线竞价条件。
  4. /opt/homebrew/bin/python3.13 scripts/fast_1to2_today.py [--mock-open '002748=0.045']
     09:25:03 及盘中极速模式（< 1.0s），秒读缓存 + 拉腾讯实时竞价/盘口，输出最终总分与点火触发买价 trig_p。

⛔ 铁律保证：
1. ⛔ 绝对严禁 import yfinance 或调用 yf 查询 A 股（D12 铁律）。
2. ⛔ 所有 SQLite 数据库必须使用 file:...?mode=ro (uri=True) 严格只读模式。
3. ⛔ 严禁触碰 portfolio_state.json 或执行任何模拟盘/实盘交易。
"""

import os
import sys
import re
import json
import time
import uuid
import bisect
import sqlite3
import datetime
import argparse
import threading
import subprocess
import urllib.request
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
import s44_rules_engine as _s44_eng
from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT_DIR = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{ROOT_DIR}/sim-portfolio"
ND_DIR = f"{ROOT_DIR}/news-dashboard"
CLEAN_DIR = f"{SIM_DIR}/backtest/2026-11-11-1to2-clean"

if CLEAN_DIR not in sys.path:
    sys.path.insert(0, CLEAN_DIR)

from clean_wf_1to2_v14_ironclad_master import (
    load_full_prices,
    NON_THEME,
    MA_PAT,
    TECH_PAT_TIMELESS,
    EARN_PAT,
    HARD_NOTICE_PAT,
    MA_NOTICE_PAT,
    EARN_NOTICE_PAT,
    BAD_NOTICE_PAT,
    NEG_NOTICE_PAT,
    split_terms,
    norm_term,
    A_DAILY_PATH,
    A_DELISTED_PATH,
    KPL_MERGED_PATH,
    KPL_5Y_PATH,
    PIT_NOTICES_DB,
)
from exp1_fake_theme_purifier import (
    EVENT_BASKET_PLATES,
    BROAD_INDUSTRY_PLATES,
)

# 证监会二级行业映射与纯外行定义 (优先 csrc_industry_pit_clean.csv，兼容 csrc_industry_l2.csv 兜底)
CSRC_PIT_PATH = f"{SIM_DIR}/data/csrc_industry_pit_clean.csv"
CSRC_INDUSTRY_PATH = f"{SIM_DIR}/data/csrc_industry_l2.csv"
CSRC_INDUSTRY_BACKUP = f"{SIM_DIR}/backtest/2026-10-15-review2022/industry.csv"
CSRC_PURE_OUTSIDER = {
    "A01","A02","A03","A04","A05", # 农林牧渔
    "D44","D45","D46",             # 电力燃气水务
    "E47","E48","E49","E50",       # 建筑装修
    "F51","F52",                   # 批发零售
    "G53","G54","G55","G56","G58","G59", # 交运仓储邮政
    "H61","H62",                   # 住宿餐饮
    "K70",                         # 房地产业
    "L72","N77","N78",             # 商务服务与公共设施
    "C13","C14","C15","C17","C18","C19","C20","C21","C22" # 食品纺织造纸家具轻工
}
SURF_YZ_PURE = re.compile(
    r"(?:上塘路|财通.*杭州上塘|佛山|绿景路|苏南|消闲派|国泰(?:君安|海通).*宜昌|开源.*西安西大街)"
)

def load_csrc_ind_map(target_dt: str = "") -> dict:
    ind_map = {}
    if os.path.exists(CSRC_PIT_PATH):
        try:
            df_pit = pd.read_csv(CSRC_PIT_PATH, dtype=str).fillna("")
            col_code = "sec_code" if "sec_code" in df_pit.columns else "code"
            df_pit["c6"] = df_pit[col_code].astype(str).str[-6:].str.zfill(6)
            lookup = defaultdict(list)
            for r in df_pit[["c6", "start_date", "end_date", "industry"]].itertuples(index=False):
                sd_s = str(r.start_date)[:10]
                ed_s = str(r.end_date)[:10]
                if target_dt and sd_s and sd_s > target_dt:
                    continue
                lookup[r.c6].append((sd_s, ed_s, str(r.industry)))
            for c6_k, ivs in lookup.items():
                ivs.sort(key=lambda x: (x[0], x[1]))
                chosen = ivs[-1][2]
                if target_dt:
                    for s_d, e_d, ind_v in ivs:
                        if s_d <= target_dt <= e_d:
                            chosen = ind_v
                ind_map[c6_k] = chosen
        except Exception as e:
            sys.stderr.write(f"[WARN] 读取 PIT 证监会行业文件 ({CSRC_PIT_PATH}) 异常: {e}\n")

    for p in [CSRC_INDUSTRY_PATH, CSRC_INDUSTRY_BACKUP]:
        if not os.path.exists(p):
            continue
        try:
            df_ind = pd.read_csv(p, dtype=str).fillna("")
            col_code = "sec_code" if "sec_code" in df_ind.columns else "code"
            df_ind["c6"] = df_ind[col_code].astype(str).str[-6:].str.zfill(6)
            for c6_k, ind_v in zip(df_ind["c6"], df_ind["industry"]):
                if c6_k not in ind_map:
                    ind_map[c6_k] = str(ind_v)
            if ind_map:
                return ind_map
        except Exception as e:
            sys.stderr.write(f"[WARN] 读取证监会行业文件 ({p}) 异常: {e}\n")
    if not ind_map:
        sys.stderr.write(f"[WARN] 未找到有效的证监会行业映射文件 (尝试了 {CSRC_PIT_PATH}, {CSRC_INDUSTRY_PATH}, {CSRC_INDUSTRY_BACKUP})\n")
    return ind_map

# 路径常量
KPL_V2_PATH = f"{ND_DIR}/output/kpl_plates_v2.jsonl"
VOCAB_PATH = f"{ND_DIR}/output/astock_concept_vocab.json"
CONCEPTS_PATH = f"{ND_DIR}/output/astock_concepts.json"
COMMUNITY_PATH = f"{ND_DIR}/output/astock_community.json"
NOTICES_DB_PATH = f"{SIM_DIR}/backtest/2026-08-24-daban/notices.db"
NOTICES_DB_ALT_PATH = f"{SIM_DIR}/data/notices.db"
PIT_NOTICES_DB_PATH = f"{SIM_DIR}/data/cninfo_notices_5y_pit.db"
MICRO_TAPE_DB_PATH = f"{SIM_DIR}/data/zt_micro_tape_5y_pit.db"
IR_QA_DB_PATH = f"{SIM_DIR}/backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db"
IR_QA_DB_ALT_PATH = f"{SIM_DIR}/data/cninfo_ir_qa_5y_pit.db"
XUEQIU_DB_PATH = f"{SIM_DIR}/data/xueqiu_guba_5y_pit.db"
COMM_DB_PATH = f"{SIM_DIR}/data/astock_community_5y_pit.db"
LHB_BUY_PATH = f"{SIM_DIR}/backtest/2026-10-20-lhasa/lhb_buy.parquet"
CACHE_PATH = f"{SIM_DIR}/data/1to2_premarket_cache.json"
SYNC_NOTICES_SCRIPT = f"{SIM_DIR}/scripts/sync_notices_db.py"


def _fetch_tencent_batch(q_list: list) -> dict:
    url = "http://qt.gtimg.cn/q=" + ",".join(q_list)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
    with _NO_PROXY_OPENER.open(req, timeout=8) as resp:
        txt = resp.read().decode("gbk", errors="ignore")
    out = {}
    for ln in txt.strip().splitlines():
        if '="' not in ln:
            continue
        k, v = ln.split('="', 1)
        p = v.strip('";').split("~")
        if len(p) > 35:
            code = k[-6:]
            c_price = float(p[3] or 0)
            op = float(p[5] or 0) or float(p[9] or 0) or c_price
            hp = float(p[33] or 0) or c_price
            lp = float(p[34] or 0) or c_price
            amt = float(p[37] or 0) * 10000.0
            dt8 = str(p[30]).strip()[:8] if len(p) > 30 else ""
            q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
            out[code] = {
                "name": p[1],
                "close": c_price,
                "open": op,
                "high": hp,
                "low": lp,
                "volume": float(p[6] or 0) * 100.0,
                "amount": amt,
                "pre_c": float(p[4] or 0),
                "q_dt": q_dt,
            }
    return out


def _compute_daily_mkt_maps(df: pd.DataFrame) -> tuple[list, dict, dict, dict, dict]:
    all_dts = sorted(df["dt_str"].unique())
    dg = df.groupby("dt_str")
    zt_cnt_map = dg["is_zt"].sum().to_dict()
    dt_cnt_map = dg["is_dt"].sum().to_dict()
    d1_1to2_sub = df[df["is_1to2_day"]]
    dg_1to2 = d1_1to2_sub.groupby("dt_str")
    cnt_1to2_map = dg_1to2["is_zt"].count().to_dict()
    touch_1to2_map = dg_1to2["touch_zt"].sum().to_dict()
    seal_1to2_map = dg_1to2["is_zt"].sum().to_dict()

    seal_rate_map, promo_ma5_map = {}, {}
    promo_list = []
    for dt in all_dts:
        tc = touch_1to2_map.get(dt, 0)
        sc = seal_1to2_map.get(dt, 0)
        cc = cnt_1to2_map.get(dt, 0)
        seal_rate_map[dt] = float(sc / tc) if tc > 0 else 0.55
        promo_list.append(float(sc / cc) if cc > 0 else 0.20)
        promo_ma5_map[dt] = float(np.mean(promo_list[-5:]))
    return all_dts, zt_cnt_map, dt_cnt_map, seal_rate_map, promo_ma5_map


def _recompute_adjf_technicals(df: pd.DataFrame) -> pd.DataFrame:
    """全量重算基于 adjf.shift(1)/adjf 复权前收的 pre_c 及下游日内技术特征（含除权日对齐）。"""
    df.sort_values(["c6", "dt_str"], inplace=True)
    df.drop_duplicates(subset=["c6", "dt_str"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["adjf"] = np.where((df["close"] > 0) & df["adj_close"].notna() & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    g = df.groupby("c6")
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    df["pct"] = df["close"] / df["pre_c"] - 1.0
    df["o_pct"] = df["open"] / df["pre_c"] - 1.0
    df["h_pct"] = df["high"] / df["pre_c"] - 1.0
    df["l_pct"] = df["low"] / df["pre_c"] - 1.0
    df["mcap"] = df["close"] * df["oshare"] / 1e8
    df["to"] = df["turn"] * 100.0

    df["zt_price"] = np.floor(df["pre_c"] * 1.10 * 100.0 + 0.5) / 100.0
    df["dt_price"] = np.floor(df["pre_c"] * 0.90 * 100.0 + 0.5) / 100.0
    df["is_zt"] = (df["close"] >= df["zt_price"] - 0.01) & (df["pct"] >= 0.095) & (df["pre_c"] > 0)
    df["is_dt"] = (df["close"] <= df["dt_price"] + 0.01) & (df["pct"] <= -0.095) & (df["pre_c"] > 0)
    df["touch_zt"] = ((df["high"] >= df["zt_price"] - 0.01) | (df["h_pct"] >= 0.098)) & (df["pre_c"] > 0)
    df["is_yizi"] = df["is_zt"] & (df["open"] >= df["zt_price"] - 0.01) & (df["low"] >= df["zt_price"] - 0.01)
    df["is_yizi_dt"] = df["is_dt"] & (df["open"] <= df["dt_price"] + 0.01) & (df["high"] <= df["dt_price"] + 0.01)

    df["prev_zt"] = g["is_zt"].shift(1).fillna(False)
    df["prev2_zt"] = g["is_zt"].shift(2).fillna(False)
    df["is_2b_plus"] = df["is_zt"] & df["prev_zt"]
    df["is_1to2_day"] = df["prev_zt"] & (~df["prev2_zt"])
    df["is_first_board"] = df["is_zt"] & (~df["prev_zt"])

    df["_ac"] = df["close"] * df["adjf"]
    df["_ao"] = df["open"] * df["adjf"]
    df["_ah"] = df["high"] * df["adjf"]
    df["_al"] = df["low"] * df["adjf"]
    g = df.groupby("c6")
    df["_ac_d0"] = g["_ac"].shift(1)
    df["f_d0_close"] = g["close"].shift(1)
    df["f_d0_pct"] = g["pct"].shift(1)
    df["f_ret_pre5"] = df["_ac_d0"] / (g["_ac"].shift(6) + 1e-9) - 1.0
    df["f_ret_pre10"] = df["_ac_d0"] / (g["_ac"].shift(11) + 1e-9) - 1.0
    df["f_max20_d0"] = g["_ah"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).max())
    df["f_max60_d0"] = g["_ah"].transform(lambda s: s.shift(1).rolling(60, min_periods=20).max())
    df["f_min20_d0"] = g["_al"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).min())
    df["f_dd20_d0"] = df["_ac_d0"] / (df["f_max20_d0"] + 1e-9)
    df["f_dd20_hl_d0"] = df["_ac_d0"] / (df["f_max20_d0"] + 1e-9) - 1.0
    df["f_dd60_d0"] = df["_ac_d0"] / (df["f_max60_d0"] + 1e-9)
    df["f_pos20_d0"] = (df["_ac_d0"] - df["f_min20_d0"]) / (df["f_max20_d0"] - df["f_min20_d0"] + 1e-9)
    df["f_vol_ma5_d0"] = g["amount"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    df["f_d1_vol_ratio"] = df["amount"] / (df["f_vol_ma5_d0"] + 1e-6)
    df["zt_int"] = df["is_zt"].astype(int)
    df["f_zt_cnt_pre20"] = g["zt_int"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).sum())
    df["f_break60"] = (df["_ac"] >= df["f_max60_d0"] - 0.01 * df["adjf"]).astype(int)

    df["d1_dip"] = (df["low"] - df["pre_c"]) / (df["pre_c"] + 1e-6)
    df["d1_entity"] = (df["close"] - df["open"]) / (df["pre_c"] + 1e-6)
    vol_ma5 = g["amount"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    df["d1_vol_ratio"] = df["amount"] / (vol_ma5 + 1e-6)
    df["d1_seal_tightness"] = (
        (df["close"] == df["high"]).astype(int) * 30.0
        + np.clip(df["d1_dip"] * 100.0, -10.0, 10.0) * 1.5
        + np.clip(df["d1_entity"] * 100.0, 0.0, 10.0) * 2.0
        - np.where(df["d1_vol_ratio"] > 4.0, 15.0, 0.0)
    )

    df["d2_dt"] = g["dt_str"].shift(-1)
    df["d2_open"] = g["open"].shift(-1)
    df["d2_o_pct"] = g["o_pct"].shift(-1)
    df["d2_is_zt"] = g["is_zt"].shift(-1).fillna(False)
    df["d2_is_yizi"] = g["is_yizi"].shift(-1).fillna(False)
    return df


def _patch_today_daily_if_needed(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """若 15:05 后 parquet 未含今日收盘日线，并发拉取腾讯实时收盘快照无缝补齐"""
    now = datetime.datetime.now()
    if not is_cn_trading_day(now.date()):
        return df, False
    if now.hour < 15 or (now.hour == 15 and now.minute < 5):
        return df, False

    today_str = now.strftime("%Y-%m-%d")
    max_d = str(df["dt_str"].max())[:10]
    if max_d == today_str:
        return df, False

    print(f"[patch] 检测到今日 {today_str} 已收盘但 parquet 最新为 {max_d}，并发拉取腾讯实时收盘快照补齐今日日线...", flush=True)
    all_tickers = df["ticker"].unique().tolist()
    q_codes = [("sh" + t[:6] if t.startswith("6") else "sz" + t[:6]) for t in all_tickers]
    batch_size = 80
    batches = [q_codes[i:i + batch_size] for i in range(0, len(q_codes), batch_size)]

    live_map = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_tencent_batch, b) for b in batches]
        for f in as_completed(futs):
            try:
                res = f.result()
                live_map.update(res)
            except Exception as e:
                sys.stderr.write(f"[WARN] 并发拉取腾讯实时收盘快照批次异常: {e}\n")

    last_bars = df[df["dt_str"] == max_d].copy()
    today_rows = []
    today_ts = pd.Timestamp(today_str)
    for r in last_bars.to_dict("records"):
        c6 = r["ticker"][:6]
        lv = live_map.get(c6)
        if not lv or lv["close"] <= 0:
            continue
        if lv.get("q_dt") and lv.get("q_dt") != today_str:
            continue
        c_price = lv["close"]
        amt = lv["amount"]
        oshare = float(r["oshare"])
        turn = (amt / (c_price * oshare)) if (c_price > 0 and oshare > 0) else 0.0
        today_rows.append({
            "date": today_ts,
            "ticker": r["ticker"],
            "open": lv["open"],
            "high": lv["high"],
            "low": lv["low"],
            "close": c_price,
            "adj_close": c_price,
            "volume": float(r["volume"]),
            "amount": amt,
            "turn": turn,
            "oshare": oshare,
            "c6": c6,
            "dt_str": today_str,
        })

    if not today_rows:
        print("  ⚠️ 腾讯快照未拉取到今日有效收盘，沿用历史日线。")
        return df, False

    td_df = pd.DataFrame(today_rows)
    df = pd.concat([df, td_df], ignore_index=True)
    df = _recompute_adjf_technicals(df)

    print(f"  ✅ 成功补齐今日 {today_str} 全市场日线 {len(today_rows)} 只，基准日无缝前移至今日收盘！", flush=True)
    return df, True


def _fetch_ths_limit_up_pool(latest_dt: str) -> list:
    """只读拉取指定交易日同花顺全量涨停池，供盘后 KPL 缺失及封成比内存兜底。"""
    d1_ymd = latest_dt.replace("-", "")
    url = (
        "https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool?page=1&limit=200&"
        "field=199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,9004&"
        f"filter=HS,GEM2STAR&order_field=330324&order_type=0&date={d1_ymd}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
    try:
        with _NO_PROXY_OPENER.open(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
        d = json.loads(raw)
        return d.get("data", {}).get("info", []) or []
    except Exception as e:
        print(f"[fallback] 拉取同花顺涨停池异常: {e}")
        return []


def _fetch_today_plates_fallback(latest_dt: str, ths_info: list = None) -> list:
    """若 KPL 尚未生成今日题材，从同花顺全量涨停池实时合成标准板块结构"""
    info_list = ths_info if ths_info is not None else _fetch_ths_limit_up_pool(latest_dt)

    norm_rules = [
        (re.compile(r'(人形机器人|机器人|具身智能|灵巧手)'), '机器人概念'),
        (re.compile(r'(商业航天|卫星|航天|太空)'), '商业航天'),
        (re.compile(r'(AI漫剧|AI短剧|短剧|短剧出海|短剧互动)'), '短剧游戏'),
        (re.compile(r'(AI眼镜|端侧AI|AI应用|AI营销|人工智能|大模型)'), '人工智能'),
        (re.compile(r'(PCB|覆铜板|高频高速)'), 'PCB概念'),
        (re.compile(r'(光伏|TOPCon|HJT|钙钛矿)'), '光伏'),
        (re.compile(r'(低空经济|eVTOL|无人机|飞行汽车)'), '低空经济'),
        (re.compile(r'(重组|控制权变更|股权转让|资产注入|收购)'), '并购重组'),
        (re.compile(r'(芯片|半导体|光刻|存储芯片|先进封装)'), '芯片'),
        (re.compile(r'(算力|CPO|液冷|光模块)'), '算力'),
        (re.compile(r'(消费电子|智能穿戴|苹果概念)'), '消费电子'),
        (re.compile(r'(汽车零部件|电子皮肤|汽车电子|减速器)'), '汽车零部件'),
        (re.compile(r'(锂电|固态电池|动力电池|钠电池)'), '锂电池'),
        (re.compile(r'(天然气|燃气|油气)'), '天然气'),
        (re.compile(r'(煤炭|焦煤)'), '煤炭'),
        (re.compile(r'(农业|种植|粮食|种业)'), '农业'),
    ]

    plate_dict = defaultdict(list)
    for item in info_list:
        c6 = str(item.get('code', '')).strip()[:6]
        name = str(item.get('name', '')).strip()
        r_type = str(item.get('reason_type', '')).strip()
        if not c6 or not name:
            continue
        assigned = False
        for pat, norm_name in norm_rules:
            if pat.search(r_type) or pat.search(name):
                plate_dict[norm_name].append([c6, name, norm_name, r_type])
                assigned = True
                break
        if not assigned:
            parts = [p.strip() for p in re.split(r'[+、,，/]', r_type) if p.strip()]
            first_p = parts[0] if parts else '其他'
            if first_p in NON_THEME or '增长' in first_p or '扭亏' in first_p:
                first_p = parts[1] if len(parts) > 1 else '其他'
            plate_dict[first_p].append([c6, name, first_p, r_type])

    out_plates = [{'plate': k, 'stocks': v} for k, v in plate_dict.items()]
    out_plates.sort(key=lambda x: len(x['stocks']), reverse=True)
    return out_plates


def build_8y_purified_theme_metadata_complete(df: pd.DataFrame, latest_dt: str, ths_info: list | None = None) -> tuple[dict, dict, list, bool]:
    """
    8年动态题材与破冰新词历史元数据构建：
    合并 KPL 9年全量库 (<2021) + 5年全量库 (>=2021) + 近期增量 V2 + 当日同花顺 fallback。
    严格执行现行定版算法与三层假题材净化（TECH_PAT_TIMELESS）。
    """
    t0 = time.time()
    kpl_days_map = {}

    if os.path.exists(KPL_MERGED_PATH):
        with open(KPL_MERGED_PATH, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        d = json.loads(ln)
                        dt = d.get("date", "")
                        if dt:
                            kpl_days_map[dt] = d
                    except Exception as e:
                        sys.stderr.write(f"[WARN] KPL_MERGED_PATH 行解析异常: {e}\n")
    else:
        sys.stderr.write(f"[WARN] KPL_MERGED_PATH 不存在: {KPL_MERGED_PATH}\n")

    if os.path.exists(KPL_5Y_PATH):
        with open(KPL_5Y_PATH, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        d = json.loads(ln)
                        dt = d.get("date", "")
                        if dt >= "2021-01-01":
                            kpl_days_map[dt] = d
                    except Exception as e:
                        sys.stderr.write(f"[WARN] KPL_5Y_PATH 行解析异常: {e}\n")
    else:
        sys.stderr.write(f"[WARN] KPL_5Y_PATH 不存在: {KPL_5Y_PATH}\n")

    if os.path.exists(KPL_V2_PATH):
        with open(KPL_V2_PATH, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        d = json.loads(ln)
                        dt = d.get("date", "")
                        if dt:
                            if dt not in kpl_days_map or len(d.get("plates", [])) >= len(kpl_days_map[dt].get("plates", [])):
                                kpl_days_map[dt] = d
                    except Exception as e:
                        sys.stderr.write(f"[WARN] KPL_V2_PATH 行解析异常: {e}\n")

    # [工程硬锁] 若今日开盘啦官方题材尚未落地，直接阻断正式缓存写入，彻底废除非标同花顺拼凑覆盖！
    used_ths_plate_fallback = False
    if latest_dt not in kpl_days_map or len(kpl_days_map[latest_dt].get("plates", [])) == 0:
        raise RuntimeError(f"[工程真源硬锁] 今日 {latest_dt} 开盘啦官方涨停题材尚未落地入库，拒绝用非标临时数据写入 1to2_premarket_cache.json！请于 18:25 自动同步落地后再出表。")

    kpl_days = [kpl_days_map[k] for k in sorted(kpl_days_map.keys())]
    kpl_dt_set = {d["date"] for d in kpl_days}

    sub_df_kpl = df[df["dt_str"].isin(kpl_dt_set)][["dt_str", "c6", "is_zt", "touch_zt", "is_yizi", "pct", "mcap", "is_2b_plus"]]
    day_stock_map = {
        (r.dt_str, r.c6): (r.is_zt, r.touch_zt, r.is_yizi, r.pct, r.mcap, r.is_2b_plus)
        for r in sub_df_kpl.itertuples(index=False)
    }

    elo = defaultdict(lambda: 100.0)
    sub_elo = defaultdict(lambda: 100.0)
    plate_recent_zts = defaultdict(list)
    plate_last_idx, sub_last_idx = {}, {}
    prev_plate_stocks, prev_sub_stocks = {}, {}
    term_seen_days = Counter()
    term_first_dt, term_last_idx = {}, {}
    pioneer_word_history = defaultdict(set)
    stock_theme_meta = {}
    theme_board_latest = []

    for day_idx, d_entry in enumerate(kpl_days):
        dt = d_entry["date"]
        cutoff_15d = (datetime.date.fromisoformat(dt) - datetime.timedelta(days=15)).isoformat()
        plates = d_entry.get("plates", [])

        # 主板块 Elo 更新
        for pname, c6_list in prev_plate_stocks.items():
            touches, seals, rets = 0, 0, []
            for c6 in c6_list:
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    rets.append(st[3]); touches += int(st[1]); seals += int(st[0])
            if touches >= 2 and (seals / touches) < 0.50:
                elo[pname] -= 12.0 * ((touches - seals) / touches)
            elif rets and np.mean(rets) < -0.025:
                elo[pname] -= 10.0
            elif seals >= 2 and (seals / max(touches, 1)) >= 0.70:
                elo[pname] += min(10.0, 5.0 + seals * 1.2)
            elif rets and np.mean(rets) > 0.025:
                elo[pname] += 6.0

        # 细分分支 sub_elo 更新
        for sname, c6_list in prev_sub_stocks.items():
            touches, seals, rets = 0, 0, []
            for c6 in c6_list:
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    rets.append(st[3]); touches += int(st[1]); seals += int(st[0])
            if touches >= 2 and (seals / touches) < 0.50:
                sub_elo[sname] -= 10.0 * ((touches - seals) / touches)
            elif rets and np.mean(rets) < -0.025:
                sub_elo[sname] -= 8.0
            elif seals >= 1 and (seals / max(touches, 1)) >= 0.70:
                sub_elo[sname] += min(9.0, 4.0 + seals * 1.5)
            elif rets and np.mean(rets) > 0.025:
                sub_elo[sname] += 5.0

        for p_k in list(elo.keys()):
            if day_idx - plate_last_idx.get(p_k, day_idx) > 3:
                elo[p_k] = 100.0 + (elo[p_k] - 100.0) * 0.85
        for s_k in list(sub_elo.keys()):
            if day_idx - sub_last_idx.get(s_k, day_idx) > 3:
                sub_elo[s_k] = 100.0 + (sub_elo[s_k] - 100.0) * 0.85

        new_prev_p, new_prev_sub = {}, defaultdict(list)
        plate_scores, plate_meta = {}, {}
        day_terms_to_commit = {}

        for p in plates:
            pname = p.get("plate", "")
            if pname in NON_THEME:
                continue
            stocks = p.get("stocks", [])
            sz = len(stocks)
            if sz == 0:
                continue

            c6_list = []
            n_ma = n_tech_t = n_earn = n_big = n_yizi = n_new = 0
            spark_b = 0.0
            n_2b_lead_cnt = 0

            sub_counts = Counter()
            for s in stocks:
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                if r_sh and r_sh not in NON_THEME:
                    sub_counts[r_sh] += 1

            for s in stocks:
                c6 = str(s[0]).strip()[:6].zfill(6)
                c6_list.append(c6)
                st_info = day_stock_map.get((dt, c6))
                if st_info is not None and st_info[5]:
                    n_2b_lead_cnt += 1
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                r_lg = str(s[3]).strip() if len(s) > 3 else ""
                if r_sh and r_sh not in NON_THEME:
                    new_prev_sub[r_sh].append(c6)
                    sub_last_idx[r_sh] = day_idx
                txt = f"{pname} {r_sh} {r_lg}"
                if MA_PAT.search(txt): n_ma += 1
                if TECH_PAT_TIMELESS.search(txt): n_tech_t += 1
                if EARN_PAT.search(txt): n_earn += 1

                for m in re.finditer(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}(?:技术|材料|产品|装备|芯片|器件|电池|系统|模块|平台|光模块|算法|模型|协议)", txt):
                    w = norm_term(m.group(0))
                    if len(w) >= 3 and w not in NON_THEME:
                        pioneer_word_history[w].add(dt)

                for t in (split_terms(pname) | split_terms(r_sh)):
                    prev_cnt = term_seen_days[t]
                    prev_idx = term_last_idx.get(t, -9999)
                    f_dt = term_first_dt.get(t, dt)
                    if prev_cnt == 0 or f_dt >= cutoff_15d:
                        n_new += 1
                    elif 5 <= (day_idx - prev_idx) <= 45 and prev_cnt <= 5:
                        spark_b = max(spark_b, 6.0)
                    day_terms_to_commit[t] = dt
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    if st[4] >= 150.0: n_big += 1
                    if st[2]: n_yizi += 1

            new_prev_p[pname] = c6_list
            plate_last_idx[pname] = day_idx

            past_climax_3_8 = any(
                z_cnt >= 5 for p_idx, z_cnt in plate_recent_zts[pname]
                if (day_idx - 8 <= p_idx <= day_idx - 3)
            )
            is_dying_pulse = bool(past_climax_3_8 and (n_2b_lead_cnt == 0))

            r5_zts = sum(cnt for idx_p, cnt in plate_recent_zts[pname] if day_idx - idx_p <= 5)
            plate_recent_zts[pname].append((day_idx, sz))
            sc_base = (
                elo[pname] + min(sz, 15) * 1.8 + min(r5_zts, 30) * 0.35
                + (8.0 if n_ma > 0 else 0.0) + (5.0 if n_new > 0 else 0.0)
                + spark_b + min(n_yizi * 4.0, 8.0) - (n_earn / sz) * 12.0 - (n_big / sz) * 10.0
            )
            sc_clean = sc_base + (6.0 if (TECH_PAT_TIMELESS.search(pname) or n_tech_t >= max(1, sz // 2)) else 0.0)
            plate_meta[pname] = (
                sc_clean, elo[pname], sz, n_yizi, n_new > 0, spark_b,
                n_tech_t, stocks, n_2b_lead_cnt > 0, is_dying_pulse, sub_counts
            )

        ranked_c = sorted(plate_meta.keys(), key=lambda k: plate_meta[k][0], reverse=True)
        rk_map_c = {k: i + 1 for i, k in enumerate(ranked_c)}
        top2_sc_c = plate_meta[ranked_c[1]][0] if len(ranked_c) >= 2 else 100.0

        # 当天若为最新交易日，固化板块看板
        if dt == latest_dt or day_idx == len(kpl_days) - 1:
            theme_board_latest = []
            for pname in ranked_c:
                sc_c, p_elo, sz, n_yz, has_new, spk, ntt, stocks, has_2b_lead, is_dying_p, sub_cnts = plate_meta[pname]
                rk_c = rk_map_c[pname]
                gap_c = (sc_c - top2_sc_c) if rk_c == 1 else 0.0
                theme_board_latest.append({
                    "plate": pname,
                    "score": round(float(sc_c), 2),
                    "elo": round(float(p_elo), 2),
                    "elo_rk": rk_c,
                    "score_gap_vs_top2": round(float(gap_c), 2),
                    "sz": int(sz),
                    "n_yizi": int(n_yz),
                    "has_new_term": bool(has_new),
                    "spark_bonus": float(spk),
                    "has_2b_lead": bool(has_2b_lead),
                    "is_event_basket": bool(pname in EVENT_BASKET_PLATES),
                    "is_broad_ind": bool(pname in BROAD_INDUSTRY_PLATES),
                    "is_dying_pulse": bool(is_dying_p),
                    "sub_counts": dict(sub_cnts),
                    "stocks": [str(s[1]).strip() for s in stocks[:8]],
                })

        for pname, m in plate_meta.items():
            sc_c, p_elo, sz, n_yz, has_new, spk, ntt, stocks, has_2b_lead, is_dying_p, sub_counts = m
            rk_c = rk_map_c[pname]
            gap_c = (sc_c - top2_sc_c) if rk_c == 1 else 0.0
            is_event_basket = bool(pname in EVENT_BASKET_PLATES)
            is_broad_ind = bool(pname in BROAD_INDUSTRY_PLATES)

            for s in stocks:
                c6 = str(s[0]).strip()[:6].zfill(6)
                sname = str(s[1]).strip() if len(s) > 1 else ""
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                r_lg = str(s[3]).strip() if len(s) > 3 else ""
                txt = f"{pname} {r_sh} {r_lg}"
                own_new = any((term_seen_days[t] == 0 or term_first_dt.get(t, dt) >= cutoff_15d) for t in split_terms(r_sh + "+" + r_lg))
                s_elo = sub_elo[r_sh] if (r_sh and r_sh not in NON_THEME) else p_elo
                sub_cnt = sub_counts.get(r_sh, 1)

                cur = stock_theme_meta.get((dt, c6))
                if cur is None or sc_c > cur["t_score_c"]:
                    stock_theme_meta[(dt, c6)] = {
                        "name": sname, "plate": pname, "r_short": r_sh or pname,
                        "rk_c": rk_c, "t_score_c": sc_c, "gap_c": gap_c,
                        "p_elo": p_elo, "s_elo": s_elo, "p_sz": sz, "n_yizi": n_yz,
                        "has_new": has_new, "own_new": own_new, "spark": spk, "has_2b_lead": has_2b_lead,
                        "is_ma": bool(MA_PAT.search(txt)),
                        "is_tech_c": bool(TECH_PAT_TIMELESS.search(txt)),
                        "is_earn": bool(EARN_PAT.search(txt)),
                        "is_event_basket": is_event_basket,
                        "is_broad_ind": is_broad_ind,
                        "sub_cluster_cnt": sub_cnt,
                        "is_dying_pulse": is_dying_p,
                    }

        for t, dt_v in day_terms_to_commit.items():
            term_seen_days[t] += 1
            if t not in term_first_dt: term_first_dt[t] = dt_v
            term_last_idx[t] = day_idx
        prev_plate_stocks = new_prev_p
        prev_sub_stocks = new_prev_sub

    print(f"[Purified Metadata] 8年动态题材与破冰词构建完成: {len(stock_theme_meta):,} 条记录, 耗时 {time.time()-t0:.2f}s")
    return stock_theme_meta, pioneer_word_history, theme_board_latest, used_ths_plate_fallback



REG_20_PAT = re.compile(r"(?:监管工作函|监管函|关注函|重点监控|停牌核查|严重异常波动)")
REG_20_EXC = re.compile(r"(?:回复|回函|延期|核查意见|复牌|募集资金|监事|独立董事|保荐)")
TOX_20_PAT = re.compile(r"(?:减持计划|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|业绩预亏|预亏)")
ST_ON_20_PAT = re.compile(r"(?:^(?:\*?ST|S\*?ST)|(?:股票交易|股票)(?:被)?实施(?:退市|其他)风险警示|进入退市整理期|作出.*终止上市)")
ST_EXC_20_PAT = re.compile(r"(?:可能被实施|不实施|未实施|免于实施|申请撤销|撤销.*风险警示)")
ST_REV_20_PAT = re.compile(r"(?:撤销(?:退市|其他)风险警示|股票交易撤销.*风险警示)")


def _build_fb20_cln_pool(latest_dt: str, next_dt: str, patched_today: bool, ths_name_map: dict) -> dict:
    """严格对齐 mod_common.py build_fb20_cln_dates_pit：识别昨日 20cm 清洁首板池及 mkt20_zt_cnt (<16 生效)。"""
    import glob as _glob
    from datetime import datetime as _dt_cls, timedelta as _td_cls

    d1_obj = _dt_cls.strptime(latest_dt, "%Y-%m-%d").date()
    cut_cal = (d1_obj - _td_cls(days=50)).isoformat()
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
    flt = (ds.field("date") >= pd.Timestamp(cut_cal)) & (ds.field("date") <= pd.Timestamp(latest_dt))
    df20 = ds.dataset(A_DAILY_PATH, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    df20["c6"] = df20["ticker"].astype(str).str[:6]
    df20["dt_str"] = pd.to_datetime(df20["date"]).dt.strftime("%Y-%m-%d")
    df20 = df20[df20["ticker"].str.endswith((".SH", ".SZ")) & df20["c6"].str.startswith(("30", "688", "689")) & (df20["close"] > 0) & (df20["adj_close"] > 0)].copy()
    df20.sort_values(["c6", "dt_str"], inplace=True)
    df20.drop_duplicates(["c6", "dt_str"], keep="first", inplace=True)

    if patched_today and not df20.empty and df20["dt_str"].max() < latest_dt:
        max_20 = df20["dt_str"].max()
        last_20 = df20[df20["dt_str"] == max_20]
        q_codes20 = [("sh" + c if c.startswith("6") else "sz" + c) for c in last_20["c6"].tolist()]
        batches20 = [q_codes20[i:i + 80] for i in range(0, len(q_codes20), 80)]
        lv20 = {}
        with ThreadPoolExecutor(max_workers=4) as ex20:
            for f in as_completed([ex20.submit(_fetch_tencent_batch, b) for b in batches20]):
                try:
                    lv20.update(f.result())
                except Exception as _ef20:
                    sys.stderr.write(f"[WARN] 1to2 fb20 tencent batch failed: {_ef20}\n")
        p_rows = []
        for r_20 in last_20.itertuples(index=False):
            q_v = lv20.get(r_20.c6)
            if q_v and q_v.get("q_dt") == latest_dt and q_v.get("close", 0) > 0 and q_v.get("open", 0) > 0:
                p_rows.append({
                    "date": pd.Timestamp(latest_dt), "ticker": r_20.ticker,
                    "open": q_v["open"], "high": q_v["high"], "low": q_v["low"],
                    "close": q_v["close"], "adj_close": q_v["close"],
                    "volume": max(1.0, float(q_v.get("volume") or 1.0)),
                    "amount": q_v["amount"], "c6": r_20.c6, "dt_str": latest_dt,
                })
        if p_rows:
            df20 = pd.concat([df20, pd.DataFrame(p_rows)], ignore_index=True)
            df20.sort_values(["c6", "dt_str"], inplace=True)
            df20.drop_duplicates(["c6", "dt_str"], keep="last", inplace=True)

    df20.reset_index(drop=True, inplace=True)
    hist_age = {}
    try:
        t_age = ds.dataset(A_DAILY_PATH, format="parquet").scanner(
            columns=["ticker"], filter=ds.field("date") <= pd.Timestamp(latest_dt)
        ).to_table().to_pandas()
        t_age["c6"] = t_age["ticker"].astype(str).str[:6]
        t_age = t_age[t_age["c6"].str.startswith(("30", "688", "689"))]
        hist_age = t_age.groupby("c6").size().to_dict()
        if patched_today:
            for ck in hist_age:
                hist_age[ck] += 1
    except Exception as _epa:
        sys.stderr.write(f"[WARN] 1to2 fb20 live close patch failed: {_epa}\n")

    g20 = df20.groupby("c6", sort=False)
    sc20 = df20["adj_close"] / df20["close"]
    df20["ao"] = df20["open"] * sc20
    df20["ac"] = df20["adj_close"]
    df20["prev_ac"] = g20["ac"].shift(1)
    df20["ret"] = df20["ac"] / df20["prev_ac"] - 1.0
    df20["o_pct"] = df20["ao"] / df20["prev_ac"] - 1.0
    df20["abn_ret"] = df20["ret"].abs() > 0.22
    df20["list_age"] = df20["c6"].map(lambda c: hist_age.get(c, 999))
    df20["tradable"] = (df20["volume"] > 0) & (df20["open"] > 0) & (df20["list_age"] > 10) & (~df20["abn_ret"])
    zt_px20 = np.floor((df20["prev_ac"] / sc20) * 1.20 * 100.0 + 0.5) / 100.0
    df20["is_zt"] = (df20["prev_ac"] > 0) & (df20["close"] >= zt_px20 - 0.011) & (df20["ret"] >= 0.195) & (~df20["abn_ret"])
    df20["is_yizi_zt"] = df20["is_zt"] & (df20["low"] == df20["high"]) & (df20["o_pct"] >= 0.195)
    df20["prev_zt"] = g20["is_zt"].shift(1).fillna(False)

    d1_20 = df20[df20["dt_str"] == latest_dt].copy()
    if d1_20.empty:
        return {"mkt20_zt_cnt": 0, "fb20_cln_blocked_by_16": False, "fb20_cln_pool": []}

    all20_set = set(d1_20["c6"].unique())
    st_ev, tox_m, reg_m = defaultdict(list), defaultdict(list), defaultdict(list)
    nm_20 = dict(ths_name_map)
    if os.path.exists(MICRO_TAPE_DB_PATH) and os.path.getsize(MICRO_TAPE_DB_PATH) > 0:
        con_z = sqlite3.connect(f"file:{MICRO_TAPE_DB_PATH}?mode=ro", uri=True)
        try:
            for td, sc6, nm in con_z.execute(
                "SELECT trade_date, sec_code, sec_name FROM zt_micro_tape "
                "WHERE trade_date >= ? AND trade_date <= ? AND (sec_code LIKE '30%' OR sec_code LIKE '688%' OR sec_code LIKE '689%')",
                ((d1_obj - _td_cls(days=95)).isoformat(), latest_dt),
            ):
                c6 = str(sc6).zfill(6)
                s = str(nm or "").strip()
                if s:
                    st_ev[c6].append((f"{td} 15:00:00", 1 if ("ST" in s.upper() or "退" in s) else 0))
                    nm_20.setdefault(c6, s)
        finally:
            con_z.close()

    t1c = f"{next_dt} 09:00:00"
    d90_lo = f"{(d1_obj - _td_cls(days=90)).isoformat()} 00:00:00"
    d10_lo = f"{(d1_obj - _td_cls(days=10)).isoformat()} 00:00:00"

    if os.path.exists(PIT_NOTICES_DB_PATH) and os.path.getsize(PIT_NOTICES_DB_PATH) > 0:
        con_n = sqlite3.connect(f"file:{PIT_NOTICES_DB_PATH}?mode=ro", uri=True)
        try:
            for sc6, ti, ts in con_n.execute(
                "SELECT sec_code, title, pub_datetime_cst FROM notices "
                "WHERE pub_datetime_cst >= ? AND pub_datetime_cst < ? AND (sec_code LIKE '30%' OR sec_code LIKE '688%' OR sec_code LIKE '689%')",
                (d90_lo[:10], t1c),
            ):
                c6, ts_s, t_s = str(sc6).zfill(6), str(ts)[:19], str(ti or "")
                if c6 in all20_set:
                    if ST_REV_20_PAT.search(t_s) and "不" not in t_s[:10]:
                        st_ev[c6].append((ts_s, 0))
                    elif ST_ON_20_PAT.search(t_s) and not ST_EXC_20_PAT.search(t_s):
                        st_ev[c6].append((ts_s, 1))
                    if TOX_20_PAT.search(t_s):
                        tox_m[c6].append(ts_s)
                    if REG_20_PAT.search(t_s) and not REG_20_EXC.search(t_s):
                        reg_m[c6].append(ts_s)
        finally:
            con_n.close()

    for p_ndb in (NOTICES_DB_PATH, NOTICES_DB_ALT_PATH):
        if os.path.exists(p_ndb) and os.path.getsize(p_ndb) > 0:
            con_nd = sqlite3.connect(f"file:{p_ndb}?mode=ro", uri=True)
            try:
                for sc6, nd, ti in con_nd.execute(
                    "SELECT code, ndate, title FROM notice WHERE ndate >= ? AND ndate < ? AND (code LIKE '30%' OR code LIKE '688%' OR code LIKE '689%')",
                    (d90_lo[:10], next_dt),
                ):
                    c6, ts_s, t_s = str(sc6)[:6].zfill(6), f"{str(nd)[:10]} 08:00:00", str(ti or "")
                    if c6 in all20_set:
                        if TOX_20_PAT.search(t_s):
                            tox_m[c6].append(ts_s)
                        if REG_20_PAT.search(t_s) and not REG_20_EXC.search(t_s):
                            reg_m[c6].append(ts_s)
            finally:
                con_nd.close()
            break

    rt_pq = f"{SIM_DIR}/data/pit_reg_tox_notices_5y_complete.parquet"
    if os.path.exists(rt_pq):
        rt = pd.read_parquet(rt_pq, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["c6"] = rt["sec_code"].astype(str).str[:6].str.zfill(6)
        rt = rt[(rt["pub_datetime_cst"].astype(str) >= d90_lo) & (rt["pub_datetime_cst"].astype(str) < t1c) & rt["c6"].isin(all20_set)]
        for r_rt in rt.itertuples(index=False):
            t_s, ts_s = str(r_rt.title or ""), str(r_rt.pub_datetime_cst)[:19]
            if ST_REV_20_PAT.search(t_s):
                st_ev[r_rt.c6].append((ts_s, 0))
            elif ST_ON_20_PAT.search(t_s) and not ST_EXC_20_PAT.search(t_s):
                st_ev[r_rt.c6].append((ts_s, 1))
            if TOX_20_PAT.search(t_s):
                tox_m[r_rt.c6].append(ts_s)
            if REG_20_PAT.search(t_s) and not REG_20_EXC.search(t_s):
                reg_m[r_rt.c6].append(ts_s)

    for c6_z, z_info in _s44_eng.load_zdjk_pit(latest_dt, next_dt).items():
        if c6_z in all20_set:
            d_z = max(d10_lo[:10], str(z_info.get("start_date") or latest_dt)[:10])
            reg_m[c6_z].append(f"{d_z} 08:00:00")

    st_p = f"{SIM_DIR}/data/st_universe.json"
    if os.path.exists(st_p):
        with open(st_p, encoding="utf-8") as f:
            st_set20 = {str(x)[:6].zfill(6) for x in json.load(f).get("codes", [])}
    else:
        st_set20 = set()
    st_tl = {k: ([x[0] for x in sorted(v)], [x[1] for x in sorted(v)]) for k, v in st_ev.items()}
    for m in (tox_m, reg_m):
        for k in list(m.keys()):
            m[k] = sorted(set(m[k]))

    def _is_st20(c6: str) -> bool:
        if c6 in st_set20:
            return True
        nm = nm_20.get(c6, "")
        if "ST" in nm.upper() or "退" in nm:
            return True
        for cut_s in (f"{latest_dt} 15:00:00", t1c):
            tl = st_tl.get(c6)
            if tl:
                idx_s = bisect.bisect_left(tl[0], cut_s)
                if idx_s > 0 and int(tl[1][idx_s - 1]) == 1:
                    return True
        return False

    def _cnt_win(arr: list | None, lo: str, hi: str) -> int:
        return max(0, bisect.bisect_left(arr, hi) - bisect.bisect_left(arr, lo)) if arr else 0

    mkt20_zt_cnt = int(sum(1 for r2 in d1_20[d1_20["is_zt"]].itertuples(index=False) if not _is_st20(r2.c6)))
    fb_cands = d1_20[d1_20["tradable"] & (d1_20["close"] >= 2.0) & d1_20["is_zt"] & (~d1_20["prev_zt"]) & (~d1_20["is_yizi_zt"]) & (d1_20["amount"] >= 1e8)].sort_values("c6")
    pool = []
    for r2 in fb_cands.itertuples(index=False):
        c6 = r2.c6
        if _is_st20(c6):
            continue
        if _cnt_win(tox_m.get(c6), d90_lo, t1c) == 0 and _cnt_win(reg_m.get(c6), d10_lo, t1c) == 0:
            pool.append({"c6": c6, "name": nm_20.get(c6, c6), "pre_c": round(float(r2.close), 2)})
    return {
        "mkt20_zt_cnt": mkt20_zt_cnt,
        "fb20_cln_blocked_by_16": bool(mkt20_zt_cnt >= 16),
        "fb20_cln_pool": pool,
    }


def _eval_fb20_cln_penalty(cache_obj: dict, quotes_map: dict, mock_map: dict, d1_dt_str: str) -> tuple[int, float, list]:
    """V20 跨板抑制信号：昨日20cm涨停<16家且今日20cm清洁首板低开<=-3.0%>=2家时，总分统一扣25.0分。"""
    mkt20_cnt = int(cache_obj.get("mkt20_zt_cnt", 0))
    if mkt20_cnt >= 16 or cache_obj.get("fb20_cln_blocked_by_16", False):
        return 0, 0.0, []
    pool = cache_obj.get("fb20_cln_pool", [])
    if not pool:
        return 0, 0.0, []
    hits = []
    for item in pool:
        c6 = str(item.get("c6", "")).zfill(6)
        if not c6:
            continue
        if c6 in mock_map:
            op_pct = float(mock_map[c6])
            nm = str(item.get("name") or c6)
        else:
            lv = quotes_map.get(c6, {})
            if not lv:
                continue
            q_dt_lv = str(lv.get("q_dt", "") or "")
            if d1_dt_str and q_dt_lv and q_dt_lv <= d1_dt_str:
                continue
            nm = str(lv.get("name") or item.get("name") or c6)
            if "ST" in nm.upper() or "退" in nm:
                continue
            op = float(lv.get("open", 0.0) or 0.0)
            pre = float(lv.get("pre") or lv.get("pre_c") or item.get("pre_c") or 0.0)
            if op <= 0 or pre <= 0:
                continue
            op_pct = op / pre - 1.0
        if -0.25 < op_pct <= -0.030:
            hits.append((c6, nm, round(op_pct * 100.0, 2)))
    pen = -25.0 if len(hits) >= 2 else 0.0
    return len(hits), pen, hits


def build_cache(verbose: bool = True) -> dict:
    """从原始 Parquet 加载日线并现算 8 年动态题材与 S8 完整特征"""
    t0 = time.time()
    print("=" * 80)
    print(">>> [1/4] 从零加载 A 股原始日线与退市股底座...")
    df, all_dts, zt_cnt_map, dt_cnt_map, seal_rate_map, promo_ma5_map = load_full_prices()
    df, patched_today = _patch_today_daily_if_needed(df)
    if not patched_today:
        df = _recompute_adjf_technicals(df)
    all_dts, zt_cnt_map, dt_cnt_map, seal_rate_map, promo_ma5_map = _compute_daily_mkt_maps(df)

    latest_dt = str(df["dt_str"].max())
    all_dts = sorted(df["dt_str"].unique())
    dt_to_idx = {d: i for i, d in enumerate(all_dts)}
    latest_idx = dt_to_idx[latest_dt]

    # 下一交易日识别与周一/节后识别
    now = datetime.datetime.now()
    d1_date_obj = datetime.date.fromisoformat(latest_dt)
    if latest_idx < len(all_dts) - 1:
        next_dt = all_dts[latest_idx + 1]
    else:
        next_dt = next_cn_trading_day(d1_date_obj)

    gap_days = (datetime.date.fromisoformat(next_dt) - d1_date_obj).days
    is_monday = gap_days >= 3

    ths_daily_p = f"{SIM_DIR}/data/ths_limit_up_daily/{latest_dt}.json"
    ths_stocks_mem = []
    if os.path.exists(ths_daily_p):
        try:
            with open(ths_daily_p, encoding="utf-8") as f:
                ths_stocks_mem = json.load(f).get("stocks", []) or []
        except Exception as e:
            sys.stderr.write(f"[WARN] 同花顺涨停文件 ({ths_daily_p}) 解析异常: {e}\n")
    elif not os.path.exists(ths_daily_p):
        ths_stocks_mem = _fetch_ths_limit_up_pool(latest_dt)

    print(f">>> [2/4] 构建 8 年连续滚动动态题材与破冰先锋词元数据 (基准日: {latest_dt} | 下一交易日: {next_dt} | 周一加分={is_monday})...")
    stock_theme_meta, pioneer_word_history, theme_board, used_ths_plate_fallback = build_8y_purified_theme_metadata_complete(df, latest_dt, ths_info=ths_stocks_mem if ths_stocks_mem else None)

    d1_df = df[df["dt_str"] == latest_dt].copy()
    fb_df = d1_df[d1_df["is_first_board"] & (~d1_df["is_yizi"])].copy().reset_index(drop=True)
    c6_tuple = tuple(fb_df["c6"].unique().tolist())
    oh_20d_map = {}
    if c6_tuple:
        _oh_hist = df[df["c6"].isin(c6_tuple) & (df["dt_str"] < latest_dt)]
        for _c6_oh, _g_oh in _oh_hist.groupby("c6", sort=False):
            _w20 = _g_oh.tail(20)
            if len(_w20) < 10:
                continue
            _ao = _w20["_ao"].to_numpy(float)
            _ah = _w20["_ah"].to_numpy(float)
            _al = _w20["_al"].to_numpy(float)
            _ac = _w20["_ac"].to_numpy(float)
            _amt = _w20["amount"].fillna(0.0).to_numpy(float)
            oh_20d_map[_c6_oh] = _calc_s62_oh_window(_ao, _ah, _al, _ac, _amt)

    print(f">>> [3/4] 只读挂载公告库、微观盘口与 PIT 机构调研 (首板候选 {len(fb_df)} 只)...")
    # 1. 公告库只读检索 (短期催化/风险提示 [d1 - 4天, next_dt 09:25], 毒丸 TOX_20_PAT 扩展至 90 天防漏 5-90d 立案/减持毒丸)
    notice_start = (d1_date_obj - datetime.timedelta(days=4)).isoformat()
    tox_90_start = (d1_date_obj - datetime.timedelta(days=90)).isoformat()
    notice_end = f"{next_dt} 09:25:00"
    stock_notices = defaultdict(lambda: {"notice_hard": False, "notice_bad": False, "notice_ma": False, "notice_earn": False, "notice_neg": False, "notice_tox90": False, "titles": []})

    # notices.db 检索 (兼容主路径与备选路径)
    found_notices_db = False
    for p_notices in [NOTICES_DB_PATH, NOTICES_DB_ALT_PATH]:
        if os.path.exists(p_notices) and os.path.getsize(p_notices) > 0:
            found_notices_db = True
            if c6_tuple:
                try:
                    conn = sqlite3.connect(f"file:{p_notices}?mode=ro", uri=True)
                    placeholders = ",".join(["?"] * len(c6_tuple))
                    q = f"SELECT code, ndate, title FROM notice WHERE ndate >= ? AND ndate < ? AND code IN ({placeholders})"
                    for code, ndate, title in conn.execute(q, (tox_90_start, next_dt, *c6_tuple)).fetchall():
                        c6 = str(code).strip()[:6]
                        nd_s = str(ndate or "")[:10]
                        ts = str(title or "").strip()
                        info = stock_notices[c6]
                        if TOX_20_PAT.search(ts):
                            info["notice_tox90"] = True
                            info["notice_bad"] = True
                            if len(info["titles"]) < 3:
                                info["titles"].append(f"[TOX90:{nd_s}] {ts[:40]}")
                        if nd_s >= notice_start:
                            is_neg = bool(NEG_NOTICE_PAT.search(ts))
                            is_bad = bool(BAD_NOTICE_PAT.search(ts) or re.search(r"(澄清|辟谣|传闻澄清|澄清说明|不涉及|不存在相关)", ts))
                            if is_neg: info["notice_neg"] = True
                            if is_bad: info["notice_bad"] = True
                            if HARD_NOTICE_PAT.search(ts) and not is_neg and not is_bad: info["notice_hard"] = True
                            if MA_NOTICE_PAT.search(ts) and not is_neg and not is_bad: info["notice_ma"] = True
                            if EARN_NOTICE_PAT.search(ts): info["notice_earn"] = True
                            if len(info["titles"]) < 3: info["titles"].append(f"[{nd_s}] {ts[:45]}")
                    conn.close()
                except Exception as e:
                    sys.stderr.write(f"[WARN] notices.db ({p_notices}) 查询异常: {e}\n")
            break
    if not found_notices_db:
        sys.stderr.write(f"[WARN] 未找到有效的 notices.db (已尝试 {NOTICES_DB_PATH}, {NOTICES_DB_ALT_PATH})\n")

    # cninfo_notices_5y_pit.db 检索 (同步拉取最新 sec_name 兜底无 KPL/同花顺映射时的 ST 识别)
    pit_sec_names = {}
    if os.path.exists(PIT_NOTICES_DB_PATH) and os.path.getsize(PIT_NOTICES_DB_PATH) > 0:
        if c6_tuple:
            try:
                conn_pit = sqlite3.connect(f"file:{PIT_NOTICES_DB_PATH}?mode=ro", uri=True)
                placeholders = ",".join(["?"] * len(c6_tuple))
                cutoff_pit = f"{next_dt} 09:25:00"
                q_pit = f"SELECT sec_code, pub_datetime_cst, title, sec_name FROM notices WHERE pub_datetime_cst >= ? AND pub_datetime_cst < ? AND sec_code IN ({placeholders}) ORDER BY pub_datetime_cst ASC"
                for code, pub_dt, title, sec_nm in conn_pit.execute(q_pit, (tox_90_start, cutoff_pit, *c6_tuple)).fetchall():
                    c6 = str(code).strip()[:6]
                    if sec_nm and str(sec_nm).strip():
                        pit_sec_names[c6] = str(sec_nm).strip()
                    pub_s = str(pub_dt or "")[:10]
                    ts = str(title or "").strip()
                    info = stock_notices[c6]
                    if TOX_20_PAT.search(ts):
                        info["notice_tox90"] = True
                        info["notice_bad"] = True
                        entry_tox = f"[TOX90:{pub_s}] {ts[:40]}"
                        if len(info["titles"]) < 3 and entry_tox not in info["titles"]:
                            info["titles"].append(entry_tox)
                    if pub_s >= notice_start:
                        is_neg = bool(NEG_NOTICE_PAT.search(ts))
                        is_bad = bool(BAD_NOTICE_PAT.search(ts) or re.search(r"(澄清|辟谣|传闻澄清|澄清说明|不涉及|不存在相关)", ts))
                        if is_neg: info["notice_neg"] = True
                        if is_bad: info["notice_bad"] = True
                        if HARD_NOTICE_PAT.search(ts) and not is_neg and not is_bad: info["notice_hard"] = True
                        if MA_NOTICE_PAT.search(ts) and not is_neg and not is_bad: info["notice_ma"] = True
                        if EARN_NOTICE_PAT.search(ts): info["notice_earn"] = True
                        entry = f"[{pub_s}] {ts[:45]}"
                        if len(info["titles"]) < 3 and entry not in info["titles"]: info["titles"].append(entry)
                conn_pit.close()
            except Exception as e:
                sys.stderr.write(f"[WARN] cninfo_notices_5y_pit.db ({PIT_NOTICES_DB_PATH}) 查询异常: {e}\n")
    else:
        sys.stderr.write(f"[WARN] cninfo_notices_5y_pit.db 未找到或为空: {PIT_NOTICES_DB_PATH}\n")

    # 2. 首板微观盘口 (含封单金额 seal_amount，供 d1_seal_amt_ratio 与 M1 对偶排查)
    tape_map = {}
    if os.path.exists(MICRO_TAPE_DB_PATH) and os.path.getsize(MICRO_TAPE_DB_PATH) > 0:
        if c6_tuple:
            try:
                conn_tp = sqlite3.connect(f"file:{MICRO_TAPE_DB_PATH}?mode=ro", uri=True)
                ph = ",".join(["?"] * len(c6_tuple))
                for sc, fst, obc, sam in conn_tp.execute(
                    f"SELECT sec_code, first_seal_time, open_board_count, seal_amount FROM zt_micro_tape WHERE trade_date = ? AND sec_code IN ({ph})",
                    (latest_dt, *c6_tuple),
                ).fetchall():
                    tape_map[str(sc)[:6]] = (
                        str(fst or "99:99:99"),
                        int(obc or 0),
                        float(sam) if sam is not None else None,
                    )
                conn_tp.close()
            except Exception as e:
                sys.stderr.write(f"[WARN] 微观盘口库 ({MICRO_TAPE_DB_PATH}) 查询异常: {e}\n")
    else:
        sys.stderr.write(f"[WARN] 微观盘口库未找到或为空: {MICRO_TAPE_DB_PATH}\n")

    ths_name_map = {}
    for it in ths_stocks_mem:
        c6_t = str(it.get("code", ""))[:6].zfill(6)
        if it.get("name"):
            ths_name_map[c6_t] = str(it.get("name")).strip()
        if c6_t and c6_t not in tape_map:
            fts = it.get("first_limit_up_time")
            fstr = datetime.datetime.fromtimestamp(int(fts)).strftime("%H:%M:%S") if fts else "99:99:99"
            ord_amt = it.get("order_amount")
            tape_map[c6_t] = (
                fstr,
                int(it.get("open_num") or 0),
                float(ord_amt) if ord_amt is not None else None,
            )

    # 3. 严格 PIT 机构调研 (< D2 09:25:00 CST 且 0 <= (D2 - pub_date).days <= 8)
    ir_set = set()
    ir_start = (datetime.date.fromisoformat(next_dt) - datetime.timedelta(days=8)).isoformat()
    ir_end = f"{next_dt} 09:25:00"

    found_ir_db = False
    for p_ir in [IR_QA_DB_PATH, IR_QA_DB_ALT_PATH]:
        if os.path.exists(p_ir) and os.path.getsize(p_ir) > 0:
            found_ir_db = True
            if c6_tuple:
                try:
                    conn_ir = sqlite3.connect(f"file:{p_ir}?mode=ro", uri=True)
                    ph = ",".join(["?"] * len(c6_tuple))
                    for (sc,) in conn_ir.execute(
                        f"SELECT DISTINCT sec_code FROM ir_qa WHERE pub_datetime_cst >= ? AND pub_datetime_cst < ? AND sec_code IN ({ph})",
                        (ir_start, ir_end, *c6_tuple),
                    ).fetchall():
                        ir_set.add(str(sc)[:6])
                    conn_ir.close()
                except Exception as e:
                    sys.stderr.write(f"[WARN] cninfo_ir_qa_5y_pit.db ({p_ir}) 查询异常: {e}\n")
            break
    if not found_ir_db:
        sys.stderr.write(f"[WARN] 未找到有效的 cninfo_ir_qa_5y_pit.db (已尝试 {IR_QA_DB_PATH}, {IR_QA_DB_ALT_PATH})\n")

    # Fallback 1: PIT 公告库中的投资者关系/活动记录
    if os.path.exists(PIT_NOTICES_DB_PATH) and os.path.getsize(PIT_NOTICES_DB_PATH) > 0:
        if c6_tuple:
            try:
                conn_p2 = sqlite3.connect(f"file:{PIT_NOTICES_DB_PATH}?mode=ro", uri=True)
                ph = ",".join(["?"] * len(c6_tuple))
                for (sc,) in conn_p2.execute(
                    f"SELECT DISTINCT sec_code FROM notices WHERE pub_datetime_cst >= ? AND pub_datetime_cst < ? AND sec_code IN ({ph}) AND (title LIKE '%活动记录%' OR title LIKE '%投资者关系%')",
                    (ir_start, ir_end, *c6_tuple),
                ).fetchall():
                    ir_set.add(str(sc)[:6])
                conn_p2.close()
            except Exception as e:
                sys.stderr.write(f"[WARN] PIT_NOTICES ({PIT_NOTICES_DB_PATH}) IR fallback 查询异常: {e}\n")

    # Fallback 2: notices.db 中的调研/活动记录
    for p_notices in [NOTICES_DB_PATH, NOTICES_DB_ALT_PATH]:
        if os.path.exists(p_notices) and os.path.getsize(p_notices) > 0:
            if c6_tuple:
                try:
                    conn_n2 = sqlite3.connect(f"file:{p_notices}?mode=ro", uri=True)
                    ph = ",".join(["?"] * len(c6_tuple))
                    for (sc,) in conn_n2.execute(
                        f"SELECT DISTINCT code FROM notice WHERE ndate >= ? AND ndate < ? AND code IN ({ph}) AND (title LIKE '%活动记录%' OR title LIKE '%投资者关系%' OR title LIKE '%调研%')",
                        (ir_start[:10], next_dt, *c6_tuple),
                    ).fetchall():
                        ir_set.add(str(sc)[:6])
                    conn_n2.close()
                except Exception as e:
                    sys.stderr.write(f"[WARN] notices.db ({p_notices}) IR fallback 查询异常: {e}\n")
            break

    # 4. 严格 PIT 雪球盘前舆情 xq_cnt_pre ([latest_dt 00:00:00, next_dt 09:25:00))
    # 合并只读 xueqiu_guba_5y_pit.db + news-dashboard/output/astock_community.json (按 post_id 去重)
    xq_pids = defaultdict(set)
    xq_start_ts = f"{latest_dt} 00:00:00"
    xq_end_ts = f"{next_dt} 09:25:00"
    xq_db_max_date = ""
    if os.path.exists(XUEQIU_DB_PATH) and os.path.getsize(XUEQIU_DB_PATH) > 0 and c6_tuple:
        try:
            conn_xq = sqlite3.connect(f"file:{XUEQIU_DB_PATH}?mode=ro", uri=True)
            mx_old = str(conn_xq.execute("SELECT max(created_time_str) FROM xueqiu_posts").fetchone()[0] or "")[:19]
            if mx_old > xq_db_max_date:
                xq_db_max_date = mx_old
            ph = ",".join(["?"] * len(c6_tuple))
            for sym, pid, cts in conn_xq.execute(
                f"SELECT symbol, post_id, created_time_str FROM xueqiu_posts "
                f"WHERE symbol IN ({ph}) AND created_time_str >= ? AND created_time_str < ?",
                (*c6_tuple, xq_start_ts, xq_end_ts),
            ).fetchall():
                c6_x = str(sym)[:6].zfill(6)
                xq_pids[c6_x].add(str(pid).replace("xq_", "").replace("xq", ""))
            conn_xq.close()
        except Exception as e:
            sys.stderr.write(f"[WARN] xueqiu_guba_5y_pit.db 查询异常: {e}\n")

    if os.path.exists(COMM_DB_PATH) and os.path.getsize(COMM_DB_PATH) > 0 and c6_tuple:
        try:
            conn_cm = sqlite3.connect(f"file:{COMM_DB_PATH}?mode=ro", uri=True)
            mx_cm = str(conn_cm.execute("SELECT max(pub_datetime_cst) FROM community_posts WHERE source='xueqiu'").fetchone()[0] or "")[:19]
            if mx_cm > xq_db_max_date:
                xq_db_max_date = mx_cm
            ph = ",".join(["?"] * len(c6_tuple))
            for sym, pid, cts in conn_cm.execute(
                f"SELECT symbol, post_id, pub_datetime_cst FROM community_posts "
                f"WHERE source='xueqiu' AND symbol IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst < ?",
                (*c6_tuple, xq_start_ts, xq_end_ts),
            ).fetchall():
                c6_x = str(sym)[:6].zfill(6)
                xq_pids[c6_x].add(str(pid).replace("xq_", "").replace("xq", ""))
            conn_cm.close()
        except Exception as e:
            sys.stderr.write(f"[WARN] astock_community_5y_pit.db 查询异常: {e}\n")

    # 预先加载名称兜底，确保 astock_community.json 文本匹配不漏
    csrc_map = load_csrc_ind_map(target_dt=next_dt)
    c6_names = {}
    for c6_k in c6_tuple:
        ti_tmp = stock_theme_meta.get((latest_dt, c6_k))
        nm_tmp = (ti_tmp.get("name", "") if ti_tmp else "") or ths_name_map.get(c6_k, "")
        c6_names[c6_k] = nm_tmp

    if os.path.exists(COMMUNITY_PATH) and c6_tuple:
        try:
            with open(COMMUNITY_PATH, encoding="utf-8") as f:
                comm_list = json.load(f)
            for item in comm_list:
                if item.get("src") != "雪球":
                    continue
                t_raw = str(item.get("time") or "").strip()
                s_raw = str(item.get("seen") or "").strip()
                cand_ts = [x if len(x) >= 19 else (x + ":00" if len(x) == 16 else x) for x in (t_raw, s_raw) if len(x) >= 16]
                if not cand_ts:
                    continue
                eff_ts = min(cand_ts)
                if not (xq_start_ts <= eff_ts < xq_end_ts):
                    continue
                body = f"{item.get('title', '')} {item.get('text', '')}"
                pid_raw = str(item.get("id") or "")
                pid_norm = pid_raw.replace("xq_", "").replace("xq", "") if pid_raw else body[:40]
                for c6_k in c6_tuple:
                    nm_clean = c6_names.get(c6_k, "").replace("*", "").replace("ST", "").strip()
                    if (c6_k in body) or (len(nm_clean) >= 2 and nm_clean in body):
                        xq_pids[c6_k].add(pid_norm)
        except Exception as e:
            sys.stderr.write(f"[WARN] astock_community.json 读取异常: {e}\n")

    # 5. 首板龙虎榜拉萨/一日游席位排雷 (读 lhb_buy.parquet，若今日盘后尚未同步且 >= 17:00 则只读兜底一次东财接口)
    lhb_map = {}
    if os.path.exists(LHB_BUY_PATH):
        try:
            lb = pd.read_parquet(LHB_BUY_PATH, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME"])
            lb["dt_str"] = lb["TRADE_DATE"].astype(str).str[:10]
            lb_d1 = lb[lb["dt_str"] == latest_dt].copy()
            if not lb_d1.empty:
                lb_d1["c6"] = lb_d1["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
                lb_d1 = lb_d1.drop_duplicates(subset=["dt_str", "c6", "OPERATEDEPT_NAME"])
                for c6_u, grp in lb_d1.groupby("c6", sort=False):
                    seats = grp["OPERATEDEPT_NAME"].astype(str).tolist()
                    lh_cnt = sum(1 for s in seats if "拉萨" in s)
                    surf_pure = int(any(SURF_YZ_PURE.search(s) for s in seats))
                    lhb_map[c6_u] = (lh_cnt, surf_pure)
        except Exception as e:
            sys.stderr.write(f"[WARN] lhb_buy.parquet 读取异常: {e}\n")

    if not lhb_map and now.hour >= 17 and c6_tuple:
        try:
            lhb_url = (
                "https://datacenter-web.eastmoney.com/api/data/v1/get?"
                "reportName=RPT_BILLBOARD_DAILYDETAILSBUY&columns=TRADE_DATE,SECURITY_CODE,OPERATEDEPT_NAME&"
                f"filter=(TRADE_DATE%3D%27{latest_dt}%27)&pageNumber=1&pageSize=500&source=WEB&client=WEB"
            )
            req_l = urllib.request.Request(lhb_url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
            with _NO_PROXY_OPENER.open(req_l, timeout=4) as resp_l:
                js_l = json.loads(resp_l.read().decode("utf-8", "ignore"))
            rows_l = (js_l.get("result") or {}).get("data") or []
            seats_by_c6 = defaultdict(set)
            for it_l in rows_l:
                c6_l = str(it_l.get("SECURITY_CODE") or "")[:6].zfill(6)
                op_l = str(it_l.get("OPERATEDEPT_NAME") or "")
                if c6_l in c6_names and op_l:
                    seats_by_c6[c6_l].add(op_l)
            for c6_u, seats in seats_by_c6.items():
                lh_cnt = sum(1 for s in seats if "拉萨" in s)
                surf_pure = int(any(SURF_YZ_PURE.search(s) for s in seats))
                lhb_map[c6_u] = (lh_cnt, surf_pure)
        except Exception as e:
            sys.stderr.write(f"[WARN] 东财龙虎榜实时兜底异常: {e}\n")

    # 情绪指标
    seal_r = float(seal_rate_map.get(latest_dt, 0.55))
    dt_cnt = int(dt_cnt_map.get(latest_dt, 5))
    zt_cnt = int(zt_cnt_map.get(latest_dt, 50))
    promo5 = float(promo_ma5_map.get(latest_dt, 0.20))
    tot_thr = 329.8 if seal_r > 0.75 else 304.8
    # 百股涨停高潮阶梯扣分 (5B2 因子: >=100 扣15分, 95~99 扣10分)
    sc_climax_pen = -15.0 if zt_cnt >= 100 else (-10.0 if zt_cnt >= 95 else 0.0)
    # V18 纯打分 (2026-11-13 Buwen 批准): 昨日一进二封板率 >= 80% 再扣10分 (不硬性空仓)
    if seal_r >= 0.80:
        sc_climax_pen -= 10.0

    # S4.4/S4.5 U1 (A1..A4): zdjk_active / reg_letter_10d>0 / space_10d100<=0% / space_30d200<=18% (G_A4_18)
    _sfc_cal_12 = _s44_eng.get_sfc_calendar()
    _sfc_use_12 = latest_dt if latest_dt in _sfc_cal_12 else max((d for d in _sfc_cal_12 if d <= latest_dt), default=_sfc_cal_12[-1])
    if _sfc_use_12 != latest_dt:
        sys.stderr.write(f"[WARN] SFC_PQ 最新日期={_sfc_cal_12[-1]} < D1={latest_dt}，S4.4监管与异动空间回退到 {_sfc_use_12}\n")
    zdjk_pit_12 = _s44_eng.load_zdjk_pit(latest_dt, next_dt)
    reg_pit_12 = _s44_eng.load_reg_pit(_sfc_use_12)
    abn_pit_12 = {}
    if c6_tuple:
        try:
            abn_pit_12 = _s44_eng.compute_abn_spaces_batch(list(c6_tuple), _sfc_use_12)
        except Exception as _eab12:
            sys.stderr.write(f"[WARN] 1to2 compute_abn_spaces_batch failed: {_eab12}; falling back per-code\n")
            for _cc12 in c6_tuple:
                try:
                    abn_pit_12[_cc12] = _s44_eng.compute_abn_spaces_with_reset(_cc12, _sfc_use_12)
                except Exception as _eao12:
                    sys.stderr.write(f"[ERR] 1to2 A3/A4 fail-closed for {_cc12}: {_eao12}\n")
                    abn_pit_12[_cc12] = {"space_10d100": 0.0, "space_30d200": 0.0, "a3_a4_error": str(_eao12)}

    # 候选股遍历打分
    print(f">>> [4/4] 逐股严格按 V20 对齐计算先验题材分(含纯外行扣20分)、筹码底分、雪球/龙虎榜/封成比与三层净化门...")
    st_set_10 = set()
    _st10_p = f"{SIM_DIR}/data/st_universe.json"
    if os.path.exists(_st10_p):
        try:
            with open(_st10_p, encoding="utf-8") as _sf:
                st_set_10 = {str(x)[:6].zfill(6) for x in json.load(_sf).get("codes", [])}
        except Exception as _ste:
            sys.stderr.write(f"[WARN] st_universe.json 读取异常: {_ste}\n")
    candidates = []
    for r in fb_df.to_dict("records"):
        c6 = r["c6"]
        ti = stock_theme_meta.get(
            (latest_dt, c6),
            {
                "name": ths_name_map.get(c6, ""), "plate": "其他", "r_short": "其他",
                "rk_c": 99, "t_score_c": 95.0, "gap_c": 0.0,
                "p_elo": 100.0, "s_elo": 100.0, "p_sz": 1, "n_yizi": 0,
                "has_new": False, "own_new": False, "spark": 0.0, "has_2b_lead": False,
                "is_ma": False, "is_tech_c": False, "is_earn": False,
                "is_event_basket": False, "is_broad_ind": False,
                "sub_cluster_cnt": 1, "is_dying_pulse": False,
            }
        )
        n_info = stock_notices[c6]
        sname = ti["name"] or ths_name_map.get(c6, "") or pit_sec_names.get(c6, "") or str(r.get("name", ""))
        is_st = bool(("ST" in sname.upper()) or ("退" in sname) or (c6 in st_set_10))
        if is_st:
            continue
        notice_bad = bool(n_info["notice_bad"] or n_info["notice_neg"])
        notice_neg = bool(n_info["notice_neg"])
        notice_hard = bool(n_info["notice_hard"]) and (not notice_bad)
        is_ma = bool((ti["is_ma"] or n_info["notice_ma"]) and (not notice_bad))
        is_tech = bool(ti["is_tech_c"])
        is_earn = bool(ti["is_earn"] or n_info["notice_earn"])

        rk_c = int(ti["rk_c"])
        p_sz = int(ti["p_sz"])
        has_new_term = bool(ti["has_new"])
        own_new = bool(ti["own_new"])
        spark_bonus = float(ti["spark"])
        gap_c = float(ti["gap_c"])
        t_score_c = float(ti["t_score_c"])
        s_elo = float(ti["s_elo"])
        has_2b_lead = bool(ti["has_2b_lead"])
        is_event_basket = bool(ti["is_event_basket"])
        is_broad_ind = bool(ti["is_broad_ind"])
        is_dying_pulse = bool(ti["is_dying_pulse"])
        sub_cluster_cnt = int(ti["sub_cluster_cnt"])

        # 破冰先锋词历史 (1 <= len(prior) <= 3)
        r_txt = str(ti.get("r_short", "")) + " " + str(sname)
        is_pioneer_word = False
        for m in re.finditer(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}(?:技术|材料|产品|装备|芯片|器件|电池|系统|模块|平台|光模块|算法|模型|协议)", r_txt):
            w = norm_term(m.group(0))
            if w in pioneer_word_history:
                prior = [d_seen for d_seen in pioneer_word_history[w] if d_seen <= latest_dt]
                if 1 <= len(prior) <= 3:
                    is_pioneer_word = True
                    break

        s_prior_dual = (
            (28 if rk_c == 1 else (16 if rk_c == 2 else (8 if rk_c == 3 else 0)))
            + (18 if p_sz >= 4 else (10 if p_sz >= 2 else -15))
            + (12 if has_new_term else 0) + (8 if own_new else 0) + (10 if spark_bonus > 0 else 0)
            + (18 if notice_hard else 0) + (18 if is_ma else 0) + (12 if is_tech else 0)
            + (12 if gap_c >= 20.0 else 0)
            + float(np.clip((t_score_c - 100.0) * 0.25, 0.0, 25.0))
            + float(np.clip((s_elo - 100.0) * 0.35, -10.0, 18.0))
        )

        is_granularity = is_pioneer_word or has_new_term or own_new or (sub_cluster_cnt >= 2)
        bonus_spear = (15.0 if is_granularity else 0.0) + (10.0 if s_elo >= 105.0 else (-10.0 if s_elo <= 95.0 else 0.0))
        # S4.4 Wave 2A 清理: 移除 0 贡献死项 f_sp_nbad (-35 if notice_bad, notice_bad已由pass_ac/gate_ok硬剔除)
        f3_bonus = 0.0
        wk_add = 10.0 if is_monday else 0.0

        # V16 名字与主业调性只做减法：硬科技题材无并购纯外行扣 20 分，好名字零虚加分
        csrc_ind = str(csrc_map.get(c6, ""))
        csrc_sec = csrc_ind[:3] if csrc_ind else "UNK"
        is_hard_tech = bool(re.search(r"(?:机器人|减速器|工业母机|芯片|半导体|光通信|算力|人工智能|AI|软件|信创|华为|消费电子|PCB|通信|数据|数字|智能驾驶|无人驾驶)", ti["plate"]))
        is_pure_outsider = bool(is_hard_tech and (csrc_sec in CSRC_PURE_OUTSIDER) and (not (notice_hard or is_ma)))
        name_pen = -20.0 if is_pure_outsider else 0.0

        s_prior_wk = s_prior_dual + bonus_spear + wk_add + f3_bonus + name_pen

        mcap = float(r["mcap"])
        amt = float(r["amount"])
        dd20 = float(r["f_dd20_d0"]) if pd.notna(r["f_dd20_d0"]) else 0.90
        dd60 = float(r["f_dd60_d0"]) if pd.notna(r["f_dd60_d0"]) else 0.85
        pos20 = float(r["f_pos20_d0"]) if pd.notna(r["f_pos20_d0"]) else 0.50
        d0_pct = float(r["f_d0_pct"]) if pd.notna(r["f_d0_pct"]) else 0.0
        ret10 = float(r["f_ret_pre10"]) if pd.notna(r["f_ret_pre10"]) else 0.0
        to = float(r["to"])
        vol_ratio = float(r["f_d1_vol_ratio"]) if pd.notna(r["f_d1_vol_ratio"]) else 1.5
        zt_pre20 = int(r["f_zt_cnt_pre20"]) if pd.notna(r["f_zt_cnt_pre20"]) else 0
        brk60 = int(r["f_break60"])
        d1_tightness = float(r["d1_seal_tightness"]) if pd.notna(r["d1_seal_tightness"]) else 0.0

        # S8 筹码底分 (超跌最高档削顶至 32 分)
        sc_mcap = 28 if 60 <= mcap <= 155 else (10 if 40 <= mcap < 60 else (-20 if mcap < 35 else 0))
        sc_amt = 18 if 2.2e8 <= amt <= 15e8 else (-25 if amt < 1.8e8 else -10)
        sc_dd20 = 32 if dd20 <= 0.86 else (18 if dd20 <= 0.90 else (-40 if dd20 > 0.95 else 0))
        sc_dd60 = 18 if dd60 <= 0.76 else (10 if dd60 <= 0.82 else (-15 if dd60 > 0.92 else 0))
        sc_nshape = 22 if (zt_pre20 >= 1 and dd20 <= 0.86) else (-20 if (zt_pre20 >= 1 and dd20 > 0.92) else 0)
        sc_pos20 = 25 if pos20 <= 0.30 else (12 if pos20 <= 0.45 else (-35 if pos20 > 0.75 else 0))
        sc_d0 = 25 if d0_pct <= -0.010 else (15 if d0_pct <= 0.005 else (-35 if d0_pct > 0.030 else 0))
        sc_ret10 = 15 if ret10 <= 0.05 else (-35 if ret10 > 0.18 else 0)
        sc_to = 15 if to <= 9.0 else (8 if to <= 15.0 else (-25 if to > 18.0 else 0))
        sc_vol = 15 if vol_ratio <= 1.75 else (-15 if vol_ratio > 2.3 else 0)
        sc_mkt_seal = 18 if seal_r < 0.64 else (-25 if seal_r >= 0.72 else 0)
        sc_mkt_dt = 12 if dt_cnt <= 6 else (-15 if dt_cnt >= 15 else 0)
        sc_mkt_zt = 12 if zt_cnt >= 45 else (-18 if zt_cnt < 35 else 0)

        s_q_base_orig = (
            sc_mcap + sc_amt + sc_dd20 + sc_dd60 + sc_nshape + sc_pos20
            + sc_d0 + sc_ret10 + sc_to + sc_vol + sc_mkt_seal + sc_mkt_dt + sc_mkt_zt
        )
        clean_brk60 = (brk60 == 1) and (ret10 <= 0.08) and (zt_pre20 == 0) and (to <= 14.0)
        s_q_base_dual = (
            sc_mcap + sc_amt + 24 + sc_d0 + sc_ret10 + sc_to + sc_vol
            + sc_mkt_seal + sc_mkt_dt + sc_mkt_zt
        ) if clean_brk60 else s_q_base_orig

        # S5 首板早盘1次开板硬换手加5分 + V19 封成比 (S4.4 Wave 2A 清理: 移除 0 贡献死项 f_bon_tp_ir +5)
        fst_t, ob_cnt, d1_seal_amt = tape_map.get(c6, ("99:99:99", 0, None))
        d1_seal_amt_ratio = round(float(d1_seal_amt) / amt, 6) if (d1_seal_amt is not None and d1_seal_amt > 0 and amt > 0) else None
        is_ht = (ob_cnt == 1) and (fst_t <= "10:30:00") and (d1_tightness >= 38.0)
        has_ir = c6 in ir_set
        s_q_base = s_q_base_dual + (5.0 if is_ht else 0.0)

        xq_cnt_pre = int(len(xq_pids.get(c6, set())))
        lh_cnt_d1, surf_yz_d1 = lhb_map.get(c6, (0, 0))
        lhb_bad_seat = bool(lh_cnt_d1 > 0 or surf_yz_d1 == 1)

        # 过滤条件 (V17 剪除规则 3: 去掉宽泛旧行业独立拦截，仅保留 not is_event_basket)
        pass_l1 = not is_event_basket
        pass_l2 = not is_dying_pulse
        pass_ac = (p_sz <= 35) and (not notice_bad)
        p_tight = d1_tightness >= 37.0

        zdjk_active_12 = bool(c6 in zdjk_pit_12)
        reg_letter_10d_12 = int((reg_pit_12.get(c6) or {}).get("reg_letter_10d", 0) or 0)
        abn_r12 = abn_pit_12.get(c6)
        sp10_12 = float(abn_r12.get("space_10d100", 0.0)) if abn_r12 is not None else 0.0
        sp30_12 = float(abn_r12.get("space_30d200", 0.0)) if abn_r12 is not None else 0.0
        px93_12 = abn_r12.get("px_93_limit") if abn_r12 is not None else None
        veto_a1_a4_12 = bool(zdjk_active_12 or (reg_letter_10d_12 > 0) or (sp10_12 <= 0.0) or (sp30_12 <= 18.0) or (abn_r12 is None) or bool(abn_r12.get("a3_a4_error")))

        gate_ok = bool(
            (not is_st)
            and (not bool(r["is_yizi"]))
            and (not is_earn)
            and (not notice_bad)
            and (not veto_a1_a4_12)
            and (18.0 <= mcap <= 220.0)
            and (to <= 20.0)
            and (not (zt_pre20 >= 4 and pos20 > 0.38))
            and (float(r["close"]) <= 60.0)
        )
        purifier_ok = bool(gate_ok and pass_l1 and pass_l2 and pass_ac and p_tight)

        _oh_it = oh_20d_map.get(c6) or {}
        dd20_hl_val = _oh_it.get("dd20_hl")
        if dd20_hl_val is None and pd.notna(r.get("f_dd20_d0")):
            dd20_hl_val = float(r["f_dd20_d0"]) - 1.0
        runup_20d_hl_val = _oh_it.get("runup_20d_hl")
        oh_amt_ratio_20d_val = _oh_it.get("overhead_amt_ratio_20d")
        s62_oh_pen = _calc_s62_oh_pen(dd20_hl_val, runup_20d_hl_val, oh_amt_ratio_20d_val)

        static_tot = float(s_prior_wk + s_q_base + sc_climax_pen + s62_oh_pen)
        # V17 剪除规则 4: 去掉 s_quant >= 150.0 限制，竞价需求仅由总分门槛 tot_thr 决定
        need_auc = int(max(0, np.ceil(tot_thr - static_tot)))

        candidates.append({
            "ticker": str(r["ticker"]),
            "c6": c6,
            "name": sname,
            "d1_date": latest_dt,
            "next_dt": next_dt,
            "gap_days": gap_days,
            "is_monday": is_monday,
            "pre_c": round(float(r["close"]), 2),
            "mcap": round(mcap, 2),
            "amount_yi": round(amt / 1e8, 2),
            "to": round(to, 2),
            "is_yizi": bool(r["is_yizi"]),
            "is_st": is_st,
            "plate": ti["plate"],
            "r_short": ti.get("r_short", ""),
            "elo_rk": rk_c,
            "theme_score": round(t_score_c, 2),
            "elo": round(float(ti["p_elo"]), 2),
            "s_elo": round(float(s_elo), 2),
            "p_sz": p_sz,
            "sub_cluster_cnt": sub_cluster_cnt,
            "has_new_term": has_new_term,
            "own_new": own_new,
            "is_pioneer_word": is_pioneer_word,
            "spark_bonus": spark_bonus,
            "has_2b_lead": has_2b_lead,
            "is_event_basket": is_event_basket,
            "is_broad_ind": is_broad_ind,
            "is_dying_pulse": is_dying_pulse,
            "pass_l1": pass_l1,
            "pass_l2": pass_l2,
            "pass_ac": pass_ac,
            "p_tight": p_tight,
            "purifier_ok": purifier_ok,
            "is_ht": is_ht,
            "has_ir": has_ir,
            "clean_brk60": bool(clean_brk60),
            "d1_tightness": round(d1_tightness, 1),
            "d1_seal_amount": round(float(d1_seal_amt), 1) if d1_seal_amt is not None else None,
            "d1_seal_amt_ratio": d1_seal_amt_ratio,
            "xq_cnt_pre": xq_cnt_pre,
            "lhb_lh_cnt_d1": int(lh_cnt_d1),
            "surf_yz_d1": int(surf_yz_d1),
            "lhb_bad_seat": lhb_bad_seat,
            "is_ma": is_ma,
            "is_tech": is_tech,
            "is_earn": is_earn,
            "notice_hard": notice_hard,
            "notice_bad": notice_bad,
            "notice_neg": notice_neg,
            "notice_titles": n_info["titles"],
            "dd20_d0": round(dd20, 3),
            "dd20_hl": round(float(dd20_hl_val), 6) if dd20_hl_val is not None else None,
            "runup_20d_hl": round(float(runup_20d_hl_val), 6) if runup_20d_hl_val is not None else None,
            "overhead_amt_ratio_20d": round(float(oh_amt_ratio_20d_val), 6) if oh_amt_ratio_20d_val is not None else None,
            "s62_oh_pen": round(float(s62_oh_pen), 1),
            "dd60_d0": round(dd60, 3),
            "pos20_d0": round(pos20, 6),
            "d0_pct": round(d0_pct, 4),
            "ret_pre10": round(ret10, 4),
            "vol_ratio": round(vol_ratio, 2),
            "zt_cnt_pre20": zt_pre20,
            "csrc_ind": csrc_ind,
            "is_pure_outsider": is_pure_outsider,
            "name_pen": name_pen,
            "s_prior_dual": round(float(s_prior_dual), 1),
            "s_prior_wk": round(float(s_prior_wk), 1),
            "s_q_base_dual": round(float(s_q_base_dual), 1),
            "s_q_base": round(float(s_q_base), 1),
            "climax_pen": round(float(sc_climax_pen), 1),
            "v18_t3_pen": 0.0,
            "static_tot": round(static_tot, 1),
            "need_auc": need_auc,
            "gate_ok": gate_ok,
            "zdjk_active": zdjk_active_12,
            "reg_letter_10d": reg_letter_10d_12,
            "space_10d100": round(sp10_12, 2),
            "space_30d200": round(sp30_12, 2),
            "px_93_limit": px93_12,
            "veto_a1_a4": veto_a1_a4_12,
        })

    # 计算动态题材日排名 rk_theme 与题材中位数 p_theme_med (用于拦截第4名及以后冷门题材篡位)
    valid_p = [c for c in candidates if c["plate"] != "其他" and (not c["is_event_basket"]) and c["p_sz"] >= 2]
    p_med_map = defaultdict(list)
    p_sz_map = {}
    for c in valid_p:
        p_med_map[c["plate"]].append(c["s_prior_dual"])
        p_sz_map[c["plate"]] = c["p_sz"]
    p_med_sorted = sorted(p_med_map.keys(), key=lambda k: float(np.median(p_med_map[k])), reverse=True)
    rk_theme_map = {k: i + 1 for i, k in enumerate(p_med_sorted)}

    # V17 规则 α 与 规则 β: 题材结构预判
    t1_plate = p_med_sorted[0] if len(p_med_sorted) >= 1 else ""
    t2_plate = p_med_sorted[1] if len(p_med_sorted) >= 2 else ""
    t3_plate = p_med_sorted[2] if len(p_med_sorted) >= 3 else ""

    t1_med = float(np.median(p_med_map[t1_plate])) if t1_plate else 0.0
    t2_med = float(np.median(p_med_map[t2_plate])) if t2_plate else 0.0
    t3_med = float(np.median(p_med_map[t3_plate])) if t3_plate else 0.0

    t1_sz = p_sz_map.get(t1_plate, 0)
    t2_sz = p_sz_map.get(t2_plate, 1)
    t3_sz = p_sz_map.get(t3_plate, 1)

    is_dominant_t1 = bool((t1_med - t2_med >= 20.0) or ((t1_sz >= 6) and (t1_sz / max(1, t2_sz) >= 2.0)))

    is_melee = False
    if t1_plate and t2_plate and t3_plate:
        sz_max = max(t1_sz, t2_sz, t3_sz)
        sz_min = min(t1_sz, t2_sz, t3_sz)
        if (t1_med - t3_med <= 15.0) and (sz_max <= 5) and (sz_min >= 2):
            is_melee = True

    # V18 纯打分 ② 一超两弱独大局：第三题材及以后扣15分 (T1中位>=65 且 领先T3>=35 且 T3<42)
    v18_dom_t3 = bool((t1_med >= 65.0) and (t1_med - t3_med >= 35.0) and (t3_med < 42.0))

    # 更新每只候选股的题材名次及 V18 盘前静态扣分
    for c in candidates:
        c["rk_theme"] = rk_theme_map.get(c["plate"], 99)
        c["p_theme_med"] = float(round(np.median(p_med_map[c["plate"]]), 2)) if c["plate"] in p_med_map else 0.0
        v18_t3_pen = -15.0 if (v18_dom_t3 and c["rk_theme"] >= 3) else 0.0
        c["v18_t3_pen"] = v18_t3_pen
        # 盘前已知的 V18 一超两弱第三题材扣15分与 S6.2 OH3 套牢扣分同步计入 static_tot 与 need_auc
        c["static_tot"] = round(float(c["s_prior_wk"] + c["s_q_base"] + c["climax_pen"] + v18_t3_pen + float(c.get("s62_oh_pen", 0.0))), 1)
        c["need_auc"] = int(max(0, np.ceil(tot_thr - c["static_tot"])))

    # V17 规则 γ: 前视滚动20日高开封板率传感器 (roll20_ho_zt)
    fb_hist = df[df["is_first_board"] & (~df["is_yizi"]) & df["d2_dt"].notna() & (df["d2_dt"] <= latest_dt)].copy()
    fb_hist["is_buyable_open"] = (fb_hist["d2_o_pct"] > -0.90) & (~fb_hist["d2_is_yizi"])
    daily_ho_records = []
    for d, grp in fb_hist.groupby("d2_dt"):
        mkt_open_avg = grp[grp["is_buyable_open"]]["d2_o_pct"].mean()
        p_ma5 = promo_ma5_map.get(d, 0.20)
        is_nuclear = bool(mkt_open_avg < 0.0)
        is_freeze = bool(p_ma5 < 0.13)
        buyable = grp[grp["is_buyable_open"]] if ((not is_nuclear) and (not is_freeze)) else grp.iloc[0:0]
        ho = buyable[buyable["d2_o_pct"] >= 0.055]
        n_ho = len(ho)
        rate_ho_zt = (ho["d2_is_zt"].sum() / n_ho) if n_ho > 0 else np.nan
        daily_ho_records.append({"date": d, "rate_ho_zt": rate_ho_zt})
    df_daily_s = pd.DataFrame(daily_ho_records).sort_values("date").reset_index(drop=True)
    df_daily_s["roll20_ho_zt"] = df_daily_s["rate_ho_zt"].shift(1).rolling(20, min_periods=5).mean().fillna(0.45)
    roll20_ho_zt = float(df_daily_s["roll20_ho_zt"].iloc[-1]) if len(df_daily_s) > 0 else 0.45

    candidates.sort(key=lambda x: (x["purifier_ok"] and x["s_prior_wk"] >= 38.0, x["static_tot"]), reverse=True)
    fb20_meta = _build_fb20_cln_pool(latest_dt, next_dt, patched_today, ths_name_map)

    cache_obj = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": "V20_FB20CLN_PROD_20261124",
        "xq_db_max_date": xq_db_max_date,
        "mkt20_zt_cnt": fb20_meta["mkt20_zt_cnt"],
        "fb20_cln_blocked_by_16": fb20_meta["fb20_cln_blocked_by_16"],
        "fb20_cln_pool": fb20_meta["fb20_cln_pool"],
        "d1_date": latest_dt,
        "next_dt": next_dt,
        "gap_days": gap_days,
        "is_monday": is_monday,
        "patched_today_from_tencent": patched_today,
        "plate_source": "THS_FALLBACK_UNVERIFIED" if used_ths_plate_fallback else "KPL_OFFICIAL",
        "used_ths_plate_fallback": used_ths_plate_fallback,
        "mkt_sentiment": {
            "d1_zt_cnt": zt_cnt,
            "d1_dt_cnt": dt_cnt,
            "d1_1to2_seal_rate": round(seal_r, 3),
            "d1_1to2_promo_ma5": round(promo5, 4),
            "roll20_ho_zt": round(roll20_ho_zt, 4),
            "tot_thr": tot_thr,
            "climax_pen": round(float(sc_climax_pen), 1),
        },
        "theme_structure": {
            "is_dominant_t1": is_dominant_t1,
            "dom_t1_plate": t1_plate,
            "is_melee": is_melee,
            "t1_med": round(t1_med, 2),
            "t2_med": round(t2_med, 2),
            "t3_med": round(t3_med, 2),
            "v18_dom_t3": v18_dom_t3,
            "t1_sz": t1_sz,
            "t2_sz": t2_sz,
            "t3_sz": t3_sz,
            "themes": {
                p: {
                    "p_theme_med": round(float(np.median(p_med_map[p])), 2),
                    "p_sz": p_sz_map.get(p, 0),
                    "rk_theme": rk_theme_map.get(p, 99)
                }
                for p in p_med_sorted
            }
        },
        "theme_board": theme_board,
        "candidates": candidates,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp_p = f"{CACHE_PATH}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(cache_obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, CACHE_PATH)

    if verbose:
        print(
            f"[build-cache] 基准首板日={latest_dt} -> 下一交易日={next_dt} (周一加分={is_monday}) | "
            f"题材数={len(theme_board)} | 首板候选={len(candidates)} "
            f"(净化全过且先验>=38分: {sum(1 for c in candidates if c['purifier_ok'] and c['s_prior_wk'] >= 38)}只) | "
            f"耗时={cache_obj['elapsed_sec']:.2f}s"
        )
        print_premarket(cache_obj)

    return cache_obj


def _auc_requirement_desc(need_auc: int) -> str:
    if need_auc <= 45:
        return f"竞价需>={need_auc}分：09:25高开+3.0%~+8.2%且拿板块竞价第1即可直接过线"
    if need_auc <= 55:
        return f"竞价需>={need_auc}分：09:25高开+4.0%~+8.2%且拿板块竞价第1即可过线"
    if need_auc <= 77:
        return f"竞价需>={need_auc}分：高开+4.0%~+8.2%拿板块第1 + 领先同题材第2名>=1%~2%(或全场前6)"
    if need_auc <= 97:
        return f"竞价需>={need_auc}分：高开+4.0%~+8.2%拿板块第1 + 全场前3 + 断层领先>=2%(接近满分97)"
    return f"竞价需>={need_auc}分(>满分97)：静态底分不足，除非板块其他票极端低开否则难达标"


def _check_cache_freshness_1to2(cache_obj: dict) -> str | None:
    d1_dt = str(cache_obj.get("d1_date") or "")[:10]
    try:
        sfc_latest = _s44_eng.get_sfc_calendar()[-1]
    except Exception:
        sfc_latest = ""
    if sfc_latest and d1_dt and d1_dt < sfc_latest:
        msg = f"[WARN] 1to2 缓存基准日 d1_date={d1_dt} 滞后于 SFC_PQ 最新收盘日 {sfc_latest}，请先重跑 --build-cache"
        sys.stderr.write(msg + "\n")
        return msg
    return None


def _calc_s62_oh_window(ao: np.ndarray, ah: np.ndarray, al: np.ndarray, ac: np.ndarray, amt: np.ndarray) -> dict[str, float]:
    """Compute strictly ws_date-terminated 20d OH3 overhead metrics (dd20_hl, runup_20d_hl, overhead_amt_ratio_20d)."""
    ws_c = float(ac[-1])
    max_h = float(np.max(ah))
    dd20_hl = (ws_c / max_h - 1.0) if (max_h > 0.0 and ws_c > 0.0) else 0.0
    min_cum = np.minimum.accumulate(al)
    valid_m = (min_cum > 0.0) & (ah > 0.0)
    runup_20d_hl = float(np.maximum(0.0, np.max(ah[valid_m] / min_cum[valid_m] - 1.0))) if np.any(valid_m) else 0.0
    ap_typ = (ao + ah + al + ac) * 0.25
    tot_amt = float(np.sum(amt))
    oh_amt = float(np.sum(amt[ap_typ > ws_c]))
    oh_ratio = float(oh_amt / tot_amt) if tot_amt > 1e-9 else 0.0
    return {
        "dd20_hl": dd20_hl,
        "runup_20d_hl": runup_20d_hl,
        "overhead_amt_ratio_20d": oh_ratio,
    }


def _calc_s62_oh_pen(dd20_hl: Any, runup_20d_hl: Any, oh_ratio_20d: Any) -> float:
    """S6.2 OH3 #1 nonlinear trap penalty: dd20_hl<-35% or (-35%<=dd20_hl<-25% & runup>=25% & oh20>=85%) -> -45.0."""
    if dd20_hl is None or pd.isna(dd20_hl):
        return 0.0
    dd_v = float(dd20_hl)
    if dd_v < -0.35:
        return -45.0
    if -0.35 <= dd_v < -0.25:
        if runup_20d_hl is not None and pd.notna(runup_20d_hl) and oh_ratio_20d is not None and pd.notna(oh_ratio_20d):
            if float(runup_20d_hl) >= 0.25 and float(oh_ratio_20d) >= 0.85:
                return -45.0
    return 0.0


def _attach_s62_overhead_1to2_if_missing(cands: list[dict], d1_dt: str, tot_thr: float | None = None) -> None:
    """Backfill OH3 #1 (dd20_hl, runup_20d_hl, overhead_amt_ratio_20d, s62_oh_pen) strictly < d1_dt if cache lacks fields."""
    if not cands:
        return
    need_c6 = sorted({
        str(c.get("c6") or "").zfill(6)
        for c in cands
        if ("s62_oh_pen" not in c) or (c.get("dd20_hl") is None) or (c.get("runup_20d_hl") is None) or (c.get("overhead_amt_ratio_20d") is None)
    })
    feat_by_c6: dict[str, dict[str, float]] = {}
    if need_c6 and d1_dt:
        sfc_pq = f"{SIM_DIR}/data/feature_store/stock_flow_chip_pit.parquet"
        try:
            if os.path.exists(sfc_pq):
                sfc = ds.dataset(sfc_pq, format="parquet").scanner(
                    columns=["date", "code6", "open", "high", "low", "close", "qfq_factor", "amt_yi"],
                    filter=(ds.field("code6").isin(need_c6)) & (ds.field("date") < d1_dt),
                ).to_table().to_pandas()
                if not sfc.empty:
                    sfc["date"] = sfc["date"].astype(str).str[:10]
                    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
                    sfc = sfc.sort_values(["code6", "date"], kind="mergesort")
                    for c6_k, grp in sfc.groupby("code6", sort=False):
                        w20 = grp.tail(20)
                        if len(w20) < 10:
                            continue
                        qf = np.where(w20["qfq_factor"].to_numpy(float) > 0, w20["qfq_factor"].to_numpy(float), 1.0)
                        feat_by_c6[c6_k] = _calc_s62_oh_window(
                            w20["open"].to_numpy(float) / qf,
                            w20["high"].to_numpy(float) / qf,
                            w20["low"].to_numpy(float) / qf,
                            w20["close"].to_numpy(float) / qf,
                            w20["amt_yi"].fillna(0.0).to_numpy(float),
                        )
        except Exception as _eo1:
            sys.stderr.write(f"[WARN] 1to2 OH3 SFC backfill error: {_eo1}\n")
        rem_c6 = [c6_k for c6_k in need_c6 if c6_k not in feat_by_c6]
        if rem_c6 and os.path.exists(A_DAILY_PATH):
            try:
                tks = [f"{c6_k}.SH" if c6_k.startswith("6") else f"{c6_k}.SZ" for c6_k in rem_c6]
                ad = ds.dataset(A_DAILY_PATH, format="parquet").scanner(
                    columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "amount"],
                    filter=(ds.field("ticker").isin(tks)) & (ds.field("date") < pd.Timestamp(d1_dt)),
                ).to_table().to_pandas()
                if not ad.empty:
                    ad["dt"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
                    ad["c6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
                    ad = ad.sort_values(["c6", "dt"], kind="mergesort")
                    for c6_k, grp in ad.groupby("c6", sort=False):
                        w20 = grp.tail(20)
                        if len(w20) < 10:
                            continue
                        cl = w20["close"].to_numpy(float)
                        acl = w20["adj_close"].to_numpy(float)
                        adjf = np.where((cl > 0) & np.isfinite(acl) & (acl > 0), acl / cl, 1.0)
                        feat_by_c6[c6_k] = _calc_s62_oh_window(
                            w20["open"].to_numpy(float) * adjf,
                            w20["high"].to_numpy(float) * adjf,
                            w20["low"].to_numpy(float) * adjf,
                            cl * adjf,
                            w20["amount"].fillna(0.0).to_numpy(float),
                        )
            except Exception as _eo2:
                sys.stderr.write(f"[WARN] 1to2 OH3 AD backfill error: {_eo2}\n")

    for c in cands:
        had_pen = "s62_oh_pen" in c
        c6_k = str(c.get("c6") or "").zfill(6)
        fb = feat_by_c6.get(c6_k, {})
        if c.get("dd20_hl") is None:
            if "dd20_hl" in fb:
                c["dd20_hl"] = round(float(fb["dd20_hl"]), 6)
            elif c.get("dd20_d0") is not None:
                c["dd20_hl"] = round(float(c["dd20_d0"]) - 1.0, 6)
        if c.get("runup_20d_hl") is None and "runup_20d_hl" in fb:
            c["runup_20d_hl"] = round(float(fb["runup_20d_hl"]), 6)
        if c.get("overhead_amt_ratio_20d") is None and "overhead_amt_ratio_20d" in fb:
            c["overhead_amt_ratio_20d"] = round(float(fb["overhead_amt_ratio_20d"]), 6)
        pen = _calc_s62_oh_pen(c.get("dd20_hl"), c.get("runup_20d_hl"), c.get("overhead_amt_ratio_20d"))
        c["s62_oh_pen"] = round(float(pen), 1)
        if not had_pen and pen != 0.0 and "static_tot" in c:
            c["static_tot"] = round(float(c["static_tot"]) + float(pen), 1)
            if tot_thr is not None:
                c["need_auc"] = int(max(0, np.ceil(float(tot_thr) - c["static_tot"])))


def _attach_a1_a4_1to2_if_missing(cands: list[dict], d1_dt: str, next_dt: str) -> None:
    if not cands:
        return
    # G_A4_18: 即使旧缓存已有 veto_a1_a4 字段或 d1_dt 缺失，也按 space_30d200 <= 18.0 强制复核收严
    for c in cands:
        sp10_c = c.get("space_10d100")
        sp30_c = c.get("space_30d200")
        va_upd = bool(
            c.get("veto_a1_a4", False)
            or c.get("zdjk_active", False)
            or (int(c.get("reg_letter_10d", 0) or 0) > 0)
            or (sp10_c is not None and float(sp10_c) <= 0.0)
            or (sp30_c is not None and float(sp30_c) <= 18.0)
        )
        if va_upd:
            c["veto_a1_a4"] = True
            c["gate_ok"] = False
            c["purifier_ok"] = False
    if not d1_dt or not any("veto_a1_a4" not in c for c in cands):
        return
    try:
        cal = _s44_eng.get_sfc_calendar()
        sfc_u = d1_dt if d1_dt in cal else max((d for d in cal if d <= d1_dt), default=cal[-1])
        bd = next_dt or d1_dt
        zm = _s44_eng.load_zdjk_pit(d1_dt, bd)
        rm = _s44_eng.load_reg_pit(sfc_u)
        am = {}
        try:
            am = _s44_eng.compute_abn_spaces_batch([c["c6"] for c in cands if c.get("c6")], sfc_u)
        except Exception as _eb:
            sys.stderr.write(f"[WARN] 1to2 compute_abn_spaces_batch failed: {_eb}; falling back per-code\n")
            for c in cands:
                c6_k = str(c.get("c6") or "").zfill(6)
                if c6_k:
                    try:
                        am[c6_k] = _s44_eng.compute_abn_spaces_with_reset(c6_k, sfc_u)
                    except Exception as _eo:
                        sys.stderr.write(f"[ERR] 1to2 A3/A4 fail-closed for {c6_k}: {_eo}\n")
                        am[c6_k] = {"space_10d100": 0.0, "space_30d200": 0.0, "a3_a4_error": str(_eo)}
        for c in cands:
            c6_k = str(c.get("c6") or "").zfill(6)
            za = bool(c6_k in zm)
            rl = int((rm.get(c6_k) or {}).get("reg_letter_10d", 0) or 0)
            ar = am.get(c6_k)
            sp10 = float(ar.get("space_10d100", 0.0)) if ar is not None else 0.0
            sp30 = float(ar.get("space_30d200", 0.0)) if ar is not None else 0.0
            va = bool(za or (rl > 0) or (sp10 <= 0.0) or (sp30 <= 18.0) or (ar is None) or bool(ar.get("a3_a4_error")))
            c.setdefault("zdjk_active", za)
            c.setdefault("reg_letter_10d", rl)
            c.setdefault("space_10d100", round(sp10, 2))
            c.setdefault("space_30d200", round(sp30, 2))
            c.setdefault("veto_a1_a4", va)
            if va:
                c["gate_ok"] = False
                c["purifier_ok"] = False
    except Exception as e:
        sys.stderr.write(f"[WARN] 1to2 A1..A4 补充核验异常: {e}\n")


def print_premarket(cache_obj: dict = None):
    t0 = time.time()
    if cache_obj is None:
        if not os.path.exists(CACHE_PATH):
            print("未找到盘后预缓存，请先运行 --build-cache")
            return
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache_obj = json.load(f)
    stale_warn = _check_cache_freshness_1to2(cache_obj)

    d1_date = cache_obj.get("d1_date", "")
    next_dt = cache_obj.get("next_dt", "")
    gap_days = cache_obj.get("gap_days", 1)
    is_monday = cache_obj.get("is_monday", gap_days >= 3)
    gen_at = cache_obj.get("generated_at", "")
    mkt = cache_obj.get("mkt_sentiment", {})
    themes = cache_obj.get("theme_board", [])
    cands = cache_obj.get("candidates", [])
    _attach_a1_a4_1to2_if_missing(cands, str(d1_date)[:10], str(next_dt)[:10])
    tot_thr = float(mkt.get("tot_thr", 304.8))
    _attach_s62_overhead_1to2_if_missing(cands, str(d1_date)[:10], tot_thr=tot_thr)

    d1_seal_rate = float(mkt.get("d1_1to2_seal_rate", 0.55))
    promo_ma5 = float(mkt.get("d1_1to2_promo_ma5", 0.20))
    roll20 = float(mkt.get("roll20_ho_zt", 0.45))
    climax_pen = float(mkt.get("climax_pen", 0.0))
    climax_str = f" [触发百股高潮扣{abs(climax_pen):.0f}分]" if climax_pen < 0 else ""
    gate_note = "【高潮次日保护已触发：门槛提至 329.8 分】" if tot_thr > 310 else "【常规生效门槛：304.8 分】"
    roll20_str = f"前视高开封板率 roll20_ho_zt={roll20*100:.1f}% -> " + ("【传感器触发弱开加重惩罚: <3.5%扣25分】" if roll20 < 0.45 else "常规弱开: <3.1%扣15分")
    wk_note = "【已识别周一/节后窗口：题材先验自动包含周一 +10 分，放宽子通道 mmon 就绪】" if is_monday else f"【常规交易日：{roll20_str}】"

    mkt20_cnt = int(cache_obj.get("mkt20_zt_cnt", 0))
    fb20_pool = cache_obj.get("fb20_cln_pool", [])
    fb20_blk = bool(cache_obj.get("fb20_cln_blocked_by_16", mkt20_cnt >= 16))
    fb20_note = f"昨日20cm涨停={mkt20_cnt}家" + ("(>=16不触发V20扣分)" if fb20_blk else f"(<16 | 清洁20cm首板池={len(fb20_pool)}只，若明早<= -3%>=2家则全池-25分)")
    print(f"=== 一进二生产主策略 V20 跨板协同版盘前预评分 (基准首板日: {d1_date} | 下一交易日: {next_dt} | 生成: {gen_at}) ===")
    if stale_warn:
        print(f"🚨 {stale_warn}")
    print(
        f"市场情绪底分项: D1涨停={mkt.get('d1_zt_cnt')}家{climax_str} | D1跌停={mkt.get('d1_dt_cnt')}家 | "
        f"D1一进二封板率={d1_seal_rate*100:.1f}% | 近5日自然晋级率MA5={promo_ma5*100:.1f}% | 生效总分门槛={tot_thr:.1f}分 {gate_note}\n"
        f"日期与跨板生态: 间隔 {gap_days} 天 {wk_note} | V20跨板信号: {fb20_note}"
    )
    if cache_obj.get("used_ths_plate_fallback"):
        print("🚨【未定稿硬警告】当前缓存使用的是同花顺临时板块兜底（开盘啦官方题材尚未同步），严禁作为终版预案，请于18:20后重跑 --sync-all！")
    if promo_ma5 < 0.13:
        print(f"⚠️ 近5日全市场一进二自然晋级率 {promo_ma5*100:.1f}% < 13.0%（极端冰点熔断线），明日严禁开仓！")

    theme_struct = cache_obj.get("theme_structure", {})
    if theme_struct.get("is_dominant_t1"):
        print(f"🔥【规则 α 预警】断层第一题材【{theme_struct.get('dom_t1_plate')}】领先显著，若该题材内无过线头名股，自动拦截第3题材标的")
    if theme_struct.get("is_melee"):
        print(f"⚔️【规则 β 预警】前三大题材势均力敌混战日 (极差<=15分且规模2~5家)，候选股必须卡全场竞价前二或具备公告硬催化/并购")
    if theme_struct.get("v18_dom_t3"):
        print(f"⚡【V18 规则预警】一超两弱独大局（T1中位>=65且领先T3>=35且T3<42），第三题材及以后标的已扣15分！")

    print("\n【一、今日题材热度 Top 10 打分表（净化纯洁分 sc_clean 排序）】")
    for t in themes[:10]:
        purifier_tags = []
        if t.get("is_event_basket"): purifier_tags.append("❌事件大筐拦截")
        if t.get("is_broad_ind"): purifier_tags.append("⚠️宽泛行业")
        if t.get("is_dying_pulse"): purifier_tags.append("❌退潮一日游脉冲拦截")
        if t.get("has_new_term"): purifier_tags.append("15日新词")
        if t.get("spark_bonus", 0) > 0: purifier_tags.append("星火+10")
        if t.get("has_2b_lead"): purifier_tags.append("连板龙在场")
        tag_str = f" [{' '.join(purifier_tags)}]" if purifier_tags else ""
        print(
            f"  #{t['elo_rk']:02d} {t['plate']:<10s} | 综合纯洁分={t['score']:6.1f} (主Elo={t['elo']:5.1f}) | "
            f"首板家数={t['sz']:2d} (一字={t['n_yizi']}) | 龙头={','.join(t.get('stocks', [])[:3])}{tag_str}"
        )

    valid_cands = [c for c in cands if c.get("purifier_ok") and (not c.get("veto_a1_a4", False)) and c.get("s_prior_wk", 0) >= (38.0 if is_monday else 45.0)]
    valid_cands.sort(key=lambda x: x["static_tot"], reverse=True)
    print(
        f"\n【二、过硬门槛且题材纯洁候选股盘前预评分排行（共 {len(valid_cands)} 只，当前生效门槛: {tot_thr:.1f} 分）】"
    )
    for i, c in enumerate(valid_cands, 1):
        tags = []
        if c.get("is_pioneer_word"): tags.append("破冰先锋词+15")
        elif c.get("has_new_term"): tags.append("先锋新词+12")
        elif c.get("own_new"): tags.append("专属新词+8")
        if c.get("is_tech"): tags.append("前沿科技+12")
        if c.get("is_ma"): tags.append("重组/合同+18")
        if c.get("notice_hard"): tags.append("硬催化+18")
        if c.get("clean_brk60"): tags.append("60日平台首突+24")
        if c.get("is_ht"): tags.append("首板硬换手+5")
        if c.get("has_ir"): tags.append("机构调研+5")
        if c.get("d1_tightness", 0) >= 37.0: tags.append(f"早盘紧封{c['d1_tightness']:.0f}")
        if c.get("name_pen", 0.0) < 0: tags.append("❌硬科技纯外行-20")
        if c.get("climax_pen", 0.0) <= -15.0: tags.append("百股高潮扣15分")
        elif c.get("climax_pen", 0.0) <= -10.0: tags.append("百股高潮扣10分")
        if c.get("v18_t3_pen", 0.0) < 0: tags.append(f"V18一超两弱T3扣{abs(c['v18_t3_pen']):.0f}分")
        if c.get("s62_oh_pen", 0.0) < 0:
            _dd_s = f"{c['dd20_hl']*100:+.1f}%" if c.get("dd20_hl") is not None else "N/A"
            _ru_s = f"{c['runup_20d_hl']*100:+.1f}%" if c.get("runup_20d_hl") is not None else "N/A"
            _oh_s = f"{c['overhead_amt_ratio_20d']*100:.1f}%" if c.get("overhead_amt_ratio_20d") is not None else "N/A"
            tags.append(f"OH3重套扣{abs(c['s62_oh_pen']):.0f}分(dd20={_dd_s},ru20={_ru_s},oh20={_oh_s})")
        if c.get("mcap", 0.0) > 90.0: tags.append("若今早同板块出伴生一字将触发V18大票扣25分")
        if c.get("lhb_bad_seat"): tags.append("❌龙虎榜拉萨/一日游席位")
        elif (
            c.get("rk_theme") in (2, 3)
            and c.get("xq_cnt_pre", 0) < 4
            and c.get("pos20_d0", 0.5) <= 0.40
            and (c.get("notice_hard") or c.get("is_ma") or c.get("is_pioneer_word") or c.get("has_new_term") or c.get("own_new"))
        ):
            tags.append(f"V19暗牌低位候补预备(T{c['rk_theme']},xq={c.get('xq_cnt_pre',0)},pos20={c.get('pos20_d0',0):.2f})")
        tag_str = f" [{','.join(tags)}]" if tags else ""
        req_desc = _auc_requirement_desc(c["need_auc"])
        c_pen_str = f"+高潮{c['climax_pen']:.0f}" if c.get("climax_pen", 0.0) < 0 else ""
        v18_t3_str = f"+T3扣{abs(c.get('v18_t3_pen', 0.0)):.0f}" if c.get("v18_t3_pen", 0.0) < 0 else ""
        oh3_str = f"+OH3扣{abs(c.get('s62_oh_pen', 0.0)):.0f}" if c.get("s62_oh_pen", 0.0) < 0 else ""
        dd20_pct_s = f"{c['dd20_hl']*100:+.1f}%" if c.get("dd20_hl") is not None else f"{(c['dd20_d0']-1.0)*100:+.1f}%"
        print(
            f"  {i:02d}. {c['ticker']} {c['name']:<6s} | {c['plate']:<8s}(#{c['elo_rk']} sub_elo={c.get('s_elo', c['elo']):.1f}) | "
            f"静态总分={c['static_tot']:5.0f} (题材={c['s_prior_wk']:3.0f} + 筹码={c['s_q_base']:4.0f}{c_pen_str}{v18_t3_str}{oh3_str}) | "
            f"市值={c['mcap']:5.1f}亿 换手={c['to']:4.1f}% 回撤dd20={dd20_pct_s}{tag_str}\n"
            f"      └─ {req_desc}"
        )

    print("\n【一进二 V20 现行定版离场铁律 (含 M1_day3_relay_exempt 对偶升级)】")
    print("  1. 买入日未封板：收红且次日 09:25 集合竞价高开 >= +0.5% (且非一字跌停) 才留仓博弱转强；低开或收绿或次日高开不足 0.5%，次日 09:25 集合竞价直接全清！")
    print("  2. 买入日封死二板 (或弱转强封板后)：第 3 天起，只在 10:30 看一眼分时线：")
    print("     - 若 10:30 封死涨停：洗盘不动；但若 14:30 之后炸板，抢跑清仓；若收盘封住则继续持有；")
    print("     - 【M1_day3_relay_exempt】封死二板次日 (D3) 若开盘落入 [-6.5%, +2.5%] 且盘前雪球 < 4 帖、二板封成比 < 25% (或缺失)，豁免 10:30 破分时均价线卖出，留至 15:00 未封清仓 (防暗牌接力洗盘震飞)；")
    print("     - 若 10:30 未封板且跌破分时均价线 (VWAP) 且不满足上述 M1 豁免：10:35 立即全卖离场；")
    print("     - 若 10:30 站上分时均价线：拿至收盘 (若收盘未封板且未触发免死则 15:00 收盘清仓；满 3 板断板且收涨 >= +2% 免死多拿 1 天)。")
    print(f"[premarket] 读取打印耗时={time.time()-t0:.3f}s")


def _annotate_1to2_wide_k1_and_cf(
    df: pd.DataFrame,
    cache_obj: dict,
    is_monday: bool,
    tot_thr: float,
    nuclear_halt: bool,
    promo_freeze: bool,
    tot_v18_mask: pd.Series,
    pass_l3: pd.Series,
    pass_nd: pd.Series,
    o_ok: pd.Series,
) -> pd.DataFrame:
    """Annotate counterfactual score gaps, edge labels, and independent k=1 wide fallback (S12_open_hi85/S12_to_hi20/S12_sp40/S12_tight36)."""
    _ts = cache_obj.get("theme_structure", {})
    is_dominant_t1 = bool(_ts.get("is_dominant_t1", False))
    dom_t1_plate = str(_ts.get("dom_t1_plate", "") or "")
    is_melee = bool(_ts.get("is_melee", False))
    t1_has_passed = bool((df.loc[tot_v18_mask, "plate"] == dom_t1_plate).any()) if (is_dominant_t1 and tot_v18_mask.any()) else False

    sp_min = 38.0 if is_monday else 45.0
    a14_ok_s = ~df["veto_a1_a4"].fillna(False).astype(bool) if "veto_a1_a4" in df.columns else pd.Series(True, index=df.index)
    if "space_30d200" in df.columns:
        a14_ok_s = a14_ok_s & (df["space_30d200"].fillna(200.0).astype(float) > 18.0)
    if "space_10d100" in df.columns:
        a14_ok_s = a14_ok_s & (df["space_10d100"].fillna(100.0).astype(float) > 0.0)
    common_ok_s = (df["is_buyable_open"].astype(bool) & a14_ok_s) if (not nuclear_halt and not promo_freeze) else pd.Series(False, index=df.index)

    xq_s = df["xq_cnt_pre"].fillna(0).astype(int) if "xq_cnt_pre" in df.columns else pd.Series(0, index=df.index)
    lhb_bad_s = df["lhb_bad_seat"].fillna(False).astype(bool) if "lhb_bad_seat" in df.columns else pd.Series(False, index=df.index)

    wide_ok_l, k_wide_l, wide_tags_l, wide_sc_l, wide_trk_l, wide_blk_l = [], [], [], [], [], []
    cf_gap_l, edge_lbl_l = [], []

    for idx in df.index:
        r = df.loc[idx]
        ok_n = bool(r["ok"])
        tot_v = float(r["tot"])
        nt3_v = float(r.get("tot_no_t3", tot_v))
        o_pct = float(r["o_pct"])
        to_v = float(r.get("to", 0.0) or 0.0)
        sp_v = float(r.get("s_prior_wk", 0.0) or 0.0)
        tg_v = float(r.get("d1_tightness", 0.0) or 0.0)
        gap_v = round(float(tot_thr) - tot_v, 1)
        cf_gap_l.append(gap_v)

        gate_ok_v = bool(r.get("gate_ok", False)) and bool(a14_ok_s.loc[idx])
        c_ok = bool(common_ok_s.loc[idx]) and gate_ok_v
        pur_base = c_ok and bool(r["pass_l1"]) and bool(r["pass_l2"]) and bool(r["pass_ac"])
        p_l3 = bool(pass_l3.loc[idx])
        p_nd = bool(pass_nd.loc[idx])
        o_ok_v = bool(o_ok.loc[idx])
        rk_t = int(r.get("rk_theme", 99) or 99)
        tbrk = int(r.get("true_buy_rk", 99) or 99)
        m_rk = int(r.get("mkt_open_rk", 99) or 99)
        p_sz = int(r.get("p_sz", 0) or 0)
        cat_v = bool(r.get("notice_hard") or r.get("is_ma") or r.get("is_pioneer_word") or r.get("has_new_term") or r.get("own_new"))

        if ok_n:
            edge_lbl_l.append("")
        elif float(r.get("open_p", 0.0) or 0.0) <= 0.0:
            edge_lbl_l.append("待09:25")
        else:
            n_fail = (
                int(not c_ok)
                + int(not (bool(r["pass_l1"]) and bool(r["pass_l2"]) and bool(r["pass_ac"])))
                + int(not bool(r["p_tight"]))
                + int(not p_l3)
                + int(not p_nd)
                + int(not o_ok_v)
                + int(sp_v < sp_min)
            )
            if n_fail == 0 and gap_v <= 5.0:
                edge_lbl_l.append(f"★真卡边(门全过,差{gap_v:+.1f}分)")
            elif n_fail == 1 and gap_v <= 0.0:
                edge_lbl_l.append(f"★真卡边(分够{tot_v:.1f}>={tot_thr:.1f},单门拦)")
            else:
                edge_lbl_l.append(f"非卡边(差{gap_v:+.1f}分,拦{n_fail}门)")

        if ok_n:
            wide_ok_l.append(False); k_wide_l.append(0); wide_tags_l.append("")
            wide_sc_l.append(round(tot_v, 1)); wide_trk_l.append(""); wide_blk_l.append("")
            continue

        hits = []
        if (not is_monday) and (0.078 < o_pct <= 0.085):
            hits.append("S12_open_hi85")
        if 18.0 < to_v <= 20.0:
            hits.append("S12_to_hi20")
        if (not is_monday) and (40.0 <= sp_v < 45.0):
            hits.append("S12_sp40")
        if 36.0 <= tg_v < 37.0:
            hits.append("S12_tight36")

        kw = len(hits)
        tags_s = "|".join(hits)
        k_wide_l.append(kw)
        wide_tags_l.append(tags_s)

        struct_ok = (
            pur_base and p_l3 and p_nd
            and not (is_dominant_t1 and (not t1_has_passed) and rk_t == 3)
            and not (is_melee and not ((m_rk <= 2) or bool(r.get("notice_hard")) or bool(r.get("is_ma"))))
        )
        # m_t2 does not depend on pass_l1/pass_ac/pass_l3/pass_nd
        mt2_base = (
            c_ok and (p_sz == 1) and cat_v and (0.035 <= o_pct <= 0.078)
            and (m_rk <= 3) and bool(r["pass_l2"])
            and ((float(r.get("dd20_d0", 1.0)) <= 0.88) or bool(r.get("clean_brk60")))
        )
        fb_base = (
            pur_base and p_l3 and p_nd
            and (rk_t in (2, 3)) and (tbrk == 1)
            and (int(xq_s.loc[idx]) < 4) and (float(r.get("pos20_d0", 0.5) if pd.notna(r.get("pos20_d0")) else 0.5) <= 0.40)
            and cat_v and (not bool(lhb_bad_s.loc[idx]))
        )

        # S5.0: all 20 main-portfolio wide_k1 rules retired (Pure Narrow Only); preserve cf_gap / edge_label
        wide_ok_l.append(False)
        wide_sc_l.append(round(tot_v, 1))
        wide_trk_l.append("")
        wide_blk_l.append("")
        continue

    df["wide_ok"] = wide_ok_l
    df["k_wide"] = k_wide_l
    df["wide_tags"] = wide_tags_l
    df["wide_score"] = wide_sc_l
    df["wide_track"] = wide_trk_l
    df["wide_block_reason"] = wide_blk_l
    df["cf_gap"] = cf_gap_l
    df["edge_label"] = edge_lbl_l
    return df


def _resolve_monday_and_gap(cache_obj: dict) -> tuple[bool, int]:
    """优先使用缓存自带的 next_dt / is_monday / gap_days；仅当缓存缺失时才回退系统日期，防周末看旧缓存误判周一。"""
    d1_dt_str = str(cache_obj.get("d1_date") or "")[:10]
    next_dt_str = str(cache_obj.get("next_dt") or "")[:10]
    raw_gap = cache_obj.get("gap_days")
    raw_mon = cache_obj.get("is_monday")

    gap_days: int | None = None
    if raw_gap is not None:
        try:
            gap_days = int(raw_gap)
        except Exception:
            gap_days = None

    if gap_days is None and next_dt_str and d1_dt_str:
        try:
            gap_days = max(1, (datetime.date.fromisoformat(next_dt_str) - datetime.date.fromisoformat(d1_dt_str)).days)
        except Exception:
            gap_days = None

    if raw_mon is not None:
        is_mon = bool(raw_mon)
        if gap_days is None:
            gap_days = 3 if is_mon else 1
        return is_mon, gap_days

    if next_dt_str:
        try:
            nxt_d = datetime.date.fromisoformat(next_dt_str)
            if gap_days is None:
                gap_days = 3 if nxt_d.weekday() == 0 else 1
            return (nxt_d.weekday() == 0) or (gap_days >= 3), gap_days
        except Exception as _eg1:
            sys.stderr.write(f"[WARN] 1to2 monday gap calc failed ({d1_dt_str}->{next_dt_str}): {_eg1}\n")

    if gap_days is not None:
        return (gap_days >= 3), gap_days

    today_d = datetime.date.today()
    try:
        d1_d = datetime.date.fromisoformat(d1_dt_str) if d1_dt_str else today_d
        fb_gap = (today_d - d1_d).days if today_d > d1_d else 1
    except Exception:
        fb_gap = 1
    return (fb_gap >= 3), fb_gap


def check_live(mock_open: str = ""):
    t0 = time.time()
    if not os.path.exists(CACHE_PATH):
        print("未找到盘后预缓存，请先运行 --build-cache")
        return
    with open(CACHE_PATH, encoding="utf-8") as f:
        cache_obj = json.load(f)
    stale_warn = _check_cache_freshness_1to2(cache_obj)
    if stale_warn:
        print(f"🚨 {stale_warn}")
    cands = cache_obj.get("candidates", [])
    if not cands:
        print("今日无符合条件的一进二候选。")
        return
    _attach_a1_a4_1to2_if_missing(cands, str(cache_obj.get("d1_date") or "")[:10], str(cache_obj.get("next_dt") or "")[:10])
    _attach_s62_overhead_1to2_if_missing(cands, str(cache_obj.get("d1_date") or "")[:10], tot_thr=float((cache_obj.get("mkt_sentiment") or {}).get("tot_thr", 304.8)))

    mock_map = {}
    if mock_open:
        for pair in mock_open.split(","):
            if "=" in pair:
                k_m, v_m = pair.split("=", 1)
                mock_map[k_m.strip().zfill(6)] = float(v_m.strip())

    d1_dt_str = cache_obj.get("d1_date", "")
    is_monday, gap_days = _resolve_monday_and_gap(cache_obj)

    mkt = cache_obj.get("mkt_sentiment", {})
    d1_seal_rate = float(mkt.get("d1_1to2_seal_rate", 0.55))
    promo_ma5 = float(mkt.get("d1_1to2_promo_ma5", 0.20))
    d1_zt_cnt = int(mkt.get("d1_zt_cnt", 50))
    # 修复高潮扣分 fallback 漏项：无论走缓存 climax_pen 还是 fallback 重算，「前日非ST涨停 >=100家扣15分（95~99家扣10分）」与「前日一进二封板率 >=80% 再扣10分」两项 100% 严格一致
    fallback_climax_pen = (-15.0 if d1_zt_cnt >= 100 else (-10.0 if d1_zt_cnt >= 95 else 0.0)) - (10.0 if d1_seal_rate >= 0.80 else 0.0)
    sc_climax_pen = float(mkt.get("climax_pen", fallback_climax_pen))
    climax_note = f" (触发高潮扣{abs(sc_climax_pen):.0f}分)" if sc_climax_pen < 0 else ""
    tot_thr = float(mkt.get("tot_thr", 329.8 if d1_seal_rate > 0.75 else 304.8))
    gate_note = "【高潮次日保护触发：门槛 329.8 分】" if tot_thr > 310 else "【常规门槛：304.8 分】"

    promo_freeze = False
    if promo_ma5 < 0.13:
        promo_freeze = True
        print(f"⚠️ 近5日全市场一进二自然晋级率 {promo_ma5*100:.1f}% < 13.0%（极端冰点熔断线），全天空仓")

    fb20_codes = [] if cache_obj.get("fb20_cln_blocked_by_16", False) else [str(x["c6"]).zfill(6) for x in cache_obj.get("fb20_cln_pool", [])]
    all_q_c6 = sorted(set([c["c6"] for c in cands] + fb20_codes))
    q_codes = [("sh" + x if x.startswith("6") else "sz" + x) for x in all_q_c6]
    live = {}
    try:
        for i_b in range(0, len(q_codes), 80):
            batch = q_codes[i_b:i_b + 80]
            with _NO_PROXY_OPENER.open("http://qt.gtimg.cn/q=" + ",".join(batch), timeout=5) as resp_q:
                txt = resp_q.read().decode("gbk", errors="ignore")
            for ln in txt.strip().splitlines():
                if '="' not in ln:
                    continue
                k, v = ln.split('="', 1)
                p = v.strip('";').split("~")
                if len(p) > 35:
                    dt8 = str(p[30]).strip()[:8] if len(p) > 30 else ""
                    q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
                    op = float(p[5] or 0) or float(p[9] or 0) or float(p[3] or 0)
                    lp = float(p[34] or 0) or op
                    live[k[-6:]] = {
                        "name": p[1],
                        "pre": float(p[4] or 0),
                        "open": op,
                        "high": float(p[33] or 0),
                        "low": lp,
                        "cur": float(p[3] or 0),
                        "q_dt": q_dt,
                    }
    except Exception as e:
        if not mock_map:
            raise
        sys.stderr.write(f"[WARN] 腾讯实时行情拉取异常，启用 --mock-open 模拟: {e}\n")

    for c in cands:
        c6_k = c["c6"]
        lv = live.get(c6_k, {})
        q_dt_chk = lv.get("q_dt", "")
        pre = float(c["pre_c"]) if (c6_k in mock_map or (d1_dt_str and q_dt_chk and q_dt_chk <= d1_dt_str)) else (lv.get("pre") or c["pre_c"])
        if c6_k in mock_map:
            op_pct = float(mock_map[c6_k])
            op = round(pre * (1.0 + op_pct), 2)
            lp = op
            hp = op
            cp = op
        else:
            q_dt_lv = lv.get("q_dt", "")
            if d1_dt_str and q_dt_lv and q_dt_lv <= d1_dt_str:
                op, lp, hp, cp, op_pct = 0.0, 0.0, 0.0, lv.get("cur", 0), -0.99
            else:
                op = lv.get("open", 0)
                lp = lv.get("low", op)
                hp = lv.get("high", 0)
                cp = lv.get("cur", 0)
                op_pct = (op / pre - 1.0) if (op > 0 and pre > 0) else -0.99
        c["o_pct"] = op_pct
        c["open_p"] = op
        c["high_p"] = hp
        c["cur_p"] = cp
        zt_p = float(np.floor(pre * 1.10 * 100 + 0.5) / 100)
        c["zt_p"] = zt_p
        c["d2_is_yizi"] = bool(op > 0 and op >= zt_p - 0.01 and lp >= zt_p - 0.01)
        c["is_buyable_open"] = bool(c.get("gate_ok", False) and op > 0 and op < zt_p - 0.005)
        c["trig_p"] = min(zt_p, max(round(op * 1.012, 2), round(pre * 1.065, 2))) if op > 0 else zt_p

    df = pd.DataFrame(cands)
    valid_opens = df[df["open_p"] > 0]["o_pct"]
    prev_zt_auc_avg = float(valid_opens.mean()) if len(valid_opens) > 0 else 0.0
    is_partial_mock = bool(mock_map) and (len(valid_opens) < max(3, int(len(df) * 0.5))) and (len(valid_opens) <= len(mock_map))
    nuclear_halt = False
    if (not is_partial_mock) and len(valid_opens) > 0 and prev_zt_auc_avg < 0.0:
        nuclear_halt = True
        print(f"⚠️ 今日昨日首板竞价均值 {prev_zt_auc_avg*100:+.2f}% < 0%，触发核按钮保护，全天空仓")
    elif is_partial_mock and len(valid_opens) > 0 and prev_zt_auc_avg < 0.0:
        print(f"[模拟提示] 局部 --mock-open ({len(valid_opens)}/{len(df)}只) 均值 {prev_zt_auc_avg*100:+.2f}%<0%，不误触全场核按钮熔断")

    # 兜底：若缓存中尚未包含 name_pen，动态读取证监会行业补充计算
    if "name_pen" not in df.columns:
        csrc_map = load_csrc_ind_map(target_dt=cache_obj.get("next_dt", ""))
        name_pens = []
        for r_cand in df.to_dict("records"):
            c6_t = str(r_cand["c6"])
            cs_ind = str(csrc_map.get(c6_t, ""))
            cs_sec = cs_ind[:3] if cs_ind else "UNK"
            ht = bool(re.search(r"(?:机器人|减速器|工业母机|芯片|半导体|光通信|算力|人工智能|AI|软件|信创|华为|消费电子|PCB|通信|数据|数字|智能驾驶|无人驾驶)", str(r_cand.get("plate", ""))))
            hm = bool(r_cand.get("notice_hard") or r_cand.get("is_ma"))
            is_out = bool(ht and (cs_sec in CSRC_PURE_OUTSIDER) and (not hm))
            name_pens.append(-20.0 if is_out else 0.0)
        df["name_pen"] = name_pens
    else:
        df["name_pen"] = df["name_pen"].fillna(0.0)

    # 1. 前排锁筹数 (front_lock_cnt) 与全场一字数 (mkt_yizi_cnt)
    is_front_lock = df["d2_is_yizi"] | (
        (not is_monday) & (df["o_pct"] > 0.078)
    ) | (
        is_monday & (df["o_pct"] > 0.088)
    )
    df["_is_front_lock"] = is_front_lock.astype(int)
    df["front_lock_cnt"] = df.groupby("plate")["_is_front_lock"].transform("sum")
    df["plate_d2_yizi_cnt"] = df.groupby("plate")["d2_is_yizi"].transform("sum")
    mkt_yizi_cnt = int(df["d2_is_yizi"].sum())
    df["mkt_yizi_cnt"] = mkt_yizi_cnt

    # 2. 真实可买窗口内部排换手名次 (true_buy_rk)
    in_std_buy_win = df["is_buyable_open"] & (
        (is_monday & df["o_pct"].between(0.020, 0.088))
        | ((not is_monday) & df["o_pct"].between(0.022, 0.078))
    )
    df["_true_buy_o"] = np.where(in_std_buy_win, df["o_pct"], -9.99)
    df["true_buy_rk"] = df.groupby("plate")["_true_buy_o"].rank(ascending=False, method="min")

    df["_buy_o"] = np.where(df["is_buyable_open"], df["o_pct"], -9.99)
    df["mkt_open_rk"] = df["_buy_o"].rank(ascending=False, method="min")
    df["theme_open_rk"] = df.groupby("plate")["_buy_o"].rank(ascending=False, method="min")
    df["subbranch_rk"] = df.groupby(["plate", "r_short"])["_buy_o"].rank(ascending=False, method="min")
    p2 = df.groupby("plate")["_buy_o"].transform(lambda s: s.nlargest(2).iloc[-1] if (s > -1.0).sum() >= 2 else -0.05)
    df["open_lead"] = np.where(df["true_buy_rk"] == 1, df["o_pct"] - p2, 0.0)

    # 3. 真实排位奖励加分 (基于 true_buy_rk)
    has_sub = (df["p_sz"] >= 8) & (df["r_short"] != df["plate"]) & (df["r_short"] != "其他") & (df["r_short"] != "")
    rk_bon = np.where(
        df["true_buy_rk"] == 1, 35.0,
        np.where(has_sub & (df["subbranch_rk"] == 1), 24.0, np.where(df["true_buy_rk"] == 2, 8.0, -25.0))
    )

    # 4. 前排一字细颗粒度阶梯打分 (yizi_gran) (V17 剪除规则 2: 去掉普通独苗一字榜首 +5.0 与次席 -10.0，保留黄金共振 +8.0)
    is_super_wave = (df["rk_theme"] == 1) & (df["p_sz"] >= 8) & (df["true_buy_rk"] == 1)
    has_ma_hard = df["notice_hard"] | df["is_ma"]
    flc = df["front_lock_cnt"]
    tbrk = df["true_buy_rk"]
    myz = df["mkt_yizi_cnt"]

    yizi_gran = np.select(
        [
            (flc == 1) & (tbrk == 1) & np.isin(myz, [1, 2]),
            (flc == 1) & (tbrk == 1),
            (flc == 1) & (tbrk >= 2),
            (flc >= 2) & is_super_wave,
            (flc == 2) & (~is_super_wave),
            (flc >= 3) & (~is_super_wave),
            (flc == 0) & (myz == 0) & (~has_ma_hard),
        ],
        [8.0, 0.0, 0.0, 5.0, -15.0, -22.0, -5.0],
        default=0.0,
    )
    df["yizi_gran"] = yizi_gran

    auc_bonus = (
        rk_bon
        + np.where(df["mkt_open_rk"] <= 3, 20.0, np.where(df["mkt_open_rk"] <= 6, 12.0, 0.0))
        + np.where(df["open_lead"] >= 0.020, 22.0, np.where(df["open_lead"] >= 0.010, 12.0, 0.0))
        + np.where(df["plate_d2_yizi_cnt"] >= 1, 10.0, 0.0)
        + np.where(df["o_pct"].between(0.040, 0.082), 20.0, np.where(df["o_pct"].between(0.018, 0.040), 12.0, 0.0))
    )

    wk_add = 10.0 if is_monday else 0.0
    roll20_ho_zt = float(mkt.get("roll20_ho_zt", 0.45))
    if is_monday:
        weak_pen = 0.0
    else:
        # V17 规则 γ: 前视滚动20日高开封板率传感器
        if roll20_ho_zt < 0.45:
            weak_pen = np.where(df["o_pct"] < 0.035, -25.0, 0.0)
        else:
            weak_pen = np.where(df["o_pct"] < 0.031, -15.0, 0.0)

    # 汇流：yizi_gran 50% 进先验 / 50% 进量化，name_pen 扣进先验 (S4.4 Wave 2A 清理: 移除0贡献死项 notice_bad -35)
    df["s_prior_wk"] = df["s_prior_dual"] + df.apply(
        lambda r: (15.0 if (r["is_pioneer_word"] or r["has_new_term"] or r["own_new"] or r["sub_cluster_cnt"] >= 2) else 0.0)
        + (10.0 if r["s_elo"] >= 105.0 else (-10.0 if r["s_elo"] <= 95.0 else 0.0)), axis=1
    ) + wk_add + df["name_pen"] + yizi_gran * 0.5

    df["s_quant"] = df["s_q_base"] + auc_bonus + weak_pen + yizi_gran * 0.5
    df["climax_pen"] = sc_climax_pen
    df["tot"] = df["s_prior_wk"] + df["s_quant"] + sc_climax_pen
    # V18 纯打分 (2026-11-13 Buwen 批准，五年95笔/68.4%/320.36倍/回撤13.3%)
    # ① 拆掉「板块有一字且市值>90亿」一刀斩，改扣25分
    v18_cap_pen = np.where((df["plate_d2_yizi_cnt"] >= 1) & (df["mcap"] > 90.0), -25.0, 0.0)
    # ② 一超两弱独大局：第三题材及以后扣15分 (T1中位>=65 且 领先T3>=35 且 T3<42)
    _ts = cache_obj.get("theme_structure", {})
    _t1m, _t3m = float(_ts.get("t1_med", 0.0)), float(_ts.get("t3_med", 0.0))
    v18_dom_t3 = (_t1m >= 65.0) and (_t1m - _t3m >= 35.0) and (_t3m < 42.0)
    v18_t3_pen = np.where(v18_dom_t3 & (df["rk_theme"] >= 3), -15.0, 0.0)
    fb20_cln_cnt, v20_fb20_pen, fb20_hits = _eval_fb20_cln_penalty(cache_obj, live, mock_map, d1_dt_str)
    df["v18_pen"] = v18_cap_pen + v18_t3_pen
    df["v20_fb20_pen"] = v20_fb20_pen
    df["s62_oh_pen"] = [
        _calc_s62_oh_pen(
            r_oh.get("dd20_hl"),
            r_oh.get("runup_20d_hl"),
            r_oh.get("overhead_amt_ratio_20d"),
        )
        for r_oh in df.to_dict("records")
    ]
    df["tot"] = df["tot"] + df["v18_pen"] + v20_fb20_pen + df["s62_oh_pen"]

    p_sum = df.groupby("plate")["o_pct"].transform("sum")
    p_cnt = df.groupby("plate")["o_pct"].transform("count")
    peers_avg = np.where(p_cnt > 1, (p_sum - df["o_pct"]) / (p_cnt - 1), 0.0)
    p_avg = p_sum / np.maximum(p_cnt, 1)
    df["_hi_o"] = (df["o_pct"] >= 0.020).astype(int)
    hi_cnt = df.groupby("plate")["_hi_o"].transform("sum")

    pass_l3 = (p_cnt <= 1) | ((peers_avg >= -0.010) & ((p_avg >= -0.005) | (hi_cnt >= 2)))
    pass_nd = (~((df["p_sz"] >= 2) & (df["true_buy_rk"] >= 3))) & (~((df["plate_d2_yizi_cnt"] >= 1) & (df["d1_tightness"] < 15.0)))
    a14_ok = ~df["veto_a1_a4"].fillna(False).astype(bool) if "veto_a1_a4" in df.columns else pd.Series(True, index=df.index)
    common_ok = (df["is_buyable_open"] & a14_ok) if (not nuclear_halt and not promo_freeze) else pd.Series(False, index=df.index)

    o_ok = df["o_pct"].between(0.020, 0.088) if is_monday else df["o_pct"].between(0.022, 0.078)
    # V17 剪除规则 4: 去掉主通道与周一通道 s_quant >= 150.0 / 145.0 单项限制
    m_t1 = common_ok & o_ok & (df["s_prior_wk"] >= 45.0) & (df["tot"] >= tot_thr) & df["purifier_ok"] & pass_l3 & pass_nd
    m_t2 = common_ok & (df["p_sz"] == 1) & (df["is_pioneer_word"] | df["has_new_term"] | df["own_new"] | df["notice_hard"] | df["is_ma"]) & df["o_pct"].between(0.035, 0.078) & (df["mkt_open_rk"] <= 3) & df["pass_l2"] & df["p_tight"] & ((df["dd20_d0"] <= 0.88) | df["clean_brk60"])
    mm = m_t1 | m_t2

    if is_monday:
        mmon = common_ok & df["o_pct"].between(0.015, 0.090) & (df["s_prior_wk"] >= 38.0) & (df["tot"] >= tot_thr) & df["purifier_ok"] & pass_l3 & pass_nd
        tot_v18 = mm | (mmon & (~mm))
    else:
        tot_v18 = mm

    # V19 第3顺位候补轨 fb_dom295_dark_lowpos_fallback:
    # 仅在 V18 主轨与周一通道无票过线时，第 2/3 主线可买竞价头名 (true_buy_rk==1) 暗牌低位硬催化去T3压制>=295.0触发
    df["tot_no_t3"] = df["tot"] - v18_t3_pen
    xq_pre_s = df["xq_cnt_pre"].fillna(0) if "xq_cnt_pre" in df.columns else pd.Series(0, index=df.index)
    lhb_bad_s = df["lhb_bad_seat"].fillna(False) if "lhb_bad_seat" in df.columns else pd.Series(False, index=df.index)
    cat_ok = df["notice_hard"] | df["is_ma"] | df["is_pioneer_word"] | df["has_new_term"] | df["own_new"]
    fb_dom295 = (
        (~tot_v18) & common_ok & o_ok & df["purifier_ok"] & pass_l3 & pass_nd
        & df["rk_theme"].isin([2, 3]) & (df["true_buy_rk"] == 1)
        & (xq_pre_s < 4) & (df["pos20_d0"].fillna(0.5) <= 0.40)
        & cat_ok & (~lhb_bad_s)
        & (df["tot_no_t3"] >= 295.0)
    )
    tot_mask = tot_v18 | fb_dom295
    df["fb_dom295"] = fb_dom295
    df["track_label"] = np.where(mm, "V18主轨", np.where(tot_v18, "周一通道", np.where(fb_dom295, "V19暗牌候补fb_dom295", "")))
    df["rank_sv"] = np.where(mm, df["tot"] + 1000.0, np.where(tot_v18, df["tot"], df["tot"] - 500.0))

    # 防篡位判定：若主线在场(rk_theme==1)，但头名标的属于第4名以后冷门题材，全天空仓
    if tot_mask.any():
        sub_ok = df[tot_mask]
        if (sub_ok["rk_theme"] == 1).any():
            top1_rk = sub_ok.sort_values("rank_sv", ascending=False).iloc[0]["rk_theme"]
            if top1_rk >= 4 and top1_rk < 99:
                tot_mask = pd.Series(False, index=df.index)
                print("⚠️ 主线头名已有过线票但冷门第4名以后题材篡位第一，触发防篡位保护，今日全天空仓")

    # V17 规则 α 与 规则 β 判定
    theme_struct = cache_obj.get("theme_structure", {})
    is_dominant_t1 = bool(theme_struct.get("is_dominant_t1", False))
    dom_t1_plate = theme_struct.get("dom_t1_plate", "")
    is_melee = bool(theme_struct.get("is_melee", False))

    # 规则 α：断层主线无过线头名股时，禁止退选第三题材标的 (rk_theme == 3)
    if is_dominant_t1 and tot_mask.any():
        t1_has_passed = (df[tot_v18]["plate"] == dom_t1_plate).any() if tot_v18.any() else False
        if not t1_has_passed:
            blocked_alpha = tot_mask & (df["rk_theme"] == 3)
            if blocked_alpha.any():
                print(f"⚠️ 规则 α 触发: 断层第一题材【{dom_t1_plate}】无过线股，拦截第3题材标的 {list(df[blocked_alpha]['name'])}，允许退选第2题材")
                tot_mask = tot_mask & (~(df["rk_theme"] == 3))

    # 规则 β：三大题材混战日卡全场竞价前二或硬催化并购
    if is_melee and tot_mask.any():
        has_catalyst = df["notice_hard"] | df["is_ma"]
        blocked_beta = tot_mask & (~((df["mkt_open_rk"] <= 2) | has_catalyst))
        if blocked_beta.any():
            print(f"⚠️ 规则 β 触发: 三大题材均势混战日，候选股未卡全场竞价前二且无并购硬催化，拦截标的 {list(df[blocked_beta]['name'])}")
            tot_mask = tot_mask & ((df["mkt_open_rk"] <= 2) | has_catalyst)

    df["ok"] = tot_mask
    df["pass_l3"] = pass_l3
    df["pass_nd"] = pass_nd
    df["o_ok"] = o_ok
    df = _annotate_1to2_wide_k1_and_cf(
        df, cache_obj, is_monday, tot_thr, nuclear_halt, promo_freeze, tot_v18, pass_l3, pass_nd, o_ok
    )
    v20_banner = f" | [20cm深水错杀>=2家扣25分](命中{fb20_cln_cnt}只)" if v20_fb20_pen < 0 else f" | V20跨板20cm深开={fb20_cln_cnt}只(<2不扣)"
    print(
        f"=== 一进二生产主策略 V20 跨板协同版实时裁决 | 门槛: {tot_thr:.1f} 分 {gate_note} | "
        f"昨日首板竞价均值={prev_zt_auc_avg*100:+.2f}% | 昨日全场涨停={d1_zt_cnt}家{climax_note} | 近5日晋级率={promo_ma5*100:.1f}% | roll20={roll20_ho_zt*100:.1f}%{v20_banner} ==="
    )
    winners = df[df["ok"]].sort_values("rank_sv", ascending=False)
    wide_winners = df[df["wide_ok"]].sort_values("wide_score", ascending=False)
    if len(winners) > 0:
        w = winners.iloc[0]
        do_direct = is_monday and (w["tot"] >= 310.0) and (w["open_lead"] >= 0.025)
        now_hm = datetime.datetime.now().hour * 100 + datetime.datetime.now().minute
        afternoon_warn = " [⚠️当前已过11:30上午收盘，若上午未触及点火价成交则严禁下午追买偷袭拉升]" if (not do_direct and now_hm > 1130) else ""
        _w_prev = float(w.get("d1_close") or (w["open_p"] / (1.0 + w["o_pct"]) if (1.0 + w["o_pct"]) > 0 else w["zt_p"] / 1.1))
        _w_trig_pct = (w["trig_p"] / _w_prev - 1.0) * 100.0 if _w_prev > 0 else 0.0
        act_str = (
            f"周一断层强开，09:25开盘涨幅 {w['o_pct']*100:+.2f}% 直接买"
            if do_direct
            else f"严禁竞价直买，仅当上午11:30前涨到 {_w_trig_pct:+.2f}% 才买；11:30未触发则下午撤单不买{afternoon_warn}"
        )
        fb_note = f" [轨道={w['track_label']} | 去T3压制={w['tot_no_t3']:.1f}]" if w["track_label"] else ""
        v20_w_tag = " [20cm深水错杀>=2家扣25分]" if v20_fb20_pen < 0 else ""
        s1c_note = ""
        try:
            import s5_regime_engine as _s5_eng
            _sig_d1 = str(cache_obj.get("d1_date") or cache_obj.get("latest_dt") or cache_obj.get("data_as_of_date") or "")[:10]
            _buy_d1 = str(cache_obj.get("next_dt") or cache_obj.get("buy_date") or datetime.datetime.now().strftime("%Y-%m-%d"))[:10]
            if not _sig_d1:
                sys.stderr.write("[WARN] fast_1to2 S5.0 G2_1to2_S1c skipped: missing d1_date/latest_dt in cache\n")
            else:
                _s1c = _s5_eng.check_s5_1to2_s1c_flag(str(w["c6"]).zfill(6), _buy_d1, _sig_d1)
                if _s1c.get("s1c_watch_active"):
                    s1c_note = f"\n  ⚠️[S5.0 G2_1to2_S1c] {_s1c.get('action_hint', '')}"
        except Exception as _s1c_e:
            sys.stderr.write(f"[WARN] fast_1to2 S5.0 G2_1to2_S1c check error for {w.get('c6')}: {_s1c_e}\n")
            s1c_note = f"\n  ⚠️[S5.0 G2_1to2_S1c 校验异常] {_s1c_e}"
        print(f"🎯【今日唯一锁定头名 [5年常驻]】{w['ticker']} {w['name']} ({w['plate']}) | 总分={w['tot']:.1f}{fb_note}{v20_w_tag} | 执行={act_str}{s1c_note}")
    else:
        print("🛡️【今日无过线头名标的，全天空仓休息】")
        if len(wide_winners) > 0:
            ww_parts = "；".join(
                f"{ww['ticker']} {ww['name']}[{ww['wide_tags']}|宽分{ww['wide_score']:.1f}/{tot_thr:.1f}|开{ww['o_pct']*100:+.2f}%]"
                for ww in wide_winners.head(3).to_dict("records")
            )
            print(f"🟡【S4.5 宽口径兜底独立提示 k=1（绝不混入窄口径，仅全市场其余策略全无窄口径票时备选）】：{ww_parts}")

    for r in df.sort_values(["ok", "wide_ok", "rank_sv"], ascending=[False, False, False]).to_dict("records"):
        c_pen_str = f"+高潮{r['climax_pen']:.0f}" if r.get("climax_pen", 0.0) < 0 else ""
        v18_pen_str = f"+V18扣{abs(r['v18_pen']):.0f}" if r.get("v18_pen", 0.0) < 0 else ""
        oh3_pen_str = f"+OH3扣{abs(r['s62_oh_pen']):.0f}" if r.get("s62_oh_pen", 0.0) < 0 else ""
        v20_pen_str = " [20cm深水错杀>=2家扣25分]" if r.get("v20_fb20_pen", 0.0) < 0 else ""
        trk_str = f" [{r['track_label']}]" if r.get("ok") and r.get("track_label") else ""
        edge_s = "" if r.get("ok") else (f" | {r['edge_label']}" if r.get("edge_label") else "")
        w_s = f" | [宽兜底k=1:{r['wide_tags']}->宽分{r['wide_score']:.1f}]" if r.get("wide_ok") else (f" | [{r['wide_block_reason']}]" if r.get("wide_block_reason") else "")
        print(
            f"OK={int(r['ok'])}{trk_str} | {r['ticker']} {r['name']} | {r['plate']}(t_rk={int(r['theme_open_rk'])},m_rk={int(r['mkt_open_rk'])}) "
            f"| 总分={r['tot']:.1f}/{tot_thr:.1f}(题材{r['s_prior_wk']:.0f}+量化{r['s_quant']:.0f}{c_pen_str}{v18_pen_str}{oh3_pen_str}){v20_pen_str}{edge_s}{w_s} | 开盘={r['o_pct']*100:+.2f}% "
            f"| 触发涨幅={(r['trig_p']/(r['open_p']/(1.0+r['o_pct']))-1.0)*100.0:+.2f}% | 现涨={(r['cur_p']/(r['open_p']/(1.0+r['o_pct']))-1.0)*100.0:+.2f}%(最高{(r['high_p']/(r['open_p']/(1.0+r['o_pct']))-1.0)*100.0:+.2f}%)"
        )

    print("\n【一进二 V20 现行定版离场铁律 (含 M1_day3_relay_exempt 对偶升级)】")
    print("  1. 买入日未封板：次日 09:25 高开 >= +0.5% 才留仓博弱转强；低开或收绿或次日高开不足 0.5%，09:25 集合竞价直接全清！")
    print("  2. 买入日封死二板 (或弱转强封板后)：第 3 天起，只在 10:30 看一眼分时线：")
    print("     - 10:30 封板：洗盘不动，若 14:30 之后炸板，抢跑清仓；若收盘封住则继续持有；")
    print("     - 【M1_day3_relay_exempt】封死二板次日 (D3) 若开盘落入 [-6.5%, +2.5%] 且盘前雪球 < 4 帖、二板封成比 < 25% (或缺失)，豁免 10:30 破分时均价线卖出，留至 15:00 未封清仓 (防暗牌接力洗盘震飞)；")
    print("     - 10:30 未封板且破均价线 (且未触发 M1 豁免)：10:35 立即全卖离场；")
    print("     - 10:30 站上均价线：拿至收盘 (满 3 板断板且收涨 >= +2% 免死多拿 1 天)。")
    print(f"[live] 基准日={d1_dt_str} | 实时打分总耗时={time.time()-t0:.3f}s")




def evaluate_1to2_v19_df(cache_obj: dict, quotes_map: dict, mock_map: dict = None) -> tuple[pd.DataFrame, dict]:
    """
    唯一真源评分与门禁函数：供 daily_3strategies_score_report.py 与 fast_26q4_special_today.py 直接复用，
    与 check_live() 100% 同尺（含 nuclear_halt、promo_freeze、purifier_ok、pass_l3、pass_nd、s_prior_wk>=45、
    m_t1/m_t2/mmon、V19 fb_dom295 暗牌低位候补轨、防篡位及规则 α/β，杜绝二次扣减 climax_pen/v18_t3_pen）。
    """
    mock_map = mock_map or {}
    cands = [dict(x) for x in cache_obj.get("candidates", [])]
    d1_dt_str = cache_obj.get("d1_date", "")
    _attach_a1_a4_1to2_if_missing(cands, str(d1_dt_str)[:10], str(cache_obj.get("next_dt") or "")[:10])
    _attach_s62_overhead_1to2_if_missing(cands, str(d1_dt_str)[:10], tot_thr=float((cache_obj.get("mkt_sentiment") or {}).get("tot_thr", 304.8)))
    is_monday, gap_days = _resolve_monday_and_gap(cache_obj)

    mkt = cache_obj.get("mkt_sentiment", {})
    d1_seal_rate = float(mkt.get("d1_1to2_seal_rate", 0.55))
    promo_ma5 = float(mkt.get("d1_1to2_promo_ma5", 0.20))
    d1_zt_cnt = int(mkt.get("d1_zt_cnt", 50))
    fallback_climax_pen = (-15.0 if d1_zt_cnt >= 100 else (-10.0 if d1_zt_cnt >= 95 else 0.0)) - (10.0 if d1_seal_rate >= 0.80 else 0.0)
    sc_climax_pen = float(mkt.get("climax_pen", fallback_climax_pen))
    tot_thr = float(mkt.get("tot_thr", 329.8 if d1_seal_rate > 0.75 else 304.8))
    promo_freeze = bool(promo_ma5 < 0.13)

    fb20_cln_cnt, v20_fb20_pen, fb20_hits = _eval_fb20_cln_penalty(cache_obj, quotes_map, mock_map, d1_dt_str)
    if not cands:
        return pd.DataFrame(), {
            "is_monday": is_monday, "tot_thr": tot_thr, "promo_freeze": promo_freeze,
            "nuclear_halt": False, "prev_zt_auc_avg": 0.0,
            "fb20_cln_cnt": fb20_cln_cnt, "v20_fb20_pen": v20_fb20_pen,
            "fb20_cln_triggered": bool(v20_fb20_pen < 0), "fb20_cln_hits": fb20_hits,
        }

    for c in cands:
        c6_k = c["c6"]
        lv = quotes_map.get(c6_k, {})
        if not c.get("name"):
            c["name"] = lv.get("name", "")
        _live_nm = str(c.get("name", "") or lv.get("name", "") or "")
        if ("ST" in _live_nm.upper()) or ("退" in _live_nm):
            c["is_st"] = True
            c["gate_ok"] = False
            c["purifier_ok"] = False
        pre_c_d1 = float(c["pre_c"])
        q_dt_lv = lv.get("q_dt", "")
        if c6_k in mock_map:
            op_pct = float(mock_map[c6_k])
            op = round(pre_c_d1 * (1.0 + op_pct), 2)
            lp = op
            hp = op
            cp = op
            cp_pct = op_pct
        elif d1_dt_str and q_dt_lv and q_dt_lv <= d1_dt_str:
            op, lp, hp = 0.0, 0.0, 0.0
            cp = float(lv.get("cur", lv.get("price", pre_c_d1)) or pre_c_d1)
            op_pct = -0.99
            cp_pct = (cp / pre_c_d1 - 1.0) if pre_c_d1 > 0 else 0.0
        else:
            pre_live = float(lv.get("pre", lv.get("pre_c", pre_c_d1)) or pre_c_d1)
            op = float(lv.get("open", 0.0) or 0.0)
            lp = float(lv.get("low", lv.get("lo", op)) or op)
            hp = float(lv.get("high", lv.get("hi", 0.0)) or 0.0)
            cp = float(lv.get("cur", lv.get("price", 0.0)) or 0.0)
            op_pct = (op / pre_live - 1.0) if (op > 0 and pre_live > 0) else -0.99
            cp_pct = (cp / pre_live - 1.0) if (cp > 0 and pre_live > 0) else 0.0
            pre_c_d1 = pre_live
        c["o_pct"] = op_pct
        c["c_pct"] = cp_pct
        c["open_p"] = op
        c["high_p"] = hp
        c["cur_p"] = cp
        zt_p = float(np.floor(pre_c_d1 * 1.10 * 100 + 0.5) / 100)
        c["zt_p"] = zt_p
        c["d2_is_yizi"] = bool(op > 0 and op >= zt_p - 0.01 and lp >= zt_p - 0.01)
        c["is_buyable_open"] = bool(c.get("gate_ok", False) and op > 0 and op < zt_p - 0.005)
        c["trig_p"] = min(zt_p, max(round(op * 1.012, 2), round(pre_c_d1 * 1.065, 2))) if op > 0 else zt_p

    df = pd.DataFrame(cands)
    valid_opens = df[df["open_p"] > 0]["o_pct"]
    prev_zt_auc_avg = float(valid_opens.mean()) if len(valid_opens) > 0 else 0.0
    is_partial_mock = bool(mock_map) and (len(valid_opens) < max(3, int(len(df) * 0.5))) and (len(valid_opens) <= len(mock_map))
    nuclear_halt = bool((not is_partial_mock) and len(valid_opens) > 0 and prev_zt_auc_avg < 0.0)

    if "name_pen" not in df.columns:
        csrc_map_v = load_csrc_ind_map(target_dt=str(cache_obj.get("next_dt") or cache_obj.get("buy_date") or ""))
        name_pens_v = []
        for r_cand_v in df.to_dict("records"):
            c6_tv = str(r_cand_v["c6"])
            cs_ind_v = str(csrc_map_v.get(c6_tv, ""))
            cs_sec_v = cs_ind_v[:3] if cs_ind_v else "UNK"
            ht_v = bool(re.search(r"(?:机器人|减速器|工业母机|芯片|半导体|光通信|算力|人工智能|AI|软件|信创|华为|消费电子|PCB|通信|数据|数字|智能驾驶|无人驾驶)", str(r_cand_v.get("plate", ""))))
            hm_v = bool(r_cand_v.get("notice_hard") or r_cand_v.get("is_ma"))
            is_out_v = bool(ht_v and (cs_sec_v in CSRC_PURE_OUTSIDER) and (not hm_v))
            name_pens_v.append(-20.0 if is_out_v else 0.0)
        df["name_pen"] = name_pens_v
    else:
        df["name_pen"] = df["name_pen"].fillna(0.0)

    is_front_lock = df["d2_is_yizi"] | (
        (not is_monday) & (df["o_pct"] > 0.078)
    ) | (
        is_monday & (df["o_pct"] > 0.088)
    )
    df["front_lock_cnt"] = is_front_lock.astype(int).groupby(df["plate"]).transform("sum")
    df["plate_d2_yizi_cnt"] = df["d2_is_yizi"].astype(int).groupby(df["plate"]).transform("sum")
    mkt_yizi_cnt = int(df["d2_is_yizi"].sum())
    df["mkt_yizi_cnt"] = mkt_yizi_cnt

    in_std_buy_win = df["is_buyable_open"] & (
        (is_monday & df["o_pct"].between(0.020, 0.088))
        | ((not is_monday) & df["o_pct"].between(0.022, 0.078))
    )
    df["_true_buy_o"] = np.where(in_std_buy_win, df["o_pct"], -9.99)
    df["true_buy_rk"] = df.groupby("plate")["_true_buy_o"].rank(ascending=False, method="min")

    df["_buy_o"] = np.where(df["is_buyable_open"], df["o_pct"], -9.99)
    df["mkt_open_rk"] = df["_buy_o"].rank(ascending=False, method="min")
    df["theme_open_rk"] = df.groupby("plate")["_buy_o"].rank(ascending=False, method="min")
    df["subbranch_rk"] = df.groupby(["plate", "r_short"])["_buy_o"].rank(ascending=False, method="min")
    p2 = df.groupby("plate")["_buy_o"].transform(lambda s: s.nlargest(2).iloc[-1] if (s > -1.0).sum() >= 2 else -0.05)
    df["open_lead"] = np.where(df["true_buy_rk"] == 1, df["o_pct"] - p2, 0.0)

    has_sub = (df["p_sz"] >= 8) & (df["r_short"] != df["plate"]) & (df["r_short"] != "其他") & (df["r_short"] != "")
    rk_bon = np.where(
        df["true_buy_rk"] == 1, 35.0,
        np.where(has_sub & (df["subbranch_rk"] == 1), 24.0, np.where(df["true_buy_rk"] == 2, 8.0, -25.0))
    )

    is_super_wave = (df["rk_theme"] == 1) & (df["p_sz"] >= 8) & (df["true_buy_rk"] == 1)
    has_ma_hard = df["notice_hard"] | df["is_ma"]
    flc = df["front_lock_cnt"]
    tbrk = df["true_buy_rk"]
    myz = df["mkt_yizi_cnt"]

    yizi_gran = np.select(
        [
            (flc == 1) & (tbrk == 1) & np.isin(myz, [1, 2]),
            (flc == 1) & (tbrk == 1),
            (flc == 1) & (tbrk >= 2),
            (flc >= 2) & is_super_wave,
            (flc == 2) & (~is_super_wave),
            (flc >= 3) & (~is_super_wave),
            (flc == 0) & (myz == 0) & (~has_ma_hard),
        ],
        [8.0, 0.0, 0.0, 5.0, -15.0, -22.0, -5.0],
        default=0.0,
    )
    df["yizi_gran"] = yizi_gran

    auc_bonus = (
        rk_bon
        + np.where(df["mkt_open_rk"] <= 3, 20.0, np.where(df["mkt_open_rk"] <= 6, 12.0, 0.0))
        + np.where(df["open_lead"] >= 0.020, 22.0, np.where(df["open_lead"] >= 0.010, 12.0, 0.0))
        + np.where(df["plate_d2_yizi_cnt"] >= 1, 10.0, 0.0)
        + np.where(df["o_pct"].between(0.040, 0.082), 20.0, np.where(df["o_pct"].between(0.018, 0.040), 12.0, 0.0))
    )

    wk_add = 10.0 if is_monday else 0.0
    roll20_ho_zt = float(mkt.get("roll20_ho_zt", 0.45))
    if is_monday:
        weak_pen = 0.0
    else:
        weak_pen = np.where(df["o_pct"] < (0.035 if roll20_ho_zt < 0.45 else 0.031), -25.0 if roll20_ho_zt < 0.45 else -15.0, 0.0)

    df["s_prior_wk"] = df["s_prior_dual"] + df.apply(
        lambda r: (15.0 if (r["is_pioneer_word"] or r["has_new_term"] or r["own_new"] or r["sub_cluster_cnt"] >= 2) else 0.0)
        + (10.0 if r["s_elo"] >= 105.0 else (-10.0 if r["s_elo"] <= 95.0 else 0.0)), axis=1
    ) + wk_add + df["name_pen"] + yizi_gran * 0.5

    df["s_quant"] = df["s_q_base"] + auc_bonus + weak_pen + yizi_gran * 0.5
    df["climax_pen"] = sc_climax_pen
    v18_cap_pen = np.where((df["plate_d2_yizi_cnt"] >= 1) & (df["mcap"] > 90.0), -25.0, 0.0)
    _ts = cache_obj.get("theme_structure", {})
    _t1m, _t3m = float(_ts.get("t1_med", 0.0)), float(_ts.get("t3_med", 0.0))
    v18_dom_t3 = (_t1m >= 65.0) and (_t1m - _t3m >= 35.0) and (_t3m < 42.0)
    v18_t3_pen = np.where(v18_dom_t3 & (df["rk_theme"] >= 3), -15.0, 0.0)
    df["v18_pen"] = v18_cap_pen + v18_t3_pen
    df["v20_fb20_pen"] = v20_fb20_pen
    df["s62_oh_pen"] = [
        _calc_s62_oh_pen(
            r_oh.get("dd20_hl"),
            r_oh.get("runup_20d_hl"),
            r_oh.get("overhead_amt_ratio_20d"),
        )
        for r_oh in df.to_dict("records")
    ]
    df["tot"] = df["s_prior_wk"] + df["s_quant"] + sc_climax_pen + df["v18_pen"] + v20_fb20_pen + df["s62_oh_pen"]
    df["tot_v18"] = df["tot"]
    df["tot_no_t3"] = df["tot"] - v18_t3_pen

    p_sum = df.groupby("plate")["o_pct"].transform("sum")
    p_cnt = df.groupby("plate")["o_pct"].transform("count")
    peers_avg = np.where(p_cnt > 1, (p_sum - df["o_pct"]) / (p_cnt - 1), 0.0)
    p_avg = p_sum / np.maximum(p_cnt, 1)
    hi_cnt = (df["o_pct"] >= 0.020).astype(int).groupby(df["plate"]).transform("sum")

    pass_l3 = (p_cnt <= 1) | ((peers_avg >= -0.010) & ((p_avg >= -0.005) | (hi_cnt >= 2)))
    pass_nd = (~((df["p_sz"] >= 2) & (df["true_buy_rk"] >= 3))) & (~((df["plate_d2_yizi_cnt"] >= 1) & (df["d1_tightness"] < 15.0)))
    a14_ok = ~df["veto_a1_a4"].fillna(False).astype(bool) if "veto_a1_a4" in df.columns else pd.Series(True, index=df.index)
    common_ok = (df["is_buyable_open"] & a14_ok) if (not nuclear_halt and not promo_freeze) else pd.Series(False, index=df.index)

    o_ok = df["o_pct"].between(0.020, 0.088) if is_monday else df["o_pct"].between(0.022, 0.078)
    m_t1 = common_ok & o_ok & (df["s_prior_wk"] >= 45.0) & (df["tot"] >= tot_thr) & df["purifier_ok"] & pass_l3 & pass_nd
    m_t2 = common_ok & (df["p_sz"] == 1) & (df["is_pioneer_word"] | df["has_new_term"] | df["own_new"] | df["notice_hard"] | df["is_ma"]) & df["o_pct"].between(0.035, 0.078) & (df["mkt_open_rk"] <= 3) & df["pass_l2"] & df["p_tight"] & ((df["dd20_d0"] <= 0.88) | df["clean_brk60"])
    mm = m_t1 | m_t2

    if is_monday:
        mmon = common_ok & df["o_pct"].between(0.015, 0.090) & (df["s_prior_wk"] >= 38.0) & (df["tot"] >= tot_thr) & df["purifier_ok"] & pass_l3 & pass_nd
        tot_v18_mask = mm | (mmon & (~mm))
    else:
        tot_v18_mask = mm

    xq_pre_s = df["xq_cnt_pre"].fillna(0) if "xq_cnt_pre" in df.columns else pd.Series(0, index=df.index)
    lhb_bad_s = df["lhb_bad_seat"].fillna(False) if "lhb_bad_seat" in df.columns else pd.Series(False, index=df.index)
    cat_ok = df["notice_hard"] | df["is_ma"] | df["is_pioneer_word"] | df["has_new_term"] | df["own_new"]
    fb_dom295 = (
        (~tot_v18_mask) & common_ok & o_ok & df["purifier_ok"] & pass_l3 & pass_nd
        & df["rk_theme"].isin([2, 3]) & (df["true_buy_rk"] == 1)
        & (xq_pre_s < 4) & (df["pos20_d0"].fillna(0.5) <= 0.40)
        & cat_ok & (~lhb_bad_s)
        & (df["tot_no_t3"] >= 295.0)
    )
    tot_mask = tot_v18_mask | fb_dom295
    df["pass_l3"] = pass_l3
    df["pass_nd"] = pass_nd
    df["o_ok"] = o_ok
    df["passed_v18"] = tot_v18_mask
    df["fb_dom295"] = fb_dom295
    df["track_label"] = np.where(mm, "V18主轨", np.where(tot_v18_mask, "周一通道", np.where(fb_dom295, "V19暗牌候补fb_dom295", "")))
    df["rank_sv"] = np.where(mm, df["tot"] + 1000.0, np.where(tot_v18_mask, df["tot"], df["tot"] - 500.0))

    if tot_mask.any():
        sub_ok = df[tot_mask]
        if (sub_ok["rk_theme"] == 1).any():
            top1_rk = sub_ok.sort_values("rank_sv", ascending=False).iloc[0]["rk_theme"]
            if top1_rk >= 4 and top1_rk < 99:
                tot_mask = pd.Series(False, index=df.index)

    is_dominant_t1 = bool(_ts.get("is_dominant_t1", False))
    dom_t1_plate = _ts.get("dom_t1_plate", "")
    is_melee = bool(_ts.get("is_melee", False))

    if is_dominant_t1 and tot_mask.any():
        t1_has_passed = (df[tot_v18_mask]["plate"] == dom_t1_plate).any() if tot_v18_mask.any() else False
        if not t1_has_passed:
            tot_mask = tot_mask & (~(df["rk_theme"] == 3))

    if is_melee and tot_mask.any():
        has_catalyst = df["notice_hard"] | df["is_ma"]
        tot_mask = tot_mask & ((df["mkt_open_rk"] <= 2) | has_catalyst)

    df["ok"] = tot_mask
    df["passed_base"] = tot_mask
    df["is_direct_open"] = is_monday & (df["tot"] >= 310.0) & (df["open_lead"] >= 0.025)
    df["s1c_watch_active"] = False
    df["s1c_action_hint"] = ""
    df["s1c_error"] = ""
    s1c_top_meta = {"s1c_watch_active": False, "action_hint": "", "s1c_error": ""}
    if tot_mask.any():
        w_top = df[tot_mask].sort_values("rank_sv", ascending=False).iloc[0]
        _sig_d1 = str(cache_obj.get("d1_date") or cache_obj.get("latest_dt") or cache_obj.get("data_as_of_date") or "")[:10]
        _buy_d1 = str(cache_obj.get("next_dt") or cache_obj.get("buy_date") or datetime.datetime.now().strftime("%Y-%m-%d"))[:10]
        if _sig_d1:
            try:
                import s5_regime_engine as _s5_eng
                _s1c_res = _s5_eng.check_s5_1to2_s1c_flag(str(w_top["c6"]).zfill(6), _buy_d1, _sig_d1)
                _s1c_act = bool(_s1c_res.get("s1c_watch_active", False))
                _s1c_hint = str(_s1c_res.get("action_hint") or "")
                df.loc[w_top.name, "s1c_watch_active"] = _s1c_act
                df.loc[w_top.name, "s1c_action_hint"] = _s1c_hint
                s1c_top_meta = {"s1c_watch_active": _s1c_act, "action_hint": _s1c_hint, "s1c_error": ""}
            except Exception as _s1c_e:
                sys.stderr.write(f"[WARN] evaluate_1to2_v19_df S1c check error for {w_top.get('c6')}: {_s1c_e}\n")
                df.loc[w_top.name, "s1c_error"] = str(_s1c_e)
                s1c_top_meta = {"s1c_watch_active": False, "action_hint": "", "s1c_error": str(_s1c_e)}
        else:
            sys.stderr.write("[WARN] evaluate_1to2_v19_df S1c skipped: missing d1_date in cache_obj\n")
            s1c_top_meta = {"s1c_watch_active": False, "action_hint": "", "s1c_error": "missing_d1_date"}
    df = _annotate_1to2_wide_k1_and_cf(
        df, cache_obj, is_monday, tot_thr, nuclear_halt, promo_freeze, tot_v18_mask, pass_l3, pass_nd, o_ok
    )
    wide_k1_rows = df[df["wide_ok"]].sort_values("wide_score", ascending=False)
    return df, {
        "is_monday": is_monday,
        "tot_thr": tot_thr,
        "promo_freeze": promo_freeze,
        "nuclear_halt": nuclear_halt,
        "prev_zt_auc_avg": prev_zt_auc_avg,
        "fb20_cln_cnt": fb20_cln_cnt,
        "v20_fb20_pen": v20_fb20_pen,
        "fb20_cln_triggered": bool(v20_fb20_pen < 0),
        "fb20_cln_hits": fb20_hits,
        "wide_k1_cnt": int(len(wide_k1_rows)),
        "wide_k1_c6s": wide_k1_rows["c6"].astype(str).tolist() if not wide_k1_rows.empty else [],
        **s1c_top_meta,
    }


evaluate_1to2_v20_df = evaluate_1to2_v19_df


def sync_all():
    t_start = time.time()
    step_times = {}

    s1 = time.time()
    print("[sync-all 1/5] 同步东财全市场公告库 (sync_notices_db.py --recent)...", flush=True)
    subprocess.run([sys.executable, SYNC_NOTICES_SCRIPT, "--recent"], check=False, timeout=90)
    step_times["1_notices_db"] = round(time.time() - s1, 2)

    s2 = time.time()
    now = datetime.datetime.now()
    if (now.hour > 15) or (now.hour == 15 and now.minute >= 15):
        print("[sync-all 2/5] 当前 >= 15:15，同步开盘啦今日涨停题材 (astock_concept_vocab.py --today)...", flush=True)
        try:
            subprocess.run([sys.executable, f"{ND_DIR}/astock_concept_vocab.py", "--today"], check=False, timeout=90)
        except Exception as e:
            sys.stderr.write(f"[WARN] astock_concept_vocab.py 异常: {e}\n")
    else:
        print("[sync-all 2/5] 当前 < 15:15，跳过开盘啦盘后涨停接口拉取。", flush=True)
    step_times["2_kpl_vocab"] = round(time.time() - s2, 2)

    s3 = time.time()
    print("[sync-all 3/5] 刷新雪球社区新概念并归档每日快照...", flush=True)
    try:
        subprocess.run([sys.executable, f"{ND_DIR}/astock_concepts.py", "--skip-extract", "--dry"], check=False, timeout=45)
    except Exception as e:
        sys.stderr.write(f"[WARN] astock_concepts.py 异常: {e}\n")
    today_str = now.strftime("%Y-%m-%d")
    step_times["3_community_archive"] = round(time.time() - s3, 2)

    s4 = time.time()
    print("[sync-all 4/5] 抓取同花顺全量涨停池并永久归档...", flush=True)
    try:
        ymd = today_str.replace("-", "")
        url = (
            f"https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool?page=1&limit=200&"
            "field=199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,9004&"
            f"filter=HS,GEM2STAR&order_field=330324&order_type=0&date={ymd}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
        with _NO_PROXY_OPENER.open(req, timeout=10) as resp_ths:
            resp = json.loads(resp_ths.read().decode("utf-8"))
        info = resp.get("data", {}).get("info", [])
        if info:
            out_p = f"{SIM_DIR}/data/ths_limit_up_daily/{today_str}.json"
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            tmp_out = f"{out_p}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
            with open(tmp_out, "w", encoding="utf-8") as f:
                json.dump({"date": today_str, "archived_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "total_count": len(info), "stocks": info}, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_out, out_p)
            print(f"  ✅ 归档同花顺涨停池至 ths_limit_up_daily/{today_str}.json (涨停数: {len(info)}只)", flush=True)
    except Exception as e:
        sys.stderr.write(f"[WARN] 同花顺涨停池归档异常: {e}\n")
    step_times["4_ths_archive"] = round(time.time() - s4, 2)

    s5 = time.time()
    print("[sync-all 5/5] 构建一进二盘前预评分缓存 (--build-cache)...", flush=True)
    build_cache(verbose=True)
    step_times["5_build_cache"] = round(time.time() - s5, 2)

    tot_sec = round(time.time() - t_start, 2)
    print(f"[sync-all] 全部完成! 分步耗时={step_times} | 总耗时={tot_sec:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="一进二生产主策略定版 V20 (92笔/474.35倍单仓/71.74%胜率/13.31%回撤)")
    ap.add_argument("--sync-all", action="store_true", help="全量同步公告+社区归档+同花顺归档+KPL并构建预评分缓存")
    ap.add_argument("--build-cache", action="store_true", help="构建盘前预评分缓存 1to2_premarket_cache.json")
    ap.add_argument("--premarket", action="store_true", help="秒读缓存打印今日题材热度与候选预评分表")
    ap.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 '603767=0.055,002190=0.045'")
    ap.add_argument("--mode", choices=["pre", "live", "build"], default=None, help="运行模式: pre (盘前), live (实时), build (重建缓存)")
    args = ap.parse_args()

    if args.sync_all:
        sync_all()
    elif args.build_cache or args.mode == "build":
        build_cache(verbose=True)
    elif args.premarket or args.mode == "pre":
        print_premarket()
    else:
        check_live(mock_open=args.mock_open)


if __name__ == "__main__":
    main()
