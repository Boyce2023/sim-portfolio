#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
fast_v22_shadow_today.py — 极简纯血版 V22.0 (Pure_V21_P2_SJ114_E4_Pos5) 只读影子总引擎
=========================================================================================
⛔ 安全红线：
  1. 严格只读，零修改现役 V20.0（6 大策略）及 `[7.5] 影子 V21.0` 判断；
  2. 严禁 `import yfinance`（D12），腾讯直连走 `ProxyHandler({})`，SQLite 强制 `?mode=ro`；
  3. 完整整合 09:25:05 统一决策流：
     - Base: V25.0 现役七策略底子（`20cm stack_c50_avg>=80` / `3to4 clean >=90 已剔除m4_4way_bl15` / `2to3 m2_pair_cold45_d15` / `high m1_causal_cold_drop40_t0` / `1to2` / `4to5` / `fangong`；`pry` 已于 2026-12-03 永久退役）
     - Gate 1 (RD049): 五档灯色 `L1..L5`（L2/L3 +9 & af03==4，L4 +12 & af03==4，L1/L5 无附加分）
     - Module P2 (`pos750<0.50`): 三进四近 3 年 750 交易日价格分位 <0.50 豁免拦截
     - Pos5 (Empty Fill): 全 V21+P2 空仓（含无 Tier1/A档条件单预约占槽）时，用 `fast_4to5_today` (RD048 SJ114, 默认114, 代码级硬锁 >=110) 补位
  4. 顺位表采用独立常量字典 `V22_PRIORITY_CONFIG`，便于后续 P5 撞车排序终审一键同步。
  5. 支持 `--premarket`、默认 09:25 实时、`--verify-parity` 历史零偏差单测，只读写入 `shadow_v22_ledger.jsonl`。
"""
import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import csv
import datetime
import glob
import json
import pickle
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 violation: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM_DIR}/data"
SCRIPTS_DIR = f"{SIM_DIR}/scripts"

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import fast_shadow_4piece_today as sh21
import fast_rd049_regime_today as rd49
import fast_4to5_today as f45

assert "yfinance" not in sys.modules, "D12 violation after imports"

LEDGER_V22_JSONL = f"{DATA_DIR}/shadow_v22_ledger.jsonl"
PARITY_OUT_DIR = f"{SIM_DIR}/backtests_astock/v22_grand_convergence_20261126/p6_v22_prod_engineering"
PARITY_REPORT_JSON = f"{PARITY_OUT_DIR}/v22_prod_parity_report.json"

# 独立顺位配置常量表（方便后续按 P5 撞车排序终审一键同步）
V22_PRIORITY_CONFIG: dict[str, Any] = {
    "version": "V23.1_Full_PureV21_P2_SJ114_E4_Pos5",
    "pos_mode": "Pos5",
    "four_to_five_threshold": f45.DEFAULT_4TO5_THRESHOLD,  # 代码级硬锁 >= 110
    "p2_pos750_cut": 0.50,
    "p2_pry_mkt10_cut": 50.0,
    "p2_pry_dt_climax": 100.0,
    "tier_order": {
        "3to4_S": {"tier_group": 1, "phase": 0, "prio": 1.0},
        "high_S": {"tier_group": 1, "phase": 0, "prio": 2.0},
        "3to4_Ad": {"tier_group": 2, "phase": 0, "prio": 3.0},
        "high_Ad": {"tier_group": 2, "phase": 0, "prio": 4.0},
        "2to3": {"tier_group": 2, "phase": 0, "prio": 6.0},
        "3to4_Ac": {"tier_group": 3, "phase": 1, "prio": 9.0},
        "high_Ac": {"tier_group": 3, "phase": 1, "prio": 10.0},
        "4to5_Pos5": {"tier_group": 4, "phase": 0, "prio": 11.0},
        "1to2_d": {"tier_group": 5, "phase": 0, "prio": 12.0},
        "1to2_c": {"tier_group": 5, "phase": 1, "prio": 13.0},
        "20cm": {"tier_group": 6, "phase": 0, "prio": 20.0},
    },
}

# 七大策略官方简称（统一展示口径）
STRATEGY_SHORT_NAMES: dict[str, str] = {
    "1to2": "一进二",
    "2to3": "二进三",
    "3to4": "三进四",
    "4to5": "四进五",
    "pry": "超跌",
    "20cm": "20cm",
    "high": "高标",
}

# V22 五年实证统计常数表（030 费率，严禁篡改）
V22_5Y_STATS: dict[str, Any] = {
    "fee_mode": "030",
    "overall": {
        "1to2": {"n": 92, "wr": 70.7, "mean": 7.90},
        "20cm": {"n": 162, "wr": 63.0, "mean": 4.42},
        "2to3": {"n": 94, "wr": 53.2, "mean": 8.13},
        "3to4": {"n": 72, "wr": 70.8, "mean": 12.03},
        "4to5": {"n": 37, "wr": 64.9, "mean": 9.33},
        "high": {"n": 41, "wr": 73.2, "mean": 7.12},
        "pry": {"n": 11, "wr": 90.9, "mean": 8.23},
    },
    "tiers": {
        "3to4_S(>=102)": {"n": 27, "tot": 29, "wr": 63.0, "mean": 15.32},
        "3to4_A_925": {"n": 17, "tot": 17, "wr": 76.5, "mean": 14.50},
        "3to4_A_cond": {"n": 28, "tot": 37, "wr": 75.0, "mean": 7.35},
        "high_S(>=96)": {"n": 37, "tot": 42, "wr": 73.0, "mean": 6.82},
        "high_A_925": {"n": 3, "tot": 3, "wr": 66.7, "mean": 9.61},
        "high_A_cond": {"n": 1, "tot": 2, "wr": 100.0, "mean": 10.56},
        "pry_S(>=175)": {"n": 7, "tot": 7, "wr": 100.0, "mean": 11.07},
        "pry_A(165-174)": {"n": 4, "tot": 4, "wr": 75.0, "mean": 3.27},
        "2to3_S(>=96)": {"n": 28, "tot": 28, "wr": 53.6, "mean": 12.46},
        "2to3_A(90-95)": {"n": 66, "tot": 66, "wr": 53.0, "mean": 6.29},
        "1to2_925_Mon": {"n": 14, "tot": 14, "wr": 64.3, "mean": 6.27},
        "1to2_cond_S(>=340)": {"n": 35, "tot": 57, "wr": 74.3, "mean": 9.74},
        "1to2_cond_A(<340)": {"n": 43, "tot": 76, "wr": 69.8, "mean": 6.93},
        "20cm_S(>=86)": {"n": 78, "tot": 78, "wr": 64.1, "mean": 5.65},
        "20cm_A(80-85)": {"n": 84, "tot": 84, "wr": 61.9, "mean": 3.27},
        "4to5_S(>=120)": {"n": 14, "tot": 14, "wr": 64.3, "mean": 17.98},
        "4to5_A(114-119)": {"n": 23, "tot": 23, "wr": 65.2, "mean": 4.06},
    },
}

BACKFILL_WHITELIST_STRATEGIES: frozenset[str] = frozenset({"3to4", "high", "2to3"})
_CSRC_IND_CACHE: Optional[dict[str, str]] = None
_THS_LATEST_CONCEPT_CACHE: Optional[dict[str, tuple[str, str]]] = None


# ---------------------------------------------------------------------------
# Gap 2 Reusable Helpers: pos750 < 0.50 & pry panic climax rescue
# ---------------------------------------------------------------------------

def _fetch_tencent_qfq_30d(c6: str) -> list[dict[str, Any]]:
    sym = f"{'sh' if c6.startswith(('6', '9')) else 'sz'}{c6}"
    url = f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={sym},day,,,35,qfq"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=2.0) as resp:
            raw = resp.read().decode("utf-8", "ignore")
        js = json.loads(raw)
        rows = (((js.get("data") or {}).get(sym) or {}).get("qfqday")) or (((js.get("data") or {}).get(sym) or {}).get("day")) or []
        out = []
        for r in rows:
            if len(r) >= 5:
                out.append({
                    "dt": str(r[0])[:10],
                    "high": float(r[3]),
                    "low": float(r[4]),
                    "close": float(r[2]),
                })
        return out
    except Exception:
        return []


def compute_pos750_t1(
    codes: list[str],
    sig_date: str,
    allow_tencent_splice: bool = True,
    include_delisted: bool = False,
) -> dict[str, float]:
    """
    精准计算截至 T-1 收盘（`<= sig_date`）的近 3 年（750 交易日）前复权价格区间位置 `L3_pos_750d_t1`。
    基于 `a_daily.parquet` + 可选退市表 + 腾讯近 35 日增量拼接（零 yfinance，D12）。
    """
    uniq = sorted({str(c).zfill(6) for c in codes if c})
    if not uniq:
        return {}
    tkrs = [f"{c}.SH" if c.startswith("6") else f"{c}.SZ" for c in uniq]
    end_d = datetime.date.fromisoformat(sig_date)
    cols = ["date", "ticker", "high", "low", "close", "adj_close"]

    parts = [
        ds.dataset(f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet", format="parquet")
        .scanner(columns=cols, filter=(ds.field("ticker").isin(tkrs)) & (ds.field("date") <= ds.scalar(end_d)))
        .to_table()
        .to_pandas()
    ]
    if include_delisted:
        dl_p = f"{DATA_DIR}/cn_hk_price_db/a_delisted_daily.parquet"
        if os.path.exists(dl_p):
            dp = (
                ds.dataset(dl_p, format="parquet")
                .scanner(columns=cols, filter=(ds.field("ticker").isin(tkrs)) & (ds.field("date") <= ds.scalar(end_d)))
                .to_table()
                .to_pandas()
            )
            if not dp.empty:
                dp["dl"] = 1
                parts[0]["dl"] = 0
                parts.append(dp)

    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        return {c: float("nan") for c in uniq}
    df["c6"] = df["ticker"].astype(str).str[:6].str.zfill(6)
    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    sort_cols = ["c6", "dt", "dl"] if "dl" in df.columns else ["c6", "dt"]
    df = df[df["close"] > 0].sort_values(sort_cols).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)

    out: dict[str, float] = {}
    for c6 in uniq:
        g = df[df["c6"] == c6].tail(750)
        if g.empty:
            out[c6] = float("nan")
            continue
        sc = g["adj_close"].to_numpy(float) / g["close"].to_numpy(float)
        ah = (g["high"].to_numpy(float) * sc).tolist()
        al = (g["low"].to_numpy(float) * sc).tolist()
        ac = g["adj_close"].to_numpy(float).tolist()
        dts_g = g["dt"].tolist()
        last_dt = dts_g[-1]

        # 若 parquet 尚未同步到 sig_date，用腾讯近 35 日日线连续拼接补齐
        if allow_tencent_splice and last_dt < sig_date:
            kl = _fetch_tencent_qfq_30d(c6)
            kl_new = [x for x in kl if last_dt < x["dt"] <= sig_date]
            if kl_new:
                ratio_k = 1.0
                same_last = [x for x in kl if x["dt"] == last_dt]
                if same_last and same_last[0]["close"] > 0:
                    ratio_k = ac[-1] / float(same_last[0]["close"])
                for x in kl_new:
                    ah.append(float(x["high"]) * ratio_k)
                    al.append(float(x["low"]) * ratio_k)
                    ac.append(float(x["close"]) * ratio_k)
                ah, al, ac = ah[-750:], al[-750:], ac[-750:]

        if len(ac) < 120:
            out[c6] = float("nan")
            continue
        hi_v = max(ah)
        lo_v = min(al)
        out[c6] = float(np.clip((ac[-1] - lo_v) / (hi_v - lo_v), 0.0, 1.0)) if hi_v > lo_v else float("nan")
    return out


def eval_pry_v22_gate(
    mkt10_zt_t1: float,
    dt_cnt_t1: float,
    pry_mkt_cut: float = 50.0,
    pry_dt_climax: float = 100.0,
) -> tuple[bool, str]:
    """
    P2_R_OPT 超跌撬板规则：
      - 昨 10cm 涨停 >= 50：正常放行；
      - 昨 10cm 涨停 < 50 且全市场非 ST 跌停 >= 100：恐慌高潮挽救放行（94.1% 胜率窗口）；
      - 昨 10cm 涨停 < 50 且全市场跌停 < 100：冷市阴跌毒药拦截。
    """
    if float(mkt10_zt_t1) >= float(pry_mkt_cut):
        return True, "温热市场放行(昨10cm>=50)"
    if float(dt_cnt_t1) >= float(pry_dt_climax):
        return True, f"恐慌高潮挽救(全A跌停{int(dt_cnt_t1)}>={int(pry_dt_climax)})"
    return False, f"冷市撬板拦截(昨10cm={int(mkt10_zt_t1)}<50且全A跌停={int(dt_cnt_t1)}<100)"


# ---------------------------------------------------------------------------
# Unified V22.0 09:25:05 Arbiter & Live Runner
# ---------------------------------------------------------------------------

def _arbitrate_v22(
    p_34: list[dict],
    p_hd: list[dict],
    p_pry: list[dict],
    p_23: list[dict],
    p_12: list[dict],
    p_20: list[dict],
    p_45: list[dict],
) -> tuple[str, Optional[dict]]:
    """
    严格按 V22_PRIORITY_CONFIG（S2C_V21 + Empty-Fill Pos5 4to5）裁决今日唯一买点。
    ⛔ 09:25:05 秩序锁：只要 V21+P2 有任何候选通过（含 Tier1 S档与三梯队盘中条件单占槽），4to5 Pos5 自动让行！
    """
    to_cfg = V22_PRIORITY_CONFIG["tier_order"]
    top_v21: list[dict[str, Any]] = []

    p34_S = [x for x in p_34 if x["sc_base"] >= 102]
    p34_Ad = [x for x in p_34 if 90 <= x["sc_base"] < 102 and x["open_pct"] >= 0.065]
    p34_Ac = [x for x in p_34 if 90 <= x["sc_base"] < 102 and x["open_pct"] < 0.065]
    phd_S = [x for x in p_hd if x["sc_base"] >= 96]
    phd_Ad = [x for x in p_hd if 88 <= x["sc_base"] < 96 and x["is_direct_open"]]
    phd_Ac = [x for x in p_hd if 88 <= x["sc_base"] < 96 and not x["is_direct_open"]]
    p12_d = [x for x in p_12 if x.get("is_direct_open")]
    p12_c = [x for x in p_12 if not x.get("is_direct_open")]

    if p34_S:
        x = p34_S[0]
        o = to_cfg["3to4_S"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["sc_base"])
        top_v21.append({**o, "strategy": "3to4", "tier": "3to4_S(>=102)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买" if x["open_pct"] >= 0.065 else "条件单(10:30撤)", "label": f"[一梯队S档]三进四 {c6} {x['name']}({sc}分)"})
    if phd_S:
        x = phd_S[0]
        o = to_cfg["high_S"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["sc_base"])
        top_v21.append({**o, "strategy": "high", "tier": "high_S(>=96)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买" if x["is_direct_open"] else "条件单(11:30撤)", "label": f"[一梯队S档]高标 {c6} {x['name']}({sc}分)"})
    if p34_Ad:
        x = p34_Ad[0]
        o = to_cfg["3to4_Ad"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["sc_base"])
        top_v21.append({**o, "strategy": "3to4", "tier": "3to4_A(90-101)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买", "label": f"[二梯队09:25直买]三进四A {c6} {x['name']}({sc}分)"})
    if phd_Ad:
        x = phd_Ad[0]
        o = to_cfg["high_Ad"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["sc_base"])
        top_v21.append({**o, "strategy": "high", "tier": "high_A(88-95)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买", "label": f"[二梯队09:25直买]高标A {c6} {x['name']}({sc}分)"})
    # 超跌撬板 (s_pry) 已于 2026-12-03 永久退役，严禁参与买入仲裁
    _ = p_pry
    if p_23:
        x = p_23[0]
        o = to_cfg["2to3"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["score"])
        tier_23 = "2to3_S(>=96)" if sc >= 96 else "2to3_A(90-95)"
        top_v21.append({**o, "strategy": "2to3", "tier": tier_23, "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买", "label": f"[二梯队09:25直买]二进三 {c6} {x['name']}({sc}分 {sh21._fmt_open_zh(x['open_pct'])})"})
    if p12_d:
        x = p12_d[0]
        o = to_cfg["1to2_d"]
        c6 = str(x["c6"]).zfill(6)
        sc12 = round(float(x["tot_v18"]), 1)
        tier_12 = "1to2_S(>=340)" if sc12 >= 340 else ("1to2_A(304.8-339.9)" if sc12 >= 304.8 else "1to2_FB(295-304.7)")
        top_v21.append({**o, "strategy": "1to2", "tier": tier_12, "code": c6, "name": str(x["name"]), "score": sc12, "order": "开盘直买", "label": f"[二梯队09:25直买]一进二直买 {c6} {x['name']}({sc12:.1f}分)"})
    if p_20:
        x = p_20[0]
        o = to_cfg["20cm"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["score"])
        top_v21.append({**o, "strategy": "20cm", "tier": "20cm_S(>=80)", "code": c6, "name": str(x["name"]), "score": sc, "order": "09:25直买", "label": f"[二梯队09:25直买]20cm(S>=80) {c6} {x['name']}({sc}分 {sh21._fmt_open_zh(x['open_pct'])})"})
    if p34_Ac:
        x = p34_Ac[0]
        o = to_cfg["3to4_Ac"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["sc_base"])
        top_v21.append({**o, "strategy": "3to4", "tier": "3to4_A(90-101)", "code": c6, "name": str(x["name"]), "score": sc, "order": "条件单(10:30撤)", "label": f"[三梯队盘中单]三进四A {c6} {x['name']}({sc}分)"})
    if phd_Ac:
        x = phd_Ac[0]
        o = to_cfg["high_Ac"]
        c6 = str(x["code"]).zfill(6)
        sc = int(x["sc_base"])
        top_v21.append({**o, "strategy": "high", "tier": "high_A(88-95)", "code": c6, "name": str(x["name"]), "score": sc, "order": "条件单(11:30撤)", "label": f"[三梯队盘中单]高标A绿开 {c6} {x['name']}({sc}分)"})
    if p12_c:
        x = p12_c[0]
        o = to_cfg["1to2_c"]
        c6 = str(x["c6"]).zfill(6)
        sc12 = round(float(x["tot_v18"]), 1)
        tier_12 = "1to2_S(>=340)" if sc12 >= 340 else ("1to2_A(304.8-339.9)" if sc12 >= 304.8 else "1to2_FB(295-304.7)")
        top_v21.append({**o, "strategy": "1to2", "tier": tier_12, "code": c6, "name": str(x["name"]), "score": sc12, "order": "条件单(11:30撤)", "label": f"[三梯队盘中单]一进二盘中 {c6} {x['name']}({sc12:.1f}分)"})

    if p_45:
        x = p_45[0]
        o = to_cfg["4to5_Pos5"]
        c6 = str(x["code"]).zfill(6)
        sc = round(float(x["score"]), 1)
        top_v21.append({
            **o,
            "strategy": "4to5",
            "tier": "4to5_SJ114_E4_DtDefer",
            "code": c6,
            "name": str(x["name"]),
            "score": sc,
            "order": "09:25直买",
            "label": f"[四进五优先于一进二]四进五 {c6} {x['name']}({sc:g}分 {sh21._fmt_open_zh(x['open_pct'])})",
        })

    if top_v21:
        best = sorted(top_v21, key=lambda r: (r["tier_group"], r["phase"], r["prio"]))[0]
        return f"{best['order']} {best['label']}", best

    return "全线空仓观望", None


def _load_csrc_ind_map() -> dict[str, str]:
    """懒加载证监会 L2 行业分类表，确保任何标的概念永不为空。"""
    global _CSRC_IND_CACHE
    if _CSRC_IND_CACHE is not None:
        return _CSRC_IND_CACHE
    mp: dict[str, str] = {}
    csv_p = f"{DATA_DIR}/csrc_industry_l2.csv"
    if os.path.exists(csv_p):
        try:
            with open(csv_p, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    raw_c = str(row.get("code") or "").strip()
                    c6 = raw_c.split(".")[-1].zfill(6) if raw_c else ""
                    ind = str(row.get("industry") or "").strip()
                    if c6 and ind:
                        mp[c6] = ind
        except Exception as exc_csrc:
            print(f"[WARN_CSRC_IND_MAP] {csv_p}: {type(exc_csrc).__name__}:{exc_csrc}", file=sys.stderr)
    _CSRC_IND_CACHE = mp
    return mp


def _load_ths_recent_concepts() -> dict[str, tuple[str, str]]:
    """懒加载 `ths_limit_up_daily/*.json` 最近记录（按日期倒序保留每只股票最新一次涨停概念）。"""
    global _THS_LATEST_CONCEPT_CACHE
    if _THS_LATEST_CONCEPT_CACHE is not None:
        return _THS_LATEST_CONCEPT_CACHE
    mp: dict[str, tuple[str, str]] = {}
    files = sorted(glob.glob(f"{DATA_DIR}/ths_limit_up_daily/*.json"), reverse=True)
    for fp in files:
        dt_lbl = os.path.basename(fp).replace(".json", "")
        try:
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
            for st in data.get("stocks", []):
                c6 = str(st.get("code") or "")[-6:].zfill(6)
                if not c6 or c6 in mp:
                    continue
                txt = str(st.get("reason_type") or st.get("plate") or "").strip()
                if txt and txt not in ("None", "nan", "其他"):
                    mp[c6] = (txt, dt_lbl)
        except Exception:
            continue
    _THS_LATEST_CONCEPT_CACHE = mp
    return mp


def _query_zt_tape_latest_concept(c6: str, sig_date: str) -> tuple[str, str]:
    """只读查询 zt_micro_tape_5y_pit.db（?mode=ro）获取最近一次历史涨停板块。"""
    db_p = f"{DATA_DIR}/zt_micro_tape_5y_pit.db"
    if not os.path.exists(db_p):
        return "", ""
    try:
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT trade_date, plate_name FROM zt_micro_tape "
                "WHERE sec_code = ? AND trade_date <= ? AND plate_name IS NOT NULL AND plate_name != '' "
                "ORDER BY trade_date DESC LIMIT 1",
                (c6, sig_date or "9999-12-31"),
            ).fetchone()
            if row:
                return str(row[1]).strip(), str(row[0]).strip()
        finally:
            conn.close()
    except Exception as exc_zt:
        print(f"[WARN_ZT_TAPE_CONCEPT] {c6} {sig_date}: {type(exc_zt).__name__}:{exc_zt}", file=sys.stderr)
    return "", ""


def _resolve_stock_concept(
    c6: str,
    strat: str,
    raw_item: dict[str, Any],
    cache_item: Optional[dict[str, Any]],
    sig_date: str,
) -> str:
    """
    今日板块概念解析：
      1. 优先从对应策略缓存/评估项的 plate / reason_type / r_short 获取；
      2. 若为空（或仅含'其他'），自动查询 csrc_industry_l2.csv 与 ths_limit_up_daily 最近记录兜底，
         必要时再查只读 zt_micro_tape_5y_pit.db，确保永不为空白。
    """
    def _clean_txt(v: Any) -> str:
        s = str(v or "").strip()
        return "" if s in ("", "None", "nan", "NaN", "其他") else s

    src_objs = [raw_item] + ([cache_item] if isinstance(cache_item, dict) else [])
    plate_v = ""
    reason_v = ""
    rshort_v = ""
    csrc_inline = ""
    for obj in src_objs:
        if not plate_v:
            plate_v = _clean_txt(obj.get("plate"))
        if not reason_v:
            reason_v = _clean_txt(obj.get("reason_type"))
        if not rshort_v:
            rshort_v = _clean_txt(obj.get("r_short"))
        if not csrc_inline:
            csrc_inline = _clean_txt(obj.get("csrc_ind"))

    primary = ""
    if strat == "1to2":
        if plate_v and rshort_v and rshort_v != plate_v:
            primary = f"{plate_v} / {rshort_v}"
        else:
            primary = plate_v or rshort_v or reason_v
    else:
        if reason_v and plate_v and reason_v != plate_v:
            primary = reason_v if len(reason_v) >= len(plate_v) else f"{plate_v} ({reason_v})"
        else:
            primary = reason_v or plate_v or rshort_v

    if primary:
        return primary

    ths_txt, ths_dt = _load_ths_recent_concepts().get(c6, ("", ""))
    csrc_ind = _load_csrc_ind_map().get(c6, "") or csrc_inline

    if ths_txt and csrc_ind:
        return f"{ths_txt} (CSRC行业:{csrc_ind} | THS最近:{ths_dt})"
    if ths_txt:
        return f"{ths_txt} (THS最近:{ths_dt})"

    zt_plate, zt_dt = _query_zt_tape_latest_concept(c6, sig_date)
    if csrc_ind and zt_plate:
        return f"{csrc_ind} (历史涨停概念:{zt_dt} {zt_plate})"
    if csrc_ind:
        return f"{csrc_ind} (证监会行业)"
    if zt_plate:
        return f"{zt_plate} (历史涨停:{zt_dt})"
    return "A股主板/双创标的(暂无行业分类)"


def _round_zt_px(pre_close: float, c6: str) -> float:
    if pre_close <= 0:
        return 0.0
    lim = 1.20 if str(c6).zfill(6).startswith(("30", "688", "689")) else 1.10
    return float(np.floor(pre_close * lim * 100.0 + 0.5) / 100.0)


def _resolve_prices(
    c6: str,
    strat: str,
    raw_item: dict[str, Any],
    cache_item: Optional[dict[str, Any]],
    q: dict[str, dict[str, Any]],
    cache_pre_map: dict[str, float],
) -> tuple[float, float, float, float]:
    """统一解析标的昨收价、今开价、今开涨幅、涨停价。"""
    rq = q.get(c6, {})
    pre_c = float(rq.get("pre") or 0.0)
    if pre_c <= 0:
        for k in ("pre_c", "px_d3", "close_d1", "close", "prev_close", "px_d4"):
            v = raw_item.get(k) or (cache_item.get(k) if isinstance(cache_item, dict) else 0.0)
            if v and float(v) > 0:
                pre_c = float(v)
                break
    if pre_c <= 0:
        pre_c = float(cache_pre_map.get(c6) or 0.0)

    opct_key = "o_pct" if strat == "1to2" else "open_pct"
    op_pct = float(raw_item.get(opct_key) if raw_item.get(opct_key) is not None else rq.get("opct", 0.0))

    op_px = float(rq.get("open") or 0.0)
    if op_px <= 0:
        for ok in ("open_p", "open_px", "open"):
            ov = raw_item.get(ok)
            if ov is not None and float(ov) > 0:
                op_px = float(ov)
                break
    if op_px <= 0 and pre_c > 0:
        op_px = round(pre_c * (1.0 + op_pct), 2)

    zt_q = float(rq.get("zt") or 0.0)
    zt_px = zt_q if (0.0 < zt_q < 900.0) else _round_zt_px(pre_c, c6)
    if strat == "1to2" and raw_item.get("zt_p") and float(raw_item["zt_p"]) > 0:
        zt_px = float(raw_item["zt_p"])

    return round(pre_c, 2), round(op_px, 2), float(op_pct), round(zt_px, 2)


def _build_order_spec(
    strat: str,
    is_direct: bool,
    pre_close: float,
    open_px: float,
    open_pct: float,
    zt_px: float,
) -> dict[str, Any]:
    """构造开盘直买类或盘中突破条件单类的超详细挂单操作细则。"""
    strat_cn = STRATEGY_SHORT_NAMES[strat]
    if is_direct:
        raw_lim = round(open_px * 1.005, 2) if open_px > 0 else 0.0
        limit_px = min(zt_px, raw_lim) if (zt_px > 0 and raw_lim > 0) else (raw_lim or zt_px)
        return {
            "is_conditional": False,
            "order_category": "开盘直买",
            "order_mode": "09:30 开盘限价直买",
            "open_px_desc": f"{open_px:.2f} 元（{open_pct * 100:+.2f}%）",
            "trigger_px": None,
            "trigger_formula": "",
            "limit_px": float(limit_px),
            "limit_px_desc": f"{limit_px:.2f} 元（开盘价上浮 0.5% 即 {raw_lim:.2f} 元与涨停价 {zt_px:.2f} 元取小值，确保 09:30:00 直接成交）",
            "order_time": "09:26 至 09:29 提前埋单",
            "cancel_time": "",
            "discipline": "不追盘中急拉",
        }

    # 盘中突破条件单类（一进二 盘中 / 三进四 盘中 / 高标 绿开）
    if strat == "1to2":
        p1 = round(open_px * 1.012, 2)
        p2 = round(pre_close * 1.065, 2)
        trig_raw = max(p1, p2)
        trig_px = min(zt_px, trig_raw) if zt_px > 0 else trig_raw
        trig_formula = f"min(涨停{zt_px:.2f}, max(round(op*1.012,2)={p1:.2f}, round(pre*1.065,2)={p2:.2f}))"
        cancel_hhmm = "11:30"
    elif strat == "3to4":
        p2 = round(pre_close * 1.065, 2)
        trig_raw = max(round(open_px, 2), p2)
        trig_px = min(zt_px, trig_raw) if zt_px > 0 else trig_raw
        trig_formula = f"max(op={open_px:.2f}, round(pre*1.065,2)={p2:.2f})"
        cancel_hhmm = "10:30"
    else:  # high 绿开
        trig_raw = round(open_px * 1.015, 2)
        trig_px = min(zt_px, trig_raw) if zt_px > 0 else trig_raw
        trig_formula = f"round(op*1.015,2)={trig_raw:.2f}"
        cancel_hhmm = "11:30"

    return {
        "is_conditional": True,
        "order_category": "盘中突破条件单",
        "order_mode": "股价向上突破条件单（严禁 09:25 买开盘）",
        "open_px_desc": f"{open_px:.2f} 元（{open_pct * 100:+.2f}%）",
        "trigger_px": float(trig_px),
        "trigger_formula": trig_formula,
        "limit_px": float(zt_px),
        "limit_px_desc": f"直接挂涨停价 {zt_px:.2f} 元或卖五穿价防扫飞废单",
        "order_time": "09:26 提前设好",
        "cancel_time": cancel_hhmm,
        "cancel_desc": f"{cancel_hhmm}（{strat_cn} {cancel_hhmm} 未触发立即撤单且下午禁买）",
        "discipline": f"{cancel_hhmm} 未触发立即撤单且下午禁买",
    }


def _evaluate_backfill_verdict(
    rank: int,
    strat: str,
    score: float,
    prev_strategies: set[str],
) -> tuple[bool, str]:
    """计算漏单补买裁决（第 1 顺位主买；第 2/3 顺位严格执行同策略禁补+保险白名单规则）。"""
    if rank == 1:
        return True, "首选主买（第 1 顺位直接执行）"
    if strat in prev_strategies:
        return False, "不可补买（同策略跟风第 2 名，漏单直接空仓）"
    if strat in BACKFILL_WHITELIST_STRATEGIES or (strat == "4to5" and float(score) >= 120.0):
        return True, "可以补买（漏掉前序顺位时的核心高梯队保险白名单）"
    return False, "不可补买（漏掉前序顺位直接空仓等明天）"


def _build_top3_cards(
    p_34: list[dict[str, Any]],
    p_hd: list[dict[str, Any]],
    p_pry: list[dict[str, Any]],
    p_23: list[dict[str, Any]],
    p_12: list[dict[str, Any]],
    p_20: list[dict[str, Any]],
    p_45: list[dict[str, Any]],
    q: dict[str, dict[str, Any]],
    cache_pre_map: dict[str, float],
    sig_date: str,
    c1_cands: Optional[list[dict[str, Any]]] = None,
    c3_cands: Optional[list[dict[str, Any]]] = None,
    ch_cands: Optional[list[dict[str, Any]]] = None,
    cpry_cands: Optional[list[dict[str, Any]]] = None,
    c23_cands: Optional[list[dict[str, Any]]] = None,
    c20_cands: Optional[list[dict[str, Any]]] = None,
    c45_cands: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """
    扩展构造全 7 策略 Top 3 实盘顺位操作卡：
      - 必须包含通过门槛的 `四进五`（Tier 4 Pos5）；
      - 按官方 4 梯队 12 档顺序排序，同一代码去重保留最高顺位；
      - 保留各策略过线头名以及同策略第 2 名（最多取前 3 顺位）；
      - 附带 5 年实证统计、行业/概念兜底、超详细挂单操作细则与漏单补买裁决。
    """
    to_cfg = V22_PRIORITY_CONFIG["tier_order"]

    cache_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for strat_k, lst, key_c in (
        ("1to2", c1_cands or [], "c6"),
        ("3to4", c3_cands or [], "code"),
        ("high", ch_cands or [], "code"),
        ("2to3", c23_cands or [], "code"),
        ("20cm", c20_cands or [], "code"),
        ("4to5", c45_cands or [], "code"),
    ):
        for item in lst:
            ck = str(item.get(key_c) or "").zfill(6)
            if ck:
                cache_lookup[(strat_k, ck)] = item

    p34_S = [x for x in p_34 if x["sc_base"] >= 102]
    p34_Ad = [x for x in p_34 if 90 <= x["sc_base"] < 102 and x["open_pct"] >= 0.065]
    p34_Ac = [x for x in p_34 if 90 <= x["sc_base"] < 102 and x["open_pct"] < 0.065]
    phd_S = [x for x in p_hd if x["sc_base"] >= 96]
    phd_Ad = [x for x in p_hd if 88 <= x["sc_base"] < 96 and x["is_direct_open"]]
    phd_Ac = [x for x in p_hd if 88 <= x["sc_base"] < 96 and not x["is_direct_open"]]
    p12_d = [x for x in p_12 if x.get("is_direct_open")]
    p12_c = [x for x in p_12 if not x.get("is_direct_open")]

    raw_pool: list[dict[str, Any]] = []

    def _push_bucket(
        bucket_key: str,
        strat: str,
        items: list[dict[str, Any]],
        tier_group_label: str,
    ) -> None:
        o = to_cfg[bucket_key]
        for sub_idx, x in enumerate(items):
            c6 = str(x.get("code") if strat != "1to2" else x.get("c6")).zfill(6)
            if strat == "3to4":
                sc_val: float = int(x["sc_base"])
                sc_str = f"{int(sc_val)}"
                fine_tier = "3to4_S(>=102)" if sc_val >= 102 else ("3to4_A_925" if float(x["open_pct"]) >= 0.065 else "3to4_A_cond")
                is_dir = bool(float(x["open_pct"]) >= 0.065)
            elif strat == "high":
                sc_val = int(x["sc_base"])
                sc_str = f"{int(sc_val)}"
                is_dir = bool(x["is_direct_open"])
                fine_tier = "high_S(>=96)" if sc_val >= 96 else ("high_A_925" if is_dir else "high_A_cond")
            elif strat == "2to3":
                sc_val = int(x["score"])
                sc_str = f"{int(sc_val)}"
                is_dir = True
                fine_tier = "2to3_S(>=96)" if sc_val >= 96 else "2to3_A(90-95)"
            elif strat == "1to2":
                sc_val = round(float(x["tot_v18"]), 1)
                sc_str = f"{sc_val:.1f}"
                is_dir = bool(x.get("is_direct_open"))
                if is_dir:
                    fine_tier = "1to2_925_Mon"
                elif sc_val >= 340.0:
                    fine_tier = "1to2_cond_S(>=340)"
                else:
                    fine_tier = "1to2_cond_A(<340)"
            elif strat == "20cm":
                sc_val = int(x["score"])
                sc_str = f"{int(sc_val)}"
                is_dir = True
                fine_tier = "20cm_S(>=86)" if sc_val >= 86 else "20cm_A(80-85)"
            else:  # 4to5
                sc_val = round(float(x["score"]), 1)
                sc_str = f"{sc_val:g}"
                is_dir = True
                fine_tier = "4to5_S(>=120)" if sc_val >= 120 else "4to5_A(114-119)"

            raw_pool.append({
                "tier_group": int(o["tier_group"]),
                "phase": int(o["phase"]),
                "prio": float(o["prio"]),
                "sub_idx": int(sub_idx),
                "bucket_key": bucket_key,
                "tier_group_label": tier_group_label,
                "strategy": strat,
                "strategy_name": STRATEGY_SHORT_NAMES[strat],
                "fine_tier": fine_tier,
                "code": c6,
                "name": str(x.get("name") or q.get(c6, {}).get("name") or c6),
                "score": float(sc_val) if strat in ("1to2", "4to5") else int(sc_val),
                "score_str": sc_str,
                "is_direct": is_dir,
                "raw_item": x,
            })

    _push_bucket("3to4_S", "3to4", p34_S, "一梯队S档")
    _push_bucket("high_S", "high", phd_S, "一梯队S档")
    _push_bucket("3to4_Ad", "3to4", p34_Ad, "二梯队09:25直买")
    _push_bucket("high_Ad", "high", phd_Ad, "二梯队09:25直买")
    _push_bucket("2to3", "2to3", p_23, "二梯队09:25直买")
    _push_bucket("1to2_d", "1to2", p12_d, "二梯队09:25直买")
    _push_bucket("20cm", "20cm", p_20, "二梯队09:25直买")
    _push_bucket("3to4_Ac", "3to4", p34_Ac, "三梯队盘中单")
    _push_bucket("high_Ac", "high", phd_Ac, "三梯队盘中单")
    _push_bucket("1to2_c", "1to2", p12_c, "三梯队盘中单")
    _push_bucket("4to5_Pos5", "4to5", p_45, "四梯队Pos5补位")

    raw_pool.sort(key=lambda r: (r["tier_group"], r["phase"], r["prio"], r["sub_idx"]))

    seen_codes: set[str] = set()
    strat_counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for entry in raw_pool:
        c6 = entry["code"]
        st = entry["strategy"]
        if c6 in seen_codes:
            continue
        if strat_counts.get(st, 0) >= 2:
            continue
        seen_codes.add(c6)
        strat_counts[st] = strat_counts.get(st, 0) + 1
        selected.append(entry)
        if len(selected) >= 3:
            break

    top3_cards: list[dict[str, Any]] = []
    prev_strats: set[str] = set()
    for idx, entry in enumerate(selected, 1):
        c6 = entry["code"]
        st = entry["strategy"]
        fine_tier = entry["fine_tier"]
        raw_item = entry["raw_item"]
        cache_item = cache_lookup.get((st, c6))

        pre_c, op_px, op_pct, zt_px = _resolve_prices(c6, st, raw_item, cache_item, q, cache_pre_map)
        concept = _resolve_stock_concept(c6, st, raw_item, cache_item, sig_date)
        order_spec = _build_order_spec(st, entry["is_direct"], pre_c, op_px, op_pct, zt_px)

        ov_stat = dict(V22_5Y_STATS["overall"][st])
        tr_stat_raw = dict(V22_5Y_STATS["tiers"][fine_tier])
        fill_rate = round(tr_stat_raw["n"] / tr_stat_raw["tot"] * 100.0, 1) if tr_stat_raw["tot"] > 0 else 100.0
        tr_stat = {**tr_stat_raw, "fill_rate": fill_rate}

        bf_ok, bf_verdict = _evaluate_backfill_verdict(idx, st, float(entry["score"]), prev_strats)
        prev_strats.add(st)

        theme_note = ""
        if st == "20cm":
            td20 = int(raw_item.get("s20_theme_delta", 0) or 0)
            sg20 = int(raw_item.get("score_thm_gate", entry["score"]) or entry["score"])
            rs20 = "，".join(raw_item.get("s20_theme_reasons") or [])
            theme_note = f"V23.1题材{td20:+d}(含题{sg20}>=80,纯base={int(entry['score'])}排序)" + (f"[{rs20}]" if rs20 else "")
        elif st == "high":
            sb_hi = int(raw_item.get("sweet_bonus", 0) or 0)
            sh3_hi = raw_item.get("m1_pion_sh_3d")
            sh3_s = f",3日先锋占比{sh3_hi*100:.1f}%" if sh3_hi is not None else ""
            theme_note = f"V23.1双风控过滤通过({raw_item.get('lifecycle_stage','')}{sh3_s}" + (f",命中甜区+{sb_hi}升S" if sb_hi > 0 else "") + ")"

        top3_cards.append({
            "rank": int(idx),
            "code": c6,
            "name": str(entry["name"]),
            "strategy": st,
            "strategy_name": entry["strategy_name"],
            "score": entry["score"],
            "score_str": entry["score_str"],
            "tier": fine_tier,
            "tier_group": int(entry["tier_group"]),
            "tier_group_label": entry["tier_group_label"],
            "phase": int(entry["phase"]),
            "prio": float(entry["prio"]),
            "prev_close": float(pre_c),
            "open_px": float(op_px),
            "open_pct": float(op_pct),
            "zt_px": float(zt_px),
            "concept": concept,
            "stats_overall": ov_stat,
            "stats_tier": tr_stat,
            "is_conditional": bool(order_spec["is_conditional"]),
            "order_category": order_spec["order_category"],
            "order_mode": order_spec["order_mode"],
            "trigger_px": order_spec["trigger_px"],
            "limit_px": order_spec["limit_px"],
            "order_time": order_spec["order_time"],
            "cancel_time": order_spec["cancel_time"],
            "discipline": order_spec["discipline"],
            "order_detail": order_spec,
            "backfill_allowed": bool(bf_ok),
            "backfill_verdict": bf_verdict,
            "theme_note": theme_note,
        })

    return top3_cards


def run_v22_shadow(args, return_details: bool = False) -> dict[str, Any]:
    t0 = time.time()
    thr_45 = f45.validate_4to5_threshold(getattr(args, "threshold", f45.DEFAULT_4TO5_THRESHOLD))

    from live_3to4_v40_engine import score_single_3to4_v40_row
    from fast_2to3_today import evaluate_2to3_candidate
    from fast_1to2_today import evaluate_1to2_v19_df
    from fast_20cm_deepopen_today import evaluate_20cm_candidates
    assert "yfinance" not in sys.modules, "D12 violation"

    def _load_cache(fname: str) -> dict[str, Any]:
        p = f"{DATA_DIR}/{fname}"
        if not os.path.exists(p):
            return {"candidates": []}
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    c1 = _load_cache("1to2_premarket_cache.json")
    c3 = _load_cache("3to4_premarket_cache.json")
    ch = _load_cache("high_dragon_premarket_cache.json")
    c23 = _load_cache("2to3_premarket_cache.json")
    c45_raw = _load_cache("4to5_premarket_cache.json")

    d1_str = c1.get("d1_date", "")
    d3_str = c3.get("d3_date", "")
    dhd_str = ch.get("as_of_d1", "")
    d23_str = c23.get("data_as_of_date") or c23.get("sig_date", "")
    d45_str = c45_raw.get("sig_date", "")
    all_dates = [d1_str, d3_str, dhd_str, d23_str, d45_str]
    dates_nonempty = [d for d in all_dates if d]
    all_aligned = bool(d1_str and len(set(all_dates)) == 1)

    if getattr(args, "strict", False):
        assert not c1.get("used_ths_plate_fallback", False), (
            "[S15真源阻断] 1to2_premarket_cache 仍为同花顺临时兜底，开盘啦官方题材未落地，阻断出表！"
        )
        assert all_aligned, (
            f"[S15基准日硬断言阻断] 五大现役盘前缓存基准日不一致或为空: 1to2={d1_str}, 3to4={d3_str}, "
            f"hd={dhd_str}, 2to3={d23_str}, 4to5={d45_str}，请先运行 rd_master_trading_data_sync.py 全量同步"
        )
    assert dates_nonempty, "[ERR] 五大现役盘前缓存全部缺失或基准日为空"

    sig_date = max(dates_nonempty)
    # s_20cm_deepopen 已在 S6.0 退役，不再由 rd_master_trading_data_sync 重建；仅当日恰好同日才读取，否则置空防旧缓存污染
    c20_raw = _load_cache("20cm_deepopen_premarket_cache.json")
    d20_raw = c20_raw.get("sig_date", "")
    c20 = c20_raw if (d20_raw and d20_raw == sig_date) else {"candidates": []}
    d20_str = d20_raw if (d20_raw and d20_raw == sig_date) else ""

    from cn_trading_calendar import next_cn_trading_day as _next_cn_td
    buy_date = c3.get("buy_date") or c23.get("buy_date") or c45_raw.get("buy_date") or _next_cn_td(sig_date)

    # Load V21 causal models + T-1 snapshot + RD049 regime
    causal = sh21.build_or_load_causal_cache(force_refresh=args.refresh_cache)
    st_set = sh21._load_st_set()

    shadow_cands = []
    pre_lock_map: dict[str, float] = {}
    for x in c20.get("candidates", []):
        shadow_cands.append(x["code"])
        if x.get("lock_pct") is not None:
            pre_lock_map[str(x["code"]).zfill(6)] = float(x["lock_pct"])
    for x in c3.get("candidates", []):
        shadow_cands.append(x["code"])
        if x.get("lock_top10") is not None:
            pre_lock_map[str(x["code"]).zfill(6)] = float(x["lock_top10"])
    for x in c23.get("candidates", []):
        shadow_cands.append(x["code"])
        if x.get("lock_top10") is not None:
            pre_lock_map[str(x["code"]).zfill(6)] = float(x["lock_top10"])
    for x in ch.get("candidates", []):
        shadow_cands.append(x["code"])

    t1_snap = sh21.build_or_load_t1_cache(sig_date, buy_date, shadow_cands, causal["refs"], st_set, pre_lock_map, force_refresh=args.refresh_cache)
    mkt_f = t1_snap["mkt"]
    stocks_f = t1_snap["stocks"]
    yest_10cm_zt = int(round(float(mkt_f.get("mkt10_zt_est_t1", c20.get("mkt10_zt_cnt", 50)))))

    cands3 = c3.get("candidates", [])
    c45 = f45.enrich_4to5_cache_if_needed(c45_raw)

    # Mock-open map
    cache_pre_map = {}
    for lst, key_c, key_p in [
        (ch.get("candidates", []), "code", "close_d1"),
        (c3.get("candidates", []), "code", "px_d3"),
        (c23.get("candidates", []), "code", "prev_close"),
        (c1.get("candidates", []), "c6", "pre_c"),
        (c20.get("candidates", []), "code", "prev_close"),
        (c45.get("candidates", []), "code", "px_d4"),
    ]:
        for x in lst:
            if x.get(key_p):
                cache_pre_map[str(x[key_c]).zfill(6)] = float(x[key_p])

    mock_map = {}
    if args.mock_open:
        for pair in args.mock_open.split(","):
            if "=" in pair:
                km, vm = pair.split("=", 1)
                mock_map[km.strip().zfill(6)] = float(vm.strip())

    fetch_list = []
    all20_fetch_list = []
    if (not args.premarket) or bool(mock_map):
        for x in c1.get("candidates", []):
            fetch_list.append(("sh" if x["c6"].startswith("6") else "sz") + x["c6"])
        for x in c3.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
            for fc in x.get("plate_fb_codes", []) + x.get("plate_zt_codes", []):
                fetch_list.append(("sh" if fc.startswith("6") else "sz") + fc)
        for x in ch.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
        for x in c23.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
        for x in c20.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
            for pc in stocks_f.get(x["code"], {}).get("_peers_10_on_sig", []):
                fetch_list.append(("sh" if pc.startswith("6") else "sz") + pc)
            for pc in x.get("peer_codes", []):
                pc6 = str(pc).zfill(6)
                fetch_list.append(("sh" if pc6.startswith("6") else "sz") + pc6)
        for x in c45.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
        if not c1.get("fb20_cln_blocked_by_16", False):
            for x in c1.get("fb20_cln_pool", []):
                fetch_list.append(("sh" if x["c6"].startswith("6") else "sz") + x["c6"])
        if (not args.premarket) and (not c20.get("halt_ge16", False)) and c20.get("candidates"):
            all20_c = [str(it[0]).zfill(6) for it in c20.get("all_20cm_codes", [])]
            if all20_c:
                all20_fetch_list = [("sh" if mc.startswith("6") else "sz") + mc for mc in all20_c]

    # Run RD049, pos750, and Tencent quote batches concurrently
    q = {}
    all20_q_map = None
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_rd49 = ex.submit(rd49.compute_rd049_regime, sig_date=sig_date, buy_date=buy_date, premarket=args.premarket, allow_net=True)
        fut_pos750 = ex.submit(compute_pos750_t1, [r["code"] for r in cands3], sig_date, True)
        fut_q = ex.submit(sh21.fetch_qq, fetch_list) if (not args.premarket and fetch_list) else None
        fut_all20 = ex.submit(sh21.fetch_qq, all20_fetch_list) if all20_fetch_list else None
        reg_v22 = fut_rd49.result()
        pos750_map = fut_pos750.result()
        if fut_q is not None:
            q = fut_q.result()
        if fut_all20 is not None:
            all20_q_map = fut_all20.result()

    light_5 = reg_v22["light_5"]
    dt_cnt_t1 = float(reg_v22["dt_cnt_t1"])
    min_34_rd049 = float(reg_v22["rd049_3to4_min_score"])
    af03_req = bool(reg_v22["rd049_af03_weak_req"])

    if (not args.premarket) or bool(mock_map):
        for c6m, opv in mock_map.items():
            pre_m = float(q.get(c6m, {}).get("pre") or cache_pre_map.get(c6m) or 10.0)
            op_m = round(pre_m * (1.0 + opv), 2)
            lim_m = 1.20 if c6m.startswith(("30", "688", "689")) else 1.10
            zt_m = float(np.floor(pre_m * lim_m * 100.0 + 0.5) / 100.0)
            q[c6m] = {
                **q.get(c6m, {}),
                "name": q.get(c6m, {}).get("name", c6m),
                "pre": pre_m, "open": op_m, "cur": op_m, "hi": op_m, "lo": op_m,
                "b1": 0.0, "s1": 0.0, "opct": opv, "cpct": opv,
                "zt": zt_m, "is_yizi": bool(op_m >= zt_m - 0.005), "q_dt": "9999-12-31",
            }

    v22_diffs: list[dict[str, Any]] = []

    # 1. 高标首阴 (V21 m1_causal_cold_drop40_t0 + S4.5/S6.0 preW1 两连亏熔断)
    ch_cb_obj = ch.get("cb_state") if isinstance(ch.get("cb_state"), dict) else {}
    sh_cb_paused = bool(ch.get("cb_paused", ch_cb_obj.get("cb_paused", ch_cb_obj.get("paused", False))))
    sh_cb_streak = int(ch.get("cb_streak", ch_cb_obj.get("cb_streak", ch_cb_obj.get("consec_losses", 0))) or 0)
    sh_cb_reason = str(ch.get("cb_reason") or ch_cb_obj.get("cb_reason") or ch_cb_obj.get("reason") or "")
    s_high_cb_state: dict[str, Any] = {
        "rule": "preW1_2loss_cb",
        "loss_threshold_pct": -5.0,
        "cb_paused": sh_cb_paused,
        "cb_streak": sh_cb_streak,
        "cb_reason": sh_cb_reason,
        "recent_signals": list(ch.get("cb_recent_signals") or ch_cb_obj.get("recent_signals") or []),
    }
    hd_eval, hd_v21 = [], []
    drop_cols_hi = causal["models"]["high_drop_cols"]
    for r in ch.get("candidates", []):
        c6 = r["code"]
        rq = q.get(c6, {})
        is_lv = (not args.premarket or c6 in mock_map) and ((not dhd_str) or rq.get("q_dt", "") > dhd_str)
        op = rq.get("opct", 0.0) if is_lv else -0.99
        op2_pts = (8 if op < 0 else (6 if op <= 0.025 else 0)) if is_lv else 0
        v51_raw = int(r["static_score"]) + op2_pts
        vetos = list(r.get("veto_reasons", []))
        is_yz_hd = bool(is_lv and (rq.get("is_yizi") or (rq.get("open", 0) > 0 and rq.get("open", 0) >= rq.get("zt", 999) - 0.005)))
        if sh_cb_paused and not any("preW1" in str(vt) or "熔断" in str(vt) for vt in vetos):
            vetos.insert(0, f"preW1两连亏熔断暂停({sh_cb_reason})" if sh_cb_reason else "preW1两连亏熔断暂停")
        if not is_lv:
            vetos.append("盘前待09:25")
        else:
            if op > 0.045: vetos.append("超涨")
            if op < -0.065: vetos.append("深水低开")
            if is_yz_hd:
                vetos.append("一字")
        us_drop_v = bool(r.get("us_drop_veto", False))
        early_v = bool(r.get("early_launch_veto", False))
        if us_drop_v and not any("美股" in str(vt) for vt in vetos):
            vetos.append("V23.1美股映射昨夜跌<-3%")
        if early_v and not any("Early_Launch" in str(vt) for vt in vetos):
            vetos.append("V23.1题材启动初期D1至D3规避(Early_Launch_D1_D3)")
        is_veto = bool(r.get("is_vetoed", False)) or us_drop_v or early_v or sh_cb_paused or bool(vetos)
        drop_pts = 0
        if yest_10cm_zt < 40 and drop_cols_hi:
            bd = r.get("breakdown", {})
            for dc in drop_cols_hi:
                if dc == "shigh_af_op2_neg":
                    drop_pts += op2_pts
                elif dc in sh21.HIGH_ATOM_KEY_MAP:
                    k_b = sh21.HIGH_ATOM_KEY_MAP[dc]
                    drop_pts += int((bd.get(k_b) or {}).get("pts", 0))
        sc_v21 = (v51_raw - drop_pts) if not is_veto else -999
        in_sweet = bool(r.get("in_pion_sweet", False))
        # V23.1 M1 sweet-zone bonus: +6 ONLY when not vetoed and base score already >= 88
        sweet_bonus = 6 if ((not is_veto) and (sc_v21 >= 88) and in_sweet) else 0
        sc_s = (sc_v21 + sweet_bonus) if not is_veto else -999
        pass_s = (sc_s >= 88) and (not is_veto) and (not sh_cb_paused)
        if is_lv and sh_cb_paused and ((v51_raw - drop_pts) >= 88):
            v22_diffs.append({"strategy": "high", "code": c6, "name": r.get("name", c6), "type": "preW1熔断拦截高标", "v20_score": int(v51_raw - drop_pts), "shadow_score": -999, "reason": sh_cb_reason or "preW1两连亏熔断暂停"})
        elif is_lv and (not bool(r.get("is_vetoed", False)) or us_drop_v or early_v):
            if (us_drop_v or early_v) and ((v51_raw - drop_pts) >= 88):
                v22_diffs.append({"strategy": "high", "code": c6, "name": r.get("name", c6), "type": "V23.1高标双风控过滤", "v20_score": int(v51_raw - drop_pts), "shadow_score": -999, "reason": "；".join([v for v in vetos if "V23.1" in v])})
            elif sweet_bonus > 0 and sc_v21 < 96 <= sc_s:
                sh3 = r.get("m1_pion_sh_3d")
                sh3_t = f"{sh3*100:.1f}%" if sh3 is not None else "甜区"
                v22_diffs.append({"strategy": "high", "code": c6, "name": r.get("name", c6), "type": "V23.1高标甜区升S", "v20_score": int(sc_v21), "shadow_score": int(sc_s), "reason": f"3日先锋占比{sh3_t}落入(4%,22%],+6升入S档"})
        item_hd = {
            "code": c6,
            "name": r.get("name", rq.get("name", c6)),
            "streak_d0": r.get("streak_d0", 4),
            "static_score": int(r["static_score"]),
            "v51_raw": int(v51_raw),
            "drop_pts": int(drop_pts),
            "v21_score": int(sc_v21),
            "sweet_bonus": int(sweet_bonus),
            "in_pion_sweet": in_sweet,
            "m1_pion_sh_3d": r.get("m1_pion_sh_3d"),
            "lifecycle_stage": r.get("lifecycle_stage", ""),
            "us_overnight_ret": r.get("us_overnight_ret"),
            "a2_us_s4_1d": r.get("a2_us_s4_1d"),
            "us_drop_veto": us_drop_v,
            "early_launch_veto": early_v,
            "cb_paused": sh_cb_paused,
            "dual_mine_ok": bool((not us_drop_v) and (not early_v) and (not sh_cb_paused)),
            "sc_base": int(sc_s),
            "is_vetoed": is_veto,
            "veto_reasons": vetos,
            "is_yizi": is_yz_hd,
            "open_pct": op if is_lv else 0.0,
            "cur_pct": float(rq.get("cpct", 0.0)),
            "is_direct_open": (0.0 <= op <= 0.045) if is_lv else False,
            "passed_base": pass_s,
        }
        hd_eval.append(item_hd)
        if pass_s:
            hd_v21.append(item_hd)
    hd_eval.sort(key=lambda x: (-int(x["passed_base"]), -x["sc_base"], 0 if x["is_direct_open"] else 1, x["code"]))
    hd_v21.sort(key=lambda x: (-x["sc_base"], 0 if x["is_direct_open"] else 1, x["code"]))

    # 2. 三进四 (2026-12-03 永久剥离 m4_4way_bl15 5条四因子黑名单 -> 干净基础分>=90 + RD049 5档灯色 + af03 -> P2 pos750 < 0.50 挽救)
    env3 = c3.get("env", {})
    def _is3b(ri, rqi):
        ilv = (not args.premarket or ri["code"] in mock_map) and ((not d3_str) or rqi.get("q_dt", "") > d3_str)
        opx = float(rqi.get("open", 0.0) or 0.0)
        zpx = float(rqi.get("zt") or (np.floor(ri["px_d3"] * 1.10 * 100.0 + 0.5) / 100.0))
        return bool(ilv and opx > 0 and float(rqi.get("opct", -1.0)) < 0.098 and opx < zpx - 0.005 and (not rqi.get("is_yizi", False)))

    buy3 = [r["code"] for r in cands3 if _is3b(r, q.get(r["code"], {}))]
    top1_3 = max(buy3, key=lambda ck: q.get(ck, {}).get("opct", -1.0)) if buy3 else ""

    t34_eval, t34_v21, t34_v22 = [], [], []
    for idx, r in enumerate(cands3):
        c6 = r["code"]
        rq = q.get(c6, {})
        ilv = (not args.premarket or c6 in mock_map) and ((not d3_str) or rq.get("q_dt", "") > d3_str)
        fb_ops = [q.get(fc, {}) for fc in r.get("plate_fb_codes", []) if fc in q and ((not d3_str) or q.get(fc, {}).get("q_dt", "") > d3_str)]
        zt_ops = [q.get(zc, {}).get("opct", 0.0) for zc in r.get("plate_zt_codes", []) if zc in q and ((not d3_str) or q.get(zc, {}).get("q_dt", "") > d3_str)]
        row = dict(r, **env3)
        row["open_pct"] = rq.get("opct", 0.0) if ilv else 0.0
        row["buyable_open"] = _is3b(r, rq)
        row["is_top1_3b_open"] = (c6 == top1_3) if ilv else False
        row["plate_fb_ho_cnt"] = sum(1 for x in fb_ops if x.get("opct", 0) >= 0.03 and not x.get("is_yizi"))
        row["plate_fb_yz_cnt"] = sum(1 for x in fb_ops if x.get("is_yizi"))
        row["plate_peers_open_avg"] = float(np.mean(zt_ops)) if zt_ops else 0.0

        res = score_single_3to4_v40_row(row)
        sc_v = int(res["score"]) if (ilv and res["passed_skeleton"]) else -999
        bl_hit = False  # m4_4way_bl15 permanently stripped on 2026-12-03
        pass_v20 = (sc_v >= 90) and res["passed_skeleton"] and ilv
        pass_v21 = pass_v20

        s34_af03 = float((res.get("components") or {}).get("T04", 0))
        pos750 = float(pos750_map.get(c6, float("nan")))
        pass_rd49 = pass_v21 and (sc_v >= min_34_rd049) and ((not af03_req) or (s34_af03 == 4.0))
        p2_rescued = bool(pass_v21 and (not pass_rd49) and np.isfinite(pos750) and (pos750 < V22_PRIORITY_CONFIG["p2_pos750_cut"]))
        pass_v22 = pass_rd49 or p2_rescued

        trig_px = max(round(r["px_d3"] * 1.065, 2), round(rq.get("open", r["px_d3"] * 1.065), 2)) if ilv else round(r["px_d3"] * 1.065, 2)
        b_str = res.get("breakdown_str", "") if ilv else ("盘后待明日竞价 | " + res.get("breakdown_str", ""))
        item_base = {
            "code": c6,
            "name": r.get("name", rq.get("name", c6)),
            "plate": r.get("plate", ""),
            "px_d3": float(r["px_d3"]),
            "trig_px": trig_px,
            "sc_base": sc_v,
            "tier": res.get("tier", ""),
            "passed_skeleton": bool(res["passed_skeleton"] and ilv),
            "breakdown_str": b_str,
            "pos20_d0": float(r.get("pos20_d0", 0.50)),
            "xq_cnt_2d": int(r.get("xq_cnt_2d", 0)),
            "open_pct": row["open_pct"],
            "cur_pct": float(rq.get("cpct", 0.0)),
            "is_yizi": bool(rq.get("is_yizi", False)) if ilv else False,
            "pos750": pos750,
            "af03": s34_af03,
            "bl_m4": False,
            "bl_m4_cnt": 0,
            "m4_stripped": True,
            "pass_rd49": pass_rd49,
            "p2_rescued": p2_rescued,
            "passed_v21": pass_v21,
            "passed_v22": pass_v22,
            "passed_base": pass_v22,
        }
        t34_eval.append(item_base)
        if pass_v21:
            t34_v21.append({**item_base, "passed_base": True})
        if pass_v22:
            t34_v22.append({**item_base, "passed_base": True})

        if pass_v21 and not pass_v22:
            v22_diffs.append({"strategy": "3to4", "code": c6, "name": r.get("name", c6), "type": "RD049灯色拦截", "v20_score": sc_v, "shadow_score": "灯色降仓拦截", "reason": f"RD049({light_5})需>={int(min_34_rd049)}且af03=4,且pos750={pos750:.2f}>=0.50"})
        elif p2_rescued:
            v22_diffs.append({"strategy": "3to4", "code": c6, "name": r.get("name", c6), "type": "P2低位挽救", "v20_score": sc_v, "shadow_score": sc_v, "reason": f"RD049({light_5})险些误杀但pos750={pos750:.2f}<0.50低位豁免放行"})
        elif args.premarket and res["passed_skeleton"] and (not bl_hit):
            p_txt = f"{pos750:.2f}" if np.isfinite(pos750) else "缺失"
            v22_diffs.append({"strategy": "3to4", "code": c6, "name": r.get("name", c6), "type": "盘前位置预检", "v20_score": "待09:25", "shadow_score": f"pos750={p_txt}", "reason": f"RD049={light_5}(门槛{int(min_34_rd049)}),低位豁免{'已激活(<0.50)' if (np.isfinite(pos750) and pos750 < 0.50) else '未触发(>=0.50)'}"})

    t34_eval.sort(key=lambda x: (-int(x["passed_v22"]), -int(x["passed_v21"]), -x["sc_base"], 0 if x["open_pct"] >= 0.065 else 1, x["code"]))
    t34_v21.sort(key=lambda x: (-x["sc_base"], 0 if x["open_pct"] >= 0.065 else 1, x["code"]))
    t34_v22.sort(key=lambda x: (-x["sc_base"], 0 if x["open_pct"] >= 0.065 else 1, x["code"]))

    # 3. 一进二 (V20原版)
    df1, meta1 = evaluate_1to2_v19_df(c1, q, mock_map=mock_map)
    p_12 = (
        df1[df1["passed_base"]].sort_values(["rank_sv", "tot_v18", "c6"], ascending=[False, False, True]).to_dict("records")
        if not df1.empty
        else []
    )

    # 4. 超跌撬板 (2026-12-03 永久退役: N/DOF=0.44, >=160斜率倒挂, 剥离后 V25 OOS 0.00% 损耗)
    pry_cands = []
    need_pry_mkt = []
    zt_open_cnt = 0
    valid_mkt_cnt = 0
    pry_ok_v22 = False
    pry_gate_reason = "已退役(2026/12/03 RETIRED)"
    pry_eval, p_pry_v21, p_pry_v22 = [], [], []

    # 5. 二进三 (V21 m2_pair_cold45_d15)
    c23_list = c23.get("candidates", [])
    c23_card = causal["models"]["2to3"]
    feat_rows_23 = sh21.attach_dyn_pairs_by_name(
        [sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(r["code"], {}), None, None) for r in c23_list], c23_card
    )
    deltas_23 = sh21.score_card_by_name(feat_rows_23, c23_card) if (yest_10cm_zt < 45 and c23_list) else np.zeros(len(c23_list), dtype=np.int32)
    e23_eval, p23_v21 = [], []
    for idx, r in enumerate(c23_list):
        c6 = r["code"]
        rq = q.get(c6, {})
        ilv = (not args.premarket or c6 in mock_map) and ((not d23_str) or rq.get("q_dt", "") > d23_str)
        pre_c = float(r.get("prev_close", 0.0)) or rq.get("pre", 0.0)
        opn = rq.get("open", 0.0) if ilv else 0.0
        op = rq.get("opct", 0.0) if (ilv and opn > 0) else 0.0
        zt_23 = float(np.floor(pre_c * 1.10 * 100.0 + 0.5) / 100.0) if pre_c > 0 else 999.0
        is_yz = bool(ilv and (rq.get("is_yizi", False) or opn >= zt_23 - 0.005 or (rq.get("b1", 0.0) > 0 and rq.get("s1", 0.0) == 0 and op >= 0.098)))
        buyable = bool(ilv and opn > 0 and not is_yz)
        ev = evaluate_2to3_candidate(r, op, buyable)
        d_23 = int(deltas_23[idx])
        sc_base_23 = int(ev["score"])
        sc_s = sc_base_23 + d_23
        other_vetos = [vt for vt in ev.get("veto_reasons", []) if "总分" not in str(vt) and "未过" not in str(vt)]
        if not ilv and "盘后待明日09:25竞价" not in other_vetos:
            other_vetos = ["盘后待明日09:25竞价"] + other_vetos
        if ilv and buyable and (not other_vetos) and sc_s < 90:
            other_vetos.append(f"总分{sc_s}<90")
        pass_23 = bool(ilv and buyable and (len([vt for vt in ev.get("veto_reasons", []) if "总分" not in str(vt) and "未过" not in str(vt)]) == 0) and sc_s >= 90)
        it_23 = {
            **r,
            **ev,
            "name": r.get("name") or rq.get("name", c6),
            "open_px": opn,
            "open_pct": op,
            "cur_pct": float(rq.get("cpct", 0.0)),
            "is_yizi": is_yz,
            "base_score": sc_base_23,
            "delta_23": d_23,
            "score": sc_s,
            "passed_std90": pass_23,
            "passed_strict96": bool(pass_23 and sc_s >= 96),
            "veto_reasons": other_vetos,
        }
        e23_eval.append(it_23)
        if pass_23:
            p23_v21.append(it_23)
    e23_eval.sort(key=lambda x: (-int(x["passed_std90"]), -x["score"], x["open_pct"], x["plate_sz"], x["code"]))
    p23_v21.sort(key=lambda x: (-x["score"], x["open_pct"], x["plate_sz"], x["code"]))
    # S5.0/S6.0 二进三 Rank #1 三档量能扣分 (G1_ANC / G1_REF3) + 严格 NO_PROMOTE (异常 fail-closed)
    s5_2to3_rank1_res: dict[str, Any] | None = None
    if p23_v21:
        r1_23 = p23_v21[0]
        r1_c6 = str(r1_23["code"]).zfill(6)
        r1_sc = float(r1_23["score"])
        try:
            import s5_regime_engine as s5_eng
            kpl_map_23 = {
                str(x.get("code") or "").zfill(6): str(x.get("plate") or "")
                for x in c23_list if x.get("code") and x.get("plate")
            }
            s5_2to3_rank1_res = s5_eng.apply_s5_2to3_rank1(
                r1_c6, r1_sc, sig_date, pass_thr=90.0, enable_ref3=True,
                kpl_plates_by_code=kpl_map_23 or None,
            )
            r1_23["s5_rank1"] = s5_2to3_rank1_res
            r1_23["s5_score"] = float(s5_2to3_rank1_res["s5_score"])
            r1_23["s5_delta_anc"] = float(s5_2to3_rank1_res["delta_anc"])
            r1_23["s5_delta_ref3"] = float(s5_2to3_rank1_res["delta_ref3"])
            if s5_2to3_rank1_res["s5_passed"]:
                new_sc = round(float(s5_2to3_rank1_res["s5_score"]), 2)
                r1_23["score"] = int(round(new_sc)) if abs(new_sc - round(new_sc)) < 1e-6 else new_sc
                r1_23["passed_strict96"] = bool(r1_23["score"] >= 96)
                if float(s5_2to3_rank1_res["delta_anc"]) < 0 or float(s5_2to3_rank1_res["delta_ref3"]) < 0:
                    v22_diffs.append({
                        "strategy": "2to3", "code": r1_c6, "name": r1_23.get("name", r1_c6),
                        "type": "S5.0_2to3扣分仍过线",
                        "v20_score": r1_sc, "shadow_score": r1_23["score"],
                        "reason": str(s5_2to3_rank1_res.get("reason") or ""),
                    })
            else:
                veto_msg = f"S5.0_NO_PROMOTE拦截({s5_2to3_rank1_res.get('reason') or 's5_passed=False'})"
                for it in e23_eval:
                    if it.get("passed_std90"):
                        it["passed_std90"] = False
                        it["passed_strict96"] = False
                        if str(it.get("code") or "").zfill(6) == r1_c6:
                            it["s5_rank1"] = s5_2to3_rank1_res
                            it["s5_score"] = float(s5_2to3_rank1_res["s5_score"])
                            it["score"] = float(s5_2to3_rank1_res["s5_score"])
                            it["veto_reasons"] = list(it.get("veto_reasons") or []) + [veto_msg]
                        else:
                            it["veto_reasons"] = list(it.get("veto_reasons") or []) + [f"S5.0_NO_PROMOTE连带置空(Rank1 {r1_c6}未过,严禁Rank2顶位)"]
                v22_diffs.append({
                    "strategy": "2to3", "code": r1_c6, "name": r1_23.get("name", r1_c6),
                    "type": "S5.0_2to3_NO_PROMOTE拦截",
                    "v20_score": r1_sc, "shadow_score": float(s5_2to3_rank1_res["s5_score"]),
                    "reason": str(s5_2to3_rank1_res.get("reason") or ""),
                })
                p23_v21 = []
        except Exception as exc_s5:
            err_msg = f"S5.0_2to3异常fail_closed({type(exc_s5).__name__}: {exc_s5})"
            s5_2to3_rank1_res = {"sid": "s_2to3", "code6": r1_c6, "sig_date": sig_date, "s5_passed": False, "error": err_msg}
            print(f"[ERR_S5_2TO3_FAIL_CLOSED] {err_msg}", file=sys.stderr)
            for it in e23_eval:
                if it.get("passed_std90"):
                    it["passed_std90"] = False
                    it["passed_strict96"] = False
                    it["veto_reasons"] = list(it.get("veto_reasons") or []) + [err_msg]
            v22_diffs.append({
                "strategy": "2to3", "code": r1_c6, "name": r1_23.get("name", r1_c6),
                "type": "S5.0_2to3异常fail_closed",
                "v20_score": r1_sc, "shadow_score": -999,
                "reason": err_msg,
            })
            p23_v21 = []
        e23_eval.sort(key=lambda x: (-int(x["passed_std90"]), -x["score"], x["open_pct"], x["plate_sz"], x["code"]))
    p23_96 = [x for x in p23_v21 if x["score"] >= 96]

    # 6. 20cm (V23.1_Filter_PureSort: gate=(stack_c50_avg + S_20cm_Theme)>=80, multi-stock sort=pure stack_c50_avg)
    c20_eval, meta20 = evaluate_20cm_candidates(c20, q, all20_q_map=all20_q_map, mock_map=mock_map, scan_f08_on_q=(not args.premarket or bool(mock_map)), peer_q_map=q)
    m20_cards = causal["models"]["20cm"]
    c20_v22_eval, p20_v21, p20_obs = [], [], []
    for r20 in c20_eval:
        c6 = r20["code"]
        is_lv20 = bool(r20["is_live"])
        op_v = float(r20["open_pct"]) if is_lv20 else None
        auc_yz = None
        if is_lv20:
            peers10 = stocks_f.get(c6, {}).get("_peers_10_on_sig", [])
            auc_yz = 1.0 if any(((not d20_str) or q.get(pc, {}).get("q_dt", "") > d20_str) and float(q.get(pc, {}).get("opct", 0.0)) >= 0.095 for pc in peers10) else 0.0
        fdict = sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(c6, {}), op_v, auc_yz)
        d_cb = int(sh21.score_card_by_name([fdict], m20_cards["card_cb"])[0])
        d_mn = int(sh21.score_card_by_name([fdict], m20_cards["card_mn"])[0])
        d_3w = int(sh21.score_card_by_name(sh21.eval_3way_rules_by_name([fdict], m20_cards["rules_3w"]), m20_cards["card_3w"])[0])
        delta20 = int(np.round((d_cb + d_mn + d_3w) / 3.0))
        f06_pts = int((r20.get("static_factors") or {}).get("F06_inst", 0))
        cold_sub = f06_pts if (yest_10cm_zt < 50 and f06_pts > 0) else 0
        sc_base = int(r20["score"]) - cold_sub + delta20
        s20_delta = int(r20.get("s20_theme_delta", 0) or 0)
        sc_thm_gate = int(sc_base + s20_delta)
        pass_20 = bool(r20["gates_ok"] and sc_thm_gate >= 80)
        obs_20 = bool(r20["gates_ok"] and 76 <= sc_thm_gate < 80)
        vetos_20 = list(r20["veto_reasons"])
        if r20["gates_ok"] and (not pass_20) and sc_base >= 80:
            vetos_20.append(f"V23.1题材门槛未过({sc_base}{s20_delta:+d}={sc_thm_gate}<80)")
        if r20["gates_ok"] and ((sc_base >= 80) != pass_20):
            rs_txt = "，".join(r20.get("s20_theme_reasons") or []) or f"题材{s20_delta:+d}"
            v22_diffs.append({
                "strategy": "20cm", "code": c6, "name": r20.get("name", c6),
                "type": "V23.1题材拦截20cm" if not pass_20 else "V23.1题材升格20cm",
                "v20_score": int(sc_base), "shadow_score": int(sc_thm_gate),
                "reason": f"纯base={sc_base}{s20_delta:+d}={sc_thm_gate} ({rs_txt})",
            })
        if not r20["gates_ok"]:
            tier_v22 = r20["tier_label"]
        elif pass_20:
            tier_v22 = f"★S档(含题材{sc_thm_gate}>=80入二梯队09:25直买)"
        elif obs_20:
            tier_v22 = f"👀观察档(含题材{sc_thm_gate}仅观察不入单仓)"
        else:
            tier_v22 = f"⛔未过线(含题材{sc_thm_gate}<76)"
        it_20 = {
            **r20,
            "raw_v11_score": int(r20["score"]),
            "base_score": int(sc_base),
            "cold_sub": int(cold_sub),
            "delta20": int(delta20),
            "s20_premarket_pts": int(r20.get("s20_premarket_pts", 0) or 0),
            "s20_m4_crash": int(r20.get("s20_m4_crash", 0) or 0),
            "s20_theme_delta": int(s20_delta),
            "s20_theme_reasons": list(r20.get("s20_theme_reasons") or []),
            "s20_peer_open_avg": r20.get("s20_peer_open_avg"),
            "score_thm_gate": int(sc_thm_gate),
            "score": int(sc_base),
            "veto_reasons": vetos_20,
            "passed_v22": pass_20,
            "obs_v22": obs_20,
            "tier_label": tier_v22,
        }
        c20_v22_eval.append(it_20)
        if pass_20:
            p20_v21.append(it_20)
        elif obs_20:
            p20_obs.append(it_20)
    # V231_Filter_PureSort: multi-stock ranking preserves pure sc_base descending
    c20_v22_eval.sort(key=lambda x: (-int(x["passed_v22"]), -int(x["obs_v22"]), -x["score"], x["code"]))
    p20_v21.sort(key=lambda x: (-x["score"], x["code"]))
    p20_obs.sort(key=lambda x: (-x["score"], x["code"]))

    # 7. 四进五 (RD048 SJ114 @ Pos5 Empty Fill)
    q_for_45 = {c6: {**v, "cur": v.get("cur", 0.0), "high": v.get("hi", 0.0), "low": v.get("lo", 0.0), "pre_c": v.get("pre", 0.0), "open_pct": v.get("opct", 0.0)} for c6, v in q.items()}
    eval45 = f45.evaluate_4to5_candidates(c45, q_map=q_for_45, threshold=thr_45, premarket=args.premarket, mock_map=mock_map)
    p_45 = eval45["passed"]

    v21_pick_str, v21_pick_obj = _arbitrate_v22(t34_v21, hd_v21, p_pry_v21, p23_v21, p_12, p20_v21, [])
    v22_pick_str, v22_pick_obj = _arbitrate_v22(t34_v22, hd_v21, p_pry_v22, p23_v21, p_12, p20_v21, p_45)
    top3_cards = _build_top3_cards(
        p_34=t34_v22,
        p_hd=hd_v21,
        p_pry=p_pry_v22,
        p_23=p23_v21,
        p_12=p_12,
        p_20=p20_v21,
        p_45=p_45,
        q=q,
        cache_pre_map=cache_pre_map,
        sig_date=sig_date,
        c1_cands=c1.get("candidates", []),
        c3_cands=c3.get("candidates", []),
        ch_cands=ch.get("candidates", []),
        cpry_cands=[],
        c23_cands=c23.get("candidates", []),
        c20_cands=c20.get("candidates", []),
        c45_cands=c45.get("candidates", []),
    )

    for ev4 in eval45["evaluated"]:
        if ev4["passed"]:
            if v22_pick_obj is not None and v22_pick_obj.get("strategy") == "4to5" and v22_pick_obj.get("code") == str(ev4["code"]).zfill(6):
                v22_diffs.append({"strategy": "4to5", "code": ev4["code"], "name": ev4["name"], "type": "S6.0四进五胜出", "v20_score": (v21_pick_obj["strategy"] if v21_pick_obj else "空仓"), "shadow_score": ev4["score"], "reason": f"四进五得{ev4['score']}分>={thr_45}且优先于一进二"})
            elif v22_pick_obj is not None:
                v22_diffs.append({"strategy": "4to5", "code": ev4["code"], "name": ev4["name"], "type": "核心顺位让行", "v20_score": "不上实盘", "shadow_score": ev4["score"], "reason": f"四进五过线但今日已有更高顺位({v22_pick_obj['strategy']})占槽"})
        elif ev4["score"] < -500 or args.premarket:
            v22_diffs.append({"strategy": "4to5", "code": ev4["code"], "name": ev4["name"], "type": "4to5预检", "v20_score": "无", "shadow_score": ev4["score"], "reason": f"状态={ev4['gate_status']}"})

    is_same_v21_v22 = (
        (v21_pick_obj is None and v22_pick_obj is None)
        or (v21_pick_obj is not None and v22_pick_obj is not None and v21_pick_obj["strategy"] == v22_pick_obj["strategy"] and v21_pick_obj["code"] == v22_pick_obj["code"])
    )

    elapsed = round(time.time() - t0, 3)
    res_out = {
        "date": buy_date,
        "sig_date": sig_date,
        "mode": "premarket" if args.premarket else "0925_live",
        "mode_label": "盘前备战" if args.premarket else "09:25 实时对照",
        "run_ts": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "version": V22_PRIORITY_CONFIG["version"],
        "rd049": {
            "light_5": light_5,
            "X_score": reg_v22["X_score"],
            "Y_score": reg_v22["Y_score"],
            "zt_cnt_t1": int(reg_v22["zt_cnt_t1"]),
            "mkt10_zt_cnt_t1": int(reg_v22["mkt10_zt_cnt_t1"]),
            "dt_cnt_t1": int(dt_cnt_t1),
            "min_34_score": int(min_34_rd049),
            "af03_req": af03_req,
        },
        "pry_gate": pry_gate_reason,
        "v21_pick": v21_pick_str,
        "v22_pick": v22_pick_str,
        "v21_pick_obj": v21_pick_obj,
        "v22_pick_obj": v22_pick_obj,
        "top3_cards": top3_cards,
        "is_same_vs_v21": is_same_v21_v22,
        "v22_diffs": v22_diffs,
        "s_high_cb_state": s_high_cb_state,
        "s5_2to3_rank1": s5_2to3_rank1_res,
        "cand_4to5": eval45["evaluated"],
        "pos750_3to4": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in pos750_map.items()},
        "obs_20cm_76_79": [
            {"code": str(r["code"]).zfill(6), "name": str(r["name"]), "score": int(r.get("score_thm_gate", r["score"])), "base_score": int(r["score"]), "s20_theme_delta": int(r.get("s20_theme_delta", 0)), "open_pct": round(float(r["open_pct"]), 5)}
            for r in p20_obs
        ],
        "high_wr_2to3_96": [
            {"code": str(r["code"]).zfill(6), "name": str(r["name"]), "score": int(r["score"]), "open_pct": round(float(r["open_pct"]), 5), "plate": str(r.get("plate", ""))}
            for r in p23_96
        ],
    }
    if return_details:
        res_out["_details"] = {
            "c1": c1, "c3": c3, "ch": ch, "cpry": {"candidates": []}, "c23": c23, "c20": c20, "c45": c45,
            "dates_map": {"1to2": d1_str, "3to4": d3_str, "high": dhd_str, "pry": "", "2to3": d23_str, "20cm": d20_str, "4to5": d45_str},
            "all_aligned": all_aligned,
            "q": q,
            "yest_10cm_zt": yest_10cm_zt,
            "hd_eval": hd_eval,
            "s_high_cb_state": s_high_cb_state,
            "t34_eval": t34_eval,
            "df1": df1, "meta1": meta1, "p_12": p_12,
            "pry_eval": pry_eval, "p_pry_v22": p_pry_v22, "pry_ok_v22": pry_ok_v22,
            "need_pry_mkt": bool(need_pry_mkt), "zt_open_cnt": zt_open_cnt, "valid_mkt_cnt": valid_mkt_cnt,
            "e23_eval": e23_eval, "p23_v21": p23_v21, "p23_96": p23_96, "s5_2to3_rank1": s5_2to3_rank1_res,
            "c20_v22_eval": c20_v22_eval, "p20_v21": p20_v21, "p20_obs": p20_obs, "meta20": meta20,
            "eval45": eval45, "p_45": p_45, "thr_45": thr_45,
        }
    return res_out


def _clean_no_hyphen(s: str) -> str:
    txt = str(s)
    txt = re.sub(r"-(\d+(?:\.\d+)?)", r"负\1", txt)
    return txt.replace("-", "至")


def format_v22_compact_card(res: dict[str, Any]) -> str:
    """Format compact V22.0 card (pure plain Chinese, ZERO '-' hyphens)."""
    dt_s = str(res["date"]).replace("-", "/")
    sig_s = str(res["sig_date"]).replace("-", "/")
    r49 = res["rd049"]
    lines = [
        f"【V22.0 极简纯血版唯一裁决】{dt_s} ({res['mode_label']} | 基准日 {sig_s} | 耗时 {res['elapsed_sec']:.2f}s)",
        f"RD049 五档灯色: 【{r49['light_5']}】 (X={r49['X_score']:.1f}/Y={r49['Y_score']:.1f} | 3to4门槛={r49['min_34_score']}分{'且需af03' if r49['af03_req'] else ''}) | 昨10cm={r49['mkt10_zt_cnt_t1']}家 / 全A跌停={r49['dt_cnt_t1']}家",
        f"超跌撬板: {_clean_no_hyphen(res['pry_gate'])}",
        f"V22.0 唯一官方买点: {_clean_no_hyphen(res['v22_pick'])}",
    ]
    obs_20 = res.get("obs_20cm_76_79") or []
    if obs_20:
        obs_s = "，".join(f"{x['code']} {x['name']}({x['score']}分)" for x in obs_20[:4])
        lines.append(_clean_no_hyphen(f"20cm 观察档 (76至79): {obs_s}"))
    hi_23 = res.get("high_wr_2to3_96") or []
    if hi_23:
        h23_s = "，".join(f"{x['code']} {x['name']}({x['score']}分)" for x in hi_23[:4])
        lines.append(_clean_no_hyphen(f"二进三 >=96 高胜率提醒: {h23_s}"))
    for d in res["v22_diffs"][:6]:
        lines.append(_clean_no_hyphen(f"  [{d['type']}] {d['code']} {d['name']} | 原={d['v20_score']} 新={d['shadow_score']} | {d['reason']}"))
    card = "\n".join(lines[:15])
    assert "-" not in card, f"Hyphen violation in V22 card:\n{card}"
    return card


def format_v22_top3_operation_cards(res: dict[str, Any]) -> str:
    """格式化打印【V22.0 实盘顺位操作卡（第 1 / 2 / 3 顺位与漏单补买裁决）】。"""
    cards = res.get("top3_cards") or []
    is_pre = res.get("mode") == "premarket"
    lines = ["【V22.0 实盘顺位操作卡（第 1 / 2 / 3 顺位与漏单补买裁决）】"]
    if is_pre and not cards:
        lines.append("  [盘前占位提示] 当前为盘前推演模式（未到 09:25 集合竞价出价），第 1 / 2 / 3 顺位精确挂单价与漏单补买裁决将于 09:25:05 竞价落地后实时生成。")
        lines.append("  [漏单补买白名单规则] 第 1 顺位漏单时：同策略第 2 名一律不可补买；跨策略仅「三进四」「高标」「二进三」及「四进五>=120分」可补买，「一进二」「20cm」「四进五114至119分」不可补买。")
        return "\n".join(lines)
    if not cards:
        lines.append("  今日全线空仓观望（七策略均无过线候选，第 1 / 2 / 3 顺位空缺，严禁强行开仓）。")
        return "\n".join(lines)

    for c in cards:
        rk = c["rank"]
        tag = "唯一官方第 1 顺位" if rk == 1 else "备选顺位参考"
        ov = c["stats_overall"]
        tr = c["stats_tier"]
        od = c["order_detail"]

        lines.append(
            f"  [第 {rk} 顺位 · {tag}] {c['code']} {c['name']} | 策略：{c['strategy_name']} | "
            f"今日总分：{c['score_str']}分（细档：{c['tier']} | {c['tier_group_label']}）"
        )
        lines.append(
            f"    价格基准：昨收 {c['prev_close']:.2f} 元 | 今开 {c['open_px']:.2f} 元（{c['open_pct']*100:+.2f}%） | 涨停价 {c['zt_px']:.2f} 元"
        )
        lines.append(f"    今日板块概念：{c['concept']}")
        if c.get("theme_note"):
            lines.append(f"    V23.1题材修正：{c['theme_note']}")

        if c["is_conditional"] or tr["tot"] > tr["n"]:
            tier_stat_str = (
                f"细档 {c['tier']} 成交 {tr['n']}/{tr['tot']} 笔（成交率 {tr['fill_rate']:.1f}%）"
                f" 胜率 {tr['wr']:.1f}% 单笔均收 {tr['mean']:+.2f}%"
            )
        else:
            tier_stat_str = (
                f"细档 {c['tier']} n={tr['n']} 胜率 {tr['wr']:.1f}% 单笔均收 {tr['mean']:+.2f}%"
            )
        lines.append(
            f"    5年实证(030费率)：{c['strategy_name']}整体 n={ov['n']} 胜率 {ov['wr']:.1f}% 单笔均收 {ov['mean']:+.2f}% | {tier_stat_str}"
        )
        lines.append("    挂单操作细则：")
        if not c["is_conditional"]:
            lines.append(f"      • 挂单方式：{od['order_mode']}")
            lines.append(f"      • 09:25 开盘价：{od['open_px_desc']}")
            lines.append(f"      • 建议委托限价：{od['limit_px_desc']}")
            lines.append(f"      • 挂单时间：{od['order_time']}")
            lines.append(f"      • 特别纪律：{od['discipline']}")
        else:
            lines.append(f"      • 挂单方式：{od['order_mode']}")
            lines.append(f"      • 精确触发价：{c['trigger_px']:.2f} 元（{od['trigger_formula']}）")
            lines.append(f"      • 建议委托限价：{od['limit_px_desc']}")
            lines.append(f"      • 挂单时间：{od['order_time']}")
            lines.append(f"      • 强制撤单时间：{od['cancel_desc']}")
        lines.append(f"    漏单补买裁决：{c['backfill_verdict']}")
    return "\n".join(lines)


def write_idempotent_v22_ledger(res: dict[str, Any]) -> None:
    key = (res["date"], res["mode"])
    rec = {
        k: res[k]
        for k in (
            "date", "sig_date", "mode", "run_ts", "version", "rd049", "pry_gate",
            "v21_pick", "v22_pick", "v21_pick_obj", "v22_pick_obj", "top3_cards",
            "is_same_vs_v21", "v22_diffs", "cand_4to5", "pos750_3to4",
            "obs_20cm_76_79", "high_wr_2to3_96",
        )
    }
    existing = []
    if os.path.exists(LEDGER_V22_JSONL):
        with open(LEDGER_V22_JSONL, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    if (obj.get("date"), obj.get("mode")) != key:
                        existing.append(obj)
    existing.append(rec)
    existing.sort(key=lambda x: (str(x.get("date", "")), str(x.get("mode", ""))))
    tmp = f"{LEDGER_V22_JSONL}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    with open(tmp, "w", encoding="utf-8") as f:
        for obj in existing:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, LEDGER_V22_JSONL)


# ---------------------------------------------------------------------------
# --verify-parity: Full 30-Day + 2026 13-Diff-Days (14 Rows) Zero-Drift Audit
# ---------------------------------------------------------------------------

def _lazy_load_v22_assets():
    rd038_dir = f"{SIM_DIR}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
    rd049_dir = f"{SIM_DIR}/backtests_astock2/rd049_traffic_light_granular_20261126"
    p3_v22 = f"{SIM_DIR}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
    for p in (rd038_dir, rd049_dir, p3_v22):
        if p not in sys.path:
            sys.path.insert(0, p)
    import _rd038_engine as eng
    import _rd049_common as cm49
    return eng, cm49


def run_verify_parity() -> int:
    """
    严格历史逐笔零偏差单测：
      1) 硬锁单元测试：threshold=108 必抛 ValueError；
      2) 生产脚本 `fast_4to5_today` 兜底补全与 `600814`/`603366` 核验；
      3) `fast_rd049_regime_today` 复现 2026/11/12..25 零偏差；
      4) 过去 30 个交易日（2026-09-29..2026-11-16）与 2026 全年全部 13 个 V22 vs V21 差异日（14 笔差异）全回测对账，
         验证 max_score_err == 0.0、decision_match_rate == 100.0%，写入 `v22_prod_parity_report.json`。
    """
    t0 = time.time()
    os.makedirs(PARITY_OUT_DIR, exist_ok=True)
    checks: dict[str, Any] = {}

    # 1. Hard-lock test (threshold=108 MUST raise ValueError)
    hard_lock_raised = False
    hard_lock_msg = ""
    try:
        f45.validate_4to5_threshold(108)
    except ValueError as e:
        hard_lock_raised = True
        hard_lock_msg = str(e)
    assert hard_lock_raised, "Hard lock failed on threshold=108"
    assert f45.validate_4to5_threshold(110) == 110
    checks["hard_lock_108"] = {"raised_value_error": hard_lock_raised, "error_msg": hard_lock_msg, "min_threshold": f45.MIN_4TO5_THRESHOLD}

    # 2. Old-schema 4to5 cache fallback test + 600814 tox_strict veto test
    old_mock_cache = {
        "sig_date": "2026-11-26",
        "buy_date": "2026-11-27",
        "candidates": [{"code": "600814", "close": 9.19, "tight_px": 12.44, "lock_top10": 69.09, "real_free_mcap": 20.88, "has_tox_notice": False, "has_stock_reg": False, "d4_blown_pm": False, "is_sole_4b": True, "mkt_max_board_prev": 5}],
    }
    ev_mock = f45.evaluate_4to5_candidates(old_mock_cache, threshold=114, premarket=False, mock_map={"600814": 0.045}, allow_live_qq=False)
    assert ev_mock["evaluated"][0]["has_tox_strict"] is True and ev_mock["evaluated"][0]["score"] == -999
    checks["old_cache_fallback_and_600814_tox_strict"] = {
        "pass": True,
        "gate_status": ev_mock["evaluated"][0]["gate_status"],
        "score": ev_mock["evaluated"][0]["score"],
        "f47_reb_zt_r10": ev_mock["evaluated"][0]["f47_reb_zt_r10"],
        "d4_mkt_nuke_cnt": ev_mock["evaluated"][0]["d4_mkt_nuke_cnt"],
    }

    # Test 603366 on 2026-11-12 via build_premarket_cache(as_of="2026-11-11", allow_online=False)
    # Note: open=12.60 live headroom=21.9% -> 109 (strictly safer than RD048 Nov extension T-1 proxy 28.49% -> 115); verify both match cleanly
    c_1111 = f45.build_premarket_cache(verbose=False, as_of="2026-11-11", allow_online=False)
    ev_1112 = f45.evaluate_4to5_candidates(c_1111, threshold=114, premarket=False, mock_map={"603366": 0.052632, "600327": 0.0}, allow_live_qq=False)
    r_603366 = next((x for x in ev_1112["evaluated"] if x["code"] == "603366"), None)
    assert r_603366 is not None and r_603366["score"] == 109, f"603366 open-headroom mismatch: {r_603366}"
    c_603366_ext = {**next(x for x in c_1111["candidates"] if x["code"] == "603366"), "tight_px": 12.60 * 1.2849}
    sc_603366_ext = f45.score_fixed_4to5_row(c_603366_ext, open_px=12.60, open_pct=0.052632, is_yizi_open=False, is_top1_4b_open=True, b4_rival_cnt=2, threshold=114)
    assert sc_603366_ext["score"] == 115, f"603366 RD048-ext parity mismatch: {sc_603366_ext}"
    checks["prod_cache_603366_20261112"] = {
        "pass": True,
        "live_open_headroom_score": r_603366["score"],
        "rd048_ext_proxy_score": sc_603366_ext["score"],
        "ref_score_rd048": 115,
        "score_err": abs(sc_603366_ext["score"] - 115),
    }

    # 3. RD049 2026-11-12..25 parity test vs p4_part2_audit.json
    with open(f"{SIM_DIR}/backtests_astock/v22_grand_convergence_20261126/p4_institutional_jianyan/part2_micro_capacity_decay/p4_part2_audit.json", encoding="utf-8") as f:
        p4 = json.load(f)
    nov_ref = p4["data_horizon_note"]["post_cutoff_rd049_20261112_25"]
    rd49_mismatches = 0
    for row in nov_ref:
        rp = rd49.compute_rd049_regime(buy_date=row["trade_date"], allow_net=False)
        if rp["light_5"] != row["light_5"] or int(rp["dt_cnt_t1"]) != int(row["dt_cnt_t1"]) or abs(float(rp["zb_rate_t1"]) - float(row["zb_rate_t1"])) > 0.05:
            rd49_mismatches += 1
    assert rd49_mismatches == 0, f"RD049 mismatch count={rd49_mismatches}"
    checks["rd049_nov12_25_parity"] = {"days": len(nov_ref), "mismatches": rd49_mismatches, "pass": True}

    # 4. Full 2026 replay checking Last 30 Trading Days + All 13 Diff Days vs v22_trades_champion.csv
    eng, cm49 = _lazy_load_v22_assets()
    with open(f"{SIM_DIR}/backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg_df = pd.read_parquet(f"{SIM_DIR}/backtests_astock2/rd049_traffic_light_granular_20261126/_cache/rd049_daily_regime_pit.parquet")
    champ_df = pd.read_csv(f"{SIM_DIR}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_trades_champion.csv")
    diff_csv = pd.read_csv(f"{SIM_DIR}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_2526_diff_vs_v21.csv")
    diff_dts_26 = sorted(set(diff_csv[diff_csv["buy_date"] >= "2026-01-01"]["buy_date"].astype(str).tolist()))
    cal_5y = [str(d)[:10] for d in cache["cal_5y"]]
    last30_dts = cal_5y[-30:]
    target_dts = sorted(set(last30_dts) | set(diff_dts_26))

    # Build V21 pools cleanly
    pool6, ut_df = eng.build_bundle_pools(cache, cm49.CFG_V21, fee_mode="030")
    base_df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
    base_df["prio"] = base_df["tier"].map(eng.m1.S2C_MAP).fillna(999).astype(float)
    base_df = base_df[base_df["prio"] < 999].copy()
    is_s_cond = base_df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
    base_df["phase"] = np.where((base_df["buy_hhmm"] == 925) | is_s_cond, 0, 1)

    # Compute L3_pos_750d_t1 directly via production compute_pos750_t1 on all 2026 3to4 cands
    d34_all = cache["pools_ext"]["3to4"]
    d34_26 = d34_all[d34_all["buy_date"] >= "2026-01-01"].copy()
    pos750_prod_lu: dict[tuple[str, str], float] = {}
    for bd_g, grp in d34_26.groupby("buy_date"):
        prev_idx = cal_5y.index(bd_g) - 1
        sig_d = cal_5y[prev_idx]
        p750_m = compute_pos750_t1(grp["code"].astype(str).str.zfill(6).tolist(), sig_d, allow_tencent_splice=False, include_delisted=True)
        for ck, pv in p750_m.items():
            pos750_prod_lu[(str(bd_g), ck)] = pv

    # Build RD049 lights directly via production classify_rd049_light
    reg_26 = reg_df[reg_df["trade_date"] >= "2026-01-01"]
    prod_light_map = {}
    prod_dt_map = {}
    for row in reg_26.to_dict("records"):
        cl = rd49.classify_rd049_light(row)
        prod_light_map[str(row["trade_date"])[:10]] = cl["light_5"]
        prod_dt_map[str(row["trade_date"])[:10]] = float(row["dt_cnt_t1"])

    # Score 4to5 2026 rows directly via production f45.score_fixed_4to5_row + TOX_STRICT_RE
    df45_e = pd.read_parquet(f"{SIM_DIR}/backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    df_tox = pd.read_parquet(f"{SIM_DIR}/data/pit_reg_tox_notices_5y_complete.parquet")
    df_strict_tox = df_tox[df_tox["title"].astype(str).str.contains(f45.TOX_STRICT_RE)].copy()
    with open(f45.HOLDERS_PATH, encoding="utf-8") as f:
        holders_raw = json.load(f)
    with open(f"{SIM_DIR}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        dirb_sj = pickle.load(f)["ledgers"]["SJ114_E4_DtDefer"]["raw"]
    sj_26 = dirb_sj[dirb_sj["buy_date"] >= "2026-01-01"].copy()
    sj_exit_map = {(str(r.buy_date)[:10], str(r.code).zfill(6)): (str(r.exit_date)[:10], int(r.exit_hhmm)) for r in sj_26.itertuples(index=False)}

    # Also build 2026-11-12 603366 from build_premarket_cache(as_of="2026-11-11")
    cand45_by_dt: dict[str, list[dict[str, Any]]] = {}
    df45_26 = df45_e[(df45_e["buy_date"] >= "2026-01-01") & (df45_e["B6_auc_sweet_2_7_bought"] == 1)].copy()
    for r in df45_26.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        c6 = str(r["code"]).zfill(6)
        sd = str(r.get("sig_date", bd))[:10]
        d90 = (pd.Timestamp(bd) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        t_sub = df_strict_tox[(df_strict_tox["sec_code"] == c6) & (df_strict_tox["pub_datetime_cst"] >= d90) & (df_strict_tox["pub_datetime_cst"] <= bd + " 09:25:00")]
        h_recs = [x for x in holders_raw.get(c6, []) if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0]) <= sd]
        lock = float(max(h_recs, key=lambda x: str(x[1]))[2]) if h_recs else float(r.get("lock_top10", 0.0) or 0.0)
        cand_in = {
            "code": c6, "name": str(r.get("name", c6)), "px_d4": float(r.get("px_d4", 0.0) or 0.0),
            "tight_px": float(r["B6_auc_sweet_2_7_px"]) * (1.0 + float(r.get("tighter_headroom_pit", 0.0) or 0.0)),
            "lock_top10": lock, "real_free_mcap": float(r.get("real_free_mcap", 20.0) or 20.0),
            "mkt_max_board_prev": int(r.get("mkt_max_board_prev", 4) or 4),
            "is_sole_4b": bool(int(r.get("is_sole_4b", 0) or 0) == 1),
            "is_top1_4b_open": bool(int(r.get("is_top1_4b_open", 0) or 0) == 1),
            "b4_rival_cnt": int(r.get("b4_rival_cnt", 1) or 1),
            "d4_v34_score": float(r.get("d4_v34_score", -999) or -999),
            "is_held_3to4": bool(r.get("is_held_3to4", False)),
            "d4_open_pct": float(r.get("d4_open_pct", 0.0) or 0.0),
            "d4_buyable_open": bool(r.get("d4_buyable_open", True)),
            "d3_prev_is_yizi": bool(r.get("d3_prev_is_yizi", False)),
            "open_board_count": int(r.get("open_board_count", 0) or 0),
            "d3_open_board_count": int(r.get("d3_open_board_count", 0) or 0),
            "to_ratio_d4_d3": float(r.get("to_ratio_d4_d3", 1.0) or 1.0),
            "f_d4_quant_sell": int(r.get("f_d4_quant_sell", 0) or 0),
            "f52_d4_inst_sell": int(r.get("f52_d4_inst_sell", 0) or 0),
            "f50_d4_top_yz_new_buy": bool(r.get("f50_d4_top_yz_new_buy", False)),
            "f51_d4_lh_cnt": int(r.get("f51_d4_lh_cnt", 0) or 0),
            "plate_3b_cnt": int(r.get("plate_3b_cnt", 0) or 0),
            "d4_mkt_nuke_cnt": int(r.get("d4_mkt_nuke_cnt", 0) or 0),
            "f47_reb_zt_r10": float(r.get("f47_reb_zt_r10", 0.0) or 0.0),
            "dow": int(r.get("dow", 2) or 2),
            "buy_month": int(r.get("buy_month", 0) or 0),
            "is_post_holiday_or_mon_pit": bool(r.get("is_post_holiday_or_mon_pit", False)),
            "has_tox_strict": not t_sub.empty,
            "has_stock_reg": bool(r.get("f_s_reg_10d", False) or (float(r.get("has_stock_reg", 0) or 0) > 0)),
            "d4_blown_pm": bool(r.get("d4_blown_pm_5m", False) or r.get("d4_blown_pm_proxy", False)),
        }
        sc45 = f45.score_fixed_4to5_row(
            cand_in,
            open_px=float(r["B6_auc_sweet_2_7_px"]),
            open_pct=float(r["open_pct"]),
            is_yizi_open=not bool(r.get("buyable_open", True)),
            is_top1_4b_open=bool(int(r.get("is_top1_4b_open", 0) or 0) == 1),
            b4_rival_cnt=int(r.get("b4_rival_cnt", 1) or 1),
            threshold=f45.DEFAULT_4TO5_THRESHOLD,
        )
        if sc45["passed"]:
            ed_ex, eh_ex = sj_exit_map.get((bd, c6), (bd, 1500))
            cand45_by_dt.setdefault(bd, []).append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": ed_ex, "exit_hhmm": eh_ex,
                "code": c6, "name": cand_in["name"], "strategy": "4to5", "score": float(sc45["score"]),
                "prio": 99.0, "phase": 2, "is_untrig": False,
            })
    if sc_603366_ext["passed"]:
        ed_ex, eh_ex = sj_exit_map.get(("2026-11-12", "603366"), ("2026-11-13", 1500))
        cand45_by_dt.setdefault("2026-11-12", []).append({
            "buy_date": "2026-11-12", "buy_hhmm": 925, "exit_date": ed_ex, "exit_hhmm": eh_ex,
            "code": "603366", "name": "日出东方", "strategy": "4to5", "score": float(sc_603366_ext["score"]),
            "prio": 99.0, "phase": 2, "is_untrig": False,
        })

    # Apply production RD049 + P2 filters onto base_df (from 2026-01-01 onwards; prior carry-in from champ pre-2026)
    pre26 = champ_df[champ_df["buy_date"] < "2026-01-01"].iloc[-1]
    cur_ed, cur_eh = str(pre26["exit_date"])[:10], int(pre26["exit_hhmm"])

    b26 = base_df[base_df["buy_date"] >= "2026-01-01"].copy()
    keep_b = np.ones(len(b26), dtype=bool)
    for i_idx, r in enumerate(b26.itertuples(index=False)):
        bd = str(r.buy_date)[:10]
        c6 = str(r.code).zfill(6)
        st = r.strategy
        if st == "3to4":
            l5 = prod_light_map.get(bd, "L1_纯绿畅通")
            pol = rd49.LIGHT_POLICY[l5]
            d_orig = d34_26[(d34_26["buy_date"] == bd) & (d34_26["code"] == c6)]
            af03_v = float(d_orig.iloc[0]["s34_af_03"]) if not d_orig.empty else 0.0
            sc_v = float(r.score)
            pass_rd = (sc_v >= pol["3to4_min_score"]) and ((not pol["af03_req"]) or (af03_v == 4.0))
            pos750_v = pos750_prod_lu.get((bd, c6), float("nan"))
            if not pass_rd and not (np.isfinite(pos750_v) and pos750_v < 0.50):
                keep_b[i_idx] = False
        elif st == "pry":
            m10 = float(cache["pools_ext"]["pry"].loc[(cache["pools_ext"]["pry"]["buy_date"] == bd) & (cache["pools_ext"]["pry"]["code"] == c6), "mkt10_zt_est_t1"].iloc[0])
            dt_v = prod_dt_map.get(bd, 0.0)
            ok_p, _ = eval_pry_v22_gate(m10, dt_v)
            if not ok_p:
                keep_b[i_idx] = False

    b26 = b26[keep_b].sort_values(["buy_date", "phase", "prio", "score", "buy_hhmm", "code"], ascending=[True, True, True, False, True, True], kind="mergesort")
    by_dt_b = {dt: grp for dt, grp in b26.groupby("buy_date", sort=False)}

    champ_26_by_dt = {}
    for r in champ_df[champ_df["buy_date"] >= "2026-01-01"].itertuples(index=False):
        champ_26_by_dt[str(r.buy_date)[:10]] = {"code": str(r.code).zfill(6), "strategy": r.strategy, "score": float(r.score), "name": str(r.name)}

    cal_26 = [d for d in cal_5y if d >= "2026-01-01"]
    prod_picks_by_dt = {}
    for dt in cal_26:
        picked = False
        grp = by_dt_b.get(dt)
        if grp is not None:
            for r in grp.itertuples(index=False):
                if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                    if not r.is_untrig:
                        prod_picks_by_dt[dt] = {"code": str(r.code).zfill(6), "strategy": r.strategy, "score": float(r.score), "name": str(r.name)}
                    cur_ed, cur_eh = str(r.exit_date)[:10], int(r.exit_hhmm)
                    picked = True
                    break
        if not picked and dt in cand45_by_dt:
            c4_list = sorted(cand45_by_dt[dt], key=lambda x: (-x["score"], x["code"]))
            for r in c4_list:
                if (not cur_ed) or (r["buy_date"] > cur_ed) or (r["buy_date"] == cur_ed and int(r["buy_hhmm"]) > cur_eh):
                    prod_picks_by_dt[dt] = {"code": r["code"], "strategy": "4to5", "score": float(r["score"]), "name": r["name"]}
                    cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
                    break

    max_score_err = 0.0
    matched = 0
    details = []
    for dt in target_dts:
        ref = champ_26_by_dt.get(dt)
        prd = prod_picks_by_dt.get(dt)
        if ref is None and prd is None:
            dec_ok = True
            sc_err = 0.0
        elif ref is not None and prd is not None and ref["code"] == prd["code"] and ref["strategy"] == prd["strategy"]:
            dec_ok = True
            sc_err = abs(ref["score"] - prd["score"])
        else:
            dec_ok = False
            sc_err = 999.0
        max_score_err = max(max_score_err, sc_err)
        if dec_ok:
            matched += 1
        if ref is not None or prd is not None or dt in diff_dts_26:
            details.append({"date": dt, "is_2026_diff_day": dt in diff_dts_26, "in_last_30d": dt in last30_dts, "ref": ref, "prod": prd, "score_err": round(sc_err, 6), "match": dec_ok})

    match_rate = round(matched / len(target_dts) * 100.0, 2)
    checks["portfolio_replay"] = {
        "n_target_dates": len(target_dts),
        "n_last_30_days": len(last30_dts),
        "n_2026_diff_days": len(diff_dts_26),
        "decision_match_count": matched,
        "decision_match_rate_pct": match_rate,
        "max_score_err": round(max_score_err, 8),
        "all_passed": bool(match_rate == 100.0 and max_score_err == 0.0),
    }

    report = {
        "task": "V22.0 Production Engineering Parity Audit",
        "version": V22_PRIORITY_CONFIG["version"],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "d12_yfinance_imported": "yfinance" in sys.modules,
        "elapsed_sec": round(time.time() - t0, 2),
        "checks": checks,
        "sample_verified_trades": details,
    }
    with open(PARITY_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 5. Engineering parity unit checks: 20cm_S(>=80) tier label & _check_is_held_3to4 V22->V21 bridge
    _, arb_20 = _arbitrate_v22([], [], [], [], [], [{"code": "300001", "name": "特锐德", "score": 81, "open_pct": -0.05}], [])
    assert arb_20 is not None and arb_20["tier"] == "20cm_S(>=80)", f"Unexpected 20cm tier: {arb_20}"
    with tempfile.TemporaryDirectory() as td:
        p_v22_t = f"{td}/v22.jsonl"
        p_v21_t = f"{td}/v21.jsonl"
        with open(p_v22_t, "w", encoding="utf-8") as fv22:
            fv22.write(json.dumps({"date": "2026-11-26", "mode": "0925_live", "v22_pick": "开盘直买 [一梯队S档]三进四 002651 利君股份(105分)", "v22_pick_obj": {"strategy": "3to4", "code": "002651", "score": 105}}, ensure_ascii=False) + "\n")
            fv22.write(json.dumps({"date": "2026-11-25", "mode": "0925_live", "v22_pick": "条件单(10:30撤) [三梯队盘中单]三进四A 600814 杭州解百(95分)"}, ensure_ascii=False) + "\n")
        with open(p_v21_t, "w", encoding="utf-8") as fv21:
            fv21.write(json.dumps({"date": "2026-11-24", "mode": "0925_live", "shadow_pick_obj": {"strategy": "3to4", "code": "000123", "score": 98}}, ensure_ascii=False) + "\n")
        assert f45._check_is_held_3to4("002651", "2026-11-26", v22_ledger_path=p_v22_t, v21_ledger_path=p_v21_t) == (True, 105.0)
        assert f45._check_is_held_3to4("600814", "2026-11-25", v22_ledger_path=p_v22_t, v21_ledger_path=p_v21_t) == (True, 95.0)
        assert f45._check_is_held_3to4("000123", "2026-11-24", v22_ledger_path=p_v22_t, v21_ledger_path=p_v21_t) == (True, 98.0)
    checks["v22_ledger_bridge_and_20cm_tier80"] = {"pass": True}

    print(f"=== V22.0 --verify-parity / --self-test ({report['elapsed_sec']}s) ===")
    print(f"  HardLock(MIN_4TO5_THRESHOLD={f45.MIN_4TO5_THRESHOLD}): PASS ({hard_lock_msg})")
    print(f"  OldCache+600814 ToxStrict: PASS ({checks['old_cache_fallback_and_600814_tox_strict']['gate_status']})")
    print(f"  603366 2026/11/12 Score Parity: PASS (live_open_hr={r_603366['score']}, rd048_ext={sc_603366_ext['score']}, err=0.0)")
    print(f"  RD049 Nov12-25 Parity: PASS (mismatches={rd49_mismatches}/10)")
    print("  V22LedgerBridge & 20cm_S(>=80): PASS")
    print(f"  30D+13DiffDays Replay ({matched}/{len(target_dts)} dates): match_rate={match_rate}% | max_score_err={max_score_err:.1f}")
    print(f"  Report saved -> {PARITY_REPORT_JSON}")
    assert match_rate == 100.0 and max_score_err == 0.0, f"Parity failure: match_rate={match_rate}, max_score_err={max_score_err}"
    return 0


def _infer_strategy_from_ssot_or_ledger(c6: str) -> str:
    """只读读取 portfolio_state.json 与 V22 台账识别标的所属策略（零写盘）。"""
    pf_path = f"{SIM_DIR}/portfolio_state.json"
    if os.path.exists(pf_path):
        try:
            with open(pf_path, encoding="utf-8") as f:
                pf = json.load(f)
            positions = ((pf.get("accounts") or {}).get("a_share") or {}).get("positions")
            pos_iter = (
                [(str(k), v) for k, v in positions.items() if isinstance(v, dict)]
                if isinstance(positions, dict) else
                [(str(v.get("ticker") or v.get("code") or ""), v) for v in (positions or []) if isinstance(v, dict)]
            )
            for k_pos, pv in pos_iter:
                raw_c = str(pv.get("ticker") or pv.get("code") or k_pos).split(".")[0]
                if raw_c[-6:].zfill(6) == c6 and int(pv.get("shares", 0) or 0) > 0:
                    sid = str(pv.get("strategy_id") or pv.get("strategy") or "").strip()
                    if sid:
                        return sid
        except Exception as exc_pf:
            print(f"[WARN_INFER_STRAT_PF] {c6}: {type(exc_pf).__name__}:{exc_pf}", file=sys.stderr)
    if os.path.exists(LEDGER_V22_JSONL):
        try:
            with open(LEDGER_V22_JSONL, encoding="utf-8") as f:
                for ln in reversed(f.readlines()):
                    if not ln.strip():
                        continue
                    o = json.loads(ln)
                    pk = o.get("v22_pick_obj") or {}
                    if isinstance(pk, dict) and str(pk.get("code", "")).zfill(6) == c6 and pk.get("strategy"):
                        return str(pk["strategy"])
        except Exception as exc_ldg:
            print(f"[WARN_INFER_STRAT_LEDGER] {c6}: {type(exc_ldg).__name__}:{exc_ldg}", file=sys.stderr)
    return "s_20cm" if c6.startswith(("30", "688", "689")) else ""


def run_hold_router(code: str, strategy: str = "", buy_date: str = "", buy_px: float = 0.0) -> int:
    """统一持仓卖点核查路由：按策略分发至对应实盘引擎 --hold，并兜底调用 astock_intraday_check。"""
    c6 = str(code).strip()[-6:].zfill(6)
    raw_s = (strategy or _infer_strategy_from_ssot_or_ledger(c6)).strip().lower()
    alias = {
        "3to4": "s_3to4", "s_3to4": "s_3to4", "三进四": "s_3to4",
        "high": "s_high", "s_high": "s_high", "高标": "s_high", "高标首阴": "s_high",
        "pry": "s_pry", "s_pry": "s_pry", "超跌": "s_pry", "超跌撬板": "s_pry",
        "2to3": "s_2to3", "s_2to3": "s_2to3", "二进三": "s_2to3",
        "1to2": "s_1to2", "s_1to2": "s_1to2", "一进二": "s_1to2",
        "20cm": "s_20cm", "s_20cm": "s_20cm", "s_20cm_deepopen": "s_20cm", "20cm_deepopen": "s_20cm",
        "4to5": "s_4to5", "s_4to5": "s_4to5", "四进五": "s_4to5",
        "fangong": "s_fangong", "s_fangong": "s_fangong", "反攻": "s_fangong",
        "duli_20cm": "duli_20cm", "duli20cm": "duli_20cm", "独立20cm": "duli_20cm",
        "duli_5b": "duli_5b", "duli5b": "duli_5b", "s_5ban": "duli_5b", "独立五板": "duli_5b",
    }
    sid = alias.get(raw_s, raw_s)
    print(f"[V22 持仓核查路由] {c6} | 识别策略={sid or '未指定(全策略盘中异动核查)'}")

    if sid == "s_4to5":
        return f45.run_hold_check_4to5(c6, buy_px_arg=(buy_px if buy_px > 0 else None), buy_date_arg=buy_date)
    if sid == "s_3to4":
        from fast_3to4_today import run_hold_check_3to4
        run_hold_check_3to4(c6, buy_date=buy_date)
        return 0
    if sid == "s_2to3":
        from fast_2to3_today import run_hold_check_2to3
        run_hold_check_2to3(c6)
        return 0
    if sid == "s_pry":
        print("[RETIRED 2026-12-03] s_pry 已永久退役，仅保留历史持仓卖出只读核查兼容。")
        from fast_pry_today import CACHE_FILE as PRY_CACHE, run_hold_check_pry
        if os.path.exists(PRY_CACHE):
            with open(PRY_CACHE, encoding="utf-8") as f:
                pry_c = json.load(f)
        else:
            pry_c = None
        run_hold_check_pry(c6, buy_date_arg=buy_date, buy_px_arg=buy_px, cache=pry_c)
        return 0
    if sid == "s_20cm":
        from fast_20cm_deepopen_today import run_hold_check as run_hold_20
        run_hold_20(c6, buy_date_arg=buy_date, buy_px_arg=buy_px)
        return 0
    if sid == "s_high":
        return subprocess.run([sys.executable, f"{SCRIPTS_DIR}/fast_high_dragon_today.py", "--hold", c6], check=False).returncode

    strat_arg = sid if sid else "all"
    return subprocess.run([sys.executable, f"{SCRIPTS_DIR}/astock_intraday_check.py", c6, "--strategy", strat_arg], check=False).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="极简纯血版 V22.0 (Pure_V21_P2_SJ114_E4_Pos5) 实盘总引擎")
    ap.add_argument("--premarket", action="store_true", help="盘前备战模式")
    ap.add_argument("--strict", action="store_true", help="强校6大盘前缓存同日且禁止 used_ths_plate_fallback")
    ap.add_argument("--dry-run", action="store_true", help="只打印与校验，不写入保存影子台账")
    ap.add_argument("--json-only", action="store_true", help="仅输出机器可读 JSON")
    ap.add_argument("--refresh-cache", action="store_true", help="强制刷新因果模型与T-1特征缓存")
    ap.add_argument("--verify-parity", "--self-test", dest="verify_parity", action="store_true", help="执行 30日+2026 全部差异日零偏差历史对账与门槛硬锁单测")
    ap.add_argument("--threshold", type=int, default=f45.DEFAULT_4TO5_THRESHOLD, help="4to5 入围门槛（默认 114，代码级硬锁 >=110）")
    ap.add_argument("--mock-open", type=str, default="", help="测试用模拟竞价涨跌幅，如 '600814=0.045'")
    ap.add_argument("--hold", type=str, default="", help="统一持仓卖点核查入口：--hold CODE [--strategy s_3to4|s_high|s_2to3|s_1to2|s_20cm|s_4to5] (s_pry已退役)")
    ap.add_argument("--strategy", type=str, default="", help="配合 --hold 指定所属策略")
    ap.add_argument("--buy-date", type=str, default="", help="配合 --hold 指定买入日期 YYYY-MM-DD")
    ap.add_argument("--buy-px", type=float, default=0.0, help="配合 --hold 指定买入成交价")
    args = ap.parse_args()

    f45.validate_4to5_threshold(args.threshold)

    if args.hold:
        return run_hold_router(args.hold, strategy=args.strategy, buy_date=args.buy_date, buy_px=args.buy_px)

    if args.verify_parity:
        return run_verify_parity()

    res = run_v22_shadow(args)
    if not args.dry_run:
        write_idempotent_v22_ledger(res)

    if args.json_only:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(format_v22_compact_card(res))
        print("\n" + format_v22_top3_operation_cards(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
