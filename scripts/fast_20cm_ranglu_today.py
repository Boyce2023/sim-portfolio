#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
fast_20cm_ranglu_today.py — S4.1 20cm让路三独立早盘子策略实盘引擎 (F2c_KeepZT_L1L2L4_925only)
====================================================================================================
三条子策略在代码、冻结参数字典、打分函数、策略ID、出场规格上 100% 独立（仅在最终单槽空仓日按 score_uni 取 Top-1）：
  1. s_20cm_l4_v11   (20cm深水V1.1)   — 9净正交因子 + P1_short + V1.1 四分支动态卖树
  2. s_20cm_l2_inst  (20cm早盘真公募) — 4Y Top50 PM/公募代理 + ZSXQ60 + 10->20跨板 + T+1
  3. s_20cm_l1_lowopen(20cm早盘低开)   — PWL低开/跟随双核 + KPL题材连续度 + 10cm一字虹吸避险 + T+1

⛔ 铁律保证：
  1. 严禁 import yfinance（D12）。
  2. 所有数据严格 PIT 只读（parquet / JSON / ?mode=ro SQLite），零未来函数。
  3. fail-closed：任何辅源缺失/超时仅降级或返回空，绝不阻断主 S4 发射器。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import datetime
import json
import math
import re
import sqlite3
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden!"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fast_shadow_4piece_today as sh21  # noqa: E402
import s44_rules_engine as eng  # noqa: E402
from cn_trading_calendar import next_cn_trading_day  # noqa: E402

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TABLE1_PQ = SIM_DIR / "data" / "feature_store" / "stock_flow_chip_pit.parquet"
ZSXQ_STK_PQ = SIM_DIR / "data" / "feature_store" / "zsxq_stock_pit_features.parquet"
ZSXQ_THM_PQ = SIM_DIR / "data" / "feature_store" / "zsxq_theme_pit_features.parquet"
ZSXQ_IND_PQ = SIM_DIR / "backtests_astock" / "rd_zsxq_deep_wave1_industry_ts_20261204" / "_cache" / "zsxq_industry_ts_pit.parquet"
FUND_HOLD_PQ = SIM_DIR / "data" / "a_fund_holdings_pit_2015_2026.parquet"
MARGIN_PARQ = SIM_DIR / "data" / "a_margin_pit_2015_2026.parquet"
TOP50_PM_PQ = SIM_DIR / "data" / "v3_deps" / "top50_pm_quarterly_consensus_2016_2026.parquet"
KPL_MERGED = SIM_DIR / "data" / "kpl_plates_2018_2026_merged.jsonl"
KPL_V2 = ROOT / "news-dashboard" / "output" / "kpl_plates_v2.jsonl"
IDX_CACHE = SIM_DIR / "backtests_astock" / "sandbox_lab" / "index_klines_5y_cache.json"
US_DB = SIM_DIR / "data" / "us_price_db"
ZSXQ_COLLISION_BLACKLIST_JSON = SIM_DIR / "data" / "zsxq_keyword_collision_blacklist.json"
THEME_MASTER_PQ = SIM_DIR / "data" / "local_stock_theme_master.parquet"
RD049_IDX_CACHE = SIM_DIR / "data" / "rd049_index_kline_cache.json"
CNINFO_DB = SIM_DIR / "data" / "cninfo_notices_5y_pit.db"
REG_TOX_PQ = SIM_DIR / "data" / "pit_reg_tox_notices_5y_complete.parquet"

TOX_TRUE_EVIL_RE = re.compile(
    r"(?:减持.*(?:计划|预披露)|(?:计划|预披露).*减持|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|终止上市|问询函|关注函|监管工作函)"
)
TOX_EXEMPT_RE = re.compile(
    r"(?:不减持|承诺不减持|终止减持|提前终止减持|减持.*(?:完成|结果|完毕)|实施完毕|回复|回函|取消|撤销|解除|不予|股票交易风险提示|业绩预告|资产减值|商誉减值|计提减值)"
)


def is_true_toxic_notice(title: str) -> bool:
    """A3 真毒丸判定：命中 TOX_TRUE_EVIL_RE 且不命中 TOX_EXEMPT_RE。"""
    t = str(title or "")
    return bool(TOX_TRUE_EVIL_RE.search(t)) and (not bool(TOX_EXEMPT_RE.search(t)))

RE_TRAD = re.compile(
    r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)"
)
RE_BIO = re.compile(r"(?:生物|基因|生命)")

RANGLU_STRATEGY_IDS = ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen")
WIRE_STRATEGY_20CM = "s_20cm"

# ---------- 三条独立冻结参数字典（2025 DEV 锁死，零混参） ----------
PARAMS_L4_V11: dict[str, Any] = {
    "strategy_id": "s_20cm_l4_v11",
    "param_namespace": "20cm_l4_v11",
    "thr_v11_dev": 76.0,
    "sd_v11_dev": 6.324420882616706,
    "w_l4_v11": 1.0,
    "w_p1_short": 2.2,
    "p1_mult": 0.5,
    "thr_uni": 70.0,
    "open_ret_min": -0.10,
    "open_ret_max": -0.030,
    "mkt20_zt_halt": 16,
    "min_listed_days": 10,
    "min_prev_amt_yi": 1.0,
    "w_b1_soft": 4.0,
    "b1_cap": 8.0,
    "b1_lookback_bars": 250,
    "b2_bio_min_fund_cnt": 15,
    "l4_csi1000_ma20_skip_overseas": True,
    "l4_wide_sw2_eq4_pen": 4.0,
    "l4_require_margin_elig": True,
}

PARAMS_L2_INST: dict[str, Any] = {
    "strategy_id": "s_20cm_l2_inst",
    "param_namespace": "20cm_l2_inst",
    "thr_l2_dev": 4.5,
    "sd_l2_dev": 5.979453827899261,
    "l2_shift": 0.5,
    "w_p1_short": 2.2,
    "w_p2_10to20": 2.2,
    "w_p3a_fund4y": 2.5,
    "thr_uni": 70.0,
    "thr_uni_wide_k1": 69.5,
    "min_inst_net_yi": 0.80,
    "min_listed_days": 20,
    "w_us_bear": 0.0, "us_dd_thr": -0.025, "w_us_bounce": 0.0,  # S6.0 T9a_SAFE_5F: A_bounce removed
    "w_def_pen": 4.0, "w_kpl_money": 5.0, "w_kpl_air": 2.0,
    "w_micro_pen": 0.0, "w_chip_tilt": 2.0, "op_mid": -0.02,  # S6.2 A5: L2_C_micro cleared (0 triggers)
    "w_old_lead": 2.5, "w_core_drag": 3.0, "w_inst_lhb": 2.0, "w_zsxq_fund": 0.0,  # S6.2 A5: L2_D_zsxq cleared (eod_repeat_ratio>=1.0)
    "w_quad1_bonus": 6.0, "w_nolead_pen": 6.0,
    "c2_fund_same_chg_max": 8.0, "c2_hn_surge_pct": 10.0, "c2_brok_orgs90_min": 2, "c2_rank_yield_pen": 5.0,
}

PARAMS_L1_LOWOPEN: dict[str, Any] = {
    "strategy_id": "s_20cm_l1_lowopen",
    "param_namespace": "20cm_l1_lowopen",
    "thr_l1_dev": 20.21573693817147,
    "sd_l1_dev": 6.102494720850167,
    "w_p1_short": 2.2,
    "w_p2_yizi_siph": 1.2,
    "thr_uni": 70.0,
    "thr_a": 18.0,
    "thr_b": 14.0,
    "min_listed_days": 10,
    "min_prev_amt_yi": 1.0,
    "l1_csi1000_ma20_skip_overseas": True,
    "thr_uni_wide_k1": 69.0,
}

# ---------- 三条独立出场规格 ----------
EXIT_SPEC_L4_V11: dict[str, Any] = {
    "exit_tree": "v11_4branch_keepzt_yield",
    "wire_sell_strategy": WIRE_STRATEGY_20CM,
    "SELL_V232_20CM_ENABLED": True,
    "SELL_20CM_TRAIL_START_HHMM": 1315,
    "SELL_20CM_TRAIL_ARM_PCT": 8.0,
    "SELL_20CM_TRAIL_DD_PP": 3.5,
    "SELL_1455_MODE": "CLOSE_NOT_ZT",
    "yield_0925_keepzt_thr": 0.195,
}

EXIT_SPEC_L2_INST: dict[str, Any] = {
    "exit_tree": "t1_weak_open_m30_keepzt_yield",  # S6.0 L2_WEAK_OPEN_M30: D0 non-ZT & D1 open <= -3.0% -> 09:30 immediate cut
    "wire_sell_strategy": WIRE_STRATEGY_20CM,
    "SELL_V232_20CM_ENABLED": False,
    "SELL_0925_CUT_BELOW_PCT": -0.03,
    "SELL_1455_MODE": "CLOSE_NOT_ZT",
    "yield_0925_keepzt_thr": 0.195,
}

EXIT_SPEC_L1_LOWOPEN: dict[str, Any] = {
    "exit_tree": "t1_keepzt_yield",
    "wire_sell_strategy": WIRE_STRATEGY_20CM,
    "SELL_V232_20CM_ENABLED": False,  # 当 open_ret in [-0.10, -0.03] 切 V1.1 4分支，其余 T+1 Simple2
    "SELL_1455_MODE": "CLOSE_NOT_ZT",
    "yield_0925_keepzt_thr": 0.195,
}


def _pwl(x: float | np.ndarray, xp: list[float], fp: list[float]) -> float | np.ndarray:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def calc_l4_f05_sr(sr: float) -> float:
    """S4.5 L4_F05_sr: sr<0.10->0.0; [0.10,0.15]->[-2.5,-5.0]; sr>0.15->-5.0."""
    sr_f = float(sr)
    if sr_f < 0.10:
        return 0.0
    return float(_pwl(sr_f, [0.10, 0.15], [-2.5, -5.0]))


def calc_l4_f08_yz20(yz20: float | int) -> float:
    """S4.5 L4_F08_yz20: 0->0.0, 1->-3.0, >=2->-5.0."""
    yz_f = float(yz20)
    if yz_f >= 2.0:
        return -5.0
    if yz_f >= 1.0:
        return -3.0
    return 0.0


def calc_l2_rk_wt(amt_rk: int) -> float:
    """S4.5 L2_rk_slope: rank 1->1.0, rank 2->0.6, rank>=3->0.3."""
    rk_i = int(amt_rk)
    if rk_i == 1:
        return 1.0
    if rk_i == 2:
        return 0.6
    return 0.3


def _is_20cm_code(c6: str) -> bool:
    return str(c6).zfill(6).startswith(("300", "301", "688", "689"))


def _to_qmt_code(c6: str) -> str:
    s = str(c6).strip().split(".")[0].zfill(6)
    return f"{s}.{'SH' if s.startswith(('5', '6', '9')) else 'SZ'}"


def _calc_zt_px_20(pre_close: float) -> float:
    if pre_close <= 0.0:
        return 0.0
    return round(math.floor(pre_close * 1.20 * 100.0 + 0.5 + 1e-9) / 100.0, 2)


def _load_kpl_recent(sig_date: str, lookback_days: int = 210) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, int]]:
    """Read KPL recent plates <= sig_date (KPL_MERGED + KPL_V2 overlay); returns stock->primary_plate, plate->cycle_stats, plate_180_set."""
    stk_plate: dict[str, str] = {}
    plate_stats: dict[str, dict[str, Any]] = {}
    plate_180_dates: dict[str, int] = defaultdict(int)
    if (not KPL_MERGED.exists()) and (not KPL_V2.exists()):
        return stk_plate, plate_stats, plate_180_dates
    cut_dt = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=lookback_days)).isoformat()
    dt_plates: dict[str, dict[str, list[Any]]] = defaultdict(dict)
    for fp in (KPL_MERGED, KPL_V2):
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt_s = str(obj.get("date", ""))[:10]
                if dt_s < cut_dt or dt_s > sig_date:
                    continue
                for p in obj.get("plates", []):
                    pn = str(p.get("plate") or "").strip()
                    if not pn:
                        continue
                    stks = p.get("stocks") or []
                    if (fp == KPL_V2 and (stks or pn not in dt_plates[dt_s])) or (pn not in dt_plates[dt_s]):
                        dt_plates[dt_s][pn] = stks
    by_dt_plate: dict[str, dict[str, int]] = defaultdict(dict)
    by_dt_stk: dict[str, dict[str, str]] = defaultdict(dict)
    for dt_s, pmap in dt_plates.items():
        for pn, stks in pmap.items():
            by_dt_plate[dt_s][pn] = max(by_dt_plate[dt_s].get(pn, 0), len(stks))
            plate_180_dates[pn] += 1
            for s in stks:
                raw_c = s[0] if isinstance(s, (list, tuple)) and s else s
                c6 = str(raw_c or "").strip().split(".")[0].zfill(6)
                if len(c6) == 6 and c6.isdigit() and c6 not in by_dt_stk[dt_s]:
                    by_dt_stk[dt_s][c6] = pn
    cal = sorted(by_dt_plate.keys())
    last5 = cal[-5:] if len(cal) >= 5 else cal
    all_plates = set().union(*(by_dt_plate[d].keys() for d in cal)) if cal else set()
    for pn in all_plates:
        act5 = sum(1 for d in last5 if by_dt_plate[d].get(pn, 0) > 0)
        plate_stats[pn] = {"kpl_active_5d": float(act5), "kpl_zt_t1": float(by_dt_plate.get(sig_date, {}).get(pn, 0))}
    if sig_date in by_dt_stk:
        stk_plate.update(by_dt_stk[sig_date])
    return stk_plate, plate_stats, plate_180_dates


def _load_fund4y_maps(target_c6: set[str], buy_date: str) -> tuple[dict[str, int], dict[str, int]]:
    """Strictly PIT 4Y fund>=2 quarters and Top50 PM>=1 quarters."""
    q_ge2: dict[str, int] = {}
    pm_ge1: dict[str, int] = {}
    if not target_c6:
        return q_ge2, pm_ge1
    yr4 = f"{int(buy_date[:4]) - 4}{buy_date[4:]}"
    try:
        if FUND_HOLD_PQ.exists():
            fh = pq.read_table(FUND_HOLD_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"]).to_pandas()
            fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
            fh["rpt"] = pd.to_datetime(fh["report_date"]).dt.strftime("%Y-%m-%d")
            fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
            fh = fh[(fh["avail"] < buy_date) & (fh["rpt"] >= yr4) & fh["c6"].isin(target_c6)].sort_values(["c6", "rpt", "avail"])
            for c6, grp in fh.groupby("c6", sort=False):
                lat = grp.drop_duplicates("rpt", keep="last")
                q_ge2[str(c6)] = int((lat["fund_cnt"].fillna(0) >= 2).sum())
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_fund4y_maps FUND_HOLD_PQ failed: {type(exc).__name__}: {exc}\n")
    try:
        if TOP50_PM_PQ.exists():
            t50 = pq.read_table(TOP50_PM_PQ, columns=["pool_type", "report_date", "pit_avail_date", "stock_code", "n_top_pm_hold"]).to_pandas()
            t50 = t50[t50["pool_type"] == "prev_year_top50_pit"].copy()
            t50["c6"] = t50["stock_code"].astype(str).str[:6].str.zfill(6)
            t50["rpt"] = pd.to_datetime(t50["report_date"]).dt.strftime("%Y-%m-%d")
            t50["avail"] = pd.to_datetime(t50["pit_avail_date"]).dt.strftime("%Y-%m-%d")
            t50 = t50[(t50["avail"] < buy_date) & (t50["rpt"] >= yr4) & t50["c6"].isin(target_c6)].sort_values(["c6", "rpt", "avail"])
            for c6, grp in t50.groupby("c6", sort=False):
                lat = grp.drop_duplicates("rpt", keep="last")
                pm_ge1[str(c6)] = int((lat["n_top_pm_hold"].fillna(0) >= 1).sum())
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_fund4y_maps TOP50_PM_PQ failed: {type(exc).__name__}: {exc}\n")
    return q_ge2, pm_ge1



def _load_overseas_chain_set() -> set[str]:
    """Load overseas-chain code6 set from shared 5,848-stock local theme master (fail-closed)."""
    try:
        if THEME_MASTER_PQ.exists():
            tm = pd.read_parquet(THEME_MASTER_PQ, columns=["code6", "chain", "primary_theme"])
            m = tm["chain"].astype(str).str.contains("海外", na=False) | tm["primary_theme"].astype(str).str.contains("海外", na=False)
            return {str(c).strip().zfill(6) for c in tm.loc[m, "code6"].tolist() if str(c).strip()}
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_overseas_chain_set failed: {type(exc).__name__}: {exc}\n")
    return set()


def _load_csi1000_below_ma20(sig_date: str) -> dict[str, Any]:
    """Strictly PIT T-1 (<= sig_date) CSI1000 (sh000852) close < MA20 check with live Tencent refresh fallback."""
    series: dict[str, float] = {}
    try:
        if RD049_IDX_CACHE.exists():
            obj = json.loads(RD049_IDX_CACHE.read_text(encoding="utf-8"))
            raw = obj.get("sh000852") or {}
            if isinstance(raw, dict):
                for dt_k, v in raw.items():
                    series[str(dt_k)[:10]] = float(v["close"] if isinstance(v, dict) else v)
            elif isinstance(raw, list):
                for r in raw:
                    series[str(r[0])[:10]] = float(r[2])
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_csi1000_below_ma20 cache failed: {type(exc).__name__}: {exc}\n")
    max_dt = max(series.keys()) if series else ""
    if max_dt < sig_date:
        try:
            url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000852,day,,,30,qfq"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with _NO_PROXY_OPENER.open(req, timeout=3.0) as resp:
                j = json.loads(resp.read().decode("utf-8", errors="ignore"))
            bars = ((j.get("data") or {}).get("sh000852") or {}).get("day") or []
            for b in bars:
                if isinstance(b, list) and len(b) >= 3:
                    series[str(b[0])[:10]] = float(b[2])
        except Exception as exc:
            sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_csi1000_below_ma20 live fetch failed: {type(exc).__name__}: {exc}\n")
    pts = sorted((d, c) for d, c in series.items() if d <= sig_date)
    if len(pts) < 20:
        return {"ok": False, "below_ma20": False, "close": 0.0, "ma20": 0.0, "as_of": pts[-1][0] if pts else ""}
    last20 = pts[-20:]
    cl = float(last20[-1][1])
    ma20 = float(sum(c for _, c in last20) / 20.0)
    return {"ok": True, "below_ma20": cl < ma20, "close": round(cl, 3), "ma20": round(ma20, 3), "as_of": last20[-1][0]}


def _load_zsxq_collision_set() -> set[str]:
    """Load 49-stock ZSXQ generic-name keyword collision blacklist (fail-closed)."""
    try:
        if ZSXQ_COLLISION_BLACKLIST_JSON.exists():
            obj = json.loads(ZSXQ_COLLISION_BLACKLIST_JSON.read_text(encoding="utf-8"))
            codes = obj.get("codes") if isinstance(obj, dict) else obj
            if isinstance(codes, list):
                return {str(c).strip().zfill(6) for c in codes if str(c).strip()}
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_zsxq_collision_set failed: {type(exc).__name__}: {exc}\n")
    return set()


def _load_zsxq_context(sig_date: str, target_c6: set[str]) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Load 60d solid ZSXQ stock counts (excluding collision blacklist) and theme money-confirm metrics (fail-closed)."""
    stk_sol60: dict[str, float] = {}
    thm_map: dict[str, dict[str, Any]] = {}
    collision_set = _load_zsxq_collision_set()
    cut60 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=95)).isoformat()
    try:
        if ZSXQ_STK_PQ.exists() and target_c6:
            zs = pq.read_table(
                ZSXQ_STK_PQ,
                columns=["trade_date", "code6", "eod_indep_cnt", "eod_repeat_ratio"],
                filters=[("trade_date", ">=", cut60), ("trade_date", "<=", sig_date)],
            ).to_pandas()
            zs = zs[zs["code6"].isin(target_c6)]
            for c6, grp in zs.groupby("code6", sort=False):
                c6_s = str(c6).zfill(6)
                if c6_s in collision_set:
                    stk_sol60[c6_s] = 0.0
                    continue
                sol = ((grp["eod_indep_cnt"].fillna(0) >= 1) & (grp["eod_repeat_ratio"].fillna(1.0) <= 0.5)).sum()
                stk_sol60[c6_s] = float(sol)
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_zsxq_context ZSXQ_STK_PQ failed: {type(exc).__name__}: {exc}\n")
    try:
        if ZSXQ_IND_PQ.exists():
            ind_max = str(pd.read_parquet(ZSXQ_IND_PQ, columns=["dt"])["dt"].max())[:10]
            if ind_max < sig_date:
                thm_ok = ZSXQ_THM_PQ.exists() and str(pd.read_parquet(ZSXQ_THM_PQ, columns=["trade_date"])["trade_date"].max())[:10] >= sig_date
                if not thm_ok:
                    sys.stderr.write(
                        f"[WARN fast_20cm_ranglu] zsxq_industry_ts_pit.parquet stale (max={ind_max} < sig={sig_date}); "
                        f"and ZSXQ_THM_PQ stale/missing\n"
                    )
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] check ZSXQ_IND_PQ failed: {type(exc).__name__}: {exc}\n")
    try:
        if ZSXQ_THM_PQ.exists():
            zt = pq.read_table(
                ZSXQ_THM_PQ,
                columns=["trade_date", "theme_layer", "theme_name", "eod_indep_cnt", "t2_amt_share_2d_chg", "t2_score_money", "t2_spiral_break_alert"],
                filters=[("trade_date", ">=", cut60), ("trade_date", "<=", sig_date)],
            ).to_pandas()
            zt["trade_date"] = zt["trade_date"].astype(str).str[:10]
            zt = zt[zt["theme_layer"].isin(["SW2", "SUB_THEME"]) & (zt["trade_date"] == sig_date)]
            for r in zt.itertuples(index=False):
                thm_map[str(r.theme_name)] = {
                    "zsxq_mon_5d": float(r.t2_amt_share_2d_chg or 0.0) if pd.notna(r.t2_amt_share_2d_chg) else 0.0,
                    "kpl_ind_money_confirm_5d": float(r.t2_amt_share_2d_chg or 0.0) if pd.notna(r.t2_amt_share_2d_chg) else 0.0,
                    "kpl_spiral_break_flag": bool(r.t2_spiral_break_alert) if pd.notna(r.t2_spiral_break_alert) else False,
                    "kpl_msg_20d_sum": float(r.eod_indep_cnt or 0.0),
                }
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_zsxq_context ZSXQ_THM_PQ failed: {type(exc).__name__}: {exc}\n")
    return stk_sol60, thm_map


def _load_l4_b1_b2_context(
    sig_date: str,
    l4_target_c6: set[str],
    lookback_bars: int = 250,
) -> tuple[dict[str, int], dict[str, float]]:
    """Strictly PIT T-1 (<= sig_date) B1 isolated-spike-fade count (250 bars) & B2 full H1/FY fund_cnt for L4 only."""
    b1_map: dict[str, int] = {}
    full_fc_map: dict[str, float] = {}
    if not l4_target_c6:
        return b1_map, full_fc_map

    # 1) B1: 250 trading days (~420 calendar days) of adj_close/ret/ret_20d/is_zt/streak strictly <= sig_date
    try:
        cut_b1 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=420)).isoformat()
        fc = pq.read_table(
            TABLE1_PQ,
            columns=["date", "code6", "adj_close", "ret", "ret_20d", "is_zt", "streak"],
            filters=[("date", ">=", cut_b1), ("date", "<=", sig_date), ("code6", "in", sorted(l4_target_c6))],
        ).to_pandas()
        if not fc.empty:
            fc["c6"] = fc["code6"].astype(str).str.zfill(6)
            fc = fc.sort_values(["c6", "date"], kind="mergesort")
            for c6, grp in fc.groupby("c6", sort=False):
                dts = grp["date"].to_numpy()
                pos = len(dts) - 1
                if pos < 1 or str(dts[pos]) != sig_date:
                    continue
                ac = pd.to_numeric(grp["adj_close"], errors="coerce").to_numpy(np.float64)
                ret = pd.to_numeric(grp["ret"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                r20 = pd.to_numeric(grp["ret_20d"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                is_zt = grp["is_zt"].fillna(False).to_numpy(bool)
                stk = pd.to_numeric(grp["streak"], errors="coerce").fillna(0).to_numpy(np.int32)
                m = len(dts)
                pac = np.empty(m, dtype=np.float64)
                pac[0] = ac[0] / (1.0 + ret[0]) if (1.0 + ret[0]) > 0 else ac[0]
                pac[1:] = ac[:-1]
                is_20 = str(c6).startswith(("30", "688", "689"))
                sp_thr = 0.15 if is_20 else 0.095
                r20_prior = np.zeros(m, dtype=np.float64)
                r20_prior[1:] = r20[:-1]
                iso_sp = (is_zt | (ret >= sp_thr)) & (r20_prior < 0.25) & (stk <= 2)
                lo = max(1, pos - int(lookback_bars))
                sp_days = np.flatnonzero(iso_sp[lo:pos]) + lo
                c250 = 0
                last_s = -999
                for s in sp_days:
                    if s - last_s < 8:
                        continue
                    hi_u = min(pos + 1, s + 11)
                    if hi_u <= s + 1:
                        continue
                    p0, p1 = float(pac[s]), float(ac[s])
                    if p1 <= p0:
                        continue
                    sub_ac = ac[s + 1 : hi_u]
                    if np.any((sub_ac > 0) & (sub_ac <= p0 + 0.30 * (p1 - p0))):
                        c250 += 1
                        last_s = int(s)
                b1_map[str(c6)] = int(c250)
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_l4_b1_b2_context B1 failed: {type(exc).__name__}: {exc}\n")

    # 2) B2: H1/FY (rm in {6, 12}) full holdings fund_cnt strictly pit_avail_date < sig_date
    try:
        if FUND_HOLD_PQ.exists():
            fh = pq.read_table(FUND_HOLD_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"]).to_pandas()
            fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
            fh = fh[fh["c6"].isin(l4_target_c6)].copy()
            if not fh.empty:
                fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
                fh["rdate"] = fh["report_date"].astype(str).str[:10]
                fh["rm"] = pd.to_datetime(fh["rdate"]).dt.month
                fh = fh[fh["rm"].isin([6, 12]) & (fh["avail"] < sig_date)].sort_values(["c6", "avail", "rdate"])
                for c6, grp in fh.groupby("c6", sort=False):
                    full_fc_map[str(c6)] = float(np.nan_to_num(grp["fund_cnt"].iloc[-1], nan=0.0))
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_l4_b1_b2_context B2 failed: {type(exc).__name__}: {exc}\n")

    return b1_map, full_fc_map


def _load_l4_margin_elig_map(
    sig_date: str,
    buy_date: str,
    l4_target_c6: set[str],
    df_sig: pd.DataFrame,
) -> tuple[dict[str, bool], str]:
    """Strictly PIT margin eligibility for L4 (a_margin_pit pit_avail<=buy_date & date<=sig_date; fallback Table1)."""
    out: dict[str, bool] = {}
    as_of = ""
    if not l4_target_c6:
        return out, as_of
    try:
        if MARGIN_PARQ.exists():
            cut_m = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=15)).isoformat()
            mg = pq.read_table(
                MARGIN_PARQ,
                columns=["date", "pit_avail_date", "code"],
                filters=[("date", ">=", cut_m), ("date", "<=", sig_date), ("pit_avail_date", "<=", buy_date)],
            ).to_pandas()
            if not mg.empty:
                mg_dates = mg["date"].astype(str).str[:10]
                d_cnts = mg_dates.value_counts()
                full_dates = sorted(d for d, cnt in d_cnts.items() if int(cnt) >= 3500)
                if full_dates:
                    as_of = full_dates[-1]
                    max_raw = str(mg_dates.max())
                    if as_of != max_raw:
                        sys.stderr.write(
                            f"[WARN fast_20cm_ranglu] MARGIN_PARQ partial date={max_raw}({int(d_cnts.get(max_raw, 0))}<3500); "
                            f"using latest complete PIT date={as_of}({int(d_cnts[as_of])})\n"
                        )
                    gap_d = (datetime.date.fromisoformat(sig_date) - datetime.date.fromisoformat(as_of)).days
                    if gap_d <= 10:
                        mset = set(mg.loc[mg_dates == as_of, "code"].astype(str).str.zfill(6))
                        for c6 in l4_target_c6:
                            out[c6] = c6 in mset
                        return out, as_of
                else:
                    as_of = str(mg_dates.max())
                sys.stderr.write(f"[WARN fast_20cm_ranglu] MARGIN_PARQ stale/incomplete (as_of={as_of} vs sig={sig_date}); fallback Table1\n")
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] load MARGIN_PARQ failed: {type(exc).__name__}: {exc}\n")
    if "margin_elig" in df_sig.columns:
        sub = df_sig.copy()
        sub["c6"] = sub["code6"].astype(str).str.zfill(6)
        mmap = dict(zip(sub["c6"], sub["margin_elig"].eq(True)))
        for c6 in l4_target_c6:
            out[c6] = bool(mmap.get(c6, False))
        as_of = sig_date
    return out, as_of


def _load_us_tech_state(buy_date: str) -> dict[str, float]:
    out = {"smh_vs_ma20": 0.0, "smh_dd20": 0.0, "qqq_vs_ma20": 0.0}
    try:
        for rel, pfx in (("sectors/SMH.parquet", "smh"), ("benchmarks/QQQ.parquet", "qqq")):
            p = US_DB / rel
            if not p.exists():
                continue
            u = pd.read_parquet(p).sort_index()
            col = "adj_close" if "adj_close" in u.columns else "close"
            dt_s = pd.to_datetime(u.index).strftime("%Y-%m-%d")
            s = pd.to_numeric(u[col], errors="coerce")
            m = (dt_s < buy_date) & s.notna()
            s = s[m].tail(25)
            if len(s) >= 10:
                last_px = float(s.iloc[-1])
                ma20 = float(s.tail(20).mean())
                hi20 = float(s.tail(20).max())
                out[f"{pfx}_vs_ma20"] = last_px / ma20 - 1.0 if ma20 > 0 else 0.0
                if pfx == "smh":
                    out["smh_dd20"] = last_px / hi20 - 1.0 if hi20 > 0 else 0.0
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_us_tech_state failed: {type(exc).__name__}: {exc}\n")
    return out


def _load_l2_seesaw_lead_ctx(sig_date: str) -> dict[str, Any]:
    """Compute strictly T-1 PIT Quad1 (HS300>0 & Top50 amt share >= 120d Q70) and SW2 4d leader counts for s_20cm_l2_inst."""
    out: dict[str, Any] = {"ok": False, "quad1": False, "big_vol_dom": False, "c3_ret": 0.0, "sw2_map": {}, "sw2_leaders": {}}
    try:
        dt_lo = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=230)).isoformat()
        sf = pq.read_table(
            TABLE1_PQ,
            columns=["date", "code6", "is_st", "open", "close", "ret", "amt_yi", "float_mv_yi", "streak"],
            filters=[("date", ">=", dt_lo), ("date", "<=", sig_date)],
        ).to_pandas()
        if sf.empty:
            return out
        sf["date"] = sf["date"].astype(str).str[:10]
        sf["code6"] = sf["code6"].astype(str).str.zfill(6)
        dates = sorted(sf["date"].unique().tolist())
        if sig_date not in dates or len(dates) < 35:
            return out
        # 1) Top50 turnover share rolling 120d Q70 (non-ST full-A)
        ns = sf[~sf["is_st"].eq(True)]
        tot_amt = ns.groupby("date")["amt_yi"].sum()
        top50_amt = ns.sort_values(["date", "amt_yi"], ascending=[True, False]).groupby("date").head(50).groupby("date")["amt_yi"].sum()
        t50_sh = (top50_amt / tot_amt.replace(0.0, np.nan)).reindex(dates)
        q70 = t50_sh.rolling(120, min_periods=30).quantile(0.70)
        big_vol_dom = bool(pd.notna(t50_sh.loc[sig_date]) and pd.notna(q70.loc[sig_date]) and (t50_sh.loc[sig_date] >= q70.loc[sig_date]))
        # HS300 return on sig_date (local cache + Tencent fallback if stale)
        c3_map: dict[str, float] = {}
        idx_p = SIM_DIR / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
        if idx_p.exists():
            raw_idx = json.loads(idx_p.read_text(encoding="utf-8")).get("sh000300", {})
            if isinstance(raw_idx, dict):
                c3_map = {str(k)[:10]: float(v) for k, v in raw_idx.items() if v is not None}
        if sig_date not in c3_map:
            u = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,{dates[-10]},{sig_date},20,qfq"
            with _NO_PROXY_OPENER.open(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=6) as resp:
                rd = json.loads(resp.read().decode("utf-8", errors="ignore"))["data"]["sh000300"]["day"]
            for row in rd:
                c3_map[str(row[0])[:10]] = float(row[2])
        c3_dts = sorted(d for d in c3_map if d <= sig_date)
        c3_ret = (c3_map[c3_dts[-1]] / c3_map[c3_dts[-2]] - 1.0) if (len(c3_dts) >= 2 and c3_dts[-1] == sig_date) else 0.0
        quad1 = bool((c3_ret > 0.0) and big_vol_dom)
        # 2) SW2 4-day counter-trend leader counts on sig_date (bit-for-bit aligned with _seesaw_lead_pit.py)
        tm = pq.read_table(THEME_MASTER_PQ, columns=["code6", "sw2"]).to_pandas()
        tm["code6"] = tm["code6"].astype(str).str.zfill(6)
        sw2_map = dict(zip(tm["code6"], tm["sw2"].astype(str)))
        last4 = set(dates[-4:])
        sf4 = sf[sf["date"].isin(last4)].sort_values(["code6", "date"])
        g4 = sf4.groupby("code6", sort=False)
        agg = g4.agg(
            n=("date", "size"), is_st=("is_st", "last"), mv=("float_mv_yi", "last"),
            amt4=("amt_yi", "mean"), min_r=("ret", "min"), max_stk=("streak", "max"),
            ret4=("ret", lambda s: float(np.expm1(np.log1p(np.clip(s.to_numpy(float), -0.99, None)).sum()))),
            yang_co=("close", lambda s: 0),
        )
        yang_s = (sf4["close"] > sf4["open"]).astype(np.int8).groupby(sf4["code6"]).sum()
        agg["yang_co"] = yang_s.reindex(agg.index).fillna(0).astype(int)
        v4 = agg[agg["n"] == 4].copy()
        mkt_med = float(v4["ret4"].median()) if not v4.empty else 0.0
        v4["ex4"] = v4["ret4"] - mkt_med
        v4["is_lead"] = (
            (~v4["is_st"].eq(True)) & (v4["mv"] >= 60.0) & (v4["amt4"] >= 4.0)
            & (v4["ret4"] >= 0.06) & (v4["ex4"] >= 0.06) & (v4["min_r"] > -0.055)
            & (v4["max_stk"] <= 2) & (v4["yang_co"] >= 3)
        )
        v4["sw2"] = v4.index.map(sw2_map)
        sw_cnt = v4.dropna(subset=["sw2"]).groupby("sw2")["is_lead"].sum().astype(int).to_dict()
        out.update({"ok": True, "quad1": quad1, "big_vol_dom": big_vol_dom, "c3_ret": round(c3_ret, 5), "sw2_map": sw2_map, "sw2_leaders": sw_cnt})
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_l2_seesaw_lead_ctx failed: {type(exc).__name__}: {exc}\n")
    return out


def _next_trading_day(sig_date: str) -> str:
    cal = eng.get_sfc_calendar()
    if sig_date in cal:
        idx = cal.index(sig_date)
        if idx + 1 < len(cal):
            return cal[idx + 1]
    return next_cn_trading_day(sig_date)


def _load_ranglu_context(
    asof_date: str = "",
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    live_quotes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load strictly PIT Table 1 + KPL + ZSXQ + Fund4Y + 09:25 Tencent quotes in <2s."""
    today_cst = datetime.datetime.now().strftime("%Y-%m-%d")
    cut_dt = (datetime.date.fromisoformat(asof_date or today_cst) - datetime.timedelta(days=280)).isoformat()
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "high", "close", "qfq_factor", "ret",
        "amt_yi", "real_free_mcap_yi", "ret_5d", "is_zt", "is_yizi", "streak",
        "zt_cnt_60d", "seal_ratio", "lhb_inst_net_yi", "reg_letter_10d",
        "halt_10d", "zdjk_active", "tox_90d", "margin_elig",
    ]
    flt = [("date", ">=", cut_dt)]
    if asof_date:
        flt.append(("date", "<=", asof_date))
    df = pq.read_table(TABLE1_PQ, columns=cols, filters=flt).to_pandas()
    if df.empty:
        return {"ok": False, "error": "empty_table1"}
    sig_date = str(df["date"].max())[:10]
    if asof_date:
        buy_date = _next_trading_day(sig_date)
    else:
        buy_date = today_cst if today_cst > sig_date else _next_trading_day(sig_date)
    df_sig = df[df["date"] == sig_date].copy()
    is_20_sig = df_sig["code6"].astype(str).str.zfill(6).str.startswith(("300", "301", "688", "689"))
    non_st_sig = ~df_sig["is_st"].eq(True)
    prev_mkt20_zt = int((is_20_sig & non_st_sig & df_sig["is_zt"].eq(True)).sum())
    prev_mkt10_zt = int(((~is_20_sig) & non_st_sig & df_sig["is_zt"].eq(True)).sum())
    prev_mkt_amt_yi = max(100.0, float(df_sig["amt_yi"].fillna(0.0).sum()))

    # Pre-compute per-stock trailing metrics on 20cm universe
    p20_hist = df[df["code6"].astype(str).str.zfill(6).str.startswith(("300", "301", "688", "689"))].sort_values(["code6", "date"])
    ret3_map: dict[str, float] = {}
    amt20_map: dict[str, float] = {}
    wave250_map: dict[str, float] = {}
    days_since_peak_60d_map: dict[str, int] = {}
    for c6, g in p20_hist.groupby("code6", sort=False):
        cs = g["close"].to_numpy(float)
        if len(cs) >= 4 and cs[-4] > 0:
            ret3_map[str(c6)] = float(cs[-1] / cs[-4] - 1.0)
        amt20_map[str(c6)] = float(g["amt_yi"].tail(20).mean())
        lo_c, hi_c = float(np.min(cs)), float(np.max(cs))
        wave250_map[str(c6)] = float(hi_c / lo_c - 1.0) if lo_c > 0 else 0.0
        g_ws = g[g["date"].astype(str).str[:10] < sig_date].tail(60)
        if not g_ws.empty:
            qf_arr = g_ws["qfq_factor"].to_numpy(float)
            qf_arr = np.where((qf_arr > 0.0) & np.isfinite(qf_arr), qf_arr, 1.0)
            hi_arr = g_ws["high"].to_numpy(float) / qf_arr
            hi_arr = hi_arr[np.isfinite(hi_arr) & (hi_arr > 0.0)]
            if len(hi_arr) > 0:
                mx_hi = float(np.max(hi_arr))
                pk_rel = int(np.where(hi_arr >= mx_hi - 1e-12)[0][-1])
                days_since_peak_60d_map[str(c6).zfill(6)] = int((len(hi_arr) - 1) - pk_rel)

    # Pool union: yesterday 20cm ZT OR yesterday 20cm KPL-related non-ST
    stk_plate, plate_stats, plate_180_cnt = _load_kpl_recent(sig_date)
    df_20 = df_sig[is_20_sig & non_st_sig].copy()
    df_20["c6"] = df_20["code6"].astype(str).str.zfill(6)
    df_20["mcap_pct_20cm"] = df_20["real_free_mcap_yi"].rank(pct=True).fillna(0.5)
    df_20["kpl_plate"] = df_20["c6"].map(stk_plate).fillna("")
    cand_mask = df_20["is_zt"].eq(True) | (df_20["kpl_plate"] != "")
    cand_df = df_20[cand_mask].copy().reset_index(drop=True)

    # 10cm cross-board stats on sig_date by kpl_plate
    df_10 = df_sig[(~is_20_sig) & non_st_sig].copy()
    df_10["c6"] = df_10["code6"].astype(str).str.zfill(6)
    df_10["kpl_plate"] = df_10["c6"].map(stk_plate).fillna("")
    cb_10_by_plate: dict[str, dict[str, Any]] = {}
    d10_peers_all: list[str] = []
    for pn, grp in df_10[df_10["kpl_plate"] != ""].groupby("kpl_plate", sort=False):
        zt_g = grp[grp["is_zt"].eq(True)]
        c2p = int((zt_g["streak"].fillna(0) >= 2).sum())
        max_st = int(zt_g["streak"].fillna(0).max()) if not zt_g.empty else 0
        seal_m = float(zt_g["seal_ratio"].fillna(0.0).mean()) if not zt_g.empty else 0.0
        rk_df = grp.sort_values("ret_5d", ascending=False).reset_index(drop=True)
        top_r5 = float(rk_df["ret_5d"].iloc[0]) if not rk_df.empty else 0.0
        peers = grp["c6"].tolist()
        d10_peers_all.extend(peers)
        cb_10_by_plate[str(pn)] = {
            "t1_10cm_2plus_cnt": float(c2p),
            "t1_10cm_seal_mean": seal_m,
            "d10_max_streak": float(max_st),
            "d10_top_ret5d": top_r5,
            "peers": peers,
            "d10_leader_c6": str(zt_g.sort_values("streak", ascending=False)["c6"].iloc[0]) if not zt_g.empty else "",
        }

    # Fetch 09:25 live quotes for 20cm candidates + yesterday 20cm ZT + 10cm KPL peers
    q_map: dict[str, dict[str, Any]] = dict(live_quotes or {})
    if (not premarket) and (live_quotes is None):
        need_c6 = set(cand_df["c6"].tolist()) | set(d10_peers_all)
        need_syms = [("sh" if c.startswith(("5", "6", "9")) else "sz") + c for c in sorted(need_c6) if c not in q_map]
        if need_syms:
            try:
                q_map.update(sh21.fetch_qq(need_syms))
            except Exception as exc:
                sys.stderr.write(f"[WARN fast_20cm_ranglu] fetch_qq live quote failed: {type(exc).__name__}: {exc}\n")
    if mock_open:
        for c6_m, op_r in mock_open.items():
            c6_z = str(c6_m).strip().split(".")[0].zfill(6)
            row_m = df_20[df_20["c6"] == c6_z]
            if row_m.empty:
                row_m = df_10[df_10["c6"] == c6_z]
            pre_m = float(row_m["close"].iloc[0]) if not row_m.empty else 10.0
            op_px = round(pre_m * (1.0 + float(op_r)), 2)
            zt_px = _calc_zt_px_20(pre_m) if _is_20cm_code(c6_z) else round(pre_m * 1.10, 2)
            q_map[c6_z] = {"pre": pre_m, "open": op_px, "raw_open": op_px, "opct": float(op_r), "zt": zt_px, "is_yizi": bool(op_px >= zt_px - 0.005), "q_dt": "MOCK_LIVE", "q_hhmm": "0925"}

    # Market 20cm 09:25 yizi count (E3: strictly require q_hhmm >= 0925)
    mkt20_yz0925 = 0
    for c6_z in df_20[df_20["is_zt"].eq(True)]["c6"].tolist():
        rq = q_map.get(c6_z) or {}
        if _is_rq_0925_live(rq, sig_date) and (rq.get("is_yizi") or (float(rq.get("opct") or 0.0) >= 0.195)):
            mkt20_yz0925 += 1

    # 10cm 09:25 yizi & strong open per plate (E3: strictly require q_hhmm >= 0925)
    for pn, info in cb_10_by_plate.items():
        yz09, str09 = 0, 0
        for pc in info["peers"]:
            rq = q_map.get(pc) or {}
            if not _is_rq_0925_live(rq, sig_date):
                continue
            op_r = float(rq.get("opct") or 0.0)
            if rq.get("is_yizi") or op_r >= 0.095:
                yz09 += 1
            if rq.get("is_yizi") or op_r >= 0.02:
                str09 += 1
        info["t0_0925_10cm_yizi_cnt"] = float(yz09)
        info["plate_0925_strong_cnt_ex"] = float(str09)
        ld_q = q_map.get(info["d10_leader_c6"]) or {}
        ld_ok = _is_rq_0925_live(ld_q, sig_date)
        info["d10_open_ret"] = float(ld_q.get("opct") or 0.0) if ld_ok else 0.0
        info["d10_yizi_open"] = 1.0 if (ld_ok and ld_q.get("is_yizi")) else 0.0

    # 4 benchmark indices via s44_rules_engine (covers 60/00/30:399102/68:000688) & sz399107 3d return
    idx_r3 = 0.0
    four_indices: dict[str, dict[str, float]] = {}
    try:
        four_indices = eng.load_four_indices_pit(sig_date)
        sz_pts = sorted((k, float(v)) for k, v in (four_indices.get("00") or {}).items() if k <= sig_date)
        if len(sz_pts) >= 4 and sz_pts[-4][1] > 0:
            idx_r3 = sz_pts[-1][1] / sz_pts[-4][1] - 1.0
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] load_four_indices_pit failed ({sig_date}): {type(exc).__name__}: {exc}\n")

    target_set = set(cand_df["c6"].tolist())
    zdjk_map = eng.load_zdjk_pit(sig_date, buy_date)
    reg_map = eng.load_reg_pit(sig_date)
    abn_map = eng.compute_abn_spaces_batch(target_set, sig_date) if target_set else {}
    ice_info = eng.compute_mkt_ice_3d_max(sig_date)
    sw2_info = eng.compute_sw2_max_streak(sig_date)
    l4_target_set = {
        str(r.c6) for r in cand_df.itertuples(index=False)
        if bool(r.is_zt) and int(r.streak or 0) == 1 and not bool(r.is_yizi)
    }
    q_ge2_map, pm_ge1_map = _load_fund4y_maps(target_set, buy_date)
    stk_sol60, thm_map = _load_zsxq_context(sig_date, target_set)
    us_state = _load_us_tech_state(buy_date)
    l4_b1_map, l4_full_fc_map = _load_l4_b1_b2_context(sig_date, l4_target_set, lookback_bars=int(PARAMS_L4_V11["b1_lookback_bars"]))
    l4_margin_elig_map, l4_margin_as_of = _load_l4_margin_elig_map(sig_date, buy_date, l4_target_set, df_sig)
    overseas_chain_set = _load_overseas_chain_set()
    csi1000_state = _load_csi1000_below_ma20(sig_date)

    # Plate rank by amt among 20cm ZT
    plate_zt_cnt: dict[str, int] = defaultdict(int)
    plate_20_amts: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for r in cand_df.itertuples(index=False):
        if r.kpl_plate:
            if bool(r.is_zt):
                plate_zt_cnt[str(r.kpl_plate)] += 1
            plate_20_amts[str(r.kpl_plate)].append((float(r.amt_yi or 0.0), str(r.c6)))
    plate_rk_map: dict[tuple[str, str], int] = {}
    for pn, items in plate_20_amts.items():
        items.sort(key=lambda x: (-x[0], x[1]))
        for rk_i, (_, c6_i) in enumerate(items, 1):
            plate_rk_map[(pn, c6_i)] = rk_i

    try:
        from zsxq_pit_theme_overlay import evaluate_zsxq_pit_overlay
        zsxq_overlay_map = evaluate_zsxq_pit_overlay(sig_date, [str(c) for c in cand_df["c6"].unique().tolist()])
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] evaluate_zsxq_pit_overlay failed: {type(exc).__name__}: {exc}\n")
        zsxq_overlay_map = {}

    return {
        "ok": True,
        "sig_date": sig_date,
        "buy_date": buy_date,
        "premarket": premarket,
        "is_monday": datetime.date.fromisoformat(buy_date).weekday() == 0,
        "prev_mkt20_zt": prev_mkt20_zt,
        "prev_mkt10_zt": prev_mkt10_zt,
        "halt_ge16": prev_mkt20_zt >= 16,
        "mkt20_yz0925": mkt20_yz0925,
        "prev_mkt_amt_yi": prev_mkt_amt_yi,
        "idx_r3_sz399107": idx_r3,
        "cand_df": cand_df,
        "q_map": q_map,
        "ret3_map": ret3_map,
        "amt20_map": amt20_map,
        "wave250_map": wave250_map,
        "days_since_peak_60d_map": days_since_peak_60d_map,
        "plate_stats": plate_stats,
        "plate_180_cnt": plate_180_cnt,
        "cb_10_by_plate": cb_10_by_plate,
        "q_ge2_map": q_ge2_map,
        "pm_ge1_map": pm_ge1_map,
        "stk_sol60": stk_sol60,
        "thm_map": thm_map,
        "us_state": us_state,
        "plate_zt_cnt": plate_zt_cnt,
        "plate_rk_map": plate_rk_map,
        "l4_b1_map": l4_b1_map,
        "l4_full_fc_map": l4_full_fc_map,
        "l4_margin_elig_map": l4_margin_elig_map,
        "l4_margin_as_of": l4_margin_as_of,
        "overseas_chain_set": overseas_chain_set,
        "csi1000_state": csi1000_state,
        "csi1000_lt_ma20": bool(csi1000_state.get("below_ma20")),
        "zsxq_overlay_map": zsxq_overlay_map,
        "l2_seesaw_lead": _load_l2_seesaw_lead_ctx(sig_date),
        "l2_att_map": _load_l2_c2_att_map(sig_date, cand_df),
        "four_indices": four_indices,
        "zdjk_map": zdjk_map,
        "reg_map": reg_map,
        "abn_map": abn_map,
        "ice_info": ice_info,
        "sw2_info": sw2_info,
    }


def _load_l2_c2_att_map(sig_date: str, cand_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    try:
        from astock_attention_pit_helper import load_l2_attention_pit
        l2_c6 = {str(r.c6) for r in cand_df.itertuples(index=False) if bool(r.is_zt) and float(r.lhb_inst_net_yi or 0.0) >= float(PARAMS_L2_INST["min_inst_net_yi"])}
        return load_l2_attention_pit(sig_date, l2_c6)
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _load_l2_c2_att_map failed: {type(exc).__name__}: {exc}\n")
        return {}


def _is_rq_0925_live(rq: dict | None, sig_dt: str = "") -> bool:
    if not isinstance(rq, dict) or not rq:
        return False
    q_dt = str(rq.get("q_dt") or "")
    if q_dt in ("MOCK_LIVE", "9999-12-31"):
        return True
    if sig_dt and not (q_dt > sig_dt):
        return False
    q_hhmm = str(rq.get("q_hhmm") or "")
    if len(q_hhmm) == 4 and q_hhmm.isdigit():
        return q_hhmm >= "0925"
    return True


def _extract_quote_fields(c6: str, pre_fallback: float, ctx: dict[str, Any]) -> dict[str, Any]:
    rq = (ctx.get("q_map") or {}).get(c6) or {}
    q_dt = str(rq.get("q_dt") or "")
    sig_dt = str(ctx.get("sig_date") or "")
    pre_c = round(float(rq.get("pre") or pre_fallback or 0.0), 2)
    open_px = round(float(rq["raw_open"] if "raw_open" in rq else (rq.get("open") or 0.0)), 2)
    zt_px = _calc_zt_px_20(pre_c)
    has_live = (not ctx.get("premarket")) and open_px > 0.0 and pre_c > 0.0 and _is_rq_0925_live(rq, sig_dt)
    open_ret = (open_px / pre_c - 1.0) if (has_live and pre_c > 0.0) else 0.0
    is_yizi = bool(rq.get("is_yizi", False)) or (has_live and zt_px > 0.0 and open_px >= zt_px - 0.005)
    return {
        "has_live": has_live, "pre_close": pre_c, "open_px": open_px,
        "zt_px": zt_px, "open_ret": open_ret, "is_yizi_open": is_yizi, "q_dt": q_dt,
    }


def _calc_p1_short_delta(plate: str, ctx: dict[str, Any], w_p1_short: float) -> float:
    ps = (ctx.get("plate_stats") or {}).get(plate) or {}
    tm = (ctx.get("thm_map") or {}).get(plate) or {}
    act5 = float(ps.get("kpl_active_5d") or 0.0)
    mon5 = float(tm.get("zsxq_mon_5d") or 0.0)
    s_relay = float(_pwl(act5, [0.0, 1.0, 2.5, 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0]))
    s_flow = float(_pwl(mon5, [-0.02, 0.0, 0.015], [-0.8, 0.0, 1.0]))
    return w_p1_short * (0.65 * s_relay + 0.35 * s_flow)


def _verify_true_tox_90d_pit(c6: str, sig_date: str, ctx: dict[str, Any]) -> bool:
    """Secondary PIT check when tox_90d is True: exempt false positives (实施完毕/提前终止/业绩预告/风险提示); fail-closed if unreadable."""
    c6_s = str(c6).zfill(6)
    sd_s = str(sig_date or "")[:10]
    if not sd_s:
        return True
    cache = ctx.setdefault("_tox_recheck_cache", {})
    key = (c6_s, sd_s)
    if key in cache:
        return bool(cache[key])

    is_tox = True  # fail-closed default
    try:
        d90 = (datetime.date.fromisoformat(sd_s) - datetime.timedelta(days=90)).isoformat()
        hi_ts = f"{sd_s} 23:59:59"
        titles: list[str] = []
        db_ok = False
        if CNINFO_DB.exists():
            con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
            try:
                rows = con.execute(
                    "SELECT title FROM notices WHERE sec_code = ? AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                    (c6_s, d90, hi_ts),
                ).fetchall()
                titles.extend(str(x[0] or "") for x in rows)
                db_ok = True
            finally:
                con.close()
        if REG_TOX_PQ.exists():
            rt = pq.read_table(
                REG_TOX_PQ,
                columns=["title"],
                filters=[("sec_code", "==", c6_s), ("pub_datetime_cst", ">=", d90), ("pub_datetime_cst", "<=", hi_ts)],
            ).to_pandas()
            if not rt.empty:
                titles.extend(str(x or "") for x in rt["title"].tolist())
            db_ok = True
        if db_ok and titles:
            is_tox = any(is_true_toxic_notice(t) for t in titles)
    except Exception as exc:
        sys.stderr.write(f"[WARN fast_20cm_ranglu] _verify_true_tox_90d_pit failed for {c6_s}@{sd_s}: {type(exc).__name__}: {exc}\n")
    cache[key] = is_tox
    return is_tox


def _append_s44_gates(
    vetos: list[str],
    c6: str,
    r: Any,
    ctx: dict[str, Any],
    *,
    allow_tox: bool,
    apply_ice_veto: bool,
    apply_sw2_veto: bool,
) -> dict[str, Any]:
    """Apply S4.4 PIT A1..A4 + optional U2(L4 ice) + U4b(L1/L4 sw2) vetoes and return S4.4 fields."""
    zdjk_map = ctx.get("zdjk_map") or {}
    reg_map = ctx.get("reg_map") or {}
    abn_map = ctx.get("abn_map") or {}
    ice_info = ctx.get("ice_info") or {}
    sw2_info = ctx.get("sw2_info") or {}

    if c6 in zdjk_map:
        z = zdjk_map[c6]
        vetos.append(f"A1_zdjk({z['start_date']}..{z['end_date']})")
    reg_c = reg_map.get(c6) or {}
    reg_let = int(reg_c.get("reg_letter_10d", int(r.reg_letter_10d or 0)))
    if reg_let > 0:
        vetos.append(f"A2_reg_letter_10d={reg_let}")
    if bool(r.halt_10d) or int(reg_c.get("halt_10d", 0)) > 0:
        vetos.append("停牌核查10日")
    raw_tox = bool(r.tox_90d)
    eff_tox = _verify_true_tox_90d_pit(c6, str(ctx.get("sig_date") or ""), ctx) if (allow_tox and raw_tox) else raw_tox
    if allow_tox and eff_tox:
        vetos.append("毒丸90日")

    abn = abn_map.get(c6) or {}
    if abn.get("veto_a3"):
        vetos.append(f"A3_space10={abn['space_10d100']:.2f}%<=0")
    sp30_val = abn.get("space_30d200")
    if abn.get("veto_a4") or (sp30_val is not None and float(sp30_val) <= eng.A4_SPACE30_VETO_LE_PCT):
        sp30_f = float(sp30_val) if sp30_val is not None else 0.0
        vetos.append(f"A4_space30={sp30_f:.2f}%<=18")
    if apply_ice_veto and ice_info.get("veto_l4_ice3"):
        vetos.append(f"U2_VetoL4_Ice={ice_info['mkt_ice_3d_max']}>=3")

    sw2_nm = str((sw2_info.get("stock_sw2") or {}).get(c6, ""))
    sw2_mx = int((sw2_info.get("stock_sw2_max_stk") or {}).get(c6, 0))
    if apply_sw2_veto and sw2_mx >= 4:
        vetos.append(f"U4b_sw2_max_stk={sw2_mx}>=4({sw2_nm})")

    return {
        "sw2": sw2_nm,
        "sw2_max_stk": sw2_mx,
        "zdjk_active": c6 in zdjk_map,
        "reg_letter_10d": reg_let,
        "space_10d100": abn.get("space_10d100"),
        "space_30d200": abn.get("space_30d200"),
        "min_abn_space": abn.get("min_abn_space"),
        "px_93_limit": abn.get("px_93_limit"),
    }


def score_l4_v11(ctx: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Independent scorer #1: s_20cm_l4_v11 (20cm深水V1.1)."""
    p = {**PARAMS_L4_V11, **(params or {})}
    assert bool(p.get("l4_require_margin_elig", True)) is True, "L4_F061_HARD_LOCK: l4_require_margin_elig must be True"
    cands: list[dict[str, Any]] = []
    if not ctx.get("ok"):
        return {"strategy_id": p["strategy_id"], "name": "20cm深水V1.1", "params": p, "exit_spec": EXIT_SPEC_L4_V11, "n_cands": 0, "n_passed": 0, "n_wide_k1": 0, "candidates": [], "passed": [], "wide_candidates": []}
    cand_df = ctx["cand_df"]
    mkt_amt = float(ctx["prev_mkt_amt_yi"])
    for r in cand_df.itertuples(index=False):
        if not (bool(r.is_zt) and int(r.streak or 0) == 1 and not bool(r.is_yizi)):
            continue
        c6 = str(r.c6)
        qf = _extract_quote_fields(c6, float(r.close or 0.0), ctx)
        op = float(qf["open_ret"])
        vetos: list[str] = []
        if float(r.amt_yi or 0.0) < p["min_prev_amt_yi"]:
            vetos.append("昨成交额<1亿")
        if int(r.listed_days or 0) <= p["min_listed_days"]:
            vetos.append("上市<=10日")
        s44_f = _append_s44_gates(vetos, c6, r, ctx, allow_tox=True, apply_ice_veto=True, apply_sw2_veto=True)
        if ctx["halt_ge16"]:
            vetos.append(f"昨20cm涨停{ctx['prev_mkt20_zt']}>=16熔断")
        if ctx["premarket"]:
            vetos.append("盘前模式待09:25竞价")
        elif not qf["has_live"]:
            vetos.append("缺今日09:25实时开盘价")
        elif qf["is_yizi_open"]:
            vetos.append("09:25一字涨停")
        elif not (p["open_ret_min"] <= op <= p["open_ret_max"]):
            vetos.append(f"今开{op*100:+.2f}%不在[-10%,-3%]")

        # B2 Hard Exclude (RE_TRAD & RE_BIO with full_fc < 15) exclusively on L4
        clean_name = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", str(r.name or "").strip().replace(" ", ""))
        full_fc = float((ctx.get("l4_full_fc_map") or {}).get(c6, 0.0))
        b2_trad = bool(RE_TRAD.search(clean_name))
        b2_biosm = bool(RE_BIO.search(clean_name)) and (full_fc < float(p["b2_bio_min_fund_cnt"]))
        b2_veto = b2_trad or b2_biosm
        if b2_trad:
            vetos.append("B2_传统名称否决")
        if b2_biosm:
            vetos.append(f"B2_生物医药小基金否决(fund_cnt={int(full_fc)}<{int(p['b2_bio_min_fund_cnt'])})")
        ov_down_veto = bool(p.get("l4_csi1000_ma20_skip_overseas")) and bool(ctx.get("csi1000_lt_ma20")) and (c6 in (ctx.get("overseas_chain_set") or ()))
        if ov_down_veto:
            vetos.append("中证1000破20日线_跳过非公募海外链")
        is_margin_elig = bool((ctx.get("l4_margin_elig_map") or {}).get(c6, False))
        if bool(p.get("l4_require_margin_elig", True)) and (not is_margin_elig):
            vetos.append("L4_非两融标的否决")

        r3 = float(ctx["ret3_map"].get(c6, 0.0))
        dist3 = 0.30 - (r3 - float(ctx["idx_r3_sz399107"]))
        rfm = float(r.real_free_mcap_yi) if pd.notna(r.real_free_mcap_yi) else 999.0
        zt60 = float(r.zt_cnt_60d or 0.0)
        sr = float(r.seal_ratio or 0.0)
        inst = float(r.lhb_inst_net_yi or 0.0)
        m10 = float(ctx["prev_mkt10_zt"])
        yz20 = float(ctx["mkt20_yz0925"])
        v11_sc = 70.0
        v11_sc += (-10.0 if op < -0.080 else (4.0 if -0.070 <= op <= -0.030 else 0.0))
        v11_sc += (4.0 if rfm <= 20.0 else 0.0)
        v11_sc += (4.0 if dist3 >= 0.10 else 0.0)
        v11_sc += (5.0 if zt60 >= 2.0 else 0.0)
        f05_sr = calc_l4_f05_sr(sr)
        f08_yz20 = calc_l4_f08_yz20(yz20)
        v11_sc += f05_sr
        v11_sc += (5.0 if inst > 0.0 else 0.0)
        v11_sc += (7.0 if m10 > 70.0 else (4.0 if m10 > 55.0 else 0.0))
        v11_sc += f08_yz20
        v11_sc += (-8.0 if ctx["is_monday"] else 0.0)

        base_sc = 70.0 + p["w_l4_v11"] * (v11_sc - p["thr_v11_dev"]) / p["sd_v11_dev"] * 10.0
        p1_d = p["p1_mult"] * _calc_p1_short_delta(str(r.kpl_plate or ""), ctx, p["w_p1_short"])
        b1_250 = int((ctx.get("l4_b1_map") or {}).get(c6, 0))
        b1_pen = min(float(p["b1_cap"]), float(p["w_b1_soft"]) * float(b1_250))
        sc_uni = round(base_sc + p1_d - b1_pen, 4)
        tie_bps = round(float(r.amt_yi or 0.0) / mkt_amt * 10000.0, 4)
        passed = (len(vetos) == 0) and (sc_uni >= p["thr_uni"])
        # S5.0: all 20 main-portfolio wide_k1 rules retired (Pure Narrow Only)
        sc_wide = sc_uni
        wide_hits = []
        edge = eng.classify_candidate_edge(sc_uni, p["thr_uni"], vetos, wide_hits=wide_hits, max_k=0)
        cands.append({
            "strategy_id": p["strategy_id"], "wire_strategy": WIRE_STRATEGY_20CM,
            "code": c6, "qmt_code": _to_qmt_code(c6), "name": str(r.name or c6),
            "plate": str(r.kpl_plate or ""), "score_uni": sc_uni, "score_uni_wide": sc_wide,
            "thr_uni": float(p["thr_uni"]), "v11_score": round(v11_sc, 2),
            "f05_sr_pen": round(f05_sr, 4), "f08_yz20_pen": round(f08_yz20, 4),
            "b1_250": b1_250, "b1_penalty": round(b1_pen, 4),
            "b2_veto": b2_veto, "b2_trad": b2_trad, "b2_biosm": b2_biosm, "fund_cnt_full": int(full_fc), "overseas_down_veto": ov_down_veto,
            "margin_elig": is_margin_elig, "margin_as_of": str(ctx.get("l4_margin_as_of", "")),
            "tie_amt_bps": tie_bps, "gates_ok": len(vetos) == 0, "passed": passed,
            "wide_hits": wide_hits, "wide_passed_k1": bool(edge["passed_wide_k1"]), "edge": edge,
            "veto_reasons": vetos, **s44_f, **qf, "exit_spec": EXIT_SPEC_L4_V11,
        })
    cands.sort(key=lambda x: (-int(x["passed"]), -int(x["wide_passed_k1"]), -x["score_uni"], -x["tie_amt_bps"]))
    passed_l = [x for x in cands if x["passed"]]
    s5_l4_blocked_rank1 = None
    if passed_l:
        try:
            import s5_regime_engine as _s5_eng
            w0 = passed_l[0]
            s5_r = _s5_eng.apply_s5_l4_rank1(
                str(w0["code"]).zfill(6),
                float(w0["score_uni"]),
                str(ctx["sig_date"]),
                pass_thr=float(p["thr_uni"]),
                kpl_plates_by_code={str(w0["code"]).zfill(6): str(w0.get("plate") or "")},
            )
            w0["s5_eval"] = s5_r
            w0["score_uni_base"] = float(w0["score_uni"])
            w0["score_uni"] = round(float(s5_r["s5_score"]), 4)
            w0["s5_delta_e02"] = float(s5_r["delta_e02"])
            w0["s5_no_promote_blocked"] = bool(s5_r["no_promote_blocked"])
            if not s5_r["s5_passed"]:
                w0["passed"] = False
                w0["veto_reasons"] = list(w0.get("veto_reasons") or []) + [f"S5_L4_E02_NO_PROMOTE({s5_r['reason']})"]
                for x_oth in passed_l[1:]:
                    x_oth["passed"] = False
                    x_oth["veto_reasons"] = list(x_oth.get("veto_reasons") or []) + ["S5_NO_PROMOTE_RANK1_BLOCKED"]
                s5_l4_blocked_rank1 = {"code": w0["code"], "name": w0["name"], "reason": s5_r["reason"], "s5_eval": s5_r}
                passed_l = []
        except Exception as _s5_e:
            sys.stderr.write(f"[ERROR fast_20cm_ranglu] s5_regime_engine s_20cm_l4_v11 hook error (fail-closed): {type(_s5_e).__name__}: {_s5_e}\n")
            for x_blk in passed_l:
                x_blk["passed"] = False
                x_blk["s5_no_promote_blocked"] = True
                x_blk["veto_reasons"] = list(x_blk.get("veto_reasons") or []) + [f"S5_L4_HOOK_ERROR({type(_s5_e).__name__})"]
            s5_l4_blocked_rank1 = {"code": passed_l[0]["code"], "name": passed_l[0]["name"], "reason": f"S5_L4_HOOK_ERROR:{_s5_e}", "s5_eval": None}
            passed_l = []
    wide_l = sorted((x for x in cands if x["wide_passed_k1"]), key=lambda x: (-x["score_uni_wide"], -x["tie_amt_bps"]))
    return {
        "strategy_id": p["strategy_id"], "name": "20cm深水V1.1", "params": p,
        "effective_period": "5年常驻（2021年11月起）",
        "exit_spec": EXIT_SPEC_L4_V11, "n_cands": len(cands), "n_passed": len(passed_l),
        "n_wide_k1": len(wide_l), "candidates": cands, "passed": passed_l, "wide_candidates": wide_l,
        "s5_l4_blocked_rank1": s5_l4_blocked_rank1,
    }


def score_l2_inst(ctx: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Independent scorer #2: s_20cm_l2_inst (20cm早盘真公募)."""
    p = {**PARAMS_L2_INST, **(params or {})}
    cands: list[dict[str, Any]] = []
    if not ctx.get("ok"):
        return {"strategy_id": p["strategy_id"], "name": "20cm早盘真公募", "params": p, "exit_spec": EXIT_SPEC_L2_INST, "n_cands": 0, "n_passed": 0, "n_wide_k1": 0, "candidates": [], "passed": [], "wide_candidates": []}
    cand_df = ctx["cand_df"]
    mkt_amt = float(ctx["prev_mkt_amt_yi"])
    us = ctx["us_state"]
    bear_sev = float(_pwl(us["smh_vs_ma20"], [-0.09, p["us_dd_thr"], 0.0], [1.0, 0.5, 0.0]) * _pwl(us["smh_dd20"], [-0.15, -0.06, -0.02], [1.0, 0.5, 0.0]))
    bear_sev *= (1.0 if us["qqq_vs_ma20"] < 0.005 else 0.5)

    for r in cand_df.itertuples(index=False):
        inst = float(r.lhb_inst_net_yi or 0.0) if pd.notna(r.lhb_inst_net_yi) else 0.0
        if not (bool(r.is_zt) and inst >= p["min_inst_net_yi"]):
            continue
        c6 = str(r.c6)
        plate = str(r.kpl_plate or "")
        qf = _extract_quote_fields(c6, float(r.close or 0.0), ctx)
        op = float(qf["open_ret"])
        vetos: list[str] = []
        if int(r.listed_days or 0) <= p["min_listed_days"]:
            vetos.append("上市<=20日")
        _l2_allow_tox = False
        assert _l2_allow_tox is False, "L2_ALLOW_TOX_HARD_LOCK: L2 must never enable tox_90d veto"
        s44_f = _append_s44_gates(vetos, c6, r, ctx, allow_tox=_l2_allow_tox, apply_ice_veto=False, apply_sw2_veto=False)
        if ctx["premarket"]:
            vetos.append("盘前模式待09:25竞价")
        elif not qf["has_live"]:
            vetos.append("缺今日09:25实时开盘价")
        elif qf["is_yizi_open"]:
            vetos.append("09:25一字涨停")
        att_c = (ctx.get("l2_att_map") or {}).get(c6) or {}
        f_same = float(att_c.get("fund_same_chg", 0.0))
        hn_chg = float(att_c.get("hn_chg_pct", 0.0))
        brok_o90 = int(att_c.get("brok_orgs90", 0.0))
        if f_same >= float(p["c2_fund_same_chg_max"]):
            vetos.append(f"C2同口径公募增{int(f_same)}家>=8老拥挤")

        tm = (ctx.get("thm_map") or {}).get(plate) or {}
        zt60 = float(r.zt_cnt_60d or 0.0)
        m_pct = float(r.mcap_pct_20cm or 0.5)
        w250 = float(ctx["wave250_map"].get(c6, 0.0))
        p_zt_cnt = float(ctx["plate_zt_cnt"].get(plate, 0))
        amt_rk = int(ctx["plate_rk_map"].get((plate, c6), 99))
        zr60 = float(ctx["stk_sol60"].get(c6, 0.0))

        # _buwen_scorer Logics A + B + C + D (U4c: w_us_bear=0.0, L2 A_bear deleted)
        sc_a = 0.0 if float(p["w_us_bear"]) == 0.0 else -float(p["w_us_bear"]) * bear_sev
        k_mon = float(tm.get("kpl_ind_money_confirm_5d") or 0.0)
        k_spb = bool(tm.get("kpl_spiral_break_flag") or False)
        k_msg = float(tm.get("kpl_msg_20d_sum") or 0.0)
        sc_b = (p["w_kpl_money"] * float(_pwl(k_mon, [-0.025, 0.0, 0.015], [-1.0, -0.1, 0.85])) - (2.0 if k_spb else 0.0)) if tm else 0.0
        if k_msg <= 1.0 and op > 0.01:
            sc_b -= p["w_kpl_air"]
        sc_c = 0.0 if float(p["w_micro_pen"]) == 0.0 else -float(p["w_micro_pen"]) * float(_pwl(m_pct, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0]))
        sc_c += float(_pwl(op, [-0.06, p["op_mid"], 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5]))
        rk_wt = calc_l2_rk_wt(amt_rk)
        sc_d = p["w_old_lead"] * (0.6 * float(_pwl(zt60, [0.0, 1.0, 3.0], [0.0, 0.4, 1.0])) + 0.4 * float(_pwl(w250, [0.15, 0.45, 1.00], [0.0, 0.5, 1.0])))
        sc_d += p["w_core_drag"] * float(_pwl(p_zt_cnt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0])) * rk_wt
        sc_d += p["w_inst_lhb"] * float(_pwl(inst, [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0]))
        if float(p["w_zsxq_fund"]) != 0.0:
            sc_d += float(p["w_zsxq_fund"]) * float(_pwl(zr60, [0.0, 3.0, 10.0], [0.0, 0.5, 1.0])) * float(_pwl(m_pct, [0.0, 0.25, 0.60, 0.90], [0.0, 0.5, 1.0, 1.1]))
        score_l2 = sc_a + sc_b + sc_c + sc_d

        base_sc = 70.0 + (score_l2 - p["thr_l2_dev"]) / p["sd_l2_dev"] * 10.0 + p["l2_shift"]
        d_p1 = _calc_p1_short_delta(plate, ctx, p["w_p1_short"])
        cb = (ctx.get("cb_10_by_plate") or {}).get(plate) or {}
        d_p2 = p["w_p2_10to20"] * (
            0.7 * float(_pwl(float(cb.get("t1_10cm_2plus_cnt") or 0.0), [0.0, 1.0, 3.0, 6.0], [-0.6, 0.6, 1.0, 1.2]))
            + 0.3 * float(_pwl(float(cb.get("t1_10cm_seal_mean") or 0.0), [0.0, 0.15, 0.40], [-0.2, 0.5, 1.0]))
        )
        pm4 = float(ctx["pm_ge1_map"].get(c6, 0))
        f4 = float(ctx["q_ge2_map"].get(c6, 0))
        d_p3a = p["w_p3a_fund4y"] * (
            0.7 * float(_pwl(pm4, [0.0, 1.0, 2.0, 5.0, 10.0], [-0.8, -0.3, 0.8, 1.2, 1.4]))
            + 0.3 * float(_pwl(f4, [0.0, 2.0, 6.0, 12.0], [-1.2, 0.0, 0.5, 0.8]))
        ) * float(_pwl(zr60, [0.0, 3.0, 10.0], [0.4, 0.9, 1.2])) * (0.6 + 0.6 * m_pct)

        l2_sl = ctx.get("l2_seesaw_lead") or {}
        d_quad1 = p["w_quad1_bonus"] if bool(l2_sl.get("quad1")) else 0.0
        sw2_c6 = (l2_sl.get("sw2_map") or {}).get(c6, "")
        sec_lead_cnt = (l2_sl.get("sw2_leaders") or {}).get(sw2_c6, -1) if l2_sl.get("ok") else -1
        d_nolead = -p["w_nolead_pen"] if (sec_lead_cnt == 0) else 0.0
        sc_uni = round(base_sc + d_p1 + d_p2 + d_p3a + d_quad1 + d_nolead, 4)
        tie_bps = round(float(r.amt_yi or 0.0) / mkt_amt * 10000.0, 4)
        passed = (len(vetos) == 0) and (sc_uni >= p["thr_uni"])
        c2_yield_pen = 0.0
        if passed and ((hn_chg >= float(p["c2_hn_surge_pct"])) or (brok_o90 >= int(p["c2_brok_orgs90_min"]))):
            sc_uni = round(max(float(p["thr_uni"]) + 0.01, sc_uni - float(p["c2_rank_yield_pen"])), 4)
            c2_yield_pen = -float(p["c2_rank_yield_pen"])
        if (not ctx.get("premarket")) and qf.get("has_live") and str((ctx.get("q_map") or {}).get(c6, {}).get("q_dt", "")) != "MOCK_LIVE":
            if f_same >= float(p["c2_fund_same_chg_max"]) and sc_uni >= float(p["thr_uni"]):
                try:
                    from astock_attention_pit_helper import log_c2_live_audit_event
                    log_c2_live_audit_event(str(ctx.get("buy_date", "")), "s_20cm_l2_inst", "C2_VETO_FUND_SAME", c6, str(r.name or c6), {"fund_same_chg": round(f_same, 1), "sc_uni": sc_uni})
                except Exception as exc:
                    sys.stderr.write(f"[WARN fast_20cm_ranglu] log_c2_live_audit_event(C2_VETO_FUND_SAME) failed: {type(exc).__name__}: {exc}\n")
            elif c2_yield_pen < 0:
                try:
                    from astock_attention_pit_helper import log_c2_live_audit_event
                    log_c2_live_audit_event(str(ctx.get("buy_date", "")), "s_20cm_l2_inst", "C2_YIELD_RANK", c6, str(r.name or c6), {"hn_chg_pct": round(hn_chg, 2), "brok_orgs90": brok_o90, "sc_uni_after": sc_uni})
                except Exception as exc:
                    sys.stderr.write(f"[WARN fast_20cm_ranglu] log_c2_live_audit_event(C2_YIELD_RANK) failed: {type(exc).__name__}: {exc}\n")
        zov = (ctx.get("zsxq_overlay_map") or {}).get(c6) or {}
        l2_tb = 4.0 if (passed and bool(zov.get("l2_tiebreak_hit"))) else 0.0
        # S5.0: all 20 main-portfolio wide_k1 rules retired (Pure Narrow Only)
        wide_hits = []
        edge = eng.classify_candidate_edge(sc_uni, p["thr_uni"], vetos, wide_hits=wide_hits, max_k=0)
        cands.append({
            "strategy_id": p["strategy_id"], "wire_strategy": WIRE_STRATEGY_20CM,
            "code": c6, "qmt_code": _to_qmt_code(c6), "name": str(r.name or c6),
            "plate": plate, "score_uni": sc_uni, "score_uni_wide": sc_uni, "thr_uni": float(p["thr_uni"]),
            "score_l2": round(score_l2, 2), "rk_wt": rk_wt,
            "inst_net_yi": round(inst, 3), "pm4y_q_ge1": int(pm4), "fund4y_q_ge2": int(f4),
            "z_role": str(zov.get("z_role", "NA")), "z_top1_fam": str(zov.get("z_top1_fam", "")),
            "z_w1": float(zov.get("z_w1", 0.0)), "z_w_hot": float(zov.get("z_w_hot", 0.0)),
            "l2_tiebreak_bonus": l2_tb, "l2_quad1_bonus": d_quad1, "l2_nolead_pen": d_nolead,
            "l2_sw2_leaders": int(sec_lead_cnt),
            "fund_same_chg": round(f_same, 1), "hn_chg_pct": round(hn_chg, 2), "brok_orgs90": brok_o90, "c2_yield_pen": c2_yield_pen,
            "tie_amt_bps": tie_bps, "gates_ok": len(vetos) == 0, "passed": passed,
            "wide_hits": wide_hits, "wide_passed_k1": bool(edge["passed_wide_k1"]), "edge": edge,
            "veto_reasons": vetos, **s44_f, **qf, "exit_spec": EXIT_SPEC_L2_INST,
        })
    cands.sort(key=lambda x: (-int(x["passed"]), -int(x["wide_passed_k1"]), -(x["score_uni"] + x["l2_tiebreak_bonus"]), -x["tie_amt_bps"]))
    passed_l = [x for x in cands if x["passed"]]
    wide_l = sorted((x for x in cands if x["wide_passed_k1"]), key=lambda x: (-(x["score_uni"] + x["l2_tiebreak_bonus"]), -x["tie_amt_bps"]))
    return {
        "strategy_id": p["strategy_id"], "name": "20cm早盘真公募", "params": p,
        "exit_spec": EXIT_SPEC_L2_INST, "n_cands": len(cands), "n_passed": len(passed_l),
        "n_wide_k1": len(wide_l), "candidates": cands, "passed": passed_l, "wide_candidates": wide_l,
    }


def score_l1_lowopen(ctx: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Independent scorer #3: s_20cm_l1_lowopen (20cm早盘低开)."""
    p = {**PARAMS_L1_LOWOPEN, **(params or {})}
    cands: list[dict[str, Any]] = []
    if not ctx.get("ok"):
        return {"strategy_id": p["strategy_id"], "name": "20cm早盘低开", "params": p, "exit_spec": EXIT_SPEC_L1_LOWOPEN, "n_cands": 0, "n_passed": 0, "n_wide_k1": 0, "candidates": [], "passed": [], "wide_candidates": []}
    cand_df = ctx["cand_df"]
    mkt_amt = float(ctx["prev_mkt_amt_yi"])
    yz20 = float(ctx["mkt20_yz0925"])
    demine = float(_pwl(yz20, [0.0, 0.5, 1.5], [0.0, -2.0, -16.0]))

    for r in cand_df.itertuples(index=False):
        c6 = str(r.c6)
        plate = str(r.kpl_plate or "")
        cb = (ctx.get("cb_10_by_plate") or {}).get(plate) or {}
        elig_a = (int(r.streak or 0) == 1) and bool(r.is_zt) and (not bool(r.is_yizi))
        if not elig_a:
            continue
        qf = _extract_quote_fields(c6, float(r.close or 0.0), ctx)
        op = float(qf["open_ret"])
        vetos: list[str] = []
        if float(r.amt_yi or 0.0) < p["min_prev_amt_yi"]:
            vetos.append("昨成交额<1亿")
        if int(r.listed_days or 0) <= p["min_listed_days"]:
            vetos.append("上市<=10日")
        s44_f = _append_s44_gates(vetos, c6, r, ctx, allow_tox=True, apply_ice_veto=False, apply_sw2_veto=True)
        if ctx["premarket"]:
            vetos.append("盘前模式待09:25竞价")
        elif not qf["has_live"]:
            vetos.append("缺今日09:25实时开盘价")
        elif qf["is_yizi_open"]:
            vetos.append("09:25一字涨停")
        ov_down_veto = bool(p.get("l1_csi1000_ma20_skip_overseas")) and bool(ctx.get("csi1000_lt_ma20")) and (c6 in (ctx.get("overseas_chain_set") or ()))
        if ov_down_veto:
            vetos.append("中证1000破20日线_跳过非公募海外链")

        sr = float(r.seal_ratio or 0.5)
        zt60 = float(r.zt_cnt_60d or 0.0)
        # S6.2 A5: 清理 L1 永不触发的 elig_b (7项 L1_B_* 死特征) 分支，保留 elig_a 全部逻辑
        score_l1 = (
            float(_pwl(op, [-0.10, -0.06, -0.04, -0.02, 0.0, 0.025, 0.05], [4.0, 9.0, 11.5, 8.5, 5.5, 1.5, -8.0]))
            + float(_pwl(sr, [0.0, 0.05, 0.11, 0.22], [5.0, 4.0, 0.0, -6.0]))
            + float(_pwl(zt60, [1.0, 2.0, 4.0], [-4.0, 4.0, 6.0]))
            + float(_pwl(yz20, [0.0, 0.5, 1.5], [0.0, -1.5, -10.0]))
        )

        tm = (ctx.get("thm_map") or {}).get(plate) or {}
        if tm:
            mon5 = float(tm.get("kpl_ind_money_confirm_5d") or 0.0)
            # S6.0 T9a_SAFE_5F: KPL_spb (-4.0) removed
            score_l1 += float(_pwl(mon5, [-0.03, -0.005, 0.0, 0.008, 0.025], [-5.0, -1.5, 0.0, 3.5, 6.0]))

        base_sc = 70.0 + (score_l1 - p["thr_l1_dev"]) / p["sd_l1_dev"] * 10.0
        d_p1 = _calc_p1_short_delta(plate, ctx, p["w_p1_short"])
        yz09 = float(cb.get("t0_0925_10cm_yizi_cnt") or 0.0)
        d_p2_siph = -p["w_p2_yizi_siph"] * float(_pwl(yz09, [0.0, 1.0, 3.0], [0.0, 0.6, 1.2]))
        dsp60 = (ctx.get("days_since_peak_60d_map") or {}).get(c6, getattr(r, "days_since_peak_60d", None))
        oh3_days60_pen = -4.0 if (dsp60 is not None and pd.notna(dsp60) and float(dsp60) > 20.0) else 0.0
        sc_uni = round(base_sc + d_p1 + d_p2_siph + oh3_days60_pen, 4)
        tie_bps = round(float(r.amt_yi or 0.0) / mkt_amt * 10000.0, 4)
        passed = (len(vetos) == 0) and (sc_uni >= p["thr_uni"])
        # S5.0: all 20 main-portfolio wide_k1 rules retired (Pure Narrow Only)
        wide_hits = []
        edge = eng.classify_candidate_edge(sc_uni, p["thr_uni"], vetos, wide_hits=wide_hits, max_k=0)
        ex_spec = dict(EXIT_SPEC_L1_LOWOPEN)
        if -0.10 <= op <= -0.03:
            ex_spec["SELL_V232_20CM_ENABLED"] = True
        cands.append({
            "strategy_id": p["strategy_id"], "wire_strategy": WIRE_STRATEGY_20CM,
            "code": c6, "qmt_code": _to_qmt_code(c6), "name": str(r.name or c6),
            "plate": plate, "score_uni": sc_uni, "score_uni_wide": sc_uni, "thr_uni": float(p["thr_uni"]),
            "score_l1": round(score_l1, 2), "overseas_down_veto": ov_down_veto,
            "days_since_peak_60d": (int(dsp60) if dsp60 is not None and pd.notna(dsp60) else None),
            "oh3_days60_pen": oh3_days60_pen,
            "tie_amt_bps": tie_bps, "gates_ok": len(vetos) == 0, "passed": passed,
            "wide_hits": wide_hits, "wide_passed_k1": bool(edge["passed_wide_k1"]), "edge": edge,
            "veto_reasons": vetos, **s44_f, **qf, "exit_spec": ex_spec,
        })
    cands.sort(key=lambda x: (-int(x["passed"]), -int(x["wide_passed_k1"]), -x["score_uni"], -x["tie_amt_bps"]))
    passed_l = [x for x in cands if x["passed"]]
    wide_l = sorted((x for x in cands if x["wide_passed_k1"]), key=lambda x: (-x["score_uni_wide"], -x["tie_amt_bps"]))
    return {
        "strategy_id": p["strategy_id"], "name": "20cm早盘低开", "params": p,
        "exit_spec": EXIT_SPEC_L1_LOWOPEN, "n_cands": len(cands), "n_passed": len(passed_l),
        "n_wide_k1": len(wide_l), "candidates": cands, "passed": passed_l, "wide_candidates": wide_l,
    }


def evaluate_20cm_ranglu_today(
    asof_date: str = "",
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    live_quotes: dict[str, dict[str, Any]] | None = None,
    exclude_codes: set[str] | None = None,
) -> dict[str, Any]:
    """Run all 3 independent 20cm morning sub-strategies and select single-slot tail pick."""
    t0 = time.time()
    ctx = _load_ranglu_context(asof_date=asof_date, premarket=premarket, mock_open=mock_open, live_quotes=live_quotes)
    if not ctx.get("ok"):
        return {
            "schema": "s44_20cm_ranglu_v1", "rules_version": "S6.0", "ok": False, "error": ctx.get("error", "context_failed"),
            "triggered": False, "pick": None, "legs": {}, "wide_fallback_k1": [], "wide_pick_k1": None,
            "elapsed_sec": round(time.time() - t0, 3),
        }
    leg_l4 = score_l4_v11(ctx)
    leg_l2 = score_l2_inst(ctx)
    leg_l1 = score_l1_lowopen(ctx)
    excl = exclude_codes or set()

    leg_prio = {"s_20cm_l4_v11": 0, "s_20cm_l2_inst": 1, "s_20cm_l1_lowopen": 2}
    by_code: dict[str, dict[str, Any]] = {}
    for leg in (leg_l4, leg_l2, leg_l1):
        leg_cands = sorted(
            (x for x in leg["passed"] if x["code"] not in excl),
            key=lambda x: (-(x["score_uni"] + float(x.get("l2_tiebreak_bonus", 0.0) or 0.0)), -x["tie_amt_bps"]),
        )
        for item in leg_cands:
            c6 = item["code"]
            if c6 not in by_code:
                by_code[c6] = item
    all_passed = sorted(
        by_code.values(),
        key=lambda x: (leg_prio.get(x["strategy_id"], 9), -(x["score_uni"] + float(x.get("l2_tiebreak_bonus", 0.0) or 0.0)), -x["tie_amt_bps"]),
    )
    pick = all_passed[0] if all_passed else None
    wide_by_code: dict[str, dict[str, Any]] = {}
    for leg in (leg_l4, leg_l2, leg_l1):
        for item in sorted(
            (x for x in (leg.get("wide_candidates") or []) if x["code"] not in excl),
            key=lambda x: (-float(x.get("score_uni_wide", x["score_uni"])), -x["tie_amt_bps"]),
        ):
            c6 = item["code"]
            if c6 not in wide_by_code:
                wide_by_code[c6] = item
    wide_fallback_k1 = sorted(
        wide_by_code.values(),
        key=lambda x: (leg_prio.get(x["strategy_id"], 9), -float(x.get("score_uni_wide", x["score_uni"])), -x["tie_amt_bps"]),
    )
    wide_pick_k1 = wide_fallback_k1[0] if wide_fallback_k1 else None
    ice_info = ctx.get("ice_info") or {}
    sw2_info = ctx.get("sw2_info") or {}
    return {
        "schema": "s44_20cm_ranglu_v1",
        "rules_version": "S6.0",
        "effective_period": "5年常驻（2021年11月起）",
        "ok": True,
        "sig_date": ctx["sig_date"],
        "buy_date": ctx["buy_date"],
        "premarket": bool(premarket),
        "halt_ge16": bool(ctx["halt_ge16"]),
        "prev_mkt20_zt": int(ctx["prev_mkt20_zt"]),
        "prev_mkt10_zt": int(ctx["prev_mkt10_zt"]),
        "mkt20_yz0925": int(ctx["mkt20_yz0925"]),
        "macro_gates": {
            "mkt_ice_3d_max": ice_info.get("mkt_ice_3d_max"),
            "veto_l4_ice3": bool(ice_info.get("veto_l4_ice3")),
            "blocked_sw2_ge4": sw2_info.get("blocked_sw2_ge4") or {},
            "zdjk_cnt": len(ctx.get("zdjk_map") or {}),
        },
        "legs": {
            "s_20cm_l4_v11": leg_l4,
            "s_20cm_l2_inst": leg_l2,
            "s_20cm_l1_lowopen": leg_l1,
        },
        "triggered": bool(pick is not None),
        "pick": pick,
        "all_passed": all_passed,
        "wide_fallback_k1": wide_fallback_k1,
        "wide_pick_k1": wide_pick_k1,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="S4.4 20cm让路三独立早盘子策略实盘扫描")
    ap.add_argument("--dry-run", action="store_true", help="输出完整 JSON 演练结果")
    ap.add_argument("--premarket", action="store_true", help="盘前推演模式")
    ap.add_argument("--asof", type=str, default="", help="指定信号基准日 YYYY-MM-DD")
    ap.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 300287=-0.05")
    ap.add_argument("--json", action="store_true", help="标准输出 JSON")
    args = ap.parse_args()
    mock_map: dict[str, float] = {}
    if args.mock_open:
        for pair in args.mock_open.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[k.strip().zfill(6)] = float(v.strip())
    res = evaluate_20cm_ranglu_today(asof_date=args.asof, premarket=args.premarket, mock_open=(mock_map or None))
    if args.json or args.dry_run:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        mg = res.get("macro_gates") or {}
        print(
            f"[20cm让路 S4.5] sig={res.get('sig_date')} -> buy={res.get('buy_date')} | "
            f"ice3d={mg.get('mkt_ice_3d_max')}(vetoL4={mg.get('veto_l4_ice3')}) | "
            f"elapsed={res.get('elapsed_sec')}s | triggered={res.get('triggered')} | wide_k1={len(res.get('wide_fallback_k1') or [])}"
        )
        leg_short = {"s_20cm_l4_v11": "L4", "s_20cm_l2_inst": "L2", "s_20cm_l1_lowopen": "L1"}
        for sid, lg in (res.get("legs") or {}).items():
            thr_lg = float((lg.get("params") or {}).get("thr_uni", 70.0))
            print(f"  - {leg_short.get(sid, sid)} | {sid} ({lg['name']}): thr={thr_lg:.1f}, cands={lg['n_cands']}, passed={lg['n_passed']}, wide_k1={lg.get('n_wide_k1', 0)}")
            for c in lg.get("candidates") or []:
                ed = c.get("edge") or {}
                tag = "PASS" if c.get("passed") else ("WIDE_K1" if c.get("wide_passed_k1") else "VETO")
                sc_show = float(c.get("score_uni_wide", c["score_uni"])) if c.get("wide_passed_k1") else float(c["score_uni"])
                gap_v = ed.get("gap")
                gap_s = f"gap={gap_v:+.2f}" if gap_v is not None else "gap=N/A"
                vr = ",".join(c.get("veto_reasons") or []) or (f"score<{thr_lg:.1f}" if not c.get("passed") else "OK")
                lbl = ed.get("label", "")
                print(
                    f"      [{tag}] {leg_short.get(sid, sid)} {c['code']} {c['name']} | "
                    f"score={sc_show:.2f}/{thr_lg:.1f}({gap_s}) | {lbl} | "
                    f"sw2={c.get('sw2','')}({c.get('sw2_max_stk',0)}B) | abn={c.get('min_abn_space')} | 主因:{vr}"
                )
        if res.get("pick"):
            pk = res["pick"]
            print(f"  => 窄口径正选 PICK (P421 L4>L2>L1): {pk['strategy_id']} {pk['code']} {pk['name']} score={pk['score_uni']:.2f}")
        wlist = res.get("wide_fallback_k1") or []
        print("  [宽口径兜底 k=1 独立提示区（严禁混入现役窄口径 passed 与 QMT 信号）]")
        if not wlist:
            print("    (无符合 k=1 宽口径兜底的 20cm 候选)")
        else:
            note_s = "当前已有窄口径正选，以下仅作观察不触发" if res.get("triggered") else "窄口径空缺，仅作人工兜底提示（未入QMT信号）"
            print(f"    状态: {note_s}")
            for w in wlist:
                ls = leg_short.get(w["strategy_id"], w["strategy_id"])
                print(
                    f"    * {w['edge']['label']} | {ls} {w['code']} {w['name']} | "
                    f"原分={w['score_uni']:.2f} 宽分={w.get('score_uni_wide', w['score_uni']):.2f}/{w.get('thr_uni', 70.0):.1f} | "
                    f"sw2={w.get('sw2','')}({w.get('sw2_max_stk',0)}B) | abn={w.get('min_abn_space')}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
