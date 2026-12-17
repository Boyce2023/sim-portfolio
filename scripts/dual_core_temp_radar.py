#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
dual_core_temp_radar.py — A股零梯队双核暂态红利只读雷达 CLI V25.0（只读消费 Table 1 + Table 2 + LHB 1日榜）

严格对齐 rd_duli20cm_resonance_deep_dev_20261203 (L5 + L6b + S6.2前20日<30%与高台预警) 与独立五板（S6.2正式放开沪市主板，原称独立五板（深市避函）），零 yfinance、零未来函数、<4.5s 运行：
  - 核 1：独立五板（S6.2沪深放开 · 沪深避函）（游资连板生态）
      沪深分开开关状态、当日 >=5 板候选（次日 <=+5.5% 上限，前5一字<=2天，A1..A4<=18%）、在持跟踪与 95% 严重异动止盈线。
  - 核 2：独立20cm 原子共振 V25.0（L5 + L6b + S6.2前20日<30%）
      Base: 300/301/688/689, 非ST, listed_days>=10, is_zt==1, zdjk_active==0, halt_10d==0, reg_risk_10d==0
      P1: 1日龙虎榜机构净买 >=0.50亿 且 万亿成交归一 inst_1d_mkt1t_norm >= 0.50（剔除纯3日榜陷阱）
      P2: 成交额 amt_yi >= 5.0亿（双创保留）
      P3: Table 2 原子共振 best_sub_brk == 0（忽略 any_brk）且 sc_6pt >= 3
      P3b: S6.2 前20日最大涨幅 prior_20d_runup < 30% 硬拦截；dd20_hl > -15% 标示 ⚠️高台预警(dd20>-15%)（不硬拦）
      P4: 按 rank_score 降序排列
      P5: D1 日内 <= -4% 次日 09:25 早撤（D2_OPEN_EARLY_CUT）；余持至 D4 收盘，封死 20cm 涨停延展骑乘至首个非涨停收盘（<=D8，跌停顺延）
      P6: L6b SymDualEQ 因果开关（近3笔已结算亏>=2且均亏或连亏2笔<-3%转OFF；纸面单笔>+3%或近2笔均值>+1%重启）

用法：
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/dual_core_temp_radar.py [--asof YYYY-MM-DD] [--json]
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import bisect
import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

RADAR_VERSION = "V25.0"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import s44_rules_engine as _s44_eng
S44_IDX_CACHE = SCRIPTS_DIR / "s44_index_klines_cache.json"
BUILDER_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
FEATURE_PARQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
TABLE2_PARQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
TABLE2_BUILDER = SCRIPTS_DIR / "update_mainline_reflexivity_table2.py"
LHB_BUY_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
CB_PIT_PQ = SIM / "data/a_concept_business_pit.parquet"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
SEVERE_HIS = SIM / "data/kpl/severe_his.json"

NEEDED_COLS = [
    "date", "code6", "name", "mkt", "is_st", "listed_days",
    "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
    "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
    "ret_20d", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
    "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
]

CAT_NAMES = {
    "自然人", "中小投资者", "其他自然人", "机构投资者",
    "深股通投资者", "沪股通投资者", "机构", "沪股通", "深股通", "投资者分类",
}
RE_INST = re.compile(r"机构专用")


def _safe_qfq(val: Any) -> float:
    try:
        fv = float(val)
        return fv if (math.isfinite(fv) and fv > 0.0) else 1.0
    except Exception as exc:
        print(f"[WARN dual_core_radar] _safe_qfq({val!r}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1.0


def _safe_round(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
        return round(fv, nd) if math.isfinite(fv) else None
    except Exception as exc:
        print(f"[WARN dual_core_radar] _safe_round({val!r}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _load_indices() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for p_idx in (IDX_CACHE, S44_IDX_CACHE):
        if not p_idx.exists():
            continue
        try:
            with open(p_idx, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            print(f"[WARN dual_core_radar] _load_indices({p_idx}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for k in ("sh000002", "sz399107", "sz399102", "sh000688", "sh000300"):
            v = raw.get(k)
            mp = out.setdefault(k, {})
            if isinstance(v, dict):
                for dt, px in v.items():
                    if px is not None and math.isfinite(float(px)):
                        mp.setdefault(str(dt)[:10], float(px))
            elif isinstance(v, list):
                for row in v:
                    if isinstance(row, (list, tuple)) and len(row) >= 2:
                        px = float(row[2] if len(row) > 2 else row[1])
                        if math.isfinite(px):
                            mp.setdefault(str(row[0])[:10], px)
                    elif isinstance(row, dict) and row.get("date"):
                        px = float(row["close"])
                        if math.isfinite(px):
                            mp.setdefault(str(row["date"])[:10], px)
    return out


def _load_severe_resets(asof_date: str) -> dict[str, list[str]]:
    if not SEVERE_HIS.exists():
        return {}
    try:
        with open(SEVERE_HIS, "r", encoding="utf-8") as f:
            rows = json.load(f).get("rows", [])
    except Exception as exc:
        print(f"[WARN dual_core_radar] _load_severe_resets({SEVERE_HIS}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {}
    resets: dict[str, set[str]] = {}
    for r in rows:
        if len(r) >= 19:
            tag = str(r[2])
            if any(k in tag for k in ("10日100", "30日200", "同向异动", "停牌核查")):
                dt = str(r[18])[:10]
                if "2025-12-01" <= dt <= asof_date:
                    resets.setdefault(str(r[0]).zfill(6), set()).add(dt)
    return {k: sorted(v) for k, v in resets.items()}


def _calc_95_line(
    dates: np.ndarray,
    closes: np.ndarray,
    qfs: np.ndarray,
    end_idx: int,
    idx_m: dict[str, float],
    resets: list[str],
    frozen_idx: int | None = None,
) -> float | None:
    """Calculate 10-day 100% severe-abnormal 95% profit-lock price as of frozen_idx (default end_idx)."""
    f_i = end_idx if frozen_idx is None else frozen_idx
    if f_i < 0 or not idx_m:
        return None
    frz_d = str(dates[f_i])
    cur_d = str(dates[end_idx])
    idx_prev = idx_m.get(frz_d)
    if not idx_prev:
        return None
    floor_d = max(
        [rd for rd in resets if (rd <= cur_d if (frozen_idx is None or frozen_idx == end_idx) else rd < cur_d)],
        default="1900-01-01",
    )
    cur_qf = _safe_qfq(qfs[end_idx])
    hi = f_i + 1
    cands = []
    for j in range(max(0, hi - 10), hi):
        od = str(dates[j])
        if od < floor_d:
            continue
        ib = idx_m.get(od)
        if not ib:
            continue
        oqf = _safe_qfq(qfs[j])
        if not (np.isfinite(closes[j]) and closes[j] > 0):
            continue
        p95 = float(closes[j]) * oqf / cur_qf * (0.95 + idx_prev / ib)
        cands.append(p95)
    if not cands:
        return None
    return math.ceil(min(cands) * 100.0 - 1e-8) / 100.0


def _reg_veto_row(risk10: int, let10: int, halt10: int, zdjk: bool) -> bool:
    return (risk10 >= 2) or (let10 >= 1) or (halt10 >= 1) or bool(zdjk)


def _eval_core1_5board(
    df: pd.DataFrame,
    asof_date: str,
    idx_maps: dict[str, dict[str, float]],
    resets_map: dict[str, list[str]],
) -> dict[str, Any]:
    """Core 1: 独立五板（S6.2沪深放开 · 沪深避函）（游资连板生态）."""
    sub = df[df["mkt"].isin(["SH10", "SZ10"])].copy()
    c5_codes = sub.loc[(sub["date"] >= "2026-01-01") & (sub["streak"] >= 5) & (~sub["is_st"]), "code6"].unique()
    sub = sub[sub["code6"].isin(c5_codes)]
    trades: list[dict[str, Any]] = []
    live_new: list[dict[str, Any]] = []
    live_hold: list[dict[str, Any]] = []
    rejected_candidates: list[dict[str, Any]] = []
    seen_rej: set[tuple[str, str]] = set()

    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates = g["date"].to_numpy()
        names = g["name"].to_numpy()
        mkts = g["mkt"].to_numpy()
        opens = g["open"].to_numpy(dtype=np.float64)
        highs = g["high"].to_numpy(dtype=np.float64)
        closes = g["close"].to_numpy(dtype=np.float64)
        adj_c = g["adj_close"].to_numpy(dtype=np.float64)
        qfs = g["qfq_factor"].to_numpy(dtype=np.float64)
        open_rets = g["open_ret"].to_numpy(dtype=np.float64)
        amts = g["amt_yi"].to_numpy(dtype=np.float64)
        rfms = g["real_free_mcap_yi"].to_numpy(dtype=np.float64)
        is_st_arr = g["is_st"].to_numpy(dtype=bool)
        is_zt = g["is_zt"].to_numpy(dtype=bool)
        is_yizi = g["is_yizi"].to_numpy(dtype=bool)
        is_dt = g["is_dt"].to_numpy(dtype=bool)
        streaks = g["streak"].to_numpy(dtype=np.int32)
        risk10 = g["reg_risk_10d"].to_numpy(dtype=np.int32)
        let10 = g["reg_letter_10d"].to_numpy(dtype=np.int32)
        halt10 = g["halt_10d"].to_numpy(dtype=np.int32)
        zdjk = g["zdjk_active"].to_numpy(dtype=bool)

        ex_short = "SH" if mkts[0] == "SH10" else "SZ"
        idx_m = idx_maps.get("sh000002" if ex_short == "SH" else "sz399107", {})
        r_dates = resets_map.get(c6, [])

        i = 0
        while i < n:
            if str(dates[i]) < "2026-01-01":
                i += 1
                continue
            if streaks[i] == 5 and (not is_st_arr[i]):
                s_lo = max(0, i - 4)
                yizi_in_first5 = int(np.sum(is_yizi[s_lo : i + 1]))
                if yizi_in_first5 >= 3:
                    end_walk = i + 1
                    while end_walk < n and streaks[end_walk] >= 5:
                        end_walk += 1
                    if str(dates[end_walk - 1]) == asof_date or (end_walk < n and str(dates[end_walk]) == asof_date):
                        rk = (c6, str(dates[i]))
                        if rk not in seen_rej:
                            seen_rej.add(rk)
                            rejected_candidates.append({
                                "code": c6,
                                "name": str(names[i]),
                                "mkt": ex_short,
                                "five_board_date": str(dates[i]),
                                "streak_latest": int(streaks[end_walk - 1]),
                                "yizi_in_first5": yizi_in_first5,
                                "reason": "一字板>=3天否决",
                            })
                    i = max(i + 1, end_walk)
                    continue

                j = i + 1
                entry_idx = None
                sig_idx = None
                while j < n:
                    if is_st_arr[j]:
                        break
                    if (not is_yizi[j]) and np.isfinite(open_rets[j]) and (open_rets[j] <= 0.055 + 1e-8) and opens[j] > 0:
                        entry_idx = j
                        sig_idx = j - 1
                        break
                    if is_zt[j]:
                        j += 1
                    else:
                        break
                end_walk = entry_idx if entry_idx is not None else j
                while end_walk < n and streaks[end_walk] >= 5:
                    end_walk += 1

                if entry_idx is not None and sig_idx is not None:
                    e_adj_open = opens[entry_idx] / _safe_qfq(qfs[entry_idx])
                    hit = None
                    for k in range(entry_idx + 1, min(n, entry_idx + 4)):
                        p95 = _calc_95_line(dates, closes, qfs, k, idx_m, r_dates, frozen_idx=k - 1)
                        if p95 is not None and highs[k] >= p95 + 0.01 - 1e-6:
                            fill_raw = max(opens[k], p95 + 0.01)
                            fill_adj = fill_raw / _safe_qfq(qfs[k])
                            hit = (fill_adj, str(dates[k]), f"Day{k - entry_idx + 1}_DEV95")
                            break
                    if hit is None and entry_idx + 3 < n:
                        r4_i = entry_idx + 3
                        if not is_dt[r4_i]:
                            hit = (adj_c[r4_i], str(dates[r4_i]), "Day4_Close")
                        else:
                            for k_def in range(r4_i + 1, n):
                                if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                                    continue
                                dt_px = np.floor(adj_c[k_def - 1] * _safe_qfq(qfs[k_def]) * 0.90 * 100.0 + 0.5) / 100.0
                                is_yz_dt = is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011)
                                if not is_yz_dt:
                                    hit = (opens[k_def] / _safe_qfq(qfs[k_def]), str(dates[k_def]), "dt_defer_open")
                                    break

                    reg_sig = _reg_veto_row(int(risk10[sig_idx]), int(let10[sig_idx]), int(halt10[sig_idx]), bool(zdjk[sig_idx]))
                    reg_flag = int(reg_sig)

                    net030 = _safe_round((hit[0] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if (hit and e_adj_open > 0) else None
                    mtm = _safe_round((adj_c[-1] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if (hit is None and e_adj_open > 0 and np.isfinite(adj_c[-1])) else None
                    trades.append({
                        "code": c6,
                        "name": str(names[sig_idx]),
                        "mkt": ex_short,
                        "signal_date": str(dates[sig_idx]),
                        "entry_date": str(dates[entry_idx]),
                        "entry_open": round(float(opens[entry_idx]), 2),
                        "entry_gap_pct": round(float(open_rets[entry_idx] * 100.0), 2),
                        "exit_date": hit[1] if hit else None,
                        "exit_reason": hit[2] if hit else "Pending",
                        "net030_pct": net030,
                        "mtm_pct": mtm,
                        "reg_any_flag": reg_flag,
                        "hold_day": (n - entry_idx) if hit is None else None,
                    })

                    if hit is None and str(dates[-1]) == asof_date:
                        p95_next = _calc_95_line(dates, closes, qfs, n - 1, idx_m, r_dates, frozen_idx=n - 1)
                        live_hold.append({
                            "code": c6,
                            "name": str(names[-1]),
                            "mkt": ex_short,
                            "streak": int(streaks[-1]),
                            "close": _safe_round(closes[-1], 2) or 0.0,
                            "amt_yi": _safe_round(amts[-1], 2) or 0.0,
                            "entry_date": str(dates[entry_idx]),
                            "hold_day": int(n - entry_idx),
                            "mtm_pct": mtm,
                            "ref_95_line": p95_next,
                            "reg_veto": bool(reg_flag),
                        })

                i = max(i + 1, end_walk)
            else:
                i += 1

        if str(dates[-1]) == asof_date and streaks[-1] >= 5 and (not is_st_arr[-1]):
            cur_strk = int(streaks[-1])
            five_idx = max(0, n - cur_strk + 4)
            one_idx = max(0, five_idx - 4)
            yizi_in_first5 = int(np.sum(is_yizi[one_idx : five_idx + 1]))
            if yizi_in_first5 >= 3:
                rk = (c6, str(dates[five_idx]))
                if rk not in seen_rej:
                    seen_rej.add(rk)
                    rejected_candidates.append({
                        "code": c6,
                        "name": str(names[-1]),
                        "mkt": ex_short,
                        "five_board_date": str(dates[five_idx]),
                        "streak_latest": cur_strk,
                        "yizi_in_first5": yizi_in_first5,
                        "reason": "一字板>=3天否决",
                    })
                continue
            already_held_codes = {x["code"] for x in live_hold}
            if c6 not in already_held_codes:
                already_trig = False
                for jj in range(five_idx + 1, n):
                    if (not is_yizi[jj]) and np.isfinite(open_rets[jj]) and (open_rets[jj] <= 0.055 + 1e-8) and opens[jj] > 0:
                        already_trig = True
                        break
                p95_next = _calc_95_line(dates, closes, qfs, n - 1, idx_m, r_dates, frozen_idx=n - 1)
                reg_v = _reg_veto_row(int(risk10[-1]), int(let10[-1]), int(halt10[-1]), bool(zdjk[-1]))
                if already_trig:
                    live_hold.append({
                        "code": c6,
                        "name": str(names[-1]),
                        "mkt": ex_short,
                        "streak": cur_strk,
                        "yizi_in_first5": yizi_in_first5,
                        "close": _safe_round(closes[-1], 2) or 0.0,
                        "amt_yi": _safe_round(amts[-1], 2) or 0.0,
                        "entry_date": None,
                        "hold_day": None,
                        "mtm_pct": None,
                        "ref_95_line": p95_next,
                        "reg_veto": reg_v,
                    })
                else:
                    live_new.append({
                        "code": c6,
                        "name": str(names[-1]),
                        "mkt": ex_short,
                        "streak": cur_strk,
                        "yizi_in_first5": yizi_in_first5,
                        "close": _safe_round(closes[-1], 2) or 0.0,
                        "cap_open_55": _safe_round(closes[-1] * 1.055, 2) or 0.0,
                        "amt_yi": _safe_round(amts[-1], 2) or 0.0,
                        "real_free_mcap_yi": round(float(rfms[-1]), 2) if np.isfinite(rfms[-1]) else None,
                        "risk10": int(risk10[-1]),
                        "letter10": int(let10[-1]),
                        "halt10": int(halt10[-1]),
                        "zdjk": bool(zdjk[-1]),
                        "reg_veto": reg_v,
                        "ref_95_line": p95_next,
                    })

    tdf = pd.DataFrame(trades)
    settled = (
        tdf[tdf["exit_date"].notna() & (tdf["exit_date"] <= asof_date)]
        .sort_values(["exit_date", "entry_date", "code"], kind="mergesort")
        if not tdf.empty
        else pd.DataFrame()
    )

    try:
        amt_info = _s44_eng.compute_mkt_amt_t1(asof_date)
    except Exception as exc:
        print(f"[ERROR dual_core_radar] compute_mkt_amt_t1({asof_date}) failed (fail-closed, zero subset sum): {type(exc).__name__}: {exc}", file=sys.stderr)
        amt_info = {
            "sig_date": asof_date,
            "mkt_amt_yi": 0.0,
            "mkt_amt_t": 0.0,
            "veto_5ban_amt_lt13t": True,
            "veto_5ban_amt_ge22t": False,
            "veto_5ban_amt_oob": True,
            "duli20cm_amt_ok": False,
            "n_stocks": 0,
            "error": f"{type(exc).__name__}:{exc}",
        }
    eco_202607_on = bool(asof_date >= "2026-07-01")
    amt_lt13t = bool(amt_info.get("veto_5ban_amt_lt13t", float(amt_info.get("mkt_amt_yi", 0.0)) < 13000.0))
    amt_ge22t = bool(amt_info.get("veto_5ban_amt_ge22t", float(amt_info.get("mkt_amt_yi", 0.0)) >= 22000.0))
    amt_ok_5ban = (not amt_lt13t) and (not amt_ge22t)

    abn_c1: dict[str, dict[str, Any]] = {}
    c1_all_codes = sorted({x["code"] for x in (live_new + live_hold) if x.get("code")})
    if c1_all_codes:
        try:
            abn_c1 = _s44_eng.compute_abn_spaces_batch(c1_all_codes, asof_date)
        except Exception as exc:
            print(f"[WARN dual_core_radar] compute_abn_spaces_batch(core1,{asof_date}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            for _c1 in c1_all_codes:
                try:
                    abn_c1[_c1] = _s44_eng.compute_abn_spaces_with_reset(_c1, asof_date)
                except Exception as exc_i:
                    print(f"[WARN dual_core_radar] compute_abn_spaces_with_reset({_c1},{asof_date}) failed: {type(exc_i).__name__}: {exc_i}", file=sys.stderr)

    for x in live_hold:
        ar = abn_c1.get(x["code"], {})
        if ar:
            x["space_10d100"] = ar.get("space_10d100")
            x["space_30d200"] = ar.get("space_30d200")
            x["px_93_limit"] = ar.get("px_93_limit")
            if ar.get("last_reset_10d"):
                g_h = sub[sub["code6"] == x["code"]].sort_values("date").reset_index(drop=True)
                if not g_h.empty:
                    idx_m_h = idx_maps.get("sh000002" if x["mkt"] == "SH" else "sz399107", {})
                    r_mrg = sorted(set(resets_map.get(x["code"], [])) | {ar["last_reset_10d"]})
                    x["ref_95_line"] = _calc_95_line(
                        g_h["date"].to_numpy(), g_h["close"].to_numpy(dtype=np.float64),
                        g_h["qfq_factor"].to_numpy(dtype=np.float64), len(g_h) - 1, idx_m_h, r_mrg, frozen_idx=len(g_h) - 1,
                    )

    def _mkt_switch(mkt_key: str) -> dict[str, Any]:
        if settled.empty:
            return {"on": False, "status": "OFF (历史样本不足)", "recent_3": []}
        sub_m = settled[settled["mkt"] == mkt_key].tail(3)
        if len(sub_m) < 2:
            return {"on": False, "status": "OFF (历史样本不足)", "recent_3": sub_m.to_dict("records")}
        reg_cnt = int(sub_m["reg_any_flag"].sum())
        reg_spike = reg_cnt >= 2
        l2 = sub_m.tail(2)
        loss2 = bool((l2["net030_pct"] < 0).all())
        loss3 = bool(len(sub_m) == 3 and (sub_m["net030_pct"] > 0).sum() <= 1 and sub_m["net030_pct"].mean() < 0)
        reasons = []
        if reg_spike:
            reasons.append(f"近3笔{reg_cnt}笔撞监管风险/函")
        if loss2:
            reasons.append("近2笔连亏")
        if loss3:
            reasons.append("近3笔均值转负")
        if not eco_202607_on:
            reasons.append("2026.07+生态锁未开")
        if amt_lt13t:
            reasons.append(f"T-1成交{amt_info['mkt_amt_yi']:.0f}亿<13000亿拦截(S5下限)")
        elif amt_ge22t:
            reasons.append(f"T-1成交{amt_info['mkt_amt_yi']:.0f}亿>=22000亿拦截(U6上限)")
        if reasons:
            msg = f"OFF ({'+'.join(reasons)})"
            is_on = False
        else:
            wr = float((sub_m["net030_pct"] > 0).mean() * 100.0)
            avg_r = float(sub_m["net030_pct"].mean())
            msg = f"ON (近{len(sub_m)}笔胜率{wr:.0f}%, 均盈{avg_r:+.1f}%, 成交{amt_info['mkt_amt_yi']:.0f}亿∈[1.3T,2.2T))"
            is_on = True
        rec_cols = ["code", "name", "entry_date", "exit_date", "net030_pct", "reg_any_flag"]
        return {"on": is_on, "status": msg, "recent_3": sub_m[rec_cols].to_dict("records")}

    sz_sw = _mkt_switch("SZ")
    sh_sw = _mkt_switch("SH")
    for item in live_new:
        ar = abn_c1.get(item["code"], {})
        sp10 = float(ar.get("space_10d100", 100.0)) if ar else 100.0
        sp30 = float(ar.get("space_30d200", 200.0)) if ar else 200.0
        veto_a14 = bool(item.get("zdjk", False) or int(item.get("letter10", 0) or 0) > 0 or (sp10 <= 0.0) or (sp30 <= 18.0))
        item["space_10d100"] = round(sp10, 2) if ar else None
        item["space_30d200"] = round(sp30, 2) if ar else None
        item["px_93_limit"] = ar.get("px_93_limit") if ar else None
        item["veto_a1_a4"] = veto_a14
        if ar and ar.get("last_reset_10d"):
            g_n = sub[sub["code6"] == item["code"]].sort_values("date").reset_index(drop=True)
            if not g_n.empty:
                idx_m_n = idx_maps.get("sh000002" if item["mkt"] == "SH" else "sz399107", {})
                r_mrg = sorted(set(resets_map.get(item["code"], [])) | {ar["last_reset_10d"]})
                item["ref_95_line"] = _calc_95_line(
                    g_n["date"].to_numpy(), g_n["close"].to_numpy(dtype=np.float64),
                    g_n["qfq_factor"].to_numpy(dtype=np.float64), len(g_n) - 1, idx_m_n, r_mrg, frozen_idx=len(g_n) - 1,
                )
        if veto_a14:
            item["reg_veto"] = True
        sw_on = sz_sw["on"] if item["mkt"] == "SZ" else sh_sw["on"]
        item["mkt_switch"] = sw_on
        item["actionable"] = bool(sw_on and (not item["reg_veto"]))
        try:
            from astock_mac.astock2_resonance import annotate_stock_astock2_track as _a2_trk
            _a2i = _a2_trk(item["code"], asof_date)
            item["astock2_in_l3"] = bool(_a2i.get("in_l3"))
            item["astock2_tracks"] = list(_a2i.get("l3_tracks") or [])
            item["astock2_ai_rank"] = _a2i.get("ai_rank")
            item["astock2_label"] = str(_a2i.get("label") or "")
        except Exception:
            item["astock2_in_l3"] = False
            item["astock2_tracks"] = []
            item["astock2_ai_rank"] = None
            item["astock2_label"] = ""
    live_new.sort(key=lambda x: (-x["streak"], -x["amt_yi"]))
    live_hold.sort(key=lambda x: (-x["streak"], x["code"]))

    return {
        "switches": {"SZ": sz_sw, "SH": sh_sw},
        "mkt_amt_t1": amt_info,
        "eco_202607_on": eco_202607_on,
        "candidates": live_new,
        "holdings": live_hold,
        "rejected_candidates": rejected_candidates,
        "settled_count_2026": int(len(settled)),
    }


def _load_lhb_1d_detail(asof_date: str) -> dict[tuple[str, str], tuple[float, int]]:
    """Read raw LHB buy/sell parquets strictly <= asof_date to extract 1-day inst net and n_inst_neg."""
    cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    flt = (ds.field("TRADE_DATE") >= "2025-12-01") & (ds.field("TRADE_DATE") <= f"{asof_date} 99")
    frames = []
    for pq_p in (LHB_BUY_PQ, LHB_SELL_PQ):
        if pq_p.exists():
            try:
                tbl = ds.dataset(pq_p, format="parquet").scanner(columns=cols, filter=flt).to_table()
                if tbl.num_rows > 0:
                    frames.append(tbl.to_pandas())
            except Exception as exc:
                print(f"[WARN dual_core_radar] _load_lhb_1d_detail({pq_p.name}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    if not frames:
        return {}
    lhb = pd.concat(frames, ignore_index=True)
    del frames
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] <= asof_date].copy()
    if lhb.empty:
        return {}
    lhb["code6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb["dept_name"] = lhb["OPERATEDEPT_NAME"].astype(str).str.strip()
    lhb["exp_str"] = lhb["EXPLANATION"].astype(str)
    lhb = lhb[~lhb["dept_name"].isin(CAT_NAMES) & (~lhb["exp_str"].str.contains("严重异常期间", na=False))].copy()
    if lhb.empty:
        return {}
    lhb["BUY"] = pd.to_numeric(lhb["BUY"], errors="coerce").fillna(0.0)
    lhb["SELL"] = pd.to_numeric(lhb["SELL"], errors="coerce").fillna(0.0)
    lhb["NET"] = pd.to_numeric(lhb["NET"], errors="coerce").fillna(0.0)
    lhb = lhb.drop_duplicates(subset=["date_str", "code6", "TRADE_ID", "dept_name", "BUY", "SELL"]).copy()
    lhb["is_3d"] = lhb["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)
    sub_1d = lhb[~lhb["is_3d"]].copy()
    if sub_1d.empty:
        return {}
    is_inst = sub_1d["dept_name"].str.contains(RE_INST, na=False).to_numpy(dtype=bool)
    net_v = sub_1d["NET"].to_numpy(dtype=np.float64)
    sub_1d["inst_net_yi"] = np.where(is_inst, net_v, 0.0) / 1e8
    sub_1d["inst_neg_cnt"] = (is_inst & (net_v < 0)).astype(np.int32)
    per_tid = sub_1d.groupby(["date_str", "code6", "TRADE_ID"], as_index=False).agg(
        inst_net=("inst_net_yi", "sum"),
        n_inst_neg=("inst_neg_cnt", "sum"),
    )
    best_1d = per_tid.sort_values(
        ["date_str", "code6", "inst_net", "TRADE_ID"],
        ascending=[True, True, False, True],
        kind="mergesort",
    ).groupby(["date_str", "code6"], as_index=False).first()
    return {(r.date_str, r.code6): (float(r.inst_net), int(r.n_inst_neg)) for r in best_1d.itertuples(index=False)}


def _table2_unavailable_fields() -> dict[str, Any]:
    return {
        "resonance_status": "TABLE2_UNAVAILABLE",
        "sw2": None,
        "sw2_t4": None,
        "best_subtheme": None,
        "best_sub_t4": None,
        "dual_t4": None,
        "quadrant": None,
        "best_sub_brk": None,
        "any_brk": None,
        "resonance_gate": "TABLE2_UNAVAILABLE",
        "sub_rk_spread_2d": None,
        "sub_rk_rot_vel": None,
        "sub_ext_zt_amt_share": None,
    }


def _calc_resonance_gate(dual_t4: float, quadrant: str, best_sub_brk: int) -> str:
    if best_sub_brk == 1:
        return "WARN_BREAK"
    if dual_t4 >= 45.0 and best_sub_brk == 0:
        return "PASS_STRONG"
    if quadrant in ("Q1_Resonance", "Q2_StealthFlow") and best_sub_brk == 0:
        return "PASS_Q1Q2"
    return "WARN_WEAK"


def _load_table2_crosswalk_dicts() -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    """Read KPL_TO_SUB, MAINOP_STRICT_TERMS, SW3_TO_SUB via AST from Table 2 builder (SSOT, zero w0_3_scanners import)."""
    tree = ast.parse(TABLE2_BUILDER.read_text(encoding="utf-8"), filename=str(TABLE2_BUILDER))
    want = {"KPL_TO_SUB", "MAINOP_STRICT_TERMS", "SW3_TO_SUB"}
    out: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in want and node.value is not None:
            out[node.target.id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in want:
                    out[tgt.id] = ast.literal_eval(node.value)
    return out["KPL_TO_SUB"], out["MAINOP_STRICT_TERMS"], out["SW3_TO_SUB"]


def _build_sw2014_crosswalk(sw_df: pd.DataFrame) -> dict[str, str]:
    sw21 = sw_df[sw_df["is_sw2021"]]
    sw14 = sw_df[~sw_df["is_sw2021"]]
    if sw21.empty or sw14.empty:
        return {}
    sw21_top = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14_top = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m = sw14_top.merge(sw21_top, on="code", how="inner")
    if m.empty:
        return {}
    cw = m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt").sort_values(
        ["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort"
    ).drop_duplicates("industry_code", keep="first")
    return dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))


def _compute_pit_stock_themes_multi(
    pairs: list[tuple[str, str]],
    cal: list[str],
) -> dict[tuple[str, str], tuple[str, set[str]]]:
    """Single-pass strictly PIT (<= eff_dt) theme lookup for multiple (eff_dt, code6) pairs."""
    if not pairs or not cal:
        return {}
    if str(BUILDER_DIR) not in sys.path:
        sys.path.insert(0, str(BUILDER_DIR))
    import w0_3_theme_dictionary as td  # noqa: E402

    kpl_to_sub, mainop_terms, sw3_to_sub = _load_table2_crosswalk_dicts()
    tset = {str(c).zfill(6) for _, c in pairs if str(c).strip()}
    if not tset:
        return {}
    max_eff = max(dt for dt, _ in pairs)
    min_eff = min(dt for dt, _ in pairs)
    ti_min = max(0, bisect.bisect_right(cal, min_eff) - 1)
    T_full = len(cal)

    # 1. SW2 & SW3 intervals
    sw_intervals: dict[str, list[tuple[int, int, str]]] = {c: [] for c in tset}
    sw3_intervals: dict[str, list[tuple[int, int, list[str]]]] = {c: [] for c in tset}
    if SW_PIT_PQ.exists():
        sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "start_date", "is_sw2021", "sw2", "sw3", "industry_code"])
        sw_cut = sw[sw["start_date"].astype(str).str[:10] <= max_eff].copy()
        xwalk = _build_sw2014_crosswalk(sw_cut)
        sw_cut["sw2_res"] = sw_cut["sw2"].fillna(sw_cut["industry_code"].map(xwalk))
        sw_cut["c6"] = sw_cut["code"].astype(str).str.zfill(6)
        sw_sub = sw_cut[sw_cut["c6"].isin(tset) & sw_cut["sw2_res"].notna()].sort_values(
            ["c6", "start_date", "sw2_res"], kind="mergesort"
        )
        tmp_sw: dict[str, list[tuple[int, str]]] = {}
        tmp_sw3: dict[str, list[tuple[int, str]]] = {}
        for r in sw_sub.itertuples(index=False):
            sd_s = str(r.start_date)[:10]
            tmp_sw.setdefault(r.c6, []).append((bisect.bisect_left(cal, sd_s), str(r.sw2_res)))
            if pd.notna(r.sw3) and str(r.sw3) in sw3_to_sub:
                tmp_sw3.setdefault(r.c6, []).append((bisect.bisect_left(cal, sd_s), str(r.sw3)))
        for c6, lst in tmp_sw.items():
            lst.sort(key=lambda x: x[0])
            sw_intervals[c6] = [(lst[k][0], lst[k + 1][0] if k + 1 < len(lst) else T_full, lst[k][1]) for k in range(len(lst))]
        for c6, lst in tmp_sw3.items():
            lst.sort(key=lambda x: x[0])
            sw3_intervals[c6] = [(lst[k][0], lst[k + 1][0] if k + 1 < len(lst) else T_full, sw3_to_sub.get(lst[k][1], [])) for k in range(len(lst))]

    # 2. MAINOP_PRODUCT_PIT + KPL_CONCEPT_FIRST_ADD_PIT
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_to_idx = {tid: i for i, tid in enumerate(sub_ids)}
    mainop_rx = {
        sub_to_idx[tid]: re.compile("|".join(td._w(t) for t in terms))
        for tid, terms in mainop_terms.items()
    }
    cb_mp_intervals: dict[str, list[tuple[int, int, int]]] = {c: [] for c in tset}
    cb_kpl_events: dict[str, list[tuple[int, int, set[str]]]] = {c: [] for c in tset}
    if CB_PIT_PQ.exists():
        cb = ds.dataset(CB_PIT_PQ).scanner(
            columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct"],
            filter=ds.field("code").isin(sorted(tset)) & (ds.field("pit_avail_date") <= max_eff),
        ).to_table().to_pandas()
        if not cb.empty:
            cb["c6"] = cb["code"].astype(str).str.zfill(6)
            cb_mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].sort_values(
                ["c6", "pit_avail_date", "report_date"], kind="mergesort"
            )
            for c6, grp in cb_mp.groupby("c6", sort=False):
                evs: list[tuple[int, int]] = []
                for (pav, _rdt), rg in grp.groupby(["pit_avail_date", "report_date"], sort=True):
                    ti_p = bisect.bisect_left(cal, str(pav)[:10])
                    if ti_p >= T_full:
                        continue
                    rg_use = rg[rg["revenue_pct"].isna() | (rg["revenue_pct"] >= 0.12)]
                    if rg_use.empty:
                        rg_use = rg.head(2)
                    mv = 0
                    for it in rg_use["item_name"].astype(str):
                        for si, rx in mainop_rx.items():
                            if rx.search(it):
                                mv |= (1 << si)
                    evs.append((ti_p, mv))
                for k_i, (ti_p, mv) in enumerate(evs):
                    ti_e = evs[k_i + 1][0] if k_i + 1 < len(evs) else T_full
                    if mv:
                        cb_mp_intervals[c6].append((ti_p, ti_e, mv))
            for r in cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].itertuples(index=False):
                ti_s = bisect.bisect_left(cal, str(r.pit_avail_date)[:10])
                tids: set[str] = set()
                for part in re.split(r"[+、,，()（）]", str(r.item_name or "")):
                    tids.update(kpl_to_sub.get(part.strip(), []))
                if tids:
                    cb_kpl_events[r.c6].append((ti_s, ti_s + 500, tids))

    # 3. KPL_JSONL rolling 180 trading days
    kpl_min_dt = cal[max(0, ti_min - 179)]
    kpl_events: dict[str, list[tuple[int, int, set[str]]]] = {c: [] for c in tset}
    if KPL_JSONL.exists():
        with open(KPL_JSONL, encoding="utf-8") as fk:
            for line in fk:
                if not line.strip():
                    continue
                d = json.loads(line)
                dt_s = str(d.get("date", ""))[:10]
                if dt_s < kpl_min_dt or dt_s > max_eff:
                    continue
                ti_k = bisect.bisect_left(cal, dt_s)
                for p in d.get("plates", []):
                    tids = kpl_to_sub.get(str(p.get("plate", "")).strip(), [])
                    for st in p.get("stocks", []):
                        c6 = str(st[0]).zfill(6)
                        if c6 not in tset:
                            continue
                        s_tids = set(tids)
                        if len(st) > 2 and st[2]:
                            s_tids.update(kpl_to_sub.get(str(st[2]).strip(), []))
                        if s_tids:
                            kpl_events[c6].append((ti_k, ti_k + 180, s_tids))

    # 4. ZT_DB rolling 120 trading days (SQLite ?mode=ro)
    zt_min_dt = cal[max(0, ti_min - 119)]
    zt_events: dict[str, list[tuple[int, int, set[str]]]] = {c: [] for c in tset}
    if ZT_DB.exists():
        zrows = []
        conn_z = None
        try:
            conn_z = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
            ph = ",".join("?" * len(tset))
            zrows = conn_z.execute(
                f"SELECT trade_date, sec_code, plate_name, reason_desc FROM zt_micro_tape "
                f"WHERE trade_date >= ? AND trade_date <= ? AND sec_code IN ({ph})",
                [zt_min_dt, max_eff] + sorted(tset),
            ).fetchall()
        except sqlite3.Error as exc:
            print(f"[WARN dual_core_radar] ZT_DB query failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            zrows = []
        finally:
            if conn_z is not None:
                try:
                    conn_z.close()
                except Exception as exc_c:
                    print(f"[WARN dual_core_radar] ZT_DB close failed: {type(exc_c).__name__}: {exc_c}", file=sys.stderr)
        for dt_s, sc, pl, rs in zrows:
            c6 = str(sc).zfill(6)
            ti_z = bisect.bisect_left(cal, str(dt_s)[:10])
            raw_txt = f"{pl or ''}+{str(rs or '').split('；')[0]}"
            s_tids = set()
            for part in re.split(r"[+、,，；;()（）]", raw_txt):
                s_tids.update(kpl_to_sub.get(part.strip(), []))
            if s_tids:
                zt_events[c6].append((ti_z, ti_z + 120, s_tids))

    out: dict[tuple[str, str], tuple[str, set[str]]] = {}
    for dt_s, raw_c in pairs:
        c6 = str(raw_c).zfill(6)
        ti_eff = bisect.bisect_right(cal, dt_s) - 1
        if ti_eff < 0:
            out[(dt_s, c6)] = ("", set())
            continue
        sw2_nm = ""
        for a, b, nm in sw_intervals.get(c6, []):
            if a <= ti_eff < b:
                sw2_nm = nm
        subs_set: set[str] = set()
        for a, b, tids in sw3_intervals.get(c6, []):
            if a <= ti_eff < b:
                subs_set.update(tids)
        for a, b, mv in cb_mp_intervals.get(c6, []):
            if a <= ti_eff < b:
                for si in range(len(sub_ids)):
                    if (mv >> si) & 1:
                        subs_set.add(sub_ids[si])
        for a, b, tids in cb_kpl_events.get(c6, []):
            if a <= ti_eff < b:
                subs_set.update(tids)
        for a, b, tids in kpl_events.get(c6, []):
            if a <= ti_eff < b:
                subs_set.update(tids)
        for a, b, tids in zt_events.get(c6, []):
            if a <= ti_eff < b:
                subs_set.update(tids)
        out[(dt_s, c6)] = (sw2_nm, subs_set)
    return out


def _load_table2_bundle(
    actual_asof: str,
    idx_maps: dict[str, dict[str, float]],
    table2_path: Path | str | None = TABLE2_PARQ,
) -> tuple[str | None, str, str, pd.DataFrame | None, list[str]]:
    t2p = Path(table2_path) if table2_path else None
    if t2p is None or (not t2p.exists()):
        return None, "TABLE2_UNAVAILABLE", "missing_parquet", None, []
    try:
        cols_t2 = [
            "trade_date", "theme_layer", "theme_id", "theme_name",
            "score_track4_reflex", "score_track2_money", "quadrant", "F_spiral_break_alert",
            "rk_spread_2d", "rk_rot_vel", "ext_zt_amt_share",
        ]
        df_t2 = pq.read_table(t2p, columns=cols_t2, filters=[("trade_date", "<=", actual_asof)]).to_pandas()
        if df_t2.empty:
            return None, "TABLE2_UNAVAILABLE", "empty_up_to_asof", None, []
        df_t2["trade_date"] = df_t2["trade_date"].astype(str).str[:10]
        t2_dates = sorted(df_t2["trade_date"].unique().tolist())
        t2_asof = t2_dates[-1]
        if len(t2_dates) >= 500:
            cal = t2_dates
        else:
            cal = sorted(d for d in (set(idx_maps.get("sh000300", {}).keys()) | set(t2_dates)) if d <= actual_asof)
        if t2_asof != actual_asof:
            return t2_asof, "TABLE2_UNAVAILABLE", f"stale(table2_asof={t2_asof} != table1_asof={actual_asof})", df_t2, cal
        return t2_asof, "OK", "fresh", df_t2, cal
    except Exception as exc:
        return None, "TABLE2_UNAVAILABLE", f"error:{type(exc).__name__}:{exc}", None, []


def _resolve_table2_features(
    pairs: list[tuple[str, str]],
    df_t2: pd.DataFrame | None,
    cal: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Compute exact PIT Table 2 resonance + atomic Dim A/C fields for all (date, code6) pairs."""
    if not pairs or df_t2 is None or df_t2.empty:
        return {p: _table2_unavailable_fields() for p in pairs}

    avail_dts = set(df_t2["trade_date"].unique())
    valid_pairs = [(dt, c6) for dt, c6 in set(pairs) if dt in avail_dts]
    if not valid_pairs:
        return {p: _table2_unavailable_fields() for p in pairs}

    try:
        themes_map = _compute_pit_stock_themes_multi(valid_pairs, cal)
    except Exception as exc:
        print(f"[WARN dual_core_radar] _compute_pit_stock_themes_multi failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {p: _table2_unavailable_fields() for p in pairs}
    need_dts = {dt for dt, _ in valid_pairs}
    df_sub_d = df_t2[df_t2["trade_date"].isin(need_dts)]
    sub_lu = {
        (r.trade_date, r.theme_id): r
        for r in df_sub_d[df_sub_d["theme_layer"] == "SUB_THEME"].itertuples(index=False)
    }
    sw2_lu = {
        (r.trade_date, r.theme_id): r
        for r in df_sub_d[df_sub_d["theme_layer"] == "SW2"].itertuples(index=False)
    }

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for p in pairs:
        dt, c6 = p[0], str(p[1]).zfill(6)
        if dt not in avail_dts:
            out[(dt, c6)] = _table2_unavailable_fields()
            continue
        sw2_nm, sub_set = themes_map.get((dt, c6), ("", set()))
        sw_r = sw2_lu.get((dt, sw2_nm))
        sw_t4 = float(sw_r.score_track4_reflex) if sw_r is not None else 50.0
        sw_brk = int(sw_r.F_spiral_break_alert) if sw_r is not None else 0

        sub_recs = [sub_lu[(dt, tid)] for tid in sub_set if (dt, tid) in sub_lu]
        if sub_recs:
            best_sr = max(
                sub_recs,
                key=lambda x: (float(x.score_track4_reflex), float(x.score_track2_money), str(x.theme_id)),
            )
            dual_t4 = round(0.65 * float(best_sr.score_track4_reflex) + 0.35 * sw_t4, 2)
            bs_name = str(best_sr.theme_name)
            bs_t4 = round(float(best_sr.score_track4_reflex), 2)
            best_sub_brk = int(best_sr.F_spiral_break_alert)
            any_brk = int(any(int(x.F_spiral_break_alert) == 1 for x in sub_recs) or sw_brk == 1)
            quadrant = str(best_sr.quadrant)
        else:
            best_sr = sw_r
            dual_t4 = round(sw_t4, 2)
            bs_name = sw2_nm or "UNKNOWN"
            bs_t4 = round(sw_t4, 2)
            best_sub_brk = sw_brk
            any_brk = sw_brk
            quadrant = str(sw_r.quadrant) if sw_r is not None else "Q0_Neutral"

        sp2d = float(best_sr.rk_spread_2d) if (best_sr is not None and pd.notna(best_sr.rk_spread_2d)) else 0.5
        rvel = float(best_sr.rk_rot_vel) if (best_sr is not None and pd.notna(best_sr.rk_rot_vel)) else 0.5
        ext_s = float(best_sr.ext_zt_amt_share) if (best_sr is not None and pd.notna(best_sr.ext_zt_amt_share)) else 0.05
        out[(dt, c6)] = {
            "resonance_status": "OK",
            "sw2": sw2_nm,
            "sw2_t4": round(sw_t4, 2),
            "best_subtheme": bs_name,
            "best_sub_t4": bs_t4,
            "dual_t4": dual_t4,
            "quadrant": quadrant,
            "best_sub_brk": best_sub_brk,
            "any_brk": any_brk,
            "resonance_gate": _calc_resonance_gate(dual_t4, quadrant, best_sub_brk),
            "sub_rk_spread_2d": round(sp2d, 4),
            "sub_rk_rot_vel": round(rvel, 4),
            "sub_ext_zt_amt_share": round(ext_s, 5),
        }
    return out


def _calc_sc6_and_rank(
    inst_1d_norm: float | None,
    n_inst_neg: int | None,
    ret_20d: float | None,
    t2f: dict[str, Any],
) -> tuple[int, str, float]:
    """Exact 6-point integer scorecard & continuous tie-breaker rank_score from L5."""
    b1 = 1 if (inst_1d_norm is not None and np.isfinite(inst_1d_norm) and inst_1d_norm >= 0.70) else 0
    b2 = 1 if (n_inst_neg is not None and n_inst_neg == 0) else 0
    b3 = 1 if (ret_20d is not None and np.isfinite(ret_20d) and ret_20d <= 0.50) else 0
    sp = t2f.get("sub_rk_spread_2d")
    rv = t2f.get("sub_rk_rot_vel")
    ex = t2f.get("sub_ext_zt_amt_share")
    dt4 = t2f.get("dual_t4")
    brk = t2f.get("best_sub_brk")
    b4 = 1 if (sp is not None and sp >= 0.50) else 0
    b5 = 1 if (rv is not None and ex is not None and rv >= 0.50 and ex <= 0.08) else 0
    b6 = 1 if (dt4 is not None and brk is not None and dt4 >= 50.0 and brk == 0) else 0
    sc_6pt = b1 + b2 + b3 + b4 + b5 + b6
    detail = f"{b1}{b2}{b3}{b4}{b5}{b6}"
    norm_clip = min(max(float(inst_1d_norm) if (inst_1d_norm is not None and np.isfinite(inst_1d_norm)) else 0.5, 0.0), 3.0)
    rank_score = round(
        sc_6pt * 10.0
        + (float(sp) if sp is not None else 0.5) * 4.0
        + (float(rv) if rv is not None else 0.5) * 3.0
        - (float(ex) if ex is not None else 0.05) * 20.0
        + norm_clip * 1.5,
        4,
    )
    return sc_6pt, detail, rank_score


def _calc_prior_20d_runup_and_dd20_hl(
    dates: np.ndarray,
    adj_c: np.ndarray,
    highs: np.ndarray,
    qfs: np.ndarray,
    streaks: np.ndarray,
    idx: int,
) -> tuple[str, float, float | None]:
    """Strictly causal wave_start locator, prior-20d max runup, and dd20_hl ending at ws_date (day before ZT wave)."""
    sk_raw = streaks[idx]
    sk_i = max(1, int(sk_raw)) if np.isfinite(sk_raw) else 1
    ws = max(0, idx - sk_i)
    ws_date = str(dates[ws])

    lo_c = max(0, ws - 20)
    ac_win = adj_c[lo_c : ws + 1]
    best_r = 0.0
    if len(ac_win) >= 2:
        min_v = float(ac_win[0]) if np.isfinite(ac_win[0]) else 0.0
        for j in range(1, len(ac_win)):
            hi_v = float(ac_win[j]) if np.isfinite(ac_win[j]) else 0.0
            if min_v > 0.0 and hi_v > 0.0:
                r = hi_v / min_v - 1.0
                if r > best_r:
                    best_r = r
            if hi_v > 0.0 and (min_v <= 0.0 or hi_v < min_v):
                min_v = hi_v

    lo_b = max(0, ws - 19)
    dd20_hl: float | None = None
    ws_ac = float(adj_c[ws]) if np.isfinite(adj_c[ws]) else 0.0
    if ws_ac > 0.0:
        max_ah = 0.0
        for k in range(lo_b, ws + 1):
            hk = float(highs[k]) if np.isfinite(highs[k]) else 0.0
            if hk > 0.0:
                qf_v = float(qfs[k])
                qk = qf_v if (math.isfinite(qf_v) and qf_v > 0.0) else 1.0
                ah_k = hk / qk
                if ah_k > max_ah:
                    max_ah = ah_k
        if max_ah > 0.0:
            dd20_hl = ws_ac / max_ah - 1.0
    return ws_date, float(best_r), dd20_hl


def _eval_core2_20cm_l5(
    df: pd.DataFrame,
    asof_date: str,
    lhb_1d_map: dict[tuple[str, str], tuple[float, int]],
    df_t2: pd.DataFrame | None,
    t2_cal: list[str],
    res_status: str,
) -> dict[str, Any]:
    """
    Core 2: 独立20cm 原子共振 V25.0 (L5 + L6b SymDualEQ + S6.2 prior_20d_runup<30% & dd20>-15% warn).
    100% aligned with rd_duli20cm_resonance_deep_dev_20261203 & rd_prior_surge_all_strategies_20261217.
    """
    mkt_amt_map = df.groupby("date", sort=False)["amt_yi"].sum().to_dict()
    all_dates = sorted(df["date"].unique().tolist())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    is_20 = df["code6"].astype(str).str[:3].isin(["300", "301", "688", "689"])
    sub = df[is_20 & (~df["is_st"])].copy()
    c20_codes = sub.loc[(sub["date"] >= "2026-01-01") & (sub["is_zt"]) & (sub["listed_days"] >= 10), "code6"].unique()
    sub = sub[sub["code6"].isin(c20_codes)]

    # Pass 1: Identify all 2026 P1+P2 historical candidates (sd < asof_date) AND all asof_date inst>0 ZT items
    hist_candidates: list[dict[str, Any]] = []
    asof_watch_raw: list[dict[str, Any]] = []
    pair_set: set[tuple[str, str]] = set()
    by_code: dict[str, dict[str, Any]] = {}

    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates = g["date"].to_numpy()
        names = g["name"].to_numpy()
        opens = g["open"].to_numpy(dtype=np.float64)
        highs = g["high"].to_numpy(dtype=np.float64)
        closes = g["close"].to_numpy(dtype=np.float64)
        adj_c = g["adj_close"].to_numpy(dtype=np.float64)
        qfs = g["qfq_factor"].to_numpy(dtype=np.float64)
        rets = g["ret"].to_numpy(dtype=np.float64)
        open_rets = g["open_ret"].to_numpy(dtype=np.float64)
        amts = g["amt_yi"].to_numpy(dtype=np.float64)
        rfms = g["real_free_mcap_yi"].to_numpy(dtype=np.float64)
        ret20s = g["ret_20d"].to_numpy(dtype=np.float64)
        ldays = g["listed_days"].to_numpy(dtype=np.int32)
        streaks = g["streak"].fillna(1).to_numpy(dtype=np.int32) if "streak" in g.columns else np.ones(n, dtype=np.int32)
        is_zt = g["is_zt"].to_numpy(dtype=bool)
        is_yizi = g["is_yizi"].to_numpy(dtype=bool)
        is_dt = g["is_dt"].to_numpy(dtype=bool)
        inst_all_arr = pd.Series(g["lhb_inst_net_yi"]).fillna(0.0).to_numpy(dtype=np.float64)
        inst_1d_t1_arr = g["lhb_inst_net_1d_yi"].to_numpy(dtype=np.float64)
        risk10 = g["reg_risk_10d"].to_numpy(dtype=np.int32)
        let10 = g["reg_letter_10d"].to_numpy(dtype=np.int32)
        halt10 = g["halt_10d"].to_numpy(dtype=np.int32)
        zdjk = g["zdjk_active"].to_numpy(dtype=bool)

        by_code[c6] = {
            "dates": dates, "opens": opens, "highs": highs, "closes": closes,
            "adj_c": adj_c, "qfs": qfs, "is_zt": is_zt, "is_dt": is_dt,
        }

        for i in range(n):
            sd = str(dates[i])
            if sd < "2026-01-01":
                continue
            if ldays[i] < 10 or (not is_zt[i]):
                continue
            mkt_a = float(mkt_amt_map.get(sd, 10000.0) or 10000.0)
            lhb_det = lhb_1d_map.get((sd, c6))
            if lhb_det is not None:
                i1d: float | None = float(lhb_det[0])
                n_neg: int | None = int(lhb_det[1])
            elif np.isfinite(inst_1d_t1_arr[i]):
                i1d = float(inst_1d_t1_arr[i])
                n_neg = None
            else:
                i1d = None
                n_neg = None
            i_all = float(inst_all_arr[i])
            norm_1d = (i1d / (mkt_a / 10000.0)) if (i1d is not None and mkt_a > 0) else None
            base_ok = (not bool(zdjk[i])) and (int(let10[i]) == 0) and (int(halt10[i]) == 0) and (int(risk10[i]) == 0)
            p1_ok = (i1d is not None) and (i1d >= 0.50) and (norm_1d is not None) and (norm_1d >= 0.50)
            p2_ok = float(amts[i]) >= 5.0

            if sd < asof_date:
                if i + 1 >= n:
                    continue
                ei = i + 1
                ed = str(dates[ei])
                if (date_pos[ed] - date_pos[sd]) != 1:
                    continue
                if (not np.isfinite(opens[ei])) or opens[ei] <= 0 or (not np.isfinite(adj_c[ei])) or is_yizi[ei]:
                    continue
                if not (base_ok and p1_ok and p2_ok):
                    continue
                ws_date, runup_20d_pre, dd20_hl_val = _calc_prior_20d_runup_and_dd20_hl(
                    dates, adj_c, highs, qfs, streaks, i
                )
                high_plat_warn = bool(dd20_hl_val is not None and math.isfinite(dd20_hl_val) and dd20_hl_val > -0.15)
                pair_set.add((sd, c6))
                hist_candidates.append({
                    "code": c6, "name": str(names[i]), "sig_date": sd, "entry_date": ed,
                    "i": i, "ei": ei, "n": n,
                    "entry_open_pct": round(float(open_rets[ei] * 100.0), 2),
                    "amt_yi": round(float(amts[i]), 2),
                    "mkt_total_amt_yi": round(mkt_a, 2),
                    "lhb_inst_net_yi": round(i_all, 4),
                    "lhb_inst_net_1d_yi": round(float(i1d), 4) if i1d is not None else None,
                    "inst_1d_mkt1t_norm": round(float(norm_1d), 4) if norm_1d is not None else None,
                    "n_inst_neg": n_neg,
                    "ret_20d": round(float(ret20s[i]), 4) if np.isfinite(ret20s[i]) else None,
                    "ws_date": ws_date,
                    "prior_20d_runup": round(float(runup_20d_pre), 4),
                    "runup_20d_pre": round(float(runup_20d_pre), 4),
                    "_prior_20d_runup_raw": float(runup_20d_pre),
                    "dd20_hl": round(float(dd20_hl_val), 4) if dd20_hl_val is not None else None,
                    "high_platform_warn": high_plat_warn,
                    "soft_warn": "⚠️高台预警(dd20>-15%)" if high_plat_warn else None,
                })
            elif sd == asof_date:
                if (i_all > 0.0) or (i1d is not None and i1d > 0.0):
                    ws_date, runup_20d_pre, dd20_hl_val = _calc_prior_20d_runup_and_dd20_hl(
                        dates, adj_c, highs, qfs, streaks, i
                    )
                    high_plat_warn = bool(dd20_hl_val is not None and math.isfinite(dd20_hl_val) and dd20_hl_val > -0.15)
                    pair_set.add((sd, c6))
                    asof_watch_raw.append({
                        "code": c6, "name": str(names[i]), "sig_date": sd,
                        "close": _safe_round(closes[i], 2) or 0.0,
                        "ret_pct": _safe_round(rets[i] * 100.0, 2) if np.isfinite(rets[i]) else 0.0,
                        "amt_yi": _safe_round(amts[i], 2) or 0.0,
                        "mkt_total_amt_yi": _safe_round(mkt_a, 2) or 0.0,
                        "real_free_mcap_yi": round(float(rfms[i]), 2) if np.isfinite(rfms[i]) else None,
                        "lhb_inst_net_yi": round(i_all, 4),
                        "lhb_inst_net_1d_yi": round(float(i1d), 4) if i1d is not None else None,
                        "inst_1d_mkt1t_norm": round(float(norm_1d), 4) if norm_1d is not None else None,
                        "n_inst_neg": n_neg,
                        "ret_20d": round(float(ret20s[i]), 4) if np.isfinite(ret20s[i]) else None,
                        "ws_date": ws_date,
                        "prior_20d_runup": round(float(runup_20d_pre), 4),
                        "runup_20d_pre": round(float(runup_20d_pre), 4),
                        "_prior_20d_runup_raw": float(runup_20d_pre),
                        "dd20_hl": round(float(dd20_hl_val), 4) if dd20_hl_val is not None else None,
                        "high_platform_warn": high_plat_warn,
                        "soft_warn": "⚠️高台预警(dd20>-15%)" if high_plat_warn else None,
                        "zdjk": bool(zdjk[i]),
                        "let10": int(let10[i]),
                        "halt10": int(halt10[i]),
                        "risk10": int(risk10[i]),
                        "reg_veto": _reg_veto_row(int(risk10[i]), int(let10[i]), int(halt10[i]), bool(zdjk[i])),
                        "base_ok": base_ok, "p1_ok": p1_ok, "p2_ok": p2_ok,
                    })

    # Pass 2: Batch-resolve strictly PIT Table 2 resonance & ZSXQ V3 weighted-concept overlay
    t2_map = _resolve_table2_features(sorted(pair_set), df_t2, t2_cal)
    try:
        from zsxq_pit_theme_overlay import evaluate_zsxq_pit_overlay_pairs
        zov_map = evaluate_zsxq_pit_overlay_pairs(sorted(pair_set))
    except Exception as exc:
        print(f"[WARN dual_core_radar] evaluate_zsxq_pit_overlay_pairs failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        zov_map = {}

    # Pass 3: Filter L5 historical trades (incl. verified ZSXQ V3 overlay), apply same_stock_cooldown=4
    l5_candidates: list[dict[str, Any]] = []
    for hc in hist_candidates:
        t2f = t2_map.get((hc["sig_date"], hc["code"]), _table2_unavailable_fields())
        if t2f.get("resonance_status") != "OK":
            continue
        if int(t2f["best_sub_brk"]) != 0:
            continue
        zov = zov_map.get((hc["sig_date"], hc["code"]))
        if zov is not None and not bool(zov.get("duli20_v3_pass", True)):
            continue
        if float(hc.get("_prior_20d_runup_raw", 0.0)) >= 0.30:
            continue
        sc_6pt, sc_detail, rank_score = _calc_sc6_and_rank(
            hc["inst_1d_mkt1t_norm"], hc["n_inst_neg"], hc["ret_20d"], t2f
        )
        if sc_6pt < 3:
            continue
        hc.update(t2f)
        if zov is not None:
            hc["z_role"] = zov["z_role"]
            hc["z_top1_fam"] = zov["z_top1_fam"]
            hc["z_w1"] = zov["z_w1"]
            hc["z_w_hot"] = zov["z_w_hot"]
        hc["sc_6pt"] = sc_6pt
        hc["sc_6pt_detail"] = sc_detail
        hc["rank_score"] = rank_score
        l5_candidates.append(hc)

    # Apply same_stock_cooldown=4 sorted by (entry_date, code)
    l5_candidates.sort(key=lambda x: (x["entry_date"], x["code"]))
    kept_l5: list[dict[str, Any]] = []
    last_pos: dict[str, int] = {}
    for hc in l5_candidates:
        c6 = hc["code"]
        bp = date_pos[hc["entry_date"]]
        if c6 in last_pos and (bp - last_pos[c6]) < 4:
            continue
        last_pos[c6] = bp
        kept_l5.append(hc)

    # Simulate P5 exit tree on kept_l5
    raw_trades: list[dict[str, Any]] = []
    for hc in kept_l5:
        c6 = hc["code"]
        arrs = by_code[c6]
        dates = arrs["dates"]
        opens = arrs["opens"]
        highs = arrs["highs"]
        adj_c = arrs["adj_c"]
        qfs = arrs["qfs"]
        is_zt = arrs["is_zt"]
        is_dt = arrs["is_dt"]
        ei = hc["ei"]
        n = hc["n"]
        e_adj_open = opens[ei] / _safe_qfq(qfs[ei])
        d1_intra = float(adj_c[ei] / e_adj_open - 1.0)

        hit = None
        exit_rule = None
        exit_desc = None
        if d1_intra <= -0.04:
            if ei + 1 >= n:
                exit_rule = "D2_OPEN_EARLY_CUT"
                exit_desc = f"D1弱收{d1_intra*100:+.2f}%<=-4.0% -> 次日09:25开盘早撤"
            else:
                for k_def in range(ei + 1, n):
                    if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                        continue
                    dt_px = math.floor(adj_c[k_def - 1] * _safe_qfq(qfs[k_def]) * 0.80 * 100.0 + 0.5) / 100.0
                    is_yz_dt = bool(is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011))
                    if not is_yz_dt:
                        rsn = "dt_defer_open" if k_def > ei + 1 else "D1Weak_D2Open"
                        hit = (opens[k_def] / _safe_qfq(qfs[k_def]), str(dates[k_def]), rsn)
                        break
                if hit is None:
                    exit_rule = "DT_DEFER_EARLY_CUT_OPEN"
                    exit_desc = "D1弱收且一字跌停顺延 -> 次日非一字跌停开盘早撤"
        else:
            if n - 1 < ei + 3:
                exit_rule = "D4_ZT_RIDE"
                exit_desc = f"D1日内{d1_intra*100:+.2f}%安全 -> 持至D4收盘(封20cm涨停延展<=D8)"
            else:
                max_k = min(n - 1, ei + 7)
                for k in range(ei + 3, max_k + 1):
                    if bool(is_zt[k]) and k < ei + 7:
                        if k == n - 1:
                            exit_rule = "ZT_EXTEND_RIDE"
                            exit_desc = f"D{k - ei + 1}封死20cm涨停 -> 延展骑乘至首个非涨停收盘(<=D8)"
                            break
                        continue
                    if not bool(is_dt[k]):
                        rsn = "D4_Close" if k == ei + 3 else f"D{k - ei + 1}_ZTExtExit"
                        hit = (adj_c[k], str(dates[k]), rsn)
                        break
                    for k_def in range(k + 1, n):
                        if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                            continue
                        dt_px = math.floor(adj_c[k_def - 1] * _safe_qfq(qfs[k_def]) * 0.80 * 100.0 + 0.5) / 100.0
                        is_yz_dt = bool(is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011))
                        if not is_yz_dt:
                            hit = (opens[k_def] / _safe_qfq(qfs[k_def]), str(dates[k_def]), "dt_defer_open")
                            break
                    if hit is None:
                        exit_rule = "DT_DEFER_SELL"
                        exit_desc = "触发离场日跌停顺延 -> 次日非一字跌停开盘清仓"
                    break

        net030 = _safe_round((hit[0] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if (hit and e_adj_open > 0) else None
        mtm = _safe_round((adj_c[-1] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if (hit is None and e_adj_open > 0 and np.isfinite(adj_c[-1])) else None
        hold_day = int(date_pos.get(asof_date, 0) - date_pos.get(hc["entry_date"], 0) + 1) if hit is None else None

        rec_out = {
            k: v for k, v in hc.items() if k not in ("i", "ei", "n", "_prior_20d_runup_raw")
        }
        rec_out.update({
            "exit_date": hit[1] if hit else None,
            "exit_reason": hit[2] if hit else "Pending",
            "net030": net030,
            "mtm": mtm,
            "hold_day": hold_day,
            "max_hold_day": 8,
            "d1_intraday_ret_pct": round(d1_intra * 100.0, 2),
            "exit_tree_rule": exit_rule,
            "exit_action_desc": exit_desc,
        })
        raw_trades.append(rec_out)

    # Pass 4: Exact L6b SymDualEQ causal state machine (daily cohort mean matching step2_exit_tree_and_switch_is)
    tdf = pd.DataFrame(raw_trades)
    is_off = False
    hist_cohorts: list[tuple[str, float, str, str, int]] = []
    if not tdf.empty:
        settled_df = tdf[tdf["exit_date"].notna() & (tdf["exit_date"] <= asof_date)].copy()
        if not settled_df.empty:
            settled_df = settled_df.sort_values(["buy_date" if "buy_date" in settled_df else "entry_date", "rank_score", "code"], ascending=[True, False, True], kind="mergesort")
            by_day = settled_df.groupby("entry_date", sort=True).agg(
                exit_date=("exit_date", "max"),
                net030=("net030", lambda s: round(float(s.mean()), 2)),
                code=("code", "first"),
                name=("name", "first"),
                cnt=("code", "count"),
            ).reset_index()
            last_settled_cnt = 0
            for r in by_day.itertuples(index=False):
                bd = str(r.entry_date)
                settled = sorted([x for x in hist_cohorts if x[0] < bd], key=lambda x: x[0])
                last_settled_cnt = len(settled)
                if not is_off:
                    if len(settled) >= 3:
                        l3 = settled[-3:]
                        if sum(1 for x in l3 if x[1] > 0) <= 1 and float(np.mean([x[1] for x in l3])) < 0:
                            is_off = True
                    if len(settled) >= 2 and settled[-1][1] < -3.0 and settled[-2][1] < -3.0:
                        is_off = True
                else:
                    if len(settled) >= 1 and settled[-1][1] > 3.0:
                        is_off = False
                    elif len(settled) >= 2 and float(np.mean([settled[-1][1], settled[-2][1]])) > 1.0:
                        is_off = False
                hist_cohorts.append((str(r.exit_date), float(r.net030), str(r.code), str(r.name), int(r.cnt)))

            settled_asof = sorted([x for x in hist_cohorts if x[0] <= asof_date], key=lambda x: x[0])
            if len(settled_asof) > last_settled_cnt:
                if not is_off:
                    if len(settled_asof) >= 3:
                        l3 = settled_asof[-3:]
                        if sum(1 for x in l3 if x[1] > 0) <= 1 and float(np.mean([x[1] for x in l3])) < 0:
                            is_off = True
                    if len(settled_asof) >= 2 and settled_asof[-1][1] < -3.0 and settled_asof[-2][1] < -3.0:
                        is_off = True
                else:
                    if len(settled_asof) >= 1 and settled_asof[-1][1] > 3.0:
                        is_off = False
                    elif len(settled_asof) >= 2 and float(np.mean([settled_asof[-1][1], settled_asof[-2][1]])) > 1.0:
                        is_off = False
        else:
            settled_asof = []
    else:
        settled_asof = []

    try:
        _c2_amt = _s44_eng.compute_mkt_amt_t1(asof_date)
    except Exception as exc:
        print(f"[ERROR dual_core_radar] core2 compute_mkt_amt_t1({asof_date}) failed (fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        _c2_amt = {"mkt_amt_yi": 0.0, "duli20cm_amt_ok": False, "error": f"{type(exc).__name__}:{exc}"}
    c2_amt_ok = bool(_c2_amt.get("duli20cm_amt_ok", float(_c2_amt.get("mkt_amt_yi", 0.0)) >= 17000.0))
    if res_status != "OK" and df_t2 is None:
        is_off = True
        sw_status = "OFF (Table2不可用)"
    elif not c2_amt_ok:
        is_off = True
        sw_status = f"OFF (S5量能门: T-1成交{_c2_amt.get('mkt_amt_yi', 0.0):.0f}亿<1.7T停做独立20cm)"
    else:
        sw_on = not is_off
        last3 = settled_asof[-3:]
        wr3 = (sum(1 for x in last3 if x[1] > 0) / len(last3) * 100.0) if last3 else 0.0
        avg3 = float(np.mean([x[1] for x in last3])) if last3 else 0.0
        sw_status = (
            f"ON (近{len(last3)}笔胜率{wr3:.0f}%, 均盈{avg3:+.1f}%, 成交{_c2_amt.get('mkt_amt_yi', 0.0):.0f}亿>=1.7T)"
            if sw_on
            else f"OFF (近3笔触发因果熔断, 均盈{avg3:+.1f}%)"
        )
    sw_on = not is_off
    last3 = settled_asof[-3:]
    l6b_sw = {
        "on": sw_on,
        "status": sw_status,
        "recent_settled": [
            {"exit_date": x[0], "net030": x[1], "code": x[2], "name": f"{x[3]}等{x[4]}只" if x[4] > 1 else x[3]}
            for x in last3
        ],
    }

    # Pass 5: Evaluate asof_date candidates & filtered diagnostics
    abn_c2: dict[str, dict[str, Any]] = {}
    if asof_watch_raw:
        try:
            abn_c2 = _s44_eng.compute_abn_spaces_batch([x["code"] for x in asof_watch_raw], asof_date)
        except Exception as exc:
            print(f"[WARN dual_core_radar] compute_abn_spaces_batch(core2,{asof_date}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            for _x2 in asof_watch_raw:
                try:
                    abn_c2[_x2["code"]] = _s44_eng.compute_abn_spaces_with_reset(_x2["code"], asof_date)
                except Exception as exc_2:
                    print(f"[WARN dual_core_radar] compute_abn_spaces_with_reset({_x2['code']},{asof_date}) failed: {type(exc_2).__name__}: {exc_2}", file=sys.stderr)
    t2_ok_asof = (res_status == "OK")
    passing_cands: list[dict[str, Any]] = []
    watch_list: list[dict[str, Any]] = []
    for item in asof_watch_raw:
        ar2 = abn_c2.get(item["code"], {})
        sp10_2 = float(ar2.get("space_10d100", 100.0)) if ar2 else 100.0
        sp30_2 = float(ar2.get("space_30d200", 200.0)) if ar2 else 200.0
        veto_a14_2 = bool(item.get("zdjk", False) or int(item.get("let10", 0) or 0) > 0 or (sp10_2 <= 0.0) or (sp30_2 <= 18.0))
        item["space_10d100"] = round(sp10_2, 2) if ar2 else None
        item["space_30d200"] = round(sp30_2, 2) if ar2 else None
        item["px_93_limit"] = ar2.get("px_93_limit") if ar2 else None
        item["veto_a1_a4"] = veto_a14_2
        t2f = t2_map.get((asof_date, item["code"]), _table2_unavailable_fields())
        item.update(t2f)
        sc_6pt, sc_detail, rank_score = _calc_sc6_and_rank(
            item["inst_1d_mkt1t_norm"], item["n_inst_neg"], item["ret_20d"], t2f
        )
        item["sc_6pt"] = sc_6pt
        item["sc_6pt_detail"] = sc_detail
        item["rank_score"] = rank_score

        zov = zov_map.get((asof_date, item["code"])) or {"zsxq_overlay_ok": False, "z_role": "NA", "z_top1_fam": "", "z_w1": 0.0, "z_w_hot": 0.0, "duli20_v3_pass": True}
        item["z_role"] = str(zov.get("z_role", "NA"))
        item["z_top1_fam"] = str(zov.get("z_top1_fam", ""))
        item["z_w1"] = float(zov.get("z_w1", 0.0))
        item["z_w_hot"] = float(zov.get("z_w_hot", 0.0))
        z_v3_ok = bool(zov.get("duli20_v3_pass", True))
        runup_raw = float(item.pop("_prior_20d_runup_raw", 0.0))
        runup_ok = bool(runup_raw < 0.30)
        item["runup_20d_ok"] = runup_ok
        p3_ok = bool(t2_ok_asof and t2f.get("resonance_status") == "OK" and int(t2f["best_sub_brk"]) == 0 and sc_6pt >= 3 and z_v3_ok)
        passed_l5 = bool(item["base_ok"] and (not veto_a14_2) and item["p1_ok"] and item["p2_ok"] and runup_ok and p3_ok)
        item["actionable"] = bool(passed_l5 and sw_on)

        if passed_l5:
            item["filter_reason"] = None
            passing_cands.append(item)
        else:
            i1d_v = item["lhb_inst_net_1d_yi"]
            iall_v = item["lhb_inst_net_yi"]
            norm_v = item["inst_1d_mkt1t_norm"]
            if (not item["base_ok"]) or veto_a14_2:
                rsn = "重点监控/停牌/监管风险/A1-A4异动否决"
            elif not t2_ok_asof:
                rsn = "Table2不可用或滞后"
            elif i1d_v is None or i1d_v < 0.50:
                if iall_v >= 0.50:
                    rsn = f"仅3日榜陷阱(1日{i1d_v if i1d_v is not None else 0:+.2f}亿<0.50亿, 3日{iall_v:+.2f}亿)"
                else:
                    rsn = f"1日机构{i1d_v if i1d_v is not None else 0:+.2f}亿<0.50亿"
            elif norm_v is None or norm_v < 0.50:
                rsn = f"万亿归一{norm_v if norm_v is not None else 0:.2f}<0.50(1日{i1d_v:+.2f}亿)"
            elif not item["p2_ok"]:
                rsn = f"成交额{item['amt_yi']:.2f}亿<5.0亿"
            elif not runup_ok:
                rsn = f"前20日最大涨幅{runup_raw * 100.0:.1f}%>=30%硬拦截(ws={item.get('ws_date', '')})"
            elif t2f.get("best_sub_brk") != 0:
                rsn = f"主线断裂(best_sub_brk=1, 6分={sc_6pt})"
            elif sc_6pt < 3:
                rsn = f"未过6分卡(sc_6pt={sc_6pt}<3)"
            else:
                rsn = f"未过卖方正概念V3验真({item['z_role'][:1]},热度{item['z_w_hot']:.1f}<2.0)"
            item["filter_reason"] = rsn
            watch_list.append(item)

    passing_cands.sort(key=lambda x: (-x["rank_score"], -x["amt_yi"], x["code"]))
    watch_list.sort(key=lambda x: (-x["lhb_inst_net_yi"], -(x["lhb_inst_net_1d_yi"] or -999.0), x["code"]))

    pending = []
    if not tdf.empty:
        pend_df = tdf[tdf["exit_reason"] == "Pending"].sort_values(
            ["entry_date", "rank_score", "amt_yi", "code"], ascending=[True, False, False, True], kind="mergesort"
        )
        for _, r in pend_df.iterrows():
            d_rec = dict(r)
            d_rec["mtm_pct"] = _safe_round(r["mtm"], 2)
            d_rec["hold_day"] = int(r["hold_day"]) if pd.notna(r["hold_day"]) else 1
            pending.append(d_rec)

    return {
        "core2_spec": "L5+L6b_AtomicResonance_V25.0",
        "switch": l6b_sw,
        "l6b_switch": l6b_sw,
        "candidates_ge_08": passing_cands,
        "candidates": passing_cands,
        "watch_inst_positive": watch_list,
        "filtered_diagnostics": [
            {
                "code": w["code"], "name": w["name"],
                "lhb_inst_net_yi": w["lhb_inst_net_yi"],
                "lhb_inst_net_1d_yi": w["lhb_inst_net_1d_yi"],
                "inst_1d_mkt1t_norm": w["inst_1d_mkt1t_norm"],
                "ws_date": w.get("ws_date"),
                "prior_20d_runup": w.get("prior_20d_runup"),
                "dd20_hl": w.get("dd20_hl"),
                "high_platform_warn": w.get("high_platform_warn"),
                "soft_warn": w.get("soft_warn"),
                "sc_6pt": w["sc_6pt"],
                "best_sub_brk": w["best_sub_brk"],
                "filter_reason": w["filter_reason"],
            }
            for w in watch_list
        ],
        "pending_holdings": pending,
        "settled_count_2026": int(len(settled_asof)),
    }


def _fmt_res_tag(x: dict[str, Any]) -> str:
    if x.get("resonance_status") != "OK" or x.get("dual_t4") is None:
        return "[共振: TABLE2_UNAVAILABLE]"
    brk_s = "主线断裂" if x.get("best_sub_brk") else ("侧枝断裂" if x.get("any_brk") else "无断裂")
    sc_s = f" 6分={x['sc_6pt']}/6({x.get('sc_6pt_detail', '')}) rank={x.get('rank_score', 0):.1f}" if "sc_6pt" in x else ""
    return f"[共振: {x['best_subtheme']} DualT4={x['dual_t4']:.1f} {x['quadrant']} {brk_s}{sc_s}]"


def run_radar(
    asof_date: str | None = None,
    table2_path: Path | str | None = TABLE2_PARQ,
) -> dict[str, Any]:
    t0 = time.time()
    if not FEATURE_PARQ.exists():
        raise FileNotFoundError(f"Missing Table 1: {FEATURE_PARQ}")

    if asof_date is None:
        dt_tbl = pq.read_table(FEATURE_PARQ, columns=["date"], filters=[("date", ">=", "2026-11-01")])
        dt_vals = [x for x in dt_tbl.column("date").to_pylist() if x]
        if not dt_vals:
            dt_vals = [x for x in pq.read_table(FEATURE_PARQ, columns=["date"]).column("date").to_pylist() if x]
        if not dt_vals:
            raise RuntimeError(f"Empty Table 1: {FEATURE_PARQ}")
        asof_date = max(dt_vals)

    tbl = pq.read_table(
        FEATURE_PARQ,
        columns=NEEDED_COLS,
        filters=[("date", ">=", "2025-10-15"), ("date", "<=", asof_date)],
    )
    df = tbl.to_pandas()
    if df.empty:
        raise RuntimeError(f"No data found in {FEATURE_PARQ} up to {asof_date}")
    actual_asof = str(df["date"].max())

    idx_maps = _load_indices()
    resets_map = _load_severe_resets(actual_asof)
    lhb_1d_map = _load_lhb_1d_detail(actual_asof)
    t2_asof, res_status, res_note, df_t2, t2_cal = _load_table2_bundle(actual_asof, idx_maps, table2_path=table2_path)

    core1 = _eval_core1_5board(df, actual_asof, idx_maps, resets_map)
    core2 = _eval_core2_20cm_l5(df, actual_asof, lhb_1d_map, df_t2, t2_cal, res_status)

    c1_act = [x for x in core1["candidates"] if x.get("actionable")]
    c2_act = [x for x in core2["candidates_ge_08"] if x.get("actionable")]
    core1_on = bool(core1["switches"]["SZ"]["on"] or core1["switches"]["SH"]["on"])
    core2_on = bool(core2["l6b_switch"]["on"])
    # S5.0: Tier-0 main slot keeps ONLY s_5ban [1.3T,2.2T) (2026年7月后有效); s_duli_20cm (>=1.7T) moved to independent sub-account
    tier0_top_picks = [
        {
            "core": "独立五板", "strategy_id": "duli_5b",
            "effective_period": "2026年7月后有效",
            "code": x["code"], "name": x["name"], "mkt": x["mkt"],
            "cap_open_55": x["cap_open_55"], "ref_95_line": x["ref_95_line"],
            "streak": x["streak"], "amt_yi": x["amt_yi"],
        }
        for x in c1_act
    ]
    sub_account_20cm_picks = [
        {
            "core": "独立20cm(独立小副仓)", "strategy_id": "duli_20cm",
            "effective_period": "2026年7月后有效",
            "code": x["code"], "name": x["name"],
            "sc_6pt": x["sc_6pt"], "rank_score": x["rank_score"],
            "lhb_inst_net_1d_yi": x["lhb_inst_net_1d_yi"],
            "inst_1d_mkt1t_norm": x["inst_1d_mkt1t_norm"],
            "dual_t4": x["dual_t4"], "amt_yi": x["amt_yi"],
            "ws_date": x.get("ws_date"),
            "prior_20d_runup": x.get("prior_20d_runup"),
            "dd20_hl": x.get("dd20_hl"),
            "high_platform_warn": x.get("high_platform_warn"),
            "soft_warn": x.get("soft_warn"),
        }
        for x in c2_act
    ]

    return _sanitize_json_obj({
        "radar_version": RADAR_VERSION,
        "asof_date": actual_asof,
        "table2_asof": t2_asof,
        "resonance_status": res_status,
        "resonance_note": res_note,
        "source_table": str(FEATURE_PARQ),
        "source_table2": str(table2_path) if table2_path else None,
        "elapsed_sec": round(time.time() - t0, 3),
        "tier0_active": bool(tier0_top_picks),
        "core1_on": core1_on,
        "core2_on": core2_on,
        "tier0_top_picks": tier0_top_picks,
        "sub_account_20cm_picks": sub_account_20cm_picks,
        "core1_5board": core1,
        "core2_20cm_inst08": core2,
    })


CORE1_COLS = [
    "date", "code6", "name", "mkt", "is_st",
    "open", "high", "close", "adj_close", "qfq_factor",
    "open_ret", "amt_yi", "real_free_mcap_yi",
    "is_zt", "is_yizi", "is_dt", "streak",
    "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
]


def run_core1_5board(asof_date: str | None = None) -> dict[str, Any]:
    """Fast Core-1 only (SH10/SZ10 独立五板) evaluation for 09:25 live emitter (<1.6s)."""
    t0 = time.time()
    if not FEATURE_PARQ.exists():
        raise FileNotFoundError(f"Missing Table 1: {FEATURE_PARQ}")

    if asof_date is None:
        dt_tbl = pq.read_table(FEATURE_PARQ, columns=["date"], filters=[("date", ">=", "2026-11-01")])
        dt_vals = [x for x in dt_tbl.column("date").to_pylist() if x]
        if not dt_vals:
            dt_vals = [x for x in pq.read_table(FEATURE_PARQ, columns=["date"]).column("date").to_pylist() if x]
        if not dt_vals:
            raise RuntimeError(f"Empty Table 1: {FEATURE_PARQ}")
        asof_date = max(dt_vals)

    tbl = pq.read_table(
        FEATURE_PARQ,
        columns=CORE1_COLS,
        filters=[
            ("date", ">=", "2025-12-01"),
            ("date", "<=", asof_date),
            ("mkt", "in", ["SH10", "SZ10"]),
        ],
    )
    df = tbl.to_pandas()
    if df.empty:
        raise RuntimeError(f"No SH10/SZ10 data found in {FEATURE_PARQ} up to {asof_date}")
    actual_asof = str(df["date"].max())

    idx_maps = _load_indices()
    resets_map = _load_severe_resets(actual_asof)
    core1 = _eval_core1_5board(df, actual_asof, idx_maps, resets_map)
    c1_act = [x for x in core1["candidates"] if x.get("actionable")]
    core1_on = bool(core1["switches"]["SZ"]["on"] or core1["switches"]["SH"]["on"])
    tier0_c1 = [
        {
            "core": "独立五板", "strategy_id": "duli_5b",
            "code": x["code"], "name": x["name"], "mkt": x["mkt"],
            "cap_open_55": x["cap_open_55"], "ref_95_line": x["ref_95_line"],
            "streak": x["streak"], "amt_yi": x["amt_yi"],
        }
        for x in c1_act
    ]
    return _sanitize_json_obj({
        "radar_version": RADAR_VERSION,
        "asof_date": actual_asof,
        "elapsed_sec": round(time.time() - t0, 3),
        "tier0_active": bool(tier0_c1),
        "core1_on": core1_on,
        "tier0_top_picks": tier0_c1,
        "core1_5board": core1,
    })


def _print_report(res: dict[str, Any]) -> None:
    c1 = res["core1_5board"]
    c2 = res["core2_20cm_inst08"]
    print(f"=== 零梯队双核暂态红利雷达 {res.get('radar_version', RADAR_VERSION)} (PIT 截至 {res['asof_date']} | 耗时 {res['elapsed_sec']:.2f}s) ===")
    print(f"  [Table 2 共振校验] Table 2 asof={res.get('table2_asof') or 'NONE'} | resonance_status={res.get('resonance_status', 'UNKNOWN')} ({res.get('resonance_note', '')})")
    t0_line = (
        "★ 零梯队当季专供优先触发（压制主仓五梯队）: " + " | ".join(
            f"[{p['core']}] {p['code']} {p['name']}" for p in res.get("tier0_top_picks", [])
        )
        if res.get("tier0_active")
        else "零梯队无触发 -> 正常执行 V25.0 七策略五梯队"
    )
    print(f"  [零梯队裁决] {t0_line}")

    print("\n[核 1] 独立五板（S6.2沪深放开 · 沪深避函） (游资连板生态)")
    print(f"  • 深市开关: {c1['switches']['SZ']['status']}")
    print(f"  • 沪市开关: {c1['switches']['SH']['status']}")
    print(f"  • 当日>=5板新候选 ({len(c1['candidates'])}只):")
    if not c1["candidates"]:
        print("    (无)")
    for x in c1["candidates"]:
        act = "可执行" if x["actionable"] else ("开关关" if not x["mkt_switch"] else "监管否决")
        a2_s = f" | {x['astock2_label']}" if x.get("astock2_label") else ""
        print(
            f"    - {x['code']} {x['name']} [{x['mkt']} {x['streak']}板] 收{x['close']:.2f} | "
            f"次日<=+5.5%上限{x['cap_open_55']:.2f} | 额{x['amt_yi']:.2f}亿 | 95%线{x['ref_95_line']} | {act}{a2_s}"
        )
    rej_c1 = c1.get("rejected_candidates") or []
    if rej_c1:
        print(f"  • 前5板一字>=3天否决 ({len(rej_c1)}只):")
        for rx in rej_c1:
            print(f"    - {rx['code']} {rx['name']} [{rx['mkt']} 5板日={rx['five_board_date']}] 前5板一字={rx['yizi_in_first5']}天 -> {rx['reason']}")
    print(f"  • 在持跟踪 ({len(c1['holdings'])}只):")
    if not c1["holdings"]:
        print("    (无)")
    for x in c1["holdings"]:
        mtm_s = f" | 浮盈{x['mtm_pct']:+.2f}% (D{x['hold_day']})" if x["mtm_pct"] is not None else ""
        print(
            f"    - {x['code']} {x['name']} [{x['mkt']} {x['streak']}板] 收{x['close']:.2f} | "
            f"95%异动止盈线={x['ref_95_line']}{mtm_s}"
        )

    print("\n[核 2] 独立20cm 原子共振 V25.0 (1日>=0.5亿 & 归一>=0.50 & 额>=5亿 & 前20d<30% & brk==0 & 6分>=3)")
    print(f"  • L6b因果开关 (SymDualEQ): {c2['l6b_switch']['status']}")
    print(f"  • 当日L5合规买点 ({len(c2['candidates_ge_08'])}只):")
    if not c2["candidates_ge_08"]:
        print("    (无)")
    for x in c2["candidates_ge_08"]:
        tag = "可执行" if x["actionable"] else "L6b开关关"
        r20_s = f" | 前20d={x['prior_20d_runup']*100:.1f}%" if x.get("prior_20d_runup") is not None else ""
        warn_s = f" | {x['soft_warn']}" if x.get("soft_warn") else ""
        print(
            f"    - {x['code']} {x['name']} 收{x['close']:.2f} ({x['ret_pct']:+.2f}%) | "
            f"1日机构{x['lhb_inst_net_1d_yi']:+.2f}亿(万亿归一{x['inst_1d_mkt1t_norm']:.2f}) | 额{x['amt_yi']:.2f}亿{r20_s} | {tag}{warn_s} | {_fmt_res_tag(x)}"
        )
    if c2["watch_inst_positive"]:
        print(f"  • [排除/仅3日榜/未过6分卡/前20d>=30%] ({len(c2['watch_inst_positive'])}只):")
        for x in c2["watch_inst_positive"]:
            i1_s = f"{x['lhb_inst_net_1d_yi']:+.2f}亿" if x["lhb_inst_net_1d_yi"] is not None else "无1日榜"
            n_s = f"{x['inst_1d_mkt1t_norm']:.2f}" if x["inst_1d_mkt1t_norm"] is not None else "NA"
            warn_w = f" | {x['soft_warn']}" if x.get("soft_warn") else ""
            print(
                f"    - {x['code']} {x['name']} 收{x['close']:.2f} | 1日{i1_s}/归一{n_s}/3日总{x['lhb_inst_net_yi']:+.2f}亿 | "
                f"额{x['amt_yi']:.2f}亿 | 原因={x['filter_reason']}{warn_w} | {_fmt_res_tag(x)}"
            )
    print(f"  • 在途持仓与卖出树跟踪 ({len(c2['pending_holdings'])}只, <=D8):")
    if not c2["pending_holdings"]:
        print("    (无)")
    for x in c2["pending_holdings"]:
        mtm_s = f"{x['mtm_pct']:+.2f}%" if x.get("mtm_pct") is not None else "NA"
        i1d_s = f"{x['lhb_inst_net_1d_yi']:+.2f}亿" if x.get("lhb_inst_net_1d_yi") is not None else "NA"
        print(
            f"    - {x['code']} {x['name']} | 买日{x['entry_date']}(D{x['hold_day']}/8) | "
            f"开{x['entry_open_pct']:+.2f}% D1日内{x['d1_intraday_ret_pct']:+.2f}% | 1日机构{i1d_s} | "
            f"MTM={mtm_s} | 动作[{x['exit_tree_rule']}]: {x['exit_action_desc']} | {_fmt_res_tag(x)}"
        )


def format_dual_core_summary(res: dict[str, Any]) -> str:
    """格式化零梯队双核最高优紧凑摘要，置顶供早盘/盘后日报调用。"""
    c1 = res.get("core1_5board") or {}
    c2 = res.get("core2_20cm_inst08") or {}
    sz_s = (c1.get("switches") or {}).get("SZ", {}).get("status", "未知")
    sh_s = (c1.get("switches") or {}).get("SH", {}).get("status", "未知")
    c1_cands = c1.get("candidates") or []
    c1_hold = c1.get("holdings") or []
    c2_sw = (c2.get("l6b_switch") or c2.get("switch") or {}).get("status", "未知")
    c2_cands = c2.get("candidates_ge_08") or []
    c2_watch = c2.get("watch_inst_positive") or []
    c2_pend = c2.get("pending_holdings") or []

    c1_c_str = (
        "、".join(
            f"{x['code']} {x['name']}({x['mkt']}{x['streak']}板,上限{x['cap_open_55']:.2f},95%={x['ref_95_line']},{'可执行' if x['actionable'] else '禁做'}"
            + (f",{x['astock2_label']}" if x.get("astock2_label") else "")
            + ")"
            for x in c1_cands
        )
        if c1_cands else "无"
    )
    c1_h_str = (
        "、".join(
            f"{x['code']} {x['name']}(95%={x['ref_95_line']}" + (f",MTM{x['mtm_pct']:+.1f}%" if x.get("mtm_pct") is not None else "") + ")"
            for x in c1_hold
        )
        if c1_hold else "无"
    )
    c2_c_str = (
        "、".join(
            f"{x['code']} {x['name']}(1日{x['lhb_inst_net_1d_yi']:+.2f}亿/归一{x['inst_1d_mkt1t_norm']:.2f}/6分={x['sc_6pt']}/rank={x['rank_score']:.1f}"
            + (f",{x['soft_warn']}" if x.get("soft_warn") else "")
            + f",{'可执行' if x['actionable'] else '开关关'})"
            for x in c2_cands
        )
        if c2_cands else "无"
    )
    c2_p_str = (
        "、".join(
            f"{x['code']} {x['name']}(D{x['hold_day']},MTM{(x['mtm_pct'] if x['mtm_pct'] is not None else 0.0):+.1f}%,{x['exit_tree_rule']})"
            for x in c2_pend
        )
        if c2_pend else "无"
    )
    diag_str = (
        "；".join(f"{x['code']} {x['name']}[{x['filter_reason']}]" for x in c2_watch[:4])
        if c2_watch else "无"
    )
    if res.get("tier0_active"):
        picks_desc = " / ".join(
            f"{p['core']} {p['code']} {p['name']}"
            + (f"(上限{p['cap_open_55']:.2f},95%={p['ref_95_line']})" if p["strategy_id"] == "duli_5b" else f"(6分={p['sc_6pt']},rank={p['rank_score']:.1f})")
            for p in res.get("tier0_top_picks", [])
        )
        verdict = f"★ 零梯队当季专供优先触发（压制主仓五梯队）: {picks_desc}"
    else:
        verdict = "零梯队无触发 -> 正常执行 V25.0 七策略五梯队"

    lines = [
        "=== [0] 零梯队(独立五板 · 2026年7月后有效) 与 独立20cm小副仓(2026年7月后有效 · 不占主仓槽) ===",
        f"  {verdict}  (PIT={res.get('asof_date', '?')} | Table2={res.get('table2_asof') or 'NONE'}[{res.get('resonance_status', '?')}] | {res.get('elapsed_sec', 0):.2f}s)",
        f"  · [主仓零梯队0.1] 独立五板（2026年7月后有效 · S6.2沪深放开 · 沪深避函[1.3T,2.2T)）: 深={sz_s} | 沪={sh_s} | 新候选({len(c1_cands)}): {c1_c_str} | 在持({len(c1_hold)}): {c1_h_str}",
        f"  · [独立小副仓·不占主槽] 独立20cm（2026年7月后有效 · >=1.7T · 前20d<30%）: 开关={c2_sw} | L5合规买点({len(c2_cands)}): {c2_c_str} | 在途({len(c2_pend)}): {c2_p_str}",
        f"  · [排除/仅3日榜/未过6分卡]({len(c2_watch)}只): {diag_str}",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-core temporary dividend radar reading strictly from Table 1 & Table 2")
    ap.add_argument("--asof", default=None, help="As-of date YYYY-MM-DD (default latest in Table 1)")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    res = run_radar(args.asof)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        _print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
