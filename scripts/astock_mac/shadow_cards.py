# -*- coding: utf-8 -*-
"""astock_mac.shadow_cards — V22 影子概念映射、价位规格、Top3 操作卡格式化与幂等台账写入。"""
from __future__ import annotations

import csv
import datetime
import glob
import json
import os
import re
import sqlite3
import sys
import threading
import uuid
from typing import Any, Optional

import numpy as np
import fast_shadow_4piece_today as sh21

assert "yfinance" not in sys.modules, "D12 violation: yfinance forbidden"

from astock_mac.shadow_config import (
    BACKFILL_WHITELIST_STRATEGIES,
    DATA_DIR,
    LEDGER_V22_JSONL,
    ROOT,
    SCRIPTS_DIR,
    SIM_DIR,
    STRATEGY_SHORT_NAMES,
    V22_5Y_STATS,
    V22_PRIORITY_CONFIG,
    _v22,
)

_CSRC_IND_CACHE: Optional[dict[str, str]] = None
_THS_LATEST_CONCEPT_CACHE: Optional[dict[str, tuple[str, str]]] = None


def _load_csrc_ind_map() -> dict[str, str]:
    """懒加载证监会 L2 行业分类表，确保任何标的概念永不为空。"""
    global _CSRC_IND_CACHE
    if _CSRC_IND_CACHE is not None:
        return _CSRC_IND_CACHE
    mp: dict[str, str] = {}
    csv_p = f"{_v22('DATA_DIR', DATA_DIR)}/csrc_industry_l2.csv"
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
    files = sorted(glob.glob(f"{_v22('DATA_DIR', DATA_DIR)}/ths_limit_up_daily/*.json"), reverse=True)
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
        except Exception as exc_ths:
            print(f"[WARN_THS_CONCEPT_JSON] {fp}: {type(exc_ths).__name__}:{exc_ths}", file=sys.stderr)
            continue
    _THS_LATEST_CONCEPT_CACHE = mp
    return mp


def _query_zt_tape_latest_concept(c6: str, sig_date: str) -> tuple[str, str]:
    """只读查询 zt_micro_tape_5y_pit.db（?mode=ro）获取最近一次历史涨停板块。"""
    db_p = f"{_v22('DATA_DIR', DATA_DIR)}/zt_micro_tape_5y_pit.db"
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
    strat_cn = _v22('STRATEGY_SHORT_NAMES', STRATEGY_SHORT_NAMES)[strat]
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
    if strat in _v22('BACKFILL_WHITELIST_STRATEGIES', BACKFILL_WHITELIST_STRATEGIES) or (strat == "4to5" and float(score) >= 120.0):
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
    to_cfg = _v22('V22_PRIORITY_CONFIG', V22_PRIORITY_CONFIG)["tier_order"]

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
                "strategy_name": _v22('STRATEGY_SHORT_NAMES', STRATEGY_SHORT_NAMES)[strat],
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

        ov_stat = dict(_v22('V22_5Y_STATS', V22_5Y_STATS)["overall"][st])
        tr_stat_raw = dict(_v22('V22_5Y_STATS', V22_5Y_STATS)["tiers"][fine_tier])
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
    if os.path.exists(_v22('LEDGER_V22_JSONL', LEDGER_V22_JSONL)):
        with open(_v22('LEDGER_V22_JSONL', LEDGER_V22_JSONL), encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    if (obj.get("date"), obj.get("mode")) != key:
                        existing.append(obj)
    existing.append(rec)
    existing.sort(key=lambda x: (str(x.get("date", "")), str(x.get("mode", ""))))
    tmp = f"{_v22('LEDGER_V22_JSONL', LEDGER_V22_JSONL)}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    with open(tmp, "w", encoding="utf-8") as f:
        for obj in existing:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, _v22('LEDGER_V22_JSONL', LEDGER_V22_JSONL))
