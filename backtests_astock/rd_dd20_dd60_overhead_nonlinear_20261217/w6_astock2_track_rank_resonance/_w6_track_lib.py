#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w6_track_lib.py — Extract PIT daily 221-track rankings, Tech/Non-Tech split, and RD075 transitions."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"

L3_POOLS_JSON = SIM / "data/mainline_master/l3_core_pools_latest.json"
RD074_CACHE = SIM / "backtests_astock2/rd074_dual_table_allnews_20261215/rd074_validation_cache.jsonl"
RD075_CACHE = SIM / "backtests_astock2/rd075_consecutive_top2_2y_20261215/rd075_validation_cache.jsonl"
RD076_CACHE = SIM / "backtests_astock2/rd076_full_2y_daily_track_analyst_20261216/rd076_validation_cache.jsonl"
RD076_PKTS = SIM / "backtests_astock2/rd076_full_2y_daily_track_analyst_20261216/_cache_rd076_packets.json"

TECH10_L1 = {
    "海外AI算力与光模块", "国产算力与华为昇腾", "半导体设备材料与先进封装", "存储芯片与国产IC",
    "DeepSeek与AI大模型应用", "消费电子果链与AI端侧", "量子计算与网络安全",
    "人形机器人与具身智能", "商业航天与卫星互联网", "低空经济与eVTOL",
}
EV4_L1 = {"固态电池与锂电材料", "光伏与风电", "储能与电网出海", "可控核聚变与核电"}
TABLE_A_L1 = TECH10_L1 | EV4_L1


def load_l3_mapping() -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Load 221 audited L3 pools and code6 -> [L3_XXX] mapping."""
    raw = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    l3_info: dict[str, dict[str, Any]] = {}
    code_to_l3: dict[str, list[str]] = defaultdict(list)
    idx = 1
    for l1_name, arr in raw["l1_segments"].items():
        for item in arr:
            lid = f"L3_{idx:03d}"
            codes = list(dict.fromkeys(str(c).zfill(6) for c in item["codes"]))
            l3_info[lid] = {
                "id": lid,
                "l1": l1_name,
                "l3": str(item["seg"]).strip(),
                "is_table_a": l1_name in TABLE_A_L1,
                "is_tech10": l1_name in TECH10_L1,
                "codes": codes,
            }
            for c in codes:
                code_to_l3[c].append(lid)
            idx += 1
    return l3_info, dict(code_to_l3)


def _load_ai_cache() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for src in (RD074_CACHE, RD075_CACHE, RD076_CACHE):
        if not src.exists():
            continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            dt = str(rec.get("trade_date") or "")[:10]
            if "2025-01-01" <= dt <= "2026-12-14" and rec.get("parsed"):
                out[dt] = rec["parsed"]
    return out


def _parse_dual_tables(packet_text: str) -> tuple[list[str], list[str]]:
    """Extract ordered L3 IDs from Table A (Tech+EV, amt_sh desc) and Table B (Non-Tech, vol_r20 desc)."""
    sec_a = packet_text.split("【二A、")[1].split("【二B、")[0].splitlines()
    sec_b = packet_text.split("【二B、")[1].split("【三、")[0].splitlines()
    ids_a = [ln.split("|", 1)[0].strip() for ln in sec_a if ln.startswith("L3_")]
    ids_b = [ln.split("|", 1)[0].strip() for ln in sec_b if ln.startswith("L3_")]
    return ids_a, ids_b


def build_daily_track_signals() -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Build strictly PIT daily track rank & transition dictionaries for all 472 trading days."""
    l3_info, code_to_l3 = load_l3_mapping()
    ai_cache = _load_ai_cache()
    pkts = json.loads(RD076_PKTS.read_text(encoding="utf-8"))
    dates = sorted(ai_cache.keys())
    assert len(dates) == 472, f"Expected 472 dates, got {len(dates)}"

    # Parse Table A & Table B top lists per date
    tab_a_by_dt: dict[str, list[str]] = {}
    tab_b_by_dt: dict[str, list[str]] = {}
    for dt in dates:
        ia, ib = _parse_dual_tables(pkts[dt]["packet_text"])
        tab_a_by_dt[dt] = ia
        tab_b_by_dt[dt] = ib

    daily_sig: dict[str, dict[str, Any]] = {}
    for i, dt in enumerate(dates):
        cur_ai = ai_cache[dt]["bullish_tracks"]
        cur_av = ai_cache[dt].get("avoid_tracks", [])
        prv_ai = ai_cache[dates[i - 1]]["bullish_tracks"] if i >= 1 else []
        prv2_ai = ai_cache[dates[i - 2]]["bullish_tracks"] if i >= 2 else []

        ai_rank_map = {lid: rk for rk, lid in enumerate(cur_ai, 1)}
        prv_rank_map = {lid: rk for rk, lid in enumerate(prv_ai, 1)}

        # L1 rank maps (best rank if multiple L3s share L1)
        ai_l1_map: dict[str, int] = {}
        for rk, lid in enumerate(cur_ai, 1):
            if lid in l3_info:
                l1 = l3_info[lid]["l1"]
                ai_l1_map[l1] = min(ai_l1_map.get(l1, 99), rk)
        prv_l1_map: dict[str, int] = {}
        for rk, lid in enumerate(prv_ai, 1):
            if lid in l3_info:
                l1 = l3_info[lid]["l1"]
                prv_l1_map[l1] = min(prv_l1_map.get(l1, 99), rk)

        # Dual table rank maps (1..5+)
        ta, tb = tab_a_by_dt[dt], tab_b_by_dt[dt]
        ta_prv = tab_a_by_dt[dates[i - 1]] if i >= 1 else []
        tb_prv = tab_b_by_dt[dates[i - 1]] if i >= 1 else []
        ta_rk = {lid: rk for rk, lid in enumerate(ta, 1)}
        tb_rk = {lid: rk for rk, lid in enumerate(tb, 1)}
        ta_prv_rk = {lid: rk for rk, lid in enumerate(ta_prv, 1)}
        tb_prv_rk = {lid: rk for rk, lid in enumerate(tb_prv, 1)}

        # Compute AI top2 streak & 4d count per L3 in current top2
        top2_l3 = set(cur_ai[:2])
        prv_top2_l3 = set(prv_ai[:2])
        prv2_top2_l3 = set(prv2_ai[:2])
        streak_l3: dict[str, int] = {}
        cnt4_l3: dict[str, int] = {}
        for lid in top2_l3:
            st = 1
            j = i - 1
            while j >= 0 and lid in ai_cache[dates[j]]["bullish_tracks"][:2]:
                st += 1
                j -= 1
            streak_l3[lid] = st
            cnt4_l3[lid] = sum(
                1 for j in range(max(0, i - 3), i + 1)
                if lid in ai_cache[dates[j]]["bullish_tracks"][:2]
            )

        # Same-L1 top2 streak & 4d count
        cur_t2_l1 = {l3_info[x]["l1"] for x in cur_ai[:2] if x in l3_info}
        streak_l1: dict[str, int] = {}
        for l1 in cur_t2_l1:
            st = 1
            j = i - 1
            while j >= 0 and any(l3_info.get(x, {}).get("l1") == l1 for x in ai_cache[dates[j]]["bullish_tracks"][:2]):
                st += 1
                j -= 1
            streak_l1[l1] = st

        daily_sig[dt] = {
            "ai_list": cur_ai,
            "ai_avoid": set(cur_av),
            "ai_rank_map": ai_rank_map,
            "prv_rank_map": prv_rank_map,
            "ai_l1_map": ai_l1_map,
            "prv_l1_map": prv_l1_map,
            "streak_l3": streak_l3,
            "cnt4_l3": cnt4_l3,
            "streak_l1": streak_l1,
            "ta_rk": ta_rk,
            "tb_rk": tb_rk,
            "ta_prv_rk": ta_prv_rk,
            "tb_prv_rk": tb_prv_rk,
            "has_prev": i >= 1,
            "has_prev2": i >= 2,
            "has_prev3": i >= 3,
        }
    return dates, daily_sig, l3_info, code_to_l3


def tag_stock_resonance(
    code6: str,
    sig_dt: str,
    daily_sig: dict[str, dict[str, Any]],
    l3_info: dict[str, dict[str, Any]],
    code_to_l3: dict[str, list[str]],
) -> dict[str, Any]:
    """Return strict PIT resonance & transition flags for (sig_dt, code6)."""
    c6 = str(code6).zfill(6)
    lids = code_to_l3.get(c6, [])
    l1s = {l3_info[x]["l1"] for x in lids if x in l3_info}
    in_l3 = len(lids) > 0
    is_table_a_stock = any(l3_info[x]["is_table_a"] for x in lids if x in l3_info)
    is_tech10_stock = any(l3_info[x]["is_tech10"] for x in lids if x in l3_info)
    ds = daily_sig.get(sig_dt)
    if ds is None or not in_l3:
        return {
            "in_l3": in_l3, "has_rank_day": ds is not None,
            "is_table_a_stock": is_table_a_stock, "is_tech10_stock": is_tech10_stock,
            "ai_rank": 99, "ai_l1_rank": 99, "ai_avoid": False,
            "ai_r1": False, "ai_top2": False, "ai_top3": False,
            "ai_r1_tech": False, "ai_r1_nontech": False,
            "ai_top3_tech": False, "ai_top3_nontech": False,
            "ai_l1_r1": False, "ai_l1_top2": False, "ai_l1_top3": False,
            "R2_to_R1": False, "R2_to_R1_L1": False,
            "consec_r1_2d": False, "consec_top2_2d": False, "consec_top2_2d_L1": False,
            "d1_first_top2": False, "d2_exact_top2": False, "d3_plus_top2": False, "cnt4_ge3_top2": False,
            "new_r1": False, "climb_into_top2_ai": False,
            "tab_rk": 99, "tab_r1": False, "tab_top2": False, "tab_top3": False, "tab_top5": False,
            "tabA_top5": False, "tabB_top5": False,
            "tab_R2_to_R1": False, "tab_climb_35_to_top2": False, "tab_consec_top2_2d": False,
            "matched_l3_ids": "|".join(lids), "matched_l1s": "|".join(sorted(l1s)),
        }

    # Exact L3 best AI rank
    ai_rk = min((ds["ai_rank_map"].get(x, 99) for x in lids), default=99)
    ai_l1_rk = min((ds["ai_l1_map"].get(l1, 99) for l1 in l1s), default=99)
    ai_avoid = any(x in ds["ai_avoid"] for x in lids)

    # Check matched L3's tech vs non-tech for the winning AI rank
    matched_ai_lids = [x for x in lids if x in ds["ai_rank_map"]]
    matched_r1_tech = any(l3_info[x]["is_table_a"] for x in matched_ai_lids if ds["ai_rank_map"][x] == 1)
    matched_r1_nontech = any(not l3_info[x]["is_table_a"] for x in matched_ai_lids if ds["ai_rank_map"][x] == 1)
    matched_t3_tech = any(l3_info[x]["is_table_a"] for x in matched_ai_lids)
    matched_t3_nontech = any(not l3_info[x]["is_table_a"] for x in matched_ai_lids)

    # Transition checks across any matching L3 of this stock
    r2_to_r1 = any(ds["ai_rank_map"].get(x) == 1 and ds["prv_rank_map"].get(x) == 2 for x in lids)
    r2_to_r1_l1 = any(ds["ai_l1_map"].get(l1) == 1 and ds["prv_l1_map"].get(l1) == 2 for l1 in l1s)
    consec_r1 = any(ds["ai_rank_map"].get(x) == 1 and ds["prv_rank_map"].get(x) == 1 for x in lids)
    consec_t2 = any(ds["ai_rank_map"].get(x, 99) <= 2 and ds["prv_rank_map"].get(x, 99) <= 2 for x in lids)
    consec_t2_l1 = any(ds["ai_l1_map"].get(l1, 99) <= 2 and ds["prv_l1_map"].get(l1, 99) <= 2 for l1 in l1s)
    d1_first = any(ds["streak_l3"].get(x, 0) == 1 for x in lids) and ds["has_prev"]
    d2_exact = any(ds["streak_l3"].get(x, 0) == 2 for x in lids) and ds["has_prev2"]
    d3_plus = any(ds["streak_l3"].get(x, 0) >= 3 for x in lids)
    cnt4_ge3 = any(ds["cnt4_l3"].get(x, 0) >= 3 for x in lids) and ds["has_prev3"]
    new_r1 = any(ds["ai_rank_map"].get(x) == 1 and ds["prv_rank_map"].get(x, 99) != 1 for x in lids) and ds["has_prev"]
    climb_ai = any(ds["ai_rank_map"].get(x, 99) <= 2 and ds["prv_rank_map"].get(x, 99) == 3 for x in lids)

    # Dual Table A/B quantitative ranks
    ta_best = min((ds["ta_rk"].get(x, 99) for x in lids), default=99)
    tb_best = min((ds["tb_rk"].get(x, 99) for x in lids), default=99)
    tab_rk = min(ta_best, tb_best)
    tab_r2_r1 = any(
        (ds["ta_rk"].get(x) == 1 and ds["ta_prv_rk"].get(x) == 2)
        or (ds["tb_rk"].get(x) == 1 and ds["tb_prv_rk"].get(x) == 2)
        for x in lids
    )
    tab_climb_35 = any(
        (ds["ta_rk"].get(x, 99) <= 2 and 3 <= ds["ta_prv_rk"].get(x, 99) <= 5)
        or (ds["tb_rk"].get(x, 99) <= 2 and 3 <= ds["tb_prv_rk"].get(x, 99) <= 5)
        for x in lids
    )
    tab_consec_t2 = any(
        (ds["ta_rk"].get(x, 99) <= 2 and ds["ta_prv_rk"].get(x, 99) <= 2)
        or (ds["tb_rk"].get(x, 99) <= 2 and ds["tb_prv_rk"].get(x, 99) <= 2)
        for x in lids
    )

    return {
        "in_l3": in_l3, "has_rank_day": True,
        "is_table_a_stock": is_table_a_stock, "is_tech10_stock": is_tech10_stock,
        "ai_rank": ai_rk, "ai_l1_rank": ai_l1_rk, "ai_avoid": ai_avoid,
        "ai_r1": ai_rk == 1, "ai_top2": ai_rk <= 2, "ai_top3": ai_rk <= 3,
        "ai_r1_tech": matched_r1_tech, "ai_r1_nontech": matched_r1_nontech,
        "ai_top3_tech": matched_t3_tech, "ai_top3_nontech": matched_t3_nontech,
        "ai_l1_r1": ai_l1_rk == 1, "ai_l1_top2": ai_l1_rk <= 2, "ai_l1_top3": ai_l1_rk <= 3,
        "R2_to_R1": r2_to_r1, "R2_to_R1_L1": r2_to_r1_l1,
        "consec_r1_2d": consec_r1, "consec_top2_2d": consec_t2, "consec_top2_2d_L1": consec_t2_l1,
        "d1_first_top2": d1_first, "d2_exact_top2": d2_exact, "d3_plus_top2": d3_plus, "cnt4_ge3_top2": cnt4_ge3,
        "new_r1": new_r1, "climb_into_top2_ai": climb_ai,
        "tab_rk": tab_rk, "tab_r1": tab_rk == 1, "tab_top2": tab_rk <= 2, "tab_top3": tab_rk <= 3, "tab_top5": tab_rk <= 5,
        "tabA_top5": ta_best <= 5, "tabB_top5": tb_best <= 5,
        "tab_R2_to_R1": tab_r2_r1, "tab_climb_35_to_top2": tab_climb_35, "tab_consec_top2_2d": tab_consec_t2,
        "matched_l3_ids": "|".join(lids), "matched_l1s": "|".join(sorted(l1s)),
    }
