#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Earnings-Season Same-Chain Catalyst Propagation Radar (V2.1 118 Pools + 99% Next-Earnings Coverage)."""
from __future__ import annotations

import datetime as dt
import json
import os
from typing import Any
import pandas as pd

MASTER_JSON = "sim-portfolio/data/us_mainline_master/us_l3_core_pools_latest.json"
PRICES_PQ = "sim-portfolio/data/us_mainline_master/us_taxonomy_prices_1b_plus.parquet"
EARN_CAL_JSON = "sim-portfolio/data/us_jump_tracker_cache/nasdaq_earnings_cal.json"
OUT_JSON = "sim-portfolio/data/us_mainline_master/us_earnings_chain_radar_latest.json"
OUT_MD = "sim-portfolio/data/us_mainline_master/us_earnings_chain_radar_latest.md"

# Directed supply-chain propagation graph: upstream/bellwether pool -> downstream/linked pools
CHAIN_EDGES: dict[str, list[str]] = {
    "B04_L1A_HYP": ["B01_L1A_GPU", "B01_L1A_ASIC", "B01_L1A_ODM", "B01_L1A_SWCH", "B01_L1C_OPT", "B01_L1C_CPO", "B01_L1C_HBM", "B02_L1A_TURB", "B02_L1B_COOL", "B02_L1B_GRID", "B02_L1B_DCR", "B04_L1A_NEO"],
    "B01_L1A_GPU": ["B01_L1B_FND", "B01_L1C_HBM", "B01_L1A_INTER", "B01_L1A_ODM", "B01_L1C_OPT", "B01_L1C_CPO", "B01_L1C_COPP", "B01_L1D_PWR", "B02_L1B_COOL"],
    "B01_L1A_ASIC": ["B01_L1B_FND", "B01_L1C_HBM", "B01_L1A_INTER", "B01_L1C_OPT", "B01_L1A_ODM", "B01_L1B_MATL"],
    "B01_L1B_FND": ["B01_L1B_EUV", "B01_L1B_ETCH", "B01_L1B_METR", "B01_L1B_APKG", "B01_L1B_ATE", "B01_L1B_MATL"],
    "B01_L1C_HBM": ["B01_L1B_ETCH", "B01_L1B_APKG", "B01_L1B_ATE", "B01_L1C_NAND"],
    "B01_L1C_OPT": ["B01_L1C_CPO", "B01_L1C_COPP", "B01_L1A_SWCH"],
    "B02_L1A_TURB": ["B02_L1A_BTM", "B02_L1B_GRID", "B02_L1B_EPC", "B05_L1C_LNG", "B05_L1C_GAS"],
    "B02_L1A_NUC_IPP": ["B02_L1A_SMR", "B02_L1A_URAN", "B02_L1A_NUC_EQ", "B02_L1B_DCR"],
    "B02_L1A_SMR": ["B02_L1A_URAN", "B02_L1A_NUC_EQ"],
    "B02_L1B_DCR": ["B02_L1B_COOL", "B02_L1B_GRID", "B02_L1B_EPC", "B02_L1A_BTM", "B02_L1A_FC"],
    "B02_L1C_RCKT": ["B02_L1C_SAT", "B02_L1C_DRN"],
    "B02_L1D_AV": ["B02_L1D_ROBO", "B01_L1D_ANA"],
    "B03_L1A_GLP1": ["B03_L1B_CDMO", "B03_L1C_CGM", "B03_L1B_TOOL"],
    "B03_L1B_MRD": ["B03_L1B_TOOL", "B03_L1A_ONC_COM"],
    "B03_L1A_ONC_COM": ["B03_L1A_ADC", "B03_L1B_MRD", "B03_L1B_CDMO"],
    "B04_L1B_CYB": ["B04_L1B_EDGE", "B04_L1C_DATA"],
    "B04_L1C_SAAS": ["B04_L1C_AGNT", "B04_L1C_DATA", "B04_L1C_VERT"],
    "B05_L1B_COPP": ["B02_L1B_GRID", "B05_L1A_GOLD"],
    "B06_L1A_ECOM": ["B06_L1A_MOBI", "B07_L1A_PAY", "B04_L1D_AD"],
    "B07_L1A_CRYP": ["B04_L1A_MINE", "B07_L1A_FINT"],
}


def compute_recent_moves(pq_path: str) -> tuple[str, dict[str, dict]]:
    df = pd.read_parquet(pq_path)
    df["date"] = pd.to_datetime(df["date"])
    asof = str(df["date"].max().date())
    moves: dict[str, dict] = {}
    for tk, g in df.sort_values("date").groupby("ticker"):
        ac = g["adj_close"].dropna()
        if len(ac) < 6:
            continue
        r1 = (float(ac.iloc[-1]) / float(ac.iloc[-2]) - 1.0) * 100.0
        r5 = (float(ac.iloc[-1]) / float(ac.iloc[-6]) - 1.0) * 100.0
        moves[str(tk)] = {"ret_1d_pct": round(r1, 2), "ret_5d_pct": round(r5, 2)}
    return asof, moves


def main() -> None:
    with open(MASTER_JSON, encoding="utf-8") as f:
        master = json.load(f)
    stocks, pools = master["stocks"], master["pools"]
    asof_str, moves = compute_recent_moves(PRICES_PQ)
    asof_d = dt.date.fromisoformat(asof_str)
    today_d = dt.date.today()

    # Load recent 7d actual reporters from NASDAQ calendar cache
    recent_reporters: dict[str, str] = {}
    if os.path.exists(EARN_CAL_JSON):
        cal = json.load(open(EARN_CAL_JSON, encoding="utf-8"))
        for ds, tlist in cal.items():
            try:
                d0 = dt.date.fromisoformat(ds)
                if 0 <= (today_d - d0).days <= 10:
                    for t in tlist:
                        recent_reporters[str(t).upper()] = ds
            except Exception:
                continue

    # 1. Identify active catalysts: recent earnings reporters OR 5d move >= 8% / <= -8% (mcap >= 2B or held or 真一供)
    triggers: list[dict[str, Any]] = []
    for tk, s in stocks.items():
        mv = moves.get(tk) or {}
        r1, r5 = mv.get("ret_1d_pct"), mv.get("ret_5d_pct")
        rep_d = recent_reporters.get(tk)
        big_mv = (r5 is not None and abs(r5) >= 8.0) or (r1 is not None and abs(r1) >= 6.0)
        mc = float(s.get("mcap_b") or 0.0)
        if rep_d or (big_mv and (mc >= 5.0 or s.get("is_held") or s.get("supply_role_tag") == "真一供")):
            triggers.append({
                "ticker": tk, "pool_id": s["pool_id"], "pool_name": s["pool_name"],
                "mcap_b": s.get("mcap_b"), "role": s.get("supply_role_tag") or "",
                "reported_date": rep_d, "ret_1d_pct": r1, "ret_5d_pct": r5, "is_held": bool(s.get("is_held")),
            })
    triggers.sort(key=lambda x: (0 if x["reported_date"] else 1, -abs(float(x.get("ret_5d_pct") or 0.0))))

    # 2. Upcoming 30-day earnings schedule across all 118 pools
    upcoming_by_pool: dict[str, list[dict[str, Any]]] = {}
    upcoming_all: list[dict[str, Any]] = []
    for tk, s in stocks.items():
        ne = s.get("next_earnings_date")
        if not ne:
            continue
        try:
            ed = dt.date.fromisoformat(str(ne)[:10])
        except Exception:
            continue
        days_to = (ed - today_d).days
        if 0 <= days_to <= 30:
            item = {
                "ticker": tk, "earnings_date": str(ed), "days_to": days_to,
                "pool_id": s["pool_id"], "pool_name": s["pool_name"],
                "mcap_b": s.get("mcap_b"), "tier_tag": s.get("tier_tag"),
                "role": s.get("supply_role_tag") or "", "is_held": bool(s.get("is_held")),
                "v4_score": s.get("v4_score"), "ssot_tier": s.get("research_ssot_tier"),
            }
            upcoming_by_pool.setdefault(s["pool_id"], []).append(item)
            upcoming_all.append(item)
    upcoming_all.sort(key=lambda x: (x["days_to"], 0 if x["is_held"] else 1, -float(x.get("mcap_b") or 0.0)))

    # 3. Map triggers -> same-pool + downstream chain upcoming 30-day reporters
    propagations: list[dict[str, Any]] = []
    seen_pairs = set()
    for tr in triggers[:45]:
        src_pid = tr["pool_id"]
        linked_pids = [src_pid] + CHAIN_EDGES.get(src_pid, [])
        targets = []
        for lpid in linked_pids:
            for u in upcoming_by_pool.get(lpid, []):
                if u["ticker"] == tr["ticker"]:
                    continue
                targets.append({**u, "link_type": "同细池" if lpid == src_pid else "上下游传导"})
        targets.sort(key=lambda x: (x["days_to"], 0 if x["is_held"] else 1, -float(x.get("mcap_b") or 0.0)))
        if targets and (tr["ticker"], src_pid) not in seen_pairs:
            seen_pairs.add((tr["ticker"], src_pid))
            propagations.append({"trigger": tr, "upcoming_linked_count": len(targets), "upcoming_linked": targets[:12]})

    # 4. Held & T1/T2 upcoming 30d watchlist
    held_upcoming = [x for x in upcoming_all if x["is_held"] or x.get("ssot_tier") in ("T1", "T2")]

    out = {
        "generated_at": str(today_d), "prices_as_of": asof_str,
        "core_stocks_total": len(stocks),
        "next_earnings_covered": sum(1 for s in stocks.values() if s.get("next_earnings_date")),
        "recent_triggers_count": len(triggers),
        "upcoming_14d_count": sum(1 for x in upcoming_all if x["days_to"] <= 14),
        "upcoming_30d_count": len(upcoming_all),
        "held_and_t1t2_upcoming_30d": held_upcoming[:25],
        "propagations": propagations[:25],
        "upcoming_14d_top": [x for x in upcoming_all if x["days_to"] <= 14][:35],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = [
        f"# 美股财报季上下游自动传导雷达（{today_d} | 行情截至 {asof_str}）",
        f"覆盖 {len(stocks)} 只核心股（下次财报日覆盖 {out['next_earnings_covered']} 只），未来 14 天将发财报 {out['upcoming_14d_count']} 只，未来 30 天 {out['upcoming_30d_count']} 只，检出近期财报或异动传导链路 {len(propagations)} 条。",
        "",
        "## 一、近期异动或刚发财报标的 -> 未来 30 天同链条待发财报标的",
    ]
    for pr in propagations[:15]:
        t = pr["trigger"]
        mv_s = f"5日{t['ret_5d_pct']:+.1f}%" if t.get("ret_5d_pct") is not None else ""
        rep_s = f"已发财报({t['reported_date']})" if t.get("reported_date") else "异动触发"
        tgs = "、".join(f"{u['ticker']}({u['earnings_date']},{u['link_type']})" for u in pr["upcoming_linked"][:6])
        lines.append(f"- {t['ticker']} [{t['pool_name']}] {rep_s} {mv_s} -> 传导待发：{tgs}")
    lines.append("")
    lines.append("## 二、未来 14 天重点财报排期（含持仓与前沿小股）")
    for u in out["upcoming_14d_top"][:25]:
        h = "[持仓]" if u["is_held"] else ""
        lines.append(f"- {u['earnings_date']} ({u['days_to']}天后) {u['ticker']}{h} | {u['pool_name']} | {u.get('mcap_b')}B | {u.get('role')}")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ("generated_at", "prices_as_of", "core_stocks_total", "next_earnings_covered", "recent_triggers_count", "upcoming_14d_count", "upcoming_30d_count", "propagations") if k != "propagations"} | {"propagations_count": len(propagations)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
