#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 Step 3: Merge Asymmetric 101-Pool remaps + 0.3B-5B promoted frontier small-caps, slim MATURE_25B, run LOO."""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from taxonomy_blueprint_v2 import BOOKS_V2, POOL_MAP_V2, POOLS_V2

OUT_DIR = "sim-portfolio/data/us_mainline_master"
V2_OUT = os.path.join(OUT_DIR, "shards_v2_out")
PRICES_PQ = os.path.join(OUT_DIR, "us_taxonomy_prices_1b_plus.parquet")


def compute_loo_v2(pool_tickers: dict[str, list[str]], prices_df: pd.DataFrame) -> dict[str, dict]:
    piv = prices_df.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    rets = piv.pct_change(fill_method=None)
    spy_r = rets["SPY"] if "SPY" in rets.columns else pd.Series(0.0, index=rets.index)
    stats = {}
    for pid, tks in pool_tickers.items():
        pinfo = POOL_MAP_V2.get(pid)
        if not pinfo:
            continue
        etf = pinfo["bench_etf"]
        etf_r = rets[etf] if etf in rets.columns else spy_r
        bm = 0.5 * spy_r + 0.5 * etf_r if etf in rets.columns else spy_r
        avail = [t for t in tks if t in rets.columns]
        if pinfo["pool_type"] == "oligopoly" or len(avail) < 6:
            for tk in tks:
                if tk in rets.columns:
                    sub = pd.concat([rets[tk], etf_r, spy_r], axis=1).dropna().tail(250)
                    ce = float(sub.iloc[:, 0].corr(sub.iloc[:, 1])) if len(sub) >= 40 else None
                    cs = float(sub.iloc[:, 0].corr(sub.iloc[:, 2])) if len(sub) >= 40 else None
                    stats[tk] = {
                        "audit_mode": "oligopoly_segment_and_chain",
                        "corr_etf_250d": None if ce is None or np.isnan(ce) else round(ce, 3),
                        "corr_spy_250d": None if cs is None or np.isnan(cs) else round(cs, 3),
                        "loo_flag": "OLIGOPOLY_EXEMPT",
                    }
            continue
        ex_df = rets[avail].sub(bm, axis=0)
        ex250, ex120 = ex_df.tail(250), ex_df.tail(120)
        for tk in avail:
            others = [x for x in avail if x != tk]
            j250 = pd.concat([ex250[tk], ex250[others].mean(axis=1)], axis=1).dropna()
            j120 = pd.concat([ex120[tk], ex120[others].mean(axis=1)], axis=1).dropna()
            c250 = float(j250.iloc[:, 0].corr(j250.iloc[:, 1])) if len(j250) >= 60 else None
            c120 = float(j120.iloc[:, 0].corr(j120.iloc[:, 1])) if len(j120) >= 40 else None
            c250 = None if c250 is None or np.isnan(c250) else round(c250, 3)
            c120 = None if c120 is None or np.isnan(c120) else round(c120, 3)
            flag = "LOW_LOO_DECOUPLED_WATCH" if (c250 is not None and c120 is not None and c250 < 0.05 and c120 < 0.05) else "PASS"
            stats[tk] = {"audit_mode": "ecosystem_loo_ex_spy_etf", "loo_120d": c120, "loo_250d": c250, "loo_flag": flag}
    return stats


def main() -> None:
    with open(os.path.join(OUT_DIR, "us_l3_core_pools_latest.json"), encoding="utf-8") as f:
        v1 = json.load(f)
    with open(os.path.join(OUT_DIR, "us_universe_seed_1b_plus.json"), encoding="utf-8") as f:
        seed1b = json.load(f)["tickers"]
    with open(os.path.join(OUT_DIR, "frontier_03b_1b_seed.json"), encoding="utf-8") as f:
        seed03b = {r["sym"]: r for r in json.load(f)}
    with open(os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json"), encoding="utf-8") as f:
        profs = json.load(f)
    with open(os.path.join(OUT_DIR, "us_liquidity_20d_1b_plus.json"), encoding="utf-8") as f:
        liq = json.load(f)

    v1_stocks = v1["stocks"]
    core_v2: dict[str, dict[str, Any]] = {}
    slimmed_mature: list[str] = []
    base_mon = set(v1.get("base_monitor_tickers") or [])

    # 1. Process remap shards (1,454 V1 stocks)
    for sp in sorted(glob.glob(os.path.join(V2_OUT, "remap_*.json"))):
        with open(sp, encoding="utf-8") as f:
            obj = json.load(f)
        for st in obj.get("stocks") or []:
            tk = str(st.get("ticker") or "").strip().upper()
            if tk not in v1_stocks:
                continue
            base = dict(v1_stocks[tk])
            pid = st.get("pool_id") or ""
            if pid not in POOL_MAP_V2:
                continue
            pinfo = POOL_MAP_V2[pid]
            mc = float(base.get("mcap_b") or 0.0)
            is_exempt = bool(
                base.get("is_held")
                or base.get("is_global_core_node")
                or base.get("research_ssot_tier") in ("T1", "T2")
                or st.get("keep_even_if_below_25b")
            )
            # Asymmetric Slimming Rule: MATURE_25B pools drop <25B routine mid-caps out of Feishu into local DB monitor!
            if pinfo["pool_tier"] == "MATURE_25B" and mc < 25.0 and not is_exempt:
                slimmed_mature.append(tk)
                base_mon.add(tk)
                continue
            base.update({
                "book_id": pinfo["book_id"], "l1_id": pinfo["l1_id"], "l1_name": pinfo["l1_name"],
                "pool_id": pid, "pool_name": pinfo["pool_name"], "pool_type": pinfo["pool_type"], "pool_tier": pinfo["pool_tier"],
            })
            core_v2[tk] = base

    # 2. Process newly promoted 0.3B-5B frontier small-cap shards
    new_prom_03b, new_prom_1b5b = 0, 0
    for sp in sorted(glob.glob(os.path.join(V2_OUT, "smallcap_*.json"))):
        with open(sp, encoding="utf-8") as f:
            obj = json.load(f)
        for st in obj.get("stocks") or []:
            tk = str(st.get("ticker") or "").strip().upper()
            if not tk or tk in core_v2:
                continue
            if not st.get("promote"):
                base_mon.add(tk)
                continue
            pid = st.get("pool_id") or ""
            if pid not in POOL_MAP_V2 or POOL_MAP_V2[pid]["pool_tier"] != "FRONTIER_FINE":
                base_mon.add(tk)
                continue
            pinfo = POOL_MAP_V2[pid]
            s1 = seed1b.get(tk) or {}
            s0 = seed03b.get(tk) or {}
            p = profs.get(tk) or {}
            q = liq.get(tk) or {}
            mc = s1.get("mcap_b") or s0.get("mc_b") or p.get("mcap_yf_b")
            ttag = st.get("tier_tag") or ("PROMOTED_03B_1B" if (mc or 0) < 1.0 else "PROMOTED_1B_5B")
            if ttag == "PROMOTED_03B_1B":
                new_prom_03b += 1
            else:
                new_prom_1b5b += 1
            base_mon.discard(tk)
            core_v2[tk] = {
                "ticker": tk, "yf_symbol": tk, "name": s1.get("name") or s0.get("name") or tk,
                "mcap_b": mc, "px": q.get("last_close") or s1.get("px") or s0.get("px"),
                "country": s1.get("country") or s0.get("ctry") or p.get("country_yf") or "United States",
                "listing_region": s1.get("listing_region") or "US",
                "tradable_in_us_book": True, "is_global_core_node": False, "is_held": bool(s1.get("is_held")),
                "book_id": pinfo["book_id"], "l1_id": pinfo["l1_id"], "l1_name": pinfo["l1_name"],
                "pool_id": pid, "pool_name": pinfo["pool_name"], "pool_type": pinfo["pool_type"], "pool_tier": pinfo["pool_tier"],
                "tier_tag": ttag, "secondary_cross_chain": [],
                "what_it_does_cn": (st.get("what_it_does_cn") or "").strip(),
                "bottleneck_or_moat_cn": (st.get("bottleneck_or_moat_cn") or "").strip(),
                "key_watch_or_trap_cn": (st.get("key_watch_or_trap_cn") or "").strip(),
                "promote_reason_cn": (st.get("promote_reason_cn") or "").strip(),
                "pe_ttm": p.get("pe_ttm"), "pe_fwd": p.get("pe_fwd"), "gm_pct": p.get("gm_pct"),
                "opm_pct": p.get("opm_pct"), "rev_growth_pct": p.get("rev_growth_pct"),
                "next_earnings_date": p.get("next_earnings_date"), "avg_dvol_20d_m": q.get("avg_dvol_20d_m"),
                "ret_3m_pct": q.get("ret_3m_pct"), "ret_1y_pct": q.get("ret_1y_pct"),
                "v4_score": s1.get("v4_score"), "research_ssot_tier": s1.get("research_ssot_tier"),
                "research_ssot_verdict": s1.get("research_ssot_verdict"), "research_bear_downside_pct": s1.get("research_bear_downside_pct"),
            }

    # 3. LOO & Oligopoly verification
    pool_tickers: dict[str, list[str]] = defaultdict(list)
    for tk, d in core_v2.items():
        pool_tickers[d["pool_id"]].append(tk)
    prices_df = pd.read_parquet(PRICES_PQ)
    loo_stats = compute_loo_v2(pool_tickers, prices_df)
    decoupled = []
    for tk, st in loo_stats.items():
        if tk in core_v2:
            core_v2[tk].update(st)
            if st.get("loo_flag") == "LOW_LOO_DECOUPLED_WATCH":
                decoupled.append({"ticker": tk, "pool_id": core_v2[tk]["pool_id"], "loo_120d": st.get("loo_120d"), "loo_250d": st.get("loo_250d")})

    tier_order = {"GLOBAL_CORE_NODE": 1, "PROMOTED_1B_5B": 2, "PROMOTED_03B_1B": 3, "CORE_25B+": 4, "CORE_5B_25B": 5}
    pools_out: dict[str, dict[str, Any]] = {}
    for p in POOLS_V2:
        pid = p[0]
        tks = sorted(pool_tickers.get(pid, []), key=lambda t: (
            0 if core_v2[t].get("is_held") else tier_order.get(core_v2[t].get("tier_tag", ""), 6),
            -float(core_v2[t].get("mcap_b") or 0.0),
        ))
        pools_out[pid] = {
            **POOL_MAP_V2[pid], "count": len(tks), "tickers": tks,
            "promoted_1b_5b": [t for t in tks if core_v2[t]["tier_tag"] == "PROMOTED_1B_5B"],
            "promoted_03b_1b": [t for t in tks if core_v2[t]["tier_tag"] == "PROMOTED_03B_1B"],
            "global_nodes": [t for t in tks if core_v2[t]["tier_tag"] == "GLOBAL_CORE_NODE"],
            "held_tickers": [t for t in tks if core_v2[t].get("is_held")],
        }

    master = {
        "schema_version": "2.0.0_asymmetric",
        "generated_at": "2026-12-21",
        "owner": "pick", "co_owner": "us",
        "summary": {
            "books_count": len(BOOKS_V2),
            "total_defined_pools": len(POOLS_V2),
            "active_pools_count": sum(1 for v in pools_out.values() if int(v["count"]) > 0),
            "frontier_fine_pools": sum(1 for v in pools_out.values() if v["pool_tier"] == "FRONTIER_FINE" and int(v["count"]) > 0),
            "mature_25b_pools": sum(1 for v in pools_out.values() if v["pool_tier"] == "MATURE_25B" and int(v["count"]) > 0),
            "core_layer_count": len(core_v2),
            "promoted_1b_5b_count": sum(1 for v in core_v2.values() if v["tier_tag"] == "PROMOTED_1B_5B"),
            "promoted_03b_1b_count": sum(1 for v in core_v2.values() if v["tier_tag"] == "PROMOTED_03B_1B"),
            "global_core_nodes_count": sum(1 for v in core_v2.values() if v["tier_tag"] == "GLOBAL_CORE_NODE"),
            "slimmed_mature_5b_25b_count": len(slimmed_mature),
            "base_monitor_total_count": len(base_mon),
            "held_covered": sorted([tk for tk, v in core_v2.items() if v.get("is_held")]),
            "decoupled_watch_count": len(decoupled),
        },
        "books": BOOKS_V2, "pools": pools_out, "stocks": core_v2,
        "slimmed_mature_5b_25b_tickers": sorted(slimmed_mature),
        "base_monitor_tickers": sorted(base_mon),
    }

    with open(os.path.join(OUT_DIR, "us_l3_core_pools_latest.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "us_l3_review_parking_lot.json"), "w", encoding="utf-8") as f:
        json.dump({"updated_at": "2026-12-21", "slimmed_mature_5b_25b": sorted(slimmed_mature), "low_loo_decoupled_watch": decoupled}, f, ensure_ascii=False, indent=2)
    audit = {
        "audited_at": "2026-12-21",
        "ok": len(master["summary"]["held_covered"]) >= 10 and all(bool(v.get("what_it_does_cn")) for v in core_v2.values()),
        **master["summary"],
        "empty_pools": [pid for pid, v in pools_out.items() if int(v["count"]) == 0],
        "max_pool_size": max((int(v["count"]) for v in pools_out.values()), default=0),
    }
    with open(os.path.join(OUT_DIR, "us_core_pool_parity_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print("V2 ASYMMETRIC MERGE & AUDIT:", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
