#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.1 Step 3: Merge 9-Domain Pro Audit + 69 Global Leaders + True Tier-1/Hype Verdicts + FX USD + LOO Audit."""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from taxonomy_blueprint_v2 import BOOKS_V2, POOL_MAP_V2, POOLS_V2

OUT_DIR = "sim-portfolio/data/us_mainline_master"
AUDIT_OUT_DIR = os.path.join(OUT_DIR, "v21_audit_out")
PRICES_PQ = os.path.join(OUT_DIR, "us_taxonomy_prices_1b_plus.parquet")
SSOT_JSON = "sim-portfolio/data/us_research_verdicts_ssot.json"

SUFFIX_CUR = {
    ".T": "JPY", ".KS": "KRW", ".TW": "TWD", ".HK": "HKD",
    ".PA": "EUR", ".DE": "EUR", ".AS": "EUR", ".MI": "EUR", ".MC": "EUR",
    ".L": "GBP", ".SW": "CHF", ".ST": "SEK", ".CO": "DKK", ".AX": "AUD", ".SI": "SGD",
}
VALID_ROLES = {"真一供", "二供对照", "蹭概念警戒", "深研证伪"}


def compute_loo_v21(pool_tickers: dict[str, list[str]], prices_df: pd.DataFrame) -> dict[str, dict]:
    piv = prices_df.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    rets = piv.pct_change(fill_method=None)
    spy_r = rets["SPY"] if "SPY" in rets.columns else pd.Series(0.0, index=rets.index)
    stats: dict[str, dict] = {}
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
            if "." in tk:
                stats[tk] = {"audit_mode": "global_timezone_exempt", "loo_120d": None, "loo_250d": None, "loo_flag": "GLOBAL_TIMEZONE_EXEMPT"}
                continue
            others = [x for x in avail if x != tk and "." not in x]
            if not others:
                continue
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
        prev = json.load(f)
    with open(os.path.join(OUT_DIR, "global_v21_additions.json"), encoding="utf-8") as f:
        glob_add = json.load(f)
    with open(SSOT_JSON, encoding="utf-8") as f:
        ssot_raw = (json.load(f)).get("tickers") or {}

    fx = glob_add["fx_to_usd"]
    ssot_map = {}
    for k, v in ssot_raw.items():
        sym = k.replace("_", ".") if any(k.endswith(s) for s in ("_KS","_T","_HK","_AS","_PA","_DE","_SW","_L")) else k
        if sym == "SMIC": sym = "0981.HK"
        ssot_map[sym] = v

    prev_stocks = prev["stocks"]
    new_glob = glob_add["tickers"]
    base_mon = set(prev.get("base_monitor_tickers") or [])
    slimmed = set(prev.get("slimmed_mature_5b_25b_tickers") or [])
    dropped_dups: list[str] = []
    reassigned_cnt = 0

    core_v21: dict[str, dict[str, Any]] = {}
    pool_verdicts: dict[str, str] = {}

    for fp in sorted(glob.glob(os.path.join(AUDIT_OUT_DIR, "P*.json"))):
        with open(fp, encoding="utf-8") as f:
            obj = json.load(f)
        for k, v in (obj.get("pool_verdicts") or {}).items():
            if k in POOL_MAP_V2 and str(v or "").strip():
                pool_verdicts[k] = str(v).strip()
        for st in obj.get("stocks") or []:
            tk = str(st.get("ticker") or "").strip().upper()
            if not tk:
                continue
            action = str(st.get("action") or "KEEP").upper()
            old = prev_stocks.get(tk)
            ng = new_glob.get(tk)
            is_held = bool((old or {}).get("is_held"))
            is_glob = bool((old or {}).get("is_global_core_node") or ((ng or {}).get("tier_tag") == "GLOBAL_CORE_NODE"))
            if action == "DROP_DUPLICATE" and not is_held:
                dropped_dups.append(tk)
                continue
            if action == "SLIM_TO_BASE" and not is_held and not is_glob:
                slimmed.add(tk)
                base_mon.add(tk)
                continue
            pid = str(st.get("pool_id") or "").strip()
            if pid not in POOL_MAP_V2:
                continue
            pinfo = POOL_MAP_V2[pid]

            if old:
                rec = dict(old)
                if rec.get("pool_id") != pid:
                    reassigned_cnt += 1
                # FX-calibrate non-USD existing global nodes (idempotent: skip if already verified USD)
                if not rec.get("mcap_usd_verified"):
                    for suf, cur in SUFFIX_CUR.items():
                        if tk.endswith(suf) and rec.get("mcap_b"):
                            mc0 = float(rec["mcap_b"])
                            if cur in ("JPY", "KRW", "TWD", "HKD") and mc0 > 80.0:
                                rec["mcap_b"] = round(mc0 * fx.get(cur, 1.0), 2)
                                rec["mcap_usd_verified"] = True
                            break
            elif ng:
                ss = ssot_map.get(tk) or {}
                rec = {
                    "ticker": tk, "yf_symbol": tk, "name": ng.get("name") or tk,
                    "mcap_b": ng.get("mcap_b"), "px": ng.get("px"),
                    "country": ng.get("country") or ng.get("listing_region"),
                    "listing_region": ng.get("listing_region") or "US",
                    "tradable_in_us_book": ng.get("listing_region") in ("US", "US/AU"),
                    "is_global_core_node": ng.get("tier_tag") == "GLOBAL_CORE_NODE",
                    "is_held": False, "tier_tag": ng.get("tier_tag") or "GLOBAL_CORE_NODE",
                    "secondary_cross_chain": [],
                    "pe_ttm": ng.get("pe_ttm"), "pe_fwd": ng.get("pe_fwd"),
                    "gm_pct": ng.get("gm_pct"), "opm_pct": ng.get("opm_pct"),
                    "rev_growth_pct": ng.get("rev_growth_pct"),
                    "next_earnings_date": ng.get("next_earnings_date"),
                    "v4_score": None,
                    "research_ssot_tier": ss.get("f9_tier"),
                    "research_ssot_verdict": ss.get("verdict"),
                    "research_bear_downside_pct": ss.get("bear_downside_pct"),
                }
            else:
                continue

            # Enforce asymmetric MATURE_25B gate unless exempt
            mc_raw: Any = rec.get("mcap_b")
            mc = float(mc_raw) if isinstance(mc_raw, (int, float)) else 0.0
            is_exempt = bool(is_held or is_glob or rec.get("research_ssot_tier") in ("T1", "T2") or st.get("keep_even_if_below_25b"))
            if pinfo["pool_tier"] == "MATURE_25B" and mc < 25.0 and not is_exempt:
                slimmed.add(tk)
                base_mon.add(tk)
                continue

            # Apply upgraded Chinese text if provided
            for field in ("what_it_does_cn", "bottleneck_or_moat_cn", "key_watch_or_trap_cn"):
                val = str(st.get(field) or "").strip()
                if val:
                    rec[field] = val
            role_tag = str(st.get("supply_role_tag") or "").strip()
            if role_tag not in VALID_ROLES:
                role_tag = "二供对照"
            rec["supply_role_tag"] = role_tag
            rec["role_reason_cn"] = str(st.get("role_reason_cn") or "").strip()
            rec.update({
                "book_id": pinfo["book_id"], "l1_id": pinfo["l1_id"], "l1_name": pinfo["l1_name"],
                "pool_id": pid, "pool_name": pinfo["pool_name"], "pool_type": pinfo["pool_type"], "pool_tier": pinfo["pool_tier"],
            })
            base_mon.discard(tk)
            slimmed.discard(tk)
            core_v21[tk] = rec

    # Recompute LOO across all 118 pools
    pool_tickers: dict[str, list[str]] = defaultdict(list)
    for tk, d in core_v21.items():
        pool_tickers[d["pool_id"]].append(tk)
    prices_df = pd.read_parquet(PRICES_PQ)
    loo_stats = compute_loo_v21(pool_tickers, prices_df)
    decoupled = []
    for tk, st in loo_stats.items():
        if tk in core_v21:
            core_v21[tk].update(st)
            if st.get("loo_flag") == "LOW_LOO_DECOUPLED_WATCH":
                decoupled.append({"ticker": tk, "pool_id": core_v21[tk]["pool_id"], "loo_120d": st.get("loo_120d"), "loo_250d": st.get("loo_250d")})

    role_order = {"真一供": 1, "二供对照": 2, "蹭概念警戒": 3, "深研证伪": 4}
    pools_out: dict[str, dict[str, Any]] = {}
    for p in POOLS_V2:
        pid = p[0]
        tks = sorted(pool_tickers.get(pid, []), key=lambda t: (
            0 if core_v21[t].get("is_held") else role_order.get(core_v21[t].get("supply_role_tag", ""), 3),
            -float(core_v21[t].get("mcap_b") or 0.0),
        ))
        pools_out[pid] = {
            **POOL_MAP_V2[pid], "count": len(tks), "tickers": tks,
            "pool_verdict_cn": pool_verdicts.get(pid, ""),
            "promoted_1b_5b": [t for t in tks if core_v21[t]["tier_tag"] == "PROMOTED_1B_5B"],
            "promoted_03b_1b": [t for t in tks if core_v21[t]["tier_tag"] == "PROMOTED_03B_1B"],
            "global_nodes": [t for t in tks if core_v21[t]["tier_tag"] == "GLOBAL_CORE_NODE"],
            "held_tickers": [t for t in tks if core_v21[t].get("is_held")],
        }

    role_cnt = Counter(v.get("supply_role_tag") for v in core_v21.values())
    master = {
        "schema_version": "2.1.0_asymmetric_global",
        "generated_at": "2026-12-21",
        "owner": "pick", "co_owner": "us",
        "summary": {
            "books_count": len(BOOKS_V2),
            "total_defined_pools": len(POOLS_V2),
            "active_pools_count": sum(1 for v in pools_out.values() if int(v["count"]) > 0),
            "frontier_fine_pools": sum(1 for v in pools_out.values() if v["pool_tier"] == "FRONTIER_FINE" and int(v["count"]) > 0),
            "mature_25b_pools": sum(1 for v in pools_out.values() if v["pool_tier"] == "MATURE_25B" and int(v["count"]) > 0),
            "core_layer_count": len(core_v21),
            "promoted_1b_5b_count": sum(1 for v in core_v21.values() if v["tier_tag"] == "PROMOTED_1B_5B"),
            "promoted_03b_1b_count": sum(1 for v in core_v21.values() if v["tier_tag"] == "PROMOTED_03B_1B"),
            "global_core_nodes_count": sum(1 for v in core_v21.values() if v["tier_tag"] == "GLOBAL_CORE_NODE"),
            "supply_roles_breakdown": dict(role_cnt),
            "pools_with_verdict": sum(1 for v in pools_out.values() if v["pool_verdict_cn"]),
            "reassigned_count": reassigned_cnt,
            "dropped_duplicates": sorted(dropped_dups),
            "slimmed_mature_5b_25b_count": len(slimmed),
            "base_monitor_total_count": len(base_mon),
            "held_covered": sorted([tk for tk, v in core_v21.items() if v.get("is_held")]),
            "decoupled_watch_count": len(decoupled),
        },
        "books": BOOKS_V2, "pools": pools_out, "stocks": core_v21,
        "slimmed_mature_5b_25b_tickers": sorted(slimmed),
        "base_monitor_tickers": sorted(base_mon),
    }

    with open(os.path.join(OUT_DIR, "us_l3_core_pools_latest.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "us_l3_review_parking_lot.json"), "w", encoding="utf-8") as f:
        json.dump({"updated_at": "2026-12-21", "slimmed_mature_5b_25b": sorted(slimmed), "dropped_duplicates": sorted(dropped_dups), "low_loo_decoupled_watch": decoupled}, f, ensure_ascii=False, indent=2)
    audit = {
        "audited_at": "2026-12-21",
        "ok": len(master["summary"]["held_covered"]) >= 10 and all(bool(v.get("what_it_does_cn")) for v in core_v21.values()),
        **master["summary"],
        "empty_pools": [pid for pid, v in pools_out.items() if int(v["count"]) == 0],
        "max_pool_size": max((int(v["count"]) for v in pools_out.values()), default=0),
        "missing_desc_tickers": [tk for tk, v in core_v21.items() if not v.get("what_it_does_cn")],
    }
    with open(os.path.join(OUT_DIR, "us_core_pool_parity_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print("V2.1 MERGE & AUDIT:", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
