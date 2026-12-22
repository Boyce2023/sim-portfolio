#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3: Merge all deep analyst shards, run Dual-Track LOO/Oligopoly audit, write master SSOT."""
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
from taxonomy_blueprint import BOOK_MAP, BOOKS, POOL_MAP, POOLS

OUT_DIR = "sim-portfolio/data/us_mainline_master"
SHARD_OUT = os.path.join(OUT_DIR, "shards_out")
PRICES_PQ = os.path.join(OUT_DIR, "us_taxonomy_prices_1b_plus.parquet")


def compute_loo_for_pools(pool_tickers: dict[str, list[str]], prices_df: pd.DataFrame) -> dict[str, dict]:
    """Compute 120d & 250d LOO excess correlation subtracting SPY + sector ETF for ecosystem pools."""
    piv = prices_df.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    rets = piv.pct_change(fill_method=None)
    spy_r = rets["SPY"] if "SPY" in rets.columns else pd.Series(0.0, index=rets.index)

    stats = {}
    for pid, tks in pool_tickers.items():
        pinfo = POOL_MAP.get(pid)
        if not pinfo:
            continue
        bench_etf = pinfo["bench_etf"]
        etf_r = rets[bench_etf] if bench_etf in rets.columns else spy_r
        # Excess return subtracting 50% SPY + 50% Sector ETF (or pure SPY if ETF missing)
        bm = 0.5 * spy_r + 0.5 * etf_r if bench_etf in rets.columns else spy_r
        avail = [t for t in tks if t in rets.columns]

        if pinfo["pool_type"] == "oligopoly" or len(avail) < 6:
            # Oligopoly pools: NEVER intra-pool LOO kickout; compute correlation vs sector ETF & L1 peers
            for tk in tks:
                if tk in rets.columns:
                    sub_r = pd.concat([rets[tk], etf_r, spy_r], axis=1).dropna().tail(250)
                    c_etf = float(sub_r.iloc[:, 0].corr(sub_r.iloc[:, 1])) if len(sub_r) >= 40 else None
                    c_spy = float(sub_r.iloc[:, 0].corr(sub_r.iloc[:, 2])) if len(sub_r) >= 40 else None
                    stats[tk] = {
                        "audit_mode": "oligopoly_segment_and_chain",
                        "corr_etf_250d": None if c_etf is None or np.isnan(c_etf) else round(c_etf, 3),
                        "corr_spy_250d": None if c_spy is None or np.isnan(c_spy) else round(c_spy, 3),
                        "loo_flag": "OLIGOPOLY_EXEMPT",
                    }
            continue

        # Ecosystem pool (>=6 stocks): true LOO excess correlation subtracting bm
        ex_df = rets[avail].sub(bm, axis=0)
        ex_250 = ex_df.tail(250)
        ex_120 = ex_df.tail(120)
        for tk in avail:
            others = [x for x in avail if x != tk]
            p250 = ex_250[others].mean(axis=1)
            p120 = ex_120[others].mean(axis=1)
            j250 = pd.concat([ex_250[tk], p250], axis=1).dropna()
            j120 = pd.concat([ex_120[tk], p120], axis=1).dropna()
            c250 = float(j250.iloc[:, 0].corr(j250.iloc[:, 1])) if len(j250) >= 60 else None
            c120 = float(j120.iloc[:, 0].corr(j120.iloc[:, 1])) if len(j120) >= 40 else None
            c250 = None if c250 is None or np.isnan(c250) else round(c250, 3)
            c120 = None if c120 is None or np.isnan(c120) else round(c120, 3)
            flag = "PASS"
            if c250 is not None and c120 is not None and c250 < 0.05 and c120 < 0.05:
                flag = "LOW_LOO_DECOUPLED_WATCH"
            stats[tk] = {"audit_mode": "ecosystem_loo_ex_spy_etf", "loo_120d": c120, "loo_250d": c250, "loo_flag": flag}
    return stats


def main() -> None:
    with open(os.path.join(OUT_DIR, "us_universe_seed_1b_plus.json"), encoding="utf-8") as f:
        seed = json.load(f)["tickers"]
    with open(os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json"), encoding="utf-8") as f:
        profs = json.load(f)
    with open(os.path.join(OUT_DIR, "us_liquidity_20d_1b_plus.json"), encoding="utf-8") as f:
        liq = json.load(f)
    with open(os.path.join(OUT_DIR, "base_1b_5b_monitor_only.json"), encoding="utf-8") as f:
        base_only = json.load(f)

    # Load all analyst shard outputs
    merged: dict[str, dict[str, Any]] = {}
    dup_cnt = 0
    for sp in sorted(glob.glob(os.path.join(SHARD_OUT, "*.json"))):
        with open(sp, encoding="utf-8") as f:
            obj = json.load(f)
        for st in obj.get("stocks") or []:
            tk = str(st.get("ticker") or "").strip().upper()
            if not tk:
                continue
            if tk in merged:
                dup_cnt += 1
                continue
            pid = st.get("pool_id") or "UNASSIGNED_PARKING"
            if pid not in POOL_MAP and pid != "UNASSIGNED_PARKING":
                pid = "UNASSIGNED_PARKING"
            bk = POOL_MAP[pid]["book_id"] if pid in POOL_MAP else (st.get("book_id") or "PARKING")
            s = seed.get(tk) or {}
            p = profs.get(tk) or {}
            q = liq.get(tk) or {}
            merged[tk] = {
                **s,
                "book_id": bk,
                "l1_id": POOL_MAP[pid]["l1_id"] if pid in POOL_MAP else "",
                "l1_name": POOL_MAP[pid]["l1_name"] if pid in POOL_MAP else "",
                "pool_id": pid,
                "pool_name": POOL_MAP[pid]["pool_name"] if pid in POOL_MAP else "待分拣暂存",
                "pool_type": POOL_MAP[pid]["pool_type"] if pid in POOL_MAP else "parking",
                "tier_tag": st.get("tier_tag") or ("GLOBAL_CORE_NODE" if s.get("is_global_core_node") else "CORE_5B_25B"),
                "secondary_cross_chain": st.get("secondary_cross_chain") or [],
                "what_it_does_cn": (st.get("what_it_does_cn") or "").strip(),
                "bottleneck_or_moat_cn": (st.get("bottleneck_or_moat_cn") or "").strip(),
                "key_watch_or_trap_cn": (st.get("key_watch_or_trap_cn") or "").strip(),
                "promote_reason_cn": (st.get("promote_reason_cn") or "").strip(),
                "mcap_b": s.get("mcap_b") or p.get("mcap_yf_b"),
                "pe_ttm": p.get("pe_ttm"),
                "pe_fwd": p.get("pe_fwd"),
                "gm_pct": p.get("gm_pct"),
                "opm_pct": p.get("opm_pct"),
                "rev_growth_pct": p.get("rev_growth_pct"),
                "next_earnings_date": p.get("next_earnings_date"),
                "avg_dvol_20d_m": q.get("avg_dvol_20d_m"),
                "ret_3m_pct": q.get("ret_3m_pct"),
                "ret_1y_pct": q.get("ret_1y_pct"),
            }

    # Group core tickers by pool_id (CORE_25B+, CORE_5B_25B, PROMOTED_1B_5B, GLOBAL_CORE_NODE)
    CORE_TAGS = {"CORE_25B+", "CORE_5B_25B", "PROMOTED_1B_5B", "GLOBAL_CORE_NODE"}
    pool_tickers = defaultdict(list)
    parking_list = []
    for tk, d in merged.items():
        if d["pool_id"] == "UNASSIGNED_PARKING":
            parking_list.append({"ticker": tk, "mcap_b": d.get("mcap_b"), "what_it_does_cn": d.get("what_it_does_cn"), "reason": "unassigned_by_analyst"})
        elif d["tier_tag"] in CORE_TAGS:
            pool_tickers[d["pool_id"]].append(tk)

    prices_df = pd.read_parquet(PRICES_PQ)
    loo_stats = compute_loo_for_pools(pool_tickers, prices_df)
    decoupled = []
    for tk, st in loo_stats.items():
        if tk in merged:
            merged[tk].update(st)
            if st.get("loo_flag") == "LOW_LOO_DECOUPLED_WATCH":
                decoupled.append({"ticker": tk, "pool_id": merged[tk]["pool_id"], "loo_120d": st.get("loo_120d"), "loo_250d": st.get("loo_250d")})

    # Assemble canonical hierarchical master JSON
    pools_out: dict[str, dict] = {}
    for p in POOLS:
        pid = p[0]
        tks = sorted(pool_tickers.get(pid, []), key=lambda t: (
            0 if merged[t].get("is_held") else (1 if merged[t]["tier_tag"] == "GLOBAL_CORE_NODE" else (2 if merged[t]["tier_tag"] == "PROMOTED_1B_5B" else 3)),
            -float(merged[t].get("mcap_b") or 0.0),
        ))
        pools_out[pid] = {
            **POOL_MAP[pid],
            "count": len(tks),
            "tickers": tks,
            "promoted_1b_5b": [t for t in tks if merged[t]["tier_tag"] == "PROMOTED_1B_5B"],
            "global_nodes": [t for t in tks if merged[t]["tier_tag"] == "GLOBAL_CORE_NODE"],
            "held_tickers": [t for t in tks if merged[t].get("is_held")],
        }

    core_all = {tk: d for tk, d in merged.items() if d["tier_tag"] in CORE_TAGS and d["pool_id"] != "UNASSIGNED_PARKING"}
    base_mon = {tk: d for tk, d in merged.items() if d["tier_tag"] == "BASE_1B_5B_MONITOR"}
    for b in base_only:
        if b["ticker"] not in core_all and b["ticker"] not in base_mon:
            base_mon[b["ticker"]] = b

    master = {
        "schema_version": "1.0.0",
        "generated_at": "2026-12-21",
        "owner": "pick",
        "co_owner": "us",
        "summary": {
            "books_count": len(BOOKS),
            "pools_count": sum(1 for v in pools_out.values() if int(v["count"]) > 0),
            "core_layer_count": len(core_all),
            "promoted_1b_5b_count": sum(1 for v in core_all.values() if v["tier_tag"] == "PROMOTED_1B_5B"),
            "global_core_nodes_count": sum(1 for v in core_all.values() if v["tier_tag"] == "GLOBAL_CORE_NODE"),
            "base_1b_5b_monitor_count": len(base_mon),
            "held_covered": sorted([tk for tk, v in core_all.items() if v.get("is_held")]),
            "decoupled_watch_count": len(decoupled),
            "duplicates_skipped": dup_cnt,
        },
        "books": BOOKS,
        "pools": pools_out,
        "stocks": core_all,
        "base_monitor_tickers": sorted(base_mon.keys()),
    }

    with open(os.path.join(OUT_DIR, "us_l3_core_pools_latest.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "us_l3_review_parking_lot.json"), "w", encoding="utf-8") as f:
        json.dump({"updated_at": "2026-12-21", "unassigned": parking_list, "low_loo_decoupled_watch": decoupled}, f, ensure_ascii=False, indent=2)
    ov_path = os.path.join(OUT_DIR, "buwen_us_overrides.json")
    if not os.path.exists(ov_path):
        with open(ov_path, "w", encoding="utf-8") as f:
            json.dump({"updated_at": "2026-12-21", "manual_promotions": [], "manual_vetoes": [], "reassignments": {}, "blue_underlined_by_pool": {}}, f, ensure_ascii=False, indent=2)
    audit = {
        "audited_at": "2026-12-21",
        "ok": len(master["summary"]["held_covered"]) >= 10 and dup_cnt == 0 and all(bool(v.get("what_it_does_cn")) for v in core_all.values()),
        **master["summary"],
        "missing_descriptions": [tk for tk, v in core_all.items() if not v.get("what_it_does_cn")][:20],
        "empty_pools": [pid for pid, v in pools_out.items() if v["count"] == 0],
    }
    with open(os.path.join(OUT_DIR, "us_core_pool_parity_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print("STEP 3 MERGE & LOO AUDIT:", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
