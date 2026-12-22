#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 Step 2A: Prepare remap shards (1,454 V1 stocks -> 101 V2 pools) + frontier small-cap shards (0.3B-5B)."""
from __future__ import annotations

import json
import os
from collections import defaultdict

OUT_DIR = "sim-portfolio/data/us_mainline_master"
SHARD_IN = os.path.join(OUT_DIR, "shards_v2_in")
os.makedirs(SHARD_IN, exist_ok=True)

FRONTIER_SECTORS = {"Technology", "Industrials", "Healthcare", "Health Care", "Energy", "Utilities", "Basic Materials", "Communication Services", "Telecommunications", "Miscellaneous"}
FORCE_1B5B_EVAL = {"QS", "BEAM", "NTLA", "MBLY", "PATH", "SOUN", "MARA", "GLXY", "ENPH", "RUN", "SEDG", "CRSP", "EDIT", "VERV", "LNTH", "NVTS", "WOLF", "INDI", "STEM", "MVST", "ARRY", "BTBT", "BTDR", "HIVE", "BITF", "CRCL", "AI", "BBAI"}


def main() -> None:
    with open(os.path.join(OUT_DIR, "us_l3_core_pools_latest.json"), encoding="utf-8") as f:
        v1 = json.load(f)
    with open(os.path.join(OUT_DIR, "us_universe_seed_1b_plus.json"), encoding="utf-8") as f:
        seed1b = json.load(f)["tickers"]
    with open(os.path.join(OUT_DIR, "frontier_03b_1b_seed.json"), encoding="utf-8") as f:
        seed03b = json.load(f)
    with open(os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json"), encoding="utf-8") as f:
        profs = json.load(f)
    with open(os.path.join(OUT_DIR, "us_liquidity_20d_1b_plus.json"), encoding="utf-8") as f:
        liq = json.load(f)

    v1_stocks = v1["stocks"]
    manifest = []

    # Queue A: Remap ALL 1,454 V1 stocks into the 101 V2 asymmetric pools (grouped by V1 book)
    by_bk = defaultdict(list)
    for tk, s in v1_stocks.items():
        by_bk[s["book_id"]].append({
            "ticker": tk, "name": s.get("name"), "v1_pool_id": s["pool_id"], "mcap_b": s.get("mcap_b"),
            "tier_tag": s.get("tier_tag"), "is_held": s.get("is_held"), "is_global_core_node": s.get("is_global_core_node"),
            "what_it_does_cn": s.get("what_it_does_cn"), "bottleneck_or_moat_cn": s.get("bottleneck_or_moat_cn"),
            "rev_growth_pct": s.get("rev_growth_pct"), "gm_pct": s.get("gm_pct"),
        })

    for bk in sorted(by_bk.keys()):
        arr = sorted(by_bk[bk], key=lambda x: (x["v1_pool_id"], -(x.get("mcap_b") or 0.0)))
        for idx in range(0, len(arr), 75):
            sub = arr[idx:idx + 75]
            sid = f"remap_{bk}_p{idx // 75 + 1:02d}"
            sp = os.path.join(SHARD_IN, f"{sid}.json")
            with open(sp, "w", encoding="utf-8") as f:
                json.dump({"shard_id": sid, "mode": "remap", "book_id": bk, "count": len(sub), "stocks": sub}, f, ensure_ascii=False, indent=2)
            manifest.append({"shard_id": sid, "mode": "remap", "book_id": bk, "count": len(sub), "path": sp})

    # Queue B: Deep-read ALL 0.3B-1B frontier small-caps + unpromoted 1B-5B frontier candidates (dvol >= 5M)
    small_cands = []
    seen_sm = set(v1_stocks.keys())
    # 1) 0.3B-1B new seed
    for r in seed03b:
        tk = r["sym"]
        if tk in seen_sm:
            continue
        p = profs.get(tk) or {}
        q = liq.get(tk) or {}
        if not p.get("business_summary"):
            continue
        seen_sm.add(tk)
        small_cands.append({
            "ticker": tk, "name": r.get("name") or tk, "mcap_b": r.get("mc_b") or p.get("mcap_yf_b"),
            "band": "03B_1B", "avg_dvol_20d_m": q.get("avg_dvol_20d_m") or r.get("dvol_m"),
            "sector_yf": p.get("sector_yf") or r.get("sec") or "", "industry_yf": p.get("industry_yf") or r.get("ind") or "",
            "business_summary": (p.get("business_summary") or "")[:650],
            "pe_ttm": p.get("pe_ttm"), "gm_pct": p.get("gm_pct"), "opm_pct": p.get("opm_pct"), "rev_growth_pct": p.get("rev_growth_pct"),
        })
    # 2) Unpromoted 1B-5B in frontier sectors with dvol >= 5M (or forced iconic list)
    for tk in v1.get("base_monitor_tickers") or []:
        if tk in seen_sm:
            continue
        s = seed1b.get(tk) or {}
        p = profs.get(tk) or {}
        q = liq.get(tk) or {}
        if not p.get("business_summary"):
            continue
        sec = p.get("sector_yf") or s.get("nasdaq_sector") or ""
        ind = p.get("industry_yf") or s.get("nasdaq_industry") or ""
        dvol = q.get("avg_dvol_20d_m") or 0.0
        # Skip routine regional banks/REITs/clinical-stage micro-biotech unless high liquidity >=20M or forced
        is_bio_noise = ("Biotech" in ind or "Pharmaceutical" in ind) and dvol < 20.0 and tk not in FORCE_1B5B_EVAL
        if tk in FORCE_1B5B_EVAL or (sec in FRONTIER_SECTORS and dvol >= 8.0 and not is_bio_noise):
            seen_sm.add(tk)
            small_cands.append({
                "ticker": tk, "name": s.get("name") or tk, "mcap_b": s.get("mcap_b") or p.get("mcap_yf_b"),
                "band": "1B_5B", "avg_dvol_20d_m": dvol,
                "sector_yf": sec, "industry_yf": ind,
                "business_summary": (p.get("business_summary") or "")[:650],
                "pe_ttm": p.get("pe_ttm"), "gm_pct": p.get("gm_pct"), "opm_pct": p.get("opm_pct"), "rev_growth_pct": p.get("rev_growth_pct"),
            })

    small_cands.sort(key=lambda x: (str(x["sector_yf"]), -float(x.get("avg_dvol_20d_m") or 0.0)))
    for idx in range(0, len(small_cands), 60):
        sub = small_cands[idx:idx + 60]
        sid = f"smallcap_p{idx // 60 + 1:02d}"
        sp = os.path.join(SHARD_IN, f"{sid}.json")
        with open(sp, "w", encoding="utf-8") as f:
            json.dump({"shard_id": sid, "mode": "smallcap", "book_id": "ALL", "count": len(sub), "stocks": sub}, f, ensure_ascii=False, indent=2)
        manifest.append({"shard_id": sid, "mode": "smallcap", "book_id": "ALL", "count": len(sub), "path": sp})

    with open(os.path.join(OUT_DIR, "shards_v2_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"total_shards": len(manifest), "remap_shards": sum(1 for x in manifest if x["mode"] == "remap"), "smallcap_shards": sum(1 for x in manifest if x["mode"] == "smallcap"), "smallcap_candidates": len(small_cands), "shards": manifest}, f, ensure_ascii=False, indent=2)
    print(f"V2 shards ready: total={len(manifest)} (remap={sum(1 for x in manifest if x['mode']=='remap')}, smallcap={sum(1 for x in manifest if x['mode']=='smallcap')}, smallcap_cands={len(small_cands)})")


if __name__ == "__main__":
    main()
