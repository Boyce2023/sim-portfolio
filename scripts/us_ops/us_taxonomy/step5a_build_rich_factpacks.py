#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 5A: Assemble hard quantitative fact-packs (XBRL + fresh SSOT + full business summaries) for all 1,211 V2.1 stocks -> 14 shards."""
from __future__ import annotations

import json
import os
import pandas as pd

OUT_DIR = "sim-portfolio/data/us_mainline_master"
IN_DIR = os.path.join(OUT_DIR, "v22_rich_in")
MASTER_JSON = os.path.join(OUT_DIR, "us_l3_core_pools_latest.json")
PROFS_JSON = os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json")
GLOB_JSON = os.path.join(OUT_DIR, "global_v21_additions.json")
SSOT_JSON = "sim-portfolio/data/us_research_verdicts_ssot.json"
XBRL_MAIN = "sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_master_enriched_2009_2026.parquet"
XBRL_INC = "sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_incremental_post_20261109.parquet"


def _r(v, nd=1):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return round(float(v), nd)


def load_latest_xbrl(tks: set[str]) -> dict[str, dict]:
    cols = ["ticker", "end", "filed", "form", "rev", "ni", "rev_ttm", "ni_ttm", "opinc_ttm", "fcf_ttm", "sbc_ttm", "cash", "total_debt", "gm_q", "opm_q", "roic_ttm", "rev_yoy"]
    frames = []
    for p in (XBRL_MAIN, XBRL_INC):
        if not os.path.exists(p):
            continue
        avail = pd.read_parquet(p, columns=["ticker"]).columns
        schema_cols = pd.read_parquet(p, engine="pyarrow").columns if False else None
        import pyarrow.parquet as pq
        sc = set(pq.read_schema(p).names)
        use = [c for c in cols if c in sc]
        df = pd.read_parquet(p, columns=use)
        df["ticker"] = df["ticker"].astype(str).str.upper()
        df = df[df["ticker"].isin(tks)]
        if not df.empty:
            frames.append(df)
    if not frames:
        return {}
    big = pd.concat(frames, ignore_index=True)
    big["end_s"] = big["end"].astype(str)
    big = big.sort_values(["ticker", "end_s"]).drop_duplicates(subset=["ticker"], keep="last")
    out: dict[str, dict] = {}
    for _, row in big.iterrows():
        rev_ttm = row.get("rev_ttm")
        sbc_ttm = row.get("sbc_ttm")
        sbc_pct = _r(float(sbc_ttm) / float(rev_ttm) * 100.0, 1) if (pd.notna(sbc_ttm) and pd.notna(rev_ttm) and float(rev_ttm) > 0) else None
        out[str(row["ticker"])] = {
            "q_end": str(row.get("end_s") or "")[:10],
            "q_rev_b": _r(float(row["rev"]) / 1e9, 3) if pd.notna(row.get("rev")) else None,
            "q_ni_b": _r(float(row["ni"]) / 1e9, 3) if pd.notna(row.get("ni")) else None,
            "rev_ttm_b": _r(float(rev_ttm) / 1e9, 2) if pd.notna(rev_ttm) else None,
            "ni_ttm_b": _r(float(row["ni_ttm"]) / 1e9, 2) if pd.notna(row.get("ni_ttm")) else None,
            "fcf_ttm_b": _r(float(row["fcf_ttm"]) / 1e9, 2) if pd.notna(row.get("fcf_ttm")) else None,
            "sbc_ttm_b": _r(float(sbc_ttm) / 1e9, 2) if pd.notna(sbc_ttm) else None,
            "sbc_pct_rev": sbc_pct,
            "cash_b": _r(float(row["cash"]) / 1e9, 2) if pd.notna(row.get("cash")) else None,
            "debt_b": _r(float(row["total_debt"]) / 1e9, 2) if pd.notna(row.get("total_debt")) else None,
            "gm_q_pct": _r(float(row["gm_q"]) * 100.0, 1) if pd.notna(row.get("gm_q")) else None,
            "opm_q_pct": _r(float(row["opm_q"]) * 100.0, 1) if pd.notna(row.get("opm_q")) else None,
            "roic_ttm_pct": _r(float(row["roic_ttm"]) * 100.0, 1) if pd.notna(row.get("roic_ttm")) else None,
            "rev_yoy_pct": _r(float(row["rev_yoy"]) * 100.0, 1) if pd.notna(row.get("rev_yoy")) else None,
        }
    return out


def main() -> None:
    os.makedirs(IN_DIR, exist_ok=True)
    master = json.load(open(MASTER_JSON, encoding="utf-8"))
    profs = json.load(open(PROFS_JSON, encoding="utf-8"))
    glob_add = json.load(open(GLOB_JSON, encoding="utf-8"))["tickers"]
    ssot_raw = (json.load(open(SSOT_JSON, encoding="utf-8"))).get("tickers") or {}

    ssot_map = {}
    for k, v in ssot_raw.items():
        sym = k.replace("_", ".") if any(k.endswith(s) for s in ("_KS","_T","_HK","_AS","_PA","_DE","_SW","_L")) else k
        if sym == "SMIC": sym = "0981.HK"
        ssot_map[sym] = {
            "f9_tier": v.get("f9_tier"), "verdict": v.get("verdict"),
            "bear_downside_pct": v.get("bear_downside_pct"),
            "g_tier": v.get("g_tier"), "g_pct": v.get("g_pct"), "g_basis": v.get("g_basis"),
            "flags": (v.get("business_model_flags") or [])[:3],
            "bottleneck": (v.get("supply_bottleneck_summary") or "")[:300],
            "traps": (v.get("accounting_traps") or [])[:2],
        }

    stocks = master["stocks"]
    xbrl = load_latest_xbrl(set(stocks.keys()))
    print(f"Loaded XBRL latest for {len(xbrl)}/{len(stocks)} stocks | Fresh SSOT total={len(ssot_map)} (matched={sum(1 for t in stocks if t in ssot_map)})")

    # Group pools by book and split each book into 2 balanced shards (14 shards total: 7 for us [B01-B03], 7 for pick [B04-B07])
    by_book: dict[str, list[dict]] = {}
    for p in master["pools"].values():
        if p["count"] > 0:
            by_book.setdefault(p["book_id"], []).append(p)

    manifest = {"total_stocks": len(stocks), "us_shards": [], "pick_shards": []}
    for bk_id in sorted(by_book.keys()):
        plist = sorted(by_book[bk_id], key=lambda x: x["pool_id"])
        # Split into 2 shards for books with >= 130 stocks, else 2 for B04/B06/B07, 1 for B05
        tot_bk = sum(p["count"] for p in plist)
        n_parts = 3 if tot_bk >= 220 else (2 if tot_bk >= 120 else 1)
        buckets: list[list[dict]] = [[] for _ in range(n_parts)]
        bcnts = [0] * n_parts
        for p in plist:
            i_min = min(range(n_parts), key=lambda i: bcnts[i])
            buckets[i_min].append(p)
            bcnts[i_min] += p["count"]

        for idx, b_pools in enumerate(buckets, 1):
            sid = f"{bk_id}_S{idx}"
            rows = []
            for p in b_pools:
                for tk in p["tickers"]:
                    s = stocks[tk]
                    pr = profs.get(tk) or {}
                    ga = glob_add.get(tk) or {}
                    xb = xbrl.get(tk)
                    ss = ssot_map.get(tk)
                    rows.append({
                        "ticker": tk, "name": s.get("name"), "mcap_b": s.get("mcap_b"),
                        "tier_tag": s.get("tier_tag"), "region": s.get("listing_region"),
                        "is_held": bool(s.get("is_held")),
                        "pool_id": p["pool_id"], "pool_name": p["pool_name"], "l1_name": p["l1_name"],
                        "supply_role_tag": s.get("supply_role_tag"), "role_reason_cn": s.get("role_reason_cn"),
                        "loo_250d": s.get("loo_250d"), "loo_flag": s.get("loo_flag"),
                        "v4_score": s.get("v4_score"),
                        "next_earnings_date": s.get("next_earnings_date"),
                        "what_cn": s.get("what_it_does_cn"), "moat_cn": s.get("bottleneck_or_moat_cn"), "trap_cn": s.get("key_watch_or_trap_cn"),
                        "yf_metrics": {
                            "rev_b": pr.get("rev_b"), "fcf_b": pr.get("fcf_b"),
                            "gm_pct": s.get("gm_pct") if s.get("gm_pct") is not None else pr.get("gm_pct"),
                            "opm_pct": s.get("opm_pct") if s.get("opm_pct") is not None else pr.get("opm_pct"),
                            "rev_g_pct": s.get("rev_growth_pct") if s.get("rev_growth_pct") is not None else pr.get("rev_growth_pct"),
                            "pe_ttm": s.get("pe_ttm"), "ps_ttm": pr.get("ps_ttm"),
                        },
                        "xbrl": xb,
                        "ssot": ss,
                        "summary_en": (pr.get("business_summary") or ga.get("summary_en") or "")[:1100],
                    })
            fpath = os.path.join(IN_DIR, f"{sid}.json")
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump({"shard_id": sid, "book_id": bk_id, "pools": [p["pool_id"] for p in b_pools], "count": len(rows), "stocks": rows}, f, ensure_ascii=False, indent=2)
            entry = {"shard_id": sid, "book_id": bk_id, "count": len(rows), "pools_count": len(b_pools), "path": fpath}
            if bk_id in ("B01", "B02", "B03"):
                manifest["us_shards"].append(entry)
            else:
                manifest["pick_shards"].append(entry)
            print(f"  {sid:8s} ({bk_id}): {len(b_pools):2d} pools, {len(rows):3d} stocks")

    with open(os.path.join(OUT_DIR, "v22_rich_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Manifest saved: us={len(manifest['us_shards'])} shards ({sum(x['count'] for x in manifest['us_shards'])} stk) | pick={len(manifest['pick_shards'])} shards ({sum(x['count'] for x in manifest['pick_shards'])} stk)")


if __name__ == "__main__":
    main()
