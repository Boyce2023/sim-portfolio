"""US Step-5 Three-Table Sector Monitor + 4 Style Seesaw Radar (slow-book safe)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from us_sector_monitor_core import ROOT, compute_seesaws, load_equity_metrics, load_holdings_ssot_catalysts, load_series_returns

POOLS_PATH = ROOT / "sim-portfolio/data/us_mainline_master/us_l3_core_pools_latest.json"
OUT_JSON = ROOT / "sim-portfolio/data/us_mainline_master/us_sector_monitor_latest.json"
BENCH_SERIES = ["SPY", "QQQ", "SMH", "IGV", "CIBR", "XLV", "XBI", "XLI", "XLU", "XLE", "XLP", "XLY", "XLF", "GDX", "COPX", "ARKK", "TNX", "VIX", "GC_F", "BZ_F", "BAMLH0A0HYM2"]
TECH_BOOKS = {"B01", "B04"}


def _load_master_pools() -> tuple[str, list[dict[str, Any]]]:
    raw = json.loads(POOLS_PATH.read_text(encoding="utf-8"))
    pools_raw = raw.get("pools") or {}
    items = list(pools_raw.values()) if isinstance(pools_raw, dict) else list(pools_raw)
    out: list[dict[str, Any]] = []
    for p in items:
        tks = [str(x["ticker"] if isinstance(x, dict) else x).upper() for x in (p.get("tickers") or [])]
        if not tks:
            continue
        bk = str(p.get("book_id") or "")
        ptype = str(p.get("pool_type") or ("oligopoly" if len(tks) <= 5 else "ecosystem"))
        bucket = "oligopoly" if ptype == "oligopoly" else ("tech" if bk in TECH_BOOKS else "non_tech")
        out.append({"pool_id": str(p["pool_id"]), "book_id": bk, "l1_name": str(p.get("l1_name") or ""), "name": str(p.get("pool_name") or p.get("name") or ""), "bucket": bucket, "bench": str(p.get("bench_etf") or "SPY"), "tickers": tks, "global_nodes": [str(g).upper() for g in (p.get("global_nodes") or [])], "promoted": [str(g).upper() for g in (p.get("promoted_1b_5b") or [])]})
    return "pick_master_live", out


def _score_pool(pool: dict[str, Any], eq: dict[str, dict[str, float]], ser: dict[str, dict[str, float]], held: dict[str, float], ssot: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tks = [t for t in pool["tickers"] if t in eq]
    spy, bch = ser.get("SPY", {}), ser.get(pool["bench"], ser.get("SPY", {}))
    row: dict[str, Any] = {"pool_id": pool["pool_id"], "book_id": pool["book_id"], "name": pool["name"], "bench": pool["bench"], "n_priced": len(tks), "n_total": len(pool["tickers"]), "held": [f"{t}({held[t]}%)" for t in pool["tickers"] if t in held], "n_global": len(pool["global_nodes"]), "n_promoted": len(pool["promoted"])}
    for lb in (5, 20, 60):
        k = f"r{lb}d"
        vals = [eq[t][k] for t in tks if k in eq[t]]
        if vals:
            avg = sum(vals) / len(vals)
            row[f"ex_spy_{lb}d"] = round(avg - spy.get(k, 0.0), 2)
            row[f"ex_bch_{lb}d"] = round(avg - bch.get(k, 0.0), 2)
    vr = [eq[t]["vol_ratio_5v20"] for t in tks if "vol_ratio_5v20" in eq[t]]
    if vr:
        row["vol_ratio"] = round(sum(vr) / len(vr), 2)
    row["t1_t2_cnt"] = sum(1 for t in pool["tickers"] if str(ssot.get(t, {}).get("f9_tier", "")) in ("T1", "T2"))
    row["t4_cnt"] = sum(1 for t in pool["tickers"] if str(ssot.get(t, {}).get("f9_tier", "")) == "T4")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="US Step-5 Three-Table Sector Monitor + 4 Style Seesaws")
    ap.add_argument("--dry-run", action="store_true", help="Print compact summary without writing output JSON")
    args = ap.parse_args()

    mode, pools = _load_master_pools()
    all_tks = sorted({t for p in pools for t in p["tickers"]} | {"GOOG", "META", "AMZN", "MSFT", "ORCL"})
    ser_as_of, ser = load_series_returns(BENCH_SERIES)
    eq_as_of, eq = load_equity_metrics(all_tks)
    held, ssot, catalysts = load_holdings_ssot_catalysts()

    table_a = sorted([_score_pool(p, eq, ser, held, ssot) for p in pools if p["bucket"] == "tech"], key=lambda x: -float(x.get("ex_spy_20d", -999.0)))
    table_b = sorted([_score_pool(p, eq, ser, held, ssot) for p in pools if p["bucket"] == "non_tech"], key=lambda x: -float(x.get("ex_spy_20d", -999.0)))
    table_c_pools = sorted([_score_pool(p, eq, ser, held, ssot) for p in pools if p["bucket"] == "oligopoly"], key=lambda x: -float(x.get("ex_spy_20d", -999.0)))
    oligo_nodes = [{"pool_id": p["pool_id"], "pool": p["name"], "tk": t, "is_global": t in p["global_nodes"], "px": eq.get(t, {}).get("px"), "ex_spy_5d": round(eq[t]["r5d"] - ser.get("SPY", {}).get("r5d", 0.0), 2) if t in eq and "r5d" in eq[t] else None, "ex_spy_20d": round(eq[t]["r20d"] - ser.get("SPY", {}).get("r20d", 0.0), 2) if t in eq and "r20d" in eq[t] else None, "held_w": held.get(t, 0.0), "f9": ssot.get(t, {}).get("f9_tier"), "bear_dd": ssot.get(t, {}).get("bear_downside_pct"), "g_tier": ssot.get(t, {}).get("g_tier")} for p in pools if p["bucket"] == "oligopoly" for t in p["tickers"]]

    payload = {"generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S+08:00"), "mode": mode, "as_of_eq": eq_as_of, "as_of_series": ser_as_of, "slow_book_guard": "FUNDAMENTAL_ONLY_NO_MA_STOP_D8_PEG_G1_G4", "counts": {"table_a_tech": len(table_a), "table_b_non_tech": len(table_b), "table_c_oligopoly_pools": len(table_c_pools), "table_c_oligopoly_nodes": len(oligo_nodes), "priced_unique": len(eq)}, "macro": {k: ser.get(k, {}) for k in ("SPY", "QQQ", "TNX", "VIX", "GC_F", "BZ_F", "BAMLH0A0HYM2")}, "style_seesaws": compute_seesaws(ser, eq), "table_a_tech": table_a, "table_b_non_tech": table_b, "table_c_oligopoly_pools": table_c_pools, "table_c_oligopoly_nodes": oligo_nodes, "upcoming_catalysts_cnt": len(catalysts)}
    if not args.dry_run:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {"mode": mode, "as_of": eq_as_of, "counts": payload["counts"], "seesaws_20d": {x["id"]: x.get("spread_20d_pp") for x in payload["style_seesaws"]}, "top3_a_tech": [(x["pool_id"], x["name"], x.get("ex_spy_20d")) for x in table_a[:3]], "top3_b_nontech": [(x["pool_id"], x["name"], x.get("ex_spy_20d")) for x in table_b[:3]], "top3_c_oligo": [(x["pool_id"], x["name"], x.get("ex_spy_20d")) for x in table_c_pools[:3]]}
    print(json.dumps(summary, ensure_ascii=False)[:1950])
    return 0


if __name__ == "__main__":
    sys.exit(main())
