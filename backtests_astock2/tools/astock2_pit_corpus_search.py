#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Local PIT hybrid search LOCATOR (never replaces full original text) for 2Y ZSXQ/TGB/Policy.

P0 Zero-Loss Guard: search hits are locators only; always fetch full untruncated text via
--get-full <doc_id> or directly from source parquets before drawing research conclusions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("POLARS_MAX_THREADS", "2")
assert "yfinance" not in sys.modules, "D12 VIOLATION"

import polars as pl

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
LOCAL_SEARCH_PY = ROOT / "infra/local_hybrid_search.py"
ZSXQ_PQ = ROOT / "sim-portfolio/data/zsxq_unified_ssot_pit.parquet"
TGB_PQ = ROOT / "sim-portfolio/data/tgb_kol_market_theme_views.parquet"
POLICY_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet"

BENCH_CASES: list[tuple[str, str, tuple[str, ...]]] = [
    ("人形机器人", "人形机器人 丝杠 减速器 灵巧手 腱绳 量产", ("人形机器人", "丝杠", "减速器")),
    ("光模块CPO", "光模块 CPO 1.6T 算力 铜缆 高速连接器 涨价", ("光模块", "CPO")),
    ("消费酒店零售", "酒店 餐饮 免税 旅游 商超 调改 消费复苏", ("酒店餐饮", "商超调改")),
    ("商业航天卫星", "商业航天 低轨卫星 火箭 发射 组网 招标", ("商业航天", "低轨卫星")),
    ("核聚变电网", "可控核聚变 核电 特高压 变压器 电网设备", ("核聚变", "特高压")),
]


def _load_search_engine(chunk_size: int = 512) -> Any:
    spec = importlib.util.spec_from_file_location("local_hybrid_search", LOCAL_SEARCH_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {LOCAL_SEARCH_PY}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.IsolatedLocalSearch("ashare", "astock2_community_policy", chunk_size=chunk_size)


def collect_2y_corpus(start_date: str = "2025-01-01", zsxq_limit: int = 12000) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    if POLICY_PQ.exists():
        pol = (
            pl.scan_parquet(POLICY_PQ)
            .filter(pl.col("event_date").cast(pl.String) >= start_date)
            .select(["master_id", "event_date", "speaker_or_body", "title_or_occasion", "named_sectors_joined", "quotes_joined"])
            .collect(engine="streaming")
        )
        for r in pol.iter_rows(named=True):
            dt = str(r["event_date"] or "")[:10]
            title = f"{r['speaker_or_body'] or ''}: {r['title_or_occasion'] or ''}".strip(": ")
            txt = f"{title}。行业：{r['named_sectors_joined'] or ''}。原文：{str(r['quotes_joined'] or '')}"
            docs.append({"doc_id": f"pol_{r['master_id']}", "source": "policy", "pit_date": dt, "title": title[:120], "text": txt})

    if TGB_PQ.exists():
        tgb = (
            pl.scan_parquet(TGB_PQ)
            .filter(pl.col("pub_dt").cast(pl.String) >= start_date)
            .select(["pid", "kol", "pub_dt", "theme_views_json"])
            .collect(engine="streaming")
        )
        for r in tgb.iter_rows(named=True):
            dt = str(r["pub_dt"] or "")[:10]
            raw_v = str(r["theme_views_json"] or "")
            if len(raw_v) < 8:
                continue
            docs.append({
                "doc_id": f"tgb_{r['pid']}",
                "source": "tgb",
                "pit_date": dt,
                "title": f"TGB:{r['kol'] or ''}({dt})",
                "text": raw_v[:480],
            })

    if ZSXQ_PQ.exists() and zsxq_limit > 0:
        zs_base = (
            pl.scan_parquet(ZSXQ_PQ)
            .filter(
                (pl.col("eod_trade_date").cast(pl.String) >= start_date)
                & pl.col("is_cluster_head")
                & (~pl.col("is_empty_or_ad"))
                & (~pl.col("is_recap"))
                & (
                    pl.col("is_price_hike")
                    | pl.col("is_order_cat")
                    | pl.col("is_policy_macro")
                    | (pl.col("cluster_size") >= 4)
                )
            )
            .select(["topic_hash", "eod_trade_date", "cluster_size", "full_clean_text"])
        )
        half = max(1, zsxq_limit // 2)
        zs_25 = zs_base.filter(pl.col("eod_trade_date").cast(pl.String) < "2026-01-01").sort(["cluster_size", "eod_trade_date"], descending=[True, True]).limit(half).collect(engine="streaming")
        zs_26 = zs_base.filter(pl.col("eod_trade_date").cast(pl.String) >= "2026-01-01").sort(["cluster_size", "eod_trade_date"], descending=[True, True]).limit(zsxq_limit - half).collect(engine="streaming")
        zs = pl.concat([zs_25, zs_26])
        for r in zs.iter_rows(named=True):
            txt = str(r["full_clean_text"] or "").strip()[:480]
            if len(txt) < 20:
                continue
            dt = str(r["eod_trade_date"] or "")[:10]
            docs.append({
                "doc_id": f"zs_{r['topic_hash']}",
                "source": "zsxq",
                "pit_date": dt,
                "title": txt[:60],
                "text": txt,
                "meta": {"cluster_size": int(r["cluster_size"] or 1)},
            })
    return docs


def run_benchmark(engine: Any, docs: list[dict[str, Any]], as_of_pit: str = "2025-06-30") -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    tot_kw_ms = 0.0
    tot_bm_ms = 0.0
    pit_leaks = 0
    for label, query, strict_kws in BENCH_CASES:
        t0 = time.perf_counter()
        kw_hits = sum(1 for d in docs if d["pit_date"] <= as_of_pit and all(k in d["text"] for k in strict_kws))
        tot_kw_ms += (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bm_res = engine.search(query, top_k=8, as_of_pit=as_of_pit)
        tot_bm_ms += (time.perf_counter() - t1) * 1000.0
        leaks = sum(1 for x in bm_res if x["pit_date"] > as_of_pit)
        pit_leaks += leaks
        rows.append({
            "track": label,
            "strict_kw_hits": kw_hits,
            "bm25_top8_hits": len(bm_res),
            "bm25_top1_score": bm_res[0]["score"] if bm_res else 0.0,
            "pit_leaks": leaks,
        })
    return {
        "as_of_pit": as_of_pit,
        "pit_leaks_total": pit_leaks,
        "avg_kw_scan_ms": round(tot_kw_ms / len(BENCH_CASES), 2),
        "avg_bm25_ms": round(tot_bm_ms / len(BENCH_CASES), 2),
        "cases": rows,
    }


def fetch_full_original_text(doc_id: str) -> dict[str, Any]:
    """Fetch 100% untruncated original text from source parquet by doc_id (P0 zero-fragment guard)."""
    raw_id = doc_id.split("#", 1)[0]
    if raw_id.startswith("pol_") and POLICY_PQ.exists():
        mid = raw_id[4:]
        df = pl.scan_parquet(POLICY_PQ).filter(pl.col("master_id").cast(pl.String) == mid).collect(engine="streaming")
        return {"doc_id": raw_id, "source": "policy", "found": len(df) > 0, "record": df.to_dicts()[0] if len(df) else None}
    if raw_id.startswith("zs_") and ZSXQ_PQ.exists():
        th = raw_id[3:]
        df = pl.scan_parquet(ZSXQ_PQ).filter(pl.col("topic_hash").cast(pl.String) == th).select(["topic_hash", "eod_trade_date", "parsed_time", "full_clean_text"]).collect(engine="streaming")
        return {"doc_id": raw_id, "source": "zsxq", "found": len(df) > 0, "record": df.to_dicts()[0] if len(df) else None}
    if raw_id.startswith("tgb_") and TGB_PQ.exists():
        pid = raw_id[4:]
        df = pl.scan_parquet(TGB_PQ).filter(pl.col("pid").cast(pl.String) == pid).collect(engine="streaming")
        return {"doc_id": raw_id, "source": "tgb", "found": len(df) > 0, "record": df.to_dicts()[0] if len(df) else None}
    return {"doc_id": raw_id, "found": False, "record": None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & benchmark astock2 2Y PIT local hybrid search")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--query", default="")
    ap.add_argument("--get-full", default="", help="Fetch 100% untruncated original record by doc_id")
    ap.add_argument("--as-of-pit", default="2026-12-18")
    ap.add_argument("--zsxq-limit", type=int, default=12000)
    args = ap.parse_args()

    if args.get_full:
        print(json.dumps(fetch_full_original_text(args.get_full), ensure_ascii=False))
        return 0

    eng = _load_search_engine()
    out: dict[str, Any] = {"ok": True, "domain": "ashare", "index": "astock2_community_policy"}
    docs: list[dict[str, Any]] = []
    if args.rebuild or args.benchmark:
        t0 = time.perf_counter()
        docs = collect_2y_corpus(zsxq_limit=args.zsxq_limit)
        out["corpus_load_s"] = round(time.perf_counter() - t0, 3)
        out["corpus_docs"] = len(docs)
    if args.rebuild:
        t1 = time.perf_counter()
        out["rebuild"] = eng.rebuild(docs)
        out["rebuild_s"] = round(time.perf_counter() - t1, 3)
    if args.benchmark:
        out["bench_2025h1"] = run_benchmark(eng, docs, as_of_pit="2025-06-30")
        out["bench_full2y"] = run_benchmark(eng, docs, as_of_pit="2026-12-18")
    if args.query:
        t2 = time.perf_counter()
        hits = eng.search(args.query, top_k=5, as_of_pit=args.as_of_pit)
        out["query_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)
        out["hits"] = [{"src": h["source"], "dt": h["pit_date"], "sc": h["score"], "title": h["title"][:40]} for h in hits]
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
