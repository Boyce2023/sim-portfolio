#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Zero-token deterministic A-share L3 breadth snapshot & 5m warehouse health CLI.

Writes pure objective facts (price/breadth/heat/5m integrity; zero valuation fields)
into isolated_cache_hub domain='ashare' for cross-seat A-share reuse.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

import duckdb
import pandas as pd

from cn_5m_warehouse_duckdb import DEFAULT_SHARD_DIR, validate_5m_warehouse

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
A_DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
L3_POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
CACHE_HUB_PY = ROOT / "infra/isolated_cache_hub.py"


def _load_cache_hub() -> Any:
    spec = importlib.util.spec_from_file_location("isolated_cache_hub", CACHE_HUB_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {CACHE_HUB_PY}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compute_l3_daily_snapshot(target_date: str | None = None) -> dict[str, Any]:
    raw = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    groups: dict[str, list[str]] = raw["groups"]
    l1_segs: dict[str, list[dict[str, Any]]] = raw["l1_segments"]
    l1_to_g = {l1: g for g, l1s in groups.items() for l1 in l1s}

    daily_pat = str(A_DAILY_PQ.resolve()).replace("'", "''")
    con = duckdb.connect(":memory:")
    con.execute("SET threads=2; SET memory_limit='512MB';")
    if target_date:
        td_row = con.execute(
            f"SELECT strftime(MAX(date), '%Y-%m-%d') FROM read_parquet('{daily_pat}') WHERE date <= CAST(? AS TIMESTAMP)",
            [target_date],
        ).fetchone()
    else:
        td_row = con.execute(f"SELECT strftime(MAX(date), '%Y-%m-%d') FROM read_parquet('{daily_pat}')").fetchone()
    if td_row is None or td_row[0] is None:
        con.close()
        raise RuntimeError("No trade date found in a_daily.parquet")
    td = str(td_row[0])

    df: pd.DataFrame = con.execute(
        f"""
        WITH win AS (
            SELECT substr(CAST(ticker AS VARCHAR), 1, 6) AS c6,
                   strftime(date, '%Y-%m-%d') AS dt,
                   close, high, amount,
                   LAG(close, 1) OVER (PARTITION BY ticker ORDER BY date) AS prev_c1,
                   LAG(close, 5) OVER (PARTITION BY ticker ORDER BY date) AS prev_c5
            FROM read_parquet('{daily_pat}')
            WHERE date >= (CAST(? AS TIMESTAMP) - INTERVAL 25 DAY) AND date <= CAST(? AS TIMESTAMP)
        )
        SELECT c6,
               (close / NULLIF(prev_c1, 0) - 1.0) * 100.0 AS ret1,
               (close / NULLIF(prev_c5, 0) - 1.0) * 100.0 AS ret5,
               amount / 1e8 AS amt_yi,
               CASE WHEN prev_c1 > 0 AND (close / prev_c1 - 1.0) >= 0.095 AND close >= high * 0.999 THEN 1 ELSE 0 END AS is_zt
        FROM win
        WHERE dt = ? AND prev_c1 > 0
        """,
        [td, td, td],
    ).fetch_df()
    con.close()

    by_c6 = df.set_index("c6")
    all_r1 = float(df["ret1"].mean())
    tot_amt = float(df["amt_yi"].sum())

    macro_7: dict[str, dict[str, float]] = {}
    for g, l1s in groups.items():
        cs = sorted({str(c)[:6] for l1 in l1s for s in l1_segs[l1] for c in s["codes"]})
        sub = by_c6.reindex(cs).dropna(subset=["ret1"])
        r1 = float(sub["ret1"].mean()) if len(sub) else 0.0
        r5 = float(sub["ret5"].mean()) if len(sub) else 0.0
        amt = float(sub["amt_yi"].sum()) if len(sub) else 0.0
        macro_7[g] = {
            "ret1_pct": round(r1, 2),
            "ex1_pct": round(r1 - all_r1, 2),
            "ret5_pct": round(r5, 2),
            "amt_share_pct": round(amt / max(tot_amt, 1e-6) * 100.0, 2),
        }

    l3_rows: list[dict[str, Any]] = []
    for l1, segs in l1_segs.items():
        g = l1_to_g[l1]
        for s in segs:
            cs = [str(c)[:6] for c in s["codes"]]
            sub = by_c6.reindex(cs).dropna(subset=["ret1"])
            if len(sub) < 2:
                continue
            r1 = float(sub["ret1"].mean())
            r5 = float(sub["ret5"].mean())
            l3_rows.append({
                "seg": str(s["seg"]),
                "grp": g,
                "ret1": round(r1, 2),
                "ret5": round(r5, 2),
                "zt": int(sub["is_zt"].sum()),
                "n": int(len(sub)),
            })

    by_r1 = sorted(l3_rows, key=lambda x: float(x["ret1"]), reverse=True)
    by_r5 = sorted(l3_rows, key=lambda x: float(x["ret5"]), reverse=True)
    return {
        "trade_date": td,
        "all_a_n": int(len(df)),
        "all_a_ret1_pct": round(all_r1, 2),
        "all_a_adv_pct": round(float((df["ret1"] > 0).mean() * 100.0), 1),
        "all_a_amt_yi": round(tot_amt, 1),
        "zt_proxy_cnt": int(df["is_zt"].sum()),
        "macro_7": macro_7,
        "top5_l3_ret1": by_r1[:5],
        "bot5_l3_ret1": list(reversed(by_r1[-5:])),
        "top5_l3_ret5": by_r5[:5],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-token A-share L3 snapshot & 5m health pack CLI")
    ap.add_argument("--date", default=None, help="Optional YYYY-MM-DD trade date")
    ap.add_argument("--shard-dir", default=str(DEFAULT_SHARD_DIR))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    wh = validate_5m_warehouse(Path(args.shard_dir), sample_rows=20000)
    snap = _compute_l3_daily_snapshot(args.date)
    payload: dict[str, Any] = {
        "trade_date": snap["trade_date"],
        "warehouse_5m": {
            "status": wh["status"],
            "shards": wh["shards_validated"],
            "rows": wh["total_rows"],
            "trunc_10k": wh["trunc_10k_hits"],
            "incomplete_end": wh["incomplete_end_hits"],
            "susp_zero_bars": wh["suspended_zero_bars"],
        },
        "market_breadth": {
            "n": snap["all_a_n"],
            "ret1_pct": snap["all_a_ret1_pct"],
            "adv_pct": snap["all_a_adv_pct"],
            "amt_yi": snap["all_a_amt_yi"],
            "zt_proxy": snap["zt_proxy_cnt"],
        },
        "macro_7": snap["macro_7"],
        "top5_l3_ret1": [{"seg": x["seg"], "grp": x["grp"], "r1": x["ret1"], "r5": x["ret5"], "zt": x["zt"]} for x in snap["top5_l3_ret1"]],
        "top5_l3_ret5": [{"seg": x["seg"], "grp": x["grp"], "r1": x["ret1"], "r5": x["ret5"], "zt": x["zt"]} for x in snap["top5_l3_ret5"]],
    }

    cache_path = ""
    if not args.no_cache:
        hub = _load_cache_hub()
        fp = hub.put_json("ashare", "astock2", "astock2_daily_pack", snap["trade_date"], payload, ttl_sec=86400)
        hub.put_json("ashare", "astock2", "astock2_daily_pack", "latest", payload, ttl_sec=86400)
        cache_path = str(fp)

    out = {
        "ok": True,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0, 1),
        "cache_domain": "ashare",
        "cache_file": Path(cache_path).name if cache_path else "",
        **payload,
    }
    txt = json.dumps(out, ensure_ascii=False)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
