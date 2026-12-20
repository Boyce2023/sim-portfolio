#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Reusable DuckDB virtual view & Pandera integrity/anti-truncation validator for cn_5m_2y_warehouse."""
from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pandera.pandas as pa

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DEFAULT_SHARD_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
A_DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
PARALLEL_POLICY_PY = ROOT / "infra/parallel_compute_policy.py"


def _load_parallel_policy() -> Any:
    infra_dir = str(PARALLEL_POLICY_PY.parent)
    if infra_dir not in sys.path:
        sys.path.insert(0, infra_dir)
    if "parallel_compute_policy" in sys.modules:
        return sys.modules["parallel_compute_policy"]
    spec = importlib.util.spec_from_file_location("parallel_compute_policy", PARALLEL_POLICY_PY)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["parallel_compute_policy"] = mod
    spec.loader.exec_module(mod)
    return mod


def _audit_shard_chunk(paths: list[str]) -> list[tuple[str, int, str, str, int]]:
    """Worker-safe per-shard intraday volatility & integrity scan (for M5 multi-core benchmark)."""
    import pyarrow.parquet as pq
    out: list[tuple[str, int, str, str, int]] = []
    for sp in paths:
        df = pq.read_table(sp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume"]).to_pandas()
        if df.empty:
            continue
        c6 = str(df["c6"].iloc[0])
        act = df[df["close"] > 0]
        mid_cnt = int((act["hhmm_int"] == 1130).sum())
        out.append((c6, int(len(df)), str(df["date"].min()), str(df["date"].max()), mid_cnt))
    return out


def parallel_midday_coverage_scan(shard_dir: Path = DEFAULT_SHARD_DIR, max_workers: int | None = None) -> dict[str, Any]:
    """Scan all 5m shards for 11:30 midday coverage using M5 adaptive parallel_compute_policy."""
    shards = sorted(str(p) for p in shard_dir.glob("*.parquet") if p.stat().st_size > 200)
    mod = _load_parallel_policy()
    pol = mod.get_parallel_policy("cpu_sweep") if mod is not None else {"process_workers": 1, "memory_tier": "FALLBACK"}
    workers = max(1, min(len(shards), max_workers if max_workers is not None else int(pol["process_workers"])))
    chunks = [shards[i::workers] for i in range(workers)]
    t0 = time.perf_counter()
    if workers <= 1 or mod is None:
        parts = [_audit_shard_chunk(ch) for ch in chunks]
    else:
        worker_fn = _audit_shard_chunk
        if __name__ == "__main__":
            import importlib
            if str(Path(__file__).resolve().parent) not in sys.path:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
            worker_fn = importlib.import_module("cn_5m_warehouse_duckdb")._audit_shard_chunk
        parts = mod.map_parallel_cpu(worker_fn, chunks, max_workers=workers)
    rows = sorted([item for sub in parts for item in sub], key=lambda x: x[0])
    return {
        "workers": workers,
        "memory_tier": pol["memory_tier"],
        "shards": len(rows),
        "total_rows": sum(x[1] for x in rows),
        "total_1130_bars": sum(x[4] for x in rows),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "digest": f"{len(rows)}:{sum(x[1] for x in rows)}:{sum(x[4] for x in rows)}",
    }

RAW_BAR_SCHEMA = pa.DataFrameSchema(
    {
        "c6": pa.Column(str, pa.Check.str_matches(r"^\d{6}$"), nullable=False),
        "date": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$"), nullable=False),
        "hhmm_int": pa.Column("int16", pa.Check.in_range(930, 1500), nullable=False),
        "open": pa.Column("float32", pa.Check.ge(0), nullable=False),
        "high": pa.Column("float32", pa.Check.ge(0), nullable=False),
        "low": pa.Column("float32", pa.Check.ge(0), nullable=False),
        "close": pa.Column("float32", pa.Check.ge(0), nullable=False),
        "volume": pa.Column("float64", pa.Check.ge(0), nullable=False),
        "amount": pa.Column("float64", pa.Check.ge(0), nullable=False),
    },
    checks=[
        pa.Check(lambda df: (df["high"] >= df["low"]).all(), name="high_ge_low"),
        pa.Check(lambda df: (~((df["close"] == 0) & (df["volume"] > 0))).all(), name="zero_price_only_when_suspended"),
    ],
    strict=True,
)

SHARD_SUMMARY_SCHEMA = pa.DataFrameSchema(
    {
        "c6": pa.Column(str, pa.Check.str_matches(r"^\d{6}$"), unique=True, nullable=False),
        "row_cnt": pa.Column("int64", [pa.Check.gt(0), pa.Check(lambda s: (s % 10000 != 0).all(), name="no_baostock_10k_truncation")], nullable=False),
        "min_date": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$"), nullable=False),
        "max_date": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$"), nullable=False),
        "null_close": pa.Column("int64", pa.Check.eq(0), nullable=False),
        "bad_ohlc": pa.Column("int64", pa.Check.eq(0), nullable=False),
        "bad_hhmm": pa.Column("int64", pa.Check.eq(0), nullable=False),
    },
    checks=[pa.Check(lambda df: (df["max_date"] >= df["exp_min_end"]).all(), name="max_date_covers_expected_end")],
    strict=False,
)


def connect_5m_warehouse(shard_dir: Path = DEFAULT_SHARD_DIR, memory_limit: str = "2GB", threads: int | None = None) -> duckdb.DuckDBPyConnection:
    """Create a read-only in-memory DuckDB connection with reusable `bars_5m` view (M5 adaptive threads)."""
    if threads is None:
        mod = _load_parallel_policy()
        threads = int(mod.get_parallel_policy("polars_single")["polars_threads"]) if mod is not None else 4
    glob_pat = str((shard_dir / "*.parquet").resolve()).replace("'", "''")
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{memory_limit}'; SET threads={int(threads)};")
    con.execute(f"CREATE OR REPLACE VIEW bars_5m AS SELECT * FROM read_parquet('{glob_pat}');")
    con.execute("CREATE OR REPLACE VIEW bars_5m_active AS SELECT * FROM bars_5m WHERE close > 0;")
    return con


def validate_5m_warehouse(shard_dir: Path = DEFAULT_SHARD_DIR, sample_rows: int = 50000) -> dict[str, Any]:
    t0 = time.time()
    con = connect_5m_warehouse(shard_dir=shard_dir)
    daily_pat = str(A_DAILY_PQ.resolve()).replace("'", "''")
    summary = con.execute(
        f"""
        WITH daily_exp AS (
            SELECT substr(CAST(ticker AS VARCHAR), 1, 6) AS c6,
                   strftime(MAX(date), '%Y-%m-%d') AS stock_max_dt,
                   (SELECT strftime(MAX(date), '%Y-%m-%d') FROM read_parquet('{daily_pat}') WHERE date < (SELECT MAX(date) FROM read_parquet('{daily_pat}'))) AS prev_td
            FROM read_parquet('{daily_pat}')
            WHERE date >= TIMESTAMP '2025-01-01'
            GROUP BY 1
        ),
        sh AS (
            SELECT c6,
                   COUNT(*)::BIGINT AS row_cnt,
                   MIN(date) AS min_date,
                   MAX(date) AS max_date,
                   SUM(CASE WHEN close IS NULL OR isnan(close) THEN 1 ELSE 0 END)::BIGINT AS null_close,
                   SUM(CASE WHEN close < 0 OR high < low OR (close = 0 AND volume > 0) THEN 1 ELSE 0 END)::BIGINT AS bad_ohlc,
                   SUM(CASE WHEN close = 0 AND volume = 0 THEN 1 ELSE 0 END)::BIGINT AS suspended_zero_bars,
                   SUM(CASE WHEN hhmm_int < 930 OR hhmm_int > 1500 THEN 1 ELSE 0 END)::BIGINT AS bad_hhmm
            FROM bars_5m
            GROUP BY c6
        )
        SELECT sh.*, LEAST(COALESCE(d.stock_max_dt, sh.max_date), COALESCE(d.prev_td, sh.max_date)) AS exp_min_end
        FROM sh LEFT JOIN daily_exp d USING (c6)
        ORDER BY sh.c6
        """
    ).fetch_df()
    raw_sample = con.execute(f"SELECT * FROM bars_5m USING SAMPLE {int(sample_rows)} ROWS (reservoir, 42)").fetch_df()
    con.close()

    SHARD_SUMMARY_SCHEMA.validate(summary, lazy=True)
    RAW_BAR_SCHEMA.validate(raw_sample, lazy=True)

    return {
        "status": "PASS",
        "shards_validated": int(len(summary)),
        "total_rows": int(summary["row_cnt"].sum()),
        "trunc_10k_hits": int((summary["row_cnt"] % 10000 == 0).sum()),
        "incomplete_end_hits": int((summary["max_date"] < summary["exp_min_end"]).sum()),
        "suspended_zero_bars": int(summary["suspended_zero_bars"].sum()),
        "sample_rows_validated": int(len(raw_sample)),
        "elapsed_sec": round(time.time() - t0, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="DuckDB view & Pandera validator for cn_5m_2y_warehouse")
    ap.add_argument("--shard-dir", default=str(DEFAULT_SHARD_DIR))
    ap.add_argument("--sample-rows", type=int, default=50000)
    ap.add_argument("--bench-parallel", action="store_true")
    args = ap.parse_args()
    if args.bench_parallel:
        seq = parallel_midday_coverage_scan(Path(args.shard_dir), max_workers=1)
        par = parallel_midday_coverage_scan(Path(args.shard_dir), max_workers=None)
        print(json.dumps({
            "seq": seq, "par": par,
            "speedup": round(seq["elapsed_s"] / max(par["elapsed_s"], 0.001), 2),
            "diff_0": seq["digest"] == par["digest"],
        }, ensure_ascii=False, indent=2))
        return 0
    res = validate_5m_warehouse(Path(args.shard_dir), sample_rows=args.sample_rows)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
