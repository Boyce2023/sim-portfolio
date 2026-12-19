#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Reusable DuckDB virtual view & Pandera integrity/anti-truncation validator for cn_5m_2y_warehouse."""
from __future__ import annotations

import argparse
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


def connect_5m_warehouse(shard_dir: Path = DEFAULT_SHARD_DIR, memory_limit: str = "2GB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    """Create a read-only in-memory DuckDB connection with reusable `bars_5m` view."""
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
    args = ap.parse_args()
    res = validate_5m_warehouse(Path(args.shard_dir), sample_rows=args.sample_rows)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
