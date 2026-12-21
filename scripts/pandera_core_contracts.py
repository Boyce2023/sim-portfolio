#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Lightweight Pandera 0.37.1 PIT & unit contract validator for core A-share tables."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pandera.pandas as pa

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path(__file__).resolve().parent.parent
ISO_DATE_RE = r"^\d{4}-\d{2}-\d{2}$"
CODE6_RE = r"^\d{6}$"
TICKER_CN_RE = r"^\d{6}\.(SH|SZ|BJ)$"


def _make_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET threads TO 2;")
    con.execute("SET memory_limit = '256MB';")
    con.execute("SET preserve_insertion_order = false;")
    return con


def _recent_cutoff(con: duckdb.DuckDBPyConnection, path: Path, dcol: str, n_days: int) -> str:
    rows = con.execute(
        f'SELECT DISTINCT substr(CAST("{dcol}" AS VARCHAR), 1, 10) AS d '
        f'FROM read_parquet(?) ORDER BY d DESC LIMIT {int(n_days)}',
        [str(path)],
    ).fetchall()
    return str(rows[-1][0]) if rows else ""


def _build_schemas() -> dict[str, pa.DataFrameSchema]:
    non_neg_float = [pa.Check.ge(0.0)]
    pos_float = [pa.Check.gt(0.0)]
    return {
        "a_daily": pa.DataFrameSchema(
            {
                "date": pa.Column(nullable=False),
                "ticker": pa.Column(str, pa.Check.str_matches(TICKER_CN_RE), nullable=False),
                "open": pa.Column(float, pos_float, coerce=True),
                "high": pa.Column(float, pos_float, coerce=True),
                "low": pa.Column(float, pos_float, coerce=True),
                "close": pa.Column(float, [pa.Check.gt(0.0), pa.Check.lt(50000.0)], coerce=True),
                "volume": pa.Column(float, non_neg_float, coerce=True),
                "amount": pa.Column(float, non_neg_float, coerce=True),
            },
            unique=["date", "ticker"],
            checks=[
                pa.Check(lambda df: (df["high"] >= df["low"]).all(), error="high_lt_low"),
            ],
            strict=False,
        ),
        "stock_flow_chip_pit": pa.DataFrameSchema(
            {
                "date": pa.Column(str, pa.Check.str_matches(ISO_DATE_RE), nullable=False),
                "code6": pa.Column(str, pa.Check.str_matches(CODE6_RE), nullable=False),
                "open": pa.Column(float, pos_float, nullable=True, coerce=True),
                "high": pa.Column(float, pos_float, nullable=True, coerce=True),
                "low": pa.Column(float, pos_float, nullable=True, coerce=True),
                "close": pa.Column(float, pos_float, coerce=True),
                "amt_yi": pa.Column(float, [pa.Check.ge(0.0), pa.Check.lt(5000.0)], coerce=True),
            },
            unique=["date", "code6"],
            checks=[
                pa.Check(
                    lambda df: ((df["high"].isna()) | (df["low"].isna()) | (df["high"] >= df["low"])).all(),
                    error="high_lt_low",
                ),
            ],
            strict=False,
        ),
        "mainline_reflexivity_pit": pa.DataFrameSchema(
            {
                "trade_date": pa.Column(str, pa.Check.str_matches(ISO_DATE_RE), nullable=False),
                "theme_layer": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
                "theme_id": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
                "n_const": pa.Column(int, pa.Check.ge(0), coerce=True),
                "amt_yi": pa.Column(float, non_neg_float, nullable=True, coerce=True),
                "mkt_amt_yi": pa.Column(float, non_neg_float, nullable=True, coerce=True),
                "amt_share": pa.Column(float, [pa.Check.ge(0.0), pa.Check.le(1.001)], nullable=True, coerce=True),
            },
            unique=["trade_date", "theme_layer", "theme_id"],
            strict=False,
        ),
        "a_margin_pit_2015_2026": pa.DataFrameSchema(
            {
                "date": pa.Column(str, pa.Check.str_matches(ISO_DATE_RE), nullable=False),
                "pit_avail_date": pa.Column(str, pa.Check.str_matches(ISO_DATE_RE), nullable=False),
                "code": pa.Column(str, pa.Check.str_length(min_value=6), nullable=False),
                "rzye": pa.Column(float, non_neg_float, nullable=True, coerce=True),
                "rzmre": pa.Column(float, non_neg_float, nullable=True, coerce=True),
                "rqye": pa.Column(float, non_neg_float, nullable=True, coerce=True),
                "rzrqye": pa.Column(float, non_neg_float, nullable=True, coerce=True),
            },
            unique=["date", "code"],
            checks=[
                pa.Check(
                    lambda df: (df["pit_avail_date"] > df["date"]).all(),
                    error="pit_avail_date_not_gt_trade_date",
                ),
            ],
            strict=False,
        ),
        "zsxq_unified_ssot_pit": pa.DataFrameSchema(
            {
                "topic_hash": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
                "date": pa.Column(str, pa.Check.str_matches(ISO_DATE_RE), nullable=False),
                "eod_trade_date": pa.Column(str, nullable=False),
                "preopen_trade_date": pa.Column(str, nullable=False),
                "img_count": pa.Column(int, pa.Check.ge(0), coerce=True),
                "ocr_chars": pa.Column(int, pa.Check.ge(0), coerce=True),
                "n_pit_tickers": pa.Column(int, pa.Check.ge(0), coerce=True),
            },
            unique=["topic_hash"],
            checks=[
                pa.Check(
                    lambda df: (
                        (df["eod_trade_date"] == "")
                        | (df["eod_trade_date"] >= df["date"])
                        | (df["date"] > df["eod_trade_date"].max())
                    ).all(),
                    error="eod_trade_date_lt_date",
                ),
                pa.Check(
                    lambda df: (
                        (df["preopen_trade_date"] == "")
                        | (df["preopen_trade_date"] >= df["date"])
                        | (df["date"] > df["eod_trade_date"].max())
                    ).all(),
                    error="preopen_trade_date_lt_date",
                ),
            ],
            strict=False,
        ),
    }


CONTRACT_SPECS: list[tuple[str, Path, str, list[str], int]] = [
    (
        "a_daily",
        SIM / "data/cn_hk_price_db/a_daily.parquet",
        "date",
        ["date", "ticker", "open", "high", "low", "close", "volume", "amount"],
        5,
    ),
    (
        "stock_flow_chip_pit",
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        "date",
        ["date", "code6", "open", "high", "low", "close", "amt_yi"],
        5,
    ),
    (
        "mainline_reflexivity_pit",
        SIM / "data/feature_store/mainline_reflexivity_pit.parquet",
        "trade_date",
        ["trade_date", "theme_layer", "theme_id", "n_const", "amt_yi", "mkt_amt_yi", "amt_share"],
        10,
    ),
    (
        "a_margin_pit_2015_2026",
        SIM / "data/a_margin_pit_2015_2026.parquet",
        "pit_avail_date",
        ["date", "pit_avail_date", "code", "rzye", "rzmre", "rqye", "rzrqye"],
        5,
    ),
    (
        "zsxq_unified_ssot_pit",
        SIM / "data/zsxq_unified_ssot_pit.parquet",
        "date",
        ["topic_hash", "date", "eod_trade_date", "preopen_trade_date", "img_count", "ocr_chars", "n_pit_tickers"],
        10,
    ),
]


def _load_recent_df(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    dcol: str,
    cols: list[str],
    n_days: int,
) -> tuple[pd.DataFrame, str]:
    cutoff = _recent_cutoff(con, path, dcol, n_days)
    if not cutoff:
        return pd.DataFrame(columns=pd.Index(cols)), ""
    sel = ", ".join(f'"{c}"' for c in cols)
    df = con.execute(
        f'SELECT {sel} FROM read_parquet(?) '
        f'WHERE substr(CAST("{dcol}" AS VARCHAR), 1, 10) >= ?',
        [str(path), cutoff],
    ).df()
    return df, cutoff


def validate_core_contracts(days_scale: int = 1) -> dict[str, Any]:
    t0 = time.time()
    schemas = _build_schemas()
    con = _make_con()
    results: list[dict[str, Any]] = []
    try:
        for tbl, path, dcol, cols, base_days in CONTRACT_SPECS:
            tr0 = time.time()
            rec: dict[str, Any] = {"table": tbl, "path": str(path), "rows": 0, "cutoff": "", "status": "PASS", "error": ""}
            if not path.exists():
                rec["status"], rec["error"] = "FAIL", "file_missing"
                results.append(rec)
                continue
            try:
                df, cutoff = _load_recent_df(con, path, dcol, cols, max(1, base_days * days_scale))
                rec["rows"], rec["cutoff"] = int(len(df)), cutoff
                if df.empty:
                    rec["status"], rec["error"] = "FAIL", "empty_sample"
                else:
                    schemas[tbl].validate(df, lazy=True)
                    if tbl == "a_margin_pit_2015_2026":
                        full_viol = con.execute(
                            'SELECT COUNT(*) FROM read_parquet(?) WHERE pit_avail_date <= date',
                            [str(path)],
                        ).fetchone()
                        cnt = int(full_viol[0]) if full_viol else 0
                        rec["full_pit_violations"] = cnt
                        if cnt > 0:
                            rec["status"], rec["error"] = "FAIL", f"full_table_pit_viol={cnt}"
            except Exception as exc:
                rec["status"] = "FAIL"
                rec["error"] = str(exc)[:300]
            rec["elapsed_sec"] = round(time.time() - tr0, 3)
            results.append(rec)
    finally:
        con.close()
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = len(results) - passed
    return {
        "status": "PASS" if failed == 0 else "FAIL",
        "tables_checked": len(results),
        "passed": passed,
        "failed": failed,
        "total_rows_sampled": sum(int(r["rows"]) for r in results),
        "elapsed_sec": round(time.time() - t0, 3),
        "results": results,
    }


def main() -> int:
    out = validate_core_contracts()
    print(f"[PANDERA_CONTRACTS] status={out['status']} tables={out['tables_checked']} pass={out['passed']} fail={out['failed']} rows={out['total_rows_sampled']} ({out['elapsed_sec']}s)")
    for r in out["results"]:
        extra = f" full_pit_viol={r['full_pit_violations']}" if "full_pit_violations" in r else ""
        err = f" err={r['error']}" if r["error"] else ""
        print(f"  [{r['status']}] {r['table']}: rows={r['rows']} cutoff>={r['cutoff']} ({r['elapsed_sec']}s){extra}{err}")
    if "--json" in sys.argv:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
