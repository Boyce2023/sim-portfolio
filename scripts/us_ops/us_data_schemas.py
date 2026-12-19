#!/usr/bin/env python3
"""Pandera Schema + PIT invariants for US XBRL incremental & V4 live outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pandera.pandas as pa

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
INC_XBRL_PATH = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_incremental_post_20261109.parquet"
V4_CORE_CSV = ROOT / "sim-portfolio/data/us_v4_live/live_buwen_v4_core_board_latest.csv"
V4_RADAR_CSV = ROOT / "sim-portfolio/data/us_v4_live/live_buwen_v4_discovery_radar_latest.csv"


def _pit_end_le_filed(df: pd.DataFrame) -> bool:
    ed = pd.to_datetime(df["end_dt"], errors="coerce")
    fd = pd.to_datetime(df["filed_dt"], errors="coerce")
    valid = ed.notna() & fd.notna()
    return bool((ed[valid] <= fd[valid]).all())


def _no_future_dates(df: pd.DataFrame) -> bool:
    max_ok = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    ed = pd.to_datetime(df["end_dt"], errors="coerce")
    fd = pd.to_datetime(df["filed_dt"], errors="coerce")
    return bool((ed.dropna() <= max_ok).all() and (fd.dropna() <= max_ok).all())


def _no_inf_numeric(df: pd.DataFrame) -> bool:
    num = df.select_dtypes(include=[np.number])
    return bool(not np.isinf(num.to_numpy(dtype=float, na_value=0.0)).any())


XBRL_INCREMENTAL_SCHEMA = pa.DataFrameSchema(
    columns={
        "ticker": pa.Column(str, nullable=False, checks=pa.Check.str_length(min_value=1, max_value=12)),
        "form": pa.Column(str, nullable=False, checks=pa.Check.str_length(min_value=2)),
        "end_dt": pa.Column(nullable=False),
        "filed_dt": pa.Column(nullable=False),
    },
    unique=["ticker", "end_dt", "filed_dt"],
    checks=[
        pa.Check(_pit_end_le_filed, name="pit_end_le_filed"),
        pa.Check(_no_future_dates, name="no_future_dates"),
        pa.Check(_no_inf_numeric, name="no_inf_numeric"),
    ],
    strict=False,
)

V4_CORE_BOARD_SCHEMA = pa.DataFrameSchema(
    columns={
        "ticker": pa.Column(str, nullable=False, unique=True, checks=pa.Check.str_length(min_value=1, max_value=12)),
        "mcap_live_b": pa.Column(float, nullable=False, checks=pa.Check.ge(10.0), coerce=True),
        "buwen_score_v4": pa.Column(float, nullable=True, checks=pa.Check.in_range(0.0, 100.0), coerce=True),
        "s1_target_weight_25b_pct": pa.Column(float, nullable=False, checks=pa.Check.in_range(0.0, 15.05), coerce=True),
        "as_of_date": pa.Column(str, nullable=False, checks=pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$")),
        "end_dt": pa.Column(nullable=False),
        "filed_dt": pa.Column(nullable=False),
    },
    checks=[
        pa.Check(_pit_end_le_filed, name="pit_end_le_filed"),
        pa.Check(_no_future_dates, name="no_future_dates"),
        pa.Check(_no_inf_numeric, name="no_inf_numeric"),
        pa.Check(lambda df: float(df["s1_target_weight_25b_pct"].sum()) <= 100.1, name="s1_weight_sum_le_100"),
    ],
    strict=False,
)

V4_DISCOVERY_RADAR_SCHEMA = pa.DataFrameSchema(
    columns={
        "ticker": pa.Column(str, nullable=False, unique=True, checks=pa.Check.str_length(min_value=1, max_value=12)),
        "radar_buckets": pa.Column(str, nullable=False, checks=pa.Check.str_length(min_value=1)),
        "n_buckets": pa.Column(int, nullable=False, checks=pa.Check.ge(1), coerce=True),
        "radar_priority_score": pa.Column(float, nullable=False, coerce=True),
        "as_of_date": pa.Column(str, nullable=False, checks=pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$")),
    },
    checks=[pa.Check(_no_inf_numeric, name="no_inf_numeric")],
    strict=False,
)


def validate_all_pick_outputs() -> Dict[str, Any]:
    res: Dict[str, Any] = {"ok": True, "tables": {}}
    checks = [
        ("xbrl_incremental", INC_XBRL_PATH, XBRL_INCREMENTAL_SCHEMA, "parquet"),
        ("v4_core_board", V4_CORE_CSV, V4_CORE_BOARD_SCHEMA, "csv"),
        ("v4_discovery_radar", V4_RADAR_CSV, V4_DISCOVERY_RADAR_SCHEMA, "csv"),
    ]
    for name, path, schema, kind in checks:
        df = pd.read_parquet(path) if kind == "parquet" else pd.read_csv(path)
        schema.validate(df, lazy=True)
        res["tables"][name] = {"rows": int(len(df)), "status": "PASS"}
    return res


if __name__ == "__main__":
    print(json.dumps(validate_all_pick_outputs(), ensure_ascii=False, indent=2))
    sys.exit(0)
