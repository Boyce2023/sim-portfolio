"""Pandera + Polars data-contract guards for US price/XBRL/portfolio pipelines (zero strategy changes)."""
from __future__ import annotations

from typing import Any
import polars as pl
import pandera.polars as pa

ALL_DAILY_CORE_SCHEMA = pa.DataFrameSchema(
    {
        "date": pa.Column(pl.Datetime("ns"), nullable=False),
        "ticker": pa.Column(pl.String, checks=pa.Check.str_length(min_value=1), nullable=False),
        "close": pa.Column(pl.Float64, nullable=True),
    },
    strict=False,
    coerce=False,
)

ALL_DAILY_FULL_SCHEMA = pa.DataFrameSchema(
    {
        "date": pa.Column(pl.Datetime("ns"), nullable=False),
        "ticker": pa.Column(pl.String, checks=pa.Check.str_length(min_value=1), nullable=False),
        "open": pa.Column(pl.Float64, nullable=True),
        "high": pa.Column(pl.Float64, nullable=True),
        "low": pa.Column(pl.Float64, nullable=True),
        "close": pa.Column(pl.Float64, nullable=True),
        "adj_close": pa.Column(pl.Float64, nullable=True),
        "volume": pa.Column(pl.Float64, nullable=True),
    },
    strict=False,
    coerce=False,
)

XBRL_FALLBACK_SCHEMA = pa.DataFrameSchema(
    {
        "ticker": pa.Column(pl.String, checks=pa.Check.str_length(min_value=1), nullable=False),
        "end": pa.Column(pl.String, nullable=False),
        "rev": pa.Column(pl.Float64, nullable=True),
        "ni": pa.Column(pl.Float64, nullable=True),
        "nm_q": pa.Column(pl.Float64, nullable=True),
    },
    strict=False,
    coerce=False,
)


def _normalize_date_ns(df: pl.DataFrame, col: str = "date") -> pl.DataFrame:
    dt = df.schema.get(col)
    if dt is None:
        return df
    if isinstance(dt, pl.Datetime):
        expr = pl.col(col)
        if dt.time_zone is not None:
            expr = expr.dt.replace_time_zone(None)
        if dt.time_unit != "ns":
            expr = expr.dt.cast_time_unit("ns")
        return df.with_columns(expr.alias(col))
    if dt == pl.Date:
        return df.with_columns(pl.col(col).cast(pl.Datetime("ns")).alias(col))
    return df.with_columns(pl.col(col).cast(pl.String).str.to_datetime(strict=False).dt.cast_time_unit("ns").alias(col))


def validate_all_daily_slice(df: pl.DataFrame, *, full: bool = False) -> pl.DataFrame:
    """Validate US daily price slice with Pandera (Polars backend)."""
    norm = _normalize_date_ns(df, "date")
    if "ticker" in norm.columns:
        norm = norm.with_columns(pl.col("ticker").cast(pl.String))
    schema = ALL_DAILY_FULL_SCHEMA if full else ALL_DAILY_CORE_SCHEMA
    return schema.validate(norm)


def validate_xbrl_fallback(df: pl.DataFrame) -> pl.DataFrame:
    """Validate US XBRL fallback table with Pandera (Polars backend)."""
    cast_exprs = [pl.col("ticker").cast(pl.String), pl.col("end").cast(pl.String)]
    for c in ("rev", "ni", "nm_q"):
        if c in df.columns:
            cast_exprs.append(pl.col(c).cast(pl.Float64, strict=False))
    norm = df.with_columns(cast_exprs)
    return XBRL_FALLBACK_SCHEMA.validate(norm)


def validate_us_positions_list(positions: Any) -> list[dict[str, Any]]:
    """Runtime + static guard: US positions in portfolio_state.json is ALWAYS a list, never a dict."""
    if not isinstance(positions, list):
        raise TypeError(f"US positions must be list[dict], got {type(positions).__name__}")
    return [p for p in positions if isinstance(p, dict)]
