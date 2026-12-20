#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""astock_pit_loader.py -- Read-only Polars/DuckDB + Pandera PIT loader for astock."""
from __future__ import annotations

import argparse, hashlib, json, pickle, sys, time
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 violation: yfinance is forbidden for A-shares"

import duckdb
import pandas as pd
import pandera.polars as pa
import polars as pl

SIM_DIR = Path(__file__).resolve().parent.parent
SFC_PARQUET = SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet"
A_DAILY_PARQUET = SIM_DIR / "data/cn_hk_price_db/a_daily.parquet"
A_DELISTED_PARQUET = SIM_DIR / "data/cn_hk_price_db/a_delisted_daily.parquet"
FIVE_M_PARQUET = SIM_DIR / "data/all_strategies_5m_complete_pit.parquet"
S62_SSOT_PKL = SIM_DIR / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl"
S62_SSOT_MANIFEST = SIM_DIR / "data/backtest_ssot/s62_ssot_manifest.json"
_SSOT_KEYS = ("version", "built_at", "cal_m2", "cal_m3", "v2_s62", "v3_s62", "t2_m3_s62", "hs300_map")


def _norm_date(value: str) -> str:
    txt = str(value).strip()[:10]
    datetime.strptime(txt, "%Y-%m-%d")
    return txt

def _to_output(df: pl.DataFrame, as_pandas: bool) -> pl.DataFrame | pd.DataFrame:
    return df.to_pandas() if as_pandas else df

def _scan_cols(columns: Sequence[str] | None, required: Sequence[str]) -> list[str] | None:
    if columns is None:
        return None
    out = list(columns)
    return out + [c for c in required if c not in out]


def load_sfc_pit(
    start_date: str, end_date: str, columns: Sequence[str] | None = None,
    codes: Sequence[str] | None = None, validate: bool = True, as_pandas: bool = False,
) -> pl.DataFrame | pd.DataFrame:
    """Load stock_flow_chip_pit.parquet with predicate pushdown, column pruning, and Pandera PIT checks."""
    s_dt, e_dt = _norm_date(start_date), _norm_date(end_date)
    if s_dt > e_dt:
        raise ValueError(f"start_date {s_dt} > end_date {e_dt}")
    lf = pl.scan_parquet(SFC_PARQUET).filter((pl.col("date") >= s_dt) & (pl.col("date") <= e_dt))
    if codes is not None:
        lf = lf.filter(pl.col("code6").is_in([str(c).zfill(6) for c in codes]))
    sel = _scan_cols(columns, ("date", "code6") if validate else ())
    if sel is not None:
        lf = lf.select(sel)
    df = lf.collect()
    if validate and not df.is_empty():
        pa.DataFrameSchema(
            {"date": pa.Column(str, nullable=False, checks=[pa.Check.ge(s_dt), pa.Check.le(e_dt)]),
             "code6": pa.Column(str, nullable=False)},
            unique=["date", "code6"],
        ).validate(df)
    if columns is not None and validate:
        df = df.select(list(columns))
    return _to_output(df, as_pandas)


def load_adaily_pit(
    start_date: str, end_date: str, columns: Sequence[str] | None = None,
    tickers: Sequence[str] | None = None, include_delisted: bool = True,
    validate: bool = True, as_pandas: bool = False,
) -> pl.DataFrame | pd.DataFrame:
    """Load active + optional delisted A-share daily bars with predicate pushdown and Pandera PIT checks."""
    s_dt, e_dt = _norm_date(start_date), _norm_date(end_date)
    if s_dt > e_dt:
        raise ValueError(f"start_date {s_dt} > end_date {e_dt}")
    dt_lo = datetime.fromisoformat(s_dt)
    dt_hi = datetime.fromisoformat(e_dt) + timedelta(hours=23, minutes=59, seconds=59)
    sel = _scan_cols(columns, ("date", "ticker", "close") if validate else ())
    ticker_list = [str(t) for t in tickers] if tickers is not None else None
    paths = [A_DAILY_PARQUET, A_DELISTED_PARQUET] if (include_delisted and A_DELISTED_PARQUET.exists()) else [A_DAILY_PARQUET]
    scans: list[pl.LazyFrame] = []
    for path in paths:
        lf = pl.scan_parquet(path).filter((pl.col("date") >= dt_lo) & (pl.col("date") <= dt_hi))
        if ticker_list is not None:
            lf = lf.filter(pl.col("ticker").is_in(ticker_list))
        if sel is not None:
            lf = lf.select(sel)
        scans.append(lf)
    df = pl.concat(scans, how="vertical").collect()
    if validate and not df.is_empty():
        pa.DataFrameSchema(
            {"date": pa.Column(pl.Datetime("ns"), nullable=False, checks=[pa.Check.ge(dt_lo), pa.Check.le(dt_hi)]),
             "ticker": pa.Column(str, nullable=False),
             "close": pa.Column(float, nullable=False, checks=[pa.Check.gt(0.0)])},
            unique=["date", "ticker"],
        ).validate(df)
    if columns is not None and validate:
        df = df.select(list(columns))
    return _to_output(df, as_pandas)


def load_5m_pit(
    signal_dates: Sequence[str], codes: Sequence[str] | None = None,
    max_trade_date: str | None = None, columns: Sequence[str] | None = None,
    as_pandas: bool = False,
) -> pl.DataFrame | pd.DataFrame:
    """Load 5m bars with strict signal_date vs trade_date separation (defaults to zero future dates)."""
    sig_list = sorted({_norm_date(d) for d in signal_dates})
    if not sig_list:
        raise ValueError("signal_dates cannot be empty")
    min_sig = sig_list[0]
    lf = pl.scan_parquet(FIVE_M_PARQUET)
    if max_trade_date is None:
        lf = lf.filter(pl.col("date").is_in(sig_list))
    else:
        max_td = _norm_date(max_trade_date)
        if max_td < min_sig:
            raise ValueError(f"max_trade_date {max_td} < min(signal_dates) {min_sig}")
        lf = lf.filter((pl.col("date") >= min_sig) & (pl.col("date") <= max_td))
    if codes is not None:
        lf = lf.filter(pl.col("c6").is_in([str(c).zfill(6) for c in codes]))
    sel = _scan_cols(columns, ("c6", "date", "close"))
    if sel is not None:
        lf = lf.select([c for c in sel if c != "trade_date"])
    df = lf.with_columns(pl.col("date").alias("trade_date")).collect()
    if not df.is_empty():
        pa.DataFrameSchema(
            {"c6": pa.Column(str, nullable=False), "trade_date": pa.Column(str, nullable=False),
             "close": pa.Column(float, nullable=False, checks=[pa.Check.ge(0.0)])}
        ).validate(df)
    if columns is not None:
        df = df.select(list(columns) if "trade_date" in columns else [*columns, "trade_date"])
    return _to_output(df, as_pandas)


def assert_no_future_5m_filter(
    events_df: pl.DataFrame | pd.DataFrame, five_m_df: pl.DataFrame | pd.DataFrame,
    signal_date_col: str = "signal_date", code_col: str = "code6",
    allow_post_signal_exit_dates: bool = False,
) -> dict[str, Any]:
    """Verify signal-date 5m alignment and block lookahead filtering on future trade_dates."""
    ev = pl.from_pandas(events_df) if isinstance(events_df, pd.DataFrame) else events_df
    fm = pl.from_pandas(five_m_df) if isinstance(five_m_df, pd.DataFrame) else five_m_df
    for req_col in (signal_date_col, code_col):
        if req_col not in ev.columns:
            raise KeyError(f"events_df missing required column: {req_col}")
    td_col = "trade_date" if "trade_date" in fm.columns else "date"
    fm_code_col = "code6" if "code6" in fm.columns else "c6"
    if td_col not in fm.columns or fm_code_col not in fm.columns:
        raise KeyError(f"five_m_df must contain ({td_col}, {fm_code_col})")
    sig_pairs = ev.select(
        pl.col(signal_date_col).cast(pl.String).str.slice(0, 10).alias("_d"),
        pl.col(code_col).cast(pl.String).str.zfill(6).alias("_c"),
    ).unique()
    fm_pairs = fm.select(
        pl.col(td_col).cast(pl.String).str.slice(0, 10).alias("_d"),
        pl.col(fm_code_col).cast(pl.String).str.zfill(6).alias("_c"),
    ).unique()
    max_sig = str(sig_pairs["_d"].max()) if not sig_pairs.is_empty() else ""
    max_td = str(fm_pairs["_d"].max()) if not fm_pairs.is_empty() else ""
    if not allow_post_signal_exit_dates and max_td and max_sig and max_td > max_sig:
        raise ValueError(f"Future 5m leak detected: max trade_date={max_td} > max signal_date={max_sig}")
    matched = sig_pairs.join(fm_pairs, on=["_d", "_c"], how="inner").height
    if not sig_pairs.is_empty() and matched == 0:
        raise ValueError("Zero signal-date 5m overlap: verify signal_date vs trade_date alignment")
    cov = round(100.0 * matched / sig_pairs.height, 2) if sig_pairs.height else 0.0
    return {"events": ev.height, "unique_signal_pairs": sig_pairs.height,
            "signal_covered_pairs": matched, "signal_coverage_pct": cov,
            "max_signal_date": max_sig, "max_5m_trade_date": max_td}


def load_s62_ssot(verify_sha: bool = True) -> dict[str, Any]:
    """Read-only loader for S6.2 5-year portfolio backtest SSOT with SHA256 and core-key validation."""
    if not S62_SSOT_PKL.exists() or not S62_SSOT_MANIFEST.exists():
        raise FileNotFoundError(f"Missing S6.2 SSOT files under {S62_SSOT_PKL.parent}")
    meta = json.loads(S62_SSOT_MANIFEST.read_text(encoding="utf-8"))
    if verify_sha:
        actual = hashlib.sha256(S62_SSOT_PKL.read_bytes()).hexdigest()
        expected = str(meta.get("pkl_sha256", ""))
        if actual != expected:
            raise ValueError(f"S62 SSOT SHA mismatch: {actual[:12]} != {expected[:12]}")
    with S62_SSOT_PKL.open("rb") as f:
        pkg = pickle.load(f)
    if not isinstance(pkg, dict) or not pkg:
        raise ValueError("S62 SSOT pickle is empty or not a dict")
    missing = [k for k in _SSOT_KEYS if k not in pkg]
    if missing:
        raise KeyError(f"S62 SSOT missing core keys: {missing}")
    for key in ("cal_m2", "cal_m3", "v2_s62", "v3_s62"):
        if len(pkg[key]) == 0:
            raise ValueError(f"S62 SSOT core field '{key}' is empty")
    pkg["manifest"] = meta
    return pkg


def get_compute_policy(task_kind: str = "cpu_sweep") -> dict[str, Any]:
    """Return adaptive M5 10-core parallel compute policy (auto-scales down on AMBER/RED RAM or thermal)."""
    root_dir = str(Path(__file__).resolve().parent.parent.parent)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    from infra.parallel_compute_policy import get_parallel_policy
    return get_parallel_policy(task_kind)


def run_parallel_sweep(fn: Any, param_grid: Sequence[Any], max_workers: int | None = None) -> list[Any]:
    """Execute top-level picklable backtest/factor sweep across M5 cores (auto-serial for <=2 items to avoid spawn overhead)."""
    items = list(param_grid)
    if len(items) <= 2:
        return [fn(x) for x in items]
    root_dir = str(Path(__file__).resolve().parent.parent.parent)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    from infra.parallel_compute_policy import map_parallel_cpu
    return map_parallel_cpu(fn, items, max_workers=max_workers)


def _sweep_worker_demo(bps: int) -> tuple[int, float, int]:
    """Top-level pure CPU S6.2 bootstrap/fee sweep kernel for parallel parity benchmark."""
    pkg = load_s62_ssot(verify_sha=False)
    v2 = pkg["v2_s62"]
    v3 = pkg["v3_s62"]
    rets: list[float] = []
    for df in (v2, v3):
        col = "net_ret" if "net_ret" in df.columns else ("ret_net" if "ret_net" in df.columns else df.columns[-1])
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        rets.extend(vals.tolist())
    adj = [r - (bps - 80) / 10000.0 for r in rets]
    # Heavy deterministic rolling compounding stress (8000 cyclic shifts)
    nav_acc = 0.0
    n = len(adj)
    for shift in range(8000):
        nav = 1.0
        for i in range(n):
            nav *= 1.0 + adj[(i + shift) % n]
        nav_acc += nav
    return bps, round(nav_acc / 8000.0, 6), n


def query_parquet_sql(
    sql: str, params: Sequence[Any] | Mapping[str, Any] | None = None, as_pandas: bool = False,
) -> pl.DataFrame | pd.DataFrame:
    """Execute read-only SQL over parquet files via in-memory DuckDB (adaptive threads, 4GB cap)."""
    threads = max(2, min(8, int(get_compute_policy("polars_single").get("polars_threads", 4))))
    conn = duckdb.connect(":memory:", read_only=False)
    try:
        conn.execute(f"SET memory_limit='4GB'; SET threads={threads};")
        rel = conn.sql(sql) if params is None else conn.sql(sql, params=params)
        df = rel.pl()
    finally:
        conn.close()
    return _to_output(df, as_pandas)


def run_selftest() -> int:
    """Run live 5-trading-day smoke test for all loader functions and anti-lookahead guard."""
    assert "yfinance" not in sys.modules
    last_5 = sorted(pl.scan_parquet(SFC_PARQUET).select("date").unique().sort("date", descending=True).head(5).collect()["date"].to_list())
    s_dt, e_dt = last_5[0], last_5[-1]
    t0 = time.perf_counter()
    sfc_df = load_sfc_pit(s_dt, e_dt, columns=["date", "code6", "close", "amt_yi"], validate=True)
    print(f"[PASS] load_sfc_pit: rows={len(sfc_df)}, pandera=OK, elapsed={(time.perf_counter() - t0) * 1000:.1f}ms")
    t1 = time.perf_counter()
    ad_df = load_adaily_pit(s_dt, e_dt, columns=["date", "ticker", "close", "amount"], include_delisted=True, validate=True)
    print(f"[PASS] load_adaily_pit: rows={len(ad_df)}, pandera=OK, elapsed={(time.perf_counter() - t1) * 1000:.1f}ms")
    t2 = time.perf_counter()
    assert isinstance(sfc_df, pl.DataFrame)
    sample_codes = sfc_df.filter(pl.col("date") == last_5[-2]).head(20)["code6"].to_list()
    fm_df = load_5m_pit(last_5[:4], codes=sample_codes)
    ev_df = sfc_df.filter((pl.col("date") == last_5[-2]) & pl.col("code6").is_in(sample_codes)).rename({"date": "signal_date"})
    chk = assert_no_future_5m_filter(ev_df, fm_df, signal_date_col="signal_date", code_col="code6")
    fm_future, leaked_blocked = load_5m_pit(last_5, codes=sample_codes[:5]), False
    try:
        assert_no_future_5m_filter(ev_df, fm_future, signal_date_col="signal_date", code_col="code6")
    except ValueError:
        leaked_blocked = True
    assert leaked_blocked, "Expected future 5m leak to be blocked"
    print(f"[PASS] load_5m_pit: rows={len(fm_df)}, cov={chk['signal_coverage_pct']}%, leak_blocked={leaked_blocked}, elapsed={(time.perf_counter() - t2) * 1000:.1f}ms")
    t3 = time.perf_counter()
    ssot = load_s62_ssot(verify_sha=True)
    print(f"[PASS] load_s62_ssot: version={ssot['version']}, v2_rows={len(ssot['v2_s62'])}, v3_rows={len(ssot['v3_s62'])}, elapsed={(time.perf_counter() - t3) * 1000:.1f}ms")
    t4 = time.perf_counter()
    sql = f"SELECT date, count(*) AS cnt FROM read_parquet('{SFC_PARQUET}') WHERE date >= ? AND date <= ? GROUP BY date ORDER BY date"
    sql_df = query_parquet_sql(sql, params=[s_dt, e_dt])
    print(f"[PASS] query_parquet_sql: rows={len(sql_df)}, elapsed={(time.perf_counter() - t4) * 1000:.1f}ms")
    return 0

def run_parallel_bench() -> int:
    """Compare single-core vs adaptive M5 multi-core sweep with strict diff=0 assertion."""
    pol = get_compute_policy("cpu_sweep")
    grid = list(range(40, 200, 10))  # 16 independent S6.2 fee-stress points
    t0 = time.perf_counter()
    seq = [_sweep_worker_demo(b) for b in grid]
    t_seq = time.perf_counter() - t0
    t1 = time.perf_counter()
    par = run_parallel_sweep(_sweep_worker_demo, grid)
    t_par = time.perf_counter() - t1
    assert seq == par, f"PARALLEL_DIFF_MISMATCH: {seq[:2]} != {par[:2]}"
    print(json.dumps({
        "ok": True, "diff_zero": True, "tasks": len(grid),
        "workers": pol["process_workers"], "memory_tier": pol["memory_tier"],
        "seq_s": round(t_seq, 3), "par_s": round(t_par, 3),
        "speedup": round(t_seq / max(t_par, 0.001), 2),
    }, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="astock PIT Polars/DuckDB + Pandera loader")
    parser.add_argument("--selftest", action="store_true", help="Run 5-day PIT selftest")
    parser.add_argument("--bench-parallel", action="store_true", help="Benchmark M5 parallel sweep vs single-core (diff=0)")
    args = parser.parse_args()
    if args.bench_parallel:
        return run_parallel_bench()
    return run_selftest() if args.selftest else (parser.print_help() or 0)

if __name__ == "__main__":
    raise SystemExit(main())
