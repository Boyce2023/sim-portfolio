#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 1A: Load 2Y SSOT, audited 20261215 pools, CSI300, and compute stock-day open/close bars."""
from __future__ import annotations
import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
POOLS_1215 = ROOT / "sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261215.json"
POOLS_LIVE = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
CSI_PQ = ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
CSI_JSON = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w5_astock2_track_alpha/csi300_2y_cache.json"
COST_RT = 1.20  # 120 bps round-trip


def limit_up_thresh(code: str) -> float:
    if code.startswith(("30", "68")):
        return 19.5
    if code.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def load_pools_json(path: Path) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for _l1, arr in raw.get("l1_segments", {}).items():
        for item in arr:
            seg = str(item["seg"]).strip()
            out[seg] = list(dict.fromkeys(str(c).split(".")[0].zfill(6) for c in item["codes"] if c))
    return out


def load_csi300() -> dict[str, tuple[float, float]]:
    m: dict[str, tuple[float, float]] = {}
    if CSI_PQ.exists():
        for r in pd.read_parquet(CSI_PQ).itertuples(index=False):
            m[str(r.date)[:10]] = (float(r.csi300_open), float(r.csi300_close))
    if CSI_JSON.exists():
        j = json.loads(CSI_JSON.read_text(encoding="utf-8"))
        rows = j.get("data") or j.get("rows") or j if isinstance(j, dict) else j
        if isinstance(rows, dict):
            for d, v in rows.items():
                if isinstance(v, dict):
                    m[str(d)[:10]] = (float(v.get("open", v.get("close", 0))), float(v.get("close", 0)))
                elif isinstance(v, (int, float)):
                    m[str(d)[:10]] = (float(v), float(v))
        elif isinstance(rows, list):
            for r in rows:
                d = str(r.get("date", ""))[:10]
                if d:
                    m[d] = (float(r.get("open", r.get("close", 0))), float(r.get("close", 0)))
    return m


def load_daily_bars(codes: list[str], date_min: str = "2024-11-15") -> tuple[pd.DataFrame, list[str]]:
    con = duckdb.connect(":memory:")
    c_in = ",".join(f"'{c}'" for c in sorted(set(codes)))
    df = con.execute(f"""
        SELECT strftime(date, '%Y-%m-%d') AS dt, substr(ticker, 1, 6) AS code,
               open / NULLIF(qfq_factor, 0) AS aopen,
               high / NULLIF(qfq_factor, 0) AS ahigh,
               low / NULLIF(qfq_factor, 0) AS alow,
               close / NULLIF(qfq_factor, 0) AS aclose,
               volume, amount, close * oshare AS mcap
        FROM read_parquet('{DAILY_PQ}')
        WHERE date >= '{date_min}' AND substr(ticker, 1, 6) IN ({c_in})
        ORDER BY code, dt
    """).df()
    all_dts = sorted(df["dt"].unique().tolist())
    return df, all_dts


def clustered_t(df: pd.DataFrame, col: str, cluster_col: str = "buy_date") -> tuple[float, float]:
    s = df[[col, cluster_col]].dropna()
    if len(s) < 3:
        return (float(s[col].mean()) if len(s) else np.nan), np.nan
    g = s.groupby(cluster_col)[col].mean()
    mu = float(g.mean())
    sd = float(g.std(ddof=1)) if len(g) > 1 else 0.0
    t = mu / (sd / np.sqrt(len(g))) if sd > 1e-9 else np.nan
    return mu, float(t)
