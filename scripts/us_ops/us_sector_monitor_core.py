"""Core Polars loaders & US-native 4 style seesaw calculators (Step 5)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
TAX_PRICES = ROOT / "sim-portfolio/data/us_mainline_master/us_taxonomy_prices_1b_plus.parquet"
ALL_DAILY = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"
ALL_SERIES = ROOT / "sim-portfolio/data/us_price_db/all_series.parquet"
PORTFOLIO = ROOT / "sim-portfolio/portfolio_state.json"
SSOT_PATH = ROOT / "sim-portfolio/data/us_research_verdicts_ssot.json"
CATALYST_PATH = ROOT / "sim-portfolio/data/us_catalyst_calendar_latest.json"

SEESAW_SPECS: list[dict[str, Any]] = [
    {"id": "S1_AI_HW_VS_SAAS", "name": "AI硬件基建 vs 传统软件SaaS", "long_s": ["SMH"], "short_s": ["IGV"]},
    {"id": "S2_VERTICAL_VS_CHIPTAX", "name": "垂直整合大厂 vs 芯片税/高杠杆云", "long_eq": ["GOOG", "META", "AMZN"], "short_eq": ["MSFT", "ORCL"]},
    {"id": "S3_RATE_REAL_VS_DURATION", "name": "高利率通胀受益 vs 长久期成长", "long_s": ["XLE", "GDX", "XLF"], "short_s": ["XBI", "ARKK"]},
    {"id": "S4_DEFENSIVE_VS_CYCLICAL", "name": "防御医疗必需 vs 高Beta周期工业", "long_s": ["XLV", "XLP", "XLU"], "short_s": ["XLI", "XLY", "SMH"]},
]


def _calc_from_lists(pxs: list[float], vols: list[float], lookbacks: tuple[int, ...]) -> dict[str, float]:
    cur = float(pxs[-1])
    row: dict[str, float] = {"px": round(cur, 3)}
    for lb in lookbacks:
        if len(pxs) > lb and float(pxs[-1 - lb]) > 0:
            row[f"r{lb}d"] = round((cur / float(pxs[-1 - lb]) - 1.0) * 100.0, 2)
    if len(vols) >= 25:
        v5 = sum(float(v) for v in vols[-5:]) / 5.0
        v20 = sum(float(v) for v in vols[-25:-5]) / 20.0
        row["vol_ratio_5v20"] = round(v5 / v20, 2) if v20 > 0 else 1.0
    return row


def load_series_returns(symbols: list[str], lookbacks: tuple[int, ...] = (5, 20, 60)) -> tuple[str, dict[str, dict[str, float]]]:
    df = pl.scan_parquet(ALL_SERIES).filter(pl.col("series").is_in(symbols)).select(["date", "series", "value"]).sort(["series", "date"]).collect()
    as_of = str(df["date"].max())[:10] if df.height else ""
    out: dict[str, dict[str, float]] = {}
    for (sym,), sub in df.partition_by("series", as_dict=True).items():
        vals = sub["value"].drop_nulls().to_list()
        if len(vals) >= 2:
            out[str(sym)] = _calc_from_lists(vals, [], lookbacks)
    return as_of, out


def load_equity_metrics(tickers: list[str], lookbacks: tuple[int, ...] = (5, 20, 60)) -> tuple[str, dict[str, dict[str, float]]]:
    tks = sorted({t.upper() for t in tickers if t})
    out: dict[str, dict[str, float]] = {}
    as_of = ""
    for path in (TAX_PRICES, ALL_DAILY):
        need = [t for t in tks if t not in out]
        if not need or not path.exists():
            continue
        df = pl.scan_parquet(path).filter(pl.col("ticker").is_in(need)).select(["date", "ticker", "adj_close", "volume"]).sort(["ticker", "date"]).collect()
        if df.height and not as_of:
            as_of = str(df["date"].max())[:10]
        for (tk,), sub in df.partition_by("ticker", as_dict=True).items():
            sub_c = sub.drop_nulls("adj_close")
            if sub_c.height >= 2:
                out[str(tk)] = _calc_from_lists(sub_c["adj_close"].to_list(), sub_c["volume"].fill_null(0.0).to_list(), lookbacks)
    return as_of, out


def compute_seesaws(ser: dict[str, dict[str, float]], eq: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    res: list[dict[str, Any]] = []
    for sp in SEESAW_SPECS:
        item: dict[str, Any] = {"id": sp["id"], "name": sp["name"]}
        src = eq if "long_eq" in sp else ser
        ls, ss = (sp.get("long_eq") or sp.get("long_s") or []), (sp.get("short_eq") or sp.get("short_s") or [])
        for lb in (5, 20, 60):
            k = f"r{lb}d"
            lv = [src[x][k] for x in ls if x in src and k in src[x]]
            sv = [src[x][k] for x in ss if x in src and k in src[x]]
            if lv and sv:
                item[f"spread_{lb}d_pp"] = round(sum(lv) / len(lv) - sum(sv) / len(sv), 2)
        res.append(item)
    return res


def load_holdings_ssot_catalysts() -> tuple[dict[str, float], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    st = json.loads(PORTFOLIO.read_text(encoding="utf-8"))
    us = st["accounts"]["us"]
    nav = float(us["total_assets"]) or 1.0
    held = {str(p["ticker"]).upper(): round(float(p["shares"]) * float(p["current_price"]) / nav * 100.0, 1) for p in us["positions"]}
    ssot_raw = json.loads(SSOT_PATH.read_text(encoding="utf-8")) if SSOT_PATH.exists() else {}
    cat_raw = json.loads(CATALYST_PATH.read_text(encoding="utf-8")) if CATALYST_PATH.exists() else {}
    return held, ssot_raw.get("tickers", {}), list(cat_raw.get("events", []))
