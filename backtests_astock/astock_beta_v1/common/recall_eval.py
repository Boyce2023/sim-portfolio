#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
recall_eval.py
Evaluates dragon-event recall of an A-share trade ledger against
dragon_calendar_2020_2026.parquet.

Definition:
  A monthly dragon event (month, ticker) is considered "caught" if the trade
  ledger holds `ticker` for at least `min_hold_days` (default 5) trading days
  within that calendar month (`entry_date <= d < exit_date`).

Importable API:
  from recall_eval import evaluate_recall
  res = evaluate_recall("path/to/trades.csv", min_hold_days=5)

CLI usage:
  python3 recall_eval.py --trades path/to/trades.csv --out recall.json
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

COMMON_DIR = Path(__file__).resolve().parent
DEFAULT_CALENDAR = COMMON_DIR / "dragon_calendar_2020_2026.parquet"
DEFAULT_DATES_NPY = COMMON_DIR / "_cache/dates.npy"
DEFAULT_TICKERS_NPY = COMMON_DIR / "_cache/tickers.npy"
PRICE_A_DAILY = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db/a_daily.parquet")


def _load_trading_dates() -> np.ndarray:
    if DEFAULT_DATES_NPY.exists():
        return np.load(DEFAULT_DATES_NPY).astype("<U10")
    df = pd.read_parquet(PRICE_A_DAILY, filters=[("ticker", "=", "000001.SZ")], columns=["date"])
    return np.array(sorted(df["date"].dt.strftime("%Y-%m-%d").unique()), dtype="<U10")


def _normalize_ticker(tk: str, code_to_ticker: dict[str, str]) -> str:
    s = str(tk).strip().upper()
    if s.endswith((".SZ", ".SH", ".BJ")):
        return s
    c6 = s.zfill(6)
    if c6 in code_to_ticker:
        return code_to_ticker[c6]
    if c6.startswith(("6", "9")):
        return f"{c6}.SH"
    if c6.startswith(("0", "3", "2")):
        return f"{c6}.SZ"
    return f"{c6}.BJ"


def _load_trades_df(trades: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(trades, pd.DataFrame):
        df = trades.copy()
    else:
        p = Path(trades)
        if p.suffix.lower() == ".parquet":
            df = pd.read_parquet(p)
        else:
            df = pd.read_csv(p)
    req = {"ticker", "entry_date", "exit_date"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Trades input missing required columns: {sorted(missing)}")
    return df


def evaluate_recall(
    trades: str | Path | pd.DataFrame,
    calendar_path: str | Path | None = None,
    min_hold_days: int = 5,
    years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026),
) -> dict:
    """Compute dragon-event recall overall and by year (2020..2026)."""
    cal_p = Path(calendar_path) if calendar_path is not None else DEFAULT_CALENDAR
    if not cal_p.exists():
        csv_fallback = cal_p.with_suffix(".csv")
        if csv_fallback.exists():
            cal_p = csv_fallback
        else:
            raise FileNotFoundError(f"Dragon calendar not found: {cal_p}")
    cal_df = pd.read_parquet(cal_p) if cal_p.suffix.lower() == ".parquet" else pd.read_csv(cal_p)
    cal_df["year"] = cal_df["month"].astype(str).str[:4].astype(int)
    cal_df = cal_df[cal_df["year"].isin(years)].copy().reset_index(drop=True)

    dates = _load_trading_dates()
    last_cal_date = str(dates[-1])

    code_to_ticker: dict[str, str] = {}
    if DEFAULT_TICKERS_NPY.exists():
        for tk in np.load(DEFAULT_TICKERS_NPY):
            s = str(tk)
            code_to_ticker[s[:6]] = s

    tr = _load_trades_df(trades)
    held_days_by_tk_month: dict[tuple[str, str], set[str]] = {}

    for row in tr.itertuples(index=False):
        tk = _normalize_ticker(getattr(row, "ticker"), code_to_ticker)
        ent = str(getattr(row, "entry_date"))[:10]
        raw_exit = getattr(row, "exit_date")
        if pd.isna(raw_exit) or not str(raw_exit).strip() or str(raw_exit).strip().lower() == "nan":
            i0 = int(np.searchsorted(dates, ent, side="left"))
            i1 = len(dates)
        else:
            ext = str(raw_exit)[:10]
            i0 = int(np.searchsorted(dates, ent, side="left"))
            i1 = int(np.searchsorted(dates, ext, side="left"))
            if ext > last_cal_date:
                i1 = len(dates)
        if i1 <= i0:
            continue
        for d in dates[i0:i1]:
            ds = str(d)
            held_days_by_tk_month.setdefault((tk, ds[:7]), set()).add(ds)

    caught_flags: list[bool] = []
    held_counts: list[int] = []
    caught_details: list[dict] = []

    for row in cal_df.itertuples(index=False):
        key = (str(row.ticker), str(row.month))
        n_held = len(held_days_by_tk_month.get(key, set()))
        is_caught = n_held >= int(min_hold_days)
        caught_flags.append(is_caught)
        held_counts.append(n_held)
        if is_caught:
            nxt = getattr(row, "next_month_in_top5pct")
            caught_details.append({
                "month": str(row.month),
                "rank": int(row.rank),
                "ticker": str(row.ticker),
                "name": str(row.name),
                "ret_pct": round(float(row.ret_pct), 2),
                "sw1": str(row.sw1),
                "sw2": str(row.sw2),
                "held_days_in_month": int(n_held),
                "next_month_in_top5pct": None if pd.isna(nxt) else bool(nxt),
            })

    cal_df["caught"] = caught_flags
    cal_df["held_days_in_month"] = held_counts

    total_events = int(len(cal_df))
    caught_events = int(cal_df["caught"].sum())
    recall_rate = round(caught_events / total_events, 4) if total_events > 0 else 0.0

    months_total = int(cal_df["month"].nunique())
    months_caught_any = int(cal_df.groupby("month")["caught"].any().sum())

    by_year: dict[str, dict] = {}
    for yr in years:
        sub = cal_df[cal_df["year"] == yr]
        tot_y = int(len(sub))
        cat_y = int(sub["caught"].sum())
        rr = round(cat_y / tot_y, 4) if tot_y > 0 else 0.0
        by_year[str(yr)] = {
            "total_dragon_events": tot_y,
            "caught_events": cat_y,
            "recall_rate": rr,
            "recall_rate_pct": round(rr * 100.0, 2),
            "months_total": int(sub["month"].nunique()),
            "months_caught_any": int(sub.groupby("month")["caught"].any().sum()) if tot_y > 0 else 0,
        }

    # Breakdown by sustained mainline vs single-month rotation
    by_regime: dict[str, dict] = {}
    for label, mask in [
        ("sustained_mainline", cal_df["next_month_in_top5pct"] == True),  # noqa: E712
        ("rotation", cal_df["next_month_in_top5pct"] == False),  # noqa: E712
        ("unknown_latest_month", cal_df["next_month_in_top5pct"].isna()),
    ]:
        sub = cal_df[mask]
        tot_r = int(len(sub))
        cat_r = int(sub["caught"].sum()) if tot_r > 0 else 0
        by_regime[label] = {
            "total_events": tot_r,
            "caught_events": cat_r,
            "recall_rate": round(cat_r / tot_r, 4) if tot_r > 0 else 0.0,
            "recall_rate_pct": round((cat_r / tot_r) * 100.0, 2) if tot_r > 0 else 0.0,
        }

    return {
        "min_hold_days": int(min_hold_days),
        "calendar_path": str(cal_p),
        "n_input_trades": int(len(tr)),
        "total_dragon_events": total_events,
        "caught_events": caught_events,
        "recall_rate": recall_rate,
        "recall_rate_pct": round(recall_rate * 100.0, 2),
        "months_total": months_total,
        "months_caught_any": months_caught_any,
        "month_recall_rate_pct": round((months_caught_any / months_total) * 100.0, 2) if months_total > 0 else 0.0,
        "by_year": by_year,
        "by_regime": by_regime,
        "caught_details": caught_details,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate dragon-event recall for an A-share trade CSV.")
    ap.add_argument("--trades", required=True, help="Path to trade CSV/parquet with ticker, entry_date, exit_date.")
    ap.add_argument("--calendar", default=str(DEFAULT_CALENDAR), help="Path to dragon_calendar_2020_2026.parquet.")
    ap.add_argument("--min-hold-days", type=int, default=5, help="Minimum trading days held in month to count as caught.")
    ap.add_argument("--out", default="", help="Optional path to save output JSON.")
    args = ap.parse_args()

    res = evaluate_recall(
        trades=args.trades,
        calendar_path=args.calendar,
        min_hold_days=args.min_hold_days,
    )
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
