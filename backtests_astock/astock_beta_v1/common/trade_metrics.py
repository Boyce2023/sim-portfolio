#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
trade_metrics.py
Evaluates per-trade holding-period performance against the concurrent tradable
A-share pool (non-ST, non-BSE, pre-signal 20d avg turnover >= 200M RMB).

Computes for every trade (entry open -> exit open, adjusted via close/qfq_factor,
deducting 0.003 round-trip transaction cost):
  - trade_ret_pct
  - pool_size
  - pool_percentile (0..100 within concurrent tradable pool)
  - is_true_dragon (pool_percentile >= 95.0, i.e., top 5%)
  - top1_ret_pct (+ top1_ticker, top1_name)
  - top5_median_ret_pct
  - top20_median_ret_pct
  - gap_to_top1_pct, gap_to_top5_med_pct, gap_to_top20_med_pct

Importable API:
  from trade_metrics import evaluate_trades
  res = evaluate_trades("path/to/trades.csv", fee_round_trip=0.003)

CLI usage:
  python3 trade_metrics.py --trades path/to/trades.csv --out-json metrics.json --out-csv metrics_trades.csv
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
DEFAULT_CACHE_DIR = COMMON_DIR / "_cache"


def _ensure_cache(cache_dir: Path) -> None:
    req = ["dates.npy", "tickers.npy", "adj_open.npy", "adj_c_ff.npy", "amt20_pre.npy", "valid_trade.npy", "is_st.npy"]
    if all((cache_dir / f).exists() for f in req):
        return
    if cache_dir == DEFAULT_CACHE_DIR:
        import build_common_base
        build_common_base.build_cache()
    else:
        raise FileNotFoundError(f"Cache incomplete in {cache_dir}; run build_common_base.py first.")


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
        df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
    req = {"ticker", "entry_date", "exit_date"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Trades input missing required columns: {sorted(missing)}")
    return df


def _summarize(df: pd.DataFrame) -> dict:
    ok = df[df["status"] == "OK"].copy()
    n = int(len(ok))
    if n == 0:
        return {"n_trades": 0}
    rets = ok["trade_ret_pct"].to_numpy(dtype=np.float64)
    wins = rets[rets > 0.0]
    losses = rets[rets <= 0.0]
    wr = float(np.mean(rets > 0.0)) * 100.0
    avg_w = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_l = float(np.mean(np.abs(losses))) if len(losses) > 0 else 0.0
    plr = round(avg_w / avg_l, 3) if avg_l > 1e-9 else (999.0 if avg_w > 0 else 0.0)
    td_hits = int(ok["is_true_dragon"].sum())
    return {
        "n_trades": n,
        "win_rate_pct": round(wr, 2),
        "profit_loss_ratio": plr,
        "mean_ret_pct": round(float(np.mean(rets)), 2),
        "median_ret_pct": round(float(np.median(rets)), 2),
        "true_dragon_hits": td_hits,
        "true_dragon_hit_rate_pct": round((td_hits / n) * 100.0, 2),
        "mean_pool_percentile": round(float(ok["pool_percentile"].mean()), 2),
        "median_pool_percentile": round(float(ok["pool_percentile"].median()), 2),
        "median_top1_ret_pct": round(float(ok["top1_ret_pct"].median()), 2),
        "median_top5_med_ret_pct": round(float(ok["top5_median_ret_pct"].median()), 2),
        "median_top20_med_ret_pct": round(float(ok["top20_median_ret_pct"].median()), 2),
        "median_gap_to_top1_pct": round(float(ok["gap_to_top1_pct"].median()), 2),
        "median_gap_to_top5_med_pct": round(float(ok["gap_to_top5_med_pct"].median()), 2),
        "median_gap_to_top20_med_pct": round(float(ok["gap_to_top20_med_pct"].median()), 2),
    }


def evaluate_trades(
    trades: str | Path | pd.DataFrame,
    fee_round_trip: float = 0.003,
    cache_dir: str | Path | None = None,
    min_turnover_rmb: float = 2e8,
) -> dict:
    """
    Evaluate each trade against the concurrent tradable pool [entry_date, exit_date].
    Returns summary statistics (all / 2020-2026 / 2022-2026) and per-trade details.
    """
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    _ensure_cache(cdir)

    dates = np.load(cdir / "dates.npy").astype("<U10")
    tickers = np.load(cdir / "tickers.npy")
    names_fb: dict[str, str] = {}
    fb_p = cdir / "names_fallback.json"
    if fb_p.exists():
        names_fb = json.loads(fb_p.read_text(encoding="utf-8"))

    ao_mm = np.load(cdir / "adj_open.npy", mmap_mode="r")
    ac_ff_mm = np.load(cdir / "adj_c_ff.npy", mmap_mode="r")
    amt20_mm = np.load(cdir / "amt20_pre.npy", mmap_mode="r")
    vt_mm = np.load(cdir / "valid_trade.npy", mmap_mode="r")
    st_mm = np.load(cdir / "is_st.npy", mmap_mode="r")

    T = len(dates)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    code_to_ticker = {str(t)[:6]: str(t) for t in tickers}

    tr = _load_trades_df(trades)
    net_mult = 1.0 - float(fee_round_trip)

    rows_out: list[dict] = []
    for idx_row, row in enumerate(tr.itertuples(index=False)):
        raw_tk = str(getattr(row, "ticker"))
        tk = _normalize_ticker(raw_tk, code_to_ticker)
        ent_raw = str(getattr(row, "entry_date"))[:10]
        ext_raw_val = getattr(row, "exit_date")
        ext_raw = str(dates[-1]) if (pd.isna(ext_raw_val) or not str(ext_raw_val).strip() or str(ext_raw_val).strip().lower() == "nan") else str(ext_raw_val)[:10]

        j = t2j.get(tk)
        if j is None:
            rows_out.append({
                "trade_idx": idx_row, "ticker": tk, "name": names_fb.get(tk[:6], ""),
                "entry_date": ent_raw, "exit_date": ext_raw, "entry_year": int(ent_raw[:4]),
                "status": "TICKER_NOT_FOUND",
            })
            continue

        if ent_raw in d2i:
            t_ent = d2i[ent_raw]
        else:
            t_ent = int(np.searchsorted(dates, ent_raw, side="left"))
            if t_ent >= T:
                rows_out.append({
                    "trade_idx": idx_row, "ticker": tk, "name": names_fb.get(tk[:6], ""),
                    "entry_date": ent_raw, "exit_date": ext_raw, "entry_year": int(ent_raw[:4]),
                    "status": "ENTRY_OUT_OF_RANGE",
                })
                continue

        if ext_raw in d2i:
            t_ext = d2i[ext_raw]
        else:
            t_ext = min(T - 1, int(np.searchsorted(dates, ext_raw, side="left")))

        if t_ext <= t_ent:
            rows_out.append({
                "trade_idx": idx_row, "ticker": tk, "name": names_fb.get(tk[:6], ""),
                "entry_date": ent_raw, "exit_date": ext_raw, "entry_year": int(ent_raw[:4]),
                "status": "INVALID_WINDOW",
            })
            continue

        px_in = float(ao_mm[t_ent, j])
        ent_src = "open"
        if not (np.isfinite(px_in) and px_in > 0):
            px_in = float(ac_ff_mm[t_ent, j])
            ent_src = "ff_close"

        px_out = float(ao_mm[t_ext, j]) if (bool(vt_mm[t_ext, j]) and np.isfinite(ao_mm[t_ext, j]) and ao_mm[t_ext, j] > 0) else float(ac_ff_mm[t_ext, j])
        ext_src = "open" if (bool(vt_mm[t_ext, j]) and np.isfinite(ao_mm[t_ext, j]) and ao_mm[t_ext, j] > 0) else "ff_close"

        if not (np.isfinite(px_in) and px_in > 0 and np.isfinite(px_out) and px_out > 0):
            rows_out.append({
                "trade_idx": idx_row, "ticker": tk, "name": names_fb.get(tk[:6], ""),
                "entry_date": ent_raw, "exit_date": ext_raw, "entry_year": int(ent_raw[:4]),
                "status": "MISSING_PRICE",
            })
            continue

        trade_ret = (px_out / px_in) * net_mult - 1.0
        trade_ret_pct = trade_ret * 100.0

        # Concurrent tradable pool on entry_date
        vt_in = np.array(vt_mm[t_ent], dtype=bool)
        st_in = np.array(st_mm[t_ent], dtype=bool)
        a20_in = np.array(amt20_mm[t_ent], dtype=np.float64)
        ao_in = np.array(ao_mm[t_ent], dtype=np.float64)
        pool_mask = vt_in & (~st_in) & np.isfinite(a20_in) & (a20_in >= min_turnover_rmb) & np.isfinite(ao_in) & (ao_in > 0)
        in_pool = bool(pool_mask[j])

        pool_js = np.flatnonzero(pool_mask)
        vt_out = np.array(vt_mm[t_ext, pool_js], dtype=bool)
        ao_out = np.array(ao_mm[t_ext, pool_js], dtype=np.float64)
        ac_out = np.array(ac_ff_mm[t_ext, pool_js], dtype=np.float64)
        p_exit = np.where(vt_out & np.isfinite(ao_out) & (ao_out > 0), ao_out, ac_out)
        p_entry = ao_in[pool_js]
        ok_p = np.isfinite(p_exit) & (p_exit > 0)
        pool_js = pool_js[ok_p]
        pool_rets = (p_exit[ok_p] / p_entry[ok_p]) * net_mult - 1.0

        pool_size = int(len(pool_rets))
        if pool_size == 0:
            rows_out.append({
                "trade_idx": idx_row, "ticker": tk, "name": names_fb.get(tk[:6], ""),
                "entry_date": ent_raw, "exit_date": ext_raw, "entry_year": int(ent_raw[:4]),
                "status": "EMPTY_POOL",
            })
            continue

        order = np.argsort(-pool_rets)
        sorted_rets = pool_rets[order]
        sorted_js = pool_js[order]

        pct_rank = float(np.mean(pool_rets <= trade_ret)) * 100.0
        is_td = bool(pct_rank >= 95.0)
        top1_ret_pct = float(sorted_rets[0]) * 100.0
        top5_med_pct = float(np.median(sorted_rets[:min(5, pool_size)])) * 100.0
        top20_med_pct = float(np.median(sorted_rets[:min(20, pool_size)])) * 100.0
        top1_tk = str(tickers[sorted_js[0]])

        name_col = getattr(row, "name", None)
        tr_name = str(name_col).strip() if (name_col is not None and pd.notna(name_col) and str(name_col).strip()) else names_fb.get(tk[:6], "")

        rows_out.append({
            "trade_idx": idx_row,
            "ticker": tk,
            "name": tr_name,
            "entry_date": str(dates[t_ent]),
            "exit_date": str(dates[t_ext]),
            "entry_year": int(str(dates[t_ent])[:4]),
            "hold_trading_days": int(t_ext - t_ent),
            "in_tradable_pool": in_pool,
            "entry_px_src": ent_src,
            "exit_px_src": ext_src,
            "trade_ret_pct": round(trade_ret_pct, 2),
            "pool_size": pool_size,
            "pool_percentile": round(pct_rank, 2),
            "is_true_dragon": is_td,
            "top1_ticker": top1_tk,
            "top1_name": names_fb.get(top1_tk[:6], ""),
            "top1_ret_pct": round(top1_ret_pct, 2),
            "top5_median_ret_pct": round(top5_med_pct, 2),
            "top20_median_ret_pct": round(top20_med_pct, 2),
            "gap_to_top1_pct": round(top1_ret_pct - trade_ret_pct, 2),
            "gap_to_top5_med_pct": round(top5_med_pct - trade_ret_pct, 2),
            "gap_to_top20_med_pct": round(top20_med_pct - trade_ret_pct, 2),
            "status": "OK",
        })

    out_df = pd.DataFrame(rows_out)
    ok_2020 = out_df[out_df["entry_year"] >= 2020]
    ok_2022 = out_df[out_df["entry_year"] >= 2022]

    return {
        "fee_round_trip": float(fee_round_trip),
        "min_turnover_rmb": float(min_turnover_rmb),
        "summary_all": _summarize(out_df),
        "summary_2020_2026": _summarize(ok_2020),
        "summary_2022_2026": _summarize(ok_2022),
        "trades": rows_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate per-trade metrics vs concurrent tradable A-share pool.")
    ap.add_argument("--trades", required=True, help="Path to trade CSV/parquet with ticker, entry_date, exit_date.")
    ap.add_argument("--fee-rt", type=float, default=0.003, help="Round-trip transaction cost (default 0.003).")
    ap.add_argument("--min-turnover", type=float, default=2e8, help="Min 20d avg turnover RMB (default 2e8).")
    ap.add_argument("--out-json", default="", help="Optional path to save full output JSON.")
    ap.add_argument("--out-csv", default="", help="Optional path to save per-trade metrics CSV.")
    args = ap.parse_args()

    res = evaluate_trades(
        trades=args.trades,
        fee_round_trip=args.fee_rt,
        min_turnover_rmb=args.min_turnover,
    )
    if args.out_json:
        jp = Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_csv:
        cp = Path(args.out_csv)
        cp.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["trades"]).to_csv(cp, index=False, encoding="utf-8-sig")

    compact = {
        "fee_round_trip": res["fee_round_trip"],
        "summary_all": res["summary_all"],
        "summary_2020_2026": res["summary_2020_2026"],
        "summary_2022_2026": res["summary_2022_2026"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
