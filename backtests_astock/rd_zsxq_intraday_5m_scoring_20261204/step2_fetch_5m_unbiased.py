#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_fetch_5m_unbiased.py — Fetch unbiased 5m K-lines via Baostock (adjustflag='3', zero yfinance)."""
from __future__ import annotations

import datetime
import socket
import sys
import time
from pathlib import Path

import baostock as bs
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
socket.setdefaulttimeout(12.0)

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR  # noqa: E402

MANIFEST_PQ = CACHE_DIR / "fetch_manifest.parquet"
TRUTH_PQ = CACHE_DIR / "daily_truth_2025_2026.parquet"
OUT_5M_PQ = CACHE_DIR / "intraday_5m_unbiased.parquet"


def build_queries(pairs: list[tuple[str, str]]) -> list[tuple[str, str, str, set[str]]]:
    by_code: dict[str, list[str]] = {}
    for c6, dt in pairs:
        by_code.setdefault(c6, []).append(dt)
    queries: list[tuple[str, str, str, set[str]]] = []
    for c6, dts in sorted(by_code.items()):
        dts = sorted(set(dts))
        s_dt = e_dt = dts[0]
        cset = {dts[0]}
        for d in dts[1:]:
            if (datetime.date.fromisoformat(d) - datetime.date.fromisoformat(e_dt)).days <= 25:
                e_dt = d
                cset.add(d)
            else:
                queries.append((c6, s_dt, e_dt, cset))
                s_dt = e_dt = d
                cset = {d}
        queries.append((c6, s_dt, e_dt, cset))
    return queries


def main() -> None:
    t0 = time.time()
    man = pd.read_parquet(MANIFEST_PQ)
    truth = pd.read_parquet(TRUTH_PQ, columns=["dt", "c6", "open"])
    raw_open_map = {(str(r.c6), str(r.dt)): float(r.open) for r in truth.itertuples(index=False)}

    existing_df = pd.DataFrame()
    have_pairs: set[tuple[str, str]] = set()
    if OUT_5M_PQ.exists():
        existing_df = pd.read_parquet(OUT_5M_PQ)
        have_pairs = set(zip(existing_df["c6"].astype(str).str.zfill(6), existing_df["dt"].astype(str).str[:10]))

    all_pairs = list(zip(man["c6"].astype(str).str.zfill(6), man["dt"].astype(str).str[:10]))
    todo = [p for p in all_pairs if p not in have_pairs]
    print(f"[step2] manifest={len(all_pairs)}, cached={len(have_pairs)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    queries = build_queries(todo)
    print(f"[step2] grouped into {len(queries)} Baostock queries", flush=True)

    lg = bs.login()
    assert lg.error_code == "0", f"Baostock login fail: {lg.error_msg}"

    rows_out: list[tuple] = []
    no_data = 0
    mismatch = 0

    def _flush_checkpoint(cur_rows: list[tuple]) -> pd.DataFrame:
        nonlocal existing_df
        if not cur_rows:
            return existing_df
        nd = pd.DataFrame(cur_rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        comb = pd.concat([existing_df, nd], ignore_index=True) if not existing_df.empty else nd
        comb = comb.drop_duplicates(["c6", "dt", "hhmm_int"], keep="last").sort_values(["c6", "dt", "hhmm_int"]).reset_index(drop=True)
        comb.to_parquet(OUT_5M_PQ, index=False)
        existing_df = comb
        return comb

    try:
        for qi, (c6, s_dt, e_dt, t_dts) in enumerate(queries, 1):
            bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
            fetched: list[list[str]] = []
            for attempt in range(2):
                try:
                    rs = bs.query_history_k_data_plus(
                        bc, "date,time,open,high,low,close,volume,amount",
                        start_date=s_dt, end_date=e_dt, frequency="5", adjustflag="3",
                    )
                    if rs.error_code == "0":
                        while rs.next():
                            fetched.append(rs.get_row_data())
                        break
                except Exception:
                    try:
                        bs.logout()
                    except Exception:
                        pass
                    time.sleep(0.5)
                    bs.login()
            if not fetched:
                no_data += len(t_dts)
            else:
                by_d: dict[str, list[tuple]] = {}
                for rr in fetched:
                    dt_r = str(rr[0])[:10]
                    if dt_r not in t_dts:
                        continue
                    hh = int(str(rr[1])[8:12])
                    by_d.setdefault(dt_r, []).append((
                        c6, dt_r, hh,
                        float(rr[2] or 0.0), float(rr[3] or 0.0), float(rr[4] or 0.0), float(rr[5] or 0.0),
                        float(rr[6] or 0.0), float(rr[7] or 0.0),
                    ))
                for dt_r, blist in by_d.items():
                    o_day = raw_open_map.get((c6, dt_r), 0.0)
                    o_5m = blist[0][3]
                    if o_day > 0 and o_5m > 0 and abs(o_5m / o_day - 1.0) > 0.03:
                        mismatch += 1
                    rows_out.extend(blist)

            if qi % 150 == 0 or qi == len(queries):
                _flush_checkpoint(rows_out)
                rows_out.clear()
                print(f"  [{qi}/{len(queries)}] elapsed={time.time()-t0:.1f}s, cached_rows={len(existing_df):,}, no_data={no_data}, mismatch={mismatch}", flush=True)
    finally:
        if rows_out:
            _flush_checkpoint(rows_out)
        try:
            bs.logout()
        except Exception:
            pass
    print(f"[step2 DONE] total_rows={len(existing_df):,}, pairs={existing_df[['c6','dt']].drop_duplicates().shape[0]}, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
