#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_fetch_exit_5m.py — Fetch T+1..T+5 exit-window 5m bars via Baostock adjustflag=3 for candidate trades."""
from __future__ import annotations

import datetime
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import baostock as bs
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR, DAILY_TRUTH_PQ  # noqa: E402

EXIT_5M_PQ = CACHE_DIR / "exit_5m_20cm.parquet"
MAIN_5M_PQ = CACHE_DIR / "intraday_5m_20cm_full.parquet"
EXIT_TARGETS_PQ = CACHE_DIR / "exit_fetch_targets.parquet"


def build_queries(pairs: list[tuple[str, str]], max_gap: int = 5) -> list[tuple[str, str, str, set[str]]]:
    by_code: dict[str, list[str]] = {}
    for c6, dt in pairs:
        by_code.setdefault(c6, []).append(dt)
    queries: list[tuple[str, str, str, set[str]]] = []
    for c6, dts in sorted(by_code.items()):
        dts = sorted(set(dts))
        s_dt = e_dt = dts[0]
        cset = {dts[0]}
        for d in dts[1:]:
            if (datetime.date.fromisoformat(d) - datetime.date.fromisoformat(e_dt)).days <= max_gap:
                e_dt = d
                cset.add(d)
            else:
                queries.append((c6, s_dt, e_dt, cset))
                s_dt = e_dt = d
                cset = {d}
        queries.append((c6, s_dt, e_dt, cset))
    return queries


def _worker_fetch(args: tuple[int, list[tuple[str, str, str, set[str]]]]) -> tuple[list[tuple], int]:
    wid, q_list = args
    socket.setdefaulttimeout(12.0)
    bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"worker {wid} login fail: {lg.error_msg}")
    rows_out: list[tuple] = []
    no_data = 0
    try:
        for c6, s_dt, e_dt, t_dts in q_list:
            bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
            fetched: list[list[str]] = []
            for attempt in range(3):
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
                    time.sleep(0.5 * (attempt + 1))
                    bs.login()
            if not fetched:
                no_data += len(t_dts)
            else:
                for rr in fetched:
                    dt_r = str(rr[0])[:10]
                    if dt_r not in t_dts:
                        continue
                    hh = int(str(rr[1])[8:12])
                    rows_out.append((
                        c6, dt_r, hh,
                        float(rr[2] or 0.0), float(rr[3] or 0.0), float(rr[4] or 0.0), float(rr[5] or 0.0),
                        float(rr[6] or 0.0), float(rr[7] or 0.0),
                    ))
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    return rows_out, no_data


def main() -> None:
    t0 = time.time()
    tgt = pd.read_parquet(EXIT_TARGETS_PQ)
    truth_dts = sorted(pd.read_parquet(DAILY_TRUTH_PQ, columns=["dt"])["dt"].unique().tolist())
    d2i = {d: i for i, d in enumerate(truth_dts)}

    needed: set[tuple[str, str]] = set()
    for r in tgt.itertuples(index=False):
        i0 = d2i.get(str(r.dt))
        if i0 is None:
            continue
        for k in range(1, 6):
            if i0 + k < len(truth_dts):
                needed.add((str(r.c6).zfill(6), truth_dts[i0 + k]))

    have: set[tuple[str, str]] = set()
    existing = pd.DataFrame()
    if EXIT_5M_PQ.exists():
        existing = pd.read_parquet(EXIT_5M_PQ)
        have.update(zip(existing["c6"].astype(str).str.zfill(6), existing["dt"].astype(str).str[:10]))
    if MAIN_5M_PQ.exists():
        m5 = pd.read_parquet(MAIN_5M_PQ, columns=["c6", "dt"]).drop_duplicates()
        have.update(zip(m5["c6"].astype(str).str.zfill(6), m5["dt"].astype(str).str[:10]))

    todo = sorted(p for p in needed if p not in have)
    print(f"[step2b] needed_exit_pairs={len(needed):,}, already_cached={len(needed)-len(todo):,}, todo={len(todo):,}", flush=True)
    if not todo:
        return

    queries = build_queries(todo, max_gap=5)
    print(f"[step2b] {len(queries):,} Baostock queries (2 workers)", flush=True)
    batch_size = 500
    for bi in range(0, len(queries), batch_size):
        batch = queries[bi:bi + batch_size]
        mid = len(batch) // 2
        tasks = [(0, batch[:mid]), (1, batch[mid:])] if mid > 0 else [(0, batch)]
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            results = list(ex.map(_worker_fetch, tasks))
        new_rows = []
        for rlist, _ in results:
            new_rows.extend(rlist)
        if new_rows:
            ndf = pd.DataFrame(new_rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
            comb = pd.concat([existing, ndf], ignore_index=True) if not existing.empty else ndf
            comb = comb.drop_duplicates(["c6", "dt", "hhmm_int"], keep="last").sort_values(["c6", "dt", "hhmm_int"]).reset_index(drop=True)
            comb.to_parquet(EXIT_5M_PQ, index=False)
            existing = comb
        print(f"  [batch {min(bi+batch_size, len(queries))}/{len(queries)}] elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"[step2b DONE] elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
