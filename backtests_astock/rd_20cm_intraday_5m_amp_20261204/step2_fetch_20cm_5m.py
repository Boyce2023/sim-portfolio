#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_fetch_20cm_5m.py — Fetch 100% unsampled 20cm high-potential (pre_v2_67>=36) 5m bars via Baostock adjustflag=3."""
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

from _lib import CACHE_DIR, DAILY_TRUTH_PQ, PRIOR_5M_PQ  # noqa: E402

CAND_20_PQ = CACHE_DIR / "pit_20cm_candidates.parquet"
OUT_5M_PQ = CACHE_DIR / "intraday_5m_20cm_full.parquet"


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
        for qi, (c6, s_dt, e_dt, t_dts) in enumerate(q_list, 1):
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
    c20 = pd.read_parquet(CAND_20_PQ, columns=["dt", "c6", "pre_v2_67"])
    fp = c20.sort_values(["dt", "c6", "pre_v2_67"], ascending=[True, True, False]).drop_duplicates(["dt", "c6"])
    high_pot = fp[fp["pre_v2_67"] >= 36.0]

    # Seed from PRIOR_5M_PQ if OUT_5M_PQ doesn't exist yet
    if not OUT_5M_PQ.exists() and PRIOR_5M_PQ.exists():
        p5 = pd.read_parquet(PRIOR_5M_PQ)
        p5["c6"] = p5["c6"].astype(str).str.zfill(6)
        p5["dt"] = p5["dt"].astype(str).str[:10]
        p5_20 = p5[p5["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])].copy()
        p5_20.to_parquet(OUT_5M_PQ, index=False)

    existing_df = pd.read_parquet(OUT_5M_PQ) if OUT_5M_PQ.exists() else pd.DataFrame()
    have_pairs: set[tuple[str, str]] = set()
    if not existing_df.empty:
        have_pairs = set(zip(existing_df["c6"].astype(str).str.zfill(6), existing_df["dt"].astype(str).str[:10]))

    target_pairs = list(zip(high_pot["c6"].astype(str).str.zfill(6), high_pot["dt"].astype(str).str[:10]))
    todo = [p for p in target_pairs if p not in have_pairs]
    print(f"[step2] target(pre>=36)={len(target_pairs):,}, cached={len(have_pairs):,}, todo={len(todo):,}", flush=True)
    if not todo:
        return

    queries = build_queries(todo, max_gap=5)
    print(f"[step2] {len(queries):,} Baostock queries (2 workers, batched checkpoints)", flush=True)

    batch_size = 500
    total_no_data = 0
    for bi in range(0, len(queries), batch_size):
        batch = queries[bi:bi + batch_size]
        mid = len(batch) // 2
        tasks = [(0, batch[:mid]), (1, batch[mid:])] if mid > 0 else [(0, batch)]
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            results = list(ex.map(_worker_fetch, tasks))
        new_rows = []
        for rlist, nd in results:
            new_rows.extend(rlist)
            total_no_data += nd
        if new_rows:
            ndf = pd.DataFrame(new_rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
            comb = pd.concat([existing_df, ndf], ignore_index=True) if not existing_df.empty else ndf
            comb = comb.drop_duplicates(["c6", "dt", "hhmm_int"], keep="last").sort_values(["c6", "dt", "hhmm_int"]).reset_index(drop=True)
            comb.to_parquet(OUT_5M_PQ, index=False)
            existing_df = comb
        done_q = min(bi + batch_size, len(queries))
        pairs_now = existing_df[["c6", "dt"]].drop_duplicates().shape[0] if not existing_df.empty else 0
        print(f"  [batch {done_q}/{len(queries)}] elapsed={time.time()-t0:.1f}s, pairs_cached={pairs_now:,}, no_data={total_no_data}", flush=True)

    # Check open mismatch vs daily truth
    truth = pd.read_parquet(DAILY_TRUTH_PQ, columns=["dt", "c6", "open"])
    raw_open = {(str(r.c6), str(r.dt)): float(r.open) for r in truth.itertuples(index=False)}
    first_bars = existing_df.sort_values(["c6", "dt", "hhmm_int"]).drop_duplicates(["c6", "dt"], keep="first")
    mm = 0
    for r in first_bars.itertuples(index=False):
        od = raw_open.get((str(r.c6), str(r.dt)), 0.0)
        if od > 0 and r.open > 0 and abs(float(r.open) / od - 1.0) > 0.03:
            mm += 1
    print(f"[step2 DONE] total_rows={len(existing_df):,}, pairs={len(first_bars):,}, open_mismatch_gt3pct={mm}, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
