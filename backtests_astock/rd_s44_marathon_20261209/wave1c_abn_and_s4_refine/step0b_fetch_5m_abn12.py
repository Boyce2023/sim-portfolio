#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0b_fetch_5m_abn12.py — Resiliently cache 5m bars for S4/abn12 trades (D1..exit)."""
from __future__ import annotations

import os
import socket
import sys
import time
from pathlib import Path

import baostock as bs
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _wave1c_lib as wlib  # noqa: E402


def main() -> None:
    t0 = time.time()
    out_pq = wlib.CACHE_DIR / "abn12_5m_bars.parquet"
    p1 = pd.read_parquet(wlib.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    sfc = pd.read_parquet(wlib.SFC_PQ, columns=["date", "code6", "open"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    all_dts = sorted(sfc["date"].unique())
    d2i = {d: i for i, d in enumerate(all_dts)}
    open_map = dict(zip(zip(sfc["code6"], sfc["date"]), sfc["open"].astype(float)))

    m_s4 = (p1["t1_min_abn_space"] > 0) & p1["t1_days_since_last_zt"].between(1, 2) & (p1["t1_real_turn_pct"] > 35.0) & p1["open_ret"].between(-0.03, 0.03)
    s4_sub = p1[m_s4].copy()

    need_pairs: set[tuple[str, str]] = set()
    for r in p1.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        b_i = d2i.get(str(r.buy_d)[:10], -1)
        if b_i < 0:
            continue
        ed_max = max(str(r.ed_zt_ride_93)[:10], str(r.ed_d2_defer)[:10])
        e_i = min(len(all_dts) - 1, d2i.get(ed_max, b_i + 2))
        for k in range(b_i, e_i + 1):
            need_pairs.add((c6, all_dts[k]))

    frames = []
    have: set[tuple[str, str]] = set()
    if out_pq.exists():
        ex = pd.read_parquet(out_pq)
        frames.append(ex)
        have = set(zip(ex["c6"].astype(str).str.zfill(6), ex["dt"].astype(str).str[:10]))

    m5_fp = wlib.SIM / "data/all_strategies_5m_complete_pit.parquet"
    if m5_fp.exists():
        m5 = pd.read_parquet(m5_fp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        m5["c6"] = m5["c6"].astype(str).str.zfill(6)
        m5["dt"] = m5["date"].astype(str).str[:10]
        m5 = m5[m5.apply(lambda r: (r["c6"], r["dt"]) in need_pairs and (r["c6"], r["dt"]) not in have, axis=1)].copy()
        if not m5.empty:
            frames.append(m5[["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]])
            have |= set(zip(m5["c6"], m5["dt"]))

    # Prioritize S4 pairs first, then remaining abn12 pairs
    s4_pairs = {(str(r.code6).zfill(6), all_dts[k]) for r in s4_sub.itertuples(index=False) for b_i in [d2i.get(str(r.buy_d)[:10], -1)] if b_i >= 0 for k in range(b_i, min(len(all_dts), d2i.get(max(str(r.ed_zt_ride_93)[:10], str(r.ed_d2_defer)[:10]), b_i + 2) + 1))}
    todo_s4 = sorted(s4_pairs - have)
    todo_rest = sorted((need_pairs - s4_pairs) - have)
    todo = todo_s4 + todo_rest
    print(f"[step0b 5m] total={len(need_pairs)}, cached={len(have)}, todo_s4={len(todo_s4)}, todo_rest={len(todo_rest)}", flush=True)

    if todo:
        bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
        socket.setdefaulttimeout(6.0)
        lg = bs.login()
        assert lg.error_code == "0", f"Baostock login fail: {lg.error_msg}"
        by_c: dict[str, list[str]] = {}
        for c6, dt in todo:
            by_c.setdefault(c6, []).append(dt)
        rows = []
        try:
            for idx_c, (c6, dts) in enumerate(sorted(by_c.items()), 1):
                dts = sorted(dts)
                bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
                fetched = []
                for _ in range(2):
                    try:
                        rs = bs.query_history_k_data_plus(bc, "date,time,open,high,low,close,volume,amount", start_date=dts[0], end_date=dts[-1], frequency="5", adjustflag="3")
                        if rs.error_code == "0":
                            while rs.next():
                                fetched.append(rs.get_row_data())
                            break
                    except Exception:
                        try: bs.logout()
                        except Exception: pass
                        time.sleep(0.3)
                        bs.login()
                by_d: dict[str, list[tuple]] = {}
                for rr in fetched:
                    dr = str(rr[0])[:10]
                    if dr not in set(dts):
                        continue
                    hh = int(str(rr[1])[8:12])
                    by_d.setdefault(dr, []).append((c6, dr, hh, float(rr[2] or 0), float(rr[3] or 0), float(rr[4] or 0), float(rr[5] or 0), float(rr[6] or 0), float(rr[7] or 0)))
                for dr, bl in by_d.items():
                    od = open_map.get((c6, dr), 0.0)
                    if od > 0 and bl[0][3] > 0 and abs(bl[0][3] / od - 1.0) <= 0.03:
                        rows.extend(bl)
                if idx_c % 15 == 0 or idx_c == len(by_c):
                    print(f"  [{idx_c}/{len(by_c)}] fetched_rows={len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)
        finally:
            try: bs.logout()
            except Exception: pass
        if rows:
            frames.append(pd.DataFrame(rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]))

    comb = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not comb.empty:
        comb = comb.drop_duplicates(["c6", "dt", "hhmm_int"], keep="last").sort_values(["c6", "dt", "hhmm_int"]).reset_index(drop=True)
        comb.to_parquet(out_pq, index=False)
    got_p = set(zip(comb["c6"], comb["dt"])) if not comb.empty else set()
    print(f"[step0b DONE] pairs={len(got_p & need_pairs)}/{len(need_pairs)} s4_pairs={len(got_p & s4_pairs)}/{len(s4_pairs)} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
