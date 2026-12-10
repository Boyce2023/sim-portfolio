#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_prep_pit_data_and_5m.py — Enrich S41/Tier0 with exact PIT abn flags & cache 5m bars for abn12."""
from __future__ import annotations

import datetime
import os
import pickle
import socket
import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _wave1c_lib as wlib  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402


def enrich_s41_datasets() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    bundle = pickle.load(open(wlib.C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    pairs: list[tuple[str, str]] = []
    for df in (bundle["df30_9"], bundle["df80_9"]):
        for _, r in df.iterrows():
            bd = str(r["buy_date"])[:10]
            sd = str(r.get("t0_date") or "")[:10] or prev_m.get(bd, "")
            for c6 in str(r["code6"]).split("|"):
                if c6:
                    pairs.append((sd, c6.zfill(6)))
    for df in (bundle["df_5b"], bundle["df_d20"]):
        for _, r in df.iterrows():
            pairs.append((str(r["signal_date"])[:10], str(r["code6"]).zfill(6)))

    abn_map_df = wlib.compute_pit_abn_for_pairs(pairs)
    abn_idx = abn_map_df.set_index(["sig_date", "code6"]).to_dict("index")

    def _attach(df_in: pd.DataFrame, is_tier0: bool = False) -> pd.DataFrame:
        d = df_in.copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        if is_tier0:
            d["sig_date"] = d["signal_date"].astype(str).str[:10]
        else:
            d["sig_date"] = d["buy_date"].map(prev_m)
        sp10, sp30, rr_l, rl_l, hl_l, zd_l, zj_l = [], [], [], [], [], [], []
        for _, r in d.iterrows():
            sd = str(r["sig_date"])[:10]
            codes = [c.zfill(6) for c in str(r["code6"]).split("|") if c]
            recs = [abn_idx.get((sd, c), {}) for c in codes]
            sp10.append(min((x.get("space_10d100_t1", 100.0) for x in recs), default=100.0))
            sp30.append(min((x.get("space_30d200_t1", 200.0) for x in recs), default=200.0))
            rr_l.append(max((int(x.get("reg_risk_10d", 0)) for x in recs), default=0))
            rl_l.append(max((int(x.get("reg_letter_10d", 0)) for x in recs), default=0))
            hl_l.append(max((int(x.get("halt_10d", 0)) for x in recs), default=0))
            zd_l.append(any(bool(x.get("zdjk_active", False)) for x in recs))
            zj_l.append(any(bool(x.get("zdjk_json_same_dt", False)) for x in recs))
        d["space_10d100_t1"] = sp10
        d["space_30d200_t1"] = sp30
        d["reg_risk_10d"] = rr_l
        d["reg_letter_10d"] = rl_l
        d["halt_10d"] = hl_l
        d["zdjk_active"] = zd_l
        d["zdjk_json_same_dt"] = zj_l
        return d

    out = {
        "df30_9": _attach(bundle["df30_9"], False),
        "df80_9": _attach(bundle["df80_9"], False),
        "df_5b": _attach(bundle["df_5b"], True),
        "df_d20": _attach(bundle["df_d20"], True),
        "abn_pairs_df": abn_map_df,
    }
    pickle.dump(out, open(wlib.CACHE_DIR / "s41_enriched_with_abn.pkl", "wb"))
    print(f"[step0] Enriched s41 datasets saved in {time.time()-t0:.1f}s", flush=True)


def cache_abn12_5m_bars() -> None:
    t0 = time.time()
    out_pq = wlib.CACHE_DIR / "abn12_5m_bars.parquet"
    p1 = pd.read_parquet(wlib.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    sfc = pd.read_parquet(wlib.SFC_PQ, columns=["date", "code6", "open", "pre_close", "close", "is_zt", "is_dt"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    all_dts = sorted(sfc["date"].unique())
    d2i = {d: i for i, d in enumerate(all_dts)}
    open_map = dict(zip(zip(sfc["code6"], sfc["date"]), sfc["open"].astype(float)))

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

    todo = sorted(need_pairs - have)
    print(f"[step0 5m] total_need={len(need_pairs)}, from_cache={len(have)}, todo_baostock={len(todo)}", flush=True)
    if todo:
        bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
        socket.setdefaulttimeout(12.0)
        lg = bs.login()
        assert lg.error_code == "0", f"Baostock login fail: {lg.error_msg}"
        by_c: dict[str, list[str]] = {}
        for c6, dt in todo:
            by_c.setdefault(c6, []).append(dt)
        rows = []
        try:
            for c6, dts in sorted(by_c.items()):
                dts = sorted(dts)
                bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
                rs = bs.query_history_k_data_plus(
                    bc, "date,time,open,high,low,close,volume,amount",
                    start_date=dts[0], end_date=dts[-1], frequency="5", adjustflag="3",
                )
                dts_s = set(dts)
                by_d: dict[str, list[tuple]] = {}
                if rs.error_code == "0":
                    while rs.next():
                        rr = rs.get_row_data()
                        dr = str(rr[0])[:10]
                        if dr not in dts_s:
                            continue
                        hh = int(str(rr[1])[8:12])
                        by_d.setdefault(dr, []).append((
                            c6, dr, hh, float(rr[2] or 0), float(rr[3] or 0), float(rr[4] or 0),
                            float(rr[5] or 0), float(rr[6] or 0), float(rr[7] or 0),
                        ))
                for dr, bl in by_d.items():
                    od = open_map.get((c6, dr), 0.0)
                    if od > 0 and bl[0][3] > 0 and abs(bl[0][3] / od - 1.0) <= 0.03:
                        rows.extend(bl)
        finally:
            try:
                bs.logout()
            except Exception:
                pass
        if rows:
            frames.append(pd.DataFrame(rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]))

    comb = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not comb.empty:
        comb = comb.drop_duplicates(["c6", "dt", "hhmm_int"], keep="last").sort_values(["c6", "dt", "hhmm_int"]).reset_index(drop=True)
        comb.to_parquet(out_pq, index=False)
    got_p = set(zip(comb["c6"], comb["dt"])) if not comb.empty else set()
    print(f"[step0 5m] Saved {len(comb):,} bars covering {len(got_p & need_pairs)}/{len(need_pairs)} pairs in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    enrich_s41_datasets()
    cache_abn12_5m_bars()
