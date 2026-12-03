#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0b_backfill_missing_5m.py
Fetch missing 5m bars via Baostock (adjustflag='3', zero yfinance) for all V23.1 Full
candidate holding windows, cross-validate against a_daily/a_delisted_daily, and save
to _cache/baostock_5m_v231_backfill.parquet.
"""
from __future__ import annotations

import datetime
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PATCH_OUT = CACHE_DIR / "baostock_5m_v231_backfill.parquet"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import step0_audit_baseline_and_coverage as s0  # noqa: E402


def main() -> None:
    t0 = time.time()
    v23_base = pickle.load(open(s0.TEN_CACHE / "v23_pools_full.pkl", "rb"))
    rd38 = pickle.load(open(s0.RD038_DIR / "_cache/rd038_master_cache.pkl", "rb"))
    feat_full = pickle.load(open(s0.V231_CACHE / "pit_features_full.pkl", "rb"))
    d_full = s0.e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    vp = s0.s4_v231.build_modified_v23_pools(
        v23_base, rd38, feat_full, d_full,
        mode_20="filter_puresort", mode_hi="dual_m1bonus", use_fg_5f=True, fees=("030",),
    )

    pairs_needed: set[tuple[str, str]] = set()
    dates_all = [str(x)[:10] for x in d_full["dates"]]
    d2i_all = d_full["d2i"]
    c2j_all = d_full["c2j"]

    def _add_span(c6: str, bd: str, ed: str, pad_after: int = 1) -> None:
        if c6 not in c2j_all or bd not in d2i_all or ed not in d2i_all:
            return
        bi = d2i_all[bd]
        ei = min(len(dates_all) - 1, d2i_all[ed] + pad_after)
        for k in range(bi, ei + 1):
            pairs_needed.add((c6, dates_all[k]))

    blk = vp["pools_by_fee"]["030"]
    for r in pd.concat([blk["pool6"], blk["ep45"]], ignore_index=True).itertuples(index=False):
        _add_span(str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10], pad_after=2)

    w2 = pd.read_parquet(s0.SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")
    sub_fg = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_union22"])].copy()
    for _, grp in sub_fg.groupby("t0_date"):
        bd = str(grp["buy_date"].iloc[0])[:10]
        if bd not in d2i_all:
            continue
        bi = d2i_all[bd]
        ed = dates_all[min(len(dates_all) - 1, bi + 6)]
        for c6 in grp.sort_values("M4_PureTape_Integer", ascending=False).head(5)["code6"].astype(str).str.zfill(6):
            _add_span(c6, bd, ed, pad_after=0)

    for st in ["3to4", "high", "2to3", "1to2", "20cm"]:
        df = rd38["pools_ext"][st]
        if st == "20cm":
            sc_base = np.where(df["buy_date"] < "2023-01-03", df["orig_score"], rd38["sc20_aligned"]["stack_c50_avg"])
            m_df = df[["buy_date"]].copy()
            m_df["c6"] = df["code"].astype(str).str.zfill(6)
            m_df = m_df.merge(feat_full["20cm"][["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
            delta = m_df["delta_thm"].fillna(0.0).to_numpy()
            thr = np.where(df["buy_date"] < "2023-01-03", 82.0, 80.0)
            sub = df[df["can_buy_hygiene"].fillna(True).to_numpy(bool) & ((sc_base + delta) >= thr)]
        elif st == "high":
            ok = feat_full["high"]["dual_mine_ok"].fillna(True).to_numpy(bool) & (feat_full["high"]["score_v231"].fillna(-999).to_numpy(float) >= 88.0)
            sub = df[ok]
        elif st == "2to3":
            sc = rd38["other5_variants"]["2to3"]["m2_pair_cold45_d15"]["score"]
            sub = df[(sc >= 90.0) & (df["sim_ok"].fillna(True))]
        else:
            sub = df[(df["orig_pass"] == 1) & (df["sim_ok"].fillna(True))]
        for r in sub.itertuples(index=False):
            _add_span(str(r.code).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10], pad_after=1)

    codes_need = {c for c, _ in pairs_needed}
    raw_open_map, daily_by_code = s0.build_raw_open_and_daily(d_full, codes_need)
    idx = s0.load_intraday_indexes(codes_need, raw_open_map)

    existing_df = pd.DataFrame()
    have_patch: set[tuple[str, str]] = set()
    if PATCH_OUT.exists():
        existing_df = pd.read_parquet(PATCH_OUT)
        have_patch = set(zip(existing_df["c6"].astype(str).str.zfill(6), existing_df["date"].astype(str).str[:10]))

    missing = sorted(p for p in pairs_needed if (p not in idx["b5m_union"]) and (p not in have_patch))
    print(f"[Backfill] needed={len(pairs_needed)} | local_union={len(pairs_needed)-len(missing)-len(have_patch)} | already_patched={len(have_patch)} | to_fetch={len(missing)}", flush=True)
    if not missing:
        print("[Backfill] Nothing to fetch.")
        return

    # Group missing dates into contiguous ranges (gap <= 25 cal days) per stock
    by_code: dict[str, list[str]] = {}
    for c6, dt in missing:
        by_code.setdefault(c6, []).append(dt)

    queries: list[tuple[str, str, str, set[str]]] = []
    for c6, dts in sorted(by_code.items()):
        dts = sorted(dts)
        s_dt = dts[0]
        e_dt = dts[0]
        chunk_set = {dts[0]}
        for d in dts[1:]:
            gap = (datetime.date.fromisoformat(d) - datetime.date.fromisoformat(e_dt)).days
            if gap <= 25:
                e_dt = d
                chunk_set.add(d)
            else:
                queries.append((c6, s_dt, e_dt, chunk_set))
                s_dt, e_dt, chunk_set = d, d, {d}
        queries.append((c6, s_dt, e_dt, chunk_set))

    print(f"[Backfill] Grouped {len(missing)} pairs into {len(queries)} Baostock queries.", flush=True)
    lg = bs.login()
    assert lg.error_code == "0", f"Baostock login fail: {lg.error_msg}"

    rows_out = []
    no_data_cnt = 0
    mismatch_cnt = 0
    try:
        for qi, (c6, s_dt, e_dt, target_dts) in enumerate(queries, 1):
            bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
            fetched = []
            for _ in range(2):
                rs = bs.query_history_k_data_plus(
                    bc,
                    "date,time,open,high,low,close,volume,amount",
                    start_date=s_dt,
                    end_date=e_dt,
                    frequency="5",
                    adjustflag="3",
                )
                if rs.error_code == "0":
                    while rs.next():
                        fetched.append(rs.get_row_data())
                    break
                time.sleep(0.2)
            if not fetched:
                no_data_cnt += len(target_dts)
                continue
            by_d: dict[str, list[tuple]] = {}
            for rr in fetched:
                dt_r = str(rr[0])[:10]
                if dt_r not in target_dts:
                    continue
                hh = int(str(rr[1])[8:12])
                by_d.setdefault(dt_r, []).append((
                    c6, dt_r, hh,
                    float(rr[2] or 0.0), float(rr[3] or 0.0), float(rr[4] or 0.0), float(rr[5] or 0.0),
                    float(rr[6] or 0.0), float(rr[7] or 0.0),
                ))
            for dt_r, bar_list in by_d.items():
                # Cross-validate open vs a_daily raw open
                o_day = raw_open_map.get((c6, dt_r), 0.0)
                o_5m = bar_list[0][3]
                if o_day > 0 and o_5m > 0 and abs(o_5m / o_day - 1.0) > 0.03:
                    mismatch_cnt += 1
                rows_out.extend(bar_list)
            if qi % 100 == 0 or qi == len(queries):
                print(f"  ... query {qi}/{len(queries)} ({len(rows_out)} bars, no_data={no_data_cnt}, mismatch={mismatch_cnt}) in {time.time()-t0:.1f}s", flush=True)
    finally:
        bs.logout()

    new_df = pd.DataFrame(rows_out, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    if not existing_df.empty and not new_df.empty:
        comb = pd.concat([existing_df, new_df], ignore_index=True)
    elif not new_df.empty:
        comb = new_df
    else:
        comb = existing_df
    if not comb.empty:
        comb = comb.drop_duplicates(["c6", "date", "hhmm_int"], keep="last").sort_values(["c6", "date", "hhmm_int"]).reset_index(drop=True)
        comb.to_parquet(PATCH_OUT, index=False)
    print(f"[Backfill DONE in {time.time()-t0:.1f}s] Saved {len(comb)} bars -> {PATCH_OUT} (mismatch={mismatch_cnt})", flush=True)


if __name__ == "__main__":
    main()
