#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""append_research_and_a1.py — Merge research_stock_event_flags, 4 anti-intuitive PIT filters, and a1 tape identity."""
from __future__ import annotations

import bisect
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
BASE_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
OUT_DIR = BASE_DIR / "w4_cross_backtest"
PANEL_PQ = OUT_DIR / "panel_track_stocks_2y.parquet"
RF_PQ = BASE_DIR / "research_stock_event_flags_5y_pit.parquet"
A1_PQ = BASE_DIR / "a1_tape_identity_5y_pit.parquet"
TS_PQ = DATA_DIR / "a_three_statements_pit_2015_2026.parquet"
BR_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
BR_DELTA_PQ = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/_live_cache/em_reports_delta.parquet"
EARN_PQ = DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"


def _dint(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).values.astype("datetime64[D]").astype(np.int64)


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(PANEL_PQ)
    codes = sorted(df["code6"].unique().tolist())
    codes_set = set(codes)

    # 1. Merge research_stock_event_flags_5y_pit.parquet
    rf = ds.dataset(RF_PQ, format="parquet").scanner(
        filter=(ds.field("trade_date") >= pd.Timestamp("2025-01-01")) & (ds.field("code6").isin(codes))
    ).to_table().to_pandas()
    rf["trade_date"] = rf["trade_date"].astype(str).str[:10]
    ren = {c: f"res_{c}" for c in rf.columns if c not in ("trade_date", "code6")}
    rf = rf.rename(columns=ren)
    df = df.drop(columns=[c for c in ren.values() if c in df.columns]).merge(rf, on=["trade_date", "code6"], how="left")
    for c in ren.values():
        df[c] = df[c].fillna(0).astype(np.int8)

    # 2. Merge a1_tape_identity_5y_pit.parquet
    a1_cols = [
        "trade_date", "code6", "zt_cnt_120d", "zt_cnt_250d", "max_streak_120d",
        "is_microcap_pit", "is_megacap_pit", "repack_t0", "rush_5d", "wave_elo_pct_in_l2", "vr_5d", "pos20",
    ]
    a1 = ds.dataset(A1_PQ, format="parquet").scanner(
        columns=a1_cols, filter=(ds.field("trade_date") >= "2025-01-01") & (ds.field("code6").isin(codes))
    ).to_table().to_pandas()
    df = df.drop(columns=[c for c in a1_cols if c not in ("trade_date", "code6") and c in df.columns]).merge(a1, on=["trade_date", "code6"], how="left")

    # 3. Strictly PIT Deducted Net Profit YoY from a_three_statements_pit_2015_2026.parquet
    ts = pd.read_parquet(TS_PQ, columns=["code", "report_date", "NOTICE_DATE", "DEDUCT_PARENT_NETPROFIT"])
    ts["code6"] = ts["code"].astype(str).str.zfill(6)
    ts = ts[ts["code6"].isin(codes_set) & ts["NOTICE_DATE"].notna() & ts["DEDUCT_PARENT_NETPROFIT"].notna()].copy()
    ts["nd"] = ts["NOTICE_DATE"].astype(str).str[:10]
    ts["rd"] = ts["report_date"].astype(str).str[:10]
    ts = ts.sort_values(["code6", "rd", "nd"]).drop_duplicates(subset=["code6", "rd", "nd"], keep="last")
    # Match prior year same report_date (YYYY-1 + -MM-DD)
    ts["yr"] = ts["rd"].str[:4].astype(int)
    ts["mmdd"] = ts["rd"].str[4:]
    ts["prev_rd"] = (ts["yr"] - 1).astype(str) + ts["mmdd"]
    prev_map = ts.sort_values(["code6", "rd", "nd"]).groupby(["code6", "rd"])["DEDUCT_PARENT_NETPROFIT"].last().to_dict()
    ts_by_code: dict[str, list[tuple[int, float]]] = {}
    for r in ts[ts["nd"] >= "2024-01-01"].itertuples(index=False):
        pv = prev_map.get((r.code6, r.prev_rd))
        if pv is not None and abs(pv) > 1e5:
            yoy = (float(r.DEDUCT_PARENT_NETPROFIT) - float(pv)) / abs(float(pv)) * 100.0
            ts_by_code.setdefault(r.code6, []).append((int(pd.Timestamp(r.nd).to_datetime64().astype("datetime64[D]").astype(np.int64)), yoy))
    for k in ts_by_code:
        ts_by_code[k].sort(key=lambda x: x[0])

    # 4. Strictly PIT Broker Reports 180d count (zero_broker_180d)
    b1 = pd.read_parquet(BR_PQ, columns=["publish_date", "code"])
    b1 = b1[b1["publish_date"].astype(str) >= "2024-06-01"]
    if BR_DELTA_PQ.exists():
        b2 = pd.read_parquet(BR_DELTA_PQ, columns=["publish_date", "code"])
        b2 = b2[b2["publish_date"].astype(str) >= "2024-06-01"]
        br = pd.concat([b1, b2], ignore_index=True)
    else:
        br = b1
    br["code6"] = br["code"].astype(str).str.strip().str.zfill(6)
    br = br[br["code6"].isin(codes_set)].copy()
    br["dint"] = _dint(br["publish_date"].astype(str).str[:10])
    br_by_code: dict[str, list[int]] = {}
    for c6, grp in br.groupby("code6"):
        br_by_code[c6] = sorted(grp["dint"].tolist())

    # 5. Strictly PIT Bad Earnings Preannounce 90d & Chip Clear 60d
    ep = pd.read_parquet(EARN_PQ, columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE", "notice_date_imputed"])
    ep["code6"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
    ep["nd"] = ep["NOTICE_DATE"].astype(str).str[:10]
    bad_types = {"预减", "首亏", "续亏", "增亏", "略减"}
    ep = ep[(ep["nd"] >= "2024-06-01") & (ep["notice_date_imputed"] == 0) & (ep["code6"].isin(codes_set)) & (ep["PREDICT_TYPE"].isin(bad_types))]
    bad_by_code: dict[str, list[int]] = {}
    for c6, grp in ep.groupby("code6"):
        bad_by_code[c6] = sorted(_dint(grp["nd"]).tolist())

    p_cn = os.path.realpath(CNINFO_DB)
    con = sqlite3.connect(f"file:{p_cn}?mode=ro", uri=True)
    ph = ",".join("?" * len(codes))
    rx_clr = re.compile(r"(?:减持.*(?:完毕|完成|实施结果|届满)|员工持股.*(?:出售完毕|清仓|终止)|回购.*(?:完成|实施结果))")
    clr_by_code: dict[str, list[int]] = {}
    for c6, title, pdt in con.execute(
        f"SELECT sec_code, title, pub_datetime_cst FROM notices WHERE pub_datetime_cst >= '2024-06-01' AND sec_code IN ({ph})", codes
    ):
        if rx_clr.search(str(title)):
            d_i = int(pd.Timestamp(str(pdt)[:10]).to_datetime64().astype("datetime64[D]").astype(np.int64))
            clr_by_code.setdefault(str(c6).zfill(6), []).append(d_i)
    con.close()
    for k in clr_by_code:
        clr_by_code[k].sort()

    # Map per row strictly <= sig_date
    sig_days = _dint(df["trade_date"])
    ded_yoy = np.full(len(df), np.nan, dtype=np.float32)
    rep_180 = np.zeros(len(df), dtype=np.int32)
    bad_90 = np.zeros(len(df), dtype=np.int8)
    clr_60 = np.zeros(len(df), dtype=np.int8)

    for idx, (c6, sd) in enumerate(zip(df["code6"], sig_days)):
        tl = ts_by_code.get(c6)
        if tl:
            pos = bisect.bisect_right(tl, (int(sd), 1e18)) - 1
            if pos >= 0:
                ded_yoy[idx] = tl[pos][1]
        bl = br_by_code.get(c6)
        if bl:
            rep_180[idx] = bisect.bisect_right(bl, int(sd)) - bisect.bisect_left(bl, int(sd) - 180)
        bdl = bad_by_code.get(c6)
        if bdl:
            if bisect.bisect_right(bdl, int(sd)) - bisect.bisect_left(bdl, int(sd) - 90) > 0:
                bad_90[idx] = 1
        cll = clr_by_code.get(c6)
        if cll:
            if bisect.bisect_right(cll, int(sd)) - bisect.bisect_left(cll, int(sd) - 60) > 0:
                clr_60[idx] = 1

    df["deduct_np_yoy"] = ded_yoy
    df["broker_rep_180d"] = rep_180
    df["zero_broker_180d"] = rep_180 == 0
    df["bad_earn_90d"] = (bad_90 == 1) | (pd.Series(ded_yoy) < -20.0).to_numpy()
    df["chip_clear_60d"] = clr_60 == 1

    df.to_parquet(PANEL_PQ, index=False)
    print(f"[Enrich DONE in {time.time()-t0:.1f}s] cols={len(df.columns)}, zero_broker%={df['zero_broker_180d'].mean()*100:.1f}%, bad90%={df['bad_earn_90d'].mean()*100:.1f}%, clr60%={df['chip_clear_60d'].mean()*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
