#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_policy_bottom_daily_pit.py
Builds the 10-year (2016-01-04 .. 2026-11-27) pixel-level PIT daily policy-bottom,
National Team V3, market super-volume/oversold, policy-LLM event, and flash-news pulse base table.

Hard Constraints:
- ZERO akshare, ZERO yfinance.
- Read-only SQLite with `?mode=ro`.
- Single-process peak RSS < 2.0 GB.
- Strict zero-lookahead PIT alignment (T close / pre-T+1 open -> T+1 09:30 open execution).
- Passes strict `2024-12-31` physical truncation parity check (max_abs_diff == 0.0).

Outputs in w1_data_and_events/:
- policy_bottom_daily_pit_2016_2026.parquet
- trunc_20241231_proof.json
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import re
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
RD027_DIR = ROOT / "output/china_policy_macro_rd027_20261125"
RD029_CACHE = RD027_DIR / "rd029_daybyday_etf/cache"
PILLAR_DIR = RD027_DIR / "data_pillars"
CSRC_DIR = ROOT / "output/csrc_policy_100factors_20261114"
NT_DIR = CSRC_DIR / "national_team"
POLY_DIR = CSRC_DIR / "policy_polymarket_v1"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _causal_pct(s: pd.Series, window: int = 250, min_periods: int = 30) -> np.ndarray:
    arr = s.to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    for i in range(len(arr)):
        v = arr[i]
        if not np.isfinite(v):
            continue
        sub = arr[max(0, i - window + 1) : i + 1]
        sub = sub[np.isfinite(sub)]
        if len(sub) >= min_periods:
            out[i] = float(np.mean(sub <= v))
    return out


def _map_event_indices(
    event_dates: pd.Series,
    release_slots: pd.Series,
    cal_arr: np.ndarray,
    d2i: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact PIT mapping onto trading calendar `cal_arr`:
    Returns (eod1500_idx, t_all_idx, pre_open_idx):
      1. `eod1500_idx`: trading day `i` by whose 15:00 close the event is ALREADY known:
         - BMO / INTRADAY on trading day `T`: `i = d2i[T]`
         - AMC on trading day `T`: `i = d2i[T] + 1` (since AMC is released after 15:00!)
         - Weekend / holiday: first trading day `> event_date`
      2. `t_all_idx`: trading day `i` whose post-close / pre-(i+1)-open state knows the event
         (i.e. ready for `i+1 09:30` execution):
         - Any event on trading day `T` (BMO, INTRADAY, AMC): `i = d2i[T]` (strictly known <= T 24:00, BEFORE T+1 09:25!)
         - Weekend / holiday: `i = first trading day > event_date - 1`?
           Wait! For weekend between Friday `T_f` and Monday `T_m`:
           At `T_f` 24:00 it is NOT known yet. At `T_m` 09:20 (pre-open!) it IS newly tradable on `T_m 09:30`!
           So we keep weekend/holiday mapped to `pre_open_idx = first trading day > event_date` (tradable at `T_m 09:30`),
           and `t_all_idx = first trading day > event_date` so it NEVER leaks backward to Friday!
      3. `pre_open_idx`: trading day `i` at whose 09:30 OPEN the event is newly tradable (exact `tradable_date`!):
         - BMO on trading day `T`: `d2i[T]` (tradable at `T 09:30`)
         - INTRADAY or AMC on trading day `T`: `d2i[T] + 1` (tradable at `T+1 09:30`)
         - Weekend / holiday: first trading day `> event_date` (tradable at `T_next 09:30`)
    All indices >= len(cal_arr) indicate future/pending (`PENDING_NEXT_OPEN` after last date in calendar).
    """
    n = len(cal_arr)
    eod_idx = np.full(len(event_dates), n + 999, dtype=np.int32)
    tall_idx = np.full(len(event_dates), n + 999, dtype=np.int32)
    pre_idx = np.full(len(event_dates), n + 999, dtype=np.int32)

    for k, (raw_d, raw_s) in enumerate(zip(event_dates, release_slots)):
        dt = str(raw_d)[:10]
        slot = str(raw_s).upper() if pd.notna(raw_s) else "AMC"
        if dt in d2i:
            i = d2i[dt]
            tall_idx[k] = i
            if slot == "BMO":
                eod_idx[k] = i
                pre_idx[k] = i
            elif slot == "INTRADAY":
                eod_idx[k] = i
                pre_idx[k] = i + 1
            else:  # AMC
                eod_idx[k] = i + 1
                pre_idx[k] = i + 1
        else:
            pos = int(np.searchsorted(cal_arr, dt, side="right"))
            eod_idx[k] = pos
            tall_idx[k] = pos
            pre_idx[k] = pos
    return eod_idx, tall_idx, pre_idx


def compute_v3_causal_full(
    cal_dates: list[str],
    cutoff_date: str | None,
    dmp: pd.DataFrame,
) -> pd.DataFrame:
    """
    Strictly causal V3.0 National Team live & EOD scoring without any shift(-1).
    Distinguishes official_nt_5d_intra (BMO/INTRADAY only same-day) vs official_nt_5d_eod (incl. AMC).
    """
    v3_raw = pd.read_parquet(RD029_CACHE / "v3_raw_panel_2016_20261125.parquet")
    nt_ev = pd.read_json(NT_DIR / "nt_official_events.json")
    ntd = pd.read_parquet(NT_DIR / "etf_national_team_daily.parquet")

    if cutoff_date is not None:
        v3_raw = v3_raw[v3_raw["date"] <= cutoff_date].copy()
        nt_ev = nt_ev[nt_ev["event_date"].astype(str).str[:10] <= cutoff_date].copy()
        ntd = ntd[ntd["date"] <= cutoff_date].copy()

    # Load live_events_store if any NT official events exist <= cutoff_date
    extra_nt_rows = []
    store_p = POLY_DIR / "live_events_store.json"
    if store_p.exists():
        raw_st = json.load(open(store_p, encoding="utf-8"))
        evs = raw_st.get("events", []) if isinstance(raw_st, dict) else raw_st
        for item in evs:
            dt_e = str(item.get("event_date", ""))[:10]
            if cutoff_date is not None and dt_e > cutoff_date:
                continue
            hl = str(item.get("hard_levers_joined", ""))
            auth = str(item.get("authority_level", ""))
            stg = str(item.get("action_verb_stage", ""))
            if stg == "HARD_ACTION_NOW" and (auth in ("HUIJIN_NATIONAL_TEAM", "PBOC_HARD_TOOL") or "HUIJIN_BUY" in hl or "PBOC_SFISF" in hl):
                extra_nt_rows.append({"event_date": dt_e, "slot": item.get("release_slot", "AMC"), "cat": "NT_OFFICIAL_ENTRY"})

    v3 = v3_raw.sort_values("date").reset_index(drop=True).copy()
    v3["c300_prev_close"] = v3["c300_close"].shift(1)
    v3["c300_ret"] = v3["c300_close"] / v3["c300_prev_close"] - 1.0
    v3["c300_pullup"] = (v3["c300_close"] - v3["c300_low"]) / v3["c300_prev_close"]
    v3["c1000_ret"] = v3["c1000_close"] / v3["c1000_close"].shift(1) - 1.0
    v3["c300_ma20"] = v3["c300_close"].rolling(20, min_periods=20).mean()
    v3["c300_dd60"] = v3["c300_close"] / v3["c300_close"].rolling(60, min_periods=10).max() - 1.0
    v3["c300_ret20"] = v3["c300_close"] / v3["c300_close"].shift(20) - 1.0

    v3["etf22_amt_spike"] = v3["etf22_amt_yi"] / v3["etf22_amt_yi"].rolling(20, min_periods=10).median().shift(1)
    v3["core10_amt_spike"] = v3["core10_amt_yi"] / v3["core10_amt_yi"].rolling(20, min_periods=10).median().shift(1)
    v3["etf22_wflow_5d"] = v3["etf22_wflow_yi"].rolling(5, min_periods=1).sum()
    v3["etf22_wflow_20d"] = v3["etf22_wflow_yi"].rolling(20, min_periods=1).sum()
    v3["etf22_flow_5d"] = v3["etf22_flow_yi"].rolling(5, min_periods=1).sum()
    v3["wflow_pct_aum"] = v3["etf22_wflow_yi"] / v3["etf22_aum_yi"].shift(1).replace(0, np.nan) * 100.0

    consec, c_run = [], 0
    for val, nsh in zip(v3["etf22_wflow_yi"].fillna(0.0), v3["etf22_n_sh"].fillna(0)):
        c_run = c_run + 1 if (nsh > 0 and val >= 30.0) else 0
        consec.append(c_run)
    v3["nt_consec_buy_days_calc"] = consec
    v3["nt_tapering_stop"] = (
        (pd.Series(consec).shift(1).fillna(0) >= 3)
        & (v3["etf22_wflow_5d"].shift(1).fillna(0) >= 220.0)
        & (v3["etf22_wflow_yi"].fillna(0.0) <= 0.0)
    ).astype(int)

    v3["if0_spike"] = v3["IF0_vol"] / v3["IF0_vol"].rolling(20, min_periods=10).median().shift(1)
    v3["if0_basis_pct"] = (v3["IF0_close"] / v3["c300_close"] - 1.0) * 100.0
    v3["if0_basis_chg1"] = v3["if0_basis_pct"] - v3["if0_basis_pct"].shift(1)

    dt_s = pd.to_datetime(v3["date"])
    is_deliv = np.zeros(len(v3), dtype=bool)
    seen_ym = set()
    for idx_r, ts in enumerate(dt_s):
        ym_val = ts.strftime("%Y-%m")
        if ym_val in seen_ym:
            continue
        fd = pd.Timestamp(year=ts.year, month=ts.month, day=1)
        ff = 1 + (4 - fd.weekday()) % 7
        tf = pd.Timestamp(year=ts.year, month=ts.month, day=ff + 14)
        if ts >= tf:
            is_deliv[idx_r] = True
            seen_ym.add(ym_val)
    v3["is_deliv"] = is_deliv

    v3["sec9_flow_5d_yi"] = v3["sec9_flow_1d_yi"].rolling(5, min_periods=1).sum()
    v3["lhb_5d_net_yi"] = v3["lhb_net_yi"].fillna(0.0).rolling(5, min_periods=1).sum()
    v3["lag1_wflow_5d"] = v3["etf22_wflow_5d"].shift(1)
    v3["lag1_sec9_5d"] = v3["sec9_flow_5d_yi"].shift(1)
    v3["lag1_lhb_5d"] = v3["lhb_5d_net_yi"].shift(1)

    v_dates = v3["date"].tolist()
    v_arr = np.array(v_dates)
    vd2i = {dt: i for i, dt in enumerate(v_dates)}

    ev_nt = nt_ev[nt_ev["cat"] == "NT_OFFICIAL_ENTRY"][["event_date", "slot"]].copy()
    if extra_nt_rows:
        ev_nt = pd.concat([ev_nt, pd.DataFrame(extra_nt_rows)[["event_date", "slot"]]], ignore_index=True).drop_duplicates(["event_date"])

    off_intra = np.zeros(len(v3), dtype=int)
    off_eod = np.zeros(len(v3), dtype=int)
    for _, er in ev_nt.iterrows():
        dt_e = str(er["event_date"])[:10]
        sl = str(er["slot"]).upper()
        if dt_e in vd2i:
            oi = vd2i[dt_e]
            for k in range(oi, min(len(v3), oi + 5)):
                off_eod[k] = 1
                if k > oi or sl in ("BMO", "INTRADAY"):
                    off_intra[k] = 1
        else:
            pos = int(np.searchsorted(v_arr, dt_e, side="right"))
            for k in range(pos, min(len(v3), pos + 5)):
                off_eod[k] = 1
                off_intra[k] = 1

    v3["official_nt_5d_intra"] = off_intra
    v3["official_nt_5d_eod"] = off_eod

    live_scores, eod_scores = [], []
    for _, r in v3.iterrows():
        s_live, s_eod = 20, 20
        is_weak = (pd.notna(r["c300_ma20"]) and r["c300_close"] < r["c300_ma20"]) or (pd.notna(r["c300_dd60"]) and r["c300_dd60"] <= -0.06)
        is_deep = pd.notna(r["c300_dd60"]) and r["c300_dd60"] <= -0.08
        is_high = (pd.notna(r["c300_ma20"]) and r["c300_close"] > r["c300_ma20"]) and (pd.notna(r["c300_ret20"]) and r["c300_ret20"] >= 0.05)
        is_bubble = (pd.notna(r["c300_ma20"]) and r["c300_close"] > r["c300_ma20"]) and (pd.notna(r["c300_ret20"]) and r["c300_ret20"] >= 0.15)

        if is_high:
            s_live -= 18
            s_eod -= 18
            if is_bubble:
                s_live -= 6
                s_eod -= 6
        else:
            if is_weak:
                s_live += 6
                s_eod += 6
            if is_deep:
                s_live += 4
                s_eod += 4

        if int(r["official_nt_5d_intra"]) == 1:
            s_live += 12
        if int(r["official_nt_5d_eod"]) == 1:
            s_eod += 12

        c10_spk = float(r["core10_amt_spike"]) if pd.notna(r["core10_amt_spike"]) else 0.0
        e22_spk = float(r["etf22_amt_spike"]) if pd.notna(r["etf22_amt_spike"]) else 0.0
        spk = max(c10_spk, e22_spk)
        pullup = float(r["c300_pullup"]) if pd.notna(r["c300_pullup"]) else 0.0
        t1_c = int(r["core10_t1_cnt16"]) if pd.notna(r["core10_t1_cnt16"]) else 0
        t2_c = int(r["core10_t2_cnt16"]) if pd.notna(r["core10_t2_cnt16"]) else 0

        if spk >= 2.0:
            s_live += 16
            s_eod += 12
        elif spk >= 1.5:
            s_live += 10
            s_eod += 7
        elif spk >= 1.2 and pullup >= 0.008:
            s_live += 4
            s_eod += 3

        if spk >= 1.5 and pullup >= 0.008:
            s_live += 4
            s_eod += 3

        if t1_c >= 2 and t2_c >= 2:
            s_live += 8
        elif (t1_c + t2_c) >= 5:
            s_live += 6
        elif t1_c >= 2 and t2_c == 0:
            s_live -= 4

        l5 = float(r["lag1_wflow_5d"]) if pd.notna(r["lag1_wflow_5d"]) else 0.0
        if l5 >= 150.0:
            s_live += 4

        wf = float(r["etf22_wflow_yi"]) if pd.notna(r["etf22_wflow_yi"]) else 0.0
        wpct = float(r["wflow_pct_aum"]) if pd.notna(r["wflow_pct_aum"]) else 0.0
        wf5 = float(r["etf22_wflow_5d"]) if pd.notna(r["etf22_wflow_5d"]) else 0.0
        t1f = float(r["t1_flow_yi"]) if pd.notna(r["t1_flow_yi"]) else 0.0
        t2f = float(r["t2_flow_yi"]) if pd.notna(r["t2_flow_yi"]) else 0.0
        if wf >= 90.0 or wpct >= 1.5:
            s_eod += 12
        elif wf >= 40.0 or wpct >= 0.7:
            s_eod += 7
        if wf5 >= 150.0:
            s_eod += 4
        if t1f >= 50.0 and t2f >= 25.0:
            s_eod += 6
        elif t1f >= 75.0 and t2f < 15.0:
            s_eod -= 5

        hw_cnt = int(r["hw16_sync_cnt"]) if pd.notna(r["hw16_sync_cnt"]) else 0
        sq_cnt = int(r["sq_active_cnt"]) if pd.notna(r["sq_active_cnt"]) else 0
        b4o = float(r["big4_oil_ret"]) if pd.notna(r["big4_oil_ret"]) else 0.0
        c1k = float(r["c1000_ret"]) if pd.notna(r["c1000_ret"]) else 0.0
        if spk >= 1.5 and hw_cnt >= 4:
            pts_hw = 10 + (4 if (hw_cnt >= 8 and sq_cnt >= 3) else 0)
            s_live += pts_hw
            s_eod += pts_hw
        elif spk < 1.3 and (((b4o - c1k) >= 0.020) or (b4o >= 0.008 and c1k <= -0.008)):
            s_live -= 10
            s_eod -= 10

        if_spk = float(r["if0_spike"]) if pd.notna(r["if0_spike"]) else 0.0
        if_bas = float(r["if0_basis_pct"]) if pd.notna(r["if0_basis_pct"]) else 0.0
        bas_c1 = float(r["if0_basis_chg1"]) if pd.notna(r["if0_basis_chg1"]) else 0.0
        is_del = bool(r["is_deliv"])
        if spk >= 1.8 and if_spk >= 1.5 and (not is_del):
            s_live -= 10
            s_eod -= 10
        elif spk >= 1.8 and if_spk < 1.5 and (not is_del):
            s_live += 6
            s_eod += 6
        if spk >= 1.5 and if_bas <= -0.5:
            s_live += 5
            s_eod += 5
        if spk >= 1.5 and if_bas <= -0.1 and bas_c1 >= 0.25:
            s_live += 3
            s_eod += 3
        if (is_weak and if_bas >= 0.0) or (if_bas >= 0.30):
            s_live -= 5
            s_eod -= 5

        f8_dump = int(r["fund8_dump_cnt"]) if pd.notna(r["fund8_dump_cnt"]) else 0
        if f8_dump >= 3:
            s_live -= 6
            s_eod -= 6
        s9_lag = float(r["lag1_sec9_5d"]) if pd.notna(r["lag1_sec9_5d"]) else 0.0
        lhb_lag = float(r["lag1_lhb_5d"]) if pd.notna(r["lag1_lhb_5d"]) else 0.0
        if s9_lag <= -35.0 or lhb_lag <= -40.0:
            s_live -= 4
        s9_cur = float(r["sec9_flow_5d_yi"]) if pd.notna(r["sec9_flow_5d_yi"]) else 0.0
        lhb_cur = float(r["lhb_5d_net_yi"]) if pd.notna(r["lhb_5d_net_yi"]) else 0.0
        if s9_cur <= -35.0:
            s_eod -= 4
        if lhb_cur <= -40.0:
            s_eod -= 4
        if wf <= -80.0:
            s_eod -= 12
        elif int(r["nt_tapering_stop"]) == 1:
            s_eod -= 5
        if wf5 <= -250.0:
            s_eod -= 8

        live_scores.append(float(np.clip(s_live, 0, 100)))
        eod_scores.append(float(np.clip(s_eod, 0, 100)))

    v3["v3_score_live"] = live_scores
    v3["v3_score_eod"] = eod_scores

    keep_v3 = [
        "date", "v3_score_live", "v3_score_eod",
        "etf22_amt_yi", "etf22_flow_yi", "etf22_wflow_yi", "etf22_wflow_5d", "etf22_wflow_20d",
        "etf22_aum_yi", "wflow_pct_aum", "t1_flow_yi", "t2_flow_yi",
        "etf22_amt_spike", "core10_amt_spike", "core10_t1_cnt16", "core10_t2_cnt16",
        "hw16_sync_cnt", "sq_active_cnt", "big4_oil_ret", "fund8_dump_cnt",
        "if0_basis_pct", "if0_spike", "sec9_flow_5d_yi", "lhb_5d_net_yi",
        "nt_consec_buy_days_calc", "nt_tapering_stop", "official_nt_5d_intra", "official_nt_5d_eod",
    ]
    out = pd.DataFrame({"date": cal_dates}).merge(v3[keep_v3], on="date", how="left")

    # Extend 2026-11-25..27 from dmp ONLY when cutoff_date is None or > 2026-11-24 (zero effect on <= 2024-12-31!)
    if cutoff_date is None or cutoff_date > "2026-11-24":
        tail_dmp = dmp[dmp["date"] >= "2026-11-25"].copy()
        dmp_map = {
            "v3_score_live": "v3_score_live",
            "v3_score_eod": "v3_score_eod",
            "etf22_amt_yi": "etf22_amt_yi",
            "etf22_flow_yi": "etf22_flow_yi",
            "etf22_wflow_yi": "etf22_wflow_yi",
            "etf22_wflow_5d": "etf22_wflow_5d",
            "etf22_aum_yi": "etf22_aum_yi",
            "t1_flow_yi": "t1_flow_yi",
            "t2_flow_yi": "t2_flow_yi",
            "etf22_amt_spike": "etf22_amt_spike",
            "core10_amt_spike": "core10_amt_spike",
        }
        for _, dr in tail_dmp.iterrows():
            m = out["date"] == dr["date"]
            if m.any():
                for dc, oc in dmp_map.items():
                    if dc in dr and pd.notna(dr[dc]):
                        out.loc[m, oc] = float(dr[dc])
        # Recompute rolling 20d wflow & official_nt_5d on 2026-11-25..27 cleanly
        out["etf22_wflow_20d"] = out["etf22_wflow_yi"].rolling(20, min_periods=1).sum()

    # Merge index-level ETF flows from etf_national_team_daily (2016..2026-11-17 + dmp tail)
    ntd_cols = [
        "date", "etf_csi300_flow_yi", "etf_sse50_flow_yi", "etf_csi500_flow_yi",
        "etf_csi1000_flow_yi", "etf_chinext_flow_yi", "etf_star50_flow_yi",
        "etf510300_amt_spike", "etf510300_net_flow_yi", "etf_300_minus_1000_flow_yi",
    ]
    out = out.merge(ntd[ntd_cols], on="date", how="left")
    if cutoff_date is None or cutoff_date > "2026-11-17":
        tail_n = dmp[dmp["date"] > "2026-11-17"]
        for _, dr in tail_n.iterrows():
            m = out["date"] == dr["date"]
            if m.any():
                for c in ntd_cols[1:]:
                    if c in dr and pd.notna(dr[c]):
                        out.loc[m, c] = float(dr[c])

    # Causal rolling V3 summary features
    out["etf_max_spike"] = np.nanmax(
        np.vstack([out["etf22_amt_spike"].fillna(0.0), out["core10_amt_spike"].fillna(0.0)]), axis=0
    )
    out["t1_minus_t2_flow_yi"] = out["t1_flow_yi"].fillna(0.0) - out["t2_flow_yi"].fillna(0.0)
    out["v3_live_max_3d"] = out["v3_score_live"].rolling(3, min_periods=1).max()
    out["v3_live_max_5d"] = out["v3_score_live"].rolling(5, min_periods=1).max()
    out["v3_live_max_10d"] = out["v3_score_live"].rolling(10, min_periods=1).max()
    out["v3_eod_max_3d"] = out["v3_score_eod"].rolling(3, min_periods=1).max()
    out["v3_eod_max_5d"] = out["v3_score_eod"].rolling(5, min_periods=1).max()
    out["v3_eod_max_10d"] = out["v3_score_eod"].rolling(10, min_periods=1).max()
    out["v3_max_both"] = np.maximum(out["v3_score_live"].fillna(0.0), out["v3_score_eod"].fillna(0.0))
    out["v3_eod_jump_1d"] = out["v3_score_eod"] - out["v3_score_eod"].shift(1)
    out["v3_live_jump_1d"] = out["v3_score_live"] - out["v3_score_live"].shift(1)

    # Consecutive V3 >= 60 days & RD029 S1_EOD_ge60 state machine (20-day window extending on re-trigger)
    c60, run = [], 0
    for sc in out["v3_score_eod"].fillna(0.0):
        run = run + 1 if sc >= 60.0 else 0
        c60.append(run)
    out["v3_eod_consec_ge60"] = c60

    sm_trig = np.zeros(len(out), dtype=np.int8)
    sm_active = np.zeros(len(out), dtype=np.int8)
    in_pos, rem = False, 0
    for i, sc in enumerate(out["v3_score_eod"].fillna(0.0)):
        tr = sc >= 60.0
        if not in_pos:
            if tr:
                in_pos, rem = True, 20
                sm_trig[i] = 1
        else:
            if tr:
                rem = 20
            else:
                rem -= 1
            if rem <= 0:
                in_pos = False
        sm_active[i] = 1 if in_pos else 0
    out["rd029_s1_eod60_trig"] = sm_trig
    out["rd029_s1_eod60_win20d"] = sm_active
    return out


def compute_policy_events_daily(
    cal_dates: list[str],
    cutoff_date: str | None,
) -> pd.DataFrame:
    """
    Strictly PIT aggregation of master_events_v2 (667 rows, dropping all forward cols!)
    + live_events_store + pillar2_top_meetings_diff + pillar3_sector_traffic_lights.
    Maintains TWO strict channels:
      - `*_eod1500`: known by T 15:00 close
      - `*_pre_t1`:  known by T+1 09:25 open (includes T AMC; strictly event_date <= cutoff_date)
      - `*_pre_open_on_T`: newly actionable at T 09:30 open (T BMO or prior T-1 AMC/weekend)
    """
    ev = pd.read_parquet(POLY_DIR / "master_events_v2_20261125.parquet")
    # Strip ALL forward-looking columns physically before touching anything!
    drop_fwd = [
        c for c in ev.columns
        if c.startswith(("ret_", "fwd"))
        or c in ("n_subseq_policies", "min_policy_lead_days", "has_policy_within_15d", "has_policy_within_30d",
                 "has_policy_within_60d", "has_policy_within_90d", "pos_cluster_10d")
    ]
    ev = ev.drop(columns=drop_fwd, errors="ignore").copy()

    # Merge any live_events_store entries not yet in master_events_v2
    store_p = POLY_DIR / "live_events_store.json"
    if store_p.exists():
        raw_st = json.load(open(store_p, encoding="utf-8"))
        evs = raw_st.get("events", []) if isinstance(raw_st, dict) else raw_st
        seen_ids = set(ev["master_id"].astype(str))
        extra = [x for x in evs if str(x.get("master_id", "")) not in seen_ids]
        if extra:
            df_ex = pd.DataFrame(extra)
            for col in ev.columns:
                if col not in df_ex.columns:
                    df_ex[col] = np.nan if ev[col].dtype.kind in "fc" else (0 if ev[col].dtype.kind in "iu" else "")
            ev = pd.concat([ev, df_ex[ev.columns]], ignore_index=True)

    ev["event_date"] = ev["event_date"].astype(str).str[:10]
    if cutoff_date is not None:
        ev = ev[ev["event_date"] <= cutoff_date].copy()
    ev = ev.sort_values(["event_date", "master_id"]).reset_index(drop=True)

    n = len(cal_dates)
    cal_arr = np.array(cal_dates, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_dates)}
    eod_idx, tall_idx, pre_idx = _map_event_indices(ev["event_date"], ev["release_slot"], cal_arr, d2i)
    ev["eod_idx"] = eod_idx
    ev["tall_idx"] = tall_idx
    ev["pre_idx"] = pre_idx

    # Authority and verb stage weights
    TOP_AUTH = {"POLITBURO", "CENTRAL_ECON_CONF", "CENTRAL_FIN_CONF", "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "FSDC_VICE_PREMIER"}
    HARD_AUTH = TOP_AUTH | {"PBOC_HARD_TOOL", "HUIJIN_NATIONAL_TEAM", "FISCAL_SASAC", "JOINT_MINISTRY_SCIO", "CSRC_CHAIR"}
    STAGE_W = {"HARD_ACTION_NOW": 3.0, "IMMINENT_RULE": 2.0, "DRAFT_CONSULT": 1.5, "RESEARCH_EVALUATE": 1.0, "ROUTINE_SLOGAN": 0.5}
    AUTH_W = {
        "POLITBURO": 3.0, "CENTRAL_ECON_CONF": 3.0, "CENTRAL_FIN_CONF": 3.0,
        "STATE_COUNCIL_NINE_ARTICLES": 3.0, "STATE_COUNCIL_EXEC": 2.5, "FSDC_VICE_PREMIER": 2.5,
        "PBOC_HARD_TOOL": 2.5, "HUIJIN_NATIONAL_TEAM": 2.5, "FISCAL_SASAC": 2.2,
        "JOINT_MINISTRY_SCIO": 2.2, "CSRC_CHAIR": 1.8, "CSRC_OFFICIAL": 1.2,
        "STATE_MEDIA_EDITORIAL": 0.8, "EXCHANGE_SURVEILLANCE": 1.0,
    }

    mrs = ev["market_rescue_signal"].fillna(0).to_numpy(float)
    liq = ev["liquidity_long_term_capital"].fillna(0).to_numpy(float)
    jnt = ev["is_joint_ministry"].fillna(0).to_numpy(float)
    auth = ev["authority_level"].fillna("").astype(str)
    stg = ev["action_verb_stage"].fillna("").astype(str)
    hl = ev["hard_levers_joined"].fillna("").astype(str)
    ns = ev["named_sectors_joined"].fillna("").astype(str)
    spec_crack = ev["speculation_fraud_crackdown"].fillna(0).to_numpy(float)

    ev["is_rescue"] = ((mrs >= 1) | (liq >= 1)).astype(float)
    ev["is_hard_rescue"] = ((stg == "HARD_ACTION_NOW") & (mrs >= 1) & (auth != "EXCHANGE_SURVEILLANCE")).astype(float)
    ev["is_top_rescue"] = (auth.isin(TOP_AUTH) & ((mrs >= 1) | (liq >= 1))).astype(float)
    ev["is_strong_rescue"] = (mrs >= 2).astype(float)
    ev["is_tightening"] = ((mrs <= -1) | (spec_crack >= 2)).astype(float)
    ev["rescue_weight"] = np.where(
        (mrs >= 1) | (liq >= 1),
        (np.maximum(mrs, 0.0) + 0.7 * np.maximum(liq, 0.0) + 0.5 * jnt)
        * auth.map(AUTH_W).fillna(1.0).to_numpy(float)
        * stg.map(STAGE_W).fillna(0.5).to_numpy(float),
        0.0,
    )

    # Hard levers flags
    lever_pats = {
        "hl_pboc_sfisf": "PBOC_SFISF",
        "hl_huijin_buy": "HUIJIN_BUY",
        "hl_stamp_duty": "STAMP_DUTY",
        "hl_margin_brokerage": "MARGIN_BROKERAGE",
        "hl_ipo_pause": "IPO_PAUSE",
        "hl_quant_short": "QUANT_SHORT_RULE",
        "hl_ma_reform": "MA_REFORM",
        "hl_dividend_buyback": "DIVIDEND_BUYBACK",
        "hl_tech_reform": "TECH_BOARD_REFORM",
        "hl_fiscal_inject": "FISCAL_CAPITAL_INJECT",
    }
    for col, pat in lever_pats.items():
        ev[col] = hl.str.contains(pat, regex=False).astype(float)

    # Named sector buckets matching A-share industries
    sec_pats = {
        "nsec_brokerage": "券商|非银|两融|金融科技|互联网金融|证券|交易所",
        "nsec_bank_ins": "银行|保险|大金融",
        "nsec_broad_div_soe": "宽基|蓝筹|红利|央企|央国企|高股息|回购|沪深300",
        "nsec_hardtech_semi_ai": "硬科技|半导体|集成电路|人工智能|算力|科创|新质生产力|专精特新|科技创新",
        "nsec_chinext_growth": "创业板|新能源|生物医药|商业航天|高端制造|战略性新兴",
        "nsec_ma_restruct": "并购重组|壳资源|创投",
        "nsec_real_estate": "房地产",
        "nsec_micro_neg": "微盘股|ST板块|市场情绪敏感|量化",
    }
    for col, pat in sec_pats.items():
        # Only count positive named sector for non-crackdown except micro_neg
        if col == "nsec_micro_neg":
            ev[col] = ns.str.contains(pat, regex=True).astype(float)
        else:
            ev[col] = (ns.str.contains(pat, regex=True) & (mrs >= 0)).astype(float)

    def _agg_channel(idx_col: str, prefix: str) -> pd.DataFrame:
        sub = ev[(ev[idx_col] >= 0) & (ev[idx_col] < n)].copy()
        num_cols = [
            "is_rescue", "is_hard_rescue", "is_top_rescue", "is_strong_rescue",
            "is_tightening", "rescue_weight",
        ] + list(lever_pats.keys()) + list(sec_pats.keys())

        mat = np.zeros((n, len(num_cols) + 1), dtype=np.float64)
        for _, r in sub.iterrows():
            ii = int(r[idx_col])
            mat[ii, 0] += 1.0
            for j, c in enumerate(num_cols, start=1):
                mat[ii, j] += float(r[c])

        cols_out = [f"{prefix}_ev_cnt_1d"] + [f"{prefix}_{c}_1d" for c in num_cols]
        df_c = pd.DataFrame(mat, columns=cols_out)
        # Rolling 5d / 20d sums (strictly causal)
        for c in ["ev_cnt", "is_rescue", "is_hard_rescue", "is_top_rescue", "is_strong_rescue", "is_tightening", "rescue_weight"]:
            s1 = df_c[f"{prefix}_{c}_1d"]
            df_c[f"{prefix}_{c}_5d"] = s1.rolling(5, min_periods=1).sum()
            df_c[f"{prefix}_{c}_20d"] = s1.rolling(20, min_periods=1).sum()
        for c in list(lever_pats.keys()) + list(sec_pats.keys()):
            s1 = df_c[f"{prefix}_{c}_1d"]
            df_c[f"{prefix}_{c}_5d"] = s1.rolling(5, min_periods=1).sum()
            df_c[f"{prefix}_{c}_20d"] = s1.rolling(20, min_periods=1).sum()
        return df_c

    df_eod = _agg_channel("eod_idx", "me_eod")
    df_tall = _agg_channel("tall_idx", "me_t")
    df_pre = _agg_channel("pre_idx", "me_open")

    # Days since last hard rescue (strictly causal on tall_idx)
    d_last_hard = np.full(n, 365.0, dtype=np.float64)
    d_last_top = np.full(n, 365.0, dtype=np.float64)
    last_h, last_t = -999, -999
    h1 = df_tall["me_t_is_hard_rescue_1d"].to_numpy() > 0
    t1 = df_tall["me_t_is_top_rescue_1d"].to_numpy() > 0
    for i in range(n):
        if h1[i]:
            last_h = i
        if t1[i]:
            last_t = i
        if last_h >= 0:
            d_last_hard[i] = float(i - last_h)
        if last_t >= 0:
            d_last_top[i] = float(i - last_t)

    # Pillar 2 Top Meetings Diff (pure causal columns only)
    p2 = pd.read_parquet(PILLAR_DIR / "pillar2_top_meetings_diff.parquet")
    p2_keep = [
        "event_date", "release_slot", "delta_macro_stance", "delta_equity",
        "delta_monetary_fiscal", "surprise_direction", "is_upgrade_any", "is_equity_upgrade", "tone_deleveraging",
    ]
    p2 = p2[p2_keep].copy()
    p2["event_date"] = p2["event_date"].astype(str).str[:10]
    if cutoff_date is not None:
        p2 = p2[p2["event_date"] <= cutoff_date].copy()
    _, p2_tall, _ = _map_event_indices(p2["event_date"], p2["release_slot"], cal_arr, d2i)
    p2["tall_idx"] = p2_tall
    p2_up = np.zeros(n, dtype=np.float64)
    p2_eq = np.zeros(n, dtype=np.float64)
    p2_sur = np.zeros(n, dtype=np.float64)
    p2_tht = np.zeros(n, dtype=np.float64)
    for _, r in p2[(p2["tall_idx"] >= 0) & (p2["tall_idx"] < n)].iterrows():
        ii = int(r["tall_idx"])
        if r["is_upgrade_any"] >= 1 or r["delta_macro_stance"] >= 1:
            p2_up[ii] += 1.0
        if r["is_equity_upgrade"] >= 1 or r["delta_equity"] >= 1:
            p2_eq[ii] += 1.0
        if r["surprise_direction"] > 0:
            p2_sur[ii] += 1.0
        if r["delta_macro_stance"] <= -2 or r["tone_deleveraging"] <= -2:
            p2_tht[ii] += 1.0

    # Pillar 3 Sector Traffic Lights (green subsidy count active 60d)
    p3 = pd.read_parquet(PILLAR_DIR / "pillar3_sector_traffic_lights.parquet")
    p3["event_date"] = p3["event_date"].astype(str).str[:10]
    if cutoff_date is not None:
        p3 = p3[p3["event_date"] <= cutoff_date].copy()
    if "release_slot" not in p3.columns:
        p3["release_slot"] = "AMC"
    _, p3_tall, _ = _map_event_indices(p3["event_date"], p3["release_slot"], cal_arr, d2i)
    p3["tall_idx"] = p3_tall
    p3_green_cnt = np.zeros(n, dtype=np.float64)
    p3_red_cnt = np.zeros(n, dtype=np.float64)
    for _, r in p3[(p3["tall_idx"] >= 0) & (p3["tall_idx"] < n)].iterrows():
        ii = int(r["tall_idx"])
        st = str(r.get("signal_type", ""))
        if "GREEN" in st:
            p3_green_cnt[ii : min(n, ii + 60)] += 1.0
        elif "RED" in st:
            p3_red_cnt[ii : min(n, ii + 60)] += 1.0

    res = pd.concat([pd.DataFrame({"date": cal_dates}), df_tall, df_eod, df_pre], axis=1)
    res["days_since_hard_rescue"] = d_last_hard
    res["days_since_top_rescue"] = d_last_top
    res["p2_upgrade_5d"] = pd.Series(p2_up).rolling(5, min_periods=1).sum()
    res["p2_upgrade_20d"] = pd.Series(p2_up).rolling(20, min_periods=1).sum()
    res["p2_equity_upgrade_20d"] = pd.Series(p2_eq).rolling(20, min_periods=1).sum()
    res["p2_surprise_pos_20d"] = pd.Series(p2_sur).rolling(20, min_periods=1).sum()
    res["p2_tightening_20d"] = pd.Series(p2_tht).rolling(20, min_periods=1).sum()
    res["p3_green_active_60d"] = p3_green_cnt
    res["p3_red_active_60d"] = p3_red_cnt
    return res


def extract_flash_news_raw_daily(cal_dates: list[str]) -> pd.DataFrame:
    """
    Scan flash_news_5y_pit.db (2.45M rows, read-only ?mode=ro) ONCE per run and aggregate
    purely contemporaneous per-message counts by (pub_date, slot_type) — ZERO cross-date dependency.
    Slot types:
      - `pre`: 00:00:00 .. 09:19:59
      - `intraday`: 09:20:00 .. 15:00:00
      - `amc`: 15:00:01 .. 23:59:59
    """
    t0 = time.time()
    db_uri = f"file:{DATA_DIR / 'flash_news_5y_pit.db'}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)

    pats = [
        ("rescue_pz", re.compile("平准|类平准|救市|护盘|维稳股市|稳住股市|稳定资本市场|提振投资者信心|活跃资本市场")),
        ("nt_entity", re.compile("汇金|国新|诚通|证金公司|国家队|增持ETF|互换便利|SFISF|回购增持再贷款")),
        ("macro_ease", re.compile("降准|降息|下调存款准备金率|LPR|MLF|逆周期调节|货币政策宽松|特别国债|财政发力")),
        ("top_meet", re.compile("中央政治局|政治局会议|国常会|国务院常务会议|中央经济工作会议|中央金融工作会议|金融委")),
        ("csrc_rule", re.compile("证监会|吴清|印花税|融资保证金|IPO暂缓|阶段性收紧|减持新规|并购六条|转融通|程序化交易")),
        ("fx_reg", re.compile("离岸人民币|人民币汇率|外汇局|金融监管总局|金融监督管理总局")),
        ("crackdown", re.compile("停牌核查|重点监控|严重异常波动|监管工作函|自律监管措施|立案调查")),
        ("tech_pol", re.compile("新质生产力|人工智能|国产替代|算力|集成电路|半导体|人形机器人|商业航天|低空经济")),
    ]

    # Map calendar date -> (day_idx, is_trading_day)
    # Accumulate strictly per calendar date & slot bucket (no future info)
    buckets: dict[tuple[str, str], list[int]] = {}
    n_k = len(pats)

    cur = conn.execute("SELECT pub_datetime_cst, title, content FROM flash_news")
    total_scanned = 0
    while True:
        rows = cur.fetchmany(100_000)
        if not rows:
            break
        total_scanned += len(rows)
        for pub_dt, ti, co in rows:
            if not pub_dt or len(pub_dt) < 19:
                continue
            d_str = pub_dt[:10]
            tm_str = pub_dt[11:19]
            if tm_str < "09:20:00":
                sl = "pre"
            elif tm_str <= "15:00:00":
                sl = "intra"
            else:
                sl = "amc"
            key = (d_str, sl)
            arr = buckets.get(key)
            if arr is None:
                arr = [0] * (n_k + 1)
                buckets[key] = arr
            arr[0] += 1  # total telegrams
            txt = (ti or "") + " " + (co or "")
            for idx_p, (_, pat) in enumerate(pats, start=1):
                if pat.search(txt):
                    arr[idx_p] += 1
    conn.close()

    rows_out = []
    cols = ["pub_date", "slot", "fn_tot"] + [f"fn_{name}" for name, _ in pats]
    for (d_str, sl), arr in buckets.items():
        rows_out.append([d_str, sl] + arr)
    df_raw = pd.DataFrame(rows_out, columns=cols).sort_values(["pub_date", "slot"]).reset_index(drop=True)
    print(f"[FlashNews] Scanned {total_scanned:,} rows into {len(df_raw)} (date,slot) buckets in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return df_raw


def align_flash_news_causal(
    df_raw: pd.DataFrame,
    cal_dates: list[str],
    cutoff_date: str | None,
) -> pd.DataFrame:
    """
    Strictly PIT alignment of flash_news (pub_date, slot) onto trading calendar `cal_dates`,
    truncated `<= cutoff_date` BEFORE computing rolling 20d z-scores.
    Produces:
      - `fn_eod_*`: known by trading day T 15:00 (prior T-1 AMC + non-trading days + T pre + T intra)
      - `fn_t_all_*`: known by trading day T 24:00 (eod + T amc)
      - `fn_overnight_pre_*`: overnight/weekend/BMO burst strictly before T 09:20 open (T-1 amc + weekend/holiday + T pre)!
    """
    sub = df_raw.copy()
    if cutoff_date is not None:
        sub = sub[sub["pub_date"] <= cutoff_date].copy()

    n = len(cal_dates)
    cal_arr = np.array(cal_dates, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_dates)}

    kw_cols = [c for c in sub.columns if c.startswith("fn_")]
    n_c = len(kw_cols)

    eod_mat = np.zeros((n, n_c), dtype=np.float64)
    tall_mat = np.zeros((n, n_c), dtype=np.float64)
    overnight_mat = np.zeros((n, n_c), dtype=np.float64)

    for r in sub.itertuples(index=False):
        d_str = r.pub_date
        sl = r.slot
        vals = np.array([getattr(r, c) for c in kw_cols], dtype=np.float64)

        if d_str in d2i:
            i = d2i[d_str]
            tall_mat[i] += vals
            if sl in ("pre", "intra"):
                eod_mat[i] += vals
                if sl == "pre":
                    overnight_mat[i] += vals
            else:  # amc on trading day i -> known for i+1 eod and i+1 overnight pre-open!
                if i + 1 < n:
                    eod_mat[i + 1] += vals
                    overnight_mat[i + 1] += vals
        else:
            # Weekend or holiday: maps forward to next trading day open (`pos`), NEVER back!
            pos = int(np.searchsorted(cal_arr, d_str, side="right"))
            if pos < n:
                eod_mat[pos] += vals
                tall_mat[pos] += vals
                overnight_mat[pos] += vals

    # Availability mask: flash_news DB covers 2021-01-19 .. 2026-11-11
    avail = np.array([(d >= "2021-01-19") and (d <= "2026-11-11") for d in cal_dates], dtype=bool)

    out_cols: dict[str, object] = {"date": cal_dates, "fn_data_avail": avail.astype(np.int8)}
    policy_core_cols = ["fn_rescue_pz", "fn_nt_entity", "fn_macro_ease", "fn_top_meet", "fn_csrc_rule"]
    core_idx = [kw_cols.index(c) for c in policy_core_cols]

    for tag, mat in [("fn_eod", eod_mat), ("fn_t", tall_mat), ("fn_ov", overnight_mat)]:
        for j, c in enumerate(kw_cols):
            short = c[3:]
            s = pd.Series(np.where(avail, mat[:, j], np.nan))
            out_cols[f"{tag}_{short}_cnt"] = s
            if c in policy_core_cols or c in ("fn_fx_reg", "fn_crackdown", "fn_tech_pol"):
                mu = s.rolling(20, min_periods=10).mean().shift(1)
                sd = s.rolling(20, min_periods=10).std(ddof=1).shift(1).clip(lower=1.0)
                out_cols[f"{tag}_{short}_z20"] = (s - mu) / sd
                out_cols[f"{tag}_{short}_5d"] = s.rolling(5, min_periods=1).sum()

        # Composite policy pulse count & z-score across core rescue/policy buckets
        pulse_raw = np.sum(mat[:, core_idx], axis=1)
        s_p = pd.Series(np.where(avail, pulse_raw, np.nan))
        out_cols[f"{tag}_policy_pulse_cnt"] = s_p
        mu_p = s_p.rolling(20, min_periods=10).mean().shift(1)
        sd_p = s_p.rolling(20, min_periods=10).std(ddof=1).shift(1).clip(lower=1.0)
        out_cols[f"{tag}_policy_pulse_z20"] = (s_p - mu_p) / sd_p
        out_cols[f"{tag}_policy_pulse_5d"] = s_p.rolling(5, min_periods=1).sum()

    return pd.DataFrame(out_cols)


def compute_stock_breadth_tail(tail_dates: list[str]) -> pd.DataFrame:
    """
    Compute exact causal market breadth (`pct_above_ma20`, `pct_above_ma60`, `pct_above_ma200`,
    `pct_new_low_250d`) for dates after pillar1 ends (`2026-11-25..27`) using `W2B_MMAP` + `a_daily.parquet`.
    """
    if not tail_dates:
        return pd.DataFrame(columns=["date", "pct_above_ma20", "pct_above_ma60", "pct_above_ma200", "pct_new_low_250d"])
    # Load last ~270 days from a_daily.parquet for active stocks (tiny subset, <80 MB RAM)
    t = pq.read_table(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "close", "qfq_factor", "volume"],
        filters=[("date", ">=", pd.Timestamp("2025-09-01")), ("date", "<=", pd.Timestamp(max(tail_dates)))],
    )
    df = t.to_pandas()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"]).reset_index(drop=True)
    qf = np.where(df["qfq_factor"] > 0, df["qfq_factor"], 1.0)
    df["ac"] = df["close"] / qf
    df = df[df["volume"] > 0].copy()
    g = df.groupby("ticker")["ac"]
    df["ma20"] = g.transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["ma60"] = g.transform(lambda s: s.rolling(60, min_periods=40).mean())
    df["ma200"] = g.transform(lambda s: s.rolling(200, min_periods=120).mean())
    df["lo250"] = g.transform(lambda s: s.rolling(250, min_periods=120).min())

    sub = df[df["date"].isin(tail_dates)].copy()
    rows = []
    for d, gd in sub.groupby("date"):
        m20 = gd["ma20"].notna()
        m60 = gd["ma60"].notna()
        m200 = gd["ma200"].notna()
        l250 = gd["lo250"].notna()
        rows.append({
            "date": d,
            "pct_above_ma20": float((gd.loc[m20, "ac"] > gd.loc[m20, "ma20"]).mean()) if m20.any() else np.nan,
            "pct_above_ma60": float((gd.loc[m60, "ac"] > gd.loc[m60, "ma60"]).mean()) if m60.any() else np.nan,
            "pct_above_ma200": float((gd.loc[m200, "ac"] > gd.loc[m200, "ma200"]).mean()) if m200.any() else np.nan,
            "pct_new_low_250d": float((gd.loc[l250, "ac"] <= gd.loc[l250, "lo250"] * 1.001).mean()) if l250.any() else np.nan,
        })
    return pd.DataFrame(rows)


def build_daily_pit_panel(
    cutoff_date: str | None = None,
    fn_raw_cache: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build complete 100% strictly causal PIT daily panel from 2016-01-04 to cutoff_date (or 2026-11-27).
    """
    dmp = pd.read_parquet(POLY_DIR / "daily_market_panel_v2_latest.parquet")
    dmp = dmp.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if cutoff_date is not None:
        dmp = dmp[dmp["date"] <= cutoff_date].copy().reset_index(drop=True)

    # Use 2015-01-05+ as causal rolling warmup, then trim to >= 2016-01-04 at end
    dmp_w = dmp[dmp["date"] >= "2014-12-01"].copy().reset_index(drop=True)
    cal_dates = dmp_w["date"].tolist()

    # 1. Pure contemporaneous index & market breadth columns from dmp (recompute all rolling!)
    idx_pfxs = ["sh_comp", "csi300", "csi500", "csi1000", "chinext", "star50", "sse50",
                "brokerage", "bank_idx", "semi_etf", "tmt_info", "media_ai", "defense",
                "pharma", "new_energy", "real_estate", "cons_opt", "baijiu", "central_soe", "csi_div"]
    bd_dict: dict[str, object] = {"date": cal_dates}
    for pfx in idx_pfxs:
        for col_s in ("open", "high", "low", "close", "cc_ret", "gap_ret", "oc_ret"):
            c = f"{pfx}_{col_s}"
            if c in dmp_w.columns:
                bd_dict[c] = dmp_w[c].to_numpy(np.float64)
        cl = pd.Series(bd_dict[f"{pfx}_close"])
        bd_dict[f"{pfx}_ret5d"] = cl / cl.shift(5) - 1.0
        bd_dict[f"{pfx}_ret20d"] = cl / cl.shift(20) - 1.0
        bd_dict[f"{pfx}_ret60d"] = cl / cl.shift(60) - 1.0
        bd_dict[f"{pfx}_dd20"] = cl / cl.rolling(20, min_periods=5).max() - 1.0
        bd_dict[f"{pfx}_dd60"] = cl / cl.rolling(60, min_periods=10).max() - 1.0
        bd_dict[f"{pfx}_dd250"] = cl / cl.rolling(250, min_periods=20).max() - 1.0
        ma20 = cl.rolling(20, min_periods=20).mean()
        ma60 = cl.rolling(60, min_periods=40).mean()
        bd_dict[f"{pfx}_ma20"] = ma20
        bd_dict[f"{pfx}_ma60"] = ma60
        bd_dict[f"{pfx}_gt_ma20"] = (cl > ma20).astype(np.int8)
        bd_dict[f"{pfx}_gt_ma60"] = (cl > ma60).astype(np.int8)
        if f"{pfx}_low" in bd_dict:
            low_s = pd.Series(bd_dict[f"{pfx}_low"])
            op_s = pd.Series(bd_dict[f"{pfx}_open"])
            bd_dict[f"{pfx}_pullup"] = (cl - low_s) / cl.shift(1)
            bd_dict[f"{pfx}_lower_shadow"] = (np.minimum(op_s, cl) - low_s) / cl.shift(1)

    # Benchmark alias = CSI300
    bd_dict["bench_dd_60d"] = bd_dict["csi300_dd60"]
    bd_dict["bench_dd_250d"] = bd_dict["csi300_dd250"]
    bd_dict["bench_ret_5d"] = bd_dict["csi300_ret5d"]
    bd_dict["bench_ret_20d"] = bd_dict["csi300_ret20d"]
    bd_dict["bench_ret_60d"] = bd_dict["csi300_ret60d"]
    bd_dict["bench_vol_20d"] = pd.Series(bd_dict["csi300_cc_ret"]).rolling(20, min_periods=10).std() * np.sqrt(242.0)

    # Market total turnover & Super Volume Explosion indicators
    amt = dmp_w["total_amount_yi"].astype(np.float64).reset_index(drop=True)
    bd_dict["total_amount_yi"] = amt
    bd_dict["mkt_amt_ma5"] = amt.rolling(5, min_periods=3).mean()
    bd_dict["mkt_amt_ma20_prev"] = amt.rolling(20, min_periods=10).mean().shift(1)
    bd_dict["mkt_amt_med20_prev"] = amt.rolling(20, min_periods=10).median().shift(1)
    bd_dict["mkt_amt_ma60_prev"] = amt.rolling(60, min_periods=20).mean().shift(1)
    bd_dict["mkt_amt_ratio20"] = amt / bd_dict["mkt_amt_ma20_prev"].replace(0, np.nan)
    bd_dict["mkt_amt_spike20"] = amt / bd_dict["mkt_amt_med20_prev"].replace(0, np.nan)
    bd_dict["mkt_amt_ratio60"] = amt / bd_dict["mkt_amt_ma60_prev"].replace(0, np.nan)
    bd_dict["mkt_amt_jump_1d"] = amt / amt.shift(1).replace(0, np.nan)
    bd_dict["mkt_amt_pct250"] = _causal_pct(amt, window=250, min_periods=30)
    bd_dict["mkt_amt_pct3y"] = _causal_pct(amt, window=726, min_periods=60)

    # Market microstructure from dmp_w
    for c in [
        "n_stocks", "ew_cc_ret", "micro30_cc_ret", "large10_cc_ret", "tech_board_cc_ret",
        "up_ratio", "zt_cnt", "dt_cnt", "touched_zt_cnt", "broken_zt_cnt", "broken_rate",
        "max_zt_streak", "b3plus_cnt", "big4_bank_cc_ret",
        "notices_halt_check_cnt", "notices_monitor_cnt", "notices_sev_abn_cnt", "notices_reg_letter_cnt",
    ]:
        if c in dmp_w.columns:
            bd_dict[c] = dmp_w[c].to_numpy(np.float64)
    ew_lvl = (1.0 + pd.Series(bd_dict["ew_cc_ret"]).fillna(0.0)).cumprod()
    bd_dict["ew_lvl"] = ew_lvl
    bd_dict["ew_ret20"] = ew_lvl / ew_lvl.shift(20) - 1.0
    bd_dict["ew_dd60"] = ew_lvl / ew_lvl.rolling(60, min_periods=10).max() - 1.0
    micro_lvl = (1.0 + pd.Series(bd_dict["micro30_cc_ret"]).fillna(0.0)).cumprod()
    bd_dict["micro_lvl"] = micro_lvl
    bd_dict["micro30_ret20"] = micro_lvl / micro_lvl.shift(20) - 1.0
    tech_lvl = (1.0 + pd.Series(bd_dict["tech_board_cc_ret"]).fillna(0.0)).cumprod()
    bd_dict["tech_lvl"] = tech_lvl
    bd_dict["tech_board_ret20"] = tech_lvl / tech_lvl.shift(20) - 1.0
    zt_s = pd.Series(bd_dict["zt_cnt"])
    dt_s_cnt = pd.Series(bd_dict["dt_cnt"])
    bd_dict["zt_dt_ratio"] = (zt_s + 1.0) / (dt_s_cnt + 1.0)
    bd_dict["dt_cnt_5d_sum"] = dt_s_cnt.rolling(5, min_periods=1).sum()
    bd_dict["dt_cnt_5d_max"] = dt_s_cnt.rolling(5, min_periods=1).max()
    bd_dict["zt_cnt_5d_max"] = zt_s.rolling(5, min_periods=1).max()
    bd_dict["up_ratio_ma5"] = pd.Series(bd_dict["up_ratio"]).rolling(5, min_periods=1).mean()
    bd_dict["notices_sev_abn_5d"] = pd.Series(bd_dict["notices_sev_abn_cnt"]).rolling(5, min_periods=1).sum()
    base = pd.DataFrame(bd_dict)

    # Pillar 1 breadth + ERP + margin (truncated <= cutoff_date)
    p1 = pd.read_parquet(PILLAR_DIR / "pillar1_market_breadth_daily.parquet")
    p1["date"] = pd.to_datetime(p1["date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        p1 = p1[p1["date"] <= cutoff_date].copy()
    p1_cols = ["date", "pct_above_ma20", "pct_above_ma60", "pct_above_ma200", "pct_new_low_250d",
               "erp_csi300_pct", "margin_balance_yi", "northbound_net_buy_yi", "all_a_median_pe_ttm", "all_a_median_pb"]
    base = base.merge(p1[[c for c in p1_cols if c in p1.columns]], on="date", how="left")
    if cutoff_date is None or cutoff_date > str(p1["date"].max()):
        tail_dts = [d for d in cal_dates if d > str(p1["date"].max())]
        tail_bd = compute_stock_breadth_tail(tail_dts)
        for _, tr in tail_bd.iterrows():
            m = base["date"] == tr["date"]
            for c in ("pct_above_ma20", "pct_above_ma60", "pct_above_ma200", "pct_new_low_250d"):
                base.loc[m, c] = tr[c]
    base["margin_chg_20d_pct"] = base["margin_balance_yi"] / base["margin_balance_yi"].shift(20) - 1.0

    # Pillar 4 macro pain (bond yield + policy rate)
    p4 = pd.read_parquet(PILLAR_DIR / "pillar4_macro_pain_daily_pit.parquet",
                         columns=["date", "cn_bond_10y", "cn_policy_rate_1y", "us_vix", "usdcny"])
    p4["date"] = pd.to_datetime(p4["date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        p4 = p4[p4["date"] <= cutoff_date].copy()
    base = base.merge(p4, on="date", how="left")
    base["rate_cut_flag"] = (base["cn_policy_rate_1y"] < base["cn_policy_rate_1y"].shift(1)).fillna(False).astype(np.int8)
    base["rate_cut_22d"] = base["rate_cut_flag"].rolling(22, min_periods=1).max().astype(np.int8)

    # Waterpool monthly (strict PIT: avail > M+1 day 16)
    wp = pd.read_parquet(PILLAR_DIR / "pillar1_waterpool_monthly.parquet").sort_values("month").reset_index(drop=True)
    wp["eq_supply_pct_mcap"] = (
        wp["ipo_raised_yi"].fillna(0.0) + wp["refinance_yi"].fillna(0.0) + wp["insider_net_reduce_yi"].fillna(0.0).clip(lower=0.0)
    ) / wp["eom_float_mcap_yi"].replace(0, np.nan) * 100.0
    cal_ts = pd.to_datetime(cal_dates)
    avail_l = []
    for m_str in wp["month"]:
        per = pd.Period(m_str, "M") + 1
        d16 = pd.Timestamp(year=per.year, month=per.month, day=16)
        pos = int(np.searchsorted(cal_ts, d16, side="right"))
        avail_l.append(cal_dates[pos] if pos < len(cal_dates) else "9999-12-31")
    wp["avail_dt"] = avail_l
    if cutoff_date is not None:
        wp = wp[wp["avail_dt"] <= cutoff_date].copy()
    wp = wp[wp["avail_dt"] <= cal_dates[-1]].sort_values(["avail_dt", "month"], kind="mergesort").reset_index(drop=True)
    wp["wp_drain_pct_5y"] = _causal_pct(wp["drain_total_pct_mcap"], window=60, min_periods=12)
    wp_right = wp[["avail_dt", "month", "ipo_raised_yi", "eq_supply_pct_mcap", "drain_total_pct_mcap", "wp_drain_pct_5y"]].copy()
    wp_right["dt_ts"] = pd.to_datetime(wp_right["avail_dt"])
    wp_right = wp_right.sort_values(["dt_ts", "month"], kind="mergesort").drop_duplicates("dt_ts", keep="last")
    wp_asof = pd.merge_asof(
        pd.DataFrame({"dt_ts": cal_ts}),
        wp_right,
        on="dt_ts", direction="backward",
    )
    for c in ("ipo_raised_yi", "eq_supply_pct_mcap", "drain_total_pct_mcap", "wp_drain_pct_5y"):
        base[f"wp_{c}"] = wp_asof[c].to_numpy(np.float64)

    # 2. National Team V3 causal panel
    v3_df = compute_v3_causal_full(cal_dates, cutoff_date, dmp_w)
    base = base.merge(v3_df, on="date", how="left")

    # 3. Policy LLM Events (master_events_v2 + live_events_store + pillar2 + pillar3)
    ev_df = compute_policy_events_daily(cal_dates, cutoff_date)
    base = base.merge(ev_df, on="date", how="left")

    # 4. Flash News 2.45M DB pulse features
    if fn_raw_cache is None:
        fn_raw_cache = extract_flash_news_raw_daily(cal_dates)
    fn_df = align_flash_news_causal(fn_raw_cache, cal_dates, cutoff_date)
    base = base.merge(fn_df, on="date", how="left")

    # 5. Composite Causal Four-Gate & True Policy Bottom + Super Volume flags
    mcrash = (base["margin_chg_20d_pct"] < -0.08).fillna(False)
    wp_low = ((base["wp_eq_supply_pct_mcap"] <= 0.25) | (base["wp_ipo_raised_yi"] <= 40.0)).fillna(False)
    g1_ev_60d = (
        (base["me_t_hl_ipo_pause_20d"] > 0)
        | wp_low
    )
    g1_gate = (~mcrash) & g1_ev_60d
    g2_gate = (
        (base["me_t_is_hard_rescue_20d"] > 0)
        | (base["rate_cut_22d"] == 1)
        | (base["v3_score_live"].rolling(22, min_periods=1).max().fillna(0) >= 75.0)
    )
    g3_gate = (base["me_t_is_top_rescue_20d"] > 0) | (base["p2_upgrade_20d"] > 0)
    g4_gate = (
        (base["pct_above_ma200"] < 0.20).fillna(False)
        | (base["bench_dd_60d"] <= -0.15).fillna(False)
        | (base["bench_dd_250d"] <= -0.25).fillna(False)
        | (base["mkt_amt_pct250"] <= 0.25).fillna(False)
    )
    base["four_gate_cnt"] = g1_gate.astype(int) + g2_gate.astype(int) + g3_gate.astype(int) + g4_gate.astype(int)
    base["s2_four_gate_on"] = ((base["four_gate_cnt"] >= 3) & g2_gate).astype(np.int8)

    # Trim strictly to >= 2016-01-04
    out = base[base["date"] >= "2016-01-04"].sort_values("date").reset_index(drop=True)
    return out


def verify_truncation_and_save() -> None:
    t0 = time.time()
    print("[Step1] Pre-scanning flash_news_5y_pit.db (read-only ?mode=ro)...", flush=True)
    dmp_dates = pd.read_parquet(POLY_DIR / "daily_market_panel_v2_latest.parquet", columns=["date"])
    cal_all = sorted(dmp_dates.loc[dmp_dates["date"] >= "2014-12-01", "date"].unique().tolist())
    fn_raw = extract_flash_news_raw_daily(cal_all)

    print("[Step1] Building FULL panel (2016-01-04 .. 2026-11-27)...", flush=True)
    df_full = build_daily_pit_panel(cutoff_date=None, fn_raw_cache=fn_raw)
    out_pq = OUT_DIR / "policy_bottom_daily_pit_2016_2026.parquet"
    df_full.to_parquet(out_pq, index=False)

    print("[Step1] Building TRUNCATED panel (cutoff <= 2024-12-31) for physical zero-diff check...", flush=True)
    df_trunc = build_daily_pit_panel(cutoff_date="2024-12-31", fn_raw_cache=fn_raw)
    df_sub = df_full[df_full["date"] <= "2024-12-31"].reset_index(drop=True)

    assert len(df_sub) == len(df_trunc), f"Row mismatch: {len(df_sub)} vs {len(df_trunc)}"
    assert (df_sub["date"].to_numpy() == df_trunc["date"].to_numpy()).all(), "Date mismatch!"
    assert list(df_sub.columns) == list(df_trunc.columns), "Column mismatch!"

    diffs = {}
    for col in df_sub.columns:
        if col == "date":
            continue
        a = df_sub[col].to_numpy(dtype=np.float64)
        b = df_trunc[col].to_numpy(dtype=np.float64)
        nan_mm = int(np.sum(np.isnan(a) != np.isnan(b)))
        if nan_mm > 0:
            raise AssertionError(f"NaN mismatch in {col}: {nan_mm}")
        both = np.isfinite(a) & np.isfinite(b)
        d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
        if d > 1e-12:
            diffs[col] = d

    max_diff = max(diffs.values()) if diffs else 0.0
    assert max_diff == 0.0, f"TRUNCATION LEAK DETECTED: {diffs}"

    proof = {
        "trunc_date": "2024-12-31",
        "full_rows": int(len(df_full)),
        "full_cols": int(len(df_full.columns)),
        "full_date_range": [str(df_full["date"].iloc[0]), str(df_full["date"].iloc[-1])],
        "trunc_rows_checked": int(len(df_trunc)),
        "cols_checked": int(len(df_full.columns) - 1),
        "nonzero_diff_cols": diffs,
        "max_abs_diff": max_diff,
        "peak_rss_mb": rss_mb(),
        "status": "PASS",
    }
    with open(OUT_DIR / "trunc_20241231_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)

    print(
        f"[Step1 PASS] {len(df_full)} rows x {len(df_full.columns)} cols "
        f"[{df_full['date'].iloc[0]} -> {df_full['date'].iloc[-1]}] | "
        f"2024-12-31 trunc_max_diff={max_diff:.8f} | RSS={rss_mb()} MB | {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    verify_truncation_and_save()
