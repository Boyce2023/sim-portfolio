#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_u31_pillar_lib.py — Strictly PIT (<= max_dt) feature builders for Pillars 1, 2, 3a, 3b."""
from __future__ import annotations

import bisect
import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _u31_data_lib import (  # noqa: E402
    DAILY_TRUTH_PQ, FLOW_CHIP_PQ, FUND_HOLD_PQ, KPL_MERGED, US_DB, W1_EV_PQ, W1_IND_PQ,
)


def build_theme_cycle_pit(cal_dates: list[str], max_dt: str) -> pd.DataFrame:
    """Pillar 1: Short (1..5d) continuity & Medium (30..120d) old-theme revival memory by (dt, kpl_plate)."""
    cal_ok = [d for d in cal_dates if d <= max_dt]
    # Also include 2024 dates from KPL_MERGED so 2025-02-13 has full 120d lookback
    all_kpl_dates_set: set[str] = set()
    kpl_cnt_map: dict[tuple[str, str], int] = {}
    with open(KPL_MERGED, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt_s = str(obj.get("date", ""))[:10]
            if dt_s > max_dt or dt_s < "2024-01-01":
                continue
            all_kpl_dates_set.add(dt_s)
            for p in obj.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                if pn:
                    kpl_cnt_map[(dt_s, pn)] = max(kpl_cnt_map.get((dt_s, pn), 0), len(p.get("stocks", [])))

    full_cal = sorted(all_kpl_dates_set | set(cal_ok))
    d2i = {d: i for i, d in enumerate(full_cal)}
    T = len(full_cal)

    # Load ZSXQ industry_ts_pit strictly <= max_dt
    ind = pd.read_parquet(
        W1_IND_PQ,
        columns=["dt", "layer", "industry", "ind_msg_cnt", "ind_solid_wt", "solid_ewma_7d",
                 "ind_money_confirm_5d", "flaky_ratio_5d", "spiral_break_flag"],
    )
    ind = ind[(ind["layer"] == "KPL_THEME") & (ind["dt"] <= max_dt)].copy()
    ind_map = {}
    for r in ind.itertuples(index=False):
        ind_map[(str(r.dt), str(r.industry))] = (
            float(r.ind_msg_cnt or 0.0), float(r.ind_solid_wt or 0.0), float(r.solid_ewma_7d or 0.0),
            float(r.ind_money_confirm_5d) if pd.notna(r.ind_money_confirm_5d) else np.nan,
            float(r.flaky_ratio_5d) if pd.notna(r.flaky_ratio_5d) else np.nan,
            bool(r.spiral_break_flag) if pd.notna(r.spiral_break_flag) else False,
        )

    # Today (< dt 09:25) ZSXQ stock/theme preopen/overnight catalyst density by (dt, kpl_plate)
    # Wait: map via W1_EV_PQ per-(dt, c6) later; here build theme-level KPL cycle arrays
    plates = sorted({pn for (_, pn) in kpl_cnt_map.keys()} | {pn for (_, pn) in ind_map.keys()})
    cal_set = set(cal_ok)
    rows = []
    for pn in plates:
        zt_arr = np.zeros(T, dtype=np.float64)
        sol_arr = np.zeros(T, dtype=np.float64)
        msg_arr = np.zeros(T, dtype=np.float64)
        for t, d in enumerate(full_cal):
            zt_arr[t] = float(kpl_cnt_map.get((d, pn), 0))
            im = ind_map.get((d, pn))
            if im is not None:
                msg_arr[t] = im[0]
                sol_arr[t] = im[1]
        active_arr = (zt_arr > 0).astype(np.float64)

        for t, d in enumerate(full_cal):
            if d not in cal_set or t < 1:
                continue
            # Strictly <= T-1 (t-1)
            lo5 = max(0, t - 5)
            kpl_act_5d = float(active_arr[lo5:t].sum())
            kpl_zt_t1 = float(zt_arr[t - 1])
            kpl_zt_5d_sum = float(zt_arr[lo5:t].sum())
            # Consecutive active days ending at T-1
            stk5 = 0
            for k in range(t - 1, max(-1, t - 10), -1):
                if active_arr[k] > 0:
                    stk5 += 1
                else:
                    break
            # Medium-term memory [T-120 .. T-16]
            hi_m = max(0, t - 15)
            lo_m = max(0, t - 120)
            hist_peak_zt = float(np.max(zt_arr[lo_m:hi_m])) if hi_m > lo_m else 0.0
            hist_act_days = float(np.sum(active_arr[lo_m:hi_m])) if hi_m > lo_m else 0.0
            hist_sol_max = float(np.max(sol_arr[lo_m:hi_m])) if hi_m > lo_m else 0.0
            # Cooling window: consecutive quiet days (zt <= 1) before T-1 (i.e. ending at T-2, or up to T-1)
            cool_days = 0
            for k in range(t - 2, max(-1, t - 62), -1):
                if zt_arr[k] <= 1.0 and msg_arr[k] <= 1.0:
                    cool_days += 1
                else:
                    break
            cool_zt_days = 0
            for k in range(t - 2, max(-1, t - 62), -1):
                if zt_arr[k] <= 1.0:
                    cool_zt_days += 1
                else:
                    break
            # Today's T 09:25 ZSXQ KPL_THEME snapshot (strictly < T 09:25 in W1_IND_PQ)
            im_t = ind_map.get((d, pn))
            z_msg_t = im_t[0] if im_t is not None else 0.0
            z_sol_t = im_t[1] if im_t is not None else 0.0
            z_ewma7 = im_t[2] if im_t is not None else 0.0
            z_mon5 = im_t[3] if im_t is not None else np.nan
            z_flk5 = im_t[4] if im_t is not None else np.nan
            z_spb = im_t[5] if im_t is not None else False
            rows.append((
                d, pn, kpl_act_5d, stk5, kpl_zt_t1, kpl_zt_5d_sum,
                hist_peak_zt, hist_act_days, hist_sol_max, cool_days, cool_zt_days,
                z_msg_t, z_sol_t, z_ewma7, z_mon5, z_flk5, z_spb,
            ))

    cols = [
        "dt", "kpl_plate", "kpl_active_5d", "kpl_streak_5d", "kpl_zt_t1", "kpl_zt_5d_sum",
        "hist_peak_zt_30_120", "hist_act_days_30_120", "hist_sol_max_30_120", "cool_quiet_days", "cool_zt_days",
        "zsxq_msg_t", "zsxq_sol_t", "zsxq_ewma_7d", "zsxq_mon_5d", "zsxq_flk_5d", "zsxq_spb",
    ]
    return pd.DataFrame(rows, columns=cols)


def build_cross_board_pit(cal_dates: list[str], max_dt: str) -> tuple[pd.DataFrame, dict[str, bool], dict[tuple[str, str], float]]:
    """Pillar 2: Bidirectional 10cm <-> 20cm cross-board features by (dt, kpl_plate) + market inst_dt risk."""
    mp = pd.read_parquet(
        DAILY_TRUTH_PQ,
        columns=["dt", "c6", "is_20cm", "is_st", "is_zt", "is_yizi", "is_yizi_open", "is_dt_exact",
                 "streak", "ret", "open_ret", "first_seal_hhmm", "lhb_inst_net_1d_yi", "kpl_plate", "sw2"],
        filters=[("dt", "<=", max_dt)],
    )
    mp = mp[mp["c6"].str.startswith(("00", "60", "30", "688", "689")) & (~mp["is_st"].eq(True))].copy()
    fc = pd.read_parquet(
        FLOW_CHIP_PQ,
        columns=["date", "code6", "seal_ratio", "lhb_inst_net_yi"],
        filters=[("date", ">=", "2025-02-01"), ("date", "<=", max_dt)],
    ).rename(columns={"date": "dt", "code6": "c6"})
    mp = mp.merge(fc, on=["dt", "c6"], how="left")

    # Market risk_hit flags on day bd (used AFTER D1 close, strictly causal for D2)
    m20_dt = mp[mp["is_20cm"] & mp["is_dt_exact"]].groupby("dt").size().to_dict()
    m10_dt = mp[(~mp["is_20cm"]) & mp["is_dt_exact"]].groupby("dt").size().to_dict()
    mkt_risk_by_dt = {d: (m20_dt.get(d, 0) >= 3 or m10_dt.get(d, 0) >= 20) for d in set(mp["dt"])}
    stk_inst_map = {
        (r.dt, r.c6): float(r.lhb_inst_net_yi)
        for r in mp[mp["lhb_inst_net_yi"].notna()][["dt", "c6", "lhb_inst_net_yi"]].itertuples(index=False)
    }

    # Shift daily cross-board theme stats by +1 trading day (T-1 -> T)
    cal_ok = sorted([d for d in set(mp["dt"]) | set(cal_dates) if d <= max_dt])
    nxt_map = {cal_ok[i]: cal_ok[i + 1] for i in range(len(cal_ok) - 1)}

    has_kp = mp["kpl_plate"].fillna("").astype(str) != ""
    m_kp = mp.loc[has_kp].copy()
    m10 = m_kp[~m_kp["is_20cm"]].copy()
    m20 = m_kp[m_kp["is_20cm"]].copy()

    # T-1 10cm stats per (T-1, kpl_plate)
    m10_zt = m10[m10["is_zt"].eq(True)].copy()
    m10_zt["is_1b"] = (m10_zt["streak"] == 1).astype(int)
    m10_zt["is_2p"] = (m10_zt["streak"] >= 2).astype(int)
    g10 = m10_zt.groupby(["dt", "kpl_plate"], as_index=False).agg(
        t1_10cm_1b_cnt=("is_1b", "sum"),
        t1_10cm_2plus_cnt=("is_2p", "sum"),
        t1_10cm_max_streak=("streak", "max"),
        t1_10cm_seal_mean=("seal_ratio", "mean"),
    )
    g10["dt"] = g10["dt"].map(nxt_map)
    g10 = g10.dropna(subset=["dt"])

    # Today T 09:25 10cm open stats per (T, kpl_plate)
    m10["is_str_open"] = (m10["open_ret"] >= 0.05).astype(int)
    m10["is_yz_open"] = m10["is_yizi_open"].eq(True).astype(int)
    g10_0925 = m10.groupby(["dt", "kpl_plate"], as_index=False).agg(
        t0_0925_10cm_yizi_cnt=("is_yz_open", "sum"),
        t0_0925_10cm_strong_cnt=("is_str_open", "sum"),
    )

    # T-1 20cm stats per (T-1, kpl_plate)
    m20["is_early_zt"] = (m20["is_zt"].eq(True) & (m20["first_seal_hhmm"].fillna(1500) <= 1030)).astype(int)
    m20["is_zt_i"] = m20["is_zt"].eq(True).astype(int)
    m20["is_surge10"] = (m20["ret"] >= 0.10).astype(int)
    g20 = m20.groupby(["dt", "kpl_plate"], as_index=False).agg(
        t1_20cm_zt_cnt=("is_zt_i", "sum"),
        t1_20cm_early_zt_cnt=("is_early_zt", "sum"),
        t1_20cm_surge10_cnt=("is_surge10", "sum"),
    )
    g20["dt"] = g20["dt"].map(nxt_map)
    g20 = g20.dropna(subset=["dt"])

    cb = g10.merge(g10_0925, on=["dt", "kpl_plate"], how="outer").merge(g20, on=["dt", "kpl_plate"], how="outer")
    for c in cb.columns:
        if c not in ("dt", "kpl_plate"):
            cb[c] = cb[c].fillna(0.0)
    return cb, mkt_risk_by_dt, stk_inst_map


def build_fund4y_pit(keys_df: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Pillar 3a: Strictly PIT count of quarters in past 4 years where >= 2 funds held stock."""
    fh = pd.read_parquet(FUND_HOLD_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rpt"] = pd.to_datetime(fh["report_date"]).dt.strftime("%Y-%m-%d")
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    target_c6 = set(keys_df["c6"].astype(str).str.zfill(6).unique())
    fh = fh[(fh["avail"] <= max_dt) & fh["c6"].isin(target_c6)].sort_values(["c6", "rpt", "avail"]).copy()

    by_c6: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for r in fh.itertuples(index=False):
        by_c6[r.c6].append((r.avail, r.rpt, int(r.fund_cnt or 0)))

    n = len(keys_df)
    q_ge2 = np.zeros(n, dtype=np.int32)
    q_max = np.zeros(n, dtype=np.int32)
    for i, (dt_s, c6) in enumerate(zip(keys_df["dt"].astype(str), keys_df["c6"].astype(str).str.zfill(6))):
        recs = by_c6.get(c6)
        if not recs:
            continue
        yr = int(dt_s[:4]) - 4
        rpt_lo = f"{yr}{dt_s[4:]}"
        # Keep latest available record per report_date strictly < dt_s
        latest_by_rpt: dict[str, int] = {}
        for av, rp, cnt in recs:
            if av < dt_s and rp >= rpt_lo:
                latest_by_rpt[rp] = cnt
        if latest_by_rpt:
            cnts = list(latest_by_rpt.values())
            q_ge2[i] = sum(1 for v in cnts if v >= 2)
            q_max[i] = max(cnts)
    t50_pq = FUND_HOLD_PQ.parent / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"
    t50 = pd.read_parquet(t50_pq, columns=["pool_type", "report_date", "pit_avail_date", "stock_code", "n_top_pm_hold"])
    t50 = t50[t50["pool_type"] == "prev_year_top50_pit"].copy()
    t50["c6"] = t50["stock_code"].astype(str).str[:6].str.zfill(6)
    t50["rpt"] = pd.to_datetime(t50["report_date"]).dt.strftime("%Y-%m-%d")
    t50["avail"] = pd.to_datetime(t50["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    t50 = t50[(t50["avail"] <= max_dt) & t50["c6"].isin(target_c6)].sort_values(["c6", "rpt", "avail"])
    pm_by_c6 = defaultdict(list)
    for r in t50.itertuples(index=False):
        pm_by_c6[r.c6].append((r.avail, r.rpt, int(r.n_top_pm_hold or 0)))
    pm_ge1 = np.zeros(n, dtype=np.int32)
    pm_ge2 = np.zeros(n, dtype=np.int32)
    for i, (dt_s, c6) in enumerate(zip(keys_df["dt"].astype(str), keys_df["c6"].astype(str).str.zfill(6))):
        recs = pm_by_c6.get(c6)
        if not recs:
            continue
        yr = int(dt_s[:4]) - 4
        rlo = f"{yr}{dt_s[4:]}"
        lat = {rp: cnt for av, rp, cnt in recs if av < dt_s and rp >= rlo}
        if lat:
            pm_ge1[i] = sum(1 for v in lat.values() if v >= 1)
            pm_ge2[i] = sum(1 for v in lat.values() if v >= 2)
    return pd.DataFrame({"fund4y_q_ge2": q_ge2, "fund4y_max_cnt": q_max, "pm4y_q_ge1": pm_ge1, "pm4y_q_ge2": pm_ge2}, index=keys_df.index)


def build_us_corr_dyn_pit(p20_sub: pd.DataFrame, cal_dates: list[str], max_dt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pillar 3b: Strictly <= T-1 dynamic 60d rolling SMH correlation per kpl_plate (zero static names)."""
    def _load_us(rel: str, pfx: str) -> pd.DataFrame:
        u = pd.read_parquet(US_DB / rel).sort_index()
        col = "adj_close" if "adj_close" in u.columns else "close"
        dt = pd.to_datetime(u.index).strftime("%Y-%m-%d")
        px = pd.to_numeric(u[col], errors="coerce").to_numpy(np.float64)
        o = pd.DataFrame({"us_dt": dt, f"{pfx}_px": px}).dropna().drop_duplicates("us_dt").sort_values("us_dt")
        o = o[o["us_dt"] <= max_dt].reset_index(drop=True)
        s = o[f"{pfx}_px"]
        o[f"{pfx}_ret1"] = s.pct_change().fillna(0.0)
        ma20 = s.rolling(20, min_periods=10).mean()
        hi20 = s.rolling(20, min_periods=5).max()
        o[f"{pfx}_vs_ma20"] = (s / ma20 - 1.0).fillna(0.0)
        o[f"{pfx}_dd20"] = (s / hi20 - 1.0).fillna(0.0)
        return o

    us = _load_us("sectors/SMH.parquet", "smh").merge(
        _load_us("benchmarks/QQQ.parquet", "qqq"), on="us_dt", how="left"
    ).ffill().sort_values("us_dt").reset_index(drop=True)
    us_dts = us["us_dt"].tolist()
    full_cal = sorted([d for d in p20_sub["dt"].unique() if d <= max_dt])
    us_rows = []
    for adt in full_cal:
        idx = bisect.bisect_left(us_dts, adt) - 1
        if idx < 0:
            us_rows.append({"dt": adt, "smh_ret1": 0.0, "smh_vs_ma20": 0.0, "smh_dd20": 0.0, "qqq_vs_ma20": 0.0, "qqq_dd20": 0.0})
        else:
            r = us.iloc[idx]
            us_rows.append({
                "dt": adt, "smh_ret1": float(r["smh_ret1"]), "smh_vs_ma20": float(r["smh_vs_ma20"]),
                "smh_dd20": float(r["smh_dd20"]), "qqq_vs_ma20": float(r["qqq_vs_ma20"]), "qqq_dd20": float(r["qqq_dd20"]),
            })
    us_cal = pd.DataFrame(us_rows)
    smh_map = dict(zip(us_cal["dt"], us_cal["smh_ret1"]))

    d2i = {d: i for i, d in enumerate(full_cal)}
    T = len(full_cal)
    smh_vec = np.array([smh_map.get(d, 0.0) for d in full_cal], dtype=np.float64)
    p_sub = p20_sub[p20_sub["p1"] != ""][["dt", "p1", "ret"]].copy()
    p_grp = p_sub.groupby(["p1", "dt"], as_index=False)["ret"].mean()
    cal_need = set(cal_dates)

    corr_rows = []
    for pn, grp in p_grp.groupby("p1", sort=False):
        pr = np.full(T, np.nan, dtype=np.float64)
        for dt_s, rv in zip(grp["dt"], grp["ret"]):
            ti = d2i.get(dt_s)
            if ti is not None:
                pr[ti] = rv
        for t, d in enumerate(full_cal):
            if d not in cal_need or t < 1:
                continue
            lo = max(0, t - 60)
            pw = pr[lo:t]
            sw = smh_vec[lo:t]
            mk = np.isfinite(pw) & np.isfinite(sw)
            cval = 0.0
            if mk.sum() >= 12 and np.std(pw[mk]) > 1e-6 and np.std(sw[mk]) > 1e-6:
                cval = float(np.corrcoef(pw[mk], sw[mk])[0, 1])
            corr_rows.append((d, pn, cval))

    return us_cal[us_cal["dt"].isin(cal_need)].copy(), pd.DataFrame(corr_rows, columns=["dt", "kpl_plate", "dyn_us_corr_60d"])
